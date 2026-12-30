// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: what the kernels of the MLA indexer's top-k share: ordered FP16 keys, histograms,
// scans over a block's threads and the emission of an item.
#pragma once

#include "mla_common.cuh"

namespace onecat::sm70::mla_topk_detail {

__host__ __device__ __forceinline__ int32_t idx_topk_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

__device__ __forceinline__ void idx_hist_add_u32(
    uint32_t* __restrict__ hist_row, uint32_t bin, bool active, int lane) {
  const uint32_t amask = __ballot_sync(0xFFFFFFFFu, active);
  if (amask == 0u || !active) return;
  const uint32_t match = __match_any_sync(amask, bin);
  if (lane == (__ffs(match) - 1)) {
    atomicAdd(&hist_row[bin], static_cast<uint32_t>(__popc(match)));
  }
}

__device__ __forceinline__ int32_t idx_compute_n_scan_mode_a(
    int32_t seq, int32_t vis_limit, int32_t n_local,
    const int32_t* __restrict__ seq_olb, int32_t per_blk, int32_t pb_shift,
    int32_t pb_mask) {
  if (seq < 0 || vis_limit <= 0 || n_local <= 0) return 0;
  const int32_t max_blk = (pb_shift >= 0)
                              ? ((n_local + pb_mask) >> pb_shift)
                              : ((n_local + per_blk - 1) / per_blk);
  int32_t lo = 0, hi = max_blk;
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (__ldg(seq_olb + mid) * per_blk < vis_limit) lo = mid + 1;
    else hi = mid;
  }
  if (lo <= 0) return 0;
  const int32_t last = lo - 1;
  const int32_t lb_last = __ldg(seq_olb + last);
  return min(n_local,
             last * per_blk + min(per_blk, vis_limit - lb_last * per_blk));
}

__device__ __forceinline__ uint32_t idx_fp16_to_ord_key(uint32_t raw) {
  if (raw == 0xFC00u || (raw & 0x7FFFu) > 0x7C00u) return 0u;
  return (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
}

__device__ __forceinline__ void idx_emit_local_item(int32_t* out_id,
                                                    uint64_t* out_pair,
                                                    uint32_t dst_p, int32_t gid,
                                                    uint32_t key) {
  if (out_id != nullptr) out_id[dst_p] = gid;
  if (out_pair != nullptr) {
    out_pair[dst_p] = (gid >= 0)
                          ? ((static_cast<uint64_t>(key) << 32) |
                             static_cast<uint32_t>(gid))
                          : 0ull;
  }
}

template <int kThreads>
__device__ __forceinline__ uint32_t idx_cta_scan_u32(
    uint32_t my_cnt, int warp, int lane, uint32_t* s_wbuf, uint32_t* s_tot) {
  constexpr int kWarps = kThreads >> 5;
  uint32_t inc = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  if (lane == 31) s_wbuf[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wc = (lane < kWarps) ? s_wbuf[lane] : 0u;
    uint32_t winc = wc;
#pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
      if (lane >= off) winc += n;
    }
    if (lane < kWarps) s_wbuf[lane] = winc - wc;
    if (lane == kWarps - 1) *s_tot = winc;
  }
  __syncthreads();
  return s_wbuf[warp] + (inc - my_cnt);
}

template <int kThreads>
__device__ __forceinline__ void idx_cta_scan_pair(
    uint32_t my_a, uint32_t my_b, int warp, int lane, uint32_t* s_wa,
    uint32_t* s_wb, uint32_t* s_tot_a, uint32_t* s_tot_b, uint32_t& out_a,
    uint32_t& out_b) {
  constexpr int kWarps = kThreads >> 5;
  uint32_t inc_a = my_a, inc_b = my_b;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t na = __shfl_up_sync(0xFFFFFFFFu, inc_a, off);
    const uint32_t nb = __shfl_up_sync(0xFFFFFFFFu, inc_b, off);
    if (lane >= off) {
      inc_a += na;
      inc_b += nb;
    }
  }
  if (lane == 31) {
    s_wa[warp] = inc_a;
    s_wb[warp] = inc_b;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t wa = (lane < kWarps) ? s_wa[lane] : 0u;
    const uint32_t wb = (lane < kWarps) ? s_wb[lane] : 0u;
    uint32_t wia = wa, wib = wb;
#pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
      const uint32_t na = __shfl_up_sync(0xFFFFFFFFu, wia, off);
      const uint32_t nb = __shfl_up_sync(0xFFFFFFFFu, wib, off);
      if (lane >= off) {
        wia += na;
        wib += nb;
      }
    }
    if (lane < kWarps) {
      s_wa[lane] = wia - wa;
      s_wb[lane] = wib - wb;
    }
    if (lane == kWarps - 1) {
      *s_tot_a = wia;
      *s_tot_b = wib;
    }
  }
  __syncthreads();
  out_a = s_wa[warp] + (inc_a - my_a);
  out_b = s_wb[warp] + (inc_b - my_b);
}

__device__ __forceinline__ void idx_select_256_desc(
    uint32_t val, uint32_t b, uint32_t target, int tid, int warp, int lane,
    uint32_t* s_warp_counts, uint32_t* s_state) {
  uint32_t inc = val;
  if (warp < 8) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp_counts[warp] = inc;
    if (tid == 0) {
      s_state[0] = 0u;
      s_state[1] = target;
      s_state[2] = 0u;
    }
  }
  __syncthreads();

  if (warp < 8) {
    uint32_t w_exc = 0u;
    uint32_t total = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t wc = s_warp_counts[w];
      if (w < warp) w_exc += wc;
      total += wc;
    }
    if (tid == 0) s_state[2] = total;
    const uint32_t tot_inc = inc + w_exc;
    const uint32_t tot_exc = tot_inc - val;
    if (tot_exc < target && tot_inc >= target) {
      s_state[0] = b;
      s_state[1] = target - tot_exc;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint4 idx_load_partial_u4(const __half* s_row,
                                                     int32_t base_col,
                                                     int32_t lim) {
  uint16_t tmp[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    tmp[i] =
        (i < lim)
            ? static_cast<uint16_t>(__half_as_ushort(__ldg(s_row + base_col + i)))
            : 0xFC00u;
  }
  return make_uint4(
      static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
      static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16),
      static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16),
      static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16));
}

__device__ __forceinline__ uint4 idx_load_score_u4_mode_a(
    const uint4* s_vec, const __half* s_row, int32_t vi, int32_t v_end,
    int32_t n_vec, int32_t n_scan) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  if (vi >= v_end) return make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
  if (vi < n_vec) return __ldg(s_vec + vi);
  const int32_t lim = min(8, n_scan - (vi << 3));
  return (lim > 0) ? idx_load_partial_u4(s_row, vi << 3, lim)
                   : make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
}

}  // namespace onecat::sm70::mla_topk_detail

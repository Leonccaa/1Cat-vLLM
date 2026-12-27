// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: Local Per-Rank 2-Pass FP16 Radix Top-K
// (Multi-CTA Deadlock-Free Cooperative Path in mla_indexer_topk_mcta.cuh,
// 1024-Thread Register-Cached Path, Streaming Prefill Fallback) and Exact
// Deterministic Global DCP Top-K Merge (1024-Thread Register-Cached Unsorted
// Fast Path + 256-Thread Bitonic-Sorted Path).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_indexer_topk_mcta.cuh"

namespace {

using onecat::sm70::mla_topk_detail::idx_compute_n_scan_mode_a;
using onecat::sm70::mla_topk_detail::idx_cta_scan_pair;
using onecat::sm70::mla_topk_detail::idx_cta_scan_u32;
using onecat::sm70::mla_topk_detail::idx_emit_local_item;
using onecat::sm70::mla_topk_detail::idx_fp16_to_ord_key;
using onecat::sm70::mla_topk_detail::idx_hist_add_u32;
using onecat::sm70::mla_topk_detail::idx_load_partial_u4;
using onecat::sm70::mla_topk_detail::idx_select_256_desc;
using onecat::sm70::mla_topk_detail::idx_topk_pow2_shift;
using onecat::sm70::mla_topk_detail::kMctaMaxRows;
using onecat::sm70::mla_topk_detail::kMctaSplits;
using onecat::sm70::mla_topk_detail::mla_index_topk_mcta_emit_kernel;
using onecat::sm70::mla_topk_detail::mla_index_topk_mcta_hist1_kernel;
using onecat::sm70::mla_topk_detail::mla_index_topk_mcta_hist2_kernel;

__device__ __forceinline__ void idx_select_256_desc_1warp(
    const uint32_t* __restrict__ hist256, uint32_t hi_prefix, uint32_t target,
    int warp, int lane, uint32_t* __restrict__ s_state) {
  if (warp == 0) {
    if (lane == 0) {
      s_state[0] = hi_prefix;
      s_state[1] = target;
      s_state[2] = 0u;
      s_state[3] = 0u;
    }
    __syncwarp();
    uint32_t acc = 0u;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t b = 255u - static_cast<uint32_t>((c << 5) + lane);
      const uint32_t v = hist256[b];
      uint32_t inc = v;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
      }
      const uint32_t tot_inc = acc + inc, tot_exc = tot_inc - v;
      if (tot_exc < target && tot_inc >= target) {
        s_state[0] = hi_prefix | b;
        s_state[1] = target - tot_exc;
      }
      acc += __shfl_sync(0xFFFFFFFFu, inc, 31);
      if (acc >= target) break;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint4 idx_mask_tail_u4(uint4 v, int32_t lim) {
  if (lim >= 8) return v;
  if (lim <= 0) {
    return make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
  }
  if (lim <= 1) v.x = (v.x & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 2) v.y = 0xFC00FC00u;
  else if (lim == 3) v.y = (v.y & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 4) v.z = 0xFC00FC00u;
  else if (lim == 5) v.z = (v.z & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 6) v.w = 0xFC00FC00u;
  else if (lim == 7) v.w = (v.w & 0x0000FFFFu) | 0xFC000000u;
  return v;
}

__device__ __forceinline__ uint4 idx_load_local_u4(
    const uint4* s_vec, const __half* s_row, const int32_t* row_cb, int32_t vi,
    int32_t n_vec, int32_t n_vec_ceil, int32_t n_scan, int32_t vis_limit,
    bool mode_b, int32_t& cb_out) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  cb_out = 0;
  if (vi >= n_vec_ceil) {
    return make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
  }
  int32_t lim = min(8, n_scan - (vi << 3));
  if (mode_b) {
    cb_out = __ldg(row_cb + vi);
    lim = (cb_out >= 0 && cb_out * 8 < vis_limit)
              ? min(lim, vis_limit - cb_out * 8)
              : 0;
  }
  if (lim <= 0) return make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
  return (vi < n_vec) ? idx_mask_tail_u4(__ldg(s_vec + vi), lim)
                      : idx_load_partial_u4(s_row, vi << 3, lim);
}

__device__ __forceinline__ int32_t idx_resolve_local_gid(
    int32_t col, int32_t cb_hint, const int32_t* seq_olb, int32_t per_blk,
    int32_t pb_shift, int32_t pb_mask, bool mode_b) {
  if (mode_b) return cb_hint * 8 + (col & 7);
  const int32_t loc_blk =
      (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
  const int32_t off =
      (pb_shift >= 0) ? (col & pb_mask) : (col - loc_blk * per_blk);
  return __ldg(seq_olb + loc_blk) * per_blk + off;
}

// Deterministic CTA-scanned streaming local emit (zero atomics, exact
// ascending-column tie-breaking matching MCTA & register-cached paths).
template <int kThreads>
__device__ __forceinline__ void idx_emit_streaming_local(
    const __half* s_row, const uint4* s_vec, const int32_t* seq_olb,
    const int32_t* row_cb, int32_t* out_id, uint64_t* out_pair,
    uint32_t* s_wbuf, uint32_t* s_state, int32_t n_scan, int32_t n_vec,
    int32_t n_vec_ceil, int32_t vis_limit, int32_t per_blk, int32_t pb_shift,
    int32_t pb_mask, bool mode_b, bool vec_ok, bool take_all_valid,
    uint32_t pivot, uint32_t gt_total, uint32_t eq_need, int tid, int warp,
    int lane, uint32_t& gt_done, uint32_t& eq_done) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  uint32_t* s_wgt = s_wbuf;
  uint32_t* s_weq = s_wbuf + 32;

  if (vec_ok) {
    for (int32_t base = 0;
         base < n_vec_ceil && (gt_done < gt_total || eq_done < eq_need);
         base += kThreads) {
      const int32_t vi = base + tid;
      int32_t cb = 0;
      const uint4 v = idx_load_local_u4(s_vec, s_row, row_cb, vi, n_vec,
                                        n_vec_ceil, n_scan, vis_limit, mode_b,
                                        cb);
      uint32_t gt_mask = 0u, eq_mask = 0u;
      if (v.x != kNegInf2 || v.y != kNegInf2 || v.z != kNegInf2 ||
          v.w != kNegInf2) {
        auto chk = [&](uint32_t raw, uint32_t bit) {
          const uint32_t key = idx_fp16_to_ord_key(raw);
          if (key != 0u) {
            if (take_all_valid || key > pivot) gt_mask |= (1u << bit);
            else if (key == pivot) eq_mask |= (1u << bit);
          }
        };
        chk(v.x & 0xFFFFu, 0u); chk(v.x >> 16, 1u);
        chk(v.y & 0xFFFFu, 2u); chk(v.y >> 16, 3u);
        chk(v.z & 0xFFFFu, 4u); chk(v.z >> 16, 5u);
        chk(v.w & 0xFFFFu, 6u); chk(v.w >> 16, 7u);
      }

      uint32_t loc_gt = 0u, loc_eq = 0u;
      idx_cta_scan_pair<kThreads>(
          static_cast<uint32_t>(__popc(gt_mask)),
          static_cast<uint32_t>(__popc(eq_mask)), warp, lane, s_wgt, s_weq,
          &s_state[2], &s_state[3], loc_gt, loc_eq);
      uint32_t gt_pos = gt_done + loc_gt;
      uint32_t eq_pos = eq_done + loc_eq;
      gt_done += s_state[2];
      eq_done += s_state[3];

      if (((gt_mask != 0u) && (gt_pos < gt_total)) ||
          ((eq_mask != 0u) && (eq_pos < eq_need))) {
        const int32_t c0 = vi << 3;
        auto emit_sub = [&](uint32_t raw, uint32_t bit) {
          const bool is_gt = (gt_mask & (1u << bit)) != 0u;
          const bool is_eq = (eq_mask & (1u << bit)) != 0u;
          if (!is_gt && !is_eq) return;
          const uint32_t key = idx_fp16_to_ord_key(raw);
          const int32_t gid = idx_resolve_local_gid(
              c0 + static_cast<int32_t>(bit), cb, seq_olb, per_blk, pb_shift,
              pb_mask, mode_b);
          if (is_gt) {
            if (gt_pos < gt_total)
              idx_emit_local_item(out_id, out_pair, gt_pos++, gid, key);
          } else if (eq_pos < eq_need) {
            idx_emit_local_item(out_id, out_pair, gt_total + (eq_pos++), gid,
                                key);
          }
        };
        emit_sub(v.x & 0xFFFFu, 0u); emit_sub(v.x >> 16, 1u);
        emit_sub(v.y & 0xFFFFu, 2u); emit_sub(v.y >> 16, 3u);
        emit_sub(v.z & 0xFFFFu, 4u); emit_sub(v.z >> 16, 5u);
        emit_sub(v.w & 0xFFFFu, 6u); emit_sub(v.w >> 16, 7u);
      }
      __syncthreads();
    }
  } else {
    for (int32_t base = 0;
         base < n_scan && (gt_done < gt_total || eq_done < eq_need);
         base += kThreads) {
      const int32_t col = base + tid;
      int32_t cb = 0;
      uint32_t key = 0u;
      int32_t gid = -1;
      bool is_gt = false, is_eq = false;
      if (col < n_scan) {
        bool ok = true;
        if (mode_b) {
          cb = __ldg(row_cb + (col >> 3));
          ok = (cb >= 0 && cb * 8 + (col & 7) < vis_limit);
        }
        if (ok) {
          const uint32_t raw =
              static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)));
          key = idx_fp16_to_ord_key(raw);
          if (key != 0u && (take_all_valid || key >= pivot)) {
            gid = idx_resolve_local_gid(col, cb, seq_olb, per_blk, pb_shift,
                                        pb_mask, mode_b);
            if (gid >= 0 && gid < vis_limit) {
              is_gt = (take_all_valid || key > pivot);
              is_eq = !is_gt;
            }
          }
        }
      }
      uint32_t loc_gt = 0u, loc_eq = 0u;
      idx_cta_scan_pair<kThreads>(is_gt ? 1u : 0u, is_eq ? 1u : 0u, warp, lane,
                                  s_wgt, s_weq, &s_state[2], &s_state[3],
                                  loc_gt, loc_eq);
      const uint32_t gt_pos = gt_done + loc_gt;
      const uint32_t eq_pos = eq_done + loc_eq;
      gt_done += s_state[2];
      eq_done += s_state[3];
      if (is_gt && gt_pos < gt_total) {
        idx_emit_local_item(out_id, out_pair, gt_pos, gid, key);
      } else if (is_eq && eq_pos < eq_need) {
        idx_emit_local_item(out_id, out_pair, gt_total + eq_pos, gid, key);
      }
      __syncthreads();
    }
  }
}

template <bool kAllowRegCache>
struct IdxRegBuf {
  uint4 v[5];
};
template <>
struct IdxRegBuf<false> {};

// ============================================================================
// 1 & 2. Single-CTA Local Per-Rank 2-Pass FP16 Radix Top-K Body:
//   - <1024, 16, true>: Register-cached (n_scan <= 40,960, ZERO Pass2/Emit HBM2)
//   - <256, 8, false>:  High-occupancy streaming prefill (M > 80)
// ============================================================================

template <int kThreads, int kHistGroups, bool kAllowRegCache>
__device__ __forceinline__ void idx_local_radix_body(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    const int32_t* __restrict__ cand_blocks, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio,
    int32_t elem_group_size, int32_t num_cand_blocks, int32_t topk) {
  constexpr int kMaxRegIters = 5;  // 5 * 1024 * 8 = 40,960 scores in registers.
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;

  __shared__ uint32_t s_whist[kHistGroups][256];
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int wg = warp & (kHistGroups - 1);
  const int lane = tid & 31;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t pos = __ldg(positions + row);
  const int32_t raw_vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
  const int32_t vis_limit =
      (elem_group_size == 8) ? ((raw_vis + 7) >> 3) : raw_vis;

  const bool mode_b = (cand_blocks != nullptr);
  const int32_t per_blk =
      (elem_group_size == 8) ? max(1, page_size_comp >> 3) : page_size_comp;
  const bool pb_pow2 = ((per_blk & (per_blk - 1)) == 0);
  const int32_t pb_shift = pb_pow2 ? idx_topk_pow2_shift(per_blk) : -1;
  const int32_t pb_mask = per_blk - 1;
  int32_t n_local = 0;
  if (mode_b) n_local = min(num_cand_blocks * 8, score_stride);
  else if (seq >= 0) {
    n_local = min(__ldg(owned_counts + seq) * per_blk, score_stride);
  }

  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const int32_t* seq_olb =
      (!mode_b && seq >= 0)
          ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks)
          : nullptr;
  const int32_t* row_cb =
      mode_b ? (cand_blocks + static_cast<int64_t>(row) * num_cand_blocks)
             : nullptr;
  int32_t* out_id = (out_topk_i32 != nullptr)
                        ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
                        : nullptr;
  uint64_t* out_pair = (out_pairs_u64 != nullptr)
                           ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
                           : nullptr;

  if (tid == 0) {
    const int32_t nv =
        mode_b ? n_local
               : idx_compute_n_scan_mode_a(seq, vis_limit, n_local, seq_olb,
                                           per_blk, pb_shift, pb_mask);
    s_state[3] = static_cast<uint32_t>(nv);
  }
  __syncthreads();

  const int32_t n_scan = static_cast<int32_t>(s_state[3]);
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);
  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
  const bool use_reg =
      kAllowRegCache && vec_ok && (n_vec_ceil <= kMaxRegIters * kThreads);
  const int32_t n_iters = (n_vec_ceil + kThreads - 1) / kThreads;

  [[maybe_unused]] IdxRegBuf<kAllowRegCache> reg;
  if constexpr (kAllowRegCache) {
    if (use_reg) {
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        int32_t cb_unused = 0;
        reg.v[it] =
            (it < n_iters)
                ? idx_load_local_u4(s_vec, s_row, row_cb, it * kThreads + tid,
                                    n_vec, n_vec_ceil, n_scan, vis_limit,
                                    mode_b, cb_unused)
                : make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      }
    }
  }

  auto scan_scores = [&](auto on_u4, auto on_u16) {
    if (use_reg) {
      if constexpr (kAllowRegCache) {
#pragma unroll
        for (int it = 0; it < kMaxRegIters; ++it) {
          if (it < n_iters) on_u4(reg.v[it]);
        }
      }
    } else if (vec_ok) {
      for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
        int32_t cb_unused = 0;
        on_u4(idx_load_local_u4(s_vec, s_row, row_cb, base + tid, n_vec,
                                n_vec_ceil, n_scan, vis_limit, mode_b,
                                cb_unused));
      }
    } else {
      for (int32_t base = 0; base < n_scan; base += kThreads) {
        const int32_t col = base + tid;
        uint32_t raw = 0xFC00u;
        if (col < n_scan) {
          bool ok = true;
          if (mode_b) {
            const int32_t cb = __ldg(row_cb + (col >> 3));
            ok = (cb >= 0 && cb * 8 + (col & 7) < vis_limit);
          }
          if (ok) {
            raw = static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)));
          }
        }
        on_u16(raw);
      }
    }
  };

  uint32_t pivot = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all_valid = false;

  // Pass 1 (upper 8 bits): warp-group-banked histogram + 2-barrier select.
  {
    uint4* wz = reinterpret_cast<uint4*>(s_whist);
    constexpr int kZeroU4 = (kHistGroups * 256) >> 2;
#pragma unroll
    for (int i = tid; i < kZeroU4; i += kThreads) {
      wz[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    auto p1_u16 = [&](uint32_t raw) {
      const uint32_t key = idx_fp16_to_ord_key(raw);
      idx_hist_add_u32(s_whist[wg], key >> 8, key != 0u, lane);
    };
    auto p1_u4 = [&](uint4 v) {
      if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                      v.z == kNegInf2 && v.w == kNegInf2)) {
        return;
      }
      p1_u16(v.x & 0xFFFFu); p1_u16(v.x >> 16);
      p1_u16(v.y & 0xFFFFu); p1_u16(v.y >> 16);
      p1_u16(v.z & 0xFFFFu); p1_u16(v.z >> 16);
      p1_u16(v.w & 0xFFFFu); p1_u16(v.w >> 16);
    };
    scan_scores(p1_u4, p1_u16);
    __syncthreads();

    uint32_t b = 0u, val = 0u;
    if (warp < 8) {
      b = 255u - static_cast<uint32_t>(tid);
#pragma unroll
      for (int w = 0; w < kHistGroups; ++w) val += s_whist[w][b];
    }
    idx_select_256_desc(val, b, rem, tid, warp, lane, s_warp_counts, s_state);
    if (s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all_valid = true;
    } else {
      const uint32_t hi_bin = s_state[0];
      rem = s_state[1];
      // Pass 2 (lower 8 bits): sparse 1 KiB histogram + 1-warp select.
      if (tid < 256) s_whist[0][tid] = 0u;
      __syncthreads();

      auto p2_u16 = [&](uint32_t raw) {
        const uint32_t key = idx_fp16_to_ord_key(raw);
        if (key != 0u && (key >> 8) == hi_bin) {
          atomicAdd(&s_whist[0][key & 0xFFu], 1u);
        }
      };
      auto p2_u4 = [&](uint4 v) {
        p2_u16(v.x & 0xFFFFu); p2_u16(v.x >> 16);
        p2_u16(v.y & 0xFFFFu); p2_u16(v.y >> 16);
        p2_u16(v.z & 0xFFFFu); p2_u16(v.z >> 16);
        p2_u16(v.w & 0xFFFFu); p2_u16(v.w >> 16);
      };
      scan_scores(p2_u4, p2_u16);
      __syncthreads();
      idx_select_256_desc_1warp(s_whist[0], hi_bin << 8, rem, warp, lane,
                                s_state);
      pivot = s_state[0];
      rem = s_state[1];
    }
  }

  const uint32_t gt_total = take_all_valid
                                ? static_cast<uint32_t>(topk)
                                : (static_cast<uint32_t>(topk) - rem);
  const uint32_t eq_need = take_all_valid ? 0u : rem;
  uint32_t gt_done = 0u, eq_done = 0u;

  if (use_reg) {
    if constexpr (kAllowRegCache) {
      // Deterministic per-iteration CTA prefix scan: exact ascending-column
      // tie-breaking with explicit constant reg.v[0..4] (zero lmem spill!).
      auto emit_iter = [&](int it, uint4 v) {
        if (it >= n_iters || (gt_done >= gt_total && eq_done >= eq_need)) return;
        uint32_t g8 = 0u, e8 = 0u;
        auto chk = [&](uint32_t raw, uint32_t bit) {
          const uint32_t key = idx_fp16_to_ord_key(raw);
          if (key != 0u) {
            if (take_all_valid || key > pivot) g8 |= (1u << bit);
            else if (key == pivot) e8 |= (1u << bit);
          }
        };
        chk(v.x & 0xFFFFu, 0u); chk(v.x >> 16, 1u);
        chk(v.y & 0xFFFFu, 2u); chk(v.y >> 16, 3u);
        chk(v.z & 0xFFFFu, 4u); chk(v.z >> 16, 5u);
        chk(v.w & 0xFFFFu, 6u); chk(v.w >> 16, 7u);

        uint32_t loc_gt = 0u, loc_eq = 0u;
        idx_cta_scan_pair<kThreads>(
            static_cast<uint32_t>(__popc(g8)),
            static_cast<uint32_t>(__popc(e8)), warp, lane, s_whist[0],
            s_whist[0] + 32, &s_state[2], &s_state[3], loc_gt, loc_eq);
        uint32_t gt_pos = gt_done + loc_gt;
        uint32_t eq_pos = eq_done + loc_eq;
        gt_done += s_state[2];
        eq_done += s_state[3];

        if (((g8 != 0u) && (gt_pos < gt_total)) ||
            ((e8 != 0u) && (eq_pos < eq_need))) {
          const int32_t vi = it * kThreads + tid;
          const int32_t cb = mode_b ? __ldg(row_cb + vi) : 0;
          auto emit_m8 = [&](uint32_t m8, uint32_t pos, uint32_t base_dst,
                             uint32_t lim) {
            while (m8 != 0u && pos < lim) {
              const int sub = __ffs(m8) - 1;
              m8 &= (m8 - 1u);
              const uint32_t word =
                  (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
              const uint32_t raw = (sub & 1) ? (word >> 16) : (word & 0xFFFFu);
              const uint32_t key =
                  (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
              const int32_t gid = idx_resolve_local_gid(
                  (vi << 3) + sub, cb, seq_olb, per_blk, pb_shift, pb_mask,
                  mode_b);
              idx_emit_local_item(out_id, out_pair, base_dst + pos, gid, key);
              ++pos;
            }
          };
          emit_m8(g8, gt_pos, 0u, gt_total);
          emit_m8(e8, eq_pos, gt_total, eq_need);
        }
        __syncthreads();
      };
      emit_iter(0, reg.v[0]);
      emit_iter(1, reg.v[1]);
      emit_iter(2, reg.v[2]);
      emit_iter(3, reg.v[3]);
      emit_iter(4, reg.v[4]);
    }
  } else {
    idx_emit_streaming_local<kThreads>(
        s_row, s_vec, seq_olb, row_cb, out_id, out_pair, s_whist[0], s_state,
        n_scan, n_vec, n_vec_ceil, vis_limit, per_blk, pb_shift, pb_mask,
        mode_b, vec_ok, take_all_valid, pivot, gt_total, eq_need, tid, warp,
        lane, gt_done, eq_done);
  }
  const uint32_t written = min(gt_done, gt_total) + min(eq_done, eq_need);
  for (uint32_t p = written + static_cast<uint32_t>(tid);
       p < static_cast<uint32_t>(topk); p += kThreads) {
    idx_emit_local_item(out_id, out_pair, p, -1, 0u);
  }
}

__global__ __launch_bounds__(1024, 1) void mla_index_topk_local_reg_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    const int32_t* __restrict__ cand_blocks, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio,
    int32_t elem_group_size, int32_t num_cand_blocks, int32_t topk) {
  idx_local_radix_body<1024, 16, true>(
      scores_fp16, token_to_seq, positions, owned_lb, owned_counts, cand_blocks,
      out_topk_i32, out_pairs_u64, score_stride, max_owned_blocks,
      page_size_comp, ratio, elem_group_size, num_cand_blocks, topk);
}

// ============================================================================
// 2b. Prefill Raw-10-Bit + 6-Bit Helpers & Kernels (num_rows > 32, 0B spill):
//     Mode A, elem_group_size == 1, topk <= 2048, 16B-aligned stride%8 == 0.
// ============================================================================

template <int kLanes = 32>
__device__ __forceinline__ uint32_t idx_wscan(uint32_t v, int lane) {
#pragma unroll
  for (int o = 1; o < kLanes; o <<= 1) { const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, o); if (lane >= o) v += n; }
  return v;
}

__device__ __forceinline__ void idx_sel64_1w(const uint32_t* __restrict__ h6, uint32_t p10o, uint32_t rem6, int warp, int lane, uint32_t* __restrict__ st) {
  if (warp == 0) {
    const uint32_t bh = 63u - lane, vh = h6[bh], ih = idx_wscan(vh, lane);
    if (ih - vh < rem6 && ih >= rem6) { st[0] = (p10o << 6) | bh; st[1] = rem6 - (ih - vh); }
    const uint32_t acc = __shfl_sync(0xFFFFFFFFu, ih, 31);
    if (acc < rem6) {
      const uint32_t bl = 31u - lane, vl = h6[bl], il = idx_wscan(vl, lane);
      if (acc + il - vl < rem6 && acc + il >= rem6) { st[0] = (p10o << 6) | bl; st[1] = rem6 - (acc + il - vl); }
    }
  }
  __syncthreads();
}

template <int kT>
__device__ __forceinline__ void idx_h10_sel(uint32_t c0, uint32_t c1, uint32_t br0, uint32_t br1, uint32_t tgt, int warp, int lane, uint32_t* sw, uint32_t* st) {
  constexpr int kW = kT >> 5;
  const uint32_t val = (kT == 512) ? (c0 + c1) : c0, inc = idx_wscan(val, lane);
  if (lane == 31) sw[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wc = (lane < kW) ? sw[lane] : 0u, wi = idx_wscan<kW>(wc, lane);
    if (lane < kW) sw[lane] = wi - wc;
    if (lane == kW - 1) st[2] = wi;
  }
  __syncthreads();
  const uint32_t ti = inc + sw[warp], te = ti - val;
  if (st[2] > tgt && te < tgt && ti >= tgt) {
    if (kT == 1024 || te + c0 >= tgt) { st[0] = br0; st[1] = tgt - te; st[3] = c0; }
    else { st[0] = br1; st[1] = tgt - (te + c0); st[3] = c1; }
  }
  __syncthreads();
}

template <int kT>
__device__ __forceinline__ void idx_wtot_pair(uint32_t gc, uint32_t ec, int warp, int lane, uint32_t* swg, uint32_t* swe, uint32_t* stg, uint32_t* ste) {
  constexpr int kW = kT >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { gc += __shfl_xor_sync(0xFFFFFFFFu, gc, o); ec += __shfl_xor_sync(0xFFFFFFFFu, ec, o); }
  if (lane == 0) { swg[warp] = gc; swe[warp] = ec; }
  __syncthreads();
  if (warp == 0) {
    const uint32_t wg = (lane < kW) ? swg[lane] : 0u, we = (lane < kW) ? swe[lane] : 0u;
    const uint32_t ig = idx_wscan<kW>(wg, lane), ie = idx_wscan<kW>(we, lane);
    if (lane < kW) { swg[lane] = ig - wg; swe[lane] = ie - we; }
    if (lane == kW - 1) { *stg = ig; *ste = ie; }
  }
  __syncthreads();
}

__device__ __forceinline__ void idx_emit_u4_m(uint4 v, uint32_t m8, uint32_t p, uint32_t base, uint32_t lim, int32_t col0, const int32_t* solb, int32_t psc, int32_t psh, int32_t pmk, uint64_t* sout) {
  while (m8 && p < lim) {
    const int sub = __ffs(m8) - 1; m8 &= (m8 - 1u);
    const uint32_t w = (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
    const uint32_t r = (sub & 1) ? (w >> 16) : (w & 0xFFFFu), k = (r ^ ((r & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
    sout[base + (p++)] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(idx_resolve_local_gid(col0 + sub, 0, solb, psc, psh, pmk, false));
  }
}

template <int kT>
__device__ __forceinline__ void idx_flush_smem(const uint64_t* __restrict__ sout, int32_t* __restrict__ oi0, uint64_t* __restrict__ op0, int32_t row, uint32_t wr, uint32_t tgt, int tid) {
  __syncthreads();
  const int64_t roff = static_cast<int64_t>(row) * static_cast<int64_t>(tgt);
  if (op0) {
    uint64_t* op = op0 + roff;
    if (((reinterpret_cast<uintptr_t>(op) & 15u) == 0u) && ((tgt & 1u) == 0u)) {
      for (uint32_t p2 = tid; p2 < (tgt >> 1); p2 += kT)
        reinterpret_cast<ulonglong2*>(op)[p2] = make_ulonglong2(((p2 << 1) < wr) ? sout[p2 << 1] : 0ull, (((p2 << 1) + 1u) < wr) ? sout[(p2 << 1) + 1u] : 0ull);
    } else for (uint32_t p = tid; p < tgt; p += kT) op[p] = (p < wr) ? sout[p] : 0ull;
  }
  if (oi0) {
    int32_t* oi = oi0 + roff;
    if (((reinterpret_cast<uintptr_t>(oi) & 15u) == 0u) && ((tgt & 3u) == 0u)) {
      for (uint32_t p4 = tid; p4 < (tgt >> 2); p4 += kT) {
        const uint32_t i0 = p4 << 2;
        reinterpret_cast<int4*>(oi)[p4] = make_int4(
            (i0 + 0u < wr) ? static_cast<int32_t>(sout[i0 + 0u] & 0xFFFFFFFFu) : -1, (i0 + 1u < wr) ? static_cast<int32_t>(sout[i0 + 1u] & 0xFFFFFFFFu) : -1,
            (i0 + 2u < wr) ? static_cast<int32_t>(sout[i0 + 2u] & 0xFFFFFFFFu) : -1, (i0 + 3u < wr) ? static_cast<int32_t>(sout[i0 + 3u] & 0xFFFFFFFFu) : -1);
      }
    } else for (uint32_t p = tid; p < tgt; p += kT) oi[p] = (p < wr) ? static_cast<int32_t>(sout[p] & 0xFFFFFFFFu) : -1;
  }
}

template <int kT, int kMaxReg>
__device__ __forceinline__ void idx_local_raw10_pf_body(
    const __half* __restrict__ scores_fp16, const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb, const int32_t* __restrict__ owned_counts, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride, int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio, int32_t topk) {
  constexpr int kW = kT >> 5;
  constexpr uint32_t kNI2 = 0xFC00FC00u;
  __shared__ union { uint32_t h10[4][1024]; uint64_t out_p[2048]; } s_mem;
  __shared__ uint32_t s_h6[64], s_wgt[kW], s_weq[kW], s_st[4];
  __shared__ int32_t s_meta[6];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    const int32_t seq = __ldg(token_to_seq + row), pos = __ldg(positions + row), vlim = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
    const int32_t psh = ((page_size_comp & (page_size_comp - 1)) == 0) ? idx_topk_pow2_shift(page_size_comp) : -1;
    const int32_t nloc = (seq >= 0) ? min(__ldg(owned_counts + seq) * page_size_comp, score_stride) : 0;
    const int32_t* solb = (seq >= 0) ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks) : nullptr;
    const int32_t ns = idx_compute_n_scan_mode_a(seq, vlim, nloc, solb, page_size_comp, psh, page_size_comp - 1);
    s_meta[0] = ns; s_meta[1] = vlim; s_meta[2] = seq; s_meta[3] = psh; s_meta[4] = page_size_comp - 1; s_meta[5] = (((ns + 7) >> 3) + kW - 1) / kW;
  }
  __syncthreads();
  const uint32_t target = static_cast<uint32_t>(topk);
  const int32_t n_scan = s_meta[0], n_vec = n_scan >> 3, n_vc = (n_scan + 7) >> 3;
  auto load_v = [&](const uint4* sv, int32_t vi, int32_t lim) -> uint4 {
    if (vi >= lim) return make_uint4(kNI2, kNI2, kNI2, kNI2);
    const uint4 v = __ldg(sv + vi);
    return (vi < n_vec) ? v : idx_mask_tail_u4(v, n_scan - (vi << 3));
  };
  if (n_scan <= topk) {  // Zero-histogram fast-path (n_vc <= 256 <= kT): 1 vector load/thread.
    uint4 v = make_uint4(kNI2, kNI2, kNI2, kNI2);
    uint32_t m8 = 0u;
    if (tid < n_vc) {
      v = load_v(reinterpret_cast<const uint4*>(scores_fp16 + static_cast<int64_t>(row) * score_stride), tid, n_vc);
      auto ok = [&](uint32_t r, uint32_t b) { if ((r & 0x7FFFu) <= 0x7C00u && r != 0xFC00u) m8 |= (1u << b); };
      ok(v.x & 0xFFFFu, 0u); ok(v.x >> 16, 1u); ok(v.y & 0xFFFFu, 2u); ok(v.y >> 16, 3u); ok(v.z & 0xFFFFu, 4u); ok(v.z >> 16, 5u); ok(v.w & 0xFFFFu, 6u); ok(v.w >> 16, 7u);
    }
    const uint32_t pos = idx_cta_scan_u32<kT>(__popc(m8), warp, lane, s_wgt, &s_st[2]);
    if (m8) idx_emit_u4_m(v, m8, pos, 0u, target, tid << 3, owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks, page_size_comp, s_meta[3], s_meta[4], s_mem.out_p);
    idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row, min(s_st[2], target), target, tid);
    return;
  }
  auto add_p1_v = [&](uint32_t* mh, uint4 v) {
    auto aw = [&](uint32_t w) {
      const uint32_t r0 = w & 0xFFFFu, r1 = w >> 16;
      if (__builtin_expect(((r0 & 0x7C00u) != 0x7C00u) && ((r1 & 0x7C00u) != 0x7C00u), 1)) { atomicAdd(&mh[r0 >> 6], 1u); atomicAdd(&mh[r1 >> 6], 1u); }
      else { if ((r0 & 0x7FFFu) <= 0x7C00u && r0 != 0xFC00u) atomicAdd(&mh[r0 >> 6], 1u); if ((r1 & 0x7FFFu) <= 0x7C00u && r1 != 0xFC00u) atomicAdd(&mh[r1 >> 6], 1u); }
    };
    aw(v.x); aw(v.y); aw(v.z); aw(v.w);
  };
  auto add_p2_v = [&](uint4 v, uint32_t rp10, bool negp) {
    auto a6 = [&](uint32_t r) { if ((r >> 6) == rp10 && (rp10 != 0x1F0u || r == 0x7C00u)) atomicAdd(&s_h6[negp ? ((~r) & 63u) : (r & 63u)], 1u); };
    a6(v.x & 0xFFFFu); a6(v.x >> 16); a6(v.y & 0xFFFFu); a6(v.y >> 16); a6(v.z & 0xFFFFu); a6(v.z >> 16); a6(v.w & 0xFFFFu); a6(v.w >> 16);
  };
  auto select_r10 = [&]() {
    auto lrb = [&](uint32_t idx, uint32_t& br) -> uint32_t {
      if (idx > 992u) { br = 0x3FFu; return 0u; }
      br = (idx <= 496u) ? (0x1F0u - idx) : (0x200u + (idx - 497u));
      return s_mem.h10[0][br] + s_mem.h10[1][br] + s_mem.h10[2][br] + s_mem.h10[3][br];
    };
    uint32_t br0 = 0u, br1 = 0u;
    const uint32_t c0 = lrb((kT == 512) ? (tid << 1) : tid, br0), c1 = (kT == 512) ? lrb((tid << 1) + 1u, br1) : 0u;
    idx_h10_sel<kT>(c0, c1, br0, br1, target, warp, lane, s_wgt, s_st);
  };
  for (int i = tid; i < 1024; i += kT) reinterpret_cast<uint4*>(s_mem.h10)[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 64) s_h6[tid] = 0u;
  if (tid < 4) s_st[tid] = 0u;
  if (n_vc > kMaxReg * kT) {  // Early-return streaming fallback (> 32K/40K keys).
    __syncthreads();
    const __half* sr = scores_fp16 + static_cast<int64_t>(row) * score_stride;
    const uint4* sv = reinterpret_cast<const uint4*>(sr);
    for (int32_t vi = tid; vi < n_vc; vi += kT) add_p1_v(s_mem.h10[warp & 3], load_v(sv, vi, n_vc));
    __syncthreads(); select_r10();
    const bool ta = (s_st[2] <= target);
    uint32_t piv = 0u, gtot = target, eneed = 0u;
    if (!ta) {
      const uint32_t rp10 = s_st[0], r6 = s_st[1], p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
      for (int32_t vi = tid; vi < n_vc; vi += kT) add_p2_v(load_v(sv, vi, n_vc), rp10, rp10 >= 0x200u);
      __syncthreads(); idx_sel64_1w(s_h6, p10o, r6, warp, lane, s_st);
      piv = s_st[0]; eneed = s_st[1]; gtot = target - eneed;
    }
    int32_t* oi = out_topk_i32 ? (out_topk_i32 + static_cast<int64_t>(row) * topk) : nullptr;
    uint64_t* op = out_pairs_u64 ? (out_pairs_u64 + static_cast<int64_t>(row) * topk) : nullptr;
    const int32_t* solb = (s_meta[2] >= 0) ? (owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks) : nullptr;
    uint32_t gd = 0u, ed = 0u;
    idx_emit_streaming_local<kT>(sr, sv, solb, nullptr, oi, op, s_mem.h10[0], s_st, n_scan, n_vec, n_vc, s_meta[1], page_size_comp, s_meta[3], s_meta[4], false, true, ta, piv, gtot, eneed, tid, warp, lane, gd, ed);
    for (uint32_t p = min(gd, gtot) + min(ed, eneed) + tid; p < target; p += kT) idx_emit_local_item(oi, op, p, -1, 0u);
    return;
  }
  uint4 reg[kMaxReg];  // Register-cached 1-pass HBM path (<= 32,768 @ 512t / <= 40,960 @ 1024t; 0B spill).
  {
    const int32_t wb = min(warp * s_meta[5], n_vc), we = min(wb + s_meta[5], n_vc);
    const uint4* sv = reinterpret_cast<const uint4*>(scores_fp16 + static_cast<int64_t>(row) * score_stride);
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) reg[it] = load_v(sv, wb + it * 32 + lane, we);
  }
  __syncthreads();
  const int32_t w_iters = (min(min(warp * s_meta[5], n_vc) + s_meta[5], n_vc) - min(warp * s_meta[5], n_vc) + 31) >> 5;
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) if (it < w_iters) add_p1_v(s_mem.h10[warp & 3], reg[it]);
  __syncthreads(); select_r10();
  uint32_t pivot = 0u, gt_total = target, eq_need = 0u;
  if (s_st[2] > target) {
    const uint32_t rp10 = s_st[0], rem6 = s_st[1], p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) if (it < w_iters) add_p2_v(reg[it], rp10, rp10 >= 0x200u);
    __syncthreads(); idx_sel64_1w(s_h6, p10o, rem6, warp, lane, s_st);
    pivot = s_st[0]; eq_need = s_st[1]; gt_total = target - eq_need;
  }
  const bool pos_p = (pivot >= 0x8000u);  // pivot == 0u encodes take_all (valid ord_key >= 0x0400).
  const uint32_t pr = pivot - 0x8000u;
  uint64_t gm64 = 0ull, em64 = 0ull;
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) if (it < w_iters) {
    const uint4 v = reg[it]; uint32_t g8 = 0u, e8 = 0u;
    auto chk = [&](uint32_t r, uint32_t b) {
      if (__builtin_expect(pos_p, 1)) { if (r <= 0x7C00u) { if (r > pr) g8 |= (1u << b); else if (r == pr) e8 |= (1u << b); } }
      else { const uint32_t k = idx_fp16_to_ord_key(r); if (k != 0u) { if (k > pivot) g8 |= (1u << b); else if (k == pivot) e8 |= (1u << b); } }
    };
    chk(v.x & 0xFFFFu, 0u); chk(v.x >> 16, 1u); chk(v.y & 0xFFFFu, 2u); chk(v.y >> 16, 3u); chk(v.z & 0xFFFFu, 4u); chk(v.z >> 16, 5u); chk(v.w & 0xFFFFu, 6u); chk(v.w >> 16, 7u);
    gm64 |= (static_cast<uint64_t>(g8) << (it * 8)); em64 |= (static_cast<uint64_t>(e8) << (it * 8));
  }
  idx_wtot_pair<kT>(__popcll(gm64), __popcll(em64), warp, lane, s_wgt, s_weq, &s_st[2], &s_st[3]);
  uint32_t w_gp = s_wgt[warp], w_ep = s_weq[warp];
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) if (w_gp < gt_total || w_ep < eq_need) {
    const uint32_t g8 = (gm64 >> (it * 8)) & 0xFFu, e8 = (em64 >> (it * 8)) & 0xFFu;
    if (!__any_sync(0xFFFFFFFFu, (g8 | e8) != 0u)) continue;
    const uint32_t cg = __popc(g8), ce = __popc(e8), ig = idx_wscan(cg, lane), ie = idx_wscan(ce, lane);
    const uint32_t gp = w_gp + ig - cg, ep = w_ep + ie - ce;
    w_gp += __shfl_sync(0xFFFFFFFFu, ig, 31); w_ep += __shfl_sync(0xFFFFFFFFu, ie, 31);
    if ((g8 && gp < gt_total) || (e8 && ep < eq_need)) {
      const int32_t col0 = (min(warp * s_meta[5], n_vc) + it * 32 + lane) << 3;
      const int32_t* solb = owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks;
      idx_emit_u4_m(reg[it], g8, gp, 0u, gt_total, col0, solb, page_size_comp, s_meta[3], s_meta[4], s_mem.out_p);
      idx_emit_u4_m(reg[it], e8, ep, gt_total, eq_need, col0, solb, page_size_comp, s_meta[3], s_meta[4], s_mem.out_p);
    }
  }
  idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row, min(s_st[2], gt_total) + min(s_st[3], eq_need), target, tid);
}

__global__ __launch_bounds__(512, 2) void mla_index_topk_local_pf512_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s, const int32_t* __restrict__ pos, const int32_t* __restrict__ olb, const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi, uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r, int32_t k) {
  idx_local_raw10_pf_body<512, 8>(s, t2s, pos, olb, ocnt, oi, op, ss, mob, psc, r, k);
}
__global__ __launch_bounds__(1024, 1) void mla_index_topk_local_pf1024_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s, const int32_t* __restrict__ pos, const int32_t* __restrict__ olb, const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi, uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r, int32_t k) {
  idx_local_raw10_pf_body<1024, 5>(s, t2s, pos, olb, ocnt, oi, op, ss, mob, psc, r, k);
}

// ============================================================================
// 3. Global DCP Top-K Merge (100% Deterministic Ascending (rank, slot) Ties)
// ============================================================================

template <int kThreads>
__device__ __forceinline__ void idx_smem_bitonic_sort_asc_out(
    int32_t* s_ids, int32_t* out_row, uint32_t written, int32_t topk, int tid,
    int warp, int lane) {
  int32_t n_pow2 = 1;
  while (n_pow2 < topk) n_pow2 <<= 1;
  for (int32_t p = static_cast<int32_t>(written) + tid; p < n_pow2; p += kThreads)
    s_ids[p] = INT_MAX;
  __syncthreads();
  auto warp_bitonic_merge = [&](int32_t v, bool asc, int32_t j_start) {
    for (int32_t j = j_start; j > 0; j >>= 1) {
      const int32_t partner = __shfl_xor_sync(0xFFFFFFFFu, v, j);
      v = ((((lane & j) != 0) == asc)) ? max(v, partner) : min(v, partner);
    }
    return v;
  };
  for (int32_t base = warp * 32; base < n_pow2; base += kThreads) {
    int32_t v = s_ids[base + lane];
#pragma unroll
    for (int32_t k = 2; k <= 32 && k <= n_pow2; k <<= 1)
      v = warp_bitonic_merge(v, (((base + lane) & k) == 0), k >> 1);
    s_ids[base + lane] = v;
  }
  __syncthreads();
  for (int32_t k = 64; k <= n_pow2; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < n_pow2; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = s_ids[i], b = s_ids[ixj];
          const bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) { s_ids[i] = b; s_ids[ixj] = a; }
        }
      }
      __syncthreads();
    }
    const bool final_stage = (k == n_pow2);
    for (int32_t base = warp * 32; base < n_pow2; base += kThreads) {
      const int32_t v = warp_bitonic_merge(s_ids[base + lane], (base & k) == 0, 16);
      if (final_stage) {
        if (base + lane < topk) out_row[base + lane] = (v == INT_MAX) ? -1 : v;
      } else {
        s_ids[base + lane] = v;
      }
    }
    if (!final_stage) __syncthreads();
  }
  if (n_pow2 < 64) {
    for (int32_t p = tid; p < topk; p += kThreads)
      out_row[p] = (s_ids[p] == INT_MAX) ? -1 : s_ids[p];
  }
}

__global__ __launch_bounds__(512, 2) void mla_index_topk_merge_pf512_unsorted_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64, int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size, int32_t topk) {
  constexpr int kT = 512, kW = 16;
  __shared__ union { uint32_t h10[4][1024]; int32_t out_s[2048]; } s_mem;
  __shared__ uint32_t s_h6[64], s_wgt[kW], s_weq[kW], s_st[4];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  reinterpret_cast<uint4*>(s_mem.h10)[tid] = make_uint4(0u, 0u, 0u, 0u);
  reinterpret_cast<uint4*>(s_mem.h10)[tid + 512] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 64) s_h6[tid] = 0u;
  if (tid < 4) s_st[tid] = 0u;
  const int32_t tp2 = topk >> 1, tot2 = dcp_size * tp2, mk2 = tp2 - 1, sh2 = ((tp2 & (tp2 - 1)) == 0) ? idx_topk_pow2_shift(tp2) : -1;
  const int32_t w_per = (tot2 + kW - 1) / kW, wb = min(warp * w_per, tot2), we = min(wb + w_per, tot2), wi = (we - wb + 31) >> 5;
  const ulonglong2* bv2 = reinterpret_cast<const ulonglong2*>(gathered_pairs_u64);
  ulonglong2 u[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int32_t pi = wb + it * 32 + lane;
    if (pi < we) {
      const int32_t r = (sh2 >= 0) ? (pi >> sh2) : (pi / tp2), j2 = (sh2 >= 0) ? (pi & mk2) : (pi - r * tp2);
      u[it] = __ldg(bv2 + (static_cast<int64_t>(r) * num_rows + row) * tp2 + j2);
    } else u[it] = make_ulonglong2(0ull, 0ull);
  }
  __syncthreads();
  uint32_t* mh = s_mem.h10[warp & 3];
#pragma unroll
  for (int it = 0; it < 8; ++it) if (it < wi) {
    if (u[it].x) atomicAdd(&mh[(static_cast<uint32_t>(u[it].x >> 32) >> 6) & 0x3FFu], 1u);
    if (u[it].y) atomicAdd(&mh[(static_cast<uint32_t>(u[it].y >> 32) >> 6) & 0x3FFu], 1u);
  }
  __syncthreads();
  const uint32_t b1 = 1023u - (tid << 1), b0 = b1 - 1u, tgt = static_cast<uint32_t>(topk);
  idx_h10_sel<kT>(s_mem.h10[0][b1] + s_mem.h10[1][b1] + s_mem.h10[2][b1] + s_mem.h10[3][b1],
                  s_mem.h10[0][b0] + s_mem.h10[1][b0] + s_mem.h10[2][b0] + s_mem.h10[3][b0], b1, b0, tgt, warp, lane, s_wgt, s_st);
  const bool ta = (s_st[2] <= tgt), ex10 = (!ta) && (s_st[1] == s_st[3]);
  const uint32_t p10 = s_st[0], r6 = s_st[1];
  uint32_t piv = ex10 ? (p10 << 6) : 0u, gtot = tgt, eneed = 0u;
  if (!ta && !ex10) {
#pragma unroll
    for (int it = 0; it < 8; ++it) if (it < wi) {
      if (u[it].x && ((static_cast<uint32_t>(u[it].x >> 32) >> 6) == p10)) atomicAdd(&s_h6[static_cast<uint32_t>(u[it].x >> 32) & 63u], 1u);
      if (u[it].y && ((static_cast<uint32_t>(u[it].y >> 32) >> 6) == p10)) atomicAdd(&s_h6[static_cast<uint32_t>(u[it].y >> 32) & 63u], 1u);
    }
    __syncthreads(); idx_sel64_1w(s_h6, p10, r6, warp, lane, s_st);
    piv = s_st[0]; eneed = s_st[1]; gtot = tgt - eneed;
  }
  uint32_t gm = 0u, em = 0u;
#pragma unroll
  for (int it = 0; it < 8; ++it) if (it < wi) {
    auto chk = [&](uint64_t p, int b) { if (p) { const uint32_t k = p >> 32; if (ta || (ex10 ? (k >= piv) : (k > piv))) gm |= (1u << b); else if (!ex10 && k == piv) em |= (1u << b); } };
    chk(u[it].x, it * 2); chk(u[it].y, it * 2 + 1);
  }
  const uint32_t mgt = __popc(gm), meq = __popc(em);
  idx_wtot_pair<kT>(mgt, meq, warp, lane, s_wgt, s_weq, &s_st[2], &s_st[3]);
  uint32_t gp = s_wgt[warp] + idx_wscan(mgt, lane) - mgt;
  if (gm) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      if ((gm & (1u << (it * 2))) && gp < gtot) s_mem.out_s[gp++] = static_cast<int32_t>(u[it].x & 0xFFFFFFFFu);
      if ((gm & (1u << (it * 2 + 1))) && gp < gtot) s_mem.out_s[gp++] = static_cast<int32_t>(u[it].y & 0xFFFFFFFFu);
    }
  }
  if (eneed > 0u) {
    uint32_t wep = s_weq[warp];
#pragma unroll
    for (int it = 0; it < 8; ++it) if (it < wi && wep < eneed) {
      const uint32_t e2 = (em >> (it * 2)) & 3u;
      if (!__any_sync(0xFFFFFFFFu, e2 != 0u)) continue;
      const uint32_t ce = __popc(e2), ie = idx_wscan(ce, lane);
      uint32_t ep = wep + ie - ce; wep += __shfl_sync(0xFFFFFFFFu, ie, 31);
      if ((e2 & 1u) && ep < eneed) s_mem.out_s[gtot + (ep++)] = static_cast<int32_t>(u[it].x & 0xFFFFFFFFu);
      if ((e2 & 2u) && ep < eneed) s_mem.out_s[gtot + (ep++)] = static_cast<int32_t>(u[it].y & 0xFFFFFFFFu);
    }
  }
  __syncthreads();
  const uint32_t wr = min(s_st[2], gtot) + min(s_st[3], eneed);
  int32_t* orow = out_topk_i32 + static_cast<int64_t>(row) * topk;
  if (((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u) && ((topk & 3) == 0)) {
    const uint32_t p4 = static_cast<uint32_t>(tid << 2);
    if (p4 < tgt) reinterpret_cast<int4*>(orow)[tid] = make_int4(
        (p4 + 0u < wr) ? s_mem.out_s[p4 + 0u] : -1, (p4 + 1u < wr) ? s_mem.out_s[p4 + 1u] : -1,
        (p4 + 2u < wr) ? s_mem.out_s[p4 + 2u] : -1, (p4 + 3u < wr) ? s_mem.out_s[p4 + 3u] : -1);
  } else for (uint32_t p = tid; p < tgt; p += kT) orow[p] = (p < wr) ? s_mem.out_s[p] : -1;
}

template <bool SortAsc>
__global__
__launch_bounds__(1024, 1) void mla_index_topk_merge_reg_unsorted_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64,
    int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size,
    int32_t topk) {
  constexpr int kThreads = 1024;

  __shared__ union {
    uint32_t hist11[2048];
    int32_t out_ids[2048];
  } s_buf;
  __shared__ uint32_t s_hist5[32];
  __shared__ uint32_t s_warp_counts[32];
  __shared__ uint32_t s_warp_eq[32];
  __shared__ uint32_t s_state[6];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t total_in = dcp_size * topk;
  const uint32_t target = static_cast<uint32_t>(topk);
  int32_t* out_row = out_topk_i32 + static_cast<int64_t>(row) * topk;

  const bool tk_pow2 = ((topk & (topk - 1)) == 0);
  const int32_t tk_shift = tk_pow2 ? idx_topk_pow2_shift(topk) : -1;
  const int32_t tk_mask = topk - 1;
  const bool vec2_ok =
      ((reinterpret_cast<uintptr_t>(gathered_pairs_u64) & 15u) == 0u) &&
      ((topk & 1) == 0);

  uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
  if (vec2_ok) {
    const int32_t topk_p2 = topk >> 1;
    const int32_t total_p2 = total_in >> 1;
    const int32_t tk2_shift = (tk_shift > 0) ? (tk_shift - 1) : -1;
    const int32_t tk2_mask = topk_p2 - 1;
    const ulonglong2* base_v2 =
        reinterpret_cast<const ulonglong2*>(gathered_pairs_u64);
    auto load_v2 = [&](int32_t pi) -> ulonglong2 {
      if (pi >= total_p2) return make_ulonglong2(0ull, 0ull);
      const int32_t r = (tk2_shift >= 0) ? (pi >> tk2_shift) : (pi / topk_p2);
      const int32_t j2 =
          (tk2_shift >= 0) ? (pi & tk2_mask) : (pi - r * topk_p2);
      return __ldg(base_v2 +
                   (static_cast<int64_t>(r) * num_rows + row) * topk_p2 + j2);
    };
    const ulonglong2 u0 = load_v2(tid), u1 = load_v2(1024 + tid);
    const ulonglong2 u2 = load_v2(2048 + tid), u3 = load_v2(3072 + tid);
    p0 = u0.x; p1 = u0.y; p2 = u1.x; p3 = u1.y;
    p4 = u2.x; p5 = u2.y; p6 = u3.x; p7 = u3.y;
  } else {
    auto load_p = [&](int32_t idx) -> uint64_t {
      if (idx >= total_in) return 0ull;
      const int32_t r = (tk_shift >= 0) ? (idx >> tk_shift) : (idx / topk);
      const int32_t j = (tk_shift >= 0) ? (idx & tk_mask) : (idx - r * topk);
      return __ldg(gathered_pairs_u64 +
                   (static_cast<int64_t>(r) * num_rows + row) * topk + j);
    };
    p0 = load_p(tid);        p1 = load_p(1024 + tid);
    p2 = load_p(2048 + tid); p3 = load_p(3072 + tid);
    p4 = load_p(4096 + tid); p5 = load_p(5120 + tid);
    p6 = load_p(6144 + tid); p7 = load_p(7168 + tid);
  }

  s_buf.hist11[tid] = 0u;
  s_buf.hist11[tid + 1024] = 0u;
  if (tid < 32) s_hist5[tid] = 0u;
  if (tid < 6) s_state[tid] = 0u;
  __syncthreads();

  auto hist11_p = [&](uint64_t p) {
    const uint32_t key = static_cast<uint32_t>(p >> 32);
    idx_hist_add_u32(s_buf.hist11, (key >> 5) & 0x7FFu, p != 0ull, lane);
  };
  hist11_p(p0); hist11_p(p1);
  if (total_in > 2048) { hist11_p(p2); hist11_p(p3); }
  if (total_in > 4096) { hist11_p(p4); hist11_p(p5); }
  if (total_in > 6144) { hist11_p(p6); hist11_p(p7); }
  __syncthreads();

  const uint32_t b_hi = 2047u - static_cast<uint32_t>(tid << 1);
  const uint32_t b_lo = b_hi - 1u;
  const uint32_t v_hi = s_buf.hist11[b_hi];
  const uint32_t v_lo = s_buf.hist11[b_lo];
  const uint32_t val = v_hi + v_lo;
  uint32_t inc = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  if (lane == 31) s_warp_counts[warp] = inc;
  __syncthreads();

  if (warp == 0) {
    const uint32_t wc = s_warp_counts[lane];
    uint32_t winc = wc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
      if (lane >= off) winc += n;
    }
    s_warp_counts[lane] = winc - wc;
    if (lane == 31) s_state[2] = winc;
  }
  __syncthreads();

  const uint32_t total_valid = s_state[2];
  const uint32_t tot_inc = inc + s_warp_counts[warp];
  const uint32_t tot_exc = tot_inc - val;
  if (total_valid > target && tot_exc < target && tot_inc >= target) {
    if (tot_exc + v_hi >= target) {
      s_state[0] = b_hi; s_state[1] = target - tot_exc; s_state[3] = v_hi;
    } else {
      s_state[0] = b_lo; s_state[1] = target - (tot_exc + v_hi); s_state[3] = v_lo;
    }
  }
  __syncthreads();

  const bool take_all = (total_valid <= target);
  const uint32_t pivot11 = s_state[0];
  const uint32_t rem5 = s_state[1];
  const bool exact_11 = (!take_all) && (rem5 == s_state[3]);

  uint32_t pivot = 0u, gt_total = target, eq_need = 0u;
  if (exact_11) {
    pivot = pivot11 << 5;
  } else if (!take_all) {
    auto hist5_p = [&](uint64_t p) {
      if (p != 0ull) {
        const uint32_t key = static_cast<uint32_t>(p >> 32);
        if ((key >> 5) == pivot11) atomicAdd(&s_hist5[key & 31u], 1u);
      }
    };
    hist5_p(p0); hist5_p(p1);
    if (total_in > 2048) { hist5_p(p2); hist5_p(p3); }
    if (total_in > 4096) { hist5_p(p4); hist5_p(p5); }
    if (total_in > 6144) { hist5_p(p6); hist5_p(p7); }
    __syncthreads();

    if (warp == 0) {
      const uint32_t b5 = 31u - static_cast<uint32_t>(lane);
      const uint32_t v5 = s_hist5[b5];
      uint32_t inc5 = v5;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc5, off);
        if (lane >= off) inc5 += n;
      }
      const uint32_t exc5 = inc5 - v5;
      if (exc5 < rem5 && inc5 >= rem5) {
        s_state[0] = (pivot11 << 5) | b5;
        s_state[1] = rem5 - exc5;
      }
    }
    __syncthreads();
    pivot = s_state[0];
    eq_need = s_state[1];
    gt_total = target - eq_need;
  }

  uint32_t gt_mask = 0u, eq_mask = 0u;
  auto check_p = [&](uint64_t p, uint32_t bit) {
    if (p != 0ull) {
      const uint32_t key = static_cast<uint32_t>(p >> 32);
      if (take_all || (exact_11 ? (key >= pivot) : (key > pivot))) {
        gt_mask |= (1u << bit);
      } else if (!exact_11 && key == pivot) {
        eq_mask |= (1u << bit);
      }
    }
  };
  check_p(p0, 0u); check_p(p1, 1u);
  if (total_in > 2048) { check_p(p2, 2u); check_p(p3, 3u); }
  if (total_in > 4096) { check_p(p4, 4u); check_p(p5, 5u); }
  if (total_in > 6144) { check_p(p6, 6u); check_p(p7, 7u); }

  const bool use_smem_stage = (topk <= 2048);
  int32_t* dst = use_smem_stage ? s_buf.out_ids : out_row;

  // Keep the unsorted merge cheap, but make its slot order independent of
  // warp arrival. The subsequent split-K attention consumes these slots in
  // order. Ties below still use the original (rank, slot) priority.
  uint32_t gt_pos =
      idx_cta_scan_u32<kThreads>(static_cast<uint32_t>(__popc(gt_mask)), warp,
                                 lane, s_warp_counts, &s_state[4]);
  if (gt_mask != 0u) {
    auto emit_gt = [&](uint64_t p, uint32_t bit) {
      if ((gt_mask & (1u << bit)) != 0u && gt_pos < gt_total) {
        dst[gt_pos++] = static_cast<int32_t>(p & 0xFFFFFFFFu);
      }
    };
    emit_gt(p0, 0u); emit_gt(p1, 1u);
    if (total_in > 2048) { emit_gt(p2, 2u); emit_gt(p3, 3u); }
    if (total_in > 4096) { emit_gt(p4, 4u); emit_gt(p5, 5u); }
    if (total_in > 6144) { emit_gt(p6, 6u); emit_gt(p7, 7u); }
  }

  uint32_t eq_done = 0u;
  if (eq_need > 0u) {
    if (vec2_ok) {
      auto emit_eq_pair = [&](uint64_t pa, uint64_t pb, uint32_t e2) {
        if (eq_done >= eq_need) return;
        const uint32_t loc_eq = idx_cta_scan_u32<kThreads>(
            static_cast<uint32_t>(__popc(e2)), warp, lane, s_warp_eq,
            &s_state[5]);
        uint32_t eq_pos = eq_done + loc_eq;
        eq_done += s_state[5];
        if ((e2 & 1u) != 0u && eq_pos < eq_need) {
          dst[gt_total + (eq_pos++)] = static_cast<int32_t>(pa & 0xFFFFFFFFu);
        }
        if ((e2 & 2u) != 0u && eq_pos < eq_need) {
          dst[gt_total + (eq_pos++)] = static_cast<int32_t>(pb & 0xFFFFFFFFu);
        }
      };
      emit_eq_pair(p0, p1, (eq_mask >> 0) & 3u);
      if (total_in > 2048) emit_eq_pair(p2, p3, (eq_mask >> 2) & 3u);
      if (total_in > 4096) emit_eq_pair(p4, p5, (eq_mask >> 4) & 3u);
      if (total_in > 6144) emit_eq_pair(p6, p7, (eq_mask >> 6) & 3u);
    } else {
      auto emit_eq_one = [&](uint64_t px, bool is_eq) {
        if (eq_done >= eq_need) return;
        const uint32_t loc_eq = idx_cta_scan_u32<kThreads>(
            is_eq ? 1u : 0u, warp, lane, s_warp_eq, &s_state[5]);
        const uint32_t eq_pos = eq_done + loc_eq;
        eq_done += s_state[5];
        if (is_eq && eq_pos < eq_need) {
          dst[gt_total + eq_pos] = static_cast<int32_t>(px & 0xFFFFFFFFu);
        }
      };
      emit_eq_one(p0, (eq_mask & 1u) != 0u);
      if (total_in > 1024) emit_eq_one(p1, (eq_mask & 2u) != 0u);
      if (total_in > 2048) emit_eq_one(p2, (eq_mask & 4u) != 0u);
      if (total_in > 3072) emit_eq_one(p3, (eq_mask & 8u) != 0u);
      if (total_in > 4096) emit_eq_one(p4, (eq_mask & 16u) != 0u);
      if (total_in > 5120) emit_eq_one(p5, (eq_mask & 32u) != 0u);
      if (total_in > 6144) emit_eq_one(p6, (eq_mask & 64u) != 0u);
      if (total_in > 7168) emit_eq_one(p7, (eq_mask & 128u) != 0u);
    }
  }
  __syncthreads();

  const uint32_t written = min(s_state[4], gt_total) + min(eq_done, eq_need);
  if constexpr (SortAsc) {
    // Inline 1024-thread hybrid warp-shuffle + SMEM bitonic sort directly on
    // `s_buf.out_ids` (topk <= 2048, zero global reloads of gathered_pairs_u64!).
    idx_smem_bitonic_sort_asc_out<kThreads>(s_buf.out_ids, out_row, written,
                                            topk, tid, warp, lane);
    return;
  }

  if (use_smem_stage) {
    if (((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u) &&
        ((topk & 1) == 0)) {
      const uint32_t p2 = static_cast<uint32_t>(tid << 1);
      if (p2 < target) {
        const int32_t v0 = (p2 < written) ? s_buf.out_ids[p2] : -1;
        const int32_t v1 = (p2 + 1u < written) ? s_buf.out_ids[p2 + 1u] : -1;
        reinterpret_cast<int2*>(out_row)[tid] = make_int2(v0, v1);
      }
    } else {
      for (uint32_t p = static_cast<uint32_t>(tid); p < target; p += kThreads) {
        out_row[p] = (p < written) ? s_buf.out_ids[p] : -1;
      }
    }
  } else {
    for (uint32_t p = written + static_cast<uint32_t>(tid); p < target;
         p += kThreads) {
      out_row[p] = -1;
    }
  }
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_merge_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64,
    int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size,
    int32_t topk, int32_t sort_ascending) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  constexpr int kMaxSort = 2048;

  // Alias warp-private histogram (8 KB) & bitonic sort scratch (8 KB) -> 8 KB SMEM!
  __shared__ union {
    uint32_t whist[kWarps][256];
    int32_t ids[kMaxSort];
  } s_mem;
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t total_in = dcp_size * topk;
  int32_t* out_row = out_topk_i32 + static_cast<int64_t>(row) * topk;

  const bool tk_pow2 = ((topk & (topk - 1)) == 0);
  const int32_t tk_shift = tk_pow2 ? idx_topk_pow2_shift(topk) : -1;
  const int32_t tk_mask = topk - 1;
  auto load_pair = [&](int32_t idx) -> uint64_t {
    const int32_t r = (tk_shift >= 0) ? (idx >> tk_shift) : (idx / topk);
    const int32_t j = (tk_shift >= 0) ? (idx & tk_mask) : (idx - r * topk);
    return __ldg(gathered_pairs_u64 +
                 (static_cast<int64_t>(r) * num_rows + row) * topk + j);
  };

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all = false;

  for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s_mem.whist[w][tid] = 0u;
    __syncthreads();

    for (int32_t idx = tid; idx < total_in; idx += kThreads) {
      const uint64_t p = load_pair(idx);
      if (p != 0ull) {
        const uint32_t key = static_cast<uint32_t>(p >> 32);
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&s_mem.whist[warp][(key >> shift) & 0xFFu], 1u);
        }
      }
    }
    __syncthreads();

    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) val += s_mem.whist[w][b];
    idx_select_256_desc(val, b, rem, tid, warp, lane, s_warp_counts, s_state);

    if (shift == 8 && s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all = true;
      break;
    }

    prefix |= (s_state[0] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_state[1];
  }

  const uint32_t pivot = prefix;
  const bool use_smem_sort = (sort_ascending != 0) && (topk <= kMaxSort);
  int32_t* dst_buf = use_smem_sort ? s_mem.ids : out_row;
  uint32_t out_written = 0u;

  auto collect_merge = [&](bool gt_only) {
    for (int32_t base = 0;
         base < total_in && out_written < static_cast<uint32_t>(topk);
         base += kThreads) {
      const int32_t idx = base + tid;
      uint64_t p = 0ull;
      bool take = false;
      if (idx < total_in) {
        p = load_pair(idx);
        if (p != 0ull) {
          const uint32_t key = static_cast<uint32_t>(p >> 32);
          take = take_all ? true : (gt_only ? (key > pivot) : (key == pivot));
        }
      }
      const uint32_t loc = idx_cta_scan_u32<kThreads>(
          take ? 1u : 0u, warp, lane, s_warp_counts, &s_state[2]);
      const uint32_t dst_p = out_written + loc;
      out_written += s_state[2];
      if (take && dst_p < static_cast<uint32_t>(topk)) {
        dst_buf[dst_p] = static_cast<int32_t>(p & 0xFFFFFFFFu);
      }
      __syncthreads();
    }
  };

  if (take_all) {
    collect_merge(true);
  } else {
    collect_merge(true);
    if (out_written < static_cast<uint32_t>(topk)) collect_merge(false);
  }

  const uint32_t written = min(out_written, static_cast<uint32_t>(topk));
  if (!use_smem_sort) {
    for (uint32_t p = written + static_cast<uint32_t>(tid);
         p < static_cast<uint32_t>(topk); p += kThreads) {
      out_row[p] = -1;
    }
    return;
  }

  idx_smem_bitonic_sort_asc_out<kThreads>(s_mem.ids, out_row, written, topk,
                                          tid, warp, lane);
}

}  // namespace

#include "mla_indexer_topk_pruned.cuh"

extern "C" {

OnecatStatus onecat_attn_mla_index_topk_local(
    const OnecatMlaTopkLocalDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_local: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  const bool mode_b = (desc->cand_blocks != nullptr);
  // A pool of four tokens (ratio 4) only limits the visible columns, which all
  // three local kernels derive as (pos + 1) / ratio. It is taken for token
  // scores in Mode A only: no scorer writes Mode B candidate scores or block
  // maxima (elem_group_size 8) at that ratio, and the kernels map a group of
  // eight to a block as page_size_comp >> 3, which four pools per block lack.
  const bool ratio_supported =
      desc->ratio == 1 || desc->ratio == 2 ||
      (desc->ratio == 4 && !mode_b && desc->elem_group_size == 1);
  if (!desc->scores_fp16 || !desc->token_to_seq || !desc->positions ||
      (!desc->out_topk_i32 && !desc->out_pairs_u64) ||
      desc->score_stride <= 0 || !ratio_supported ||
      (desc->elem_group_size != 1 && desc->elem_group_size != 8) ||
      (!mode_b && (!desc->owned_lb || !desc->owned_counts ||
                   desc->max_owned_blocks <= 0 || desc->page_size_comp <= 0)) ||
      (mode_b && desc->num_cand_blocks <= 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_local: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_local");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool mcta_vec_ok =
      ((reinterpret_cast<uintptr_t>(desc->scores_fp16) & 15u) == 0u) &&
      ((desc->score_stride & 7) == 0);
  const int32_t mcta_limit = (kMctaMaxRows < 32) ? kMctaMaxRows : 32;
  if (!mode_b && desc->elem_group_size == 1 && desc->num_rows <= mcta_limit &&
      desc->score_stride > 4096 && mcta_vec_ok) {
    uint32_t* part_hist = nullptr;
    uint32_t* meta = nullptr;
    onecat::detail::unwrap_mla_topk_mcta_scratch(stream, &part_hist, &meta);
    if (part_hist != nullptr && meta != nullptr) {
      const dim3 split_grid(static_cast<unsigned int>(kMctaSplits),
                            static_cast<unsigned int>(desc->num_rows));
      const __half* s_ptr = static_cast<const __half*>(desc->scores_fp16);
      mla_index_topk_mcta_hist1_kernel<<<split_grid, 256u, 0, cu_stream>>>(
          s_ptr, desc->token_to_seq, desc->positions, desc->owned_lb,
          desc->owned_counts, part_hist, meta, desc->score_stride,
          desc->max_owned_blocks, desc->page_size_comp, desc->ratio);
      mla_index_topk_mcta_hist2_kernel<<<split_grid, 256u, 0, cu_stream>>>(
          s_ptr, part_hist, meta, desc->score_stride, desc->topk);
      mla_index_topk_mcta_emit_kernel<<<split_grid, 256u, 0, cu_stream>>>(
          s_ptr, desc->token_to_seq, desc->owned_lb, part_hist, meta,
          desc->out_topk_i32, desc->out_pairs_u64, desc->score_stride,
          desc->max_owned_blocks, desc->page_size_comp, desc->topk);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_mla_index_topk_local(mcta)");
    }
  }
  if (desc->num_rows > 32 && !mode_b && desc->elem_group_size == 1 && desc->topk <= 2048 && mcta_vec_ok) {
    auto launch_pf = [&](auto fn, unsigned int nth) {
      fn<<<static_cast<unsigned int>(desc->num_rows), nth, 0, cu_stream>>>(
          static_cast<const __half*>(desc->scores_fp16), desc->token_to_seq, desc->positions, desc->owned_lb, desc->owned_counts,
          desc->out_topk_i32, desc->out_pairs_u64, desc->score_stride, desc->max_owned_blocks, desc->page_size_comp, desc->ratio, desc->topk);
    };
    if (desc->num_rows > 80 || desc->score_stride <= 4096) launch_pf(mla_index_topk_local_pf512_kernel, 512u);
    else launch_pf(mla_index_topk_local_pf1024_kernel, 1024u);
  } else {
    mla_index_topk_local_reg_kernel<<<static_cast<unsigned int>(desc->num_rows), 1024u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->scores_fp16), desc->token_to_seq, desc->positions, desc->owned_lb, desc->owned_counts,
        desc->cand_blocks, desc->out_topk_i32, desc->out_pairs_u64, desc->score_stride, desc->max_owned_blocks, desc->page_size_comp,
        desc->ratio, desc->elem_group_size, desc->num_cand_blocks, desc->topk);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_local");
}

OnecatStatus onecat_attn_mla_index_topk_local_pruned(
    const OnecatMlaTopkLocalDesc* desc, const void* blk_max_fp16,
    int32_t blk_max_stride, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_local_pruned: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  if (desc->num_rows > 80 || desc->score_stride <= 40960 ||
      blk_max_fp16 == nullptr || blk_max_stride <= 0 || blk_max_stride > 65536 ||
      desc->cand_blocks != nullptr || desc->elem_group_size != 1 || desc->topk > 512) {
    return onecat_attn_mla_index_topk_local(desc, stream);
  }
  if (!desc->scores_fp16 || !desc->token_to_seq || !desc->positions ||
      (!desc->out_topk_i32 && !desc->out_pairs_u64) ||
      (desc->ratio != 1 && desc->ratio != 2) || !desc->owned_lb ||
      !desc->owned_counts || desc->max_owned_blocks <= 0 || desc->page_size_comp <= 0) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_local_pruned: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_index_topk_local_pruned");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mla_index_topk_local_pruned_kernel<<<static_cast<unsigned int>(desc->num_rows), 512u, 0, cu_stream>>>(
      static_cast<const __half*>(desc->scores_fp16), static_cast<const __half*>(blk_max_fp16),
      desc->token_to_seq, desc->positions, desc->owned_lb, desc->owned_counts, desc->out_topk_i32,
      desc->out_pairs_u64, desc->score_stride, blk_max_stride, desc->max_owned_blocks,
      desc->page_size_comp, desc->ratio, desc->topk);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_index_topk_local_pruned");
}

OnecatStatus onecat_attn_mla_index_topk_merge(
    const OnecatMlaTopkMergeDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_merge: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  if (!desc->gathered_pairs_u64 || !desc->out_topk_i32 || desc->dcp_size <= 0 ||
      desc->dcp_size > 8) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_merge: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->sort_ascending != 0 && desc->topk > 2048) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_merge: sort_ascending requires topk <= 2048");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_merge");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int64_t total_in = static_cast<int64_t>(desc->dcp_size) * desc->topk;
  const unsigned int nrows = static_cast<unsigned int>(desc->num_rows);
  if (desc->sort_ascending == 0 && desc->num_rows > 32 && desc->num_rows <= 4096 &&
      total_in <= 8192 && desc->topk <= 2048 && (desc->topk & 1) == 0 &&
      (reinterpret_cast<uintptr_t>(desc->gathered_pairs_u64) & 15u) == 0u) {
    mla_index_topk_merge_pf512_unsorted_kernel<<<nrows, 512u, 0, cu_stream>>>(
        desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
        desc->dcp_size, desc->topk);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_index_topk_merge(pf512)");
  }
  if (desc->num_rows <= 4096 && total_in <= 8192 &&
      (desc->sort_ascending == 0 || desc->topk <= 2048)) {
    auto fn = (desc->sort_ascending != 0)
                  ? mla_index_topk_merge_reg_unsorted_kernel<true>
                  : mla_index_topk_merge_reg_unsorted_kernel<false>;
    fn<<<nrows, 1024u, 0, cu_stream>>>(desc->gathered_pairs_u64,
                                       desc->out_topk_i32, desc->num_rows,
                                       desc->dcp_size, desc->topk);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_topk_merge(reg1024)");
  }
  mla_index_topk_merge_kernel<<<nrows, 256u, 0, cu_stream>>>(
      desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
      desc->dcp_size, desc->topk, desc->sort_ascending);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_merge");
}

}  // extern "C"

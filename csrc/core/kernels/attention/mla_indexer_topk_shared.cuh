// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: global top-k over sharded scores without exchanging candidates.
//
// Every rank holds the scores of the KV positions it owns, and the attention that follows reads
// only those, so a rank needs the global cut and not the other ranks' entries. Two 256-bin
// histograms per row give the exact cut (upper, then lower byte of the ordered FP16 key):
//   hist1, all-gather, hist2, all-gather, emit.
// 1 KiB a row and rank crosses the links instead of topk pairs of 8 bytes. The result is what
// local top-k and merge select for this rank, in the same order: key, then rank, then column.
#pragma once

#include "mla_indexer_topk_common.cuh"

namespace onecat::sm70::mla_topk_detail {

// Words of a row in `meta`: scores to scan, pivot byte (bit 8: every valid score is taken),
// entries still needed from the pivot byte, own entries above it.
inline constexpr int kSharedMetaWords = 4;

// A count above topk decides like topk + 1, so 16 bits are enough at any context length.
__device__ __forceinline__ uint16_t idx_shared_clamp(uint32_t n, int32_t topk) {
  return static_cast<uint16_t>(min(n, static_cast<uint32_t>(topk) + 1u));
}

__global__ __launch_bounds__(256, 4) void mla_index_shared_hist1_kernel(
    const __half* __restrict__ scores_fp16, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts, uint16_t* __restrict__ out_hist,
    uint32_t* __restrict__ meta, int32_t score_stride, int32_t max_owned_blocks,
    int32_t per_blk, int32_t topk) {
  constexpr int kThreads = 256, kGroups = 8;
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  __shared__ uint32_t s_hist[kGroups][256];
  __shared__ int32_t s_n_scan;

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wg = (tid >> 5) & (kGroups - 1), lane = tid & 31;
  if (tid == 0) {
    const int32_t seq = __ldg(token_to_seq + row), pos = __ldg(positions + row);
    const int32_t vis = (seq >= 0 && pos >= 0) ? pos + 1 : 0;
    const bool pow2 = (per_blk & (per_blk - 1)) == 0;
    const int32_t n_local =
        (seq >= 0) ? min(__ldg(owned_counts + seq) * per_blk, score_stride) : 0;
    const int32_t* olb =
        (seq >= 0) ? owned_lb + static_cast<int64_t>(seq) * max_owned_blocks : nullptr;
    s_n_scan = idx_compute_n_scan_mode_a(
        seq, vis, n_local, olb, per_blk, pow2 ? idx_topk_pow2_shift(per_blk) : -1, per_blk - 1);
    meta[static_cast<size_t>(row) * kSharedMetaWords] = static_cast<uint32_t>(s_n_scan);
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g) s_hist[g][tid] = 0u;
  __syncthreads();

  const int32_t n_scan = s_n_scan, n_vec = n_scan >> 3, n_ceil = (n_scan + 7) >> 3;
  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
  auto add = [&](uint32_t raw) {
    const uint32_t key = idx_fp16_to_ord_key(raw);
    idx_hist_add_u32(s_hist[wg], key >> 8, key != 0u, lane);
  };
  for (int32_t base = 0; base < n_ceil; base += kThreads) {
    const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, base + tid, n_ceil, n_vec, n_scan);
    if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 && v.z == kNegInf2 &&
                                    v.w == kNegInf2)) {
      continue;
    }
    add(v.x & 0xFFFFu); add(v.x >> 16);
    add(v.y & 0xFFFFu); add(v.y >> 16);
    add(v.z & 0xFFFFu); add(v.z >> 16);
    add(v.w & 0xFFFFu); add(v.w >> 16);
  }
  __syncthreads();
  uint32_t sum = 0u;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) sum += s_hist[g][tid];
  out_hist[static_cast<size_t>(row) * 256u + tid] = idx_shared_clamp(sum, topk);
}

__global__ __launch_bounds__(256, 4) void mla_index_shared_hist2_kernel(
    const __half* __restrict__ scores_fp16, const uint16_t* __restrict__ all_hist1,
    uint16_t* __restrict__ out_hist, uint32_t* __restrict__ meta, int32_t score_stride,
    int32_t num_rows, int32_t ranks, int32_t rank, int32_t topk) {
  constexpr int kThreads = 256;
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const uint32_t b = 255u - static_cast<uint32_t>(tid);
  uint32_t* row_meta = meta + static_cast<size_t>(row) * kSharedMetaWords;

  uint32_t val = 0u, own = 0u;
  for (int32_t r = 0; r < ranks; ++r) {
    const uint32_t c =
        __ldg(all_hist1 + (static_cast<size_t>(r) * num_rows + row) * 256u + b);
    val += c;
    if (r == rank) own = c;
  }
  s_hist[tid] = 0u;
  idx_select_256_desc(val, b, static_cast<uint32_t>(topk), tid, warp, lane, s_warp_counts,
                      s_state);
  const bool take_all = s_state[2] <= static_cast<uint32_t>(topk);
  const uint32_t hi_bin = s_state[0], rem = s_state[1];
  // Below topk in total, so these counts were not clamped.
  idx_cta_scan_u32<kThreads>((take_all || b > hi_bin) ? own : 0u, warp, lane, s_warp_counts,
                             &s_state[3]);
  if (tid == 0) {
    row_meta[1] = take_all ? 256u : hi_bin;
    row_meta[2] = take_all ? 0u : rem;
    row_meta[3] = s_state[3];
  }

  if (!take_all) {
    const uint32_t raw_hi = (hi_bin >= 0x80u) ? (hi_bin ^ 0x80u) : (hi_bin ^ 0xFFu);
    const int32_t n_scan = static_cast<int32_t>(__ldg(row_meta));
    const int32_t n_vec = n_scan >> 3, n_ceil = (n_scan + 7) >> 3;
    const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
    const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
    auto add = [&](uint32_t raw) {
      if ((raw >> 8) != raw_hi) return;
      const uint32_t key = idx_fp16_to_ord_key(raw);
      if (key != 0u) atomicAdd(&s_hist[key & 0xFFu], 1u);
    };
    for (int32_t base = 0; base < n_ceil; base += kThreads) {
      const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, base + tid, n_ceil, n_vec, n_scan);
      add(v.x & 0xFFFFu); add(v.x >> 16);
      add(v.y & 0xFFFFu); add(v.y >> 16);
      add(v.z & 0xFFFFu); add(v.z >> 16);
      add(v.w & 0xFFFFu); add(v.w >> 16);
    }
    __syncthreads();
  }
  out_hist[static_cast<size_t>(row) * 256u + tid] = idx_shared_clamp(s_hist[tid], topk);
}

__global__ __launch_bounds__(256, 4) void mla_index_shared_emit_kernel(
    const __half* __restrict__ scores_fp16, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ owned_lb, const uint16_t* __restrict__ all_hist2,
    const uint32_t* __restrict__ meta, int32_t* __restrict__ out_topk_i32, int32_t score_stride,
    int32_t max_owned_blocks, int32_t per_blk, int32_t num_rows, int32_t ranks, int32_t rank,
    int32_t topk) {
  constexpr int kThreads = 256;
  __shared__ uint32_t s_wa[8];
  __shared__ uint32_t s_wb[8];
  __shared__ uint32_t s_state[5];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const uint32_t* row_meta = meta + static_cast<size_t>(row) * kSharedMetaWords;
  const bool take_all = (__ldg(row_meta + 1) & 256u) != 0u;

  // own_gt entries above the pivot go first, then own_eq equal to it: what the ranks before this
  // one leave of the global need.
  uint32_t pivot = 0u, own_gt = __ldg(row_meta + 3), own_eq = 0u;
  if (!take_all) {
    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u, own = 0u, before = 0u;
    for (int32_t r = 0; r < ranks; ++r) {
      const uint32_t c =
          __ldg(all_hist2 + (static_cast<size_t>(r) * num_rows + row) * 256u + b);
      val += c;
      if (r < rank) before += c;
      if (r == rank) own = c;
    }
    idx_select_256_desc(val, b, __ldg(row_meta + 2), tid, warp, lane, s_wa, s_state);
    const uint32_t lo_bin = s_state[0], need = s_state[1];
    if (b == lo_bin) s_state[4] = (before < need) ? min(own, need - before) : 0u;
    idx_cta_scan_u32<kThreads>((b > lo_bin) ? own : 0u, warp, lane, s_wa, &s_state[3]);
    pivot = (__ldg(row_meta + 1) << 8) | lo_bin;
    own_gt += s_state[3];
    own_eq = s_state[4];
  }

  const int32_t seq = __ldg(token_to_seq + row);
  const bool pow2 = (per_blk & (per_blk - 1)) == 0;
  const int32_t shift = pow2 ? idx_topk_pow2_shift(per_blk) : -1;
  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
  const int32_t* olb =
      (seq >= 0) ? owned_lb + static_cast<int64_t>(seq) * max_owned_blocks : nullptr;
  int32_t* out = out_topk_i32 + static_cast<int64_t>(row) * topk;
  const int32_t n_scan = static_cast<int32_t>(__ldg(row_meta));
  const int32_t n_vec = n_scan >> 3, n_ceil = (n_scan + 7) >> 3;

  uint32_t gt_done = 0u, eq_done = 0u;
  for (int32_t base = 0; base < n_ceil && (gt_done < own_gt || eq_done < own_eq);
       base += kThreads) {
    const int32_t vi = base + tid;
    const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, vi, n_ceil, n_vec, n_scan);
    uint32_t gt = 0u, eq = 0u;
    auto check = [&](uint32_t raw, uint32_t bit) {
      const uint32_t key = idx_fp16_to_ord_key(raw);
      if (key != 0u) {
        gt |= static_cast<uint32_t>(key > pivot) << bit;
        eq |= static_cast<uint32_t>(key == pivot) << bit;
      }
    };
    check(v.x & 0xFFFFu, 0u); check(v.x >> 16, 1u);
    check(v.y & 0xFFFFu, 2u); check(v.y >> 16, 3u);
    check(v.z & 0xFFFFu, 4u); check(v.z >> 16, 5u);
    check(v.w & 0xFFFFu, 6u); check(v.w >> 16, 7u);
    uint32_t gt_pos = 0u, eq_pos = 0u;
    idx_cta_scan_pair<kThreads>(static_cast<uint32_t>(__popc(gt)),
                                static_cast<uint32_t>(__popc(eq)), warp, lane, s_wa, s_wb,
                                &s_state[2], &s_state[3], gt_pos, eq_pos);
    gt_pos += gt_done;
    eq_pos += eq_done;
    gt_done += s_state[2];
    eq_done += s_state[3];
    if (gt != 0u || (eq != 0u && eq_pos < own_eq)) {
      const int32_t c0 = vi << 3;
      const auto gid = [&](int32_t col) {
        const int32_t blk = pow2 ? (col >> shift) : (col / per_blk);
        return __ldg(olb + blk) * per_blk + (col - blk * per_blk);
      };
      // A run of eight columns lies in one block unless blocks are not a multiple of eight.
      const bool one_blk = (per_blk & 7) == 0;
      const int32_t g0 = one_blk ? gid(c0) : 0;
      while (gt != 0u) {
        const int bit = __ffs(gt) - 1;
        gt &= gt - 1u;
        out[gt_pos++] = one_blk ? g0 + bit : gid(c0 + bit);
      }
      while (eq != 0u && eq_pos < own_eq) {
        const int bit = __ffs(eq) - 1;
        eq &= eq - 1u;
        out[own_gt + eq_pos++] = one_blk ? g0 + bit : gid(c0 + bit);
      }
    }
    __syncthreads();
  }
  for (uint32_t p = own_gt + own_eq + static_cast<uint32_t>(tid);
       p < static_cast<uint32_t>(topk); p += kThreads) {
    out[p] = ONECAT_TOPK_LIST_END;
  }
}

}  // namespace onecat::sm70::mla_topk_detail

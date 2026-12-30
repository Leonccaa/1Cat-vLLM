// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: global top-k over sharded scores in one launch, for the few rows of a decode round.
//
// The steps of mla_indexer_topk_shared.cuh in one kernel: two histograms per row give the exact cut,
// and the ranks push them to each other as tagged packets while the kernel runs. Each rank lists its
// own part of the selection. All blocks of a launch wait for each other, so all of them must fit
// on the GPU at once: `kDirectMaxBlocks` of 256 threads do on Volta.
#pragma once

#include "comm/nvlink_comm_common.cuh"
#include "mla_indexer_topk_common.cuh"

namespace onecat::sm70::mla_topk_detail {

inline constexpr int kDirectMaxRows = onecat::comm::kTopkDirectMaxRows;
inline constexpr int kDirectMaxBlocks = 128;
inline constexpr int kDirectMaxSplits = 32;

// Where a rank's packets for a row begin in every receiver's buffer: 64 packets of four counts.
__device__ __forceinline__ size_t idx_direct_at(uint32_t slot, int phase, int rank, int row) {
  return (((slot * 2u + phase) * onecat::comm::kTopkDirectRanks + rank) *
              static_cast<size_t>(kDirectMaxRows) + row) * 64u;
}

struct IdxDirectPeers {
  const onecat::comm::P2PDevTable* tbl;        // ends a wait when a rank fails
  uint4* buf[onecat::comm::kTopkDirectRanks];  // every rank's receive buffer
  const uint4* mine;                           // this rank's
  uint32_t* state;                             // tag, blocks done, arrivals, sums, split counts
  int32_t rank;
};

template <int W>
__global__ __launch_bounds__(256, 2) void mla_index_topk_direct_kernel(
    IdxDirectPeers peers, const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb, const int32_t* __restrict__ owned_counts,
    int32_t* __restrict__ out_topk_i32, int32_t score_stride, int32_t max_owned_blocks,
    int32_t per_blk, int32_t topk) {
  using namespace onecat::comm;
  constexpr int kThreads = 256, kGroups = 8;
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  __shared__ uint32_t s_hist[kGroups][256];
  __shared__ uint32_t s_low[256];
  __shared__ uint32_t s_wa[8];
  __shared__ uint32_t s_wb[8];
  __shared__ uint32_t s_state[8];

  const int split = static_cast<int>(blockIdx.x), splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const uint32_t b = 255u - static_cast<uint32_t>(tid);
  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t* olb =
      (seq >= 0) ? owned_lb + static_cast<int64_t>(seq) * max_owned_blocks : nullptr;
  const bool pow2 = (per_blk & (per_blk - 1)) == 0;
  const int32_t shift = pow2 ? idx_topk_pow2_shift(per_blk) : -1;

  if (tid == 0) {
    const int32_t pos = __ldg(positions + row);
    const int32_t vis = (seq >= 0 && pos >= 0) ? pos + 1 : 0;
    const int32_t n_local =
        (seq >= 0) ? min(__ldg(owned_counts + seq) * per_blk, score_stride) : 0;
    s_state[5] = static_cast<uint32_t>(
        idx_compute_n_scan_mode_a(seq, vis, n_local, olb, per_blk, shift, per_blk - 1));
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g) s_hist[g][tid] = 0u;
  s_low[tid] = 0u;
  const uint32_t tag = p2p_ll_next_gen(peers.state);  // Also the barrier for the lines above.
  const uint32_t slot = tag & 1u;

  const int32_t n_scan = static_cast<int32_t>(s_state[5]);
  const int32_t n_vec = n_scan >> 3, n_ceil = (n_scan + 7) >> 3;
  const int32_t v_per = (n_ceil + splits - 1) / splits;
  const int32_t v_beg = min(split * v_per, n_ceil), v_end = min(v_beg + v_per, n_ceil);
  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);

  // Adds this split's count of bin `tid` to the row's; the last split to arrive sends the sums to
  // every rank. Returns the global count of bin `b`, this rank's share and that of the ranks before.
  auto exchange = [&](int phase, uint32_t count, uint32_t& own, uint32_t& before) {
    uint32_t* sum = peers.state + kTopkDirectSums + (phase * kDirectMaxRows + row) * 256 + tid;
    if (count != 0u) atomicAdd(sum, count);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      s_state[6] = atomicInc(peers.state + kTopkDirectArrivals + phase * kDirectMaxRows + row,
                             static_cast<uint32_t>(splits - 1));
    }
    __syncthreads();
    if (s_state[6] == static_cast<uint32_t>(splits - 1)) {
      // A count above topk decides like topk + 1, so 16 bits are enough at any context length.
      s_hist[0][tid] = min(atomicExch(sum, 0u), static_cast<uint32_t>(topk) + 1u);
      __syncthreads();
      if (tid < 64) {
        const uint4 packet = make_uint4(s_hist[0][4 * tid] | (s_hist[0][4 * tid + 1] << 16), tag,
                                        s_hist[0][4 * tid + 2] | (s_hist[0][4 * tid + 3] << 16), tag);
        const size_t at = idx_direct_at(slot, phase, peers.rank, row) + tid;
#pragma unroll
        for (int r = 0; r < W; ++r) st_volatile_v4_u32(peers.buf[r] + at, packet);
      }
    }
    uint32_t total = 0u;
    own = before = 0u;
#pragma unroll
    for (int r = 0; r < W; ++r) {
      const uint2 d = p2p_ll_poll(
          peers.tbl, peers.mine + idx_direct_at(slot, phase, r, row) + (b >> 2), tag);
      const uint32_t c = (((b & 2u) ? d.y : d.x) >> ((b & 1u) * 16u)) & 0xFFFFu;
      total += c;
      if (r < peers.rank) before += c;
      if (r == peers.rank) own = c;
    }
    return total;
  };

  auto add_high = [&](uint32_t raw) {
    const uint32_t key = idx_fp16_to_ord_key(raw);
    idx_hist_add_u32(s_hist[warp], key >> 8, key != 0u, lane);
  };
  for (int32_t base = v_beg; base < v_end; base += kThreads) {
    const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, base + tid, v_end, n_vec, n_scan);
    if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 && v.z == kNegInf2 &&
                                    v.w == kNegInf2)) {
      continue;
    }
    add_high(v.x & 0xFFFFu); add_high(v.x >> 16);
    add_high(v.y & 0xFFFFu); add_high(v.y >> 16);
    add_high(v.z & 0xFFFFu); add_high(v.z >> 16);
    add_high(v.w & 0xFFFFu); add_high(v.w >> 16);
  }
  __syncthreads();
  uint32_t high = 0u, low = 0u, own = 0u, before = 0u;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) high += s_hist[g][tid];

  uint32_t total = exchange(0, high, own, before);
  idx_select_256_desc(total, b, static_cast<uint32_t>(topk), tid, warp, lane, s_wa, s_state);
  // Every rank sees the same sums, so all of them take the second exchange or none does.
  const bool take_all = s_state[2] <= static_cast<uint32_t>(topk);
  const uint32_t hi_bin = s_state[0], rem = s_state[1];
  uint32_t lo_bin = 0u;
  if (!take_all) {
    const uint32_t raw_hi = (hi_bin >= 0x80u) ? (hi_bin ^ 0x80u) : (hi_bin ^ 0xFFu);
    auto add_low = [&](uint32_t raw) {
      if ((raw >> 8) != raw_hi) return;
      const uint32_t key = idx_fp16_to_ord_key(raw);
      if (key != 0u) atomicAdd(&s_low[key & 0xFFu], 1u);
    };
    for (int32_t base = v_beg; base < v_end; base += kThreads) {
      const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, base + tid, v_end, n_vec, n_scan);
      add_low(v.x & 0xFFFFu); add_low(v.x >> 16);
      add_low(v.y & 0xFFFFu); add_low(v.y >> 16);
      add_low(v.z & 0xFFFFu); add_low(v.z >> 16);
      add_low(v.w & 0xFFFFu); add_low(v.w >> 16);
    }
    __syncthreads();
    low = s_low[tid];
    total = exchange(1, low, own, before);
    idx_select_256_desc(total, b, rem, tid, warp, lane, s_wa, s_state);
    lo_bin = s_state[0];
    const uint32_t need = s_state[1];
    // Equal to the cut: the ranks take theirs in turn until the need is met.
    if (b == lo_bin) s_state[4] = (before < need) ? min(own, need - before) : 0u;
  } else if (tid == 0) {
    s_state[4] = 0u;
  }
  const uint32_t pivot = take_all ? 0u : ((hi_bin << 8) | lo_bin);

  // This split's entries above the cut and at it, then what the splits before it have.
  const uint32_t t = static_cast<uint32_t>(tid);
  if (take_all ? tid == 0 : t == lo_bin) s_state[7] = low;
  idx_cta_scan_u32<kThreads>(((take_all || t > hi_bin) ? high : 0u) +
                                 ((!take_all && t > lo_bin) ? low : 0u),
                             warp, lane, s_wa, &s_state[3]);
  const uint32_t my_gt = s_state[3], my_eq = s_state[7], own_eq = s_state[4];
  if (warp == 0) {
    uint4* counts =
        reinterpret_cast<uint4*>(peers.state + kTopkDirectCounts) + row * kDirectMaxSplits;
    if (lane == 0) st_volatile_v4_u32(counts + split, make_uint4(my_gt, tag, my_eq, tag));
    uint2 d = make_uint2(0u, 0u);
    if (lane < splits) d = p2p_ll_poll(peers.tbl, counts + lane, tag);
    uint32_t gt_all = d.x, gt_off = (lane < split) ? d.x : 0u, eq_off = (lane < split) ? d.y : 0u;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      gt_all += __shfl_xor_sync(0xFFFFFFFFu, gt_all, m);
      gt_off += __shfl_xor_sync(0xFFFFFFFFu, gt_off, m);
      eq_off += __shfl_xor_sync(0xFFFFFFFFu, eq_off, m);
    }
    if (lane == 0) {
      s_state[0] = gt_all;
      s_state[1] = gt_off;
      s_state[5] = eq_off;
    }
  }
  __syncthreads();
  const uint32_t own_gt = s_state[0], gt_off = s_state[1], eq_off = s_state[5];

  // The attention cuts the list into parallel parts, so entry e goes to part e % 32.
  int32_t* out = out_topk_i32 + static_cast<int64_t>(row) * topk;
  const uint32_t part = static_cast<uint32_t>(topk) >> 5;
  auto put = [&](uint32_t e, int32_t v) { out[(e & 31u) * part + (e >> 5)] = v; };
  const auto gid = [&](int32_t col) {
    const int32_t blk = pow2 ? (col >> shift) : (col / per_blk);
    return __ldg(olb + blk) * per_blk + (col - blk * per_blk);
  };
  const bool one_blk = (per_blk & 7) == 0;  // Then eight columns lie in one block.
  uint32_t gt_done = 0u, eq_done = 0u;
  for (int32_t base = v_beg;
       base < v_end && (gt_done < my_gt || (eq_done < my_eq && eq_off + eq_done < own_eq));
       base += kThreads) {
    const int32_t vi = base + tid;
    const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, vi, v_end, n_vec, n_scan);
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
    gt_pos += gt_off + gt_done;
    eq_pos += eq_off + eq_done;
    gt_done += s_state[2];
    eq_done += s_state[3];
    if (gt != 0u || (eq != 0u && eq_pos < own_eq)) {
      const int32_t c0 = vi << 3, g0 = one_blk ? gid(c0) : 0;
      while (gt != 0u) {
        const int bit = __ffs(gt) - 1;
        gt &= gt - 1u;
        put(gt_pos++, one_blk ? g0 + bit : gid(c0 + bit));
      }
      while (eq != 0u && eq_pos < own_eq) {
        const int bit = __ffs(eq) - 1;
        eq &= eq - 1u;
        put(own_gt + eq_pos++, one_blk ? g0 + bit : gid(c0 + bit));
      }
    }
    __syncthreads();
  }
  for (uint32_t e = own_gt + own_eq + static_cast<uint32_t>(split * kThreads + tid);
       e < static_cast<uint32_t>(topk); e += static_cast<uint32_t>(splits * kThreads)) {
    put(e, -1);
  }

  // The last block to finish hands the tag on; every block has read it by then.
  if (tid == 0) {
    const uint32_t last = static_cast<uint32_t>(splits) * gridDim.y - 1u;
    if (atomicInc(peers.state + 1, last) == last) st_release_sys_u32(peers.state, tag);
  }
}

}  // namespace onecat::sm70::mla_topk_detail

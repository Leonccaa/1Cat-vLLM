// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 causal MLA indexer top-k
// (`onecat_attn_mla_index_topk_causal`, FP32 and `_fp16` scores).
//
// The contract of the Volta library (mla_indexer_causal.cu) and, for finite scores, of
// `onecat_attn_mla_index_topk_local`: row `r` sees min((positions[r] + 1) / ratio,
// max_comp_len, max_pages_cap) columns. Up to `topk` visible columns are all taken;
// otherwise the columns above the k-th largest score in ascending order, then the
// columns equal to it in ascending order until the row holds `topk`. -1 fills the
// rest. NaN ranks lowest (FP32: with -inf); FP16 keys rank -0 below +0.
//
// One CTA per row. Short rows with a small topk are selected by one warp, one column per
// lane: it finds the largest key, then the next one. All others take the same radix
// selection over order-preserving keys as on Volta, laid out for Turing: every warp owns
// one contiguous stretch of the row and reads it 16 bytes per lane, the digit counts of a
// lane are added to the shared histogram once per run of equal digits, and the warps write
// their columns at offsets known from one count pass, without a barrier between the steps
// of the stretch. Calls with more rows than the card holds such CTAs run CTAs of four
// warps, or of one warp if no row of the call can need the radix selection.
//
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "onecat/ops.h"

#include "comm/nvlink_comm_common.cuh"
#include "kernels/common/core_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <cstdint>

namespace {

using onecat::sm70::float_to_ordered_u32;
using onecat::sm75::check_kernel_launch;

constexpr int kWideThreads = 512;
// An SM holds two 512-thread CTAs. With more rows than that the rows wait for each other,
// and for a short row starting the CTA costs more than selecting: such calls run 128
// threads per row. With fewer rows the wide CTA reads a long row faster.
constexpr int kWideCtasPerSm = 2;
constexpr int kNarrowThreads = 128;
constexpr int kNarrowTopk = 512;  // larger topk: the wide CTA shares the writing of the row
// Rows of up to this size are selected by one warp with one round per distinct score among
// the topk. The radix selection needs its rounds of histograms however short the row is.
constexpr int kDirectCols = 256;
constexpr int kDirectTopk = 8;
constexpr int kShortThreads = 32;  // CTA of a call whose rows are all short or taken whole

template <bool Fp16>
struct ScoreKeys {
  static constexpr int kPerVec = Fp16 ? 8 : 4;       // scores in 16 bytes
  static constexpr int kTopShift = Fp16 ? 8 : 24;    // most significant radix digit

  // Order-preserving unsigned key of a score's bits; NaN is 0.
  static __device__ __forceinline__ uint32_t key_of_bits(uint32_t bits) {
    if constexpr (Fp16) {
      if ((bits & 0x7FFFu) > 0x7C00u) return 0u;
      return (bits ^ ((bits & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
    } else {
      return float_to_ordered_u32(__uint_as_float(bits));
    }
  }

  // Key of score `e` of the vector `v`.
  static __device__ __forceinline__ uint32_t key(const uint4& v, int e) {
    if constexpr (Fp16) {
      const uint32_t w = (e < 2) ? v.x : ((e < 4) ? v.y : ((e < 6) ? v.z : v.w));
      return key_of_bits((e & 1) ? (w >> 16) : (w & 0xFFFFu));
    } else {
      return key_of_bits((e == 0) ? v.x : ((e == 1) ? v.y : ((e == 2) ? v.z : v.w)));
    }
  }
};

// Calls `fn(e, key)` for the visible scores of the lane's vector `v`: score `e` sits in
// column v * kPerVec + e - head.
template <bool Fp16, typename Fn>
__device__ __forceinline__ void for_visible_keys(const uint4* vectors, int32_t v, int32_t head,
                                                 int32_t visible, Fn&& fn) {
  const uint4 data = __ldg(vectors + v);
  const int32_t col0 = v * ScoreKeys<Fp16>::kPerVec - head;
#pragma unroll
  for (int e = 0; e < ScoreKeys<Fp16>::kPerVec; ++e) {
    const int32_t col = col0 + e;
    if (static_cast<uint32_t>(col) < static_cast<uint32_t>(visible)) {
      fn(e, ScoreKeys<Fp16>::key(data, e));
    }
  }
}

__device__ __forceinline__ uint32_t warp_scan_inclusive(uint32_t value, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t below = __shfl_up_sync(0xFFFFFFFFu, value, off);
    if (lane >= off) value += below;
  }
  return value;
}

// Key of column `col` of the row at `row_addr`.
template <bool Fp16>
__device__ __forceinline__ uint32_t column_key(uintptr_t row_addr, int32_t col) {
  if constexpr (Fp16) {
    return ScoreKeys<Fp16>::key_of_bits(__ldg(reinterpret_cast<const uint16_t*>(row_addr) + col));
  } else {
    return ScoreKeys<Fp16>::key_of_bits(__ldg(reinterpret_cast<const uint32_t*>(row_addr) + col));
  }
}

// Selection of a short row by one warp, column `col` in lane col & 31: the largest key,
// then the next one, until `topk` columns are at or above it. Needs visible > topk.
template <bool Fp16>
__device__ __forceinline__ void select_short_row(uintptr_t row_addr, int32_t visible,
                                                 uint32_t topk, int32_t lane,
                                                 int32_t* out_row) {
  uint32_t pivot;
  uint32_t greater = 0u;        // columns above the pivot
  uint32_t bound = 0xFFFFFFFFu;  // above every key; later the last key taken
  for (;;) {
    uint32_t best = 0u;
    uint32_t count = 0u;
    for (int32_t col = lane; col < visible; col += 32) {
      const uint32_t key = column_key<Fp16>(row_addr, col);
      if (key >= bound || key < best) continue;
      count = (key > best) ? 1u : count + 1u;
      best = key;
    }
    pivot = best;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      pivot = max(pivot, __shfl_xor_sync(0xFFFFFFFFu, pivot, off));
    }
    if (topk == 1u) break;
    if (best != pivot) count = 0u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      count += __shfl_xor_sync(0xFFFFFFFFu, count, off);
    }
    if (greater + count >= topk) break;
    greater += count;
    bound = pivot;
  }

  // Columns above the pivot first, its ties behind them, both in ascending order.
  const uint32_t below_me = (1u << lane) - 1u;
  uint32_t g_at = 0u;
  uint32_t e_at = greater;
  for (int32_t col0 = 0; col0 < visible && (g_at < greater || e_at < topk); col0 += 32) {
    const int32_t col = col0 + lane;
    const uint32_t key = (col < visible) ? column_key<Fp16>(row_addr, col) : 0u;
    const uint32_t above = __ballot_sync(0xFFFFFFFFu, col < visible && key > pivot);
    const uint32_t ties = __ballot_sync(0xFFFFFFFFu, col < visible && key == pivot);
    if (above & (1u << lane)) out_row[g_at + __popc(above & below_me)] = col;
    if (ties & (1u << lane)) {
      const uint32_t at = e_at + __popc(ties & below_me);
      if (at < topk) out_row[at] = col;
    }
    g_at += __popc(above);
    e_at += __popc(ties);
  }
}

// Columns that row `row` sees.
__device__ __forceinline__ int32_t visible_columns(const int32_t* positions, int32_t row,
                                                   int32_t ratio, int32_t cap) {
  const int32_t pos = __ldg(positions + row);
  return (pos >= 0) ? min((pos + 1) / ratio, cap) : 0;
}

// A row of up to `topk` visible columns takes them all; -1 fills the rest.
__device__ __forceinline__ void write_all_columns(int32_t* out_row, int32_t visible,
                                                  int32_t topk, int32_t tid, int threads) {
  for (int32_t i = tid; i < topk; i += threads) out_row[i] = (i < visible) ? i : -1;
}

template <bool Fp16>
__device__ __forceinline__ uintptr_t score_row_address(const void* scores, int32_t row,
                                                       int32_t max_comp_len) {
  return reinterpret_cast<uintptr_t>(scores) +
         static_cast<uintptr_t>(row) * max_comp_len * (Fp16 ? 2 : 4);
}

// Calls whose rows are all short or taken whole. Without the shared memory of the radix
// selection, so that the card runs many of these CTAs at once.
template <bool Fp16>
__global__ __launch_bounds__(kShortThreads) void mla_index_topk_causal_short_sm75_kernel(
    const void* __restrict__ scores, const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk, int32_t ratio, int32_t max_comp_len,
    int32_t max_pages_cap, int32_t topk) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t visible =
      visible_columns(positions, row, ratio, min(max_comp_len, max_pages_cap));
  int32_t* out_row = out_topk + static_cast<int64_t>(row) * topk;
  if (visible <= topk) {
    write_all_columns(out_row, visible, topk, tid, kShortThreads);
  } else {
    select_short_row<Fp16>(score_row_address<Fp16>(scores, row, max_comp_len), visible, topk,
                           tid, out_row);
  }
}

template <bool Fp16, int kThreads>
__global__ __launch_bounds__(kThreads, 1024 / kThreads) void mla_index_topk_causal_sm75_kernel(
    const void* __restrict__ scores, const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk, int32_t ratio, int32_t max_comp_len,
    int32_t max_pages_cap, int32_t topk) {
  constexpr int kPerVec = ScoreKeys<Fp16>::kPerVec;
  constexpr int kScoreBytes = Fp16 ? 2 : 4;

  constexpr int kWarps = kThreads / 32;
  // Histogram copies, one per warp & (kBanks - 1), against atomic contention.
  constexpr int kBanks = (kWarps < 4) ? kWarps : 4;

  __shared__ uint32_t s_hist[kBanks][256];
  __shared__ uint32_t s_greater[kWarps];
  __shared__ uint32_t s_equal[kWarps];
  __shared__ uint32_t s_state[3];  // chosen digit, rank left in it, columns above the pivot

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t visible =
      visible_columns(positions, row, ratio, min(max_comp_len, max_pages_cap));
  int32_t* out_row = out_topk + static_cast<int64_t>(row) * topk;
  if (visible <= topk) {
    write_all_columns(out_row, visible, topk, tid, kThreads);
    return;
  }

  const uintptr_t row_addr = score_row_address<Fp16>(scores, row, max_comp_len);
  if (topk <= kDirectTopk && visible <= kDirectCols) {
    if (warp == 0) select_short_row<Fp16>(row_addr, visible, topk, lane, out_row);
    return;
  }

  // The row in 16-byte vectors, from the vector that holds its first score. A vector never
  // crosses a 16-byte boundary, so its ends stay inside the allocation of the scores.
  const uint4* vectors = reinterpret_cast<const uint4*>(row_addr & ~static_cast<uintptr_t>(15));
  const int32_t head = static_cast<int32_t>(row_addr & 15u) / kScoreBytes;
  const int32_t num_vectors = (head + visible + kPerVec - 1) / kPerVec;
  // Each warp's stretch: whole steps of 32 vectors.
  const int32_t stretch = (num_vectors + kThreads - 1) / kThreads * 32;
  const int32_t v_beg = min(warp * stretch, num_vectors);
  const int32_t v_end = min(v_beg + stretch, num_vectors);

  // Digit by digit from the top: the pivot is the topk-th largest key.
  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rank = static_cast<uint32_t>(topk);
  for (int shift = ScoreKeys<Fp16>::kTopShift; shift >= 0; shift -= 8) {
    for (int32_t i = tid; i < kBanks * 256; i += kThreads) s_hist[0][i] = 0u;
    __syncthreads();
    uint32_t* bank = s_hist[warp & (kBanks - 1)];
    uint32_t run_digit = 0u;
    uint32_t run = 0u;
    for (int32_t v = v_beg + lane; v < v_end; v += 32) {
      for_visible_keys<Fp16>(vectors, v, head, visible, [&](int, uint32_t key) {
        if ((key & prefix_mask) != prefix) return;
        const uint32_t digit = (key >> shift) & 0xFFu;
        if (digit != run_digit) {
          if (run != 0u) atomicAdd(&bank[run_digit], run);
          run_digit = digit;
          run = 0u;
        }
        ++run;
      });
    }
    if (run != 0u) atomicAdd(&bank[run_digit], run);
    __syncthreads();

    // Warp 0 walks the digits from 255 down to the one that holds the wanted rank.
    if (warp == 0) {
      uint32_t above = 0u;
#pragma unroll 1
      for (int group = 0; group < 8 && above < rank; ++group) {
        const int digit = 255 - (group * 32 + lane);
        uint32_t count = 0u;
#pragma unroll
        for (int b = 0; b < kBanks; ++b) count += s_hist[b][digit];
        const uint32_t through = above + warp_scan_inclusive(count, lane);
        if (through - count < rank && through >= rank) {
          s_state[0] = static_cast<uint32_t>(digit);
          s_state[1] = rank - (through - count);
        }
        above = __shfl_sync(0xFFFFFFFFu, through, 31);
      }
    }
    __syncthreads();
    prefix |= s_state[0] << shift;
    prefix_mask |= 0xFFu << shift;
    rank = s_state[1];
    __syncthreads();  // every thread has the digit before warp 0 writes the next one
  }
  const uint32_t pivot = prefix;

  // Columns above and at the pivot in each stretch, and the offset of each warp.
  uint32_t greater = 0u;
  uint32_t equal = 0u;
  for (int32_t v = v_beg + lane; v < v_end; v += 32) {
    for_visible_keys<Fp16>(vectors, v, head, visible, [&](int, uint32_t key) {
      greater += key > pivot;
      equal += key == pivot;
    });
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    greater += __shfl_xor_sync(0xFFFFFFFFu, greater, off);
    equal += __shfl_xor_sync(0xFFFFFFFFu, equal, off);
  }
  if (lane == 0) {
    s_greater[warp] = greater;
    s_equal[warp] = equal;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t g = (lane < kWarps) ? s_greater[lane] : 0u;
    const uint32_t e = (lane < kWarps) ? s_equal[lane] : 0u;
    const uint32_t g_through = warp_scan_inclusive(g, lane);
    const uint32_t e_through = warp_scan_inclusive(e, lane);
    if (lane < kWarps) {
      s_greater[lane] = g_through - g;
      s_equal[lane] = e_through - e;
    }
    if (lane == 31) s_state[2] = g_through;
  }
  __syncthreads();

  // Each warp writes its columns: those above the pivot first, its ties behind all of them.
  uint32_t g_at = s_greater[warp];
  uint32_t e_at = s_state[2] + s_equal[warp];
  const uint32_t g_end = g_at + greater;
  const uint32_t e_end = min(e_at + equal, static_cast<uint32_t>(topk));
  for (int32_t v0 = v_beg; v0 < v_end && (g_at < g_end || e_at < e_end); v0 += 32) {
    const int32_t v = v0 + lane;
    uint32_t g_bits = 0u;
    uint32_t e_bits = 0u;
    if (v < v_end) {
      for_visible_keys<Fp16>(vectors, v, head, visible, [&](int e, uint32_t key) {
        g_bits |= static_cast<uint32_t>(key > pivot) << e;
        e_bits |= static_cast<uint32_t>(key == pivot) << e;
      });
    }
    if (!__any_sync(0xFFFFFFFFu, (g_bits | e_bits) != 0u)) continue;
    const uint32_t g_count = __popc(g_bits);
    const uint32_t e_count = __popc(e_bits);
    const uint32_t g_through = warp_scan_inclusive(g_count, lane);
    const uint32_t e_through = warp_scan_inclusive(e_count, lane);
    uint32_t g_dst = g_at + g_through - g_count;
    uint32_t e_dst = e_at + e_through - e_count;
    g_at += __shfl_sync(0xFFFFFFFFu, g_through, 31);
    e_at += __shfl_sync(0xFFFFFFFFu, e_through, 31);
    const int32_t col0 = v * kPerVec - head;
    for (uint32_t bits = g_bits; bits != 0u; bits &= bits - 1u) {
      out_row[g_dst++] = col0 + __ffs(bits) - 1;
    }
    for (uint32_t bits = e_bits; bits != 0u && e_dst < e_end; bits &= bits - 1u) {
      out_row[e_dst++] = col0 + __ffs(bits) - 1;
    }
  }
}

template <bool Fp16>
void start_short_topk_causal(const OnecatMlaTopkCausalDesc& desc, OnecatStream stream) {
  mla_index_topk_causal_short_sm75_kernel<Fp16>
      <<<static_cast<unsigned>(desc.num_rows), kShortThreads, 0,
         onecat::detail::unwrap_stream(stream)>>>(desc.scores, desc.positions, desc.out_topk_i32,
                                                  desc.ratio, desc.max_comp_len,
                                                  desc.max_pages_cap, desc.topk);
}

template <bool Fp16, int kThreads>
void start_topk_causal(const OnecatMlaTopkCausalDesc& desc, OnecatStream stream) {
  mla_index_topk_causal_sm75_kernel<Fp16, kThreads>
      <<<static_cast<unsigned>(desc.num_rows), kThreads, 0, onecat::detail::unwrap_stream(stream)>>>(
          desc.scores, desc.positions, desc.out_topk_i32, desc.ratio, desc.max_comp_len,
          desc.max_pages_cap, desc.topk);
}

// `entry` names the called entry point in the errors.
template <bool Fp16>
OnecatStatus launch_topk_causal(const OnecatMlaTopkCausalDesc* desc, OnecatStream stream,
                                const char* entry, const char* what) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("%s: null desc", entry);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  if (!desc->scores || !desc->positions || !desc->out_topk_i32 ||
      (desc->ratio != 1 && desc->ratio != 2 && desc->ratio != 4) || desc->max_comp_len <= 0 ||
      desc->max_pages_cap <= 0) {
    onecat::detail::set_last_error("%s: invalid args", entry);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, what);
  int32_t sms = 0;
  if (const OnecatStatus status = onecat::comm::query_onecat_stream_sm_count(
          onecat::detail::unwrap_stream_device(stream), stream, &sms);
      status != ONECAT_OK) {
    return status;
  }
  if (desc->num_rows <= kWideCtasPerSm * sms || desc->topk > kNarrowTopk) {
    start_topk_causal<Fp16, kWideThreads>(*desc, stream);
  } else if (desc->topk <= kDirectTopk &&
             min(desc->max_comp_len, desc->max_pages_cap) <= kDirectCols) {
    start_short_topk_causal<Fp16>(*desc, stream);
  } else {
    start_topk_causal<Fp16, kNarrowThreads>(*desc, stream);
  }
  return check_kernel_launch(what);
}

}  // namespace

extern "C" OnecatStatus onecat_attn_mla_index_topk_causal(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream) {
  return launch_topk_causal<false>(desc, stream, "onecat_attn_mla_index_topk_causal",
                                   "mla_index_topk_causal_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_index_topk_causal_fp16(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream) {
  return launch_topk_causal<true>(desc, stream, "onecat_attn_mla_index_topk_causal_fp16",
                                  "mla_index_topk_causal_fp16_sm75");
}

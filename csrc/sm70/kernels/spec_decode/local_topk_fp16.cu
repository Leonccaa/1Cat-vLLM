// SPDX-License-Identifier: Apache-2.0
// Local Top-K (K <= 64) of FP16 logit rows, exact local logsumexp and draft probe, one block of
// 512 threads per row. The result is defined by the ranking, not by the method: the k_eff = min(K,
// number of finite values) largest values of the row, ties by ascending index, NaN and -inf never
// ranked; the logsumexp is summed in a fixed order (thread-strided, then the warp tree, then the
// 16 warp sums in order), so it is the same bit for bit whatever the row holds.
//
// Method: a radix selection on the ordered 16-bit key, high byte first.
//  1. A sample of the first kSampleSteps * kThreads elements gives a lower bound on the high byte of
//     the K-th largest key: if the sample holds K finite values, the K-th largest of the row is at
//     least the high byte below which fewer than K of them lie. Pass 1 then counts only the
//     elements at or above that byte, a small share of a real logit row, so the histogram updates
//     (the slow part of a plain selection) stay rare. A sample with fewer than K finite values gives
//     the bound 0, which counts everything.
//  2. Pass 1 also takes the maximum of the keys. The histogram gives the cut byte.
//  3. Pass 2 sums exp(v - max), in the fixed order, and collects the elements at or above the cut
//     byte. If they fit the candidate buffer (kMaxCandidates) they are sorted and the first k_eff
//     are the result. Otherwise (many elements in one byte: coarse or tied values) pass 2 collects
//     the elements above the cut byte and builds the histogram of the low byte inside the cut byte;
//     pass 3 then takes the elements above the exact cut and the first ties by index.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero local memory.

#include "local_topk_fp16.h"
#include "topk_common.cuh"

namespace onecat::sm70::topk {
namespace {

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kBins = 256;
constexpr uint32_t kMaxCandidates = 512;
constexpr uint32_t kFullWarp = 0xFFFFFFFFu;
// Elements per thread of the sample that bounds the cut byte.
constexpr int kSampleSteps = 8;

// Counts above and below the cut bin of a histogram, found by one warp (lane l holds bins 8 l ..
// 8 l + 7). `bin` is the highest bin from which the bins above it plus itself hold >= target.
struct HistScan {
  uint32_t counts[8];
  uint32_t lane_sum;
  uint32_t lanes_from;  // sum of the lanes >= this one
  uint32_t total;
};

struct HistCut {
  uint32_t bin;
  uint32_t above;   // count of the bins above `bin`
  uint32_t in_bin;  // count of `bin`
};

__device__ __forceinline__ HistScan hist_scan(const uint32_t* s_hist, int lane) {
  HistScan s;
  s.lane_sum = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s.counts[j] = s_hist[8 * lane + j];
    s.lane_sum += s.counts[j];
  }
  s.lanes_from = s.lane_sum;
#pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const uint32_t other = __shfl_down_sync(kFullWarp, s.lanes_from, step);
    if (lane + step < 32) s.lanes_from += other;
  }
  s.total = __shfl_sync(kFullWarp, s.lanes_from, 0);
  return s;
}

// Requires 0 < target <= scan.total.
__device__ __forceinline__ HistCut hist_find(const HistScan& s, uint32_t target, int lane) {
  const uint32_t reached = __ballot_sync(kFullWarp, s.lanes_from >= target);
  const int cut_lane = 31 - __clz(reached);
  uint32_t running = s.lanes_from - s.lane_sum;
  HistCut mine{0u, 0u, 0u};
  bool found = false;
#pragma unroll
  for (int j = 7; j >= 0; --j) {
    if (!found && running + s.counts[j] >= target) {
      mine = {static_cast<uint32_t>(8 * lane + j), running, s.counts[j]};
      found = true;
    }
    running += s.counts[j];
  }
  HistCut cut;
  cut.bin = __shfl_sync(kFullWarp, mine.bin, cut_lane);
  cut.above = __shfl_sync(kFullWarp, mine.above, cut_lane);
  cut.in_bin = __shfl_sync(kFullWarp, mine.in_bin, cut_lane);
  return cut;
}

// Calls f(bits, index) for the elements of the row a thread owns: 16-byte vectors if the row is
// aligned, then the tail. The order is fixed (the logsumexp depends on it).
template <typename F>
__device__ __forceinline__ void for_each_element(const __half* row, int32_t vocab, int tid, F f) {
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
  const int32_t vec_n = aligned16 ? (vocab >> 3) : 0;
  const auto* vec = reinterpret_cast<const uint4*>(row);
  for (int32_t i = tid; i < vec_n; i += kThreads) {
    const uint4 r = __ldg(vec + i);
    const int32_t base = i << 3;
    f(r.x & 0xFFFFu, base + 0);
    f(r.x >> 16, base + 1);
    f(r.y & 0xFFFFu, base + 2);
    f(r.y >> 16, base + 3);
    f(r.z & 0xFFFFu, base + 4);
    f(r.z >> 16, base + 5);
    f(r.w & 0xFFFFu, base + 6);
    f(r.w >> 16, base + 7);
  }
  for (int32_t i = (vec_n << 3) + tid; i < vocab; i += kThreads) {
    f(static_cast<uint32_t>(__half_as_ushort(__ldg(row + i))), i);
  }
}

__device__ __forceinline__ bool is_finite_key(uint16_t key) { return key > kFp16NegInfOrd; }

// Appends (key, index) to the candidate list; positions past the buffer are dropped (the callers
// size the collection so that this does not happen).
__device__ __forceinline__ void append_candidate(uint32_t* s_count, uint32_t* s_key, int32_t* s_id,
                                                 uint16_t key, int32_t idx) {
  const uint32_t pos = atomicAdd(s_count, 1u);
  if (pos < kMaxCandidates) {
    s_key[pos] = key;
    s_id[pos] = idx;
  }
}

// Pass 3: the elements of the cut byte above the exact cut (all of them, `above_expected` many) and
// the first `ties_needed` elements equal to it by ascending index. Sixteen warp counts per chunk of
// kThreads elements give every element its rank among the ties; the scan ends as soon as both
// counts are complete. Block-uniform loop (all threads reach every barrier).
__device__ __forceinline__ void collect_cut_byte(
    const __half* row, int32_t vocab, uint32_t hi_cut, uint32_t exact_cut, uint32_t ties_needed,
    uint32_t above_expected, int tid, int warp, int lane, uint32_t* s_scan, uint32_t* s_count,
    uint32_t* s_key, int32_t* s_id) {
  uint32_t ties_taken = 0u, above_taken = 0u;
  int parity = 0;
  uint16_t bits = tid < vocab ? __half_as_ushort(__ldg(row + tid)) : 0u;
  for (int32_t base = 0; base < vocab; base += kThreads) {
    const int32_t idx = base + tid;
    const uint16_t key = idx < vocab ? fp16_to_ordered_u16(bits) : 0u;
    // The next chunk is in flight while this one is classified and counted.
    bits = idx + kThreads < vocab ? __half_as_ushort(__ldg(row + idx + kThreads)) : 0u;
    const bool in_byte = is_finite_key(key) && (key >> 8) == hi_cut;
    const bool above = in_byte && key > exact_cut;
    const bool tie = in_byte && key == exact_cut;
    if (above) append_candidate(s_count, s_key, s_id, key, idx);
    const uint32_t tie_ballot = __ballot_sync(kFullWarp, tie);
    const uint32_t above_count = __popc(__ballot_sync(kFullWarp, above));
    if (lane == 0) s_scan[parity * kWarps + warp] = (above_count << 16) | __popc(tie_ballot);
    __syncthreads();
    uint32_t before = 0u, total = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const uint32_t v = s_scan[parity * kWarps + w];
      if (w < warp) before += v;
      total += v;
    }
    if (tie) {
      const uint32_t rank =
          ties_taken + (before & 0xFFFFu) + __popc(tie_ballot & ((1u << lane) - 1u));
      if (rank < ties_needed) append_candidate(s_count, s_key, s_id, key, idx);
    }
    ties_taken += total & 0xFFFFu;
    above_taken += total >> 16;
    parity ^= 1;
    if (ties_taken >= ties_needed && above_taken >= above_expected) break;
  }
}

__global__ __launch_bounds__(kThreads, 1) void local_topk_fp16_kernel(OnecatLocalTopkDesc a) {
  __shared__ uint32_t s_sample_hist[kBins];
  __shared__ uint32_t s_hist[kBins];
  __shared__ uint32_t s_cand_key[kMaxCandidates];
  __shared__ int32_t s_cand_id[kMaxCandidates];
  __shared__ uint32_t s_scan[2 * kWarps];
  __shared__ float s_warp_sum[kWarps];
  __shared__ uint32_t s_warp_max[kWarps];
  __shared__ uint32_t s_cand_count;
  // Written by warp 0 between barriers, read by every thread.
  __shared__ uint32_t s_bound_byte, s_max_key, s_k_eff, s_hi_cut, s_above_hi, s_in_hi;
  __shared__ uint32_t s_exact_cut, s_ties_needed, s_above_lo;
  __shared__ float s_lse, s_probe;

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int32_t vocab = a.local_vocab_size;
  const __half* row_ptr = static_cast<const __half*>(a.logits) + static_cast<int64_t>(row) * vocab;
  const int32_t seq = (a.rows_per_seq > 1) ? (row / a.rows_per_seq) : row;
  const float raw_temp = (a.temperatures != nullptr) ? __ldg(a.temperatures + seq) : 1.0f;
  const float inv_t = (raw_temp > 0.0f) ? (1.0f / raw_temp) : 1.0f;
  const bool need_lse = (a.out_local_lse != nullptr) || (a.out_packed != nullptr);

  if (tid < kBins) {
    s_hist[tid] = 0u;
    s_sample_hist[tid] = 0u;
  }
  if (tid == 0) {
    float probe = -INFINITY;
    if (a.probe_token_ids != nullptr) {
      const int32_t loc = __ldg(a.probe_token_ids + row) - a.vocab_offset;
      if (loc >= 0 && loc < vocab) {
        const float value = __half2float(__ldg(row_ptr + loc));
        if (!isnan(value)) probe = value;
      }
    }
    s_probe = probe;
    s_cand_count = 0u;
  }
  __syncthreads();

  // The bound on the cut byte, from the sample.
#pragma unroll
  for (int step = 0; step < kSampleSteps; ++step) {
    const int32_t idx = tid + step * kThreads;
    const uint16_t key =
        idx < vocab ? fp16_to_ordered_u16(__half_as_ushort(__ldg(row_ptr + idx))) : 0u;
    if (is_finite_key(key)) atomicAdd(&s_sample_hist[key >> 8], 1u);
  }
  __syncthreads();
  if (warp == 0) {
    const HistScan scan = hist_scan(s_sample_hist, lane);
    const bool bounded = scan.total >= static_cast<uint32_t>(a.k);
    const HistCut cut = hist_find(scan, bounded ? static_cast<uint32_t>(a.k) : 1u, lane);
    if (lane == 0) s_bound_byte = bounded ? cut.bin : 0u;
  }
  __syncthreads();
  const uint32_t bound_byte = s_bound_byte;

  // Pass 1: maximum key, histogram of the high byte from the bound up.
  uint32_t max_key = 0u;
  for_each_element(row_ptr, vocab, tid, [&](uint32_t bits, int32_t) {
    const uint16_t key = fp16_to_ordered_u16(static_cast<uint16_t>(bits));
    max_key = max(max_key, static_cast<uint32_t>(key));
    const bool keep = is_finite_key(key) && (key >> 8) >= bound_byte;
    if (keep) atomicAdd(&s_hist[key >> 8], 1u);
  });
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) {
    max_key = max(max_key, __shfl_xor_sync(kFullWarp, max_key, step));
  }
  if (lane == 0) s_warp_max[warp] = max_key;
  __syncthreads();
  if (warp == 0) {
    uint32_t block_max = lane < kWarps ? s_warp_max[lane] : 0u;
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
      block_max = max(block_max, __shfl_xor_sync(kFullWarp, block_max, step));
    }
    const HistScan scan = hist_scan(s_hist, lane);
    const uint32_t k_eff = min(scan.total, static_cast<uint32_t>(a.k));
    const HistCut cut = hist_find(scan, max(k_eff, 1u), lane);
    if (lane == 0) {
      s_max_key = block_max;
      s_k_eff = k_eff;
      s_hi_cut = cut.bin;
      s_above_hi = cut.above;
      s_in_hi = cut.in_bin;
    }
  }
  __syncthreads();

  const uint32_t k_eff = s_k_eff;
  if (k_eff == 0u) {
    emit_local_topk_row(a, row, tid, 0, 0u, s_cand_key, s_cand_id, -INFINITY, s_probe, false);
    return;
  }

  const float max_val = ordered_u16_to_f32(static_cast<uint16_t>(s_max_key));
  const uint32_t hi_cut = s_hi_cut, above_hi = s_above_hi;
  const bool fast_path = above_hi + s_in_hi <= kMaxCandidates;
  const bool calc_lse = need_lse && isfinite(max_val);
  if (!fast_path && tid < kBins) s_hist[tid] = 0u;
  __syncthreads();

  // Pass 2: the logsumexp terms, the candidates, and (crowded byte) the low-byte histogram.
  float local_sumexp = 0.0f;
  for_each_element(row_ptr, vocab, tid, [&](uint32_t bits, int32_t idx) {
    const uint16_t key = fp16_to_ordered_u16(static_cast<uint16_t>(bits));
    const bool finite = is_finite_key(key);
    if (finite && calc_lse) {
      local_sumexp += expf((__half2float(__ushort_as_half(static_cast<uint16_t>(bits))) - max_val) * inv_t);
    }
    const uint32_t hi = key >> 8;
    if (finite && (fast_path ? hi >= hi_cut : hi > hi_cut)) {
      append_candidate(&s_cand_count, s_cand_key, s_cand_id, key, idx);
    }
    if (!fast_path) hist_add_bin_coalesced(s_hist, key & 0xFFu, finite && hi == hi_cut, lane);
  });
  local_sumexp = warp_reduce_sum(local_sumexp);
  if (lane == 0) s_warp_sum[warp] = local_sumexp;
  __syncthreads();
  if (warp == 0) {
    if (lane == 0) {
      float lse = -INFINITY;
      if (need_lse) {
        if (isinf(max_val)) {
          lse = (max_val > 0.0f) ? INFINITY : -INFINITY;
        } else {
          float total = 0.0f;
          for (int w = 0; w < kWarps; ++w) total += s_warp_sum[w];
          lse = max_val * inv_t + logf(fmaxf(total, 1e-38f));
        }
      }
      s_lse = lse;
    }
    if (!fast_path) {
      const HistScan scan = hist_scan(s_hist, lane);
      const uint32_t need_hi = k_eff - above_hi;
      const HistCut cut = hist_find(scan, need_hi, lane);
      if (lane == 0) {
        s_exact_cut = (hi_cut << 8) | cut.bin;
        s_ties_needed = need_hi - cut.above;
        s_above_lo = cut.above;
      }
    }
  }
  __syncthreads();

  if (!fast_path) {
    collect_cut_byte(row_ptr, vocab, hi_cut, s_exact_cut, s_ties_needed, s_above_lo, tid, warp,
                     lane, s_scan, &s_cand_count, s_cand_key, s_cand_id);
  }
  __syncthreads();

  const uint32_t cand_count = min(s_cand_count, kMaxCandidates);
  uint32_t n_pow2 = 1u;
  while (n_pow2 < cand_count) n_pow2 <<= 1;
  for (uint32_t i = cand_count + static_cast<uint32_t>(tid); i < n_pow2;
       i += static_cast<uint32_t>(kThreads)) {
    s_cand_key[i] = 0u;
    s_cand_id[i] = -1;
  }
  __syncthreads();
  bitonic_sort_desc<uint32_t>(s_cand_key, s_cand_id, n_pow2, tid, kThreads);
  emit_local_topk_row(a, row, tid, static_cast<int32_t>(k_eff), cand_count, s_cand_key, s_cand_id,
                      s_lse, s_probe, false);
}

}  // namespace

OnecatStatus launch_local_topk_fp16(const OnecatLocalTopkDesc& d, cudaStream_t stream) {
  local_topk_fp16_kernel<<<static_cast<unsigned int>(d.num_rows), kThreads, 0, stream>>>(d);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_local_topk_fp16");
}

}  // namespace onecat::sm70::topk

// SPDX-License-Identifier: Apache-2.0
// Shared device helpers of the local Top-K kernels (rejection_sampler.cu: FP32 rows and the TP
// merge; local_topk_fp16.cu: FP16 rows): ordered keys, the packed output row, the candidate order
// and the sort. STRICT HYGIENE: Zero Torch / Python / getenv. Zero local memory.
#pragma once

#include "../common/core_common.cuh"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace onecat::sm70::topk {

constexpr int32_t kMaxTopK = 64;
constexpr uint16_t kFp16NegInfOrd = 0x03FFu;
constexpr uint32_t kF32NegInfOrd = 0x007FFFFFu;

__device__ __forceinline__ uint16_t fp16_to_ordered_u16(uint16_t bits) {
  if ((bits & 0x7FFFu) > 0x7C00u) return 0u;  // NaN < -INFINITY (0x03FF)
  if ((bits & 0x7FFFu) == 0u) bits = 0u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits ^ 0x8000u);
}

__device__ __forceinline__ float ordered_u16_to_f32(uint16_t ord) {
  if (ord == 0u) return -INFINITY;
  const uint16_t bits = (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u)
                                        : static_cast<uint16_t>(~ord);
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
  if (isnan(v)) return 0u;  // NaN < -INFINITY (0x007FFFFF)
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t ord) {
  if (ord == 0u) return -INFINITY;
  const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
  return __uint_as_float(u);
}

__device__ __forceinline__ void hist_add_bin_coalesced(uint32_t* s_hist,
                                                       uint32_t bin,
                                                       bool active_item,
                                                       int32_t lane) {
  const uint32_t mask = __ballot_sync(__activemask(), active_item);
  if (!active_item) return;
  const uint32_t match = __match_any_sync(mask, bin);
  if (lane == (__ffs(match) - 1)) {
    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(match)));
  }
}

template <typename KeyT>
__device__ __forceinline__ bool cand_is_better(KeyT ka, int32_t ia, KeyT kb,
                                               int32_t ib) {
  const bool a_ok = (ia >= 0), b_ok = (ib >= 0);
  if (a_ok != b_ok) return a_ok;
  return a_ok && ((ka > kb) || (ka == kb && ia < ib));
}

template <>
__device__ __forceinline__ bool cand_is_better<float>(float va, int32_t ia,
                                                      float vb, int32_t ib) {
  const bool a_ok = (ia >= 0) && !isnan(va);
  const bool b_ok = (ib >= 0) && !isnan(vb);
  if (a_ok != b_ok) return a_ok;
  return a_ok && ((va > vb) || (va == vb && ia < ib));
}

// Parallel SMEM bitonic sort descending by (key, -id). Zero local memory.
template <typename KeyT>
__device__ __forceinline__ void bitonic_sort_desc(KeyT* s_key, int32_t* s_id,
                                                  uint32_t n_pow2, int32_t tid,
                                                  int32_t nthreads) {
  for (uint32_t k = 2u; k <= n_pow2; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
      for (uint32_t i = static_cast<uint32_t>(tid); i < n_pow2;
           i += static_cast<uint32_t>(nthreads)) {
        const uint32_t ixj = i ^ j;
        if (ixj > i) {
          const KeyT ka = s_key[i], kb = s_key[ixj];
          const int32_t ia = s_id[i], ib = s_id[ixj];
          const bool want_best_first = ((i & k) == 0u);
          const bool do_swap = want_best_first
                                   ? cand_is_better<KeyT>(kb, ib, ka, ia)
                                   : cand_is_better<KeyT>(ka, ia, kb, ib);
          if (do_swap) {
            s_key[i] = kb;
            s_key[ixj] = ka;
            s_id[i] = ib;
            s_id[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void emit_local_topk_row(
    const OnecatLocalTopkDesc& a, int32_t row, int32_t tid, int32_t k_eff,
    uint32_t cand_cnt, const uint32_t* s_cand_key, const int32_t* s_cand_id,
    float local_lse, float probe_val, bool is_fp32) {
  const int32_t k = a.k;
  const int32_t pack_stride = 2 * k + 2;
  if (tid < k) {
    float val = -INFINITY;
    int32_t gid = -1;
    if (tid < k_eff && static_cast<uint32_t>(tid) < cand_cnt &&
        s_cand_id[tid] >= 0) {
      val = is_fp32 ? ordered_u32_to_f32(s_cand_key[tid])
                    : ordered_u16_to_f32(static_cast<uint16_t>(s_cand_key[tid]));
      gid = a.vocab_offset + s_cand_id[tid];
    }
    if (a.out_topk_vals != nullptr)
      a.out_topk_vals[static_cast<int64_t>(row) * k + tid] = val;
    if (a.out_topk_ids != nullptr)
      a.out_topk_ids[static_cast<int64_t>(row) * k + tid] = gid;
    if (a.out_packed != nullptr) {
      uint32_t* prow = a.out_packed + static_cast<int64_t>(row) * pack_stride;
      prow[tid] = __float_as_uint(val);
      prow[k + tid] = static_cast<uint32_t>(gid);
    }
  }
  if (tid == 0) {
    if (a.out_local_lse != nullptr) a.out_local_lse[row] = local_lse;
    if (a.out_probe_vals != nullptr) a.out_probe_vals[row] = probe_val;
    if (a.out_packed != nullptr) {
      uint32_t* prow = a.out_packed + static_cast<int64_t>(row) * pack_stride;
      prow[2 * k] = __float_as_uint(local_lse);
      prow[2 * k + 1] = __float_as_uint(probe_val);
    }
  }
}

}  // namespace onecat::sm70::topk

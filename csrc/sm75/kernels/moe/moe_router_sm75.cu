// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 MoE Router (Softmax / Sigmoid / SqrtSoftplus),
// Fused Router+Shared-Up+CSR-Plan & GEMV-TopK-Plan Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"

#include "moe_router_fused_sm75.hpp"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::silu_f32;
using onecat::sm75::warp_reduce_max;
using onecat::sm75::warp_reduce_sum;

constexpr int kMaxExpertsSmem = 1024;
constexpr int kMaxInplaceSlots = 16384;

static __device__ __forceinline__ float sqrt_softplus_f32(float x) {
  const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
  return sqrtf(fmaxf(sp, 0.0f));
}

// ============================================================================
// 1. General MoE Router Top-K (Softmax / Sigmoid / SqrtSoftplus, FP16 / FP32)
//    Shared memory: ~8.3 KiB (<< 64 KiB Turing limit).
// ============================================================================

template <bool LOGITS_FP32>
__global__ __launch_bounds__(128, 4) void moe_router_topk_sm75_kernel(
    const void* __restrict__ logits, const float* __restrict__ e_score_bias,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    int32_t scoring_func, bool norm_topk_prob, float routed_scaling_factor) {
  __shared__ float s_scores[kMaxExpertsSmem];
  __shared__ float s_choice[kMaxExpertsSmem];
  __shared__ float s_w[4];
  __shared__ float s_topk_w[64];
  __shared__ float s_bval[4];
  __shared__ int32_t s_bid[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t row_off = static_cast<size_t>(tok) * num_experts;

  auto load_x = [&](int e) -> float {
    if constexpr (LOGITS_FP32) {
      return __ldg(static_cast<const float*>(logits) + row_off + e);
    } else {
      return __half2float(
          __ldg(static_cast<const half*>(logits) + row_off + e));
    }
  };

  if (scoring_func == 0) {
    float lmax = -1e30f;
    for (int e = tid; e < num_experts; e += 128) lmax = fmaxf(lmax, load_x(e));
    lmax = warp_reduce_max(lmax);
    if (lane == 0) s_w[warp] = lmax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
    float lsum = 0.0f;
    for (int e = tid; e < num_experts; e += 128) {
      const float ex = __expf(load_x(e) - gmax);
      s_scores[e] = ex;
      lsum += ex;
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) s_w[warp] = lsum;
    __syncthreads();
    const float inv_sum =
        1.0f / fmaxf(s_w[0] + s_w[1] + s_w[2] + s_w[3], 1e-20f);
    for (int e = tid; e < num_experts; e += 128) {
      const float sc = s_scores[e] * inv_sum;
      const float bias =
          (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  } else if (scoring_func == 1) {
    for (int e = tid; e < num_experts; e += 128) {
      const float sc = 1.0f / (1.0f + __expf(-load_x(e)));
      const float bias =
          (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  } else {
    for (int e = tid; e < num_experts; e += 128) {
      const float sc = sqrt_softplus_f32(load_x(e));
      const float bias =
          (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  }
  __syncthreads();

  int32_t* id_out = out_ids + static_cast<size_t>(tok) * top_k;
  float* w_out = out_weights + static_cast<size_t>(tok) * top_k;

  for (int k = 0; k < top_k; ++k) {
    float bv = -1e30f;
    int32_t bi = num_experts;
    for (int e = tid; e < num_experts; e += 128) {
      const float c = s_choice[e];
      if (c > bv || (c == bv && e < bi)) {
        bv = c;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_bval[warp] = bv;
      s_bid[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fbv = s_bval[0];
      int32_t fbi = s_bid[0];
      for (int w = 1; w < 4; ++w) {
        if (s_bval[w] > fbv || (s_bval[w] == fbv && s_bid[w] < fbi)) {
          fbv = s_bval[w];
          fbi = s_bid[w];
        }
      }
      if (fbi >= num_experts) fbi = 0;
      id_out[k] = fbi;
      s_topk_w[k] = s_scores[fbi];
      s_choice[fbi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += s_topk_w[k];
    const float w =
        norm_topk_prob ? (s_topk_w[tid] / fmaxf(sum, 1e-20f)) : s_topk_w[tid];
    w_out[tid] = w * routed_scaling_factor;
  }
}

// ============================================================================
// 2. CSR Route Plan Builders (separate & zero-scratch in-place)
//    Separate: 8 KiB SMEM. In-place: 40 KiB SMEM (<= 48 KiB default, <= 64 KiB).
// ============================================================================

__global__ __launch_bounds__(256, 2) void moe_build_csr_plan_sm75_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int32_t num_tokens,
    int32_t num_experts, int32_t top_k) {
  __shared__ int32_t s_counts[kMaxExpertsSmem];
  __shared__ int32_t s_offsets[kMaxExpertsSmem];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t S = num_tokens * top_k;
  const int32_t max_groups = min(num_experts, S);

  for (int e = tid; e < num_experts; e += 256) s_counts[e] = 0;
  for (int g = tid; g < max_groups; g += 256) {
    gids[g] = 0;
    goff[g] = S;
  }
  if (tid == 0) goff[max_groups] = S;
  __syncthreads();

  for (int s = tid; s < S; s += 256) {
    const int32_t e = expert_ids[s];
    if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int32_t grp = 0;
    int32_t off = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int32_t cnt = s_counts[e];
      if (cnt > 0) {
        gids[grp] = e;
        goff[grp] = off;
        s_offsets[e] = off;
        off += cnt;
        ++grp;
      } else {
        s_offsets[e] = 0;
      }
    }
    for (int g = grp; g <= max_groups; ++g) goff[g] = off;
  }
  __syncthreads();

  for (int s = tid; s < S; s += 256) {
    const int32_t e = expert_ids[s];
    if (e >= 0 && e < num_experts) {
      const int32_t pos = atomicAdd(&s_offsets[e], 1);
      perm[pos] = s;
    }
  }
}

__global__ __launch_bounds__(256, 1) void moe_build_csr_plan_inplace_sm75_kernel(
    int32_t* __restrict__ perm_inout, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int32_t num_tokens, int32_t num_experts,
    int32_t top_k) {
  __shared__ uint16_t s_eids[kMaxInplaceSlots];
  __shared__ int32_t s_counts[kMaxExpertsSmem];
  __shared__ int32_t s_offsets[kMaxExpertsSmem];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t S = num_tokens * top_k;
  const int32_t max_groups = min(num_experts, S);

  for (int e = tid; e < num_experts; e += 256) s_counts[e] = 0;
  for (int g = tid; g < max_groups; g += 256) {
    gids[g] = 0;
    goff[g] = S;
  }
  if (tid == 0) goff[max_groups] = S;
  __syncthreads();

  for (int s = tid; s < S; s += 256) {
    const int32_t e = perm_inout[s];
    if (e >= 0 && e < num_experts) {
      s_eids[s] = static_cast<uint16_t>(e);
      atomicAdd(&s_counts[e], 1);
    } else {
      s_eids[s] = 0xFFFFu;
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t grp = 0;
    int32_t off = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int32_t cnt = s_counts[e];
      if (cnt > 0) {
        gids[grp] = e;
        goff[grp] = off;
        s_offsets[e] = off;
        off += cnt;
        ++grp;
      } else {
        s_offsets[e] = 0;
      }
    }
    for (int g = grp; g <= max_groups; ++g) goff[g] = off;
  }
  __syncthreads();

  for (int s = tid; s < S; s += 256) {
    const uint16_t eu = s_eids[s];
    if (eu != 0xFFFFu) {
      const int32_t pos = atomicAdd(&s_offsets[eu], 1);
      perm_inout[pos] = s;
    }
  }
}

// ============================================================================
// 3. Vectorized __ldcs Router GEMV & Shared Expert Gate+Up+SiLU (616 GB/s)
// ============================================================================

template <bool OUT_FP32>
__global__ __launch_bounds__(128, 4) void router_gemv_fp16_sm75_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    void* __restrict__ out, int32_t m, int32_t n_out, int32_t k) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t e = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= m || e >= n_out) return;

  const half* xp = x + static_cast<size_t>(tok) * k;
  const half* wp = w + static_cast<size_t>(e) * k;
  float acc = 0.0f;
  if ((k & 7) == 0 && (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) {
    const int32_t kv = k >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xp);
    const uint4* w4 = reinterpret_cast<const uint4*>(wp);
    for (int32_t j = lane; j < kv; j += 32) {
      const uint4 xv = __ldg(x4 + j);
      const uint4 wv = ld_global_cs_u4(w4 + j);
      const half2* xh = reinterpret_cast<const half2*>(&xv);
      const half2* wh = reinterpret_cast<const half2*>(&wv);
      const float2 p0 = __half22float2(__hmul2(xh[0], wh[0]));
      const float2 p1 = __half22float2(__hmul2(xh[1], wh[1]));
      const float2 p2 = __half22float2(__hmul2(xh[2], wh[2]));
      const float2 p3 = __half22float2(__hmul2(xh[3], wh[3]));
      acc += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
    }
  } else {
    for (int32_t j = lane; j < k; j += 32) {
      acc = fmaf(__half2float(__ldg(xp + j)), __half2float(__ldg(wp + j)), acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    const size_t idx = static_cast<size_t>(tok) * n_out + e;
    if constexpr (OUT_FP32) {
      static_cast<float*>(out)[idx] = acc;
    } else {
      static_cast<half*>(out)[idx] = __float2half(acc);
    }
  }
}

// Zero-scratch fused Router GEMV + Softmax Top-K (fallback when both
// router_out and scratch are NULL/undersized). SMEM: ~8.5 KiB.
__global__ __launch_bounds__(256, 2) void router_gemv_topk_fused_sm75_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t num_tokens, int32_t num_experts, int32_t hidden_size,
    int32_t top_k) {
  __shared__ float s_scores[kMaxExpertsSmem];
  __shared__ float s_choice[kMaxExpertsSmem];
  __shared__ float s_w[8];
  __shared__ float s_topk_w[64];
  __shared__ float s_bval[8];
  __shared__ int32_t s_bid[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const half* xp = x + static_cast<size_t>(tok) * hidden_size;
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(rw) & 15u) == 0u);
  const int32_t kv = hidden_size >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(xp);

  // 8 warps collaboratively compute dot products for all num_experts.
  for (int32_t e = warp; e < num_experts; e += 8) {
    const half* wp = rw + static_cast<size_t>(e) * hidden_size;
    float acc = 0.0f;
    if (vec8) {
      const uint4* w4 = reinterpret_cast<const uint4*>(wp);
      for (int32_t j = lane; j < kv; j += 32) {
        const uint4 xv = __ldg(x4 + j);
        const uint4 wv = ld_global_cs_u4(w4 + j);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const float2 p0 = __half22float2(__hmul2(xh[0], wh[0]));
        const float2 p1 = __half22float2(__hmul2(xh[1], wh[1]));
        const float2 p2 = __half22float2(__hmul2(xh[2], wh[2]));
        const float2 p3 = __half22float2(__hmul2(xh[3], wh[3]));
        acc += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
      }
    } else {
      for (int32_t j = lane; j < hidden_size; j += 32) {
        acc = fmaf(__half2float(__ldg(xp + j)), __half2float(__ldg(wp + j)),
                   acc);
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_scores[e] = acc;
  }
  __syncthreads();

  float lmax = -1e30f;
  for (int e = tid; e < num_experts; e += 256) lmax = fmaxf(lmax, s_scores[e]);
  lmax = warp_reduce_max(lmax);
  if (lane == 0) s_w[warp] = lmax;
  __syncthreads();
  float gmax = s_w[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_w[w]);

  float lsum = 0.0f;
  for (int e = tid; e < num_experts; e += 256) {
    const float ex = __expf(s_scores[e] - gmax);
    s_scores[e] = ex;
    lsum += ex;
  }
  lsum = warp_reduce_sum(lsum);
  if (lane == 0) s_w[warp] = lsum;
  __syncthreads();
  float gsum = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) gsum += s_w[w];
  const float inv_sum = 1.0f / fmaxf(gsum, 1e-20f);
  for (int e = tid; e < num_experts; e += 256) {
    const float sc = s_scores[e] * inv_sum;
    s_scores[e] = sc;
    s_choice[e] = sc;
  }
  __syncthreads();

  int32_t* id_out = out_ids + static_cast<size_t>(tok) * top_k;
  float* w_out = out_weights + static_cast<size_t>(tok) * top_k;

  for (int k = 0; k < top_k; ++k) {
    float bv = -1e30f;
    int32_t bi = num_experts;
    for (int e = tid; e < num_experts; e += 256) {
      const float c = s_choice[e];
      if (c > bv || (c == bv && e < bi)) {
        bv = c;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_bval[warp] = bv;
      s_bid[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fbv = s_bval[0];
      int32_t fbi = s_bid[0];
      for (int w = 1; w < 8; ++w) {
        if (s_bval[w] > fbv || (s_bval[w] == fbv && s_bid[w] < fbi)) {
          fbv = s_bval[w];
          fbi = s_bid[w];
        }
      }
      if (fbi >= num_experts) fbi = 0;
      id_out[k] = fbi;
      s_topk_w[k] = s_scores[fbi];
      s_choice[fbi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += s_topk_w[k];
    w_out[tid] = s_topk_w[tid] / fmaxf(sum, 1e-20f);
  }
}

__global__ __launch_bounds__(128, 4) void shared_gate_up_silu_fp16_sm75_kernel(
    const half* __restrict__ x, const half* __restrict__ sw,
    half* __restrict__ out, int32_t m, int32_t inter, int32_t k) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= m || col >= inter) return;

  const half* xp = x + static_cast<size_t>(tok) * k;
  const half* wg = sw + static_cast<size_t>(col) * k;
  const half* wu = sw + static_cast<size_t>(col + inter) * k;
  float g = 0.0f, u = 0.0f;
  if ((k & 7) == 0 && (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wg) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wu) & 15u) == 0u) {
    const int32_t kv = k >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xp);
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu);
    for (int32_t j = lane; j < kv; j += 32) {
      const uint4 xv = __ldg(x4 + j);
      const uint4 gv = ld_global_cs_u4(wg4 + j);
      const uint4 uv = ld_global_cs_u4(wu4 + j);
      const half2* xh = reinterpret_cast<const half2*>(&xv);
      const half2* gh = reinterpret_cast<const half2*>(&gv);
      const half2* uh = reinterpret_cast<const half2*>(&uv);
      const float2 pg0 = __half22float2(__hmul2(xh[0], gh[0]));
      const float2 pg1 = __half22float2(__hmul2(xh[1], gh[1]));
      const float2 pg2 = __half22float2(__hmul2(xh[2], gh[2]));
      const float2 pg3 = __half22float2(__hmul2(xh[3], gh[3]));
      g += (pg0.x + pg0.y) + (pg1.x + pg1.y) + (pg2.x + pg2.y) + (pg3.x + pg3.y);
      const float2 pu0 = __half22float2(__hmul2(xh[0], uh[0]));
      const float2 pu1 = __half22float2(__hmul2(xh[1], uh[1]));
      const float2 pu2 = __half22float2(__hmul2(xh[2], uh[2]));
      const float2 pu3 = __half22float2(__hmul2(xh[3], uh[3]));
      u += (pu0.x + pu0.y) + (pu1.x + pu1.y) + (pu2.x + pu2.y) + (pu3.x + pu3.y);
    }
  } else {
    for (int32_t j = lane; j < k; j += 32) {
      const float xv = __half2float(__ldg(xp + j));
      g = fmaf(xv, __half2float(__ldg(wg + j)), g);
      u = fmaf(xv, __half2float(__ldg(wu + j)), u);
    }
  }
  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);
  if (lane == 0) {
    out[static_cast<size_t>(tok) * inter + col] =
        __float2half(silu_f32(g) * u);
  }
}

__global__ __launch_bounds__(256, 4) void clamp_swiglu_inplace_sm75_kernel(
    half* __restrict__ data, int32_t count, float limit) {
  const int32_t i =
      static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float v = __half2float(data[i]);
  if (v > limit) v = limit;
  if (v < -limit) v = -limit;
  data[i] = __float2half(v);
}

}  // namespace

// ============================================================================
// Public C ABI Exports (9 symbols)
// ============================================================================

extern "C" OnecatStatus onecat_moe_router_topk(const OnecatMoeRouterDesc* desc,
                                               OnecatStream stream) {
  if (!desc || desc->num_tokens < 0 || desc->num_experts <= 0 ||
      desc->top_k <= 0 || desc->top_k > desc->num_experts ||
      desc->num_experts > kMaxExpertsSmem || desc->scoring_func < 0 ||
      desc->scoring_func > 2) {
    onecat::detail::set_last_error("onecat_moe_router_topk: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->logits || !desc->out_expert_ids || !desc->out_expert_weights) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_router_topk");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->logits_fp32) {
    moe_router_topk_sm75_kernel<true><<<
        static_cast<unsigned>(desc->num_tokens), 128, 0, cu_stream>>>(
        desc->logits, static_cast<const float*>(desc->e_score_bias),
        desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
        desc->num_experts, desc->top_k, desc->scoring_func,
        desc->norm_topk_prob, desc->routed_scaling_factor);
  } else {
    moe_router_topk_sm75_kernel<false><<<
        static_cast<unsigned>(desc->num_tokens), 128, 0, cu_stream>>>(
        desc->logits, static_cast<const float*>(desc->e_score_bias),
        desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
        desc->num_experts, desc->top_k, desc->scoring_func,
        desc->norm_topk_prob, desc->routed_scaling_factor);
  }
  return check_kernel_launch("moe_router_topk_sm75");
}

extern "C" OnecatStatus onecat_router_pack_fp16_weights(
    const void* src_rw, void* dst_rw, const void* src_sw, void* dst_sw,
    OnecatStream stream) {
  if (!src_rw || !dst_rw || !src_sw || !dst_sw) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "router_pack_fp16_weights");
  }
  return onecat::sm75::router_fused_pack(src_rw, dst_rw, src_sw, dst_sw,
                                         onecat::detail::unwrap_stream(stream));
}

extern "C" size_t onecat_moe_router_scratch_bytes(int32_t num_experts,
                                                  int32_t hidden_size,
                                                  int32_t shared_inter,
                                                  int32_t top_k) {
  const int32_t E = (num_experts > 0) ? num_experts : 256;
  if (E > kMaxExpertsSmem) return 0u;
  if (onecat::sm75::router_fused_shape(E, hidden_size > 0 ? hidden_size : 2048,
                                       shared_inter > 0 ? shared_inter : 128,
                                       top_k > 0 ? top_k : 8)) {
    return onecat::sm75::router_fused_scratch_bytes();
  }
  // Enough FP32 logits scratch for M <= 8 decode without global state/malloc.
  return align_up_size(8u * static_cast<size_t>(E) * sizeof(float), 256u);
}

extern "C" OnecatStatus onecat_moe_router_plan_shared_up(
    const OnecatMoeRouterPlanDesc* desc, OnecatStream stream) {
  if (!desc || !desc->x || !desc->rw_packed || !desc->sw_packed ||
      !desc->shared_out || !desc->weights || !desc->perm || !desc->gids ||
      !desc->goff || desc->num_tokens <= 0) {
    onecat::detail::set_last_error("onecat_moe_router_plan_shared_up: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t m = desc->num_tokens;
  const int32_t E = (desc->num_experts > 0) ? desc->num_experts : 256;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t SI = (desc->shared_inter > 0) ? desc->shared_inter : 128;
  const int32_t K = (desc->top_k > 0) ? desc->top_k : 8;
  const int32_t S = m * K;
  if (E > kMaxExpertsSmem || K <= 0 || K > E || S > kMaxInplaceSlots) {
    onecat::detail::set_last_error(
        "onecat_moe_router_plan_shared_up: unsupported shape");
    return ONECAT_ERR_INVALID_ARG;
  }
  // These shapes read the weights in the order of onecat_router_pack_fp16_weights.
  const bool fused = onecat::sm75::router_fused_shape(E, H, SI, K);
  if (fused && m > 8 && desc->router_out == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_router_plan_shared_up: router_out needed above 8 rows");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_router_plan_shared_up");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  OnecatStatus st = ONECAT_OK;

  if (fused) {
    st = onecat::sm75::router_fused_launch(desc, SI, cu_stream);
    if (st != ONECAT_OK || m <= onecat::sm75::kRouterFusedPlanRows) return st;
  } else {
    // 1. Router logits + Softmax Top-K (writes topk expert_ids into desc->perm).
    const size_t need_f32_logits =
        static_cast<size_t>(m) * static_cast<size_t>(E) * sizeof(float);
    if (desc->scratch != nullptr && desc->scratch_bytes >= need_f32_logits) {
      float* d_logits = static_cast<float*>(desc->scratch);
      const dim3 rgrid(static_cast<unsigned>(ceil_div(E, 4)),
                       static_cast<unsigned>(m));
      router_gemv_fp16_sm75_kernel<true><<<rgrid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->rw_packed), d_logits, m, E, H);
      st = check_kernel_launch("router_gemv_fp16_sm75");
      if (st != ONECAT_OK) return st;

      moe_router_topk_sm75_kernel<true><<<static_cast<unsigned>(m), 128, 0,
                                          cu_stream>>>(
          d_logits, nullptr, desc->perm, desc->weights, m, E, K, 0, true, 1.0f);
      st = check_kernel_launch("moe_router_topk_sm75");
      if (st != ONECAT_OK) return st;
    } else if (desc->router_out != nullptr) {
      const dim3 rgrid(static_cast<unsigned>(ceil_div(E, 4)),
                       static_cast<unsigned>(m));
      router_gemv_fp16_sm75_kernel<false><<<rgrid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->rw_packed), desc->router_out, m, E, H);
      st = check_kernel_launch("router_gemv_fp16_sm75");
      if (st != ONECAT_OK) return st;

      moe_router_topk_sm75_kernel<false><<<static_cast<unsigned>(m), 128, 0,
                                           cu_stream>>>(
          desc->router_out, nullptr, desc->perm, desc->weights, m, E, K, 0, true,
          1.0f);
      st = check_kernel_launch("moe_router_topk_sm75");
      if (st != ONECAT_OK) return st;
    } else {
      // Zero-scratch fused path when both scratch and router_out are unavailable.
      router_gemv_topk_fused_sm75_kernel<<<static_cast<unsigned>(m), 256, 0,
                                           cu_stream>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->rw_packed), desc->perm, desc->weights,
          m, E, H, K);
      st = check_kernel_launch("router_gemv_topk_fused_sm75");
      if (st != ONECAT_OK) return st;
    }

    // 2. Shared expert gate+up+SiLU = silu(X @ SW_gate^T) * (X @ SW_up^T)
    const dim3 sgrid(static_cast<unsigned>(ceil_div(SI, 4)),
                     static_cast<unsigned>(m));
    shared_gate_up_silu_fp16_sm75_kernel<<<sgrid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->sw_packed),
        static_cast<half*>(desc->shared_out), m, SI, H);
    st = check_kernel_launch("shared_gate_up_silu_fp16_sm75");
    if (st != ONECAT_OK) return st;
  }

  // 3. Build CSR plan in-place from expert_ids staged in desc->perm.
  moe_build_csr_plan_inplace_sm75_kernel<<<1, 256, 0, cu_stream>>>(
      desc->perm, desc->gids, desc->goff, m, E, K);
  return check_kernel_launch("moe_build_csr_plan_inplace_sm75");
}

extern "C" OnecatStatus onecat_moe_router_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream) {
  if (!desc || !desc->logits_fp32 || !desc->out_ids || !desc->out_weights) {
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatMoeRouterDesc rd{};
  rd.logits = desc->logits_fp32;
  rd.e_score_bias = desc->bias_fp32;
  rd.out_expert_ids = desc->out_ids;
  rd.out_expert_weights = desc->out_weights;
  rd.num_tokens = desc->num_tokens;
  rd.num_experts = desc->num_experts;
  rd.top_k = desc->top_k;
  rd.scoring_func = 2;
  rd.norm_topk_prob = desc->norm_topk_prob;
  rd.routed_scaling_factor = desc->routed_scaling_factor;
  rd.logits_fp32 = true;
  return onecat_moe_router_topk(&rd, stream);
}

extern "C" OnecatStatus onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream) {
  if (!desc || !desc->x_fp16 || !desc->w_fp16 || !desc->ws_scores_fp32 ||
      !desc->out_ids || !desc->out_weights || desc->num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "rgsp");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 rgrid(static_cast<unsigned>(ceil_div(desc->num_experts, 4)),
                   static_cast<unsigned>(desc->num_tokens));
  router_gemv_fp16_sm75_kernel<true><<<rgrid, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->x_fp16),
      static_cast<const half*>(desc->w_fp16), desc->ws_scores_fp32,
      desc->num_tokens, desc->num_experts, desc->hidden_size);
  OnecatStatus st = check_kernel_launch("router_gemv_fp16_sm75");
  if (st != ONECAT_OK) return st;

  OnecatMoeRouterSqrtSpDesc tk = *desc;
  tk.logits_fp32 = desc->ws_scores_fp32;
  return onecat_moe_router_topk_sqrtsoftplus_fp32(&tk, stream);
}

extern "C" OnecatStatus onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, int32_t* out_perm, int32_t* out_gids,
    int32_t* out_goff, OnecatStream stream) {
  OnecatStatus st = onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(desc, stream);
  if (st != ONECAT_OK) return st;
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "rgpp");
  moe_build_csr_plan_sm75_kernel<<<1, 256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      desc->out_ids, out_perm, out_gids, out_goff, desc->num_tokens,
      desc->num_experts, desc->top_k);
  return check_kernel_launch("moe_build_csr_plan_sm75");
}

extern "C" OnecatStatus onecat_moe_shared_gu_router_plan_sqrtsp_m8(
    OnecatSession sess, const OnecatMoeRouterSqrtSpDesc* router_desc,
    const void* shared_gu_codes, const float* shared_gu_scales,
    void* shared_mid_fp16, float* ws_sh_part_fp32, size_t ws_sh_bytes,
    int32_t shared_inter, int32_t block_n, int32_t block_k, float swiglu_limit,
    int32_t* out_perm, int32_t* out_gids, int32_t* out_goff,
    OnecatStream stream) {
  if (!router_desc || router_desc->num_tokens <= 0) return ONECAT_OK;
  OnecatStatus st = onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
      router_desc, out_perm, out_gids, out_goff, stream);
  if (st != ONECAT_OK) return st;
  const void* w_arr[1] = {shared_gu_codes};
  const void* s_arr[1] = {shared_gu_scales};
  void* o_arr[1] = {shared_mid_fp16};
  const int32_t wn[1] = {2 * shared_inter};
  const int32_t on[1] = {shared_inter};
  OnecatDenseLinearExDesc ld{};
  ld.a_fp16 = router_desc->x_fp16;
  ld.w_codes = w_arr;
  ld.w_scales = s_arr;
  ld.outputs = o_arr;
  ld.w_n_list = wn;
  ld.out_n_list = on;
  ld.workspace = ws_sh_part_fp32;
  ld.workspace_bytes = ws_sh_bytes;
  ld.num_weights = 1;
  ld.num_outs = 1;
  ld.m = router_desc->num_tokens;
  ld.k = router_desc->hidden_size;
  ld.block_n = block_n;
  ld.block_k = block_k;
  ld.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
  ld.layout = ONECAT_LAYOUT_FP8_QPN8;
  ld.fuse_silu_mul = true;
  st = onecat_dense_linear_ex(sess, &ld, stream);
  if (st == ONECAT_OK && swiglu_limit > 0.0f) {
    onecat::detail::ScopedDevice dg(
        onecat::detail::unwrap_stream_device(stream));
    if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "cs");
    const int32_t cnt = router_desc->num_tokens * shared_inter;
    clamp_swiglu_inplace_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(cnt, 256)), 256, 0,
        onecat::detail::unwrap_stream(stream)>>>(
        static_cast<half*>(shared_mid_fp16), cnt, swiglu_limit);
    return check_kernel_launch("clamp_swiglu_inplace_sm75");
  }
  return st;
}

extern "C" OnecatStatus onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
    OnecatSession sess, OnecatComm comm,
    const OnecatMoeRouterSqrtSpDesc* router_desc, const void* shared_gu_codes,
    const float* shared_gu_scales, void* shared_mid_fp16,
    float* ws_sh_part_fp32, size_t ws_sh_bytes, int32_t shared_inter,
    int32_t block_n, int32_t block_k, float swiglu_limit, int32_t* out_perm,
    int32_t* out_gids, int32_t* out_goff, OnecatStream stream) {
  (void)sess;
  (void)comm;
  (void)router_desc;
  (void)shared_gu_codes;
  (void)shared_gu_scales;
  (void)shared_mid_fp16;
  (void)ws_sh_part_fp32;
  (void)ws_sh_bytes;
  (void)shared_inter;
  (void)block_n;
  (void)block_k;
  (void)swiglu_limit;
  (void)out_perm;
  (void)out_gids;
  (void)out_goff;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

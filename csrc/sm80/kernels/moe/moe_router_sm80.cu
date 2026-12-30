// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 MoE Router (Softmax / Sigmoid / SqrtSoftplus),
// Fused Router+Shared-Up+CSR-Plan & GEMV-TopK-Plan Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

constexpr int kMaxExpertsSmem = 1024;

static __device__ __forceinline__ float sqrt_softplus_f32(float x) {
  const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
  return sqrtf(fmaxf(sp, 0.0f));
}

// ============================================================================
// 1. General MoE Router Top-K (Softmax / Sigmoid / SqrtSoftplus, FP16 / FP32)
// ============================================================================

template <bool LOGITS_FP32>
__global__ __launch_bounds__(128, 4) void moe_router_topk_sm80_kernel(
    const void* __restrict__ logits, const float* __restrict__ e_score_bias,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    int32_t scoring_func, bool norm_topk_prob, float routed_scaling_factor) {
  __shared__ float s_scores[kMaxExpertsSmem];
  __shared__ float s_choice[kMaxExpertsSmem];
  __shared__ float s_w[4];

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
      return __half2float(__ldg(static_cast<const half*>(logits) + row_off + e));
    }
  };

  if (scoring_func == 0) {
    // Softmax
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
    const float inv_sum = 1.0f / fmaxf(s_w[0] + s_w[1] + s_w[2] + s_w[3], 1e-20f);
    for (int e = tid; e < num_experts; e += 128) {
      const float sc = s_scores[e] * inv_sum;
      const float bias = (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  } else if (scoring_func == 1) {
    // Sigmoid
    for (int e = tid; e < num_experts; e += 128) {
      const float sc = 1.0f / (1.0f + __expf(-load_x(e)));
      const float bias = (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  } else {
    // SqrtSoftplus
    for (int e = tid; e < num_experts; e += 128) {
      const float sc = sqrt_softplus_f32(load_x(e));
      const float bias = (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  }
  __syncthreads();

  // Select top_k experts iteratively across 128 threads (exact tie-break: lower e)
  int32_t* id_out = out_ids + static_cast<size_t>(tok) * top_k;
  float* w_out = out_weights + static_cast<size_t>(tok) * top_k;
  __shared__ float s_topk_w[64];
  __shared__ float s_bval[4];
  __shared__ int32_t s_bid[4];

  float w_sum = 0.0f;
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
      const float sw = s_scores[fbi];
      s_topk_w[k] = sw;
      w_sum += sw;
      s_choice[fbi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    // Recompute w_sum cleanly from s_topk_w
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += s_topk_w[k];
    const float w =
        norm_topk_prob ? (s_topk_w[tid] / fmaxf(sum, 1e-20f)) : s_topk_w[tid];
    w_out[tid] = w * routed_scaling_factor;
  }
}

// Fast single-warp Softmax Top-K for E <= 256, no bias, top_k <= 16 (zero SMEM!)
template <bool LOGITS_FP32>
__global__ __launch_bounds__(32, 16) void moe_router_topk_warp256_sm80_kernel(
    const void* __restrict__ logits, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t num_tokens, int32_t num_experts,
    int32_t top_k, bool norm_topk_prob, float routed_scaling_factor) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const size_t row_off = static_cast<size_t>(tok) * num_experts;

  float v[8];
  float lmax = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = i * 32 + lane;
    if (e < num_experts) {
      const float x = LOGITS_FP32
                          ? __ldg(static_cast<const float*>(logits) + row_off + e)
                          : __half2float(__ldg(static_cast<const half*>(logits) + row_off + e));
      v[i] = x;
      lmax = fmaxf(lmax, x);
    } else {
      v[i] = -1e30f;
    }
  }
  const float gmax = warp_reduce_max(lmax);
  float lsum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = i * 32 + lane;
    if (e < num_experts) {
      const float ex = __expf(v[i] - gmax);
      v[i] = ex;
      lsum += ex;
    } else {
      v[i] = -1.0f;
    }
  }
  const float inv_sum = 1.0f / fmaxf(warp_reduce_sum(lsum), 1e-20f);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (v[i] >= 0.0f) v[i] *= inv_sum;
  }

  int32_t* id_out = out_ids + static_cast<size_t>(tok) * top_k;
  float* w_out = out_weights + static_cast<size_t>(tok) * top_k;
  float my_w = 0.0f;
  float w_sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    float bv = -1.0f;
    int32_t bi = num_experts;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = i * 32 + lane;
      if (v[i] > bv || (v[i] == bv && e < bi)) {
        bv = v[i];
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
    if (bi >= num_experts) { bi = 0; bv = 0.0f; }
    if (lane == 0) id_out[k] = bi;
    if (lane == k) my_w = bv;
    w_sum += bv;
    if ((bi & 31) == lane) {
      const int slot_i = bi >> 5;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i == slot_i) v[i] = -1.0f;
      }
    }
  }
  if (lane < top_k) {
    const float w = norm_topk_prob ? (my_w / fmaxf(w_sum, 1e-20f)) : my_w;
    w_out[lane] = w * routed_scaling_factor;
  }
}

// Fast single-warp Sigmoid (+ optional bias) Top-K for E <= 128, top_k <= 32 (zero SMEM!)
template <bool LOGITS_FP32>
__global__ __launch_bounds__(32, 16) void moe_router_topk_sigmoid_warp128_sm80_kernel(
    const void* __restrict__ logits, const float* __restrict__ e_score_bias,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    bool norm_topk_prob, float routed_scaling_factor) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const size_t row_off = static_cast<size_t>(tok) * num_experts;

  float sc[4], ch[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = i * 32 + lane;
    if (e < num_experts) {
      const float x = LOGITS_FP32
                          ? __ldg(static_cast<const float*>(logits) + row_off + e)
                          : __half2float(__ldg(static_cast<const half*>(logits) + row_off + e));
      const float s = 1.0f / (1.0f + __expf(-x));
      const float b = (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      sc[i] = s;
      ch[i] = s + b;
    } else {
      sc[i] = 0.0f;
      ch[i] = -1e30f;
    }
  }

  int32_t* id_out = out_ids + static_cast<size_t>(tok) * top_k;
  float* w_out = out_weights + static_cast<size_t>(tok) * top_k;
  float my_w = 0.0f;
  float w_sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    float bv = -1e30f;
    int32_t bi = num_experts;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = i * 32 + lane;
      if (ch[i] > bv || (ch[i] == bv && e < bi)) {
        bv = ch[i];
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
    if (bi >= num_experts) bi = 0;
    const int32_t owner = bi & 31;
    const int32_t slot_i = bi >> 5;
    float win_sc = 0.0f;
    if (lane == owner) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i == slot_i) {
          win_sc = sc[i];
          ch[i] = -1e30f;
        }
      }
    }
    win_sc = __shfl_sync(0xffffffffu, win_sc, owner);
    if (lane == 0) id_out[k] = bi;
    if (lane == k) my_w = win_sc;
    w_sum += win_sc;
  }
  if (lane < top_k) {
    const float w = norm_topk_prob ? (my_w / fmaxf(w_sum, 1e-20f)) : my_w;
    w_out[lane] = w * routed_scaling_factor;
  }
}

// ============================================================================
// 2. CSR Route Plan Builder (expert_ids [M, top_k] -> perm, gids, goff)
// ============================================================================

__global__ __launch_bounds__(256, 2) void moe_build_csr_plan_sm80_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int32_t num_tokens,
    int32_t num_experts, int32_t top_k) {
  __shared__ int32_t s_counts[kMaxExpertsSmem];
  __shared__ int32_t s_offsets[kMaxExpertsSmem];
  __shared__ int32_t s_wc[8];
  __shared__ int32_t s_wnz[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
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

  if (num_experts <= 256) {
    const int32_t c = (tid < num_experts) ? s_counts[tid] : 0;
    const int32_t nz = (c > 0) ? 1 : 0;
    int32_t c_scan = c;
    int32_t nz_scan = nz;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int32_t oc = __shfl_up_sync(0xffffffffu, c_scan, d);
      const int32_t on = __shfl_up_sync(0xffffffffu, nz_scan, d);
      if (lane >= d) {
        c_scan += oc;
        nz_scan += on;
      }
    }
    if (lane == 31) {
      s_wc[warp] = c_scan;
      s_wnz[warp] = nz_scan;
    }
    __syncthreads();
    if (warp == 0) {
      int32_t wc = (lane < 8) ? s_wc[lane] : 0;
      int32_t wnz = (lane < 8) ? s_wnz[lane] : 0;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        const int32_t owc = __shfl_up_sync(0xffffffffu, wc, d);
        const int32_t ownz = __shfl_up_sync(0xffffffffu, wnz, d);
        if (lane >= d && lane < 8) {
          wc += owc;
          wnz += ownz;
        }
      }
      if (lane < 8) {
        s_wc[lane] = wc;
        s_wnz[lane] = wnz;
      }
    }
    __syncthreads();
    const int32_t base_c = (warp > 0) ? s_wc[warp - 1] : 0;
    const int32_t base_nz = (warp > 0) ? s_wnz[warp - 1] : 0;
    const int32_t off_excl = base_c + c_scan - c;
    const int32_t grp_excl = base_nz + nz_scan - nz;
    if (tid < num_experts) {
      if (c > 0) {
        gids[grp_excl] = tid;
        goff[grp_excl] = off_excl;
        s_offsets[tid] = off_excl;
      } else {
        s_offsets[tid] = 0;
      }
    }
    const int32_t total_grp = s_wnz[7];
    const int32_t total_off = s_wc[7];
    for (int g = total_grp + tid; g <= max_groups; g += 256) goff[g] = total_off;
  } else if (tid == 0) {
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

// ============================================================================
// 3. Router GEMV (FP16 x [M, H] @ W [E, H]^T -> logits [M, E] FP16 or FP32)
//    & Shared Expert Gate+Up+SiLU (FP16 x [M, H] @ SW [2*I, H]^T -> [M, I] FP16)
// ============================================================================

template <bool OUT_FP32>
__global__ __launch_bounds__(128, 6) void router_gemv_fp16_m8_sm80_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    void* __restrict__ out, int32_t m, int32_t n_out, int32_t k) {
  __shared__ float s_w[4][8];
  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t m_rem = min(8, m - m0);
  if (e >= n_out || m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_vec = k >> 3;
  const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(e) * k);

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int kv = tid; kv < k_vec; kv += 128) {
    const uint4 wv = __ldcs(w4 + kv);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
      if (mi < m_rem) {
        const uint4 av = __ldg(
            reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + mi) * k) + kv);
        const half2* ah = reinterpret_cast<const half2*>(&av);
        half2 p = __hmul2(ah[0], wh[0]);
        p = __hfma2(ah[1], wh[1], p);
        p = __hfma2(ah[2], wh[2], p);
        p = __hfma2(ah[3], wh[3], p);
        const float2 pf = __half22float2(p);
        acc[mi] += pf.x + pf.y;
      }
    }
  }
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi < m_rem) {
      const float s = warp_reduce_sum(acc[mi]);
      if (lane == 0) s_w[warp][mi] = s;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < m_rem) {
    const float tot = s_w[0][lane] + s_w[1][lane] + s_w[2][lane] + s_w[3][lane];
    const size_t idx = static_cast<size_t>(m0 + lane) * n_out + e;
    if constexpr (OUT_FP32) {
      static_cast<float*>(out)[idx] = tot;
    } else {
      static_cast<half*>(out)[idx] = __float2half(tot);
    }
  }
}

// Fused single-launch Router GEMM + Shared Gate+Up+SiLU TC kernel for M=2..32.
// Runs ceil(E/8) router TC CTAs + ceil(SI/8) shared TC CTAs simultaneously across
// all 108 A100 SMs (96 CTAs vs 64!), with 1-ahead __ldcs software pipelining!
template <bool kM16>
__global__ __launch_bounds__(256, 4) void router_and_shared_up_tc_sm80_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, float* __restrict__ out_logits,
    half* __restrict__ out_shared, int32_t m, int32_t num_experts,
    int32_t inter, int32_t k, int32_t router_tiles) {
  constexpr int kWarps = 8;
  __shared__ float s_red[kWarps][32][kM16 ? 8 : 4];
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = kM16 ? (static_cast<int32_t>(blockIdx.y) * 16) : 0;
  const int32_t m_rem = min(kM16 ? 16 : 8, m - m0);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const bool r0_ok = (g < m_rem);
  const bool r1_ok = kM16 && (g + 8 < m_rem);
  const half* x0 = r0_ok ? (x + static_cast<size_t>(m0 + g) * k) : nullptr;
  const half* x1 = r1_ok ? (x + static_cast<size_t>(m0 + g + 8) * k) : nullptr;

  if (bx < router_tiles) {
    const int32_t e0 = bx * 8;
    const bool col_ok = (e0 + g < num_experts);
    const half* wr = col_ok ? (rw + static_cast<size_t>(e0 + g) * k) : nullptr;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    const int32_t ks0 = warp * 16;
    uint32_t b0_c = (col_ok && ks0 < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + ks0 + 2 * t)) : 0u;
    uint32_t b1_c = (col_ok && ks0 < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + ks0 + 2 * t + 8)) : 0u;
    for (int32_t ks = ks0; ks < k; ks += kWarps * 16) {
      const int32_t kn = ks + kWarps * 16;
      const uint32_t b0_n = (col_ok && kn < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + kn + 2 * t)) : 0u;
      const uint32_t b1_n = (col_ok && kn < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + kn + 2 * t + 8)) : 0u;
      const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t)) : 0u;
      const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t + 8)) : 0u;
      if constexpr (kM16) {
        const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ks + 2 * t)) : 0u;
        const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ks + 2 * t + 8)) : 0u;
        onecat::sm80::mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0_c, b1_c);
      } else {
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c0, c1, t2, t3, a0, 0u, a2, 0u, b0_c, b1_c);
      }
      b0_c = b0_n; b1_c = b1_n;
    }
    s_red[warp][lane][0] = c0; s_red[warp][lane][1] = c1;
    if constexpr (kM16) { s_red[warp][lane][2] = c2; s_red[warp][lane][3] = c3; }
    __syncthreads();
    if (warp == 0) {
      const int32_t col0 = e0 + 2 * t;
      if (r0_ok && col0 < num_experts) {
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { v0 += s_red[w][lane][0]; v1 += s_red[w][lane][1]; }
        out_logits[static_cast<size_t>(m0 + g) * num_experts + col0] = v0;
        if (col0 + 1 < num_experts) out_logits[static_cast<size_t>(m0 + g) * num_experts + col0 + 1] = v1;
      }
      if constexpr (kM16) {
        if (r1_ok && col0 < num_experts) {
          float v2 = 0.f, v3 = 0.f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) { v2 += s_red[w][lane][2]; v3 += s_red[w][lane][3]; }
          out_logits[static_cast<size_t>(m0 + g + 8) * num_experts + col0] = v2;
          if (col0 + 1 < num_experts) out_logits[static_cast<size_t>(m0 + g + 8) * num_experts + col0 + 1] = v3;
        }
      }
    }
    return;
  }

  const int32_t n0 = (bx - router_tiles) * 8;
  if (n0 >= inter) return;
  const bool col_ok = (n0 + g < inter);
  const half* wg = col_ok ? (sw + static_cast<size_t>(n0 + g) * k) : nullptr;
  const half* wu = col_ok ? (sw + static_cast<size_t>(n0 + g + inter) * k) : nullptr;
  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  const int32_t ks0 = warp * 16;
  uint32_t bg0_c = (col_ok && ks0 < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wg + ks0 + 2 * t)) : 0u;
  uint32_t bg1_c = (col_ok && ks0 < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wg + ks0 + 2 * t + 8)) : 0u;
  uint32_t bu0_c = (col_ok && ks0 < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wu + ks0 + 2 * t)) : 0u;
  uint32_t bu1_c = (col_ok && ks0 < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wu + ks0 + 2 * t + 8)) : 0u;
  for (int32_t ks = ks0; ks < k; ks += kWarps * 16) {
    const int32_t kn = ks + kWarps * 16;
    const uint32_t bg0_n = (col_ok && kn < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wg + kn + 2 * t)) : 0u;
    const uint32_t bg1_n = (col_ok && kn < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wg + kn + 2 * t + 8)) : 0u;
    const uint32_t bu0_n = (col_ok && kn < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wu + kn + 2 * t)) : 0u;
    const uint32_t bu1_n = (col_ok && kn < k) ? __ldcs(reinterpret_cast<const uint32_t*>(wu + kn + 2 * t + 8)) : 0u;
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t + 8)) : 0u;
    if constexpr (kM16) {
      const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ks + 2 * t)) : 0u;
      const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ks + 2 * t + 8)) : 0u;
      onecat::sm80::mma_m16n8k16_f16(g0, g1, g2, g3, a0, a1, a2, a3, bg0_c, bg1_c);
      onecat::sm80::mma_m16n8k16_f16(u0, u1, u2, u3, a0, a1, a2, a3, bu0_c, bu1_c);
    } else {
      float t2 = 0.f, t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(g0, g1, t2, t3, a0, 0u, a2, 0u, bg0_c, bg1_c);
      t2 = 0.f; t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(u0, u1, t2, t3, a0, 0u, a2, 0u, bu0_c, bu1_c);
    }
    bg0_c = bg0_n; bg1_c = bg1_n; bu0_c = bu0_n; bu1_c = bu1_n;
  }
  if constexpr (!kM16) {
    s_red[warp][lane][0] = g0; s_red[warp][lane][1] = g1;
    s_red[warp][lane][2] = u0; s_red[warp][lane][3] = u1;
  } else {
    s_red[warp][lane][0] = g0; s_red[warp][lane][1] = g1;
    s_red[warp][lane][2] = g2; s_red[warp][lane][3] = g3;
    s_red[warp][lane][4] = u0; s_red[warp][lane][5] = u1;
    s_red[warp][lane][6] = u2; s_red[warp][lane][7] = u3;
  }
  __syncthreads();
  if (warp == 0) {
    const int32_t col0 = n0 + 2 * t;
    if (r0_ok && col0 < inter) {
      float vg0 = 0.f, vg1 = 0.f, vu0 = 0.f, vu1 = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        vg0 += s_red[w][lane][0]; vg1 += s_red[w][lane][1];
        vu0 += s_red[w][lane][kM16 ? 4 : 2]; vu1 += s_red[w][lane][kM16 ? 5 : 3];
      }
      const half h0 = __float2half(silu_f32(vg0) * vu0);
      if (col0 + 1 < inter) {
        const half h1 = __float2half(silu_f32(vg1) * vu1);
        *reinterpret_cast<half2*>(out_shared + static_cast<size_t>(m0 + g) * inter + col0) =
            __halves2half2(h0, h1);
      } else {
        out_shared[static_cast<size_t>(m0 + g) * inter + col0] = h0;
      }
    }
    if constexpr (kM16) {
      if (r1_ok && col0 < inter) {
        float vg2 = 0.f, vg3 = 0.f, vu2 = 0.f, vu3 = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          vg2 += s_red[w][lane][2]; vg3 += s_red[w][lane][3];
          vu2 += s_red[w][lane][6]; vu3 += s_red[w][lane][7];
        }
        const half h2 = __float2half(silu_f32(vg2) * vu2);
        if (col0 + 1 < inter) {
          const half h3 = __float2half(silu_f32(vg3) * vu3);
          *reinterpret_cast<half2*>(out_shared + static_cast<size_t>(m0 + g + 8) * inter + col0) =
              __halves2half2(h2, h3);
        } else {
          out_shared[static_cast<size_t>(m0 + g + 8) * inter + col0] = h2;
        }
      }
    }
  }
}

// Fused 1-CTA Softmax Top-K (8 warps strided over up to 32 tokens) + CSR Plan
// Eliminates global d_ids round-trip + second kernel launch for M<=32, E<=256!
__global__ __launch_bounds__(256, 2) void moe_router_topk_and_csr_plan_m8_sm80_kernel(
    const float* __restrict__ logits, float* __restrict__ out_weights,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int32_t num_tokens, int32_t num_experts,
    int32_t top_k) {
  __shared__ int32_t s_ids[512];       // up to 32 * 16 slots
  __shared__ int32_t s_counts[256];
  __shared__ int32_t s_offsets[256];
  __shared__ int32_t s_wc[8];
  __shared__ int32_t s_wnz[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t S = num_tokens * top_k;
  const int32_t max_groups = min(num_experts, S);

  s_counts[tid] = 0;
  for (int g = tid; g < max_groups; g += 256) { gids[g] = 0; goff[g] = S; }
  if (tid == 0) goff[max_groups] = S;
  __syncthreads();

  for (int32_t tok = warp; tok < num_tokens; tok += 8) {
    const size_t row_off = static_cast<size_t>(tok) * num_experts;
    float v[8];
    float lmax = -1e30f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = i * 32 + lane;
      if (e < num_experts) {
        const float x = __ldg(logits + row_off + e);
        v[i] = x;
        lmax = fmaxf(lmax, x);
      } else {
        v[i] = -1e30f;
      }
    }
    const float gmax = warp_reduce_max(lmax);
    float lsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = i * 32 + lane;
      if (e < num_experts) {
        const float ex = __expf(v[i] - gmax);
        v[i] = ex;
        lsum += ex;
      } else {
        v[i] = -1.0f;
      }
    }
    const float inv_sum = 1.0f / fmaxf(warp_reduce_sum(lsum), 1e-20f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (v[i] >= 0.0f) v[i] *= inv_sum;
    }

    float my_w = 0.0f;
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float bv = -1.0f;
      int32_t bi = num_experts;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        if (v[i] > bv || (v[i] == bv && e < bi)) { bv = v[i]; bi = e; }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (bi >= num_experts) { bi = 0; bv = 0.0f; }
      if (lane == 0) {
        s_ids[tok * top_k + k] = bi;
        atomicAdd(&s_counts[bi], 1);
      }
      if (lane == k) my_w = bv;
      w_sum += bv;
      if ((bi & 31) == lane) {
        const int slot_i = bi >> 5;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i == slot_i) v[i] = -1.0f;
        }
      }
    }
    if (lane < top_k) {
      out_weights[static_cast<size_t>(tok) * top_k + lane] =
          my_w / fmaxf(w_sum, 1e-20f);
    }
  }
  __syncthreads();

  const int32_t c = (tid < num_experts) ? s_counts[tid] : 0;
  const int32_t nz = (c > 0) ? 1 : 0;
  int32_t c_scan = c, nz_scan = nz;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int32_t oc = __shfl_up_sync(0xffffffffu, c_scan, d);
    const int32_t on = __shfl_up_sync(0xffffffffu, nz_scan, d);
    if (lane >= d) { c_scan += oc; nz_scan += on; }
  }
  if (lane == 31) { s_wc[warp] = c_scan; s_wnz[warp] = nz_scan; }
  __syncthreads();
  if (warp == 0) {
    int32_t wc = (lane < 8) ? s_wc[lane] : 0;
    int32_t wnz = (lane < 8) ? s_wnz[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int32_t owc = __shfl_up_sync(0xffffffffu, wc, d);
      const int32_t ownz = __shfl_up_sync(0xffffffffu, wnz, d);
      if (lane >= d && lane < 8) { wc += owc; wnz += ownz; }
    }
    if (lane < 8) { s_wc[lane] = wc; s_wnz[lane] = wnz; }
  }
  __syncthreads();
  const int32_t base_c = (warp > 0) ? s_wc[warp - 1] : 0;
  const int32_t base_nz = (warp > 0) ? s_wnz[warp - 1] : 0;
  const int32_t off_excl = base_c + c_scan - c;
  const int32_t grp_excl = base_nz + nz_scan - nz;
  if (tid < num_experts) {
    if (c > 0) {
      gids[grp_excl] = tid;
      goff[grp_excl] = off_excl;
      s_offsets[tid] = off_excl;
    } else {
      s_offsets[tid] = 0;
    }
  }
  const int32_t total_grp = s_wnz[7];
  const int32_t total_off = s_wc[7];
  for (int g = total_grp + tid; g <= max_groups; g += 256) goff[g] = total_off;
  __syncthreads();

  for (int s = tid; s < S; s += 256) {
    const int32_t e = s_ids[s];
    const int32_t pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = s;
  }
}

template <bool kM16>
__global__ __launch_bounds__(256, 4) void shared_gate_up_silu_tc_sm80_kernel(
    const half* __restrict__ x, const half* __restrict__ sw,
    half* __restrict__ out, int32_t m, int32_t inter, int32_t k) {
  constexpr int kWarps = 8;
  __shared__ float s_red[kWarps][32][kM16 ? 8 : 4];
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * (kM16 ? 16 : 8);
  const int32_t m_rem = min(kM16 ? 16 : 8, m - m0);
  if (n0 >= inter || m_rem <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const bool col_ok = (n0 + g < inter);
  const bool r0_ok = (g < m_rem);
  const bool r1_ok = kM16 && (g + 8 < m_rem);
  const half* x0 = r0_ok ? (x + static_cast<size_t>(m0 + g) * k) : nullptr;
  const half* x1 = r1_ok ? (x + static_cast<size_t>(m0 + g + 8) * k) : nullptr;
  const half* wg = col_ok ? (sw + static_cast<size_t>(n0 + g) * k) : nullptr;
  const half* wu = col_ok ? (sw + static_cast<size_t>(n0 + g + inter) * k) : nullptr;

  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  for (int32_t ks = warp * 16; ks < k; ks += kWarps * 16) {
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t + 8)) : 0u;
    const uint32_t bg0 = col_ok ? __ldcs(reinterpret_cast<const uint32_t*>(wg + ks + 2 * t)) : 0u;
    const uint32_t bg1 = col_ok ? __ldcs(reinterpret_cast<const uint32_t*>(wg + ks + 2 * t + 8)) : 0u;
    const uint32_t bu0 = col_ok ? __ldcs(reinterpret_cast<const uint32_t*>(wu + ks + 2 * t)) : 0u;
    const uint32_t bu1 = col_ok ? __ldcs(reinterpret_cast<const uint32_t*>(wu + ks + 2 * t + 8)) : 0u;
    if constexpr (kM16) {
      const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ks + 2 * t)) : 0u;
      const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ks + 2 * t + 8)) : 0u;
      onecat::sm80::mma_m16n8k16_f16(g0, g1, g2, g3, a0, a1, a2, a3, bg0, bg1);
      onecat::sm80::mma_m16n8k16_f16(u0, u1, u2, u3, a0, a1, a2, a3, bu0, bu1);
    } else {
      float t2 = 0.f, t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(g0, g1, t2, t3, a0, 0u, a2, 0u, bg0, bg1);
      t2 = 0.f; t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(u0, u1, t2, t3, a0, 0u, a2, 0u, bu0, bu1);
    }
  }

  if constexpr (!kM16) {
    s_red[warp][lane][0] = g0; s_red[warp][lane][1] = g1;
    s_red[warp][lane][2] = u0; s_red[warp][lane][3] = u1;
  } else {
    s_red[warp][lane][0] = g0; s_red[warp][lane][1] = g1;
    s_red[warp][lane][2] = g2; s_red[warp][lane][3] = g3;
    s_red[warp][lane][4] = u0; s_red[warp][lane][5] = u1;
    s_red[warp][lane][6] = u2; s_red[warp][lane][7] = u3;
  }
  __syncthreads();

  if (warp == 0) {
    const int32_t col0 = n0 + 2 * t;
    if (r0_ok && col0 < inter) {
      float vg0 = 0.f, vg1 = 0.f, vu0 = 0.f, vu1 = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        vg0 += s_red[w][lane][0];
        vg1 += s_red[w][lane][1];
        vu0 += s_red[w][lane][kM16 ? 4 : 2];
        vu1 += s_red[w][lane][kM16 ? 5 : 3];
      }
      const half h0 = __float2half(silu_f32(vg0) * vu0);
      if (col0 + 1 < inter) {
        const half h1 = __float2half(silu_f32(vg1) * vu1);
        *reinterpret_cast<half2*>(out + static_cast<size_t>(m0 + g) * inter + col0) =
            __halves2half2(h0, h1);
      } else {
        out[static_cast<size_t>(m0 + g) * inter + col0] = h0;
      }
    }
    if constexpr (kM16) {
      if (r1_ok && col0 < inter) {
        float vg2 = 0.f, vg3 = 0.f, vu2 = 0.f, vu3 = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          vg2 += s_red[w][lane][2];
          vg3 += s_red[w][lane][3];
          vu2 += s_red[w][lane][6];
          vu3 += s_red[w][lane][7];
        }
        const half h2 = __float2half(silu_f32(vg2) * vu2);
        if (col0 + 1 < inter) {
          const half h3 = __float2half(silu_f32(vg3) * vu3);
          *reinterpret_cast<half2*>(out + static_cast<size_t>(m0 + g + 8) * inter + col0) =
              __halves2half2(h2, h3);
        } else {
          out[static_cast<size_t>(m0 + g + 8) * inter + col0] = h2;
        }
      }
    }
  }
}

__global__ __launch_bounds__(128, 6) void shared_gate_up_silu_fp16_m8_sm80_kernel(
    const half* __restrict__ x, const half* __restrict__ sw,
    half* __restrict__ out, int32_t m, int32_t inter, int32_t k) {
  __shared__ float s_g[4][8];
  __shared__ float s_u[4][8];
  const int32_t col = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t m_rem = min(8, m - m0);
  if (col >= inter || m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_vec = k >> 3;
  const uint4* wg4 = reinterpret_cast<const uint4*>(sw + static_cast<size_t>(col) * k);
  const uint4* wu4 =
      reinterpret_cast<const uint4*>(sw + static_cast<size_t>(col + inter) * k);

  float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int kv = tid; kv < k_vec; kv += 128) {
    const uint4 wgv = __ldcs(wg4 + kv);
    const uint4 wuv = __ldcs(wu4 + kv);
    const half2* wgh = reinterpret_cast<const half2*>(&wgv);
    const half2* wuh = reinterpret_cast<const half2*>(&wuv);
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
      if (mi < m_rem) {
        const uint4 av = __ldg(
            reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + mi) * k) + kv);
        const half2* ah = reinterpret_cast<const half2*>(&av);
        half2 pg = __hmul2(ah[0], wgh[0]);
        pg = __hfma2(ah[1], wgh[1], pg);
        pg = __hfma2(ah[2], wgh[2], pg);
        pg = __hfma2(ah[3], wgh[3], pg);
        half2 pu = __hmul2(ah[0], wuh[0]);
        pu = __hfma2(ah[1], wuh[1], pu);
        pu = __hfma2(ah[2], wuh[2], pu);
        pu = __hfma2(ah[3], wuh[3], pu);
        const float2 pfg = __half22float2(pg);
        const float2 pfu = __half22float2(pu);
        ag[mi] += pfg.x + pfg.y;
        au[mi] += pfu.x + pfu.y;
      }
    }
  }
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi < m_rem) {
      const float sg = warp_reduce_sum(ag[mi]);
      const float su = warp_reduce_sum(au[mi]);
      if (lane == 0) {
        s_g[warp][mi] = sg;
        s_u[warp][mi] = su;
      }
    }
  }
  __syncthreads();
  if (warp == 0 && lane < m_rem) {
    const float g = s_g[0][lane] + s_g[1][lane] + s_g[2][lane] + s_g[3][lane];
    const float u = s_u[0][lane] + s_u[1][lane] + s_u[2][lane] + s_u[3][lane];
    out[static_cast<size_t>(m0 + lane) * inter + col] = __float2half(silu_f32(g) * u);
  }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(128, 4) void router_gemv_fp16_sm80_kernel(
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
  for (int j = lane; j < k; j += 32) {
    acc = fmaf(__half2float(__ldg(xp + j)), __half2float(__ldg(wp + j)), acc);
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

__global__ __launch_bounds__(128, 4) void shared_gate_up_silu_fp16_sm80_kernel(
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
  for (int j = lane; j < k; j += 32) {
    const float xv = __half2float(__ldg(xp + j));
    g = fmaf(xv, __half2float(__ldg(wg + j)), g);
    u = fmaf(xv, __half2float(__ldg(wu + j)), u);
  }
  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);
  if (lane == 0) {
    out[static_cast<size_t>(tok) * inter + col] = __float2half(silu_f32(g) * u);
  }
}

__global__ __launch_bounds__(256, 4) void router_pack_copy_u4_kernel(
    const uint4* __restrict__ src_rw, uint4* __restrict__ dst_rw,
    const uint4* __restrict__ src_sw, uint4* __restrict__ dst_sw) {
  constexpr int kTotalU4 = 256 * (2048 / 8);
  const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int i = tid; i < kTotalU4; i += stride) {
    dst_rw[i] = __ldg(src_rw + i);
    dst_sw[i] = __ldg(src_sw + i);
  }
}

// Per-device reusable scratch for router plan when router_out is NULL
struct RouterPlanScratch {
  float* logits = nullptr;
  int32_t* ids = nullptr;
  size_t logits_cap = 0;
  size_t ids_cap = 0;
};
RouterPlanScratch g_rp_scratch[8];

OnecatStatus ensure_rp_scratch(int dev, size_t need_logits, size_t need_ids,
                               float** out_l, int32_t** out_i) {
  if (dev < 0 || dev >= 8) dev = 0;
  auto& s = g_rp_scratch[dev];
  if (s.logits_cap < need_logits) {
    if (s.logits) cudaFree(s.logits);
    size_t cap = std::max<size_t>(need_logits, 65536u);
    cudaError_t e = cudaMalloc(&s.logits, cap * sizeof(float));
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "rp_scratch");
    s.logits_cap = cap;
  }
  if (s.ids_cap < need_ids) {
    if (s.ids) cudaFree(s.ids);
    size_t cap = std::max<size_t>(need_ids, 16384u);
    cudaError_t e = cudaMalloc(&s.ids, cap * sizeof(int32_t));
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "rp_scratch");
    s.ids_cap = cap;
  }
  *out_l = s.logits;
  *out_i = s.ids;
  return ONECAT_OK;
}

__global__ void clamp_swiglu_inplace_kernel(half* __restrict__ data,
                                            int32_t count, float limit) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float v = __half2float(data[i]);
  if (v > limit) v = limit;
  if (v < -limit) v = -limit;
  data[i] = __float2half(v);
}

}  // namespace

// ============================================================================
// Public C ABI Exports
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
  if (desc->scoring_func == 0 && desc->e_score_bias == nullptr &&
      desc->num_experts <= 256 && desc->top_k <= 16) {
    if (desc->scoring_func == 1 && desc->num_experts <= 128 && desc->top_k <= 32) {
    if (desc->logits_fp32) {
      moe_router_topk_sigmoid_warp128_sm80_kernel<true><<<
          static_cast<unsigned>(desc->num_tokens), 32, 0, cu_stream>>>(
          desc->logits, static_cast<const float*>(desc->e_score_bias),
          desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
          desc->num_experts, desc->top_k, desc->norm_topk_prob,
          desc->routed_scaling_factor);
    } else {
      moe_router_topk_sigmoid_warp128_sm80_kernel<false><<<
          static_cast<unsigned>(desc->num_tokens), 32, 0, cu_stream>>>(
          desc->logits, static_cast<const float*>(desc->e_score_bias),
          desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
          desc->num_experts, desc->top_k, desc->norm_topk_prob,
          desc->routed_scaling_factor);
    }
    return check_kernel_launch("moe_router_topk_sigmoid_warp128_sm80");
  }
  if (desc->logits_fp32) {
      moe_router_topk_warp256_sm80_kernel<true><<<
          static_cast<unsigned>(desc->num_tokens), 32, 0, cu_stream>>>(
          desc->logits, desc->out_expert_ids, desc->out_expert_weights,
          desc->num_tokens, desc->num_experts, desc->top_k,
          desc->norm_topk_prob, desc->routed_scaling_factor);
    } else {
      moe_router_topk_warp256_sm80_kernel<false><<<
          static_cast<unsigned>(desc->num_tokens), 32, 0, cu_stream>>>(
          desc->logits, desc->out_expert_ids, desc->out_expert_weights,
          desc->num_tokens, desc->num_experts, desc->top_k,
          desc->norm_topk_prob, desc->routed_scaling_factor);
    }
    return check_kernel_launch("moe_router_topk_warp256_sm80");
  }
  if (desc->scoring_func == 1 && desc->num_experts <= 128 && desc->top_k <= 32) {
    if (desc->logits_fp32) {
      moe_router_topk_sigmoid_warp128_sm80_kernel<true><<<
          static_cast<unsigned>(desc->num_tokens), 32, 0, cu_stream>>>(
          desc->logits, static_cast<const float*>(desc->e_score_bias),
          desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
          desc->num_experts, desc->top_k, desc->norm_topk_prob,
          desc->routed_scaling_factor);
    } else {
      moe_router_topk_sigmoid_warp128_sm80_kernel<false><<<
          static_cast<unsigned>(desc->num_tokens), 32, 0, cu_stream>>>(
          desc->logits, static_cast<const float*>(desc->e_score_bias),
          desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
          desc->num_experts, desc->top_k, desc->norm_topk_prob,
          desc->routed_scaling_factor);
    }
    return check_kernel_launch("moe_router_topk_sigmoid_warp128_sm80");
  }
  if (desc->logits_fp32) {
    moe_router_topk_sm80_kernel<true><<<
        static_cast<unsigned>(desc->num_tokens), 128, 0, cu_stream>>>(
        desc->logits, static_cast<const float*>(desc->e_score_bias),
        desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
        desc->num_experts, desc->top_k, desc->scoring_func,
        desc->norm_topk_prob, desc->routed_scaling_factor);
  } else {
    moe_router_topk_sm80_kernel<false><<<
        static_cast<unsigned>(desc->num_tokens), 128, 0, cu_stream>>>(
        desc->logits, static_cast<const float*>(desc->e_score_bias),
        desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
        desc->num_experts, desc->top_k, desc->scoring_func,
        desc->norm_topk_prob, desc->routed_scaling_factor);
  }
  return check_kernel_launch("moe_router_topk_sm80");
}

extern "C" OnecatStatus onecat_router_pack_fp16_weights(
    const void* src_rw, void* dst_rw, const void* src_sw, void* dst_sw,
    OnecatStream stream) {
  if (!src_rw || !dst_rw || !src_sw || !dst_sw) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "router_pack_fp16_weights");
  }
  router_pack_copy_u4_kernel<<<256, 256, 0,
                               onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint4*>(src_rw), static_cast<uint4*>(dst_rw),
      static_cast<const uint4*>(src_sw), static_cast<uint4*>(dst_sw));
  return check_kernel_launch("router_pack_copy_u4");
}

// This backend works in its own logits buffers and takes no caller scratch.
extern "C" size_t onecat_moe_router_scratch_bytes(int32_t, int32_t, int32_t, int32_t) { return 0; }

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

  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_router_plan_shared_up");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  float* d_logits = nullptr;
  int32_t* d_ids = nullptr;
  OnecatStatus st = ensure_rp_scratch(dev, static_cast<size_t>(m) * E,
                                      static_cast<size_t>(m) * K, &d_logits,
                                      &d_ids);
  if (st != ONECAT_OK) return st;

  // Fast fused 2-launch path for decode/verify M=2..32 (E<=256, K<=16, H%16==0):
  // Launch 1: 96-CTA fused Router + Shared Gate+Up+SiLU TC (full A100 saturation)
  // Launch 2: 1-CTA fused Softmax Top-K + CSR Plan (zero global d_ids round-trip!)
  if (m >= 2 && m <= 32 && (H % 16) == 0 && (SI % 8) == 0) {
    const int32_t r_tiles = ceil_div(E, 8);
    const int32_t s_tiles = SI >> 3;
    if (m <= 8) {
      router_and_shared_up_tc_sm80_kernel<false><<<
          static_cast<unsigned>(r_tiles + s_tiles), 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->rw_packed),
          static_cast<const half*>(desc->sw_packed), d_logits,
          static_cast<half*>(desc->shared_out), m, E, SI, H, r_tiles);
    } else {
      const dim3 fgrid(static_cast<unsigned>(r_tiles + s_tiles),
                       static_cast<unsigned>(ceil_div(m, 16)));
      router_and_shared_up_tc_sm80_kernel<true><<<fgrid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->rw_packed),
          static_cast<const half*>(desc->sw_packed), d_logits,
          static_cast<half*>(desc->shared_out), m, E, SI, H, r_tiles);
    }
    st = check_kernel_launch("router_and_shared_up_tc_sm80");
    if (st != ONECAT_OK) return st;

    if (m <= 8 && E <= 256 && K <= 16) {
      moe_router_topk_and_csr_plan_m8_sm80_kernel<<<1, 256, 0, cu_stream>>>(
          d_logits, desc->weights, desc->perm, desc->gids, desc->goff, m, E, K);
      return check_kernel_launch("moe_router_topk_and_csr_plan_m8_sm80");
    }
    if (E <= 256 && K <= 16) {
      moe_router_topk_warp256_sm80_kernel<true><<<static_cast<unsigned>(m), 32, 0,
                                                  cu_stream>>>(
          d_logits, d_ids, desc->weights, m, E, K, true, 1.0f);
    } else {
      moe_router_topk_sm80_kernel<true><<<static_cast<unsigned>(m), 128, 0,
                                          cu_stream>>>(
          d_logits, nullptr, d_ids, desc->weights, m, E, K, 0, true, 1.0f);
    }
    st = check_kernel_launch("moe_router_topk_sm80");
    if (st != ONECAT_OK) return st;
    moe_build_csr_plan_sm80_kernel<<<1, 256, 0, cu_stream>>>(
        d_ids, desc->perm, desc->gids, desc->goff, m, E, K);
    return check_kernel_launch("moe_build_csr_plan_sm80");
  }

  // 1. Router logits = X @ RW^T (vectorized uint4 with 8-row weight reuse for all M!)
  if ((H % 8) == 0) {
    const dim3 rgrid(static_cast<unsigned>(E),
                     static_cast<unsigned>(ceil_div(m, 8)));
    router_gemv_fp16_m8_sm80_kernel<true><<<rgrid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->rw_packed), d_logits, m, E, H);
  } else {
    const dim3 rgrid(static_cast<unsigned>(ceil_div(E, 4)),
                     static_cast<unsigned>(m));
    router_gemv_fp16_sm80_kernel<true><<<rgrid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->rw_packed), d_logits, m, E, H);
  }
  st = check_kernel_launch("router_gemv_fp16_sm80");
  if (st != ONECAT_OK) return st;

  // 2. Shared expert gate+up+SiLU = silu(X @ SW_gate^T) * (X @ SW_up^T)
  if (m >= 2 && (H % 16) == 0 && (SI % 8) == 0) {
    if (m <= 8) {
      const dim3 sgrid(static_cast<unsigned>(SI >> 3), 1u);
      shared_gate_up_silu_tc_sm80_kernel<false><<<sgrid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->sw_packed),
          static_cast<half*>(desc->shared_out), m, SI, H);
    } else {
      const dim3 sgrid(static_cast<unsigned>(SI >> 3),
                       static_cast<unsigned>(ceil_div(m, 16)));
      shared_gate_up_silu_tc_sm80_kernel<true><<<sgrid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->sw_packed),
          static_cast<half*>(desc->shared_out), m, SI, H);
    }
  } else if ((H % 8) == 0) {
    const dim3 sgrid(static_cast<unsigned>(SI),
                     static_cast<unsigned>(ceil_div(m, 8)));
    shared_gate_up_silu_fp16_m8_sm80_kernel<<<sgrid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->sw_packed),
        static_cast<half*>(desc->shared_out), m, SI, H);
  } else {
    const dim3 sgrid(static_cast<unsigned>(ceil_div(SI, 4)),
                     static_cast<unsigned>(m));
    shared_gate_up_silu_fp16_sm80_kernel<<<sgrid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->sw_packed),
        static_cast<half*>(desc->shared_out), m, SI, H);
  }
  st = check_kernel_launch("shared_gate_up_silu_fp16_sm80");
  if (st != ONECAT_OK) return st;

  // 3. Softmax top-k + normalize
  if (E <= 256 && K <= 16) {
    moe_router_topk_warp256_sm80_kernel<true><<<static_cast<unsigned>(m), 32, 0,
                                                cu_stream>>>(
        d_logits, d_ids, desc->weights, m, E, K, true, 1.0f);
  } else {
    moe_router_topk_sm80_kernel<true><<<static_cast<unsigned>(m), 128, 0,
                                        cu_stream>>>(
        d_logits, nullptr, d_ids, desc->weights, m, E, K, 0, true, 1.0f);
  }
  st = check_kernel_launch("moe_router_topk_sm80");
  if (st != ONECAT_OK) return st;

  // 4. Build CSR plan (perm, gids, goff)
  moe_build_csr_plan_sm80_kernel<<<1, 256, 0, cu_stream>>>(
      d_ids, desc->perm, desc->gids, desc->goff, m, E, K);
  return check_kernel_launch("moe_build_csr_plan_sm80");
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
  router_gemv_fp16_sm80_kernel<true><<<rgrid, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->x_fp16),
      static_cast<const half*>(desc->w_fp16), desc->ws_scores_fp32,
      desc->num_tokens, desc->num_experts, desc->hidden_size);
  OnecatStatus st = check_kernel_launch("router_gemv_fp16_sm80");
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
  moe_build_csr_plan_sm80_kernel<<<1, 256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      desc->out_ids, out_perm, out_gids, out_goff, desc->num_tokens,
      desc->num_experts, desc->top_k);
  return check_kernel_launch("moe_build_csr_plan_sm80");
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
    const int32_t cnt = router_desc->num_tokens * shared_inter;
    clamp_swiglu_inplace_kernel<<<
        static_cast<unsigned>(ceil_div(cnt, 256)), 256, 0,
        onecat::detail::unwrap_stream(stream)>>>(
        static_cast<half*>(shared_mid_fp16), cnt, swiglu_limit);
    return check_kernel_launch("clamp_swiglu_inplace");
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
  (void)sess; (void)comm; (void)router_desc; (void)shared_gu_codes;
  (void)shared_gu_scales; (void)shared_mid_fp16; (void)ws_sh_part_fp32;
  (void)ws_sh_bytes; (void)shared_inter; (void)block_n; (void)block_k;
  (void)swiglu_limit; (void)out_perm; (void)out_gids; (void)out_goff;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

namespace onecat::sm80::moe_detail {

OnecatStatus launch_build_csr_plan_sm80(const int32_t* expert_ids,
                                        int32_t* perm, int32_t* gids,
                                        int32_t* goff, int32_t num_tokens,
                                        int32_t num_experts, int32_t top_k,
                                        cudaStream_t cu_stream) {
  moe_build_csr_plan_sm80_kernel<<<1, 256, 0, cu_stream>>>(
      expert_ids, perm, gids, goff, num_tokens, num_experts, top_k);
  return check_kernel_launch("moe_build_csr_plan_sm80");
}

}  // namespace onecat::sm80::moe_detail

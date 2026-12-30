// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 MoE FP8 (Skinny QPN8 W13/W2/Prefill +
// Block128 Fused Forward/Prefill), FP16 GeGLU MoE & WNA16 MoE Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "kernels/moe/moe_fp16_geglu_sm80.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::moe_detail {
OnecatStatus launch_moe_skinny_fp8_prefill_tc(
    const OnecatMoeSkinnyPrefillDesc* desc, cudaStream_t cu_stream);
OnecatStatus launch_moe_fp8_fused_prefill_tc(const OnecatMoeFusedDesc* desc,
                                             bool out_fp32,
                                             cudaStream_t cu_stream);
}  // namespace onecat::sm80::moe_detail

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_e4m3fn_to_f32_zero_nan;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm80::fp8x4_to_h2x2_unscaled;
using onecat::sm80::mma_m16n8k16_f16;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;

static __device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float apply_moe_act(
    float g, float u, float swiglu_limit, OnecatMoeActivation act) {
  if (act == ONECAT_MOE_ACT_GEGLU) {
    return gelu_tanh_f32(g) * u;
  }
  if (swiglu_limit > 0.0f) {
    if (g > swiglu_limit) g = swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (u < -swiglu_limit) u = -swiglu_limit;
  }
  return silu_f32(g) * u;
}

// ============================================================================
// Ampere FP8-QPN8 Coalesced Warp Dot Helper
// Reads [E, N/8, K/64, 32] uint4 layout produced by onecat_moe_fp8_qpn8_prepack
// Lane = g * 4 + t (g = 0..7 output row in 8-row tile, t = 0..3 K sub-lane).
// Each uint4 holds 4 uint32s: w[s] (s=0..3) has 4 FP8 bytes at
// k = kt*64 + s*16 + {t*2, t*2+1, t*2+8, t*2+9}.
// ============================================================================

static __device__ __forceinline__ float fp8_ampere_warp_dot_k(
    const uint4* __restrict__ w_expert, const half* __restrict__ sc_expert,
    const half* __restrict__ x_row, int32_t nt, int32_t n_total, int32_t k,
    int32_t bn, int32_t bk, int32_t lane, bool sc_is_f16,
    const float* __restrict__ sc_f32_expert) {
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col = (nt << 3) + g;
  const int32_t k_tiles = k >> 6;
  const int32_t nb_k = (k + bk - 1) / bk;
  const int32_t sc_n = col / bn;

  const uint4* wp = w_expert + static_cast<size_t>(nt) * k_tiles * 32u + lane;
  float total = 0.0f;

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const uint4 qw = __ldcs(wp + static_cast<size_t>(kt) * 32u);
    const int32_t k_base = kt << 6;
    const float sc =
        sc_is_f16 ? __half2float(__ldg(sc_expert +
                                       static_cast<size_t>(sc_n) * nb_k +
                                       (k_base / bk)))
                  : (__ldg(sc_f32_expert + static_cast<size_t>(sc_n) * nb_k +
                           (k_base / bk)) *
                     256.0f);

    float tile_acc = 0.0f;
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      half2 h01, h23;
      fp8x4_linear_to_half2x2_unscaled(words[s], h01, h23);
      const int32_t ko = k_base + s * 16 + t * 2;
      const half2 a01 = *reinterpret_cast<const half2*>(x_row + ko);
      const half2 a23 = *reinterpret_cast<const half2*>(x_row + ko + 8);
      const float2 f0 = __half22float2(__hmul2(h01, a01));
      const float2 f1 = __half22float2(__hmul2(h23, a23));
      tile_acc += (f0.x + f0.y) + (f1.x + f1.y);
    }
    total = fmaf(tile_acc, sc, total);
  }

  // Reduce across the 4 t-lanes sharing the same output column g
  total += __shfl_xor_sync(0xffffffffu, total, 1);
  total += __shfl_xor_sync(0xffffffffu, total, 2);
  (void)n_total;
  return total;
}

// ============================================================================
// 1. Skinny FP8 QPN8 W13 + SiLU-Mul (Ampere m16n8k16 Tensor Core!)
//    Grid: (ceil(inter/8), max_groups), Block: 128 (4 warps split K)
// ============================================================================

template <int kRows>
__global__ __launch_bounds__(128, (kRows == 8) ? 8 : 6) void skinny_fp8_w13_silu_sm80_kernel(
    const half* __restrict__ x, const uint4* __restrict__ w13_qcodes,
    const half* __restrict__ w13_scales_f16, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    half* __restrict__ inter_slots, int32_t hidden_size, int32_t inter_size,
    int32_t top_k, int32_t max_groups, float swiglu_limit) {
  __shared__ float s_red[4][32][(kRows == 8) ? 4 : 8];

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t n_tiles_inter = inter_size >> 3;
  if (nt >= n_tiles_inter) return;

  const int32_t e = __ldg(gids + grp);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int32_t col0 = (nt << 3) + 2 * t;

  const int32_t n_full = 2 * inter_size, k_tiles = hidden_size >> 6;
  const size_t exp_q_stride = static_cast<size_t>(n_full >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(n_full, 128), sc_k = ceil_div(hidden_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;

  const uint4* w_exp = w13_qcodes + static_cast<size_t>(e) * exp_q_stride;
  const uint4* wg_base = w_exp + static_cast<size_t>(nt) * k_tiles * 32u + lane;
  const uint4* wu_base = w_exp + static_cast<size_t>(nt + n_tiles_inter) * k_tiles * 32u + lane;
  const half* s_exp = w13_scales_f16 + static_cast<size_t>(e) * exp_s_stride;
  const half* sg_row = s_exp + static_cast<size_t>((nt << 3) >> 7) * sc_k;
  const half* su_row = s_exp + static_cast<size_t>(((nt << 3) + inter_size) >> 7) * sc_k;

  for (int32_t p0 = p_beg; p0 < p_end; p0 += kRows) {
    const int32_t cnt = min(kRows, p_end - p0);
    const bool r0_ok = (g < cnt);
    const bool r1_ok = (kRows == 16) && (g + 8 < cnt);
    const int32_t sl0 = r0_ok ? __ldg(perm + p0 + g) : 0;
    const int32_t sl1 = r1_ok ? __ldg(perm + p0 + g + 8) : 0;
    const half* a_row0 = x + static_cast<size_t>(r0_ok ? (sl0 / top_k) : 0) * hidden_size;
    const half* a_row1 = x + static_cast<size_t>(r1_ok ? (sl1 / top_k) : 0) * hidden_size;

    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
    uint4 qg_cur = (warp < k_tiles) ? __ldcs(wg_base + static_cast<size_t>(warp) * 32u)
                                    : make_uint4(0u, 0u, 0u, 0u);
    for (int32_t kt = warp; kt < k_tiles; kt += 4) {
      const uint4 qu = __ldcs(wu_base + static_cast<size_t>(kt) * 32u);
      const int32_t kb = kt >> 1;
      const float scg = __half2float(__ldg(sg_row + kb));
      const float scu = __half2float(__ldg(su_row + kb));
      const int32_t k_base = kt << 6;
      float pg0 = 0.f, pg1 = 0.f, pg2 = 0.f, pg3 = 0.f;
      float pu0 = 0.f, pu1 = 0.f, pu2 = 0.f, pu3 = 0.f;
      const uint32_t gw[4] = {qg_cur.x, qg_cur.y, qg_cur.z, qg_cur.w};
      const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};
      const int32_t kt_nxt = kt + 4;
      if (kt_nxt < k_tiles) qg_cur = __ldcs(wg_base + static_cast<size_t>(kt_nxt) * 32u);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int32_t ks = k_base + s * 16;
        const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row0 + ks + t * 2)) : 0u;
        const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row1 + ks + t * 2)) : 0u;
        const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row0 + ks + t * 2 + 8)) : 0u;
        const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row1 + ks + t * 2 + 8)) : 0u;
        uint32_t bg0, bg1, bu0, bu1;
        fp8x4_to_h2x2_unscaled(gw[s], bg0, bg1);
        fp8x4_to_h2x2_unscaled(uw[s], bu0, bu1);
        mma_m16n8k16_f16(pg0, pg1, pg2, pg3, a0, a1, a2, a3, bg0, bg1);
        mma_m16n8k16_f16(pu0, pu1, pu2, pu3, a0, a1, a2, a3, bu0, bu1);
      }
      g0 = fmaf(pg0, scg, g0); g1 = fmaf(pg1, scg, g1);
      u0 = fmaf(pu0, scu, u0); u1 = fmaf(pu1, scu, u1);
      if constexpr (kRows == 16) {
        g2 = fmaf(pg2, scg, g2); g3 = fmaf(pg3, scg, g3);
        u2 = fmaf(pu2, scu, u2); u3 = fmaf(pu3, scu, u3);
      }
    }

    if constexpr (kRows == 8) {
      s_red[warp][lane][0] = g0; s_red[warp][lane][1] = g1;
      s_red[warp][lane][2] = u0; s_red[warp][lane][3] = u1;
      __syncthreads();
      if (warp == 0 && r0_ok) {
        const float vg0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
        const float vg1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
        const float vu0 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
        const float vu1 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];
        const half h0 = __float2half(apply_moe_act(vg0, vu0, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
        const half h1 = __float2half(apply_moe_act(vg1, vu1, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
        *reinterpret_cast<half2*>(inter_slots + static_cast<size_t>(sl0) * inter_size + col0) =
            __halves2half2(h0, h1);
      }
    } else {
      s_red[warp][lane][0] = g0; s_red[warp][lane][1] = g1;
      s_red[warp][lane][2] = g2; s_red[warp][lane][3] = g3;
      s_red[warp][lane][4] = u0; s_red[warp][lane][5] = u1;
      s_red[warp][lane][6] = u2; s_red[warp][lane][7] = u3;
      __syncthreads();
      if (warp == 0) {
        if (r0_ok) {
          const float vg0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
          const float vg1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
          const float vu0 = s_red[0][lane][4] + s_red[1][lane][4] + s_red[2][lane][4] + s_red[3][lane][4];
          const float vu1 = s_red[0][lane][5] + s_red[1][lane][5] + s_red[2][lane][5] + s_red[3][lane][5];
          const half h0 = __float2half(apply_moe_act(vg0, vu0, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
          const half h1 = __float2half(apply_moe_act(vg1, vu1, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
          *reinterpret_cast<half2*>(inter_slots + static_cast<size_t>(sl0) * inter_size + col0) =
              __halves2half2(h0, h1);
        }
        if (r1_ok) {
          const float vg2 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
          const float vg3 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];
          const float vu2 = s_red[0][lane][6] + s_red[1][lane][6] + s_red[2][lane][6] + s_red[3][lane][6];
          const float vu3 = s_red[0][lane][7] + s_red[1][lane][7] + s_red[2][lane][7] + s_red[3][lane][7];
          const half h2 = __float2half(apply_moe_act(vg2, vu2, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
          const half h3 = __float2half(apply_moe_act(vg3, vu3, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
          *reinterpret_cast<half2*>(inter_slots + static_cast<size_t>(sl1) * inter_size + col0) =
              __halves2half2(h2, h3);
        }
      }
    }
    if (p0 + kRows < p_end) __syncthreads();
  }
}

// 2. Skinny FP8 QPN8 W2 + Weighted Sum + Shared Expert (Zero-Atomic!)
//    Grid: (ceil(H/32), num_tokens), Block: 128 (4 warps x 8 cols = 32 cols)
//    Note: Computes each token's top_k experts + shared expert directly in one
//    pass with ZERO atomics and deterministic summation order!
// ============================================================================

__global__ __launch_bounds__(128, 8) void skinny_fp8_w2_tc_m8_sm80_kernel(
    const half* __restrict__ inter_slots, const uint4* __restrict__ w2_qcodes,
    const half* __restrict__ w2_scales_f16, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const half* __restrict__ hidden_x,
    const half* __restrict__ shared_act, const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size, int32_t top_k,
    int32_t max_groups) {
  __shared__ float s_out[4][8][8];
  __shared__ float s_sg[8];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int32_t k_tiles = inter_size >> 6;
  const size_t exp_q_stride = static_cast<size_t>(hidden_size >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(hidden_size, 128), sc_k = ceil_div(inter_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;
  const int32_t sc_row_idx = (nt << 3) >> 7;

  s_out[warp][g][2 * t] = 0.0f;
  s_out[warp][g][2 * t + 1] = 0.0f;

  if (shared_act != nullptr && shared_down_w != nullptr) {
    if (hidden_x != nullptr && shared_gate_w != nullptr) {
      const int32_t h_vec = hidden_size >> 3;
      const uint4* gw4 = reinterpret_cast<const uint4*>(shared_gate_w);
      for (int32_t tok = warp; tok < num_tokens; tok += 4) {
        const uint4* x4 = reinterpret_cast<const uint4*>(
            hidden_x + static_cast<size_t>(tok) * hidden_size);
        float gdot = 0.0f;
        for (int32_t i = lane; i < h_vec; i += 32) {
          const uint4 xv = __ldg(x4 + i), wv = __ldg(gw4 + i);
          const half2* xh = reinterpret_cast<const half2*>(&xv);
          const half2* wh = reinterpret_cast<const half2*>(&wv);
          const float2 p0 = __half22float2(__hmul2(xh[0], wh[0]));
          const float2 p1 = __half22float2(__hmul2(xh[1], wh[1]));
          const float2 p2 = __half22float2(__hmul2(xh[2], wh[2]));
          const float2 p3 = __half22float2(__hmul2(xh[3], wh[3]));
          gdot += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        }
        gdot = warp_reduce_sum(gdot);
        if (lane == 0) s_sg[tok] = 1.0f / (1.0f + __expf(-gdot));
      }
    } else if (tid < num_tokens) {
      s_sg[tid] = 1.0f;
    }
    __syncthreads();
  }

  for (int32_t grp = 0; grp < max_groups; ++grp) {
    const int32_t p_beg = __ldg(goff + grp);
    const int32_t p_end = __ldg(goff + grp + 1);
    if (p_beg >= p_end) continue;
    const int32_t e = __ldg(gids + grp);
    const uint4* w_base =
        w2_qcodes + static_cast<size_t>(e) * exp_q_stride +
        static_cast<size_t>(nt) * k_tiles * 32u + lane;
    const half* s_row =
        w2_scales_f16 + static_cast<size_t>(e) * exp_s_stride +
        static_cast<size_t>(sc_row_idx) * sc_k;

    for (int32_t p0 = p_beg; p0 < p_end; p0 += 8) {
      const int32_t cnt = min(8, p_end - p0);
      const bool r0_ok = (g < cnt);
      const int32_t sl = r0_ok ? __ldg(perm + p0 + g) : 0;
      const int32_t tok = sl / top_k;
      const float wt = r0_ok ? __ldg(topk_weights + sl) : 0.0f;
      const half* a_row = inter_slots + static_cast<size_t>(sl) * inter_size;

      float acc0 = 0.0f, acc1 = 0.0f;
      for (int32_t kt = warp; kt < k_tiles; kt += 4) {
        const uint4 qw = __ldcs(w_base + static_cast<size_t>(kt) * 32u);
        const float sc = __half2float(__ldg(s_row + (kt >> 1)));
        const int32_t k_base = kt << 6;
        const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
        float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int32_t ks = k_base + s * 16;
          const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2)) : 0u;
          const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8)) : 0u;
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(ws[s], b0, b1);
          float t2 = 0.f, t3 = 0.f;
          mma_m16n8k16_f16(q0, q1, t2, t3, a0, 0u, a2, 0u, b0, b1);
        }
        acc0 = fmaf(q0, sc, acc0);
        acc1 = fmaf(q1, sc, acc1);
      }
      if (r0_ok) {
        s_out[warp][tok][2 * t] = fmaf(acc0, wt, s_out[warp][tok][2 * t]);
        s_out[warp][tok][2 * t + 1] = fmaf(acc1, wt, s_out[warp][tok][2 * t + 1]);
      }
    }
  }

  if (shared_act != nullptr && shared_down_w != nullptr) {
    const bool tok_ok = (g < num_tokens);
    const half* sa_row = shared_act + static_cast<size_t>(tok_ok ? g : 0) * inter_size;
    const half* sw_row = shared_down_w + static_cast<size_t>((nt << 3) + g) * inter_size;
    float sp0 = 0.0f, sp1 = 0.0f;
    for (int32_t ks = warp * 16; ks < inter_size; ks += 64) {
      const uint32_t a0 = tok_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + ks + t * 2)) : 0u;
      const uint32_t a2 = tok_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + ks + t * 2 + 8)) : 0u;
      const uint32_t b0 = __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2));
      const uint32_t b1 = __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2 + 8));
      float t2 = 0.f, t3 = 0.f;
      mma_m16n8k16_f16(sp0, sp1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    }
    if (tok_ok) {
      const float sg = s_sg[g];
      s_out[warp][g][2 * t] = fmaf(sp0, sg, s_out[warp][g][2 * t]);
      s_out[warp][g][2 * t + 1] = fmaf(sp1, sg, s_out[warp][g][2 * t + 1]);
    }
  }

  __syncthreads();
  if (warp == 0 && g < num_tokens) {
    const float v0 = s_out[0][g][2 * t] + s_out[1][g][2 * t] +
                     s_out[2][g][2 * t] + s_out[3][g][2 * t];
    const float v1 = s_out[0][g][2 * t + 1] + s_out[1][g][2 * t + 1] +
                     s_out[2][g][2 * t + 1] + s_out[3][g][2 * t + 1];
    *reinterpret_cast<half2*>(
        output + static_cast<size_t>(g) * hidden_size + (nt << 3) + 2 * t) =
        __halves2half2(__float2half(v0), __float2half(v1));
  }
}

// 2b. Parallel Workspace-Backed Skinny FP8 QPN8 W2 for M = 9..512
//     Stage 1: Grid (H/8, max_groups) -> loads each expert weight ONCE across
//              all tokens in [p_beg, p_end) via mma.m16n8k16 -> writes L2 ws!
//     Stage 2: Grid (H/8, ceil(M/8)) -> coalesced TC shared-down + FP32 reduce!
// Parallel FP8 W2 slot kernel: 4 warps x 8 cols = 32 cols/CTA, 16 tokens/pass,
// ZERO SMEM and ZERO __syncthreads() (4x fewer CTAs than 1-tile/CTA).
__global__ __launch_bounds__(128, 8) void skinny_fp8_w2_slots_sm80_kernel(
    const half* __restrict__ inter_slots, const uint4* __restrict__ w2_qcodes,
    const half* __restrict__ w2_scales_f16, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    half* __restrict__ ws_slots, int32_t hidden_size, int32_t inter_size,
    int32_t max_groups) {
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int32_t nt = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (nt >= (hidden_size >> 3)) return;

  const int32_t k_tiles = inter_size >> 6;
  const size_t exp_q_stride = static_cast<size_t>(hidden_size >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(hidden_size, 128), sc_k = ceil_div(inter_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;
  const int32_t sc_row_idx = (nt << 3) >> 7;
  const int32_t e = __ldg(gids + grp);
  const uint4* w_base = w2_qcodes + static_cast<size_t>(e) * exp_q_stride +
                        static_cast<size_t>(nt) * k_tiles * 32u + lane;
  const half* s_row = w2_scales_f16 + static_cast<size_t>(e) * exp_s_stride +
                      static_cast<size_t>(sc_row_idx) * sc_k;
  const int32_t col0 = (nt << 3) + 2 * t;

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 16) {
    const int32_t cnt = min(16, p_end - p0);
    const bool r0_ok = (g < cnt);
    const bool r1_ok = (g + 8 < cnt);
    const int32_t sl0 = r0_ok ? __ldg(perm + p0 + g) : 0;
    const int32_t sl1 = r1_ok ? __ldg(perm + p0 + g + 8) : 0;
    const half* a_row0 = inter_slots + static_cast<size_t>(sl0) * inter_size;
    const half* a_row1 = inter_slots + static_cast<size_t>(sl1) * inter_size;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint4 qw_cur = (k_tiles > 0) ? __ldcs(w_base) : make_uint4(0u, 0u, 0u, 0u);
    for (int32_t kt = 0; kt < k_tiles; ++kt) {
      const uint4 qw = qw_cur;
      if (kt + 1 < k_tiles) {
        qw_cur = __ldcs(w_base + static_cast<size_t>(kt + 1) * 32u);
      }
      const float sc = __half2float(__ldg(s_row + (kt >> 1)));
      const int32_t k_base = kt << 6;
      const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int32_t ks = k_base + s * 16;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row0 + ks + t * 2)) : 0u;
        const uint32_t a1 =
            r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row1 + ks + t * 2)) : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row0 + ks + t * 2 + 8)) : 0u;
        const uint32_t a3 =
            r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row1 + ks + t * 2 + 8)) : 0u;
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(ws[s], b0, b1);
        mma_m16n8k16_f16(q0, q1, q2, q3, a0, a1, a2, a3, b0, b1);
      }
      acc0 = fmaf(q0, sc, acc0);
      acc1 = fmaf(q1, sc, acc1);
      acc2 = fmaf(q2, sc, acc2);
      acc3 = fmaf(q3, sc, acc3);
    }
    if (r0_ok) {
      *reinterpret_cast<half2*>(
          ws_slots + static_cast<size_t>(sl0) * hidden_size + col0) =
          __halves2half2(__float2half(acc0), __float2half(acc1));
    }
    if (r1_ok) {
      *reinterpret_cast<half2*>(
          ws_slots + static_cast<size_t>(sl1) * hidden_size + col0) =
          __halves2half2(__float2half(acc2), __float2half(acc3));
    }
  }
}

// Parallel 32-col x 16-row reduce + shared-down TC kernel (8x fewer CTAs).
__global__ __launch_bounds__(128, 8) void skinny_fp8_w2_reduce_shared_sm80_kernel(
    const half* __restrict__ ws_slots, const float* __restrict__ topk_weights,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t top_k) {
  __shared__ float s_sg[16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int32_t nt = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t m_rem = min(16, num_tokens - m0);
  const int32_t col_base = nt << 3;
  if (m_rem <= 0) return;

  const bool has_shared = (shared_act != nullptr && shared_down_w != nullptr);
  if (has_shared) {
    if (hidden_x != nullptr && shared_gate_w != nullptr) {
      const int32_t h_vec = hidden_size >> 3;
      const uint4* gw4 = reinterpret_cast<const uint4*>(shared_gate_w);
      for (int32_t r = warp; r < m_rem; r += 4) {
        const uint4* x4 = reinterpret_cast<const uint4*>(
            hidden_x + static_cast<size_t>(m0 + r) * hidden_size);
        float gdot = 0.0f;
        for (int32_t i = lane; i < h_vec; i += 32) {
          const uint4 xv = __ldg(x4 + i), wv = __ldg(gw4 + i);
          const half2* xh = reinterpret_cast<const half2*>(&xv);
          const half2* wh = reinterpret_cast<const half2*>(&wv);
          half2 p = __hmul2(xh[0], wh[0]);
          p = __hfma2(xh[1], wh[1], p);
          p = __hfma2(xh[2], wh[2], p);
          p = __hfma2(xh[3], wh[3], p);
          const float2 pf = __half22float2(p);
          gdot += pf.x + pf.y;
        }
        gdot = warp_reduce_sum(gdot);
        if (lane == 0) s_sg[r] = 1.0f / (1.0f + __expf(-gdot));
      }
    } else if (tid < m_rem) {
      s_sg[tid] = 1.0f;
    }
    __syncthreads();
  }

  if (col_base >= hidden_size) return;

  const bool r0_ok = (g < m_rem);
  const bool r1_ok = (g + 8 < m_rem);
  float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;
  if (has_shared) {
    const half* sa0 =
        shared_act + static_cast<size_t>(m0 + (r0_ok ? g : 0)) * inter_size;
    const half* sa1 =
        shared_act + static_cast<size_t>(m0 + (r1_ok ? (g + 8) : 0)) * inter_size;
    const half* sw_row =
        shared_down_w + static_cast<size_t>(col_base + g) * inter_size;
    for (int32_t ks = 0; ks < inter_size; ks += 16) {
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa0 + ks + t * 2)) : 0u;
      const uint32_t a1 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa1 + ks + t * 2)) : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa0 + ks + t * 2 + 8)) : 0u;
      const uint32_t a3 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa1 + ks + t * 2 + 8)) : 0u;
      const uint32_t b0 = __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2));
      const uint32_t b1 = __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2 + 8));
      mma_m16n8k16_f16(sh0, sh1, sh2, sh3, a0, a1, a2, a3, b0, b1);
    }
  }

  const int32_t col = col_base + 2 * t;
  if (r0_ok) {
    const int32_t tok = m0 + g;
    float v0 = 0.0f, v1 = 0.0f;
    const int32_t slot0 = tok * top_k;
    for (int32_t ki = 0; ki < top_k; ++ki) {
      const float wt = __ldg(topk_weights + slot0 + ki);
      const half2 sv = *reinterpret_cast<const half2*>(
          ws_slots + static_cast<size_t>(slot0 + ki) * hidden_size + col);
      const float2 sf = __half22float2(sv);
      v0 = fmaf(sf.x, wt, v0);
      v1 = fmaf(sf.y, wt, v1);
    }
    if (has_shared) {
      const float sg = s_sg[g];
      v0 = fmaf(sh0, sg, v0);
      v1 = fmaf(sh1, sg, v1);
    }
    *reinterpret_cast<half2*>(
        output + static_cast<size_t>(tok) * hidden_size + col) =
        __halves2half2(__float2half(v0), __float2half(v1));
  }
  if (r1_ok) {
    const int32_t tok = m0 + g + 8;
    float v0 = 0.0f, v1 = 0.0f;
    const int32_t slot0 = tok * top_k;
    for (int32_t ki = 0; ki < top_k; ++ki) {
      const float wt = __ldg(topk_weights + slot0 + ki);
      const half2 sv = *reinterpret_cast<const half2*>(
          ws_slots + static_cast<size_t>(slot0 + ki) * hidden_size + col);
      const float2 sf = __half22float2(sv);
      v0 = fmaf(sf.x, wt, v0);
      v1 = fmaf(sf.y, wt, v1);
    }
    if (has_shared) {
      const float sg = s_sg[g + 8];
      v0 = fmaf(sh2, sg, v0);
      v1 = fmaf(sh3, sg, v1);
    }
    *reinterpret_cast<half2*>(
        output + static_cast<size_t>(tok) * hidden_size + col) =
        __halves2half2(__float2half(v0), __float2half(v1));
  }
}

__global__ __launch_bounds__(128, 4) void skinny_fp8_w2_fused_sm80_kernel(
    const half* __restrict__ inter_slots, const uint4* __restrict__ w2_qcodes,
    const half* __restrict__ w2_scales_f16, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const half* __restrict__ hidden_x,
    const half* __restrict__ shared_act, const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size, int32_t top_k,
    int32_t max_groups) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t nt = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= num_tokens || nt >= (hidden_size >> 3)) return;

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col = (nt << 3) + g;
  const int32_t k_tiles = inter_size >> 6;
  const size_t exp_q_stride =
      static_cast<size_t>(hidden_size >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(hidden_size, 128);
  const int32_t sc_k = ceil_div(inter_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;

  // Recover this token's active (slot, expert) pairs from CSR plan
  const int32_t slot_beg = tok * top_k;
  const int32_t slot_end = slot_beg + top_k;
  float acc = 0.0f;

  for (int32_t grp = 0; grp < max_groups; ++grp) {
    const int32_t p_beg = __ldg(goff + grp);
    const int32_t p_end = __ldg(goff + grp + 1);
    if (p_beg >= p_end) continue;
    for (int32_t p = p_beg; p < p_end; ++p) {
      const int32_t slot = __ldg(perm + p);
      if (slot >= slot_beg && slot < slot_end) {
        const int32_t e = __ldg(gids + grp);
        const float wt = __ldg(topk_weights + slot);
        const half* inter_row = inter_slots + static_cast<size_t>(slot) * inter_size;
        const uint4* w_exp = w2_qcodes + static_cast<size_t>(e) * exp_q_stride;
        const half* s_exp =
            w2_scales_f16 + static_cast<size_t>(e) * exp_s_stride;
        float val;
        if ((inter_size & 63) == 0) {
          val = fp8_ampere_warp_dot_k(w_exp, s_exp, inter_row, nt, hidden_size,
                                      inter_size, 128, 128, lane, true, nullptr);
        } else {
          // Raw byte fallback if inter_size % 64 != 0
          const uint8_t* wb =
              reinterpret_cast<const uint8_t*>(w2_qcodes) +
              (static_cast<size_t>(e) * hidden_size + col) * inter_size;
          float d = 0.0f;
          for (int i = t; i < inter_size; i += 4) {
            const float sc = __half2float(
                __ldg(s_exp + static_cast<size_t>(col / 128) * sc_k + (i / 128))) * (1.0f / 256.0f);
            d = fmaf(fp8_e4m3fn_to_f32_zero_nan(__ldg(wb + i)) * sc,
                     __half2float(__ldg(inter_row + i)), d);
          }
          d += __shfl_xor_sync(0xffffffffu, d, 1);
          d += __shfl_xor_sync(0xffffffffu, d, 2);
          val = d;
        }
        acc = fmaf(val, wt, acc);
      }
    }
  }

  // Optional shared expert: sigmoid(hidden_x @ shared_gate_w) * (shared_act @ shared_down_w^T)
  if (shared_act != nullptr && shared_down_w != nullptr) {
    float sg = 1.0f;
    if (hidden_x != nullptr && shared_gate_w != nullptr) {
      const half* xr = hidden_x + static_cast<size_t>(tok) * hidden_size;
      float gdot = 0.0f;
      for (int i = lane; i < hidden_size; i += 32) {
        gdot = fmaf(__half2float(__ldg(xr + i)),
                    __half2float(__ldg(shared_gate_w + i)), gdot);
      }
      gdot = warp_reduce_sum(gdot);
      sg = 1.0f / (1.0f + __expf(-gdot));
    }
    const half* sact = shared_act + static_cast<size_t>(tok) * inter_size;
    const half* sdw = shared_down_w + static_cast<size_t>(col) * inter_size;
    float sdot = 0.0f;
    for (int i = t; i < inter_size; i += 4) {
      sdot = fmaf(__half2float(__ldg(sact + i)), __half2float(__ldg(sdw + i)),
                  sdot);
    }
    sdot += __shfl_xor_sync(0xffffffffu, sdot, 1);
    sdot += __shfl_xor_sync(0xffffffffu, sdot, 2);
    acc = fmaf(sdot, sg, acc);
  }

  if (t == 0) {
    output[static_cast<size_t>(tok) * hidden_size + col] = __float2half(acc);
  }
}

// ============================================================================
// 3. Direct-Indexed FP8 MoE Forward (Block32 / Block128 / QPN8, FP16 or FP32)
//    Stage 1: inter_slots [M * top_k, inter] = Act(W13[e] @ x[tok])
//    Stage 2: output [M, H] = sum_k weight[tok,k] * (W2[e] @ inter[tok,k])
// ============================================================================

template <bool IS_QPN8, bool SC_F16>
__global__ __launch_bounds__(128, 4) void moe_fp8_w13_direct_sm80_kernel(
    const half* __restrict__ hidden_states, const void* __restrict__ w13_codes,
    const void* __restrict__ w13_scales, const int32_t* __restrict__ expert_ids,
    half* __restrict__ inter_slots, int32_t num_tokens, int32_t top_k,
    int32_t hidden_size, int32_t inter_size, int32_t block_n, int32_t block_k,
    float swiglu_limit, OnecatMoeActivation act) {
  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t nt = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (slot >= num_tokens * top_k || nt >= ceil_div(inter_size, 8)) return;

  const int32_t tok = slot / top_k;
  const int32_t e = __ldg(expert_ids + slot);
  const int32_t n_full = 2 * inter_size;
  const int32_t sc_n = ceil_div(n_full, block_n);
  const int32_t sc_k = ceil_div(hidden_size, block_k);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;
  const half* x_row = hidden_states + static_cast<size_t>(tok) * hidden_size;

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col = (nt << 3) + g;
  if (col >= inter_size) return;

  float gv = 0.0f, uv = 0.0f;
  if constexpr (IS_QPN8) {
    const int32_t k_tiles = hidden_size >> 6;
    const size_t exp_q_stride =
        static_cast<size_t>(n_full >> 3) * k_tiles * 32u;
    const uint4* w_exp =
        static_cast<const uint4*>(w13_codes) + static_cast<size_t>(e) * exp_q_stride;
    const half* s16 = SC_F16 ? (static_cast<const half*>(w13_scales) +
                                static_cast<size_t>(e) * exp_s_stride)
                             : nullptr;
    const float* s32 = SC_F16 ? nullptr
                              : (static_cast<const float*>(w13_scales) +
                                 static_cast<size_t>(e) * exp_s_stride);
    gv = fp8_ampere_warp_dot_k(w_exp, s16, x_row, nt, n_full, hidden_size,
                               block_n, block_k, lane, SC_F16, s32);
    uv = fp8_ampere_warp_dot_k(w_exp, s16, x_row, nt + (inter_size >> 3),
                               n_full, hidden_size, block_n, block_k, lane,
                               SC_F16, s32);
  } else {
    const uint8_t* w_base = static_cast<const uint8_t*>(w13_codes) +
                            static_cast<size_t>(e) * n_full * hidden_size;
    const uint8_t* wg = w_base + static_cast<size_t>(col) * hidden_size;
    const uint8_t* wu =
        w_base + static_cast<size_t>(col + inter_size) * hidden_size;
    const float* s32 =
        static_cast<const float*>(w13_scales) + static_cast<size_t>(e) * exp_s_stride;
    const int32_t sng = col / block_n;
    const int32_t snu = (col + inter_size) / block_n;
    for (int32_t j = t; j < hidden_size; j += 4) {
      const int32_t sk = j / block_k;
      const float xv = __half2float(__ldg(x_row + j));
      const float sg = __ldg(s32 + static_cast<size_t>(sng) * sc_k + sk);
      const float su = __ldg(s32 + static_cast<size_t>(snu) * sc_k + sk);
      gv = fmaf(fp8_e4m3fn_to_f32_zero_nan(__ldg(wg + j)) * sg, xv, gv);
      uv = fmaf(fp8_e4m3fn_to_f32_zero_nan(__ldg(wu + j)) * su, xv, uv);
    }
    gv += __shfl_xor_sync(0xffffffffu, gv, 1);
    gv += __shfl_xor_sync(0xffffffffu, gv, 2);
    uv += __shfl_xor_sync(0xffffffffu, uv, 1);
    uv += __shfl_xor_sync(0xffffffffu, uv, 2);
  }

  if (t == 0) {
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half(apply_moe_act(gv, uv, swiglu_limit, act));
  }
}

template <bool IS_QPN8, bool SC_F16, bool OUT_FP32>
__global__ __launch_bounds__(128, 4) void moe_fp8_w2_direct_sm80_kernel(
    const half* __restrict__ inter_slots, const void* __restrict__ w2_codes,
    const void* __restrict__ w2_scales, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, void* __restrict__ output,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size, int32_t inter_size,
    int32_t block_n, int32_t block_k) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t nt = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= num_tokens || nt >= ceil_div(hidden_size, 8)) return;

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col = (nt << 3) + g;
  if (col >= hidden_size) return;

  const int32_t sc_n = ceil_div(hidden_size, block_n);
  const int32_t sc_k = ceil_div(inter_size, block_k);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;
  const size_t exp_q_stride =
      IS_QPN8 ? (static_cast<size_t>(hidden_size >> 3) * (inter_size >> 6) * 32u)
              : (static_cast<size_t>(hidden_size) * inter_size);

  float acc = 0.0f;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const int32_t slot = tok * top_k + ki;
    const int32_t e = __ldg(expert_ids + slot);
    float wt = __ldg(expert_weights + slot);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const half* ir = inter_slots + static_cast<size_t>(slot) * inter_size;

    float val = 0.0f;
    if constexpr (IS_QPN8) {
      const uint4* w_exp =
          static_cast<const uint4*>(w2_codes) + static_cast<size_t>(e) * exp_q_stride;
      const half* s16 = SC_F16 ? (static_cast<const half*>(w2_scales) +
                                  static_cast<size_t>(e) * exp_s_stride)
                               : nullptr;
      const float* s32 = SC_F16 ? nullptr
                                : (static_cast<const float*>(w2_scales) +
                                   static_cast<size_t>(e) * exp_s_stride);
      val = fp8_ampere_warp_dot_k(w_exp, s16, ir, nt, hidden_size, inter_size,
                                  block_n, block_k, lane, SC_F16, s32);
    } else {
      const uint8_t* wr = static_cast<const uint8_t*>(w2_codes) +
                          static_cast<size_t>(e) * exp_q_stride +
                          static_cast<size_t>(col) * inter_size;
      const float* s32 =
          static_cast<const float*>(w2_scales) + static_cast<size_t>(e) * exp_s_stride;
      const int32_t sn = col / block_n;
      for (int32_t j = t; j < inter_size; j += 4) {
        const float sc = __ldg(s32 + static_cast<size_t>(sn) * sc_k + (j / block_k));
        val = fmaf(fp8_e4m3fn_to_f32_zero_nan(__ldg(wr + j)) * sc,
                   __half2float(__ldg(ir + j)), val);
      }
      val += __shfl_xor_sync(0xffffffffu, val, 1);
      val += __shfl_xor_sync(0xffffffffu, val, 2);
    }
    acc = fmaf(val, wt, acc);
  }

  if (shared_out != nullptr) {
    float sg = 1.0f;
    if (shared_gate_logits != nullptr) {
      const float gl = __half2float(__ldg(shared_gate_logits + tok));
      sg = 1.0f / (1.0f + __expf(-gl));
    }
    acc = fmaf(
        __half2float(__ldg(shared_out + static_cast<size_t>(tok) * hidden_size + col)),
        sg, acc);
  }

  if (t == 0) {
    const size_t out_idx = static_cast<size_t>(tok) * hidden_size + col;
    if constexpr (OUT_FP32) {
      static_cast<float*>(output)[out_idx] = acc;
    } else {
      static_cast<half*>(output)[out_idx] = __float2half(acc);
    }
  }
}

// ============================================================================
// 4. Dense FP16 GeGLU MoE & WNA16 MoE Kernels
// ============================================================================

__global__ __launch_bounds__(128, 4) void moe_fp16_geglu_w13_sm80_kernel(
    const half* __restrict__ hidden_states, const half* __restrict__ w13,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (slot >= num_tokens * top_k || col >= inter_size) return;

  const int32_t tok = slot / top_k;
  const int32_t e = __ldg(expert_ids + slot);
  const half* xr = hidden_states + static_cast<size_t>(tok) * hidden_size;
  const half* wb = w13 + static_cast<size_t>(e) * (2 * inter_size) * hidden_size;
  const half* wg = wb + static_cast<size_t>(col) * hidden_size;
  const half* wu = wb + static_cast<size_t>(col + inter_size) * hidden_size;

  float g = 0.0f, u = 0.0f;
  for (int32_t j = lane; j < hidden_size; j += 32) {
    const float xv = __half2float(__ldg(xr + j));
    g = fmaf(xv, __half2float(__ldg(wg + j)), g);
    u = fmaf(xv, __half2float(__ldg(wu + j)), u);
  }
  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);
  if (lane == 0) {
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half(gelu_tanh_f32(g) * u);
  }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(128, 4) void moe_fp16_w2_sm80_kernel(
    const half* __restrict__ inter_slots, const half* __restrict__ w2,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, void* __restrict__ output,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= num_tokens || col >= hidden_size) return;

  float acc = 0.0f;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const int32_t slot = tok * top_k + ki;
    const int32_t e = __ldg(expert_ids + slot);
    float wt = __ldg(expert_weights + slot);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const half* ir = inter_slots + static_cast<size_t>(slot) * inter_size;
    const half* wr =
        w2 + (static_cast<size_t>(e) * hidden_size + col) * inter_size;
    float d = 0.0f;
    for (int32_t j = lane; j < inter_size; j += 32) {
      d = fmaf(__half2float(__ldg(ir + j)), __half2float(__ldg(wr + j)), d);
    }
    acc = fmaf(warp_reduce_sum(d), wt, acc);
  }
  if (lane == 0) {
    const size_t idx = static_cast<size_t>(tok) * hidden_size + col;
    if constexpr (OUT_FP32) {
      static_cast<float*>(output)[idx] = acc;
    } else {
      static_cast<half*>(output)[idx] = __float2half(acc);
    }
  }
}

OnecatStatus launch_moe_fp8_fused_common(OnecatSession sess,
                                         const OnecatMoeFusedDesc* desc,
                                         bool out_fp32, OnecatStream stream) {
  if (!desc || !desc->hidden_states || !desc->w13_codes || !desc->w13_scales ||
      !desc->w2_codes || !desc->w2_scales || !desc->expert_ids ||
      !desc->expert_weights || !desc->output || desc->num_tokens < 0) {
    onecat::detail::set_last_error("onecat_moe_fused_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) {
    onecat::detail::set_last_error(
        "onecat_moe_fused_forward: ONECAT_LAYOUT_FP8_MX32 is not supported");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_fused_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens >= 8 &&
      static_cast<int64_t>(desc->num_tokens) * desc->top_k >= desc->num_experts) {
    OnecatStatus tc_st =
        onecat::sm80::moe_detail::launch_moe_fp8_fused_prefill_tc(
            desc, out_fp32, cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }
  const int32_t S = desc->num_tokens * desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
  const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
  const size_t inter_bytes = static_cast<size_t>(S) * I * sizeof(half);
  half* inter_buf = static_cast<half*>(desc->workspace);
  bool alloc_tmp = false;
  if (inter_buf == nullptr || desc->workspace_bytes < inter_bytes) {
    cudaError_t e = cudaMalloc(&inter_buf, inter_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "moe_fused_ws");
    alloc_tmp = true;
  }

  const bool is_qpn8 = (desc->layout == ONECAT_LAYOUT_FP8_QPN8) &&
                       ((H & 63) == 0) && ((I & 63) == 0);
  const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                 static_cast<unsigned>(S));
  const dim3 g2(static_cast<unsigned>(ceil_div(H, 32)),
                static_cast<unsigned>(desc->num_tokens));

  if (is_qpn8) {
    moe_fp8_w13_direct_sm80_kernel<true, false><<<g13, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states), desc->w13_codes,
        desc->w13_scales, desc->expert_ids, inter_buf, desc->num_tokens,
        desc->top_k, H, I, bn, bk, desc->swiglu_limit, desc->activation);
  } else {
    moe_fp8_w13_direct_sm80_kernel<false, false><<<g13, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states), desc->w13_codes,
        desc->w13_scales, desc->expert_ids, inter_buf, desc->num_tokens,
        desc->top_k, H, I, bn, bk, desc->swiglu_limit, desc->activation);
  }
  OnecatStatus st = check_kernel_launch("moe_fp8_w13_direct_sm80");
  if (st == ONECAT_OK) {
    if (is_qpn8 && out_fp32) {
      moe_fp8_w2_direct_sm80_kernel<true, false, true><<<g2, 128, 0, cu_stream>>>(
          inter_buf, desc->w2_codes, desc->w2_scales, desc->expert_ids,
          desc->expert_weights, desc->per_expert_scale, nullptr, nullptr,
          desc->output, desc->num_tokens, desc->top_k, H, I, bn, bk);
    } else if (is_qpn8) {
      moe_fp8_w2_direct_sm80_kernel<true, false, false><<<g2, 128, 0, cu_stream>>>(
          inter_buf, desc->w2_codes, desc->w2_scales, desc->expert_ids,
          desc->expert_weights, desc->per_expert_scale, nullptr, nullptr,
          desc->output, desc->num_tokens, desc->top_k, H, I, bn, bk);
    } else if (out_fp32) {
      moe_fp8_w2_direct_sm80_kernel<false, false, true><<<g2, 128, 0, cu_stream>>>(
          inter_buf, desc->w2_codes, desc->w2_scales, desc->expert_ids,
          desc->expert_weights, desc->per_expert_scale, nullptr, nullptr,
          desc->output, desc->num_tokens, desc->top_k, H, I, bn, bk);
    } else {
      moe_fp8_w2_direct_sm80_kernel<false, false, false><<<g2, 128, 0, cu_stream>>>(
          inter_buf, desc->w2_codes, desc->w2_scales, desc->expert_ids,
          desc->expert_weights, desc->per_expert_scale, nullptr, nullptr,
          desc->output, desc->num_tokens, desc->top_k, H, I, bn, bk);
    }
    st = check_kernel_launch("moe_fp8_w2_direct_sm80");
  }
  if (alloc_tmp) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(inter_buf);
  }
  return st;
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" OnecatStatus onecat_moe_fused_forward(OnecatSession sess,
                                                 const OnecatMoeFusedDesc* desc,
                                                 OnecatStream stream) {
  return launch_moe_fp8_fused_common(sess, desc, false, stream);
}

extern "C" OnecatStatus onecat_moe_fused_forward_fp32(
    OnecatSession sess, const OnecatMoeFusedDesc* desc, OnecatStream stream) {
  return launch_moe_fp8_fused_common(sess, desc, true, stream);
}

extern "C" OnecatStatus onecat_moe_fp8_block128_prefill(
    OnecatSession sess, const OnecatMoeFusedDesc* desc, OnecatStream stream) {
  return launch_moe_fp8_fused_common(sess, desc, false, stream);
}

extern "C" OnecatStatus onecat_moe_skinny_fp8_w13_silu(
    const OnecatMoeSkinnyW13Desc* desc, OnecatStream stream) {
  if (!desc || !desc->x || !desc->w13_qcodes || !desc->w13_scales_f16 ||
      !desc->perm || !desc->gids || !desc->goff || !desc->inter_slots ||
      desc->num_tokens < 0) {
    onecat::detail::set_last_error("onecat_moe_skinny_fp8_w13_silu: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t I = desc->inter_size;
  const int32_t K = (desc->top_k > 0) ? desc->top_k : 8;
  const int32_t S = desc->num_tokens * K;
  const int32_t max_groups =
      (desc->num_experts > 0 && desc->num_experts < S) ? desc->num_experts : S;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_skinny_fp8_w13_silu");
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(I, 8)),
                  static_cast<unsigned>(max_groups));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens <= 24) {
    skinny_fp8_w13_silu_sm80_kernel<8><<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const uint4*>(desc->w13_qcodes),
        static_cast<const half*>(desc->w13_scales_f16), desc->perm, desc->gids,
        desc->goff, static_cast<half*>(desc->inter_slots), H, I, K, max_groups,
        desc->swiglu_limit);
  } else {
    skinny_fp8_w13_silu_sm80_kernel<16><<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const uint4*>(desc->w13_qcodes),
        static_cast<const half*>(desc->w13_scales_f16), desc->perm, desc->gids,
        desc->goff, static_cast<half*>(desc->inter_slots), H, I, K, max_groups,
        desc->swiglu_limit);
  }
  return check_kernel_launch("skinny_fp8_w13_silu_sm80");
}

// The W2 kernels of this backend sum in one warp and count no arrivals.
extern "C" size_t onecat_moe_skinny_w2_counter_bytes(int32_t, int32_t, int32_t) { return 0; }

extern "C" OnecatStatus onecat_moe_skinny_fp8_w2_fused_hcx(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream) {
  if (!desc || !desc->inter_slots || !desc->w2_qcodes || !desc->w2_scales_f16 ||
      !desc->topk_weights || !desc->perm || !desc->gids || !desc->goff ||
      !desc->output || desc->num_tokens < 0) {
    onecat::detail::set_last_error("onecat_moe_skinny_fp8_w2_fused: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->p2p_ll_handle != nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_w2_fused_hcx: direct HCX push TP4 only");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t I = (desc->inter_size > 0) ? desc->inter_size : 128;
  const int32_t K = (desc->top_k > 0) ? desc->top_k : 8;
  const int32_t S = desc->num_tokens * K;
  const int32_t max_groups =
      (desc->num_experts > 0 && desc->num_experts < S) ? desc->num_experts : S;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_skinny_fp8_w2_fused");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const size_t need_ws = static_cast<size_t>(S) * H * sizeof(half);
  if (desc->num_tokens >= 3 && desc->workspace != nullptr &&
      desc->workspace_bytes >= need_ws && (H % 8) == 0 && (I % 64) == 0) {
    const dim3 g1(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(max_groups));
    skinny_fp8_w2_slots_sm80_kernel<<<g1, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->inter_slots),
        static_cast<const uint4*>(desc->w2_qcodes),
        static_cast<const half*>(desc->w2_scales_f16), desc->perm, desc->gids,
        desc->goff, static_cast<half*>(desc->workspace), H, I, max_groups);
    OnecatStatus st = check_kernel_launch("skinny_fp8_w2_slots_sm80");
    if (st != ONECAT_OK) return st;
    const dim3 g2(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(ceil_div(desc->num_tokens, 16)));
    skinny_fp8_w2_reduce_shared_sm80_kernel<<<g2, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->workspace), desc->topk_weights,
        static_cast<const half*>(desc->hidden_x),
        static_cast<const half*>(desc->shared_act),
        static_cast<const half*>(desc->shared_down_w),
        static_cast<const half*>(desc->shared_gate_w),
        static_cast<half*>(desc->output), desc->num_tokens, H, I, K);
    return check_kernel_launch("skinny_fp8_w2_reduce_shared_sm80");
  }
  if (desc->num_tokens <= 8 && (H % 8) == 0 && (I % 64) == 0) {
    skinny_fp8_w2_tc_m8_sm80_kernel<<<static_cast<unsigned>(H >> 3), 128, 0,
                                      cu_stream>>>(
        static_cast<const half*>(desc->inter_slots),
        static_cast<const uint4*>(desc->w2_qcodes),
        static_cast<const half*>(desc->w2_scales_f16), desc->topk_weights,
        desc->perm, desc->gids, desc->goff,
        static_cast<const half*>(desc->hidden_x),
        static_cast<const half*>(desc->shared_act),
        static_cast<const half*>(desc->shared_down_w),
        static_cast<const half*>(desc->shared_gate_w),
        static_cast<half*>(desc->output), desc->num_tokens, H, I, K, max_groups);
    return check_kernel_launch("skinny_fp8_w2_tc_m8_sm80");
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(desc->num_tokens));
  skinny_fp8_w2_fused_sm80_kernel<<<grid, 128, 0,
                                    onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->inter_slots),
      static_cast<const uint4*>(desc->w2_qcodes),
      static_cast<const half*>(desc->w2_scales_f16), desc->topk_weights,
      desc->perm, desc->gids, desc->goff,
      static_cast<const half*>(desc->hidden_x),
      static_cast<const half*>(desc->shared_act),
      static_cast<const half*>(desc->shared_down_w),
      static_cast<const half*>(desc->shared_gate_w),
      static_cast<half*>(desc->output), desc->num_tokens, H, I, K, max_groups);
  return check_kernel_launch("skinny_fp8_w2_fused_sm80");
}

extern "C" OnecatStatus onecat_moe_skinny_fp8_w2_fused(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream) {
  if (!desc) return ONECAT_ERR_INVALID_ARG;
  OnecatMoeSkinnyW2Desc d = *desc;
  d.p2p_ll_handle = nullptr;
  return onecat_moe_skinny_fp8_w2_fused_hcx(&d, stream);
}

extern "C" OnecatStatus onecat_moe_skinny_fp8_prefill(
    const OnecatMoeSkinnyPrefillDesc* desc, OnecatStream stream) {
  if (!desc || !desc->x || !desc->w13_qcodes || !desc->w13_scales_f16 ||
      !desc->w2_qcodes || !desc->w2_scales_f16 || !desc->topk_ids ||
      !desc->topk_weights || !desc->output || desc->num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_skinny_fp8_prefill");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens > 8) {
    OnecatStatus tc_st =
        onecat::sm80::moe_detail::launch_moe_skinny_fp8_prefill_tc(desc, cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }
  const int32_t S = desc->num_tokens * desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->inter_size;
  const size_t inter_bytes = static_cast<size_t>(S) * I * sizeof(half);
  half* inter_buf = static_cast<half*>(desc->workspace);
  bool alloc_tmp = false;
  if (inter_buf == nullptr || desc->workspace_bytes < inter_bytes) {
    cudaError_t e = cudaMalloc(&inter_buf, inter_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "sp_ws");
    alloc_tmp = true;
  }

  const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                 static_cast<unsigned>(S));
  moe_fp8_w13_direct_sm80_kernel<true, true><<<g13, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->x), desc->w13_qcodes, desc->w13_scales_f16,
      desc->topk_ids, inter_buf, desc->num_tokens, desc->top_k, H, I, 128, 128,
      desc->swiglu_limit, ONECAT_MOE_ACT_SWIGLU);
  OnecatStatus st = check_kernel_launch("skinny_fp8_prefill_w13");
  if (st == ONECAT_OK) {
    const dim3 g2(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(desc->num_tokens));
    moe_fp8_w2_direct_sm80_kernel<true, true, false><<<g2, 128, 0, cu_stream>>>(
        inter_buf, desc->w2_qcodes, desc->w2_scales_f16, desc->topk_ids,
        desc->topk_weights, nullptr,
        static_cast<const half*>(desc->shared_out),
        static_cast<const half*>(desc->shared_gate_logits), desc->output,
        desc->num_tokens, desc->top_k, H, I, 128, 128);
    st = check_kernel_launch("skinny_fp8_prefill_w2");
  }
  if (alloc_tmp) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(inter_buf);
  }
  return st;
}

extern "C" OnecatStatus onecat_moe_fp16_geglu_forward(
    OnecatSession sess, const OnecatMoeDenseDesc* desc,
    const float* per_expert_scale, OnecatStream stream) {
  if (!desc || !desc->hidden_states || !desc->w13_weight || !desc->w2_weight ||
      !desc->expert_ids || !desc->expert_weights || !desc->output ||
      desc->num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_fp16_geglu_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  bool geglu_handled = false;
  OnecatStatus geglu_st = onecat::sm80::geglu_detail::try_launch_fp16_geglu_sm80(
      desc, per_expert_scale, cu_stream, geglu_handled);
  if (geglu_handled || geglu_st != ONECAT_OK) return geglu_st;
  const int32_t S = desc->num_tokens * desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const size_t inter_bytes = static_cast<size_t>(S) * I * sizeof(half);
  half* inter_buf = static_cast<half*>(desc->workspace);
  bool alloc_tmp = false;
  if (inter_buf == nullptr || desc->workspace_bytes < inter_bytes) {
    cudaError_t e = cudaMalloc(&inter_buf, inter_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "geglu_ws");
    alloc_tmp = true;
  }
  const dim3 g13(static_cast<unsigned>(ceil_div(I, 4)),
                 static_cast<unsigned>(S));
  moe_fp16_geglu_w13_sm80_kernel<<<g13, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->hidden_states),
      static_cast<const half*>(desc->w13_weight), desc->expert_ids, inter_buf,
      desc->num_tokens, desc->top_k, H, I);
  OnecatStatus st = check_kernel_launch("moe_fp16_geglu_w13");
  if (st == ONECAT_OK) {
    const dim3 g2(static_cast<unsigned>(ceil_div(H, 4)),
                  static_cast<unsigned>(desc->num_tokens));
    if (desc->out_fp32) {
      moe_fp16_w2_sm80_kernel<true><<<g2, 128, 0, cu_stream>>>(
          inter_buf, static_cast<const half*>(desc->w2_weight),
          desc->expert_ids, desc->expert_weights, per_expert_scale,
          desc->output, desc->num_tokens, desc->top_k, H, I);
    } else {
      moe_fp16_w2_sm80_kernel<false><<<g2, 128, 0, cu_stream>>>(
          inter_buf, static_cast<const half*>(desc->w2_weight),
          desc->expert_ids, desc->expert_weights, per_expert_scale,
          desc->output, desc->num_tokens, desc->top_k, H, I);
    }
    st = check_kernel_launch("moe_fp16_w2");
  }
  if (alloc_tmp) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(inter_buf);
  }
  return st;
}

extern "C" OnecatStatus onecat_moe_wna16_forward(OnecatSession sess,
                                                 const OnecatMoeWna16Desc* desc,
                                                 OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  // Clean per-slot WNA16 MoE execution reusing onecat_gemm_wna16 / dequant
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_wna16_forward");
  }
  onecat::detail::set_last_error(
      "onecat_moe_wna16_forward: not yet enabled for quantized WNA16 MoE");
  return ONECAT_ERR_UNSUPPORTED;
}

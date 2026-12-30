// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 MoE FP8 (Skinny QPN8 W13/W2/Prefill +
// Block128 Fused Forward/Prefill), FP16 GeGLU MoE & WNA16 (W4A16/W8A16
// AWQ/GPTQ SwiGLU/GeGLU) MoE Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <math.h>
#include <type_traits>

namespace onecat::sm75::moe_detail {
OnecatStatus launch_moe_skinny_fp8_prefill_tc(
    const OnecatMoeSkinnyPrefillDesc* desc, cudaStream_t cu_stream);
OnecatStatus launch_moe_wna16_prefill_tc_sm75(
    const OnecatMoeWna16Desc* desc, int32_t eff_g13, int32_t ng13,
    int32_t eff_g2, int32_t ng2, bool is_qpn, bool has_zp13, bool has_zp2,
    size_t w13_qw_stride, size_t w13_sc_stride, size_t w13_qz_stride,
    size_t w2_qw_stride, size_t w2_sc_stride, size_t w2_qz_stride,
    cudaStream_t cu_stream);
}  // namespace onecat::sm75::moe_detail

namespace {

using onecat::sm70::fp8_e4m3fn_to_f32_zero_nan;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::fp8x4_to_h2x2_unscaled;
using onecat::sm75::gelu_tanh_f32;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::mma_m16n8k8_f16_f32;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::resolve_device;
using onecat::sm75::silu_f32;
using onecat::sm75::warp_reduce_sum;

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
// Turing FP8-QPN8 Coalesced Warp Dot Helper (128-bit __ldcs streaming loads)
// Reads [E, N/8, K/64, 32] uint4 layout produced by onecat_moe_fp8_qpn8_prepack.
// Lane = g * 4 + t (g = 0..7 output row in 8-row tile, t = 0..3 K sub-lane).
// ============================================================================

static __device__ __forceinline__ float fp8_turing_warp_dot_k(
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

  auto step16 = [&](uint32_t word, int32_t ko) -> float {
    half2 h01, h23;
    fp8x4_linear_to_half2x2_unscaled(word, h01, h23);
    const half2 a01 = *reinterpret_cast<const half2*>(x_row + ko);
    const half2 a23 = *reinterpret_cast<const half2*>(x_row + ko + 8);
    const float2 f0 = __half22float2(__hmul2(h01, a01));
    const float2 f1 = __half22float2(__hmul2(h23, a23));
    return (f0.x + f0.y) + (f1.x + f1.y);
  };

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const uint4 qw = ld_global_cs_u4(wp + static_cast<size_t>(kt) * 32u);
    const int32_t k_base = kt << 6;
    const float sc =
        sc_is_f16 ? __half2float(__ldg(sc_expert +
                                       static_cast<size_t>(sc_n) * nb_k +
                                       (k_base / bk)))
                  : (__ldg(sc_f32_expert + static_cast<size_t>(sc_n) * nb_k +
                           (k_base / bk)) *
                     256.0f);
    const int32_t ko0 = k_base + t * 2;
    const float tile_acc = step16(qw.x, ko0) + step16(qw.y, ko0 + 16) +
                           step16(qw.z, ko0 + 32) + step16(qw.w, ko0 + 48);
    total = fmaf(tile_acc, sc, total);
  }

  total += __shfl_xor_sync(0xffffffffu, total, 1);
  total += __shfl_xor_sync(0xffffffffu, total, 2);
  (void)n_total;
  return total;
}

// ============================================================================
// 1. Skinny FP8 QPN8 W13 + SiLU-Mul (Native Turing mma.m16n8k8 + __ldcs)
//    Grid: (ceil(inter/8), max_groups), Block: 128 (4 warps split K)
// ============================================================================

__global__ __launch_bounds__(128, 4) void skinny_fp8_w13_silu_sm75_kernel(
    const half* __restrict__ x, const uint4* __restrict__ w13_qcodes,
    const half* __restrict__ w13_scales_f16, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    half* __restrict__ inter_slots, int32_t hidden_size, int32_t inter_size,
    int32_t top_k, int32_t max_groups, float swiglu_limit) {
  __shared__ float s_red[4][32][4];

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
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col0 = (nt << 3) + 2 * t;

  const int32_t n_full = 2 * inter_size;
  const int32_t k_tiles = hidden_size >> 6;
  const size_t exp_q_stride = static_cast<size_t>(n_full >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(n_full, 128);
  const int32_t sc_k = ceil_div(hidden_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;

  const uint4* w_exp = w13_qcodes + static_cast<size_t>(e) * exp_q_stride;
  const uint4* wg_base = w_exp + static_cast<size_t>(nt) * k_tiles * 32u + lane;
  const uint4* wu_base =
      w_exp + static_cast<size_t>(nt + n_tiles_inter) * k_tiles * 32u + lane;
  const half* s_exp = w13_scales_f16 + static_cast<size_t>(e) * exp_s_stride;
  const half* sg_row = s_exp + static_cast<size_t>((nt << 3) >> 7) * sc_k;
  const half* su_row =
      s_exp + static_cast<size_t>(((nt << 3) + inter_size) >> 7) * sc_k;

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 8) {
    const int32_t cnt = min(8, p_end - p0);
    const bool r0_ok = (g < cnt);
    const int32_t sl = r0_ok ? __ldg(perm + p0 + g) : 0;
    const half* a_row =
        x + static_cast<size_t>(r0_ok ? (sl / top_k) : 0) * hidden_size;

    float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
    uint4 qg_cur = (warp < k_tiles)
                       ? ld_global_cs_u4(wg_base + static_cast<size_t>(warp) * 32u)
                       : make_uint4(0u, 0u, 0u, 0u);
    for (int32_t kt = warp; kt < k_tiles; kt += 4) {
      const uint4 qu = ld_global_cs_u4(wu_base + static_cast<size_t>(kt) * 32u);
      const int32_t kb = kt >> 1;
      const float scg = __half2float(__ldg(sg_row + kb));
      const float scu = __half2float(__ldg(su_row + kb));
      const int32_t k_base = kt << 6;
      const uint4 qg_use = qg_cur;
      const int32_t kt_nxt = kt + 4;
      if (kt_nxt < k_tiles) {
        qg_cur = ld_global_cs_u4(wg_base + static_cast<size_t>(kt_nxt) * 32u);
      }

      float pg0 = 0.f, pg1 = 0.f, pu0 = 0.f, pu1 = 0.f;
      auto mma_step = [&](uint32_t gw, uint32_t uw, int32_t ks) {
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
                  : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8))
                  : 0u;
        uint32_t bg0, bg1, bu0, bu1;
        fp8x4_to_h2x2_unscaled(gw, bg0, bg1);
        fp8x4_to_h2x2_unscaled(uw, bu0, bu1);
        float t2 = 0.f, t3 = 0.f, ut2 = 0.f, ut3 = 0.f;
        mma_m16n8k8_pair_f16_f32(pg0, pg1, t2, t3, a0, 0u, a2, 0u, bg0, bg1);
        mma_m16n8k8_pair_f16_f32(pu0, pu1, ut2, ut3, a0, 0u, a2, 0u, bu0, bu1);
      };
      mma_step(qg_use.x, qu.x, k_base);
      mma_step(qg_use.y, qu.y, k_base + 16);
      mma_step(qg_use.z, qu.z, k_base + 32);
      mma_step(qg_use.w, qu.w, k_base + 48);

      g0 = fmaf(pg0, scg, g0);
      g1 = fmaf(pg1, scg, g1);
      u0 = fmaf(pu0, scu, u0);
      u1 = fmaf(pu1, scu, u1);
    }

    s_red[warp][lane][0] = g0;
    s_red[warp][lane][1] = g1;
    s_red[warp][lane][2] = u0;
    s_red[warp][lane][3] = u1;
    __syncthreads();
    if (warp == 0 && r0_ok) {
      const float vg0 = s_red[0][lane][0] + s_red[1][lane][0] +
                        s_red[2][lane][0] + s_red[3][lane][0];
      const float vg1 = s_red[0][lane][1] + s_red[1][lane][1] +
                        s_red[2][lane][1] + s_red[3][lane][1];
      const float vu0 = s_red[0][lane][2] + s_red[1][lane][2] +
                        s_red[2][lane][2] + s_red[3][lane][2];
      const float vu1 = s_red[0][lane][3] + s_red[1][lane][3] +
                        s_red[2][lane][3] + s_red[3][lane][3];
      const half h0 = __float2half(
          apply_moe_act(vg0, vu0, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
      const half h1 = __float2half(
          apply_moe_act(vg1, vu1, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
      *reinterpret_cast<half2*>(
          inter_slots + static_cast<size_t>(sl) * inter_size + col0) =
          __halves2half2(h0, h1);
    }
    if (p0 + 8 < p_end) __syncthreads();
  }
}

// ============================================================================
// 2. Skinny FP8 QPN8 W2 + Weighted Sum + Shared Expert (Zero-Atomic Turing TC)
// ============================================================================

__global__ __launch_bounds__(128, 4) void skinny_fp8_w2_tc_m8_sm75_kernel(
    const half* __restrict__ inter_slots, const uint4* __restrict__ w2_qcodes,
    const half* __restrict__ w2_scales_f16,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size, int32_t top_k,
    int32_t max_groups) {
  __shared__ float s_out[4][8][8];
  __shared__ float s_sg[8];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t k_tiles = inter_size >> 6;
  const size_t exp_q_stride =
      static_cast<size_t>(hidden_size >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(hidden_size, 128);
  const int32_t sc_k = ceil_div(inter_size, 128);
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
          const uint4 xv = __ldg(x4 + i);
          const uint4 wv = __ldg(gw4 + i);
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
        const uint4 qw = ld_global_cs_u4(w_base + static_cast<size_t>(kt) * 32u);
        const float sc = __half2float(__ldg(s_row + (kt >> 1)));
        const int32_t k_base = kt << 6;
        float q0 = 0.0f, q1 = 0.0f;
        auto mma_step = [&](uint32_t ww, int32_t ks) {
          const uint32_t a0 =
              r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
                    : 0u;
          const uint32_t a2 =
              r0_ok
                  ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8))
                  : 0u;
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(ww, b0, b1);
          float t2 = 0.f, t3 = 0.f;
          mma_m16n8k8_pair_f16_f32(q0, q1, t2, t3, a0, 0u, a2, 0u, b0, b1);
        };
        mma_step(qw.x, k_base);
        mma_step(qw.y, k_base + 16);
        mma_step(qw.z, k_base + 32);
        mma_step(qw.w, k_base + 48);
        acc0 = fmaf(q0, sc, acc0);
        acc1 = fmaf(q1, sc, acc1);
      }
      if (r0_ok) {
        s_out[warp][tok][2 * t] = fmaf(acc0, wt, s_out[warp][tok][2 * t]);
        s_out[warp][tok][2 * t + 1] =
            fmaf(acc1, wt, s_out[warp][tok][2 * t + 1]);
      }
    }
  }

  if (shared_act != nullptr && shared_down_w != nullptr) {
    const bool tok_ok = (g < num_tokens);
    const half* sa_row =
        shared_act + static_cast<size_t>(tok_ok ? g : 0) * inter_size;
    const half* sw_row =
        shared_down_w + static_cast<size_t>((nt << 3) + g) * inter_size;
    float sp0 = 0.0f, sp1 = 0.0f;
    for (int32_t ks = warp * 16; ks < inter_size; ks += 64) {
      const uint32_t a0 =
          tok_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + ks + t * 2))
                 : 0u;
      const uint32_t a2 =
          tok_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + ks + t * 2 + 8))
                 : 0u;
      const uint32_t b0 =
          __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2));
      const uint32_t b1 =
          __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2 + 8));
      float t2 = 0.f, t3 = 0.f;
      mma_m16n8k8_pair_f16_f32(sp0, sp1, t2, t3, a0, 0u, a2, 0u, b0, b1);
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
    *reinterpret_cast<half2*>(output + static_cast<size_t>(g) * hidden_size +
                              (nt << 3) + 2 * t) =
        __halves2half2(__float2half(v0), __float2half(v1));
  }
}

__global__ __launch_bounds__(128, 4) void skinny_fp8_w2_fused_sm75_kernel(
    const half* __restrict__ inter_slots, const uint4* __restrict__ w2_qcodes,
    const half* __restrict__ w2_scales_f16,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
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
        const half* inter_row =
            inter_slots + static_cast<size_t>(slot) * inter_size;
        const uint4* w_exp = w2_qcodes + static_cast<size_t>(e) * exp_q_stride;
        const half* s_exp =
            w2_scales_f16 + static_cast<size_t>(e) * exp_s_stride;
        float val;
        if ((inter_size & 63) == 0) {
          val = fp8_turing_warp_dot_k(w_exp, s_exp, inter_row, nt, hidden_size,
                                      inter_size, 128, 128, lane, true, nullptr);
        } else {
          const uint8_t* wb =
              reinterpret_cast<const uint8_t*>(w2_qcodes) +
              (static_cast<size_t>(e) * hidden_size + col) * inter_size;
          float d = 0.0f;
          for (int i = t; i < inter_size; i += 4) {
            const float sc = __half2float(__ldg(
                                 s_exp + static_cast<size_t>(col / 128) * sc_k +
                                 (i / 128))) *
                             (1.0f / 256.0f);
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
// ============================================================================

template <bool IS_QPN8, bool SC_F16>
__global__ __launch_bounds__(128, 4) void moe_fp8_w13_direct_sm75_kernel(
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
    const uint4* w_exp = static_cast<const uint4*>(w13_codes) +
                         static_cast<size_t>(e) * exp_q_stride;
    const half* s16 = SC_F16 ? (static_cast<const half*>(w13_scales) +
                                static_cast<size_t>(e) * exp_s_stride)
                             : nullptr;
    const float* s32 = SC_F16 ? nullptr
                              : (static_cast<const float*>(w13_scales) +
                                 static_cast<size_t>(e) * exp_s_stride);
    gv = fp8_turing_warp_dot_k(w_exp, s16, x_row, nt, n_full, hidden_size,
                               block_n, block_k, lane, SC_F16, s32);
    uv = fp8_turing_warp_dot_k(w_exp, s16, x_row, nt + (inter_size >> 3),
                               n_full, hidden_size, block_n, block_k, lane,
                               SC_F16, s32);
  } else {
    const uint8_t* w_base = static_cast<const uint8_t*>(w13_codes) +
                            static_cast<size_t>(e) * n_full * hidden_size;
    const uint8_t* wg = w_base + static_cast<size_t>(col) * hidden_size;
    const uint8_t* wu =
        w_base + static_cast<size_t>(col + inter_size) * hidden_size;
    const float* s32 = static_cast<const float*>(w13_scales) +
                       static_cast<size_t>(e) * exp_s_stride;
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
__global__ __launch_bounds__(128, 4) void moe_fp8_w2_direct_sm75_kernel(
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
      IS_QPN8
          ? (static_cast<size_t>(hidden_size >> 3) * (inter_size >> 6) * 32u)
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
      const uint4* w_exp = static_cast<const uint4*>(w2_codes) +
                           static_cast<size_t>(e) * exp_q_stride;
      const half* s16 = SC_F16 ? (static_cast<const half*>(w2_scales) +
                                  static_cast<size_t>(e) * exp_s_stride)
                               : nullptr;
      const float* s32 = SC_F16 ? nullptr
                                : (static_cast<const float*>(w2_scales) +
                                   static_cast<size_t>(e) * exp_s_stride);
      val = fp8_turing_warp_dot_k(w_exp, s16, ir, nt, hidden_size, inter_size,
                                  block_n, block_k, lane, SC_F16, s32);
    } else {
      const uint8_t* wr = static_cast<const uint8_t*>(w2_codes) +
                          static_cast<size_t>(e) * exp_q_stride +
                          static_cast<size_t>(col) * inter_size;
      const float* s32 = static_cast<const float*>(w2_scales) +
                         static_cast<size_t>(e) * exp_s_stride;
      const int32_t sn = col / block_n;
      for (int32_t j = t; j < inter_size; j += 4) {
        const float sc =
            __ldg(s32 + static_cast<size_t>(sn) * sc_k + (j / block_k));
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
    acc = fmaf(__half2float(__ldg(
                   shared_out + static_cast<size_t>(tok) * hidden_size + col)),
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
// 4. Dense FP16 GeGLU MoE (Vectorized __ldcs 128-bit streaming loads)
// ============================================================================

__global__ __launch_bounds__(128, 4) void moe_fp16_geglu_w13_sm75_kernel(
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
  const half* wb =
      w13 + static_cast<size_t>(e) * (2 * inter_size) * hidden_size;
  const half* wg = wb + static_cast<size_t>(col) * hidden_size;
  const half* wu = wb + static_cast<size_t>(col + inter_size) * hidden_size;

  float g = 0.0f, u = 0.0f;
  if ((hidden_size & 7) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wg) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wu) & 15u) == 0u) {
    const int32_t kv = hidden_size >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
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
    for (int32_t j = lane; j < hidden_size; j += 32) {
      const float xv = __half2float(__ldg(xr + j));
      g = fmaf(xv, __half2float(__ldg(wg + j)), g);
      u = fmaf(xv, __half2float(__ldg(wu + j)), u);
    }
  }
  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);
  if (lane == 0) {
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half(gelu_tanh_f32(g) * u);
  }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(128, 4) void moe_fp16_w2_sm75_kernel(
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
    if ((inter_size & 7) == 0 && (reinterpret_cast<uintptr_t>(ir) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
      const int32_t kv = inter_size >> 3;
      const uint4* i4 = reinterpret_cast<const uint4*>(ir);
      const uint4* w4 = reinterpret_cast<const uint4*>(wr);
      for (int32_t j = lane; j < kv; j += 32) {
        const uint4 iv = __ldg(i4 + j);
        const uint4 wv = ld_global_cs_u4(w4 + j);
        const half2* ih = reinterpret_cast<const half2*>(&iv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const float2 p0 = __half22float2(__hmul2(ih[0], wh[0]));
        const float2 p1 = __half22float2(__hmul2(ih[1], wh[1]));
        const float2 p2 = __half22float2(__hmul2(ih[2], wh[2]));
        const float2 p3 = __half22float2(__hmul2(ih[3], wh[3]));
        d += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
      }
    } else {
      for (int32_t j = lane; j < inter_size; j += 32) {
        d = fmaf(__half2float(__ldg(ir + j)), __half2float(__ldg(wr + j)), d);
      }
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

#include "kernels/moe/moe_wna16_sm75.cuh"

// Zero-malloc chunked launcher for direct FP8 MoE forward.
OnecatStatus launch_moe_fp8_fused_common(OnecatSession sess,
                                         const OnecatMoeFusedDesc* desc,
                                         bool out_fp32, OnecatStream stream) {
  if (!desc || !desc->hidden_states || !desc->w13_codes || !desc->w13_scales ||
      !desc->w2_codes || !desc->w2_scales || !desc->expert_ids ||
      !desc->expert_weights || !desc->output || desc->num_tokens < 0 ||
      desc->top_k <= 0 || desc->hidden_size <= 0 ||
      desc->intermediate_size <= 0) {
    onecat::detail::set_last_error("onecat_moe_fused_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  // These kernels read FP8 codes. Any other packing would be read as row-major
  // FP8 bytes, past the end of the 4-bit tensors.
  if (desc->layout != ONECAT_LAYOUT_ROW_MAJOR &&
      desc->layout != ONECAT_LAYOUT_FP8_BLOCK32 &&
      desc->layout != ONECAT_LAYOUT_FP8_QPN8) {
    onecat::detail::set_last_error(
        "onecat_moe_fused_forward: unsupported layout on SM75 (expected "
        "ROW_MAJOR, FP8_BLOCK32 or FP8_QPN8)");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t K = desc->top_k;
  const size_t bytes_per_tok = static_cast<size_t>(K) * I * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < bytes_per_tok) {
    onecat::detail::set_last_error(
        "onecat_moe_fused_forward: workspace required (zero-malloc policy)");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_fused_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
  const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
  const bool is_qpn8 = (desc->layout == ONECAT_LAYOUT_FP8_QPN8) &&
                       ((H & 63) == 0) && ((I & 63) == 0);
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(desc->num_tokens),
      desc->workspace_bytes / bytes_per_tok));
  half* inter_buf = static_cast<half*>(desc->workspace);
  const size_t out_elem_bytes = out_fp32 ? sizeof(float) : sizeof(half);

  for (int32_t m0 = 0; m0 < desc->num_tokens; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, desc->num_tokens - m0);
    const int32_t sc = mc * K;
    const half* x_c =
        static_cast<const half*>(desc->hidden_states) +
        static_cast<size_t>(m0) * H;
    const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * K;
    void* out_c = static_cast<uint8_t*>(desc->output) +
                  static_cast<size_t>(m0) * H * out_elem_bytes;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                   static_cast<unsigned>(sc));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(mc));

    if (is_qpn8) {
      moe_fp8_w13_direct_sm75_kernel<true, false><<<g13, 128, 0, cu_stream>>>(
          x_c, desc->w13_codes, desc->w13_scales, ids_c, inter_buf, mc, K, H, I,
          bn, bk, desc->swiglu_limit, desc->activation);
    } else {
      moe_fp8_w13_direct_sm75_kernel<false, false><<<g13, 128, 0, cu_stream>>>(
          x_c, desc->w13_codes, desc->w13_scales, ids_c, inter_buf, mc, K, H, I,
          bn, bk, desc->swiglu_limit, desc->activation);
    }
    OnecatStatus st = check_kernel_launch("moe_fp8_w13_direct_sm75");
    if (st != ONECAT_OK) return st;

    if (is_qpn8 && out_fp32) {
      moe_fp8_w2_direct_sm75_kernel<true, false, true>
          <<<g2, 128, 0, cu_stream>>>(
              inter_buf, desc->w2_codes, desc->w2_scales, ids_c, wts_c,
              desc->per_expert_scale, nullptr, nullptr, out_c, mc, K, H, I, bn,
              bk);
    } else if (is_qpn8) {
      moe_fp8_w2_direct_sm75_kernel<true, false, false>
          <<<g2, 128, 0, cu_stream>>>(
              inter_buf, desc->w2_codes, desc->w2_scales, ids_c, wts_c,
              desc->per_expert_scale, nullptr, nullptr, out_c, mc, K, H, I, bn,
              bk);
    } else if (out_fp32) {
      moe_fp8_w2_direct_sm75_kernel<false, false, true>
          <<<g2, 128, 0, cu_stream>>>(
              inter_buf, desc->w2_codes, desc->w2_scales, ids_c, wts_c,
              desc->per_expert_scale, nullptr, nullptr, out_c, mc, K, H, I, bn,
              bk);
    } else {
      moe_fp8_w2_direct_sm75_kernel<false, false, false>
          <<<g2, 128, 0, cu_stream>>>(
              inter_buf, desc->w2_codes, desc->w2_scales, ids_c, wts_c,
              desc->per_expert_scale, nullptr, nullptr, out_c, mc, K, H, I, bn,
              bk);
    }
    st = check_kernel_launch("moe_fp8_w2_direct_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

// ============================================================================
// Public C ABI Exports (10 symbols)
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
  skinny_fp8_w13_silu_sm75_kernel<<<grid, 128, 0,
                                    onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->x),
      static_cast<const uint4*>(desc->w13_qcodes),
      static_cast<const half*>(desc->w13_scales_f16), desc->perm, desc->gids,
      desc->goff, static_cast<half*>(desc->inter_slots), H, I, K, max_groups,
      desc->swiglu_limit);
  return check_kernel_launch("skinny_fp8_w13_silu_sm75");
}

// The W2 kernels of this backend sum deterministically with zero tile counters.
extern "C" size_t onecat_moe_skinny_w2_counter_bytes(int32_t, int32_t,
                                                     int32_t) {
  return 0u;
}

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
  if (desc->num_tokens <= 8 && (H % 8) == 0 && (I % 64) == 0) {
    skinny_fp8_w2_tc_m8_sm75_kernel<<<static_cast<unsigned>(H >> 3), 128, 0,
                                      onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->inter_slots),
        static_cast<const uint4*>(desc->w2_qcodes),
        static_cast<const half*>(desc->w2_scales_f16), desc->topk_weights,
        desc->perm, desc->gids, desc->goff,
        static_cast<const half*>(desc->hidden_x),
        static_cast<const half*>(desc->shared_act),
        static_cast<const half*>(desc->shared_down_w),
        static_cast<const half*>(desc->shared_gate_w),
        static_cast<half*>(desc->output), desc->num_tokens, H, I, K,
        max_groups);
    return check_kernel_launch("skinny_fp8_w2_tc_m8_sm75");
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(desc->num_tokens));
  skinny_fp8_w2_fused_sm75_kernel<<<grid, 128, 0,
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
  return check_kernel_launch("skinny_fp8_w2_fused_sm75");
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
      !desc->topk_weights || !desc->output || desc->num_tokens < 0 ||
      desc->top_k <= 0 || desc->hidden_size <= 0 || desc->inter_size <= 0) {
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
        onecat::sm75::moe_detail::launch_moe_skinny_fp8_prefill_tc(desc,
                                                                   cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->inter_size;
  const int32_t K = desc->top_k;
  const size_t bytes_per_tok = static_cast<size_t>(K) * I * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < bytes_per_tok) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_prefill: workspace required");
    return ONECAT_ERR_OOM;
  }
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(desc->num_tokens),
      desc->workspace_bytes / bytes_per_tok));
  half* inter_buf = static_cast<half*>(desc->workspace);

  for (int32_t m0 = 0; m0 < desc->num_tokens; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, desc->num_tokens - m0);
    const int32_t sc = mc * K;
    const half* x_c =
        static_cast<const half*>(desc->x) + static_cast<size_t>(m0) * H;
    const int32_t* ids_c = desc->topk_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->topk_weights + static_cast<size_t>(m0) * K;
    const half* sh_c =
        (desc->shared_out != nullptr)
            ? (static_cast<const half*>(desc->shared_out) +
               static_cast<size_t>(m0) * H)
            : nullptr;
    const half* shg_c =
        (desc->shared_gate_logits != nullptr)
            ? (static_cast<const half*>(desc->shared_gate_logits) + m0)
            : nullptr;
    half* out_c =
        static_cast<half*>(desc->output) + static_cast<size_t>(m0) * H;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                   static_cast<unsigned>(sc));
    moe_fp8_w13_direct_sm75_kernel<true, true><<<g13, 128, 0, cu_stream>>>(
        x_c, desc->w13_qcodes, desc->w13_scales_f16, ids_c, inter_buf, mc, K, H,
        I, 128, 128, desc->swiglu_limit, ONECAT_MOE_ACT_SWIGLU);
    OnecatStatus st = check_kernel_launch("skinny_fp8_prefill_w13_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g2(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(mc));
    moe_fp8_w2_direct_sm75_kernel<true, true, false><<<g2, 128, 0, cu_stream>>>(
        inter_buf, desc->w2_qcodes, desc->w2_scales_f16, ids_c, wts_c, nullptr,
        sh_c, shg_c, out_c, mc, K, H, I, 128, 128);
    st = check_kernel_launch("skinny_fp8_prefill_w2_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_fp16_geglu_forward(
    OnecatSession sess, const OnecatMoeDenseDesc* desc,
    const float* per_expert_scale, OnecatStream stream) {
  if (!desc || !desc->hidden_states || !desc->w13_weight || !desc->w2_weight ||
      !desc->expert_ids || !desc->expert_weights || !desc->output ||
      desc->num_tokens < 0 || desc->top_k <= 0 || desc->hidden_size <= 0 ||
      desc->intermediate_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t K = desc->top_k;
  const size_t bytes_per_tok = static_cast<size_t>(K) * I * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < bytes_per_tok) {
    onecat::detail::set_last_error(
        "onecat_moe_fp16_geglu_forward: workspace required");
    return ONECAT_ERR_OOM;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_fp16_geglu_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(desc->num_tokens),
      desc->workspace_bytes / bytes_per_tok));
  half* inter_buf = static_cast<half*>(desc->workspace);
  const size_t out_elem_bytes = desc->out_fp32 ? sizeof(float) : sizeof(half);

  for (int32_t m0 = 0; m0 < desc->num_tokens; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, desc->num_tokens - m0);
    const int32_t sc = mc * K;
    const half* x_c =
        static_cast<const half*>(desc->hidden_states) +
        static_cast<size_t>(m0) * H;
    const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * K;
    void* out_c = static_cast<uint8_t*>(desc->output) +
                  static_cast<size_t>(m0) * H * out_elem_bytes;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, 4)),
                   static_cast<unsigned>(sc));
    moe_fp16_geglu_w13_sm75_kernel<<<g13, 128, 0, cu_stream>>>(
        x_c, static_cast<const half*>(desc->w13_weight), ids_c, inter_buf, mc,
        K, H, I);
    OnecatStatus st = check_kernel_launch("moe_fp16_geglu_w13_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g2(static_cast<unsigned>(ceil_div(H, 4)),
                  static_cast<unsigned>(mc));
    if (desc->out_fp32) {
      moe_fp16_w2_sm75_kernel<true><<<g2, 128, 0, cu_stream>>>(
          inter_buf, static_cast<const half*>(desc->w2_weight), ids_c, wts_c,
          per_expert_scale, out_c, mc, K, H, I);
    } else {
      moe_fp16_w2_sm75_kernel<false><<<g2, 128, 0, cu_stream>>>(
          inter_buf, static_cast<const half*>(desc->w2_weight), ids_c, wts_c,
          per_expert_scale, out_c, mc, K, H, I);
    }
    st = check_kernel_launch("moe_fp16_w2_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_wna16_forward(OnecatSession sess,
                                                 const OnecatMoeWna16Desc* desc,
                                                 OnecatStream stream) {
  return launch_moe_wna16_forward_sm75(sess, desc, stream);
}

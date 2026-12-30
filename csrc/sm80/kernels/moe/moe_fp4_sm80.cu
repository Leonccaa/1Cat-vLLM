// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 NVFP4 & MXFP4 MoE (Prepack, Skinny W13/W2,
// Grouped NVFP4, DeepSeek-V4.1 MXFP4 & Mistral 5 Latent Clamped-ReLU^2 MoE).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::moe_detail {
OnecatStatus launch_moe_mxfp4_latent_prefill_tc(
    const OnecatMoeMxfp4LatentDesc* desc, const int32_t* ids, const float* wts,
    cudaStream_t cu_stream);
OnecatStatus launch_moe_nvfp4_grouped_prefill_tc(
    const OnecatMoeNvfp4GroupedDesc* desc, cudaStream_t cu_stream);
OnecatStatus launch_moe_mxfp4_swiglu_prefill_tc(
    const OnecatMoeMxfp4ForwardDesc* desc, cudaStream_t cu_stream);
OnecatStatus launch_build_csr_plan_sm80(const int32_t* expert_ids,
                                        int32_t* perm, int32_t* gids,
                                        int32_t* goff, int32_t num_tokens,
                                        int32_t num_experts, int32_t top_k,
                                        cudaStream_t cu_stream);
// Workspace with which the tiled prefill runs `num_tokens` tokens in one chunk.
size_t nvfp4_grouped_tiled_bytes(int32_t num_tokens, int32_t num_experts, int32_t top_k,
                                 int32_t hidden_size, int32_t intermediate_size);
}  // namespace onecat::sm80::moe_detail

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::nvfp4_detail::load_u2_unaligned;

// Bytes of the single pass of the NVFP4 grouped forward: the plan arrays, the W13 output and the
// W2 slots. The forward and onecat_moe_nvfp4_grouped_workspace_bytes read them from here.
struct SinglePassLayout {
  size_t perm, gids, goff, inter, slots;
};

SinglePassLayout single_pass_layout(int32_t S, int32_t max_groups, int32_t H, int32_t I) {
  return {align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u),
          align_up_size(static_cast<size_t>(max_groups) * sizeof(int32_t), 256u),
          align_up_size(static_cast<size_t>(max_groups + 1) * sizeof(int32_t), 256u),
          align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u),
          static_cast<size_t>(S) * H * sizeof(half)};
}

static __device__ __forceinline__ uint32_t pack_qpn2_word(uint32_t raw_w) {
  const uint32_t n0 = (raw_w >> 0) & 0x0Fu;
  const uint32_t n1 = (raw_w >> 4) & 0x0Fu;
  const uint32_t n2 = (raw_w >> 8) & 0x0Fu;
  const uint32_t n3 = (raw_w >> 12) & 0x0Fu;
  const uint32_t n4 = (raw_w >> 16) & 0x0Fu;
  const uint32_t n5 = (raw_w >> 20) & 0x0Fu;
  const uint32_t n6 = (raw_w >> 24) & 0x0Fu;
  const uint32_t n7 = (raw_w >> 28) & 0x0Fu;
  return n0 | (n2 << 4) | (n4 << 8) | (n6 << 12) | (n1 << 16) | (n3 << 20) |
         (n5 << 24) | (n7 << 28);
}

static __device__ __forceinline__ float ue8m0_to_f32(uint8_t e8m0) {
  if (e8m0 == 0u) return 0.0f;
  const uint32_t bits = static_cast<uint32_t>(e8m0) << 23;
  return __uint_as_float(bits);
}

static __device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

static __device__ __forceinline__ float clamped_relu2_f32(float x,
                                                          float limit) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

static __device__ __forceinline__ float apply_gated_act(
    float g, float u, float swiglu_limit, OnecatMoeActivation act) {
  if (act == ONECAT_MOE_ACT_GEGLU) return gelu_tanh_f32(g) * u;
  if (swiglu_limit > 0.0f) {
    if (g > swiglu_limit) g = swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (u < -swiglu_limit) u = -swiglu_limit;
  }
  return silu_f32(g) * u;
}

// Fast 16-element dot product for QPN2 E2M1 nibbles (MXFP4 UE8M0 or NVFP4 FP8)
static __device__ __forceinline__ float dot16_qpn2_e2m1_unscaled(
    uint2 q, const uint4* __restrict__ ap) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpM = 0x0E000E00u;
  const uint4 a01 = __ldg(ap);
  const uint4 a23 = __ldg(ap + 1);
  auto sub8 = [](uint32_t w, uint4 av) -> float {
    const uint32_t v0 = ((w << 12) & kSign) | ((w << 9) & kExpM);
    const uint32_t v1 = ((w << 8) & kSign) | ((w << 5) & kExpM);
    const uint32_t v2 = ((w << 4) & kSign) | ((w << 1) & kExpM);
    const uint32_t v3 = (w & kSign) | ((w >> 3) & kExpM);
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&v0));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&v1));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&v2));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&v3));
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
    return fmaf(w0.x, x0.x,
                fmaf(w0.y, x0.y,
                     fmaf(w1.x, x1.x,
                          fmaf(w1.y, x1.y,
                               fmaf(w2.x, x2.x,
                                    fmaf(w2.y, x2.y,
                                         fmaf(w3.x, x3.x, w3.y * x3.y)))))));
  };
  return sub8(q.x, a01) + sub8(q.y, a23);
}

static __device__ __forceinline__ float dot16_qpn2_nvfp4(
    uint2 q, uint8_t sc_fp8, const uint4* __restrict__ ap) {
  const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sc_fp8);
  half2 w0, w1, w2, w3;
  const uint4 a01 = __ldg(ap);
  dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
  half2 p = __hmul2(w0, *reinterpret_cast<const half2*>(&a01.x));
  p = __hfma2(w1, *reinterpret_cast<const half2*>(&a01.y), p);
  p = __hfma2(w2, *reinterpret_cast<const half2*>(&a01.z), p);
  p = __hfma2(w3, *reinterpret_cast<const half2*>(&a01.w), p);
  const uint4 a23 = __ldg(ap + 1);
  dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
  p = __hfma2(w0, *reinterpret_cast<const half2*>(&a23.x), p);
  p = __hfma2(w1, *reinterpret_cast<const half2*>(&a23.y), p);
  p = __hfma2(w2, *reinterpret_cast<const half2*>(&a23.z), p);
  p = __hfma2(w3, *reinterpret_cast<const half2*>(&a23.w), p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
}

static __device__ __forceinline__ float dot16_raw_e2m1(
    uint2 raw8, const uint4* __restrict__ ap) {
  constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const half* ah = reinterpret_cast<const half*>(ap);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t nib = (raw8.x >> (i * 4)) & 0xFu;
    const float w = (nib & 8u) ? -kLut[nib & 7u] : kLut[nib & 7u];
    s = fmaf(w, __half2float(__ldg(ah + i)), s);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t nib = (raw8.y >> (i * 4)) & 0xFu;
    const float w = (nib & 8u) ? -kLut[nib & 7u] : kLut[nib & 7u];
    s = fmaf(w, __half2float(__ldg(ah + i + 8)), s);
  }
  return s;
}

// ============================================================================
// 1. Prepack Kernels: NVFP4 -> QPN2 & MXFP4 -> QPN2 (256B/warp coalesced!)
// ============================================================================

__global__ __launch_bounds__(256, 4) void moe_nvfp4_prepack_sm80_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint2* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales, int32_t num_experts, int32_t n_rows,
    int32_t k_cols) {
  const int32_t groups16 = k_cols >> 4;
  const int32_t n_tiles = n_rows >> 5;
  const size_t exp_total = static_cast<size_t>(n_tiles) * groups16 * 32u;
  const size_t total = static_cast<size_t>(num_experts) * exp_total;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t lane = static_cast<int32_t>(idx & 31u);
    const size_t outer = idx >> 5;
    const int32_t g = static_cast<int32_t>(outer % groups16);
    const size_t rem = outer / groups16;
    const int32_t nt = static_cast<int32_t>(rem % n_tiles);
    const int32_t e = static_cast<int32_t>(rem / n_tiles);
    const int32_t col = nt * 32 + qpn2_col_from_lane(lane);
    const size_t src_row = static_cast<size_t>(e) * n_rows + col;
    const uint2 raw8 =
        load_u2_unaligned(raw_codes + (src_row * groups16 + g) * 8u);
    dst_codes[idx] = make_uint2(pack_qpn2_word(raw8.x), pack_qpn2_word(raw8.y));
    dst_scales[idx] = raw_scales[src_row * groups16 + g];
  }
}

__global__ __launch_bounds__(256, 4) void moe_mxfp4_prepack_expert_sm80_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint2* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales, int32_t n_rows, int32_t k_cols) {
  const int32_t groups16 = k_cols >> 4;
  const int32_t groups32 = k_cols >> 5;
  const int32_t n_tiles = n_rows >> 5;
  const size_t total_c = static_cast<size_t>(n_tiles) * groups16 * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_c; idx += stride) {
    const int32_t lane = static_cast<int32_t>(idx & 31u);
    const size_t outer = idx >> 5;
    const int32_t g16 = static_cast<int32_t>(outer % groups16);
    const int32_t nt = static_cast<int32_t>(outer / groups16);
    const int32_t col = nt * 32 + qpn2_col_from_lane(lane);
    const uint2 raw8 = load_u2_unaligned(
        raw_codes + (static_cast<size_t>(col) * groups16 + g16) * 8u);
    dst_codes[idx] = make_uint2(pack_qpn2_word(raw8.x), pack_qpn2_word(raw8.y));
    if ((g16 & 1) == 0) {
      const int32_t g32 = g16 >> 1;
      dst_scales[(static_cast<size_t>(nt) * groups32 + g32) * 32u + lane] =
          raw_scales[static_cast<size_t>(col) * groups32 + g32];
    }
  }
}

__global__ void fill_ones_f32_kernel(float* dst, int32_t count) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = 1.0f;
}

// ============================================================================
// 2. Unified QPN2 MoE W13 / W2 Kernels (Supports BOTH MXFP4 & NVFP4!)
//    4 warps (128 threads) per CTA -> 1 32-col tile per CTA, Split-K across
//    4 warps for full GDDR6X bandwidth on NVIDIA A100!
// ============================================================================

template <bool IS_MXFP4, bool IS_RAW>
__global__ __launch_bounds__(128, 4) void moe_fp4_w13_direct_sm80_kernel(
    const half* __restrict__ hidden_states, const void* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float gscale_host,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size, int32_t inter_size,
    float swiglu_limit, OnecatMoeActivation act) {
  constexpr int kWarps = 4;
  __shared__ float s_g[kWarps][32];
  __shared__ float s_u[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= num_tokens * top_k) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + (IS_RAW ? lane : qpn2_col_from_lane(lane));
  const bool col_ok = (col < inter_size);

  const int32_t tok = slot / top_k;
  const int32_t e = __ldg(expert_ids + slot);
  const float gs = (w13_gscales != nullptr) ? __ldg(w13_gscales + e) : gscale_host;
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t g32_cnt = hidden_size >> 5;
  const int32_t n_full = 2 * inter_size;
  const uint4* a_row = reinterpret_cast<const uint4*>(
      hidden_states + static_cast<size_t>(tok) * hidden_size);

  float acc_g = 0.0f, acc_u = 0.0f;
  if constexpr (IS_RAW) {
    const uint8_t* ec = static_cast<const uint8_t*>(w13_codes) +
                        static_cast<size_t>(e) * n_full * (hidden_size >> 1);
    const uint8_t* es = w13_scales +
                        static_cast<size_t>(e) * n_full * g16_cnt;
    for (int32_t g = warp; col_ok && g < g16_cnt; g += kWarps) {
      const uint2 qg = load_u2_unaligned(
          ec + (static_cast<size_t>(col) * g16_cnt + g) * 8u);
      const uint2 qu = load_u2_unaligned(
          ec + (static_cast<size_t>(col + inter_size) * g16_cnt + g) * 8u);
      const float sg = fp8_e4m3_to_f32(__ldg(es + static_cast<size_t>(col) * g16_cnt + g));
      const float su = fp8_e4m3_to_f32(
          __ldg(es + static_cast<size_t>(col + inter_size) * g16_cnt + g));
      acc_g = fmaf(dot16_raw_e2m1(qg, a_row + g * 2), sg, acc_g);
      acc_u = fmaf(dot16_raw_e2m1(qu, a_row + g * 2), su, acc_u);
    }
  } else {
    const int32_t n_tiles_full = n_full >> 5;
    const int32_t n_tiles_inter = inter_size >> 5;
    const size_t exp_c_stride =
        static_cast<size_t>(n_tiles_full) * g16_cnt * 32u;
    const size_t exp_s_stride =
        static_cast<size_t>(n_tiles_full) * (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u;
    const uint2* ec = static_cast<const uint2*>(w13_codes) +
                      static_cast<size_t>(e) * exp_c_stride;
    const uint8_t* es = w13_scales + static_cast<size_t>(e) * exp_s_stride;
    const size_t tg_c = static_cast<size_t>(tile) * g16_cnt * 32u + lane;
    const size_t tu_c =
        static_cast<size_t>(tile + n_tiles_inter) * g16_cnt * 32u + lane;
    const size_t tg_s =
        static_cast<size_t>(tile) * (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u + lane;
    const size_t tu_s = static_cast<size_t>(tile + n_tiles_inter) *
                            (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
                        lane;

    for (int32_t g = warp; col_ok && g < g16_cnt; g += kWarps) {
      const uint2 qg = __ldcs(ec + tg_c + static_cast<size_t>(g) * 32u);
      const uint2 qu = __ldcs(ec + tu_c + static_cast<size_t>(g) * 32u);
      if constexpr (IS_MXFP4) {
        const size_t soff = static_cast<size_t>(g >> 1) * 32u;
        const float sg = ue8m0_to_f32(__ldg(es + tg_s + soff));
        const float su = ue8m0_to_f32(__ldg(es + tu_s + soff));
        acc_g = fmaf(dot16_qpn2_e2m1_unscaled(qg, a_row + g * 2), sg, acc_g);
        acc_u = fmaf(dot16_qpn2_e2m1_unscaled(qu, a_row + g * 2), su, acc_u);
      } else {
        const uint8_t sg = __ldg(es + tg_s + static_cast<size_t>(g) * 32u);
        const uint8_t su = __ldg(es + tu_s + static_cast<size_t>(g) * 32u);
        acc_g += dot16_qpn2_nvfp4(qg, sg, a_row + g * 2);
        acc_u += dot16_qpn2_nvfp4(qu, su, a_row + g * 2);
      }
    }
  }

  s_g[warp][lane] = acc_g;
  s_u[warp][lane] = acc_u;
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float mult =
        IS_RAW ? gs : (IS_MXFP4 ? (gs * 16384.0f) : (gs * 128.0f));
    const float gv =
        (s_g[0][lane] + s_g[1][lane] + s_g[2][lane] + s_g[3][lane]) * mult;
    const float uv =
        (s_u[0][lane] + s_u[1][lane] + s_u[2][lane] + s_u[3][lane]) * mult;
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half(apply_gated_act(gv, uv, swiglu_limit, act));
  }
}

template <bool IS_MXFP4, bool IS_RAW, bool OUT_FP32>
__global__ __launch_bounds__(128, 4) void moe_fp4_w2_direct_sm80_kernel(
    const half* __restrict__ inter_slots, const void* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_gscales,
    float gscale_host, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, void* __restrict__ output,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + (IS_RAW ? lane : qpn2_col_from_lane(lane));
  const bool col_ok = (col < hidden_size);

  const int32_t g16_cnt = inter_size >> 4;
  const int32_t g32_cnt = inter_size >> 5;
  const int32_t n_tiles = hidden_size >> 5;
  const size_t exp_c_stride =
      IS_RAW ? (static_cast<size_t>(hidden_size) * (inter_size >> 1))
             : (static_cast<size_t>(n_tiles) * g16_cnt * 32u);
  const size_t exp_s_stride =
      IS_RAW ? (static_cast<size_t>(hidden_size) * g16_cnt)
             : (static_cast<size_t>(n_tiles) * (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u);

  float total = 0.0f;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const int32_t slot = tok * top_k + ki;
    const int32_t e = __ldg(expert_ids + slot);
    float wt = __ldg(expert_weights + slot);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const float gs =
        (w2_gscales != nullptr) ? __ldg(w2_gscales + e) : gscale_host;
    const uint4* ir = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(slot) * inter_size);

    float acc = 0.0f;
    if constexpr (IS_RAW) {
      const uint8_t* ec = static_cast<const uint8_t*>(w2_codes) +
                          static_cast<size_t>(e) * exp_c_stride;
      const uint8_t* es = w2_scales + static_cast<size_t>(e) * exp_s_stride;
      for (int32_t g = warp; col_ok && g < g16_cnt; g += kWarps) {
        const uint2 q = load_u2_unaligned(
            ec + (static_cast<size_t>(col) * g16_cnt + g) * 8u);
        const float sc =
            fp8_e4m3_to_f32(__ldg(es + static_cast<size_t>(col) * g16_cnt + g));
        acc = fmaf(dot16_raw_e2m1(q, ir + g * 2), sc, acc);
      }
    } else {
      const uint2* ec = static_cast<const uint2*>(w2_codes) +
                        static_cast<size_t>(e) * exp_c_stride +
                        static_cast<size_t>(tile) * g16_cnt * 32u + lane;
      const uint8_t* es =
          w2_scales + static_cast<size_t>(e) * exp_s_stride +
          static_cast<size_t>(tile) * (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
          lane;
      for (int32_t g = warp; col_ok && g < g16_cnt; g += kWarps) {
        const uint2 q = __ldcs(ec + static_cast<size_t>(g) * 32u);
        if constexpr (IS_MXFP4) {
          const float sc = ue8m0_to_f32(__ldg(es + static_cast<size_t>(g >> 1) * 32u));
          acc = fmaf(dot16_qpn2_e2m1_unscaled(q, ir + g * 2), sc, acc);
        } else {
          const uint8_t sc = __ldg(es + static_cast<size_t>(g) * 32u);
          acc += dot16_qpn2_nvfp4(q, sc, ir + g * 2);
        }
      }
    }
    const float mult =
        IS_RAW ? gs : (IS_MXFP4 ? (gs * 16384.0f) : (gs * 128.0f));
    total = fmaf(acc * mult, wt, total);
  }

  s_acc[warp][lane] = total;
  __syncthreads();
  if (warp == 0 && col_ok) {
    float val = s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane];
    if (shared_out != nullptr) {
      float sg = 1.0f;
      if (shared_gate_logits != nullptr) {
        sg = 1.0f / (1.0f + __expf(-__half2float(__ldg(shared_gate_logits + tok))));
      }
      val = fmaf(
          __half2float(__ldg(shared_out + static_cast<size_t>(tok) * hidden_size + col)),
          sg, val);
    }
    const size_t out_idx = static_cast<size_t>(tok) * hidden_size + col;
    if constexpr (OUT_FP32) {
      static_cast<float*>(output)[out_idx] = val;
    } else {
      static_cast<half*>(output)[out_idx] = __float2half(val);
    }
  }
}

#include "kernels/moe/moe_fp4_latent_sm80.cuh"
#include "kernels/moe/moe_fp4_skinny_sm80.cuh"

// ============================================================================
// 4. Skinny NVFP4 CSR-Planned W13 & W2 Kernels
// ============================================================================

__global__ __launch_bounds__(128, 4) void skinny_nvfp4_w13_sm80_kernel(
    const half* __restrict__ x, const uint2* __restrict__ w13_qcodes,
    const uint8_t* __restrict__ w13_qscales,
    const float* __restrict__ w13_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ inter_slots,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t max_groups,
    float swiglu_limit) {
  constexpr int kWarps = 4;
  __shared__ float s_g[kWarps][32];
  __shared__ float s_u[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t e = __ldg(gids + grp);
  const float gs =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + e) : gscale_host;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t n_tiles_inter = inter_size >> 5;
  const size_t exp_stride =
      static_cast<size_t>(2 * n_tiles_inter) * g16_cnt * 32u;
  const uint2* ec = w13_qcodes + static_cast<size_t>(e) * exp_stride;
  const uint8_t* es = w13_qscales + static_cast<size_t>(e) * exp_stride;
  const size_t tg = static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const size_t tu =
      static_cast<size_t>(tile + n_tiles_inter) * g16_cnt * 32u + lane;

  for (int32_t p = p_beg; p < p_end; ++p) {
    const int32_t slot = __ldg(perm + p);
    const int32_t tok = slot / top_k;
    const uint4* a_row = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(tok) * hidden_size);
    float ag = 0.0f, au = 0.0f;
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const size_t goff_e = static_cast<size_t>(g) * 32u;
      ag += dot16_qpn2_nvfp4(__ldcs(ec + tg + goff_e), __ldg(es + tg + goff_e),
                             a_row + g * 2);
      au += dot16_qpn2_nvfp4(__ldcs(ec + tu + goff_e), __ldg(es + tu + goff_e),
                             a_row + g * 2);
    }
    s_g[warp][lane] = ag;
    s_u[warp][lane] = au;
    __syncthreads();
    if (warp == 0) {
      const float mult = gs * 128.0f;
      const float gv =
          (s_g[0][lane] + s_g[1][lane] + s_g[2][lane] + s_g[3][lane]) * mult;
      const float uv =
          (s_u[0][lane] + s_u[1][lane] + s_u[2][lane] + s_u[3][lane]) * mult;
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half(apply_gated_act(gv, uv, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(128, 4) void skinny_nvfp4_w2_sm80_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales, const float* __restrict__ w2_gscales,
    float gscale_host, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const half* __restrict__ hidden_x,
    const half* __restrict__ shared_act, const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size, int32_t top_k,
    int32_t max_groups) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens) return;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const bool col_ok = (col < hidden_size);

  const int32_t g16_cnt = inter_size >> 4;
  const int32_t n_tiles = hidden_size >> 5;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * g16_cnt * 32u;
  const int32_t slot_beg = tok * top_k;
  const int32_t slot_end = slot_beg + top_k;

  float total = 0.0f;
  for (int32_t grp = 0; grp < max_groups; ++grp) {
    const int32_t p_beg = __ldg(goff + grp);
    const int32_t p_end = __ldg(goff + grp + 1);
    if (p_beg >= p_end) continue;
    for (int32_t p = p_beg; p < p_end; ++p) {
      const int32_t slot = __ldg(perm + p);
      if (slot >= slot_beg && slot < slot_end) {
        const int32_t e = __ldg(gids + grp);
        const float wt = __ldg(topk_weights + slot);
        const float gs =
            (w2_gscales != nullptr) ? __ldg(w2_gscales + e) : gscale_host;
        const uint4* ir = reinterpret_cast<const uint4*>(
            inter_slots + static_cast<size_t>(slot) * inter_size);
        const uint2* ec = w2_qcodes + static_cast<size_t>(e) * exp_stride +
                          static_cast<size_t>(tile) * g16_cnt * 32u + lane;
        const uint8_t* es = w2_qscales + static_cast<size_t>(e) * exp_stride +
                            static_cast<size_t>(tile) * g16_cnt * 32u + lane;
        float acc = 0.0f;
        for (int32_t g = warp; col_ok && g < g16_cnt; g += kWarps) {
          acc += dot16_qpn2_nvfp4(__ldcs(ec + static_cast<size_t>(g) * 32u),
                                  __ldg(es + static_cast<size_t>(g) * 32u),
                                  ir + g * 2);
        }
        total = fmaf(acc * (gs * 128.0f), wt, total);
      }
    }
  }

  s_acc[warp][lane] = total;
  __syncthreads();
  if (warp == 0 && col_ok) {
    float val = s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane];
    if (shared_act != nullptr && shared_down_w != nullptr) {
      float sg = 1.0f;
      if (hidden_x != nullptr && shared_gate_w != nullptr) {
        const half* xr = hidden_x + static_cast<size_t>(tok) * hidden_size;
        float gd = 0.0f;
        for (int i = lane; i < hidden_size; i += 32) {
          gd = fmaf(__half2float(__ldg(xr + i)),
                    __half2float(__ldg(shared_gate_w + i)), gd);
        }
        sg = 1.0f / (1.0f + __expf(-warp_reduce_sum(gd)));
      }
      const half* sa = shared_act + static_cast<size_t>(tok) * inter_size;
      const half* sdw = shared_down_w + static_cast<size_t>(col) * inter_size;
      float sd = 0.0f;
      for (int i = 0; i < inter_size; ++i) {
        sd = fmaf(__half2float(__ldg(sa + i)), __half2float(__ldg(sdw + i)), sd);
      }
      val = fmaf(sd, sg, val);
    }
    output[static_cast<size_t>(tok) * hidden_size + col] = __float2half(val);
  }
}

__global__ void add_fp16_to_fp32_kernel(const half* __restrict__ src,
                                        float* __restrict__ dst,
                                        int32_t count) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] += __half2float(src[i]);
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" OnecatStatus onecat_moe_nvfp4_qpn_prepack(
    const OnecatMoeNvfp4PrepackDesc* desc, OnecatStream stream) {
  if (!desc || !desc->raw_codes || !desc->raw_scales || !desc->dst_qcodes ||
      !desc->dst_qscales || desc->num_experts <= 0 || desc->n_rows <= 0 ||
      desc->k_cols <= 0 || (desc->n_rows % 32) != 0 ||
      (desc->k_cols % 16) != 0) {
    onecat::detail::set_last_error("onecat_moe_nvfp4_qpn_prepack: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!onecat::detail::nvfp4_scales_are_fp8(desc->scale_format,
                                            "onecat_moe_nvfp4_qpn_prepack")) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_nvfp4_qpn_prepack");
  }
  const size_t total = static_cast<size_t>(desc->num_experts) *
                       (desc->n_rows >> 5) * (desc->k_cols >> 4) * 32u;
  const unsigned blocks =
      static_cast<unsigned>(std::min<size_t>((total + 255u) / 256u, 65535u));
  moe_nvfp4_prepack_sm80_kernel<<<blocks, 256, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint8_t*>(desc->raw_codes),
      static_cast<const uint8_t*>(desc->raw_scales),
      static_cast<uint2*>(desc->dst_qcodes),
      static_cast<uint8_t*>(desc->dst_qscales), desc->num_experts, desc->n_rows,
      desc->k_cols);
  return check_kernel_launch("moe_nvfp4_prepack_sm80");
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_prepack(
    OnecatSession sess, const OnecatMoeMxfp4PrepackDesc* desc,
    OnecatStream stream) {
  if (!desc || !desc->codes_inout || !desc->scales_inout ||
      !desc->gscales_out || !desc->workspace || desc->num_experts <= 0 ||
      desc->n_rows <= 0 || desc->k_cols <= 0 || (desc->n_rows % 32) != 0 ||
      (desc->k_cols % 32) != 0) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_qpn_prepack: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t exp_c_bytes =
      static_cast<size_t>(desc->n_rows) * (desc->k_cols >> 1);
  const size_t exp_s_bytes =
      static_cast<size_t>(desc->n_rows) * (desc->k_cols >> 5);
  const size_t c_aligned = align_up_size(exp_c_bytes, 256u);
  if (desc->workspace_bytes < c_aligned + exp_s_bytes) {
    return ONECAT_ERR_OOM;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_mxfp4_qpn_prepack");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* tmp_c = static_cast<uint8_t*>(desc->workspace);
  auto* tmp_s = tmp_c + c_aligned;
  auto* codes_base = static_cast<uint8_t*>(desc->codes_inout);
  auto* scales_base = static_cast<uint8_t*>(desc->scales_inout);

  const size_t total_c = static_cast<size_t>(desc->n_rows >> 5) *
                         (desc->k_cols >> 4) * 32u;
  const unsigned blocks =
      static_cast<unsigned>(std::min<size_t>((total_c + 255u) / 256u, 65535u));

  for (int32_t e = 0; e < desc->num_experts; ++e) {
    uint8_t* ec = codes_base + static_cast<size_t>(e) * exp_c_bytes;
    uint8_t* es = scales_base + static_cast<size_t>(e) * exp_s_bytes;
    moe_mxfp4_prepack_expert_sm80_kernel<<<blocks, 256, 0, cu_stream>>>(
        ec, es, reinterpret_cast<uint2*>(tmp_c), tmp_s, desc->n_rows,
        desc->k_cols);
    cudaError_t ce =
        cudaMemcpyAsync(ec, tmp_c, exp_c_bytes, cudaMemcpyDeviceToDevice, cu_stream);
    if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "mxfp4_cp_c");
    ce = cudaMemcpyAsync(es, tmp_s, exp_s_bytes, cudaMemcpyDeviceToDevice, cu_stream);
    if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "mxfp4_cp_s");
  }
  fill_ones_f32_kernel<<<
      static_cast<unsigned>(ceil_div(desc->num_experts, 256)), 256, 0,
      cu_stream>>>(desc->gscales_out, desc->num_experts);
  return check_kernel_launch("moe_mxfp4_prepack_sm80");
}

extern "C" OnecatStatus onecat_moe_skinny_nvfp4_w13_swiglu(
    const OnecatMoeSkinnyNvfp4W13Desc* desc, OnecatStream stream) {
  if (!desc || !desc->x || !desc->w13_qcodes || !desc->w13_qscales ||
      !desc->perm || !desc->gids || !desc->goff || !desc->inter_slots ||
      desc->num_tokens < 0 ||
      !onecat::detail::nvfp4_scales_are_fp8(desc->scale_format,
                                            "onecat_moe_skinny_nvfp4_w13_swiglu")) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t S = desc->num_tokens * desc->top_k;
  const int32_t max_groups =
      (desc->num_experts > 0 && desc->num_experts < S) ? desc->num_experts : S;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "skinny_nvfp4_w13");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned>(desc->inter_size >> 5),
                  static_cast<unsigned>(max_groups));
  if (desc->num_tokens == 1 && (desc->hidden_size % 128) == 0) {
    skinny_nvfp4_w13_m1_sm80_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const uint2*>(desc->w13_qcodes),
        static_cast<const uint8_t*>(desc->w13_qscales), desc->w13_gscales,
        desc->w13_global_scale_host, desc->perm, desc->gids, desc->goff,
        static_cast<half*>(desc->inter_slots), desc->hidden_size,
        desc->inter_size, desc->top_k, max_groups, desc->swiglu_limit,
        ONECAT_MOE_ACT_SWIGLU);
  } else if ((desc->hidden_size % 64) == 0) {
    skinny_nvfp4_w13_tc_m8_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const uint2*>(desc->w13_qcodes),
        static_cast<const uint8_t*>(desc->w13_qscales), desc->w13_gscales,
        desc->w13_global_scale_host, desc->perm, desc->gids, desc->goff,
        static_cast<half*>(desc->inter_slots), desc->hidden_size,
        desc->inter_size, desc->top_k, max_groups, desc->swiglu_limit,
        ONECAT_MOE_ACT_SWIGLU);
  } else {
    skinny_nvfp4_w13_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const uint2*>(desc->w13_qcodes),
        static_cast<const uint8_t*>(desc->w13_qscales), desc->w13_gscales,
        desc->w13_global_scale_host, desc->perm, desc->gids, desc->goff,
        static_cast<half*>(desc->inter_slots), desc->hidden_size,
        desc->inter_size, desc->top_k, max_groups, desc->swiglu_limit);
  }
  return check_kernel_launch("skinny_nvfp4_w13_sm80");
}

extern "C" OnecatStatus onecat_moe_skinny_nvfp4_w2(
    const OnecatMoeSkinnyNvfp4W2Desc* desc, OnecatStream stream) {
  if (!desc || !desc->inter_slots || !desc->w2_qcodes || !desc->w2_qscales ||
      !desc->topk_weights || !desc->perm || !desc->gids || !desc->goff ||
      !desc->output || desc->num_tokens < 0 ||
      !onecat::detail::nvfp4_scales_are_fp8(desc->scale_format,
                                            "onecat_moe_skinny_nvfp4_w2")) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->p2p_ll_handle != nullptr) return ONECAT_ERR_UNSUPPORTED;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t S = desc->num_tokens * desc->top_k;
  const int32_t max_groups =
      (desc->num_experts > 0 && desc->num_experts < S) ? desc->num_experts : S;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "skinny_nvfp4_w2");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const size_t need_ws =
      static_cast<size_t>(S) * desc->hidden_size * sizeof(half);
  if (desc->workspace != nullptr &&
      desc->workspace_bytes >= need_ws && (desc->hidden_size % 32) == 0 &&
      (desc->inter_size % 64) == 0) {
    if (desc->num_tokens >= 3) {
      const dim3 g1(static_cast<unsigned>(ceil_div(desc->hidden_size >> 5, 4)),
                    static_cast<unsigned>(max_groups));
      skinny_nvfp4_w2_4w_slots_sm80_kernel<<<g1, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->inter_slots),
          static_cast<const uint2*>(desc->w2_qcodes),
          static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
          desc->w2_global_scale_host, desc->perm, desc->gids, desc->goff,
          static_cast<half*>(desc->workspace), desc->hidden_size,
          desc->inter_size, max_groups);
    } else {
      const dim3 g1(static_cast<unsigned>(desc->hidden_size >> 5),
                    static_cast<unsigned>(max_groups));
      skinny_nvfp4_w2_slots_sm80_kernel<<<g1, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->inter_slots),
          static_cast<const uint2*>(desc->w2_qcodes),
          static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
          desc->w2_global_scale_host, desc->perm, desc->gids, desc->goff,
          static_cast<half*>(desc->workspace), desc->hidden_size,
          desc->inter_size, max_groups);
    }
    OnecatStatus st = check_kernel_launch("skinny_nvfp4_w2_slots_sm80");
    if (st != ONECAT_OK) return st;
    if (desc->num_tokens <= 8) {
      const dim3 g2(static_cast<unsigned>(desc->hidden_size >> 3), 1u);
      skinny_nvfp4_w2_reduce_shared_sm80_kernel<false><<<g2, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->workspace), desc->topk_weights,
          static_cast<const half*>(desc->hidden_x),
          static_cast<const half*>(desc->shared_act),
          static_cast<const half*>(desc->shared_down_w),
          static_cast<const half*>(desc->shared_gate_w),
          static_cast<half*>(desc->output), desc->num_tokens, desc->hidden_size,
          desc->inter_size, desc->top_k);
    } else {
      const dim3 g2(static_cast<unsigned>(desc->hidden_size >> 3),
                    static_cast<unsigned>(ceil_div(desc->num_tokens, 16)));
      skinny_nvfp4_w2_reduce_shared_sm80_kernel<true><<<g2, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->workspace), desc->topk_weights,
          static_cast<const half*>(desc->hidden_x),
          static_cast<const half*>(desc->shared_act),
          static_cast<const half*>(desc->shared_down_w),
          static_cast<const half*>(desc->shared_gate_w),
          static_cast<half*>(desc->output), desc->num_tokens, desc->hidden_size,
          desc->inter_size, desc->top_k);
    }
    return check_kernel_launch("skinny_nvfp4_w2_reduce_shared_sm80");
  }
  const dim3 grid(static_cast<unsigned>(desc->hidden_size >> 5),
                  static_cast<unsigned>(desc->num_tokens));
  skinny_nvfp4_w2_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->inter_slots),
      static_cast<const uint2*>(desc->w2_qcodes),
      static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
      desc->w2_global_scale_host, desc->topk_weights, desc->perm, desc->gids,
      desc->goff, static_cast<const half*>(desc->hidden_x),
      static_cast<const half*>(desc->shared_act),
      static_cast<const half*>(desc->shared_down_w),
      static_cast<const half*>(desc->shared_gate_w),
      static_cast<half*>(desc->output), desc->num_tokens, desc->hidden_size,
      desc->inter_size, desc->top_k, max_groups);
  return check_kernel_launch("skinny_nvfp4_w2_sm80");
}

extern "C" size_t onecat_moe_nvfp4_grouped_workspace_bytes(int32_t num_tokens,
                                                           int32_t num_experts, int32_t top_k,
                                                           int32_t hidden_size,
                                                           int32_t intermediate_size) {
  if (num_tokens <= 0 || num_experts <= 0 || top_k <= 0 || hidden_size <= 0 ||
      intermediate_size <= 0) {
    return 0;
  }
  const int32_t S = num_tokens * top_k;
  const auto [perm_b, gids_b, goff_b, inter_b, slots_b] =
      single_pass_layout(S, std::min(S, num_experts), hidden_size, intermediate_size);
  size_t bytes = perm_b + gids_b + goff_b + inter_b + slots_b;
  // The tiled prefill starts at 8 tokens at the earliest.
  if (num_tokens >= 8) {
    bytes = std::max(bytes, onecat::sm80::moe_detail::nvfp4_grouped_tiled_bytes(
                                num_tokens, num_experts, top_k, hidden_size, intermediate_size));
  }
  return bytes;
}

extern "C" OnecatStatus onecat_moe_nvfp4_grouped_forward(
    OnecatSession sess, const OnecatMoeNvfp4GroupedDesc* desc,
    OnecatStream stream) {
  if (!desc || !desc->hidden_states || !desc->w13_codes || !desc->w13_scales ||
      !desc->w2_codes || !desc->w2_scales || !desc->expert_ids ||
      !desc->expert_weights || !desc->output || desc->num_tokens < 0 ||
      !onecat::detail::nvfp4_scales_are_fp8(desc->scale_format,
                                            "onecat_moe_nvfp4_grouped_forward")) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_nvfp4_grouped");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens >= 8 &&
      static_cast<int64_t>(desc->num_tokens) * desc->top_k >=
          3LL * desc->num_experts) {
    OnecatStatus tc_st =
        onecat::sm80::moe_detail::launch_moe_nvfp4_grouped_prefill_tc(
            desc, cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }
  const int32_t S = desc->num_tokens * desc->top_k;
  const int32_t max_groups =
      (desc->num_experts > 0 && desc->num_experts < S) ? desc->num_experts : S;
  // High-bandwidth SM80 decode & low-M concurrency path (C=1..32, CUDA-Graph safe):
  // CSR expert grouping + 8-warp W13 / TC mma.m16n8k16 weight-reuse + parallel W2 slots!
  if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 && desc->workspace != nullptr &&
      desc->num_experts > 0 && desc->num_experts <= 1024 &&
      (desc->hidden_size % 64) == 0 && (desc->intermediate_size % 64) == 0) {
    const auto [perm_b, gids_b, goff_b, inter_b, slots_b] =
        single_pass_layout(S, max_groups, desc->hidden_size, desc->intermediate_size);
    if (desc->workspace_bytes >= perm_b + gids_b + goff_b + inter_b + slots_b) {
      auto* ws_p = static_cast<uint8_t*>(desc->workspace);
      auto* perm = reinterpret_cast<int32_t*>(ws_p);
      auto* gids = reinterpret_cast<int32_t*>(ws_p + perm_b);
      auto* goff = reinterpret_cast<int32_t*>(ws_p + perm_b + gids_b);
      auto* inter_buf =
          reinterpret_cast<half*>(ws_p + perm_b + gids_b + goff_b);
      auto* ws_slots =
          reinterpret_cast<half*>(ws_p + perm_b + gids_b + goff_b + inter_b);

      OnecatStatus st = onecat::sm80::moe_detail::launch_build_csr_plan_sm80(
          desc->expert_ids, perm, gids, goff, desc->num_tokens,
          desc->num_experts, desc->top_k, cu_stream);
      if (st != ONECAT_OK) return st;

      const dim3 g13(static_cast<unsigned>(desc->intermediate_size >> 5),
                     static_cast<unsigned>(max_groups));
      if (desc->num_tokens == 1 && (desc->hidden_size % 128) == 0) {
        skinny_nvfp4_w13_m1_sm80_kernel<<<g13, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->hidden_states),
            static_cast<const uint2*>(desc->w13_codes),
            static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
            desc->w13_global_scale_host, perm, gids, goff, inter_buf,
            desc->hidden_size, desc->intermediate_size, desc->top_k, max_groups,
            desc->swiglu_limit, desc->activation);
      } else {
        skinny_nvfp4_w13_tc_m8_sm80_kernel<<<g13, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->hidden_states),
            static_cast<const uint2*>(desc->w13_codes),
            static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
            desc->w13_global_scale_host, perm, gids, goff, inter_buf,
            desc->hidden_size, desc->intermediate_size, desc->top_k, max_groups,
            desc->swiglu_limit, desc->activation);
      }
      st = check_kernel_launch("moe_nvfp4_grouped_skinny_w13");
      if (st != ONECAT_OK) return st;

      if (desc->num_tokens >= 3) {
        const dim3 g2s(
            static_cast<unsigned>(ceil_div(desc->hidden_size >> 5, 4)),
            static_cast<unsigned>(max_groups));
        skinny_nvfp4_w2_4w_slots_sm80_kernel<<<g2s, 128, 0, cu_stream>>>(
            inter_buf, static_cast<const uint2*>(desc->w2_codes),
            static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
            desc->w2_global_scale_host, perm, gids, goff, ws_slots,
            desc->hidden_size, desc->intermediate_size, max_groups);
      } else {
        const dim3 g2s(static_cast<unsigned>(desc->hidden_size >> 5),
                       static_cast<unsigned>(max_groups));
        skinny_nvfp4_w2_slots_sm80_kernel<<<g2s, 128, 0, cu_stream>>>(
            inter_buf, static_cast<const uint2*>(desc->w2_codes),
            static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
            desc->w2_global_scale_host, perm, gids, goff, ws_slots,
            desc->hidden_size, desc->intermediate_size, max_groups);
      }
      st = check_kernel_launch("moe_nvfp4_grouped_skinny_w2_slots");
      if (st != ONECAT_OK) return st;

      const dim3 g2r(static_cast<unsigned>(ceil_div(desc->hidden_size, 256)),
                     static_cast<unsigned>(desc->num_tokens));
      moe_nvfp4_w2_reduce_pes_sm80_kernel<<<g2r, 128, 0, cu_stream>>>(
          ws_slots, desc->expert_ids, desc->expert_weights,
          desc->per_expert_scale, static_cast<const half*>(desc->shared_out),
          static_cast<const half*>(desc->shared_gate_logits),
          static_cast<half*>(desc->output), desc->num_tokens, desc->top_k,
          desc->hidden_size);
      return check_kernel_launch("moe_nvfp4_grouped_skinny_w2_reduce");
    }
  }
  const size_t inter_bytes =
      static_cast<size_t>(S) * desc->intermediate_size * sizeof(half);
  half* inter_buf = static_cast<half*>(desc->workspace);
  bool alloc_tmp = false;
  if (inter_buf == nullptr || desc->workspace_bytes < inter_bytes) {
    cudaError_t e = cudaMalloc(&inter_buf, inter_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "nvfp4_ws");
    alloc_tmp = true;
  }
  const bool is_raw = (desc->layout == ONECAT_LAYOUT_NVFP4_RAW);
  const dim3 g13(static_cast<unsigned>(ceil_div(desc->intermediate_size, 32)),
                 static_cast<unsigned>(S));
  const dim3 g2(static_cast<unsigned>(ceil_div(desc->hidden_size, 32)),
                static_cast<unsigned>(desc->num_tokens));
  if (is_raw) {
    moe_fp4_w13_direct_sm80_kernel<false, true><<<g13, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states), desc->w13_codes,
        static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
        desc->w13_global_scale_host, desc->expert_ids, inter_buf,
        desc->num_tokens, desc->top_k, desc->hidden_size,
        desc->intermediate_size, desc->swiglu_limit, desc->activation);
  } else {
    moe_fp4_w13_direct_sm80_kernel<false, false><<<g13, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states), desc->w13_codes,
        static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
        desc->w13_global_scale_host, desc->expert_ids, inter_buf,
        desc->num_tokens, desc->top_k, desc->hidden_size,
        desc->intermediate_size, desc->swiglu_limit, desc->activation);
  }
  OnecatStatus st = check_kernel_launch("moe_nvfp4_grouped_w13");
  if (st == ONECAT_OK) {
    if (is_raw) {
      moe_fp4_w2_direct_sm80_kernel<false, true, false>
          <<<g2, 128, 0, cu_stream>>>(
              inter_buf, desc->w2_codes,
              static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
              desc->w2_global_scale_host, desc->expert_ids,
              desc->expert_weights, desc->per_expert_scale,
              static_cast<const half*>(desc->shared_out),
              static_cast<const half*>(desc->shared_gate_logits), desc->output,
              desc->num_tokens, desc->top_k, desc->hidden_size,
              desc->intermediate_size);
    } else {
      moe_fp4_w2_direct_sm80_kernel<false, false, false>
          <<<g2, 128, 0, cu_stream>>>(
              inter_buf, desc->w2_codes,
              static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
              desc->w2_global_scale_host, desc->expert_ids,
              desc->expert_weights, desc->per_expert_scale,
              static_cast<const half*>(desc->shared_out),
              static_cast<const half*>(desc->shared_gate_logits), desc->output,
              desc->num_tokens, desc->top_k, desc->hidden_size,
              desc->intermediate_size);
    }
    st = check_kernel_launch("moe_nvfp4_grouped_w2");
  }
  if (alloc_tmp) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(inter_buf);
  }
  return st;
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  if (!desc || !desc->hidden_states || !desc->w13_qcodes || !desc->w13_qscales ||
      !desc->w2_qcodes || !desc->w2_qscales || !desc->expert_ids ||
      !desc->expert_weights || !desc->output_fp32 || desc->num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_mxfp4_forward_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->shared_done_event != nullptr) {
    onecat_stream_wait_event(stream, desc->shared_done_event);
  }
  if (desc->num_tokens >= 8 &&
      static_cast<int64_t>(desc->num_tokens) * desc->top_k >= desc->num_experts) {
    OnecatStatus tc_st =
        onecat::sm80::moe_detail::launch_moe_mxfp4_swiglu_prefill_tc(
            desc, cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }
  const int32_t S = desc->num_tokens * desc->top_k;
  const size_t inter_bytes =
      static_cast<size_t>(S) * desc->intermediate_size * sizeof(half);
  half* inter_buf = static_cast<half*>(desc->workspace);
  bool alloc_tmp = false;
  if (inter_buf == nullptr || desc->workspace_bytes < inter_bytes) {
    cudaError_t e = cudaMalloc(&inter_buf, inter_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "mxfp4_ws");
    alloc_tmp = true;
  }
  const dim3 g13(static_cast<unsigned>(desc->intermediate_size >> 5),
                 static_cast<unsigned>(S));
  const dim3 g2(static_cast<unsigned>(desc->hidden_size >> 5),
                static_cast<unsigned>(desc->num_tokens));
  moe_fp4_w13_direct_sm80_kernel<true, false><<<g13, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->hidden_states), desc->w13_qcodes,
      static_cast<const uint8_t*>(desc->w13_qscales), desc->w13_gscales, 1.0f,
      desc->expert_ids, inter_buf, desc->num_tokens, desc->top_k,
      desc->hidden_size, desc->intermediate_size, desc->swiglu_limit,
      ONECAT_MOE_ACT_SWIGLU);
  OnecatStatus st = check_kernel_launch("moe_mxfp4_w13");
  if (st == ONECAT_OK) {
    moe_fp4_w2_direct_sm80_kernel<true, false, true><<<g2, 128, 0, cu_stream>>>(
        inter_buf, desc->w2_qcodes,
        static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales, 1.0f,
        desc->expert_ids, desc->expert_weights, nullptr,
        static_cast<const half*>(desc->shared_out_fp16), nullptr,
        desc->output_fp32, desc->num_tokens, desc->top_k, desc->hidden_size,
        desc->intermediate_size);
    st = check_kernel_launch("moe_mxfp4_w2");
  }
  if (alloc_tmp) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(inter_buf);
  }
  return st;
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  return onecat_moe_mxfp4_qpn_forward_fp32(sess, desc, stream);
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_ar_fp32(
    OnecatSession sess, OnecatComm comm, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  if (desc != nullptr && desc->shared_done_event != nullptr) {
    OnecatStatus ev_st = onecat_stream_wait_event(stream, desc->shared_done_event);
    if (ev_st != ONECAT_OK) return ev_st;
  }
  OnecatStatus st = onecat_moe_mxfp4_qpn_forward_fp32(sess, desc, stream);
  if (st != ONECAT_OK || comm == nullptr || desc == nullptr || desc->num_tokens <= 0) {
    return st;
  }
  return onecat_comm_all_reduce(
      comm, desc->output_fp32, desc->output_fp32,
      static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(desc->hidden_size),
      ONECAT_DTYPE_FP32, stream);
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    const int32_t* pre_perm, const int32_t* pre_gids, const int32_t* pre_goff,
    float* w2_part_out_fp32, OnecatStream stream) {
  (void)pre_perm; (void)pre_gids; (void)pre_goff; (void)w2_part_out_fp32;
  return onecat_moe_mxfp4_qpn_forward_fp32(sess, desc, stream);
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    const int32_t* pre_perm, const int32_t* pre_gids, const int32_t* pre_goff,
    const void* shared_dn_codes, const float* shared_dn_scales,
    const void* shared_mid_fp16, int32_t shared_block_n, int32_t shared_block_k,
    float* w2_part_out_fp32, OnecatStream stream) {
  (void)pre_perm; (void)pre_gids; (void)pre_goff; (void)w2_part_out_fp32;
  OnecatStatus st = onecat_moe_mxfp4_qpn_forward_fp32(sess, desc, stream);
  if (st != ONECAT_OK) return st;
  if (shared_dn_codes != nullptr && shared_dn_scales != nullptr &&
      shared_mid_fp16 != nullptr && desc->num_tokens > 0) {
    const size_t tmp_bytes =
        static_cast<size_t>(desc->num_tokens) * desc->hidden_size * sizeof(half);
    half* tmp_sh = nullptr;
    cudaError_t e = cudaMalloc(&tmp_sh, tmp_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "sg4_sh");
    OnecatGemmFp8Desc gd{};
    gd.input = shared_mid_fp16;
    gd.weight_codes = shared_dn_codes;
    gd.weight_scales = shared_dn_scales;
    gd.output = tmp_sh;
    gd.m = desc->num_tokens;
    gd.n = desc->hidden_size;
    gd.k = desc->intermediate_size;
    gd.block_n = shared_block_n;
    gd.block_k = shared_block_k;
    gd.layout = ONECAT_LAYOUT_FP8_QPN8;
    st = onecat_gemm_fp8(sess, &gd, stream);
    if (st == ONECAT_OK) {
      const int32_t cnt = desc->num_tokens * desc->hidden_size;
      add_fp16_to_fp32_kernel<<<static_cast<unsigned>(ceil_div(cnt, 256)), 256,
                                0, onecat::detail::unwrap_stream(stream)>>>(
          tmp_sh, desc->output_fp32, cnt);
      st = check_kernel_launch("add_fp16_to_fp32");
    }
    cudaStreamSynchronize(onecat::detail::unwrap_stream(stream));
    cudaFree(tmp_sh);
  }
  return st;
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_latent_forward(
    const OnecatMoeMxfp4LatentDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0 || desc->num_experts <= 0 ||
      desc->top_k <= 0 || desc->top_k > desc->num_experts || desc->hidden_size <= 0 ||
      desc->intermediate_size <= 0 || (desc->hidden_size % 64) != 0 ||
      (desc->intermediate_size % 64) != 0) {
    onecat::detail::set_last_error("moe_mxfp4_qpn_latent_forward: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;

  const int32_t* ids = desc->expert_ids;
  const float* wts = desc->expert_weights;
  if (desc->router_logits_fp32 != nullptr) {
    if (!desc->out_expert_ids || !desc->out_expert_weights) {
      return ONECAT_ERR_INVALID_ARG;
    }
    OnecatMoeRouterDesc rd{};
    rd.logits = desc->router_logits_fp32;
    rd.e_score_bias = desc->router_biases;
    rd.out_expert_ids = desc->out_expert_ids;
    rd.out_expert_weights = desc->out_expert_weights;
    rd.num_tokens = desc->num_tokens;
    rd.num_experts = desc->num_experts;
    rd.top_k = desc->top_k;
    rd.scoring_func = 1;  // sigmoid + bias
    rd.norm_topk_prob = true;
    rd.routed_scaling_factor = desc->routed_scale;
    rd.logits_fp32 = true;
    OnecatStatus rst = onecat_moe_router_topk(&rd, stream);
    if (rst != ONECAT_OK) return rst;
    ids = desc->out_expert_ids;
    wts = desc->out_expert_weights;
  }

  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "moe_mxfp4_qpn_latent_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens > 8 && !desc->defer_route_sum) {
    OnecatStatus tc_st =
        onecat::sm80::moe_detail::launch_moe_mxfp4_latent_prefill_tc(
            desc, ids, wts, cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }
  const int32_t S = desc->num_tokens * desc->top_k;
  const size_t inter_bytes =
      static_cast<size_t>(S) * desc->intermediate_size * sizeof(half);
  half* inter_buf = static_cast<half*>(desc->workspace);
  bool alloc_tmp = false;
  if (inter_buf == nullptr || desc->workspace_bytes < inter_bytes) {
    cudaError_t e = cudaMalloc(&inter_buf, inter_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "latent_ws");
    alloc_tmp = true;
  }

  const bool is_mxfp4 = (desc->scale_mode == 0);
  const size_t plan_off = align_up_size(inter_bytes, 256u);
  const bool use_grouped =
      (!alloc_tmp) && desc->num_tokens >= 2 && desc->num_tokens <= 8 &&
      S <= 128 && desc->workspace_bytes >= plan_off + 2304u;
  int32_t* plan_buf =
      use_grouped
          ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(desc->workspace) + plan_off)
          : nullptr;
  if (use_grouped) {
    if (S <= 64) {
      moe_latent_plan_sm80_kernel<64><<<1, 64, 0, cu_stream>>>(ids, plan_buf, S);
    } else {
      moe_latent_plan_sm80_kernel<128><<<1, 128, 0, cu_stream>>>(ids, plan_buf, S);
    }
  }
  const dim3 g1(static_cast<unsigned>(desc->intermediate_size >> 5),
                static_cast<unsigned>(S));
  if (use_grouped) {
    auto launch_w1g = [&](auto tag_mx, auto tag_c) {
      moe_latent_w1_grouped_sm80_kernel<decltype(tag_mx)::value, decltype(tag_c)::value>
          <<<g1, 128, 0, cu_stream>>>(
              static_cast<const half*>(desc->hidden_states),
              static_cast<const uint2*>(desc->w1_qcodes),
              static_cast<const uint8_t*>(desc->w1_qscales), desc->w1_gscales,
              plan_buf, inter_buf, desc->top_k, desc->hidden_size,
              desc->intermediate_size, desc->clamp_limit);
    };
    if (is_mxfp4) {
      if (desc->num_tokens <= 4) launch_w1g(std::true_type{}, std::integral_constant<int, 4>{});
      else launch_w1g(std::true_type{}, std::integral_constant<int, 8>{});
    } else {
      if (desc->num_tokens <= 4) launch_w1g(std::false_type{}, std::integral_constant<int, 4>{});
      else launch_w1g(std::false_type{}, std::integral_constant<int, 8>{});
    }
  } else if (is_mxfp4) {
    moe_latent_w1_sm80_kernel<true, 4><<<g1, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states),
        static_cast<const uint2*>(desc->w1_qcodes),
        static_cast<const uint8_t*>(desc->w1_qscales), desc->w1_gscales, ids,
        inter_buf, desc->num_tokens, desc->top_k, desc->hidden_size,
        desc->intermediate_size, desc->clamp_limit);
  } else {
    moe_latent_w1_sm80_kernel<false, 4><<<g1, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states),
        static_cast<const uint2*>(desc->w1_qcodes),
        static_cast<const uint8_t*>(desc->w1_qscales), desc->w1_gscales, ids,
        inter_buf, desc->num_tokens, desc->top_k, desc->hidden_size,
        desc->intermediate_size, desc->clamp_limit);
  }
  OnecatStatus st = check_kernel_launch("moe_latent_w1_sm80");
  if (st == ONECAT_OK) {
    if (desc->defer_route_sum) {
      const dim3 g2d(static_cast<unsigned>(desc->hidden_size >> 5),
                     static_cast<unsigned>(S));
      if (use_grouped) {
        auto launch_w2g = [&](auto tag_mx, auto tag_c) {
          moe_latent_w2_deferred_grouped_sm80_kernel<decltype(tag_mx)::value, decltype(tag_c)::value>
              <<<g2d, 256, 0, cu_stream>>>(
                  inter_buf, static_cast<const uint2*>(desc->w2_qcodes),
                  static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
                  plan_buf, static_cast<float*>(desc->output), desc->hidden_size,
                  desc->intermediate_size);
        };
        if (is_mxfp4) {
          if (desc->num_tokens <= 4) launch_w2g(std::true_type{}, std::integral_constant<int, 4>{});
          else launch_w2g(std::true_type{}, std::integral_constant<int, 8>{});
        } else {
          if (desc->num_tokens <= 4) launch_w2g(std::false_type{}, std::integral_constant<int, 4>{});
          else launch_w2g(std::false_type{}, std::integral_constant<int, 8>{});
        }
      } else if (S <= 16 && desc->intermediate_size >= 1024) {
        if (is_mxfp4) {
          moe_latent_w2_deferred_sm80_kernel<true, 8><<<g2d, 256, 0, cu_stream>>>(
              inter_buf, static_cast<const uint2*>(desc->w2_qcodes),
              static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
              ids, static_cast<float*>(desc->output), S, desc->hidden_size,
              desc->intermediate_size);
        } else {
          moe_latent_w2_deferred_sm80_kernel<false, 8><<<g2d, 256, 0, cu_stream>>>(
              inter_buf, static_cast<const uint2*>(desc->w2_qcodes),
              static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
              ids, static_cast<float*>(desc->output), S, desc->hidden_size,
              desc->intermediate_size);
        }
      } else if (is_mxfp4) {
        moe_latent_w2_deferred_sm80_kernel<true, 4><<<g2d, 128, 0, cu_stream>>>(
            inter_buf, static_cast<const uint2*>(desc->w2_qcodes),
            static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
            ids, static_cast<float*>(desc->output), S, desc->hidden_size,
            desc->intermediate_size);
      } else {
        moe_latent_w2_deferred_sm80_kernel<false, 4><<<g2d, 128, 0, cu_stream>>>(
            inter_buf, static_cast<const uint2*>(desc->w2_qcodes),
            static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
            ids, static_cast<float*>(desc->output), S, desc->hidden_size,
            desc->intermediate_size);
      }
    } else {
      const dim3 g2(static_cast<unsigned>(desc->hidden_size >> 5),
                    static_cast<unsigned>(desc->num_tokens));
      if (is_mxfp4 && desc->out_fp32) {
        moe_fp4_w2_direct_sm80_kernel<true, false, true>
            <<<g2, 128, 0, cu_stream>>>(
                inter_buf, desc->w2_qcodes,
                static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
                1.0f, ids, wts, nullptr, nullptr, nullptr, desc->output,
                desc->num_tokens, desc->top_k, desc->hidden_size,
                desc->intermediate_size);
      } else if (is_mxfp4) {
        moe_fp4_w2_direct_sm80_kernel<true, false, false>
            <<<g2, 128, 0, cu_stream>>>(
                inter_buf, desc->w2_qcodes,
                static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
                1.0f, ids, wts, nullptr, nullptr, nullptr, desc->output,
                desc->num_tokens, desc->top_k, desc->hidden_size,
                desc->intermediate_size);
      } else if (desc->out_fp32) {
        moe_fp4_w2_direct_sm80_kernel<false, false, true>
            <<<g2, 128, 0, cu_stream>>>(
                inter_buf, desc->w2_qcodes,
                static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
                1.0f, ids, wts, nullptr, nullptr, nullptr, desc->output,
                desc->num_tokens, desc->top_k, desc->hidden_size,
                desc->intermediate_size);
      } else {
        moe_fp4_w2_direct_sm80_kernel<false, false, false>
            <<<g2, 128, 0, cu_stream>>>(
                inter_buf, desc->w2_qcodes,
                static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
                1.0f, ids, wts, nullptr, nullptr, nullptr, desc->output,
                desc->num_tokens, desc->top_k, desc->hidden_size,
                desc->intermediate_size);
      }
    }
    st = check_kernel_launch("moe_latent_w2_sm80");
  }
  if (alloc_tmp) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(inter_buf);
  }
  return st;
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpngu_repack(
    const OnecatMoeMxfp4QpnGuRepackDesc* desc, OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_mxfp4_qpngu_repack: unsupported on SM80 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_moe_fp8_qpn8gu_repack(
    const OnecatMoeFp8Qpn8GuRepackDesc* desc, OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_fp8_qpn8gu_repack: unsupported on SM80 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_moe_router_sigmoid_topk_plan_fp16(
    const OnecatMoeRouterCoopPlanDesc* desc, OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_router_sigmoid_topk_plan_fp16: unsupported on SM80 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpngu_forward_f32(
    OnecatSession sess, const OnecatMoeMxfp4QpnGuForwardDesc* desc,
    OnecatStream stream) {
  (void)sess;
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_mxfp4_qpngu_forward_f32: unsupported on SM80 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_moe_fp8_qpn8gu_shared_atom_f32(
    OnecatSession sess, const OnecatMoeFp8Qpn8GuSharedDesc* desc,
    OnecatStream stream) {
  (void)sess;
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_fp8_qpn8gu_shared_atom_f32: unsupported on SM80 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_moe_f32_to_f16_zero(
    float* moe_out_f32, void* out_f16, int32_t numel, OnecatStream stream) {
  (void)moe_out_f32;
  (void)out_f16;
  (void)numel;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_f32_to_f16_zero: unsupported on SM80 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

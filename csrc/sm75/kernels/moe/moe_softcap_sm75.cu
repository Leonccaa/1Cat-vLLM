// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Softcapped SwiGLU NVFP4 MoE Arch Hook.
// Overrides the weak `onecat::moe_detail::try_launch_moe_nvfp4_softcap_arch`
// hook in `csrc/core/kernels/moe/moe_softcap_swiglu.cu` (zero CMake exclusions,
// zero duplicated validation or dense cuBLAS fallback):
//   - Prefill (M >= 12): Single-launch GPU-grouped BM=64/32/16 mma.m16n8k8 +
//     ldmatrix_x4 TensorCore (zero CPU sync, 6 launches/layer vs 900+).
//   - Decode  (M < 12):  Vectorized __ldcs uint2 + half2 __hfma2 high-BW path.
// Exact formula: y = (gate_cap * tanh(g / gate_cap)) * sigmoid(g) *
//                    (up_cap * tanh(u / up_cap))   (uncapped g in sigmoid).
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_moe.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <cmath>
#include <cstdint>

namespace onecat::sm75::moe_detail {
OnecatStatus launch_moe_nvfp4_softcap_prefill_tc(
    const OnecatMoeNvfp4SoftcapDesc* desc, cudaStream_t cu_stream);
}  // namespace onecat::sm75::moe_detail

namespace {

using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::sigmoid_f32;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::ld_global_cs_u2;
using onecat::sm75::warp_reduce_sum;

static __device__ __forceinline__ float softcapped_swiglu_sm75(float g, float u,
                                                               float gate_cap,
                                                               float up_cap) {
  const float gf = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
  const float uf = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
  return gf * sigmoid_f32(g) * uf;
}

static __device__ __forceinline__ half2 dequant_e2m1_pow7_h2(uint8_t byte,
                                                             half2 sc_pow7) {
  const uint32_t lo = static_cast<uint32_t>(byte) & 0x0Fu;
  const uint32_t hi = (static_cast<uint32_t>(byte) >> 4) & 0x0Fu;
  const uint32_t v = (((lo & 8u) << 12) | ((lo & 7u) << 9)) |
                     ((((hi & 8u) << 12) | ((hi & 7u) << 9)) << 16);
  return __hmul2(*reinterpret_cast<const half2*>(&v), sc_pow7);
}

// High-BW NVFP4 RAW group-16 dot product using __ldcs uint2 + half2 __hfma2.
// Result is scaled by 1/128 (multiply final sum by 128.0f * global_scale).
static __device__ __forceinline__ float dot_nvfp4_raw_g16_hfma2(
    const uint8_t* __restrict__ code_row, const uint8_t* __restrict__ scale_row,
    const half* __restrict__ x_row, int32_t g) {
  const half2 sc = fp8_e4m3_to_half2_pow7_dup(__ldcs(scale_row + g));
  const uint2 packed = ld_global_cs_u2(code_row + static_cast<int64_t>(g) * 8LL);
  const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(
      x_row + static_cast<int64_t>(g) * 16LL));
  const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(
      x_row + static_cast<int64_t>(g) * 16LL + 8LL));
  const half2* x0 = reinterpret_cast<const half2*>(&xv0);
  const half2* x1 = reinterpret_cast<const half2*>(&xv1);
  const uint32_t w0 = packed.x;
  const uint32_t w1 = packed.y;

  half2 acc =
      __hmul2(dequant_e2m1_pow7_h2(static_cast<uint8_t>(w0 & 0xFFu), sc), x0[0]);
  acc = __hfma2(
      dequant_e2m1_pow7_h2(static_cast<uint8_t>((w0 >> 8) & 0xFFu), sc), x0[1],
      acc);
  acc = __hfma2(
      dequant_e2m1_pow7_h2(static_cast<uint8_t>((w0 >> 16) & 0xFFu), sc), x0[2],
      acc);
  acc = __hfma2(
      dequant_e2m1_pow7_h2(static_cast<uint8_t>((w0 >> 24) & 0xFFu), sc), x0[3],
      acc);
  acc = __hfma2(
      dequant_e2m1_pow7_h2(static_cast<uint8_t>(w1 & 0xFFu), sc), x1[0], acc);
  acc = __hfma2(
      dequant_e2m1_pow7_h2(static_cast<uint8_t>((w1 >> 8) & 0xFFu), sc), x1[1],
      acc);
  acc = __hfma2(
      dequant_e2m1_pow7_h2(static_cast<uint8_t>((w1 >> 16) & 0xFFu), sc), x1[2],
      acc);
  acc = __hfma2(
      dequant_e2m1_pow7_h2(static_cast<uint8_t>((w1 >> 24) & 0xFFu), sc), x1[3],
      acc);
  const float2 af = __half22float2(acc);
  return af.x + af.y;
}

__global__ __launch_bounds__(128, 4) void moe_nvfp4_w13_softcap_sm75_kernel(
    const half* __restrict__ hidden, const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float w13_gscale_host,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= inter_size) return;

  const int32_t tok = slot / top_k;
  const int32_t eid = __ldg(expert_ids + slot);
  if (eid < 0 || eid >= num_experts) {
    if (lane == 0) {
      inter_slots[static_cast<int64_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int32_t k_bytes = hidden_size >> 1;
  const int32_t groups_k16 = hidden_size >> 4;
  const int64_t exp_code_base =
      static_cast<int64_t>(eid) * (2LL * inter_size) * k_bytes;
  const int64_t exp_scale_base =
      static_cast<int64_t>(eid) * (2LL * inter_size) * groups_k16;
  const uint8_t* g_code =
      w13_codes + exp_code_base + static_cast<int64_t>(col) * k_bytes;
  const uint8_t* u_code = w13_codes + exp_code_base +
                          static_cast<int64_t>(inter_size + col) * k_bytes;
  const uint8_t* g_scale =
      w13_scales + exp_scale_base + static_cast<int64_t>(col) * groups_k16;
  const uint8_t* u_scale = w13_scales + exp_scale_base +
                           static_cast<int64_t>(inter_size + col) * groups_k16;
  const half* x_row = hidden + static_cast<int64_t>(tok) * hidden_size;

  float dot_g = 0.0f;
  float dot_u = 0.0f;
  for (int32_t g = lane; g < groups_k16; g += 32) {
    dot_g += dot_nvfp4_raw_g16_hfma2(g_code, g_scale, x_row, g);
    dot_u += dot_nvfp4_raw_g16_hfma2(u_code, u_scale, x_row, g);
  }
  dot_g = warp_reduce_sum(dot_g);
  dot_u = warp_reduce_sum(dot_u);

  if (lane == 0) {
    const float mult =
        ((w13_gscales != nullptr) ? __ldg(w13_gscales + eid) : w13_gscale_host) *
        128.0f;
    inter_slots[static_cast<int64_t>(slot) * inter_size + col] =
        __float2half_rn(
            softcapped_swiglu_sm75(dot_g * mult, dot_u * mult, gate_cap, up_cap));
  }
}

__global__ __launch_bounds__(128, 4) void moe_nvfp4_w2_softcap_sm75_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_gscales,
    float w2_gscale_host, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, half* __restrict__ output,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= hidden_size) return;

  const int32_t i_bytes = inter_size >> 1;
  const int32_t groups_i16 = inter_size >> 4;
  float total = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t slot = tok * top_k + k;
    const int32_t eid = __ldg(expert_ids + slot);
    if (eid < 0 || eid >= num_experts) continue;
    const uint8_t* w_code = w2_codes +
                            static_cast<int64_t>(eid) * hidden_size * i_bytes +
                            static_cast<int64_t>(col) * i_bytes;
    const uint8_t* w_scale =
        w2_scales + static_cast<int64_t>(eid) * hidden_size * groups_i16 +
        static_cast<int64_t>(col) * groups_i16;
    const half* a_row = inter_slots + static_cast<int64_t>(slot) * inter_size;

    float dot = 0.0f;
    for (int32_t g = lane; g < groups_i16; g += 32) {
      dot += dot_nvfp4_raw_g16_hfma2(w_code, w_scale, a_row, g);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      const float mult =
          ((w2_gscales != nullptr) ? __ldg(w2_gscales + eid) : w2_gscale_host) *
          128.0f;
      total = fmaf(dot * mult, __ldg(expert_weights + slot), total);
    }
  }
  if (lane == 0) {
    output[static_cast<int64_t>(tok) * hidden_size + col] =
        __float2half_rn(total);
  }
}

}  // namespace

namespace onecat::moe_detail {

OnecatStatus try_launch_moe_nvfp4_softcap_arch(
    OnecatSession /*sess*/, const OnecatMoeNvfp4SoftcapDesc* desc,
    cudaStream_t cu_stream) {
  // Zero-sync single-launch GPU-grouped BM=64/32/16 Turing TC path for M >= 12.
  if (desc->num_tokens >= 12) {
    OnecatStatus tc_st =
        onecat::sm75::moe_detail::launch_moe_nvfp4_softcap_prefill_tc(
            desc, cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }

  const int32_t total_slots = desc->num_tokens * desc->top_k;
  auto* inter_slots = static_cast<half*>(desc->workspace);
  const dim3 grid_w13(
      static_cast<uint32_t>(total_slots),
      static_cast<uint32_t>(ceil_div(desc->intermediate_size, 4)));
  const dim3 grid_w2(static_cast<uint32_t>(desc->num_tokens),
                     static_cast<uint32_t>(ceil_div(desc->hidden_size, 4)));

  moe_nvfp4_w13_softcap_sm75_kernel<<<grid_w13, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->hidden_states),
      static_cast<const uint8_t*>(desc->w13_codes),
      static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
      desc->w13_global_scale_host, desc->expert_ids, inter_slots,
      desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->gate_softcap, desc->up_softcap);
  OnecatStatus st = check_kernel_launch("moe_nvfp4_w13_softcap_sm75");
  if (st != ONECAT_OK) return st;

  moe_nvfp4_w2_softcap_sm75_kernel<<<grid_w2, 128, 0, cu_stream>>>(
      inter_slots, static_cast<const uint8_t*>(desc->w2_codes),
      static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
      desc->w2_global_scale_host, desc->expert_ids, desc->expert_weights,
      static_cast<half*>(desc->output), desc->num_experts, desc->top_k,
      desc->hidden_size, desc->intermediate_size);
  return check_kernel_launch("moe_nvfp4_w2_softcap_sm75");
}

}  // namespace onecat::moe_detail

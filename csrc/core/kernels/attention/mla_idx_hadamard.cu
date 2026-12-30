// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 Core Attention: Fused Indexer Head-64 Interleaved RoPE +
// 128-pt Orthonormal Hadamard Transform + FP32 LayerNorm + DCP INT8 K-Write.
// Portable across SM70 & SM86. Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_attention_mla.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

__host__ __device__ __forceinline__ int32_t had_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

__device__ __forceinline__ int32_t had_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  return ((vb & dcp_mask) == dcp_rank) ? (vb >> dcp_shift) : -1;
}

__device__ __forceinline__ int8_t had_quant_sym_i8(float v, float inv_scale) {
  const float clamped = fminf(fmaxf(v * inv_scale, -127.0f), 127.0f);
  const int32_t q = max(-127, min(127, __float2int_rn(clamped)));
  return static_cast<int8_t>(q);
}

// Exact 128-pt orthonormal Walsh-Hadamard transform in registers over 1 warp:
// lane l holds (v0, v1, v2, v3) = indices (l, l+32, l+64, l+96).
// Zero SMEM, zero __syncthreads(), lmem == 0B!
__device__ __forceinline__ void hadamard_128_warp_fp32(int32_t lane, float& v0,
                                                       float& v1, float& v2,
                                                       float& v3) {
  constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
  for (int stride = 1; stride < 32; stride <<= 1) {
    const bool neg = (lane & stride) != 0;
    const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
    const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
    const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, stride);
    const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, stride);
    v0 = neg ? (o0 - v0) : (v0 + o0);
    v1 = neg ? (o1 - v1) : (v1 + o1);
    v2 = neg ? (o2 - v2) : (v2 + o2);
    v3 = neg ? (o3 - v3) : (v3 + o3);
  }
  // Stride 32: pairs (v0, v1) and (v2, v3).
  const float a0 = v0 + v1;
  const float a1 = v0 - v1;
  const float a2 = v2 + v3;
  const float a3 = v2 - v3;
  // Stride 64: pairs (a0, a2) and (a1, a3), then * 128^-0.5.
  v0 = (a0 + a2) * kInvSqrt128;
  v1 = (a1 + a3) * kInvSqrt128;
  v2 = (a0 - a2) * kInvSqrt128;
  v3 = (a1 - a3) * kInvSqrt128;
}

__global__ __launch_bounds__(32, 16) void mla_idx_prep_hadamard_fp16_kernel(
    __half* __restrict__ q_inout_fp16, const __half* __restrict__ k_raw_fp16,
    const __half* __restrict__ k_norm_w_fp16,
    const __half* __restrict__ k_norm_b_fp16,
    const __half* __restrict__ weights_raw_fp16,
    int8_t* __restrict__ k_cache_i8, float* __restrict__ k_scales_fp32,
    float* __restrict__ q_weights_out_fp32,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t idx_heads, int32_t max_position, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, float norm_eps,
    float weights_scale, int32_t has_q) {
  __shared__ __half s_k64[64];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  const int32_t raw_pos = __ldg(positions + tok);
  int32_t rp = raw_pos;
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
  const float c = __ldg(cs + lane);
  const float s = __ldg(cs + 32 + lane);

  // Q branch: y in [0, idx_heads) when has_q != 0.
  if (has_q != 0 && y < idx_heads) {
    __half* q_row =
        q_inout_fp16 + (static_cast<int64_t>(tok) * idx_heads + y) * 128;
    const float q_even = __half2float(__ldg(q_row + lane * 2));
    const float q_odd = __half2float(__ldg(q_row + lane * 2 + 1));
    // Exact apply_rotary_pos_emb_interleave layout: [q1*c - q2*s, q2*c + q1*s].
    float v0 = __half2float(__float2half_rn(q_even * c - q_odd * s));
    float v1 = __half2float(__float2half_rn(q_odd * c + q_even * s));
    float v2 = __half2float(__ldg(q_row + 64 + lane));
    float v3 = __half2float(__ldg(q_row + 96 + lane));
    hadamard_128_warp_fp32(lane, v0, v1, v2, v3);
    q_row[lane] = __float2half_rn(v0);
    q_row[32 + lane] = __float2half_rn(v1);
    q_row[64 + lane] = __float2half_rn(v2);
    q_row[96 + lane] = __float2half_rn(v3);
    return;
  }

  // K + head-weight scaling branch.
  if (weights_raw_fp16 != nullptr && q_weights_out_fp32 != nullptr) {
    const int64_t wb = static_cast<int64_t>(tok) * idx_heads;
    for (int32_t h = lane; h < idx_heads; h += 32) {
      q_weights_out_fp32[wb + h] =
          __half2float(__ldg(weights_raw_fp16 + wb + h)) * weights_scale;
    }
  }
  if (k_raw_fp16 == nullptr || k_cache_i8 == nullptr || k_scales_fp32 == nullptr) {
    return;
  }

  // DCP ownership filter on virtual block ID.
  if (raw_pos < 0) return;
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0) return;
  const int32_t lb = raw_pos / block_size;
  if (lb < 0 || lb >= max_blocks_per_seq) return;
  const int32_t vb = __ldg(
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  const int32_t pb = had_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                                          virtual_dummy_block, phys_dummy_block);
  if (pb < 0) return;
  const int64_t dst_row =
      static_cast<int64_t>(pb) * block_size + (raw_pos - lb * block_size);

  // 1. Exact FP32 LayerNorm over 128 elements -> FP16 -> FP32.
  const __half* kr = k_raw_fp16 + static_cast<int64_t>(tok) * 128;
  const float x0 = __half2float(__ldg(kr + lane));
  const float x1 = __half2float(__ldg(kr + 32 + lane));
  const float x2 = __half2float(__ldg(kr + 64 + lane));
  const float x3 = __half2float(__ldg(kr + 96 + lane));
  const float mean = warp_reduce_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
  const float d0 = x0 - mean;
  const float d1 = x1 - mean;
  const float d2 = x2 - mean;
  const float d3 = x3 - mean;
  const float var =
      warp_reduce_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) *
      (1.0f / 128.0f);
  const float rstd = rsqrtf(var + norm_eps);

  auto ln_at = [&](float dx, int32_t idx) -> __half {
    const float w = __half2float(__ldg(k_norm_w_fp16 + idx));
    const float b = (k_norm_b_fp16 != nullptr)
                        ? __half2float(__ldg(k_norm_b_fp16 + idx))
                        : 0.0f;
    return __float2half_rn(fmaf(dx * rstd, w, b));
  };

  s_k64[lane] = ln_at(d0, lane);
  s_k64[32 + lane] = ln_at(d1, 32 + lane);
  float v2 = __half2float(ln_at(d2, 64 + lane));
  float v3 = __half2float(ln_at(d3, 96 + lane));
  __syncwarp();

  // 2. Head-64 interleaved RoPE -> 128-pt orthonormal Hadamard -> FP16.
  const float k_even = __half2float(s_k64[lane * 2]);
  const float k_odd = __half2float(s_k64[lane * 2 + 1]);
  float v0 = __half2float(__float2half_rn(k_even * c - k_odd * s));
  float v1 = __half2float(__float2half_rn(k_odd * c + k_even * s));
  hadamard_128_warp_fp32(lane, v0, v1, v2, v3);

  v0 = __half2float(__float2half_rn(v0));
  v1 = __half2float(__float2half_rn(v1));
  v2 = __half2float(__float2half_rn(v2));
  v3 = __half2float(__float2half_rn(v3));

  // 3. Per-64-group symmetric INT8 quantization (matches mla_indexer_v4).
  const float amax0 = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
  const float sc0 = fmaxf(amax0 * (1.0f / 127.0f), 1e-12f);
  const float inv0 = 1.0f / sc0;
  const float amax1 = warp_reduce_max(fmaxf(fabsf(v2), fabsf(v3)));
  const float sc1 = fmaxf(amax1 * (1.0f / 127.0f), 1e-12f);
  const float inv1 = 1.0f / sc1;

  int8_t* dst = k_cache_i8 + dst_row * 128;
  dst[lane] = had_quant_sym_i8(v0, inv0);
  dst[32 + lane] = had_quant_sym_i8(v1, inv0);
  dst[64 + lane] = had_quant_sym_i8(v2, inv1);
  dst[96 + lane] = had_quant_sym_i8(v3, inv1);
  if (lane == 0) {
    k_scales_fp32[dst_row * 2 + 0] = sc0;
    k_scales_fp32[dst_row * 2 + 1] = sc1;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_attn_mla_idx_prep_hadamard_fp16(
    const OnecatMlaIdxHadamardPrepDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_idx_prep_hadamard_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const bool has_q = (desc->q_inout_fp16 != nullptr);
  const bool has_k = (desc->k_raw_fp16 != nullptr);
  const bool has_w =
      (desc->weights_raw_fp16 != nullptr && desc->q_weights_out_fp32 != nullptr);
  if (!has_q && !has_k && !has_w) return ONECAT_OK;
  if (!desc->cos_sin_cache || !desc->positions || desc->idx_heads <= 0 ||
      desc->max_position <= 0 || (dcp_size & (dcp_size - 1)) != 0 ||
      desc->dcp_rank < 0 || desc->dcp_rank >= dcp_size ||
      (has_k && (!desc->k_norm_weight_fp16 || !desc->k_cache_i8 ||
                 !desc->k_scales_fp32 || !desc->block_table ||
                 !desc->token_to_seq || desc->max_blocks_per_seq <= 0 ||
                 desc->block_size <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_idx_prep_hadamard_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_idx_prep_hadamard_fp16");
  }
  const int32_t gy = (has_q ? desc->idx_heads : 0) + ((has_k || has_w) ? 1 : 0);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(gy));
  mla_idx_prep_hadamard_fp16_kernel<<<grid, 32, 0,
                                      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(desc->q_inout_fp16),
      static_cast<const __half*>(desc->k_raw_fp16),
      static_cast<const __half*>(desc->k_norm_weight_fp16),
      static_cast<const __half*>(desc->k_norm_bias_fp16),
      static_cast<const __half*>(desc->weights_raw_fp16),
      static_cast<int8_t*>(desc->k_cache_i8), desc->k_scales_fp32,
      desc->q_weights_out_fp32, desc->cos_sin_cache, desc->block_table,
      desc->token_to_seq, desc->positions, desc->num_tokens, desc->idx_heads,
      desc->max_position, desc->max_blocks_per_seq, desc->block_size,
      dcp_size - 1, had_pow2_shift(dcp_size), desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block, desc->norm_eps,
      desc->weights_scale, has_q ? 1 : 0);
  return check_kernel_launch("onecat_attn_mla_idx_prep_hadamard_fp16");
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Fused Multi-Layer Context K-Norm + NeoX RoPE + Quantized KV Write.
// Supports head_dim in {64, 128} and kv_codec in {FP16, INT8_PER_TOKEN_HEAD, FP8_E4M3}.
// Zero SMEM, zero __syncthreads(), regs <= 48, LOCAL == 0B on SM70.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace onecat::sm70::ctx_kv_detail {

struct CtxKvQuant5LPod {
  const __half *kn0, *kn1, *kn2, *kn3, *kn4;
  void *kc0, *kc1, *kc2, *kc3, *kc4;
  void *vc0, *vc1, *vc2, *vc3, *vc4;
  float *ks0, *ks1, *ks2, *ks3, *ks4;
  float *vs0, *vs1, *vs2, *vs3, *vs4;
};

template <typename T>
__device__ __forceinline__ T select5(int32_t layer, T a0, T a1, T a2, T a3, T a4) {
  return (layer == 0)
             ? a0
             : ((layer == 1) ? a1 : ((layer == 2) ? a2 : ((layer == 3) ? a3 : a4)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
  }
  return v;
}

__device__ __forceinline__ int8_t quant_i8(float x) {
  const float q = fminf(fmaxf(rintf(x), -127.0f), 127.0f);
  return static_cast<int8_t>(static_cast<int32_t>(q));
}

__device__ __forceinline__ uint16_t pack_i8x2(int8_t a, int8_t b) {
  return static_cast<uint16_t>((static_cast<uint32_t>(a) & 0xFFu) |
                               ((static_cast<uint32_t>(b) & 0xFFu) << 8));
}

__device__ __forceinline__ uint8_t fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) return 0u;
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

template <OnecatKvCodec kCodec, int kHeadDim>
__device__ __forceinline__ void ctx_kv_write_one_warp(
    const __half* __restrict__ k_src, const __half* __restrict__ v_src,
    const __half* __restrict__ knw, void* __restrict__ kc,
    void* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs,
    const float* __restrict__ cs, int64_t slot_head, float rms_eps,
    int32_t lane) {
  static_assert(kHeadDim == 64 || kHeadDim == 128,
                "ctx_kv_write_one_warp supports head_dim in {64, 128}");
  const int64_t kv_base = slot_head * kHeadDim;

  if constexpr (kHeadDim == 64) {
    float k0 = __half2float(__ldg(k_src + lane));
    float k1 = __half2float(__ldg(k_src + 32 + lane));
    const __half vh0 = __ldg(v_src + lane);
    const __half vh1 = __ldg(v_src + 32 + lane);

    if (knw != nullptr) {
      const float sq = warp_sum(fmaf(k0, k0, k1 * k1));
      const float rstd = rsqrtf(sq * (1.0f / 64.0f) + rms_eps);
      k0 = k0 * rstd * __half2float(__ldg(knw + lane));
      k1 = k1 * rstd * __half2float(__ldg(knw + 32 + lane));
    }
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    const float rk0 = fmaf(k0, c, -k1 * s);
    const float rk1 = fmaf(k1, c, k0 * s);

    if constexpr (kCodec == ONECAT_KV_FP16) {
      auto* kd = static_cast<__half*>(kc) + kv_base;
      auto* vd = static_cast<__half*>(vc) + kv_base;
      kd[lane] = __float2half_rn(rk0);
      kd[32 + lane] = __float2half_rn(rk1);
      vd[lane] = vh0;
      vd[32 + lane] = vh1;
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const float k_amax = warp_max(fmaxf(fabsf(rk0), fabsf(rk1)));
      const float k_sc = fmaxf(k_amax * (1.0f / 127.0f), 1e-6f);
      const float k_inv = 1.0f / k_sc;
      auto* kd = static_cast<int8_t*>(kc) + kv_base;
      kd[lane] = quant_i8(rk0 * k_inv);
      kd[32 + lane] = quant_i8(rk1 * k_inv);
      if (lane == 0) ks[slot_head] = k_sc;

      const float v0 = __half2float(vh0);
      const float v1 = __half2float(vh1);
      const float v_amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
      const float v_sc = fmaxf(v_amax * (1.0f / 127.0f), 1e-6f);
      const float v_inv = 1.0f / v_sc;
      auto* vd = static_cast<int8_t*>(vc) + kv_base;
      vd[lane] = quant_i8(v0 * v_inv);
      vd[32 + lane] = quant_i8(v1 * v_inv);
      if (lane == 0) vs[slot_head] = v_sc;
    } else {
      const float k_amax = warp_max(fmaxf(fabsf(rk0), fabsf(rk1)));
      const float k_sc = fmaxf(k_amax * (1.0f / 448.0f), 1e-6f);
      const float k_inv = 1.0f / k_sc;
      auto* kd = static_cast<uint8_t*>(kc) + kv_base;
      kd[lane] = fp32_to_fp8_e4m3fn(rk0 * k_inv);
      kd[32 + lane] = fp32_to_fp8_e4m3fn(rk1 * k_inv);
      if (lane == 0) ks[slot_head] = k_sc;

      const float v0 = __half2float(vh0);
      const float v1 = __half2float(vh1);
      const float v_amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
      const float v_sc = fmaxf(v_amax * (1.0f / 448.0f), 1e-6f);
      const float v_inv = 1.0f / v_sc;
      auto* vd = static_cast<uint8_t*>(vc) + kv_base;
      vd[lane] = fp32_to_fp8_e4m3fn(v0 * v_inv);
      vd[32 + lane] = fp32_to_fp8_e4m3fn(v1 * v_inv);
      if (lane == 0) vs[slot_head] = v_sc;
    }
  } else {
    const half2 kh0 = __ldg(reinterpret_cast<const half2*>(k_src) + lane);
    const half2 kh1 = __ldg(reinterpret_cast<const half2*>(k_src) + 32 + lane);
    const half2 vh0 = __ldg(reinterpret_cast<const half2*>(v_src) + lane);
    const half2 vh1 = __ldg(reinterpret_cast<const half2*>(v_src) + 32 + lane);
    const float2 kf0 = __half22float2(kh0);
    const float2 kf1 = __half22float2(kh1);
    float k0 = kf0.x, k1 = kf0.y, k2 = kf1.x, k3 = kf1.y;

    if (knw != nullptr) {
      const float sq = warp_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
      const float rstd = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
      const float2 w0 =
          __half22float2(__ldg(reinterpret_cast<const half2*>(knw) + lane));
      const float2 w1 =
          __half22float2(__ldg(reinterpret_cast<const half2*>(knw) + 32 + lane));
      k0 *= rstd * w0.x;
      k1 *= rstd * w0.y;
      k2 *= rstd * w1.x;
      k3 *= rstd * w1.y;
    }
    const float2 c01 = __ldg(reinterpret_cast<const float2*>(cs) + lane);
    const float2 s01 = __ldg(reinterpret_cast<const float2*>(cs) + 32 + lane);
    const float rk0 = fmaf(k0, c01.x, -k2 * s01.x);
    const float rk1 = fmaf(k1, c01.y, -k3 * s01.y);
    const float rk2 = fmaf(k2, c01.x, k0 * s01.x);
    const float rk3 = fmaf(k3, c01.y, k1 * s01.y);

    if constexpr (kCodec == ONECAT_KV_FP16) {
      auto* kd = reinterpret_cast<half2*>(static_cast<__half*>(kc) + kv_base);
      auto* vd = reinterpret_cast<half2*>(static_cast<__half*>(vc) + kv_base);
      kd[lane] = __floats2half2_rn(rk0, rk1);
      kd[32 + lane] = __floats2half2_rn(rk2, rk3);
      vd[lane] = vh0;
      vd[32 + lane] = vh1;
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const float k_amax = warp_max(
          fmaxf(fmaxf(fabsf(rk0), fabsf(rk1)), fmaxf(fabsf(rk2), fabsf(rk3))));
      const float k_sc = fmaxf(k_amax * (1.0f / 127.0f), 1e-6f);
      const float k_inv = 1.0f / k_sc;
      auto* kd = reinterpret_cast<uint16_t*>(static_cast<int8_t*>(kc) + kv_base);
      kd[lane] = pack_i8x2(quant_i8(rk0 * k_inv), quant_i8(rk1 * k_inv));
      kd[32 + lane] = pack_i8x2(quant_i8(rk2 * k_inv), quant_i8(rk3 * k_inv));
      if (lane == 0) ks[slot_head] = k_sc;

      const float2 vf0 = __half22float2(vh0);
      const float2 vf1 = __half22float2(vh1);
      const float v_amax = warp_max(fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)),
                                          fmaxf(fabsf(vf1.x), fabsf(vf1.y))));
      const float v_sc = fmaxf(v_amax * (1.0f / 127.0f), 1e-6f);
      const float v_inv = 1.0f / v_sc;
      auto* vd = reinterpret_cast<uint16_t*>(static_cast<int8_t*>(vc) + kv_base);
      vd[lane] = pack_i8x2(quant_i8(vf0.x * v_inv), quant_i8(vf0.y * v_inv));
      vd[32 + lane] = pack_i8x2(quant_i8(vf1.x * v_inv), quant_i8(vf1.y * v_inv));
      if (lane == 0) vs[slot_head] = v_sc;
    } else {
      const float k_amax = warp_max(
          fmaxf(fmaxf(fabsf(rk0), fabsf(rk1)), fmaxf(fabsf(rk2), fabsf(rk3))));
      const float k_sc = fmaxf(k_amax * (1.0f / 448.0f), 1e-6f);
      const float k_inv = 1.0f / k_sc;
      auto* kd = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(kc) + kv_base);
      const uint8_t q0 = fp32_to_fp8_e4m3fn(rk0 * k_inv);
      const uint8_t q1 = fp32_to_fp8_e4m3fn(rk1 * k_inv);
      const uint8_t q2 = fp32_to_fp8_e4m3fn(rk2 * k_inv);
      const uint8_t q3 = fp32_to_fp8_e4m3fn(rk3 * k_inv);
      kd[lane] = static_cast<uint16_t>(q0 | (static_cast<uint32_t>(q1) << 8));
      kd[32 + lane] = static_cast<uint16_t>(q2 | (static_cast<uint32_t>(q3) << 8));
      if (lane == 0) ks[slot_head] = k_sc;

      const float2 vf0 = __half22float2(vh0);
      const float2 vf1 = __half22float2(vh1);
      const float v_amax = warp_max(fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)),
                                          fmaxf(fabsf(vf1.x), fabsf(vf1.y))));
      const float v_sc = fmaxf(v_amax * (1.0f / 448.0f), 1e-6f);
      const float v_inv = 1.0f / v_sc;
      auto* vd = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(vc) + kv_base);
      const uint8_t u0 = fp32_to_fp8_e4m3fn(vf0.x * v_inv);
      const uint8_t u1 = fp32_to_fp8_e4m3fn(vf0.y * v_inv);
      const uint8_t u2 = fp32_to_fp8_e4m3fn(vf1.x * v_inv);
      const uint8_t u3 = fp32_to_fp8_e4m3fn(vf1.y * v_inv);
      vd[lane] = static_cast<uint16_t>(u0 | (static_cast<uint32_t>(u1) << 8));
      vd[32 + lane] = static_cast<uint16_t>(u2 | (static_cast<uint32_t>(u3) << 8));
      if (lane == 0) vs[slot_head] = v_sc;
    }
  }
}

template <OnecatKvCodec kCodec, int kHeadDim>
__global__ __launch_bounds__(32, 16) void ctx_kv_norm_rope_write_5l_quant_kernel(
    const __half* __restrict__ ctx_kv_all, CtxKvQuant5LPod pod,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, int32_t num_tokens,
    int32_t num_kv_heads, float rms_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t lh = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;
  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;

  const int32_t layer = lh / num_kv_heads;
  const int32_t head = lh - layer * num_kv_heads;
  const int32_t kv_dim = num_kv_heads * kHeadDim;
  const int64_t row_base =
      static_cast<int64_t>(tok) * (5 * 2 * kv_dim) +
      static_cast<int64_t>(layer) * (2 * kv_dim);
  const __half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * kHeadDim;
  const __half* v_src = k_src + kv_dim;
  const int32_t pos = __ldg(positions + tok);
  const float* cs = cos_sin_cache + static_cast<int64_t>(pos) * kHeadDim;
  const int64_t slot_head = static_cast<int64_t>(slot) * num_kv_heads + head;

  const __half* knw = select5(layer, pod.kn0, pod.kn1, pod.kn2, pod.kn3, pod.kn4);
  void* kc = select5(layer, pod.kc0, pod.kc1, pod.kc2, pod.kc3, pod.kc4);
  void* vc = select5(layer, pod.vc0, pod.vc1, pod.vc2, pod.vc3, pod.vc4);
  float* ks = select5(layer, pod.ks0, pod.ks1, pod.ks2, pod.ks3, pod.ks4);
  float* vs = select5(layer, pod.vs0, pod.vs1, pod.vs2, pod.vs3, pod.vs4);

  ctx_kv_write_one_warp<kCodec, kHeadDim>(k_src, v_src, knw, kc, vc, ks, vs, cs,
                                          slot_head, rms_eps, lane);
}

template <OnecatKvCodec kCodec, int kHeadDim>
__global__ __launch_bounds__(32, 16) void ctx_kv_norm_rope_write_1l_quant_kernel(
    const __half* __restrict__ ctx_kv_all, const __half* __restrict__ knw,
    void* __restrict__ kc, void* __restrict__ vc, float* __restrict__ ks,
    float* __restrict__ vs, const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, int32_t layer, int32_t num_layers,
    int32_t num_tokens, int32_t num_kv_heads, float rms_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || head >= num_kv_heads) return;
  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;

  const int32_t kv_dim = num_kv_heads * kHeadDim;
  const int64_t row_base =
      static_cast<int64_t>(tok) * (static_cast<int64_t>(num_layers) * 2 * kv_dim) +
      static_cast<int64_t>(layer) * (2 * kv_dim);
  const __half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * kHeadDim;
  const __half* v_src = k_src + kv_dim;
  const int32_t pos = __ldg(positions + tok);
  const float* cs = cos_sin_cache + static_cast<int64_t>(pos) * kHeadDim;
  const int64_t slot_head = static_cast<int64_t>(slot) * num_kv_heads + head;

  ctx_kv_write_one_warp<kCodec, kHeadDim>(k_src, v_src, knw, kc, vc, ks, vs, cs,
                                          slot_head, rms_eps, lane);
}

template <OnecatKvCodec kCodec, int kHeadDim>
inline OnecatStatus launch_ctx_kv_quant(const OnecatSpecCtxKvWriteDesc* desc,
                                        float* const* k_scale_ptrs,
                                        float* const* v_scale_ptrs,
                                        int32_t num_layers,
                                        cudaStream_t cu_stream) {
  if (num_layers == 5) {
    CtxKvQuant5LPod pod{};
    pod.kn0 = static_cast<const __half*>(desc->k_norm_ptrs[0]);
    pod.kn1 = static_cast<const __half*>(desc->k_norm_ptrs[1]);
    pod.kn2 = static_cast<const __half*>(desc->k_norm_ptrs[2]);
    pod.kn3 = static_cast<const __half*>(desc->k_norm_ptrs[3]);
    pod.kn4 = static_cast<const __half*>(desc->k_norm_ptrs[4]);
    pod.kc0 = desc->k_cache_ptrs[0];
    pod.kc1 = desc->k_cache_ptrs[1];
    pod.kc2 = desc->k_cache_ptrs[2];
    pod.kc3 = desc->k_cache_ptrs[3];
    pod.kc4 = desc->k_cache_ptrs[4];
    pod.vc0 = desc->v_cache_ptrs[0];
    pod.vc1 = desc->v_cache_ptrs[1];
    pod.vc2 = desc->v_cache_ptrs[2];
    pod.vc3 = desc->v_cache_ptrs[3];
    pod.vc4 = desc->v_cache_ptrs[4];
    if (k_scale_ptrs != nullptr && v_scale_ptrs != nullptr) {
      pod.ks0 = k_scale_ptrs[0];
      pod.ks1 = k_scale_ptrs[1];
      pod.ks2 = k_scale_ptrs[2];
      pod.ks3 = k_scale_ptrs[3];
      pod.ks4 = k_scale_ptrs[4];
      pod.vs0 = v_scale_ptrs[0];
      pod.vs1 = v_scale_ptrs[1];
      pod.vs2 = v_scale_ptrs[2];
      pod.vs3 = v_scale_ptrs[3];
      pod.vs4 = v_scale_ptrs[4];
    }
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(5 * desc->num_kv_heads), 1u);
    ctx_kv_norm_rope_write_5l_quant_kernel<kCodec, kHeadDim>
        <<<grid, 32u, 0, cu_stream>>>(
            static_cast<const __half*>(desc->ctx_kv_all), pod,
            static_cast<const float*>(desc->cos_sin_cache), desc->positions,
            desc->slot_mapping, desc->num_tokens, desc->num_kv_heads,
            desc->rms_eps);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_spec_ctx_kv_norm_rope_write_quant");
  }
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(desc->num_kv_heads), 1u);
  for (int32_t l = 0; l < num_layers; ++l) {
    ctx_kv_norm_rope_write_1l_quant_kernel<kCodec, kHeadDim>
        <<<grid, 32u, 0, cu_stream>>>(
            static_cast<const __half*>(desc->ctx_kv_all),
            static_cast<const __half*>(desc->k_norm_ptrs[l]),
            desc->k_cache_ptrs[l], desc->v_cache_ptrs[l],
            (k_scale_ptrs != nullptr) ? k_scale_ptrs[l] : nullptr,
            (v_scale_ptrs != nullptr) ? v_scale_ptrs[l] : nullptr,
            static_cast<const float*>(desc->cos_sin_cache), desc->positions,
            desc->slot_mapping, l, num_layers, desc->num_tokens,
            desc->num_kv_heads, desc->rms_eps);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_spec_ctx_kv_norm_rope_write_quant(generic)");
}


inline OnecatStatus dispatch_ctx_kv_quant(const OnecatSpecCtxKvWriteDesc* desc,
                                          float* const* k_scale_ptrs,
                                          float* const* v_scale_ptrs,
                                          int32_t head_dim,
                                          OnecatKvCodec kv_codec,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_ctx_kv_norm_rope_write_quant: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_kv_heads = desc->num_kv_heads;
  const int32_t num_layers = (desc->num_layers > 0) ? desc->num_layers : 5;
  if (num_tokens == 0) return ONECAT_OK;
  if (desc->ctx_kv_all == nullptr || desc->k_norm_ptrs == nullptr ||
      desc->k_cache_ptrs == nullptr || desc->v_cache_ptrs == nullptr ||
      desc->cos_sin_cache == nullptr || desc->positions == nullptr ||
      desc->slot_mapping == nullptr || num_tokens < 0 || num_kv_heads <= 0 ||
      (head_dim != 64 && head_dim != 128)) {
    onecat::detail::set_last_error(
        "onecat_spec_ctx_kv_norm_rope_write_quant: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool needs_scales = (kv_codec != ONECAT_KV_FP16);
  if (needs_scales && (k_scale_ptrs == nullptr || v_scale_ptrs == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_spec_ctx_kv_norm_rope_write_quant: null scale_ptrs");
    return ONECAT_ERR_INVALID_ARG;
  }
  for (int32_t l = 0; l < num_layers; ++l) {
    if (desc->k_cache_ptrs[l] == nullptr || desc->v_cache_ptrs[l] == nullptr ||
        (needs_scales &&
         (k_scale_ptrs[l] == nullptr || v_scale_ptrs[l] == nullptr))) {
      onecat::detail::set_last_error(
          "onecat_spec_ctx_kv_norm_rope_write_quant: null layer pointer");
      return ONECAT_ERR_INVALID_ARG;
    }
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_spec_ctx_kv_norm_rope_write_quant");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  switch (kv_codec) {
    case ONECAT_KV_FP16:
      return (head_dim == 64)
                 ? launch_ctx_kv_quant<ONECAT_KV_FP16, 64>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream)
                 : launch_ctx_kv_quant<ONECAT_KV_FP16, 128>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return (head_dim == 64)
                 ? launch_ctx_kv_quant<ONECAT_KV_INT8_PER_TOKEN_HEAD, 64>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream)
                 : launch_ctx_kv_quant<ONECAT_KV_INT8_PER_TOKEN_HEAD, 128>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return (head_dim == 64)
                 ? launch_ctx_kv_quant<ONECAT_KV_FP8_E4M3, 64>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream)
                 : launch_ctx_kv_quant<ONECAT_KV_FP8_E4M3, 128>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_spec_ctx_kv_norm_rope_write_quant: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::sm70::ctx_kv_detail

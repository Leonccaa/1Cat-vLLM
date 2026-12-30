// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: Common MLA Indexer & V4.1 Device Helpers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include "kernels/common/core_common.cuh"

#include <mma.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>

// ============================================================================
// Canonical SM70 Primitives Imported from sm70_common.cuh (lmem == 0)
// ============================================================================

using onecat::sm70::bf16x2_to_f32x2;
using onecat::sm70::float_to_ordered_u32;
using onecat::sm70::warp_reduce_sum;

template <int kWarps>
static __device__ __forceinline__ float v41_block_reduce_sum(float val,
                                                             float* s_red) {
  return onecat::sm70::block_reduce_sum<kWarps>(val, s_red);
}

static __device__ __forceinline__ float v41_sigmoid_f32(float x) {
  return onecat::sm70::sigmoid_f32(x);
}


static __device__ __forceinline__ float v41_attn_fp8_round(float value) {
  const float magnitude = fminf(fabsf(value), 448.0f);
  float rounded;
  if (magnitude < 0x1p-6f) {
    rounded = static_cast<float>(__float2int_rn(magnitude * 512.0f)) * 0x1p-9f;
  } else {
    const unsigned exponent = (__float_as_uint(magnitude) >> 23) & 255u;
    const float step = __uint_as_float((exponent - 3u) << 23);
    const float reciprocal = __uint_as_float((257u - exponent) << 23);
    rounded = static_cast<float>(__float2int_rn(magnitude * reciprocal)) * step;
  }
  return copysignf(rounded, value);
}

namespace onecat::mla_detail {

// SM count and compute capability of a device. Launch paths ask for them on every call, so the
// driver is asked once per device and process. Lock-free: threads that race on the first call
// of a device each query it and store the same word. A device that cannot be queried is an
// error and is not cached; a device id beyond the table is queried on every call.
struct V41DeviceCaps {
  int32_t sm_count;
  int32_t capability_major;
  int32_t capability_minor;
};
inline constexpr int kV41DeviceCapsSlots = 16;

inline OnecatStatus v41_device_caps_cached(int dev_id, V41DeviceCaps* out) {
  // One word per device: SM count | major << 32 | minor << 48; 0 = not asked yet.
  static std::atomic<uint64_t> cache[kV41DeviceCapsSlots]{};
  const bool has_slot = dev_id >= 0 && dev_id < kV41DeviceCapsSlots;
  uint64_t word = has_slot ? cache[dev_id].load(std::memory_order_relaxed) : 0u;
  if (word == 0u) {
    int32_t sms = 0;
    int major = 0;
    int minor = 0;
    OnecatStatus status = onecat::detail::device_sm_count(dev_id, &sms);
    if (status == ONECAT_OK) {
      status = onecat::detail::check_cuda(
          cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id),
          "v41_device_caps_cached");
    }
    if (status == ONECAT_OK) {
      status = onecat::detail::check_cuda(
          cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id),
          "v41_device_caps_cached");
    }
    if (status != ONECAT_OK) {
      return status;
    }
    word = static_cast<uint64_t>(sms) | static_cast<uint64_t>(major) << 32 |
           static_cast<uint64_t>(minor) << 48;
    if (has_slot) {
      cache[dev_id].store(word, std::memory_order_relaxed);
    }
  }
  out->sm_count = static_cast<int32_t>(word & 0xffffffffu);
  out->capability_major = static_cast<int32_t>((word >> 32) & 0xffffu);
  out->capability_minor = static_cast<int32_t>(word >> 48);
  return ONECAT_OK;
}

}  // namespace onecat::mla_detail


namespace onecat::mla_detail {

// Writes the cache row (physical block * comp_bs + offset in the block) of the compressed (latent)
// entry `entry` of a top-k list to `*row` and returns true; returns false and leaves `*row` alone
// when the token must skip it: `entry` outside [0, comp_limit) (-1 and future positions), a logical
// block past the table width or an unmapped block. The one rule of the latent kernels; the
// row is 64-bit because the kernel multiplies it by the 512-wide latent.
static __device__ __forceinline__ bool mla_comp_row(const int32_t* seq_bt, int32_t entry,
                                                    int32_t comp_limit, int32_t comp_bs,
                                                    int32_t max_blocks_per_seq, int64_t* row) {
  if (entry < 0 || entry >= comp_limit) return false;
  const int32_t lb = entry / comp_bs;
  const int32_t off = entry - lb * comp_bs;
  if (lb < 0 || lb >= max_blocks_per_seq) return false;
  const int32_t pb = __ldg(seq_bt + lb);
  if (pb < 0) return false;
  *row = static_cast<int64_t>(pb) * comp_bs + off;
  return true;
}

// Per-64-group INT8 latent/pool rows (`onecat_attn_paged_latent_write_int8`)
// dequantised to FP16 pairs, in two variants. This one is exact: FP32 product
// of code and scale, one rounding step to FP16. (The DCP attention does not use
// it: mla_dcp_int8_common.cuh has its own dequant_i8x8_to_h2x4, a PRMT variant
// like `dequant_i8x8_fast` below, but with the fast range up to |scale| 32768.)
// `dequant_i8x8_half` below is the one of the INT8 indexer and the latent
// attention: it rounds the scale to FP16 first, so a row
// can differ from this variant in the last FP16 bit. Scales outside
// [1e-4, 511.75] take this variant: `dequant_i8x8_fast` tests for them itself,
// the four-head indexer (mla_indexer_h4.cuh) around `dequant_i8x8_half`.
static __device__ __forceinline__ uint4 dequant_i8x8_exact(uint2 raw8,
                                                             float sc) {
  const int32_t w0 = static_cast<int32_t>(raw8.x),
                w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(float(int8_t(w0 & 0xFF)) * sc,
                                     float(int8_t((w0 >> 8) & 0xFF)) * sc);
  const half2 h1 = __floats2half2_rn(float(int8_t((w0 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w0 >> 24) & 0xFF)) * sc);
  const half2 h2 = __floats2half2_rn(float(int8_t(w1 & 0xFF)) * sc,
                                     float(int8_t((w1 >> 8) & 0xFF)) * sc);
  const half2 h3 = __floats2half2_rn(float(int8_t((w1 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w1 >> 24) & 0xFF)) * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

OnecatStatus launch_v41_mhc_transition_sh5(
    const void* prev_block_out, float* hidden_inout_fp32,
    const float* prev_post_fp32, const float* prev_comb_fp32,
    const float* collapse_pre_fp32, float* collapse_cbuf_fp32,
    float* collapse_inv_rms_fp32, const void* next_fn_weight_fp16,
    const float* next_scale_fp32, const float* next_base_fp32,
    float* out_pre_fp32, float* out_post_fp32, float* out_comb_fp32,
    float* ws_mixes_fp32, int32_t num_tokens, int32_t hidden_size,
    bool prev_block_out_fp32, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters, cudaStream_t cu_stream);

OnecatStatus launch_v41_mhc_transition_proj80(
    const void* prev_block_out, float* hidden_inout_fp32,
    const float* prev_post_fp32, const float* prev_comb_fp32,
    const float* collapse_pre_fp32, const void* collapse_norm_w_fp16,
    void* collapse_out_fp16, float* collapse_cbuf_fp32,
    const void* next_fn_weight_fp16, const float* next_scale_fp32,
    const float* next_base_fp32, float* out_pre_fp32, float* out_post_fp32,
    float* out_comb_fp32, float* ws_mixes_fp32, int32_t num_tokens,
    bool prev_block_out_fp32, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters, cudaStream_t cu_stream);

OnecatStatus try_launch_v41_mhc_transition_smem4(
    const OnecatHcTransitionDesc* desc, int dev_id, cudaStream_t cu_stream);

OnecatStatus try_launch_v41_mhc_expand_prefill_h5120(
    const OnecatHcCollapseExpandDesc* desc, cudaStream_t cu_stream);

OnecatStatus try_launch_v41_mhc_collapse_norm_prefill_h5120(
    const OnecatHcCollapseExpandDesc* desc, int dev_id, cudaStream_t cu_stream);

// Whether `scale` is in the range `dequant_i8x8_half` is meant for.
static __device__ __forceinline__ bool scale_fits_half(float scale) {
  const float asc = fabsf(scale);
  return asc >= 1e-4f && asc <= 511.75f;
}

// Fast zero-I2F PRMT + FP16 HADD2/HMUL2 dequant of 8 signed int8s -> 4x half2.
// Exact for all int8 in [-128, 127]: (u8 ^ 0x80) placed into FP16 1024.0 mantissa,
// minus 1152.0 (0xE480), times FP16 scale (the scale is rounded to FP16 first).
// Scales with |scale| outside [1e-4, 511.75] take the exact variant above.
// Used by the INT8 indexer and the INT8 latent attention, not by the DCP attention.
static __device__ __forceinline__ uint4 dequant_i8x8_half(uint2 raw8, half2 sc2) {
  const uint32_t u0 = raw8.x ^ 0x80808080u;
  const uint32_t u1 = raw8.y ^ 0x80808080u;
  const uint32_t exp1024 = 0x64006400u;
  uint32_t p0, p1, p2, p3;
  asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
  const half2 bias = __half2half2(__ushort_as_half(0xE480u));
  const half2 h0 =
      __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
  const half2 h1 =
      __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
  const half2 h2 =
      __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
  const half2 h3 =
      __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

static __device__ __forceinline__ uint4 dequant_i8x8_fast(uint2 raw8,
                                                       float scale) {
  return scale_fits_half(scale)
             ? dequant_i8x8_half(raw8, __float2half2_rn(scale))
             : dequant_i8x8_exact(raw8, scale);
}

}  // namespace onecat::mla_detail

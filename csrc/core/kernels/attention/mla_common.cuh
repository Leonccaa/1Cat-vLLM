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

}  // namespace onecat::mla_detail

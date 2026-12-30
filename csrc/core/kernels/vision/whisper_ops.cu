// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT 2.1.0 — Portable Core Audio/Vision Conv1d Im2Col & Single-Query Decode Attention (lmem == 0B).
//
// Kernels:
//   1. onecat_vision_conv1d_im2col_s2_fp16:
//        Conv1d(k=3, stride=2, pad=1) im2col directly on GPU (`[t_in, C] -> [t_out, 3*C]`).
//   2. onecat_vision_attn_decode_fp16:
//        Single-query multi-head FP16 decode attention with exact FP32 online softmax:
//        `q[H, D], k[seq_kv, H, D], v[seq_kv, H, D] -> out[H, D]` (head_dim <= 128).
//        Reused for both causal decoder self-attention and encoder cross-attention.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_vision.h"

#include <cfloat>
#include <cmath>

namespace {

inline OnecatStatus check_vision_audio_launch(const char* what) {
  return onecat::detail::check_cuda(cudaGetLastError(), what, 0);
}

__global__ __launch_bounds__(256) void vision_conv1d_im2col_s2_fp16_kernel(
    const half* __restrict__ input, half* __restrict__ output, int32_t t_in, int32_t t_out,
    int32_t channels) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= t_out) return;
  const int64_t row_base = static_cast<int64_t>(t) * static_cast<int64_t>(channels) * 3;
  const half zero_h = __float2half(0.0f);
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < channels;
       c += static_cast<int32_t>(blockDim.x)) {
#pragma unroll
    for (int32_t dt = 0; dt < 3; ++dt) {
      const int32_t src_t = t * 2 + dt - 1;
      const half val =
          (src_t >= 0 && src_t < t_in)
              ? input[static_cast<int64_t>(src_t) * static_cast<int64_t>(channels) + c]
              : zero_h;
      output[row_base + static_cast<int64_t>(dt) * static_cast<int64_t>(channels) + c] = val;
    }
  }
}

__global__ __launch_bounds__(256) void vision_attn_decode_fp16_kernel(
    const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
    half* __restrict__ output, int32_t seq_kv, int32_t num_heads, int32_t head_dim,
    float softmax_scale) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  if (h >= num_heads) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);  // 0..7
  constexpr int32_t kNumWarps = 8;

  const int32_t c0 = lane;
  const int32_t c1 = lane + 32;
  const int32_t c2 = lane + 64;
  const int32_t c3 = lane + 96;

  const int64_t h_off = static_cast<int64_t>(h) * static_cast<int64_t>(head_dim);
  const int64_t stride_t = static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);

  const float q0 = (c0 < head_dim) ? __half2float(q[h_off + c0]) : 0.0f;
  const float q1 = (c1 < head_dim) ? __half2float(q[h_off + c1]) : 0.0f;
  const float q2 = (c2 < head_dim) ? __half2float(q[h_off + c2]) : 0.0f;
  const float q3 = (c3 < head_dim) ? __half2float(q[h_off + c3]) : 0.0f;

  float m_w = -FLT_MAX;
  float l_w = 0.0f;
  float a0 = 0.0f;
  float a1 = 0.0f;
  float a2 = 0.0f;
  float a3 = 0.0f;

  for (int32_t t = warp; t < seq_kv; t += kNumWarps) {
    const int64_t base = static_cast<int64_t>(t) * stride_t + h_off;
    float dot = 0.0f;
    if (c0 < head_dim) dot += q0 * __half2float(k[base + c0]);
    if (c1 < head_dim) dot += q1 * __half2float(k[base + c1]);
    if (c2 < head_dim) dot += q2 * __half2float(k[base + c2]);
    if (c3 < head_dim) dot += q3 * __half2float(k[base + c3]);

#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }

    const float score = dot * softmax_scale;
    const float m_new = fmaxf(m_w, score);
    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    const float p = expf(score - m_new);
    l_w = l_w * alpha + p;
    if (c0 < head_dim) a0 = a0 * alpha + p * __half2float(v[base + c0]);
    if (c1 < head_dim) a1 = a1 * alpha + p * __half2float(v[base + c1]);
    if (c2 < head_dim) a2 = a2 * alpha + p * __half2float(v[base + c2]);
    if (c3 < head_dim) a3 = a3 * alpha + p * __half2float(v[base + c3]);
    m_w = m_new;
  }

  __shared__ float s_m[kNumWarps];
  __shared__ float s_l[kNumWarps];
  __shared__ float s_a[kNumWarps][128];

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  if (c0 < head_dim) s_a[warp][c0] = a0;
  if (c1 < head_dim) s_a[warp][c1] = a1;
  if (c2 < head_dim) s_a[warp][c2] = a2;
  if (c3 < head_dim) s_a[warp][c3] = a3;
  __syncthreads();

  if (warp == 0) {
    float m_tot = -FLT_MAX;
#pragma unroll
    for (int32_t w = 0; w < kNumWarps; ++w) {
      if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float l_tot = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;
    float o3 = 0.0f;
#pragma unroll
    for (int32_t w = 0; w < kNumWarps; ++w) {
      if (s_l[w] > 0.0f) {
        const float factor = expf(s_m[w] - m_tot);
        l_tot += s_l[w] * factor;
        if (c0 < head_dim) o0 += s_a[w][c0] * factor;
        if (c1 < head_dim) o1 += s_a[w][c1] * factor;
        if (c2 < head_dim) o2 += s_a[w][c2] * factor;
        if (c3 < head_dim) o3 += s_a[w][c3] * factor;
      }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    if (c0 < head_dim) output[h_off + c0] = __float2half(o0 * inv_l);
    if (c1 < head_dim) output[h_off + c1] = __float2half(o1 * inv_l);
    if (c2 < head_dim) output[h_off + c2] = __float2half(o2 * inv_l);
    if (c3 < head_dim) output[h_off + c3] = __float2half(o3 * inv_l);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_vision_conv1d_im2col_s2_fp16(
    const void* input, void* output, int32_t t_in, int32_t t_out, int32_t channels,
    OnecatStream stream) {
  if (input == nullptr || output == nullptr || t_in < 0 || t_out < 0 || channels <= 0) {
    onecat::detail::set_last_error("vision_conv1d_im2col_s2_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (t_out == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_conv1d_im2col_s2_fp16");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  vision_conv1d_im2col_s2_fp16_kernel<<<t_out, 256, 0, cu>>>(
      static_cast<const half*>(input), static_cast<half*>(output), t_in, t_out, channels);
  return check_vision_audio_launch("vision_conv1d_im2col_s2_fp16_kernel");
}

extern "C" OnecatStatus onecat_vision_attn_decode_fp16(
    const void* q, const void* k, const void* v, void* output, int32_t seq_kv, int32_t num_heads,
    int32_t head_dim, float softmax_scale, OnecatStream stream) {
  if (q == nullptr || k == nullptr || v == nullptr || output == nullptr || seq_kv <= 0 ||
      num_heads <= 0 || head_dim <= 0 || head_dim > 128) {
    onecat::detail::set_last_error("vision_attn_decode_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_attn_decode_fp16");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  vision_attn_decode_fp16_kernel<<<num_heads, 256, 0, cu>>>(
      static_cast<const half*>(q), static_cast<const half*>(k), static_cast<const half*>(v),
      static_cast<half*>(output), seq_kv, num_heads, head_dim, softmax_scale);
  return check_vision_audio_launch("vision_attn_decode_fp16_kernel");
}

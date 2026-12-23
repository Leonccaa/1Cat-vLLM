// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Portable Core Kernels for 3D Video VAE & FP32 Audio VAE:
//   - Per-frame Temporal-Isolated GroupNorm + optional SiLU (NDHWC FP16)
//   - Causal-temporal + reflect-spatial 3D im2col (NDHWC FP16 -> GEMM)
//   - Indexed row scatter / accumulate-add (FP16)
//   - Exact FP32 1D Conv & Transposed Conv (dense cuBLAS SGEMM + depthwise)
//   - Exact FP32 Snake / SnakeBeta activation
// STRICT HYGIENE: Zero Torch / Python / cuDNN / getenv; lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_vision.h"

#include <cmath>
#include <cstdint>

namespace {
using onecat::detail::unwrap_cublas;
using onecat::detail::unwrap_stream;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

__device__ __forceinline__ int reflect_index(int idx, int limit) {
  if (limit <= 1) return 0;
  while (idx < 0 || idx >= limit) {
    if (idx < 0) idx = -idx;
    if (idx >= limit) idx = 2 * limit - 2 - idx;
  }
  return idx;
}

__global__ __launch_bounds__(256) void scatter_rows_fp16_kernel(
    const half* __restrict__ src, const int32_t* __restrict__ dst_indices,
    half* __restrict__ dst, int32_t num_rows, int32_t dst_rows,
    int32_t hidden_size, bool accumulate) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= num_rows) return;
  const int32_t dst_row = dst_indices[i];
  if (dst_row < 0 || dst_row >= dst_rows) return;
  const half* s = src + static_cast<int64_t>(i) * hidden_size;
  half* d = dst + static_cast<int64_t>(dst_row) * hidden_size;
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < hidden_size;
       c += blockDim.x) {
    if (accumulate) {
      d[c] = __float2half_rn(__half2float(d[c]) + __half2float(s[c]));
    } else {
      d[c] = s[c];
    }
  }
}

__global__ __launch_bounds__(256) void temporal_gn_silu_fp16_kernel(
    const half* __restrict__ input, const half* __restrict__ gamma,
    const half* __restrict__ beta, half* __restrict__ output,
    int32_t spatial_size, int32_t channels, int32_t group_size, float eps,
    bool apply_silu) {
  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  const int32_t frame = static_cast<int32_t>(blockIdx.y);
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  const int32_t c_start = g * group_size;
  const int64_t frame_base =
      static_cast<int64_t>(frame) * spatial_size * channels;
  const int64_t total = static_cast<int64_t>(spatial_size) * group_size;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int64_t idx = threadIdx.x; idx < total; idx += 256) {
    const int64_t p = idx / group_size;
    const int32_t c = c_start + static_cast<int32_t>(idx - p * group_size);
    const float v = __half2float(input[frame_base + p * channels + c]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float mean = block_reduce_sum<8>(sum, s_sum) / static_cast<float>(total);
  const float mean_sq =
      block_reduce_sum<8>(sum_sq, s_sq) / static_cast<float>(total);
  const float var = fmaxf(mean_sq - mean * mean, 0.0f);
  const float inv_std = rsqrtf(var + eps);

  for (int64_t idx = threadIdx.x; idx < total; idx += 256) {
    const int64_t p = idx / group_size;
    const int32_t c = c_start + static_cast<int32_t>(idx - p * group_size);
    const int64_t off = frame_base + p * channels + c;
    float v = (__half2float(input[off]) - mean) * inv_std;
    if (gamma) v *= __half2float(__ldg(gamma + c));
    if (beta) v += __half2float(__ldg(beta + c));
    if (apply_silu) v = v / (1.0f + expf(-v));
    output[off] = __float2half_rn(v);
  }
}

__global__ __launch_bounds__(256) void pad3d_im2col_fp16_vec8_kernel(
    const half* __restrict__ input, half* __restrict__ output, int32_t in_t,
    int32_t in_h, int32_t in_w, int32_t channels, int32_t kt, int32_t kh,
    int32_t kw, int32_t stride_t, int32_t stride_h, int32_t stride_w,
    int32_t pad_t_front, int32_t pad_h_top, int32_t pad_w_left, int32_t out_h,
    int32_t out_w, int32_t out_row_start, int32_t out_row_count) {
  const int32_t local_row = static_cast<int32_t>(blockIdx.x);
  if (local_row >= out_row_count) return;
  const int32_t out_row = out_row_start + local_row;
  const int32_t ow = out_row % out_w;
  const int32_t tmp = out_row / out_w;
  const int32_t oh = tmp % out_h;
  const int32_t ot = tmp / out_h;

  const int32_t vec_c = channels >> 3;
  const int32_t taps = kt * kh * kw;
  const int32_t col_vecs = taps * vec_c;
  uint4* dst = reinterpret_cast<uint4*>(output) +
               static_cast<int64_t>(local_row) * col_vecs;
  const uint4* src = reinterpret_cast<const uint4*>(input);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int32_t base_t = ot * stride_t - pad_t_front;
  const int32_t base_h = oh * stride_h - pad_h_top;
  const int32_t base_w = ow * stride_w - pad_w_left;

  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < col_vecs;
       idx += 256) {
    const int32_t tap = idx / vec_c;
    const int32_t cv = idx - tap * vec_c;
    const int32_t dw = tap % kw;
    const int32_t tap_th = tap / kw;
    const int32_t dh = tap_th % kh;
    const int32_t dt = tap_th / kh;

    const int32_t it = base_t + dt;
    if (it < 0 || it >= in_t) {
      dst[idx] = z4;
    } else {
      const int32_t ih = reflect_index(base_h + dh, in_h);
      const int32_t iw = reflect_index(base_w + dw, in_w);
      const int64_t src_off =
          ((static_cast<int64_t>(it) * in_h + ih) * in_w + iw) * vec_c + cv;
      dst[idx] = __ldg(src + src_off);
    }
  }
}

__global__ __launch_bounds__(256) void pad3d_im2col_fp16_kernel(
    const half* __restrict__ input, half* __restrict__ output, int32_t in_t,
    int32_t in_h, int32_t in_w, int32_t channels, int32_t kt, int32_t kh,
    int32_t kw, int32_t stride_t, int32_t stride_h, int32_t stride_w,
    int32_t pad_t_front, int32_t pad_h_top, int32_t pad_w_left, int32_t out_h,
    int32_t out_w, int32_t out_row_start, int32_t out_row_count) {
  const int32_t local_row = static_cast<int32_t>(blockIdx.x);
  if (local_row >= out_row_count) return;
  const int32_t out_row = out_row_start + local_row;
  const int32_t ow = out_row % out_w;
  const int32_t tmp = out_row / out_w;
  const int32_t oh = tmp % out_h;
  const int32_t ot = tmp / out_h;

  const int32_t taps = kt * kh * kw;
  const int32_t col_width = taps * channels;
  half* dst = output + static_cast<int64_t>(local_row) * col_width;

  const int32_t base_t = ot * stride_t - pad_t_front;
  const int32_t base_h = oh * stride_h - pad_h_top;
  const int32_t base_w = ow * stride_w - pad_w_left;

  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < col_width;
       idx += 256) {
    const int32_t tap = idx / channels;
    const int32_t c = idx - tap * channels;
    const int32_t dw = tap % kw;
    const int32_t tap_th = tap / kw;
    const int32_t dh = tap_th % kh;
    const int32_t dt = tap_th / kh;

    const int32_t it = base_t + dt;
    if (it < 0 || it >= in_t) {
      dst[idx] = __float2half_rn(0.0f);
    } else {
      const int32_t ih = reflect_index(base_h + dh, in_h);
      const int32_t iw = reflect_index(base_w + dw, in_w);
      const int64_t src_off =
          ((static_cast<int64_t>(it) * in_h + ih) * in_w + iw) * channels + c;
      dst[idx] = input[src_off];
    }
  }
}

__global__ __launch_bounds__(256) void audio_conv1d_depthwise_f32_kernel(
    const float* __restrict__ input, const float* __restrict__ weight,
    const float* __restrict__ bias, float* __restrict__ output, int32_t batch,
    int32_t channels, int32_t in_len, int32_t out_len, int32_t kernel_size,
    int32_t stride, int32_t dilation, int32_t pad_left, bool replicate_pad,
    bool residual_add) {
  const int64_t total = static_cast<int64_t>(batch) * channels * out_len;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t o = static_cast<int32_t>(idx % out_len);
  const int64_t bc = idx / out_len;
  const int32_t c = static_cast<int32_t>(bc % channels);
  const float* x = input + bc * in_len;
  const float* w = weight + static_cast<int64_t>(c) * kernel_size;

  float acc = bias ? bias[c] : 0.0f;
  const int32_t base = o * stride - pad_left;
  for (int32_t k = 0; k < kernel_size; ++k) {
    int32_t pos = base + k * dilation;
    float xv = 0.0f;
    if (replicate_pad) {
      if (pos < 0) pos = 0;
      if (pos >= in_len) pos = in_len - 1;
      xv = x[pos];
    } else if (pos >= 0 && pos < in_len) {
      xv = x[pos];
    }
    acc = fmaf(xv, w[k], acc);
  }
  output[idx] = residual_add ? (output[idx] + acc) : acc;
}

__global__ __launch_bounds__(256) void audio_im2col_1d_f32_kernel(
    const float* __restrict__ input, float* __restrict__ col,
    int32_t in_channels, int32_t in_len, int32_t out_len, int32_t kernel_size,
    int32_t stride, int32_t dilation, int32_t pad_left, int32_t out_start,
    int32_t chunk_len, bool replicate_pad) {
  const int32_t k_total = in_channels * kernel_size;
  const int64_t total = static_cast<int64_t>(k_total) * chunk_len;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t lo = static_cast<int32_t>(idx % chunk_len);
  const int32_t row = static_cast<int32_t>(idx / chunk_len);
  const int32_t c = row / kernel_size;
  const int32_t k = row - c * kernel_size;
  int32_t pos = (out_start + lo) * stride - pad_left + k * dilation;
  float v = 0.0f;
  if (replicate_pad) {
    if (pos < 0) pos = 0;
    if (pos >= in_len) pos = in_len - 1;
    v = input[static_cast<int64_t>(c) * in_len + pos];
  } else if (pos >= 0 && pos < in_len) {
    v = input[static_cast<int64_t>(c) * in_len + pos];
  }
  // Row-major [k_total, chunk_len]
  col[idx] = v;
}

__global__ __launch_bounds__(256) void audio_add_bias_f32_kernel(
    float* __restrict__ dst, const float* __restrict__ src,
    const float* __restrict__ bias, int32_t channels, int32_t full_len,
    int32_t out_start, int32_t chunk_len, bool residual_add) {
  const int64_t total = static_cast<int64_t>(channels) * chunk_len;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t lo = static_cast<int32_t>(idx % chunk_len);
  const int32_t c = static_cast<int32_t>(idx / chunk_len);
  const int64_t d_off = static_cast<int64_t>(c) * full_len + out_start + lo;
  float v = src[idx] + (bias ? bias[c] : 0.0f);
  dst[d_off] = residual_add ? (dst[d_off] + v) : v;
}

__global__ __launch_bounds__(256) void audio_conv_transpose1d_depthwise_f32_kernel(
    const float* __restrict__ input, const float* __restrict__ weight,
    const float* __restrict__ bias, float* __restrict__ output, int32_t batch,
    int32_t channels, int32_t in_len, int32_t out_len, int32_t kernel_size,
    int32_t stride, int32_t pad_left, int32_t pre_rep, float output_scale) {
  const int64_t total = static_cast<int64_t>(batch) * channels * out_len;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t o = static_cast<int32_t>(idx % out_len);
  const int64_t bc = idx / out_len;
  const int32_t c = static_cast<int32_t>(bc % channels);
  const float* x = input + bc * in_len;
  const float* w = weight + static_cast<int64_t>(c) * kernel_size;
  const int32_t pad_in_len = in_len + 2 * pre_rep;

  const int32_t p = o + pad_left;
  float acc = 0.0f;
  // Find padded input indices i_pad such that i_pad * stride + k == p, 0 <= k < kernel_size.
  const int32_t i_min = (p - kernel_size + 1 + stride - 1) / stride;
  const int32_t i_start = (i_min > 0) ? i_min : 0;
  const int32_t i_max = p / stride;
  const int32_t i_end = (i_max < pad_in_len - 1) ? i_max : (pad_in_len - 1);
  for (int32_t ip = i_start; ip <= i_end; ++ip) {
    const int32_t k = p - ip * stride;
    if (k >= 0 && k < kernel_size) {
      int32_t orig = ip - pre_rep;
      if (orig < 0) orig = 0;
      if (orig >= in_len) orig = in_len - 1;
      acc = fmaf(x[orig], w[k], acc);
    }
  }
  if (bias) acc += bias[c];
  output[idx] = acc * output_scale;
}

__global__ __launch_bounds__(256) void audio_col2im_transpose1d_f32_kernel(
    const float* __restrict__ col, const float* __restrict__ bias,
    float* __restrict__ output, int32_t out_channels, int32_t in_len,
    int32_t out_len, int32_t kernel_size, int32_t stride, int32_t pad_left,
    float output_scale) {
  const int64_t total = static_cast<int64_t>(out_channels) * out_len;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t o = static_cast<int32_t>(idx % out_len);
  const int32_t c = static_cast<int32_t>(idx / out_len);
  const int32_t p = o + pad_left;
  const int32_t i_min = (p - kernel_size + 1 + stride - 1) / stride;
  const int32_t i_start = (i_min > 0) ? i_min : 0;
  const int32_t i_max = p / stride;
  const int32_t i_end = (i_max < in_len - 1) ? i_max : (in_len - 1);
  float acc = bias ? bias[c] : 0.0f;
  // col is row-major [out_channels * kernel_size, in_len]
  for (int32_t i = i_start; i <= i_end; ++i) {
    const int32_t k = p - i * stride;
    if (k >= 0 && k < kernel_size) {
      const int64_t row = static_cast<int64_t>(c) * kernel_size + k;
      acc += col[row * in_len + i];
    }
  }
  output[idx] = acc * output_scale;
}

// Cody-Waite + minimax sinf with zero stack/local-memory spill on SM70 (<=1 ULP
// across all audio activation ranges).
__device__ __forceinline__ float sinf_nospill(float x) {
  constexpr float kTwoOverPi = 0.63661977236758134308f;
  constexpr float kPiOver2Hi = 1.57079625129699707031f;
  constexpr float kPiOver2Lo = 7.54978941586159635335e-8f;
  const float qf = rintf(x * kTwoOverPi);
  const int q = __float2int_rn(qf);
  float r = fmaf(-qf, kPiOver2Hi, x);
  r = fmaf(-qf, kPiOver2Lo, r);
  const float r2 = r * r;
  float res;
  if ((q & 1) == 0) {
    // sin(r) on [-pi/4, pi/4]
    float p = fmaf(-1.950727e-4f, r2, 8.332161e-3f);
    p = fmaf(p, r2, -1.6666655e-1f);
    res = fmaf(p * r2, r, r);
  } else {
    // cos(r) on [-pi/4, pi/4]
    float p = fmaf(2.4433157e-5f, r2, -1.3887316e-3f);
    p = fmaf(p, r2, 4.1666646e-2f);
    p = fmaf(p, r2, -5.0e-1f);
    res = fmaf(p, r2, 1.0f);
  }
  return ((q & 2) != 0) ? -res : res;
}

__global__ __launch_bounds__(256) void audio_snake_f32_kernel(
    const float* __restrict__ input, const float* __restrict__ alpha,
    const float* __restrict__ beta, float* __restrict__ output, int32_t batch,
    int32_t channels, int32_t length, bool log_scale) {
  const int64_t total = static_cast<int64_t>(batch) * channels * length;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t c = static_cast<int32_t>((idx / length) % channels);
  const float x = input[idx];
  const float a = log_scale ? expf(alpha[c]) : alpha[c];
  const float b = beta ? (log_scale ? expf(beta[c]) : beta[c]) : a;
  const float s = sinf_nospill(a * x);
  output[idx] = fmaf(s * s, 1.0f / (b + 1e-9f), x);
}

__global__ __launch_bounds__(256) void audio_axpby_f32_kernel(
    float* __restrict__ y, const float* __restrict__ x, int64_t numel, float a,
    float b) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const float yv = y[idx] * a;
  y[idx] = x ? fmaf(b, x[idx], yv) : yv;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

// Trailing-query bidirectional SDPA for interleaved QKV `[seq, heads * 3 * 64]`
// FP16 with weightless Q/K RMSNorm + partial split-half RoPE (dim == 64).
// Grid: (heads, tail_queries), Block: 256 threads (8 warps, 1 key/warp/step).
__global__ __launch_bounds__(256) void tail_query_sdpa_d64_fp16_kernel(
    const half* __restrict__ qkv, const float* __restrict__ rope,
    half* __restrict__ out_tail, int32_t seq, int32_t tail_queries,
    int32_t heads, int32_t pairs, float eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t qi = static_cast<int32_t>(blockIdx.y);
  if (h >= heads || qi >= tail_queries) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_stride = heads * 3 * 64;
  const int32_t q_row = seq - tail_queries + qi;

  __shared__ float s_q[64];
  __shared__ float s_k[8][64];
  __shared__ float s_o[8][64];
  __shared__ float s_m[8];
  __shared__ float s_l[8];

  // Warp 0 loads, RMSNorms, and RoPE-rotates query `q_row`.
  if (warp == 0) {
    const half* qp =
        qkv + static_cast<int64_t>(q_row) * row_stride + (h * 3) * 64;
    const float q0 = __half2float(qp[lane]);
    const float q1 = __half2float(qp[lane + 32]);
    const float sq = warp_reduce_sum_f32(q0 * q0 + q1 * q1);
    const float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
    s_k[0][lane] = q0 * inv;
    s_k[0][lane + 32] = q1 * inv;
    __syncwarp();
    const float* rp = rope ? (rope + static_cast<int64_t>(q_row) * pairs * 2)
                           : nullptr;
    auto rot_q = [&](int32_t d) -> float {
      const float v = s_k[0][d];
      if (!rp || d >= pairs * 2) return v;
      const bool lo = (d < pairs);
      const int32_t p = lo ? d : (d - pairs);
      const float c = rp[p * 2];
      const float s = rp[p * 2 + 1];
      const float other = s_k[0][lo ? (d + pairs) : (d - pairs)];
      return lo ? (v * c - other * s) : (v * c + other * s);
    };
    s_q[lane] = rot_q(lane);
    s_q[lane + 32] = rot_q(lane + 32);
  }
  __syncthreads();

  const float q_lo = s_q[lane];
  const float q_hi = s_q[lane + 32];
  float m_w = -3.402823466e+38f;
  float l_w = 0.0f;
  float o_lo = 0.0f;
  float o_hi = 0.0f;
  constexpr float kScale = 0.125f;  // 1 / sqrt(64)

  for (int32_t k = warp; k < seq; k += 8) {
    const half* base = qkv + static_cast<int64_t>(k) * row_stride;
    const half* kp = base + (h * 3 + 1) * 64;
    const half* vp = base + (h * 3 + 2) * 64;
    const float k0 = __half2float(kp[lane]);
    const float k1 = __half2float(kp[lane + 32]);
    const float sq = warp_reduce_sum_f32(k0 * k0 + k1 * k1);
    const float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
    s_k[warp][lane] = k0 * inv;
    s_k[warp][lane + 32] = k1 * inv;
    __syncwarp();

    const float* rp =
        rope ? (rope + static_cast<int64_t>(k) * pairs * 2) : nullptr;
    float kr0 = s_k[warp][lane];
    if (rp && lane < pairs * 2) {
      const bool lo = (lane < pairs);
      const int32_t p = lo ? lane : (lane - pairs);
      const float c = rp[p * 2];
      const float s = rp[p * 2 + 1];
      const float other = s_k[warp][lo ? (lane + pairs) : (lane - pairs)];
      kr0 = lo ? (kr0 * c - other * s) : (kr0 * c + other * s);
    }
    const int32_t d1 = lane + 32;
    float kr1 = s_k[warp][d1];
    if (rp && d1 < pairs * 2) {
      const int32_t p = d1 - pairs;
      const float c = rp[p * 2];
      const float s = rp[p * 2 + 1];
      const float other = s_k[warp][d1 - pairs];
      kr1 = kr1 * c + other * s;
    }

    const float dot = warp_reduce_sum_f32(kr0 * q_lo + kr1 * q_hi) * kScale;
    const float m_new = fmaxf(m_w, dot);
    const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
    const float prob = __expf(dot - m_new);
    l_w = l_w * alpha + prob;
    m_w = m_new;
    o_lo = fmaf(prob, __half2float(vp[lane]), o_lo * alpha);
    o_hi = fmaf(prob, __half2float(vp[lane + 32]), o_hi * alpha);
  }

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  s_o[warp][lane] = o_lo;
  s_o[warp][lane + 32] = o_hi;
  __syncthreads();

  if (warp == 0) {
    float g_m = -3.402823466e+38f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    }
    float g_l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float sc = __expf(s_m[w] - g_m);
        g_l += s_l[w] * sc;
        acc0 = fmaf(s_o[w][lane], sc, acc0);
        acc1 = fmaf(s_o[w][lane + 32], sc, acc1);
      }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    half* op =
        out_tail + (static_cast<int64_t>(qi) * heads + h) * 64;
    op[lane] = __float2half_rn(acc0 * inv_l);
    op[lane + 32] = __float2half_rn(acc1 * inv_l);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_vision_scatter_rows_fp16(
    const void* src, const int32_t* dst_indices, void* dst, int32_t num_rows,
    int32_t dst_rows, int32_t hidden_size, bool accumulate,
    OnecatStream stream) {
  if (!src || !dst_indices || !dst || num_rows < 0 || dst_rows <= 0 ||
      hidden_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  scatter_rows_fp16_kernel<<<static_cast<unsigned int>(num_rows), 256, 0,
                             unwrap_stream(stream)>>>(
      static_cast<const half*>(src), dst_indices, static_cast<half*>(dst),
      num_rows, dst_rows, hidden_size, accumulate);
  return check_kernel_launch("vision_scatter_rows_fp16");
}

extern "C" OnecatStatus onecat_vision_temporal_gn_silu_fp16(
    const OnecatTemporalGnSiluDesc* desc, OnecatStream stream) {
  if (!desc || !desc->input || !desc->output || desc->num_frames <= 0 ||
      desc->spatial_size <= 0 || desc->channels <= 0 || desc->num_groups <= 0 ||
      (desc->channels % desc->num_groups) != 0 || !(desc->eps > 0.0f)) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  const int32_t group_size = desc->channels / desc->num_groups;
  const dim3 grid(static_cast<unsigned int>(desc->num_groups),
                  static_cast<unsigned int>(desc->num_frames), 1u);
  temporal_gn_silu_fp16_kernel<<<grid, 256, 0, unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->input),
      static_cast<const half*>(desc->gamma),
      static_cast<const half*>(desc->beta), static_cast<half*>(desc->output),
      desc->spatial_size, desc->channels, group_size, desc->eps,
      desc->apply_silu);
  return check_kernel_launch("vision_temporal_gn_silu_fp16");
}

extern "C" OnecatStatus onecat_vision_pad3d_im2col_fp16(
    const OnecatPad3dIm2colDesc* desc, OnecatStream stream) {
  if (!desc || !desc->input || !desc->output || desc->in_t <= 0 ||
      desc->in_h <= 0 || desc->in_w <= 0 || desc->channels <= 0 ||
      desc->kt <= 0 || desc->kh <= 0 || desc->kw <= 0 || desc->stride_t <= 0 ||
      desc->stride_h <= 0 || desc->stride_w <= 0 || desc->out_row_start < 0 ||
      desc->out_row_count <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t out_h =
      (desc->in_h + desc->pad_h_top + desc->pad_h_bottom - desc->kh) /
          desc->stride_h +
      1;
  const int32_t out_w =
      (desc->in_w + desc->pad_w_left + desc->pad_w_right - desc->kw) /
          desc->stride_w +
      1;
  if (out_h <= 0 || out_w <= 0) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  const bool vec8 = ((desc->channels & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(desc->output) & 15u) == 0u);
  if (vec8) {
    pad3d_im2col_fp16_vec8_kernel<<<
        static_cast<unsigned int>(desc->out_row_count), 256, 0,
        unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->input), static_cast<half*>(desc->output),
        desc->in_t, desc->in_h, desc->in_w, desc->channels, desc->kt, desc->kh,
        desc->kw, desc->stride_t, desc->stride_h, desc->stride_w,
        desc->pad_t_front, desc->pad_h_top, desc->pad_w_left, out_h, out_w,
        desc->out_row_start, desc->out_row_count);
    return check_kernel_launch("vision_pad3d_im2col_fp16_vec8");
  }
  pad3d_im2col_fp16_kernel<<<static_cast<unsigned int>(desc->out_row_count),
                             256, 0, unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->input), static_cast<half*>(desc->output),
      desc->in_t, desc->in_h, desc->in_w, desc->channels, desc->kt, desc->kh,
      desc->kw, desc->stride_t, desc->stride_h, desc->stride_w,
      desc->pad_t_front, desc->pad_h_top, desc->pad_w_left, out_h, out_w,
      desc->out_row_start, desc->out_row_count);
  return check_kernel_launch("vision_pad3d_im2col_fp16");
}

extern "C" OnecatStatus onecat_audio_conv1d_f32(
    OnecatSession sess, const OnecatAudioConv1dDesc* desc,
    OnecatStream stream) {
  if (!sess || !desc || !desc->input || !desc->weight || !desc->output ||
      desc->batch <= 0 || desc->in_channels <= 0 || desc->out_channels <= 0 ||
      desc->in_len <= 0 || desc->kernel_size <= 0 || desc->stride <= 0 ||
      desc->dilation <= 0 || desc->groups <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t eff_k = (desc->kernel_size - 1) * desc->dilation + 1;
  const int32_t out_len =
      (desc->in_len + desc->pad_left + desc->pad_right - eff_k) / desc->stride +
      1;
  if (out_len <= 0) return ONECAT_ERR_INVALID_ARG;

  const int32_t cur_dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice guard(cur_dev);
  ONECAT_CUDA_CHECK(guard.err);
  cudaStream_t cu = unwrap_stream(stream);

  // Fast path: depthwise (groups == in_channels == out_channels).
  if (desc->groups == desc->in_channels &&
      desc->groups == desc->out_channels) {
    const int64_t total =
        static_cast<int64_t>(desc->batch) * desc->out_channels * out_len;
    const unsigned int blocks =
        static_cast<unsigned int>((total + 255) / 256);
    audio_conv1d_depthwise_f32_kernel<<<blocks, 256, 0, cu>>>(
        desc->input, desc->weight, desc->bias, desc->output, desc->batch,
        desc->out_channels, desc->in_len, out_len, desc->kernel_size,
        desc->stride, desc->dilation, desc->pad_left, desc->replicate_pad,
        desc->residual_add);
    return check_kernel_launch("audio_conv1d_depthwise_f32");
  }

  if (desc->groups != 1) return ONECAT_ERR_UNSUPPORTED;

  cublasHandle_t handle = unwrap_cublas(sess);
  ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu));
  const int32_t k_total = desc->in_channels * desc->kernel_size;

  // Determine chunk size that fits cleanly in workspace (col + gemm_out).
  const size_t floats_per_pos =
      static_cast<size_t>(k_total) + static_cast<size_t>(desc->out_channels);
  int32_t chunk_len = out_len;
  const bool direct_1x1 = (desc->kernel_size == 1 && desc->stride == 1 &&
                           desc->pad_left == 0 && desc->pad_right == 0 &&
                           !desc->residual_add && desc->bias == nullptr);
  if (!direct_1x1) {
    if (!desc->workspace ||
        desc->workspace_bytes < floats_per_pos * sizeof(float)) {
      return ONECAT_ERR_INVALID_ARG;
    }
    const size_t max_chunk =
        (desc->workspace_bytes / sizeof(float)) / floats_per_pos;
    if (max_chunk < static_cast<size_t>(chunk_len)) {
      chunk_len = static_cast<int32_t>(max_chunk);
    }
  }

  const float one = 1.0f;
  const float zero = 0.0f;
  for (int32_t b = 0; b < desc->batch; ++b) {
    const float* x_b =
        desc->input + static_cast<int64_t>(b) * desc->in_channels * desc->in_len;
    float* y_b = desc->output +
                 static_cast<int64_t>(b) * desc->out_channels * out_len;
    if (direct_1x1) {
      // Row-major W[out_c, in_c] * X[in_c, out_len] = Y[out_c, out_len]
      // Col-major: Y^T[out_len, out_c] = X^T[out_len, in_c] * W^T[in_c, out_c]
      ONECAT_CUBLAS_CHECK(cublasSgemm(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, out_len, desc->out_channels,
          desc->in_channels, &one, x_b, out_len, desc->weight,
          desc->in_channels, &zero, y_b, out_len));
      continue;
    }
    for (int32_t pos = 0; pos < out_len; pos += chunk_len) {
      const int32_t cur =
          (out_len - pos < chunk_len) ? (out_len - pos) : chunk_len;
      float* col = desc->workspace;
      float* tmp_out = col + static_cast<int64_t>(k_total) * cur;
      const int64_t im_total = static_cast<int64_t>(k_total) * cur;
      audio_im2col_1d_f32_kernel<<<
          static_cast<unsigned int>((im_total + 255) / 256), 256, 0, cu>>>(
          x_b, col, desc->in_channels, desc->in_len, out_len, desc->kernel_size,
          desc->stride, desc->dilation, desc->pad_left, pos, cur,
          desc->replicate_pad);
      OnecatStatus st = check_kernel_launch("audio_im2col_1d_f32");
      if (st != ONECAT_OK) return st;

      ONECAT_CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, cur,
                                      desc->out_channels, k_total, &one, col,
                                      cur, desc->weight, k_total, &zero,
                                      tmp_out, cur));

      const int64_t out_total = static_cast<int64_t>(desc->out_channels) * cur;
      audio_add_bias_f32_kernel<<<
          static_cast<unsigned int>((out_total + 255) / 256), 256, 0, cu>>>(
          y_b, tmp_out, desc->bias, desc->out_channels, out_len, pos, cur,
          desc->residual_add);
      st = check_kernel_launch("audio_add_bias_f32");
      if (st != ONECAT_OK) return st;
    }
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_audio_conv_transpose1d_f32(
    OnecatSession sess, const OnecatAudioConvTranspose1dDesc* desc,
    OnecatStream stream) {
  if (!sess || !desc || !desc->input || !desc->weight || !desc->output ||
      desc->batch <= 0 || desc->in_channels <= 0 || desc->out_channels <= 0 ||
      desc->in_len <= 0 || desc->kernel_size <= 0 || desc->stride <= 0 ||
      desc->groups <= 0 || desc->pre_replicate_pad < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t eff_in_len = desc->in_len + 2 * desc->pre_replicate_pad;
  const int32_t out_len = (eff_in_len - 1) * desc->stride + desc->kernel_size -
                          desc->pad_left - desc->pad_right;
  if (out_len <= 0) return ONECAT_ERR_INVALID_ARG;

  const int32_t cur_dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice guard(cur_dev);
  ONECAT_CUDA_CHECK(guard.err);
  cudaStream_t cu = unwrap_stream(stream);

  if (desc->groups == desc->in_channels &&
      desc->groups == desc->out_channels) {
    const int64_t total =
        static_cast<int64_t>(desc->batch) * desc->out_channels * out_len;
    const unsigned int blocks =
        static_cast<unsigned int>((total + 255) / 256);
    audio_conv_transpose1d_depthwise_f32_kernel<<<blocks, 256, 0, cu>>>(
        desc->input, desc->weight, desc->bias, desc->output, desc->batch,
        desc->out_channels, desc->in_len, out_len, desc->kernel_size,
        desc->stride, desc->pad_left, desc->pre_replicate_pad,
        desc->output_scale);
    return check_kernel_launch("audio_conv_transpose1d_depthwise_f32");
  }

  if (desc->groups != 1 || desc->pre_replicate_pad != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t m_col = desc->out_channels * desc->kernel_size;
  const size_t need_bytes =
      static_cast<size_t>(m_col) * static_cast<size_t>(desc->in_len) *
      sizeof(float);
  if (!desc->workspace || desc->workspace_bytes < need_bytes) {
    return ONECAT_ERR_INVALID_ARG;
  }

  cublasHandle_t handle = unwrap_cublas(sess);
  ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu));
  const float one = 1.0f;
  const float zero = 0.0f;

  // PyTorch ConvTranspose1d weight is [in_c, out_c, K] -> row-major [in_c, m_col].
  // We need col[m_col, in_len] = W^T[m_col, in_c] * X[in_c, in_len].
  // In col-major: col^T[in_len, m_col] = X^T[in_len, in_c] * W_cm[in_c, m_col]
  // where W_row[in_c, m_col] interpreted col-major is W_cm^T[m_col, in_c], so OP_T on W!
  for (int32_t b = 0; b < desc->batch; ++b) {
    const float* x_b =
        desc->input + static_cast<int64_t>(b) * desc->in_channels * desc->in_len;
    float* y_b = desc->output +
                 static_cast<int64_t>(b) * desc->out_channels * out_len;
    ONECAT_CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                    desc->in_len, m_col, desc->in_channels,
                                    &one, x_b, desc->in_len, desc->weight,
                                    m_col, &zero, desc->workspace,
                                    desc->in_len));
    const int64_t total = static_cast<int64_t>(desc->out_channels) * out_len;
    audio_col2im_transpose1d_f32_kernel<<<
        static_cast<unsigned int>((total + 255) / 256), 256, 0, cu>>>(
        desc->workspace, desc->bias, y_b, desc->out_channels, desc->in_len,
        out_len, desc->kernel_size, desc->stride, desc->pad_left,
        desc->output_scale);
    OnecatStatus st = check_kernel_launch("audio_col2im_transpose1d_f32");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_audio_snake_f32(
    const float* input, const float* alpha, const float* beta, float* output,
    int32_t batch, int32_t channels, int32_t length, bool log_scale,
    OnecatStream stream) {
  if (!input || !alpha || !output || batch <= 0 || channels <= 0 ||
      length <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  const int64_t total = static_cast<int64_t>(batch) * channels * length;
  audio_snake_f32_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256,
                           0, unwrap_stream(stream)>>>(
      input, alpha, beta, output, batch, channels, length, log_scale);
  return check_kernel_launch("audio_snake_f32");
}

extern "C" OnecatStatus onecat_audio_axpby_f32(float* y, const float* x,
                                               int64_t numel, float a, float b,
                                               OnecatStream stream) {
  if (!y || numel < 0 || (!x && b != 0.0f)) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (numel == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  audio_axpby_f32_kernel<<<static_cast<unsigned int>((numel + 255) / 256), 256,
                           0, unwrap_stream(stream)>>>(y, x, numel, a, b);
  return check_kernel_launch("audio_axpby_f32");
}

extern "C" OnecatStatus onecat_vision_tail_query_sdpa_fp16(
    const void* qkv, const float* rope, void* out_tail, int32_t seq,
    int32_t tail_queries, int32_t heads, int32_t dim, int32_t pairs, float eps,
    OnecatStream stream) {
  if (!qkv || !out_tail || seq <= 0 || tail_queries <= 0 ||
      tail_queries > seq || heads <= 0 || dim != 64 || pairs < 0 ||
      pairs > 32 || (pairs > 0 && !rope) || !(eps > 0.0f)) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  const dim3 grid(static_cast<unsigned int>(heads),
                  static_cast<unsigned int>(tail_queries));
  tail_query_sdpa_d64_fp16_kernel<<<grid, 256, 0, unwrap_stream(stream)>>>(
      static_cast<const half*>(qkv), rope, static_cast<half*>(out_tail), seq,
      tail_queries, heads, pairs, eps);
  return check_kernel_launch("vision_tail_query_sdpa_d64_fp16");
}

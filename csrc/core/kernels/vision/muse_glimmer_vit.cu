// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer 1.5 vision tower helpers for SM70.
//
// The tower's residual stream grows past FP16 (|x| ~ 2e5 after the last block), so it is kept
// in FP32; these kernels are the FP32 pieces around the FP16 GEMMs:
//   1. onecat_mgv_norm_f32          LayerNorm / RMSNorm of FP32 rows, optional FP32 delta added
//                                   first (residual add), FP16 and/or FP32 outputs.
//   2. onecat_mgv_pos_embed_add     bilinear position embedding gathered from an FP16 table and
//                                   added to FP32 rows (four corners and weights per row).
//   3. onecat_mgv_gelu_erf_fp16     exact erf GELU on FP16, in or out of place.
//   4. onecat_mgv_pixel_shuffle     2x2 merge by an explicit source-row list, interleaved like
//                                   HF's view(-1, 4, H).permute(0, 2, 1): out[m, d*4+k].

#include "kernels/common/core_common.cuh"
#include "onecat/ops_vision.h"

#include <cfloat>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;

__device__ __forceinline__ float mgv_block_sum(float v, float* s_red) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if (lane == 0) s_red[warp] = v;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  v = (threadIdx.x < nwarps) ? s_red[threadIdx.x] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if (lane == 0) s_red[32] = v;
  }
  __syncthreads();
  const float r = s_red[32];
  __syncthreads();
  return r;
}

__global__ __launch_bounds__(256) void mgv_norm_f32_kernel(
    float* __restrict__ x, const float* __restrict__ delta, const half* __restrict__ gamma,
    const half* __restrict__ beta, half* __restrict__ out_f16, float* __restrict__ out_f32,
    int32_t hidden, float eps, bool layer_norm, bool write_x) {
  __shared__ float s_red[33];
  const int64_t row = blockIdx.x;
  float* xr = x + row * hidden;
  const float* dr = delta ? delta + row * hidden : nullptr;
  float sum = 0.0f;
  for (int32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = xr[i];
    if (dr) {
      v += dr[i];
      if (write_x) xr[i] = v;
    }
    sum += v;
  }
  if (dr && write_x) __syncthreads();
  const float mean = layer_norm ? mgv_block_sum(sum, s_red) / hidden : 0.0f;
  float sq = 0.0f;
  for (int32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = xr[i];
    if (dr && !write_x) v += dr[i];
    const float c = v - mean;
    sq += c * c;
  }
  const float rstd = rsqrtf(mgv_block_sum(sq, s_red) / hidden + eps);
  for (int32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = xr[i];
    if (dr && !write_x) v += dr[i];
    float y = (v - mean) * rstd;
    if (gamma) y *= __half2float(gamma[i]);
    if (beta) y += __half2float(beta[i]);
    if (out_f16) out_f16[row * hidden + i] = __float2half_rn(y);
    if (out_f32) out_f32[row * hidden + i] = y;
  }
}

__global__ __launch_bounds__(256) void mgv_pos_embed_add_kernel(
    float* __restrict__ hidden, const half* __restrict__ table, const int32_t* __restrict__ idx4,
    const float* __restrict__ w4, int32_t rows, int32_t h) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int32_t i0 = idx4[row * 4 + 0], i1 = idx4[row * 4 + 1];
  const int32_t i2 = idx4[row * 4 + 2], i3 = idx4[row * 4 + 3];
  const float w0 = w4[row * 4 + 0], w1 = w4[row * 4 + 1];
  const float w2 = w4[row * 4 + 2], w3 = w4[row * 4 + 3];
  for (int32_t d = threadIdx.x; d < h; d += blockDim.x) {
    const float p = w0 * __half2float(table[static_cast<int64_t>(i0) * h + d]) +
                    w1 * __half2float(table[static_cast<int64_t>(i1) * h + d]) +
                    w2 * __half2float(table[static_cast<int64_t>(i2) * h + d]) +
                    w3 * __half2float(table[static_cast<int64_t>(i3) * h + d]);
    hidden[row * h + d] += p;
  }
}

__global__ __launch_bounds__(256) void mgv_gelu_erf_kernel(const half* __restrict__ in,
                                                           half* __restrict__ out, int64_t n) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float x = __half2float(in[i]);
    out[i] = __float2half_rn(0.5f * x * (1.0f + erff(x * 0.70710678118654752f)));
  }
}

__global__ __launch_bounds__(256) void mgv_pixel_shuffle_kernel(const half* __restrict__ in,
                                                                const int32_t* __restrict__ src,
                                                                half* __restrict__ out,
                                                                int32_t merged, int32_t h,
                                                                int32_t group) {
  const int64_t m = blockIdx.x;
  if (m >= merged) return;
  const int64_t out_w = static_cast<int64_t>(h) * group;
  for (int64_t j = threadIdx.x; j < out_w; j += blockDim.x) {
    const int32_t d = static_cast<int32_t>(j / group);
    const int32_t k = static_cast<int32_t>(j - static_cast<int64_t>(d) * group);
    const int64_t s = src[m * group + k];
    out[m * out_w + j] = in[s * h + d];
  }
}

}  // namespace

extern "C" OnecatStatus onecat_mgv_norm_f32(const OnecatMgvNormDesc* d, OnecatStream stream) {
  if (d == nullptr || d->x == nullptr || d->rows < 0 || d->hidden <= 0 ||
      (d->out_f16 == nullptr && d->out_f32 == nullptr)) {
    onecat::detail::set_last_error("mgv_norm_f32: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d->rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, "mgv_norm_f32");
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  mgv_norm_f32_kernel<<<d->rows, 256, 0, cu>>>(
      static_cast<float*>(d->x), static_cast<const float*>(d->delta),
      static_cast<const half*>(d->gamma), static_cast<const half*>(d->beta),
      static_cast<half*>(d->out_f16), static_cast<float*>(d->out_f32), d->hidden, d->eps,
      d->layer_norm, d->write_x);
  return check_kernel_launch("mgv_norm_f32_kernel");
}

extern "C" OnecatStatus onecat_mgv_pos_embed_add(void* hidden_f32, const void* table_f16,
                                                 const int32_t* idx4, const float* w4,
                                                 int32_t rows, int32_t hidden,
                                                 OnecatStream stream) {
  if (hidden_f32 == nullptr || table_f16 == nullptr || idx4 == nullptr || w4 == nullptr ||
      rows < 0 || hidden <= 0) {
    onecat::detail::set_last_error("mgv_pos_embed_add: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, "mgv_pos_embed_add");
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  mgv_pos_embed_add_kernel<<<rows, 256, 0, cu>>>(static_cast<float*>(hidden_f32),
                                                 static_cast<const half*>(table_f16), idx4, w4,
                                                 rows, hidden);
  return check_kernel_launch("mgv_pos_embed_add_kernel");
}

extern "C" OnecatStatus onecat_mgv_gelu_erf_fp16(const void* input, void* output, int64_t numel,
                                                 OnecatStream stream) {
  if (input == nullptr || output == nullptr || numel < 0) {
    onecat::detail::set_last_error("mgv_gelu_erf_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (numel == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, "mgv_gelu_erf_fp16");
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const int blocks = static_cast<int>(std::min<int64_t>(ceil_div<int64_t>(numel, 256), 65535));
  mgv_gelu_erf_kernel<<<blocks, 256, 0, cu>>>(static_cast<const half*>(input),
                                              static_cast<half*>(output), numel);
  return check_kernel_launch("mgv_gelu_erf_kernel");
}

extern "C" OnecatStatus onecat_mgv_pixel_shuffle(const void* input, const int32_t* src_rows,
                                                 void* output, int32_t merged, int32_t hidden,
                                                 int32_t group, OnecatStream stream) {
  if (input == nullptr || src_rows == nullptr || output == nullptr || merged < 0 ||
      hidden <= 0 || group <= 0) {
    onecat::detail::set_last_error("mgv_pixel_shuffle: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (merged == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, "mgv_pixel_shuffle");
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  mgv_pixel_shuffle_kernel<<<merged, 256, 0, cu>>>(static_cast<const half*>(input), src_rows,
                                                   static_cast<half*>(output), merged, hidden,
                                                   group);
  return check_kernel_launch("mgv_pixel_shuffle_kernel");
}

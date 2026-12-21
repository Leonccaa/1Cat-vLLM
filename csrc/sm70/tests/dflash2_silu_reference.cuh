// SPDX-License-Identifier: Apache-2.0
// Bit reference of the DFlash2 SwiGLU (`onecat_spec_silu_mul_sm70`) shared by the variant test and
// the benchmark: the two kernels of origin/main (the vec8 kernel for aligned rows up to 2048
// columns, the general kernel with one CTA per row otherwise) and its dispatch, copied unchanged.
#pragma once

#include "onecat/types.h"
#include "runtime/internal.hpp"
#include "kernels/norm_quant/hc_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace dflash2_silu_reference {

using onecat::sm70::hc_detail::pack_f32x8_to_u4;
using onecat::sm70::hc_detail::round_f32_to_bf16_rne;
using onecat::sm70::hc_detail::silu_f32;

// Row scale of every SwiGLU variant (the single source): the smallest power of two that is at least
// 1 and at least max / 32752, and its inverse. The maximum is a BF16 value, so max / 32752 never lies
// on a power of two and the multiplication by the reciprocal rounds to the same power of two as the
// division. A row whose maximum is infinite gets scale inf and inverse 0 (the exponent subtraction
// would wrap to a negative number).
__device__ __forceinline__ void silu_row_scale(float row_max, float* out_scale, float* out_inv_scale) {
  const float ratio = fmaxf(row_max * (1.0f / 32752.0f), 1.0f);
  const uint32_t pow2_bits = (__float_as_uint(ratio) + 0x007fffffu) & 0xff800000u;
  *out_scale = __uint_as_float(pow2_bits);
  *out_inv_scale = (pow2_bits >= 0x7f800000u) ? 0.0f : __uint_as_float(0x7f000000u - pow2_bits);
}

// General fallback BF16-RNE SwiGLU with per-row power-of-2 transport scale
// (handles unaligned buffers and n_cols > 2048).
__global__ __launch_bounds__(256, 4) void qwen4_dflash2_silu_mul_sm70_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t num_tokens, int32_t n_cols,
    float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_inv_scale;

  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  const __half* u_row = g_row + n_cols;
  __half* o_row = out + static_cast<int64_t>(row) * n_cols;

  if (n_cols <= 2048) {
    float y_reg[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t c = tid + i * 256;
      float y = 0.0f;
      if (c < n_cols) {
        const float g = round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) *
                                              gate_up_scale);
        const float u = round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) *
                                              gate_up_scale);
        const float act = round_f32_to_bf16_rne(silu_f32(g));
        y = round_f32_to_bf16_rne(act * u);
        local_max = fmaxf(local_max, fabsf(y));
      }
      y_reg[i] = y;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_max =
          fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
    }
    if (lane == 0) {
      s_warp[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
      float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
      }
      if (lane == 0) {
        silu_row_scale(mx, out_row_scales + row, &s_inv_scale);
      }
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t c = tid + i * 256;
      if (c < n_cols) {
        o_row[c] = __float2half_rn(y_reg[i] * inv_scale);
      }
    }
    return;
  }

  float local_max = 0.0f;
  for (int32_t c = tid; c < n_cols; c += 256) {
    const float g =
        round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) * gate_up_scale);
    const float u =
        round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) * gate_up_scale);
    const float act = round_f32_to_bf16_rne(silu_f32(g));
    const float y = round_f32_to_bf16_rne(act * u);
    local_max = fmaxf(local_max, fabsf(y));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  if (lane == 0) {
    s_warp[warp] = local_max;
  }
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
    if (lane == 0) {
      silu_row_scale(mx, out_row_scales + row, &s_inv_scale);
    }
  }
  __syncthreads();
  const float inv_scale = s_inv_scale;

  for (int32_t c = tid; c < n_cols; c += 256) {
    const float g =
        round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) * gate_up_scale);
    const float u =
        round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) * gate_up_scale);
    const float act = round_f32_to_bf16_rne(silu_f32(g));
    const float y = round_f32_to_bf16_rne(act * u);
    o_row[c] = __float2half_rn(y * inv_scale);
  }
}

// Compact dedicated vec8 BF16-RNE SwiGLU fast path, row scale from silu_row_scale
// (fits inside Volta 12 KB L1I: ~5.6 KB SASS vs 33 KB monolithic fallback).
__global__
__launch_bounds__(256, 4) void qwen4_dflash2_silu_mul_vec8_sm70_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t num_tokens, int32_t n_cols,
    float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31, warp = tid >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_inv_scale;

  const int32_t c8 = tid * 8;
  float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
  float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
  float local_max = 0.0f;
  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  if (c8 < n_cols) {
    const uint4 g_u4 = __ldg(reinterpret_cast<const uint4*>(g_row + c8));
    const uint4 u_u4 =
        __ldg(reinterpret_cast<const uint4*>(g_row + n_cols + c8));
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      const uint32_t gwp =
          (p == 0) ? g_u4.x : ((p == 1) ? g_u4.y : ((p == 2) ? g_u4.z : g_u4.w));
      const uint32_t uwp =
          (p == 0) ? u_u4.x : ((p == 1) ? u_u4.y : ((p == 2) ? u_u4.z : u_u4.w));
      const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gwp));
      const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&uwp));
      const float gs0 = round_f32_to_bf16_rne(gf.x * gate_up_scale);
      const float us0 = round_f32_to_bf16_rne(uf.x * gate_up_scale);
      const float a0 =
          round_f32_to_bf16_rne(round_f32_to_bf16_rne(silu_f32(gs0)) * us0);
      const float gs1 = round_f32_to_bf16_rne(gf.y * gate_up_scale);
      const float us1 = round_f32_to_bf16_rne(uf.y * gate_up_scale);
      const float a1 =
          round_f32_to_bf16_rne(round_f32_to_bf16_rne(silu_f32(gs1)) * us1);
      if (p == 0) {
        y0 = a0; y1 = a1;
      } else if (p == 1) {
        y2 = a0; y3 = a1;
      } else if (p == 2) {
        y4 = a0; y5 = a1;
      } else {
        y6 = a0; y7 = a1;
      }
      local_max = fmaxf(local_max, fmaxf(fabsf(a0), fabsf(a1)));
    }
  }
#pragma unroll 1
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  if (lane == 0) s_warp[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll 1
    for (int offset = 4; offset > 0; offset >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
    if (lane == 0) {
      silu_row_scale(mx, out_row_scales + row, &s_inv_scale);
    }
  }
  __syncthreads();
  if (c8 < n_cols) {
    const float inv_scale = s_inv_scale;
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * n_cols + c8) =
        pack_f32x8_to_u4(y0 * inv_scale, y1 * inv_scale, y2 * inv_scale,
                         y3 * inv_scale, y4 * inv_scale, y5 * inv_scale,
                         y6 * inv_scale, y7 * inv_scale);
  }
}

// Launches the reference on `stream` (any n_cols, any alignment), dispatched as origin/main did.
inline OnecatStatus launch(const void* gate_up, void* out, void* out_row_scales, int32_t num_tokens,
                           int32_t n_cols, float gate_up_scale, OnecatStream stream) {
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (n_cols <= 2048 && (n_cols & 7) == 0 && (reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
    qwen4_dflash2_silu_mul_vec8_sm70_kernel<<<num_tokens, 256, 0, cu_stream>>>(
        static_cast<const __half*>(gate_up), static_cast<__half*>(out),
        static_cast<float*>(out_row_scales), num_tokens, n_cols, gate_up_scale);
  } else {
    qwen4_dflash2_silu_mul_sm70_kernel<<<num_tokens, 256, 0, cu_stream>>>(
        static_cast<const __half*>(gate_up), static_cast<__half*>(out),
        static_cast<float*>(out_row_scales), num_tokens, n_cols, gate_up_scale);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "dflash2_silu_reference::launch");
}

}  // namespace dflash2_silu_reference

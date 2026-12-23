// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Qwen4 DFlash2 Grouped Conv, RMSNorm, SiLU-Mul & Draft Scatter (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "kernels/norm_quant/hc_core.cuh"
#include "dflash2_silu_dispatch.hpp"

namespace {

using onecat::sm70::hc_detail::ceil_div;
using onecat::sm70::hc_detail::pack_f32x8_to_u4;
using onecat::sm70::hc_detail::round_f32_to_bf16_rne;
using onecat::sm70::hc_detail::silu_f32;
using onecat::sm70::hc_detail::unpack_u4_to_f32x8;
using onecat::sm70::hc_detail::warp_reduce_sum;

// ============================================================================
// 7. DFlash2 Grouped Causal Conv (qwen3_dflash2.py:825-839)
//    x: [M, H], delta: [M, 2, taps, num_groups] (or side slice [M, taps,
//    num_groups]), base: [taps, H], out: [M, H]
// ============================================================================

// Coalesced 128-bit vectorized fast path for DFlash2 grouped causal conv
// (taps == 2, group_size == 16, 16B-aligned x/base/out, 8 halves per thread ->
// all 8 elements share the exact same group_id = col8 >> 4!).
__global__ __launch_bounds__(64, 8) void qwen4_dflash2_grouped_conv_vec8_kernel(
    const __half* __restrict__ x, const __half* __restrict__ delta_full,
    const __half* __restrict__ base, __half* __restrict__ out,
    const float* __restrict__ in_row_scales, int32_t num_tokens,
    int32_t hidden_size, int32_t block_size, int32_t num_groups,
    int32_t delta_row_stride, int32_t delta_side_offset, float output_scale,
    float inv_in_residual_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col8 = (static_cast<int32_t>(blockIdx.y) * 64 + threadIdx.x) * 8;
  if (row >= num_tokens || col8 >= hidden_size) {
    return;
  }
  const int32_t grp = col8 >> 4;
  const int32_t pos = ((block_size & (block_size - 1)) == 0)
                          ? (row & (block_size - 1))
                          : (row % block_size);
  const __half* delta_row = delta_full +
                            static_cast<int64_t>(row) * delta_row_stride +
                            delta_side_offset;

  const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(
      x + static_cast<int64_t>(row) * hidden_size + col8));
  const uint4 b0_u4 =
      __ldg(reinterpret_cast<const uint4*>(base + col8));
  const float dv0 = __half2float(__ldg(delta_row + grp));

  float x0_0, x0_1, x0_2, x0_3, x0_4, x0_5, x0_6, x0_7;
  float b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7;
  unpack_u4_to_f32x8(x0_u4, x0_0, x0_1, x0_2, x0_3, x0_4, x0_5, x0_6, x0_7);
  unpack_u4_to_f32x8(b0_u4, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7);
  if (in_row_scales != nullptr) {
    const float rs0 = __ldg(in_row_scales + row) * inv_in_residual_scale;
    x0_0 = __half2float(__float2half_rn(x0_0 * rs0));
    x0_1 = __half2float(__float2half_rn(x0_1 * rs0));
    x0_2 = __half2float(__float2half_rn(x0_2 * rs0));
    x0_3 = __half2float(__float2half_rn(x0_3 * rs0));
    x0_4 = __half2float(__float2half_rn(x0_4 * rs0));
    x0_5 = __half2float(__float2half_rn(x0_5 * rs0));
    x0_6 = __half2float(__float2half_rn(x0_6 * rs0));
    x0_7 = __half2float(__float2half_rn(x0_7 * rs0));
  }

  float a0 = fmaf(b0_0 + dv0, x0_0, 0.0f);
  float a1 = fmaf(b0_1 + dv0, x0_1, 0.0f);
  float a2 = fmaf(b0_2 + dv0, x0_2, 0.0f);
  float a3 = fmaf(b0_3 + dv0, x0_3, 0.0f);
  float a4 = fmaf(b0_4 + dv0, x0_4, 0.0f);
  float a5 = fmaf(b0_5 + dv0, x0_5, 0.0f);
  float a6 = fmaf(b0_6 + dv0, x0_6, 0.0f);
  float a7 = fmaf(b0_7 + dv0, x0_7, 0.0f);

  if (pos >= 1) {
    const uint4 x1_u4 = __ldg(reinterpret_cast<const uint4*>(
        x + static_cast<int64_t>(row - 1) * hidden_size + col8));
    const uint4 b1_u4 = __ldg(reinterpret_cast<const uint4*>(
        base + static_cast<int64_t>(hidden_size) + col8));
    const float dv1 = __half2float(__ldg(delta_row + num_groups + grp));

    float x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7;
    float b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7;
    unpack_u4_to_f32x8(x1_u4, x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7);
    unpack_u4_to_f32x8(b1_u4, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7);
    if (in_row_scales != nullptr) {
      const float rs1 = __ldg(in_row_scales + (row - 1)) * inv_in_residual_scale;
      x1_0 = __half2float(__float2half_rn(x1_0 * rs1));
      x1_1 = __half2float(__float2half_rn(x1_1 * rs1));
      x1_2 = __half2float(__float2half_rn(x1_2 * rs1));
      x1_3 = __half2float(__float2half_rn(x1_3 * rs1));
      x1_4 = __half2float(__float2half_rn(x1_4 * rs1));
      x1_5 = __half2float(__float2half_rn(x1_5 * rs1));
      x1_6 = __half2float(__float2half_rn(x1_6 * rs1));
      x1_7 = __half2float(__float2half_rn(x1_7 * rs1));
    }
    a0 = fmaf(b1_0 + dv1, x1_0, a0);
    a1 = fmaf(b1_1 + dv1, x1_1, a1);
    a2 = fmaf(b1_2 + dv1, x1_2, a2);
    a3 = fmaf(b1_3 + dv1, x1_3, a3);
    a4 = fmaf(b1_4 + dv1, x1_4, a4);
    a5 = fmaf(b1_5 + dv1, x1_5, a5);
    a6 = fmaf(b1_6 + dv1, x1_6, a6);
    a7 = fmaf(b1_7 + dv1, x1_7, a7);
  }

  if (output_scale != 1.0f) {
    a0 = __half2float(__float2half_rn(a0)) * output_scale;
    a1 = __half2float(__float2half_rn(a1)) * output_scale;
    a2 = __half2float(__float2half_rn(a2)) * output_scale;
    a3 = __half2float(__float2half_rn(a3)) * output_scale;
    a4 = __half2float(__float2half_rn(a4)) * output_scale;
    a5 = __half2float(__float2half_rn(a5)) * output_scale;
    a6 = __half2float(__float2half_rn(a6)) * output_scale;
    a7 = __half2float(__float2half_rn(a7)) * output_scale;
  }

  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * hidden_size +
                            col8) =
      pack_f32x8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
}

__global__ __launch_bounds__(256, 4) void qwen4_dflash2_grouped_conv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ delta_full,  // [M, delta_row_stride]
    const __half* __restrict__ base,        // [taps, H]
    __half* __restrict__ out,
    const float* __restrict__ in_row_scales,  // optional [M]
    int32_t num_tokens, int32_t hidden_size, int32_t block_size,
    int32_t num_groups, int32_t group_size, int32_t taps,
    int32_t delta_row_stride, int32_t delta_side_offset, float output_scale,
    float inv_in_residual_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (row >= num_tokens || col >= hidden_size) {
    return;
  }
  const int32_t grp = col / group_size;
  const int32_t pos = row % block_size;
  const __half* delta_row = delta_full +
                            static_cast<int64_t>(row) * delta_row_stride +
                            delta_side_offset;

  float acc = 0.0f;
  for (int32_t tap = 0; tap < taps; ++tap) {
    if (pos >= tap) {
      float xv = __half2float(
          __ldg(x + static_cast<int64_t>(row - tap) * hidden_size + col));
      if (in_row_scales != nullptr) {
        const float rs =
            __ldg(in_row_scales + (row - tap)) * inv_in_residual_scale;
        xv = __half2float(__float2half_rn(xv * rs));
      }
      const float bv = __half2float(
          __ldg(base + static_cast<int64_t>(tap) * hidden_size + col));
      const float dv = __half2float(
          __ldg(delta_row + static_cast<int64_t>(tap) * num_groups + grp));
      acc = fmaf(bv + dv, xv, acc);
    }
  }
  if (output_scale != 1.0f) {
    acc = __half2float(__float2half_rn(acc)) * output_scale;
  }
  out[static_cast<int64_t>(row) * hidden_size + col] = __float2half_rn(acc);
}

// Single-pass 128-bit vectorized BF16-RNE RMSNorm with FP32 residual for H=2048
// (keeps 8 floats in registers -> zero Pass-2 residual/x HBM re-read!).
__global__
__launch_bounds__(256, 4) void qwen4_dflash2_rmsnorm_f32_res_h2048_kernel(
    const __half* __restrict__ x, float* __restrict__ residual_f32,
    const __half* __restrict__ weight, __half* __restrict__ out,
    int32_t num_tokens, float eps, float residual_scale, bool has_residual) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t c8 = tid * 8;
  __shared__ float s_warp[8];
  __shared__ float s_inv_rms;

  const __half* x_row = x + static_cast<int64_t>(row) * 2048 + c8;
  float* r_row = (residual_f32 != nullptr)
                     ? (residual_f32 + static_cast<int64_t>(row) * 2048 + c8)
                     : nullptr;
  __half* o_row = out + static_cast<int64_t>(row) * 2048 + c8;

  const uint4 x_u4 = __ldg(reinterpret_cast<const uint4*>(x_row));
  const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + c8));
  float v0, v1, v2, v3, v4, v5, v6, v7;
  unpack_u4_to_f32x8(x_u4, v0, v1, v2, v3, v4, v5, v6, v7);

  if (r_row != nullptr) {
    if (has_residual) {
      const float4 r0 = *reinterpret_cast<const float4*>(r_row);
      const float4 r1 = *reinterpret_cast<const float4*>(r_row + 4);
      v0 = round_f32_to_bf16_rne(fmaf(v0, residual_scale, r0.x));
      v1 = round_f32_to_bf16_rne(fmaf(v1, residual_scale, r0.y));
      v2 = round_f32_to_bf16_rne(fmaf(v2, residual_scale, r0.z));
      v3 = round_f32_to_bf16_rne(fmaf(v3, residual_scale, r0.w));
      v4 = round_f32_to_bf16_rne(fmaf(v4, residual_scale, r1.x));
      v5 = round_f32_to_bf16_rne(fmaf(v5, residual_scale, r1.y));
      v6 = round_f32_to_bf16_rne(fmaf(v6, residual_scale, r1.z));
      v7 = round_f32_to_bf16_rne(fmaf(v7, residual_scale, r1.w));
    }
    *reinterpret_cast<float4*>(r_row) = make_float4(v0, v1, v2, v3);
    *reinterpret_cast<float4*>(r_row + 4) = make_float4(v4, v5, v6, v7);
  }

  float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))) +
             fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)));
  sq = warp_reduce_sum(sq);
  if (lane == 0) {
    s_warp[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_warp[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) {
      s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  float w0, w1, w2, w3, w4, w5, w6, w7;
  unpack_u4_to_f32x8(w_u4, w0, w1, w2, w3, w4, w5, w6, w7);
  const float y0 =
      round_f32_to_bf16_rne(v0 * inv_rms * round_f32_to_bf16_rne(w0));
  const float y1 =
      round_f32_to_bf16_rne(v1 * inv_rms * round_f32_to_bf16_rne(w1));
  const float y2 =
      round_f32_to_bf16_rne(v2 * inv_rms * round_f32_to_bf16_rne(w2));
  const float y3 =
      round_f32_to_bf16_rne(v3 * inv_rms * round_f32_to_bf16_rne(w3));
  const float y4 =
      round_f32_to_bf16_rne(v4 * inv_rms * round_f32_to_bf16_rne(w4));
  const float y5 =
      round_f32_to_bf16_rne(v5 * inv_rms * round_f32_to_bf16_rne(w5));
  const float y6 =
      round_f32_to_bf16_rne(v6 * inv_rms * round_f32_to_bf16_rne(w6));
  const float y7 =
      round_f32_to_bf16_rne(v7 * inv_rms * round_f32_to_bf16_rne(w7));
  *reinterpret_cast<uint4*>(o_row) =
      pack_f32x8_to_u4(y0, y1, y2, y3, y4, y5, y6, y7);
}

// Range-preserving BF16-RNE RMSNorm with FP32 residual stream (matches
// dflash_sm70.py).
__global__ __launch_bounds__(256, 4) void qwen4_dflash2_rmsnorm_f32_res_kernel(
    const __half* __restrict__ x, float* __restrict__ residual_f32,
    const __half* __restrict__ weight, __half* __restrict__ out,
    int32_t num_tokens, int32_t hidden_size, float eps, float residual_scale,
    bool has_residual) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_inv_rms;

  const __half* x_row = x + static_cast<int64_t>(row) * hidden_size;
  float* r_row = (residual_f32 != nullptr)
                     ? (residual_f32 + static_cast<int64_t>(row) * hidden_size)
                     : nullptr;
  __half* o_row = out + static_cast<int64_t>(row) * hidden_size;

  float sq = 0.0f;
  for (int32_t c = tid; c < hidden_size; c += 256) {
    float v = __half2float(__ldg(x_row + c));
    if (has_residual && r_row != nullptr) {
      v = round_f32_to_bf16_rne(fmaf(v, residual_scale, r_row[c]));
      r_row[c] = v;
    } else if (r_row != nullptr) {
      r_row[c] = v;
    }
    sq = fmaf(v, v, sq);
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) {
    s_warp[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_warp[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) {
      s_inv_rms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int32_t c = tid; c < hidden_size; c += 256) {
    const float v =
        (r_row != nullptr) ? r_row[c] : __half2float(__ldg(x_row + c));
    const float w = round_f32_to_bf16_rne(__half2float(__ldg(weight + c)));
    const float y = round_f32_to_bf16_rne(v * inv_rms * w);
    o_row[c] = __float2half_rn(y);
  }
}

// General BF16-RNE SwiGLU with per-row power-of-2 transport scale (unaligned buffers and
// n_cols > 2048). Every variant computes the same y per element and reduces the row maximum with
// the order independent fmaxf, so all of them produce the same bits; `dflash2_silu_dispatch.hpp`
// picks the fastest one for the shape and the device.
//
//  - One CTA per row, one launch: kRegisters keeps a row of up to 2048 columns in registers,
//    kSharedVec8 keeps y of an aligned row in shared memory (as the bf16 bit pattern y has
//    exactly) and moves 16 bytes per access, kReread recomputes y from global memory in the
//    second pass (unaligned rows, rows wider than shared memory holds).
//  - Chunked: a row is split over ceil(n_cols / kSiluChunk) CTAs in two launches, the first
//    writes the abs-max of every chunk into the caller's scratch (`[row][chunk]`, so every stream
//    and session owns its scratch), the second reduces the chunk maxima of its row and writes the
//    scaled output. It fills the GPU when there are few rows (7 to 64 rows of 12288 columns
//    leave most SMs idle with one CTA per row).
constexpr int kSiluThreads = onecat::sm70::kSiluThreads;
constexpr int kSiluChunk = onecat::sm70::kSiluChunk;
constexpr int kSiluPerThread = kSiluChunk / kSiluThreads;
constexpr int kSiluWarps = kSiluThreads / 32;
constexpr int kSiluRegisterPerThread = onecat::sm70::kSiluRegisterCols / kSiluThreads;
constexpr int kSiluVecUnroll = 4;  // steps of a thread whose loads are in flight together

// y of one element from its gate and up value (already converted from fp16).
__device__ __forceinline__ float silu_mul_value(float gate, float up, float gate_up_scale) {
  const float g = round_f32_to_bf16_rne(gate * gate_up_scale);
  const float u = round_f32_to_bf16_rne(up * gate_up_scale);
  const float act = round_f32_to_bf16_rne(silu_f32(g));
  return round_f32_to_bf16_rne(act * u);
}

__device__ __forceinline__ float silu_mul_y(const __half* g_row, const __half* u_row,
                                            int32_t c, float gate_up_scale) {
  return silu_mul_value(__half2float(__ldg(g_row + c)), __half2float(__ldg(u_row + c)),
                        gate_up_scale);
}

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

// Maximum over the CTA, valid in thread 0 (one __syncthreads). `s_warp` holds kSiluWarps floats.
__device__ __forceinline__ float silu_block_max(float local_max, float* s_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  local_max = onecat::sm70::warp_reduce_max(local_max);
  if ((tid & 31) == 0) s_warp[tid >> 5] = local_max;
  __syncthreads();
  // Warp 0 combines the warp maxima (lanes 0..7 hold them); thread 0 has the result.
  float mx = 0.0f;
  if (tid < 32) {
    mx = (tid < kSiluWarps) ? s_warp[tid] : 0.0f;
#pragma unroll
    for (int offset = kSiluWarps / 2; offset > 0; offset >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
  }
  return mx;
}

// Row scale of a one-CTA row: reduces the CTA maximum, thread 0 writes the scale and publishes
// its inverse to the CTA. Returns the inverse scale (two __syncthreads in total).
__device__ __forceinline__ float silu_row_inv_scale(float local_max,
                                                    float* s_warp, float* s_inv_scale,
                                                    float* out_row_scale) {
  const float row_max = silu_block_max(local_max, s_warp);
  if (threadIdx.x == 0) {
    silu_row_scale(row_max, out_row_scale, s_inv_scale);
  }
  __syncthreads();
  return *s_inv_scale;
}

// Compact dedicated vec8 BF16-RNE SwiGLU (fits inside Volta 12 KB L1I: ~5.6 KB SASS vs 33 KB
// monolithic fallback). The row scale is the one of every other variant (`silu_row_inv_scale`).
__global__
__launch_bounds__(kSiluThreads, 4) void qwen4_dflash2_silu_mul_vec8_sm70_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t num_tokens, int32_t n_cols,
    float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ float s_warp[kSiluWarps];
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
  const float inv_scale = silu_row_inv_scale(local_max, s_warp, &s_inv_scale,
                                             out_row_scales + row);
  if (c8 < n_cols) {
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * n_cols + c8) =
        pack_f32x8_to_u4(y0 * inv_scale, y1 * inv_scale, y2 * inv_scale,
                         y3 * inv_scale, y4 * inv_scale, y5 * inv_scale,
                         y6 * inv_scale, y7 * inv_scale);
  }
}

enum class SiluRowMode { kRegisters, kReread };

template <SiluRowMode kMode>
__global__ __launch_bounds__(kSiluThreads, 4) void qwen4_dflash2_silu_mul_row_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t n_cols, float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ float s_warp[kSiluWarps];
  __shared__ float s_inv_scale;
  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  const __half* u_row = g_row + n_cols;
  __half* o_row = out + static_cast<int64_t>(row) * n_cols;

  float y_reg[kMode == SiluRowMode::kRegisters ? kSiluRegisterPerThread : 1];
  float local_max = 0.0f;
  if constexpr (kMode == SiluRowMode::kRegisters) {
    // All loads are issued before the first activation (the compiler otherwise serializes them
    // behind the activations' division fallbacks).
    __half g_in[kSiluRegisterPerThread];
    __half u_in[kSiluRegisterPerThread];
#pragma unroll
    for (int i = 0; i < kSiluRegisterPerThread; ++i) {
      const int32_t c = tid + i * kSiluThreads;
      if (c < n_cols) {
        g_in[i] = __ldg(g_row + c);
        u_in[i] = __ldg(u_row + c);
      }
    }
#pragma unroll
    for (int i = 0; i < kSiluRegisterPerThread; ++i) {
      const int32_t c = tid + i * kSiluThreads;
      float y = 0.0f;
      if (c < n_cols) {
        y = silu_mul_value(__half2float(g_in[i]), __half2float(u_in[i]), gate_up_scale);
        local_max = fmaxf(local_max, fabsf(y));
      }
      y_reg[i] = y;
    }
  } else {
    for (int32_t c = tid; c < n_cols; c += kSiluThreads) {
      local_max = fmaxf(local_max, fabsf(silu_mul_y(g_row, u_row, c, gate_up_scale)));
    }
  }
  const float inv_scale = silu_row_inv_scale(local_max, s_warp, &s_inv_scale,
                                             out_row_scales + row);

  if constexpr (kMode == SiluRowMode::kRegisters) {
#pragma unroll
    for (int i = 0; i < kSiluRegisterPerThread; ++i) {
      const int32_t c = tid + i * kSiluThreads;
      if (c < n_cols) o_row[c] = __float2half_rn(y_reg[i] * inv_scale);
    }
  } else {
    for (int32_t c = tid; c < n_cols; c += kSiluThreads) {
      o_row[c] = __float2half_rn(silu_mul_y(g_row, u_row, c, gate_up_scale) * inv_scale);
    }
  }
}

// One CTA per row with 16 byte loads and stores (n_cols % 8 == 0, 16 byte aligned gate_up and
// out, n_cols <= kSiluSharedMaxCols). A thread handles 8 consecutive columns per step and issues
// the loads of several steps before it computes, which the scalar loop (one dependent load pair
// per step) cannot do.
__global__ __launch_bounds__(kSiluThreads, 4) void qwen4_dflash2_silu_mul_row_shared_vec8_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t n_cols, float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  extern __shared__ uint4 s_y_vec8[];  // y of the row, 8 bf16 bit patterns per uint4
  __shared__ float s_warp[kSiluWarps];
  __shared__ float s_inv_scale;
  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  const int32_t n_vec = n_cols >> 3;

  float local_max = 0.0f;
#pragma unroll kSiluVecUnroll
  for (int32_t v = tid; v < n_vec; v += kSiluThreads) {
    const uint4 g_u4 = __ldg(reinterpret_cast<const uint4*>(g_row) + v);
    const uint4 u_u4 = __ldg(reinterpret_cast<const uint4*>(g_row + n_cols) + v);
    uint32_t packed[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t gw = (p == 0) ? g_u4.x : ((p == 1) ? g_u4.y : ((p == 2) ? g_u4.z : g_u4.w));
      const uint32_t uw = (p == 0) ? u_u4.x : ((p == 1) ? u_u4.y : ((p == 2) ? u_u4.z : u_u4.w));
      const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gw));
      const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&uw));
      const float y0 = silu_mul_value(gf.x, uf.x, gate_up_scale);
      const float y1 = silu_mul_value(gf.y, uf.y, gate_up_scale);
      local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
      packed[p] = (__float_as_uint(y0) >> 16) | (__float_as_uint(y1) & 0xffff0000u);
    }
    s_y_vec8[v] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  }
  const float inv_scale = silu_row_inv_scale(local_max, s_warp, &s_inv_scale,
                                             out_row_scales + row);

  __half* o_row = out + static_cast<int64_t>(row) * n_cols;
#pragma unroll kSiluVecUnroll
  for (int32_t v = tid; v < n_vec; v += kSiluThreads) {
    const uint4 q = s_y_vec8[v];
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
    float f[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      f[2 * p] = __uint_as_float(w[p] << 16) * inv_scale;
      f[2 * p + 1] = __uint_as_float(w[p] & 0xffff0000u) * inv_scale;
    }
    *reinterpret_cast<uint4*>(o_row + static_cast<int64_t>(v) * 8) =
        pack_f32x8_to_u4(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
  }
}

__global__ __launch_bounds__(kSiluThreads, 4) void qwen4_dflash2_silu_mul_chunk_max_kernel(
    const __half* __restrict__ gate_up, float* __restrict__ chunk_max, int32_t n_cols,
    float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);  // x: rows (no 65535 grid limit)
  const int32_t chunk = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ float s_warp[kSiluWarps];
  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  const __half* u_row = g_row + n_cols;

  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < kSiluPerThread; ++i) {
    const int32_t c = chunk * kSiluChunk + tid + i * kSiluThreads;
    if (c < n_cols) {
      local_max = fmaxf(local_max, fabsf(silu_mul_y(g_row, u_row, c, gate_up_scale)));
    }
  }
  const float chunk_abs_max = silu_block_max(local_max, s_warp);
  if (tid == 0) chunk_max[static_cast<int64_t>(row) * gridDim.y + chunk] = chunk_abs_max;
}

__global__ __launch_bounds__(kSiluThreads, 4) void qwen4_dflash2_silu_mul_scale_kernel(
    const __half* __restrict__ gate_up, const float* __restrict__ chunk_max,
    __half* __restrict__ out, float* __restrict__ out_row_scales, int32_t n_cols,
    float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);  // x: rows (no 65535 grid limit)
  const int32_t chunk = static_cast<int32_t>(blockIdx.y);
  const int32_t num_chunks = static_cast<int32_t>(gridDim.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ float s_inv_scale;
  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  const __half* u_row = g_row + n_cols;
  __half* o_row = out + static_cast<int64_t>(row) * n_cols;

  if (tid < 32) {
    // One warp strides over the chunks of the row (any n_cols); max is order independent.
    float mx = 0.0f;
    for (int32_t c = tid; c < num_chunks; c += 32) {
      mx = fmaxf(mx, chunk_max[static_cast<int64_t>(row) * num_chunks + c]);
    }
    mx = onecat::sm70::warp_reduce_max(mx);
    if (tid == 0) {
      float row_scale;
      silu_row_scale(mx, &row_scale, &s_inv_scale);
      if (chunk == 0) out_row_scales[row] = row_scale;
    }
  }
  __syncthreads();
  const float inv_scale = s_inv_scale;
#pragma unroll
  for (int i = 0; i < kSiluPerThread; ++i) {
    const int32_t c = chunk * kSiluChunk + tid + i * kSiluThreads;
    if (c < n_cols) {
      o_row[c] = __float2half_rn(silu_mul_y(g_row, u_row, c, gate_up_scale) * inv_scale);
    }
  }
}

__global__ __launch_bounds__(64, 8) void dflash2_scatter_draft_tokens_kernel(
    const int32_t* __restrict__ draft_ids, int32_t* __restrict__ ver_tokens,
    int32_t num_seqs, int32_t k) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t total = num_seqs * k;
  if (idx >= total) return;
  const int32_t seq = idx / k;
  const int32_t j = idx - seq * k;
  ver_tokens[seq * (k + 1) + 1 + j] = __ldg(draft_ids + idx);
}

// Step-major variant for Inkling-2 RNN-Markov drafts (B-2 device-resident draft path):
// `draft_ids` is step-major [k, num_seqs] (draft_ids[step * num_seqs + seq], the natural
// output layout of the autoregressive Markov loop), scattered into the seq-major verify
// token slab at j = 1..k (anchor slot j = 0 is pre-filled by the host staging pass, exactly
// as for the seq-major `onecat_spec_scatter_draft_tokens`). Same 1-load/1-store profile:
// lmem == 0, no spills, SM70-only, CUDA-Graph safe.
__global__ __launch_bounds__(64, 8) void dflash2_scatter_draft_tokens_stepmajor_kernel(
    const int32_t* __restrict__ draft_ids, int32_t* __restrict__ ver_tokens,
    int32_t num_seqs, int32_t k) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t total = num_seqs * k;
  if (idx >= total) return;
  const int32_t seq = idx / k;
  const int32_t j = idx - seq * k;
  ver_tokens[seq * (k + 1) + 1 + j] = __ldg(draft_ids + j * num_seqs + seq);
}

__global__ __launch_bounds__(256, 4) void qwen4_dflash2_scale_rows_fp16_kernel(
    __half* __restrict__ x_inout, const float* __restrict__ row_scales,
    int32_t num_tokens, int32_t hidden_size, float inv_residual_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (row >= num_tokens || col >= hidden_size) {
    return;
  }
  const float sc = __ldg(row_scales + row) * inv_residual_scale;
  const int64_t idx = static_cast<int64_t>(row) * hidden_size + col;
  x_inout[idx] = __float2half_rn(__half2float(x_inout[idx]) * sc);
}

__global__ __launch_bounds__(64, 8) void hc_stream_mean_4_vec8_fp16_kernel(
    const __half* __restrict__ hyper_in, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hidden_size) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col8 = (static_cast<int32_t>(blockIdx.y) * 64 + threadIdx.x) * 8;
  if (row >= num_tokens || col8 >= hidden_size) {
    return;
  }
  const __half* base = hyper_in + static_cast<int64_t>(row) * 4 * hidden_size + col8;
  const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(base));
  const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(base + hidden_size));
  const uint4 u2 = __ldg(reinterpret_cast<const uint4*>(base + 2 * hidden_size));
  const uint4 u3 = __ldg(reinterpret_cast<const uint4*>(base + 3 * hidden_size));
  float a0, a1, a2, a3, a4, a5, a6, a7;
  float b0, b1, b2, b3, b4, b5, b6, b7;
  unpack_u4_to_f32x8(u0, a0, a1, a2, a3, a4, a5, a6, a7);
  unpack_u4_to_f32x8(u1, b0, b1, b2, b3, b4, b5, b6, b7);
  a0 += b0; a1 += b1; a2 += b2; a3 += b3;
  a4 += b4; a5 += b5; a6 += b6; a7 += b7;
  unpack_u4_to_f32x8(u2, b0, b1, b2, b3, b4, b5, b6, b7);
  a0 += b0; a1 += b1; a2 += b2; a3 += b3;
  a4 += b4; a5 += b5; a6 += b6; a7 += b7;
  unpack_u4_to_f32x8(u3, b0, b1, b2, b3, b4, b5, b6, b7);
  a0 = (a0 + b0) * 0.25f; a1 = (a1 + b1) * 0.25f;
  a2 = (a2 + b2) * 0.25f; a3 = (a3 + b3) * 0.25f;
  a4 = (a4 + b4) * 0.25f; a5 = (a5 + b5) * 0.25f;
  a6 = (a6 + b6) * 0.25f; a7 = (a7 + b7) * 0.25f;
  *reinterpret_cast<uint4*>(out_fp16 + static_cast<int64_t>(row) * hidden_size + col8) =
      pack_f32x8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
}

__global__ __launch_bounds__(256, 4) void hc_stream_mean_generic_fp16_kernel(
    const __half* __restrict__ hyper_in, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_size,
    float inv_hc_count) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (row >= num_tokens || col >= hidden_size) {
    return;
  }
  const __half* base =
      hyper_in + static_cast<int64_t>(row) * hc_count * hidden_size + col;
  float acc = 0.0f;
  for (int32_t s = 0; s < hc_count; ++s) {
    acc += __half2float(__ldg(base + static_cast<int64_t>(s) * hidden_size));
  }
  out_fp16[static_cast<int64_t>(row) * hidden_size + col] =
      __float2half_rn(acc * inv_hc_count);
}


}  // namespace

extern "C" {

OnecatStatus onecat_spec_grouped_conv_fp16(
    const OnecatSpecGroupedConvDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_grouped_conv_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const int32_t block_size = desc->block_size;
  const int32_t num_groups = desc->num_groups;
  const int32_t group_size = desc->group_size;
  const int32_t taps = desc->taps;
  if (num_tokens < 0 || hidden_size <= 0 || block_size <= 0 ||
      num_groups <= 0 || group_size <= 0 || taps <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_grouped_conv_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->x == nullptr || desc->delta_full == nullptr ||
      desc->base == nullptr || desc->out == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_grouped_conv_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_grouped_conv_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float inv_in_res_scale =
      (desc->in_residual_scale > 0.0f) ? (1.0f / desc->in_residual_scale) : 1.0f;
  if (taps == 2 && group_size == 16 && (hidden_size & 7) == 0 &&
      hidden_size == num_groups * 16 &&
      ((reinterpret_cast<uintptr_t>(desc->x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->base) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out) & 15u) == 0u)) {
    const dim3 grid(
        static_cast<unsigned int>(num_tokens),
        static_cast<unsigned int>(ceil_div<int32_t>(hidden_size >> 3, 64)));
    qwen4_dflash2_grouped_conv_vec8_kernel<<<grid, 64, 0, cu_stream>>>(
        static_cast<const __half*>(desc->x),
        static_cast<const __half*>(desc->delta_full),
        static_cast<const __half*>(desc->base), static_cast<__half*>(desc->out),
        desc->in_row_scales, num_tokens, hidden_size, block_size, num_groups,
        desc->delta_row_stride, desc->delta_side_offset, desc->output_scale,
        inv_in_res_scale);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_spec_grouped_conv_fp16(vec8)");
  }
  const dim3 grid(
      static_cast<unsigned int>(num_tokens),
      static_cast<unsigned int>(ceil_div<int32_t>(hidden_size, 256)));
  qwen4_dflash2_grouped_conv_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->x),
      static_cast<const __half*>(desc->delta_full),
      static_cast<const __half*>(desc->base), static_cast<__half*>(desc->out),
      desc->in_row_scales, num_tokens, hidden_size, block_size, num_groups,
      group_size, taps, desc->delta_row_stride, desc->delta_side_offset,
      desc->output_scale, inv_in_res_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_grouped_conv_fp16");
}

OnecatStatus onecat_spec_rmsnorm_f32_res(const OnecatSpecRmsNormResDesc* desc,
                                         OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_rmsnorm_f32_res: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  if (num_tokens < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_rmsnorm_f32_res: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->x == nullptr || desc->weight == nullptr || desc->out == nullptr) {
    onecat::detail::set_last_error("onecat_spec_rmsnorm_f32_res: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_rmsnorm_f32_res");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (hidden_size == 2048 &&
      ((reinterpret_cast<uintptr_t>(desc->x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out) & 15u) == 0u) &&
      (desc->residual_f32 == nullptr ||
       ((reinterpret_cast<uintptr_t>(desc->residual_f32) & 15u) == 0u))) {
    qwen4_dflash2_rmsnorm_f32_res_h2048_kernel<<<
        static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->x),
        static_cast<float*>(desc->residual_f32),
        static_cast<const __half*>(desc->weight),
        static_cast<__half*>(desc->out), num_tokens, desc->eps,
        desc->residual_scale, desc->has_residual);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_spec_rmsnorm_f32_res(h2048)");
  }
  qwen4_dflash2_rmsnorm_f32_res_kernel<<<static_cast<unsigned int>(num_tokens),
                                         256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->x),
      static_cast<float*>(desc->residual_f32),
      static_cast<const __half*>(desc->weight), static_cast<__half*>(desc->out),
      num_tokens, hidden_size, desc->eps, desc->residual_scale,
      desc->has_residual);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_rmsnorm_f32_res");
}

size_t onecat_spec_silu_mul_scratch_bytes(int32_t num_tokens, int32_t n_cols) {
  if (num_tokens <= 0 || n_cols <= 0) return 0;
  return static_cast<size_t>(num_tokens) *
         static_cast<size_t>(onecat::sm70::silu_num_chunks(n_cols)) * sizeof(float);
}

OnecatStatus onecat_spec_silu_mul_sm70(const void* gate_up, void* out,
                                       void* out_row_scales, void* scratch,
                                       size_t scratch_bytes, int32_t num_tokens,
                                       int32_t n_cols, float gate_up_scale,
                                       OnecatStream stream) {
  if (num_tokens < 0 || n_cols <= 0) {
    onecat::detail::set_last_error("onecat_spec_silu_mul_sm70: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (gate_up == nullptr || out == nullptr || out_row_scales == nullptr ||
      scratch == nullptr) {
    onecat::detail::set_last_error("onecat_spec_silu_mul_sm70: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (scratch_bytes < onecat_spec_silu_mul_scratch_bytes(num_tokens, n_cols)) {
    onecat::detail::set_last_error(
        "onecat_spec_silu_mul_sm70: scratch smaller than onecat_spec_silu_mul_scratch_bytes");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int device = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(device);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_silu_mul_sm70");
  }
  int32_t sm_count = 0;
  if (const OnecatStatus status = onecat::detail::device_sm_count(device, &sm_count);
      status != ONECAT_OK) {
    return status;
  }
  const bool vec8_aligned = onecat::sm70::silu_vec8_aligned(gate_up, out, n_cols);
  return onecat::sm70::dflash2_silu_mul_launch(
      onecat::sm70::select_silu_mul_variant(num_tokens, n_cols, sm_count, vec8_aligned),
      gate_up, out, out_row_scales, scratch, num_tokens, n_cols, gate_up_scale,
      stream);
}

OnecatStatus onecat_spec_scale_rows_fp16(void* x_inout, const void* row_scales,
                                         int32_t num_tokens,
                                         int32_t hidden_size,
                                         float residual_scale,
                                         OnecatStream stream) {
  if (num_tokens < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_scale_rows_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (x_inout == nullptr || row_scales == nullptr) {
    onecat::detail::set_last_error("onecat_spec_scale_rows_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_scale_rows_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float inv_res_scale =
      (residual_scale > 0.0f) ? (1.0f / residual_scale) : 1.0f;
  const dim3 grid(
      static_cast<unsigned int>(num_tokens),
      static_cast<unsigned int>(ceil_div<int32_t>(hidden_size, 256)));
  qwen4_dflash2_scale_rows_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<__half*>(x_inout), static_cast<const float*>(row_scales),
      num_tokens, hidden_size, inv_res_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_scale_rows_fp16");
}

OnecatStatus onecat_spec_scatter_draft_tokens(const int32_t* draft_ids,
                                              int32_t* ver_tokens,
                                              int32_t num_seqs, int32_t k,
                                              OnecatStream stream) {
  if (num_seqs <= 0 || k <= 0) return ONECAT_OK;
  if (draft_ids == nullptr || ver_tokens == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_scatter_draft_tokens: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_scatter_draft_tokens");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total = num_seqs * k;
  const unsigned int blocks = static_cast<unsigned int>((total + 63) / 64);
  dflash2_scatter_draft_tokens_kernel<<<blocks, 64u, 0, cu_stream>>>(
      draft_ids, ver_tokens, num_seqs, k);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_scatter_draft_tokens");
}

OnecatStatus onecat_spec_scatter_draft_tokens_stepmajor(const int32_t* draft_ids,
                                               int32_t* ver_tokens,
                                               int32_t num_seqs, int32_t k,
                                               OnecatStream stream) {
  if (num_seqs <= 0 || k <= 0) return ONECAT_OK;
  if (draft_ids == nullptr || ver_tokens == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_scatter_draft_tokens_stepmajor: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_scatter_draft_tokens_stepmajor");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total = num_seqs * k;
  const unsigned int blocks = static_cast<unsigned int>((total + 63) / 64);
  dflash2_scatter_draft_tokens_stepmajor_kernel<<<blocks, 64u, 0, cu_stream>>>(
      draft_ids, ver_tokens, num_seqs, k);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_scatter_draft_tokens_stepmajor");
}

OnecatStatus onecat_hc_stream_mean_fp16(const void* hyper_in, void* out_fp16,
                                        int32_t num_tokens, int32_t hc_count,
                                        int32_t hidden_size,
                                        OnecatStream stream) {
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_stream_mean_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (hyper_in == nullptr || out_fp16 == nullptr) {
    onecat::detail::set_last_error("onecat_hc_stream_mean_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_stream_mean_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (hc_count == 4 && (hidden_size & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(hyper_in) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u)) {
    const dim3 grid(
        static_cast<unsigned int>(num_tokens),
        static_cast<unsigned int>(ceil_div<int32_t>(hidden_size >> 3, 64)));
    hc_stream_mean_4_vec8_fp16_kernel<<<grid, 64, 0, cu_stream>>>(
        static_cast<const __half*>(hyper_in), static_cast<__half*>(out_fp16),
        num_tokens, hidden_size);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_stream_mean_fp16(vec8)");
  }
  const dim3 grid(
      static_cast<unsigned int>(num_tokens),
      static_cast<unsigned int>(ceil_div<int32_t>(hidden_size, 256)));
  hc_stream_mean_generic_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(hyper_in), static_cast<__half*>(out_fp16),
      num_tokens, hc_count, hidden_size, 1.0f / static_cast<float>(hc_count));
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_stream_mean_fp16");
}

}  // extern "C"

namespace onecat::sm70 {

OnecatStatus dflash2_silu_mul_launch(SiluMulVariant variant, const void* gate_up, void* out,
                                     void* out_row_scales, void* scratch, int32_t num_tokens,
                                     int32_t n_cols, float gate_up_scale,
                                     OnecatStream stream) {
  if (!silu_variant_applies(variant, n_cols, silu_vec8_aligned(gate_up, out, n_cols))) {
    onecat::detail::set_last_error("dflash2_silu_mul_launch: variant cannot run this shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* in = static_cast<const __half*>(gate_up);
  auto* o = static_cast<__half*>(out);
  auto* scales = static_cast<float*>(out_row_scales);
  const unsigned int rows = static_cast<unsigned int>(num_tokens);
  switch (variant) {
    case SiluMulVariant::kVec8:
      qwen4_dflash2_silu_mul_vec8_sm70_kernel<<<rows, kSiluThreads, 0, cu_stream>>>(
          in, o, scales, num_tokens, n_cols, gate_up_scale);
      return onecat::detail::check_cuda(cudaGetLastError(), "onecat_spec_silu_mul_sm70(vec8)");
    case SiluMulVariant::kRowRegisters:
      qwen4_dflash2_silu_mul_row_kernel<SiluRowMode::kRegisters>
          <<<rows, kSiluThreads, 0, cu_stream>>>(in, o, scales, n_cols, gate_up_scale);
      return onecat::detail::check_cuda(cudaGetLastError(), "onecat_spec_silu_mul_sm70(row)");
    case SiluMulVariant::kRowSharedVec8:
      qwen4_dflash2_silu_mul_row_shared_vec8_kernel<<<rows, kSiluThreads,
                                                      static_cast<size_t>(n_cols) * sizeof(uint16_t),
                                                      cu_stream>>>(
          in, o, scales, n_cols, gate_up_scale);
      return onecat::detail::check_cuda(cudaGetLastError(),
                                        "onecat_spec_silu_mul_sm70(shared vec8)");
    case SiluMulVariant::kRowReread:
      qwen4_dflash2_silu_mul_row_kernel<SiluRowMode::kReread>
          <<<rows, kSiluThreads, 0, cu_stream>>>(in, o, scales, n_cols, gate_up_scale);
      return onecat::detail::check_cuda(cudaGetLastError(), "onecat_spec_silu_mul_sm70(reread)");
    case SiluMulVariant::kChunked: {
      const dim3 grid(rows, static_cast<unsigned int>(silu_num_chunks(n_cols)), 1u);
      qwen4_dflash2_silu_mul_chunk_max_kernel<<<grid, kSiluThreads, 0, cu_stream>>>(
          in, static_cast<float*>(scratch), n_cols, gate_up_scale);
      qwen4_dflash2_silu_mul_scale_kernel<<<grid, kSiluThreads, 0, cu_stream>>>(
          in, static_cast<const float*>(scratch), o, scales, n_cols, gate_up_scale);
      return onecat::detail::check_cuda(cudaGetLastError(), "onecat_spec_silu_mul_sm70(chunked)");
    }
  }
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace onecat::sm70

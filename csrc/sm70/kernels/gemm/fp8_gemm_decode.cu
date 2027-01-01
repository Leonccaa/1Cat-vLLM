// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 FP8 E4M3 Decode / Small-M Direct GEMV & QPN8 HMMA884 (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#if !defined(ONECAT_TARGET_SM75)
#include "fp8_dense_tc.h"
#endif
#include "fp8_gemm_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::fp8x8_qpn8_to_half2x4_unscaled;
using onecat::sm70::MmaAcc8;
using onecat::sm70::qpn8_col_from_lane;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::fp8_detail::block_scale_f32;
using onecat::sm70::fp8_detail::scale_k_block;
using onecat::sm70::fp8_detail::scale_row_block;

// ============================================================================
// 2. Decode / Small-M Vectorized Blockwise FP8 GEMV Kernel (lmem == 0)
// ============================================================================

__device__ __forceinline__ float dot8_u4_scaled_f32(uint4 av, float w0,
                                                    float w1, float w2,
                                                    float w3, float w4,
                                                    float w5, float w6,
                                                    float w7) {
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(a01.x, w0, a01.y * w1);
  s = fmaf(a23.x, w2, s);
  s = fmaf(a23.y, w3, s);
  s = fmaf(a45.x, w4, s);
  s = fmaf(a45.y, w5, s);
  s = fmaf(a67.x, w6, s);
  s = fmaf(a67.y, w7, s);
  return s;
}

template <int MaxM, typename ScaleT>
__global__ __launch_bounds__(128, 4) void fp8_block_gemv_vec8_sm70_kernel(
    const half* __restrict__ input, const uint8_t* __restrict__ w_codes,
    const ScaleT* __restrict__ w_scales, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k, int block_n, int block_k,
    int num_kb) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int col = blockIdx.x * warps_per_block + warp;
  if (col >= n) {
    return;
  }

  const int k_vec = k >> 3;
  const int nb = scale_row_block<ScaleT>(col, block_n);
  const uint2* w_u2 = reinterpret_cast<const uint2*>(w_codes) +
                      static_cast<size_t>(col) * k_vec;
  const ScaleT* sc_row = w_scales + static_cast<size_t>(nb) * num_kb;
  const float bval =
      (lane == 0 && bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;

  const int row_stride = static_cast<int>(gridDim.y) * MaxM;
  for (int row_base = static_cast<int>(blockIdx.y) * MaxM; row_base < m;
       row_base += row_stride) {
    const int m_rem = m - row_base;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(
        input + static_cast<size_t>(row_base) * k);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
      const uint2 q = __ldcs(w_u2 + kv);
      const int kb = scale_k_block<ScaleT>(kv << 3, block_k);
      const float sc = block_scale_f32(__ldg(sc_row + kb)) * 256.0f;

      half2 h01, h23, h45, h67;
      fp8x4_linear_to_half2x2_unscaled(q.x, h01, h23);
      fp8x4_linear_to_half2x2_unscaled(q.y, h45, h67);

      const float2 f01 = __half22float2(h01);
      const float2 f23 = __half22float2(h23);
      const float2 f45 = __half22float2(h45);
      const float2 f67 = __half22float2(h67);

      if constexpr (MaxM == 1) {
        const float d0 = dot8_u4_scaled_f32(__ldg(a_u4 + kv), f01.x, f01.y,
                                            f23.x, f23.y, f45.x, f45.y, f67.x,
                                            f67.y);
        acc0 = fmaf(d0, sc, acc0);
      } else {
        const float w0 = f01.x * sc;
        const float w1 = f01.y * sc;
        const float w2 = f23.x * sc;
        const float w3 = f23.y * sc;
        const float w4 = f45.x * sc;
        const float w5 = f45.y * sc;
        const float w6 = f67.x * sc;
        const float w7 = f67.y * sc;

        acc0 += dot8_u4_scaled_f32(__ldg(a_u4 + kv), w0, w1, w2, w3, w4, w5, w6,
                                   w7);
        if constexpr (MaxM >= 2) {
          if (1 < m_rem)
            acc1 += dot8_u4_scaled_f32(
                __ldg(a_u4 + static_cast<size_t>(1) * k_vec + kv), w0, w1, w2,
                w3, w4, w5, w6, w7);
        }
        if constexpr (MaxM >= 3) {
          if (2 < m_rem)
            acc2 += dot8_u4_scaled_f32(
                __ldg(a_u4 + static_cast<size_t>(2) * k_vec + kv), w0, w1, w2,
                w3, w4, w5, w6, w7);
        }
        if constexpr (MaxM >= 4) {
          if (3 < m_rem)
            acc3 += dot8_u4_scaled_f32(
                __ldg(a_u4 + static_cast<size_t>(3) * k_vec + kv), w0, w1, w2,
                w3, w4, w5, w6, w7);
        }
        if constexpr (MaxM >= 5) {
          if (4 < m_rem)
            acc4 += dot8_u4_scaled_f32(
                __ldg(a_u4 + static_cast<size_t>(4) * k_vec + kv), w0, w1, w2,
                w3, w4, w5, w6, w7);
        }
        if constexpr (MaxM >= 6) {
          if (5 < m_rem)
            acc5 += dot8_u4_scaled_f32(
                __ldg(a_u4 + static_cast<size_t>(5) * k_vec + kv), w0, w1, w2,
                w3, w4, w5, w6, w7);
        }
        if constexpr (MaxM >= 7) {
          if (6 < m_rem)
            acc6 += dot8_u4_scaled_f32(
                __ldg(a_u4 + static_cast<size_t>(6) * k_vec + kv), w0, w1, w2,
                w3, w4, w5, w6, w7);
        }
        if constexpr (MaxM >= 8) {
          if (7 < m_rem)
            acc7 += dot8_u4_scaled_f32(
                __ldg(a_u4 + static_cast<size_t>(7) * k_vec + kv), w0, w1, w2,
                w3, w4, w5, w6, w7);
        }
      }
    }

    acc0 = warp_reduce_sum(acc0);
    if constexpr (MaxM >= 2) {
      if (1 < m_rem) acc1 = warp_reduce_sum(acc1);
    }
    if constexpr (MaxM >= 3) {
      if (2 < m_rem) acc2 = warp_reduce_sum(acc2);
    }
    if constexpr (MaxM >= 4) {
      if (3 < m_rem) acc3 = warp_reduce_sum(acc3);
    }
    if constexpr (MaxM >= 5) {
      if (4 < m_rem) acc4 = warp_reduce_sum(acc4);
    }
    if constexpr (MaxM >= 6) {
      if (5 < m_rem) acc5 = warp_reduce_sum(acc5);
    }
    if constexpr (MaxM >= 7) {
      if (6 < m_rem) acc6 = warp_reduce_sum(acc6);
    }
    if constexpr (MaxM >= 8) {
      if (7 < m_rem) acc7 = warp_reduce_sum(acc7);
    }

    if (lane == 0) {
      output[static_cast<size_t>(row_base + 0) * n + col] =
          __float2half_rn(acc0 + bval);
      if constexpr (MaxM >= 2) {
        if (1 < m_rem)
          output[static_cast<size_t>(row_base + 1) * n + col] =
              __float2half_rn(acc1 + bval);
      }
      if constexpr (MaxM >= 3) {
        if (2 < m_rem)
          output[static_cast<size_t>(row_base + 2) * n + col] =
              __float2half_rn(acc2 + bval);
      }
      if constexpr (MaxM >= 4) {
        if (3 < m_rem)
          output[static_cast<size_t>(row_base + 3) * n + col] =
              __float2half_rn(acc3 + bval);
      }
      if constexpr (MaxM >= 5) {
        if (4 < m_rem)
          output[static_cast<size_t>(row_base + 4) * n + col] =
              __float2half_rn(acc4 + bval);
      }
      if constexpr (MaxM >= 6) {
        if (5 < m_rem)
          output[static_cast<size_t>(row_base + 5) * n + col] =
              __float2half_rn(acc5 + bval);
      }
      if constexpr (MaxM >= 7) {
        if (6 < m_rem)
          output[static_cast<size_t>(row_base + 6) * n + col] =
              __float2half_rn(acc6 + bval);
      }
      if constexpr (MaxM >= 8) {
        if (7 < m_rem)
          output[static_cast<size_t>(row_base + 7) * n + col] =
              __float2half_rn(acc7 + bval);
      }
    }
  }
}

template <typename ScaleT>
__global__ void fp8_block_gemv_scalar_sm70_kernel(
    const half* __restrict__ input, const uint8_t* __restrict__ w_codes,
    const ScaleT* __restrict__ w_scales, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k, int block_n, int block_k,
    int num_kb) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int col = blockIdx.x * warps_per_block + warp;
  if (col >= n) {
    return;
  }

  const int nb = scale_row_block<ScaleT>(col, block_n);
  const uint8_t* w_row = w_codes + static_cast<size_t>(col) * k;
  const ScaleT* sc_row = w_scales + static_cast<size_t>(nb) * num_kb;
  const float bval =
      (lane == 0 && bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;

  for (int row = static_cast<int>(blockIdx.y); row < m;
       row += static_cast<int>(gridDim.y)) {
    const half* a_row = input + static_cast<size_t>(row) * k;
    float acc = 0.0f;
    for (int ki = lane; ki < k; ki += 32) {
      const float w =
          fp8_e4m3_to_f32(w_row[ki]) *
          block_scale_f32(__ldg(sc_row + scale_k_block<ScaleT>(ki, block_k)));
      acc = fmaf(__half2float(a_row[ki]), w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      output[static_cast<size_t>(row) * n + col] = __float2half_rn(acc + bval);
    }
  }
}

// ============================================================================
// 3. SM70 QPN8 HMMA884 Kernel (mma.m8n8k4, 512B uint4 loads, ZERO __hmul2!)
// ============================================================================

template <int SplitK, int RowTiles>
__global__ __launch_bounds__(
    32 * SplitK,
    (SplitK <= 4
         ? 4
         : 2)) void fp8_qpn8_hmma_sm70_kernel(const uint4* __restrict__ qpn8_codes,
                                              const float* __restrict__ w_scales,
                                              const half* __restrict__ input,
                                              const half* __restrict__ bias,
                                              half* __restrict__ output, int m,
                                              int n, int k, int block_n,
                                              int block_k, int num_kb) {
  static_assert(RowTiles == 1 || RowTiles == 2, "RowTiles must be 1 or 2");
  constexpr int kElems = RowTiles * 256;
  __shared__ float partials[SplitK][kElems];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int groups_k16 = k >> 4;
  const bool per_channel = (block_n == 1 && block_k >= k);
  const int groups_per_kb = block_k >> 4;
  const int nb = per_channel ? 0 : ((tile * 32) / block_n);
  const uint4* tile_codes =
      qpn8_codes + static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const float* sc_row = w_scales + static_cast<size_t>(nb) * num_kb;

  const int row_stride = static_cast<int>(gridDim.y) * (RowTiles * 8);
  for (int row_base = static_cast<int>(blockIdx.y) * (RowTiles * 8);
       row_base < m; row_base += row_stride) {
    const int row0 = row_base + local_row;
    const int row1 = row_base + 8 + local_row;
    const half* a_ptr0 =
        (row0 < m) ? (input + static_cast<size_t>(row0) * k) : nullptr;
    const half* a_ptr1 = (RowTiles == 2 && row1 < m)
                             ? (input + static_cast<size_t>(row1) * k)
                             : nullptr;

    MmaAcc8 total0, total1;
    total0.zero();
    total1.zero();

    if (per_channel) {
      for (int g = warp; g < groups_k16; g += SplitK) {
        const uint4 q16 = __ldcs(tile_codes + static_cast<size_t>(g) * 32);
        half2 w0, w1, w2, w3, w4, w5, w6, w7;
        fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), w0, w1, w2,
                                       w3);
        fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), w4, w5, w6,
                                       w7);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w1);
        const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w2);
        const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w3);
        const uint32_t b4 = *reinterpret_cast<const uint32_t*>(&w4);
        const uint32_t b5 = *reinterpret_cast<const uint32_t*>(&w5);
        const uint32_t b6 = *reinterpret_cast<const uint32_t*>(&w6);
        const uint32_t b7 = *reinterpret_cast<const uint32_t*>(&w7);
        uint4 a0_01 = make_uint4(0, 0, 0, 0);
        uint4 a0_23 = make_uint4(0, 0, 0, 0);
        if (a_ptr0 != nullptr) {
          a0_01 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + g * 16));
          a0_23 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + g * 16 + 8));
        }
        total0.mma(a0_01.x, a0_01.y, b0, b1);
        total0.mma(a0_01.z, a0_01.w, b2, b3);
        total0.mma(a0_23.x, a0_23.y, b4, b5);
        total0.mma(a0_23.z, a0_23.w, b6, b7);
        if constexpr (RowTiles == 2) {
          uint4 a1_01 = make_uint4(0, 0, 0, 0);
          uint4 a1_23 = make_uint4(0, 0, 0, 0);
          if (a_ptr1 != nullptr) {
            a1_01 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + g * 16));
            a1_23 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + g * 16 + 8));
          }
          total1.mma(a1_01.x, a1_01.y, b0, b1);
          total1.mma(a1_01.z, a1_01.w, b2, b3);
          total1.mma(a1_23.x, a1_23.y, b4, b5);
          total1.mma(a1_23.z, a1_23.w, b6, b7);
        }
      }
    } else {
      for (int kb = warp; kb < num_kb; kb += SplitK) {
      const int g_begin = kb * groups_per_kb;
      const int g_end = (g_begin + groups_per_kb < groups_k16)
                            ? (g_begin + groups_per_kb)
                            : groups_k16;
      const float sc = __ldg(sc_row + kb) * 256.0f;

      MmaAcc8 blk0, blk1;
      blk0.zero();
      blk1.zero();

      for (int g = g_begin; g < g_end; ++g) {
        const uint4 q16 = __ldcs(tile_codes + static_cast<size_t>(g) * 32);
        half2 w0, w1, w2, w3, w4, w5, w6, w7;
        fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), w0, w1, w2,
                                       w3);
        fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), w4, w5, w6,
                                       w7);

        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w1);
        const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w2);
        const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w3);
        const uint32_t b4 = *reinterpret_cast<const uint32_t*>(&w4);
        const uint32_t b5 = *reinterpret_cast<const uint32_t*>(&w5);
        const uint32_t b6 = *reinterpret_cast<const uint32_t*>(&w6);
        const uint32_t b7 = *reinterpret_cast<const uint32_t*>(&w7);

        uint4 a0_01 = make_uint4(0, 0, 0, 0);
        uint4 a0_23 = make_uint4(0, 0, 0, 0);
        if (a_ptr0 != nullptr) {
          a0_01 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + g * 16));
          a0_23 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + g * 16 + 8));
        }
        blk0.mma(a0_01.x, a0_01.y, b0, b1);
        blk0.mma(a0_01.z, a0_01.w, b2, b3);
        blk0.mma(a0_23.x, a0_23.y, b4, b5);
        blk0.mma(a0_23.z, a0_23.w, b6, b7);

        if constexpr (RowTiles == 2) {
          uint4 a1_01 = make_uint4(0, 0, 0, 0);
          uint4 a1_23 = make_uint4(0, 0, 0, 0);
          if (a_ptr1 != nullptr) {
            a1_01 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + g * 16));
            a1_23 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + g * 16 + 8));
          }
          blk1.mma(a1_01.x, a1_01.y, b0, b1);
          blk1.mma(a1_01.z, a1_01.w, b2, b3);
          blk1.mma(a1_23.x, a1_23.y, b4, b5);
          blk1.mma(a1_23.z, a1_23.w, b6, b7);
        }
      }

      total0.v0 = fmaf(blk0.v0, sc, total0.v0);
      total0.v1 = fmaf(blk0.v1, sc, total0.v1);
      total0.v2 = fmaf(blk0.v2, sc, total0.v2);
      total0.v3 = fmaf(blk0.v3, sc, total0.v3);
      total0.v4 = fmaf(blk0.v4, sc, total0.v4);
      total0.v5 = fmaf(blk0.v5, sc, total0.v5);
      total0.v6 = fmaf(blk0.v6, sc, total0.v6);
      total0.v7 = fmaf(blk0.v7, sc, total0.v7);

      if constexpr (RowTiles == 2) {
        total1.v0 = fmaf(blk1.v0, sc, total1.v0);
        total1.v1 = fmaf(blk1.v1, sc, total1.v1);
        total1.v2 = fmaf(blk1.v2, sc, total1.v2);
        total1.v3 = fmaf(blk1.v3, sc, total1.v3);
        total1.v4 = fmaf(blk1.v4, sc, total1.v4);
        total1.v5 = fmaf(blk1.v5, sc, total1.v5);
        total1.v6 = fmaf(blk1.v6, sc, total1.v6);
        total1.v7 = fmaf(blk1.v7, sc, total1.v7);
      }
      }
    }

    total0.store_smem(partials[warp], 0, 32, lane);
    if constexpr (RowTiles == 2) {
      total1.store_smem(partials[warp], 8, 32, lane);
    }
    __syncthreads();

    for (int e = threadIdx.x; e < kElems; e += blockDim.x) {
      const int r = row_base + (e >> 5);
      const int col = tile * 32 + (e & 31);
      if (r < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) {
          sum += partials[w][e];
        }
        if (per_channel) {
          sum *= __ldg(w_scales + col) * 256.0f;
        }
        if (bias != nullptr) {
          sum += __half2float(__ldg(bias + col));
        }
        output[static_cast<size_t>(r) * n + col] = __float2half_rn(sum);
      }
    }
    __syncthreads();
  }
}


template <int SplitK, int RowTiles>
__global__ __launch_bounds__(
    32 * SplitK,
    (SplitK <= 4 ? 4 : 2)) void fp8_qpn8_perch_hmma_sm70_kernel(
    const uint4* __restrict__ qpn8_codes, const float* __restrict__ w_scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k) {
  static_assert(RowTiles == 1 || RowTiles == 2, "RowTiles must be 1 or 2");
  constexpr int kElems = RowTiles * 256;
  __shared__ float partials[SplitK][kElems];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int groups_k16 = k >> 4;
  const uint4* tile_codes =
      qpn8_codes + static_cast<size_t>(tile) * groups_k16 * 32 + lane;

  const int row_stride = static_cast<int>(gridDim.y) * (RowTiles * 8);
  for (int row_base = static_cast<int>(blockIdx.y) * (RowTiles * 8);
       row_base < m; row_base += row_stride) {
    const int row0 = row_base + local_row;
    const int row1 = row_base + 8 + local_row;
    const half* a_ptr0 =
        (row0 < m) ? (input + static_cast<size_t>(row0) * k) : nullptr;
    const half* a_ptr1 = (RowTiles == 2 && row1 < m)
                             ? (input + static_cast<size_t>(row1) * k)
                             : nullptr;

    MmaAcc8 total0, total1;
    total0.zero();
    total1.zero();

    for (int g = warp; g < groups_k16; g += SplitK) {
      const uint4 q16 = __ldcs(tile_codes + static_cast<size_t>(g) * 32);
      half2 w0, w1, w2, w3, w4, w5, w6, w7;
      fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), w0, w1, w2, w3);
      fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), w4, w5, w6, w7);

      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w0);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w1);
      const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w2);
      const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w3);
      const uint32_t b4 = *reinterpret_cast<const uint32_t*>(&w4);
      const uint32_t b5 = *reinterpret_cast<const uint32_t*>(&w5);
      const uint32_t b6 = *reinterpret_cast<const uint32_t*>(&w6);
      const uint32_t b7 = *reinterpret_cast<const uint32_t*>(&w7);

      uint4 a0_01 = make_uint4(0, 0, 0, 0);
      uint4 a0_23 = make_uint4(0, 0, 0, 0);
      if (a_ptr0 != nullptr) {
        a0_01 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + g * 16));
        a0_23 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + g * 16 + 8));
      }
      total0.mma(a0_01.x, a0_01.y, b0, b1);
      total0.mma(a0_01.z, a0_01.w, b2, b3);
      total0.mma(a0_23.x, a0_23.y, b4, b5);
      total0.mma(a0_23.z, a0_23.w, b6, b7);

      if constexpr (RowTiles == 2) {
        uint4 a1_01 = make_uint4(0, 0, 0, 0);
        uint4 a1_23 = make_uint4(0, 0, 0, 0);
        if (a_ptr1 != nullptr) {
          a1_01 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + g * 16));
          a1_23 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + g * 16 + 8));
        }
        total1.mma(a1_01.x, a1_01.y, b0, b1);
        total1.mma(a1_01.z, a1_01.w, b2, b3);
        total1.mma(a1_23.x, a1_23.y, b4, b5);
        total1.mma(a1_23.z, a1_23.w, b6, b7);
      }
    }

    total0.store_smem(partials[warp], 0, 32, lane);
    if constexpr (RowTiles == 2) {
      total1.store_smem(partials[warp], 8, 32, lane);
    }
    __syncthreads();

    for (int e = threadIdx.x; e < kElems; e += blockDim.x) {
      const int r = row_base + (e >> 5);
      const int col = tile * 32 + (e & 31);
      if (r < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) {
          sum += partials[w][e];
        }
        sum *= __ldg(w_scales + col) * 256.0f;
        if (bias != nullptr) {
          sum += __half2float(__ldg(bias + col));
        }
        output[static_cast<size_t>(r) * n + col] = __float2half_rn(sum);
      }
    }
    __syncthreads();
  }
}

// Single-kernel TileCols={8,16} SplitK=8 per-channel FP8 QPN8 HMMA884 (SM70):
// Doubles/quadruples CTA count on 80 V100 SMs (e.g., q_b N=4096 -> 512 CTAs,
// o_proj/dense N=6144 -> 384 CTAs), eliminates the 2-kernel ctask2+red launch
// overhead & workspace traffic at M=9..16, uses in-warp quadpair shuffle
// reduction (2x-4x smaller SMEM for 6-10 CTAs/SM), interleaved A loads,
// vectorized uint4 stores, and compile-time HasBias to avoid speculative null
// bias loads.
template <int TileCols, int SplitK, int RowTiles, int FixedK, int UnrollN,
          int MinBlocks, bool HasBias>
__global__ __launch_bounds__(TileCols * SplitK, MinBlocks) void
fp8_qpn8_perch_tile_hmma_sm70_kernel(
    const uint4* __restrict__ qpn8_codes, const float* __restrict__ w_scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k) {
  static_assert(TileCols == 8 || TileCols == 16);
  static_assert(RowTiles == 1 || RowTiles == 2);
  constexpr int kThreads = TileCols * SplitK;
  static_assert((kThreads & 31) == 0);
  constexpr int kWarps = kThreads / 32;
  constexpr int kSlicesPerWarp = 32 / TileCols;
  constexpr int kQuadsPerTile = TileCols / 8;
  constexpr int kRowCols = RowTiles * 8 * TileCols;

  __shared__ float partials[kWarps][kRowCols];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int qp = (lane >> 2) & 3;
  const int slice_in_warp = qp / kQuadsPerTile;
  const int k_slice = warp_id * kSlicesPerWarp + slice_in_warp;

  const int out_tile = static_cast<int>(blockIdx.x);
  const int global_col0 = out_tile * TileCols;
  const int qpn_tile = global_col0 >> 5;
  const int sub_tile = out_tile & (kSlicesPerWarp - 1);
  const int mapped_lane =
      (lane & 19) |
      (((qp & (kQuadsPerTile - 1)) + sub_tile * kQuadsPerTile) << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int groups_k16 = (FixedK > 0) ? (FixedK >> 4) : (k >> 4);
  const int row_base = static_cast<int>(blockIdx.y) * (RowTiles * 8);
  const int row0 = row_base + local_row;
  const int row1 = row_base + 8 + local_row;
  const bool ok0 = (row0 < m);
  const bool ok1 = (RowTiles == 2) && (row1 < m);

  const uint4* w_ptr =
      qpn8_codes +
      (static_cast<size_t>(qpn_tile) * groups_k16 + k_slice) * 32u +
      mapped_lane;
  const half* a_ptr0 =
      ok0 ? (input + static_cast<size_t>(row0) * k + k_slice * 16) : input;
  const half* a_ptr1 =
      ok1 ? (input + static_cast<size_t>(row1) * k + k_slice * 16) : input;

  MmaAcc8 total0, total1;
  total0.zero();
  total1.zero();

  constexpr int kWStep = SplitK * 32;
  constexpr int kAStep = SplitK * 16;

  auto step_body = [&](const uint4* wp, const half* ap0, const half* ap1) {
    const uint4 q16 = __ldcs(wp);
    half2 w0, w1, w2, w3;

    const uint4 a0_01 = ok0 ? __ldg(reinterpret_cast<const uint4*>(ap0))
                            : make_uint4(0u, 0u, 0u, 0u);
    uint4 a1_01 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (RowTiles == 2) {
      if (ok1) a1_01 = __ldg(reinterpret_cast<const uint4*>(ap1));
    }
    fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), w0, w1, w2, w3);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w0);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w1);
    const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w2);
    const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w3);
    total0.mma(a0_01.x, a0_01.y, b0, b1);
    total0.mma(a0_01.z, a0_01.w, b2, b3);
    if constexpr (RowTiles == 2) {
      total1.mma(a1_01.x, a1_01.y, b0, b1);
      total1.mma(a1_01.z, a1_01.w, b2, b3);
    }

    const uint4 a0_23 = ok0 ? __ldg(reinterpret_cast<const uint4*>(ap0 + 8))
                            : make_uint4(0u, 0u, 0u, 0u);
    uint4 a1_23 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (RowTiles == 2) {
      if (ok1) a1_23 = __ldg(reinterpret_cast<const uint4*>(ap1 + 8));
    }
    fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), w0, w1, w2, w3);
    const uint32_t b4 = *reinterpret_cast<const uint32_t*>(&w0);
    const uint32_t b5 = *reinterpret_cast<const uint32_t*>(&w1);
    const uint32_t b6 = *reinterpret_cast<const uint32_t*>(&w2);
    const uint32_t b7 = *reinterpret_cast<const uint32_t*>(&w3);
    total0.mma(a0_23.x, a0_23.y, b4, b5);
    total0.mma(a0_23.z, a0_23.w, b6, b7);
    if constexpr (RowTiles == 2) {
      total1.mma(a1_23.x, a1_23.y, b4, b5);
      total1.mma(a1_23.z, a1_23.w, b6, b7);
    }
  };

  if constexpr (FixedK > 0 && ((FixedK >> 4) % SplitK == 0)) {
    constexpr int kIters = (FixedK >> 4) / SplitK;
    if constexpr (UnrollN == 2) {
#pragma unroll 2
      for (int it = 0; it < kIters; ++it) {
        step_body(w_ptr + it * kWStep, a_ptr0 + it * kAStep,
                  a_ptr1 + it * kAStep);
      }
    } else {
      for (int it = 0; it < kIters; ++it) {
        step_body(w_ptr + it * kWStep, a_ptr0 + it * kAStep,
                  a_ptr1 + it * kAStep);
      }
    }
  } else if constexpr (UnrollN == 2) {
    int g = k_slice;
    for (; g + SplitK < groups_k16; g += SplitK * 2) {
      step_body(w_ptr, a_ptr0, a_ptr1);
      step_body(w_ptr + kWStep, a_ptr0 + kAStep, a_ptr1 + kAStep);
      w_ptr += 2 * kWStep;
      a_ptr0 += 2 * kAStep;
      a_ptr1 += 2 * kAStep;
    }
    if (g < groups_k16) {
      step_body(w_ptr, a_ptr0, a_ptr1);
    }
  } else {
    for (int g = k_slice; g < groups_k16; g += SplitK) {
      step_body(w_ptr, a_ptr0, a_ptr1);
      w_ptr += kWStep;
      a_ptr0 += kAStep;
      a_ptr1 += kAStep;
    }
  }

  auto shfl_red = [](MmaAcc8& a, int mask) {
    a.v0 += __shfl_xor_sync(0xffffffffu, a.v0, mask);
    a.v1 += __shfl_xor_sync(0xffffffffu, a.v1, mask);
    a.v2 += __shfl_xor_sync(0xffffffffu, a.v2, mask);
    a.v3 += __shfl_xor_sync(0xffffffffu, a.v3, mask);
    a.v4 += __shfl_xor_sync(0xffffffffu, a.v4, mask);
    a.v5 += __shfl_xor_sync(0xffffffffu, a.v5, mask);
    a.v6 += __shfl_xor_sync(0xffffffffu, a.v6, mask);
    a.v7 += __shfl_xor_sync(0xffffffffu, a.v7, mask);
  };
  shfl_red(total0, 8);
  if constexpr (RowTiles == 2) shfl_red(total1, 8);
  if constexpr (TileCols == 8) {
    shfl_red(total0, 4);
    if constexpr (RowTiles == 2) shfl_red(total1, 4);
  }

  if (slice_in_warp == 0) {
    auto store_tile = [&](const MmaAcc8& a, int row_off) {
      const int qp_col =
          (TileCols == 8) ? 0 : (((lane >> 2) & (kQuadsPerTile - 1)) * 8);
      const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c_base = qp_col + (((lane >> 1) & 1) << 1);
      float* dst = partials[warp_id];
      dst[(r_base + 0) * TileCols + c_base + 0] = a.v0;
      dst[(r_base + 0) * TileCols + c_base + 1] = a.v1;
      dst[(r_base + 2) * TileCols + c_base + 0] = a.v2;
      dst[(r_base + 2) * TileCols + c_base + 1] = a.v3;
      dst[(r_base + 0) * TileCols + c_base + 4] = a.v4;
      dst[(r_base + 0) * TileCols + c_base + 5] = a.v5;
      dst[(r_base + 2) * TileCols + c_base + 4] = a.v6;
      dst[(r_base + 2) * TileCols + c_base + 5] = a.v7;
    };
    store_tile(total0, 0);
    if constexpr (RowTiles == 2) store_tile(total1, 8);
  }
  __syncthreads();

  const bool out_vec8 =
      ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u) && ((n & 7) == 0);
  if (out_vec8) {
    constexpr int kPacks = kRowCols >> 3;
    for (int p = tid; p < kPacks; p += kThreads) {
      const int e0 = p << 3;
      const int r = row_base + ((TileCols == 16) ? (e0 >> 4) : (e0 >> 3));
      const int lc = e0 & (TileCols - 1);
      if (r < m) {
        uint16_t bits[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float sum = partials[0][e0 + i];
#pragma unroll
          for (int w = 1; w < kWarps; ++w) sum += partials[w][e0 + i];
          const int col = global_col0 + lc + i;
          sum *= __ldg(w_scales + col) * 256.0f;
          if constexpr (HasBias) {
            sum += __half2float(__ldg(bias + col));
          }
          bits[i] = __half_as_ushort(__float2half_rn(sum));
        }
        const uint4 pv = make_uint4(
            static_cast<uint32_t>(bits[0]) |
                (static_cast<uint32_t>(bits[1]) << 16),
            static_cast<uint32_t>(bits[2]) |
                (static_cast<uint32_t>(bits[3]) << 16),
            static_cast<uint32_t>(bits[4]) |
                (static_cast<uint32_t>(bits[5]) << 16),
            static_cast<uint32_t>(bits[6]) |
                (static_cast<uint32_t>(bits[7]) << 16));
        *reinterpret_cast<uint4*>(output + static_cast<size_t>(r) * n +
                                  global_col0 + lc) = pv;
      }
    }
  } else {
    for (int e = tid; e < kRowCols; e += kThreads) {
      const int r = row_base + ((TileCols == 16) ? (e >> 4) : (e >> 3));
      const int lc = e & (TileCols - 1);
      if (r < m) {
        float sum = partials[0][e];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) sum += partials[w][e];
        const int col = global_col0 + lc;
        sum *= __ldg(w_scales + col) * 256.0f;
        if constexpr (HasBias) {
          sum += __half2float(__ldg(bias + col));
        }
        output[static_cast<size_t>(r) * n + col] = __float2half_rn(sum);
      }
    }
  }
}

// Row-major blockwise FP8 GEMV for scales of type `ScaleT` (float: block-32/128
// checkpoints, uint8_t: MX32 E8M0 bytes).
template <typename ScaleT>
OnecatStatus launch_blockwise_gemv(const OnecatGemmFp8Desc* desc, int block_n,
                                   int block_k, int num_kb,
                                   cudaStream_t stream) {
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const auto* input = static_cast<const half*>(desc->input);
  const auto* codes = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* scales = static_cast<const ScaleT*>(desc->weight_scales);
  const auto* bias = static_cast<const half*>(desc->bias);
  auto* output = static_cast<half*>(desc->output);

  // Blockwise row-major FP8 E4M3 (supports arbitrary 32x32, 128x128, etc.).
  const bool can_vec8 = ((k & 7) == 0) && ((block_k & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(codes) & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);
  const int threads = (n < 256) ? 32 : 128;
  const int warps = threads >> 5;
  if (can_vec8) {
    if (m == 1) {
      const dim3 grid(ceil_div(n, warps), 1);
      fp8_block_gemv_vec8_sm70_kernel<1, ScaleT>
          <<<grid, threads, 0, stream>>>(input, codes, scales, bias, output, m,
                                         n, k, block_n, block_k, num_kb);
    } else if (m <= 4) {
      const dim3 grid(ceil_div(n, warps), ceil_div(m, 4));
      fp8_block_gemv_vec8_sm70_kernel<4, ScaleT>
          <<<grid, threads, 0, stream>>>(input, codes, scales, bias, output, m,
                                         n, k, block_n, block_k, num_kb);
    } else {
      const int gy = ceil_div(m, 8);
      const dim3 grid(ceil_div(n, warps), gy < 65535 ? gy : 65535);
      fp8_block_gemv_vec8_sm70_kernel<8, ScaleT>
          <<<grid, threads, 0, stream>>>(input, codes, scales, bias, output, m,
                                         n, k, block_n, block_k, num_kb);
    }
    return check_kernel_launch("fp8_block_gemv_vec8_sm70_kernel");
  }

  const dim3 grid(ceil_div(n, warps), m < 65535 ? m : 65535);
  fp8_block_gemv_scalar_sm70_kernel<ScaleT><<<grid, threads, 0, stream>>>(
      input, codes, scales, bias, output, m, n, k, block_n, block_k, num_kb);
  return check_kernel_launch("fp8_block_gemv_scalar_sm70_kernel");
}

}  // namespace

namespace onecat::sm70::fp8_detail {

OnecatStatus launch_fp8_direct_kernel(const OnecatGemmFp8Desc* desc,
                                      int block_n, int block_k, int num_kb,
                                      cudaStream_t stream) {
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const auto* input = static_cast<const half*>(desc->input);
  const auto* codes = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* scales = static_cast<const float*>(desc->weight_scales);
  const auto* bias = static_cast<const half*>(desc->bias);
  auto* output = static_cast<half*>(desc->output);

  if (desc->layout == ONECAT_LAYOUT_FP8_QPN8) {
    const int n_tiles = n >> 5;
    if (block_n == 1 && num_kb == 1) {
      const bool can_tile_opt =
          ((n & 31) == 0) && ((k & 15) == 0) && (k >= 256) &&
          ((reinterpret_cast<uintptr_t>(codes) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);
      auto launch_tile_bias = [&](auto launch_fn) -> OnecatStatus {
        if (bias == nullptr) {
          launch_fn(std::false_type{});
        } else {
          launch_fn(std::true_type{});
        }
        return check_kernel_launch("fp8_qpn8_perch_tile_hmma_sm70_kernel");
      };
      if (can_tile_opt && m <= 8 && n > 2048) {
        if (n == 4096 && k == 2048) {
          const dim3 g8(static_cast<unsigned>(n >> 3), 1u);
          return launch_tile_bias([&](auto hb) {
            fp8_qpn8_perch_tile_hmma_sm70_kernel<8, 8, 1, 2048, 2, 10, hb.value>
                <<<g8, 64, 0, stream>>>(reinterpret_cast<const uint4*>(codes),
                                        scales, input, bias, output, m, n, k);
          });
        }
        const dim3 g16(static_cast<unsigned>(n >> 4), 1u);
        return launch_tile_bias([&](auto hb) {
          fp8_qpn8_perch_tile_hmma_sm70_kernel<16, 8, 1, 0, 1, 8, hb.value>
              <<<g16, 128, 0, stream>>>(reinterpret_cast<const uint4*>(codes),
                                        scales, input, bias, output, m, n, k);
        });
      }
      if (can_tile_opt && m >= 9 && m <= 16 && n > 2048) {
        if (n == 4096 && k == 2048) {
          const dim3 g8(static_cast<unsigned>(n >> 3), 1u);
          return launch_tile_bias([&](auto hb) {
            fp8_qpn8_perch_tile_hmma_sm70_kernel<8, 8, 2, 2048, 2, 8, hb.value>
                <<<g8, 64, 0, stream>>>(reinterpret_cast<const uint4*>(codes),
                                        scales, input, bias, output, m, n, k);
          });
        }
        const dim3 g16(static_cast<unsigned>(n >> 4), 1u);
        return launch_tile_bias([&](auto hb) {
          fp8_qpn8_perch_tile_hmma_sm70_kernel<16, 8, 2, 0, 2, 6, hb.value>
              <<<g16, 128, 0, stream>>>(reinterpret_cast<const uint4*>(codes),
                                        scales, input, bias, output, m, n, k);
        });
      }
      const bool use_rt2 = (m > 8);
      const int row_tile_m = use_rt2 ? 16 : 8;
      const int gy = ceil_div(m, row_tile_m);
      const dim3 grid(n_tiles, gy < 65535 ? gy : 65535);
      const int groups_k16 = k >> 4;
      const bool use_split8 = (groups_k16 >= 8 && n_tiles * gy <= 128);
      if (use_rt2 && use_split8) {
        fp8_qpn8_perch_hmma_sm70_kernel<8, 2><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(codes), scales, input, bias, output,
            m, n, k);
      } else if (use_rt2) {
        fp8_qpn8_perch_hmma_sm70_kernel<4, 2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(codes), scales, input, bias, output,
            m, n, k);
      } else if (use_split8) {
        fp8_qpn8_perch_hmma_sm70_kernel<8, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(codes), scales, input, bias, output,
            m, n, k);
      } else {
        fp8_qpn8_perch_hmma_sm70_kernel<4, 1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(codes), scales, input, bias, output,
            m, n, k);
      }
      return check_kernel_launch("fp8_qpn8_perch_hmma_sm70_kernel");
    }
    const bool use_rt2 = (m > 8);
    const int row_tile_m = use_rt2 ? 16 : 8;
    const int gy = ceil_div(m, row_tile_m);
    const dim3 grid(n_tiles, gy < 65535 ? gy : 65535);
    const bool per_channel = (block_n == 1 && block_k >= k);
    const bool use_split8 =
        (!use_rt2 && (per_channel ? ((k >> 4) >= 32) : (num_kb >= 8)) &&
         n_tiles <= 128);
    const int threads = use_split8 ? 256 : 128;
    if (use_rt2) {
      fp8_qpn8_hmma_sm70_kernel<4, 2><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const uint4*>(codes), scales, input, bias, output, m,
          n, k, block_n, block_k, num_kb);
    } else if (use_split8) {
      fp8_qpn8_hmma_sm70_kernel<8, 1><<<grid, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(codes), scales, input, bias, output, m,
          n, k, block_n, block_k, num_kb);
    } else {
      fp8_qpn8_hmma_sm70_kernel<4, 1><<<grid, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(codes), scales, input, bias, output, m,
          n, k, block_n, block_k, num_kb);
    }
    return check_kernel_launch("fp8_qpn8_hmma_sm70_kernel");
  }

#if !defined(ONECAT_TARGET_SM75)
  // Tensor cores from M = 2, for MX32 from M = 1 (fp8_dense_tc.h): one MMA
  // serves 8 tokens, the CUDA-core GEMV below pays every token on its own.
  // Volta only: the Turing library (ONECAT_TARGET_SM75) keeps the GEMV until it
  // has a kernel of its own.
  if (fp8_tc_decode_served(desc, block_k)) {
    // The CTA shape follows the SMs of the device the call runs on, which the
    // caller made current.
    int device = 0;
    if (const cudaError_t err = cudaGetDevice(&device); err != cudaSuccess) {
      return onecat::detail::check_cuda(err, "fp8 tensor-core decode");
    }
    int32_t sm_count = 0;
    if (const OnecatStatus status =
            onecat::detail::device_sm_count(device, &sm_count);
        status != ONECAT_OK) {
      return status;
    }
    return launch_fp8_tc_decode(desc, block_n, block_k, sm_count, stream);
  }
#endif

  // Blockwise row-major FP8 E4M3 (supports arbitrary 32x32, 128x128, etc.).
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) {
    return launch_blockwise_gemv<uint8_t>(desc, block_n, block_k, num_kb,
                                          stream);
  }
  return launch_blockwise_gemv<float>(desc, block_n, block_k, num_kb, stream);
}

}  // namespace onecat::sm70::fp8_detail

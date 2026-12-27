// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 DFlash2 Fused Conv-Prepare/Gate-Up/TensorCore
// Scaled GEMM (mma.m16n8k8 + ldmatrix), Mistral 5 Wide-Residual /
// Clamped-ReLU^2 / Sigmoid-Bias Top-K & Spec Selector Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::sigmoid_f32;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::silu_f32;
using onecat::sm75::smem_u32_addr;
using onecat::sm75::warp_reduce_max;
using onecat::sm75::warp_reduce_sum;

static __device__ __forceinline__ float dot8_u4_fp16(uint4 xv, uint4 wv) {
  const float2 p0 = __half22float2(__hmul2(
      *reinterpret_cast<const half2*>(&xv.x),
      *reinterpret_cast<const half2*>(&wv.x)));
  const float2 p1 = __half22float2(__hmul2(
      *reinterpret_cast<const half2*>(&xv.y),
      *reinterpret_cast<const half2*>(&wv.y)));
  const float2 p2 = __half22float2(__hmul2(
      *reinterpret_cast<const half2*>(&xv.z),
      *reinterpret_cast<const half2*>(&wv.z)));
  const float2 p3 = __half22float2(__hmul2(
      *reinterpret_cast<const half2*>(&xv.w),
      *reinterpret_cast<const half2*>(&wv.w)));
  return (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
}

// ============================================================================
// 1. DFlash2 Conv-Prepare, Gate-Up-SiLU (Pow2 Dynamic Scale) &
//    Native Turing TensorCore Scaled GEMM (mma.m16n8k8 + ldmatrix_x4)
// ============================================================================

__global__ __launch_bounds__(256, 2) void spec_conv_prepare_sm75_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    const half* __restrict__ base_s0, half* __restrict__ conv_out,
    half* __restrict__ coeff_side1, int32_t m, int32_t h, int32_t num_groups,
    int32_t block_size, float out_scale) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  if (r >= m || g >= num_groups) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[8];
  __shared__ float s_c[4];

  const half* x_row = input + static_cast<size_t>(r) * h;
  const bool vec8 = ((h & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);
  const int32_t hv = h >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_row);

  for (int st = 0; st < 4; ++st) {
    const int32_t raw_row = st * num_groups + g;
    const half* w_row = weight + static_cast<size_t>(raw_row) * h;
    float acc = 0.0f;
    if (vec8) {
      const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
      for (int d = tid; d < hv; d += 256) {
        acc += dot8_u4_fp16(__ldg(x4 + d), ld_global_cs_u4(w4 + d));
      }
    } else {
      for (int d = tid; d < h; d += 256) {
        acc = fmaf(__half2float(__ldg(x_row + d)),
                   __half2float(__ldg(w_row + d)), acc);
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_w[w];
      s_c[st] = __half2float(__float2half_rn(sum));
    }
    __syncthreads();
  }

  if (tid < 16) {
    const int32_t col = g * 16 + tid;
    const int32_t pos_in_blk = r % block_size;
    float acc = (__half2float(__ldg(base_s0 + col)) + s_c[0]) *
                __half2float(__ldg(x_row + col));
    if (pos_in_blk >= 1) {
      const half* x_prev = input + static_cast<size_t>(r - 1) * h;
      acc += (__half2float(__ldg(base_s0 + h + col)) + s_c[1]) *
             __half2float(__ldg(x_prev + col));
    }
    if (out_scale != 0.0f && out_scale != 1.0f) acc *= out_scale;
    conv_out[static_cast<size_t>(r) * h + col] = __float2half_rn(acc);
  }
  if (tid == 0) {
    coeff_side1[static_cast<size_t>(r * 2 + 0) * num_groups + g] =
        __float2half_rn(s_c[2]);
    coeff_side1[static_cast<size_t>(r * 2 + 1) * num_groups + g] =
        __float2half_rn(s_c[3]);
  }
}

__global__ __launch_bounds__(128, 4) void spec_gate_up_silu_gemm_sm75_kernel(
    const half* __restrict__ x, const half* __restrict__ gate_up_w,
    float* __restrict__ unscaled_out, int32_t m, int32_t inter, int32_t k,
    float combined_scale) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (r >= m || col >= inter) return;

  const half* xr = x + static_cast<size_t>(r) * k;
  const half* wg = gate_up_w + static_cast<size_t>(col) * k;
  const half* wu = gate_up_w + static_cast<size_t>(col + inter) * k;
  float g = 0.0f, u = 0.0f;
  if ((k & 7) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wg) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wu) & 15u) == 0u) {
    const int32_t kv = k >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu);
    for (int32_t j = lane; j < kv; j += 32) {
      const uint4 xv = __ldg(x4 + j);
      g += dot8_u4_fp16(xv, ld_global_cs_u4(wg4 + j));
      u += dot8_u4_fp16(xv, ld_global_cs_u4(wu4 + j));
    }
  } else {
    for (int32_t j = lane; j < k; j += 32) {
      const float xv = __half2float(__ldg(xr + j));
      g = fmaf(xv, __half2float(__ldg(wg + j)), g);
      u = fmaf(xv, __half2float(__ldg(wu + j)), u);
    }
  }
  g = warp_reduce_sum(g) * combined_scale;
  u = warp_reduce_sum(u) * combined_scale;
  if (lane == 0) {
    unscaled_out[static_cast<size_t>(r) * inter + col] = silu_f32(g) * u;
  }
}

// Native Turing TensorCore Fused Gate+Up+SiLU (mma.m16n8k8 + ldmatrix_x4).
// Computes 32 Gate + 32 Up cols sharing s_A once (BM=16 -> 12.8 KiB, BM=64 -> 20.5 KiB).
template <int kBM>
__global__ __launch_bounds__(128, 4) void spec_gate_up_silu_tc_sm75_kernel(
    const half* __restrict__ x, const half* __restrict__ gate_up_w,
    float* __restrict__ unscaled_out, int32_t m, int32_t inter, int32_t k,
    float combined_scale) {
  constexpr int kBN = 32;
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;  // 40 halves = 80 B (bank-free ldmatrix_x4)
  constexpr int kMw = (kBM == 64) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kMTiles = (kBM / kMw) / 16;  // 2 for BM=64, 1 for BM=16
  constexpr int kNTiles = (kBN / kNw) / 8;   // 2 for BM=64, 1 for BM=16
  constexpr int kAVecs = kBM * (kBK / 8);    // 256 or 64
  constexpr int kAIters = (kAVecs + 127) / 128;
  constexpr int kBIters = (64 * (kBK / 8)) / 128;  // 2 (32 gate + 32 up rows)

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  if (m_base >= m || n_base >= inter) return;

  __shared__ __align__(16) half s_A[2][kBM * kStride];
  __shared__ __align__(16) half s_B[2][64 * kStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t mw = warp / kNw;
  const int32_t nw = warp % kNw;

  auto prefetch_stage = [&](int32_t k_base, uint4 ra[kAIters],
                            uint4 rb[kBIters]) {
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kAVecs) {
        const int32_t gr = m_base + (v >> 2);
        const int32_t gk = k_base + (v & 3) * 8;
        ra[it] = (gr < m && gk < k)
                     ? __ldg(reinterpret_cast<const uint4*>(
                           x + static_cast<size_t>(gr) * k + gk))
                     : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int32_t v = tid + it * 128;
      const int32_t nr = v >> 2;
      const int32_t gn = n_base + (nr & 31);
      const int32_t w_row = gn + ((nr >= 32) ? inter : 0);
      const int32_t gk = k_base + (v & 3) * 8;
      rb[it] = (gn < inter && gk < k)
                   ? ld_global_cs_u4(gate_up_w +
                                     static_cast<size_t>(w_row) * k + gk)
                   : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_stage = [&](int32_t st, const uint4 ra[kAIters],
                         const uint4 rb[kBIters]) {
    half* da = s_A[st];
    half* db = s_B[st];
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kAVecs) {
        *reinterpret_cast<uint4*>(da + (v >> 2) * kStride + (v & 3) * 8) =
            ra[it];
      }
    }
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int32_t v = tid + it * 128;
      *reinterpret_cast<uint4*>(db + (v >> 2) * kStride + (v & 3) * 8) = rb[it];
    }
  };

  float cg[kMTiles][kNTiles][4], cu[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      cg[mi][ni][0] = 0.f; cg[mi][ni][1] = 0.f;
      cg[mi][ni][2] = 0.f; cg[mi][ni][3] = 0.f;
      cu[mi][ni][0] = 0.f; cu[mi][ni][1] = 0.f;
      cu[mi][ni][2] = 0.f; cu[mi][ni][3] = 0.f;
    }
  }

  const int32_t k_tiles = ceil_div(k, kBK);
  {
    uint4 ra0[kAIters]{}, rb0[kBIters]{};
    prefetch_stage(0, ra0, rb0);
    store_stage(0, ra0, rb0);
  }
  __syncthreads();

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const int32_t st = kt & 1;
    uint4 ra_n[kAIters]{}, rb_n[kBIters]{};
    if (kt + 1 < k_tiles) prefetch_stage((kt + 1) * kBK, ra_n, rb_n);

    const half* sa = s_A[st];
    const half* sb = s_B[st];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint4 af[kMTiles];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        const int32_t r = mw * (kMTiles * 16) + mi * 16 + (lane & 15);
        const int32_t ck = kk * 16 + ((lane >> 4) << 3);
        af[mi] = ldmatrix_x4<false>(smem_u32_addr(sa + r * kStride + ck));
      }
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const int32_t br =
            ((lane >> 4) ? 32 : 0) + nw * (kNTiles * 8) + ni * 8 + (lane & 7);
        const int32_t bk = kk * 16 + (((lane >> 3) & 1) << 3);
        const uint4 bf =
            ldmatrix_x4<false>(smem_u32_addr(sb + br * kStride + bk));
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          mma_m16n8k8_pair_f16_f32(cg[mi][ni][0], cg[mi][ni][1], cg[mi][ni][2],
                                   cg[mi][ni][3], af[mi].x, af[mi].y, af[mi].z,
                                   af[mi].w, bf.x, bf.y);
          mma_m16n8k8_pair_f16_f32(cu[mi][ni][0], cu[mi][ni][1], cu[mi][ni][2],
                                   cu[mi][ni][3], af[mi].x, af[mi].y, af[mi].z,
                                   af[mi].w, bf.z, bf.w);
        }
      }
    }

    if (kt + 1 < k_tiles) {
      store_stage(st ^ 1, ra_n, rb_n);
      __syncthreads();
    }
  }

#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = m_base + mw * (kMTiles * 16) + mi * 16 + g;
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t col = n_base + nw * (kNTiles * 8) + ni * 8 + 2 * t;
      if (col < inter) {
        if (r0 < m) {
          float* dst = unscaled_out + static_cast<size_t>(r0) * inter + col;
          dst[0] = silu_f32(cg[mi][ni][0] * combined_scale) *
                   (cu[mi][ni][0] * combined_scale);
          dst[1] = silu_f32(cg[mi][ni][1] * combined_scale) *
                   (cu[mi][ni][1] * combined_scale);
        }
        if (r1 < m) {
          float* dst = unscaled_out + static_cast<size_t>(r1) * inter + col;
          dst[0] = silu_f32(cg[mi][ni][2] * combined_scale) *
                   (cu[mi][ni][2] * combined_scale);
          dst[1] = silu_f32(cg[mi][ni][3] * combined_scale) *
                   (cu[mi][ni][3] * combined_scale);
        }
      }
    }
  }
}

__global__ __launch_bounds__(256, 2) void spec_row_pow2_scale_sm75_kernel(
    const float* __restrict__ unscaled, half* __restrict__ output,
    float* __restrict__ output_scales, int32_t m, int32_t inter) {
  __shared__ float s_m[8];
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= m) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float* src = unscaled + static_cast<size_t>(r) * inter;
  half* dst = output + static_cast<size_t>(r) * inter;

  float amax = 0.0f;
  for (int c = tid; c < inter; c += 256) amax = fmaxf(amax, fabsf(src[c]));
  amax = warp_reduce_max(amax);
  if (lane == 0) s_m[warp] = amax;
  __syncthreads();
  float gmax = s_m[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_m[w]);

  const float raw_sc = fmaxf(gmax * (1.0f / 32752.0f), 1.0f);
  const uint32_t bits = __float_as_uint(raw_sc);
  float out_sc, inv_sc;
  if (bits < 0x7e800000u) {
    const uint32_t p2 = (bits + 0x007fffffu) & 0xff800000u;
    out_sc = __uint_as_float(p2);
    inv_sc = __uint_as_float(0x7f000000u - p2);
  } else {
    out_sc = exp2f(ceilf(log2f(raw_sc)));
    inv_sc = 1.0f / out_sc;
  }
  if (tid == 0) output_scales[r] = out_sc;
  for (int c = tid; c < inter; c += 256) {
    dst[c] = __float2half_rn(src[c] * inv_sc);
  }
}

// Native Turing TensorCore FP16 Scaled GEMM (mma.m16n8k8 + ldmatrix_x4).
// Double-buffered register-staged SMEM: BM=16 -> 12.8 KiB, BM=64 -> 20.5 KiB.
template <int kBM>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4)
void spec_gemm_fp16_tc_sm75_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    half* __restrict__ output, int32_t m, int32_t n, int32_t k, float scale) {
  constexpr int kBN = 64;
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;  // 40 halves = 80 B (bank-free ldmatrix_x4)
  constexpr int kMw = (kBM == 64) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kMTiles = (kBM / kMw) / 16;  // 2 for BM=64, 1 for BM=16
  constexpr int kNTiles = (kBN / kNw) / 8;   // 4 for BM=64, 2 for BM=16
  constexpr int kAVecs = kBM * (kBK / 8);    // 256 or 64
  constexpr int kAIters = (kAVecs + 127) / 128;  // 2 or 1
  constexpr int kBIters = (kBN * (kBK / 8)) / 128;  // 2

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  if (m_base >= m || n_base >= n) return;

  __shared__ __align__(16) half s_A[2][kBM * kStride];
  __shared__ __align__(16) half s_B[2][kBN * kStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t mw = warp / kNw;
  const int32_t nw = warp % kNw;

  auto prefetch_stage = [&](int32_t k_base, uint4 ra[kAIters],
                            uint4 rb[kBIters]) {
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kAVecs) {
        const int32_t r = v >> 2;
        const int32_t c8 = v & 3;
        const int32_t gr = m_base + r;
        const int32_t gk = k_base + c8 * 8;
        ra[it] = (gr < m && gk < k)
                     ? __ldg(reinterpret_cast<const uint4*>(
                           input + static_cast<size_t>(gr) * k + gk))
                     : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int32_t v = tid + it * 128;
      const int32_t nr = v >> 2;
      const int32_t c8 = v & 3;
      const int32_t gn = n_base + nr;
      const int32_t gk = k_base + c8 * 8;
      rb[it] = (gn < n && gk < k)
                   ? ld_global_cs_u4(weight + static_cast<size_t>(gn) * k + gk)
                   : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto store_stage = [&](int32_t st, const uint4 ra[kAIters],
                         const uint4 rb[kBIters]) {
    half* da = s_A[st];
    half* db = s_B[st];
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kAVecs) {
        const int32_t r = v >> 2;
        const int32_t c8 = v & 3;
        *reinterpret_cast<uint4*>(da + r * kStride + c8 * 8) = ra[it];
      }
    }
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const int32_t v = tid + it * 128;
      const int32_t nr = v >> 2;
      const int32_t c8 = v & 3;
      *reinterpret_cast<uint4*>(db + nr * kStride + c8 * 8) = rb[it];
    }
  };

  float c[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      c[mi][ni][0] = 0.f;
      c[mi][ni][1] = 0.f;
      c[mi][ni][2] = 0.f;
      c[mi][ni][3] = 0.f;
    }
  }

  const int32_t k_tiles = ceil_div(k, kBK);
  {
    uint4 ra0[kAIters]{}, rb0[kBIters]{};
    prefetch_stage(0, ra0, rb0);
    store_stage(0, ra0, rb0);
  }
  __syncthreads();

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const int32_t st = kt & 1;
    uint4 ra_n[kAIters]{}, rb_n[kBIters]{};
    if (kt + 1 < k_tiles) {
      prefetch_stage((kt + 1) * kBK, ra_n, rb_n);
    }

    const half* sa = s_A[st];
    const half* sb = s_B[st];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint4 af[kMTiles];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        const int32_t r = mw * (kMTiles * 16) + mi * 16 + (lane & 15);
        const int32_t ck = kk * 16 + ((lane >> 4) << 3);
        af[mi] = ldmatrix_x4<false>(smem_u32_addr(sa + r * kStride + ck));
      }
#pragma unroll
      for (int ni = 0; ni < kNTiles; ni += 2) {
        const int32_t br =
            nw * (kNTiles * 8) + ni * 8 + ((lane >> 4) * 8) + (lane & 7);
        const int32_t bk = kk * 16 + (((lane >> 3) & 1) << 3);
        const uint4 bf =
            ldmatrix_x4<false>(smem_u32_addr(sb + br * kStride + bk));
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          mma_m16n8k8_pair_f16_f32(c[mi][ni][0], c[mi][ni][1], c[mi][ni][2],
                                   c[mi][ni][3], af[mi].x, af[mi].y, af[mi].z,
                                   af[mi].w, bf.x, bf.y);
          mma_m16n8k8_pair_f16_f32(c[mi][ni + 1][0], c[mi][ni + 1][1],
                                   c[mi][ni + 1][2], c[mi][ni + 1][3], af[mi].x,
                                   af[mi].y, af[mi].z, af[mi].w, bf.z, bf.w);
        }
      }
    }

    if (kt + 1 < k_tiles) {
      store_stage(st ^ 1, ra_n, rb_n);
      __syncthreads();
    }
  }

#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = m_base + mw * (kMTiles * 16) + mi * 16 + g;
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t col = n_base + nw * (kNTiles * 8) + ni * 8 + 2 * t;
      if (col < n) {
        if (r0 < m) {
          *reinterpret_cast<half2*>(output + static_cast<size_t>(r0) * n +
                                    col) =
              __halves2half2(__float2half_rn(c[mi][ni][0] * scale),
                             __float2half_rn(c[mi][ni][1] * scale));
        }
        if (r1 < m) {
          *reinterpret_cast<half2*>(output + static_cast<size_t>(r1) * n +
                                    col) =
              __halves2half2(__float2half_rn(c[mi][ni][2] * scale),
                             __float2half_rn(c[mi][ni][3] * scale));
        }
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void spec_gemm_scaled_vec_sm75_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    half* __restrict__ output, int32_t m, int32_t n, int32_t k, float scale) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (r >= m || col >= n) return;
  const half* xr = input + static_cast<size_t>(r) * k;
  const half* wr = weight + static_cast<size_t>(col) * k;
  float acc = 0.0f;
  if ((k & 7) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
    const int32_t kv = k >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    for (int32_t j = lane; j < kv; j += 32) {
      acc += dot8_u4_fp16(__ldg(x4 + j), ld_global_cs_u4(w4 + j));
    }
  } else {
    for (int32_t j = lane; j < k; j += 32) {
      acc = fmaf(__half2float(__ldg(xr + j)), __half2float(__ldg(wr + j)), acc);
    }
  }
  acc = warp_reduce_sum(acc) * scale;
  if (lane == 0) {
    output[static_cast<size_t>(r) * n + col] = __float2half_rn(acc);
  }
}

#include "kernels/norm_quant/wide_res_router_sm75.cuh"
// ============================================================================
// Public C ABI Exports (13 symbols)
// ============================================================================

extern "C" OnecatStatus onecat_spec_conv_prepare_pack(
    const void* weight, void* dst_packed, int32_t num_groups,
    int32_t hidden_size, int32_t tile, OnecatStream stream) {
  (void)tile;
  if (!weight || !dst_packed || num_groups <= 0 || hidden_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "scpp");
  const size_t bytes =
      static_cast<size_t>(4 * num_groups) * hidden_size * sizeof(half);
  cudaError_t e = cudaMemcpyAsync(dst_packed, weight, bytes,
                                  cudaMemcpyDeviceToDevice,
                                  onecat::detail::unwrap_stream(stream));
  return onecat::detail::check_cuda(e, "spec_conv_prepare_pack");
}

extern "C" OnecatStatus onecat_spec_conv_prepare_fp16(
    const OnecatSpecConvPrepareDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const void* w =
      (desc->weight != nullptr) ? desc->weight : desc->packed_weight;
  if (!desc->input || !w || !desc->base_s0 || !desc->conv_out ||
      !desc->coeff_side1) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "scp");
  const dim3 grid(static_cast<unsigned>(desc->num_groups),
                  static_cast<unsigned>(desc->num_tokens));
  spec_conv_prepare_sm75_kernel<<<grid, 256, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->input), static_cast<const half*>(w),
      static_cast<const half*>(desc->base_s0),
      static_cast<half*>(desc->conv_out), static_cast<half*>(desc->coeff_side1),
      desc->num_tokens, desc->hidden_size, desc->num_groups, desc->block_size,
      desc->output_scale);
  return check_kernel_launch("spec_conv_prepare_sm75");
}

extern "C" OnecatStatus onecat_spec_gate_up_silu_fp16(
    const OnecatSpecGateUpSiluDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const size_t need =
      static_cast<size_t>(desc->num_tokens) * desc->inter_size * sizeof(float);
  if (!desc->x || !desc->gate_up_weight || !desc->output ||
      !desc->output_scales || !desc->workspace || desc->workspace_bytes < need) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "sgus");
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const float comb = desc->inv_input_scale * desc->gate_up_scale;
  const bool tc_aligned =
      (desc->num_tokens >= 4) && ((desc->k & 7) == 0) &&
      ((desc->inter_size & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->gate_up_weight) & 15u) == 0u);
  OnecatStatus st = ONECAT_OK;
  if (tc_aligned) {
    if (desc->num_tokens <= 16) {
      const dim3 grid(static_cast<unsigned>(ceil_div(desc->inter_size, 32)),
                      static_cast<unsigned>(ceil_div(desc->num_tokens, 16)));
      spec_gate_up_silu_tc_sm75_kernel<16><<<grid, 128, 0, cu>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->gate_up_weight),
          static_cast<float*>(desc->workspace), desc->num_tokens,
          desc->inter_size, desc->k, comb);
      st = check_kernel_launch("spec_gate_up_silu_tc16_sm75");
    } else {
      const dim3 grid(static_cast<unsigned>(ceil_div(desc->inter_size, 32)),
                      static_cast<unsigned>(ceil_div(desc->num_tokens, 64)));
      spec_gate_up_silu_tc_sm75_kernel<64><<<grid, 128, 0, cu>>>(
          static_cast<const half*>(desc->x),
          static_cast<const half*>(desc->gate_up_weight),
          static_cast<float*>(desc->workspace), desc->num_tokens,
          desc->inter_size, desc->k, comb);
      st = check_kernel_launch("spec_gate_up_silu_tc64_sm75");
    }
  } else {
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->inter_size, 4)),
                    static_cast<unsigned>(desc->num_tokens));
    spec_gate_up_silu_gemm_sm75_kernel<<<grid, 128, 0, cu>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->gate_up_weight),
        static_cast<float*>(desc->workspace), desc->num_tokens,
        desc->inter_size, desc->k, comb);
    st = check_kernel_launch("spec_gate_up_silu_gemm_sm75");
  }
  if (st != ONECAT_OK) return st;
  spec_row_pow2_scale_sm75_kernel<<<static_cast<unsigned>(desc->num_tokens),
                                    256, 0, cu>>>(
      static_cast<const float*>(desc->workspace),
      static_cast<half*>(desc->output), desc->output_scales, desc->num_tokens,
      desc->inter_size);
  return check_kernel_launch("spec_row_pow2_scale_sm75");
}

extern "C" OnecatStatus onecat_spec_gemm_fp16_wmma_scaled(
    const OnecatSpecGemmWmmaDesc* desc, OnecatStream stream) {
  if (!desc || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (!desc->input || !desc->weight || !desc->output) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "sgw");
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  const bool tc_aligned =
      (desc->m >= 4) && ((desc->k & 7) == 0) && ((desc->n & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->output) & 3u) == 0u);
  if (tc_aligned) {
    if (desc->m <= 16) {
      const dim3 grid(static_cast<unsigned>(ceil_div(desc->n, 64)),
                      static_cast<unsigned>(ceil_div(desc->m, 16)));
      spec_gemm_fp16_tc_sm75_kernel<16><<<grid, 128, 0, cu>>>(
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->weight),
          static_cast<half*>(desc->output), desc->m, desc->n, desc->k,
          desc->inv_input_scale);
      return check_kernel_launch("spec_gemm_fp16_tc16_sm75");
    }
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->n, 64)),
                    static_cast<unsigned>(ceil_div(desc->m, 64)));
    spec_gemm_fp16_tc_sm75_kernel<64><<<grid, 128, 0, cu>>>(
        static_cast<const half*>(desc->input),
        static_cast<const half*>(desc->weight),
        static_cast<half*>(desc->output), desc->m, desc->n, desc->k,
        desc->inv_input_scale);
    return check_kernel_launch("spec_gemm_fp16_tc64_sm75");
  }

  const dim3 grid(static_cast<unsigned>(ceil_div(desc->n, 4)),
                  static_cast<unsigned>(desc->m));
  spec_gemm_scaled_vec_sm75_kernel<<<grid, 128, 0, cu>>>(
      static_cast<const half*>(desc->input),
      static_cast<const half*>(desc->weight), static_cast<half*>(desc->output),
      desc->m, desc->n, desc->k, desc->inv_input_scale);
  return check_kernel_launch("spec_gemm_scaled_vec_sm75");
}

extern "C" OnecatStatus onecat_wide_res_init_fp16(
    const void* hidden_in, void* streams_out, int32_t num_tokens,
    int32_t num_streams, int32_t hidden_size, OnecatStream stream) {
  if (num_tokens <= 0) return ONECAT_OK;
  if (!hidden_in || !streams_out || num_streams <= 0 || hidden_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "wri");
  wide_res_init_sm75_kernel<<<static_cast<unsigned>(num_tokens), 256, 0,
                              onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(hidden_in), static_cast<half*>(streams_out),
      num_tokens, num_streams, hidden_size);
  return check_kernel_launch("wide_res_init_sm75");
}

extern "C" OnecatStatus onecat_wide_res_write_read_rmsnorm_fp16(
    const OnecatWideResDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->streams_in || desc->num_streams <= 0 || desc->num_streams > 8 ||
      desc->hidden_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "wrr");
  wide_res_write_read_rmsnorm_sm75_kernel<<<
      static_cast<unsigned>(desc->num_tokens), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->streams_in),
      static_cast<half*>(desc->streams_out),
      static_cast<const half*>(desc->update),
      static_cast<const half*>(desc->extra_update), desc->write_logit,
      desc->retention_logit, desc->read_logit1,
      static_cast<const half*>(desc->norm_weight1),
      static_cast<half*>(desc->out1), desc->read_logit2,
      static_cast<const half*>(desc->norm_weight2),
      static_cast<half*>(desc->out2), desc->num_tokens, desc->num_streams,
      desc->hidden_size, desc->max_forget, desc->eps1, desc->eps2);
  return check_kernel_launch("wide_res_write_read_rmsnorm_sm75");
}

extern "C" OnecatStatus onecat_clamped_relu2_fp16(const void* input,
                                                  void* output, int64_t numel,
                                                  float clamp_scale,
                                                  OnecatStream stream) {
  if (numel <= 0) return ONECAT_OK;
  if (!input || !output) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "cr2");
  clamped_relu2_fp16_sm75_kernel<<<static_cast<unsigned>((numel + 255) / 256),
                                   256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(input), static_cast<half*>(output), numel,
      clamp_scale);
  return check_kernel_launch("clamped_relu2_fp16_sm75");
}

extern "C" OnecatStatus onecat_moe_sigmoid_bias_topk_fp32(
    const OnecatMoeSigmoidTopkDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->logits_fp32 || !desc->out_topk_ids || !desc->out_topk_weights ||
      desc->num_experts <= 0 || desc->num_experts > 1024 || desc->top_k <= 0 ||
      desc->top_k > 32) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "msbt");
  moe_sigmoid_bias_topk_sm75_kernel<<<static_cast<unsigned>(desc->num_tokens),
                                      128, 0,
                                      onecat::detail::unwrap_stream(stream)>>>(
      desc->logits_fp32, desc->router_biases, desc->out_topk_ids,
      desc->out_topk_weights, desc->num_tokens, desc->num_experts, desc->top_k,
      desc->routed_scale, desc->bias_on_logits);
  return check_kernel_launch("moe_sigmoid_bias_topk_sm75");
}

extern "C" OnecatStatus onecat_moe_gate_sigmoid_bias_topk_fp16(
    const OnecatMoeSigmoidTopkDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->hidden_fp16 || !desc->gate_weight_fp16 || !desc->out_topk_ids ||
      !desc->out_topk_weights || desc->hidden_size <= 0 ||
      desc->num_experts <= 0 || desc->num_experts > 1024 || desc->top_k <= 0 ||
      desc->top_k > 32) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mgsbt");
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  if (desc->logits_scratch != nullptr) {
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->num_experts, 4)),
                    static_cast<unsigned>(desc->num_tokens));
    moe_gate_gemv_f32_sm75_kernel<<<grid, 128, 0, cu>>>(
        static_cast<const half*>(desc->hidden_fp16),
        static_cast<const half*>(desc->gate_weight_fp16), desc->logits_scratch,
        desc->num_tokens, desc->num_experts, desc->hidden_size);
    OnecatStatus st = check_kernel_launch("moe_gate_gemv_f32_sm75");
    if (st != ONECAT_OK) return st;
    OnecatMoeSigmoidTopkDesc sd = *desc;
    sd.logits_fp32 = desc->logits_scratch;
    return onecat_moe_sigmoid_bias_topk_fp32(&sd, stream);
  }

  // Zero-scratch fused path (zero heap allocation!)
  moe_gate_sigmoid_bias_topk_fused_sm75_kernel<<<
      static_cast<unsigned>(desc->num_tokens), 256, 0, cu>>>(
      static_cast<const half*>(desc->hidden_fp16),
      static_cast<const half*>(desc->gate_weight_fp16), desc->router_biases,
      desc->out_topk_ids, desc->out_topk_weights, desc->num_tokens,
      desc->hidden_size, desc->num_experts, desc->top_k, desc->routed_scale,
      desc->bias_on_logits);
  return check_kernel_launch("moe_gate_sigmoid_bias_topk_fused_sm75");
}

extern "C" OnecatStatus onecat_spec_topk_pack_pairs_u64(
    const float* vals, const int32_t* ids, uint64_t* out_packed, int32_t count,
    OnecatStream stream) {
  if (count <= 0) return ONECAT_OK;
  if (!vals || !ids || !out_packed) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "stpp");
  spec_topk_pack_pairs_u64_sm75_kernel<<<
      static_cast<unsigned>(ceil_div(count, 256)), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(vals, ids, out_packed, count);
  return check_kernel_launch("spec_topk_pack_pairs_u64_sm75");
}

extern "C" OnecatStatus onecat_spec_topk_merge_packed_u64(
    const uint64_t* gathered_packed, float* out_vals, int32_t* out_ids,
    int32_t tp_size, int32_t num_rows, int32_t top_k, OnecatStream stream) {
  if (num_rows <= 0) return ONECAT_OK;
  if (!gathered_packed || !out_vals || !out_ids || tp_size < 1 || top_k < 1 ||
      top_k > 32) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "stmp");
  spec_topk_merge_packed_u64_sm75_kernel<<<
      static_cast<unsigned>(num_rows), 32, 0,
      onecat::detail::unwrap_stream(stream)>>>(gathered_packed, out_vals,
                                               out_ids, tp_size, num_rows,
                                               top_k);
  return check_kernel_launch("spec_topk_merge_packed_u64_sm75");
}

extern "C" OnecatStatus onecat_spec_selector_lookup_sharded(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream) {
  if (!desc || desc->batch_size <= 0 || desc->steps <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "ssls");
  const int32_t rows_per_b =
      desc->steps * desc->top_k + 1 + (desc->steps - 1) * desc->top_k;
  spec_selector_lookup_sharded_sm75_kernel<<<
      static_cast<unsigned>(desc->batch_size * rows_per_b), 128, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->pred_table),
      static_cast<const half*>(desc->succ_table), desc->candidate_ids,
      desc->anchor_ids, static_cast<half*>(desc->out_lookup), desc->batch_size,
      desc->steps, desc->top_k, desc->rank_dim, desc->vocab_start,
      desc->rows_per_rank, desc->anchor_stride);
  return check_kernel_launch("spec_selector_lookup_sharded_sm75");
}

extern "C" OnecatStatus onecat_spec_selector_score_and_walk_greedy(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream) {
  if (!desc || desc->batch_size <= 0 || desc->steps <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "sssw");
  spec_selector_score_walk_sm75_kernel<<<
      static_cast<unsigned>(desc->batch_size), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->hidden_proj), desc->unary_logits,
      static_cast<const half*>(desc->lookup_reduced),
      static_cast<const half*>(desc->pred_table),
      static_cast<const half*>(desc->succ_table), desc->candidate_ids,
      desc->anchor_ids, desc->out_scores, desc->out_draft_ids, desc->batch_size,
      desc->steps, desc->top_k, desc->rank_dim, desc->vocab_size,
      desc->anchor_stride);
  return check_kernel_launch("spec_selector_score_walk_sm75");
}

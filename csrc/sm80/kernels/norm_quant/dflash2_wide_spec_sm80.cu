// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 DFlash2 Fused Conv-Prepare/Gate-Up/WMMA,
// Mistral 5 Wide-Residual / Clamped-ReLU^2 / Sigmoid-Bias Top-K & Spec Selector.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

// ============================================================================
// 1. DFlash2 Conv-Prepare, Gate-Up-SiLU (Pow2 Dynamic Scale) & Scaled GEMM
// ============================================================================

__global__ __launch_bounds__(256, 4) void spec_conv_prepare_sm80_kernel(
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
  __shared__ float s_c[4];  // [side*2 + tap]

  const half* x_row = input + static_cast<size_t>(r) * h;
  for (int st = 0; st < 4; ++st) {
    const int32_t raw_row = st * num_groups + g;
    const half* w_row = weight + static_cast<size_t>(raw_row) * h;
    float acc = 0.0f;
    for (int d = tid; d < h; d += 256) {
      acc = fmaf(__half2float(__ldg(x_row + d)), __half2float(__ldg(w_row + d)),
                 acc);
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

// Ampere m16n8k16 TensorCore Gate+Up+SiLU GEMM -> FP32 unscaled_out
// Tile: BM=16, BN=32 (4 warps x 8 cols), BK=64, double-buffered cp.async SMEM.
__global__ __launch_bounds__(128, 4) void spec_gate_up_silu_tc_sm80_kernel(
    const half* __restrict__ x, const half* __restrict__ gate_up_w,
    float* __restrict__ unscaled_out, int32_t m, int32_t inter, int32_t k,
    float combined_scale) {
  constexpr int kBk = 64;
  constexpr int kStride = kBk + 8;
  __shared__ __align__(16) half s_a[2][16 * kStride];
  __shared__ __align__(16) half s_bg[2][32 * kStride];
  __shared__ __align__(16) half s_bu[2][32 * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int cta_n = static_cast<int>(blockIdx.x) * 32;
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  const int n_base = cta_n + warp * 8;
  if (cta_n >= inter || m0 >= m) return;

  float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
  float du0 = 0.f, du1 = 0.f, du2 = 0.f, du3 = 0.f;
  const int num_k_tiles = k / kBk;
  const int a_row = tid >> 3;
  const int a_col8 = (tid & 7) << 3;
  const int b_row0 = tid >> 3;
  const int b_row1 = b_row0 + 16;
  const int b_col8 = (tid & 7) << 3;

  auto prefetch = [&](int buf, int kt) {
    const int k_off = kt * kBk;
    onecat::sm80::cp_async16_cg_zfill(
        &s_a[buf][a_row * kStride + a_col8],
        x + static_cast<size_t>(m0 + a_row) * k + k_off + a_col8,
        (m0 + a_row) < m);
    const bool ok0 = (cta_n + b_row0) < inter;
    const bool ok1 = (cta_n + b_row1) < inter;
    onecat::sm80::cp_async16_cg_zfill(
        &s_bg[buf][b_row0 * kStride + b_col8],
        gate_up_w + static_cast<size_t>(cta_n + b_row0) * k + k_off + b_col8, ok0);
    onecat::sm80::cp_async16_cg_zfill(
        &s_bg[buf][b_row1 * kStride + b_col8],
        gate_up_w + static_cast<size_t>(cta_n + b_row1) * k + k_off + b_col8, ok1);
    onecat::sm80::cp_async16_cg_zfill(
        &s_bu[buf][b_row0 * kStride + b_col8],
        gate_up_w + static_cast<size_t>(inter + cta_n + b_row0) * k + k_off + b_col8, ok0);
    onecat::sm80::cp_async16_cg_zfill(
        &s_bu[buf][b_row1 * kStride + b_col8],
        gate_up_w + static_cast<size_t>(inter + cta_n + b_row1) * k + k_off + b_col8, ok1);
    onecat::sm80::cp_async_commit();
  };

  prefetch(0, 0);
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < num_k_tiles) {
      prefetch(cur ^ 1, kt + 1);
      onecat::sm80::cp_async_wait<1>();
    } else {
      onecat::sm80::cp_async_wait<0>();
    }
    __syncthreads();
    const int sb_row = warp * 8 + g;
#pragma unroll
    for (int ks = 0; ks < kBk; ks += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][g * kStride + ks + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][(g + 8) * kStride + ks + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][g * kStride + ks + t * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][(g + 8) * kStride + ks + t * 2 + 8]);
      const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&s_bg[cur][sb_row * kStride + ks + t * 2]);
      const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&s_bg[cur][sb_row * kStride + ks + t * 2 + 8]);
      const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&s_bu[cur][sb_row * kStride + ks + t * 2]);
      const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&s_bu[cur][sb_row * kStride + ks + t * 2 + 8]);
      onecat::sm80::mma_m16n8k16_f16(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0, bg1);
      onecat::sm80::mma_m16n8k16_f16(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1);
    }
    __syncthreads();
  }

  const int c0 = n_base + 2 * t;
  const int c1 = c0 + 1;
  const int r0 = m0 + g;
  const int r1 = r0 + 8;
  if (r0 < m) {
    if (c0 < inter) {
      unscaled_out[static_cast<size_t>(r0) * inter + c0] =
          silu_f32(dg0 * combined_scale) * (du0 * combined_scale);
    }
    if (c1 < inter) {
      unscaled_out[static_cast<size_t>(r0) * inter + c1] =
          silu_f32(dg1 * combined_scale) * (du1 * combined_scale);
    }
  }
  if (r1 < m) {
    if (c0 < inter) {
      unscaled_out[static_cast<size_t>(r1) * inter + c0] =
          silu_f32(dg2 * combined_scale) * (du2 * combined_scale);
    }
    if (c1 < inter) {
      unscaled_out[static_cast<size_t>(r1) * inter + c1] =
          silu_f32(dg3 * combined_scale) * (du3 * combined_scale);
    }
  }
}

// Ampere m16n8k16 TensorCore Scaled FP16 GEMM (BM=16, BN=32, BK=64)
__global__ __launch_bounds__(128, 4) void spec_gemm_scaled_tc_sm80_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    half* __restrict__ output, int32_t m, int32_t n, int32_t k, float scale) {
  constexpr int kBk = 64;
  constexpr int kStride = kBk + 8;
  __shared__ __align__(16) half s_a[2][16 * kStride];
  __shared__ __align__(16) half s_b[2][32 * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int cta_n = static_cast<int>(blockIdx.x) * 32;
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  const int n_base = cta_n + warp * 8;
  if (cta_n >= n || m0 >= m) return;

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  const int num_k_tiles = k / kBk;
  const int a_row = tid >> 3;
  const int a_col8 = (tid & 7) << 3;
  const int b_row0 = tid >> 3;
  const int b_row1 = b_row0 + 16;
  const int b_col8 = (tid & 7) << 3;

  auto prefetch = [&](int buf, int kt) {
    const int k_off = kt * kBk;
    onecat::sm80::cp_async16_cg_zfill(
        &s_a[buf][a_row * kStride + a_col8],
        input + static_cast<size_t>(m0 + a_row) * k + k_off + a_col8,
        (m0 + a_row) < m);
    onecat::sm80::cp_async16_cg_zfill(
        &s_b[buf][b_row0 * kStride + b_col8],
        weight + static_cast<size_t>(cta_n + b_row0) * k + k_off + b_col8,
        (cta_n + b_row0) < n);
    onecat::sm80::cp_async16_cg_zfill(
        &s_b[buf][b_row1 * kStride + b_col8],
        weight + static_cast<size_t>(cta_n + b_row1) * k + k_off + b_col8,
        (cta_n + b_row1) < n);
    onecat::sm80::cp_async_commit();
  };

  prefetch(0, 0);
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < num_k_tiles) {
      prefetch(cur ^ 1, kt + 1);
      onecat::sm80::cp_async_wait<1>();
    } else {
      onecat::sm80::cp_async_wait<0>();
    }
    __syncthreads();
    const int sb_row = warp * 8 + g;
#pragma unroll
    for (int ks = 0; ks < kBk; ks += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][g * kStride + ks + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][(g + 8) * kStride + ks + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][g * kStride + ks + t * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][(g + 8) * kStride + ks + t * 2 + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[cur][sb_row * kStride + ks + t * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[cur][sb_row * kStride + ks + t * 2 + 8]);
      onecat::sm80::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }

  const int c0 = n_base + 2 * t;
  const int c1 = c0 + 1;
  const int r0 = m0 + g;
  const int r1 = r0 + 8;
  if (r0 < m) {
    if (c0 < n) output[static_cast<size_t>(r0) * n + c0] = __float2half_rn(d0 * scale);
    if (c1 < n) output[static_cast<size_t>(r0) * n + c1] = __float2half_rn(d1 * scale);
  }
  if (r1 < m) {
    if (c0 < n) output[static_cast<size_t>(r1) * n + c0] = __float2half_rn(d2 * scale);
    if (c1 < n) output[static_cast<size_t>(r1) * n + c1] = __float2half_rn(d3 * scale);
  }
}

__global__ __launch_bounds__(128, 4) void spec_gate_up_silu_gemm_sm80_kernel(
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
  for (int j = lane; j < k; j += 32) {
    const float xv = __half2float(__ldg(xr + j));
    g = fmaf(xv, __half2float(__ldg(wg + j)), g);
    u = fmaf(xv, __half2float(__ldg(wu + j)), u);
  }
  g = warp_reduce_sum(g) * combined_scale;
  u = warp_reduce_sum(u) * combined_scale;
  if (lane == 0) {
    unscaled_out[static_cast<size_t>(r) * inter + col] = silu_f32(g) * u;
  }
}

__global__ __launch_bounds__(256, 4) void spec_row_pow2_scale_sm80_kernel(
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

__global__ __launch_bounds__(128, 4) void spec_gemm_scaled_sm80_kernel(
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
  for (int j = lane; j < k; j += 32) {
    acc = fmaf(__half2float(__ldg(xr + j)), __half2float(__ldg(wr + j)), acc);
  }
  acc = warp_reduce_sum(acc) * scale;
  if (lane == 0) output[static_cast<size_t>(r) * n + col] = __float2half_rn(acc);
}

// ============================================================================
// 2. Mistral 5 Wide-Residual, Clamped-ReLU^2 & Sigmoid-Bias Top-K
// ============================================================================

__global__ __launch_bounds__(256, 4) void wide_res_init_sm80_kernel(
    const half* __restrict__ hidden_in, half* __restrict__ streams_out,
    int32_t num_tokens, int32_t num_streams, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const half* src = hidden_in + static_cast<size_t>(tok) * hidden_size;
  half* dst_base =
      streams_out + static_cast<size_t>(tok) * num_streams * hidden_size;
  for (int d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += 256) {
    const half v = __ldg(src + d);
    for (int s = 0; s < num_streams; ++s) {
      dst_base[static_cast<size_t>(s) * hidden_size + d] = v;
    }
  }
}

__global__ __launch_bounds__(256, 4) void wide_res_write_read_rmsnorm_sm80_kernel(
    const half* __restrict__ streams_in, half* __restrict__ streams_out,
    const half* __restrict__ update, const half* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit1, const half* __restrict__ norm_w1,
    half* __restrict__ out1, const float* __restrict__ read_logit2,
    const half* __restrict__ norm_w2, half* __restrict__ out2,
    int32_t num_tokens, int32_t num_streams, int32_t hidden_size,
    float max_forget, float eps1, float eps2) {
  __shared__ float s_w[8], s_r[8], s_f1[8], s_f2[8];
  __shared__ float s_red1[8], s_red2[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const bool has_w = (update != nullptr && streams_out != nullptr &&
                      write_logit != nullptr && retention_logit != nullptr);
  const bool has_r1 = (read_logit1 != nullptr && norm_w1 != nullptr &&
                       out1 != nullptr);
  const bool has_r2 = (read_logit2 != nullptr && norm_w2 != nullptr &&
                       out2 != nullptr);

  if (tid < num_streams) {
    if (has_w) {
      s_w[tid] = 2.0f * sigmoid_f32(__ldg(write_logit + tid));
      const float neg_ret = 1.0f / (1.0f + __expf(__ldg(retention_logit + tid)));
      s_r[tid] = fmaf(neg_ret, -max_forget, 1.0f);
    }
    if (has_r1) {
      s_f1[tid] = __half2float(__float2half_rn(sigmoid_f32(__ldg(read_logit1 + tid))));
    }
    if (has_r2) {
      s_f2[tid] = __half2float(__float2half_rn(sigmoid_f32(__ldg(read_logit2 + tid))));
    }
  }
  __syncthreads();

  const size_t st_stride = static_cast<size_t>(num_streams) * hidden_size;
  const half* sin_row = streams_in + static_cast<size_t>(tok) * st_stride;
  half* sout_row =
      has_w ? (streams_out + static_cast<size_t>(tok) * st_stride) : nullptr;
  const half* up_row =
      has_w ? (update + static_cast<size_t>(tok) * hidden_size) : nullptr;
  const half* ex_row = (has_w && extra_update != nullptr)
                           ? (extra_update + static_cast<size_t>(tok) * hidden_size)
                           : nullptr;

  float sq1 = 0.0f, sq2 = 0.0f;
  for (int d = tid; d < hidden_size; d += 256) {
    float u = 0.0f;
    if (has_w) {
      u = __half2float(__ldg(up_row + d));
      if (ex_row != nullptr) u += __half2float(__ldg(ex_row + d));
    }
    float m1 = 0.0f, m2 = 0.0f;
    for (int s = 0; s < num_streams; ++s) {
      const size_t off = static_cast<size_t>(s) * hidden_size + d;
      float xv = __half2float(__ldg(sin_row + off));
      if (has_w) {
        const half nh = __float2half_rn(fmaf(u, s_w[s], xv * s_r[s]));
        sout_row[off] = nh;
        xv = __half2float(nh);
      }
      if (has_r1) m1 = fmaf(s_f1[s], xv, m1);
      if (has_r2) m2 = fmaf(s_f2[s], xv, m2);
    }
    if (has_r1) {
      out1[static_cast<size_t>(tok) * hidden_size + d] = __float2half_rn(m1);
      sq1 = fmaf(m1, m1, sq1);
    }
    if (has_r2) {
      out2[static_cast<size_t>(tok) * hidden_size + d] = __float2half_rn(m2);
      sq2 = fmaf(m2, m2, sq2);
    }
  }

  if (has_r1 || has_r2) {
    sq1 = warp_reduce_sum(sq1);
    sq2 = warp_reduce_sum(sq2);
    if (lane == 0) {
      s_red1[warp] = sq1;
      s_red2[warp] = sq2;
    }
    __syncthreads();
    float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot1 += s_red1[w];
      tot2 += s_red2[w];
    }
    const float rstd1 = rsqrtf(tot1 / static_cast<float>(hidden_size) + eps1);
    const float rstd2 = rsqrtf(tot2 / static_cast<float>(hidden_size) + eps2);
    for (int d = tid; d < hidden_size; d += 256) {
      const size_t idx = static_cast<size_t>(tok) * hidden_size + d;
      if (has_r1) {
        out1[idx] = __float2half_rn(__half2float(out1[idx]) * rstd1 *
                                    __half2float(__ldg(norm_w1 + d)));
      }
      if (has_r2) {
        out2[idx] = __float2half_rn(__half2float(out2[idx]) * rstd2 *
                                    __half2float(__ldg(norm_w2 + d)));
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void clamped_relu2_fp16_sm80_kernel(
    const half* __restrict__ input, half* __restrict__ output, int64_t numel,
    float clamp_scale) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  const float x = __half2float(__ldg(input + i));
  if (isnan(x)) {
    output[i] = input[i];
    return;
  }
  const float c =
      (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x / clamp_scale)) : x;
  const float ch = __half2float(__float2half_rn(c));
  const float r = fmaxf(ch, 0.0f);
  output[i] = __float2half_rn(r * r);
}

__global__ __launch_bounds__(128, 4) void moe_gate_gemv_f32_sm80_kernel(
    const half* __restrict__ hidden, const half* __restrict__ weight,
    float* __restrict__ out_logits, int32_t m, int32_t num_experts,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t e = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= m || e >= num_experts) return;
  const half* xr = hidden + static_cast<size_t>(tok) * hidden_size;
  const half* wr = weight + static_cast<size_t>(e) * hidden_size;
  float acc = 0.0f;
  for (int j = lane; j < hidden_size; j += 32) {
    acc = fmaf(__half2float(__ldg(xr + j)), __half2float(__ldg(wr + j)), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) out_logits[static_cast<size_t>(tok) * num_experts + e] = acc;
}

__global__ __launch_bounds__(128, 4) void moe_sigmoid_bias_topk_sm80_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, float routed_scale,
    bool bias_on_logits) {
  __shared__ float s_scores[1024];
  __shared__ float s_choice[1024];
  __shared__ float s_topk_w[32];
  __shared__ float s_bv[4];
  __shared__ int32_t s_bi[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float* lrow = logits + static_cast<size_t>(tok) * num_experts;

  for (int e = tid; e < num_experts; e += 128) {
    const float x = __ldg(lrow + e);
    const float b = (biases != nullptr) ? __ldg(biases + e) : 0.0f;
    const float sc = sigmoid_f32(x);
    s_scores[e] = sc;
    s_choice[e] = bias_on_logits ? (x + b) : (sc + b);
  }
  __syncthreads();

  int32_t* ido = out_ids + static_cast<size_t>(tok) * top_k;
  float* wto = out_weights + static_cast<size_t>(tok) * top_k;

  for (int k = 0; k < top_k; ++k) {
    float bv = -1e30f;
    int32_t bi = num_experts;
    for (int e = tid; e < num_experts; e += 128) {
      const float c = s_choice[e];
      if (c > bv || (c == bv && e < bi)) {
        bv = c;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_bv[warp] = bv;
      s_bi[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fbv = s_bv[0];
      int32_t fbi = s_bi[0];
      for (int w = 1; w < 4; ++w) {
        if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) {
          fbv = s_bv[w];
          fbi = s_bi[w];
        }
      }
      if (fbi >= num_experts) fbi = 0;
      ido[k] = fbi;
      s_topk_w[k] = s_scores[fbi];
      s_choice[fbi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += s_topk_w[k];
    wto[tid] = (s_topk_w[tid] / fmaxf(sum, 1e-20f)) * routed_scale;
  }
}

// ============================================================================
// 3. Speculative Candidate Selector Helpers
// ============================================================================

static __device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static __device__ __forceinline__ float ordered_u32_to_f32(uint32_t o) {
  const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  return __uint_as_float(u);
}

__global__ void spec_topk_pack_pairs_u64_sm80_kernel(
    const float* __restrict__ vals, const int32_t* __restrict__ ids,
    uint64_t* __restrict__ out_packed, int32_t count) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint64_t hi = static_cast<uint64_t>(f32_to_ordered_u32(vals[i])) << 32;
  const uint64_t lo = static_cast<uint64_t>(~static_cast<uint32_t>(ids[i]));
  out_packed[i] = hi | lo;
}

__global__ void spec_topk_merge_packed_u64_sm80_kernel(
    const uint64_t* __restrict__ gathered, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int32_t tp_size, int32_t num_rows,
    int32_t top_k) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows || threadIdx.x != 0) return;
  const int32_t n_cand = tp_size * top_k;
  __shared__ uint64_t best[32];
  for (int k = 0; k < top_k; ++k) best[k] = 0ull;
  for (int r = 0; r < tp_size; ++r) {
    const uint64_t* src =
        gathered + (static_cast<size_t>(r) * num_rows + row) * top_k;
    for (int j = 0; j < top_k; ++j) {
      const uint64_t p = src[j];
      if (p > best[top_k - 1]) {
        int pos = top_k - 1;
        while (pos > 0 && p > best[pos - 1]) {
          best[pos] = best[pos - 1];
          --pos;
        }
        best[pos] = p;
      }
    }
  }
  (void)n_cand;
  for (int k = 0; k < top_k; ++k) {
    out_vals[static_cast<size_t>(row) * top_k + k] =
        ordered_u32_to_f32(static_cast<uint32_t>(best[k] >> 32));
    out_ids[static_cast<size_t>(row) * top_k + k] =
        static_cast<int32_t>(~static_cast<uint32_t>(best[k] & 0xFFFFFFFFull));
  }
}

__global__ void spec_selector_lookup_sharded_sm80_kernel(
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ anchor_ids,
    half* __restrict__ out_lookup, int32_t batch_size, int32_t steps,
    int32_t top_k, int32_t rank_dim, int32_t vocab_start, int32_t rows_per_rank,
    int32_t anchor_stride) {
  const int32_t rows_succ = steps * top_k;
  const int32_t rows_per_b = rows_succ + 1 + (steps - 1) * top_k;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x);
  if (g_row >= batch_size * rows_per_b) return;
  const int32_t b = g_row / rows_per_b;
  const int32_t r = g_row % rows_per_b;

  int32_t tok_id = 0;
  const half* table = nullptr;
  if (r < rows_succ) {
    const int32_t l = r / top_k;
    const int32_t c = r % top_k;
    tok_id = cand_ids[static_cast<size_t>(b * steps + l) * top_k + c];
    table = succ_table;
  } else if (r == rows_succ) {
    tok_id = anchor_ids[static_cast<size_t>(b) * anchor_stride];
    table = pred_table;
  } else {
    const int32_t off = r - rows_succ - 1;
    const int32_t l = off / top_k;
    const int32_t p = off % top_k;
    tok_id = cand_ids[static_cast<size_t>(b * steps + l) * top_k + p];
    table = pred_table;
  }

  const int32_t local_id = tok_id - vocab_start;
  half* dst = out_lookup + static_cast<size_t>(g_row) * rank_dim;
  const bool in_shard = (local_id >= 0 && local_id < rows_per_rank);
  for (int d = static_cast<int32_t>(threadIdx.x); d < rank_dim; d += 128) {
    dst[d] = in_shard ? table[static_cast<size_t>(local_id) * rank_dim + d]
                      : __float2half(0.0f);
  }
}

__global__ __launch_bounds__(256, 4) void spec_selector_score_walk_sm80_kernel(
    const half* __restrict__ hidden_proj, const float* __restrict__ unary_logits,
    const half* __restrict__ lookup_reduced,
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ anchor_ids,
    float* __restrict__ out_scores, int32_t* __restrict__ out_draft_ids,
    int32_t batch_size, int32_t steps, int32_t top_k, int32_t rank_dim,
    int32_t vocab_size, int32_t anchor_stride) {
  constexpr int kWarps = 8;
  constexpr int kMaxSmemRank = 512;
  __shared__ float s_ph[kMaxSmemRank];
  __shared__ float s_ws[kWarps];
  __shared__ int32_t s_wc[kWarps];
  __shared__ int32_t s_cur_p;

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t rows_succ = steps * top_k;
  const int32_t rows_per_b = rows_succ + 1 + (steps - 1) * top_k;
  const bool sharded = (lookup_reduced != nullptr);
  const bool use_smem = (rank_dim <= kMaxSmemRank);
  if (tid == 0) s_cur_p = 0;
  __syncthreads();

  for (int32_t l = 0; l < steps; ++l) {
    const int32_t cur_p = s_cur_p;
    const int32_t bl = b * steps + l;
    const half* h_row = hidden_proj + static_cast<size_t>(bl) * rank_dim;
    const half* p_row = nullptr;
    if (sharded) {
      const int32_t poff =
          (l == 0) ? rows_succ : (rows_succ + 1 + (l - 1) * top_k + cur_p);
      p_row = lookup_reduced +
              static_cast<size_t>(b * rows_per_b + poff) * rank_dim;
    } else {
      int32_t pid =
          (l == 0) ? anchor_ids[static_cast<size_t>(b) * anchor_stride]
                   : cand_ids[static_cast<size_t>(bl - 1) * top_k + cur_p];
      pid = max(0, min(vocab_size - 1, pid));
      p_row = pred_table + static_cast<size_t>(pid) * rank_dim;
    }

    if (use_smem) {
      for (int d = tid; d < rank_dim; d += 256) {
        s_ph[d] = __half2float(__ldg(p_row + d)) * __half2float(__ldg(h_row + d));
      }
      __syncthreads();
    }

    float best_s = -1e30f;
    int32_t best_c = 0;
    for (int32_t c = warp; c < top_k; c += kWarps) {
      const half* s_row = nullptr;
      if (sharded) {
        s_row = lookup_reduced +
                static_cast<size_t>(b * rows_per_b + l * top_k + c) * rank_dim;
      } else {
        int32_t cid = cand_ids[static_cast<size_t>(bl) * top_k + c];
        cid = max(0, min(vocab_size - 1, cid));
        s_row = succ_table + static_cast<size_t>(cid) * rank_dim;
      }
      float dot = 0.0f;
      if (use_smem) {
        for (int d = lane; d < rank_dim; d += 32) {
          dot = fmaf(s_ph[d], __half2float(__ldg(s_row + d)), dot);
        }
      } else {
        for (int d = lane; d < rank_dim; d += 32) {
          const float ph =
              __half2float(__ldg(p_row + d)) * __half2float(__ldg(h_row + d));
          dot = fmaf(ph, __half2float(__ldg(s_row + d)), dot);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, off);
      }
      if (lane == 0) {
        const float sc =
            __ldg(unary_logits + static_cast<size_t>(bl) * top_k + c) + dot;
        if (out_scores != nullptr) {
          out_scores[(static_cast<size_t>(bl) * top_k + cur_p) * top_k + c] = sc;
        }
        if (sc > best_s || (sc == best_s && c < best_c)) {
          best_s = sc;
          best_c = c;
        }
      }
    }
    if (lane == 0) {
      s_ws[warp] = best_s;
      s_wc[warp] = best_c;
    }
    __syncthreads();
    if (tid == 0) {
      float g_best = -1e30f;
      int32_t g_c = 0;
      for (int w = 0; w < kWarps; ++w) {
        if (s_ws[w] > g_best || (s_ws[w] == g_best && s_wc[w] < g_c)) {
          g_best = s_ws[w];
          g_c = s_wc[w];
        }
      }
      out_draft_ids[static_cast<size_t>(b) * steps + l] =
          cand_ids[static_cast<size_t>(bl) * top_k + g_c];
      s_cur_p = g_c;
    }
    __syncthreads();
  }
}

}  // namespace

// ============================================================================
// Public C ABI Exports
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
  spec_conv_prepare_sm80_kernel<<<grid, 256, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->input), static_cast<const half*>(w),
      static_cast<const half*>(desc->base_s0),
      static_cast<half*>(desc->conv_out), static_cast<half*>(desc->coeff_side1),
      desc->num_tokens, desc->hidden_size, desc->num_groups, desc->block_size,
      desc->output_scale);
  return check_kernel_launch("spec_conv_prepare_sm80");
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
  if ((desc->k % 64) == 0 && desc->num_tokens >= 2) {
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->inter_size, 32)),
                    static_cast<unsigned>(ceil_div(desc->num_tokens, 16)));
    spec_gate_up_silu_tc_sm80_kernel<<<grid, 128, 0, cu>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->gate_up_weight),
        static_cast<float*>(desc->workspace), desc->num_tokens, desc->inter_size,
        desc->k, comb);
  } else {
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->inter_size, 4)),
                    static_cast<unsigned>(desc->num_tokens));
    spec_gate_up_silu_gemm_sm80_kernel<<<grid, 128, 0, cu>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->gate_up_weight),
        static_cast<float*>(desc->workspace), desc->num_tokens, desc->inter_size,
        desc->k, comb);
  }
  OnecatStatus st = check_kernel_launch("spec_gate_up_silu_gemm_sm80");
  if (st != ONECAT_OK) return st;
  spec_row_pow2_scale_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens),
                                    256, 0, cu>>>(
      static_cast<const float*>(desc->workspace),
      static_cast<half*>(desc->output), desc->output_scales, desc->num_tokens,
      desc->inter_size);
  return check_kernel_launch("spec_row_pow2_scale_sm80");
}

extern "C" OnecatStatus onecat_spec_gemm_fp16_wmma_scaled(
    const OnecatSpecGemmWmmaDesc* desc, OnecatStream stream) {
  if (!desc || desc->m < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->m == 0) return ONECAT_OK;
  if (!desc->input || !desc->weight || !desc->output) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "sgw");
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  if ((desc->k % 64) == 0 && desc->m >= 2) {
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->n, 32)),
                    static_cast<unsigned>(ceil_div(desc->m, 16)));
    spec_gemm_scaled_tc_sm80_kernel<<<grid, 128, 0, cu>>>(
        static_cast<const half*>(desc->input),
        static_cast<const half*>(desc->weight), static_cast<half*>(desc->output),
        desc->m, desc->n, desc->k, desc->inv_input_scale);
  } else {
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->n, 4)),
                    static_cast<unsigned>(desc->m));
    spec_gemm_scaled_sm80_kernel<<<grid, 128, 0, cu>>>(
        static_cast<const half*>(desc->input),
        static_cast<const half*>(desc->weight), static_cast<half*>(desc->output),
        desc->m, desc->n, desc->k, desc->inv_input_scale);
  }
  return check_kernel_launch("spec_gemm_scaled_sm80");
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
  wide_res_init_sm80_kernel<<<static_cast<unsigned>(num_tokens), 256, 0,
                              onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(hidden_in), static_cast<half*>(streams_out),
      num_tokens, num_streams, hidden_size);
  return check_kernel_launch("wide_res_init_sm80");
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
  wide_res_write_read_rmsnorm_sm80_kernel<<<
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
  return check_kernel_launch("wide_res_write_read_rmsnorm_sm80");
}

extern "C" OnecatStatus onecat_clamped_relu2_fp16(const void* input,
                                                  void* output, int64_t numel,
                                                  float clamp_scale,
                                                  OnecatStream stream) {
  if (numel <= 0) return ONECAT_OK;
  if (!input || !output) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "cr2");
  clamped_relu2_fp16_sm80_kernel<<<static_cast<unsigned>((numel + 255) / 256),
                                   256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(input), static_cast<half*>(output), numel,
      clamp_scale);
  return check_kernel_launch("clamped_relu2_fp16_sm80");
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
  moe_sigmoid_bias_topk_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens),
                                      128, 0,
                                      onecat::detail::unwrap_stream(stream)>>>(
      desc->logits_fp32, desc->router_biases, desc->out_topk_ids,
      desc->out_topk_weights, desc->num_tokens, desc->num_experts, desc->top_k,
      desc->routed_scale, desc->bias_on_logits);
  return check_kernel_launch("moe_sigmoid_bias_topk_sm80");
}

extern "C" OnecatStatus onecat_moe_gate_sigmoid_bias_topk_fp16(
    const OnecatMoeSigmoidTopkDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->hidden_fp16 || !desc->gate_weight_fp16 || !desc->out_topk_ids ||
      !desc->out_topk_weights || desc->hidden_size <= 0 ||
      desc->num_experts <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mgsbt");
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  float* logits_buf = desc->logits_scratch;
  bool alloc_l = false;
  if (logits_buf == nullptr) {
    cudaError_t e = cudaMalloc(
        &logits_buf,
        static_cast<size_t>(desc->num_tokens) * desc->num_experts * sizeof(float));
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "mgsbt_ws");
    alloc_l = true;
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->num_experts, 4)),
                  static_cast<unsigned>(desc->num_tokens));
  moe_gate_gemv_f32_sm80_kernel<<<grid, 128, 0, cu>>>(
      static_cast<const half*>(desc->hidden_fp16),
      static_cast<const half*>(desc->gate_weight_fp16), logits_buf,
      desc->num_tokens, desc->num_experts, desc->hidden_size);
  OnecatStatus st = check_kernel_launch("moe_gate_gemv_f32_sm80");
  if (st == ONECAT_OK) {
    OnecatMoeSigmoidTopkDesc sd = *desc;
    sd.logits_fp32 = logits_buf;
    st = onecat_moe_sigmoid_bias_topk_fp32(&sd, stream);
  }
  if (alloc_l) {
    cudaStreamSynchronize(cu);
    cudaFree(logits_buf);
  }
  return st;
}

extern "C" OnecatStatus onecat_spec_topk_pack_pairs_u64(
    const float* vals, const int32_t* ids, uint64_t* out_packed, int32_t count,
    OnecatStream stream) {
  if (count <= 0) return ONECAT_OK;
  if (!vals || !ids || !out_packed) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "stpp");
  spec_topk_pack_pairs_u64_sm80_kernel<<<
      static_cast<unsigned>(ceil_div(count, 256)), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(vals, ids, out_packed, count);
  return check_kernel_launch("spec_topk_pack_pairs_u64_sm80");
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
  spec_topk_merge_packed_u64_sm80_kernel<<<
      static_cast<unsigned>(num_rows), 32, 0,
      onecat::detail::unwrap_stream(stream)>>>(gathered_packed, out_vals,
                                               out_ids, tp_size, num_rows,
                                               top_k);
  return check_kernel_launch("spec_topk_merge_packed_u64_sm80");
}

extern "C" OnecatStatus onecat_spec_selector_lookup_sharded(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream) {
  if (!desc || desc->batch_size <= 0 || desc->steps <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "ssls");
  const int32_t rows_per_b =
      desc->steps * desc->top_k + 1 + (desc->steps - 1) * desc->top_k;
  spec_selector_lookup_sharded_sm80_kernel<<<
      static_cast<unsigned>(desc->batch_size * rows_per_b), 128, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->pred_table),
      static_cast<const half*>(desc->succ_table), desc->candidate_ids,
      desc->anchor_ids, static_cast<half*>(desc->out_lookup), desc->batch_size,
      desc->steps, desc->top_k, desc->rank_dim, desc->vocab_start,
      desc->rows_per_rank, desc->anchor_stride);
  return check_kernel_launch("spec_selector_lookup_sharded_sm80");
}

extern "C" OnecatStatus onecat_spec_selector_score_and_walk_greedy(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream) {
  if (!desc || desc->batch_size <= 0 || desc->steps <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "sssw");
  spec_selector_score_walk_sm80_kernel<<<
      static_cast<unsigned>(desc->batch_size), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->hidden_proj), desc->unary_logits,
      static_cast<const half*>(desc->lookup_reduced),
      static_cast<const half*>(desc->pred_table),
      static_cast<const half*>(desc->succ_table), desc->candidate_ids,
      desc->anchor_ids, desc->out_scores, desc->out_draft_ids, desc->batch_size,
      desc->steps, desc->top_k, desc->rank_dim, desc->vocab_size,
      desc->anchor_stride);
  return check_kernel_launch("spec_selector_score_walk_sm80");
}

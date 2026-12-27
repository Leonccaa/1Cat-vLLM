// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Native FP16 Decode GEMV/TensorCore & Multi-Proj Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0 on SM80.

#include "kernels/common/sm80_mma.cuh"
#include "kernels/gemm/fp16_gemm_core.cuh"
#include "onecat/ops_gemm.h"
#include "runtime/internal.hpp"

#include <cstdint>

namespace {

using onecat::sm80::ceil_div;
using onecat::sm80::check_kernel_launch;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::mma_m16n8k16_f16;

// High-bandwidth coalesced 128-bit FP16 GEMV for M=1..8 (tiny-N: 1 CTA per col).
template <int M_MAX, bool OutFp32, int kWarps = 8>
__global__ __launch_bounds__(32 * kWarps, (kWarps == 4) ? 6 : 3) void fp16_gemv_smalln_sm80_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    void* __restrict__ c, const half* __restrict__ bias, int m, int n, int k,
    float alpha, float beta) {
  constexpr int kThreads = 32 * kWarps;
  __shared__ float s_w[kWarps][M_MAX];
  const int col = static_cast<int>(blockIdx.x);
  if (col >= n) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vec = k >> 3;
  const uint4* b_row =
      reinterpret_cast<const uint4*>(b + static_cast<size_t>(col) * k);

  float acc[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) acc[r] = 0.0f;

  uint4 w_cur =
      (tid < k_vec) ? __ldcs(b_row + tid) : make_uint4(0u, 0u, 0u, 0u);
  for (int kv = tid; kv < k_vec; kv += kThreads) {
    const uint4 w_nxt = (kv + kThreads < k_vec) ? __ldcs(b_row + kv + kThreads)
                                                : make_uint4(0u, 0u, 0u, 0u);
    const half2* wh = reinterpret_cast<const half2*>(&w_cur);
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m) {
        const uint4 av = __ldg(
            reinterpret_cast<const uint4*>(a + static_cast<size_t>(r) * k) + kv);
        const half2* ah = reinterpret_cast<const half2*>(&av);
        half2 p = __hmul2(ah[0], wh[0]);
        p = __hfma2(ah[1], wh[1], p);
        p = __hfma2(ah[2], wh[2], p);
        p = __hfma2(ah[3], wh[3], p);
        const float2 pf = __half22float2(p);
        acc[r] += pf.x + pf.y;
      }
    }
    w_cur = w_nxt;
  }

#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m) {
      float s = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
      }
      if (lane == 0) s_w[warp][r] = s;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < m) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s += s_w[w][lane];
    const float bval = bias ? __half2float(__ldg(bias + col)) : 0.0f;
    const size_t idx = static_cast<size_t>(lane) * n + col;
    onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(c, idx, s, alpha, beta,
                                                        bval);
  }
}

// High-bandwidth coalesced 128-bit FP16 GEMV for M=1..8 (N >= 512: 4 warps/CTA).
template <int M_MAX, bool OutFp32, int kWarps>
__global__ __launch_bounds__(32 * kWarps, 6) void fp16_gemv_m8_sm80_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    void* __restrict__ c, const half* __restrict__ bias, int m, int n, int k,
    float alpha, float beta) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * kWarps + warp;
  if (col >= n) return;

  const int k_vec = k >> 3;
  const uint4* b_row =
      reinterpret_cast<const uint4*>(b + static_cast<size_t>(col) * k);
  float acc[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) acc[r] = 0.0f;

  uint4 w_cur =
      (lane < k_vec) ? __ldcs(b_row + lane) : make_uint4(0u, 0u, 0u, 0u);
  for (int kv = lane; kv < k_vec; kv += 32) {
    const uint4 w_nxt = (kv + 32 < k_vec) ? __ldcs(b_row + kv + 32)
                                          : make_uint4(0u, 0u, 0u, 0u);
    const half2* wh = reinterpret_cast<const half2*>(&w_cur);
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m) {
        const uint4 av = __ldg(
            reinterpret_cast<const uint4*>(a + static_cast<size_t>(r) * k) + kv);
        const half2* ah = reinterpret_cast<const half2*>(&av);
        half2 p = __hmul2(ah[0], wh[0]);
        p = __hfma2(ah[1], wh[1], p);
        p = __hfma2(ah[2], wh[2], p);
        p = __hfma2(ah[3], wh[3], p);
        const float2 pf = __half22float2(p);
        acc[r] += pf.x + pf.y;
      }
    }
    w_cur = w_nxt;
  }

  const float bval = bias ? __half2float(__ldg(bias + col)) : 0.0f;
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m) {
      float s = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
      }
      if (lane == 0) {
        const size_t idx = static_cast<size_t>(r) * n + col;
        onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(c, idx, s, alpha,
                                                            beta, bval);
      }
    }
  }
}

// Ampere m16n8k16 TensorCore FP16 decode GEMM for 5 <= M <= 16 (zero spill).
// 4-stage circular cp.async.cg.16B pipeline with ONLY ONE __syncthreads() per
// BK=64 tile (nxt2 = (stage+2)&3 is always 2 barriers past last read -> race-free),
// 100% coalesced 128B cache-line loads, zero bank conflicts via kStride=72.
//   kMaxM=8,  kBn=16 (64T) : 13.5 KiB SMEM -> 10 CTAs/SM, full SM saturation for N<=4096
//   kMaxM=8,  kBn=32 (128T): 22.5 KiB SMEM -> 7 CTAs/SM, 2x A reuse for N>4096
//   kMaxM=16, kBn=32 (128T): 27.0 KiB SMEM -> 6 CTAs/SM (optimal for N <= 6144)
//   kMaxM=16, kBn=64 (128T): 45.0 KiB SMEM -> 3 CTAs/SM, 2x A reuse & 2x MMA ILP (N >= 8192)
template <bool OutFp32, int kBn, int kMaxM = 16>
__global__ __launch_bounds__((kBn == 16) ? 64 : 128,
                             (kBn == 16) ? 8 : ((kBn == 32) ? 6 : 4))
void fp16_tc_m16_sm80_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    void* __restrict__ c, const half* __restrict__ bias, int m, int n, int k,
    float alpha, float beta) {
  constexpr int kBk = 64;
  constexpr int kStride = kBk + 8;  // 72 halves = 144B (16B aligned, 0 bank conflict)
  constexpr int kStages = 4;
  constexpr int kWarps = (kBn == 16) ? 2 : 4;
  constexpr int kRowStep = (kBn == 16) ? 8 : 16;
  constexpr int kWarpN = kBn / kWarps;  // 8 (kBn=16/32) or 16 (kBn=64)
  constexpr int kNBlks = kWarpN / 8;    // 1 or 2
  __shared__ __align__(16) half s_a[kStages][kMaxM * kStride];
  __shared__ __align__(16) half s_b[kStages][kBn * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int cta_n = static_cast<int>(blockIdx.x) * kBn;
  const int n_base = cta_n + warp * kWarpN;
  if (cta_n >= n) return;

  float d[kNBlks][4];
#pragma unroll
  for (int nb = 0; nb < kNBlks; ++nb) {
    d[nb][0] = 0.0f;
    d[nb][1] = 0.0f;
    d[nb][2] = 0.0f;
    d[nb][3] = 0.0f;
  }

  const int num_k_tiles = k / kBk;
  const int r_loc = tid >> 3;         // 0..7 (64T) or 0..15 (128T)
  const int c8_loc = (tid & 7) << 3;  // 0, 8, ..., 56 (8 threads = 128B line)
  const bool a_ok = (r_loc < m);

  auto prefetch_ab = [&](int stage, int kt) {
    const int k_off = kt * kBk;
    if (r_loc < kMaxM) {
      cp_async16_cg_zfill(
          &s_a[stage][r_loc * kStride + c8_loc],
          a + static_cast<size_t>(r_loc) * k + k_off + c8_loc, a_ok);
    }
#pragma unroll
    for (int br = 0; br < kBn; br += kRowStep) {
      const int brow = cta_n + br + r_loc;
      cp_async16_cg_zfill(
          &s_b[stage][(br + r_loc) * kStride + c8_loc],
          b + static_cast<size_t>(brow) * k + k_off + c8_loc, brow < n);
    }
    cp_async_commit();
  };

  // Prime first 2 stages (or fewer if num_k_tiles < 2).
  if (num_k_tiles > 0) prefetch_ab(0, 0);
  if (num_k_tiles > 1) prefetch_ab(1, 1);

  int stage = 0;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    if (kt + 2 < num_k_tiles) {
      prefetch_ab((stage + 2) & 3, kt + 2);
      cp_async_wait<2>();
    } else if (kt + 1 < num_k_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < kBk; ks += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
          &s_a[stage][g * kStride + ks + t * 2]);
      const uint32_t a1 = (kMaxM > 8)
                              ? *reinterpret_cast<const uint32_t*>(
                                    &s_a[stage][(g + 8) * kStride + ks + t * 2])
                              : 0u;
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
          &s_a[stage][g * kStride + ks + t * 2 + 8]);
      const uint32_t a3 = (kMaxM > 8)
                              ? *reinterpret_cast<const uint32_t*>(
                                    &s_a[stage][(g + 8) * kStride + ks + t * 2 + 8])
                              : 0u;
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int bw_row = warp * kWarpN + nb * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
            &s_b[stage][bw_row * kStride + ks + t * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
            &s_b[stage][bw_row * kStride + ks + t * 2 + 8]);
        mma_m16n8k16_f16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], a0, a1, a2, a3,
                         b0, b1);
      }
    }

    stage = (stage + 1) & 3;
  }

  if (n_base >= n) return;
#pragma unroll
  for (int nb = 0; nb < kNBlks; ++nb) {
    const int c0 = n_base + nb * 8 + 2 * t;
    const int c1 = c0 + 1;
    const float b0_val =
        (bias && c0 < n) ? __half2float(__ldg(bias + c0)) : 0.0f;
    const float b1_val =
        (bias && c1 < n) ? __half2float(__ldg(bias + c1)) : 0.0f;
    if (g < m) {
      if (c0 < n) {
        onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
            c, static_cast<size_t>(g) * n + c0, d[nb][0], alpha, beta, b0_val);
      }
      if (c1 < n) {
        onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
            c, static_cast<size_t>(g) * n + c1, d[nb][1], alpha, beta, b1_val);
      }
    }
    if constexpr (kMaxM > 8) {
      if (g + 8 < m) {
        if (c0 < n) {
          onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
              c, static_cast<size_t>(g + 8) * n + c0, d[nb][2], alpha, beta,
              b0_val);
        }
        if (c1 < n) {
          onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
              c, static_cast<size_t>(g + 8) * n + c1, d[nb][3], alpha, beta,
              b1_val);
        }
      }
    }
  }
}

template <bool OutFp32>
OnecatStatus dispatch_fp16_decode_sm80(const half* a, const half* b, void* c,
                                       const half* bias, int m, int n, int k,
                                       float alpha, float beta,
                                       cudaStream_t cu_stream) {
  if (m >= 9 && m <= 16 && n >= 256 && (k % 64) == 0 &&
      ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u)) {
    if (n >= 8192) {
      const unsigned blocks = static_cast<unsigned>(ceil_div(n, 64));
      fp16_tc_m16_sm80_kernel<OutFp32, 64, 16><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    } else {
      const unsigned blocks = static_cast<unsigned>(ceil_div(n, 32));
      fp16_tc_m16_sm80_kernel<OutFp32, 32, 16><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    }
    return check_kernel_launch("fp16_tc_m16_sm80_kernel");
  }
  if (n < 512) {
    const unsigned blocks = static_cast<unsigned>(n);
    if (m == 1) {
      fp16_gemv_smalln_sm80_kernel<1, OutFp32, 8><<<blocks, 256, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    } else if (m <= 2) {
      fp16_gemv_smalln_sm80_kernel<2, OutFp32, 8><<<blocks, 256, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    } else if (m <= 4) {
      fp16_gemv_smalln_sm80_kernel<4, OutFp32, 8><<<blocks, 256, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    } else {
      fp16_gemv_smalln_sm80_kernel<8, OutFp32, 8><<<blocks, 256, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    }
    return check_kernel_launch("fp16_gemv_smalln_sm80_kernel");
  }
  if (n <= 1024 && k >= 1024) {
    const unsigned blocks = static_cast<unsigned>(n);
    if (m == 1) {
      fp16_gemv_smalln_sm80_kernel<1, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    } else if (m <= 2) {
      fp16_gemv_smalln_sm80_kernel<2, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    } else if (m <= 4) {
      fp16_gemv_smalln_sm80_kernel<4, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    } else {
      fp16_gemv_smalln_sm80_kernel<8, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, k, alpha, beta);
    }
    return check_kernel_launch("fp16_gemv_medn_sm80_kernel");
  }
  const unsigned blocks = static_cast<unsigned>(ceil_div(n, 4));
  if (m == 1) {
    fp16_gemv_m8_sm80_kernel<1, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
        a, b, c, bias, m, n, k, alpha, beta);
  } else if (m <= 2) {
    fp16_gemv_m8_sm80_kernel<2, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
        a, b, c, bias, m, n, k, alpha, beta);
  } else if (m <= 4) {
    fp16_gemv_m8_sm80_kernel<4, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
        a, b, c, bias, m, n, k, alpha, beta);
  } else {
    fp16_gemv_m8_sm80_kernel<8, OutFp32, 4><<<blocks, 128, 0, cu_stream>>>(
        a, b, c, bias, m, n, k, alpha, beta);
  }
  return check_kernel_launch("fp16_gemv_m8_sm80_kernel");
}

// Simple row-major copy kernel for m8_concat packing on SM80 (exact [sum(N), K] layout).
__global__ __launch_bounds__(256, 4) void copy_rows_fp16_kernel(
    const half* __restrict__ src, half* __restrict__ dst, int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < numel) {
    dst[idx] = __ldg(src + idx);
  }
}

static __device__ __forceinline__ float m8_clamped_relu2_sm80(float val,
                                                              float limit) {
  const float xf = __half2float(__float2half_rn(val));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float cl = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  if (isnan(cl)) return cl;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(cl)));
  return r * r;
}

static __device__ __forceinline__ float dot_u4_w_f32(
    uint4 av, float2 w0, float2 w1, float2 w2, float2 w3, float s) {
  const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  s = fmaf(a0.x, w0.x, s);
  s = fmaf(a0.y, w0.y, s);
  s = fmaf(a1.x, w1.x, s);
  s = fmaf(a1.y, w1.y, s);
  s = fmaf(a2.x, w2.x, s);
  s = fmaf(a2.y, w2.y, s);
  s = fmaf(a3.x, w3.x, s);
  s = fmaf(a3.y, w3.y, s);
  return s;
}

// Vectorized 128-bit weight-reusing FP16 M8-packed GEMM (K-concat, beta, ReLU^2).
// Loads each weight row ONCE across M_MAX rows (up to 4x bandwidth gain on MTP!).
template <int M_MAX>
__global__ __launch_bounds__(128, 6) void fp16_m8_vec_sm80_kernel(
    const half* __restrict__ a0, int32_t a0_stride, int32_t k0,
    const half* __restrict__ a1, int32_t a1_stride, int32_t k1,
    const half* __restrict__ w, void* __restrict__ c, int32_t m, int32_t n,
    int32_t k, float alpha, float beta, float clamp_limit, int32_t out_fp32) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_base = static_cast<int>(blockIdx.y) * M_MAX;
  if (col >= n || row_base >= m) return;
  const int m_loc = min(M_MAX, m - row_base);

  const uint4* w_v =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * k);
  const int k0_v = k0 >> 3;
  const int k1_v = k1 >> 3;
  const int a0_sv = a0_stride >> 3;
  const int a1_sv = a1_stride >> 3;
  const uint4* a0_v = reinterpret_cast<const uint4*>(
      a0 + static_cast<size_t>(row_base) * a0_stride);
  const uint4* a1_v = (a1 != nullptr)
                          ? reinterpret_cast<const uint4*>(
                                a1 + static_cast<size_t>(row_base) * a1_stride)
                          : nullptr;

  float acc[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) acc[r] = 0.0f;

  uint4 w0_cur =
      (lane < k0_v) ? __ldcs(w_v + lane) : make_uint4(0u, 0u, 0u, 0u);
  for (int kv = lane; kv < k0_v; kv += 32) {
    const uint4 w0_nxt = (kv + 32 < k0_v) ? __ldcs(w_v + kv + 32)
                                          : make_uint4(0u, 0u, 0u, 0u);
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w0_cur.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w0_cur.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w0_cur.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w0_cur.w));
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m_loc) {
        acc[r] = dot_u4_w_f32(__ldg(a0_v + static_cast<size_t>(r) * a0_sv + kv),
                              w0, w1, w2, w3, acc[r]);
      }
    }
    w0_cur = w0_nxt;
  }
  if (a1_v != nullptr) {
    const uint4* w1_v = w_v + k0_v;
    uint4 w1_cur =
        (lane < k1_v) ? __ldcs(w1_v + lane) : make_uint4(0u, 0u, 0u, 0u);
    for (int kv = lane; kv < k1_v; kv += 32) {
      const uint4 w1_nxt = (kv + 32 < k1_v) ? __ldcs(w1_v + kv + 32)
                                            : make_uint4(0u, 0u, 0u, 0u);
      const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w1_cur.x));
      const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w1_cur.y));
      const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w1_cur.z));
      const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w1_cur.w));
#pragma unroll
      for (int r = 0; r < M_MAX; ++r) {
        if (r < m_loc) {
          acc[r] = dot_u4_w_f32(__ldg(a1_v + static_cast<size_t>(r) * a1_sv + kv),
                                w0, w1, w2, w3, acc[r]);
        }
      }
      w1_cur = w1_nxt;
    }
  }

#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m_loc) {
      float s = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
      }
      if (lane == 0) {
        float val = s * alpha;
        const size_t idx = static_cast<size_t>(row_base + r) * n + col;
        if (out_fp32) {
          float* out = static_cast<float*>(c);
          out[idx] = (beta != 0.0f) ? fmaf(beta, out[idx], val) : val;
        } else {
          if (clamp_limit != 0.0f) {
            val = m8_clamped_relu2_sm80(val, clamp_limit);
          }
          half* out = static_cast<half*>(c);
          if (beta != 0.0f) val = fmaf(beta, __half2float(out[idx]), val);
          out[idx] = __float2half_rn(val);
        }
      }
    }
  }
}

// Generic scalar fallback for unaligned K/stride.
__global__ __launch_bounds__(128, 4) void fp16_m8_general_sm80_kernel(
    const half* __restrict__ a0, int32_t a0_stride, int32_t k0,
    const half* __restrict__ a1, int32_t a1_stride, int32_t k1,
    const half* __restrict__ w, void* __restrict__ c, int32_t m, int32_t n,
    int32_t k, float alpha, float beta, float clamp_limit, int32_t out_fp32) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row = static_cast<int>(blockIdx.y);
  if (col >= n || row >= m) return;

  const half* w_row = w + static_cast<size_t>(col) * k;
  float s = 0.0f;
  const half* a_row0 = a0 + static_cast<size_t>(row) * a0_stride;
  for (int i = lane; i < k0; i += 32) {
    s = fmaf(__half2float(__ldg(a_row0 + i)), __half2float(__ldcs(w_row + i)),
             s);
  }
  if (a1 != nullptr) {
    const half* a_row1 = a1 + static_cast<size_t>(row) * a1_stride;
    for (int i = lane; i < k1; i += 32) {
      s = fmaf(__half2float(__ldg(a_row1 + i)),
               __half2float(__ldcs(w_row + k0 + i)), s);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
  }
  if (lane == 0) {
    float val = s * alpha;
    const size_t idx = static_cast<size_t>(row) * n + col;
    if (out_fp32) {
      float* out = static_cast<float*>(c);
      out[idx] = (beta != 0.0f) ? fmaf(beta, out[idx], val) : val;
    } else {
      if (clamp_limit != 0.0f) val = m8_clamped_relu2_sm80(val, clamp_limit);
      half* out = static_cast<half*>(c);
      if (beta != 0.0f) val = fmaf(beta, __half2float(out[idx]), val);
      out[idx] = __float2half_rn(val);
    }
  }
}

// Vectorized 128-bit weight-reusing split-out kernel (N-split dual-A + ReLU^2).
template <int M_MAX>
__global__ __launch_bounds__(128, 6) void fp16_split_out_vec_sm80_kernel(
    const half* __restrict__ a0, int32_t a0_stride,
    const half* __restrict__ a1, int32_t a1_stride, int32_t k0_nsplit,
    const half* __restrict__ w, void* __restrict__ dst, int32_t m,
    int32_t n_sub, int32_t n_off, int32_t k, float alpha, float clamp_limit,
    int32_t out_fp32) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_base = static_cast<int>(blockIdx.y) * M_MAX;
  if (col >= n_sub || row_base >= m) return;
  const int m_loc = min(M_MAX, m - row_base);

  const int32_t gcol = n_off + col;
  const bool use_a1 = (a1 != nullptr && gcol >= k0_nsplit);
  const int32_t a_sv = (use_a1 ? a1_stride : a0_stride) >> 3;
  const uint4* a_v = reinterpret_cast<const uint4*>(
      (use_a1 ? a1 : a0) +
      static_cast<size_t>(row_base) * (use_a1 ? a1_stride : a0_stride));
  const uint4* w_v =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(gcol) * k);
  const int k_v = k >> 3;

  float acc[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) acc[r] = 0.0f;

  uint4 w_cur =
      (lane < k_v) ? __ldcs(w_v + lane) : make_uint4(0u, 0u, 0u, 0u);
  for (int kv = lane; kv < k_v; kv += 32) {
    const uint4 w_nxt = (kv + 32 < k_v) ? __ldcs(w_v + kv + 32)
                                        : make_uint4(0u, 0u, 0u, 0u);
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w_cur.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w_cur.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w_cur.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w_cur.w));
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m_loc) {
        acc[r] = dot_u4_w_f32(__ldg(a_v + static_cast<size_t>(r) * a_sv + kv),
                              w0, w1, w2, w3, acc[r]);
      }
    }
    w_cur = w_nxt;
  }

#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m_loc) {
      float s = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
      }
      if (lane == 0) {
        float val = s * alpha;
        const size_t idx = static_cast<size_t>(row_base + r) * n_sub + col;
        if (out_fp32) {
          static_cast<float*>(dst)[idx] = val;
        } else {
          if (clamp_limit != 0.0f && (k0_nsplit == 0 || gcol >= k0_nsplit)) {
            val = m8_clamped_relu2_sm80(val, clamp_limit);
          }
          static_cast<half*>(dst)[idx] = __float2half_rn(val);
        }
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void fp16_split_out_sm80_kernel(
    const half* __restrict__ a0, int32_t a0_stride,
    const half* __restrict__ a1, int32_t a1_stride, int32_t k0_nsplit,
    const half* __restrict__ w, void* __restrict__ dst, int32_t m,
    int32_t n_sub, int32_t n_off, int32_t k, float alpha, float clamp_limit,
    int32_t out_fp32) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row = static_cast<int>(blockIdx.y);
  if (col >= n_sub || row >= m) return;
  const int32_t gcol = n_off + col;
  const bool use_a1 = (a1 != nullptr && gcol >= k0_nsplit);
  const half* a_row = use_a1 ? (a1 + static_cast<size_t>(row) * a1_stride)
                             : (a0 + static_cast<size_t>(row) * a0_stride);
  const half* w_row = w + static_cast<size_t>(gcol) * k;
  float s = 0.0f;
  for (int i = lane; i < k; i += 32) {
    s = fmaf(__half2float(__ldg(a_row + i)), __half2float(__ldcs(w_row + i)), s);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
  }
  if (lane == 0) {
    float val = s * alpha;
    const size_t idx = static_cast<size_t>(row) * n_sub + col;
    if (out_fp32) {
      static_cast<float*>(dst)[idx] = val;
    } else {
      if (clamp_limit != 0.0f && (k0_nsplit == 0 || gcol >= k0_nsplit)) {
        val = m8_clamped_relu2_sm80(val, clamp_limit);
      }
      static_cast<half*>(dst)[idx] = __float2half_rn(val);
    }
  }
}

}  // namespace

namespace onecat::sm70::fp16_detail {

OnecatStatus try_launch_fp16_decode(OnecatSession /*sess*/,
                                    const OnecatGemmFp16Desc* desc,
                                    cudaStream_t cu_stream, bool* handled) {
  if (handled) *handled = false;
  // M = 1..4: coalesced half2 GEMV (92.8% A100 D2D at M=1, beats cuBLASLt on
  // Gemma-4/Qwen3 C=1..4); M >= 5: delegate to native SM80 cuBLASLt SASS
  // (split-K SASS outperforms non-split-K TC on A100 at M=5..8!).
  if (!desc || desc->m <= 0 || desc->m > 4 || desc->n <= 0 || desc->k <= 0 ||
      (desc->k % 8) != 0 ||
      ((reinterpret_cast<uintptr_t>(desc->a) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->b) & 15u) != 0u)) {
    return ONECAT_OK;
  }
  const auto* a = static_cast<const half*>(desc->a);
  const auto* b = static_cast<const half*>(desc->b);
  const auto* bias = static_cast<const half*>(desc->bias);
  OnecatStatus st =
      desc->out_fp32
          ? dispatch_fp16_decode_sm80<true>(a, b, desc->c, bias, desc->m,
                                            desc->n, desc->k, desc->alpha,
                                            desc->beta, cu_stream)
          : dispatch_fp16_decode_sm80<false>(a, b, desc->c, bias, desc->m,
                                             desc->n, desc->k, desc->alpha,
                                             desc->beta, cu_stream);
  if (handled) *handled = true;
  return st;
}

}  // namespace onecat::sm70::fp16_detail

extern "C" {

OnecatStatus onecat_gemm_fp16_hmma_sm70(OnecatSession sess,
                                        const OnecatGemmFp16HmmaDesc* desc,
                                        OnecatStream stream) {
  if (!sess || !desc) return ONECAT_ERR_INVALID_ARG;
  OnecatGemmFp16Desc gd{};
  gd.a = desc->a;
  gd.b = desc->b;
  gd.bias = nullptr;
  gd.c = desc->c;
  gd.m = desc->m;
  gd.n = desc->n;
  gd.k = desc->k;
  gd.alpha = desc->alpha;
  gd.beta = 0.0f;
  gd.out_fp32 = false;
  gd.accumulate_fp32 = true;
  return onecat_gemm_fp16(sess, &gd, stream);
}

OnecatStatus onecat_gemm_fp16_multi5_sm70(const OnecatGemmFp16MultiDesc* desc,
                                          OnecatStream stream) {
  if (!desc || !desc->a || !desc->weights || !desc->outputs || !desc->n_list ||
      desc->num_outs <= 0 || desc->m < 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* a = static_cast<const half*>(desc->a);

  for (int32_t i = 0; i < desc->num_outs; ++i) {
    const int32_t n = desc->n_list[i];
    if (n <= 0) continue;
    const auto* w = static_cast<const half*>(desc->weights[i]);
    if (desc->m <= 16 && (desc->k % 8) == 0 &&
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
        (desc->m <= 8 || ((desc->k % 64) == 0 && n >= 256))) {
      OnecatStatus st = dispatch_fp16_decode_sm80<false>(
          a, w, desc->outputs[i], nullptr, desc->m, n, desc->k, 1.0f, 0.0f,
          cu_stream);
      if (st != ONECAT_OK) return st;
    } else {
      const dim3 grid(static_cast<unsigned>(ceil_div(n, 4)),
                      static_cast<unsigned>(desc->m));
      fp16_split_out_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
          a, desc->k, nullptr, 0, 0, w, desc->outputs[i], desc->m, n, 0,
          desc->k, 1.0f, 0.0f, 0);
      OnecatStatus st = check_kernel_launch("fp16_split_out_sm80_kernel");
      if (st != ONECAT_OK) return st;
    }
  }
  if (desc->w_tail16 && desc->out_tail16) {
    const dim3 grid(4u, static_cast<unsigned>(desc->m));
    fp16_split_out_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
        a, desc->k, nullptr, 0, 0, static_cast<const half*>(desc->w_tail16),
        desc->out_tail16, desc->m, 16, 0, desc->k, 1.0f, 0.0f, 0);
    return check_kernel_launch("fp16_split_out_sm80_kernel(tail16)");
  }
  return ONECAT_OK;
}

OnecatStatus onecat_fp16_pack_m8_concat(const void* const* srcs,
                                        const int32_t* n_list, int32_t num_srcs,
                                        void* dst_packed, int32_t k,
                                        int32_t /*tile*/, OnecatStream stream) {
  if (!srcs || !n_list || !dst_packed || num_srcs <= 0 || k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* dst = static_cast<half*>(dst_packed);
  size_t off = 0;
  for (int32_t i = 0; i < num_srcs; ++i) {
    const int64_t numel = static_cast<int64_t>(n_list[i]) * k;
    if (numel <= 0) continue;
    const unsigned blocks = static_cast<unsigned>((numel + 255) / 256);
    copy_rows_fp16_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(srcs[i]), dst + off, numel);
    OnecatStatus st = check_kernel_launch("copy_rows_fp16_kernel");
    if (st != ONECAT_OK) return st;
    off += static_cast<size_t>(numel);
  }
  return ONECAT_OK;
}

OnecatStatus onecat_gemm_fp16_m8_packed(const OnecatGemmFp16M8PackedDesc* desc,
                                        OnecatStream stream) {
  if (!desc || !desc->a || !desc->w_packed || !desc->c || desc->m < 0 ||
      desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->out_fp32 != 0 && desc->clamp_limit != 0.0f) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t k0 = (desc->a1 != nullptr) ? desc->k0 : desc->k;
  const int32_t k1 = (desc->a1 != nullptr) ? desc->k1 : 0;
  const int32_t a0_stride =
      (desc->a_row_stride > 0) ? desc->a_row_stride : k0;
  const int32_t a1_stride =
      (desc->a1_row_stride > 0) ? desc->a1_row_stride : k1;
  const float alpha = (desc->alpha == 0.0f) ? 1.0f : desc->alpha;

  if (desc->a1 == nullptr && a0_stride == desc->k && desc->clamp_limit == 0.0f &&
      desc->m <= 16 && (desc->k % 8) == 0 &&
      ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w_packed) & 15u) == 0u) &&
      (desc->m <= 8 || ((desc->k % 64) == 0 && desc->n >= 256))) {
    return desc->out_fp32
               ? dispatch_fp16_decode_sm80<true>(
                     static_cast<const half*>(desc->a),
                     static_cast<const half*>(desc->w_packed), desc->c, nullptr,
                     desc->m, desc->n, desc->k, alpha, desc->beta, cu_stream)
               : dispatch_fp16_decode_sm80<false>(
                     static_cast<const half*>(desc->a),
                     static_cast<const half*>(desc->w_packed), desc->c, nullptr,
                     desc->m, desc->n, desc->k, alpha, desc->beta, cu_stream);
  }
  const bool vec_ok =
      ((desc->k & 7) == 0) && ((k0 & 7) == 0) && ((k1 & 7) == 0) &&
      ((a0_stride & 7) == 0) && ((a1_stride & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w_packed) & 15u) == 0u) &&
      (desc->a1 == nullptr ||
       ((reinterpret_cast<uintptr_t>(desc->a1) & 15u) == 0u));
  if (vec_ok) {
    const unsigned gx = static_cast<unsigned>(ceil_div(desc->n, 4));
    if (desc->m == 1) {
      fp16_m8_vec_sm80_kernel<1><<<dim3(gx, 1u), 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), a0_stride, k0,
          static_cast<const half*>(desc->a1), a1_stride, k1,
          static_cast<const half*>(desc->w_packed), desc->c, desc->m, desc->n,
          desc->k, alpha, desc->beta, desc->clamp_limit, desc->out_fp32);
    } else if (desc->m <= 4) {
      fp16_m8_vec_sm80_kernel<4><<<dim3(gx, 1u), 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), a0_stride, k0,
          static_cast<const half*>(desc->a1), a1_stride, k1,
          static_cast<const half*>(desc->w_packed), desc->c, desc->m, desc->n,
          desc->k, alpha, desc->beta, desc->clamp_limit, desc->out_fp32);
    } else {
      const unsigned gy = static_cast<unsigned>(ceil_div(desc->m, 8));
      fp16_m8_vec_sm80_kernel<8><<<dim3(gx, gy), 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), a0_stride, k0,
          static_cast<const half*>(desc->a1), a1_stride, k1,
          static_cast<const half*>(desc->w_packed), desc->c, desc->m, desc->n,
          desc->k, alpha, desc->beta, desc->clamp_limit, desc->out_fp32);
    }
    return check_kernel_launch("fp16_m8_vec_sm80_kernel");
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->n, 4)),
                  static_cast<unsigned>(desc->m));
  fp16_m8_general_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->a), a0_stride, k0,
      static_cast<const half*>(desc->a1), a1_stride, k1,
      static_cast<const half*>(desc->w_packed), desc->c, desc->m, desc->n,
      desc->k, alpha, desc->beta, desc->clamp_limit, desc->out_fp32);
  return check_kernel_launch("fp16_m8_general_sm80_kernel");
}

OnecatStatus onecat_gemm_fp16_m8_packed_split(
    const OnecatGemmFp16M8PackedDesc* desc, OnecatStream stream) {
  if (!desc || !desc->a || !desc->w_packed || !desc->outputs || !desc->n_list ||
      desc->num_outs <= 0 || desc->m < 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float alpha = (desc->alpha == 0.0f) ? 1.0f : desc->alpha;
  const auto* a0 = static_cast<const half*>(desc->a);
  const auto* a1 = static_cast<const half*>(desc->a1);
  const int32_t a0_stride =
      (desc->a_row_stride > 0) ? desc->a_row_stride : desc->k;
  const int32_t a1_stride =
      (desc->a1_row_stride > 0) ? desc->a1_row_stride : desc->k;
  const auto* w = static_cast<const half*>(desc->w_packed);

  int32_t n_off = 0;
  for (int32_t i = 0; i < desc->num_outs; ++i) {
    const int32_t n_sub = desc->n_list[i];
    if (n_sub <= 0) continue;
    const bool slice_fp32 = ((desc->out_fp32 & (1 << i)) != 0);
    const bool all_a0 = (a1 == nullptr || (n_off + n_sub) <= desc->k0);
    const bool all_a1 = (a1 != nullptr && n_off >= desc->k0);
    const half* a_sel = all_a1 ? a1 : a0;
    const int32_t stride_sel = all_a1 ? a1_stride : a0_stride;
    const half* w_sub = w + static_cast<size_t>(n_off) * desc->k;
    const bool slice_needs_clamp =
        (!slice_fp32) && (desc->clamp_limit != 0.0f) &&
        (desc->k0 == 0 || (n_off + n_sub) > desc->k0);
    if ((all_a0 || all_a1) && stride_sel == desc->k &&
        !slice_needs_clamp && desc->m <= 16 && (desc->k % 8) == 0 &&
        ((reinterpret_cast<uintptr_t>(a_sel) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_sub) & 15u) == 0u) &&
        (desc->m <= 8 || ((desc->k % 64) == 0 && n_sub >= 256))) {
      OnecatStatus st =
          slice_fp32
              ? dispatch_fp16_decode_sm80<true>(
                    a_sel, w_sub, desc->outputs[i], nullptr, desc->m, n_sub,
                    desc->k, alpha, 0.0f, cu_stream)
              : dispatch_fp16_decode_sm80<false>(
                    a_sel, w_sub, desc->outputs[i], nullptr, desc->m, n_sub,
                    desc->k, alpha, 0.0f, cu_stream);
      if (st != ONECAT_OK) return st;
    } else {
      const bool sp_vec =
          ((desc->k & 7) == 0) && ((a0_stride & 7) == 0) &&
          ((a1_stride & 7) == 0) &&
          ((reinterpret_cast<uintptr_t>(a0) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
          (a1 == nullptr || ((reinterpret_cast<uintptr_t>(a1) & 15u) == 0u));
      if (sp_vec) {
        const unsigned gx = static_cast<unsigned>(ceil_div(n_sub, 4));
        if (desc->m == 1) {
          fp16_split_out_vec_sm80_kernel<1><<<dim3(gx, 1u), 128, 0, cu_stream>>>(
              a0, a0_stride, a1, a1_stride, desc->k0, w, desc->outputs[i],
              desc->m, n_sub, n_off, desc->k, alpha, desc->clamp_limit,
              slice_fp32 ? 1 : 0);
        } else if (desc->m <= 4) {
          fp16_split_out_vec_sm80_kernel<4><<<dim3(gx, 1u), 128, 0, cu_stream>>>(
              a0, a0_stride, a1, a1_stride, desc->k0, w, desc->outputs[i],
              desc->m, n_sub, n_off, desc->k, alpha, desc->clamp_limit,
              slice_fp32 ? 1 : 0);
        } else {
          const unsigned gy = static_cast<unsigned>(ceil_div(desc->m, 8));
          fp16_split_out_vec_sm80_kernel<8><<<dim3(gx, gy), 128, 0, cu_stream>>>(
              a0, a0_stride, a1, a1_stride, desc->k0, w, desc->outputs[i],
              desc->m, n_sub, n_off, desc->k, alpha, desc->clamp_limit,
              slice_fp32 ? 1 : 0);
        }
        OnecatStatus st = check_kernel_launch("fp16_split_out_vec_sm80_kernel");
        if (st != ONECAT_OK) return st;
      } else {
        const dim3 grid(static_cast<unsigned>(ceil_div(n_sub, 4)),
                        static_cast<unsigned>(desc->m));
        fp16_split_out_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
            a0, a0_stride, a1, a1_stride, desc->k0, w, desc->outputs[i],
            desc->m, n_sub, n_off, desc->k, alpha, desc->clamp_limit,
            slice_fp32 ? 1 : 0);
        OnecatStatus st = check_kernel_launch("fp16_split_out_sm80_kernel");
        if (st != ONECAT_OK) return st;
      }
    }
    n_off += n_sub;
  }
  return ONECAT_OK;
}

}  // extern "C"

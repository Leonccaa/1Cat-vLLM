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

// Per-device zero-initialized Split-K arrival counters padded to 128B cache
// lines (stride 32 uint32) to eliminate false sharing across concurrent tiles.
__device__ unsigned int g_fp16_tc_splitk_cnt[1024 * 32];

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

// High-bandwidth quarter-warp FP16 GEMV for K == 64 (8 lanes x uint4 = 128B
// full cache line, 16 cols/CTA -> 100% lane utilization, 4x fewer CTAs/a-loads).
template <int M_MAX, bool OutFp32>
__global__ __launch_bounds__(128, 8) void fp16_gemv_k64_sm80_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    void* __restrict__ c, const half* __restrict__ bias, int m, int n,
    float alpha, float beta) {
  const int tid = static_cast<int>(threadIdx.x);
  const int col = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
  const int l8 = tid & 7;
  if (col >= n) return;

  const uint4 wv =
      __ldcs(reinterpret_cast<const uint4*>(b + static_cast<size_t>(col) * 64) +
             l8);
  const half2* wh = reinterpret_cast<const half2*>(&wv);
  const float bval = bias ? __half2float(__ldg(bias + col)) : 0.0f;

#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m) {
      const uint4 av =
          __ldg(reinterpret_cast<const uint4*>(a + static_cast<size_t>(r) * 64) +
                l8);
      const half2* ah = reinterpret_cast<const half2*>(&av);
      half2 p = __hmul2(ah[0], wh[0]);
      p = __hfma2(ah[1], wh[1], p);
      p = __hfma2(ah[2], wh[2], p);
      p = __hfma2(ah[3], wh[3], p);
      const float2 pf = __half22float2(p);
      float s = pf.x + pf.y;
      s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
      s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
      s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
      if (l8 == 0) {
        onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
            c, static_cast<size_t>(r) * n + col, s, alpha, beta, bval);
      }
    }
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
// 4-stage circular cp.async.cg.16B pipeline with XOR-swizzled 128B rows (ZERO
// padding waste, ZERO bank conflicts) + ldmatrix.x4 bulk loads (4x fewer LDS!)
// + compile-time 4-stage unroll + running GMEM pointers + deterministic Split-K:
//   kBn=32, M<=8  (128T, 4x1 warps): 20 KiB SMEM, 0 k-merge syncs (fast tiny-N)
//   kBn=32, M>8   (256T, 4x2 warps): 24 KiB SMEM, kBIters=1 (halves MIO stall)
//   kBn=64        (256T, 4x2 warps): 36-40 KiB SMEM -> 4 CTAs/SM (32 warps/SM)
template <bool OutFp32, int kBn, int kMaxM = 16, bool SPLIT_K = false>
__global__ __launch_bounds__((kBn == 64 || kMaxM == 16) ? 256 : 128,
                             (kBn == 32 && kMaxM == 8) ? 6 : 4)
void fp16_tc_m16_sm80_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    void* __restrict__ c, const half* __restrict__ bias,
    float* __restrict__ partial, int m, int n, int k, int split_k, float alpha,
    float beta) {
  static_assert(kMaxM == 8 || kMaxM == 16);
  static_assert(kBn == 32 || kBn == 64);
  constexpr int kBk = 64;
  constexpr int kStages = 4;
  constexpr int kNWarps = 4;
  constexpr int kKWarps = (kBn == 64 || kMaxM == 16) ? 2 : 1;
  constexpr int kThreads = 128 * kKWarps;
  constexpr int kRowStep = kThreads / 8;
  constexpr int kWarpN = kBn / kNWarps;  // 8 (kBn=32) or 16 (kBn=64)
  constexpr int kNBlks = kWarpN / 8;     // 1 or 2

  __shared__ __align__(16) uint4 s_a[kStages][kMaxM * 8];
  __shared__ __align__(16) uint4 s_b[kStages][kBn * 8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int nw = warp & 3;
  const int kw = (kKWarps == 2) ? (warp >> 2) : 0;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int cta_n = static_cast<int>(blockIdx.x) * kBn;
  const int kz = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int m0 = static_cast<int>(blockIdx.z) * kMaxM;
  const int m_rem = m - m0;
  const int n_base = cta_n + nw * kWarpN;
  if (cta_n >= n || m_rem <= 0) return;

  const int total_kt = k / kBk;
  const int kt_per = SPLIT_K ? ((total_kt + split_k - 1) / split_k) : total_kt;
  const int kt_beg = SPLIT_K ? (kz * kt_per) : 0;
  const int kt_end = SPLIT_K ? min(total_kt, kt_beg + kt_per) : total_kt;
  const int num_k_tiles = kt_end - kt_beg;
  if (num_k_tiles <= 0) return;

  constexpr uint32_t kStageBytesA = sizeof(s_a[0]);
  constexpr uint32_t kStageBytesB = sizeof(s_b[0]);
  const int r_loc = tid >> 3;  // 0..15
  const int c8 = tid & 7;      // 0..7 (each = 8 halfs = 16B)
  const size_t k_beg_off = static_cast<size_t>(kt_beg) * kBk;

  const bool a_ok = (r_loc < kMaxM) && (r_loc < m_rem);
  const int a_sz = a_ok ? 16 : 0;
  const half* ga_ptr =
      a_ok ? (a + static_cast<size_t>(m0 + r_loc) * k + k_beg_off + c8 * 8) : a;
  const uint32_t sa_wr0 =
      (r_loc < kMaxM)
          ? onecat::sm80::smem_u32_addr(&s_a[0][r_loc * 8 + (c8 ^ (r_loc & 7))])
          : 0u;

  constexpr int kBIters = kBn / kRowStep;  // 2 (kBn=32) or 4 (kBn=64)
  const half* gb_ptr[kBIters];
  uint32_t sb_wr0[kBIters];
  int b_sz[kBIters];
#pragma unroll
  for (int bi = 0; bi < kBIters; ++bi) {
    const int br = bi * kRowStep + r_loc;
    const int brow = cta_n + br;
    const bool ok = (brow < n);
    b_sz[bi] = ok ? 16 : 0;
    gb_ptr[bi] =
        ok ? (b + static_cast<size_t>(brow) * k + k_beg_off + c8 * 8) : b;
    sb_wr0[bi] =
        onecat::sm80::smem_u32_addr(&s_b[0][br * 8 + (c8 ^ (br & 7))]);
  }

  // Precomputed ldmatrix.x4 SMEM read addresses at stage 0
  const int q4 = lane >> 3;
  const int r8 = lane & 7;
  const int k_c8_off = kw * 4;
  uint32_t b_ld0[kNBlks];
  uint32_t b_ld1[kNBlks];
#pragma unroll
  for (int nb = 0; nb < kNBlks; ++nb) {
    const int brow = nw * kWarpN + nb * 8 + r8;
    b_ld0[nb] = onecat::sm80::smem_u32_addr(
        &s_b[0][brow * 8 + ((q4 + k_c8_off) ^ (brow & 7))]);
    b_ld1[nb] = (kKWarps == 1)
                    ? onecat::sm80::smem_u32_addr(
                          &s_b[0][brow * 8 + ((q4 + 4) ^ (brow & 7))])
                    : 0u;
  }

  const int a_r16 = lane & 15;
  const int a_hi = lane >> 4;
  uint32_t a_ld[4];
  if constexpr (kMaxM == 8) {
    a_ld[0] = onecat::sm80::smem_u32_addr(&s_a[0][r8 * 8 + ((q4 + k_c8_off) ^ r8)]);
    a_ld[1] = (kKWarps == 1)
                  ? onecat::sm80::smem_u32_addr(&s_a[0][r8 * 8 + ((q4 + 4) ^ r8)])
                  : 0u;
    a_ld[2] = 0u;
    a_ld[3] = 0u;
  } else if constexpr (kKWarps == 2) {
    a_ld[0] = onecat::sm80::smem_u32_addr(
        &s_a[0][a_r16 * 8 + ((k_c8_off + a_hi) ^ (a_r16 & 7))]);
    a_ld[1] = onecat::sm80::smem_u32_addr(
        &s_a[0][a_r16 * 8 + ((k_c8_off + 2 + a_hi) ^ (a_r16 & 7))]);
    a_ld[2] = 0u;
    a_ld[3] = 0u;
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      a_ld[ks] = onecat::sm80::smem_u32_addr(
          &s_a[0][a_r16 * 8 + ((ks * 2 + a_hi) ^ (a_r16 & 7))]);
    }
  }

  auto issue_next = [&](uint32_t st_a_off, uint32_t st_b_off) {
    if (r_loc < kMaxM) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                   :
                   : "r"(sa_wr0 + st_a_off), "l"(ga_ptr), "r"(a_sz)
                   : "memory");
#endif
      ga_ptr += kBk;
    }
#pragma unroll
    for (int bi = 0; bi < kBIters; ++bi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :
                   : "r"(sb_wr0[bi] + st_b_off), "l"(gb_ptr[bi]), "r"(b_sz[bi])
                   : "memory");
#endif
      gb_ptr[bi] += kBk;
    }
    cp_async_commit();
  };

  float d[kNBlks][kMaxM > 8 ? 4 : 2];
#pragma unroll
  for (int nb = 0; nb < kNBlks; ++nb) {
    d[nb][0] = 0.0f;
    d[nb][1] = 0.0f;
    if constexpr (kMaxM > 8) {
      d[nb][2] = 0.0f;
      d[nb][3] = 0.0f;
    }
  }

  auto compute_stage = [&](uint32_t st_a_off, uint32_t st_b_off) {
    if constexpr (kKWarps == 2) {
      if constexpr (kMaxM == 8) {
        const uint4 qa01 = onecat::sm80::ldmatrix_x4<false>(a_ld[0] + st_a_off);
#pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          const uint4 qb01 =
              onecat::sm80::ldmatrix_x4<false>(b_ld0[nb] + st_b_off);
          float t2 = 0.f, t3 = 0.f;
          mma_m16n8k16_f16(d[nb][0], d[nb][1], t2, t3, qa01.x, 0u, qa01.y, 0u,
                           qb01.x, qb01.y);
          t2 = 0.f; t3 = 0.f;
          mma_m16n8k16_f16(d[nb][0], d[nb][1], t2, t3, qa01.z, 0u, qa01.w, 0u,
                           qb01.z, qb01.w);
        }
      } else {
        const uint4 qa0 = onecat::sm80::ldmatrix_x4<false>(a_ld[0] + st_a_off);
        const uint4 qa1 = onecat::sm80::ldmatrix_x4<false>(a_ld[1] + st_a_off);
#pragma unroll
        for (int nb = 0; nb < kNBlks; ++nb) {
          const uint4 qb01 =
              onecat::sm80::ldmatrix_x4<false>(b_ld0[nb] + st_b_off);
          mma_m16n8k16_f16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa0.x, qa0.y,
                           qa0.z, qa0.w, qb01.x, qb01.y);
          mma_m16n8k16_f16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa1.x, qa1.y,
                           qa1.z, qa1.w, qb01.z, qb01.w);
        }
      }
    } else if constexpr (kMaxM == 8) {
      const uint4 qa01 = onecat::sm80::ldmatrix_x4<false>(a_ld[0] + st_a_off);
      const uint4 qa23 = onecat::sm80::ldmatrix_x4<false>(a_ld[1] + st_a_off);
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const uint4 qb01 =
            onecat::sm80::ldmatrix_x4<false>(b_ld0[nb] + st_b_off);
        const uint4 qb23 =
            onecat::sm80::ldmatrix_x4<false>(b_ld1[nb] + st_b_off);
        float t2 = 0.f, t3 = 0.f;
        mma_m16n8k16_f16(d[nb][0], d[nb][1], t2, t3, qa01.x, 0u, qa01.y, 0u,
                         qb01.x, qb01.y);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_f16(d[nb][0], d[nb][1], t2, t3, qa01.z, 0u, qa01.w, 0u,
                         qb01.z, qb01.w);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_f16(d[nb][0], d[nb][1], t2, t3, qa23.x, 0u, qa23.y, 0u,
                         qb23.x, qb23.y);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_f16(d[nb][0], d[nb][1], t2, t3, qa23.z, 0u, qa23.w, 0u,
                         qb23.z, qb23.w);
      }
    } else {
      const uint4 qa0 = onecat::sm80::ldmatrix_x4<false>(a_ld[0] + st_a_off);
      const uint4 qa1 = onecat::sm80::ldmatrix_x4<false>(a_ld[1] + st_a_off);
      const uint4 qa2 = onecat::sm80::ldmatrix_x4<false>(a_ld[2] + st_a_off);
      const uint4 qa3 = onecat::sm80::ldmatrix_x4<false>(a_ld[3] + st_a_off);
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const uint4 qb01 =
            onecat::sm80::ldmatrix_x4<false>(b_ld0[nb] + st_b_off);
        const uint4 qb23 =
            onecat::sm80::ldmatrix_x4<false>(b_ld1[nb] + st_b_off);
        mma_m16n8k16_f16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa0.x, qa0.y,
                         qa0.z, qa0.w, qb01.x, qb01.y);
        mma_m16n8k16_f16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa1.x, qa1.y,
                         qa1.z, qa1.w, qb01.z, qb01.w);
        mma_m16n8k16_f16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa2.x, qa2.y,
                         qa2.z, qa2.w, qb23.x, qb23.y);
        mma_m16n8k16_f16(d[nb][0], d[nb][1], d[nb][2], d[nb][3], qa3.x, qa3.y,
                         qa3.z, qa3.w, qb23.z, qb23.w);
      }
    }
  };

  issue_next(0u, 0u);
  if (num_k_tiles > 1) issue_next(kStageBytesA, kStageBytesB);

  int kt = 0;
  const int main_end = num_k_tiles - 2;
  for (; kt + 4 <= main_end; kt += 4) {
    issue_next(2u * kStageBytesA, 2u * kStageBytesB);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(0u, 0u);

    issue_next(3u * kStageBytesA, 3u * kStageBytesB);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(kStageBytesA, kStageBytesB);

    issue_next(0u, 0u);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(2u * kStageBytesA, 2u * kStageBytesB);

    issue_next(kStageBytesA, kStageBytesB);
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(3u * kStageBytesA, 3u * kStageBytesB);
  }

  int stage = kt & 3;
  for (; kt < num_k_tiles; ++kt) {
    if (kt + 2 < num_k_tiles) {
      const uint32_t wr = static_cast<uint32_t>((stage + 2) & 3);
      issue_next(wr * kStageBytesA, wr * kStageBytesB);
      cp_async_wait<2>();
    } else if (kt + 1 < num_k_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute_stage(static_cast<uint32_t>(stage) * kStageBytesA,
                  static_cast<uint32_t>(stage) * kStageBytesB);
    stage = (stage + 1) & 3;
  }

  // Cross-K-warp reduction (kKWarps==2) reusing dead s_b[0] (4 KiB <= 8 KiB).
  if constexpr (kKWarps == 2) {
    __syncthreads();
    float* s_kred = reinterpret_cast<float*>(&s_b[0][0]);
    if (kw == 1) {
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int col_loc = nb * 8 + 2 * t;
        const int idx0 = (nw * kMaxM + g) * kWarpN + col_loc;
        *reinterpret_cast<float2*>(s_kred + idx0) =
            make_float2(d[nb][0], d[nb][1]);
        if constexpr (kMaxM > 8) {
          const int idx1 = (nw * kMaxM + g + 8) * kWarpN + col_loc;
          *reinterpret_cast<float2*>(s_kred + idx1) =
              make_float2(d[nb][2], d[nb][3]);
        }
      }
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int col_loc = nb * 8 + 2 * t;
        const int idx0 = (nw * kMaxM + g) * kWarpN + col_loc;
        const float2 v0 = *reinterpret_cast<const float2*>(s_kred + idx0);
        d[nb][0] += v0.x;
        d[nb][1] += v0.y;
        if constexpr (kMaxM > 8) {
          const int idx1 = (nw * kMaxM + g + 8) * kWarpN + col_loc;
          const float2 v1 = *reinterpret_cast<const float2*>(s_kred + idx1);
          d[nb][2] += v1.x;
          d[nb][3] += v1.y;
        }
      }
    }
  }

  if (n_base >= n && !SPLIT_K) return;
  const int r0 = m0 + g;
  const int r1 = r0 + 8;
  if constexpr (SPLIT_K) {
    // Tile-contiguous partial buffer: [tile_x][kz][kMaxM][kBn] — stays hot in L2!
    const size_t tile_stride = static_cast<size_t>(split_k) * kMaxM * kBn;
    const size_t sp_stride = static_cast<size_t>(kMaxM) * kBn;
    float* pbase = partial + static_cast<size_t>(blockIdx.x) * tile_stride +
                   static_cast<size_t>(kz) * sp_stride;
    if (kw == 0) {
#pragma unroll
      for (int nb = 0; nb < kNBlks; ++nb) {
        const int lc0 = nw * kWarpN + nb * 8 + 2 * t;
        if (r0 < m) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                       :
                       : "l"(pbase + static_cast<size_t>(r0) * kBn + lc0),
                         "f"(d[nb][0]), "f"(d[nb][1])
                       : "memory");
#endif
        }
        if constexpr (kMaxM > 8) {
          if (r1 < m) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                         :
                         : "l"(pbase + static_cast<size_t>(r1) * kBn + lc0),
                           "f"(d[nb][2]), "f"(d[nb][3])
                         : "memory");
#endif
          }
        }
      }
    }
    // Reuse s_a[0][0] (dead after the K-loop) as s_is_last so kBn=64, kMaxM=16
    // stays at exactly 40,960B (4 CTAs/SM = 432 CTAs/wave on A100!).
    int* s_is_last_ptr = reinterpret_cast<int*>(&s_a[0][0]);
    __syncthreads();
    if (tid == 0) {
      unsigned int* cnt_ptr = &g_fp16_tc_splitk_cnt[blockIdx.x * 32u];
      unsigned int prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                   : "=r"(prev)
                   : "l"(cnt_ptr)
                   : "memory");
#else
      prev = atomicAdd(cnt_ptr, 1u);
#endif
      const bool last = (prev == static_cast<unsigned>(split_k - 1));
      if (last) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.global.cg.u32 [%0], %1;"
                     :
                     : "l"(cnt_ptr), "r"(0u)
                     : "memory");
#else
        *cnt_ptr = 0u;
#endif
      }
      *s_is_last_ptr = last ? 1 : 0;
    }
    __syncthreads();
    if (!(*s_is_last_ptr)) return;

    const float* tile_part =
        partial + static_cast<size_t>(blockIdx.x) * tile_stride;
    constexpr int kBnShift = (kBn == 64) ? 6 : 5;
    const int total_pairs = (m * kBn) >> 1;
    for (int p = tid; p < total_pairs; p += kThreads) {
      const int elem = p << 1;
      const int rr = elem >> kBnShift;
      const int lc = elem & (kBn - 1);
      const int col = cta_n + lc;
      if (col < n) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int sp = 0; sp < split_k; ++sp) {
          float pv0 = 0.0f, pv1 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];"
                       : "=f"(pv0), "=f"(pv1)
                       : "l"(tile_part + static_cast<size_t>(sp) * sp_stride +
                             elem));
#endif
          s0 += pv0;
          s1 += pv1;
        }
        const size_t row_off = static_cast<size_t>(rr) * n + col;
        const float b0 = bias ? __half2float(__ldg(bias + col)) : 0.0f;
        onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(c, row_off, s0,
                                                            alpha, beta, b0);
        if (col + 1 < n) {
          const float b1 = bias ? __half2float(__ldg(bias + col + 1)) : 0.0f;
          onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
              c, row_off + 1, s1, alpha, beta, b1);
        }
      }
    }
  } else if (kw == 0) {

#pragma unroll
  for (int nb = 0; nb < kNBlks; ++nb) {
    const int c0 = n_base + nb * 8 + 2 * t;
    const int c1 = c0 + 1;
    const float b0_val =
        (bias && c0 < n) ? __half2float(__ldg(bias + c0)) : 0.0f;
    const float b1_val =
        (bias && c1 < n) ? __half2float(__ldg(bias + c1)) : 0.0f;
    if (r0 < m) {
      if (c0 < n) {
        onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
            c, static_cast<size_t>(r0) * n + c0, d[nb][0], alpha, beta, b0_val);
      }
      if (c1 < n) {
        onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
            c, static_cast<size_t>(r0) * n + c1, d[nb][1], alpha, beta, b1_val);
      }
    }
    if constexpr (kMaxM > 8) {
      if (r1 < m) {
        if (c0 < n) {
          onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
              c, static_cast<size_t>(r1) * n + c0, d[nb][2], alpha, beta,
              b0_val);
        }
        if (c1 < n) {
          onecat::sm70::fp16_detail::write_gemv_elem<OutFp32>(
              c, static_cast<size_t>(r1) * n + c1, d[nb][3], alpha, beta,
              b1_val);
        }
      }
    }
  }
  }
}

template <bool OutFp32>
OnecatStatus dispatch_fp16_decode_sm80(const half* a, const half* b, void* c,
                                       const half* bias, int m, int n, int k,
                                       float alpha, float beta,
                                       void* workspace, size_t workspace_bytes,
                                       cudaStream_t cu_stream) {
  // M = 5..32: wave-aligned kBn=32 (or kBn=64 for N>=20480) 4-stage cp.async +
  // ldmatrix.x4 TC with fused zero-launch deterministic Split-K reduction when
  // n_tiles < half-wave, and grid.z = ceil(m/16) for M=17..32 small-N.
  if (m >= 5 && m <= 32 && (k % 64) == 0 && n >= 256 && k >= 256 &&
      ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u)) {
    // kBn=64 halves MIO/barrier overhead vs kBn=32 (81% vs 66% DRAM roof on
    // A100!). Use kBn=64 for wide N>=20480 at M<=16, and for deep K>=4096
    // (N>=2048) at M<=8 where s_a(4K)+s_b(32K) guarantees 4 CTAs/SM (432/wave).
    const bool use_bn64 =
        (m <= 16) && ((n >= 20480) || (m <= 8 && n >= 2048 && k >= 2560));
    const int bn = use_bn64 ? 64 : 32;
    const int n_tiles = ceil_div(n, bn);
    const int m_tiles = (m <= 16) ? 1 : ceil_div(m, 16);
    const int total_kt = k / 64;
    const int wave_ctas = (use_bn64 || m > 8) ? 432 : 864;
    const int k_max_m = (m <= 8) ? 8 : 16;
    int sk = 1;
    if (m <= 16 && n_tiles <= 1024 && n_tiles < (wave_ctas / 2) &&
        total_kt >= 16 && workspace != nullptr) {
      const int max_sk_cap = use_bn64 ? 12 : 8;
      const int max_sk = total_kt / 4;
      const int want_sk = wave_ctas / n_tiles;
      sk = (want_sk > max_sk_cap) ? max_sk_cap : want_sk;
      if (sk > max_sk) sk = max_sk;
      if (sk >= 2) {
        // Exact active split count so every launched CTA has num_k_tiles >= 1
        // and reaches the fused Split-K arrival counter.
        const int kt_per = ceil_div(total_kt, sk);
        sk = ceil_div(total_kt, kt_per);
      }
      if (sk < 2) sk = 1;
      const size_t need =
          static_cast<size_t>(n_tiles) * sk * k_max_m * bn * sizeof(float);
      if (workspace_bytes < need) sk = 1;
    }
    auto launch_tc = [&]<int kBn, int kMaxM, bool SK>() -> OnecatStatus {
      auto* kfn = fp16_tc_m16_sm80_kernel<OutFp32, kBn, kMaxM, SK>;
      static bool carved = [&]() {
        cudaFuncSetAttribute(
            kfn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
      }();
      (void)carved;
      const dim3 g(static_cast<unsigned>(ceil_div(n, kBn)),
                   static_cast<unsigned>(SK ? sk : 1),
                   static_cast<unsigned>(m_tiles));
      constexpr int kLaunchThreads = (kBn == 64 || kMaxM == 16) ? 256 : 128;
      auto* part = SK ? static_cast<float*>(workspace) : nullptr;
      kfn<<<g, kLaunchThreads, 0, cu_stream>>>(a, b, c, bias, part, m, n, k,
                                               SK ? sk : 1, alpha, beta);
      return check_kernel_launch("fp16_tc_m16_sm80_kernel");
    };
    if (use_bn64) {
      if (sk >= 2) {
        return (m <= 8) ? launch_tc.template operator()<64, 8, true>()
                        : launch_tc.template operator()<64, 16, true>();
      }
      return (m <= 8) ? launch_tc.template operator()<64, 8, false>()
                      : launch_tc.template operator()<64, 16, false>();
    }
    if (sk >= 2) {
      return (m <= 8) ? launch_tc.template operator()<32, 8, true>()
                      : launch_tc.template operator()<32, 16, true>();
    }
    return (m <= 8) ? launch_tc.template operator()<32, 8, false>()
                    : launch_tc.template operator()<32, 16, false>();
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
  if (k == 64 && n >= 512) {
    const unsigned blocks = static_cast<unsigned>(ceil_div(n, 16));
    if (m == 1) {
      fp16_gemv_k64_sm80_kernel<1, OutFp32><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, alpha, beta);
    } else if (m <= 2) {
      fp16_gemv_k64_sm80_kernel<2, OutFp32><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, alpha, beta);
    } else if (m <= 4) {
      fp16_gemv_k64_sm80_kernel<4, OutFp32><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, alpha, beta);
    } else {
      fp16_gemv_k64_sm80_kernel<8, OutFp32><<<blocks, 128, 0, cu_stream>>>(
          a, b, c, bias, m, n, alpha, beta);
    }
    return check_kernel_launch("fp16_gemv_k64_sm80_kernel");
  }
  if (n < 1024 && k >= 1024) {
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

OnecatStatus try_launch_fp16_strided_batched_decode(
    const OnecatGemmFp16StridedBatchedDesc* /*desc*/,
    cudaStream_t /*cu_stream*/, bool* handled) {
  if (handled != nullptr) *handled = false;
  return ONECAT_OK;
}

OnecatStatus try_launch_fp16_decode(OnecatSession sess,
                                    const OnecatGemmFp16Desc* desc,
                                    cudaStream_t cu_stream, bool* handled) {
  if (handled) *handled = false;
  // M = 1..4 : coalesced half2 GEMV (1,550+ GB/s cold-L2 on A100)
  // M = 5..16: wave-aligned 4-stage cp.async + ldmatrix.x4 TC + Split-K
  // M = 17..32 (small-N/K where cuBLAS launches <=32 CTAs): 128-CTA grid.z TC!
  if (!desc || desc->m <= 0 || desc->m > 32 || desc->n <= 0 || desc->k <= 0 ||
      (desc->k % 8) != 0 ||
      ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) == false ||
      ((reinterpret_cast<uintptr_t>(desc->b) & 15u) == 0u) == false) {
    return ONECAT_OK;
  }
  if (desc->m > 16 &&
      (desc->n < 1024 || desc->n > 4096 || desc->k < 512 || desc->k > 2048 ||
       (desc->k % 64) != 0)) {
    return ONECAT_OK;
  }
  if (desc->m >= 9 && desc->m <= 16 &&
      (desc->n < 256 || desc->k < 256 || (desc->k % 64) != 0)) {
    return ONECAT_OK;
  }
  size_t ws_bytes = 0;
  void* ws = (sess != nullptr) ? onecat::detail::unwrap_cublas_ws(sess, &ws_bytes)
                               : nullptr;
  const auto* a = static_cast<const half*>(desc->a);
  const auto* b = static_cast<const half*>(desc->b);
  const auto* bias = static_cast<const half*>(desc->bias);
  OnecatStatus st =
      desc->out_fp32
          ? dispatch_fp16_decode_sm80<true>(a, b, desc->c, bias, desc->m,
                                            desc->n, desc->k, desc->alpha,
                                            desc->beta, ws, ws_bytes, cu_stream)
          : dispatch_fp16_decode_sm80<false>(
                a, b, desc->c, bias, desc->m, desc->n, desc->k, desc->alpha,
                desc->beta, ws, ws_bytes, cu_stream);
  if (handled) *handled = true;
  return st;
}

OnecatStatus launch_fp16_row_invariant(const OnecatGemmFp16Desc* /*desc*/,
                                       cudaStream_t /*cu_stream*/) {
  onecat::detail::set_last_error(
      "onecat_gemm_fp16: row_invariant has no route on this device");
  return ONECAT_ERR_UNSUPPORTED;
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
          nullptr, 0, cu_stream);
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
                     desc->m, desc->n, desc->k, alpha, desc->beta, nullptr, 0,
                     cu_stream)
               : dispatch_fp16_decode_sm80<false>(
                     static_cast<const half*>(desc->a),
                     static_cast<const half*>(desc->w_packed), desc->c, nullptr,
                     desc->m, desc->n, desc->k, alpha, desc->beta, nullptr, 0,
                     cu_stream);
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
                    desc->k, alpha, 0.0f, nullptr, 0, cu_stream)
              : dispatch_fp16_decode_sm80<false>(
                    a_sel, w_sub, desc->outputs[i], nullptr, desc->m, n_sub,
                    desc->k, alpha, 0.0f, nullptr, 0, cu_stream);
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

// Not made for this architecture: short steps run on the GEMMs of longer ones.
OnecatStatus onecat_gemm_fp16_rows(const OnecatGemmFp16RowsDesc* desc,
                                   OnecatStream stream) {
  (void)desc;
  (void)stream;
  return ONECAT_ERR_UNSUPPORTED;
}

// Not made for this architecture: the caller multiplies one weight after the other.
OnecatStatus onecat_gemm_fp16_stack(const OnecatGemmFp16StackDesc* desc,
                                    OnecatStream stream) {
  (void)desc;
  (void)stream;
  return ONECAT_ERR_UNSUPPORTED;
}

}  // extern "C"

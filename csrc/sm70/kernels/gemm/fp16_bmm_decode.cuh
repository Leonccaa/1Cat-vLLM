// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.0.0 — L2 SM70 Batched Tiny-N & Strided-Batched FP16 HMMA884 Decode Kernels.
// Included from fp16_hmma_decode.cu.

#include "fp16_gemm_common.cuh"

namespace {

// Volta HMMA884 TensorCore tiny-N batched decode kernel (M=9..256, N<=64, N%8==0,
// K%512==0, e.g. GDN in_proj_ba N=24, K=5120, M=20/40). Splits K across both
// 32 intra-CTA warp-quads and `gridDim.z` CTAs (75 CTAs on 80 SMs at C=8!),
// using dual HMMA accumulators and per-session scratch for deterministic last-CTA
// reduction (zero process-global BSS contention across concurrent Mini-PD sessions,
// lmem == 0!).
template <bool OutFp32>
__global__ __launch_bounds__(256, 4) void fp16_hmma_tiny_n_sm70_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    const half* __restrict__ bias, void* __restrict__ c,
    float* __restrict__ splitk_partial, unsigned int* __restrict__ splitk_done,
    int m, int n, int k, float alpha, float beta) {
  __shared__ float s_out[8][64];
  __shared__ bool s_is_last;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int kz = static_cast<int>(blockIdx.z);
  const int split_k = static_cast<int>(gridDim.z);
  const int split = (kz << 5) | (warp << 2) | quad;  // 0 .. 32*split_k - 1

  const int n_tile = static_cast<int>(blockIdx.x) * 8;
  const int m_tile = static_cast<int>(blockIdx.y) * 8;
  const int col = n_tile + r;
  const int row = m_tile + r;
  const int groups = k >> 4;
  const int total_splits = split_k << 5;
  const int per_split = groups / total_splits;
  const int g_begin = split * per_split;
  const int g_end = g_begin + per_split;

  const half* b_row = b + static_cast<size_t>(col) * k;
  const half* a_row = (row < m) ? (a + static_cast<size_t>(row) * k) : nullptr;

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

#pragma unroll 2
  for (int g = g_begin; g < g_end; ++g) {
    const uint4 blo = __ldg(reinterpret_cast<const uint4*>(b_row + g * 16));
    const uint4 bhi = __ldg(reinterpret_cast<const uint4*>(b_row + g * 16 + 8));
    uint4 alo = make_uint4(0u, 0u, 0u, 0u);
    uint4 ahi = make_uint4(0u, 0u, 0u, 0u);
    if (a_row != nullptr) {
      alo = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16));
      ahi = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16 + 8));
    }
    fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, alo.x, alo.y, blo.x,
                       blo.y);
    fp16_mma_m8n8k4_rc(d0, d1, d2, d3, d4, d5, d6, d7, alo.z, alo.w, blo.z,
                       blo.w);
    fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, ahi.x, ahi.y, bhi.x,
                       bhi.y);
    fp16_mma_m8n8k4_rc(d0, d1, d2, d3, d4, d5, d6, d7, ahi.z, ahi.w, bhi.z,
                       bhi.w);
  }
  c0 += d0;
  c1 += d1;
  c2 += d2;
  c3 += d3;
  c4 += d4;
  c5 += d5;
  c6 += d6;
  c7 += d7;

  // Reduce 4 quad splits inside each warp into quad == 0.
  auto reduce4 = [&](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  c0 = reduce4(c0);
  c1 = reduce4(c1);
  c2 = reduce4(c2);
  c3 = reduce4(c3);
  c4 = reduce4(c4);
  c5 = reduce4(c5);
  c6 = reduce4(c6);
  c7 = reduce4(c7);

  if (quad == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    s_out[warp][r_e * 8 + col0 + 0] = c0;
    s_out[warp][r_e * 8 + col0 + 1] = c1;
    s_out[warp][r_o * 8 + col0 + 0] = c2;
    s_out[warp][r_o * 8 + col0 + 1] = c3;
    s_out[warp][r_e * 8 + col0 + 4] = c4;
    s_out[warp][r_e * 8 + col0 + 5] = c5;
    s_out[warp][r_o * 8 + col0 + 4] = c6;
    s_out[warp][r_o * 8 + col0 + 5] = c7;
  }
  __syncthreads();

  if (split_k == 1) {
    if (tid < 64) {
      const int rr = m_tile + (tid >> 3);
      const int cc = n_tile + (tid & 7);
      if (rr < m && cc < n) {
        const float tot =
            ((s_out[0][tid] + s_out[1][tid]) +
             (s_out[2][tid] + s_out[3][tid])) +
            ((s_out[4][tid] + s_out[5][tid]) +
             (s_out[6][tid] + s_out[7][tid]));
        const float bval =
            (bias != nullptr) ? __half2float(__ldg(bias + cc)) : 0.0f;
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(rr) * n + cc, tot,
                                 alpha, beta, bval);
      }
    }
    return;
  }

  const int tile_id =
      static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
      static_cast<int>(blockIdx.x);
  if (tid < 64) {
    const float tot =
        ((s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])) +
        ((s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]));
    splitk_partial[(tile_id * 8 + kz) * 64 + tid] = tot;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned int prev = atomicAdd(&splitk_done[tile_id], 1u);
    s_is_last = (prev == static_cast<unsigned int>(split_k - 1));
    if (s_is_last) {
      splitk_done[tile_id] = 0u;
    }
  }
  __syncthreads();
  if (s_is_last && tid < 64) {
    const int rr = m_tile + (tid >> 3);
    const int cc = n_tile + (tid & 7);
    if (rr < m && cc < n) {
      float acc = 0.0f;
      for (int s = 0; s < split_k; ++s) {
        acc += __ldcg(&splitk_partial[(tile_id * 8 + s) * 64 + tid]);
      }
      const float bval =
          (bias != nullptr) ? __half2float(__ldg(bias + cc)) : 0.0f;
      write_gemv_elem<OutFp32>(c, static_cast<size_t>(rr) * n + cc, acc, alpha,
                               beta, bval);
    }
  }
}

}  // namespace

namespace onecat::sm70::fp16_detail {

// Zero-SMEM, Zero-Barrier SM70 HMMA884 Strided-Batched FP16 GEMM (M<=16, N%32==0, K<=256):
// Accelerates MLA absorbed w_uk (B=16, N=512, K=128) at 256 CTAs (<=62 regs, lmem==0B).
template <int RowTiles>
__global__ __launch_bounds__(128, 8) void bmm_fp16_tn_bn32_kfull_kernel(
    const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
    int m, int n, int k, int lda, int ldb, int ldc, int64_t stride_a,
    int64_t stride_b, int64_t stride_c) {
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_base = static_cast<int>(blockIdx.x) * 32 + warp * 8;
  if (n_base >= n) return;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const half* Ab = A + static_cast<int64_t>(b) * stride_a;
  const half* Bb = B + static_cast<int64_t>(b) * stride_b;
  half* Cb = C + static_cast<int64_t>(b) * stride_c;

  const half* a0 =
      (local_row < m) ? (Ab + static_cast<size_t>(local_row) * lda) : nullptr;
  const half* a1 = (RowTiles == 2 && local_row + 8 < m)
                       ? (Ab + static_cast<size_t>(local_row + 8) * lda)
                       : nullptr;
  const half* b_row = Bb + static_cast<size_t>(n_base + local_row) * ldb;

  MmaAcc8 acc0, acc1;
  acc0.zero();
  acc1.zero();

  for (int kk = qp * 8; kk < k; kk += 32) {
    const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(b_row + kk));
    uint4 av0 = make_uint4(0u, 0u, 0u, 0u);
    if (a0 != nullptr) av0 = __ldg(reinterpret_cast<const uint4*>(a0 + kk));
    acc0.mma(av0.x, av0.y, bv.x, bv.y);
    acc0.mma(av0.z, av0.w, bv.z, bv.w);
    if constexpr (RowTiles == 2) {
      uint4 av1 = make_uint4(0u, 0u, 0u, 0u);
      if (a1 != nullptr) av1 = __ldg(reinterpret_cast<const uint4*>(a1 + kk));
      acc1.mma(av1.x, av1.y, bv.x, bv.y);
      acc1.mma(av1.z, av1.w, bv.z, bv.w);
    }
  }
  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  auto store_tile = [&](MmaAcc8& acc, int r_off) {
    acc.v0 = red4(acc.v0); acc.v1 = red4(acc.v1);
    acc.v2 = red4(acc.v2); acc.v3 = red4(acc.v3);
    acc.v4 = red4(acc.v4); acc.v5 = red4(acc.v5);
    acc.v6 = red4(acc.v6); acc.v7 = red4(acc.v7);
    if (qp == 0) {
      const int r0 = r_off + (((lane & 16) ? 4 : 0) | (lane & 1));
      const int r2 = r0 | 2;
      const int c0 = (lane & 2);
      if (r0 < m) {
        Cb[static_cast<size_t>(r0) * ldc + n_base + c0 + 0] = __float2half_rn(acc.v0);
        Cb[static_cast<size_t>(r0) * ldc + n_base + c0 + 1] = __float2half_rn(acc.v1);
        Cb[static_cast<size_t>(r0) * ldc + n_base + c0 + 4] = __float2half_rn(acc.v4);
        Cb[static_cast<size_t>(r0) * ldc + n_base + c0 + 5] = __float2half_rn(acc.v5);
      }
      if (r2 < m) {
        Cb[static_cast<size_t>(r2) * ldc + n_base + c0 + 0] = __float2half_rn(acc.v2);
        Cb[static_cast<size_t>(r2) * ldc + n_base + c0 + 1] = __float2half_rn(acc.v3);
        Cb[static_cast<size_t>(r2) * ldc + n_base + c0 + 4] = __float2half_rn(acc.v6);
        Cb[static_cast<size_t>(r2) * ldc + n_base + c0 + 5] = __float2half_rn(acc.v7);
      }
    }
  };
  store_tile(acc0, 0);
  if constexpr (RowTiles == 2) store_tile(acc1, 8);
}

// 4-Warp Split-K SM70 HMMA884 Strided-Batched FP16 GEMM (M<=16, N%8==0, K>=256):
// Accelerates MLA absorbed w_uv (B=16, N=128, K=512) at 256 CTAs (<=64 regs, lmem==0B).
template <int RowTiles>
__global__ __launch_bounds__(128, 8) void bmm_fp16_tn_bn8_ks4_kernel(
    const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
    int m, int n, int k, int lda, int ldb, int ldc, int64_t stride_a,
    int64_t stride_b, int64_t stride_c) {
  __shared__ float smem[4][RowTiles * 8][9];
  const int b = static_cast<int>(blockIdx.y);
  const int n_base = static_cast<int>(blockIdx.x) * 8;
  if (n_base >= n) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const half* Ab = A + static_cast<int64_t>(b) * stride_a;
  const half* Bb = B + static_cast<int64_t>(b) * stride_b;
  half* Cb = C + static_cast<int64_t>(b) * stride_c;

  const half* a0 =
      (local_row < m) ? (Ab + static_cast<size_t>(local_row) * lda) : nullptr;
  const half* a1 = (RowTiles == 2 && local_row + 8 < m)
                       ? (Ab + static_cast<size_t>(local_row + 8) * lda)
                       : nullptr;
  const half* b_row = Bb + static_cast<size_t>(n_base + local_row) * ldb;

  MmaAcc8 acc0, acc1;
  acc0.zero();
  acc1.zero();
  for (int kk = (warp * 4 + qp) * 8; kk < k; kk += 128) {
    const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(b_row + kk));
    uint4 av0 = make_uint4(0u, 0u, 0u, 0u);
    if (a0 != nullptr) av0 = __ldg(reinterpret_cast<const uint4*>(a0 + kk));
    acc0.mma(av0.x, av0.y, bv.x, bv.y);
    acc0.mma(av0.z, av0.w, bv.z, bv.w);
    if constexpr (RowTiles == 2) {
      uint4 av1 = make_uint4(0u, 0u, 0u, 0u);
      if (a1 != nullptr) av1 = __ldg(reinterpret_cast<const uint4*>(a1 + kk));
      acc1.mma(av1.x, av1.y, bv.x, bv.y);
      acc1.mma(av1.z, av1.w, bv.z, bv.w);
    }
  }
  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  auto stash = [&](MmaAcc8& acc, int r_off) {
    acc.v0 = red4(acc.v0); acc.v1 = red4(acc.v1);
    acc.v2 = red4(acc.v2); acc.v3 = red4(acc.v3);
    acc.v4 = red4(acc.v4); acc.v5 = red4(acc.v5);
    acc.v6 = red4(acc.v6); acc.v7 = red4(acc.v7);
    if (qp == 0) {
      const int r0 = r_off + (((lane & 16) ? 4 : 0) | (lane & 1));
      const int r2 = r0 | 2;
      const int c0 = (lane & 2);
      smem[warp][r0][c0 + 0] = acc.v0; smem[warp][r0][c0 + 1] = acc.v1;
      smem[warp][r0][c0 + 4] = acc.v4; smem[warp][r0][c0 + 5] = acc.v5;
      smem[warp][r2][c0 + 0] = acc.v2; smem[warp][r2][c0 + 1] = acc.v3;
      smem[warp][r2][c0 + 4] = acc.v6; smem[warp][r2][c0 + 5] = acc.v7;
    }
  };
  stash(acc0, 0);
  if constexpr (RowTiles == 2) stash(acc1, 8);
  __syncthreads();
  constexpr int kE = RowTiles * 64;
  if (tid < kE) {
    const int r = tid >> 3;
    const int c = tid & 7;
    if (r < m) {
      Cb[static_cast<size_t>(r) * ldc + n_base + c] = __float2half_rn(
          (smem[0][r][c] + smem[1][r][c]) + (smem[2][r][c] + smem[3][r][c]));
    }
  }
}

}  // namespace onecat::sm70::fp16_detail

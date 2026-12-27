// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Multi-M (M=9..64) Fused Register-Dequant FP8 TC GEMM
// & Coalesced 16B-Vectorized FP8-QPN8 -> FP16 Slice Dequantizer.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

#include "kernels/common/sm80_mma.cuh"

#include <cstdint>

namespace onecat::sm80::fp8_tc_detail {

using onecat::sm80::ceil_div;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::fp8x4_to_h2x2_unscaled;
using onecat::sm80::mma_m16n8k16_f16;

// ============================================================================
// Ampere m16n8k16 + cp.async Fused Register-Dequant FP8 GEMM (M = 9..64)
// Tile: BM = kMTiles * 16 (16 / 32 / 64), BN = 32 (4 warps x 8 cols), BK = 64.
// Single weight pass across all kMTiles (up to 4x weight reuse at M=64!) with
// ONLY 4*kMTiles (<= 16) FP32 acc regs -> <= 96 regs, lmem == 0B!
// Eliminates the M=17..64 HBM dequant round-trip cliff (4x faster!).
// ============================================================================
template <int kMTiles, bool SplitK, bool PER_CHAN>
__global__ __launch_bounds__(128, (kMTiles == 4) ? 4 : 6)
void fp8_ampere_tc_mt_sm80_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_packed,
    const float* __restrict__ scales, const half* __restrict__ bias,
    void* __restrict__ out, int32_t m, int32_t n, int32_t k, int32_t block_n,
    int32_t block_k, int32_t num_splits) {
  constexpr int kBm = kMTiles * 16;
  constexpr int kBk = 64;
  constexpr int kStride = kBk + 8;  // 72 halves = 144B (bank-conflict-free)
  __shared__ __align__(16) half s_a[2][kBm * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n_tile_base = static_cast<int>(blockIdx.x) * 4 + warp;
  const int n_col_base = n_tile_base << 3;
  const bool warp_active = (n_col_base < n);

  const int k_tiles_total = k >> 6;
  const int split_id = SplitK ? static_cast<int>(blockIdx.y) : 0;
  const int kt_per_split = ceil_div(k_tiles_total, num_splits);
  const int kt_begin = split_id * kt_per_split;
  const int kt_end = min(k_tiles_total, kt_begin + kt_per_split);
  if (kt_begin >= kt_end) return;

  const int k_blocks_total = PER_CHAN ? 1 : ceil_div(k, block_k);
  const int safe_n_col = warp_active ? n_col_base : 0;
  const int scale_n_idx = PER_CHAN ? 0 : (safe_n_col / block_n);
  const float* s_row = scales + static_cast<size_t>(scale_n_idx) * k_blocks_total;
  const uint4* w_tile_base =
      w_packed + static_cast<size_t>(warp_active ? n_tile_base : 0) * k_tiles_total * 32;

  float acc[kMTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
  }

  auto load_a_stage = [&](int kt, int stage) {
    constexpr int kTotalVecs = kBm * (kBk / 8);  // kMTiles * 128
#pragma unroll
    for (int v = tid; v < kTotalVecs; v += 128) {
      const int row = v >> 3;
      const int col8 = (v & 7) << 3;
      const bool ok = (row < m);
      cp_async16_cg_zfill(
          &s_a[stage][row * kStride + col8],
          ok ? (a + static_cast<size_t>(row) * k + (kt << 6) + col8) : a, ok);
    }
    cp_async_commit();
  };

  load_a_stage(kt_begin, 0);
  const bool bk_is_64_or_more = (block_k >= 64);

  for (int kt = kt_begin; kt < kt_end; ++kt) {
    const int cur = (kt - kt_begin) & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < kt_end) {
      load_a_stage(kt + 1, nxt);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const uint4 wv = __ldcs(w_tile_base + static_cast<size_t>(kt) * 32 + lane);
    const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};

    if constexpr (PER_CHAN) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int ks = s * 16;
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(wq[s], b0, b1);
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int r0 = mi * 16 + g;
          const int r1 = r0 + 8;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0 * kStride + ks + t * 2]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1 * kStride + ks + t * 2]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0 * kStride + ks + t * 2 + 8]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1 * kStride + ks + t * 2 + 8]);
          mma_m16n8k16_f16(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3],
                           a0, a1, a2, a3, b0, b1);
        }
      }
    } else if (bk_is_64_or_more) {
      float p[kMTiles][4];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        p[mi][0] = 0.0f; p[mi][1] = 0.0f; p[mi][2] = 0.0f; p[mi][3] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int ks = s * 16;
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(wq[s], b0, b1);
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int r0 = mi * 16 + g;
          const int r1 = r0 + 8;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0 * kStride + ks + t * 2]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1 * kStride + ks + t * 2]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0 * kStride + ks + t * 2 + 8]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1 * kStride + ks + t * 2 + 8]);
          mma_m16n8k16_f16(p[mi][0], p[mi][1], p[mi][2], p[mi][3],
                           a0, a1, a2, a3, b0, b1);
        }
      }
      const int kb = (kt << 6) / block_k;
      const float sc = __ldg(s_row + kb) * 256.0f;
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        acc[mi][0] = fmaf(p[mi][0], sc, acc[mi][0]);
        acc[mi][1] = fmaf(p[mi][1], sc, acc[mi][1]);
        acc[mi][2] = fmaf(p[mi][2], sc, acc[mi][2]);
        acc[mi][3] = fmaf(p[mi][3], sc, acc[mi][3]);
      }
    } else {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        float p[kMTiles][4];
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          p[mi][0] = 0.0f; p[mi][1] = 0.0f; p[mi][2] = 0.0f; p[mi][3] = 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int s = sub * 2 + u;
          const int ks = s * 16;
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(wq[s], b0, b1);
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            const int r0 = mi * 16 + g;
            const int r1 = r0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0 * kStride + ks + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1 * kStride + ks + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0 * kStride + ks + t * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1 * kStride + ks + t * 2 + 8]);
            mma_m16n8k16_f16(p[mi][0], p[mi][1], p[mi][2], p[mi][3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
        const int kb = ((kt << 6) + sub * 32) / block_k;
        const float sc = __ldg(s_row + kb) * 256.0f;
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          acc[mi][0] = fmaf(p[mi][0], sc, acc[mi][0]);
          acc[mi][1] = fmaf(p[mi][1], sc, acc[mi][1]);
          acc[mi][2] = fmaf(p[mi][2], sc, acc[mi][2]);
          acc[mi][3] = fmaf(p[mi][3], sc, acc[mi][3]);
        }
      }
    }
    __syncthreads();
  }

  if (!warp_active) return;
  const int c0 = n_col_base + 2 * t;
  const int c1 = c0 + 1;
  if constexpr (PER_CHAN) {
    const float sc0 = __ldg(scales + c0) * 256.0f;
    const float sc1 = __ldg(scales + c1) * 256.0f;
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      acc[mi][0] *= sc0; acc[mi][1] *= sc1;
      acc[mi][2] *= sc0; acc[mi][3] *= sc1;
    }
  }
  if constexpr (SplitK) {
    float* dst = static_cast<float*>(out) +
                 static_cast<size_t>(split_id) * m * n;
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int r0 = mi * 16 + g;
      const int r1 = r0 + 8;
      if (r0 < m) {
        dst[static_cast<size_t>(r0) * n + c0] = acc[mi][0];
        dst[static_cast<size_t>(r0) * n + c1] = acc[mi][1];
      }
      if (r1 < m) {
        dst[static_cast<size_t>(r1) * n + c0] = acc[mi][2];
        dst[static_cast<size_t>(r1) * n + c1] = acc[mi][3];
      }
    }
  } else {
    half* dst = static_cast<half*>(out);
    const float b0 = bias ? __half2float(__ldg(bias + c0)) : 0.0f;
    const float b1 = bias ? __half2float(__ldg(bias + c1)) : 0.0f;
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int r0 = mi * 16 + g;
      const int r1 = r0 + 8;
      if (r0 < m) {
        *reinterpret_cast<half2*>(dst + static_cast<size_t>(r0) * n + c0) =
            __floats2half2_rn(acc[mi][0] + b0, acc[mi][1] + b1);
      }
      if (r1 < m) {
        *reinterpret_cast<half2*>(dst + static_cast<size_t>(r1) * n + c0) =
            __floats2half2_rn(acc[mi][2] + b0, acc[mi][3] + b1);
      }
    }
  }
}

// ============================================================================
// Coalesced 16B-Vectorized Ampere-Prepacked FP8 -> FP16 Slice Dequantizer
// Each warp stages its 8x64 FP16 tile in 1 KiB SMEM (8 KiB/CTA for 8 warps),
// then writes 8 rows x 8 uint4s = 64 coalesced 16B HBM stores (2 uint4/lane).
// ============================================================================
__global__ __launch_bounds__(256, 4) void fp8_prepacked_dequant_vec16_sm80_kernel(
    const uint4* __restrict__ w_packed, const float* __restrict__ scales,
    half* __restrict__ dst_fp16, int32_t n_off, int32_t n_slice, int32_t k,
    int32_t block_n, int32_t block_k) {
  __shared__ __align__(16) half s_tile[8][8][64];

  const int32_t k_tiles = k >> 6;
  const int32_t n_tiles_slice = n_slice >> 3;
  const int32_t n_tile_off = n_off >> 3;
  const int64_t total_tiles = static_cast<int64_t>(n_tiles_slice) * k_tiles;

  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int64_t tile_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (tile_idx >= total_tiles) return;

  const int32_t kt = static_cast<int32_t>(tile_idx % k_tiles);
  const int32_t nt_local = static_cast<int32_t>(tile_idx / k_tiles);
  const int32_t nt = n_tile_off + nt_local;

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col_global = n_off + (nt_local << 3) + g;
  const int32_t k_base = kt << 6;

  const uint4 wv = __ldcs(
      w_packed + (static_cast<size_t>(nt) * k_tiles + kt) * 32 + lane);
  const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};
  const int32_t k_blocks = ceil_div(k, block_k);
  const float* s_row =
      scales + static_cast<size_t>(col_global / block_n) * k_blocks;
  const float sc_tile =
      (block_k >= 64) ? (__ldg(s_row + (k_base / block_k)) * 256.0f) : 0.0f;

  half* sm_row = s_tile[warp][g];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int32_t ko = s * 16 + t * 2;
    const float sc =
        (block_k >= 64) ? sc_tile
                        : (__ldg(s_row + (k_base + s * 16) / block_k) * 256.0f);
    uint32_t h0, h1;
    fp8x4_to_h2x2_unscaled(wq[s], h0, h1);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
    *reinterpret_cast<half2*>(sm_row + ko) = __floats2half2_rn(f0.x * sc, f0.y * sc);
    *reinterpret_cast<half2*>(sm_row + ko + 8) = __floats2half2_rn(f1.x * sc, f1.y * sc);
  }
  __syncwarp();

  // Coalesced 16B stores: 8 rows x 8 uint4s = 64 uint4s -> 2 uint4s per lane!
  const int32_t r0 = lane >> 3;          // 0..3
  const int32_t r1 = r0 + 4;             // 4..7
  const int32_t c8 = (lane & 7) << 3;    // 0, 8, ..., 56
  const int32_t row_base = nt_local << 3;
  *reinterpret_cast<uint4*>(dst_fp16 + static_cast<size_t>(row_base + r0) * k + k_base + c8) =
      *reinterpret_cast<const uint4*>(&s_tile[warp][r0][c8]);
  *reinterpret_cast<uint4*>(dst_fp16 + static_cast<size_t>(row_base + r1) * k + k_base + c8) =
      *reinterpret_cast<const uint4*>(&s_tile[warp][r1][c8]);
}

}  // namespace onecat::sm80::fp8_tc_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing SM75 block-scaled FP8 tensor-core decode GEMM (mma.m16n8k8), the path
// for row-major weights with a few tokens: selection rule and CTA layout.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "onecat/types.h"

namespace onecat::sm75::gemm_detail {

inline constexpr int kFp8BlockTokenGroup = 8;
// Weight rows of one MMA tile.
inline constexpr int kFp8BlockTileRows = 16;
// K chunk of the kernel and the 32-K group one scale factor multiplies.
inline constexpr int kFp8BlockKChunk = 16;
inline constexpr int kFp8BlockKGroup = 2 * kFp8BlockKChunk;
inline constexpr int kFp8BlockWarpsPerSm = 16;
// Selection bounds, timed on 72 SMs against what fp8_gemm_sm75.cu runs for the
// same weights. Where its BN = 16 kernel reads them (K and block_k multiples of
// 128), the path starts at K = 2560: at K <= 2048 some weights ran longer (up
// to 1.4 times at K = 128, 1.05 times at K = 2048).
inline constexpr int kFp8BlockFirstK = 2560;
// Every other weight runs on its CUDA-core GEMV. Below K = 64 some ran longer
// here (up to 1.14 times at K = 16 with 2 tokens).
inline constexpr int kFp8BlockGemvFirstK = 64;
// Rows of 4 KiB with one token group ran up to 1.03 times as long as on the
// BN = 16 kernel between these two weight row counts (both excluded).
inline constexpr int kFp8BlockPageK = 4096;
inline constexpr int kFp8BlockPageRowsBelow = 3584;
inline constexpr int kFp8BlockPageRowsAbove = 6144;

// 32-K groups per scale column as a shift; -1 if `block_k` cannot be served.
constexpr int fp8_block_kb_shift(int k, int block_k) {
  if (block_k >= k) return 30;
  if (block_k < kFp8BlockKGroup || (block_k & (block_k - 1)) != 0) return -1;
  int shift = 0;
  while ((kFp8BlockKGroup << shift) < block_k) ++shift;
  return shift;
}

// `n` is a multiple of kFp8BlockTileRows (checked by the caller).
constexpr int fp8_block_tiles(int n) { return n / kFp8BlockTileRows; }

struct Fp8BlockShape {
  int warps;
  int token_groups;
  bool wide_loads;
};

constexpr Fp8BlockShape select_fp8_block_shape(int m, int n, int k, int block_k,
                                               int sm_count) {
  return {fp8_block_tiles(n) < 2 * sm_count ? 8 : 4,
          m > kFp8BlockTokenGroup ? 2 : 1, fp8_block_kb_shift(k, block_k) >= 1};
}

// True if the BN = 16 tensor-core kernel of fp8_gemm_sm75.cu reads these
// weights; the others run its CUDA-core GEMV without this kernel.
constexpr bool fp8_block_bn16_reads(int k, int block_k) {
  return k % 128 == 0 && block_k % 128 == 0;
}

constexpr bool fp8_block_takes(int m, int n, int k, int block_k) {
  // A block_k off 16 keeps 1 token off main's GEMV kernel for it, whose other
  // form then has the same bits for 1..16 tokens.
  if (k % kFp8BlockKChunk != 0 || block_k % kFp8BlockKChunk != 0 ||
      fp8_block_kb_shift(k, block_k) < 0) {
    return false;
  }
  if (!fp8_block_bn16_reads(k, block_k)) return k >= kFp8BlockGemvFirstK;
  return k >= kFp8BlockFirstK &&
         !(k == kFp8BlockPageK && m <= kFp8BlockTokenGroup &&
           n > kFp8BlockPageRowsBelow && n < kFp8BlockPageRowsAbove);
}

// CTAs along x: no more CTAs than the device holds at once while the token
// columns are fewer than those.
constexpr int fp8_block_grid(int tiles, int token_columns, int warps,
                             int sm_count) {
  const int resident = sm_count * (kFp8BlockWarpsPerSm / warps);
  const int column_share =
      resident > token_columns ? resident / token_columns : 1;
  const int tiles_per_cta = (tiles + column_share - 1) / column_share;
  return (tiles + tiles_per_cta - 1) / tiles_per_cta;
}

OnecatStatus launch_fp8_block_tc_sm75(
    const void* input, const void* w_codes, const void* w_scales,
    const void* bias, void* output, int32_t m, int32_t n, int32_t k,
    int32_t block_n, int32_t block_k, int32_t sm_count, cudaStream_t stream);

}  // namespace onecat::sm75::gemm_detail

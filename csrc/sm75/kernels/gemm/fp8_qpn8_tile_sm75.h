// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing SM75 m16n8k8 tile for the dense FP8-QPN8 GEMM on more than a few
// tokens: selection rule, split-K choice and launcher. The weight layout is the
// one of fp8_prepack_turing_sm75_kernel.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>

#include "onecat/types.h"

namespace onecat::sm75::gemm_detail {

inline constexpr int32_t kFp8TileTokens = 64;
inline constexpr int32_t kFp8TileCtasPerSm = 2;
inline constexpr int32_t kFp8TileMaxOuts = 4;
// Selection bounds, from timings against the other paths of fp8_gemm_sm75.cu on
// 72 SMs. Tokens kFp8TileFirstTokens..kFp8TileLastTokens, that is half a row of
// CTAs to four rows. The first K and the first width depend on the CTAs a GEMM
// gives the SMs: its rows along the tokens and its output columns. A plain GEMM
// is wide from kFp8TilePlainWideN columns, a fused one from kFp8TileFusedWideN.
inline constexpr int32_t kFp8TileFirstTokens = 17;
inline constexpr int32_t kFp8TileHalfRowTokens = kFp8TileTokens / 2;
inline constexpr int32_t kFp8TileLastTokens = 4 * kFp8TileTokens;
inline constexpr int32_t kFp8TilePlainWideN = 2560;
inline constexpr int32_t kFp8TileFusedWideN = 256;
// Output columns from which the tile runs: up to half a row, and beyond it; a
// plain GEMM on two rows from kFp8TilePlainTwoRowFirstN.
inline constexpr int32_t kFp8TilePlainHalfRowFirstN = 64;
inline constexpr int32_t kFp8TilePlainFirstN = 256;
inline constexpr int32_t kFp8TilePlainTwoRowFirstN = 384;
inline constexpr int32_t kFp8TileFusedHalfRowFirstN = 32;
inline constexpr int32_t kFp8TileFusedFirstN = 128;
inline constexpr int32_t kFp8TileNoK = INT32_MAX;

// The first K of a GEMM of m tokens and n_out output columns, kFp8TileNoK if
// the tile serves none.
inline int32_t fp8_qpn8_tile_first_k(int32_t m, int32_t n_out,
                                     bool fuse_silu_mul) {
  constexpr int32_t kOneRow = kFp8TileTokens;
  constexpr int32_t kTwoRows = 2 * kFp8TileTokens;
  constexpr int32_t kThreeRows = 3 * kFp8TileTokens;
  const bool half_row = m <= kFp8TileHalfRowTokens;
  if (fuse_silu_mul) {
    if (n_out <
        (half_row ? kFp8TileFusedHalfRowFirstN : kFp8TileFusedFirstN)) {
      return kFp8TileNoK;
    }
    if (m <= kTwoRows || n_out < kFp8TileFusedWideN) return 1024;
    if (m <= kThreeRows) {
      if (n_out <= 1024) return 1024;
      // Above 2048 columns the upper half of the third row starts later, and
      // with its last 16-token block not below the K at which the tile ran
      // before.
      if (m > kThreeRows - 16) return n_out <= 2048 ? 3072 : 4096;
      return m > kThreeRows - 32 && n_out > 2048 ? 3072 : 2048;
    }
    if (n_out <= 512) return 1536;
    return n_out >= 1536 && n_out <= 2048 ? 1536 : 4608;
  }
  if (n_out < kFp8TilePlainWideN) {
    if (n_out <
        (half_row ? kFp8TilePlainHalfRowFirstN : kFp8TilePlainFirstN)) {
      return kFp8TileNoK;
    }
    if (m <= kOneRow) {
      // Below 1024 columns the last 16-token block of the row starts later.
      if (m > kOneRow - 16 && n_out < 1024) return 2048;
      return !half_row && n_out < 320 ? 1536 : 1024;
    }
    if (m <= kTwoRows) {
      if (n_out < kFp8TilePlainTwoRowFirstN) return kFp8TileNoK;
      // The last 16-token block of the second row starts later below 512.
      return m > kTwoRows - 16 && n_out < 512 ? 3072 : 2048;
    }
    // With its last 16-token block the third row pays up to 1024 columns only.
    if (m <= kThreeRows - 16) return 3072;
    return m <= kThreeRows && n_out <= 1024 ? 3072 : kFp8TileNoK;
  }
  if (m <= kTwoRows - 16) return 1024;
  if (m <= kTwoRows) return 1088;
  if (m <= kTwoRows + 16 && n_out >= 3072) return 1024;
  return m <= kThreeRows ? 3072 : 4608;
}

// block_n below 8 (a scale per weight row): the other path of these GEMMs is the
// dequantisation with cuBLAS, which stays ahead on narrow ones, on plain GEMMs
// of more than two rows of CTAs and on fused ones of four.
inline bool fp8_qpn8_tile_serves(int32_t m, int32_t n_out, bool fuse_silu_mul,
                                 int32_t k, int32_t block_n) {
  if (m < kFp8TileFirstTokens || m > kFp8TileLastTokens) return false;
  const int32_t per_row_first_n =
      fuse_silu_mul ? kFp8TileFusedFirstN : kFp8TilePlainFirstN;
  const int32_t per_row_last_m = (fuse_silu_mul ? 3 : 2) * kFp8TileTokens;
  if (block_n < 8) {
    if (m > per_row_last_m || n_out < per_row_first_n) return false;
    // A fused GEMM of three rows is level with cuBLAS at short K between 1024
    // and 1528 columns. It also stays on cuBLAS above 2048 columns up to the
    // plain wide bound, and beyond it above 160 tokens.
    if (fuse_silu_mul && m > 2 * kFp8TileTokens) {
      if (n_out > 1024 && n_out < 1528 && k < 3072) return false;
      if (n_out > 2048 &&
          (n_out <= kFp8TilePlainWideN || m > per_row_last_m - 32)) {
        return false;
      }
    }
  }
  return k >= fp8_qpn8_tile_first_k(m, n_out, fuse_silu_mul);
}

// Output columns of one CTA: 128, or 64 of a fused gate + up (128 weight rows).
inline int32_t fp8_qpn8_column_ctas(int32_t n_out, bool fuse_silu_mul) {
  const int32_t columns = fuse_silu_mul ? 64 : 128;
  return (n_out + columns - 1) / columns;
}

inline constexpr int32_t kFp8TileSplits[] = {1, 2, 3, 4, 5, 6, 8, 12, 16};

// Split-K count with the least estimated time: waves of kFp8TileCtasPerSm CTAs
// per SM times the K steps of a slice plus one, plus a share for the partials.
inline int32_t fp8_qpn8_tile_split(int32_t m, int32_t column_ctas,
                                   bool fuse_silu_mul, int32_t k, int32_t sms) {
  constexpr int64_t kWave = 20;  // cost of a full wave per step
  const int64_t half_wave =
      m <= kFp8TileTokens / 2 ? kWave : (fuse_silu_mul ? 15 : 13);
  const int64_t slots = int64_t{kFp8TileCtasPerSm} * sms;
  const int64_t rows = (m + kFp8TileTokens - 1) / kFp8TileTokens;
  const int32_t num_k64 = k >> 6;
  int32_t best_split = 1;
  int64_t best_cost = INT64_MAX;
  for (const int32_t split : kFp8TileSplits) {
    const int64_t ctas = column_ctas * rows * split;
    if (split > 1 && (2 * split > num_k64 || ctas > 3 * slots)) break;
    if (split == 1 && fuse_silu_mul && ctas <= sms) continue;
    const int64_t rest = ctas % slots;
    const int64_t waves = ctas / slots * kWave +
                          (rest == 0 ? 0 : (rest <= sms ? half_wave : kWave));
    const int64_t steps = (num_k64 + split - 1) / split + 1;
    const int64_t partial_tokens =
        split > 1 ? int64_t{column_ctas} * split * m : 0;
    const int64_t cost = waves * steps * slots * kFp8TileTokens +
                         4 * kWave * partial_tokens;
    if (cost < best_cost) {
      best_cost = cost;
      best_split = split;
    }
  }
  return best_split;
}

inline bool fp8_qpn8_partials_fit(int32_t split, int32_t m, int32_t n_out,
                                  bool fuse_silu_mul, const void* workspace,
                                  size_t workspace_bytes) {
  if (split == 1) return true;
  const size_t columns =
      static_cast<size_t>(n_out) * (fuse_silu_mul ? 2 : 1);
  return workspace != nullptr &&
         (reinterpret_cast<uintptr_t>(workspace) & 15u) == 0u &&
         static_cast<size_t>(split) * m * columns * sizeof(float) <=
             workspace_bytes;
}

// One dense FP8-QPN8 GEMM of one weight. `n_out` columns go to `num_outs`
// outputs of `widths` columns each; fused: one output, n_out gate rows followed
// by n_out up rows in the weight.
struct Fp8TileArgs {
  const half* input;
  const void* codes;
  const float* scales;
  half* outputs[kFp8TileMaxOuts];
  int32_t widths[kFp8TileMaxOuts];
  int32_t num_outs;
  bool fuse_silu_mul;
  int32_t m, n_out, k, block_n, block_k;
  void* workspace;
  size_t workspace_bytes;
};

// True if the tile serves this GEMM: shape rule, alignments, block sizes and,
// for a split-K launch, a workspace that holds the partial sums.
bool fp8_qpn8_tile_takes(const Fp8TileArgs& args, int32_t sms);

OnecatStatus launch_fp8_qpn8_tile_sm75(const Fp8TileArgs& args, int32_t sms,
                                       cudaStream_t stream);

}  // namespace onecat::sm75::gemm_detail

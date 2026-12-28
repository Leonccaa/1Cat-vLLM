// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing SM75 m16n8k8 tile for the dense FP8-QPN8 GEMM on more than a few
// tokens: selection rule, split-K choice and launcher. The weight layout is the
// one of fp8_prepack_turing_sm75_kernel.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "onecat/types.h"

namespace onecat::sm75::gemm_detail {

inline constexpr int32_t kFp8TileTokens = 64;
inline constexpr int32_t kFp8TileCtasPerSm = 2;
inline constexpr int32_t kFp8TileMaxOuts = 4;
// Selection bounds, from timings against the other paths of fp8_gemm_sm75.cu on
// 72 SMs. Tokens kFp8TileFirstTokens..kFp8TileLastTokens; a plain GEMM from
// kFp8TilePlainFirstN output columns, a fused one from kFp8TileFusedFirstN; K
// from kFp8TileFirstK, from kFp8TileLongFirstK for more than
// kFp8TileShortTokens tokens, and from kFp8TileFourRowFirstK for more than
// kFp8TileThreeRowTokens tokens (four rows of CTAs; at K = 4096 some of those
// ran up to 1.22 times as long). A plain GEMM with more than
// kFp8TilePlainFullTokens tokens, which fills all 16-token blocks of two rows,
// starts at kFp8TilePlainFullFirstK (at K = 1024 some ran up to 1.03 times as
// long).
inline constexpr int32_t kFp8TileFirstTokens = 17;
inline constexpr int32_t kFp8TileShortTokens = 128;
inline constexpr int32_t kFp8TileThreeRowTokens = 3 * kFp8TileTokens;
inline constexpr int32_t kFp8TileLastTokens = 256;
inline constexpr int32_t kFp8TilePlainFirstN = 2560;
inline constexpr int32_t kFp8TileFusedFirstN = 256;
inline constexpr int32_t kFp8TileFirstK = 1024;
inline constexpr int32_t kFp8TileLongFirstK = 4096;
inline constexpr int32_t kFp8TileFourRowFirstK = 4608;
inline constexpr int32_t kFp8TilePlainFullTokens = kFp8TileShortTokens - 16;
inline constexpr int32_t kFp8TilePlainFullFirstK = 1088;

inline bool fp8_qpn8_tile_serves(int32_t m, int32_t n_out, bool fuse_silu_mul,
                                 int32_t k) {
  int32_t first_k =
      m > kFp8TileShortTokens ? kFp8TileLongFirstK : kFp8TileFirstK;
  if (m > kFp8TileThreeRowTokens) first_k = kFp8TileFourRowFirstK;
  if (!fuse_silu_mul && m > kFp8TilePlainFullTokens &&
      first_k < kFp8TilePlainFullFirstK) {
    first_k = kFp8TilePlainFullFirstK;
  }
  const int32_t first_n =
      fuse_silu_mul ? kFp8TileFusedFirstN : kFp8TilePlainFirstN;
  return m >= kFp8TileFirstTokens && m <= kFp8TileLastTokens &&
         n_out >= first_n && k >= first_k;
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

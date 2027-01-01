// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for FP8 E4M3 weights stored row-major [N, K] with
// block scales on a [ceil(N / block_n), ceil(K / block_k)] grid: FP32 scales
// (layouts ONECAT_LAYOUT_FP8_BLOCK32 and ONECAT_LAYOUT_ROW_MAJOR of
// onecat_gemm_fp8: 128 x 128 and 32 x 32 blocks, per-row and per-tensor scales)
// or the E8M0 bytes of 1 x 32 blocks (ONECAT_LAYOUT_FP8_MX32). The weight is
// the MMA operand A (rows = output columns), the activations the operand B
// (columns = tokens), so one warp instruction serves 8 tokens at the price of
// one and the time of M = 2 and M = 8 is the weight traffic. The codes are read
// in place (no repack, no workspace); the scale of a block is applied as an
// FP32 factor to the FP32 sum of its MMAs and the result is rounded once, to
// FP16.
// Volta: mma.m8n8k4 (kernel: fp8_dense_tc_kernels.cuh).
//
// One selection point, `fp8_tc_decode_served`, and one launch entry,
// `launch_fp8_tc_decode`; both called from launch_fp8_direct_kernel
// (fp8_gemm_decode.cu), the path of M <= 16, of calls without a workspace and
// of MX32 calls up to kFp8TcMx32MaxRows rows that fp8_tc_mx32_direct_rows
// keeps there.
//
// Rows are independent of the call they are part of: the order in which the K
// products of one output are summed depends on N, K and the SM count of the
// device only (the warps that split K), never on M or on the position of the
// row. A row therefore gives the same bytes at every M this path serves. An
// MX32 call of one row is served too (its kernel keeps the one token column it
// needs), so a decode step and the rows of a verify step of the same request
// have the same bytes. With FP32 scales M = 1 stays on the CUDA-core GEMV,
// which sums in its own order.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "onecat/ops_gemm.h"

namespace onecat::sm70::fp8_detail {

// Tokens one MMA column group serves (the n of mma.m8n8k4).
inline constexpr int kFp8TcTokenGroup = 8;
// K one MMA operand load covers (16 code bytes); K is read in these chunks.
inline constexpr int kFp8TcKChunk = 16;
// K of one scale step of the kernel: two chunks share the scale of a 32-K
// block.
inline constexpr int kFp8TcKBlock = 2 * kFp8TcKChunk;
// Rows a launch can address: grid.y counts CTA columns of 16 tokens.
inline constexpr int kFp8TcMaxTokens = 2 * kFp8TcTokenGroup * 65535;

// Rows up to which onecat_gemm_fp8 runs an MX32 call with a prefill workspace
// here instead of dequantising the whole weight for cuBLAS.
inline constexpr int kFp8TcMx32MaxRows = 48;

// CTA shape of a launch: warps splitting K, 8-row weight tiles and 8-token
// groups per CTA.
struct Fp8TcShape {
  int warps;
  int row_tiles;
  int token_groups;
};

// log2 of the 32-K blocks one FP32 scale covers along K, for a scale grid the
// kernel can index: block_k a power of two from 32 on, or a single scale column
// (block_k >= k; any shift that maps every block to column 0 serves). -1: the
// kernel does not read this grid.
constexpr int fp8_tc_kb_shift(int k, int block_k) {
  if (block_k >= k) return 30;
  if (block_k < kFp8TcKBlock || (block_k & (block_k - 1)) != 0) return -1;
  int shift = 0;
  while ((kFp8TcKBlock << shift) < block_k) ++shift;
  return shift;
}

// What the kernel reads by the sizes of a call onecat_gemm_fp8 has validated
// (M, N, K >= 1) and resolved (block sizes >= 1): whole 16-K chunks and a scale
// grid it can index.
constexpr bool fp8_tc_sizes_served(int m, int k, int block_k) {
  return m >= 1 && m <= kFp8TcMaxTokens && k % kFp8TcKChunk == 0 &&
         fp8_tc_kb_shift(k, block_k) >= 0;
}

// Whether every step of an MX32 call finds its four scale bytes in one aligned
// word: whole steps of 128 K, and a scale base (a row then holds a multiple of
// four bytes) on a word boundary.
inline bool fp8_tc_scale_words(const OnecatGemmFp8Desc* desc) {
  return desc->k % (4 * kFp8TcKBlock) == 0 &&
         (reinterpret_cast<uintptr_t>(desc->weight_scales) & 3u) == 0u;
}

// Whether the tensor-core GEMM serves a call of the row-major layouts
// (the QPN8 layout has left launch_fp8_direct_kernel before it asks): the
// sizes above, and 16-byte aligned codes and input (the kernel loads 16-byte
// vectors). `block_k` is the resolved block size of the call. Everything else
// keeps the CUDA-core GEMV.
inline bool fp8_tc_decode_served(const OnecatGemmFp8Desc* desc, int block_k) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(desc->weight_codes) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u);
  // One token runs here with the E8M0 byte scales of MX32 only; with FP32
  // scales it stays on the CUDA-core GEMV.
  if (desc->m == 1 && desc->layout != ONECAT_LAYOUT_FP8_MX32) return false;
  return aligned16 && fp8_tc_sizes_served(desc->m, desc->k, block_k);
}

// Past 16 rows the tensor cores stay ahead of cuBLAS on whole 128-K steps with
// word-aligned scales (fp8_tc_scale_words); a weight of few outputs only up to
// this K (a grid of few CTAs reads the whole K in each of them, which cuBLAS
// splits), one of this many outputs on at every K (timed on V100).
inline constexpr int kFp8TcMx32AnyOutputsMaxK = 4096;
inline constexpr int kFp8TcMx32LongKMinOutputs = 128;

// Whether an MX32 call of 17 to kFp8TcMx32MaxRows rows that carries a prefill
// workspace stays on the direct path; M does not enter. An input off a 16-byte
// boundary always does (the CUDA-core GEMV): cuBLAS refuses it.
inline bool fp8_tc_mx32_direct_rows(const OnecatGemmFp8Desc* desc,
                                    int block_k) {
  if ((reinterpret_cast<uintptr_t>(desc->input) & 15u) != 0u) return true;
  return fp8_tc_decode_served(desc, block_k) && fp8_tc_scale_words(desc) &&
         (desc->k <= kFp8TcMx32AnyOutputsMaxK ||
          desc->n >= kFp8TcMx32LongKMinOutputs);
}

// The CTA shape for a call of M tokens and N outputs on a device with
// `sm_count` SMs.
//  * warps: 4 when the grid of 8-row tiles holds at least two CTAs per SM;
//    a smaller grid leaves SMs idle unless 8 warps share the K range of each
//    CTA. Independent of M: the warps fix the summation order (see above).
//  * token groups: two per CTA from M = 9 on (M <= 16 in one CTA column).
//  * row tiles: two per CTA amortise the activation loads of two token groups
//    as long as the halved grid still gives every SM two CTAs. Such a grid
//    never has 8 warps, so there is no kernel of 8 warps and two row tiles.
constexpr Fp8TcShape select_fp8_tc_shape(int m, int n, int sm_count) {
  const int tiles = (n + 7) / 8;
  const int warps = tiles < 2 * sm_count ? 8 : 4;
  const int token_groups = m > kFp8TcTokenGroup ? 2 : 1;
  const int row_tiles =
      (token_groups == 2 && (n + 15) / 16 >= 2 * sm_count) ? 2 : 1;
  return {warps, row_tiles, token_groups};
}

// CTAs of 4 warps an SM holds at once (the launch bounds of the Volta kernel).
inline constexpr int kFp8TcFourWarpCtasPerSm = 4;
// 8-row tiles per SM from which a grid counts as very large.
inline constexpr int kFp8TcVeryLargeTilesPerSm = 64;

// The Volta CTA shape for E8M0 scales: that of the FP32 scales, except that one
// token group also takes two row tiles per CTA
//  * when the halved grid fills whole waves of resident CTAs, the last one to
//    within a tenth (a half-empty last wave loses more than the second tile
//    saves);
//  * on a very large grid, whose rows are then read in longer runs.
// The warps, and with them the summation order, stay those of the FP32 scales.
constexpr Fp8TcShape select_fp8_tc_shape_mx32(int m, int n, int sm_count) {
  Fp8TcShape shape = select_fp8_tc_shape(m, n, sm_count);
  if (shape.token_groups != 1) return shape;
  const int wave = kFp8TcFourWarpCtasPerSm * sm_count;
  const int halved = (n + 15) / 16;
  const int last = halved % wave;
  const bool fills_waves =
      10 * halved >= 9 * wave && (10 * last <= wave || 10 * last >= 9 * wave);
  if (fills_waves || (n + 7) / 8 >= kFp8TcVeryLargeTilesPerSm * sm_count) {
    shape.row_tiles = 2;
  }
  return shape;
}

// Launches the kernel for a call `fp8_tc_decode_served` accepted. `sm_count`:
// SMs of the device the stream runs on (not device 0).
OnecatStatus launch_fp8_tc_decode(const OnecatGemmFp8Desc* desc, int block_n,
                                  int block_k, int sm_count,
                                  cudaStream_t stream);

}  // namespace onecat::sm70::fp8_detail

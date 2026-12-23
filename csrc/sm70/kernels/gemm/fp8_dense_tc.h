// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for FP8 E4M3 weights stored row-major [N, K] with
// FP32 block scales on a [ceil(N / block_n), ceil(K / block_k)] grid (layouts
// ONECAT_LAYOUT_FP8_BLOCK32 and ONECAT_LAYOUT_ROW_MAJOR of onecat_gemm_fp8:
// 128 x 128 and 32 x 32 blocks, per-row and per-tensor scales). The weight is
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
// (fp8_gemm_decode.cu), the path of M <= 16 and of calls without a workspace.
//
// Rows are independent of the call they are part of: the order in which the K
// products of one output are summed depends on N, K and the SM count of the
// device only (the warps that split K), never on M or on the position of the
// row. A row therefore gives the same bytes at every M >= 2 this path serves,
// which is what the CUDA-core GEMV it replaces guarantees. M = 1 stays on that
// GEMV (one token wastes seven of the eight MMA columns) and sums in its order.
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
// (M, N, K >= 1) and resolved (block sizes >= 1): two tokens or more, whole
// 16-K chunks, a scale grid it can index.
constexpr bool fp8_tc_sizes_served(int m, int k, int block_k) {
  return m >= 2 && m <= kFp8TcMaxTokens && k % kFp8TcKChunk == 0 &&
         fp8_tc_kb_shift(k, block_k) >= 0;
}

// Whether the tensor-core GEMM serves a call of the two row-major layouts
// (the QPN8 layout has left launch_fp8_direct_kernel before it asks): the
// sizes above, and 16-byte aligned codes and input (the kernel loads 16-byte
// vectors). `block_k` is the resolved block size of the call. Everything else
// keeps the CUDA-core GEMV.
inline bool fp8_tc_decode_served(const OnecatGemmFp8Desc* desc, int block_k) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(desc->weight_codes) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u);
  return aligned16 && fp8_tc_sizes_served(desc->m, desc->k, block_k);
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

// Launches the kernel for a call `fp8_tc_decode_served` accepted. `sm_count`:
// SMs of the device the stream runs on (not device 0).
OnecatStatus launch_fp8_tc_decode(const OnecatGemmFp8Desc* desc, int block_n,
                                  int block_k, int sm_count,
                                  cudaStream_t stream);

}  // namespace onecat::sm70::fp8_detail

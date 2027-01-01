// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The kernel of the block-scaled FP8 tensor-core decode GEMM (design:
// fp8_dense_tc.h), with the CTA shape as template parameters. STRICT HYGIENE:
// Zero Torch / Python / getenv. lmem == 0.
//
// Volta fragment mapping (shared helpers: dense_tc_mma_sm70.cuh): the warp is
// four quad pairs, QP q reads the 16 K of chunk q of a 64-K window, a thread
// supplies row j of operand A (a weight row) and column j of operand B (a
// token). The four QPs of a row read 64 contiguous code bytes, so the 32 lanes
// of one load touch 8 weight rows. A 16-K chunk lies inside one 32-K block (QP
// 0, 1 block 2w; QP 2, 3 block 2w + 1), so the factor of a QP's sum is one per
// weight row. The C fragment of a thread holds weight rows r and r + 2 and four
// tokens, hence two factors per chunk; the sums over the four QPs are formed
// once, after the K loop. K ends on a chunk: a K of 16 modulo 32 leaves the
// last block half filled.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "../common/sm70_common.cuh"
#include "../common/sm70_weight_loaders.cuh"
#include "dense_tc_mma_sm70.cuh"
#include "fp8_dense_tc.h"
#include "fp8_gemm_common.cuh"

namespace onecat::sm70::fp8_detail {
namespace {  // internal linkage: every includer holds its own instantiations

// 64-K windows (four 16-K chunks, one per QP) a warp loads before it computes:
// the K loop advances 128 K per warp.
inline constexpr int kTcWindowsPerStep = 2;

// The factor fp8x4_linear_to_half2x2_unscaled leaves out (its halves are the
// E4M3 values divided by it); the kernel folds it into the block scale.
inline constexpr float kTcUnscaledGain = 256.0f;

// The eight half2 of one 16-K chunk of a weight row (pair p = K 2p, 2p + 1),
// divided by kTcUnscaledGain.
struct ChunkPairs {
  half2 p[8];
};

__device__ __forceinline__ ChunkPairs expand_chunk(const uint4 q) {
  ChunkPairs c;
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.x, c.p[0], c.p[1]);
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.y, c.p[2], c.p[3]);
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.z, c.p[4], c.p[5]);
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.w, c.p[6], c.p[7]);
  return c;
}

// acc += A(8 rows x 16 K) * B(16 K x 8 tokens): four m8n8k4 steps.
__device__ __forceinline__ void mma_chunk_fp8(onecat::sm70::MmaAcc8& acc,
                                              const ChunkPairs& w,
                                              const uint4 x_first,
                                              const uint4 x_second) {
  using onecat::sm70::wload::h2_bits;
  acc.mma(h2_bits(w.p[0]), h2_bits(w.p[1]), x_first.x, x_first.y);
  acc.mma(h2_bits(w.p[2]), h2_bits(w.p[3]), x_first.z, x_first.w);
  acc.mma(h2_bits(w.p[4]), h2_bits(w.p[5]), x_second.x, x_second.y);
  acc.mma(h2_bits(w.p[6]), h2_bits(w.p[7]), x_second.z, x_second.w);
}

// total += chunk * (factor of row r for v0 v1 v4 v5, of row r + 2 for v2 v3 v6
// v7). kOneToken: only token column 0 (v0, v2) is kept.
template <bool kOneToken>
__device__ __forceinline__ void accumulate_scaled(
    onecat::sm70::MmaAcc8& total, const onecat::sm70::MmaAcc8& chunk,
    float f_row, float f_row2) {
  if constexpr (kOneToken) {
    total.v0 = fmaf(chunk.v0, f_row, total.v0);
    total.v2 = fmaf(chunk.v2, f_row2, total.v2);
    return;
  }
  total.v0 = fmaf(chunk.v0, f_row, total.v0);
  total.v1 = fmaf(chunk.v1, f_row, total.v1);
  total.v2 = fmaf(chunk.v2, f_row2, total.v2);
  total.v3 = fmaf(chunk.v3, f_row2, total.v3);
  total.v4 = fmaf(chunk.v4, f_row, total.v4);
  total.v5 = fmaf(chunk.v5, f_row, total.v5);
  total.v6 = fmaf(chunk.v6, f_row2, total.v6);
  total.v7 = fmaf(chunk.v7, f_row2, total.v7);
}

// Warps: warps splitting K; RowTiles: 8-row tiles of weights per CTA;
// TokenGroups: 8-token groups per CTA; kOneToken: the call has one token (one
// group, of whose MMA columns only column 0 is summed and written); kFull: K is
// a multiple of the 128-K step (no tail to mask). `scales` is the FP32 grid
// with `scale_cols` columns, a scale row per `block_n` weight rows; `kb_shift`
// as fp8_tc_kb_shift.
// 16 / Warps CTAs per SM: 512 threads, so a thread has up to 128 registers.
template <int Warps, int RowTiles, int TokenGroups, bool kOneToken,
          bool kFull, bool kPerRowScale, typename ScaleT>
__global__ __launch_bounds__(Warps * 32, 16 / Warps) void fp8_block_tc_kernel(
    const uint8_t* __restrict__ codes, const ScaleT* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k, int block_n, int scale_cols,
    int kb_shift) {
  constexpr int kRows = 8 * RowTiles;
  // Token columns reduced and written.
  constexpr int kTokens = kOneToken ? 1 : kFp8TcTokenGroup * TokenGroups;
  __shared__ float partials[Warps][kTokens][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad_pair = (lane >> 2) & 3;
  const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int chunks_k = k / kFp8TcKChunk;
  const int windows = (chunks_k + 3) >> 2;
  const int row0 = static_cast<int>(blockIdx.x) * kRows;
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;
  // C fragment rows of this thread: r = 4 * (lane bit 4) + (lane & 1), and
  // r + 2.
  const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);

  // Own weight row j of every tile (operand A), the scale rows of the two
  // weight rows this thread accumulates, and own token j of every group
  // (operand B).
  const uint4* w_ptr[RowTiles];
  // E8M0 scales of a whole step are read as one word (fp8_tc_scale_words).
  constexpr bool kScaleWords = kFull && std::is_same_v<ScaleT, uint8_t>;
  const ScaleT* s_row[RowTiles];
  const ScaleT* s_row2[RowTiles];
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
    const int own = min(row0 + 8 * tile + j, n - 1);
    w_ptr[tile] =
        reinterpret_cast<const uint4*>(codes + static_cast<size_t>(own) * k) +
        quad_pair;
    s_row[tile] = scales + static_cast<size_t>(scale_row_block<ScaleT>(
                               min(row0 + 8 * tile + c_row, n - 1), block_n)) *
                               scale_cols;
    s_row2[tile] =
        scales + static_cast<size_t>(scale_row_block<ScaleT>(
                     min(row0 + 8 * tile + c_row + 2, n - 1), block_n)) *
                     scale_cols;
  }
  const uint4* x_ptr[TokenGroups];
#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    const int token = min(token0 + 8 * group + j, m - 1);
    x_ptr[group] =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) +
        2 * quad_pair;
  }

  onecat::sm70::MmaAcc8 total[RowTiles][TokenGroups];
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) total[tile][group].zero();
  }

  for (int window0 = warp * kTcWindowsPerStep; window0 < windows;
       window0 += Warps * kTcWindowsPerStep) {
    uint4 q[kTcWindowsPerStep][RowTiles];
    uint4 xa[kTcWindowsPerStep][TokenGroups];
    uint4 xb[kTcWindowsPerStep][TokenGroups];
    float f_row[kTcWindowsPerStep][RowTiles];
    float f_row2[kTcWindowsPerStep][RowTiles];
#pragma unroll
    for (int u = 0; u < kTcWindowsPerStep; ++u) {
      const int window = window0 + u;
      // This QP's 16-K chunk of the window and the scale of the 32-K block it
      // lies in; a chunk behind the end of K is zero weights, activations and
      // factor and loads nothing.
      const int chunk = 4 * window + quad_pair;
      const bool valid = kFull ? true : (chunk < chunks_k);
      const int scale_col = kPerRowScale ? 0 : ((chunk >> 1) >> kb_shift);
#pragma unroll
      for (int tile = 0; tile < RowTiles; ++tile) {
        q[u][tile] = valid ? __ldcs(w_ptr[tile] + 4 * window)
                           : make_uint4(0, 0, 0, 0);
        if constexpr (!kPerRowScale && !kScaleWords) {
          f_row[u][tile] =
              valid ? block_scale_f32(__ldg(s_row[tile] + scale_col)) *
                          kTcUnscaledGain
                    : 0.0f;
          f_row2[u][tile] =
              valid ? block_scale_f32(__ldg(s_row2[tile] + scale_col)) *
                          kTcUnscaledGain
                    : 0.0f;
        }
      }
#pragma unroll
      for (int group = 0; group < TokenGroups; ++group) {
        xa[u][group] = valid ? __ldg(x_ptr[group] + 8 * window)
                             : make_uint4(0, 0, 0, 0);
        xb[u][group] = valid ? __ldg(x_ptr[group] + 8 * window + 1)
                             : make_uint4(0, 0, 0, 0);
      }
    }
    if constexpr (kScaleWords) {
      // The step's four scale bytes: blocks 0, 1 of window 0, 2, 3 of window 1.
#pragma unroll
      for (int tile = 0; tile < RowTiles; ++tile) {
        const uint32_t word =
            __ldg(reinterpret_cast<const uint32_t*>(s_row[tile] + 2 * window0));
        const uint32_t word2 = __ldg(
            reinterpret_cast<const uint32_t*>(s_row2[tile] + 2 * window0));
#pragma unroll
        for (int u = 0; u < kTcWindowsPerStep; ++u) {
          const int block = 2 * u + (quad_pair >> 1);
          f_row[u][tile] = block_scale_f32(word, block) * kTcUnscaledGain;
          f_row2[u][tile] = block_scale_f32(word2, block) * kTcUnscaledGain;
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kTcWindowsPerStep; ++u) {
#pragma unroll
      for (int tile = 0; tile < RowTiles; ++tile) {
        const ChunkPairs w = expand_chunk(q[u][tile]);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          if constexpr (kPerRowScale) {
            mma_chunk_fp8(total[tile][group], w, xa[u][group], xb[u][group]);
          } else {
            onecat::sm70::MmaAcc8 chunk;
            chunk.zero();
            mma_chunk_fp8(chunk, w, xa[u][group], xb[u][group]);
            accumulate_scaled<kOneToken>(total[tile][group], chunk,
                                         f_row[u][tile], f_row2[u][tile]);
          }
        }
      }
    }
  }

  // Sum the four QPs, then the warps. After the shuffles every lane of a
  // row-column position of QP 0 (lane bits 2..3 == 0) holds the sum; those
  // eight lanes write the 8 x 8 tile.
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      onecat::sm70::MmaAcc8& t = total[tile][group];
      onecat::sm70::dense_tc::reduce_quad_pairs(t);
      if (quad_pair == 0) {
        const int c_token = 8 * group + 2 * ((lane >> 1) & 1);
        const int row = 8 * tile + c_row;
        if constexpr (kOneToken) {
          if (c_token == 0) {
            partials[warp][0][row] = t.v0;
            partials[warp][0][row + 2] = t.v2;
          }
        } else {
          partials[warp][c_token + 0][row] = t.v0;
          partials[warp][c_token + 1][row] = t.v1;
          partials[warp][c_token + 0][row + 2] = t.v2;
          partials[warp][c_token + 1][row + 2] = t.v3;
          partials[warp][c_token + 4][row] = t.v4;
          partials[warp][c_token + 5][row] = t.v5;
          partials[warp][c_token + 4][row + 2] = t.v6;
          partials[warp][c_token + 5][row + 2] = t.v7;
        }
      }
    }
  }
  __syncthreads();
  for (int e = tid; e < kTokens * kRows; e += Warps * 32) {
    const int out_token = token0 + e / kRows;
    const int row = e % kRows;
    const int col = row0 + row;
    if (out_token < m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += partials[w][e / kRows][row];
      if constexpr (kPerRowScale) {
        sum *= block_scale_f32(
                   __ldg(scales + scale_row_block<ScaleT>(col, block_n))) *
               kTcUnscaledGain;
      }
      if (bias != nullptr) sum += __half2float(__ldg(bias + col));
      output[static_cast<size_t>(out_token) * n + col] = __float2half_rn(sum);
    }
  }
}

// Launch of one CTA shape for a call fp8_tc_decode_served accepted.
template <int Warps, int RowTiles, int TokenGroups, bool kOneToken,
          typename ScaleT>
OnecatStatus launch_fp8_tc_kernel(const OnecatGemmFp8Desc* desc, int block_n,
                                  int block_k, cudaStream_t stream) {
  const dim3 grid(
      static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, 8 * RowTiles)),
      static_cast<unsigned>(
          onecat::sm70::ceil_div(desc->m, kFp8TcTokenGroup * TokenGroups)));
  const auto* codes = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* scales = static_cast<const ScaleT*>(desc->weight_scales);
  const auto* input = static_cast<const half*>(desc->input);
  const auto* bias = static_cast<const half*>(desc->bias);
  auto* output = static_cast<half*>(desc->output);
  const int scale_cols = onecat::sm70::ceil_div(desc->k, block_k);
  const int kb_shift = fp8_tc_kb_shift(desc->k, block_k);
  const bool k_full =
      std::is_same_v<ScaleT, uint8_t>
          ? fp8_tc_scale_words(desc)
          : desc->k % (kTcWindowsPerStep * 4 * kFp8TcKChunk) == 0;
  const bool per_row = (scale_cols == 1);
  if (k_full && per_row) {
    // Byte scales have one scale column at K = 32 only, never a whole step.
    if constexpr (!std::is_same_v<ScaleT, uint8_t>) {
      fp8_block_tc_kernel<Warps, RowTiles, TokenGroups, kOneToken,
                          true, true, ScaleT>
          <<<grid, Warps * 32, 0, stream>>>(codes, scales, input, bias, output,
                                            desc->m, desc->n, desc->k, block_n,
                                            scale_cols, kb_shift);
    }
  } else if (k_full) {
    fp8_block_tc_kernel<Warps, RowTiles, TokenGroups, kOneToken,
                        true, false, ScaleT>
        <<<grid, Warps * 32, 0, stream>>>(codes, scales, input, bias, output,
                                          desc->m, desc->n, desc->k, block_n,
                                          scale_cols, kb_shift);
  } else if (per_row) {
    fp8_block_tc_kernel<Warps, RowTiles, TokenGroups, kOneToken,
                        false, true, ScaleT>
        <<<grid, Warps * 32, 0, stream>>>(codes, scales, input, bias, output,
                                          desc->m, desc->n, desc->k, block_n,
                                          scale_cols, kb_shift);
  } else {
    fp8_block_tc_kernel<Warps, RowTiles, TokenGroups, kOneToken,
                        false, false, ScaleT>
        <<<grid, Warps * 32, 0, stream>>>(codes, scales, input, bias, output,
                                          desc->m, desc->n, desc->k, block_n,
                                          scale_cols, kb_shift);
  }
  return onecat::sm70::check_kernel_launch("fp8_block_tc_kernel");
}

}  // namespace
}  // namespace onecat::sm70::fp8_detail

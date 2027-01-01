// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) kernels of ONECAT_LAYOUT_FP8_MX32: the m16n8k8 decode GEMM,
// the CUDA-core GEMV for small weights and unaligned pointers, and the
// dequantiser in front of cuBLAS.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0. No HMMA.884.
//
// Tensor-core GEMM. Weights are the MMA operand A (16 rows x 8 K), activations
// the operand B (8 K x 8 tokens). Lane (g, t) = (lane >> 2, lane & 3) holds 8
// contiguous code bytes of the weight rows g and g + 8 and the 8 halves of the
// same K range of token g. MMA step s multiplies the K pairs s of the four
// lanes of a row, so four steps are the dot product over the 32 K the four
// lanes hold, with K permuted inside it. Those 32 K lie under ONE scale byte,
// so the factor applies to the FP32 sum of the four steps, per weight row. C
// fragment: c0 c1 = weight row g, tokens 2t and 2t + 1; c2 c3 = weight row
// g + 8. The K loop advances in whole 128-K steps without a mask; what K leaves
// behind the last whole step is one tail step, in which nothing is loaded for
// the groups behind the end of K.
//
// grid.y counts CTA columns of tokens. Along x a CTA takes every gridDim.x-th
// 16-row weight tile, so a launch has no more CTAs than the device holds at
// once while its token columns are fewer than those.
//
// Rows are independent of the call they are part of: the order in which the K
// products of one output are summed depends on N, K and the SM count only,
// never on M, so a row has the same bytes at every M of the weights the tensor
// cores serve. One row is served by them too, so that a decode step has the
// bytes of that row in a verify step; on a long K in whole 128-K steps it has
// a kernel of its own (fp8_mx32_row_sm75_kernel) with the same order.

#include <cuda_fp16.h>

#include <cstdint>

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/fp8_mx32_sm75.h"
#include "runtime/internal.hpp"

namespace onecat::sm75::gemm_detail {
namespace {

using onecat::sm70::e8m0_to_f32;
using onecat::sm70::fp8_e4m3_to_f32;

// Tokens of one MMA column group (the n of mma.m16n8k8).
constexpr int kTokenGroup = 8;
// K under one scale byte.
constexpr int kKBlock = 32;
// Weight rows of one MMA tile.
constexpr int kTileRows = 16;
// Warps of the tensor-core kernel an SM holds at once: 512 threads, which
// leaves a thread the 128 registers the kernel needs.
constexpr int kWarpsPerSm = 16;
// The tensor cores serve a weight of at least this K, or of more than this many
// 16-row tiles per SM. Smaller weights were slower there than on the GEMV for
// some sizes and keep the GEMV at every M of the direct path (the choice
// between the two does not depend on M).
constexpr int kWaveTilesPerSm = 2;
constexpr int kSmallMinK = 2048;
// Past 16 rows the CUDA-core GEMV loses to cuBLAS. The tensor cores stay ahead
// of it on whole 128-K steps with word-aligned scales; a weight of few outputs
// only up to this K (a grid of few CTAs reads the whole K in each of them), one
// of this many outputs on at every K.
constexpr int kRowsAnyOutputsMaxK = 2048;
constexpr int kRowsLongKMinOutputs = 128;
// One row on whole 128-K steps with word-aligned scales takes the one-row
// kernel from this K on: fewer streams of the weight at a time there (timed on
// RTX 8000).
constexpr int kRowKernelMinK = 2048;
// Weight tiles of one CTA of that kernel.
constexpr int kRowKernelTiles = 2;

// 32-K groups per iteration of the K loop of a warp (128 K).
constexpr int kBlocksPerStep = 4;

// Four half2 pairs of 8 contiguous K (pair s = K 2s, 2s + 1), divided by
// kFp8UnscaledGain. The kernels fold that factor into the block scale: E8M0
// bytes 247 to 254 make the product infinite, and a block whose partial sum is
// exactly zero then gives NaN; weights are nowhere near.
struct BlockPairs {
  uint32_t pair[4];
};

__device__ __forceinline__ BlockPairs expand_block(const uint2 codes) {
  BlockPairs pairs;
  fp8x4_to_h2x2_unscaled(codes.x, pairs.pair[0], pairs.pair[1]);
  fp8x4_to_h2x2_unscaled(codes.y, pairs.pair[2], pairs.pair[3]);
  return pairs;
}

// block = (weight rows g, g + 8) x (tokens) over the 32 K of one group,
// unscaled: four MMAs. `x` is the lane's 8 halves of the group (pair s = word
// s).
__device__ __forceinline__ void mma_block(float (&block)[4],
                                          const BlockPairs& row_g,
                                          const BlockPairs& row_g8,
                                          const uint4 x) {
  mma_m16n8k8_f16_f32(block[0], block[1], block[2], block[3], row_g.pair[0],
                      row_g8.pair[0], x.x);
  mma_m16n8k8_f16_f32(block[0], block[1], block[2], block[3], row_g.pair[1],
                      row_g8.pair[1], x.y);
  mma_m16n8k8_f16_f32(block[0], block[1], block[2], block[3], row_g.pair[2],
                      row_g8.pair[2], x.z);
  mma_m16n8k8_f16_f32(block[0], block[1], block[2], block[3], row_g.pair[3],
                      row_g8.pair[3], x.w);
}

// The factors of the `Blocks` groups of a stage for one weight row: single
// scales, converted as they are loaded.
template <int Blocks, bool kScaleWords>
struct StageFactors {
  float value[Blocks];

  __device__ __forceinline__ void load(int u, const uint8_t* row, int col) {
    value[u] = e8m0_to_f32(__ldg(row + col)) * kFp8UnscaledGain;
  }
  __device__ __forceinline__ float operator[](int u) const { return value[u]; }
};

// The four E8M0 bytes of a step as one word, converted where they are used: a
// stage in flight holds one register per weight row instead of four.
template <int Blocks>
struct StageFactors<Blocks, true> {
  static_assert(Blocks == kBlocksPerStep);
  uint32_t word;

  __device__ __forceinline__ void load_step(const uint8_t* row, int kb) {
    word = __ldg(reinterpret_cast<const uint32_t*>(row + kb));
  }
  __device__ __forceinline__ float operator[](int u) const {
    return e8m0_to_f32(static_cast<uint8_t>(word >> (8 * u))) *
           kFp8UnscaledGain;
  }
};

// Warps: warps splitting K; TokenGroups: 8-token groups per CTA; kScaleWords:
// whole steps and a word-aligned scale base, so the four scale bytes of a step
// are one load. `scales` is [N, K / 32].
template <int Warps, int TokenGroups, bool kScaleWords>
__global__
__launch_bounds__(Warps * 32, kWarpsPerSm / Warps) void fp8_mx32_tc_sm75_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k) {
  constexpr int kRows = kTileRows;
  constexpr int kTokens = kTokenGroup * TokenGroups;
  // 32-K groups a lane loads and multiplies at a time: the step of one token
  // group, half a step of two, whose second set of activations and sums takes
  // the registers of the other half (128 per thread under the launch bounds).
  // The groups of a step are summed in the same order either way. Scale words
  // leave the registers for the whole step.
  constexpr int kStageBlocks =
      kScaleWords ? kBlocksPerStep : kBlocksPerStep / TokenGroups;
  __shared__ float partials[Warps][kTokens][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  // 32-K blocks of K (K is a multiple of 32), which is the width of the scale
  // grid, and those of them in whole 128-K steps.
  const int blocks_k = k / kKBlock;
  const int whole_blocks = k / (kBlocksPerStep * kKBlock) * kBlocksPerStep;
  const int tiles = (n + kRows - 1) / kRows;
  const int tile_stride = static_cast<int>(gridDim.x);
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;

  for (int tile = static_cast<int>(blockIdx.x); tile < tiles;
       tile += tile_stride) {
    const int row0 = tile * kRows;

    const int row_lo = min(row0 + g, n - 1);
    const int row_hi = min(row0 + g + 8, n - 1);
    const uint8_t* w_lo = codes + static_cast<size_t>(row_lo) * k;
    const uint8_t* w_hi = codes + static_cast<size_t>(row_hi) * k;
    const uint8_t* s_lo = scales + static_cast<size_t>(row_lo) * blocks_k;
    const uint8_t* s_hi = scales + static_cast<size_t>(row_hi) * blocks_k;
    const uint4* x_ptr[TokenGroups];
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      const int token = min(token0 + 8 * group + g, m - 1);
      x_ptr[group] = reinterpret_cast<const uint4*>(
          input + static_cast<size_t>(token) * k);
    }

    float total[TokenGroups][4];
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      total[group][0] = total[group][1] = 0.0f;
      total[group][2] = total[group][3] = 0.0f;
    }

    // Software pipeline: the weight and scale loads of the next stage are in
    // flight while the MMAs of the current one run. A stage is kStageBlocks
    // MMA groups from group `kb` of a step on; what the tail step does not
    // load stays zero.
    struct Stage {
      uint2 q_lo[kStageBlocks], q_hi[kStageBlocks];
      StageFactors<kStageBlocks, kScaleWords> f_lo, f_hi;
    };
    auto load_stage = [&](Stage& stage, int kb) {
      if constexpr (kScaleWords) {  // no tail step
        stage.f_lo.load_step(s_lo, kb);
        stage.f_hi.load_step(s_hi, kb);
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          const int at = 4 * (kb + u) + t;
          stage.q_lo[u] = __ldcs(reinterpret_cast<const uint2*>(w_lo) + at);
          stage.q_hi[u] = __ldcs(reinterpret_cast<const uint2*>(w_hi) + at);
        }
      } else if (kb < whole_blocks) {
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          stage.f_lo.load(u, s_lo, kb + u);
          stage.f_hi.load(u, s_hi, kb + u);
          const int at = 4 * (kb + u) + t;
          stage.q_lo[u] = __ldcs(reinterpret_cast<const uint2*>(w_lo) + at);
          stage.q_hi[u] = __ldcs(reinterpret_cast<const uint2*>(w_hi) + at);
        }
      } else {
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          // kb + u < blocks_k for every lane (K is a multiple of 32); in this
          // form the eight-warp kernel needs no stack.
          const int at = 4 * (kb + u) + t;
          if (8 * at < k) {
            stage.f_lo.load(u, s_lo, kb + u);
            stage.f_hi.load(u, s_hi, kb + u);
            stage.q_lo[u] = __ldcs(reinterpret_cast<const uint2*>(w_lo) + at);
            stage.q_hi[u] = __ldcs(reinterpret_cast<const uint2*>(w_hi) + at);
          }
        }
      }
    };
    // The activations are shared by every CTA of the column and stay in L1/L2;
    // they are loaded once per stage, ahead of the next stage's weight loads,
    // so only the weights and scales are held twice. x[u] is the lane's 8
    // halves of the K its codes of group u of the stage cover.
    auto load_x = [&](uint4(&x)[kStageBlocks][TokenGroups], int kb) {
#pragma unroll
      for (int u = 0; u < kStageBlocks; ++u) {
        const int at = 4 * (kb + u) + t;
        const bool in_k = kScaleWords || kb + u < blocks_k;
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          x[u][group] =
              in_k ? __ldg(x_ptr[group] + at) : make_uint4(0, 0, 0, 0);
        }
      }
    };
    auto consume_stage = [&](const Stage& stage,
                             const uint4(&x)[kStageBlocks][TokenGroups]) {
#pragma unroll
      for (int u = 0; u < kStageBlocks; ++u) {
        const BlockPairs lo = expand_block(stage.q_lo[u]);
        const BlockPairs hi = expand_block(stage.q_hi[u]);
        const float f_lo = stage.f_lo[u];
        const float f_hi = stage.f_hi[u];
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          float block[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_block(block, lo, hi, x[u][group]);
          total[group][0] = fmaf(block[0], f_lo, total[group][0]);
          total[group][1] = fmaf(block[1], f_lo, total[group][1]);
          total[group][2] = fmaf(block[2], f_hi, total[group][2]);
          total[group][3] = fmaf(block[3], f_hi, total[group][3]);
        }
      }
    };

    constexpr int kStride = Warps * kBlocksPerStep;
    int kb = warp * kBlocksPerStep;
    if (kb < blocks_k) {
      Stage current{};
      load_stage(current, kb);
      for (; kb < blocks_k; kb += kStride) {
#pragma unroll
        for (int first = 0; first < kBlocksPerStep; first += kStageBlocks) {
          uint4 x[kStageBlocks][TokenGroups];
          load_x(x, kb + first);
          // The stage behind this one: the rest of the step, or the first of
          // the warp's next step.
          const int ahead = first + kStageBlocks < kBlocksPerStep
                                ? kb + first + kStageBlocks
                                : kb + kStride;
          Stage next{};
          if (ahead < blocks_k) load_stage(next, ahead);
          consume_stage(current, x);
          current = next;
        }
      }
    }

#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      partials[warp][8 * group + 2 * t][g] = total[group][0];
      partials[warp][8 * group + 2 * t + 1][g] = total[group][1];
      partials[warp][8 * group + 2 * t][g + 8] = total[group][2];
      partials[warp][8 * group + 2 * t + 1][g + 8] = total[group][3];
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
        if (bias != nullptr) sum += __half2float(__ldg(bias + col));
        output[static_cast<size_t>(out_token) * n + col] = __float2half_rn(sum);
      }
    }
    // The partial sums are read before the next tile of the CTA writes them.
    if (tile + tile_stride < tiles) __syncthreads();
  }
}

template <int Warps, int TokenGroups, bool kScaleWords>
OnecatStatus launch_tc_variant(const OnecatGemmFp8Desc* desc, int sm_count,
                               cudaStream_t stream) {
  const int tiles = ceil_div(desc->n, kTileRows);
  const int token_columns = ceil_div(desc->m, kTokenGroup * TokenGroups);
  // A token column gets no more CTAs than its share of those the device holds
  // at once, and as few as take the same number of tiles each. CTAs of a larger
  // grid wait for a free SM and then run behind the others on their own.
  const int resident = sm_count * (kWarpsPerSm / Warps);
  const int column_share =
      resident > token_columns ? resident / token_columns : 1;
  const int tiles_per_cta = ceil_div(tiles, column_share);
  const dim3 grid(static_cast<unsigned>(ceil_div(tiles, tiles_per_cta)),
                  static_cast<unsigned>(token_columns));
  fp8_mx32_tc_sm75_kernel<Warps, TokenGroups, kScaleWords>
      <<<grid, Warps * 32, 0, stream>>>(
          static_cast<const uint8_t*>(desc->weight_codes),
          static_cast<const uint8_t*>(desc->weight_scales),
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, desc->n, desc->k);
  return check_kernel_launch("fp8_mx32_tc_sm75_kernel");
}

// Whole 128-K steps and a scale base on a word boundary: every row then holds a
// multiple of four bytes, so no word reaches past it, and the kernel loads the
// four scales of a step as one word.
bool scale_words(const OnecatGemmFp8Desc* desc) {
  return desc->k % (4 * kKBlock) == 0 &&
         (reinterpret_cast<uintptr_t>(desc->weight_scales) & 3u) == 0u;
}

template <int Warps, int TokenGroups>
OnecatStatus launch_tc_loads(const OnecatGemmFp8Desc* desc, int sm_count,
                             cudaStream_t stream) {
  return scale_words(desc) ? launch_tc_variant<Warps, TokenGroups, true>(
                                 desc, sm_count, stream)
                           : launch_tc_variant<Warps, TokenGroups, false>(
                                 desc, sm_count, stream);
}

OnecatStatus launch_tc(const OnecatGemmFp8Desc* desc, int sm_count,
                       cudaStream_t stream) {
  // 8 warps while the 16-row tiles give every SM at most one CTA, so that two
  // warps of a CTA share each half of the K range; else 4. The warps fix the
  // summation order and do not depend on M.
  const bool few_tiles = ceil_div(desc->n, kTileRows) <= sm_count;
  const bool two_groups = desc->m > kTokenGroup;
  if (few_tiles) {
    return two_groups ? launch_tc_loads<8, 2>(desc, sm_count, stream)
                      : launch_tc_loads<8, 1>(desc, sm_count, stream);
  }
  return two_groups ? launch_tc_loads<4, 2>(desc, sm_count, stream)
                    : launch_tc_loads<4, 1>(desc, sm_count, stream);
}

// One row: the kernel above with the one token column it needs, and
// kRowKernelTiles weight tiles per CTA, which every warp works through step by
// step (the activations of a step are loaded once for all of them). Per output
// the 32-K groups are summed in the order of the kernel above with the same
// warps. Whole 128-K steps and a word-aligned scale base only.
template <int Warps>
__global__
__launch_bounds__(Warps * 32, kWarpsPerSm / Warps)
    void fp8_mx32_row_sm75_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int n, int k) {
  constexpr int kRows = kTileRows;
  constexpr int kCtaRows = kRowKernelTiles * kRows;
  __shared__ float partials[Warps][kCtaRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int blocks_k = k / kKBlock;
  const int units = (n + kCtaRows - 1) / kCtaRows;
  const int unit_stride = static_cast<int>(gridDim.x);
  const int steps = (blocks_k / kBlocksPerStep - warp + Warps - 1) / Warps;

  for (int unit = static_cast<int>(blockIdx.x); unit < units;
       unit += unit_stride) {
    const int row0 = unit * kCtaRows;
    const uint2* w_lo[kRowKernelTiles];
    const uint2* w_hi[kRowKernelTiles];
    const uint8_t* s_lo[kRowKernelTiles];
    const uint8_t* s_hi[kRowKernelTiles];
#pragma unroll
    for (int i = 0; i < kRowKernelTiles; ++i) {
      const int row_lo = min(row0 + i * kRows + g, n - 1);
      const int row_hi = min(row0 + i * kRows + g + 8, n - 1);
      w_lo[i] = reinterpret_cast<const uint2*>(
                    codes + static_cast<size_t>(row_lo) * k) + t;
      w_hi[i] = reinterpret_cast<const uint2*>(
                    codes + static_cast<size_t>(row_hi) * k) + t;
      s_lo[i] = scales + static_cast<size_t>(row_lo) * blocks_k;
      s_hi[i] = scales + static_cast<size_t>(row_hi) * blocks_k;
    }
    // Every lane supplies the one row as its token: column 0 of the fragments
    // of t = 0 (acc 0: weight row g, acc 2: row g + 8) is the output.
    const uint4* x_ptr = reinterpret_cast<const uint4*>(input) + t;
    float total[kRowKernelTiles][2] = {};

    // One stage is a tile's 128-K step: its codes and scale words are loaded
    // together and then consumed, the activations once per step for all tiles.
    struct Load {
      uint2 q_lo[kBlocksPerStep], q_hi[kBlocksPerStep];
      uint32_t word_lo, word_hi;
    };
    auto load = [&](Load& stage, int kb, int tile) {
      stage.word_lo = __ldg(reinterpret_cast<const uint32_t*>(s_lo[tile] + kb));
      stage.word_hi = __ldg(reinterpret_cast<const uint32_t*>(s_hi[tile] + kb));
#pragma unroll
      for (int u = 0; u < kBlocksPerStep; ++u) {
        stage.q_lo[u] = __ldcs(w_lo[tile] + 4 * (kb + u));
        stage.q_hi[u] = __ldcs(w_hi[tile] + 4 * (kb + u));
      }
    };
    const int stages = steps * kRowKernelTiles;
    Load stage{};
    for (int step = 0; step < steps; ++step) {
      const int kb = (warp + step * Warps) * kBlocksPerStep;
      uint4 x[kBlocksPerStep];
#pragma unroll
      for (int u = 0; u < kBlocksPerStep; ++u) {
        x[u] = __ldg(x_ptr + 4 * (kb + u));
      }
#pragma unroll
      for (int tile = 0; tile < kRowKernelTiles; ++tile) {
        // True for every stage a warp runs. Keep it: behind the test the
        // compiler holds a stage in registers across the loop (120 instead
        // of 96), and one row is 1 to 5 % faster (timed on RTX 8000).
        if (step * kRowKernelTiles + tile < stages) {
          load(stage, kb, tile);
        }
#pragma unroll
        for (int u = 0; u < kBlocksPerStep; ++u) {
          const BlockPairs lo = expand_block(stage.q_lo[u]);
          const BlockPairs hi = expand_block(stage.q_hi[u]);
          const float f_lo =
              e8m0_to_f32(static_cast<uint8_t>(stage.word_lo >> (8 * u))) *
              kFp8UnscaledGain;
          const float f_hi =
              e8m0_to_f32(static_cast<uint8_t>(stage.word_hi >> (8 * u))) *
              kFp8UnscaledGain;
          float block[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_block(block, lo, hi, x[u]);
          total[tile][0] = fmaf(block[0], f_lo, total[tile][0]);
          total[tile][1] = fmaf(block[2], f_hi, total[tile][1]);
        }
      }
    }

    if (t == 0) {
#pragma unroll
      for (int i = 0; i < kRowKernelTiles; ++i) {
        partials[warp][i * kRows + g] = total[i][0];
        partials[warp][i * kRows + g + 8] = total[i][1];
      }
    }
    __syncthreads();
    for (int e = tid; e < kCtaRows; e += Warps * 32) {
      const int col = row0 + e;
      if (col < n) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) sum += partials[w][e];
        if (bias != nullptr) sum += __half2float(__ldg(bias + col));
        output[col] = __float2half_rn(sum);
      }
    }
    // The partial sums are read before the next unit of the CTA writes them.
    if (unit + unit_stride < units) __syncthreads();
  }
}

template <int Warps>
OnecatStatus launch_row_variant(const OnecatGemmFp8Desc* desc, int sm_count,
                                cudaStream_t stream) {
  const int units = ceil_div(desc->n, kRowKernelTiles * kTileRows);
  // Two CTAs per SM at most, each with as few units as the others.
  const int units_per_cta = ceil_div(units, 2 * sm_count);
  fp8_mx32_row_sm75_kernel<Warps>
      <<<ceil_div(units, units_per_cta), Warps * 32, 0, stream>>>(
          static_cast<const uint8_t*>(desc->weight_codes),
          static_cast<const uint8_t*>(desc->weight_scales),
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->n, desc->k);
  return check_kernel_launch("fp8_mx32_row_sm75_kernel");
}

OnecatStatus launch_row(const OnecatGemmFp8Desc* desc, int sm_count,
                        cudaStream_t stream) {
  // The warps fix the summation order: the rule of launch_tc over 16-row tiles.
  return ceil_div(desc->n, kTileRows) <= sm_count
             ? launch_row_variant<8>(desc, sm_count, stream)
             : launch_row_variant<4>(desc, sm_count, stream);
}

// The four E8M0-scaled weights of one code word.
__device__ __forceinline__ void weights_x4(uint32_t codes, float scale,
                                           float (&w)[4]) {
  uint32_t h01, h23;
  fp8x4_to_h2x2_unscaled(codes, h01, h23);
  const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
  const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23));
  w[0] = f01.x * scale;
  w[1] = f01.y * scale;
  w[2] = f23.x * scale;
  w[3] = f23.y * scale;
}

__device__ __forceinline__ float dot8(uint4 av, const float (&lo)[4],
                                      const float (&hi)[4]) {
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(a01.x, lo[0], a01.y * lo[1]);
  s = fmaf(a23.x, lo[2], s);
  s = fmaf(a23.y, lo[3], s);
  s = fmaf(a45.x, hi[0], s);
  s = fmaf(a45.y, hi[1], s);
  s = fmaf(a67.x, hi[2], s);
  s = fmaf(a67.y, hi[3], s);
  return s;
}

// GEMV of MaxM rows per warp and output column: codes 8-byte and input 16-byte
// aligned. One row multiplies the unscaled weights and applies the scale to the
// sum of 8 products; several rows share the scaled weights.
template <int MaxM>
__global__ __launch_bounds__(128, 4) void fp8_mx32_gemv_vec8_sm75_kernel(
    const half* __restrict__ input, const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * (blockDim.x >> 5) + warp;
  if (col >= n) return;

  const int k_vec = k >> 3;
  const uint2* w_row =
      reinterpret_cast<const uint2*>(codes) + static_cast<size_t>(col) * k_vec;
  const uint8_t* s_row = scales + static_cast<size_t>(col) * (k / kKBlock);
  const float bval =
      (lane == 0 && bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;

  const int row_stride = static_cast<int>(gridDim.y) * MaxM;
  for (int row_base = static_cast<int>(blockIdx.y) * MaxM; row_base < m;
       row_base += row_stride) {
    const int rows = min(m - row_base, MaxM);
    const uint4* a = reinterpret_cast<const uint4*>(
        input + static_cast<size_t>(row_base) * k);
    float acc[MaxM];
#pragma unroll
    for (int r = 0; r < MaxM; ++r) acc[r] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
      const uint2 q = __ldcs(w_row + kv);
      const float scale =
          e8m0_to_f32(__ldg(s_row + (kv >> 2))) * kFp8UnscaledGain;
      float lo[4], hi[4];
      if constexpr (MaxM == 1) {
        weights_x4(q.x, 1.0f, lo);
        weights_x4(q.y, 1.0f, hi);
        acc[0] = fmaf(dot8(__ldg(a + kv), lo, hi), scale, acc[0]);
      } else {
        weights_x4(q.x, scale, lo);
        weights_x4(q.y, scale, hi);
#pragma unroll
        for (int r = 0; r < MaxM; ++r) {
          if (r < rows) {
            acc[r] +=
                dot8(__ldg(a + static_cast<size_t>(r) * k_vec + kv), lo, hi);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < MaxM; ++r) {
      if (r < rows) {
        const float sum = warp_reduce_sum(acc[r]);
        if (lane == 0) {
          output[static_cast<size_t>(row_base + r) * n + col] =
              __float2half_rn(sum + bval);
        }
      }
    }
  }
}

// GEMV of codes or an input off their vector boundary.
__global__ void fp8_mx32_gemv_scalar_sm75_kernel(
    const half* __restrict__ input, const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * (blockDim.x >> 5) + warp;
  if (col >= n) return;

  const uint8_t* w_row = codes + static_cast<size_t>(col) * k;
  const uint8_t* s_row = scales + static_cast<size_t>(col) * (k / kKBlock);
  const float bval =
      (lane == 0 && bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;

  for (int row = static_cast<int>(blockIdx.y); row < m;
       row += static_cast<int>(gridDim.y)) {
    const half* a_row = input + static_cast<size_t>(row) * k;
    float acc = 0.0f;
    for (int ki = lane; ki < k; ki += 32) {
      const float w =
          fp8_e4m3_to_f32(w_row[ki]) * e8m0_to_f32(__ldg(s_row + (ki >> 5)));
      acc = fmaf(__half2float(a_row[ki]), w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      output[static_cast<size_t>(row) * n + col] = __float2half_rn(acc + bval);
    }
  }
}

OnecatStatus launch_gemv(const OnecatGemmFp8Desc* desc, cudaStream_t stream) {
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const auto* input = static_cast<const half*>(desc->input);
  const auto* codes = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* scales = static_cast<const uint8_t*>(desc->weight_scales);
  const auto* bias = static_cast<const half*>(desc->bias);
  auto* output = static_cast<half*>(desc->output);
  const int threads = (n < 256) ? 32 : 128;
  const int columns = ceil_div(n, threads >> 5);
  const bool aligned = (reinterpret_cast<uintptr_t>(codes) & 7u) == 0u &&
                       (reinterpret_cast<uintptr_t>(input) & 15u) == 0u;

  if (!aligned) {
    const dim3 grid(columns, m < 65535 ? m : 65535);
    fp8_mx32_gemv_scalar_sm75_kernel<<<grid, threads, 0, stream>>>(
        input, codes, scales, bias, output, m, n, k);
  } else if (m == 1) {
    fp8_mx32_gemv_vec8_sm75_kernel<1><<<columns, threads, 0, stream>>>(
        input, codes, scales, bias, output, m, n, k);
  } else if (m <= 4) {
    const dim3 grid(columns, ceil_div(m, 4));
    fp8_mx32_gemv_vec8_sm75_kernel<4><<<grid, threads, 0, stream>>>(
        input, codes, scales, bias, output, m, n, k);
  } else {
    const int gy = ceil_div(m, 8);
    const dim3 grid(columns, gy < 65535 ? gy : 65535);
    fp8_mx32_gemv_vec8_sm75_kernel<8><<<grid, threads, 0, stream>>>(
        input, codes, scales, bias, output, m, n, k);
  }
  return check_kernel_launch("fp8_mx32_gemv_sm75_kernel");
}

__global__ __launch_bounds__(256, 4) void fp8_mx32_dequant_vec8_sm75_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    half* __restrict__ out, int n_offset, int n_count, int k) {
  const int k_vec = k >> 3;
  const uint2* w = reinterpret_cast<const uint2*>(codes);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);
  const int kv = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (kv >= k_vec) return;

  for (int local_row = static_cast<int>(blockIdx.y); local_row < n_count;
       local_row += static_cast<int>(gridDim.y)) {
    const int row = n_offset + local_row;
    const float scale =
        e8m0_to_f32(__ldg(scales + static_cast<size_t>(row) * (k / kKBlock) +
                          (kv >> 2))) *
        kFp8UnscaledGain;
    const uint2 q = __ldcs(w + static_cast<size_t>(row) * k_vec + kv);
    float lo[4], hi[4];
    weights_x4(q.x, scale, lo);
    weights_x4(q.y, scale, hi);
    const half2 o01 = __floats2half2_rn(lo[0], lo[1]);
    const half2 o23 = __floats2half2_rn(lo[2], lo[3]);
    const half2 o45 = __floats2half2_rn(hi[0], hi[1]);
    const half2 o67 = __floats2half2_rn(hi[2], hi[3]);
    out_u4[static_cast<size_t>(local_row) * k_vec + kv] =
        make_uint4(*reinterpret_cast<const uint32_t*>(&o01),
                   *reinterpret_cast<const uint32_t*>(&o23),
                   *reinterpret_cast<const uint32_t*>(&o45),
                   *reinterpret_cast<const uint32_t*>(&o67));
  }
}

__global__ void fp8_mx32_dequant_scalar_sm75_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    half* __restrict__ out, int n_offset, int n_count, int k) {
  const size_t total = static_cast<size_t>(n_count) * k;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int local_row = static_cast<int>(idx / static_cast<size_t>(k));
    const int col_k =
        static_cast<int>(idx - static_cast<size_t>(local_row) * k);
    const size_t row = static_cast<size_t>(n_offset) + local_row;
    const float scale =
        e8m0_to_f32(__ldg(scales + row * (k / kKBlock) + (col_k >> 5)));
    out[idx] = __float2half_rn(fp8_e4m3_to_f32(codes[row * k + col_k]) * scale);
  }
}

// Whether the tensor cores take the weight and the pointers of a call.
bool tensor_cores_take(const OnecatGemmFp8Desc* desc, int sm_count) {
  const bool aligned16 =
      (reinterpret_cast<uintptr_t>(desc->weight_codes) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u;
  const bool weight_served =
      desc->k >= kSmallMinK ||
      ceil_div(desc->n, kTileRows) > kWaveTilesPerSm * sm_count;
  return aligned16 && weight_served;
}

}  // namespace

bool mx32_direct_rows_sm75(const OnecatGemmFp8Desc* desc, int sm_count) {
  if ((reinterpret_cast<uintptr_t>(desc->input) & 15u) != 0u) return true;
  return tensor_cores_take(desc, sm_count) && scale_words(desc) &&
         (desc->k <= kRowsAnyOutputsMaxK || desc->n >= kRowsLongKMinOutputs);
}

OnecatStatus launch_fp8_mx32_direct_sm75(const OnecatGemmFp8Desc* desc,
                                         int sm_count, cudaStream_t stream) {
  // grid.y of the tensor-core launch counts CTA columns of 16 tokens.
  const bool rows_served = desc->m >= 1 && desc->m <= 2 * kTokenGroup * 65535;
  if (tensor_cores_take(desc, sm_count) && rows_served) {
    if (desc->m == 1 && desc->k >= kRowKernelMinK && scale_words(desc)) {
      return launch_row(desc, sm_count, stream);
    }
    return launch_tc(desc, sm_count, stream);
  }
  return launch_gemv(desc, stream);
}

OnecatStatus launch_fp8_mx32_dequant_sm75(const uint8_t* codes,
                                          const uint8_t* scales, half* out,
                                          int n_offset, int n_count, int k,
                                          cudaStream_t stream) {
  if ((reinterpret_cast<uintptr_t>(codes) & 7u) == 0u &&
      (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
    const dim3 grid(static_cast<unsigned>(ceil_div(k >> 3, 256)),
                    static_cast<unsigned>(n_count < 65535 ? n_count : 65535));
    fp8_mx32_dequant_vec8_sm75_kernel<<<grid, 256, 0, stream>>>(
        codes, scales, out, n_offset, n_count, k);
  } else {
    const size_t blocks =
        ceil_div<size_t>(static_cast<size_t>(n_count) * k, 256u);
    fp8_mx32_dequant_scalar_sm75_kernel<<<
        static_cast<unsigned>(blocks < 65535u ? blocks : 65535u), 256, 0,
        stream>>>(codes, scales, out, n_offset, n_count, k);
  }
  return check_kernel_launch("fp8_mx32_dequant_sm75_kernel");
}

}  // namespace onecat::sm75::gemm_detail

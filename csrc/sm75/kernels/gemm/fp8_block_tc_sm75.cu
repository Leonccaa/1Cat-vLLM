// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Block-scaled FP8 tensor-core decode GEMM on mma.sync.m16n8k8 (Turing).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
//
// Weights are the MMA operand A (16 rows x 8 K), activations the operand B
// (8 K x 8 tokens). Lane (g, t) = (lane >> 2, lane & 3) holds 8 contiguous
// code bytes of the weight rows g and g + 8 and the 8 halves of the same K
// range of token g. MMA step s multiplies the K pairs s of the four lanes of a
// row, so four steps are the dot product over the 32 K the four lanes hold,
// with K permuted inside it. Those 32 K lie under ONE scale, so the factor
// applies to the FP32 sum of the four steps, per weight row. C fragment: c0 c1
// = weight row g, tokens 2t and 2t + 1; c2 c3 = weight row g + 8.
//  * narrow loads: the 32 K are one 32-K group; lane t reads its bytes
//    [8t, 8t + 8).
//  * wide loads (a scale covers at least 64 K): lane t reads the 16 bytes
//    [16t, 16t + 16) of a 64-K pair of groups in one load, four lanes read 64
//    contiguous bytes of a row; the two halves of the load are two MMA groups
//    that each span the pair.
// The K loop advances in whole 128-K steps without a mask; what K leaves
// behind the last whole step is one tail step with narrow loads, in which a
// lane behind the end of K loads nothing (K ends on a 16-K chunk, so the last
// 32-K group may be half filled).
//
// grid.y counts CTA columns of tokens. Along x a CTA takes every gridDim.x-th
// 16-row weight tile (fp8_block_grid).

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/fp8_block_tc_sm75.h"
#include "runtime/internal.hpp"

namespace onecat::sm75::gemm_detail {
namespace {

// 32-K groups per iteration of the K loop of a warp (128 K).
constexpr int kBlocksPerStep = 4;

// Four half2 pairs of 8 contiguous K (pair s = K 2s, 2s + 1), divided by
// onecat::sm75::kFp8UnscaledGain.
struct BlockPairs {
  uint32_t pair[4];
};

__device__ __forceinline__ BlockPairs expand_block(const uint2 codes) {
  BlockPairs p;
  onecat::sm75::fp8x4_to_h2x2_unscaled(codes.x, p.pair[0], p.pair[1]);
  onecat::sm75::fp8x4_to_h2x2_unscaled(codes.y, p.pair[2], p.pair[3]);
  return p;
}

// block = (weight rows g, g + 8) x (tokens) over the 32 K of one group,
// unscaled: four MMAs. `x` is the lane's 8 halves of the group (pair s = word
// s).
__device__ __forceinline__ void mma_block(float (&block)[4],
                                          const BlockPairs& row_g,
                                          const BlockPairs& row_g8,
                                          const uint4 x) {
  const uint32_t xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    onecat::sm75::mma_m16n8k8_f16_f32(block[0], block[1], block[2], block[3],
                                      row_g.pair[s], row_g8.pair[s], xs[s]);
  }
}

// Warps: warps splitting K; TokenGroups: 8-token groups per CTA; kWide: wide
// loads in the whole steps (see the head; needs a scale per 64 K or more).
// `scales` is the FP32 grid with `scale_cols` columns, a scale row per
// `block_n` weight rows; `kb_shift` as fp8_block_kb_shift.
template <int Warps, int TokenGroups, bool kWide>
__global__ __launch_bounds__(Warps * 32, kFp8BlockWarpsPerSm / Warps) void
fp8_block_tc_sm75_kernel(const uint8_t* __restrict__ codes,
                         const float* __restrict__ scales,
                         const half* __restrict__ input,
                         const half* __restrict__ bias,
                         half* __restrict__ output, int m, int n, int k,
                         int block_n, int scale_cols, int kb_shift) {
  constexpr int kRows = kFp8BlockTileRows;
  constexpr int kTokens = kFp8BlockTokenGroup * TokenGroups;
  // 32-K groups a lane loads and multiplies at a time: the step of one token
  // group, half a step of two, whose second set of activations and sums takes
  // the registers of the other half (128 per thread under the launch bounds).
  // The groups of a step are summed in the same order either way.
  constexpr int kStageBlocks = kBlocksPerStep / TokenGroups;
  __shared__ float partials[Warps][kTokens][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  // 32-K blocks of K (the last one may be half filled) and those of them in
  // whole 128-K steps.
  const int blocks_k = (k + kFp8BlockKGroup - 1) / kFp8BlockKGroup;
  const int whole_blocks =
      k / (kBlocksPerStep * kFp8BlockKGroup) * kBlocksPerStep;
  const int tiles = fp8_block_tiles(n);
  const int tile_stride = static_cast<int>(gridDim.x);
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;

  for (int tile = static_cast<int>(blockIdx.x); tile < tiles;
       tile += tile_stride) {
    const int row0 = tile * kRows;

    const int row_lo = row0 + g;
    const int row_hi = row0 + g + 8;
    const uint8_t* w_lo = codes + static_cast<size_t>(row_lo) * k;
    const uint8_t* w_hi = codes + static_cast<size_t>(row_hi) * k;
    const float* s_lo =
        scales + static_cast<size_t>(row_lo / block_n) * scale_cols;
    const float* s_hi =
        scales + static_cast<size_t>(row_hi / block_n) * scale_cols;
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
      float f_lo[kStageBlocks], f_hi[kStageBlocks];
    };
    auto load_stage = [&](Stage& stage, int kb) {
      if (kb < whole_blocks) {
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          const int scale_col = (kb + u) >> kb_shift;
          stage.f_lo[u] = __ldg(s_lo + scale_col) * onecat::sm75::kFp8UnscaledGain;
          stage.f_hi[u] = __ldg(s_hi + scale_col) * onecat::sm75::kFp8UnscaledGain;
        }
        if constexpr (kWide) {
#pragma unroll
          for (int pair = 0; pair < kStageBlocks / 2; ++pair) {
            const int at = 4 * (kb / 2 + pair) + t;
            const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w_lo) + at);
            const uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w_hi) + at);
            stage.q_lo[2 * pair] = make_uint2(lo.x, lo.y);
            stage.q_lo[2 * pair + 1] = make_uint2(lo.z, lo.w);
            stage.q_hi[2 * pair] = make_uint2(hi.x, hi.y);
            stage.q_hi[2 * pair + 1] = make_uint2(hi.z, hi.w);
          }
        } else {
#pragma unroll
          for (int u = 0; u < kStageBlocks; ++u) {
            const int at = 4 * (kb + u) + t;
            stage.q_lo[u] = __ldcs(reinterpret_cast<const uint2*>(w_lo) + at);
            stage.q_hi[u] = __ldcs(reinterpret_cast<const uint2*>(w_hi) + at);
          }
        }
      } else {
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          const int at = 4 * (kb + u) + t;
          if (kb + u < blocks_k) {
            const int scale_col = (kb + u) >> kb_shift;
            stage.f_lo[u] = __ldg(s_lo + scale_col) * onecat::sm75::kFp8UnscaledGain;
            stage.f_hi[u] = __ldg(s_hi + scale_col) * onecat::sm75::kFp8UnscaledGain;
          }
          if (8 * at < k) {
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
        const int block = kb + u;
        // Wide: the two 8-K halves of lane t's 16 K of a pair are adjacent.
        const int wide_at = 8 * (block >> 1) + 2 * t + (block & 1);
        const int narrow_at = 4 * block + t;
        const bool whole = kb < whole_blocks;
        const int at = (kWide && whole) ? wide_at : narrow_at;
        const bool lane_in_k = whole || 8 * narrow_at < k;
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          x[u][group] =
              lane_in_k ? __ldg(x_ptr[group] + at) : make_uint4(0, 0, 0, 0);
        }
      }
    };
    auto consume_stage = [&](const Stage& stage,
                             const uint4(&x)[kStageBlocks][TokenGroups]) {
#pragma unroll
      for (int u = 0; u < kStageBlocks; ++u) {
        const BlockPairs lo = expand_block(stage.q_lo[u]);
        const BlockPairs hi = expand_block(stage.q_hi[u]);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          float block[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_block(block, lo, hi, x[u][group]);
          total[group][0] = fmaf(block[0], stage.f_lo[u], total[group][0]);
          total[group][1] = fmaf(block[1], stage.f_lo[u], total[group][1]);
          total[group][2] = fmaf(block[2], stage.f_hi[u], total[group][2]);
          total[group][3] = fmaf(block[3], stage.f_hi[u], total[group][3]);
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
      if (out_token < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) sum += partials[w][e / kRows][row];
        if (bias != nullptr) sum += __half2float(__ldg(bias + col));
        output[static_cast<size_t>(out_token) * n + col] =
            __float2half_rn(sum);
      }
    }
    // The partial sums are read before the next tile of the CTA writes them.
    if (tile + tile_stride < tiles) __syncthreads();
  }
}

template <int Warps, int TokenGroups, bool kWide>
OnecatStatus launch_variant(const uint8_t* codes, const float* scales,
                            const half* input, const half* bias, half* output,
                            int m, int n, int k, int block_n, int block_k,
                            int sm_count, cudaStream_t stream) {
  const int token_columns =
      onecat::sm75::ceil_div(m, kFp8BlockTokenGroup * TokenGroups);
  const dim3 grid(static_cast<unsigned>(fp8_block_grid(
                      fp8_block_tiles(n), token_columns, Warps, sm_count)),
                  static_cast<unsigned>(token_columns));
  fp8_block_tc_sm75_kernel<Warps, TokenGroups, kWide>
      <<<grid, Warps * 32, 0, stream>>>(
          codes, scales, input, bias, output, m, n, k, block_n,
          onecat::sm75::ceil_div(k, block_k), fp8_block_kb_shift(k, block_k));
  return onecat::sm75::check_kernel_launch("fp8_block_tc_sm75_kernel");
}

}  // namespace

OnecatStatus launch_fp8_block_tc_sm75(
    const void* input, const void* w_codes, const void* w_scales,
    const void* bias, void* output, int32_t m, int32_t n, int32_t k,
    int32_t block_n, int32_t block_k, int32_t sm_count, cudaStream_t stream) {
  const auto* codes = static_cast<const uint8_t*>(w_codes);
  const auto* scales = static_cast<const float*>(w_scales);
  const auto* in = static_cast<const half*>(input);
  const auto* b = static_cast<const half*>(bias);
  auto* out = static_cast<half*>(output);
  const Fp8BlockShape shape =
      select_fp8_block_shape(m, n, k, block_k, sm_count);
  auto run = [&](auto warps, auto groups) {
    constexpr int W = decltype(warps)::value;
    constexpr int G = decltype(groups)::value;
    return shape.wide_loads
               ? launch_variant<W, G, true>(codes, scales, in, b, out, m, n, k,
                                            block_n, block_k, sm_count, stream)
               : launch_variant<W, G, false>(codes, scales, in, b, out, m, n, k,
                                             block_n, block_k, sm_count,
                                             stream);
  };
  auto by_groups = [&](auto warps) {
    return shape.token_groups == 2
               ? run(warps, std::integral_constant<int, 2>{})
               : run(warps, std::integral_constant<int, 1>{});
  };
  return shape.warps == 8 ? by_groups(std::integral_constant<int, 8>{})
                          : by_groups(std::integral_constant<int, 4>{});
}

}  // namespace onecat::sm75::gemm_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): QPN2 NVFP4 weights as mma.sync.m16n8k8 fragments. Every lane
// loads 16 k of one column of a 32-column tile; the four lanes of a group of
// eight columns exchange nibbles with warp shuffles, so lane (g, t) ends up
// with k = 2t, 2t + 1 of the columns 8n + g, n = 0..3, dequantized by their
// FP8 scales.
#pragma once

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"

#include <cuda_fp16.h>

namespace onecat::sm75::moe_detail {
namespace {

using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::qpn2_lane_from_col;

// Weights of a 32-column tile for m16n8k8 (lane (g, t) holds k = 2t, 2t+1 of
// column g): [8-column sub-tile][k8 block] as half2 (k even, k odd). Two
// neighbouring sub-tiles are the 16 rows of one A fragment.
struct WeightFrag {
  uint32_t v[4][2];
};

struct WeightArgs {
  const uint8_t* qcodes;
  const uint8_t* qscales;
};

// Two E2M1 values (nibbles `n` and `n + 4` of `word`, selected by
// shift = 12 - 4 * n) as half2 times `sc7`.
__device__ __forceinline__ uint32_t e2m1_pair_scaled(uint32_t word, int shift,
                                                     half2 sc7) {
  const uint32_t u = word << shift;
  const uint32_t v = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
  const half2 r = __hmul2(*reinterpret_cast<const half2*>(&v), sc7);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Codes with nibble n = k 2t and nibble n + 4 = k 2t + 1 of column 8n + g, and
// the four FP8 scales of those columns (byte n), into the mma fragment.
__device__ __forceinline__ void dequant_scaled(const uint2& q, uint32_t scale,
                                               WeightFrag& w) {
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(
        static_cast<uint8_t>(scale >> (8 * n)));
    w.v[n][0] = e2m1_pair_scaled(q.x, 12 - 4 * n, sc7);
    w.v[n][1] = e2m1_pair_scaled(q.y, 12 - 4 * n, sc7);
  }
}

// Weight loading. Lane (g = lane >> 2, t = lane & 3) loads the 16 k of column
// 8t + g and its scale; the four lanes of one g then exchange nibbles, so lane
// (g, t) ends up with k = 2t, 2t+1 of the columns 8n + g, n = 0..3.
struct Raw {
  uint2 q;
  uint32_t scale;
};

// QPN2 [tile, group, lane]: the nibbles of a word are k = 0,2,4,6,1,3,5,7.
struct Qpn2Src {
  const uint2* codes;
  const uint8_t* scales;

  __device__ Qpn2Src(const WeightArgs& w, int expert, int n_tiles, int tile,
                     int K, int lane) {
    const size_t groups = static_cast<size_t>(K >> 4);
    const size_t tb = static_cast<size_t>(expert) * n_tiles + tile;
    const size_t off =
        tb * groups * 32 + qpn2_lane_from_col(8 * (lane & 3) + (lane >> 2));
    codes = reinterpret_cast<const uint2*>(w.qcodes) + off;
    scales = w.qscales + off;
  }

  __device__ Raw load_streaming(int group) const {
    return {__ldcs(codes + static_cast<size_t>(group) * 32),
            __ldg(scales + static_cast<size_t>(group) * 32)};
  }

  // Warp-collective.
  __device__ void dequant(const Raw& raw, int lane, WeightFrag& w) const {
    const int shift = 4 * (lane & 3);
    uint2 q = make_uint2(0u, 0u);
    uint32_t scale = 0u;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int src = (lane & ~3) | n;
      const uint32_t x = __shfl_sync(0xffffffffu, raw.q.x, src);
      const uint32_t y = __shfl_sync(0xffffffffu, raw.q.y, src);
      q.x |= ((x >> shift) & 0x000F000Fu) << (4 * n);
      q.y |= ((y >> shift) & 0x000F000Fu) << (4 * n);
      scale |= __shfl_sync(0xffffffffu, raw.scale, src) << (8 * n);
    }
    dequant_scaled(q, scale, w);
  }
};

}  // namespace
}  // namespace onecat::sm75::moe_detail

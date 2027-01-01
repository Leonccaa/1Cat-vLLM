// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): QPN2 NVFP4 weights as mma.sync.m16n8k8 fragments. Every lane
// loads 16 k of one column of a 32-column tile; the four lanes of a group of
// eight columns exchange nibbles with warp shuffles, so lane (g, t) ends up
// with k = 2t, 2t + 1 of the columns 8n + g, n = 0..3, dequantized by their
// FP8 scales, which come from the FP8 raster (`Qpn2Src`) or from six-bit planes
// (`Qpn2PlaneSrc`).
#pragma once

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "kernels/moe/moe_fp4_scales_sm75.cuh"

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

// `dequant_scaled` for four scale bytes that are in one register already. Two
// columns take one conversion (`fp8_e4m3_to_half_pow7` on both halves), which
// is what the plane readers save against their own arithmetic.
__device__ __forceinline__ void dequant_gathered(const uint2& q, uint32_t scale,
                                                 WeightFrag& w) {
  half2 bytes[2];
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(scale, bytes[0], bytes[1]);
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const half2 sc = __hmul2(bytes[pair], __float2half2_rn(32768.0f));
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int n = 2 * pair + k;
      const half one = k == 0 ? __low2half(sc) : __high2half(sc);
      const half2 sc7 = __halves2half2(one, one);
      w.v[n][0] = e2m1_pair_scaled(q.x, 12 - 4 * n, sc7);
      w.v[n][1] = e2m1_pair_scaled(q.y, 12 - 4 * n, sc7);
    }
  }
}

// Weight loading. Lane (g = lane >> 2, t = lane & 3) loads the 16 k of column
// 8t + g and its scale; the four lanes of one g then exchange nibbles, so lane
// (g, t) ends up with k = 2t, 2t+1 of the columns 8n + g, n = 0..3.
struct Raw {
  uint2 q;
  uint32_t scale;
};

// Byte n of the result is the byte `value` of lane n of the lane's group of
// columns. Warp-collective.
__device__ __forceinline__ uint32_t column_bytes(uint32_t value, int lane) {
  uint32_t bytes = 0u;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    bytes |= __shfl_sync(0xffffffffu, value, (lane & ~3) | n) << (8 * n);
  }
  return bytes;
}

// Byte n of t[k] is byte k of w[n].
__device__ __forceinline__ void transpose_bytes(const uint32_t (&w)[4],
                                                uint32_t (&t)[4]) {
  const uint32_t low01 = __byte_perm(w[0], w[1], 0x5140);
  const uint32_t low23 = __byte_perm(w[2], w[3], 0x5140);
  const uint32_t high01 = __byte_perm(w[0], w[1], 0x7362);
  const uint32_t high23 = __byte_perm(w[2], w[3], 0x7362);
  t[0] = __byte_perm(low01, low23, 0x5410);
  t[1] = __byte_perm(low01, low23, 0x7632);
  t[2] = __byte_perm(high01, high23, 0x5410);
  t[3] = __byte_perm(high01, high23, 0x7632);
}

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

  // Called before the first load of a walk, and once its first loads are on
  // their way.
  __device__ __forceinline__ void open_walk() const {}
  __device__ __forceinline__ void begin_walk(int) const {}

  // Warp-collective.
  __device__ void dequant(const Raw& raw, int lane, WeightFrag& w) const {
    exchange<false>(raw.q, raw.scale, lane, w);
  }

  // Exchanges the nibbles of the lane's codes and dequantizes them. `scale` is
  // the lane's own scale byte, or with `kGathered` already the four scale bytes
  // of the columns the lane ends up with. Warp-collective.
  template <bool kGathered>
  __device__ __forceinline__ static void exchange(const uint2& codes,
                                                  uint32_t scale, int lane,
                                                  WeightFrag& w) {
    const int shift = 4 * (lane & 3);
    uint2 q = make_uint2(0u, 0u);
    uint32_t gathered = kGathered ? scale : 0u;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int src = (lane & ~3) | n;
      const uint32_t x = __shfl_sync(0xffffffffu, codes.x, src);
      const uint32_t y = __shfl_sync(0xffffffffu, codes.y, src);
      q.x |= ((x >> shift) & 0x000F000Fu) << (4 * n);
      q.y |= ((y >> shift) & 0x000F000Fu) << (4 * n);
      if constexpr (!kGathered) {
        gathered |= __shfl_sync(0xffffffffu, scale, src) << (8 * n);
      }
    }
    if constexpr (kGathered) {
      dequant_gathered(q, gathered, w);
    } else {
      dequant_scaled(q, gathered, w);
    }
  }
};

// The same weights with the scales as six-bit planes (moe_fp4_scales_sm75.cuh),
// for a warp that walks the k16 groups first, first + kStride, ... upwards with
// first < kStride, any number of times, and dequantizes them in the order of
// the walk. K is a multiple of 256, so every walk takes whole chunks.
//
// A plane word holds the deltas of the four groups of a quad, one byte each: a
// walk of stride 4 takes one byte per quad, a walk of stride 1 loads the word at
// the first group of the quad. The fourth quad of a chunk is gathered from the
// spare bits of the three words before and takes no load. The four lanes of a
// group of columns exchange their deltas and add their four row bases at once:
// base + delta is the FP8 byte, so no byte of the sum carries. A walk needs
// nothing of the state an earlier walk left behind.
template <int kStride>
struct Qpn2PlaneSrc {
  // What `load_streaming` keeps of a group: no arithmetic on a loaded value, so
  // that a kernel which loads ahead does not wait for it.
  struct Raw {
    uint2 q;
    uint32_t token;  // the plane word or byte, where the walk enters a quad
  };

  Qpn2Src weights;
  const uint32_t* words;  // the plane words of the lane's row
  const uint32_t* next;   // the word that the walk loads next
  uint32_t base;          // of the lane's row, as loaded
  uint32_t bases = 0u;    // byte n: the row base of the lane's column n
  // Stride 1: the scales of the groups of the quad that `dequant` has not
  // taken, the next one first.
  uint32_t ahead[4 / kStride];
  // Bits 6..7 of every byte: the spare bits of the last quad; below them, two
  // bits further down each, those of the quads before.
  uint32_t spare = 0u;
  int taken = 0;  // groups `dequant` has taken: the place of the next one

  __device__ Qpn2PlaneSrc(const WeightArgs& w, int expert, int n_tiles,
                          int tile, int K, int lane)
      : weights(w, expert, n_tiles, tile, K, lane) {
    static_assert(kStride == 1 || kStride == 4);
    const S6ScaleSrc planes = S6ScaleSrc::open(
        w.qscales, static_cast<size_t>(expert) * n_tiles + tile, K >> 4,
        qpn2_lane_from_col(8 * (lane & 3) + (lane >> 2)));
    words = planes.words;
    base = planes.base;
  }

  __device__ __forceinline__ void open_walk() { next = words; }

  // The exchange waits for the row bases to arrive, so it comes behind the first
  // loads of the walk: a short walk would feel the extra latency.
  // Warp-collective.
  __device__ __forceinline__ void begin_walk(int lane) {
    bases = column_bytes(base, lane);
  }

  // The groups of a walk in their order. K is whole chunks, so the last group,
  // which a loader may repeat, lies in a fourth quad and loads no word.
  __device__ Raw load_streaming(int group) {
    uint32_t token = 0u;
    if ((group & 3) < kStride && ((group >> 2) & 3) < kS6ChunkWords) {
      if constexpr (kStride == 1) {
        token = __ldg(next);
      } else {
        token = __ldg(reinterpret_cast<const uint8_t*>(next) + (group & 3));
      }
      next += 32;
    }
    return {__ldcs(weights.codes + static_cast<size_t>(group) * 32), token};
  }

  // Warp-collective.
  __device__ void dequant(const Raw& raw, int lane, WeightFrag& w) {
    // The group's quad within its chunk.
    const int quad = ((taken * kStride) >> 2) & 3;
    const bool gathered = quad == kS6ChunkWords;
    uint32_t scale;
    // After three words `spare` >> 2 is the fourth quad; a chunk later its bits
    // have left the bytes.
    const uint32_t older = spare >> 2;
    if constexpr (kStride == 4) {
      // The shuffles run for the gathered quad too, which has loaded no token:
      // a branch around them would keep the walk from overlapping their latency,
      // and a W13 with few CTAs per SM waits for it.
      const uint32_t shuffled = column_bytes(raw.token, lane);
      const uint32_t deltas = gathered ? older : shuffled;
      spare = (deltas & 0xC0C0C0C0u) | (older & 0x3F3F3F3Fu);
      scale = bases + (deltas & 0x3F3F3F3Fu);
    } else {
      if ((taken & 3) == 0) {
        const uint32_t word = gathered ? older : raw.token;
        spare = (word & 0xC0C0C0C0u) | (older & 0x3F3F3F3Fu);
        uint32_t column[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          column[n] = __shfl_sync(0xffffffffu, word, (lane & ~3) | n);
        }
        transpose_bytes(column, ahead);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          ahead[k] = bases + (ahead[k] & 0x3F3F3F3Fu);
        }
      }
      scale = ahead[0];
      ahead[0] = ahead[1];
      ahead[1] = ahead[2];
      ahead[2] = ahead[3];
    }
    ++taken;
    Qpn2Src::exchange<true>(raw.q, scale, lane, w);
  }
};

}  // namespace
}  // namespace onecat::sm75::moe_detail

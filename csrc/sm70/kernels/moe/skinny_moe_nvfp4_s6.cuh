// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Six-bit scale planes (scale_format 1) of the NVFP4 MoE: the card
// layouts of the V100 VEC4 W13 and W2 kernels (decode and prefill; the prefill reads them
// through skinny_moe_nvfp4_prefill_s6.cuh), with their support rules.
//
// A scale byte is reconstructed as `row_base + delta` with `delta` in 0..63
// (`crates/onecat-weights/src/scale_planes.rs`); every kernel that reads the
// planes rebuilds exactly the FP8 byte it read from the raster, so the result
// is bit-identical to the FP8 kernel and `decode_fp8_scale_pair_pow7` is shared.
//
// Card layout "W13 VEC4" (little endian), per expert `N_half / 32` tiles, one
// tile = 32 gate rows + 32 up rows (the rows a VEC4 lane `l` owns are
// `tile*32 + qpn2_col_from_lane(l)` in the gate and the up half):
//
//   tile (12352 B at G = 256, always 64 + 48 * G bytes)
//     bases : u16 [32 lanes]         byte 0 of lane l = gate base, byte 1 = up base
//     words : u32 [G/8 chunks][3][32 lanes]   `[chunk][word][lane]`, one warp load
//             reads 128 contiguous bytes
//
//   A chunk holds 8 consecutive K groups g0..g0+7 (delta = byte - base):
//     word 0  L0  groups g0+0..g0+3 : gate nibble (delta & 15) of group g0+j at
//                                     bit 4j, up nibble at bit 4j+16
//     word 1  L1  groups g0+4..g0+7 : same, j = group - (g0+4)
//     word 2  H   groups g0+0..g0+7 : gate high bits (delta >> 4, two bits) of
//                                     group g0+j at bit 2j, up high bits at 2j+16
//
// A tile takes the bytes of the codec's raw planes for the same 64 rows
// (64 * (1 + 3G/4) = 64 + 48G), a quarter fewer than the FP8 raster (64 * G).
// A warp of the kernel owns `iters * 2` consecutive groups, so `iters` must be a
// multiple of 4 (whole chunks): H % 1024 == 0.
//
// Card layout "W2 VEC4" (decode kernel `skinny_moe_nvfp4_w2_ws_kernel<true>`): one
// lane owns one row of the 32-row tile; one loop iteration reads two K groups
// (A in the low half, B in the high half of the rebuilt word). Per expert
// `H / 32` tiles, tile = `32 + 24 * G` bytes (3104 B at G = 128):
//
//   tile
//     bases : u8 [32 lanes]                    row base of lane l
//     words : u32 [G/16 chunks][3][32 lanes]   `[chunk][word][lane]`
//
//   A chunk holds 16 consecutive groups = 8 iterations k (groups g0+2k, g0+2k+1):
//     word 0  L0  iterations 0..3 : delta & 15 of group A of iteration k at bit
//                                   4k, of group B at bit 4k+16
//     word 1  L1  iterations 4..7 : same, k - 4
//     word 2  H   iterations 0..7 : delta >> 4 (two bits) of group A of
//                                   iteration k at bit 2k, of group B at 2k+16
//
// Per expert 397 312 B at H = 4096, I = 2048, a quarter below the 524 288 B of
// the raster. G % 16 == 0, i.e. I % 256 == 0.
#pragma once

#include <type_traits>

#include "skinny_moe_nvfp4_common.cuh"

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

constexpr int kS6GroupsPerChunk = 8;
constexpr int kS6WordsPerChunk = 3;
constexpr int kS6W13BaseBytes = 64;
constexpr int kS6W2GroupsPerChunk = 16;
constexpr int kS6W2BaseBytes = 32;

// Bytes of one W13 tile for `groups` K groups.
__host__ __device__ constexpr size_t s6_w13_tile_bytes(int groups) {
  return kS6W13BaseBytes +
         static_cast<size_t>(groups / kS6GroupsPerChunk) * kS6WordsPerChunk *
             32u * sizeof(uint32_t);
}

// Hidden sizes the W13 decode kernel can read planes for (whole chunks per warp).
__host__ __device__ constexpr bool s6_w13_hidden_supported(int hidden) {
  return hidden > 0 && (hidden % 1024) == 0;
}

// Bytes of one W2 tile for `groups` K groups.
__host__ __device__ constexpr size_t s6_w2_tile_bytes(int groups) {
  return kS6W2BaseBytes +
         static_cast<size_t>(groups / kS6W2GroupsPerChunk) * kS6WordsPerChunk *
             32u * sizeof(uint32_t);
}

// Intermediate sizes the W2 decode kernel can read planes for (whole chunks).
__host__ __device__ constexpr bool s6_w2_inter_supported(int inter) {
  return inter > 0 && (inter % (16 * kS6W2GroupsPerChunk)) == 0;
}

// The W2 feeder indexes the words of a layer with 32 bits (`woff`), counted from
// the start of the layer's planes. It loads nothing behind the last tile, so a
// layer needs `experts > 0` and must stay below 2^32 words.
__host__ constexpr bool s6_w2_layer_indexable(int experts, int hidden, int groups) {
  if (experts <= 0 || hidden <= 0) return false;
  const size_t bytes = static_cast<size_t>(experts) *
                       static_cast<size_t>(hidden / 32) * s6_w2_tile_bytes(groups);
  return bytes / sizeof(uint32_t) < (size_t{1} << 32);
}

// `(v << sh)` for sh >= 0, `(v >> -sh)` otherwise; sh is a compile-time constant.
template <int SH>
__device__ __forceinline__ uint32_t s6_shift(uint32_t v) {
  if constexpr (SH >= 0) {
    return v << SH;
  } else {
    return v >> -SH;
  }
}

// FP8 bytes (gate in the low half, up in the high half) of group `2*Q` and
// `2*Q + 1` of a chunk, then the shared decode to the `fp8 * 2^7` half2 pairs.
template <int Q>
__device__ __forceinline__ void s6_w13_decode_iter(uint32_t base2, uint32_t lo,
                                                   uint32_t hi, half2& scg0,
                                                   half2& scu0, half2& scg1,
                                                   half2& scu1) {
  constexpr int kLoShift = 8 * (Q & 1);
  constexpr uint32_t kNibbles = 0x000F000Fu;
  constexpr uint32_t kHighBits = 0x00300030u;
  // High bits of group 2Q sit at bit 4Q, of group 2Q+1 at bit 4Q+2; both move to
  // bit 4 (value * 16).
  const uint32_t p0 = base2 + ((lo >> kLoShift) & kNibbles) +
                      (s6_shift<4 - 4 * Q>(hi) & kHighBits);
  const uint32_t p1 = base2 + ((lo >> (kLoShift + 4)) & kNibbles) +
                      (s6_shift<2 - 4 * Q>(hi) & kHighBits);
  onecat::sm70::wload::decode_fp8_scale_halves_pow7(p0, scg0, scu0);
  onecat::sm70::wload::decode_fp8_scale_halves_pow7(p1, scg1, scu1);
}

// Scale words of one lane of one warp in flight: the chunk being decoded
// (`lo`/`lo_alt` = L0/L1, `hi` = H) and the prefetch of the next chunk.
struct S6W13Feed {
  const uint32_t* words;  // L0 of the chunk being decoded, this lane
  uint32_t base2;         // gate base | up base << 16
  uint32_t lo, lo_alt, hi, hi_next;
  bool cached;            // L1-cached loads (weights reused by later row blocks)

  __device__ __forceinline__ uint32_t load(const uint32_t* p) const {
    return cached ? __ldg(p) : __ldcs(p);
  }

  __device__ __forceinline__ void prime() {
    lo = load(words);
    hi = load(words + 2 * 32);
  }

  // Decodes the two groups of iteration `Q` of the chunk. The loads of the words
  // needed one iteration later are issued first, as the FP8 kernel does with its
  // double buffer.
  template <int Q>
  __device__ __forceinline__ void decode(bool more_chunks, half2& scg0,
                                         half2& scu0, half2& scg1,
                                         half2& scu1) {
    if constexpr (Q == 1) lo_alt = load(words + 32);
    if constexpr (Q == 3) {
      if (more_chunks) {
        lo = load(words + 3 * 32);
        hi_next = load(words + 5 * 32);
      }
    }
    s6_w13_decode_iter<Q>(base2, (Q < 2) ? lo : lo_alt, hi, scg0, scu0, scg1,
                          scu1);
    if constexpr (Q == 3) {
      if (more_chunks) {
        words += 3 * 32;
        hi = hi_next;
      }
    }
  }
};

__device__ __forceinline__ S6W13Feed s6_w13_feed(const uint8_t* tile, int warp,
                                                 int lane, int iters,
                                                 bool cached) {
  S6W13Feed f;
  const uint32_t bases = __ldg(reinterpret_cast<const uint16_t*>(tile) + lane);
  f.base2 = __byte_perm(bases, 0u, 0x4140u);
  f.words = reinterpret_cast<const uint32_t*>(tile + kS6W13BaseBytes) +
            static_cast<size_t>(warp) * (iters >> 2) * kS6WordsPerChunk * 32u +
            lane;
  f.lo = f.lo_alt = f.hi = f.hi_next = 0u;
  f.cached = cached;
  f.prime();
  return f;
}

// One chunk step: `code(q)` loads happen in the caller-visible order of the FP8
// kernel (next iteration's codes before the decode).
template <int Q>
__device__ __forceinline__ void s6_w13_single_step(
    float (&cg)[8], float (&cu)[8], const uint4* __restrict__ cb_v4,
    const uint4* __restrict__ xr4, S6W13Feed& feed, uint4& q0_cur,
    uint4& q1_cur, int chunk, bool more_chunks) {
  const int it = chunk * 4 + Q;
  uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
  if (Q < 3 || more_chunks) {
    q0_nxt = __ldcs(cb_v4 + (2 * it + 2) * 32);
    q1_nxt = __ldcs(cb_v4 + (2 * it + 3) * 32);
  }
  half2 scg0, scu0, scg1, scu1;
  feed.decode<Q>(more_chunks, scg0, scu0, scg1, scu1);
  const uint4 ae0 = __ldg(xr4 + it * 4 + 0);
  const uint4 ae1 = __ldg(xr4 + it * 4 + 1);
  mma_k16_nvfp4_qpn2(cg, q0_cur.x, q0_cur.y, scg0, ae0, ae1);
  mma_k16_nvfp4_qpn2(cu, q0_cur.z, q0_cur.w, scu0, ae0, ae1);
  const uint4 ao0 = __ldg(xr4 + it * 4 + 2);
  const uint4 ao1 = __ldg(xr4 + it * 4 + 3);
  mma_k16_nvfp4_qpn2(cg, q1_cur.x, q1_cur.y, scg1, ao0, ao1);
  mma_k16_nvfp4_qpn2(cu, q1_cur.z, q1_cur.w, scu1, ao0, ao1);
  q0_cur = q0_nxt;
  q1_cur = q1_nxt;
}

// Single row block (<= 8 rows): the S6 twin of the FP8 loop of MODE 0 and of the
// `cnt <= 8` path of MODE 1; codes and scales are streamed (`ldcs`).
__device__ __forceinline__ void w13_vec4_s6_single_pass(
    float (&cg)[8], float (&cu)[8], const uint4* __restrict__ cb_v4,
    const uint8_t* __restrict__ scale_tile, const uint4* __restrict__ xr4,
    int warp, int lane, int iters) {
  S6W13Feed feed = s6_w13_feed(scale_tile, warp, lane, iters, false);
  uint4 q0_cur = __ldcs(cb_v4);
  uint4 q1_cur = __ldcs(cb_v4 + 32);
  const int chunks = iters >> 2;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const bool more = chunk + 1 < chunks;
    s6_w13_single_step<0>(cg, cu, cb_v4, xr4, feed, q0_cur, q1_cur, chunk, more);
    s6_w13_single_step<1>(cg, cu, cb_v4, xr4, feed, q0_cur, q1_cur, chunk, more);
    s6_w13_single_step<2>(cg, cu, cb_v4, xr4, feed, q0_cur, q1_cur, chunk, more);
    s6_w13_single_step<3>(cg, cu, cb_v4, xr4, feed, q0_cur, q1_cur, chunk, more);
  }
}

// Two row blocks (9..16 rows) sharing one dequantisation through
// `nvfp4_mma_dual_k16`; `cache_w` selects L1-cached loads for the weights.
template <int Q>
__device__ __forceinline__ void s6_w13_dual_step(
    float (&cg0)[8], float (&cu0)[8], float (&cg1)[8], float (&cu1)[8],
    const uint4* __restrict__ cb_v4, const uint4* __restrict__ xr0,
    const uint4* __restrict__ xr1, bool has_r1, bool cache_w, S6W13Feed& feed,
    uint4& q0_cur, uint4& q1_cur, int chunk, bool more_chunks) {
  const int it = chunk * 4 + Q;
  uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
  if (Q < 3 || more_chunks) {
    q0_nxt = cache_w ? __ldg(cb_v4 + (2 * it + 2) * 32)
                     : __ldcs(cb_v4 + (2 * it + 2) * 32);
    q1_nxt = cache_w ? __ldg(cb_v4 + (2 * it + 3) * 32)
                     : __ldcs(cb_v4 + (2 * it + 3) * 32);
  }
  half2 scg0, scu0, scg1, scu1;
  feed.decode<Q>(more_chunks, scg0, scu0, scg1, scu1);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  const uint4 ae0 = __ldg(xr0 + it * 4 + 0);
  const uint4 ae1 = __ldg(xr0 + it * 4 + 1);
  const uint4 be0 = has_r1 ? __ldg(xr1 + it * 4 + 0) : zero;
  const uint4 be1 = has_r1 ? __ldg(xr1 + it * 4 + 1) : zero;
  nvfp4_mma_dual_k16(cg0, cg1, q0_cur.x, q0_cur.y, scg0, ae0, ae1, be0, be1,
                     has_r1);
  nvfp4_mma_dual_k16(cu0, cu1, q0_cur.z, q0_cur.w, scu0, ae0, ae1, be0, be1,
                     has_r1);
  const uint4 ao0 = __ldg(xr0 + it * 4 + 2);
  const uint4 ao1 = __ldg(xr0 + it * 4 + 3);
  const uint4 bo0 = has_r1 ? __ldg(xr1 + it * 4 + 2) : zero;
  const uint4 bo1 = has_r1 ? __ldg(xr1 + it * 4 + 3) : zero;
  nvfp4_mma_dual_k16(cg0, cg1, q1_cur.x, q1_cur.y, scg1, ao0, ao1, bo0, bo1,
                     has_r1);
  nvfp4_mma_dual_k16(cu0, cu1, q1_cur.z, q1_cur.w, scu1, ao0, ao1, bo0, bo1,
                     has_r1);
  q0_cur = q0_nxt;
  q1_cur = q1_nxt;
}

__device__ __forceinline__ void w13_vec4_s6_dual_pass(
    float (&cg0)[8], float (&cu0)[8], float (&cg1)[8], float (&cu1)[8],
    const uint4* __restrict__ cb_v4, const uint8_t* __restrict__ scale_tile,
    const uint4* __restrict__ xr0, const uint4* __restrict__ xr1, bool has_r1,
    bool cache_w, int warp, int lane, int iters) {
  S6W13Feed feed = s6_w13_feed(scale_tile, warp, lane, iters, cache_w);
  uint4 q0_cur = cache_w ? __ldg(cb_v4) : __ldcs(cb_v4);
  uint4 q1_cur = cache_w ? __ldg(cb_v4 + 32) : __ldcs(cb_v4 + 32);
  const int chunks = iters >> 2;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const bool more = chunk + 1 < chunks;
    s6_w13_dual_step<0>(cg0, cu0, cg1, cu1, cb_v4, xr0, xr1, has_r1, cache_w,
                        feed, q0_cur, q1_cur, chunk, more);
    s6_w13_dual_step<1>(cg0, cu0, cg1, cu1, cb_v4, xr0, xr1, has_r1, cache_w,
                        feed, q0_cur, q1_cur, chunk, more);
    s6_w13_dual_step<2>(cg0, cu0, cg1, cu1, cb_v4, xr0, xr1, has_r1, cache_w,
                        feed, q0_cur, q1_cur, chunk, more);
    s6_w13_dual_step<3>(cg0, cu0, cg1, cu1, cb_v4, xr0, xr1, has_r1, cache_w,
                        feed, q0_cur, q1_cur, chunk, more);
  }
}

// Feeder of the W2 K loop for the planes (`s6_w2_kloop`). Works on half chunks
// of 4 iterations (one nibble word each): `cur` = nibbles of the half being
// decoded, `nxt` = nibbles of the next half (fetched while `cur` is decoded) and
// `hi` = high bits of the chunk, shifted down by 8 bits after the first half so
// that both halves use the same compile-time shifts. The H word is needed by all
// eight iterations, so the next one is fetched after the last decode.
struct S6W2Feed {
  const uint8_t* qscales;  // the kernel argument, so it needs no register
  uint32_t woff;           // u32 index of L0 of the chunk being decoded, this lane
  uint32_t base2;          // row base in both halves
  uint32_t cur, nxt, hi;
  bool cached;

  __device__ __forceinline__ uint32_t load(uint32_t index) const {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(qscales) + index;
    return cached ? __ldg(p) : __ldcs(p);
  }

  // `woff` counts u32 words from `qscales`, see `s6_w2_layer_indexable`.
  // `tile_idx` = expert * n_tiles + tile.
  static __device__ __forceinline__ S6W2Feed open(const uint8_t* qscales,
                                                  size_t tile_idx, int G,
                                                  int lane, bool cached) {
    S6W2Feed f;
    const size_t tile = tile_idx * s6_w2_tile_bytes(G);
    f.qscales = qscales;
    f.base2 =
        static_cast<uint32_t>(__ldg(qscales + tile + lane)) * 0x00010001u;
    f.woff = static_cast<uint32_t>((tile + kS6W2BaseBytes) / sizeof(uint32_t)) +
             static_cast<uint32_t>(lane);
    f.cached = cached;
    f.nxt = 0u;
    f.cur = f.load(f.woff);
    f.hi = f.load(f.woff + 2 * 32);
    return f;
  }

  // Four explicit steps per half chunk so that every shift is a compile-time constant.
  template <class Step>
  __device__ __forceinline__ void run(int iters, Step&& step) {
    const int halves = iters >> 2;
    for (int half = 0; half < halves; ++half) {
      const bool odd = (half & 1) != 0;
      const bool more = half + 1 < halves;
      if (more) nxt = load(woff + (odd ? 3 * 32 : 32));
      const int it = half * 4;
      step(it + 0, std::integral_constant<int, 0>{}, true);
      step(it + 1, std::integral_constant<int, 1>{}, true);
      step(it + 2, std::integral_constant<int, 2>{}, true);
      step(it + 3, std::integral_constant<int, 3>{}, more);
      cur = nxt;
      if (odd) {
        woff += 3 * 32;
        if (more) hi = load(woff + 2 * 32);
      } else {
        hi >>= 8;
      }
    }
  }

  template <class Q>
  __device__ __forceinline__ void decode(Q, half2& sc0, half2& sc1) {
    constexpr uint32_t kNibbles = 0x000F000Fu;
    constexpr uint32_t kHighBits = 0x00300030u;
    const uint32_t p = base2 + ((cur >> (4 * Q::value)) & kNibbles) +
                       (s6_shift<4 - 2 * Q::value>(hi) & kHighBits);
    onecat::sm70::wload::decode_fp8_scale_halves_pow7(p, sc0, sc1);
  }
};

// The VEC4 K loop of `nvfp4_w2_kloop` with the scales from the planes, stepped by
// the feeder. It is a loop of its own: with a feeder parameter in the raster loop
// the machine code of the FP8 kernels changed (and one of their cells got slower).
template <bool TwoRowGroups>
__device__ __forceinline__ void s6_w2_kloop(
    float (&c0)[8], float (&c1)[8], const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales, const uint4* xr0, const uint4* xr1,
    int e, int tile, int n_tiles, int G, int lane, bool cache_l1) {
  const int G2 = G >> 1;
  const size_t tile_idx = static_cast<size_t>(e) * n_tiles + tile;
  const uint4* cb =
      reinterpret_cast<const uint4*>(qcodes) + tile_idx * G2 * 32u + lane;
  uint4 q_cur = cache_l1 ? __ldg(cb) : __ldcs(cb);
  S6W2Feed feed = S6W2Feed::open(qscales, tile_idx, G, lane, cache_l1);
  feed.run(G2, [&](int gp, auto qc, bool has_next) {
    uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (has_next) {
      const size_t noff = static_cast<size_t>(gp + 1) * 32u;
      q_nxt = cache_l1 ? __ldg(cb + noff) : __ldcs(cb + noff);
    }
    half2 sc0, sc1;
    feed.decode(qc, sc0, sc1);
    const int g = gp << 1;
    if constexpr (TwoRowGroups) {
      nvfp4_mma_dual_k16(c0, c1, q_cur.x, q_cur.y, sc0, __ldg(xr0 + g * 2),
                         __ldg(xr0 + g * 2 + 1), __ldg(xr1 + g * 2),
                         __ldg(xr1 + g * 2 + 1), true);
      nvfp4_mma_dual_k16(c0, c1, q_cur.z, q_cur.w, sc1,
                         __ldg(xr0 + (g + 1) * 2),
                         __ldg(xr0 + (g + 1) * 2 + 1),
                         __ldg(xr1 + (g + 1) * 2),
                         __ldg(xr1 + (g + 1) * 2 + 1), true);
    } else {
      mma_k16_nvfp4_qpn2(c0, q_cur.x, q_cur.y, sc0, __ldg(xr0 + g * 2),
                         __ldg(xr0 + g * 2 + 1));
      mma_k16_nvfp4_qpn2(c0, q_cur.z, q_cur.w, sc1, __ldg(xr0 + (g + 1) * 2),
                         __ldg(xr0 + (g + 1) * 2 + 1));
    }
    q_cur = q_nxt;
  });
}

// True when the grouped forward (skinny and prefill path) can read the planes of
// this layer: the V100 VEC4 kernels, for the sizes whose layout they have. One
// predicate for the entry and for the prefill launcher, so no kernel ever reads
// planes as a raster (or the other way round).
inline bool nvfp4_grouped_reads_planes(const OnecatMoeNvfp4GroupedDesc& d) {
  return d.layout == ONECAT_LAYOUT_NVFP4_QPN2 && d.vec4_interleaved &&
         s6_w13_hidden_supported(d.hidden_size) &&
         s6_w2_inter_supported(d.intermediate_size);
}

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat

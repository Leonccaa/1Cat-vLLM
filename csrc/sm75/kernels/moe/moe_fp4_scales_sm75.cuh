// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): the FP8 block scales of QPN2 NVFP4 expert weights, as the FP8
// raster (scale_format 0) or as six-bit planes (scale_format 1). Both formats
// give the same FP8 bytes and share all arithmetic.
//
// The direct and the 16-row kernels read the raster in place. `Fp8ScaleSrc`
// loads it for the 64-row kernels. `S6ScaleSrc` opens the planes of a lane: the
// direct kernels read them with `warp_scales`, the 16-row kernels through
// `S6TiledSrc`, and the other kernels load the plane words themselves.
//
// A source belongs to one lane and one 32-row weight tile: the lane's row is
// the row of the QPN2 codes it loads (qpn2_col_from_lane(lane)), and a scale
// byte is that of its row for the 16 weights k = 16 * group ... . `tile` counts
// tiles from the start of the layer: expert * tiles_per_expert + tile.
//
// FP8 raster: [tile][group][32 lanes] bytes.
//
// Planes, per tile (32 + 24 * groups bytes, little endian):
//   base  : u8 [32 lanes]                          row base of lane l
//   words : u32 [groups / 16 chunks][3][32 lanes]  `[chunk][word][lane]`
// A chunk holds 16 consecutive groups g0 ... g0 + 15 (delta = byte - base,
// 0 ... 63). The layout is made for a cheap read: four groups are one word away
// from their FP8 bytes.
//   word j, byte k (j = 0..2, k = 0..3)
//     bits 0..5  delta of group g0 + 4 j + k
//     bits 6..7  bits 2 j and 2 j + 1 of the delta of group g0 + 12 + k
// The repack rearranges the bits of the card-independent raw planes
// (crates/onecat-weights/src/scale_planes.rs); an expert takes as many bytes on
// the card as in the pack: a quarter fewer than the raster. Needs
// groups % 16 == 0, i.e. k_cols % 256 == 0.
#pragma once

#include "onecat/ops_moe.h"
#include "runtime/internal.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace onecat::sm75::moe_detail::inline scale_planes {

inline constexpr int kS6ChunkGroups = 16;
inline constexpr int kS6ChunkWords = 3;
inline constexpr int kS6TileBaseBytes = 32;

__host__ __device__ constexpr size_t s6_tile_bytes(int groups) {
  return kS6TileBaseBytes + static_cast<size_t>(groups / kS6ChunkGroups) *
                                kS6ChunkWords * 32u * sizeof(uint32_t);
}

// K sizes whose planes the card layout holds (whole chunks).
__host__ constexpr bool s6_k_cols_supported(int k_cols) {
  return k_cols > 0 && k_cols % (16 * kS6ChunkGroups) == 0;
}

// Gate of every entry that takes a `scale_format`: the FP8 raster always; the
// planes when the weights are QPN2 (`qpn2`) and `planes_ok` says that every K
// of the call has whole chunks. Anything else is refused.
inline bool nvfp4_scale_format_supported(int32_t scale_format, bool qpn2,
                                         bool planes_ok, const char* entry) {
  if (scale_format == ONECAT_NVFP4_SCALES_FP8) return true;
  if (scale_format != ONECAT_NVFP4_SCALES_S6_PLANES) {
    onecat::detail::set_last_error("%s: unknown scale_format %d", entry,
                                   static_cast<int>(scale_format));
    return false;
  }
  if (qpn2 && planes_ok) return true;
  onecat::detail::set_last_error(
      "%s: scale_format %d is not supported here (six-bit scale planes need "
      "QPN2 weights and K sizes that are multiples of 256)",
      entry, static_cast<int>(scale_format));
  return false;
}

// The expert-grouped decode kernels load the FP8 raster only; planes read as a
// raster would give wrong results without any sign of it.
inline bool grouped_decode_reads_scales(int32_t scale_format,
                                        int32_t num_tokens) {
  if (scale_format == ONECAT_NVFP4_SCALES_FP8) return true;
  onecat::detail::set_last_error(
      "onecat_moe_nvfp4_grouped_forward: the expert-grouped decode kernels "
      "(%d tokens) do not read scale_format %d (six-bit scale planes) yet",
      static_cast<int>(num_tokens), static_cast<int>(scale_format));
  return false;
}

struct Fp8ScaleSrc {
  const uint8_t* bytes;  // [group][32 lanes], at this lane

  __device__ __forceinline__ static Fp8ScaleSrc open(const uint8_t* scales,
                                                     size_t tile, int groups,
                                                     int lane) {
    return {scales + tile * groups * 32u + lane};
  }

  __device__ __forceinline__ uint32_t load(int group) const {
    return __ldg(bytes + static_cast<size_t>(group) * 32u);
  }
};

struct S6ScaleSrc {
  const uint32_t* words;  // chunk 0, word 0, at this lane
  uint32_t base;

  __device__ __forceinline__ static S6ScaleSrc open(const uint8_t* scales,
                                                    size_t tile, int groups,
                                                    int lane) {
    const uint8_t* t = scales + tile * s6_tile_bytes(groups);
    return {reinterpret_cast<const uint32_t*>(t + kS6TileBaseBytes) + lane,
            __ldg(t + lane)};
  }

  // The scale byte of `group` from the word that holds the deltas of its quad.
  __device__ __forceinline__ uint8_t decode(uint32_t token, int group) const {
    return static_cast<uint8_t>(base + ((token >> (8 * (group & 3))) & 63u));
  }

  // The three bytes of a chunk that one warp needs, one of each word.
  struct WarpWords {
    uint32_t b0, b1, b2;
  };

  __device__ __forceinline__ WarpWords load_warp(int chunk, int warp) const {
    const uint8_t* at =
        reinterpret_cast<const uint8_t*>(
            words + static_cast<size_t>(chunk) * (kS6ChunkWords * 32)) +
        (warp & 3);
    return {__ldg(at), __ldg(at + 32 * sizeof(uint32_t)),
            __ldg(at + 2 * 32 * sizeof(uint32_t))};
  }

  // For a kernel whose `kWarps` warps (4 or 8) take turns over the groups: the
  // scale bytes of the groups warp + kWarps * step of a chunk, the first in the
  // low byte, the next one kS6StepBits<kWarps> bits up. A warp needs one byte of
  // every quad: three byte loads, and one register holds the chunk.
  template <int kWarps>
  __device__ __forceinline__ uint32_t warp_scales(int chunk, int warp) const {
    return warp_scales<kWarps>(load_warp(chunk, warp), warp);
  }

  template <int kWarps>
  __device__ __forceinline__ uint32_t warp_scales(const WarpWords& w,
                                                  int warp) const {
    static_assert(kWarps == 4 || kWarps == 8);
    const uint32_t b0 = w.b0, b1 = w.b1, b2 = w.b2;
    const uint32_t quad4 = (b0 >> 6) | ((b1 >> 6) << 2) | ((b2 >> 6) << 4);
    const uint32_t deltas =
        ((b0 | (b1 << 8) | (b2 << 16)) & 0x003F3F3Fu) | (quad4 << 24);
    // base + delta is an FP8 byte, so no byte of the sum carries.
    const uint32_t bytes = base * 0x01010101u + deltas;
    // Eight warps: quads 0 and 2 for the lower four, 1 and 3 for the others.
    return kWarps == 8 && (warp & 4) ? bytes >> 8 : bytes;
  }
};

template <int kWarps>
inline constexpr int kS6StepBits = 2 * kWarps;

// The chunks of the gate and the up tile as a warp of the direct W13 kernel
// reads them, in order. With kAhead the words of a chunk are loaded before the
// chunk in front of it is used.
template <bool kAhead>
struct S6GateUpChunks {
  S6ScaleSrc gate_planes, up_planes;
  S6ScaleSrc::WarpWords gate_words{}, up_words{};

  __device__ __forceinline__ void prime(int chunks, int warp) {
    if constexpr (kAhead) {
      if (chunks > 0) {
        gate_words = gate_planes.load_warp(0, warp);
        up_words = up_planes.load_warp(0, warp);
      }
    }
  }

  // As S6ScaleSrc::warp_scales, for `chunk` of `chunks` of both tiles.
  template <int kWarps>
  __device__ __forceinline__ void read(int chunk, int chunks, int warp,
                                       uint32_t& gate, uint32_t& up) {
    if constexpr (kAhead) {
      gate = gate_planes.warp_scales<kWarps>(gate_words, warp);
      up = up_planes.warp_scales<kWarps>(up_words, warp);
      if (chunk + 1 < chunks) {
        gate_words = gate_planes.load_warp(chunk + 1, warp);
        up_words = up_planes.load_warp(chunk + 1, warp);
      }
    } else {
      gate = gate_planes.warp_scales<kWarps>(chunk, warp);
      up = up_planes.warp_scales<kWarps>(chunk, warp);
    }
  }
};

// Up to this many blocks of the direct W13 kernel per SM, its planes are read
// ahead: with so few blocks the latency of each round of loads shows, with more
// the registers that the words ahead take cost more than they save (measured on
// a Quadro RTX 8000). A row of one chunk has nothing to load ahead.
inline constexpr unsigned kS6AheadBlocksPerSm = 3;

__host__ constexpr bool s6_reads_ahead(int hidden_size, unsigned blocks,
                                       int sms) {
  return hidden_size > 16 * kS6ChunkGroups &&
         blocks <= kS6AheadBlocksPerSm * static_cast<unsigned>(sms);
}

// Six-bit planes for the tiled kernels, which use a group where they load it:
// the word of the current quad stays in a register, and the spare bits of the
// words read so far in another, so a chunk takes its three words and no more.
// Every reader walks all groups upwards from 0.
struct S6TiledSrc {
  S6ScaleSrc planes;
  int quad = -1;  // groups 4 * quad ... 4 * quad + 3 are in `token`
  uint32_t token = 0;
  // Bits 6..7 of every byte: the spare bits of the last word; below them, two
  // bits further down each, those of the words before.
  uint32_t spare = 0;

  __device__ __forceinline__ static S6TiledSrc open(const uint8_t* scales,
                                                    size_t tile, int groups,
                                                    int lane) {
    return {S6ScaleSrc::open(scales, tile, groups, lane)};
  }

  // Warp-uniform `group`.
  __device__ __forceinline__ uint8_t at(int group) {
    if ((group >> 2) != quad) {
      quad = group >> 2;
      const int j = quad & 3;
      // After three words `older` is the fourth quad; a chunk later its bits
      // have left the bytes.
      const uint32_t older = spare >> 2;
      token = j < kS6ChunkWords
                  ? __ldg(planes.words +
                          static_cast<size_t>(quad / 4) * (kS6ChunkWords * 32) +
                          j * 32)
                  : older;
      spare = (token & 0xC0C0C0C0u) | (older & ~0xC0C0C0C0u);
    }
    return planes.decode(token, group);
  }
};

// Calls `launch` with `std::true_type` when `scale_format` names the planes,
// else with `std::false_type`; the entries have rejected every other value.
template <class Launch>
inline void with_s6(int32_t scale_format, Launch&& launch) {
  if (scale_format == ONECAT_NVFP4_SCALES_S6_PLANES) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
}

}  // namespace onecat::sm75::moe_detail::inline scale_planes

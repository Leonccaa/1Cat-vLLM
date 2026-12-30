// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Load-time repack of the NVFP4 expert block scales from the
// card-independent raw six-bit planes (crates/onecat-weights/src/scale_planes.rs)
// into the card layouts of skinny_moe_nvfp4_s6.cuh (W13 / W2 VEC4). The planes already hold `delta = byte - row_base`, so the repack only
// moves bits: no scale byte is rebuilt or rounded.
//
// Raw layout of one expert, N rows and G groups (all offsets in bytes):
//   base[N]           at 0
//   lo[N * G / 2]     at N      row n: byte g/2, nibble (g & 1) holds delta & 15
//   hi[N * G / 4]     at N + N*G/2   row n: byte g/4, bit pair (g & 3) holds delta >> 4
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "skinny_moe_nvfp4_common.cuh"
#include "skinny_moe_nvfp4_s6.cuh"
#include "skinny_moe_nvfp4_s6_prepack.h"

namespace onecat::sm70::nvfp4_moe_detail {
namespace {

// One expert of raw planes.
struct S6RawExpert {
  const uint8_t* base;
  const uint8_t* lo;
  const uint8_t* hi;
  int groups;

  __device__ __forceinline__ static S6RawExpert at(const uint8_t* planes,
                                                   size_t expert, int rows,
                                                   int groups) {
    const size_t per_expert =
        static_cast<size_t>(rows) * (1u + 3u * static_cast<size_t>(groups) / 4u);
    S6RawExpert e;
    e.base = planes + expert * per_expert;
    e.lo = e.base + rows;
    e.hi = e.lo + static_cast<size_t>(rows) * groups / 2u;
    e.groups = groups;
    return e;
  }

  __device__ __forceinline__ uint32_t delta(int row, int group) const {
    const uint32_t nib =
        (__ldg(lo + static_cast<size_t>(row) * (groups / 2) + (group >> 1)) >>
         (4 * (group & 1))) &
        15u;
    const uint32_t high =
        (__ldg(hi + static_cast<size_t>(row) * (groups / 4) + (group >> 2)) >>
         (2 * (group & 3))) &
        3u;
    return nib | (high << 4);
  }
};

// W13 VEC4: thread = (expert, tile, lane); the lane owns the gate row and the up
// row `qpn2_col_from_lane(lane)` of the tile.
__global__ __launch_bounds__(256, 4) void s6_prepack_vec4_w13_kernel(
    const uint8_t* __restrict__ raw, uint8_t* __restrict__ dst, int E,
    int N_half, int G) {
  const int tiles = N_half >> 5, chunks = G >> 3;
  const size_t tile_bytes = s6_w13_tile_bytes(G);
  const size_t total = static_cast<size_t>(E) * tiles * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int lane = static_cast<int>(idx & 31u);
    const size_t et = idx >> 5;
    const int tile = static_cast<int>(et % static_cast<size_t>(tiles));
    const size_t e = et / static_cast<size_t>(tiles);
    const S6RawExpert src = S6RawExpert::at(raw, e, 2 * N_half, G);
    const int gate_row = tile * 32 + qpn2_col_from_lane(lane);
    const int up_row = N_half + gate_row;
    uint8_t* out = dst + et * tile_bytes;
    out[2 * lane] = __ldg(src.base + gate_row);
    out[2 * lane + 1] = __ldg(src.base + up_row);
    uint32_t* words = reinterpret_cast<uint32_t*>(out + kS6W13BaseBytes);
    for (int c = 0; c < chunks; ++c) {
      uint32_t l0 = 0, l1 = 0, h = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t dg = src.delta(gate_row, c * 8 + j);
        const uint32_t du = src.delta(up_row, c * 8 + j);
        const uint32_t nibbles = (dg & 15u) << (4 * (j & 3)) |
                                 (du & 15u) << (4 * (j & 3) + 16);
        (j < 4 ? l0 : l1) |= nibbles;
        h |= (dg >> 4) << (2 * j) | (du >> 4) << (2 * j + 16);
      }
      words[(c * kS6WordsPerChunk + 0) * 32 + lane] = l0;
      words[(c * kS6WordsPerChunk + 1) * 32 + lane] = l1;
      words[(c * kS6WordsPerChunk + 2) * 32 + lane] = h;
    }
  }
}

// W2 VEC4: thread = (expert, tile, lane); the lane owns row
// `qpn2_col_from_lane(lane)` of the tile and reads two groups per iteration k.
__global__ __launch_bounds__(256, 4) void s6_prepack_vec4_w2_kernel(
    const uint8_t* __restrict__ raw, uint8_t* __restrict__ dst, int E, int N,
    int G) {
  const int tiles = N >> 5, chunks = G >> 4;
  const size_t tile_bytes = s6_w2_tile_bytes(G);
  const size_t total = static_cast<size_t>(E) * tiles * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int lane = static_cast<int>(idx & 31u);
    const size_t et = idx >> 5;
    const int tile = static_cast<int>(et % static_cast<size_t>(tiles));
    const size_t e = et / static_cast<size_t>(tiles);
    const S6RawExpert src = S6RawExpert::at(raw, e, N, G);
    const int row = tile * 32 + qpn2_col_from_lane(lane);
    uint8_t* out = dst + et * tile_bytes;
    out[lane] = __ldg(src.base + row);
    uint32_t* words = reinterpret_cast<uint32_t*>(out + kS6W2BaseBytes);
    for (int c = 0; c < chunks; ++c) {
      uint32_t l0 = 0, l1 = 0, h = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t da = src.delta(row, c * 16 + 2 * k);
        const uint32_t db = src.delta(row, c * 16 + 2 * k + 1);
        const uint32_t nibbles = (da & 15u) << (4 * (k & 3)) |
                                 (db & 15u) << (4 * (k & 3) + 16);
        (k < 4 ? l0 : l1) |= nibbles;
        h |= (da >> 4) << (2 * k) | (db >> 4) << (2 * k + 16);
      }
      words[(c * kS6WordsPerChunk + 0) * 32 + lane] = l0;
      words[(c * kS6WordsPerChunk + 1) * 32 + lane] = l1;
      words[(c * kS6WordsPerChunk + 2) * 32 + lane] = h;
    }
  }
}

OnecatStatus reject(const char* why) {
  onecat::detail::set_last_error(
      "onecat_moe_nvfp4_qpn_prepack: scale_format 1 (6-bit scale planes) %s", why);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

OnecatStatus nvfp4_s6_prepack_check(const OnecatMoeNvfp4PrepackDesc* d) {
  if (!d->vec4_interleaved)
    return reject("needs the VEC4 layout (no plain QPN2 planes)");
  if (d->is_w13 ? !s6_w13_hidden_supported(d->k_cols)
                : !s6_w2_inter_supported(d->k_cols))
    return reject("does not support this k_cols for the layout");
  return ONECAT_OK;
}

OnecatStatus nvfp4_s6_prepack_scales(const OnecatMoeNvfp4PrepackDesc* d,
                                     cudaStream_t stream) {
  const int G = d->k_cols >> 4;
  const auto* raw = static_cast<const uint8_t*>(d->raw_scales);
  auto* dst = static_cast<uint8_t*>(d->dst_qscales);
  auto blocks = [](size_t threads) {
    return static_cast<unsigned>(
        std::min<size_t>(onecat::sm70::ceil_div<size_t>(threads, 256u), 65535u));
  };
  const size_t experts = static_cast<size_t>(d->num_experts);
  if (d->is_w13) {
    const int n_half = d->n_rows >> 1;
    s6_prepack_vec4_w13_kernel<<<blocks(experts * (n_half >> 5) * 32u), 256, 0,
                                 stream>>>(raw, dst, d->num_experts, n_half, G);
    return onecat::sm70::check_kernel_launch("s6_prepack_vec4_w13_kernel");
  }
  s6_prepack_vec4_w2_kernel<<<blocks(experts * (d->n_rows >> 5) * 32u), 256, 0,
                              stream>>>(raw, dst, d->num_experts, d->n_rows, G);
  return onecat::sm70::check_kernel_launch("s6_prepack_vec4_w2_kernel");
}

}  // namespace onecat::sm70::nvfp4_moe_detail

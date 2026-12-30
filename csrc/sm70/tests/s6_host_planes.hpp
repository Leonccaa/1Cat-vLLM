// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Host references of the six-bit scale planes shared by the NVFP4 scale-plane tests:
// test data of realistic spread and the card layouts of
// kernels/moe/skinny_moe_nvfp4_s6.cuh built on the CPU from FP8 scale rows.
#pragma once

#include "kernels/common/sm70_common.cuh"
#include "kernels/moe/skinny_moe_nvfp4_s6.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace s6_host {

constexpr int kTopK = 8;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1u) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
};

// Global scales of the test layers, small enough that the products of random E2M1
// codes with scale bytes up to 126 stay finite in half precision all the way through
// W13, the activation and W2 (a full layer overflows with scales near 0.01).
constexpr float kGlobalScaleW13 = 5e-4f;
constexpr float kGlobalScaleW2 = 2e-5f;

inline std::vector<float> make_global_scales(int E, float base, Rng& rng) {
  std::vector<float> gs(E);
  for (auto& v : gs) v = base * (1.0f + 0.01f * static_cast<float>(rng.next() % 100u));
  return gs;
}

// Outputs that carry information: finite and not zero (inf / NaN patterns repeat in
// any two runs, so they would make a byte comparison vacuous).
inline size_t count_informative(const std::vector<half>& v) {
  size_t n = 0;
  for (const half& x : v) {
    const uint16_t bits = std::bit_cast<uint16_t>(x);
    n += (bits & 0x7FFFu) != 0 && (bits & 0x7C00u) != 0x7C00u;
  }
  return n;
}

// Raw FP8 scales `[E][2I][G]` of realistic shape: bytes 49..126, every row
// spans 0..63 (a quarter of the rows exactly the limit of 63).
inline std::vector<uint8_t> make_scales(int E, int rows, int G, Rng& rng) {
  std::vector<uint8_t> out(static_cast<size_t>(E) * rows * G);
  for (size_t row = 0; row < static_cast<size_t>(E) * rows; ++row) {
    uint8_t* r = out.data() + row * G;
    const uint32_t base = 49u + static_cast<uint32_t>(rng.next() % 15u);
    const bool full_span = (rng.next() & 3u) == 0u;
    const uint32_t span_cap = full_span ? 63u : 1u + rng.next() % 62u;
    for (int g = 0; g < G; ++g)
      r[g] = static_cast<uint8_t>(base + rng.next() % (span_cap + 1u));
    if (full_span) {
      r[rng.next() % G] = static_cast<uint8_t>(base);
      r[rng.next() % G] = static_cast<uint8_t>(base + 63u);
    }
  }
  return out;
}

// Card layout of the W13 VEC4 decode planes, see skinny_moe_nvfp4_s6.cuh.
inline std::vector<uint8_t> build_w13_planes(const std::vector<uint8_t>& raw, int E,
                                      int I, int G) {
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  const int tiles = I / 32, chunks = G / 8;
  const size_t tile_bytes = s6_w13_tile_bytes(G);
  std::vector<uint8_t> out(static_cast<size_t>(E) * tiles * tile_bytes, 0);
  auto raw_row = [&](int e, int row) {
    return raw.data() + (static_cast<size_t>(e) * 2 * I + row) * G;
  };
  for (int e = 0; e < E; ++e) {
    for (int t = 0; t < tiles; ++t) {
      uint8_t* tile = out.data() + (static_cast<size_t>(e) * tiles + t) * tile_bytes;
      uint32_t* words = reinterpret_cast<uint32_t*>(tile + 64);
      for (int lane = 0; lane < 32; ++lane) {
        const int row = t * 32 + onecat::sm70::qpn2_col_from_lane(lane);
        const uint8_t* gate = raw_row(e, row);
        const uint8_t* up = raw_row(e, I + row);
        const uint8_t gate_base = *std::min_element(gate, gate + G);
        const uint8_t up_base = *std::min_element(up, up + G);
        tile[2 * lane] = gate_base;
        tile[2 * lane + 1] = up_base;
        for (int c = 0; c < chunks; ++c) {
          uint32_t l0 = 0, l1 = 0, h = 0;
          for (int j = 0; j < 8; ++j) {
            const uint32_t dg = gate[c * 8 + j] - gate_base;
            const uint32_t du = up[c * 8 + j] - up_base;
            uint32_t& l = (j < 4) ? l0 : l1;
            l |= (dg & 15u) << (4 * (j & 3)) | (du & 15u) << (4 * (j & 3) + 16);
            h |= (dg >> 4) << (2 * j) | (du >> 4) << (2 * j + 16);
          }
          words[(c * 3 + 0) * 32 + lane] = l0;
          words[(c * 3 + 1) * 32 + lane] = l1;
          words[(c * 3 + 2) * 32 + lane] = h;
        }
      }
    }
  }
  return out;
}

// Card layout of the W2 VEC4 decode planes, see skinny_moe_nvfp4_s6.cuh.
inline std::vector<uint8_t> build_w2_planes(const std::vector<uint8_t>& rows, int E, int H,
                                     int G) {
  using onecat::sm70::nvfp4_moe_detail::s6_w2_tile_bytes;
  const int tiles = H / 32, chunks = G / 16;
  const size_t tile_bytes = s6_w2_tile_bytes(G);
  std::vector<uint8_t> out(static_cast<size_t>(E) * tiles * tile_bytes, 0);
  for (int e = 0; e < E; ++e) {
    for (int t = 0; t < tiles; ++t) {
      uint8_t* tile = out.data() + (static_cast<size_t>(e) * tiles + t) * tile_bytes;
      uint32_t* words = reinterpret_cast<uint32_t*>(tile + 32);
      for (int lane = 0; lane < 32; ++lane) {
        const uint8_t* row =
            rows.data() + (static_cast<size_t>(e) * H + t * 32 + lane) * G;
        const uint8_t base = *std::min_element(row, row + G);
        tile[lane] = base;
        for (int c = 0; c < chunks; ++c) {
          uint32_t l0 = 0, l1 = 0, h = 0;
          for (int k = 0; k < 8; ++k) {
            const uint32_t da = row[c * 16 + 2 * k] - base;
            const uint32_t db = row[c * 16 + 2 * k + 1] - base;
            uint32_t& l = (k < 4) ? l0 : l1;
            l |= (da & 15u) << (4 * (k & 3)) | (db & 15u) << (4 * (k & 3) + 16);
            h |= (da >> 4) << (2 * k) | (db >> 4) << (2 * k + 16);
          }
          words[(c * 3 + 0) * 32 + lane] = l0;
          words[(c * 3 + 1) * 32 + lane] = l1;
          words[(c * 3 + 2) * 32 + lane] = h;
        }
      }
    }
  }
  return out;
}


// Raw card-independent planes of crates/onecat-weights/src/scale_planes.rs for
// `[E][N][G]` FP8 scale bytes: per expert base[N], lo[N*G/2], hi[N*G/4].
inline std::vector<uint8_t> encode_raw_planes(const std::vector<uint8_t>& scales,
                                              int E, int N, int G) {
  const size_t per_expert = static_cast<size_t>(N) * (1 + 3 * G / 4);
  std::vector<uint8_t> out(static_cast<size_t>(E) * per_expert, 0);
  for (int e = 0; e < E; ++e) {
    uint8_t* base = out.data() + e * per_expert;
    uint8_t* lo = base + N;
    uint8_t* hi = lo + static_cast<size_t>(N) * G / 2;
    for (int n = 0; n < N; ++n) {
      const uint8_t* row = scales.data() + (static_cast<size_t>(e) * N + n) * G;
      const uint8_t min = *std::min_element(row, row + G);
      base[n] = min;
      for (int g = 0; g < G; ++g) {
        const uint32_t delta = row[g] - min;
        lo[static_cast<size_t>(n) * G / 2 + g / 2] |= (delta & 15u) << (4 * (g % 2));
        hi[static_cast<size_t>(n) * G / 4 + g / 4] |= (delta >> 4) << (2 * (g % 4));
      }
    }
  }
  return out;
}

struct Routing {
  std::vector<int32_t> perm, gids, goff;
  int slots = 0;
};

// Every token picks 8 distinct experts; groups sorted by expert, unused group
// entries empty (goff == slots), as the compact plan kernel leaves them.
inline Routing make_routing(int M, int E, Rng& rng) {
  Routing r;
  r.slots = M * kTopK;
  std::vector<std::vector<int>> per_expert(E);
  for (int t = 0; t < M; ++t) {
    std::vector<int> pool(E);
    std::iota(pool.begin(), pool.end(), 0);
    for (int k = 0; k < kTopK; ++k) {
      const int pick = k + static_cast<int>(rng.next() % (E - k));
      std::swap(pool[k], pool[pick]);
      per_expert[pool[k]].push_back(t * kTopK + k);
    }
  }
  const int groups = std::min(r.slots, E);
  r.gids.assign(groups, 0);
  r.goff.assign(groups + 1, r.slots);
  int g = 0, pos = 0;
  for (int e = 0; e < E; ++e) {
    if (per_expert[e].empty()) continue;
    r.gids[g] = e;
    r.goff[g] = pos;
    for (int s : per_expert[e]) r.perm.push_back(s);
    pos += static_cast<int>(per_expert[e].size());
    ++g;
  }
  r.goff[g] = pos;
  return r;
}

}  // namespace s6_host

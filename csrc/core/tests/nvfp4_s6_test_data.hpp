// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Card-independent test data of the NVFP4 scale-plane tests of every library:
// FP8 scale rows of realistic spread, their raw six-bit planes and the routing
// of the skinny experts.
#pragma once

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

// Global scales of the test layers, small enough that the products of random
// E2M1 codes with scale bytes up to 126 stay finite in half precision all the
// way through W13, the activation and W2 (a full layer overflows with scales
// near 0.01).
constexpr float kGlobalScaleW13 = 5e-4f;
constexpr float kGlobalScaleW2 = 2e-5f;

inline std::vector<float> make_global_scales(int E, float base, Rng& rng) {
  std::vector<float> gs(E);
  for (auto& v : gs)
    v = base * (1.0f + 0.01f * static_cast<float>(rng.next() % 100u));
  return gs;
}

// Outputs that carry information: finite and not zero (inf / NaN patterns
// repeat in any two runs, so they would make a byte comparison vacuous).
inline size_t count_informative(const std::vector<half>& v) {
  size_t n = 0;
  for (const half& x : v) {
    const uint16_t bits = std::bit_cast<uint16_t>(x);
    n += (bits & 0x7FFFu) != 0 && (bits & 0x7C00u) != 0x7C00u;
  }
  return n;
}

// Raw FP8 scales `[E][rows][G]` of realistic shape: bytes 49..126, every row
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

// Raw card-independent planes of crates/onecat-weights/src/scale_planes.rs for
// `[E][N][G]` FP8 scale bytes: per expert base[N], lo[N*G/2], hi[N*G/4].
inline std::vector<uint8_t> encode_raw_planes(
    const std::vector<uint8_t>& scales, int E, int N, int G) {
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
        lo[static_cast<size_t>(n) * G / 2 + g / 2] |= (delta & 15u)
                                                      << (4 * (g % 2));
        hi[static_cast<size_t>(n) * G / 4 + g / 4] |= (delta >> 4)
                                                      << (2 * (g % 4));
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

// SPDX-License-Identifier: Apache-2.0
// Shared by bench_local_topk and test_local_topk_ties: tie-heavy logit generators and the CPU
// reference of onecat_local_topk_fp16 (set, order, probe, and the logsumexp: in double against a
// tolerance, and in the summation order of the kernel for a bit-exact comparison).

#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace local_topk_ref {

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  double uniform() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }
};

inline uint16_t to_half_bits(float v) { return __half_as_ushort(__float2half_rn(v)); }
inline float from_half_bits(uint16_t b) { return __half2float(__ushort_as_half(b)); }

inline std::vector<uint16_t> make_logits(const std::string& dist, int rows, int vocab, int top_k) {
  std::vector<uint16_t> out(static_cast<size_t>(rows) * vocab);
  Rng rng{0x2545F4914F6CDD1Dull ^ static_cast<uint64_t>(vocab)};
  for (int r = 0; r < rows; ++r) {
    uint16_t* row = out.data() + static_cast<size_t>(r) * vocab;
    for (int i = 0; i < vocab; ++i) {
      if (dist == "equal") {
        row[i] = to_half_bits(0.5f);
      } else if (dist.rfind("crowd", 0) == 0) {
        row[i] = to_half_bits(-1.0f - 7.0f * static_cast<float>(rng.uniform()));
      } else if (dist == "coarse") {
        row[i] = to_half_bits(static_cast<float>(static_cast<int>(rng.next() % 65) - 32) * 0.25f);
      } else {
        // sum of four uniforms: bell shape, sigma about 2.3 * 1.15
        double g = 0.0;
        for (int q = 0; q < 4; ++q) g += rng.uniform() - 0.5;
        row[i] = to_half_bits(static_cast<float>(g * 3.5));
      }
    }
    if (dist == "gauss" || dist == "special") {
      // a head of large logits, with duplicates among them
      for (int j = 0; j < 4 * top_k; ++j) {
        const int pos = static_cast<int>(rng.next() % vocab);
        row[pos] = to_half_bits(16.0f + static_cast<float>(rng.next() % 40) * 0.125f);
      }
    }
    if (dist.rfind("crowd", 0) == 0) {
      // "crowd<N>": exactly N positions hold distinct-ish positive values that share one high byte
      // (0x3C00..0x3CFF), so the cut byte of the radix selection holds N candidates (K <= N).
      const int crowd = std::atoi(dist.c_str() + 5);
      std::vector<char> taken(vocab, 0);
      for (int placed = 0; placed < crowd;) {
        const int pos = static_cast<int>(rng.next() % vocab);
        if (taken[pos]) continue;
        taken[pos] = 1;
        row[pos] = static_cast<uint16_t>(0x3C00u + rng.next() % 256u);
        ++placed;
      }
    }
    if (dist == "special") {
      for (int j = 0; j < vocab / 100 + 8; ++j) {
        const int pos = static_cast<int>(rng.next() % vocab);
        static const uint16_t kSpecial[] = {0x7E00, 0x7C00, 0xFC00, 0x0000, 0x8000, 0xFE01, 0x7BFF};
        row[pos] = kSpecial[rng.next() % 7];
      }
    }
    if (dist == "few") {
      for (int i = 0; i < vocab; ++i) row[i] = 0xFC00;  // -inf
      for (int j = 0; j < top_k / 2 + 1; ++j) {
        row[rng.next() % vocab] = to_half_bits(static_cast<float>(j) * 0.5f);
      }
    }
  }
  return out;
}

// Ordered key of an FP16 value as the kernel ranks it: NaN lowest, -inf next, both zeros equal.
inline uint16_t ordered_key(uint16_t bits) {
  if ((bits & 0x7FFF) > 0x7C00) return 0;
  if ((bits & 0x7FFF) == 0) bits = 0;
  return (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000);
}

struct TopkOutputs {
  std::vector<float> vals, lse, probe;
  std::vector<int32_t> ids;
  std::vector<uint32_t> packed;
};

struct TopkCase {
  int rows, vocab, top_k;
  std::vector<uint16_t> logits;
  std::vector<int32_t> probe_ids;
};

// The structural checks against the CPU reference; returns the number of failures.
inline int check_reference(const TopkCase& c, const TopkOutputs& o) {
  int failures = 0;
  const int k = c.top_k;
  for (int r = 0; r < c.rows; ++r) {
    const uint16_t* row = c.logits.data() + static_cast<size_t>(r) * c.vocab;
    std::vector<int> valid;
    for (int i = 0; i < c.vocab; ++i) {
      if (ordered_key(row[i]) > 0x03FF) valid.push_back(i);
    }
    std::stable_sort(valid.begin(), valid.end(), [&](int a, int b) {
      return ordered_key(row[a]) > ordered_key(row[b]);
    });
    const int k_eff = std::min<int>(k, static_cast<int>(valid.size()));
    for (int j = 0; j < k; ++j) {
      const size_t at = static_cast<size_t>(r) * k + j;
      const int want_id = j < k_eff ? valid[j] : -1;
      const float want_val = j < k_eff ? from_half_bits(row[valid[j]]) : -INFINITY;
      // +0 and -0 rank equal; the kernel reports +0.
      const bool same_val = (want_val == 0.0f && o.vals[at] == 0.0f) || o.vals[at] == want_val;
      if (o.ids[at] != want_id || !same_val) {
        if (++failures <= 5) {
          std::printf("  row %d rank %d: id %d val %g, want id %d val %g\n", r, j, o.ids[at],
                      o.vals[at], want_id, want_val);
        }
      }
    }
    double max_val = -INFINITY;
    for (int i : valid) max_val = std::max<double>(max_val, from_half_bits(row[i]));
    double want_lse = -INFINITY;
    if (!valid.empty() && std::isfinite(max_val)) {
      double sum = 0.0;
      for (int i : valid) sum += std::exp(from_half_bits(row[i]) - max_val);
      want_lse = max_val + std::log(sum);
    } else if (!valid.empty()) {
      want_lse = max_val;
    }
    const double got = o.lse[r];
    const bool lse_ok = (std::isinf(want_lse) || std::isinf(got))
                            ? got == want_lse
                            : std::fabs(got - want_lse) <= 1e-5 * std::max(1.0, std::fabs(want_lse));
    if (!lse_ok && ++failures <= 5) std::printf("  row %d lse %.9g want %.9g\n", r, got, want_lse);
    const int pid = c.probe_ids[r];
    const float want_probe = from_half_bits(row[pid]);
    const float got_probe = o.probe[r];
    const bool probe_ok = std::isnan(want_probe) ? got_probe == -INFINITY : got_probe == want_probe;
    if (!probe_ok && ++failures <= 5) {
      std::printf("  row %d probe %g want %g\n", r, got_probe, want_probe);
    }
  }
  return failures;
}


// Number of words of the packed rows (stride 2K + 2: vals, ids, lse, probe) that differ bit for bit
// from the separate outputs.
inline int packed_mismatches(const TopkOutputs& o, int rows, int top_k) {
  const int stride = 2 * top_k + 2;
  int bad = 0;
  for (int r = 0; r < rows; ++r) {
    const uint32_t* p = o.packed.data() + static_cast<size_t>(r) * stride;
    for (int j = 0; j < top_k; ++j) {
      bad += std::memcmp(&p[j], &o.vals[static_cast<size_t>(r) * top_k + j], 4) != 0;
      bad += static_cast<int32_t>(p[top_k + j]) != o.ids[static_cast<size_t>(r) * top_k + j];
    }
    bad += std::memcmp(&p[2 * top_k], &o.lse[r], 4) != 0;
    bad += std::memcmp(&p[2 * top_k + 1], &o.probe[r], 4) != 0;
  }
  return bad;
}

// The sum of the logsumexp terms in the order of the kernel, in float: thread t of the 512 adds the
// terms of its elements in order (16-byte vectors of 8 first if the row is aligned, then the
// scalar tail), each warp reduces with the xor butterfly 16, 8, 4, 2, 1, and the 16 warp sums are
// added in warp order. `terms` holds the term of every element (0 for elements that do not count).
inline float kernel_order_sum(const float* terms, int vocab, bool aligned16) {
  constexpr int kThreads = 512, kWarps = kThreads / 32;
  const int vec_n = aligned16 ? (vocab >> 3) : 0;
  float total = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    float v[32];
    for (int lane = 0; lane < 32; ++lane) {
      const int tid = w * 32 + lane;
      float s = 0.0f;
      for (int i = tid; i < vec_n; i += kThreads) {
        for (int j = 0; j < 8; ++j) s += terms[(i << 3) + j];
      }
      for (int i = (vec_n << 3) + tid; i < vocab; i += kThreads) s += terms[i];
      v[lane] = s;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
      float next[32];
      for (int lane = 0; lane < 32; ++lane) next[lane] = v[lane] + v[lane ^ mask];
      std::copy(next, next + 32, v);
    }
    total += v[0];
  }
  return total;
}

}  // namespace local_topk_ref

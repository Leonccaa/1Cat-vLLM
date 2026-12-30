// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// onecat_tp_merge_topk_and_sample as the sampled MTP draft uses it: four shards that each hold their
// scores and then their ids (gathered_rows), the distribution it reports (out_merged_probs) against a
// CPU FP64 reference, and how often it draws each token against that same distribution.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, ...)                                            \
  do {                                                              \
    ++g_checks;                                                     \
    if (!(cond)) {                                                  \
      if (g_failures < 20) {                                        \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                          \
        std::fprintf(stderr, "\n");                                 \
      }                                                             \
      ++g_failures;                                                 \
    }                                                               \
  } while (0)

constexpr int kShards = 4;
constexpr int kTop = 32;
constexpr int kShardVocab = 512;

struct Knobs {
  const char* name;
  float temperature, top_p;
  int32_t top_k;
  float min_p;
};

using Scores = std::vector<float>;  // [kShards * kShardVocab]
using Dist = std::vector<std::pair<int32_t, double>>;

Dist reference(const Scores& row, const Knobs& s) {
  std::vector<std::pair<float, int32_t>> c;
  for (size_t i = 0; i < row.size(); ++i)
    if (std::isfinite(row[i])) c.push_back({row[i], static_cast<int32_t>(i)});
  std::sort(c.begin(), c.end(), [](auto& a, auto& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  if (c.size() > size_t(kTop)) c.resize(kTop);
  if (c.empty()) return {};
  if (!(s.temperature > 0.0f) || s.top_k == 1) return {{c[0].second, 1.0}};
  if (s.top_k > 0 && size_t(s.top_k) < c.size()) c.resize(s.top_k);
  std::vector<double> w;
  double sum = 0.0;
  for (auto& x : c) {
    double v = std::exp((double(x.first) - c[0].first) / s.temperature);
    if (s.min_p > 0.0f && v < s.min_p) v = 0.0;
    w.push_back(v);
    sum += v;
  }
  if (s.top_p > 0.0f && s.top_p < 1.0f) {
    double cum = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
      const double p = w[i] / sum;
      const bool tie = i > 0 && c[i].first == c[i - 1].first && w[i - 1] > 0.0;
      if (i > 0 && cum >= s.top_p && !tie) w[i] = 0.0;
      cum += p;
    }
  }
  double kept = 0.0;
  for (double v : w) kept += v;
  Dist d;
  for (size_t i = 0; i < w.size(); ++i)
    if (w[i] > 0.0) d.push_back({c[i].second, w[i] / kept});
  return d;
}

template <class T>
class Buf {
 public:
  Buf(size_t n, cudaStream_t s) : n_(n), s_(s) { CHECK(cudaMalloc(&p_, n * sizeof(T)) == cudaSuccess, "malloc"); }
  Buf(const std::vector<T>& v, cudaStream_t s) : Buf(v.size(), s) {
    cudaMemcpyAsync(p_, v.data(), n_ * sizeof(T), cudaMemcpyHostToDevice, s_);
    cudaStreamSynchronize(s_);
  }
  ~Buf() { cudaFree(p_); }
  std::vector<T> get() const {
    std::vector<T> v(n_);
    cudaMemcpyAsync(v.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost, s_);
    cudaStreamSynchronize(s_);
    return v;
  }
  T* ptr() const { return static_cast<T*>(p_); }

 private:
  void* p_ = nullptr;
  size_t n_;
  cudaStream_t s_;
};

struct Out {
  std::vector<int32_t> tokens, ids;
  std::vector<float> probs;
};

Out draw(const std::vector<Scores>& rows, const std::vector<Knobs>& knobs,
         const std::vector<uint64_t>& seeds, OnecatStream st) {
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  const int m = static_cast<int>(rows.size());
  std::vector<uint32_t> gathered(size_t(kShards) * 2 * m * kTop);
  for (int r = 0; r < kShards; ++r) {
    auto* vals = reinterpret_cast<float*>(gathered.data() + size_t(r) * 2 * m * kTop);
    auto* ids = reinterpret_cast<int32_t*>(vals + size_t(m) * kTop);
    for (int b = 0; b < m; ++b) {
      std::vector<std::pair<float, int32_t>> c;
      for (int i = r * kShardVocab; i < (r + 1) * kShardVocab; ++i) c.push_back({rows[b][i], i});
      std::partial_sort(c.begin(), c.begin() + kTop, c.end(), [](auto& x, auto& y) {
        return x.first > y.first || (x.first == y.first && x.second < y.second);
      });
      for (int i = 0; i < kTop; ++i) {
        const bool ok = std::isfinite(c[i].first);
        vals[size_t(b) * kTop + i] = ok ? c[i].first : -INFINITY;
        ids[size_t(b) * kTop + i] = ok ? c[i].second : -1;
      }
    }
  }
  std::vector<float> t, p, q;
  std::vector<int32_t> k;
  for (const Knobs& s : knobs) {
    t.push_back(s.temperature);
    p.push_back(s.top_p);
    k.push_back(s.top_k);
    q.push_back(s.min_p);
  }
  Buf<uint32_t> d_g(gathered, cs);
  Buf<float> d_t(t, cs), d_p(p, cs), d_q(q, cs), d_probs(size_t(m) * kTop, cs);
  Buf<int32_t> d_k(k, cs), d_tok(m, cs), d_ids(size_t(m) * kTop, cs);
  Buf<uint64_t> d_seeds(seeds, cs);
  OnecatTpMergeSampleDesc d{};
  d.gathered_vals = reinterpret_cast<const float*>(d_g.ptr());
  d.gathered_ids = reinterpret_cast<const int32_t*>(d_g.ptr()) + size_t(m) * kTop;
  d.gathered_rows = 2 * m;
  d.temperatures = d_t.ptr();
  d.top_ps = d_p.ptr();
  d.top_ks = d_k.ptr();
  d.min_ps = d_q.ptr();
  d.seeds = d_seeds.ptr();
  d.out_token_ids = d_tok.ptr();
  d.out_merged_ids = d_ids.ptr();
  d.out_merged_probs = d_probs.ptr();
  d.tp_size = kShards;
  d.num_rows = m;
  d.k = kTop;
  CHECK(onecat_tp_merge_topk_and_sample(&d, st) == ONECAT_OK, "%s", onecat_last_error());
  return {d_tok.get(), d_ids.get(), d_probs.get()};
}

void compare(const char* name, const Dist& want, const Out& got, int row) {
  double sum = 0.0;
  size_t kept = 0;
  for (int i = 0; i < kTop; ++i) {
    const float p = got.probs[size_t(row) * kTop + i];
    sum += p;
    if (p <= 0.0f) continue;
    CHECK(kept < want.size(), "%s: more tokens than the reference's %zu", name, want.size());
    if (kept < want.size()) {
      const int32_t id = got.ids[size_t(row) * kTop + i];
      CHECK(id == want[kept].first, "%s: token %zu is %d, not %d", name, kept, id, want[kept].first);
      CHECK(std::abs(p - want[kept].second) < 2e-6, "%s: token %d has %.8f, not %.8f", name, id, p, want[kept].second);
    }
    ++kept;
  }
  CHECK(kept == want.size(), "%s: %zu tokens, not %zu", name, kept, want.size());
  CHECK(want.empty() ? sum == 0.0 : std::abs(sum - 1.0) < 1e-6, "%s: probabilities sum to %.8f", name, sum);
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "no session: %s\n", onecat_last_error());
    return 1;
  }
  cudaSetDevice(0);
  const OnecatStream st = onecat_session_compute_stream(sess);
  std::mt19937_64 rng(20261221);
  std::normal_distribution<float> nd(0.0f, 2.5f);
  const std::vector<Knobs> all = {
      {"plain", 1.0f, 1.0f, 0, 0.0f},      {"the default of Qwen", 1.0f, 0.95f, 20, 0.0f},
      {"cold", 0.3f, 1.0f, 0, 0.0f},       {"nucleus", 0.8f, 0.6f, 0, 0.0f},
      {"min_p", 1.2f, 1.0f, 0, 0.1f},      {"all at once", 0.9f, 0.9f, 12, 0.02f},
      {"greedy", 0.0f, 0.9f, 20, 0.0f},    {"top_k of one", 1.0f, 1.0f, 1, 0.0f},
  };

  // The reported distribution, one row per setting, rows mixed in one call.
  for (int round = 0; round < 32; ++round) {
    std::vector<Scores> rows;
    std::vector<uint64_t> seeds;
    for (size_t b = 0; b < all.size(); ++b) {
      Scores s(size_t(kShards) * kShardVocab);
      // Coarse steps give ties inside and across the shards.
      for (float& x : s) x = round % 2 == 0 ? nd(rng) : std::round(nd(rng) * 2.0f) / 2.0f;
      rows.push_back(s);
      seeds.push_back(rng());
    }
    const Out got = draw(rows, all, seeds, st);
    for (size_t b = 0; b < all.size(); ++b) {
      const Dist want = reference(rows[b], all[b]);
      compare(all[b].name, want, got, static_cast<int>(b));
      CHECK(std::any_of(want.begin(), want.end(), [&](auto& x) { return x.first == got.tokens[b]; }),
            "%s: drew %d, which has no probability", all[b].name, got.tokens[b]);
    }
  }

  // No finite score at all: a token is still named, and it has no distribution.
  {
    const Scores none(size_t(kShards) * kShardVocab, -INFINITY);
    const Out got = draw({none}, {all[0]}, {7}, st);
    compare("nothing finite", {}, got, 0);
    CHECK(got.tokens[0] == 0, "nothing finite: drew %d", got.tokens[0]);
  }

  // Frequencies: 40 x 4096 draws of one row under seeds built the way the draft builds them.
  Scores row(size_t(kShards) * kShardVocab);
  for (float& x : row) x = nd(rng);
  for (const Knobs& s : all) {
    const Dist want = reference(row, s);
    std::vector<double> seen(want.size(), 0.0);
    double draws = 0.0;
    for (int round = 0; round < 40; ++round) {
      const int m = 4096;
      std::vector<uint64_t> seeds;
      for (int b = 0; b < m; ++b) {
        const uint64_t request = uint64_t(round) * m + b;
        seeds.push_back((request ^ 0xD4AF75EED0000001ull) + uint64_t(b % 3) * 0x9E3779B97F4A7C15ull);
      }
      const Out got = draw(std::vector<Scores>(m, row), std::vector<Knobs>(m, s), seeds, st);
      for (int32_t t : got.tokens) {
        const auto at = std::find_if(want.begin(), want.end(), [&](auto& x) { return x.first == t; });
        CHECK(at != want.end(), "%s: drew %d, which has no probability", s.name, t);
        if (at != want.end()) seen[at - want.begin()] += 1.0;
        draws += 1.0;
      }
    }
    // Chi-square over the tokens expected at least 20 times, the rest as one cell.
    double chi2 = 0.0, rest_p = 0.0, rest_n = 0.0;
    int cells = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const double e = want[i].second * draws;
      if (e < 20.0) {
        rest_p += want[i].second;
        rest_n += seen[i];
        continue;
      }
      chi2 += (seen[i] - e) * (seen[i] - e) / e;
      ++cells;
    }
    if (rest_p * draws >= 20.0) {
      chi2 += (rest_n - rest_p * draws) * (rest_n - rest_p * draws) / (rest_p * draws);
      ++cells;
    }
    const double df = std::max(cells - 1, 0);
    const double z = df > 0 ? (chi2 - df) / std::sqrt(2.0 * df) : 0.0;
    CHECK(z < 4.5, "%s: chi-square %.1f for %d cells", s.name, chi2, cells);
    std::printf("%-20s %2zu tokens, %.0f draws, chi-square %.1f for %d cells\n", s.name, want.size(), draws, chi2, cells);
  }
  onecat_session_destroy(sess);
  std::printf("%s: %d checks, %d failed\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}

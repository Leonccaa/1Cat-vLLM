// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_qsa_index_score and its gated form with any number of rows a sequence, as
// rounds have that check a different number of drafts for every request:
//   - every score against FP64;
//   - a row has the same bits as in a call in which every sequence begins at a
//     multiple of 8 rows;
//   - what lies behind a sequence's keys is -INF, or untouched if gated, and a
//     sequence below the gate is left alone.
// --bench prints the time of a call for 32 and 64 sequences instead.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

namespace {

#define REQUIRE(cond, ...)                                               \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
      std::fprintf(stderr, __VA_ARGS__);                                 \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error()); \
      return false;                                                      \
    }                                                                    \
  } while (0)
#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK, "%s", #expr)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess, "%s", #expr)

constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kGroups = 4;  // keys a page
constexpr float kUntouched = 12345.0f;

struct Rng {
  uint64_t s;
  uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<uint32_t>(s >> 11);
  }
  int below(int n) { return static_cast<int>(next() % static_cast<uint32_t>(n)); }
  __half half() {
    return __float2half(static_cast<float>(next() & 0xffffu) / 32768.0f - 1.0f);
  }
};

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n;
  explicit Dev(size_t count) : n(count) {
    if (cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess)
      p = nullptr;
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
    if (p && cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice) !=
                 cudaSuccess) {
      cudaFree(p);
      p = nullptr;
    }
  }
  ~Dev() {
    if (p) cudaFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
};

// The keys of all sequences and where they lie.
struct Keys {
  int max_pages;
  std::vector<int32_t> lens;   // keys of a sequence
  std::vector<int32_t> table;  // [sequences, max_pages]
  std::vector<__half> rows;    // [pages, kGroups, kDim]
};

Keys make_keys(const std::vector<int32_t>& lens, int max_pages, bool holes,
               uint64_t seed) {
  Rng rng{seed};
  Keys k{max_pages, lens, {}, {}};
  int pages = 0;
  for (int32_t len : lens) {
    for (int p = 0; p < max_pages; ++p) {
      const bool used = p * kGroups < len && !(holes && rng.below(29) == 0);
      k.table.push_back(used ? pages++ : -1);
    }
  }
  // The pages of a sequence do not lie in a row.
  std::vector<int32_t> place(pages);
  for (int i = 0; i < pages; ++i) place[i] = i;
  for (int i = pages - 1; i > 0; --i) std::swap(place[i], place[rng.below(i + 1)]);
  for (int32_t& p : k.table) p = p < 0 ? p : place[p];
  k.rows.resize(static_cast<size_t>(pages) * kGroups * kDim);
  for (__half& x : k.rows) x = rng.half();
  return k;
}

// Scores [rows.size(), max_pages * kGroups] for queries that go by a row's number
// `id`, so that a row can be asked again in another call.
struct Row {
  int seq, id;
};

bool score(OnecatSession sess, OnecatStream st, const Keys& k,
           const Dev<__half>& keys, const std::vector<Row>& rows, bool gated,
           int gate, std::vector<float>& out) {
  std::vector<__half> q(rows.size() * kHeads * kDim);
  std::vector<int32_t> seqs;
  for (size_t r = 0; r < rows.size(); ++r) {
    Rng rng{0x9e3779b97f4a7c15ull * static_cast<uint64_t>(rows[r].id + 1)};
    for (int i = 0; i < kHeads * kDim; ++i) q[r * kHeads * kDim + i] = rng.half();
    seqs.push_back(rows[r].seq);
  }
  const size_t cols = static_cast<size_t>(k.max_pages) * kGroups;
  out.assign(rows.size() * cols, kUntouched);
  Dev<__half> d_q(q);
  Dev<int32_t> d_table(k.table), d_seqs(seqs), d_lens(k.lens);
  Dev<float> d_out(out);
  REQUIRE(d_q.p && d_table.p && d_seqs.p && d_lens.p && d_out.p, "alloc");
  // A copy from pageable memory may still be under way when cudaMemcpy returns.
  REQUIRE_CUDA(cudaDeviceSynchronize());
  OnecatQsaScorerDesc d{};
  d.q_idx = d_q.p;
  d.k_idx_cache = keys.p;
  d.block_table = d_table.p;
  d.token_to_seq = d_seqs.p;
  d.seq_lens = d_lens.p;
  d.out_scores = d_out.p;
  d.num_rows = static_cast<int32_t>(rows.size());
  d.idx_heads = kHeads;
  d.idx_dim = kDim;
  d.page_size = kGroups;
  d.max_pages = k.max_pages;
  if (gated)
    REQUIRE_OK(onecat_qsa_index_score_gated(sess, &d, gate, st));
  else
    REQUIRE_OK(onecat_qsa_index_score(sess, &d, st));
  REQUIRE_OK(onecat_stream_sync(st));
  REQUIRE_CUDA(cudaMemcpy(out.data(), d_out.p, out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
  return true;
}

float exact(const Keys& k, const Row& row, int phys, int group) {
  Rng rng{0x9e3779b97f4a7c15ull * static_cast<uint64_t>(row.id + 1)};
  const __half* key =
      k.rows.data() + (static_cast<size_t>(phys) * kGroups + group) * kDim;
  double sum = 0.0;
  for (int h = 0; h < kHeads; ++h) {
    double dot = 0.0;
    for (int i = 0; i < kDim; ++i)
      dot += static_cast<double>(__half2float(rng.half())) *
             static_cast<double>(__half2float(key[i]));
    sum += std::max(dot, 0.0);
  }
  return static_cast<float>(sum);
}

// `runs`: the rows of each sequence in their order; -n: n rows without a sequence.
bool check(OnecatSession sess, OnecatStream st, const char* what,
           const std::vector<int>& runs, uint64_t seed) {
  Rng rng{seed};
  const int max_pages = 90;
  std::vector<int32_t> lens;
  std::vector<Row> rows, aligned;
  std::vector<size_t> twin;  // where a row lies in the aligned call
  int id = 0;
  for (int run : runs) {
    const int seq = run < 0 ? -1 : static_cast<int>(lens.size());
    if (run > 0)
      lens.push_back(lens.size() % 7 == 3 ? rng.below(12)
                                          : 1 + rng.below(max_pages * kGroups));
    for (int i = 0; i < std::abs(run); ++i) {
      rows.push_back({seq, id});
      twin.push_back(aligned.size());
      aligned.push_back({seq, id++});
    }
    while (aligned.size() % 8 != 0) aligned.push_back(aligned.back());
  }
  const Keys k = make_keys(lens, max_pages, true, seed + 1);
  Dev<__half> keys(k.rows);
  REQUIRE(keys.p, "keys");
  const size_t cols = static_cast<size_t>(max_pages) * kGroups;
  for (int form = 0; form < 3; ++form) {
    const bool gated = form > 0;
    const int gate = form == 2 ? 40 : 0;
    std::vector<float> got, want;
    if (!score(sess, st, k, keys, rows, gated, gate, got)) return false;
    if (!score(sess, st, k, keys, aligned, gated, gate, want)) return false;
    for (size_t r = 0; r < rows.size(); ++r) {
      const float* g = got.data() + r * cols;
      REQUIRE(std::memcmp(g, want.data() + twin[r] * cols, cols * 4) == 0,
              "%s, form %d: row %zu has other bits than in the aligned call",
              what, form, r);
      const int seq = rows[r].seq;
      const int len = seq < 0 ? 0 : lens[seq];
      for (size_t c = 0; c < cols; ++c) {
        const bool seen = static_cast<int>(c) < len && !(gated && len <= gate);
        if (!seen) {
          REQUIRE(gated ? g[c] == kUntouched : (std::isinf(g[c]) && g[c] < 0),
                  "%s, form %d: row %zu, key %zu of %d is %g", what, form, r, c,
                  len, g[c]);
          continue;
        }
        const int phys = k.table[static_cast<size_t>(seq) * max_pages + c / kGroups];
        if (phys < 0) {
          REQUIRE(std::isinf(g[c]) && g[c] < 0, "%s: a key without a page", what);
          continue;
        }
        if ((r * 31 + c) % 5 != 0) continue;  // FP64 on one CPU takes its time
        const float e = exact(k, rows[r], phys, static_cast<int>(c) % kGroups);
        REQUIRE(std::fabs(g[c] - e) <= 1e-4f * (1.0f + e),
                "%s, form %d: row %zu, key %zu: %g, exact %g", what, form, r, c,
                g[c], e);
      }
    }
  }
  std::printf("  %-34s %3zu rows of %2zu sequences: right\n", what, rows.size(),
              lens.size());
  return true;
}

bool bench(OnecatSession sess, OnecatStream st) {
  const cudaStream_t stream = onecat::detail::unwrap_stream(st);
  for (int seqs : {32, 64}) {
    for (int pages : {750, 2800}) {
      const Keys k = make_keys(std::vector<int32_t>(seqs, pages * kGroups), pages,
                               false, 5);
      Dev<__half> keys(k.rows);
      Dev<int32_t> table(k.table), lens(k.lens);
      for (int each : {1, 4, 5, 8, 0}) {
        Rng rng{77};
        std::vector<int32_t> of;
        for (int s = 0; s < seqs; ++s)
          of.insert(of.end(), each ? each : 1 + rng.below(8), s);
        Dev<int32_t> d_of(of);
        std::vector<__half> q(of.size() * kHeads * kDim);
        for (__half& x : q) x = rng.half();
        Dev<__half> d_q(q);
        Dev<float> out(of.size() * pages * kGroups);
        REQUIRE(keys.p && table.p && lens.p && d_of.p && d_q.p && out.p, "alloc");
        OnecatQsaScorerDesc d{};
        d.q_idx = d_q.p;
        d.k_idx_cache = keys.p;
        d.block_table = table.p;
        d.token_to_seq = d_of.p;
        d.seq_lens = lens.p;
        d.out_scores = out.p;
        d.num_rows = static_cast<int32_t>(of.size());
        d.idx_heads = kHeads;
        d.idx_dim = kDim;
        d.page_size = kGroups;
        d.max_pages = pages;
        std::vector<float> ms;
        cudaEvent_t a, b;
        REQUIRE_CUDA(cudaEventCreate(&a));
        REQUIRE_CUDA(cudaEventCreate(&b));
        for (int i = 0; i < 30; ++i) {
          REQUIRE_CUDA(cudaEventRecord(a, stream));
          REQUIRE_OK(onecat_qsa_index_score_gated(sess, &d, 0, st));
          REQUIRE_CUDA(cudaEventRecord(b, stream));
          REQUIRE_CUDA(cudaEventSynchronize(b));
          float t = 0.0f;
          REQUIRE_CUDA(cudaEventElapsedTime(&t, a, b));
          if (i >= 5) ms.push_back(t);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        std::sort(ms.begin(), ms.end());
        std::printf("  %2d sequences of %5d tokens, %s rows each (%3zu): %7.1f us\n",
                    seqs, pages * 16, each ? std::to_string(each).c_str() : "1-8",
                    of.size(), ms[ms.size() / 2] * 1e3f);
      }
    }
  }
  return true;
}

bool run(OnecatSession sess, OnecatStream st) {
  bool ok = check(sess, st, "eight rows each", std::vector<int>(9, 8), 11) &&
            check(sess, st, "four rows each", std::vector<int>(17, 4), 12) &&
            check(sess, st, "five rows each", std::vector<int>(16, 5), 13) &&
            check(sess, st, "one row each", std::vector<int>(37, 1), 14) &&
            check(sess, st, "nine rows each", std::vector<int>(7, 9), 15) &&
            check(sess, st, "a long one between short ones",
                  {3, 8, 1, 61, 7, 2, 8, 8, 5}, 16) &&
            check(sess, st, "rows without a sequence", {5, 4, -3, 6, 8, -7}, 17) &&
            check(sess, st, "one sequence of 8 off the grid", {4, 8, 4}, 18) &&
            check(sess, st, "sequences of 16 off the grid", {7, 16, 16, 3}, 19);
  for (uint64_t seed = 100; ok && seed < 112; ++seed) {
    Rng rng{seed};
    std::vector<int> runs;
    for (int s = 0; s < 32; ++s) runs.push_back(1 + rng.below(8));
    ok = check(sess, st, "one to eight rows each", runs, seed);
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  int32_t gpus = 0;
  if (onecat_device_count(&gpus) != ONECAT_OK || gpus <= 0) {
    std::printf("[SKIP] no GPU\n");
    return 77;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] session: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  const bool ok = argc > 1 && std::strcmp(argv[1], "--bench") == 0
                      ? bench(sess, st)
                      : run(sess, st);
  onecat_stream_sync(st);
  onecat_session_destroy(sess);
  std::printf("%s\n", ok ? "[PASS] all scores are right"
                         : "[FAIL] test_qsa_scorer_rows");
  return ok ? 0 : 1;
}

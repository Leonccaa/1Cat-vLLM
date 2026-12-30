// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Causal MLA indexer top-k (FP32 and `_fp16`) against a host reference of its
// contract, byte for byte, and against `onecat_attn_mla_index_topk_local` on
// finite scores: both must pick the same rows in the same order.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

// The widest pool the library under test takes: csrc/sm75 keeps taking pools of
// four tokens, csrc/sm70 takes one or two.
#ifdef ONECAT_TEST_TOPK_CAUSAL_RATIO4
constexpr int kPooled = 4;
#else
constexpr int kPooled = 2;
#endif

int g_failures = 0;
int g_rows_checked = 0;
OnecatSession g_sess = nullptr;
OnecatStream g_stream = nullptr;

#define MUST(expr)                                                             \
  do {                                                                         \
    if ((expr) != ONECAT_OK) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s: %s\n", __FILE__, __LINE__, #expr, \
                   onecat_last_error());                                       \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

struct Dev {
  void* ptr = nullptr;
  size_t bytes;
  Dev(const void* host, size_t n) : bytes(n) {
    MUST(onecat_vram_alloc(g_sess, n, &ptr));
    MUST(onecat_memcpy_h2d_async(ptr, host, n, g_stream));
    MUST(onecat_stream_sync(g_stream));
  }
  template <typename T>
  explicit Dev(const std::vector<T>& v) : Dev(v.data(), v.size() * sizeof(T)) {}
  ~Dev() { onecat_vram_free(g_sess, ptr); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  template <typename T>
  std::vector<T> get() const {
    std::vector<T> out(bytes / sizeof(T));
    MUST(onecat_memcpy_d2h_async(out.data(), ptr, bytes, g_stream));
    MUST(onecat_stream_sync(g_stream));
    return out;
  }
};

enum class Fill { kRandom, kFewValues, kEqual, kAscending, kDescending, kSpecials };
constexpr const char* kFillNames[] = {"random",     "few values", "all equal",
                                      "ascending",  "descending", "specials"};

float draw(Fill fill, int col, int n, std::mt19937& rng) {
  std::normal_distribution<float> gauss(0.0f, 30.0f);
  switch (fill) {
    case Fill::kRandom:
      return gauss(rng);
    case Fill::kFewValues:
      return static_cast<float>(static_cast<int>(rng() % 5) - 2);
    case Fill::kEqual:
      return 3.5f;
    case Fill::kAscending:
      return static_cast<float>(col) * (60000.0f / static_cast<float>(n));
    case Fill::kDescending:
      return static_cast<float>(n - col) * (60000.0f / static_cast<float>(n));
    case Fill::kSpecials: {
      const float special[] = {std::numeric_limits<float>::quiet_NaN(),
                               -std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(),
                               0.0f, -0.0f, -1.0f, 1.0f};
      return (rng() % 3 == 0) ? gauss(rng) : special[rng() % 8];
    }
  }
  return 0.0f;
}

// Rank of a score under the contract: a larger pair is a better score.
using Rank = std::pair<double, int>;

Rank rank_of(float v, bool fp16) {
  const double lowest = -std::numeric_limits<double>::infinity();
  if (std::isnan(v)) return fp16 ? Rank{lowest, 0} : Rank{lowest, 1};
  const int zero_order = (fp16 && v == 0.0f && !std::signbit(v)) ? 2 : 1;
  return {static_cast<double>(v), zero_order};
}

std::vector<int32_t> expected_row(const std::vector<Rank>& ranks, int visible, int topk) {
  std::vector<int32_t> out;
  if (visible <= topk) {
    for (int c = 0; c < visible; ++c) out.push_back(c);
  } else {
    std::vector<Rank> sorted(ranks.begin(), ranks.begin() + visible);
    std::nth_element(sorted.begin(), sorted.begin() + (topk - 1), sorted.end(),
                     std::greater<Rank>());
    const Rank pivot = sorted[topk - 1];
    for (int c = 0; c < visible; ++c)
      if (ranks[c] > pivot) out.push_back(c);
    for (int c = 0; c < visible && static_cast<int>(out.size()) < topk; ++c)
      if (ranks[c] == pivot) out.push_back(c);
  }
  out.resize(topk, -1);
  return out;
}

struct Shape {
  int stride, topk, ratio, pages_cap, rows, shift;  // shift: elements before the first row
};

void run_case(const Shape& s, Fill fill, bool fp16, std::mt19937& rng) {
  const int cap = std::min(s.stride, s.pages_cap);
  // 255 to 257: around the row length up to which csrc/sm75 selects with one warp.
  const std::vector<int> wanted = {0,   1,   s.topk - 1, s.topk, s.topk + 1, cap, cap - 1,
                                   cap + 5, 255, 256,   257};
  std::vector<int32_t> pos(s.rows);
  for (int r = 0; r < s.rows; ++r) {
    const int vis = (r < static_cast<int>(wanted.size())) ? wanted[r]
                                                          : static_cast<int>(rng() % (cap + 1));
    // The last token of the pool that makes `vis` columns visible, -1 for none.
    pos[r] = vis <= 0 ? -1 : vis * s.ratio - 1 + static_cast<int>(rng() % s.ratio);
  }
  const size_t elems = static_cast<size_t>(s.rows) * s.stride + s.shift;
  std::vector<float> f32(elems);
  std::vector<__half> f16(elems);
  for (size_t i = 0; i < elems; ++i) {
    f32[i] = draw(fill, static_cast<int>((i - s.shift) % s.stride), s.stride, rng);
    f16[i] = __float2half_rn(f32[i]);
    if (std::isnan(f32[i])) f32[i] = std::numeric_limits<float>::quiet_NaN();
  }
  Dev scores = fp16 ? Dev(f16) : Dev(f32);
  Dev d_pos(pos);
  const size_t out_len = static_cast<size_t>(s.rows) * s.topk;
  Dev out(std::vector<int32_t>(out_len + 64, 0x77777777));
  OnecatMlaTopkCausalDesc d{};
  d.scores = static_cast<const char*>(scores.ptr) + static_cast<size_t>(s.shift) * (fp16 ? 2 : 4);
  d.positions = static_cast<const int32_t*>(d_pos.ptr);
  d.out_topk_i32 = static_cast<int32_t*>(out.ptr);
  d.num_rows = s.rows;
  d.ratio = s.ratio;
  d.max_comp_len = s.stride;
  d.max_pages_cap = s.pages_cap;
  d.topk = s.topk;
  MUST(fp16 ? onecat_attn_mla_index_topk_causal_fp16(&d, g_stream)
            : onecat_attn_mla_index_topk_causal(&d, g_stream));
  const auto got = out.get<int32_t>();
  int bad = 0, first_bad = -1;
  for (int r = 0; r < s.rows; ++r) {
    const int visible = pos[r] < 0 ? 0 : std::min((pos[r] + 1) / s.ratio, cap);
    std::vector<Rank> ranks(visible);
    for (int c = 0; c < visible; ++c) {
      const size_t i = s.shift + static_cast<size_t>(r) * s.stride + c;
      ranks[c] = rank_of(fp16 ? __half2float(f16[i]) : f32[i], fp16);
    }
    const auto want = expected_row(ranks, visible, s.topk);
    if (!std::equal(want.begin(), want.end(), got.begin() + static_cast<size_t>(r) * s.topk)) {
      ++bad;
      if (first_bad < 0) first_bad = r;
    }
    ++g_rows_checked;
  }
  for (size_t i = out_len; i < got.size(); ++i) bad += got[i] != 0x77777777;
  if (bad != 0) {
    std::fprintf(stderr, "[FAIL] %s %s stride %d topk %d ratio %d shift %d: %d rows (first %d)\n",
                 fp16 ? "fp16" : "fp32", kFillNames[static_cast<int>(fill)], s.stride, s.topk,
                 s.ratio, s.shift, bad, first_bad);
    ++g_failures;
  }
}

void expect_status(OnecatStatus want, OnecatStatus got, const char* what) {
  if (want != got) {
    std::fprintf(stderr, "[FAIL] %s: status %d, expected %d\n", what, static_cast<int>(got),
                 static_cast<int>(want));
    ++g_failures;
  }
}

// The error of a refused call names the entry point that was called.
void expect_entry_named(bool fp16, const char* what) {
  const char* entry = fp16 ? "onecat_attn_mla_index_topk_causal_fp16:"
                           : "onecat_attn_mla_index_topk_causal:";
  if (std::strstr(onecat_last_error(), entry) == nullptr) {
    std::fprintf(stderr, "[FAIL] %s: error \"%s\" does not name %s\n", what, onecat_last_error(),
                 entry);
    ++g_failures;
  }
}

// Argument checks: both entry points refuse what the kernel cannot run and take
// an empty call without reading the pointers.
void run_args() {
  const std::vector<int32_t> pos(4, 63);
  Dev scores(std::vector<float>(4 * 64, 1.0f)), d_pos(pos), out(std::vector<int32_t>(4 * 8, 0));
  OnecatMlaTopkCausalDesc good{};
  good.scores = scores.ptr;
  good.positions = static_cast<const int32_t*>(d_pos.ptr);
  good.out_topk_i32 = static_cast<int32_t*>(out.ptr);
  good.num_rows = 4;
  good.ratio = 1;
  good.max_comp_len = 64;
  good.max_pages_cap = 64;
  good.topk = 8;
  for (bool fp16 : {true, false}) {
    auto call = [&](const OnecatMlaTopkCausalDesc* d) {
      return fp16 ? onecat_attn_mla_index_topk_causal_fp16(d, g_stream)
                  : onecat_attn_mla_index_topk_causal(d, g_stream);
    };
    auto refused = [&](const char* what, auto change) {
      OnecatMlaTopkCausalDesc d = good;
      change(d);
      expect_status(ONECAT_ERR_INVALID_ARG, call(&d), what);
      expect_entry_named(fp16, what);
    };
    expect_status(ONECAT_ERR_INVALID_ARG, call(nullptr), "null desc");
    refused("null scores", [](auto& d) { d.scores = nullptr; });
    refused("null positions", [](auto& d) { d.positions = nullptr; });
    refused("null output", [](auto& d) { d.out_topk_i32 = nullptr; });
    refused("ratio 0", [](auto& d) { d.ratio = 0; });
    refused("ratio 3", [](auto& d) { d.ratio = 3; });
    refused("max_comp_len 0", [](auto& d) { d.max_comp_len = 0; });
    refused("max_pages_cap 0", [](auto& d) { d.max_pages_cap = 0; });
    OnecatMlaTopkCausalDesc empty{};
    expect_status(ONECAT_OK, call(&empty), "no rows");
    OnecatMlaTopkCausalDesc none = good;
    none.topk = 0;
    expect_status(ONECAT_OK, call(&none), "topk 0");
  }
}

// An indexer may rank small steps with the local top-k and larger ones with the causal one.
void run_against_local(int stride, int topk, int rows, Fill fill, std::mt19937& rng) {
  constexpr int kPage = 8, kRatio = kPooled;
  std::vector<__half> f16(static_cast<size_t>(rows) * stride);
  for (size_t i = 0; i < f16.size(); ++i)
    f16[i] = __float2half_rn(std::fabs(draw(fill, static_cast<int>(i % stride), stride, rng)));
  std::vector<int32_t> pos(rows), seq(rows, 0), lb(stride / kPage), cnt = {stride / kPage};
  for (int i = 0; i < stride / kPage; ++i) lb[i] = i;
  for (int r = 0; r < rows; ++r)
    pos[r] = (r == 0 ? stride : 1 + static_cast<int>(rng() % stride)) * kRatio - 1;
  Dev scores(f16), d_pos(pos), d_seq(seq), d_lb(lb), d_cnt(cnt);
  const std::vector<int32_t> blank(static_cast<size_t>(rows) * topk, 0);
  Dev causal(blank), local(blank);
  OnecatMlaTopkCausalDesc c{};
  c.scores = scores.ptr;
  c.positions = static_cast<const int32_t*>(d_pos.ptr);
  c.out_topk_i32 = static_cast<int32_t*>(causal.ptr);
  c.num_rows = rows;
  c.ratio = kRatio;
  c.max_comp_len = stride;
  c.max_pages_cap = stride;
  c.topk = topk;
  MUST(onecat_attn_mla_index_topk_causal_fp16(&c, g_stream));
  OnecatMlaTopkLocalDesc l{};
  l.scores_fp16 = scores.ptr;
  l.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  l.positions = c.positions;
  l.owned_lb = static_cast<const int32_t*>(d_lb.ptr);
  l.owned_counts = static_cast<const int32_t*>(d_cnt.ptr);
  l.out_topk_i32 = static_cast<int32_t*>(local.ptr);
  l.num_rows = rows;
  l.score_stride = stride;
  l.max_owned_blocks = stride / kPage;
  l.page_size_comp = kPage;
  l.ratio = kRatio;
  l.elem_group_size = 1;
  l.topk = topk;
  MUST(onecat_attn_mla_index_topk_local(&l, g_stream));
  if (causal.get<int32_t>() != local.get<int32_t>()) {
    std::fprintf(stderr, "[FAIL] causal and local top-k differ: %s stride %d topk %d rows %d\n",
                 kFillNames[static_cast<int>(fill)], stride, topk, rows);
    ++g_failures;
  }
  g_rows_checked += rows;
}

}  // namespace

int main() {
  MUST(onecat_session_create(0, &g_sess));
  g_stream = onecat_session_compute_stream(g_sess);
  std::mt19937 rng(7);
  const Shape shapes[] = {
      {8, 4, 1, 1 << 30, 16, 0},      {200, 64, 2, 1 << 30, 40, 0},
      {1001, 100, 1, 1 << 30, 40, 0}, {1001, 101, kPooled, 700, 24, 3},
      {4096, 512, kPooled, 1 << 30, 100, 0}, {33000, 512, kPooled, 1 << 30, 80, 0},
      {4099, 1, 1, 1 << 30, 24, 7},   {250008, 512, kPooled, 1 << 30, 12, 0},
      {250001, 2048, 1, 1 << 30, 10, 1},
      // Short rows and small topk, at both sides of those bounds.
      {257, 1, 1, 1 << 30, 40, 0},    {300, 8, kPooled, 1 << 30, 64, 3},
      {300, 9, 1, 1 << 30, 64, 5},    {600, 2, 1, 256, 40, 1},
      // Many rows, where csrc/sm75 runs narrower CTAs.
      {12, 4, 1, 1 << 30, 2500, 0},   {300, 8, 1, 1 << 30, 2500, 3},
      {2000, 16, kPooled, 1 << 30, 2500, 1},
      // Both sides of the row count (on a card of 72 SMs) and of the topk where it changes.
      {600, 512, 1, 1 << 30, 144, 0}, {600, 512, 1, 1 << 30, 145, 0},
      {600, 513, 1, 1 << 30, 145, 0},
      // Both sides of the bounds under which many rows run one warp each: row count,
      // row length (as the stride and as the pages cap) and topk.
      {256, 4, 1, 1 << 30, 144, 0},   {256, 4, 1, 1 << 30, 145, 0},
      {256, 8, kPooled, 1 << 30, 300, 3},
      {257, 8, 1, 1 << 30, 300, 3},   {600, 8, 1, 256, 300, 1},
      {600, 8, 1, 257, 300, 1},       {256, 9, 1, 1 << 30, 300, 0},
  };
  for (const Shape& s : shapes) {
    for (int fill = 0; fill <= static_cast<int>(Fill::kSpecials); ++fill) {
      for (bool fp16 : {true, false}) run_case(s, static_cast<Fill>(fill), fp16, rng);
    }
  }
  for (int stride : {512, 8192, 65536, 250000}) {
    for (int rows : {7, 65, 256}) {
      if (stride == 250000 && rows > 65) continue;
      for (Fill fill : {Fill::kRandom, Fill::kFewValues})
        run_against_local(stride, 512, rows, fill, rng);
    }
  }
  // Last: a kernel that does not check its arguments faults on the null pointers
  // here, after every selection has been reported.
  run_args();
  MUST(onecat_session_sync(g_sess));
  onecat_session_destroy(g_sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_mla_topk_causal: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_mla_topk_causal: PASS (%d rows)\n", g_rows_checked);
  return 0;
}

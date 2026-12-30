// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The QSA page lists and the attention behind them when the same call runs
// again. Lists of the plain, gated and merge kernels are checked against a
// selection on the host: the pages with the largest (score, lowest page first).
// A row with more pages than the list has entries lists them in descending order
// behind -1 in the entries left over, a shorter row lists all its pages in
// ascending order with -1 behind.
// A request moved to another row of another batch keeps its list. Then every
// sparse attention path that sums in list order gets its lists from the top-k
// kernel before each run and must return the same bytes.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

#define OK(x)                                                 \
  do {                                                        \
    if (cudaError_t e = (x); e != cudaSuccess) {              \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(e));                    \
      std::exit(2);                                           \
    }                                                         \
  } while (0)
#define ST(x)                                                 \
  do {                                                        \
    if ((x) != ONECAT_OK) {                                   \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   onecat_last_error());                      \
      std::exit(2);                                           \
    }                                                         \
  } while (0)

constexpr int kRuns = 8;
// Longest rows the plain, gated and merge kernels take.
constexpr int kLongest = 8684 * 32;
constexpr int32_t kUntouched = 0x7777;

struct Device {
  void* ptr = nullptr;
  size_t bytes = 0;
  explicit Device(size_t n) : bytes(n) { OK(cudaMalloc(&ptr, n)); }
  template <typename T>
  explicit Device(const std::vector<T>& host) : Device(host.size() * sizeof(T)) {
    OK(cudaMemcpy(ptr, host.data(), bytes, cudaMemcpyHostToDevice));
    // The copy may still be under way, and kernels run on another stream.
    OK(cudaDeviceSynchronize());
  }
  Device(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

template <typename T>
std::vector<T> download(const Device& d) {
  std::vector<T> host(d.bytes / sizeof(T));
  OK(cudaMemcpy(host.data(), d.ptr, d.bytes, cudaMemcpyDeviceToHost));
  return host;
}

struct Context {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  cudaStream_t cu() const { return onecat::detail::unwrap_stream(stream); }
};

enum class Scores { kDistinct, kLevels, kEqual, kZero, kReluLike, kTies, kNonFinite };

// kTies: kAbove pages above the threshold, the tail page among them, then `ties`
// pages in one coarse bin, all others far below.
constexpr int kAbove = 40;

const char* name_of(Scores s) {
  switch (s) {
    case Scores::kDistinct: return "distinct";
    case Scores::kLevels: return "8 levels";
    case Scores::kEqual: return "all equal";
    case Scores::kZero: return "all zero";
    case Scores::kReluLike: return "mostly zero";
    case Scores::kTies: return "crafted ties";
    case Scores::kNonFinite: return "NaN and inf";
  }
  return "";
}

// One row of four blocks per page whose last page is the tail page.
std::vector<float> tie_scores(int pages, int ties, bool equal, std::mt19937& rng) {
  std::vector<int> order(pages);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  std::iter_swap(order.begin(), std::find(order.begin(), order.end(), pages - 1));
  std::vector<float> s(static_cast<size_t>(pages) * 4);
  for (int i = 0; i < pages; ++i) {
    const float tied = equal ? 50.0f : 48.0f + 0.001f * static_cast<float>(i * 7 % 40);
    const float v = i < kAbove ? 90.0f + 0.01f * i : i < kAbove + ties ? tied : 1.0f;
    std::fill_n(s.begin() + static_cast<size_t>(order[i]) * 4, 4, v);
  }
  return s;
}

std::vector<float> make_scores(Scores kind, size_t n, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  std::vector<float> s(n);
  for (auto& x : s) {
    const float r = u(rng);
    switch (kind) {
      case Scores::kDistinct: x = 64.0f * r - 8.0f; break;
      case Scores::kLevels: x = std::floor(8.0f * r); break;
      case Scores::kEqual: x = 1.5f; break;
      case Scores::kZero: x = 0.0f; break;
      case Scores::kReluLike: x = r < 0.97f ? 0.0f : 100.0f * r; break;
      case Scores::kTies: break;  // tie_scores
      // Mostly blocks that rank last (NaN counts as -inf), a few +inf that tie
      // with the tail page, the rest finite.
      case Scores::kNonFinite:
        x = r < 0.6f   ? std::numeric_limits<float>::quiet_NaN()
            : r < 0.9f ? -std::numeric_limits<float>::infinity()
            : r < 0.95f ? std::numeric_limits<float>::infinity()
                        : 1000.0f * (r - 0.95f);
        break;
    }
  }
  return s;
}

// ---------------------------------------------------------------------------
// Lists
// ---------------------------------------------------------------------------

struct ListCase {
  int rows;
  int seqs;
  int max_pages;  // pages of the longest sequence
  int topk;
  int per_page;  // compressed blocks per page
  bool gated;
  Scores scores;
  int runs = kRuns;
  int ties = 0;  // kTies only
  bool equal_ties = false;
};

struct Rows {
  std::vector<int32_t> t2s, pos, len;
};

// Sequence 0 fills the block table, the others end somewhere before; every
// sequence has one token that is not its last.
Rows make_rows(int rows, int seqs, int max_pages, int block_size) {
  Rows r;
  r.len.resize(seqs);
  for (int s = 0; s < seqs; ++s) {
    r.len[s] = std::max(block_size + 3, max_pages * block_size - s * max_pages * block_size / (seqs + 1) - 5 * s);
  }
  r.t2s.resize(rows);
  r.pos.resize(rows);
  for (int i = 0; i < rows; ++i) {
    r.t2s[i] = i % seqs;
    r.pos[i] = r.len[r.t2s[i]] - 1 - (i / seqs) % 7;
  }
  return r;
}

// Page lists as the host selects them; rows the gate leaves alone keep the
// sentinel.
std::vector<int32_t> expected_lists(const ListCase& c, const Rows& r, const std::vector<float>& scores,
                                    int block_size, int gate) {
  std::vector<int32_t> out(static_cast<size_t>(c.rows) * c.topk, kUntouched);
  for (int row = 0; row < c.rows; ++row) {
    const int len = r.len[r.t2s[row]];
    if (gate > 0 && len <= gate) continue;
    const int eff = std::min(r.pos[row] + 1, len);
    const int pages = std::min((eff + block_size - 1) / block_size, c.max_pages);
    const int tail = r.pos[row] / block_size;
    int32_t* list = out.data() + static_cast<size_t>(row) * c.topk;
    std::fill(list, list + c.topk, -1);
    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(pages);
    const float* srow = scores.data() + static_cast<size_t>(row) * c.max_pages * c.per_page;
    for (int p = 0; p < pages; ++p) {
      float best = -std::numeric_limits<float>::infinity();
      for (int j = 0; j < c.per_page; ++j) {
        if (p * c.per_page + j < (eff >> 2)) best = std::max(best, srow[p * c.per_page + j]);
      }
      if (p == tail) best = std::numeric_limits<float>::infinity();
      ranked.emplace_back(-best, p);
    }
    const int keep = std::min(c.topk, pages);
    std::partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end());
    for (int i = 0; i < keep; ++i) list[i] = ranked[i].second;
    std::sort(list, list + keep);
    if (pages > c.topk) std::reverse(list, list + c.topk);
  }
  return out;
}

struct Verdict {
  int wrong_set = 0;    // rows with other pages than the host's selection
  int wrong_order = 0;  // rows with the right pages in another order
  int changed = 0;      // runs whose bytes differ from the first run
  bool pass() const { return wrong_set == 0 && wrong_order == 0 && changed == 0; }
};

void compare_rows(const std::vector<int32_t>& got, const std::vector<int32_t>& want, int topk, Verdict& v) {
  for (size_t at = 0; at < want.size(); at += topk) {
    if (std::equal(want.begin() + at, want.begin() + at + topk, got.begin() + at)) continue;
    std::vector<int32_t> a(got.begin() + at, got.begin() + at + topk), b(want.begin() + at, want.begin() + at + topk);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    ++(a == b ? v.wrong_order : v.wrong_set);
  }
}

int report(const std::string& name, const Verdict& v) {
  std::printf("%s %-70s wrong pages %d rows, wrong order %d rows, changed %d runs\n", v.pass() ? "ok  " : "FAIL",
              name.c_str(), v.wrong_set, v.wrong_order, v.changed);
  return v.pass() ? 0 : 1;
}

int list_case(const Context& ctx, const ListCase& c) {
  std::mt19937 rng(11);
  const int block_size = c.per_page * 4;
  const Rows r = make_rows(c.rows, c.seqs, c.max_pages, block_size);
  const std::vector<float> scores =
      c.scores == Scores::kTies
          ? tie_scores(c.max_pages, c.ties, c.equal_ties, rng)
          : make_scores(c.scores, static_cast<size_t>(c.rows) * c.max_pages * c.per_page, rng);
  // Leave the shortest sequence below the gate when there is more than one.
  const int gate = !c.gated ? 0 : (c.seqs > 1 ? r.len[c.seqs - 1] : block_size);
  Device d_scores(scores), d_t2s(r.t2s), d_pos(r.pos), d_len(r.len);
  const std::vector<int32_t> untouched(static_cast<size_t>(c.rows) * c.topk, kUntouched);
  Device d_out(untouched);
  OnecatQsaTopkPagesDesc d{};
  d.scores = d_scores.as<float>();
  d.token_to_seq = d_t2s.as<int32_t>();
  d.query_positions = d_pos.as<int32_t>();
  d.seq_lens = d_len.as<int32_t>();
  d.out_topk_pages = d_out.as<int32_t>();
  d.num_seqs = c.seqs;
  d.num_tokens = c.rows;
  d.max_pages = c.max_pages;
  d.page_size_idx = c.per_page;
  d.block_size = block_size;
  d.topk_num_pages = c.topk;
  d.min_sparse_kv_len = gate;
  const std::vector<int32_t> want = expected_lists(c, r, scores, block_size, gate);
  Verdict v;
  std::vector<int32_t> first;
  for (int run = 0; run < c.runs; ++run) {
    OK(cudaMemcpyAsync(d_out.ptr, untouched.data(), d_out.bytes, cudaMemcpyHostToDevice, ctx.cu()));
    ST(c.gated ? onecat_qsa_scores_to_topk_pages_gated(&d, ctx.stream)
               : onecat_attn_qsa_scores_to_topk_pages(&d, ctx.stream));
    OK(cudaStreamSynchronize(ctx.cu()));
    const std::vector<int32_t> got = download<int32_t>(d_out);
    if (run == 0) {
      first = got;
      compare_rows(got, want, c.topk, v);
    } else if (got != first) {
      ++v.changed;
    }
  }
  return report(std::string(c.gated ? "gated " : "plain ") + std::to_string(c.rows) + " rows, " +
                    std::to_string(c.seqs) + " seqs, " + std::to_string(c.max_pages) + " pages x " +
                    std::to_string(c.per_page) + ", topk " + std::to_string(c.topk) + ", " + name_of(c.scores) +
                    (c.scores == Scores::kTies
                         ? " " + std::to_string(c.ties) + (c.equal_ties ? " equal" : "")
                         : ""),
                v);
}

enum class Kernel { kPlain, kGated, kMerge };

// The longest rows each kernel takes are listed by the cases above; one page
// more is refused.
int refused_case(const Context& ctx, int max_pages, Kernel kernel) {
  Device d_dummy(sizeof(float) * 4);
  OnecatQsaTopkPagesDesc d{};
  d.scores = d_dummy.as<float>();
  d.token_to_seq = d_dummy.as<int32_t>();
  d.query_positions = d_dummy.as<int32_t>();
  d.seq_lens = d_dummy.as<int32_t>();
  d.out_topk_pages = d_dummy.as<int32_t>();
  d.num_seqs = 1;
  d.num_tokens = 1;
  d.max_pages = max_pages;
  d.page_size_idx = 4;
  d.block_size = 16;
  d.topk_num_pages = 129;
  d.min_sparse_kv_len = kernel == Kernel::kGated ? 16 : 0;
  const OnecatStatus st =
      kernel == Kernel::kMerge   ? onecat_qsa_topk_pages_merge_sharded(&d, d_dummy.ptr, 4, ctx.stream)
      : kernel == Kernel::kGated ? onecat_qsa_scores_to_topk_pages_gated(&d, ctx.stream)
                                 : onecat_attn_qsa_scores_to_topk_pages(&d, ctx.stream);
  const bool pass = st == ONECAT_ERR_INVALID_ARG &&
                    std::strstr(onecat_last_error(), "invalid args") != nullptr;
  OK(cudaStreamSynchronize(ctx.cu()));
  const char* name = kernel == Kernel::kMerge ? "merge" : kernel == Kernel::kGated ? "gated" : "plain";
  std::printf("%s %s %d pages refused\n", pass ? "ok  " : "FAIL", name, max_pages);
  return pass ? 0 : 1;
}

// A batch of `c`, then the same requests in reverse order behind three others:
// every request keeps its list, wherever it sits.
int moved_case(const Context& ctx, const ListCase& c) {
  std::mt19937 rng(17);
  constexpr int kOthers = 3;
  const int block_size = c.per_page * 4;
  const Rows r = make_rows(c.rows, c.seqs, c.max_pages, block_size);
  const size_t stride = static_cast<size_t>(c.max_pages) * c.per_page;
  const std::vector<float> scores = make_scores(c.scores, c.rows * stride, rng);
  const std::vector<float> other = make_scores(c.scores, kOthers * stride, rng);
  auto run = [&](const Rows& rows, const std::vector<float>& batch_scores) {
    const int n = static_cast<int>(rows.t2s.size());
    Device d_scores(batch_scores), d_t2s(rows.t2s), d_pos(rows.pos), d_len(rows.len);
    Device d_out(std::vector<int32_t>(static_cast<size_t>(n) * c.topk, kUntouched));
    OnecatQsaTopkPagesDesc d{};
    d.scores = d_scores.as<float>();
    d.token_to_seq = d_t2s.as<int32_t>();
    d.query_positions = d_pos.as<int32_t>();
    d.seq_lens = d_len.as<int32_t>();
    d.out_topk_pages = d_out.as<int32_t>();
    d.num_seqs = c.seqs;
    d.num_tokens = n;
    d.max_pages = c.max_pages;
    d.page_size_idx = c.per_page;
    d.block_size = block_size;
    d.topk_num_pages = c.topk;
    d.min_sparse_kv_len = c.gated ? block_size : 0;
    ST(c.gated ? onecat_qsa_scores_to_topk_pages_gated(&d, ctx.stream)
               : onecat_attn_qsa_scores_to_topk_pages(&d, ctx.stream));
    OK(cudaStreamSynchronize(ctx.cu()));
    return download<int32_t>(d_out);
  };
  Rows moved;
  moved.len = r.len;
  std::vector<float> moved_scores(other);
  moved.t2s.assign(kOthers, 0);
  moved.pos.assign(kOthers, r.len[0] / 2);
  for (int row = c.rows - 1; row >= 0; --row) {
    moved.t2s.push_back(r.t2s[row]);
    moved.pos.push_back(r.pos[row]);
    moved_scores.insert(moved_scores.end(), scores.begin() + row * stride, scores.begin() + (row + 1) * stride);
  }
  const std::vector<int32_t> here = run(r, scores), there = run(moved, moved_scores);
  Verdict v;
  for (int row = 0; row < c.rows; ++row) {
    const int at = kOthers + c.rows - 1 - row;
    const std::vector<int32_t> want(here.begin() + static_cast<size_t>(row) * c.topk,
                                    here.begin() + static_cast<size_t>(row + 1) * c.topk);
    const std::vector<int32_t> got(there.begin() + static_cast<size_t>(at) * c.topk,
                                   there.begin() + static_cast<size_t>(at + 1) * c.topk);
    compare_rows(got, want, c.topk, v);
  }
  return report(std::string(c.gated ? "gated " : "plain ") + std::to_string(c.rows) + " rows moved, " +
                    std::to_string(c.max_pages) + " pages x " + std::to_string(c.per_page) + ", topk " +
                    std::to_string(c.topk) + ", " + name_of(c.scores),
                v);
}

// Candidate lists of `shards` ranks, each holding every shards-th page.
// `per_shard` candidates from every shard; fewer than topk altogether leave -1
// in front of the list.
int merge_case(const Context& ctx, int rows, int shards, int pages, int topk, Scores kind, int per_shard) {
  std::mt19937 rng(13);
  constexpr int kBlockSize = 16;
  const ListCase c{rows, 2, pages, topk, 1, false, kind};
  const Rows r = make_rows(rows, c.seqs, pages, kBlockSize);
  const std::vector<float> scores = make_scores(kind, static_cast<size_t>(rows) * pages, rng);
  std::vector<uint64_t> gathered(static_cast<size_t>(shards) * rows * topk, 0ULL);
  std::vector<int32_t> want(static_cast<size_t>(rows) * topk, -1);
  for (int row = 0; row < rows; ++row) {
    const int len = r.len[r.t2s[row]];
    const int eff = std::min(r.pos[row] + 1, len);
    const int nvp = std::min((eff + kBlockSize - 1) / kBlockSize, pages);
    const int tail = r.pos[row] / kBlockSize;
    auto score = [&](int p) {
      return p == tail ? std::numeric_limits<float>::infinity() : scores[static_cast<size_t>(row) * pages + p];
    };
    auto better = [&](int a, int b) { return score(a) != score(b) ? score(a) > score(b) : a < b; };
    std::vector<int> chosen;
    for (int s = 0; s < shards; ++s) {
      std::vector<int> mine;
      for (int p = s; p < nvp; p += shards) mine.push_back(p);
      std::sort(mine.begin(), mine.end(), better);
      mine.resize(std::min<size_t>(mine.size(), per_shard));
      for (size_t k = 0; k < mine.size(); ++k) {
        const float sc = score(mine[k]);
        uint32_t bits;
        std::memcpy(&bits, &sc, sizeof(bits));
        const uint32_t key = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        gathered[(static_cast<size_t>(s) * rows + row) * topk + k] =
            (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(mine[k]));
      }
      chosen.insert(chosen.end(), mine.begin(), mine.end());
    }
    int32_t* list = want.data() + static_cast<size_t>(row) * topk;
    const int keep = std::min<int>(topk, static_cast<int>(chosen.size()));
    std::sort(chosen.begin(), chosen.end(), better);
    std::copy(chosen.begin(), chosen.begin() + keep, list);
    std::sort(list, list + keep);
    if (nvp > topk) std::reverse(list, list + topk);
  }
  Device d_pairs(gathered), d_t2s(r.t2s), d_pos(r.pos), d_len(r.len);
  Device d_out(static_cast<size_t>(rows) * topk * sizeof(int32_t));
  OnecatQsaTopkPagesDesc d{};
  d.token_to_seq = d_t2s.as<int32_t>();
  d.query_positions = d_pos.as<int32_t>();
  d.seq_lens = d_len.as<int32_t>();
  d.out_topk_pages = d_out.as<int32_t>();
  d.num_seqs = c.seqs;
  d.num_tokens = rows;
  d.max_pages = pages;
  d.block_size = kBlockSize;
  d.topk_num_pages = topk;
  Verdict v;
  std::vector<int32_t> first;
  for (int run = 0; run < kRuns; ++run) {
    ST(onecat_qsa_topk_pages_merge_sharded(&d, d_pairs.ptr, shards, ctx.stream));
    OK(cudaStreamSynchronize(ctx.cu()));
    const std::vector<int32_t> got = download<int32_t>(d_out);
    if (run == 0) {
      first = got;
      compare_rows(got, want, topk, v);
    } else if (got != first) {
      ++v.changed;
    }
  }
  return report("merge " + std::to_string(rows) + " rows, " + std::to_string(shards) + " shards, " +
                    std::to_string(pages) + " pages, topk " + std::to_string(topk) + ", " +
                    std::to_string(per_shard) + " per shard, " + name_of(kind),
                v);
}

// ---------------------------------------------------------------------------
// Top-k and attention
// ---------------------------------------------------------------------------

enum class Attn { kSparse, kDecodeGated };

struct AttnCase {
  const char* name;
  Attn path;
  OnecatKvCodec codec;
  int seqs;
  int tokens_per_seq;
  size_t workspace_bytes;  // 0: none
};

int attention_case(const Context& ctx, const AttnCase& c) {
  constexpr int kPages = 1024, kBlockSize = 16, kTopk = 129, kQ = 8, kKv = 2, kDim = 256, kPerPage = 4;
  constexpr int kBlocks = 1024;
  std::mt19937 rng(17);
  const int rows = c.seqs * c.tokens_per_seq;
  const int context = kPages * kBlockSize;
  std::vector<int32_t> t2s(rows), pos(rows), len(c.seqs, context), bt(static_cast<size_t>(c.seqs) * kPages);
  for (int i = 0; i < rows; ++i) {
    t2s[i] = i / c.tokens_per_seq;
    pos[i] = context - c.tokens_per_seq + i % c.tokens_per_seq;
  }
  for (size_t i = 0; i < bt.size(); ++i) bt[i] = static_cast<int32_t>(i % kBlocks);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<__half> q(static_cast<size_t>(rows) * kQ * kDim);
  for (auto& x : q) x = __float2half(u(rng));
  const size_t elems = static_cast<size_t>(kBlocks) * kBlockSize * kKv * kDim;
  std::vector<__half> kv16;
  std::vector<uint8_t> kv8;
  std::vector<float> scales;
  if (c.codec == ONECAT_KV_FP16) {
    kv16.resize(elems);
    for (auto& x : kv16) x = __float2half(u(rng));
  } else {
    // E4M3 codes below the NaN, either sign.
    kv8.resize(elems);
    for (auto& x : kv8) x = static_cast<uint8_t>((rng() % 0x70u) | ((rng() & 1u) << 7));
    scales.resize(elems / kDim);
    for (auto& x : scales) x = 0.01f * (1.0f + std::fabs(u(rng)));
  }
  const std::vector<float> scores = make_scores(Scores::kDistinct, static_cast<size_t>(rows) * kPages * kPerPage, rng);
  Device d_q(q), d_bt(bt), d_t2s(t2s), d_len(len), d_pos(pos), d_scores(scores);
  Device d_kv = c.codec == ONECAT_KV_FP16 ? Device(kv16) : Device(kv8);
  Device d_scales = c.codec == ONECAT_KV_FP16 ? Device(sizeof(float)) : Device(scales);
  Device d_topk(static_cast<size_t>(rows) * kTopk * sizeof(int32_t));
  Device d_out(static_cast<size_t>(rows) * kQ * kDim * sizeof(__half));
  Device d_ws(std::max<size_t>(c.workspace_bytes, 16));

  OnecatQsaTopkPagesDesc t{};
  t.scores = d_scores.as<float>();
  t.token_to_seq = d_t2s.as<int32_t>();
  t.query_positions = d_pos.as<int32_t>();
  t.seq_lens = d_len.as<int32_t>();
  t.out_topk_pages = d_topk.as<int32_t>();
  t.num_seqs = c.seqs;
  t.num_tokens = rows;
  t.max_pages = kPages;
  t.page_size_idx = kPerPage;
  t.block_size = kBlockSize;
  t.topk_num_pages = kTopk;
  t.min_sparse_kv_len = kBlockSize;

  OnecatQsaSparseAttnDesc a{};
  a.q = d_q.ptr;
  a.k_cache = d_kv.ptr;
  a.v_cache = d_kv.ptr;
  if (c.codec != ONECAT_KV_FP16) {
    a.k_scales = d_scales.as<float>();
    a.v_scales = d_scales.as<float>();
  }
  a.block_table = d_bt.as<int32_t>();
  a.topk_pages = d_topk.as<int32_t>();
  a.token_to_seq = d_t2s.as<int32_t>();
  a.seq_lens = d_len.as<int32_t>();
  a.query_positions = d_pos.as<int32_t>();
  a.output = d_out.ptr;
  a.workspace = c.workspace_bytes != 0 ? d_ws.ptr : nullptr;
  a.workspace_bytes = c.workspace_bytes;
  a.num_seqs = c.seqs;
  a.num_tokens = rows;
  a.topk_num_pages = kTopk;
  a.max_blocks_per_seq = kPages;
  a.num_q_heads = kQ;
  a.num_kv_heads = kKv;
  a.head_dim = kDim;
  a.block_size = kBlockSize;
  a.softmax_scale = 0.0625f;
  a.kv_codec = c.codec;

  std::vector<uint8_t> first;
  int changed = 0;
  int64_t changed_bytes = 0;
  for (int run = 0; run < kRuns; ++run) {
    ST(onecat_qsa_scores_to_topk_pages_gated(&t, ctx.stream));
    OK(cudaMemsetAsync(d_out.ptr, 0xA5, d_out.bytes, ctx.cu()));
    ST(c.path == Attn::kSparse ? onecat_qsa_sparse_attention(ctx.sess, &a, ctx.stream)
                               : onecat_qsa_sparse_decode_gated(ctx.sess, &a, d_q.ptr, 0, ctx.stream));
    OK(cudaStreamSynchronize(ctx.cu()));
    const std::vector<uint8_t> got = download<uint8_t>(d_out);
    if (run == 0) {
      first = got;
    } else if (got != first) {
      ++changed;
      for (size_t i = 0; i < got.size(); ++i) changed_bytes += got[i] != first[i];
    }
  }
  std::printf("%s attention %-52s changed %d of %d runs, %lld bytes\n", changed == 0 ? "ok  " : "FAIL", c.name, changed,
              kRuns - 1, static_cast<long long>(changed_bytes));
  return changed == 0 ? 0 : 1;
}

}  // namespace

int main() {
  Context ctx;
  ST(onecat_session_create(0, &ctx.sess));
  ctx.stream = onecat_session_compute_stream(ctx.sess);
  cudaDeviceProp prop;
  OK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device %s sm%d%d\n", prop.name, prop.major, prop.minor);
  int failed = 0;
  int cases = 0;
  auto count = [&](int f) {
    failed += f;
    ++cases;
  };
  // Every way the plain and gated kernels choose: fewer pages than topk, ties in
  // the coarse bin, the zero bin, more ties than the tie list holds, and more
  // pages than the key caches hold.
  for (const Scores s : {Scores::kDistinct, Scores::kLevels, Scores::kEqual, Scores::kZero, Scores::kReluLike}) {
    for (const bool gated : {false, true}) {
      count(list_case(ctx, {1, 1, 100, 129, 4, gated, s}));
      count(list_case(ctx, {4, 2, 300, 129, 4, gated, s}));
      count(list_case(ctx, {8, 3, 1000, 129, 4, gated, s}));
      count(list_case(ctx, {8, 3, 4096, 129, 4, gated, s}));
      count(list_case(ctx, {1, 1, 20000, 129, 4, gated, s}));
      count(list_case(ctx, {4, 2, 2048, 129, 4, gated, s}));
    }
  }
  for (const bool gated : {false, true}) {
    count(list_case(ctx, {200, 5, 1500, 129, 4, gated, Scores::kDistinct}));
    count(list_case(ctx, {64, 64, 700, 4, 4, gated, Scores::kLevels}));
    count(list_case(ctx, {8, 3, 3000, 512, 4, gated, Scores::kDistinct}));
    count(list_case(ctx, {8, 3, 3000, 192, 1, gated, Scores::kLevels}));
    count(list_case(ctx, {2, 2, 2000, 1024, 4, gated, Scores::kDistinct}));
    // Above 65536 pages the multi-CTA kernel takes its bitmap from dynamic memory.
    count(list_case(ctx, {2, 2, 70000, 129, 4, gated, Scores::kDistinct}));
  }
  for (const bool gated : {false, true}) {
    count(moved_case(ctx, {8, 3, 1000, 129, 4, gated, Scores::kDistinct}));
    count(moved_case(ctx, {64, 8, 4096, 129, 4, gated, Scores::kLevels}));
    count(moved_case(ctx, {4, 2, 20000, 129, 4, gated, Scores::kDistinct}));
  }
  // Ties counted or ranked by radix select: both sides of the limit (48), and some
  // more, with one page, some pages and all but one of the ties taken.
  for (const bool gated : {false, true}) {
    for (const int ties : {47, 48, 49, 63, 64, 65}) {
      for (const int rem : {1, 30, ties - 1}) {
        for (const bool equal : {false, true}) {
          count(list_case(ctx, {1, 1, 1500, kAbove + rem, 4, gated, Scores::kTies, 2, ties, equal}));
        }
      }
    }
  }
  // Both sides of every bitmap length at which the list is read off differently.
  for (const bool gated : {false, true}) {
    for (const int pages : {1024, 1025, 2048, 2049, 4096, 4097}) {
      for (const Scores s : {Scores::kDistinct, Scores::kReluLike}) {
        count(list_case(ctx, {2, 2, pages, 129, 4, gated, s, 2}));
      }
    }
    // Up to 65536 pages the multi-CTA kernel keeps its bitmap in the memory of
    // its histograms.
    for (const int pages : {65536, 65537}) {
      count(list_case(ctx, {2, 2, pages, 129, 4, gated, Scores::kDistinct, 2}));
    }
    // The longest rows whose bitmap fits the shared memory, and one page more.
    count(list_case(ctx, {1, 1, kLongest, 129, 4, gated, Scores::kDistinct, 2}));
    count(refused_case(ctx, kLongest + 1, gated ? Kernel::kGated : Kernel::kPlain));
  }
  // NaN and infinite block scores.
  for (const bool gated : {false, true}) {
    count(list_case(ctx, {2, 2, 150, 129, 4, gated, Scores::kNonFinite}));
    count(list_case(ctx, {8, 3, 1000, 512, 4, gated, Scores::kNonFinite}));
    count(list_case(ctx, {4, 2, 4096, 129, 4, gated, Scores::kNonFinite}));
  }
  // Equal scores with more ties than are counted, topk around 8 and around 256.
  for (const bool gated : {false, true}) {
    for (const int topk : {7, 8, 9, 255, 256, 257, 260}) {
      count(list_case(ctx, {4, 2, 512, topk, 4, gated, Scores::kEqual}));
      count(list_case(ctx, {4, 2, 256, topk, 4, gated, Scores::kEqual}));
    }
  }
  // Merges that rank by radix select: more than 544 candidates or 4 shards.
  for (const Scores s : {Scores::kDistinct, Scores::kLevels, Scores::kEqual, Scores::kZero}) {
    count(merge_case(ctx, 8, 4, 4096, 200, s, 200));
    count(merge_case(ctx, 4, 6, 4096, 129, s, 129));
    count(merge_case(ctx, 2, 2, 300, 400, s, 400));
  }
  // All-zero scores at both sides of the page count at which the merge widens its
  // ranking by page, then its longest rows and one page more.
  for (const int pages : {65536, 65537}) {
    count(merge_case(ctx, 2, 6, pages, 129, Scores::kZero, 129));
  }
  count(merge_case(ctx, 1, 6, kLongest, 129, Scores::kDistinct, 129));
  count(refused_case(ctx, kLongest + 1, Kernel::kMerge));
  // Fewer candidates than topk, over bitmaps of every length that is read off
  // in its own way.
  for (const int pages : {500, 1500, 3000, 4096, 5000}) {
    count(merge_case(ctx, 4, 4, pages, 200, Scores::kDistinct, 35));
  }
  constexpr size_t kWs = size_t(64) << 20;
  for (const AttnCase& c : {
           AttnCase{"FP8 KV, 40 tokens", Attn::kSparse, ONECAT_KV_FP8_E4M3, 1, 40, kWs},
           AttnCase{"FP8 KV, 4 sequences of 1 token", Attn::kSparse, ONECAT_KV_FP8_E4M3, 4, 1, kWs},
           AttnCase{"FP16, 9 tokens", Attn::kSparse, ONECAT_KV_FP16, 1, 9, kWs},
           AttnCase{"FP16, 20 tokens", Attn::kSparse, ONECAT_KV_FP16, 1, 20, kWs},
           AttnCase{"FP16, 31 tokens", Attn::kSparse, ONECAT_KV_FP16, 1, 31, kWs},
           AttnCase{"gated decode, 65 sequences of 1 token", Attn::kDecodeGated, ONECAT_KV_FP16, 65, 1, kWs},
           AttnCase{"gated decode, 4 tokens, no workspace", Attn::kDecodeGated, ONECAT_KV_FP16, 1, 4, 0},
           AttnCase{"gated decode, 1 token", Attn::kDecodeGated, ONECAT_KV_FP16, 1, 1, kWs},
           AttnCase{"gated decode, 4 sequences of 8 tokens", Attn::kDecodeGated, ONECAT_KV_FP16, 4, 8, kWs},
       }) {
    count(attention_case(ctx, c));
  }
  std::printf("%d of %d cases passed\n", cases - failed, cases);
  return failed == 0 ? 0 : 1;
}

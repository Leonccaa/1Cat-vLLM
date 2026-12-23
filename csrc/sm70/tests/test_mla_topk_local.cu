// SPDX-License-Identifier: Apache-2.0
// onecat_attn_mla_index_topk_local in Mode A against an exact CPU reference, slot by slot: the ids
// above the pivot in ascending column order, then the first ids equal to it in ascending column
// order, -1 behind them, and the packed (key, id) pairs repeating the ids. Every case runs in four
// layouts of the same rows, so the three kernels behind the entry answer the same question:
//   wide           row stride S, a multiple of 8: the multi-CTA kernels for S > 4096 and up to 64
//                  rows, the single-CTA kernel below
//   shifted        row stride S + 4: always one CTA per row; rows alternate between vector loads
//                  (16-byte aligned) and scalar loads
//   many           the rows repeated to more than 80: the streaming kernel of prefill batches
//   many shifted   both: the streaming kernel on rows that alternate between the two loads
// Covered: pools of 1, 2 and 4 tokens (ratio), 4, 8 and 16 pools per block, positions inside a
// pool, top-k of 1, 100, 512 and 2048, fewer candidates than the top-k asks for, exactly as many
// and one more, rows without a sequence, row lengths that are no multiple of 8 or of the 20
// slices of the multi-CTA grid, strides from 8 to 1 048 576 scores, owned-block lists with gaps,
// several sequences in one call, ties across slice boundaries, -inf / NaN holes, +inf and +-0.
// Scores a row must not see hold the largest finite value, so a kernel that reads past the visible
// pools selects them; the words behind the last output row must stay untouched. The last case
// checks which ratios the entry takes.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checked_rows = 0;

#define MUST_OK(expr)                                                  \
  do {                                                                 \
    const OnecatStatus st_ = (expr);                                   \
    if (st_ != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(st_),   \
                   onecat_last_error());                               \
      std::exit(2);                                                    \
    }                                                                  \
  } while (0)

constexpr uint16_t kNegInf = 0xFC00u;
constexpr uint16_t kPosInf = 0x7C00u;
constexpr uint16_t kMaxFinite = 0x7BFFu;
constexpr uint32_t kGuardWord = 0x5A5A5A5Au;
constexpr int kGuardWords = 64;

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

class DevBuf {
 public:
  DevBuf(const Ctx& c, size_t bytes) : c_(c), bytes_(bytes) {
    MUST_OK(onecat_vram_alloc(c.sess, bytes, &ptr_));
  }
  ~DevBuf() { onecat_vram_free(c_.sess, ptr_); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void* get() const { return ptr_; }
  template <typename T>
  void upload(const std::vector<T>& v) const {
    MUST_OK(onecat_memcpy_h2d_async(ptr_, v.data(), v.size() * sizeof(T), c_.stream));
    MUST_OK(onecat_stream_sync(c_.stream));
  }
  template <typename T>
  std::vector<T> download() const {
    std::vector<T> v(bytes_ / sizeof(T));
    MUST_OK(onecat_memcpy_d2h_async(v.data(), ptr_, bytes_, c_.stream));
    MUST_OK(onecat_stream_sync(c_.stream));
    return v;
  }
  void fill_guard() const {
    MUST_OK(onecat_memset_async(ptr_, static_cast<int32_t>(kGuardWord & 0xFFu), bytes_, c_.stream));
  }

 private:
  Ctx c_;
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

// Order of the FP16 scores as an unsigned key; 0 marks a hole (-inf or NaN), which no row selects.
uint32_t order_key(uint16_t raw) {
  const bool nan = (raw & 0x7FFFu) > 0x7C00u;
  if (nan || raw == kNegInf) return 0u;
  return (raw & 0x8000u) ? (0xFFFFu - raw) : (raw + 0x8000u);
}

struct Seq {
  int count;  // owned logical blocks
  int step;   // block ids first, first + step, ...
  int first;
};

struct Row {
  int seq;  // index into the sequences, -1 for a row without one
  int vis;  // pools the row may see
};

enum class Fill { kRandom, kCoarse, kEqual, kHoles, kSparse };
enum class Layout { kWide, kShifted, kMany, kManyShifted };

bool repeats_rows(Layout l) { return l == Layout::kMany || l == Layout::kManyShifted; }
bool shifts_rows(Layout l) { return l == Layout::kShifted || l == Layout::kManyShifted; }

struct Case {
  std::string name;
  int ratio;
  int per_blk;
  int topk;
  int stride;  // scores per row in the wide layout, a multiple of 8
  std::vector<Seq> seqs;
  std::vector<Row> rows;
  Fill fill;
  int finite = 0;  // kSparse: scores of a row that are not -inf
};

uint16_t half_bits(float v) {
  const __half h = __float2half_rn(v);
  uint16_t raw = 0;
  std::memcpy(&raw, &h, sizeof raw);
  return raw;
}

// The scores of one row over its `cols` columns, `visible` of them in sight.
void fill_row(const Case& c, std::mt19937_64& rng, uint16_t* row, int cols, int visible) {
  std::normal_distribution<float> gauss(0.0f, 4.0f);
  std::uniform_int_distribution<int> coarse(-4, 4);
  std::uniform_int_distribution<int> pick(0, 99);
  for (int col = 0; col < cols; ++col) {
    switch (c.fill) {
      case Fill::kRandom:
        row[col] = half_bits(gauss(rng));
        break;
      case Fill::kCoarse:
        row[col] = half_bits(0.5f * static_cast<float>(coarse(rng)));
        break;
      case Fill::kEqual:
        row[col] = half_bits(1.25f);
        break;
      case Fill::kHoles: {
        const int p = pick(rng);
        if (p < 20) row[col] = kNegInf;
        else if (p < 30) row[col] = (p & 1) ? 0x7E00u : 0xFE01u;  // NaN of either sign
        else if (p < 32) row[col] = kPosInf;
        else if (p < 36) row[col] = (p & 1) ? 0x0000u : 0x8000u;  // +0, -0
        else if (p < 38) row[col] = (p & 1) ? 0x0001u : 0x8001u;  // smallest subnormals
        else row[col] = half_bits(0.25f * static_cast<float>(coarse(rng)));
        break;
      }
      case Fill::kSparse:
        row[col] = kNegInf;
        break;
    }
  }
  if (c.fill == Fill::kSparse && visible > 0) {
    std::vector<int> order(visible);
    for (int i = 0; i < visible; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    for (int i = 0; i < std::min(c.finite, visible); ++i)
      row[order[i]] = half_bits(0.5f * static_cast<float>(coarse(rng)));
  }
}

struct Problem {
  int rows = 0;
  int stride = 0;
  int max_owned = 0;
  std::vector<uint16_t> scores;
  std::vector<int32_t> seq, pos, owned_lb, owned_counts;
};

// Global pool id of column `col` of a sequence, -1 behind its owned blocks.
int32_t column_gid(const Case& c, const Problem& p, int seq, int col) {
  if (col >= std::min(p.owned_counts[seq] * c.per_blk, p.stride)) return -1;
  const int32_t lb = p.owned_lb[static_cast<size_t>(seq) * p.max_owned + col / c.per_blk];
  return lb * c.per_blk + col % c.per_blk;
}

Problem make_problem(const Case& c, Layout layout, uint64_t seed) {
  std::mt19937_64 rng(seed);
  Problem p;
  const int base_rows = static_cast<int>(c.rows.size());
  p.rows = repeats_rows(layout) ? base_rows * ((80 + base_rows) / base_rows) : base_rows;
  p.stride = shifts_rows(layout) ? c.stride + 4 : c.stride;
  for (const Seq& s : c.seqs) p.max_owned = std::max(p.max_owned, s.count);
  p.owned_lb.assign(c.seqs.size() * static_cast<size_t>(p.max_owned), -1);
  for (size_t s = 0; s < c.seqs.size(); ++s) {
    p.owned_counts.push_back(c.seqs[s].count);
    for (int b = 0; b < c.seqs[s].count; ++b)
      p.owned_lb[s * p.max_owned + b] = c.seqs[s].first + b * c.seqs[s].step;
  }
  p.scores.assign(static_cast<size_t>(p.rows) * p.stride, kMaxFinite);
  for (int r = 0; r < p.rows; ++r) {
    const Row& row = c.rows[r % base_rows];
    p.seq.push_back(row.seq);
    // Positions walk through the pool: (pos + 1) / ratio stays `vis` for every offset.
    const int inside = (r * 3 + 1) % c.ratio;
    p.pos.push_back(row.seq < 0 ? 5 : row.vis * c.ratio - 1 + inside);
    if (row.seq < 0) continue;
    uint16_t* dst = p.scores.data() + static_cast<size_t>(r) * p.stride;
    int visible = 0;
    while (visible < p.stride) {
      const int32_t gid = column_gid(c, p, row.seq, visible);
      if (gid < 0 || gid >= row.vis) break;
      ++visible;
    }
    fill_row(c, rng, dst, visible, visible);
  }
  return p;
}

struct Expected {
  std::vector<int32_t> ids;
  std::vector<uint64_t> pairs;
};

Expected reference_row(const Case& c, const Problem& p, int r) {
  Expected e;
  e.ids.assign(c.topk, -1);
  e.pairs.assign(c.topk, 0ull);
  const int seq = p.seq[r];
  const int32_t vis = (seq >= 0 && p.pos[r] >= 0) ? (p.pos[r] + 1) / c.ratio : 0;
  std::vector<uint32_t> keys;
  std::vector<int32_t> gids;
  if (seq >= 0) {
    const uint16_t* row = p.scores.data() + static_cast<size_t>(r) * p.stride;
    for (int col = 0; col < p.stride; ++col) {
      const int32_t gid = column_gid(c, p, seq, col);
      if (gid < 0 || gid >= vis) continue;
      const uint32_t key = order_key(row[col]);
      if (key == 0u) continue;
      keys.push_back(key);
      gids.push_back(gid);
    }
  }
  uint32_t pivot = 0u;
  if (keys.size() > static_cast<size_t>(c.topk)) {
    std::vector<uint32_t> sorted = keys;
    std::nth_element(sorted.begin(), sorted.begin() + (c.topk - 1), sorted.end(),
                     std::greater<uint32_t>());
    pivot = sorted[c.topk - 1];
  }
  int slot = 0;
  auto take = [&](size_t i) {
    e.ids[slot] = gids[i];
    e.pairs[slot] = (static_cast<uint64_t>(keys[i]) << 32) | static_cast<uint32_t>(gids[i]);
    ++slot;
  };
  for (size_t i = 0; i < keys.size(); ++i)
    if (keys[i] > pivot) take(i);
  for (size_t i = 0; i < keys.size() && slot < c.topk; ++i)
    if (keys[i] == pivot && pivot != 0u) take(i);
  return e;
}

enum class Outputs { kBoth, kIdsOnly, kPairsOnly };

OnecatMlaTopkLocalDesc local_desc(const Case& c, const Problem& p, const DevBuf& scores,
                                  const DevBuf& seq, const DevBuf& pos, const DevBuf& olb,
                                  const DevBuf& ocnt) {
  OnecatMlaTopkLocalDesc d{};
  d.scores_fp16 = scores.get();
  d.token_to_seq = static_cast<const int32_t*>(seq.get());
  d.positions = static_cast<const int32_t*>(pos.get());
  d.owned_lb = static_cast<const int32_t*>(olb.get());
  d.owned_counts = static_cast<const int32_t*>(ocnt.get());
  d.num_rows = p.rows;
  d.score_stride = p.stride;
  d.max_owned_blocks = p.max_owned;
  d.page_size_comp = c.per_blk;
  d.ratio = c.ratio;
  d.elem_group_size = 1;
  d.topk = c.topk;
  return d;
}

const char* layout_name(Layout l) {
  switch (l) {
    case Layout::kWide: return "wide";
    case Layout::kShifted: return "shifted";
    case Layout::kMany: return "many";
    case Layout::kManyShifted: return "many shifted";
  }
  return "";
}

void run_layout(const Ctx& ctx, const Case& c, Layout layout, Outputs outputs, uint64_t seed) {
  const Problem p = make_problem(c, layout, seed);
  DevBuf scores(ctx, p.scores.size() * 2), seq(ctx, p.seq.size() * 4), pos(ctx, p.pos.size() * 4);
  DevBuf olb(ctx, p.owned_lb.size() * 4), ocnt(ctx, p.owned_counts.size() * 4);
  const size_t slots = static_cast<size_t>(p.rows) * c.topk;
  DevBuf ids(ctx, (slots + kGuardWords) * 4), pairs(ctx, (slots + kGuardWords) * 8);
  scores.upload(p.scores);
  seq.upload(p.seq);
  pos.upload(p.pos);
  olb.upload(p.owned_lb);
  ocnt.upload(p.owned_counts);
  ids.fill_guard();
  pairs.fill_guard();

  OnecatMlaTopkLocalDesc d = local_desc(c, p, scores, seq, pos, olb, ocnt);
  if (outputs != Outputs::kPairsOnly) d.out_topk_i32 = static_cast<int32_t*>(ids.get());
  if (outputs != Outputs::kIdsOnly) d.out_pairs_u64 = static_cast<uint64_t*>(pairs.get());
  MUST_OK(onecat_attn_mla_index_topk_local(&d, ctx.stream));
  MUST_OK(onecat_stream_sync(ctx.stream));
  const std::vector<int32_t> got_ids = ids.download<int32_t>();
  const std::vector<uint64_t> got_pairs = pairs.download<uint64_t>();

  const uint64_t guard64 = (static_cast<uint64_t>(kGuardWord) << 32) | kGuardWord;
  int bad = 0;
  auto fail = [&](int r, int slot, const char* what, long long want, long long got) {
    if (bad++ == 0)
      std::fprintf(stderr, "[FAIL] %s / %s: row %d slot %d %s: want %lld, got %lld\n",
                   c.name.c_str(), layout_name(layout), r, slot, what, want, got);
  };
  for (int r = 0; r < p.rows; ++r) {
    const Expected e = reference_row(c, p, r);
    const size_t off = static_cast<size_t>(r) * c.topk;
    for (int i = 0; i < c.topk; ++i) {
      if (outputs == Outputs::kPairsOnly) {
        if (got_ids[off + i] != static_cast<int32_t>(kGuardWord))
          fail(r, i, "id written without an id buffer", kGuardWord, got_ids[off + i]);
      } else if (got_ids[off + i] != e.ids[i]) {
        fail(r, i, "id", e.ids[i], got_ids[off + i]);
      }
      if (outputs == Outputs::kIdsOnly) {
        if (got_pairs[off + i] != guard64)
          fail(r, i, "pair written without a pair buffer", 0, 0);
      } else if (got_pairs[off + i] != e.pairs[i]) {
        fail(r, i, "pair", static_cast<long long>(e.pairs[i]),
             static_cast<long long>(got_pairs[off + i]));
      }
    }
    ++g_checked_rows;
  }
  for (int g = 0; g < kGuardWords; ++g) {
    if (got_ids[slots + g] != static_cast<int32_t>(kGuardWord))
      fail(p.rows, g, "id written behind the last row", kGuardWord, got_ids[slots + g]);
    if (got_pairs[slots + g] != guard64) fail(p.rows, g, "pair written behind the last row", 0, 0);
  }
  if (bad != 0) {
    std::fprintf(stderr, "[FAIL] %s / %s: %d wrong slots\n", c.name.c_str(), layout_name(layout),
                 bad);
    ++g_failures;
  }
}

void run_case(const Ctx& ctx, const Case& c, uint64_t seed) {
  const int before = g_failures;
  run_layout(ctx, c, Layout::kWide, Outputs::kBoth, seed);
  run_layout(ctx, c, Layout::kShifted, Outputs::kBoth, seed + 1);
  // The streaming kernel walks every row in full; the largest stride stays out of its batch.
  if (c.stride <= 262144) {
    run_layout(ctx, c, Layout::kMany, Outputs::kBoth, seed + 2);
    run_layout(ctx, c, Layout::kManyShifted, Outputs::kBoth, seed + 3);
  }
  std::printf("[%s] %s\n", g_failures == before ? " OK " : "FAIL", c.name.c_str());
}

// Rows of sequence 0 that see `visible` pools each.
std::vector<Row> rows_at(std::initializer_list<int> visible) {
  std::vector<Row> rows;
  for (int v : visible) rows.push_back(Row{0, v});
  return rows;
}

Seq identity(int stride, int per_blk) { return Seq{(stride + per_blk - 1) / per_blk, 1, 0}; }

void run_contract(const Ctx& ctx) {
  uint64_t seed = 20261222;
  struct Geometry {
    int ratio, per_blk;
  };
  // Pools of 1, 2 and 4 tokens; 4 pools per block take the unaligned id path of the kernels.
  for (const Geometry g : {Geometry{1, 16}, Geometry{2, 8}, Geometry{4, 4}, Geometry{4, 16}}) {
    for (Fill fill : {Fill::kRandom, Fill::kCoarse, Fill::kHoles}) {
      Case c{"ratio " + std::to_string(g.ratio) + ", " + std::to_string(g.per_blk) +
                 " pools per block, fill " + std::to_string(static_cast<int>(fill)),
             g.ratio, g.per_blk, 512, 65536, {identity(65536, g.per_blk)},
             rows_at({0, 1, 7, 511, 512, 513, 4097, 20001, 65535, 65536}), fill};
      c.rows.push_back(Row{-1, 0});
      run_case(ctx, c, seed += 10);
    }
  }
  // Strides around the limits of the kernels: 4096 (multi-CTA above it), 5120 vectors of the
  // register cache (40 960 scores), one slice of 256 vectors per CTA (40 960 scores again), the
  // padded row of a 959 504-token context in pools of four, and a million scores.
  for (int stride : {8, 4096, 4104, 40960, 40968, 239880, 1048576}) {
    for (Fill fill : {Fill::kRandom, Fill::kEqual}) {
      Case c{"stride " + std::to_string(stride) + ", fill " +
                 std::to_string(static_cast<int>(fill)),
             4, 4, 512, stride, {identity(stride, 4)},
             rows_at({stride, stride - 1, stride - 7, stride / 2 + 3, stride - 4}), fill};
      run_case(ctx, c, seed += 10);
    }
  }
  // Top-2048 as the token-level indexers use it, and a top-k that is no power of two.
  for (int topk : {2048, 100, 1}) {
    for (int ratio : {1, 4}) {
      Case c{"top-" + std::to_string(topk) + ", ratio " + std::to_string(ratio), ratio, 16 / ratio,
             topk, 65536, {identity(65536, 16 / ratio)},
             rows_at({topk - 1, topk, topk + 1, 30011, 65536}), Fill::kCoarse};
      run_case(ctx, c, seed += 10);
    }
  }
  // Fewer finite scores than the top-k asks for, exactly as many, one more.
  for (int finite : {0, 1, 511, 512, 513}) {
    Case c{"sparse row with " + std::to_string(finite) + " finite scores", 4, 4, 512, 65536,
           {identity(65536, 4)}, rows_at({600, 30011, 65536}), Fill::kSparse, finite};
    run_case(ctx, c, seed += 10);
  }
  // Three sequences in one call: all blocks owned, every other block owned (the block ids of a
  // rank that shares the context), and a short one. One row each (decode) and five each (verify).
  for (int per_seq : {1, 5}) {
    Case c{"three sequences, " + std::to_string(per_seq) + " rows each", 4, 4, 512, 32768,
           {Seq{8192, 1, 0}, Seq{4096, 2, 1}, Seq{300, 1, 0}}, {}, Fill::kCoarse};
    for (int i = 0; i < per_seq; ++i) {
      c.rows.push_back(Row{0, 32768 - i});
      c.rows.push_back(Row{1, 32768 - 3 * i});
      c.rows.push_back(Row{2, 1200 - i});
    }
    run_case(ctx, c, seed += 10);
  }
  // Row counts around the 64 rows of the multi-CTA grid and the 80 of the single-CTA kernel.
  for (int rows : {64, 65, 80, 81}) {
    Case c{std::to_string(rows) + " rows", 4, 4, 512, 8192, {identity(8192, 4)}, {}, Fill::kCoarse};
    for (int r = 0; r < rows; ++r) c.rows.push_back(Row{0, 8192 - 61 * r});
    run_case(ctx, c, seed += 10);
  }
  // Only one of the two outputs.
  const Case one{"one output buffer", 4, 4, 512, 16384, {identity(16384, 4)},
                 rows_at({16384, 513, 100}), Fill::kCoarse};
  const int before = g_failures;
  for (Layout layout :
       {Layout::kWide, Layout::kShifted, Layout::kMany, Layout::kManyShifted}) {
    run_layout(ctx, one, layout, Outputs::kIdsOnly, seed += 10);
    run_layout(ctx, one, layout, Outputs::kPairsOnly, seed += 10);
  }
  std::printf("[%s] one output buffer\n", g_failures == before ? " OK " : "FAIL");
}

// The ratios the entry takes: 1 and 2 in both modes, 4 for token scores in Mode A.
void run_ratio_gate(const Ctx& ctx) {
  const int before = g_failures;
  const Case c{"gate", 4, 4, 512, 8192, {identity(8192, 4)}, rows_at({8192}), Fill::kRandom};
  const Problem p = make_problem(c, Layout::kWide, 7);
  DevBuf scores(ctx, p.scores.size() * 2), seq(ctx, 4), pos(ctx, 4);
  DevBuf olb(ctx, p.owned_lb.size() * 4), ocnt(ctx, 4), ids(ctx, 512 * 4);
  DevBuf cand(ctx, 1024 * 4);
  scores.upload(p.scores);
  seq.upload(p.seq);
  pos.upload(p.pos);
  olb.upload(p.owned_lb);
  ocnt.upload(p.owned_counts);
  cand.upload(std::vector<int32_t>(1024, 0));
  enum class Scores { kTokens, kCandidateBlocks, kBlockMaxima };
  auto status = [&](int ratio, Scores what) {
    OnecatMlaTopkLocalDesc d = local_desc(c, p, scores, seq, pos, olb, ocnt);
    d.out_topk_i32 = static_cast<int32_t*>(ids.get());
    d.ratio = ratio;
    if (what == Scores::kCandidateBlocks) {
      d.cand_blocks = static_cast<const int32_t*>(cand.get());
      d.num_cand_blocks = 1024;
    }
    if (what == Scores::kBlockMaxima) d.elem_group_size = 8;
    const OnecatStatus st = onecat_attn_mla_index_topk_local(&d, ctx.stream);
    MUST_OK(onecat_stream_sync(ctx.stream));
    return st;
  };
  auto expect = [&](int ratio, Scores what, OnecatStatus want) {
    const OnecatStatus got = status(ratio, what);
    if (got != want) {
      std::fprintf(stderr, "[FAIL] ratio %d%s: status %d, want %d\n", ratio,
                   what == Scores::kCandidateBlocks
                       ? " with candidate blocks"
                       : (what == Scores::kBlockMaxima ? " with block maxima" : ""),
                   static_cast<int>(got), static_cast<int>(want));
      ++g_failures;
    }
  };
  for (int ratio : {1, 2, 4}) expect(ratio, Scores::kTokens, ONECAT_OK);
  for (int ratio : {1, 2}) expect(ratio, Scores::kCandidateBlocks, ONECAT_OK);
  expect(4, Scores::kCandidateBlocks, ONECAT_ERR_INVALID_ARG);
  expect(4, Scores::kBlockMaxima, ONECAT_ERR_INVALID_ARG);
  for (int ratio : {-4, 0, 3, 8}) expect(ratio, Scores::kTokens, ONECAT_ERR_INVALID_ARG);
  std::printf("[%s] ratio gate\n", g_failures == before ? " OK " : "FAIL");
}

}  // namespace

int main() {
  Ctx ctx;
  if (onecat_session_create(0, &ctx.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatDeviceInfo info{};
  MUST_OK(onecat_device_query(onecat_session_device_id(ctx.sess), &info));
  std::printf("Device %d: %s (SM%d%d)\n", onecat_session_device_id(ctx.sess), info.name,
              info.sm_major, info.sm_minor);
  ctx.stream = onecat_session_compute_stream(ctx.sess);
  run_contract(ctx);
  run_ratio_gate(ctx);
  MUST_OK(onecat_session_sync(ctx.sess));
  onecat_session_destroy(ctx.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_mla_topk_local: %d failing case layouts, %d rows checked\n",
                 g_failures, g_checked_rows);
    return 1;
  }
  std::printf("test_mla_topk_local: PASS (%d rows checked)\n", g_checked_rows);
  return 0;
}

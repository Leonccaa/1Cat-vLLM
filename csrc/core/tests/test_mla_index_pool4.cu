// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Pooled keys of four tokens (ratio 4) in the INT8 indexer path, against a host
// reference: the paged writer, the Mode A scorer (page 4 and page 16, 32 and 8
// heads, DCP 1 and 2) and the local top-k over its scores.
//
// Every number is chosen so that FP16 operands and FP32 sums are exact: keys are
// INT8 codes times 2^-6, queries are multiples of 1/8 up to 1/2, head weights
// multiples of 1/64 up to 1/8. The reference is summed in FP64 and the scores must
// equal it, rounded once to FP16, bit for bit.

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
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr int kD = 128;
constexpr int kRatio = 4;
constexpr float kKeyScale = 1.0f / 64.0f;
constexpr int kTopk = 64;

int g_failures = 0;

#define MUST(expr)                                                                    \
  do {                                                                                \
    if ((expr) != ONECAT_OK) {                                                        \
      std::fprintf(stderr, "[FAIL] %s:%d: %s: %s\n", __FILE__, __LINE__, #expr,        \
                   onecat_last_error());                                              \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)

void expect(bool cond, const char* what, const char* tag, size_t bad) {
  if (cond) return;
  std::fprintf(stderr, "[FAIL] %s: %s (%zu)\n", tag, what, bad);
  ++g_failures;
}

OnecatSession g_sess = nullptr;
OnecatStream g_stream = nullptr;

struct Dev {
  void* ptr = nullptr;
  size_t bytes = 0;
  explicit Dev(size_t n) : bytes(n) {
    MUST(onecat_vram_alloc(g_sess, n, &ptr));
    MUST(onecat_memset_async(ptr, 0, n, g_stream));
  }
  template <typename T>
  explicit Dev(const std::vector<T>& v) : Dev(v.size() * sizeof(T)) {
    MUST(onecat_memcpy_h2d_async(ptr, v.data(), bytes, g_stream));
    MUST(onecat_stream_sync(g_stream));
  }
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
  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

// Three sequences; sequence s owns blocks[s] logical blocks of `page` pools.
struct Cache {
  int page, block_size, max_blocks, phys_blocks, stride;
  std::vector<int> blocks;
  std::vector<int32_t> block_table;       // [seqs, max_blocks], virtual block ids
  std::vector<std::vector<int8_t>> keys;  // per sequence [pools, kD]

  Cache(int page_size, std::vector<int> seq_blocks, std::mt19937& rng)
      : page(page_size), block_size(page_size * kRatio), blocks(std::move(seq_blocks)) {
    max_blocks = *std::max_element(blocks.begin(), blocks.end());
    phys_blocks = std::accumulate(blocks.begin(), blocks.end(), 0) + 6;
    stride = (max_blocks * page + 7) / 8 * 8;
    std::vector<int32_t> ids(phys_blocks);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    block_table.assign(blocks.size() * max_blocks, -1);
    size_t next = 0;
    for (size_t s = 0; s < blocks.size(); ++s) {
      for (int lb = 0; lb < blocks[s]; ++lb) block_table[s * max_blocks + lb] = ids[next++];
      keys.emplace_back(static_cast<size_t>(blocks[s]) * page * kD);
      for (size_t i = 0; i < keys.back().size(); ++i) {
        // Each 64-group holds one code of magnitude 127, so its scale is 2^-6.
        keys.back()[i] = static_cast<int8_t>(
            (i % 64 == 5) ? 127 : static_cast<int>(rng() % 255) - 127);
      }
    }
  }
};

// Writes the pools through the writer under test and checks every byte of the rank.
void write_rank(const Cache& c, int dcp, int rank, const Dev& cache, const Dev& scales) {
  std::vector<__half> src;
  std::vector<int32_t> seq, pos;
  std::vector<int8_t> want(cache.bytes, 0);
  std::vector<float> want_scales(scales.bytes / 4, 0.0f);
  for (size_t s = 0; s < c.blocks.size(); ++s) {
    for (int p = 0; p < c.blocks[s] * c.block_size; ++p) {
      const bool closes = (p % kRatio) == kRatio - 1;
      const int pool = p / kRatio;
      seq.push_back(static_cast<int32_t>(s));
      pos.push_back(p);
      for (int d = 0; d < kD; ++d) {
        // Tokens that close no pool carry values that must never reach the cache.
        src.push_back(__float2half_rn(
            closes ? c.keys[s][static_cast<size_t>(pool) * kD + d] * kKeyScale : 100.0f));
      }
      if (!closes) continue;
      const int vb = c.block_table[s * c.max_blocks + pool / c.page];
      if (vb % dcp != rank) continue;
      const size_t row = static_cast<size_t>(vb / dcp) * c.page + pool % c.page;
      std::memcpy(&want[row * kD], &c.keys[s][static_cast<size_t>(pool) * kD], kD);
      want_scales[row * 2] = want_scales[row * 2 + 1] = kKeyScale;
    }
  }
  Dev d_src(src), d_seq(seq), d_pos(pos), bt(c.block_table);
  OnecatPagedLatentInt8WriteDesc w{};
  w.src_fp16 = d_src.ptr;
  w.kv_cache_i8 = cache.ptr;
  w.kv_scales_fp32 = scales.as<float>();
  w.block_table = bt.as<const int32_t>();
  w.token_to_seq = d_seq.as<const int32_t>();
  w.positions = d_pos.as<const int32_t>();
  w.num_tokens = static_cast<int32_t>(pos.size());
  w.max_blocks_per_seq = c.max_blocks;
  w.block_size = c.block_size;
  w.ratio = kRatio;
  w.dim = kD;
  w.dcp_size = dcp;
  w.dcp_rank = rank;
  w.virtual_dummy_block = -1;
  w.phys_dummy_block = -1;
  MUST(onecat_attn_paged_latent_write_int8(&w, g_stream));
  const auto got = cache.get<int8_t>();
  const auto got_scales = scales.get<float>();
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
  for (size_t i = 0; i < got_scales.size(); ++i) bad += got_scales[i] != want_scales[i];
  expect(bad == 0, "writer: cache or scales differ", "pool4 writer", bad);
}

struct Step {
  const char* name;
  std::vector<int32_t> seq, pos;
};

// The pools the local top-k must pick from a row of `vis` scores: all of them, or
// those above the k-th largest in ascending order, then its ties in ascending order.
std::vector<int32_t> pick(const std::vector<uint16_t>& row, int vis) {
  std::vector<int32_t> out;
  if (vis <= kTopk) {
    for (int c = 0; c < vis; ++c) out.push_back(c);
  } else {
    std::vector<float> v(vis);
    for (int c = 0; c < vis; ++c) {
      __half h;
      std::memcpy(&h, &row[c], 2);
      v[c] = __half2float(h);
    }
    std::vector<float> sorted = v;
    std::nth_element(sorted.begin(), sorted.begin() + (kTopk - 1), sorted.end(),
                     std::greater<float>());
    const float pivot = sorted[kTopk - 1];
    for (int c = 0; c < vis; ++c)
      if (v[c] > pivot) out.push_back(c);
    for (int c = 0; c < vis && static_cast<int>(out.size()) < kTopk; ++c)
      if (v[c] == pivot) out.push_back(c);
  }
  out.resize(kTopk, -1);
  return out;
}

void run_step(const Cache& c, int heads, int dcp, int rank, const Dev& cache, const Dev& scales,
              const Step& step, std::mt19937& rng) {
  char tag[128];
  std::snprintf(tag, sizeof(tag), "page %d heads %d dcp %d/%d %s", c.page, heads, rank, dcp,
                step.name);
  const int rows = static_cast<int>(step.pos.size());
  // Queries in eighths: the reference dot product is an integer sum.
  std::vector<int32_t> q8(static_cast<size_t>(rows) * heads * kD);
  std::vector<__half> q(q8.size());
  for (size_t i = 0; i < q8.size(); ++i) {
    q8[i] = static_cast<int32_t>(rng() % 9) - 4;
    q[i] = __float2half_rn(static_cast<float>(q8[i]) / 8.0f);
  }
  std::vector<float> w(static_cast<size_t>(rows) * heads);
  for (auto& v : w) v = static_cast<float>(1 + rng() % 8) / 64.0f;

  const size_t seqs = c.blocks.size();
  Dev d_q(q), d_w(w), d_seq(step.seq), d_pos(step.pos), bt(c.block_table);
  Dev out(static_cast<size_t>(rows) * c.stride * 2);
  Dev owned_lb(seqs * c.max_blocks * 4), owned_cnt(seqs * 4);
  Dev topk(static_cast<size_t>(rows) * kTopk * 4);
  OnecatMlaIndexInt8Desc d{};
  d.q_idx_fp16 = d_q.ptr;
  d.k_idx_cache_i8 = cache.ptr;
  d.k_idx_scales_fp32 = scales.as<const float>();
  d.q_weights_fp32 = d_w.as<const float>();
  d.block_table = bt.as<const int32_t>();
  d.token_to_seq = d_seq.as<const int32_t>();
  d.positions = d_pos.as<const int32_t>();
  d.out_scores_fp16 = out.ptr;
  d.out_owned_lb = owned_lb.as<int32_t>();
  d.out_owned_counts = owned_cnt.as<int32_t>();
  d.num_seqs = static_cast<int32_t>(seqs);
  d.num_rows = rows;
  d.idx_heads = heads;
  d.page_size_comp = c.page;
  d.max_blocks_per_seq = c.max_blocks;
  d.max_owned_blocks = c.max_blocks;
  d.ratio = kRatio;
  d.max_comp_len = c.stride;
  d.score_stride = c.stride;
  d.dcp_size = dcp;
  d.dcp_rank = rank;
  d.virtual_dummy_block = -1;
  d.phys_dummy_block = -1;
  MUST(onecat_attn_mla_index_score_int8_dcp(g_sess, &d, g_stream));

  const auto got = out.get<uint16_t>();
  const auto lbs = owned_lb.get<int32_t>();
  const auto cnts = owned_cnt.get<int32_t>();
  size_t bad_lists = 0;
  for (size_t s = 0; s < seqs; ++s) {
    std::vector<int32_t> want;
    for (int lb = 0; lb < c.blocks[s]; ++lb)
      if (c.block_table[s * c.max_blocks + lb] % dcp == rank) want.push_back(lb);
    // Only the sequences of the step are read; the list covers all of them.
    bad_lists += cnts[s] != static_cast<int32_t>(want.size()) ||
                 !std::equal(want.begin(), want.end(), lbs.begin() + s * c.max_blocks);
  }
  expect(bad_lists == 0, "owned-block lists differ", tag, bad_lists);

  size_t bad = 0, bad_inf = 0;
  std::vector<std::vector<uint16_t>> ref_rows(rows);
  for (int r = 0; r < rows; ++r) {
    const int s = step.seq[r];
    const int owned = cnts[s];
    const int vis = (step.pos[r] + 1) / kRatio;
    for (int col = 0; col < std::min(owned * c.page, c.stride); ++col) {
      const int lb = lbs[s * c.max_blocks + col / c.page];
      const int pool = lb * c.page + col % c.page;
      const uint16_t have = got[static_cast<size_t>(r) * c.stride + col];
      if (pool >= vis) {
        bad_inf += have != 0xFC00u;
        continue;
      }
      double total = 0.0;
      for (int h = 0; h < heads; ++h) {
        const int32_t* qh = &q8[(static_cast<size_t>(r) * heads + h) * kD];
        const int8_t* key = &c.keys[s][static_cast<size_t>(pool) * kD];
        int32_t dot = 0;
        for (int i = 0; i < kD; ++i) dot += qh[i] * key[i];
        total += std::max(dot, 0) * (kKeyScale / 8.0) * w[static_cast<size_t>(r) * heads + h];
      }
      const __half ref = __float2half_rn(static_cast<float>(total));
      uint16_t bits;
      std::memcpy(&bits, &ref, 2);
      bad += have != bits;
      ref_rows[r].push_back(bits);
    }
  }
  expect(bad == 0, "scores differ from the FP64 reference", tag, bad);
  expect(bad_inf == 0, "columns behind the position are not -inf", tag, bad_inf);
  if (dcp != 1) return;

  OnecatMlaTopkLocalDesc t{};
  t.scores_fp16 = out.ptr;
  t.token_to_seq = d.token_to_seq;
  t.positions = d.positions;
  t.owned_lb = owned_lb.as<const int32_t>();
  t.owned_counts = owned_cnt.as<const int32_t>();
  t.out_topk_i32 = topk.as<int32_t>();
  t.num_rows = rows;
  t.score_stride = c.stride;
  t.max_owned_blocks = c.max_blocks;
  t.page_size_comp = c.page;
  t.ratio = kRatio;
  t.elem_group_size = 1;
  t.topk = kTopk;
  MUST(onecat_attn_mla_index_topk_local(&t, g_stream));
  const auto picked = topk.get<int32_t>();
  size_t bad_topk = 0;
  for (int r = 0; r < rows; ++r) {
    const auto want = pick(ref_rows[r], static_cast<int>(ref_rows[r].size()));
    bad_topk += !std::equal(want.begin(), want.end(), picked.begin() + static_cast<size_t>(r) * kTopk);
  }
  expect(bad_topk == 0, "local top-k rows differ", tag, bad_topk);
}

// Mode B at ratio 4 has no scorer contract and must be refused.
void check_mode_b_refused() {
  Dev dummy(4096);
  OnecatMlaIndexInt8Desc d{};
  d.q_idx_fp16 = d.k_idx_cache_i8 = d.out_scores_fp16 = dummy.ptr;
  d.k_idx_scales_fp32 = d.q_weights_fp32 = dummy.as<const float>();
  d.block_table = d.token_to_seq = d.positions = d.cand_blocks = dummy.as<const int32_t>();
  d.num_rows = 1;
  d.score_stride = 8;
  d.idx_heads = 32;
  d.page_size_comp = 16;
  d.max_blocks_per_seq = 1;
  d.num_cand_blocks = 1;
  d.dcp_size = 1;
  d.ratio = kRatio;
  expect(onecat_attn_mla_index_score_int8_dcp(g_sess, &d, g_stream) == ONECAT_ERR_INVALID_ARG,
         "Mode B with ratio 4 was accepted", "pool4 args", 1);
}

void run_page(int page, const std::vector<int>& blocks) {
  std::mt19937 rng(100 + page);
  const Cache c(page, blocks, rng);
  const int len0 = c.blocks[0] * c.block_size, len1 = c.blocks[1] * c.block_size,
            len2 = c.blocks[2] * c.block_size;

  std::vector<Step> steps;
  steps.push_back({"decode 3 seqs", {0, 1, 2}, {len0 - 1, len1 - 2, len2 - 1}});
  for (int rows : {7, 64, 200}) {
    Step s{rows == 7 ? "7 rows" : (rows == 64 ? "64 rows" : "200 rows"), {}, {}};
    for (int i = 0; i < rows; ++i) {
      s.seq.push_back(2);
      s.pos.push_back(len2 - rows + i);
    }
    steps.push_back(s);
  }
  steps.push_back({"short context", {1, 1, 1}, {0, kRatio - 1, 2 * kRatio}});

  for (int dcp : {1, 2}) {
    for (int rank = 0; rank < dcp; ++rank) {
      const size_t rows = static_cast<size_t>((c.phys_blocks + dcp - 1) / dcp) * page;
      Dev cache(rows * kD), scales(rows * 2 * sizeof(float));
      write_rank(c, dcp, rank, cache, scales);
      for (int heads : {32, 8})
        for (const Step& s : steps) run_step(c, heads, dcp, rank, cache, scales, s, rng);
    }
  }
}

}  // namespace

int main() {
  MUST(onecat_session_create(0, &g_sess));
  g_stream = onecat_session_compute_stream(g_sess);
  check_mode_b_refused();
  run_page(4, {40, 7, 1300});
  run_page(16, {20, 3, 330});
  MUST(onecat_session_sync(g_sess));
  onecat_session_destroy(g_sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_mla_index_pool4: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_mla_index_pool4: PASS\n");
  return 0;
}

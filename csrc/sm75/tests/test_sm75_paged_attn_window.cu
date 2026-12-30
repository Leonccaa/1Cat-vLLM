// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Sliding window of onecat_paged_attention and onecat_spec_paged_gqa_fp16: every query sees the
// keys less than `sliding_window` positions away from its own, causal or not (the rule of the
// sm70 paged attention kernels). The keys at the edges of the windows carry almost all of the
// attention, so one key too many or too few shows. Host reference in FP64.

#include "onecat/ops_attention.h"

#include "contract_test.hpp"

#include <algorithm>
#include <cmath>

using namespace contract_test;

namespace {

// onecat_spec_paged_gqa_fp16 takes eight query rows of head_dim 128.
constexpr int kSpecRows = 8, kSpecDim = 128;

struct Shape {
  int dim, q_heads, kv_heads, block;
  // Halves by which q misses 16-byte alignment: such prompt calls take the block-16 kernel.
  int q_shift;
};

struct Case {
  Shape shape;
  int rows, len, window;
  bool causal, spec;
};

bool run_case(const Session& s, const Case& t) {
  const struct {
    int dim, q_heads, kv_heads, block, rows, len, window;
    bool causal;
  } c{t.shape.dim,  t.shape.q_heads, t.shape.kv_heads, t.shape.block,
      t.rows,       t.len,           t.window,         t.causal};
  Rng rng{uint64_t(c.dim * 31 + c.rows * 7 + c.window + (c.causal ? 1 : 0))};
  const int blocks = (c.len + c.block - 1) / c.block;
  std::vector<int32_t> table(blocks);
  for (int i = 0; i < blocks; ++i) table[i] = blocks - 1 - i;
  const auto at = [&](int pos, int head) {
    return ((size_t(table[pos / c.block]) * c.block + pos % c.block) * c.kv_heads +
            head) *
           c.dim;
  };
  const auto reaches = [&](int row, int pos) {
    const int q_pos = c.len - c.rows + row;
    return (c.window <= 0 || std::abs(q_pos - pos) < c.window) &&
           (!c.causal || pos <= q_pos);
  };

  // Keys that some rows see and others do not, and their neighbours, score higher.
  const size_t slots = size_t(blocks) * c.block * c.kv_heads * c.dim;
  std::vector<half> k(slots, __float2half(0.0f)), v(slots, __float2half(0.0f));
  for (int pos = 0; pos < c.len; ++pos) {
    int seen = 0;
    for (int near = std::max(0, pos - 1); near <= std::min(c.len - 1, pos + 1); ++near)
      for (int row = 0; row < c.rows; ++row) seen += reaches(row, near) ? 1 : 0;
    const bool edge = seen != 0 && seen != 3 * c.rows;
    for (int h = 0; h < c.kv_heads; ++h)
      for (int d = 0; d < c.dim; ++d) {
        k[at(pos, h) + d] =
            __float2half((edge ? 1.0f : 0.0f) + rng.next(-16, 16) / 64.0f);
        v[at(pos, h) + d] = __float2half(rng.next(-64, 64) / 64.0f);
      }
  }
  std::vector<half> q(size_t(c.rows) * c.q_heads * c.dim);
  for (auto& x : q) x = __float2half(1.0f + rng.next(-16, 16) / 64.0f);
  const float scale = 12.0f / c.dim;

  std::vector<half> q_mem(size_t(t.shape.q_shift), __float2half(0.0f));
  q_mem.insert(q_mem.end(), q.begin(), q.end());
  DeviceArray<half> d_q(q_mem), d_k(k), d_v(v), out(q.size(), 0xff);
  DeviceArray<int32_t> d_table(table), d_len(std::vector<int32_t>{c.len}),
      d_start(std::vector<int32_t>{0, c.rows});
  DeviceArray<uint8_t> ws(size_t(32) << 20);
  if (t.spec) {
    DeviceArray<uint32_t> counters(std::vector<uint32_t>(size_t(c.q_heads), 0));
    OnecatSpecPagedGqaDesc desc{};
    desc.q = d_q.p;
    desc.k_cache = d_k.p;
    desc.v_cache = d_v.p;
    desc.block_table = d_table.p;
    desc.seq_lens = d_len.p;
    desc.output = out.p;
    desc.workspace = ws.p;
    desc.workspace_bytes = ws.n;
    desc.split_counters = counters.p;
    desc.split_counter_slots = c.q_heads;
    desc.num_seqs = 1;
    desc.max_blocks_per_seq = blocks;
    desc.num_q_heads = c.q_heads;
    desc.num_kv_heads = c.kv_heads;
    desc.block_size = c.block;
    desc.sliding_window = c.window;
    desc.softmax_scale = scale;
    desc.is_causal = c.causal;
    REQUIRE_OK(onecat_spec_paged_gqa_fp16(&desc, s.stream));
    s.sync();
  } else {
    OnecatPagedAttnDesc desc{};
    desc.q = d_q.p + t.shape.q_shift;
    desc.k_cache = d_k.p;
    desc.v_cache = d_v.p;
    desc.block_table = d_table.p;
    desc.seq_lens = d_len.p;
    desc.query_start_loc = d_start.p;
    desc.output = out.p;
    desc.workspace = ws.p;
    desc.workspace_bytes = ws.n;
    desc.num_seqs = 1;
    desc.num_tokens = c.rows;
    desc.max_q_len = c.rows;
    desc.max_kv_len = c.len;
    desc.max_blocks_per_seq = blocks;
    desc.num_q_heads = c.q_heads;
    desc.num_kv_heads = c.kv_heads;
    desc.head_dim = c.dim;
    desc.block_size = c.block;
    desc.sliding_window = c.window;
    desc.softmax_scale = scale;
    desc.kv_codec = ONECAT_KV_FP16;
    desc.is_causal = c.causal;
    REQUIRE_OK(onecat_paged_attention(s.sess, &desc, s.stream));
    s.sync();
  }
  const auto got = out.host();

  double worst = 0.0;
  for (int row = 0; row < c.rows; ++row)
    for (int h = 0; h < c.q_heads; ++h) {
      const size_t base = (size_t(row) * c.q_heads + h) * c.dim;
      const int kv_head = h / (c.q_heads / c.kv_heads);
      std::vector<double> acc(c.dim, 0.0);
      double sum = 0.0;
      for (int pos = 0; pos < c.len; ++pos) {
        if (!reaches(row, pos)) continue;
        double dot = 0.0;
        for (int d = 0; d < c.dim; ++d)
          dot += double(__half2float(q[base + d])) * __half2float(k[at(pos, kv_head) + d]);
        const double weight = std::exp(dot * scale);
        sum += weight;
        for (int d = 0; d < c.dim; ++d)
          acc[d] += weight * __half2float(v[at(pos, kv_head) + d]);
      }
      for (int d = 0; d < c.dim; ++d) {
        const double diff = std::fabs(__half2float(got[base + d]) - acc[d] / sum);
        if (!(diff <= worst)) worst = diff;
      }
    }
  const bool ok = worst <= 3e-3;
  std::printf("%s %s D=%d heads=%d/%d block=%d q_shift=%d rows=%d len=%d window=%d causal=%d: %.2e\n",
              ok ? "ok  " : "FAIL", t.spec ? "spec " : "paged", c.dim, c.q_heads,
              c.kv_heads, c.block, t.shape.q_shift, c.rows, c.len, c.window,
              c.causal ? 1 : 0, worst);
  return ok;
}

}  // namespace

int main() {
  Session s;
  int cases = 0, failed = 0;
  const auto check = [&](const Case& c) {
    ++cases;
    failed += run_case(s, c) ? 0 : 1;
  };
  // Decode calls (up to 16 rows) and prompt calls. Grouped heads of each size at block 16 and 32,
  // one KV head per query head, an odd head size (the generic kernel) and q off alignment.
  const Shape shapes[] = {
      {64, 8, 2, 16, 0},  {128, 32, 8, 16, 0}, {256, 8, 2, 16, 0}, {128, 8, 2, 32, 0},
      {256, 8, 2, 32, 0}, {512, 4, 2, 16, 0},  {64, 4, 4, 16, 0},  {128, 4, 4, 16, 0},
      {256, 4, 4, 16, 0}, {96, 4, 2, 16, 0},   {64, 8, 2, 16, 4},  {128, 8, 2, 16, 4},
      {256, 8, 2, 16, 4}, {64, 32, 2, 16, 0}, {128, 32, 2, 16, 0}};
  for (const Shape& shape : shapes)
    for (const int rows : {1, 7, 40, 150}) {
      // The decode kernels read q in 16-byte vectors.
      if (shape.q_shift != 0 && rows <= 16) continue;
      for (const bool causal : {true, false})
        for (const int window : {0, 5, 64}) check({shape, rows, 300, window, causal, false});
    }
  // Prompt calls over a long KV, where head_dim 128 and 256 split the keys across blocks.
  for (const Shape& shape : {Shape{128, 8, 2, 16, 0}, Shape{256, 8, 2, 16, 0}})
    for (const bool causal : {true, false})
      for (const int window : {0, 5, 300}) check({shape, 40, 8192, window, causal, false});
  // Decode calls over a long KV with a window wide enough for several splits per row.
  const Shape split_shapes[] = {{64, 8, 2, 16, 0},   {128, 8, 2, 16, 0}, {128, 32, 2, 16, 0},
                                {256, 8, 2, 16, 0},  {512, 4, 2, 16, 0}, {128, 4, 4, 16, 0},
                                {96, 4, 2, 16, 0}};
  for (const Shape& shape : split_shapes)
    for (const bool causal : {true, false})
      for (const int window : {5, 1000}) check({shape, 7, 8192, window, causal, false});
  // The drafter's paged attention: windows shorter and longer than its eight rows.
  for (const int len : {300, 4096})
    for (const bool causal : {true, false})
      for (const int window : {0, 1, 5, 64})
        check({{kSpecDim, 8, 2, 16, 0}, kSpecRows, len, window, causal, true});
  // Block of the bidirectional DFlash2 drafter behind its context window.
  check({{128, 32, 8, 16, 0}, 7, 2107, 2048, false, false});
  const bool ok = failed == 0;
  std::printf("cases=%d failed=%d\n", cases, failed);
  std::printf("test_sm75_paged_attn_window: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

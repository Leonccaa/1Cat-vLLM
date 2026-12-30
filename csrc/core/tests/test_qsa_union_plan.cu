// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The page union of the QSA sparse prefill against a count on the host: entries,
// query masks and their order (sequence by sequence as they appear in the group,
// ascending logical page within a sequence), and the same bytes from plan and
// attention when the same call runs again.
//
// The plan is read from the workspace of
// onecat_qsa_sparse_prefill_union_d256_fp16: rows of group_tok * topk entries
// (physical block, logical page, query mask), then one entry count per group.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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

constexpr int kHead = 256;
constexpr int kBlock = 16;
constexpr int kRuns = 6;

// SM75, SM80 and SM86 group 8 query tokens when a KV head serves a multiple of
// 8 query heads; SM70 always groups 16.
int group_tokens(int gqa) {
#ifdef ONECAT_QSA_PLAN_G8
  if (gqa % 8 == 0) return 8;
#endif
  (void)gqa;
  return 16;
}

struct Case {
  std::string name;
  int num_seqs = 1;
  int num_tokens = 16;
  int topk = 4;
  int mbps = 64;
  int num_q_heads = 8;
  int num_kv_heads = 2;
  int num_blocks = 256;
  std::vector<int32_t> block_table;  // num_seqs * mbps
  std::vector<int32_t> topk_pages;   // num_tokens * topk
  std::vector<int32_t> token_to_seq;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> query_positions;

  void allocate() {
    block_table.assign(static_cast<size_t>(num_seqs) * mbps, -1);
    topk_pages.assign(static_cast<size_t>(num_tokens) * topk, -1);
    token_to_seq.assign(num_tokens, 0);
    seq_lens.assign(num_seqs, 0);
    query_positions.assign(num_tokens, 0);
  }
};

struct Entry {
  int32_t phys;
  int32_t lp;
  uint16_t qmask;
  bool operator==(const Entry& o) const {
    return phys == o.phys && lp == o.lp && qmask == o.qmask;
  }
};

std::vector<std::vector<Entry>> host_plan(const Case& c, int group_tok) {
  std::vector<std::vector<Entry>> plan;
  for (int base = 0; base < c.num_tokens; base += group_tok) {
    const int q_cnt = std::min(group_tok, c.num_tokens - base);
    std::vector<int> uniq;
    std::vector<int> rank(q_cnt, -1);
    std::vector<int> valid(q_cnt, 0);
    for (int ql = 0; ql < q_cnt; ++ql) {
      const int seq = c.token_to_seq[base + ql];
      if (seq < 0 || seq >= c.num_seqs) continue;
      valid[ql] = std::min(c.query_positions[base + ql] + 1, c.seq_lens[seq]);
      if (valid[ql] <= 0) continue;
      const auto it = std::find(uniq.begin(), uniq.end(), seq);
      rank[ql] = static_cast<int>(it - uniq.begin());
      if (it == uniq.end()) uniq.push_back(seq);
    }
    std::map<std::pair<int, int>, Entry> entries;
    for (int ql = 0; ql < q_cnt; ++ql) {
      if (rank[ql] < 0) continue;
      const int seq = uniq[rank[ql]];
      for (int p = 0; p < c.topk; ++p) {
        const int lp = c.topk_pages[static_cast<size_t>(base + ql) * c.topk + p];
        if (lp < 0 || lp >= c.mbps || lp * kBlock >= valid[ql]) continue;
        const int phys = c.block_table[static_cast<size_t>(seq) * c.mbps + lp];
        if (phys < 0) continue;
        int owner = 0;
        while (c.block_table[static_cast<size_t>(uniq[owner]) * c.mbps + lp] !=
               phys) {
          ++owner;
        }
        Entry& e = entries.try_emplace({owner, lp}, Entry{phys, lp, 0})
                       .first->second;
        e.qmask = static_cast<uint16_t>(e.qmask | (1u << ql));
      }
    }
    plan.emplace_back();
    for (const auto& [key, e] : entries) plan.back().push_back(e);
  }
  return plan;
}

template <typename T>
T* upload(const std::vector<T>& host) {
  T* dev = nullptr;
  OK(cudaMalloc(&dev, host.size() * sizeof(T)));
  OK(cudaMemcpy(dev, host.data(), host.size() * sizeof(T),
                cudaMemcpyHostToDevice));
  return dev;
}

std::vector<__half> random_halfs(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<__half> v(n);
  for (auto& x : v) x = __float2half(dist(rng));
  return v;
}

size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

bool run_case(OnecatSession sess, const Case& c) {
  const int group_tok = group_tokens(c.num_q_heads / c.num_kv_heads);
  const int num_groups = (c.num_tokens + group_tok - 1) / group_tok;
  const int row = group_tok * c.topk;
  const size_t id_bytes =
      align256(static_cast<size_t>(num_groups) * row * sizeof(int32_t));
  const size_t mask_bytes =
      align256(static_cast<size_t>(num_groups) * row * sizeof(uint16_t));
  const size_t cnt_bytes =
      align256(static_cast<size_t>(num_groups) * sizeof(int32_t));
  const size_t ws_bytes = 2 * id_bytes + mask_bytes + cnt_bytes;

  const size_t q_n =
      static_cast<size_t>(c.num_tokens) * c.num_q_heads * kHead;
  const size_t kv_n =
      static_cast<size_t>(c.num_blocks) * kBlock * c.num_kv_heads * kHead;
  __half* q = upload(random_halfs(q_n, 1));
  __half* k = upload(random_halfs(kv_n, 2));
  __half* v = upload(random_halfs(kv_n, 3));
  __half* gate = upload(random_halfs(q_n, 4));
  int32_t* block_table = upload(c.block_table);
  int32_t* topk_pages = upload(c.topk_pages);
  int32_t* token_to_seq = upload(c.token_to_seq);
  int32_t* seq_lens = upload(c.seq_lens);
  int32_t* query_positions = upload(c.query_positions);
  __half* output = nullptr;
  uint8_t* workspace = nullptr;
  OK(cudaMalloc(&output, q_n * sizeof(__half)));
  OK(cudaMalloc(&workspace, ws_bytes));

  OnecatQsaSparseAttnDesc d = {};
  d.q = q;
  d.k_cache = k;
  d.v_cache = v;
  d.block_table = block_table;
  d.topk_pages = topk_pages;
  d.token_to_seq = token_to_seq;
  d.seq_lens = seq_lens;
  d.query_positions = query_positions;
  d.output = output;
  d.workspace = workspace;
  d.workspace_bytes = ws_bytes;
  d.num_seqs = c.num_seqs;
  d.num_tokens = c.num_tokens;
  d.topk_num_pages = c.topk;
  d.max_blocks_per_seq = c.mbps;
  d.num_q_heads = c.num_q_heads;
  d.num_kv_heads = c.num_kv_heads;
  d.head_dim = kHead;
  d.block_size = kBlock;
  d.softmax_scale = 0.0625f;
  d.kv_codec = ONECAT_KV_FP16;

  const OnecatStream stream = onecat_session_compute_stream(sess);
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const auto want = host_plan(c, group_tok);
  std::vector<__half> first_out(q_n), out(q_n);
  std::vector<uint8_t> ws(ws_bytes);
  size_t entries = 0;
  int bad_plan = 0;
  int bad_bytes = 0;
  for (int run = 0; run < kRuns; ++run) {
    OK(cudaMemsetAsync(workspace, 0xA5, ws_bytes, cu));
    OK(cudaMemsetAsync(output, 0x5A, q_n * sizeof(__half), cu));
    ST(onecat_qsa_sparse_prefill_union_d256_fp16(sess, &d, gate, stream));
    OK(cudaMemcpyAsync(out.data(), output, q_n * sizeof(__half),
                       cudaMemcpyDeviceToHost, cu));
    OK(cudaMemcpyAsync(ws.data(), workspace, ws_bytes, cudaMemcpyDeviceToHost,
                       cu));
    OK(cudaStreamSynchronize(cu));

    const auto* phys = reinterpret_cast<const int32_t*>(ws.data());
    const auto* lp = reinterpret_cast<const int32_t*>(ws.data() + id_bytes);
    const auto* qmask =
        reinterpret_cast<const uint16_t*>(ws.data() + 2 * id_bytes);
    const auto* counts = reinterpret_cast<const int32_t*>(
        ws.data() + 2 * id_bytes + mask_bytes);
    for (int g = 0; g < num_groups; ++g) {
      std::vector<Entry> got;
      for (int i = 0; i < std::min(counts[g], row); ++i) {
        const size_t at = static_cast<size_t>(g) * row + i;
        got.push_back({phys[at], lp[at], qmask[at]});
      }
      if (counts[g] != static_cast<int>(want[g].size()) || got != want[g]) {
        ++bad_plan;
      }
      if (run == 0) entries += want[g].size();
    }
    if (run == 0) {
      first_out = out;
    } else if (std::memcmp(out.data(), first_out.data(),
                           q_n * sizeof(__half)) != 0) {
      ++bad_bytes;
    }
  }
  const bool ok = bad_plan == 0 && bad_bytes == 0;
  std::printf(
      "%s %-28s groups %4d entries %6zu  wrong plan rows %d of %d  runs with "
      "other output bytes %d of %d\n",
      ok ? "OK  " : "FAIL", c.name.c_str(), num_groups, entries, bad_plan,
      num_groups * kRuns, bad_bytes, kRuns - 1);

  for (void* p : {static_cast<void*>(q), static_cast<void*>(k),
                  static_cast<void*>(v), static_cast<void*>(gate),
                  static_cast<void*>(block_table),
                  static_cast<void*>(topk_pages),
                  static_cast<void*>(token_to_seq),
                  static_cast<void*>(seq_lens),
                  static_cast<void*>(query_positions),
                  static_cast<void*>(output), static_cast<void*>(workspace)}) {
    OK(cudaFree(p));
  }
  return ok;
}

// `count` distinct pages out of [0, limit) in random order.
void pick_pages(std::mt19937& rng, int32_t* dst, int count, int limit) {
  std::vector<int32_t> pages(limit);
  for (int i = 0; i < limit; ++i) pages[i] = i;
  for (int i = 0; i < std::min(count, limit); ++i) {
    std::uniform_int_distribution<int> at(i, limit - 1);
    std::swap(pages[i], pages[at(rng)]);
    dst[i] = pages[i];
  }
}

// One chunk of a long prompt: consecutive positions at the end of one sequence.
Case one_prompt(const std::string& name, int tokens, int context, int topk,
                int mbps, int q_heads) {
  Case c;
  c.name = name;
  c.num_tokens = tokens;
  c.topk = topk;
  c.mbps = mbps;
  c.num_q_heads = q_heads;
  c.num_blocks = 1024;
  c.allocate();
  std::mt19937 rng(7);
  c.seq_lens[0] = context;
  for (int lp = 0; lp < mbps; ++lp) c.block_table[lp] = (lp * 7 + 3) % 1024;
  for (int t = 0; t < tokens; ++t) {
    c.query_positions[t] = context - tokens + t;
    pick_pages(rng, &c.topk_pages[static_cast<size_t>(t) * topk], topk,
               c.query_positions[t] / kBlock + 1);
  }
  return c;
}

// Several requests in one group; the first pages of all of them are the same
// blocks (a shared prefix), the later ones are their own.
Case shared_prefix(int q_heads) {
  Case c;
  c.name = "8 requests, shared prefix g" + std::to_string(q_heads / 2);
  c.num_seqs = 8;
  c.num_tokens = 45;  // 16 + 16 + 13
  c.topk = 24;
  c.mbps = 128;
  c.num_q_heads = q_heads;
  c.num_blocks = 512;
  c.allocate();
  std::mt19937 rng(11);
  for (int s = 0; s < c.num_seqs; ++s) {
    c.seq_lens[s] = 640;
    for (int lp = 0; lp < 40; ++lp) {
      c.block_table[s * c.mbps + lp] = lp < 20 ? lp : 20 + s * 20 + lp - 20;
    }
  }
  for (int t = 0; t < c.num_tokens; ++t) {
    // Sequences interleave and appear in another order than their numbers.
    c.token_to_seq[t] = 7 - (t % 8);
    c.query_positions[t] = 639 - (t / 8);
    pick_pages(rng, &c.topk_pages[static_cast<size_t>(t) * c.topk], c.topk, 40);
  }
  return c;
}

// Tokens of no sequence, padded page lists, pages past the causal position or
// past the block table, holes in the block table.
Case rejected_entries() {
  Case c;
  c.name = "rejected tokens and pages";
  c.num_seqs = 2;
  c.num_tokens = 33;
  c.topk = 12;
  c.mbps = 32;
  c.allocate();
  std::mt19937 rng(13);
  c.seq_lens = {400, 90};
  for (int lp = 0; lp < c.mbps; ++lp) {
    c.block_table[lp] = (lp % 5 == 2) ? -1 : lp;
    c.block_table[c.mbps + lp] = (lp % 3 == 1) ? -1 : 100 + lp;
  }
  for (int t = 0; t < c.num_tokens; ++t) {
    c.token_to_seq[t] = (t % 7 == 3) ? -1 : (t % 11 == 5) ? 2 : (t & 1);
    c.query_positions[t] = (t % 9 == 4) ? -1 : (t * 13) % 420;
    pick_pages(rng, &c.topk_pages[static_cast<size_t>(t) * c.topk], c.topk - 2,
               40);
  }
  // The last group (one token) selects nothing.
  for (int p = 0; p < c.topk; ++p) {
    c.topk_pages[static_cast<size_t>(32) * c.topk + p] = -1;
  }
  return c;
}

// Every token selects its own pages: the union fills the row.
Case full_union(int q_heads) {
  Case c;
  c.name = "full union, topk 192, g" + std::to_string(q_heads / 2);
  c.num_tokens = 32;
  c.topk = 192;
  c.mbps = 6144;
  c.num_q_heads = q_heads;
  c.num_blocks = 1024;
  c.allocate();
  c.seq_lens[0] = c.mbps * kBlock;
  for (int lp = 0; lp < c.mbps; ++lp) c.block_table[lp] = (lp * 5 + 1) % 1024;
  for (int t = 0; t < c.num_tokens; ++t) {
    c.query_positions[t] = c.seq_lens[0] - 1;
    for (int p = 0; p < c.topk; ++p) {
      c.topk_pages[static_cast<size_t>(t) * c.topk + p] =
          6143 - (p * 32 + t);
    }
  }
  return c;
}

// One token each of 16 requests over a long block table: more bitmap words for
// the keys (request, page) than a union has entries.
Case long_tables(int topk) {
  Case c;
  c.name = "16 requests, 65536 pages, k" + std::to_string(topk);
  c.num_seqs = 16;
  c.num_tokens = 16;
  c.topk = topk;
  c.mbps = 65536;
  c.num_blocks = 1024;
  c.allocate();
  std::mt19937 rng(17);
  for (int s = 0; s < c.num_seqs; ++s) {
    c.seq_lens[s] = c.mbps * kBlock;
    for (int lp = 0; lp < c.mbps; ++lp) {
      c.block_table[static_cast<size_t>(s) * c.mbps + lp] =
          (lp & 1) != 0 ? lp % 512 : 512 + (s + lp / 2) % 512;
    }
  }
  for (int t = 0; t < c.num_tokens; ++t) {
    c.token_to_seq[t] = t;
    c.query_positions[t] = c.seq_lens[t] - 1;
    int32_t* pages = &c.topk_pages[static_cast<size_t>(t) * c.topk];
    pick_pages(rng, pages, c.topk, c.mbps);
    // Pages that all requests select, at both ends of the table.
    pages[0] = 1;
    pages[1] = c.mbps - 1;
    pages[2] = c.mbps - 2;
  }
  return c;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  ST(onecat_session_create(0, &sess));

  std::vector<Case> cases;
  Case one_page = one_prompt("one page", 16, 16, 4, 64, 8);
  cases.push_back(one_page);
  cases.push_back(one_prompt("one row", 1, 3000, 129, 4096, 8));
  cases.push_back(one_prompt("chunk 2048, 16k context g4", 2048, 16384, 129,
                             4096, 8));
  cases.push_back(one_prompt("chunk 2048, 16k context g8", 2048, 16384, 129,
                             4096, 16));
  cases.push_back(one_prompt("rest of 13 rows", 1037, 8192, 129, 4096, 8));
  cases.push_back(one_prompt("one request, 65536 pages", 40, 65536 * 16, 129,
                             65536, 8));
  cases.push_back(one_prompt("one request, 131072 pages", 40, 131072 * 16, 129,
                             131072, 8));
  // More shared memory than the default limit of 48 KiB.
  for (int q_heads : {8, 16}) {
    cases.push_back(one_prompt(
        "131072 pages, k192, g" + std::to_string(q_heads / 2), 40, 131072 * 16,
        192, 131072, q_heads));
  }
  cases.push_back(shared_prefix(8));
  cases.push_back(shared_prefix(16));
  cases.push_back(rejected_entries());
  cases.push_back(full_union(8));
  cases.push_back(full_union(16));
  cases.push_back(long_tables(129));
  cases.push_back(long_tables(192));

  int failed = 0;
  for (const Case& c : cases) failed += run_case(sess, c) ? 0 : 1;
  std::printf("%zu cases, %d failed\n", cases.size(), failed);
  onecat_session_destroy(sess);
  return failed == 0 ? 0 : 1;
}

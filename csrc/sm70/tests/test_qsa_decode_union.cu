// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The per-request page union of the QSA sparse decode against a count on the
// host (ascending logical page, the mask of the rows that select it), and the
// same bytes from the decode when the same call runs again.
//
// The union is read from the workspace of onecat_qsa_sparse_decode_gated: page
// rows of u_stride entries per request, then the row masks, then
// {entries, first row, rows} per request.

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
constexpr int kQHeads = 8;
constexpr int kKvHeads = 2;
constexpr int kBlocks = 1024;
constexpr int kRuns = 10;

struct Case {
  const char* name;
  int num_seqs;
  int rows;  // query rows per request
  int topk;
  int mbps;
  int context;  // KV length of request 0; request s is 16 * s tokens shorter
};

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
  const int num_tokens = c.num_seqs * c.rows;
  std::mt19937 rng(23);
  std::vector<int32_t> block_table(static_cast<size_t>(c.num_seqs) * c.mbps,
                                   -1);
  std::vector<int32_t> topk(static_cast<size_t>(num_tokens) * c.topk, -1);
  std::vector<int32_t> token_to_seq(num_tokens), positions(num_tokens);
  std::vector<int32_t> seq_lens(c.num_seqs);
  for (int s = 0; s < c.num_seqs; ++s) {
    seq_lens[s] = c.context - 16 * s;
    const int pages = (seq_lens[s] + kBlock - 1) / kBlock;
    for (int lp = 0; lp < pages; ++lp) {
      block_table[static_cast<size_t>(s) * c.mbps + lp] =
          (lp * 7 + s) % kBlocks;
    }
    for (int r = 0; r < c.rows; ++r) {
      const int t = s * c.rows + r;
      token_to_seq[t] = s;
      positions[t] = seq_lens[s] - c.rows + r;
      std::uniform_int_distribution<int> page(0, pages - 1);
      for (int p = 0; p < c.topk; ++p) {
        // Among them empty slots and pages past the end of the request.
        topk[static_cast<size_t>(t) * c.topk + p] =
            p % 16 == 5 ? -1 : p % 16 == 9 ? pages + p / 16 : page(rng);
      }
    }
  }

  // Host union: page -> mask of the rows selecting it.
  std::vector<std::map<int, int>> want(c.num_seqs);
  for (int s = 0; s < c.num_seqs; ++s) {
    for (int r = 0; r < c.rows; ++r) {
      for (int p = 0; p < c.topk; ++p) {
        const int lp =
            topk[static_cast<size_t>(s * c.rows + r) * c.topk + p];
        if (lp >= 0 && lp * kBlock < seq_lens[s]) want[s][lp] |= 1 << r;
      }
    }
  }

  const int u_stride = (c.num_seqs == 1 ? num_tokens : 8) * c.topk;
  const size_t u_elems = static_cast<size_t>(c.num_seqs) * u_stride;
  const size_t pages_bytes = align256(u_elems * sizeof(int32_t));
  const size_t mask_bytes = align256(u_elems);
  const size_t ws_bytes = 128u << 20;

  const size_t q_n = static_cast<size_t>(num_tokens) * kQHeads * kHead;
  const size_t kv_n =
      static_cast<size_t>(kBlocks) * kBlock * kKvHeads * kHead;
  __half* q = upload(random_halfs(q_n, 1));
  __half* k = upload(random_halfs(kv_n, 2));
  __half* v = upload(random_halfs(kv_n, 3));
  __half* gate = upload(random_halfs(q_n, 4));
  int32_t* d_bt = upload(block_table);
  int32_t* d_topk = upload(topk);
  int32_t* d_t2s = upload(token_to_seq);
  int32_t* d_len = upload(seq_lens);
  int32_t* d_pos = upload(positions);
  __half* output = nullptr;
  uint8_t* workspace = nullptr;
  OK(cudaMalloc(&output, q_n * sizeof(__half)));
  OK(cudaMalloc(&workspace, ws_bytes));

  OnecatQsaSparseAttnDesc d = {};
  d.q = q;
  d.k_cache = k;
  d.v_cache = v;
  d.block_table = d_bt;
  d.topk_pages = d_topk;
  d.token_to_seq = d_t2s;
  d.seq_lens = d_len;
  d.query_positions = d_pos;
  d.output = output;
  d.workspace = workspace;
  d.workspace_bytes = ws_bytes;
  d.num_seqs = c.num_seqs;
  d.num_tokens = num_tokens;
  d.topk_num_pages = c.topk;
  d.max_blocks_per_seq = c.mbps;
  d.num_q_heads = kQHeads;
  d.num_kv_heads = kKvHeads;
  d.head_dim = kHead;
  d.block_size = kBlock;
  d.softmax_scale = 0.0625f;
  d.kv_codec = ONECAT_KV_FP16;

  const OnecatStream stream = onecat_session_compute_stream(sess);
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  std::vector<__half> first_out(q_n), out(q_n);
  std::vector<int32_t> pages(u_elems), meta(c.num_seqs * 3);
  std::vector<uint8_t> masks(u_elems);
  size_t entries = 0;
  int bad_union = 0;
  int bad_bytes = 0;
  for (int run = 0; run < kRuns; ++run) {
    OK(cudaMemsetAsync(workspace, 0xA5, pages_bytes + mask_bytes + 4096, cu));
    OK(cudaMemsetAsync(output, 0x5A, q_n * sizeof(__half), cu));
    ST(onecat_qsa_sparse_decode_gated(sess, &d, gate, 0, stream));
    OK(cudaMemcpyAsync(out.data(), output, q_n * sizeof(__half),
                       cudaMemcpyDeviceToHost, cu));
    OK(cudaMemcpyAsync(pages.data(), workspace, u_elems * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, cu));
    OK(cudaMemcpyAsync(masks.data(), workspace + pages_bytes, u_elems,
                       cudaMemcpyDeviceToHost, cu));
    OK(cudaMemcpyAsync(meta.data(), workspace + pages_bytes + mask_bytes,
                       meta.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                       cu));
    OK(cudaStreamSynchronize(cu));
    for (int s = 0; s < c.num_seqs; ++s) {
      std::vector<std::pair<int, int>> got;
      for (int i = 0; i < std::min(meta[s * 3], u_stride); ++i) {
        const size_t at = static_cast<size_t>(s) * u_stride + i;
        got.emplace_back(pages[at], masks[at]);
      }
      const std::vector<std::pair<int, int>> expected(want[s].begin(),
                                                      want[s].end());
      if (got != expected) ++bad_union;
      if (run == 0) entries += expected.size();
    }
    if (run == 0) {
      first_out = out;
    } else if (std::memcmp(out.data(), first_out.data(),
                           q_n * sizeof(__half)) != 0) {
      ++bad_bytes;
    }
  }
  const bool ok = bad_union == 0 && bad_bytes == 0;
  std::printf(
      "%s %-32s entries %6zu  wrong union lists %d of %d  runs with other "
      "output bytes %d of %d\n",
      ok ? "OK  " : "FAIL", c.name, entries, bad_union, c.num_seqs * kRuns,
      bad_bytes, kRuns - 1);

  for (void* p :
       {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v),
        static_cast<void*>(gate), static_cast<void*>(d_bt),
        static_cast<void*>(d_topk), static_cast<void*>(d_t2s),
        static_cast<void*>(d_len), static_cast<void*>(d_pos),
        static_cast<void*>(output), static_cast<void*>(workspace)}) {
    OK(cudaFree(p));
  }
  return ok;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  ST(onecat_session_create(0, &sess));
  const Case cases[] = {
      {"1 request, 1 row, 3k context", 1, 1, 129, 4096, 2990},
      {"1 request, 8 rows, 64k context", 1, 8, 129, 4096, 65536},
      {"4 requests, 3 rows, 32k context", 4, 3, 129, 4096, 32768},
      {"16 requests, 1 row, 16k context", 16, 1, 129, 4096, 16384},
      {"1 request, 1 row, 400k context", 1, 1, 129, 32768, 400000},
      {"2 requests, 4 rows, 600k context", 2, 4, 192, 40000, 600000},
      {"1 request, 2 rows, 1.5M context", 1, 2, 129, 100000, 1500000},
      {"3 requests, 8 rows, topk 256", 3, 8, 256, 4096, 60000},
  };
  int failed = 0;
  for (const Case& c : cases) failed += run_case(sess, c) ? 0 : 1;
  std::printf("%zu cases, %d failed\n", std::size(cases), failed);
  onecat_session_destroy(sess);
  return failed == 0 ? 0 : 1;
}

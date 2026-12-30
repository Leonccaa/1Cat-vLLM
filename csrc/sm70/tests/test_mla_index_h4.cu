// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_attn_mla_index_score_int8_dcp with four heads and flat queries, as
// Mistral 5 calls it for every sparse layer, against a CPU reference:
//   - every key a row may see has its score, every later key -inf;
//   - rows without a sequence, the columns after a sequence's last key and the
//     memory around the scores are never given a number;
//   - a row gets the same bits alone as among others.
// Row counts on both sides of what one block of the kernel takes, runs of 1 to
// 7 rows a sequence, 1 to 4 ranks, pages of 8 to 64 keys (and 24, which is no
// power of two), and scales that FP16 cannot hold.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

namespace {

#define CHECK_OK(expr)                                                       \
  do {                                                                       \
    if ((expr) != ONECAT_OK) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d %s: %s\n", __FILE__, __LINE__,      \
                   #expr, onecat_last_error());                              \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)
#define CHECK_CU(expr)                                                       \
  do {                                                                       \
    const cudaError_t e = (expr);                                            \
    if (e != cudaSuccess) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d %s: %s\n", __FILE__, __LINE__,      \
                   #expr, cudaGetErrorString(e));                            \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

constexpr int kHeads = 4, kDim = 128, kGuard = 256;
constexpr uint16_t kUntouched = 0x5A5A, kNegInf = 0xFC00;

template <typename T>
struct Device {
  T* ptr = nullptr;
  size_t n = 0;
  explicit Device(const std::vector<T>& v) : n(v.size()) {
    CHECK_CU(cudaMalloc(&ptr, n * sizeof(T)));
    CHECK_CU(cudaMemcpy(ptr, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    // The copy returns while its last part is still on the way.
    CHECK_CU(cudaStreamSynchronize(nullptr));
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> read() const {
    std::vector<T> v(n);
    CHECK_CU(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

struct Case {
  const char* name;
  std::vector<int> runs;  // rows of each run; a run is one sequence's
  int ctx, page, dcp, rank, ratio, stride_multiple;
};

int run_case(OnecatSession sess, OnecatStream stream, const Case& c) {
  std::mt19937 rng(c.ctx * 7 + c.page + c.rank);
  constexpr int kSeqs = 6;
  int rows = 0;
  for (int r : c.runs) rows += r;

  // Sequences of different lengths; blocks go round the ranks, a few do not.
  std::vector<int> keys(kSeqs);
  int max_blocks = 1, max_keys = 0;
  for (int s = 0; s < kSeqs; ++s) {
    keys[s] = std::max(1, c.ctx - s * (c.ctx / 9));
    max_keys = std::max(max_keys, keys[s]);
    max_blocks = std::max(max_blocks, (keys[s] + c.page - 1) / c.page + 1);
  }
  const int phys = max_blocks * kSeqs + 1;  // the last one is the dummy
  const int virtual_dummy = phys * c.dcp;
  std::vector<int32_t> table(static_cast<size_t>(kSeqs) * max_blocks, -1);
  int used = 0;
  for (int s = 0; s < kSeqs; ++s) {
    for (int b = 0; b * c.page < keys[s]; ++b) {
      const int rank = (rng() % 8 == 0) ? rng() % c.dcp : b % c.dcp;
      table[static_cast<size_t>(s) * max_blocks + b] = (used++) * c.dcp + rank;
    }
  }
  table[static_cast<size_t>(1) * max_blocks + 2] = virtual_dummy;

  std::vector<int8_t> codes(static_cast<size_t>(phys) * c.page * kDim);
  for (auto& v : codes) {
    v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  }
  std::vector<float> scales(static_cast<size_t>(phys) * c.page * 2);
  for (auto& v : scales) v = 0.002f + 0.00002f * (rng() % 1000);
  // FP16 would make 9e-8 a third larger. A key of zeros has no scale.
  for (size_t k = 5; 2 * k < scales.size(); k += 47) {
    scales[2 * k] = scales[2 * k + 1] = 9e-8f;
  }
  for (size_t i = 11; i < scales.size(); i += 101) scales[i] = 0.0f;

  std::normal_distribution<float> normal;
  std::vector<__half> q(static_cast<size_t>(rows) * kHeads * kDim);
  for (auto& v : q) v = __float2half_rn(0.1f * normal(rng));
  std::vector<float> w(static_cast<size_t>(rows) * kHeads);
  for (auto& v : w) v = 0.2f + 0.3f * normal(rng);
  std::vector<int32_t> seq_of(rows), pos(rows);
  int at = 0;
  for (size_t r = 0; r < c.runs.size(); ++r) {
    const int s = (c.runs.size() == 1)
                      ? 0
                      : static_cast<int>(r * 5 % (kSeqs + 1)) - 1;
    for (int i = 0; i < c.runs[r]; ++i, ++at) {
      seq_of[at] = s;  // -1: no sequence
      const int last = (s < 0) ? 0 : keys[s] * c.ratio;
      pos[at] = std::max(0, last - c.runs[r] + i);
      if (at % 11 == 7) pos[at] = static_cast<int>(rng() % std::max(1, last));
      if (at % 23 == 17) pos[at] = -1;
    }
  }
  const int stride = (max_keys + c.stride_multiple - 1) / c.stride_multiple *
                     c.stride_multiple;

  Device<int8_t> d_codes(codes);
  Device<float> d_scales(scales), d_w(w);
  Device<__half> d_q(q);
  Device<int32_t> d_table(table), d_seq(seq_of), d_pos(pos);
  Device<int32_t> d_lb(std::vector<int32_t>(table.size(), -7));
  Device<int32_t> d_counts(std::vector<int32_t>(kSeqs, -7));
  const std::vector<uint16_t> untouched(
      static_cast<size_t>(rows) * stride + 2 * kGuard, kUntouched);

  OnecatMlaIndexInt8Desc d{};
  d.k_idx_cache_i8 = d_codes.ptr;
  d.k_idx_scales_fp32 = d_scales.ptr;
  d.block_table = d_table.ptr;
  d.out_owned_lb = d_lb.ptr;
  d.out_owned_counts = d_counts.ptr;
  d.num_seqs = kSeqs;
  d.idx_heads = kHeads;
  d.page_size_comp = c.page;
  d.max_blocks_per_seq = max_blocks;
  d.max_owned_blocks = max_blocks;
  d.ratio = c.ratio;
  d.max_comp_len = max_keys;
  d.score_stride = stride;
  d.dcp_size = c.dcp;
  d.dcp_rank = c.rank;
  d.virtual_dummy_block = virtual_dummy;
  d.phys_dummy_block = phys - 1;
  auto score = [&](int first, int n, int flags) {
    Device<uint16_t> out(untouched);
    d.q_idx_fp16 = d_q.ptr + static_cast<size_t>(first) * kHeads * kDim;
    d.q_weights_fp32 = d_w.ptr + static_cast<size_t>(first) * kHeads;
    d.token_to_seq = d_seq.ptr + first;
    d.positions = d_pos.ptr + first;
    d.out_scores_fp16 = out.ptr + kGuard;
    d.num_rows = n;
    d.q_is_ag_layout = flags;
    CHECK_OK(onecat_attn_mla_index_score_int8_dcp(sess, &d, stream));
    CHECK_OK(onecat_stream_sync(stream));
    return out.read();
  };
  const std::vector<uint16_t> all = score(0, rows, 0);
  const std::vector<int32_t> lb = d_lb.read(), counts = d_counts.read();

  size_t wrong = 0, seen = 0, stray = 0, compared = 0;
  double worst = 0.0;
  for (size_t i = 0; i < static_cast<size_t>(kGuard); ++i) {
    stray += all[i] != kUntouched;
    stray += all[all.size() - 1 - i] != kUntouched;
  }
  for (int r = 0; r < rows; ++r) {
    const uint16_t* row = &all[kGuard + static_cast<size_t>(r) * stride];
    const int s = seq_of[r];
    const int n = (s < 0) ? 0 : std::min(counts[s] * c.page, stride);
    const int vis = (pos[r] >= 0) ? (pos[r] + 1) / c.ratio : 0;
    for (int j = n; j < stride; ++j) {
      stray += row[j] != kUntouched && (s < 0 || row[j] != kNegInf);
    }
    for (int j = 0; j < n; ++j) {
      const int block = lb[static_cast<size_t>(s) * max_blocks + j / c.page];
      const int key = block * c.page + j % c.page;
      if (key >= vis) {
        wrong += row[j] != kNegInf;
        continue;
      }
      ++seen;
      const int v = table[static_cast<size_t>(s) * max_blocks + block];
      const int p = (v == virtual_dummy) ? phys - 1 : v / c.dcp;
      const size_t k = static_cast<size_t>(p) * c.page + j % c.page;
      double want = 0.0, slack = 3.1e-8;  // half the smallest FP16
      for (int h = 0; h < kHeads; ++h) {
        double dot = 0.0, rounding = 0.0;
        for (int x = 0; x < kDim; ++x) {
          const double query = __half2float(
              q[(static_cast<size_t>(r) * kHeads + h) * kDim + x]);
          const double value =
              static_cast<double>(codes[k * kDim + x]) * scales[k * 2 + x / 64];
          dot += query * value;
          // The scale and the value are rounded to FP16.
          rounding += std::fabs(query) * (1e-3 * std::fabs(value) + 3.1e-8);
        }
        const double weight = w[static_cast<size_t>(r) * kHeads + h];
        want += std::max(0.0, dot) * weight;
        slack += std::fabs(weight) * rounding;
      }
      slack += 5e-4 * std::fabs(want);
      const double got = __half2float(__ushort_as_half(row[j]));
      const double off = std::fabs(got - want) / slack;
      worst = std::max(worst, off);
      wrong += !(off <= 1.0);
    }
  }

  // Alone: every row of a small launch, some of a large one.
  size_t other_bits = 0;
  for (int r = 0; r < rows; r += 1 + rows / 9) {
    const std::vector<uint16_t> one = score(r, 1, 0x10);
    const uint16_t* row = &all[kGuard + static_cast<size_t>(r) * stride];
    const int s = seq_of[r];
    const int n = (s < 0) ? 0 : std::min(counts[s] * c.page, stride);
    for (int j = 0; j < n; ++j, ++compared) {
      other_bits += one[kGuard + j] != row[j];
    }
  }
  const bool ok = !wrong && !stray && !other_bits && seen > 0;
  std::printf(
      "[%s] %-30s %3d rows, stride %4d: %zu scores, %zu wrong (worst %.2f of "
      "the tolerance), %zu stray, %zu of %zu differ alone\n",
      ok ? "PASS" : "FAIL", c.name, rows, stride, seen, wrong, worst, stray,
      other_bits, compared);
  return ok ? 0 : 1;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = onecat_session_compute_stream(sess);
  std::vector<int> decode(24, 4), odd;
  for (int i = 0; i < 40; ++i) odd.push_back(1 + (i * 3) % 7);
  const Case cases[] = {
      {"one row", {1}, 5003, 16, 4, 1, 1, 64},
      {"two rows", {2}, 5003, 16, 4, 0, 1, 64},
      {"three rows", {3}, 700, 16, 4, 3, 1, 64},
      {"four rows", {4}, 9001, 16, 4, 2, 1, 64},
      {"a block's rows and one", {57}, 3000, 16, 4, 1, 1, 64},
      {"many rows", {229}, 2100, 16, 4, 1, 1, 64},
      {"decode of 24 sequences", decode, 3333, 16, 4, 1, 1, 64},
      {"odd runs", odd, 1700, 16, 4, 2, 1, 64},
      {"one rank, pages of 64", {5, 9}, 1500, 64, 1, 0, 1, 64},
      {"two ranks, pages of 8", {6, 1, 8}, 1300, 8, 2, 1, 1, 64},
      {"one key for two tokens", {7, 3}, 1200, 16, 4, 1, 2, 64},
      {"pages of 24", {7, 3}, 1200, 24, 4, 1, 1, 24},
      {"ratio 4, pages of 16", {7, 3}, 1200, 16, 4, 1, 4, 64},
      {"stride of 16", {7, 3}, 1000, 16, 4, 1, 1, 16},
      {"a sequence shorter than a page", {3}, 5, 16, 1, 0, 1, 64},
  };
  int failed = 0;
  for (const Case& c : cases) failed += run_case(sess, stream, c);
  onecat_session_destroy(sess);
  std::printf("[%s] test_mla_index_h4\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}

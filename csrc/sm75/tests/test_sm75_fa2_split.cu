// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The split-KV count of the FA2 paged prefill: the planner against a plain schedule of the same
// grid, and the launch with its output, its workspace use and the edges of the workspace.
#include "onecat/ops_attention.h"
#include "onecat/runtime.h"

#include "kernels/attention/fa2_split_plan_sm75.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

using onecat::sm75::fa2_prefill_splits;
using onecat::sm75::Fa2SplitGrid;
using onecat::sm75::kFa2CombineFixedTiles;
using onecat::sm75::kFa2CombineRowTiles;
using onecat::sm75::kFa2CtaOverheadTiles;
using onecat::sm75::kFa2KvReadTiles;
using onecat::sm75::kFa2MaxSplits;
using onecat::sm75::kFa2MinGain;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)
#define CHECK_OK(expr) CHECK((expr) == ONECAT_OK)
#define CHECK_CUDA(expr) CHECK((expr) == cudaSuccess)

// ---- Planner ---------------------------------------------------------------

// End of the last CTA with `sk` splits: one heap entry per CTA slot, one pop per CTA, in the order of
// the grid. KV ranges are those of the FA2 kernels.
static double reference_end(const Fa2SplitGrid& g, int32_t sk) {
  std::priority_queue<double, std::vector<double>, std::greater<double>> slots;
  for (int32_t i = 0; i < g.slots; ++i) slots.push(0.0);
  double end = 0.0;
  const int32_t q_tiles = (g.q_len + 63) / 64;
  const int32_t base = g.kv_len - g.q_len;
  for (int32_t sp = 0; sp < sk; ++sp) {
    for (int32_t qt = q_tiles - 1; qt >= 0; --qt) {
      const int32_t row0 = qt * 64;
      const int32_t rows = std::min(64, g.q_len - row0);
      const int32_t kv_end = g.is_causal ? std::min(g.kv_len, base + row0 + rows) : g.kv_len;
      int32_t kv_start = 0;
      if (g.sliding_window > 0 && base + row0 + 1 > g.sliding_window) {
        kv_start = (base + row0 + 1 - g.sliding_window) & ~15;
      }
      const int32_t tiles = (kv_end - kv_start + g.kv_tile - 1) / g.kv_tile;
      const int32_t per = (tiles + sk - 1) / sk;
      const int32_t first = kv_start + sp * per * g.kv_tile;
      if (first >= kv_end) continue;
      const int32_t mine =
          (std::min(kv_end, first + per * g.kv_tile) - first + g.kv_tile - 1) / g.kv_tile;
      for (int32_t h = 0; h < g.num_q_heads; ++h) {
        const double done = slots.top() + mine + kFa2CtaOverheadTiles;
        slots.pop();
        slots.push(done);
        end = std::max(end, done);
      }
    }
  }
  return end;
}

static double reference_combine(const Fa2SplitGrid& g, int32_t sk) {
  const double rows = static_cast<double>(g.q_len) * g.num_q_heads;
  return sk > 1 ? kFa2CombineFixedTiles + kFa2CombineRowTiles * sk * rows / g.sms : 0.0;
}

static double reference_cost(const Fa2SplitGrid& g, int32_t sk) {
  return reference_end(g, sk) + reference_combine(g, sk);
}

// The KV tiles the query tiles of one query head read between them.
static int64_t reference_read_tiles(const Fa2SplitGrid& g) {
  int64_t sum = 0;
  for (int32_t row0 = 0; row0 < g.q_len; row0 += 64) {
    const int32_t first_token = g.kv_len - g.q_len + row0;
    const int32_t last_token = first_token + std::min(64, g.q_len - row0);
    const int32_t end = g.is_causal ? std::min(g.kv_len, last_token) : g.kv_len;
    const int32_t oldest = first_token + 1 - g.sliding_window;
    const int32_t start = g.sliding_window > 0 && oldest > 0 ? oldest & ~15 : 0;
    sum += std::max(1, (end - start + g.kv_tile - 1) / g.kv_tile);
  }
  return sum;
}

// The grids without a schedule: from 8192 keys, several sequences, or every slot of SMs with two
// CTAs filled.
static bool by_waves(const Fa2SplitGrid& g) {
  const int64_t ctas = static_cast<int64_t>(g.num_q_heads) * ((g.q_len + 63) / 64) * g.num_seqs;
  return g.kv_len >= 8192 || g.num_seqs > 1 || (g.slots > g.sms && ctas >= g.slots);
}

static int32_t reference_splits(const Fa2SplitGrid& g, int32_t max_splits) {
  // Full waves of the card's SMs, from 8192 keys, up to four parts.
  if (by_waves(g)) {
    const int64_t ctas = static_cast<int64_t>(g.num_q_heads) * ((g.q_len + 63) / 64) * g.num_seqs;
    const int32_t sms = g.card_sms;
    if (g.kv_len < 8192 || ctas >= 4 * sms) return 1;
    int32_t pick = 1;
    float best_fill = static_cast<float>(ctas) / ((ctas + sms - 1) / sms * sms);
    for (int32_t s = 2; s <= 4 && s <= max_splits; ++s) {
      const int64_t c = ctas * s;
      const float fill = static_cast<float>(c) / ((c + sms - 1) / sms * sms);
      if (fill > best_fill + 0.03f) {
        best_fill = fill;
        pick = s;
      }
    }
    return pick;
  }
  const int32_t useful = std::min(max_splits, (g.kv_len + g.kv_tile - 1) / g.kv_tile);
  int32_t best = 1;
  double best_cost = reference_cost(g, 1) * (1.0 - kFa2MinGain);
  for (const int32_t sk : {2, 3, 4, 6, 8, 12, 16}) {
    if (sk > useful) break;
    const double cost = reference_cost(g, sk);
    if (cost < best_cost) {
      best_cost = cost;
      best = sk;
    }
  }
  // The gain has to remain if no grid ends before its KV is read from memory.
  const double kv_read =
      kFa2KvReadTiles * g.num_kv_heads * static_cast<double>(reference_read_tiles(g));
  if (best > 1 && std::max(reference_end(g, best), kv_read) + reference_combine(g, best) >=
                      std::max(reference_end(g, 1), kv_read) * (1.0 - kFa2MinGain)) {
    return 1;
  }
  return best;
}

static void test_planner_against_reference() {
  int cases = 0, split_cases = 0;
  // SMs of the stream and of its card: whole cards and partitions.
  const std::pair<int32_t, int32_t> cards[] = {{1, 1},   {32, 32}, {36, 36}, {72, 72},
                                               {28, 72}, {44, 72}, {8, 36}};
  for (const auto& [sms, card_sms] : cards) {
    for (const bool d128 : {false, true}) {
      // GQA 6, and no GQA at one and at 32 heads.
      for (const auto& [hq, hkv] : {std::pair{1, 1}, std::pair{12, 2}, std::pair{32, 32}}) {
        for (const int32_t seqs : {1, 3}) {
          for (const int32_t q : {17, 65, 100, 256, 1000, 4096}) {
            for (const int32_t kv : {q, q + 1, 4096, 5000, 8191, 8192, 32768, 262144}) {
              if (kv < q || (kv > 32768 && (q > 65 || hq > 12))) continue;
              for (const int32_t window : {0, 1001, 2048}) {
                for (const bool causal : {true, false}) {
                  const Fa2SplitGrid g{q,     kv,
                                       hq,    hkv,
                                       seqs,  d128 ? 64 : 32,
                                       sms * (d128 ? 2 : 1), sms,
                                       card_sms, window,
                                       causal};
                  for (const int32_t max_splits : {1, 3, kFa2MaxSplits}) {
                    const int32_t got = fa2_prefill_splits(g, max_splits);
                    const int32_t want = reference_splits(g, max_splits);
                    if (got != want) {
                      std::fprintf(stderr,
                                   "FAIL planner sms=%d card=%d d128=%d hq=%d seqs=%d q=%d kv=%d "
                                   "swa=%d causal=%d max=%d: %d, reference %d\n",
                                   sms, card_sms, d128, hq, seqs, q, kv, window, causal,
                                   max_splits, got, want);
                      std::exit(1);
                    }
                    ++cases;
                    split_cases += got > 1;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  std::printf("[PASS] fa2 split planner: %d grids, %d of them split\n", cases, split_cases);
}

// Short prompts: parts that save one KV tile do not pay for the combine pass, parts that save two do.
// The first grid has 48 keys, two tiles, the second 96, three. The others are head_dim 128: with 64
// query heads and a KV head each the grid waits for its keys, with 8 KV heads it splits. The last
// two wait for the keys of windows over 32 and over 16 KV heads.
static void test_planner_short_prompt() {
  CHECK(fa2_prefill_splits({32, 48, 24, 4, 1, 32, 72, 72, 72, 0, true}, kFa2MaxSplits) == 1);
  CHECK(fa2_prefill_splits({32, 96, 4, 1, 1, 32, 72, 72, 72, 0, true}, kFa2MaxSplits) == 3);
  CHECK(fa2_prefill_splits({64, 854, 64, 64, 1, 64, 144, 72, 72, 0, true}, kFa2MaxSplits) == 1);
  CHECK(fa2_prefill_splits({64, 854, 64, 8, 1, 64, 144, 72, 72, 0, true}, kFa2MaxSplits) == 2);
  CHECK(fa2_prefill_splits({109, 961, 32, 32, 1, 64, 144, 72, 72, 512, true}, kFa2MaxSplits) == 1);
  CHECK(fa2_prefill_splits({200, 1005, 16, 16, 1, 64, 144, 72, 72, 512, true}, kFa2MaxSplits) == 1);
  // 65 keys at head_dim 128 are two tiles, the second of one key.
  CHECK(fa2_prefill_splits({65, 65, 5, 1, 1, 64, 144, 72, 72, 0, true}, kFa2MaxSplits) == 1);
  // head_dim 128 with exactly both CTA slots of 36 SMs filled: main's count, though the estimate
  // would split.
  CHECK(fa2_prefill_splits({2262, 7360, 2, 1, 1, 64, 72, 36, 36, 0, true}, kFa2MaxSplits) == 1);
  std::printf("[PASS] fa2 split planner: short prompts\n");
}

// Host time of one plan, printed: it runs before every launch.
static void report_planner_time() {
  for (const int32_t q : {64, 4096}) {
    for (const int32_t kv : {4096, 262144}) {
      const Fa2SplitGrid g{q, kv, 12, 2, 1, 32, 72, 72, 72, 0, true};
      int32_t splits = 0;
      const auto from = std::chrono::steady_clock::now();
      for (int i = 0; i < 100; ++i) splits += fa2_prefill_splits(g, kFa2MaxSplits);
      const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - from;
      std::printf("planner q=%d kv=%d: %d splits, %.1f us per plan\n", q, kv, splits / 100,
                  took.count() / 100);
    }
  }
}

// ---- Launch ----------------------------------------------------------------

struct Case {
  int32_t dim, hq, hkv, q, kv, seqs, window;
  bool gate;
  int32_t ws_splits;  // the workspace holds exactly this many splits, 0: the maximum
  int32_t ws_short;   // bytes taken off that workspace
  int32_t sm_cap;     // exec SM cap set on the session's compute stream, 0: none
  int32_t part_sms;   // SMs of the partition stream the call runs on, 0: no partition
  int32_t rest_q;     // query tokens of every sequence but the first, 0: as the first
  int32_t rest_kv;    // keys of every sequence but the first, 0: as the first
};

static uint32_t next_random(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

static std::vector<__half> random_halves(std::size_t n, float amplitude, uint32_t seed) {
  std::vector<__half> out(n);
  uint32_t state = seed;
  for (auto& x : out) {
    x = __float2half(amplitude * (static_cast<float>(next_random(state) % 2001) / 1000.0f - 1.0f));
  }
  return out;
}

template <typename T>
static T* to_device(const std::vector<T>& host) {
  T* dev = nullptr;
  CHECK_CUDA(cudaMalloc(&dev, host.size() * sizeof(T)));
  CHECK_CUDA(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return dev;
}

static std::size_t lse_bytes(std::size_t rows, int32_t s) {
  return (s * rows * sizeof(float) + 255u) & ~std::size_t(255u);
}

static std::size_t part_bytes(std::size_t rows, int32_t dim, int32_t s) {
  return lse_bytes(rows, s) + s * rows * dim * sizeof(float);
}

static void run_case(OnecatSession sess, OnecatStream stream, int32_t device_sms, const Case& c) {
  // A cap applies to the compute stream of the session and leaves its plan alone; only a
  // partition takes SMs away from the plan.
  if (c.sm_cap > 0) {
    CHECK_OK(onecat_session_set_exec_sm_cap(sess, c.sm_cap));
    stream = onecat_session_compute_stream(sess);
  }
  int32_t sms = device_sms;
  OnecatSmPartition part = nullptr;
  if (c.part_sms > 0) {
    const OnecatStatus made = onecat_sm_partition_create(sess, c.part_sms, &part);
    if (made == ONECAT_ERR_UNSUPPORTED) {
      std::printf("[SKIP] fa2 on a partition of %d SMs: the card refuses it (%s)\n", c.part_sms,
                  onecat_last_error());
      return;
    }
    CHECK_OK(made);
    OnecatSmPartitionInfo info{};
    CHECK_OK(onecat_sm_partition_query(part, &info));
    CHECK(info.green_ctx_active);
    sms = info.granted_sms;
    stream = onecat_sm_partition_stream(part);
  }
  constexpr int32_t kPage = 16;
  const int32_t blocks = (c.kv + kPage - 1) / kPage;
  // The first sequence is the longest; q and kv of the case are the maxima of the call.
  std::vector<int32_t> seq_lens(c.seqs, c.rest_kv > 0 ? c.rest_kv : c.kv);
  std::vector<int32_t> starts(c.seqs + 1, 0);
  seq_lens[0] = c.kv;
  for (int32_t s = 0; s < c.seqs; ++s) {
    starts[s + 1] = starts[s] + (s > 0 && c.rest_q > 0 ? c.rest_q : c.q);
  }
  const std::size_t tokens = static_cast<std::size_t>(starts[c.seqs]);
  const std::size_t rows = tokens * c.hq;
  const std::size_t q_elems = rows * c.dim;
  const std::size_t kv_elems =
      static_cast<std::size_t>(c.seqs) * blocks * kPage * c.hkv * c.dim;
  // Keys large enough that the softmax is far from uniform: a wrong weight of a part shows.
  const auto q = random_halves(q_elems, 1.0f, 1u);
  const auto k = random_halves(kv_elems, 3.0f, 2u);
  const auto v = random_halves(kv_elems, 1.0f, 3u);
  const auto gate = random_halves(q_elems, 4.0f, 4u);
  std::vector<int32_t> block_table(static_cast<std::size_t>(c.seqs) * blocks);
  for (int32_t s = 0; s < c.seqs; ++s) {
    for (int32_t b = 0; b < blocks; ++b) block_table[s * blocks + b] = s * blocks + blocks - 1 - b;
  }

  // What the launcher is expected to do.
  int32_t max_splits = kFa2MaxSplits;
  std::size_t ws_bytes = part_bytes(rows, c.dim, kFa2MaxSplits);
  const std::size_t guard = 1u << 20;
  const std::size_t alloc = ws_bytes + guard;
  if (c.ws_splits > 0) ws_bytes = part_bytes(rows, c.dim, c.ws_splits) - c.ws_short;
  while (max_splits > 1 && part_bytes(rows, c.dim, max_splits) > ws_bytes) --max_splits;
  const bool d128 = c.dim == 128;
  const Fa2SplitGrid grid{c.q,    c.kv, c.hq, c.hkv, c.seqs, d128 ? 64 : 32,
                          sms * (d128 ? 2 : 1), sms,  device_sms, c.window, true};
  const int32_t splits = max_splits > 1 ? reference_splits(grid, max_splits) : 1;
  // A case with a cap or a partition tells the two SM counts apart. Without a schedule and below
  // 8192 keys neither count splits.
  if (c.sm_cap > 0 || (c.part_sms > 0 && (!by_waves(grid) || c.kv >= 8192))) {
    Fa2SplitGrid other = grid;
    if (by_waves(grid)) {
      other.card_sms = sms;  // the waves counted on the partition
    } else {
      other.sms = c.sm_cap > 0 ? c.sm_cap : device_sms;
      other.slots = other.sms * (d128 ? 2 : 1);
    }
    CHECK(reference_splits(other, max_splits) != splits);
  }

  __half* dq = to_device(q);
  __half* dk = to_device(k);
  __half* dv = to_device(v);
  __half* dg = to_device(gate);
  int32_t* dbt = to_device(block_table);
  int32_t* dsl = to_device(seq_lens);
  int32_t* dqsl = to_device(starts);
  __half* dout = nullptr;
  uint8_t* dws = nullptr;
  CHECK_CUDA(cudaMalloc(&dout, q_elems * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&dws, alloc));
  CHECK_CUDA(cudaMemset(dws, 0xff, alloc));

  OnecatPagedAttnDesc d{};
  d.q = dq;
  d.k_cache = dk;
  d.v_cache = dv;
  d.block_table = dbt;
  d.seq_lens = dsl;
  d.query_start_loc = dqsl;
  d.output = dout;
  d.workspace = dws;
  d.workspace_bytes = ws_bytes;
  d.num_seqs = c.seqs;
  d.num_tokens = static_cast<int32_t>(tokens);
  d.max_q_len = c.q;
  d.max_kv_len = c.kv;
  d.max_blocks_per_seq = blocks;
  d.num_q_heads = c.hq;
  d.num_kv_heads = c.hkv;
  d.head_dim = c.dim;
  d.block_size = kPage;
  d.sliding_window = c.window;
  d.softmax_scale = 1.0f / std::sqrt(static_cast<float>(c.dim));
  d.kv_codec = ONECAT_KV_FP16;
  d.is_causal = true;
  if (c.gate) {
    CHECK_OK(onecat_paged_attention_gated_fp16(sess, &d, dg, stream));
  } else {
    CHECK_OK(onecat_paged_attention(sess, &d, stream));
  }
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> out(q_elems);
  std::vector<uint8_t> ws(alloc);
  CHECK_CUDA(cudaMemcpy(out.data(), dout, q_elems * sizeof(__half), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(ws.data(), dws, alloc, cudaMemcpyDeviceToHost));

  // The workspace holds the partials of exactly `splits` parts: nothing at all without a split,
  // else the last bytes written are the last row of the last part.
  std::size_t written = alloc;
  while (written > 0 && ws[written - 1] == 0xff) --written;
  if (splits == 1) {
    CHECK(written == 0);
  } else {
    CHECK(written <= part_bytes(rows, c.dim, splits));
    CHECK(written > part_bytes(rows, c.dim, splits) - c.dim * sizeof(float));
  }

  double max_err = 0.0;
  // Rows of the first sequence, and the first and last of the others.
  const std::size_t probe_rows[] = {0, 1, static_cast<std::size_t>(c.q) / 2,
                                    static_cast<std::size_t>(c.q) - 1,
                                    std::min<std::size_t>(c.q, tokens - 1), tokens - 1};
  for (const std::size_t token : probe_rows) {
    int32_t seq = 0;
    while (static_cast<std::size_t>(starts[seq + 1]) <= token) ++seq;
    const int32_t pos = seq_lens[seq] - (starts[seq + 1] - static_cast<int32_t>(token));
    const int32_t first = c.window > 0 ? std::max(0, pos + 1 - c.window) : 0;
    for (const int32_t h : {0, c.hq / 2, c.hq - 1}) {
      const int32_t kv_head = h / (c.hq / c.hkv);
      auto key = [&](int32_t p) {
        const int32_t block = block_table[seq * blocks + p / kPage];
        return (static_cast<std::size_t>(block) * kPage + p % kPage) * c.hkv * c.dim +
               static_cast<std::size_t>(kv_head) * c.dim;
      };
      const std::size_t row = (token * c.hq + h) * c.dim;
      std::vector<double> score(pos - first + 1);
      double top = -1e300;
      for (int32_t p = first; p <= pos; ++p) {
        double dot = 0.0;
        for (int32_t x = 0; x < c.dim; ++x) {
          dot += static_cast<double>(__half2float(q[row + x])) * __half2float(k[key(p) + x]);
        }
        score[p - first] = dot * static_cast<double>(d.softmax_scale);
        top = std::max(top, score[p - first]);
      }
      double total = 0.0;
      for (double& s : score) {
        s = std::exp(s - top);
        total += s;
      }
      for (int32_t x = 0; x < c.dim; ++x) {
        double acc = 0.0;
        for (int32_t p = first; p <= pos; ++p) {
          acc += score[p - first] * __half2float(v[key(p) + x]);
        }
        acc /= total;
        if (c.gate) acc /= 1.0 + std::exp(-static_cast<double>(__half2float(gate[row + x])));
        max_err = std::max(max_err, std::fabs(__half2float(out[row + x]) - acc));
      }
    }
  }
  std::printf("[%s] fa2 D=%d Hq=%d Hkv=%d q=%d kv=%d seqs=%d rest=%d/%d window=%d gate=%d "
              "ws_splits=%d-%d sm_cap=%d part_sms=%d splits=%d max_err=%.5f\n",
              max_err <= 4e-3 ? "PASS" : "FAIL", c.dim, c.hq, c.hkv, c.q, c.kv, c.seqs, c.rest_q,
              c.rest_kv, c.window, c.gate, c.ws_splits, c.ws_short, c.sm_cap, c.part_sms, splits,
              max_err);
  CHECK(max_err <= 4e-3);

  if (c.sm_cap > 0) CHECK_OK(onecat_session_set_exec_sm_cap(sess, 0));
  onecat_sm_partition_destroy(part);

  for (void* p : {static_cast<void*>(dq), static_cast<void*>(dk), static_cast<void*>(dv),
                  static_cast<void*>(dg), static_cast<void*>(dbt), static_cast<void*>(dsl),
                  static_cast<void*>(dqsl), static_cast<void*>(dout), static_cast<void*>(dws)}) {
    CHECK_CUDA(cudaFree(p));
  }
}

int main() {
  test_planner_against_reference();
  test_planner_short_prompt();
  report_planner_time();
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  int sms = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const Case cases[] = {
      // dim hq hkv  q    kv  seqs window gate ws_splits ws_short sm_cap part_sms rest_q rest_kv
      {256, 12, 2, 64, 4096, 1, 0, false, 0, 0, 0, 0},
      {256, 12, 2, 4096, 4096, 1, 0, false, 0, 0, 0, 0},  // fills the card: no split
      {256, 8, 1, 40, 2048, 1, 0, true, 0, 0, 0, 0},
      {128, 8, 8, 64, 8192, 1, 0, false, 0, 0, 0, 0},
      {128, 32, 8, 100, 4096, 1, 0, true, 0, 0, 0, 0},
      {256, 4, 2, 64, 8192, 2, 0, false, 0, 0, 0, 0},
      {256, 12, 2, 64, 8192, 1, 4096, false, 0, 0, 0, 0},
      {256, 12, 2, 64, 4096, 1, 0, false, 2, 0, 0, 0},  // room for two parts exactly
      {256, 12, 2, 64, 4096, 1, 0, false, 2, 1, 0, 0},  // one byte less: one part
      {256, 12, 2, 64, 4096, 1, 0, false, 0, 0, 8, 0},  // a cap of 8 SMs: plans for all
      {256, 12, 2, 64, 4096, 1, 0, false, 0, 0, 0, 8},  // a partition of 8 SMs
      {128, 32, 8, 100, 8192, 4, 0, false, 0, 0, 0, 0},  // fills every slot: full waves
      // From 8192 keys the waves, also under a window.
      {128, 28, 4, 193, 12288, 1, 0, false, 0, 0, 0, 0},
      {256, 12, 2, 64, 8192, 1, 512, false, 0, 0, 0, 0},
      {128, 16, 4, 133, 15524, 1, 1024, true, 0, 0, 0, 44},
      // Sequences of unequal length: full waves on the longest.
      {256, 12, 2, 256, 4096, 5, 0, false, 0, 0, 0, 0, 0, 512},  // one part
      {256, 4, 2, 64, 8192, 2, 0, false, 0, 0, 0, 0, 40, 512},   // several parts
      {256, 4, 2, 64, 8192, 2, 0, false, 2, 0, 0, 0},            // room for two parts
      // Several sequences on a partition: the waves of the card.
      {256, 4, 2, 64, 8192, 2, 0, false, 0, 0, 0, 28},
      {256, 12, 2, 64, 8192, 3, 0, false, 0, 0, 0, 28},
      {256, 12, 2, 64, 4096, 3, 0, false, 0, 0, 0, 28},
      // head_dim 128 filling every slot of a partition: the waves of the card.
      {128, 32, 8, 100, 8192, 1, 0, false, 0, 0, 0, 28},
      {128, 16, 4, 320, 16384, 1, 0, false, 0, 0, 0, 28},
  };
  for (const Case& c : cases) run_case(sess, stream, sms, c);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("[ALL SM75 FA2 SPLIT TESTS PASSED]\n");
  return 0;
}

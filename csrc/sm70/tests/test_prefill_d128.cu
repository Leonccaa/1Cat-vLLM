// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Prefill attention at head_dim = 128: answers against FP64, and the split-KV kernel against
// the general one (reached by naming a longest query that is not the only one) in answers and in time.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "../kernels/attention/prefill_d128_plan.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                             \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (last_error='%s')\n", __FILE__,         \
                   __LINE__, (msg), onecat_last_error());                            \
      ++g_failures;                                                                  \
      return;                                                                        \
    }                                                                                \
  } while (0)
#define OK(call) CHECK((call) == ONECAT_OK, #call)

constexpr int32_t kD = 128;

struct Dev {
  OnecatSession sess;
  void* p = nullptr;
  Dev(OnecatSession s, size_t bytes) : sess(s) { onecat_vram_alloc(sess, std::max<size_t>(bytes, 256), &p); }
  ~Dev() { if (p != nullptr) onecat_vram_free(sess, p); }
  Dev(const Dev&) = delete;
  template <typename T>
  bool put(const std::vector<T>& h, OnecatStream st) {
    return p != nullptr && onecat_memcpy_h2d_async(p, h.data(), h.size() * sizeof(T), st) == ONECAT_OK &&
           onecat_stream_sync(st) == ONECAT_OK;
  }
};

double fp8(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
  return (b & 0x80) ? -v : v;
}

struct Case {
  int32_t q_len, kv_len, heads, kv_heads, block;
  OnecatKvCodec codec;
  float peak;  // multiplies the softmax scale: 1 is flat, 12 puts most weight on a few tokens
  int32_t window = 0;
  bool holes = false;  // every fifth KV block is missing from the table
};

struct Problem {
  Case c;
  std::vector<__half> q;
  std::vector<uint8_t> k, v;
  std::vector<float> ks, vs;
  std::vector<int32_t> table;

  explicit Problem(const Case& in) : c(in) {
    std::mt19937 rng(7 + c.q_len + 31 * c.kv_len + static_cast<int>(c.codec));
    std::uniform_real_distribution<float> f(-0.7f, 0.7f);
    q.resize(static_cast<size_t>(c.q_len) * c.heads * kD);
    for (auto& x : q) x = __float2half(f(rng));
    const int32_t blocks = (c.kv_len + c.block - 1) / c.block;
    std::vector<int32_t> perm(blocks + 3);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    table.assign(perm.begin(), perm.begin() + blocks);
    for (int32_t b = 2; c.holes && b < blocks; b += 5) table[b] = -1;
    const size_t slots = perm.size() * c.block * c.kv_heads;
    const bool half = c.codec == ONECAT_KV_FP16;
    k.resize(slots * kD * (half ? 2 : 1));
    v.resize(k.size());
    ks.resize(slots, 1.0f);
    vs.resize(slots, 1.0f);
    std::vector<__half> pool(8191);
    for (auto& x : pool) x = __float2half(f(rng));
    uint32_t s = 12345u;
    auto next = [&s] { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    auto fill = [&](std::vector<uint8_t>& b, std::vector<float>& sc) {
      for (size_t i = 0; i < slots * kD; ++i) {
        const uint32_t r = next();
        if (half) std::memcpy(&b[2 * i], &pool[r % pool.size()], 2);
        else if (c.codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) b[i] = static_cast<uint8_t>(static_cast<int>(r % 255u) - 127);
        else b[i] = static_cast<uint8_t>((r % 100u) | ((r >> 16 & 1u) << 7));
      }
      if (!half) for (auto& x : sc) x = 0.002f + 0.004f * static_cast<float>(next() % 1000u) / 1000.0f;
    };
    fill(k, ks);
    fill(v, vs);
  }
  double at(const std::vector<uint8_t>& b, const std::vector<float>& sc, size_t slot, int32_t d) const {
    const size_t i = slot * kD + d;
    if (c.codec == ONECAT_KV_FP16) {
      __half h;
      std::memcpy(&h, &b[2 * i], 2);
      return __half2float(h);
    }
    if (c.codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) return static_cast<int8_t>(b[i]) * static_cast<double>(sc[slot]);
    return fp8(b[i]) * static_cast<double>(sc[slot]);
  }
  float scale() const { return c.peak / std::sqrt(static_cast<float>(kD)); }
};

struct OnGpu {
  Dev q, k, v, ks, vs, table, lens, starts, out, ws;
  OnecatPagedAttnDesc d{};
  bool ok;
  OnGpu(OnecatSession s, OnecatStream st, const Problem& p, size_t ws_bytes)
      : q(s, p.q.size() * 2), k(s, p.k.size()), v(s, p.v.size()), ks(s, p.ks.size() * 4), vs(s, p.vs.size() * 4),
        table(s, p.table.size() * 4), lens(s, 4), starts(s, 8), out(s, p.q.size() * 2), ws(s, ws_bytes) {
    ok = q.put(p.q, st) && k.put(p.k, st) && v.put(p.v, st) && ks.put(p.ks, st) && vs.put(p.vs, st) &&
         table.put(p.table, st) && lens.put(std::vector<int32_t>{p.c.kv_len}, st) &&
         starts.put(std::vector<int32_t>{0, p.c.q_len}, st) && out.p != nullptr;
    const bool half = p.c.codec == ONECAT_KV_FP16;
    d.q = q.p; d.k_cache = k.p; d.v_cache = v.p;
    d.k_scales = half ? nullptr : ks.p;
    d.v_scales = half ? nullptr : vs.p;
    d.block_table = static_cast<int32_t*>(table.p);
    d.seq_lens = static_cast<int32_t*>(lens.p);
    d.query_start_loc = static_cast<int32_t*>(starts.p);
    d.output = out.p;
    d.workspace = ws_bytes ? ws.p : nullptr;
    d.workspace_bytes = ws_bytes;
    d.num_seqs = 1; d.num_tokens = p.c.q_len; d.max_q_len = p.c.q_len; d.max_kv_len = p.c.kv_len;
    d.max_blocks_per_seq = static_cast<int32_t>(p.table.size());
    d.num_q_heads = p.c.heads; d.num_kv_heads = p.c.kv_heads; d.head_dim = kD; d.block_size = p.c.block;
    d.softmax_scale = p.scale(); d.kv_codec = p.c.codec; d.is_causal = true;
    d.sliding_window = p.c.window;
  }
};

void run(OnecatSession s, OnecatStream st, OnGpu& g, bool general, int iters, std::vector<__half>* out, double* ms,
         bool gated = false) {
  g.d.max_q_len = g.d.num_tokens + (general ? 1 : 0);
  auto launch = [&] {
    return gated ? onecat_paged_attention_gated_fp16(s, &g.d, g.q.p, st) : onecat_paged_attention(s, &g.d, st);
  };
  OK(launch());
  if (iters > 0) {
    OnecatEvent a = nullptr, b = nullptr;
    OK(onecat_event_create(s, true, &a));
    OK(onecat_event_create(s, true, &b));
    OK(onecat_event_record(a, st));
    for (int i = 0; i < iters; ++i) OK(launch());
    OK(onecat_event_record(b, st));
    OK(onecat_event_sync(b));
    float us = 0.0f;
    OK(onecat_event_elapsed_us(a, b, &us));
    *ms = us / iters * 1e-3;
    onecat_event_destroy(a);
    onecat_event_destroy(b);
  }
  out->resize(static_cast<size_t>(g.d.num_tokens) * g.d.num_q_heads * kD);
  OK(onecat_memcpy_d2h_async(out->data(), g.out.p, out->size() * 2, st));
  OK(onecat_stream_sync(st));
}

const char* name(OnecatKvCodec c) {
  return c == ONECAT_KV_FP16 ? "fp16" : c == ONECAT_KV_INT8_PER_TOKEN_HEAD ? "int8" : "fp8";
}

void exact(OnecatSession s, OnecatStream st, const Case& c, size_t ws_bytes, bool long_kv = false) {
  const Problem p(c);
  OnGpu g(s, st, p, ws_bytes);
  CHECK(g.ok && (!ws_bytes || g.ws.p), "upload or workspace allocation");
  std::vector<__half> got;
  double ms = 0.0;
  run(s, st, g, false, 0, &got, &ms, long_kv);
  CHECK(!got.empty(), "no output");
  std::vector<int32_t> rows;
  if (long_kv) {
    if (c.q_len == 4096) {
      rows = {0, 3199, 3200, 3840, 4095};
    } else {
      const int32_t mid = c.q_len / 2;
      rows = {0, mid - 1, mid, c.q_len - 8, c.q_len - 1};
    }
  } else {
    for (int32_t r = 0; r < c.q_len; r += std::max(1, c.q_len / 24)) rows.push_back(r);
    for (int32_t r : {1, 15, 16, 17, 31, 32, c.q_len - 2, c.q_len - 1}) if (r >= 0 && r < c.q_len) rows.push_back(r);
  }
  std::vector<double> head_worst(c.heads, 0.0);
  const int32_t gqa = c.heads / c.kv_heads;
  // One thread a head: the FP64 reference is most of this test's time.
  auto check_head = [&](int32_t h) {
    double worst = 0.0;
    for (int32_t r : rows) {
      const int32_t hi = c.kv_len - c.q_len + r + 1;
      const int32_t lo = c.window > 0 ? std::max(0, hi - c.window) : 0;
      const size_t at = (static_cast<size_t>(r) * c.heads + h) * kD;
      std::vector<double> w(hi);
      std::vector<size_t> slot(hi);
      double m = -std::numeric_limits<double>::infinity(), sum = 0.0;
      for (int32_t t = lo; t < hi; ++t) {
        if (p.table[t / c.block] < 0) {  // no KV there: no weight
          w[t] = -std::numeric_limits<double>::infinity();
          continue;
        }
        slot[t] = (static_cast<size_t>(p.table[t / c.block]) * c.block + t % c.block) * c.kv_heads + h / gqa;
        double dot = 0.0;
        for (int32_t d = 0; d < kD; ++d) dot += __half2float(p.q[at + d]) * p.at(p.k, p.ks, slot[t], d);
        w[t] = dot * p.scale();
        m = std::max(m, w[t]);
      }
      for (int32_t t = lo; t < hi; ++t) sum += w[t] = std::exp(w[t] - m);
      std::vector<double> o(kD, 0.0);
      for (int32_t t = lo; t < hi; ++t)
        for (int32_t d = 0; d < kD; ++d) o[d] += w[t] / sum * p.at(p.v, p.vs, slot[t], d);
      for (int32_t d = 0; d < kD; ++d) {
        const double ref = long_kv ? o[d] / (1.0 + std::exp(-double(__half2float(p.q[at + d])))) : o[d];
        const double e = std::abs(ref - __half2float(got[at + d]));
        worst = std::isfinite(e) ? std::max(worst, e) : 1e9;
      }
    }
    head_worst[h] = worst;
  };
  std::vector<std::thread> threads;
  for (int32_t h = 0; h < c.heads; ++h) {
    if (!long_kv || h == 0 || h == 7 || h == 15) threads.emplace_back(check_head, h);
  }
  for (auto& t : threads) t.join();
  const double worst = *std::max_element(head_worst.begin(), head_worst.end());
  std::printf("  exact %-4s q=%-5d kv=%-6d heads=%d/%d block=%-2d window=%-4d peak=%-4.0f ws=%-3zuM%s max_err=%.2e\n", name(c.codec),
              c.q_len, c.kv_len, c.heads, c.kv_heads, c.block, c.window, c.peak, ws_bytes >> 20,
              c.holes ? " holes" : "", worst);
  CHECK(worst < 2e-3, "wrong answer");
}

void speed(OnecatSession s, OnecatStream st, const Case& c, size_t ws_bytes, double want) {
  const Problem p(c);
  OnGpu g(s, st, p, ws_bytes);
  CHECK(g.ok, "upload");
  std::vector<__half> a, b;
  double was = 0.0, now = 0.0;
  run(s, st, g, true, 3, &a, &was);
  run(s, st, g, false, 5, &b, &now);
  CHECK(a.size() == b.size() && !a.empty(), "no output");
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double e = std::abs(__half2float(a[i]) - __half2float(b[i]));
    worst = std::isfinite(e) ? std::max(worst, e) : 1e9;
  }
  const double seen = c.window > 0 ? c.window : c.kv_len - 0.5 * c.q_len;
  const double flop = 4.0 * c.heads * kD * c.q_len * seen;
  std::printf("  speed %-4s q=%-5d kv=%-6d window=%-4d general %8.3f ms (%5.1f TF)  split %8.3f ms (%5.1f TF)  x%.2f  diff %.1e\n",
              name(c.codec), c.q_len, c.kv_len, c.window, was, flop / was * 1e-9, now, flop / now * 1e-9, was / now, worst);
  CHECK(worst < 2e-3, "the two kernels disagree");
  CHECK(was >= want * now, "not faster than the general kernel by the wanted factor");
}

}  // namespace

// Model different stream SM budgets without requiring several GPUs.
using onecat::paged_attn_detail::dense_splits;
static_assert(dense_splits(224, 80, 65536, 40) == 1);
static_assert(dense_splits(224, 80, 131071, 40) == 1);
static_assert(dense_splits(224, 80, 131072, 5) == 5);
static_assert(dense_splits(224, 80, 131072, 4) == 1);
static_assert(dense_splits(224, 64, 131072, 40) == 2);
static_assert(dense_splits(224, 56, 131072, 40) == 1);
static_assert(dense_splits(288, 80, 65536, 3) == 3);
static_assert(dense_splits(512, 80, 65535, 40) == 1);
static_assert(dense_splits(512, 80, 65536, 2) == 2);
static_assert(dense_splits(512, 80, 262144, 5) == 5);
static_assert(dense_splits(256, 96, 196608, 3) == 3);
static_assert(dense_splits(256, 96, 196608, 0) == 1);

// Without arguments run exact, int8 and fp16. The longkv checks are opt-in.
int main(int argc, char** argv) {
  const char* only = argc > 1 ? argv[1] : "";
  const auto part = [only](const char* n) { return only[0] == 0 || std::strcmp(only, n) == 0; };
  OnecatSession s = nullptr;
  if (onecat_session_create(0, &s) != ONECAT_OK) {
    std::fprintf(stderr, "session: %s\n", onecat_last_error());
    return 2;
  }
  OnecatStream st = onecat_session_compute_stream(s);
  constexpr size_t kWs = 32u << 20;
  constexpr auto F = ONECAT_KV_FP16;
  constexpr auto I = ONECAT_KV_INT8_PER_TOKEN_HEAD;
  constexpr auto E = ONECAT_KV_FP8_E4M3;
  if (std::strcmp(only, "longkv") == 0) {
    // Sample gated prefill at both transitions, including one byte short of each full split.
    constexpr size_t row_bytes = 16 * (kD + 2) * sizeof(float);
    for (int kv : {65535, 65536, 65537, 131071, 131072, 131073, 262144}) {
      const Case c{4096, kv, 16, 1, 16, I, 3.87f};
      const size_t bytes = (kv >= 131072 ? 5 : 2) * c.q_len * row_bytes;
      exact(s, st, c, bytes, true);
      if (kv == 65536 || kv == 131072) exact(s, st, c, bytes - 1, true);
    }
    const auto check_workspace = [&](int q, int kv, int splits) {
      const Case c{q, kv, 16, 1, 16, I, 3.87f};
      const size_t bytes = splits * q * row_bytes;
      exact(s, st, c, bytes, true);
      exact(s, st, c, bytes - 1, true);
    };
    check_workspace(1792, 65536, 2);
    check_workspace(1792, 131072, 6);
    check_workspace(2304, 65536, 3);
    check_workspace(2304, 131072, 10);
    check_workspace(1792, 131072, 5);
    check_workspace(2304, 131072, 5);
    check_workspace(2048, 196608, 5);
    exact(s, st, {2049, 65536, 16, 1, 16, I, 3.87f}, 0, true);
  }
  for (auto codec : {F, I, E}) {
    if (!part("exact")) continue;
    for (float peak : {1.0f, 12.0f}) {
      exact(s, st, {9, 600, 8, 1, 16, codec, peak}, kWs);
      exact(s, st, {33, 1000, 8, 2, 16, codec, peak}, kWs);
      exact(s, st, {200, 200, 8, 1, 64, codec, peak}, kWs);
      exact(s, st, {513, 4700, 8, 1, 16, codec, peak}, kWs);
      exact(s, st, {513, 4700, 8, 1, 16, codec, peak}, 0);
      exact(s, st, {1100, 8192, 4, 4, 32, codec, peak}, kWs);
      exact(s, st, {900, 5000, 8, 1, 16, codec, peak, 300}, kWs);
      exact(s, st, {40, 700, 8, 2, 16, codec, peak, 2048}, kWs);
      exact(s, st, {2500, 2600, 8, 1, 16, codec, peak, 512}, kWs);
      // First rows unsplit in full waves, the rest split; then without a workspace to split in.
      exact(s, st, {1500, 6000, 8, 1, 16, codec, peak}, kWs);
      exact(s, st, {2100, 9001, 8, 2, 16, codec, peak}, kWs);
      exact(s, st, {1500, 6000, 8, 1, 16, codec, peak}, 0);
      exact(s, st, {513, 4700, 8, 1, 16, codec, peak, 0, true}, kWs);
      exact(s, st, {900, 5000, 8, 2, 16, codec, peak, 300, true}, kWs);
      // A few rows behind a long window: split, though each tile sees other
      // keys.
      exact(s, st, {55, 4700, 8, 1, 16, codec, peak, 2048}, kWs);
      exact(s, st, {9, 3001, 8, 1, 16, codec, peak, 300}, kWs);
      exact(s, st, {250, 9001, 8, 2, 16, codec, peak, 2048}, kWs);
      exact(s, st, {250, 2100, 8, 1, 16, codec, peak, 2048}, kWs);
      exact(s, st, {480, 6000, 8, 1, 32, codec, peak, 1000, true}, kWs);
      exact(s, st, {55, 4700, 8, 1, 16, codec, peak, 2048}, 0);
    }
  }
  for (auto codec : {I, F}) {
    if (!part(name(codec))) continue;
    // The general FP16 path is the much faster paged_attn_prefill_d128_v5.cuh.
    const bool half = codec == F;
    speed(s, st, {4096, 4096, 8, 1, 16, codec, 4.0f}, kWs, half ? 0.9 : 2.1);
    speed(s, st, {4096, 32768, 8, 1, 16, codec, 4.0f}, kWs, half ? 1.1 : 2.7);
    speed(s, st, {4096, 131072, 8, 1, 16, codec, 4.0f}, kWs, half ? 1.1 : 2.7);
    speed(s, st, {512, 16384, 8, 1, 16, codec, 4.0f}, kWs, half ? 1.5 : 2.0);
    speed(s, st, {512, 65536, 8, 1, 16, codec, 4.0f}, kWs, 2.0);
    speed(s, st, {512, 282000, 8, 1, 16, codec, 4.0f}, kWs, 2.0);
    speed(s, st, {64, 131072, 8, 1, 16, codec, 4.0f}, kWs, 2.0);
    speed(s, st, {20, 131072, 8, 1, 16, codec, 4.0f}, kWs, 2.0);
    speed(s, st, {4096, 32768, 8, 1, 16, codec, 4.0f, 2048}, kWs, half ? 0.9 : 1.5);
    speed(s, st, {512, 32768, 8, 1, 16, codec, 4.0f, 2048}, kWs,
          half ? 1.2 : 2.1);
    speed(s, st, {250, 32768, 8, 1, 16, codec, 4.0f, 2048}, kWs,
          half ? 2.0 : 3.0);
    speed(s, st, {55, 32768, 8, 1, 16, codec, 4.0f, 2048}, kWs, 4.0);
  }
  onecat_session_destroy(s);
  std::printf(g_failures ? "FAILED: %d\n" : "all passed\n", g_failures);
  return g_failures ? 1 : 0;
}

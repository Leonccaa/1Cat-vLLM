// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The v37 head_dim 256 paged prefill against FP64, for each of its KV codecs. Every case must be
// taken by that path, the public entry must return the same bytes, and nothing may be written
// past the output or the workspace. Cache slots that hold no key of the sequence carry large
// V values, so that a key read past the length or from a wrong page shows in the answer.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "runtime/internal.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace onecat::paged_attn_detail {
OnecatStatus try_launch_v37_prefill_d256(const OnecatPagedAttnDesc* desc, cudaStream_t cu_stream,
                                         bool& ran_v37);
}  // namespace onecat::paged_attn_detail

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

constexpr int32_t kD = 256;
constexpr size_t kGuard = 4096;
constexpr uint8_t kGuardByte = 0xA5;
constexpr float kForeign = 50.0f;  // magnitude of V where the sequence has no key

struct Case {
  const char* name;
  int32_t q_len, kv_len, heads, kv_heads, page;
  bool causal = true;
  float peak = 1.0f;      // multiplies the softmax scale: 12 puts the weight on a few keys
  size_t ws_bytes = size_t{100} << 20;
  size_t q_shift = 0;     // bytes the query is moved off its 16-byte boundary
  int32_t max_kv = 0;     // max_kv_len of the call where it exceeds the sequence length
};

struct Codec {
  OnecatKvCodec id;
  const char* name;
  size_t row_bytes;
};
constexpr Codec kCodecs[] = {{ONECAT_KV_FP16, "fp16", 512},
                             {ONECAT_KV_INT8_PER_TOKEN_HEAD, "int8", 256},
                             {ONECAT_KV_FP8_E4M3, "fp8", 256},
                             {ONECAT_KV_TQ4_NC, "tq4", 128}};

double e4m3_value(uint8_t b) {
  const int exp = (b >> 3) & 15, frac = b & 7;
  const double m = exp == 0 ? std::ldexp(frac, -9) : std::ldexp(8 + frac, exp - 10);
  return (b & 0x80) ? -m : m;
}

// The centroids of the TQ4 codec, as its FP16 table holds them.
double tq4_value(uint32_t code) {
  constexpr uint16_t kHalf[8] = {0x301c, 0x3636, 0x3941, 0x3b8a, 0x3d06, 0x3e79, 0x4023, 0x4177};
  const uint32_t mag = code >= 8 ? code - 8 : 7 - code;
  const double v = std::ldexp(1024 + (kHalf[mag] & 1023), ((kHalf[mag] >> 10) & 31) - 25);
  return code >= 8 ? v : -v;
}

void hadamard8(double* x) {
  for (int step = 1; step < 8; step *= 2)
    for (int i = 0; i < 8; ++i)
      if ((i & step) == 0) {
        const double a = x[i], b = x[i + step];
        x[i] = a + b;
        x[i + step] = a - b;
      }
  for (int i = 0; i < 8; ++i) x[i] /= std::sqrt(8.0);
}

// One side of the cache: storage bytes, per-slot scales and the decoded values (TQ4: in the
// codec's rotated basis).
struct Side {
  std::vector<uint8_t> bytes;
  std::vector<float> scales, values;
};

struct Problem {
  const Case& c;
  const Codec& codec;
  int32_t pages_per_seq, slots;
  std::vector<int32_t> table;
  std::vector<__half> q;
  Side k, v;

  Problem(const Case& in, const Codec& cd) : c(in), codec(cd) {
    pages_per_seq = (c.kv_len + c.page - 1) / c.page;
    const int32_t pages = pages_per_seq + 3;
    slots = pages * c.page * c.kv_heads;
    std::mt19937 rng(17 + c.q_len + 31 * c.kv_len + c.heads);
    std::vector<int32_t> perm(pages);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    table.assign(perm.begin(), perm.begin() + pages_per_seq);
    // A table sized for max_kv_len goes on with pages that hold no key of the sequence.
    while (table.size() * c.page < static_cast<size_t>(c.max_kv))
      table.push_back(perm[pages_per_seq + table.size() % 3]);
    std::vector<char> live(static_cast<size_t>(pages) * c.page, 0);
    for (int32_t t = 0; t < c.kv_len; ++t)
      live[static_cast<size_t>(table[t / c.page]) * c.page + t % c.page] = 1;
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    q.resize(static_cast<size_t>(c.q_len) * c.heads * kD);
    for (auto& x : q) x = __float2half(dist(rng));
    fill(k, live, rng, 1.0f);
    fill(v, live, rng, kForeign);
  }

  void fill(Side& side, const std::vector<char>& live, std::mt19937& rng, float foreign) const {
    side.bytes.resize(static_cast<size_t>(slots) * codec.row_bytes);
    side.values.resize(static_cast<size_t>(slots) * kD);
    side.scales.resize(slots);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f), jitter(0.5f, 1.0f);
    for (int32_t s = 0; s < slots; ++s) {
      const float gain = live[s / c.kv_heads] ? 1.0f : foreign;
      uint8_t* row = side.bytes.data() + static_cast<size_t>(s) * codec.row_bytes;
      float* out = side.values.data() + static_cast<size_t>(s) * kD;
      if (codec.id == ONECAT_KV_FP16) {
        side.scales[s] = 0.0f;
        for (int d = 0; d < kD; ++d) {
          const __half h = __float2half(dist(rng) * gain);
          reinterpret_cast<__half*>(row)[d] = h;
          out[d] = __half2float(h);
        }
        continue;
      }
      const float unit = codec.id == ONECAT_KV_INT8_PER_TOKEN_HEAD ? 0.7f / 127.0f
                         : codec.id == ONECAT_KV_FP8_E4M3          ? 0.7f / 480.0f
                                                                   : 0.3f;
      const float scale = unit * jitter(rng) * gain;
      side.scales[s] = scale;
      for (size_t b = 0; b < codec.row_bytes; ++b) row[b] = static_cast<uint8_t>(rng());
      for (int d = 0; d < kD; ++d) {
        double x;
        if (codec.id == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
          x = static_cast<int8_t>(row[d]);
        } else if (codec.id == ONECAT_KV_FP8_E4M3) {
          if ((row[d] & 0x7f) == 0x7f) row[d] ^= 1;  // NaN is not a cache value
          x = e4m3_value(row[d]);
        } else {
          x = tq4_value((row[d / 2] >> (4 * (d & 1))) & 15);
        }
        out[d] = static_cast<float>(x * scale);
      }
    }
  }

  float scale() const { return c.peak / std::sqrt(static_cast<float>(kD)); }

  void reference(int32_t tok, int32_t head, double* out) const {
    const bool rotated = codec.id == ONECAT_KV_TQ4_NC;
    const int32_t hi = c.causal ? c.kv_len - c.q_len + tok + 1 : c.kv_len;
    const int32_t kv_head = head / (c.heads / c.kv_heads);
    double qd[kD];
    for (int d = 0; d < kD; ++d)
      qd[d] = __half2float(q[(static_cast<size_t>(tok) * c.heads + head) * kD + d]);
    if (rotated)
      for (int d = 0; d < kD; d += 8) hadamard8(qd + d);
    std::vector<double> score(hi);
    auto slot = [&](int32_t t) {
      return ((static_cast<size_t>(table[t / c.page]) * c.page + t % c.page) * c.kv_heads +
              kv_head) * kD;
    };
    double m = -std::numeric_limits<double>::infinity();
    for (int32_t t = 0; t < hi; ++t) {
      const float* kr = k.values.data() + slot(t);
      double dot = 0.0;
      for (int d = 0; d < kD; ++d) dot += qd[d] * kr[d];
      score[t] = dot * scale();
      m = std::max(m, score[t]);
    }
    std::fill(out, out + kD, 0.0);
    double sum = 0.0;
    for (int32_t t = 0; t < hi; ++t) {
      const double w = std::exp(score[t] - m);
      const float* vr = v.values.data() + slot(t);
      sum += w;
      for (int d = 0; d < kD; ++d) out[d] += w * vr[d];
    }
    for (int d = 0; d < kD; ++d) out[d] /= sum;
    if (rotated)
      for (int d = 0; d < kD; d += 8) hadamard8(out + d);
  }
};

struct Dev {
  OnecatSession sess;
  void* p = nullptr;
  Dev(OnecatSession s, size_t bytes) : sess(s) {
    onecat_vram_alloc(sess, std::max<size_t>(bytes, 256), &p);
  }
  ~Dev() {
    if (p != nullptr) onecat_vram_free(sess, p);
  }
  Dev(const Dev&) = delete;
  template <typename T>
  bool put(const std::vector<T>& h, OnecatStream st, size_t at = 0) {
    return p != nullptr &&
           onecat_memcpy_h2d_async(static_cast<uint8_t*>(p) + at, h.data(), h.size() * sizeof(T),
                                   st) == ONECAT_OK &&
           onecat_stream_sync(st) == ONECAT_OK;
  }
};

// Largest |answer - FP64| over the tokens at tile borders and ends and an even spread between.
double worst_error(const Problem& p, const std::vector<__half>& got) {
  const Case& c = p.c;
  const int32_t gqa = c.heads / c.kv_heads;
  const int32_t step = std::max<int32_t>(
      1, static_cast<int32_t>(static_cast<int64_t>(c.q_len) * c.heads * c.kv_len / 20'000'000));
  std::vector<std::pair<int32_t, int32_t>> rows;
  for (int32_t i = 0; i < c.q_len; ++i) {
    const int32_t in_tile = (i * gqa) % 128;
    const bool border = i < 2 || i >= c.q_len - 2 || in_tile < gqa || in_tile >= 128 - gqa;
    if (i % step == 0 || (border && (step < 64 || i < 2 || i >= c.q_len - 2)))
      for (int32_t h = 0; h < c.heads; ++h) rows.push_back({i, h});
  }
  const size_t workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<double> worst(workers, 0.0);
  std::vector<std::thread> pool;
  for (size_t w = 0; w < workers; ++w)
    pool.emplace_back([&, w] {
      double ref[kD];
      for (size_t r = w; r < rows.size(); r += workers) {
        p.reference(rows[r].first, rows[r].second, ref);
        const size_t at = (static_cast<size_t>(rows[r].first) * c.heads + rows[r].second) * kD;
        for (int d = 0; d < kD; ++d) {
          const double e = std::abs(__half2float(got[at + d]) - ref[d]);
          if (!(e <= worst[w])) worst[w] = std::isnan(e) ? 1e30 : e;
        }
      }
    });
  for (auto& t : pool) t.join();
  return *std::max_element(worst.begin(), worst.end());
}

void run_case(OnecatSession sess, OnecatStream st, const Case& c, const Codec& codec) {
  const Problem p(c, codec);
  const size_t out_bytes = p.q.size() * sizeof(__half);
  Dev q(sess, out_bytes + 16), k(sess, p.k.bytes.size()), v(sess, p.v.bytes.size()),
      ks(sess, p.k.scales.size() * 4), vs(sess, p.v.scales.size() * 4),
      table(sess, p.table.size() * 4), lens(sess, 4), starts(sess, 8),
      out(sess, out_bytes + kGuard), ws(sess, c.ws_bytes + kGuard);
  const std::vector<uint8_t> guard(kGuard, kGuardByte);
  CHECK(q.put(p.q, st, c.q_shift) && k.put(p.k.bytes, st) && v.put(p.v.bytes, st) &&
            ks.put(p.k.scales, st) && vs.put(p.v.scales, st) && table.put(p.table, st) &&
            lens.put(std::vector<int32_t>{c.kv_len}, st) &&
            starts.put(std::vector<int32_t>{0, c.q_len}, st) && out.p != nullptr && ws.p != nullptr,
        "upload");

  OnecatPagedAttnDesc d{};
  d.q = static_cast<uint8_t*>(q.p) + c.q_shift;
  d.k_cache = k.p;
  d.v_cache = v.p;
  d.k_scales = ks.p;
  d.v_scales = vs.p;
  d.block_table = static_cast<int32_t*>(table.p);
  d.seq_lens = static_cast<int32_t*>(lens.p);
  d.query_start_loc = static_cast<int32_t*>(starts.p);
  d.output = out.p;
  d.workspace = ws.p;
  d.workspace_bytes = c.ws_bytes;
  d.num_seqs = 1;
  d.num_tokens = c.q_len;
  d.max_q_len = c.q_len;
  d.max_kv_len = std::max(c.kv_len, c.max_kv);
  d.max_blocks_per_seq = static_cast<int32_t>(p.table.size());
  d.num_q_heads = c.heads;
  d.num_kv_heads = c.kv_heads;
  d.head_dim = kD;
  d.block_size = c.page;
  d.softmax_scale = p.scale();
  d.kv_codec = codec.id;
  d.is_causal = c.causal;

  enum class Route { kPath, kEntry, kGraph };
  // The output is poisoned first, so that a run that writes nothing cannot pass on the bytes of
  // the run before.
  const std::vector<uint8_t> poisoned(out_bytes + kGuard, kGuardByte);
  // The workspace holds infinities, so that a partial the kernel should have written but did not
  // cannot pass as an empty one.
  const std::vector<float> stale(c.ws_bytes / sizeof(float),
                                 std::numeric_limits<float>::infinity());
  auto run = [&](Route route, std::vector<__half>& got) {
    if (!out.put(poisoned, st) || !ws.put(stale, st) || !ws.put(guard, st, c.ws_bytes))
      return false;
    if (route == Route::kEntry) {
      if (onecat_paged_attention(sess, &d, st) != ONECAT_OK) return false;
    } else if (route == Route::kGraph) {
      // Recorded into a CUDA graph and replayed: the capture itself runs nothing.
      OnecatGraphCache graphs = nullptr;
      if (onecat_graph_cache_create(sess, &graphs) != ONECAT_OK) return false;
      const bool replayed = onecat_graph_begin_capture(graphs, st) == ONECAT_OK &&
                            onecat_paged_attention(sess, &d, st) == ONECAT_OK &&
                            onecat_graph_end_capture(graphs, 0, st) == ONECAT_OK &&
                            onecat_graph_launch(graphs, 0, st) == ONECAT_OK &&
                            onecat_stream_sync(st) == ONECAT_OK;
      onecat_graph_cache_destroy(graphs);
      if (!replayed) return false;
    } else {
      bool ran = false;
      if (onecat::paged_attn_detail::try_launch_v37_prefill_d256(
              &d, onecat::detail::unwrap_stream(st), ran) != ONECAT_OK || !ran)
        return false;
    }
    got.resize(out_bytes / 2);
    std::vector<uint8_t> tail(2 * kGuard);
    if (onecat_memcpy_d2h_async(got.data(), out.p, out_bytes, st) != ONECAT_OK ||
        onecat_memcpy_d2h_async(tail.data(), static_cast<uint8_t*>(out.p) + out_bytes, kGuard,
                                st) != ONECAT_OK ||
        onecat_memcpy_d2h_async(tail.data() + kGuard, static_cast<uint8_t*>(ws.p) + c.ws_bytes,
                                kGuard, st) != ONECAT_OK ||
        onecat_stream_sync(st) != ONECAT_OK)
      return false;
    return std::all_of(tail.begin(), tail.end(), [](uint8_t b) { return b == kGuardByte; });
  };
  std::vector<__half> direct, entry, graph;
  const auto same = [](const std::vector<__half>& a, const std::vector<__half>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), [](__half x, __half y) {
      return __half_as_ushort(x) == __half_as_ushort(y);
    });
  };
  CHECK(run(Route::kPath, direct),
        "v37 did not take the case, or wrote past the output or workspace");
  CHECK(run(Route::kEntry, entry), "public entry");
  CHECK(same(direct, entry), "the public entry did not run the v37 path");
  CHECK(run(Route::kGraph, graph), "public entry in a CUDA graph");
  CHECK(same(direct, graph), "the replayed CUDA graph returned other bytes");
  const double worst = worst_error(p, direct);
  const double limit = 2e-3;
  std::printf("  %-34s %-4s max_err=%.3e %s\n", c.name, codec.name, worst,
              worst <= limit ? "ok" : "FAIL");
  CHECK(worst <= limit, "error against FP64");
}

}  // namespace

int main() {
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_prefill_d256_v37.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "session: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  constexpr size_t kMiB = size_t{1} << 20;
  const std::vector<Case> cases = {
      {"12:2 q=64 kv=2048 page=16", 64, 2048, 12, 2, 16},
      {"12:2 q=512 kv=512 whole prompt", 512, 512, 12, 2, 16},
      {"8:1 q=512 kv=512 not causal", 512, 512, 8, 1, 16, false},
      {"8:1 q=65 kv=2049 page=32", 65, 2049, 8, 1, 32},
      {"8:1 q=300 kv=3001 peaked", 300, 3001, 8, 1, 16, true, 12.0f},
      {"8:1 q=300 kv=3001 peaked full", 300, 3001, 8, 1, 16, false, 12.0f},
      {"4:4 q=257 kv=545 page=128", 257, 545, 4, 4, 128},
      {"10:2 q=171 kv=1111 page=1", 171, 1111, 10, 2, 1},
      {"1:1 q=1024 kv=1100 q off 16 B", 1024, 1100, 1, 1, 64, true, 1.0f, 100 * kMiB, 2},
      {"1:1 q=1024 kv=1100 q in place", 1024, 1100, 1, 1, 64},
      {"12:2 q=64 kv=20000 8 splits", 64, 20000, 12, 2, 16},
      {"12:2 q=64 kv=20000 1 split", 64, 20000, 12, 2, 16, true, 1.0f, 800 * 1024},
      {"12:2 q=2000 kv=4200", 2000, 4200, 12, 2, 16},
      // 158 KV tiles, which none of 8, 5 and 3 splits divides (the workspace sets the latter
      // two), and weights on few keys, so that tiles no split takes show in the answer.
      {"12:2 q=64 kv=20224 peaked 8 spl", 64, 20224, 12, 2, 16, true, 12.0f},
      {"12:2 q=64 kv=20224 peaked 5 spl", 64, 20224, 12, 2, 16, true, 12.0f, 2200 * 1024},
      {"12:2 q=64 kv=20224 peaked 3 spl", 64, 20224, 12, 2, 16, true, 12.0f, 1400 * 1024},
      // Causal grids in which the last split holds no key of the early row blocks, on 72 and
      // on 80 SMs.
      {"1:1 q=2048 kv=2048 empty splits", 2048, 2048, 1, 1, 16},
      {"2:1 q=3000 kv=3000 empty splits", 3000, 3000, 2, 1, 16},
      // The grid of a running engine: max_kv_len is the largest length of its graph.
      {"2:2 q=300 kv=1000 max_kv=20000", 300, 1000, 2, 2, 16, true, 1.0f, 100 * kMiB, 0, 20000},
  };
  int runs = 0;
  for (const Codec& codec : kCodecs)
    for (const Case& c : cases) {
      run_case(sess, st, c, codec);
      ++runs;
    }
  onecat_session_destroy(sess);
  if (g_failures == 0) {
    std::printf("ALL PASSED (%d runs)\n", runs);
  } else {
    std::printf("FAILURES: %d of %d\n", g_failures, runs);
  }
  return g_failures == 0 ? 0 : 1;
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Card test of the DeepSeek-V4.1 rotary position entry points through the C ABI,
// against a host reference. RoPE acts on the last 64 elements of a vector, on
// interleaved pairs; a table row holds cos[0..31], then sin[0..31].
// Usage: test_sm75_rope [group]
#include "onecat/ops.h"
#include "onecat/ops_attention_mla.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define MUST(e)                                                             \
  do {                                                                      \
    if ((e) != 0) {                                                         \
      std::fprintf(stderr, "FAIL %d %s: %s\n", __LINE__, #e,                \
                   onecat_last_error());                                    \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

namespace {

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(const std::vector<T>& h) : n(h.size()) {
    MUST(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)));
    if (n != 0) MUST(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    // A synchronous upload may return before its DMA ended; the kernels run on
    // another stream.
    MUST(cudaDeviceSynchronize());
  }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  std::vector<T> read() const {
    std::vector<T> h(n);
    MUST(cudaStreamSynchronize(nullptr));
    MUST(cudaDeviceSynchronize());
    if (n != 0) MUST(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

OnecatSession g_sess = nullptr;
OnecatStream g_stream = nullptr;
int g_cases = 0;
int g_failed = 0;

void report(const std::string& name, const std::string& error) {
  ++g_cases;
  if (error.empty()) {
    std::printf("[ok] %s\n", name.c_str());
  } else {
    ++g_failed;
    std::printf("[FAIL] %s: %s\n", name.c_str(), error.c_str());
  }
  std::fflush(stdout);
}

// Frequencies of the two tables: window keys use base 10000, compressed keys
// base 160000 with the YaRN ramp (frequency / 16 below the ramp).
double rope_freq(int i, bool compressed) {
  const double base = compressed ? 160000.0 : 10000.0;
  double freq = std::pow(base, -2.0 * i / 64.0);
  if (compressed) {
    const double pi = std::acos(-1.0);
    const double two_log = 2.0 * std::log(base);
    const double low = std::max(std::floor(64.0 * std::log(65536.0 / (64.0 * pi)) / two_log), 0.0);
    const double high = std::min(std::ceil(64.0 * std::log(65536.0 / (2.0 * pi)) / two_log), 63.0);
    const double ramp = std::min(std::max((i - low) / std::max(high - low, 1e-3), 0.0), 1.0);
    freq = (freq / 16.0) * ramp + freq * (1.0 - ramp);
  }
  return freq;
}

std::vector<float> host_table(int max_pos, bool compressed) {
  std::vector<float> t(static_cast<size_t>(max_pos) * 64);
  for (int i = 0; i < 32; ++i) {
    const double f = rope_freq(i, compressed);
    for (int p = 0; p < max_pos; ++p) {
      t[static_cast<size_t>(p) * 64 + i] = static_cast<float>(std::cos(p * f));
      t[static_cast<size_t>(p) * 64 + 32 + i] = static_cast<float>(std::sin(p * f));
    }
  }
  return t;
}

void test_init() {
  for (int compressed = 0; compressed < 2; ++compressed) {
    for (int max_pos : {1, 4099, 200000}) {
      std::vector<float> fill(static_cast<size_t>(max_pos + 2) * 64, 7.0f);
      Dev<float> d(fill);
      MUST(onecat_rope_init_cache(d.p, max_pos, compressed != 0, g_stream));
      const auto got = d.read();
      const auto want = host_table(max_pos, compressed != 0);
      std::string error;
      double worst = 0.0;
      size_t at = 0;
      for (size_t i = 0; i < want.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (!(diff <= worst)) { worst = diff; at = i; }
      }
      if (!(worst <= 1e-6)) {
        error = "off by " + std::to_string(worst) + " at position " + std::to_string(at / 64) +
                " column " + std::to_string(at % 64);
      }
      for (size_t i = want.size(); i < got.size(); ++i) {
        if (got[i] != 7.0f) error = "wrote past max_position";
      }
      report("init compressed=" + std::to_string(compressed) + " max_position=" + std::to_string(max_pos), error);
    }
  }
}

std::vector<__half> random_half(std::mt19937& rng, size_t n, float sigma) {
  std::normal_distribution<float> gauss(0.0f, sigma);
  std::vector<__half> v(n);
  for (auto& x : v) x = __float2half(gauss(rng));
  return v;
}

double val(__half h) { return static_cast<double>(__half2float(h)); }
bool same_bits(__half a, __half b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

// (x, y) rotated by the angle of pair k at position row; sign -1 is the inverse.
// `scale` is the size of the terms, for the tolerance.
struct Rot {
  double a, b, scale;
};
Rot rotate(const std::vector<float>& t, int row, int k, double x, double y, double sign) {
  const double c = t[static_cast<size_t>(row) * 64 + k];
  const double s = sign * t[static_cast<size_t>(row) * 64 + 32 + k];
  return {x * c - y * s, x * s + y * c, std::fabs(x) + std::fabs(y)};
}

int clamp_pos(int p, int max_pos) { return std::min(std::max(p, 0), max_pos - 1); }

bool close(__half got, double want, double scale) {
  return std::fabs(val(got) - want) <= scale / 512.0 + 1e-6;
}

void test_tail64() {
  std::mt19937 rng(11);
  const int max_pos = 300, tokens = 37;
  const auto table = host_table(max_pos, true);
  Dev<float> d_table(table);
  std::vector<int32_t> pos(tokens);
  for (int t = 0; t < tokens; ++t) pos[t] = t * 7 + 1;
  pos[2] = -5;
  pos[3] = max_pos + 10;
  Dev<int32_t> d_pos(pos);
  for (int head_dim : {64, 128, 512}) {
    for (int heads : {1, 8, 17}) {
      for (int offset : {0, 3}) {
        for (int inverse = 0; inverse < 2; ++inverse) {
          const auto x = random_half(rng, static_cast<size_t>(tokens) * heads * head_dim, 1.0f);
          Dev<__half> d_x(x);
          OnecatRopeTailDesc desc{};
          desc.x_inout = d_x.p;
          desc.cos_sin_cache = d_table.p;
          desc.positions = d_pos.p;
          desc.num_tokens = tokens;
          desc.num_heads = heads;
          desc.head_dim = head_dim;
          desc.max_position = max_pos;
          desc.pos_offset = offset;
          desc.inverse = inverse != 0;
          MUST(onecat_rope_apply_tail64_fp16(&desc, g_stream));
          const auto got = d_x.read();
          int bad = 0;
          for (int t = 0; t < tokens; ++t) {
            const int row = clamp_pos(pos[t] + offset, max_pos);
            for (int h = 0; h < heads; ++h) {
              const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
              for (int d = 0; d < head_dim - 64; ++d) bad += !same_bits(got[base + d], x[base + d]);
              for (int k = 0; k < 32; ++k) {
                const size_t i = base + head_dim - 64 + 2 * k;
                const Rot r = rotate(table, row, k, val(x[i]), val(x[i + 1]), inverse ? -1.0 : 1.0);
                bad += !close(got[i], r.a, r.scale) + !close(got[i + 1], r.b, r.scale);
              }
            }
          }
          report("tail64 head_dim=" + std::to_string(head_dim) + " heads=" + std::to_string(heads) +
                     " offset=" + std::to_string(offset) + " inverse=" + std::to_string(inverse),
                 bad ? std::to_string(bad) + " wrong elements" : "");
        }
      }
    }
  }
}

// Host value of a stored window key: RMS norm, rounded to FP16, then the tail
// pairs rotated. `scale` receives the size of the terms per element.
std::vector<double> host_key(const __half* raw, const std::vector<__half>& w,
                             const std::vector<float>& table, int row, float eps,
                             std::vector<double>* scale) {
  double sq = 0.0;
  for (int d = 0; d < 512; ++d) sq += val(raw[d]) * val(raw[d]);
  const double rstd = 1.0 / std::sqrt(sq / 512.0 + eps);
  std::vector<double> key(512);
  if (scale) scale->assign(512, 0.0);
  for (int d = 0; d < 512; ++d) {
    key[d] = val(__float2half(static_cast<float>(val(raw[d]) * rstd * val(w[d]))));
    if (scale) (*scale)[d] = std::fabs(key[d]);
  }
  for (int k = 0; k < 32; ++k) {
    const int i = 448 + 2 * k;
    const Rot r = rotate(table, row, k, key[i], key[i + 1], 1.0);
    key[i] = r.a;
    key[i + 1] = r.b;
    if (scale) (*scale)[i] = (*scale)[i + 1] = r.scale;
  }
  return key;
}

void test_ringprep() {
  std::mt19937 rng(23);
  const int tokens = 40, max_pos = 256, ring_len = 144, slots = 4;
  const float eps = 1e-6f;
  const auto table = host_table(max_pos, true);
  Dev<float> d_table(table);
  const auto w = random_half(rng, 512, 1.0f);
  Dev<__half> d_w(w);
  std::vector<int32_t> pos(tokens), t2s(tokens);
  for (int t = 0; t < tokens; ++t) {
    pos[t] = t;
    t2s[t] = t % 4 - 1;  // -1: a row without a sequence
  }
  pos[5] = 150;           // wraps the ring
  pos[7] = -1;            // in a sequence with a slot: must not be written
  pos[9] = max_pos + 7;   // beyond the table: table row clamped, slot not
  // state_slots[-1] exists and names slot 0, which must stay untouched.
  Dev<int32_t> d_slots(std::vector<int32_t>{0, 1, -1, 2});
  Dev<int32_t> d_pos(pos), d_t2s(t2s);
  const int32_t slot_of_seq[3] = {1, -1, 2};
  const __half sentinel = __float2half(-3.0f);
  for (int heads : {1, 8, 16, 17}) {
    for (int mode = 0; mode < 3; ++mode) {  // 0 direct, 1 deferred, 2 deferred in place
      const auto q = random_half(rng, static_cast<size_t>(tokens) * heads * 512, 1.0f);
      const auto kv = random_half(rng, static_cast<size_t>(tokens) * 512, 2.0f);
      Dev<__half> d_q(q), d_kv(kv);
      Dev<__half> d_out(std::vector<__half>(static_cast<size_t>(tokens) * 512, sentinel));
      Dev<__half> d_ring(std::vector<__half>(static_cast<size_t>(slots) * ring_len * 512, sentinel));
      OnecatMlaRingPrepDesc desc{};
      desc.q_inout = d_q.p;
      desc.kv_raw_fp16 = d_kv.p;
      desc.kv_norm_w_fp16 = d_w.p;
      desc.kv_normed_out_fp16 = mode == 1 ? d_out.p : mode == 2 ? d_kv.p : nullptr;
      desc.win_ring_fp16 = mode == 0 ? d_ring.p : nullptr;
      desc.cos_sin_cache = d_table.p;
      desc.token_to_seq = d_t2s.p;
      desc.state_slots = d_slots.p + 1;
      desc.positions = d_pos.p;
      desc.num_tokens = tokens;
      desc.num_q_heads = heads;
      desc.head_dim = 512;
      desc.win_ring_len = ring_len;
      desc.max_position = max_pos;
      desc.norm_eps = eps;
      desc.direct_ring_write = mode == 0;
      MUST(onecat_attn_mla_ring_prep_fp16(&desc, g_stream));
      const auto got_q = d_q.read();
      const auto ring = d_ring.read();
      const auto out = mode == 2 ? d_kv.read() : d_out.read();
      int bad_q = 0, bad_key = 0, bad_other = 0;
      std::vector<char> used(static_cast<size_t>(slots) * ring_len, 0);
      for (int t = 0; t < tokens; ++t) {
        const int row = clamp_pos(pos[t], max_pos);
        for (int h = 0; h < heads; ++h) {
          const size_t base = (static_cast<size_t>(t) * heads + h) * 512;
          for (int d = 0; d < 448; ++d) bad_q += !same_bits(got_q[base + d], q[base + d]);
          for (int k = 0; k < 32; ++k) {
            const size_t i = base + 448 + 2 * k;
            const Rot r = rotate(table, row, k, val(q[i]), val(q[i + 1]), 1.0);
            bad_q += !close(got_q[i], r.a, r.scale) + !close(got_q[i + 1], r.b, r.scale);
          }
        }
        std::vector<double> scale;
        const auto key = host_key(&kv[static_cast<size_t>(t) * 512], w, table, row, eps, &scale);
        const __half* dst = nullptr;
        if (mode != 0) {
          dst = &out[static_cast<size_t>(t) * 512];
        } else if (t2s[t] >= 0 && slot_of_seq[t2s[t]] >= 0 && pos[t] >= 0) {
          const size_t r = static_cast<size_t>(slot_of_seq[t2s[t]]) * ring_len + pos[t] % ring_len;
          used[r] = 1;
          dst = &ring[r * 512];
        }
        if (dst) {
          for (int d = 0; d < 512; ++d) bad_key += !close(dst[d], key[d], 2.0 * scale[d]);
        }
      }
      for (size_t r = 0; r < used.size(); ++r) {
        if (used[r]) continue;
        for (int d = 0; d < 512; ++d) bad_other += !same_bits(ring[r * 512 + d], sentinel);
      }
      std::string error;
      if (bad_q || bad_key || bad_other) {
        error = std::to_string(bad_q) + " query, " + std::to_string(bad_key) + " key, " +
                std::to_string(bad_other) + " foreign ring elements wrong";
      }
      report("ringprep heads=" + std::to_string(heads) + " mode=" + std::to_string(mode), error);
    }
  }
  {
    Dev<__half> d_x(std::vector<__half>(16 * 512, sentinel));
    OnecatMlaRingPrepDesc good{};
    good.q_inout = d_x.p;
    good.kv_raw_fp16 = d_x.p;
    good.kv_norm_w_fp16 = d_w.p;
    good.cos_sin_cache = d_table.p;
    good.positions = d_pos.p;
    good.num_tokens = 1;
    good.num_q_heads = 1;
    good.head_dim = 512;
    good.max_position = max_pos;
    int refused = 0, total = 0;
    const auto expect = [&](OnecatMlaRingPrepDesc d) {
      ++total;
      refused += onecat_attn_mla_ring_prep_fp16(&d, g_stream) == ONECAT_ERR_INVALID_ARG;
    };
    ++total;
    refused += onecat_attn_mla_ring_prep_fp16(nullptr, g_stream) == ONECAT_ERR_INVALID_ARG;
    auto d = good;
    d.head_dim = 256;
    expect(d);
    d = good;
    d.q_inout = nullptr;
    expect(d);
    d = good;
    d.kv_raw_fp16 = nullptr;
    expect(d);
    d = good;
    d.kv_norm_w_fp16 = nullptr;
    expect(d);
    d = good;
    d.max_position = 0;
    expect(d);
    d = good;
    d.direct_ring_write = 1;  // without ring, slots and ring length
    expect(d);
    d = good;
    d.num_tokens = 0;
    const bool empty_ok = onecat_attn_mla_ring_prep_fp16(&d, g_stream) == ONECAT_OK;
    report("ringprep invalid descriptors",
           refused == total && empty_ok
               ? ""
               : std::to_string(refused) + " of " + std::to_string(total) + " refused");
    MUST(cudaDeviceSynchronize());
  }
}

void test_invrope() {
  std::mt19937 rng(37);
  const int tokens = 9, max_pos = 200, offset = 3;
  const auto table = host_table(max_pos, true);
  Dev<float> d_table(table);
  std::vector<int32_t> pos{0, 1, 17, 64, 127, 199, 250, -3, 88};
  Dev<int32_t> d_pos(pos);
  for (int heads : {8, 16}) {
    for (int shards : {1, 2, 4}) {
      for (int variant = 0; variant < 4; ++variant) {  // bit 0: group layout, bit 1: no table
        const bool grouped = variant & 1, rotated = !(variant & 2);
        if (grouped && heads != 16) continue;
        const size_t o_shard = static_cast<size_t>(tokens) * heads * 512;
        const auto o = random_half(rng, o_shard * shards, 1.0f);
        std::uniform_real_distribution<float> uni(-2.0f, 2.0f);
        std::vector<float> lse(o_shard / 2 * shards, 0.0f), sink(heads);
        for (int s = 0; s < shards; ++s) {
          for (int i = 0; i < tokens * heads; ++i) lse[s * (o_shard / 2) + i] = uni(rng);
        }
        if (shards > 1) lse[1 * (o_shard / 2) + 5] = -INFINITY;  // a rank without keys
        for (auto& x : sink) x = uni(rng);
        Dev<__half> d_o(o);
        Dev<float> d_lse(lse), d_sink(sink);
        Dev<__half> d_out(std::vector<__half>(static_cast<size_t>(tokens + offset) * heads * 512,
                                              __float2half(0.0f)));
        OnecatMlaDcpCombineDesc desc{};
        desc.out_partials_fp16 = d_o.p;
        desc.lse_partials_fp32 = d_lse.p;
        desc.attn_sink_fp32 = d_sink.p;
        desc.cos_sin_cache = rotated ? d_table.p : nullptr;
        desc.positions = rotated ? d_pos.p : nullptr;
        desc.out_fp16 = d_out.p;
        desc.peer_stride_bytes = static_cast<int64_t>(o_shard * sizeof(__half));
        desc.num_tokens = tokens;
        desc.num_q_heads = heads;
        desc.head_dim = 512;
        desc.num_shards = shards;
        desc.max_position = max_pos;
        desc.group2_layout = grouped;
        desc.out_group_stride_tokens = tokens + offset;
        desc.out_token_offset = offset;
        MUST(onecat_attn_mla_dcp_combine_invrope(&desc, g_stream));
        const auto got = d_out.read();
        int bad = 0;
        for (int t = 0; t < tokens; ++t) {
          for (int h = 0; h < heads; ++h) {
            const size_t head = static_cast<size_t>(t) * heads + h;
            double m = sink[h];
            for (int s = 0; s < shards; ++s) m = std::max(m, static_cast<double>(lse[s * (o_shard / 2) + head]));
            double z = std::exp(sink[h] - m);
            std::vector<double> v(512, 0.0);
            for (int s = 0; s < shards; ++s) {
              const float l = lse[s * (o_shard / 2) + head];
              if (!std::isfinite(l)) continue;
              const double wgt = std::exp(l - m);
              z += wgt;
              for (int d = 0; d < 512; ++d) v[d] += wgt * val(o[s * o_shard + head * 512 + d]);
            }
            for (auto& x : v) x /= z;
            const size_t dst = grouped
                ? (static_cast<size_t>(h / 8) * (tokens + offset) + offset + t) * 8 + h % 8
                : static_cast<size_t>(offset + t) * heads + h;
            for (int d = 0; d < (rotated ? 448 : 512); ++d) bad += !close(got[dst * 512 + d], v[d], std::fabs(v[d]) + 0.01);
            if (!rotated) continue;
            for (int k = 0; k < 32; ++k) {
              const int i = 448 + 2 * k;
              const Rot r = rotate(table, clamp_pos(pos[t], max_pos), k, v[i], v[i + 1], -1.0);
              bad += !close(got[dst * 512 + i], r.a, r.scale + 0.01) +
                     !close(got[dst * 512 + i + 1], r.b, r.scale + 0.01);
            }
          }
        }
        report("invrope heads=" + std::to_string(heads) + " shards=" + std::to_string(shards) +
                   " group=" + std::to_string(grouped) + " rope=" + std::to_string(rotated),
               bad ? std::to_string(bad) + " wrong elements" : "");
      }
    }
  }
}

// Table -> ring prep -> INT8 attention over the FP16 window -> combine with the
// inverse rotation, as one decode step per sequence after its history.
void test_chain() {
  constexpr int kSeqs = 3, kRing = 144, kWindow = 128, kMaxPos = 4096, kChunk = 16;
  const int length[kSeqs] = {200, 90, 1};
  const float eps = 1e-6f, scale = 0.05f;
  for (int compressed = 0; compressed < 2; ++compressed) {
    for (int heads : {8, 16}) {
      std::mt19937 rng(41 + heads + compressed);
      const auto table = host_table(kMaxPos, compressed != 0);
      Dev<float> d_table(std::vector<float>(static_cast<size_t>(kMaxPos) * 64, 0.0f));
      MUST(onecat_rope_init_cache(d_table.p, kMaxPos, compressed != 0, g_stream));
      const auto w = random_half(rng, 512, 1.0f);
      Dev<__half> d_w(w);
      Dev<__half> d_ring(std::vector<__half>(static_cast<size_t>(kSeqs) * kRing * 512, __float2half(0.0f)));
      Dev<int32_t> d_slots(std::vector<int32_t>{2, 0, 1});
      std::vector<std::vector<__half>> raw(kSeqs);
      for (int s = 0; s < kSeqs; ++s) raw[s] = random_half(rng, static_cast<size_t>(length[s]) * 512, 1.0f);
      const auto q = random_half(rng, static_cast<size_t>(kSeqs) * heads * 512, 1.0f);
      Dev<__half> d_q(q);

      OnecatMlaRingPrepDesc prep{};
      prep.kv_norm_w_fp16 = d_w.p;
      prep.win_ring_fp16 = d_ring.p;
      prep.cos_sin_cache = d_table.p;
      prep.state_slots = d_slots.p;
      prep.num_q_heads = heads;
      prep.head_dim = 512;
      prep.win_ring_len = kRing;
      prep.max_position = kMaxPos;
      prep.norm_eps = eps;
      prep.direct_ring_write = 1;
      // History in steps of at most 16 positions, then one decode step.
      for (int s = 0; s < kSeqs; ++s) {
        for (int beg = 0; beg < length[s] - 1; beg += kChunk) {
          const int n = std::min(kChunk, length[s] - 1 - beg);
          Dev<__half> d_kv(std::vector<__half>(raw[s].begin() + static_cast<size_t>(beg) * 512,
                                               raw[s].begin() + static_cast<size_t>(beg + n) * 512));
          Dev<__half> d_scratch(std::vector<__half>(static_cast<size_t>(n) * heads * 512, __float2half(0.0f)));
          std::vector<int32_t> p(n), t2s(n, s);
          for (int i = 0; i < n; ++i) p[i] = beg + i;
          Dev<int32_t> d_p(p), d_t2s(t2s);
          prep.q_inout = d_scratch.p;
          prep.kv_raw_fp16 = d_kv.p;
          prep.token_to_seq = d_t2s.p;
          prep.positions = d_p.p;
          prep.num_tokens = n;
          MUST(onecat_attn_mla_ring_prep_fp16(&prep, g_stream));
          MUST(cudaDeviceSynchronize());
        }
      }
      std::vector<__half> last;
      std::vector<int32_t> pos(kSeqs), t2s{0, 1, 2}, qsl{0, 1, 2, 3};
      for (int s = 0; s < kSeqs; ++s) {
        pos[s] = length[s] - 1;
        last.insert(last.end(), raw[s].end() - 512, raw[s].end());
      }
      Dev<__half> d_last(last);
      Dev<int32_t> d_pos(pos), d_t2s(t2s), d_qsl(qsl);
      prep.q_inout = d_q.p;
      prep.kv_raw_fp16 = d_last.p;
      prep.token_to_seq = d_t2s.p;
      prep.positions = d_pos.p;
      prep.num_tokens = kSeqs;
      MUST(onecat_attn_mla_ring_prep_fp16(&prep, g_stream));

      const size_t o_count = static_cast<size_t>(kSeqs) * heads * 512;
      Dev<__half> d_o(std::vector<__half>(o_count, __float2half(0.0f)));
      Dev<float> d_lse(std::vector<float>(o_count / 2, 0.0f));
      Dev<uint8_t> d_work(std::vector<uint8_t>(64u << 20, 0));
      OnecatMlaDcpInt8AttnDesc attn{};
      attn.q_fp16 = d_q.p;
      attn.win_ring_fp16 = d_ring.p;
      attn.token_to_seq = d_t2s.p;
      attn.query_start_loc = d_qsl.p;
      attn.state_slots = d_slots.p;
      attn.positions = d_pos.p;
      attn.out_local_fp16 = d_o.p;
      attn.lse_local_fp32 = d_lse.p;
      attn.workspace = d_work.p;
      attn.workspace_bytes = d_work.n;
      attn.peer_stride_bytes = static_cast<int64_t>(o_count * sizeof(__half));
      attn.num_tokens = kSeqs;
      attn.local_q_heads = heads;
      attn.head_dim = 512;
      attn.block_size = 16;
      attn.window_size = kWindow;
      attn.win_ring_len = kRing;
      attn.dcp_size = 1;
      attn.softmax_scale = scale;
      MUST(onecat_attn_mla_dcp_int8(g_sess, &attn, g_stream));

      std::uniform_real_distribution<float> uni(-2.0f, 2.0f);
      std::vector<float> sink(heads);
      for (auto& x : sink) x = uni(rng);
      Dev<float> d_sink(sink);
      Dev<__half> d_out(std::vector<__half>(o_count, __float2half(0.0f)));
      OnecatMlaDcpCombineDesc comb{};
      comb.out_partials_fp16 = d_o.p;
      comb.lse_partials_fp32 = d_lse.p;
      comb.attn_sink_fp32 = d_sink.p;
      comb.cos_sin_cache = d_table.p;
      comb.positions = d_pos.p;
      comb.out_fp16 = d_out.p;
      comb.peer_stride_bytes = attn.peer_stride_bytes;
      comb.num_tokens = kSeqs;
      comb.num_q_heads = heads;
      comb.head_dim = 512;
      comb.num_shards = 1;
      comb.max_position = kMaxPos;
      comb.out_group_stride_tokens = kSeqs;
      MUST(onecat_attn_mla_dcp_combine_invrope(&comb, g_stream));
      const auto got = d_out.read();

      std::string error;
      double worst = 0.0;
      for (int s = 0; s < kSeqs; ++s) {
        const int first = std::max(0, pos[s] - kWindow + 1);
        std::vector<std::vector<double>> keys;
        for (int p = first; p <= pos[s]; ++p) {
          keys.push_back(host_key(&raw[s][static_cast<size_t>(p) * 512], w, table, p, eps, nullptr));
        }
        for (int h = 0; h < heads; ++h) {
          const size_t base = (static_cast<size_t>(s) * heads + h) * 512;
          std::vector<double> query(512);
          for (int d = 0; d < 512; ++d) query[d] = val(q[base + d]);
          for (int k = 0; k < 32; ++k) {
            const int i = 448 + 2 * k;
            const Rot r = rotate(table, pos[s], k, query[i], query[i + 1], 1.0);
            query[i] = r.a;
            query[i + 1] = r.b;
          }
          std::vector<double> score(keys.size());
          double m = sink[h];
          for (size_t n = 0; n < keys.size(); ++n) {
            double dot = 0.0;
            for (int d = 0; d < 512; ++d) dot += query[d] * keys[n][d];
            score[n] = dot * scale;
            m = std::max(m, score[n]);
          }
          double z = std::exp(sink[h] - m);
          std::vector<double> v(512, 0.0);
          for (size_t n = 0; n < keys.size(); ++n) {
            const double p = std::exp(score[n] - m);
            z += p;
            for (int d = 0; d < 512; ++d) v[d] += p * keys[n][d];
          }
          for (auto& x : v) x /= z;
          for (int k = 0; k < 32; ++k) {
            const int i = 448 + 2 * k;
            const Rot r = rotate(table, pos[s], k, v[i], v[i + 1], -1.0);
            v[i] = r.a;
            v[i + 1] = r.b;
          }
          double peak = 0.0;
          for (double x : v) peak = std::max(peak, std::fabs(x));
          for (int d = 0; d < 512; ++d) {
            worst = std::max(worst, std::fabs(val(got[base + d]) - v[d]) / peak);
          }
        }
      }
      if (!(worst <= 1.0 / 128.0)) error = "off by " + std::to_string(worst) + " of the peak";
      std::printf("chain compressed=%d heads=%d largest error %.6f of the peak\n", compressed, heads, worst);
      report("chain compressed=" + std::to_string(compressed) + " heads=" + std::to_string(heads), error);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  MUST(onecat_session_create(0, &g_sess));
  g_stream = onecat_session_compute_stream(g_sess);
  const std::string only = argc > 1 ? argv[1] : "";
  const auto run = [&](const char* name, void (*fn)()) {
    if (only.empty() || only == name) fn();
  };
  run("init", test_init);
  run("tail64", test_tail64);
  run("ringprep", test_ringprep);
  run("invrope", test_invrope);
  run("chain", test_chain);
  std::printf("%d of %d cases passed\n", g_cases - g_failed, g_cases);
  return g_failed == 0 && g_cases > 0 ? 0 : 1;
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// A decode step of the GDP recurrence in one launch
// (kernels/ssm/gdp_decode.cuh) against the three kernels it replaces. Outputs,
// convolution states and recurrence states have to be the same bits. A
// convolution weight that is not aligned to 8 bytes keeps a step on the three
// kernels, and only they write the caller's scratch for the convolution.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kDk = 128, kDv = 64, kRank = 3;
int g_failures = 0;

void check(bool ok, const char* what, const char* name) {
  if (ok) return;
  std::printf("[FAIL] %s: %s\n", what, name);
  ++g_failures;
}

void must(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  std::printf("[FAIL] %s: %s\n", what, cudaGetErrorString(e));
  std::exit(1);
}

void must(OnecatStatus st, const char* what) {
  if (st == ONECAT_OK) return;
  std::printf("[FAIL] %s: %s\n", what, onecat_last_error());
  std::exit(1);
}

enum class Out {
  kNew,    // every token's state goes to a slot of its own
  kNone,   // no slots are given: the last state replaces the sequence's
  kMixed,  // some states are not kept, and some go to the sequence's own slot
};

struct Shape {
  const char* name;
  std::vector<int> rows;  // tokens of each sequence
  Out out = Out::kNew;
  std::vector<int> without = {};  // sequences without a state
  int tail = 0;                   // rows after the last sequence
  int extra = 0;                  // columns between the parts of a row
  bool bias = true;
  int k_heads = 6, v_heads = 6;
  float lower_bound = 0.0f;
  bool one_launch = true;
};

template <typename T>
struct Buf {
  T* p = nullptr;
  size_t n = 0;
  explicit Buf(const std::vector<T>& h) : n(h.size()) {
    must(cudaMalloc(&p, n * sizeof(T)), "malloc");
    must(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "up");
  }
  Buf(const Buf&) = delete;
  ~Buf() { cudaFree(p); }
  std::vector<T> read() const {
    std::vector<T> h(n);
    must(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost),
         "down");
    return h;
  }
};

// Values over a wide range of exponents, so that another order of a sum shows.
struct Values {
  std::mt19937 rng;
  explicit Values(uint32_t seed) : rng(seed) {}
  float one(int lo, int hi) {
    const float m = std::uniform_real_distribution<float>(1.0f, 2.0f)(rng);
    const int e = std::uniform_int_distribution<int>(lo, hi)(rng);
    return std::ldexp((rng() & 1) != 0 ? m : -m, e);
  }
  std::vector<__half> halves(size_t n, int lo, int hi) {
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half_rn(one(lo, hi));
    return v;
  }
  std::vector<float> floats(size_t n, int lo, int hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = one(lo, hi);
    return v;
  }
};

struct Step {
  std::unique_ptr<Buf<__half>> row, conv_w, conv_b, norm_w, conv, scratch, out;
  std::unique_ptr<Buf<float>> a_log, dt_bias, ssm, gated;
  std::unique_ptr<Buf<int32_t>> slots, out_slots, starts;
  OnecatGdpStepDesc desc{};

  // `old_path`: the convolution's weights start 2 bytes past an address that
  // is a multiple of 8.
  Step(const Shape& s, uint32_t seed, bool old_path) {
    Values v(seed);
    const int seqs = static_cast<int>(s.rows.size());
    std::vector<int32_t> h_starts(1, 0), h_slots, h_out;
    for (int r : s.rows) h_starts.push_back(h_starts.back() + r);
    const int tokens = h_starts.back() + s.tail;
    const int num_slots = seqs + tokens + 3;
    for (int i = 0; i < seqs; ++i) h_slots.push_back((i * 7 + 3) % seqs);
    if (seqs % 7 == 0) {
      for (int i = 0; i < seqs; ++i) h_slots[i] = seqs - 1 - i;
    }
    for (int i = 0; i < seqs; ++i) {
      for (int t = h_starts[i]; t < h_starts[i + 1]; ++t) {
        const int kind = s.out == Out::kMixed ? (t + i) % 4 : 0;
        h_out.push_back(kind == 1 ? -1 : (kind == 3 ? h_slots[i] : seqs + t));
      }
    }
    h_out.resize(tokens, -1);
    for (int i : s.without) h_slots[i] = -1;

    const int qkv = kDk * s.k_heads * (1 + kRank) + kDv * s.v_heads * kRank;
    const int out_dim = kDv * s.v_heads;
    const int z_at = qkv + s.extra, decay_at = z_at + out_dim + s.extra;
    const int beta_at = decay_at + s.v_heads + s.extra;
    const int stride = beta_at + s.v_heads * kRank + s.extra;
    const int out_stride = out_dim + s.extra;

    auto h_row = v.halves(static_cast<size_t>(tokens) * stride, -9, 1);
    for (int t = 0; t < tokens; ++t) {
      // Decays on both sides of 20, where the formula changes.
      for (int h = 0; h < s.v_heads; ++h) {
        if ((t + h) % 5 == 0) {
          h_row[static_cast<size_t>(t) * stride + decay_at + h] =
              __float2half_rn(24.0f + static_cast<float>(h));
        }
      }
    }
    auto h_w = v.halves(static_cast<size_t>(qkv) * 4 + 4, -5, -1);
    if (old_path) std::rotate(h_w.begin(), h_w.end() - 1, h_w.end());
    row = std::make_unique<Buf<__half>>(h_row);
    conv_w = std::make_unique<Buf<__half>>(h_w);
    conv_b = std::make_unique<Buf<__half>>(v.halves(qkv, -7, -3));
    norm_w = std::make_unique<Buf<__half>>(v.halves(out_dim, -2, 0));
    a_log = std::make_unique<Buf<float>>(v.floats(s.v_heads, -3, -1));
    dt_bias = std::make_unique<Buf<float>>(v.floats(s.v_heads, -3, 0));
    conv = std::make_unique<Buf<__half>>(
        v.halves(static_cast<size_t>(num_slots) * qkv * 3, -9, 1));
    ssm = std::make_unique<Buf<float>>(
        v.floats(static_cast<size_t>(num_slots) * out_dim * kDk, -18, 0));
    scratch = std::make_unique<Buf<__half>>(
        std::vector<__half>(static_cast<size_t>(tokens) * qkv, mark()));
    gated = std::make_unique<Buf<float>>(
        std::vector<float>(static_cast<size_t>(tokens) * out_dim, 7.0f));
    out = std::make_unique<Buf<__half>>(
        std::vector<__half>(static_cast<size_t>(tokens) * out_stride, mark()));
    slots = std::make_unique<Buf<int32_t>>(h_slots);
    out_slots = std::make_unique<Buf<int32_t>>(h_out);
    starts = std::make_unique<Buf<int32_t>>(h_starts);

    desc.qkv_raw = row->p;
    desc.gate_z = row->p + z_at;
    desc.decay_raw = row->p + decay_at;
    desc.beta_raw = row->p + beta_at;
    desc.conv_weight = conv_w->p + (old_path ? 1 : 0);
    desc.conv_bias = s.bias ? conv_b->p : nullptr;
    desc.a_log = a_log->p;
    desc.dt_bias = dt_bias->p;
    desc.o_norm_weight = norm_w->p;
    desc.conv_state = conv->p;
    desc.ssm_state = ssm->p;
    desc.state_slots = slots->p;
    desc.out_state_slots = s.out == Out::kNone ? nullptr : out_slots->p;
    desc.query_start_loc = starts->p;
    desc.qkv_conv_scratch = scratch->p;
    desc.o_f32_scratch = gated->p;
    desc.output = out->p;
    desc.num_seqs = seqs;
    desc.num_tokens = tokens;
    desc.num_k_heads = s.k_heads;
    desc.num_v_heads = s.v_heads;
    desc.k_head_dim = kDk;
    desc.v_head_dim = kDv;
    desc.householder_rank = kRank;
    desc.conv_kernel = 4;
    desc.qkv_row_stride = stride;
    desc.z_row_stride = stride;
    desc.decay_row_stride = stride;
    desc.beta_row_stride = stride;
    desc.out_row_stride = out_stride;
    desc.rms_eps = 1e-5f;
    desc.qk_l2_eps = 1e-6f;
    desc.decay_lower_bound = s.lower_bound;
    desc.dt_bias_fp32 = true;
    desc.norm_before_gate = false;
    desc.per_channel_norm_weight = true;
  }

  static __half mark() { return __ushort_as_half(0x5A5A); }
};

template <typename T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void compare(const Step& got, const Step& want, const char* name) {
  const auto out = got.out->read();
  size_t zero = 0, odd = 0;
  for (__half h : out) {
    const float f = __half2float(h);
    zero += f == 0.0f;
    odd += !std::isfinite(f);
  }
  check(odd == 0 && zero * 2 < out.size(), "outputs that say something", name);
  check(same(out, want.out->read()), "outputs", name);
  check(same(got.conv->read(), want.conv->read()), "convolution states", name);
  check(same(got.ssm->read(), want.ssm->read()), "recurrence states", name);
}

void run(OnecatSession sess, OnecatStream stream, const Shape& s) {
  for (uint32_t seed = 1; seed <= 3; ++seed) {
    Step now(s, seed, false), before(s, seed, true);
    must(cudaDeviceSynchronize(), "sync");
    must(onecat_gdp_forward(sess, &now.desc, stream), "step");
    must(onecat_gdp_forward(sess, &before.desc, stream), "three kernels");
    must(onecat_stream_sync(stream), "sync");
    compare(now, before, s.name);
    const auto scratch = now.scratch->read();
    const bool untouched =
        same(scratch, std::vector<__half>(scratch.size(), Step::mark()));
    check(untouched == s.one_launch,
          s.one_launch ? "one launch" : "three kernels", s.name);
  }
}

// Steps of three streams side by side, each on states of its own that every
// step reads and replaces: the parts of one stream must not count for
// another's. The steps differ in length, so that they meet in every phase, all
// of them wait until the last is launched, and every step's output is kept.
void run_streams(OnecatSession sess) {
  constexpr int kStreams = 3, kSteps = 400;
  const Shape shapes[kStreams] = {{"side by side: 4 tokens", {4}, Out::kNone},
                                  {"side by side: 1 token", {1}, Out::kNone},
                                  {"side by side: 3 + 2", {3, 2}, Out::kNone}};
  OnecatStream streams[kStreams] = {};
  std::vector<std::unique_ptr<Step>> now, before;
  std::vector<std::unique_ptr<Buf<__half>>> outs, wants;
  std::atomic<bool> go{false};
  for (int i = 0; i < kStreams; ++i) {
    must(onecat_stream_create(sess, 0, &streams[i]), "stream");
    now.push_back(std::make_unique<Step>(shapes[i], 40 + i, false));
    before.push_back(std::make_unique<Step>(shapes[i], 40 + i, true));
    const std::vector<__half> blank(kSteps * now[i]->out->n, Step::mark());
    outs.push_back(std::make_unique<Buf<__half>>(blank));
    wants.push_back(std::make_unique<Buf<__half>>(blank));
  }
  must(cudaDeviceSynchronize(), "sync");
  for (int i = 0; i < kStreams; ++i) {
    must(cudaLaunchHostFunc(
             streams[i]->stream,
             [](void* p) {
               while (!static_cast<std::atomic<bool>*>(p)->load()) {
                 std::this_thread::yield();
               }
             },
             &go),
         "wait");
  }
  for (int n = 0; n < kSteps; ++n) {
    for (int i = 0; i < kStreams; ++i) {
      now[i]->desc.output = outs[i]->p + n * now[i]->out->n;
      must(onecat_gdp_forward(sess, &now[i]->desc, streams[i]), "step");
    }
  }
  go = true;
  for (int i = 0; i < kStreams; ++i)
    must(onecat_stream_sync(streams[i]), "all");
  for (int i = 0; i < kStreams; ++i) {
    for (int n = 0; n < kSteps; ++n) {
      before[i]->desc.output = wants[i]->p + n * before[i]->out->n;
      must(onecat_gdp_forward(sess, &before[i]->desc, streams[i]), "before");
    }
    must(onecat_stream_sync(streams[i]), "sync");
    compare(*now[i], *before[i], shapes[i].name);
    check(same(outs[i]->read(), wants[i]->read()), "every step's output",
          shapes[i].name);
    onecat_stream_destroy(streams[i]);
  }
}

}  // namespace

int main() {
  int device = 0;
  must(cudaSetDevice(device), "device");
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  must(onecat_session_create(device, &sess), "session");
  must(onecat_stream_create(sess, 0, &stream), "stream");

  const std::vector<Shape> shapes = {
      {"1 stream, 1 token", {1}},
      {"1 stream, 2 tokens", {2}},
      {"1 stream, 3 tokens", {3}},
      {"1 stream, 4 tokens", {4}},
      {"1 stream, 8 tokens", {8}},
      {"1 stream, 4 tokens, in place", {4}, Out::kNone},
      {"1 stream, 1 token, in place", {1}, Out::kNone},
      {"1 stream, 7 tokens, in place", {7}, Out::kNone},
      {"1 stream, 4 tokens, mixed slots", {4}, Out::kMixed},
      {"2 streams", {4, 3}},
      {"2 streams, mixed slots", {4, 7}, Out::kMixed},
      {"3 streams, no bias", {4, 1, 4}, Out::kNew, {}, 0, 32, false},
      {"4 streams, in place", {1, 2, 3, 4}, Out::kNone},
      {"5 streams, one without a state", {2, 4, 1, 3, 4}, Out::kNew, {2}, 3},
      {"6 streams, rows after the last", {4, 4, 4, 4, 4, 4}, Out::kNew, {}, 5},
      {"7 streams, mixed slots", {1, 9, 2, 4, 3, 3, 4}, Out::kMixed, {}, 0, 64},
      {"13 streams", {4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1, 4}},
      {"14 streams, one token each", std::vector<int>(14, 1), Out::kNone},
      {"16 streams, some without a state",
       std::vector<int>(16, 3),
       Out::kMixed,
       {0, 7, 15}},
      {"24 streams, 4 tokens each", std::vector<int>(24, 4)},
      {"24 streams, 4 tokens each, in place", std::vector<int>(24, 4),
       Out::kNone},
      {"32 streams, one token each", std::vector<int>(32, 1)},
      {"a sequence without tokens", {3, 0, 2}, Out::kNew},
      {"4 heads", {4, 2}, Out::kNew, {}, 0, 0, true, 4, 4},
      {"value heads that share a key head",
       {4},
       Out::kNew,
       {},
       0,
       0,
       true,
       3,
       6,
       0.0f,
       false},
      {"a decay with a lower bound",
       {4},
       Out::kNew,
       {},
       0,
       0,
       true,
       6,
       6,
       -10.0f,
       false},
      {"a prompt's rows", {60}, Out::kNone, {}, 0, 0, true, 6, 6, 0.0f, false},
  };
  for (const Shape& s : shapes) run(sess, stream, s);
  run_streams(sess);

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s: %zu shapes, %d failures\n",
              g_failures == 0 ? "PASS" : "FAIL", shapes.size(), g_failures);
  return g_failures == 0 ? 0 : 1;
}

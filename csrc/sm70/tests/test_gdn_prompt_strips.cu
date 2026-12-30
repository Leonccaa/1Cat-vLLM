// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The recurrence of prompt parts (onecat_gdn_forward_vk with a workspace)
// against the same in FP64: short ones, which go strip by strip, alone and
// several of uneven length in one pass. Outputs, states and the last inputs are
// held against the reference; a sequence without a state gives zeros, and the
// states of others stay as they are.

#include "onecat/ops.h"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define ST(x)                                                 \
  do {                                                        \
    if ((x) != ONECAT_OK) {                                   \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   onecat_last_error());                      \
      std::_Exit(2);                                          \
    }                                                         \
  } while (0)

constexpr int kDim = 128, kKeys = 4, kSlots = 9;

struct Bench {
  OnecatSession sess = nullptr;
  OnecatStream st = nullptr;
  std::mt19937 rng{11};

  template <class T>
  T* up(const std::vector<T>& v) {
    void* p = nullptr;
    ST(onecat_vram_alloc(sess, v.size() * sizeof(T), &p));
    ST(onecat_memcpy_h2d_async(p, v.data(), v.size() * sizeof(T), st));
    ST(onecat_stream_sync(st));
    return static_cast<T*>(p);
  }
  template <class T>
  std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    ST(onecat_memcpy_d2h_async(v.data(), p, n * sizeof(T), st));
    ST(onecat_stream_sync(st));
    return v;
  }
  std::vector<__half> halves(size_t n, float mean, float spread) {
    std::normal_distribution<float> d(mean, spread);
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(d(rng));
    return v;
  }
};

double num(__half h) { return __half2float(h); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// One layer with `heads` value heads and sequences of these lengths. The one at
// `lost`, if any, has no state.
bool check(Bench& t, int heads, const std::vector<int>& lens, int lost,
           bool sigmoid_gate) {
  const int seqs = static_cast<int>(lens.size());
  const int qkv = (2 * kKeys + heads) * kDim, v_dim = heads * kDim;
  std::vector<int32_t> starts(seqs + 1, 0), slots(seqs);
  std::string name = std::to_string(heads) + " heads, ";
  for (int i = 0; i < seqs; ++i) {
    starts[i + 1] = starts[i] + lens[i];
    slots[i] = i == lost ? -1 : (i * 5 + 2) % kSlots;
    name += (i ? "+" : "") + std::to_string(lens[i]);
  }
  const int tokens = starts[seqs];
  const float eps = sigmoid_gate ? -1e-6f : 1e-6f;
  const auto x = t.halves(size_t(tokens) * qkv, 0.0f, 0.8f);
  const auto z = t.halves(size_t(tokens) * v_dim, 0.3f, 0.8f);
  const auto b = t.halves(size_t(tokens) * heads, 0.0f, 1.0f);
  const auto a = t.halves(size_t(tokens) * heads, 0.0f, 1.0f);
  const auto cw = t.halves(size_t(qkv) * 4, 0.0f, 0.5f);
  const auto cb = t.halves(qkv, 0.0f, 0.1f);
  const auto nw = t.halves(kDim, 1.0f, 0.2f);
  const auto past = t.halves(size_t(kSlots) * qkv * 3, 0.0f, 0.8f);
  std::normal_distribution<float> d;
  std::vector<float> alog(heads), dt(heads),
      init(size_t(kSlots) * heads * kDim * kDim);
  for (auto& v : alog) v = -2.0f + 0.5f * d(t.rng);
  for (auto& v : dt) v = 0.3f * d(t.rng);
  for (auto& v : init) v = 0.05f * d(t.rng);

  OnecatGdnStepDesc desc{};
  std::vector<void*> held;
  const auto keep = [&](auto* p) {
    held.push_back(p);
    return p;
  };
  desc.qkv = keep(t.up(x));
  desc.z = keep(t.up(z));
  desc.b = keep(t.up(b));
  desc.a = keep(t.up(a));
  desc.conv_weight = keep(t.up(cw));
  desc.conv_bias = keep(t.up(cb));
  desc.a_log = keep(t.up(alog));
  desc.dt_bias = keep(t.up(dt));
  desc.norm_weight = keep(t.up(nw));
  __half* const d_past = keep(t.up(past));
  float* const d_state = keep(t.up(init));
  desc.conv_state = d_past;
  desc.ssm_state = d_state;
  desc.state_slots = keep(t.up(slots));
  desc.query_start_loc = keep(t.up(starts));
  __half* const d_out = keep(
      t.up(std::vector<__half>(size_t(tokens) * v_dim, __float2half(9.0f))));
  desc.output = d_out;
  desc.workspace = keep(t.up(std::vector<uint8_t>(size_t{48} << 20, 0x7f)));
  desc.workspace_bytes = size_t{48} << 20;
  desc.num_seqs = seqs;
  desc.num_tokens = tokens;
  desc.num_k_heads = kKeys;
  desc.num_v_heads = heads;
  desc.k_head_dim = desc.v_head_dim = kDim;
  desc.conv_kernel = 4;
  desc.rms_eps = eps;
  desc.dt_bias_fp32 = true;
  ST(onecat_gdn_forward_vk(t.sess, &desc, t.st));
  const auto out = t.down(d_out, size_t(tokens) * v_dim);
  const auto state = t.down(d_state, init.size());
  const auto last = t.down(d_past, past.size());

  // The state of a slot is [heads][V][K].
  double worst = 0.0, off = 0.0, size = 0.0;
  bool ok = true;
  const auto fail = [&](const char* what) {
    if (ok) std::printf("[FAIL] %s: %s\n", name.c_str(), what);
    ok = false;
  };
  std::vector<float> want_state = init;
  std::vector<__half> want_last = past;
  for (int i = 0; i < seqs; ++i) {
    if (slots[i] < 0) {
      for (size_t e = size_t(starts[i]) * v_dim;
           e < size_t(starts[i + 1]) * v_dim; ++e) {
        if (num(out[e]) != 0.0)
          fail("a sequence without a state gives numbers");
      }
      continue;
    }
    __half* const mine = &want_last[size_t(slots[i]) * qkv * 3];
    const auto input = [&](int at, int ch) {  // from three before the first on
      return at >= 0 ? num(x[size_t(starts[i] + at) * qkv + ch])
                     : num(past[(size_t(slots[i]) * qkv + ch) * 3 + 3 + at]);
    };
    const auto act = [&](int at, int ch) {
      double c = num(cb[ch]);
      for (int j = 0; j < 4; ++j)
        c += num(cw[size_t(ch) * 4 + j]) * input(at - 3 + j, ch);
      return c * sigmoid(c);
    };
    for (int h = 0; h < heads; ++h) {
      const int key = h / (heads / kKeys);
      const size_t s0 = (size_t(slots[i]) * heads + h) * kDim * kDim;
      std::vector<double> s(init.begin() + s0, init.begin() + s0 + kDim * kDim);
      std::vector<double> q(kDim), k(kDim), o(kDim);
      for (int at = 0; at < lens[i]; ++at) {
        const size_t tok = starts[i] + at;
        double qq = 1e-6, kk = 1e-6;
        for (int c = 0; c < kDim; ++c) {
          q[c] = act(at, key * kDim + c);
          k[c] = act(at, (kKeys + key) * kDim + c);
          qq += q[c] * q[c];
          kk += k[c] * k[c];
        }
        for (int c = 0; c < kDim; ++c) {
          q[c] /= std::sqrt(qq * kDim);
          k[c] /= std::sqrt(kk);
        }
        const double decay =
            std::exp(-std::exp(double(alog[h])) *
                     std::log1p(std::exp(num(a[tok * heads + h]) + dt[h])));
        const double beta = sigmoid(num(b[tok * heads + h]));
        double mean = 0.0;
        for (int r = 0; r < kDim; ++r) {
          double* const row = &s[size_t(r) * kDim];
          double p = 0.0, y = 0.0;
          for (int c = 0; c < kDim; ++c) p += (row[c] *= decay) * k[c];
          const double u = (act(at, (2 * kKeys + h) * kDim + r) - p) * beta;
          for (int c = 0; c < kDim; ++c) y += (row[c] += u * k[c]) * q[c];
          o[r] = y;
          mean += y * y / kDim;
        }
        for (int r = 0; r < kDim; ++r) {
          const size_t e = tok * v_dim + h * kDim + r;
          const double g = num(z[e]),
                       gate = sigmoid_gate ? sigmoid(g) : g * sigmoid(g);
          const double want = o[r] / std::sqrt(mean + 1e-6) * num(nw[r]) * gate;
          worst = std::fmax(worst, std::fabs(want - num(out[e])));
        }
      }
      for (int e = 0; e < kDim * kDim; ++e) {
        off += (s[e] - state[s0 + e]) * (s[e] - state[s0 + e]);
        size += s[e] * s[e];
        want_state[s0 + e] = state[s0 + e];  // held against the reference above
      }
    }
    for (int ch = 0; ch < qkv; ++ch) {
      for (int j = 0; j < 3; ++j)
        mine[ch * 3 + j] = __float2half(float(input(lens[i] - 3 + j, ch)));
    }
  }
  if (worst > 0.02) fail("outputs");
  if (std::sqrt(off / size) > 2e-3) fail("states");
  if (std::memcmp(want_state.data(), state.data(), state.size() * 4) != 0)
    fail("another slot's state");
  if (std::memcmp(want_last.data(), last.data(), last.size() * 2) != 0)
    fail("the last inputs");
  std::printf(
      "  %s%s: outputs off by at most %.4f, states by %.1e of their size\n",
      name.c_str(), lost >= 0 ? " (one lost)" : "", worst,
      std::sqrt(off / size));
  for (void* p : held) onecat_vram_free(t.sess, p);
  return ok;
}

// A prompt of the lengths `parts`, one pass after the other, gives the bits of
// all its tokens in one pass: where a saved state cut it does not matter.
bool check_cuts(Bench& t, int heads, const std::vector<int>& parts) {
  int tokens = 0;
  std::string name = std::to_string(heads) + " heads, ";
  for (const int n : parts) {
    name += (tokens ? " then " : "") + std::to_string(n);
    tokens += n;
  }
  const int qkv = (2 * kKeys + heads) * kDim, v_dim = heads * kDim;
  std::vector<void*> held;
  const auto keep = [&](auto* p) {
    held.push_back(p);
    return p;
  };
  __half* const x = keep(t.up(t.halves(size_t(tokens) * qkv, 0.0f, 0.8f)));
  __half* const z = keep(t.up(t.halves(size_t(tokens) * v_dim, 0.3f, 0.8f)));
  __half* const b = keep(t.up(t.halves(size_t(tokens) * heads, 0.0f, 1.0f)));
  __half* const a = keep(t.up(t.halves(size_t(tokens) * heads, 0.0f, 1.0f)));
  const auto past = t.halves(size_t(qkv) * 3, 0.0f, 0.8f);
  std::normal_distribution<float> d;
  std::vector<float> init(size_t(heads) * kDim * kDim);
  for (auto& v : init) v = 0.05f * d(t.rng);

  OnecatGdnStepDesc desc{};
  desc.conv_weight = keep(t.up(t.halves(size_t(qkv) * 4, 0.0f, 0.5f)));
  desc.conv_bias = keep(t.up(t.halves(qkv, 0.0f, 0.1f)));
  desc.a_log = keep(t.up(std::vector<float>(heads, -2.0f)));
  desc.dt_bias = keep(t.up(std::vector<float>(heads, 0.1f)));
  desc.norm_weight = keep(t.up(t.halves(kDim, 1.0f, 0.2f)));
  desc.state_slots = keep(t.up(std::vector<int32_t>{0}));
  desc.workspace = keep(t.up(std::vector<uint8_t>(size_t{48} << 20, 0x7f)));
  desc.workspace_bytes = size_t{48} << 20;
  desc.num_seqs = 1;
  desc.num_k_heads = kKeys;
  desc.num_v_heads = heads;
  desc.k_head_dim = desc.v_head_dim = kDim;
  desc.conv_kernel = 4;
  desc.rms_eps = 1e-6f;
  desc.dt_bias_fp32 = true;
  std::vector<__half> out[2], last[2];
  std::vector<float> state[2];
  for (int way = 0; way < 2; ++way) {
    __half* const d_past = keep(t.up(past));
    float* const d_state = keep(t.up(init));
    __half* const d_out =
        keep(t.up(std::vector<__half>(size_t(tokens) * v_dim)));
    int at = 0;
    for (const int n : way == 0 ? std::vector<int>{tokens} : parts) {
      desc.qkv = x + size_t(at) * qkv;
      desc.z = z + size_t(at) * v_dim;
      desc.b = b + size_t(at) * heads;
      desc.a = a + size_t(at) * heads;
      desc.conv_state = d_past;
      desc.ssm_state = d_state;
      desc.output = d_out + size_t(at) * v_dim;
      desc.query_start_loc = keep(t.up(std::vector<int32_t>{0, n}));
      desc.num_tokens = n;
      ST(onecat_gdn_forward_vk(t.sess, &desc, t.st));
      at += n;
    }
    out[way] = t.down(d_out, size_t(tokens) * v_dim);
    state[way] = t.down(d_state, init.size());
    last[way] = t.down(d_past, past.size());
  }
  const bool ok =
      std::memcmp(out[0].data(), out[1].data(), out[0].size() * 2) == 0 &&
      std::memcmp(state[0].data(), state[1].data(), state[0].size() * 4) == 0 &&
      std::memcmp(last[0].data(), last[1].data(), last[0].size() * 2) == 0;
  std::printf("  %s: %s\n", name.c_str(),
              ok ? "the bits of one pass" : "[FAIL] other bits than one pass");
  for (void* p : held) onecat_vram_free(t.sess, p);
  return ok;
}

}  // namespace

int main() {
  Bench t;
  ST(onecat_session_create(0, &t.sess));
  t.st = onecat_session_compute_stream(t.sess);
  bool ok = true;
  for (const int heads : {4, 8, 12}) {
    for (const int n : {1, 2, 3, 15, 16, 17, 32, 47, 64, 100, 277}) {
      ok &= check(t, heads, {n}, -1, n % 2 == 0);
    }
    ok &= check(t, heads, {5, 120, 1, 33, 16}, -1, false);
    ok &= check(t, heads, {40, 40, 40}, 1, false);
    ok &= check(t, heads, {9, 9, 9, 9, 9, 9, 9, 9}, 7, true);
    for (const auto& parts : std::vector<std::vector<int>>{
             {16, 32}, {32, 16}, {16, 16, 16}, {16, 7}, {32, 31}}) {
      ok &= check_cuts(t, heads, parts);
    }
  }
  std::puts(ok ? "ALL PASSED" : "FAILED");
  return ok ? 0 : 1;
}

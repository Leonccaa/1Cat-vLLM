// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// KDA chunked prefill: oracle, stage tests and micro-benchmark.
//
// 0. Chunk algebra: kda_chunk_ref.h (CPU FP64, chunk 64, WY form) against the recurrent CPU FP64 model for
//    M1..M6 (output and final state). It proves signs, indices, masks and chunk boundaries of the algebra
//    the GPU kernels implement; its intermediates (A, Aqk, A_bar, tiles) are the reference of the
//    prep stages below.
// 1. Oracle: the recurrent kernel against a CPU FP64 model (cases M1, M4). The chunked prefill is judged
//    against the same model.
// 2. The prep kernel of onecat_kda_chunk_prefill_forward: the g_cum rows of the chunk ends (the only ones it
//    stores) against FP64 for M1..M4. The workspace is filled with 0xFF (NaN) first, so a kernel that
//    writes nothing fails. The chunk forward computes the full chunks of the sequences that have at least
//    ONECAT_KDA_CHUNK_MIN_CHUNKS of them only: entries no
//    chunk uses and the output rows of every other token stay as they were.
// 3. Its other outputs (A_bar, P, K~, Q~, Kg as FP16 pairs; the gate cumsum, the normalised q and k and the
//    FP32 matrices A and Aqk stay in shared memory) against the FP64 intermediates of kda_chunk_ref.h for
//    M1..M4 and the gate extremes of M6, computed from an FP64 model of the raw inputs.
// 4. Launcher contract: a gate floor below -5.4, a short workspace and misaligned dt_bias / g_raw / output
//    are rejected; a call without a sequence of ONECAT_KDA_CHUNK_MIN_CHUNKS chunks does nothing.
// 5. Chunked prefill end to end (the chunk forward, then the recurrent kernel for the tokens it leaves):
//    output and final state of every used slot against the recurrent CPU FP64 model AND against the GPU
//    recurrent kernel alone (the oracle), for M1..M6 (M3 with a skipped slot, M4 continuation with state,
//    M5 random state, M6 gate extremes). Slots no sequence uses stay bit-identical, the output rows of a
//    skipped sequence stay untouched.
// 6. Invariance, bit for bit: a sequence alone or next to other sequences of a call, a call in one window or
//    in several, a sequence in one step or cut into steps at multiples of 64 tokens. A cut elsewhere is
//    measured and bounded.
// 7. The recurrent kernel with OnecatKdaRecurrentDesc::chunk_tokens against the plain kernel.
// `--bench` runs the micro-benchmark instead: the recurrent kernel alone (A) against the chunked prefill (B),
// interleaved A B B A in one process (64 and 32 heads).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "kda_chunk_ref.h"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

namespace {

constexpr int kDim = 128;
// Heads of the calls: GLM-5.3 runs its 64 KDA heads whole (TP1) or 32 per rank (TP2). Every check and the
// benchmark run once for each count.
constexpr int kHeadCounts[] = {64, 32};
int g_heads = 0, g_inner = 0;
int g_qkv_stride = 0;   // one row: q | k | v
int g_beta_stride = 0;  // one row: beta | f_a | g_a

void set_heads(int heads) {
  g_heads = heads;
  g_inner = heads * kDim;
  g_qkv_stride = 3 * g_inner;
  g_beta_stride = heads + 2 * kDim;
}
constexpr float kLowerBound = -5.0f;
constexpr int kChunk = 64;

int g_failures = 0;

#define CHECK(cond, ...)                                      \
  do {                                                        \
    if (!(cond)) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                      \
      std::fprintf(stderr, "\n");                             \
      ++g_failures;                                           \
    }                                                         \
  } while (0)

#define CUDA_OK(expr)                                                         \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__,    \
                   #expr, cudaGetErrorString(_e));                            \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  // A buffer of no elements is a null pointer (a call below 64 tokens has no workspace).
  explicit Dev(size_t count) : n(count) {
    if (count > 0) CUDA_OK(cudaMalloc(&p, count * sizeof(T)));
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
    if (n > 0) CUDA_OK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { cudaFree(p); }
  std::vector<T> get() const {
    std::vector<T> h(n);
    if (n > 0) CUDA_OK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

// ---- inputs of a whole test sequence of tokens, shared by GPU and CPU ----
struct Inputs {
  int tokens = 0;
  std::vector<__half> qkv;       // [T, g_qkv_stride]
  std::vector<__half> g_raw;     // [T, g_inner]
  std::vector<__half> beta_raw;  // [T, g_beta_stride]
  std::vector<float> a_log;      // [H]
  std::vector<float> dt_bias;    // [g_inner]
};

Inputs make_inputs(int tokens, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.5f, 1.5f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  Inputs in;
  in.tokens = tokens;
  in.qkv.resize(static_cast<size_t>(tokens) * g_qkv_stride);
  in.g_raw.resize(static_cast<size_t>(tokens) * g_inner);
  in.beta_raw.resize(static_cast<size_t>(tokens) * g_beta_stride);
  for (auto& v : in.qkv) v = __float2half(u(rng));
  for (auto& v : in.g_raw) v = __float2half(u(rng));
  for (auto& v : in.beta_raw) v = __float2half(u(rng));
  in.a_log.resize(g_heads);
  for (auto& v : in.a_log) v = std::log(1.0f + 15.0f * unit(rng));  // KDA init: log U(1, 16)
  in.dt_bias.resize(g_inner);
  for (auto& v : in.dt_bias) v = u(rng) * 0.5f;
  return in;
}

// M6 inputs: extreme gates and near-identical keys. The gate of channel c is
// lower_bound * sigmoid(exp(a_log) * (g_raw + dt_bias)); g_raw = 0 and dt_bias = +-30 saturate it at the
// floor (-5) or at ~0, for every a_log >= 0.
enum class GateKind { kAllFloor, kAllZero, kHalfHalf, kMixedRandom };

Inputs make_m6_inputs(int tokens, uint32_t seed, GateKind gate, bool similar_keys) {
  Inputs in = make_inputs(tokens, seed);
  std::mt19937 rng(seed + 1);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::fill(in.g_raw.begin(), in.g_raw.end(), __float2half(0.0f));
  for (int h = 0; h < g_heads; ++h) {
    for (int c = 0; c < kDim; ++c) {
      float bias = 0.0f;
      switch (gate) {
        case GateKind::kAllFloor: bias = 30.0f; break;
        case GateKind::kAllZero: bias = -30.0f; break;
        case GateKind::kHalfHalf: bias = c < kDim / 2 ? 30.0f : -30.0f; break;
        case GateKind::kMixedRandom: bias = 30.0f * u(rng); break;
      }
      in.dt_bias[h * kDim + c] = bias;
    }
  }
  if (similar_keys) {
    // k_i ~ k_j for every pair: one base vector per head, 1e-3 noise; beta ~ 1 (raw +10)
    std::vector<float> base(static_cast<size_t>(g_heads) * kDim);
    for (auto& v : base) v = u(rng);
    for (int t = 0; t < tokens; ++t) {
      __half* row = in.qkv.data() + static_cast<size_t>(t) * g_qkv_stride;
      for (int i = 0; i < g_inner; ++i) row[g_inner + i] = __float2half(base[i] + 1e-3f * u(rng));
      for (int h = 0; h < g_heads; ++h) {
        in.beta_raw[static_cast<size_t>(t) * g_beta_stride + h] = __float2half(10.0f);
      }
    }
  }
  return in;
}

double h2d(__half h) { return static_cast<double>(__half2float(h)); }
double sigmoid64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---- CPU FP64 model of the recurrent kernel ----
// state: [H][V = 128][K = 128]; tokens [t0, t1) form one sequence.
void cpu_recurrent(const Inputs& in, int t0, int t1, std::vector<double>& state,
                   std::vector<double>& out) {
  const double scale = std::pow(static_cast<double>(kDim), -0.5);
  auto worker = [&](int head_lo, int head_hi) {
    for (int head = head_lo; head < head_hi; ++head) {
      double* h = state.data() + static_cast<size_t>(head) * kDim * kDim;
      const double gate_scale = std::exp(static_cast<double>(in.a_log[head]));
      for (int t = t0; t < t1; ++t) {
        const __half* row = in.qkv.data() + static_cast<size_t>(t) * g_qkv_stride;
        double q[kDim], k[kDim], decay[kDim];
        double q_sq = 0, k_sq = 0;
        for (int c = 0; c < kDim; ++c) {
          q[c] = h2d(row[head * kDim + c]);
          k[c] = h2d(row[g_inner + head * kDim + c]);
          q_sq += q[c] * q[c];
          k_sq += k[c] * k[c];
        }
        const double qn = scale / std::sqrt(q_sq + 1e-6);
        const double kn = 1.0 / std::sqrt(k_sq + 1e-6);
        for (int c = 0; c < kDim; ++c) {
          q[c] *= qn;
          k[c] *= kn;
          const double g = h2d(in.g_raw[static_cast<size_t>(t) * g_inner + head * kDim + c]);
          decay[c] = std::exp(kLowerBound * sigmoid64(gate_scale * (g + in.dt_bias[head * kDim + c])));
        }
        const double beta = sigmoid64(h2d(in.beta_raw[static_cast<size_t>(t) * g_beta_stride + head]));
        for (int r = 0; r < kDim; ++r) {
          double hk = 0;
          for (int c = 0; c < kDim; ++c) {
            h[r * kDim + c] *= decay[c];
            hk += h[r * kDim + c] * k[c];
          }
          const double v = h2d(row[2 * g_inner + head * kDim + r]);
          const double v_new = beta * (v - hk);
          double o = 0;
          for (int c = 0; c < kDim; ++c) {
            h[r * kDim + c] += v_new * k[c];
            o += h[r * kDim + c] * q[c];
          }
          out[(static_cast<size_t>(t) * g_heads + head) * kDim + r] = o;
        }
      }
    }
  };
  const int n_threads = 8;
  std::vector<std::thread> pool;
  for (int i = 0; i < n_threads; ++i) {
    pool.emplace_back(worker, i * g_heads / n_threads, (i + 1) * g_heads / n_threads);
  }
  for (auto& th : pool) th.join();
}

struct Errors {
  double rel_rms = 0, cosine = 1, max_over_rms = 0;
};

Errors compare(const std::vector<float>& got, const std::vector<double>& ref, size_t lo, size_t hi) {
  double e2 = 0, r2 = 0, dot = 0, g2 = 0, emax = 0;
  for (size_t i = lo; i < hi; ++i) {
    const double g = got[i], r = ref[i], d = g - r;
    e2 += d * d;
    r2 += r * r;
    g2 += g * g;
    dot += g * r;
    emax = std::max(emax, std::fabs(d));
  }
  const double n = static_cast<double>(hi - lo);
  const double rms = std::sqrt(r2 / n);
  Errors e;
  e.rel_rms = std::sqrt(e2 / n) / rms;
  e.cosine = dot / (std::sqrt(g2) * std::sqrt(r2));
  e.max_over_rms = emax / rms;
  return e;
}

// ---- GPU side ----
struct Batch {
  std::vector<int32_t> lens;
  std::vector<int32_t> slots;
};

std::vector<int32_t> query_start(const Batch& b) {
  std::vector<int32_t> q{0};
  for (int32_t l : b.lens) q.push_back(q.back() + l);
  return q;
}

struct GpuInputs {
  Dev<__half> qkv, g_raw, beta_raw;
  Dev<float> a_log, dt_bias;
  explicit GpuInputs(const Inputs& in)
      : qkv(in.qkv), g_raw(in.g_raw), beta_raw(in.beta_raw), a_log(in.a_log), dt_bias(in.dt_bias) {}
};

// Pointers to token `first` of the inputs, as a caller continuing a sequence would pass them.
template <typename Desc>
void bind_inputs(Desc& d, const GpuInputs& g, int first) {
  d.qkv = g.qkv.p + static_cast<size_t>(first) * g_qkv_stride;
  d.g_raw = g.g_raw.p + static_cast<size_t>(first) * g_inner;
  d.beta_raw = g.beta_raw.p + static_cast<size_t>(first) * g_beta_stride;
  d.a_log = g.a_log.p;
  d.dt_bias = g.dt_bias.p;
  d.head_dim = kDim;
  d.num_heads = g_heads;
  d.qkv_row_stride = g_qkv_stride;
  d.beta_row_stride = g_beta_stride;
  d.lower_bound = kLowerBound;
  d.scale = static_cast<float>(std::pow(static_cast<double>(kDim), -0.5));
}

OnecatKdaRecurrentDesc recurrent_desc(const GpuInputs& g, int first, const Batch& b, int tokens,
                                      float* state, const int32_t* slots, const int32_t* qsl,
                                      float* out) {
  OnecatKdaRecurrentDesc d{};
  bind_inputs(d, g, first);
  d.ssm_state = state;
  d.state_slots = slots;
  d.query_start_loc = qsl;
  d.output = out;
  d.num_seqs = static_cast<int32_t>(b.lens.size());
  d.num_tokens = tokens;
  return d;
}

// Setup copies run on the legacy stream; the session stream must not start before they are done.
void settle() { CUDA_OK(cudaDeviceSynchronize()); }

size_t state_elems_per_slot() { return static_cast<size_t>(g_heads) * kDim * kDim; }

// ---- CPU FP64 model of the chunked WY form (kda_chunk_ref.h), used per sequence segment ----
// Tokens [t0, t1) form one sequence; chunks restart at t0. state/out layouts as cpu_recurrent.
void cpu_chunked(const Inputs& in, int t0, int t1, std::vector<double>& state, std::vector<double>& out) {
  const double scale = std::pow(static_cast<double>(kDim), -0.5);
  auto worker = [&](int head_lo, int head_hi) {
    for (int head = head_lo; head < head_hi; ++head) {
      const double gate_scale = std::exp(static_cast<double>(in.a_log[head]));
      for (int c0 = t0; c0 < t1; c0 += kChunk) {
        const int len = std::min(kChunk, t1 - c0);
        kda_ref::ChunkOperands op;
        op.len = len;
        op.q.resize(static_cast<size_t>(len) * kDim);
        op.k = op.g = op.q;
        op.beta.resize(len);
        std::vector<double> v(static_cast<size_t>(len) * kDim), running(kDim, 0.0);
        for (int i = 0; i < len; ++i) {
          const int t = c0 + i;
          const __half* row = in.qkv.data() + static_cast<size_t>(t) * g_qkv_stride;
          double q_sq = 0, k_sq = 0;
          for (int c = 0; c < kDim; ++c) {
            q_sq += h2d(row[head * kDim + c]) * h2d(row[head * kDim + c]);
            k_sq += h2d(row[g_inner + head * kDim + c]) * h2d(row[g_inner + head * kDim + c]);
          }
          const double qn = scale / std::sqrt(q_sq + 1e-6), kn = 1.0 / std::sqrt(k_sq + 1e-6);
          for (int c = 0; c < kDim; ++c) {
            const size_t at = static_cast<size_t>(i) * kDim + c;
            op.q[at] = h2d(row[head * kDim + c]) * qn;
            op.k[at] = h2d(row[g_inner + head * kDim + c]) * kn;
            v[at] = h2d(row[2 * g_inner + head * kDim + c]);
            const double g = h2d(in.g_raw[static_cast<size_t>(t) * g_inner + head * kDim + c]);
            running[c] += kLowerBound * sigmoid64(gate_scale * (g + in.dt_bias[head * kDim + c]));
            op.g[at] = running[c] / std::log(2.0);
          }
          op.beta[i] = sigmoid64(h2d(in.beta_raw[static_cast<size_t>(t) * g_beta_stride + head]));
        }
        const kda_ref::ChunkTerms terms = kda_ref::chunk_terms(op);
        kda_ref::chunk_apply(terms, v.data(), state.data() + static_cast<size_t>(head) * kDim * kDim,
                             out.data() + (static_cast<size_t>(c0) * g_heads + head) * kDim,
                             static_cast<size_t>(g_heads) * kDim);
      }
    }
  };
  const int n_threads = 8;
  std::vector<std::thread> pool;
  for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker, i * g_heads / n_threads, (i + 1) * g_heads / n_threads);
  for (auto& th : pool) th.join();
}

double rel_rms_of(const std::vector<double>& got, const std::vector<double>& ref) {
  double e2 = 0, r2 = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    e2 += (got[i] - ref[i]) * (got[i] - ref[i]);
    r2 += ref[i] * ref[i];
  }
  return std::sqrt(e2 / r2);
}

// One case: `chains` are runs of consecutive segments that share a state (a continuation); the
// recurrent model walks the whole chain in one go, the chunked model segment by segment (chunks restart
// at every segment start). `random_state` seeds every chain with a state of realistic size.
struct Segment {
  int t0, t1;
};
void run_algebra_case(const char* label, const Inputs& in, const std::vector<std::vector<Segment>>& chains,
                      bool random_state) {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-0.3, 0.3);
  std::vector<double> out_rec(static_cast<size_t>(in.tokens) * g_inner, 0.0), out_chunk = out_rec;
  double worst_out = 0, worst_state = 0;
  size_t chunks = 0;
  for (const auto& chain : chains) {
    std::vector<double> state_rec(state_elems_per_slot(), 0.0);
    if (random_state) {
      for (auto& x : state_rec) x = u(rng);
    }
    std::vector<double> state_chunk = state_rec;
    cpu_recurrent(in, chain.front().t0, chain.back().t1, state_rec, out_rec);
    for (const Segment& seg : chain) {
      cpu_chunked(in, seg.t0, seg.t1, state_chunk, out_chunk);
      chunks += static_cast<size_t>((seg.t1 - seg.t0 + kChunk - 1) / kChunk);
    }
    worst_state = std::max(worst_state, rel_rms_of(state_chunk, state_rec));
  }
  worst_out = rel_rms_of(out_chunk, out_rec);
  std::printf("  %-28s chunks=%4zu output rel_rms=%.3e  final state rel_rms=%.3e\n", label, chunks, worst_out,
              worst_state);
  constexpr double kAlgebraTol = 1e-10;  // FP64 rounding only
  CHECK(std::isfinite(worst_out) && worst_out <= kAlgebraTol, "%s: chunk algebra output %.3e > %.0e", label,
        worst_out, kAlgebraTol);
  CHECK(std::isfinite(worst_state) && worst_state <= kAlgebraTol, "%s: chunk algebra state %.3e > %.0e", label,
        worst_state, kAlgebraTol);
}

void test_chunk_algebra() {
  std::printf("[algebra] CPU FP64 chunk form (kda_chunk_ref.h) vs CPU FP64 recurrence\n");
  const Inputs in = make_inputs(1024, 7);
  run_algebra_case("M1 1x1024", in, {{{0, 1024}}}, false);
  for (int len : {63, 64, 65, 127, 1000}) {
    char label[32];
    std::snprintf(label, sizeof(label), "M2 1x%d", len);
    run_algebra_case(label, in, {{{0, len}}}, false);
  }
  run_algebra_case("M3 [200,64,333]", in, {{{0, 200}}, {{200, 264}}, {{264, 597}}}, false);
  const Inputs cont = make_inputs(450, 44);
  run_algebra_case("M4 300 + 150 continuing", cont, {{{0, 300}, {300, 450}}}, false);
  run_algebra_case("M5 random state 1x300", in, {{{0, 300}}}, true);
  run_algebra_case("M5 random state 300+150", cont, {{{0, 300}, {300, 450}}}, true);
  struct M6 {
    const char* label;
    GateKind gate;
    bool similar_keys;
  };
  const M6 m6[] = {{"M6a gates all -5", GateKind::kAllFloor, false},
                   {"M6b gates all ~0", GateKind::kAllZero, false},
                   {"M6c gates half -5/half 0", GateKind::kHalfHalf, false},
                   {"M6d keys equal, gates -5", GateKind::kAllFloor, true},
                   {"M6e keys equal, gates ~0", GateKind::kAllZero, true},
                   {"M6f keys equal, half/half", GateKind::kHalfHalf, true},
                   {"M6g keys equal, mixed", GateKind::kMixedRandom, true},
                   {"M6h random keys, mixed", GateKind::kMixedRandom, false}};
  uint32_t seed = 600;
  for (const M6& c : m6) {
    const Inputs m6_in = make_m6_inputs(200, seed++, c.gate, c.similar_keys);
    run_algebra_case(c.label, m6_in, {{{0, 130}}, {{130, 200}}}, false);
  }
}


void report(const char* what, const Errors& e) {
  std::printf("    %-28s rel_rms=%.3e cosine=%.9f max_err/rms=%.3e\n", what, e.rel_rms, e.cosine,
              e.max_over_rms);
}

void expect_close(const char* what, const Errors& e, double rel_rms_max, double cosine_min) {
  report(what, e);
  CHECK(std::isfinite(e.rel_rms) && e.rel_rms <= rel_rms_max, "%s: rel_rms %.3e > %.1e", what,
        e.rel_rms, rel_rms_max);
  CHECK(e.cosine >= cosine_min, "%s: cosine %.9f < %.6f", what, e.cosine, cosine_min);
}

// ---- oracle: recurrent kernel against CPU FP64 ----
void test_oracle(OnecatStream st) {
  std::printf("[oracle] recurrent kernel vs CPU FP64\n");
  const double kRms = 1e-4, kCos = 0.99999;
  {  // M1: one sequence, 1024 tokens, zero state
    std::printf("  M1: 1 x 1024, state 0\n");
    const Inputs in = make_inputs(1024, 11);
    const GpuInputs g(in);
    Dev<float> state(state_elems_per_slot());
    CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
    Dev<float> out(static_cast<size_t>(1024) * g_inner);
    const Batch b{{1024}, {0}};
    const Dev<int32_t> slots(b.slots), qsl(query_start(b));
    auto d = recurrent_desc(g, 0, b, 1024, state.p, slots.p, qsl.p, out.p);
    settle();
    CHECK(onecat_kda_recurrent_forward(&d, st) == ONECAT_OK, "recurrent M1: %s", onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
    std::vector<double> ref_state(state_elems_per_slot(), 0.0), ref_out(out.n, 0.0);
    cpu_recurrent(in, 0, 1024, ref_state, ref_out);
    const auto got_out = out.get();
    const auto got_state = state.get();
    expect_close("M1 output", compare(got_out, ref_out, 0, got_out.size()), kRms, kCos);
    expect_close("M1 final state", compare(got_state, ref_state, 0, got_state.size()), kRms, kCos);
  }
  {  // M4: 300 tokens, then 150 more continuing from the slot state
    std::printf("  M4: 300 + 150 continuing\n");
    const Inputs in = make_inputs(450, 44);
    const GpuInputs g(in);
    Dev<float> state(state_elems_per_slot());
    CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
    Dev<float> out(static_cast<size_t>(450) * g_inner);
    const Batch b1{{300}, {0}}, b2{{150}, {0}};
    const Dev<int32_t> slots(b1.slots), qsl1(query_start(b1)), qsl2(query_start(b2));
    auto d1 = recurrent_desc(g, 0, b1, 300, state.p, slots.p, qsl1.p, out.p);
    auto d2 = recurrent_desc(g, 300, b2, 150, state.p, slots.p, qsl2.p,
                             out.p + static_cast<size_t>(300) * g_inner);
    settle();
    CHECK(onecat_kda_recurrent_forward(&d1, st) == ONECAT_OK, "recurrent M4a");
    CHECK(onecat_kda_recurrent_forward(&d2, st) == ONECAT_OK, "recurrent M4b");
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
    std::vector<double> ref_state(state_elems_per_slot(), 0.0), ref_out(out.n, 0.0);
    cpu_recurrent(in, 0, 450, ref_state, ref_out);
    const auto got_out = out.get();
    const auto got_state = state.get();
    expect_close("M4 output (all 450)", compare(got_out, ref_out, 0, got_out.size()), kRms, kCos);
    expect_close("M4 output (last 150)",
                 compare(got_out, ref_out, static_cast<size_t>(300) * g_inner, got_out.size()), kRms, kCos);
    expect_close("M4 final state", compare(got_state, ref_state, 0, got_state.size()), kRms, kCos);
  }
}

// ---- Prep kernel of the chunk forward ----
size_t align256(size_t b) { return (b + 255) / 256 * 256; }

// The documented layout of ops_ssm.h, recomputed independently of the kernel source. The five operand
// sections are pairs: [0] the high halves, [1] the section of the low halves that follows it.
struct Layout {
  size_t g_cum;
  std::array<size_t, 2> a_bar, p_mat, k_tilde, q_tilde, k_gate;
  size_t sequences, total;
};
constexpr size_t kSequenceEntryBytes = 16;  // seq, chunk_begin, chunk_end, window_chunk as int32
// A call is processed in windows of `window_chunks` chunks of the caller's choice, numbered sequence after
// sequence; the workspace holds one. The cases run with this window unless they name another.
constexpr int kWindowChunks = 16;
// Chunks of a sequence of `tokens` tokens the chunk forward computes: its full chunks, or none when those are
// fewer than ONECAT_KDA_CHUNK_MIN_CHUNKS (every token of the sequence is then the recurrent kernel's).
int sequence_chunks(int tokens) { return tokens / kChunk >= ONECAT_KDA_CHUNK_MIN_CHUNKS ? tokens / kChunk : 0; }
// Chunks the workspace of a call is sized for: those of one sequence of all its tokens, an upper bound of
// the chunks of its sequences.
int chunk_capacity(int tokens) { return sequence_chunks(tokens); }
// What the chunk forward computes of a step: the counts of the sequences it takes. A caller gets them from
// onecat_kda_chunk_count(), which also leaves some mixed steps to the recurrent kernel; the tests of the
// forward itself run those steps through it too.
void count_chunks(OnecatKdaChunkDesc& d, const std::vector<int32_t>& offsets) {
  d.num_chunk_seqs = 0;
  d.num_chunks = 0;
  for (size_t s = 0; s + 1 < offsets.size(); ++s) {
    const int chunks = sequence_chunks(offsets[s + 1] - offsets[s]);
    d.num_chunk_seqs += chunks > 0 ? 1 : 0;
    d.num_chunks += chunks;
  }
}
// The bounds of a caller that knows the token and sequence counts of a step alone (a captured graph, replayed
// for every step of those counts): one sequence could hold every token, and as many sequences as the tokens
// allow could have chunks.
void bound_chunks(OnecatKdaChunkDesc& d) {
  d.num_chunks = chunk_capacity(d.num_tokens);
  d.num_chunk_seqs = std::min(d.num_seqs, d.num_chunks / ONECAT_KDA_CHUNK_MIN_CHUNKS);
}
// Chunks of the workspace per head: one entry of g_cum and 64 token rows of every other section per chunk
// of a window, in the order of the chunks.
size_t chunk_entries(int tokens, int window) {
  return static_cast<size_t>(std::min(chunk_capacity(tokens), window));
}
// Token row of token `i` of the chunk in entry `entry`, counted over all heads.
size_t workspace_row(size_t entries, int head, size_t entry, int i) {
  return (static_cast<size_t>(head) * entries + entry) * kChunk + static_cast<size_t>(i);
}

Layout expected_layout(int tokens, int window) {
  const size_t entries = chunk_entries(tokens, window);
  const size_t rows = entries * kChunk * g_heads;
  size_t next = 0;
  const auto section = [&next](size_t bytes) {
    const size_t at = next;
    next += align256(bytes);
    return at;
  };
  const auto pair = [&section](size_t bytes) {
    const size_t hi = section(bytes);
    return std::array<size_t, 2>{hi, section(bytes)};
  };
  Layout l{};
  l.g_cum = section(entries * g_heads * kDim * 4);
  l.a_bar = pair(rows * kChunk * 2);
  l.p_mat = pair(rows * kChunk * 2);
  l.k_tilde = pair(rows * kDim * 2);
  l.q_tilde = pair(rows * kDim * 2);
  l.k_gate = pair(rows * kDim * 2);
  l.sequences = section(entries * kSequenceEntryBytes);
  l.total = next;
  return l;
}

// An operand section as the recurrence reads it: x = hi + lo / 2^11.
struct PairView {
  const __half* hi;
  const __half* lo;
  double at(size_t i) const { return h2d(hi[i]) + h2d(lo[i]) / 2048.0; }
  bool is_zero(size_t i) const { return h2d(hi[i]) == 0.0 && h2d(lo[i]) == 0.0; }
};

PairView pair_view(const std::vector<uint8_t>& ws, const std::array<size_t, 2>& section) {
  return {reinterpret_cast<const __half*>(ws.data() + section[0]),
          reinterpret_cast<const __half*>(ws.data() + section[1])};
}

struct ChunkCall {
  Batch b;
  int tokens = 0;
  Dev<int32_t> slots, qsl;
  Dev<float> state, out;
  Dev<uint8_t> ws;
  OnecatKdaChunkDesc d{};
  ChunkCall(const GpuInputs& g, int first, const Batch& batch, int window = kWindowChunks)
      : b(batch),
        tokens(std::accumulate(batch.lens.begin(), batch.lens.end(), 0)),
        slots(batch.slots),
        qsl(query_start(batch)),
        state(state_elems_per_slot() * (std::max(*std::max_element(batch.slots.begin(), batch.slots.end()), 0) + 1)),
        out(static_cast<size_t>(tokens) * g_inner),
        ws(onecat_kda_chunk_workspace_bytes(tokens, g_heads, window)) {
    CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
    CUDA_OK(cudaMemset(out.p, 0, out.n * sizeof(float)));
    if (ws.n > 0) CUDA_OK(cudaMemset(ws.p, 0xFF, ws.n));  // 0xFF bytes are NaN as FP32 and as FP16
    bind_inputs(d, g, first);
    d.ssm_state = state.p;
    d.state_slots = slots.p;
    d.query_start_loc = qsl.p;
    d.output = out.p;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_seqs = static_cast<int32_t>(batch.lens.size());
    d.num_tokens = tokens;
    d.window_chunks = window;
    count_chunks(d, query_start(batch));
    settle();
  }
};

// The recurrent call that follows the chunk forward on the same step: the tokens the chunk forward leaves.
OnecatKdaRecurrentDesc rest_desc(const OnecatKdaChunkDesc& c) {
  OnecatKdaRecurrentDesc r{};
  r.qkv = c.qkv;
  r.g_raw = c.g_raw;
  r.beta_raw = c.beta_raw;
  r.a_log = c.a_log;
  r.dt_bias = c.dt_bias;
  r.ssm_state = c.ssm_state;
  r.state_slots = c.state_slots;
  r.query_start_loc = c.query_start_loc;
  r.output = c.output;
  r.num_seqs = c.num_seqs;
  r.num_tokens = c.num_tokens;
  r.num_heads = c.num_heads;
  r.head_dim = c.head_dim;
  r.qkv_row_stride = c.qkv_row_stride;
  r.beta_row_stride = c.beta_row_stride;
  r.chunk_tokens = ONECAT_KDA_CHUNK_TOKENS;
  r.lower_bound = c.lower_bound;
  r.scale = c.scale;
  return r;
}

// The chunked prefill of a step as a caller runs it: the chunk forward for the full chunks of every long
// enough sequence, then the recurrent kernel for the other tokens.
OnecatStatus prefill_forward(const OnecatKdaChunkDesc& c, OnecatStream st) {
  const OnecatStatus chunks = onecat_kda_chunk_prefill_forward(&c, st);
  if (chunks != ONECAT_OK) return chunks;
  const OnecatKdaRecurrentDesc rest = rest_desc(c);
  return onecat_kda_recurrent_forward(&rest, st);
}

bool all_bytes_ff(const std::vector<uint8_t>& ws, size_t offset, size_t bytes) {
  for (size_t i = 0; i < bytes; ++i) {
    if (ws[offset + i] != 0xFF) return false;
  }
  return true;
}

// The 64 token rows of entry `entry` of every [H][T][*] section of every head still carry the poison pattern.
bool matrices_untouched(const std::vector<uint8_t>& ws, const Layout& L, size_t entries, size_t entry) {
  struct Section {
    std::array<size_t, 2> offsets;
    size_t row_bytes;
  };
  const Section sections[] = {{L.a_bar, kChunk * 2}, {L.p_mat, kChunk * 2},   {L.k_tilde, kDim * 2},
                              {L.q_tilde, kDim * 2}, {L.k_gate, kDim * 2}};
  for (int head = 0; head < g_heads; ++head) {
    for (const Section& sec : sections) {
      const size_t at = workspace_row(entries, head, entry, 0) * sec.row_bytes;
      for (size_t offset : sec.offsets) {
        if (!all_bytes_ff(ws, offset + at, kChunk * sec.row_bytes)) return false;
      }
    }
  }
  return true;
}

// The FP64 model of the prep inputs, laid out [row = token * H + head]: g_cum (log2 units, chunk-local), the
// normalised q and k, sigmoid(beta_raw). Only the tokens of the chunks the forward computes are filled.
struct PrepReference {
  std::vector<double> g_cum, beta, q, k;
};

// A_bar, P and the tiles (the values of their pairs) against the FP64 intermediates of kda_chunk_ref.h,
// computed from the PrepReference (the kernel keeps its own copy of these values in shared memory only).
// Error measures, each the largest over the rows of a case:
//   A_bar   per row: max_j |got - ref| / max_j |ref|
//   P       per row: max_j |got - ref| / max_j S_j, S_j = sum of the absolute terms of the dot product
//   tiles   per row: max_c |got - ref| / max_c |x[c]|, x the normalised k (K~, Kg) or q (Q~) of the row: the
//           decay only shrinks an element, so the error is judged against what the row can contribute
// The limits sit above the measured values (printed per case; on a Tesla V100 at most 1.4e-6, 2.9e-7 and
// 8.4e-7): a pair holds 22 bits (2.4e-7), the matrices are FP32 sums of 128 terms and A_bar an FP32
// inversion.
// Everything the kernel must write as zero (A_bar and P above the diagonal) must be 0 in both halves.
constexpr double kAbarRowMax = 5e-6, kPRowMax = 1e-6, kTileRowMax = 2e-6;
constexpr double kGcumAbsMax = 1e-7;

struct PrepErrors {
  double abar_row = 0, p_row = 0, tile_row = 0;
  size_t non_finite = 0, wrong_zero = 0, rows = 0;
  size_t worst_token = 0;
  int worst_head = 0;
};

void check_prep_tiles(const char* label, const std::vector<uint8_t>& ws, const Layout& L, const PrepReference& ref_in,
                      const Batch& b, size_t entries) {
  const double* q = ref_in.q.data();
  const double* k = ref_in.k.data();
  const double* g = ref_in.g_cum.data();
  const double* beta = ref_in.beta.data();
  const PairView a_bar = pair_view(ws, L.a_bar), p_mat = pair_view(ws, L.p_mat);
  const PairView tiles[3] = {pair_view(ws, L.k_tilde), pair_view(ws, L.q_tilde), pair_view(ws, L.k_gate)};
  std::vector<PrepErrors> per_head(g_heads);
  auto worker = [&](int head_lo, int head_hi) {
    for (int head = head_lo; head < head_hi; ++head) {
      PrepErrors& e = per_head[head];
      int seq_begin = 0;
      size_t seq_entry0 = 0;  // entry of the first chunk of the sequence: the chunks are numbered through the call
      for (size_t s = 0; s < b.lens.size(); ++s) {
        const int seq_chunks = sequence_chunks(b.lens[s]);
        for (int chunk = 0; chunk < seq_chunks && b.slots[s] >= 0; ++chunk) {
          const int c0 = chunk * kChunk;
          kda_ref::ChunkOperands op;
          op.len = kChunk;
          op.q.resize(static_cast<size_t>(kChunk) * kDim);
          op.k = op.g = op.q;
          op.beta.resize(kChunk);
          for (int i = 0; i < kChunk; ++i) {
            const size_t ti = static_cast<size_t>(seq_begin + c0 + i);
            op.beta[i] = beta[ti * g_heads + head];
            for (int c = 0; c < kDim; ++c) {
              const size_t src = (ti * g_heads + head) * kDim + c, dst = static_cast<size_t>(i) * kDim + c;
              op.q[dst] = q[src];
              op.k[dst] = k[src];
              op.g[dst] = g[src];
            }
          }
          const kda_ref::ChunkTerms terms = kda_ref::chunk_terms(op);
          for (int i = 0; i < kChunk; ++i) {
            const size_t ti = static_cast<size_t>(seq_begin + c0 + i);
            const size_t row = workspace_row(entries, head, seq_entry0 + static_cast<size_t>(chunk), i);
            double ref_max = 0, mag_max = 0, abar_diff = 0, p_diff = 0;
            for (int j = 0; j < kChunk; ++j) {
              const bool inside = j <= i;
              const size_t at = row * kChunk + j;
              const double ref_ab = inside ? terms.a_bar[static_cast<size_t>(i) * kChunk + j] : 0.0;
              const double ref_p = inside ? terms.aqk[static_cast<size_t>(i) * kChunk + j] : 0.0;
              const double got_ab = a_bar.at(at), got_p = p_mat.at(at);
              if (!std::isfinite(got_ab) || !std::isfinite(got_p)) ++e.non_finite;
              if (!inside && !(a_bar.is_zero(at) && p_mat.is_zero(at))) ++e.wrong_zero;
              ref_max = std::max(ref_max, std::fabs(ref_ab));
              mag_max = std::max(mag_max, inside ? terms.aqk_abs[static_cast<size_t>(i) * kChunk + j] : 0.0);
              abar_diff = std::max(abar_diff, std::fabs(got_ab - ref_ab));
              p_diff = std::max(p_diff, std::fabs(got_p - ref_p));
            }
            const double abar_err = abar_diff / ref_max, p_err = mag_max > 0 ? p_diff / mag_max : p_diff;
            if (abar_err > e.abar_row) {
              e.worst_token = ti;
              e.worst_head = head;
            }
            e.abar_row = std::max(e.abar_row, abar_err);
            e.p_row = std::max(e.p_row, p_err);
            ++e.rows;
            double k_max = 0, q_max = 0;
            for (int c = 0; c < kDim; ++c) {
              k_max = std::max(k_max, std::fabs(op.k[static_cast<size_t>(i) * kDim + c]));
              q_max = std::max(q_max, std::fabs(op.q[static_cast<size_t>(i) * kDim + c]));
            }
            const std::vector<double>* refs[3] = {&terms.k_tilde, &terms.q_tilde, &terms.k_gate};
            const double row_max[3] = {k_max, q_max, k_max};
            for (int t = 0; t < 3; ++t) {
              double diff = 0;
              for (int c = 0; c < kDim; ++c) {
                const double ref = (*refs[t])[static_cast<size_t>(i) * kDim + c], got = tiles[t].at(row * kDim + c);
                if (!std::isfinite(got)) ++e.non_finite;
                diff = std::max(diff, std::fabs(got - ref));
              }
              e.tile_row = std::max(e.tile_row, diff / row_max[t]);
            }
          }
        }
        seq_begin += b.lens[s];
        seq_entry0 += static_cast<size_t>(seq_chunks);
      }
    }
  };
  const int n_threads = 8;
  std::vector<std::thread> pool;
  for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker, i * g_heads / n_threads, (i + 1) * g_heads / n_threads);
  for (auto& th : pool) th.join();
  PrepErrors all;
  for (const PrepErrors& e : per_head) {
    all.non_finite += e.non_finite;
    all.wrong_zero += e.wrong_zero;
    all.rows += e.rows;
    all.tile_row = std::max(all.tile_row, e.tile_row);
    all.p_row = std::max(all.p_row, e.p_row);
    if (e.abar_row > all.abar_row) {
      all.abar_row = e.abar_row;
      all.worst_token = e.worst_token;
      all.worst_head = e.worst_head;
    }
  }
  std::printf("    %-26s A_bar: err=%.2e | P: err=%.2e | tiles: err=%.2e | nan/inf=%zu nonzero_outside=%zu (rows=%zu)\n",
              label, all.abar_row, all.p_row, all.tile_row, all.non_finite, all.wrong_zero, all.rows);
  CHECK(all.non_finite == 0, "%s: non-finite entries in A_bar / P / tiles", label);
  CHECK(all.wrong_zero == 0, "%s: A_bar / P not zero above the diagonal", label);
  CHECK(all.abar_row <= kAbarRowMax, "%s: A_bar row error %.3e > %.1e (token %zu head %d)", label, all.abar_row,
        kAbarRowMax, all.worst_token, all.worst_head);
  CHECK(all.p_row <= kPRowMax, "%s: P row error %.3e > %.1e", label, all.p_row, kPRowMax);
  CHECK(all.tile_row <= kTileRowMax, "%s: tile row error %.3e > %.1e", label, all.tile_row, kTileRowMax);
}

// The prep outputs against FP64 for tokens [first, first + sum(lens)) of `in`, laid out as the call sees them.
void run_prep_case(OnecatStream st, const char* label, const Inputs& in, const GpuInputs& g, int first,
                   const Batch& b) {
  ChunkCall call(g, first, b);
  const int num_seqs = static_cast<int>(b.lens.size());
  const Layout L = expected_layout(call.tokens, kWindowChunks);
  const size_t ws_bytes = onecat_kda_chunk_workspace_bytes(call.tokens, g_heads, kWindowChunks);
  CHECK(ws_bytes == L.total, "%s: workspace_bytes %zu, documented formula %zu", label, ws_bytes, L.total);
  if (ws_bytes != L.total) return;  // the section offsets below would be wrong
  // The workspace is read back below, and after a call it holds the last window: one window per case.
  CHECK(chunk_capacity(call.tokens) <= kWindowChunks, "%s: the prep cases need a call of one window", label);
  if (chunk_capacity(call.tokens) > kWindowChunks) return;
  // Launched with the bounds of the call instead of its counts: the blocks past the chunks and the rows past
  // the sequences must leave the workspace alone, which is read back below.
  bound_chunks(call.d);
  const OnecatStatus status = onecat_kda_chunk_prefill_forward(&call.d, st);
  CHECK(status == ONECAT_OK, "%s: forward returned %d (%s)", label, static_cast<int>(status), onecat_last_error());
  CHECK(onecat_stream_sync(st) == ONECAT_OK, "%s: sync", label);

  const auto ws = call.ws.get();
  const auto out = call.out.get();
  const size_t rows = call.tokens * static_cast<size_t>(g_heads);
  PrepReference ref;
  ref.g_cum.assign(rows * kDim, 0.0);
  ref.beta.assign(rows, 0.0);
  ref.q.assign(rows * kDim, 0.0);
  ref.k = ref.q;

  const double scale = std::pow(static_cast<double>(kDim), -0.5);
  double g_rel_max = 0;
  size_t checked = 0, skipped_tokens = 0, rest_tokens = 0, rest_written = 0;
  int rel_begin = 0;
  // g_cum entry bytes of one chunk (all heads); a chunk is written iff its sequence is not skipped.
  const size_t entry_bytes = static_cast<size_t>(g_heads) * kDim * 4;
  const size_t entries = chunk_entries(call.tokens, kWindowChunks);
  std::vector<int> entry_owner(entries, -1);  // sequence whose chunk uses the entry; -1: nobody
  // The entry of a chunk is its number in the call: the chunks of the sequences before it (those of a
  // skipped sequence count) and its place in its own sequence (`seq_chunk0` is the first chunk of the sequence).
  size_t seq_chunk0 = 0;
  for (size_t s = 0; s < b.lens.size(); ++s) {
    const int len = b.lens[s];
    const int chunks = sequence_chunks(len);
    const int chunk_tokens = chunks * kChunk;
    // The tokens behind the chunks are the recurrent kernel's: the chunk forward leaves their output rows.
    for (int i = chunk_tokens; i < len; ++i) {
      ++rest_tokens;
      const float* row = out.data() + static_cast<size_t>(rel_begin + i) * g_inner;
      rest_written += std::any_of(row, row + g_inner, [](float v) { return v != 0.0f; }) ? 1 : 0;
    }
    if (b.slots[s] < 0) {
      skipped_tokens += static_cast<size_t>(len);
      for (int chunk = 0; chunk < chunks; ++chunk) {
        const size_t e = seq_chunk0 + static_cast<size_t>(chunk);
        CHECK(e < entries && all_bytes_ff(ws, L.g_cum + e * entry_bytes, entry_bytes),
              "%s: skipped sequence %zu chunk %d wrote g_cum entry %zu", label, s, chunk, e);
      }
      rel_begin += len;
      seq_chunk0 += static_cast<size_t>(chunks);
      continue;
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const size_t e = seq_chunk0 + static_cast<size_t>(chunk);
      CHECK(e < entries && entry_owner[e] < 0, "%s: seq %zu chunk %d: g_cum entry %zu out of range or taken by seq %d",
            label, s, chunk, e, e < entries ? entry_owner[e] : -2);
      if (e < entries) entry_owner[e] = static_cast<int>(s);
    }
    for (int head = 0; head < g_heads; ++head) {
      const double gate_scale = std::exp(static_cast<double>(in.a_log[head]));
      std::vector<double> run(kDim, 0.0);
      for (int i = 0; i < chunk_tokens; ++i) {
        if (i % kChunk == 0) std::fill(run.begin(), run.end(), 0.0);
        const size_t t_in = static_cast<size_t>(first + rel_begin + i);
        const size_t row = (static_cast<size_t>(rel_begin + i) * g_heads + head);
        // The kernel stores g_cum only for the last token of a chunk; the rest is covered by the tiles.
        const bool chunk_end = i % kChunk == kChunk - 1;
        for (int c = 0; c < kDim; ++c) {
          const double gr = h2d(in.g_raw[t_in * g_inner + head * kDim + c]);
          run[c] += kLowerBound * sigmoid64(gate_scale * (gr + in.dt_bias[head * kDim + c]));
          const double expected = run[c] / std::log(2.0);
          ref.g_cum[row * kDim + c] = expected;
          if (chunk_end) {
            float got = 0;
            const size_t entry = seq_chunk0 + static_cast<size_t>(i / kChunk);
            std::memcpy(&got, ws.data() + L.g_cum + ((entry * g_heads + head) * kDim + c) * 4, 4);
            g_rel_max = std::max(g_rel_max, std::fabs(got - expected) / (std::fabs(expected) + 1e-30));
            // The gate steps are FP32, their sum is FP64 (measured: 8e-8 relative). A gate close to 0 is the
            // sigmoid of a large negative FP32 argument and carries the rounding of that argument as a
            // relative error (measured: 1e-5 on sums near 1e-17), so the limit has an absolute part: 1e-7 in
            // G changes the decay 2^G by less than one FP32 ulp.
            CHECK(std::isfinite(got) && std::fabs(got - expected) <= 1e-6 * std::fabs(expected) + kGcumAbsMax,
                  "%s: g_cum seq %zu tok %d head %d ch %d got %.9e ref %.9e", label, s, i, head, c, got, expected);
          }
        }
        ref.beta[row] = sigmoid64(h2d(in.beta_raw[t_in * g_beta_stride + head]));
        const __half* qkv_row = in.qkv.data() + t_in * g_qkv_stride;
        double q_sq = 0, k_sq = 0;
        for (int c = 0; c < kDim; ++c) {
          q_sq += h2d(qkv_row[head * kDim + c]) * h2d(qkv_row[head * kDim + c]);
          k_sq += h2d(qkv_row[g_inner + head * kDim + c]) * h2d(qkv_row[g_inner + head * kDim + c]);
        }
        const double qn = scale / std::sqrt(q_sq + 1e-6), kn = 1.0 / std::sqrt(k_sq + 1e-6);
        for (int c = 0; c < kDim; ++c) {
          ref.q[row * kDim + c] = h2d(qkv_row[head * kDim + c]) * qn;
          ref.k[row * kDim + c] = h2d(qkv_row[g_inner + head * kDim + c]) * kn;
        }
        ++checked;
      }
    }
    rel_begin += len;
    seq_chunk0 += static_cast<size_t>(chunks);
  }
  CHECK(rest_written == 0, "%s: the chunk forward wrote %zu of the %zu output rows that are the recurrent kernel's", label,
        rest_written, rest_tokens);
  // An entry no chunk of a sequence with a slot uses (a skipped sequence, the capacity past the last chunk)
  // keeps the poison pattern in every section.
  size_t unused = 0, stray = 0;
  for (size_t e = 0; e < entries; ++e) {
    if (entry_owner[e] >= 0) continue;
    ++unused;
    stray += all_bytes_ff(ws, L.g_cum + e * entry_bytes, entry_bytes) && matrices_untouched(ws, L, entries, e) ? 0 : 1;
  }
  CHECK(stray == 0, "%s: %zu of the %zu entries that belong to no chunk were written", label, stray, unused);
  // The list the recurrence reads its sequence from: one entry per sequence that has chunks (a skipped
  // one too, the recurrence looks at its slot), in order, with its chunks and the entry of its first chunk;
  // the other rows of the recurrence (in one window: as many as the caller says the call has sequences with
  // chunks, here the bound) hold no sequence.
  const size_t list_rows = static_cast<size_t>(call.d.num_chunk_seqs);
  auto list_entry = [&](size_t row) {
    std::array<int32_t, 4> entry{};
    std::memcpy(entry.data(), ws.data() + L.sequences + row * kSequenceEntryBytes, kSequenceEntryBytes);
    return entry;
  };
  size_t list_row = 0, list_chunk0 = 0, list_wrong = 0;
  for (size_t s = 0; s < b.lens.size(); ++s) {
    const int chunks = sequence_chunks(b.lens[s]);
    if (chunks > 0) {
      const std::array<int32_t, 4> want{static_cast<int32_t>(s), 0, chunks, static_cast<int32_t>(list_chunk0)};
      list_wrong += list_row < list_rows && list_entry(list_row) == want ? 0 : 1;
      ++list_row;
    }
    list_chunk0 += static_cast<size_t>(chunks);
  }
  for (; list_row < list_rows; ++list_row) {
    list_wrong += list_entry(list_row)[0] == -1 ? 0 : 1;
  }
  CHECK(list_wrong == 0, "%s: %zu of the %zu entries of the sequence list are wrong", label, list_wrong, list_rows);
  check_prep_tiles(label, ws, L, ref, b, entries);

  std::printf("  %-26s tokens=%4d seqs=%d g_cum(last rows) max_rel=%.2e skipped_tokens=%zu rest_tokens=%zu "
              "unused_entries=%zu (rows=%zu)\n",
              label, call.tokens, num_seqs, g_rel_max, skipped_tokens, rest_tokens, unused, checked);
}

void test_prep(OnecatStream st) {
  std::printf("[prep kernel] g_cum (last rows) and A_bar / P / tiles vs CPU FP64\n");
  const Inputs in = make_inputs(1024, 7);
  const GpuInputs g(in);
  run_prep_case(st, "M1 1x1024", in, g, 0, Batch{{1024}, {0}});
  for (int len : {64, 127, 128, 129, 191, 1000}) {
    char label[32];
    std::snprintf(label, sizeof(label), "M2 1x%d", len);
    run_prep_case(st, label, in, g, 0, Batch{{len}, {0}});
  }
  run_prep_case(st, "M3 [200,64,333,70] s5,0,2,-1", in, g, 0, Batch{{200, 64, 333, 70}, {5, 0, 2, -1}});
  // Sequences the chunk kernel does not take between the others: they take no entry.
  const Inputs m7_in = make_inputs(520, 77);
  const GpuInputs m7_g(m7_in);
  run_prep_case(st, "M7a [200,64,1,128,127]", m7_in, m7_g, 0, Batch{{200, 64, 1, 128, 127}, {0, 1, 2, 3, 4}});
  run_prep_case(st, "M7b [200,0,64,1,128,127,0]", m7_in, m7_g, 0, Batch{{200, 0, 64, 1, 128, 127, 0}, {0, 1, 2, 3, 4, 5, 6}});
  run_prep_case(st, "M7c [200,64,1,128,127] skip 1,3", m7_in, m7_g, 0, Batch{{200, 64, 1, 128, 127}, {0, -1, 2, -1, 4}});
  run_prep_case(st, "M4a first 300", in, g, 0, Batch{{300}, {0}});
  run_prep_case(st, "M4b continuation 150", in, g, 300, Batch{{150}, {0}});

  struct M6 {
    const char* label;
    GateKind gate;
    bool similar_keys;
  };
  const M6 m6[] = {{"M6a gates all -5", GateKind::kAllFloor, false},
                   {"M6b gates all ~0", GateKind::kAllZero, false},
                   {"M6c gates half -5/half 0", GateKind::kHalfHalf, false},
                   {"M6d keys equal, gates -5", GateKind::kAllFloor, true},
                   {"M6e keys equal, gates ~0", GateKind::kAllZero, true},
                   {"M6f keys equal, half/half", GateKind::kHalfHalf, true},
                   {"M6g keys equal, mixed", GateKind::kMixedRandom, true},
                   {"M6h random keys, mixed", GateKind::kMixedRandom, false}};
  uint32_t seed = 600;
  for (const M6& c : m6) {
    const Inputs m6_in = make_m6_inputs(200, seed++, c.gate, c.similar_keys);
    const GpuInputs m6_g(m6_in);
    run_prep_case(st, c.label, m6_in, m6_g, 0, Batch{{130, 70}, {0, 1}});
  }
}

// ---- chunked prefill end to end ----
// The chunked prefill (chunk forward, then the recurrent kernel for the other tokens) is not bit-identical
// to the recurrent kernel alone: the order of the sums differs, and the operands of the tensor-core products
// are pairs of 22 bits. It is judged, like the recurrent kernel, against the FP64 model. The limits are
// calibrated on the measured errors (printed per case, next to those of the recurrent kernel): ordinary
// inputs sit at 1.7e-7..4.3e-7 relative RMS (the recurrent kernel at 1e-7..5e-7), the limit is 1e-6.
// Near-parallel keys (M6e..g: keys equal up to 1e-3, beta ~ 1, hardly any decay) are ill-conditioned: the
// delta rule then works on the DIFFERENCES of keys; they sit at up to 1.9e-6 (the recurrent kernel at
// 2e-7..4e-7), their limit is 5e-6.
constexpr double kOutRmsMax = 1e-6, kNearParallelRmsMax = 5e-6;
constexpr double kOutCosMin = 1.0 - 1e-10;

struct CallSpec {
  int first;
  Batch batch;
};

struct OutputCase {
  std::string label;
  Inputs in;
  std::vector<CallSpec> calls;
  int slot_count;
  float state_sigma;  // 0: zero initial state, else N(0, sigma) per element (M5)
  double rms_max = kOutRmsMax;  // output and state limit
};

std::vector<double> to_double(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

// FNV-1a over the bytes: the before / after proof that a change leaves the outputs of a kernel bit-identical.
uint64_t fnv1a(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ull;
  const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
  for (size_t i = 0; i < v.size() * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
  return h;
}

void run_output_case(OnecatStream st, const OutputCase& c) {
  std::printf("  %s\n", c.label.c_str());
  const GpuInputs g(c.in);
  const size_t slot_elems = state_elems_per_slot();
  std::vector<float> init(slot_elems * c.slot_count, 0.0f);
  if (c.state_sigma > 0.0f) {
    std::mt19937 rng(1234);
    std::normal_distribution<float> n(0.0f, c.state_sigma);
    for (auto& v : init) v = n(rng);
  }
  Dev<float> state_chunk(init), state_rec(init);
  Dev<float> out_chunk(static_cast<size_t>(c.in.tokens) * g_inner), out_rec(out_chunk.n);
  CUDA_OK(cudaMemset(out_chunk.p, 0, out_chunk.n * sizeof(float)));
  CUDA_OK(cudaMemset(out_rec.p, 0, out_rec.n * sizeof(float)));

  std::vector<std::vector<double>> ref_state(c.slot_count);
  for (int s = 0; s < c.slot_count; ++s) {
    ref_state[s].assign(init.begin() + s * slot_elems, init.begin() + (s + 1) * slot_elems);
  }
  std::vector<double> ref_out(out_chunk.n, 0.0);
  std::vector<bool> touched(c.slot_count, false);
  std::vector<bool> skipped_row(c.in.tokens, false);

  for (const CallSpec& call : c.calls) {
    const int tokens = std::accumulate(call.batch.lens.begin(), call.batch.lens.end(), 0);
    const Dev<int32_t> slots(call.batch.slots), qsl(query_start(call.batch));
    const Dev<uint8_t> ws(onecat_kda_chunk_workspace_bytes(tokens, g_heads, kWindowChunks));
    settle();
    OnecatKdaChunkDesc d{};
    bind_inputs(d, g, call.first);
    d.ssm_state = state_chunk.p;
    d.state_slots = slots.p;
    d.query_start_loc = qsl.p;
    d.output = out_chunk.p + static_cast<size_t>(call.first) * g_inner;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_seqs = static_cast<int32_t>(call.batch.lens.size());
    d.num_tokens = tokens;
    d.window_chunks = kWindowChunks;
    count_chunks(d, query_start(call.batch));
    CHECK(prefill_forward(d, st) == ONECAT_OK, "%s: chunked prefill: %s", c.label.c_str(), onecat_last_error());
    auto r = recurrent_desc(g, call.first, call.batch, tokens, state_rec.p, slots.p, qsl.p,
                            out_rec.p + static_cast<size_t>(call.first) * g_inner);
    CHECK(onecat_kda_recurrent_forward(&r, st) == ONECAT_OK, "%s: recurrent forward: %s", c.label.c_str(),
          onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "%s: sync", c.label.c_str());
    int offset = 0;
    for (size_t sq = 0; sq < call.batch.lens.size(); ++sq) {
      const int len = call.batch.lens[sq], slot = call.batch.slots[sq];
      if (slot >= 0) {
        touched[slot] = true;
        cpu_recurrent(c.in, call.first + offset, call.first + offset + len, ref_state[slot], ref_out);
      } else {
        for (int i = 0; i < len; ++i) skipped_row[call.first + offset + i] = true;
      }
      offset += len;
    }
  }

  const auto got_out = out_chunk.get(), rec_out = out_rec.get();
  const auto got_state = state_chunk.get(), rec_state = state_rec.get();
  std::printf("    hash chunk output %016llx state %016llx\n", static_cast<unsigned long long>(fnv1a(got_out)),
              static_cast<unsigned long long>(fnv1a(got_state)));
  const auto rec_out_d = to_double(rec_out);
  const auto rec_state_d = to_double(rec_state);
  report("output  chunk vs CPU", compare(got_out, ref_out, 0, got_out.size()));
  report("output  chunk vs GPU rec", compare(got_out, rec_out_d, 0, got_out.size()));
  report("output  GPU rec vs CPU", compare(rec_out, ref_out, 0, rec_out.size()));
  const Errors out_cpu = compare(got_out, ref_out, 0, got_out.size());
  const Errors out_rec_err = compare(got_out, rec_out_d, 0, got_out.size());
  CHECK(std::isfinite(out_cpu.rel_rms) && out_cpu.rel_rms <= c.rms_max && out_cpu.cosine >= kOutCosMin,
        "%s: output vs CPU rel_rms %.3e cosine %.12f", c.label.c_str(), out_cpu.rel_rms, out_cpu.cosine);
  CHECK(std::isfinite(out_rec_err.rel_rms) && out_rec_err.rel_rms <= c.rms_max && out_rec_err.cosine >= kOutCosMin,
        "%s: output vs recurrent rel_rms %.3e cosine %.12f", c.label.c_str(), out_rec_err.rel_rms, out_rec_err.cosine);
  // Where no sequence has the chunks the chunk forward takes, the chunked prefill is the recurrent kernel.
  const bool recurrent_only = std::all_of(c.calls.begin(), c.calls.end(), [](const CallSpec& call) {
    return std::all_of(call.batch.lens.begin(), call.batch.lens.end(), [](int len) { return sequence_chunks(len) == 0; });
  });
  if (recurrent_only) {
    std::printf("    no sequence of %d chunks: the bits of the recurrent kernel alone\n", ONECAT_KDA_CHUNK_MIN_CHUNKS);
    CHECK(std::memcmp(got_out.data(), rec_out.data(), got_out.size() * sizeof(float)) == 0 &&
              std::memcmp(got_state.data(), rec_state.data(), got_state.size() * sizeof(float)) == 0,
          "%s: sequences below %d chunks differ from the recurrent kernel alone", c.label.c_str(),
          ONECAT_KDA_CHUNK_MIN_CHUNKS);
  }

  for (int sl = 0; sl < c.slot_count; ++sl) {
    const size_t lo = sl * slot_elems, hi = lo + slot_elems;
    if (!touched[sl]) {
      CHECK(std::memcmp(got_state.data() + lo, init.data() + lo, slot_elems * sizeof(float)) == 0,
            "%s: unused slot %d was modified", c.label.c_str(), sl);
      continue;
    }
    std::vector<double> ref(ref_state[sl]);
    char what[48];
    std::snprintf(what, sizeof(what), "state slot %d chunk vs CPU", sl);
    const Errors e_cpu = compare(got_state, [&] {
      std::vector<double> full(got_state.size(), 0.0);
      std::copy(ref.begin(), ref.end(), full.begin() + lo);
      return full;
    }(), lo, hi);
    report(what, e_cpu);
    std::snprintf(what, sizeof(what), "state slot %d chunk vs GPU rec", sl);
    const Errors e_rec = compare(got_state, rec_state_d, lo, hi);
    report(what, e_rec);
    CHECK(std::isfinite(e_cpu.rel_rms) && e_cpu.rel_rms <= c.rms_max, "%s: slot %d state vs CPU rel_rms %.3e",
          c.label.c_str(), sl, e_cpu.rel_rms);
    CHECK(std::isfinite(e_rec.rel_rms) && e_rec.rel_rms <= c.rms_max, "%s: slot %d state vs recurrent rel_rms %.3e",
          c.label.c_str(), sl, e_rec.rel_rms);
  }
  for (int t = 0; t < c.in.tokens; ++t) {
    if (!skipped_row[t]) continue;
    for (int i = 0; i < g_inner; ++i) {
      if (got_out[static_cast<size_t>(t) * g_inner + i] != 0.0f) {
        CHECK(false, "%s: output row %d of a skipped sequence was written", c.label.c_str(), t);
        break;
      }
    }
  }
}

void test_chunk_output(OnecatStream st) {
  std::printf("[chunked prefill] output and final state vs CPU FP64 and vs the GPU recurrent kernel alone\n");
  const Inputs main_in = make_inputs(1024, 7);
  auto one = [](int len, int slot) { return CallSpec{0, Batch{{len}, {slot}}}; };
  run_output_case(st, {"M1 1x1024, state 0", main_in, {one(1024, 0)}, 1, 0.0f});
  for (int len : {64, 127, 128, 129, 191, 1000}) {
    run_output_case(st, {"M2 1x" + std::to_string(len) + ", state 0", main_in, {one(len, 0)}, 1, 0.0f});
  }
  const Inputs long_in = make_inputs(2049, 9);
  for (int len : {511, 512, 513, 1023, 1025, 2047, 2048, 2049}) {
    run_output_case(st, {"M2 1x" + std::to_string(len) + ", state 0", long_in, {one(len, 0)}, 1, 0.0f});
  }
  run_output_case(st, {"M3 [200,64,333,70] slots 5,0,2,-1, random state", main_in,
                       {CallSpec{0, Batch{{200, 64, 333, 70}, {5, 0, 2, -1}}}}, 6, 0.1f});
  const Inputs m4_in = make_inputs(450, 44);
  run_output_case(st, {"M4 300 + 150 continuing", m4_in, {one(300, 0), CallSpec{300, Batch{{150}, {0}}}}, 1, 0.0f});
  const Inputs m7_in = make_inputs(520, 77);
  run_output_case(st, {"M7a [200,64,1,128,127]", m7_in, {CallSpec{0, Batch{{200, 64, 1, 128, 127}, {0, 1, 2, 3, 4}}}}, 5, 0.1f});
  run_output_case(st, {"M7b [200,0,64,1,128,127,0] skip 3", m7_in,
                       {CallSpec{0, Batch{{200, 0, 64, 1, 128, 127, 0}, {0, 1, 2, -1, 4, 5, 6}}}}, 7, 0.1f});
  // 29 chunks, two windows: sequence 1 spans the cut; the skipped sequence takes chunks of the second and
  // the last one has a single chunk, which is the recurrent kernel's.
  run_output_case(st, {"M8 [700,900,0,333,70] slots 3,0,1,-1,2 (2 windows), random state",
                       make_inputs(2003, 88), {CallSpec{0, Batch{{700, 900, 0, 333, 70}, {3, 0, 1, -1, 2}}}}, 4, 0.1f});
  run_output_case(st, {"M5 1x300, random state 0.1", make_inputs(300, 55), {one(300, 0)}, 1, 0.1f});
  run_output_case(st, {"M5b 1x200, random state 1.0", make_inputs(200, 56), {one(200, 0)}, 1, 1.0f});

  struct M6 {
    const char* label;
    GateKind gate;
    bool similar_keys;
  };
  const M6 m6[] = {{"M6a gates all -5", GateKind::kAllFloor, false},
                   {"M6b gates all ~0", GateKind::kAllZero, false},
                   {"M6c gates half -5/half 0", GateKind::kHalfHalf, false},
                   {"M6d keys equal, gates -5", GateKind::kAllFloor, true},
                   {"M6e keys equal, gates ~0", GateKind::kAllZero, true},
                   {"M6f keys equal, half/half", GateKind::kHalfHalf, true},
                   {"M6g keys equal, mixed", GateKind::kMixedRandom, true},
                   {"M6h random keys, mixed", GateKind::kMixedRandom, false}};
  uint32_t seed = 600;
  for (const M6& c : m6) {
    const bool near_parallel = c.similar_keys && c.gate != GateKind::kAllFloor;  // M6e, M6f, M6g
    run_output_case(st, {c.label, make_m6_inputs(200, seed++, c.gate, c.similar_keys),
                         {CallSpec{0, Batch{{130, 70}, {0, 1}}}}, 2, 0.0f,
                         near_parallel ? kNearParallelRmsMax : kOutRmsMax});
  }
  run_output_case(st, {"M6i half/half 1x1024 (long run)", make_m6_inputs(1024, 700, GateKind::kHalfHalf, false),
                       {one(1024, 0)}, 1, 0.0f});
  run_output_case(st, {"M6j half/half 1x300, random state 1.0", make_m6_inputs(300, 701, GateKind::kHalfHalf, false),
                       {one(300, 0)}, 1, 1.0f});
}

// ---- batch invariance ----
// Chunks start at the first token of every sequence, no block reads another sequence, and which tokens of a
// sequence the forward computes depends on that sequence alone. So what a sequence gets must
// not depend on its neighbours in the call: bit-identical, not merely within a bound.
void test_batch_invariance(OnecatStream st) {
  std::printf("[batch invariance] a sequence alone vs the same sequence inside a batch\n");
  const Inputs in = make_inputs(820, 91);
  const GpuInputs g(in);
  const Batch batch{{200, 64, 1, 128, 127, 300}, {0, 1, 2, 3, 4, 5}};
  const size_t slot_elems = state_elems_per_slot();
  std::vector<float> init(slot_elems * batch.lens.size());
  std::mt19937 rng(4321);
  std::normal_distribution<float> n(0.0f, 0.1f);
  for (auto& v : init) v = n(rng);

  ChunkCall together(g, 0, batch);
  CUDA_OK(cudaMemcpy(together.state.p, init.data(), init.size() * sizeof(float), cudaMemcpyHostToDevice));
  settle();
  CHECK(prefill_forward(together.d, st) == ONECAT_OK, "batch forward: %s", onecat_last_error());
  CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
  const auto batch_out = together.out.get(), batch_state = together.state.get();

  int first = 0;
  for (size_t sq = 0; sq < batch.lens.size(); ++sq) {
    const int len = batch.lens[sq];
    ChunkCall alone(g, first, Batch{{len}, {0}});
    CUDA_OK(cudaMemcpy(alone.state.p, init.data() + sq * slot_elems, slot_elems * sizeof(float),
                       cudaMemcpyHostToDevice));
    settle();
    CHECK(prefill_forward(alone.d, st) == ONECAT_OK, "single forward: %s", onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
    const auto out = alone.out.get(), state = alone.state.get();
    const bool same_out = std::memcmp(out.data(), batch_out.data() + static_cast<size_t>(first) * g_inner,
                                      out.size() * sizeof(float)) == 0;
    const bool same_state =
        std::memcmp(state.data(), batch_state.data() + sq * slot_elems, slot_elems * sizeof(float)) == 0;
    std::printf("  sequence %zu (%d tokens): output %s, state %s\n", sq, len, same_out ? "identical" : "DIFFERS",
                same_state ? "identical" : "DIFFERS");
    CHECK(same_out, "sequence %zu: output depends on the other sequences of the call", sq);
    CHECK(same_state, "sequence %zu: final state depends on the other sequences of the call", sq);
    first += len;
  }
}

// ---- window invariance ----
// The window only decides how much of a call one launch pair works through: a sequence cut by a window
// passes its state through its FP32 slot, as between two calls. So a call must give, bit for bit, the same
// output and the same states with every window as in one window, and a caller is free to choose the window
// by the memory it has.
struct Run {
  std::vector<float> out, state;
};

Run run_windowed(OnecatStream st, const GpuInputs& g, const char* label, const Batch& b, int window,
                 const std::vector<float>& init) {
  ChunkCall call(g, 0, b, window);
  CUDA_OK(cudaMemcpy(call.state.p, init.data(), init.size() * sizeof(float), cudaMemcpyHostToDevice));
  settle();
  CHECK(prefill_forward(call.d, st) == ONECAT_OK, "%s: window %d: forward: %s", label, window, onecat_last_error());
  CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
  return {call.out.get(), call.state.get()};
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void run_window_case(OnecatStream st, const GpuInputs& g, const char* label, const Batch& b) {
  const int slot_count = *std::max_element(b.slots.begin(), b.slots.end()) + 1;
  std::vector<float> init(state_elems_per_slot() * slot_count);
  std::mt19937 rng(9876);
  std::normal_distribution<float> n(0.0f, 0.1f);
  for (auto& v : init) v = n(rng);

  const int tokens = std::accumulate(b.lens.begin(), b.lens.end(), 0);
  const int chunks = chunk_capacity(tokens);
  // A window of at least `chunks` chunks is the whole call, and sizes its workspace as that one does.
  const int past = std::numeric_limits<int>::max();
  CHECK(onecat_kda_chunk_workspace_bytes(tokens, g_heads, past) == onecat_kda_chunk_workspace_bytes(tokens, g_heads, chunks),
        "%s: a window past the call changes the workspace size", label);
  const Run whole = run_windowed(st, g, label, b, chunks, init);
  std::printf("  %s (launched for %d chunks), windows", label, chunks);
  for (int window : {1, 2, 3, 7, 16, 32, past}) {
    CHECK(window < chunks || window == past, "%s: window %d does not cut the call", label, window);
    // The workspace is the documented one of the window, not of the call.
    CHECK(onecat_kda_chunk_workspace_bytes(tokens, g_heads, window) == expected_layout(tokens, window).total,
          "%s: workspace_bytes of window %d is not the documented formula", label, window);
    const Run cut = run_windowed(st, g, label, b, window, init);
    const bool same_out = same_bits(cut.out, whole.out), same_state = same_bits(cut.state, whole.state);
    std::printf(" %d:%s", window, same_out && same_state ? "identical" : "DIFFERS");
    CHECK(same_out, "%s: the output depends on the window (%d chunks)", label, window);
    CHECK(same_state, "%s: the final state depends on the window (%d chunks)", label, window);
  }
  std::printf("\n");
}

void test_window_invariance(OnecatStream st) {
  std::printf("[window invariance] output and states of one call in windows of w chunks vs in one window\n");
  const Inputs in = make_inputs(3427, 93);
  const GpuInputs g(in);
  // 33 chunks of one sequence and 17 tokens behind them: every window cuts it.
  run_window_case(st, g, "1x2129", Batch{{2129}, {0}});
  // 34 chunks: a window of 16 cuts sequence 1 (chunks 11..25), the skipped sequence (26..31) ends its
  // second window and sequence 4 lies in the third; a sequence without a token sits between them.
  run_window_case(st, g, "[764,964,0,397,134] slots 3,0,1,-1,2", Batch{{764, 964, 0, 397, 134}, {3, 0, 1, -1, 2}});
  // 17 sequences of two chunks (and up to 16 tokens behind them), one of a single chunk (the recurrent
  // kernel's), one without a chunk and one of 16 chunks: windows of up to 16 sequences, odd windows cut the
  // short sequences, and the long one starts inside a window.
  Batch many{{}, {}};
  for (int s = 0; s < 17; ++s) {
    many.lens.push_back(ONECAT_KDA_CHUNK_MIN_CHUNKS * kChunk + s);
    many.slots.push_back(s);
  }
  many.lens.push_back(kChunk);
  many.slots.push_back(17);
  many.lens.push_back(27);
  many.slots.push_back(18);
  many.lens.push_back(1024);
  many.slots.push_back(19);
  run_window_case(st, g, "17 sequences of two chunks, one of one, a short one, then 1x1024", many);
}

// ---- cuts of a sequence between steps ----
// A sequence that is cut between two steps at a multiple of 64 of its tokens has the same chunks in both
// runs when every piece has at least ONECAT_KDA_CHUNK_MIN_CHUNKS full chunks or none at all; it passes its
// state through the FP32 slot, and the cut changes no bit. Any other cut moves tokens from one kernel to
// the other (the tokens between the last full chunk before the cut and the cut, or a piece of a single
// chunk, go to the recurrent kernel): both runs are the same maths in another order of FP32 operations.
// That distance is measured here (1e-7..2.2e-7 relative RMS) and bounded.
constexpr double kCutRmsMax = 5e-7;

// The steps [0, ends[0]), [ends[0], ends[1]), ... of one sequence in slot 0.
Run run_in_steps(OnecatStream st, const GpuInputs& g, const std::vector<int>& ends, const std::vector<float>& init) {
  Dev<float> state(init), out(static_cast<size_t>(ends.back()) * g_inner);
  CUDA_OK(cudaMemset(out.p, 0, out.n * sizeof(float)));
  int first = 0;
  for (int end : ends) {
    const Batch b{{end - first}, {0}};
    const Dev<int32_t> slots(b.slots), qsl(query_start(b));
    const Dev<uint8_t> ws(onecat_kda_chunk_workspace_bytes(end - first, g_heads, kWindowChunks));
    settle();
    OnecatKdaChunkDesc d{};
    bind_inputs(d, g, first);
    d.ssm_state = state.p;
    d.state_slots = slots.p;
    d.query_start_loc = qsl.p;
    d.output = out.p + static_cast<size_t>(first) * g_inner;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_seqs = 1;
    d.num_tokens = end - first;
    d.window_chunks = kWindowChunks;
    count_chunks(d, query_start(b));
    CHECK(prefill_forward(d, st) == ONECAT_OK, "step [%d, %d): %s", first, end, onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");  // the buffers of the step end here
    first = end;
  }
  return {out.get(), state.get()};
}

void test_step_cuts(OnecatStream st) {
  std::printf("[step cuts] one sequence of 1000 tokens in one step vs cut into steps\n");
  const int kTokens = 1000;
  const Inputs in = make_inputs(kTokens, 95);
  const GpuInputs g(in);
  std::vector<float> init(state_elems_per_slot());
  std::mt19937 rng(2468);
  std::normal_distribution<float> n(0.0f, 0.1f);
  for (auto& v : init) v = n(rng);
  const Run whole = run_in_steps(st, g, {kTokens}, init);

  // Pieces of 2 and 13, of 8 and 7, of 2, 2, 9 and 2 chunks, and of 15 chunks and none (the last 40 tokens).
  const std::vector<std::vector<int>> on_grid = {
      {128, kTokens}, {512, kTokens}, {128, 256, 832, kTokens}, {960, kTokens}};
  for (const std::vector<int>& ends : on_grid) {
    const Run cut = run_in_steps(st, g, ends, init);
    const bool same = same_bits(cut.out, whole.out) && same_bits(cut.state, whole.state);
    std::printf("  cut at %d (%zu steps, multiples of 64, no piece of a single chunk): %s\n", ends.front(),
                ends.size(), same ? "identical" : "DIFFERS");
    CHECK(same, "a cut at multiples of 64 (first at %d) changes output or state", ends.front());
  }
  // Off the grid, and on it with a piece of a single chunk (the first 64 tokens, the last 104).
  const std::vector<std::vector<int>> off_grid = {{1, kTokens},  {63, kTokens},  {100, kTokens},
                                                  {500, 937, kTokens}, {64, kTokens}, {896, kTokens}};
  const auto whole_out = to_double(whole.out), whole_state = to_double(whole.state);
  for (const std::vector<int>& ends : off_grid) {
    const Run cut = run_in_steps(st, g, ends, init);
    const Errors out = compare(cut.out, whole_out, 0, cut.out.size());
    const Errors state = compare(cut.state, whole_state, 0, cut.state.size());
    std::printf("  cut at %d (%zu steps, other kernel for some tokens): output rel_rms=%.3e state rel_rms=%.3e vs the uncut step\n",
                ends.front(), ends.size(), out.rel_rms, state.rel_rms);
    CHECK(std::isfinite(out.rel_rms) && out.rel_rms <= kCutRmsMax, "cut at %d: output rel_rms %.3e > %.1e",
          ends.front(), out.rel_rms, kCutRmsMax);
    CHECK(std::isfinite(state.rel_rms) && state.rel_rms <= kCutRmsMax, "cut at %d: state rel_rms %.3e > %.1e",
          ends.front(), state.rel_rms, kCutRmsMax);
  }
}

// ---- replay of a captured step ----
// A caller may capture a step as a CUDA graph by its token and sequence counts alone and replay the graph
// for every step of those counts. The grids of the launches are then those of the capture, so it captures
// with the bounds of those counts (bound_chunks) instead of the counts of one step; only the kernels read
// where the sequences begin. A step captured with one split of its tokens is replayed here after offsets,
// slots, states and workspace on the device were replaced by those of another split, and must give the bits
// of a direct call that counted that split. The splits go from no sequence the chunk kernel takes to five
// chunks in one sequence, and the captured call runs in windows of one chunk, so the graph holds five
// launch pairs.
void test_graph_replay(OnecatSession sess, OnecatStream st) {
  std::printf("[graph replay] a step captured with one split of its tokens, replayed with others\n");
  const int kTokens = 360;
  const Inputs in = make_inputs(kTokens, 97);
  const GpuInputs g(in);
  const std::vector<Batch> splits = {{{120, 120, 120}, {0, 1, 2}},
                                     {{358, 1, 1}, {2, 0, 1}},
                                     {{1, 1, 358}, {0, 1, 2}},
                                     {{128, 104, 128}, {1, 2, 0}},
                                     {{256, 0, 104}, {2, -1, 0}}};
  const size_t slot_elems = state_elems_per_slot();
  std::vector<float> init(slot_elems * 3);
  std::mt19937 rng(1357);
  std::normal_distribution<float> n(0.0f, 0.1f);
  for (auto& v : init) v = n(rng);
  const auto load_state = [&](const ChunkCall& call) {
    CHECK(call.state.n == init.size(), "the splits of the replay test use three slots");
    CUDA_OK(cudaMemcpy(call.state.p, init.data(), init.size() * sizeof(float), cudaMemcpyHostToDevice));
  };

  OnecatGraphCache cache = nullptr;
  CHECK(onecat_graph_cache_create(sess, &cache) == ONECAT_OK, "graph cache: %s", onecat_last_error());
  for (size_t captured : {size_t{0}, size_t{1}}) {
    const uint64_t key = captured + 1;
    ChunkCall call(g, 0, splits[captured], 1);
    bound_chunks(call.d);
    CHECK(onecat_graph_begin_capture(cache, st) == ONECAT_OK, "begin capture: %s", onecat_last_error());
    CHECK(prefill_forward(call.d, st) == ONECAT_OK, "captured forward: %s", onecat_last_error());
    CHECK(onecat_graph_end_capture(cache, key, st) == ONECAT_OK, "end capture: %s", onecat_last_error());
    std::printf("  captured with [%d,%d,%d], replayed with", splits[captured].lens[0], splits[captured].lens[1],
                splits[captured].lens[2]);
    for (const Batch& split : splits) {
      const std::vector<int32_t> offsets = query_start(split);
      CUDA_OK(cudaMemcpy(call.qsl.p, offsets.data(), offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(call.slots.p, split.slots.data(), split.slots.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice));
      load_state(call);
      CUDA_OK(cudaMemset(call.out.p, 0, call.out.n * sizeof(float)));
      CUDA_OK(cudaMemset(call.ws.p, 0xFF, call.ws.n));
      settle();
      CHECK(onecat_graph_launch(cache, key, st) == ONECAT_OK, "graph launch: %s", onecat_last_error());
      CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");

      ChunkCall direct(g, 0, split);
      load_state(direct);
      settle();
      CHECK(prefill_forward(direct.d, st) == ONECAT_OK, "direct forward: %s", onecat_last_error());
      CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
      const bool same = same_bits(call.out.get(), direct.out.get()) && same_bits(call.state.get(), direct.state.get());
      std::printf(" [%d,%d,%d]:%s", split.lens[0], split.lens[1], split.lens[2], same ? "identical" : "DIFFERS");
      CHECK(same, "the replay of the step captured with split %zu differs from a direct call with [%d,%d,%d]", captured,
            split.lens[0], split.lens[1], split.lens[2]);
    }
    std::printf("\n");
  }
  onecat_graph_cache_destroy(cache);
}

// ---- the recurrent kernel behind the chunks ----
// OnecatKdaRecurrentDesc::chunk_tokens: the kernel starts every sequence behind the chunks the chunk forward
// computed (at its first token where that computed none). The
// reference runs the plain kernel twice per sequence, on the tokens of those chunks and then on the rest;
// the call under test gets the state after the first of the two and must reproduce the second bit for bit,
// leave every other output row alone and store no state where a sequence has no rest.
void test_recurrent_rest(OnecatStream st) {
  std::printf("[rest] recurrent kernel with chunk_tokens = %d: only the tokens the chunk forward leaves\n",
              ONECAT_KDA_CHUNK_TOKENS);
  const Batch batch{{150, 64, 30, 0, 129}, {0, 1, 2, 3, -1}};
  const int kSlots = 4;
  const int tokens = std::accumulate(batch.lens.begin(), batch.lens.end(), 0);
  const Inputs in = make_inputs(tokens, 97);
  const GpuInputs g(in);
  std::vector<float> init(state_elems_per_slot() * kSlots);
  std::mt19937 rng(1357);
  std::normal_distribution<float> n(0.0f, 0.1f);
  for (auto& v : init) v = n(rng);
  Dev<float> state_ref(init), out_ref(static_cast<size_t>(tokens) * g_inner);
  CUDA_OK(cudaMemset(out_ref.p, 0xFF, out_ref.n * sizeof(float)));
  // One plain call per sequence over tokens [from, to) of the batch.
  const auto plain = [&](size_t seq, int from, int to) {
    if (batch.slots[seq] < 0 || from == to) return;
    const Batch one{{to - from}, {batch.slots[seq]}};
    const Dev<int32_t> slots(one.slots), qsl(query_start(one));
    settle();
    auto d = recurrent_desc(g, from, one, to - from, state_ref.p, slots.p, qsl.p,
                            out_ref.p + static_cast<size_t>(from) * g_inner);
    CHECK(onecat_kda_recurrent_forward(&d, st) == ONECAT_OK, "plain recurrent [%d, %d): %s", from, to,
          onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
  };
  const std::vector<int32_t> starts = query_start(batch);
  for (size_t s = 0; s < batch.lens.size(); ++s) {
    plain(s, starts[s], starts[s] + sequence_chunks(batch.lens[s]) * kChunk);
  }
  const std::vector<float> after_chunks = state_ref.get();
  for (size_t s = 0; s < batch.lens.size(); ++s) {
    plain(s, starts[s] + sequence_chunks(batch.lens[s]) * kChunk, starts[s + 1]);
  }

  Dev<float> state(after_chunks), out(out_ref.n);
  CUDA_OK(cudaMemset(out.p, 0xFF, out.n * sizeof(float)));
  const Dev<int32_t> slots(batch.slots), qsl(starts);
  settle();
  auto rest = recurrent_desc(g, 0, batch, tokens, state.p, slots.p, qsl.p, out.p);
  rest.chunk_tokens = ONECAT_KDA_CHUNK_TOKENS;
  CHECK(onecat_kda_recurrent_forward(&rest, st) == ONECAT_OK, "recurrent rest: %s", onecat_last_error());
  CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
  const auto got_out = out.get(), want_out = out_ref.get();
  const auto got_state = state.get(), want_state = state_ref.get();
  size_t rest_rows = 0, rest_wrong = 0, other_rows = 0, other_written = 0;
  for (size_t s = 0; s < batch.lens.size(); ++s) {
    const int rest_begin = starts[s] + sequence_chunks(batch.lens[s]) * kChunk;
    for (int t = starts[s]; t < starts[s + 1]; ++t) {
      const size_t at = static_cast<size_t>(t) * g_inner * sizeof(float);
      const auto* got_row = reinterpret_cast<const uint8_t*>(got_out.data()) + at;
      const bool is_rest = t >= rest_begin && batch.slots[s] >= 0;
      if (is_rest) {
        ++rest_rows;
        rest_wrong += std::memcmp(got_row, reinterpret_cast<const uint8_t*>(want_out.data()) + at,
                                  g_inner * sizeof(float)) == 0 ? 0 : 1;
      } else {
        ++other_rows;
        other_written += std::all_of(got_row, got_row + g_inner * sizeof(float), [](uint8_t v) { return v == 0xFF; }) ? 0 : 1;
      }
    }
  }
  std::printf("  rows behind the chunks: %zu, wrong %zu | other rows: %zu, written %zu | states %s\n", rest_rows,
              rest_wrong, other_rows, other_written, same_bits(got_state, want_state) ? "identical" : "DIFFER");
  CHECK(rest_rows == 22 + 64 + 30, "the case must have 22 rows behind two chunks, 64 of a single chunk and 30 of a short sequence");
  CHECK(rest_wrong == 0, "%zu of the %zu rows behind the chunks differ from the plain kernel", rest_wrong, rest_rows);
  CHECK(other_written == 0, "%zu of the %zu rows of the chunks or of a skipped sequence were written", other_written,
        other_rows);
  CHECK(same_bits(got_state, want_state), "the states differ from the plain kernel");

  for (int32_t bad : {1, 32, 65, -64}) {
    OnecatKdaRecurrentDesc d = rest;
    d.chunk_tokens = bad;
    CHECK(onecat_kda_recurrent_forward(&d, st) == ONECAT_ERR_INVALID_ARG, "chunk_tokens %d accepted", bad);
  }
  // A verify step records what it computes for the replay; the chunk forward records nothing.
  OnecatKdaRecurrentDesc verify = rest;
  verify.replay_inputs = state.p;
  verify.replay_lens = slots.p;
  verify.replay_sides = slots.p;
  verify.replay_capacity = 4;
  CHECK(onecat_kda_recurrent_forward(&verify, st) == ONECAT_ERR_INVALID_ARG &&
            std::strstr(onecat_last_error(), "chunk_tokens") != nullptr,
        "a verify step with chunk_tokens is not rejected for it: %s", onecat_last_error());
}

// A NaN of one token stays a NaN: where the recurrent kernel puts one out, so does the chunk forward.
// A clamp that returns its bound for a NaN turns it into a large finite value instead.
void test_nan_stays_nan(OnecatStream st) {
  std::printf("[nan] a NaN of one token reaches the output as NaN\n");
  constexpr int kTokens = 140, kBadToken = 70;
  const struct {
    const char* what;
    std::vector<__half> Inputs::* values;
    size_t at;
  } cases[] = {
      {"beta", &Inputs::beta_raw, static_cast<size_t>(kBadToken) * g_beta_stride},
      {"q", &Inputs::qkv, static_cast<size_t>(kBadToken) * g_qkv_stride},
      {"k", &Inputs::qkv, static_cast<size_t>(kBadToken) * g_qkv_stride + g_inner},
      {"v", &Inputs::qkv, static_cast<size_t>(kBadToken) * g_qkv_stride + 2 * static_cast<size_t>(g_inner)},
  };
  for (const auto& c : cases) {
    Inputs in = make_inputs(kTokens, 41);
    (in.*c.values)[c.at] = __float2half(std::nanf(""));
    const GpuInputs g(in);
    ChunkCall call(g, 0, Batch{{kTokens}, {0}});
    Dev<float> state(call.state.n), out(call.out.n);
    CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
    OnecatKdaRecurrentDesc rec = recurrent_desc(g, 0, call.b, kTokens, state.p, call.slots.p, call.qsl.p, out.p);
    settle();
    CHECK(onecat_kda_recurrent_forward(&rec, st) == ONECAT_OK, "%s: recurrent: %s", c.what, onecat_last_error());
    CHECK(prefill_forward(call.d, st) == ONECAT_OK, "%s: chunked prefill: %s", c.what, onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
    const auto want = out.get(), got = call.out.get();
    size_t nan_rec = 0, lost = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      if (!std::isnan(want[i])) continue;
      ++nan_rec;
      if (!std::isnan(got[i])) ++lost;
    }
    std::printf("  NaN in %-4s: %zu NaN outputs of the recurrent kernel, %zu of them finite from the chunks\n",
                c.what, nan_rec, lost);
    CHECK(nan_rec > 0, "%s: the NaN did not reach the recurrent kernel's output", c.what);
    CHECK(lost == 0, "%s: %zu NaN outputs came out finite", c.what, lost);
  }
}

// ---- the caller's count and the launcher contract ----
// onecat_kda_chunk_count() is how a caller learns what the chunk forward takes of a step: the sequences
// with at least ONECAT_KDA_CHUNK_MIN_CHUNKS full chunks and their full chunks.
void test_chunk_count() {
  std::printf("[count] sequences and chunks the chunk forward takes of a step\n");
  const int kMin = ONECAT_KDA_CHUNK_MIN_CHUNKS;
  const int kMixed = ONECAT_KDA_CHUNK_MIXED_CHUNKS;
  struct Case {
    std::vector<int32_t> lens;
    int32_t seqs, chunks;
  };
  const Case cases[] = {{{}, 0, 0},
                        {{0}, 0, 0},
                        {{kMin * kChunk - 1}, 0, 0},
                        {{kMin * kChunk}, 1, kMin},
                        {{kMin * kChunk + 63}, 1, kMin},
                        {{(kMin + 1) * kChunk}, 1, kMin + 1},
                        {{kChunk, kMin * kChunk, 1, 1000, 0, kMin * kChunk - 1}, 2, kMin + 15},
                        {std::vector<int32_t>(64, kMin * kChunk + 1), 64, 64 * kMin},
                        // Mixed steps: a shorter sequence next to chunked ones below the mixed limit leaves
                        // everything to the recurrent kernel; an empty sequence is no shorter one.
                        {{kMin * kChunk, kChunk}, 0, 0},
                        {{kMixed * kChunk - 1, 1}, 0, 0},
                        {{kMixed * kChunk, 1}, 1, kMixed},
                        {{kMixed * kChunk - 1, kMin * kChunk}, 2, kMixed - 1 + kMin},
                        {{kMixed * kChunk - 1}, 1, kMixed - 1},
                        {{kMin * kChunk, 0}, 1, kMin}};
  for (const Case& c : cases) {
    // The offsets do not have to start at 0: the count depends on the lengths alone.
    for (int32_t first : {0, 7}) {
      std::vector<int32_t> offsets{first};
      for (int32_t len : c.lens) offsets.push_back(offsets.back() + len);
      int32_t seqs = -1, chunks = -1;
      CHECK(onecat_kda_chunk_count(offsets.data(), static_cast<int32_t>(c.lens.size()), &seqs, &chunks) == ONECAT_OK &&
                seqs == c.seqs && chunks == c.chunks,
            "%zu sequences from offset %d: counted %d sequences with %d chunks, expected %d with %d", c.lens.size(),
            first, seqs, chunks, c.seqs, c.chunks);
    }
  }
  const int32_t offsets[] = {0, 200, 100};
  int32_t seqs = 0, chunks = 0;
  CHECK(onecat_kda_chunk_count(nullptr, 2, &seqs, &chunks) == ONECAT_ERR_INVALID_ARG &&
            onecat_kda_chunk_count(offsets, 2, nullptr, &chunks) == ONECAT_ERR_INVALID_ARG &&
            onecat_kda_chunk_count(offsets, 2, &seqs, nullptr) == ONECAT_ERR_INVALID_ARG &&
            onecat_kda_chunk_count(offsets, -1, &seqs, &chunks) == ONECAT_ERR_INVALID_ARG,
        "a null pointer or a negative num_seqs is counted");
  CHECK(onecat_kda_chunk_count(offsets, 2, &seqs, &chunks) == ONECAT_ERR_INVALID_ARG &&
            std::strstr(onecat_last_error(), "decreases") != nullptr,
        "decreasing offsets are counted: %s", onecat_last_error());
  CHECK(onecat_kda_chunk_count(offsets, 1, &seqs, &chunks) == ONECAT_OK && seqs == 1 && chunks == 200 / kChunk,
        "the first sequence of the table alone");
}

void test_launcher_contract(OnecatStream st) {
  std::printf("[contract] launcher rejections\n");
  const Inputs in = make_inputs(260, 3);
  const GpuInputs g(in);
  ChunkCall call(g, 0, Batch{{140}, {0}});
  for (float lb : {-6.0f, -5.41f, 0.5f, std::nanf("")}) {
    OnecatKdaChunkDesc d = call.d;
    d.lower_bound = lb;
    const OnecatStatus s = onecat_kda_chunk_prefill_forward(&d, st);
    CHECK(s == ONECAT_ERR_INVALID_ARG, "lower_bound %g: status %d, expected INVALID_ARG", lb, static_cast<int>(s));
    if (lb == -6.0f) std::printf("  lower_bound -6 -> \"%s\"\n", onecat_last_error());
  }
  OnecatKdaChunkDesc small = call.d;
  small.workspace_bytes = call.ws.n - 1;
  CHECK(onecat_kda_chunk_prefill_forward(&small, st) == ONECAT_ERR_INVALID_ARG, "short workspace accepted");
  // dt_bias is read as float4 and g_raw as 4 halves: a misaligned pointer would fault in the kernel.
  OnecatKdaChunkDesc bias_shifted = call.d;
  bias_shifted.dt_bias = static_cast<const float*>(call.d.dt_bias) + 1;
  CHECK(onecat_kda_chunk_prefill_forward(&bias_shifted, st) == ONECAT_ERR_INVALID_ARG,
        "dt_bias + 1 float accepted");
  OnecatKdaChunkDesc gate_shifted = call.d;
  gate_shifted.g_raw = static_cast<const __half*>(call.d.g_raw) + 1;
  CHECK(onecat_kda_chunk_prefill_forward(&gate_shifted, st) == ONECAT_ERR_INVALID_ARG,
        "g_raw + 1 half accepted");
  // The output is written as float2.
  OnecatKdaChunkDesc output_shifted = call.d;
  output_shifted.output = static_cast<float*>(call.d.output) + 1;
  CHECK(onecat_kda_chunk_prefill_forward(&output_shifted, st) == ONECAT_ERR_INVALID_ARG,
        "output + 1 float accepted");
  CHECK(onecat_kda_chunk_workspace_bytes(0, g_heads, 1) == 0 && onecat_kda_chunk_workspace_bytes(640, 0, 1) == 0 &&
            onecat_kda_chunk_workspace_bytes(640, g_heads, 0) == 0,
        "workspace_bytes of an empty call is not 0");
  // A call too short for a sequence of ONECAT_KDA_CHUNK_MIN_CHUNKS chunks needs no workspace. A call whose
  // sequences all have fewer chunks counts none and launches nothing (it passes without a workspace); with
  // the bounds of its token count instead it is launched and does nothing. Its tokens are the recurrent
  // kernel's either way.
  const int kBelow = ONECAT_KDA_CHUNK_MIN_CHUNKS * kChunk - 1;
  CHECK(onecat_kda_chunk_workspace_bytes(kBelow, g_heads, 1) == 0, "a call of %d tokens asks for a workspace", kBelow);
  CHECK(onecat_kda_chunk_workspace_bytes(kBelow + 1, g_heads, 1) > 0, "a call of %d tokens has no workspace", kBelow + 1);
  for (const bool bounds : {false, true}) {
    for (const Batch& shorts_batch : {Batch{{kBelow}, {0}}, Batch{{kBelow, kBelow, 5}, {0, 1, 2}}}) {
      ChunkCall shorts(g, 0, shorts_batch);
      CHECK((shorts.ws.n == 0) == (shorts_batch.lens.size() == 1), "the workspace of the short calls");
      CHECK(shorts.d.num_chunk_seqs == 0 && shorts.d.num_chunks == 0, "a call without a sequence of %d chunks counts %d",
            ONECAT_KDA_CHUNK_MIN_CHUNKS, shorts.d.num_chunks);
      if (bounds) {
        bound_chunks(shorts.d);
        CHECK((shorts.d.num_chunks > 0) == (shorts.ws.n > 0), "the bounds of the short calls");
      } else {
        shorts.d.workspace = nullptr;  // nothing is launched: the missing workspace is not looked at
        shorts.d.workspace_bytes = 0;
      }
      std::vector<float> init(shorts.state.n);
      std::iota(init.begin(), init.end(), 1.0f);
      CUDA_OK(cudaMemcpy(shorts.state.p, init.data(), init.size() * sizeof(float), cudaMemcpyHostToDevice));
      settle();
      CHECK(onecat_kda_chunk_prefill_forward(&shorts.d, st) == ONECAT_OK, "a call without a sequence of %d chunks: %s",
            ONECAT_KDA_CHUNK_MIN_CHUNKS, onecat_last_error());
      CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
      const auto out = shorts.out.get();
      CHECK(same_bits(shorts.state.get(), init) && std::all_of(out.begin(), out.end(), [](float v) { return v == 0.0f; }),
            "a call without a sequence of %d chunks wrote state or output", ONECAT_KDA_CHUNK_MIN_CHUNKS);
    }
  }
  // The caller's counts size the grids: counts that no call of these sequences and tokens can have are
  // rejected. `call` is one sequence of two chunks.
  CHECK(call.d.num_chunk_seqs == 1 && call.d.num_chunks == ONECAT_KDA_CHUNK_MIN_CHUNKS, "the counts of the call");
  const std::pair<int32_t, int32_t> impossible[] = {
      {-1, 2}, {1, -1}, {2, 4}, {1, 3}, {1, 1}, {0, 2}};  // negative, more sequences, more chunks, fewer per sequence
  for (const std::pair<int32_t, int32_t>& counts : impossible) {
    OnecatKdaChunkDesc d = call.d;
    d.num_chunk_seqs = counts.first;
    d.num_chunks = counts.second;
    CHECK(onecat_kda_chunk_prefill_forward(&d, st) == ONECAT_ERR_INVALID_ARG &&
              std::strstr(onecat_last_error(), "onecat_kda_chunk_count") != nullptr,
          "%d sequences with %d chunks accepted for one sequence of 140 tokens: %s", counts.first, counts.second,
          onecat_last_error());
  }
  // More chunk sequences than sequences, with a number of chunks that the tokens and the minimum per sequence
  // allow: nothing but the sequence count of the call rejects it.
  ChunkCall long_call(g, 0, Batch{{2 * ONECAT_KDA_CHUNK_MIN_CHUNKS * kChunk}, {0}});
  OnecatKdaChunkDesc extra = long_call.d;
  extra.num_chunk_seqs = 2;
  CHECK(extra.num_chunks == 2 * ONECAT_KDA_CHUNK_MIN_CHUNKS &&
            onecat_kda_chunk_prefill_forward(&extra, st) == ONECAT_ERR_INVALID_ARG &&
            std::strstr(onecat_last_error(), "onecat_kda_chunk_count") != nullptr,
        "2 sequences with %d chunks accepted for a call of one sequence: %s", extra.num_chunks, onecat_last_error());
  for (int window : {0, -1}) {
    OnecatKdaChunkDesc no_window = call.d;
    no_window.window_chunks = window;
    CHECK(onecat_kda_chunk_prefill_forward(&no_window, st) == ONECAT_ERR_INVALID_ARG, "window_chunks %d accepted", window);
  }
  // The rows of a window are indexed in 32 bits: a window whose num_heads * chunks * 64 rows do not fit is
  // rejected before anything is read (the buffers of `call` are far too small for this call).
  OnecatKdaChunkDesc huge = call.d;
  huge.num_tokens = std::numeric_limits<int32_t>::max() / g_heads + kChunk;
  huge.window_chunks = std::numeric_limits<int32_t>::max();
  huge.workspace_bytes = std::numeric_limits<size_t>::max();
  CHECK(onecat_kda_chunk_prefill_forward(&huge, st) == ONECAT_ERR_INVALID_ARG &&
            std::strstr(onecat_last_error(), "32-bit row index") != nullptr,
        "a window past the 32-bit rows is not rejected for its rows: %s", onecat_last_error());
  // onecat_kda_chunk_window_chunks() is the inverse of the workspace size: the largest window that fits.
  size_t inverse_wrong = 0;
  for (int window = 1; window <= 2 * kChunk; ++window) {
    const size_t bytes = onecat_kda_chunk_workspace_bytes(std::max(window, ONECAT_KDA_CHUNK_MIN_CHUNKS) * kChunk, g_heads, window);
    inverse_wrong += onecat_kda_chunk_window_chunks(bytes, g_heads) == window &&
                             onecat_kda_chunk_window_chunks(bytes - 1, g_heads) == window - 1 ? 0 : 1;
  }
  CHECK(inverse_wrong == 0, "window_chunks() is not the largest window that fits for %zu of %d sizes", inverse_wrong,
        2 * kChunk);
  CHECK(onecat_kda_chunk_window_chunks(0, g_heads) == 0 && onecat_kda_chunk_window_chunks(1 << 30, 0) == 0,
        "window_chunks() of no workspace or no head is not 0");
  OnecatKdaChunkDesc edge = call.d;
  edge.lower_bound = -5.4f;
  CHECK(onecat_kda_chunk_prefill_forward(&edge, st) == ONECAT_OK, "lower_bound -5.4 must pass admission");
  CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
}

// ---- micro-benchmark: recurrent kernel against the chunked prefill ----
float median_ms(std::vector<float>& ms) {
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

constexpr int kBenchWarmup = 10;
constexpr int kBenchRuns = 50;

// One block of the A B B A order: kBenchWarmup unmeasured launches, then kBenchRuns measured ones.
template <typename Launch>
std::vector<float> time_block_ms(OnecatEvent e0, OnecatEvent e1, OnecatStream st, Launch&& launch) {
  std::vector<float> ms;
  for (int run = 0; run < kBenchWarmup + kBenchRuns; ++run) {
    CHECK(onecat_event_record(e0, st) == ONECAT_OK, "record");
    launch();
    CHECK(onecat_event_record(e1, st) == ONECAT_OK, "record");
    CHECK(onecat_event_sync(e1) == ONECAT_OK, "event sync");
    float us = 0;
    CHECK(onecat_event_elapsed_us(e0, e1, &us) == ONECAT_OK, "elapsed");
    if (run >= kBenchWarmup) ms.push_back(us / 1000.0f);
  }
  return ms;
}

struct BenchShape {
  std::string label;
  std::vector<int32_t> lens;
};

BenchShape uniform_shape(int seqs, int seq_tokens) {
  char label[32];
  std::snprintf(label, sizeof(label), "%2d x %4d", seqs, seq_tokens);
  return {label, std::vector<int32_t>(static_cast<size_t>(seqs), seq_tokens)};
}

void bench_forwards(OnecatSession sess, OnecatStream st) {
  std::printf("[bench] A = recurrent kernel alone, B = chunked prefill as a caller that counts runs it (chunk forward "
              "with the call in one window, then the recurrent kernel where the chunks leave it a token), order "
              "A B B A, sequences x tokens, %d heads, median of %d per block after %d warm-up; ms, lower is better. "
              "Then the two launches of B alone, B with the bounds of the token and sequence counts in place of the "
              "counts (a captured graph), and B in windows of w chunks, every window that cuts the call, timed up and "
              "down the list (w: ms). A step without a sequence of %d full chunks counts no chunk and is the "
              "recurrent kernel alone\n",
              g_heads, kBenchRuns, kBenchWarmup, ONECAT_KDA_CHUNK_MIN_CHUNKS);
  const int kMax = 12800;
  // One sequence from the shortest the chunk forward takes to many chunks, batches from a few long sequences
  // to many of two and of three chunks (with and without tokens behind them), steps a caller does not serve,
  // and one sequence the chunk forward takes next to many it leaves to the recurrent kernel.
  const std::pair<int, int> uniform[] = {
      {1, 64},   {1, 127},  {1, 128},  {1, 129},  {1, 191},  {1, 192},  {1, 512},  {1, 1024}, {1, 2048},
      {1, 4096}, {1, 8687},
      {4, 1024}, {8, 512},  {16, 256}, {16, 128}, {64, 128}, {16, 129}, {32, 129}, {63, 129}, {64, 160},
      {16, 193}, {32, 193}, {42, 193}, {64, 192}, {64, 200}, {64, 64},  {64, 127}, {2, 40}};
  std::vector<BenchShape> shapes;
  for (const std::pair<int, int>& s : uniform) shapes.push_back(uniform_shape(s.first, s.second));
  const auto one_and_many = [&shapes](int long_tokens, int others, int other_tokens) {
    char label[32];
    std::snprintf(label, sizeof(label), "1x%d + %dx%d", long_tokens, others, other_tokens);
    BenchShape shape{label, {long_tokens}};
    shape.lens.insert(shape.lens.end(), static_cast<size_t>(others), other_tokens);
    shapes.push_back(shape);
  };
  one_and_many(1000, 31, 1);
  one_and_many(1000, 31, 65);
  one_and_many(128, 1, 64);
  one_and_many(128, 15, 64);
  one_and_many(128, 63, 64);
  one_and_many(128, 63, 127);
  one_and_many(192, 63, 64);
  one_and_many(192, 63, 127);
  one_and_many(256, 63, 127);
  one_and_many(512, 63, 127);
  one_and_many(1024, 1, 512);
  // Both sides of the mixed-step rule, with the longest shorter sequence there is.
  one_and_many(128, 1, 127);
  one_and_many(448, 1, 127);
  one_and_many(512, 1, 127);
  one_and_many(512, 15, 127);
  one_and_many(1024, 1, 127);
  one_and_many(1024, 63, 128);
  const int kMaxSeqs = 64;
  const Inputs in = make_inputs(kMax, 99);
  const GpuInputs g(in);
  Dev<float> state(state_elems_per_slot() * kMaxSeqs);
  CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
  Dev<float> out(static_cast<size_t>(kMax) * g_inner);
  OnecatEvent e0 = nullptr, e1 = nullptr;
  CHECK(onecat_event_create(sess, true, &e0) == ONECAT_OK && onecat_event_create(sess, true, &e1) == ONECAT_OK,
        "event create");
  for (const BenchShape& shape : shapes) {
    Batch b{shape.lens, {}};
    for (size_t s = 0; s < b.lens.size(); ++s) b.slots.push_back(static_cast<int32_t>(s));
    const int tokens = std::accumulate(b.lens.begin(), b.lens.end(), 0);
    const Dev<int32_t> slots(b.slots), qsl(query_start(b));
    auto rec = recurrent_desc(g, 0, b, tokens, state.p, slots.p, qsl.p, out.p);
    // The workspace of the whole call holds every smaller window.
    ChunkCall call(g, 0, b, chunk_capacity(tokens));
    const int chunks = call.d.num_chunks;
    if (chunks == 0) {
      std::printf("  %-18s no sequence of %d full chunks: the recurrent kernel alone\n", shape.label.c_str(),
                  ONECAT_KDA_CHUNK_MIN_CHUNKS);
      continue;
    }
    int32_t counted_seqs = 0, counted_chunks = 0;
    const std::vector<int32_t> offsets = query_start(b);
    CHECK(onecat_kda_chunk_count(offsets.data(), static_cast<int32_t>(b.lens.size()), &counted_seqs,
                                 &counted_chunks) == ONECAT_OK,
          "bench chunk count");
    const bool has_rest = chunks * kChunk < tokens;
    const OnecatKdaRecurrentDesc rest = rest_desc(call.d);
    const auto run_a = [&] {
      return time_block_ms(e0, e1, st, [&] {
        CHECK(onecat_kda_recurrent_forward(&rec, st) == ONECAT_OK, "bench recurrent launch");
      });
    };
    const auto run_b_with = [&](const OnecatKdaChunkDesc& d, bool rest_launch) {
      return time_block_ms(e0, e1, st, [&] {
        CHECK(onecat_kda_chunk_prefill_forward(&d, st) == ONECAT_OK, "bench chunk launch");
        if (rest_launch) CHECK(onecat_kda_recurrent_forward(&rest, st) == ONECAT_OK, "bench rest launch");
      });
    };
    const auto run_b_in = [&](int window) {
      OnecatKdaChunkDesc d = call.d;
      d.window_chunks = window;
      return run_b_with(d, has_rest);
    };
    const auto run_b = [&] { return run_b_with(call.d, has_rest); };
    std::vector<float> a1 = run_a(), b1 = run_b(), b2 = run_b(), a2 = run_a();
    const float a1_ms = median_ms(a1), b1_ms = median_ms(b1), b2_ms = median_ms(b2), a2_ms = median_ms(a2);
    a1.insert(a1.end(), a2.begin(), a2.end());
    b1.insert(b1.end(), b2.begin(), b2.end());
    const float a_ms = median_ms(a1), b_ms = median_ms(b1);
    std::printf("  %-18s A %8.3f | B %8.3f | B %8.3f | A %8.3f   A=%8.3f ms  B=%8.3f ms  A/B=%.2fx%s\n",
                shape.label.c_str(), a1_ms, b1_ms, b2_ms, a2_ms, a_ms, b_ms, a_ms / b_ms,
                counted_chunks > 0 ? "" : "  (forced: the count leaves this step to A)");
    // The two launches of B one at a time, and B with the grids of a caller that cannot count: the bounds of
    // the token and sequence counts, and the recurrent launch whether or not a token is left for it.
    std::vector<float> chunk_alone = run_b_with(call.d, false);
    std::printf("            chunk forward alone (%d sequences, %d chunks): %.3f", call.d.num_chunk_seqs, chunks,
                median_ms(chunk_alone));
    if (has_rest) {
      std::vector<float> rest_alone = time_block_ms(e0, e1, st, [&] {
        CHECK(onecat_kda_recurrent_forward(&rest, st) == ONECAT_OK, "bench rest launch");
      });
      std::printf("  recurrent rest alone (%d tokens): %.3f", tokens - chunks * kChunk, median_ms(rest_alone));
    }
    OnecatKdaChunkDesc bounded = call.d;
    bound_chunks(bounded);
    std::vector<float> with_bounds = run_b_with(bounded, true);
    std::printf("  B with bounds (%d sequences, %d chunks, rest launch): %.3f\n", bounded.num_chunk_seqs,
                bounded.num_chunks, median_ms(with_bounds));
    std::vector<int> windows;
    // The small windows one by one, powers of two, and the windows the scratch of a GLM-5.3 stage leaves for
    // steps of 2048 to 8192 tokens.
    for (int window : {2, 3, 4, 5, 6, 7, 8, 15, 16, 19, 24, 32, 64}) {
      if (window < chunks) windows.push_back(window);
    }
    if (windows.empty()) continue;
    std::vector<std::vector<float>> window_ms(windows.size());
    for (size_t i = 0; i < windows.size(); ++i) window_ms[i] = run_b_in(windows[i]);
    for (size_t i = windows.size(); i-- > 0;) {
      const std::vector<float> again = run_b_in(windows[i]);
      window_ms[i].insert(window_ms[i].end(), again.begin(), again.end());
    }
    std::printf("            B in windows");
    for (size_t i = 0; i < windows.size(); ++i) std::printf("  %d: %.3f", windows[i], median_ms(window_ms[i]));
    std::printf("\n");
  }
  onecat_event_destroy(e0);
  onecat_event_destroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_kda_chunk.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  cudaDeviceProp prop{};
  const int32_t device = onecat_session_device_id(sess);
  CUDA_OK(cudaGetDeviceProperties(&prop, device));
  std::printf("[device] %s sm_%d%d\n", prop.name, prop.major, prop.minor);
  CHECK(onecat_kda_chunk_prefill_available() == 1, "the library has no chunk forward");
  for (const int heads : kHeadCounts) {
    set_heads(heads);
    std::printf("[heads] %d\n", heads);
    if (bench) {
      bench_forwards(sess, st);
    } else {
      test_chunk_algebra();
      test_oracle(st);
      test_prep(st);
      test_chunk_output(st);
      test_batch_invariance(st);
      test_window_invariance(st);
      test_step_cuts(st);
      test_graph_replay(sess, st);
      test_recurrent_rest(st);
      test_nan_stays_nan(st);
      test_chunk_count();
      test_launcher_contract(st);
    }
  }
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_kda_chunk: %d failed checks\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_kda_chunk%s\n", bench ? " --bench" : "");
  return 0;
}

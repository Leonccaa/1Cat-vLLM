// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_hc_prefill_peer_exchange on four ranks:
//   - the next block's input on every rank, a rank's own rows of the residual
//     and its inject logits, against FP64 with the kernels' own FP16 roundings;
//     the residual of other ranks' rows is left alone;
//   - a token has the same bits whichever rank owns it and however many tokens
//     run with it, from 4 to 256 of them;
//   - partial sums written into the slot or given by pointer;
//   - three steps without a host sync, the middle one with the kernels the
//     exchange replaces, while another rank comes late to each: its partial
//     sums and finished rows have to be waited for;
//   - a recorded pass, as a model runs one, replayed one to three times: every
//     step has another input, so that one that reads the other bank is seen;
//   - calls it does not take are refused on every rank alike.
//
// Needs GPUs 0 to 3 with NVLink between them all; exit code 77 without.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kRanks = 4;
constexpr int kMaxTokens = 256;
constexpr float kEps = 1e-6f;
constexpr int kTokens[] = {256, 4, 24, 25, 33, 64, 95, 96, 137, 192, 7, 40};

#define REQUIRE(cond, ...)                                               \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
      std::fprintf(stderr, __VA_ARGS__);                                 \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error()); \
      return false;                                                      \
    }                                                                    \
  } while (0)
#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK, "%s", #expr)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess, "%s", #expr)

using Halves = std::vector<__half>;

// Makes a rank late: the kernels behind it on the stream begin 2 ms later.
__global__ void late_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

Halves noise(size_t n, float scale, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, scale);
  Halves pool(65521), v(n);
  for (auto& x : pool) x = __float2half_rn(normal(rng));
  for (size_t i = 0; i < n; ++i) {
    v[i] = pool[(i * 2654435761u + (i >> 9) * 40503u) % pool.size()];
  }
  return v;
}

std::vector<float> floats(const Halves& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = __half2float(v[i]);
  return f;
}

// Inputs of all ranks, and what the exchange makes of them.
struct Problem {
  int H, L, H4;
  Halves down, up, inject, norm, hyper, logits, partial[kRanks];
  std::vector<double> want_input, want_hyper, want_logits;

  explicit Problem(int hidden) : H(hidden), L(hidden / 8), H4(4 * hidden) {
    const size_t h = H, l = L, h4 = H4;
    down = noise(l * h4, 0.02f, 1);
    up = noise(h4 * l, 0.12f, 2);
    inject = noise(4 * h4, 0.02f, 3);
    norm = noise(h4, 0.1f, 4);
    hyper = noise(kMaxTokens * h4, 1.5f, 5);
    logits = noise(kMaxTokens * 4, 2.0f, 6);
    for (int r = 0; r < kRanks; ++r) {
      partial[r] = noise(kMaxTokens * h, 0.7f, 100 + r);
    }
    solve();
  }

 private:
  static double round16(double x) {
    const double c = std::max(-65504.0, std::min(65504.0, x));
    return __half2float(__float2half_rn(static_cast<float>(c)));
  }
  static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

  void solve() {
    const auto wd = floats(down), wu = floats(up), wi = floats(inject);
    const auto nw = floats(norm), res = floats(hyper), inj = floats(logits);
    std::vector<float> part[kRanks];
    for (int r = 0; r < kRanks; ++r) part[r] = floats(partial[r]);
    want_input.resize(size_t{kMaxTokens} * H);
    want_hyper.resize(size_t{kMaxTokens} * H4);
    want_logits.resize(kMaxTokens * 4);
    std::atomic<int> next{0};
    const auto work = [&] {
      std::vector<double> x(H4), lora(L);
      for (int t = next++; t < kMaxTokens; t = next++) {
        const size_t row = static_cast<size_t>(t);
        for (int b = 0; b < 4; ++b) {
          const double gate = 2.0 * sigmoid(inj[row * 4 + b] * 0.25);
          double squares = 0.0;
          for (int c = 0; c < H; ++c) {
            const size_t i = row * H + c, k = row * H4 + b * H + c;
            const double out = round16(static_cast<double>(part[0][i]) +
                                       part[1][i] + part[2][i] + part[3][i]);
            want_hyper[k] = round16(out * gate + res[k]);
            squares += want_hyper[k] * want_hyper[k];
          }
          const double inv = 1.0 / std::sqrt(squares / H + kEps);
          for (int c = b * H; c < (b + 1) * H; ++c) {
            const double y = want_hyper[row * H4 + c] * inv;
            x[c] = round16(y + y * nw[c]);
          }
        }
        for (int l = 0; l < L; ++l) {
          double s = 0.0;
          for (int c = 0; c < H4; ++c) s += x[c] * wd[size_t(l) * H4 + c];
          lora[l] = round16(0.25 * s * sigmoid(0.25 * s));
        }
        for (int l = 0; l < 4; ++l) {
          double s = 0.0;
          for (int c = 0; c < H4; ++c) s += x[c] * wi[size_t(l) * H4 + c];
          want_logits[row * 4 + l] = round16(s);
        }
        for (int c = 0; c < H; ++c) {
          double mixed = 0.0;
          for (int b = 0; b < 4; ++b) {
            const float* w = &wu[static_cast<size_t>(b * H + c) * L];
            double s = 0.0;
            for (int l = 0; l < L; ++l) s += lora[l] * w[l];
            mixed += sigmoid(round16(s)) * x[b * H + c];
          }
          want_input[row * H + c] = round16(0.25 * mixed);
        }
      }
    };
    std::vector<std::thread> threads;
    const unsigned n =
        std::max(1u, std::min(24u, std::thread::hardware_concurrency()));
    for (unsigned i = 0; i < n; ++i) threads.emplace_back(work);
    for (auto& t : threads) t.join();
  }
};

// Bits a token had in the first run with it.
struct Seen {
  Halves input, hyper, logits;
  std::vector<char> has;
  explicit Seen(const Problem& p)
      : input(size_t{kMaxTokens} * p.H),
        hyper(size_t{kMaxTokens} * p.H4),
        logits(kMaxTokens * 4),
        has(kMaxTokens, 0) {}
};

struct Rank {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  OnecatHcPeerPool pool = nullptr;
  std::vector<void*> owned;
  __half *down, *up, *inject, *norm, *hyper0, *logits0, *partial;
  __half *hyper, *logits, *normed, *lora;
  __half* got[5];  // input after the steps and the replays
  void* work;
  size_t work_bytes;
};

class Group {
 public:
  explicit Group(const Problem& p) : P_(p), seen_(p) {}

  ~Group() {
    for (Rank& k : ranks_) {
      if (k.pool) onecat_hc_prefill_peer_destroy(k.pool);
      if (k.comm) onecat_comm_destroy(k.comm);
      for (void* p : k.owned) onecat_vram_free(k.sess, p);
      if (k.sess) onecat_session_destroy(k.sess);
    }
  }

  bool init() {
    OnecatSession sessions[kRanks];
    for (int r = 0; r < kRanks; ++r) {
      REQUIRE_OK(onecat_session_create(r, &ranks_[r].sess));
      sessions[r] = ranks_[r].sess;
      ranks_[r].stream = onecat_session_compute_stream(ranks_[r].sess);
    }
    OnecatComm comms[kRanks] = {};
    REQUIRE_OK(onecat_comm_create_local_p2p(sessions, kRanks, comms));
    for (int r = 0; r < kRanks; ++r) ranks_[r].comm = comms[r];
    return true;
  }

  bool nvlink() const { return onecat_comm_has_nvlink_p2p(ranks_[0].comm); }

  template <class F>
  bool on_all(const char* what, F&& f) {
    std::atomic<bool> ok{true};
    std::atomic<int> done{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < kRanks; ++r) {
      threads.emplace_back([&, r] {
        if (!f(r, ranks_[r])) ok.store(false);
        done.fetch_add(1);
      });
    }
    const auto end =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (done.load() < kRanks) {
      if (std::chrono::steady_clock::now() > end) {
        std::printf("[FAIL] %s: a rank waits for ever\n", what);
        std::fflush(stdout);
        std::_Exit(1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (auto& t : threads) t.join();
    return ok.load();
  }

  bool setup(int r, Rank& k) {
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(r));
    REQUIRE_OK(onecat_hc_prefill_peer_create(k.sess, k.comm, 1024, P_.H,
                                             k.stream, &k.pool));
    const auto make = [&](size_t n, __half** p) {
      void* v = nullptr;
      if (onecat_vram_alloc(k.sess, n * sizeof(__half), &v) != ONECAT_OK) {
        return false;
      }
      k.owned.push_back(v);
      *p = static_cast<__half*>(v);
      return cudaMemset(v, 0, n * sizeof(__half)) == cudaSuccess;
    };
    const auto put = [&](const Halves& v, __half** p) {
      return make(v.size(), p) &&
             cudaMemcpy(*p, v.data(), v.size() * sizeof(__half),
                        cudaMemcpyHostToDevice) == cudaSuccess;
    };
    const size_t T = kMaxTokens;
    k.work_bytes = onecat_hc_prefill_peer_exchange_workspace_bytes(P_.H);
    __half* work = nullptr;
    REQUIRE(put(P_.down, &k.down) && put(P_.up, &k.up) &&
                put(P_.inject, &k.inject) && put(P_.norm, &k.norm) &&
                put(P_.hyper, &k.hyper0) && put(P_.logits, &k.logits0) &&
                put(P_.partial[r], &k.partial) && make(T * P_.H4, &k.hyper) &&
                make(T * 4, &k.logits) && make(T * P_.H4, &k.normed) &&
                make(T * P_.L, &k.lora) && make(k.work_bytes / 2, &work) &&
                make(T * P_.H, &k.got[0]) && make(T * P_.H, &k.got[1]) &&
                make(T * P_.H, &k.got[2]) && make(T * P_.H, &k.got[3]) &&
                make(T * P_.H, &k.got[4]),
            "buffers");
    k.work = work;
    REQUIRE_CUDA(cudaStreamSynchronize(nullptr));
    return true;
  }

  bool run(int tokens) {
    std::printf("  H %d, %3d tokens: ", P_.H, tokens);
    std::fflush(stdout);
    const bool ok =
        on_all("steps", [&](int r, Rank& k) { return steps(r, k, tokens); });
    for (int t = 0; t < tokens; ++t) seen_.has[t] = 1;
    std::printf("%s\n", ok ? "right" : "WRONG");
    return ok;
  }

  // All ranks must hear the same "unsupported", and the pool stays usable.
  bool refuses() {
    return on_all("refusals", [&](int r, Rank& k) {
      REQUIRE_OK(onecat_session_bind_thread(k.sess));
      const auto with = [&](int tokens, auto change) {
        OnecatHcPeerExchangeDesc d = exchange_desc(r, k, tokens);
        change(d);
        void* out = nullptr;
        return onecat_hc_prefill_peer_exchange(k.pool, &d, &out, k.stream);
      };
      const auto same = [](auto&) {};
      REQUIRE(with(5, same) == ONECAT_ERR_UNSUPPORTED, "a rank without rows");
      REQUIRE(with(260, same) == ONECAT_ERR_UNSUPPORTED, "65 rows a rank");
      REQUIRE(with(96, [](auto& d) { d.workspace_bytes -= 1; }) ==
                  ONECAT_ERR_INVALID_ARG,
              "too little workspace");
      REQUIRE(
          with(96, [](auto& d) { d.w_up = nullptr; }) == ONECAT_ERR_INVALID_ARG,
          "no weights");
      // Asked with no rows whether it would run: here, and on part of the card.
      const OnecatHcPeerExchangeDesc ask{};
      void* out = nullptr;
      REQUIRE_OK(onecat_hc_prefill_peer_exchange(k.pool, &ask, &out, k.stream));
      OnecatSmPartition part = nullptr;
      OnecatSmPartitionInfo info{};
      if (onecat_sm_partition_create(k.sess, 40, &part) == ONECAT_OK &&
          onecat_sm_partition_query(part, &info) == ONECAT_OK &&
          info.granted_sms < 64) {
        OnecatHcPeerExchangeDesc d = exchange_desc(r, k, 96);
        for (const auto* desc : {&ask, static_cast<const OnecatHcPeerExchangeDesc*>(&d)}) {
          REQUIRE(onecat_hc_prefill_peer_exchange(
                      k.pool, desc, &out, onecat_sm_partition_stream(part)) ==
                      ONECAT_ERR_UNSUPPORTED,
                  "a stream of 40 SMs");
        }
        if (r == 0) std::printf("  refused on %d SMs\n", info.granted_sms);
      }
      if (part != nullptr) onecat_sm_partition_destroy(part);
      return true;
    });
  }

 private:
  static int stride_of(int tokens) { return (tokens + kRanks - 1) / kRanks; }

  OnecatHcPeerExchangeDesc exchange_desc(int r, const Rank& k,
                                         int tokens) const {
    const int stride = stride_of(tokens);
    OnecatHcPeerExchangeDesc d{};
    d.x_hyper = k.hyper + static_cast<size_t>(r * stride) * P_.H4;
    d.inj_logits = k.logits;
    d.norm_w = k.norm;
    d.w_down = k.down;
    d.w_up = k.up;
    d.w_inj = k.inject;
    d.workspace = k.work;
    d.workspace_bytes = k.work_bytes;
    d.valid_rows = tokens;
    d.stride_rows = stride;
    d.local_rows = std::max(0, std::min(stride, tokens - r * stride));
    d.eps = kEps;
    d.per_branch_weight = true;
    return d;
  }

  bool exchange(int r, Rank& k, int tokens, bool by_pointer, __half* out) {
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    const size_t bytes = static_cast<size_t>(tokens) * P_.H * sizeof(__half);
    OnecatHcPeerExchangeDesc d = exchange_desc(r, k, tokens);
    if (by_pointer) {
      d.partial = k.partial;
    } else {
      void* slot = nullptr;
      REQUIRE_OK(onecat_hc_prefill_peer_rs_slot_ptr(k.pool, &slot));
      REQUIRE_CUDA(cudaMemcpyAsync(slot, k.partial, bytes,
                                   cudaMemcpyDeviceToDevice, cs));
    }
    void* input = nullptr;
    REQUIRE_OK(onecat_hc_prefill_peer_exchange(k.pool, &d, &input, k.stream));
    REQUIRE_CUDA(
        cudaMemcpyAsync(out, input, bytes, cudaMemcpyDeviceToDevice, cs));
    return true;
  }

  // The mix before the first exchange: into the bank, from rows of its own.
  bool first_mix(int r, Rank& k, int tokens, __half* out) {
    const OnecatHcPeerExchangeDesc e = exchange_desc(r, k, tokens);
    OnecatHcPeerUpMixDesc u{};
    u.x_normed = k.hyper0 + static_cast<size_t>(r * e.stride_rows) * P_.H4;
    u.lora = k.partial;
    u.w_up = k.up;
    u.stride_rows = e.stride_rows;
    u.local_rows = e.local_rows;
    u.out_rows = tokens;
    void* input = nullptr;
    REQUIRE_OK(
        onecat_hc_prefill_peer_up_mix_allgather(k.pool, &u, &input, k.stream));
    REQUIRE_CUDA(cudaMemcpyAsync(
        out, input, static_cast<size_t>(tokens) * P_.H * 2,
        cudaMemcpyDeviceToDevice, onecat::detail::unwrap_stream(k.stream)));
    return true;
  }

  // A pass of a model: a mix into the bank, exchanges that go on from each
  // other, and the last step with the kernels, gathered into `got[4]`.
  bool pass(int r, Rank& k, int tokens) {
    if (!fresh(r, k, tokens) || !first_mix(r, k, tokens, k.got[0])) {
      return false;
    }
    for (int s = 0; s < 3; ++s) {
      if (!exchange(r, k, tokens, s == 1, k.got[1 + s])) return false;
    }
    return kernels(r, k, tokens, k.got[4], true);
  }

  // What the exchange replaces. `gather`: straight into `out`, as a pass ends.
  bool kernels(int r, Rank& k, int tokens, __half* out, bool gather = false) {
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    const int stride = stride_of(tokens);
    const OnecatHcPeerExchangeDesc e = exchange_desc(r, k, tokens);
    OnecatHcPeerReduceDesc d{};
    d.first = k.partial;
    d.x_residual = e.x_hyper;
    d.inj_logits = k.logits;
    d.norm_w = k.norm;
    d.next_w_inj = k.inject;
    d.out_hyper = e.x_hyper;
    d.out_normed = k.normed;
    d.out_next_inj = k.logits;
    d.valid_rows = tokens;
    d.stride_rows = stride;
    d.local_rows = e.local_rows;
    d.eps = kEps;
    d.per_branch_weight = true;
    REQUIRE_OK(
        onecat_hc_prefill_peer_reduce_combine_norm(k.pool, &d, k.stream));
    OnecatGemmFp16Desc g{};
    g.a = k.normed;
    g.b = k.down;
    g.c = k.lora;
    g.m = e.local_rows;
    g.n = P_.L;
    g.k = P_.H4;
    g.alpha = 1.0f;
    g.accumulate_fp32 = true;
    REQUIRE_OK(onecat_gemm_fp16(k.sess, &g, k.stream));
    REQUIRE_OK(onecat_silu_scale_fp16(
        k.lora, k.lora, static_cast<int64_t>(g.m) * P_.L, 0.25f, k.stream));
    OnecatHcPeerUpMixDesc u{};
    u.x_normed = k.normed;
    u.lora = k.lora;
    u.w_up = k.up;
    u.stride_rows = stride;
    u.local_rows = e.local_rows;
    u.out_rows = tokens;
    u.out_hidden = gather ? out : nullptr;
    void* input = nullptr;
    REQUIRE_OK(
        onecat_hc_prefill_peer_up_mix_allgather(k.pool, &u, &input, k.stream));
    if (gather) return true;
    REQUIRE_CUDA(cudaMemcpyAsync(out, input,
                                 static_cast<size_t>(tokens) * P_.H * 2,
                                 cudaMemcpyDeviceToDevice, cs));
    return true;
  }

  bool fresh(int r, Rank& k, int tokens) {
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    REQUIRE_CUDA(cudaMemcpyAsync(k.hyper, k.hyper0,
                                 static_cast<size_t>(tokens) * P_.H4 * 2,
                                 cudaMemcpyDeviceToDevice, cs));
    REQUIRE_CUDA(cudaMemcpyAsync(k.logits,
                                 k.logits0 + r * stride_of(tokens) * 4,
                                 static_cast<size_t>(stride_of(tokens)) * 8,
                                 cudaMemcpyDeviceToDevice, cs));
    return true;
  }

  // Values against FP64, in units of the last FP16 bit of their mean size.
  bool close(const char* what, const Halves& got, const double* want,
             double mean_limit, double worst_limit) {
    double squares = 0.0, sizes = 0.0, worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      const double d = __half2float(got[i]) - want[i];
      REQUIRE(std::isfinite(d), "%s has a value that is no number", what);
      squares += d * d;
      sizes += want[i] * want[i];
      worst = std::max(worst, std::fabs(d));
    }
    const double unit = std::sqrt(sizes / got.size()) / 2048.0;
    const double mean = std::sqrt(squares / got.size()) / unit;
    REQUIRE(mean < mean_limit && worst / unit < worst_limit,
            "%s is off by %.2f, at most %.1f units", what, mean, worst / unit);
    return true;
  }

  bool same_bits(const char* what, const Halves& got, Halves& first, int from,
                 int width) {
    int bad = 0;
    for (int t = 0; t < static_cast<int>(got.size()) / width; ++t) {
      const __half* g = &got[static_cast<size_t>(t) * width];
      __half* f = &first[static_cast<size_t>(from + t) * width];
      if (seen_.has[from + t]) {
        bad += std::memcmp(g, f, width * sizeof(__half)) != 0;
      }
    }
    REQUIRE(bad == 0, "%s: %d tokens have other bits than in another run", what,
            bad);
    return true;
  }

  bool check(int r, const Halves& input, const Halves& hyper,
             const Halves& logits, int tokens, bool exact) {
    const int from = r * stride_of(tokens);
    if (!close("the input", input, P_.want_input.data(), 1.0, 60.0) ||
        !close("the residual", hyper,
               &P_.want_hyper[static_cast<size_t>(from) * P_.H4], 0.1, 12.0) ||
        !close("the inject logits", logits, &P_.want_logits[from * 4], 2.0,
               8.0)) {
      return false;
    }
    return !exact ||
           (same_bits("the input", input, seen_.input, 0, P_.H) &&
            same_bits("the residual", hyper, seen_.hyper, from, P_.H4) &&
            same_bits("the inject logits", logits, seen_.logits, from, 4));
  }

  bool steps(int r, Rank& k, int tokens) {
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(r));
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    const OnecatHcPeerExchangeDesc d = exchange_desc(r, k, tokens);
    const size_t own = static_cast<size_t>(d.local_rows);
    const size_t from = static_cast<size_t>(r) * d.stride_rows;
    const auto down = [&](const __half* p, size_t n) {
      Halves v(n);
      if (cudaMemcpy(v.data(), p, n * 2, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        v.clear();
      }
      return v;
    };
    const size_t n = static_cast<size_t>(tokens) * P_.H;
    // One step, looked at from all sides.
    if (!fresh(r, k, tokens) || !exchange(r, k, tokens, false, k.got[0])) {
      return false;
    }
    REQUIRE_OK(onecat_stream_sync(k.stream));
    const Halves input = down(k.got[0], n);
    const Halves whole = down(k.hyper, static_cast<size_t>(tokens) * P_.H4);
    const Halves hyper(whole.begin() + from * P_.H4,
                       whole.begin() + (from + own) * P_.H4);
    const Halves logits = down(k.logits, own * 4);
    if (!check(r, input, hyper, logits, tokens, true)) return false;
    REQUIRE(std::memcmp(whole.data(), P_.hyper.data(), from * P_.H4 * 2) == 0 &&
                std::memcmp(&whole[(from + own) * P_.H4],
                            &P_.hyper[(from + own) * P_.H4],
                            (tokens - from - own) * P_.H4 * 2) == 0,
            "the residual of another rank's rows has changed");
    remember(r, input, hyper, logits, tokens);
    // Three in a row, each with another rank late.
    for (int s = 0; s < 3; ++s) {
      if (!fresh(r, k, tokens)) return false;
      if (r == (s + tokens) % kRanks) {
        late_kernel<<<1, 1, 0, cs>>>(3'000'000LL);
      }
      if (s == 1 ? !kernels(r, k, tokens, k.got[1])
                 : !exchange(r, k, tokens, s == 0, k.got[s])) {
        return false;
      }
    }
    REQUIRE_OK(onecat_stream_sync(k.stream));
    REQUIRE(same(input, down(k.got[0], n)) && same(input, down(k.got[2], n)),
            "a step in a row has other bits than one alone");
    if (!close("the input of the kernels before", down(k.got[1], n),
               P_.want_input.data(), 1.0, 60.0)) {
      return false;
    }
    // A whole pass, then recorded and replayed. The banks' order must hold.
    if (!pass(r, k, tokens)) return false;
    REQUIRE_OK(onecat_stream_sync(k.stream));
    Halves want[5];
    for (int g = 0; g < 5; ++g) want[g] = down(k.got[g], n);
    REQUIRE(!same(want[1], want[2]) && !same(want[2], want[3]),
            "two steps of a pass with the same input say nothing");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t replay = nullptr;
    REQUIRE_CUDA(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    const bool recorded = pass(r, k, tokens);
    REQUIRE_CUDA(cudaStreamEndCapture(cs, &graph));
    REQUIRE(recorded, "recording");
    REQUIRE_CUDA(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
    int wrong = 0;
    for (int i = 0; i < 3; ++i) {
      for (__half* g : k.got) REQUIRE_CUDA(cudaMemsetAsync(g, 0, n * 2, cs));
      if (r == (i + 1) % kRanks) late_kernel<<<1, 1, 0, cs>>>(3'000'000LL);
      REQUIRE_CUDA(cudaGraphLaunch(replay, cs));
      REQUIRE_OK(onecat_stream_sync(k.stream));
      for (int g = 0; g < 5; ++g) wrong += !same(want[g], down(k.got[g], n));
    }
    REQUIRE_CUDA(cudaGraphExecDestroy(replay));
    REQUIRE_CUDA(cudaGraphDestroy(graph));
    REQUIRE(wrong == 0, "%d of 15 inputs of a replayed pass are others", wrong);
    return true;
  }

  static bool same(const Halves& a, const Halves& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) == 0;
  }

  // Only rows no run has had before; the ranks' own rows do not overlap.
  void remember(int r, const Halves& input, const Halves& hyper,
                const Halves& logits, int tokens) {
    const int from = r * stride_of(tokens);
    const auto keep = [&](const Halves& v, Halves& first, int at, int width) {
      for (int t = 0; t < static_cast<int>(v.size()) / width; ++t) {
        if (seen_.has[at + t]) continue;
        std::memcpy(&first[static_cast<size_t>(at + t) * width],
                    &v[static_cast<size_t>(t) * width], width * 2);
      }
    };
    if (r == 0) keep(input, seen_.input, 0, P_.H);
    keep(hyper, seen_.hyper, from, P_.H4);
    keep(logits, seen_.logits, from, 4);
  }

  const Problem& P_;
  Seen seen_;
  Rank ranks_[kRanks];
};

}  // namespace

int main() {
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess) gpus = 0;
  if (gpus < kRanks) return 77;
  bool ok = true;
  for (int hidden : {2560, 2048}) {
    const Problem problem(hidden);
    Group g(problem);
    if (!g.init()) return 1;
    if (!g.nvlink()) return 77;
    if (!g.on_all("setup", [&](int r, Rank& k) { return g.setup(r, k); })) {
      return 1;
    }
    ok = g.refuses() && ok;
    for (int tokens : kTokens) ok = g.run(tokens) && ok;
  }
  std::printf("%s\n", ok ? "[PASS] all exchanges are right"
                         : "[FAIL] test_hc_peer_exchange");
  return ok ? 0 : 1;
}

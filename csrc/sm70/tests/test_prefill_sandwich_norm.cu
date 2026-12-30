// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_comm_prefill_sandwich_norm_fp16 against onecat_comm_all_reduce,
// onecat_rms_norm_fp16 and onecat_fused_add_rms_norm_fp16 one after the other,
// bit for bit, on two and on four ranks:
//   - every rank ends with all rows of the next normed hidden state;
//   - a rank's own rows of the residual are updated, the others left alone;
//   - three steps in a row without a host sync, the third one on the output of
//     the first, while another rank comes late to every step: its partial sums
//     and its finished rows have to be waited for;
//   - row counts that are no multiple of the ranks, fewer rows than ranks,
//     widths that are no multiple of the threads, both norm styles;
//   - shapes the kernel does not take are refused before anything is launched;
//   - after onecat_comm_forget_buffers every rank may have other buffers, also
//     ones that were something else before.
//
// Needs GPUs 0 and 1 (and 2 and 3) with NVLink between them all; exit code 77
// without.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kSteps = 3;
constexpr int kMaxHidden = 8192;
constexpr size_t kMaxBytes = size_t{4096} * 6656 * 2;
constexpr float kPostEps = 1e-8f;
constexpr float kNextEps = 1e-5f;

struct Case {
  int tokens;
  int hidden;
  bool post_gemma;
  bool next_gemma;
};

constexpr Case kCases[] = {
    {1, 6656, true, true},     {3, 6656, true, false},
    {4, 6656, false, true},    {65, 6656, true, true},
    {72, 8, true, true},       {130, 2048, false, false},
    {257, 5120, true, false},  {642, 8192, true, true},
    {1000, 6656, true, true},  {1023, 3872, false, true},
    {4096, 6656, true, true},  {4093, 6656, true, false},
};

#define REQUIRE(cond, ...)                                                  \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);           \
      std::fprintf(stderr, __VA_ARGS__);                                    \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error());    \
      return false;                                                         \
    }                                                                       \
  } while (0)
#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK, "%s", #expr)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess, "%s", #expr)

// Makes a rank late: the kernels behind it on the stream begin 2 ms later.
__global__ void late_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

// FP16 numbers with `span` exponent fields from `low` on. Partial sums get 24
// of them (2^-14 to 2^10): FP32 adds four numbers of a narrow range exactly,
// and then no order of the ranks would show.
void fill(std::vector<uint16_t>& out, size_t n, uint32_t seed, uint32_t low,
          uint32_t span) {
  std::mt19937 rng(seed);
  out.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t u = rng();
    const uint32_t exponent = low + ((u >> 11) & 0xFFFFFu) % span;
    out[i] = static_cast<uint16_t>(((u >> 31) << 15) | (exponent << 10) |
                                   (u & 0x3FFu));
  }
}

struct Rank {
  int dev = 0;
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  void* partial[2] = {};    // partial sums of steps 0 and 1
  void* hidden[2] = {};     // step 2 runs on what step 0 left in hidden[0]
  void* residual = nullptr;
  void* want[kSteps] = {};  // hidden after every step, by the three kernels
  void* got[kSteps] = {};
  void* want_residual = nullptr;
  void* post_w = nullptr;
  void* next_w = nullptr;
};

class Group {
 public:
  explicit Group(int world) : W_(world), ranks_(world) {}

  bool init() {
    std::vector<OnecatSession> sessions(W_);
    for (int r = 0; r < W_; ++r) {
      Rank& k = ranks_[r];
      k.dev = r;
      REQUIRE_OK(onecat_session_create(r, &k.sess));
      sessions[r] = k.sess;
      k.stream = onecat_session_comm_stream(k.sess);
      REQUIRE(k.stream != nullptr, "rank %d has no comm stream", r);
      for (void** p : {&k.partial[0], &k.partial[1], &k.hidden[0], &k.hidden[1],
                       &k.residual, &k.want[0], &k.want[1], &k.want[2],
                       &k.got[0], &k.got[1], &k.got[2], &k.want_residual}) {
        REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxBytes, p));
      }
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxHidden * 2, &k.post_w));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMaxHidden * 2, &k.next_w));
    }
    std::vector<OnecatComm> comms(W_, nullptr);
    REQUIRE_OK(onecat_comm_create_local_p2p(sessions.data(), W_, comms.data()));
    for (int r = 0; r < W_; ++r) ranks_[r].comm = comms[r];
    return true;
  }

  ~Group() {
    for (Rank& k : ranks_) {
      if (k.comm) onecat_comm_destroy(k.comm);
      for (void* p : {k.partial[0], k.partial[1], k.hidden[0], k.hidden[1],
                      k.residual, k.want[0], k.want[1], k.want[2], k.got[0],
                      k.got[1], k.got[2], k.want_residual, k.post_w,
                      k.next_w}) {
        if (p) onecat_vram_free(k.sess, p);
      }
      if (k.sess) onecat_session_destroy(k.sess);
    }
  }

  bool nvlink() const { return onecat_comm_has_nvlink_p2p(ranks_[0].comm); }

  bool run(const Case& c) {
    std::printf("  TP%d %4d tokens x %4d, post %s, next %s: ", W_, c.tokens,
                c.hidden, c.post_gemma ? "1+w" : "w",
                c.next_gemma ? "1+w" : "w");
    std::fflush(stdout);
    std::atomic<bool> ok{true};
    std::atomic<int> done{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < W_; ++r) {
      threads.emplace_back([&, r] {
        if (!run_rank(r, c)) ok.store(false);
        done.fetch_add(1);
      });
    }
    const auto end =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (done.load() < W_) {
      if (std::chrono::steady_clock::now() > end) {
        std::printf("HANGS\n[FAIL] a rank waits for ever\n");
        std::fflush(stdout);
        std::_Exit(1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (auto& t : threads) t.join();
    std::printf("%s\n", ok.load() ? "same bits" : "DIFFERENT");
    return ok.load();
  }

  // As after a sleep: on every second rank the buffers have changed places.
  bool other_buffers() {
    for (int r = 0; r < W_; ++r) {
      REQUIRE_OK(onecat_comm_forget_buffers(ranks_[r].comm));
      if (r & 1) std::swap(ranks_[r].hidden[0], ranks_[r].hidden[1]);
    }
    std::printf("  other buffers now\n");
    return true;
  }

  // Every call must come back with "unsupported" and leave the group usable.
  bool refuses() {
    Rank& k = ranks_[0];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    const auto with = [&](auto change) {
      OnecatCommSandwichNormDesc d =
          desc(k, k.hidden[0], {128, 6656, true, true});
      change(d);
      return onecat_comm_prefill_sandwich_norm_fp16(k.comm, &d, k.stream);
    };
    REQUIRE(with([](auto& d) { d.hidden_size = 6652; }) ==
                ONECAT_ERR_UNSUPPORTED,
            "a width that is no multiple of 8");
    REQUIRE(with([](auto& d) { d.hidden_size = 8200; }) ==
                ONECAT_ERR_UNSUPPORTED,
            "a row wider than its buffer");
    REQUIRE(with([](auto& d) { d.recv_only = true; }) == ONECAT_ERR_UNSUPPORTED,
            "rows that a direct push has already sent");
    REQUIRE(with([&](auto& d) { d.k16_output = k.got[0]; }) ==
                ONECAT_ERR_UNSUPPORTED,
            "a K16 twin");
    REQUIRE(with([&](auto& d) {
              d.hidden_inout = static_cast<uint8_t*>(k.hidden[0]) + 2;
            }) == ONECAT_ERR_UNSUPPORTED,
            "a buffer that is not aligned");
    REQUIRE(with([](auto& d) { d.residual_inout = nullptr; }) ==
                ONECAT_ERR_INVALID_ARG,
            "no residual");
    REQUIRE(with([](auto& d) { d.num_tokens = 0; }) == ONECAT_OK, "no rows");
    return true;
  }

 private:
  static OnecatCommSandwichNormDesc desc(const Rank& k, void* hidden,
                                         const Case& c) {
    OnecatCommSandwichNormDesc d{};
    d.hidden_inout = hidden;
    d.residual_inout = k.residual;
    d.post_norm_weight = k.post_w;
    d.next_norm_weight = k.next_w;
    d.num_tokens = c.tokens;
    d.hidden_size = c.hidden;
    d.post_eps = kPostEps;
    d.next_eps = kNextEps;
    d.post_gemma_style = c.post_gemma;
    d.next_gemma_style = c.next_gemma;
    return d;
  }

  bool reference(Rank& k, void* hidden, const Case& c) {
    REQUIRE_OK(onecat_comm_all_reduce(
        k.comm, hidden, hidden,
        static_cast<size_t>(c.tokens) * static_cast<size_t>(c.hidden),
        ONECAT_DTYPE_FP16, k.stream));
    OnecatRmsNormDesc post{};
    post.input = hidden;
    post.output = hidden;
    post.weight = k.post_w;
    post.num_tokens = c.tokens;
    post.hidden_size = c.hidden;
    post.eps = kPostEps;
    post.gemma_style = c.post_gemma;
    REQUIRE_OK(onecat_rms_norm_fp16(&post, k.stream));
    OnecatRmsNormDesc next{};
    next.hidden_inout = hidden;
    next.residual_inout = k.residual;
    next.weight = k.next_w;
    next.num_tokens = c.tokens;
    next.hidden_size = c.hidden;
    next.eps = kNextEps;
    next.gemma_style = c.next_gemma;
    REQUIRE_OK(onecat_fused_add_rms_norm_fp16(&next, k.stream));
    return true;
  }

  bool run_rank(int r, const Case& c) {
    Rank& k = ranks_[r];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(k.dev));
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    const size_t n = static_cast<size_t>(c.tokens) * c.hidden;
    const size_t bytes = n * 2;
    const uint32_t seed = static_cast<uint32_t>(c.tokens * 131 + c.hidden);
    std::vector<uint16_t> host;
    const auto put = [&](void* dst, size_t count, uint32_t s, uint32_t low = 9u,
                         uint32_t span = 10u) {
      fill(host, count, s, low, span);
      return cudaMemcpy(dst, host.data(), count * 2, cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaStreamSynchronize(nullptr) == cudaSuccess;
    };
    REQUIRE(put(k.partial[0], n, seed + 1u + r, 1u, 24u) &&
                put(k.partial[1], n, seed + 101u + r, 1u, 24u) &&
                put(k.post_w, c.hidden, seed + 201u) &&
                put(k.next_w, c.hidden, seed + 202u) &&
                put(k.residual, n, seed + 203u),
            "upload");
    std::vector<uint16_t> residual_before = host;

    const auto steps = [&](bool direct, void* const* out) {
      for (int s = 0; s < kSteps; ++s) {
        void* hidden = k.hidden[s & 1];
        if (r == s % W_) late_kernel<<<1, 1, 0, cs>>>(3'000'000LL);
        if (s < 2) {
          REQUIRE_CUDA(cudaMemcpyAsync(hidden, k.partial[s], bytes,
                                       cudaMemcpyDeviceToDevice, cs));
        }
        if (direct) {
          const OnecatCommSandwichNormDesc d = desc(k, hidden, c);
          REQUIRE_OK(
              onecat_comm_prefill_sandwich_norm_fp16(k.comm, &d, k.stream));
        } else if (!reference(k, hidden, c)) {
          return false;
        }
        REQUIRE_CUDA(cudaMemcpyAsync(out[s], hidden, bytes,
                                     cudaMemcpyDeviceToDevice, cs));
      }
      REQUIRE_OK(onecat_stream_sync(k.stream));
      return true;
    };
    if (!steps(false, k.want)) return false;
    REQUIRE_CUDA(cudaMemcpyAsync(k.want_residual, k.residual, bytes,
                                 cudaMemcpyDeviceToDevice, cs));
    REQUIRE_CUDA(cudaMemsetAsync(k.hidden[0], 0x3C, bytes, cs));
    REQUIRE_CUDA(cudaMemsetAsync(k.hidden[1], 0x3C, bytes, cs));
    REQUIRE_CUDA(cudaMemcpyAsync(k.residual, residual_before.data(), bytes,
                                 cudaMemcpyHostToDevice, cs));
    REQUIRE_OK(onecat_stream_sync(k.stream));
    if (!steps(true, k.got)) return false;

    std::vector<uint16_t> want(n), got(n);
    const auto differs = [&](const char* what, void* a, void* b, int from,
                             int to) {
      REQUIRE_CUDA(cudaMemcpy(want.data(), a, bytes, cudaMemcpyDeviceToHost));
      REQUIRE_CUDA(cudaMemcpy(got.data(), b, bytes, cudaMemcpyDeviceToHost));
      int bad = 0, first = -1;
      for (int t = from; t < to; ++t) {
        const size_t at = static_cast<size_t>(t) * c.hidden;
        if (std::memcmp(&want[at], &got[at], c.hidden * size_t{2}) != 0) {
          if (bad++ == 0) first = t;
        }
      }
      REQUIRE(bad == 0, "rank %d: %d of %d rows of %s differ, the first is %d",
              r, bad, to - from, what, first);
      return true;
    };
    bool ok = differs("the first step", k.want[0], k.got[0], 0, c.tokens);
    ok = differs("the second step", k.want[1], k.got[1], 0, c.tokens) && ok;
    ok = differs("the third step", k.want[2], k.got[2], 0, c.tokens) && ok;
    const int per_rank = (c.tokens + W_ - 1) / W_;
    const int from = std::min(r * per_rank, c.tokens);
    const int to = std::min(from + per_rank, c.tokens);
    ok = differs("its own residual", k.want_residual, k.residual, from, to) &&
         ok;
    REQUIRE_CUDA(cudaMemcpy(k.want_residual, residual_before.data(), bytes,
                            cudaMemcpyHostToDevice));
    REQUIRE_CUDA(cudaStreamSynchronize(nullptr));
    ok = differs("the residual before its own", k.want_residual, k.residual, 0,
                 from) && ok;
    return differs("the residual behind its own", k.want_residual, k.residual,
                   to, c.tokens) && ok;
  }

  int W_;
  std::vector<Rank> ranks_;
};

}  // namespace

int main() {
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess) gpus = 0;
  bool ran = false, ok = true;
  for (int world : {2, 4}) {
    if (gpus < world) continue;
    Group g(world);
    if (!g.init()) return 1;
    if (!g.nvlink()) {
      std::printf("TP%d: no NVLink between all ranks, skipped\n", world);
      continue;
    }
    ran = true;
    ok = g.refuses() && ok;
    for (const Case& c : kCases) ok = g.run(c) && ok;
    ok = g.other_buffers() && g.run(kCases[0]) && ok;
  }
  if (!ran) return 77;
  std::printf("%s\n", ok ? "[PASS] all steps have the bits of the three kernels"
                         : "[FAIL] test_prefill_sandwich_norm");
  return ok ? 0 : 1;
}

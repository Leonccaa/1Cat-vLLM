// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_comm_sandwich_norm_begin, which has the copy engines carry the rows of
// a prompt, against onecat_comm_prefill_sandwich_norm_fp16, bit for bit, on two
// and on four ranks:
//   - two parts of a prompt are in flight at once, and each is finished while
//     the other one is on its way;
//   - every rank ends with all rows of both parts, a rank's own rows of the
//     residual are updated and the others left alone, and `residual_out` takes
//     the residual of all rows;
//   - four steps in a row without a host sync, the later ones on the output of
//     the first ones, while another rank comes late to every step;
//   - in every other step a rank finishes its rows in the middle of the other
//     part's way, in the others onecat_comm_all_reduce_end does it;
//   - parts of different sizes, with fewer rows than ranks, more than a staging
//     buffer holds, and rows that begin anywhere in the buffers; more than both
//     buffers hold are refused;
//   - an abort ends a call that waits for a rank which does not come.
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
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kSteps = 4;
constexpr size_t kMaxBytes = size_t{4096} * 6656 * 2;

struct Case {
  int first;   // rows of the buffers in front of the prompt's
  int part_a;  // rows of the two parts
  int part_b;
  int hidden;
  bool post_gemma;
  bool next_gemma;
  int rows() const { return part_a + part_b; }
};

constexpr Case kCases[] = {
    {0, 1, 1, 6656, true, true},        {0, 3, 2, 6656, true, false},
    {5, 4, 7, 6656, false, true},       {0, 33, 32, 6656, true, true},
    {1, 130, 128, 2048, false, false},  {0, 257, 256, 5120, true, false},
    {3, 512, 511, 8192, true, true},    {0, 1000, 648, 6656, true, true},
    {0, 1023, 1024, 3872, false, true}, {0, 2048, 2048, 6656, true, true},
    {0, 2048, 2045, 6656, true, false}, {0, 2304, 1792, 6656, true, true},
};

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

// Makes a rank late: what is behind it on the stream begins later.
__global__ void late_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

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
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  uint8_t* partial[2] = {};  // partial sums of steps 0 and 1
  uint8_t* hidden = nullptr;
  uint8_t* residual = nullptr;
  uint8_t* residual_out = nullptr;
  uint8_t* want[kSteps] = {};
  uint8_t* got[kSteps] = {};
  uint8_t* want_residual = nullptr;
  uint8_t* post_w = nullptr;
  uint8_t* next_w = nullptr;
};

class Group {
 public:
  explicit Group(int world) : W_(world), ranks_(world) {}

  bool init() {
    std::vector<OnecatSession> sessions(W_);
    for (int r = 0; r < W_; ++r) {
      Rank& k = ranks_[r];
      REQUIRE_OK(onecat_session_create(r, &k.sess));
      sessions[r] = k.sess;
      k.stream = onecat_session_comm_stream(k.sess);
      REQUIRE(k.stream != nullptr, "rank %d has no comm stream", r);
      for (uint8_t** p :
           {&k.partial[0], &k.partial[1], &k.hidden, &k.residual, &k.residual_out,
            &k.want[0], &k.want[1], &k.want[2], &k.want[3], &k.got[0],
            &k.got[1], &k.got[2], &k.got[3], &k.want_residual}) {
        REQUIRE_OK(
            onecat_vram_alloc(k.sess, kMaxBytes, reinterpret_cast<void**>(p)));
      }
      REQUIRE_OK(onecat_vram_alloc(k.sess, 16384,
                                   reinterpret_cast<void**>(&k.post_w)));
      REQUIRE_OK(onecat_vram_alloc(k.sess, 16384,
                                   reinterpret_cast<void**>(&k.next_w)));
    }
    std::vector<OnecatComm> comms(W_, nullptr);
    REQUIRE_OK(onecat_comm_create_local_p2p(sessions.data(), W_, comms.data()));
    for (int r = 0; r < W_; ++r) ranks_[r].comm = comms[r];
    return true;
  }

  ~Group() {
    for (Rank& k : ranks_) {
      if (k.comm) onecat_comm_destroy(k.comm);
      for (uint8_t* p :
           {k.partial[0], k.partial[1], k.hidden, k.residual, k.residual_out,
            k.want[0], k.want[1], k.want[2], k.want[3], k.got[0], k.got[1],
            k.got[2], k.got[3], k.want_residual, k.post_w, k.next_w}) {
        if (p) onecat_vram_free(k.sess, p);
      }
      if (k.sess) onecat_session_destroy(k.sess);
    }
  }

  bool nvlink() const { return onecat_comm_has_nvlink_p2p(ranks_[0].comm); }

  // `body(rank)` on a thread for every rank; ends the program if one hangs.
  template <typename Body>
  bool on_all(const Body& body) {
    std::atomic<bool> ok{true};
    std::atomic<int> done{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < W_; ++r) {
      threads.emplace_back([&, r] {
        if (onecat_session_bind_thread(ranks_[r].sess) != ONECAT_OK ||
            cudaSetDevice(r) != cudaSuccess || !body(r)) {
          ok.store(false);
        }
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
    return ok.load();
  }

  bool run(const Case& c) {
    std::printf("  TP%d rows %d + %d + %d x %d, post %s, next %s: ", W_,
                c.first, c.part_a, c.part_b, c.hidden,
                c.post_gemma ? "1+w" : "w", c.next_gemma ? "1+w" : "w");
    std::fflush(stdout);
    const bool ok =
        on_all([&](int r) { return run_rank(r, c); }) && gathered(c);
    std::printf("%s\n", ok ? "same bits" : "DIFFERENT");
    return ok;
  }

  // One rank asks for more rows than its staging buffers hold.
  bool refuses() {
    const Rank& k = ranks_[0];
    const Case c{0, W_ == 4 ? 3364 : 5044, 1, 6656, true, true};
    const OnecatCommSandwichNormDesc d = desc(k, c, 0);
    uint64_t token = 0;
    REQUIRE(onecat_comm_sandwich_norm_begin(k.comm, &d, nullptr, k.stream,
                                            &token) == ONECAT_ERR_UNSUPPORTED &&
                token == 0,
            "%d rows are not refused", c.part_a);
    return true;
  }

  // Rank 0 waits for a rank that never comes until rank 1 aborts the group.
  bool aborts() {
    const Case c{0, 64, 64, 1024, true, true};
    std::atomic<int> state{0};
    std::thread waits([&] {
      const Rank& k = ranks_[0];
      const OnecatCommSandwichNormDesc d = desc(k, c, 0);
      uint64_t token = 0;
      const bool failed =
          onecat_session_bind_thread(k.sess) == ONECAT_OK &&
          cudaSetDevice(0) == cudaSuccess &&
          onecat_comm_sandwich_norm_begin(k.comm, &d, nullptr, k.stream,
                                          &token) != ONECAT_OK;
      state.store(failed ? 1 : 2);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const bool waited = state.load() == 0;
    const bool aborted = onecat_comm_abort(ranks_[1].comm) == ONECAT_OK;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state.load() == 0 && std::chrono::steady_clock::now() < end) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (state.load() == 0) {
      std::printf("[FAIL] the abort did not end the call\n");
      std::fflush(stdout);
      std::_Exit(1);
    }
    waits.join();
    REQUIRE(waited && aborted && state.load() == 1,
            "waited %d, aborted %d, state %d", waited, aborted, state.load());
    return true;
  }

 private:
  // Every rank's `residual_out` holds the owners' rows of the residual.
  bool gathered(const Case& c) {
    const size_t row = static_cast<size_t>(c.hidden) * 2;
    std::vector<uint8_t> want(row), got(row);
    for (int part = 0; part < 2; ++part) {
      const int rows = part == 0 ? c.part_a : c.part_b;
      const int share = (rows + W_ - 1) / W_;
      for (int t = 0; t < rows; t += rows > 64 ? 7 : 1) {
        const size_t at = part_offset(c, part) + t * row;
        REQUIRE_CUDA(cudaMemcpy(want.data(), ranks_[t / share].residual + at,
                                row, cudaMemcpyDefault));
        for (int r = 0; r < W_; ++r) {
          REQUIRE_CUDA(cudaMemcpy(got.data(), ranks_[r].residual_out + at, row,
                                  cudaMemcpyDefault));
          REQUIRE(want == got, "rank %d has another residual of row %d", r, t);
        }
      }
    }
    return true;
  }

  static OnecatCommSandwichNormDesc desc(const Rank& k, const Case& c,
                                         int part) {
    const size_t at = part_offset(c, part);
    OnecatCommSandwichNormDesc d{};
    d.hidden_inout = k.hidden + at;
    d.residual_inout = k.residual + at;
    d.post_norm_weight = k.post_w;
    d.next_norm_weight = k.next_w;
    d.num_tokens = part == 0 ? c.part_a : c.part_b;
    d.hidden_size = c.hidden;
    d.post_eps = 1e-8f;
    d.next_eps = 1e-5f;
    d.post_gemma_style = c.post_gemma;
    d.next_gemma_style = c.next_gemma;
    return d;
  }

  static size_t part_offset(const Case& c, int part) {
    return static_cast<size_t>(c.first + (part == 0 ? 0 : c.part_a)) *
           c.hidden * 2;
  }

  bool run_rank(int r, const Case& c) {
    Rank& k = ranks_[r];
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    const size_t n = static_cast<size_t>(c.first + c.rows()) * c.hidden;
    const size_t bytes = n * 2;
    const uint32_t seed = static_cast<uint32_t>(c.rows() * 131 + c.hidden);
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
    const std::vector<uint16_t> residual_before = host;

    const auto steps = [&](bool copies, uint8_t* const* out) {
      for (int s = 0; s < kSteps; ++s) {
        if (r == s % W_) late_kernel<<<1, 1, 0, cs>>>(3'000'000LL);
        if (s < 2) {
          REQUIRE_CUDA(cudaMemcpyAsync(k.hidden, k.partial[s], bytes,
                                       cudaMemcpyDeviceToDevice, cs));
        }
        if (copies) {
          uint64_t token[2] = {};
          for (int part = 0; part < 2; ++part) {
            const OnecatCommSandwichNormDesc d = desc(k, c, part);
            if (part == 1 && r == (s + 1) % W_) {
              late_kernel<<<1, 1, 0, cs>>>(500'000LL);
            }
            // The residual of all rows only behind the last step, as a drafter
            // reads it behind some layers.
            void* all = s + 1 == kSteps ? k.residual_out + part_offset(c, part)
                                        : nullptr;
            const bool early = s % 2 == 0;
            if (part == 1 && early) {
              REQUIRE_OK(onecat_comm_sandwich_norm_finish(k.comm, token[0],
                                                          k.stream));
            }
            REQUIRE_OK(onecat_comm_sandwich_norm_begin(k.comm, &d, all,
                                                       k.stream, &token[part]));
            if (part == 1 && early) {
              REQUIRE_OK(
                  onecat_comm_all_reduce_end(k.comm, token[0], k.stream));
              REQUIRE_OK(onecat_comm_sandwich_norm_finish(k.comm, token[1],
                                                          k.stream));
              REQUIRE(onecat_comm_sandwich_norm_finish(
                          k.comm, token[1], k.stream) == ONECAT_ERR_INVALID_ARG,
                      "rows were finished twice");
            }
          }
          if (r == (s + 2) % W_) late_kernel<<<1, 1, 0, cs>>>(500'000LL);
          if (s % 2 != 0) {
            REQUIRE_OK(onecat_comm_all_reduce_end(k.comm, token[0], k.stream));
          }
          REQUIRE_OK(onecat_comm_all_reduce_end(k.comm, token[1], k.stream));
        } else {
          for (int part = 0; part < 2; ++part) {
            const OnecatCommSandwichNormDesc d = desc(k, c, part);
            REQUIRE_OK(
                onecat_comm_prefill_sandwich_norm_fp16(k.comm, &d, k.stream));
          }
        }
        REQUIRE_CUDA(cudaMemcpyAsync(out[s], k.hidden, bytes,
                                     cudaMemcpyDeviceToDevice, cs));
      }
      REQUIRE_OK(onecat_stream_sync(k.stream));
      return true;
    };
    if (!steps(false, k.want)) return false;
    REQUIRE_CUDA(cudaMemcpyAsync(k.want_residual, k.residual, bytes,
                                 cudaMemcpyDeviceToDevice, cs));
    REQUIRE_CUDA(cudaMemsetAsync(k.hidden, 0x3C, bytes, cs));
    REQUIRE_CUDA(cudaMemsetAsync(k.residual_out, 0x3C, kMaxBytes, cs));
    REQUIRE_CUDA(cudaMemcpyAsync(k.residual, residual_before.data(), bytes,
                                 cudaMemcpyHostToDevice, cs));
    REQUIRE_OK(onecat_stream_sync(k.stream));
    if (!steps(true, k.got)) return false;

    std::vector<uint16_t> want(n), got(n);
    const auto same = [&](const char* what, const void* a, const void* b) {
      REQUIRE_CUDA(cudaMemcpy(want.data(), a, bytes, cudaMemcpyDeviceToHost));
      REQUIRE_CUDA(cudaMemcpy(got.data(), b, bytes, cudaMemcpyDeviceToHost));
      int bad = 0, first = -1;
      for (int t = 0; t < c.first + c.rows(); ++t) {
        const size_t at = static_cast<size_t>(t) * c.hidden;
        if (std::memcmp(&want[at], &got[at], c.hidden * size_t{2}) != 0) {
          if (bad++ == 0) first = t;
        }
      }
      REQUIRE(bad == 0, "rank %d: %d rows of %s differ, the first is %d", r,
              bad, what, first);
      return true;
    };
    static constexpr const char* kNames[kSteps] = {
        "the first step", "the second step", "the third step", "the last step"};
    bool ok = true;
    for (int s = 0; s < kSteps; ++s) {
      ok = same(kNames[s], k.want[s], k.got[s]) && ok;
    }
    return same("the residual", k.want_residual, k.residual) && ok;
  }

  int W_;
  std::vector<Rank> ranks_;
};

}  // namespace

int main() {
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < 2) {
    std::printf("SKIP: needs two GPUs\n");
    return 77;
  }
  bool ok = true;
  for (const int world : {2, 4}) {
    if (gpus < world) break;
    Group g(world);
    if (!g.init()) return 1;
    if (!g.nvlink()) {
      std::printf("SKIP: no NVLink between the first %d GPUs\n", world);
      return world == 2 ? 77 : (ok ? 0 : 1);
    }
    for (const Case& c : kCases) ok = g.run(c) && ok;
    ok = g.refuses() && ok;
    ok = g.aborts() && ok;
  }
  std::printf(ok ? "test_sandwich_norm_begin: all passed\n"
                 : "test_sandwich_norm_begin: FAILED\n");
  std::fflush(stdout);
  std::_Exit(ok ? 0 : 1);  // the aborted groups cannot be taken down in order
}

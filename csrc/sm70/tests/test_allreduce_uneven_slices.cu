// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_comm_all_reduce of large tensors whose slices are not all of the same
// size, because their 16-byte vectors are no multiple of the ranks. FP16 and
// FP32, on two and on four ranks, one of them late by a random time in every
// round. Values change from round to round, so a vector that is summed or
// copied before the peer's has arrived shows.
//
// Needs GPUs 0 and 1 (and 2 and 3) with NVLink between them all; exit code 77
// without.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kRounds = 40;
constexpr size_t kBytes[] = {
    491520 * 16,
    491521 * 16,
    491582 * 16,
    492063 * 16,              // 0 to 3 vectors more
    40003 * 16 + 4,           // values behind the last whole vector
    (1048568 + 250003) * 16,  // two chunks of the stage, the second uneven
};
constexpr size_t kMostBytes = kBytes[5];

#define REQUIRE(cond, fmt, ...)                                         \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "[FAIL] %s:%d: " fmt " (last_error='%s')\n", \
                   __FILE__, __LINE__ __VA_OPT__(, ) __VA_ARGS__,       \
                   onecat_last_error());                                \
      return false;                                                     \
    }                                                                   \
  } while (0)
#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK, "%s", #expr)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess, "%s", #expr)

// Small integers: their sum is exact in FP16.
__device__ float value(size_t i, int rank, int round) {
  return static_cast<float>((i * 5 + rank * 11 + round * 3) & 31);
}
__device__ void put(__half* p, float v) { *p = __float2half_rn(v); }
__device__ void put(float* p, float v) { *p = v; }
__device__ float get(const __half* p) { return __half2float(*p); }
__device__ float get(const float* p) { return *p; }

template <typename T>
__global__ void fill_kernel(T* out, size_t n, int rank, int round) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
    put(&out[i], value(i, rank, round));
  }
}

// bad[0]: how many values are wrong, bad[1]: the first of them.
template <typename T>
__global__ void check_kernel(const T* got, size_t n, int ranks, int round,
                             uint32_t* bad) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
    float want = 0.0f;
    for (int r = 0; r < ranks; ++r) want += value(i, r, round);
    if (get(&got[i]) != want) {
      atomicAdd(&bad[0], 1u);
      atomicMin(&bad[1], static_cast<uint32_t>(i));
    }
  }
}

// Makes a rank late: the kernels behind it on the stream begin later.
__global__ void late_kernel(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

struct Rank {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  void* in = nullptr;
  void* out = nullptr;
  void* bad = nullptr;  // two words a round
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
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMostBytes, &k.in));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kMostBytes, &k.out));
      REQUIRE_OK(onecat_vram_alloc(k.sess, kRounds * 8, &k.bad));
    }
    std::vector<OnecatComm> comms(W_, nullptr);
    REQUIRE_OK(onecat_comm_create_local_p2p(sessions.data(), W_, comms.data()));
    for (int r = 0; r < W_; ++r) ranks_[r].comm = comms[r];
    return true;
  }

  ~Group() {
    for (Rank& k : ranks_) {
      if (k.comm) onecat_comm_destroy(k.comm);
      for (void* p : {k.in, k.out, k.bad}) {
        if (p) onecat_vram_free(k.sess, p);
      }
      if (k.sess) onecat_session_destroy(k.sess);
    }
  }

  bool nvlink() const { return onecat_comm_has_nvlink_p2p(ranks_[0].comm); }

  template <typename T>
  bool run(size_t bytes) {
    std::atomic<int> done{0}, failed{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < W_; ++r) {
      threads.emplace_back([&, r] {
        failed += !run_rank<T>(r, bytes);
        ++done;
      });
    }
    const auto end =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (done.load() < W_) {
      if (std::chrono::steady_clock::now() > end) {
        std::fprintf(stderr, "[FAIL] a rank waits for ever\n");
        std::_Exit(1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (auto& t : threads) t.join();
    std::printf("  TP%d FP%d, %zu bytes: %s\n", W_, int(sizeof(T)) * 8, bytes,
                failed.load() == 0 ? "right" : "WRONG");
    return failed.load() == 0;
  }

 private:
  template <typename T>
  bool run_rank(int r, size_t bytes) {
    Rank& k = ranks_[r];
    REQUIRE_OK(onecat_session_bind_thread(k.sess));
    REQUIRE_CUDA(cudaSetDevice(r));
    const cudaStream_t cs = onecat::detail::unwrap_stream(k.stream);
    const size_t n = bytes / sizeof(T);
    auto* const bad = static_cast<uint32_t*>(k.bad);
    REQUIRE_CUDA(cudaMemsetAsync(k.bad, 0, kRounds * 8, cs));
    std::mt19937 rng(static_cast<uint32_t>(bytes));  // the same on every rank
    for (int round = 0; round < kRounds; ++round) {
      const int late = static_cast<int>(rng() % W_);
      const long long cycles = rng() % 400000;
      REQUIRE_CUDA(cudaMemsetAsync(bad + 2 * round + 1, 0xFF, 4, cs));
      fill_kernel<<<320, 256, 0, cs>>>(static_cast<T*>(k.in), n, r, round);
      if (r == late) late_kernel<<<1, 1, 0, cs>>>(cycles);
      REQUIRE_OK(onecat_comm_all_reduce(
          k.comm, k.in, k.out, n,
          sizeof(T) == 2 ? ONECAT_DTYPE_FP16 : ONECAT_DTYPE_FP32, k.stream));
      check_kernel<<<320, 256, 0, cs>>>(static_cast<const T*>(k.out), n, W_,
                                        round, bad + 2 * round);
    }
    REQUIRE_OK(onecat_stream_sync(k.stream));
    std::vector<uint32_t> got(kRounds * 2);
    REQUIRE_CUDA(
        cudaMemcpy(got.data(), k.bad, kRounds * 8, cudaMemcpyDeviceToHost));
    int rounds = 0, first = -1;
    for (int round = kRounds - 1; round >= 0; --round) {
      if (got[2 * round] != 0) {
        ++rounds;
        first = round;
      }
    }
    REQUIRE(rounds == 0,
            "rank %d, %zu values: wrong in %d of %d rounds; in round %d %u "
            "values from %u on",
            r, n, rounds, kRounds, first, got[2 * first], got[2 * first + 1]);
    return true;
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
    for (size_t bytes : kBytes) {
      ok = g.run<__half>(bytes) && ok;
      ok = g.run<float>(bytes) && ok;
    }
  }
  if (!ran) return 77;
  std::printf("%s\n", ok ? "[PASS] every sum is right"
                         : "[FAIL] test_allreduce_uneven_slices");
  return ok ? 0 : 1;
}

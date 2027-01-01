// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// All-to-all of a LOCAL_P2P group with slices that take more than two turns
// through the two staging slots, the last turn shorter than the others. Blocks
// that spin for random times fill every SM from another stream first, so the
// blocks of the exchange start one after another. The barrier between the
// ranks orders equal blocks only: whatever an early block writes in a later
// turn must stay clear of what a late one has not read.
//
// Usage: test_comm_alltoall_turns [laps]. Exit 77 with fewer than two GPUs.
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

constexpr size_t kStagingSlot = 16u << 20;  // kStageSlotBytes
constexpr int kFillerBlocksPerSm = 8;       // all 64 warps of an SM

std::atomic<int> g_failures{0};

#define REQUIRE(cond, ...)                                               \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
      std::fprintf(stderr, __VA_ARGS__);                                 \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error()); \
      ++g_failures;                                                      \
      return false;                                                      \
    }                                                                    \
  } while (0)
#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK, "%s", #expr)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess, "%s", #expr)

inline uint64_t tag_of(int lap, int src, int dst) {
  return (static_cast<uint64_t>(lap + 1) << 40) |
         (static_cast<uint64_t>(src) << 36) | (static_cast<uint64_t>(dst) << 32);
}

__global__ void fill_kernel(uint64_t* out, size_t n, uint64_t tag) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    out[i] = tag + i;
  }
}

__global__ void count_wrong_kernel(const uint64_t* in, size_t n, uint64_t tag,
                                   uint32_t* wrong) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t bad = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    bad += in[i] != tag + i;
  }
  if (bad != 0) atomicAdd(wrong, bad);
}

// A block holds an eighth of an SM for up to `most` clocks.
__global__ __launch_bounds__(256, kFillerBlocksPerSm) void filler_kernel(
    uint32_t seed, uint32_t most) {
  uint32_t x = blockIdx.x * 2654435761u ^ seed;
  x ^= x >> 15;
  x *= 0x2c1b3c6du;
  x ^= x >> 12;
  const long long wait = x % most, t0 = clock64();
  while (clock64() - t0 < wait) {
  }
}

struct Rank {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  cudaStream_t side = nullptr;
  int sms = 0;
  uint64_t* send = nullptr;
  uint64_t* recv = nullptr;
  uint32_t* wrong = nullptr;
};

bool lap_of(Rank& k, int r, int world, size_t words, int lap, uint32_t* bad) {
  REQUIRE_CUDA(cudaSetDevice(r));
  const cudaStream_t st = onecat::detail::unwrap_stream(k.stream);
  for (int p = 0; p < world; ++p) {
    fill_kernel<<<320, 256, 0, st>>>(k.send + p * words, words, tag_of(lap, r, p));
  }
  REQUIRE_CUDA(cudaMemsetAsync(k.recv, 0xee, world * words * 8, st));
  REQUIRE_CUDA(cudaMemsetAsync(k.wrong, 0, 4 * world, st));
  REQUIRE_OK(onecat_stream_sync(k.stream));
  filler_kernel<<<k.sms * kFillerBlocksPerSm * 2, 256, 0, k.side>>>(
      static_cast<uint32_t>(lap * 97 + r), 1000000u);
  const bool direct =
      onecat_comm_transport(k.comm) == ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P;
  // Exercise the copy path, a single rank needing staging, and the opt-out.
  // Every rank must take the same route even when only one buffer aliases.
  if (direct) REQUIRE_OK(onecat_comm_set_copy_path(k.comm, lap % 4 != 3));
  auto* out = direct && lap % 4 == 2 && r == 0 ? k.send : k.recv;
  REQUIRE_OK(onecat_comm_all_to_all(k.comm, k.send, out, words * 2,
                                    ONECAT_DTYPE_INT32, k.stream));
  if (direct && out != k.send) {
    // Peer reads must finish before this stream overwrites the source.
    REQUIRE_CUDA(cudaMemsetAsync(k.send, 0xcc, world * words * 8, st));
  }
  for (int p = 0; p < world; ++p) {
    count_wrong_kernel<<<320, 256, 0, st>>>(out + p * words, words,
                                            tag_of(lap, p, r), k.wrong + p);
  }
  if (direct) {
    // Feed the diagonal directly into an in-place AllGather without a sync.
    REQUIRE_OK(onecat_comm_all_gather(k.comm, out + r * words, out, words * 2,
                                      ONECAT_DTYPE_INT32, k.stream));
    for (int p = 0; p < world; ++p) {
      count_wrong_kernel<<<320, 256, 0, st>>>(out + p * words, words,
                                              tag_of(lap, p, p), k.wrong + p);
    }
  }
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (cudaStreamQuery(st) == cudaErrorNotReady) {
    if (std::chrono::steady_clock::now() > end) {
      std::fprintf(stderr, "[FAIL] rank %d lap %d never ends\n", r, lap);
      std::_Exit(1);
    }
    std::this_thread::yield();
  }
  REQUIRE_CUDA(cudaMemcpy(bad, k.wrong, 4 * world, cudaMemcpyDeviceToHost));
  REQUIRE_CUDA(cudaStreamSynchronize(k.side));
  return true;
}

bool run_world(int world, int laps) {
  // Two whole turns and a short one.
  const size_t slice = 2 * (kStagingSlot / world) + (64u << 10);
  const size_t words = slice / 8;
  std::vector<Rank> ranks(world);
  std::vector<OnecatSession> sessions(world);
  for (int r = 0; r < world; ++r) {
    Rank& k = ranks[r];
    REQUIRE_OK(onecat_session_create(r, &k.sess));
    sessions[r] = k.sess;
    k.stream = onecat_session_comm_stream(k.sess);
    REQUIRE_CUDA(cudaSetDevice(r));
    REQUIRE_CUDA(cudaStreamCreateWithFlags(&k.side, cudaStreamNonBlocking));
    REQUIRE_CUDA(cudaDeviceGetAttribute(&k.sms, cudaDevAttrMultiProcessorCount, r));
    void *s = nullptr, *d = nullptr, *w = nullptr;
    REQUIRE_OK(onecat_vram_alloc(k.sess, world * slice, &s));
    REQUIRE_OK(onecat_vram_alloc(k.sess, world * slice, &d));
    REQUIRE_OK(onecat_vram_alloc(k.sess, 4 * world, &w));
    k.send = static_cast<uint64_t*>(s);
    k.recv = static_cast<uint64_t*>(d);
    k.wrong = static_cast<uint32_t*>(w);
  }
  std::vector<OnecatComm> comms(world, nullptr);
  REQUIRE_OK(onecat_comm_create_local_p2p(sessions.data(), world, comms.data()));
  for (int r = 0; r < world; ++r) ranks[r].comm = comms[r];

  int laps_wrong = 0;
  uint64_t words_wrong = 0;
  bool ok = true;
  for (int lap = 0; lap < laps && ok; ++lap) {
    std::vector<std::vector<uint32_t>> bad(world, std::vector<uint32_t>(world));
    std::vector<std::thread> threads;
    std::atomic<bool> fine{true};
    for (int r = 0; r < world; ++r) {
      threads.emplace_back([&, r] {
        if (!lap_of(ranks[r], r, world, words, lap, bad[r].data())) fine = false;
      });
    }
    for (auto& t : threads) t.join();
    ok = fine.load();
    uint64_t sum = 0;
    for (const auto& row : bad) {
      for (uint32_t v : row) sum += v;
    }
    laps_wrong += sum != 0;
    words_wrong += sum;
  }
  if (ok && words_wrong != 0) ++g_failures;
  std::printf("[%s] TP%d nvlink=%d, %zu bytes a slice: %llu words of 8 bytes wrong in %d of %d exchanges\n",
              ok && words_wrong == 0 ? "PASS" : "FAIL", world,
              onecat_comm_has_nvlink_p2p(comms[0]), slice,
              static_cast<unsigned long long>(words_wrong), laps_wrong, laps);
  for (Rank& k : ranks) {
    onecat_comm_destroy(k.comm);
    (void)cudaStreamDestroy(k.side);
    onecat_vram_free(k.sess, k.send);
    onecat_vram_free(k.sess, k.recv);
    onecat_vram_free(k.sess, k.wrong);
    onecat_session_destroy(k.sess);
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const int laps = argc > 1 ? std::atoi(argv[1]) : 48;
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < 2) {
    std::printf("[SKIP] need >= 2 GPUs (found %d)\n", devices);
    return 77;
  }
  for (int world : {2, 4, 8}) {
    if (world <= devices && !run_world(world, laps)) break;
  }
  std::printf(g_failures.load() == 0 ? "PASSED\n" : "FAILED\n");
  return g_failures.load() == 0 ? 0 : 1;
}

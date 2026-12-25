// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_memcpy_d2h_async into ordinary (pageable) memory. The driver finishes
// such a copy inside the call, and holds a lock meanwhile that every
// allocation needs: on the same GPU, and with some drivers on every GPU of the
// process. A rank that copies the result of an exchange while a peer has yet
// to allocate would wait for that peer for ever. So the call has to wait for
// its stream before it enters the driver.

#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define OK(call) \
  CHECK((call) == ONECAT_OK, "%s: %s", #call, onecat_last_error())
#define CU(call)                                                       \
  do {                                                                 \
    const cudaError_t e_ = (call);                                     \
    CHECK(e_ == cudaSuccess, "%s: %s", #call, cudaGetErrorString(e_)); \
  } while (0)

constexpr int kWords = 1024;
constexpr size_t kBytes = kWords * sizeof(uint32_t);

// Stands for an exchange: ends when a peer, here the test, raises the flag.
__global__ void exchange(const uint32_t* flag, uint32_t* out, uint32_t seed) {
  while (*const_cast<const volatile uint32_t*>(flag) == 0u) {
  }
  if (threadIdx.x < kWords) out[threadIdx.x] = seed + 7u * threadIdx.x;
}

struct Rank {
  int device;
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  void* out = nullptr;
  explicit Rank(int d) : device(d) {
    OK(onecat_session_create(d, &sess));
    OK(onecat_stream_create(sess, 0, &stream));
    OK(onecat_vram_alloc(sess, kBytes, &out));
  }
  ~Rank() {
    OK(onecat_stream_sync(stream));
    onecat_vram_free(sess, out);
    onecat_stream_destroy(stream);
    onecat_session_destroy(sess);
  }
  void launch(const uint32_t* flag, uint32_t seed) {
    CU(cudaSetDevice(device));
    exchange<<<1, 1024, 0, onecat::detail::unwrap_stream(stream)>>>(
        flag, static_cast<uint32_t*>(out), seed);
    CU(cudaGetLastError());
  }
};

struct Flag {
  uint32_t* p = nullptr;
  Flag() {
    CU(cudaHostAlloc(&p, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
    set(0);
  }
  ~Flag() { CU(cudaFreeHost(p)); }
  void set(uint32_t v) { *const_cast<volatile uint32_t*>(p) = v; }
};

bool within(const std::atomic<bool>& done, int ms) {
  for (int i = 0; i < ms && !done; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return done;
}

void expect_words(const uint32_t* got, uint32_t seed, const char* what) {
  int wrong = 0;
  for (int i = 0; i < kWords; ++i) wrong += got[i] != seed + 7u * i;
  CHECK(wrong == 0, "%s: %d of %d words are not what the kernel wrote", what,
        wrong, kWords);
}

// One rank waits in the copy, another one still has to allocate before it can
// send what the first one waits for. (It frees afterwards: cudaFree waits for
// the work of its own GPU in any case.)
void peer_allocates(int copies, int allocates, size_t bytes, uint32_t seed) {
  Rank a(copies);
  OnecatSession peer = nullptr;
  OK(onecat_session_create(allocates, &peer));
  Flag flag;
  std::vector<uint32_t> host(kWords, 0u);
  std::atomic<bool> copied{false}, went{false};
  std::thread copier([&] {
    a.launch(flag.p, seed);
    OK(onecat_memcpy_d2h_async(host.data(), a.out, kBytes, a.stream));
    OK(onecat_stream_sync(a.stream));
    copied = true;
  });
  CHECK(!within(copied, 50), "the copy did not wait for its stream");
  void* p = nullptr;
  std::thread other([&] {
    OK(onecat_vram_alloc(peer, bytes, &p));
    went = true;
  });
  CHECK(within(went, 2000),
        "GPU %d allocates %zu bytes: waits for the copy of GPU %d", allocates,
        bytes, copies);
  flag.set(1);  // the peer's half of the exchange
  other.join();
  copier.join();
  expect_words(host.data(), seed, "ordinary memory");
  onecat_vram_free(peer, p);
  onecat_session_destroy(peer);
}

// A copy to page-locked memory is still asynchronous.
void page_locked(int device, uint32_t seed) {
  Rank a(device);
  Flag flag;
  void* host = nullptr;
  OK(onecat_pinned_alloc(&host, kBytes));
  std::atomic<bool> back{false};
  std::thread copier([&] {
    a.launch(flag.p, seed);
    OK(onecat_memcpy_d2h_async(host, a.out, kBytes, a.stream));
    back = true;
  });
  CHECK(within(back, 2000), "a copy to page-locked memory waits");
  flag.set(1);
  copier.join();
  OK(onecat_stream_sync(a.stream));
  expect_words(static_cast<uint32_t*>(host), seed, "page-locked memory");
  OK(onecat_pinned_free(host));
}

// A copy to ordinary memory can be part of a recorded pass.
void recorded(int device, uint32_t seed) {
  Rank a(device);
  Flag flag;
  flag.set(1);
  std::vector<uint32_t> host(kWords, 0u);
  cudaStream_t cs = onecat::detail::unwrap_stream(a.stream);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CU(cudaSetDevice(device));
  CU(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
  a.launch(flag.p, seed);
  OK(onecat_memcpy_d2h_async(host.data(), a.out, kBytes, a.stream));
  CU(cudaStreamEndCapture(cs, &graph));
  CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (int i = 0; i < 2; ++i) {
    host.assign(kWords, 0u);
    CU(cudaGraphLaunch(exec, cs));
    CU(cudaStreamSynchronize(cs));
    expect_words(host.data(), seed, "recorded pass");
  }
  CU(cudaGraphExecDestroy(exec));
  CU(cudaGraphDestroy(graph));
}

}  // namespace

int main() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
    std::printf("no GPU\n");
    return 77;
  }
  uint32_t seed = 100;
  for (size_t bytes : {size_t{8}, size_t{1} << 20, size_t{64} << 20}) {
    peer_allocates(0, 0, bytes, seed += 13);
    if (n > 1) {
      peer_allocates(0, 1, bytes, seed += 13);
      peer_allocates(1, 0, bytes, seed += 13);
    }
  }
  page_locked(0, seed += 13);
  recorded(0, seed += 13);
  std::printf(g_failures ? "FAILED: %d\n" : "PASSED\n", g_failures);
  return g_failures ? 1 : 0;
}

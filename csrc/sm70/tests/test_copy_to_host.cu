// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_memcpy_d2h_async into ordinary (pageable) memory. The driver finishes
// such a copy inside the call, under a lock that every allocation needs and
// that a launch holds while it waits for room in its queue: one lock for each
// GPU, and with some drivers one for the whole process. Ranks that wait for
// each other in an exchange must not meet there: a rank that copies a result
// may have a peer that has yet to allocate, and a launch without room may wait
// for the very rank that wants its result. So the call must not take the lock.

#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

__global__ void nothing() {}

// One rank's launch finds its queue full and waits in the driver until its GPU
// gets on, which may need the peer that wants to copy a result now. (Two GPUs:
// on one GPU nothing else gets on either while a launch waits.)
void queue_is_full(int launches, int copies, uint32_t seed) {
  Rank a(launches), b(copies);
  Flag flag, open;
  open.set(1);
  b.launch(open.p, seed);
  OK(onecat_stream_sync(b.stream));
  constexpr int kMost = 5000;
  std::atomic<int> launched{0};
  std::atomic<bool> copied{false};
  std::thread launcher([&] {
    a.launch(flag.p, 0);
    for (int i = 0; i < kMost; ++i) {
      nothing<<<1, 1, 0, onecat::detail::unwrap_stream(a.stream)>>>();
      launched = i + 1;
    }
  });
  int before = -1;
  while (launched != before) {
    before = launched;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  CHECK(before < kMost, "the queue took %d launches", kMost);
  std::vector<uint32_t> host(kWords, 0u);
  std::thread copier([&] {
    OK(onecat_memcpy_d2h_async(host.data(), b.out, kBytes, b.stream));
    copied = true;
  });
  CHECK(within(copied, 2000),
        "GPU %d copies to ordinary memory: waits for a launch on GPU %d",
        copies, launches);
  flag.set(1);
  copier.join();
  launcher.join();
  expect_words(host.data(), seed, "beside a full queue");
}

// Any number of bytes, two threads with one stream.
void any_size(int device) {
  Rank a(device);
  constexpr size_t kMiB = size_t{1} << 20;
  constexpr size_t kMost = 3 * kMiB + 4099;
  std::vector<uint8_t> sent(kMost);
  uint32_t x = 1;
  for (auto& v : sent)
    v = static_cast<uint8_t>((x = x * 1664525u + 1013904223u) >> 24);
  void* dev = nullptr;
  OK(onecat_vram_alloc(a.sess, kMost, &dev));
  OK(onecat_memcpy_h2d_async(dev, sent.data(), kMost, a.stream));
  OK(onecat_stream_sync(a.stream));
  auto read = [&](size_t from) {
    for (size_t bytes : {size_t{1}, size_t{7}, size_t{4096}, kMiB - 1, kMiB,
                         kMiB + 1, 3 * kMiB + 5}) {
      std::vector<uint8_t> got(bytes + 2, 0xa5);
      OK(onecat_memcpy_d2h_async(got.data() + 1,
                                 static_cast<const uint8_t*>(dev) + from, bytes,
                                 a.stream));
      CHECK(std::memcmp(got.data() + 1, &sent[from], bytes) == 0 &&
                got[0] == 0xa5 && got[bytes + 1] == 0xa5,
            "%zu bytes from byte %zu", bytes, from);
    }
  };
  std::thread other([&] {
    for (size_t from = 1; from < 4000; from += 97) read(from);
  });
  for (size_t from = 0; from < 4000; from += 101) read(from);
  other.join();
  onecat_vram_free(a.sess, dev);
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
  if (n > 1) {
    queue_is_full(0, 1, seed += 13);
    queue_is_full(1, 0, seed += 13);
  }
  any_size(0);
  page_locked(0, seed += 13);
  recorded(0, seed += 13);
  std::printf(g_failures ? "FAILED: %d\n" : "PASSED\n", g_failures);
  return g_failures ? 1 : 0;
}

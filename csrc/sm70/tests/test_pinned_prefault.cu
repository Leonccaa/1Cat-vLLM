// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Pinned host memory that is touched before the driver sees it (onecat_pinned_alloc_prefault): zeroed,
// good for async copies on every GPU, freed by onecat_pinned_free, and short for a GPU that is at work.

#include "onecat/runtime.h"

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

#define OK(call) CHECK((call) == ONECAT_OK, "%s: %s", #call, onecat_last_error())

constexpr size_t kChunk = 172ull << 20;

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

__global__ void step_kernel(float* p) {
  float x = p[threadIdx.x];
  for (int i = 0; i < 2000; ++i) x = x * 1.0001f + 1e-7f;
  p[threadIdx.x] = x;
}

void round_trip(int device, size_t bytes) {
  void* h = nullptr;
  OK(onecat_pinned_alloc_prefault(device, &h, bytes));
  CHECK(h != nullptr, "no memory for %zu bytes", bytes);
  if (h == nullptr) return;
  auto* b = static_cast<uint8_t*>(h);
  size_t dirty = 0;
  for (size_t i = 0; i < bytes; ++i) dirty += b[i] != 0;
  CHECK(dirty == 0, "%zu of %zu bytes are not zero", dirty, bytes);
  int n = 0;
  cudaGetDeviceCount(&n);
  // Every GPU copies from it and back to it, whichever one it was made for.
  for (int d = 0; d < n; ++d) {
    cudaSetDevice(d);
    void* dev = nullptr;
    CHECK(cudaMalloc(&dev, bytes) == cudaSuccess, "device %d: cudaMalloc", d);
    for (size_t i = 0; i < bytes; ++i) b[i] = static_cast<uint8_t>(i * 131 + d);
    CHECK(cudaMemcpyAsync(dev, h, bytes, cudaMemcpyHostToDevice, nullptr) == cudaSuccess, "h2d");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync");
    std::memset(b, 0, bytes);
    CHECK(cudaMemcpyAsync(h, dev, bytes, cudaMemcpyDeviceToHost, nullptr) == cudaSuccess, "d2h");
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync");
    size_t bad = 0;
    for (size_t i = 0; i < bytes; ++i) bad += b[i] != static_cast<uint8_t>(i * 131 + d);
    CHECK(bad == 0, "device %d: %zu of %zu bytes differ after a round trip", d, bad, bytes);
    cudaFree(dev);
  }
  cudaSetDevice(0);
  unsigned flags = 0;
  CHECK(cudaHostGetFlags(&flags, h) == cudaSuccess, "the driver does not know the memory");
  OK(onecat_pinned_free(h));
  CHECK(cudaHostGetFlags(&flags, h) != cudaSuccess, "the driver still holds the freed memory");
  (void)cudaGetLastError();
}

__global__ void count_kernel(uint32_t* p, size_t n, size_t stride) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    p[i * stride] += static_cast<uint32_t>(i);
  }
}

// A block for several touching threads (a KV pool in host RAM): all of it there and zero, and every
// GPU's kernels read and write it through the host pointer.
void big_block() {
  constexpr size_t kBytes = (size_t{1300} << 20) + 4100, kStride = 1024;
  void* h = nullptr;
  auto t = Clock::now();
  OK(onecat_pinned_alloc_prefault(0, &h, kBytes));
  const double took = ms_since(t);
  if (h == nullptr) return;
  const auto* w = static_cast<const uint64_t*>(h);
  size_t dirty = 0;
  for (size_t i = 0; i < kBytes / 8; ++i) dirty += w[i] != 0;
  CHECK(dirty == 0, "%zu words of the big block are not zero", dirty);
  int n = 0;
  cudaGetDeviceCount(&n);
  const size_t pages = kBytes / 4 / kStride;
  for (int d = 0; d < n; ++d) {
    cudaSetDevice(d);
    count_kernel<<<256, 256>>>(static_cast<uint32_t*>(h), pages, kStride);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "device %d: a kernel on the host pointer", d);
  }
  const auto* p = static_cast<const uint32_t*>(h);
  size_t bad = 0;
  for (size_t i = 0; i < pages; ++i) bad += p[i * kStride] != static_cast<uint32_t>(i) * n;
  CHECK(bad == 0, "%zu of %zu pages differ after the kernels", bad, pages);
  cudaSetDevice(0);
  OK(onecat_pinned_free(h));
  void* plain = nullptr;
  t = Clock::now();
  OK(onecat_pinned_alloc(&plain, kBytes));
  std::printf("1.3 GiB: cudaHostAlloc %.0f ms, touched first %.0f ms\n", ms_since(t), took);
  OK(onecat_pinned_free(plain));
}

// The longest kernel round on GPU 0 while another thread takes one chunk.
double stall_ms(bool prefault, double* took) {
  float* d = nullptr;
  cudaSetDevice(0);
  cudaMalloc(&d, 4096);
  cudaMemset(d, 0, 4096);
  std::atomic<bool> stop{false}, counting{false};
  double worst = 0;
  std::thread work([&] {
    cudaSetDevice(0);
    cudaStream_t s = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    while (!stop) {
      const auto t = Clock::now();
      step_kernel<<<64, 128, 0, s>>>(d);
      cudaStreamSynchronize(s);
      if (counting) worst = std::max(worst, ms_since(t));
    }
    cudaStreamDestroy(s);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  counting = true;
  const auto t = Clock::now();
  void* h = nullptr;
  OK(prefault ? onecat_pinned_alloc_prefault(0, &h, kChunk) : onecat_pinned_alloc(&h, kChunk));
  *took = ms_since(t);
  stop = true;
  work.join();
  OK(onecat_pinned_free(h));
  cudaFree(d);
  return worst;
}

}  // namespace

int main() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("no GPU: skipped\n");
    return 0;
  }
  void* none = reinterpret_cast<void*>(1);
  OK(onecat_pinned_alloc_prefault(0, &none, 0));
  CHECK(none == nullptr, "zero bytes must give no memory");
  CHECK(onecat_pinned_alloc_prefault(0, nullptr, 4096) == ONECAT_ERR_INVALID_ARG, "null out_ptr");
  for (size_t bytes : {size_t{1}, size_t{4097}, (size_t{2} << 20) + 5, size_t{43} << 20}) round_trip(n - 1, bytes);
  big_block();
  double plain_took = 0, took = 0;
  const double plain = stall_ms(false, &plain_took), touched = stall_ms(true, &took);
  std::printf("172 MiB: cudaHostAlloc %.1f ms, longest kernel round %.2f ms; touched first %.1f ms, %.2f ms\n",
              plain_took, plain, took, touched);
  CHECK(touched < 0.5 * plain, "touching first must hold the GPU for less than half as long");
  std::printf(g_failures == 0 ? "all passed\n" : "%d failed\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}

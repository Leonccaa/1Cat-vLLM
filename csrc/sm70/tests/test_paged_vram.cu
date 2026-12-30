// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Paged VRAM (onecat_vram_alloc_paged): the content survives sharing between GPUs and the release of
// pages beside it, kernels and copies on every GPU see it, and the memory really comes back.

#include "onecat/runtime.h"

#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);          \
      std::fprintf(stderr, __VA_ARGS__);                                   \
      std::fprintf(stderr, "\n");                                          \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

#define OK(call) CHECK((call) == ONECAT_OK, "%s: %s", #call, onecat_last_error())

constexpr size_t kPage = 2ull << 20;
constexpr size_t kPages = 64;
constexpr size_t kBytes = kPages * kPage;
// The shared tensor starts and ends inside a page, as a real one does.
constexpr size_t kOff = 3 * kPage + 4096;
constexpr size_t kLen = 41 * kPage + 12288;
// Pieces of 4 and of 1 page in the shared tensor, and a dead tensor from page 51 to 56.
constexpr size_t kCuts[] = {4,  8,  12, 16, 20, 21, 22, 23, 24, 28, 32, 36, 40, 41, 42, 43, 44, 51, 56};

__global__ void fill(uint32_t* p, uint32_t n, uint32_t seed) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    p[i] = i * 2654435761u + seed;
  }
}

__global__ void count_wrong(const uint32_t* p, uint32_t from, uint32_t to, uint32_t seed, uint32_t* wrong) {
  uint32_t bad = 0;
  for (uint32_t i = from + blockIdx.x * blockDim.x + threadIdx.x; i < to; i += gridDim.x * blockDim.x) {
    bad += p[i] != i * 2654435761u + seed;
  }
  if (bad != 0) {
    atomicAdd(wrong, bad);
  }
}

__global__ void spin(long long cycles) {
  const long long start = clock64();
  while (clock64() - start < cycles) {
  }
}

uint32_t wrong_words(OnecatSession sess, int dev, const void* base, size_t from, size_t to, uint32_t seed) {
  cudaSetDevice(dev);
  cudaStream_t stream = onecat::detail::unwrap_stream(onecat_session_compute_stream(sess));
  void* out = nullptr;
  OK(onecat_vram_alloc(sess, 4, &out));
  uint32_t wrong = 0;
  cudaMemsetAsync(out, 0, 4, stream);
  count_wrong<<<64, 256, 0, stream>>>(static_cast<const uint32_t*>(base), static_cast<uint32_t>(from / 4),
                                      static_cast<uint32_t>(to / 4), seed, static_cast<uint32_t*>(out));
  cudaMemcpyAsync(&wrong, out, 4, cudaMemcpyDeviceToHost, stream);
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "GPU %d faulted", dev);
  onecat_vram_free(sess, out);
  return wrong;
}

size_t free_vram(int dev) {
  size_t free_b = 0, total = 0;
  cudaSetDevice(dev);
  cudaMemGetInfo(&free_b, &total);
  return free_b;
}

}  // namespace

int main() {
  int32_t count = 0;
  if (onecat_device_count(&count) != ONECAT_OK || count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_paged_vram.\n");
    return 0;
  }
  const int world = std::min(count, 4);
  std::vector<OnecatSession> sess(world);
  std::vector<void*> base(world);
  for (int r = 0; r < world; ++r) {
    if (onecat_session_create(r, &sess[r]) != ONECAT_OK) {
      std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n", onecat_last_error());
      return 1;
    }
  }
  for (int a = 0; a < world; ++a) {
    for (int b = 0; b < world; ++b) {
      int peer = 0;
      if (a != b && cudaDeviceCanAccessPeer(&peer, a, b) == cudaSuccess && peer != 0) {
        cudaSetDevice(a);
        const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        CHECK(e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled, "peer access %d to %d", a, b);
      }
    }
  }
  const uint32_t seed = 77;
  std::vector<size_t> cuts;
  for (size_t c : kCuts) cuts.push_back(c * kPage);
  std::vector<size_t> before(world);
  for (int r = 0; r < world; ++r) {
    before[r] = free_vram(r);
    const OnecatStatus st = onecat_vram_alloc_paged(sess[r], kBytes, cuts.data(), static_cast<int32_t>(cuts.size()), &base[r]);
    if (st == ONECAT_ERR_UNSUPPORTED) {
      std::printf("[SKIP] no virtual memory API; skipping test_paged_vram.\n");
      return 0;
    }
    CHECK(st == ONECAT_OK, "alloc_paged on GPU %d: %s", r, onecat_last_error());
    if (g_failures != 0) {
      return 1;
    }
    cudaSetDevice(r);
    cudaStream_t stream = onecat::detail::unwrap_stream(onecat_session_compute_stream(sess[r]));
    fill<<<64, 256, 0, stream>>>(static_cast<uint32_t*>(base[r]), kBytes / 4, seed);
    cudaStreamSynchronize(stream);
  }

  // Every rank keeps its share of the pages wholly inside the tensor; the content stays the same.
  std::vector<size_t> freed(world);
  size_t freed_all = 0;
  for (int r = 0; r < world; ++r) {
    const size_t f0 = free_vram(r);
    OK(onecat_vram_share_pages(base.data(), world, r, kOff, kLen, &freed[r]));
    CHECK(world == 1 || free_vram(r) == f0 + freed[r], "GPU %d: %zu bytes said freed, %zu seen", r, freed[r],
          free_vram(r) - f0);
    CHECK(world != 4 || freed[r] == freed[0], "GPU %d freed %zu bytes, GPU 0 %zu", r, freed[r], freed[0]);
    freed_all += freed[r];
  }
  // 16 pieces of 40 pages lie inside; with 4 GPUs one copy of them is left.
  CHECK(world != 4 || freed_all == 40 * 3 * kPage, "freed %zu pages of 120", freed_all / kPage);
  for (int r = 0; r < world; ++r) {
    CHECK(wrong_words(sess[r], r, base[r], 0, kBytes, seed) == 0, "GPU %d reads other content after sharing", r);
  }

  // Dead pages in the middle go; their neighbours stay.
  const size_t dead = 50 * kPage + 1000, dead_len = 6 * kPage;
  for (int r = 0; r < world; ++r) {
    size_t got = 0;
    const size_t f0 = free_vram(r);
    OK(onecat_vram_release_pages(static_cast<char*>(base[r]) + dead, dead_len, &got));
    CHECK(got == 5 * kPage && free_vram(r) == f0 + got, "GPU %d released %zu pages", r, got / kPage);
    OK(onecat_vram_release_pages(static_cast<char*>(base[r]) + dead, dead_len, &got));
    CHECK(got == 0, "released pages counted twice");
    CHECK(wrong_words(sess[r], r, base[r], 0, 51 * kPage, seed) == 0, "GPU %d: content before the gap", r);
    CHECK(wrong_words(sess[r], r, base[r], 56 * kPage, kBytes, seed) == 0, "GPU %d: content after the gap", r);
  }

  // Other memory is left alone.
  void* plain = nullptr;
  size_t got = 1;
  OK(onecat_vram_alloc(sess[0], kBytes, &plain));
  OK(onecat_vram_release_pages(plain, kBytes, &got));
  CHECK(got == 0, "released pages of plain memory");
  onecat_vram_free(sess[0], plain);

  // Freed in any order: a page lives until the last rank that maps it lets go.
  onecat_vram_free(sess[0], base[0]);
  for (int r = 1; r < world; ++r) {
    CHECK(wrong_words(sess[r], r, base[r], kOff, kOff + kLen, seed) == 0, "GPU %d lost pages of a freed rank", r);
  }
  // A kernel that still waits to read the range finishes first, as with cudaFree.
  for (int r = 1; r < world; ++r) {
    cudaSetDevice(r);
    cudaStream_t stream = onecat::detail::unwrap_stream(onecat_session_compute_stream(sess[r]));
    void* out = nullptr;
    OK(onecat_vram_alloc(sess[r], 4, &out));
    uint32_t wrong = 1;
    cudaMemsetAsync(out, 0, 4, stream);
    spin<<<1, 1, 0, stream>>>(300000000ll);
    count_wrong<<<64, 256, 0, stream>>>(static_cast<const uint32_t*>(base[r]), kOff / 4, (kOff + kLen) / 4, seed,
                                        static_cast<uint32_t*>(out));
    onecat_vram_free(sess[r], base[r]);
    cudaMemcpyAsync(&wrong, out, 4, cudaMemcpyDeviceToHost, stream);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess && wrong == 0, "GPU %d: freed under a running kernel", r);
    onecat_vram_free(sess[r], out);
  }
  for (int r = 0; r < world; ++r) {
    const size_t now = free_vram(r);
    CHECK(now + kPage >= before[r], "GPU %d leaks %zu bytes", r, before[r] - now);
    onecat_session_destroy(sess[r]);
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "test_paged_vram: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_paged_vram: PASS (%d GPUs, %zu pages freed by sharing)\n", world, freed_all / kPage);
  return 0;
}

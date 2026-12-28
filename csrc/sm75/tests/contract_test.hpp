// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Helpers of the SM75 descriptor-contract card tests.
#pragma once

#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(expr)                                                   \
  do {                                                                  \
    if (!(expr)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, \
                   #expr, onecat_last_error());                         \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

#define REQUIRE_OK(expr) REQUIRE((expr) == ONECAT_OK)
#define REQUIRE_CUDA(expr) REQUIRE((expr) == cudaSuccess)

namespace contract_test {

template <class T>
struct DeviceArray {
  T* p = nullptr;
  size_t n = 0;
  explicit DeviceArray(size_t count, int fill_byte = 0) : n(count) {
    REQUIRE_CUDA(cudaMalloc(&p, count * sizeof(T)));
    REQUIRE_CUDA(cudaMemset(p, fill_byte, count * sizeof(T)));
    drain();
  }
  explicit DeviceArray(const std::vector<T>& host) : n(host.size()) {
    REQUIRE_CUDA(cudaMalloc(&p, n * sizeof(T)));
    REQUIRE_CUDA(cudaMemcpy(p, host.data(), n * sizeof(T),
                            cudaMemcpyHostToDevice));
    drain();
  }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  ~DeviceArray() { cudaFree(p); }
  // The kernels run on the session stream, which does not wait for the fill
  // or upload above on the default stream.
  static void drain() { REQUIRE_CUDA(cudaDeviceSynchronize()); }
  std::vector<T> host() const {
    std::vector<T> out(n);
    REQUIRE_CUDA(
        cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

// Deterministic integers in [lo, hi].
struct Rng {
  uint64_t s;
  int next(int lo, int hi) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return lo + static_cast<int>((s >> 33) % static_cast<uint64_t>(hi - lo + 1));
  }
};

struct Session {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  Session() {
    REQUIRE_OK(onecat_session_create(0, &sess));
    stream = onecat_session_compute_stream(sess);
  }
  ~Session() { onecat_session_destroy(sess); }
  void sync() const { REQUIRE_OK(onecat_stream_sync(stream)); }
};

}  // namespace contract_test

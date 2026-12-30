// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared fixture of the skinny NVFP4 MoE decode bench and test: status checks,
// reproducible random weights in the packed format and a device buffer.
#pragma once

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace moe_fixture {

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CU(expr)                                                     \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,  \
                   #expr, cudaGetErrorString(_e));                         \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

__device__ inline uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

__global__ void fill_bytes_kernel(uint8_t* p, size_t n, uint32_t seed) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    p[i] = static_cast<uint8_t>(mix64(i ^ (static_cast<uint64_t>(seed) << 32)));
  }
}

// FP8 E4M3 scale bytes of magnitude 0.5 .. 2 (random bytes would hit the NaN
// encodings and every output would be NaN, which compares equal to anything).
__global__ void fill_scale_bytes_kernel(uint8_t* p, size_t n, uint32_t seed) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    p[i] = static_cast<uint8_t>(0x30u + (mix64(i ^ (static_cast<uint64_t>(seed) << 32)) & 0xFu));
  }
}

template <typename T>
__global__ void fill_uniform_kernel(T* p, size_t n, uint32_t seed, float lo,
                                    float hi) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    const uint64_t h = mix64(i ^ (static_cast<uint64_t>(seed) << 32));
    const float v = lo + (hi - lo) * (static_cast<float>(h >> 40) * (1.0f / 16777216.0f));
    if constexpr (sizeof(T) == 2) {
      p[i] = __float2half(v);
    } else {
      p[i] = v;
    }
  }
}

struct DevBuf {
  OnecatSession sess;
  void* ptr = nullptr;
  size_t bytes;
  DevBuf(OnecatSession s, size_t n) : sess(s), bytes(n) {
    if (onecat_vram_alloc(sess, n, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", n, onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

// cudaMemset returns before the fill has run, and it runs on the default
// stream, which the non-blocking streams of a session do not wait for. This
// fills and waits, so that a call launched next cannot overtake the fill.
inline void fill_device(void* p, int value, size_t bytes) {
  CHECK_CU(cudaMemset(p, value, bytes));
  CHECK_CU(cudaStreamSynchronize(nullptr));
}

inline uint32_t g_seed = 1;

inline void fill_bytes(void* p, size_t n) {
  fill_bytes_kernel<<<4096, 256>>>(static_cast<uint8_t*>(p), n, g_seed++);
  CHECK_CU(cudaGetLastError());
}
inline void fill_scale_bytes(void* p, size_t n) {
  fill_scale_bytes_kernel<<<4096, 256>>>(static_cast<uint8_t*>(p), n, g_seed++);
  CHECK_CU(cudaGetLastError());
}
template <typename T>
void fill_uniform(void* p, size_t n, float lo, float hi) {
  fill_uniform_kernel<T><<<4096, 256>>>(static_cast<T*>(p), n, g_seed++, lo, hi);
  CHECK_CU(cudaGetLastError());
}

// Number of finite, non-zero FP16 values: a byte-wise A/B of outputs means
// nothing when they are all NaN or zero.
inline size_t count_finite_nonzero(const uint16_t* values, size_t n) {
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    count += ((values[i] & 0x7C00u) != 0x7C00u && (values[i] & 0x7FFFu) != 0u) ? 1 : 0;
  }
  return count;
}

// Whether a byte-wise comparison of these FP16 outputs can find a difference:
// nine in ten of them are finite and non-zero.
inline bool output_is_comparable(const uint16_t* values, size_t n) {
  return count_finite_nonzero(values, n) >= n * 9 / 10;
}

}  // namespace moe_fixture

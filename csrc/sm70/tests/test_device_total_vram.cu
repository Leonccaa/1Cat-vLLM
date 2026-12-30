// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — `onecat_device_query` reads the total VRAM of a card from its device
// properties and creates no CUDA context. Plans are sized with that number; before, they were
// sized with the total `cudaMemGetInfo` reports inside a context. On every visible card the two
// have to be one number, and what `onecat_device_free_vram` measures cannot exceed it.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "onecat/runtime.h"

int main() {
  int32_t count = 0;
  if (onecat_device_count(&count) != ONECAT_OK) {
    std::printf("FAIL onecat_device_count\n");
    return 1;
  }
  if (count == 0) {
    // Like test_runtime_comm: a host without a card has nothing to compare.
    std::printf("[SKIP] No CUDA GPUs detected.\n");
    return 0;
  }
  int failures = 0;
  for (int32_t d = 0; d < count; ++d) {
    // The query comes first: at this point the process has no context on card d.
    OnecatDeviceInfo info{};
    if (onecat_device_query(d, &info) != ONECAT_OK) {
      std::printf("FAIL GPU %d: onecat_device_query\n", d);
      ++failures;
      continue;
    }
    size_t ctx_free = 0;
    size_t ctx_total = 0;
    if (cudaSetDevice(d) != cudaSuccess ||
        cudaMemGetInfo(&ctx_free, &ctx_total) != cudaSuccess) {
      std::printf("FAIL GPU %d: cudaMemGetInfo\n", d);
      ++failures;
      continue;
    }
    uint64_t free_bytes = 0;
    if (onecat_device_free_vram(d, &free_bytes) != ONECAT_OK) {
      std::printf("FAIL GPU %d: onecat_device_free_vram\n", d);
      ++failures;
      continue;
    }
    const bool same_total = static_cast<uint64_t>(ctx_total) == info.total_vram_bytes;
    const bool free_fits = free_bytes <= info.total_vram_bytes;
    if (!same_total || !free_fits) {
      ++failures;
    }
    std::printf(
        "[%s] GPU %d (%s): total %llu B from the properties, %llu B from cudaMemGetInfo, "
        "free %llu B\n",
        same_total && free_fits ? " OK " : "FAIL", d, info.name,
        static_cast<unsigned long long>(info.total_vram_bytes),
        static_cast<unsigned long long>(ctx_total),
        static_cast<unsigned long long>(free_bytes));
  }
  if (failures == 0) {
    std::printf("test_device_total_vram: all passed (%d cards)\n", count);
  }
  return failures == 0 ? 0 : 1;
}

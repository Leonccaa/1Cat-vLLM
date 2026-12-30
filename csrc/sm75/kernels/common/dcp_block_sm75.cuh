// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — block ownership of the DCP-sharded paged caches: whole virtual blocks per rank.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace onecat::sm75 {

/// Physical block of virtual block `vb` on `dcp_rank` (dcp_size a power of two), or -1 when the
/// block is unmapped or held by another rank. The dummy block is mapped on every rank.
__device__ __forceinline__ int32_t dcp_phys_block(int32_t vb, int32_t dcp_size, int32_t dcp_rank,
                                                  int32_t virtual_dummy_block,
                                                  int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) return phys_dummy_block;
  if (dcp_size <= 1) return vb;
  if ((vb & (dcp_size - 1)) != dcp_rank) return -1;
  return vb >> (__ffs(dcp_size) - 1);
}

}  // namespace onecat::sm75

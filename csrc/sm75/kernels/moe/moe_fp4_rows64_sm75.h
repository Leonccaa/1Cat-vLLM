// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Expert tile schedule of the grouped Turing MoE path and the NVFP4 kernels
// over 64-row tiles (moe_fp4_rows64_sm75.cu).
#pragma once

#include "onecat/ops_moe.h"

#include <cuda_fp16.h>
#include <cstdint>

namespace onecat::sm75::moe_detail {

// Tokens per expert tile of the 64-row kernels.
inline constexpr int32_t kRows64TileRows = 64;

// One tile: rows perm[beg .. beg + cnt) of expert `expert`.
struct MoeFp4TileDesc {
  int32_t expert;
  int32_t beg;
  int32_t cnt;
};

// act_sorted[pos, I] = activation of slot perm[pos] (token perm[pos] / top_k).
// `tiles` hold at most kRows64TileRows rows each; `max_tiles` sizes the grid.
OnecatStatus launch_nvfp4_rows64_w13(const OnecatMoeNvfp4GroupedDesc& d,
                                     const half* x, half* act_sorted,
                                     const int32_t* perm,
                                     const MoeFp4TileDesc* tiles,
                                     const int32_t* num_tiles,
                                     int32_t max_tiles, cudaStream_t stream);

// out_slots[perm[pos], H] = W2 of act_sorted[pos].
OnecatStatus launch_nvfp4_rows64_w2(const OnecatMoeNvfp4GroupedDesc& d,
                                    const half* act_sorted, half* out_slots,
                                    const int32_t* perm,
                                    const MoeFp4TileDesc* tiles,
                                    const int32_t* num_tiles, int32_t max_tiles,
                                    cudaStream_t stream);

}  // namespace onecat::sm75::moe_detail

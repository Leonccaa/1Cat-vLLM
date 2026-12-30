// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 one-row FP8-QPN8 GEMM: how many warps of a CTA share K.

#pragma once

#include <cstdint>

namespace onecat::sm75 {

// A CTA of the one-row FP8-QPN8 kernel computes 8 outputs (with fused SiLU the
// gate and the up output of each) and its warps split K in tiles of 64. Four
// warps per CTA (8 CTAs per SM) fill the card when there are many CTAs. A launch
// with few of them leaves most warp slots idle and is bound by the length of the
// loop one warp runs, so there more warps share K: 16 with at most one CTA per
// SM, 8 with at most two. The same holds for a launch whose last wave of 8 CTAs
// per SM is short, at most 3 CTAs per SM: 8 warps then. The full waves before it
// are a little slower with 8 warps at short K, so k has to reach 1536 after one
// full wave and 2048 after more (measured on 72 SMs, up to 7 full waves). With 8
// or 16 warps each keeps at least two K tiles.
inline int32_t fp8_qpn8_m1_warps(int32_t sm_count, int32_t ctas, int32_t k) {
  int32_t warps = 4;
  if (ctas <= sm_count) {
    warps = 16;
  } else if (ctas <= 2 * sm_count) {
    warps = 8;
  } else {
    const int32_t wave = 8 * sm_count;
    const int32_t tail = ctas % wave;
    const int32_t min_k = ctas < 2 * wave ? 1536 : 2048;
    if (ctas > wave && tail > 0 && tail <= 3 * sm_count && k >= min_k) warps = 8;
  }
  const int32_t k_tiles = k >> 6;
  while (warps > 4 && k_tiles < 2 * warps) warps >>= 1;
  return warps;
}

}  // namespace onecat::sm75

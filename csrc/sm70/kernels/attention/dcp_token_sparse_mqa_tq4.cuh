// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

__device__ __forceinline__ void q16_prefetch_tq4_tile_l2(
    const void* __restrict__ cache, const int64_t* __restrict__ tile_slots,
    int32_t n_tile, int32_t tid) {
  if (tid < n_tile) {
    attn_prefetch_l2(static_cast<const uint8_t*>(cache) +
                     (tile_slots[tid] << 7));
  }
}

__device__ __forceinline__ void q16_load_tq4_tile_to_smem(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ tile_slots, int32_t n_tile, int32_t tid) {
  const uint8_t* base = static_cast<const uint8_t*>(cache);
  const int32_t r0 = tid >> 4;   // 0..7
  const int32_t c16 = tid & 15;  // 0..15 (8B/thread = 128B/16t = 256 nibbles)
  const int32_t col = c16 << 3;  // 0..120
  const int32_t c4_base = c16 << 2;
  const uint2 z2 = make_uint2(0u, 0u);
#pragma unroll 1
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t r = r0 + (p << 3);
    const uint2 raw =
        (r < n_tile)
            ? __ldcs(reinterpret_cast<const uint2*>(
                  base + (tile_slots[r] << 7) + col))
            : z2;
    __half* dst = s_kv + (r << 8);
    const int32_t m = swizzle_c4(r, 0);
    uint2 lo0, hi0, lo1, hi1;
    onecat::tq4::decode8_h8_unit_half2(raw.x, lo0, hi0);
    onecat::tq4::decode8_h8_unit_half2(raw.y, lo1, hi1);
    *reinterpret_cast<uint2*>(dst + (((c4_base + 0) ^ m) << 2)) = lo0;
    *reinterpret_cast<uint2*>(dst + (((c4_base + 1) ^ m) << 2)) = hi0;
    *reinterpret_cast<uint2*>(dst + (((c4_base + 2) ^ m) << 2)) = lo1;
    *reinterpret_cast<uint2*>(dst + (((c4_base + 3) ^ m) << 2)) = hi1;
  }
}


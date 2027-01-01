// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Device helpers of the grouped GQA kernels: the key window of a query row, the
// tiles of a split, 16-byte row stores and gate, and the mma.m16n8k8 and
// ldmatrix helpers of sm75_mma.cuh on register arrays and shared-memory row
// pointers.
#pragma once

#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/common/sm75_mma.cuh"

#include <cstdint>

namespace onecat::sm75::gqa_grouped {

// Keys [lo, hi) read by the query at position `pos` of a sequence of `kv_len`
// keys: the window of the decode kernel in gqa_decode_splitk_sm75.cu. A call
// with a window is causal here (gqa_grouped_serves).
__device__ __forceinline__ void row_window(int32_t pos, int32_t kv_len,
                                           int32_t sliding_window,
                                           bool is_causal, int32_t& lo,
                                           int32_t& hi) {
  hi = is_causal ? pos + 1 : kv_len;
  lo = (sliding_window > 0 && hi > sliding_window) ? hi - sliding_window : 0;
}

// The unit of the summation is a 32-key tile on a fixed grid: tile i holds the
// keys [32 i, 32 i + 32) and belongs to split i % num_splits. A row whose keys
// all lie in the first two tiles adds them up as one unit instead, in the split
// of its last tile, so that a sequence of up to 64 keys needs no combine. Which
// way a row takes depends on its own window alone. It therefore adds its keys
// in the same groups, and gets the same bits, whatever other rows a call
// computes, and in a decode step as in a verify step.
inline constexpr int32_t kOneUnitKeys = 64;

// The splits with keys in [lo, hi): `count` from `first` on, modulo the number
// of splits.
struct RowSplits {
  int32_t first, count;
};

__device__ __forceinline__ RowSplits row_splits(int32_t lo, int32_t hi,
                                                int32_t num_splits) {
  if (num_splits == 1) return {0, 1};
  if (hi <= kOneUnitKeys) return {hi > 32 ? 1 : 0, 1};
  const int32_t lo_tile = lo >> 5;
  const int32_t tiles = ((hi - 1) >> 5) - lo_tile + 1;
  return {lo_tile % num_splits, tiles < num_splits ? tiles : num_splits};
}

// A split is a unit of the summation, not a CTA. The CTAs of a (sequence, KV
// head, query tile) share out its splits, each of which gets its own partial. A
// row's bits therefore do not depend on their number.

// The tiles of the splits of a CTA over the keys [lo, hi), split by split. It
// goes through every num_ctas-th split, counted from the first one with keys.
struct SplitTiles {
  static constexpr int32_t kNone = 0x7FFFFFFF;
  int32_t hi, num_splits, num_ctas;
  int32_t lo_tile, first, count;

  __device__ __forceinline__ SplitTiles(int32_t key_lo, int32_t key_hi,
                                        int32_t splits, int32_t ctas)
      : hi(key_hi),
        num_splits(splits),
        num_ctas(ctas),
        lo_tile(key_lo >> 5),
        first(lo_tile % splits),
        count(min(((key_hi - 1) >> 5) - lo_tile + 1, splits)) {}

  __device__ __forceinline__ int32_t split(int32_t ordinal) const {
    const int32_t sp = first + ordinal;
    return sp < num_splits ? sp : sp - num_splits;
  }

  // First key of the first tile of a split; kNone past the last split.
  __device__ __forceinline__ int32_t first_key(int32_t ordinal) const {
    return ordinal < count ? (lo_tile + ordinal) * 32 : kNone;
  }

  // The tile after `key` in its split, or the first one of the CTA's next
  // split, to which `ordinal` is advanced.
  __device__ __forceinline__ int32_t next(int32_t key, int32_t& ordinal) const {
    if (key == kNone) return kNone;
    if (key + num_splits * 32 < hi) return key + num_splits * 32;
    ordinal += num_ctas;
    return first_key(ordinal);
  }
};

// Eight FP16 values from global memory: one 16-byte load, element by element
// when unaligned.
__device__ __forceinline__ uint4 load_row8(const __half* src) {
  if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(src));
  }
  uint32_t words[4];
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    words[j] =
        static_cast<uint32_t>(__half_as_ushort(__ldg(src + 2 * j))) |
        (static_cast<uint32_t>(__half_as_ushort(__ldg(src + 2 * j + 1))) << 16);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

// Eight FP16 values to global memory: one 16-byte store, element by element
// when unaligned.
__device__ __forceinline__ void store_row8(__half* dst, uint4 val) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(dst) = val;
  } else {
    // Halves taken from the words in registers: the address of `val` would put
    // it on the stack.
    const uint32_t words[4] = {val.x, val.y, val.z, val.w};
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      dst[2 * j] =
          __ushort_as_half(static_cast<unsigned short>(words[j] & 0xFFFFu));
      dst[2 * j + 1] =
          __ushort_as_half(static_cast<unsigned short>(words[j] >> 16));
    }
  }
}

// Eight output values times the sigmoid of the eight gate values at `gate`.
__device__ __forceinline__ uint4 apply_gate_row8(uint4 val,
                                                 const __half* gate) {
  const uint4 g4 = load_row8(gate);
  return make_uint4(paged_attn_gate_pair_u32(val.x, g4.x),
                    paged_attn_gate_pair_u32(val.y, g4.y),
                    paged_attn_gate_pair_u32(val.z, g4.z),
                    paged_attn_gate_pair_u32(val.w, g4.w));
}

__device__ __forceinline__ void mma_m16n8k8_f16_f32(float (&c)[4], uint32_t a0,
                                                    uint32_t a1, uint32_t b0) {
  onecat::sm75::mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], a0, a1, b0);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4],
                                            const void* smem_row_ptr) {
  const uint4 x = onecat::sm75::ldmatrix_x4<false>(
      onecat::sm75::smem_u32_addr(smem_row_ptr));
  r[0] = x.x;
  r[1] = x.y;
  r[2] = x.z;
  r[3] = x.w;
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4],
                                                  const void* smem_row_ptr) {
  const uint4 x = onecat::sm75::ldmatrix_x4<true>(
      onecat::sm75::smem_u32_addr(smem_row_ptr));
  r[0] = x.x;
  r[1] = x.y;
  r[2] = x.z;
  r[3] = x.w;
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2],
                                            const void* smem_row_ptr) {
  const uint2 x = onecat::sm75::ldmatrix_x2<false>(
      onecat::sm75::smem_u32_addr(smem_row_ptr));
  r[0] = x.x;
  r[1] = x.y;
}

}  // namespace onecat::sm75::gqa_grouped

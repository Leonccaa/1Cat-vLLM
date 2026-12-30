// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Scale byte of the V100 NVFP4 prefill kernels (W13 and W2 smem
// kernels) read from six-bit scale planes (scale_format 1, layouts in
// skinny_moe_nvfp4_s6.cuh). The byte is rebuilt exactly (`base + nibble + 16 * high`),
// so the kernel dequantises the same FP8 byte as with the raster.
#pragma once

#include "skinny_moe_nvfp4_s6.cuh"

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

// The prefill kernels step K two groups at a time (`ks`); the group of a thread inside
// the pair is `b_g`. A thread loads the raw words of four steps (`..._load`) and decodes
// their scale bytes at once (`..._decode`); each step then takes one byte from a
// register. The decode runs in the loader of the next step (`load_b_raw` / `load_b`),
// ahead of the MMA of the current step. Where the words are loaded decides whether their
// latency is hidden:
//  - W2 (all tiles) and the main loop of W13 tiles of one band load them at the last step
//    of the four before, so that they arrive beside that step's MMA like the codes do;
//  - every other W13 path loads them at the first of their four steps: with two or more
//    bands the MMA is long enough to cover the latency.
// All SWAR sums stay below 0x7F per byte.

// W13 tile (64 + 48 * G bytes): the words of chunk `chunk` of `lane` and the pair
// of row bases (byte 0 gate, byte 1 up).
struct S6PrefillW13Raw {
  uint32_t lo0, lo1, hi, bases;
};

__device__ __forceinline__ S6PrefillW13Raw
s6_prefill_w13_load(const uint32_t* tile, int lane, int chunk) {
  const uint32_t* words =
      tile + kS6W13BaseBytes / 4 + lane + chunk * kS6WordsPerChunk * 32;
  S6PrefillW13Raw raw;
  raw.lo0 = __ldg(words);
  raw.lo1 = __ldg(words + 32);
  raw.hi = __ldg(words + 64);
  raw.bases = __ldg(reinterpret_cast<const uint16_t*>(tile) + lane);
  return raw;
}

// Scale bytes of steps 4c..4c+3 (byte k = step 4c+k) of the gate (is_up 0) or up (1)
// row. Group `2k + b_g` of the chunk belongs to step k: its nibble sits at bit
// 4 * (2k + b_g) (+16 for up) of L0 (k < 2) / L1 (k >= 2), its high bits at bit
// 4k + 2 * b_g (+16).
__device__ __forceinline__ uint32_t s6_prefill_w13_decode(
    const S6PrefillW13Raw& raw, int b_g, int is_up) {
  // Bytes 0..1 = low half of L0, bytes 2..3 = low half of L1 (high halves for up):
  // byte k then holds the nibbles of both b_g of step k.
  const uint32_t nibbles =
      (__byte_perm(raw.lo0, raw.lo1, 0x5410u + 0x2222u * is_up) >> (4 * b_g)) &
      0x0F0F0F0Fu;
  // Step k's two high bits sit at bit 4k; copy each byte twice and keep the field
  // of the even / odd step at bit 4 of its own byte.
  const uint32_t x = raw.hi >> (2 * b_g + 16 * is_up);
  const uint32_t t = __byte_perm(x, x, 0x1100u);
  const uint32_t high = ((t << 4) & 0x00300030u) | (t & 0x30003000u);
  return __byte_perm(raw.bases, 0u, 0x1111u * is_up) + nibbles + high;
}

// W2 tile (32 + 24 * G bytes): a chunk of eight steps is read in two halves of four,
// the word with the nibbles of the half, the word with the high bits of the chunk
// and the row base.
struct S6PrefillW2Raw {
  uint32_t lo, hi;
};

// Half `half` (steps 4 * half .. + 3) of the chunks of `lane`.
__device__ __forceinline__ S6PrefillW2Raw
s6_prefill_w2_load(const uint32_t* tile, int lane, int half) {
  const uint32_t* words = tile + kS6W2BaseBytes / 4 + lane +
                          (half >> 1) * kS6WordsPerChunk * 32;
  S6PrefillW2Raw raw;
  raw.lo = __ldg(words + (half & 1) * 32);
  raw.hi = __ldg(words + 64);
  return raw;
}

// Scale bytes of the four steps of a half (byte k = its step k). Step k of the chunk
// is group A = 2k (b_g 0, low half) or B = 2k+1 (b_g 1, high half): nibble at bit 4k
// of L0 (k < 4) / L1, high bits at bit 2k of H. `second` is 1 for the upper half.
__device__ __forceinline__ uint32_t s6_prefill_w2_decode(const S6PrefillW2Raw& raw,
                                                         uint32_t base, int b_g,
                                                         int second) {
  const uint32_t lo = raw.lo >> (16 * b_g);
  const uint32_t hi = raw.hi >> (16 * b_g + 8 * second);
  // Four steps at stride 4 bits -> one per byte (nibble in the low half of the byte).
  auto spread_nibbles = [](uint32_t x) {
    const uint32_t t = __byte_perm(x, x, 0x1100u);
    return (t & 0x000F000Fu) | ((t >> 4) & 0x0F000F00u);
  };
  // Four steps at stride 2 bits -> one per byte at bit 4: the multiplications copy
  // the even / odd pair to its target bytes, the masks drop every other copy.
  auto spread_high = [](uint32_t x) {
    return (((x & 0x33u) * 0x10010u) & 0x00300030u) |
           (((x & 0xCCu) * 0x400400u) & 0x30003000u);
  };
  return base * 0x01010101u + spread_nibbles(lo) + spread_high(hi);
}

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat

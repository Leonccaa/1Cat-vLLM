// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unified Zero-Spill SM70 Quantization Weight Loaders.
//
// Single canonical device-side dequantization & HMMA884 k=16 tile-MMA library
// shared by BOTH L2 MoE (`kernels/moe/`) and L2 Dense GEMM (`kernels/gemm/`).
//
// Supported canonical tags:
//   - Fp8Qpn8Tag   : FP8 E4M3FN QPN8 + FP16*256 scales (1.016 B/p)
//   - Int8Qpn8Tag  : Signed INT8 QPN8 + FP16*128 scales (W8A16 / GPTQ-Int8 / QPN8)
//   - Nvfp4Qpn2Tag : NVFP4 E2M1 QPN2 + FP8*2^7 overflow-free scales (0.5625 B/p)
//   - Nvfp4Vec4Tag : NVFP4 E2M1 VEC4-interleaved W13/W2 + FP8*2^7 scales (0.5625 B/p)
//   - W4a16Tag     : 4-bit AWQ / GPTQ-Int4 per-group FP16 scale (+ optional zero)
//   - Fp16Bf16Tag  : Native FP16 / BF16 coalesced 16-byte loads (2.0 B/p)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include "sm70_common.cuh"

namespace onecat {
namespace sm70 {
namespace wload {

// ============================================================================
// 0. Unified HMMA884 m8n8k4 Accumulator Primitive (Zero-Spill)
// ============================================================================

__device__ __forceinline__ void mma_m8n8k4_f32(float c[8], uint32_t a0,
                                               uint32_t a1, uint32_t b0,
                                               uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t h2_bits(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ half2 u32_as_h2(uint32_t u) {
  return *reinterpret_cast<const half2*>(&u);
}

// ============================================================================
// 1. Canonical Format Tags
// ============================================================================

struct Fp8Qpn8Tag {};
struct Int8Qpn8Tag {};
struct Nvfp4Qpn2Tag {};
struct Nvfp4Vec4Tag {};
struct W4a16Tag {};
struct Fp16Tag {};
struct Bf16Tag {};

// ============================================================================
// 2. Register-Only Dequant Primitives (8 Weights -> 4 half2s = 1 k=8 slice)
// ============================================================================

// FP8 E4M3FN x8 (QPN8 lane order) -> 4 half2s scaled by 2^-8.
// Exact for all finite normals & subnormals; cancelled by pre-scaled FP16*256.
__device__ __forceinline__ void dequant_fp8_qpn8_x8(uint2 q, half2& b0,
                                                    half2& b1, half2& b2,
                                                    half2& b3) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x3F803F80u;
  const uint32_t p0 = __byte_perm(q.x, q.y, 0x0400u);
  const uint32_t p1 = __byte_perm(q.x, q.y, 0x0501u);
  const uint32_t p2 = __byte_perm(q.x, q.y, 0x0602u);
  const uint32_t p3 = __byte_perm(q.x, q.y, 0x0703u);
  b0 = u32_as_h2(((p0 << 8) & kSign) | ((p0 << 7) & kExpMant));
  b1 = u32_as_h2(((p1 << 8) & kSign) | ((p1 << 7) & kExpMant));
  b2 = u32_as_h2(((p2 << 8) & kSign) | ((p2 << 7) & kExpMant));
  b3 = u32_as_h2(((p3 << 8) & kSign) | ((p3 << 7) & kExpMant));
}

// Signed INT8 (+128 bias) QPN8 x8 -> 4 half2s scaled by 2^-7 (value / 128).
// Cancelled by pre-scaled FP16 group scale = scale * 128.0.
__device__ __forceinline__ void dequant_int8_qpn8_x8(uint2 q, half2& b0,
                                                     half2& b1, half2& b2,
                                                     half2& b3) {
  constexpr uint32_t kMask = 0x00FF00FFu;
  constexpr uint32_t kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const uint32_t p0 = (__byte_perm(q.x, q.y, 0x0400u) & kMask) | kExp8;
  const uint32_t p1 = (__byte_perm(q.x, q.y, 0x0501u) & kMask) | kExp8;
  const uint32_t p2 = (__byte_perm(q.x, q.y, 0x0602u) & kMask) | kExp8;
  const uint32_t p3 = (__byte_perm(q.x, q.y, 0x0703u) & kMask) | kExp8;
  b0 = __hsub2(u32_as_h2(p0), kNine);
  b1 = __hsub2(u32_as_h2(p1), kNine);
  b2 = __hsub2(u32_as_h2(p2), kNine);
  b3 = __hsub2(u32_as_h2(p3), kNine);
}

// NVFP4 E2M1 QPN2 x8 -> 4 half2s scaled by overflow-free `sc7` (fp8 * 2^7).
// Final epilogue multiplies accumulator by `global_scale * 128.0f`.
__device__ __forceinline__ void dequant_nvfp4_qpn2_x8(uint32_t q, half2 sc7,
                                                      half2& b0, half2& b1,
                                                      half2& b2, half2& b3) {
  dequant_e2m1x8_qpn2<true>(q, sc7, b0, b1, b2, b3);
}

// Decode 2 FP8 E4M3FN bytes held one per 16-bit half of `p` (value 0..0x7E in
// bits 0..7 of each half) into duplicated `fp8 * 2^7` half2s (unconditionally
// <= 57344, overflow-free). Kernels that rebuild the bytes themselves (scale
// planes) enter here; the byte-packed raster enters through the function below.
__device__ __forceinline__ void decode_fp8_scale_halves_pow7(uint32_t p,
                                                             half2& out0,
                                                             half2& out1) {
  const uint32_t v = ((p << 8) & 0x80008000u) | ((p << 7) & 0x3F803F80u);
  constexpr uint32_t kPow15 = 0x78007800u;
  const half2 sc = __hmul2(u32_as_h2(v), u32_as_h2(kPow15));
  const uint32_t su = h2_bits(sc);
  out0 = u32_as_h2(__byte_perm(su, 0u, 0x1010u));
  out1 = u32_as_h2(__byte_perm(su, 0u, 0x3232u));
}

// Decode 2 FP8 E4M3FN bytes packed in `s4` (pair_idx 0 -> bytes 0,1; 1 -> 2,3)
// into duplicated `fp8 * 2^7` half2s.
__device__ __forceinline__ void decode_fp8_scale_pair_pow7(uint32_t s4,
                                                           int pair_idx,
                                                           half2& out0,
                                                           half2& out1) {
  const uint32_t p = (pair_idx == 0) ? __byte_perm(s4, 0u, 0x4140u)
                                     : __byte_perm(s4, 0u, 0x4342u);
  decode_fp8_scale_halves_pow7(p, out0, out1);
}

// W4A16 (AWQ / GPTQ-Int4) 8 unsigned 4-bit nibbles packed in QPN2 order
// [k0,k2,k4,k6,k1,k3,k5,k7] -> 4 half2s: (q - zero) * scale.
// Uses exact IEEE FP16 magic-bias conversion (0x6400 = 1024.0) with zero LUT.
__device__ __forceinline__ void dequant_u4_qpn2_x8(uint32_t packed,
                                                   half2 scale_h2,
                                                   half2 neg_zero_scaled_h2,
                                                   half2& b0, half2& b1,
                                                   half2& b2, half2& b3) {
  constexpr uint32_t kLoNib = 0x000F000Fu;
  constexpr uint32_t kBias = 0x64006400u;  // FP16 1024.0 (LSB = 1.0)
  const half2 kNegBias = __float2half2_rn(-1024.0f);
  // Extract 4 pairs of adjacent k: (k0,k1), (k2,k3), (k4,k5), (k6,k7)
  const uint32_t u0 = ((packed & 0x0000000Fu) | ((packed & 0x000F0000u))) | kBias;
  const uint32_t u1 =
      (((packed >> 4) & 0x0000000Fu) | (((packed >> 4) & 0x000F0000u))) | kBias;
  const uint32_t u2 =
      (((packed >> 8) & 0x0000000Fu) | (((packed >> 8) & 0x000F0000u))) | kBias;
  const uint32_t u3 =
      (((packed >> 12) & kLoNib)) | kBias;
  const half2 f0 = __hadd2(u32_as_h2(u0), kNegBias);
  const half2 f1 = __hadd2(u32_as_h2(u1), kNegBias);
  const half2 f2 = __hadd2(u32_as_h2(u2), kNegBias);
  const half2 f3 = __hadd2(u32_as_h2(u3), kNegBias);
  b0 = __hfma2(f0, scale_h2, neg_zero_scaled_h2);
  b1 = __hfma2(f1, scale_h2, neg_zero_scaled_h2);
  b2 = __hfma2(f2, scale_h2, neg_zero_scaled_h2);
  b3 = __hfma2(f3, scale_h2, neg_zero_scaled_h2);
}

// BF16 x8 (packed as 4 uint32_t pairs) -> 4 FP16 half2s in registers (no lmem).
__device__ __forceinline__ void dequant_bf16_x8(uint4 raw_bf16, half2& b0,
                                                half2& b1, half2& b2,
                                                half2& b3) {
  auto cvt2 = [](uint32_t pair) -> half2 {
    const uint32_t f0_u = (pair & 0x0000FFFFu) << 16;
    const uint32_t f1_u = pair & 0xFFFF0000u;
    return __floats2half2_rn(__uint_as_float(f0_u), __uint_as_float(f1_u));
  };
  b0 = cvt2(raw_bf16.x);
  b1 = cvt2(raw_bf16.y);
  b2 = cvt2(raw_bf16.z);
  b3 = cvt2(raw_bf16.w);
}

// ============================================================================
// 3. Unified k=16 HMMA884 Step Helpers (2x k=8 -> 4 m8n8k4 instructions)
// ============================================================================

__device__ __forceinline__ void mma_k16_fp8_qpn8(float c[8], uint4 q16,
                                                 uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_fp8_qpn8_x8(make_uint2(q16.x, q16.y), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_fp8_qpn8_x8(make_uint2(q16.z, q16.w), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_fp8_qpn8_scaled(float c[8], uint4 q16,
                                                        half2 sc2, uint4 a01,
                                                        uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_fp8_qpn8_x8(make_uint2(q16.x, q16.y), b0, b1, b2, b3);
  b0 = __hmul2(b0, sc2);
  b1 = __hmul2(b1, sc2);
  b2 = __hmul2(b2, sc2);
  b3 = __hmul2(b3, sc2);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_fp8_qpn8_x8(make_uint2(q16.z, q16.w), b0, b1, b2, b3);
  b0 = __hmul2(b0, sc2);
  b1 = __hmul2(b1, sc2);
  b2 = __hmul2(b2, sc2);
  b3 = __hmul2(b3, sc2);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_int8_qpn8(float c[8], uint4 q16,
                                                  uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_int8_qpn8_x8(make_uint2(q16.x, q16.y), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_int8_qpn8_x8(make_uint2(q16.z, q16.w), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_nvfp4_qpn2(float c[8], uint32_t qx,
                                                   uint32_t qy, half2 sc7,
                                                   uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_nvfp4_qpn2_x8(qx, sc7, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_nvfp4_qpn2_x8(qy, sc7, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_u4_qpn2(float c[8], uint32_t qx,
                                                uint32_t qy, half2 sc2,
                                                half2 neg_zsc2, uint4 a01,
                                                uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_u4_qpn2_x8(qx, sc2, neg_zsc2, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_u4_qpn2_x8(qy, sc2, neg_zsc2, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_fp16(float c[8], uint4 w01, uint4 w23,
                                             uint4 a01, uint4 a23) {
  mma_m8n8k4_f32(c, a01.x, a01.y, w01.x, w01.y);
  mma_m8n8k4_f32(c, a01.z, a01.w, w01.z, w01.w);
  mma_m8n8k4_f32(c, a23.x, a23.y, w23.x, w23.y);
  mma_m8n8k4_f32(c, a23.z, a23.w, w23.z, w23.w);
}

__device__ __forceinline__ void mma_k16_bf16(float c[8], uint4 w01, uint4 w23,
                                             uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_bf16_x8(w01, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_bf16_x8(w23, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

// ============================================================================
// 4. Unified FP8-QPN8 Warp K-Slice Helpers (2-Group Pipelined block_k==32)
// ============================================================================

__device__ __forceinline__ void fp8_qpn8_acc_fma_scale(MmaAcc8& dst,
                                                       const MmaAcc8& src,
                                                       float sc) {
  dst.v0 = fmaf(src.v0, sc, dst.v0);
  dst.v1 = fmaf(src.v1, sc, dst.v1);
  dst.v2 = fmaf(src.v2, sc, dst.v2);
  dst.v3 = fmaf(src.v3, sc, dst.v3);
  dst.v4 = fmaf(src.v4, sc, dst.v4);
  dst.v5 = fmaf(src.v5, sc, dst.v5);
  dst.v6 = fmaf(src.v6, sc, dst.v6);
  dst.v7 = fmaf(src.v7, sc, dst.v7);
}

template <bool SmemA = false, bool L2CohA = false>
__device__ __forceinline__ uint4 fp8_qpn8_ld_a(const half* p) {
  if constexpr (SmemA) return *reinterpret_cast<const uint4*>(p);
  else if constexpr (L2CohA) return __ldcg(reinterpret_cast<const uint4*>(p));
  else return __ldg(reinterpret_cast<const uint4*>(p));
}

template <bool SmemA = false, bool L2CohA = false, bool UseLdcs = true>
__device__ __forceinline__ MmaAcc8 fp8_qpn8_m8_kslice_v2(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a_ptr, int g_begin, int g_end, int groups_per_kb) {
  MmaAcc8 total;
  total.zero();
  if (g_begin >= g_end) return total;
  auto ld_w = [](const uint4* p) -> uint4 {
    if constexpr (UseLdcs) return __ldcs(p);
    else return __ldg(p);
  };
  if (groups_per_kb == 2 && ((g_begin & 1) == 0) && ((g_end & 1) == 0)) {
    const int kb_beg = g_begin >> 1;
    const int kb_end = g_end >> 1;
    uint4 q0 = ld_w(code_ptr);
    uint4 q1 = ld_w(code_ptr + 32);
    float sc = __ldg(scale_row + kb_beg) * 256.0f;
    code_ptr += 64;
#pragma unroll 1
    for (int kb = kb_beg; kb < kb_end; ++kb) {
      uint4 q0_n{}, q1_n{};
      float sc_n = 0.0f;
      if (kb + 1 < kb_end) {
        q0_n = ld_w(code_ptr);
        q1_n = ld_w(code_ptr + 32);
        sc_n = __ldg(scale_row + kb + 1) * 256.0f;
        code_ptr += 64;
      }
      MmaAcc8 blk;
      blk.zero();
      const uint4 a01 = fp8_qpn8_ld_a<SmemA, L2CohA>(a_ptr);
      const uint4 a23 = fp8_qpn8_ld_a<SmemA, L2CohA>(a_ptr + 8);
      half2 w0, w1, w2, w3;
      dequant_fp8_qpn8_x8(make_uint2(q0.x, q0.y), w0, w1, w2, w3);
      blk.mma(a01.x, a01.y, h2_bits(w0), h2_bits(w1));
      blk.mma(a01.z, a01.w, h2_bits(w2), h2_bits(w3));
      dequant_fp8_qpn8_x8(make_uint2(q0.z, q0.w), w0, w1, w2, w3);
      blk.mma(a23.x, a23.y, h2_bits(w0), h2_bits(w1));
      blk.mma(a23.z, a23.w, h2_bits(w2), h2_bits(w3));
      const uint4 a45 = fp8_qpn8_ld_a<SmemA, L2CohA>(a_ptr + 16);
      const uint4 a67 = fp8_qpn8_ld_a<SmemA, L2CohA>(a_ptr + 24);
      dequant_fp8_qpn8_x8(make_uint2(q1.x, q1.y), w0, w1, w2, w3);
      blk.mma(a45.x, a45.y, h2_bits(w0), h2_bits(w1));
      blk.mma(a45.z, a45.w, h2_bits(w2), h2_bits(w3));
      dequant_fp8_qpn8_x8(make_uint2(q1.z, q1.w), w0, w1, w2, w3);
      blk.mma(a67.x, a67.y, h2_bits(w0), h2_bits(w1));
      blk.mma(a67.z, a67.w, h2_bits(w2), h2_bits(w3));
      fp8_qpn8_acc_fma_scale(total, blk, sc);
      a_ptr += 32;
      q0 = q0_n; q1 = q1_n; sc = sc_n;
    }
    return total;
  }
  MmaAcc8 blk;
  blk.zero();
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;
  uint4 cur_q = ld_w(code_ptr);
  code_ptr += 32;
#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q{};
    if (g + 1 < g_end) { next_q = ld_w(code_ptr); code_ptr += 32; }
    const uint4 a01 = fp8_qpn8_ld_a<SmemA, L2CohA>(a_ptr);
    const uint4 a23 = fp8_qpn8_ld_a<SmemA, L2CohA>(a_ptr + 8);
    half2 w0, w1, w2, w3;
    dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    blk.mma(a01.x, a01.y, h2_bits(w0), h2_bits(w1));
    blk.mma(a01.z, a01.w, h2_bits(w2), h2_bits(w3));
    dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    blk.mma(a23.x, a23.y, h2_bits(w0), h2_bits(w1));
    blk.mma(a23.z, a23.w, h2_bits(w2), h2_bits(w3));
    a_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;
    if (g + 1 == next_kb_g || g + 1 == g_end) {
      fp8_qpn8_acc_fma_scale(total, blk, __ldg(scale_row + cur_kb) * 256.0f);
      blk.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }
  return total;
}

template <bool L2CohA = false>
__device__ __forceinline__ void fp8_qpn8_m16_kslice_v2(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a0_ptr, const half* __restrict__ a1_ptr,
    int g_begin, int g_end, int groups_per_kb, MmaAcc8& t0, MmaAcc8& t1) {
  t0.zero(); t1.zero();
  if (g_begin >= g_end) return;
  auto step_g = [&](const uint4& q, const half* p0, const half* p1,
                    MmaAcc8& b0, MmaAcc8& b1) {
    half2 w0, w1, w2, w3;
    dequant_fp8_qpn8_x8(make_uint2(q.x, q.y), w0, w1, w2, w3);
    const uint32_t u0 = h2_bits(w0), u1 = h2_bits(w1),
                   u2 = h2_bits(w2), u3 = h2_bits(w3);
    const uint4 a00 = fp8_qpn8_ld_a<false, L2CohA>(p0);
    const uint4 a10 = fp8_qpn8_ld_a<false, L2CohA>(p1);
    b0.mma(a00.x, a00.y, u0, u1); b0.mma(a00.z, a00.w, u2, u3);
    b1.mma(a10.x, a10.y, u0, u1); b1.mma(a10.z, a10.w, u2, u3);
    dequant_fp8_qpn8_x8(make_uint2(q.z, q.w), w0, w1, w2, w3);
    const uint32_t v0 = h2_bits(w0), v1 = h2_bits(w1),
                   v2 = h2_bits(w2), v3 = h2_bits(w3);
    const uint4 a01 = fp8_qpn8_ld_a<false, L2CohA>(p0 + 8);
    const uint4 a11 = fp8_qpn8_ld_a<false, L2CohA>(p1 + 8);
    b0.mma(a01.x, a01.y, v0, v1); b0.mma(a01.z, a01.w, v2, v3);
    b1.mma(a11.x, a11.y, v0, v1); b1.mma(a11.z, a11.w, v2, v3);
  };
  if (groups_per_kb == 2 && ((g_begin & 1) == 0) && ((g_end & 1) == 0)) {
    const int kb_beg = g_begin >> 1;
    const int kb_end = g_end >> 1;
    uint4 q0 = __ldcs(code_ptr);
    uint4 q1 = __ldcs(code_ptr + 32);
    float sc = __ldg(scale_row + kb_beg) * 256.0f;
    code_ptr += 64;
#pragma unroll 1
    for (int kb = kb_beg; kb < kb_end; ++kb) {
      uint4 q0_n{}, q1_n{};
      float sc_n = 0.0f;
      if (kb + 1 < kb_end) {
        q0_n = __ldcs(code_ptr);
        q1_n = __ldcs(code_ptr + 32);
        sc_n = __ldg(scale_row + kb + 1) * 256.0f;
        code_ptr += 64;
      }
      MmaAcc8 b0, b1; b0.zero(); b1.zero();
      step_g(q0, a0_ptr, a1_ptr, b0, b1);
      step_g(q1, a0_ptr + 16, a1_ptr + 16, b0, b1);
      fp8_qpn8_acc_fma_scale(t0, b0, sc);
      fp8_qpn8_acc_fma_scale(t1, b1, sc);
      a0_ptr += 32; a1_ptr += 32;
      q0 = q0_n; q1 = q1_n; sc = sc_n;
    }
    return;
  }
  MmaAcc8 b0, b1; b0.zero(); b1.zero();
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;
  uint4 cur_q = __ldcs(code_ptr); code_ptr += 32;
#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q{};
    if (g + 1 < g_end) { next_q = __ldcs(code_ptr); code_ptr += 32; }
    step_g(cur_q, a0_ptr, a1_ptr, b0, b1);
    a0_ptr += 16; a1_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;
    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      fp8_qpn8_acc_fma_scale(t0, b0, sc); fp8_qpn8_acc_fma_scale(t1, b1, sc);
      b0.zero(); b1.zero(); ++cur_kb; next_kb_g += groups_per_kb;
    }
  }
}

}  // namespace wload
}  // namespace sm70
}  // namespace onecat

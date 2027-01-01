// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Asymmetric K8V4 KV codec (arch-neutral, SM70/SM75/SM80/SM86).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero arch-specific PTX.
// Zero local/stack memory: no runtime-indexed local arrays; register
// variables and branchless bit ops only (lmem == 0B).
//
// K: int8_t [blocks,B,Hkv,D] + __half scales [blocks,B,Hkv,D/64] (group-64).
// V: packed uint8_t [blocks,B,Hkv,D/2] (lo=even,hi=odd E2M1) + uint8_t
//    OCP FP8 E4M3FN scales [blocks,B,Hkv,D/16] (group-16).
#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace onecat {
namespace k8v4 {

// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448).
__device__ __forceinline__ uint8_t k8v4_fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) {
    return 0u;
  }
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

// OCP FP8 E4M3FN -> FP16 via exact shift/scale (NaN -> 0).
__device__ __forceinline__ __half k8v4_fp8_e4m3fn_to_half(uint8_t b) {
  if ((b & 0x7Fu) == 0x7Fu) {
    return __ushort_as_half(0u);
  }
  const uint16_t hb = static_cast<uint16_t>(
      ((static_cast<uint32_t>(b) & 0x80u) << 8) |
      ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  return __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00u));
}

// Fast half2 decode of 4 signed int8 K values sharing one FP16 group-64 scale.
__device__ __forceinline__ void k8v4_decode_i8x4_h2(uint32_t word, __half2 sc2,
                                                    uint32_t& out01,
                                                    uint32_t& out23) {
  const uint32_t u = word ^ 0x80808080u;
  const uint32_t b01 = __byte_perm(u, 0x64006400u, 0x5150u);
  const uint32_t b23 = __byte_perm(u, 0x64006400u, 0x5352u);
  const __half2 bias =
      __halves2half2(__ushort_as_half(0x6480u), __ushort_as_half(0x6480u));
  const __half2 h01 =
      __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b01), bias), sc2);
  const __half2 h23 =
      __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b23), bias), sc2);
  out01 = *reinterpret_cast<const uint32_t*>(&h01);
  out23 = *reinterpret_cast<const uint32_t*>(&h23);
}

// Fast half2 decode of 8 packed E2M1 V nibbles (1 uint32_t) sharing one FP8 E4M3FN group-16 scale.
__device__ __forceinline__ void k8v4_decode_e2m1x8_h2(uint32_t raw, __half2 sc2,
                                                      uint2& out_lo,
                                                      uint2& out_hi) {
  const __half2 k2p14 =
      __halves2half2(__ushort_as_half(0x7400u), __ushort_as_half(0x7400u));
  auto pair_h2 = [&](uint32_t b) -> uint32_t {
    const uint32_t bits = ((b & 7u) << 9) | ((b & 8u) << 12) |
                          ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
    const __half2 h = __hmul2(
        __hmul2(*reinterpret_cast<const __half2*>(&bits), k2p14), sc2);
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  out_lo = make_uint2(pair_h2(raw), pair_h2(raw >> 8));
  out_hi = make_uint2(pair_h2(raw >> 16), pair_h2(raw >> 24));
}

// OCP FP8 E4M3FN -> FP32 via exact FP16 shift/scale (as in core_common).
__device__ __forceinline__ float k8v4_fp8_e4m3fn_to_f32(uint8_t b) {
  if ((b & 0x7Fu) == 0x7Fu) {
    return __int_as_float(0x7FC00000);
  }
  const uint16_t hb = static_cast<uint16_t>(
      ((static_cast<uint32_t>(b) & 0x80u) << 8) |
      ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  return __half2float(__hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00u)));
}

// E2M1 nibble -> FP32 by branchless integer/bit manipulation (no LUT).
// Magnitude codes map to {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign at bit 3.
__device__ __forceinline__ float k8v4_e2m1_to_f32(uint32_t nib) {
  const uint32_t c = nib & 0x0Fu;
  const uint32_t sign = (c >> 3) & 1u;
  const uint32_t m = c & 7u;
  if (m == 0u) {
    return __int_as_float(sign << 31);
  }
  const uint32_t exp32 = 127u + ((m >> 1) - 1u);
  const uint32_t mant = ((m & 1u) != 0u && m > 2u) ? (1u << 22) : 0u;
  return __int_as_float((sign << 31) | (exp32 << 23) | mant);
}

// FP32 -> E2M1 nibble, round-to-nearest-even on exact midpoints
// (<=0.25->0, <0.75->1, <=1.25->2, <1.75->3, <=2.5->4, <3.5->5,
//  <=5.0->6, else 7), sign bit at bit 3. Branchless cumulative thresholds.
__device__ __forceinline__ uint32_t k8v4_encode_e2m1_nibble(float x) {
  const float a = fabsf(x);
  uint32_t mag = 0u;
  mag += (a > 0.25f) ? 1u : 0u;
  mag += (a >= 0.75f) ? 1u : 0u;
  mag += (a > 1.25f) ? 1u : 0u;
  mag += (a >= 1.75f) ? 1u : 0u;
  mag += (a > 2.5f) ? 1u : 0u;
  mag += (a >= 3.5f) ? 1u : 0u;
  mag += (a > 5.0f) ? 1u : 0u;
  return ((x < 0.0f) ? 8u : 0u) | mag;
}

__device__ __forceinline__ float k8v4_warp_reduce_max(float val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
  }
  return val;
}

template <int kWarps>
__device__ __forceinline__ float k8v4_block_reduce_max(float val, float* smem) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  val = k8v4_warp_reduce_max(val);
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  float best = -INFINITY;
  if (warp == 0) {
    best = (lane < kWarps) ? smem[lane] : -INFINITY;
    best = k8v4_warp_reduce_max(best);
    if (lane == 0) {
      smem[0] = best;
    }
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float k8v4_load_k_f32(const void* kc, const void* ks,
    int64_t shi, int32_t d, int32_t hd) {
  if (d < 0 || d >= hd) return 0.0f;
  int32_t g = (hd + 63) >> 6; if (g == 0) g = 1;
  return static_cast<float>(static_cast<const int8_t*>(kc)[shi * hd + d]) *
         __half2float(static_cast<const __half*>(ks)[shi * g + (d >> 6)]);
}

__device__ __forceinline__ float k8v4_load_v_f32(const void* vc, const void* vs,
    int64_t shi, int32_t d, int32_t hd) {
  if (d < 0 || d >= hd) return 0.0f;
  int32_t g = (hd + 15) >> 4; if (g == 0) g = 1;
  const uint32_t byte = static_cast<const uint8_t*>(vc)[shi * (hd >> 1) + (d >> 1)];
  return k8v4_e2m1_to_f32((d & 1) ? (byte >> 4) : (byte & 0x0Fu)) *
         k8v4_fp8_e4m3fn_to_f32(static_cast<const uint8_t*>(vs)[shi * g + (d >> 4)]);
}

__device__ __forceinline__ float2 k8v4_load_k2_f32(const void* c, const void* sc,
    int64_t shi, int32_t d, int32_t hd) {
  return make_float2(k8v4_load_k_f32(c, sc, shi, d, hd),
      (d + 1 < hd) ? k8v4_load_k_f32(c, sc, shi, d + 1, hd) : 0.0f);
}

__device__ __forceinline__ float2 k8v4_load_v2_f32(const void* c, const void* sc,
    int64_t shi, int32_t d, int32_t hd) {
  return make_float2(k8v4_load_v_f32(c, sc, shi, d, hd),
      (d + 1 < hd) ? k8v4_load_v_f32(c, sc, shi, d + 1, hd) : 0.0f);
}

__device__ __forceinline__ float4 k8v4_load_k4_f32(const void* c, const void* sc,
    int64_t shi, int32_t d, int32_t hd) {
  const float2 lo = k8v4_load_k2_f32(c, sc, shi, d, hd);
  const float2 hi = (d + 2 < hd) ? k8v4_load_k2_f32(c, sc, shi, d + 2, hd) : make_float2(0.0f, 0.0f);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 k8v4_load_v4_f32(const void* c, const void* sc,
    int64_t shi, int32_t d, int32_t hd) {
  const float2 lo = k8v4_load_v2_f32(c, sc, shi, d, hd);
  const float2 hi = (d + 2 < hd) ? k8v4_load_v2_f32(c, sc, shi, d + 2, hd) : make_float2(0.0f, 0.0f);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Quantize one (slot, kv_head) K/V pair held in smem: K from s_buf
// (already normed/rotated), V from v_src. k_scales/v_scales are void*
// (__half* for K, uint8_t* for V) — never assume float*.
template <int kBlockThreads>
__device__ __forceinline__ void k8v4_write_kv_slot_from_smem(
    float* __restrict__ s_buf, float* __restrict__ s_warp,
    const __half* __restrict__ v_src, void* __restrict__ k_cache,
    void* __restrict__ v_cache, void* __restrict__ k_scales,
    void* __restrict__ v_scales, int32_t slot, int32_t block_size,
    int32_t num_kv_heads, int32_t head_idx, int32_t head_dim, int32_t tid) {
  constexpr int kWarps = kBlockThreads / 32;
  const int32_t block_idx = slot / block_size;
  const int32_t block_off = slot - block_idx * block_size;
  const int64_t slot_head_idx =
      (static_cast<int64_t>(block_idx) * block_size + block_off) *
          num_kv_heads +
      head_idx;
  auto* k_dst = static_cast<int8_t*>(k_cache) + slot_head_idx * head_dim;
  auto* k_sc = static_cast<__half*>(k_scales);
  const int32_t k_groups = (head_dim + 63) >> 6;
  for (int32_t g = 0; g < k_groups; ++g) {
    const int32_t g_begin = g << 6;
    const int32_t g_end = (g_begin + 64 < head_dim) ? (g_begin + 64) : head_dim;
    float amax = 0.0f;
    for (int32_t d = g_begin + tid; d < g_end; d += kBlockThreads) {
      amax = fmaxf(amax, fabsf(s_buf[d]));
    }
    amax = k8v4_block_reduce_max<kWarps>(amax, s_warp);
    const __half s_k =
        __float2half_rn(amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f);
    const float inv =
        (__half2float(s_k) > 0.0f) ? (1.0f / __half2float(s_k)) : 0.0f;
    if (tid == 0 && k_sc != nullptr) {
      k_sc[slot_head_idx * k_groups + g] = s_k;
    }
    for (int32_t d = g_begin + tid; d < g_end; d += kBlockThreads) {
      k_dst[d] = static_cast<int8_t>(
          static_cast<int32_t>(fminf(fmaxf(rintf(s_buf[d] * inv), -127.0f),
                                      127.0f)));
    }
  }
  __syncthreads();
  for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
    s_buf[d] = __half2float(v_src[d]);
  }
  __syncthreads();
  auto* v_dst = static_cast<uint8_t*>(v_cache) + slot_head_idx * (head_dim >> 1);
  auto* v_sc = static_cast<uint8_t*>(v_scales);
  const int32_t v_groups = (head_dim + 15) >> 4;
  for (int32_t g = 0; g < v_groups; ++g) {
    const int32_t g_begin = g << 4;
    const int32_t g_end = (g_begin + 16 < head_dim) ? (g_begin + 16) : head_dim;
    float amax = 0.0f;
    for (int32_t d = g_begin + tid; d < g_end; d += kBlockThreads) {
      amax = fmaxf(amax, fabsf(s_buf[d]));
    }
    amax = k8v4_block_reduce_max<kWarps>(amax, s_warp);
    uint8_t sc_u8 = 0u;
    float inv = 0.0f;
    if (amax != 0.0f) {
      const float raw =
          fminf(448.0f, fmaxf(0x1p-9f, amax * (1.0f / 6.0f)));
      sc_u8 = k8v4_fp32_to_fp8_e4m3fn(raw);
      inv = 1.0f / k8v4_fp8_e4m3fn_to_f32(sc_u8);
    }
    if (tid == 0 && v_sc != nullptr) {
      v_sc[slot_head_idx * v_groups + g] = sc_u8;
    }
    for (int32_t d0 = g_begin + 2 * tid; d0 + 1 < g_end;
         d0 += 2 * kBlockThreads) {
      v_dst[d0 >> 1] = static_cast<uint8_t>(
          k8v4_encode_e2m1_nibble(s_buf[d0] * inv) |
          (k8v4_encode_e2m1_nibble(s_buf[d0 + 1] * inv) << 4));
    }
    if (tid == 0 && ((g_end - g_begin) & 1)) {
      v_dst[(g_end - 1) >> 1] =
          static_cast<uint8_t>(k8v4_encode_e2m1_nibble(s_buf[g_end - 1] * inv));
    }
  }
}

}  // namespace k8v4
}  // namespace onecat

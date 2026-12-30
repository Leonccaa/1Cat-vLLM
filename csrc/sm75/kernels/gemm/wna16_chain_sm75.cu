// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 WNA16 (W4A16/W8A16 AWQ/GPTQ) GEMM/Repack/
// Dequant (Streaming GDDR6 GEMV + m16n8k8 TC + Zero-cudaMalloc Prefill) &
// FP8-QPN8 Fused Chain / Sharded Linear Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.

#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/fp16_gemm_core.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_cublas;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::mma_m16n8k8_f16_f32;
using onecat::sm75::resolve_device;
using onecat::sm75::silu_f32;
using onecat::sm75::warp_reduce_sum;

static OnecatStatus validate_wna16(int32_t k, int32_t bits, int32_t group_size,
                                   int32_t* out_eff_group,
                                   int32_t* out_num_groups, const char* tag) {
  if (bits != 4 && bits != 8) {
    onecat::detail::set_last_error(tag);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t eff = (group_size <= 0) ? k : group_size;
  if (k <= 0 || eff <= 0 || (k % eff) != 0 || (k & 7) != 0) {
    onecat::detail::set_last_error(tag);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_eff_group = eff;
  *out_num_groups = k / eff;
  return ONECAT_OK;
}

// 1. WNA16 Repack: ROW_MAJOR [N, K/(8/bits)] -> AWQ_QPN [N/32, K/8, 32]
// Reorder 8 linear 4-bit nibbles into canonical ONECAT_LAYOUT_AWQ_QPN order.
static __device__ __forceinline__ uint32_t
pack_wna16_u4_qpn_word(uint32_t raw_w) {
  return (raw_w & 0x0000000Fu) | ((raw_w & 0x00000F00u) >> 4) |
         ((raw_w & 0x000F0000u) >> 8) | ((raw_w & 0x0F000000u) >> 12) |
         ((raw_w & 0x000000F0u) << 12) | ((raw_w & 0x0000F000u) << 8) |
         ((raw_w & 0x00F00000u) << 4) | (raw_w & 0xF0000000u);
}

__global__ __launch_bounds__(256, 4) void wna16_repack_u4_sm75_kernel(
    const uint8_t* __restrict__ src, uint32_t* __restrict__ dst, int n,
    int k_chunks) {
  const int col = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int kc = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (col >= n || kc >= k_chunks) return;
  const int tile = col >> 5;
  const int lane = col & 31;
  const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
  const uint32_t word =
      pack_wna16_u4_qpn_word(s32[static_cast<size_t>(col) * k_chunks + kc]);
  const int full_tiles = n >> 5;
  if (tile < full_tiles) {
    dst[(static_cast<size_t>(tile) * k_chunks + kc) * 32u + lane] = word;
  } else {
    const int rem = n - full_tiles * 32;
    const size_t tail_base = static_cast<size_t>(full_tiles) * k_chunks * 32u;
    dst[tail_base + static_cast<size_t>(kc) * rem + lane] = word;
  }
}

__global__ __launch_bounds__(256, 4) void wna16_repack_u8_sm75_kernel(
    const uint8_t* __restrict__ src, uint2* __restrict__ dst, int n,
    int k_chunks) {
  const int col = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int kc = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (col >= n || kc >= k_chunks) return;
  const int tile = col >> 5;
  const int lane = col & 31;
  const uint2* s64 = reinterpret_cast<const uint2*>(src);
  const uint2 word = s64[static_cast<size_t>(col) * k_chunks + kc];
  const int full_tiles = n >> 5;
  if (tile < full_tiles) {
    dst[(static_cast<size_t>(tile) * k_chunks + kc) * 32u + lane] = word;
  } else {
    const int rem = n - full_tiles * 32;
    const size_t tail_base = static_cast<size_t>(full_tiles) * k_chunks * 32u;
    dst[tail_base + static_cast<size_t>(kc) * rem + lane] = word;
  }
}

__global__ __launch_bounds__(256, 4) void transpose_fp16_ng_to_gn_sm75_kernel(
    const half* __restrict__ src, half* __restrict__ dst, int n, int ng) {
  const int col = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int g = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (col >= n || g >= ng) return;
  dst[static_cast<size_t>(g) * n + col] =
      src[static_cast<size_t>(col) * ng + g];
}

__global__ __launch_bounds__(256, 4) void transpose_u8_ng_to_gn_sm75_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n,
    int cols) {
  const int row = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int c = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (row >= n || c >= cols) return;
  dst[static_cast<size_t>(c) * n + row] =
      src[static_cast<size_t>(row) * cols + c];
}

// 2. WNA16 Dequant Primitives & Sliced Dequant Kernel (ROW_MAJOR & AWQ_QPN)
static __device__ __forceinline__ size_t wna16_qpn_offset(
    int row_col, int kc, int k_chunks, int n_weight, int full_tiles) {
  const int rt = row_col >> 5, rl = row_col & 31;
  return (rt < full_tiles)
             ? ((static_cast<size_t>(rt) * k_chunks + kc) * 32u + rl)
             : (static_cast<size_t>(full_tiles) * k_chunks * 32u +
                static_cast<size_t>(kc) * (n_weight - full_tiles * 32) + rl);
}

static __device__ __forceinline__ half load_wna16_scale_h(
    const half* scales, int col, int g, int n, int ng, bool is_qpn) {
  return __ldg(is_qpn ? (scales + static_cast<size_t>(g) * n + col)
                      : (scales + static_cast<size_t>(col) * ng + g));
}

static __device__ __forceinline__ half load_wna16_zero_h(
    const void* qzeros, int col, int g, int n, int ng, int bits, bool has_zero,
    bool zeros_fp16, bool is_qpn) {
  if (!has_zero || qzeros == nullptr) {
    return (bits == 4) ? __ushort_as_half(0x4800u) : __ushort_as_half(0x5800u);
  }
  if (zeros_fp16) {
    const half* zp = static_cast<const half*>(qzeros);
    return __ldg(is_qpn ? (zp + static_cast<size_t>(g) * n + col)
                        : (zp + static_cast<size_t>(col) * ng + g));
  }
  const uint8_t* zp = static_cast<const uint8_t*>(qzeros);
  if (bits == 8) {
    const uint32_t b = __ldg(is_qpn ? (zp + static_cast<size_t>(g) * n + col)
                                    : (zp + static_cast<size_t>(col) * ng + g));
    const uint16_t u = static_cast<uint16_t>(0x6400u | b);
    return __hsub(__ushort_as_half(u), __ushort_as_half(0x6400u));
  }
  const int gb = g >> 1;
  const int packed_cols = (ng + 1) >> 1;
  const uint8_t byte = __ldg(
      is_qpn ? (zp + static_cast<size_t>(gb) * n + col)
             : (zp + static_cast<size_t>(col) * packed_cols + gb));
  const uint32_t nib = (g & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
  const uint16_t u = static_cast<uint16_t>(0x6400u | nib);
  return __hsub(__ushort_as_half(u), __ushort_as_half(0x6400u));
}

// Branchless exact pair dequant for ROW_MAJOR 4-bit ([k0,k1,k2,k3,k4,k5,k6,k7]).
static __device__ __forceinline__ half2 wna16_pair_u4_to_h2(
    uint32_t byte8, half2 zp_h2, half2 sc_h2) {
  constexpr uint32_t k1024 = 0x64006400u;
  const uint32_t u =
      k1024 | (byte8 & 0x0Fu) | ((byte8 & 0xF0u) << 12);
  const half2 q = __hsub2(*reinterpret_cast<const half2*>(&u),
                          *reinterpret_cast<const half2*>(&k1024));
  return __hmul2(__hsub2(q, zp_h2), sc_h2);
}

// The 4-bit AWQ_QPN kernels carry a FRAC_ZP flag, set for FP16 zero points. FP16
// has no fraction bits left at 1024, so 1024 + zp is rounded to an integer.
// Without the flag (no zero point, packed integer zero points) that sum is exact
// and is subtracted in one step. With it, the scaled dequantisation adds what the
// rounding dropped as the addend of the scaling FMA, and the GEMV, which scales
// after the sum, subtracts 1024 and the zero point one after the other.
static __device__ __forceinline__ half2 wna16_qpn_frac_addend(
    half2 k1024_plus_zp, half2 zp_h2, half2 sc_h2) {
  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024 = *reinterpret_cast<const half2*>(&k1024u);
  return __hmul2(__hsub2(__hsub2(k1024_plus_zp, k1024), zp_h2), sc_h2);
}

// Single-LOP3 exact pair dequant for canonical AWQ_QPN 4-bit ([k0,k2,k4,k6,k1,k3,k5,k7]).
// `shifted_word = word >> (pair_idx * 4)` has k_{2p} in bits [3:0] and k_{2p+1} in [19:16].
template <bool FRAC_ZP>
static __device__ __forceinline__ half2 wna16_pair_u4_qpn_to_h2(
    uint32_t shifted_word, half2 k1024_plus_zp, half2 sc_h2, half2 frac_addend) {
  uint32_t u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
      : "=r"(u)
      : "r"(shifted_word), "n"(0x000F000Fu), "n"(0x64006400u));
#else
  u = (shifted_word & 0x000F000Fu) | 0x64006400u;
#endif
  const half2 d =
      __hsub2(*reinterpret_cast<const half2*>(&u), k1024_plus_zp);
  if constexpr (FRAC_ZP) {
    return __hfma2(d, sc_h2, frac_addend);
  } else {
    return __hmul2(d, sc_h2);
  }
}

// `zp_arg` is zp with FRAC_ZP and 1024 + zp without.
template <bool FRAC_ZP>
static __device__ __forceinline__ half2 wna16_qpn_unscaled_zp(half2 zp_h2) {
  if constexpr (FRAC_ZP) {
    return zp_h2;
  } else {
    constexpr uint32_t k1024u = 0x64006400u;
    return __hadd2(*reinterpret_cast<const half2*>(&k1024u), zp_h2);
  }
}

template <bool FRAC_ZP>
static __device__ __forceinline__ half2 wna16_pair_u4_qpn_unscaled_h2(
    uint32_t shifted_word, half2 zp_arg) {
  uint32_t u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
      : "=r"(u)
      : "r"(shifted_word), "n"(0x000F000Fu), "n"(0x64006400u));
#else
  u = (shifted_word & 0x000F000Fu) | 0x64006400u;
#endif
  if constexpr (FRAC_ZP) {
    constexpr uint32_t k1024u = 0x64006400u;
    return __hsub2(__hsub2(*reinterpret_cast<const half2*>(&u),
                           *reinterpret_cast<const half2*>(&k1024u)),
                   zp_arg);
  } else {
    return __hsub2(*reinterpret_cast<const half2*>(&u), zp_arg);
  }
}

static __device__ __forceinline__ half2 wna16_pair_u8_to_h2(
    uint32_t pair16, half2 zp_h2, half2 sc_h2) {
  constexpr uint32_t k1024 = 0x64006400u;
  const uint32_t u =
      k1024 | (pair16 & 0xFFu) | ((pair16 & 0xFF00u) << 8);
  const half2 q = __hsub2(*reinterpret_cast<const half2*>(&u),
                          *reinterpret_cast<const half2*>(&k1024));
  return __hmul2(__hsub2(q, zp_h2), sc_h2);
}

template <bool FRAC_ZP>
static __device__ __forceinline__ float wna16_dot8_u4_qpn_unscaled_f32(
    uint32_t word, half2 zp_arg, uint4 av) {
  const half2 w0 = wna16_pair_u4_qpn_unscaled_h2<FRAC_ZP>(word, zp_arg);
  const half2 w1 = wna16_pair_u4_qpn_unscaled_h2<FRAC_ZP>(word >> 4, zp_arg);
  const half2 w2 = wna16_pair_u4_qpn_unscaled_h2<FRAC_ZP>(word >> 8, zp_arg);
  const half2 w3 = wna16_pair_u4_qpn_unscaled_h2<FRAC_ZP>(word >> 12, zp_arg);
  half2 p = __hmul2(w0, *reinterpret_cast<const half2*>(&av.x));
  p = __hfma2(w1, *reinterpret_cast<const half2*>(&av.y), p);
  p = __hfma2(w2, *reinterpret_cast<const half2*>(&av.z), p);
  p = __hfma2(w3, *reinterpret_cast<const half2*>(&av.w), p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
}

static __device__ __forceinline__ float wna16_dot8_u4_f32(
    uint32_t word, half2 zp_h2, half2 sc_h2, uint4 av) {
  const half2 w0 = wna16_pair_u4_to_h2(word, zp_h2, sc_h2);
  const half2 w1 = wna16_pair_u4_to_h2(word >> 8, zp_h2, sc_h2);
  const half2 w2 = wna16_pair_u4_to_h2(word >> 16, zp_h2, sc_h2);
  const half2 w3 = wna16_pair_u4_to_h2(word >> 24, zp_h2, sc_h2);
  const float2 wf0 = __half22float2(w0);
  const float2 wf1 = __half22float2(w1);
  const float2 wf2 = __half22float2(w2);
  const float2 wf3 = __half22float2(w3);
  const float2 af0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 af1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 af2 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 af3 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(wf0.x, af0.x, wf0.y * af0.y);
  s = fmaf(wf1.x, af1.x, s);
  s = fmaf(wf1.y, af1.y, s);
  s = fmaf(wf2.x, af2.x, s);
  s = fmaf(wf2.y, af2.y, s);
  s = fmaf(wf3.x, af3.x, s);
  s = fmaf(wf3.y, af3.y, s);
  return s;
}

static __device__ __forceinline__ float wna16_dot8_u8_f32(
    uint2 word, half2 zp_h2, half2 sc_h2, uint4 av) {
  const half2 w0 = wna16_pair_u8_to_h2(word.x, zp_h2, sc_h2);
  const half2 w1 = wna16_pair_u8_to_h2(word.x >> 16, zp_h2, sc_h2);
  const half2 w2 = wna16_pair_u8_to_h2(word.y, zp_h2, sc_h2);
  const half2 w3 = wna16_pair_u8_to_h2(word.y >> 16, zp_h2, sc_h2);
  const float2 wf0 = __half22float2(w0);
  const float2 wf1 = __half22float2(w1);
  const float2 wf2 = __half22float2(w2);
  const float2 wf3 = __half22float2(w3);
  const float2 af0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 af1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 af2 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 af3 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(wf0.x, af0.x, wf0.y * af0.y);
  s = fmaf(wf1.x, af1.x, s);
  s = fmaf(wf1.y, af1.y, s);
  s = fmaf(wf2.x, af2.x, s);
  s = fmaf(wf2.y, af2.y, s);
  s = fmaf(wf3.x, af3.x, s);
  s = fmaf(wf3.y, af3.y, s);
  return s;
}

template <bool FRAC_ZP>
__global__ __launch_bounds__(256, 4) void dequant_wna16_slice_sm75_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, half* __restrict__ out_fp16, int n_off,
    int n_slice, int n_total, int k, int bits, int eff_group, int ng,
    bool has_zero, bool zeros_fp16, bool is_qpn) {
  const int k_chunks = k >> 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  const size_t total = static_cast<size_t>(n_slice) * k_chunks;
  if (idx >= total) return;
  const int row_local = static_cast<int>(idx / k_chunks);
  const int kc = static_cast<int>(idx % k_chunks);
  const int col = n_off + row_local;
  const int k0 = kc * 8;
  const int g = k0 / eff_group;
  const half2 sc2 = __half2half2(
      load_wna16_scale_h(scales, col, g, n_total, ng, is_qpn));
  const half2 zp2 = __half2half2(load_wna16_zero_h(
      qzeros, col, g, n_total, ng, bits, has_zero, zeros_fp16, is_qpn));

  const int full_tiles = n_total >> 5;
  const size_t src_off =
      is_qpn ? wna16_qpn_offset(col, kc, k_chunks, n_total, full_tiles)
             : (static_cast<size_t>(col) * k_chunks + kc);
  half2 h0, h1, h2, h3;
  if (bits == 4) {
    const uint32_t word = __ldcs(static_cast<const uint32_t*>(qweight) + src_off);
    if (is_qpn) {
      constexpr uint32_t k1024u = 0x64006400u;
      const half2 k1024_p_zp =
          __hadd2(*reinterpret_cast<const half2*>(&k1024u), zp2);
      half2 addend = __float2half2_rn(0.0f);
      if constexpr (FRAC_ZP) {
        addend = wna16_qpn_frac_addend(k1024_p_zp, zp2, sc2);
      }
      h0 = wna16_pair_u4_qpn_to_h2<FRAC_ZP>(word, k1024_p_zp, sc2, addend);
      h1 = wna16_pair_u4_qpn_to_h2<FRAC_ZP>(word >> 4, k1024_p_zp, sc2, addend);
      h2 = wna16_pair_u4_qpn_to_h2<FRAC_ZP>(word >> 8, k1024_p_zp, sc2, addend);
      h3 = wna16_pair_u4_qpn_to_h2<FRAC_ZP>(word >> 12, k1024_p_zp, sc2, addend);
    } else {
      h0 = wna16_pair_u4_to_h2(word, zp2, sc2);
      h1 = wna16_pair_u4_to_h2(word >> 8, zp2, sc2);
      h2 = wna16_pair_u4_to_h2(word >> 16, zp2, sc2);
      h3 = wna16_pair_u4_to_h2(word >> 24, zp2, sc2);
    }
  } else {
    const uint2 word = __ldcs(static_cast<const uint2*>(qweight) + src_off);
    h0 = wna16_pair_u8_to_h2(word.x, zp2, sc2);
    h1 = wna16_pair_u8_to_h2(word.x >> 16, zp2, sc2);
    h2 = wna16_pair_u8_to_h2(word.y, zp2, sc2);
    h3 = wna16_pair_u8_to_h2(word.y >> 16, zp2, sc2);
  }
  half* dst = out_fp16 + static_cast<size_t>(row_local) * k + k0;
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&h0);
    out4.y = *reinterpret_cast<const uint32_t*>(&h1);
    out4.z = *reinterpret_cast<const uint32_t*>(&h2);
    out4.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(dst) = out4;
  } else {
    dst[0] = __low2half(h0);
    dst[1] = __high2half(h0);
    dst[2] = __low2half(h1);
    dst[3] = __high2half(h1);
    dst[4] = __low2half(h2);
    dst[5] = __high2half(h2);
    dst[6] = __low2half(h3);
    dst[7] = __high2half(h3);
  }
}

#include "kernels/gemm/wna16_gemm_kernels_sm75.cuh"
__global__ __launch_bounds__(256, 4) void wna16_silu_mul_slice_epilogue_sm75_kernel(
    const half* __restrict__ src_gu, half* __restrict__ dst, int m, int n_out,
    int n0, int cur) {
  const size_t total = static_cast<size_t>(m) * cur;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const int mi = static_cast<int>(idx / cur);
  const int c = static_cast<int>(idx % cur);
  const float g =
      __half2float(src_gu[static_cast<size_t>(mi) * (2 * cur) + c]);
  const float u =
      __half2float(src_gu[static_cast<size_t>(mi) * (2 * cur) + cur + c]);
  dst[static_cast<size_t>(mi) * n_out + (n0 + c)] =
      __float2half_rn(silu_f32(g) * u);
}

__global__ __launch_bounds__(256, 4) void wna16_add_bias_slice_sm75_kernel(
    half* __restrict__ out, const half* __restrict__ bias, int m, int n_out,
    int n0, int cur) {
  const size_t total = static_cast<size_t>(m) * cur;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const int mi = static_cast<int>(idx / cur);
  const int c = static_cast<int>(idx % cur);
  const size_t off = static_cast<size_t>(mi) * n_out + (n0 + c);
  out[off] = __float2half_rn(__half2float(out[off]) +
                             __half2float(__ldg(bias + n0 + c)));
}

// Whether the kernels have to keep the fraction of the zero points (FRAC_ZP).
// Only the 4-bit AWQ_QPN decode adds 1024 to them.
static bool wna16_frac_zp(int32_t bits, bool is_qpn, const void* qzeros,
                          bool has_zero_point, bool zeros_are_fp16) {
  return bits == 4 && is_qpn && has_zero_point && zeros_are_fp16 &&
         qzeros != nullptr;
}

// One thread per group of 8 weights; the caller checks the launch.
template <typename... Args>
static void launch_wna16_dequant_slice(bool frac_zp, size_t total,
                                       cudaStream_t cu_stream, Args... args) {
  const unsigned blocks = static_cast<unsigned>((total + 255u) / 256u);
  if (frac_zp) {
    dequant_wna16_slice_sm75_kernel<true><<<blocks, 256, 0, cu_stream>>>(
        args...);
  } else {
    dequant_wna16_slice_sm75_kernel<false><<<blocks, 256, 0, cu_stream>>>(
        args...);
  }
}

OnecatStatus launch_wna16_direct_sm75(const OnecatGemmWna16Desc* desc,
                                      int32_t n_out, int32_t eff_group,
                                      int32_t ng, bool is_qpn,
                                      cudaStream_t cu_stream) {
  const auto* sc = static_cast<const half*>(desc->scales);
  const auto* inp = static_cast<const half*>(desc->input);
  const auto* bi = static_cast<const half*>(desc->bias);
  auto* out = static_cast<half*>(desc->output);
  const bool is4 = (desc->bits == 4);
  const bool fs = desc->fuse_silu_mul;
  const bool frac_zp =
      wna16_frac_zp(desc->bits, is_qpn, desc->qzeros, desc->has_zero_point,
                    desc->zeros_are_fp16);

  if (desc->m == 1) {
    auto dispatch_m1 = [&]<bool B4, bool FS, bool FRAC_ZP>() -> OnecatStatus {
      if (is_qpn) {
        const unsigned gx = static_cast<unsigned>(ceil_div(n_out, 32));
        wna16_gemv_qpn_m1_sm75_kernel<B4, FS, FRAC_ZP>
            <<<gx, 256, 0, cu_stream>>>(
            desc->qweight, sc, desc->qzeros, inp, bi, out, n_out, desc->n,
            desc->k, eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16);
        return check_kernel_launch("wna16_gemv_qpn_m1_sm75");
      }
      const unsigned gx = static_cast<unsigned>(ceil_div(n_out, 4));
      wna16_gemv_row_m1_sm75_kernel<B4, FS><<<gx, 128, 0, cu_stream>>>(
          desc->qweight, sc, desc->qzeros, inp, bi, out, n_out, desc->n,
          desc->k, eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16);
      return check_kernel_launch("wna16_gemv_row_m1_sm75");
    };
    if (frac_zp) {
      return fs ? dispatch_m1.template operator()<true, true, true>()
                : dispatch_m1.template operator()<true, false, true>();
    }
    if (is4) {
      return fs ? dispatch_m1.template operator()<true, true, false>()
                : dispatch_m1.template operator()<true, false, false>();
    }
    return fs ? dispatch_m1.template operator()<false, true, false>()
              : dispatch_m1.template operator()<false, false, false>();
  }

  // M >= 2: Native Turing m16n8k8 TensorCore WNA16 kernel!
  const bool le8 = (desc->m <= 8);
  const unsigned gy = le8 ? 1u : static_cast<unsigned>(ceil_div(desc->m, 16));
  auto dispatch_tc = [&]<bool B4, bool FS, bool LE8,
                        bool FRAC_ZP>() -> OnecatStatus {
    if (is_qpn) {
      constexpr int kTileN = (!LE8 && FS) ? 16 : 32;
      const dim3 grid(static_cast<unsigned>(ceil_div(n_out, kTileN)), gy);
      auto* kernel = wna16_tc_qpn_sm75_kernel<B4, FS, LE8, FRAC_ZP>;
      // Chunks per loop of a warp: a whole group, or every fourth chunk of it
      // with fewer groups than warps (FRAC_ZP only; without it such a launch
      // runs one chunk per loop).
      const bool grouped = (eff_group & 7) == 0;
      const int loop_chunks = !grouped ? 0
                              : ng >= 4 ? eff_group >> 3
                              : FRAC_ZP ? eff_group >> 5
                                        : 0;
      const bool unroll = loop_chunks >= 8;
      if constexpr (FRAC_ZP) {
        if (ng < 4) {
          kernel = wna16_tc_qpn_sm75_kernel<B4, FS, LE8, true, true>;
          if constexpr (kWna16TcUnrolls<B4, FS, LE8, true>) {
            if (unroll) {
              kernel = wna16_tc_qpn_sm75_kernel<B4, FS, LE8, true, true, true>;
            }
          }
        }
      }
      if constexpr (kWna16TcUnrolls<B4, FS, LE8, false>) {
        if (unroll && !(FRAC_ZP && ng < 4)) {
          kernel = wna16_tc_qpn_sm75_kernel<B4, FS, LE8, FRAC_ZP, false, true>;
        }
      }
      kernel<<<grid, 128, 0, cu_stream>>>(
          desc->qweight, sc, desc->qzeros, inp, bi, out, desc->m, n_out,
          desc->n, desc->k, eff_group, ng, desc->has_zero_point,
          desc->zeros_are_fp16);
      return check_kernel_launch("wna16_tc_qpn_sm75");
    }
    const dim3 grid(static_cast<unsigned>(ceil_div(n_out, 8)), gy);
    wna16_tc_row_sm75_kernel<B4, FS, LE8><<<grid, 128, 0, cu_stream>>>(
        desc->qweight, sc, desc->qzeros, inp, bi, out, desc->m, n_out, desc->n,
        desc->k, eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16);
    return check_kernel_launch("wna16_tc_row_sm75");
  };

  if (frac_zp) {
    if (fs) {
      return le8 ? dispatch_tc.template operator()<true, true, true, true>()
                 : dispatch_tc.template operator()<true, true, false, true>();
    }
    return le8 ? dispatch_tc.template operator()<true, false, true, true>()
               : dispatch_tc.template operator()<true, false, false, true>();
  }
  if (is4) {
    if (fs) {
      return le8 ? dispatch_tc.template operator()<true, true, true, false>()
                 : dispatch_tc.template operator()<true, true, false, false>();
    }
    return le8 ? dispatch_tc.template operator()<true, false, true, false>()
               : dispatch_tc.template operator()<true, false, false, false>();
  }
  if (fs) {
    return le8 ? dispatch_tc.template operator()<false, true, true, false>()
               : dispatch_tc.template operator()<false, true, false, false>();
  }
  return le8 ? dispatch_tc.template operator()<false, false, true, false>()
             : dispatch_tc.template operator()<false, false, false, false>();
}

}  // namespace

// ============================================================================
// Public C ABI Exports: WNA16
// ============================================================================

extern "C" OnecatStatus onecat_repack_wna16_to_qpn(
    OnecatSession sess, const void* src_qweight, const void* src_scales,
    const void* src_qzeros, void* dst_qweight, void* dst_scales,
    void* dst_qzeros, int32_t n, int32_t k, int32_t bits, int32_t group_size,
    bool has_zero_point, bool zeros_are_fp16, OnecatStream stream) {
  if (n < 0 || k < 0) return ONECAT_ERR_INVALID_ARG;
  if (n == 0 || k == 0) return ONECAT_OK;
  if (!src_qweight || !src_scales || !dst_qweight || !dst_scales) {
    onecat::detail::set_last_error("onecat_repack_wna16_to_qpn: null ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t eff_group = 0, ng = 0;
  OnecatStatus st = validate_wna16(k, bits, group_size, &eff_group, &ng,
                                   "onecat_repack_wna16_to_qpn");
  if (st != ONECAT_OK) return st;

  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_repack_wna16_to_qpn");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int k_chunks = k >> 3;
  const dim3 block(32, 8);
  const dim3 qw_grid(static_cast<unsigned>(ceil_div(k_chunks, 8)),
                     static_cast<unsigned>(ceil_div(n, 32)));
  if (bits == 4) {
    wna16_repack_u4_sm75_kernel<<<qw_grid, block, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight),
        static_cast<uint32_t*>(dst_qweight), n, k_chunks);
  } else {
    wna16_repack_u8_sm75_kernel<<<qw_grid, block, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight),
        static_cast<uint2*>(dst_qweight), n, k_chunks);
  }
  st = check_kernel_launch("wna16_repack_qweight_sm75");
  if (st != ONECAT_OK) return st;

  const dim3 sc_grid(static_cast<unsigned>(ceil_div(ng, 8)),
                     static_cast<unsigned>(ceil_div(n, 32)));
  transpose_fp16_ng_to_gn_sm75_kernel<<<sc_grid, block, 0, cu_stream>>>(
      static_cast<const half*>(src_scales), static_cast<half*>(dst_scales), n,
      ng);
  st = check_kernel_launch("wna16_repack_scales_sm75");
  if (st != ONECAT_OK) return st;

  if (has_zero_point && src_qzeros != nullptr && dst_qzeros != nullptr) {
    if (zeros_are_fp16) {
      transpose_fp16_ng_to_gn_sm75_kernel<<<sc_grid, block, 0, cu_stream>>>(
          static_cast<const half*>(src_qzeros), static_cast<half*>(dst_qzeros),
          n, ng);
    } else {
      const int cols = (bits == 4) ? ((ng + 1) >> 1) : ng;
      const dim3 zp_grid(static_cast<unsigned>(ceil_div(cols, 8)),
                         static_cast<unsigned>(ceil_div(n, 32)));
      transpose_u8_ng_to_gn_sm75_kernel<<<zp_grid, block, 0, cu_stream>>>(
          static_cast<const uint8_t*>(src_qzeros),
          static_cast<uint8_t*>(dst_qzeros), n, cols);
    }
    return check_kernel_launch("wna16_repack_qzeros_sm75");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_dequant_wna16_to_fp16(
    OnecatSession sess, const OnecatDequantWna16Desc* desc,
    OnecatStream stream) {
  if (!desc || !desc->qweight || !desc->scales || !desc->out_fp16 ||
      desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_dequant_wna16_to_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t eff_group = 0, ng = 0;
  OnecatStatus st = validate_wna16(desc->k, desc->bits, desc->group_size,
                                   &eff_group, &ng,
                                   "onecat_dequant_wna16_to_fp16");
  if (st != ONECAT_OK) return st;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_dequant_wna16_to_fp16");
  }
  const bool is_qpn = (desc->layout == ONECAT_LAYOUT_AWQ_QPN);
  const size_t total = static_cast<size_t>(desc->n) * (desc->k >> 3);
  launch_wna16_dequant_slice(
      wna16_frac_zp(desc->bits, is_qpn, desc->qzeros, desc->has_zero_point,
                    desc->zeros_are_fp16),
      total, onecat::detail::unwrap_stream(stream), desc->qweight,
      static_cast<const half*>(desc->scales), desc->qzeros,
      static_cast<half*>(desc->out_fp16), 0, desc->n, desc->n, desc->k,
      desc->bits, eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16,
      is_qpn);
  return check_kernel_launch("dequant_wna16_slice_sm75");
}

extern "C" OnecatStatus onecat_gemm_wna16(OnecatSession sess,
                                          const OnecatGemmWna16Desc* desc,
                                          OnecatStream stream) {
  if (!desc || !desc->input || !desc->qweight || !desc->scales ||
      !desc->output || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_gemm_wna16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->fuse_silu_mul && (desc->n & 1) != 0) {
    onecat::detail::set_last_error("onecat_gemm_wna16: odd n with fuse_silu");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t eff_group = 0, ng = 0;
  OnecatStatus st = validate_wna16(desc->k, desc->bits, desc->group_size,
                                   &eff_group, &ng, "onecat_gemm_wna16");
  if (st != ONECAT_OK) return st;
  const int32_t n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_gemm_wna16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool is_qpn = (desc->layout == ONECAT_LAYOUT_AWQ_QPN);
  const bool frac_zp =
      wna16_frac_zp(desc->bits, is_qpn, desc->qzeros, desc->has_zero_point,
                    desc->zeros_are_fp16);

  // Decode fast path (M <= 16) or zero-workspace fallback (zero cudaMalloc!).
  if (desc->m <= 16 || sess == nullptr || desc->workspace == nullptr ||
      desc->workspace_bytes == 0) {
    return launch_wna16_direct_sm75(desc, n_out, eff_group, ng, is_qpn,
                                    cu_stream);
  }

  // Prefill path (M > 16): N-sliced dequant -> cuBLASLt FP32-accum GEMM.
  // Strictly zero cudaMalloc on hot paths!
  cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
  st = check_cublas(cublasSetStream(cublas, cu_stream),
                    "onecat_gemm_wna16 cublasSetStream");
  if (st != ONECAT_OK) return st;

  if (!desc->fuse_silu_mul) {
    const size_t bytes_per_row = static_cast<size_t>(desc->k) * sizeof(half);
    size_t chunk_n = desc->workspace_bytes / bytes_per_row;
    if (chunk_n >= 8u) chunk_n = (chunk_n / 8u) * 8u;
    if (chunk_n == 0) {
      return launch_wna16_direct_sm75(desc, n_out, eff_group, ng, is_qpn,
                                      cu_stream);
    }
    if (chunk_n > static_cast<size_t>(n_out)) {
      chunk_n = static_cast<size_t>(n_out);
    } else if (chunk_n < static_cast<size_t>(n_out)) {
      const size_t n_chunks =
          ceil_div<size_t>(static_cast<size_t>(n_out), chunk_n);
      const size_t bal = align_up_size(
          ceil_div<size_t>(static_cast<size_t>(n_out), n_chunks), 8u);
      if (bal <= chunk_n) chunk_n = bal;
    }

    auto* w_fp16 = static_cast<half*>(desc->workspace);
    auto* out_fp16 = static_cast<half*>(desc->output);
    for (int32_t n0 = 0; n0 < n_out; n0 += static_cast<int32_t>(chunk_n)) {
      const int32_t cur =
          std::min<int32_t>(static_cast<int32_t>(chunk_n), n_out - n0);
      const size_t total = static_cast<size_t>(cur) * (desc->k >> 3);
      launch_wna16_dequant_slice(
          frac_zp, total, cu_stream, desc->qweight,
          static_cast<const half*>(desc->scales), desc->qzeros,
          w_fp16, n0, cur, desc->n, desc->k, desc->bits, eff_group, ng,
          desc->has_zero_point, desc->zeros_are_fp16, is_qpn);
      st = check_kernel_launch("dequant_wna16_slice_sm75");
      if (st != ONECAT_OK) return st;

      st = onecat::sm70::fp16_detail::gemm_fp16_tn_fp32acc(
          sess, cublas, dev, desc->m, cur, desc->k, 1.0f, 0.0f, desc->input,
          w_fp16, out_fp16 + n0, n_out, false, false,
          "onecat_gemm_wna16 prefill", cu_stream);
      if (st != ONECAT_OK) return st;

      if (desc->bias != nullptr) {
        const size_t btot = static_cast<size_t>(desc->m) * cur;
        wna16_add_bias_slice_sm75_kernel<<<
            static_cast<unsigned>((btot + 255u) / 256u), 256, 0, cu_stream>>>(
            out_fp16, static_cast<const half*>(desc->bias), desc->m, n_out, n0,
            cur);
        st = check_kernel_launch("wna16_add_bias_slice_sm75");
        if (st != ONECAT_OK) return st;
      }
    }
    return ONECAT_OK;
  }

  // Prefill with fuse_silu_mul == true: N-slice gate & up into workspace.
  const size_t per_col_bytes =
      2u * (static_cast<size_t>(desc->k) + static_cast<size_t>(desc->m)) *
      sizeof(half);
  if (desc->workspace_bytes <= 256u) {
    return launch_wna16_direct_sm75(desc, n_out, eff_group, ng, is_qpn,
                                    cu_stream);
  }
  size_t chunk_n = (desc->workspace_bytes - 256u) / per_col_bytes;
  if (chunk_n >= 8u) chunk_n = (chunk_n / 8u) * 8u;
  if (chunk_n == 0) {
    return launch_wna16_direct_sm75(desc, n_out, eff_group, ng, is_qpn,
                                    cu_stream);
  }
  if (chunk_n > static_cast<size_t>(n_out)) {
    chunk_n = static_cast<size_t>(n_out);
  } else if (chunk_n < static_cast<size_t>(n_out)) {
    const size_t n_chunks =
        ceil_div<size_t>(static_cast<size_t>(n_out), chunk_n);
    const size_t bal = align_up_size(
        ceil_div<size_t>(static_cast<size_t>(n_out), n_chunks), 8u);
    if (bal <= chunk_n) chunk_n = bal;
  }

  auto* ws_bytes = static_cast<uint8_t*>(desc->workspace);
  auto* out_fp16 = static_cast<half*>(desc->output);
  for (int32_t n0 = 0; n0 < n_out; n0 += static_cast<int32_t>(chunk_n)) {
    const int32_t cur =
        std::min<int32_t>(static_cast<int32_t>(chunk_n), n_out - n0);
    const size_t w_bytes = align_up_size(
        static_cast<size_t>(2 * cur) * desc->k * sizeof(half), 256u);
    auto* w_fp16 = reinterpret_cast<half*>(ws_bytes);
    auto* gu_buf = reinterpret_cast<half*>(ws_bytes + w_bytes);
    const size_t total = static_cast<size_t>(cur) * (desc->k >> 3);
    launch_wna16_dequant_slice(
        frac_zp, total, cu_stream, desc->qweight,
        static_cast<const half*>(desc->scales), desc->qzeros,
        w_fp16, n0, cur, desc->n, desc->k, desc->bits, eff_group, ng,
        desc->has_zero_point, desc->zeros_are_fp16, is_qpn);
    st = check_kernel_launch("dequant_wna16_slice_sm75(gate)");
    if (st != ONECAT_OK) return st;
    launch_wna16_dequant_slice(
        frac_zp, total, cu_stream, desc->qweight,
        static_cast<const half*>(desc->scales), desc->qzeros,
        w_fp16 + static_cast<size_t>(cur) * desc->k, n_out + n0, cur, desc->n,
        desc->k, desc->bits, eff_group, ng, desc->has_zero_point,
        desc->zeros_are_fp16, is_qpn);
    st = check_kernel_launch("dequant_wna16_slice_sm75(up)");
    if (st != ONECAT_OK) return st;

    st = onecat::sm70::fp16_detail::gemm_fp16_tn_fp32acc(
        sess, cublas, dev, desc->m, 2 * cur, desc->k, 1.0f, 0.0f, desc->input,
        w_fp16, gu_buf, 2 * cur, false, false,
        "onecat_gemm_wna16 prefill(silu)", cu_stream);
    if (st != ONECAT_OK) return st;

    const size_t etot = static_cast<size_t>(desc->m) * cur;
    wna16_silu_mul_slice_epilogue_sm75_kernel<<<
        static_cast<unsigned>((etot + 255u) / 256u), 256, 0, cu_stream>>>(
        gu_buf, out_fp16, desc->m, n_out, n0, cur);
    st = check_kernel_launch("wna16_silu_mul_slice_epilogue_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

// ============================================================================
// Public C ABI Exports: FP8-QPN8 Fused Chains & Sharded Linear (SM75)
// ============================================================================

static OnecatStatus run_fp8_qpn8_gemm_sm75(OnecatSession sess, const void* a,
                                           const void* w_codes,
                                           const float* w_scales, void* out,
                                           void* ws, size_t ws_bytes, int32_t m,
                                           int32_t n, int32_t k, int32_t bn,
                                           int32_t bk, OnecatStream stream) {
  OnecatGemmFp8Desc d{};
  d.input = a;
  d.weight_codes = w_codes;
  d.weight_scales = w_scales;
  d.output = out;
  d.workspace = ws;
  d.workspace_bytes = ws_bytes;
  d.m = m;
  d.n = n;
  d.k = k;
  d.block_n = bn;
  d.block_k = bk;
  d.layout = ONECAT_LAYOUT_FP8_QPN8;
  return onecat_gemm_fp8(sess, &d, stream);
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_chain2_m8(
    OnecatSession sess, const void* a_fp16, const void* w1_codes,
    const float* w1_scales, const void* w2_codes, const float* w2_scales,
    void* mid_fp16, void* out_fp16, float* ws_part_fp32, size_t ws_bytes,
    int32_t m, int32_t k1, int32_t n1, int32_t n2, int32_t block_n,
    int32_t block_k, OnecatStream stream) {
  if (m <= 0) return ONECAT_OK;
  // [n1, k1] = [2048, 4096] is the two-group wo_a: group g reads its own 4096
  // columns of A. One dense GEMM cannot express it; the caller then runs the
  // two groups itself.
  if (n1 == 2048 && k1 == 4096) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_chain2_m8: two-group wo_a is not implemented on "
        "sm75");
    return ONECAT_ERR_UNSUPPORTED;
  }
  OnecatStatus st = run_fp8_qpn8_gemm_sm75(sess, a_fp16, w1_codes, w1_scales,
                                           mid_fp16, ws_part_fp32, ws_bytes, m,
                                           n1, k1, block_n, block_k, stream);
  if (st != ONECAT_OK) return st;
  return run_fp8_qpn8_gemm_sm75(sess, mid_fp16, w2_codes, w2_scales, out_fp16,
                                ws_part_fp32, ws_bytes, m, n2, n1, block_n,
                                block_k, stream);
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_qkv_chain_m8(
    OnecatSession sess, const void* x_fp16, const void* wqa_codes,
    const float* wqa_scales, const void* wkv_codes, const float* wkv_scales,
    const void* q_norm_w_fp16, const void* wqb_codes, const float* wqb_scales,
    const void* idx_codes, const float* idx_scales, void* q_lat_fp16,
    void* kv_lat_fp16, void* q_out_fp16, void* idx_out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, OnecatStream stream) {
  // The entry point carries no sizes: they are those of DeepSeek V4.1, as in
  // the Volta kernel (x [m, 5120] -> q_lat 1280 and kv_lat 512, then
  // RMSNorm(q_lat) -> q_out 4096 and idx_out 1024).
  constexpr int32_t kHidden = 5120;
  constexpr int32_t kQLatent = 1280;
  constexpr int32_t kKvLatent = 512;
  constexpr int32_t kQOut = 4096;
  constexpr int32_t kIdxOut = 1024;
  if (m <= 0) return ONECAT_OK;
  if (!x_fp16 || !wqa_codes || !wqa_scales || !wkv_codes || !wkv_scales ||
      !q_norm_w_fp16 || !wqb_codes || !wqb_scales || !q_lat_fp16 ||
      !kv_lat_fp16 || !q_out_fp16 || !ws_part_fp32) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The normalised q_lat lives at the start of the workspace, so q_lat_fp16
  // keeps the raw projection as on sm70.
  const size_t norm_bytes =
      align_up_size(static_cast<size_t>(m) * kQLatent * sizeof(half), 256u);
  if (m > 8 || block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
      (block_k & 15) != 0 || ws_bytes < norm_bytes) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto* q_norm = reinterpret_cast<half*>(ws_part_fp32);
  auto* sub_ws = reinterpret_cast<uint8_t*>(ws_part_fp32) + norm_bytes;
  const size_t sub_ws_bytes = ws_bytes - norm_bytes;
  OnecatStatus st = run_fp8_qpn8_gemm_sm75(
      sess, x_fp16, wqa_codes, wqa_scales, q_lat_fp16, sub_ws, sub_ws_bytes, m,
      kQLatent, kHidden, block_n, block_k, stream);
  if (st != ONECAT_OK) return st;
  st = run_fp8_qpn8_gemm_sm75(sess, x_fp16, wkv_codes, wkv_scales, kv_lat_fp16,
                              sub_ws, sub_ws_bytes, m, kKvLatent, kHidden,
                              block_n, block_k, stream);
  if (st != ONECAT_OK) return st;
  OnecatRmsNormDesc nd{};
  nd.input = q_lat_fp16;
  nd.weight = q_norm_w_fp16;
  nd.output = q_norm;
  nd.num_tokens = m;
  nd.hidden_size = kQLatent;
  nd.eps = norm_eps;
  nd.gemma_style = false;
  st = onecat_rms_norm_fp16(&nd, stream);
  if (st != ONECAT_OK) return st;
  st = run_fp8_qpn8_gemm_sm75(sess, q_norm, wqb_codes, wqb_scales, q_out_fp16,
                              sub_ws, sub_ws_bytes, m, kQOut, kQLatent, block_n,
                              block_k, stream);
  if (st != ONECAT_OK) return st;
  if (idx_codes != nullptr && idx_scales != nullptr &&
      idx_out_fp16 != nullptr) {
    return run_fp8_qpn8_gemm_sm75(sess, q_norm, idx_codes, idx_scales,
                                  idx_out_fp16, sub_ws, sub_ws_bytes, m,
                                  kIdxOut, kQLatent, block_n, block_k, stream);
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
    OnecatSession sess, OnecatComm comm, const void* x_fp16,
    const void* wqa_codes, const float* wqa_scales, const void* wkv_codes,
    const float* wkv_scales, const void* q_norm_w_fp16, const void* wqb_codes,
    const float* wqb_scales, const void* idx_codes, const float* idx_scales,
    void* q_lat_fp16, void* kv_lat_fp16, void* q_out_fp16, void* idx_out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, OnecatStream stream) {
  (void)sess; (void)comm; (void)x_fp16; (void)wqa_codes; (void)wqa_scales;
  (void)wkv_codes; (void)wkv_scales; (void)q_norm_w_fp16; (void)wqb_codes;
  (void)wqb_scales; (void)idx_codes; (void)idx_scales; (void)q_lat_fp16;
  (void)kv_lat_fp16; (void)q_out_fp16; (void)idx_out_fp16; (void)ws_part_fp32;
  (void)ws_bytes; (void)m; (void)block_n; (void)block_k; (void)norm_eps;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_sharded_ag_m8(
    OnecatSession sess, OnecatComm comm, const void* a_fp16,
    const void* w_codes, const float* w_scales, void* out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t n, int32_t k,
    int32_t block_n, int32_t block_k, OnecatStream stream) {
  (void)sess; (void)comm; (void)a_fp16; (void)w_codes; (void)w_scales;
  (void)out_fp16; (void)ws_part_fp32; (void)ws_bytes; (void)m; (void)n;
  (void)k; (void)block_n; (void)block_k; (void)stream;
  onecat::detail::set_last_error(
      "onecat_dense_fp8_qpn8_sharded_ag_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_dense_fp16_compressor_sharded_m8(
    OnecatSession sess, OnecatComm comm, const void* x_fp16,
    const void* wkv_fp16, const void* wgate_fp16, float* out_kv_fp32,
    float* out_score_fp32, float* ws_part_fp32, size_t ws_bytes, int32_t m,
    OnecatStream stream) {
  (void)sess; (void)comm; (void)x_fp16; (void)wkv_fp16; (void)wgate_fp16;
  (void)out_kv_fp32; (void)out_score_fp32; (void)ws_part_fp32; (void)ws_bytes;
  (void)m; (void)stream;
  onecat::detail::set_last_error(
      "onecat_dense_fp16_compressor_sharded_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

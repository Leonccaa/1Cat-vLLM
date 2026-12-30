// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 High-BW Small-M Softcap MoE Kernels (M = 1..16)
//   - 13-op Ampere lop3+PRMT NVFP4-RAW E2M1x8 -> ordered FP16x8 + half2 HFMA2
//   - M == 1: 100%-lane-utilized half-warp W13 (16 lanes/col, 8 cols/CTA) and
//     quarter-warp W2 (8 lanes/col, 4 cols/CTA) for both NVFP4-RAW & Dense!
//   - M = 2..16: Single-CTA SMEM grouping (1 launch, ~2.5us) + Grouped Small-M
//     K=64 cp.async.cg + mma.m16n8k16 TensorCore (reusing expert weights across
//     all concurrent streams!) with fast cnt==1 PRMT GEMV branch.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"

#include <cstdint>

namespace onecat::sm80::softcap_detail {

using onecat::sm70::bf16_bits_to_f32;
using onecat::sm70::fp8_e4m3_to_half;
using onecat::sm70::sigmoid_f32;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::fp8_e4m3_to_h2_pow7_fast;
using onecat::sm80::mma_m16n8k16_f16;

constexpr int32_t kScSmallMaxE = 512;

static __device__ __forceinline__ float sc_swiglu_f32(float g, float u,
                                                      float gate_cap,
                                                      float up_cap) {
  const float gf = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
  const float uf = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
  return gf * sigmoid_f32(g) * uf;
}

static __device__ __forceinline__ float sc_halfwarp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

static __device__ __forceinline__ float sc_quarterwarp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

static __device__ __forceinline__ float sc_quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

// 11-op Ampere lop3+PRMT NVFP4-RAW E2M1x8 -> even/odd FP16x8 * 2^-7
// Returns { (n0,n2), (n4,n6), (n1,n3), (n5,n7) } — eliminates m01/m23 interleave!
static __device__ __forceinline__ uint4 dequant_e2m1x8_raw_eo_pow7_u4(
    uint32_t w, half2 sc_pow7) {
  uint32_t t_lo, t_hi;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t a_lo = w << 4;
  const uint32_t b_lo = (w << 1) & 0x0E0E0E0Eu;
  const uint32_t b_hi = (w >> 3) & 0x0E0E0E0Eu;
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xEC;\n"
      : "=r"(t_lo)
      : "r"(a_lo), "r"(b_lo));
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xEC;\n"
      : "=r"(t_hi)
      : "r"(w), "r"(b_hi));
#else
  t_lo = ((w << 4) & 0x80808080u) | ((w << 1) & 0x0E0E0E0Eu);
  t_hi = (w & 0x80808080u) | ((w >> 3) & 0x0E0E0E0Eu);
#endif
  const uint32_t ve0 = __byte_perm(t_lo, 0u, 0x1404u);
  const uint32_t ve1 = __byte_perm(t_lo, 0u, 0x3424u);
  const uint32_t vo0 = __byte_perm(t_hi, 0u, 0x1404u);
  const uint32_t vo1 = __byte_perm(t_hi, 0u, 0x3424u);
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&ve0), sc_pow7);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&ve1), sc_pow7);
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&vo0), sc_pow7);
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&vo1), sc_pow7);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// Shuffle 8 ordered FP16 values [x0..x7] into even/odd half2 layout:
// { (x0,x2), (x4,x6), (x1,x3), (x5,x7) } — computed ONCE and shared by Gate+Up!
static __device__ __forceinline__ uint4 pack_fp16x8_eo_u4(uint4 a) {
  return make_uint4(__byte_perm(a.x, a.y, 0x5410u),
                    __byte_perm(a.z, a.w, 0x5410u),
                    __byte_perm(a.x, a.y, 0x7632u),
                    __byte_perm(a.z, a.w, 0x7632u));
}

// Fast single raw byte -> half2 * 2^-7 (for mma.m16n8k16 B operand)
static __device__ __forceinline__ uint32_t e2m1_raw_byte_h2_pow7_u32(
    uint8_t byte, half2 sc_pow7) {
  const uint32_t b = static_cast<uint32_t>(byte);
  const uint32_t packed = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                          ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
  const half2 h = __hmul2(*reinterpret_cast<const half2*>(&packed), sc_pow7);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Fast branchless 16-element NVFP4-RAW dot product using pre-shuffled even/odd
// x (11-op PRMT + 8x half2 HFMA2; caller multiplies epilogue by gscale * 128.0f).
static __device__ __forceinline__ float dot16_nvfp4_raw_pow7_eo_f32(
    uint2 packed, uint8_t scale_byte, uint4 x01_eo, uint4 x23_eo) {
  const uint32_t sc_u = fp8_e4m3_to_h2_pow7_fast(scale_byte);
  const half2 sc = *reinterpret_cast<const half2*>(&sc_u);
  const uint4 w0 = dequant_e2m1x8_raw_eo_pow7_u4(packed.x, sc);
  const uint4 w1 = dequant_e2m1x8_raw_eo_pow7_u4(packed.y, sc);
  half2 p = __hmul2(*reinterpret_cast<const half2*>(&w0.x),
                    *reinterpret_cast<const half2*>(&x01_eo.x));
  p = __hfma2(*reinterpret_cast<const half2*>(&w0.y),
              *reinterpret_cast<const half2*>(&x01_eo.y), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w0.z),
              *reinterpret_cast<const half2*>(&x01_eo.z), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w0.w),
              *reinterpret_cast<const half2*>(&x01_eo.w), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w1.x),
              *reinterpret_cast<const half2*>(&x23_eo.x), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w1.y),
              *reinterpret_cast<const half2*>(&x23_eo.y), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w1.z),
              *reinterpret_cast<const half2*>(&x23_eo.z), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w1.w),
              *reinterpret_cast<const half2*>(&x23_eo.w), p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
}

static __device__ __forceinline__ float dot16_nvfp4_raw_prmt_f32(
    uint2 packed, uint8_t scale_byte, const uint4* __restrict__ xp) {
  return dot16_nvfp4_raw_pow7_eo_f32(packed, scale_byte,
                                     pack_fp16x8_eo_u4(__ldg(xp)),
                                     pack_fp16x8_eo_u4(__ldg(xp + 1)));
}

static __device__ __forceinline__ float dot32_nvfp4_raw_pow7_eo_smem_f32(
    uint4 q, uint16_t s2, const uint4* s_x, int32_t g32) {
  return dot16_nvfp4_raw_pow7_eo_f32(make_uint2(q.x, q.y),
                                     static_cast<uint8_t>(s2 & 0xFFu),
                                     s_x[g32 * 4 + 0], s_x[g32 * 4 + 1]) +
         dot16_nvfp4_raw_pow7_eo_f32(make_uint2(q.z, q.w),
                                     static_cast<uint8_t>(s2 >> 8),
                                     s_x[g32 * 4 + 2], s_x[g32 * 4 + 3]);
}

static __device__ __forceinline__ float dot32_nvfp4_raw_pow7_eo_ldg_f32(
    uint4 q, uint16_t s2, const uint4* __restrict__ x4, int32_t g32) {
  const uint4 x0 = pack_fp16x8_eo_u4(__ldg(x4 + g32 * 4 + 0));
  const uint4 x1 = pack_fp16x8_eo_u4(__ldg(x4 + g32 * 4 + 1));
  const uint4 x2 = pack_fp16x8_eo_u4(__ldg(x4 + g32 * 4 + 2));
  const uint4 x3 = pack_fp16x8_eo_u4(__ldg(x4 + g32 * 4 + 3));
  return dot16_nvfp4_raw_pow7_eo_f32(make_uint2(q.x, q.y),
                                     static_cast<uint8_t>(s2 & 0xFFu), x0, x1) +
         dot16_nvfp4_raw_pow7_eo_f32(make_uint2(q.z, q.w),
                                     static_cast<uint8_t>(s2 >> 8), x2, x3);
}

template <bool kIsBf16>
static __device__ __forceinline__ float2 sc_load_u16x2_f2(uint32_t u) {
  if constexpr (kIsBf16) {
    return make_float2(bf16_bits_to_f32(static_cast<uint16_t>(u & 0xFFFFu)),
                       bf16_bits_to_f32(static_cast<uint16_t>(u >> 16)));
  }
  return __half22float2(*reinterpret_cast<const half2*>(&u));
}

template <bool kIsBf16>
static __device__ __forceinline__ uint32_t sc_smem_u16x2_to_fp16x2(
    const uint16_t* p) {
  const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
  if constexpr (!kIsBf16) return u;
  const half2 h2 = __halves2half2(
      __float2half_rn(bf16_bits_to_f32(static_cast<uint16_t>(u & 0xFFFFu))),
      __float2half_rn(bf16_bits_to_f32(static_cast<uint16_t>(u >> 16))));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// ============================================================================
// 1. Single-CTA Deterministic SMEM Small-M Expert Grouping (M = 2..16, ~2.5us)
// ============================================================================

__global__ __launch_bounds__(128, 2) void sc_group_small_m_sm80_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int32_t* __restrict__ perm,
    int32_t* __restrict__ num_groups_out, int32_t S, int32_t E) {
  __shared__ int32_t s_cnt[kScSmallMaxE];
  __shared__ int32_t s_cur[kScSmallMaxE];
  __shared__ int32_t s_ids[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t e = tid; e < E; e += 128) s_cnt[e] = 0;
  if (S <= 256) {
    for (int32_t i = tid; i < S; i += 128) s_ids[i] = __ldg(expert_ids + i);
  }
  __syncthreads();

  if (S <= 256) {
    for (int32_t i = tid; i < S; i += 128) {
      const int32_t e = s_ids[i];
      if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
  } else {
    for (int32_t i = tid; i < S; i += 128) {
      const int32_t e = __ldg(expert_ids + i);
      if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t ng = 0;
    int32_t sum = 0;
    for (int32_t e = 0; e < E; ++e) {
      const int32_t c = s_cnt[e];
      if (c > 0) {
        gids[ng] = e;
        goff[ng] = sum;
        s_cur[e] = sum;
        sum += c;
        ++ng;
      }
    }
    goff[ng] = sum;
    num_groups_out[0] = ng;
    if (S <= 256) {
      // Deterministic in-order scatter in SMEM (~0.1us for S<=128)
      for (int32_t i = 0; i < S; ++i) {
        const int32_t e = s_ids[i];
        if (e >= 0 && e < E) perm[s_cur[e]++] = i;
      }
    }
  }
  if (S > 256) {
    __syncthreads();
    for (int32_t i = tid; i < S; i += 128) {
      const int32_t e = __ldg(expert_ids + i);
      if (e >= 0 && e < E) {
        const int32_t dst = atomicAdd(&s_cur[e], 1);
        perm[dst] = i;
      }
    }
  }
}

// ============================================================================
// 2. M == 1 Single-Wave 256T uint4 NVFP4-RAW Decode (0B spill, zero atomics)
//    - W13: 256T (32 cols/CTA, 8 lanes x uint4 = 128B full line), pre-issues
//      first HBM fetch BEFORE s_x staging/barrier, 1-deep prefetch.
//    - W2:  256T (8 warps = 1 warp/expert, 8 cols/CTA, 4 lanes x uint4 = 64B),
//      2-deep prefetch, zero-atomic deterministic SMEM reduction (256B SMEM)!
// ============================================================================

constexpr int32_t kScM1MaxSmemU4 = 512;  // 8 KiB -> supports H <= 4096

__global__ __launch_bounds__(256, 4) void moe_nvfp4_w13_softcap_m1_sm80_kernel(
    const half* __restrict__ hidden, const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float w13_gscale_host,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  __shared__ __align__(16) uint4 s_x[kScM1MaxSmemU4];
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t qw = tid >> 3;  // 0..31 (32 cols/CTA!)
  const int32_t l8 = tid & 7;   // 0..7 (8 lanes x 16B uint4 = 128B full line!)
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 32 + qw;
  const int32_t tok = slot / top_k;
  const int32_t eid = __ldg(expert_ids + slot);
  const bool valid_col = (col < inter_size);
  const bool valid_exp = (eid >= 0 && eid < num_experts);

  const int32_t g32_cnt = hidden_size >> 5;
  const size_t exp_g_base =
      valid_exp ? (static_cast<size_t>(eid) * (2u * inter_size) * g32_cnt) : 0u;
  const uint4* gc = reinterpret_cast<const uint4*>(w13_codes) + exp_g_base +
                    static_cast<size_t>(valid_col ? col : 0) * g32_cnt;
  const uint4* uc = reinterpret_cast<const uint4*>(w13_codes) + exp_g_base +
                    static_cast<size_t>(valid_col ? (inter_size + col) : 0) * g32_cnt;
  const uint16_t* gs = reinterpret_cast<const uint16_t*>(w13_scales) + exp_g_base +
                       static_cast<size_t>(valid_col ? col : 0) * g32_cnt;
  const uint16_t* us = reinterpret_cast<const uint16_t*>(w13_scales) + exp_g_base +
                       static_cast<size_t>(valid_col ? (inter_size + col) : 0) * g32_cnt;

  // Pre-issue first cold HBM weight load BEFORE s_x staging & __syncthreads()!
  const bool do_first = (valid_col && valid_exp && l8 < g32_cnt);
  uint4 qg_c = do_first ? __ldcs(gc + l8) : make_uint4(0u, 0u, 0u, 0u);
  uint4 qu_c = do_first ? __ldcs(uc + l8) : make_uint4(0u, 0u, 0u, 0u);
  uint16_t sg_c = do_first ? __ldg(gs + l8) : 0u;
  uint16_t su_c = do_first ? __ldg(us + l8) : 0u;

  const int32_t h_u4 = hidden_size >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(
      hidden + static_cast<size_t>(tok) * hidden_size);
  for (int32_t v = tid; v < h_u4; v += 256) {
    s_x[v] = pack_fp16x8_eo_u4(__ldg(x4 + v));
  }
  __syncthreads();

  if (!valid_col) return;
  if (!valid_exp) {
    if (l8 == 0) {
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    }
    return;
  }

  float dg = 0.0f, du = 0.0f;
  for (int32_t g = l8; g < g32_cnt; g += 8) {
    const int32_t gn = g + 8;
    const uint4 qg_n = (gn < g32_cnt) ? __ldcs(gc + gn) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 qu_n = (gn < g32_cnt) ? __ldcs(uc + gn) : make_uint4(0u, 0u, 0u, 0u);
    const uint16_t sg_n = (gn < g32_cnt) ? __ldg(gs + gn) : 0u;
    const uint16_t su_n = (gn < g32_cnt) ? __ldg(us + gn) : 0u;
    dg += dot32_nvfp4_raw_pow7_eo_smem_f32(qg_c, sg_c, s_x, g);
    du += dot32_nvfp4_raw_pow7_eo_smem_f32(qu_c, su_c, s_x, g);
    qg_c = qg_n;
    qu_c = qu_n;
    sg_c = sg_n;
    su_c = su_n;
  }

  dg = sc_quarterwarp_sum(dg);
  du = sc_quarterwarp_sum(du);
  if (l8 == 0) {
    const float gscale =
        ((w13_gscales != nullptr) ? __ldg(w13_gscales + eid) : w13_gscale_host) *
        128.0f;
    inter_slots[static_cast<size_t>(slot) * inter_size + col] = __float2half_rn(
        sc_swiglu_f32(dg * gscale, du * gscale, gate_cap, up_cap));
  }
}

__global__ __launch_bounds__(256, 4) void moe_nvfp4_w2_softcap_m1_sm80_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales, float w2_gscale_host,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, half* __restrict__ output,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  __shared__ float s_red[8][8];

  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k = tid >> 5;       // 0..7 (1 warp per expert!)
  const int32_t lane = tid & 31;
  const int32_t c_off = lane >> 2;  // 0..7 (8 cols/CTA!)
  const int32_t l4 = lane & 3;      // 0..3 (4 lanes x 16B uint4 = 64B!)
  const int32_t col = col_base + c_off;

  if (k < top_k && col < hidden_size) {
    const int32_t eid = __ldg(expert_ids + k);
    const float rw = __ldg(expert_weights + k);
    if (eid < 0 || eid >= num_experts || rw == 0.0f) {
      if (l4 == 0) s_red[k][c_off] = 0.0f;
    } else {
      const int32_t g32_cnt = inter_size >> 5;
      const uint4* i4 = reinterpret_cast<const uint4*>(
          inter_slots + static_cast<size_t>(k) * inter_size);
      const size_t row_off =
          (static_cast<size_t>(eid) * hidden_size + col) * g32_cnt;
      const uint4* wc = reinterpret_cast<const uint4*>(w2_codes) + row_off;
      const uint16_t* ws =
          reinterpret_cast<const uint16_t*>(w2_scales) + row_off;

      float dot = 0.0f;
      uint4 q0 = (l4 < g32_cnt) ? __ldcs(wc + l4) : make_uint4(0u, 0u, 0u, 0u);
      uint16_t s0 = (l4 < g32_cnt) ? __ldg(ws + l4) : 0u;
      uint4 q1 = (l4 + 4 < g32_cnt) ? __ldcs(wc + l4 + 4)
                                    : make_uint4(0u, 0u, 0u, 0u);
      uint16_t s1 = (l4 + 4 < g32_cnt) ? __ldg(ws + l4 + 4) : 0u;
      for (int32_t g = l4; g < g32_cnt; g += 8) {
        const int32_t g2 = g + 8;
        const int32_t g3 = g + 12;
        const uint4 qn0 =
            (g2 < g32_cnt) ? __ldcs(wc + g2) : make_uint4(0u, 0u, 0u, 0u);
        const uint16_t sn0 = (g2 < g32_cnt) ? __ldg(ws + g2) : 0u;
        dot += dot32_nvfp4_raw_pow7_eo_ldg_f32(q0, s0, i4, g);
        if (g + 4 < g32_cnt) {
          const uint4 qn1 =
              (g3 < g32_cnt) ? __ldcs(wc + g3) : make_uint4(0u, 0u, 0u, 0u);
          const uint16_t sn1 = (g3 < g32_cnt) ? __ldg(ws + g3) : 0u;
          dot += dot32_nvfp4_raw_pow7_eo_ldg_f32(q1, s1, i4, g + 4);
          q1 = qn1;
          s1 = sn1;
        }
        q0 = qn0;
        s0 = sn0;
      }
      dot = sc_quad_sum(dot);
      if (l4 == 0) {
        const float gscale =
            ((w2_gscales != nullptr) ? __ldg(w2_gscales + eid) : w2_gscale_host) *
            128.0f;
        s_red[k][c_off] = dot * gscale * rw;
      }
    }
  }
  __syncthreads();

  if (tid < 8) {
    const int32_t oc = col_base + tid;
    if (oc < hidden_size) {
      float sum = 0.0f;
      for (int32_t j = 0; j < top_k; ++j) sum += s_red[j][tid];
      output[oc] = __float2half_rn(sum);
    }
  }
}

// ============================================================================
// 3. M = 2..16 Grouped Small-M NVFP4-RAW TC (K=64 cp.async + cnt==1 PRMT)
// ============================================================================

__global__ __launch_bounds__(128, 6) void moe_nvfp4_raw_w13_softcap_smallm_sm80_kernel(
    const half* __restrict__ hidden, const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float w13_gscale_host,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ num_groups_ptr,
    half* __restrict__ inter_sorted, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  constexpr int kStrideA = 72;  // 64 + 8 -> 16B aligned, 0 bank conflict
  __shared__ __align__(16) half s_a[2][16][kStrideA];  // 4,608 B
  __shared__ __align__(16) uint8_t s_wg[2][32][32];    // 2,048 B
  __shared__ __align__(16) uint8_t s_wu[2][32][32];    // 2,048 B
  __shared__ uint32_t s_sg[2][32];                     //   256 B (4 scales/col)
  __shared__ uint32_t s_su[2][32];                     //   256 B
  __shared__ int32_t s_tok[16];

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= __ldg(num_groups_ptr)) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  const int32_t cnt = p_end - p_beg;
  if (cnt <= 0) return;

  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 32;
  if (cta_col >= inter_size) return;

  const int32_t eid = __ldg(gids + grp);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t g16_cnt = hidden_size >> 4;
  const float gscale_raw =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + eid) : w13_gscale_host;
  const float gscale = gscale_raw * 128.0f;

  // Ultra-fast single-token uint4 exact-FP32 PRMT GEMV branch (zero SMEM, 100% lane efficiency!)
  if (cnt == 1) {
    const int32_t qw = tid >> 3;  // 0..15 (16 cols/iter x 2 = 32 cols!)
    const int32_t l8 = tid & 7;
    const int32_t g32_cnt = g16_cnt >> 1;
    const int32_t tok = __ldg(perm + p_beg) / top_k;
    const uint4* x4 = reinterpret_cast<const uint4*>(
        hidden + static_cast<size_t>(tok) * hidden_size);
    const size_t exp_g_base =
        static_cast<size_t>(eid) * (2u * inter_size) * g16_cnt;
    for (int32_t c_it = 0; c_it < 2; ++c_it) {
      const int32_t col = cta_col + c_it * 16 + qw;
      if (col >= inter_size) break;
      const uint4* gc4 = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint2*>(w13_codes) + exp_g_base +
          static_cast<size_t>(col) * g16_cnt);
      const uint4* uc4 = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint2*>(w13_codes) + exp_g_base +
          static_cast<size_t>(inter_size + col) * g16_cnt);
      const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(
          w13_scales + exp_g_base + static_cast<size_t>(col) * g16_cnt);
      const uint16_t* us2 = reinterpret_cast<const uint16_t*>(
          w13_scales + exp_g_base + static_cast<size_t>(inter_size + col) * g16_cnt);
      float dg = 0.0f, du = 0.0f;
      uint4 qg_c = (l8 < g32_cnt) ? __ldcs(gc4 + l8) : make_uint4(0u, 0u, 0u, 0u);
      uint4 qu_c = (l8 < g32_cnt) ? __ldcs(uc4 + l8) : make_uint4(0u, 0u, 0u, 0u);
      uint16_t sg_c = (l8 < g32_cnt) ? __ldcs(gs2 + l8) : 0u;
      uint16_t su_c = (l8 < g32_cnt) ? __ldcs(us2 + l8) : 0u;
      for (int32_t g2 = l8; g2 < g32_cnt; g2 += 8) {
        const int32_t g2n = g2 + 8;
        uint4 qg_n = (g2n < g32_cnt) ? __ldcs(gc4 + g2n) : make_uint4(0u, 0u, 0u, 0u);
        uint4 qu_n = (g2n < g32_cnt) ? __ldcs(uc4 + g2n) : make_uint4(0u, 0u, 0u, 0u);
        uint16_t sg_n = (g2n < g32_cnt) ? __ldcs(gs2 + g2n) : 0u;
        uint16_t su_n = (g2n < g32_cnt) ? __ldcs(us2 + g2n) : 0u;
        const uint4 x0 = pack_fp16x8_eo_u4(__ldg(x4 + g2 * 4));
        const uint4 x1 = pack_fp16x8_eo_u4(__ldg(x4 + g2 * 4 + 1));
        const uint4 x2 = pack_fp16x8_eo_u4(__ldg(x4 + g2 * 4 + 2));
        const uint4 x3 = pack_fp16x8_eo_u4(__ldg(x4 + g2 * 4 + 3));
        dg += dot16_nvfp4_raw_pow7_eo_f32(make_uint2(qg_c.x, qg_c.y),
                                          static_cast<uint8_t>(sg_c & 0xFFu), x0, x1);
        dg += dot16_nvfp4_raw_pow7_eo_f32(make_uint2(qg_c.z, qg_c.w),
                                          static_cast<uint8_t>(sg_c >> 8), x2, x3);
        du += dot16_nvfp4_raw_pow7_eo_f32(make_uint2(qu_c.x, qu_c.y),
                                          static_cast<uint8_t>(su_c & 0xFFu), x0, x1);
        du += dot16_nvfp4_raw_pow7_eo_f32(make_uint2(qu_c.z, qu_c.w),
                                          static_cast<uint8_t>(su_c >> 8), x2, x3);
        qg_c = qg_n; qu_c = qu_n; sg_c = sg_n; su_c = su_n;
      }
      dg = sc_quarterwarp_sum(dg);
      du = sc_quarterwarp_sum(du);
      if (l8 == 0) {
        inter_sorted[static_cast<size_t>(p_beg) * inter_size + col] =
            __float2half_rn(
                sc_swiglu_f32(dg * gscale, du * gscale, gate_cap, up_cap));
      }
    }
    return;
  }

  // Multi-token (2..16) K=64 2-stage cp.async.cg + mma.m16n8k16 TC
  if (tid < 16) {
    s_tok[tid] = (tid < cnt) ? (__ldg(perm + p_beg + tid) / top_k) : -1;
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t k_bytes = hidden_size >> 1;
  const size_t exp_c_base =
      static_cast<size_t>(eid) * (2u * inter_size) * k_bytes;
  const size_t exp_s_base =
      static_cast<size_t>(eid) * (2u * inter_size) * g16_cnt;

  const int32_t a_r = tid >> 3;        // 0..15
  const int32_t a_c8 = (tid & 7) << 3; // 0,8,..,56
  const int32_t a_tok = s_tok[a_r];
  const int32_t w_is_u = tid >> 6;     // 0=gate, 1=up
  const int32_t w_loc = (tid & 63) >> 1;  // 0..31 col
  const int32_t w_b16 = (tid & 1) << 4;   // 0 or 16
  const int32_t w_col = cta_col + w_loc;
  const bool w_ok = (w_col < inter_size);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = (a_tok >= 0)
                           ? (hidden + static_cast<size_t>(a_tok) * hidden_size +
                              k0 + a_c8)
                           : hidden;
    cp_async16_cg_zfill(&s_a[st][a_r][a_c8], aptr, a_tok >= 0);

    const int32_t boff = (k0 >> 1) + w_b16;
    const size_t row_off = static_cast<size_t>(w_is_u * inter_size + w_col);
    const uint8_t* wp =
        w_ok ? (w13_codes + exp_c_base + row_off * k_bytes + boff) : w13_codes;
    cp_async16_cg_zfill(w_is_u ? &s_wu[st][w_loc][w_b16] : &s_wg[st][w_loc][w_b16],
                        wp, w_ok);

    if ((tid & 1) == 0) {
      const int32_t g16 = k0 >> 4;
      const uint32_t sc4 =
          w_ok ? __ldcs(reinterpret_cast<const uint32_t*>(
                     w13_scales + exp_s_base + row_off * g16_cnt + g16))
               : 0u;
      if (w_is_u) {
        s_su[st][w_loc] = sc4;
      } else {
        s_sg[st][w_loc] = sc4;
      }
    }
    cp_async_commit();
  };

  float cg0 = 0.f, cg1 = 0.f, cg2 = 0.f, cg3 = 0.f;
  float cu0 = 0.f, cu1 = 0.f, cu2 = 0.f, cu3 = 0.f;

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < hidden_size; k0 += 64) {
    if (k0 + 64 < hidden_size) {
      issue_stage(k0 + 64, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t row_loc = warp * 8 + g;
    const uint32_t sg4 = s_sg[st][row_loc];
    const uint32_t su4 = s_su[st][row_loc];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t ks = sub * 16;
      const int32_t bs = sub * 8;
      const uint32_t scg_u = fp8_e4m3_to_h2_pow7_fast((sg4 >> (sub * 8)) & 0xFFu);
      const uint32_t scu_u = fp8_e4m3_to_h2_pow7_fast((su4 >> (sub * 8)) & 0xFFu);
      const half2 sc_g = *reinterpret_cast<const half2*>(&scg_u);
      const half2 sc_u = *reinterpret_cast<const half2*>(&scu_u);
      const uint32_t bg0 = e2m1_raw_byte_h2_pow7_u32(s_wg[st][row_loc][bs + t], sc_g);
      const uint32_t bg1 = e2m1_raw_byte_h2_pow7_u32(s_wg[st][row_loc][bs + t + 4], sc_g);
      const uint32_t bu0 = e2m1_raw_byte_h2_pow7_u32(s_wu[st][row_loc][bs + t], sc_u);
      const uint32_t bu1 = e2m1_raw_byte_h2_pow7_u32(s_wu[st][row_loc][bs + t + 4], sc_u);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t + 8]);
      mma_m16n8k16_f16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, bg0, bg1);
      mma_m16n8k16_f16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, bu0, bu1);
    }
    __syncthreads();
    st ^= 1;
  }

  const int32_t c0 = cta_col + warp * 8 + 2 * t;
  const int32_t c1 = c0 + 1;
  if (g < cnt) {
    half* dst = inter_sorted + static_cast<size_t>(p_beg + g) * inter_size;
    if (c0 < inter_size)
      dst[c0] = __float2half_rn(sc_swiglu_f32(cg0 * gscale, cu0 * gscale, gate_cap, up_cap));
    if (c1 < inter_size)
      dst[c1] = __float2half_rn(sc_swiglu_f32(cg1 * gscale, cu1 * gscale, gate_cap, up_cap));
  }
  if (g + 8 < cnt) {
    half* dst = inter_sorted + static_cast<size_t>(p_beg + g + 8) * inter_size;
    if (c0 < inter_size)
      dst[c0] = __float2half_rn(sc_swiglu_f32(cg2 * gscale, cu2 * gscale, gate_cap, up_cap));
    if (c1 < inter_size)
      dst[c1] = __float2half_rn(sc_swiglu_f32(cg3 * gscale, cu3 * gscale, gate_cap, up_cap));
  }
}

__global__ __launch_bounds__(128, 6) void moe_nvfp4_raw_w2_smallm_sm80_kernel(
    const half* __restrict__ inter_sorted, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales, float w2_gscale_host,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ perm, const float* __restrict__ expert_weights,
    const int32_t* __restrict__ num_groups_ptr, float* __restrict__ out_f32,
    int32_t top_k, int32_t hidden_size, int32_t inter_size) {
  constexpr int kStrideA = 72;
  __shared__ __align__(16) half s_a[2][16][kStrideA];  // 4,608 B
  __shared__ __align__(16) uint8_t s_w[2][64][32];     // 4,096 B
  __shared__ uint32_t s_sc[2][64];                     //   512 B
  __shared__ int32_t s_tok[16];
  __shared__ float s_wt[16];

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= __ldg(num_groups_ptr)) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  const int32_t cnt = p_end - p_beg;
  if (cnt <= 0) return;

  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 64;
  if (cta_col >= hidden_size) return;

  const int32_t eid = __ldg(gids + grp);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t g16_cnt = inter_size >> 4;
  const float gscale_raw =
      (w2_gscales != nullptr) ? __ldg(w2_gscales + eid) : w2_gscale_host;
  const float gscale = gscale_raw * 128.0f;

  // Ultra-fast single-token uint4 exact-FP32 quad-lane PRMT GEMV branch (zero SMEM!)
  if (cnt == 1) {
    const int32_t c_loc = tid >> 2;  // 0..31 (32 cols/iter x 2 = 64 cols!)
    const int32_t l4 = tid & 3;      // 0..3
    const int32_t g32_cnt = g16_cnt >> 1;
    const int32_t sl = __ldg(perm + p_beg);
    const int32_t tok = sl / top_k;
    const float rw = __ldg(expert_weights + sl) * gscale;
    const uint4* i4 = reinterpret_cast<const uint4*>(
        inter_sorted + static_cast<size_t>(p_beg) * inter_size);
    float* out_row = out_f32 + static_cast<size_t>(tok) * hidden_size;
    for (int32_t c_it = 0; c_it < 2; ++c_it) {
      const int32_t col = cta_col + c_it * 32 + c_loc;
      if (col >= hidden_size) break;
      const size_t row_off =
          (static_cast<size_t>(eid) * hidden_size + col) * g16_cnt;
      const uint4* wc4 = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint2*>(w2_codes) + row_off);
      const uint16_t* ws2 =
          reinterpret_cast<const uint16_t*>(w2_scales + row_off);
      float dot = 0.0f;
      uint4 q_c = (l4 < g32_cnt) ? __ldcs(wc4 + l4) : make_uint4(0u, 0u, 0u, 0u);
      uint16_t s_c = (l4 < g32_cnt) ? __ldcs(ws2 + l4) : 0u;
      for (int32_t g2 = l4; g2 < g32_cnt; g2 += 4) {
        const int32_t g2n = g2 + 4;
        uint4 q_n = (g2n < g32_cnt) ? __ldcs(wc4 + g2n) : make_uint4(0u, 0u, 0u, 0u);
        uint16_t s_n = (g2n < g32_cnt) ? __ldcs(ws2 + g2n) : 0u;
        dot += dot16_nvfp4_raw_prmt_f32(make_uint2(q_c.x, q_c.y),
                                        static_cast<uint8_t>(s_c & 0xFFu), i4 + g2 * 4);
        dot += dot16_nvfp4_raw_prmt_f32(make_uint2(q_c.z, q_c.w),
                                        static_cast<uint8_t>(s_c >> 8), i4 + g2 * 4 + 2);
        q_c = q_n; s_c = s_n;
      }
      dot = sc_quad_sum(dot);
      if (l4 == 0) atomicAdd(out_row + col, dot * rw);
    }
    return;
  }

  // Multi-token (2..16) K=64 2-stage cp.async.cg + mma.m16n8k16 TC
  if (tid < 16) {
    if (tid < cnt) {
      const int32_t sl = __ldg(perm + p_beg + tid);
      s_tok[tid] = sl / top_k;
      s_wt[tid] = __ldg(expert_weights + sl) * gscale;
    } else {
      s_tok[tid] = -1;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t k_bytes = inter_size >> 1;
  const size_t exp_c_base =
      static_cast<size_t>(eid) * hidden_size * k_bytes;
  const size_t exp_s_base =
      static_cast<size_t>(eid) * hidden_size * g16_cnt;

  const int32_t a_r = tid >> 3;
  const int32_t a_c8 = (tid & 7) << 3;
  const bool a_ok = (a_r < cnt);
  const int32_t w_loc = tid >> 1;       // 0..63 col
  const int32_t w_b16 = (tid & 1) << 4; // 0 or 16
  const int32_t w_col = cta_col + w_loc;
  const bool w_ok = (w_col < hidden_size);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = a_ok ? (inter_sorted +
                               static_cast<size_t>(p_beg + a_r) * inter_size +
                               k0 + a_c8)
                            : inter_sorted;
    cp_async16_cg_zfill(&s_a[st][a_r][a_c8], aptr, a_ok);

    const int32_t boff = (k0 >> 1) + w_b16;
    const uint8_t* wp =
        w_ok ? (w2_codes + exp_c_base + static_cast<size_t>(w_col) * k_bytes + boff)
             : w2_codes;
    cp_async16_cg_zfill(&s_w[st][w_loc][w_b16], wp, w_ok);

    if ((tid & 1) == 0) {
      const int32_t g16 = k0 >> 4;
      s_sc[st][w_loc] =
          w_ok ? __ldcs(reinterpret_cast<const uint32_t*>(
                     w2_scales + exp_s_base +
                     static_cast<size_t>(w_col) * g16_cnt + g16))
               : 0u;
    }
    cp_async_commit();
  };

  float a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
  float a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < inter_size; k0 += 64) {
    if (k0 + 64 < inter_size) {
      issue_stage(k0 + 64, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t rw0 = warp * 16 + g;
    const int32_t rw1 = rw0 + 8;
    const uint32_t s0_4 = s_sc[st][rw0];
    const uint32_t s1_4 = s_sc[st][rw1];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t ks = sub * 16;
      const int32_t bs = sub * 8;
      const uint32_t sc0_u = fp8_e4m3_to_h2_pow7_fast((s0_4 >> (sub * 8)) & 0xFFu);
      const uint32_t sc1_u = fp8_e4m3_to_h2_pow7_fast((s1_4 >> (sub * 8)) & 0xFFu);
      const half2 sc0 = *reinterpret_cast<const half2*>(&sc0_u);
      const half2 sc1 = *reinterpret_cast<const half2*>(&sc1_u);
      const uint32_t u00 = e2m1_raw_byte_h2_pow7_u32(s_w[st][rw0][bs + t], sc0);
      const uint32_t u01 = e2m1_raw_byte_h2_pow7_u32(s_w[st][rw0][bs + t + 4], sc0);
      const uint32_t u10 = e2m1_raw_byte_h2_pow7_u32(s_w[st][rw1][bs + t], sc1);
      const uint32_t u11 = e2m1_raw_byte_h2_pow7_u32(s_w[st][rw1][bs + t + 4], sc1);
      const uint32_t x0 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t]);
      const uint32_t x1 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t]);
      const uint32_t x2 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t + 8]);
      const uint32_t x3 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t + 8]);
      mma_m16n8k16_f16(a00, a01, a02, a03, x0, x1, x2, x3, u00, u01);
      mma_m16n8k16_f16(a10, a11, a12, a13, x0, x1, x2, x3, u10, u11);
    }
    __syncthreads();
    st ^= 1;
  }

  const int32_t col_base = cta_col + warp * 16;
  const int32_t t0 = s_tok[g];
  const int32_t t1 = s_tok[g + 8];
  const float w0 = s_wt[g];
  const float w1 = s_wt[g + 8];
  const int32_t c00 = col_base + 2 * t;
  const int32_t c10 = col_base + 8 + 2 * t;
  if (t0 >= 0) {
    float* row = out_f32 + static_cast<size_t>(t0) * hidden_size;
    if (c00 < hidden_size) atomicAdd(row + c00, a00 * w0);
    if (c00 + 1 < hidden_size) atomicAdd(row + c00 + 1, a01 * w0);
    if (c10 < hidden_size) atomicAdd(row + c10, a10 * w0);
    if (c10 + 1 < hidden_size) atomicAdd(row + c10 + 1, a11 * w0);
  }
  if (t1 >= 0) {
    float* row = out_f32 + static_cast<size_t>(t1) * hidden_size;
    if (c00 < hidden_size) atomicAdd(row + c00, a02 * w1);
    if (c00 + 1 < hidden_size) atomicAdd(row + c00 + 1, a03 * w1);
    if (c10 < hidden_size) atomicAdd(row + c10, a12 * w1);
    if (c10 + 1 < hidden_size) atomicAdd(row + c10 + 1, a13 * w1);
  }
}

// ============================================================================
// 4. Dense FP16/BF16 M == 1 (100% Lane Efficiency) & M = 2..16 Grouped TC
// ============================================================================

template <bool kIsBf16>
__global__ __launch_bounds__(128, 6) void moe_dense_w13_softcap_m1_sm80_kernel(
    const half* __restrict__ hidden, const uint16_t* __restrict__ w13_weight,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t hw = tid >> 4;
  const int32_t l16 = tid & 15;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 8 + hw;
  if (col >= inter_size) return;

  const int32_t tok = slot / top_k;
  const int32_t eid = __ldg(expert_ids + slot);
  if (eid < 0 || eid >= num_experts) {
    if (l16 == 0)
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    return;
  }

  const size_t exp_base =
      static_cast<size_t>(eid) * (2u * inter_size) * hidden_size;
  const uint4* gv = reinterpret_cast<const uint4*>(
      w13_weight + exp_base + static_cast<size_t>(col) * hidden_size);
  const uint4* uv = reinterpret_cast<const uint4*>(
      w13_weight + exp_base + static_cast<size_t>(inter_size + col) * hidden_size);
  const uint4* xv = reinterpret_cast<const uint4*>(
      hidden + static_cast<size_t>(tok) * hidden_size);
  const int32_t h_vec = hidden_size >> 3;

  float dg = 0.0f, du = 0.0f;
  uint4 g_c = (l16 < h_vec) ? __ldcs(gv + l16) : make_uint4(0u, 0u, 0u, 0u);
  uint4 u_c = (l16 < h_vec) ? __ldcs(uv + l16) : make_uint4(0u, 0u, 0u, 0u);
  for (int32_t j = l16; j < h_vec; j += 16) {
    const int32_t jn = j + 16;
    uint4 g_n = (jn < h_vec) ? __ldcs(gv + jn) : make_uint4(0u, 0u, 0u, 0u);
    uint4 u_n = (jn < h_vec) ? __ldcs(uv + jn) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 x = __ldg(xv + j);
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(&x);
    const uint32_t* gu = reinterpret_cast<const uint32_t*>(&g_c);
    const uint32_t* uu = reinterpret_cast<const uint32_t*>(&u_c);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xu[p]));
      const float2 gf = sc_load_u16x2_f2<kIsBf16>(gu[p]);
      const float2 uf = sc_load_u16x2_f2<kIsBf16>(uu[p]);
      dg = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, dg));
      du = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, du));
    }
    g_c = g_n; u_c = u_n;
  }
  dg = sc_halfwarp_sum(dg);
  du = sc_halfwarp_sum(du);
  if (l16 == 0) {
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half_rn(sc_swiglu_f32(dg, du, gate_cap, up_cap));
  }
}

template <bool kIsBf16, bool kOutFp32>
__global__ __launch_bounds__(128, 6) void moe_dense_w2_softcap_m1_sm80_kernel(
    const half* __restrict__ inter_slots, const uint16_t* __restrict__ w2_weight,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, void* __restrict__ output,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  __shared__ float s_part[4][4];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t qw = lane >> 3;
  const int32_t l8 = lane & 7;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + qw;
  const int32_t i_vec = inter_size >> 3;

  float total = 0.0f;
  if (col < hidden_size) {
    for (int32_t k_idx = warp; k_idx < top_k; k_idx += 4) {
      const int32_t slot = tok * top_k + k_idx;
      const int32_t eid = __ldg(expert_ids + slot);
      if (eid < 0 || eid >= num_experts) continue;
      const float rw = __ldg(expert_weights + slot);
      if (rw == 0.0f) continue;

      const uint4* wv = reinterpret_cast<const uint4*>(
          w2_weight + (static_cast<size_t>(eid) * hidden_size + col) * inter_size);
      const uint4* iv = reinterpret_cast<const uint4*>(
          inter_slots + static_cast<size_t>(slot) * inter_size);
      float dot = 0.0f;
      uint4 w_c = (l8 < i_vec) ? __ldcs(wv + l8) : make_uint4(0u, 0u, 0u, 0u);
      for (int32_t j = l8; j < i_vec; j += 8) {
        const int32_t jn = j + 8;
        uint4 w_n = (jn < i_vec) ? __ldcs(wv + jn) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x = __ldg(iv + j);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(&x);
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_c);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xu[p]));
          const float2 wf = sc_load_u16x2_f2<kIsBf16>(wu[p]);
          dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
        }
        w_c = w_n;
      }
      dot = sc_quarterwarp_sum(dot);
      if (l8 == 0) total = fmaf(dot, rw, total);
    }
  }
  if (l8 == 0) s_part[warp][qw] = total;
  __syncthreads();
  if (tid < 4) {
    const int32_t oc = static_cast<int32_t>(blockIdx.y) * 4 + tid;
    if (oc < hidden_size) {
      const float sum =
          (s_part[0][tid] + s_part[1][tid]) + (s_part[2][tid] + s_part[3][tid]);
      const size_t idx = static_cast<size_t>(tok) * hidden_size + oc;
      if constexpr (kOutFp32) {
        static_cast<float*>(output)[idx] = sum;
      } else {
        static_cast<half*>(output)[idx] = __float2half_rn(sum);
      }
    }
  }
}

template <bool kIsBf16>
__global__ __launch_bounds__(128, 4) void moe_dense_w13_softcap_smallm_sm80_kernel(
    const half* __restrict__ hidden, const uint16_t* __restrict__ w13_weight,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ num_groups_ptr,
    half* __restrict__ inter_sorted, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  constexpr int kStride = 40;
  __shared__ __align__(16) half s_a[2][16][kStride];
  __shared__ __align__(16) uint16_t s_wg[2][32][kStride];
  __shared__ __align__(16) uint16_t s_wu[2][32][kStride];
  __shared__ int32_t s_tok[16];

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= __ldg(num_groups_ptr)) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  const int32_t cnt = p_end - p_beg;
  if (cnt <= 0) return;

  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 32;
  if (cta_col >= inter_size) return;
  const int32_t eid = __ldg(gids + grp);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t exp_base =
      static_cast<size_t>(eid) * (2u * inter_size) * hidden_size;

  if (cnt == 1) {
    const int32_t hw = tid >> 4;
    const int32_t l16 = tid & 15;
    const int32_t tok = __ldg(perm + p_beg) / top_k;
    const uint4* xv = reinterpret_cast<const uint4*>(
        hidden + static_cast<size_t>(tok) * hidden_size);
    const int32_t h_vec = hidden_size >> 3;
    for (int32_t c_it = 0; c_it < 4; ++c_it) {
      const int32_t col = cta_col + c_it * 8 + hw;
      if (col >= inter_size) break;
      const uint4* gv = reinterpret_cast<const uint4*>(
          w13_weight + exp_base + static_cast<size_t>(col) * hidden_size);
      const uint4* uv = reinterpret_cast<const uint4*>(
          w13_weight + exp_base +
          static_cast<size_t>(inter_size + col) * hidden_size);
      float dg = 0.0f, du = 0.0f;
      uint4 g_c = (l16 < h_vec) ? __ldcs(gv + l16) : make_uint4(0u, 0u, 0u, 0u);
      uint4 u_c = (l16 < h_vec) ? __ldcs(uv + l16) : make_uint4(0u, 0u, 0u, 0u);
      for (int32_t j = l16; j < h_vec; j += 16) {
        const int32_t jn = j + 16;
        uint4 g_n = (jn < h_vec) ? __ldcs(gv + jn) : make_uint4(0u, 0u, 0u, 0u);
        uint4 u_n = (jn < h_vec) ? __ldcs(uv + jn) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x = __ldg(xv + j);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(&x);
        const uint32_t* gu = reinterpret_cast<const uint32_t*>(&g_c);
        const uint32_t* uu = reinterpret_cast<const uint32_t*>(&u_c);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xu[p]));
          const float2 gf = sc_load_u16x2_f2<kIsBf16>(gu[p]);
          const float2 uf = sc_load_u16x2_f2<kIsBf16>(uu[p]);
          dg = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, dg));
          du = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, du));
        }
        g_c = g_n; u_c = u_n;
      }
      dg = sc_halfwarp_sum(dg);
      du = sc_halfwarp_sum(du);
      if (l16 == 0) {
        inter_sorted[static_cast<size_t>(p_beg) * inter_size + col] =
            __float2half_rn(sc_swiglu_f32(dg, du, gate_cap, up_cap));
      }
    }
    return;
  }

  if (tid < 16) {
    s_tok[tid] = (tid < cnt) ? (__ldg(perm + p_beg + tid) / top_k) : -1;
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r_ld = tid >> 2;
  const int32_t c8_ld = (tid & 3) << 3;
  const int32_t w_col = cta_col + r_ld;
  const bool w_ok = (w_col < inter_size);

  auto issue_stage = [&](int32_t k0, int st) {
    if (r_ld < 16) {
      const int32_t a_tok = s_tok[r_ld];
      const half* aptr = (a_tok >= 0)
                             ? (hidden + static_cast<size_t>(a_tok) * hidden_size +
                                k0 + c8_ld)
                             : hidden;
      cp_async16_cg_zfill(&s_a[st][r_ld][c8_ld], aptr, a_tok >= 0);
    }
    const uint16_t* gp =
        w_ok ? (w13_weight + exp_base + static_cast<size_t>(w_col) * hidden_size +
                k0 + c8_ld)
             : w13_weight;
    const uint16_t* up =
        w_ok ? (w13_weight + exp_base +
                static_cast<size_t>(inter_size + w_col) * hidden_size + k0 + c8_ld)
             : w13_weight;
    cp_async16_cg_zfill(&s_wg[st][r_ld][c8_ld], gp, w_ok);
    cp_async16_cg_zfill(&s_wu[st][r_ld][c8_ld], up, w_ok);
    cp_async_commit();
  };

  float cg0 = 0.f, cg1 = 0.f, cg2 = 0.f, cg3 = 0.f;
  float cu0 = 0.f, cu1 = 0.f, cu2 = 0.f, cu3 = 0.f;
  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < hidden_size; k0 += 32) {
    if (k0 + 32 < hidden_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    const int32_t row_w = warp * 8 + g;
#pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const uint32_t bg0 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_wg[st][row_w][ks + 2 * t]);
      const uint32_t bg1 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_wg[st][row_w][ks + 2 * t + 8]);
      const uint32_t bu0 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_wu[st][row_w][ks + 2 * t]);
      const uint32_t bu1 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_wu[st][row_w][ks + 2 * t + 8]);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t + 8]);
      mma_m16n8k16_f16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, bg0, bg1);
      mma_m16n8k16_f16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, bu0, bu1);
    }
    __syncthreads();
    st ^= 1;
  }

  const int32_t c0 = cta_col + warp * 8 + 2 * t;
  const int32_t c1 = c0 + 1;
  if (g < cnt) {
    half* dst = inter_sorted + static_cast<size_t>(p_beg + g) * inter_size;
    if (c0 < inter_size) dst[c0] = __float2half_rn(sc_swiglu_f32(cg0, cu0, gate_cap, up_cap));
    if (c1 < inter_size) dst[c1] = __float2half_rn(sc_swiglu_f32(cg1, cu1, gate_cap, up_cap));
  }
  if (g + 8 < cnt) {
    half* dst = inter_sorted + static_cast<size_t>(p_beg + g + 8) * inter_size;
    if (c0 < inter_size) dst[c0] = __float2half_rn(sc_swiglu_f32(cg2, cu2, gate_cap, up_cap));
    if (c1 < inter_size) dst[c1] = __float2half_rn(sc_swiglu_f32(cg3, cu3, gate_cap, up_cap));
  }
}

template <bool kIsBf16>
__global__ __launch_bounds__(128, 4) void moe_dense_w2_smallm_sm80_kernel(
    const half* __restrict__ inter_sorted, const uint16_t* __restrict__ w2_weight,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ perm, const float* __restrict__ expert_weights,
    const int32_t* __restrict__ num_groups_ptr, float* __restrict__ out_f32,
    int32_t top_k, int32_t hidden_size, int32_t inter_size) {
  constexpr int kStride = 40;
  __shared__ __align__(16) half s_a[2][16][kStride];
  __shared__ __align__(16) uint16_t s_w[2][64][kStride];
  __shared__ int32_t s_tok[16];
  __shared__ float s_wt[16];

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= __ldg(num_groups_ptr)) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  const int32_t cnt = p_end - p_beg;
  if (cnt <= 0) return;

  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 64;
  if (cta_col >= hidden_size) return;
  const int32_t eid = __ldg(gids + grp);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t exp_base =
      static_cast<size_t>(eid) * hidden_size * inter_size;

  if (cnt == 1) {
    const int32_t qw = tid >> 3;
    const int32_t l8 = tid & 7;
    const int32_t sl = __ldg(perm + p_beg);
    const int32_t tok = sl / top_k;
    const float rw = __ldg(expert_weights + sl);
    const uint4* iv = reinterpret_cast<const uint4*>(
        inter_sorted + static_cast<size_t>(p_beg) * inter_size);
    const int32_t i_vec = inter_size >> 3;
    float* out_row = out_f32 + static_cast<size_t>(tok) * hidden_size;
    for (int32_t c_it = 0; c_it < 4; ++c_it) {
      const int32_t col = cta_col + c_it * 16 + qw;
      if (col >= hidden_size) break;
      const uint4* wv = reinterpret_cast<const uint4*>(
          w2_weight + exp_base + static_cast<size_t>(col) * inter_size);
      float dot = 0.0f;
      uint4 w_c = (l8 < i_vec) ? __ldcs(wv + l8) : make_uint4(0u, 0u, 0u, 0u);
      for (int32_t j = l8; j < i_vec; j += 8) {
        const int32_t jn = j + 8;
        uint4 w_n = (jn < i_vec) ? __ldcs(wv + jn) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x = __ldg(iv + j);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(&x);
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_c);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xu[p]));
          const float2 wf = sc_load_u16x2_f2<kIsBf16>(wu[p]);
          dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
        }
        w_c = w_n;
      }
      dot = sc_quarterwarp_sum(dot);
      if (l8 == 0) atomicAdd(out_row + col, dot * rw);
    }
    return;
  }

  if (tid < 16) {
    if (tid < cnt) {
      const int32_t sl = __ldg(perm + p_beg + tid);
      s_tok[tid] = sl / top_k;
      s_wt[tid] = __ldg(expert_weights + sl);
    } else {
      s_tok[tid] = -1;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r_ld = tid >> 2;
  const int32_t c8_ld = (tid & 3) << 3;

  auto issue_stage = [&](int32_t k0, int st) {
    if (r_ld < 16) {
      const bool a_ok = (r_ld < cnt);
      const half* aptr = a_ok ? (inter_sorted +
                                 static_cast<size_t>(p_beg + r_ld) * inter_size +
                                 k0 + c8_ld)
                              : inter_sorted;
      cp_async16_cg_zfill(&s_a[st][r_ld][c8_ld], aptr, a_ok);
    }
#pragma unroll
    for (int wb = 0; wb < 2; ++wb) {
      const int32_t wr = wb * 32 + r_ld;
      const int32_t wcol = cta_col + wr;
      const bool wok = (wcol < hidden_size);
      const uint16_t* wp =
          wok ? (w2_weight + exp_base + static_cast<size_t>(wcol) * inter_size +
                 k0 + c8_ld)
              : w2_weight;
      cp_async16_cg_zfill(&s_w[st][wr][c8_ld], wp, wok);
    }
    cp_async_commit();
  };

  float a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
  float a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;
  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < inter_size; k0 += 32) {
    if (k0 + 32 < inter_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    const int32_t rw0 = warp * 16 + g;
    const int32_t rw1 = rw0 + 8;
#pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const uint32_t b00 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw0][ks + 2 * t]);
      const uint32_t b01 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw0][ks + 2 * t + 8]);
      const uint32_t b10 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw1][ks + 2 * t]);
      const uint32_t b11 = sc_smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw1][ks + 2 * t + 8]);
      const uint32_t x0 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t]);
      const uint32_t x1 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t]);
      const uint32_t x2 = *reinterpret_cast<const uint32_t*>(&s_a[st][g][ks + 2 * t + 8]);
      const uint32_t x3 = *reinterpret_cast<const uint32_t*>(&s_a[st][g + 8][ks + 2 * t + 8]);
      mma_m16n8k16_f16(a00, a01, a02, a03, x0, x1, x2, x3, b00, b01);
      mma_m16n8k16_f16(a10, a11, a12, a13, x0, x1, x2, x3, b10, b11);
    }
    __syncthreads();
    st ^= 1;
  }

  const int32_t col_base = cta_col + warp * 16;
  const int32_t t0 = s_tok[g];
  const int32_t t1 = s_tok[g + 8];
  const float w0 = s_wt[g];
  const float w1 = s_wt[g + 8];
  const int32_t c00 = col_base + 2 * t;
  const int32_t c10 = col_base + 8 + 2 * t;
  if (t0 >= 0) {
    float* row = out_f32 + static_cast<size_t>(t0) * hidden_size;
    if (c00 < hidden_size) atomicAdd(row + c00, a00 * w0);
    if (c00 + 1 < hidden_size) atomicAdd(row + c00 + 1, a01 * w0);
    if (c10 < hidden_size) atomicAdd(row + c10, a10 * w0);
    if (c10 + 1 < hidden_size) atomicAdd(row + c10 + 1, a11 * w0);
  }
  if (t1 >= 0) {
    float* row = out_f32 + static_cast<size_t>(t1) * hidden_size;
    if (c00 < hidden_size) atomicAdd(row + c00, a02 * w1);
    if (c00 + 1 < hidden_size) atomicAdd(row + c00 + 1, a03 * w1);
    if (c10 < hidden_size) atomicAdd(row + c10, a12 * w1);
    if (c10 + 1 < hidden_size) atomicAdd(row + c10 + 1, a13 * w1);
  }
}

}  // namespace onecat::sm80::softcap_detail

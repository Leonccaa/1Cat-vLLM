// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 High-Bandwidth WNA16 MoE (W4A16/W8A16 AWQ/GPTQ,
// SwiGLU & GeGLU): Group-Hoisted LOP3 + half2 __hfma2 Decode & Grouped-Expert
// Turing m16n8k8 TensorCore Multi-Token / Prefill Path.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.
#pragma once

// Included inside anonymous namespace of moe_fp8_sm75.cu after apply_moe_act().

// ============================================================================
// 5a. WNA16 Layout & Branchless LOP3 Dequant Primitives
//     Canonical AWQ_QPN nibble order: [k0,k2,k4,k6, k1,k3,k5,k7]
// ============================================================================

static __device__ __forceinline__ size_t wna16_moe_qpn_offset(
    int row_col, int kc, int k_chunks, int n_weight, int full_tiles) {
  const int rt = row_col >> 5;
  const int rl = row_col & 31;
  return (rt < full_tiles)
             ? ((static_cast<size_t>(rt) * k_chunks + kc) * 32u + rl)
             : (static_cast<size_t>(full_tiles) * k_chunks * 32u +
                static_cast<size_t>(kc) * (n_weight - full_tiles * 32) + rl);
}

static __device__ __forceinline__ half load_wna16_moe_scale_h(
    const half* scales, int col, int g, int n, int ng, bool is_qpn) {
  return __ldg(is_qpn ? (scales + static_cast<size_t>(g) * n + col)
                      : (scales + static_cast<size_t>(col) * ng + g));
}

static __device__ __forceinline__ half load_wna16_moe_zero_h(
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

// Single-LOP3 (AWQ_QPN) / 3-op (ROW_MAJOR) exact pair dequant for 4-bit nibbles.
// `pair_idx` in 0..3 extracts (k_{2p}, k_{2p+1}) into a half2.
// When ZEROS_FP16 == false, `zp_arg = 1024.0 + zp` (exact for integer zero points).
// When ZEROS_FP16 == true,  `zp_arg = zp` (exact even for fractional FP16 zeros).
template <bool ZEROS_FP16, bool IS_QPN>
static __device__ __forceinline__ half2 wna16_moe_pair_u4_unscaled_h2(
    uint32_t word, int32_t pair_idx, half2 k1024_h2, half2 zp_arg) {
  uint32_t u;
  if constexpr (IS_QPN) {
    const uint32_t sw = word >> static_cast<uint32_t>(pair_idx * 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(u)
        : "r"(sw), "n"(0x000F000Fu), "n"(0x64006400u));
#else
    u = (sw & 0x000F000Fu) | 0x64006400u;
#endif
  } else {
    const uint32_t sb = word >> static_cast<uint32_t>(pair_idx * 8);
    u = 0x64006400u | (sb & 0x0Fu) | ((sb & 0xF0u) << 12);
  }
  if constexpr (ZEROS_FP16) {
    return __hsub2(__hsub2(*reinterpret_cast<const half2*>(&u), k1024_h2),
                   zp_arg);
  } else {
    return __hsub2(*reinterpret_cast<const half2*>(&u), zp_arg);
  }
}

template <bool ZEROS_FP16, bool IS_QPN>
static __device__ __forceinline__ half2 wna16_moe_pair_u4_to_h2(
    uint32_t word, int32_t pair_idx, half2 k1024_h2, half2 zp_arg,
    half2 sc_h2) {
  return __hmul2(
      wna16_moe_pair_u4_unscaled_h2<ZEROS_FP16, IS_QPN>(word, pair_idx,
                                                        k1024_h2, zp_arg),
      sc_h2);
}

template <bool ZEROS_FP16, bool IS_QPN>
static __device__ __forceinline__ float wna16_moe_dot8_u4_unscaled_f32(
    uint32_t word, half2 k1024_h2, half2 zp_arg, uint4 av) {
  const half2 w0 =
      wna16_moe_pair_u4_unscaled_h2<ZEROS_FP16, IS_QPN>(word, 0, k1024_h2, zp_arg);
  const half2 w1 =
      wna16_moe_pair_u4_unscaled_h2<ZEROS_FP16, IS_QPN>(word, 1, k1024_h2, zp_arg);
  const half2 w2 =
      wna16_moe_pair_u4_unscaled_h2<ZEROS_FP16, IS_QPN>(word, 2, k1024_h2, zp_arg);
  const half2 w3 =
      wna16_moe_pair_u4_unscaled_h2<ZEROS_FP16, IS_QPN>(word, 3, k1024_h2, zp_arg);
  half2 p = __hmul2(w0, *reinterpret_cast<const half2*>(&av.x));
  p = __hfma2(w1, *reinterpret_cast<const half2*>(&av.y), p);
  p = __hfma2(w2, *reinterpret_cast<const half2*>(&av.z), p);
  p = __hfma2(w3, *reinterpret_cast<const half2*>(&av.w), p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
}

template <bool IS_QPN>
static __device__ __forceinline__ size_t wna16_moe_qw_offset(
    int row_col, int kc, int k_chunks, int n_weight, int full_tiles) {
  if constexpr (IS_QPN) {
    return wna16_moe_qpn_offset(row_col, kc, k_chunks, n_weight, full_tiles);
  } else {
    (void)n_weight;
    (void)full_tiles;
    return static_cast<size_t>(row_col) * k_chunks + kc;
  }
}

static __device__ __forceinline__ float load_wna16_scale(
    const half* scales, int col, int g, int n, int ng, bool is_qpn) {
  return __half2float(load_wna16_moe_scale_h(scales, col, g, n, ng, is_qpn));
}

static __device__ __forceinline__ float load_wna16_zero(
    const void* qzeros, int col, int g, int n, int ng, int bits, bool has_zero,
    bool zeros_fp16, bool is_qpn) {
  return __half2float(load_wna16_moe_zero_h(qzeros, col, g, n, ng, bits,
                                            has_zero, zeros_fp16, is_qpn));
}

template <bool IS_4BIT, bool IS_QPN>
static __device__ __forceinline__ float wna16_chunk8_dot_f32(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, const half* __restrict__ a_row,
    int row_col, int kc, int n_weight, int k_chunks, int eff_group, int ng,
    bool has_zero, bool zeros_fp16) {
  const int g = (kc * 8) / eff_group;
  const float sc = load_wna16_scale(scales, row_col, g, n_weight, ng, IS_QPN);
  const float zp = load_wna16_zero(qzeros, row_col, g, n_weight, ng,
                                   IS_4BIT ? 4 : 8, has_zero, zeros_fp16,
                                   IS_QPN);
  const half2 zp_h2 = __float2half2_rn(zp);
  constexpr uint32_t kExp = 0x64006400u;  // Exact FP16 1024.0
  const half2 k1024 = *reinterpret_cast<const half2*>(&kExp);

  const uint4 av = __ldg(reinterpret_cast<const uint4*>(a_row + kc * 8));
  const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&av.w));

  const int full_tiles = n_weight >> 5;
  const size_t off =
      IS_QPN ? wna16_moe_qpn_offset(row_col, kc, k_chunks, n_weight, full_tiles)
             : (static_cast<size_t>(row_col) * k_chunks + kc);

  uint32_t p0, p1, p2, p3;
  if constexpr (IS_4BIT) {
    const uint32_t w = __ldcs(static_cast<const uint32_t*>(qweight) + off);
    if constexpr (IS_QPN) {
      p0 = kExp | (w & 0x000F000Fu);
      p1 = kExp | ((w >> 4) & 0x000F000Fu);
      p2 = kExp | ((w >> 8) & 0x000F000Fu);
      p3 = kExp | ((w >> 12) & 0x000F000Fu);
    } else {
      p0 = kExp | (w & 0x0Fu) | (((w >> 4) & 0x0Fu) << 16);
      p1 = kExp | ((w >> 8) & 0x0Fu) | (((w >> 12) & 0x0Fu) << 16);
      p2 = kExp | ((w >> 16) & 0x0Fu) | (((w >> 20) & 0x0Fu) << 16);
      p3 = kExp | ((w >> 24) & 0x0Fu) | (((w >> 28) & 0x0Fu) << 16);
    }
  } else {
    const uint2 w = __ldcs(static_cast<const uint2*>(qweight) + off);
    p0 = __byte_perm(w.x, 0x64646464u, 0x5140u);
    p1 = __byte_perm(w.x, 0x64646464u, 0x7362u);
    p2 = __byte_perm(w.y, 0x64646464u, 0x5140u);
    p3 = __byte_perm(w.y, 0x64646464u, 0x7362u);
  }
  const float2 w0 = __half22float2(
      __hsub2(__hsub2(*reinterpret_cast<const half2*>(&p0), k1024), zp_h2));
  const float2 w1 = __half22float2(
      __hsub2(__hsub2(*reinterpret_cast<const half2*>(&p1), k1024), zp_h2));
  const float2 w2 = __half22float2(
      __hsub2(__hsub2(*reinterpret_cast<const half2*>(&p2), k1024), zp_h2));
  const float2 w3 = __half22float2(
      __hsub2(__hsub2(*reinterpret_cast<const half2*>(&p3), k1024), zp_h2));
  const float d = fmaf(
      w0.x, a0.x,
      fmaf(w0.y, a0.y,
           fmaf(w1.x, a1.x,
                fmaf(w1.y, a1.y,
                     fmaf(w2.x, a2.x,
                          fmaf(w2.y, a2.y,
                               fmaf(w3.x, a3.x, w3.y * a3.y)))))));
  return d * sc;
}

// ============================================================================
// 5b. High-Bandwidth Group-Hoisted 8-Warp W4A16 AWQ_QPN Decode Kernels (M < 8)
//     Hoists scale & zero once per group (16x fewer loads at G=128), uses LOP3
//     + half2 __hfma2, and splits groups/chunks so all 8 warps stay active even
//     when ng < 8 (e.g. Qwen3.6 TP2/TP4 W2 with I=256/128, G=128).
// ============================================================================

template <bool ZEROS_FP16, bool IS_QPN>
__global__ __launch_bounds__(256, 2) void moe_wna16_w13_qpn4_sm75_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_slots, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, int32_t eff_group, int32_t ng, bool has_zero,
    float swiglu_limit, OnecatMoeActivation act, size_t qw_stride,
    size_t sc_stride, size_t qz_stride) {
  constexpr int kWarps = 8;
  __shared__ float s_g[kWarps][32];
  __shared__ float s_u[kWarps][32];

  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= num_slots) return;
  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 32 + lane;
  const bool col_ok = (col < inter_size);

  const int32_t tok = slot / top_k;
  const int32_t n_full = 2 * inter_size;
  const int32_t full_tiles = n_full >> 5;
  const int32_t k_chunks = hidden_size >> 3;
  const int32_t chunks_per_g = eff_group >> 3;
  const uint4* a_row = reinterpret_cast<const uint4*>(
      hidden_states + static_cast<size_t>(tok) * hidden_size);
  const uint32_t* e_qw =
      reinterpret_cast<const uint32_t*>(w13_qw + static_cast<size_t>(e) * qw_stride);
  const half* e_sc =
      reinterpret_cast<const half*>(w13_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz = (has_zero && w13_qz != nullptr)
                         ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;

  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024_h2 = *reinterpret_cast<const half2*>(&k1024u);
  const int32_t ucol = col + inter_size;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  if (col_ok) {
    int32_t g_step = 8, j_step = 1, gw = warp, jw = 0;
    if (ng < 8) {
      if (ng >= 4) {
        g_step = 4; j_step = 2; gw = warp >> 1; jw = warp & 1;
      } else if (ng >= 2) {
        g_step = 2; j_step = 4; gw = warp >> 2; jw = warp & 3;
      } else {
        g_step = 1; j_step = 8; gw = 0; jw = warp;
      }
    }
    for (int32_t g = gw; g < ng; g += g_step) {
      const float scg_f =
          __half2float(load_wna16_moe_scale_h(e_sc, col, g, n_full, ng, IS_QPN));
      const float scu_f =
          __half2float(load_wna16_moe_scale_h(e_sc, ucol, g, n_full, ng, IS_QPN));
      const half2 zpg2 = __half2half2(load_wna16_moe_zero_h(
          e_qz, col, g, n_full, ng, 4, has_zero, ZEROS_FP16, IS_QPN));
      const half2 zpu2 = __half2half2(load_wna16_moe_zero_h(
          e_qz, ucol, g, n_full, ng, 4, has_zero, ZEROS_FP16, IS_QPN));
      const half2 zpg_arg = ZEROS_FP16 ? zpg2 : __hadd2(k1024_h2, zpg2);
      const half2 zpu_arg = ZEROS_FP16 ? zpu2 : __hadd2(k1024_h2, zpu2);

      const int32_t kc_base = g * chunks_per_g;
      float gg = 0.0f;
      float gu = 0.0f;
      for (int32_t j = jw; j < chunks_per_g; j += j_step) {
        const int32_t kc = kc_base + j;
        const uint4 av = __ldg(a_row + kc);
        const uint32_t wg = __ldcs(
            e_qw +
            wna16_moe_qw_offset<IS_QPN>(col, kc, k_chunks, n_full, full_tiles));
        const uint32_t wu = __ldcs(
            e_qw +
            wna16_moe_qw_offset<IS_QPN>(ucol, kc, k_chunks, n_full, full_tiles));
        gg += wna16_moe_dot8_u4_unscaled_f32<ZEROS_FP16, IS_QPN>(wg, k1024_h2,
                                                                 zpg_arg, av);
        gu += wna16_moe_dot8_u4_unscaled_f32<ZEROS_FP16, IS_QPN>(wu, k1024_h2,
                                                                 zpu_arg, av);
      }
      acc_g = fmaf(gg, scg_f, acc_g);
      acc_u = fmaf(gu, scu_f, acc_u);
    }
  }

  s_g[warp][lane] = acc_g;
  s_u[warp][lane] = acc_u;
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float gv = ((s_g[0][lane] + s_g[1][lane]) +
                      (s_g[2][lane] + s_g[3][lane])) +
                     ((s_g[4][lane] + s_g[5][lane]) +
                      (s_g[6][lane] + s_g[7][lane]));
    const float uv = ((s_u[0][lane] + s_u[1][lane]) +
                      (s_u[2][lane] + s_u[3][lane])) +
                     ((s_u[4][lane] + s_u[5][lane]) +
                      (s_u[6][lane] + s_u[7][lane]));
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half_rn(apply_moe_act(gv, uv, swiglu_limit, act));
  }
}

template <bool ZEROS_FP16, bool IS_QPN>
__global__ __launch_bounds__(256, 3) void moe_wna16_w2_qpn4_sm75_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, half* __restrict__ output,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, int32_t eff_group, int32_t ng, bool has_zero,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kWarps = 8;
  __shared__ float s_acc[kWarps][32];

  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens) return;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 32 + lane;
  const bool col_ok = (col < hidden_size);
  const int32_t full_tiles = hidden_size >> 5;
  const int32_t k_chunks = inter_size >> 3;
  const int32_t chunks_per_g = eff_group >> 3;

  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024_h2 = *reinterpret_cast<const half2*>(&k1024u);

  int32_t g_step = 8, j_step = 1, gw = warp, jw = 0;
  if (ng < 8) {
    if (ng >= 4) {
      g_step = 4; j_step = 2; gw = warp >> 1; jw = warp & 1;
    } else if (ng >= 2) {
      g_step = 2; j_step = 4; gw = warp >> 2; jw = warp & 3;
    } else {
      g_step = 1; j_step = 8; gw = 0; jw = warp;
    }
  }

  float total = 0.0f;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const int32_t slot = tok * top_k + ki;
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) continue;
    float wt = __ldg(expert_weights + slot);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const uint4* a_row = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(slot) * inter_size);
    const uint32_t* e_qw = reinterpret_cast<const uint32_t*>(
        w2_qw + static_cast<size_t>(e) * qw_stride);
    const half* e_sc = reinterpret_cast<const half*>(
        w2_sc + static_cast<size_t>(e) * sc_stride);
    const void* e_qz = (has_zero && w2_qz != nullptr)
                           ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                           : nullptr;
    float acc = 0.0f;
    if (col_ok) {
      for (int32_t g = gw; g < ng; g += g_step) {
        const float sc_f = __half2float(
            load_wna16_moe_scale_h(e_sc, col, g, hidden_size, ng, IS_QPN));
        const half2 zp2 = __half2half2(load_wna16_moe_zero_h(
            e_qz, col, g, hidden_size, ng, 4, has_zero, ZEROS_FP16, IS_QPN));
        const half2 zp_arg = ZEROS_FP16 ? zp2 : __hadd2(k1024_h2, zp2);
        const int32_t kc_base = g * chunks_per_g;
        float ga = 0.0f;
        for (int32_t j = jw; j < chunks_per_g; j += j_step) {
          const int32_t kc = kc_base + j;
          const uint4 av = __ldg(a_row + kc);
          const uint32_t w = __ldcs(
              e_qw + wna16_moe_qw_offset<IS_QPN>(col, kc, k_chunks, hidden_size,
                                                 full_tiles));
          ga += wna16_moe_dot8_u4_unscaled_f32<ZEROS_FP16, IS_QPN>(w, k1024_h2,
                                                                   zp_arg, av);
        }
        acc = fmaf(ga, sc_f, acc);
      }
    }
    total = fmaf(acc, wt, total);
  }

  s_acc[warp][lane] = total;
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float v = ((s_acc[0][lane] + s_acc[1][lane]) +
                     (s_acc[2][lane] + s_acc[3][lane])) +
                    ((s_acc[4][lane] + s_acc[5][lane]) +
                     (s_acc[6][lane] + s_acc[7][lane]));
    output[static_cast<size_t>(tok) * hidden_size + col] = __float2half_rn(v);
  }
}

// ============================================================================
// 5c. Generic WNA16 MoE Fallback (ROW_MAJOR or 8-bit WNA16)
// ============================================================================

template <bool IS_4BIT, bool IS_QPN>
__global__ __launch_bounds__(128, 4) void moe_wna16_w13_sm75_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_slots, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, int32_t eff_group, int32_t ng, bool has_zero,
    bool zeros_fp16, float swiglu_limit, OnecatMoeActivation act,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kWarps = 4;
  __shared__ float s_g[kWarps][32];
  __shared__ float s_u[kWarps][32];

  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= num_slots) return;
  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) return;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 32 + lane;
  const bool col_ok = (col < inter_size);

  const int32_t tok = slot / top_k;
  const int32_t n_full = 2 * inter_size;
  const int32_t k_chunks = hidden_size >> 3;
  const half* x_row = hidden_states + static_cast<size_t>(tok) * hidden_size;
  const void* e_qw = w13_qw + static_cast<size_t>(e) * qw_stride;
  const half* e_sc =
      reinterpret_cast<const half*>(w13_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz = (has_zero && w13_qz != nullptr)
                         ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;

  float acc_g = 0.0f, acc_u = 0.0f;
  for (int32_t kc = warp; col_ok && kc < k_chunks; kc += kWarps) {
    acc_g += wna16_chunk8_dot_f32<IS_4BIT, IS_QPN>(
        e_qw, e_sc, e_qz, x_row, col, kc, n_full, k_chunks, eff_group, ng,
        has_zero, zeros_fp16);
    acc_u += wna16_chunk8_dot_f32<IS_4BIT, IS_QPN>(
        e_qw, e_sc, e_qz, x_row, col + inter_size, kc, n_full, k_chunks,
        eff_group, ng, has_zero, zeros_fp16);
  }
  s_g[warp][lane] = acc_g;
  s_u[warp][lane] = acc_u;
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float gv = s_g[0][lane] + s_g[1][lane] + s_g[2][lane] + s_g[3][lane];
    const float uv = s_u[0][lane] + s_u[1][lane] + s_u[2][lane] + s_u[3][lane];
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half_rn(apply_moe_act(gv, uv, swiglu_limit, act));
  }
}

template <bool IS_4BIT, bool IS_QPN>
__global__ __launch_bounds__(128, 4) void moe_wna16_w2_sm75_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, half* __restrict__ output,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, int32_t eff_group, int32_t ng, bool has_zero,
    bool zeros_fp16, size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];

  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens) return;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 32 + lane;
  const bool col_ok = (col < hidden_size);
  const int32_t k_chunks = inter_size >> 3;

  float total = 0.0f;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const int32_t slot = tok * top_k + ki;
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) continue;
    float wt = __ldg(expert_weights + slot);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const half* a_row = inter_slots + static_cast<size_t>(slot) * inter_size;
    const void* e_qw = w2_qw + static_cast<size_t>(e) * qw_stride;
    const half* e_sc = reinterpret_cast<const half*>(
        w2_sc + static_cast<size_t>(e) * sc_stride);
    const void* e_qz = (has_zero && w2_qz != nullptr)
                           ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                           : nullptr;
    float acc = 0.0f;
    for (int32_t kc = warp; col_ok && kc < k_chunks; kc += kWarps) {
      acc += wna16_chunk8_dot_f32<IS_4BIT, IS_QPN>(
          e_qw, e_sc, e_qz, a_row, col, kc, hidden_size, k_chunks, eff_group,
          ng, has_zero, zeros_fp16);
    }
    total = fmaf(acc, wt, total);
  }
  s_acc[warp][lane] = total;
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float v =
        s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane];
    output[static_cast<size_t>(tok) * hidden_size + col] = __float2half_rn(v);
  }
}

// ============================================================================
// 5d. Grouped-Expert Turing m16n8k8 TensorCore W4A16 AWQ_QPN Path (M >= 8)
//     Zero dynamic malloc (all scratch carved from desc->workspace).
//     Reads each active expert's WNA16 weights ONCE per 16 or 32 tokens!
// ============================================================================

struct MoeWna16TileDesc {
  int32_t expert;
  int32_t beg;
  int32_t cnt;
};

__global__ __launch_bounds__(256, 4) void moe_wna16_count_experts_sm75_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ counts,
    int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(ids + idx);
    if (e >= 0 && e < num_experts) atomicAdd(counts + e, 1);
  }
}

__global__ __launch_bounds__(256, 2) void moe_wna16_build_tiles_sm75_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ cursors,
    MoeWna16TileDesc* __restrict__ tiles, int32_t* __restrict__ num_tiles_out,
    int32_t num_experts, int32_t bm) {
  __shared__ int32_t s_cnt[1024];
  __shared__ int32_t s_off[1025];
  __shared__ int32_t s_toff[1025];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t e = tid; e < num_experts; e += 256) s_cnt[e] = counts[e];
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0, tacc = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      s_off[e] = acc;
      s_toff[e] = tacc;
      const int32_t c = s_cnt[e];
      acc += c;
      tacc += (c + bm - 1) / bm;
    }
    s_off[num_experts] = acc;
    s_toff[num_experts] = tacc;
    *num_tiles_out = tacc;
  }
  __syncthreads();
  for (int32_t e = tid; e < num_experts; e += 256) {
    const int32_t off = s_off[e];
    const int32_t c = s_cnt[e];
    cursors[e] = off;
    const int32_t tb = s_toff[e];
    const int32_t nt = (c + bm - 1) / bm;
    for (int32_t j = 0; j < nt; ++j) {
      const int32_t rem = c - j * bm;
      tiles[tb + j] = MoeWna16TileDesc{e, off + j * bm, (rem < bm) ? rem : bm};
    }
  }
}

__global__ __launch_bounds__(256, 4) void moe_wna16_scatter_perm_sm75_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ perm, int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(ids + idx);
    if (e >= 0 && e < num_experts) {
      const int32_t pos = atomicAdd(cursors + e, 1);
      perm[pos] = idx;
    }
  }
}

// Warp-level m16n8k8 group-hoisted W4A16 helper (AWQ_QPN & ROW_MAJOR):
// computes 16 rows x 32 cols for one quantization group [kc_beg, kc_end).
template <bool ZEROS_FP16, bool IS_QPN>
static __device__ __forceinline__ void wna16_tc_run_group_16x32(
    const uint32_t* __restrict__ e_qw, const half* __restrict__ e_sc,
    const void* __restrict__ e_qz, const half* __restrict__ a_r0,
    const half* __restrict__ a_r1, bool r0_ok, bool r1_ok, int32_t c_col,
    bool load_ok, int32_t kc_beg, int32_t kc_end, int32_t g_idx,
    int32_t k_chunks, int32_t n_weight, int32_t full_tiles, int32_t ng,
    bool has_zero, int32_t g_id, int32_t t_id, half2 k1024_h2, float& c00,
    float& c01, float& c02, float& c03, float& c10, float& c11, float& c12,
    float& c13, float& c20, float& c21, float& c22, float& c23, float& c30,
    float& c31, float& c32, float& c33) {
  uint32_t sc_lane = 0u, zp_lane = 0u;
  if (load_ok) {
    const half2 sch = __half2half2(
        load_wna16_moe_scale_h(e_sc, c_col, g_idx, n_weight, ng, IS_QPN));
    const half2 zph = __half2half2(load_wna16_moe_zero_h(
        e_qz, c_col, g_idx, n_weight, ng, 4, has_zero, ZEROS_FP16, IS_QPN));
    const half2 zp_arg = ZEROS_FP16 ? zph : __hadd2(k1024_h2, zph);
    sc_lane = *reinterpret_cast<const uint32_t*>(&sch);
    zp_lane = *reinterpret_cast<const uint32_t*>(&zp_arg);
  }
  const uint32_t sc0_u = __shfl_sync(0xffffffffu, sc_lane, g_id);
  const uint32_t zp0_u = __shfl_sync(0xffffffffu, zp_lane, g_id);
  const uint32_t sc1_u = __shfl_sync(0xffffffffu, sc_lane, 8 + g_id);
  const uint32_t zp1_u = __shfl_sync(0xffffffffu, zp_lane, 8 + g_id);
  const uint32_t sc2_u = __shfl_sync(0xffffffffu, sc_lane, 16 + g_id);
  const uint32_t zp2_u = __shfl_sync(0xffffffffu, zp_lane, 16 + g_id);
  const uint32_t sc3_u = __shfl_sync(0xffffffffu, sc_lane, 24 + g_id);
  const uint32_t zp3_u = __shfl_sync(0xffffffffu, zp_lane, 24 + g_id);

  const half2 sc0 = *reinterpret_cast<const half2*>(&sc0_u);
  const half2 zp0 = *reinterpret_cast<const half2*>(&zp0_u);
  const half2 sc1 = *reinterpret_cast<const half2*>(&sc1_u);
  const half2 zp1 = *reinterpret_cast<const half2*>(&zp1_u);
  const half2 sc2 = *reinterpret_cast<const half2*>(&sc2_u);
  const half2 zp2 = *reinterpret_cast<const half2*>(&zp2_u);
  const half2 sc3 = *reinterpret_cast<const half2*>(&sc3_u);
  const half2 zp3 = *reinterpret_cast<const half2*>(&zp3_u);

  for (int32_t kc = kc_beg; kc < kc_end; ++kc) {
    const int32_t k_off = kc * 8 + 2 * t_id;
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off)) : 0u;
    const uint32_t a1 =
        r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off)) : 0u;
    const uint32_t w4_lane =
        load_ok ? __ldg(e_qw + wna16_moe_qw_offset<IS_QPN>(
                                   c_col, kc, k_chunks, n_weight, full_tiles))
                : 0u;
    const half2 h0 = wna16_moe_pair_u4_to_h2<ZEROS_FP16, IS_QPN>(
        __shfl_sync(0xffffffffu, w4_lane, g_id), t_id, k1024_h2, zp0, sc0);
    const half2 h1 = wna16_moe_pair_u4_to_h2<ZEROS_FP16, IS_QPN>(
        __shfl_sync(0xffffffffu, w4_lane, 8 + g_id), t_id, k1024_h2, zp1, sc1);
    const half2 h2 = wna16_moe_pair_u4_to_h2<ZEROS_FP16, IS_QPN>(
        __shfl_sync(0xffffffffu, w4_lane, 16 + g_id), t_id, k1024_h2, zp2, sc2);
    const half2 h3 = wna16_moe_pair_u4_to_h2<ZEROS_FP16, IS_QPN>(
        __shfl_sync(0xffffffffu, w4_lane, 24 + g_id), t_id, k1024_h2, zp3, sc3);
    onecat::sm75::mma_m16n8k8_f16_f32(
        c00, c01, c02, c03, a0, a1, *reinterpret_cast<const uint32_t*>(&h0));
    onecat::sm75::mma_m16n8k8_f16_f32(
        c10, c11, c12, c13, a0, a1, *reinterpret_cast<const uint32_t*>(&h1));
    onecat::sm75::mma_m16n8k8_f16_f32(
        c20, c21, c22, c23, a0, a1, *reinterpret_cast<const uint32_t*>(&h2));
    onecat::sm75::mma_m16n8k8_f16_f32(
        c30, c31, c32, c33, a0, a1, *reinterpret_cast<const uint32_t*>(&h3));
  }
}

// Grouped Turing m16n8k8 TC W4A16 W13 + SwiGLU/GeGLU (AWQ_QPN & ROW_MAJOR)
//   4 warps (128 threads), BN_half = 32 cols, SMEM ~8.3 KiB, <= 72 regs, lmem == 0B:
//   - kBM == 16: Warps 0,1 = Gate (split-K x2), Warps 2,3 = Up (split-K x2).
//   - kBM == 32: Warp 0,1 = Gate (rows 0..15 / 16..31), Warp 2,3 = Up (0..15 / 16..31).
template <int kBM, bool ZEROS_FP16, bool IS_QPN>
__global__ __launch_bounds__(128, 4) void moe_wna16_qpn_w13_tc_sm75_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ perm,
    const MoeWna16TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t top_k, int32_t hidden_size, int32_t inter_size, int32_t eff_group,
    int32_t ng, bool has_zero, float swiglu_limit, OnecatMoeActivation act,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeWna16TileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * 32;
  if (col_base >= inter_size) return;

  __shared__ float s_red[4][16][32];
  __shared__ int32_t s_tok[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t is_up = warp >> 1;
  const int32_t sub = warp & 1;

  if (tid < kBM) {
    s_tok[tid] = (tid < cnt) ? (__ldg(perm + beg + tid) / top_k) : -1;
  }
  __syncthreads();

  const int32_t m_off = (kBM == 32) ? (sub * 16) : 0;
  const int32_t r0_loc = m_off + g_id;
  const int32_t r1_loc = r0_loc + 8;
  const bool r0_ok = (r0_loc < cnt);
  const bool r1_ok = (r1_loc < cnt);
  const half* a_r0 =
      hidden_states +
      static_cast<size_t>(r0_ok ? s_tok[r0_loc] : 0) * hidden_size;
  const half* a_r1 =
      hidden_states +
      static_cast<size_t>(r1_ok ? s_tok[r1_loc] : 0) * hidden_size;

  const int32_t n_full = 2 * inter_size;
  const int32_t full_tiles = n_full >> 5;
  const int32_t k_chunks = hidden_size >> 3;
  const int32_t chunks_per_g = eff_group >> 3;
  const bool load_ok = (col_base + lane < inter_size);
  const int32_t c_col = col_base + lane + (is_up ? inter_size : 0);

  const uint32_t* e_qw = reinterpret_cast<const uint32_t*>(
      w13_qw + static_cast<size_t>(e) * qw_stride);
  const half* e_sc =
      reinterpret_cast<const half*>(w13_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz = (has_zero && w13_qz != nullptr)
                         ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;

  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024_h2 = *reinterpret_cast<const half2*>(&k1024u);

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
  float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;

  if constexpr (kBM == 32) {
    for (int32_t g = 0; g < ng; ++g) {
      const int32_t kcb = g * chunks_per_g;
      wna16_tc_run_group_16x32<ZEROS_FP16, IS_QPN>(
          e_qw, e_sc, e_qz, a_r0, a_r1, r0_ok, r1_ok, c_col, load_ok, kcb,
          kcb + chunks_per_g, g, k_chunks, n_full, full_tiles, ng, has_zero,
          g_id, t_id, k1024_h2, c00, c01, c02, c03, c10, c11, c12, c13, c20,
          c21, c22, c23, c30, c31, c32, c33);
    }
  } else {
    if (ng >= 2) {
      for (int32_t g = sub; g < ng; g += 2) {
        const int32_t kcb = g * chunks_per_g;
        wna16_tc_run_group_16x32<ZEROS_FP16, IS_QPN>(
            e_qw, e_sc, e_qz, a_r0, a_r1, r0_ok, r1_ok, c_col, load_ok, kcb,
            kcb + chunks_per_g, g, k_chunks, n_full, full_tiles, ng, has_zero,
            g_id, t_id, k1024_h2, c00, c01, c02, c03, c10, c11, c12, c13, c20,
            c21, c22, c23, c30, c31, c32, c33);
      }
    } else {
      const int32_t mid = chunks_per_g >> 1;
      wna16_tc_run_group_16x32<ZEROS_FP16, IS_QPN>(
          e_qw, e_sc, e_qz, a_r0, a_r1, r0_ok, r1_ok, c_col, load_ok,
          sub ? mid : 0, sub ? chunks_per_g : mid, 0, k_chunks, n_full,
          full_tiles, ng, has_zero, g_id, t_id, k1024_h2, c00, c01, c02, c03,
          c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
    }
  }

  s_red[warp][g_id][2 * t_id] = c00;
  s_red[warp][g_id][2 * t_id + 1] = c01;
  s_red[warp][g_id + 8][2 * t_id] = c02;
  s_red[warp][g_id + 8][2 * t_id + 1] = c03;
  s_red[warp][g_id][8 + 2 * t_id] = c10;
  s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
  s_red[warp][g_id + 8][8 + 2 * t_id] = c12;
  s_red[warp][g_id + 8][8 + 2 * t_id + 1] = c13;
  s_red[warp][g_id][16 + 2 * t_id] = c20;
  s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
  s_red[warp][g_id + 8][16 + 2 * t_id] = c22;
  s_red[warp][g_id + 8][16 + 2 * t_id + 1] = c23;
  s_red[warp][g_id][24 + 2 * t_id] = c30;
  s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
  s_red[warp][g_id + 8][24 + 2 * t_id] = c32;
  s_red[warp][g_id + 8][24 + 2 * t_id + 1] = c33;
  __syncthreads();

  const int32_t col = col_base + lane;
  if (col < inter_size) {
    for (int32_t r = warp; r < cnt; r += 4) {
      float gv, uv;
      if constexpr (kBM == 32) {
        const int32_t mh = r >> 4;
        const int32_t rl = r & 15;
        gv = s_red[mh][rl][lane];
        uv = s_red[2 + mh][rl][lane];
      } else {
        gv = s_red[0][r][lane] + s_red[1][r][lane];
        uv = s_red[2][r][lane] + s_red[3][r][lane];
      }
      inter_sorted[static_cast<size_t>(beg + r) * inter_size + col] =
          __float2half_rn(apply_moe_act(gv, uv, swiglu_limit, act));
    }
  }
}

// Grouped Turing m16n8k8 TC W4A16 W2 (AWQ_QPN & ROW_MAJOR)
//   4 warps (128 threads), BN = 64 cols, <= 72 regs, lmem == 0B:
//   - kBM == 16: 2 N-warps (32 cols each) x 2 K-split warps, SMEM ~8.3 KiB.
//   - kBM == 32: 2 N-warps (32 cols each) x 2 M-warps (16 rows each), 128 B SMEM!
template <int kBM, bool ZEROS_FP16, bool IS_QPN>
__global__ __launch_bounds__(128, 4) void moe_wna16_qpn_w2_tc_sm75_kernel(
    const half* __restrict__ inter_sorted, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ perm,
    const MoeWna16TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ out_slots,
    int32_t hidden_size, int32_t inter_size, int32_t eff_group, int32_t ng,
    bool has_zero, size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeWna16TileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_block_base = static_cast<int32_t>(blockIdx.x) * 64;
  if (n_block_base >= hidden_size) return;

  __shared__ float s_red[(kBM == 16) ? 4 : 1][(kBM == 16) ? 16 : 1][32];
  __shared__ int32_t s_slot[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t nw = warp >> 1;
  const int32_t sub = warp & 1;

  if (tid < kBM) {
    s_slot[tid] = (tid < cnt) ? __ldg(perm + beg + tid) : -1;
  }
  __syncthreads();

  const int32_t col_base = n_block_base + nw * 32;
  const bool warp_n_ok = (col_base < hidden_size);
  const bool load_ok = (col_base + lane < hidden_size);
  const int32_t c_col = col_base + lane;

  const int32_t m_off = (kBM == 32) ? (sub * 16) : 0;
  const int32_t r0_loc = m_off + g_id;
  const int32_t r1_loc = r0_loc + 8;
  const bool r0_ok = (r0_loc < cnt);
  const bool r1_ok = (r1_loc < cnt);
  const half* a_r0 =
      inter_sorted +
      static_cast<size_t>(beg + (r0_ok ? r0_loc : 0)) * inter_size;
  const half* a_r1 =
      inter_sorted +
      static_cast<size_t>(beg + (r1_ok ? r1_loc : 0)) * inter_size;

  const int32_t full_tiles = hidden_size >> 5;
  const int32_t k_chunks = inter_size >> 3;
  const int32_t chunks_per_g = eff_group >> 3;

  const uint32_t* e_qw = reinterpret_cast<const uint32_t*>(
      w2_qw + static_cast<size_t>(e) * qw_stride);
  const half* e_sc =
      reinterpret_cast<const half*>(w2_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz = (has_zero && w2_qz != nullptr)
                         ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;

  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024_h2 = *reinterpret_cast<const half2*>(&k1024u);

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
  float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;

  if (warp_n_ok) {
    if constexpr (kBM == 32) {
      for (int32_t g = 0; g < ng; ++g) {
        const int32_t kcb = g * chunks_per_g;
        wna16_tc_run_group_16x32<ZEROS_FP16, IS_QPN>(
            e_qw, e_sc, e_qz, a_r0, a_r1, r0_ok, r1_ok, c_col, load_ok, kcb,
            kcb + chunks_per_g, g, k_chunks, hidden_size, full_tiles, ng,
            has_zero, g_id, t_id, k1024_h2, c00, c01, c02, c03, c10, c11, c12,
            c13, c20, c21, c22, c23, c30, c31, c32, c33);
      }
    } else {
      if (ng >= 2) {
        for (int32_t g = sub; g < ng; g += 2) {
          const int32_t kcb = g * chunks_per_g;
          wna16_tc_run_group_16x32<ZEROS_FP16, IS_QPN>(
              e_qw, e_sc, e_qz, a_r0, a_r1, r0_ok, r1_ok, c_col, load_ok, kcb,
              kcb + chunks_per_g, g, k_chunks, hidden_size, full_tiles, ng,
              has_zero, g_id, t_id, k1024_h2, c00, c01, c02, c03, c10, c11, c12,
              c13, c20, c21, c22, c23, c30, c31, c32, c33);
        }
      } else {
        const int32_t mid = chunks_per_g >> 1;
        wna16_tc_run_group_16x32<ZEROS_FP16, IS_QPN>(
            e_qw, e_sc, e_qz, a_r0, a_r1, r0_ok, r1_ok, c_col, load_ok,
            sub ? mid : 0, sub ? chunks_per_g : mid, 0, k_chunks, hidden_size,
            full_tiles, ng, has_zero, g_id, t_id, k1024_h2, c00, c01, c02, c03,
            c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
      }
    }
  }

  if constexpr (kBM == 32) {
    if (!warp_n_ok) return;
    const int32_t sl0 = r0_ok ? s_slot[r0_loc] : -1;
    const int32_t sl1 = r1_ok ? s_slot[r1_loc] : -1;
    auto emit_cb = [&](int32_t cb, float v0, float v1, float v2, float v3) {
      const int32_t col = col_base + cb * 8 + 2 * t_id;
      if (col >= hidden_size) return;
      if (sl0 >= 0) {
        *reinterpret_cast<half2*>(
            out_slots + static_cast<size_t>(sl0) * hidden_size + col) =
            __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
      }
      if (sl1 >= 0) {
        *reinterpret_cast<half2*>(
            out_slots + static_cast<size_t>(sl1) * hidden_size + col) =
            __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
      }
    };
    emit_cb(0, c00, c01, c02, c03);
    emit_cb(1, c10, c11, c12, c13);
    emit_cb(2, c20, c21, c22, c23);
    emit_cb(3, c30, c31, c32, c33);
  } else {
    s_red[warp][g_id][2 * t_id] = c00;
    s_red[warp][g_id][2 * t_id + 1] = c01;
    s_red[warp][g_id + 8][2 * t_id] = c02;
    s_red[warp][g_id + 8][2 * t_id + 1] = c03;
    s_red[warp][g_id][8 + 2 * t_id] = c10;
    s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
    s_red[warp][g_id + 8][8 + 2 * t_id] = c12;
    s_red[warp][g_id + 8][8 + 2 * t_id + 1] = c13;
    s_red[warp][g_id][16 + 2 * t_id] = c20;
    s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
    s_red[warp][g_id + 8][16 + 2 * t_id] = c22;
    s_red[warp][g_id + 8][16 + 2 * t_id + 1] = c23;
    s_red[warp][g_id][24 + 2 * t_id] = c30;
    s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
    s_red[warp][g_id + 8][24 + 2 * t_id] = c32;
    s_red[warp][g_id + 8][24 + 2 * t_id + 1] = c33;
    __syncthreads();

    if (load_ok) {
      const int32_t w0 = nw * 2;
      for (int32_t r = sub; r < cnt; r += 2) {
        const int32_t sl = s_slot[r];
        if (sl >= 0) {
          const float v = s_red[w0][r][lane] + s_red[w0 + 1][r][lane];
          out_slots[static_cast<size_t>(sl) * hidden_size + c_col] =
              __float2half_rn(v);
        }
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void moe_wna16_scatter_reduce_sm75_kernel(
    const half* __restrict__ out_slots, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, half* __restrict__ output,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col =
      (static_cast<int32_t>(blockIdx.x) * 128 +
       static_cast<int32_t>(threadIdx.x)) *
      2;
  if (tok >= num_tokens || col >= hidden_size) return;

  float a0 = 0.0f, a1 = 0.0f;
  const int32_t slot0 = tok * top_k;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const int32_t sl = slot0 + ki;
    const int32_t e = __ldg(expert_ids + sl);
    if (e < 0 || e >= num_experts) continue;
    float wt = __ldg(expert_weights + sl);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const half2 v = *reinterpret_cast<const half2*>(
        out_slots + static_cast<size_t>(sl) * hidden_size + col);
    const float2 vf = __half22float2(v);
    a0 = fmaf(vf.x, wt, a0);
    a1 = fmaf(vf.y, wt, a1);
  }
  *reinterpret_cast<half2*>(output + static_cast<size_t>(tok) * hidden_size +
                            col) =
      __halves2half2(__float2half_rn(a0), __float2half_rn(a1));
}

static OnecatStatus launch_moe_wna16_grouped_tc_sm75(
    const OnecatMoeWna16Desc* desc, int32_t eff_g13, int32_t ng13,
    int32_t eff_g2, int32_t ng2, bool is_qpn, bool has_zp13, bool has_zp2,
    size_t w13_qw_stride, size_t w13_sc_stride, size_t w13_qz_stride,
    size_t w2_qw_stride, size_t w2_sc_stride, size_t w2_qz_stride,
    cudaStream_t cu_stream) {
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t K = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  if (M < 8 || E <= 0 || E > 1024 || (eff_g13 & 7) != 0 || (eff_g2 & 7) != 0 ||
      desc->workspace == nullptr ||
      (reinterpret_cast<uintptr_t>(desc->hidden_states) & 3u) != 0u ||
      (reinterpret_cast<uintptr_t>(desc->output) & 3u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const size_t meta_fixed =
      onecat::sm75::align_up_size(static_cast<size_t>(E) * 8u + 256u, 256u) +
      onecat::sm75::align_up_size(
          static_cast<size_t>(E) * sizeof(MoeWna16TileDesc) + 256u, 256u);
  const size_t per_tok_bytes =
      static_cast<size_t>(K) *
      (2u * static_cast<size_t>(I) + 2u * static_cast<size_t>(H) + 16u);
  if (desc->workspace_bytes < meta_fixed + per_tok_bytes * 8u + 4096u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M),
      (desc->workspace_bytes - meta_fixed - 4096u) / per_tok_bytes));
  if (max_chunk < 8) return ONECAT_ERR_UNSUPPORTED;

  uint8_t* ws_base = static_cast<uint8_t*>(desc->workspace);
  const half* x_all = static_cast<const half*>(desc->hidden_states);
  half* out_all = static_cast<half*>(desc->output);
  const bool fp16_zp13 = has_zp13 && desc->zeros_are_fp16;
  const bool fp16_zp2 = has_zp2 && desc->zeros_are_fp16;

  for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, M - m0);
    const int32_t S = mc * K;
    const int32_t bm = (S / E >= 12) ? 32 : 16;
    const int32_t max_tiles = (S + bm - 1) / bm + E;

    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ws_base + off;
      off = onecat::sm75::align_up_size(off + bytes, 256u);
      return p;
    };
    auto* counts = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeWna16TileDesc*>(
        alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeWna16TileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    auto* out_slots = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * H * sizeof(half)));

    const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    half* out_c = out_all + static_cast<size_t>(m0) * H;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                    cu_stream);
    moe_wna16_count_experts_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_wna16_build_tiles_sm75_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, tiles, num_tiles_dev, E, bm);
    moe_wna16_scatter_perm_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, cursors, perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_wna16_group_plan_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                   static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, 64)),
                  static_cast<unsigned>(max_tiles));

    auto run_w13 = [&]<int kBm, bool kFp16Zp, bool kQpn>() -> OnecatStatus {
      moe_wna16_qpn_w13_tc_sm75_kernel<kBm, kFp16Zp, kQpn>
          <<<g13, 128, 0, cu_stream>>>(
              x_c, static_cast<const uint8_t*>(desc->w13_qweight),
              static_cast<const uint8_t*>(desc->w13_scales),
              static_cast<const uint8_t*>(desc->w13_qzeros), perm, tiles,
              num_tiles_dev, inter_sorted, K, H, I, eff_g13, ng13, has_zp13,
              desc->swiglu_limit, desc->activation, w13_qw_stride,
              w13_sc_stride, w13_qz_stride);
      return check_kernel_launch("moe_wna16_qpn_w13_tc_sm75");
    };
    auto run_w2 = [&]<int kBm, bool kFp16Zp, bool kQpn>() -> OnecatStatus {
      moe_wna16_qpn_w2_tc_sm75_kernel<kBm, kFp16Zp, kQpn>
          <<<g2, 128, 0, cu_stream>>>(
              inter_sorted, static_cast<const uint8_t*>(desc->w2_qweight),
              static_cast<const uint8_t*>(desc->w2_scales),
              static_cast<const uint8_t*>(desc->w2_qzeros), perm, tiles,
              num_tiles_dev, out_slots, H, I, eff_g2, ng2, has_zp2,
              w2_qw_stride, w2_sc_stride, w2_qz_stride);
      return check_kernel_launch("moe_wna16_qpn_w2_tc_sm75");
    };
    auto run_pair = [&]<int kBm, bool kQpn>() -> OnecatStatus {
      OnecatStatus s =
          fp16_zp13 ? run_w13.template operator()<kBm, true, kQpn>()
                    : run_w13.template operator()<kBm, false, kQpn>();
      if (s != ONECAT_OK) return s;
      return fp16_zp2 ? run_w2.template operator()<kBm, true, kQpn>()
                      : run_w2.template operator()<kBm, false, kQpn>();
    };

    if (bm == 32) {
      st = is_qpn ? run_pair.template operator()<32, true>()
                  : run_pair.template operator()<32, false>();
    } else {
      st = is_qpn ? run_pair.template operator()<16, true>()
                  : run_pair.template operator()<16, false>();
    }
    if (st != ONECAT_OK) return st;

    const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                  static_cast<unsigned>(mc));
    moe_wna16_scatter_reduce_sm75_kernel<<<gr, 128, 0, cu_stream>>>(
        out_slots, ids_c, wts_c, desc->per_expert_scale, out_c, mc, E, K, H);
    st = check_kernel_launch("moe_wna16_scatter_reduce_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

static OnecatStatus launch_moe_wna16_forward_sm75(
    OnecatSession sess, const OnecatMoeWna16Desc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0 || desc->num_experts <= 0 ||
      desc->top_k <= 0 || desc->hidden_size <= 0 ||
      desc->intermediate_size <= 0) {
    onecat::detail::set_last_error("onecat_moe_wna16_forward: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->hidden_states || !desc->w13_qweight || !desc->w13_scales ||
      !desc->w2_qweight || !desc->w2_scales || !desc->expert_ids ||
      !desc->expert_weights || !desc->output) {
    onecat::detail::set_last_error("onecat_moe_wna16_forward: null tensor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->activation != ONECAT_MOE_ACT_SWIGLU &&
      desc->activation != ONECAT_MOE_ACT_GEGLU) {
    onecat::detail::set_last_error("onecat_moe_wna16_forward: bad activation");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->bits != 4 && desc->bits != 8) {
    onecat::detail::set_last_error("onecat_moe_wna16_forward: bits must be 4|8");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->layout == ONECAT_LAYOUT_MARLIN) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward: MARLIN layout unsupported on SM75");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t K = desc->top_k;
  const int32_t eff_g13 = (desc->group_size <= 0) ? H : desc->group_size;
  const int32_t eff_g2 = (desc->group_size <= 0) ? I : desc->group_size;
  if ((H & 7) != 0 || (I & 7) != 0 || eff_g13 <= 0 || eff_g2 <= 0 ||
      (H % eff_g13) != 0 || (I % eff_g2) != 0) {
    onecat::detail::set_last_error("onecat_moe_wna16_forward: unaligned K/G");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t ng13 = H / eff_g13;
  const int32_t ng2 = I / eff_g2;
  const size_t bytes_per_tok = static_cast<size_t>(K) * I * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < bytes_per_tok) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward: workspace required");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_wna16_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const bool is_4bit = (desc->bits == 4);
  const bool is_qpn = (desc->layout == ONECAT_LAYOUT_AWQ_QPN);
  const bool has_zp13 = desc->has_zero_point && (desc->w13_qzeros != nullptr);
  const bool has_zp2 = desc->has_zero_point && (desc->w2_qzeros != nullptr);
  const size_t w13_qw_stride =
      static_cast<size_t>(2 * I) * (is_4bit ? (H >> 1) : H);
  const size_t w13_sc_stride = static_cast<size_t>(2 * I) * ng13 * sizeof(half);
  const size_t w13_qz_stride =
      !has_zp13 ? 0u
                : (desc->zeros_are_fp16
                       ? (static_cast<size_t>(2 * I) * ng13 * sizeof(half))
                       : (static_cast<size_t>(2 * I) *
                          (is_4bit ? ((ng13 + 1) >> 1) : ng13)));
  const size_t w2_qw_stride = static_cast<size_t>(H) * (is_4bit ? (I >> 1) : I);
  const size_t w2_sc_stride = static_cast<size_t>(H) * ng2 * sizeof(half);
  const size_t w2_qz_stride =
      !has_zp2 ? 0u
               : (desc->zeros_are_fp16
                      ? (static_cast<size_t>(H) * ng2 * sizeof(half))
                      : (static_cast<size_t>(H) *
                         (is_4bit ? ((ng2 + 1) >> 1) : ng2)));

  // Grouped-expert Turing m16n8k8 TC path for M >= 8 on W4A16 (AWQ_QPN & ROW_MAJOR)!
  // Prefer BM=64/32/16 double-buffered SMEM + ldmatrix_x4 prefill TC when aligned.
  if (is_4bit && desc->num_tokens >= 8) {
    OnecatStatus tc64_st =
        onecat::sm75::moe_detail::launch_moe_wna16_prefill_tc_sm75(
            desc, eff_g13, ng13, eff_g2, ng2, is_qpn, has_zp13, has_zp2,
            w13_qw_stride, w13_sc_stride, w13_qz_stride, w2_qw_stride,
            w2_sc_stride, w2_qz_stride, cu_stream);
    if (tc64_st != ONECAT_ERR_UNSUPPORTED) return tc64_st;
    OnecatStatus tc_st = launch_moe_wna16_grouped_tc_sm75(
        desc, eff_g13, ng13, eff_g2, ng2, is_qpn, has_zp13, has_zp2,
        w13_qw_stride, w13_sc_stride, w13_qz_stride, w2_qw_stride,
        w2_sc_stride, w2_qz_stride, cu_stream);
    if (tc_st != ONECAT_ERR_UNSUPPORTED) return tc_st;
  }

  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(desc->num_tokens),
      desc->workspace_bytes / bytes_per_tok));
  half* inter_buf = static_cast<half*>(desc->workspace);

  if (is_4bit && (eff_g13 & 7) == 0 && (eff_g2 & 7) == 0) {
    const bool fp16_zp13 = has_zp13 && desc->zeros_are_fp16;
    const bool fp16_zp2 = has_zp2 && desc->zeros_are_fp16;
    auto run_decode_chunk = [&]<bool kQpn>(int32_t m0,
                                           int32_t mc) -> OnecatStatus {
      const int32_t sc = mc * K;
      const half* x_c =
          static_cast<const half*>(desc->hidden_states) +
          static_cast<size_t>(m0) * H;
      const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * K;
      const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * K;
      half* out_c =
          static_cast<half*>(desc->output) + static_cast<size_t>(m0) * H;

      const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                     static_cast<unsigned>(sc));
      if (fp16_zp13) {
        moe_wna16_w13_qpn4_sm75_kernel<true, kQpn><<<g13, 256, 0, cu_stream>>>(
            x_c, static_cast<const uint8_t*>(desc->w13_qweight),
            static_cast<const uint8_t*>(desc->w13_scales),
            static_cast<const uint8_t*>(desc->w13_qzeros), ids_c, inter_buf, sc,
            desc->num_experts, K, H, I, eff_g13, ng13, has_zp13,
            desc->swiglu_limit, desc->activation, w13_qw_stride, w13_sc_stride,
            w13_qz_stride);
      } else {
        moe_wna16_w13_qpn4_sm75_kernel<false, kQpn><<<g13, 256, 0, cu_stream>>>(
            x_c, static_cast<const uint8_t*>(desc->w13_qweight),
            static_cast<const uint8_t*>(desc->w13_scales),
            static_cast<const uint8_t*>(desc->w13_qzeros), ids_c, inter_buf, sc,
            desc->num_experts, K, H, I, eff_g13, ng13, has_zp13,
            desc->swiglu_limit, desc->activation, w13_qw_stride, w13_sc_stride,
            w13_qz_stride);
      }
      OnecatStatus st = check_kernel_launch("moe_wna16_w13_qpn4_sm75");
      if (st != ONECAT_OK) return st;

      const dim3 g2(static_cast<unsigned>(ceil_div(H, 32)),
                    static_cast<unsigned>(mc));
      if (fp16_zp2) {
        moe_wna16_w2_qpn4_sm75_kernel<true, kQpn><<<g2, 256, 0, cu_stream>>>(
            inter_buf, static_cast<const uint8_t*>(desc->w2_qweight),
            static_cast<const uint8_t*>(desc->w2_scales),
            static_cast<const uint8_t*>(desc->w2_qzeros), ids_c, wts_c,
            desc->per_expert_scale, out_c, mc, desc->num_experts, K, H, I,
            eff_g2, ng2, has_zp2, w2_qw_stride, w2_sc_stride, w2_qz_stride);
      } else {
        moe_wna16_w2_qpn4_sm75_kernel<false, kQpn><<<g2, 256, 0, cu_stream>>>(
            inter_buf, static_cast<const uint8_t*>(desc->w2_qweight),
            static_cast<const uint8_t*>(desc->w2_scales),
            static_cast<const uint8_t*>(desc->w2_qzeros), ids_c, wts_c,
            desc->per_expert_scale, out_c, mc, desc->num_experts, K, H, I,
            eff_g2, ng2, has_zp2, w2_qw_stride, w2_sc_stride, w2_qz_stride);
      }
      return check_kernel_launch("moe_wna16_w2_qpn4_sm75");
    };
    for (int32_t m0 = 0; m0 < desc->num_tokens; m0 += max_chunk) {
      const int32_t mc = std::min(max_chunk, desc->num_tokens - m0);
      OnecatStatus st = is_qpn
                            ? run_decode_chunk.template operator()<true>(m0, mc)
                            : run_decode_chunk.template operator()<false>(m0, mc);
      if (st != ONECAT_OK) return st;
    }
    return ONECAT_OK;
  }

  auto run_chunk = [&](auto tag_4b, auto tag_qpn, int32_t m0,
                       int32_t mc) -> OnecatStatus {
    constexpr bool k4b = decltype(tag_4b)::value;
    constexpr bool kQpn = decltype(tag_qpn)::value;
    const int32_t sc = mc * K;
    const half* x_c =
        static_cast<const half*>(desc->hidden_states) +
        static_cast<size_t>(m0) * H;
    const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * K;
    half* out_c =
        static_cast<half*>(desc->output) + static_cast<size_t>(m0) * H;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                   static_cast<unsigned>(sc));
    moe_wna16_w13_sm75_kernel<k4b, kQpn><<<g13, 128, 0, cu_stream>>>(
        x_c, static_cast<const uint8_t*>(desc->w13_qweight),
        static_cast<const uint8_t*>(desc->w13_scales),
        static_cast<const uint8_t*>(desc->w13_qzeros), ids_c, inter_buf, sc,
        desc->num_experts, K, H, I, eff_g13, ng13, has_zp13,
        desc->zeros_are_fp16, desc->swiglu_limit, desc->activation,
        w13_qw_stride, w13_sc_stride, w13_qz_stride);
    OnecatStatus st = check_kernel_launch("moe_wna16_w13_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g2(static_cast<unsigned>(ceil_div(H, 32)),
                  static_cast<unsigned>(mc));
    moe_wna16_w2_sm75_kernel<k4b, kQpn><<<g2, 128, 0, cu_stream>>>(
        inter_buf, static_cast<const uint8_t*>(desc->w2_qweight),
        static_cast<const uint8_t*>(desc->w2_scales),
        static_cast<const uint8_t*>(desc->w2_qzeros), ids_c, wts_c,
        desc->per_expert_scale, out_c, mc, desc->num_experts, K, H, I, eff_g2,
        ng2, has_zp2, desc->zeros_are_fp16, w2_qw_stride, w2_sc_stride,
        w2_qz_stride);
    return check_kernel_launch("moe_wna16_w2_sm75");
  };

  for (int32_t m0 = 0; m0 < desc->num_tokens; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, desc->num_tokens - m0);
    OnecatStatus st = ONECAT_OK;
    if (is_4bit && is_qpn) {
      st = run_chunk(std::true_type{}, std::true_type{}, m0, mc);
    } else if (is_4bit) {
      st = run_chunk(std::true_type{}, std::false_type{}, m0, mc);
    } else if (is_qpn) {
      st = run_chunk(std::false_type{}, std::true_type{}, m0, mc);
    } else {
      st = run_chunk(std::false_type{}, std::false_type{}, m0, mc);
    }
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 WNA16 Streaming GEMV & TensorCore (mma.m16n8k8) Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#pragma once

// ============================================================================
// 3a. High-Bandwidth M=1 Streaming GEMV for AWQ_QPN (8 Warps/CTA, BN=32)
// ============================================================================

// The FRAC_ZP instances ask for four blocks per SM, as many as the other
// instances reach: with three, a launch that fills the card once takes a second
// wave (fused SiLU, 8704 outputs on 72 SMs, was 14 percent slower).
template <bool IS_4BIT, bool FUSE_SILU, bool FRAC_ZP>
__global__ __launch_bounds__(256, FRAC_ZP ? 4 : (FUSE_SILU ? 2 : 3))
void wna16_gemv_qpn_m1_sm75_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, const half* __restrict__ input,
    const half* __restrict__ bias, half* __restrict__ output, int n_out,
    int n_weight, int k, int eff_group, int ng, bool has_zero,
    bool zeros_fp16) {
  constexpr int kWarps = 8;
  __shared__ float s_acc[kWarps][32];
  __shared__ float s_up[FUSE_SILU ? kWarps : 1][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = tile * 32 + lane;
  const bool col_ok = (col < n_out);
  const int k_chunks = k >> 3;
  const int full_tiles = n_weight >> 5;
  const uint4* a_row = reinterpret_cast<const uint4*>(input);

  float acc = 0.0f;
  float acc_u = 0.0f;
  const int chunks_per_g = eff_group >> 3;
  const bool grouped = col_ok && chunks_per_g > 0 && (eff_group & 7) == 0;
  // One warp's part of one group, the chunks [j_first, j_end) of it: scale and
  // zero point are loaded once for all of them.
  auto run_group = [&](int g, int j_first, int j_end) {
    const float sc_f =
        __half2float(load_wna16_scale_h(scales, col, g, n_weight, ng, true));
    const half2 zp2 = __half2half2(load_wna16_zero_h(
        qzeros, col, g, n_weight, ng, IS_4BIT ? 4 : 8, has_zero, zeros_fp16,
        true));
    const half2 zp_arg = wna16_qpn_unscaled_zp<FRAC_ZP>(zp2);
    const half2 sc_one = __float2half2_rn(1.0f);
    float g_acc = 0.0f;
    float g_acc_u = 0.0f;
    float scu_f = 0.0f;
    half2 zpu2 = zp2;
    half2 zpu_arg = zp_arg;
    if constexpr (FUSE_SILU) {
      const int ucol = col + n_out;
      scu_f = __half2float(
          load_wna16_scale_h(scales, ucol, g, n_weight, ng, true));
      zpu2 = __half2half2(load_wna16_zero_h(qzeros, ucol, g, n_weight, ng,
                                           IS_4BIT ? 4 : 8, has_zero,
                                           zeros_fp16, true));
      zpu_arg = wna16_qpn_unscaled_zp<FRAC_ZP>(zpu2);
    }
    const int kc_base = g * chunks_per_g;
    for (int j = j_first; j < j_end; ++j) {
      const int kc = kc_base + j;
      const uint4 av = __ldg(a_row + kc);
      const size_t off =
          wna16_qpn_offset(col, kc, k_chunks, n_weight, full_tiles);
      if constexpr (IS_4BIT) {
        g_acc += wna16_dot8_u4_qpn_unscaled_f32<FRAC_ZP>(
            __ldcs(static_cast<const uint32_t*>(qweight) + off), zp_arg, av);
      } else {
        g_acc += wna16_dot8_u8_f32(
            __ldcs(static_cast<const uint2*>(qweight) + off), zp2, sc_one,
            av);
      }
      if constexpr (FUSE_SILU) {
        const size_t uoff =
            wna16_qpn_offset(col + n_out, kc, k_chunks, n_weight, full_tiles);
        if constexpr (IS_4BIT) {
          g_acc_u += wna16_dot8_u4_qpn_unscaled_f32<FRAC_ZP>(
              __ldcs(static_cast<const uint32_t*>(qweight) + uoff), zpu_arg,
              av);
        } else {
          g_acc_u += wna16_dot8_u8_f32(
              __ldcs(static_cast<const uint2*>(qweight) + uoff), zpu2, sc_one,
              av);
        }
      }
    }
    acc = fmaf(g_acc, sc_f, acc);
    if constexpr (FUSE_SILU) acc_u = fmaf(g_acc_u, scu_f, acc_u);
  };
  if (grouped && ng >= kWarps) {
    // Group-hoisted fast path: 16x fewer scale/zero loads, LOP3 + half2 __hfma2!
    for (int g = warp; g < ng; g += kWarps) run_group(g, 0, chunks_per_g);
  } else if (FRAC_ZP && grouped) {
    // Fewer groups than warps: every warp takes a contiguous run of chunks and
    // walks the groups in it, so that the zero points are prepared once per
    // group instead of once per chunk.
    const int total = ng * chunks_per_g;
    const int last = (warp + 1) * total / kWarps;
    for (int kc = warp * total / kWarps; kc < last;) {
      const int g = kc / chunks_per_g;
      const int base = g * chunks_per_g;
      run_group(g, kc - base, min(last - base, chunks_per_g));
      kc = base + chunks_per_g;
    }
  } else if (col_ok) {
    for (int kc = warp; kc < k_chunks; kc += kWarps) {
      const int g = (kc * 8) / eff_group;
      const uint4 av = __ldg(a_row + kc);
      const float sc_f =
          __half2float(load_wna16_scale_h(scales, col, g, n_weight, ng, true));
      const half2 zp2 = __half2half2(load_wna16_zero_h(
          qzeros, col, g, n_weight, ng, IS_4BIT ? 4 : 8, has_zero, zeros_fp16,
          true));
      const size_t off =
          wna16_qpn_offset(col, kc, k_chunks, n_weight, full_tiles);
      if constexpr (IS_4BIT) {
        acc = fmaf(
            wna16_dot8_u4_qpn_unscaled_f32<FRAC_ZP>(
                __ldcs(static_cast<const uint32_t*>(qweight) + off),
                wna16_qpn_unscaled_zp<FRAC_ZP>(zp2), av),
            sc_f, acc);
      } else {
        acc += wna16_dot8_u8_f32(
            __ldcs(static_cast<const uint2*>(qweight) + off), zp2,
            __float2half2_rn(sc_f), av);
      }
      if constexpr (FUSE_SILU) {
        const int ucol = col + n_out;
        const float scu_f = __half2float(
            load_wna16_scale_h(scales, ucol, g, n_weight, ng, true));
        const half2 zpu2 = __half2half2(load_wna16_zero_h(
            qzeros, ucol, g, n_weight, ng, IS_4BIT ? 4 : 8, has_zero,
            zeros_fp16, true));
        const size_t uoff =
            wna16_qpn_offset(ucol, kc, k_chunks, n_weight, full_tiles);
        if constexpr (IS_4BIT) {
          acc_u = fmaf(
              wna16_dot8_u4_qpn_unscaled_f32<FRAC_ZP>(
                  __ldcs(static_cast<const uint32_t*>(qweight) + uoff),
                  wna16_qpn_unscaled_zp<FRAC_ZP>(zpu2), av),
              scu_f, acc_u);
        } else {
          acc_u += wna16_dot8_u8_f32(
              __ldcs(static_cast<const uint2*>(qweight) + uoff), zpu2,
              __float2half2_rn(scu_f), av);
        }
      }
    }
  }

  s_acc[warp][lane] = acc;
  if constexpr (FUSE_SILU) s_up[warp][lane] = acc_u;
  __syncthreads();
  if (warp == 0 && col_ok) {
    float gsum = ((s_acc[0][lane] + s_acc[1][lane]) +
                  (s_acc[2][lane] + s_acc[3][lane])) +
                 ((s_acc[4][lane] + s_acc[5][lane]) +
                  (s_acc[6][lane] + s_acc[7][lane]));
    if constexpr (FUSE_SILU) {
      const float usum = ((s_up[0][lane] + s_up[1][lane]) +
                          (s_up[2][lane] + s_up[3][lane])) +
                         ((s_up[4][lane] + s_up[5][lane]) +
                          (s_up[6][lane] + s_up[7][lane]));
      gsum = silu_f32(gsum) * usum;
    } else if (bias != nullptr) {
      gsum += __half2float(__ldg(bias + col));
    }
    output[col] = __float2half_rn(gsum);
  }
}

// ============================================================================
// 3b. High-Bandwidth M=1 Coalesced Streaming GEMV for ROW_MAJOR (4 Warps/CTA)
//     Each warp owns 1 output column; all 32 lanes stride along k_chunks ->
//     100% coalesced 128B (W4) / 256B (W8) GDDR6 streaming transactions!
// ============================================================================

template <bool IS_4BIT, bool FUSE_SILU>
__global__ __launch_bounds__(128, FUSE_SILU ? 4 : 6)
void wna16_gemv_row_m1_sm75_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, const half* __restrict__ input,
    const half* __restrict__ bias, half* __restrict__ output, int n_out,
    int n_weight, int k, int eff_group, int ng, bool has_zero,
    bool zeros_fp16) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= n_out) return;

  const int k_chunks = k >> 3;
  const uint4* a_row = reinterpret_cast<const uint4*>(input);
  const size_t row_off = static_cast<size_t>(col) * k_chunks;
  const size_t urow_off =
      FUSE_SILU ? (static_cast<size_t>(col + n_out) * k_chunks) : 0u;

  float acc = 0.0f;
  float acc_u = 0.0f;
  for (int kc = lane; kc < k_chunks; kc += 32) {
    const int g = (kc * 8) / eff_group;
    const uint4 av = __ldg(a_row + kc);
    const half2 sc2 = __half2half2(
        load_wna16_scale_h(scales, col, g, n_weight, ng, false));
    const half2 zp2 = __half2half2(load_wna16_zero_h(
        qzeros, col, g, n_weight, ng, IS_4BIT ? 4 : 8, has_zero, zeros_fp16,
        false));
    if constexpr (IS_4BIT) {
      acc += wna16_dot8_u4_f32(
          __ldcs(static_cast<const uint32_t*>(qweight) + row_off + kc), zp2,
          sc2, av);
    } else {
      acc += wna16_dot8_u8_f32(
          __ldcs(static_cast<const uint2*>(qweight) + row_off + kc), zp2, sc2,
          av);
    }
    if constexpr (FUSE_SILU) {
      const int ucol = col + n_out;
      const half2 scu2 = __half2half2(
          load_wna16_scale_h(scales, ucol, g, n_weight, ng, false));
      const half2 zpu2 = __half2half2(load_wna16_zero_h(
          qzeros, ucol, g, n_weight, ng, IS_4BIT ? 4 : 8, has_zero, zeros_fp16,
          false));
      if constexpr (IS_4BIT) {
        acc_u += wna16_dot8_u4_f32(
            __ldcs(static_cast<const uint32_t*>(qweight) + urow_off + kc), zpu2,
            scu2, av);
      } else {
        acc_u += wna16_dot8_u8_f32(
            __ldcs(static_cast<const uint2*>(qweight) + urow_off + kc), zpu2,
            scu2, av);
      }
    }
  }

  acc = warp_reduce_sum(acc);
  if constexpr (FUSE_SILU) {
    acc_u = warp_reduce_sum(acc_u);
  }
  if (lane == 0) {
    float val = acc;
    if constexpr (FUSE_SILU) {
      val = silu_f32(val) * acc_u;
    } else if (bias != nullptr) {
      val += __half2float(__ldg(bias + col));
    }
    output[col] = __float2half_rn(val);
  }
}

// ============================================================================
// 3c. Native Turing m16n8k8 TensorCore WNA16 Kernel (M >= 2, AWQ_QPN)
//     Each k_chunk = 8 elements == 1 native m16n8k8 K-step!
//     4 warps split K over BN=32 cols (or BN=16 when !M_LE8 && FUSE_SILU),
//     100% coalesced QPN weight reads, zero K-loop SMEM, zero local spill!
// ============================================================================

// Blocks per SM of an UNROLL8 instance. The unrolled loop wants more registers
// than a 65,536-register SM gives at this residency; asking for the residency
// keeps the wave count of the instances without unrolling.
template <bool IS_4BIT, bool FUSE_SILU, bool M_LE8>
constexpr int kWna16TcUnrollBlocks =
    IS_4BIT ? ((!FUSE_SILU && M_LE8) ? 7 : 6)
            : (FUSE_SILU ? 6 : (M_LE8 ? 8 : 6));

// The fused SiLU instances left out here would spill registers to the stack
// under that residency; they are not unrolled by eight.
template <bool IS_4BIT, bool FUSE_SILU, bool M_LE8, bool FEW_GROUPS>
constexpr bool kWna16TcUnrolls =
    !FUSE_SILU || (IS_4BIT ? !FEW_GROUPS : M_LE8);

// FEW_GROUPS adds the loop for fewer groups than warps; it is an own instance
// so that the code of the other one does not grow with it.
// UNROLL8 takes eight chunks per iteration of the chunk loop. It is for loops of
// eight chunks and more: a shorter loop runs in the remainder code, which was
// 44 percent slower at four chunks (4-bit, group size 32).
template <bool IS_4BIT, bool FUSE_SILU, bool M_LE8, bool FRAC_ZP,
          bool FEW_GROUPS = false, bool UNROLL8 = false>
__global__ __launch_bounds__(
    128, UNROLL8 ? kWna16TcUnrollBlocks<IS_4BIT, FUSE_SILU, M_LE8> : 4)
    void wna16_tc_qpn_sm75_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, const half* __restrict__ input,
    const half* __restrict__ bias, half* __restrict__ output, int m, int n_out,
    int n_weight, int k, int eff_group, int ng, bool has_zero,
    bool zeros_fp16) {
  constexpr int kTileN = (!M_LE8 && FUSE_SILU) ? 16 : 32;
  constexpr int kCb = kTileN / 8;  // 2 or 4
  __shared__ float s_red[4][M_LE8 ? 8 : 16][kTileN];

  const int tile = static_cast<int>(blockIdx.x);
  const int m0 = M_LE8 ? 0 : (static_cast<int>(blockIdx.y) * 16);
  const int m_rem = M_LE8 ? m : min(16, m - m0);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int k_chunks = k >> 3;
  const int full_tiles = n_weight >> 5;

  const int col_base = tile * kTileN;
  const int col_load = col_base + (lane & (kTileN - 1));
  const bool load_ok = (col_load < n_out) && (lane < kTileN);

  const bool r0_ok = (g_id < m_rem);
  const bool r1_ok = (!M_LE8) && ((g_id + 8) < m_rem);
  const half* a_r0 = input + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * k;
  const half* a_r1 =
      input + static_cast<size_t>(m0 + (r1_ok ? (g_id + 8) : 0)) * k;

  float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
  float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
  float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
  float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;
  float u00 = 0.f, u01 = 0.f, u02 = 0.f, u03 = 0.f;
  float u10 = 0.f, u11 = 0.f, u12 = 0.f, u13 = 0.f;
  float u20 = 0.f, u21 = 0.f, u22 = 0.f, u23 = 0.f;
  float u30 = 0.f, u31 = 0.f, u32 = 0.f, u33 = 0.f;

  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024_h2 = *reinterpret_cast<const half2*>(&k1024u);

  // Hoist scale & zero-point loads across all chunks of a quantization group!
  auto run_group_range = [&](int row_base_off, int kc_beg, int kc_end,
                             int kc_step, int g_idx, float& r00, float& r01, float& r02,
                             float& r03, float& r10, float& r11, float& r12,
                             float& r13, float& r20, float& r21, float& r22,
                             float& r23, float& r30, float& r31, float& r32,
                             float& r33) {
    const int c_col = col_load + row_base_off;
    uint32_t sc_lane = 0u, zp_lane = 0u;
    if (load_ok) {
      const half2 sch = __half2half2(
          load_wna16_scale_h(scales, c_col, g_idx, n_weight, ng, true));
      const half2 zph = __half2half2(load_wna16_zero_h(
          qzeros, c_col, g_idx, n_weight, ng, IS_4BIT ? 4 : 8, has_zero,
          zeros_fp16, true));
      const half2 k1024_p_zp = IS_4BIT ? __hadd2(k1024_h2, zph) : zph;
      half2 zp_word = k1024_p_zp;
      if constexpr (FRAC_ZP) {
        // The halves of a zero point are equal, so the addend takes the high
        // one and needs no shuffle of its own.
        zp_word = __halves2half2(
            __low2half(k1024_p_zp),
            __low2half(wna16_qpn_frac_addend(k1024_p_zp, zph, sch)));
      }
      sc_lane = *reinterpret_cast<const uint32_t*>(&sch);
      zp_lane = *reinterpret_cast<const uint32_t*>(&zp_word);
    }
    // Pre-shuffle per-column scale & zero ONCE per group (16x fewer shuffles!)
    const uint32_t sc0_u = __shfl_sync(0xffffffffu, sc_lane, g_id);
    const uint32_t zp0_u = __shfl_sync(0xffffffffu, zp_lane, g_id);
    const uint32_t sc1_u = __shfl_sync(0xffffffffu, sc_lane, 8 + g_id);
    const uint32_t zp1_u = __shfl_sync(0xffffffffu, zp_lane, 8 + g_id);
    uint32_t sc2_u = 0u, zp2_u = 0u, sc3_u = 0u, zp3_u = 0u;
    if constexpr (kCb > 2) {
      sc2_u = __shfl_sync(0xffffffffu, sc_lane, 16 + g_id);
      zp2_u = __shfl_sync(0xffffffffu, zp_lane, 16 + g_id);
      sc3_u = __shfl_sync(0xffffffffu, sc_lane, 24 + g_id);
      zp3_u = __shfl_sync(0xffffffffu, zp_lane, 24 + g_id);
    }
    const half2 sc0 = *reinterpret_cast<const half2*>(&sc0_u);
    half2 zp0 = *reinterpret_cast<const half2*>(&zp0_u);
    const half2 sc1 = *reinterpret_cast<const half2*>(&sc1_u);
    half2 zp1 = *reinterpret_cast<const half2*>(&zp1_u);
    const half2 sc2 = *reinterpret_cast<const half2*>(&sc2_u);
    half2 zp2 = *reinterpret_cast<const half2*>(&zp2_u);
    const half2 sc3 = *reinterpret_cast<const half2*>(&sc3_u);
    half2 zp3 = *reinterpret_cast<const half2*>(&zp3_u);

    // With FRAC_ZP the word of a zero point holds 1024 + zp in its low half and
    // the addend of the scaling FMA in its high half. deq_lane takes it apart at
    // each use: held apart over the whole chunk loop it cost the fused SiLU
    // instances a block per SM. The af values are zero; one per column group,
    // as a shared one changes the code the compiler builds without FRAC_ZP.
    half2 af0 = __float2half2_rn(0.0f), af1 = af0, af2 = af0, af3 = af0;

    auto deq_lane = [&](uint32_t w4_lane, uint2 w8_lane, int sl, half2 zp_h,
                        half2 sc_h, half2 addend) -> uint32_t {
      half2 bh;
      if constexpr (IS_4BIT) {
        const uint32_t wq = __shfl_sync(0xffffffffu, w4_lane, sl);
        if constexpr (FRAC_ZP) {
          addend = __half2half2(__high2half(zp_h));
          zp_h = __half2half2(__low2half(zp_h));
        }
        bh = wna16_pair_u4_qpn_to_h2<FRAC_ZP>(wq >> (t_id * 4), zp_h, sc_h,
                                              addend);
      } else {
        const uint32_t wx = __shfl_sync(0xffffffffu, w8_lane.x, sl);
        const uint32_t wy = __shfl_sync(0xffffffffu, w8_lane.y, sl);
        const uint32_t wp = ((t_id < 2) ? wx : wy) >> ((t_id & 1) * 16);
        bh = wna16_pair_u8_to_h2(wp, zp_h, sc_h);
      }
      return *reinterpret_cast<const uint32_t*>(&bh);
    };

    auto chunk = [&](int kc) {
      const int k_off = kc * 8 + 2 * t_id;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off)) : 0u;
      const uint32_t a1 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off)) : 0u;
      uint32_t w4_lane = 0u;
      uint2 w8_lane = make_uint2(0u, 0u);
      if (load_ok) {
        const size_t off =
            wna16_qpn_offset(c_col, kc, k_chunks, n_weight, full_tiles);
        if constexpr (IS_4BIT) {
          w4_lane = __ldcs(static_cast<const uint32_t*>(qweight) + off);
        } else {
          w8_lane = __ldcs(static_cast<const uint2*>(qweight) + off);
        }
      }
      const uint32_t b0 = deq_lane(w4_lane, w8_lane, g_id, zp0, sc0, af0);
      const uint32_t b1 = deq_lane(w4_lane, w8_lane, 8 + g_id, zp1, sc1, af1);
      if constexpr (M_LE8) {
        // Transposed C^T[16, 8] = W[16, 8] @ A[8, 8]^T -> 2x fewer MMAs!
        mma_m16n8k8_f16_f32(r00, r01, r10, r11, b0, b1, a0);
      } else {
        mma_m16n8k8_f16_f32(r00, r01, r02, r03, a0, a1, b0);
        mma_m16n8k8_f16_f32(r10, r11, r12, r13, a0, a1, b1);
      }
      if constexpr (kCb > 2) {
        const uint32_t b2 =
            deq_lane(w4_lane, w8_lane, 16 + g_id, zp2, sc2, af2);
        const uint32_t b3 =
            deq_lane(w4_lane, w8_lane, 24 + g_id, zp3, sc3, af3);
        if constexpr (M_LE8) {
          mma_m16n8k8_f16_f32(r20, r21, r30, r31, b2, b3, a0);
        } else {
          mma_m16n8k8_f16_f32(r20, r21, r22, r23, a0, a1, b2);
          mma_m16n8k8_f16_f32(r30, r31, r32, r33, a0, a1, b3);
        }
      }
    };
    if constexpr (UNROLL8) {
#pragma unroll 8
      for (int kc = kc_beg; kc < kc_end; kc += kc_step) chunk(kc);
    } else if constexpr (FRAC_ZP) {
      // Left to itself the compiler built a loop for these instances that was
      // up to 46 percent slower at group size 32.
#pragma unroll 4
      for (int kc = kc_beg; kc < kc_end; kc += kc_step) chunk(kc);
    } else {
      for (int kc = kc_beg; kc < kc_end; kc += kc_step) chunk(kc);
    }
  };

  const int chunks_per_g = eff_group >> 3;
  if (chunks_per_g > 0 && (eff_group & 7) == 0 && ng >= 4) {
    for (int g = warp; g < ng; g += 4) {
      const int kcb = g * chunks_per_g;
      run_group_range(0, kcb, kcb + chunks_per_g, 1, g, c00, c01, c02, c03, c10,
                      c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
      if constexpr (FUSE_SILU) {
        run_group_range(n_out, kcb, kcb + chunks_per_g, 1, g, u00, u01, u02, u03,
                        u10, u11, u12, u13, u20, u21, u22, u23, u30, u31, u32,
                        u33);
      }
    }
  } else if (FEW_GROUPS && chunks_per_g > 0 && (eff_group & 7) == 0) {
    // Fewer groups than warps: every warp takes every fourth chunk of a group,
    // and the zero points are prepared once per group instead of once per chunk.
    for (int g = 0; g < ng; ++g) {
      const int kcb = g * chunks_per_g;
      run_group_range(0, kcb + warp, kcb + chunks_per_g, 4, g, c00, c01, c02,
                      c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31,
                      c32, c33);
      if constexpr (FUSE_SILU) {
        run_group_range(n_out, kcb + warp, kcb + chunks_per_g, 4, g, u00, u01,
                        u02, u03, u10, u11, u12, u13, u20, u21, u22, u23, u30,
                        u31, u32, u33);
      }
    }
  } else {
    for (int kc = warp; kc < k_chunks; kc += 4) {
      const int g = (kc * 8) / eff_group;
      run_group_range(0, kc, kc + 1, 1, g, c00, c01, c02, c03, c10, c11, c12, c13,
                      c20, c21, c22, c23, c30, c31, c32, c33);
      if constexpr (FUSE_SILU) {
        run_group_range(n_out, kc, kc + 1, 1, g, u00, u01, u02, u03, u10, u11, u12,
                        u13, u20, u21, u22, u23, u30, u31, u32, u33);
      }
    }
  }

  auto scatter = [&](float r00, float r01, float r02, float r03, float r10,
                     float r11, float r12, float r13, float r20, float r21,
                     float r22, float r23, float r30, float r31, float r32,
                     float r33) {
    if constexpr (M_LE8) {
      s_red[warp][2 * t_id][g_id] = r00;
      s_red[warp][2 * t_id + 1][g_id] = r01;
      s_red[warp][2 * t_id][8 + g_id] = r10;
      s_red[warp][2 * t_id + 1][8 + g_id] = r11;
      if constexpr (kCb > 2) {
        s_red[warp][2 * t_id][16 + g_id] = r20;
        s_red[warp][2 * t_id + 1][16 + g_id] = r21;
        s_red[warp][2 * t_id][24 + g_id] = r30;
        s_red[warp][2 * t_id + 1][24 + g_id] = r31;
      }
    } else {
      s_red[warp][g_id][2 * t_id] = r00;
      s_red[warp][g_id][2 * t_id + 1] = r01;
      s_red[warp][g_id][8 + 2 * t_id] = r10;
      s_red[warp][g_id][8 + 2 * t_id + 1] = r11;
      s_red[warp][g_id + 8][2 * t_id] = r02;
      s_red[warp][g_id + 8][2 * t_id + 1] = r03;
      s_red[warp][g_id + 8][8 + 2 * t_id] = r12;
      s_red[warp][g_id + 8][8 + 2 * t_id + 1] = r13;
      if constexpr (kCb > 2) {
        s_red[warp][g_id][16 + 2 * t_id] = r20;
        s_red[warp][g_id][16 + 2 * t_id + 1] = r21;
        s_red[warp][g_id][24 + 2 * t_id] = r30;
        s_red[warp][g_id][24 + 2 * t_id + 1] = r31;
        s_red[warp][g_id + 8][16 + 2 * t_id] = r22;
        s_red[warp][g_id + 8][16 + 2 * t_id + 1] = r23;
        s_red[warp][g_id + 8][24 + 2 * t_id] = r32;
        s_red[warp][g_id + 8][24 + 2 * t_id + 1] = r33;
      }
    }
  };

  scatter(c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31,
          c32, c33);
  __syncthreads();

  auto reduce_col = [&](int r_loc, int lc) -> float {
    return (s_red[0][r_loc][lc] + s_red[1][r_loc][lc]) +
           (s_red[2][r_loc][lc] + s_red[3][r_loc][lc]);
  };

  const int lc = lane;
  const int col = col_base + lc;
  const bool col_ok = (lc < kTileN) && (col < n_out);
  float gv0 = col_ok ? reduce_col(warp, lc) : 0.f;
  float gv1 = col_ok ? reduce_col(warp + 4, lc) : 0.f;
  float gv2 = 0.f;
  float gv3 = 0.f;
  if constexpr (!M_LE8) {
    if (col_ok) {
      gv2 = reduce_col(warp + 8, lc);
      gv3 = reduce_col(warp + 12, lc);
    }
  }

  if constexpr (FUSE_SILU) {
    __syncthreads();
    scatter(u00, u01, u02, u03, u10, u11, u12, u13, u20, u21, u22, u23, u30,
            u31, u32, u33);
    __syncthreads();
    if (col_ok) {
      gv0 = silu_f32(gv0) * reduce_col(warp, lc);
      gv1 = silu_f32(gv1) * reduce_col(warp + 4, lc);
      if constexpr (!M_LE8) {
        gv2 = silu_f32(gv2) * reduce_col(warp + 8, lc);
        gv3 = silu_f32(gv3) * reduce_col(warp + 12, lc);
      }
    }
  } else if (bias != nullptr && col_ok) {
    const float bv = __half2float(__ldg(bias + col));
    gv0 += bv;
    gv1 += bv;
    if constexpr (!M_LE8) {
      gv2 += bv;
      gv3 += bv;
    }
  }

  if (col_ok) {
    if (warp < m_rem) {
      output[static_cast<size_t>(m0 + warp) * n_out + col] =
          __float2half_rn(gv0);
    }
    if (warp + 4 < m_rem) {
      output[static_cast<size_t>(m0 + warp + 4) * n_out + col] =
          __float2half_rn(gv1);
    }
    if constexpr (!M_LE8) {
      if (warp + 8 < m_rem) {
        output[static_cast<size_t>(m0 + warp + 8) * n_out + col] =
            __float2half_rn(gv2);
      }
      if (warp + 12 < m_rem) {
        output[static_cast<size_t>(m0 + warp + 12) * n_out + col] =
            __float2half_rn(gv3);
      }
    }
  }
}

// ============================================================================
// 3d. Native Turing m16n8k8 TensorCore WNA16 Kernel (M >= 2, ROW_MAJOR)
//     BN = 8 cols/CTA (col = blockIdx.x * 8 + g_id), 4 warps split K in
//     groups of 4 consecutive k_chunks (32 elems) so t_id = 0..3 loads are
//     100% coalesced along K, then warp-shuffled across t_id into m16n8k8!
// ============================================================================

template <bool IS_4BIT, bool FUSE_SILU, bool M_LE8>
__global__ __launch_bounds__(128, 4) void wna16_tc_row_sm75_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, const half* __restrict__ input,
    const half* __restrict__ bias, half* __restrict__ output, int m, int n_out,
    int n_weight, int k, int eff_group, int ng, bool has_zero,
    bool zeros_fp16) {
  constexpr int kVals = (FUSE_SILU ? 2 : 1) * (M_LE8 ? 2 : 4);
  __shared__ float s_red[4][32][kVals];

  const int bn8 = static_cast<int>(blockIdx.x);
  const int m0 = M_LE8 ? 0 : (static_cast<int>(blockIdx.y) * 16);
  const int m_rem = M_LE8 ? m : min(16, m - m0);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int k_chunks = k >> 3;

  const int col_w = bn8 * 8 + g_id;
  const bool col_w_ok = (col_w < n_out);
  const bool r0_ok = (g_id < m_rem);
  const bool r1_ok = (!M_LE8) && ((g_id + 8) < m_rem);
  const half* a_r0 = input + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * k;
  const half* a_r1 =
      input + static_cast<size_t>(m0 + (r1_ok ? (g_id + 8) : 0)) * k;

  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;

  auto run_chunk4 = [&](int row_off, int kc_base, float& d0, float& d1,
                        float& d2, float& d3) {
    const int c_row = col_w + row_off;
    const int kc_mine = kc_base + t_id;
    const bool mine_ok = col_w_ok && (kc_mine < k_chunks);
    uint32_t w4_m = 0u;
    uint2 w8_m = make_uint2(0u, 0u);
    uint32_t sc_m = 0u, zp_m = 0u;
    if (mine_ok) {
      const size_t off = static_cast<size_t>(c_row) * k_chunks + kc_mine;
      if constexpr (IS_4BIT) {
        w4_m = __ldcs(static_cast<const uint32_t*>(qweight) + off);
      } else {
        w8_m = __ldcs(static_cast<const uint2*>(qweight) + off);
      }
      const int g_idx = (kc_mine * 8) / eff_group;
      const half2 sch = __half2half2(
          load_wna16_scale_h(scales, c_row, g_idx, n_weight, ng, false));
      const half2 zph = __half2half2(load_wna16_zero_h(
          qzeros, c_row, g_idx, n_weight, ng, IS_4BIT ? 4 : 8, has_zero,
          zeros_fp16, false));
      sc_m = *reinterpret_cast<const uint32_t*>(&sch);
      zp_m = *reinterpret_cast<const uint32_t*>(&zph);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int kc = kc_base + s;
      if (kc >= k_chunks) break;
      const int src = g_id * 4 + s;
      const uint32_t sc_u = __shfl_sync(0xffffffffu, sc_m, src);
      const uint32_t zp_u = __shfl_sync(0xffffffffu, zp_m, src);
      const half2 sch = *reinterpret_cast<const half2*>(&sc_u);
      const half2 zph = *reinterpret_cast<const half2*>(&zp_u);
      half2 bh;
      if constexpr (IS_4BIT) {
        const uint32_t wq = __shfl_sync(0xffffffffu, w4_m, src);
        bh = wna16_pair_u4_to_h2(wq >> (t_id * 8), zph, sch);
      } else {
        const uint32_t wx = __shfl_sync(0xffffffffu, w8_m.x, src);
        const uint32_t wy = __shfl_sync(0xffffffffu, w8_m.y, src);
        const uint32_t wp = ((t_id < 2) ? wx : wy) >> ((t_id & 1) * 16);
        bh = wna16_pair_u8_to_h2(wp, zph, sch);
      }
      const int k_off = kc * 8 + 2 * t_id;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off)) : 0u;
      const uint32_t a1 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off)) : 0u;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh);
      if constexpr (M_LE8) {
        float t2 = 0.f, t3 = 0.f;
        mma_m16n8k8_f16_f32(d0, d1, t2, t3, a0, 0u, b0);
      } else {
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, b0);
      }
    }
  };

  for (int kc_base = warp * 4; kc_base < k_chunks; kc_base += 16) {
    run_chunk4(0, kc_base, c0, c1, c2, c3);
    if constexpr (FUSE_SILU) {
      run_chunk4(n_out, kc_base, u0, u1, u2, u3);
    }
  }

  s_red[warp][lane][0] = c0;
  s_red[warp][lane][1] = c1;
  if constexpr (!M_LE8) {
    s_red[warp][lane][2] = c2;
    s_red[warp][lane][3] = c3;
  }
  if constexpr (FUSE_SILU) {
    constexpr int u_off = M_LE8 ? 2 : 4;
    s_red[warp][lane][u_off + 0] = u0;
    s_red[warp][lane][u_off + 1] = u1;
    if constexpr (!M_LE8) {
      s_red[warp][lane][u_off + 2] = u2;
      s_red[warp][lane][u_off + 3] = u3;
    }
  }
  __syncthreads();
  if (warp != 0) return;

  const int col0 = bn8 * 8 + 2 * t_id;
  const int col1 = col0 + 1;
  auto rsum = [&](int idx) -> float {
    return (s_red[0][lane][idx] + s_red[1][lane][idx]) +
           (s_red[2][lane][idx] + s_red[3][lane][idx]);
  };
  auto emit_pair = [&](int row_local, float v0, float v1, float uv0,
                       float uv1) {
    const int mi = m0 + row_local;
    if constexpr (FUSE_SILU) {
      v0 = silu_f32(v0) * uv0;
      v1 = silu_f32(v1) * uv1;
    } else if (bias != nullptr) {
      if (col0 < n_out) v0 += __half2float(__ldg(bias + col0));
      if (col1 < n_out) v1 += __half2float(__ldg(bias + col1));
    }
    if (col0 < n_out) {
      output[static_cast<size_t>(mi) * n_out + col0] = __float2half_rn(v0);
    }
    if (col1 < n_out) {
      output[static_cast<size_t>(mi) * n_out + col1] = __float2half_rn(v1);
    }
  };
  constexpr int u_off = M_LE8 ? 2 : 4;
  if (r0_ok) {
    float uv0 = 0.f, uv1 = 0.f;
    if constexpr (FUSE_SILU) {
      uv0 = rsum(u_off);
      uv1 = rsum(u_off + 1);
    }
    emit_pair(g_id, rsum(0), rsum(1), uv0, uv1);
  }
  if constexpr (!M_LE8) {
    if (r1_ok) {
      float uv2 = 0.f, uv3 = 0.f;
      if constexpr (FUSE_SILU) {
        uv2 = rsum(u_off + 2);
        uv3 = rsum(u_off + 3);
      }
      emit_pair(g_id + 8, rsum(2), rsum(3), uv2, uv3);
    }
  }
}


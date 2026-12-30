// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Small-M (M <= 8) SM70 MXFP4 QPN MoE & Split-K Router
// Kernels (W13 KS=5 ZB32, W2 SG=4 W3 low-reg + fused shared fold, Router SK=5
// + zero-stack 4-warp Top-K).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "moe_fused_common.cuh"

namespace {

using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

static __device__ __forceinline__ int moe_small_fast_div_tok(int slot,
                                                             int topk) {
  if (topk == 8) return slot >> 3;
  if (topk == 6) return slot / 6;
  if (topk == 3) return slot / 3;
  return slot / topk;
}

// Small-M (M <= 24, K in {5120, 6144}) Split-K Zero-Barrier W13 Stage 1:
//   - grid=(I/32, ngroups_max, KS), 128 threads (2 warps gate, 2 warps up).
//   - Each warp owns 32 K-groups (512 cols) with __ldcs weights & __ldg x.
//   - <= 64 regs, 4 KiB SMEM, lmem == 0B!
template <int K, int KS>
__global__ __launch_bounds__(128, 6) void moe_qpn_w13_ks_zb32_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    float* __restrict__ part_gu, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff, int I,
    int S, int topk) {
  static_assert((K == 5120 && KS == 5) || (K == 6144 && KS == 6));
  constexpr int G = K >> 4;     // 320 or 384
  constexpr int SG = G >> 1;    // 160 or 192
  constexpr int G_KS = G / KS;  // 64
  constexpr int G_W = G_KS / 2; // 32

  __shared__ float cs[2][2][8 * 32];  // 4,096 B
  __shared__ int32_t slots[8];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;

  const int ks = static_cast<int>(blockIdx.z);
  const int e = gids[grp];
  const int N = 2 * I;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int proj = warp >> 1;  // 0 = gate, 1 = up
  const int lw = warp & 1;     // 0 or 1
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = static_cast<int>(blockIdx.x) + proj * (I >> 5);
  const int g0 = ks * G_KS + lw * G_W;
  const int gend = g0 + G_W;

  const uint2* const cb =
      reinterpret_cast<const uint2*>(qcodes) +
      (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  const uint8_t* const sb =
      qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;
  const float ep_sc = __ldg(gscales + e) * 16384.0f;

  for (int base = 0; base < cnt; base += 8) {
    if (base > 0) __syncthreads();
    const int rows = min(8, cnt - base);
    if (tid < 8) {
      slots[tid] = (tid < rows) ? perm[beg + base + tid] : 0;
    }
    const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
    const int safe_tok =
        (my_slot >= 0) ? moe_small_fast_div_tok(my_slot, topk) : 0;
    const half* const xr = x + static_cast<size_t>(safe_tok) * K;

    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint2 q_n[4];
    uint8_t sc_n[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q_n[i] = __ldcs(cb + static_cast<size_t>(g0 + i) * 32);
    }
    sc_n[0] = __ldg(sb + static_cast<size_t>(g0 >> 1) * 32);
    sc_n[1] = __ldg(sb + static_cast<size_t>((g0 >> 1) + 1) * 32);

#pragma unroll 1
    for (int g = g0; g < gend; g += 4) {
      uint2 q[4];
      uint8_t sc[2];
#pragma unroll
      for (int i = 0; i < 4; ++i) q[i] = q_n[i];
      sc[0] = sc_n[0];
      sc[1] = sc_n[1];
      if (g + 4 < gend) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          q_n[i] = __ldcs(cb + static_cast<size_t>(g + 4 + i) * 32);
        }
        sc_n[0] = __ldg(sb + static_cast<size_t>((g >> 1) + 2) * 32);
        sc_n[1] = __ldg(sb + static_cast<size_t>((g >> 1) + 3) * 32);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const half2 sc2 = qpn_e8m0_to_half2(sc[i >> 1]);
        half2 b0, b1, b2, b3, b4, b5, b6, b7;
        const uint4 a01 =
            __ldg(reinterpret_cast<const uint4*>(xr + (g + i) * 16));
        const uint4 a23 =
            __ldg(reinterpret_cast<const uint4*>(xr + (g + i) * 16 + 8));
        qpn_dequant8_tm(q[i].x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q[i].y, sc2, b4, b5, b6, b7);
        ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y,
                             *reinterpret_cast<const uint32_t*>(&b0),
                             *reinterpret_cast<const uint32_t*>(&b1));
        ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w,
                             *reinterpret_cast<const uint32_t*>(&b2),
                             *reinterpret_cast<const uint32_t*>(&b3));
        ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y,
                             *reinterpret_cast<const uint32_t*>(&b4),
                             *reinterpret_cast<const uint32_t*>(&b5));
        ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w,
                             *reinterpret_cast<const uint32_t*>(&b6),
                             *reinterpret_cast<const uint32_t*>(&b7));
      }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[proj][lw][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();

    const int col_base = static_cast<int>(blockIdx.x) * 32;
    const size_t ks_stride = static_cast<size_t>(ks) * S;
    for (int t = tid; t < rows * 32; t += 128) {
      const int row = t >> 5;
      const int col = t & 31;
      const int slot = slots[row];
      const size_t dst = ((ks_stride + slot) * 2) * I + col_base + col;
      part_gu[dst] = (cs[0][0][t] + cs[0][1][t]) * ep_sc;
      part_gu[dst + I] = (cs[1][0][t] + cs[1][1][t]) * ep_sc;
    }
  }
}

// Small-M W13 Split-K Reduce + SwiGLU + Prob Scale (grid=(I/32, S), 32 thr):
// 100% 128B coalesced loads from part_gu[KS, S, 2, I], lmem == 0B!
template <int KS>
__global__ __launch_bounds__(32, 16) void moe_qpn_w13_ks_swiglu_reduce_kernel(
    const float* __restrict__ part_gu, const float* __restrict__ probs,
    half* __restrict__ act_slots, int I, int S, float swiglu_limit) {
  static_assert(KS == 5 || KS == 6);
  const int slot = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  if (slot >= S || col >= I) return;

  const size_t step = static_cast<size_t>(S) * 2 * I;
  const size_t off_g = static_cast<size_t>(slot) * 2 * I + col;
  const size_t off_u = off_g + I;
  float gsum =
      ((__ldg(part_gu + off_g) + __ldg(part_gu + off_g + step)) +
       (__ldg(part_gu + off_g + 2 * step) + __ldg(part_gu + off_g + 3 * step))) +
      __ldg(part_gu + off_g + 4 * step);
  float usum =
      ((__ldg(part_gu + off_u) + __ldg(part_gu + off_u + step)) +
       (__ldg(part_gu + off_u + 2 * step) + __ldg(part_gu + off_u + 3 * step))) +
      __ldg(part_gu + off_u + 4 * step);
  if constexpr (KS == 6) {
    gsum += __ldg(part_gu + off_g + 5 * step);
    usum += __ldg(part_gu + off_u + 5 * step);
  }
  float gate = __half2float(__float2half_rn(gsum));
  float up = __half2float(__float2half_rn(usum));
  if (swiglu_limit > 0.0f) {
    gate = fminf(gate, swiglu_limit);
    up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
  }
  const float val =
      (gate / (1.0f + __expf(-gate))) * up * __ldg(probs + slot);
  act_slots[static_cast<size_t>(slot) * I + col] = __float2half_rn(val);
}

// Single-Kernel Zero-Barrier Zero-XS-SMEM W13 + SwiGLU (K in {5120, 6144}):
//   - grid=(I/32, ngroups_max), 256 thr (SPLITK=4: 4 gate + 4 up warps).
//   - Eliminates 17.4 KiB `xs` SMEM and ALL K-loop __syncthreads() barriers:
//     all activations stay L1-cached via __ldg, weights stream via __ldcs.
template <int K, int SPLITK>
__global__ __launch_bounds__(SPLITK * 64, (SPLITK == 4) ? 3 : 5) void
moe_qpn_w13_zb_swiglu_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    const float* __restrict__ probs, half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int I, int topk, float swiglu_limit) {
  static_assert(K == 5120 || K == 6144);
  static_assert(SPLITK == 2 || SPLITK == 4);
  constexpr int G = K >> 4;   // 320 or 384
  constexpr int SG = G >> 1;  // 160 or 192
  constexpr int G_W = G / SPLITK;

  __shared__ float cs[2][SPLITK][8 * 32];  // 8,192 B (SPLITK=4) or 4,096 B
  __shared__ int32_t slots[8];
  __shared__ float prob_sh[8];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;

  const int e = gids[grp];
  const int N = 2 * I;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int proj = warp / SPLITK;  // 0 = gate, 1 = up
  const int lw = warp % SPLITK;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = static_cast<int>(blockIdx.x) + proj * (I >> 5);
  const int g0 = lw * G_W;
  const int gend = g0 + G_W;

  const uint2* const cb =
      reinterpret_cast<const uint2*>(qcodes) +
      (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  const uint8_t* const sb =
      qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;
  const float ep_sc = __ldg(gscales + e) * 16384.0f;

  for (int base = 0; base < cnt; base += 8) {
    if (base > 0) __syncthreads();
    const int rows = min(8, cnt - base);
    if (tid < 8) {
      const int sl = (tid < rows) ? perm[beg + base + tid] : 0;
      slots[tid] = sl;
      prob_sh[tid] = (tid < rows) ? __ldg(probs + sl) : 0.0f;
    }
    const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
    const int safe_tok =
        (my_slot >= 0) ? moe_small_fast_div_tok(my_slot, topk) : 0;
    const half* const xr = x + static_cast<size_t>(safe_tok) * K;

    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint2 q_n[4];
    uint8_t sc_n[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q_n[i] = __ldcs(cb + static_cast<size_t>(g0 + i) * 32);
    }
    sc_n[0] = __ldg(sb + static_cast<size_t>(g0 >> 1) * 32);
    sc_n[1] = __ldg(sb + static_cast<size_t>((g0 >> 1) + 1) * 32);

#pragma unroll 1
    for (int g = g0; g < gend; g += 4) {
      uint2 q[4];
      uint8_t sc[2];
#pragma unroll
      for (int i = 0; i < 4; ++i) q[i] = q_n[i];
      sc[0] = sc_n[0];
      sc[1] = sc_n[1];
      if (g + 4 < gend) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          q_n[i] = __ldcs(cb + static_cast<size_t>(g + 4 + i) * 32);
        }
        sc_n[0] = __ldg(sb + static_cast<size_t>((g >> 1) + 2) * 32);
        sc_n[1] = __ldg(sb + static_cast<size_t>((g >> 1) + 3) * 32);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const half2 sc2 = qpn_e8m0_to_half2(sc[i >> 1]);
        half2 b0, b1, b2, b3, b4, b5, b6, b7;
        const uint4 a01 =
            __ldg(reinterpret_cast<const uint4*>(xr + (g + i) * 16));
        const uint4 a23 =
            __ldg(reinterpret_cast<const uint4*>(xr + (g + i) * 16 + 8));
        qpn_dequant8_tm(q[i].x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q[i].y, sc2, b4, b5, b6, b7);
        ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y,
                             *reinterpret_cast<const uint32_t*>(&b0),
                             *reinterpret_cast<const uint32_t*>(&b1));
        ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w,
                             *reinterpret_cast<const uint32_t*>(&b2),
                             *reinterpret_cast<const uint32_t*>(&b3));
        ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y,
                             *reinterpret_cast<const uint32_t*>(&b4),
                             *reinterpret_cast<const uint32_t*>(&b5));
        ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w,
                             *reinterpret_cast<const uint32_t*>(&b6),
                             *reinterpret_cast<const uint32_t*>(&b7));
      }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[proj][lw][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();

    const int col_base = static_cast<int>(blockIdx.x) * 32;
    for (int t = tid; t < rows * 32; t += SPLITK * 64) {
      float gsum = 0.0f;
      float usum = 0.0f;
#pragma unroll
      for (int w = 0; w < SPLITK; ++w) {
        gsum += cs[0][w][t];
        usum += cs[1][w][t];
      }
      const int row = t >> 5;
      const int col = t & 31;
      float gate = __half2float(__float2half_rn(gsum * ep_sc));
      float up = __half2float(__float2half_rn(usum * ep_sc));
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      const float val =
          (gate / (1.0f + __expf(-gate))) * up * prob_sh[row];
      act_slots[static_cast<size_t>(slots[row]) * I + col_base + col] =
          __float2half_rn(val);
    }
  }
}

// Small-M Split-Group W2 (I=288 or 576, M<=24, S<=144, SG=4, W2SK=3 = 96 thr):
//   - grid=(H/32, 4) = 640 CTAs = exact 8 CTAs/SM (1 wave on 80 V100 SMs!).
//   - MAX_M=8/16/24 -> 3.6 / 7.1 / 10.7 KiB SMEM (<= 85 KiB/SM @ 8 CTAs/SM
//     with MaxShared carveout), <= 80 regs, ZERO atomics, lmem == 0B!
template <int K, int SG, int MAX_M, int MAX_S>
__global__ __launch_bounds__(96, 8) void moe_qpn_w2_sg_w3_lowreg_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, float* __restrict__ w2_part, int N,
    int topk, int ngroups_max, int tokens) {
  static_assert(K == 288 || K == 576);
  constexpr int W2SK = 3;
  constexpr int G = K >> 4;     // 18 (K=288) or 36 (K=576)
  constexpr int GW = G / W2SK;  // 6  (K=288) or 12 (K=576)
  constexpr int SG_K = G >> 1;  // 9  (K=288) or 18 (K=576)

  __shared__ float acc[W2SK][MAX_M][33];
  __shared__ int32_t sgoff[MAX_S + 1];
  __shared__ int32_t sgid[MAX_S];
  __shared__ int32_t s_ngroups;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int sg = static_cast<int>(blockIdx.y);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int row2 = row0 | 2;
  const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  const int lane_r0 = (lane & ~3) | (lane & 1);
  const int lane_r2 = lane_r0 | 2;
  const int g0 = warp * GW;

  for (int tk = 0; tk < tokens; ++tk) {
    acc[warp][tk][lane] = 0.0f;
  }
  for (int i = tid; i <= ngroups_max; i += 96) {
    sgoff[i] = goff[i];
    if (i < ngroups_max) sgid[i] = gids[i];
  }
  __syncthreads();
  if (warp == 0) {
    int n = 0;
    for (int b = 0; b < ngroups_max; b += 32) {
      const int i = b + lane;
      n += __popc(__ballot_sync(0xFFFFFFFFu,
                                i < ngroups_max && sgoff[i + 1] > sgoff[i]));
    }
    if (lane == 0) s_ngroups = n;
  }
  __syncthreads();
  const int ngroups = s_ngroups;

  auto code_ptr_for = [&](int e) -> const uint2* {
    return reinterpret_cast<const uint2*>(qcodes) +
           (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  };
  auto scale_ptr_for = [&](int e) -> const uint8_t* {
    return qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG_K * 32 +
           lane;
  };

  uint2 q0_n = make_uint2(0u, 0u);
  uint2 q1_n = make_uint2(0u, 0u);
  uint8_t sc_n = 0u;
  if (sg < ngroups) {
    const int e0 = sgid[sg];
    const uint2* const cb0 = code_ptr_for(e0);
    const uint8_t* const sb0 = scale_ptr_for(e0);
    q0_n = __ldcs(cb0 + static_cast<size_t>(g0) * 32);
    q1_n = __ldcs(cb0 + static_cast<size_t>(g0 + 1) * 32);
    sc_n = __ldg(sb0 + static_cast<size_t>(g0 >> 1) * 32);
  }

#pragma unroll 1
  for (int grp = sg; grp < ngroups; grp += SG) {
    const int beg = sgoff[grp];
    const int cnt = sgoff[grp + 1] - beg;
    const int e = sgid[grp];
    const float ep_sc = __ldg(gscales + e) * 16384.0f;
    const uint2* const cb = code_ptr_for(e);
    const uint8_t* const sb = scale_ptr_for(e);
    const int next_grp = grp + SG;
    const bool has_next = (next_grp < ngroups);

    for (int base = 0; base < cnt; base += 8) {
      const int rows = min(8, cnt - base);
      const bool last_chunk = (base + 8 >= cnt);
      if (base > 0) {
        q0_n = __ldcs(cb + static_cast<size_t>(g0) * 32);
        q1_n = __ldcs(cb + static_cast<size_t>(g0 + 1) * 32);
        sc_n = __ldg(sb + static_cast<size_t>(g0 >> 1) * 32);
      }
      const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
      const int my_tok =
          (my_slot >= 0) ? moe_small_fast_div_tok(my_slot, topk) : -1;
      const half* const xr =
          act_slots + static_cast<size_t>((my_slot >= 0) ? my_slot : 0) * K;
      float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (int gi = 0; gi < GW; gi += 2) {
        const int g = g0 + gi;
        const uint2 q0 = q0_n;
        const uint2 q1 = q1_n;
        const uint8_t sc = sc_n;
        if (gi + 2 < GW) {
          q0_n = __ldcs(cb + static_cast<size_t>(g + 2) * 32);
          q1_n = __ldcs(cb + static_cast<size_t>(g + 3) * 32);
          sc_n = __ldg(sb + static_cast<size_t>((g >> 1) + 1) * 32);
        } else if (last_chunk && has_next) {
          const int ne = sgid[next_grp];
          const uint2* const ncb = code_ptr_for(ne);
          const uint8_t* const nsb = scale_ptr_for(ne);
          q0_n = __ldcs(ncb + static_cast<size_t>(g0) * 32);
          q1_n = __ldcs(ncb + static_cast<size_t>(g0 + 1) * 32);
          sc_n = __ldg(nsb + static_cast<size_t>(g0 >> 1) * 32);
        }
        const half2 sc2 = qpn_e8m0_to_half2(sc);
        half2 b0, b1, b2, b3, b4, b5, b6, b7;
        {
          const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
          const uint4 a23 =
              __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
          qpn_dequant8_tm(q0.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q0.y, sc2, b4, b5, b6, b7);
          ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
          ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
          ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y,
                               *reinterpret_cast<const uint32_t*>(&b4),
                               *reinterpret_cast<const uint32_t*>(&b5));
          ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w,
                               *reinterpret_cast<const uint32_t*>(&b6),
                               *reinterpret_cast<const uint32_t*>(&b7));
        }
        {
          const uint4 a01 =
              __ldg(reinterpret_cast<const uint4*>(xr + (g + 1) * 16));
          const uint4 a23 =
              __ldg(reinterpret_cast<const uint4*>(xr + (g + 1) * 16 + 8));
          qpn_dequant8_tm(q1.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q1.y, sc2, b4, b5, b6, b7);
          ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
          ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
          ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y,
                               *reinterpret_cast<const uint32_t*>(&b4),
                               *reinterpret_cast<const uint32_t*>(&b5));
          ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w,
                               *reinterpret_cast<const uint32_t*>(&b6),
                               *reinterpret_cast<const uint32_t*>(&b7));
        }
      }
      const int tok0 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r0);
      const int tok2 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r2);
      if (row0 < rows && tok0 >= 0) {
        float* const dst0 = &acc[warp][tok0][col0];
        dst0[0] += c[0] * ep_sc;
        dst0[1] += c[1] * ep_sc;
        dst0[4] += c[4] * ep_sc;
        dst0[5] += c[5] * ep_sc;
      }
      if (row2 < rows && tok2 >= 0) {
        float* const dst2 = &acc[warp][tok2][col0];
        dst2[0] += c[2] * ep_sc;
        dst2[1] += c[3] * ep_sc;
        dst2[4] += c[6] * ep_sc;
        dst2[5] += c[7] * ep_sc;
      }
    }
  }

  __syncthreads();
  float* const out_sg = w2_part + static_cast<size_t>(sg) * tokens * N;
  for (int t = tid; t < tokens * 32; t += 96) {
    const int tok = t >> 5;
    const int col = t & 31;
    out_sg[static_cast<size_t>(tok) * N + tile * 32 + col] =
        (acc[0][tok][col] + acc[1][tok][col]) + acc[2][tok][col];
  }
}

// Vectorized float4 initialization of W2 FP32 accumulator from optional FP16
// shared-expert output (or zero) before Expert-Major W2 accumulation.
__global__ __launch_bounds__(256, 4) void moe_qpn_w2_init_from_shared_kernel(
    const half* __restrict__ shared_fp16, float* __restrict__ out_f32,
    int numel4) {
  const int i =
      static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= numel4) return;
  float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (shared_fp16 != nullptr) {
    const half* sp = shared_fp16 + static_cast<size_t>(i) * 4;
    if ((reinterpret_cast<uintptr_t>(sp) & 7u) == 0u) {
      const uint2 sh = __ldg(reinterpret_cast<const uint2*>(sp));
      const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
      const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
      v = make_float4(s0.x, s0.y, s1.x, s1.y);
    } else {
      v = make_float4(__half2float(sp[0]), __half2float(sp[1]),
                      __half2float(sp[2]), __half2float(sp[3]));
    }
  }
  reinterpret_cast<float4*>(out_f32)[i] = v;
}

// Zero-SMEM, Zero-Barrier Expert-Major W2 for K=512 (H%128==0, M<=24):
//   - grid=(H/128, ngroups_max), 128 threads (4 warps, each warp owns 1
//     contiguous 32-col tile and streams all 32 K-groups = 8 KiB contiguously).
//   - All 48 CTAs of expert grp stream 1.5 MiB contiguous in HBM2 (725-750 GB/s),
//     0 B SMEM, 0 barriers, <= 64 regs, lmem == 0B!
__global__ __launch_bounds__(128, 8) void moe_qpn_w2_emajor_zb512_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, float* __restrict__ out_f32, int N,
    int topk, int ngroups_max) {
  constexpr int K = 512;
  constexpr int G = 32;
  constexpr int SG_K = 16;

  const int grp = static_cast<int>(blockIdx.y);
  if (grp >= ngroups_max) return;
  const int beg = __ldg(goff + grp);
  const int end = __ldg(goff + grp + 1);
  const int cnt = end - beg;
  if (cnt <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = static_cast<int>(blockIdx.x) * 4 + warp;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int row2 = row0 | 2;
  const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  const int lane_r0 = (lane & ~3) | (lane & 1);
  const int lane_r2 = lane_r0 | 2;

  const int e = __ldg(gids + grp);
  const float ep_sc = __ldg(gscales + e) * 16384.0f;
  const uint2* const cb =
      reinterpret_cast<const uint2*>(qcodes) +
      (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  const uint8_t* const sb =
      qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG_K * 32 + lane;

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
    const int my_tok =
        (my_slot >= 0) ? moe_small_fast_div_tok(my_slot, topk) : -1;
    const half* const xr =
        (my_slot >= 0) ? (act_slots + static_cast<size_t>(my_slot) * K)
                       : nullptr;
    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint2 q0_n = __ldcs(cb);
    uint2 q1_n = __ldcs(cb + 32);
    uint8_t sc_n = __ldg(sb);
#pragma unroll 1
    for (int sgi = 0; sgi < SG_K; ++sgi) {
      const uint2 q0 = q0_n;
      const uint2 q1 = q1_n;
      const uint8_t sc = sc_n;
      if (sgi + 1 < SG_K) {
        q0_n = __ldcs(cb + static_cast<size_t>((sgi + 1) * 2) * 32);
        q1_n = __ldcs(cb + static_cast<size_t>((sgi + 1) * 2 + 1) * 32);
        sc_n = __ldg(sb + static_cast<size_t>(sgi + 1) * 32);
      }
      const half2 sc2 = qpn_e8m0_to_half2(sc);
      const int k0 = sgi * 32;
      half2 b0, b1, b2, b3, b4, b5, b6, b7;
      {
        const uint4 a01 =
            (xr != nullptr) ? __ldg(reinterpret_cast<const uint4*>(xr + k0))
                            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a23 =
            (xr != nullptr) ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 8))
                            : make_uint4(0u, 0u, 0u, 0u);
        qpn_dequant8_tm(q0.x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q0.y, sc2, b4, b5, b6, b7);
        ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y,
                             *reinterpret_cast<const uint32_t*>(&b0),
                             *reinterpret_cast<const uint32_t*>(&b1));
        ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w,
                             *reinterpret_cast<const uint32_t*>(&b2),
                             *reinterpret_cast<const uint32_t*>(&b3));
        ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y,
                             *reinterpret_cast<const uint32_t*>(&b4),
                             *reinterpret_cast<const uint32_t*>(&b5));
        ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w,
                             *reinterpret_cast<const uint32_t*>(&b6),
                             *reinterpret_cast<const uint32_t*>(&b7));
      }
      {
        const uint4 a01 = (xr != nullptr)
                              ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 16))
                              : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a23 = (xr != nullptr)
                              ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 24))
                              : make_uint4(0u, 0u, 0u, 0u);
        qpn_dequant8_tm(q1.x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q1.y, sc2, b4, b5, b6, b7);
        ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y,
                             *reinterpret_cast<const uint32_t*>(&b0),
                             *reinterpret_cast<const uint32_t*>(&b1));
        ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w,
                             *reinterpret_cast<const uint32_t*>(&b2),
                             *reinterpret_cast<const uint32_t*>(&b3));
        ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y,
                             *reinterpret_cast<const uint32_t*>(&b4),
                             *reinterpret_cast<const uint32_t*>(&b5));
        ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w,
                             *reinterpret_cast<const uint32_t*>(&b6),
                             *reinterpret_cast<const uint32_t*>(&b7));
      }
    }
    const int tok0 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r0);
    const int tok2 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r2);
    if (row0 < rows && tok0 >= 0) {
      float* const dst0 =
          out_f32 + static_cast<size_t>(tok0) * N + tile * 32 + col0;
      atomicAdd(dst0 + 0, c[0] * ep_sc);
      atomicAdd(dst0 + 1, c[1] * ep_sc);
      atomicAdd(dst0 + 4, c[4] * ep_sc);
      atomicAdd(dst0 + 5, c[5] * ep_sc);
    }
    if (row2 < rows && tok2 >= 0) {
      float* const dst2 =
          out_f32 + static_cast<size_t>(tok2) * N + tile * 32 + col0;
      atomicAdd(dst2 + 0, c[2] * ep_sc);
      atomicAdd(dst2 + 1, c[3] * ep_sc);
      atomicAdd(dst2 + 4, c[6] * ep_sc);
      atomicAdd(dst2 + 5, c[7] * ep_sc);
    }
  }
}

// Coalesced float4 W2 Split-Group Reduce + Fused Shared Expert Fold:
// Waits on shared_done_ev RIGHT BEFORE launch so shared_stream overlaps W13+W2!
template <int SG>
__global__ __launch_bounds__(64, 8) void moe_qpn_w2_sg_red_kernel(
    const float* __restrict__ w2_part, const half* __restrict__ shared_fp16,
    float* __restrict__ out_f32, int tokens, int N) {
  const int tok = static_cast<int>(blockIdx.y);
  const int idx4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  const int n4 = N >> 2;
  if (tok >= tokens || idx4 >= n4) return;

  const size_t stride4 = static_cast<size_t>(tokens) * n4;
  const size_t base4 = static_cast<size_t>(tok) * n4 + idx4;
  const auto* p4 = reinterpret_cast<const float4*>(w2_part);
  float4 acc = __ldg(p4 + base4);
#pragma unroll
  for (int sg = 1; sg < SG; ++sg) {
    const float4 v = __ldg(p4 + static_cast<size_t>(sg) * stride4 + base4);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  if (shared_fp16 != nullptr) {
    const half* sp = shared_fp16 + static_cast<size_t>(tok) * N + idx4 * 4;
    if ((reinterpret_cast<uintptr_t>(sp) & 7u) == 0u) {
      const uint2 sh = __ldg(reinterpret_cast<const uint2*>(sp));
      const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sh.x));
      const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sh.y));
      acc.x += s0.x;
      acc.y += s0.y;
      acc.z += s1.x;
      acc.w += s1.y;
    } else {
      acc.x += __half2float(sp[0]);
      acc.y += __half2float(sp[1]);
      acc.z += __half2float(sp[2]);
      acc.w += __half2float(sp[3]);
    }
  }
  reinterpret_cast<float4*>(out_f32)[base4] = acc;
}

// Volta HMMA884 Split-K=5 Router GEMM (M<=24, K=5120, E%8==0):
//   - MTILES=1 (M<=8), 2 (M<=16), 3 (M<=24): loads 3.9 MiB W ONCE across all M!
//   - grid=(E/8, 5) = 240 CTAs (E=384, exact 3 CTAs/SM) or 80 CTAs (E=128), 256 thr.
//   - Double-buffered 8.4 KiB SMEM W tile (100% coalesced 128B __ldcs), branchless
//     L1-hot __ldg x, 4 K-steps x 2*MTILES HMMA884 per warp -> lmem == 0B!
template <int MTILES>
__global__ __launch_bounds__(256, 3) void v41_router_sk5_hmma_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    float* __restrict__ ws_part, int32_t num_tokens, int32_t num_experts) {
  static_assert(MTILES == 1 || MTILES == 2 || MTILES == 3);
  constexpr int H = 5120;
  __shared__ union {
    __align__(16) half w[2][8][264];
    float red[8][8][9];
  } s_mem;

  const int e0 = static_cast<int>(blockIdx.x) * 8;
  if (e0 >= num_experts) return;
  const int sk = static_cast<int>(blockIdx.y);
  const int m_base = static_cast<int>(blockIdx.z) * (MTILES * 8);
  const int k_start = sk * 1024;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int w_ld_row = tid >> 5;
  const int w_ld_c8 = (tid & 31) * 8;
  const int k_sub = warp * 32 + qp * 8;
  const half* x_rows[MTILES];
#pragma unroll
  for (int mt = 0; mt < MTILES; ++mt) {
    const int tok_mt = m_base + mt * 8 + r;
    const int safe_tok = (tok_mt < num_tokens) ? tok_mt : 0;
    x_rows[mt] = x_fp16 + static_cast<size_t>(safe_tok) * H;
  }
  const half* const w_row =
      w_fp16 + static_cast<size_t>(e0 + w_ld_row) * H + w_ld_c8;

  float c[MTILES][8];
#pragma unroll
  for (int mt = 0; mt < MTILES; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mt][i] = 0.0f;
  }
  *reinterpret_cast<uint4*>(&s_mem.w[0][w_ld_row][w_ld_c8]) =
      __ldcs(reinterpret_cast<const uint4*>(w_row + k_start));
  __syncthreads();
  int buf = 0;

#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int k_base = k_start + step * 256;
    uint4 next_w{};
    if (step < 3) {
      next_w = __ldcs(reinterpret_cast<const uint4*>(w_row + k_base + 256));
    }
    const uint4 b01 = *reinterpret_cast<const uint4*>(&s_mem.w[buf][r][k_sub]);
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
      const uint4 a01 =
          __ldg(reinterpret_cast<const uint4*>(x_rows[mt] + k_base + k_sub));
      ONECAT_QPN_MMA_8N8K4(c[mt], a01.x, a01.y, b01.x, b01.y);
      ONECAT_QPN_MMA_8N8K4(c[mt], a01.z, a01.w, b01.z, b01.w);
    }
    if (step < 3) {
      *reinterpret_cast<uint4*>(&s_mem.w[buf ^ 1][w_ld_row][w_ld_c8]) = next_w;
      __syncthreads();
      buf ^= 1;
    }
  }
  __syncthreads();

  const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int out_col = (((lane >> 1) & 1) << 1);
#pragma unroll
  for (int mt = 0; mt < MTILES; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = c[mt][i];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      if (qp == 0) {
        const int r_loc = out_row | (i & 2);
        const int c_loc = out_col | (i & 1) | ((i >> 2) << 2);
        s_mem.red[warp][r_loc][c_loc] = v;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int r_loc = tid >> 3;
      const int c_loc = tid & 7;
      const int tok = m_base + mt * 8 + r_loc;
      if (tok < num_tokens) {
        const float sum =
            ((s_mem.red[0][r_loc][c_loc] + s_mem.red[1][r_loc][c_loc]) +
             (s_mem.red[2][r_loc][c_loc] + s_mem.red[3][r_loc][c_loc])) +
            ((s_mem.red[4][r_loc][c_loc] + s_mem.red[5][r_loc][c_loc]) +
             (s_mem.red[6][r_loc][c_loc] + s_mem.red[7][r_loc][c_loc]));
        ws_part[(static_cast<size_t>(tok) * 5 + sk) * num_experts + e0 + c_loc] =
            sum;
      }
    }
    if constexpr (MTILES > 1) {
      if (mt + 1 < MTILES) __syncthreads();
    }
  }
}

// Single-CTA 8-Warp In-Register Split-K=5 Reduce + sqrt(softplus) + Top-K +
// Optional First-Occurrence Route Planner (M<=8, S<=64, <384,6>/<128,3>):
//   - grid=1, 256 thr (1 warp/token), 100% register-resident r_raw/r_sel
//     (zero 24 KiB SMEM score table, zero K-loop __syncwarp, lmem == 0B!).
template <int E, int K>
__global__ __launch_bounds__(256, 1) void v41_router_sk5_topk_plan_kernel(
    const float* __restrict__ ws_part, const float* __restrict__ bias_fp32,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ out_perm, int32_t* __restrict__ out_gids,
    int32_t* __restrict__ out_goff, int32_t num_tokens,
    float routed_scaling_factor, bool norm_topk_prob) {
  static_assert((E % 32) == 0);
  static_assert(8 * K <= 64);
  constexpr int ELEMS = E / 32;

  __shared__ float s_top_w[8][K];
  __shared__ int32_t s_ids[64];
  __shared__ int32_t s_gid_idx[64];
  __shared__ int32_t s_goff_head[64];
  __shared__ int32_t s_w0_heads;
  __shared__ int32_t s_w0_cnt;
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (warp < num_tokens) {
    const float* const tp = ws_part + static_cast<size_t>(warp) * 5 * E;
    float r_raw[ELEMS];
    float r_sel[ELEMS];
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
      const int e = j * 32 + lane;
      const float x = ((__ldg(tp + e) + __ldg(tp + E + e)) +
                       (__ldg(tp + 2 * E + e) + __ldg(tp + 3 * E + e))) +
                      __ldg(tp + 4 * E + e);
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      r_raw[j] = s;
      r_sel[j] = s + b;
    }

#pragma unroll
    for (int kk = 0; kk < K; ++kk) {
      float bv = -INFINITY;
      int32_t bi = E;
#pragma unroll
      for (int j = 0; j < ELEMS; ++j) {
        const float v = r_sel[j];
        const int32_t e = j * 32 + lane;
        if (v > bv || (v == bv && e < bi)) {
          bv = v;
          bi = e;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      const int32_t safe_id = (bi >= 0 && bi < E) ? bi : 0;
      const int win_j = safe_id >> 5;
      const int win_lane = safe_id & 31;
      if (lane == win_lane) {
        float rw = 0.0f;
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
          if (j == win_j) {
            rw = r_raw[j];
            r_sel[j] = -INFINITY;
          }
        }
        s_top_w[warp][kk] = rw;
      }
      if (lane == 0) {
        s_ids[warp * K + kk] = safe_id;
      }
    }
    __syncwarp();

    if (lane < K) {
      float sum_w = 0.0f;
#pragma unroll
      for (int kk = 0; kk < K; ++kk) sum_w += s_top_w[warp][kk];
      const float scale = (norm_topk_prob && sum_w > 0.0f)
                              ? (routed_scaling_factor / (sum_w + 1e-20f))
                              : routed_scaling_factor;
      const size_t out_off = static_cast<size_t>(warp) * K + lane;
      out_ids[out_off] = s_ids[out_off];
      out_weights[out_off] = s_top_w[warp][lane] * scale;
    }
  }

  if (out_perm == nullptr) return;
  __syncthreads();

  const int S = num_tokens * K;
  const int ngroups_max = (S < E) ? S : E;
  int32_t my_e = -1;
  int first_idx = tid;
  int rank_in_grp = 0;
  int grp_cnt = 0;
  int head_val = 0;
  int cnt_val = 0;
  int h_inc = 0;
  int c_inc = 0;

  if (tid < 64) {
    my_e = (tid < S) ? s_ids[tid] : -1;
    if (my_e >= 0) {
      for (int j = 0; j < S; ++j) {
        if (s_ids[j] == my_e) {
          if (j < first_idx) first_idx = j;
          if (j < tid) ++rank_in_grp;
          ++grp_cnt;
        }
      }
    }
    const bool is_head = (my_e >= 0) && (first_idx == tid);
    head_val = is_head ? 1 : 0;
    cnt_val = is_head ? grp_cnt : 0;
    h_inc = head_val;
    c_inc = cnt_val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nh = __shfl_up_sync(0xFFFFFFFFu, h_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
      if (lane >= off) {
        h_inc += nh;
        c_inc += nc;
      }
    }
    if (warp == 0 && lane == 31) {
      s_w0_heads = h_inc;
      s_w0_cnt = c_inc;
    }
  }
  __syncthreads();

  if (tid < 64) {
    const int h_base = (warp == 1) ? s_w0_heads : 0;
    const int c_base = (warp == 1) ? s_w0_cnt : 0;
    const int h_exc = h_base + h_inc - head_val;
    const int c_exc = c_base + c_inc - cnt_val;
    s_gid_idx[tid] = h_exc;
    s_goff_head[tid] = c_exc;
    if (warp == 1 && lane == 31) {
      s_tot_ng = h_base + h_inc;
      s_tot_pos = c_base + c_inc;
    }
  }
  __syncthreads();

  if (tid < 64) {
    if (my_e >= 0) {
      const int base = s_goff_head[first_idx];
      out_perm[base + rank_in_grp] = tid;
      if (first_idx == tid) {
        const int g = s_gid_idx[tid];
        out_gids[g] = my_e;
        out_goff[g] = base;
      }
    }
    const int tot_ng = s_tot_ng;
    const int tot_pos = s_tot_pos;
    for (int g = tot_ng + tid; g <= ngroups_max; g += 64) {
      out_goff[g] = tot_pos;
      if (g < ngroups_max) out_gids[g] = 0;
    }
  }
}

// Single-CTA Parallel 1-Warp/Token Split-K=5 Reduce + sqrt(softplus) + Top-K +
// Optional Fast SMEM-Histogram Route Planner for M<=24, S<=144 (<384,6>/<128,3>):
//   - Launch with 384 thr (M<=12) or 768 thr (M<=24): 1 warp per token (ZERO
//     token loop!), 100% register-resident r_raw/r_sel, lmem == 0B!
//   - Phase 2: 1-pass O(1) parallel SMEM histogram + warp-prefix compaction
//     over E experts (eliminates 144-iter O(S^2) scan, ~4.3 KiB SMEM)!
template <int E, int K, int MAX_M = 24>
__global__ __launch_bounds__(768, 1) void v41_router_sk5_topk_plan_m24_kernel(
    const float* __restrict__ ws_part, const float* __restrict__ bias_fp32,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ out_perm, int32_t* __restrict__ out_gids,
    int32_t* __restrict__ out_goff, int32_t num_tokens,
    float routed_scaling_factor, bool norm_topk_prob) {
  static_assert((E % 32) == 0 && E <= 384);
  static_assert(MAX_M == 24 || MAX_M == 48);
  constexpr int ELEMS = E / 32;
  constexpr int kEWarps = E / 32;

  __shared__ float s_top_w[MAX_M][K];
  __shared__ int32_t s_ids[MAX_M * K];
  __shared__ int32_t s_cnt[E];
  __shared__ int32_t s_cur[E];
  __shared__ int32_t s_w_act[kEWarps];
  __shared__ int32_t s_w_cnt[kEWarps];
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;

  // Phase 1: 1 warp per token (1 pass for M<=24, 2 passes for M=25..48).
  for (int tok = warp; tok < num_tokens; tok += num_warps) {
    const float* const tp = ws_part + static_cast<size_t>(tok) * 5 * E;
    float r_raw[ELEMS];
    float r_sel[ELEMS];
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
      const int e = j * 32 + lane;
      const float x = ((__ldg(tp + e) + __ldg(tp + E + e)) +
                       (__ldg(tp + 2 * E + e) + __ldg(tp + 3 * E + e))) +
                      __ldg(tp + 4 * E + e);
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      r_raw[j] = s;
      r_sel[j] = s + b;
    }

#pragma unroll
    for (int kk = 0; kk < K; ++kk) {
      float bv = -INFINITY;
      int32_t bi = E;
#pragma unroll
      for (int j = 0; j < ELEMS; ++j) {
        const float v = r_sel[j];
        const int32_t e = j * 32 + lane;
        if (v > bv || (v == bv && e < bi)) {
          bv = v;
          bi = e;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      const int32_t safe_id = (bi >= 0 && bi < E) ? bi : 0;
      const int win_j = safe_id >> 5;
      const int win_lane = safe_id & 31;
      if (lane == win_lane) {
        float rw = 0.0f;
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
          if (j == win_j) {
            rw = r_raw[j];
            r_sel[j] = -INFINITY;
          }
        }
        s_top_w[tok][kk] = rw;
      }
      if (lane == 0) {
        s_ids[tok * K + kk] = safe_id;
      }
    }
    __syncwarp();

    if (lane < K) {
      float sum_w = 0.0f;
#pragma unroll
      for (int kk = 0; kk < K; ++kk) sum_w += s_top_w[tok][kk];
      const float scale = (norm_topk_prob && sum_w > 0.0f)
                              ? (routed_scaling_factor / (sum_w + 1e-20f))
                              : routed_scaling_factor;
      const size_t out_off = static_cast<size_t>(tok) * K + lane;
      out_ids[out_off] = s_ids[out_off];
      out_weights[out_off] = s_top_w[tok][lane] * scale;
    }
  }

  if (out_perm == nullptr) return;
  if (tid < E) s_cnt[tid] = 0;
  __syncthreads();

  // Phase 2: O(1) parallel SMEM histogram + 2-level warp-prefix compaction.
  const int S = num_tokens * K;
  const int ngroups_max = (S < E) ? S : E;
  if (tid < S) {
    const int32_t e = s_ids[tid];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int c = 0;
  int act = 0;
  int a_inc = 0;
  int c_inc = 0;
  if (tid < E) {
    c = s_cnt[tid];
    act = (c > 0) ? 1 : 0;
    a_inc = act;
    c_inc = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
      if (lane >= off) {
        a_inc += na;
        c_inc += nc;
      }
    }
    if (lane == 31) {
      s_w_act[warp] = a_inc;
      s_w_cnt[warp] = c_inc;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int wa = (lane < kEWarps) ? s_w_act[lane] : 0;
    const int wc = (lane < kEWarps) ? s_w_cnt[lane] : 0;
    int wa_inc = wa;
    int wc_inc = wc;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
      if (lane >= off) {
        wa_inc += na;
        wc_inc += nc;
      }
    }
    if (lane < kEWarps) {
      s_w_act[lane] = wa_inc - wa;
      s_w_cnt[lane] = wc_inc - wc;
    }
    if (lane == kEWarps - 1) {
      s_tot_ng = wa_inc;
      s_tot_pos = wc_inc;
    }
  }
  __syncthreads();

  if (tid < E) {
    const int p_exc = s_w_cnt[warp] + c_inc - c;
    s_cur[tid] = p_exc;
    if (act) {
      const int g_exc = s_w_act[warp] + a_inc - act;
      out_gids[g_exc] = tid;
      out_goff[g_exc] = p_exc;
    }
  }
  const int tot_ng = s_tot_ng;
  const int tot_pos = s_tot_pos;
  for (int g = tot_ng + tid; g <= ngroups_max; g += static_cast<int>(blockDim.x)) {
    out_goff[g] = tot_pos;
    if (g < ngroups_max) out_gids[g] = 0;
  }
  __syncthreads();

  if (tid < S) {
    const int32_t e = s_ids[tid];
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_cur[e], 1);
      out_perm[pos] = tid;
    }
  }
}

}  // namespace

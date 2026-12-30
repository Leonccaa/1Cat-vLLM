// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.0.0 — L2 SM70 Native MXFP4 QPN Decode W13 SwiGLU & W2 Zero-Barrier
// Route-Sum Kernels.
// Included from moe_mxfp4_decode.cu.

#include "moe_fused_common.cuh"

namespace {

using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

template <int K, int XCH>
__global__ __launch_bounds__(256, (XCH <= 4) ? 3 : 2) void moe_qpn_w13_swiglu_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    const float* __restrict__ probs, half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int intermediate, int topk,
    float swiglu_limit) {
  static_assert(K == 5120 || K == 6144);
  constexpr int SPLITK = 4;
  constexpr int MMAX = 8;
  constexpr int XROW = XCH * 16 + 8;
  constexpr int XV = XCH * 2;
  constexpr int XPL = XV * MMAX / 32;
  constexpr int XS_BYTES = SPLITK * 2 * MMAX * XROW * 2;
  constexpr int CS_BYTES = 2 * SPLITK * 256 * 4;
  __shared__ const half* xrows[MMAX];
  __shared__ int32_t slots[MMAX];
  __shared__ float prob_sh[MMAX];
  __shared__ __align__(16) unsigned char
      smem[XS_BYTES > CS_BYTES ? XS_BYTES : CS_BYTES];
  auto xs = reinterpret_cast<half(*)[2][MMAX][XROW]>(smem);
  auto cs = reinterpret_cast<float (*)[256]>(smem);

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];
  const int N = 2 * intermediate;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int proj = warp / SPLITK;
  const int local_warp = warp % SPLITK;
  const int tile = blockIdx.x + proj * (intermediate >> 5);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int G = K >> 4;
  constexpr int Gq = G / SPLITK;
  constexpr int SG = G >> 1;
  const int g0 = local_warp * Gq;
  const int gend = g0 + Gq;

  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  const uint8_t* sb =
      qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;

  uint2 qv[XCH];
  uint8_t sv[XCH / 2];
  auto load_weights = [&](int gc) {
#pragma unroll
    for (int gi = 0; gi < XCH; ++gi) {
      qv[gi] = __ldcs(cb + static_cast<size_t>(gc + gi) * 32);
    }
#pragma unroll
    for (int si = 0; si < XCH / 2; ++si) {
      sv[si] = __ldg(sb + static_cast<size_t>((gc >> 1) + si) * 32);
    }
  };
  load_weights(g0);

  for (int base = 0; base < cnt; base += MMAX) {
    const int rows = min(MMAX, cnt - base);
    __syncthreads();
    if (threadIdx.x < MMAX) {
      const int m = threadIdx.x;
      const int slot = (m < rows) ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + static_cast<size_t>(slot / topk) * K;
      prob_sh[m] = (m < rows) ? probs[slot] : 0.0f;
    }
    __syncthreads();
    if (base > 0) load_weights(g0);

    uint4 xp[XPL];
    auto load_x = [&](int gc) {
#pragma unroll
      for (int i = 0; i < XPL; ++i) {
        const int idx = lane + 32 * i;
        const int row = idx / XV;
        const int piece = idx % XV;
        const int k = gc * 16 + piece * 8;
        xp[i] = (row < rows)
                    ? *reinterpret_cast<const uint4*>(xrows[row] + k)
                    : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_x = [&](int buf) {
#pragma unroll
      for (int i = 0; i < XPL; ++i) {
        const int idx = lane + 32 * i;
        const int row = idx / XV;
        const int piece = idx % XV;
        *reinterpret_cast<uint4*>(&xs[local_warp][buf][row][piece * 8]) = xp[i];
      }
    };
    if (proj == 0) {
      load_x(g0);
      store_x(0);
    }
    __syncthreads();

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;
    int buf = 0;
    for (int gc = g0; gc < gend; gc += XCH) {
      uint2 q[XCH];
      uint8_t sc[XCH / 2];
#pragma unroll
      for (int gi = 0; gi < XCH; ++gi) q[gi] = qv[gi];
#pragma unroll
      for (int si = 0; si < XCH / 2; ++si) sc[si] = sv[si];
      const bool more = (gc + XCH) < gend;
      if (more) {
        load_weights(gc + XCH);
        if (proj == 0) load_x(gc + XCH);
      }
#pragma unroll
      for (int gi = 0; gi < XCH; ++gi) {
        const half2 sc2 = qpn_e8m0_to_half2(sc[gi >> 1]);
        half2 b0, b1, b2, b3, b4, b5, b6, b7;
        qpn_dequant8_tm(q[gi].x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q[gi].y, sc2, b4, b5, b6, b7);
        const uint4 a01 =
            *reinterpret_cast<const uint4*>(&xs[local_warp][buf][r][gi * 16]);
        const uint4 a23 = *reinterpret_cast<const uint4*>(
            &xs[local_warp][buf][r][gi * 16 + 8]);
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
      if (more) {
        if (proj == 0) store_x(buf ^ 1);
        __syncthreads();
        buf ^= 1;
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();
    const float ep_sc = gscales[e] * 16384.0f;
    for (int t = threadIdx.x; t < 256; t += blockDim.x) {
      float gsum = 0.0f;
      float usum = 0.0f;
#pragma unroll
      for (int w = 0; w < SPLITK; ++w) {
        gsum += cs[w][t];
        usum += cs[w + SPLITK][t];
      }
      const int row = t >> 5;
      const int col = t & 31;
      if (row < rows) {
        float gate = __half2float(__float2half_rn(gsum * ep_sc));
        float up = __half2float(__float2half_rn(usum * ep_sc));
        if (swiglu_limit > 0.0f) {
          gate = fminf(gate, swiglu_limit);
          up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
        }
        const float val = (gate / (1.0f + __expf(-gate))) * up * prob_sh[row];
        act_slots[static_cast<size_t>(slots[row]) * intermediate +
                  static_cast<size_t>(blockIdx.x) * 32 + col] =
            __float2half_rn(val);
      }
    }
  }
}

// Zero-Barrier High-Occupancy W2 + Fused Route Sum + Optional Shared Expert Fold
// (T <= 64, S <= 384, I in {576 (W2SK=9, 288 thr), 640 (W2SK=10, 320 thr)}):
//   - 160 CTAs (exact 2 CTAs/SM = 18..20 warps/SM on 80 V100 SMs), ZERO
//     __syncthreads() inside the entire expert loop!
//   - Each warp independently software-pipelines __ldcs expert weights while
// Expert-Striped Zero-Barrier High-Occupancy W2 + Fused Route Sum + Optional
// Shared Expert Fold (T <= 64, S <= 384, I in {288, 576, 640}):
//   - 160 CTAs (2 CTAs/SM) x NW in {12, 16} warps/CTA = 24..32 warps/SM!
//   - Each warp streams ALL K-groups of its own disjoint experts contiguously
//     with 1-deep 2-group __ldcs prefetch -> 100% DRAM row-buffer locality,
//     9x fewer SMEM atomics, ZERO K-split barriers, 63-70 regs, lmem == 0B!
template <int K_DIM, int NW, int MAX_TOK, int MAX_GRP>
__global__ __launch_bounds__(NW * 32, (NW == 8) ? 3 : 2) void
moe_qpn_w2_route_zb_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const half* __restrict__ shared_fp16,
    float* __restrict__ out_f32, int N, int topk, int ngroups_max, int tokens) {
  constexpr int K = K_DIM;
  constexpr int MMAX = 8;
  constexpr int G = K >> 4;
  constexpr int SG = G >> 1;
  static_assert((K & 31) == 0);

  __shared__ float acc[MAX_TOK][33];
  __shared__ int32_t sgoff[MAX_GRP + 1];
  __shared__ int32_t sgid[MAX_GRP];
  __shared__ int32_t s_ngroups;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int row2 = row0 | 2;
  const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  const int lane_r0 = (lane & ~3) | (lane & 1);
  const int lane_r2 = lane_r0 | 2;

  for (int i = tid; i < tokens * 32; i += NW * 32) {
    acc[i >> 5][i & 31] = 0.0f;
  }
  for (int i = tid; i <= ngroups_max; i += NW * 32) {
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

  auto fast_div_tok = [&](int slot) -> int {
    if (topk == 8) return slot >> 3;
    if (topk == 6) return slot / 6;
    if (topk == 3) return slot / 3;
    return slot / topk;
  };

  for (int grp = warp; grp < ngroups; grp += NW) {
    const int beg = sgoff[grp];
    const int cnt = sgoff[grp + 1] - beg;
    if (cnt <= 0) continue;
    const int e = sgid[grp];
    const float ep_sc = __ldg(gscales + e) * 16384.0f;
    const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                      (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 +
                      lane;
    const uint8_t* sb =
        qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;

    for (int base = 0; base < cnt; base += MMAX) {
      const int rows = min(MMAX, cnt - base);
      const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
      const int my_tok = (my_slot >= 0) ? fast_div_tok(my_slot) : -1;
      const half* const xr =
          (my_slot >= 0) ? (act_slots + static_cast<size_t>(my_slot) * K)
                         : nullptr;
      float c[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) c[i] = 0.0f;

      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t sc = __ldg(sb);
#pragma unroll 1
      for (int sg = 0; sg < SG; ++sg) {
        uint2 nq0, nq1;
        uint8_t nsc;
        if (sg + 1 < SG) {
          nq0 = __ldcs(cb + static_cast<size_t>(sg + 1) * 64);
          nq1 = __ldcs(cb + static_cast<size_t>(sg + 1) * 64 + 32);
          nsc = __ldg(sb + static_cast<size_t>(sg + 1) * 32);
        }
        const half2 sc2 = qpn_e8m0_to_half2(sc);
        const int k0 = sg * 32;
        {
          half2 b0, b1, b2, b3, b4, b5, b6, b7;
          qpn_dequant8_tm(q0.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q0.y, sc2, b4, b5, b6, b7);
          const uint4 a01 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0))
                  : make_uint4(0u, 0u, 0u, 0u);
          const uint4 a23 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 8))
                  : make_uint4(0u, 0u, 0u, 0u);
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
          half2 b0, b1, b2, b3, b4, b5, b6, b7;
          qpn_dequant8_tm(q1.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q1.y, sc2, b4, b5, b6, b7);
          const uint4 a01 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 16))
                  : make_uint4(0u, 0u, 0u, 0u);
          const uint4 a23 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 24))
                  : make_uint4(0u, 0u, 0u, 0u);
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
        if (sg + 1 < SG) {
          q0 = nq0;
          q1 = nq1;
          sc = nsc;
        }
      }

      const int tok0 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r0);
      const int tok2 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r2);
      if (row0 < rows && tok0 >= 0) {
        float* const dst0 = &acc[tok0][col0];
        atomicAdd(dst0 + 0, c[0] * ep_sc);
        atomicAdd(dst0 + 1, c[1] * ep_sc);
        atomicAdd(dst0 + 4, c[4] * ep_sc);
        atomicAdd(dst0 + 5, c[5] * ep_sc);
      }
      if (row2 < rows && tok2 >= 0) {
        float* const dst2 = &acc[tok2][col0];
        atomicAdd(dst2 + 0, c[2] * ep_sc);
        atomicAdd(dst2 + 1, c[3] * ep_sc);
        atomicAdd(dst2 + 4, c[6] * ep_sc);
        atomicAdd(dst2 + 5, c[7] * ep_sc);
      }
    }
  }

  __syncthreads();
  for (int t = tid; t < tokens * 32; t += NW * 32) {
    const int tok = t >> 5;
    const int col = t & 31;
    float v = acc[tok][col];
    if (shared_fp16 != nullptr) {
      v += __half2float(
          shared_fp16[static_cast<size_t>(tok) * N + tile * 32 + col]);
    }
    out_f32[static_cast<size_t>(tok) * N + tile * 32 + col] = v;
  }
}

}  // namespace

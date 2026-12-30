// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Native MXFP4 QPN Mid-Batch / Prefill MoE & V41 Router (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "../common/func_attr_once.hpp"
#include "onecat/comm.h"
#include "moe_fused_common.cuh"
#include "moe_mxfp4_prefill_bm128.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::silu_f32;
using onecat::sm70::moe_detail::launch_moe_count_experts;
using onecat::sm70::moe_detail::launch_moe_qpn_decode_fused;
using onecat::sm70::moe_detail::launch_moe_qpn_route_small_or_mid;
using onecat::sm70::moe_detail::launch_moe_qpn_w13_k;
using onecat::sm70::moe_detail::launch_moe_scatter_slots;
using onecat::sm70::moe_detail::launch_v41_router_hmma_scores;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

__global__ __launch_bounds__(256, 4) void moe_qpn_compact_prefix_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_cursors, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int num_experts, int ngroups_max) {
  __shared__ int32_t s_w_act[8];
  __shared__ int32_t s_w_cnt[8];
  __shared__ int32_t s_next_ng;
  __shared__ int32_t s_next_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int prev_ng = 0;
  int prev_pos = 0;
  for (int base = 0; base < num_experts; base += 256) {
    const int e = base + tid;
    const int c = (e < num_experts) ? __ldg(expert_counts + e) : 0;
    const int act = (c > 0) ? 1 : 0;

    int a_inc = act;
    int c_inc = c;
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
    __syncthreads();

    if (warp == 0) {
      const int wa = (lane < 8) ? s_w_act[lane] : 0;
      const int wc = (lane < 8) ? s_w_cnt[lane] : 0;
      int wa_inc = wa;
      int wc_inc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
        const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
        if (lane >= off) {
          wa_inc += na;
          wc_inc += nc;
        }
      }
      if (lane < 8) {
        s_w_act[lane] = wa_inc - wa;
        s_w_cnt[lane] = wc_inc - wc;
      }
      if (lane == 7) {
        s_next_ng = prev_ng + wa_inc;
        s_next_pos = prev_pos + wc_inc;
      }
    }
    __syncthreads();

    if (e < num_experts) {
      const int p_exc = prev_pos + s_w_cnt[warp] + c_inc - c;
      expert_cursors[e] = p_exc;
      if (act) {
        const int g_exc = prev_ng + s_w_act[warp] + a_inc - act;
        gids[g_exc] = e;
        goff[g_exc] = p_exc;
      }
    }
    prev_ng = s_next_ng;
    prev_pos = s_next_pos;
    __syncthreads();
  }

  for (int g = prev_ng + tid; g <= ngroups_max; g += 256) {
    goff[g] = prev_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

template <int BM>
__global__ void moe_qpn_build_mtiles_kernel(const int32_t* __restrict__ goff,
                                            int num_groups,
                                            int32_t* __restrict__ tile_grp,
                                            int32_t* __restrict__ tile_base,
                                            int32_t* __restrict__ tile_cnt) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;
  const int cnt = goff[g + 1] - goff[g];
  if (cnt <= 0) return;
  const int nt = (cnt + BM - 1) / BM;
  const int off = atomicAdd(tile_cnt, nt);
  for (int i = 0; i < nt; ++i) {
    tile_grp[off + i] = g;
    tile_base[off + i] = i * BM;
  }
}

// Decode & Mid-batch K=5120 Fused Gate+Up + Clipped SwiGLU + Route Weight
// (256 threads = 4 warps gate + 4 warps up sharing SMEM activation chunks).

template <int K, int W2SK>
__global__ __launch_bounds__(W2SK * 32, 2) void moe_qpn_w2_mid_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    half* __restrict__ down_slots, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff, int N) {
  constexpr int MMAX = 8;
  constexpr int G = K >> 4;
  constexpr int GW = G / W2SK;
  constexpr int SG = G >> 1;
  constexpr int SGW = GW >> 1;
  constexpr int XROW = K + 8;
  constexpr int PIECES = K >> 3;
  constexpr int BLOCK = W2SK * 32;
  constexpr int XPT = (MMAX * PIECES) / BLOCK;
  static_assert((MMAX * PIECES) % BLOCK == 0, "XPT must divide evenly");

  const int grp = static_cast<int>(blockIdx.x);
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;

  __shared__ __align__(16) half xs[MMAX][XROW];
  __shared__ float cs[W2SK][256];
  __shared__ int32_t slots[MMAX];

  const int e = gids[grp];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.y);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int g0 = warp * GW;

  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  const uint8_t* sb =
      qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;
  const float ep_sc = gscales[e] * 16384.0f;

  uint2 q[GW];
  uint8_t s[SGW];
#pragma unroll
  for (int i = 0; i < GW; ++i) {
    q[i] = __ldcs(cb + static_cast<size_t>(g0 + i) * 32);
  }
#pragma unroll
  for (int i = 0; i < SGW; ++i) {
    s[i] = __ldg(sb + static_cast<size_t>((g0 >> 1) + i) * 32);
  }

  for (int base = 0; base < cnt; base += MMAX) {
    const int rows = min(MMAX, cnt - base);
    if (tid < MMAX) {
      slots[tid] = (tid < rows) ? perm[beg + base + tid] : 0;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < XPT; ++i) {
      const int idx = tid + i * BLOCK;
      const int row = idx / PIECES;
      const int pc = idx % PIECES;
      *reinterpret_cast<uint4*>(&xs[row][pc * 8]) =
          (row < rows)
              ? *reinterpret_cast<const uint4*>(
                    act_slots + static_cast<size_t>(slots[row]) * K + pc * 8)
              : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < GW; ++i) {
      const int g = g0 + i;
      const half2 sc2 = qpn_e8m0_to_half2(s[i >> 1]);
      half2 b0, b1, b2, b3, b4, b5, b6, b7;
      qpn_dequant8_tm(q[i].x, sc2, b0, b1, b2, b3);
      qpn_dequant8_tm(q[i].y, sc2, b4, b5, b6, b7);
      const uint4 a01 = *reinterpret_cast<const uint4*>(&xs[r][g * 16]);
      const uint4 a23 = *reinterpret_cast<const uint4*>(&xs[r][g * 16 + 8]);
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
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();
    for (int t = tid; t < 256; t += blockDim.x) {
      const int row = t >> 5;
      const int col = t & 31;
      if (row < rows) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < W2SK; ++w) v += cs[w][t];
        down_slots[static_cast<size_t>(slots[row]) * N +
                   static_cast<size_t>(tile) * 32 + col] =
            __float2half_rn(v * ep_sc);
      }
    }
    __syncthreads();
  }
}

// Prefill V7: Unified Volta HMMA884 QPN MXFP4 GEMM for BOTH W13 (IsW13=true:
// gathers x[perm[pos]/topk] -> gate_up[pos, 2*I]) and W2 (IsW13=false: reads
// act_sorted[pos] -> down_slots[pos or perm[pos], H]).
// MB=8 (WM=1, WN=4, BM=64, BN=128, 128 threads, 4 CTAs/SM): loads & dequants
// each weight ONCE across all 64 rows (16 HMMAs/dequant, 2x less weight BW &
// dequant ALU!) and stages output through bank-free SMEM for 128B coalesced stores.
template <int WM, int WN, int MB, int BK, bool IsW13, bool ContigOut>
__global__ __launch_bounds__(32 * WM * WN, (WM == 1) ? 4 : 2)
void moe_qpn_pf_v7_gemm_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    half* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int N, int K, int topk) {
  constexpr int BM_W = MB * 8;
  constexpr int BM = WM * BM_W;
  constexpr int THREADS = 32 * WM * WN;
  constexpr int AS_STRIDE = BK + 8;
  constexpr int SG_STEP = BK / 32;
  constexpr int VECS_PER_ROW = BK / 8;
  constexpr int TOTAL_VECS = BM * VECS_PER_ROW;
  constexpr int VECS_PER_T = (TOTAL_VECS + THREADS - 1) / THREADS;
  constexpr int VECS_PER_SGI = (VECS_PER_T + SG_STEP - 1) / SG_STEP;
  static_assert(VECS_PER_SGI <= 2, "moe_qpn_pf_v7_gemm_kernel VECS_PER_SGI<=2");

  // N-tiles on blockIdx.x, M-tiles on blockIdx.y so all N-tiles of the same
  // expert run concurrently and share activations in L2 (9x W13 / 40x W2).
  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int base = tile_base[t_idx];
  const int beg = goff[grp];
  const int rows = min(BM, goff[grp + 1] - beg - base);
  if (rows <= 0) return;
  const int e = gids[grp];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int m_off = (WM == 1) ? 0 : ((wid / WN) * BM_W);
  const int wn = wid % WN;

  const int n_tiles = N >> 5;
  const int tn = static_cast<int>(blockIdx.x) * WN + wn;
  const int w_rows = min(BM_W, max(0, rows - m_off));
  const bool valid = (tn < n_tiles) && (w_rows > 0);
  const int safe_tn = valid ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* xrows[BM];
  __shared__ int32_t out_rows[(IsW13 || ContigOut) ? 1 : BM];
  __shared__ int32_t s_meta[3];

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    if (tid < rows) {
      const int pos = beg + base + tid;
      if constexpr (IsW13) {
        const int s = perm[pos];
        xrows[tid] = src_act + static_cast<size_t>(s / topk) * K;
      } else {
        xrows[tid] = src_act + static_cast<size_t>(pos) * K;
        if constexpr (!ContigOut) {
          out_rows[tid] = perm[pos];
        }
      }
    } else {
      xrows[tid] = nullptr;
      if constexpr (!IsW13 && !ContigOut) {
        out_rows[tid] = 0;
      }
    }
  }
  __syncthreads();

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4;
  const int SG = G >> 1;

  const uint2* cb0 = reinterpret_cast<const uint2*>(qcodes) +
                     (static_cast<size_t>(e) * n_tiles + safe_tn) * G * 32 +
                     lane;
  const uint8_t* sb0 =
      qscales + (static_cast<size_t>(e) * n_tiles + safe_tn) * SG * 32 + lane;

  float c0[MB][8];
#pragma unroll
  for (int m = 0; m < MB; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c0[m][i] = 0.0f;
    }
  }

  auto load_a_one = [&](int k_off, int v) -> uint4 {
    const int idx = tid + v * THREADS;
    if (v < VECS_PER_T && idx < TOTAL_VECS) {
      const int ar = idx / VECS_PER_ROW;
      const int ac = (idx % VECS_PER_ROW) * 8;
      const half* ptr = xrows[ar];
      return (ptr != nullptr && (k_off + ac < K))
                 ? __ldg(reinterpret_cast<const uint4*>(ptr + k_off + ac))
                 : make_uint4(0, 0, 0, 0);
    }
    return make_uint4(0, 0, 0, 0);
  };
  auto store_a_one = [&](int buf, int v, const uint4& val) {
    const int idx = tid + v * THREADS;
    if (v < VECS_PER_T && idx < TOTAL_VECS) {
      const int ar = idx / VECS_PER_ROW;
      const int ac = (idx % VECS_PER_ROW) * 8;
      *reinterpret_cast<uint4*>(&As[buf][ar][ac]) = val;
    }
  };

#pragma unroll
  for (int v = 0; v < VECS_PER_T; ++v) {
    store_a_one(0, v, load_a_one(0, v));
  }
  uint2 qa0 = valid ? __ldg(cb0) : make_uint2(0, 0);
  uint2 qa1 = valid ? __ldg(cb0 + 32) : make_uint2(0, 0);
  uint8_t sa = valid ? __ldg(sb0) : 0u;
  cb0 += 64;
  sb0 += 32;
  __syncthreads();

  int cur_buf = 0;
  const int n_ksteps = (K + BK - 1) / BK;

  for (int ks = 0; ks < n_ksteps; ++ks) {
#pragma unroll
    for (int sgi = 0; sgi < SG_STEP; ++sgi) {
      const int sg = ks * SG_STEP + sgi;
      const int k_loc = sgi * 32;
      uint4 a_reg = make_uint4(0, 0, 0, 0);
      if (ks + 1 < n_ksteps) {
        a_reg = load_a_one((ks + 1) * BK, sgi * VECS_PER_SGI);
      }
      half2 sca{};
      if (sg < SG && valid) {
        sca = qpn_e8m0_to_half2(sa);
        const half* as_base = &As[cur_buf][m_off + r][k_loc];
        half2 b0, b1, b2, b3;
        uint4 a_buf[MB];
        qpn_dequant8_tm(qa0.x, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        qpn_dequant8_tm(qa0.y, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE + 8);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        if (sg + 1 < SG) {
          qa0 = __ldg(cb0);
          sa = __ldg(sb0);
        }
      }
      if (ks + 1 < n_ksteps) {
        store_a_one(cur_buf ^ 1, sgi * VECS_PER_SGI, a_reg);
      }
      if constexpr (VECS_PER_SGI >= 2) {
        if (ks + 1 < n_ksteps) {
          a_reg = load_a_one((ks + 1) * BK, sgi * VECS_PER_SGI + 1);
        }
      }
      if (sg < SG && valid) {
        const half* as_base = &As[cur_buf][m_off + r][k_loc + 16];
        half2 b0, b1, b2, b3;
        uint4 a_buf[MB];
        qpn_dequant8_tm(qa1.x, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        qpn_dequant8_tm(qa1.y, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE + 8);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        if (sg + 1 < SG) {
          qa1 = __ldg(cb0 + 32);
          cb0 += 64;
          sb0 += 32;
        }
      }
      if constexpr (VECS_PER_SGI >= 2) {
        if (ks + 1 < n_ksteps) {
          store_a_one(cur_buf ^ 1, sgi * VECS_PER_SGI + 1, a_reg);
        }
      }
    }

    if (ks + 1 < n_ksteps) {
      __syncthreads();
      cur_buf ^= 1;
    }
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int qp_ep = (lane >> 2) & 3;
  const int wid_ep = tid >> 5;
  const int wn_ep = wid_ep % WN;
  const int m_off_ep = (WM == 1) ? 0 : ((wid_ep / WN) * BM_W);

  // Coalesced 128-bit SMEM-staged epilogue when BK >= 64 (reuses As[] with 0 extra SMEM!).
  if constexpr (BK >= 64 && WN == 4 && (IsW13 || ContigOut)) {
    constexpr int CS_STRIDE = 136;  // 128 + 8 bank-free padding; BM*136 <= 2*BM*72
    __syncthreads();
    half* cs = &As[0][0][0];
    if (valid) {
      const float ep_sc = gscales[e_ep] * 16384.0f;
      const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int col_a = (lane & 2);
      const int c_loc = wn_ep * 32 + qp_ep * 8;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int r0 = m_off_ep + mb * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < rows_ep) {
          half* dst = cs + r0 * CS_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
        }
        if (r2 < rows_ep) {
          half* dst = cs + r2 * CS_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
        }
      }
    }
    __syncthreads();
    const int bn_base = static_cast<int>(blockIdx.x) * 128;
    const int n_vecs = rows_ep * 16;
    for (int idx = tid; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) * 8;
      if (bn_base + ac < N) {
        *reinterpret_cast<uint4*>(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * N + bn_base +
            ac) = *reinterpret_cast<const uint4*>(cs + ar * CS_STRIDE + ac);
      }
    }
  } else if (valid) {
    const float ep_sc = gscales[e_ep] * 16384.0f;
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nb0 = (static_cast<int>(blockIdx.x) * WN + wn_ep) * 32 + qp_ep * 8;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off_ep + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows_ep) {
        const int dst_r0 =
            (IsW13 || ContigOut) ? (beg_base_ep + r0) : out_rows[r0];
        half* dst = dst_out + static_cast<size_t>(dst_r0) * N + nb0;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
      }
      if (r2 < rows_ep) {
        const int dst_r2 =
            (IsW13 || ContigOut) ? (beg_base_ep + r2) : out_rows[r2];
        half* dst = dst_out + static_cast<size_t>(dst_r2) * N + nb0;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
      }
    }
  }
}

// Vectorized 128-bit Clipped SwiGLU + Route Weight (gate_up[S, 2*I] -> act[S, I], ~45 us).
__global__ __launch_bounds__(128, 8) void moe_qpn_swiglu_prob_kernel(
    const half* __restrict__ gate_up, const float* __restrict__ probs,
    const int32_t* __restrict__ perm, half* __restrict__ act_sorted,
    int num_slots, int inter, float swiglu_limit) {
  const int pos = static_cast<int>(blockIdx.x);
  if (pos >= num_slots) return;
  const float p = __ldg(probs + __ldg(perm + pos));
  const int i8 = inter >> 3;
  const half* g_row = gate_up + static_cast<size_t>(pos) * (2 * inter);
  const half* u_row = g_row + inter;
  half* dst_row = act_sorted + static_cast<size_t>(pos) * inter;
  for (int i = static_cast<int>(threadIdx.x); i < i8; i += 128) {
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(g_row) + i);
    const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_row) + i);
    const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
    uint32_t oa[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&ga[j]));
      const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&ua[j]));
      float g0 = gf.x, g1 = gf.y, u0 = uf.x, u1 = uf.y;
      if (swiglu_limit > 0.0f) {
        g0 = fminf(g0, swiglu_limit);
        g1 = fminf(g1, swiglu_limit);
        u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
        u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
      }
      const half2 out2 = __floats2half2_rn((g0 / (1.0f + __expf(-g0))) * u0 * p,
                                           (g1 / (1.0f + __expf(-g1))) * u1 * p);
      oa[j] = *reinterpret_cast<const uint32_t*>(&out2);
    }
    reinterpret_cast<uint4*>(dst_row)[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
  }
}

static __device__ __forceinline__ void qpn_accum_half4(uint2 u, float4& sum) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  sum.x += a.x;
  sum.y += a.y;
  sum.z += b.x;
  sum.w += b.y;
}

// Coalesced slice-aware route-sum: 256T (4 elems/thread -> contiguous 256B
// uint2 __ldcs loads + gap-free 512B float4 stores), warp-broadcast inv_perm,
// and 3-deep rolling unrolled top_k==6 fast path (<= 28 regs, zero atomics).
__global__ __launch_bounds__(256, 4) void moe_qpn_route_sum_fp32_kernel(
    const half* __restrict__ down_slice, const int32_t* __restrict__ inv_perm,
    const half* __restrict__ shared_fp16, float* __restrict__ out_f32,
    int num_tokens, int top_k, int hidden_size, int n_off, int n_slice,
    int valid_cols) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int col = (static_cast<int>(blockIdx.x) * 256 + tid) * 4;
  const bool active = (col < valid_cols);
  const int g_col = n_off + col;

  for (int tok = static_cast<int>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int>(gridDim.y)) {
    const size_t base_slot = static_cast<size_t>(tok) * top_k;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (top_k == 6) {
      int32_t r0, r1, r2, r3, r4, r5;
      if (inv_perm != nullptr) {
        const int32_t lane_inv =
            (lane < 6) ? __ldg(inv_perm + base_slot + lane) : -1;
        r0 = __shfl_sync(0xFFFFFFFFu, lane_inv, 0);
        r1 = __shfl_sync(0xFFFFFFFFu, lane_inv, 1);
        r2 = __shfl_sync(0xFFFFFFFFu, lane_inv, 2);
        r3 = __shfl_sync(0xFFFFFFFFu, lane_inv, 3);
        r4 = __shfl_sync(0xFFFFFFFFu, lane_inv, 4);
        r5 = __shfl_sync(0xFFFFFFFFu, lane_inv, 5);
      } else {
        const int32_t b = static_cast<int32_t>(base_slot);
        r0 = b;
        r1 = b + 1;
        r2 = b + 2;
        r3 = b + 3;
        r4 = b + 4;
        r5 = b + 5;
      }
      if (active) {
        auto ld_row = [&](int32_t row_idx) -> uint2 {
          return (row_idx >= 0)
                     ? __ldcs(reinterpret_cast<const uint2*>(
                           down_slice +
                           static_cast<size_t>(row_idx) * n_slice + col))
                     : make_uint2(0u, 0u);
        };
        uint2 u0 = ld_row(r0);
        uint2 u1 = ld_row(r1);
        uint2 u2 = ld_row(r2);
        qpn_accum_half4(u0, sum);
        u0 = ld_row(r3);
        qpn_accum_half4(u1, sum);
        u1 = ld_row(r4);
        qpn_accum_half4(u2, sum);
        u2 = ld_row(r5);
        qpn_accum_half4(u0, sum);
        const uint2 sh_u =
            (shared_fp16 != nullptr)
                ? __ldcs(reinterpret_cast<const uint2*>(
                      shared_fp16 + static_cast<size_t>(tok) * hidden_size +
                      g_col))
                : make_uint2(0u, 0u);
        qpn_accum_half4(u1, sum);
        qpn_accum_half4(u2, sum);
        if (shared_fp16 != nullptr) {
          qpn_accum_half4(sh_u, sum);
        }
        *reinterpret_cast<float4*>(
            out_f32 + static_cast<size_t>(tok) * hidden_size + g_col) = sum;
      }
    } else if (active) {
      for (int k = 0; k < top_k; ++k) {
        const int32_t row_idx =
            (inv_perm != nullptr) ? __ldg(inv_perm + base_slot + k)
                                  : static_cast<int32_t>(base_slot + k);
        if (row_idx < 0) continue;
        const uint2 u = __ldcs(reinterpret_cast<const uint2*>(
            down_slice + static_cast<size_t>(row_idx) * n_slice + col));
        qpn_accum_half4(u, sum);
      }
      if (shared_fp16 != nullptr) {
        const uint2 u = __ldcs(reinterpret_cast<const uint2*>(
            shared_fp16 + static_cast<size_t>(tok) * hidden_size + g_col));
        qpn_accum_half4(u, sum);
      }
      *reinterpret_cast<float4*>(
          out_f32 + static_cast<size_t>(tok) * hidden_size + g_col) = sum;
    }
  }
}

bool qpn_is_fast_shape(int H, int I) {
  return (H == 5120 && (I == 288 || I == 576 || I == 640)) ||
         (H == 6144 && I == 512);
}

inline int qpn_bm64_max_tiles(int S, int ngroups_max) {
  return ngroups_max + (S - ngroups_max) / 64;
}

bool qpn_can_use_bm64(int M, int E, int top_k, int H, int I) {
  const int64_t s64 = static_cast<int64_t>(M) * top_k;
  if (s64 <= 0 || s64 > 2147483647LL) return false;
  const int S = static_cast<int>(s64);
  const bool fast_shape = qpn_is_fast_shape(H, I);
  if (fast_shape &&
      ((M <= 8 && S <= 64) || (M <= 64 && S <= 384 && E <= 512))) {
    return false;
  }
  const bool use_mid = (M <= 192 && fast_shape);
  const bool use_inv_perm = (!use_mid && !(S <= 64 || (S <= 512 && E <= 512)));
  const int ngroups_max = std::min(S, E);
  const int64_t mt64 =
      static_cast<int64_t>(ngroups_max) + (s64 - ngroups_max) / 64LL;
  return use_inv_perm && (s64 >= 16LL * E) && ((H % 64) == 0) && (I >= 64) &&
         ((I % 32) == 0) && (mt64 <= 65535LL);
}

size_t qpn_bm64_base_ws(int M, int E, int top_k, int I) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  const int max_tiles = std::max(1, qpn_bm64_max_tiles(S, ngroups_max));
  const size_t act_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t counts_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t gids_bytes =
      align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
  const size_t goff_bytes = align_up_size(
      static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);
  const size_t perm_bytes =
      align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t tg_bytes =
      align_up_size(static_cast<size_t>(max_tiles) * sizeof(int32_t), 256u);
  return act_bytes + 2u * counts_bytes + gids_bytes + goff_bytes +
         2u * perm_bytes + 2u * tg_bytes + 256u;
}

size_t qpn_bm64_min_ws(int M, int E, int top_k, int H, int I) {
  const int S = M * top_k;
  const int min_slice = std::min(H, 256);
  const size_t min_down =
      align_up_size(static_cast<size_t>(S) * min_slice * sizeof(half), 256u);
  return qpn_bm64_base_ws(M, E, top_k, I) + min_down;
}


OnecatStatus moe_mxfp4_qpn_chunk_fp32(
    OnecatComm comm, const half* hidden, const uint8_t* w13_qcodes,
    const uint8_t* w13_qscales, const float* w13_gscales,
    const uint8_t* w2_qcodes, const uint8_t* w2_qscales,
    const float* w2_gscales, const int32_t* expert_ids,
    const float* expert_weights, const half* shared_fp16,
    OnecatEvent shared_done_ev, float* out_f32, uint8_t* ws, size_t ws_bytes,
    int M, int E, int top_k, int H, int I, float swiglu_limit,
    OnecatStream stream, cudaStream_t cu_stream) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  OnecatStatus st = ONECAT_OK;
  const auto finish_ar = [&]() -> OnecatStatus {
    return (comm != nullptr)
               ? onecat_comm_all_reduce(comm, out_f32, out_f32,
                                        static_cast<size_t>(M) * H,
                                        ONECAT_DTYPE_FP32, stream)
               : ONECAT_OK;
  };

  // Fast 3-launch decode & mid-batch verify path (M <= 64, S <= 384):
  // H=5120 (I in {288, 576, 640}) or H=6144 (I=512). ZERO cudaMemsetAsync!
  const bool fast_shape = qpn_is_fast_shape(H, I);
  const bool use_fused_route_w2 =
      fast_shape && ((M <= 8 && S <= 64) || (M <= 64 && S <= 384 && E <= 512));
  if (use_fused_route_w2) {
    st = launch_moe_qpn_decode_fused(
        hidden, w13_qcodes, w13_qscales, w13_gscales, w2_qcodes, w2_qscales,
        w2_gscales, expert_ids, expert_weights, shared_fp16, shared_done_ev,
        out_f32, ws, ws_bytes, M, E, top_k, H, I, swiglu_limit, stream,
        cu_stream);
    return (st == ONECAT_OK) ? finish_ar() : st;
  }

  // Prefill path: expert-contiguous 8-band descending sorted BM=64 planner +
  // single-launch BM=64 W13 (8W or fused 8W+in-CTA split-K=2 256T 16W/SM, or
  // fallback <3>/<4> for odd I/32) + BM=64xBN=256 W2 (256T, 16W/SM, 64 KiB L1)
  // + coalesced 256T route_sum.
  if (qpn_can_use_bm64(M, E, top_k, H, I)) {
    const int max_tiles = qpn_bm64_max_tiles(S, ngroups_max);
    const size_t need_min = qpn_bm64_min_ws(M, E, top_k, H, I);
    if (ws_bytes < need_min) {
      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "onecat_moe_mxfp4_qpn_forward_fp32: workspace too small "
                    "(got %zu B, need >= %zu B for bm64 M=%d)",
                    ws_bytes, need_min, M);
      onecat::detail::set_last_error(msg);
      return ONECAT_ERR_OOM;
    }

    int cur_dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&cur_dev);
    if (dev_err != cudaSuccess) {
      return onecat::detail::check_cuda(
          dev_err, "moe_mxfp4_qpn_chunk_fp32(cudaGetDevice)");
    }
    static onecat::sm70::FuncAttrOnce bm64_w2_exact_carveout;
    static onecat::sm70::FuncAttrOnce bm64_w2_gen_carveout;
    const bool w2_exact_shape = ((I & 63) == 0) && ((H & 255) == 0);
    if (w2_exact_shape) {
      st = bm64_w2_exact_carveout.ensure_carveout(
          reinterpret_cast<const void*>(
              onecat::sm70::moe_detail::moe_qpn_pf_zb_bm64_bn256_w2_kernel<
                  true>),
          cur_dev, 50, "moe_qpn_pf_zb_bm64_bn256_w2_kernel<true>");
    } else {
      st = bm64_w2_gen_carveout.ensure_carveout(
          reinterpret_cast<const void*>(
              onecat::sm70::moe_detail::moe_qpn_pf_zb_bm64_bn256_w2_kernel<
                  false>),
          cur_dev, 50, "moe_qpn_pf_zb_bm64_bn256_w2_kernel<false>");
    }
    if (st != ONECAT_OK) return st;

    const size_t act_bytes = align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
    const size_t counts_bytes = align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
    const size_t gids_bytes = align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
    const size_t goff_bytes = align_up_size(static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);
    const size_t perm_bytes = align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
    const size_t tg_bytes = align_up_size(static_cast<size_t>(std::max(1, max_tiles)) * sizeof(int32_t), 256u);

    size_t off = 0;
    auto* act_buf = reinterpret_cast<half*>(ws + off); off += act_bytes;
    auto* counts = reinterpret_cast<int32_t*>(ws + off); off += counts_bytes;
    auto* cursors = reinterpret_cast<int32_t*>(ws + off); off += counts_bytes;
    auto* gids = reinterpret_cast<int32_t*>(ws + off); off += gids_bytes;
    auto* goff = reinterpret_cast<int32_t*>(ws + off); off += goff_bytes;
    auto* perm = reinterpret_cast<int32_t*>(ws + off); off += perm_bytes;
    auto* inv_perm = reinterpret_cast<int32_t*>(ws + off); off += perm_bytes;
    auto* tile_grp = reinterpret_cast<int32_t*>(ws + off); off += tg_bytes;
    auto* tile_base = reinterpret_cast<int32_t*>(ws + off); off += tg_bytes;
    auto* tile_cnt = reinterpret_cast<int32_t*>(ws + off); off += 256u;
    auto* down_slice = reinterpret_cast<half*>(ws + off);
    const size_t avail_down = (ws_bytes > off) ? (ws_bytes - off) : 0u;

    constexpr int kW2Bn = 256;
    int n_slice = H;
    const size_t full_down = static_cast<size_t>(S) * H * sizeof(half);
    if (full_down > avail_down) {
      int max_cols =
          static_cast<int>(avail_down / (static_cast<size_t>(S) * sizeof(half)));
      max_cols = (max_cols / kW2Bn) * kW2Bn;
      if (max_cols < kW2Bn) max_cols = std::min(H, kW2Bn);
      const int n_slices = ceil_div(H, max_cols);
      n_slice = ceil_div(ceil_div(H, n_slices), kW2Bn) * kW2Bn;
      if (n_slice > max_cols) n_slice = max_cols;
    }

    st = onecat::detail::check_cuda(
        cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                        cu_stream),
        "moe_qpn cudaMemsetAsync(counts)");
    if (st != ONECAT_OK) return st;

    st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
    if (st != ONECAT_OK) return st;

    moe_qpn_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, gids, goff, E, ngroups_max);
    st = check_kernel_launch("moe_qpn_compact_prefix_kernel");
    if (st != ONECAT_OK) return st;

    st = launch_moe_scatter_slots(expert_ids, cursors, perm, inv_perm, S, E,
                                  cu_stream);
    if (st != ONECAT_OK) return st;

    st = onecat::sm70::moe_detail::launch_moe_qpn_prefill_plan_and_w13(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
        perm, gids, goff, tile_grp, tile_base, tile_cnt, ngroups_max, max_tiles,
        I, H, top_k, swiglu_limit, cur_dev, cu_stream);
    if (st != ONECAT_OK) return st;

    for (int n0 = 0; n0 < H; n0 += n_slice) {
      const int cur_cols = std::min(n_slice, H - n0);
      const dim3 grid_w2(static_cast<unsigned>(ceil_div(cur_cols >> 5, 8)),
                         static_cast<unsigned>(max_tiles));
      if (w2_exact_shape && ((cur_cols & 255) == 0)) {
        onecat::sm70::moe_detail::moe_qpn_pf_zb_bm64_bn256_w2_kernel<true>
            <<<grid_w2, 256, 0, cu_stream>>>(
                w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slice, gids,
                goff, tile_grp, tile_base, tile_cnt, H, I, n0, n_slice);
        st = check_kernel_launch("moe_qpn_pf_zb_bm64_bn256_w2_kernel<true>");
      } else {
        onecat::sm70::moe_detail::moe_qpn_pf_zb_bm64_bn256_w2_kernel<false>
            <<<grid_w2, 256, 0, cu_stream>>>(
                w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slice, gids,
                goff, tile_grp, tile_base, tile_cnt, H, I, n0, n_slice);
        st = check_kernel_launch("moe_qpn_pf_zb_bm64_bn256_w2_kernel<false>");
      }
      if (st != ONECAT_OK) return st;

      if (n0 == 0 && shared_done_ev != nullptr) {
        st = onecat_stream_wait_event(stream, shared_done_ev);
        if (st != ONECAT_OK) return st;
      }

      if (comm != nullptr && n_slice == H && n0 == 0) {
        st = onecat_comm_p2p_moe_route_sum_allreduce_fp32(
            comm, down_slice, inv_perm, shared_fp16, out_f32, M, H, top_k,
            stream);
        if (st == ONECAT_OK) return ONECAT_OK;
        if (st != ONECAT_ERR_UNSUPPORTED) return st;
      }

      const dim3 grid_sum(static_cast<unsigned>(ceil_div(cur_cols / 4, 256)),
                          static_cast<unsigned>(std::min(M, 65535)));
      moe_qpn_route_sum_fp32_kernel<<<grid_sum, 256, 0, cu_stream>>>(
          down_slice, inv_perm, shared_fp16, out_f32, M, top_k, H, n0, n_slice,
          cur_cols);
      st = check_kernel_launch("moe_qpn_route_sum_fp32_kernel");
      if (st != ONECAT_OK) return st;
    }
    return finish_ar();
  }

  // Mid-batch & V7 fallback workspace partitioning.
  const bool use_mid = (M <= 192 && fast_shape);
  const bool use_inv_perm = (!use_mid && !(S <= 64 || (S <= 512 && E <= 512)));
  const int max_tiles = (S + 31) / 32 + ngroups_max;
  const size_t act_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t down_bytes = align_up_size(
      static_cast<size_t>(S) * static_cast<size_t>(std::max(H, 2 * I)) *
          sizeof(half),
      256u);
  const size_t counts_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t cursors_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t gids_bytes =
      align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
  const size_t goff_bytes = align_up_size(
      static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);
  const size_t perm_bytes =
      align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t inv_perm_bytes = use_inv_perm ? perm_bytes : 0u;
  const size_t mtile_bytes =
      use_mid ? 0u
              : (2u * align_up_size(
                          static_cast<size_t>(max_tiles) * sizeof(int32_t),
                          256u) +
                 256u);
  const size_t need = act_bytes + down_bytes + counts_bytes + cursors_bytes +
                      gids_bytes + goff_bytes + perm_bytes + inv_perm_bytes +
                      mtile_bytes;
  if (ws_bytes < need) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "onecat_moe_mxfp4_qpn_forward_fp32: workspace too small "
                  "(got %zu B, need %zu B for M=%d)",
                  ws_bytes, need, M);
    onecat::detail::set_last_error(msg);
    return ONECAT_ERR_OOM;
  }

  size_t off = 0;
  auto* act_buf = reinterpret_cast<half*>(ws + off);
  off += act_bytes;
  auto* down_slots = reinterpret_cast<half*>(ws + off);
  off += down_bytes;
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += counts_bytes;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += cursors_bytes;
  auto* gids = reinterpret_cast<int32_t*>(ws + off);
  off += gids_bytes;
  auto* goff = reinterpret_cast<int32_t*>(ws + off);
  off += goff_bytes;
  auto* perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;
  int32_t* inv_perm = nullptr;
  if (use_inv_perm) {
    inv_perm = reinterpret_cast<int32_t*>(ws + off);
    off += inv_perm_bytes;
  }

  // Route planning (small vs mid vs wide).
  if (S <= 64 || (S <= 512 && E <= 512)) {
    st = launch_moe_qpn_route_small_or_mid(expert_ids, perm, gids, goff, S, E,
                                           ngroups_max, cu_stream);
    if (st != ONECAT_OK) return st;
  } else {
    st = onecat::detail::check_cuda(
        cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                        cu_stream),
        "moe_qpn cudaMemsetAsync(counts)");
    if (st != ONECAT_OK) return st;

    st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
    if (st != ONECAT_OK) return st;

    moe_qpn_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, gids, goff, E, ngroups_max);
    st = check_kernel_launch("moe_qpn_compact_prefix_kernel");
    if (st != ONECAT_OK) return st;

    st = launch_moe_scatter_slots(expert_ids, cursors, perm, inv_perm, S, E,
                                  cu_stream);
    if (st != ONECAT_OK) return st;
  }

  if (use_mid) {
    st = launch_moe_qpn_w13_k(w13_qcodes, w13_qscales, w13_gscales, hidden,
                              expert_weights, act_buf, perm, gids, goff, H, I,
                              top_k, ngroups_max, swiglu_limit, cu_stream);
    if (st != ONECAT_OK) return st;

    const dim3 grid_w2(static_cast<unsigned>(ngroups_max),
                       static_cast<unsigned>(H >> 5));
    if (I == 288) {
      moe_qpn_w2_mid_kernel<288, 9><<<grid_w2, 288, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids, goff, H);
    } else if (I == 512) {
      moe_qpn_w2_mid_kernel<512, 8><<<grid_w2, 256, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids, goff, H);
    } else if (I == 576) {
      moe_qpn_w2_mid_kernel<576, 6><<<grid_w2, 192, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids, goff, H);
    } else {
      moe_qpn_w2_mid_kernel<640, 10><<<grid_w2, 320, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids, goff, H);
    }
    st = check_kernel_launch("moe_qpn_w2_mid_kernel");
    if (st != ONECAT_OK) return st;
  } else {
    const size_t tg_bytes =
        align_up_size(static_cast<size_t>(max_tiles) * sizeof(int32_t), 256u);
    auto* tile_grp = reinterpret_cast<int32_t*>(ws + off);
    off += tg_bytes;
    auto* tile_base = reinterpret_cast<int32_t*>(ws + off);
    off += tg_bytes;
    auto* tile_cnt = reinterpret_cast<int32_t*>(ws + off);

    st = onecat::detail::check_cuda(
        cudaMemsetAsync(tile_cnt, 0, sizeof(int32_t), cu_stream),
        "moe_qpn cudaMemsetAsync(tile_cnt)");
    if (st != ONECAT_OK) return st;

    moe_qpn_build_mtiles_kernel<32>
        <<<static_cast<unsigned>(ceil_div(ngroups_max, 256)), 256, 0,
           cu_stream>>>(goff, ngroups_max, tile_grp, tile_base, tile_cnt);
    st = check_kernel_launch("moe_qpn_build_mtiles_kernel(32)");
    if (st != ONECAT_OK) return st;

    const dim3 grid_w13(static_cast<unsigned>((((2 * I) >> 5) + 3) / 4),
                        static_cast<unsigned>(max_tiles));
    if ((H % 64) == 0) {
      moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 64, true, true><<<grid_w13, 128, 0, cu_stream>>>(
          w13_qcodes, w13_qscales, w13_gscales, hidden, down_slots, perm, gids,
          goff, tile_grp, tile_base, tile_cnt, 2 * I, H, top_k);
    } else {
      moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 32, true, true><<<grid_w13, 128, 0, cu_stream>>>(
          w13_qcodes, w13_qscales, w13_gscales, hidden, down_slots, perm, gids,
          goff, tile_grp, tile_base, tile_cnt, 2 * I, H, top_k);
    }
    st = check_kernel_launch("moe_qpn_pf_v7_gemm_kernel(w13)");
    if (st != ONECAT_OK) return st;

    moe_qpn_swiglu_prob_kernel<<<static_cast<unsigned>(S), 128, 0, cu_stream>>>(
        down_slots, expert_weights, perm, act_buf, S, I, swiglu_limit);
    st = check_kernel_launch("moe_qpn_swiglu_prob_kernel");
    if (st != ONECAT_OK) return st;

    const dim3 grid_w2(static_cast<unsigned>(((H >> 5) + 3) / 4),
                       static_cast<unsigned>(max_tiles));
    if ((I % 64) == 0) {
      if (use_inv_perm) {
        moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 64, false, true><<<grid_w2, 128, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
            goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
      } else {
        moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 64, false, false><<<grid_w2, 128, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
            goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
      }
    } else {
      if (use_inv_perm) {
        moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 32, false, true><<<grid_w2, 128, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
            goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
      } else {
        moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 32, false, false><<<grid_w2, 128, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
            goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
      }
    }
    st = check_kernel_launch("moe_qpn_pf_v7_gemm_kernel(w2)");
    if (st != ONECAT_OK) return st;
  }

  if (shared_done_ev != nullptr) {
    st = onecat_stream_wait_event(stream, shared_done_ev);
    if (st != ONECAT_OK) return st;
  }

  const dim3 grid_sum(static_cast<unsigned>(ceil_div(H / 4, 256)),
                      static_cast<unsigned>(std::min(M, 65535)));
  moe_qpn_route_sum_fp32_kernel<<<grid_sum, 256, 0, cu_stream>>>(
      down_slots, inv_perm, shared_fp16, out_f32, M, top_k, H, 0, H, H);
  st = check_kernel_launch("moe_qpn_route_sum_fp32_kernel");
  return (st == ONECAT_OK) ? finish_ar() : st;
}

}  // namespace

#include "moe_mxfp4_router_kernels.cuh"

static OnecatStatus moe_mxfp4_qpn_forward_impl(
    OnecatSession sess, OnecatComm comm, const void* hidden_states,
    const void* w13_qcodes, const void* w13_qscales, const float* w13_gscales,
    const void* w2_qcodes, const void* w2_qscales, const float* w2_gscales,
    const int32_t* expert_ids, const float* expert_weights,
    const void* shared_out_fp16, OnecatEvent shared_done_event,
    float* output_fp32, void* workspace, size_t workspace_bytes,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t intermediate_size, float swiglu_limit, OnecatStream stream) {
  if (num_tokens < 0 || num_experts <= 0 || top_k <= 0 || hidden_size <= 0 ||
      intermediate_size <= 0 || (hidden_size % 32) != 0 ||
      (intermediate_size % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_fp32: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (hidden_states == nullptr || w13_qcodes == nullptr ||
      w13_qscales == nullptr || w13_gscales == nullptr ||
      w2_qcodes == nullptr || w2_qscales == nullptr || w2_gscales == nullptr ||
      expert_ids == nullptr || expert_weights == nullptr ||
      output_fp32 == nullptr || workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_mxfp4_qpn_forward_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* x_h = static_cast<const half*>(hidden_states);
  const auto* sh_h = static_cast<const half*>(shared_out_fp16);
  const auto* w13c = static_cast<const uint8_t*>(w13_qcodes);
  const auto* w13s = static_cast<const uint8_t*>(w13_qscales);
  const auto* w2c = static_cast<const uint8_t*>(w2_qcodes);
  const auto* w2s = static_cast<const uint8_t*>(w2_qscales);
  auto* ws = static_cast<uint8_t*>(workspace);

  // Compute max tokens per chunk that fits workspace_bytes (avoiding OOM for
  // any prompt length). On the bm64 prefill path, prefer N-slicing W2 over
  // token chunking so W13 weights are read once.
  const size_t fixed_meta =
      align_up_size(static_cast<size_t>(num_experts) * 4u, 256u) * 6u + 4096u;
  const size_t per_tok_bytes =
      static_cast<size_t>(top_k) *
          (static_cast<size_t>(intermediate_size +
                               std::max(hidden_size, 2 * intermediate_size)) *
               sizeof(half) +
           16u) +
      64u;
  const bool shape_allows_bm64 =
      ((hidden_size % 64) == 0) && (intermediate_size >= 64) &&
      ((intermediate_size % 32) == 0);

  for (int t0 = 0; t0 < num_tokens;) {
    const int rem = num_tokens - t0;
    const int64_t rem_s = static_cast<int64_t>(rem) * top_k;
    int cm = rem;
    if (shape_allows_bm64 &&
        !(rem <= 192 && qpn_is_fast_shape(hidden_size, intermediate_size)) &&
        rem_s >= 16LL * num_experts && (rem_s > 512LL || num_experts > 512)) {
      if (!qpn_can_use_bm64(cm, num_experts, top_k, hidden_size,
                            intermediate_size) ||
          qpn_bm64_min_ws(cm, num_experts, top_k, hidden_size,
                          intermediate_size) > workspace_bytes) {
        int lo = 1;
        int hi = rem;
        while (lo < hi) {
          const int mid = lo + ((hi - lo + 1) >> 1);
          const int64_t sm = static_cast<int64_t>(mid) * top_k;
          const int64_t ng = std::min<int64_t>(sm, num_experts);
          const int64_t mt64 = ng + (sm - ng) / 64LL;
          if (sm <= 2147483647LL && mt64 <= 65535LL &&
              qpn_bm64_min_ws(mid, num_experts, top_k, hidden_size,
                              intermediate_size) <= workspace_bytes) {
            lo = mid;
          } else {
            hi = mid - 1;
          }
        }
        cm = lo;
      }
      if (!qpn_can_use_bm64(cm, num_experts, top_k, hidden_size,
                            intermediate_size)) {
        cm = rem;
        if (rem > 8 && workspace_bytes > fixed_meta) {
          const size_t fit = (workspace_bytes - fixed_meta) / per_tok_bytes;
          if (fit < static_cast<size_t>(cm)) {
            cm = std::max(1, static_cast<int>(fit));
          }
        }
      }
    } else if (rem > 8 && workspace_bytes > fixed_meta) {
      const size_t fit = (workspace_bytes - fixed_meta) / per_tok_bytes;
      if (fit < static_cast<size_t>(cm)) {
        cm = std::max(1, static_cast<int>(fit));
      }
    }

    OnecatStatus st = moe_mxfp4_qpn_chunk_fp32(
        comm, x_h + static_cast<size_t>(t0) * hidden_size, w13c, w13s,
        w13_gscales, w2c, w2s, w2_gscales,
        expert_ids + static_cast<size_t>(t0) * top_k,
        expert_weights + static_cast<size_t>(t0) * top_k,
        sh_h ? (sh_h + static_cast<size_t>(t0) * hidden_size) : nullptr,
        (t0 == 0) ? shared_done_event : nullptr,
        output_fp32 + static_cast<size_t>(t0) * hidden_size, ws,
        workspace_bytes, cm, num_experts, top_k, hidden_size, intermediate_size,
        swiglu_limit, stream, cu_stream);
    if (st != ONECAT_OK) return st;
    t0 += cm;
  }
  return ONECAT_OK;
}

static OnecatStatus moe_mxfp4_qpn_forward_desc_impl(
    OnecatSession sess, OnecatComm comm, const OnecatMoeMxfp4ForwardDesc* desc,
    bool use_ev, const char* caller, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(caller);
    return ONECAT_ERR_INVALID_ARG;
  }
  return moe_mxfp4_qpn_forward_impl(
      sess, comm, desc->hidden_states, desc->w13_qcodes, desc->w13_qscales,
      desc->w13_gscales, desc->w2_qcodes, desc->w2_qscales, desc->w2_gscales,
      desc->expert_ids, desc->expert_weights, desc->shared_out_fp16,
      use_ev ? desc->shared_done_event : nullptr, desc->output_fp32,
      desc->workspace, desc->workspace_bytes, desc->num_tokens,
      desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->swiglu_limit, stream);
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  return moe_mxfp4_qpn_forward_desc_impl(
      sess, nullptr, desc, false, "onecat_moe_mxfp4_qpn_forward_fp32: null desc",
      stream);
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  return moe_mxfp4_qpn_forward_desc_impl(
      sess, nullptr, desc, true,
      "onecat_moe_mxfp4_qpn_forward_overlap_fp32: null desc", stream);
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_ar_fp32(
    OnecatSession sess, OnecatComm comm, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  return moe_mxfp4_qpn_forward_desc_impl(
      sess, comm, desc, true,
      "onecat_moe_mxfp4_qpn_forward_overlap_ar_fp32: null desc", stream);
}

extern "C" OnecatStatus onecat_moe_router_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_router_topk_sqrtsoftplus_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = desc->num_experts;
  const int32_t top_k = desc->top_k;
  if (num_tokens <= 0) return ONECAT_OK;
  if (desc->logits_fp32 == nullptr || desc->out_ids == nullptr ||
      desc->out_weights == nullptr || num_experts <= 0 || top_k <= 0 ||
      top_k > num_experts) {
    onecat::detail::set_last_error(
        "onecat_moe_router_topk_sqrtsoftplus_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_router_topk_sqrtsoftplus_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned blocks = static_cast<unsigned>(ceil_div(num_tokens, 8));
  if (num_experts == 384 && top_k == 6) {
    v41_router_topk_sqrtsoftplus_kernel<384, 6, false>
        <<<blocks, 256, 0, cu_stream>>>(
            desc->logits_fp32, desc->bias_fp32, desc->out_ids,
            desc->out_weights, num_tokens, desc->routed_scaling_factor,
            desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_sqrtsoftplus_kernel<384,6>");
  }
  if (num_experts == 128 && top_k == 3) {
    v41_router_topk_sqrtsoftplus_kernel<128, 3, false>
        <<<blocks, 256, 0, cu_stream>>>(
            desc->logits_fp32, desc->bias_fp32, desc->out_ids,
            desc->out_weights, num_tokens, desc->routed_scaling_factor,
            desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_sqrtsoftplus_kernel<128,3>");
  }
  moe_router_topk_sqrtsoftplus_generic_kernel<false>
      <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
          desc->logits_fp32, desc->bias_fp32, desc->out_ids, desc->out_weights,
          num_tokens, num_experts, top_k, desc->routed_scaling_factor,
          desc->norm_topk_prob);
  return check_kernel_launch(
      "moe_router_topk_sqrtsoftplus_generic_kernel<false>");
}

extern "C" OnecatStatus onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_router_gemv_topk_sqrtsoftplus_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = desc->num_experts;
  const int32_t hidden_size = desc->hidden_size;
  const int32_t top_k = desc->top_k;
  if (num_tokens <= 0) return ONECAT_OK;
  if (desc->x_fp16 == nullptr || desc->w_fp16 == nullptr ||
      desc->ws_scores_fp32 == nullptr || desc->out_ids == nullptr ||
      desc->out_weights == nullptr || num_experts <= 0 || hidden_size <= 0 ||
      top_k <= 0 || top_k > num_experts) {
    onecat::detail::set_last_error(
        "onecat_moe_router_gemv_topk_sqrtsoftplus_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_router_gemv_topk_sqrtsoftplus_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* xh = static_cast<const half*>(desc->x_fp16);
  const auto* wh = static_cast<const half*>(desc->w_fp16);
  auto* pairs = reinterpret_cast<float2*>(desc->ws_scores_fp32);

  OnecatStatus st = ONECAT_OK;
  if (num_tokens <= 24 && hidden_size == 5120 &&
      ((num_experts == 384 && top_k == 6) || (num_experts == 128 && top_k == 3)) &&
      ((reinterpret_cast<uintptr_t>(xh) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(wh) & 15u) == 0u)) {
    return onecat::sm70::moe_detail::launch_v41_router_gemv_topk_sk5(
        xh, wh, desc->bias_fp32, desc->ws_scores_fp32, desc->out_ids,
        desc->out_weights, num_tokens, num_experts, top_k,
        desc->routed_scaling_factor, desc->norm_topk_prob, cu_stream);
  }
  if (num_tokens <= 64 && (hidden_size & 255) == 0 && (num_experts & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(xh) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(wh) & 15u) == 0u)) {
    st = launch_v41_router_hmma_scores(xh, wh, desc->bias_fp32, pairs,
                                       num_tokens, num_experts, hidden_size,
                                       cu_stream);
  } else if ((hidden_size & 255) == 0) {
    const dim3 g1(static_cast<unsigned>(num_experts),
                  static_cast<unsigned>(
                      std::min(ceil_div(num_tokens, 8), 65535)));
    v41_router_gemv_scores_kernel<<<g1, 128, 0, cu_stream>>>(
        xh, wh, desc->bias_fp32, pairs, num_tokens, num_experts, hidden_size);
    st = check_kernel_launch("moe_router_gemv_scores_kernel");
  } else {
    const dim3 g1(static_cast<unsigned>(num_experts),
                  static_cast<unsigned>(std::min(num_tokens, 65535)));
    moe_router_gemv_scores_generic_kernel<<<g1, 256, 0, cu_stream>>>(
        xh, wh, desc->bias_fp32, pairs, num_tokens, num_experts, hidden_size);
    st = check_kernel_launch("moe_router_gemv_scores_kernel");
  }
  if (st != ONECAT_OK) return st;

  if (num_experts == 384 && top_k == 6) {
    v41_router_topk_sqrtsoftplus_kernel<384, 6, true>
        <<<static_cast<unsigned>(num_tokens), 32, 0, cu_stream>>>(
            desc->ws_scores_fp32, nullptr, desc->out_ids, desc->out_weights,
            num_tokens, desc->routed_scaling_factor, desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_precomputed<384,6>");
  }
  if (num_experts == 128 && top_k == 3) {
    v41_router_topk_sqrtsoftplus_kernel<128, 3, true>
        <<<static_cast<unsigned>(num_tokens), 32, 0, cu_stream>>>(
            desc->ws_scores_fp32, nullptr, desc->out_ids, desc->out_weights,
            num_tokens, desc->routed_scaling_factor, desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_precomputed<128,3>");
  }
  moe_router_topk_sqrtsoftplus_generic_kernel<true>
      <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
          desc->ws_scores_fp32, nullptr, desc->out_ids, desc->out_weights,
          num_tokens, num_experts, top_k, desc->routed_scaling_factor,
          desc->norm_topk_prob);
  return check_kernel_launch(
      "moe_router_topk_sqrtsoftplus_generic_kernel<true>");
}

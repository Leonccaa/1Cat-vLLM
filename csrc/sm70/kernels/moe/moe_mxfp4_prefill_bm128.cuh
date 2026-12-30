// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Expert-Contiguous Descending BM=64 Tile Planner & W13
// Launcher for MXFP4 QPN Prefill MoE (SM70 Volta).
//   - moe_qpn_build_mtiles_sorted64_kernel:
//     Single-CTA 256-thread deterministic warp-scan planner emitting ALL BM=64
//     tiles of each expert CONTIGUOUSLY in tile_grp[]/tile_base[], sorted
//     descending by expert TOTAL row count `cnt` across 8 bands.
//   - launch_moe_qpn_prefill_plan_and_w13:
//     W13 dispatch:
//       * (I/32) % 4 == 0: single-launch W13-8W (256T, 16W/SM, 64 KiB L1).
//       * (I/32) % 4 == 2: single-launch fused W13-8W (full 4G+4U blocks) +
//         in-CTA split-K=2 tail (final 2G+2U, 256T, 16W/SM, 64 KiB L1; e.g.
//         I=576).
//       * odd (I/32): W13<3> (192T) if %3==0 else W13<4> (256T).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include <algorithm>

#include "../common/func_attr_once.hpp"
#include "moe_mxfp4_prefill_bm64.cuh"

namespace onecat::sm70::moe_detail {

__global__ __launch_bounds__(256, 4) void moe_qpn_build_mtiles_sorted64_kernel(
    const int32_t* __restrict__ goff, int num_groups,
    int32_t* __restrict__ tile_grp, int32_t* __restrict__ tile_base,
    int32_t* __restrict__ tile_cnt) {
  // 8 descending bands by expert TOTAL row count `cnt`:
  //   0=[>192],   1=[129..192], 2=[97..128], 3=[65..96],
  //   4=[49..64], 5=[33..48],   6=[17..32],  7=[1..16].
  constexpr int kBands = 8;
  __shared__ int32_t s_tot[kBands];
  __shared__ int32_t s_warp[kBands][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if (tid < kBands) {
    s_tot[tid] = 0;
  }
  __syncthreads();

  int c[kBands] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int g = tid; g < num_groups; g += 256) {
    const int cnt = __ldg(goff + g + 1) - __ldg(goff + g);
    if (cnt <= 0) continue;
    const int nt = (cnt + 63) >> 6;
    if (cnt > 192) {
      c[0] += nt;
    } else if (cnt > 128) {
      c[1] += nt;
    } else if (cnt > 96) {
      c[2] += nt;
    } else if (cnt > 64) {
      c[3] += nt;
    } else if (cnt > 48) {
      c[4] += nt;
    } else if (cnt > 32) {
      c[5] += nt;
    } else if (cnt > 16) {
      c[6] += nt;
    } else {
      c[7] += nt;
    }
  }

#pragma unroll
  for (int b = 0; b < kBands; ++b) {
    int v = c[b];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0 && v != 0) {
      atomicAdd(&s_tot[b], v);
    }
  }
  __syncthreads();

  int run[kBands];
  run[0] = 0;
#pragma unroll
  for (int b = 1; b < kBands; ++b) {
    run[b] = run[b - 1] + s_tot[b - 1];
  }
  if (tid == 0) {
    tile_cnt[0] = run[kBands - 1] + s_tot[kBands - 1];
  }

  for (int base = 0; base < num_groups; base += 256) {
    const int g = base + tid;
    const int cnt =
        (g < num_groups) ? (__ldg(goff + g + 1) - __ldg(goff + g)) : 0;
    const int nt = (cnt > 0) ? ((cnt + 63) >> 6) : 0;

    int n[kBands];
    n[0] = (cnt > 192) ? nt : 0;
    n[1] = (cnt > 128 && cnt <= 192) ? nt : 0;
    n[2] = (cnt > 96 && cnt <= 128) ? nt : 0;
    n[3] = (cnt > 64 && cnt <= 96) ? nt : 0;
    n[4] = (cnt > 48 && cnt <= 64) ? nt : 0;
    n[5] = (cnt > 32 && cnt <= 48) ? nt : 0;
    n[6] = (cnt > 16 && cnt <= 32) ? nt : 0;
    n[7] = (cnt > 0 && cnt <= 16) ? nt : 0;

    int exc[kBands];
#pragma unroll
    for (int b = 0; b < kBands; ++b) {
      int x = n[b];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int prev = __shfl_up_sync(0xFFFFFFFFu, x, d);
        if (lane >= d) x += prev;
      }
      if (lane == 31) {
        s_warp[b][warp] = x;
      }
      exc[b] = x - n[b];
    }
    __syncthreads();

#pragma unroll
    for (int b = 0; b < kBands; ++b) {
      int w_pre = run[b];
      int pass_sum = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < warp) w_pre += s_warp[b][w];
        pass_sum += s_warp[b][w];
      }
      exc[b] += w_pre;
      run[b] += pass_sum;
    }

    if (g < num_groups && cnt > 0) {
      int pos = exc[7];
      if (cnt > 192) {
        pos = exc[0];
      } else if (cnt > 128) {
        pos = exc[1];
      } else if (cnt > 96) {
        pos = exc[2];
      } else if (cnt > 64) {
        pos = exc[3];
      } else if (cnt > 48) {
        pos = exc[4];
      } else if (cnt > 32) {
        pos = exc[5];
      } else if (cnt > 16) {
        pos = exc[6];
      }
      for (int i = 0; i < nt; ++i) {
        tile_grp[pos + i] = g;
        tile_base[pos + i] = i * 64;
      }
    }
    __syncthreads();
  }
}

// Device body for zero-waste 256-thread (16W/SM, 64 KiB L1) in-CTA split-K=2
// tail on the final 2 Gate + 2 Up tiles (64 cols: [I-64, I)) when (I/32)%4==2.
// Uses c0[4][8] full k=64 ping-pong on rows <= 32, lean BK=64 on rows > 32,
// and bank-free 16-row half-As FP32 reduction (s_kred in As[1], s_g/s_u in
// As[0], zero c0 writeback -> REG<=128, STACK==0).
static __device__ __forceinline__ void qpn_pf_w13_tail_sk2_body(
    half (&As)[2][64][72], const half* (&xrows)[64], float (&s_prob)[64],
    int32_t (&s_meta)[3], const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales, const float* __restrict__ gscales,
    const half* __restrict__ src_act, const float* __restrict__ probs,
    half* __restrict__ act_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int I, int K, int topk,
    float swiglu_limit) {
  constexpr int BM = 64;
  constexpr int AS_STRIDE = 72;
  constexpr int BUF_HALFS = BM * AS_STRIDE;
  constexpr int EP_STRIDE = 72;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= __ldg(tile_cnt)) return;
  const int grp = __ldg(tile_grp + t_idx);
  const int base = __ldg(tile_base + t_idx);
  const int beg = __ldg(goff + grp);
  const int rows = min(BM, __ldg(goff + grp + 1) - beg - base);
  if (rows <= 0) return;
  const int e = __ldg(gids + grp);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int inter_tiles = I >> 5;
  const bool is_up = (wn >= 4);
  const int local_wn = wn & 1;
  const int k_half = (wn >> 1) & 1;
  const int tn = (is_up ? inter_tiles : 0) + (inter_tiles - 2) + local_wn;

  static_assert(sizeof(As[1]) >= static_cast<size_t>(4) * 16 * 32 * sizeof(float),
                "As[1] too small for 16-row split-K=2 FP32 reduction");
  static_assert(sizeof(As[0]) >= static_cast<size_t>(2) * 16 * EP_STRIDE *
                                     sizeof(half),
                "As[0] too small for 16-row Gate+Up SwiGLU staging");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    const int cr = (tid < rows) ? tid : 0;
    const int slot = __ldg(perm + beg + base + cr);
    xrows[tid] =
        src_act + static_cast<size_t>(qpn_pf_fast_div_topk(slot, topk)) * K;
    s_prob[tid] = (tid < rows) ? __ldg(probs + slot) : 0.0f;
  }

  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(inter_tiles << 1) +
      static_cast<size_t>(tn);
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u +
                    (k_half ? 64u : 0u) + lane;
  const uint8_t* sb = qscales + w_row * static_cast<size_t>(K >> 5) * 32u +
                      (k_half ? 32u : 0u) + lane;
  uint2 qa0_init = __ldg(cb);
  uint2 qa1_init = __ldg(cb + 32);
  uint8_t sa_init = __ldg(sb);
  __syncthreads();

  const int ac_ld = (tid & 7) << 3;
  const int ar0_ld = tid >> 3;
  const int as_wr0_off = ar0_ld * AS_STRIDE + ac_ld;
  *reinterpret_cast<uint4*>(&As[0][ar0_ld][ac_ld]) =
      __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + ac_ld));
  if (rows > 32) {
    *reinterpret_cast<uint4*>(&As[0][ar0_ld + 32][ac_ld]) =
        __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + ac_ld));
  }
  const int r_off =
      ((lane & 3) + ((lane & 16) ? 4 : 0)) * AS_STRIDE + (k_half ? 32 : 0);

  auto flush_16 = [&](auto& c_arr, auto mb0_tag, int half_off) {
    constexpr int MB0 = decltype(mb0_tag)::value;
    const int rows_ep = s_meta[1];
    const int pass_rows = max(0, min(16, rows_ep - half_off));
    if (pass_rows <= 0) return;
    const int tid_ep = static_cast<int>(threadIdx.x);
    const int lane_ep = tid_ep & 31;
    const int wn_ep = tid_ep >> 5;
    const bool is_up_ep = (wn_ep >= 4);
    const int local_wn_ep = wn_ep & 1;
    const int k_half_ep = (wn_ep >> 1) & 1;
    float* const s_kred = reinterpret_cast<float*>(&As[1][0][0]) +
                          ((is_up_ep ? 2 : 0) + local_wn_ep) * 512 + lane_ep;
    __syncthreads();
    if (k_half_ep == 1) {
#pragma unroll
      for (int mbl = 0; mbl < 2; ++mbl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s_kred[(mbl * 8 + i) * 32] = c_arr[MB0 + mbl][i];
        }
      }
    }
    __syncthreads();
    if (k_half_ep == 0) {
      const float ep_sc = __ldg(gscales + s_meta[2]) * 16384.0f;
      const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
      const int col_a = (lane_ep & 2);
      const int c_loc = local_wn_ep * 32 + ((lane_ep >> 2) & 3) * 8;
      half* const my_s = &As[0][0][0] + (is_up_ep ? 16 * EP_STRIDE : 0);
#pragma unroll
      for (int mbl = 0; mbl < 2; ++mbl) {
        const int mb = MB0 + mbl;
        const int r0 = mbl * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < pass_rows) {
          half* dst = my_s + r0 * EP_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) = __floats2half2_rn(
              (c_arr[mb][0] + s_kred[(mbl * 8 + 0) * 32]) * ep_sc,
              (c_arr[mb][1] + s_kred[(mbl * 8 + 1) * 32]) * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) = __floats2half2_rn(
              (c_arr[mb][4] + s_kred[(mbl * 8 + 4) * 32]) * ep_sc,
              (c_arr[mb][5] + s_kred[(mbl * 8 + 5) * 32]) * ep_sc);
        }
        if (r2 < pass_rows) {
          half* dst = my_s + r2 * EP_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) = __floats2half2_rn(
              (c_arr[mb][2] + s_kred[(mbl * 8 + 2) * 32]) * ep_sc,
              (c_arr[mb][3] + s_kred[(mbl * 8 + 3) * 32]) * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) = __floats2half2_rn(
              (c_arr[mb][6] + s_kred[(mbl * 8 + 6) * 32]) * ep_sc,
              (c_arr[mb][7] + s_kred[(mbl * 8 + 7) * 32]) * ep_sc);
        }
      }
    }
    __syncthreads();
    if (tid_ep < pass_rows * 8) {
      const int ar = tid_ep >> 3;
      const int ac = (tid_ep & 7) << 3;
      half* const s_g = &As[0][0][0];
      half* const s_u = s_g + 16 * EP_STRIDE;
      const uint4 gv =
          *reinterpret_cast<const uint4*>(s_g + ar * EP_STRIDE + ac);
      const uint4 uv =
          *reinterpret_cast<const uint4*>(s_u + ar * EP_STRIDE + ac);
      const float p = s_prob[half_off + ar];
      *reinterpret_cast<uint4*>(
          act_out + static_cast<size_t>(s_meta[0] + half_off + ar) * I +
          (I - 64) + ac) =
          make_uint4(qpn_swiglu_prob_h2(gv.x, uv.x, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.y, uv.y, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.z, uv.z, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.w, uv.w, p, swiglu_limit));
    }
  };

  if (rows <= 32) {
    uint2 qa0 = qa0_init;
    uint2 qa1 = qa1_init;
    uint8_t sa = sa_init;
    __syncthreads();

    float c0[4][8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
    }

    auto run_sk4 = [&](auto mb_tag) {
      constexpr int AMB = decltype(mb_tag)::value;
      half* const as_flat = &As[0][0][0];
      uint2 qb0, qb1;
      uint8_t sbv;
      int cur_off = 0;
#pragma unroll 1
      for (int k_ld = 64 + ac_ld;;) {
        {
          const bool has_nxt = (k_ld < K);
          const int nxt_off = BUF_HALFS - cur_off;
          uint4 pf;
          if (has_nxt) {
            pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + k_ld));
            qb0 = __ldg(cb + 128);
            qb1 = __ldg(cb + 160);
            sbv = __ldg(sb + 64);
          }
          const half* const as0 = as_flat + cur_off + r_off;
          const half2 sca = qpn_e8m0_to_half2(sa);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qa0.x, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qa0.y, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qa1.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qa1.y,
                                                       sca);
          if (!has_nxt) break;
          *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
          cb += 128;
          sb += 64;
          k_ld += 64;
          __syncthreads();
          cur_off = nxt_off;
        }
        {
          const bool has_nxt = (k_ld < K);
          const int nxt_off = BUF_HALFS - cur_off;
          uint4 pf;
          if (has_nxt) {
            pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + k_ld));
            qa0 = __ldg(cb + 128);
            qa1 = __ldg(cb + 160);
            sa = __ldg(sb + 64);
          }
          const half* const as0 = as_flat + cur_off + r_off;
          const half2 sca = qpn_e8m0_to_half2(sbv);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qb0.x, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qb0.y, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qb1.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qb1.y,
                                                       sca);
          if (!has_nxt) break;
          *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
          cb += 128;
          sb += 64;
          k_ld += 64;
          __syncthreads();
          cur_off = nxt_off;
        }
      }
    };

    if (rows > 24) {
      run_sk4(std::integral_constant<int, 4>{});
    } else if (rows > 16) {
      run_sk4(std::integral_constant<int, 3>{});
    } else if (rows > 8) {
      run_sk4(std::integral_constant<int, 2>{});
    } else {
      run_sk4(std::integral_constant<int, 1>{});
    }
    flush_16(c0, std::integral_constant<int, 0>{}, 0);
    flush_16(c0, std::integral_constant<int, 2>{}, 16);
    return;
  }

  __syncthreads();
  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  auto run_sk8 = [&](auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half* const as_flat = &As[0][0][0];
    int cur_off = 0;
    uint2 qa0 = qa0_init;
    uint2 qa1 = qa1_init;
    uint8_t sa = sa_init;
#pragma unroll 1
    for (int k_ld = 64 + ac_ld;; k_ld += 64) {
      const bool has_nxt = (k_ld < K);
      const int nxt_off = BUF_HALFS - cur_off;
      uint4 pf;
      if (has_nxt) {
        pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + k_ld));
      }
      const half* const as0 = as_flat + cur_off + r_off;
      const half2 sca = qpn_e8m0_to_half2(sa);
      if (has_nxt) {
        sa = __ldg(sb + 64);
      }
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qa0.x, sca);
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qa0.y, sca);
      if (has_nxt) {
        qa0 = __ldg(cb + 128);
        *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
        pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + k_ld));
      }
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qa1.x, sca);
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qa1.y, sca);
      if (!has_nxt) break;
      *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off +
                                32 * AS_STRIDE) = pf;
      qa1 = __ldg(cb + 160);
      cb += 128;
      sb += 64;
      __syncthreads();
      cur_off = nxt_off;
    }
  };

  if (rows > 56) {
    run_sk8(std::integral_constant<int, 8>{});
  } else if (rows > 48) {
    run_sk8(std::integral_constant<int, 7>{});
  } else if (rows > 40) {
    run_sk8(std::integral_constant<int, 6>{});
  } else {
    run_sk8(std::integral_constant<int, 5>{});
  }

  flush_16(c0, std::integral_constant<int, 0>{}, 0);
  flush_16(c0, std::integral_constant<int, 2>{}, 16);
  flush_16(c0, std::integral_constant<int, 4>{}, 32);
  flush_16(c0, std::integral_constant<int, 6>{}, 48);
}

// Single-launch fused W13-8W + split-K=2 tail kernel for (I/32) % 4 == 2
// (e.g. DeepSeek-V4.1-Flash I=576 -> grid.x = 5: bx=0..3 run full 4G+4U and
// bx=4 runs zero-waste in-CTA split-K=2 2G+2U in the SAME launch so hidden[]
// stays L2-hot across all 5 CTAs with zero cold HBM2 re-read and zero
// inter-kernel tail-wave barrier). Splitting at entry leaves 0 live registers
// across the branch -> REG<=128, STACK==0!
__global__ __launch_bounds__(256, 2) void
moe_qpn_pf_zb_bm64_w13_8w_sk2_fused_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    const float* __restrict__ probs, half* __restrict__ act_out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const int32_t* __restrict__ tile_grp,
    const int32_t* __restrict__ tile_base, const int32_t* __restrict__ tile_cnt,
    int I, int K, int topk, float swiglu_limit) {
  __shared__ __align__(16) half As[2][64][72];
  __shared__ const half* xrows[64];
  __shared__ float s_prob[64];
  __shared__ int32_t s_meta[3];
  if (static_cast<int>(blockIdx.x) == (I >> 7)) {
    qpn_pf_w13_tail_sk2_body(As, xrows, s_prob, s_meta, qcodes, qscales,
                             gscales, src_act, probs, act_out, perm, gids, goff,
                             tile_grp, tile_base, tile_cnt, I, K, topk,
                             swiglu_limit);
    return;
  }
  qpn_pf_w13_8w_body(As, xrows, s_prob, s_meta, qcodes, qscales, gscales,
                     src_act, probs, act_out, perm, gids, goff, tile_grp,
                     tile_base, tile_cnt, I, K, topk, swiglu_limit);
}

// Plans expert-contiguous descending BM=64 tiles and launches single-grid W13:
//   - (I/32) % 4 == 0: single-launch W13-8W (256T, 16W/SM, 64 KiB L1).
//   - (I/32) % 4 == 2: single-launch fused W13-8W + split-K=2 tail (256T,
//     16W/SM, 64 KiB L1; e.g. I=576 -> grid.x = 5, 0% wasted warps, L2-shared
//     hidden[] across all 5 CTAs).
//   - odd (I/32): W_HALF=3 (192T, 12W/SM) when %3==0, else W_HALF=4 (256T).
inline OnecatStatus launch_moe_qpn_prefill_plan_and_w13(
    const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const half* hidden, const float* expert_weights,
    half* act_buf, const int32_t* perm, const int32_t* gids,
    const int32_t* goff, int32_t* tile_grp, int32_t* tile_base,
    int32_t* tile_cnt, int ngroups_max, int max_tiles, int I, int H, int top_k,
    float swiglu_limit, int cur_dev, cudaStream_t cu_stream) {
  static onecat::sm70::FuncAttrOnce bm64_w13_8w_carveout;
  static onecat::sm70::FuncAttrOnce bm64_w13_8w_sk2_carveout;
  static onecat::sm70::FuncAttrOnce bm64_w13_wn3_carveout;
  static onecat::sm70::FuncAttrOnce bm64_w13_wn4_carveout;

  const int inter_tiles = I >> 5;
  const int rem4 = inter_tiles & 3;
  const bool use_w13_8w_exact = (rem4 == 0);
  const bool use_w13_8w_sk2 = (rem4 == 2);
  const bool use_w13_wn3 =
      (!use_w13_8w_exact && !use_w13_8w_sk2 && ((inter_tiles % 3) == 0));

  OnecatStatus st = ONECAT_OK;
  if (use_w13_8w_exact) {
    st = bm64_w13_8w_carveout.ensure_carveout(
        reinterpret_cast<const void*>(moe_qpn_pf_zb_bm64_w13_8w_swiglu_kernel),
        cur_dev, 50, "moe_qpn_pf_zb_bm64_w13_8w_swiglu_kernel");
  } else if (use_w13_8w_sk2) {
    st = bm64_w13_8w_sk2_carveout.ensure_carveout(
        reinterpret_cast<const void*>(
            moe_qpn_pf_zb_bm64_w13_8w_sk2_fused_kernel),
        cur_dev, 50, "moe_qpn_pf_zb_bm64_w13_8w_sk2_fused_kernel");
  } else if (use_w13_wn3) {
    st = bm64_w13_wn3_carveout.ensure_carveout(
        reinterpret_cast<const void*>(moe_qpn_pf_zb_bm64_w13_swiglu_kernel<3>),
        cur_dev, 50, "moe_qpn_pf_zb_bm64_w13_swiglu_kernel<3>");
  } else {
    st = bm64_w13_wn4_carveout.ensure_carveout(
        reinterpret_cast<const void*>(moe_qpn_pf_zb_bm64_w13_swiglu_kernel<4>),
        cur_dev, 50, "moe_qpn_pf_zb_bm64_w13_swiglu_kernel<4>");
  }
  if (st != ONECAT_OK) return st;

  moe_qpn_build_mtiles_sorted64_kernel<<<1, 256, 0, cu_stream>>>(
      goff, ngroups_max, tile_grp, tile_base, tile_cnt);
  st = onecat::sm70::check_kernel_launch("moe_qpn_build_mtiles_sorted64_kernel");
  if (st != ONECAT_OK) return st;

  if (use_w13_8w_exact) {
    const dim3 grid_main(static_cast<unsigned>(inter_tiles >> 2),
                         static_cast<unsigned>(max_tiles));
    moe_qpn_pf_zb_bm64_w13_8w_swiglu_kernel<<<grid_main, 256, 0, cu_stream>>>(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
        perm, gids, goff, tile_grp, tile_base, tile_cnt, I, H, top_k,
        swiglu_limit);
    return onecat::sm70::check_kernel_launch(
        "moe_qpn_pf_zb_bm64_w13_8w_swiglu_kernel");
  }
  if (use_w13_8w_sk2) {
    const dim3 grid_fused(static_cast<unsigned>((inter_tiles >> 2) + 1),
                          static_cast<unsigned>(max_tiles));
    moe_qpn_pf_zb_bm64_w13_8w_sk2_fused_kernel
        <<<grid_fused, 256, 0, cu_stream>>>(
            w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights,
            act_buf, perm, gids, goff, tile_grp, tile_base, tile_cnt, I, H,
            top_k, swiglu_limit);
    return onecat::sm70::check_kernel_launch(
        "moe_qpn_pf_zb_bm64_w13_8w_sk2_fused_kernel");
  }
  if (use_w13_wn3) {
    const dim3 grid_w13(static_cast<unsigned>(inter_tiles / 3),
                        static_cast<unsigned>(max_tiles));
    moe_qpn_pf_zb_bm64_w13_swiglu_kernel<3><<<grid_w13, 192, 0, cu_stream>>>(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
        perm, gids, goff, tile_grp, tile_base, tile_cnt, I, H, top_k,
        swiglu_limit);
    return onecat::sm70::check_kernel_launch(
        "moe_qpn_pf_zb_bm64_w13_swiglu_kernel<3>");
  }
  const dim3 grid_w13(
      static_cast<unsigned>(onecat::sm70::ceil_div(inter_tiles, 4)),
      static_cast<unsigned>(max_tiles));
  moe_qpn_pf_zb_bm64_w13_swiglu_kernel<4><<<grid_w13, 256, 0, cu_stream>>>(
      w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
      perm, gids, goff, tile_grp, tile_base, tile_cnt, I, H, top_k,
      swiglu_limit);
  return onecat::sm70::check_kernel_launch(
      "moe_qpn_pf_zb_bm64_w13_swiglu_kernel<4>");
}

}  // namespace onecat::sm70::moe_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Interleaved Gate/Up MXFP4 QPN_GU Prefill MoE (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include <algorithm>
#include <cstdio>
#include <type_traits>

#include "../common/func_attr_once.hpp"
#include "moe_fused_common.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::moe_detail::launch_moe_count_experts;
using onecat::sm70::moe_detail::launch_moe_scatter_slots;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

static __device__ __forceinline__ int fast_div_topk(int slot, int topk) {
  if (topk == 8) return slot >> 3;
  if (topk == 4) return slot >> 2;
  if (topk == 2) return slot >> 1;
  if (topk == 1) return slot;
  if (topk == 16) return slot >> 4;
  return slot / topk;
}

// Match the FP16-rounded gate/up SwiGLU contract shared with QPN_GU decode
// kernels so prefill and decode stay numerically consistent.
static __device__ __forceinline__ float apply_swiglu_prob_f16round(
    float g, float u, float prob, float swiglu_limit) {
  g = __half2float(__float2half_rn(g));
  u = __half2float(__float2half_rn(u));
  if (swiglu_limit > 0.0f) {
    g = fminf(g, swiglu_limit);
    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
  }
  return (g / (1.0f + __expf(-g))) * u * prob;
}

static __device__ __forceinline__ void accum_half8(uint4 u, float4& s0,
                                                   float4& s1) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  const float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.z));
  const float2 d = __half22float2(*reinterpret_cast<const half2*>(&u.w));
  s0.x += a.x;
  s0.y += a.y;
  s0.z += b.x;
  s0.w += b.y;
  s1.x += c.x;
  s1.y += c.y;
  s1.z += d.x;
  s1.w += d.y;
}

// Single-CTA prefix scan that builds active expert groups (gids, goff) and
// scatter cursors for arbitrary E without host synchronization.
__global__ __launch_bounds__(256, 4) void moe_qpngu_compact_prefix_kernel(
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
__global__ void moe_qpngu_build_mtiles_kernel(const int32_t* __restrict__ goff,
                                              int num_groups,
                                              int32_t* __restrict__ tile_grp,
                                              int32_t* __restrict__ tile_base,
                                              int32_t* __restrict__ tile_cnt) {
  const int g =
      static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
      static_cast<int>(threadIdx.x);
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

// Single-CTA fused count + prefix-scan + scatter + BM=16 M-tile builder for
// E <= 512 (replaces 2 cudaMemsetAsync + 4 launches with 1 CUDA-Graph-safe CTA).
__global__ __launch_bounds__(256, 4) void moe_qpngu_plan_bm16_e512_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ inv_perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int32_t* __restrict__ tile_grp,
    int32_t* __restrict__ tile_base, int32_t* __restrict__ tile_cnt, int S,
    int num_experts, int ngroups_max) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  __shared__ int32_t s_w_act[8];
  __shared__ int32_t s_w_cnt[8];
  __shared__ int32_t s_w_nt[8];
  __shared__ int32_t s_next_ng;
  __shared__ int32_t s_next_pos;
  __shared__ int32_t s_next_nt;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  for (int e = tid; e < num_experts; e += 256) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  for (int slot = tid; slot < S; slot += 256) {
    const int32_t e = __ldg(expert_ids + slot);
    if (e >= 0 && e < num_experts) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int prev_ng = 0;
  int prev_pos = 0;
  int prev_nt = 0;
  for (int base = 0; base < num_experts; base += 256) {
    const int e = base + tid;
    const int c = (e < num_experts) ? s_cnt[e] : 0;
    const int act = (c > 0) ? 1 : 0;
    const int nt = (c + 15) >> 4;

    int a_inc = act;
    int c_inc = c;
    int t_inc = nt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
      const int nti = __shfl_up_sync(0xFFFFFFFFu, t_inc, off);
      if (lane >= off) {
        a_inc += na;
        c_inc += nc;
        t_inc += nti;
      }
    }
    if (lane == 31) {
      s_w_act[warp] = a_inc;
      s_w_cnt[warp] = c_inc;
      s_w_nt[warp] = t_inc;
    }
    __syncthreads();

    if (warp == 0) {
      const int wa = (lane < 8) ? s_w_act[lane] : 0;
      const int wc = (lane < 8) ? s_w_cnt[lane] : 0;
      const int wt = (lane < 8) ? s_w_nt[lane] : 0;
      int wa_inc = wa;
      int wc_inc = wc;
      int wt_inc = wt;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
        const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
        const int nti = __shfl_up_sync(0xFFFFFFFFu, wt_inc, off);
        if (lane >= off) {
          wa_inc += na;
          wc_inc += nc;
          wt_inc += nti;
        }
      }
      if (lane < 8) {
        s_w_act[lane] = wa_inc - wa;
        s_w_cnt[lane] = wc_inc - wc;
        s_w_nt[lane] = wt_inc - wt;
      }
      if (lane == 7) {
        s_next_ng = prev_ng + wa_inc;
        s_next_pos = prev_pos + wc_inc;
        s_next_nt = prev_nt + wt_inc;
      }
    }
    __syncthreads();

    if (e < num_experts) {
      const int p_exc = prev_pos + s_w_cnt[warp] + c_inc - c;
      s_cur[e] = p_exc;
      if (act) {
        const int g_exc = prev_ng + s_w_act[warp] + a_inc - act;
        const int t_exc = prev_nt + s_w_nt[warp] + t_inc - nt;
        gids[g_exc] = e;
        goff[g_exc] = p_exc;
        for (int i = 0; i < nt; ++i) {
          tile_grp[t_exc + i] = g_exc;
          tile_base[t_exc + i] = i * 16;
        }
      }
    }
    prev_ng = s_next_ng;
    prev_pos = s_next_pos;
    prev_nt = s_next_nt;
    __syncthreads();
  }

  if (tid == 0) {
    *tile_cnt = prev_nt;
  }
  for (int g = prev_ng + tid; g <= ngroups_max; g += 256) {
    goff[g] = prev_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
  for (int slot = tid; slot < S; slot += 256) {
    const int32_t e = __ldg(expert_ids + slot);
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&s_cur[e], 1);
      perm[pos] = slot;
      inv_perm[slot] = pos;
    } else {
      inv_perm[slot] = -1;
    }
  }
}

// Zero-branch Volta HMMA884 grouped MXFP4 GEMM kernel:
//   - Tile: BM=64, BN=256 (WN=8 warps x 32 cols), BK=64, 256 threads, 2 CTAs/SM
//   - Pipelined As staging (2 uint4 loads/thread) with zero branch predicates
//     inside the K-loop (clamped tail rows & safe_tn, guarded in epilogue)
//   - 8-tier active M-block dispatch (AMB in 1..8) to skip dead HMMA rows
//   - IsW13QpnGu=true: fused warp-shuffle SwiGLU * prob directly into act_buf
//   - IsW13QpnGu=false: N-sliced FP16 output into down_slice (fits in 160 MiB
//     workspace for M=4096..8192 without token-chunk splitting)
template <bool IsW13QpnGu>
__global__ __launch_bounds__(256, 2) void moe_qpngu_pf_zb_bm64_bn256_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    const float* __restrict__ probs, half* __restrict__ dst_out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const int32_t* __restrict__ tile_grp,
    const int32_t* __restrict__ tile_base, const int32_t* __restrict__ tile_cnt,
    int N_total, int K, int topk, int n_off, int n_slice, float swiglu_limit) {
  constexpr int BM = 64;
  constexpr int WN = 8;
  constexpr int THREADS = 256;
  constexpr int AS_STRIDE = 72;
  constexpr int CS_ACT_STRIDE = 136;
  constexpr int CS_W2_STRIDE = 264;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int base = tile_base[t_idx];
  const int beg = goff[grp];
  const int rows = min(BM, goff[grp + 1] - beg - base);
  if (rows <= 0) return;
  const int e = gids[grp];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int n_tiles_total = N_total >> 5;
  const int n_tile_off = n_off >> 5;
  const int n_tile_end = min(n_tiles_total, (n_off + n_slice) >> 5);
  const int bx_n = static_cast<int>(blockIdx.x);
  const int tn = n_tile_off + bx_n * WN + wn;
  const bool valid = (tn < n_tile_end);
  const int safe_tn = valid ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* xrows[BM];
  __shared__ float s_prob[BM];
  __shared__ int32_t s_meta[3];

  static_assert(sizeof(As) >= static_cast<size_t>(BM) * CS_ACT_STRIDE *
                                  sizeof(half),
                "As SMEM too small for W13 epilogue staging");
  static_assert(sizeof(As) >= static_cast<size_t>(32) * CS_W2_STRIDE *
                                  sizeof(half),
                "As SMEM too small for W2 epilogue staging");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    const int cr = (tid < rows) ? tid : 0;
    const int pos = beg + base + cr;
    if constexpr (IsW13QpnGu) {
      const int slot = __ldg(perm + pos);
      xrows[tid] = src_act + static_cast<size_t>(fast_div_topk(slot, topk)) * K;
      s_prob[tid] = (tid < rows) ? __ldg(probs + slot) : 0.0f;
    } else {
      xrows[tid] = src_act + static_cast<size_t>(pos) * K;
    }
  }
  __syncthreads();

  const int n_ksteps = K >> 6;
  const int ac_ld = (tid & 7) << 3;
  const int ar0_ld = tid >> 3;
  if (n_ksteps > 0) {
    *reinterpret_cast<uint4*>(&As[0][ar0_ld][ac_ld]) =
        __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + ac_ld));
    *reinterpret_cast<uint4*>(&As[0][ar0_ld + 32][ac_ld]) =
        __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + ac_ld));
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(n_tiles_total) + safe_tn;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales + w_row * static_cast<size_t>(K >> 5) * 32u + lane;
  __syncthreads();

  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  auto run_sub = [&](const half* as_p, uint32_t qword, half2 sca, auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half2 b0, b1, b2, b3;
    qpn_dequant8_tm(qword, sca, b0, b1, b2, b3);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
    const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&b3);
#pragma unroll
    for (int mb = 0; mb < AMB; ++mb) {
      const uint4 av =
          *reinterpret_cast<const uint4*>(as_p + mb * 8 * AS_STRIDE);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.x, av.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.z, av.w, u2, u3);
    }
  };

  auto run_kloop = [&](auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    int cur = 0;
    uint2 qa0 = (n_ksteps > 0) ? __ldg(cb) : make_uint2(0u, 0u);
    uint8_t sa = (n_ksteps > 0) ? __ldg(sb) : 0u;
    for (int ks = 0; ks < n_ksteps; ++ks) {
      const bool has_nxt = (ks + 1 < n_ksteps);
      const int nxt_b = cur ^ 1;
      const int nk = (ks + 1) << 6;

      uint4 pf;
      if (has_nxt) {
        pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + nk + ac_ld));
      }

      const half2 sca0 = qpn_e8m0_to_half2(sa);
      const uint2 qa1 = __ldg(cb + 32);
      const half* as0 = &As[cur][r][0];
      run_sub(as0, qa0.x, sca0, mb_tag);
      run_sub(as0 + 8, qa0.y, sca0, mb_tag);
      qa0 = __ldg(cb + 64);
      sa = __ldg(sb + 32);
      run_sub(as0 + 16, qa1.x, sca0, mb_tag);
      run_sub(as0 + 24, qa1.y, sca0, mb_tag);

      if (has_nxt) {
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0_ld][ac_ld]) = pf;
        if constexpr (AMB > 4) {
          pf = __ldg(
              reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + nk + ac_ld));
        }
      }

      const half2 sca1 = qpn_e8m0_to_half2(sa);
      const uint2 qa3 = __ldg(cb + 96);
      const half* as1 = &As[cur][r][32];
      run_sub(as1, qa0.x, sca1, mb_tag);
      run_sub(as1 + 8, qa0.y, sca1, mb_tag);
      if (has_nxt) {
        qa0 = __ldg(cb + 128);
        sa = __ldg(sb + 64);
      }
      run_sub(as1 + 16, qa3.x, sca1, mb_tag);
      run_sub(as1 + 24, qa3.y, sca1, mb_tag);

      if (has_nxt) {
        if constexpr (AMB > 4) {
          *reinterpret_cast<uint4*>(&As[nxt_b][ar0_ld + 32][ac_ld]) = pf;
        }
        __syncthreads();
        cur = nxt_b;
      }
      cb += 128;
      sb += 64;
    }
    if ((K & 32) != 0) {
      const int nxt_b = cur ^ 1;
      const int ac = (tid & 3) << 3;
      const int ar0 = tid >> 2;
      const int nk = n_ksteps << 6;
      *reinterpret_cast<uint4*>(&As[nxt_b][ar0][ac]) =
          __ldg(reinterpret_cast<const uint4*>(xrows[ar0] + nk + ac));
      __syncthreads();
      const uint2 qt0 = __ldg(cb);
      const uint8_t st0 = __ldg(sb);
      const uint2 qt1 = __ldg(cb + 32);
      const half2 sca = qpn_e8m0_to_half2(st0);
      const half* as0 = &As[nxt_b][r][0];
      run_sub(as0, qt0.x, sca, mb_tag);
      run_sub(as0 + 8, qt0.y, sca, mb_tag);
      run_sub(as0 + 16, qt1.x, sca, mb_tag);
      run_sub(as0 + 24, qt1.y, sca, mb_tag);
    }
  };

  if (rows > 56) {
    run_kloop(std::integral_constant<int, 8>{});
  } else if (rows > 48) {
    run_kloop(std::integral_constant<int, 7>{});
  } else if (rows > 40) {
    run_kloop(std::integral_constant<int, 6>{});
  } else if (rows > 32) {
    run_kloop(std::integral_constant<int, 5>{});
  } else if (rows > 24) {
    run_kloop(std::integral_constant<int, 4>{});
  } else if (rows > 16) {
    run_kloop(std::integral_constant<int, 3>{});
  } else if (rows > 8) {
    run_kloop(std::integral_constant<int, 2>{});
  } else {
    run_kloop(std::integral_constant<int, 1>{});
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int qp_ep = (lane >> 2) & 3;
  const int wn_ep = tid >> 5;
  const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);

  if constexpr (IsW13QpnGu) {
    // Each 32-col QPN_GU tile stores [gate0..15, up0..15]:
    // qp in {0, 1} holds gate, qp in {2, 3} holds up (partner = lane ^ 8).
    // Half the warp computes r0 and the partner half computes r2 in parallel.
    __syncthreads();
    half* cs = &As[0][0][0];
    if (valid) {
      const bool is_up = (qp_ep >= 2);
      const int c_loc = wn_ep * 16 + (qp_ep & 1) * 8;
#pragma unroll
      for (int mb = 0; mb < 8; ++mb) {
        const float s0 = is_up ? c0[mb][0] : c0[mb][2];
        const float s1 = is_up ? c0[mb][1] : c0[mb][3];
        const float s4 = is_up ? c0[mb][4] : c0[mb][6];
        const float s5 = is_up ? c0[mb][5] : c0[mb][7];
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        const float p4 = __shfl_xor_sync(0xFFFFFFFFu, s4, 8);
        const float p5 = __shfl_xor_sync(0xFFFFFFFFu, s5, 8);
        const int my_r = mb * 8 + row_a + (is_up ? 2 : 0);
        if (my_r < rows_ep) {
          const float g0 = (is_up ? p0 : c0[mb][0]) * ep_sc;
          const float g1 = (is_up ? p1 : c0[mb][1]) * ep_sc;
          const float g4 = (is_up ? p4 : c0[mb][4]) * ep_sc;
          const float g5 = (is_up ? p5 : c0[mb][5]) * ep_sc;
          const float u0 = (is_up ? c0[mb][2] : p0) * ep_sc;
          const float u1 = (is_up ? c0[mb][3] : p1) * ep_sc;
          const float u4 = (is_up ? c0[mb][6] : p4) * ep_sc;
          const float u5 = (is_up ? c0[mb][7] : p5) * ep_sc;
          const float prob = s_prob[my_r];
          half* dst = cs + my_r * CS_ACT_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) = __floats2half2_rn(
              apply_swiglu_prob_f16round(g0, u0, prob, swiglu_limit),
              apply_swiglu_prob_f16round(g1, u1, prob, swiglu_limit));
          *reinterpret_cast<half2*>(dst + col_a + 4) = __floats2half2_rn(
              apply_swiglu_prob_f16round(g4, u4, prob, swiglu_limit),
              apply_swiglu_prob_f16round(g5, u5, prob, swiglu_limit));
        }
      }
    }
    __syncthreads();
    const int inter = N_total >> 1;
    const int gate_base = bx_n * 128;
    const int n_vecs = rows_ep * 16;
    for (int idx = tid; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) << 3;
      if (gate_base + ac < inter) {
        *reinterpret_cast<uint4*>(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * inter +
            gate_base + ac) =
            *reinterpret_cast<const uint4*>(cs + ar * CS_ACT_STRIDE + ac);
      }
    }
  } else {
    half* cs = &As[0][0][0];
    const int c_loc = wn_ep * 32 + qp_ep * 8;
    const int slice_col_base = bx_n * 256;
    const int valid_slice_cols = min(n_slice, N_total - n_off);

    auto flush_w2_pass = [&](auto mb_base_tag, int half_off) {
      constexpr int MB_BASE = decltype(mb_base_tag)::value;
      const int pass_rows = max(0, min(32, rows_ep - half_off));
      __syncthreads();
      if (valid && pass_rows > 0) {
#pragma unroll
        for (int mbl = 0; mbl < 4; ++mbl) {
          const int mb = MB_BASE + mbl;
          const int r0 = mbl * 8 + row_a;
          const int r2 = r0 + 2;
          if (r0 < pass_rows) {
            half* dst = cs + r0 * CS_W2_STRIDE + c_loc;
            *reinterpret_cast<half2*>(dst + col_a) =
                __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
            *reinterpret_cast<half2*>(dst + col_a + 4) =
                __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
          }
          if (r2 < pass_rows) {
            half* dst = cs + r2 * CS_W2_STRIDE + c_loc;
            *reinterpret_cast<half2*>(dst + col_a) =
                __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
            *reinterpret_cast<half2*>(dst + col_a + 4) =
                __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
          }
        }
      }
      __syncthreads();
      const int n_vecs = pass_rows * 32;
      for (int idx = tid; idx < n_vecs; idx += THREADS) {
        const int ar = idx >> 5;
        const int ac = (idx & 31) << 3;
        if (slice_col_base + ac < valid_slice_cols) {
          *reinterpret_cast<uint4*>(
              dst_out +
              static_cast<size_t>(beg_base_ep + half_off + ar) * n_slice +
              slice_col_base + ac) =
              *reinterpret_cast<const uint4*>(cs + ar * CS_W2_STRIDE + ac);
        }
      }
    };

    flush_w2_pass(std::integral_constant<int, 0>{}, 0);
    if (rows_ep > 32) {
      flush_w2_pass(std::integral_constant<int, 4>{}, 32);
    }
  }
}

// High-occupancy Volta HMMA884 micro-tile grouped MXFP4 GEMM for 1 <= M <= 64:
//   - Tile: BM=16, BN=128 (WM=1, WN=4 warps x 32 cols), BK=64, 128 threads
//   - Only 16 FP32 accumulators/thread (c0[2][8]) + ~4.8 KiB SMEM -> up to
//     8 CTAs/SM (32 warps/SM, 2x occupancy vs BM=64/BN=256) with 0B lmem spill
//   - 2-tier AMB dispatch (rows <= 8 vs 9..16): warps 0..1 load As warp-
//     uniformly for AMB=1, cutting redundant activation loads by 4x vs BM=64
//   - Streaming __ldcs on qcodes/qscales keeps small M<=64 activations hot in
//     L2 while prefetching 512B/warp of weights across all 4 HMMA sub-steps
//   - Single-pass SMEM epilogue for both W13 (fused SwiGLU*prob, bit-exact vs
//     BM=64) and W2 (128B coalesced FP16 stores into down_slice)
template <bool IsW13QpnGu>
__global__ __launch_bounds__(128, 8) void moe_qpngu_pf_zb_bm16_bn128_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    const float* __restrict__ probs, half* __restrict__ dst_out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const int32_t* __restrict__ tile_grp,
    const int32_t* __restrict__ tile_base, const int32_t* __restrict__ tile_cnt,
    int N_total, int K, int topk, int n_off, int n_slice, float swiglu_limit) {
  constexpr int BM = 16;
  constexpr int WN = 4;
  constexpr int THREADS = 128;
  constexpr int AS_STRIDE = 72;
  constexpr int CS_ACT_STRIDE = 72;
  constexpr int CS_W2_STRIDE = 136;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int base = tile_base[t_idx];
  const int beg = goff[grp];
  const int rows = min(BM, goff[grp + 1] - beg - base);
  if (rows <= 0) return;
  const int e = gids[grp];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int n_tiles_total = N_total >> 5;
  const int n_tile_off = n_off >> 5;
  const int n_tile_end = min(n_tiles_total, (n_off + n_slice) >> 5);
  const int bx_n = static_cast<int>(blockIdx.x);
  const int tn = n_tile_off + bx_n * WN + wn;
  const int safe_tn = (tn < n_tile_end) ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* xrows[BM];
  __shared__ float s_prob[IsW13QpnGu ? BM : 1];
  __shared__ int32_t s_meta[3];

  static_assert(sizeof(As) >= static_cast<size_t>(BM) * CS_ACT_STRIDE *
                                  sizeof(half),
                "As SMEM too small for BM16 W13 epilogue staging");
  static_assert(sizeof(As) >= static_cast<size_t>(BM) * CS_W2_STRIDE *
                                  sizeof(half),
                "As SMEM too small for BM16 W2 epilogue staging");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    const int cr = (tid < rows) ? tid : 0;
    const int pos = beg + base + cr;
    if constexpr (IsW13QpnGu) {
      const int slot = __ldg(perm + pos);
      xrows[tid] = src_act + static_cast<size_t>(fast_div_topk(slot, topk)) * K;
      s_prob[tid] = (tid < rows) ? __ldg(probs + slot) : 0.0f;
    } else {
      xrows[tid] = src_act + static_cast<size_t>(pos) * K;
    }
  }
  __syncthreads();

  const int n_ksteps = K >> 6;
  const int ac_ld = (tid & 7) << 3;
  const int ar_ld = tid >> 3;
  const half* x_ld = xrows[ar_ld] + ac_ld;
  if (n_ksteps > 0 && (rows > 8 || ar_ld < 8)) {
    *reinterpret_cast<uint4*>(&As[0][ar_ld][ac_ld]) =
        __ldg(reinterpret_cast<const uint4*>(x_ld));
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(n_tiles_total) + safe_tn;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales + w_row * static_cast<size_t>(K >> 5) * 32u + lane;
  __syncthreads();

  float c0[2][8];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  auto run_sub = [&](const half* as_p, uint32_t qword, half2 sca, auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half2 b0, b1, b2, b3;
    qpn_dequant8_tm(qword, sca, b0, b1, b2, b3);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
    const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&b3);
#pragma unroll
    for (int mb = 0; mb < AMB; ++mb) {
      const uint4 av =
          *reinterpret_cast<const uint4*>(as_p + mb * 8 * AS_STRIDE);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.x, av.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.z, av.w, u2, u3);
    }
  };

  auto run_kloop = [&](auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    int cur = 0;
    uint2 qa0 = (n_ksteps > 0) ? __ldcs(cb) : make_uint2(0u, 0u);
    uint2 qa1 = (n_ksteps > 0) ? __ldcs(cb + 32) : make_uint2(0u, 0u);
    uint8_t sa = (n_ksteps > 0) ? __ldcs(sb) : 0u;
#pragma unroll 1
    for (int ks = 0; ks < n_ksteps; ++ks) {
      const bool has_nxt = (ks + 1 < n_ksteps);
      const int nxt_b = cur ^ 1;
      x_ld += 64;

      uint4 pf;
      if (has_nxt && (AMB == 2 || ar_ld < 8)) {
        pf = __ldg(reinterpret_cast<const uint4*>(x_ld));
      }

      const uint2 qa2 = __ldcs(cb + 64);
      const uint2 qa3 = __ldcs(cb + 96);
      const uint8_t sa1 = __ldcs(sb + 32);

      const half2 sca0 = qpn_e8m0_to_half2(sa);
      const half* as0 = &As[cur][r][0];
      run_sub(as0, qa0.x, sca0, mb_tag);
      run_sub(as0 + 8, qa0.y, sca0, mb_tag);
      run_sub(as0 + 16, qa1.x, sca0, mb_tag);
      run_sub(as0 + 24, qa1.y, sca0, mb_tag);

      if (has_nxt && (AMB == 2 || ar_ld < 8)) {
        *reinterpret_cast<uint4*>(&As[nxt_b][ar_ld][ac_ld]) = pf;
      }
      if (has_nxt) {
        qa0 = __ldcs(cb + 128);
        qa1 = __ldcs(cb + 160);
        sa = __ldcs(sb + 64);
      }

      const half2 sca1 = qpn_e8m0_to_half2(sa1);
      const half* as1 = &As[cur][r][32];
      run_sub(as1, qa2.x, sca1, mb_tag);
      run_sub(as1 + 8, qa2.y, sca1, mb_tag);
      run_sub(as1 + 16, qa3.x, sca1, mb_tag);
      run_sub(as1 + 24, qa3.y, sca1, mb_tag);

      if (has_nxt) {
        __syncthreads();
        cur = nxt_b;
      }
      cb += 128;
      sb += 64;
    }
    if ((K & 32) != 0) {
      const int nxt_b = cur ^ 1;
      if (tid < 64) {
        const int ac = (tid & 3) << 3;
        const int ar = tid >> 2;
        const int nk = n_ksteps << 6;
        *reinterpret_cast<uint4*>(&As[nxt_b][ar][ac]) =
            __ldg(reinterpret_cast<const uint4*>(xrows[ar] + nk + ac));
      }
      __syncthreads();
      const uint2 qt0 = __ldcs(cb);
      const uint2 qt1 = __ldcs(cb + 32);
      const uint8_t st0 = __ldcs(sb);
      const half2 sca = qpn_e8m0_to_half2(st0);
      const half* as0 = &As[nxt_b][r][0];
      run_sub(as0, qt0.x, sca, mb_tag);
      run_sub(as0 + 8, qt0.y, sca, mb_tag);
      run_sub(as0 + 16, qt1.x, sca, mb_tag);
      run_sub(as0 + 24, qt1.y, sca, mb_tag);
    }
  };

  if (rows > 8) {
    run_kloop(std::integral_constant<int, 2>{});
  } else {
    run_kloop(std::integral_constant<int, 1>{});
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int qp_ep = (lane >> 2) & 3;
  const int wn_ep = tid >> 5;
  const int bx_n_ep = static_cast<int>(blockIdx.x);
  const bool valid_ep =
      ((n_off >> 5) + bx_n_ep * WN + wn_ep) <
      min(N_total >> 5, (n_off + n_slice) >> 5);
  const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);

  __syncthreads();
  half* cs = &As[0][0][0];

  if constexpr (IsW13QpnGu) {
    if (valid_ep) {
      const bool is_up = (qp_ep >= 2);
      const int c_loc = wn_ep * 16 + (qp_ep & 1) * 8;
      auto store_w13_mb = [&](auto mb_tag) {
        constexpr int MB = decltype(mb_tag)::value;
        const float s0 = is_up ? c0[MB][0] : c0[MB][2];
        const float s1 = is_up ? c0[MB][1] : c0[MB][3];
        const float s4 = is_up ? c0[MB][4] : c0[MB][6];
        const float s5 = is_up ? c0[MB][5] : c0[MB][7];
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
        const float p4 = __shfl_xor_sync(0xFFFFFFFFu, s4, 8);
        const float p5 = __shfl_xor_sync(0xFFFFFFFFu, s5, 8);
        const int my_r = MB * 8 + row_a + (is_up ? 2 : 0);
        if (my_r < rows_ep) {
          const float g0 = (is_up ? p0 : c0[MB][0]) * ep_sc;
          const float g1 = (is_up ? p1 : c0[MB][1]) * ep_sc;
          const float g4 = (is_up ? p4 : c0[MB][4]) * ep_sc;
          const float g5 = (is_up ? p5 : c0[MB][5]) * ep_sc;
          const float u0 = (is_up ? c0[MB][2] : p0) * ep_sc;
          const float u1 = (is_up ? c0[MB][3] : p1) * ep_sc;
          const float u4 = (is_up ? c0[MB][6] : p4) * ep_sc;
          const float u5 = (is_up ? c0[MB][7] : p5) * ep_sc;
          const float prob = s_prob[my_r];
          half* dst = cs + my_r * CS_ACT_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) = __floats2half2_rn(
              apply_swiglu_prob_f16round(g0, u0, prob, swiglu_limit),
              apply_swiglu_prob_f16round(g1, u1, prob, swiglu_limit));
          *reinterpret_cast<half2*>(dst + col_a + 4) = __floats2half2_rn(
              apply_swiglu_prob_f16round(g4, u4, prob, swiglu_limit),
              apply_swiglu_prob_f16round(g5, u5, prob, swiglu_limit));
        }
      };
      store_w13_mb(std::integral_constant<int, 0>{});
      if (rows_ep > 8) {
        store_w13_mb(std::integral_constant<int, 1>{});
      }
    }
    __syncthreads();
    const int inter = N_total >> 1;
    const int gate_base = bx_n_ep * 64;
    const int n_vecs = rows_ep * 8;
    if (tid < n_vecs) {
      const int ar = tid >> 3;
      const int ac = (tid & 7) << 3;
      if (gate_base + ac < inter) {
        *reinterpret_cast<uint4*>(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * inter +
            gate_base + ac) =
            *reinterpret_cast<const uint4*>(cs + ar * CS_ACT_STRIDE + ac);
      }
    }
  } else {
    if (valid_ep) {
      const int c_loc = wn_ep * 32 + qp_ep * 8;
      auto store_w2_mb = [&](auto mb_tag) {
        constexpr int MB = decltype(mb_tag)::value;
        const int r0 = MB * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < rows_ep) {
          half* dst = cs + r0 * CS_W2_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[MB][0] * ep_sc, c0[MB][1] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[MB][4] * ep_sc, c0[MB][5] * ep_sc);
        }
        if (r2 < rows_ep) {
          half* dst = cs + r2 * CS_W2_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[MB][2] * ep_sc, c0[MB][3] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[MB][6] * ep_sc, c0[MB][7] * ep_sc);
        }
      };
      store_w2_mb(std::integral_constant<int, 0>{});
      if (rows_ep > 8) {
        store_w2_mb(std::integral_constant<int, 1>{});
      }
    }
    __syncthreads();
    const int slice_col_base = bx_n_ep * 128;
    const int valid_slice_cols = min(n_slice, N_total - n_off);
    const int n_vecs = rows_ep * 16;
    for (int idx = tid; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) << 3;
      if (slice_col_base + ac < valid_slice_cols) {
        *reinterpret_cast<uint4*>(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * n_slice +
            slice_col_base + ac) =
            *reinterpret_cast<const uint4*>(cs + ar * CS_W2_STRIDE + ac);
      }
    }
  }
}

// Warp-coalesced 128-bit slice-aware route reduction directly into FP32 output.
// Always overwrites out_f32[tok, n_off .. n_off + valid_cols) with the sum of
// routed expert outputs (and optional shared_fp16), independent of prior state.
__global__ __launch_bounds__(128, 8) void moe_qpngu_route_sum_slice_fp32_kernel(
    const half* __restrict__ down_slice, const int32_t* __restrict__ inv_perm,
    const half* __restrict__ shared_fp16, float* __restrict__ out_f32,
    int num_tokens, int top_k, int hidden_size, int n_off, int n_slice,
    int valid_cols) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int col = (static_cast<int>(blockIdx.x) * 128 + tid) * 8;
  const bool active = (col < valid_cols);
  const int g_col = n_off + col;

  for (int tok = static_cast<int>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int>(gridDim.y)) {
    const size_t base_slot = static_cast<size_t>(tok) * top_k;
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (top_k == 8) {
      const int32_t lane_inv =
          (lane < 8) ? __ldg(inv_perm + base_slot + lane) : -1;
      int32_t r[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        r[k] = __shfl_sync(0xFFFFFFFFu, lane_inv, k);
      }
      if (active) {
        uint4 u[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          u[k] = (r[k] >= 0)
                     ? __ldg(reinterpret_cast<const uint4*>(
                           down_slice + static_cast<size_t>(r[k]) * n_slice +
                           col))
                     : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint4 sh_u =
            (shared_fp16 != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(
                      shared_fp16 + static_cast<size_t>(tok) * hidden_size +
                      g_col))
                : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          accum_half8(u[k], s0, s1);
        }
        if (shared_fp16 != nullptr) {
          accum_half8(sh_u, s0, s1);
        }
        float* dst = out_f32 + static_cast<size_t>(tok) * hidden_size + g_col;
        *reinterpret_cast<float4*>(dst) = s0;
        *reinterpret_cast<float4*>(dst + 4) = s1;
      }
    } else if (active) {
      for (int k = 0; k < top_k; ++k) {
        const int32_t row_idx = __ldg(inv_perm + base_slot + k);
        if (row_idx < 0) continue;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(
            down_slice + static_cast<size_t>(row_idx) * n_slice + col));
        accum_half8(u, s0, s1);
      }
      if (shared_fp16 != nullptr) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(
            shared_fp16 + static_cast<size_t>(tok) * hidden_size + g_col));
        accum_half8(u, s0, s1);
      }
      float* dst = out_f32 + static_cast<size_t>(tok) * hidden_size + g_col;
      *reinterpret_cast<float4*>(dst) = s0;
      *reinterpret_cast<float4*>(dst + 4) = s1;
    }
  }
}

int prefill_max_mtiles(int S, int E, int bm) {
  const int ngroups_max = std::min(S, E);
  if (bm == 16) {
    return ngroups_max + (S - ngroups_max) / 16;
  }
  return (S + 63) / 64 + ngroups_max;
}

size_t prefill_base_ws_needed(int M, int E, int top_k, int I, int bm) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  const int mt = prefill_max_mtiles(S, E, bm);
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
      align_up_size(static_cast<size_t>(mt) * sizeof(int32_t), 256u);
  return act_bytes + 2u * counts_bytes + gids_bytes + goff_bytes +
         2u * perm_bytes + 2u * tg_bytes + 256u;
}

size_t prefill_min_ws_for_chunk(int M, int E, int top_k, int H, int I, int bm) {
  const int S = M * top_k;
  const int min_slice = std::min(H, (bm == 16) ? 128 : 256);
  const size_t min_down =
      align_up_size(static_cast<size_t>(S) * min_slice * sizeof(half), 256u);
  return prefill_base_ws_needed(M, E, top_k, I, bm) + min_down;
}

OnecatStatus run_qpngu_prefill_chunk(
    const half* hidden, const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const uint8_t* w2_qcodes,
    const uint8_t* w2_qscales, const float* w2_gscales,
    const int32_t* expert_ids, const float* expert_weights,
    const half* shared_fp16, float* out_f32, uint8_t* ws, size_t ws_bytes,
    int M, int E, int top_k, int H, int I, float swiglu_limit, bool use_bm16,
    cudaStream_t cu_stream) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  const int bm = use_bm16 ? 16 : 64;
  const int bn = use_bm16 ? 128 : 256;
  const int mt = prefill_max_mtiles(S, E, bm);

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
      align_up_size(static_cast<size_t>(mt) * sizeof(int32_t), 256u);

  size_t off = 0;
  auto* act_buf = reinterpret_cast<half*>(ws + off);
  off += act_bytes;
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += counts_bytes;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += counts_bytes;
  auto* gids = reinterpret_cast<int32_t*>(ws + off);
  off += gids_bytes;
  auto* goff = reinterpret_cast<int32_t*>(ws + off);
  off += goff_bytes;
  auto* perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;
  auto* inv_perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;
  auto* tile_grp = reinterpret_cast<int32_t*>(ws + off);
  off += tg_bytes;
  auto* tile_base = reinterpret_cast<int32_t*>(ws + off);
  off += tg_bytes;
  auto* tile_cnt = reinterpret_cast<int32_t*>(ws + off);
  off += 256u;
  auto* down_slice = reinterpret_cast<half*>(ws + off);
  const size_t avail_down = (ws_bytes > off) ? (ws_bytes - off) : 0u;

  int n_slice = H;
  const size_t full_down = static_cast<size_t>(S) * H * sizeof(half);
  if (full_down > avail_down) {
    int max_cols =
        static_cast<int>(avail_down / (static_cast<size_t>(S) * sizeof(half)));
    max_cols = (max_cols / bn) * bn;
    if (max_cols < bn) max_cols = std::min(H, bn);
    const int n_slices = ceil_div(H, max_cols);
    n_slice = ceil_div(ceil_div(H, n_slices), bn) * bn;
    if (n_slice > max_cols) n_slice = max_cols;
  }

  OnecatStatus st = ONECAT_OK;
  if (use_bm16 && E <= 512) {
    moe_qpngu_plan_bm16_e512_kernel<<<1, 256, 0, cu_stream>>>(
        expert_ids, perm, inv_perm, gids, goff, tile_grp, tile_base, tile_cnt,
        S, E, ngroups_max);
    st = check_kernel_launch("moe_qpngu_plan_bm16_e512_kernel");
    if (st != ONECAT_OK) return st;
  } else {
    st = onecat::detail::check_cuda(
        cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                        cu_stream),
        "moe_qpngu_prefill cudaMemsetAsync(counts)");
    if (st != ONECAT_OK) return st;

    st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
    if (st != ONECAT_OK) return st;

    moe_qpngu_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, gids, goff, E, ngroups_max);
    st = check_kernel_launch("moe_qpngu_compact_prefix_kernel");
    if (st != ONECAT_OK) return st;

    st = launch_moe_scatter_slots(expert_ids, cursors, perm, inv_perm, S, E,
                                  cu_stream);
    if (st != ONECAT_OK) return st;

    st = onecat::detail::check_cuda(
        cudaMemsetAsync(tile_cnt, 0, sizeof(int32_t), cu_stream),
        "moe_qpngu_prefill cudaMemsetAsync(tile_cnt)");
    if (st != ONECAT_OK) return st;

    if (use_bm16) {
      moe_qpngu_build_mtiles_kernel<16>
          <<<static_cast<unsigned>(ceil_div(ngroups_max, 256)), 256, 0,
             cu_stream>>>(goff, ngroups_max, tile_grp, tile_base, tile_cnt);
      st = check_kernel_launch("moe_qpngu_build_mtiles_kernel(16)");
    } else {
      moe_qpngu_build_mtiles_kernel<64>
          <<<static_cast<unsigned>(ceil_div(ngroups_max, 256)), 256, 0,
             cu_stream>>>(goff, ngroups_max, tile_grp, tile_base, tile_cnt);
      st = check_kernel_launch("moe_qpngu_build_mtiles_kernel(64)");
    }
    if (st != ONECAT_OK) return st;
  }

  if (use_bm16) {
    const dim3 grid_w13(static_cast<unsigned>(ceil_div(I >> 4, 4)),
                        static_cast<unsigned>(mt));
    moe_qpngu_pf_zb_bm16_bn128_kernel<true><<<grid_w13, 128, 0, cu_stream>>>(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
        perm, gids, goff, tile_grp, tile_base, tile_cnt, 2 * I, H, top_k, 0,
        2 * I, swiglu_limit);
    st = check_kernel_launch("moe_qpngu_pf_zb_bm16_bn128_kernel(w13)");
    if (st != ONECAT_OK) return st;
  } else {
    const dim3 grid_w13(static_cast<unsigned>(ceil_div(I >> 4, 8)),
                        static_cast<unsigned>(mt));
    moe_qpngu_pf_zb_bm64_bn256_kernel<true><<<grid_w13, 256, 0, cu_stream>>>(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
        perm, gids, goff, tile_grp, tile_base, tile_cnt, 2 * I, H, top_k, 0,
        2 * I, swiglu_limit);
    st = check_kernel_launch("moe_qpngu_pf_zb_bm64_bn256_kernel(w13)");
    if (st != ONECAT_OK) return st;
  }

  for (int n0 = 0; n0 < H; n0 += n_slice) {
    const int cur_cols = std::min(n_slice, H - n0);
    if (use_bm16) {
      const dim3 grid_w2(static_cast<unsigned>(ceil_div(cur_cols >> 5, 4)),
                         static_cast<unsigned>(mt));
      moe_qpngu_pf_zb_bm16_bn128_kernel<false><<<grid_w2, 128, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, nullptr, down_slice, perm,
          gids, goff, tile_grp, tile_base, tile_cnt, H, I, top_k, n0, n_slice,
          0.0f);
      st = check_kernel_launch("moe_qpngu_pf_zb_bm16_bn128_kernel(w2)");
    } else {
      const dim3 grid_w2(static_cast<unsigned>(ceil_div(cur_cols >> 5, 8)),
                         static_cast<unsigned>(mt));
      moe_qpngu_pf_zb_bm64_bn256_kernel<false><<<grid_w2, 256, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, nullptr, down_slice, perm,
          gids, goff, tile_grp, tile_base, tile_cnt, H, I, top_k, n0, n_slice,
          0.0f);
      st = check_kernel_launch("moe_qpngu_pf_zb_bm64_bn256_kernel(w2)");
    }
    if (st != ONECAT_OK) return st;

    const dim3 grid_sum(static_cast<unsigned>(ceil_div(cur_cols / 8, 128)),
                        static_cast<unsigned>(std::min(M, 65535)));
    moe_qpngu_route_sum_slice_fp32_kernel<<<grid_sum, 128, 0, cu_stream>>>(
        down_slice, inv_perm, shared_fp16, out_f32, M, top_k, H, n0, n_slice,
        cur_cols);
    st = check_kernel_launch("moe_qpngu_route_sum_slice_fp32_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

namespace onecat::sm70 {

OnecatStatus launch_moe_mxfp4_qpngu_prefill_f32(
    OnecatSession sess, const OnecatMoeMxfp4QpnGuForwardDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "launch_moe_mxfp4_qpngu_prefill_f32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t top_k = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  if (M == 0) return ONECAT_OK;
  if (M < 0 || E <= 0 || top_k <= 0 || H <= 0 || I <= 0 || (H % 32) != 0 ||
      (I % 32) != 0 || desc->expert_ids == nullptr) {
    onecat::detail::set_last_error(
        "launch_moe_mxfp4_qpngu_prefill_f32: invalid dims or null expert_ids");
    return ONECAT_ERR_INVALID_ARG;
  }

  const bool use_bm16 = (M <= 64);
  const int bm = use_bm16 ? 16 : 64;
  const size_t min_need = prefill_min_ws_for_chunk(1, E, top_k, H, I, bm);
  if (desc->workspace_bytes < min_need) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "launch_moe_mxfp4_qpngu_prefill_f32: workspace too small "
                  "(got %zu B, need >= %zu B for 1 token)",
                  desc->workspace_bytes, min_need);
    onecat::detail::set_last_error(msg);
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "launch_moe_mxfp4_qpngu_prefill_f32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  int cur_dev = 0;
  const cudaError_t dev_err = cudaGetDevice(&cur_dev);
  if (dev_err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_err, "launch_moe_mxfp4_qpngu_prefill_f32(cudaGetDevice)");
  }
  if (use_bm16) {
    // 50% carveout (64 KiB SMEM / 64 KiB L1) accommodates 8 CTAs/SM (~38 KiB
    // SMEM) while preserving 64 KiB L1 for small-batch activation reuse.
    static FuncAttrOnce bm16_w13_carveout;
    static FuncAttrOnce bm16_w2_carveout;
    OnecatStatus attr_st = bm16_w13_carveout.ensure_carveout(
        reinterpret_cast<const void*>(
            moe_qpngu_pf_zb_bm16_bn128_kernel<true>),
        cur_dev, 50, "moe_qpngu_pf_zb_bm16_bn128_kernel(w13)");
    if (attr_st != ONECAT_OK) return attr_st;
    attr_st = bm16_w2_carveout.ensure_carveout(
        reinterpret_cast<const void*>(
            moe_qpngu_pf_zb_bm16_bn128_kernel<false>),
        cur_dev, 50, "moe_qpngu_pf_zb_bm16_bn128_kernel(w2)");
    if (attr_st != ONECAT_OK) return attr_st;
  } else {
    // Pin 64 KiB SMEM / 64 KiB L1 on SM70 (50% carveout) so 2 CTAs/SM fit while
    // keeping maximum L1 capacity for weight and activation reads.
    static FuncAttrOnce w13_carveout;
    static FuncAttrOnce w2_carveout;
    OnecatStatus attr_st = w13_carveout.ensure_carveout(
        reinterpret_cast<const void*>(moe_qpngu_pf_zb_bm64_bn256_kernel<true>),
        cur_dev, 50, "moe_qpngu_pf_zb_bm64_bn256_kernel(w13)");
    if (attr_st != ONECAT_OK) return attr_st;
    attr_st = w2_carveout.ensure_carveout(
        reinterpret_cast<const void*>(moe_qpngu_pf_zb_bm64_bn256_kernel<false>),
        cur_dev, 50, "moe_qpngu_pf_zb_bm64_bn256_kernel(w2)");
    if (attr_st != ONECAT_OK) return attr_st;
  }

  // Largest chunk cm in [1..M] fitting workspace_bytes and gridDim.y <= 65535.
  int32_t lo = 1;
  int32_t hi = M;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    const int64_t sm = static_cast<int64_t>(mid) * top_k;
    const int64_t ng = std::min<int64_t>(sm, E);
    const int64_t mt_lim =
        use_bm16 ? (ng + (sm - ng) / 16) : ((sm + 63) / 64 + ng);
    if (sm <= 2147483647LL && mt_lim <= 65535LL &&
        prefill_min_ws_for_chunk(mid, E, top_k, H, I, bm) <=
            desc->workspace_bytes) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int32_t max_chunk = lo;

  const auto* x_h = static_cast<const half*>(desc->hidden_fp16);
  const auto* sh_h = static_cast<const half*>(desc->shared_out_fp16);
  const auto* w13c = static_cast<const uint8_t*>(desc->w13_qcodes_qpngu);
  const auto* w13s = static_cast<const uint8_t*>(desc->w13_qscales_qpngu);
  const auto* w2c = static_cast<const uint8_t*>(desc->w2_qcodes_qpn);
  const auto* w2s = static_cast<const uint8_t*>(desc->w2_qscales_qpn);
  auto* ws = static_cast<uint8_t*>(desc->workspace);

  for (int32_t t0 = 0; t0 < M; t0 += max_chunk) {
    const int32_t cm = std::min(max_chunk, M - t0);
    OnecatStatus st = run_qpngu_prefill_chunk(
        x_h + static_cast<size_t>(t0) * H, w13c, w13s, desc->w13_gscales, w2c,
        w2s, desc->w2_gscales, desc->expert_ids + static_cast<size_t>(t0) * top_k,
        desc->expert_weights + static_cast<size_t>(t0) * top_k,
        sh_h ? (sh_h + static_cast<size_t>(t0) * H) : nullptr,
        desc->moe_out_f32 + static_cast<size_t>(t0) * H, ws,
        desc->workspace_bytes, cm, E, top_k, H, I, desc->swiglu_limit, use_bm16,
        cu_stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70

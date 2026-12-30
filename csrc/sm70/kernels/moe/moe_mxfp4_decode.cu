// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Native MXFP4 QPN Prepack & Fused Decode Kernels (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "moe_fused_common.cuh"
#include "moe_mxfp4_decode_small_m.cuh"
#include "moe_mxfp4_decode_w13_w2.cuh"
#include <atomic>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::silu_f32;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;
using onecat::sm70::moe_detail::qpn_permute_nibbles_even_odd;

// Pass 1 of QPN prepack: per-expert E8M0 scale rebase into FP16 normal window
// [113..142] so `e8m0_to_half2(b') * (gscale * 2^14)` is 100% exact in FP16.
__global__ __launch_bounds__(256) void moe_qpn_find_e8m0_shift_kernel(
    const uint8_t* __restrict__ scales_in, int32_t* __restrict__ shifts_out,
    float* __restrict__ gscales_out, int num_experts, size_t elems_per_expert) {
  const int e = blockIdx.x;
  if (e >= num_experts) return;

  const uint8_t* ptr = scales_in + static_cast<size_t>(e) * elems_per_expert;
  int lo = 255;
  int hi = 0;
  for (size_t i = threadIdx.x; i < elems_per_expert; i += blockDim.x) {
    const int v = static_cast<int>(ptr[i]);
    if (v > 0 && v < 255) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
    hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
  }
  __shared__ int s_lo[8];
  __shared__ int s_hi[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_lo[warp] = lo;
    s_hi[warp] = hi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int glo = 255;
    int ghi = 0;
    for (int w = 0; w < 8; ++w) {
      if (s_lo[w] < glo) glo = s_lo[w];
      if (s_hi[w] > ghi) ghi = s_hi[w];
    }
    int shift = 0;
    if (glo <= ghi) {
      // Rebase so the expert's maximum finite E8M0 scale lands at 142 (2^15).
      // Keeps qpn_e8m0_to_half2(sr) <= 32768.0 (never overflows FP16 even for
      // raw E8M0 s >= 129) while gscales_out[e] * 2^14 is applied in FP32.
      shift = 142 - ghi;
    }
    shifts_out[e] = shift;
    gscales_out[e] = ldexpf(1.0f, -shift);
  }
}

// Pass 2 of QPN prepack: permute [batch_e, N, K/2] codes + [batch_e, N, K/32]
// scales into QPN fragment layout into scratch buffers.
__global__ __launch_bounds__(128) void moe_qpn_prepack_batch_kernel(
    const uint8_t* __restrict__ codes_in, const uint8_t* __restrict__ scales_in,
    const int32_t* __restrict__ shifts, uint8_t* __restrict__ codes_out,
    uint8_t* __restrict__ scales_out, int e_beg, int batch_e, int N, int K) {
  const int e_loc = blockIdx.y;
  if (e_loc >= batch_e) return;
  const int e = e_beg + e_loc;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_tiles = N >> 5;
  const int G = K >> 4;
  const int SG = K >> 5;
  const int unit = blockIdx.x * 4 + warp;
  if (unit >= n_tiles * G) return;

  const int tile = unit / G;
  const int cg = unit % G;
  const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row = tile * 32 + col;

  const uint2 raw = *reinterpret_cast<const uint2*>(
      codes_in + (static_cast<size_t>(e) * N + row) * (K >> 1) +
      static_cast<size_t>(cg) * 8);
  const uint2 packed = make_uint2(qpn_permute_nibbles_even_odd(raw.x),
                                  qpn_permute_nibbles_even_odd(raw.y));
  const size_t dst_code_idx =
      ((static_cast<size_t>(e_loc) * n_tiles + tile) * G + cg) * 32 + lane;
  reinterpret_cast<uint2*>(codes_out)[dst_code_idx] = packed;

  if ((cg & 1) == 0) {
    const int sg = cg >> 1;
    const uint8_t s =
        scales_in[(static_cast<size_t>(e) * N + row) * SG + sg];
    const int shift = shifts[e];
    uint8_t sr = 0u;
    if (s == 255u) {
      sr = 255u;
    } else if (s > 0u) {
      const int v = static_cast<int>(s) + shift;
      if (v >= 103) {
        sr = static_cast<uint8_t>(v > 254 ? 254 : v);
      }
    }
    const size_t dst_sc_idx =
        ((static_cast<size_t>(e_loc) * n_tiles + tile) * SG + sg) * 32 + lane;
    scales_out[dst_sc_idx] = sr;
  }
}

// Parallel 2-warp first-occurrence route planner for decode/verify (S <= 64).
// 3 barriers total (~3 us vs 24.4 us serial), exact first-occurrence order!
__global__ __launch_bounds__(64, 8) void moe_qpn_route_plan_small_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max) {
  __shared__ int32_t s_ids[64];
  __shared__ int32_t s_gid_idx[64];
  __shared__ int32_t s_goff_head[64];
  __shared__ int32_t s_w0_heads;
  __shared__ int32_t s_w0_cnt;
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int32_t my_e = -1;
  if (tid < S) {
    const int32_t e = __ldg(expert_ids + tid);
    my_e = (e >= 0 && e < E) ? e : -1;
  }
  s_ids[tid] = my_e;
  __syncthreads();

  int first_idx = tid;
  int rank_in_grp = 0;
  int grp_cnt = 0;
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
  int head_val = is_head ? 1 : 0;
  int cnt_val = is_head ? grp_cnt : 0;

  // 2-warp inclusive prefix sum of head_val & cnt_val across 64 lanes.
  int h_inc = head_val;
  int c_inc = cnt_val;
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
  __syncthreads();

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
  __syncthreads();

  if (my_e >= 0) {
    const int base = s_goff_head[first_idx];
    perm[base + rank_in_grp] = tid;
    if (is_head) {
      const int g = s_gid_idx[tid];
      gids[g] = my_e;
      goff[g] = base;
    }
  }
  const int tot_ng = s_tot_ng;
  const int tot_pos = s_tot_pos;
  for (int g = tot_ng + tid; g <= ngroups_max; g += 64) {
    goff[g] = tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

// Fast single-CTA parallel route planner for mid-batch decode/verify
// (64 < S <= 512, E <= 512): zeroes SMEM counts, computes histogram, runs
// 256-thread warp-prefix compaction into gids/goff, and scatters perm in 1
// launch with zero cudaMemsetAsync and zero global count/cursor traffic.
__global__ __launch_bounds__(256, 4) void moe_qpn_route_plan_mid_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  __shared__ int32_t s_w_act[8];
  __shared__ int32_t s_w_cnt[8];
  __shared__ int32_t s_next_ng;
  __shared__ int32_t s_next_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  for (int e = tid; e < E; e += 256) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  for (int i = tid; i < S; i += 256) {
    const int32_t e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int prev_ng = 0;
  int prev_pos = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tid;
    const int c = (e < E) ? s_cnt[e] : 0;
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

    if (e < E) {
      const int p_exc = prev_pos + s_w_cnt[warp] + c_inc - c;
      s_cur[e] = p_exc;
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

  for (int i = tid; i < S; i += 256) {
    const int32_t e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_cur[e], 1);
      perm[pos] = i;
    }
  }
}

// Volta HMMA884 Split-M Router GEMM + sqrt(softplus) + bias (M <= 64,
// K % 256 == 0, E % 8 == 0): L2-cached W_fp16[E, K] with Split-M grid
// saturating all 80 V100 SMs (MT in {1, 2}, <= 64 regs, lmem == 0B).
template <int MT>
__global__ __launch_bounds__(256, 3) void v41_router_hmma_scores_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const float* __restrict__ bias_fp32, float2* __restrict__ out_pairs,
    int32_t num_tokens, int32_t num_experts, int32_t hidden_size) {
  __shared__ union {
    __align__(16) half w[2][8][264];
    float red[8][8][9];
  } s_mem;

  const int e0 = static_cast<int>(blockIdx.x) * 8;
  const int m_base = static_cast<int>(blockIdx.y) * (MT * 8);
  if (e0 >= num_experts || m_base >= num_tokens) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int w_ld_row = tid >> 5;       // 0..7 (8 experts)
  const int w_ld_c8 = (tid & 31) * 8;  // 0..248 (256 halfs = 32 uint4s/row)
  const int k_sub = warp * 32 + qp * 8;

  auto load_w_tile = [&](int buf, int k_base) {
    *reinterpret_cast<uint4*>(&s_mem.w[buf][w_ld_row][w_ld_c8]) = __ldg(
        reinterpret_cast<const uint4*>(
            w_fp16 + static_cast<size_t>(e0 + w_ld_row) * hidden_size + k_base +
            w_ld_c8));
  };

  float c[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mt][i] = 0.0f;
  }

  load_w_tile(0, 0);
  __syncthreads();
  int buf = 0;

  for (int k_base = 0; k_base < hidden_size; k_base += 256) {
    const bool more = (k_base + 256) < hidden_size;
    uint4 next_w = make_uint4(0u, 0u, 0u, 0u);
    if (more) {
      next_w = __ldg(reinterpret_cast<const uint4*>(
          w_fp16 + static_cast<size_t>(e0 + w_ld_row) * hidden_size + k_base +
          256 + w_ld_c8));
    }
    const uint4 b01 = *reinterpret_cast<const uint4*>(&s_mem.w[buf][r][k_sub]);
    const int k_off = k_base + k_sub;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int tok = m_base + mt * 8 + r;
      const uint4 a01 =
          (tok < num_tokens)
              ? __ldg(reinterpret_cast<const uint4*>(
                    x_fp16 + static_cast<size_t>(tok) * hidden_size + k_off))
              : make_uint4(0u, 0u, 0u, 0u);
      ONECAT_QPN_MMA_8N8K4(c[mt], a01.x, a01.y, b01.x, b01.y);
      ONECAT_QPN_MMA_8N8K4(c[mt], a01.z, a01.w, b01.z, b01.w);
    }
    if (more) {
      *reinterpret_cast<uint4*>(&s_mem.w[buf ^ 1][w_ld_row][w_ld_c8]) = next_w;
      __syncthreads();
      buf ^= 1;
    }
  }
  __syncthreads();

  const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int out_col = (((lane >> 1) & 1) << 1);
  const float b_e =
      (tid < 64 && bias_fp32 != nullptr) ? __ldg(bias_fp32 + e0 + (tid & 7))
                                         : 0.0f;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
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
        const float x =
            (s_mem.red[0][r_loc][c_loc] + s_mem.red[1][r_loc][c_loc]) +
            (s_mem.red[2][r_loc][c_loc] + s_mem.red[3][r_loc][c_loc]) +
            (s_mem.red[4][r_loc][c_loc] + s_mem.red[5][r_loc][c_loc]) +
            (s_mem.red[6][r_loc][c_loc] + s_mem.red[7][r_loc][c_loc]);
        const float sp =
            (x > 20.0f) ? x
                        : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
        const float s = sqrtf(fmaxf(sp, 0.0f));
        out_pairs[static_cast<size_t>(tok) * num_experts + e0 + c_loc] =
            make_float2(s, s + b_e);
      }
    }
    if (mt + 1 < MT) __syncthreads();
  }
}

}  // namespace

namespace onecat::sm70::moe_detail {

OnecatStatus launch_moe_qpn_decode_fused(
    const half* hidden, const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const uint8_t* w2_qcodes,
    const uint8_t* w2_qscales, const float* w2_gscales,
    const int32_t* expert_ids, const float* expert_weights,
    const half* shared_fp16, OnecatEvent shared_done_ev, float* out_f32,
    uint8_t* ws, size_t ws_bytes, int M, int E, int top_k, int H, int I,
    float swiglu_limit, OnecatStream stream, cudaStream_t cu_stream) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  OnecatStatus st = ONECAT_OK;
    const size_t act_bytes =
        align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
    const size_t perm_bytes =
        align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
    const size_t gids_bytes =
        align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
    const size_t goff_bytes = align_up_size(
        static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);
    const size_t need = act_bytes + perm_bytes + gids_bytes + goff_bytes;
    if (ws_bytes < need) {
      onecat::detail::set_last_error(
          "onecat_moe_mxfp4_qpn_forward_fp32: workspace too small for decode");
      return ONECAT_ERR_OOM;
    }
    size_t off = 0;
    auto* act_slots = reinterpret_cast<half*>(ws + off);
    off += act_bytes;
    auto* perm = reinterpret_cast<int32_t*>(ws + off);
    off += perm_bytes;
    auto* gids = reinterpret_cast<int32_t*>(ws + off);
    off += gids_bytes;
    auto* goff = reinterpret_cast<int32_t*>(ws + off);

    if (S <= 64) {
      moe_qpn_route_plan_small_kernel<<<1, 64, 0, cu_stream>>>(
          expert_ids, perm, gids, goff, S, E, ngroups_max);
      st = check_kernel_launch("moe_qpn_route_plan_small_kernel");
    } else {
      moe_qpn_route_plan_mid_kernel<<<1, 256, 0, cu_stream>>>(
          expert_ids, perm, gids, goff, S, E, ngroups_max);
      st = check_kernel_launch("moe_qpn_route_plan_mid_kernel");
    }
    if (st != ONECAT_OK) return st;

    auto launch_w13 = [&]<int K, int KS>() -> OnecatStatus {
      const size_t w13_part_bytes = align_up_size(
          static_cast<size_t>(KS) * S * 2 * I * sizeof(float), 256u);
      if (M <= 24 && S <= 192 && (I & 31) == 0 &&
          ws_bytes >= need + w13_part_bytes) {
        auto* part_gu = reinterpret_cast<float*>(ws + need);
        const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                            static_cast<unsigned>(ngroups_max),
                            static_cast<unsigned>(KS));
        moe_qpn_w13_ks_zb32_kernel<K, KS><<<grid_w13, 128, 0, cu_stream>>>(
            w13_qcodes, w13_qscales, w13_gscales, hidden, part_gu, perm, gids,
            goff, I, S, top_k);
        OnecatStatus s1 = check_kernel_launch("moe_qpn_w13_ks_zb32_kernel");
        if (s1 != ONECAT_OK) return s1;
        const dim3 grid_red(static_cast<unsigned>(I >> 5),
                            static_cast<unsigned>(S));
        moe_qpn_w13_ks_swiglu_reduce_kernel<KS><<<grid_red, 32, 0, cu_stream>>>(
            part_gu, expert_weights, act_slots, I, S, swiglu_limit);
        return check_kernel_launch("moe_qpn_w13_ks_swiglu_reduce_kernel");
      }
      if (M <= 48 && S <= 384 && (I & 31) == 0) {
        const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                            static_cast<unsigned>(ngroups_max));
        if (M <= 16) {
          moe_qpn_w13_zb_swiglu_kernel<K, 4><<<grid_w13, 256, 0, cu_stream>>>(
              w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights,
              act_slots, perm, gids, goff, I, top_k, swiglu_limit);
          return check_kernel_launch("moe_qpn_w13_zb_swiglu_kernel<4>");
        }
        moe_qpn_w13_zb_swiglu_kernel<K, 2><<<grid_w13, 128, 0, cu_stream>>>(
            w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights,
            act_slots, perm, gids, goff, I, top_k, swiglu_limit);
        return check_kernel_launch("moe_qpn_w13_zb_swiglu_kernel<2>");
      }
      const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                          static_cast<unsigned>(ngroups_max));
      static std::atomic<uint32_t> w13_carve_mask{0u};
      int cur_dev = 0;
      (void)cudaGetDevice(&cur_dev);
      const uint32_t dbit =
          (cur_dev >= 0 && cur_dev < 32) ? (1u << cur_dev) : 0u;
      if (dbit == 0u ||
          (w13_carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
        (void)cudaFuncSetAttribute(
            moe_qpn_w13_swiglu_kernel<K, 8>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (dbit != 0u) w13_carve_mask.fetch_or(dbit, std::memory_order_relaxed);
      }
      moe_qpn_w13_swiglu_kernel<K, 8><<<grid_w13, 256, 0, cu_stream>>>(
          w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights,
          act_slots, perm, gids, goff, I, top_k, swiglu_limit);
      return check_kernel_launch("moe_qpn_w13_swiglu_kernel");
    };
    st = (H == 6144) ? launch_w13.template operator()<6144, 6>()
                     : launch_w13.template operator()<5120, 5>();
    if (st != ONECAT_OK) return st;

    const unsigned w2_blocks = static_cast<unsigned>(H >> 5);
    if (shared_done_ev != nullptr) {
      st = onecat_stream_wait_event(stream, shared_done_ev);
      if (st != ONECAT_OK) return st;
    }

    const bool use_nw12 = (M <= 12 && S <= 96);
    auto launch_w2_zb = [&]<int KD>() -> OnecatStatus {
      if (M <= 8 && S <= 64) {
        if (H == 6144) {
          // 192 CTAs (6144/32) fits in 1 wave at 3 CTAs/SM (240 slots) with NW=8!
          moe_qpn_w2_route_zb_kernel<KD, 8, 8, 64><<<w2_blocks, 256, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        } else if (use_nw12) {
          moe_qpn_w2_route_zb_kernel<KD, 12, 8, 64><<<w2_blocks, 384, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        } else {
          moe_qpn_w2_route_zb_kernel<KD, 16, 8, 64><<<w2_blocks, 512, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        }
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<8,64>");
      }
      if (M <= 16 && S <= 96) {
        if (H == 6144) {
          // 192 CTAs (6144/32) fits in 1 wave at 3 CTAs/SM (240 slots) with NW=8!
          moe_qpn_w2_route_zb_kernel<KD, 8, 16, 96><<<w2_blocks, 256, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        } else if (use_nw12) {
          moe_qpn_w2_route_zb_kernel<KD, 12, 16, 96><<<w2_blocks, 384, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        } else {
          moe_qpn_w2_route_zb_kernel<KD, 16, 16, 96><<<w2_blocks, 512, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        }
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<16,96>");
      }
      if (M <= 32 && S <= 192) {
        if (H == 6144) {
          moe_qpn_w2_route_zb_kernel<KD, 8, 32, 192><<<w2_blocks, 256, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        } else {
          moe_qpn_w2_route_zb_kernel<KD, 16, 32, 192><<<w2_blocks, 512, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        }
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<32,192>");
      }
      moe_qpn_w2_route_zb_kernel<KD, 16, 64, 384><<<w2_blocks, 512, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
          shared_fp16, out_f32, H, top_k, ngroups_max, M);
      return check_kernel_launch("moe_qpn_w2_route_zb_kernel<16,64,384>");
    };
    if (I == 288) return launch_w2_zb.template operator()<288>();
    if (I == 512 && (H & 127) == 0 && M <= 24 && S <= 192) {
      const int n4 = (M * H) >> 2;
      moe_qpn_w2_init_from_shared_kernel<<<(n4 + 255) >> 8, 256, 0, cu_stream>>>(
          shared_fp16, out_f32, n4);
      st = check_kernel_launch("moe_qpn_w2_init_from_shared_kernel");
      if (st != ONECAT_OK) return st;
      const dim3 grid_em(static_cast<unsigned>(H >> 7),
                         static_cast<unsigned>(ngroups_max));
      moe_qpn_w2_emajor_zb512_kernel<<<grid_em, 128, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
          out_f32, H, top_k, ngroups_max);
      return check_kernel_launch("moe_qpn_w2_emajor_zb512_kernel");
    }
    if (I == 512) return launch_w2_zb.template operator()<512>();
    if (I == 640) return launch_w2_zb.template operator()<640>();
    return launch_w2_zb.template operator()<576>();
  }

OnecatStatus launch_v41_router_hmma_scores(
    const half* x_fp16, const half* w_fp16, const float* bias_fp32,
    float2* out_pairs, int32_t num_tokens, int32_t num_experts,
    int32_t hidden_size, cudaStream_t cu_stream) {
  const unsigned gx = static_cast<unsigned>(num_experts >> 3);
  if (num_tokens <= 8) {
    v41_router_hmma_scores_kernel<1><<<dim3(gx, 1u), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  } else if (num_tokens <= 16) {
    v41_router_hmma_scores_kernel<2><<<dim3(gx, 1u), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  } else if (num_tokens <= 24) {
    const unsigned gy = static_cast<unsigned>((num_tokens + 7) >> 3);
    v41_router_hmma_scores_kernel<1><<<dim3(gx, gy), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  } else {
    const unsigned gy = static_cast<unsigned>((num_tokens + 15) >> 4);
    v41_router_hmma_scores_kernel<2><<<dim3(gx, gy), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  }
  return check_kernel_launch("v41_router_hmma_scores_kernel");
}

static OnecatStatus launch_v41_router_sk5_impl(
    const half* x_fp16, const half* w_fp16, const float* bias_fp32,
    float* ws_part_fp32, int32_t* out_ids, float* out_weights,
    int32_t* out_perm, int32_t* out_gids, int32_t* out_goff,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    float routed_scaling_factor, bool norm_topk_prob, cudaStream_t cu_stream) {
  const unsigned gz = static_cast<unsigned>((num_tokens + 23) / 24);
  const dim3 grid_g(static_cast<unsigned>(num_experts >> 3), 5u, gz);
  if (num_tokens <= 8) {
    v41_router_sk5_hmma_kernel<1><<<dim3(grid_g.x, 5u, 1u), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, ws_part_fp32, num_tokens, num_experts);
  } else if (num_tokens <= 16) {
    v41_router_sk5_hmma_kernel<2><<<dim3(grid_g.x, 5u, 1u), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, ws_part_fp32, num_tokens, num_experts);
  } else {
    v41_router_sk5_hmma_kernel<3><<<grid_g, 256, 0, cu_stream>>>(
        x_fp16, w_fp16, ws_part_fp32, num_tokens, num_experts);
  }
  OnecatStatus st = check_kernel_launch("v41_router_sk5_hmma_kernel");
  if (st != ONECAT_OK) return st;
  if (num_tokens <= 8) {
    if (num_experts == 384 && top_k == 6) {
      v41_router_sk5_topk_plan_kernel<384, 6><<<1u, 256, 0, cu_stream>>>(
          ws_part_fp32, bias_fp32, out_ids, out_weights, out_perm, out_gids,
          out_goff, num_tokens, routed_scaling_factor, norm_topk_prob);
      return check_kernel_launch("v41_router_sk5_topk_plan_kernel<384,6>");
    }
    v41_router_sk5_topk_plan_kernel<128, 3><<<1u, 256, 0, cu_stream>>>(
        ws_part_fp32, bias_fp32, out_ids, out_weights, out_perm, out_gids,
        out_goff, num_tokens, routed_scaling_factor, norm_topk_prob);
    return check_kernel_launch("v41_router_sk5_topk_plan_kernel<128,3>");
  }
  const unsigned plan_thr = (num_tokens <= 12) ? 384u : 768u;
  if (num_tokens <= 24) {
    if (num_experts == 384 && top_k == 6) {
      v41_router_sk5_topk_plan_m24_kernel<384, 6, 24>
          <<<1u, plan_thr, 0, cu_stream>>>(
              ws_part_fp32, bias_fp32, out_ids, out_weights, out_perm, out_gids,
              out_goff, num_tokens, routed_scaling_factor, norm_topk_prob);
      return check_kernel_launch("v41_router_sk5_topk_plan_m24_kernel<384,6>");
    }
    v41_router_sk5_topk_plan_m24_kernel<128, 3, 24>
        <<<1u, plan_thr, 0, cu_stream>>>(
            ws_part_fp32, bias_fp32, out_ids, out_weights, out_perm, out_gids,
            out_goff, num_tokens, routed_scaling_factor, norm_topk_prob);
    return check_kernel_launch("v41_router_sk5_topk_plan_m24_kernel<128,3>");
  }
  if (num_experts == 384 && top_k == 6) {
    v41_router_sk5_topk_plan_m24_kernel<384, 6, 48>
        <<<1u, 768u, 0, cu_stream>>>(
            ws_part_fp32, bias_fp32, out_ids, out_weights, out_perm, out_gids,
            out_goff, num_tokens, routed_scaling_factor, norm_topk_prob);
    return check_kernel_launch("v41_router_sk5_topk_plan_m48_kernel<384,6>");
  }
  v41_router_sk5_topk_plan_m24_kernel<128, 3, 48><<<1u, 768u, 0, cu_stream>>>(
      ws_part_fp32, bias_fp32, out_ids, out_weights, out_perm, out_gids,
      out_goff, num_tokens, routed_scaling_factor, norm_topk_prob);
  return check_kernel_launch("v41_router_sk5_topk_plan_m48_kernel<128,3>");
}

OnecatStatus launch_v41_router_gemv_topk_sk5(
    const half* x_fp16, const half* w_fp16, const float* bias_fp32,
    float* ws_part_fp32, int32_t* out_ids, float* out_weights,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    float routed_scaling_factor, bool norm_topk_prob, cudaStream_t cu_stream) {
  return launch_v41_router_sk5_impl(
      x_fp16, w_fp16, bias_fp32, ws_part_fp32, out_ids, out_weights, nullptr,
      nullptr, nullptr, num_tokens, num_experts, top_k, routed_scaling_factor,
      norm_topk_prob, cu_stream);
}

OnecatStatus launch_moe_qpn_route_small_or_mid(
    const int32_t* expert_ids, int32_t* perm, int32_t* gids, int32_t* goff,
    int S, int E, int ngroups_max, cudaStream_t cu_stream) {
  if (S <= 64) {
    moe_qpn_route_plan_small_kernel<<<1, 64, 0, cu_stream>>>(
        expert_ids, perm, gids, goff, S, E, ngroups_max);
    return check_kernel_launch("moe_qpn_route_plan_small_kernel");
  }
  moe_qpn_route_plan_mid_kernel<<<1, 256, 0, cu_stream>>>(
      expert_ids, perm, gids, goff, S, E, ngroups_max);
  return check_kernel_launch("moe_qpn_route_plan_mid_kernel");
}

OnecatStatus launch_moe_qpn_w13_k(
    const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const half* hidden, const float* expert_weights,
    half* act_buf, const int32_t* perm, const int32_t* gids,
    const int32_t* goff, int H, int I, int top_k, int ngroups_max,
    float swiglu_limit, cudaStream_t cu_stream) {
  const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                      static_cast<unsigned>(ngroups_max));
  if (H == 6144) {
    moe_qpn_w13_swiglu_kernel<6144, 8><<<grid_w13, 256, 0, cu_stream>>>(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
        perm, gids, goff, I, top_k, swiglu_limit);
  } else {
    moe_qpn_w13_swiglu_kernel<5120, 8><<<grid_w13, 256, 0, cu_stream>>>(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
        perm, gids, goff, I, top_k, swiglu_limit);
  }
  return check_kernel_launch("moe_qpn_w13_swiglu_kernel");
}

}  // namespace onecat::sm70::moe_detail

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_prepack(
    OnecatSession sess, const OnecatMoeMxfp4PrepackDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_qpn_prepack: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  void* codes_inout = desc->codes_inout;
  void* scales_inout = desc->scales_inout;
  float* gscales_out = desc->gscales_out;
  void* workspace = desc->workspace;
  const size_t workspace_bytes = desc->workspace_bytes;
  const int32_t num_experts = desc->num_experts;
  const int32_t n_rows = desc->n_rows;
  const int32_t k_cols = desc->k_cols;
  if (codes_inout == nullptr || scales_inout == nullptr ||
      gscales_out == nullptr || workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_prepack: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_experts <= 0 || n_rows <= 0 || k_cols <= 0 || (n_rows % 32) != 0 ||
      (k_cols % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_prepack: requires N%32==0 and K%32==0");
    return ONECAT_ERR_INVALID_ARG;
  }

  const size_t expert_code_bytes =
      static_cast<size_t>(n_rows) * static_cast<size_t>(k_cols >> 1);
  const size_t expert_scale_bytes =
      static_cast<size_t>(n_rows) * static_cast<size_t>(k_cols >> 5);
  const size_t shifts_bytes =
      align_up_size(static_cast<size_t>(num_experts) * sizeof(int32_t), 256u);
  const size_t min_need =
      shifts_bytes + align_up_size(expert_code_bytes, 256u) +
      align_up_size(expert_scale_bytes, 256u);
  if (workspace_bytes < min_need) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_prepack: workspace smaller than 1 expert");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_mxfp4_qpn_prepack");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  auto* ws = static_cast<uint8_t*>(workspace);
  auto* shifts = reinterpret_cast<int32_t*>(ws);
  auto* codes_u8 = static_cast<uint8_t*>(codes_inout);
  auto* scales_u8 = static_cast<uint8_t*>(scales_inout);

  moe_qpn_find_e8m0_shift_kernel<<<static_cast<unsigned>(num_experts), 256, 0,
                                   cu_stream>>>(
      scales_u8, shifts, gscales_out, num_experts, expert_scale_bytes);
  OnecatStatus st = check_kernel_launch("moe_qpn_find_e8m0_shift_kernel");
  if (st != ONECAT_OK) return st;

  const size_t avail = workspace_bytes - shifts_bytes;
  const size_t per_e = expert_code_bytes + expert_scale_bytes;
  int max_batch = static_cast<int>(avail / (per_e + 512u));
  if (max_batch < 1) max_batch = 1;
  if (max_batch > num_experts) max_batch = num_experts;
  if (max_batch > 65535) max_batch = 65535;
  // Ensure aligned sub-buffers fit inside avail.
  while (max_batch > 1 &&
         align_up_size(static_cast<size_t>(max_batch) * expert_code_bytes,
                       256u) +
                 align_up_size(
                     static_cast<size_t>(max_batch) * expert_scale_bytes,
                     256u) >
             avail) {
    max_batch /= 2;
  }

  uint8_t* scratch_codes = ws + shifts_bytes;
  uint8_t* scratch_scales =
      scratch_codes +
      align_up_size(static_cast<size_t>(max_batch) * expert_code_bytes, 256u);

  const int total_units = (n_rows >> 5) * (k_cols >> 4);
  const int gx = ceil_div(total_units, 4);

  for (int e0 = 0; e0 < num_experts; e0 += max_batch) {
    const int be = std::min(max_batch, num_experts - e0);
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(be));
    moe_qpn_prepack_batch_kernel<<<grid, 128, 0, cu_stream>>>(
        codes_u8, scales_u8, shifts, scratch_codes, scratch_scales, e0, be,
        n_rows, k_cols);
    st = check_kernel_launch("moe_qpn_prepack_batch_kernel");
    if (st != ONECAT_OK) return st;

    st = onecat::detail::check_cuda(
        cudaMemcpyAsync(
            codes_u8 + static_cast<size_t>(e0) * expert_code_bytes,
            scratch_codes, static_cast<size_t>(be) * expert_code_bytes,
            cudaMemcpyDeviceToDevice, cu_stream),
        "onecat_moe_mxfp4_qpn_prepack memcpy codes");
    if (st != ONECAT_OK) return st;

    st = onecat::detail::check_cuda(
        cudaMemcpyAsync(
            scales_u8 + static_cast<size_t>(e0) * expert_scale_bytes,
            scratch_scales, static_cast<size_t>(be) * expert_scale_bytes,
            cudaMemcpyDeviceToDevice, cu_stream),
        "onecat_moe_mxfp4_qpn_prepack memcpy scales");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, int32_t* out_perm, int32_t* out_gids,
    int32_t* out_goff, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = desc->num_experts;
  const int32_t hidden_size = desc->hidden_size;
  const int32_t top_k = desc->top_k;
  if (num_tokens <= 0) return ONECAT_OK;
  if (!desc->x_fp16 || !desc->w_fp16 || !desc->ws_scores_fp32 ||
      !desc->out_ids || !desc->out_weights || !out_perm || !out_gids ||
      !out_goff) {
    onecat::detail::set_last_error(
        "onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto* xh = static_cast<const half*>(desc->x_fp16);
  const auto* wh = static_cast<const half*>(desc->w_fp16);
  if (num_tokens > 48 || hidden_size != 5120 ||
      !((num_experts == 384 && top_k == 6) ||
        (num_experts == 128 && top_k == 3)) ||
      ((reinterpret_cast<uintptr_t>(xh) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(wh) & 15u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_router_gemv_topk_plan_sqrtsoftplus_fp32");
  }
  return onecat::sm70::moe_detail::launch_v41_router_sk5_impl(
      xh, wh, desc->bias_fp32, desc->ws_scores_fp32, desc->out_ids,
      desc->out_weights, out_perm, out_gids, out_goff, num_tokens, num_experts,
      top_k, desc->routed_scaling_factor, desc->norm_topk_prob,
      onecat::detail::unwrap_stream(stream));
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    const int32_t* pre_perm, const int32_t* pre_gids, const int32_t* pre_goff,
    float* w2_part_out_fp32, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int M = desc->num_tokens;
  const int E = desc->num_experts;
  const int top_k = desc->top_k;
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  if (M <= 0) return ONECAT_OK;
  const int S = M * top_k;
  const bool direct_out =
      (w2_part_out_fp32 == nullptr && desc->output_fp32 != nullptr);
  const int max_m = direct_out ? 48 : 24;
  const int max_s = direct_out ? 288 : 144;
  if (M > max_m || S <= 0 || S > max_s || H != 5120 ||
      (I != 288 && I != 576) || E <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32: unsupported M/S/H/I");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!desc->hidden_states || !desc->w13_qcodes || !desc->w13_qscales ||
      !desc->w13_gscales || !desc->w2_qcodes || !desc->w2_qscales ||
      !desc->w2_gscales || !desc->expert_weights || !desc->workspace ||
      !pre_perm || !pre_gids || !pre_goff || (!direct_out && !w2_part_out_fp32)) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t act_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  if (desc->workspace_bytes < act_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32: workspace too small");
    return ONECAT_ERR_OOM;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_mxfp4_qpn_forward_sg4_planned_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13c = static_cast<const uint8_t*>(desc->w13_qcodes);
  const auto* w13s = static_cast<const uint8_t*>(desc->w13_qscales);
  const auto* w2c = static_cast<const uint8_t*>(desc->w2_qcodes);
  const auto* w2s = static_cast<const uint8_t*>(desc->w2_qscales);
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* act_slots = reinterpret_cast<half*>(ws);
  const int ngroups_max = std::min(S, E);

  const size_t w13_part_bytes =
      align_up_size(static_cast<size_t>(5) * S * 2 * I * sizeof(float), 256u);
  OnecatStatus st = ONECAT_OK;
  if (M <= 48 && S <= 288 &&
      desc->workspace_bytes >= act_bytes + w13_part_bytes) {
    auto* part_gu = reinterpret_cast<float*>(ws + act_bytes);
    const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(ngroups_max), 5u);
    moe_qpn_w13_ks_zb32_kernel<5120, 5><<<grid_w13, 128, 0, cu_stream>>>(
        w13c, w13s, desc->w13_gscales, hidden, part_gu, pre_perm, pre_gids,
        pre_goff, I, S, top_k);
    st = check_kernel_launch("moe_qpn_w13_ks_zb32_kernel(planned)");
    if (st != ONECAT_OK) return st;
    const dim3 grid_red(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(S));
    moe_qpn_w13_ks_swiglu_reduce_kernel<5><<<grid_red, 32, 0, cu_stream>>>(
        part_gu, desc->expert_weights, act_slots, I, S, desc->swiglu_limit);
    st = check_kernel_launch("moe_qpn_w13_ks_swiglu_reduce_kernel(planned)");
    if (st != ONECAT_OK) return st;
  } else if (M <= 16) {
    const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(ngroups_max));
    moe_qpn_w13_zb_swiglu_kernel<5120, 4><<<grid_w13, 256, 0, cu_stream>>>(
        w13c, w13s, desc->w13_gscales, hidden, desc->expert_weights, act_slots,
        pre_perm, pre_gids, pre_goff, I, top_k, desc->swiglu_limit);
    st = check_kernel_launch("moe_qpn_w13_zb_swiglu_kernel<4>(planned)");
    if (st != ONECAT_OK) return st;
  } else {
    const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(ngroups_max));
    moe_qpn_w13_zb_swiglu_kernel<5120, 2><<<grid_w13, 128, 0, cu_stream>>>(
        w13c, w13s, desc->w13_gscales, hidden, desc->expert_weights, act_slots,
        pre_perm, pre_gids, pre_goff, I, top_k, desc->swiglu_limit);
    st = check_kernel_launch("moe_qpn_w13_zb_swiglu_kernel<2>(planned)");
    if (st != ONECAT_OK) return st;
  }

  auto launch_w2 = [&]<int KD>() -> OnecatStatus {
    if (direct_out) {
      if (desc->shared_done_event != nullptr) {
        OnecatStatus wst =
            onecat_stream_wait_event(stream, desc->shared_done_event);
        if (wst != ONECAT_OK) return wst;
      }
      const auto* shared_fp16 = static_cast<const half*>(desc->shared_out_fp16);
      const unsigned w2_blocks = static_cast<unsigned>(H >> 5);
      if (M <= 8 && S <= 64) {
        moe_qpn_w2_route_zb_kernel<KD, 12, 8, 64>
            <<<w2_blocks, 384, 0, cu_stream>>>(
                w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
                pre_goff, shared_fp16, desc->output_fp32, H, top_k, ngroups_max,
                M);
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<12,8,64>(planned)");
      }
      if (M <= 12 && S <= 96) {
        moe_qpn_w2_route_zb_kernel<KD, 12, 16, 96>
            <<<w2_blocks, 384, 0, cu_stream>>>(
                w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
                pre_goff, shared_fp16, desc->output_fp32, H, top_k, ngroups_max,
                M);
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<12,16,96>(planned)");
      }
      if (M <= 16 && S <= 96) {
        moe_qpn_w2_route_zb_kernel<KD, 16, 16, 96>
            <<<w2_blocks, 512, 0, cu_stream>>>(
                w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
                pre_goff, shared_fp16, desc->output_fp32, H, top_k, ngroups_max,
                M);
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<16,16,96>(planned)");
      }
      if (M <= 32 && S <= 192) {
        moe_qpn_w2_route_zb_kernel<KD, 16, 32, 192>
            <<<w2_blocks, 512, 0, cu_stream>>>(
                w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
                pre_goff, shared_fp16, desc->output_fp32, H, top_k, ngroups_max,
                M);
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<16,32,192>(planned)");
      }
      moe_qpn_w2_route_zb_kernel<KD, 16, 64, 384>
          <<<w2_blocks, 512, 0, cu_stream>>>(
              w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
              pre_goff, shared_fp16, desc->output_fp32, H, top_k, ngroups_max,
              M);
      return check_kernel_launch("moe_qpn_w2_route_zb_kernel<16,64,384>(planned)");
    }

    const dim3 grid_w2(static_cast<unsigned>(H >> 5), 4u);
    if (M <= 8 && S <= 64) {
      moe_qpn_w2_sg_w3_lowreg_kernel<KD, 4, 8, 64>
          <<<grid_w2, 96, 0, cu_stream>>>(
              w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
              pre_goff, w2_part_out_fp32, H, top_k, ngroups_max, M);
      return check_kernel_launch("moe_qpn_w2_sg_w3_lowreg_kernel<4,8,64>(planned)");
    }
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    const uint32_t dbit =
        (cur_dev >= 0 && cur_dev < 32) ? (1u << cur_dev) : 0u;
    if (M <= 16 && S <= 96) {
      static std::atomic<uint32_t> w2p_m16_carve{0u};
      if (dbit == 0u ||
          (w2p_m16_carve.load(std::memory_order_relaxed) & dbit) == 0u) {
        (void)cudaFuncSetAttribute(
            moe_qpn_w2_sg_w3_lowreg_kernel<KD, 4, 16, 96>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (dbit != 0u) w2p_m16_carve.fetch_or(dbit, std::memory_order_relaxed);
      }
      moe_qpn_w2_sg_w3_lowreg_kernel<KD, 4, 16, 96>
          <<<grid_w2, 96, 0, cu_stream>>>(
              w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
              pre_goff, w2_part_out_fp32, H, top_k, ngroups_max, M);
      return check_kernel_launch("moe_qpn_w2_sg_w3_lowreg_kernel<4,16,96>(planned)");
    }
    static std::atomic<uint32_t> w2p_m24_carve{0u};
    if (dbit == 0u ||
        (w2p_m24_carve.load(std::memory_order_relaxed) & dbit) == 0u) {
      (void)cudaFuncSetAttribute(
          moe_qpn_w2_sg_w3_lowreg_kernel<KD, 4, 24, 144>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      if (dbit != 0u) w2p_m24_carve.fetch_or(dbit, std::memory_order_relaxed);
    }
    moe_qpn_w2_sg_w3_lowreg_kernel<KD, 4, 24, 144>
        <<<grid_w2, 96, 0, cu_stream>>>(
            w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids, pre_goff,
            w2_part_out_fp32, H, top_k, ngroups_max, M);
    return check_kernel_launch("moe_qpn_w2_sg_w3_lowreg_kernel<4,24,144>(planned)");
  };
  return (I == 288) ? launch_w2.template operator()<288>()
                    : launch_w2.template operator()<576>();
}

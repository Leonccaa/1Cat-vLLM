// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Wave-10b Mega-Fused SM70 MoE Kernels (M <= 8, H = 5120):
//   1. Balanced Shared_GU(SK=2, 72 CTAs) + Router_HMMA(SK=5, 240 CTAs) = 312 CTAs
//      (NO grid barrier, <= 61 regs, 0 stack) + 10-CTA Fused TopK_Plan(CTA 0) &
//      Shared_SwiGLU_Reduce(CTAs 1..9) -> zero shared_stream / zero events!
//   2. Pure MXFP4 W13 Split-K=4 ZB32 + 4-Split SwiGLU Reduce (80 regs, 0 stack,
//      2.70 waves vs 3.375 waves at KS=5 -> -1.1 us/L L2-cold!).
//   3. W2 SG=4 (and direct_out W2 Route-ZB) with inline 4-way split FP8-QPN8
//      shared_down folded directly into FP32 accumulators (80 regs, 0 stack,
//      640 resident CTAs, only +2.7 us/L total -> eliminates shared_down launch
//      and d_shared_out_fp16 HBM write/read across all 43 MoE layers!).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_weight_loaders.cuh"
#include "moe_fused_common.cuh"

#include <algorithm>
#include <atomic>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
using onecat::sm70::silu_f32;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;
namespace wload = onecat::sm70::wload;

__device__ __forceinline__ int mf_fast_div_tok(int slot, int topk) {
  if (topk == 6) return slot / 6;
  if (topk == 3) return slot / 3;
  return slot / topk;
}

__device__ __forceinline__ uint32_t mf_pack_h2(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mf_acc_fma_scale(MmaAcc8& dst,
                                                 const MmaAcc8& src, float sc) {
  dst.v0 = fmaf(src.v0, sc, dst.v0);
  dst.v1 = fmaf(src.v1, sc, dst.v1);
  dst.v2 = fmaf(src.v2, sc, dst.v2);
  dst.v3 = fmaf(src.v3, sc, dst.v3);
  dst.v4 = fmaf(src.v4, sc, dst.v4);
  dst.v5 = fmaf(src.v5, sc, dst.v5);
  dst.v6 = fmaf(src.v6, sc, dst.v6);
  dst.v7 = fmaf(src.v7, sc, dst.v7);
}

__device__ __forceinline__ MmaAcc8 mf_fp8_qpn8_m8_kslice(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a_ptr, int g_begin, int g_end, int groups_per_kb) {
  MmaAcc8 total;
  total.zero();
  if (g_begin >= g_end) return total;
  MmaAcc8 blk;
  blk.zero();

  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;

  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;

#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) {
      next_q = __ldcs(code_ptr);
      code_ptr += 32;
    }
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a_ptr + 8));
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    blk.mma(a01.x, a01.y, mf_pack_h2(w0), mf_pack_h2(w1));
    blk.mma(a01.z, a01.w, mf_pack_h2(w2), mf_pack_h2(w3));
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    blk.mma(a23.x, a23.y, mf_pack_h2(w0), mf_pack_h2(w1));
    blk.mma(a23.z, a23.w, mf_pack_h2(w2), mf_pack_h2(w3));
    a_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;

    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      mf_acc_fma_scale(total, blk, sc);
      blk.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }
  return total;
}

__device__ __forceinline__ void mf_fp8_qpn8_m16_kslice(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a0_ptr, const half* __restrict__ a1_ptr,
    int g_begin, int g_end, int groups_per_kb, MmaAcc8& t0, MmaAcc8& t1) {
  t0.zero();
  t1.zero();
  if (g_begin >= g_end) return;
  MmaAcc8 b0, b1;
  b0.zero();
  b1.zero();
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;
  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;
#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) {
      next_q = __ldcs(code_ptr);
      code_ptr += 32;
    }
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    const uint32_t u0 = mf_pack_h2(w0), u1 = mf_pack_h2(w1),
                   u2 = mf_pack_h2(w2), u3 = mf_pack_h2(w3);
    const uint4 a00 = __ldg(reinterpret_cast<const uint4*>(a0_ptr));
    const uint4 a10 = __ldg(reinterpret_cast<const uint4*>(a1_ptr));
    b0.mma(a00.x, a00.y, u0, u1);
    b0.mma(a00.z, a00.w, u2, u3);
    b1.mma(a10.x, a10.y, u0, u1);
    b1.mma(a10.z, a10.w, u2, u3);
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    const uint32_t v0 = mf_pack_h2(w0), v1 = mf_pack_h2(w1),
                   v2 = mf_pack_h2(w2), v3 = mf_pack_h2(w3);
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a0_ptr + 8));
    const uint4 a11 = __ldg(reinterpret_cast<const uint4*>(a1_ptr + 8));
    b0.mma(a01.x, a01.y, v0, v1);
    b0.mma(a01.z, a01.w, v2, v3);
    b1.mma(a11.x, a11.y, v0, v1);
    b1.mma(a11.z, a11.w, v2, v3);
    a0_ptr += 16;
    a1_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;
    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      mf_acc_fma_scale(t0, b0, sc);
      mf_acc_fma_scale(t1, b1, sc);
      b0.zero();
      b1.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }
}

// ============================================================================
// 1. Balanced 32-Col Coalesced Shared_GU(SK=2/4) + Router_HMMA(SK=5)
//    Zero grid barrier, <= 56 regs, 0 stack, 8.4 KiB SMEM (4 CTAs/SM).
// ============================================================================
template <int E, int SK_R, int SH_SK>
__global__ __launch_bounds__(256, 4) void v41_fused_shgu_router_hmma_m8_kernel(
    const half* __restrict__ x_fp16,
    const void* __restrict__ sh_gu_codes,
    const float* __restrict__ sh_gu_scales,
    float* __restrict__ ws_sh_part_fp32,
    const half* __restrict__ router_w_fp16,
    float* __restrict__ ws_rt_part_fp32, int32_t num_tokens,
    int32_t shared_inter, int32_t block_n, int32_t block_k) {
  static_assert((E == 384 || E == 128) && SK_R == 5 &&
                (SH_SK == 2 || SH_SK == 4));
  constexpr int H = 5120;
  constexpr int kRouterSteps = 20 / SK_R;      // 4
  constexpr int kRouterCtas = (E / 8) * SK_R;  // 240 (E=384) or 80 (E=128)
  constexpr int kGrpsPerShSk = 320 / SH_SK;    // 160 or 80
  constexpr int kGrpsPerW = kGrpsPerShSk / 8;  // 20 or 10

  __shared__ union {
    float p[8][256];                   // 8,192 B
    struct {
      __align__(16) half w[2][8][264]; // 8,448 B
    } rt_w;
    float rt_red[8][8][9];             // 2,304 B
  } s_mem;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles = (2 * shared_inter) >> 5;
  const int n_gu_ctas = n_tiles * SH_SK;

  if (cta < n_gu_ctas) {
    const int tile = cta % n_tiles;
    const int ssk = cta / n_tiles;
    const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int safe_row = (local_row < num_tokens) ? local_row : 0;

    const int g_begin = ssk * kGrpsPerShSk + warp * kGrpsPerW;
    const int groups_per_kb = block_k >> 4;
    const int num_kb = ceil_div(H, block_k);
    const int nb = (block_n == 32) ? tile : ((tile * 32) / block_n);

    const uint4* const code_ptr =
        reinterpret_cast<const uint4*>(sh_gu_codes) +
        (static_cast<size_t>(tile) * 320 + g_begin) * 32u + lane;
    const float* const scale_row =
        sh_gu_scales + static_cast<size_t>(nb) * num_kb;
    const half* const a_ptr = x_fp16 + static_cast<size_t>(safe_row) * H +
                              static_cast<size_t>(g_begin) * 16;

    MmaAcc8 total = mf_fp8_qpn8_m8_kslice(
        code_ptr, scale_row, a_ptr, g_begin, g_begin + kGrpsPerW,
        groups_per_kb);
    total.store_smem_tile<32>(s_mem.p[warp], 0, lane);
    __syncthreads();

    const int row = tid >> 5;
    if (row < num_tokens) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += s_mem.p[w][tid];
      }
      ws_sh_part_fp32[((static_cast<size_t>(ssk) * num_tokens + row) * 2) *
                          shared_inter +
                      tile * 32 + (tid & 31)] = sum;
    }
  } else if (cta < n_gu_ctas + kRouterCtas) {
    const int r_cta = cta - n_gu_ctas;
    const int e_blk = r_cta % (E / 8);
    const int sk = r_cta / (E / 8);
    const int e0 = e_blk * 8;
    const int k_start = sk * (kRouterSteps * 256);

    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int safe_tok = (r < num_tokens) ? r : 0;
    const int w_ld_row = tid >> 5;
    const int w_ld_c8 = (tid & 31) * 8;
    const int k_sub = warp * 32 + qp * 8;
    const half* const x_row = x_fp16 + static_cast<size_t>(safe_tok) * H;
    const half* const w_row =
        router_w_fp16 + static_cast<size_t>(e0 + w_ld_row) * H + w_ld_c8;

    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    *reinterpret_cast<uint4*>(&s_mem.rt_w.w[0][w_ld_row][w_ld_c8]) =
        __ldcs(reinterpret_cast<const uint4*>(w_row + k_start));
    __syncthreads();
    int buf = 0;

#pragma unroll 1
    for (int step = 0; step < kRouterSteps; ++step) {
      const int k_base = k_start + step * 256;
      uint4 next_w{};
      if (step + 1 < kRouterSteps) {
        next_w = __ldcs(reinterpret_cast<const uint4*>(w_row + k_base + 256));
      }
      const uint4 b01 =
          *reinterpret_cast<const uint4*>(&s_mem.rt_w.w[buf][r][k_sub]);
      const uint4 a01 =
          __ldg(reinterpret_cast<const uint4*>(x_row + k_base + k_sub));
      ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, b01.x, b01.y);
      ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, b01.z, b01.w);
      if (step + 1 < kRouterSteps) {
        *reinterpret_cast<uint4*>(&s_mem.rt_w.w[buf ^ 1][w_ld_row][w_ld_c8]) =
            next_w;
        __syncthreads();
        buf ^= 1;
      }
    }
    __syncthreads();

    const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int out_col = (((lane >> 1) & 1) << 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = c[i];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      if (qp == 0) {
        const int r_loc = out_row | (i & 2);
        const int c_loc = out_col | (i & 1) | ((i >> 2) << 2);
        s_mem.rt_red[warp][r_loc][c_loc] = v;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int r_loc = tid >> 3;
      const int c_loc = tid & 7;
      if (r_loc < num_tokens) {
        const float sum =
            ((s_mem.rt_red[0][r_loc][c_loc] + s_mem.rt_red[1][r_loc][c_loc]) +
             (s_mem.rt_red[2][r_loc][c_loc] + s_mem.rt_red[3][r_loc][c_loc])) +
            ((s_mem.rt_red[4][r_loc][c_loc] + s_mem.rt_red[5][r_loc][c_loc]) +
             (s_mem.rt_red[6][r_loc][c_loc] + s_mem.rt_red[7][r_loc][c_loc]));
        ws_rt_part_fp32[(static_cast<size_t>(r_loc) * SK_R + sk) * E + e0 +
                        c_loc] = sum;
      }
    }
  }
}

// ============================================================================
// 2. Register-Only TopK + RoutePlan (CTA 0) & Shared_GU Reduce (CTAs 1..N)
//    784 B SMEM (drops 24.6 KiB s_raw/s_sel), <= 46 regs, 0 bytes stack!
// ============================================================================
template <int E, int K, int SH_SK>
__global__ __launch_bounds__(256, 4) void v41_fused_topk_plan_sh_swiglu_m8_kernel(
    const float* __restrict__ ws_rt_part, const float* __restrict__ bias_fp32,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ out_perm, int32_t* __restrict__ out_gids,
    int32_t* __restrict__ out_goff, const float* __restrict__ ws_sh_part,
    half* __restrict__ sh_mid_fp16, int32_t num_tokens, int32_t shared_inter,
    float swiglu_limit, float routed_scaling_factor, bool norm_topk_prob) {
  static_assert((E == 384 && K == 6) || (E == 128 && K == 3));
  static_assert(SH_SK == 2 || SH_SK == 4);
  constexpr int kElems = E / 32;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (cta > 0) {
    const int tile = cta - 1;
    const int row = warp;
    const int col = tile * 32 + lane;
    if (row >= num_tokens || col >= shared_inter) return;
    const size_t step = static_cast<size_t>(num_tokens) * 2 * shared_inter;
    const size_t off_g = static_cast<size_t>(row) * 2 * shared_inter + col;
    const size_t off_u = off_g + shared_inter;
    float sg = 0.0f;
    float su = 0.0f;
#pragma unroll
    for (int s = 0; s < SH_SK; ++s) {
      sg += __ldg(ws_sh_part + off_g + static_cast<size_t>(s) * step);
      su += __ldg(ws_sh_part + off_u + static_cast<size_t>(s) * step);
    }
    float gate = __half2float(__float2half_rn(sg));
    float up = __half2float(__float2half_rn(su));
    apply_swiglu_limit(gate, up, swiglu_limit);
    sh_mid_fp16[static_cast<size_t>(row) * shared_inter + col] =
        __float2half_rn(silu_f32(gate) * up);
    return;
  }

  __shared__ int32_t s_ids[64];
  __shared__ int32_t s_gid_idx[64];
  __shared__ int32_t s_goff_head[64];
  __shared__ int32_t s_w0_heads;
  __shared__ int32_t s_w0_cnt;
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  if (warp < num_tokens) {
    float r_raw[kElems];
    float r_sel[kElems];
    const float* const tp = ws_rt_part + static_cast<size_t>(warp) * 5 * E;
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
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

    float top_w = 0.0f;
    float sum_w = 0.0f;
    int32_t top_i = 0;
    for (int kk = 0; kk < K; ++kk) {
      float bv = -INFINITY;
      float br = 0.0f;
      int32_t bi = E;
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        const int32_t e = j * 32 + lane;
        const float v = r_sel[j];
        if (v > bv || (v == bv && e < bi)) {
          bv = v;
          bi = e;
          br = r_raw[j];
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const float orw = __shfl_xor_sync(0xFFFFFFFFu, br, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
          br = orw;
        }
      }
      const int32_t safe_id = (bi >= 0 && bi < E) ? bi : 0;
      const float safe_raw =
          (bi >= 0 && bi < E) ? br : __shfl_sync(0xFFFFFFFFu, r_raw[0], 0);
      sum_w += safe_raw;
      if (lane == kk) {
        top_w = safe_raw;
        top_i = safe_id;
      }
      if ((safe_id & 31) == lane) {
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
          if (j * 32 + lane == safe_id) r_sel[j] = -INFINITY;
        }
      }
    }

    if (lane < K) {
      const float scale = (norm_topk_prob && sum_w > 0.0f)
                              ? (routed_scaling_factor / (sum_w + 1e-20f))
                              : routed_scaling_factor;
      const size_t out_off = static_cast<size_t>(warp) * K + lane;
      out_ids[out_off] = top_i;
      s_ids[out_off] = top_i;
      out_weights[out_off] = top_w * scale;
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
    s_gid_idx[tid] = h_base + h_inc - head_val;
    s_goff_head[tid] = c_base + c_inc - cnt_val;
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

// ============================================================================
// 3. Pure MXFP4 W13 Split-K=4 ZB32 + 4-Split SwiGLU Reduce (M <= 8, K=5120)
//    2.70 waves (70%-full tail wave vs 37.5% for KS=5), 80 regs, 0 stack!
// ============================================================================
__global__ __launch_bounds__(128, 6) void moe_qpn_w13_ks4_zb32_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    float* __restrict__ part_gu, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff, int I,
    int S, int topk) {
  constexpr int K = 5120;
  constexpr int G = K >> 4;   // 320
  constexpr int SG = G >> 1;  // 160
  constexpr int G_KS = 80;    // 320 / 4
  constexpr int G_W = 40;     // 80 / 2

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
  const int proj = warp >> 1;
  const int lw = warp & 1;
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
    const int safe_tok = (my_slot >= 0) ? mf_fast_div_tok(my_slot, topk) : 0;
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
        ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, mf_pack_h2(b0), mf_pack_h2(b1));
        ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, mf_pack_h2(b2), mf_pack_h2(b3));
        ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y, mf_pack_h2(b4), mf_pack_h2(b5));
        ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w, mf_pack_h2(b6), mf_pack_h2(b7));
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

__global__ __launch_bounds__(32, 16) void moe_qpn_w13_ks4_swiglu_reduce_kernel(
    const float* __restrict__ part_gu, const float* __restrict__ probs,
    half* __restrict__ act_slots, int I, int S, float swiglu_limit) {
  const int slot = static_cast<int>(blockIdx.y);
  const int col =
      static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  if (slot >= S || col >= I) return;

  const size_t step = static_cast<size_t>(S) * 2 * I;
  const size_t off_g = static_cast<size_t>(slot) * 2 * I + col;
  const size_t off_u = off_g + I;
  const float gsum =
      (__ldg(part_gu + off_g) + __ldg(part_gu + off_g + step)) +
      (__ldg(part_gu + off_g + 2 * step) + __ldg(part_gu + off_g + 3 * step));
  const float usum =
      (__ldg(part_gu + off_u) + __ldg(part_gu + off_u + step)) +
      (__ldg(part_gu + off_u + 2 * step) + __ldg(part_gu + off_u + 3 * step));
  float gate = __half2float(__float2half_rn(gsum));
  float up = __half2float(__float2half_rn(usum));
  if (swiglu_limit > 0.0f) {
    gate = fminf(gate, swiglu_limit);
    up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
  }
  const float val = (gate / (1.0f + __expf(-gate))) * up * __ldg(probs + slot);
  act_slots[static_cast<size_t>(slot) * I + col] = __float2half_rn(val);
}

// Single-pass fused MXFP4 W13 KS=1 + SwiGLU:
//   - 4-warp (128 thr, 8 CTAs/SM = 640 resident CTAs, 4 KiB SMEM, 2-deep
//     prefetch): eliminates 1.46-wave tail penalty on TP4 I=576 (18 tiles/exp).
//   - 8-warp (256 thr, 4 CTAs/SM = 320 resident CTAs, 2-deep prefetch): TP8 I=288.
template <int NW>
__global__ __launch_bounds__(NW * 32, (NW == 4) ? 8 : 4) void moe_qpn_w13_ks1_m8_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    const float* __restrict__ probs, half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int I, int topk, float swiglu_limit) {
  static_assert(NW == 4 || NW == 8);
  constexpr int K = 5120;
  constexpr int G = K >> 4;       // 320
  constexpr int SG = G >> 1;      // 160
  constexpr int WP = NW >> 1;     // 2 (NW=4) or 4 (NW=8) warps/proj
  constexpr int G_W = G / WP;     // 160 or 80

  __shared__ float cs[2][WP][8 * 32];  // 4,096 B (NW=4) or 8,192 B (NW=8)
  __shared__ int32_t slots[8];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;

  const int e = gids[grp];
  const int N = 2 * I;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int proj = (NW == 4) ? (warp >> 1) : (warp >> 2);
  const int lw = warp & (WP - 1);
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
    if (tid < rows) {
      slots[tid] = __ldg(perm + beg + base + tid);
    }
    const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
    const int safe_tok = (my_slot >= 0) ? mf_fast_div_tok(my_slot, topk) : 0;
    const half* const xr = x + static_cast<size_t>(safe_tok) * K;

    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint2 q0_n = __ldcs(cb + static_cast<size_t>(g0) * 32);
    uint2 q1_n = __ldcs(cb + static_cast<size_t>(g0 + 1) * 32);
    uint8_t sc_n = __ldcs(sb + static_cast<size_t>(g0 >> 1) * 32);

#pragma unroll 1
    for (int g = g0; g < gend; g += 2) {
      const uint2 q0 = q0_n;
      const uint2 q1 = q1_n;
      const uint8_t sc = sc_n;
      if (g + 2 < gend) {
        q0_n = __ldcs(cb + static_cast<size_t>(g + 2) * 32);
        q1_n = __ldcs(cb + static_cast<size_t>(g + 3) * 32);
        sc_n = __ldcs(sb + static_cast<size_t>((g >> 1) + 1) * 32);
      }
      const half2 sc2 = qpn_e8m0_to_half2(sc);
      half2 b0, b1, b2, b3, b4, b5, b6, b7;
      {
        const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
        const uint4 a23 =
            __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
        qpn_dequant8_tm(q0.x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q0.y, sc2, b4, b5, b6, b7);
        ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, mf_pack_h2(b0), mf_pack_h2(b1));
        ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, mf_pack_h2(b2), mf_pack_h2(b3));
        ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y, mf_pack_h2(b4), mf_pack_h2(b5));
        ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w, mf_pack_h2(b6), mf_pack_h2(b7));
      }
      {
        const uint4 a01 =
            __ldg(reinterpret_cast<const uint4*>(xr + (g + 1) * 16));
        const uint4 a23 =
            __ldg(reinterpret_cast<const uint4*>(xr + (g + 1) * 16 + 8));
        qpn_dequant8_tm(q1.x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q1.y, sc2, b4, b5, b6, b7);
        ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, mf_pack_h2(b0), mf_pack_h2(b1));
        ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, mf_pack_h2(b2), mf_pack_h2(b3));
        ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y, mf_pack_h2(b4), mf_pack_h2(b5));
        ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w, mf_pack_h2(b6), mf_pack_h2(b7));
      }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[proj][lw][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();

    for (int t = tid; t < rows * 32; t += NW * 32) {
      const int row = t >> 5;
      const int col = t & 31;
      const int slot = slots[row];
      float gsum = cs[0][0][t] + cs[0][1][t];
      float usum = cs[1][0][t] + cs[1][1][t];
      if constexpr (WP == 4) {
        gsum += cs[0][2][t] + cs[0][3][t];
        usum += cs[1][2][t] + cs[1][3][t];
      }
      float gate = __half2float(__float2half_rn(gsum * ep_sc));
      float up = __half2float(__float2half_rn(usum * ep_sc));
      apply_swiglu_limit(gate, up, swiglu_limit);
      const float val =
          (gate / (1.0f + __expf(-gate))) * up * __ldg(probs + slot);
      act_slots[static_cast<size_t>(slot) * I +
                static_cast<int>(blockIdx.x) * 32 + col] = __float2half_rn(val);
    }
  }
}

// ============================================================================
// 4. W2 SG=4 (640 CTAs = 8/SM) with 4-Way Split Inline FP8-QPN8 Shared Down
//    K=288: sg=0..2 4 grps (2w), sg=3 6 grps (3w).
//    K=576: sg=0..2 8 grps (2w), sg=3 12 grps (3w). 80 regs, 0B stack!
// ============================================================================
template <int K, int SG, int MAX_M, int MAX_S>
__global__ __launch_bounds__(96, 8) void moe_qpn_w2_sg_w3_lowreg_shdn_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const void* __restrict__ sh_dn_codes,
    const float* __restrict__ sh_dn_scales, const half* __restrict__ sh_mid_fp16,
    float* __restrict__ w2_part, int N, int topk, int ngroups_max, int tokens,
    int block_n, int block_k) {
  static_assert(SG == 4 && (K == 288 || K == 576));
  constexpr int W2SK = 3;
  constexpr int G = K >> 4;        // 18 or 36
  constexpr int GW = G / W2SK;     // 6  or 12
  constexpr int SG_K = G >> 1;     // 9  or 18
  constexpr int kShPerW = K / 144; // 2  or 4 (block_k=32 aligned!)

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

  // 4-way split FP8-QPN8 shared_down across sg = 0..3 into initial FP32 acc.
  if (sh_dn_codes != nullptr) {
    const int sh_g_base = sg * (2 * kShPerW);
    const int sh_warps = (sg == 3) ? 3 : 2;
    if (warp < sh_warps) {
      const int sh_gb = sh_g_base + warp * kShPerW;
      const int groups_per_kb = block_k >> 4;
      const int num_kb = ceil_div(K, block_k);
      const int nb = (block_n == 32) ? tile : ((tile * 32) / block_n);
      const uint4* const cp =
          reinterpret_cast<const uint4*>(sh_dn_codes) +
          (static_cast<size_t>(tile) * G + sh_gb) * 32u + lane;
      const float* const sr = sh_dn_scales + static_cast<size_t>(nb) * num_kb;
      auto store_sh = [&](int m0, int m_rem, const MmaAcc8& sh_tot) {
        if (row0 < m_rem) {
          float* const d0 = &acc[warp][m0 + row0][col0];
          d0[0] = sh_tot.v0; d0[1] = sh_tot.v1; d0[4] = sh_tot.v4; d0[5] = sh_tot.v5;
        }
        if (row2 < m_rem) {
          float* const d2 = &acc[warp][m0 + row2][col0];
          d2[0] = sh_tot.v2; d2[1] = sh_tot.v3; d2[4] = sh_tot.v6; d2[5] = sh_tot.v7;
        }
      };
      if constexpr (MAX_M > 8) {
        if (tokens > 8) {
          const int sr0 = (r < 8) ? r : 0;
          const int sr1 = (r < tokens - 8) ? (8 + r) : 0;
          MmaAcc8 t0, t1;
          mf_fp8_qpn8_m16_kslice(
              cp, sr, sh_mid_fp16 + static_cast<size_t>(sr0) * K + sh_gb * 16,
              sh_mid_fp16 + static_cast<size_t>(sr1) * K + sh_gb * 16, sh_gb,
              sh_gb + kShPerW, groups_per_kb, t0, t1);
          store_sh(0, 8, t0);
          store_sh(8, tokens - 8, t1);
        } else {
          const int safe_row = (r < tokens) ? r : 0;
          MmaAcc8 sh_tot = mf_fp8_qpn8_m8_kslice(
              cp, sr, sh_mid_fp16 + static_cast<size_t>(safe_row) * K + sh_gb * 16,
              sh_gb, sh_gb + kShPerW, groups_per_kb);
          store_sh(0, tokens, sh_tot);
        }
      } else {
        const int safe_row = (r < tokens) ? r : 0;
        MmaAcc8 sh_tot = mf_fp8_qpn8_m8_kslice(
            cp, sr, sh_mid_fp16 + static_cast<size_t>(safe_row) * K + sh_gb * 16,
            sh_gb, sh_gb + kShPerW, groups_per_kb);
        store_sh(0, tokens, sh_tot);
      }
    }
  }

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
      const int my_tok = (my_slot >= 0) ? mf_fast_div_tok(my_slot, topk) : -1;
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
          ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, mf_pack_h2(b0), mf_pack_h2(b1));
          ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, mf_pack_h2(b2), mf_pack_h2(b3));
          ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y, mf_pack_h2(b4), mf_pack_h2(b5));
          ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w, mf_pack_h2(b6), mf_pack_h2(b7));
        }
        {
          const uint4 a01 =
              __ldg(reinterpret_cast<const uint4*>(xr + (g + 1) * 16));
          const uint4 a23 =
              __ldg(reinterpret_cast<const uint4*>(xr + (g + 1) * 16 + 8));
          qpn_dequant8_tm(q1.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q1.y, sc2, b4, b5, b6, b7);
          ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, mf_pack_h2(b0), mf_pack_h2(b1));
          ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, mf_pack_h2(b2), mf_pack_h2(b3));
          ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y, mf_pack_h2(b4), mf_pack_h2(b5));
          ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w, mf_pack_h2(b6), mf_pack_h2(b7));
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

// ============================================================================
// 5. Direct-Out W2 Route-ZB (L0, L13, L19) with Inline FP8-QPN8 Shared Down
//    Warps 0..8 compute shared_down in parallel (2 or 4 K16-grps/warp)!
// ============================================================================
template <int K, int MAX_M = 8, int MAX_S = 64>
__global__ __launch_bounds__(384, 2) void moe_qpn_w2_route_zb_shdn_m8_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const void* __restrict__ sh_dn_codes,
    const float* __restrict__ sh_dn_scales, const half* __restrict__ sh_mid_fp16,
    float* __restrict__ out_f32, int N, int topk, int ngroups_max, int tokens,
    int block_n, int block_k) {
  static_assert(K == 288 || K == 576);
  constexpr int NW = 12;
  constexpr int G = K >> 4;        // 18 or 36
  constexpr int SG = G >> 1;       // 9  or 18
  constexpr int kShPerW = K / 144; // 2  or 4

  __shared__ float acc[MAX_M][33];
  __shared__ int32_t sgoff[MAX_S + 1];
  __shared__ int32_t sgid[MAX_S];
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

  // 9-way parallel FP8-QPN8 shared_down across warps 0..8 (2 or 4 K16-grps/warp).
  if (sh_dn_codes != nullptr && warp < 9) {
    const int sh_gb = warp * kShPerW;
    const int groups_per_kb = block_k >> 4;
    const int num_kb = ceil_div(K, block_k);
    const int nb = (block_n == 32) ? tile : ((tile * 32) / block_n);
    const uint4* const cp =
        reinterpret_cast<const uint4*>(sh_dn_codes) +
        (static_cast<size_t>(tile) * G + sh_gb) * 32u + lane;
    const float* const sr = sh_dn_scales + static_cast<size_t>(nb) * num_kb;
    const int m_tiles = (tokens + 7) >> 3;
    for (int mb = 0; mb < m_tiles; ++mb) {
      const int m0 = mb * 8;
      const int m_rem = min(8, tokens - m0);
      const int safe_row = (r < m_rem) ? (m0 + r) : 0;
      MmaAcc8 sh_tot = mf_fp8_qpn8_m8_kslice(
          cp, sr, sh_mid_fp16 + static_cast<size_t>(safe_row) * K + sh_gb * 16,
          sh_gb, sh_gb + kShPerW, groups_per_kb);
      if (row0 < m_rem) {
        float* const d0 = &acc[m0 + row0][col0];
        atomicAdd(d0 + 0, sh_tot.v0);
        atomicAdd(d0 + 1, sh_tot.v1);
        atomicAdd(d0 + 4, sh_tot.v4);
        atomicAdd(d0 + 5, sh_tot.v5);
      }
      if (row2 < m_rem) {
        float* const d2 = &acc[m0 + row2][col0];
        atomicAdd(d2 + 0, sh_tot.v2);
        atomicAdd(d2 + 1, sh_tot.v3);
        atomicAdd(d2 + 4, sh_tot.v6);
        atomicAdd(d2 + 5, sh_tot.v7);
      }
    }
  }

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

    for (int base = 0; base < cnt; base += 8) {
      const int rows = min(8, cnt - base);
      const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
      const int my_tok = (my_slot >= 0) ? mf_fast_div_tok(my_slot, topk) : -1;
      const half* const xr =
          act_slots + static_cast<size_t>((my_slot >= 0) ? my_slot : 0) * K;
      float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
          const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(xr + k0));
          const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(xr + k0 + 8));
          qpn_dequant8_tm(q0.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q0.y, sc2, b4, b5, b6, b7);
          ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, mf_pack_h2(b0), mf_pack_h2(b1));
          ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, mf_pack_h2(b2), mf_pack_h2(b3));
          ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y, mf_pack_h2(b4), mf_pack_h2(b5));
          ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w, mf_pack_h2(b6), mf_pack_h2(b7));
        }
        {
          half2 b0, b1, b2, b3, b4, b5, b6, b7;
          const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(xr + k0 + 16));
          const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(xr + k0 + 24));
          qpn_dequant8_tm(q1.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q1.y, sc2, b4, b5, b6, b7);
          ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y, mf_pack_h2(b0), mf_pack_h2(b1));
          ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w, mf_pack_h2(b2), mf_pack_h2(b3));
          ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y, mf_pack_h2(b4), mf_pack_h2(b5));
          ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w, mf_pack_h2(b6), mf_pack_h2(b7));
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
  for (int i = tid; i < tokens * 32; i += NW * 32) {
    const int tok = i >> 5;
    const int col = i & 31;
    out_f32[static_cast<size_t>(tok) * N + tile * 32 + col] = acc[tok][col];
  }
}

}  // namespace

extern "C" OnecatStatus onecat_moe_shared_gu_router_plan_sqrtsp_m8(
    OnecatSession sess, const OnecatMoeRouterSqrtSpDesc* router_desc,
    const void* shared_gu_codes, const float* shared_gu_scales,
    void* shared_mid_fp16, float* ws_sh_part_fp32, size_t ws_sh_bytes,
    int32_t shared_inter, int32_t block_n, int32_t block_k, float swiglu_limit,
    int32_t* out_perm, int32_t* out_gids, int32_t* out_goff,
    OnecatStream stream) {
  if (router_desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_shared_gu_router_plan_sqrtsp_m8: null router_desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (router_desc->num_tokens <= 0) return ONECAT_OK;
  if (!router_desc->x_fp16 || !router_desc->w_fp16 ||
      !router_desc->ws_scores_fp32 || !router_desc->out_ids ||
      !router_desc->out_weights || !shared_gu_codes || !shared_gu_scales ||
      !shared_mid_fp16 || !ws_sh_part_fp32) {
    onecat::detail::set_last_error(
        "onecat_moe_shared_gu_router_plan_sqrtsp_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t m = router_desc->num_tokens;
  const int32_t e = router_desc->num_experts;
  const int32_t k = router_desc->top_k;
  const bool valid_router = (e == 384 && k == 6) || (e == 128 && k == 3);
  const size_t need_ws =
      2u * static_cast<size_t>(m) * 2u * static_cast<size_t>(shared_inter) *
      sizeof(float);
  if (m > 8 || router_desc->hidden_size != 5120 || !valid_router ||
      shared_inter <= 0 || (shared_inter & 31) != 0 || shared_inter > 1024 ||
      block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
      (block_k & 15) != 0 || (160 % (block_k >> 4)) != 0 ||
      ws_sh_bytes < need_ws) {
    onecat::detail::set_last_error(
        "onecat_moe_shared_gu_router_plan_sqrtsp_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_shared_gu_router_plan_sqrtsp_m8");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool use_sk4 =
      (ws_sh_bytes >= 2u * need_ws) && ((80 % (block_k >> 4)) == 0);
  const uint32_t sh_sk = use_sk4 ? 4u : 2u;
  const uint32_t n_gu_ctas = static_cast<uint32_t>((2 * shared_inter) >> 5) * sh_sk;
  const uint32_t n_rt_ctas = (e == 384) ? 240u : 80u;
  const uint32_t grid1 = n_gu_ctas + n_rt_ctas;
  const uint32_t grid2 = 1u + static_cast<uint32_t>(shared_inter >> 5);
  auto launch = [&]<int Ev, int Kv, int ShSk>() -> OnecatStatus {
    v41_fused_shgu_router_hmma_m8_kernel<Ev, 5, ShSk>
        <<<grid1, 256, 0, cu_stream>>>(
            static_cast<const half*>(router_desc->x_fp16), shared_gu_codes,
            shared_gu_scales, ws_sh_part_fp32,
            static_cast<const half*>(router_desc->w_fp16),
            router_desc->ws_scores_fp32, m, shared_inter, block_n, block_k);
    OnecatStatus st =
        check_kernel_launch("v41_fused_shgu_router_hmma_m8_kernel");
    if (st != ONECAT_OK) return st;
    v41_fused_topk_plan_sh_swiglu_m8_kernel<Ev, Kv, ShSk>
        <<<grid2, 256, 0, cu_stream>>>(
            router_desc->ws_scores_fp32, router_desc->bias_fp32,
            router_desc->out_ids, router_desc->out_weights, out_perm, out_gids,
            out_goff, ws_sh_part_fp32, static_cast<half*>(shared_mid_fp16), m,
            shared_inter, swiglu_limit, router_desc->routed_scaling_factor,
            router_desc->norm_topk_prob);
    return check_kernel_launch("v41_fused_topk_plan_sh_swiglu_m8_kernel");
  };
  if (e == 384) {
    return use_sk4 ? launch.template operator()<384, 6, 4>()
                   : launch.template operator()<384, 6, 2>();
  }
  return use_sk4 ? launch.template operator()<128, 3, 4>()
                 : launch.template operator()<128, 3, 2>();
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    const int32_t* pre_perm, const int32_t* pre_gids, const int32_t* pre_goff,
    const void* shared_dn_codes, const float* shared_dn_scales,
    const void* shared_mid_fp16, int32_t shared_block_n, int32_t shared_block_k,
    float* w2_part_out_fp32, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32: null desc");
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
  const int max_m = (I == 576) ? 16 : 8;
  const int max_s = (I == 576) ? 96 : 64;
  if (M > max_m || S <= 0 || S > max_s || H != 5120 ||
      (I != 288 && I != 576) || E <= 0 || shared_block_n <= 0 ||
      (shared_block_n & 31) != 0 ||
      (shared_block_k != 16 && shared_block_k != 32)) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!desc->hidden_states || !desc->w13_qcodes || !desc->w13_qscales ||
      !desc->w13_gscales || !desc->w2_qcodes || !desc->w2_qscales ||
      !desc->w2_gscales || !desc->expert_weights || !desc->workspace ||
      !pre_perm || !pre_gids || !pre_goff || !shared_dn_codes ||
      !shared_dn_scales || !shared_mid_fp16 ||
      (!direct_out && !w2_part_out_fp32)) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int ngroups_max = std::min(S, E);
  const bool use_ks1 = (S >= 24 && ngroups_max >= 24);
  const size_t act_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t w13_part_bytes =
      use_ks1 ? 0u
              : align_up_size(static_cast<size_t>(4) * S * 2 * I * sizeof(float),
                              256u);
  if (desc->workspace_bytes < act_bytes + w13_part_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32: workspace too small");
    return ONECAT_ERR_OOM;
  }
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_mxfp4_qpn_forward_sg4_fused_shared_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13c = static_cast<const uint8_t*>(desc->w13_qcodes);
  const auto* w13s = static_cast<const uint8_t*>(desc->w13_qscales);
  const auto* w2c = static_cast<const uint8_t*>(desc->w2_qcodes);
  const auto* w2s = static_cast<const uint8_t*>(desc->w2_qscales);
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* act_slots = reinterpret_cast<half*>(ws);
  auto* part_gu = reinterpret_cast<float*>(ws + act_bytes);

  if (use_ks1) {
    const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(ngroups_max));
    if (I == 576 && S <= 48) {
      moe_qpn_w13_ks1_m8_kernel<4><<<grid_w13, 128, 0, cu_stream>>>(
          w13c, w13s, desc->w13_gscales, hidden, desc->expert_weights,
          act_slots, pre_perm, pre_gids, pre_goff, I, top_k,
          desc->swiglu_limit);
      OnecatStatus st = check_kernel_launch("moe_qpn_w13_ks1_m8_kernel<4>");
      if (st != ONECAT_OK) return st;
    } else {
      moe_qpn_w13_ks1_m8_kernel<8><<<grid_w13, 256, 0, cu_stream>>>(
          w13c, w13s, desc->w13_gscales, hidden, desc->expert_weights,
          act_slots, pre_perm, pre_gids, pre_goff, I, top_k,
          desc->swiglu_limit);
      OnecatStatus st = check_kernel_launch("moe_qpn_w13_ks1_m8_kernel<8>");
      if (st != ONECAT_OK) return st;
    }
  } else {
    const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(ngroups_max), 4u);
    moe_qpn_w13_ks4_zb32_kernel<<<grid_w13, 128, 0, cu_stream>>>(
        w13c, w13s, desc->w13_gscales, hidden, part_gu, pre_perm, pre_gids,
        pre_goff, I, S, top_k);
    OnecatStatus st = check_kernel_launch("moe_qpn_w13_ks4_zb32_kernel");
    if (st != ONECAT_OK) return st;

    const dim3 grid_red(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(S));
    moe_qpn_w13_ks4_swiglu_reduce_kernel<<<grid_red, 32, 0, cu_stream>>>(
        part_gu, desc->expert_weights, act_slots, I, S, desc->swiglu_limit);
    st = check_kernel_launch("moe_qpn_w13_ks4_swiglu_reduce_kernel");
    if (st != ONECAT_OK) return st;
  }

  auto launch_w2 = [&]<int KD>() -> OnecatStatus {
    if (direct_out) {
      if (M <= 8 && S <= 64) {
        moe_qpn_w2_route_zb_shdn_m8_kernel<KD, 8, 64>
            <<<static_cast<unsigned>(H >> 5), 384, 0, cu_stream>>>(
                w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
                pre_goff, shared_dn_codes, shared_dn_scales,
                static_cast<const half*>(shared_mid_fp16), desc->output_fp32, H,
                top_k, ngroups_max, M, shared_block_n, shared_block_k);
        return check_kernel_launch("moe_qpn_w2_route_zb_shdn_m8_kernel<8,64>");
      }
      moe_qpn_w2_route_zb_shdn_m8_kernel<KD, 16, 96>
          <<<static_cast<unsigned>(H >> 5), 384, 0, cu_stream>>>(
              w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
              pre_goff, shared_dn_codes, shared_dn_scales,
              static_cast<const half*>(shared_mid_fp16), desc->output_fp32, H,
              top_k, ngroups_max, M, shared_block_n, shared_block_k);
      return check_kernel_launch("moe_qpn_w2_route_zb_shdn_m8_kernel<16,96>");
    }
    const dim3 grid_w2(static_cast<unsigned>(H >> 5), 4u);
    if (M <= 8 && S <= 64) {
      moe_qpn_w2_sg_w3_lowreg_shdn_kernel<KD, 4, 8, 64>
          <<<grid_w2, 96, 0, cu_stream>>>(
              w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids,
              pre_goff, shared_dn_codes, shared_dn_scales,
              static_cast<const half*>(shared_mid_fp16), w2_part_out_fp32, H,
              top_k, ngroups_max, M, shared_block_n, shared_block_k);
      return check_kernel_launch("moe_qpn_w2_sg_w3_lowreg_shdn_kernel<8,64>");
    }
    static std::atomic<uint32_t> shdn_m16_carve{0u};
    const uint32_t dbit =
        (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
    if (dbit == 0u ||
        (shdn_m16_carve.load(std::memory_order_relaxed) & dbit) == 0u) {
      (void)cudaFuncSetAttribute(
          moe_qpn_w2_sg_w3_lowreg_shdn_kernel<KD, 4, 16, 96>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      if (dbit != 0u) shdn_m16_carve.fetch_or(dbit, std::memory_order_relaxed);
    }
    moe_qpn_w2_sg_w3_lowreg_shdn_kernel<KD, 4, 16, 96>
        <<<grid_w2, 96, 0, cu_stream>>>(
            w2c, w2s, desc->w2_gscales, act_slots, pre_perm, pre_gids, pre_goff,
            shared_dn_codes, shared_dn_scales,
            static_cast<const half*>(shared_mid_fp16), w2_part_out_fp32, H,
            top_k, ngroups_max, M, shared_block_n, shared_block_k);
    return check_kernel_launch("moe_qpn_w2_sg_w3_lowreg_shdn_kernel<16,96>");
  };
  return (I == 288) ? launch_w2.template operator()<288>()
                    : launch_w2.template operator()<576>();
}

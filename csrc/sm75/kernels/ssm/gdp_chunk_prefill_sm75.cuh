// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Gated DeltaProduct (GDP) Chunkwise Parallel
// WY-Representation Prefill (C=16, R=3 -> M=48, Dk=128, Dv=64, BV=16).
// Uses native Turing paired mma.m16n8k8.row.col.f32.f16.f16.f32 (<= 64 KiB SMEM).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.
#pragma once

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace onecat::sm75::gdp_detail {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::warp_reduce_sum;

static constexpr float kGdpInvSqrt128 = 0.08838834764831844f;

static __device__ __forceinline__ float gdp_sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float gdp_warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
}

static __device__ __forceinline__ half2 gdp_clamp_f2h2(float a, float b) {
  a = fminf(fmaxf(a, -65504.0f), 65504.0f);
  b = fminf(fmaxf(b, -65504.0f), 65504.0f);
  return __floats2half2_rn(a, b);
}

static __device__ __forceinline__ uint32_t pack_h2_u32(half a, half b) {
  const half2 h = __halves2half2(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// ============================================================================
// Stage 1: Parallel WY Prep Kernel (C = 16 tokens -> M = 48 sub-steps)
// Grid = (group_chunks, num_v_heads, num_seqs), Block = 128 threads (4 warps).
// SMEM = 28,288 B (~27.6 KiB -> 2 CTAs/SM = 55.3 KiB <= 64 KiB on Turing!).
// ============================================================================

struct __align__(16) GdpPrepSmemSm75 {
  union {
    half s_k[48][136];    // 13,056 B
    half s_v[48][72];     //  6,912 B
  } kv;
  union {
    half s_q[16][136];    //  4,352 B
    half s_twu[48][56];   //  5,376 B
    float s_tmp[32][17];  //  2,176 B
  } aux;
  float s_T[48][49];      //  9,408 B
  float s_gamma[16];      //     64 B
  float s_beta[48];       //    192 B
  float s_bexp[48];       //    192 B -> Total = 28,288 B (~27.6 KiB)
};

static_assert(sizeof(GdpPrepSmemSm75) <= kSm75MaxSharedBytes,
              "GdpPrepSmemSm75 exceeds SM75 64 KiB SMEM ceiling");
static_assert(sizeof(GdpPrepSmemSm75) <= 49152u,
              "GdpPrepSmemSm75 must stay <= 48 KiB static SMEM");

__global__ __launch_bounds__(128, 2) void gdp_chunk_wy_prep_sm75_kernel(
    const half* __restrict__ qkv_conv, const half* __restrict__ decay_raw,
    const half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ w_out,
    half* __restrict__ u_out, half* __restrict__ k_rev_out,
    half* __restrict__ q_exp_out, half* __restrict__ m_qk_out,
    float* __restrict__ g_end_out, int32_t num_k_heads, int32_t num_v_heads,
    int32_t conv_dim, int32_t decay_row_stride, int32_t beta_row_stride,
    int32_t c_base, int32_t group_chunks, float qk_l2_eps,
    float decay_lower_bound, bool clamp_decay, bool dt_bias_fp32) {
  __shared__ alignas(16) uint32_t sm_raw[(sizeof(GdpPrepSmemSm75) + 3u) / 4u];
  auto& sm = *reinterpret_cast<GdpPrepSmemSm75*>(sm_raw);

  const int32_t c_loc = static_cast<int32_t>(blockIdx.x);
  const int32_t vh = static_cast<int32_t>(blockIdx.y);
  const int32_t seq = static_cast<int32_t>(blockIdx.z);

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  const int32_t chunk_off = (c_base + c_loc) * 16;
  if (chunk_off >= seq_len || __ldg(state_slots + seq) < 0) return;

  const int32_t chunk_len = min(16, seq_len - chunk_off);
  const int32_t M = chunk_len * 3;
  const int32_t chunk_tok = bos + chunk_off;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t kh = vh / (num_v_heads / num_k_heads);
  const int32_t q_dim = num_k_heads * 128;
  const int32_t k_dim = q_dim * 3;
  const int32_t q_ch_base = kh * 128;
  const int32_t k_ch_base = q_dim + kh * 3 * 128;
  const int32_t v_ch_base = q_dim + k_dim + vh * 3 * 64;
  const int32_t beta_head_base = vh * 3;

  const int64_t out_chunk =
      (static_cast<int64_t>(seq) * num_v_heads + vh) * group_chunks + c_loc;

  // 1. Exact FP32 cumulative log-decay Gamma[0..15] and beta[0..47].
  if (warp == 0) {
    const float neg_exp_a = -expf(__ldg(a_log + vh));
    const float dt_b =
        (dt_bias == nullptr)
            ? 0.0f
            : (dt_bias_fp32
                   ? __ldg(static_cast<const float*>(dt_bias) + vh)
                   : __half2float(__ldg(static_cast<const half*>(dt_bias) + vh)));
    float g_t = 0.0f;
    if (lane < chunk_len) {
      const float d_raw = __half2float(__ldg(
          decay_raw + static_cast<int64_t>(chunk_tok + lane) * decay_row_stride + vh));
      const float x = d_raw + dt_b;
      const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
      g_t = neg_exp_a * sp;
      if (clamp_decay && g_t < decay_lower_bound) g_t = decay_lower_bound;
    }
    float g_cum = g_t;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const float prev = __shfl_up_sync(0xFFFFFFFFu, g_cum, d);
      if (lane >= d) g_cum += prev;
    }
    if (lane < 16) sm.s_gamma[lane] = g_cum;
    if (lane == 15) g_end_out[out_chunk] = expf(g_cum);
  } else if (warp == 1) {
    const int32_t tok = lane / 3;
    const int32_t r = lane - tok * 3;
    sm.s_beta[lane] = (tok < chunk_len)
        ? gdp_sigmoid_f32(__half2float(__ldg(
              beta_raw + static_cast<int64_t>(chunk_tok + tok) * beta_row_stride +
              beta_head_base + r)))
        : 0.0f;
  } else if (warp == 2 && lane < 16) {
    const int32_t idx = 32 + lane;
    const int32_t tok = idx / 3;
    const int32_t r = idx - tok * 3;
    sm.s_beta[idx] = (tok < chunk_len)
        ? gdp_sigmoid_f32(__half2float(__ldg(
              beta_raw + static_cast<int64_t>(chunk_tok + tok) * beta_row_stride +
              beta_head_base + r)))
        : 0.0f;
  }

  // 2. Load & L2-normalize Q[16, 128] and K[48, 128].
  for (int32_t tok = warp; tok < 16; tok += 4) {
    uint2 out_q = make_uint2(0u, 0u);
    if (tok < chunk_len) {
      const half* qp =
          qkv_conv + static_cast<int64_t>(chunk_tok + tok) * conv_dim + q_ch_base;
      const uint2 qh = __ldg(reinterpret_cast<const uint2*>(qp) + lane);
      const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qh.x));
      const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qh.y));
      const float q_sq = warp_reduce_sum(
          fmaf(q01.x, q01.x, fmaf(q01.y, q01.y, fmaf(q23.x, q23.x, q23.y * q23.y))));
      const float q_sc = rsqrtf(q_sq + qk_l2_eps);
      const half2 h01 = __floats2half2_rn(q01.x * q_sc, q01.y * q_sc);
      const half2 h23 = __floats2half2_rn(q23.x * q_sc, q23.y * q_sc);
      out_q = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23));
    }
    *reinterpret_cast<uint2*>(&sm.aux.s_q[tok][lane * 4]) = out_q;
  }

  for (int32_t idx = warp; idx < 48; idx += 4) {
    const int32_t tok = idx / 3;
    const int32_t r = idx - tok * 3;
    uint2 out_k = make_uint2(0u, 0u);
    if (tok < chunk_len) {
      const half* kp = qkv_conv + static_cast<int64_t>(chunk_tok + tok) * conv_dim +
                       k_ch_base + r * 128;
      const uint2 kh4 = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
      const float2 k01 = __half22float2(*reinterpret_cast<const half2*>(&kh4.x));
      const float2 k23 = __half22float2(*reinterpret_cast<const half2*>(&kh4.y));
      const float k_sq = warp_reduce_sum(
          fmaf(k01.x, k01.x, fmaf(k01.y, k01.y, fmaf(k23.x, k23.x, k23.y * k23.y))));
      const float k_inv = rsqrtf(k_sq + qk_l2_eps);
      const half2 h01 = __floats2half2_rn(k01.x * k_inv, k01.y * k_inv);
      const half2 h23 = __floats2half2_rn(k23.x * k_inv, k23.y * k_inv);
      out_k = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23));
    }
    *reinterpret_cast<uint2*>(&sm.kv.s_k[idx][lane * 4]) = out_k;
  }
  __syncthreads();

  // Emit Q_exp[16, 128], K_rev[48, 128], and precompute s_bexp[0..47].
  if (tid < 48) {
    sm.s_bexp[tid] =
        (tid < M) ? (sm.s_beta[tid] * expf(sm.s_gamma[tid / 3])) : 0.0f;
  }
  half* q_exp_chunk = q_exp_out + out_chunk * (16LL * 128LL);
  for (int32_t tok = warp; tok < 16; tok += 4) {
    const float sc = (tok < chunk_len) ? expf(sm.s_gamma[tok]) : 0.0f;
    const uint2 qv = *reinterpret_cast<const uint2*>(&sm.aux.s_q[tok][lane * 4]);
    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qv.x));
    const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qv.y));
    const half2 h01 = __floats2half2_rn(q01.x * sc, q01.y * sc);
    const half2 h23 = __floats2half2_rn(q23.x * sc, q23.y * sc);
    __stcs(reinterpret_cast<uint2*>(q_exp_chunk + tok * 128 + lane * 4),
           make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23)));
  }

  const float gamma_end = sm.s_gamma[15];
  half* k_rev_chunk = k_rev_out + out_chunk * (48LL * 128LL);
  for (int32_t idx = warp; idx < 48; idx += 4) {
    const int32_t tok = idx / 3;
    const float sc = (tok < chunk_len) ? expf(gamma_end - sm.s_gamma[tok]) : 0.0f;
    const uint2 kv = *reinterpret_cast<const uint2*>(&sm.kv.s_k[idx][lane * 4]);
    const float2 k01 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
    const half2 h01 = __floats2half2_rn(k01.x * sc, k01.y * sc);
    const half2 h23 = __floats2half2_rn(k23.x * sc, k23.y * sc);
    __stcs(reinterpret_cast<uint2*>(k_rev_chunk + idx * 128 + lane * 4),
           make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23)));
  }

  // 3A. Causal M_qk[16, 48] = exp(Gamma_t - Gamma_{j/3}) * (Q @ K^T)
  if (warp < 3) {
    half* mqk_chunk = m_qk_out + out_chunk * (16LL * 48LL);
    for (int sub = 0; sub < 2; ++sub) {
      const int32_t kt = warp * 2 + sub;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll 1
      for (int k_off = 0; k_off < 128; k_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_q[g][k_off + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_q[g + 8][k_off + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_q[g][k_off + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_q[g + 8][k_off + 2 * t + 8]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kt * 8 + g][k_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kt * 8 + g][k_off + 2 * t + 8]);
        mma_m16n8k8_pair_f16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      const int32_t r0 = g, r1 = g + 8, cb = kt * 8 + 2 * t;
      auto eval_mqk = [&](int32_t rr, int32_t cc, float val) -> float {
        if (rr < chunk_len && cc < M && cc <= 3 * rr + 2) {
          return val * expf(sm.s_gamma[rr] - sm.s_gamma[cc / 3]);
        }
        return 0.0f;
      };
      *reinterpret_cast<half2*>(mqk_chunk + r0 * 48 + cb) =
          gdp_clamp_f2h2(eval_mqk(r0, cb, c0), eval_mqk(r0, cb + 1, c1));
      *reinterpret_cast<half2*>(mqk_chunk + r1 * 48 + cb) =
          gdp_clamp_f2h2(eval_mqk(r1, cb, c2), eval_mqk(r1, cb + 1, c3));
    }
  }

  // 3B. Lower-triangular -A[48, 48] (+ unit diagonal) into sm.s_T[48][49].
  {
    static constexpr int8_t kTriM[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr int8_t kTriN[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    for (int tile_id = warp; tile_id < 12; tile_id += 4) {
      const int32_t mt = kTriM[tile_id];
      const int32_t nt = kTriN[tile_id];
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll 1
      for (int k_off = 0; k_off < 128; k_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[mt * 16 + g][k_off + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[mt * 16 + g + 8][k_off + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[mt * 16 + g][k_off + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[mt * 16 + g + 8][k_off + 2 * t + 8]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[nt * 8 + g][k_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[nt * 8 + g][k_off + 2 * t + 8]);
        mma_m16n8k8_pair_f16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      const int32_t r0 = mt * 16 + g, r1 = r0 + 8, cb = nt * 8 + 2 * t;
      const float br0 = sm.s_beta[r0], br1 = sm.s_beta[r1];
      const float gr0 = sm.s_gamma[r0 / 3], gr1 = sm.s_gamma[r1 / 3];
      auto init_t = [&](int32_t rr, int32_t cc, float br, float gr, float dot) -> float {
        if (rr == cc) return 1.0f;
        if (rr > cc && rr < M && cc < M) {
          return -br * expf(gr - sm.s_gamma[cc / 3]) * dot;
        }
        return 0.0f;
      };
      sm.s_T[r0][cb + 0] = init_t(r0, cb + 0, br0, gr0, c0);
      sm.s_T[r0][cb + 1] = init_t(r0, cb + 1, br0, gr0, c1);
      sm.s_T[r1][cb + 0] = init_t(r1, cb + 0, br1, gr1, c2);
      sm.s_T[r1][cb + 1] = init_t(r1, cb + 1, br1, gr1, c3);
    }
  }
  __syncthreads();

  // 4. Exact 48x48 unit-lower triangular inversion T = (I + A)^{-1}.
  if (warp < 3) {
    const int32_t base = warp * 16;
    for (int32_t i = 1; i < 16; ++i) {
      const int32_t r = base + i;
      const float a_rc = (lane < i) ? sm.s_T[r][base + lane] : 0.0f;
      float sum = a_rc;
      for (int32_t m = 1; m < i; ++m) {
        const float nl = __shfl_sync(0xFFFFFFFFu, a_rc, m);
        if (lane < m) sum = fmaf(nl, sm.s_T[base + m][base + lane], sum);
      }
      if (lane < i) sm.s_T[r][base + lane] = sum;
      __syncwarp(0xFFFFFFFFu);
    }
  }
  __syncthreads();

  const int32_t inv_r0 = tid >> 4;
  const int32_t inv_c = tid & 15;
  {
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float p10 = sm.s_T[16 + r][inv_c];
      float p21 = sm.s_T[32 + r][16 + inv_c];
      for (int32_t m = inv_c + 1; m < 16; ++m) {
        p10 = fmaf(sm.s_T[16 + r][m], sm.s_T[m][inv_c], p10);
        p21 = fmaf(sm.s_T[32 + r][16 + m], sm.s_T[16 + m][16 + inv_c], p21);
      }
      sm.aux.s_tmp[r][inv_c] = p10;
      sm.aux.s_tmp[16 + r][inv_c] = p21;
    }
    __syncthreads();
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float t10 = sm.aux.s_tmp[r][inv_c];
      float t21 = sm.aux.s_tmp[16 + r][inv_c];
      for (int32_t m = 0; m < r; ++m) {
        t10 = fmaf(sm.s_T[16 + r][16 + m], sm.aux.s_tmp[m][inv_c], t10);
        t21 = fmaf(sm.s_T[32 + r][32 + m], sm.aux.s_tmp[16 + m][inv_c], t21);
      }
      sm.s_T[16 + r][inv_c] = t10;
      sm.s_T[32 + r][16 + inv_c] = t21;
    }
    __syncthreads();
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float p20 = sm.s_T[32 + r][inv_c];
      for (int32_t m = inv_c + 1; m < 16; ++m) {
        p20 = fmaf(sm.s_T[32 + r][m], sm.s_T[m][inv_c], p20);
      }
      sm.aux.s_tmp[16 + r][inv_c] = p20;
    }
    __syncthreads();
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float t20 = sm.aux.s_tmp[16 + r][inv_c];
      for (int32_t m = 0; m < r; ++m) {
        t20 = fmaf(sm.s_T[32 + r][32 + m], sm.aux.s_tmp[16 + m][inv_c], t20);
      }
      for (int32_t m = 0; m < 16; ++m) {
        t20 = fmaf(sm.s_T[32 + r][16 + m], sm.aux.s_tmp[m][inv_c], t20);
      }
      sm.s_T[32 + r][inv_c] = t20;
    }
    __syncthreads();
  }

  // 5A. Form T_w = T * diag(beta * exp(Gamma)) -> W[48, 128] = T_w @ K.
  for (int32_t idx = tid; idx < 48 * 48; idx += 128) {
    const int32_t r = idx / 48;
    const int32_t c = idx - r * 48;
    float v = (r >= c && r < M && c < M) ? (sm.s_T[r][c] * sm.s_bexp[c]) : 0.0f;
    v = fminf(fmaxf(v, -65504.0f), 65504.0f);
    sm.aux.s_twu[r][c] = __float2half_rn(v);
  }
  __syncthreads();

  half* w_chunk = w_out + out_chunk * (48LL * 128LL);
  for (int32_t mt = 0; mt < 3; ++mt) {
    const int32_t m_lim = (mt + 1) * 16;
    for (int32_t nt = warp; nt < 16; nt += 4) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const int32_t col = nt * 8 + g;
      for (int32_t m_off = 0; m_off < m_lim; m_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g][m_off + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g + 8][m_off + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g][m_off + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g + 8][m_off + 2 * t + 8]);
        const uint32_t b0 = pack_h2_u32(sm.kv.s_k[m_off + 2 * t][col],
                                        sm.kv.s_k[m_off + 2 * t + 1][col]);
        const uint32_t b1 = pack_h2_u32(sm.kv.s_k[m_off + 8 + 2 * t][col],
                                        sm.kv.s_k[m_off + 8 + 2 * t + 1][col]);
        mma_m16n8k8_pair_f16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      const int32_t r0 = mt * 16 + g, r1 = r0 + 8, cb = nt * 8 + 2 * t;
      *reinterpret_cast<half2*>(w_chunk + r0 * 128 + cb) = gdp_clamp_f2h2(c0, c1);
      *reinterpret_cast<half2*>(w_chunk + r1 * 128 + cb) = gdp_clamp_f2h2(c2, c3);
    }
  }
  __syncthreads();

  // 5B. Load V[48, 64] + form T_u = T * diag(beta) -> U[48, 64] = T_u @ V.
  for (int32_t idx = tid; idx < 48 * 16; idx += 128) {
    const int32_t row = idx >> 4;
    const int32_t c4 = (idx & 15) << 2;
    const int32_t tok = row / 3;
    const int32_t r = row - tok * 3;
    uint2 vv = make_uint2(0u, 0u);
    if (tok < chunk_len) {
      const half* vp = qkv_conv + static_cast<int64_t>(chunk_tok + tok) * conv_dim +
                       v_ch_base + r * 64 + c4;
      vv = __ldg(reinterpret_cast<const uint2*>(vp));
    }
    *reinterpret_cast<uint2*>(&sm.kv.s_v[row][c4]) = vv;
  }
  for (int32_t idx = tid; idx < 48 * 48; idx += 128) {
    const int32_t r = idx / 48;
    const int32_t c = idx - r * 48;
    float v = (r >= c && r < M && c < M) ? (sm.s_T[r][c] * sm.s_beta[c]) : 0.0f;
    v = fminf(fmaxf(v, -65504.0f), 65504.0f);
    sm.aux.s_twu[r][c] = __float2half_rn(v);
  }
  __syncthreads();

  half* u_chunk = u_out + out_chunk * (48LL * 64LL);
  for (int32_t mt = 0; mt < 3; ++mt) {
    const int32_t m_lim = (mt + 1) * 16;
    for (int32_t nt = warp; nt < 8; nt += 4) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const int32_t col = nt * 8 + g;
      for (int32_t m_off = 0; m_off < m_lim; m_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g][m_off + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g + 8][m_off + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g][m_off + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.aux.s_twu[mt * 16 + g + 8][m_off + 2 * t + 8]);
        const uint32_t b0 = pack_h2_u32(sm.kv.s_v[m_off + 2 * t][col],
                                        sm.kv.s_v[m_off + 2 * t + 1][col]);
        const uint32_t b1 = pack_h2_u32(sm.kv.s_v[m_off + 8 + 2 * t][col],
                                        sm.kv.s_v[m_off + 8 + 2 * t + 1][col]);
        mma_m16n8k8_pair_f16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      const int32_t r0 = mt * 16 + g, r1 = r0 + 8, cb = nt * 8 + 2 * t;
      *reinterpret_cast<half2*>(u_chunk + r0 * 64 + cb) = gdp_clamp_f2h2(c0, c1);
      *reinterpret_cast<half2*>(u_chunk + r1 * 64 + cb) = gdp_clamp_f2h2(c2, c3);
    }
  }
}

// ============================================================================
// Stage 2: Turing paired m16n8k8 Chunk-Recurrent State Update & Output (BV = 16)
// Grid = (num_v_heads * 4, num_seqs), Block = 128 threads (4 warps).
// SMEM = 32,016 B (~31.3 KiB -> 2 CTAs/SM = 62.5 KiB <= 64 KiB on Turing!).
// ============================================================================

struct __align__(16) GdpRecurrentSmemSm75 {
  union {
    half s_w[48][136];       // 13,056 B
    half s_krev[48][136];    // 13,056 B
  } wk;
  half s_qexp[16][136];      //  4,352 B
  half s_s[16][136];         //  4,352 B (scaled S_fp16 [16 x 128])
  half s_mqk[16][56];        //  1,792 B
  half s_u[48][16];          //  1,536 B
  float s_vnew_f32[48][16];  //  3,072 B
  half s_vnew_t[16][56];     //  1,792 B (V_new^T [16 x 48])
  float s_o_inter[16][16];   //  1,024 B
  float s_o_intra[16][16];   //  1,024 B
  float s_max[4];            //     16 B -> Total = 32,016 B (~31.3 KiB)
};

static_assert(sizeof(GdpRecurrentSmemSm75) <= kSm75MaxSharedBytes,
              "GdpRecurrentSmemSm75 exceeds SM75 64 KiB SMEM ceiling");
static_assert(sizeof(GdpRecurrentSmemSm75) <= 49152u,
              "GdpRecurrentSmemSm75 must stay <= 48 KiB static SMEM");

__global__ __launch_bounds__(128, 2) void gdp_chunk_recurrent_sm75_kernel(
    const half* __restrict__ w_buf, const half* __restrict__ u_buf,
    const half* __restrict__ k_rev_buf, const half* __restrict__ q_exp_buf,
    const half* __restrict__ m_qk_buf, const float* __restrict__ g_end_buf,
    float* __restrict__ ssm_state, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    float* __restrict__ o_f32_scratch, half* __restrict__ output,
    int32_t num_v_heads, int32_t out_row_stride, int32_t c_base,
    int32_t group_chunks) {
  __shared__ alignas(16) uint32_t sm_raw[(sizeof(GdpRecurrentSmemSm75) + 3u) / 4u];
  auto& sm = *reinterpret_cast<GdpRecurrentSmemSm75*>(sm_raw);

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t vh = bx >> 2;
  const int32_t v_base = (bx & 3) * 16;
  const int32_t seq = static_cast<int32_t>(blockIdx.y);

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t out_dim = num_v_heads * 64;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    if (c_base == 0) {
      const int32_t v_loc = tid & 15;
      const int32_t t_step = tid >> 4;
      for (int32_t tok = bos + t_step; tok < eos; tok += 8) {
        if (o_f32_scratch != nullptr) {
          o_f32_scratch[static_cast<int64_t>(tok) * out_dim +
                        static_cast<int64_t>(vh) * 64 + v_base + v_loc] = 0.0f;
        }
        output[static_cast<int64_t>(tok) * out_row_stride +
               static_cast<int64_t>(vh) * 64 + v_base + v_loc] =
            __float2half_rn(0.0f);
      }
    }
    return;
  }
  if (c_base * 16 >= seq_len) return;

  float* st_tile =
      ssm_state +
      ((static_cast<int64_t>(slot) * num_v_heads + vh) * 64LL + v_base) * 128LL;
  const int32_t k_base = warp * 32;

  // Load initial state S[v_base..v_base+15, k_base..k_base+31] into 16 FP32 regs!
  float s[4][4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int32_t kc = k_base + kb * 8 + 2 * t;
    const float2 f0 = *reinterpret_cast<const float2*>(st_tile + g * 128 + kc);
    const float2 f1 = *reinterpret_cast<const float2*>(st_tile + (g + 8) * 128 + kc);
    s[kb][0] = f0.x; s[kb][1] = f0.y;
    s[kb][2] = f1.x; s[kb][3] = f1.y;
  }

  const int32_t rem_chunks = ceil_div(seq_len - c_base * 16, 16);
  const int32_t n_chunks = min(group_chunks, rem_chunks);
  const int64_t base_slot =
      (static_cast<int64_t>(seq) * num_v_heads + vh) * group_chunks;

  for (int32_t c_idx = 0; c_idx < n_chunks; ++c_idx) {
    const int32_t chunk_off = (c_base + c_idx) * 16;
    const int32_t chunk_len = min(16, seq_len - chunk_off);
    const int64_t chunk_slot = base_slot + c_idx;

    const half* w_chunk = w_buf + chunk_slot * (48LL * 128LL);
    const half* u_chunk = u_buf + chunk_slot * (48LL * 64LL);
    const half* krev_chunk = k_rev_buf + chunk_slot * (48LL * 128LL);
    const half* qexp_chunk = q_exp_buf + chunk_slot * (16LL * 128LL);
    const half* mqk_chunk = m_qk_buf + chunk_slot * (16LL * 48LL);
    const float g_end = __ldg(g_end_buf + chunk_slot);

    float local_max = 0.0f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(s[kb][0]), fabsf(s[kb][1])),
                                         fmaxf(fabsf(s[kb][2]), fabsf(s[kb][3]))));
    }
    const float w_smax = gdp_warp_reduce_max(local_max);
    if (lane == 0) sm.s_max[warp] = w_smax;

    // Load U[48, 16], M_qk[16, 48], W[48, 128], Q_exp[16, 128]
    if (tid < 96) {
      const int32_t ur = tid >> 1;
      const int32_t uc8 = (tid & 1) << 3;
      *reinterpret_cast<uint4*>(&sm.s_u[ur][uc8]) =
          __ldg(reinterpret_cast<const uint4*>(u_chunk + ur * 64 + v_base + uc8));
      const int32_t mr = tid / 6;
      const int32_t mc8 = (tid - mr * 6) * 8;
      *reinterpret_cast<uint4*>(&sm.s_mqk[mr][mc8]) =
          __ldg(reinterpret_cast<const uint4*>(mqk_chunk + mr * 48 + mc8));
    }
#pragma unroll 1
    for (int i = 0; i < 6; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t r = idx >> 4;
      const int32_t c8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.wk.s_w[r][c8]) =
          __ldg(reinterpret_cast<const uint4*>(w_chunk + r * 128 + c8));
    }
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t r = idx >> 4;
      const int32_t c8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.s_qexp[r][c8]) =
          __ldg(reinterpret_cast<const uint4*>(qexp_chunk + r * 128 + c8));
    }
    __syncthreads();

    const float s_max = fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]),
                              fmaxf(sm.s_max[2], sm.s_max[3]));
    const bool has_s = (s_max > 1e-30f);
    const float sc_s = has_s ? (s_max * (1.0f / 64.0f)) : 0.0f;
    const float inv_sc_s = has_s ? (64.0f / s_max) : 0.0f;

    if (has_s) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int32_t kc = k_base + kb * 8 + 2 * t;
        *reinterpret_cast<half2*>(&sm.s_s[g][kc]) =
            gdp_clamp_f2h2(s[kb][0] * inv_sc_s, s[kb][1] * inv_sc_s);
        *reinterpret_cast<half2*>(&sm.s_s[g + 8][kc]) =
            gdp_clamp_f2h2(s[kb][2] * inv_sc_s, s[kb][3] * inv_sc_s);
      }
      __syncthreads();

      // Warps 0..2: V_new[48, 16] = U - sc_s * (W @ S^T)
      // Warp 3:     O_inter[16, 16] = sc_s * (Q_exp @ S^T) in parallel!
      const half (*a_mat)[136] = (warp < 3) ? &sm.wk.s_w[warp * 16] : sm.s_qexp;
      float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
      float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
#pragma unroll 1
      for (int k_off = 0; k_off < 128; k_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&a_mat[g][k_off + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&a_mat[g + 8][k_off + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&a_mat[g][k_off + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&a_mat[g + 8][k_off + 2 * t + 8]);
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sm.s_s[g][k_off + 2 * t]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sm.s_s[g][k_off + 2 * t + 8]);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sm.s_s[g + 8][k_off + 2 * t]);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sm.s_s[g + 8][k_off + 2 * t + 8]);
        mma_m16n8k8_pair_f16_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k8_pair_f16_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
      }
      if (warp < 3) {
        const int32_t r0 = warp * 16 + g, r1 = r0 + 8;
        sm.s_vnew_f32[r0][2 * t + 0] =
            fmaf(-sc_s, d00, __half2float(sm.s_u[r0][2 * t + 0]));
        sm.s_vnew_f32[r0][2 * t + 1] =
            fmaf(-sc_s, d01, __half2float(sm.s_u[r0][2 * t + 1]));
        sm.s_vnew_f32[r1][2 * t + 0] =
            fmaf(-sc_s, d02, __half2float(sm.s_u[r1][2 * t + 0]));
        sm.s_vnew_f32[r1][2 * t + 1] =
            fmaf(-sc_s, d03, __half2float(sm.s_u[r1][2 * t + 1]));
        sm.s_vnew_f32[r0][8 + 2 * t + 0] =
            fmaf(-sc_s, d10, __half2float(sm.s_u[r0][8 + 2 * t + 0]));
        sm.s_vnew_f32[r0][8 + 2 * t + 1] =
            fmaf(-sc_s, d11, __half2float(sm.s_u[r0][8 + 2 * t + 1]));
        sm.s_vnew_f32[r1][8 + 2 * t + 0] =
            fmaf(-sc_s, d12, __half2float(sm.s_u[r1][8 + 2 * t + 0]));
        sm.s_vnew_f32[r1][8 + 2 * t + 1] =
            fmaf(-sc_s, d13, __half2float(sm.s_u[r1][8 + 2 * t + 1]));
      } else {
        sm.s_o_inter[g][2 * t + 0] = d00 * sc_s;
        sm.s_o_inter[g][2 * t + 1] = d01 * sc_s;
        sm.s_o_inter[g + 8][2 * t + 0] = d02 * sc_s;
        sm.s_o_inter[g + 8][2 * t + 1] = d03 * sc_s;
        sm.s_o_inter[g][8 + 2 * t + 0] = d10 * sc_s;
        sm.s_o_inter[g][8 + 2 * t + 1] = d11 * sc_s;
        sm.s_o_inter[g + 8][8 + 2 * t + 0] = d12 * sc_s;
        sm.s_o_inter[g + 8][8 + 2 * t + 1] = d13 * sc_s;
      }
    } else {
      for (int idx = tid; idx < 48 * 16; idx += 128) {
        sm.s_vnew_f32[idx >> 4][idx & 15] =
            __half2float(sm.s_u[idx >> 4][idx & 15]);
      }
      for (int idx = tid; idx < 16 * 16; idx += 128) {
        sm.s_o_inter[idx >> 4][idx & 15] = 0.0f;
      }
    }
    __syncthreads();

    // 3. Load K_rev[48, 128] + dynamic-scale V_new -> V_new^T[16, 48] FP16.
#pragma unroll 1
    for (int i = 0; i < 6; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t r = idx >> 4;
      const int32_t c8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.wk.s_krev[r][c8]) =
          __ldg(reinterpret_cast<const uint4*>(krev_chunk + r * 128 + c8));
    }
    float vmax_l = 0.0f;
    for (int idx = tid; idx < 48 * 16; idx += 128) {
      vmax_l = fmaxf(vmax_l, fabsf(sm.s_vnew_f32[idx >> 4][idx & 15]));
    }
    const float w_vmax = gdp_warp_reduce_max(vmax_l);
    if (lane == 0) sm.s_max[warp] = w_vmax;
    __syncthreads();

    const float v_max = fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]),
                              fmaxf(sm.s_max[2], sm.s_max[3]));
    const bool has_v = (v_max > 1e-30f);
    const float sc_v = has_v ? (v_max * (1.0f / 64.0f)) : 0.0f;
    const float inv_sc_v = has_v ? (64.0f / v_max) : 0.0f;
    for (int idx = tid; idx < 48 * 16; idx += 128) {
      const int32_t r = idx >> 4;
      const int32_t c = idx & 15;
      const float v =
          has_v ? fminf(fmaxf(sm.s_vnew_f32[r][c] * inv_sc_v, -65504.0f), 65504.0f)
                : 0.0f;
      sm.s_vnew_t[c][r] = __float2half_rn(v);
    }
    __syncthreads();

    // 4A. O_intra[16, 16] = sc_v * (M_qk[16, 48] @ V_new[48, 16]) (warps 0..1)
    if (has_v && warp < 2) {
      const int32_t v_sub = warp * 8;
      float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
      for (int m_off = 0; m_off < 48; m_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.s_mqk[g][m_off + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.s_mqk[g + 8][m_off + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.s_mqk[g][m_off + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.s_mqk[g + 8][m_off + 2 * t + 8]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_vnew_t[v_sub + g][m_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_vnew_t[v_sub + g][m_off + 2 * t + 8]);
        mma_m16n8k8_pair_f16_f32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
      }
      sm.s_o_intra[g][v_sub + 2 * t + 0] = o0 * sc_v;
      sm.s_o_intra[g][v_sub + 2 * t + 1] = o1 * sc_v;
      sm.s_o_intra[g + 8][v_sub + 2 * t + 0] = o2 * sc_v;
      sm.s_o_intra[g + 8][v_sub + 2 * t + 1] = o3 * sc_v;
    } else if (!has_v) {
      for (int idx = tid; idx < 16 * 16; idx += 128) {
        sm.s_o_intra[idx >> 4][idx & 15] = 0.0f;
      }
    }

    // 4B. State update: S[16, 128] = g_end * S + sc_v * (V_new^T[16, 48] @ K_rev[48, 128])
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      s[kb][0] *= g_end; s[kb][1] *= g_end;
      s[kb][2] *= g_end; s[kb][3] *= g_end;
    }
    if (has_v) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
        const int32_t col = k_base + kb * 8 + g;
#pragma unroll
        for (int m_off = 0; m_off < 48; m_off += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.s_vnew_t[g][m_off + 2 * t]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.s_vnew_t[g + 8][m_off + 2 * t]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.s_vnew_t[g][m_off + 2 * t + 8]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.s_vnew_t[g + 8][m_off + 2 * t + 8]);
          const uint32_t b0 = pack_h2_u32(sm.wk.s_krev[m_off + 2 * t][col],
                                          sm.wk.s_krev[m_off + 2 * t + 1][col]);
          const uint32_t b1 = pack_h2_u32(sm.wk.s_krev[m_off + 8 + 2 * t][col],
                                          sm.wk.s_krev[m_off + 8 + 2 * t + 1][col]);
          mma_m16n8k8_pair_f16_f32(ds0, ds1, ds2, ds3, a0, a1, a2, a3, b0, b1);
        }
        s[kb][0] = fmaf(sc_v, ds0, s[kb][0]);
        s[kb][1] = fmaf(sc_v, ds1, s[kb][1]);
        s[kb][2] = fmaf(sc_v, ds2, s[kb][2]);
        s[kb][3] = fmaf(sc_v, ds3, s[kb][3]);
      }
    }
    __syncthreads();

    // 5. Write O[chunk_len, 16] (256 elems / 128 threads = 2 elems/thread).
    for (int idx = tid; idx < 16 * 16; idx += 128) {
      const int32_t t_loc = idx >> 4;
      const int32_t v_loc = idx & 15;
      if (t_loc < chunk_len) {
        const float o_val =
            (sm.s_o_inter[t_loc][v_loc] + sm.s_o_intra[t_loc][v_loc]) *
            kGdpInvSqrt128;
        const int64_t tok = static_cast<int64_t>(bos + chunk_off + t_loc);
        if (o_f32_scratch != nullptr) {
          o_f32_scratch[tok * out_dim + static_cast<int64_t>(vh) * 64 +
                        v_base + v_loc] = o_val;
        } else {
          output[tok * out_row_stride + static_cast<int64_t>(vh) * 64 +
                 v_base + v_loc] = __float2half_rn(o_val);
        }
      }
    }
  }

  // Persist final updated FP32 state S[v_base..v_base+15, k_base..k_base+31].
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int32_t kc = k_base + kb * 8 + 2 * t;
    *reinterpret_cast<float2*>(st_tile + g * 128 + kc) =
        make_float2(s[kb][0], s[kb][1]);
    *reinterpret_cast<float2*>(st_tile + (g + 8) * 128 + kc) =
        make_float2(s[kb][2], s[kb][3]);
  }
}

inline size_t gdp_align256_sm75(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

inline OnecatStatus try_launch_gdp_chunk_prefill_sm75(
    OnecatSession sess, const half* qkv_conv, const half* decay_raw,
    const half* beta_raw, const float* a_log, const void* dt_bias,
    float* ssm_state, const int32_t* state_slots,
    const int32_t* query_start_loc, float* o_f32_scratch, half* output,
    int32_t num_seqs, int32_t num_tokens, int32_t num_k_heads,
    int32_t num_v_heads, int32_t conv_dim, int32_t decay_row_stride,
    int32_t beta_row_stride, int32_t out_row_stride, float qk_l2_eps,
    float decay_lower_bound, bool clamp_decay, bool dt_bias_fp32,
    cudaStream_t cu_stream, bool* ran_chunked) {
  *ran_chunked = false;
  if (sess == nullptr || num_seqs <= 0 || num_seqs > 65535 ||
      num_v_heads <= 0 || num_v_heads * 4 > 65535 || num_tokens < 64 ||
      static_cast<int64_t>(num_tokens) < static_cast<int64_t>(num_seqs) * 16) {
    return ONECAT_OK;
  }
  size_t ws_bytes = 0;
  void* ws_raw = onecat::detail::unwrap_cublas_ws(sess, &ws_bytes);
  if (ws_raw == nullptr || ws_bytes < 65536u) return ONECAT_OK;

  constexpr size_t kPerSlotBytes =
      48u * 128u * 2u + 48u * 64u * 2u + 48u * 128u * 2u + 16u * 128u * 2u +
      16u * 48u * 2u + 4u;
  const int32_t max_chunks = ceil_div(num_tokens, 16);
  const size_t per_chunk_group =
      static_cast<size_t>(num_seqs) * static_cast<size_t>(num_v_heads) * kPerSlotBytes;
  const size_t usable = (ws_bytes > 2048u) ? (ws_bytes - 2048u) : 0u;
  if (per_chunk_group == 0u || usable < per_chunk_group) return ONECAT_OK;
  const int32_t group_chunks = static_cast<int32_t>(
      std::min<size_t>(static_cast<size_t>(max_chunks),
                       std::min<size_t>(usable / per_chunk_group, 65535u)));
  if (group_chunks <= 0) return ONECAT_OK;

  const size_t n_slots = static_cast<size_t>(num_seqs) *
                         static_cast<size_t>(num_v_heads) *
                         static_cast<size_t>(group_chunks);
  auto* base = static_cast<uint8_t*>(ws_raw);
  size_t off = 0;
  auto* w_buf = reinterpret_cast<half*>(base + off);
  off += gdp_align256_sm75(n_slots * 48u * 128u * sizeof(half));
  auto* u_buf = reinterpret_cast<half*>(base + off);
  off += gdp_align256_sm75(n_slots * 48u * 64u * sizeof(half));
  auto* k_rev_buf = reinterpret_cast<half*>(base + off);
  off += gdp_align256_sm75(n_slots * 48u * 128u * sizeof(half));
  auto* q_exp_buf = reinterpret_cast<half*>(base + off);
  off += gdp_align256_sm75(n_slots * 16u * 128u * sizeof(half));
  auto* m_qk_buf = reinterpret_cast<half*>(base + off);
  off += gdp_align256_sm75(n_slots * 16u * 48u * sizeof(half));
  auto* g_end_buf = reinterpret_cast<float*>(base + off);
  off += gdp_align256_sm75(n_slots * sizeof(float));
  if (off > ws_bytes) return ONECAT_OK;

  // Request 64 KiB SMEM carveout once per device so 2 CTAs/SM fit concurrently.
  static std::atomic<uint32_t> s_carveout_mask{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    const uint32_t bit = 1u << (dev & 31);
    if ((s_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(
          reinterpret_cast<const void*>(gdp_chunk_wy_prep_sm75_kernel),
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(
          reinterpret_cast<const void*>(gdp_chunk_recurrent_sm75_kernel),
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_carveout_mask.fetch_or(bit, std::memory_order_release);
    }
  }

  *ran_chunked = true;
  for (int32_t c_base = 0; c_base < max_chunks; c_base += group_chunks) {
    const int32_t cur_chunks = std::min(group_chunks, max_chunks - c_base);
    const dim3 prep_grid(static_cast<unsigned>(cur_chunks),
                         static_cast<unsigned>(num_v_heads),
                         static_cast<unsigned>(num_seqs));
    gdp_chunk_wy_prep_sm75_kernel<<<prep_grid, 128, 0, cu_stream>>>(
        qkv_conv, decay_raw, beta_raw, a_log, dt_bias, state_slots,
        query_start_loc, w_buf, u_buf, k_rev_buf, q_exp_buf, m_qk_buf,
        g_end_buf, num_k_heads, num_v_heads, conv_dim, decay_row_stride,
        beta_row_stride, c_base, cur_chunks, qk_l2_eps, decay_lower_bound,
        clamp_decay, dt_bias_fp32);
    OnecatStatus st = check_kernel_launch("gdp_chunk_wy_prep_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 rec_grid(static_cast<unsigned>(num_v_heads * 4),
                        static_cast<unsigned>(num_seqs));
    gdp_chunk_recurrent_sm75_kernel<<<rec_grid, 128, 0, cu_stream>>>(
        w_buf, u_buf, k_rev_buf, q_exp_buf, m_qk_buf, g_end_buf, ssm_state,
        state_slots, query_start_loc, o_f32_scratch, output, num_v_heads,
        out_row_stride, c_base, cur_chunks);
    st = check_kernel_launch("gdp_chunk_recurrent_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm75::gdp_detail

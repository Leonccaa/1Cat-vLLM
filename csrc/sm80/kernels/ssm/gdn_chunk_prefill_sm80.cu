// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 Chunked WY TensorCore (mma.m16n8k16) GDN Prefill.
// Exact algebraic equivalence to sequential recurrence (C=64, K=V=128):
//   M = (I + A)^{-1}, A_bar = M diag(beta), P = causal(exp(g_r - g_c) Q K^T)
//   u_raw = V - diag(exp(g)) K H_old,  vd = A_bar u_raw,  vn = diag(exp(g_end-g)) vd
//   O = diag(exp(g)) Q H_old + P vd,   H_new = exp(g_end) H_old + K^T vn
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_ssm.h"

#include "kernels/common/sm80_mma.cuh"
#include "kernels/ssm/gdn_common.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <math.h>
#include <mutex>

namespace {

using onecat::sm80::mma_m16n8k16_f16;
using onecat::sm80::warp_reduce_sum;

static __device__ __forceinline__ float gdn_fast_exp2(float x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

static __device__ __forceinline__ float gdn_fast_silu(float x) {
  return x * __frcp_rn(1.0f + __expf(-x));
}

static __device__ __forceinline__ float gdn_fast_sigmoid(float x) {
  return __frcp_rn(1.0f + __expf(-x));
}

static __device__ __forceinline__ float gdn_fast_softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return __expf(x);
  return __logf(1.0f + __expf(x));
}

static __device__ __forceinline__ float warp_reduce_max_f32(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
  }
  return v;
}

static __device__ __forceinline__ half2 clamp_f2h2(float a, float b) {
  return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f),
                           fminf(fmaxf(b, -65504.0f), 65504.0f));
}

static __device__ __forceinline__ int32_t gdn_find_seq_for_token(
    int32_t tok, const int32_t* __restrict__ query_start_loc, int32_t num_seqs) {
  if (num_seqs == 1) return 0;
  int32_t lo = 0, hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = (lo + hi + 1) >> 1;
    if (__ldg(query_start_loc + mid) <= tok) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

struct GdnConv4H4 {
  uint2 w0, w1, w2, w3, bias, x0, x1, x2;

  __device__ __forceinline__ void load_weights(const __half* cw,
                                               const __half* cb, int32_t ch0) {
    w0 = __ldg(reinterpret_cast<const uint2*>(cw + static_cast<int64_t>(ch0 + 0) * 4));
    w1 = __ldg(reinterpret_cast<const uint2*>(cw + static_cast<int64_t>(ch0 + 1) * 4));
    w2 = __ldg(reinterpret_cast<const uint2*>(cw + static_cast<int64_t>(ch0 + 2) * 4));
    w3 = __ldg(reinterpret_cast<const uint2*>(cw + static_cast<int64_t>(ch0 + 3) * 4));
    bias = (cb != nullptr) ? __ldg(reinterpret_cast<const uint2*>(cb + ch0))
                           : make_uint2(0u, 0u);
  }

  __device__ __forceinline__ void seed(const __half* qkv, const __half* cs_ro,
                                       int64_t cs_off, int32_t bos, int32_t t,
                                       int32_t ch0, int32_t qkv_dim) {
    auto ld_tap = [&](int32_t rel) -> uint2 {
      const int32_t pos = t + rel;
      if (pos >= 0) {
        return __ldg(reinterpret_cast<const uint2*>(
            qkv + static_cast<int64_t>(bos + pos) * qkv_dim + ch0));
      }
      const int32_t ci = pos + 3;
      const half2 h01 = __halves2half2(
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 0) * 3 + ci),
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 1) * 3 + ci));
      const half2 h23 = __halves2half2(
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 2) * 3 + ci),
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 3) * 3 + ci));
      return make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23));
    };
    x0 = ld_tap(-3);
    x1 = ld_tap(-2);
    x2 = ld_tap(-1);
  }

  __device__ __forceinline__ void step(uint2 x3, float& o0, float& o1,
                                       float& o2, float& o3) {
    const float2 b01 = __half22float2(*reinterpret_cast<const half2*>(&bias.x));
    const float2 b23 = __half22float2(*reinterpret_cast<const half2*>(&bias.y));
    const float2 t0a = __half22float2(*reinterpret_cast<const half2*>(&x0.x));
    const float2 t0b = __half22float2(*reinterpret_cast<const half2*>(&x0.y));
    const float2 t1a = __half22float2(*reinterpret_cast<const half2*>(&x1.x));
    const float2 t1b = __half22float2(*reinterpret_cast<const half2*>(&x1.y));
    const float2 t2a = __half22float2(*reinterpret_cast<const half2*>(&x2.x));
    const float2 t2b = __half22float2(*reinterpret_cast<const half2*>(&x2.y));
    const float2 t3a = __half22float2(*reinterpret_cast<const half2*>(&x3.x));
    const float2 t3b = __half22float2(*reinterpret_cast<const half2*>(&x3.y));
    auto eval1 = [](uint2 w, float a0, float a1, float a2, float a3,
                    float bi) -> float {
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w.y));
      return gdn_fast_silu(
          fmaf(a3, w23.y,
               fmaf(a2, w23.x, fmaf(a1, w01.y, fmaf(a0, w01.x, bi)))));
    };
    o0 = eval1(w0, t0a.x, t1a.x, t2a.x, t3a.x, b01.x);
    o1 = eval1(w1, t0a.y, t1a.y, t2a.y, t3a.y, b01.y);
    o2 = eval1(w2, t0b.x, t1b.x, t2b.x, t3b.x, b23.x);
    o3 = eval1(w3, t0b.y, t1b.y, t2b.y, t3b.y, b23.y);
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
};

// ============================================================================
// Stage 1: Fused CausalConv1D + SiLU + L2Norm (Q, K, V) + Scalar Gates
// ============================================================================
__global__ __launch_bounds__(128, 8) void gdn_chunk_prep_qkv_gate_sm80_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ b,
    const __half* __restrict__ a, const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ conv_state_ro,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ q_norm,
    __half* __restrict__ k_norm, __half* __restrict__ v_act,
    float* __restrict__ g_buf, float* __restrict__ beta_buf, int32_t num_seqs,
    int32_t num_tokens, int32_t total_k_heads, int32_t total_v_heads,
    int32_t kh_off, int32_t kh_cnt, bool dt_bias_fp32) {
  constexpr int32_t kTile = 4;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t hy = static_cast<int32_t>(blockIdx.y);
  const int32_t tok0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * kTile;
  if (tok0 >= num_tokens) return;
  const int32_t tok_end = min(num_tokens, tok0 + kTile);

  const int32_t gqa = total_v_heads / total_k_heads;
  const int32_t vh_off = kh_off * gqa;
  const int32_t q_dim = total_k_heads * 128;
  const int32_t qkv_dim = 2 * q_dim + total_v_heads * 128;
  const bool is_q = (hy < kh_cnt);
  const bool is_k = (!is_q && hy < 2 * kh_cnt);
  const int32_t head_idx =
      is_q ? hy : (is_k ? (hy - kh_cnt) : (hy - 2 * kh_cnt));
  const int32_t g_head_idx =
      is_q ? (kh_off + head_idx)
           : (is_k ? (kh_off + head_idx) : (vh_off + head_idx));
  const int32_t g_hy =
      is_q ? g_head_idx
           : (is_k ? (total_k_heads + g_head_idx)
                   : (2 * total_k_heads + g_head_idx));
  const int32_t ch0 = g_hy * 128 + lane * 4;
  __half* dst_base = is_q ? q_norm : (is_k ? k_norm : v_act);

  GdnConv4H4 conv;
  conv.load_weights(conv_weight, conv_bias, ch0);

  float neg_exp_a = 0.0f;
  float dt_b = 0.0f;
  if (!is_q && !is_k && lane == 0) {
    neg_exp_a = -expf(__ldg(a_log + g_head_idx));
    dt_b = dt_bias_fp32
               ? __ldg(static_cast<const float*>(dt_bias) + g_head_idx)
               : __half2float(__ldg(static_cast<const __half*>(dt_bias) + g_head_idx));
  }

  int32_t seq = (num_seqs == 1) ? 0 : gdn_find_seq_for_token(tok0, query_start_loc, num_seqs);
  int32_t bos = __ldg(query_start_loc + seq);
  int32_t eos = __ldg(query_start_loc + seq + 1);
  int32_t slot = __ldg(state_slots + seq);
  if (slot >= 0) {
    conv.seed(qkv, conv_state_ro, static_cast<int64_t>(slot) * qkv_dim * 3, bos,
              tok0 - bos, ch0, qkv_dim);
  }

  for (int32_t tok = tok0; tok < tok_end; ++tok) {
    if (tok >= eos) {
      seq = gdn_find_seq_for_token(tok, query_start_loc, num_seqs);
      bos = __ldg(query_start_loc + seq);
      eos = __ldg(query_start_loc + seq + 1);
      slot = __ldg(state_slots + seq);
      if (slot >= 0) {
        conv.seed(qkv, conv_state_ro, static_cast<int64_t>(slot) * qkv_dim * 3,
                  bos, 0, ch0, qkv_dim);
      }
    }
    const int64_t head_tok = static_cast<int64_t>(head_idx) * num_tokens + tok;
    const int64_t out_off = head_tok * 128 + lane * 4;
    if (slot < 0) {
      __stcs(reinterpret_cast<uint2*>(dst_base + out_off), make_uint2(0u, 0u));
      if (!is_q && !is_k && lane == 0) {
        g_buf[head_tok] = 0.0f;
        beta_buf[head_tok] = 0.0f;
      }
      continue;
    }
    const uint2 x3 = __ldcs(reinterpret_cast<const uint2*>(
        qkv + static_cast<int64_t>(tok) * qkv_dim + ch0));
    float v0, v1, v2, v3;
    conv.step(x3, v0, v1, v2, v3);
    if (is_q || is_k) {
      const float sq = warp_reduce_sum(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
      const float sc =
          is_q ? (rsqrtf(sq + 1e-6f) * 0.08838834764831844f) : rsqrtf(sq + 1e-6f);
      v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
    } else if (lane == 0) {
      const int64_t ab_off = static_cast<int64_t>(tok) * total_v_heads + g_head_idx;
      g_buf[head_tok] =
          neg_exp_a * gdn_fast_softplus(__half2float(__ldg(a + ab_off)) + dt_b);
      beta_buf[head_tok] = gdn_fast_sigmoid(__half2float(__ldg(b + ab_off)));
    }
    const half2 h01 = __floats2half2_rn(v0, v1);
    const half2 h23 = __floats2half2_rn(v2, v3);
    __stcs(reinterpret_cast<uint2*>(dst_base + out_off),
           make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23)));
  }
}

// ============================================================================
// Stage 2: Native SM80 mma.m16n8k16 GQA-Shared (Q@K^T, K@K^T, cumsum, (I+A)^-1)
// ============================================================================
struct __align__(16) GdnPrepApSmemSm80 {
  union {
    struct {
      __half s_q[64][136];  // 17,408 B
      __half s_k[64][136];  // 17,408 B -> 34,816 B
    } qk;
    struct {
      float s_A[64][65];    // 16,640 B (odd stride -> 0 bank conflicts)
      union {
        __half s_p[64][72];
        float s_tmp[32][65];
      } scratch;
    } inv;
  };
  float s_g[64];
  float s_b[64];
};

__global__ __launch_bounds__(256, 2) void gdn_chunk_prep_ap_sm80_kernel(
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    float* __restrict__ g_buf, const float* __restrict__ beta_buf,
    __half* __restrict__ a_bar_out, __half* __restrict__ p_out,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_tokens,
    int32_t num_k_heads, int32_t num_v_heads) {
  __shared__ alignas(16) uint32_t sm_raw[(sizeof(GdnPrepApSmemSm80) + 3u) / 4u];
  auto& sm = *reinterpret_cast<GdnPrepApSmemSm80*>(sm_raw);

  const int32_t chunk_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t kh = static_cast<int32_t>(blockIdx.y);
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t mw = warp >> 1;  // 0..3 (16 rows each)
  const int32_t nw = warp & 1;   // 0..1 (32 cols each = 4 n8 tiles)

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  const int32_t chunk_off = chunk_idx * 64;
  if (chunk_off >= seq_len || __ldg(state_slots + seq) < 0) return;

  const int32_t chunk_len = min(64, seq_len - chunk_off);
  const int32_t chunk_tok = bos + chunk_off;
  const int32_t gqa = num_v_heads / num_k_heads;
  const int32_t vh_start = kh * gqa;
  const int64_t kh_tok_base = static_cast<int64_t>(kh) * num_tokens + chunk_tok;

  // 1. Stage Q_norm & K_norm ONCE for all V-heads sharing `kh`
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t idx = tid + i * 256;
    const int32_t r = idx >> 4;
    const int32_t c8 = (idx & 15) * 8;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    if (r < chunk_len) {
      const int64_t off = (kh_tok_base + r) * 128 + c8;
      qv = __ldg(reinterpret_cast<const uint4*>(q_norm + off));
      kv = __ldg(reinterpret_cast<const uint4*>(k_norm + off));
    }
    *reinterpret_cast<uint4*>(&sm.qk.s_q[r][c8]) = qv;
    *reinterpret_cast<uint4*>(&sm.qk.s_k[r][c8]) = kv;
  }
  __syncthreads();

  // 2. Native Ampere mma.m16n8k16: P = Q @ K^T and K2 = K @ K^T (16x32/warp)
  float p_acc[4][4];
  float k_acc[4][4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    p_acc[nb][0] = 0.f; p_acc[nb][1] = 0.f; p_acc[nb][2] = 0.f; p_acc[nb][3] = 0.f;
    k_acc[nb][0] = 0.f; k_acc[nb][1] = 0.f; k_acc[nb][2] = 0.f; k_acc[nb][3] = 0.f;
  }
  const int32_t r0 = mw * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t c_half = nw * 32;
#pragma unroll
  for (int32_t dk = 0; dk < 128; dk += 16) {
    const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r0][dk + 2 * t]);
    const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r1][dk + 2 * t]);
    const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r0][dk + 2 * t + 8]);
    const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r1][dk + 2 * t + 8]);
    const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[r0][dk + 2 * t]);
    const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[r1][dk + 2 * t]);
    const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[r0][dk + 2 * t + 8]);
    const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[r1][dk + 2 * t + 8]);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t ck = c_half + nb * 8 + g;
      const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[ck][dk + 2 * t]);
      const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[ck][dk + 2 * t + 8]);
      mma_m16n8k16_f16(p_acc[nb][0], p_acc[nb][1], p_acc[nb][2], p_acc[nb][3],
                       qa0, qa1, qa2, qa3, kb0, kb1);
      mma_m16n8k16_f16(k_acc[nb][0], k_acc[nb][1], k_acc[nb][2], k_acc[nb][3],
                       ka0, ka1, ka2, ka3, kb0, kb1);
    }
  }
  __syncthreads();

  constexpr float kLog2E = 1.44269504088896340736f;

  for (int32_t vi = 0; vi < gqa; ++vi) {
    const int32_t vh = vh_start + vi;
    const int64_t vh_tok_base = static_cast<int64_t>(vh) * num_tokens + chunk_tok;

    if (warp == 0) {
      const int32_t tr0 = lane, tr1 = lane + 32;
      float gv0 = (tr0 < chunk_len) ? __ldg(g_buf + vh_tok_base + tr0) : 0.0f;
      float gv1 = (tr1 < chunk_len) ? __ldg(g_buf + vh_tok_base + tr1) : 0.0f;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const float n0 = __shfl_up_sync(0xFFFFFFFFu, gv0, d);
        const float n1 = __shfl_up_sync(0xFFFFFFFFu, gv1, d);
        if (lane >= d) { gv0 += n0; gv1 += n1; }
      }
      gv1 += __shfl_sync(0xFFFFFFFFu, gv0, 31);
      sm.s_g[tr0] = gv0 * kLog2E;
      sm.s_g[tr1] = gv1 * kLog2E;
      if (tr0 < chunk_len) g_buf[vh_tok_base + tr0] = gv0;
      if (tr1 < chunk_len) g_buf[vh_tok_base + tr1] = gv1;
    } else if (warp == 1) {
      sm.s_b[lane] = (lane < chunk_len) ? __ldg(beta_buf + vh_tok_base + lane) : 0.0f;
      sm.s_b[lane + 32] =
          (lane + 32 < chunk_len) ? __ldg(beta_buf + vh_tok_base + lane + 32) : 0.0f;
    }
    __syncthreads();

    const float gr0 = sm.s_g[r0], gr1 = sm.s_g[r1];
    const float br0 = sm.s_b[r0], br1 = sm.s_b[r1];
    auto init_a = [&](int32_t r, int32_t c, float br, float kv, float gf) -> float {
      if (r == c) return 1.0f;
      if (r > c && r < chunk_len && c < chunk_len) return -br * kv * gf;
      return 0.0f;
    };

#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t c0 = c_half + nb * 8 + 2 * t;
      const int32_t c1 = c0 + 1;
      const float gc0 = sm.s_g[c0], gc1 = sm.s_g[c1];
      const float gf00 = (r0 >= c0) ? gdn_fast_exp2(gr0 - gc0) : 0.0f;
      const float gf01 = (r0 >= c1) ? gdn_fast_exp2(gr0 - gc1) : 0.0f;
      const float gf10 = (r1 >= c0) ? gdn_fast_exp2(gr1 - gc0) : 0.0f;
      const float gf11 = (r1 >= c1) ? gdn_fast_exp2(gr1 - gc1) : 0.0f;

      *reinterpret_cast<half2*>(&sm.inv.scratch.s_p[r0][c0]) =
          __floats2half2_rn((r0 >= c0) ? (p_acc[nb][0] * gf00) : 0.0f,
                            (r0 >= c1) ? (p_acc[nb][1] * gf01) : 0.0f);
      *reinterpret_cast<half2*>(&sm.inv.scratch.s_p[r1][c0]) =
          __floats2half2_rn((r1 >= c0) ? (p_acc[nb][2] * gf10) : 0.0f,
                            (r1 >= c1) ? (p_acc[nb][3] * gf11) : 0.0f);

      sm.inv.s_A[r0][c0] = init_a(r0, c0, br0, k_acc[nb][0], gf00);
      sm.inv.s_A[r0][c1] = init_a(r0, c1, br0, k_acc[nb][1], gf01);
      sm.inv.s_A[r1][c0] = init_a(r1, c0, br1, k_acc[nb][2], gf10);
      sm.inv.s_A[r1][c1] = init_a(r1, c1, br1, k_acc[nb][3], gf11);
    }
    __syncthreads();

#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t r = idx >> 3;
      const int32_t c0 = (idx & 7) * 8;
      if (r < chunk_len) {
        *reinterpret_cast<uint4*>(p_out + (vh_tok_base + r) * 64 + c0) =
            *reinterpret_cast<const uint4*>(&sm.inv.scratch.s_p[r][c0]);
      }
    }

    // Parallel block lower-triangular inversion (8x8 -> 16x16 -> 32x32 -> 64x64)
    {
      const int32_t base = warp * 8;
#pragma unroll
      for (int32_t i = 1; i < 8; ++i) {
        const int32_t r = base + i;
        const float a_rc = (lane < i) ? sm.inv.s_A[r][base + lane] : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int32_t m = 1; m < i; ++m) {
          const float nl = __shfl_sync(0xFFFFFFFFu, a_rc, m);
          if (lane < m) sum = __fmaf_rn(nl, sm.inv.s_A[base + m][base + lane], sum);
        }
        if (lane < i) sm.inv.s_A[r][base + lane] = a_rc + sum;
        __syncwarp(0xFFFFFFFFu);
      }
    }
    __syncthreads();

    {
      const int32_t blk = tid >> 6, lr = (tid >> 3) & 7, lc = tid & 7, b0 = blk * 16;
      float tv = sm.inv.s_A[b0 + 8 + lr][b0 + lc];
      for (int32_t m = lc + 1; m < 8; ++m) {
        tv = __fmaf_rn(sm.inv.s_A[b0 + 8 + lr][b0 + m], sm.inv.s_A[b0 + m][b0 + lc], tv);
      }
      sm.inv.scratch.s_tmp[blk * 8 + lr][lc] = tv;
      __syncthreads();
      float av = tv;
      for (int32_t m = 0; m < lr; ++m) {
        av = __fmaf_rn(sm.inv.s_A[b0 + 8 + lr][b0 + 8 + m],
                       sm.inv.scratch.s_tmp[blk * 8 + m][lc], av);
      }
      sm.inv.s_A[b0 + 8 + lr][b0 + lc] = av;
      __syncthreads();
    }

    {
      const int32_t lr = tid >> 4, lc = tid & 15;
      float t10 = sm.inv.s_A[16 + lr][lc];
      float t32 = sm.inv.s_A[48 + lr][32 + lc];
      for (int32_t m = lc + 1; m < 16; ++m) {
        t10 = __fmaf_rn(sm.inv.s_A[16 + lr][m], sm.inv.s_A[m][lc], t10);
        t32 = __fmaf_rn(sm.inv.s_A[48 + lr][32 + m], sm.inv.s_A[32 + m][32 + lc], t32);
      }
      sm.inv.scratch.s_tmp[lr][lc] = t10;
      sm.inv.scratch.s_tmp[16 + lr][lc] = t32;
      __syncthreads();
      float a10 = t10, a32 = t32;
      for (int32_t m = 0; m < lr; ++m) {
        a10 = __fmaf_rn(sm.inv.s_A[16 + lr][16 + m], sm.inv.scratch.s_tmp[m][lc], a10);
        a32 = __fmaf_rn(sm.inv.s_A[48 + lr][48 + m], sm.inv.scratch.s_tmp[16 + m][lc], a32);
      }
      sm.inv.s_A[16 + lr][lc] = a10;
      sm.inv.s_A[48 + lr][32 + lc] = a32;
      __syncthreads();
    }

    {
      const int32_t lr = tid >> 3, c_base = (tid & 7) * 4;
      float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
      for (int32_t m = c_base; m < 32; ++m) {
        const float lhs = sm.inv.s_A[32 + lr][m];
        t0 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 0], t0);
        t1 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 1], t1);
        t2 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 2], t2);
        t3 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 3], t3);
      }
      sm.inv.scratch.s_tmp[lr][c_base + 0] = t0;
      sm.inv.scratch.s_tmp[lr][c_base + 1] = t1;
      sm.inv.scratch.s_tmp[lr][c_base + 2] = t2;
      sm.inv.scratch.s_tmp[lr][c_base + 3] = t3;
      __syncthreads();
      float m0 = t0, m1 = t1, m2 = t2, m3 = t3;
      for (int32_t m = 0; m < lr; ++m) {
        const float lhs = sm.inv.s_A[32 + lr][32 + m];
        m0 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 0], m0);
        m1 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 1], m1);
        m2 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 2], m2);
        m3 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 3], m3);
      }
      sm.inv.s_A[32 + lr][c_base + 0] = m0;
      sm.inv.s_A[32 + lr][c_base + 1] = m1;
      sm.inv.s_A[32 + lr][c_base + 2] = m2;
      sm.inv.s_A[32 + lr][c_base + 3] = m3;
      __syncthreads();
    }

#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t r = idx >> 3;
      const int32_t c0 = (idx & 7) * 8;
      if (r < chunk_len) {
        auto eval_ab = [&](int32_t c) -> float {
          const float v = (r >= c && c < chunk_len) ? (sm.inv.s_A[r][c] * sm.s_b[c]) : 0.0f;
          return fminf(fmaxf(v, -65504.0f), 65504.0f);
        };
        const half2 h01 = __floats2half2_rn(eval_ab(c0 + 0), eval_ab(c0 + 1));
        const half2 h23 = __floats2half2_rn(eval_ab(c0 + 2), eval_ab(c0 + 3));
        const half2 h45 = __floats2half2_rn(eval_ab(c0 + 4), eval_ab(c0 + 5));
        const half2 h67 = __floats2half2_rn(eval_ab(c0 + 6), eval_ab(c0 + 7));
        *reinterpret_cast<uint4*>(a_bar_out + (vh_tok_base + r) * 64 + c0) =
            make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    if (vi + 1 < gqa) __syncthreads();
  }
}

// ============================================================================
// Stage 3: Native SM80 mma.m16n8k16 Chunked Recurrent State Kernel
//   8 warps (256 threads), bv=32 (4 CTAs/head) or bv=16 (8 CTAs/head for H_v<=12).
//   Persistent FP32 state H[128, 32] stays 100% in registers (16 floats/thread)!
//   Dynamic SMEM = 65.2 KiB <= 99 KiB, lmem == 0B!
// ============================================================================
struct __align__(16) GdnRecSmemSm80 {
  __half s_k[64][136];   // 17,408 B
  __half s_q[64][136];   // 17,408 B
  __half s_ap[64][72];   //  9,216 B
  __half s_v[64][40];    //  5,120 B (V -> u_raw -> vn)
  __half s_vd[64][40];   //  5,120 B (vd = A_bar @ u_raw)
  __half s_h[128][40];   // 10,240 B (scaled FP16 H_old)
  float s_gexp[64];
  float s_grev[64];
  float s_wmax[8][4];    // per-warp, per-8-col max abs of H
};

template <bool StateVK, bool UseBv16>
__global__ __launch_bounds__(256, 1) void gdn_chunk_recurrent_sm80_kernel(
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    const __half* __restrict__ v_act, const __half* __restrict__ a_bar,
    const __half* __restrict__ p_mat, const float* __restrict__ g_cum_buf,
    float* __restrict__ ssm_state, float* __restrict__ o_f32,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_tokens,
    int32_t num_k_heads, int32_t num_v_heads, int32_t vh_off,
    int32_t total_v_heads) {
  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<GdnRecSmemSm80*>(raw_smem);

  const int32_t cta_id = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t vh = UseBv16 ? (cta_id >> 3) : (cta_id >> 2);
  const int32_t col_start = UseBv16 ? ((cta_id & 7) * 16) : ((cta_id & 3) * 32);
  constexpr int32_t kBv = UseBv16 ? 16 : 32;
  constexpr int32_t kCbCnt = kBv / 8;  // 2 or 4

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t mw = warp >> 1;  // 0..3 (16 rows for 64x32 steps)
  const int32_t nw = warp & 1;   // 0..1 (16 cols for 64x32 steps)

  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    for (int32_t r = 0; r < seq_len; ++r) {
      if (tid < kBv) {
        o_f32[(static_cast<int64_t>(vh) * num_tokens + bos + r) * 128 +
              col_start + tid] = 0.0f;
      }
    }
    return;
  }

  const int32_t kh = vh / (num_v_heads / num_k_heads);
  float* st_head =
      ssm_state +
      (static_cast<int64_t>(slot) * total_v_heads + (vh_off + vh)) *
          (128LL * 128LL);

  // Load persistent FP32 state H[128, kBv] into registers (warp owns 16 K-rows x kBv V-cols)
  float h[kCbCnt][4];
  const int32_t hk0 = warp * 16 + g;
  const int32_t hk1 = hk0 + 8;
  auto rd_st = [&](int32_t kr, int32_t vc) -> float {
    const int32_t gc = col_start + vc;
    return StateVK ? __ldg(st_head + static_cast<int64_t>(gc) * 128 + kr)
                   : __ldg(st_head + static_cast<int64_t>(kr) * 128 + gc);
  };
#pragma unroll
  for (int cb = 0; cb < kCbCnt; ++cb) {
    const int32_t vc0 = cb * 8 + 2 * t;
    h[cb][0] = rd_st(hk0, vc0 + 0);
    h[cb][1] = rd_st(hk0, vc0 + 1);
    h[cb][2] = rd_st(hk1, vc0 + 0);
    h[cb][3] = rd_st(hk1, vc0 + 1);
    float wm = fmaxf(fmaxf(fabsf(h[cb][0]), fabsf(h[cb][1])),
                     fmaxf(fabsf(h[cb][2]), fabsf(h[cb][3])));
    wm = warp_reduce_max_f32(wm);
    if (lane == 0) sm.s_wmax[warp][cb] = wm;
  }
  __syncthreads();

  constexpr float kLog2E = 1.44269504088896340736f;
  const int32_t num_iters = (seq_len + 63) >> 6;

  for (int32_t i_s = 0; i_s < num_iters; ++i_s) {
    const int32_t left = bos + i_s * 64;
    const int32_t valid_len = min(64, eos - left);
    const int64_t kh_tok_base = static_cast<int64_t>(kh) * num_tokens + left;
    const int64_t vh_tok_base = static_cast<int64_t>(vh) * num_tokens + left;

    // Per-8-col dynamic scale for FP16 staging of H_old
    float s_sc[kCbCnt];
    float inv_sc[kCbCnt];
    bool has_h = false;
#pragma unroll
    for (int cb = 0; cb < kCbCnt; ++cb) {
      float qm = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) qm = fmaxf(qm, sm.s_wmax[w][cb]);
      s_sc[cb] = (qm > 1e-30f) ? (qm * (1.0f / 64.0f)) : 0.0f;
      inv_sc[cb] = (qm > 1e-30f) ? (64.0f / qm) : 0.0f;
      if (qm > 1e-30f) has_h = true;
    }

    // 1. Stage K, Q, A_bar, V, g_exp, g_rev, and scaled H_old into SMEM
    if (warp == 0) {
      const int32_t r0 = lane, r1 = lane + 32;
      const float g_last = __ldg(g_cum_buf + vh_tok_base + valid_len - 1);
      const float g0 = (r0 < valid_len) ? __ldg(g_cum_buf + vh_tok_base + r0) : g_last;
      const float g1 = (r1 < valid_len) ? __ldg(g_cum_buf + vh_tok_base + r1) : g_last;
      sm.s_gexp[r0] = gdn_fast_exp2(g0 * kLog2E);
      sm.s_gexp[r1] = gdn_fast_exp2(g1 * kLog2E);
      sm.s_grev[r0] = (r0 < valid_len) ? gdn_fast_exp2((g_last - g0) * kLog2E) : 0.0f;
      sm.s_grev[r1] = (r1 < valid_len) ? gdn_fast_exp2((g_last - g1) * kLog2E) : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t r = idx >> 4;
      const int32_t c8 = (idx & 15) * 8;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      if (r < valid_len) {
        const int64_t off = (kh_tok_base + r) * 128 + c8;
        kv = __ldg(reinterpret_cast<const uint4*>(k_norm + off));
        qv = __ldg(reinterpret_cast<const uint4*>(q_norm + off));
      }
      *reinterpret_cast<uint4*>(&sm.s_k[r][c8]) = kv;
      *reinterpret_cast<uint4*>(&sm.s_q[r][c8]) = qv;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t r = idx >> 3;
      const int32_t c8 = (idx & 7) * 8;
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (r < valid_len) {
        av = __ldg(reinterpret_cast<const uint4*>(a_bar + (vh_tok_base + r) * 64 + c8));
      }
      *reinterpret_cast<uint4*>(&sm.s_ap[r][c8]) = av;
    }
    {
      const int32_t vr = tid >> 2;
      const int32_t vc8 = (tid & 3) * 8;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (vr < valid_len && vc8 < kBv) {
        vv = __ldg(reinterpret_cast<const uint4*>(
            v_act + (vh_tok_base + vr) * 128 + col_start + vc8));
      }
      *reinterpret_cast<uint4*>(&sm.s_v[vr][vc8]) = vv;
    }
    if (has_h) {
#pragma unroll
      for (int cb = 0; cb < kCbCnt; ++cb) {
        const int32_t vc0 = cb * 8 + 2 * t;
        *reinterpret_cast<half2*>(&sm.s_h[hk0][vc0]) =
            clamp_f2h2(h[cb][0] * inv_sc[cb], h[cb][1] * inv_sc[cb]);
        *reinterpret_cast<half2*>(&sm.s_h[hk1][vc0]) =
            clamp_f2h2(h[cb][2] * inv_sc[cb], h[cb][3] * inv_sc[cb]);
      }
    }
    __syncthreads();

    // 2. u_raw[64, kBv] = V - diag(g_exp * s_sc) * (K @ s_h)
    //    4 M-warps (16 rows) x 2 N-warps (16 cols for bv=32, or 8 cols for bv=16)
    constexpr int32_t kNwCb = UseBv16 ? 1 : 2;
    const int32_t r0 = mw * 16 + g;
    const int32_t r1 = r0 + 8;
    const int32_t cb0 = nw * kNwCb;

    // Prefetch P while doing Step 2
    uint4 p_pre0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 p_pre1 = make_uint4(0u, 0u, 0u, 0u);
    {
      const int32_t pr0 = tid >> 3, pc0 = (tid & 7) * 8;
      const int32_t pr1 = (tid + 256) >> 3, pc1 = ((tid + 256) & 7) * 8;
      if (pr0 < valid_len) p_pre0 = __ldg(reinterpret_cast<const uint4*>(p_mat + (vh_tok_base + pr0) * 64 + pc0));
      if (pr1 < valid_len) p_pre1 = __ldg(reinterpret_cast<const uint4*>(p_mat + (vh_tok_base + pr1) * 64 + pc1));
    }

    if (has_h) {
      float u[kNwCb][4];
#pragma unroll
      for (int ni = 0; ni < kNwCb; ++ni) {
        u[ni][0] = 0.f; u[ni][1] = 0.f; u[ni][2] = 0.f; u[ni][3] = 0.f;
      }
#pragma unroll
      for (int dk = 0; dk < 128; dk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.s_k[r0][dk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.s_k[r1][dk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.s_k[r0][dk + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.s_k[r1][dk + 2 * t + 8]);
#pragma unroll
        for (int ni = 0; ni < kNwCb; ++ni) {
          const int32_t vc = (cb0 + ni) * 8 + g;
          const half2 bv0 = __halves2half2(sm.s_h[dk + 2 * t][vc], sm.s_h[dk + 2 * t + 1][vc]);
          const half2 bv1 = __halves2half2(sm.s_h[dk + 8 + 2 * t][vc], sm.s_h[dk + 8 + 2 * t + 1][vc]);
          mma_m16n8k16_f16(u[ni][0], u[ni][1], u[ni][2], u[ni][3],
                           a0, a1, a2, a3,
                           *reinterpret_cast<const uint32_t*>(&bv0),
                           *reinterpret_cast<const uint32_t*>(&bv1));
        }
      }
      const float ge0 = sm.s_gexp[r0], ge1 = sm.s_gexp[r1];
#pragma unroll
      for (int ni = 0; ni < kNwCb; ++ni) {
        const float sc = UseBv16 ? ((nw == 0) ? s_sc[0] : s_sc[1])
                                 : ((nw == 0) ? s_sc[ni] : s_sc[2 + ni]);
        const int32_t vc0 = (cb0 + ni) * 8 + 2 * t;
        const float2 vr0 = __half22float2(*reinterpret_cast<const half2*>(&sm.s_v[r0][vc0]));
        const float2 vr1 = __half22float2(*reinterpret_cast<const half2*>(&sm.s_v[r1][vc0]));
        *reinterpret_cast<half2*>(&sm.s_v[r0][vc0]) =
            clamp_f2h2(vr0.x - (ge0 * sc) * u[ni][0], vr0.y - (ge0 * sc) * u[ni][1]);
        *reinterpret_cast<half2*>(&sm.s_v[r1][vc0]) =
            clamp_f2h2(vr1.x - (ge1 * sc) * u[ni][2], vr1.y - (ge1 * sc) * u[ni][3]);
      }
      __syncthreads();
    }

    // 3. vd = A_bar @ u_raw, vn = diag(g_rev) * vd, and swap sm.s_ap -> P!
    float vd[kNwCb][4];
#pragma unroll
    for (int ni = 0; ni < kNwCb; ++ni) {
      vd[ni][0] = 0.f; vd[ni][1] = 0.f; vd[ni][2] = 0.f; vd[ni][3] = 0.f;
    }
#pragma unroll
    for (int ck = 0; ck < 64; ck += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r0][ck + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r1][ck + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r0][ck + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r1][ck + 2 * t + 8]);
#pragma unroll
      for (int ni = 0; ni < kNwCb; ++ni) {
        const int32_t vc = (cb0 + ni) * 8 + g;
        const half2 bv0 = __halves2half2(sm.s_v[ck + 2 * t][vc], sm.s_v[ck + 2 * t + 1][vc]);
        const half2 bv1 = __halves2half2(sm.s_v[ck + 8 + 2 * t][vc], sm.s_v[ck + 8 + 2 * t + 1][vc]);
        mma_m16n8k16_f16(vd[ni][0], vd[ni][1], vd[ni][2], vd[ni][3],
                         a0, a1, a2, a3,
                         *reinterpret_cast<const uint32_t*>(&bv0),
                         *reinterpret_cast<const uint32_t*>(&bv1));
      }
    }
    __syncthreads();
    {
      const float gr0 = sm.s_grev[r0], gr1 = sm.s_grev[r1];
#pragma unroll
      for (int ni = 0; ni < kNwCb; ++ni) {
        const int32_t vc0 = (cb0 + ni) * 8 + 2 * t;
        *reinterpret_cast<half2*>(&sm.s_vd[r0][vc0]) = clamp_f2h2(vd[ni][0], vd[ni][1]);
        *reinterpret_cast<half2*>(&sm.s_vd[r1][vc0]) = clamp_f2h2(vd[ni][2], vd[ni][3]);
        *reinterpret_cast<half2*>(&sm.s_v[r0][vc0]) = clamp_f2h2(vd[ni][0] * gr0, vd[ni][1] * gr0);
        *reinterpret_cast<half2*>(&sm.s_v[r1][vc0]) = clamp_f2h2(vd[ni][2] * gr1, vd[ni][3] * gr1);
      }
      *reinterpret_cast<uint4*>(&sm.s_ap[tid >> 3][(tid & 7) * 8]) = p_pre0;
      *reinterpret_cast<uint4*>(&sm.s_ap[(tid + 256) >> 3][((tid + 256) & 7) * 8]) = p_pre1;
    }
    __syncthreads();

    // 4. O = diag(g_exp * s_sc) * (Q @ s_h) + P @ vd -> FP32 o_f32
    float o[kNwCb][4];
#pragma unroll
    for (int ni = 0; ni < kNwCb; ++ni) {
      o[ni][0] = 0.f; o[ni][1] = 0.f; o[ni][2] = 0.f; o[ni][3] = 0.f;
    }
    if (has_h) {
#pragma unroll
      for (int dk = 0; dk < 128; dk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.s_q[r0][dk + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.s_q[r1][dk + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.s_q[r0][dk + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.s_q[r1][dk + 2 * t + 8]);
#pragma unroll
        for (int ni = 0; ni < kNwCb; ++ni) {
          const int32_t vc = (cb0 + ni) * 8 + g;
          const half2 bv0 = __halves2half2(sm.s_h[dk + 2 * t][vc], sm.s_h[dk + 2 * t + 1][vc]);
          const half2 bv1 = __halves2half2(sm.s_h[dk + 8 + 2 * t][vc], sm.s_h[dk + 8 + 2 * t + 1][vc]);
          mma_m16n8k16_f16(o[ni][0], o[ni][1], o[ni][2], o[ni][3],
                           a0, a1, a2, a3,
                           *reinterpret_cast<const uint32_t*>(&bv0),
                           *reinterpret_cast<const uint32_t*>(&bv1));
        }
      }
      const float ge0 = sm.s_gexp[r0], ge1 = sm.s_gexp[r1];
#pragma unroll
      for (int ni = 0; ni < kNwCb; ++ni) {
        const float sc = UseBv16 ? ((nw == 0) ? s_sc[0] : s_sc[1])
                                 : ((nw == 0) ? s_sc[ni] : s_sc[2 + ni]);
        o[ni][0] *= ge0 * sc; o[ni][1] *= ge0 * sc;
        o[ni][2] *= ge1 * sc; o[ni][3] *= ge1 * sc;
      }
    }
#pragma unroll
    for (int ck = 0; ck < 64; ck += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r0][ck + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r1][ck + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r0][ck + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.s_ap[r1][ck + 2 * t + 8]);
#pragma unroll
      for (int ni = 0; ni < kNwCb; ++ni) {
        const int32_t vc = (cb0 + ni) * 8 + g;
        const half2 bv0 = __halves2half2(sm.s_vd[ck + 2 * t][vc], sm.s_vd[ck + 2 * t + 1][vc]);
        const half2 bv1 = __halves2half2(sm.s_vd[ck + 8 + 2 * t][vc], sm.s_vd[ck + 8 + 2 * t + 1][vc]);
        mma_m16n8k16_f16(o[ni][0], o[ni][1], o[ni][2], o[ni][3],
                         a0, a1, a2, a3,
                         *reinterpret_cast<const uint32_t*>(&bv0),
                         *reinterpret_cast<const uint32_t*>(&bv1));
      }
    }
#pragma unroll
    for (int ni = 0; ni < kNwCb; ++ni) {
      const int32_t vc0 = (cb0 + ni) * 8 + 2 * t;
      if (r0 < valid_len) {
        __stcs(reinterpret_cast<float2*>(o_f32 + (vh_tok_base + r0) * 128 + col_start + vc0),
               make_float2(o[ni][0], o[ni][1]));
      }
      if (r1 < valid_len) {
        __stcs(reinterpret_cast<float2*>(o_f32 + (vh_tok_base + r1) * 128 + col_start + vc0),
               make_float2(o[ni][2], o[ni][3]));
      }
    }

    // 5. H_new[128, kBv] = g_exp[63] * H_old + K^T[128, 64] @ vn[64, kBv]
    const float g_last_exp = sm.s_gexp[63];
#pragma unroll
    for (int cb = 0; cb < kCbCnt; ++cb) {
      h[cb][0] *= g_last_exp; h[cb][1] *= g_last_exp;
      h[cb][2] *= g_last_exp; h[cb][3] *= g_last_exp;
    }
#pragma unroll
    for (int ck = 0; ck < 64; ck += 16) {
      const half2 ka0 = __halves2half2(sm.s_k[ck + 2 * t][hk0], sm.s_k[ck + 2 * t + 1][hk0]);
      const half2 ka1 = __halves2half2(sm.s_k[ck + 2 * t][hk1], sm.s_k[ck + 2 * t + 1][hk1]);
      const half2 ka2 = __halves2half2(sm.s_k[ck + 8 + 2 * t][hk0], sm.s_k[ck + 8 + 2 * t + 1][hk0]);
      const half2 ka3 = __halves2half2(sm.s_k[ck + 8 + 2 * t][hk1], sm.s_k[ck + 8 + 2 * t + 1][hk1]);
#pragma unroll
      for (int cb = 0; cb < kCbCnt; ++cb) {
        const int32_t vc = cb * 8 + g;
        const half2 bv0 = __halves2half2(sm.s_v[ck + 2 * t][vc], sm.s_v[ck + 2 * t + 1][vc]);
        const half2 bv1 = __halves2half2(sm.s_v[ck + 8 + 2 * t][vc], sm.s_v[ck + 8 + 2 * t + 1][vc]);
        mma_m16n8k16_f16(h[cb][0], h[cb][1], h[cb][2], h[cb][3],
                         *reinterpret_cast<const uint32_t*>(&ka0),
                         *reinterpret_cast<const uint32_t*>(&ka1),
                         *reinterpret_cast<const uint32_t*>(&ka2),
                         *reinterpret_cast<const uint32_t*>(&ka3),
                         *reinterpret_cast<const uint32_t*>(&bv0),
                         *reinterpret_cast<const uint32_t*>(&bv1));
      }
    }
    if (i_s + 1 < num_iters) {
#pragma unroll
      for (int cb = 0; cb < kCbCnt; ++cb) {
        float wm = fmaxf(fmaxf(fabsf(h[cb][0]), fabsf(h[cb][1])),
                         fmaxf(fabsf(h[cb][2]), fabsf(h[cb][3])));
        wm = warp_reduce_max_f32(wm);
        if (lane == 0) sm.s_wmax[warp][cb] = wm;
      }
      __syncthreads();
    }
  }

  // Write final FP32 H state back to ssm_state
  auto wr_st = [&](int32_t kr, int32_t vc, float val) {
    const int32_t gc = col_start + vc;
    if constexpr (StateVK) {
      st_head[static_cast<int64_t>(gc) * 128 + kr] = val;
    } else {
      st_head[static_cast<int64_t>(kr) * 128 + gc] = val;
    }
  };
#pragma unroll
  for (int cb = 0; cb < kCbCnt; ++cb) {
    const int32_t vc0 = cb * 8 + 2 * t;
    wr_st(hk0, vc0 + 0, h[cb][0]);
    wr_st(hk0, vc0 + 1, h[cb][1]);
    wr_st(hk1, vc0 + 0, h[cb][2]);
    wr_st(hk1, vc0 + 1, h[cb][3]);
  }
}

// ============================================================================
// Stage 4: Streaming Gated RMSNorm (FP32 o_f32 -> FP16 output)
// ============================================================================
__global__ __launch_bounds__(128, 8) void gdn_chunk_gated_rmsnorm_sm80_kernel(
    const float* __restrict__ o_f32, const __half* __restrict__ z,
    const __half* __restrict__ norm_weight, __half* __restrict__ output,
    int32_t num_tokens, int32_t vh_off, int32_t total_v_heads, float rms_eps,
    bool gemma_norm) {
  const int32_t tok = (static_cast<int32_t>(blockIdx.x) << 2) +
                      (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t vh = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (tok >= num_tokens) return;

  const int64_t o_off = (static_cast<int64_t>(vh) * num_tokens + tok) * 128 + lane * 4;
  const int64_t z_off =
      (static_cast<int64_t>(tok) * total_v_heads + (vh_off + vh)) * 128 + lane * 4;

  const float4 ov_f = __ldcs(reinterpret_cast<const float4*>(o_f32 + o_off));
  const uint2 zv = __ldcs(reinterpret_cast<const uint2*>(z + z_off));
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(norm_weight + lane * 4));

  const float sq = warp_reduce_sum(
      fmaf(ov_f.x, ov_f.x, fmaf(ov_f.y, ov_f.y, fmaf(ov_f.z, ov_f.z, ov_f.w * ov_f.w))));
  const bool is_sigmoid = (rms_eps < 0.0f);
  const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
  const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps_abs));

  const float2 z01 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
  const float2 z23 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));
  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
  const float bias = gemma_norm ? 1.0f : 0.0f;

  const float g0 = is_sigmoid ? gdn_fast_sigmoid(z01.x) : gdn_fast_silu(z01.x);
  const float g1 = is_sigmoid ? gdn_fast_sigmoid(z01.y) : gdn_fast_silu(z01.y);
  const float g2 = is_sigmoid ? gdn_fast_sigmoid(z23.x) : gdn_fast_silu(z23.x);
  const float g3 = is_sigmoid ? gdn_fast_sigmoid(z23.y) : gdn_fast_silu(z23.y);

  const half2 o01 = __floats2half2_rn((ov_f.x * rstd) * (w01.x + bias) * g0,
                                      (ov_f.y * rstd) * (w01.y + bias) * g1);
  const half2 o23 = __floats2half2_rn((ov_f.z * rstd) * (w23.x + bias) * g2,
                                      (ov_f.w * rstd) * (w23.y + bias) * g3);
  __stcs(reinterpret_cast<uint2*>(output + z_off),
         make_uint2(*reinterpret_cast<const uint32_t*>(&o01),
                    *reinterpret_cast<const uint32_t*>(&o23)));
}

inline size_t gdn_align256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

struct GdnChunkWsSm80 {
  __half* q_norm;
  __half* k_norm;
  __half* v_act;
  float* o_f32;
  __half* a_bar_buf;
  __half* p_buf;
  float* g_buf;
  float* beta_buf;
  size_t total_bytes;
};

inline GdnChunkWsSm80 layout_gdn_ws_sm80(void* base, int32_t num_tokens,
                                         int32_t num_k_heads, int32_t num_v_heads) {
  GdnChunkWsSm80 ws{};
  auto* p = static_cast<uint8_t*>(base);
  size_t off = 0;
  const size_t qk_bytes = gdn_align256(static_cast<size_t>(num_k_heads) * num_tokens * 128u * 2u);
  const size_t v_bytes  = gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 128u * 2u);
  const size_t o_bytes  = gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 128u * 4u);
  const size_t ap_bytes = gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 64u * 2u);
  const size_t gb_bytes = gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 4u);
  ws.q_norm    = reinterpret_cast<__half*>(p + off); off += qk_bytes;
  ws.k_norm    = reinterpret_cast<__half*>(p + off); off += qk_bytes;
  ws.v_act     = reinterpret_cast<__half*>(p + off); off += v_bytes;
  ws.o_f32     = reinterpret_cast<float*>(p + off);  off += o_bytes;
  ws.a_bar_buf = reinterpret_cast<__half*>(p + off); off += ap_bytes;
  ws.p_buf     = reinterpret_cast<__half*>(p + off); off += ap_bytes;
  ws.g_buf     = reinterpret_cast<float*>(p + off);  off += gb_bytes;
  ws.beta_buf  = reinterpret_cast<float*>(p + off);  off += gb_bytes;
  ws.total_bytes = off;
  return ws;
}

template <bool StateVK>
OnecatStatus try_launch_gdn_chunk_prefill_sm80_impl(const OnecatGdnStepDesc* desc,
                                                    int target_dev,
                                                    cudaStream_t cu_stream,
                                                    bool* ran_chunked_wy) {
  *ran_chunked_wy = false;
  if (!desc || !desc->workspace || desc->num_tokens <= 0 ||
      desc->k_head_dim != 128 || desc->v_head_dim != 128 ||
      desc->num_k_heads <= 0 || desc->num_v_heads <= 0 ||
      (desc->num_v_heads % desc->num_k_heads) != 0) {
    return ONECAT_OK;
  }
  const int32_t gqa = desc->num_v_heads / desc->num_k_heads;
  int32_t kh_step = desc->num_k_heads;
  while (kh_step > 0) {
    const GdnChunkWsSm80 probe =
        layout_gdn_ws_sm80(desc->workspace, desc->num_tokens, kh_step, kh_step * gqa);
    if (desc->workspace_bytes >= probe.total_bytes) break;
    kh_step >>= 1;
  }
  if (kh_step <= 0) return ONECAT_OK;
  *ran_chunked_wy = true;

  const auto* qkv_ptr = static_cast<const __half*>(desc->qkv);
  const auto* z_ptr   = static_cast<const __half*>(desc->z);
  const auto* b_ptr   = static_cast<const __half*>(desc->b);
  const auto* a_ptr   = static_cast<const __half*>(desc->a);
  const auto* cw_ptr  = static_cast<const __half*>(desc->conv_weight);
  const auto* cb_ptr  = static_cast<const __half*>(desc->conv_bias);
  const auto* alog    = static_cast<const float*>(desc->a_log);
  const auto* nw_ptr  = static_cast<const __half*>(desc->norm_weight);
  const auto* cst_ro  = static_cast<const __half*>(desc->conv_state);
  auto* ssm_ptr       = static_cast<float*>(desc->ssm_state);
  auto* out_ptr       = static_cast<__half*>(desc->output);

  constexpr size_t kRecSmem = sizeof(GdnRecSmemSm80);
  static std::mutex rec_mu;
  static std::atomic<uint32_t> rec_mask{0u};
  int cur_dev = target_dev;
  if (cur_dev < 0) cudaGetDevice(&cur_dev);
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((rec_mask.load(std::memory_order_acquire) & dev_bit) == 0u) {
    std::lock_guard<std::mutex> lock(rec_mu);
    if ((rec_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
      auto set_s = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kRecSmem));
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      };
      set_s(reinterpret_cast<const void*>(gdn_chunk_recurrent_sm80_kernel<StateVK, false>));
      set_s(reinterpret_cast<const void*>(gdn_chunk_recurrent_sm80_kernel<StateVK, true>));
      rec_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }

  const int32_t max_chunks = (desc->num_tokens + 63) / 64;
  for (int32_t kh_off = 0; kh_off < desc->num_k_heads; kh_off += kh_step) {
    const int32_t kh_cnt = std::min(kh_step, desc->num_k_heads - kh_off);
    const int32_t vh_off = kh_off * gqa;
    const int32_t vh_cnt = kh_cnt * gqa;
    const GdnChunkWsSm80 ws =
        layout_gdn_ws_sm80(desc->workspace, desc->num_tokens, kh_cnt, vh_cnt);

    const dim3 prep_qkv_grid(
        static_cast<unsigned>((desc->num_tokens + 15) / 16),
        static_cast<unsigned>(2 * kh_cnt + vh_cnt));
    gdn_chunk_prep_qkv_gate_sm80_kernel<<<prep_qkv_grid, 128, 0, cu_stream>>>(
        qkv_ptr, b_ptr, a_ptr, cw_ptr, cb_ptr, alog, desc->dt_bias, cst_ro,
        desc->state_slots, desc->query_start_loc, ws.q_norm, ws.k_norm, ws.v_act,
        ws.g_buf, ws.beta_buf, desc->num_seqs, desc->num_tokens,
        desc->num_k_heads, desc->num_v_heads, kh_off, kh_cnt,
        desc->dt_bias_fp32);
    OnecatStatus st1 = onecat::detail::check_cuda(cudaGetLastError(), "gdn_sm80_prep_qkv");
    if (st1 != ONECAT_OK) return st1;

    const dim3 prep_ap_grid(static_cast<unsigned>(max_chunks),
                            static_cast<unsigned>(kh_cnt),
                            static_cast<unsigned>(desc->num_seqs));
    gdn_chunk_prep_ap_sm80_kernel<<<prep_ap_grid, 256, 0, cu_stream>>>(
        ws.q_norm, ws.k_norm, ws.g_buf, ws.beta_buf, ws.a_bar_buf, ws.p_buf,
        desc->state_slots, desc->query_start_loc, desc->num_tokens, kh_cnt,
        vh_cnt);
    OnecatStatus st2 = onecat::detail::check_cuda(cudaGetLastError(), "gdn_sm80_prep_ap");
    if (st2 != ONECAT_OK) return st2;

    if (desc->num_seqs == 1 && vh_cnt <= 12) {
      const dim3 rec_grid(static_cast<unsigned>(vh_cnt * 8), 1u);
      gdn_chunk_recurrent_sm80_kernel<StateVK, true><<<rec_grid, 256, kRecSmem, cu_stream>>>(
          ws.q_norm, ws.k_norm, ws.v_act, ws.a_bar_buf, ws.p_buf, ws.g_buf,
          ssm_ptr, ws.o_f32, desc->state_slots, desc->query_start_loc,
          desc->num_tokens, kh_cnt, vh_cnt, vh_off, desc->num_v_heads);
    } else {
      const dim3 rec_grid(static_cast<unsigned>(vh_cnt * 4),
                          static_cast<unsigned>(desc->num_seqs));
      gdn_chunk_recurrent_sm80_kernel<StateVK, false><<<rec_grid, 256, kRecSmem, cu_stream>>>(
          ws.q_norm, ws.k_norm, ws.v_act, ws.a_bar_buf, ws.p_buf, ws.g_buf,
          ssm_ptr, ws.o_f32, desc->state_slots, desc->query_start_loc,
          desc->num_tokens, kh_cnt, vh_cnt, vh_off, desc->num_v_heads);
    }
    OnecatStatus st3 = onecat::detail::check_cuda(cudaGetLastError(), "gdn_sm80_recurrent");
    if (st3 != ONECAT_OK) return st3;

    const dim3 rms_grid(static_cast<unsigned>((desc->num_tokens + 3) / 4),
                        static_cast<unsigned>(vh_cnt));
    gdn_chunk_gated_rmsnorm_sm80_kernel<<<rms_grid, 128, 0, cu_stream>>>(
        ws.o_f32, z_ptr, nw_ptr, out_ptr, desc->num_tokens, vh_off,
        desc->num_v_heads, desc->rms_eps, desc->gemma_norm);
    OnecatStatus st4 = onecat::detail::check_cuda(cudaGetLastError(), "gdn_sm80_rmsnorm");
    if (st4 != ONECAT_OK) return st4;
  }
  return ONECAT_OK;
}

// ============================================================================
// SM80 4-CTA/Head Split-V GDN Decode (K=128, V=128, seq_len==1):
// Eliminates the 216+40 A100 wave-tail cliff on C=4/8 (128/256 heads):
//   - C=4 (128 heads) -> 512 CTAs x 128T at 8 CTAs/SM = 1 single wave!
//   - C=8 (256 heads) -> 1024 CTAs x 128T at 8 CTAs/SM = 95% wave efficiency!
// Bit-for-bit identical FP32 arithmetic to gdn_fused_delta_vec4_128_kernel.
// ============================================================================

static __device__ __forceinline__ float4 gdn_ld_cs_f4(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

static __device__ __forceinline__ void gdn_st_cs_f4(float4* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

struct GdnState4x8Sm80 {
  float4 r0, r1, r2, r3, r4, r5, r6, r7;
  __device__ __forceinline__ void load(const float4* __restrict__ base) {
    r0 = gdn_ld_cs_f4(base + 0 * 32); r1 = gdn_ld_cs_f4(base + 1 * 32);
    r2 = gdn_ld_cs_f4(base + 2 * 32); r3 = gdn_ld_cs_f4(base + 3 * 32);
    r4 = gdn_ld_cs_f4(base + 4 * 32); r5 = gdn_ld_cs_f4(base + 5 * 32);
    r6 = gdn_ld_cs_f4(base + 6 * 32); r7 = gdn_ld_cs_f4(base + 7 * 32);
  }
  __device__ __forceinline__ void store(float4* __restrict__ base) const {
    gdn_st_cs_f4(base + 0 * 32, r0); gdn_st_cs_f4(base + 1 * 32, r1);
    gdn_st_cs_f4(base + 2 * 32, r2); gdn_st_cs_f4(base + 3 * 32, r3);
    gdn_st_cs_f4(base + 4 * 32, r4); gdn_st_cs_f4(base + 5 * 32, r5);
    gdn_st_cs_f4(base + 6 * 32, r6); gdn_st_cs_f4(base + 7 * 32, r7);
  }
  __device__ __forceinline__ float4 decay_and_kv_dot(
      float decay, const float* __restrict__ k_smem) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto step = [&](float4& r, float kv) {
      r.x *= decay; acc.x = fmaf(r.x, kv, acc.x);
      r.y *= decay; acc.y = fmaf(r.y, kv, acc.y);
      r.z *= decay; acc.z = fmaf(r.z, kv, acc.z);
      r.w *= decay; acc.w = fmaf(r.w, kv, acc.w);
    };
    step(r0, k_smem[0]); step(r1, k_smem[1]);
    step(r2, k_smem[2]); step(r3, k_smem[3]);
    step(r4, k_smem[4]); step(r5, k_smem[5]);
    step(r6, k_smem[6]); step(r7, k_smem[7]);
    return acc;
  }
  __device__ __forceinline__ float4 update_and_q_dot(
      float4 delta, const float* __restrict__ k_smem,
      const float* __restrict__ q_smem) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto step = [&](float4& r, float kv, float qv) {
      r.x = fmaf(kv, delta.x, r.x); acc.x = fmaf(r.x, qv, acc.x);
      r.y = fmaf(kv, delta.y, r.y); acc.y = fmaf(r.y, qv, acc.y);
      r.z = fmaf(kv, delta.z, r.z); acc.z = fmaf(r.z, qv, acc.z);
      r.w = fmaf(kv, delta.w, r.w); acc.w = fmaf(r.w, qv, acc.w);
    };
    step(r0, k_smem[0], q_smem[0]); step(r1, k_smem[1], q_smem[1]);
    step(r2, k_smem[2], q_smem[2]); step(r3, k_smem[3], q_smem[3]);
    step(r4, k_smem[4], q_smem[4]); step(r5, k_smem[5], q_smem[5]);
    step(r6, k_smem[6], q_smem[6]); step(r7, k_smem[7], q_smem[7]);
    return acc;
  }
};

__global__ __launch_bounds__(128, 8) void gdn_decode_splitv4_128_sm80_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ b,
    const __half* __restrict__ a, const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ conv_state_ro,
    float* __restrict__ ssm_state, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, float4* __restrict__ ws_o_f4,
    int32_t num_k_heads, int32_t num_v_heads, bool dt_bias_fp32) {
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_k[128];
  __shared__ __align__(16) float s_v[128];
  __shared__ __align__(16) float4 s_reduce[16][8];
  __shared__ float s_q_warp[4];
  __shared__ float s_k_warp[4];
  __shared__ float s_scalars[2];
  __shared__ int32_t s_meta[4];  // [0]=bos, [1]=seq_len, [2]=slot, [3]=kh

  const int32_t vh = static_cast<int32_t>(blockIdx.x) >> 2;
  const int32_t v_qtr = static_cast<int32_t>(blockIdx.x) & 3;
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_group = tid >> 3;   // 0..15 (8 K-rows each)
  const int32_t v4_loc = tid & 7;     // 0..7 (8 float4 = 32 V-cols = 128B line!)
  const int32_t v4 = v_qtr * 8 + v4_loc;

  if (tid == 0) {
    const int32_t bos = query_start_loc[seq];
    const int32_t slen = query_start_loc[seq + 1] - bos;
    const int32_t slot = state_slots[seq];
    s_meta[0] = bos;
    s_meta[1] = slen;
    s_meta[2] = slot;
    s_meta[3] = vh / (num_v_heads / num_k_heads);
    if (slen > 0 && slot >= 0) {
      const float neg_exp_a = -expf(__ldg(a_log + vh));
      const float dt_b =
          dt_bias_fp32
              ? __ldg(static_cast<const float*>(dt_bias) + vh)
              : __half2float(__ldg(static_cast<const __half*>(dt_bias) + vh));
      const float a_val = __half2float(__ldg(a + static_cast<int64_t>(bos) * num_v_heads + vh));
      const float b_val = __half2float(__ldg(b + static_cast<int64_t>(bos) * num_v_heads + vh));
      s_scalars[0] = expf(neg_exp_a * softplus_f32(a_val + dt_b));
      s_scalars[1] = sigmoid_f32(b_val);
    }
  }
  __syncthreads();

  if (s_meta[1] <= 0) return;
  const int64_t tok = static_cast<int64_t>(s_meta[0]);
  if (s_meta[2] < 0) {
    if (k_group == 0) {
      ws_o_f4[(tok * num_v_heads + vh) * 32 + v4] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }

  // Issue 128B-coalesced streaming state load BEFORE Conv1D so HBM latency hides!
  GdnState4x8Sm80 st;
  const int32_t st_off = (k_group << 8) + v4;
  float4* st_ptr = reinterpret_cast<float4*>(ssm_state) +
                   (static_cast<int64_t>(s_meta[2]) * num_v_heads + vh) * 4096 +
                   st_off;
  st.load(st_ptr);

  const int32_t kh = s_meta[3];
  const int32_t q_dim = num_k_heads * 128;
  const int32_t qkv_dim = 2 * q_dim + num_v_heads * 128;
  const int64_t conv_slot_off = static_cast<int64_t>(s_meta[2]) * qkv_dim * 3;
  const __half* qkv_row = qkv + tok * qkv_dim;
  auto conv_step = [&](int32_t ch, float x) -> float {
    const __half* cw = conv_weight + static_cast<int64_t>(ch) * 4;
    const __half* cs = conv_state_ro + conv_slot_off + static_cast<int64_t>(ch) * 3;
    float acc = (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + ch)) : 0.0f;
    acc = fmaf(x, __half2float(__ldg(cw + 3)), acc);
    acc = fmaf(__half2float(__ldg(cs + 2)), __half2float(__ldg(cw + 2)), acc);
    acc = fmaf(__half2float(__ldg(cs + 1)), __half2float(__ldg(cw + 1)), acc);
    acc = fmaf(__half2float(__ldg(cs + 0)), __half2float(__ldg(cw + 0)), acc);
    return silu_f32(acc);
  };

  const int32_t q_ch = kh * 128 + tid;
  const float q_act = conv_step(q_ch, __half2float(__ldg(qkv_row + q_ch)));
  s_q[tid] = q_act;
  const float q_wsq = warp_reduce_sum(q_act * q_act);
  if (lane == 0) s_q_warp[warp] = q_wsq;

  const int32_t k_ch = q_dim + kh * 128 + tid;
  const float k_act = conv_step(k_ch, __half2float(__ldg(qkv_row + k_ch)));
  s_k[tid] = k_act;
  const float k_wsq = warp_reduce_sum(k_act * k_act);
  if (lane == 0) s_k_warp[warp] = k_wsq;

  const int32_t v_ch = 2 * q_dim + vh * 128 + tid;
  s_v[tid] = conv_step(v_ch, __half2float(__ldg(qkv_row + v_ch)));
  __syncthreads();

  constexpr float kInvSqrtK = 0.08838834764831845f;
  const float q_sq_tot = s_q_warp[0] + s_q_warp[1] + s_q_warp[2] + s_q_warp[3];
  const float k_sq_tot = s_k_warp[0] + s_k_warp[1] + s_k_warp[2] + s_k_warp[3];
  s_q[tid] *= rsqrtf(q_sq_tot + 1e-6f) * kInvSqrtK;
  s_k[tid] *= rsqrtf(k_sq_tot + 1e-6f);
  __syncthreads();

  const int32_t k_base = k_group * 8;
  s_reduce[k_group][v4_loc] = st.decay_and_kv_dot(s_scalars[0], &s_k[k_base]);
  __syncthreads();

  float4 kv_mem = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 2
  for (int g = 0; g < 16; ++g) {
    const float4 pg = s_reduce[g][v4_loc];
    kv_mem.x += pg.x; kv_mem.y += pg.y; kv_mem.z += pg.z; kv_mem.w += pg.w;
  }
  {
    const float beta = s_scalars[1];
    const float4 v_vec = reinterpret_cast<const float4*>(s_v)[v4];
    kv_mem.x = (v_vec.x - kv_mem.x) * beta;
    kv_mem.y = (v_vec.y - kv_mem.y) * beta;
    kv_mem.z = (v_vec.z - kv_mem.z) * beta;
    kv_mem.w = (v_vec.w - kv_mem.w) * beta;
  }
  const float4 p_o = st.update_and_q_dot(kv_mem, &s_k[k_base], &s_q[k_base]);
  __syncthreads();
  s_reduce[k_group][v4_loc] = p_o;
  st.store(st_ptr);
  __syncthreads();

  if (k_group == 0) {
    float4 o_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 2
    for (int g = 0; g < 16; ++g) {
      const float4 po = s_reduce[g][v4_loc];
      o_v.x += po.x; o_v.y += po.y; o_v.z += po.z; o_v.w += po.w;
    }
    ws_o_f4[(tok * num_v_heads + vh) * 32 + v4] = o_v;
  }
}

__global__ __launch_bounds__(32, 32) void gdn_decode_splitv_rmsnorm_128_sm80_kernel(
    const float4* __restrict__ ws_o_f4, const __half* __restrict__ z,
    const __half* __restrict__ norm_weight,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_v_heads, float rms_eps, bool gemma_norm) {
  const int32_t vh = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t v4 = static_cast<int32_t>(threadIdx.x);
  const int32_t bos = query_start_loc[seq];
  if (query_start_loc[seq + 1] <= bos) return;
  const int64_t tok = static_cast<int64_t>(bos);
  const int64_t z_off = tok * (num_v_heads * 128) + vh * 128 + v4 * 4;
  if (state_slots[seq] < 0) {
    *reinterpret_cast<uint2*>(output + z_off) = make_uint2(0u, 0u);
    return;
  }
  float4 o_v = ws_o_f4[(tok * num_v_heads + vh) * 32 + v4];
  const float o_sq =
      fmaf(o_v.x, o_v.x, fmaf(o_v.y, o_v.y, fmaf(o_v.z, o_v.z, o_v.w * o_v.w)));
  const float o_sq_tot = warp_reduce_sum(o_sq);
  const bool is_sigmoid = (rms_eps < 0.0f);
  const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
  const float rstd = rsqrtf(o_sq_tot * (1.0f / 128.0f) + eps_abs);
  const uint2 nw_pack = *reinterpret_cast<const uint2*>(norm_weight + v4 * 4);
  const float2 nw01 = __half22float2(*reinterpret_cast<const __half2*>(&nw_pack.x));
  const float2 nw23 = __half22float2(*reinterpret_cast<const __half2*>(&nw_pack.y));
  const float gb = gemma_norm ? 1.0f : 0.0f;
  const uint2 z_pack = *reinterpret_cast<const uint2*>(z + z_off);
  auto gate_fn = [&](float zv) {
    return is_sigmoid ? (1.0f / (1.0f + __expf(-zv))) : silu_f32(zv);
  };
  const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&z_pack.x));
  const __half2 h01 = __floats2half2_rn(
      (o_v.x * rstd) * (nw01.x + gb) * gate_fn(z01.x),
      (o_v.y * rstd) * (nw01.y + gb) * gate_fn(z01.y));
  const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&z_pack.y));
  const __half2 h23 = __floats2half2_rn(
      (o_v.z * rstd) * (nw23.x + gb) * gate_fn(z23.x),
      (o_v.w * rstd) * (nw23.y + gb) * gate_fn(z23.y));
  *reinterpret_cast<uint2*>(output + z_off) = make_uint2(
      *reinterpret_cast<const uint32_t*>(&h01),
      *reinterpret_cast<const uint32_t*>(&h23));
}

}  // namespace

namespace onecat::gdn_detail {

OnecatStatus try_launch_gdn_decode_splitv_sm80(const OnecatGdnStepDesc* desc,
                                               cudaStream_t cu_stream,
                                               bool* ran_splitv) {
  *ran_splitv = false;
  const int32_t total_heads = desc->num_v_heads * desc->num_seqs;
  const size_t need_bytes =
      static_cast<size_t>(desc->num_tokens) * desc->num_v_heads * 128u * sizeof(float);
  // Activate in A100 wave-tail zones (C=4: 128 heads -> 512 CTAs; C=8: 256 -> 1024 CTAs)
  if (total_heads < 120 || total_heads > 320 || desc->workspace_bytes < need_bytes) {
    return ONECAT_OK;
  }
  const dim3 g1(static_cast<unsigned>(desc->num_v_heads * 4),
                static_cast<unsigned>(desc->num_seqs));
  gdn_decode_splitv4_128_sm80_kernel<<<g1, 128, 0, cu_stream>>>(
      static_cast<const __half*>(desc->qkv),
      static_cast<const __half*>(desc->b),
      static_cast<const __half*>(desc->a),
      static_cast<const __half*>(desc->conv_weight),
      static_cast<const __half*>(desc->conv_bias),
      static_cast<const float*>(desc->a_log), desc->dt_bias,
      static_cast<const __half*>(desc->conv_state),
      static_cast<float*>(desc->ssm_state), desc->state_slots,
      desc->query_start_loc, static_cast<float4*>(desc->workspace),
      desc->num_k_heads, desc->num_v_heads, desc->dt_bias_fp32);
  OnecatStatus st1 = onecat::detail::check_cuda(
      cudaGetLastError(), "gdn_decode_splitv4_128_sm80");
  if (st1 != ONECAT_OK) return st1;
  const dim3 g2(static_cast<unsigned>(desc->num_v_heads),
                static_cast<unsigned>(desc->num_seqs));
  gdn_decode_splitv_rmsnorm_128_sm80_kernel<<<g2, 32, 0, cu_stream>>>(
      static_cast<const float4*>(desc->workspace),
      static_cast<const __half*>(desc->z),
      static_cast<const __half*>(desc->norm_weight), desc->state_slots,
      desc->query_start_loc, static_cast<__half*>(desc->output),
      desc->num_v_heads, desc->rms_eps, desc->gemma_norm);
  OnecatStatus st2 = onecat::detail::check_cuda(
      cudaGetLastError(), "gdn_decode_splitv_rmsnorm_128_sm80");
  if (st2 != ONECAT_OK) return st2;
  *ran_splitv = true;
  return ONECAT_OK;
}

bool takes_short_prompts(bool) { return false; }

OnecatStatus try_launch_gdn_chunk_prefill(const OnecatGdnStepDesc* desc,
                                          int target_dev,
                                          cudaStream_t cu_stream,
                                          bool state_vk,
                                          bool* ran_chunked_wy) {
  if (state_vk) {
    return try_launch_gdn_chunk_prefill_sm80_impl<true>(desc, target_dev,
                                                        cu_stream, ran_chunked_wy);
  }
  return try_launch_gdn_chunk_prefill_sm80_impl<false>(desc, target_dev,
                                                       cu_stream, ran_chunked_wy);
}

}  // namespace onecat::gdn_detail

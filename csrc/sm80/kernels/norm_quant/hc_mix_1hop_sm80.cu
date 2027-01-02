// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 4-Stream HyperConnection (mHC) RMSNorm,
// Combine, Mix Epilogue, Down-SiLU-Inj, Up-Mix, Packed M8, 1-Hop & 5-Way Concat.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_norm_quant.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;

// ============================================================================
// 1. HC RMSNorm (+ optional fused inj_logits = x_normed @ w_inj^T)
// ============================================================================

__global__ __launch_bounds__(256, 4) void hc_rms_norm_sm80_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    const half* __restrict__ w_inj, half* __restrict__ output,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size, float eps, bool per_branch_weight) {
  __shared__ float s_w[8];
  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t total = num_tokens * hc_count;
  if (stream_idx >= total) return;
  const int32_t tok = stream_idx / hc_count;
  const int32_t br = stream_idx % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const half* xp = x + static_cast<size_t>(stream_idx) * hidden_size;
  half* op = output + static_cast<size_t>(stream_idx) * hidden_size;
  const half* wp = per_branch_weight
                       ? (weight + static_cast<size_t>(br) * hidden_size)
                       : weight;

  float sq = 0.0f;
  for (int d = tid; d < hidden_size; d += 256) {
    const float v = __half2float(__ldg(xp + d));
    sq = fmaf(v, v, sq);
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) sum += s_w[w];
  const float rstd = rsqrtf(sum / static_cast<float>(hidden_size) + eps);

  for (int d = tid; d < hidden_size; d += 256) {
    const float nv = __half2float(__ldg(xp + d)) * rstd * (1.0f + __half2float(__ldg(wp + d)));
    op[d] = __float2half(nv);
  }
  __syncthreads();

  // Optional fused inj projection: w_inj is [hc_count, hc_count * hidden_size]
  if (w_inj != nullptr && out_inj != nullptr) {
    // Accumulate this branch's contribution to all hc_count inj logits via atomic
    // Wait: each token has hc_count blocks; better to compute inj in a dedicated
    // tiny kernel below so zero atomics and exact FP32 sum across all branches!
    (void)tok;
  }
}

__global__ __launch_bounds__(256, 4) void hc_inj_proj_hc4_vec_sm80_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_inj,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t hidden_size) {
  __shared__ float s_w[4][8];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total_k = 4 * hidden_size;
  const int32_t k_vec = total_k >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(
      x_normed + static_cast<size_t>(tok) * total_k);
  const uint4* w0 = reinterpret_cast<const uint4*>(w_inj);
  const uint4* w1 = reinterpret_cast<const uint4*>(w_inj + total_k);
  const uint4* w2 = reinterpret_cast<const uint4*>(w_inj + 2 * total_k);
  const uint4* w3 = reinterpret_cast<const uint4*>(w_inj + 3 * total_k);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int i = tid; i < k_vec; i += 256) {
    const uint4 x = __ldg(xv + i);
    const half2* xh = reinterpret_cast<const half2*>(&x);
    auto dot8 = [&](const uint4* wp, float& acc) {
      const uint4 w = __ldg(wp + i);
      const half2* wh = reinterpret_cast<const half2*>(&w);
      float2 p0 = __half22float2(xh[0]), q0 = __half22float2(wh[0]);
      float2 p1 = __half22float2(xh[1]), q1 = __half22float2(wh[1]);
      float2 p2 = __half22float2(xh[2]), q2 = __half22float2(wh[2]);
      float2 p3 = __half22float2(xh[3]), q3 = __half22float2(wh[3]);
      acc = fmaf(p0.x, q0.x, fmaf(p0.y, q0.y, fmaf(p1.x, q1.x, fmaf(p1.y, q1.y,
            fmaf(p2.x, q2.x, fmaf(p2.y, q2.y, fmaf(p3.x, q3.x, fmaf(p3.y, q3.y, acc))))))));
    };
    dot8(w0, a0); dot8(w1, a1); dot8(w2, a2); dot8(w3, a3);
  }
  a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
  a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
  if (lane == 0) {
    s_w[0][warp] = a0; s_w[1][warp] = a1; s_w[2][warp] = a2; s_w[3][warp] = a3;
  }
  __syncthreads();
  if (tid < 4) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_w[tid][w];
    out_inj[static_cast<size_t>(tok) * 4 + tid] = __float2half(s);
  }
}

__global__ __launch_bounds__(256, 4) void hc_combine_h2048_vec_sm80_kernel(
    const half* __restrict__ x_residual, const half* __restrict__ block_out,
    const half* __restrict__ inj_logits, const half* __restrict__ norm_w,
    half* __restrict__ out_hyper, half* __restrict__ out_normed,
    int32_t num_tokens, int32_t hc_count, float eps, bool per_branch_weight) {
  __shared__ float s_w[8];
  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= num_tokens * hc_count) return;
  const int32_t tok = stream_idx / hc_count;
  const int32_t br = stream_idx - tok * hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const float w_inj = 2.0f * sigmoid_f32(
      __half2float(__ldg(inj_logits + static_cast<size_t>(tok) * hc_count + br)) * inv_hc);
  const uint4 xr = __ldg(reinterpret_cast<const uint4*>(
      x_residual + static_cast<size_t>(stream_idx) * 2048) + tid);
  const uint4 bo = __ldg(reinterpret_cast<const uint4*>(
      block_out + static_cast<size_t>(tok) * 2048) + tid);
  const half2* xh = reinterpret_cast<const half2*>(&xr);
  const half2* bh = reinterpret_cast<const half2*>(&bo);
  half2 oh_reg[4];
  float vf[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __half22float2(xh[i]);
    const float2 bf = __half22float2(bh[i]);
    const half h0 = __float2half(fmaf(w_inj, bf.x, xf.x));
    const half h1 = __float2half(fmaf(w_inj, bf.y, xf.y));
    oh_reg[i] = __halves2half2(h0, h1);
    vf[i * 2 + 0] = __half2float(h0);
    vf[i * 2 + 1] = __half2float(h1);
    sq = fmaf(vf[i * 2 + 0], vf[i * 2 + 0], fmaf(vf[i * 2 + 1], vf[i * 2 + 1], sq));
  }
  *(reinterpret_cast<uint4*>(out_hyper + static_cast<size_t>(stream_idx) * 2048) + tid) =
      *reinterpret_cast<const uint4*>(oh_reg);
  if (out_normed != nullptr && norm_w != nullptr) {
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_w[w];
    const float rstd = rsqrtf(sum * (1.0f / 2048.0f) + eps);
    const half* nw = per_branch_weight ? (norm_w + static_cast<size_t>(br) * 2048) : norm_w;
    const uint4 nw_v = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
    const half2* nwh = reinterpret_cast<const half2*>(&nw_v);
    half2 on_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 wf = __half22float2(nwh[i]);
      on_reg[i] = __halves2half2(
          __float2half(vf[i * 2 + 0] * rstd * (1.0f + wf.x)),
          __float2half(vf[i * 2 + 1] * rstd * (1.0f + wf.y)));
    }
    *(reinterpret_cast<uint4*>(out_normed + static_cast<size_t>(stream_idx) * 2048) + tid) =
        *reinterpret_cast<const uint4*>(on_reg);
  }
}

__global__ __launch_bounds__(256, 4) void hc_inj_proj_sm80_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_inj,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size) {
  __shared__ float s_w[8];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || c >= hc_count) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total_k = hc_count * hidden_size;
  const half* xp = x_normed + static_cast<size_t>(tok) * total_k;
  const half* wp = w_inj + static_cast<size_t>(c) * total_k;

  float acc = 0.0f;
  for (int j = tid; j < total_k; j += 256) {
    acc = fmaf(__half2float(__ldg(xp + j)), __half2float(__ldg(wp + j)), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_w[w];
    out_inj[static_cast<size_t>(tok) * hc_count + c] = __float2half(s);
  }
}

// ============================================================================
// 2. HC Combine & Fused Combine + RMSNorm
//    out_hyper[tok, c, d] = x_residual[tok, c, d]
//                         + 2 * sigmoid(inj_logits[tok, c] / hc_count) * block_out[tok, d]
// ============================================================================

__global__ __launch_bounds__(256, 4) void hc_combine_sm80_kernel(
    const half* __restrict__ x_residual, const half* __restrict__ block_out,
    const half* __restrict__ inj_logits, const half* __restrict__ norm_w,
    half* __restrict__ out_hyper, half* __restrict__ out_normed,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_size, float eps,
    bool per_branch_weight) {
  __shared__ float s_w[8];
  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= num_tokens * hc_count) return;
  const int32_t tok = stream_idx / hc_count;
  const int32_t br = stream_idx % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const float w_inj =
      2.0f * sigmoid_f32(__half2float(__ldg(
                             inj_logits + static_cast<size_t>(tok) * hc_count + br)) *
                         inv_hc);
  const half* xr = x_residual + static_cast<size_t>(stream_idx) * hidden_size;
  const half* bo = block_out + static_cast<size_t>(tok) * hidden_size;
  half* oh = out_hyper + static_cast<size_t>(stream_idx) * hidden_size;

  float sq = 0.0f;
  for (int d = tid; d < hidden_size; d += 256) {
    const float v =
        fmaf(w_inj, __half2float(__ldg(bo + d)), __half2float(__ldg(xr + d)));
    const half vh = __float2half(v);
    oh[d] = vh;
    const float vf = __half2float(vh);
    sq = fmaf(vf, vf, sq);
  }
  if (out_normed != nullptr && norm_w != nullptr) {
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_w[w];
    const float rstd = rsqrtf(sum / static_cast<float>(hidden_size) + eps);
    const half* nw = per_branch_weight
                         ? (norm_w + static_cast<size_t>(br) * hidden_size)
                         : norm_w;
    half* on = out_normed + static_cast<size_t>(stream_idx) * hidden_size;
    for (int d = tid; d < hidden_size; d += 256) {
      on[d] = __float2half(__half2float(oh[d]) * rstd * (1.0f + __half2float(__ldg(nw + d))));
    }
  }
}

// ============================================================================
// 3. HC Mix Epilogue: mean_hc(sigmoid(gate_logits) * x_normed)
// ============================================================================

__global__ __launch_bounds__(256, 4) void hc_mix_epilogue_sm80_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ gate_logits,
    half* __restrict__ out_mixed, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const size_t base = static_cast<size_t>(tok) * hc_count * hidden_size;
  half* dst = out_mixed + static_cast<size_t>(tok) * hidden_size;
  for (int d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += 256) {
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
      const size_t off = base + static_cast<size_t>(c) * hidden_size + d;
      acc = fmaf(sigmoid_f32(__half2float(__ldg(gate_logits + off))),
                 __half2float(__ldg(x_normed + off)), acc);
    }
    dst[d] = __float2half(acc * inv_hc);
  }
}

// ============================================================================
// 4. HC Down-SiLU-Inj & Up-Mix (256-dim LoRA over 4 x 2048 = 8192 hidden)
// ============================================================================

template <int M_MAX>
__global__ __launch_bounds__(256, 4) void hc_down_silu_inj_vec_sm80_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_down,
    const half* __restrict__ w_inj, half* __restrict__ out_lora,
    half* __restrict__ out_inj, int32_t m_actual, int32_t m_off,
    int32_t total_cols, int32_t lora_dim, int32_t hc_count) {
  __shared__ float s_w[8][M_MAX];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const bool is_inj = (row >= lora_dim);
  if (is_inj && ((row - lora_dim) >= hc_count || w_inj == nullptr ||
                 out_inj == nullptr)) {
    return;
  }
  const int32_t k_vec = total_cols >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(
      is_inj ? (w_inj + static_cast<size_t>(row - lora_dim) * total_cols)
             : (w_down + static_cast<size_t>(row) * total_cols));
  const uint4* x_base = reinterpret_cast<const uint4*>(
      x_normed + static_cast<size_t>(m_off) * total_cols);

  float acc[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

  uint4 w_cur = (tid < k_vec) ? __ldcs(wv + tid) : make_uint4(0u, 0u, 0u, 0u);
  for (int i = tid; i < k_vec; i += 256) {
    const int i_nxt = i + 256;
    uint4 w_nxt = (i_nxt < k_vec) ? __ldcs(wv + i_nxt) : make_uint4(0u, 0u, 0u, 0u);
    const half2* wh = reinterpret_cast<const half2*>(&w_cur);
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        const uint4 x = __ldg(x_base + static_cast<size_t>(mi) * k_vec + i);
        const half2* xh = reinterpret_cast<const half2*>(&x);
        half2 p = __hmul2(wh[0], xh[0]);
        p = __hfma2(wh[1], xh[1], p);
        p = __hfma2(wh[2], xh[2], p);
        p = __hfma2(wh[3], xh[3], p);
        const float2 pf = __half22float2(p);
        acc[mi] += pf.x + pf.y;
      }
    }
    w_cur = w_nxt;
  }

#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) {
    if (mi < m_actual) {
      const float ws = warp_reduce_sum(acc[mi]);
      if (lane == 0) s_w[warp][mi] = ws;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < m_actual) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_w[w][lane];
    const int32_t tok = m_off + lane;
    if (is_inj) {
      out_inj[static_cast<size_t>(tok) * hc_count + (row - lora_dim)] =
          __float2half_rn(s);
    } else {
      const float scaled =
          __half2float(__float2half_rn(s)) * (1.0f / static_cast<float>(hc_count));
      out_lora[static_cast<size_t>(tok) * lora_dim + row] =
          __float2half_rn(silu_f32(scaled));
    }
  }
}

template <int M_MAX>
__global__ __launch_bounds__(128, 6) void hc_up_mix_vec_sm80_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x_normed, half* __restrict__ out_hidden,
    int32_t m_actual, int32_t m_off, int32_t hidden_size, int32_t lora_dim,
    int32_t hc_count) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (d >= hidden_size) return;

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const int32_t r_vec = lora_dim >> 3;
  const uint4* l_base =
      reinterpret_cast<const uint4*>(lora + static_cast<size_t>(m_off) * lora_dim);

  float sum[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) sum[mi] = 0.0f;

  for (int32_t br = 0; br < hc_count; ++br) {
    const uint4* wv = reinterpret_cast<const uint4*>(
        w_up + (static_cast<size_t>(br) * hidden_size + d) * lora_dim);
    float gate[M_MAX];
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) gate[mi] = 0.0f;

    for (int i = lane; i < r_vec; i += 32) {
      const uint4 w = __ldcs(wv + i);
      const half2* wh = reinterpret_cast<const half2*>(&w);
#pragma unroll
      for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi < m_actual) {
          const uint4 l = __ldg(l_base + static_cast<size_t>(mi) * r_vec + i);
          const half2* lh = reinterpret_cast<const half2*>(&l);
          const float2 p0 = __half22float2(__hmul2(wh[0], lh[0]));
          const float2 p1 = __half22float2(__hmul2(wh[1], lh[1]));
          const float2 p2 = __half22float2(__hmul2(wh[2], lh[2]));
          const float2 p3 = __half22float2(__hmul2(wh[3], lh[3]));
          gate[mi] +=
              (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        }
      }
    }

#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        const float gs = warp_reduce_sum(gate[mi]);
        if (lane == 0) {
          const float g = sigmoid_f32(__half2float(__float2half_rn(gs)));
          const int32_t tok = m_off + mi;
          const float xv = __half2float(__ldg(
              x_normed +
              (static_cast<size_t>(tok) * hc_count + br) * hidden_size + d));
          sum[mi] = fmaf(g, xv, sum[mi]);
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        out_hidden[static_cast<size_t>(m_off + mi) * hidden_size + d] =
            __float2half_rn(sum[mi] * inv_hc);
      }
    }
  }
}

// ============================================================================
// Split-K=8 TensorCore HC Down-SiLU-Inj for M = 2..8:
// Grid: (ceil(260/8)=33, 8) = 264 CTAs (1 wave across 108 A100 SMs!), 128T.
// Reads w_down ONCE (4.26 MB) and x_normed only 33x (8x less L2 traffic!).
constexpr int kHcDownSplitK = 8;

__global__ __launch_bounds__(128, 6) void hc_down_tc_splitk_m8_sm80_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_down,
    const half* __restrict__ w_inj, float* __restrict__ d_part,
    int32_t m_actual, int32_t total_cols, int32_t lora_dim, int32_t hc_count,
    bool has_inj) {
  __shared__ float s_red[4][32][2];
  const int32_t total_n = lora_dim + (has_inj ? hc_count : 0);
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  if (n0 >= total_n) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const bool r0_ok = (g < m_actual);
  const int32_t w_idx = n0 + g;
  const bool col_ok = (w_idx < total_n);

  const half* x0 = r0_ok ? (x_normed + static_cast<size_t>(g) * total_cols) : nullptr;
  const half* wr = nullptr;
  if (col_ok) {
    wr = (w_idx >= lora_dim)
             ? (w_inj + static_cast<size_t>(w_idx - lora_dim) * total_cols)
             : (w_down + static_cast<size_t>(w_idx) * total_cols);
  }

  const int32_t k_slice = total_cols / kHcDownSplitK;  // 1024 for 8192
  const int32_t k_beg = sk * k_slice;
  const int32_t k_end = k_beg + k_slice;
  const int32_t ks0 = k_beg + warp * 16;

  float c0 = 0.0f, c1 = 0.0f;
  uint32_t b0_c = (col_ok && ks0 < k_end) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + ks0 + 2 * t)) : 0u;
  uint32_t b1_c = (col_ok && ks0 < k_end) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + ks0 + 2 * t + 8)) : 0u;
  for (int32_t ks = ks0; ks < k_end; ks += 64) {
    const int32_t kn = ks + 64;
    const uint32_t b0_n = (col_ok && kn < k_end) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + kn + 2 * t)) : 0u;
    const uint32_t b1_n = (col_ok && kn < k_end) ? __ldcs(reinterpret_cast<const uint32_t*>(wr + kn + 2 * t + 8)) : 0u;
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ks + 2 * t + 8)) : 0u;
    float t2 = 0.f, t3 = 0.f;
    onecat::sm80::mma_m16n8k16_f16(c0, c1, t2, t3, a0, 0u, a2, 0u, b0_c, b1_c);
    b0_c = b0_n; b1_c = b1_n;
  }

  s_red[warp][lane][0] = c0;
  s_red[warp][lane][1] = c1;
  __syncthreads();
  if (warp == 0 && r0_ok) {
    const int32_t col0 = n0 + 2 * t;
    if (col0 < total_n) {
      const float v0 = (s_red[0][lane][0] + s_red[1][lane][0]) +
                       (s_red[2][lane][0] + s_red[3][lane][0]);
      d_part[(static_cast<size_t>(sk) * total_n + col0) * 8u + g] = v0;
    }
    if (col0 + 1 < total_n) {
      const float v1 = (s_red[0][lane][1] + s_red[1][lane][1]) +
                       (s_red[2][lane][1] + s_red[3][lane][1]);
      d_part[(static_cast<size_t>(sk) * total_n + col0 + 1) * 8u + g] = v1;
    }
  }
}

__global__ __launch_bounds__(64, 16) void hc_down_splitk_reduce_silu_m8_sm80_kernel(
    const float* __restrict__ d_part, half* __restrict__ out_lora,
    half* __restrict__ out_inj, int32_t m_actual, int32_t total_n,
    int32_t lora_dim, int32_t hc_count) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= total_n) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t mi = tid >> 3;   // 0..7 token
  const int32_t sk = tid & 7;    // 0..7 Split-K slice
  float v = (mi < m_actual)
                ? d_part[(static_cast<size_t>(sk) * total_n + row) * 8u + mi]
                : 0.0f;
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  if (sk == 0 && mi < m_actual) {
    if (row >= lora_dim) {
      out_inj[static_cast<size_t>(mi) * hc_count + (row - lora_dim)] =
          __float2half_rn(v);
    } else {
      const float scaled =
          __half2float(__float2half_rn(v)) * (1.0f / static_cast<float>(hc_count));
      out_lora[static_cast<size_t>(mi) * lora_dim + row] =
          __float2half_rn(silu_f32(scaled));
    }
  }
}

// Per-device static Split-K partial buffer (68 KB, pre-allocated at weight pack!)
float* g_hc_splitk_buf[8] = {nullptr};

float* ensure_hc_splitk_buf(int dev) {
  if (dev < 0 || dev >= 8) dev = 0;
  if (g_hc_splitk_buf[dev] == nullptr) {
    float* ptr = nullptr;
    if (cudaMalloc(&ptr, static_cast<size_t>(kHcDownSplitK) * 264u * 8u * sizeof(float)) == cudaSuccess) {
      g_hc_splitk_buf[dev] = ptr;
    }
  }
  return g_hc_splitk_buf[dev];
}

// ============================================================================
template <bool kM16>
__global__ __launch_bounds__(128, 8) void hc_up_mix_tc16_sm80_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x_normed, half* __restrict__ out_hidden,
    int32_t num_tokens, int32_t hidden_size, int32_t lora_dim) {
  __shared__ float s_br[4][32][kM16 ? 4 : 2];
  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t m_off = kM16 ? (static_cast<int32_t>(blockIdx.y) * 16) : 0;
  const int32_t m_rem = min(kM16 ? 16 : 8, num_tokens - m_off);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t br = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool r0_ok = (g < m_rem);
  const bool r1_ok = kM16 && (g + 8 < m_rem);

  const half* a_r0 = lora + static_cast<size_t>(m_off + (r0_ok ? g : 0)) * lora_dim;
  const half* a_r1 = lora + static_cast<size_t>(m_off + (r1_ok ? (g + 8) : 0)) * lora_dim;
  const half* w_row =
      w_up + (static_cast<size_t>(br) * hidden_size + (nt << 3) + g) * lora_dim;

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  uint32_t b0_c = (0 < lora_dim) ? __ldcs(reinterpret_cast<const uint32_t*>(w_row + t * 2)) : 0u;
  uint32_t b1_c = (0 < lora_dim) ? __ldcs(reinterpret_cast<const uint32_t*>(w_row + t * 2 + 8)) : 0u;
  for (int32_t ks = 0; ks < lora_dim; ks += 16) {
    const int32_t kn = ks + 16;
    const uint32_t b0_n = (kn < lora_dim) ? __ldcs(reinterpret_cast<const uint32_t*>(w_row + kn + t * 2)) : 0u;
    const uint32_t b1_n = (kn < lora_dim) ? __ldcs(reinterpret_cast<const uint32_t*>(w_row + kn + t * 2 + 8)) : 0u;
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + ks + t * 2)) : 0u;
    const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + ks + t * 2)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + ks + t * 2 + 8)) : 0u;
    const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + ks + t * 2 + 8)) : 0u;
    onecat::sm80::mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0_c, b1_c);
    b0_c = b0_n; b1_c = b1_n;
  }

  float v0 = 0.0f, v1 = 0.0f;
  const int32_t col0 = (nt << 3) + 2 * t;
  if (r0_ok) {
    const int32_t tok = m_off + g;
    const size_t x_off = (static_cast<size_t>(tok) * 4u + br) * hidden_size + col0;
    const float2 xf = __half22float2(__ldg(reinterpret_cast<const half2*>(x_normed + x_off)));
    v0 = sigmoid_f32(__half2float(__float2half_rn(c0))) * xf.x;
    v1 = sigmoid_f32(__half2float(__float2half_rn(c1))) * xf.y;
  }
  s_br[br][lane][0] = v0; s_br[br][lane][1] = v1;
  if constexpr (kM16) {
    float v2 = 0.0f, v3 = 0.0f;
    if (r1_ok) {
      const int32_t tok = m_off + g + 8;
      const size_t x_off = (static_cast<size_t>(tok) * 4u + br) * hidden_size + col0;
      const float2 xf = __half22float2(__ldg(reinterpret_cast<const half2*>(x_normed + x_off)));
      v2 = sigmoid_f32(__half2float(__float2half_rn(c2))) * xf.x;
      v3 = sigmoid_f32(__half2float(__float2half_rn(c3))) * xf.y;
    }
    s_br[br][lane][2] = v2; s_br[br][lane][3] = v3;
  }
  __syncthreads();

  if (br == 0) {
    if (r0_ok) {
      const int32_t tok = m_off + g;
      const float s0 = (s_br[0][lane][0] + s_br[1][lane][0] + s_br[2][lane][0] + s_br[3][lane][0]) * 0.25f;
      const float s1 = (s_br[0][lane][1] + s_br[1][lane][1] + s_br[2][lane][1] + s_br[3][lane][1]) * 0.25f;
      *reinterpret_cast<half2*>(out_hidden + static_cast<size_t>(tok) * hidden_size + col0) =
          __halves2half2(__float2half_rn(s0), __float2half_rn(s1));
    }
    if constexpr (kM16) {
      if (r1_ok) {
        const int32_t tok = m_off + g + 8;
        const float s2 = (s_br[0][lane][2] + s_br[1][lane][2] + s_br[2][lane][2] + s_br[3][lane][2]) * 0.25f;
        const float s3 = (s_br[0][lane][3] + s_br[1][lane][3] + s_br[2][lane][3] + s_br[3][lane][3]) * 0.25f;
        *reinterpret_cast<half2*>(out_hidden + static_cast<size_t>(tok) * hidden_size + col0) =
            __halves2half2(__float2half_rn(s2), __float2half_rn(s3));
      }
    }
  }
}

__global__ __launch_bounds__(256, 3) void hc_up_mix_prefill_sm80_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x_normed, half* __restrict__ out_hidden,
    int32_t num_tokens, int32_t hidden_size, int32_t lora_dim) {
  // BM=64, BN=32, BK=32, 256 threads (8 warps = 2 M-groups x 4 branches).
  // 2-stage cp.async double-buffered XOR-swizzled SMEM (24 KiB) aliased with
  // 16 KiB epilogue reduction buffer (2 barriers total instead of 16).
  union __align__(16) SmemHcUp {
    struct {
      uint4 s_lora[2][64][4];   // 8,192 B (64 rows x 32 halfs x 2 stages)
      uint4 s_w[2][4][32][4];   // 16,384 B (4 branches x 32 cols x 32 halfs x 2 stages)
    } main;
    float s_ep[2][4][16][32];   // 16,384 B (2 M-groups x 4 branches x 16 rows x 32 cols)
  };
  __shared__ SmemHcUp sm;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  if (m_base >= num_tokens || n_base >= hidden_size) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;   // 0..7
  const int32_t lane = tid & 31;
  const int32_t mg = warp >> 2;    // 0..1 (32 M-rows each = 2 x 16)
  const int32_t br = warp & 3;     // 0..3 (4 HC branches)
  const int32_t g = lane >> 2;     // 0..7
  const int32_t t = lane & 3;      // 0..3

  float c[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      c[mt][nb][0] = 0.0f; c[mt][nb][1] = 0.0f;
      c[mt][nb][2] = 0.0f; c[mt][nb][3] = 0.0f;
    }
  }

  const int lr_r = tid >> 2;
  const int lr_k8 = tid & 3;
  const int lr_sw = lr_k8 ^ (lr_r & 3);
  const bool lr_ok = (m_base + lr_r < num_tokens);

  auto issue_stage = [&](int32_t ks, int st) {
    const half* lptr = lr_ok
        ? (lora + static_cast<size_t>(m_base + lr_r) * lora_dim + ks + lr_k8 * 8)
        : lora;
    onecat::sm80::cp_async16_cg_zfill(&sm.main.s_lora[st][lr_r][lr_sw], lptr, lr_ok);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int v = tid + it * 256;
      const int w_br = v >> 7;
      const int w_n = (v >> 2) & 31;
      const int w_k8 = v & 3;
      const int w_sw = w_k8 ^ (w_n & 3);
      const bool w_ok = (n_base + w_n < hidden_size);
      const half* wptr = w_ok
          ? (w_up + (static_cast<size_t>(w_br) * hidden_size + (n_base + w_n)) * lora_dim + ks + w_k8 * 8)
          : w_up;
      onecat::sm80::cp_async16_cg_zfill(&sm.main.s_w[st][w_br][w_n][w_sw], wptr, w_ok);
    }
    onecat::sm80::cp_async_commit();
  };

  issue_stage(0, 0);
  int st = 0;
  for (int32_t ks = 0; ks < lora_dim; ks += 32) {
    if (ks + 32 < lora_dim) {
      issue_stage(ks + 32, st ^ 1);
      onecat::sm80::cp_async_wait<1>();
    } else {
      onecat::sm80::cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint4 a_frag[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r = mg * 32 + mt * 16 + (lane & 15);
        const int k8 = kk * 2 + (lane >> 4);
        a_frag[mt] = onecat::sm80::ldmatrix_x4<false>(
            onecat::sm80::smem_u32_addr(&sm.main.s_lora[st][r][k8 ^ (r & 3)]));
      }
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const int n_row = nb * 8 + ((lane >> 4) * 8) + (lane & 7);
        const int k8 = kk * 2 + ((lane >> 3) & 1);
        const uint4 b_frag = onecat::sm80::ldmatrix_x4<false>(
            onecat::sm80::smem_u32_addr(&sm.main.s_w[st][br][n_row][k8 ^ (n_row & 3)]));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          onecat::sm80::mma_m16n8k16_f16(
              c[mt][nb][0], c[mt][nb][1], c[mt][nb][2], c[mt][nb][3],
              a_frag[mt].x, a_frag[mt].y, a_frag[mt].z, a_frag[mt].w,
              b_frag.x, b_frag.y);
          onecat::sm80::mma_m16n8k16_f16(
              c[mt][nb + 1][0], c[mt][nb + 1][1], c[mt][nb + 1][2], c[mt][nb + 1][3],
              a_frag[mt].x, a_frag[mt].y, a_frag[mt].z, a_frag[mt].w,
              b_frag.z, b_frag.w);
        }
      }
    }
    __syncthreads();
    st ^= 1;
  }

  // 2-barrier coalesced epilogue across all 8 warps:
  // Store sigmoid(fp16(c)) in SMEM first, then read x_normed with 16 consecutive
  // half2 lanes (64B contiguous per row -> 4x fewer DRAM sectors!).
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t m_tile_base = m_base + mg * 32 + mt * 16;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t col_loc = nb * 8 + 2 * t;
      sm.s_ep[mg][br][g][col_loc] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][0])));
      sm.s_ep[mg][br][g][col_loc + 1] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][1])));
      sm.s_ep[mg][br][g + 8][col_loc] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][2])));
      sm.s_ep[mg][br][g + 8][col_loc + 1] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][3])));
    }
    __syncthreads();

    const int32_t col_h2 = lane & 15;
    const int32_t r_sub = lane >> 4;
    const int32_t col_c = col_h2 * 2;
    const int32_t col_g = n_base + col_c;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int32_t row = br * 4 + rr * 2 + r_sub;
      const int32_t tok = m_tile_base + row;
      if (tok < num_tokens && col_g < hidden_size) {
        const size_t x_tok_base = (static_cast<size_t>(tok) * 4u) * hidden_size + col_g;
        const float2 x0 = __half22float2(__ldg(reinterpret_cast<const half2*>(x_normed + x_tok_base + 0u * hidden_size)));
        const float2 x1 = __half22float2(__ldg(reinterpret_cast<const half2*>(x_normed + x_tok_base + 1u * hidden_size)));
        const float2 x2 = __half22float2(__ldg(reinterpret_cast<const half2*>(x_normed + x_tok_base + 2u * hidden_size)));
        const float2 x3 = __half22float2(__ldg(reinterpret_cast<const half2*>(x_normed + x_tok_base + 3u * hidden_size)));
        const float s0 = (sm.s_ep[mg][0][row][col_c] * x0.x +
                          sm.s_ep[mg][1][row][col_c] * x1.x +
                          sm.s_ep[mg][2][row][col_c] * x2.x +
                          sm.s_ep[mg][3][row][col_c] * x3.x) * 0.25f;
        const float s1 = (sm.s_ep[mg][0][row][col_c + 1] * x0.y +
                          sm.s_ep[mg][1][row][col_c + 1] * x1.y +
                          sm.s_ep[mg][2][row][col_c + 1] * x2.y +
                          sm.s_ep[mg][3][row][col_c + 1] * x3.y) * 0.25f;
        *reinterpret_cast<half2*>(out_hidden + static_cast<size_t>(tok) * hidden_size + col_g) =
            __halves2half2(__float2half_rn(s0), __float2half_rn(s1));
      }
    }
    if (mt == 0) __syncthreads();
  }
}

__global__ __launch_bounds__(128, 6) void hc_down_silu_inj_prefill_sm80_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_down,
    const half* __restrict__ w_inj, half* __restrict__ out_lora,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t total_cols,
    int32_t lora_dim, int32_t hc_count, bool has_inj) {
  // BM=64 (4 warps x 16 rows), BN=8, single launch over all num_tokens!
  __shared__ uint4 s_w[8][4];  // 8 rows x 32 halfs (512 B)
  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  if (m_base >= num_tokens) return;
  const int32_t total_n = lora_dim + (has_inj ? hc_count : 0);
  const int32_t n0 = nt * 8;
  if (n0 >= total_n) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r0 = m_base + warp * 16 + g;
  const int32_t r1 = r0 + 8;
  const half* x0 = (r0 < num_tokens) ? (x_normed + static_cast<size_t>(r0) * total_cols) : nullptr;
  const half* x1 = (r1 < num_tokens) ? (x_normed + static_cast<size_t>(r1) * total_cols) : nullptr;

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  for (int32_t ks = 0; ks < total_cols; ks += 32) {
    if (tid < 32) {
      const int nr = tid >> 2;
      const int k8 = tid & 3;
      const int row_g = n0 + nr;
      uint4 wv = make_uint4(0u, 0u, 0u, 0u);
      if (row_g < lora_dim) {
        wv = __ldg(reinterpret_cast<const uint4*>(w_down + static_cast<size_t>(row_g) * total_cols + ks) + k8);
      } else if (has_inj && (row_g - lora_dim) < hc_count) {
        wv = __ldg(reinterpret_cast<const uint4*>(w_inj + static_cast<size_t>(row_g - lora_dim) * total_cols + ks) + k8);
      }
      s_w[nr][k8] = wv;
    }
    __syncthreads();
    const half* sw_row = reinterpret_cast<const half*>(s_w[g]);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int ko = ks + kk * 16 + t * 2;
      const uint32_t a0 = x0 ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ko)) : 0u;
      const uint32_t a1 = x1 ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ko)) : 0u;
      const uint32_t a2 = x0 ? __ldg(reinterpret_cast<const uint32_t*>(x0 + ko + 8)) : 0u;
      const uint32_t a3 = x1 ? __ldg(reinterpret_cast<const uint32_t*>(x1 + ko + 8)) : 0u;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sw_row + kk * 16 + t * 2);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sw_row + kk * 16 + t * 2 + 8);
      onecat::sm80::mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  auto store_elem = [&](int32_t tok, int32_t col, float val) {
    if (tok >= num_tokens || col >= total_n) return;
    if (col < lora_dim) {
      const float sc = __half2float(__float2half_rn(val)) * inv_hc;
      out_lora[static_cast<size_t>(tok) * lora_dim + col] = __float2half_rn(silu_f32(sc));
    } else {
      out_inj[static_cast<size_t>(tok) * hc_count + (col - lora_dim)] = __float2half_rn(val);
    }
  };
  store_elem(r0, n0 + 2 * t + 0, c0);
  store_elem(r0, n0 + 2 * t + 1, c1);
  store_elem(r1, n0 + 2 * t + 0, c2);
  store_elem(r1, n0 + 2 * t + 1, c3);
}

// 5. SiLU-Scale & 5-Way Concat
// ============================================================================

__global__ __launch_bounds__(256, 4) void silu_scale_fp16_sm80_kernel(
    const half* __restrict__ input, half* __restrict__ output, int64_t numel,
    float scale) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    output[idx] = __float2half(silu_f32(__half2float(__ldg(input + idx)) * scale));
  }
}

__global__ __launch_bounds__(256, 4) void concat_5way_fp16_sm80_kernel(
    const half* __restrict__ s0, const half* __restrict__ s1,
    const half* __restrict__ s2, const half* __restrict__ s3,
    const half* __restrict__ s4, half* __restrict__ dst, int32_t num_rows,
    int32_t cols_per_src) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (row >= num_rows || col >= cols_per_src) return;
  const size_t src_off = static_cast<size_t>(row) * cols_per_src + col;
  const size_t dst_row = static_cast<size_t>(row) * (5 * cols_per_src);
  dst[dst_row + 0 * cols_per_src + col] = s0[src_off];
  dst[dst_row + 1 * cols_per_src + col] = s1[src_off];
  dst[dst_row + 2 * cols_per_src + col] = s2[src_off];
  dst[dst_row + 3 * cols_per_src + col] = s3[src_off];
  dst[dst_row + 4 * cols_per_src + col] = s4[src_off];
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" OnecatStatus onecat_hc_rms_norm_fp16(const OnecatHcNormDesc* desc,
                                                OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcn");
  hc_rms_norm_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256,
                            0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->x), static_cast<const half*>(desc->weight),
      nullptr, static_cast<half*>(desc->output), nullptr, desc->num_tokens, hc,
      H, desc->eps, desc->per_branch_weight);
  return check_kernel_launch("hc_rms_norm_sm80");
}

extern "C" OnecatStatus onecat_hc_rms_norm_inj_fp16(const OnecatHcNormDesc* desc,
                                                    OnecatStream stream) {
  OnecatStatus st = onecat_hc_rms_norm_fp16(desc, stream);
  if (st != ONECAT_OK || !desc || desc->num_tokens == 0) return st;
  if (desc->w_inj != nullptr && desc->out_inj != nullptr) {
    const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
    const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
    if (hc == 4 && (H & 7) == 0) {
      hc_inj_proj_hc4_vec_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens), 256, 0,
                                        onecat::detail::unwrap_stream(stream)>>>(
          static_cast<const half*>(desc->output),
          static_cast<const half*>(desc->w_inj),
          static_cast<half*>(desc->out_inj), desc->num_tokens, H);
    } else {
      const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                      static_cast<unsigned>(hc));
      hc_inj_proj_sm80_kernel<<<grid, 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
          static_cast<const half*>(desc->output),
          static_cast<const half*>(desc->w_inj),
          static_cast<half*>(desc->out_inj), desc->num_tokens, hc, H);
    }
    return check_kernel_launch("hc_inj_proj_sm80");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_hc_combine_fp16(const OnecatHcCombineDesc* desc,
                                               OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcc");
  if (H == 2048) {
    hc_combine_h2048_vec_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256, 0,
                                       onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits), nullptr,
        static_cast<half*>(desc->out_hyper), nullptr, desc->num_tokens, hc,
        desc->eps, desc->per_branch_weight);
  } else {
    hc_combine_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256, 0,
                             onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits), nullptr,
        static_cast<half*>(desc->out_hyper), nullptr, desc->num_tokens, hc, H,
        desc->eps, desc->per_branch_weight);
  }
  return check_kernel_launch("hc_combine_sm80");
}

extern "C" OnecatStatus onecat_hc_combine_rms_norm_fp16(
    const OnecatHcCombineDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hccn");
  if (H == 2048) {
    hc_combine_h2048_vec_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256, 0,
                                       onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits),
        static_cast<const half*>(desc->norm_w),
        static_cast<half*>(desc->out_hyper),
        static_cast<half*>(desc->out_normed), desc->num_tokens, hc, desc->eps,
        desc->per_branch_weight);
  } else {
    hc_combine_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256, 0,
                             onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits),
        static_cast<const half*>(desc->norm_w),
        static_cast<half*>(desc->out_hyper),
        static_cast<half*>(desc->out_normed), desc->num_tokens, hc, H, desc->eps,
        desc->per_branch_weight);
  }
  return check_kernel_launch("hc_combine_rms_norm_sm80");
}

extern "C" OnecatStatus onecat_hc_combine_rms_norm_inj_fp16(
    const OnecatHcCombineDesc* desc, OnecatStream stream) {
  OnecatStatus st = onecat_hc_combine_rms_norm_fp16(desc, stream);
  if (st != ONECAT_OK || !desc || desc->num_tokens == 0) return st;
  if (desc->next_w_inj != nullptr && desc->out_next_inj != nullptr) {
    const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
    const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
    if (hc == 4 && (H & 7) == 0) {
      hc_inj_proj_hc4_vec_sm80_kernel<<<static_cast<unsigned>(desc->num_tokens), 256, 0,
                                        onecat::detail::unwrap_stream(stream)>>>(
          static_cast<const half*>(desc->out_normed),
          static_cast<const half*>(desc->next_w_inj),
          static_cast<half*>(desc->out_next_inj), desc->num_tokens, H);
    } else {
      const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                      static_cast<unsigned>(hc));
      hc_inj_proj_sm80_kernel<<<grid, 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
          static_cast<const half*>(desc->out_normed),
          static_cast<const half*>(desc->next_w_inj),
          static_cast<half*>(desc->out_next_inj), desc->num_tokens, hc, H);
    }
    return check_kernel_launch("hc_combine_inj_proj_sm80");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_hc_mix_epilogue_fp16(
    const void* x_normed, const void* gate_logits, void* out_mixed,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_size,
    OnecatStream stream) {
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcme");
  hc_mix_epilogue_sm80_kernel<<<static_cast<unsigned>(num_tokens), 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(x_normed), static_cast<const half*>(gate_logits),
      static_cast<half*>(out_mixed), num_tokens, hc_count, hidden_size);
  return check_kernel_launch("hc_mix_epilogue_sm80");
}

extern "C" OnecatStatus onecat_hc_down_silu_inj(
    const void* x_normed, const void* w_down, const void* w_inj, void* out_lora,
    void* out_inj, int32_t num_tokens, OnecatStream stream) {
  if (num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (num_tokens == 0) return ONECAT_OK;
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcd");
  const bool has_inj = (w_inj != nullptr && out_inj != nullptr);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_tokens > 8) {
    const int32_t total_n = 256 + (has_inj ? 4 : 0);
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 8)),
                    static_cast<unsigned>(ceil_div(num_tokens, 64)));
    hc_down_silu_inj_prefill_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
        static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
        static_cast<half*>(out_inj), num_tokens, 8192, 256, 4, has_inj);
    return check_kernel_launch("hc_down_silu_inj_prefill_sm80");
  }
  if (num_tokens >= 2) {
    if (float* d_part = ensure_hc_splitk_buf(dev)) {
      const int32_t total_n = 256 + (has_inj ? 4 : 0);
      const dim3 g1(static_cast<unsigned>(ceil_div(total_n, 8)),
                    static_cast<unsigned>(kHcDownSplitK));
      hc_down_tc_splitk_m8_sm80_kernel<<<g1, 128, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), d_part, num_tokens, 8192, 256, 4,
          has_inj);
      OnecatStatus st = check_kernel_launch("hc_down_tc_splitk_m8_sm80");
      if (st != ONECAT_OK) return st;
      hc_down_splitk_reduce_silu_m8_sm80_kernel<<<
          static_cast<unsigned>(total_n), 64, 0, cu_stream>>>(
          d_part, static_cast<half*>(out_lora), static_cast<half*>(out_inj),
          num_tokens, total_n, 256, 4);
      return check_kernel_launch("hc_down_splitk_reduce_silu_m8_sm80");
    }
  }
  const unsigned rows = static_cast<unsigned>(256 + (has_inj ? 4 : 0));
  for (int32_t m0 = 0; m0 < num_tokens; m0 += 8) {
    const int32_t bm = (num_tokens - m0 < 8) ? (num_tokens - m0) : 8;
    if (bm == 1) {
      hc_down_silu_inj_vec_sm80_kernel<1><<<rows, 256, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
          static_cast<half*>(out_inj), bm, m0, 8192, 256, 4);
    } else if (bm <= 4) {
      hc_down_silu_inj_vec_sm80_kernel<4><<<rows, 256, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
          static_cast<half*>(out_inj), bm, m0, 8192, 256, 4);
    } else {
      hc_down_silu_inj_vec_sm80_kernel<8><<<rows, 256, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
          static_cast<half*>(out_inj), bm, m0, 8192, 256, 4);
    }
  }
  return check_kernel_launch("hc_down_silu_inj_vec_sm80");
}

extern "C" OnecatStatus onecat_hc_up_mix(const void* lora, const void* w_up,
                                         const void* x_normed, void* out_hidden,
                                         int32_t num_tokens,
                                         OnecatStream stream) {
  if (num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcu");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_tokens > 16) {
    const dim3 grid(64u, static_cast<unsigned>(ceil_div(num_tokens, 64)));
    hc_up_mix_prefill_sm80_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(lora), static_cast<const half*>(w_up),
        static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
        num_tokens, 2048, 256);
    return check_kernel_launch("hc_up_mix_prefill_sm80");
  }
  if (num_tokens == 1) {
    const unsigned gx = static_cast<unsigned>(ceil_div(2048, 4));
    hc_up_mix_vec_sm80_kernel<1><<<gx, 128, 0, cu_stream>>>(
        static_cast<const half*>(lora), static_cast<const half*>(w_up),
        static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
        1, 0, 2048, 256, 4);
    return check_kernel_launch("hc_up_mix_vec_sm80");
  }
  if (num_tokens <= 8) {
    hc_up_mix_tc16_sm80_kernel<false><<<256u, 128, 0, cu_stream>>>(
        static_cast<const half*>(lora), static_cast<const half*>(w_up),
        static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
        num_tokens, 2048, 256);
    return check_kernel_launch("hc_up_mix_tc8_sm80");
  }
  const dim3 grid(256u, static_cast<unsigned>(ceil_div(num_tokens, 16)));
  hc_up_mix_tc16_sm80_kernel<true><<<grid, 128, 0, cu_stream>>>(
      static_cast<const half*>(lora), static_cast<const half*>(w_up),
      static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
      num_tokens, 2048, 256);
  return check_kernel_launch("hc_up_mix_tc16_sm80");
}

extern "C" OnecatStatus onecat_hc_pack_m8_weights(
    const void* w_down, const void* w_inj, void* dst_down_packed,
    const void* w_up, void* dst_up_packed, OnecatStream stream) {
  // Identity row-major copy (exact same byte sizes: down+inj = (256+4)*8192*2,
  // up = 8192*256*2) so m8_packed kernels read directly; pre-allocates 68 KB
  // Split-K scratch so CUDA graph capture sees zero cudaMalloc!
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcp");
  (void)ensure_hc_splitk_buf(dev);
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  if (w_down && dst_down_packed) {
    const size_t wd_bytes = 256u * 8192u * sizeof(half);
    cudaError_t e = cudaMemcpyAsync(dst_down_packed, w_down, wd_bytes,
                                    cudaMemcpyDeviceToDevice, cu);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "hcp_wd");
    if (w_inj) {
      e = cudaMemcpyAsync(static_cast<uint8_t*>(dst_down_packed) + wd_bytes,
                          w_inj, 4u * 8192u * sizeof(half),
                          cudaMemcpyDeviceToDevice, cu);
      if (e != cudaSuccess) return onecat::detail::check_cuda(e, "hcp_wi");
    }
  }
  if (w_up && dst_up_packed) {
    cudaError_t e = cudaMemcpyAsync(dst_up_packed, w_up,
                                    8192u * 256u * sizeof(half),
                                    cudaMemcpyDeviceToDevice, cu);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "hcp_wu");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_hc_down_silu_inj_m8_packed(
    const void* x_normed, const void* w_down_packed, void* out_lora,
    void* out_inj, int32_t num_tokens, bool has_inj, OnecatStream stream) {
  const void* w_inj =
      has_inj ? (static_cast<const uint8_t*>(w_down_packed) +
                 256u * 8192u * sizeof(half))
              : nullptr;
  return onecat_hc_down_silu_inj(x_normed, w_down_packed, w_inj, out_lora,
                                 has_inj ? out_inj : nullptr, num_tokens,
                                 stream);
}

extern "C" OnecatStatus onecat_hc_up_mix_m8_packed(
    const void* lora, const void* w_up_packed, const void* x_normed,
    void* out_hidden, int32_t num_tokens, OnecatStream stream) {
  return onecat_hc_up_mix(lora, w_up_packed, x_normed, out_hidden, num_tokens,
                          stream);
}

extern "C" OnecatStatus onecat_silu_scale_fp16(const void* input, void* output,
                                               int64_t numel, float scale,
                                               OnecatStream stream) {
  if (numel <= 0) return ONECAT_OK;
  if (!input || !output) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "ss");
  silu_scale_fp16_sm80_kernel<<<static_cast<unsigned>((numel + 255) / 256), 256,
                                0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(input), static_cast<half*>(output), numel, scale);
  return check_kernel_launch("silu_scale_fp16_sm80");
}

extern "C" OnecatStatus onecat_concat_5way_fp16(
    const OnecatConcat5WayDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_rows < 0 || desc->cols_per_src <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "c5");
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->cols_per_src, 256)),
                  static_cast<unsigned>(desc->num_rows));
  concat_5way_fp16_sm80_kernel<<<grid, 256, 0,
                                 onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->src0),
      static_cast<const half*>(desc->src1),
      static_cast<const half*>(desc->src2),
      static_cast<const half*>(desc->src3),
      static_cast<const half*>(desc->src4), static_cast<half*>(desc->dst),
      desc->num_rows, desc->cols_per_src);
  return check_kernel_launch("concat_5way_fp16_sm80");
}

// TP4-only 1-hop HCX & Prefill Peer ops return ONECAT_ERR_UNSUPPORTED cleanly
// so the Rust engine automatically uses standard HC + NVLink AllReduce path.
extern "C" OnecatStatus onecat_hc_pack_1hop_fp16_weights(
    const OnecatHcPack1HopDesc* desc, OnecatStream stream) {
  (void)desc; (void)stream;
  onecat::detail::set_last_error("onecat_hc_pack_1hop_fp16_weights: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_1hop_ex(const OnecatHc1HopDesc* desc,
                                          OnecatStream stream) {
  (void)desc; (void)stream;
  onecat::detail::set_last_error("onecat_hc_1hop_ex: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_1hop_ar_combine(const OnecatHc1HopDesc* desc,
                                                  OnecatStream stream) {
  (void)desc; (void)stream;
  onecat::detail::set_last_error("onecat_hc_1hop_ar_combine: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_1hop(const OnecatHc1HopDesc* desc,
                                       OnecatStream stream) {
  (void)desc; (void)stream;
  onecat::detail::set_last_error("onecat_hc_1hop: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_create(
    OnecatSession sess, OnecatComm comm, int32_t max_rows, int32_t hidden_size,
    OnecatStream stream, OnecatHcPeerPool* out_pool) {
  (void)sess; (void)comm; (void)max_rows; (void)hidden_size; (void)stream;
  if (out_pool) *out_pool = nullptr;
  onecat::detail::set_last_error("onecat_hc_prefill_peer_create: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" void onecat_hc_prefill_peer_destroy(OnecatHcPeerPool pool) {
  (void)pool;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_rs_slot_ptr(
    OnecatHcPeerPool pool, void** out_ptr) {
  (void)pool;
  if (out_ptr) *out_ptr = nullptr;
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_reduce_combine_norm(
    OnecatHcPeerPool pool, const OnecatHcPeerReduceDesc* desc,
    OnecatStream stream) {
  (void)pool; (void)desc; (void)stream;
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_up_mix_allgather(
    OnecatHcPeerPool pool, const OnecatHcPeerUpMixDesc* desc,
    void** out_ag_ptr, OnecatStream stream) {
  (void)pool; (void)desc; (void)stream;
  if (out_ag_ptr) *out_ag_ptr = nullptr;
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" size_t onecat_hc_prefill_peer_exchange_workspace_bytes(
    int32_t hidden_size) {
  (void)hidden_size;
  return 0;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_exchange(
    OnecatHcPeerPool pool, const OnecatHcPeerExchangeDesc* desc,
    void** out_ag_ptr, OnecatStream stream) {
  (void)pool; (void)desc; (void)stream;
  if (out_ag_ptr) *out_ag_ptr = nullptr;
  return ONECAT_ERR_UNSUPPORTED;
}

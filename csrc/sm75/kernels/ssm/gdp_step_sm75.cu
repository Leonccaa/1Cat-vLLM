// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Gated DeltaProduct (GDP) Rank-R Householder
// Recurrence + CausalConv1D+SiLU + Gated RMSNorm (Mistral 5 / NemoChonk-95B).
// Register-resident 1-warp-per-v_row state (float4 for Dk=128, float2 for
// Dk=64), zero SMEM, zero inter-token global state traffic, race-free
// out_state_slots snapshots, lmem == 0B.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.

#include "onecat/ops_ssm.h"

#include "kernels/common/sm75_mma.cuh"
#include "kernels/ssm/gdp_chunk_prefill_sm75.cuh"
#include "runtime/internal.hpp"

#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::sigmoid_f32;
using onecat::sm70::softplus_f32;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::resolve_device;
using onecat::sm75::silu_f32;
using onecat::sm75::warp_reduce_sum;

__device__ __forceinline__ int32_t gdp_find_seq(
    const int32_t* __restrict__ qsl, int32_t num_seqs, int32_t tok) {
  int32_t lo = 0;
  int32_t hi = num_seqs;
  while (lo + 1 < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (__ldg(qsl + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const int32_t b = __ldg(qsl + lo);
  const int32_t e = __ldg(qsl + lo + 1);
  return (tok >= b && tok < e) ? lo : -1;
}

// Stage 1-Prefill: Parallel 2D CausalConv1D + SiLU (kernel=4, out_state_slots==null)
// Grid = (ceil_div(conv_dim, 256), ceil_div(num_tokens, 64), num_seqs) -> saturates 68 SMs!
__global__ __launch_bounds__(256, 2) void gdp_conv1d_silu_prefill_k4_sm75_kernel(
    const half* __restrict__ qkv_raw, const half* __restrict__ conv_weight,
    const half* __restrict__ conv_bias, const half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    half* __restrict__ qkv_conv_out, int32_t num_seqs, int32_t conv_dim,
    int32_t qkv_stride) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  if (seq >= num_seqs || c >= conv_dim) return;
  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) return;
  const int32_t q_beg = __ldg(query_start_loc + seq);
  const int32_t q_end = __ldg(query_start_loc + seq + 1);
  const int32_t t0 = q_beg + static_cast<int32_t>(blockIdx.y) * 64;
  if (t0 >= q_end) return;
  const int32_t t1 = min(q_end, t0 + 64);

  const half* cw = conv_weight + static_cast<size_t>(c) * 4u;
  const float w0 = __half2float(__ldg(cw + 0));
  const float w1 = __half2float(__ldg(cw + 1));
  const float w2 = __half2float(__ldg(cw + 2));
  const float w3 = __half2float(__ldg(cw + 3));
  const float bias =
      (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

  const half* st_in =
      conv_state + (static_cast<size_t>(in_slot) * conv_dim + c) * 3u;
  auto load_hist = [&](int32_t tok) -> float {
    if (tok >= q_beg) {
      return __half2float(__ldg(qkv_raw + static_cast<size_t>(tok) * qkv_stride + c));
    }
    const int32_t idx = 3 + (tok - q_beg);
    return (idx >= 0 && idx < 3) ? __half2float(__ldg(st_in + idx)) : 0.0f;
  };
  float tap0 = load_hist(t0 - 3);
  float tap1 = load_hist(t0 - 2);
  float tap2 = load_hist(t0 - 1);
  for (int32_t tok = t0; tok < t1; ++tok) {
    const float cur =
        __half2float(__ldg(qkv_raw + static_cast<size_t>(tok) * qkv_stride + c));
    const float acc =
        fmaf(tap0, w0, fmaf(tap1, w1, fmaf(tap2, w2, fmaf(cur, w3, bias))));
    qkv_conv_out[static_cast<size_t>(tok) * conv_dim + c] =
        __float2half_rn(silu_f32(acc));
    tap0 = tap1;
    tap1 = tap2;
    tap2 = cur;
  }
}

__global__ __launch_bounds__(256, 2) void gdp_conv_state_tail_k4_sm75_kernel(
    const half* __restrict__ qkv_raw, half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t conv_dim, int32_t qkv_stride) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  if (seq >= num_seqs || c >= conv_dim) return;
  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) return;
  const int32_t q_beg = __ldg(query_start_loc + seq);
  const int32_t q_end = __ldg(query_start_loc + seq + 1);
  const int32_t q_len = q_end - q_beg;
  if (q_len <= 0) return;
  half* st = conv_state + (static_cast<size_t>(in_slot) * conv_dim + c) * 3u;
  half h0 = st[0], h1 = st[1], h2 = st[2];
  if (q_len >= 3) {
    h0 = qkv_raw[static_cast<size_t>(q_end - 3) * qkv_stride + c];
    h1 = qkv_raw[static_cast<size_t>(q_end - 2) * qkv_stride + c];
    h2 = qkv_raw[static_cast<size_t>(q_end - 1) * qkv_stride + c];
  } else if (q_len == 2) {
    h0 = h2;
    h1 = qkv_raw[static_cast<size_t>(q_end - 2) * qkv_stride + c];
    h2 = qkv_raw[static_cast<size_t>(q_end - 1) * qkv_stride + c];
  } else {
    h0 = h1;
    h1 = h2;
    h2 = qkv_raw[static_cast<size_t>(q_end - 1) * qkv_stride + c];
  }
  st[0] = h0;
  st[1] = h1;
  st[2] = h2;
}

// Stage 1: CausalConv1D + SiLU on qkv_raw -> qkv_conv_scratch, updating
// conv_state with explicit register taps (aliasing-safe for out_state_slots).
__global__ __launch_bounds__(256, 2) void gdp_conv1d_silu_sm75_kernel(
    const half* qkv_raw, const half* __restrict__ conv_weight,
    const half* __restrict__ conv_bias, half* conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, half* qkv_conv_out,
    int32_t num_seqs, int32_t conv_dim, int32_t conv_kernel,
    int32_t qkv_stride) {
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (seq >= num_seqs || c >= conv_dim) return;

  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) return;
  const int32_t q_beg = __ldg(query_start_loc + seq);
  const int32_t q_end = __ldg(query_start_loc + seq + 1);
  if (q_end <= q_beg) return;

  const int32_t km1 = conv_kernel - 1;
  half* st_in =
      conv_state + (static_cast<size_t>(in_slot) * conv_dim + c) * km1;
  const half* cw = conv_weight + static_cast<size_t>(c) * conv_kernel;
  const float bias =
      (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

  half h0 = (km1 > 0) ? st_in[0] : __float2half_rn(0.0f);
  half h1 = (km1 > 1) ? st_in[1] : __float2half_rn(0.0f);
  half h2 = (km1 > 2) ? st_in[2] : __float2half_rn(0.0f);
  float tap0 = __half2float(h0);
  float tap1 = __half2float(h1);
  float tap2 = __half2float(h2);
  const float w0 = (conv_kernel > 0) ? __half2float(__ldg(cw + 0)) : 0.0f;
  const float w1 = (conv_kernel > 1) ? __half2float(__ldg(cw + 1)) : 0.0f;
  const float w2 = (conv_kernel > 2) ? __half2float(__ldg(cw + 2)) : 0.0f;
  const float w3 = (conv_kernel > 3) ? __half2float(__ldg(cw + 3)) : 0.0f;

  for (int32_t tok = q_beg; tok < q_end; ++tok) {
    const half xh = qkv_raw[static_cast<size_t>(tok) * qkv_stride + c];
    const float cur = __half2float(xh);
    float acc = bias;
    if (conv_kernel == 4) {
      acc = fmaf(tap0, w0, fmaf(tap1, w1, fmaf(tap2, w2, fmaf(cur, w3, acc))));
      h0 = h1;
      h1 = h2;
      h2 = xh;
      tap0 = tap1;
      tap1 = tap2;
      tap2 = cur;
    } else if (km1 == 2) {
      acc = fmaf(tap0, w0, fmaf(tap1, w1, fmaf(cur, w2, acc)));
      h0 = h1;
      h1 = xh;
      tap0 = tap1;
      tap1 = cur;
    } else if (km1 == 1) {
      acc = fmaf(tap0, w0, fmaf(cur, w1, acc));
      h0 = xh;
      tap0 = cur;
    } else {
      acc = fmaf(cur, w0, acc);
    }
    qkv_conv_out[static_cast<size_t>(tok) * conv_dim + c] =
        __float2half_rn(silu_f32(acc));

    if (out_state_slots != nullptr) {
      const int32_t os = __ldg(out_state_slots + tok);
      if (os >= 0) {
        half* st_o =
            conv_state + (static_cast<size_t>(os) * conv_dim + c) * km1;
        if (km1 > 0) st_o[0] = h0;
        if (km1 > 1) st_o[1] = h1;
        if (km1 > 2) st_o[2] = h2;
      }
    }
  }
  if (out_state_slots == nullptr) {
    if (km1 > 0) st_in[0] = h0;
    if (km1 > 1) st_in[1] = h1;
    if (km1 > 2) st_in[2] = h2;
  }
}

// Stage 2A: Register-Resident Vectorized GDP Recurrence (Dk in {64, 128})
// 1 warp per v_row, 4 warps/CTA -> saturates all 68 RTX 2080 Ti SMs, zero SMEM!
template <int32_t kKDim>
struct GdpLaneState;

template <>
struct GdpLaneState<128> {
  float4 s;
  __device__ __forceinline__ void load(const float* p, int32_t lane) {
    s = reinterpret_cast<const float4*>(p)[lane];
  }
  __device__ __forceinline__ void store(float* p, int32_t lane) const {
    reinterpret_cast<float4*>(p)[lane] = s;
  }
  __device__ __forceinline__ void store_cs(float* p, int32_t lane) const {
    __stcs(reinterpret_cast<float4*>(p) + lane, s);
  }
  __device__ __forceinline__ void scale(float g) {
    s.x *= g;
    s.y *= g;
    s.z *= g;
    s.w *= g;
  }
  __device__ __forceinline__ void update(const half* __restrict__ kp, float vr,
                                         float beta, float eps, int32_t lane) {
    const uint2 kh = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const half2*>(&kh.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const half2*>(&kh.y));
    float ksq = fmaf(k01.x, k01.x,
                     fmaf(k01.y, k01.y, fmaf(k23.x, k23.x, k23.y * k23.y)));
    float dot =
        fmaf(s.x, k01.x, fmaf(s.y, k01.y, fmaf(s.z, k23.x, s.w * k23.y)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      ksq += __shfl_xor_sync(0xFFFFFFFFu, ksq, m);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
    }
    const float kinv = rsqrtf(ksq + eps);
    const float ds = beta * (vr - dot * kinv) * kinv;
    s.x = fmaf(ds, k01.x, s.x);
    s.y = fmaf(ds, k01.y, s.y);
    s.z = fmaf(ds, k23.x, s.z);
    s.w = fmaf(ds, k23.y, s.w);
  }
  __device__ __forceinline__ float readout(const half* __restrict__ qp,
                                           float eps, int32_t lane) const {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    const uint2 qh = __ldg(reinterpret_cast<const uint2*>(qp) + lane);
    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qh.x));
    const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qh.y));
    float qsq = fmaf(q01.x, q01.x,
                     fmaf(q01.y, q01.y, fmaf(q23.x, q23.x, q23.y * q23.y)));
    float o = fmaf(s.x, q01.x, fmaf(s.y, q01.y, fmaf(s.z, q23.x, s.w * q23.y)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      qsq += __shfl_xor_sync(0xFFFFFFFFu, qsq, m);
      o += __shfl_xor_sync(0xFFFFFFFFu, o, m);
    }
    return o * (rsqrtf(qsq + eps) * kInvSqrt128);
  }
};

template <>
struct GdpLaneState<64> {
  float2 s;
  __device__ __forceinline__ void load(const float* p, int32_t lane) {
    s = reinterpret_cast<const float2*>(p)[lane];
  }
  __device__ __forceinline__ void store(float* p, int32_t lane) const {
    reinterpret_cast<float2*>(p)[lane] = s;
  }
  __device__ __forceinline__ void store_cs(float* p, int32_t lane) const {
    __stcs(reinterpret_cast<float2*>(p) + lane, s);
  }
  __device__ __forceinline__ void scale(float g) {
    s.x *= g;
    s.y *= g;
  }
  __device__ __forceinline__ void update(const half* __restrict__ kp, float vr,
                                         float beta, float eps, int32_t lane) {
    const uint32_t kh = __ldg(reinterpret_cast<const uint32_t*>(kp) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const half2*>(&kh));
    float ksq = fmaf(k01.x, k01.x, k01.y * k01.y);
    float dot = fmaf(s.x, k01.x, s.y * k01.y);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      ksq += __shfl_xor_sync(0xFFFFFFFFu, ksq, m);
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
    }
    const float kinv = rsqrtf(ksq + eps);
    const float ds = beta * (vr - dot * kinv) * kinv;
    s.x = fmaf(ds, k01.x, s.x);
    s.y = fmaf(ds, k01.y, s.y);
  }
  __device__ __forceinline__ float readout(const half* __restrict__ qp,
                                           float eps, int32_t lane) const {
    constexpr float kInvSqrt64 = 0.125f;
    const uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(qp) + lane);
    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qh));
    float qsq = fmaf(q01.x, q01.x, q01.y * q01.y);
    float o = fmaf(s.x, q01.x, s.y * q01.y);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      qsq += __shfl_xor_sync(0xFFFFFFFFu, qsq, m);
      o += __shfl_xor_sync(0xFFFFFFFFu, o, m);
    }
    return o * (rsqrtf(qsq + eps) * kInvSqrt64);
  }
};

template <int32_t kKDim>
__global__ __launch_bounds__(128, 4) void gdp_recurrence_vec_sm75_kernel(
    const half* __restrict__ qkv_conv, const half* __restrict__ decay_raw,
    const half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, float* ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc,
    float* __restrict__ o_f32_scratch, half* __restrict__ output,
    int32_t num_k_heads, int32_t num_v_heads, int32_t dv, int32_t rank_r,
    int32_t conv_dim, int32_t decay_stride, int32_t beta_stride,
    int32_t out_stride, int32_t num_v_tiles, float qk_l2_eps,
    float decay_lower_bound, bool clamp_decay, bool dt_bias_fp32) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  const int32_t v_tile = lin % num_v_tiles;
  const int32_t hv_seq = lin / num_v_tiles;
  const int32_t vh = hv_seq % num_v_heads;
  const int32_t seq = hv_seq / num_v_heads;

  const int32_t v_row = v_tile * 4 + warp;
  if (v_row >= dv) return;

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  if (eos <= bos) return;

  const int32_t out_dim = num_v_heads * dv;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    if (lane == 0) {
      for (int32_t t = bos; t < eos; ++t) {
        const size_t tok = static_cast<size_t>(t);
        if (o_f32_scratch != nullptr) {
          o_f32_scratch[tok * out_dim + static_cast<size_t>(vh) * dv + v_row] =
              0.0f;
        }
        output[tok * out_stride + static_cast<size_t>(vh) * dv + v_row] =
            __float2half_rn(0.0f);
      }
    }
    return;
  }

  const int32_t kh = vh / (num_v_heads / num_k_heads);
  const int32_t q_dim = num_k_heads * kKDim;
  const int32_t k_dim = q_dim * rank_r;
  const int32_t q_base = kh * kKDim;
  const int32_t k_base = q_dim + kh * rank_r * kKDim;
  const int32_t v_base = q_dim + k_dim + vh * rank_r * dv;
  const int32_t beta_base = vh * rank_r;

  const float neg_exp_a = (lane == 0) ? (-expf(__ldg(a_log + vh))) : 0.0f;
  const float dt_b =
      (lane != 0 || dt_bias == nullptr)
          ? 0.0f
          : (dt_bias_fp32
                 ? __ldg(static_cast<const float*>(dt_bias) + vh)
                 : __half2float(__ldg(static_cast<const half*>(dt_bias) + vh)));

  const size_t slot_stride = static_cast<size_t>(num_v_heads) * dv * kKDim;
  const size_t row_off = (static_cast<size_t>(vh) * dv + v_row) * kKDim;

  GdpLaneState<kKDim> st;
  st.load(ssm_state + static_cast<size_t>(slot) * slot_stride + row_off, lane);

  for (int32_t t = bos; t < eos; ++t) {
    const size_t tok = static_cast<size_t>(t);
    const half* qkv = qkv_conv + tok * conv_dim;

    float g_mul = 0.0f;
    if (lane == 0) {
      const float dr =
          __half2float(__ldg(decay_raw + tok * decay_stride + vh));
      float lg = neg_exp_a * softplus_f32(dr + dt_b);
      if (clamp_decay && lg < decay_lower_bound) lg = decay_lower_bound;
      g_mul = __expf(lg);
    }
    g_mul = __shfl_sync(0xFFFFFFFFu, g_mul, 0);
    st.scale(g_mul);

    for (int32_t r = 0; r < rank_r; ++r) {
      float br = 0.0f;
      if (lane == 0) {
        br = sigmoid_f32(__half2float(
            __ldg(beta_raw + tok * beta_stride + beta_base + r)));
      }
      br = __shfl_sync(0xFFFFFFFFu, br, 0);
      const float vr = __half2float(__ldg(qkv + v_base + r * dv + v_row));
      st.update(qkv + k_base + r * kKDim, vr, br, qk_l2_eps, lane);
    }

    const float ov = st.readout(qkv + q_base, qk_l2_eps, lane);
    if (lane == 0) {
      if (o_f32_scratch != nullptr) {
        o_f32_scratch[tok * out_dim + static_cast<size_t>(vh) * dv + v_row] =
            ov;
      } else {
        output[tok * out_stride + static_cast<size_t>(vh) * dv + v_row] =
            __float2half_rn(ov);
      }
    }

    if (out_state_slots != nullptr) {
      const int32_t oslot = __ldg(out_state_slots + tok);
      if (oslot >= 0) {
        st.store_cs(
            ssm_state + static_cast<size_t>(oslot) * slot_stride + row_off,
            lane);
      }
    }
  }

  if (out_state_slots == nullptr) {
    st.store(ssm_state + static_cast<size_t>(slot) * slot_stride + row_off,
             lane);
  }
}

// Stage 2B: General GDP Recurrence Fallback (arbitrary dk, dv, rank_r)
__global__ __launch_bounds__(32, 8) void gdp_recurrence_gen_sm75_kernel(
    const half* __restrict__ qkv_conv, const half* __restrict__ decay_raw,
    const half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, float* ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc,
    float* __restrict__ o_f32_scratch, half* __restrict__ output,
    int32_t num_k_heads, int32_t num_v_heads, int32_t dk, int32_t dv,
    int32_t rank_r, int32_t conv_dim, int32_t decay_stride, int32_t beta_stride,
    int32_t out_stride, float qk_l2_eps, float decay_lower_bound,
    bool clamp_decay, bool dt_bias_fp32) {
  extern __shared__ float s_row[];
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t v_row = static_cast<int32_t>(blockIdx.x) % dv;
  const int32_t hv_seq = static_cast<int32_t>(blockIdx.x) / dv;
  const int32_t vh = hv_seq % num_v_heads;
  const int32_t seq = hv_seq / num_v_heads;

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  if (eos <= bos) return;

  const int32_t out_dim = num_v_heads * dv;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    if (lane == 0) {
      for (int32_t t = bos; t < eos; ++t) {
        const size_t tok = static_cast<size_t>(t);
        if (o_f32_scratch != nullptr) {
          o_f32_scratch[tok * out_dim + static_cast<size_t>(vh) * dv + v_row] =
              0.0f;
        }
        output[tok * out_stride + static_cast<size_t>(vh) * dv + v_row] =
            __float2half_rn(0.0f);
      }
    }
    return;
  }

  const int32_t kh = vh / (num_v_heads / num_k_heads);
  const int32_t q_dim = num_k_heads * dk;
  const int32_t k_dim = q_dim * rank_r;
  const int32_t q_base = kh * dk;
  const int32_t k_base = q_dim + kh * rank_r * dk;
  const int32_t v_base = q_dim + k_dim + vh * rank_r * dv;
  const int32_t beta_base = vh * rank_r;
  const float inv_sqrt_dk = rsqrtf(static_cast<float>(dk));

  const float neg_exp_a = -expf(__ldg(a_log + vh));
  const float dt_b =
      (dt_bias == nullptr)
          ? 0.0f
          : (dt_bias_fp32
                 ? __ldg(static_cast<const float*>(dt_bias) + vh)
                 : __half2float(__ldg(static_cast<const half*>(dt_bias) + vh)));

  const size_t slot_stride = static_cast<size_t>(num_v_heads) * dv * dk;
  const size_t row_off = (static_cast<size_t>(vh) * dv + v_row) * dk;
  float* st_in = ssm_state + static_cast<size_t>(slot) * slot_stride + row_off;
  for (int32_t d = lane; d < dk; d += 32) s_row[d] = st_in[d];

  for (int32_t t = bos; t < eos; ++t) {
    const size_t tok = static_cast<size_t>(t);
    const half* qkv = qkv_conv + tok * conv_dim;

    const float dr = __half2float(__ldg(decay_raw + tok * decay_stride + vh));
    float lg = neg_exp_a * softplus_f32(dr + dt_b);
    if (clamp_decay && lg < decay_lower_bound) lg = decay_lower_bound;
    const float g_mul = __expf(lg);
    for (int32_t d = lane; d < dk; d += 32) s_row[d] *= g_mul;

    for (int32_t r = 0; r < rank_r; ++r) {
      const half* kp = qkv + k_base + r * dk;
      const float vr = __half2float(__ldg(qkv + v_base + r * dv + v_row));
      const float br = sigmoid_f32(
          __half2float(__ldg(beta_raw + tok * beta_stride + beta_base + r)));
      float ksq = 0.0f, dot = 0.0f;
      for (int32_t d = lane; d < dk; d += 32) {
        const float kd = __half2float(__ldg(kp + d));
        ksq = fmaf(kd, kd, ksq);
        dot = fmaf(s_row[d], kd, dot);
      }
      ksq = warp_reduce_sum(ksq);
      dot = warp_reduce_sum(dot);
      const float kinv = rsqrtf(ksq + qk_l2_eps);
      const float ds = br * (vr - dot * kinv) * kinv;
      for (int32_t d = lane; d < dk; d += 32) {
        s_row[d] = fmaf(ds, __half2float(__ldg(kp + d)), s_row[d]);
      }
    }

    const half* qp = qkv + q_base;
    float qsq = 0.0f, o = 0.0f;
    for (int32_t d = lane; d < dk; d += 32) {
      const float qd = __half2float(__ldg(qp + d));
      qsq = fmaf(qd, qd, qsq);
      o = fmaf(s_row[d], qd, o);
    }
    qsq = warp_reduce_sum(qsq);
    o = warp_reduce_sum(o);
    const float ov = o * (rsqrtf(qsq + qk_l2_eps) * inv_sqrt_dk);
    if (lane == 0) {
      if (o_f32_scratch != nullptr) {
        o_f32_scratch[tok * out_dim + static_cast<size_t>(vh) * dv + v_row] =
            ov;
      } else {
        output[tok * out_stride + static_cast<size_t>(vh) * dv + v_row] =
            __float2half_rn(ov);
      }
    }
    if (out_state_slots != nullptr) {
      const int32_t oslot = __ldg(out_state_slots + tok);
      if (oslot >= 0) {
        float* st_o =
            ssm_state + static_cast<size_t>(oslot) * slot_stride + row_off;
        for (int32_t d = lane; d < dk; d += 32) st_o[d] = s_row[d];
      }
    }
  }
  if (out_state_slots == nullptr) {
    for (int32_t d = lane; d < dk; d += 32) st_in[d] = s_row[d];
  }
}

// Stage 3: Fused Gated RMSNorm (1 warp per (tok, vh), zero SMEM, NaN-safe)
__global__ __launch_bounds__(32, 8) void gdp_gated_rmsnorm_sm75_kernel(
    const float* __restrict__ o_f32_scratch, const half* __restrict__ gate_z,
    const half* __restrict__ o_norm_w, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t num_v_heads, int32_t dv, int32_t z_stride,
    int32_t out_stride, float rms_eps, bool norm_before_gate,
    bool per_channel_norm) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t vh = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const size_t out_base =
      static_cast<size_t>(tok) * out_stride + static_cast<size_t>(vh) * dv;

  const int32_t seq = gdp_find_seq(query_start_loc, num_seqs, tok);
  if (seq < 0 || __ldg(state_slots + seq) < 0) {
    const half zh = __float2half_rn(0.0f);
    for (int32_t d = lane; d < dv; d += 32) output[out_base + d] = zh;
    return;
  }

  const int32_t out_dim = num_v_heads * dv;
  const size_t f32_base =
      static_cast<size_t>(tok) * out_dim + static_cast<size_t>(vh) * dv;
  const size_t z_base =
      static_cast<size_t>(tok) * z_stride + static_cast<size_t>(vh) * dv;
  const half* wb =
      (o_norm_w != nullptr)
          ? (per_channel_norm ? (o_norm_w + static_cast<size_t>(vh) * dv)
                              : o_norm_w)
          : nullptr;

  float sq = 0.0f;
  for (int32_t d = lane; d < dv; d += 32) {
    float x = (o_f32_scratch != nullptr)
                  ? __ldg(o_f32_scratch + f32_base + d)
                  : __half2float(output[out_base + d]);
    if (!norm_before_gate && gate_z != nullptr) {
      x *= silu_f32(__half2float(__ldg(gate_z + z_base + d)));
    }
    sq = fmaf(x, x, sq);
  }
  const float rstd =
      rsqrtf(warp_reduce_sum(sq) / static_cast<float>(dv) + rms_eps);
  for (int32_t d = lane; d < dv; d += 32) {
    float x = (o_f32_scratch != nullptr)
                  ? __ldg(o_f32_scratch + f32_base + d)
                  : __half2float(output[out_base + d]);
    const float gz = (gate_z != nullptr)
                         ? silu_f32(__half2float(__ldg(gate_z + z_base + d)))
                         : 1.0f;
    const float w = (wb != nullptr) ? __half2float(__ldg(wb + d)) : 1.0f;
    float y = norm_before_gate ? ((x * rstd) * w * gz) : ((x * gz * rstd) * w);
    output[out_base + d] = __float2half_rn(y);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_gdp_forward(OnecatSession sess,
                                           const OnecatGdpStepDesc* desc,
                                           OnecatStream stream) {
  if (!desc || desc->num_seqs < 0 || desc->num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->qkv_raw || !desc->conv_weight || !desc->a_log ||
      !desc->ssm_state || !desc->state_slots || !desc->query_start_loc ||
      !desc->qkv_conv_scratch || !desc->output ||
      (desc->conv_kernel > 1 && !desc->conv_state)) {
    onecat::detail::set_last_error("onecat_gdp_forward: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_gdp_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t R = max(1, desc->householder_rank);
  const int32_t dk = desc->k_head_dim;
  const int32_t dv = desc->v_head_dim;
  const int32_t out_dim = desc->num_v_heads * dv;
  const int32_t conv_dim = desc->num_k_heads * dk * (1 + R) + out_dim * R;
  const int32_t qkv_stride =
      (desc->qkv_row_stride > 0) ? desc->qkv_row_stride : conv_dim;
  const int32_t z_stride =
      (desc->z_row_stride > 0) ? desc->z_row_stride : out_dim;
  const int32_t decay_stride =
      (desc->decay_row_stride > 0) ? desc->decay_row_stride : desc->num_v_heads;
  const int32_t beta_stride = (desc->beta_row_stride > 0)
                                  ? desc->beta_row_stride
                                  : (desc->num_v_heads * R);
  const int32_t out_stride =
      (desc->out_row_stride > 0) ? desc->out_row_stride : out_dim;
  const float rms_eps = (desc->rms_eps > 0.0f) ? desc->rms_eps : 1e-5f;
  const float qk_eps = (desc->qk_l2_eps > 0.0f) ? desc->qk_l2_eps : 1e-6f;
  const bool clamp_decay =
      isfinite(desc->decay_lower_bound) && (desc->decay_lower_bound < 0.0f);

  OnecatStatus st = ONECAT_OK;
  if (desc->out_state_slots == nullptr && desc->conv_kernel == 4 &&
      desc->num_tokens >= 64 && desc->num_seqs <= 65535) {
    const dim3 pgrid(static_cast<unsigned>(ceil_div(conv_dim, 256)),
                     static_cast<unsigned>(ceil_div(desc->num_tokens, 64)),
                     static_cast<unsigned>(desc->num_seqs));
    gdp_conv1d_silu_prefill_k4_sm75_kernel<<<pgrid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->qkv_raw),
        static_cast<const half*>(desc->conv_weight),
        static_cast<const half*>(desc->conv_bias),
        static_cast<const half*>(desc->conv_state), desc->state_slots,
        desc->query_start_loc, static_cast<half*>(desc->qkv_conv_scratch),
        desc->num_seqs, conv_dim, qkv_stride);
    st = check_kernel_launch("gdp_conv1d_silu_prefill_k4_sm75");
    if (st != ONECAT_OK) return st;
    const dim3 tgrid(static_cast<unsigned>(ceil_div(conv_dim, 256)),
                     static_cast<unsigned>(desc->num_seqs));
    gdp_conv_state_tail_k4_sm75_kernel<<<tgrid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->qkv_raw),
        static_cast<half*>(desc->conv_state), desc->state_slots,
        desc->query_start_loc, desc->num_seqs, conv_dim, qkv_stride);
    st = check_kernel_launch("gdp_conv_state_tail_k4_sm75");
    if (st != ONECAT_OK) return st;
  } else {
    const dim3 cgrid(static_cast<unsigned>(ceil_div(conv_dim, 256)),
                     static_cast<unsigned>(desc->num_seqs));
    gdp_conv1d_silu_sm75_kernel<<<cgrid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->qkv_raw),
        static_cast<const half*>(desc->conv_weight),
        static_cast<const half*>(desc->conv_bias),
        static_cast<half*>(desc->conv_state), desc->state_slots,
        desc->out_state_slots, desc->query_start_loc,
        static_cast<half*>(desc->qkv_conv_scratch), desc->num_seqs, conv_dim,
        desc->conv_kernel, qkv_stride);
    st = check_kernel_launch("gdp_conv1d_silu_sm75");
    if (st != ONECAT_OK) return st;
  }

  bool ran_chunked_wy = false;
  if (desc->out_state_slots == nullptr && R == 3 && dk == 128 && dv == 64 &&
      ((reinterpret_cast<uintptr_t>(desc->qkv_conv_scratch) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->ssm_state) & 15u) == 0u) &&
      ((conv_dim & 3) == 0)) {
    st = onecat::sm75::gdp_detail::try_launch_gdp_chunk_prefill_sm75(
        sess, static_cast<const half*>(desc->qkv_conv_scratch),
        static_cast<const half*>(desc->decay_raw),
        static_cast<const half*>(desc->beta_raw),
        static_cast<const float*>(desc->a_log), desc->dt_bias,
        static_cast<float*>(desc->ssm_state), desc->state_slots,
        desc->query_start_loc, desc->o_f32_scratch,
        static_cast<half*>(desc->output), desc->num_seqs, desc->num_tokens,
        desc->num_k_heads, desc->num_v_heads, conv_dim, decay_stride,
        beta_stride, out_stride, qk_eps, desc->decay_lower_bound, clamp_decay,
        desc->dt_bias_fp32, cu_stream, &ran_chunked_wy);
    if (st != ONECAT_OK) return st;
  }
  const bool aligned_vec =
      ((reinterpret_cast<uintptr_t>(desc->qkv_conv_scratch) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->ssm_state) & 15u) == 0u) &&
      ((conv_dim & 3) == 0);
  if (!ran_chunked_wy && aligned_vec && (dk == 128 || dk == 64)) {
    const int32_t num_v_tiles = ceil_div(dv, 4);
    const unsigned grid_x = static_cast<unsigned>(
        desc->num_seqs * desc->num_v_heads * num_v_tiles);
    if (dk == 128) {
      gdp_recurrence_vec_sm75_kernel<128><<<grid_x, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->qkv_conv_scratch),
          static_cast<const half*>(desc->decay_raw),
          static_cast<const half*>(desc->beta_raw),
          static_cast<const float*>(desc->a_log), desc->dt_bias,
          static_cast<float*>(desc->ssm_state), desc->state_slots,
          desc->out_state_slots, desc->query_start_loc, desc->o_f32_scratch,
          static_cast<half*>(desc->output), desc->num_k_heads,
          desc->num_v_heads, dv, R, conv_dim, decay_stride, beta_stride,
          out_stride, num_v_tiles, qk_eps, desc->decay_lower_bound, clamp_decay,
          desc->dt_bias_fp32);
    } else {
      gdp_recurrence_vec_sm75_kernel<64><<<grid_x, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->qkv_conv_scratch),
          static_cast<const half*>(desc->decay_raw),
          static_cast<const half*>(desc->beta_raw),
          static_cast<const float*>(desc->a_log), desc->dt_bias,
          static_cast<float*>(desc->ssm_state), desc->state_slots,
          desc->out_state_slots, desc->query_start_loc, desc->o_f32_scratch,
          static_cast<half*>(desc->output), desc->num_k_heads,
          desc->num_v_heads, dv, R, conv_dim, decay_stride, beta_stride,
          out_stride, num_v_tiles, qk_eps, desc->decay_lower_bound, clamp_decay,
          desc->dt_bias_fp32);
    }
    st = check_kernel_launch("gdp_recurrence_vec_sm75");
  } else if (!ran_chunked_wy) {
    const unsigned grid_x =
        static_cast<unsigned>(desc->num_seqs * desc->num_v_heads * dv);
    const size_t smem = static_cast<size_t>(dk) * sizeof(float);
    if (smem > kSm75MaxSharedBytes) return ONECAT_ERR_UNSUPPORTED;
    gdp_recurrence_gen_sm75_kernel<<<grid_x, 32, smem, cu_stream>>>(
        static_cast<const half*>(desc->qkv_conv_scratch),
        static_cast<const half*>(desc->decay_raw),
        static_cast<const half*>(desc->beta_raw),
        static_cast<const float*>(desc->a_log), desc->dt_bias,
        static_cast<float*>(desc->ssm_state), desc->state_slots,
        desc->out_state_slots, desc->query_start_loc, desc->o_f32_scratch,
        static_cast<half*>(desc->output), desc->num_k_heads, desc->num_v_heads,
        dk, dv, R, conv_dim, decay_stride, beta_stride, out_stride, qk_eps,
        desc->decay_lower_bound, clamp_decay, desc->dt_bias_fp32);
    st = check_kernel_launch("gdp_recurrence_gen_sm75");
  }
  if (st != ONECAT_OK) return st;

  if (desc->gate_z != nullptr || desc->o_norm_weight != nullptr) {
    const dim3 ngrid(static_cast<unsigned>(desc->num_tokens),
                     static_cast<unsigned>(desc->num_v_heads));
    gdp_gated_rmsnorm_sm75_kernel<<<ngrid, 32, 0, cu_stream>>>(
        desc->o_f32_scratch, static_cast<const half*>(desc->gate_z),
        static_cast<const half*>(desc->o_norm_weight), desc->state_slots,
        desc->query_start_loc, static_cast<half*>(desc->output), desc->num_seqs,
        desc->num_v_heads, dv, z_stride, out_stride, rms_eps,
        desc->norm_before_gate, desc->per_channel_norm_weight);
    st = check_kernel_launch("gdp_gated_rmsnorm_sm75");
  }
  return st;
}

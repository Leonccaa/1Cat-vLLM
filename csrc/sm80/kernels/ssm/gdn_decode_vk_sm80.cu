// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 Coalesced float4 GDN Decode & Spec-Verify
// (StateVK Layout: S[V=128, K=128], contiguous along K).
//
// Two zero-spill (lmem == 0B) SM80 kernels:
//   1. gdn_decode_vk_splitv4_128_sm80_kernel (4 CTAs/head, 128T, 8 CTAs/SM):
//      Eliminates A100 108-SM wave tails across C=1/4/8 for BOTH Base decode
//      (seq_len == 1) and MTP/speculative verify (seq_len > 1 + out_state_slots).
//      Zero shared-memory DeltaRule reductions — pure warp-shuffle along K=128!
//   2. gdn_decode_vk_vec4_128_sm80_kernel (1 CTA/head, 512T, 2 CTAs/SM):
//      Zero-workspace fallback for large batches (C>=12) or workspace==nullptr.
//
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "kernels/ssm/gdn_common.cuh"

namespace {

static __device__ __forceinline__ float4 vk_ld_cs_f4(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

static __device__ __forceinline__ void vk_st_cs_f4(float4* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

// Explicit 8-row x 4-col FP32 register tile (NO arrays -> guaranteed lmem == 0).
// Each warp owns 8 contiguous V-rows; 32 lanes cover all K=128 (4 contiguous
// floats per lane = 512B coalesced streaming transaction per row!).
struct StateVk8x4 {
  float4 r0, r1, r2, r3, r4, r5, r6, r7;

  __device__ __forceinline__ void load(const float4* __restrict__ base) {
    r0 = vk_ld_cs_f4(base + 0 * 32);
    r1 = vk_ld_cs_f4(base + 1 * 32);
    r2 = vk_ld_cs_f4(base + 2 * 32);
    r3 = vk_ld_cs_f4(base + 3 * 32);
    r4 = vk_ld_cs_f4(base + 4 * 32);
    r5 = vk_ld_cs_f4(base + 5 * 32);
    r6 = vk_ld_cs_f4(base + 6 * 32);
    r7 = vk_ld_cs_f4(base + 7 * 32);
  }

  __device__ __forceinline__ void store(float4* __restrict__ base) const {
    vk_st_cs_f4(base + 0 * 32, r0);
    vk_st_cs_f4(base + 1 * 32, r1);
    vk_st_cs_f4(base + 2 * 32, r2);
    vk_st_cs_f4(base + 3 * 32, r3);
    vk_st_cs_f4(base + 4 * 32, r4);
    vk_st_cs_f4(base + 5 * 32, r5);
    vk_st_cs_f4(base + 6 * 32, r6);
    vk_st_cs_f4(base + 7 * 32, r7);
  }

  __device__ __forceinline__ void delta_step(
      float decay, float beta, float4 kv, float4 qv,
      const float* __restrict__ v_row_smem, float* __restrict__ o_row_smem,
      int lane) {
    auto step_one = [&](float4& r, int idx) {
      r.x *= decay;
      r.y *= decay;
      r.z *= decay;
      r.w *= decay;
      const float p_kv =
          fmaf(r.x, kv.x, fmaf(r.y, kv.y, fmaf(r.z, kv.z, r.w * kv.w)));
      const float kv_mem = warp_reduce_sum(p_kv);
      const float delta = (v_row_smem[idx] - kv_mem) * beta;
      r.x = fmaf(kv.x, delta, r.x);
      r.y = fmaf(kv.y, delta, r.y);
      r.z = fmaf(kv.z, delta, r.z);
      r.w = fmaf(kv.w, delta, r.w);
      const float p_o =
          fmaf(r.x, qv.x, fmaf(r.y, qv.y, fmaf(r.z, qv.z, r.w * qv.w)));
      const float o_val = warp_reduce_sum(p_o);
      if (lane == 0) o_row_smem[idx] = o_val;
    };
    step_one(r0, 0);
    step_one(r1, 1);
    step_one(r2, 2);
    step_one(r3, 3);
    step_one(r4, 4);
    step_one(r5, 5);
    step_one(r6, 6);
    step_one(r7, 7);
  }
};

// ============================================================================
// Kernel 1: 4-CTA/Head Split-V4 Coalesced StateVK Decode & Spec-Verify
// 128T/CTA (4 warps x 32 lanes), 8 CTAs/SM -> 864 CTAs/wave on A100!
// ============================================================================

template <bool HasBias>
__global__ __launch_bounds__(128, 8) void gdn_decode_vk_splitv4_128_sm80_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ b,
    const __half* __restrict__ a, const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ conv_state_ro,
    float* __restrict__ ssm_state, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, float4* __restrict__ ws_o_f4,
    int32_t num_k_heads, int32_t num_v_heads, bool dt_bias_fp32) {
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_k[128];
  __shared__ __align__(16) float s_v_loc[32];
  __shared__ __align__(16) float s_o_loc[32];
  __shared__ float s_q_win[3][128];
  __shared__ float s_k_win[3][128];
  __shared__ float s_v_win[3][32];
  __shared__ float s_q_warp[4];
  __shared__ float s_k_warp[4];
  __shared__ float s_scalars[4];  // [0]=neg_exp_a, [1]=dt_b, [2]=decay, [3]=beta
  __shared__ int32_t s_meta[4];   // [0]=bos, [1]=slen, [2]=slot, [3]=kh

  const int32_t vh = static_cast<int32_t>(blockIdx.x) >> 2;
  const int32_t v_qtr = static_cast<int32_t>(blockIdx.x) & 3;
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (tid == 0) {
    const int32_t bos = query_start_loc[seq];
    const int32_t slen = query_start_loc[seq + 1] - bos;
    const int32_t slot = state_slots[seq];
    s_meta[0] = bos;
    s_meta[1] = slen;
    s_meta[2] = slot;
    s_meta[3] = vh / (num_v_heads / num_k_heads);
    if (slen > 0 && slot >= 0) {
      s_scalars[0] = -expf(__ldg(a_log + vh));
      s_scalars[1] =
          dt_bias_fp32
              ? __ldg(static_cast<const float*>(dt_bias) + vh)
              : __half2float(__ldg(static_cast<const __half*>(dt_bias) + vh));
    }
  }
  __syncthreads();

  const int32_t slen = s_meta[1];
  if (slen <= 0) return;
  const int32_t bos = s_meta[0];
  const int32_t slot = s_meta[2];
  if (slot < 0) {
    if (tid < 8) {
      for (int32_t t = 0; t < slen; ++t) {
        const int64_t tok = static_cast<int64_t>(bos + t);
        ws_o_f4[(tok * num_v_heads + vh) * 32 + v_qtr * 8 + tid] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    return;
  }

  // Issue 512B-coalesced streaming state load BEFORE Conv1D to hide HBM latency!
  const int32_t v_row_base = v_qtr * 32 + warp * 8;
  const int32_t st_off = v_row_base * 32 + lane;
  float4* st_ptr = reinterpret_cast<float4*>(ssm_state) +
                   (static_cast<int64_t>(slot) * num_v_heads + vh) * 4096 +
                   st_off;
  StateVk8x4 st;
  st.load(st_ptr);

  const int32_t kh = s_meta[3];
  const int32_t q_dim = num_k_heads * 128;
  const int32_t qkv_dim = 2 * q_dim + num_v_heads * 128;
  const int64_t conv_slot_off = static_cast<int64_t>(slot) * qkv_dim * 3;
  const int32_t q_ch = kh * 128 + tid;
  const int32_t k_ch = q_dim + kh * 128 + tid;
  const int32_t v_ch = 2 * q_dim + vh * 128 + v_qtr * 32 + tid;

  if (slen > 1) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s_q_win[j][tid] = __half2float(
          __ldg(conv_state_ro + conv_slot_off + static_cast<int64_t>(q_ch) * 3 + j));
      s_k_win[j][tid] = __half2float(
          __ldg(conv_state_ro + conv_slot_off + static_cast<int64_t>(k_ch) * 3 + j));
    }
    if (tid < 32) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        s_v_win[j][tid] = __half2float(
            __ldg(conv_state_ro + conv_slot_off + static_cast<int64_t>(v_ch) * 3 + j));
      }
    }
  }

  constexpr float kInvSqrtK = 0.08838834764831845f;
  const bool multi = (slen > 1);

  for (int32_t t = 0; t < slen; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const __half* qkv_row = qkv + tok * qkv_dim;

    auto conv_step = [&](int32_t ch, float* w0, float* w1, float* w2,
                         float x) -> float {
      const __half* cw = conv_weight + static_cast<int64_t>(ch) * 4;
      float acc = 0.0f;
      if constexpr (HasBias) {
        acc = __half2float(__ldg(conv_bias + ch));
      }
      acc = fmaf(x, __half2float(__ldg(cw + 3)), acc);
      if (multi) {
        const float h2 = *w2;
        const float h1 = *w1;
        const float h0 = *w0;
        acc = fmaf(h2, __half2float(__ldg(cw + 2)), acc);
        acc = fmaf(h1, __half2float(__ldg(cw + 1)), acc);
        acc = fmaf(h0, __half2float(__ldg(cw + 0)), acc);
        *w0 = h1;
        *w1 = h2;
        *w2 = x;
      } else {
        const __half* cs =
            conv_state_ro + conv_slot_off + static_cast<int64_t>(ch) * 3;
        acc = fmaf(__half2float(__ldg(cs + 2)), __half2float(__ldg(cw + 2)), acc);
        acc = fmaf(__half2float(__ldg(cs + 1)), __half2float(__ldg(cw + 1)), acc);
        acc = fmaf(__half2float(__ldg(cs + 0)), __half2float(__ldg(cw + 0)), acc);
      }
      return silu_f32(acc);
    };

    const float q_act = conv_step(q_ch, &s_q_win[0][tid], &s_q_win[1][tid],
                                  &s_q_win[2][tid],
                                  __half2float(__ldg(qkv_row + q_ch)));
    s_q[tid] = q_act;
    const float q_wsq = warp_reduce_sum(q_act * q_act);
    if (lane == 0) s_q_warp[warp] = q_wsq;

    const float k_act = conv_step(k_ch, &s_k_win[0][tid], &s_k_win[1][tid],
                                  &s_k_win[2][tid],
                                  __half2float(__ldg(qkv_row + k_ch)));
    s_k[tid] = k_act;
    const float k_wsq = warp_reduce_sum(k_act * k_act);
    if (lane == 0) s_k_warp[warp] = k_wsq;

    if (tid < 32) {
      s_v_loc[tid] = conv_step(v_ch, &s_v_win[0][tid], &s_v_win[1][tid],
                               &s_v_win[2][tid],
                               __half2float(__ldg(qkv_row + v_ch)));
    }
    if (tid == 0) {
      const float a_val = __half2float(__ldg(a + tok * num_v_heads + vh));
      const float b_val = __half2float(__ldg(b + tok * num_v_heads + vh));
      s_scalars[2] = expf(s_scalars[0] * softplus_f32(a_val + s_scalars[1]));
      s_scalars[3] = sigmoid_f32(b_val);
    }
    __syncthreads();

    const float q_sq_tot = s_q_warp[0] + s_q_warp[1] + s_q_warp[2] + s_q_warp[3];
    const float k_sq_tot = s_k_warp[0] + s_k_warp[1] + s_k_warp[2] + s_k_warp[3];
    s_q[tid] *= rsqrtf(q_sq_tot + 1e-6f) * kInvSqrtK;
    s_k[tid] *= rsqrtf(k_sq_tot + 1e-6f);
    __syncthreads();

    const float4 kv = reinterpret_cast<const float4*>(s_k)[lane];
    const float4 qv = reinterpret_cast<const float4*>(s_q)[lane];
    st.delta_step(s_scalars[2], s_scalars[3], kv, qv, &s_v_loc[warp * 8],
                  &s_o_loc[warp * 8], lane);

    if (out_state_slots != nullptr) {
      const int32_t out_slot = __ldg(out_state_slots + tok);
      if (out_slot >= 0) {
        st.store(reinterpret_cast<float4*>(ssm_state) +
                 (static_cast<int64_t>(out_slot) * num_v_heads + vh) * 4096 +
                 st_off);
      }
    }
    __syncthreads();

    if (tid < 8) {
      ws_o_f4[(tok * num_v_heads + vh) * 32 + v_qtr * 8 + tid] =
          reinterpret_cast<const float4*>(s_o_loc)[tid];
    }
    if (t + 1 < slen) __syncthreads();
  }

  if (out_state_slots == nullptr) {
    st.store(st_ptr);
  }
}

__global__ __launch_bounds__(32, 32) void gdn_decode_vk_rmsnorm_128_sm80_kernel(
    const float4* __restrict__ ws_o_f4, const __half* __restrict__ z,
    const __half* __restrict__ norm_weight,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_v_heads, float rms_eps, bool gemma_norm) {
  const int32_t vh = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t v4 = static_cast<int32_t>(threadIdx.x);
  const int32_t bos = query_start_loc[seq];
  const int32_t slen = query_start_loc[seq + 1] - bos;
  if (slen <= 0) return;
  const int32_t slot = state_slots[seq];
  const int64_t v_dim = static_cast<int64_t>(num_v_heads) * 128;
  if (slot < 0) {
    for (int32_t t = 0; t < slen; ++t) {
      const int64_t z_off = static_cast<int64_t>(bos + t) * v_dim + vh * 128 + v4 * 4;
      *reinterpret_cast<uint2*>(output + z_off) = make_uint2(0u, 0u);
    }
    return;
  }

  const uint2 nw_pack = *reinterpret_cast<const uint2*>(norm_weight + v4 * 4);
  const float2 nw01 = __half22float2(*reinterpret_cast<const __half2*>(&nw_pack.x));
  const float2 nw23 = __half22float2(*reinterpret_cast<const __half2*>(&nw_pack.y));
  const float gb = gemma_norm ? 1.0f : 0.0f;
  const float w0 = nw01.x + gb;
  const float w1 = nw01.y + gb;
  const float w2 = nw23.x + gb;
  const float w3 = nw23.y + gb;
  const bool is_sigmoid = (rms_eps < 0.0f);
  const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
  auto gate_fn = [&](float zv) {
    return is_sigmoid ? (1.0f / (1.0f + __expf(-zv))) : silu_f32(zv);
  };

  for (int32_t t = 0; t < slen; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    float4 o_v = ws_o_f4[(tok * num_v_heads + vh) * 32 + v4];
    const float o_sq =
        fmaf(o_v.x, o_v.x, fmaf(o_v.y, o_v.y, fmaf(o_v.z, o_v.z, o_v.w * o_v.w)));
    const float o_sq_tot = warp_reduce_sum(o_sq);
    const float rstd = rsqrtf(o_sq_tot * (1.0f / 128.0f) + eps_abs);
    const int64_t z_off = tok * v_dim + vh * 128 + v4 * 4;
    const uint2 z_pack = *reinterpret_cast<const uint2*>(z + z_off);
    const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&z_pack.x));
    const __half2 h01 = __floats2half2_rn(
        (o_v.x * rstd) * w0 * gate_fn(z01.x),
        (o_v.y * rstd) * w1 * gate_fn(z01.y));
    const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&z_pack.y));
    const __half2 h23 = __floats2half2_rn(
        (o_v.z * rstd) * w2 * gate_fn(z23.x),
        (o_v.w * rstd) * w3 * gate_fn(z23.y));
    *reinterpret_cast<uint2*>(output + z_off) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23));
  }
}

// ============================================================================
// Kernel 2: 1-CTA/Head Coalesced StateVK Fused Decode (Zero Workspace!)
// 512T/CTA (16 warps x 32 lanes), 2 CTAs/SM -> fused Gated RMSNorm in Warp 0.
// ============================================================================

template <bool HasBias>
__global__ __launch_bounds__(512, 2) void gdn_decode_vk_vec4_128_sm80_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ z,
    const __half* __restrict__ b, const __half* __restrict__ a,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ norm_weight,
    const __half* __restrict__ conv_state_ro, float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_k_heads, int32_t num_v_heads, float rms_eps, bool dt_bias_fp32,
    bool gemma_norm) {
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_k[128];
  __shared__ __align__(16) float s_v[128];
  __shared__ __align__(16) float s_o[128];
  __shared__ __align__(16) float s_norm_w[128];
  __shared__ float s_q_win[3][128];
  __shared__ float s_k_win[3][128];
  __shared__ float s_v_win[3][128];
  __shared__ float s_q_warp[4];
  __shared__ float s_k_warp[4];
  __shared__ float s_scalars[4];
  __shared__ int32_t s_meta[4];

  const int32_t vh = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (tid == 0) {
    const int32_t bos = query_start_loc[seq];
    const int32_t slen = query_start_loc[seq + 1] - bos;
    const int32_t slot = state_slots[seq];
    s_meta[0] = bos;
    s_meta[1] = slen;
    s_meta[2] = slot;
    s_meta[3] = vh / (num_v_heads / num_k_heads);
    if (slen > 0 && slot >= 0) {
      s_scalars[0] = -expf(__ldg(a_log + vh));
      s_scalars[1] =
          dt_bias_fp32
              ? __ldg(static_cast<const float*>(dt_bias) + vh)
              : __half2float(__ldg(static_cast<const __half*>(dt_bias) + vh));
    }
  }
  __syncthreads();

  if (s_meta[1] <= 0) return;
  if (s_meta[2] < 0) {
    if (tid < 128) {
      const int32_t v_dim = num_v_heads * 128;
      for (int32_t t = 0; t < s_meta[1]; ++t) {
        output[static_cast<int64_t>(s_meta[0] + t) * v_dim + vh * 128 + tid] =
            __float2half_rn(0.0f);
      }
    }
    return;
  }

  StateVk8x4 st;
  {
    const uint32_t tx = threadIdx.x;
    const int32_t st_off = static_cast<int32_t>(((tx >> 5) << 8) | (tx & 31u));
    st.load(reinterpret_cast<const float4*>(ssm_state) +
            (static_cast<int64_t>(s_meta[2]) * num_v_heads + vh) * 4096 +
            st_off);
  }

  if (tid < 128) {
    float nw = __half2float(__ldg(norm_weight + tid));
    if (gemma_norm) nw += 1.0f;
    s_norm_w[tid] = nw;
    if (s_meta[1] > 1) {
      const int32_t kh = s_meta[3];
      const int32_t q_dim = num_k_heads * 128;
      const int32_t qkv_dim = 2 * q_dim + num_v_heads * 128;
      const int64_t conv_slot_off =
          static_cast<int64_t>(s_meta[2]) * qkv_dim * 3;
      const int32_t q_ch = kh * 128 + tid;
      const int32_t k_ch = q_dim + kh * 128 + tid;
      const int32_t v_ch = 2 * q_dim + vh * 128 + tid;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        s_q_win[j][tid] = __half2float(
            __ldg(conv_state_ro + conv_slot_off + static_cast<int64_t>(q_ch) * 3 + j));
        s_k_win[j][tid] = __half2float(
            __ldg(conv_state_ro + conv_slot_off + static_cast<int64_t>(k_ch) * 3 + j));
        s_v_win[j][tid] = __half2float(
            __ldg(conv_state_ro + conv_slot_off + static_cast<int64_t>(v_ch) * 3 + j));
      }
    }
  }

  constexpr float kInvSqrtK = 0.08838834764831845f;

  for (int32_t t = 0; t < s_meta[1]; ++t) {
    const int64_t tok = static_cast<int64_t>(s_meta[0] + t);
    if (tid < 128) {
      const int32_t kh = s_meta[3];
      const int32_t q_dim = num_k_heads * 128;
      const int32_t qkv_dim = 2 * q_dim + num_v_heads * 128;
      const int64_t conv_slot_off =
          static_cast<int64_t>(s_meta[2]) * qkv_dim * 3;
      const __half* qkv_row = qkv + tok * qkv_dim;
      const bool multi = (s_meta[1] > 1);
      auto conv_step = [&](int32_t ch, float win[3][128], float x) -> float {
        const __half* cw = conv_weight + static_cast<int64_t>(ch) * 4;
        float acc = 0.0f;
        if constexpr (HasBias) {
          acc = __half2float(__ldg(conv_bias + ch));
        }
        acc = fmaf(x, __half2float(__ldg(cw + 3)), acc);
        if (multi) {
          const float h2 = win[2][tid];
          const float h1 = win[1][tid];
          const float h0 = win[0][tid];
          acc = fmaf(h2, __half2float(__ldg(cw + 2)), acc);
          acc = fmaf(h1, __half2float(__ldg(cw + 1)), acc);
          acc = fmaf(h0, __half2float(__ldg(cw + 0)), acc);
          win[0][tid] = h1;
          win[1][tid] = h2;
          win[2][tid] = x;
        } else {
          const __half* cs =
              conv_state_ro + conv_slot_off + static_cast<int64_t>(ch) * 3;
          acc = fmaf(__half2float(__ldg(cs + 2)), __half2float(__ldg(cw + 2)), acc);
          acc = fmaf(__half2float(__ldg(cs + 1)), __half2float(__ldg(cw + 1)), acc);
          acc = fmaf(__half2float(__ldg(cs + 0)), __half2float(__ldg(cw + 0)), acc);
        }
        return silu_f32(acc);
      };

      const int32_t q_ch = kh * 128 + tid;
      const float q_act = conv_step(q_ch, s_q_win, __half2float(__ldg(qkv_row + q_ch)));
      s_q[tid] = q_act;
      const float q_wsq = warp_reduce_sum(q_act * q_act);
      if (lane == 0) s_q_warp[warp] = q_wsq;

      const int32_t k_ch = q_dim + kh * 128 + tid;
      const float k_act = conv_step(k_ch, s_k_win, __half2float(__ldg(qkv_row + k_ch)));
      s_k[tid] = k_act;
      const float k_wsq = warp_reduce_sum(k_act * k_act);
      if (lane == 0) s_k_warp[warp] = k_wsq;

      const int32_t v_ch = 2 * q_dim + vh * 128 + tid;
      s_v[tid] = conv_step(v_ch, s_v_win, __half2float(__ldg(qkv_row + v_ch)));
    }
    if (tid == 0) {
      const float a_val = __half2float(__ldg(a + tok * num_v_heads + vh));
      const float b_val = __half2float(__ldg(b + tok * num_v_heads + vh));
      s_scalars[2] = expf(s_scalars[0] * softplus_f32(a_val + s_scalars[1]));
      s_scalars[3] = sigmoid_f32(b_val);
    }
    __syncthreads();

    if (tid < 128) {
      const float q_sq_tot = s_q_warp[0] + s_q_warp[1] + s_q_warp[2] + s_q_warp[3];
      const float k_sq_tot = s_k_warp[0] + s_k_warp[1] + s_k_warp[2] + s_k_warp[3];
      s_q[tid] *= rsqrtf(q_sq_tot + 1e-6f) * kInvSqrtK;
      s_k[tid] *= rsqrtf(k_sq_tot + 1e-6f);
    }
    __syncthreads();

    const float4 kv = reinterpret_cast<const float4*>(s_k)[lane];
    const float4 qv = reinterpret_cast<const float4*>(s_q)[lane];
    st.delta_step(s_scalars[2], s_scalars[3], kv, qv, &s_v[warp * 8],
                  &s_o[warp * 8], lane);

    if (out_state_slots != nullptr) {
      const int32_t out_slot = __ldg(out_state_slots + tok);
      if (out_slot >= 0) {
        const uint32_t tx = threadIdx.x;
        const int32_t st_off =
            static_cast<int32_t>(((tx >> 5) << 8) | (tx & 31u));
        st.store(reinterpret_cast<float4*>(ssm_state) +
                 (static_cast<int64_t>(out_slot) * num_v_heads + vh) * 4096 +
                 st_off);
      }
    }
    __syncthreads();

    if (warp == 0) {
      float4 o_v = reinterpret_cast<const float4*>(s_o)[lane];
      const float o_sq =
          fmaf(o_v.x, o_v.x, fmaf(o_v.y, o_v.y, fmaf(o_v.z, o_v.z, o_v.w * o_v.w)));
      const float o_sq_tot = warp_reduce_sum(o_sq);
      const bool is_sigmoid = (rms_eps < 0.0f);
      const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
      const float rstd = rsqrtf(o_sq_tot * (1.0f / 128.0f) + eps_abs);
      const int64_t z_off = tok * (num_v_heads * 128) + vh * 128 + lane * 4;
      const uint2 z_pack = *reinterpret_cast<const uint2*>(z + z_off);
      auto gate_fn = [&](float zv) {
        return is_sigmoid ? (1.0f / (1.0f + __expf(-zv))) : silu_f32(zv);
      };
      const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&z_pack.x));
      const __half2 h01 = __floats2half2_rn(
          (o_v.x * rstd) * s_norm_w[lane * 4 + 0] * gate_fn(z01.x),
          (o_v.y * rstd) * s_norm_w[lane * 4 + 1] * gate_fn(z01.y));
      const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&z_pack.y));
      const __half2 h23 = __floats2half2_rn(
          (o_v.z * rstd) * s_norm_w[lane * 4 + 2] * gate_fn(z23.x),
          (o_v.w * rstd) * s_norm_w[lane * 4 + 3] * gate_fn(z23.y));
      *reinterpret_cast<uint2*>(output + z_off) = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01),
          *reinterpret_cast<const uint32_t*>(&h23));
    }
    if (t + 1 < s_meta[1]) __syncthreads();
  }

  if (out_state_slots == nullptr) {
    const uint32_t tx = threadIdx.x;
    const int32_t st_off = static_cast<int32_t>(((tx >> 5) << 8) | (tx & 31u));
    st.store(reinterpret_cast<float4*>(ssm_state) +
             (static_cast<int64_t>(s_meta[2]) * num_v_heads + vh) * 4096 +
             st_off);
  }
}

}  // namespace

namespace onecat::gdn_detail {

OnecatStatus try_launch_gdn_decode_vk_sm80(const OnecatGdnStepDesc* desc,
                                           cudaStream_t cu_stream,
                                           bool* ran_vk) {
  *ran_vk = false;
  const int32_t total_heads = desc->num_v_heads * desc->num_seqs;
  const size_t need_bytes =
      static_cast<size_t>(desc->num_tokens) * desc->num_v_heads * 128u * sizeof(float);
  const bool has_bias = (desc->conv_bias != nullptr);
  if (desc->workspace != nullptr && desc->workspace_bytes >= need_bytes &&
      total_heads <= 320) {
    const dim3 g1(static_cast<unsigned>(desc->num_v_heads * 4),
                  static_cast<unsigned>(desc->num_seqs));
    if (has_bias) {
      gdn_decode_vk_splitv4_128_sm80_kernel<true><<<g1, 128, 0, cu_stream>>>(
          static_cast<const __half*>(desc->qkv),
          static_cast<const __half*>(desc->b),
          static_cast<const __half*>(desc->a),
          static_cast<const __half*>(desc->conv_weight),
          static_cast<const __half*>(desc->conv_bias),
          static_cast<const float*>(desc->a_log), desc->dt_bias,
          static_cast<const __half*>(desc->conv_state),
          static_cast<float*>(desc->ssm_state), desc->state_slots,
          desc->out_state_slots, desc->query_start_loc,
          static_cast<float4*>(desc->workspace), desc->num_k_heads,
          desc->num_v_heads, desc->dt_bias_fp32);
    } else {
      gdn_decode_vk_splitv4_128_sm80_kernel<false><<<g1, 128, 0, cu_stream>>>(
          static_cast<const __half*>(desc->qkv),
          static_cast<const __half*>(desc->b),
          static_cast<const __half*>(desc->a),
          static_cast<const __half*>(desc->conv_weight),
          static_cast<const __half*>(desc->conv_bias),
          static_cast<const float*>(desc->a_log), desc->dt_bias,
          static_cast<const __half*>(desc->conv_state),
          static_cast<float*>(desc->ssm_state), desc->state_slots,
          desc->out_state_slots, desc->query_start_loc,
          static_cast<float4*>(desc->workspace), desc->num_k_heads,
          desc->num_v_heads, desc->dt_bias_fp32);
    }
    OnecatStatus st1 = onecat::detail::check_cuda(
        cudaGetLastError(), "gdn_decode_vk_splitv4_128_sm80");
    if (st1 != ONECAT_OK) return st1;
    const dim3 g2(static_cast<unsigned>(desc->num_v_heads),
                  static_cast<unsigned>(desc->num_seqs));
    gdn_decode_vk_rmsnorm_128_sm80_kernel<<<g2, 32, 0, cu_stream>>>(
        static_cast<const float4*>(desc->workspace),
        static_cast<const __half*>(desc->z),
        static_cast<const __half*>(desc->norm_weight), desc->state_slots,
        desc->query_start_loc, static_cast<__half*>(desc->output),
        desc->num_v_heads, desc->rms_eps, desc->gemma_norm);
    OnecatStatus st2 = onecat::detail::check_cuda(
        cudaGetLastError(), "gdn_decode_vk_rmsnorm_128_sm80");
    if (st2 != ONECAT_OK) return st2;
    *ran_vk = true;
    return ONECAT_OK;
  }

  const dim3 g(static_cast<unsigned>(desc->num_v_heads),
               static_cast<unsigned>(desc->num_seqs));
  if (has_bias) {
    gdn_decode_vk_vec4_128_sm80_kernel<true><<<g, 512, 0, cu_stream>>>(
        static_cast<const __half*>(desc->qkv),
        static_cast<const __half*>(desc->z),
        static_cast<const __half*>(desc->b),
        static_cast<const __half*>(desc->a),
        static_cast<const __half*>(desc->conv_weight),
        static_cast<const __half*>(desc->conv_bias),
        static_cast<const float*>(desc->a_log), desc->dt_bias,
        static_cast<const __half*>(desc->norm_weight),
        static_cast<const __half*>(desc->conv_state),
        static_cast<float*>(desc->ssm_state), desc->state_slots,
        desc->out_state_slots, desc->query_start_loc,
        static_cast<__half*>(desc->output), desc->num_k_heads,
        desc->num_v_heads, desc->rms_eps, desc->dt_bias_fp32, desc->gemma_norm);
  } else {
    gdn_decode_vk_vec4_128_sm80_kernel<false><<<g, 512, 0, cu_stream>>>(
        static_cast<const __half*>(desc->qkv),
        static_cast<const __half*>(desc->z),
        static_cast<const __half*>(desc->b),
        static_cast<const __half*>(desc->a),
        static_cast<const __half*>(desc->conv_weight),
        static_cast<const __half*>(desc->conv_bias),
        static_cast<const float*>(desc->a_log), desc->dt_bias,
        static_cast<const __half*>(desc->norm_weight),
        static_cast<const __half*>(desc->conv_state),
        static_cast<float*>(desc->ssm_state), desc->state_slots,
        desc->out_state_slots, desc->query_start_loc,
        static_cast<__half*>(desc->output), desc->num_k_heads,
        desc->num_v_heads, desc->rms_eps, desc->dt_bias_fp32, desc->gemma_norm);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "gdn_decode_vk_vec4_128_sm80");
  if (st != ONECAT_OK) return st;
  *ran_vk = true;
  return ONECAT_OK;
}

}  // namespace onecat::gdn_detail

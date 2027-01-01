// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 DCP Token-Sparse MQA (Mistral 5 DSA),
// Relative-Bias Paged Attention (Inkling-2), RoPE/Latent Write & KV Copy Ops.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.

#include "onecat/ops_attention.h"
#include "onecat/ops_attention_mla.h"

#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/common/dcp_block_sm75.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::dcp_phys_block;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u2;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::resolve_device;
using onecat::sm75::warp_reduce_max;
using onecat::sm75::warp_reduce_sum;

constexpr float kNegInf = -1e30f;

// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448.0).
static __device__ __forceinline__ uint8_t rel_fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) return 0u;
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

static __device__ __forceinline__ float dsa_load_kv(
    const void* cache, const float* scales, size_t th_idx, int d, int head_dim,
    OnecatKvCodec codec) {
  const size_t idx = th_idx * head_dim + d;
  if (codec == ONECAT_KV_FP16) {
    return __half2float(__ldcs(static_cast<const half*>(cache) + idx));
  }
  const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
  if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return static_cast<float>(__ldcs(static_cast<const int8_t*>(cache) + idx)) *
           sc;
  }
  return fp8_e4m3fn_to_f32(__ldcs(static_cast<const uint8_t*>(cache) + idx)) *
         sc;
}

// ============================================================================
// 1. Mistral 5 DSA: DCP-Sharded Token-Sparse MQA/GQA Paged Attention (D256)
// ============================================================================

template <OnecatKvCodec CODEC>
__global__ __launch_bounds__(256, 2) void dcp_mqa_g8_split_d256_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_tokens,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, float* __restrict__ part_o,
    float* __restrict__ part_m, float* __restrict__ part_l, int32_t num_tokens,
    int32_t max_q_len, int32_t top_k, int32_t topk_stride,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t dcp_size,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t q_is_ag_layout, float softmax_scale, int32_t num_splits) {
  constexpr int kD = 256;
  __shared__ float s_k[2][kD];
  __shared__ float s_v[2][kD];
  __shared__ int64_t s_cand[128];
  __shared__ int64_t s_th[128];
  __shared__ int32_t s_nvalid;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t sub = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t n_sub = (q_is_ag_layout != 0) ? dcp_size : 1;
  if (tok >= num_tokens || sub >= n_sub || sp >= num_splits) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t qh = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = (token_to_seq != nullptr)
                          ? __ldg(token_to_seq + tok)
                          : ((max_q_len > 0) ? (tok / max_q_len) : tok);
  const int32_t seq_len = __ldg(seq_lens + seq);
  const int32_t max_pos =
      (query_positions != nullptr) ? min(seq_len - 1, __ldg(query_positions + tok))
                                   : (seq_len - 1);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
  const bool dense_mode =
      (topk_tokens == nullptr || topk_stride < 0 || top_k <= 0);
  const int32_t* tk =
      dense_mode ? nullptr : (topk_tokens + static_cast<size_t>(tok) * topk_stride);

  const int32_t n_iters = dense_mode ? (max_pos + 1) : top_k;
  const int32_t per_split = (n_iters + num_splits - 1) / num_splits;
  const int32_t sp_beg = sp * per_split;
  const int32_t sp_end = min(n_iters, sp_beg + per_split);

  const size_t q_sub_stride = static_cast<size_t>(num_tokens) * 8u * kD;
  const size_t q_head_off = static_cast<size_t>(tok) * 8u + qh;
  const half* q_ptr =
      q + static_cast<size_t>(sub) * q_sub_stride + q_head_off * kD;

  // Each lane holds 8 strided dims (lane + j*32) -> 0 SMEM bank conflicts.
  float q0 = __half2float(__ldg(q_ptr + lane + 0));
  float q1 = __half2float(__ldg(q_ptr + lane + 32));
  float q2 = __half2float(__ldg(q_ptr + lane + 64));
  float q3 = __half2float(__ldg(q_ptr + lane + 96));
  float q4 = __half2float(__ldg(q_ptr + lane + 128));
  float q5 = __half2float(__ldg(q_ptr + lane + 160));
  float q6 = __half2float(__ldg(q_ptr + lane + 192));
  float q7 = __half2float(__ldg(q_ptr + lane + 224));

  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  float o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;
  float m_i = kNegInf;
  float l_i = 0.0f;

  const int32_t blk_shift = __ffs(block_size) - 1;
  const int32_t blk_mask = block_size - 1;
  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = __ffs(dcp_size) - 1;

  auto load_one_kv = [&](const void* cache, const float* scales, size_t th_idx,
                         int d) -> float {
    const size_t idx = th_idx * kD + d;
    if constexpr (CODEC == ONECAT_KV_FP16) {
      return __half2float(__ldcs(static_cast<const half*>(cache) + idx));
    } else if constexpr (CODEC == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
      return static_cast<float>(__ldcs(static_cast<const int8_t*>(cache) + idx)) * sc;
    } else {
      const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
      return fp8_e4m3fn_to_f32(__ldcs(static_cast<const uint8_t*>(cache) + idx)) * sc;
    }
  };

  for (int32_t base = sp_beg; base < sp_end; base += 128) {
    const int32_t chunk = min(128, sp_end - base);
    if (tid < chunk) {
      int64_t th_out = -1;
      const int32_t ki = base + tid;
      const int32_t pos = dense_mode ? ki : __ldg(tk + ki);
      if (pos >= 0 && pos <= max_pos) {
        const int32_t lblk = pos >> blk_shift;
        if (lblk >= 0 && lblk < max_blocks_per_seq) {
          const int32_t vblk = __ldg(bt + lblk);
          if (vblk >= 0) {
            int32_t pblk = -1;
            if (virtual_dummy_block > 0 && vblk == virtual_dummy_block) {
              pblk = phys_dummy_block;
            } else if (dcp_mask == 0) {
              pblk = vblk;
            } else if ((vblk & dcp_mask) == dcp_rank) {
              pblk = vblk >> dcp_shift;
            }
            if (pblk >= 0) {
              th_out = static_cast<int64_t>(pblk) * block_size + (pos & blk_mask);
            }
          }
        }
      }
      s_cand[tid] = th_out;
    }
    __syncthreads();
    if (tid == 0) {
      int32_t nv = 0;
      for (int32_t i = 0; i < chunk; ++i) {
        const int64_t v = s_cand[i];
        if (v >= 0) s_th[nv++] = v;
      }
      s_nvalid = nv;
    }
    __syncthreads();

    const int32_t nv = s_nvalid;
    if (nv == 0) continue;

    {
      const size_t th0 = static_cast<size_t>(s_th[0]);
      s_k[0][tid] = load_one_kv(k_cache, k_scales, th0, tid);
      s_v[0][tid] = load_one_kv(v_cache, v_scales, th0, tid);
    }
    __syncthreads();

    for (int32_t i = 0; i < nv; ++i) {
      const int cur = i & 1;
      const int nxt = cur ^ 1;
      float nk = 0.0f, nv_val = 0.0f;
      if (i + 1 < nv) {
        const size_t thn = static_cast<size_t>(s_th[i + 1]);
        nk = load_one_kv(k_cache, k_scales, thn, tid);
        nv_val = load_one_kv(v_cache, v_scales, thn, tid);
      }
      const float* sk = s_k[cur];
      const float* sv = s_v[cur];
      float dot = fmaf(q0, sk[lane + 0],
                       fmaf(q1, sk[lane + 32],
                            fmaf(q2, sk[lane + 64], q3 * sk[lane + 96]))) +
                  fmaf(q4, sk[lane + 128],
                       fmaf(q5, sk[lane + 160],
                            fmaf(q6, sk[lane + 192], q7 * sk[lane + 224])));
      const float sc = warp_reduce_sum(dot) * softmax_scale;
      const float m_new = fmaxf(m_i, sc);
      const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
      const float p = __expf(sc - m_new);
      l_i = l_i * eo + p;
      m_i = m_new;
      o0 = fmaf(p, sv[lane + 0], o0 * eo);
      o1 = fmaf(p, sv[lane + 32], o1 * eo);
      o2 = fmaf(p, sv[lane + 64], o2 * eo);
      o3 = fmaf(p, sv[lane + 96], o3 * eo);
      o4 = fmaf(p, sv[lane + 128], o4 * eo);
      o5 = fmaf(p, sv[lane + 160], o5 * eo);
      o6 = fmaf(p, sv[lane + 192], o6 * eo);
      o7 = fmaf(p, sv[lane + 224], o7 * eo);
      if (i + 1 < nv) {
        s_k[nxt][tid] = nk;
        s_v[nxt][tid] = nv_val;
      }
      __syncthreads();
    }
  }

  const size_t head_lin = (static_cast<size_t>(sub) * num_tokens + tok) * 8u + qh;
  const size_t sp_idx = head_lin * static_cast<size_t>(num_splits) + sp;
  if (lane == 0) {
    part_m[sp_idx] = m_i;
    part_l[sp_idx] = l_i;
  }
  if (l_i > 0.0f) {
    float* po = part_o + sp_idx * kD;
    po[lane + 0] = o0;   po[lane + 32] = o1;
    po[lane + 64] = o2;  po[lane + 96] = o3;
    po[lane + 128] = o4; po[lane + 160] = o5;
    po[lane + 192] = o6; po[lane + 224] = o7;
  }
}

__global__ __launch_bounds__(256, 2) void dcp_mqa_g8_merge_d256_sm75_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, void* __restrict__ out_local,
    float* __restrict__ lse_local, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t dcp_size, int32_t q_is_ag_layout,
    int32_t num_splits) {
  constexpr int kD = 256;
  __shared__ float s_w[32];
  __shared__ float s_mg;
  __shared__ float s_lg;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t sub = static_cast<int32_t>(blockIdx.z);
  const int32_t n_sub = (q_is_ag_layout != 0) ? dcp_size : 1;
  if (tok >= num_tokens || qh >= 8 || sub >= n_sub) return;

  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const size_t head_lin = (static_cast<size_t>(sub) * num_tokens + tok) * 8u + qh;
  const size_t sp_base = head_lin * static_cast<size_t>(num_splits);

  if (d < 32) {
    const float mv = (d < num_splits) ? __ldg(part_m + sp_base + d) : kNegInf;
    const float lv = (d < num_splits) ? __ldg(part_l + sp_base + d) : 0.0f;
    float mg = mv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
    }
    const float w = (d < num_splits && lv > 0.0f) ? __expf(mv - mg) : 0.0f;
    s_w[d] = w;
    float lg = lv * w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lg += __shfl_xor_sync(0xffffffffu, lg, off);
    }
    if (d == 0) {
      s_mg = mg;
      s_lg = lg;
    }
  }
  __syncthreads();

  const float lg = s_lg;
  const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
  float acc = 0.0f;
  for (int32_t sp = 0; sp < num_splits; ++sp) {
    const float w = s_w[sp];
    if (w > 0.0f) {
      acc = fmaf(__ldg(part_o + (sp_base + sp) * kD + d), w, acc);
    }
  }

  const size_t q_sub_stride = static_cast<size_t>(num_tokens) * 8u * kD;
  const size_t q_head_off = static_cast<size_t>(tok) * 8u + qh;
  half* out_sub =
      (q_is_ag_layout != 0 && peer_stride_bytes > 0)
          ? reinterpret_cast<half*>(static_cast<uint8_t*>(out_local) +
                                    static_cast<int64_t>(sub) *
                                        peer_stride_bytes)
          : (static_cast<half*>(out_local) +
             static_cast<size_t>(sub) * q_sub_stride);
  out_sub[q_head_off * kD + d] = __float2half(acc * inv_l);
  if (lse_local != nullptr && d == 0) {
    float* lse_sub =
        (q_is_ag_layout != 0 && peer_stride_bytes > 0)
            ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(lse_local) +
                                       static_cast<int64_t>(sub) *
                                           peer_stride_bytes)
            : (lse_local + static_cast<size_t>(sub) * num_tokens * 8u);
    lse_sub[q_head_off] = (lg > 0.0f) ? (s_mg + logf(lg)) : kNegInf;
  }
}

template <OnecatKvCodec CODEC>
__global__ __launch_bounds__(256, 2) void dcp_token_sparse_mqa_d256_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_tokens,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, void* __restrict__ out_local,
    float* __restrict__ lse_local, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t max_q_len, int32_t top_k, int32_t topk_stride,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t dcp_size, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t q_is_ag_layout, float softmax_scale) {
  constexpr int kWarps = 8;
  constexpr int kD = 256;
  __shared__ float s_o[kWarps][kD];
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t sub = static_cast<int32_t>(blockIdx.z);
  const int32_t n_sub = (q_is_ag_layout != 0) ? dcp_size : 1;
  if (tok >= num_tokens || qh >= num_q_heads || sub >= n_sub) return;

  const int32_t seq = (token_to_seq != nullptr)
                          ? __ldg(token_to_seq + tok)
                          : ((max_q_len > 0) ? (tok / max_q_len) : tok);
  const int32_t seq_len = __ldg(seq_lens + seq);
  const int32_t max_pos =
      (query_positions != nullptr) ? min(seq_len - 1, __ldg(query_positions + tok))
                                   : (seq_len - 1);
  const int32_t kvh = qh / max(1, num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
  const bool dense_mode =
      (topk_tokens == nullptr || topk_stride < 0 || top_k <= 0);
  const int32_t* tk =
      dense_mode ? nullptr : (topk_tokens + static_cast<size_t>(tok) * topk_stride);

  const size_t q_sub_stride =
      static_cast<size_t>(num_tokens) * num_q_heads * kD;
  const size_t q_head_off = static_cast<size_t>(tok) * num_q_heads + qh;
  const half* q_ptr =
      q + static_cast<size_t>(sub) * q_sub_stride + q_head_off * kD;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_ptr) + lane);
  const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qv.x));
  const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qv.y));
  const float2 q45 = __half22float2(*reinterpret_cast<const half2*>(&qv.z));
  const float2 q67 = __half22float2(*reinterpret_cast<const half2*>(&qv.w));
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  float o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;

  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = __ffs(dcp_size) - 1;
  float m_i = kNegInf;
  float l_i = 0.0f;

  auto load_vec8 = [&](const void* cache, size_t th_idx, float& x0, float& x1,
                       float& x2, float& x3, float& x4, float& x5, float& x6,
                       float& x7) {
    if constexpr (CODEC == ONECAT_KV_FP16) {
      const uint4 v =
          ld_global_cs_u4(reinterpret_cast<const uint4*>(cache) + th_idx * 32u + lane);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      x0 = f0.x; x1 = f0.y; x2 = f1.x; x3 = f1.y;
      x4 = f2.x; x5 = f2.y; x6 = f3.x; x7 = f3.y;
    } else if constexpr (CODEC == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const uint2 v =
          ld_global_cs_u2(reinterpret_cast<const uint2*>(cache) + th_idx * 32u + lane);
      x0 = static_cast<float>(static_cast<int8_t>(v.x & 0xFFu));
      x1 = static_cast<float>(static_cast<int8_t>((v.x >> 8) & 0xFFu));
      x2 = static_cast<float>(static_cast<int8_t>((v.x >> 16) & 0xFFu));
      x3 = static_cast<float>(static_cast<int8_t>((v.x >> 24) & 0xFFu));
      x4 = static_cast<float>(static_cast<int8_t>(v.y & 0xFFu));
      x5 = static_cast<float>(static_cast<int8_t>((v.y >> 8) & 0xFFu));
      x6 = static_cast<float>(static_cast<int8_t>((v.y >> 16) & 0xFFu));
      x7 = static_cast<float>(static_cast<int8_t>((v.y >> 24) & 0xFFu));
    } else {
      const uint2 v =
          ld_global_cs_u2(reinterpret_cast<const uint2*>(cache) + th_idx * 32u + lane);
      x0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(v.x & 0xFFu));
      x1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((v.x >> 8) & 0xFFu));
      x2 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((v.x >> 16) & 0xFFu));
      x3 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((v.x >> 24) & 0xFFu));
      x4 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(v.y & 0xFFu));
      x5 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((v.y >> 8) & 0xFFu));
      x6 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((v.y >> 16) & 0xFFu));
      x7 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((v.y >> 24) & 0xFFu));
    }
  };

  const int32_t n_iters = dense_mode ? (max_pos + 1) : top_k;
  for (int ki = warp; ki < n_iters; ki += kWarps) {
    const int32_t pos = dense_mode ? ki : __ldg(tk + ki);
    if (pos < 0 || pos > max_pos) continue;
    const int32_t lblk = pos / block_size;
    if (lblk < 0 || lblk >= max_blocks_per_seq) continue;
    const int32_t vblk = __ldg(bt + lblk);
    if (vblk < 0) continue;
    int32_t pblk = -1;
    if (virtual_dummy_block > 0 && vblk == virtual_dummy_block) {
      pblk = phys_dummy_block;
    } else if (dcp_mask == 0) {
      pblk = vblk;
    } else if ((vblk & dcp_mask) == dcp_rank) {
      pblk = vblk >> dcp_shift;
    } else {
      continue;
    }
    const int32_t boff = pos - lblk * block_size;
    const size_t th_idx =
        (static_cast<size_t>(pblk) * block_size + boff) * num_kv_heads + kvh;

    float k0, k1, k2, k3, k4, k5, k6, k7;
    load_vec8(k_cache, th_idx, k0, k1, k2, k3, k4, k5, k6, k7);
    const float k_sc = (CODEC != ONECAT_KV_FP16 && k_scales != nullptr)
                           ? __ldg(k_scales + th_idx)
                           : 1.0f;
    float dot = fmaf(q01.x, k0, fmaf(q01.y, k1, fmaf(q23.x, k2, q23.y * k3))) +
                fmaf(q45.x, k4, fmaf(q45.y, k5, fmaf(q67.x, k6, q67.y * k7)));
    const float sc = warp_reduce_sum(dot) * (k_sc * softmax_scale);
    const float m_new = fmaxf(m_i, sc);
    const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
    const float p = __expf(sc - m_new);
    l_i = l_i * eo + p;
    m_i = m_new;

    float v0, v1, v2, v3, v4, v5, v6, v7;
    load_vec8(v_cache, th_idx, v0, v1, v2, v3, v4, v5, v6, v7);
    const float v_sc = (CODEC != ONECAT_KV_FP16 && v_scales != nullptr)
                           ? __ldg(v_scales + th_idx)
                           : 1.0f;
    const float pv = p * v_sc;
    o0 = fmaf(pv, v0, o0 * eo); o1 = fmaf(pv, v1, o1 * eo);
    o2 = fmaf(pv, v2, o2 * eo); o3 = fmaf(pv, v3, o3 * eo);
    o4 = fmaf(pv, v4, o4 * eo); o5 = fmaf(pv, v5, o5 * eo);
    o6 = fmaf(pv, v6, o6 * eo); o7 = fmaf(pv, v7, o7 * eo);
  }

  const int d0 = lane * 8;
  s_o[warp][d0 + 0] = o0; s_o[warp][d0 + 1] = o1;
  s_o[warp][d0 + 2] = o2; s_o[warp][d0 + 3] = o3;
  s_o[warp][d0 + 4] = o4; s_o[warp][d0 + 5] = o5;
  s_o[warp][d0 + 6] = o6; s_o[warp][d0 + 7] = o7;
  if (lane == 0) {
    s_m[warp] = m_i;
    s_l[warp] = l_i;
  }
  __syncthreads();

  if (warp == 0) {
    float mg = fmaxf(fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3])),
                     fmaxf(fmaxf(s_m[4], s_m[5]), fmaxf(s_m[6], s_m[7])));
    float w[8];
    float lg = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w[i] = (s_l[i] > 0.0f) ? __expf(s_m[i] - mg) : 0.0f;
      lg += s_l[i] * w[i];
    }
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    half* out_sub =
        (q_is_ag_layout != 0 && peer_stride_bytes > 0)
            ? reinterpret_cast<half*>(static_cast<uint8_t*>(out_local) +
                                      static_cast<int64_t>(sub) *
                                          peer_stride_bytes)
            : (static_cast<half*>(out_local) +
               static_cast<size_t>(sub) * q_sub_stride);
    for (int d = lane; d < kD; d += 32) {
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(s_o[i][d], w[i], acc);
      out_sub[q_head_off * kD + d] = __float2half(acc * inv_l);
    }
    if (lse_local != nullptr && lane == 0) {
      float* lse_sub =
          (q_is_ag_layout != 0 && peer_stride_bytes > 0)
              ? reinterpret_cast<float*>(
                    reinterpret_cast<uint8_t*>(lse_local) +
                    static_cast<int64_t>(sub) * peer_stride_bytes)
              : (lse_local +
                 static_cast<size_t>(sub) * num_tokens * num_q_heads);
      lse_sub[q_head_off] = (lg > 0.0f) ? (mg + logf(lg)) : kNegInf;
    }
  }
}

__global__ __launch_bounds__(128, 4) void dcp_token_sparse_mqa_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_tokens,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, void* __restrict__ out_local,
    float* __restrict__ lse_local, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t max_q_len, int32_t top_k, int32_t topk_stride,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, int32_t dcp_size, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t q_is_ag_layout, float softmax_scale, OnecatKvCodec codec) {
  constexpr int kWarps = 4;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t sub = static_cast<int32_t>(blockIdx.z);
  const int32_t n_sub = (q_is_ag_layout != 0) ? dcp_size : 1;
  if (tok >= num_tokens || qh >= num_q_heads || sub >= n_sub) return;

  const int32_t seq = (token_to_seq != nullptr)
                          ? __ldg(token_to_seq + tok)
                          : ((max_q_len > 0) ? (tok / max_q_len) : tok);
  const int32_t seq_len = __ldg(seq_lens + seq);
  const int32_t max_pos =
      (query_positions != nullptr) ? min(seq_len - 1, __ldg(query_positions + tok))
                                   : (seq_len - 1);
  const int32_t kvh = qh / max(1, num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
  const bool dense_mode =
      (topk_tokens == nullptr || topk_stride < 0 || top_k <= 0);
  const int32_t* tk =
      dense_mode ? nullptr : (topk_tokens + static_cast<size_t>(tok) * topk_stride);

  const size_t q_sub_stride =
      static_cast<size_t>(num_tokens) * num_q_heads * head_dim;
  const size_t q_head_off = static_cast<size_t>(tok) * num_q_heads + qh;
  const half* q_ptr =
      q + static_cast<size_t>(sub) * q_sub_stride + q_head_off * head_dim;

  extern __shared__ float smem[];
  float* s_o = smem;  // [4 * head_dim]
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  for (int d = lane; d < head_dim; d += 32) s_o[warp * head_dim + d] = 0.0f;

  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = __ffs(dcp_size) - 1;
  float m_i = kNegInf;
  float l_i = 0.0f;

  const int32_t n_iters = dense_mode ? (max_pos + 1) : top_k;
  for (int ki = warp; ki < n_iters; ki += kWarps) {
    const int32_t pos = dense_mode ? ki : __ldg(tk + ki);
    if (pos < 0 || pos > max_pos) continue;
    const int32_t lblk = pos / block_size;
    if (lblk < 0 || lblk >= max_blocks_per_seq) continue;
    const int32_t vblk = __ldg(bt + lblk);
    if (vblk < 0) continue;
    int32_t pblk = -1;
    if (virtual_dummy_block > 0 && vblk == virtual_dummy_block) {
      pblk = phys_dummy_block;
    } else if (dcp_mask == 0) {
      pblk = vblk;
    } else if ((vblk & dcp_mask) == dcp_rank) {
      pblk = vblk >> dcp_shift;
    } else {
      continue;
    }
    const int32_t boff = pos - lblk * block_size;
    const size_t th_idx =
        (static_cast<size_t>(pblk) * block_size + boff) * num_kv_heads + kvh;

    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
      dot = fmaf(__half2float(__ldg(q_ptr + d)),
                 dsa_load_kv(k_cache, k_scales, th_idx, d, head_dim, codec),
                 dot);
    }
    const float sc = warp_reduce_sum(dot) * softmax_scale;
    const float m_new = fmaxf(m_i, sc);
    const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
    const float p = __expf(sc - m_new);
    l_i = l_i * eo + p;
    m_i = m_new;
    for (int d = lane; d < head_dim; d += 32) {
      s_o[warp * head_dim + d] = fmaf(
          p, dsa_load_kv(v_cache, v_scales, th_idx, d, head_dim, codec),
          s_o[warp * head_dim + d] * eo);
    }
  }

  if (lane == 0) {
    s_m[warp] = m_i;
    s_l[warp] = l_i;
  }
  __syncthreads();

  if (warp == 0) {
    float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - mg) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - mg) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - mg) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - mg) : 0.0f;
    float lg = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;

    half* out_sub =
        (q_is_ag_layout != 0 && peer_stride_bytes > 0)
            ? reinterpret_cast<half*>(static_cast<uint8_t*>(out_local) +
                                      static_cast<int64_t>(sub) *
                                          peer_stride_bytes)
            : (static_cast<half*>(out_local) +
               static_cast<size_t>(sub) * q_sub_stride);
    for (int d = lane; d < head_dim; d += 32) {
      float val = (s_o[0 * head_dim + d] * w0 + s_o[1 * head_dim + d] * w1 +
                   s_o[2 * head_dim + d] * w2 + s_o[3 * head_dim + d] * w3) *
                  inv_l;
      out_sub[q_head_off * head_dim + d] = __float2half(val);
    }
    if (lse_local != nullptr && lane == 0) {
      float* lse_sub =
          (q_is_ag_layout != 0 && peer_stride_bytes > 0)
              ? reinterpret_cast<float*>(
                    reinterpret_cast<uint8_t*>(lse_local) +
                    static_cast<int64_t>(sub) * peer_stride_bytes)
              : (lse_local +
                 static_cast<size_t>(sub) * num_tokens * num_q_heads);
      lse_sub[q_head_off] = (lg > 0.0f) ? (mg + __logf(lg)) : -INFINITY;
    }
  }
}

// ============================================================================
// 2. Inkling-2 Relative-Bias Attention & Clip/Norm/Tau Helpers
// ============================================================================

__global__ __launch_bounds__(128, 4) void attn_log_scaling_tau_sm75_kernel(
    const int32_t* __restrict__ positions, float* __restrict__ out_tau,
    int32_t num_tokens, int32_t n_floor, float alpha) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_tokens) return;
  const float pos = static_cast<float>(max(1, positions[i] + 1));
  const float fl = static_cast<float>(max(1, n_floor));
  const float ratio = (pos > fl) ? (pos / fl) : 1.0f;
  out_tau[i] = 1.0f + alpha * logf(ratio);
}

__global__ __launch_bounds__(128, 4) void attn_qr_l2_clip_scale_sm75_kernel(
    half* __restrict__ q_inout, half* __restrict__ r_inout,
    const half* __restrict__ q_scale, const half* __restrict__ r_scale,
    const float* __restrict__ tau_fp32, int32_t num_tokens, int32_t num_q_heads,
    int32_t head_dim, int32_t d_rel, float qk_clip, float rel_clip, float eps,
    bool q_per_head, bool r_per_head) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || qh >= num_q_heads) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];
  const float tau = (tau_fp32 != nullptr) ? __ldg(tau_fp32 + tok) : 1.0f;

  if (q_inout != nullptr && head_dim > 0) {
    half* qp = q_inout + (static_cast<size_t>(tok) * num_q_heads + qh) * head_dim;
    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      const float v = __half2float(qp[d]);
      sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float norm = sqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + eps);
    const float clip_f =
        (qk_clip > 0.0f && norm > qk_clip) ? (qk_clip / norm) : 1.0f;
    for (int d = tid; d < head_dim; d += 128) {
      float sc = tau * clip_f;
      if (q_scale != nullptr) {
        sc *= __half2float(q_per_head ? q_scale[qh]
                                      : q_scale[static_cast<size_t>(qh) * head_dim + d]);
      }
      qp[d] = __float2half(__half2float(qp[d]) * sc);
    }
    __syncthreads();
  }

  if (r_inout != nullptr && d_rel > 0) {
    half* rp = r_inout + (static_cast<size_t>(tok) * num_q_heads + qh) * d_rel;
    float sq = 0.0f;
    for (int d = tid; d < d_rel; d += 128) {
      const float v = __half2float(rp[d]);
      sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float norm = sqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + eps);
    const float clip_f =
        (rel_clip > 0.0f && norm > rel_clip) ? (rel_clip / norm) : 1.0f;
    for (int d = tid; d < d_rel; d += 128) {
      float sc = clip_f;
      if (r_scale != nullptr) {
        sc *= __half2float(r_per_head ? r_scale[qh]
                                      : r_scale[static_cast<size_t>(qh) * d_rel + d]);
      }
      rp[d] = __float2half(__half2float(rp[d]) * sc);
    }
  }
}

__global__ __launch_bounds__(128, 4) void attn_kv_clip_norm_write_sm75_kernel(
    const half* __restrict__ k, const half* __restrict__ v,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int32_t num_tokens, int32_t num_kv_heads,
    int32_t head_dim, float qk_clip, float eps, bool norm_v,
    OnecatKvCodec codec) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;
  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];
  const size_t src_off = (static_cast<size_t>(tok) * num_kv_heads + kvh) * head_dim;
  const size_t th_dst = static_cast<size_t>(slot) * num_kv_heads + kvh;
  const half* kp = k + src_off;
  const half* vp = v + src_off;

  float ksq = 0.0f, vsq = 0.0f;
  for (int d = tid; d < head_dim; d += 128) {
    const float kv = __half2float(kp[d]);
    const float vv = __half2float(vp[d]);
    ksq = fmaf(kv, kv, ksq);
    vsq = fmaf(vv, vv, vsq);
  }
  ksq = warp_reduce_sum(ksq);
  if (lane == 0) s_w[warp] = ksq;
  __syncthreads();
  const float knorm = sqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + eps);
  const float kscale =
      (qk_clip > 0.0f && knorm > qk_clip) ? (qk_clip / knorm) : 1.0f;
  __syncthreads();
  vsq = warp_reduce_sum(vsq);
  if (lane == 0) s_w[warp] = vsq;
  __syncthreads();
  const float vscale =
      norm_v ? rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / head_dim + eps)
             : 1.0f;

  if (codec == ONECAT_KV_FP16) {
    half* kc = static_cast<half*>(k_cache) + th_dst * head_dim;
    half* vc = static_cast<half*>(v_cache) + th_dst * head_dim;
    for (int d = tid; d < head_dim; d += 128) {
      kc[d] = __float2half(__half2float(kp[d]) * kscale);
      vc[d] = __float2half(__half2float(vp[d]) * vscale);
    }
  } else {
    float kamax = 0.0f, vamax = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      kamax = fmaxf(kamax, fabsf(__half2float(kp[d]) * kscale));
      vamax = fmaxf(vamax, fabsf(__half2float(vp[d]) * vscale));
    }
    kamax = warp_reduce_max(kamax);
    if (lane == 0) s_w[warp] = kamax;
    __syncthreads();
    const float kg = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
    __syncthreads();
    vamax = warp_reduce_max(vamax);
    if (lane == 0) s_w[warp] = vamax;
    __syncthreads();
    const float vg = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));

    const bool is_i8 = (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD);
    const float denom = is_i8 ? 127.0f : 448.0f;
    const float ks = (kg > 0.0f) ? (kg / denom) : 1.0f;
    const float vs = (vg > 0.0f) ? (vg / denom) : 1.0f;
    if (tid == 0) {
      if (k_scales) k_scales[th_dst] = ks;
      if (v_scales) v_scales[th_dst] = vs;
    }
    if (is_i8) {
      int8_t* kc = static_cast<int8_t*>(k_cache) + th_dst * head_dim;
      int8_t* vc = static_cast<int8_t*>(v_cache) + th_dst * head_dim;
      for (int d = tid; d < head_dim; d += 128) {
        const float kv = __half2float(kp[d]) * kscale / ks;
        const float vv = __half2float(vp[d]) * vscale / vs;
        kc[d] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kv))));
        vc[d] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv))));
      }
    } else {
      uint8_t* kc = static_cast<uint8_t*>(k_cache) + th_dst * head_dim;
      uint8_t* vc = static_cast<uint8_t*>(v_cache) + th_dst * head_dim;
      for (int d = tid; d < head_dim; d += 128) {
        const float kv = __half2float(kp[d]) * kscale / ks;
        const float vv = __half2float(vp[d]) * vscale / vs;
        kc[d] = rel_fp32_to_fp8_e4m3fn(kv);
        vc[d] = rel_fp32_to_fp8_e4m3fn(vv);
      }
    }
  }
}

// ============================================================================
// 3. RoPE Cache / Tail64, C2 Pool Norm, Latent Write (FP16/INT8) & KV Copy
// ============================================================================

// Per-pair rotation frequencies of the DeepSeek-V4.1 rotary dimension 64.
struct RopeFreqsSm75 {
  double f[32];
};

// One warp fills one position row: cos[0..31], then sin[0..31]. The angle is
// reduced in FP64 so that long positions keep their precision.
__global__ __launch_bounds__(256, 4) void rope_init_cache_sm75_kernel(
    float* __restrict__ cache, int32_t max_pos, RopeFreqsSm75 freqs) {
  const int32_t pos = static_cast<int32_t>(blockIdx.x) * 8 +
                      (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t pair = static_cast<int32_t>(threadIdx.x) & 31;
  if (pos >= max_pos) return;
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  const double raw_angle = static_cast<double>(pos) * freqs.f[pair];
  const double turns = rint(raw_angle * kInvTwoPi);
  const float reduced = static_cast<float>(raw_angle - turns * kTwoPi);
  float s_val, c_val;
  sincosf(reduced, &s_val, &c_val);
  cache[static_cast<size_t>(pos) * 64 + pair] = c_val;
  cache[static_cast<size_t>(pos) * 64 + 32 + pair] = s_val;
}

__global__ __launch_bounds__(32, 8) void rope_apply_tail64_sm75_kernel(
    half* __restrict__ x, const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_heads, int32_t head_dim, int32_t max_pos, int32_t pos_offset,
    bool inverse) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t pair = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || h >= num_heads || pair >= 32) return;
  int32_t pos = positions[tok] + pos_offset;
  if (pos < 0) pos = 0;
  if (pos >= max_pos) pos = max_pos - 1;
  const float c = cos_sin[static_cast<size_t>(pos) * 64 + pair];
  const float s =
      (inverse ? -1.0f : 1.0f) * cos_sin[static_cast<size_t>(pos) * 64 + 32 + pair];
  half* ptr = x + (static_cast<size_t>(tok) * num_heads + h) * head_dim +
              (head_dim - 64) + 2 * pair;
  const float x0 = __half2float(ptr[0]);
  const float x1 = __half2float(ptr[1]);
  ptr[0] = __float2half(fmaf(x0, c, -x1 * s));
  ptr[1] = __float2half(fmaf(x1, c, x0 * s));
}

__global__ __launch_bounds__(128, 4) void c2_pool_norm_sm75_kernel(
    const float* __restrict__ kv_fp32, const float* __restrict__ score_fp32,
    const half* __restrict__ norm_w, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots, float* __restrict__ partial_state,
    half* __restrict__ out_fp16, int32_t num_seqs, float eps) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];
  const int32_t slot = state_slots[seq];
  const int32_t q_beg = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  float* st = partial_state + static_cast<size_t>(slot) * 513;

  for (int32_t tok = q_beg; tok < q_end; ++tok) {
    const int32_t pos = positions[tok];
    const float* kv = kv_fp32 + static_cast<size_t>(tok) * 512;
    const float sc = score_fp32[tok];
    if ((pos & 1) == 0) {
      for (int d = tid; d < 512; d += 128) st[d] = kv[d];
      if (tid == 0) st[512] = sc;
      __syncthreads();
    } else {
      const float s0 = st[512];
      const float m = fmaxf(s0, sc);
      const float e0 = __expf(s0 - m);
      const float e1 = __expf(sc - m);
      const float inv = 1.0f / (e0 + e1);
      const float w0 = e0 * inv;
      const float w1 = e1 * inv;
      float sq = 0.0f;
      for (int d = tid; d < 512; d += 128) {
        const float v = fmaf(w0, st[d], w1 * kv[d]);
        st[d] = v;
        sq = fmaf(v, v, sq);
      }
      sq = warp_reduce_sum(sq);
      if (lane == 0) s_w[warp] = sq;
      __syncthreads();
      const float rstd =
          rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 512.0f) + eps);
      half* dst = out_fp16 + static_cast<size_t>(tok) * 512;
      for (int d = tid; d < 512; d += 128) {
        dst[d] = __float2half(st[d] * rstd * __half2float(norm_w[d]));
      }
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(128, 4) void paged_latent_write_fp16_sm75_kernel(
    const half* __restrict__ src, half* __restrict__ cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t max_blocks, int32_t block_size, int32_t ratio, int32_t dim) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t pos = positions[tok];
  if (pos < 0 || (ratio > 1 && (pos % ratio) != (ratio - 1))) return;
  const int32_t seq = token_to_seq[tok];
  if (seq < 0) return;
  // block_size counts tokens: a block holds block_size / ratio compressed rows.
  const int32_t lb = pos / block_size;
  if (lb >= max_blocks) return;
  const int32_t blk = block_table[static_cast<size_t>(seq) * max_blocks + lb];
  if (blk < 0) return;
  const int32_t comp_bs = block_size / max(1, ratio);
  const int32_t boff = (pos % block_size) / max(1, ratio);
  half* dst = cache + (static_cast<size_t>(blk) * comp_bs + boff) * dim;
  const half* sp = src + static_cast<size_t>(tok) * dim;
  for (int d = static_cast<int32_t>(threadIdx.x); d < dim; d += 128) {
    dst[d] = sp[d];
  }
}

// One CTA per token, one warp per group of 64: rows of other DCP ranks cost one
// block-table load per token.
__global__ __launch_bounds__(256, 4) void paged_latent_write_int8_sm75_kernel(
    const half* __restrict__ src, int8_t* __restrict__ cache_i8,
    float* __restrict__ scales_fp32, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t max_blocks, int32_t block_size, int32_t ratio, int32_t dim,
    int32_t dcp_size, int32_t dcp_rank, int32_t v_dummy, int32_t p_dummy) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t pos = positions[tok];
  // ratio is 1, 2 or 4: the last token of each group is stored.
  if (pos < 0 || ((pos + 1) & (ratio - 1)) != 0) return;
  const int32_t seq = token_to_seq[tok];
  const int32_t lblk = pos / block_size;
  if (seq < 0 || lblk >= max_blocks) return;
  const int32_t pblk =
      dcp_phys_block(block_table[static_cast<size_t>(seq) * max_blocks + lblk],
                     dcp_size, dcp_rank, v_dummy, p_dummy);
  if (pblk < 0) return;
  const int32_t shift = ratio >> 1;  // log2 of 1, 2, 4
  const size_t slot = static_cast<size_t>(pblk) * (block_size >> shift) +
                      ((pos - lblk * block_size) >> shift);

  const int32_t grp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const float2 v = __half22float2(*reinterpret_cast<const half2*>(
      src + static_cast<size_t>(tok) * dim + grp * 64 + lane * 2));
  float amax = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  }
  const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
  if (lane == 0) scales_fp32[slot * (dim >> 6) + grp] = sc;
  const int q0 = max(-127, min(127, __float2int_rn(v.x / sc)));
  const int q1 = max(-127, min(127, __float2int_rn(v.y / sc)));
  reinterpret_cast<uint16_t*>(cache_i8 + slot * dim + grp * 64)[lane] =
      static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
}

__global__ __launch_bounds__(256, 2) void kv_block_copy_bytes_sm75_kernel(
    uint8_t* __restrict__ cache, const int32_t* __restrict__ src_v,
    const int32_t* __restrict__ dst_v, int32_t num_pairs,
    int32_t bytes_per_block, int32_t dcp_size, int32_t dcp_rank,
    int32_t v_dummy, int32_t p_dummy) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= num_pairs) return;
  // A pair across two ranks is skipped, as on sm70.
  const int32_t sb = dcp_phys_block(src_v[p], dcp_size, dcp_rank, v_dummy, p_dummy);
  const int32_t db = dcp_phys_block(dst_v[p], dcp_size, dcp_rank, v_dummy, p_dummy);
  if (sb < 0 || db < 0 || sb == db) return;
  const uint8_t* sp = cache + static_cast<size_t>(sb) * bytes_per_block;
  uint8_t* dp = cache + static_cast<size_t>(db) * bytes_per_block;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  // 16 bytes at a time when every block starts on a 16-byte boundary.
  const bool wide =
      ((reinterpret_cast<uintptr_t>(cache) | static_cast<uintptr_t>(bytes_per_block)) & 15u) == 0;
  const int32_t quads = wide ? (bytes_per_block >> 4) : 0;
  const int32_t nt = static_cast<int32_t>(blockDim.x);
  for (int i = tid; i < quads; i += nt) {
    reinterpret_cast<uint4*>(dp)[i] = ld_global_cs_u4(reinterpret_cast<const uint4*>(sp) + i);
  }
  for (int i = (quads << 4) + tid; i < bytes_per_block; i += nt) {
    dp[i] = sp[i];
  }
}

__global__ __launch_bounds__(256, 2) void kv_block_transfer_bytes_sm75_kernel(
    uint8_t* __restrict__ cache, uint8_t* __restrict__ linear,
    const int32_t* __restrict__ phys_blocks, int32_t num_blocks,
    int32_t bytes_per_block, int32_t is_scatter) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= num_blocks) return;
  const int32_t pb = phys_blocks[b];
  if (pb < 0) return;
  uint8_t* p_ptr = cache + static_cast<size_t>(pb) * bytes_per_block;
  uint8_t* l_ptr = linear + static_cast<size_t>(b) * bytes_per_block;
  for (int i = static_cast<int32_t>(threadIdx.x); i < bytes_per_block; i += 256) {
    if (is_scatter) {
      p_ptr[i] = l_ptr[i];
    } else {
      l_ptr[i] = p_ptr[i];
    }
  }
}

template <OnecatKvCodec CODEC>
OnecatStatus launch_dcp_mqa_g8_split_d256(
    const OnecatDcpTokenSparseMqaDesc* desc, int32_t dcp_size, int32_t n_sub,
    int32_t tk_stride, int32_t num_splits, float* part_o, float* part_m,
    float* part_l, dim3 grid, cudaStream_t cu_stream) {
  const dim3 g_sp(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(n_sub),
                  static_cast<unsigned>(num_splits));
  dcp_mqa_g8_split_d256_sm75_kernel<CODEC><<<g_sp, 256, 0, cu_stream>>>(
      static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
      desc->k_scales, desc->v_scales, desc->block_table, desc->topk_tokens,
      desc->token_to_seq, desc->seq_lens, desc->query_positions, part_o, part_m,
      part_l, desc->num_tokens, desc->max_q_len, desc->top_k, tk_stride,
      desc->max_blocks_per_seq, desc->block_size, dcp_size, desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block, desc->q_is_ag_layout,
      desc->softmax_scale, num_splits);
  OnecatStatus st = check_kernel_launch("dcp_mqa_g8_split_d256_sm75");
  if (st != ONECAT_OK) return st;
  dcp_mqa_g8_merge_d256_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
      part_o, part_m, part_l, desc->out_local, desc->lse_local,
      desc->peer_stride_bytes, desc->num_tokens, dcp_size,
      desc->q_is_ag_layout, num_splits);
  return check_kernel_launch("dcp_mqa_g8_merge_d256_sm75");
}

template <OnecatKvCodec CODEC>
OnecatStatus launch_dcp_mqa_d256(const OnecatDcpTokenSparseMqaDesc* desc,
                                 int32_t dcp_size, int32_t tk_stride,
                                 dim3 grid, cudaStream_t cu_stream) {
  dcp_token_sparse_mqa_d256_sm75_kernel<CODEC><<<grid, 256, 0, cu_stream>>>(
      static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
      desc->k_scales, desc->v_scales, desc->block_table, desc->topk_tokens,
      desc->token_to_seq, desc->seq_lens, desc->query_positions,
      desc->out_local, desc->lse_local, desc->peer_stride_bytes,
      desc->num_tokens, desc->max_q_len, desc->top_k, tk_stride,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->block_size, dcp_size, desc->dcp_rank, desc->virtual_dummy_block,
      desc->phys_dummy_block, desc->q_is_ag_layout, desc->softmax_scale);
  return check_kernel_launch("dcp_token_sparse_mqa_d256_sm75");
}

#include "kernels/attention/rel_paged_attn_d128_sm75.cuh"

}  // namespace

// ============================================================================
// Public C ABI Exports (12 Symbols)
// ============================================================================

namespace onecat::sm75::dsa_detail {
OnecatStatus try_launch_dcp_mqa_prefill_tc16_d256_sm75(
    const OnecatDcpTokenSparseMqaDesc* desc, int32_t dcp_size, int32_t n_sub,
    int32_t tk_stride, cudaStream_t cu_stream, bool* launched);
}

extern "C" OnecatStatus onecat_attn_dcp_token_sparse_mqa(
    const OnecatDcpTokenSparseMqaDesc* desc, OnecatStream stream) {
  if (!desc || !desc->q || !desc->k_cache || !desc->v_cache ||
      !desc->block_table || !desc->seq_lens || !desc->out_local ||
      desc->num_tokens < 0 || desc->num_q_heads <= 0 || desc->head_dim <= 0 ||
      (desc->top_k > 0 && desc->topk_tokens == nullptr &&
       desc->topk_stride != -1)) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_token_sparse_mqa: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err,
                                      "onecat_attn_dcp_token_sparse_mqa");
  }
  const int32_t dcp_size = max(1, desc->dcp_size);
  const int32_t n_sub = (desc->q_is_ag_layout != 0) ? dcp_size : 1;
  const int32_t tk_stride =
      (desc->topk_stride == -1) ? -1
      : ((desc->topk_stride > 0) ? desc->topk_stride : desc->top_k);
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_q_heads),
                  static_cast<unsigned>(n_sub));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  {
    bool ran_tc16 = false;
    OnecatStatus tc_st =
        onecat::sm75::dsa_detail::try_launch_dcp_mqa_prefill_tc16_d256_sm75(
            desc, dcp_size, n_sub, tk_stride, cu_stream, &ran_tc16);
    if (ran_tc16) return tc_st;
  }
  const bool bs_pow2 =
      (desc->block_size > 0) && ((desc->block_size & (desc->block_size - 1)) == 0);
  if (desc->head_dim == 256 && desc->num_q_heads == 8 && desc->num_kv_heads == 1 &&
      bs_pow2 && desc->workspace != nullptr &&
      (desc->kv_codec == ONECAT_KV_FP16 ||
       desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
       desc->kv_codec == ONECAT_KV_FP8_E4M3)) {
    const int32_t num_splits = 16;
    const size_t total_sp =
        static_cast<size_t>(n_sub) * desc->num_tokens * 8u * num_splits;
    const size_t o_bytes = (total_sp * 256u * sizeof(float) + 255u) & ~size_t(255u);
    const size_t ml_bytes = (total_sp * sizeof(float) + 255u) & ~size_t(255u);
    if (desc->workspace_bytes >= o_bytes + 2u * ml_bytes) {
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      auto* part_o = reinterpret_cast<float*>(ws);
      auto* part_m = reinterpret_cast<float*>(ws + o_bytes);
      auto* part_l = reinterpret_cast<float*>(ws + o_bytes + ml_bytes);
      if (desc->kv_codec == ONECAT_KV_FP16) {
        return launch_dcp_mqa_g8_split_d256<ONECAT_KV_FP16>(
            desc, dcp_size, n_sub, tk_stride, num_splits, part_o, part_m,
            part_l, grid, cu_stream);
      }
      if (desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        return launch_dcp_mqa_g8_split_d256<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
            desc, dcp_size, n_sub, tk_stride, num_splits, part_o, part_m,
            part_l, grid, cu_stream);
      }
      return launch_dcp_mqa_g8_split_d256<ONECAT_KV_FP8_E4M3>(
          desc, dcp_size, n_sub, tk_stride, num_splits, part_o, part_m, part_l,
          grid, cu_stream);
    }
  }
  if (desc->head_dim == 256 &&
      ((reinterpret_cast<uintptr_t>(desc->q) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 7u) == 0u)) {
    if (desc->kv_codec == ONECAT_KV_FP16 &&
        ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) == 0u)) {
      return launch_dcp_mqa_d256<ONECAT_KV_FP16>(desc, dcp_size, tk_stride,
                                                 grid, cu_stream);
    }
    if (desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return launch_dcp_mqa_d256<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, dcp_size, tk_stride, grid, cu_stream);
    }
    if (desc->kv_codec == ONECAT_KV_FP8_E4M3) {
      return launch_dcp_mqa_d256<ONECAT_KV_FP8_E4M3>(desc, dcp_size, tk_stride,
                                                     grid, cu_stream);
    }
  }
  const size_t smem = static_cast<size_t>(4) * desc->head_dim * sizeof(float);
  if (smem + 64u > kSm75MaxSharedBytes) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_token_sparse_mqa: head_dim exceeds SM75 SMEM limit");
    return ONECAT_ERR_UNSUPPORTED;
  }
  dcp_token_sparse_mqa_sm75_kernel<<<grid, 128, smem, cu_stream>>>(
      static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
      desc->k_scales, desc->v_scales, desc->block_table, desc->topk_tokens,
      desc->token_to_seq, desc->seq_lens, desc->query_positions,
      desc->out_local, desc->lse_local, desc->peer_stride_bytes,
      desc->num_tokens, desc->max_q_len, desc->top_k, tk_stride,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->head_dim, desc->block_size, dcp_size, desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block, desc->q_is_ag_layout,
      desc->softmax_scale, desc->kv_codec);
  return check_kernel_launch("dcp_token_sparse_mqa_sm75");
}

extern "C" OnecatStatus onecat_attn_log_scaling_tau(
    const int32_t* positions, float* out_tau_fp32, int32_t num_tokens,
    int32_t n_floor, float alpha, OnecatStream stream) {
  if (!positions || !out_tau_fp32 || num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "tau");
  attn_log_scaling_tau_sm75_kernel<<<
      static_cast<unsigned>(ceil_div(num_tokens, 128)), 128, 0,
      onecat::detail::unwrap_stream(stream)>>>(positions, out_tau_fp32,
                                               num_tokens, n_floor, alpha);
  return check_kernel_launch("attn_log_scaling_tau_sm75");
}

extern "C" OnecatStatus onecat_attn_qr_l2_clip_scale(
    const OnecatQrClipScaleDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0 || desc->num_q_heads <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "qr");
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_q_heads));
  attn_qr_l2_clip_scale_sm75_kernel<<<grid, 128, 0,
                                      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<half*>(desc->q_inout), static_cast<half*>(desc->r_inout),
      static_cast<const half*>(desc->q_scale),
      static_cast<const half*>(desc->r_scale), desc->tau_fp32, desc->num_tokens,
      desc->num_q_heads, desc->head_dim, desc->d_rel, desc->qk_clip_threshold,
      desc->rel_clip_threshold, desc->eps, desc->q_scale_per_head_only,
      desc->r_scale_per_head_only);
  return check_kernel_launch("attn_qr_l2_clip_scale_sm75");
}

extern "C" OnecatStatus onecat_attn_kv_clip_norm_write(
    const OnecatKvClipNormWriteDesc* desc, OnecatStream stream) {
  if (!desc || !desc->k || !desc->v || !desc->slot_mapping || !desc->k_cache ||
      !desc->v_cache || desc->num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "kvcn");
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_kv_heads));
  attn_kv_clip_norm_write_sm75_kernel<<<
      grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->k), static_cast<const half*>(desc->v),
      desc->slot_mapping, desc->k_cache, desc->v_cache, desc->k_scales,
      desc->v_scales, desc->num_tokens, desc->num_kv_heads, desc->head_dim,
      desc->qk_clip_threshold, desc->eps, desc->normalize_v_no_gamma,
      desc->kv_codec);
  return check_kernel_launch("attn_kv_clip_norm_write_sm75");
}

extern "C" OnecatStatus onecat_rel_paged_attention(
    OnecatSession sess, const OnecatRelPagedAttnDesc* desc,
    OnecatStream stream) {
  if (!desc || !desc->q || !desc->k_cache || !desc->v_cache ||
      !desc->block_table || !desc->seq_lens || !desc->query_start_loc ||
      !desc->output || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0 || desc->num_seqs == 0) return ONECAT_OK;
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "rel");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->head_dim == 128) {
    OnecatStatus st = launch_rel_paged_attn_d128_sm75(desc, dev, cu_stream);
    if (st != ONECAT_ERR_UNSUPPORTED) return st;
  }
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_q_heads));
  const size_t smem = static_cast<size_t>(desc->head_dim) * sizeof(float);
  if (smem + 64u > kSm75MaxSharedBytes) return ONECAT_ERR_UNSUPPORTED;
  rel_paged_attn_sm75_kernel<<<grid, 128, smem, cu_stream>>>(
      static_cast<const half*>(desc->q), static_cast<const half*>(desc->r),
      static_cast<const half*>(desc->rel_logits_proj), desc->k_cache,
      desc->v_cache, desc->k_scales, desc->v_scales, desc->block_table,
      desc->seq_lens, desc->query_start_loc, static_cast<const half*>(desc->gate),
      static_cast<const half*>(desc->sinks), static_cast<half*>(desc->output),
      desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
      desc->num_q_heads, desc->num_kv_heads, desc->head_dim, desc->d_rel,
      desc->rel_extent, desc->block_size, desc->sliding_window,
      desc->softmax_scale, desc->kv_codec);
  return check_kernel_launch("rel_paged_attn_sm75");
}

extern "C" OnecatStatus onecat_rope_init_cache(float* cos_sin_cache_fp32,
                                               int32_t max_position,
                                               bool compressed,
                                               OnecatStream stream) {
  if (!cos_sin_cache_fp32 || max_position <= 0) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "rope");
  // Window keys: base 10000. Compressed keys: base 160000 with the YaRN ramp
  // that divides the low frequencies by 16 (the values of the Volta backend's
  // onecat_rope_init_cache).
  constexpr double kDim = 64.0;
  constexpr double kPi = 3.14159265358979323846;
  const double base = compressed ? 160000.0 : 10000.0;
  const double two_log_base = 2.0 * std::log(base);
  const double low = std::max(
      std::floor(kDim * std::log(65536.0 / (32.0 * 2.0 * kPi)) / two_log_base),
      0.0);
  const double high = std::min(
      std::ceil(kDim * std::log(65536.0 / (1.0 * 2.0 * kPi)) / two_log_base),
      kDim - 1.0);
  const double denom = std::max(high - low, 1e-3);
  RopeFreqsSm75 freqs{};
  for (int i = 0; i < 32; ++i) {
    double freq = 1.0 / std::pow(base, (2.0 * static_cast<double>(i)) / kDim);
    if (compressed) {
      const double ramp = std::min(
          std::max((static_cast<double>(i) - low) / denom, 0.0), 1.0);
      const double smooth = 1.0 - ramp;
      freq = (freq / 16.0) * (1.0 - smooth) + freq * smooth;
    }
    freqs.f[i] = freq;
  }
  rope_init_cache_sm75_kernel<<<
      static_cast<unsigned>((static_cast<int64_t>(max_position) + 7) / 8), 256,
      0, onecat::detail::unwrap_stream(stream)>>>(cos_sin_cache_fp32,
                                                  max_position, freqs);
  return check_kernel_launch("rope_init_cache_sm75");
}

extern "C" OnecatStatus onecat_rope_apply_tail64_fp16(
    const OnecatRopeTailDesc* desc, OnecatStream stream) {
  if (!desc || !desc->x_inout || !desc->cos_sin_cache || !desc->positions ||
      desc->num_tokens < 0 || desc->head_dim < 64) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "tail64");
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_heads));
  rope_apply_tail64_sm75_kernel<<<grid, 32, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<half*>(desc->x_inout), desc->cos_sin_cache, desc->positions,
      desc->num_tokens, desc->num_heads, desc->head_dim, desc->max_position,
      desc->pos_offset, desc->inverse);
  return check_kernel_launch("rope_apply_tail64_sm75");
}

extern "C" OnecatStatus onecat_attn_c2_pool_norm_fp16(
    const OnecatC2PoolNormDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_seqs <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "c2");
  c2_pool_norm_sm75_kernel<<<static_cast<unsigned>(desc->num_seqs), 128, 0,
                             onecat::detail::unwrap_stream(stream)>>>(
      desc->kv_fp32, desc->score_fp32,
      static_cast<const half*>(desc->norm_w_fp16), desc->positions,
      desc->query_start_loc, desc->state_slots, desc->partial_state_fp32,
      static_cast<half*>(desc->out_fp16), desc->num_seqs, desc->eps);
  return check_kernel_launch("c2_pool_norm_sm75");
}

extern "C" OnecatStatus onecat_attn_paged_latent_write_fp16(
    const OnecatPagedLatentWriteDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error(
        "onecat_attn_paged_latent_write_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->src_fp16 || !desc->kv_cache_fp16 || !desc->block_table ||
      !desc->token_to_seq || !desc->positions ||
      desc->max_blocks_per_seq <= 0 || desc->block_size <= 0 ||
      (desc->ratio != 1 && desc->ratio != 2 && desc->ratio != 4) ||
      (desc->block_size % desc->ratio) != 0 || desc->dim <= 0 ||
      (desc->dim & 7) != 0) {
    onecat::detail::set_last_error(
        "onecat_attn_paged_latent_write_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "plw");
  paged_latent_write_fp16_sm75_kernel<<<
      static_cast<unsigned>(desc->num_tokens), 128, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->src_fp16),
      static_cast<half*>(desc->kv_cache_fp16), desc->block_table,
      desc->token_to_seq, desc->positions, desc->num_tokens,
      desc->max_blocks_per_seq, desc->block_size, desc->ratio, desc->dim);
  return check_kernel_launch("paged_latent_write_fp16_sm75");
}

extern "C" OnecatStatus onecat_attn_paged_latent_write_int8(
    const OnecatPagedLatentInt8WriteDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = std::max(1, desc->dcp_size);
  if ((desc->ratio != 1 && desc->ratio != 2 && desc->ratio != 4) || desc->block_size <= 0 ||
      desc->block_size % desc->ratio != 0 || desc->dim <= 0 || desc->dim > 512 ||
      desc->dim % 64 != 0 || (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size) {
    onecat::detail::set_last_error("onecat_attn_paged_latent_write_int8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "plwi8");
  paged_latent_write_int8_sm75_kernel<<<
      static_cast<unsigned>(desc->num_tokens),
      static_cast<unsigned>((desc->dim >> 6) * 32), 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->src_fp16),
      static_cast<int8_t*>(desc->kv_cache_i8), desc->kv_scales_fp32,
      desc->block_table, desc->token_to_seq, desc->positions, desc->num_tokens,
      desc->max_blocks_per_seq, desc->block_size, desc->ratio, desc->dim,
      dcp_size, desc->dcp_rank, desc->virtual_dummy_block,
      desc->phys_dummy_block);
  return check_kernel_launch("paged_latent_write_int8_sm75");
}

extern "C" OnecatStatus onecat_kv_block_copy_bytes(
    void* cache_bytes, const int32_t* src_vblocks, const int32_t* dst_vblocks,
    int32_t num_pairs, int32_t bytes_per_block, int32_t dcp_size,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block,
    OnecatStream stream) {
  if (num_pairs <= 0 || bytes_per_block <= 0) return ONECAT_OK;
  const int32_t shards = std::max(1, dcp_size);
  if (!cache_bytes || !src_vblocks || !dst_vblocks || (shards & (shards - 1)) != 0 ||
      dcp_rank < 0 || dcp_rank >= shards) {
    onecat::detail::set_last_error("onecat_kv_block_copy_bytes: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "kvcp");
  // One thread per 16 bytes, whole warps, at most 256.
  const int32_t threads = std::min(256, std::max(1, (bytes_per_block + 511) / 512) * 32);
  kv_block_copy_bytes_sm75_kernel<<<static_cast<unsigned>(num_pairs), threads, 0,
                                    onecat::detail::unwrap_stream(stream)>>>(
      static_cast<uint8_t*>(cache_bytes), src_vblocks, dst_vblocks, num_pairs,
      bytes_per_block, shards, dcp_rank, virtual_dummy_block, phys_dummy_block);
  return check_kernel_launch("kv_block_copy_bytes_sm75");
}

extern "C" OnecatStatus onecat_kv_block_transfer_bytes(
    const OnecatKvBlockTransferDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_blocks <= 0 || desc->bytes_per_block <= 0) {
    return ONECAT_OK;
  }
  if (!desc->cache_bytes || !desc->linear_bytes || !desc->phys_blocks) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "kvtr");
  kv_block_transfer_bytes_sm75_kernel<<<static_cast<unsigned>(desc->num_blocks),
                                        256, 0,
                                        onecat::detail::unwrap_stream(stream)>>>(
      static_cast<uint8_t*>(desc->cache_bytes),
      static_cast<uint8_t*>(desc->linear_bytes), desc->phys_blocks,
      desc->num_blocks, desc->bytes_per_block, desc->is_scatter);
  return check_kernel_launch("kv_block_transfer_bytes_sm75");
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 Relative-Bias Paged Attention:
//   1. Split-K Vectorized GQA Decode (D=128, GQA_G in {1,2,3,4}, zero-barrier KV loop)
//   2. TensorCore mma.m16n8k16 FlashAttention-2 Prefill with TensorCore Relative Bias
//      (D=128, kBr=64, kBc=32, 4 warps, 52.5 KiB dynamic SMEM -> 3 CTAs/SM, lmem == 0B)
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

#include "onecat/ops_attention.h"

#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::rel_attn_detail {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::ldmatrix_x4;
using onecat::sm80::mma_m16n8k16_f16;
using onecat::sm80::smem_u32_addr;

static constexpr int kRelMaxDRel = 64;
static constexpr float kRelNegInf = -1e30f;
static constexpr float kRelLog2E = 1.4426950408889634074f;

static __device__ __forceinline__ float rel_fast_exp2f(float x) {
  float r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
#else
  r = exp2f(x);
#endif
  return r;
}

static __device__ __forceinline__ int rel_swiz8(int row, int c8) {
  return row * 16 + (c8 ^ (row & 7));
}

static __device__ __forceinline__ float rel_sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ uint32_t rel_pack_f2h2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ float rel_load_kv_scalar(
    const void* cache, const float* scales, size_t th_idx, int d,
    OnecatKvCodec codec) {
  const size_t idx = th_idx * 128u + static_cast<size_t>(d);
  if (codec == ONECAT_KV_FP16) {
    return __half2float(__ldg(static_cast<const half*>(cache) + idx));
  }
  const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
  if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return static_cast<float>(__ldg(static_cast<const int8_t*>(cache) + idx)) *
           sc;
  }
  return fp8_e4m3fn_to_f32(__ldg(static_cast<const uint8_t*>(cache) + idx)) *
         sc;
}

template <OnecatKvCodec CODEC>
static __device__ __forceinline__ void rel_load_kv_vec4_d128(
    const void* cache, const float* scales, size_t th_idx, int lane, float& v0,
    float& v1, float& v2, float& v3) {
  const size_t base = th_idx * 128u + static_cast<size_t>(lane) * 4u;
  if constexpr (CODEC == ONECAT_KV_FP16) {
    const uint2 raw =
        __ldg(reinterpret_cast<const uint2*>(static_cast<const half*>(cache) +
                                             base));
    const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    v0 = f0.x;
    v1 = f0.y;
    v2 = f1.x;
    v3 = f1.y;
  } else if constexpr (CODEC == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
    const char4 raw =
        __ldg(reinterpret_cast<const char4*>(static_cast<const int8_t*>(cache) +
                                             base));
    v0 = static_cast<float>(raw.x) * sc;
    v1 = static_cast<float>(raw.y) * sc;
    v2 = static_cast<float>(raw.z) * sc;
    v3 = static_cast<float>(raw.w) * sc;
  } else {
    const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
    const uchar4 raw = __ldg(reinterpret_cast<const uchar4*>(
        static_cast<const uint8_t*>(cache) + base));
    v0 = fp8_e4m3fn_to_f32(raw.x) * sc;
    v1 = fp8_e4m3fn_to_f32(raw.y) * sc;
    v2 = fp8_e4m3fn_to_f32(raw.z) * sc;
    v3 = fp8_e4m3fn_to_f32(raw.w) * sc;
  }
}

// ============================================================================
// 1. High-Bandwidth Split-K GQA Vectorized Decode Kernel (D=128)
//    GQA_G in {2,3,4}: 1 CTA shares K/V & rel_proj loads across GQA_G Q heads.
//    GQA_G == 1: 1 CTA per (tok, qh, split) for kv_group == 1 or kv_group > 4.
// ============================================================================

template <OnecatKvCodec CODEC, int GQA_G>
__global__ __launch_bounds__(128, 4) void rel_paged_decode_splitk_d128_sm80_kernel(
    const half* __restrict__ q_in, const half* __restrict__ r_in,
    const half* __restrict__ rel_proj, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output,
    float* __restrict__ o_part, float* __restrict__ lse_part, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t d_rel, int32_t rel_extent, int32_t block_size,
    int32_t sliding_window, float softmax_scale, int32_t num_splits) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  int32_t tok = 0;
  int32_t kvh = 0;
  int32_t qh_base = 0;
  if constexpr (GQA_G > 1) {
    if (bid >= num_tokens * num_kv_heads || split >= num_splits) return;
    tok = bid / num_kv_heads;
    kvh = bid - tok * num_kv_heads;
    qh_base = kvh * GQA_G;
  } else {
    if (bid >= num_tokens * num_q_heads || split >= num_splits) return;
    tok = bid / num_q_heads;
    qh_base = bid - tok * num_q_heads;
    kvh = qh_base / (num_q_heads / num_kv_heads);
  }

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t seqlen = __ldg(seq_lens + seq);
  const int32_t pos_q = seqlen - q_len + (tok - q_start);
  const int32_t kv_hi = min(pos_q + 1, seqlen);
  const int32_t kv_lo =
      (sliding_window > 0) ? max(0, pos_q - sliding_window + 1) : 0;
  const int32_t kv_span = kv_hi - kv_lo;

  if (kv_span <= 0) {
#pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
      const int64_t th = static_cast<int64_t>(tok) * num_q_heads + qh_base + g;
      if (num_splits == 1) {
        output[th * 128LL + tid] = __float2half_rn(0.0f);
      } else if (tid == 0) {
        lse_part[th * num_splits + split] = -INFINITY;
      }
    }
    return;
  }

  const int32_t chunk = (kv_span + num_splits - 1) / num_splits;
  const int32_t k_begin = kv_lo + split * chunk;
  const int32_t k_end = min(kv_hi, k_begin + chunk);
  if (k_begin >= k_end) {
    if (num_splits > 1 && tid == 0) {
#pragma unroll
      for (int g = 0; g < GQA_G; ++g) {
        const int64_t th =
            static_cast<int64_t>(tok) * num_q_heads + qh_base + g;
        lse_part[th * num_splits + split] = -INFINITY;
      }
    }
    return;
  }

  __shared__ float s_r[GQA_G][kRelMaxDRel];
  __shared__ float s_o[4][128];
  __shared__ float s_m[4];
  __shared__ float s_l[4];

  const bool use_rel =
      (r_in != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);
  const bool fast_rel = use_rel && (d_rel <= 32);

  float q_reg[GQA_G][4];
  float r_reg[GQA_G];
  float o_reg[GQA_G][4];
  float m_w[GQA_G];
  float l_w[GQA_G];

#pragma unroll
  for (int g = 0; g < GQA_G; ++g) {
    const int64_t th = static_cast<int64_t>(tok) * num_q_heads + qh_base + g;
    const uint2 qraw =
        __ldg(reinterpret_cast<const uint2*>(q_in + th * 128LL + lane * 4));
    const float2 qf0 = __half22float2(*reinterpret_cast<const half2*>(&qraw.x));
    const float2 qf1 = __half22float2(*reinterpret_cast<const half2*>(&qraw.y));
    q_reg[g][0] = qf0.x * softmax_scale;
    q_reg[g][1] = qf0.y * softmax_scale;
    q_reg[g][2] = qf1.x * softmax_scale;
    q_reg[g][3] = qf1.y * softmax_scale;

    r_reg[g] = 0.0f;
    if (fast_rel && lane < d_rel) {
      r_reg[g] = __half2float(__ldg(r_in + th * d_rel + lane));
    } else if (use_rel && !fast_rel && tid < d_rel && tid < kRelMaxDRel) {
      s_r[g][tid] = __half2float(__ldg(r_in + th * d_rel + tid));
    }
    o_reg[g][0] = 0.0f;
    o_reg[g][1] = 0.0f;
    o_reg[g][2] = 0.0f;
    o_reg[g][3] = 0.0f;
    m_w[g] = -INFINITY;
    l_w[g] = 0.0f;
  }
  if (use_rel && !fast_rel) __syncthreads();

  const int32_t* bt_row =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t blk_shift =
      ((block_size & (block_size - 1)) == 0) ? (__ffs(block_size) - 1) : -1;
  const int32_t blk_mask = block_size - 1;

  for (int32_t pos_k = k_begin + warp; pos_k < k_end; pos_k += 4) {
    const int32_t logical_blk =
        (blk_shift >= 0) ? (pos_k >> blk_shift) : (pos_k / block_size);
    const int32_t blk_off =
        (blk_shift >= 0) ? (pos_k & blk_mask) : (pos_k - logical_blk * block_size);
    const int32_t phys_blk = __ldg(bt_row + logical_blk);
    const size_t slot_head_idx =
        (static_cast<size_t>(phys_blk) * block_size + blk_off) * num_kv_heads +
        kvh;

    float k0, k1, k2, k3;
    rel_load_kv_vec4_d128<CODEC>(k_cache, k_scales, slot_head_idx, lane, k0, k1,
                                 k2, k3);
    float v0, v1, v2, v3;
    rel_load_kv_vec4_d128<CODEC>(v_cache, v_scales, slot_head_idx, lane, v0, v1,
                                 v2, v3);

    const int32_t dist = pos_q - pos_k;
    const bool has_rel_dist = (use_rel && dist >= 0 && dist < rel_extent);
    const float rp_fast =
        (fast_rel && has_rel_dist && lane < d_rel)
            ? __half2float(
                  __ldg(rel_proj + static_cast<int64_t>(lane) * rel_extent +
                        dist))
            : 0.0f;

#pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
      float dot = fmaf(q_reg[g][0], k0,
                       fmaf(q_reg[g][1], k1,
                            fmaf(q_reg[g][2], k2, q_reg[g][3] * k3)));
      float score = warp_reduce_sum(dot);
      if (has_rel_dist) {
        float rb = 0.0f;
        if (fast_rel) {
          rb = r_reg[g] * rp_fast;
        } else {
          for (int32_t j = lane; j < d_rel; j += 32) {
            rb = fmaf(
                s_r[g][j],
                __half2float(
                    __ldg(rel_proj + static_cast<int64_t>(j) * rel_extent +
                          dist)),
                rb);
          }
        }
        rb = warp_reduce_sum(rb);
        score += __half2float(__float2half_rn(rb));
      }

      const float new_m = fmaxf(m_w[g], score);
      const float alpha = (m_w[g] == -INFINITY) ? 0.0f : __expf(m_w[g] - new_m);
      const float p = __expf(score - new_m);
      l_w[g] = l_w[g] * alpha + p;
      m_w[g] = new_m;
      o_reg[g][0] = fmaf(o_reg[g][0], alpha, p * v0);
      o_reg[g][1] = fmaf(o_reg[g][1], alpha, p * v1);
      o_reg[g][2] = fmaf(o_reg[g][2], alpha, p * v2);
      o_reg[g][3] = fmaf(o_reg[g][3], alpha, p * v3);
    }
  }

#pragma unroll
  for (int g = 0; g < GQA_G; ++g) {
    s_o[warp][lane * 4 + 0] = o_reg[g][0];
    s_o[warp][lane * 4 + 1] = o_reg[g][1];
    s_o[warp][lane * 4 + 2] = o_reg[g][2];
    s_o[warp][lane * 4 + 3] = o_reg[g][3];
    if (lane == 0) {
      s_m[warp] = m_w[g];
      s_l[warp] = l_w[g];
    }
    __syncthreads();

    float m_all = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) m_all = fmaxf(m_all, s_m[w]);
    float l_all = 0.0f;
    float o_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_l[w] > 0.0f) {
        const float fac = __expf(s_m[w] - m_all);
        l_all += s_l[w] * fac;
        o_sum += s_o[w][tid] * fac;
      }
    }

    const float o_norm = (l_all > 0.0f) ? (o_sum / l_all) : 0.0f;
    const float lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
    const int64_t th = static_cast<int64_t>(tok) * num_q_heads + qh_base + g;

    if (num_splits == 1) {
      float val = o_norm;
      if (gate != nullptr) {
        val *= rel_sigmoid_f32(__half2float(__ldg(gate + th * 128LL + tid)));
      }
      if (sinks != nullptr) {
        val *= rel_sigmoid_f32(lse - __half2float(__ldg(sinks + th)));
      }
      output[th * 128LL + tid] = __float2half_rn(val);
    } else {
      const int64_t part_idx = th * num_splits + split;
      o_part[part_idx * 128LL + tid] = o_norm;
      if (tid == 0) lse_part[part_idx] = lse;
    }
    if constexpr (GQA_G > 1) {
      if (g + 1 < GQA_G) __syncthreads();
    }
  }
}

// ============================================================================
// 1b. Native SM80 TensorCore Split-K Relative-Bias Decode (FP16 KV, D=128, G<=8)
//     Mirrors gqa_decode_tc_sm80 (kTile=64, 4 warps x 16 tokens, K/V ping-pong
//     cp.async.cg, XOR-swizzled ldmatrix.x4, 37.25 KiB SMEM -> 4 CTAs/SM) AND
//     computes R @ RelProj^T via coalesced s_rp[64][18] + mma.m16n8k16 with
//     ZERO uncoalesced strided loads and ZERO extra barriers for d_rel <= 16!
// ============================================================================

struct __align__(16) RelDecodeTcD128Smem {
  static constexpr int kDim = 128;
  static constexpr int kVecsD = 16;
  static constexpr int kTile = 64;
  static constexpr int kMaxG = 8;
  static constexpr int kRpStride = 18;  // 16 + 2 -> gcd(9,32)=1, 0 bank conflicts
  uint4 s_q[kMaxG * kVecsD];            //  2,048 B
  half s_r[kMaxG][kRelMaxDRel];         //  1,024 B
  union {
    struct {
      uint4 s_k[kTile * kVecsD];        // 16,384 B
      uint4 s_v[kTile * kVecsD];        // 16,384 B
      half s_rp[kTile][kRpStride];      //  2,304 B
    } kv;
    struct {
      float s_wo[4][kMaxG][kDim];       // 16,384 B
      float s_wm[4][kMaxG];             //    128 B
      float s_wl[4][kMaxG];             //    128 B
    } merge;
  };
};

__global__ __launch_bounds__(128, 4) void rel_paged_decode_tc_d128_sm80_kernel(
    const half* __restrict__ q_in, const half* __restrict__ r_in,
    const half* __restrict__ rel_proj, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output,
    float* __restrict__ o_part, float* __restrict__ lse_part, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t d_rel, int32_t rel_extent, int32_t block_size,
    int32_t sliding_window, float softmax_scale, int32_t num_splits) {
  constexpr int kDim = RelDecodeTcD128Smem::kDim;
  constexpr int kTile = RelDecodeTcD128Smem::kTile;
  constexpr int kMaxG = RelDecodeTcD128Smem::kMaxG;

  __shared__ RelDecodeTcD128Smem sm;

  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  if (bid >= num_tokens * num_kv_heads || split >= num_splits) return;

  const int32_t tok = bid / num_kv_heads;
  const int32_t kvh = bid - tok * num_kv_heads;
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t qh_base = kvh * gqa_ratio;
  const int64_t q_base_head =
      static_cast<int64_t>(tok) * num_q_heads + qh_base;

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t seqlen = __ldg(seq_lens + seq);
  const int32_t pos_q = seqlen - q_len + (tok - q_start);
  const int32_t kv_hi = min(pos_q + 1, seqlen);
  const int32_t kv_lo =
      (sliding_window > 0) ? max(0, pos_q - sliding_window + 1) : 0;
  const int32_t kv_span = kv_hi - kv_lo;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (kv_span <= 0) {
    for (int32_t h = 0; h < gqa_ratio; ++h) {
      const int64_t th = q_base_head + h;
      if (num_splits == 1) {
        output[th * kDim + tid] = __float2half_rn(0.0f);
      } else if (tid == 0) {
        lse_part[th * num_splits + split] = -INFINITY;
      }
    }
    return;
  }

  const int32_t raw_chunk = (kv_span + num_splits - 1) / num_splits;
  const int32_t per_split =
      (num_splits > 1) ? ((raw_chunk + 15) & ~15) : kv_span;
  const int32_t k_begin = kv_lo + split * per_split;
  const int32_t k_end = min(kv_hi, k_begin + per_split);
  if (k_begin >= k_end) {
    if (num_splits > 1 && tid < gqa_ratio) {
      lse_part[(q_base_head + tid) * num_splits + split] = -INFINITY;
    }
    return;
  }

  // Stage Q[gqa_ratio, 128] into XOR-swizzled SMEM (128 threads == 8 * 16 uint4s!).
  {
    const int r = tid >> 4;
    const int c8 = tid & 15;
    uint4* dst_q = &sm.s_q[rel_swiz8(r, c8)];
    if (r < gqa_ratio) {
      cp_async16_cg_zfill(dst_q, q_in + (q_base_head + r) * kDim + c8 * 8, true);
    } else {
      *dst_q = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_async_commit();
  }

  const bool use_rel =
      (r_in != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);
  const int32_t d_rel_pad = use_rel ? (((d_rel + 15) / 16) * 16) : 0;
  if (use_rel) {
    for (int idx = tid; idx < kMaxG * d_rel_pad; idx += 128) {
      const int r = idx / d_rel_pad;
      const int j = idx - r * d_rel_pad;
      sm.s_r[r][j] = (r < gqa_ratio && j < d_rel)
                         ? __ldg(r_in + (q_base_head + r) * d_rel + j)
                         : __float2half(0.0f);
    }
  }

  const int32_t* bt_row =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t blk_shift = __ffs(block_size) - 1;
  const int32_t blk_mask = block_size - 1;
  const size_t tok_stride = static_cast<size_t>(num_kv_heads) * kDim;
  const int32_t my_r0 = tid >> 4;
  const int32_t my_c8 = tid & 15;
  const size_t col_off =
      static_cast<size_t>(kvh) * kDim + static_cast<size_t>(my_c8) * 8u;

  auto issue_kv = [&](int32_t tile_beg, uint4* dst, const half* cache) {
#pragma unroll 2
    for (int it = 0; it < 8; ++it) {
      const int c = my_r0 + it * 8;
      const int32_t pos = tile_beg + c;
      const bool ok = (pos < k_end);
      const half* gp = cache;
      if (ok) {
        const int32_t lb = pos >> blk_shift;
        const int32_t bo = pos & blk_mask;
        const int32_t pb = __ldg(bt_row + lb);
        gp = cache +
             (static_cast<size_t>(pb) * block_size + bo) * tok_stride + col_off;
      }
      cp_async16_cg_zfill(&dst[rel_swiz8(c, my_c8)], gp, ok);
    }
    cp_async_commit();
  };

  const int32_t n_tiles = (k_end - k_begin + kTile - 1) / kTile;
  issue_kv(k_begin, sm.kv.s_k, k_cache);
  issue_kv(k_begin, sm.kv.s_v, v_cache);

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t kv_off = warp * 16;

  const int32_t q_r = lane & 7;
  const int32_t q_c4 = lane >> 3;
  const int32_t l_hi = lane >> 4;
  const int32_t kb_r = kv_off + ((lane >> 4) * 8) + (lane & 7);
  const int32_t kb_c = (lane >> 3) & 1;
  const int32_t v_r = kv_off + (lane & 15);

  float o[16][2];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f;
    o[db][1] = 0.0f;
  }
  float m0 = kRelNegInf;
  float l0 = 0.0f;

  // Wait for Q + K[0] while V[0] streams in!
  cp_async_wait<1>();
  __syncthreads();

  auto load_rp_chunk = [&](int32_t tile_beg, int32_t rk) {
    const int32_t dist_lo = pos_q - (tile_beg + 63);
#pragma unroll 2
    for (int idx = tid; idx < 16 * 64; idx += 128) {
      const int j_loc = idx >> 6;
      const int u = idx & 63;
      const int32_t j = rk + j_loc;
      const int32_t dist = dist_lo + u;
      half rv = __float2half(0.0f);
      if (j < d_rel && dist >= 0 && dist < rel_extent) {
        rv = __ldg(rel_proj + static_cast<int64_t>(j) * rel_extent + dist);
      }
      sm.kv.s_rp[63 - u][j_loc] = rv;
    }
  };

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    const int32_t tile_beg = k_begin + ti * kTile;
    const bool has_nxt = (ti + 1 < n_tiles);
    const int32_t dist_hi = pos_q - tile_beg;
    const int32_t dist_lo = dist_hi - 63;
    const bool tile_has_rel =
        use_rel && (dist_lo < rel_extent) && (dist_hi >= 0);

    // 1. Q[8, 128] @ K_warp[16, 128]^T -> s00, s01, s10, s11
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
#pragma unroll 1
    for (int ks = 0; ks < 8; ks += 2) {
      const int c8 = ks * 2;
      const uint4 qa = ldmatrix_x4<false>(
          smem_u32_addr(&sm.s_q[rel_swiz8(q_r, c8 + q_c4)]));
      const uint4 kb0 = ldmatrix_x4<false>(
          smem_u32_addr(&sm.kv.s_k[rel_swiz8(kb_r, c8 + kb_c)]));
      const uint4 kb1 = ldmatrix_x4<false>(
          smem_u32_addr(&sm.kv.s_k[rel_swiz8(kb_r, c8 + 2 + kb_c)]));
      float t2 = 0.f, t3 = 0.f;
      mma_m16n8k16_f16(s00, s01, t2, t3, qa.x, 0u, qa.y, 0u, kb0.x, kb0.y);
      t2 = 0.f; t3 = 0.f;
      mma_m16n8k16_f16(s10, s11, t2, t3, qa.x, 0u, qa.y, 0u, kb0.z, kb0.w);
      t2 = 0.f; t3 = 0.f;
      mma_m16n8k16_f16(s00, s01, t2, t3, qa.z, 0u, qa.w, 0u, kb1.x, kb1.y);
      t2 = 0.f; t3 = 0.f;
      mma_m16n8k16_f16(s10, s11, t2, t3, qa.z, 0u, qa.w, 0u, kb1.z, kb1.w);
    }

    // Load first 16 dims of RelProj[16, 64] coalesced while V[ti] finishes landing!
    if (tile_has_rel) {
      load_rp_chunk(tile_beg, 0);
    }

    // 1 single barrier waits for V[ti], s_k completion, AND s_rp[0]!!
    cp_async_wait<0>();
    __syncthreads();
    if (has_nxt) {
      issue_kv(tile_beg + kTile, sm.kv.s_k, k_cache);
    }

    s00 *= softmax_scale;
    s01 *= softmax_scale;
    s10 *= softmax_scale;
    s11 *= softmax_scale;

    if (tile_has_rel) {
      float rb00 = 0.0f, rb01 = 0.0f, rb10 = 0.0f, rb11 = 0.0f;
      for (int32_t rk = 0; rk < d_rel_pad; rk += 16) {
        if (rk > 0) {
          __syncthreads();
          load_rp_chunk(tile_beg, rk);
          __syncthreads();
        }
        const uint32_t ra0 = *reinterpret_cast<const uint32_t*>(&sm.s_r[g][rk + 2 * t]);
        const uint32_t ra2 = *reinterpret_cast<const uint32_t*>(&sm.s_r[g][rk + 2 * t + 8]);
        const int c_row0 = kv_off + g;
        const int c_row1 = kv_off + 8 + g;
        const uint32_t rb_b00 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_rp[c_row0][2 * t]);
        const uint32_t rb_b01 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_rp[c_row0][2 * t + 8]);
        const uint32_t rb_b10 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_rp[c_row1][2 * t]);
        const uint32_t rb_b11 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_rp[c_row1][2 * t + 8]);
        float t2 = 0.f, t3 = 0.f;
        mma_m16n8k16_f16(rb00, rb01, t2, t3, ra0, 0u, ra2, 0u, rb_b00, rb_b01);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_f16(rb10, rb11, t2, t3, ra0, 0u, ra2, 0u, rb_b10, rb_b11);
      }
      s00 += __half2float(__float2half_rn(rb00));
      s01 += __half2float(__float2half_rn(rb01));
      s10 += __half2float(__float2half_rn(rb10));
      s11 += __half2float(__float2half_rn(rb11));
    }

    // 2. Mask out-of-bounds KV positions & online softmax
    const int32_t warp_lim = k_end - (tile_beg + kv_off);
    if (warp_lim > 0) {
      if (warp_lim < 16) {
        const int c0 = 2 * t;
        const int c1 = c0 + 1;
        const int c2 = 8 + c0;
        const int c3 = c2 + 1;
        if (c0 >= warp_lim) s00 = kRelNegInf;
        if (c1 >= warp_lim) s01 = kRelNegInf;
        if (c2 >= warp_lim) s10 = kRelNegInf;
        if (c3 >= warp_lim) s11 = kRelNegInf;
      }

      float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      const float nm0 = fmaxf(m0, rm0);
      const float nm0_l2 = (nm0 > -1e25f) ? (nm0 * kRelLog2E) : 0.0f;

      if (__any_sync(0xffffffffu, nm0 != m0)) {
        const float so0 =
            (nm0 == m0)
                ? 1.0f
                : ((m0 > -1e25f) ? rel_fast_exp2f(fmaf(m0, kRelLog2E, -nm0_l2))
                                 : 0.0f);
        l0 *= so0;
#pragma unroll
        for (int db = 0; db < 16; ++db) {
          o[db][0] *= so0;
          o[db][1] *= so0;
        }
      }
      const float e00 = (s00 > -1e25f) ? rel_fast_exp2f(fmaf(s00, kRelLog2E, -nm0_l2)) : 0.0f;
      const float e01 = (s01 > -1e25f) ? rel_fast_exp2f(fmaf(s01, kRelLog2E, -nm0_l2)) : 0.0f;
      const float e10 = (s10 > -1e25f) ? rel_fast_exp2f(fmaf(s10, kRelLog2E, -nm0_l2)) : 0.0f;
      const float e11 = (s11 > -1e25f) ? rel_fast_exp2f(fmaf(s11, kRelLog2E, -nm0_l2)) : 0.0f;
      float pl0 = (e00 + e01) + (e10 + e11);
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
      l0 += pl0;
      m0 = nm0;

      const uint32_t pa0 = rel_pack_f2h2(e00, e01);
      const uint32_t pa2 = rel_pack_f2h2(e10, e11);
#pragma unroll
      for (int db = 0; db < 16; db += 2) {
        const uint4 vb = ldmatrix_x4<true>(
            smem_u32_addr(&sm.kv.s_v[rel_swiz8(v_r, db + l_hi)]));
        float t2 = 0.f, t3 = 0.f;
        mma_m16n8k16_f16(o[db + 0][0], o[db + 0][1], t2, t3, pa0, 0u, pa2, 0u,
                         vb.x, vb.y);
        t2 = 0.f; t3 = 0.f;
        mma_m16n8k16_f16(o[db + 1][0], o[db + 1][1], t2, t3, pa0, 0u, pa2, 0u,
                         vb.z, vb.w);
      }
    }

    if (has_nxt) {
      cp_async_wait<0>();
      __syncthreads();
      issue_kv(tile_beg + kTile, sm.kv.s_v, v_cache);
    }
  }

  // Merge 4 token-warps in reused SMEM
  __syncthreads();
  if (t == 0 && g < gqa_ratio) {
    sm.merge.s_wm[warp][g] = (l0 > 0.0f) ? m0 : kRelNegInf;
    sm.merge.s_wl[warp][g] = l0;
  }
  if (g < gqa_ratio) {
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      const int32_t d0 = db * 8 + 2 * t;
      *reinterpret_cast<float2*>(&sm.merge.s_wo[warp][g][d0]) =
          make_float2(o[db][0], o[db][1]);
    }
  }
  __syncthreads();

  for (int32_t h = 0; h < gqa_ratio; ++h) {
    float m_max = kRelNegInf;
#pragma unroll
    for (int w = 0; w < 4; ++w) m_max = fmaxf(m_max, sm.merge.s_wm[w][h]);
    float w_sc[4];
    float l_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lw = sm.merge.s_wl[w][h];
      const float mw = sm.merge.s_wm[w][h];
      const float e = (lw > 0.0f && m_max > -1e25f) ? __expf(mw - m_max) : 0.0f;
      w_sc[w] = e;
      l_sum += lw * e;
    }
    const int64_t th = q_base_head + h;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float lse = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -INFINITY;

    if (num_splits == 1) {
      float acc = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (w_sc[w] > 0.0f) acc = fmaf(w_sc[w], sm.merge.s_wo[w][h][tid], acc);
      }
      float val = acc * inv_l;
      if (gate != nullptr) {
        val *= rel_sigmoid_f32(__half2float(__ldg(gate + th * kDim + tid)));
      }
      if (sinks != nullptr) {
        val *= rel_sigmoid_f32(lse - __half2float(__ldg(sinks + th)));
      }
      output[th * kDim + tid] = __float2half_rn(val);
    } else {
      const int64_t part_idx = th * num_splits + split;
      if (tid == 0) lse_part[part_idx] = lse;
      float* po = o_part + part_idx * kDim;
      if (tid < 64) {
        const int32_t d = tid * 2;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if (w_sc[w] > 0.0f) {
            const float2 fv =
                *reinterpret_cast<const float2*>(&sm.merge.s_wo[w][h][d]);
            a0 = fmaf(w_sc[w], fv.x, a0);
            a1 = fmaf(w_sc[w], fv.y, a1);
          }
        }
        *reinterpret_cast<float2*>(po + d) =
            make_float2(a0 * inv_l, a1 * inv_l);
      }
    }
  }
}

// Zero-SMEM, zero-barrier 1-warp (32T x float4 = 128 dims) Split-K combine!
__global__ __launch_bounds__(32, 16) void rel_paged_combine_d128_sm80_kernel(
    const float* __restrict__ o_part, const float* __restrict__ lse_part,
    const half* __restrict__ gate, const half* __restrict__ sinks,
    half* __restrict__ output, int32_t total_th, int32_t num_splits) {
  const int32_t th = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (th >= total_th) return;

  const int64_t base_sp = static_cast<int64_t>(th) * num_splits;
  const float lv =
      (lane < num_splits) ? __ldg(lse_part + base_sp + lane) : -INFINITY;
  float m_all = lv;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    m_all = fmaxf(m_all, __shfl_xor_sync(0xffffffffu, m_all, off));
  }
  const float my_w =
      (lane < num_splits && lv > -1e25f && m_all > -1e25f) ? __expf(lv - m_all)
                                                           : 0.0f;
  float l_all = my_w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_all += __shfl_xor_sync(0xffffffffu, l_all, off);
  }
  float sc = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  if (sinks != nullptr) {
    const float lse_final = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
    sc *= rel_sigmoid_f32(lse_final - __half2float(__ldg(sinks + th)));
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const float4* op4 =
      reinterpret_cast<const float4*>(o_part + base_sp * 128LL) + lane;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float w = __shfl_sync(0xffffffffu, my_w, s);
    if (w > 0.0f) {
      const float4 ov = __ldg(op4 + static_cast<int64_t>(s) * 32LL);
      a0 = fmaf(w, ov.x, a0);
      a1 = fmaf(w, ov.y, a1);
      a2 = fmaf(w, ov.z, a2);
      a3 = fmaf(w, ov.w, a3);
    }
  }

  float v0 = a0 * sc, v1 = a1 * sc, v2 = a2 * sc, v3 = a3 * sc;
  if (gate != nullptr) {
    const uint2 gv = __ldg(reinterpret_cast<const uint2*>(
        gate + static_cast<int64_t>(th) * 128LL + lane * 4));
    const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
    const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
    v0 *= rel_sigmoid_f32(g01.x);
    v1 *= rel_sigmoid_f32(g01.y);
    v2 *= rel_sigmoid_f32(g23.x);
    v3 *= rel_sigmoid_f32(g23.y);
  }
  const half2 h01 = __floats2half2_rn(v0, v1);
  const half2 h23 = __floats2half2_rn(v2, v3);
  *reinterpret_cast<uint2*>(output + static_cast<int64_t>(th) * 128LL +
                            lane * 4) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                 *reinterpret_cast<const uint32_t*>(&h23));
}

// ============================================================================
// 2. Native SM80 TensorCore FlashAttention-2 Relative-Bias Prefill (D=128)
//    kBr = 64 (4 warps x 16 rows), kBc = 32, D = 128, dynamic SMEM = 52.5 KiB
//    (3 CTAs/SM on A100!). Computes BOTH Q*K^T, R*rel_proj, and P*V via
//    mma.sync.aligned.m16n8k16 with ZERO warp divergence and ZERO spills!
// ============================================================================

struct __align__(16) RelPrefillD128Smem {
  static constexpr int kBr = 64;
  static constexpr int kBc = 32;
  static constexpr int kStrideD = 136;    // 128 + 8 -> 16B aligned, 0 bank conflict
  static constexpr int kRelStride = 24;   // 16 + 8 -> 16B aligned, 0 bank conflict
  half s_q[kBr * kStrideD];               // 17,408 B
  half s_k[kBc * kStrideD];               //  8,704 B
  half s_v[kBc * kStrideD];               //  8,704 B
  half s_r[kBr * kRelMaxDRel];            //  8,192 B
  half s_rel[96 * kRelStride];            //  4,608 B
  half s_rb[4 * 16 * 48];                 //  6,144 B
};                                        // Total = 53,760 B (52.5 KiB)

template <OnecatKvCodec CODEC>
__global__ __launch_bounds__(128, 4) void rel_flash_prefill_d128_sm80_kernel(
    const half* __restrict__ q_in, const half* __restrict__ r_in,
    const half* __restrict__ rel_proj, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output, int32_t num_seqs,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t d_rel, int32_t rel_extent, int32_t block_size,
    int32_t sliding_window, float softmax_scale) {
  constexpr int kBr = RelPrefillD128Smem::kBr;
  constexpr int kBc = RelPrefillD128Smem::kBc;
  constexpr int kStrideD = RelPrefillD128Smem::kStrideD;
  constexpr int kRelStride = RelPrefillD128Smem::kRelStride;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<RelPrefillD128Smem*>(raw_smem);

  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
  if (seq_idx >= num_seqs || qh >= num_q_heads) return;

  const int32_t q_start = __ldg(query_start_loc + seq_idx);
  const int32_t q_end = __ldg(query_start_loc + seq_idx + 1);
  const int32_t q_len = q_end - q_start;
  const int32_t q_row0 = q_tile * kBr;
  if (q_row0 >= q_len) return;
  const int32_t q_rows = min(kBr, q_len - q_row0);

  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  const int32_t kv_base_pos = seq_len - q_len;
  const int32_t kv_end = min(seq_len, kv_base_pos + q_row0 + q_rows);
  const int32_t kv_start =
      (sliding_window > 0 && (kv_base_pos + q_row0 + 1) > sliding_window)
          ? (kv_base_pos + q_row0 + 1 - sliding_window)
          : 0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r0 = warp * 16 + g;
  const int32_t r1 = r0 + 8;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<int64_t>(seq_idx) * max_blocks_per_seq;
  const int32_t blk_shift =
      ((block_size & (block_size - 1)) == 0) ? (__ffs(block_size) - 1) : -1;
  const int32_t blk_mask = block_size - 1;
  const bool use_rel =
      (r_in != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);

  // 1. Load Q[64, 128] once into s_q (8 halves per thread per iter = uint4).
  for (int v = tid; v < kBr * 16; v += 128) {
    const int r = v >> 4;
    const int d8 = (v & 15) << 3;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < q_rows) {
      const int64_t th =
          static_cast<int64_t>(q_start + q_row0 + r) * num_q_heads + qh;
      val = __ldg(reinterpret_cast<const uint4*>(q_in + th * 128LL + d8));
    }
    *reinterpret_cast<uint4*>(&sm.s_q[r * kStrideD + d8]) = val;
  }

  // 2. Load R[64, d_rel] (padded to multiples of 16) once into s_r.
  const int32_t d_rel_pad = use_rel ? (((d_rel + 15) / 16) * 16) : 0;
  if (use_rel) {
    for (int idx = tid; idx < kBr * d_rel_pad; idx += 128) {
      const int r = idx / d_rel_pad;
      const int j = idx - r * d_rel_pad;
      half hv = __float2half(0.0f);
      if (r < q_rows && j < d_rel) {
        const int64_t th =
            static_cast<int64_t>(q_start + q_row0 + r) * num_q_heads + qh;
        hv = __ldg(r_in + th * d_rel + j);
      }
      sm.s_r[r * kRelMaxDRel + j] = hv;
    }
  }
  __syncthreads();

  float o[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f;
    o[db][1] = 0.0f;
    o[db][2] = 0.0f;
    o[db][3] = 0.0f;
  }
  float m0 = kRelNegInf;
  float m1 = kRelNegInf;
  float l0 = 0.0f;
  float l1 = 0.0f;

  const int32_t q_pos0 = kv_base_pos + q_row0 + r0;
  const int32_t q_pos1 = kv_base_pos + q_row0 + r1;

  for (int32_t kv0 = kv_start; kv0 < kv_end; kv0 += kBc) {
    const int32_t cnt = min(kBc, kv_end - kv0);
    const int32_t base_dist = (kv_base_pos + q_row0) - kv0;
    const bool tile_has_rel =
        use_rel && (base_dist - 31 < rel_extent) && (base_dist + 63 >= 0);

    // Optional TensorCore relative bias: R[16, d_rel] x RelProj[48, d_rel]^T -> s_rb[warp][16][48].
    // Uses s_k + s_v (17.4 KiB >= 12.288 KiB) as FP32 scratch when d_rel > 16, keeping
    // only 4 accumulator registers live and total SMEM at 52.5 KiB (3 CTAs/SM).
    if (tile_has_rel) {
      float* rb_f32 = reinterpret_cast<float*>(sm.s_k) + warp * (16 * 48);
      half* w_rb = sm.s_rb + warp * (16 * 48);
      for (int32_t rk = 0; rk < d_rel_pad; rk += 16) {
        for (int idx = tid; idx < 96 * 16; idx += 128) {
          const int j_loc = idx / 96;
          const int u = idx - j_loc * 96;
          const int32_t j = rk + j_loc;
          const int32_t dist = base_dist - 31 + u;
          half rv = __float2half(0.0f);
          if (j < d_rel && dist >= 0 && dist < rel_extent) {
            rv = __ldg(rel_proj + static_cast<int64_t>(j) * rel_extent + dist);
          }
          sm.s_rel[u * kRelStride + j_loc] = rv;
        }
        __syncthreads();

        const uint32_t ra0 = *reinterpret_cast<const uint32_t*>(
            &sm.s_r[r0 * kRelMaxDRel + rk + 2 * t]);
        const uint32_t ra1 = *reinterpret_cast<const uint32_t*>(
            &sm.s_r[r1 * kRelMaxDRel + rk + 2 * t]);
        const uint32_t ra2 = *reinterpret_cast<const uint32_t*>(
            &sm.s_r[r0 * kRelMaxDRel + rk + 2 * t + 8]);
        const uint32_t ra3 = *reinterpret_cast<const uint32_t*>(
            &sm.s_r[r1 * kRelMaxDRel + rk + 2 * t + 8]);
        const bool is_first = (rk == 0);
        const bool is_last = (rk + 16 >= d_rel_pad);
#pragma unroll
        for (int nb = 0; nb < 6; ++nb) {
          const int u0 = nb * 8 + 2 * t;
          const int u_row = warp * 16 + nb * 8 + g;
          const uint32_t rb0 = *reinterpret_cast<const uint32_t*>(
              &sm.s_rel[u_row * kRelStride + 2 * t]);
          const uint32_t rb1 = *reinterpret_cast<const uint32_t*>(
              &sm.s_rel[u_row * kRelStride + 2 * t + 8]);
          float c0 = is_first ? 0.0f : rb_f32[g * 48 + u0];
          float c1 = is_first ? 0.0f : rb_f32[g * 48 + u0 + 1];
          float c2 = is_first ? 0.0f : rb_f32[(g + 8) * 48 + u0];
          float c3 = is_first ? 0.0f : rb_f32[(g + 8) * 48 + u0 + 1];
          mma_m16n8k16_f16(c0, c1, c2, c3, ra0, ra1, ra2, ra3, rb0, rb1);
          if (is_last) {
            w_rb[g * 48 + u0] = __float2half_rn(c0);
            w_rb[g * 48 + u0 + 1] = __float2half_rn(c1);
            w_rb[(g + 8) * 48 + u0] = __float2half_rn(c2);
            w_rb[(g + 8) * 48 + u0 + 1] = __float2half_rn(c3);
          } else {
            rb_f32[g * 48 + u0] = c0;
            rb_f32[g * 48 + u0 + 1] = c1;
            rb_f32[(g + 8) * 48 + u0] = c2;
            rb_f32[(g + 8) * 48 + u0 + 1] = c3;
          }
        }
        __syncthreads();
      }
    }

    // Load K[32, 128] and V[32, 128] into s_k / s_v.
    if constexpr (CODEC == ONECAT_KV_FP16) {
      for (int v = tid; v < kBc * 16; v += 128) {
        const int c = v >> 4;
        const int d8 = (v & 15) << 3;
        uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
        if (c < cnt) {
          const int32_t pos_k = kv0 + c;
          const int32_t lb =
              (blk_shift >= 0) ? (pos_k >> blk_shift) : (pos_k / block_size);
          const int32_t bo = (blk_shift >= 0) ? (pos_k & blk_mask)
                                              : (pos_k - lb * block_size);
          const size_t th_k =
              (static_cast<size_t>(__ldg(bt + lb)) * block_size + bo) *
                  num_kv_heads +
              kvh;
          kv_val = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const half*>(k_cache) + th_k * 128u + d8));
          vv_val = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const half*>(v_cache) + th_k * 128u + d8));
        }
        *reinterpret_cast<uint4*>(&sm.s_k[c * kStrideD + d8]) = kv_val;
        *reinterpret_cast<uint4*>(&sm.s_v[c * kStrideD + d8]) = vv_val;
      }
    } else {
      for (int v = tid; v < kBc * 32; v += 128) {
        const int c = v >> 5;
        const int d4 = (v & 31) << 2;
        half kh[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f),
                      __float2half(0.0f)};
        half vh[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f),
                      __float2half(0.0f)};
        if (c < cnt) {
          const int32_t pos_k = kv0 + c;
          const int32_t lb =
              (blk_shift >= 0) ? (pos_k >> blk_shift) : (pos_k / block_size);
          const int32_t bo = (blk_shift >= 0) ? (pos_k & blk_mask)
                                              : (pos_k - lb * block_size);
          const size_t th_k =
              (static_cast<size_t>(__ldg(bt + lb)) * block_size + bo) *
                  num_kv_heads +
              kvh;
          float f0, f1, f2, f3;
          rel_load_kv_vec4_d128<CODEC>(k_cache, k_scales, th_k, d4 >> 2, f0, f1,
                                       f2, f3);
          kh[0] = __float2half_rn(f0);
          kh[1] = __float2half_rn(f1);
          kh[2] = __float2half_rn(f2);
          kh[3] = __float2half_rn(f3);
          rel_load_kv_vec4_d128<CODEC>(v_cache, v_scales, th_k, d4 >> 2, f0, f1,
                                       f2, f3);
          vh[0] = __float2half_rn(f0);
          vh[1] = __float2half_rn(f1);
          vh[2] = __float2half_rn(f2);
          vh[3] = __float2half_rn(f3);
        }
        *reinterpret_cast<uint2*>(&sm.s_k[c * kStrideD + d4]) =
            *reinterpret_cast<const uint2*>(kh);
        *reinterpret_cast<uint2*>(&sm.s_v[c * kStrideD + d4]) =
            *reinterpret_cast<const uint2*>(vh);
      }
    }
    __syncthreads();

    // Compute S[16, 32] = Q[16, 128] * K[32, 128]^T via mma.m16n8k16.
    float s_acc[4][4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      s_acc[nb][0] = 0.0f;
      s_acc[nb][1] = 0.0f;
      s_acc[nb][2] = 0.0f;
      s_acc[nb][3] = 0.0f;
    }
#pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
          &sm.s_q[r0 * kStrideD + ks + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
          &sm.s_q[r1 * kStrideD + ks + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
          &sm.s_q[r0 * kStrideD + ks + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
          &sm.s_q[r1 * kStrideD + ks + 2 * t + 8]);
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int k_row = nb * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
            &sm.s_k[k_row * kStrideD + ks + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
            &sm.s_k[k_row * kStrideD + ks + 2 * t + 8]);
        mma_m16n8k16_f16(s_acc[nb][0], s_acc[nb][1], s_acc[nb][2], s_acc[nb][3],
                         a0, a1, a2, a3, b0, b1);
      }
    }

    // Scale, add relative bias from s_rb, and apply causal + sliding window mask.
    const half* w_rb = sm.s_rb + warp * (16 * 48);
    float rm0 = kRelNegInf;
    float rm1 = kRelNegInf;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const int32_t kp0 = kv0 + c0;
      const int32_t kp1 = kv0 + c1;

      const bool ok00 = (r0 < q_rows) && (c0 < cnt) && (kp0 <= q_pos0) &&
                        (sliding_window <= 0 || kp0 > q_pos0 - sliding_window);
      const bool ok01 = (r0 < q_rows) && (c1 < cnt) && (kp1 <= q_pos0) &&
                        (sliding_window <= 0 || kp1 > q_pos0 - sliding_window);
      const bool ok10 = (r1 < q_rows) && (c0 < cnt) && (kp0 <= q_pos1) &&
                        (sliding_window <= 0 || kp0 > q_pos1 - sliding_window);
      const bool ok11 = (r1 < q_rows) && (c1 < cnt) && (kp1 <= q_pos1) &&
                        (sliding_window <= 0 || kp1 > q_pos1 - sliding_window);

      float v00 = s_acc[nb][0] * softmax_scale;
      float v01 = s_acc[nb][1] * softmax_scale;
      float v10 = s_acc[nb][2] * softmax_scale;
      float v11 = s_acc[nb][3] * softmax_scale;
      if (tile_has_rel) {
        v00 += __half2float(w_rb[g * 48 + (g - c0 + 31)]);
        v01 += __half2float(w_rb[g * 48 + (g - c1 + 31)]);
        v10 += __half2float(w_rb[(g + 8) * 48 + (g + 8 - c0 + 31)]);
        v11 += __half2float(w_rb[(g + 8) * 48 + (g + 8 - c1 + 31)]);
      }
      s_acc[nb][0] = ok00 ? v00 : kRelNegInf;
      s_acc[nb][1] = ok01 ? v01 : kRelNegInf;
      s_acc[nb][2] = ok10 ? v10 : kRelNegInf;
      s_acc[nb][3] = ok11 ? v11 : kRelNegInf;
      rm0 = fmaxf(rm0, fmaxf(s_acc[nb][0], s_acc[nb][1]));
      rm1 = fmaxf(rm1, fmaxf(s_acc[nb][2], s_acc[nb][3]));
    }

    // Reduce row max across 4 threads in the same row (t = 0..3).
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float m0_new = fmaxf(m0, rm0);
    const float m1_new = fmaxf(m1, rm1);
    const float eo0 = (m0 > kRelNegInf * 0.5f && m0_new > kRelNegInf * 0.5f)
                          ? __expf(m0 - m0_new)
                          : ((m0_new <= kRelNegInf * 0.5f) ? 1.0f : 0.0f);
    const float eo1 = (m1 > kRelNegInf * 0.5f && m1_new > kRelNegInf * 0.5f)
                          ? __expf(m1 - m1_new)
                          : ((m1_new <= kRelNegInf * 0.5f) ? 1.0f : 0.0f);

#pragma unroll
    for (int db = 0; db < 16; ++db) {
      o[db][0] *= eo0;
      o[db][1] *= eo0;
      o[db][2] *= eo1;
      o[db][3] *= eo1;
    }

    float rs0 = 0.0f;
    float rs1 = 0.0f;
    uint32_t p_reg[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nb0 = ks * 2;
      const int nb1 = nb0 + 1;
      const float p00 = (s_acc[nb0][0] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb0][0] - m0_new)
                            : 0.0f;
      const float p01 = (s_acc[nb0][1] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb0][1] - m0_new)
                            : 0.0f;
      const float p10 = (s_acc[nb0][2] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb0][2] - m1_new)
                            : 0.0f;
      const float p11 = (s_acc[nb0][3] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb0][3] - m1_new)
                            : 0.0f;
      const float q00 = (s_acc[nb1][0] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb1][0] - m0_new)
                            : 0.0f;
      const float q01 = (s_acc[nb1][1] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb1][1] - m0_new)
                            : 0.0f;
      const float q10 = (s_acc[nb1][2] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb1][2] - m1_new)
                            : 0.0f;
      const float q11 = (s_acc[nb1][3] > kRelNegInf * 0.5f)
                            ? __expf(s_acc[nb1][3] - m1_new)
                            : 0.0f;
      rs0 += (p00 + p01) + (q00 + q01);
      rs1 += (p10 + p11) + (q10 + q11);
      p_reg[ks][0] = rel_pack_f2h2(p00, p01);
      p_reg[ks][1] = rel_pack_f2h2(p10, p11);
      p_reg[ks][2] = rel_pack_f2h2(q00, q01);
      p_reg[ks][3] = rel_pack_f2h2(q10, q11);
    }

    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
    l0 = l0 * eo0 + rs0;
    l1 = l1 * eo1 + rs1;
    m0 = m0_new;
    m1 = m1_new;

    // P[16, 32] * V[32, 128] -> O[16, 128] via mma.m16n8k16 (warp-uniform!).
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = ks * 16;
      const uint32_t pa0 = p_reg[ks][0];
      const uint32_t pa1 = p_reg[ks][1];
      const uint32_t pa2 = p_reg[ks][2];
      const uint32_t pa3 = p_reg[ks][3];
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        const int d_col = db * 8 + g;
        const half2 bv0 = __halves2half2(
            sm.s_v[(k_off + 2 * t) * kStrideD + d_col],
            sm.s_v[(k_off + 2 * t + 1) * kStrideD + d_col]);
        const half2 bv1 = __halves2half2(
            sm.s_v[(k_off + 2 * t + 8) * kStrideD + d_col],
            sm.s_v[(k_off + 2 * t + 9) * kStrideD + d_col]);
        mma_m16n8k16_f16(o[db][0], o[db][1], o[db][2], o[db][3], pa0, pa1, pa2,
                         pa3, *reinterpret_cast<const uint32_t*>(&bv0),
                         *reinterpret_cast<const uint32_t*>(&bv1));
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize + optional sink + optional sigmoid gate.
  if (r0 < q_rows) {
    const int64_t th0 =
        static_cast<int64_t>(q_start + q_row0 + r0) * num_q_heads + qh;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float lse0 = (l0 > 0.0f) ? (m0 + logf(l0)) : -INFINITY;
    const float sk0 =
        (sinks != nullptr)
            ? rel_sigmoid_f32(lse0 - __half2float(__ldg(sinks + th0)))
            : 1.0f;
    const float sc0 = inv_l0 * sk0;
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      const int c0 = db * 8 + 2 * t;
      const int c1 = c0 + 1;
      float y0 = o[db][0] * sc0;
      float y1 = o[db][1] * sc0;
      if (gate != nullptr) {
        y0 *= rel_sigmoid_f32(__half2float(__ldg(gate + th0 * 128LL + c0)));
        y1 *= rel_sigmoid_f32(__half2float(__ldg(gate + th0 * 128LL + c1)));
      }
      output[th0 * 128LL + c0] = __float2half_rn(y0);
      output[th0 * 128LL + c1] = __float2half_rn(y1);
    }
  }
  if (r1 < q_rows) {
    const int64_t th1 =
        static_cast<int64_t>(q_start + q_row0 + r1) * num_q_heads + qh;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const float lse1 = (l1 > 0.0f) ? (m1 + logf(l1)) : -INFINITY;
    const float sk1 =
        (sinks != nullptr)
            ? rel_sigmoid_f32(lse1 - __half2float(__ldg(sinks + th1)))
            : 1.0f;
    const float sc1 = inv_l1 * sk1;
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      const int c0 = db * 8 + 2 * t;
      const int c1 = c0 + 1;
      float y0 = o[db][2] * sc1;
      float y1 = o[db][3] * sc1;
      if (gate != nullptr) {
        y0 *= rel_sigmoid_f32(__half2float(__ldg(gate + th1 * 128LL + c0)));
        y1 *= rel_sigmoid_f32(__half2float(__ldg(gate + th1 * 128LL + c1)));
      }
      output[th1 * 128LL + c0] = __float2half_rn(y0);
      output[th1 * 128LL + c1] = __float2half_rn(y1);
    }
  }
}

template <OnecatKvCodec CODEC>
inline OnecatStatus launch_rel_prefill_d128_codec(
    const OnecatRelPagedAttnDesc* desc, cudaStream_t cu_stream) {
  static std::atomic<bool> s_smem_ok{false};
  constexpr size_t kSmemBytes = sizeof(RelPrefillD128Smem);
  if (!s_smem_ok.load(std::memory_order_relaxed)) {
    cudaError_t err = cudaFuncSetAttribute(
        rel_flash_prefill_d128_sm80_kernel<CODEC>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
    if (err != cudaSuccess) {
      return onecat::detail::check_cuda(err, "rel_flash_prefill_smem");
    }
    s_smem_ok.store(true, std::memory_order_relaxed);
  }
  const int32_t q_tiles = ceil_div(desc->max_q_len, RelPrefillD128Smem::kBr);
  const dim3 grid(static_cast<unsigned>(desc->num_q_heads),
                  static_cast<unsigned>(q_tiles),
                  static_cast<unsigned>(desc->num_seqs));
  rel_flash_prefill_d128_sm80_kernel<CODEC>
      <<<grid, 128, kSmemBytes, cu_stream>>>(
          static_cast<const half*>(desc->q), static_cast<const half*>(desc->r),
          static_cast<const half*>(desc->rel_logits_proj), desc->k_cache,
          desc->v_cache, desc->k_scales, desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(desc->gate),
          static_cast<const half*>(desc->sinks),
          static_cast<half*>(desc->output), desc->num_seqs,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->d_rel, desc->rel_extent, desc->block_size, desc->sliding_window,
          desc->softmax_scale);
  return check_kernel_launch("rel_flash_prefill_d128_sm80_kernel");
}

template <OnecatKvCodec CODEC>
inline OnecatStatus launch_rel_decode_d128_codec(
    const OnecatRelPagedAttnDesc* desc, cudaStream_t cu_stream) {
  const int32_t total_th = desc->num_tokens * desc->num_q_heads;
  const int32_t kv_group = desc->num_q_heads / desc->num_kv_heads;
  const bool bs_pow2 =
      (desc->block_size > 0) && ((desc->block_size & (desc->block_size - 1)) == 0);
  const bool use_tc_fp16 =
      (CODEC == ONECAT_KV_FP16) && bs_pow2 &&
      (kv_group >= 1 && kv_group <= RelDecodeTcD128Smem::kMaxG) &&
      ((reinterpret_cast<uintptr_t>(desc->q) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) == 0u);

  int32_t num_splits = 1;
  if (desc->workspace != nullptr && desc->workspace_bytes > 512u) {
    const int32_t eff_kv =
        (desc->sliding_window > 0)
            ? std::min<int32_t>(desc->max_kv_len, desc->sliding_window)
            : desc->max_kv_len;
    if (eff_kv > 128) {
      const int32_t base_ctas =
          std::max<int32_t>(1, desc->num_tokens * desc->num_kv_heads);
      const int32_t max_sp_by_kv = std::max<int32_t>(1, (eff_kv + 63) / 64);
      const int32_t want = use_tc_fp16
                               ? std::min<int32_t>(
                                     32, std::max<int32_t>(
                                             1, std::min<int32_t>(
                                                    max_sp_by_kv,
                                                    (324 + base_ctas - 1) /
                                                        base_ctas)))
                               : std::min<int32_t>(
                                     32, std::max<int32_t>(1, max_sp_by_kv));
      const size_t per_split_bytes =
          static_cast<size_t>(total_th) * (128u + 1u) * sizeof(float);
      const int32_t max_fit =
          (per_split_bytes > 0)
              ? static_cast<int32_t>((desc->workspace_bytes - 512u) /
                                     per_split_bytes)
              : 1;
      num_splits = std::max<int32_t>(1, std::min<int32_t>(want, max_fit));
    }
  }

  float* o_part = nullptr;
  float* lse_part = nullptr;
  if (num_splits > 1) {
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    const size_t o_bytes =
        ((static_cast<size_t>(total_th) * num_splits * 128u * sizeof(float) +
          255u) &
         ~static_cast<size_t>(255u));
    o_part = reinterpret_cast<float*>(ws);
    lse_part = reinterpret_cast<float*>(ws + o_bytes);
  }

  OnecatStatus st = ONECAT_OK;
  if constexpr (CODEC == ONECAT_KV_FP16) {
    if (use_tc_fp16) {
      const dim3 grid(
          static_cast<unsigned>(desc->num_tokens * desc->num_kv_heads),
          static_cast<unsigned>(num_splits));
      rel_paged_decode_tc_d128_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q),
          static_cast<const half*>(desc->r),
          static_cast<const half*>(desc->rel_logits_proj),
          static_cast<const half*>(desc->k_cache),
          static_cast<const half*>(desc->v_cache), desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(desc->gate),
          static_cast<const half*>(desc->sinks),
          static_cast<half*>(desc->output), o_part, lse_part, desc->num_seqs,
          desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->d_rel, desc->rel_extent, desc->block_size,
          desc->sliding_window, desc->softmax_scale, num_splits);
      st = check_kernel_launch("rel_paged_decode_tc_d128_sm80_kernel");
    }
  }
  if (!use_tc_fp16) {
    auto launch_g = [&](auto g_tag) {
      constexpr int G = decltype(g_tag)::value;
      const unsigned gx = static_cast<unsigned>(
          (G > 1) ? (desc->num_tokens * desc->num_kv_heads) : total_th);
      const dim3 grid(gx, static_cast<unsigned>(num_splits));
      rel_paged_decode_splitk_d128_sm80_kernel<CODEC, G>
          <<<grid, 128, 0, cu_stream>>>(
              static_cast<const half*>(desc->q),
              static_cast<const half*>(desc->r),
              static_cast<const half*>(desc->rel_logits_proj), desc->k_cache,
              desc->v_cache, desc->k_scales, desc->v_scales, desc->block_table,
              desc->seq_lens, desc->query_start_loc,
              static_cast<const half*>(desc->gate),
              static_cast<const half*>(desc->sinks),
              static_cast<half*>(desc->output), o_part, lse_part,
              desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
              desc->num_q_heads, desc->num_kv_heads, desc->d_rel,
              desc->rel_extent, desc->block_size, desc->sliding_window,
              desc->softmax_scale, num_splits);
      return check_kernel_launch("rel_paged_decode_splitk_d128_sm80_kernel");
    };
    if (kv_group == 2) {
      st = launch_g(std::integral_constant<int, 2>{});
    } else if (kv_group == 3) {
      st = launch_g(std::integral_constant<int, 3>{});
    } else if (kv_group == 4) {
      st = launch_g(std::integral_constant<int, 4>{});
    } else {
      st = launch_g(std::integral_constant<int, 1>{});
    }
  }
  if (st != ONECAT_OK) return st;

  if (num_splits > 1) {
    rel_paged_combine_d128_sm80_kernel<<<static_cast<unsigned>(total_th), 32,
                                         0, cu_stream>>>(
        o_part, lse_part, static_cast<const half*>(desc->gate),
        static_cast<const half*>(desc->sinks), static_cast<half*>(desc->output),
        total_th, num_splits);
    return check_kernel_launch("rel_paged_combine_d128_sm80_kernel");
  }
  return ONECAT_OK;
}

inline bool try_launch_rel_paged_attn_d128_sm80(
    const OnecatRelPagedAttnDesc* desc, cudaStream_t cu_stream,
    OnecatStatus* out_status) {
  if (desc->head_dim != 128 || desc->d_rel < 0 || desc->d_rel > kRelMaxDRel ||
      desc->num_q_heads <= 0 || desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % desc->num_kv_heads) != 0) {
    return false;
  }
  const bool supported_codec =
      (desc->kv_codec == ONECAT_KV_FP16 ||
       desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
       desc->kv_codec == ONECAT_KV_FP8_E4M3);
  if (!supported_codec) return false;

  const bool use_prefill =
      (desc->max_q_len >= 16 && desc->num_seqs <= 65535 &&
       ceil_div(desc->max_q_len, RelPrefillD128Smem::kBr) <= 65535);
  if (use_prefill) {
    switch (desc->kv_codec) {
      case ONECAT_KV_FP16:
        *out_status = launch_rel_prefill_d128_codec<ONECAT_KV_FP16>(desc, cu_stream);
        return true;
      case ONECAT_KV_INT8_PER_TOKEN_HEAD:
        *out_status =
            launch_rel_prefill_d128_codec<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
                desc, cu_stream);
        return true;
      case ONECAT_KV_FP8_E4M3:
        *out_status =
            launch_rel_prefill_d128_codec<ONECAT_KV_FP8_E4M3>(desc, cu_stream);
        return true;
      default:
        return false;
    }
  }
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      *out_status = launch_rel_decode_d128_codec<ONECAT_KV_FP16>(desc, cu_stream);
      return true;
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      *out_status = launch_rel_decode_d128_codec<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, cu_stream);
      return true;
    case ONECAT_KV_FP8_E4M3:
      *out_status =
          launch_rel_decode_d128_codec<ONECAT_KV_FP8_E4M3>(desc, cu_stream);
      return true;
    default:
      return false;
  }
}

}  // namespace onecat::sm80::rel_attn_detail

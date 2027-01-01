// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 Paged Attention (Split-K GQA Decode,
// FlashAttention-2 m16n8k16 Prefill, Gated Attention & DCP Paged LSE).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_attention.h"
#include "onecat/ops_spec_decode.h"

#include "kernels/attention/k8v4_codec.cuh"
#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::attn_detail {
OnecatStatus launch_flash_prefill_fa2_sm80(const OnecatPagedAttnDesc* desc,
                                           const void* gate,
                                           cudaStream_t cu_stream);
OnecatStatus launch_gqa_paged_decode_fp16_sm80(const OnecatPagedAttnDesc* desc,
                                               const void* gate,
                                               cudaStream_t cu_stream);
}  // namespace onecat::sm80::attn_detail

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm80::mma_m16n8k16_f16;

constexpr int kMaxSplits = 64;
constexpr float kNegInf = -1e30f;

static __device__ __forceinline__ float load_kv_elem(
    const void* cache, const void* scales, size_t token_head_idx, int d,
    int head_dim, OnecatKvCodec codec, bool is_v = false) {
  if (codec == ONECAT_KV_K8V4) {
    // K: __half group-64 scales; V: uint8_t group-16 scales (never float*).
    return is_v ? onecat::k8v4::k8v4_load_v_f32(
                      cache, scales, static_cast<int64_t>(token_head_idx), d,
                      head_dim)
                : onecat::k8v4::k8v4_load_k_f32(
                      cache, scales, static_cast<int64_t>(token_head_idx), d,
                      head_dim);
  }
  const size_t elem_idx = token_head_idx * head_dim + d;
  if (codec == ONECAT_KV_FP16) {
    return __half2float(__ldg(static_cast<const half*>(cache) + elem_idx));
  }
  const float* fscales = static_cast<const float*>(scales);  // legacy only
  const float sc = (fscales != nullptr) ? __ldg(fscales + token_head_idx) : 1.0f;
  if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return static_cast<float>(
               __ldg(static_cast<const int8_t*>(cache) + elem_idx)) *
           sc;
  }
  if (codec == ONECAT_KV_FP8_E4M3) {
    return fp8_e4m3fn_to_f32(
               __ldg(static_cast<const uint8_t*>(cache) + elem_idx)) *
           sc;
  }
  const uint8_t byte =
      __ldg(static_cast<const uint8_t*>(cache) + (elem_idx >> 1));
  const uint32_t nib = (elem_idx & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
  return static_cast<float>(static_cast<int>(nib) - 8) * sc;
}

static __device__ __forceinline__ int32_t sm80_active_splits(int32_t kv_len,
                                                             int32_t max_sp) {
  if (kv_len <= 0) return 0;
  if (kv_len <= 128 || max_sp <= 1) return 1;
  int32_t want = (kv_len + 63) / 64;
  return (want < max_sp) ? want : max_sp;
}

// ============================================================================
// 1. High-Bandwidth Split-K Decode Kernel (Template on HEAD_DIM = 64/128/256)
// ============================================================================

template <int HEAD_DIM>
__global__ __launch_bounds__(128, 4) void paged_attn_decode_sm80_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, float softmax_scale,
    OnecatKvCodec codec, bool is_causal, int32_t max_splits) {
  constexpr int kWarps = 4;
  constexpr int kVec = HEAD_DIM / 32;
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_o[kWarps][HEAD_DIM];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || qh >= num_q_heads) return;

  const int32_t seq_idx = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq_idx];
  const int32_t q_end = query_start_loc[seq_idx + 1];
  const int32_t q_len = q_end - q_start;
  const int32_t q_off = tok - q_start;
  const int32_t seq_len = seq_lens[seq_idx];
  const int32_t kv_end = is_causal ? (seq_len - q_len + q_off + 1) : seq_len;
  const int32_t kv_start =
      (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window)
                                                      : 0;
  const int32_t kv_span = max(0, kv_end - kv_start);
  const int32_t live_splits = sm80_active_splits(kv_span, max_splits);

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

  if (kv_span == 0) {
    if (sp == 0 && warp == 0) {
      const size_t out_base =
          (static_cast<size_t>(tok) * num_q_heads + qh) * HEAD_DIM;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        output[out_base + lane + i * 32] = __float2half(0.0f);
      }
      if (max_splits > 1) {
        part_lse[(static_cast<size_t>(tok) * num_q_heads + qh) * max_splits] =
            kNegInf;
      }
    }
    return;
  }
  if (sp >= live_splits) {
    if (max_splits > 1 && threadIdx.x == 0) {
      part_lse[(static_cast<size_t>(tok) * num_q_heads + qh) * max_splits + sp] =
          kNegInf;
    }
    return;
  }

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const half* q_ptr =
      q + (static_cast<size_t>(tok) * num_q_heads + qh) * HEAD_DIM;

  float q_reg[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    q_reg[i] = __half2float(__ldg(q_ptr + lane + i * 32)) * softmax_scale;
  }

  const int32_t per_sp = (kv_span + live_splits - 1) / live_splits;
  const int32_t t_beg = kv_start + sp * per_sp;
  const int32_t t_end = min(kv_end, t_beg + per_sp);

  float m_i = kNegInf;
  float l_i = 0.0f;
  float o_reg[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) o_reg[i] = 0.0f;

  for (int32_t pos = t_beg + warp; pos < t_end; pos += kWarps) {
    const int32_t blk = bt[pos / block_size];
    const int32_t boff = pos % block_size;
    const size_t th_idx =
        (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;

    float dot = 0.0f;
    if (codec == ONECAT_KV_FP16) {
      const half* kp = static_cast<const half*>(k_cache) + th_idx * HEAD_DIM;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        dot = fmaf(q_reg[i], __half2float(__ldg(kp + lane + i * 32)), dot);
      }
    } else if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const int8_t* kp =
          static_cast<const int8_t*>(k_cache) + th_idx * HEAD_DIM;
      const float ks = __ldg(static_cast<const float*>(k_scales) + th_idx);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        dot = fmaf(q_reg[i], static_cast<float>(__ldg(kp + lane + i * 32)) * ks,
                   dot);
      }
    } else if (codec == ONECAT_KV_FP8_E4M3) {
      const uint8_t* kp =
          static_cast<const uint8_t*>(k_cache) + th_idx * HEAD_DIM;
      const float ks = (k_scales != nullptr) ? __ldg(static_cast<const float*>(k_scales) + th_idx) : 1.0f;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        dot = fmaf(q_reg[i], fp8_e4m3fn_to_f32(__ldg(kp + lane + i * 32)) * ks,
                   dot);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        dot = fmaf(q_reg[i],
                   load_kv_elem(k_cache, k_scales, th_idx, lane + i * 32,
                                HEAD_DIM, codec),
                   dot);
      }
    }
    const float score = warp_reduce_sum(dot);
    const float m_new = fmaxf(m_i, score);
    const float exp_old = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_i = l_i * exp_old + p;
    m_i = m_new;

    if (codec == ONECAT_KV_FP16) {
      const half* vp = static_cast<const half*>(v_cache) + th_idx * HEAD_DIM;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        o_reg[i] = fmaf(p, __half2float(__ldg(vp + lane + i * 32)),
                        o_reg[i] * exp_old);
      }
    } else if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const int8_t* vp =
          static_cast<const int8_t*>(v_cache) + th_idx * HEAD_DIM;
      const float vs = __ldg(static_cast<const float*>(v_scales) + th_idx);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        o_reg[i] =
            fmaf(p, static_cast<float>(__ldg(vp + lane + i * 32)) * vs,
                 o_reg[i] * exp_old);
      }
    } else if (codec == ONECAT_KV_FP8_E4M3) {
      const uint8_t* vp =
          static_cast<const uint8_t*>(v_cache) + th_idx * HEAD_DIM;
      const float vs = (v_scales != nullptr) ? __ldg(static_cast<const float*>(v_scales) + th_idx) : 1.0f;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        o_reg[i] =
            fmaf(p, fp8_e4m3fn_to_f32(__ldg(vp + lane + i * 32)) * vs,
                 o_reg[i] * exp_old);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        o_reg[i] = fmaf(p,
                        load_kv_elem(v_cache, v_scales, th_idx, lane + i * 32,
                                     HEAD_DIM, codec, true),
                        o_reg[i] * exp_old);
      }
    }
  }

  if (lane == 0) {
    s_m[warp] = m_i;
    s_l[warp] = l_i;
  }
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    s_o[warp][lane + i * 32] = o_reg[i];
  }
  __syncthreads();

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  const size_t q_head_idx = static_cast<size_t>(tok) * num_q_heads + qh;
  if (warp == 0) {
    float mg = kNegInf;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) mg = fmaxf(mg, s_m[w]);
    float lg = 0.0f;
    float wg[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      wg[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - mg) : 0.0f;
      lg += s_l[w] * wg[w];
    }
    const float inv_lg = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    if (max_splits == 1) {
      half* out_ptr = output + q_head_idx * HEAD_DIM;
      const half* g_ptr =
          (gate != nullptr) ? (gate + q_head_idx * HEAD_DIM) : nullptr;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const int d = lane + i * 32;
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) acc = fmaf(s_o[w][d], wg[w], acc);
        float val = acc * inv_lg;
        out_ptr[d] = (g_ptr != nullptr)
                         ? paged_attn_apply_gate_f32(val, __ldg(g_ptr + d))
                         : __float2half(val);
      }
    } else {
      const size_t slot = q_head_idx * max_splits + sp;
      if (lane == 0) {
        part_lse[slot] = (lg > 0.0f) ? (mg + __logf(lg)) : kNegInf;
      }
      float* po = part_o + slot * HEAD_DIM;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const int d = lane + i * 32;
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) acc = fmaf(s_o[w][d], wg[w], acc);
        po[d] = acc * inv_lg;
      }
    }
  }
  (void)inv_l;
}

__global__ __launch_bounds__(256, 4) void paged_attn_splitk_combine_sm80_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_lse,
    const half* __restrict__ gate, half* __restrict__ output, int32_t num_rows,
    int32_t head_dim, int32_t max_splits) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;

  const float* lse_row = part_lse + static_cast<size_t>(row) * max_splits;
  float m_max = kNegInf;
  for (int s = 0; s < max_splits; ++s) {
    m_max = fmaxf(m_max, lse_row[s]);
  }
  if (m_max <= kNegInf * 0.5f) {
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += 256) {
      output[static_cast<size_t>(row) * head_dim + d] = __float2half(0.0f);
    }
    return;
  }
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += 256) {
    float denom = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < max_splits; ++s) {
      const float lse = lse_row[s];
      if (lse > kNegInf * 0.5f) {
        const float w = __expf(lse - m_max);
        denom += w;
        acc = fmaf(
            w,
            part_o[(static_cast<size_t>(row) * max_splits + s) * head_dim + d],
            acc);
      }
    }
    const float val = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const size_t idx = static_cast<size_t>(row) * head_dim + d;
    output[idx] = (gate != nullptr)
                      ? paged_attn_apply_gate_f32(val, __ldg(gate + idx))
                      : __float2half(val);
  }
}

// ============================================================================
// 1b. Native SM80 8-Warp Register-O FlashAttention-2 Prefill for HEAD_DIM = 512
//     (Gemma-4 Global Attention: kBr=32, kBc=32, 8 warps = 2 Q-groups x 4 D-slices,
//      ZERO s_o SMEM (o[16][4] in registers), cp.async K/V prefetch overlap,
//      115.5 KiB dynamic SMEM, regs <= 128, lmem == 0B)
// ============================================================================
struct __align__(16) Fa2D512Smem {
  static constexpr int kBr = 32;
  static constexpr int kBc = 32;
  static constexpr int kDim = 512;
  static constexpr int kStride = kDim + 8;  // 520 halves = 1040B (16B aligned, bank-free)
  static constexpr int kPartStride = 36;    // 32 + 4 floats -> 0 bank conflicts
  half s_q[kBr * kStride];                  // 33,280 B
  half s_k[kBc * kStride];                  // 33,280 B
  half s_v[kBc * kStride];                  // 33,280 B
  float s_part[2 * 4 * 16 * kPartStride];   // 18,432 B
};                                          // Total = 118,272 B (115.5 KiB <= 164 KiB)

__global__ __launch_bounds__(256, 2) void flash_prefill_d512_sm80_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t sliding_window, float softmax_scale, OnecatKvCodec codec,
    bool is_causal) {
  constexpr int kDim = Fa2D512Smem::kDim;
  constexpr int kBr = Fa2D512Smem::kBr;
  constexpr int kBc = Fa2D512Smem::kBc;
  constexpr int kStride = Fa2D512Smem::kStride;
  constexpr int kPartStride = Fa2D512Smem::kPartStride;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<Fa2D512Smem*>(raw_smem);

  const int32_t raw_qt = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile =
      is_causal ? (static_cast<int32_t>(gridDim.x) - 1 - raw_qt) : raw_qt;
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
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
  const int32_t max_kv_end =
      is_causal ? min(seq_len, kv_base_pos + q_row0 + q_rows) : seq_len;
  const int32_t min_kv_start =
      (sliding_window > 0 && (kv_base_pos + q_row0 + 1) > sliding_window)
          ? (kv_base_pos + q_row0 + 1 - sliding_window)
          : 0;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const int32_t blk_shift =
      ((block_size & (block_size - 1)) == 0) ? (__ffs(block_size) - 1) : -1;
  const int32_t blk_mask = block_size - 1;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;   // 0..7
  const int32_t qg = warp >> 2;    // 0..1 (16 Q rows per Q-group)
  const int32_t ds = warp & 3;     // 0..3 (128 dims per D-slice)
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;     // 0..7
  const int32_t t = lane & 3;      // 0..3
  const int32_t r0 = qg * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t d_slice0 = ds * 128;

  // Load Q [32, 512] via cp.async.cg.16B (2048 uint4s / 256 threads = 8/thread).
#pragma unroll
  for (int v = tid; v < kBr * (kDim / 8); v += 256) {
    const int r = v >> 6;
    const int d8 = (v & 63) << 3;
    const bool ok = (r < q_rows);
    const half* gptr =
        ok ? (q + (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads +
                   qh) *
                      kDim +
              d8)
           : q;
    onecat::sm80::cp_async16_cg_zfill(&sm.s_q[r * kStride + d8], gptr, ok);
  }
  onecat::sm80::cp_async_commit();

  auto issue_kv_tile = [&](int32_t kv0, int32_t kv_cnt, half* dst,
                           const void* cache, const void* scales,
                           bool is_v = false) {
    if (codec == ONECAT_KV_FP16) {
      const half* ch = static_cast<const half*>(cache);
#pragma unroll
      for (int v = tid; v < kBc * (kDim / 8); v += 256) {
        const int c = v >> 6;
        const int d8 = (v & 63) << 3;
        const bool ok = (c < kv_cnt);
        const half* gptr = ch;
        if (ok) {
          const int32_t pos = kv0 + c;
          const int32_t blk =
              __ldg(bt + ((blk_shift >= 0) ? (pos >> blk_shift) : (pos / block_size)));
          const int32_t boff =
              (blk_shift >= 0) ? (pos & blk_mask) : (pos % block_size);
          const size_t th_idx =
              (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;
          gptr = ch + th_idx * kDim + d8;
        }
        onecat::sm80::cp_async16_cg_zfill(&dst[c * kStride + d8], gptr, ok);
      }
      onecat::sm80::cp_async_commit();
    } else {
      for (int i = tid; i < kBc * kDim; i += 256) {
        const int c = i >> 9;
        const int d = i & 511;
        half hv = __float2half(0.0f);
        if (c < kv_cnt) {
          const int32_t pos = kv0 + c;
          const int32_t blk =
              __ldg(bt + ((blk_shift >= 0) ? (pos >> blk_shift) : (pos / block_size)));
          const int32_t boff =
              (blk_shift >= 0) ? (pos & blk_mask) : (pos % block_size);
          const size_t th_idx =
              (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;
          hv = __float2half(
              load_kv_elem(cache, scales, th_idx, d, kDim, codec, is_v));
        }
        dst[c * kStride + d] = hv;
      }
    }
  };

  float o[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f;
    o[db][1] = 0.0f;
    o[db][2] = 0.0f;
    o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;

  // Prime first K tile alongside Q.
  if (min_kv_start < max_kv_end) {
    issue_kv_tile(min_kv_start, min(kBc, max_kv_end - min_kv_start), sm.s_k,
                  k_cache, k_scales);
  }
  onecat::sm80::cp_async_wait<0>();
  __syncthreads();

  const int32_t q_abs0 = kv_base_pos + q_row0 + r0;
  const int32_t q_abs1 = kv_base_pos + q_row0 + r1;

  for (int32_t kv0 = min_kv_start; kv0 < max_kv_end; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, max_kv_end - kv0);
    const bool has_nxt = (kv0 + kBc < max_kv_end);

    // Prefetch V[kv0] into s_v asynchronously while computing Q x K^T!
    issue_kv_tile(kv0, kv_cnt, sm.s_v, v_cache, v_scales, true);

    // 1. Split-D Q[16, 128] x K[32, 128]^T -> s_part[qg][ds][16][32]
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
      const int dk = d_slice0 + ks;
      const uint32_t a0 =
          *reinterpret_cast<const uint32_t*>(&sm.s_q[r0 * kStride + dk + 2 * t]);
      const uint32_t a1 =
          *reinterpret_cast<const uint32_t*>(&sm.s_q[r1 * kStride + dk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
          &sm.s_q[r0 * kStride + dk + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
          &sm.s_q[r1 * kStride + dk + 2 * t + 8]);
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int kr = nb * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
            &sm.s_k[kr * kStride + dk + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
            &sm.s_k[kr * kStride + dk + 2 * t + 8]);
        mma_m16n8k16_f16(s_acc[nb][0], s_acc[nb][1], s_acc[nb][2], s_acc[nb][3],
                         a0, a1, a2, a3, b0, b1);
      }
    }

    float* my_part = sm.s_part + (qg * 4 + ds) * (16 * kPartStride);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      my_part[g * kPartStride + c0] = s_acc[nb][0];
      my_part[g * kPartStride + c0 + 1] = s_acc[nb][1];
      my_part[(g + 8) * kPartStride + c0] = s_acc[nb][2];
      my_part[(g + 8) * kPartStride + c0 + 1] = s_acc[nb][3];
    }
    // Wait for V prefetch AND s_part writes before softmax + P x V!
    if (codec == ONECAT_KV_FP16) onecat::sm80::cp_async_wait<0>();
    __syncthreads();

    // Prefetch next K tile asynchronously while computing softmax + P x V!
    if (has_nxt && codec == ONECAT_KV_FP16) {
      issue_kv_tile(kv0 + kBc, min(kBc, max_kv_end - (kv0 + kBc)), sm.s_k,
                    k_cache, k_scales);
    }

    // 2. Reduce 4 D-slices + warp-parallel online softmax across all 8 warps.
    const float* p0 = sm.s_part + (qg * 4 + 0) * (16 * kPartStride);
    const float* p1 = sm.s_part + (qg * 4 + 1) * (16 * kPartStride);
    const float* p2 = sm.s_part + (qg * 4 + 2) * (16 * kPartStride);
    const float* p3 = sm.s_part + (qg * 4 + 3) * (16 * kPartStride);
    float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const int32_t kp0 = kv0 + c0;
      const int32_t kp1 = kv0 + c1;
      const bool ok00 = (r0 < q_rows) && (c0 < kv_cnt) &&
                        (!is_causal || kp0 <= q_abs0) &&
                        (sliding_window <= 0 || kp0 > q_abs0 - sliding_window);
      const bool ok01 = (r0 < q_rows) && (c1 < kv_cnt) &&
                        (!is_causal || kp1 <= q_abs0) &&
                        (sliding_window <= 0 || kp1 > q_abs0 - sliding_window);
      const bool ok10 = (r1 < q_rows) && (c0 < kv_cnt) &&
                        (!is_causal || kp0 <= q_abs1) &&
                        (sliding_window <= 0 || kp0 > q_abs1 - sliding_window);
      const bool ok11 = (r1 < q_rows) && (c1 < kv_cnt) &&
                        (!is_causal || kp1 <= q_abs1) &&
                        (sliding_window <= 0 || kp1 > q_abs1 - sliding_window);

      const int i00 = g * kPartStride + c0;
      const int i01 = i00 + 1;
      const int i10 = (g + 8) * kPartStride + c0;
      const int i11 = i10 + 1;
      s_acc[nb][0] = ok00 ? ((p0[i00] + p1[i00]) + (p2[i00] + p3[i00])) * softmax_scale
                          : kNegInf;
      s_acc[nb][1] = ok01 ? ((p0[i01] + p1[i01]) + (p2[i01] + p3[i01])) * softmax_scale
                          : kNegInf;
      s_acc[nb][2] = ok10 ? ((p0[i10] + p1[i10]) + (p2[i10] + p3[i10])) * softmax_scale
                          : kNegInf;
      s_acc[nb][3] = ok11 ? ((p0[i11] + p1[i11]) + (p2[i11] + p3[i11])) * softmax_scale
                          : kNegInf;
      rm0 = fmaxf(rm0, fmaxf(s_acc[nb][0], s_acc[nb][1]));
      rm1 = fmaxf(rm1, fmaxf(s_acc[nb][2], s_acc[nb][3]));
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float m0_new = fmaxf(m0, rm0);
    const float m1_new = fmaxf(m1, rm1);
    const float eo0 = (m0 > kNegInf * 0.5f && m0_new > kNegInf * 0.5f)
                          ? __expf(m0 - m0_new)
                          : ((m0_new <= kNegInf * 0.5f) ? 1.0f : 0.0f);
    const float eo1 = (m1 > kNegInf * 0.5f && m1_new > kNegInf * 0.5f)
                          ? __expf(m1 - m1_new)
                          : ((m1_new <= kNegInf * 0.5f) ? 1.0f : 0.0f);
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      o[db][0] *= eo0;
      o[db][1] *= eo0;
      o[db][2] *= eo1;
      o[db][3] *= eo1;
    }

    float rs0 = 0.0f, rs1 = 0.0f;
    uint32_t p_reg[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nb0 = ks * 2;
      const int nb1 = nb0 + 1;
      const float e00 = (s_acc[nb0][0] > kNegInf * 0.5f) ? __expf(s_acc[nb0][0] - m0_new) : 0.0f;
      const float e01 = (s_acc[nb0][1] > kNegInf * 0.5f) ? __expf(s_acc[nb0][1] - m0_new) : 0.0f;
      const float e10 = (s_acc[nb0][2] > kNegInf * 0.5f) ? __expf(s_acc[nb0][2] - m1_new) : 0.0f;
      const float e11 = (s_acc[nb0][3] > kNegInf * 0.5f) ? __expf(s_acc[nb0][3] - m1_new) : 0.0f;
      const float f00 = (s_acc[nb1][0] > kNegInf * 0.5f) ? __expf(s_acc[nb1][0] - m0_new) : 0.0f;
      const float f01 = (s_acc[nb1][1] > kNegInf * 0.5f) ? __expf(s_acc[nb1][1] - m0_new) : 0.0f;
      const float f10 = (s_acc[nb1][2] > kNegInf * 0.5f) ? __expf(s_acc[nb1][2] - m1_new) : 0.0f;
      const float f11 = (s_acc[nb1][3] > kNegInf * 0.5f) ? __expf(s_acc[nb1][3] - m1_new) : 0.0f;
      rs0 += (e00 + e01) + (f00 + f01);
      rs1 += (e10 + e11) + (f10 + f11);
      const half2 h0 = __floats2half2_rn(e00, e01);
      const half2 h1 = __floats2half2_rn(e10, e11);
      const half2 h2 = __floats2half2_rn(f00, f01);
      const half2 h3 = __floats2half2_rn(f10, f11);
      p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
    l0 = l0 * eo0 + rs0;
    l1 = l1 * eo1 + rs1;
    m0 = m0_new;
    m1 = m1_new;

    // 3. P[16, 32] x V[32, 128_slice] -> register O[16, 128_slice] (ALL 8 warps active!)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = ks * 16;
      const uint32_t pa0 = p_reg[ks][0];
      const uint32_t pa1 = p_reg[ks][1];
      const uint32_t pa2 = p_reg[ks][2];
      const uint32_t pa3 = p_reg[ks][3];
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        const int d_col = d_slice0 + db * 8 + g;
        const half2 bv0 = __halves2half2(
            sm.s_v[(k_off + 2 * t) * kStride + d_col],
            sm.s_v[(k_off + 2 * t + 1) * kStride + d_col]);
        const half2 bv1 = __halves2half2(
            sm.s_v[(k_off + 2 * t + 8) * kStride + d_col],
            sm.s_v[(k_off + 2 * t + 9) * kStride + d_col]);
        mma_m16n8k16_f16(o[db][0], o[db][1], o[db][2], o[db][3], pa0, pa1, pa2,
                         pa3, *reinterpret_cast<const uint32_t*>(&bv0),
                         *reinterpret_cast<const uint32_t*>(&bv1));
      }
    }

    if (has_nxt) {
      if (codec == ONECAT_KV_FP16) {
        onecat::sm80::cp_async_wait<0>();
      } else {
        __syncthreads();
        issue_kv_tile(kv0 + kBc, min(kBc, max_kv_end - (kv0 + kBc)), sm.s_k,
                      k_cache, k_scales);
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize + optional sigmoid gate directly from register O!
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (r0 < q_rows) {
    const size_t base0 =
        (static_cast<size_t>(q_start + q_row0 + r0) * num_q_heads + qh) * kDim +
        d_slice0;
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      const int c0 = db * 8 + 2 * t;
      const float v0 = o[db][0] * inv_l0;
      const float v1 = o[db][1] * inv_l0;
      if (gate != nullptr) {
        output[base0 + c0] =
            paged_attn_apply_gate_f32(v0, __ldg(gate + base0 + c0));
        output[base0 + c0 + 1] =
            paged_attn_apply_gate_f32(v1, __ldg(gate + base0 + c0 + 1));
      } else {
        *reinterpret_cast<half2*>(output + base0 + c0) =
            __floats2half2_rn(v0, v1);
      }
    }
  }
  if (r1 < q_rows) {
    const size_t base1 =
        (static_cast<size_t>(q_start + q_row0 + r1) * num_q_heads + qh) * kDim +
        d_slice0;
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      const int c0 = db * 8 + 2 * t;
      const float v0 = o[db][2] * inv_l1;
      const float v1 = o[db][3] * inv_l1;
      if (gate != nullptr) {
        output[base1 + c0] =
            paged_attn_apply_gate_f32(v0, __ldg(gate + base1 + c0));
        output[base1 + c0 + 1] =
            paged_attn_apply_gate_f32(v1, __ldg(gate + base1 + c0 + 1));
      } else {
        *reinterpret_cast<half2*>(output + base1 + c0) =
            __floats2half2_rn(v0, v1);
      }
    }
  }
}

// ============================================================================
// 2. Native SM80 FlashAttention-2 m16n8k16 Prefill (Br=16, Bc=16, <=43 KiB)
// ============================================================================

template <int HEAD_DIM>
__global__ __launch_bounds__(128, 2) void flash_prefill_b16_sm80_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t sliding_window, float softmax_scale, OnecatKvCodec codec,
    bool is_causal) {
  constexpr int kBr = 16;
  constexpr int kBc = 16;
  constexpr int kPad = 8;
  constexpr int kStride = HEAD_DIM + kPad;

  __shared__ half s_q[kBr * kStride];
  __shared__ half s_k[kBc * kStride];
  __shared__ half s_v[kBc * kStride];
  __shared__ float s_o[kBr * HEAD_DIM];
  __shared__ float s_s[kBr * kBc];
  __shared__ float s_m[kBr];
  __shared__ float s_l[kBr];
  __shared__ float s_scale_old[kBr];

  const int32_t q_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
  if (seq_idx >= num_seqs || qh >= num_q_heads) return;

  const int32_t q_start = query_start_loc[seq_idx];
  const int32_t q_end = query_start_loc[seq_idx + 1];
  const int32_t q_len = q_end - q_start;
  const int32_t q_row0 = q_tile * kBr;
  if (q_row0 >= q_len) return;
  const int32_t q_rows = min(kBr, q_len - q_row0);

  const int32_t seq_len = seq_lens[seq_idx];
  const int32_t kv_base_pos = seq_len - q_len;
  const int32_t max_kv_end =
      is_causal ? min(seq_len, kv_base_pos + q_row0 + q_rows) : seq_len;
  const int32_t min_kv_start =
      (sliding_window > 0 && (kv_base_pos + q_row0 + 1) > sliding_window)
          ? (kv_base_pos + q_row0 + 1 - sliding_window)
          : 0;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  for (int i = tid; i < kBr * HEAD_DIM; i += 128) {
    const int r = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    s_q[r * kStride + d] =
        (r < q_rows)
            ? __ldg(q + (static_cast<size_t>(q_start + q_row0 + r) *
                             num_q_heads +
                         qh) *
                            HEAD_DIM +
                    d)
            : __float2half(0.0f);
    s_o[i] = 0.0f;
  }
  if (tid < kBr) {
    s_m[tid] = kNegInf;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  for (int32_t kv0 = min_kv_start; kv0 < max_kv_end; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, max_kv_end - kv0);
    for (int i = tid; i < kBc * HEAD_DIM; i += 128) {
      const int c = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      if (c < kv_cnt) {
        const int32_t pos = kv0 + c;
        const int32_t blk = bt[pos / block_size];
        const int32_t boff = pos % block_size;
        const size_t th_idx =
            (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;
        if (codec == ONECAT_KV_FP16) {
          s_k[c * kStride + d] =
              __ldg(static_cast<const half*>(k_cache) + th_idx * HEAD_DIM + d);
          s_v[c * kStride + d] =
              __ldg(static_cast<const half*>(v_cache) + th_idx * HEAD_DIM + d);
        } else {
          s_k[c * kStride + d] = __float2half(
              load_kv_elem(k_cache, k_scales, th_idx, d, HEAD_DIM, codec));
          s_v[c * kStride + d] = __float2half(
              load_kv_elem(v_cache, v_scales, th_idx, d, HEAD_DIM, codec, true));
        }
      } else {
        s_k[c * kStride + d] = __float2half(0.0f);
        s_v[c * kStride + d] = __float2half(0.0f);
      }
    }
    __syncthreads();

    if (warp < 2) {
      const int n_col0 = warp * 8;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      for (int dk = 0; dk < HEAD_DIM; dk += 16) {
        const uint32_t a0 =
            *reinterpret_cast<const uint32_t*>(s_q + g * kStride + dk + t * 2);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
            s_q + (g + 8) * kStride + dk + t * 2);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
            s_q + g * kStride + dk + t * 2 + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
            s_q + (g + 8) * kStride + dk + t * 2 + 8);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
            s_k + (n_col0 + g) * kStride + dk + t * 2);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
            s_k + (n_col0 + g) * kStride + dk + t * 2 + 8);
        mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      s_s[g * kBc + n_col0 + 2 * t] = c0 * softmax_scale;
      s_s[g * kBc + n_col0 + 2 * t + 1] = c1 * softmax_scale;
      s_s[(g + 8) * kBc + n_col0 + 2 * t] = c2 * softmax_scale;
      s_s[(g + 8) * kBc + n_col0 + 2 * t + 1] = c3 * softmax_scale;
    }
    __syncthreads();

    if (tid < kBr) {
      const int r = tid;
      const int32_t q_abs = kv_base_pos + q_row0 + r;
      float row_max = kNegInf;
      for (int c = 0; c < kBc; ++c) {
        const int32_t k_pos = kv0 + c;
        const bool valid =
            (c < kv_cnt) && (!is_causal || k_pos <= q_abs) &&
            (sliding_window <= 0 || k_pos > q_abs - sliding_window);
        const float sc = valid ? s_s[r * kBc + c] : kNegInf;
        s_s[r * kBc + c] = sc;
        row_max = fmaxf(row_max, sc);
      }
      const float m_old = s_m[r];
      const float m_new = fmaxf(m_old, row_max);
      const float scale_old =
          (m_old > kNegInf * 0.5f && m_new > kNegInf * 0.5f)
              ? __expf(m_old - m_new)
              : 0.0f;
      float l_tile = 0.0f;
      if (m_new > kNegInf * 0.5f) {
        for (int c = 0; c < kBc; ++c) {
          const float v = s_s[r * kBc + c];
          const float p = (v > kNegInf * 0.5f) ? __expf(v - m_new) : 0.0f;
          s_s[r * kBc + c] = p;
          l_tile += p;
        }
      } else {
        for (int c = 0; c < kBc; ++c) s_s[r * kBc + c] = 0.0f;
      }
      s_scale_old[r] = scale_old;
      s_m[r] = m_new;
      s_l[r] = s_l[r] * scale_old + l_tile;
    }
    __syncthreads();

    for (int d0 = warp * 8; d0 < HEAD_DIM; d0 += 32) {
      const half2 ha0 =
          __floats2half2_rn(s_s[g * kBc + 2 * t], s_s[g * kBc + 2 * t + 1]);
      const half2 ha1 = __floats2half2_rn(s_s[(g + 8) * kBc + 2 * t],
                                          s_s[(g + 8) * kBc + 2 * t + 1]);
      const half2 ha2 = __floats2half2_rn(s_s[g * kBc + 2 * t + 8],
                                          s_s[g * kBc + 2 * t + 9]);
      const half2 ha3 = __floats2half2_rn(s_s[(g + 8) * kBc + 2 * t + 8],
                                          s_s[(g + 8) * kBc + 2 * t + 9]);
      const half2 bv0 = __halves2half2(s_v[(2 * t) * kStride + d0 + g],
                                       s_v[(2 * t + 1) * kStride + d0 + g]);
      const half2 bv1 = __halves2half2(s_v[(2 * t + 8) * kStride + d0 + g],
                                       s_v[(2 * t + 9) * kStride + d0 + g]);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);

      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

      const float so0 = s_scale_old[g];
      const float so1 = s_scale_old[g + 8];
      s_o[g * HEAD_DIM + d0 + 2 * t] =
          fmaf(s_o[g * HEAD_DIM + d0 + 2 * t], so0, c0);
      s_o[g * HEAD_DIM + d0 + 2 * t + 1] =
          fmaf(s_o[g * HEAD_DIM + d0 + 2 * t + 1], so0, c1);
      s_o[(g + 8) * HEAD_DIM + d0 + 2 * t] =
          fmaf(s_o[(g + 8) * HEAD_DIM + d0 + 2 * t], so1, c2);
      s_o[(g + 8) * HEAD_DIM + d0 + 2 * t + 1] =
          fmaf(s_o[(g + 8) * HEAD_DIM + d0 + 2 * t + 1], so1, c3);
    }
    __syncthreads();
  }

  for (int i = tid; i < q_rows * HEAD_DIM; i += 128) {
    const int r = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
    const float val = s_o[r * HEAD_DIM + d] * inv_l;
    const size_t idx =
        (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads + qh) *
            HEAD_DIM +
        d;
    output[idx] = (gate != nullptr)
                      ? paged_attn_apply_gate_f32(val, __ldg(gate + idx))
                      : __float2half(val);
  }
}

__global__ __launch_bounds__(128, 4) void paged_attn_generic_sm80_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, int32_t sliding_window,
    float softmax_scale, OnecatKvCodec codec, bool is_causal) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || qh >= num_q_heads) return;

  const int32_t seq_idx = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq_idx];
  const int32_t q_end = query_start_loc[seq_idx + 1];
  const int32_t q_len = q_end - q_start;
  const int32_t q_off = tok - q_start;
  const int32_t seq_len = seq_lens[seq_idx];
  const int32_t kv_end = is_causal ? (seq_len - q_len + q_off + 1) : seq_len;
  const int32_t kv_start =
      (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window)
                                                      : 0;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const size_t q_idx = static_cast<size_t>(tok) * num_q_heads + qh;
  const half* q_ptr = q + q_idx * head_dim;

  extern __shared__ float s_o[];
  __shared__ float s_wsum[4];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  for (int d = tid; d < head_dim; d += 128) s_o[d] = 0.0f;
  __syncthreads();

  float m_i = kNegInf;
  float l_i = 0.0f;
  for (int32_t pos = kv_start; pos < kv_end; ++pos) {
    const int32_t blk = bt[pos / block_size];
    const int32_t boff = pos % block_size;
    const size_t th_idx =
        (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;

    float partial = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      partial = fmaf(__half2float(__ldg(q_ptr + d)),
                     load_kv_elem(k_cache, k_scales, th_idx, d, head_dim, codec),
                     partial);
    }
    partial = warp_reduce_sum(partial);
    if (lane == 0) s_wsum[warp] = partial;
    __syncthreads();
    const float score =
        (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * softmax_scale;
    const float m_new = fmaxf(m_i, score);
    const float exp_old = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_i = l_i * exp_old + p;
    m_i = m_new;
    for (int d = tid; d < head_dim; d += 128) {
      s_o[d] = fmaf(p,
                    load_kv_elem(v_cache, v_scales, th_idx, d, head_dim, codec, true),
                    s_o[d] * exp_old);
    }
    __syncthreads();
  }

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  for (int d = tid; d < head_dim; d += 128) {
    const float val = s_o[d] * inv_l;
    const size_t out_i = q_idx * head_dim + d;
    output[out_i] = (gate != nullptr)
                        ? paged_attn_apply_gate_f32(val, __ldg(gate + out_i))
                        : __float2half(val);
  }
}

// ============================================================================
// 3. DCP Sharded Paged LSE Kernel (supports Dense + QSA topk_pages)
// ============================================================================

__global__ __launch_bounds__(128, 4) void dcp_paged_lse_sm80_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ query_positions, void* __restrict__ out_local,
    float* __restrict__ lse_local, int64_t peer_stride_bytes, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t topk_num_pages,
    int32_t dcp_size, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, int32_t local_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, float softmax_scale,
    OnecatKvCodec codec, bool is_causal) {
  const int32_t sub = static_cast<int32_t>(blockIdx.z);
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (sub >= dcp_size || tok >= num_tokens || qh >= local_q_heads) return;

  const int32_t seq_idx = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq_idx];
  const int32_t q_end = query_start_loc[seq_idx + 1];
  const int32_t q_len = q_end - q_start;
  const int32_t seq_len = seq_lens[seq_idx];
  const int32_t q_pos = (query_positions != nullptr)
                            ? query_positions[tok]
                            : (seq_len - q_len + (tok - q_start));
  const int32_t kv_end = is_causal ? min(seq_len, q_pos + 1) : seq_len;

  const int32_t kvh = qh / max(1, local_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const size_t q_sub_stride =
      static_cast<size_t>(num_tokens) * local_q_heads * head_dim;
  const half* q_ptr =
      q + static_cast<size_t>(sub) * q_sub_stride +
      (static_cast<size_t>(tok) * local_q_heads + qh) * head_dim;

  extern __shared__ float s_o[];
  __shared__ float s_wsum[4];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  for (int d = tid; d < head_dim; d += 128) s_o[d] = 0.0f;
  __syncthreads();

  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = (__ffs(dcp_size) - 1);

  auto process_vpos = [&](int32_t pos, float& m_i, float& l_i) {
    if ((pos & dcp_mask) != dcp_rank) return;
    const int32_t vblk = bt[pos / block_size];
    if (vblk < 0) return;
    const int32_t pblk =
        (virtual_dummy_block > 0 && vblk == virtual_dummy_block)
            ? phys_dummy_block
            : vblk;
    const int32_t boff = (pos % block_size) >> dcp_shift;
    const int32_t phys_bs = max(1, block_size >> dcp_shift);
    const size_t th_idx =
        (static_cast<size_t>(pblk) * phys_bs + boff) * num_kv_heads + kvh;
    float partial = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
      partial = fmaf(__half2float(__ldg(q_ptr + d)),
                     load_kv_elem(k_cache, k_scales, th_idx, d, head_dim, codec),
                     partial);
    }
    partial = warp_reduce_sum(partial);
    if (lane == 0) s_wsum[warp] = partial;
    __syncthreads();
    const float score =
        (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * softmax_scale;
    const float m_new = fmaxf(m_i, score);
    const float exp_old = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_i = l_i * exp_old + p;
    m_i = m_new;
    for (int d = tid; d < head_dim; d += 128) {
      s_o[d] = fmaf(p,
                    load_kv_elem(v_cache, v_scales, th_idx, d, head_dim, codec, true),
                    s_o[d] * exp_old);
    }
    __syncthreads();
  };

  float m_i = kNegInf;
  float l_i = 0.0f;
  if (topk_pages != nullptr && topk_num_pages > 0) {
    const int32_t* tp = topk_pages + static_cast<size_t>(tok) * topk_num_pages;
    for (int p = 0; p < topk_num_pages; ++p) {
      const int32_t lpage = tp[p];
      if (lpage < 0) continue;
      const int32_t p_beg = lpage * block_size;
      const int32_t p_end = min(kv_end, p_beg + block_size);
      for (int32_t pos = p_beg; pos < p_end; ++pos) {
        process_vpos(pos, m_i, l_i);
      }
    }
  } else {
    for (int32_t pos = dcp_rank; pos < kv_end; pos += dcp_size) {
      process_vpos(pos, m_i, l_i);
    }
  }

  const size_t head_off = static_cast<size_t>(tok) * local_q_heads + qh;
  half* out_sub = (peer_stride_bytes > 0)
                      ? reinterpret_cast<half*>(
                            static_cast<uint8_t*>(out_local) +
                            static_cast<int64_t>(sub) * peer_stride_bytes)
                      : (static_cast<half*>(out_local) +
                         static_cast<size_t>(sub) * q_sub_stride);
  float* lse_sub = (peer_stride_bytes > 0)
                       ? reinterpret_cast<float*>(
                             reinterpret_cast<uint8_t*>(lse_local) +
                             static_cast<int64_t>(sub) * peer_stride_bytes)
                       : (lse_local +
                          static_cast<size_t>(sub) * num_tokens * local_q_heads);

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  for (int d = tid; d < head_dim; d += 128) {
    out_sub[head_off * head_dim + d] = __float2half(s_o[d] * inv_l);
  }
  if (tid == 0) {
    lse_sub[head_off] = (l_i > 0.0f) ? (m_i + __logf(l_i)) : kNegInf;
  }
}

OnecatStatus dispatch_paged_attn_sm80(OnecatSession sess,
                                      const OnecatPagedAttnDesc* desc,
                                      const void* gate, OnecatStream stream) {
  if (!desc || !desc->q || !desc->k_cache || !desc->v_cache ||
      !desc->block_table || !desc->seq_lens || !desc->query_start_loc ||
      !desc->output || desc->num_seqs <= 0 || desc->num_tokens <= 0 ||
      desc->num_q_heads <= 0 || desc->num_kv_heads <= 0 ||
      desc->head_dim <= 0 || desc->block_size <= 0) {
    onecat::detail::set_last_error("onecat_paged_attention(sm80): invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_paged_attention");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const bool is_std_d =
      (desc->head_dim == 64 || desc->head_dim == 128 || desc->head_dim == 256 ||
       desc->head_dim == 512);
  if (desc->kv_codec == ONECAT_KV_K8V4 && (desc->head_dim % 64) != 0) {
    onecat::detail::set_last_error("onecat_paged_attention(sm80): ONECAT_KV_K8V4 requires head_dim % 64 == 0");
    return ONECAT_ERR_UNSUPPORTED;
  }

  if (desc->max_q_len > 16 && is_std_d &&
      !(desc->kv_codec == ONECAT_KV_K8V4 && desc->head_dim == 512)) {
    if (desc->head_dim == 512) {
      constexpr size_t kD512Smem = sizeof(Fa2D512Smem);
      static bool d512_attr_set = false;
      if (!d512_attr_set) {
        cudaFuncSetAttribute(flash_prefill_d512_sm80_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kD512Smem));
        cudaFuncSetAttribute(flash_prefill_d512_sm80_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        d512_attr_set = true;
      }
      const dim3 grid(static_cast<unsigned>(ceil_div(desc->max_q_len, Fa2D512Smem::kBr)),
                      static_cast<unsigned>(desc->num_q_heads),
                      static_cast<unsigned>(desc->num_seqs));
      flash_prefill_d512_sm80_kernel<<<grid, 256, kD512Smem, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          desc->num_seqs, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->block_size, desc->sliding_window,
          desc->softmax_scale, desc->kv_codec, desc->is_causal);
      return check_kernel_launch("flash_prefill_d512_sm80");
    }
    if (desc->kv_codec != ONECAT_KV_K8V4) {  // FA2 fast path is legacy/FP16 only
      OnecatStatus fa2_st =
          onecat::sm80::attn_detail::launch_flash_prefill_fa2_sm80(desc, gate,
                                                                   cu_stream);
      if (fa2_st != ONECAT_ERR_UNSUPPORTED) return fa2_st;
    }
    const dim3 grid(static_cast<unsigned>(ceil_div(desc->max_q_len, 16)),
                    static_cast<unsigned>(desc->num_q_heads),
                    static_cast<unsigned>(desc->num_seqs));
    if (desc->head_dim == 64) {
      flash_prefill_b16_sm80_kernel<64><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          desc->num_seqs, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->block_size, desc->sliding_window,
          desc->softmax_scale, desc->kv_codec, desc->is_causal);
    } else if (desc->head_dim == 128) {
      flash_prefill_b16_sm80_kernel<128><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          desc->num_seqs, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->block_size, desc->sliding_window,
          desc->softmax_scale, desc->kv_codec, desc->is_causal);
    } else {
      flash_prefill_b16_sm80_kernel<256><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          desc->num_seqs, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->block_size, desc->sliding_window,
          desc->softmax_scale, desc->kv_codec, desc->is_causal);
    }
    return check_kernel_launch("flash_prefill_b16_sm80");
  }

  if (is_std_d) {
    if (desc->kv_codec != ONECAT_KV_K8V4) {  // GQA fast path is FP16/legacy only
      OnecatStatus gqa_st =
          onecat::sm80::attn_detail::launch_gqa_paged_decode_fp16_sm80(
              desc, gate, cu_stream);
      if (gqa_st != ONECAT_ERR_UNSUPPORTED) return gqa_st;
    }
    const int32_t total_rows = desc->num_tokens * desc->num_q_heads;
    int32_t max_sp = 1;
    if (desc->workspace != nullptr && desc->max_kv_len > 128 &&
        total_rows < 164) {
      const size_t bytes_per_split =
          static_cast<size_t>(total_rows) * (desc->head_dim + 1) * sizeof(float);
      if (bytes_per_split > 0) {
        const size_t fit = desc->workspace_bytes / bytes_per_split;
        max_sp = static_cast<int32_t>(std::min<size_t>(fit, kMaxSplits));
        if (max_sp < 1) max_sp = 1;
      }
    }
    float* part_lse = static_cast<float*>(desc->workspace);
    const size_t lse_bytes =
        ((static_cast<size_t>(total_rows) * max_sp * sizeof(float)) + 255u) &
        ~size_t(255u);
    float* part_o =
        (max_sp > 1) ? reinterpret_cast<float*>(
                           static_cast<uint8_t*>(desc->workspace) + lse_bytes)
                     : nullptr;
    if (max_sp > 1 &&
        lse_bytes + static_cast<size_t>(total_rows) * max_sp * desc->head_dim *
                        sizeof(float) >
            desc->workspace_bytes) {
      max_sp = 1;
      part_o = nullptr;
    }

    const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                    static_cast<unsigned>(desc->num_q_heads),
                    static_cast<unsigned>(max_sp));
    if (desc->head_dim == 64) {
      paged_attn_decode_sm80_kernel<64><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          part_o, part_lse, desc->num_seqs, desc->num_tokens,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->kv_codec, desc->is_causal, max_sp);
    } else if (desc->head_dim == 128) {
      paged_attn_decode_sm80_kernel<128><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          part_o, part_lse, desc->num_seqs, desc->num_tokens,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->kv_codec, desc->is_causal, max_sp);
    } else if (desc->head_dim == 256) {
      paged_attn_decode_sm80_kernel<256><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          part_o, part_lse, desc->num_seqs, desc->num_tokens,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->kv_codec, desc->is_causal, max_sp);
    } else {
      paged_attn_decode_sm80_kernel<512><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales,
          desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<const half*>(gate), static_cast<half*>(desc->output),
          part_o, part_lse, desc->num_seqs, desc->num_tokens,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->kv_codec, desc->is_causal, max_sp);
    }
    OnecatStatus st = check_kernel_launch("paged_attn_decode_sm80");
    if (st != ONECAT_OK) return st;
    if (max_sp > 1) {
      paged_attn_splitk_combine_sm80_kernel<<<static_cast<unsigned>(total_rows),
                                              256, 0, cu_stream>>>(
          part_o, part_lse, static_cast<const half*>(gate),
          static_cast<half*>(desc->output), total_rows, desc->head_dim, max_sp);
      return check_kernel_launch("paged_attn_splitk_combine_sm80");
    }
    return ONECAT_OK;
  }

  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_q_heads));
  const size_t smem_bytes = static_cast<size_t>(desc->head_dim) * sizeof(float);
  paged_attn_generic_sm80_kernel<<<grid, 128, smem_bytes, cu_stream>>>(
      static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
      desc->k_scales,
      desc->v_scales, desc->block_table,
      desc->seq_lens, desc->query_start_loc, static_cast<const half*>(gate),
      static_cast<half*>(desc->output), desc->num_seqs, desc->num_tokens,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->head_dim, desc->block_size, desc->sliding_window,
      desc->softmax_scale, desc->kv_codec, desc->is_causal);
  return check_kernel_launch("paged_attn_generic_sm80");
}

}  // namespace

extern "C" OnecatStatus onecat_paged_attention(OnecatSession sess,
                                               const OnecatPagedAttnDesc* desc,
                                               OnecatStream stream) {
  return dispatch_paged_attn_sm80(sess, desc, nullptr, stream);
}

extern "C" OnecatStatus onecat_paged_attention_gated_fp16(
    OnecatSession sess, const OnecatPagedAttnDesc* desc, const void* gate,
    OnecatStream stream) {
  return dispatch_paged_attn_sm80(sess, desc, gate, stream);
}

// Not made for this architecture: a round checks one chain of drafts.
extern "C" OnecatStatus onecat_spec_tree_attention(
    OnecatSession sess, const OnecatPagedAttnDesc* desc, const void* gate,
    const uint32_t* row_sees, OnecatStream stream) {
  (void)sess;
  (void)desc;
  (void)gate;
  (void)row_sees;
  (void)stream;
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_attn_dcp_paged_lse(
    OnecatSession sess, const OnecatDcpPagedLseDesc* desc,
    OnecatStream stream) {
  if (!desc || !desc->q || !desc->k_cache || !desc->v_cache ||
      !desc->block_table || !desc->seq_lens || !desc->query_start_loc ||
      !desc->out_local || !desc->lse_local || desc->num_seqs <= 0 ||
      desc->num_tokens <= 0 || desc->dcp_size <= 0) {
    onecat::detail::set_last_error("onecat_attn_dcp_paged_lse: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_attn_dcp_paged_lse");
  }
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->local_q_heads),
                  static_cast<unsigned>(desc->dcp_size));
  const size_t smem = static_cast<size_t>(desc->head_dim) * sizeof(float);
  dcp_paged_lse_sm80_kernel<<<grid, 128, smem,
                              onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
      desc->k_scales, desc->v_scales, desc->block_table, desc->topk_pages,
      desc->seq_lens, desc->query_start_loc, desc->query_positions,
      desc->out_local, desc->lse_local, desc->peer_stride_bytes, desc->num_seqs,
      desc->num_tokens, desc->max_blocks_per_seq, desc->topk_num_pages,
      desc->dcp_size, desc->dcp_rank, desc->virtual_dummy_block,
      desc->phys_dummy_block, desc->local_q_heads, desc->num_kv_heads,
      desc->head_dim, desc->block_size, desc->softmax_scale, desc->kv_codec,
      desc->is_causal);
  return check_kernel_launch("dcp_paged_lse_sm80");
}

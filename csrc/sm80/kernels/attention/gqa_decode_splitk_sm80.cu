// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 GQA-Shared Split-K FlashDecoding (FP16 KV).
// Shares each 16B-vectorized 3-stage cp.async KV load across all G=Hq/Hkv query
// heads in the CTA (up to 246 splits = 3 full waves on 82 SMs) with 4-token
// batched online softmax and interleaved warp reductions.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_attention.h"

#include "kernels/attention/gqa_decode_tc_sm80.cuh"
#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm80::cp_async16_cg;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;

constexpr int32_t kMaxGqaSplits = 432;  // 4 * 108 SMs on NVIDIA A100 (SM80)
constexpr float kNegInf = -1e30f;

static __device__ __forceinline__ int32_t gqa_active_splits(int32_t kv_span,
                                                            int32_t max_sp) {
  if (kv_span <= 0) return 0;
  if (kv_span <= 64 || max_sp <= 1) return 1;
  const int32_t want = (kv_span + 31) >> 5;
  return (want < max_sp) ? want : max_sp;
}

template <int kElems>
static __device__ __forceinline__ void load_gmem_half_vec(
    const half* __restrict__ ptr, int32_t lane, float* __restrict__ dst,
    float scale) {
  if constexpr (kElems == 8) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr) + lane);
    const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      dst[2 * i] = f.x * scale;
      dst[2 * i + 1] = f.y * scale;
    }
  } else if constexpr (kElems == 4) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
    const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float2 f = __half22float2(h2[i]);
      dst[2 * i] = f.x * scale;
      dst[2 * i + 1] = f.y * scale;
    }
  } else {
    const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(ptr) + lane);
    const half2 h2 = *reinterpret_cast<const half2*>(&v);
    const float2 f = __half22float2(h2);
    dst[0] = f.x * scale;
    dst[1] = f.y * scale;
  }
}

template <int kElems>
static __device__ __forceinline__ void load_smem_half_vec(
    const half* __restrict__ row_ptr, int32_t lane, float* __restrict__ dst) {
  if constexpr (kElems == 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + lane * 8);
    const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
  } else if constexpr (kElems == 4) {
    const uint2 v = *reinterpret_cast<const uint2*>(row_ptr + lane * 4);
    const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float2 f = __half22float2(h2[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
  } else {
    const uint32_t v = *reinterpret_cast<const uint32_t*>(row_ptr + lane * 2);
    const half2 h2 = *reinterpret_cast<const half2*>(&v);
    const float2 f = __half22float2(h2);
    dst[0] = f.x;
    dst[1] = f.y;
  }
}

template <int kElems>
static __device__ __forceinline__ void store_part_o_vec(
    float* __restrict__ po_row, int32_t lane, const float* __restrict__ src,
    float inv_l) {
  if constexpr (kElems == 8) {
    float4 a = make_float4(src[0] * inv_l, src[1] * inv_l, src[2] * inv_l,
                           src[3] * inv_l);
    float4 b = make_float4(src[4] * inv_l, src[5] * inv_l, src[6] * inv_l,
                           src[7] * inv_l);
    reinterpret_cast<float4*>(po_row)[lane * 2] = a;
    reinterpret_cast<float4*>(po_row)[lane * 2 + 1] = b;
  } else if constexpr (kElems == 4) {
    float4 a = make_float4(src[0] * inv_l, src[1] * inv_l, src[2] * inv_l,
                           src[3] * inv_l);
    reinterpret_cast<float4*>(po_row)[lane] = a;
  } else {
    float2 a = make_float2(src[0] * inv_l, src[1] * inv_l);
    reinterpret_cast<float2*>(po_row)[lane] = a;
  }
}

static __device__ __forceinline__ void warp_reduce_sum4(float& a, float& b,
                                                        float& c, float& d) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, off);
    b += __shfl_xor_sync(0xffffffffu, b, off);
    c += __shfl_xor_sync(0xffffffffu, c, off);
    d += __shfl_xor_sync(0xffffffffu, d, off);
  }
}

template <bool kIsQsaMode>
static __device__ __forceinline__ bool resolve_kv_window(
    int32_t tok, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tok_to_seq_or_qstart,
    const int32_t* __restrict__ query_positions, int32_t num_seqs,
    int32_t sliding_window, int32_t max_dense_kv_len, bool is_causal,
    int32_t& seq_idx, int32_t& kv_start, int32_t& kv_end) {
  if constexpr (kIsQsaMode) {
    seq_idx = __ldg(tok_to_seq_or_qstart + tok);
    const int32_t seq_len = __ldg(seq_lens + seq_idx);
    if (max_dense_kv_len > 0 && seq_len > max_dense_kv_len) return false;
    const int32_t q_pos = (query_positions != nullptr)
                              ? __ldg(query_positions + tok)
                              : (seq_len - 1);
    kv_end = min(seq_len, q_pos + 1);
    kv_start = 0;
    return true;
  } else {
    seq_idx = find_seq_for_token(tok, tok_to_seq_or_qstart, num_seqs);
    const int32_t q_start = __ldg(tok_to_seq_or_qstart + seq_idx);
    const int32_t q_end = __ldg(tok_to_seq_or_qstart + seq_idx + 1);
    const int32_t q_len = q_end - q_start;
    const int32_t q_off = tok - q_start;
    const int32_t seq_len = __ldg(seq_lens + seq_idx);
    kv_end = is_causal ? (seq_len - q_len + q_off + 1) : seq_len;
    kv_start = (sliding_window > 0 && kv_end > sliding_window)
                   ? (kv_end - sliding_window)
                   : 0;
    return true;
  }
}

// ============================================================================
// 1. GQA-Shared 3-Stage cp.async Split-K FlashDecoding Kernel
//    Grid: (num_tokens, num_kv_heads, max_splits), Block: 256 (8 warps)
//    3-stage SMEM pipeline (24 KiB/CTA -> 3 CTAs/SM = 72 KiB, 2 tiles in flight)
//    4-token batched online softmax with interleaved warp reductions.
// ============================================================================

template <int kDim, int kHeadsPerWarp, bool kIsQsaMode>
__global__ __launch_bounds__(256, 3) void gqa_decode_splitk_fp16_sm80_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tok_to_seq_or_qstart,
    const int32_t* __restrict__ query_positions, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, int32_t max_dense_kv_len,
    float softmax_scale, bool is_causal, int32_t max_splits) {
  constexpr int kVecsPerTok = kDim / 8;
  constexpr int kTile = 256 / kVecsPerTok;
  constexpr int kElems = kDim / 32;
  constexpr int kStages = 3;

  alignas(16) __shared__ half s_k[kStages][kTile][kDim];
  alignas(16) __shared__ half s_v[kStages][kTile][kDim];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;

  int32_t seq_idx = 0, kv_start = 0, kv_end = 0;
  if (!resolve_kv_window<kIsQsaMode>(tok, seq_lens, tok_to_seq_or_qstart,
                                     query_positions, num_seqs, sliding_window,
                                     max_dense_kv_len, is_causal, seq_idx,
                                     kv_start, kv_end)) {
    return;
  }

  const int32_t kv_span = max(0, kv_end - kv_start);
  const int32_t live_splits = gqa_active_splits(kv_span, max_splits);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;

  if (kv_span == 0) {
    if (sp == 0) {
#pragma unroll
      for (int h = 0; h < kHeadsPerWarp; ++h) {
        const int32_t g_loc = warp * kHeadsPerWarp + h;
        if (g_loc < gqa_ratio) {
          const size_t q_head_idx =
              static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
          half* out_ptr = output + q_head_idx * kDim + lane * kElems;
#pragma unroll
          for (int i = 0; i < kElems; ++i) out_ptr[i] = __float2half(0.0f);
        }
      }
    }
    return;
  }

  if (sp >= live_splits) return;

  int32_t pos_beg = kv_start;
  int32_t pos_end = kv_end;
  if (live_splits > 1) {
    const int32_t raw_per = (kv_span + live_splits - 1) / live_splits;
    const int32_t per_split = (raw_per + 15) & ~15;
    pos_beg = kv_start + sp * per_split;
    pos_end = min(kv_end, pos_beg + per_split);
    if (pos_beg >= kv_end) {
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          const int32_t g_loc = warp * kHeadsPerWarp + h;
          if (g_loc < gqa_ratio) {
            const size_t q_head_idx = static_cast<size_t>(tok) * num_q_heads +
                                      kvh * gqa_ratio + g_loc;
            part_lse[q_head_idx * max_splits + sp] = kNegInf;
          }
        }
      }
      return;
    }
  }

  // Load Q for the kHeadsPerWarp query heads owned by this warp into registers.
  float qr[kHeadsPerWarp][kElems];
  float or_reg[kHeadsPerWarp][kElems];
  float m_i[kHeadsPerWarp];
  float l_i[kHeadsPerWarp];
  bool active_h[kHeadsPerWarp];
  bool warp_active = false;

#pragma unroll
  for (int h = 0; h < kHeadsPerWarp; ++h) {
    const int32_t g_loc = warp * kHeadsPerWarp + h;
    active_h[h] = (g_loc < gqa_ratio);
    warp_active = warp_active || active_h[h];
    m_i[h] = kNegInf;
    l_i[h] = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      qr[h][i] = 0.0f;
      or_reg[h][i] = 0.0f;
    }
    if (active_h[h]) {
      const size_t q_head_idx =
          static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
      load_gmem_half_vec<kElems>(q + q_head_idx * kDim, lane, qr[h],
                                 softmax_scale);
    }
  }

  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
  const int32_t bs_mask = block_size - 1;

  const int32_t t_load = tid / kVecsPerTok;
  const int32_t v_load = tid & (kVecsPerTok - 1);
  const int32_t tok_cnt = pos_end - pos_beg;
  const int32_t n_tiles = (tok_cnt + kTile - 1) / kTile;

  auto issue_tile = [&](int32_t tile_idx, int stage) {
    const int32_t pos = pos_beg + tile_idx * kTile + t_load;
    if (pos < pos_end) {
      const int32_t bidx = bs_pow2 ? (pos >> bs_shift) : (pos / block_size);
      const int32_t boff = bs_pow2 ? (pos & bs_mask) : (pos % block_size);
      const int32_t blk = __ldg(bt + bidx);
      const size_t kv_base =
          ((static_cast<size_t>(blk) * block_size + boff) * num_kv_heads +
           kvh) *
          kDim;
      const int32_t col = v_load * 8;
      cp_async16_cg(&s_k[stage][t_load][col], k_cache + kv_base + col);
      cp_async16_cg(&s_v[stage][t_load][col], v_cache + kv_base + col);
    }
    cp_async_commit();
  };

  // Prime up to 2 stages in flight (3-stage circular ring buffer).
  issue_tile(0, 0);
  if (n_tiles > 1) {
    issue_tile(1, 1);
  }

  int cur = 0;
  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    if (ti + 2 < n_tiles) {
      int st_nxt = cur + 2;
      if (st_nxt >= kStages) st_nxt -= kStages;
      issue_tile(ti + 2, st_nxt);
      cp_async_wait<2>();
    } else if (ti + 1 < n_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t t_lim = min(kTile, pos_end - (pos_beg + ti * kTile));
    if (warp_active) {
      int32_t t = 0;
      for (; t + 3 < t_lim; t += 4) {
        float sc0[kHeadsPerWarp], sc1[kHeadsPerWarp];
        float sc2[kHeadsPerWarp], sc3[kHeadsPerWarp];
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          sc0[h] = 0.0f;
          sc1[h] = 0.0f;
          sc2[h] = 0.0f;
          sc3[h] = 0.0f;
        }
        {
          float kf[kElems];
          load_smem_half_vec<kElems>(s_k[cur][t + 0], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              sc0[h] = fmaf(qr[h][i], kf[i], sc0[h]);
          }
          load_smem_half_vec<kElems>(s_k[cur][t + 1], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              sc1[h] = fmaf(qr[h][i], kf[i], sc1[h]);
          }
          load_smem_half_vec<kElems>(s_k[cur][t + 2], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              sc2[h] = fmaf(qr[h][i], kf[i], sc2[h]);
          }
          load_smem_half_vec<kElems>(s_k[cur][t + 3], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              sc3[h] = fmaf(qr[h][i], kf[i], sc3[h]);
          }
        }

        float p0[kHeadsPerWarp], p1[kHeadsPerWarp];
        float p2[kHeadsPerWarp], p3[kHeadsPerWarp];
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          warp_reduce_sum4(sc0[h], sc1[h], sc2[h], sc3[h]);
          const float m_blk =
              fmaxf(fmaxf(sc0[h], sc1[h]), fmaxf(sc2[h], sc3[h]));
          const float m_new = fmaxf(m_i[h], m_blk);
          const float eo =
              (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
          p0[h] = __expf(sc0[h] - m_new);
          p1[h] = __expf(sc1[h] - m_new);
          p2[h] = __expf(sc2[h] - m_new);
          p3[h] = __expf(sc3[h] - m_new);
          l_i[h] = l_i[h] * eo + ((p0[h] + p1[h]) + (p2[h] + p3[h]));
          m_i[h] = m_new;
#pragma unroll
          for (int i = 0; i < kElems; ++i) or_reg[h][i] *= eo;
        }

        {
          float vf[kElems];
          load_smem_half_vec<kElems>(s_v[cur][t + 0], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p0[h], vf[i], or_reg[h][i]);
          }
          load_smem_half_vec<kElems>(s_v[cur][t + 1], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p1[h], vf[i], or_reg[h][i]);
          }
          load_smem_half_vec<kElems>(s_v[cur][t + 2], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p2[h], vf[i], or_reg[h][i]);
          }
          load_smem_half_vec<kElems>(s_v[cur][t + 3], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p3[h], vf[i], or_reg[h][i]);
          }
        }
      }

      // Tail tokens (0..3) at the end of the last split.
      for (; t < t_lim; ++t) {
        float kf[kElems];
        float vf[kElems];
        load_smem_half_vec<kElems>(s_k[cur][t], lane, kf);
        load_smem_half_vec<kElems>(s_v[cur][t], lane, vf);
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          if (active_h[h]) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kElems; ++i) dot = fmaf(qr[h][i], kf[i], dot);
            const float sc = warp_reduce_sum(dot);
            const float m_new = fmaxf(m_i[h], sc);
            const float eo =
                (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
            const float p = __expf(sc - m_new);
            l_i[h] = l_i[h] * eo + p;
            m_i[h] = m_new;
#pragma unroll
            for (int i = 0; i < kElems; ++i) {
              or_reg[h][i] = fmaf(p, vf[i], or_reg[h][i] * eo);
            }
          }
        }
      }
    }

    if (ti + 2 < n_tiles) {
      // Ensure stage `cur` is fully consumed before overwriting it 2 tiles later.
      __syncthreads();
    }
    ++cur;
    if (cur == kStages) cur = 0;
  }

  // Write direct output (live_splits == 1) or split-K partial results.
#pragma unroll
  for (int h = 0; h < kHeadsPerWarp; ++h) {
    if (!active_h[h]) continue;
    const int32_t g_loc = warp * kHeadsPerWarp + h;
    const size_t q_head_idx =
        static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
    const float inv_l = (l_i[h] > 0.0f) ? (1.0f / l_i[h]) : 0.0f;

    if (live_splits == 1) {
      half* out_ptr = output + q_head_idx * kDim + lane * kElems;
      const half* g_ptr = (gate != nullptr)
                              ? (gate + q_head_idx * kDim + lane * kElems)
                              : nullptr;
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float val = or_reg[h][i] * inv_l;
        out_ptr[i] = (g_ptr != nullptr)
                         ? paged_attn_apply_gate_f32(val, __ldg(g_ptr + i))
                         : __float2half(val);
      }
    } else {
      const size_t slot = q_head_idx * max_splits + sp;
      if (lane == 0) {
        part_lse[slot] = (l_i[h] > 0.0f) ? (m_i[h] + __logf(l_i[h])) : kNegInf;
      }
      store_part_o_vec<kElems>(part_o + slot * kDim, lane, or_reg[h], inv_l);
    }
  }
}

// ============================================================================
// 2. Low-Latency Split-K Combine Kernel (SMEM LSE/Weights, Zero Redundant Exp)
//    Grid: (num_tokens, num_q_heads), Block: min(kDim, 256)
// ============================================================================

template <int kDim, bool kIsQsaMode>
__global__ __launch_bounds__(
    ((kDim % 4) == 0) ? ((kDim / 4 < 32) ? 32 : (kDim / 4))
                      : ((kDim > 256) ? 256 : kDim),
    4) void gqa_decode_splitk_combine_sm80_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tok_to_seq_or_qstart,
    const int32_t* __restrict__ query_positions, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t num_tokens,
    int32_t num_q_heads, int32_t sliding_window, int32_t max_dense_kv_len,
    bool is_causal, int32_t max_splits) {
  constexpr int kThreads = ((kDim % 4) == 0)
                               ? ((kDim / 4 < 32) ? 32 : (kDim / 4))
                               : ((kDim > 256) ? 256 : kDim);
  constexpr int kWarps = kThreads / 32;
  __shared__ float s_w[kMaxGqaSplits];
  __shared__ float s_wmax[8];
  __shared__ float s_wsum[8];
  __shared__ float s_m_max;
  __shared__ float s_inv_denom;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || qh >= num_q_heads || tid >= kThreads) return;

  int32_t seq_idx = 0, kv_start = 0, kv_end = 0;
  if (!resolve_kv_window<kIsQsaMode>(tok, seq_lens, tok_to_seq_or_qstart,
                                     query_positions, num_seqs, sliding_window,
                                     max_dense_kv_len, is_causal, seq_idx,
                                     kv_start, kv_end)) {
    return;
  }

  const int32_t kv_span = max(0, kv_end - kv_start);
  const int32_t live_splits = gqa_active_splits(kv_span, max_splits);
  if (live_splits <= 1) return;

  const size_t row = static_cast<size_t>(tok) * num_q_heads + qh;
  const float* lse_row = part_lse + row * max_splits;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (live_splits <= 32) {
    // Fast 1-barrier warp-0 LSE reduction when live_splits <= 32 (common case!)
    if (warp == 0) {
      const float v = (lane < live_splits) ? __ldg(lse_row + lane) : kNegInf;
      float mx = v;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      }
      if (lane == 0) s_m_max = mx;
      const float wv =
          (lane < live_splits && v > kNegInf * 0.5f && mx > kNegInf * 0.5f)
              ? __expf(v - mx)
              : 0.0f;
      float sm = wv;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_xor_sync(0xffffffffu, sm, off);
      }
      const float inv_d = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
      if (lane < live_splits) s_w[lane] = wv * inv_d;
      if (lane == 0) s_inv_denom = 1.0f;
    }
    __syncthreads();
    if (s_m_max <= kNegInf * 0.5f) {
      for (int32_t d = tid; d < kDim; d += kThreads) {
        output[row * kDim + d] = __float2half(0.0f);
      }
      return;
    }
  } else {
    float local_mx = kNegInf;
    for (int32_t s = tid; s < live_splits; s += kThreads) {
      const float v = __ldg(lse_row + s);
      s_w[s] = v;
      local_mx = fmaxf(local_mx, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_mx = fmaxf(local_mx, __shfl_xor_sync(0xffffffffu, local_mx, off));
    }
    if (lane == 0) s_wmax[warp] = local_mx;
    __syncthreads();

    if (tid == 0) {
      float mx = kNegInf;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) mx = fmaxf(mx, s_wmax[w]);
      s_m_max = mx;
    }
    __syncthreads();

    const float m_max = s_m_max;
    if (m_max <= kNegInf * 0.5f) {
      for (int32_t d = tid; d < kDim; d += kThreads) {
        output[row * kDim + d] = __float2half(0.0f);
      }
      return;
    }

    float local_sum = 0.0f;
    for (int32_t s = tid; s < live_splits; s += kThreads) {
      const float lse = s_w[s];
      const float wv = (lse > kNegInf * 0.5f) ? __expf(lse - m_max) : 0.0f;
      s_w[s] = wv;
      local_sum += wv;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    }
    if (lane == 0) s_wsum[warp] = local_sum;
    __syncthreads();

    if (tid == 0) {
      float denom = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) denom += s_wsum[w];
      s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
  }

  const float inv_denom = s_inv_denom;
  if constexpr ((kDim % 4) == 0) {
    constexpr int kVec4 = kDim / 4;
    if (tid < kVec4) {
      const int32_t d4 = tid * 4;
      const float* po_base = part_o + (row * max_splits) * kDim + d4;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int32_t s = 0; s < live_splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) {
          const float4 fv = *reinterpret_cast<const float4*>(
              po_base + static_cast<size_t>(s) * kDim);
          a0 = fmaf(w, fv.x, a0);
          a1 = fmaf(w, fv.y, a1);
          a2 = fmaf(w, fv.z, a2);
          a3 = fmaf(w, fv.w, a3);
        }
      }
      const size_t idx = row * kDim + d4;
      if (gate != nullptr) {
        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gate + idx));
        const half* gh = reinterpret_cast<const half*>(&gv);
        uint2 ov;
        half* oh = reinterpret_cast<half*>(&ov);
        oh[0] = paged_attn_apply_gate_f32(a0 * inv_denom, gh[0]);
        oh[1] = paged_attn_apply_gate_f32(a1 * inv_denom, gh[1]);
        oh[2] = paged_attn_apply_gate_f32(a2 * inv_denom, gh[2]);
        oh[3] = paged_attn_apply_gate_f32(a3 * inv_denom, gh[3]);
        *reinterpret_cast<uint2*>(output + idx) = ov;
      } else {
        uint2 ov;
        half2* oh2 = reinterpret_cast<half2*>(&ov);
        oh2[0] = __floats2half2_rn(a0 * inv_denom, a1 * inv_denom);
        oh2[1] = __floats2half2_rn(a2 * inv_denom, a3 * inv_denom);
        *reinterpret_cast<uint2*>(output + idx) = ov;
      }
    }
  } else {
    for (int32_t d = tid; d < kDim; d += kThreads) {
      const float* po_base = part_o + (row * max_splits) * kDim + d;
      float acc = 0.0f;
      for (int32_t s = 0; s < live_splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) {
          acc = fmaf(w, po_base[static_cast<size_t>(s) * kDim], acc);
        }
      }
      const float val = acc * inv_denom;
      const size_t idx = row * kDim + d;
      output[idx] = (gate != nullptr)
                        ? paged_attn_apply_gate_f32(val, __ldg(gate + idx))
                        : __float2half(val);
    }
  }
}

static bool compute_splitk_layout(void* workspace, size_t workspace_bytes,
                                  int32_t num_seqs, int32_t num_tokens,
                                  int32_t num_q_heads, int32_t num_kv_heads,
                                  int32_t head_dim, int32_t cap_kv_len,
                                  int32_t& out_max_sp, float*& out_part_lse,
                                  float*& out_part_o) {
  const bool small_g =
      (num_kv_heads > 0) && ((num_q_heads / num_kv_heads) <= 8);
  const int32_t wave_ctas =
      (head_dim == 128 || (head_dim == 256 && small_g)) ? 432 : 324;
  // Preserve 0-bit-diff batch invariance for single-sequence MTP/DFlash2 verify
  // (num_seqs == 1, num_tokens = 1..8), while avoiding wave-tail cliffs on
  // multi-stream concurrent batches (C = 4/8/16): floor to 1 or 2 full waves!
  const bool single_seq_verify = (num_seqs <= 1 && num_tokens <= 8);
  const int32_t eff_tokens = single_seq_verify ? 1 : num_tokens;
  const int32_t base_ctas =
      std::max<int32_t>(1, eff_tokens * std::max<int32_t>(1, num_kv_heads));
  const int32_t target_wave =
      (!single_seq_verify && base_ctas >= (wave_ctas / 2)) ? (2 * wave_ctas)
                                                           : wave_ctas;
  int32_t target_sp =
      single_seq_verify
          ? std::max<int32_t>(1, (wave_ctas + base_ctas - 1) / base_ctas)
          : std::max<int32_t>(1, target_wave / base_ctas);
  if (target_sp > kMaxGqaSplits) target_sp = kMaxGqaSplits;
  if (cap_kv_len > 0) {
    const int32_t cap_sp = (cap_kv_len <= 64) ? 1 : ((cap_kv_len + 31) / 32);
    target_sp = std::min(target_sp, cap_sp);
  }
  if (target_sp < 1) target_sp = 1;

  const int32_t total_rows = num_tokens * num_q_heads;
  const int32_t ref_rows =
      single_seq_verify ? (8 * num_q_heads) : total_rows;

  auto calc_fit = [&](int32_t rows) -> int32_t {
    if (workspace == nullptr || workspace_bytes == 0 || rows <= 0) return 1;
    const size_t bytes_per_sp =
        static_cast<size_t>(rows) * (static_cast<size_t>(head_dim) + 1) *
        sizeof(float);
    if (bytes_per_sp == 0) return 1;
    const size_t raw = workspace_bytes / bytes_per_sp;
    return static_cast<int32_t>(std::min<size_t>(raw, target_sp));
  };

  int32_t max_sp = calc_fit(ref_rows);
  if (max_sp < 1) max_sp = calc_fit(total_rows);
  if (max_sp < 1) max_sp = 1;

  float* part_lse = static_cast<float*>(workspace);
  const size_t lse_bytes =
      ((static_cast<size_t>(total_rows) * max_sp * sizeof(float)) + 255u) &
      ~size_t(255u);
  const size_t po_bytes =
      static_cast<size_t>(total_rows) * max_sp * head_dim * sizeof(float);
  if (max_sp > 1 &&
      (workspace == nullptr || lse_bytes + po_bytes > workspace_bytes)) {
    max_sp = 1;
  }
  out_max_sp = max_sp;
  out_part_lse = (max_sp > 1) ? part_lse : nullptr;
  out_part_o =
      (max_sp > 1)
          ? reinterpret_cast<float*>(static_cast<uint8_t*>(workspace) +
                                     lse_bytes)
          : nullptr;
  return true;
}

template <int kDim, int kHeadsPerWarp, bool kIsQsaMode>
static OnecatStatus dispatch_gqa_splitk(
    const half* q, const half* k_cache, const half* v_cache,
    const int32_t* block_table, const int32_t* seq_lens,
    const int32_t* tok_to_seq_or_qstart, const int32_t* query_positions,
    const half* gate, half* output, float* part_o, float* part_lse,
    int32_t num_seqs, int32_t num_tokens, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t sliding_window, int32_t max_dense_kv_len, float softmax_scale,
    bool is_causal, int32_t max_sp, cudaStream_t cu_stream) {
  const dim3 grid(static_cast<unsigned>(num_tokens),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(max_sp));
  if constexpr (kDim == 128 || kDim == 256 || kDim == 512) {
    const bool small_g = (num_q_heads / num_kv_heads) <= 8;
    auto launch_tc = [&](auto kEqVTag, auto kSmallGTag) {
      constexpr bool kEqV = decltype(kEqVTag)::value;
      constexpr bool kSmallG = decltype(kSmallGTag)::value;
      constexpr size_t kSmemBytes =
          sizeof(onecat::sm80::gqa_tc_detail::GqaTcSmem<kDim, kSmallG>);
      auto* kfn =
          onecat::sm80::gqa_tc_detail::gqa_decode_tc_splitk_fp16_sm80_kernel<
              kDim, kIsQsaMode, kEqV, kSmallG>;
      // Always unlock 164 KiB SMEM carveout on A100 so D=128 & D=256(kSmallG)
      // run 4 CTAs/SM (432/wave) and D=512 runs 3 CTAs/SM (324/wave).
      static bool s_attr_ok = [&]() {
        if constexpr (kSmemBytes > 48u * 1024u) {
          cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSmemBytes));
        }
        cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        return true;
      }();
      (void)s_attr_ok;
      kfn<<<grid, 128, kSmemBytes, cu_stream>>>(
          q, k_cache, v_cache, block_table, seq_lens, tok_to_seq_or_qstart,
          query_positions, gate, output, part_o, part_lse, num_seqs, num_tokens,
          max_blocks_per_seq, num_q_heads, num_kv_heads, block_size,
          sliding_window, max_dense_kv_len, softmax_scale, is_causal, max_sp);
    };
    auto dispatch_smallg = [&](auto kEqVTag) {
      if (small_g) {
        launch_tc(kEqVTag, std::true_type{});
      } else {
        launch_tc(kEqVTag, std::false_type{});
      }
    };
    if constexpr (kDim == 512 && !kIsQsaMode) {
      if (v_cache == k_cache) {
        dispatch_smallg(std::true_type{});
      } else {
        dispatch_smallg(std::false_type{});
      }
    } else {
      dispatch_smallg(std::false_type{});
    }
  } else {
    gqa_decode_splitk_fp16_sm80_kernel<kDim, kHeadsPerWarp, kIsQsaMode>
        <<<grid, 256, 0, cu_stream>>>(
            q, k_cache, v_cache, block_table, seq_lens, tok_to_seq_or_qstart,
            query_positions, gate, output, part_o, part_lse, num_seqs,
            num_tokens, max_blocks_per_seq, num_q_heads, num_kv_heads,
            block_size, sliding_window, max_dense_kv_len, softmax_scale,
            is_causal, max_sp);
  }
  OnecatStatus st = check_kernel_launch("gqa_decode_splitk_fp16_sm80");
  if (st != ONECAT_OK) return st;
  if (max_sp > 1) {
    const dim3 cgrid(static_cast<unsigned>(num_tokens),
                     static_cast<unsigned>(num_q_heads));
    constexpr int kCombThreads =
        ((kDim % 4) == 0) ? ((kDim / 4 < 32) ? 32 : (kDim / 4))
                          : ((kDim > 256) ? 256 : kDim);
    gqa_decode_splitk_combine_sm80_kernel<kDim, kIsQsaMode>
        <<<cgrid, kCombThreads, 0, cu_stream>>>(
            part_o, part_lse, seq_lens, tok_to_seq_or_qstart, query_positions,
            gate, output, num_seqs, num_tokens, num_q_heads, sliding_window,
            max_dense_kv_len, is_causal, max_sp);
    return check_kernel_launch("gqa_decode_splitk_combine_sm80");
  }
  return ONECAT_OK;
}


// ============================================================================
// 3. QSA Sparse Decode: GQA-Shared 3-Stage cp.async Split-K (FP16 KV)
//    Splits topk_pages across max_splits CTAs per (tok, kv_head) so all 8 Q
//    heads share each 16B-vectorized KV page load (8x less HBM traffic & full
//    82-SM wave occupancy on 256K Qwen4 decode). M=1..8 invariant split tree.
// ============================================================================

template <int kDim, int kHeadsPerWarp>
__global__ __launch_bounds__(256, 3) void gqa_sparse_decode_splitk_fp16_sm80_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    const half* __restrict__ q_gate, half* __restrict__ output,
    float* __restrict__ part_o, float* __restrict__ part_lse,
    int32_t num_tokens, int32_t topk_num_pages, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    float softmax_scale, int32_t min_sparse_kv_len, int32_t max_splits,
    int32_t pages_per_split, int32_t live_splits) {
  constexpr int kVecsPerTok = kDim / 8;
  constexpr int kTile = 256 / kVecsPerTok;
  constexpr int kElems = kDim / 32;
  constexpr int kStages = 3;

  alignas(16) __shared__ half s_k[kStages][kTile][kDim];
  alignas(16) __shared__ half s_v[kStages][kTile][kDim];
  __shared__ uint8_t s_valid[kStages][kTile];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || kvh >= num_kv_heads || sp >= live_splits) return;

  const int32_t seq_idx = __ldg(token_to_seq + tok);
  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  if (min_sparse_kv_len > 0 && seq_len <= min_sparse_kv_len) return;

  const int32_t q_pos = (query_positions != nullptr)
                            ? __ldg(query_positions + tok)
                            : (seq_len - 1);
  const int32_t kv_end = min(seq_len, q_pos + 1);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;

  const int32_t p_beg_idx = sp * pages_per_split;
  const int32_t p_end_idx = min(topk_num_pages, p_beg_idx + pages_per_split);

  if (kv_end <= 0 || p_beg_idx >= p_end_idx) {
    if (live_splits == 1) {
#pragma unroll
      for (int h = 0; h < kHeadsPerWarp; ++h) {
        const int32_t g_loc = warp * kHeadsPerWarp + h;
        if (g_loc < gqa_ratio) {
          const size_t q_head_idx =
              static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
          half* out_ptr = output + q_head_idx * kDim + lane * kElems;
#pragma unroll
          for (int i = 0; i < kElems; ++i) out_ptr[i] = __float2half(0.0f);
        }
      }
    } else if (lane == 0) {
#pragma unroll
      for (int h = 0; h < kHeadsPerWarp; ++h) {
        const int32_t g_loc = warp * kHeadsPerWarp + h;
        if (g_loc < gqa_ratio) {
          const size_t q_head_idx =
              static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
          part_lse[q_head_idx * max_splits + sp] = kNegInf;
        }
      }
    }
    return;
  }

  float qr[kHeadsPerWarp][kElems];
  float or_reg[kHeadsPerWarp][kElems];
  float m_i[kHeadsPerWarp];
  float l_i[kHeadsPerWarp];
  bool active_h[kHeadsPerWarp];
  bool warp_active = false;

#pragma unroll
  for (int h = 0; h < kHeadsPerWarp; ++h) {
    const int32_t g_loc = warp * kHeadsPerWarp + h;
    active_h[h] = (g_loc < gqa_ratio);
    warp_active = warp_active || active_h[h];
    m_i[h] = kNegInf;
    l_i[h] = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      qr[h][i] = 0.0f;
      or_reg[h][i] = 0.0f;
    }
    if (active_h[h]) {
      const size_t q_head_idx =
          static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
      load_gmem_half_vec<kElems>(q + q_head_idx * kDim, lane, qr[h],
                                 softmax_scale);
    }
  }

  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const int32_t* tp = topk_pages + static_cast<size_t>(tok) * topk_num_pages;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
  const int32_t bs_mask = block_size - 1;

  const int32_t t_load = tid / kVecsPerTok;
  const int32_t v_load = tid & (kVecsPerTok - 1);
  const int32_t tok_cnt = (p_end_idx - p_beg_idx) * block_size;
  const int32_t n_tiles = (tok_cnt + kTile - 1) / kTile;

  auto issue_tile = [&](int32_t tile_idx, int stage) {
    const int32_t s_off = tile_idx * kTile + t_load;
    uint8_t valid = 0u;
    if (s_off < tok_cnt) {
      const int32_t p_rel = bs_pow2 ? (s_off >> bs_shift) : (s_off / block_size);
      const int32_t boff = bs_pow2 ? (s_off & bs_mask) : (s_off % block_size);
      const int32_t lpage = __ldg(tp + (p_beg_idx + p_rel));
      if (lpage >= 0 && lpage < max_blocks_per_seq) {
        const int32_t pblk = __ldg(bt + lpage);
        const int32_t pos = lpage * block_size + boff;
        if (pblk >= 0 && pos < kv_end) {
          valid = 1u;
          const size_t kv_base =
              ((static_cast<size_t>(pblk) * block_size + boff) * num_kv_heads +
               kvh) *
              kDim;
          const int32_t col = v_load * 8;
          cp_async16_cg(&s_k[stage][t_load][col], k_cache + kv_base + col);
          cp_async16_cg(&s_v[stage][t_load][col], v_cache + kv_base + col);
        }
      }
    }
    if (v_load == 0) s_valid[stage][t_load] = valid;
    cp_async_commit();
  };

  issue_tile(0, 0);
  if (n_tiles > 1) issue_tile(1, 1);

  int cur = 0;
  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    if (ti + 2 < n_tiles) {
      int st_nxt = cur + 2;
      if (st_nxt >= kStages) st_nxt -= kStages;
      issue_tile(ti + 2, st_nxt);
      cp_async_wait<2>();
    } else if (ti + 1 < n_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t t_lim = min(kTile, tok_cnt - ti * kTile);
    if (warp_active) {
      int32_t t = 0;
      for (; t + 3 < t_lim; t += 4) {
        const uint8_t v0 = s_valid[cur][t + 0];
        const uint8_t v1 = s_valid[cur][t + 1];
        const uint8_t v2 = s_valid[cur][t + 2];
        const uint8_t v3 = s_valid[cur][t + 3];
        if ((v0 & v1 & v2 & v3) != 0u) {
          float sc0[kHeadsPerWarp], sc1[kHeadsPerWarp];
          float sc2[kHeadsPerWarp], sc3[kHeadsPerWarp];
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
            sc0[h] = 0.0f; sc1[h] = 0.0f; sc2[h] = 0.0f; sc3[h] = 0.0f;
          }
          {
            float kf[kElems];
            load_smem_half_vec<kElems>(s_k[cur][t + 0], lane, kf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) sc0[h] = fmaf(qr[h][i], kf[i], sc0[h]);
            load_smem_half_vec<kElems>(s_k[cur][t + 1], lane, kf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) sc1[h] = fmaf(qr[h][i], kf[i], sc1[h]);
            load_smem_half_vec<kElems>(s_k[cur][t + 2], lane, kf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) sc2[h] = fmaf(qr[h][i], kf[i], sc2[h]);
            load_smem_half_vec<kElems>(s_k[cur][t + 3], lane, kf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) sc3[h] = fmaf(qr[h][i], kf[i], sc3[h]);
          }
          float p0[kHeadsPerWarp], p1[kHeadsPerWarp];
          float p2[kHeadsPerWarp], p3[kHeadsPerWarp];
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
            warp_reduce_sum4(sc0[h], sc1[h], sc2[h], sc3[h]);
            const float m_blk = fmaxf(fmaxf(sc0[h], sc1[h]), fmaxf(sc2[h], sc3[h]));
            const float m_new = fmaxf(m_i[h], m_blk);
            const float eo = (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
            p0[h] = __expf(sc0[h] - m_new);
            p1[h] = __expf(sc1[h] - m_new);
            p2[h] = __expf(sc2[h] - m_new);
            p3[h] = __expf(sc3[h] - m_new);
            l_i[h] = l_i[h] * eo + ((p0[h] + p1[h]) + (p2[h] + p3[h]));
            m_i[h] = m_new;
#pragma unroll
            for (int i = 0; i < kElems; ++i) or_reg[h][i] *= eo;
          }
          {
            float vf[kElems];
            load_smem_half_vec<kElems>(s_v[cur][t + 0], lane, vf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) or_reg[h][i] = fmaf(p0[h], vf[i], or_reg[h][i]);
            load_smem_half_vec<kElems>(s_v[cur][t + 1], lane, vf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) or_reg[h][i] = fmaf(p1[h], vf[i], or_reg[h][i]);
            load_smem_half_vec<kElems>(s_v[cur][t + 2], lane, vf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) or_reg[h][i] = fmaf(p2[h], vf[i], or_reg[h][i]);
            load_smem_half_vec<kElems>(s_v[cur][t + 3], lane, vf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
              for (int i = 0; i < kElems; ++i) or_reg[h][i] = fmaf(p3[h], vf[i], or_reg[h][i]);
          }
        } else if ((v0 | v1 | v2 | v3) != 0u) {
          for (int k = 0; k < 4; ++k) {
            if (!s_valid[cur][t + k]) continue;
            float kf[kElems], vf[kElems];
            load_smem_half_vec<kElems>(s_k[cur][t + k], lane, kf);
            load_smem_half_vec<kElems>(s_v[cur][t + k], lane, vf);
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h) {
              float dot = 0.0f;
#pragma unroll
              for (int i = 0; i < kElems; ++i) dot = fmaf(qr[h][i], kf[i], dot);
#pragma unroll
              for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
              const float m_new = fmaxf(m_i[h], dot);
              const float eo = (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
              const float p = __expf(dot - m_new);
              l_i[h] = l_i[h] * eo + p;
              m_i[h] = m_new;
#pragma unroll
              for (int i = 0; i < kElems; ++i)
                or_reg[h][i] = fmaf(p, vf[i], or_reg[h][i] * eo);
            }
          }
        }
      }
      for (; t < t_lim; ++t) {
        if (!s_valid[cur][t]) continue;
        float kf[kElems], vf[kElems];
        load_smem_half_vec<kElems>(s_k[cur][t], lane, kf);
        load_smem_half_vec<kElems>(s_v[cur][t], lane, vf);
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < kElems; ++i) dot = fmaf(qr[h][i], kf[i], dot);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
          const float m_new = fmaxf(m_i[h], dot);
          const float eo = (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
          const float p = __expf(dot - m_new);
          l_i[h] = l_i[h] * eo + p;
          m_i[h] = m_new;
#pragma unroll
          for (int i = 0; i < kElems; ++i)
            or_reg[h][i] = fmaf(p, vf[i], or_reg[h][i] * eo);
        }
      }
    }
    __syncthreads();
    cur = (cur + 1 == kStages) ? 0 : (cur + 1);
  }

  if (!warp_active) return;

#pragma unroll
  for (int h = 0; h < kHeadsPerWarp; ++h) {
    if (!active_h[h]) continue;
    const int32_t g_loc = warp * kHeadsPerWarp + h;
    const size_t q_head_idx =
        static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
    if (live_splits == 1) {
      const float inv_l = (l_i[h] > 0.0f) ? (1.0f / l_i[h]) : 0.0f;
      half* out_ptr = output + q_head_idx * kDim + lane * kElems;
      const half* g_ptr = (q_gate != nullptr)
                              ? (q_gate + q_head_idx * kDim + lane * kElems)
                              : nullptr;
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float val = or_reg[h][i] * inv_l;
        out_ptr[i] = (g_ptr != nullptr)
                         ? paged_attn_apply_gate_f32(val, __ldg(g_ptr + i))
                         : __float2half(val);
      }
    } else if (l_i[h] > 0.0f) {
      const float inv_l = 1.0f / l_i[h];
      if (lane == 0) {
        part_lse[q_head_idx * max_splits + sp] = m_i[h] + logf(l_i[h]);
      }
      float* po_row = part_o + (q_head_idx * max_splits + sp) * kDim;
      store_part_o_vec<kElems>(po_row, lane, or_reg[h], inv_l);
    } else {
      if (lane == 0) {
        part_lse[q_head_idx * max_splits + sp] = kNegInf;
      }
    }
  }
}

template <int kDim>
__global__ __launch_bounds__(256, 4) void gqa_sparse_decode_splitk_combine_sm80_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_lse,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, const half* __restrict__ q_gate,
    half* __restrict__ output, int32_t num_tokens, int32_t num_q_heads,
    int32_t min_sparse_kv_len, int32_t max_splits, int32_t live_splits) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || qh >= num_q_heads || d >= kDim) return;

  const int32_t seq_idx = __ldg(token_to_seq + tok);
  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  if (min_sparse_kv_len > 0 && seq_len <= min_sparse_kv_len) return;

  const size_t row = static_cast<size_t>(tok) * num_q_heads + qh;
  const float* lse_row = part_lse + row * max_splits;

  __shared__ float s_w[kMaxGqaSplits];
  __shared__ float s_inv_denom;
  if (d == 0) {
    float max_lse = kNegInf;
    for (int32_t s = 0; s < live_splits; ++s) {
      const float v = __ldg(lse_row + s);
      if (v > max_lse) max_lse = v;
    }
    float denom = 0.0f;
    if (max_lse > kNegInf * 0.5f) {
      for (int32_t s = 0; s < live_splits; ++s) {
        const float v = __ldg(lse_row + s);
        const float w = (v > kNegInf * 0.5f) ? __expf(v - max_lse) : 0.0f;
        s_w[s] = w;
        denom += w;
      }
    } else {
      for (int32_t s = 0; s < live_splits; ++s) s_w[s] = 0.0f;
    }
    s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }
  __syncthreads();

  const float inv_denom = s_inv_denom;
  const float* po_base = part_o + (row * max_splits) * kDim + d;
  float acc = 0.0f;
  for (int32_t s = 0; s < live_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      acc = fmaf(w, po_base[static_cast<size_t>(s) * kDim], acc);
    }
  }
  const float val = acc * inv_denom;
  const size_t idx = row * kDim + d;
  output[idx] = (q_gate != nullptr)
                    ? paged_attn_apply_gate_f32(val, __ldg(q_gate + idx))
                    : __float2half(val);
}

}  // namespace

namespace onecat::sm80::attn_detail {

OnecatStatus launch_gqa_paged_decode_fp16_sm80(const OnecatPagedAttnDesc* desc,
                                               const void* gate,
                                               cudaStream_t cu_stream) {
  if (!desc || desc->kv_codec != ONECAT_KV_FP16) return ONECAT_ERR_UNSUPPORTED;
  if (desc->num_kv_heads <= 0 || desc->num_q_heads <= 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((desc->num_q_heads % desc->num_kv_heads) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t gqa = desc->num_q_heads / desc->num_kv_heads;
  if (gqa < 2 || gqa > 16) return ONECAT_ERR_UNSUPPORTED;
  if (desc->head_dim != 64 && desc->head_dim != 128 &&
      desc->head_dim != 256 && desc->head_dim != 512) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) != 0)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  int32_t cap_kv = desc->max_kv_len;
  if (desc->sliding_window > 0 &&
      (cap_kv <= 0 || desc->sliding_window < cap_kv)) {
    cap_kv = desc->sliding_window;
  }
  int32_t max_sp = 1;
  float* part_lse = nullptr;
  float* part_o = nullptr;
  compute_splitk_layout(desc->workspace, desc->workspace_bytes, desc->num_seqs,
                        desc->num_tokens, desc->num_q_heads, desc->num_kv_heads,
                        desc->head_dim, cap_kv, max_sp, part_lse, part_o);

  const half* q = static_cast<const half*>(desc->q);
  const half* k = static_cast<const half*>(desc->k_cache);
  const half* v = static_cast<const half*>(desc->v_cache);
  const half* g = static_cast<const half*>(gate);
  half* out = static_cast<half*>(desc->output);

  if (desc->head_dim == 512) {
    return dispatch_gqa_splitk<512, 1, false>(
        q, k, v, desc->block_table, desc->seq_lens, desc->query_start_loc,
        nullptr, g, out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
        desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
        desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
        desc->is_causal, max_sp, cu_stream);
  }
  if (desc->head_dim == 256) {
    return dispatch_gqa_splitk<256, 1, false>(
        q, k, v, desc->block_table, desc->seq_lens, desc->query_start_loc,
        nullptr, g, out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
        desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
        desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
        desc->is_causal, max_sp, cu_stream);
  }
  if (desc->head_dim == 128) {
    if (gqa <= 8) {
      return dispatch_gqa_splitk<128, 1, false>(
          q, k, v, desc->block_table, desc->seq_lens, desc->query_start_loc,
          nullptr, g, out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
          desc->is_causal, max_sp, cu_stream);
    }
    return dispatch_gqa_splitk<128, 2, false>(
        q, k, v, desc->block_table, desc->seq_lens, desc->query_start_loc,
        nullptr, g, out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
        desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
        desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
        desc->is_causal, max_sp, cu_stream);
  }
  if (gqa <= 8) {
    return dispatch_gqa_splitk<64, 1, false>(
        q, k, v, desc->block_table, desc->seq_lens, desc->query_start_loc,
        nullptr, g, out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
        desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
        desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
        desc->is_causal, max_sp, cu_stream);
  }
  return dispatch_gqa_splitk<64, 2, false>(
      q, k, v, desc->block_table, desc->seq_lens, desc->query_start_loc,
      nullptr, g, out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
      desc->is_causal, max_sp, cu_stream);
}

OnecatStatus launch_qsa_dense_decode_gqa_splitk_sm80(
    const OnecatQsaDenseDecodeDesc* desc, cudaStream_t cu_stream) {
  if (!desc || desc->num_kv_heads <= 0 || desc->num_q_heads <= 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((desc->num_q_heads % desc->num_kv_heads) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t gqa = desc->num_q_heads / desc->num_kv_heads;
  if (gqa < 2 || gqa > 8) return ONECAT_ERR_UNSUPPORTED;
  if (((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) != 0)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  int32_t max_sp = 1;
  float* part_lse = nullptr;
  float* part_o = nullptr;
  compute_splitk_layout(desc->workspace, desc->workspace_bytes, desc->num_seqs,
                        desc->num_tokens, desc->num_q_heads, desc->num_kv_heads,
                        256, desc->max_dense_kv_len, max_sp, part_lse, part_o);
  if (max_sp <= 1) return ONECAT_ERR_UNSUPPORTED;

  return dispatch_gqa_splitk<256, 1, true>(
      static_cast<const half*>(desc->q),
      static_cast<const half*>(desc->k_cache),
      static_cast<const half*>(desc->v_cache), desc->block_table,
      desc->seq_lens, desc->token_to_seq, desc->query_positions,
      static_cast<const half*>(desc->q_gate), static_cast<half*>(desc->output),
      part_o, part_lse, desc->num_seqs, desc->num_tokens,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->block_size, 0, desc->max_dense_kv_len, desc->softmax_scale, true,
      max_sp, cu_stream);
}


OnecatStatus launch_qsa_sparse_decode_gqa_splitk_sm80(
    const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, cudaStream_t cu_stream) {
  if (!desc || desc->kv_codec != ONECAT_KV_FP16) return ONECAT_ERR_UNSUPPORTED;
  if (desc->num_kv_heads <= 0 || desc->num_q_heads <= 0 ||
      desc->topk_num_pages <= 0 || desc->block_size <= 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((desc->num_q_heads % desc->num_kv_heads) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t gqa = desc->num_q_heads / desc->num_kv_heads;
  if (gqa < 2 || gqa > 8) return ONECAT_ERR_UNSUPPORTED;
  if (desc->head_dim != 256 && desc->head_dim != 128) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) != 0)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t cap_kv = desc->topk_num_pages * desc->block_size;
  int32_t max_sp = 1;
  float* part_lse = nullptr;
  float* part_o = nullptr;
  compute_splitk_layout(desc->workspace, desc->workspace_bytes, desc->num_seqs,
                        desc->num_tokens, desc->num_q_heads, desc->num_kv_heads,
                        desc->head_dim, cap_kv, max_sp, part_lse, part_o);
  max_sp = std::min(max_sp, desc->topk_num_pages);
  if (max_sp < 1) max_sp = 1;
  const int32_t pages_per_split = (desc->topk_num_pages + max_sp - 1) / max_sp;
  const int32_t live_splits =
      (desc->topk_num_pages + pages_per_split - 1) / pages_per_split;

  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_kv_heads),
                  static_cast<unsigned>(live_splits));
  if (desc->head_dim == 256) {
    gqa_sparse_decode_splitk_fp16_sm80_kernel<256, 1>
        <<<grid, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->q),
            static_cast<const half*>(desc->k_cache),
            static_cast<const half*>(desc->v_cache), desc->block_table,
            desc->topk_pages, desc->token_to_seq, desc->seq_lens,
            desc->query_positions, static_cast<const half*>(q_gate),
            static_cast<half*>(desc->output), part_o, part_lse,
            desc->num_tokens, desc->topk_num_pages, desc->max_blocks_per_seq,
            desc->num_q_heads, desc->num_kv_heads, desc->block_size,
            desc->softmax_scale, min_sparse_kv_len, max_sp, pages_per_split,
            live_splits);
  } else {
    gqa_sparse_decode_splitk_fp16_sm80_kernel<128, 1>
        <<<grid, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->q),
            static_cast<const half*>(desc->k_cache),
            static_cast<const half*>(desc->v_cache), desc->block_table,
            desc->topk_pages, desc->token_to_seq, desc->seq_lens,
            desc->query_positions, static_cast<const half*>(q_gate),
            static_cast<half*>(desc->output), part_o, part_lse,
            desc->num_tokens, desc->topk_num_pages, desc->max_blocks_per_seq,
            desc->num_q_heads, desc->num_kv_heads, desc->block_size,
            desc->softmax_scale, min_sparse_kv_len, max_sp, pages_per_split,
            live_splits);
  }
  OnecatStatus st = check_kernel_launch("gqa_sparse_decode_splitk_fp16_sm80");
  if (st != ONECAT_OK) return st;

  if (live_splits > 1) {
    const dim3 cgrid(static_cast<unsigned>(desc->num_tokens),
                     static_cast<unsigned>(desc->num_q_heads));
    if (desc->head_dim == 256) {
      gqa_sparse_decode_splitk_combine_sm80_kernel<256>
          <<<cgrid, 256, 0, cu_stream>>>(
              part_o, part_lse, desc->token_to_seq, desc->seq_lens,
              static_cast<const half*>(q_gate), static_cast<half*>(desc->output),
              desc->num_tokens, desc->num_q_heads, min_sparse_kv_len, max_sp,
              live_splits);
    } else {
      gqa_sparse_decode_splitk_combine_sm80_kernel<128>
          <<<cgrid, 128, 0, cu_stream>>>(
              part_o, part_lse, desc->token_to_seq, desc->seq_lens,
              static_cast<const half*>(q_gate), static_cast<half*>(desc->output),
              desc->num_tokens, desc->num_q_heads, min_sparse_kv_len, max_sp,
              live_splits);
    }
    return check_kernel_launch("gqa_sparse_decode_splitk_combine_sm80");
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm80::attn_detail

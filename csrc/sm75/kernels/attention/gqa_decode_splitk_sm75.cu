// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 GQA-Shared Split-K FlashDecoding
// (FP16 / FP8 / INT8 / TQ4-NC KV, D=64/128/256):
//   - Adaptive 68-SM Split-K via device_sm_count_cached (up to 272 splits)
//   - M=1..8 invariant split tree -> bit-exact Base == MTP / DFlash2 verify
//   - Streaming __ldcs KV loads + register-prefetched SMEM tile overlap (8.5 KiB)
//   - 4-token batched online softmax with interleaved warp reductions
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.

#include "onecat/ops_attention.h"

#include "kernels/attention/gqa_grouped_sm75.h"
#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/attention/tq4_nc_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm75::check_kernel_launch;
using onecat::sm75::device_sm_count_cached;
using onecat::sm75::fast_exp2_f32;
using onecat::sm75::int8x4_to_h2x2;
using onecat::sm75::ld_global_cs_u2;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::warp_reduce_sum;

constexpr int32_t kMaxGqaSplits = 272;  // 4 * 68 SMs on RTX 2080 Ti (SM75)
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

template <OnecatKvCodec kCodec>
static __device__ __forceinline__ uint4 fetch_kv_vec8_streaming(
    const void* __restrict__ cache, size_t th_idx, int32_t col, int32_t kDim) {
  const size_t elem_off = th_idx * static_cast<size_t>(kDim) + col;
  if constexpr (kCodec == ONECAT_KV_FP16) {
    return ld_global_cs_u4(static_cast<const half*>(cache) + elem_off);
  } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    const uint2 q8 =
        ld_global_cs_u2(static_cast<const int8_t*>(cache) + elem_off);
    uint4 out;
    int8x4_to_h2x2(q8.x, out.x, out.y);
    int8x4_to_h2x2(q8.y, out.z, out.w);
    return out;
  } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
    const uint2 q8 =
        ld_global_cs_u2(static_cast<const uint8_t*>(cache) + elem_off);
    return make_uint4(e4m3x2_to_half2_div256(q8.x, 0x4140u),
                      e4m3x2_to_half2_div256(q8.x, 0x4342u),
                      e4m3x2_to_half2_div256(q8.y, 0x4140u),
                      e4m3x2_to_half2_div256(q8.y, 0x4342u));
  } else {
    // ONECAT_KV_TQ4_NC
    const uint32_t raw = __ldcs(reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(cache) + (elem_off >> 1)));
    uint2 lo, hi;
    onecat::tq4::decode8_h8_unit_half2(raw, lo, hi);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
}

template <OnecatKvCodec kCodec>
static __device__ __forceinline__ float fetch_kv_scale(
    const float* __restrict__ scales, size_t th_idx) {
  if constexpr (kCodec == ONECAT_KV_FP16) {
    (void)scales;
    (void)th_idx;
    return 1.0f;
  } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
    const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
    return sc * 256.0f;
  } else {
    return (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
  }
}

template <bool kIsQsaMode, bool kRowWindow>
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
    if constexpr (kRowWindow) {
      visible_kv_range(seq_len - q_len + q_off, seq_len, sliding_window, is_causal,
                       kv_start, kv_end);
    }
    return true;
  }
}

// ============================================================================
// 1. GQA-Shared Streaming Split-K FlashDecoding Kernel (FP16/FP8/INT8/TQ4)
//    Grid: (num_tokens, num_kv_heads, max_splits), Block: 256 (8 warps)
//    SMEM: 8.5 KiB/CTA -> 2-3 CTAs/SM on RTX 2080 Ti (68 SMs, 616 GB/s GDDR6).
//    Software-pipelined __ldcs register prefetch overlaps GDDR6 latency with
//    4-token batched online softmax.
// ============================================================================

template <int kDim, int kHeadsPerWarp, bool kIsQsaMode, OnecatKvCodec kCodec,
          bool kRowWindow>
__global__ __launch_bounds__(256, 2) void gqa_decode_splitk_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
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
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;

  // Register-prefetched single-buffered SMEM (8.5 KiB -> 4 CTAs/SM <= 64 KiB!)
  alignas(16) __shared__ half s_k[kTile][kDim];
  alignas(16) __shared__ half s_v[kTile][kDim];
  __shared__ float s_ks[kTile];
  __shared__ float s_vs[kTile];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;

  int32_t seq_idx = 0, kv_start = 0, kv_end = 0;
  if (!resolve_kv_window<kIsQsaMode, kRowWindow>(tok, seq_lens, tok_to_seq_or_qstart,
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
                                 softmax_scale * kLog2e);
    }
  }

  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
  const int32_t bs_mask = block_size - 1;

  const int32_t t_load = tid / kVecsPerTok;
  const int32_t v_load = tid & (kVecsPerTok - 1);
  const int32_t col = v_load * 8;
  const int32_t tok_cnt = pos_end - pos_beg;
  const int32_t n_tiles = (tok_cnt + kTile - 1) / kTile;

  auto prefetch_tile = [&](int32_t tile_idx, uint4& rk, uint4& rv, float& rks,
                           float& rvs) {
    const int32_t pos = pos_beg + tile_idx * kTile + t_load;
    if (pos < pos_end) {
      const int32_t bidx = bs_pow2 ? (pos >> bs_shift) : (pos / block_size);
      const int32_t boff = bs_pow2 ? (pos & bs_mask) : (pos % block_size);
      const int32_t blk = __ldg(bt + bidx);
      const size_t th_idx =
          (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;
      rk = fetch_kv_vec8_streaming<kCodec>(k_cache, th_idx, col, kDim);
      rv = fetch_kv_vec8_streaming<kCodec>(v_cache, th_idx, col, kDim);
      if constexpr (kCodec != ONECAT_KV_FP16) {
        if (v_load == 0) {
          rks = fetch_kv_scale<kCodec>(k_scales, th_idx);
          rvs = fetch_kv_scale<kCodec>(v_scales, th_idx);
        }
      }
    }
  };

  auto commit_tile = [&](const uint4& rk, const uint4& rv, float rks,
                         float rvs) {
    *reinterpret_cast<uint4*>(&s_k[t_load][col]) = rk;
    *reinterpret_cast<uint4*>(&s_v[t_load][col]) = rv;
    if constexpr (kCodec != ONECAT_KV_FP16) {
      if (v_load == 0) {
        s_ks[t_load] = rks;
        s_vs[t_load] = rvs;
      }
    }
  };

  uint4 pk = make_uint4(0u, 0u, 0u, 0u);
  uint4 pv = make_uint4(0u, 0u, 0u, 0u);
  float pks = 1.0f, pvs = 1.0f;
  prefetch_tile(0, pk, pv, pks, pvs);
  commit_tile(pk, pv, pks, pvs);
  __syncthreads();

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    if (ti + 1 < n_tiles) {
      prefetch_tile(ti + 1, pk, pv, pks, pvs);
    }

    const int32_t t_lim = min(kTile, pos_end - (pos_beg + ti * kTile));
    if (warp_active) {
      int32_t t = 0;
      for (; t + 3 < t_lim; t += 4) {
        float sc0[kHeadsPerWarp], sc1[kHeadsPerWarp];
        float sc2[kHeadsPerWarp], sc3[kHeadsPerWarp];
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          sc0[h] = 0.0f; sc1[h] = 0.0f; sc2[h] = 0.0f; sc3[h] = 0.0f;
        }
        {
          float kf[kElems];
          load_smem_half_vec<kElems>(s_k[t + 0], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i) sc0[h] = fmaf(qr[h][i], kf[i], sc0[h]);
          load_smem_half_vec<kElems>(s_k[t + 1], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i) sc1[h] = fmaf(qr[h][i], kf[i], sc1[h]);
          load_smem_half_vec<kElems>(s_k[t + 2], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i) sc2[h] = fmaf(qr[h][i], kf[i], sc2[h]);
          load_smem_half_vec<kElems>(s_k[t + 3], lane, kf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i) sc3[h] = fmaf(qr[h][i], kf[i], sc3[h]);
        }

        const float ks0 = (kCodec != ONECAT_KV_FP16) ? s_ks[t + 0] : 1.0f;
        const float ks1 = (kCodec != ONECAT_KV_FP16) ? s_ks[t + 1] : 1.0f;
        const float ks2 = (kCodec != ONECAT_KV_FP16) ? s_ks[t + 2] : 1.0f;
        const float ks3 = (kCodec != ONECAT_KV_FP16) ? s_ks[t + 3] : 1.0f;
        const float vs0 = (kCodec != ONECAT_KV_FP16) ? s_vs[t + 0] : 1.0f;
        const float vs1 = (kCodec != ONECAT_KV_FP16) ? s_vs[t + 1] : 1.0f;
        const float vs2 = (kCodec != ONECAT_KV_FP16) ? s_vs[t + 2] : 1.0f;
        const float vs3 = (kCodec != ONECAT_KV_FP16) ? s_vs[t + 3] : 1.0f;

        float p0[kHeadsPerWarp], p1[kHeadsPerWarp];
        float p2[kHeadsPerWarp], p3[kHeadsPerWarp];
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          warp_reduce_sum4(sc0[h], sc1[h], sc2[h], sc3[h]);
          if constexpr (kCodec != ONECAT_KV_FP16) {
            sc0[h] *= ks0; sc1[h] *= ks1; sc2[h] *= ks2; sc3[h] *= ks3;
          }
          const float m_blk =
              fmaxf(fmaxf(sc0[h], sc1[h]), fmaxf(sc2[h], sc3[h]));
          const float m_new = fmaxf(m_i[h], m_blk);
          const float eo =
              (m_i[h] > kNegInf * 0.5f) ? fast_exp2_f32(m_i[h] - m_new) : 0.0f;
          const float e0 = fast_exp2_f32(sc0[h] - m_new);
          const float e1 = fast_exp2_f32(sc1[h] - m_new);
          const float e2 = fast_exp2_f32(sc2[h] - m_new);
          const float e3 = fast_exp2_f32(sc3[h] - m_new);
          l_i[h] = l_i[h] * eo + ((e0 + e1) + (e2 + e3));
          m_i[h] = m_new;
          p0[h] = (kCodec != ONECAT_KV_FP16) ? (e0 * vs0) : e0;
          p1[h] = (kCodec != ONECAT_KV_FP16) ? (e1 * vs1) : e1;
          p2[h] = (kCodec != ONECAT_KV_FP16) ? (e2 * vs2) : e2;
          p3[h] = (kCodec != ONECAT_KV_FP16) ? (e3 * vs3) : e3;
#pragma unroll
          for (int i = 0; i < kElems; ++i) or_reg[h][i] *= eo;
        }

        {
          float vf[kElems];
          load_smem_half_vec<kElems>(s_v[t + 0], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p0[h], vf[i], or_reg[h][i]);
          load_smem_half_vec<kElems>(s_v[t + 1], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p1[h], vf[i], or_reg[h][i]);
          load_smem_half_vec<kElems>(s_v[t + 2], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p2[h], vf[i], or_reg[h][i]);
          load_smem_half_vec<kElems>(s_v[t + 3], lane, vf);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h)
#pragma unroll
            for (int i = 0; i < kElems; ++i)
              or_reg[h][i] = fmaf(p3[h], vf[i], or_reg[h][i]);
        }
      }

      for (; t < t_lim; ++t) {
        float kf[kElems];
        float vf[kElems];
        load_smem_half_vec<kElems>(s_k[t], lane, kf);
        load_smem_half_vec<kElems>(s_v[t], lane, vf);
        const float ks = (kCodec != ONECAT_KV_FP16) ? s_ks[t] : 1.0f;
        const float vs = (kCodec != ONECAT_KV_FP16) ? s_vs[t] : 1.0f;
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          if (active_h[h]) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kElems; ++i) dot = fmaf(qr[h][i], kf[i], dot);
            const float sc =
                (kCodec != ONECAT_KV_FP16) ? (warp_reduce_sum(dot) * ks)
                                           : warp_reduce_sum(dot);
            const float m_new = fmaxf(m_i[h], sc);
            const float eo =
                (m_i[h] > kNegInf * 0.5f) ? fast_exp2_f32(m_i[h] - m_new)
                                          : 0.0f;
            const float e = fast_exp2_f32(sc - m_new);
            l_i[h] = l_i[h] * eo + e;
            m_i[h] = m_new;
            const float pv_sc = (kCodec != ONECAT_KV_FP16) ? (e * vs) : e;
#pragma unroll
            for (int i = 0; i < kElems; ++i) {
              or_reg[h][i] = fmaf(pv_sc, vf[i], or_reg[h][i] * eo);
            }
          }
        }
      }
    }

    if (ti + 1 < n_tiles) {
      __syncthreads();
      commit_tile(pk, pv, pks, pvs);
      __syncthreads();
    }
  }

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
        part_lse[slot] =
            (l_i[h] > 0.0f) ? (m_i[h] * kLn2 + __logf(l_i[h])) : kNegInf;
      }
      store_part_o_vec<kElems>(part_o + slot * kDim, lane, or_reg[h], inv_l);
    }
  }
}

// ============================================================================
// 2. Low-Latency Split-K Combine Kernel (SMEM LSE/Weights, <= 2.2 KiB SMEM)
// ============================================================================

template <int kDim, bool kIsQsaMode, bool kRowWindow>
__global__ __launch_bounds__(kDim, (kDim == 256) ? 2 : 4)
void gqa_decode_splitk_combine_sm75_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tok_to_seq_or_qstart,
    const int32_t* __restrict__ query_positions, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t num_tokens,
    int32_t num_q_heads, int32_t sliding_window, int32_t max_dense_kv_len,
    bool is_causal, int32_t max_splits) {
  __shared__ float s_lse[kMaxGqaSplits];
  __shared__ float s_w[kMaxGqaSplits];
  __shared__ float s_m_max;
  __shared__ float s_inv_denom;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || qh >= num_q_heads || d >= kDim) return;

  int32_t seq_idx = 0, kv_start = 0, kv_end = 0;
  if (!resolve_kv_window<kIsQsaMode, kRowWindow>(tok, seq_lens, tok_to_seq_or_qstart,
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

  for (int32_t s = d; s < live_splits; s += kDim) {
    s_lse[s] = __ldg(lse_row + s);
  }
  __syncthreads();

  if (d == 0) {
    float mx = kNegInf;
    for (int32_t s = 0; s < live_splits; ++s) mx = fmaxf(mx, s_lse[s]);
    s_m_max = mx;
  }
  __syncthreads();

  const float m_max = s_m_max;
  if (m_max <= kNegInf * 0.5f) {
    output[row * kDim + d] = __float2half(0.0f);
    return;
  }

  for (int32_t s = d; s < live_splits; s += kDim) {
    const float lse = s_lse[s];
    s_w[s] = (lse > kNegInf * 0.5f) ? __expf(lse - m_max) : 0.0f;
  }
  __syncthreads();

  if (d == 0) {
    float denom = 0.0f;
    for (int32_t s = 0; s < live_splits; ++s) denom += s_w[s];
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
  output[idx] = (gate != nullptr)
                    ? paged_attn_apply_gate_f32(val, __ldg(gate + idx))
                    : __float2half(val);
}

static bool compute_splitk_layout(void* workspace, size_t workspace_bytes,
                                  int32_t num_tokens, int32_t num_q_heads,
                                  int32_t num_kv_heads, int32_t head_dim,
                                  int32_t cap_kv_len, int32_t dev_id,
                                  int32_t& out_max_sp, float*& out_part_lse,
                                  float*& out_part_o) {
  const int32_t sms = device_sm_count_cached(dev_id);
  int32_t target_sp = sms * 3;
  if (num_kv_heads == 2) {
    target_sp = (sms * 3) / 2;
  } else if (num_kv_heads <= 4 && num_kv_heads > 2) {
    target_sp = sms;
  } else if (num_kv_heads > 4) {
    target_sp = std::max(1, sms / 2);
  }
  if (target_sp > kMaxGqaSplits) target_sp = kMaxGqaSplits;
  if (cap_kv_len > 0) {
    const int32_t cap_sp = (cap_kv_len <= 64) ? 1 : ((cap_kv_len + 31) / 32);
    target_sp = std::min(target_sp, cap_sp);
  }
  if (target_sp < 1) target_sp = 1;

  // M=1..8 invariant split count -> bit-exact Base == MTP / DFlash2 verify.
  const int32_t total_rows = num_tokens * num_q_heads;
  const int32_t ref_rows =
      (num_tokens <= 8) ? (8 * num_q_heads) : total_rows;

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

#include "kernels/attention/gqa_decode_tc_sm75.cuh"

template <int kDim, int kHeadsPerWarp, bool kIsQsaMode, OnecatKvCodec kCodec,
          bool kRowWindow>
static OnecatStatus launch_gqa_splitk(
    const half* q, const void* k_cache, const void* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* block_table,
    const int32_t* seq_lens, const int32_t* tok_to_seq_or_qstart,
    const int32_t* query_positions, const half* gate, half* output,
    float* part_o, float* part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, int32_t max_dense_kv_len,
    float softmax_scale, bool is_causal, int32_t max_sp,
    cudaStream_t cu_stream) {
  const dim3 grid(static_cast<unsigned>(num_tokens),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(max_sp));
  OnecatStatus st = ONECAT_OK;
  if constexpr (kDim == 128 && kHeadsPerWarp == 2) {
    gqa_decode_tc_d128_sm75_kernel<kIsQsaMode, kCodec, kRowWindow>
        <<<grid, 64, 0, cu_stream>>>(
            q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
            tok_to_seq_or_qstart, query_positions, gate, output, part_o,
            part_lse, num_seqs, num_tokens, max_blocks_per_seq, num_q_heads,
            num_kv_heads, block_size, sliding_window, max_dense_kv_len,
            softmax_scale, is_causal, max_sp);
    st = check_kernel_launch("gqa_decode_tc_d128_sm75");
  } else {
    gqa_decode_splitk_sm75_kernel<kDim, kHeadsPerWarp, kIsQsaMode, kCodec,
                                  kRowWindow><<<grid, 256, 0, cu_stream>>>(
            q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
            tok_to_seq_or_qstart, query_positions, gate, output, part_o,
            part_lse, num_seqs, num_tokens, max_blocks_per_seq, num_q_heads,
            num_kv_heads, block_size, sliding_window, max_dense_kv_len,
            softmax_scale, is_causal, max_sp);
    st = check_kernel_launch("gqa_decode_splitk_sm75");
  }
  if (st != ONECAT_OK) return st;
  if (max_sp > 1) {
    const dim3 cgrid(static_cast<unsigned>(num_tokens),
                     static_cast<unsigned>(num_q_heads));
    gqa_decode_splitk_combine_sm75_kernel<kDim, kIsQsaMode, kRowWindow>
        <<<cgrid, kDim, 0, cu_stream>>>(
            part_o, part_lse, seq_lens, tok_to_seq_or_qstart, query_positions,
            gate, output, num_seqs, num_tokens, num_q_heads, sliding_window,
            max_dense_kv_len, is_causal, max_sp);
    return check_kernel_launch("gqa_decode_splitk_combine_sm75");
  }
  return ONECAT_OK;
}

template <int kDim, int kHeadsPerWarp, bool kIsQsaMode, OnecatKvCodec kCodec>
static OnecatStatus dispatch_gqa_splitk_codec(
    const half* q, const void* k_cache, const void* v_cache,
    const float* k_scales, const float* v_scales, const int32_t* block_table,
    const int32_t* seq_lens, const int32_t* tok_to_seq_or_qstart,
    const int32_t* query_positions, const half* gate, half* output,
    float* part_o, float* part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, int32_t max_dense_kv_len,
    float softmax_scale, bool is_causal, int32_t max_sp,
    cudaStream_t cu_stream) {
  // QSA calls are causal and have no window.
  if constexpr (!kIsQsaMode) {
    if (needs_row_window(is_causal, sliding_window)) {
      return launch_gqa_splitk<kDim, kHeadsPerWarp, kIsQsaMode, kCodec, true>(
          q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
          tok_to_seq_or_qstart, query_positions, gate, output, part_o, part_lse,
          num_seqs, num_tokens, max_blocks_per_seq, num_q_heads, num_kv_heads,
          block_size, sliding_window, max_dense_kv_len, softmax_scale,
          is_causal, max_sp, cu_stream);
    }
  }
  return launch_gqa_splitk<kDim, kHeadsPerWarp, kIsQsaMode, kCodec, false>(
      q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
      tok_to_seq_or_qstart, query_positions, gate, output, part_o, part_lse,
      num_seqs, num_tokens, max_blocks_per_seq, num_q_heads, num_kv_heads,
      block_size, sliding_window, max_dense_kv_len, softmax_scale,
      is_causal, max_sp, cu_stream);
}

template <int kDim, int kHeadsPerWarp, bool kIsQsaMode>
static OnecatStatus dispatch_gqa_splitk(
    OnecatKvCodec codec, const half* q, const void* k_cache,
    const void* v_cache, const float* k_scales, const float* v_scales,
    const int32_t* block_table, const int32_t* seq_lens,
    const int32_t* tok_to_seq_or_qstart, const int32_t* query_positions,
    const half* gate, half* output, float* part_o, float* part_lse,
    int32_t num_seqs, int32_t num_tokens, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t sliding_window, int32_t max_dense_kv_len, float softmax_scale,
    bool is_causal, int32_t max_sp, cudaStream_t cu_stream) {
  switch (codec) {
    case ONECAT_KV_FP16:
      return dispatch_gqa_splitk_codec<kDim, kHeadsPerWarp, kIsQsaMode,
                                       ONECAT_KV_FP16>(
          q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
          tok_to_seq_or_qstart, query_positions, gate, output, part_o, part_lse,
          num_seqs, num_tokens, max_blocks_per_seq, num_q_heads, num_kv_heads,
          block_size, sliding_window, max_dense_kv_len, softmax_scale,
          is_causal, max_sp, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_gqa_splitk_codec<kDim, kHeadsPerWarp, kIsQsaMode,
                                       ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
          tok_to_seq_or_qstart, query_positions, gate, output, part_o, part_lse,
          num_seqs, num_tokens, max_blocks_per_seq, num_q_heads, num_kv_heads,
          block_size, sliding_window, max_dense_kv_len, softmax_scale,
          is_causal, max_sp, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_gqa_splitk_codec<kDim, kHeadsPerWarp, kIsQsaMode,
                                       ONECAT_KV_FP8_E4M3>(
          q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
          tok_to_seq_or_qstart, query_positions, gate, output, part_o, part_lse,
          num_seqs, num_tokens, max_blocks_per_seq, num_q_heads, num_kv_heads,
          block_size, sliding_window, max_dense_kv_len, softmax_scale,
          is_causal, max_sp, cu_stream);
    case ONECAT_KV_TQ4_NC:
      return dispatch_gqa_splitk_codec<kDim, kHeadsPerWarp, kIsQsaMode,
                                       ONECAT_KV_TQ4_NC>(
          q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens,
          tok_to_seq_or_qstart, query_positions, gate, output, part_o, part_lse,
          num_seqs, num_tokens, max_blocks_per_seq, num_q_heads, num_kv_heads,
          block_size, sliding_window, max_dense_kv_len, softmax_scale,
          is_causal, max_sp, cu_stream);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

#include "kernels/attention/gqa_decode_sparse_sm75.cuh"

}  // namespace

namespace onecat::sm75::attn_detail {

OnecatStatus launch_gqa_paged_decode_sm75(const OnecatPagedAttnDesc* desc,
                                          const void* gate,
                                          cudaStream_t cu_stream) {
  if (!desc || desc->num_kv_heads <= 0 || desc->num_q_heads <= 0 ||
      (desc->num_q_heads % desc->num_kv_heads) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t gqa = desc->num_q_heads / desc->num_kv_heads;
  if (desc->head_dim == 512) {
    return launch_gqa_paged_decode_d512_sm75(desc, gate, gqa, cu_stream);
  }
  if (gqa < 2 || gqa > 16) return ONECAT_ERR_UNSUPPORTED;
  if (desc->head_dim == 256 && gqa > 8) return ONECAT_ERR_UNSUPPORTED;
  if (desc->head_dim != 64 && desc->head_dim != 128 && desc->head_dim != 256) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u ||
      !codec_aligned_for_gqa(desc->kv_codec, desc->k_cache, desc->v_cache)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const OnecatStatus grouped =
      launch_gqa_grouped_sm75(desc, gate, cu_stream);
  if (grouped != ONECAT_ERR_UNSUPPORTED) return grouped;

  int dev = 0;
  cudaGetDevice(&dev);
  int32_t cap_kv = desc->max_kv_len;
  if (desc->sliding_window > 0 &&
      (cap_kv <= 0 || desc->sliding_window < cap_kv)) {
    cap_kv = desc->sliding_window;
  }
  int32_t max_sp = 1;
  float* part_lse = nullptr;
  float* part_o = nullptr;
  compute_splitk_layout(desc->workspace, desc->workspace_bytes,
                        desc->num_tokens, desc->num_q_heads, desc->num_kv_heads,
                        desc->head_dim, cap_kv, dev, max_sp, part_lse, part_o);

  const half* q = static_cast<const half*>(desc->q);
  const float* ks = static_cast<const float*>(desc->k_scales);
  const float* vs = static_cast<const float*>(desc->v_scales);
  const half* g = static_cast<const half*>(gate);
  half* out = static_cast<half*>(desc->output);

  if (desc->head_dim == 256) {
    return dispatch_gqa_splitk<256, 1, false>(
        desc->kv_codec, q, desc->k_cache, desc->v_cache, ks, vs,
        desc->block_table, desc->seq_lens, desc->query_start_loc, nullptr, g,
        out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
        desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
        desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
        desc->is_causal, max_sp, cu_stream);
  }
  if (desc->head_dim == 128) {
    if (gqa <= 8) {
      return dispatch_gqa_splitk<128, 1, false>(
          desc->kv_codec, q, desc->k_cache, desc->v_cache, ks, vs,
          desc->block_table, desc->seq_lens, desc->query_start_loc, nullptr, g,
          out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
          desc->is_causal, max_sp, cu_stream);
    }
    return dispatch_gqa_splitk<128, 2, false>(
        desc->kv_codec, q, desc->k_cache, desc->v_cache, ks, vs,
        desc->block_table, desc->seq_lens, desc->query_start_loc, nullptr, g,
        out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
        desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
        desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
        desc->is_causal, max_sp, cu_stream);
  }
  if (gqa <= 8) {
    return dispatch_gqa_splitk<64, 1, false>(
        desc->kv_codec, q, desc->k_cache, desc->v_cache, ks, vs,
        desc->block_table, desc->seq_lens, desc->query_start_loc, nullptr, g,
        out, part_o, part_lse, desc->num_seqs, desc->num_tokens,
        desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
        desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
        desc->is_causal, max_sp, cu_stream);
  }
  return dispatch_gqa_splitk<64, 2, false>(
      desc->kv_codec, q, desc->k_cache, desc->v_cache, ks, vs,
      desc->block_table, desc->seq_lens, desc->query_start_loc, nullptr, g, out,
      part_o, part_lse, desc->num_seqs, desc->num_tokens,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->block_size, desc->sliding_window, 0, desc->softmax_scale,
      desc->is_causal, max_sp, cu_stream);
}

OnecatStatus launch_qsa_dense_decode_gqa_splitk_sm75(
    const OnecatQsaDenseDecodeDesc* desc, cudaStream_t cu_stream) {
  if (!desc || desc->num_kv_heads <= 0 || desc->num_q_heads <= 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((desc->num_q_heads % desc->num_kv_heads) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t gqa = desc->num_q_heads / desc->num_kv_heads;
  if (gqa < 2 || gqa > 8) return ONECAT_ERR_UNSUPPORTED;
  if (((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  int dev = 0;
  cudaGetDevice(&dev);
  int32_t max_sp = 1;
  float* part_lse = nullptr;
  float* part_o = nullptr;
  compute_splitk_layout(desc->workspace, desc->workspace_bytes,
                        desc->num_tokens, desc->num_q_heads, desc->num_kv_heads,
                        256, desc->max_dense_kv_len, dev, max_sp, part_lse,
                        part_o);
  if (max_sp <= 1) return ONECAT_ERR_UNSUPPORTED;

  return dispatch_gqa_splitk<256, 1, true>(
      ONECAT_KV_FP16, static_cast<const half*>(desc->q), desc->k_cache,
      desc->v_cache, nullptr, nullptr, desc->block_table, desc->seq_lens,
      desc->token_to_seq, desc->query_positions,
      static_cast<const half*>(desc->q_gate), static_cast<half*>(desc->output),
      part_o, part_lse, desc->num_seqs, desc->num_tokens,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->block_size, 0, desc->max_dense_kv_len, desc->softmax_scale, true,
      max_sp, cu_stream);
}

OnecatStatus launch_qsa_sparse_decode_gqa_splitk_sm75(
    const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, cudaStream_t cu_stream) {
  if (!desc || desc->num_kv_heads <= 0 || desc->num_q_heads <= 0 ||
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
  if ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u ||
      !codec_aligned_for_gqa(desc->kv_codec, desc->k_cache, desc->v_cache)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  int dev = 0;
  cudaGetDevice(&dev);
  const int32_t cap_kv = desc->topk_num_pages * desc->block_size;
  int32_t max_sp = 1;
  float* part_lse = nullptr;
  float* part_o = nullptr;
  compute_splitk_layout(desc->workspace, desc->workspace_bytes,
                        desc->num_tokens, desc->num_q_heads, desc->num_kv_heads,
                        desc->head_dim, cap_kv, dev, max_sp, part_lse, part_o);
  max_sp = std::min(max_sp, desc->topk_num_pages);
  if (max_sp < 1) max_sp = 1;
  const int32_t pages_per_split = (desc->topk_num_pages + max_sp - 1) / max_sp;
  const int32_t live_splits =
      (desc->topk_num_pages + pages_per_split - 1) / pages_per_split;

  if (desc->head_dim == 256) {
    switch (desc->kv_codec) {
      case ONECAT_KV_FP16:
        return launch_sparse_codec<256, ONECAT_KV_FP16>(
            desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
            pages_per_split, live_splits, cu_stream);
      case ONECAT_KV_INT8_PER_TOKEN_HEAD:
        return launch_sparse_codec<256, ONECAT_KV_INT8_PER_TOKEN_HEAD>(
            desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
            pages_per_split, live_splits, cu_stream);
      case ONECAT_KV_FP8_E4M3:
        return launch_sparse_codec<256, ONECAT_KV_FP8_E4M3>(
            desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
            pages_per_split, live_splits, cu_stream);
      case ONECAT_KV_TQ4_NC:
        return launch_sparse_codec<256, ONECAT_KV_TQ4_NC>(
            desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
            pages_per_split, live_splits, cu_stream);
      default:
        return ONECAT_ERR_UNSUPPORTED;
    }
  }
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_sparse_codec<128, ONECAT_KV_FP16>(
          desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
          pages_per_split, live_splits, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_sparse_codec<128, ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
          pages_per_split, live_splits, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_sparse_codec<128, ONECAT_KV_FP8_E4M3>(
          desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
          pages_per_split, live_splits, cu_stream);
    case ONECAT_KV_TQ4_NC:
      return launch_sparse_codec<128, ONECAT_KV_TQ4_NC>(
          desc, q_gate, min_sparse_kv_len, part_o, part_lse, max_sp,
          pages_per_split, live_splits, cu_stream);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::sm75::attn_detail

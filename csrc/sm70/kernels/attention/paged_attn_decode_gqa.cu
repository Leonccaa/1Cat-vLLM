// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: Grouped GQA HMMA884 Split-K Decode/Verify
// (head_dim = 64, 128; FP16 / INT8 / FP8 KV). Zero getenv, lmem == 0.

#include "paged_attn_common.cuh"
#include "../common/func_attr_once.hpp"

namespace {

// ============================================================================
// Fast Grouped GQA + Multi-Query Split-K Decode/Verify Path (max_q_len <= 8)
// Packs all (q_len * gqa_ratio) queries sharing one (seq, kv_head) into BM=32
// Volta HMMA884 tiles (4 warps = 128 threads, 27.6 KiB SMEM), loading K & V
// ONCE per KV head instead of (q_len * gqa_ratio) times (30x less HBM traffic
// on Qwen3.8 MTP4 verify!). Tile-aligned Split-K across up to 64 splits keeps
// all 80 V100 SMs saturated at 1K-32K context and C1-C16 batch. lmem == 0!
// ============================================================================

// pv_accumulate_4tiles with the V rows fully unrolled; this kernel has the
// register headroom for it.
__device__ __forceinline__ void pv_accumulate_4tiles_unrolled(
    MmaTile8x32& t0, MmaTile8x32& t1, MmaTile8x32& t2, MmaTile8x32& t3,
    const __half* __restrict__ s_p_row, const __half* __restrict__ s_kv,
    int32_t base_c4, int32_t v_k_sub) {
#pragma unroll
  for (int32_t kt = 0; kt < 32; kt += 4) {
    const uint2 pa = *reinterpret_cast<const uint2*>(s_p_row + kt);
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 128;
    const int32_t vm = swizzle_c4(v_row, 0);
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_ptr + ((0 + base_c4) ^ vm) * 4);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_ptr + ((8 + base_c4) ^ vm) * 4);
    const uint2 vb2 =
        *reinterpret_cast<const uint2*>(v_ptr + ((16 + base_c4) ^ vm) * 4);
    const uint2 vb3 =
        *reinterpret_cast<const uint2*>(v_ptr + ((24 + base_c4) ^ vm) * 4);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
    t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
  }
}

// kTree: the rows are a tree of drafts (row_sees, onecat_spec_tree_attention).
template <int kHeadDim, OnecatKvCodec kCodec, bool kTree>
__global__
__launch_bounds__(128, (kHeadDim <= 128) ? 3 : 2) void flash_v100_paged_gqa_decode_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    __half* __restrict__ partial_o, float* __restrict__ partial_lse,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, float softmax_scale,
    bool is_causal, int32_t num_splits,
    const uint32_t* __restrict__ row_sees) {
  constexpr int32_t kBM = 32;
  constexpr int32_t kBN = 32;
  constexpr int32_t kDChunk = (kHeadDim == 256) ? 128 : kHeadDim;
  constexpr int32_t kPStride = 40;

  __shared__ alignas(16) __half s_q[kBM][kHeadDim];
  __shared__ alignas(16) __half s_kv[kBN][kDChunk];
  __shared__ alignas(16) __half s_p[kBM][kPStride];
  __shared__ int64_t s_slot_head[kBN];
  __shared__ int64_t s_q_row[kBM];
  __shared__ int32_t s_qi[kBM];
  __shared__ float s_ks[kBN];
  __shared__ float s_vs[kBN];
  __shared__ uint8_t s_valid[kBN];

  const int32_t seq_kv = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = seq_kv / num_kv_heads;
  const int32_t kv_head = seq_kv - seq * num_kv_heads;
  const int32_t q_tile_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp =
      tid >> 5;  // 0..3 -> owns 8 grouped query rows [warp*8..+7]
  const int32_t lane = tid & 31;

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  const int32_t num_group_queries = q_len * gqa_ratio;
  if (q_tile_base >= num_group_queries) {
    return;
  }

  const int32_t kv_len = seq_lens[seq];
  const int32_t prefix_len = kv_len - q_len;
  const int32_t gq_tile_end = min(num_group_queries, q_tile_base + kBM);
  const int32_t qi_min = q_tile_base / gqa_ratio;
  const int32_t qi_max = (gq_tile_end - 1) / gqa_ratio;
  // A row of a tree lies no deeper than its number, and maybe right behind the
  // first one.
  const int32_t q_pos_min = kTree ? prefix_len : prefix_len + qi_min;
  const int32_t q_pos_max = prefix_len + qi_max;

  const int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  int32_t tile_kv_hi = kv_len;
  if (is_causal) {
    tile_kv_hi = min(kv_len, q_pos_max + 1);
  } else if (sliding_window > 0) {
    tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
  }

  const int32_t total_kv = max(0, tile_kv_hi - tile_kv_lo);
  const int32_t total_tiles = (total_kv + kBN - 1) / kBN;
  const int32_t base_tiles = total_tiles / num_splits;
  const int32_t rem_tiles = total_tiles - base_tiles * num_splits;
  const int32_t sp_tile_begin =
      split_idx * base_tiles + min(split_idx, rem_tiles);
  const int32_t sp_tile_end =
      sp_tile_begin + base_tiles + (split_idx < rem_tiles ? 1 : 0);

  // Precompute (qi, flat_q_row) once for all 32 rows in SMEM to eliminate
  // repeated 32-bit runtime divisions across prologue, LSE, and epilogue.
  if (tid < kBM) {
    const int32_t gq = q_tile_base + tid;
    if (gq < num_group_queries) {
      const int32_t qi = gq / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      s_qi[tid] = qi;
      s_q_row[tid] = static_cast<int64_t>(q_start + qi) * num_q_heads + qh;
    } else {
      s_qi[tid] = 0;
      s_q_row[tid] = -1;
    }
  }

  if (sp_tile_begin >= sp_tile_end) {
    if (num_splits > 1) {
      if (tid < kBM) {
        const int64_t q_row = s_q_row[tid];
        if (q_row >= 0) {
          partial_lse[q_row * num_splits + split_idx] = -FLT_MAX;
        }
      }
    } else {
      __syncthreads();
      constexpr int32_t kQCols8 = kHeadDim / 8;
      constexpr int32_t kQTotal8 = kBM * kQCols8;
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
      for (int32_t g = tid; g < kQTotal8; g += 128) {
        const int32_t r = g / kQCols8;
        const int32_t c8 = g - r * kQCols8;
        const int64_t q_row = s_q_row[r];
        if (q_row >= 0) {
          __half* out_p = output + q_row * kHeadDim + c8 * 8;
          if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u) {
            *reinterpret_cast<uint4*>(out_p) = zero4;
          } else {
            for (int32_t j = 0; j < 8; ++j) {
              out_p[j] = __float2half_rn(0.0f);
            }
          }
        }
      }
    }
    return;
  }
  __syncthreads();

  const int32_t sp_kv_begin = tile_kv_lo + sp_tile_begin * kBN;
  const int32_t sp_kv_end = min(tile_kv_hi, tile_kv_lo + sp_tile_end * kBN);

  // Stage Q[q_tile_base .. +31, 0 .. kHeadDim-1] into swizzled s_q.
  // Keep rolled (#pragma unroll 1) so SASS stays compact inside Volta's 12 KiB
  // L1 instruction cache!
  constexpr int32_t kQCols8 = kHeadDim / 8;
  constexpr int32_t kQTotal8 = kBM * kQCols8;
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += 128) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    const int64_t q_row = s_q_row[r];
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    if (q_row >= 0) {
      const __half* qp = q + q_row * kHeadDim + c8 * 8;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qp));
        u_lo = make_uint2(raw.x, raw.y);
        u_hi = make_uint2(raw.z, raw.w);
      } else {
        const half2 h01 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h23 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h45 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h67 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        u_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                          *reinterpret_cast<const uint32_t*>(&h23));
        u_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                          *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 0) * 4]) = u_lo;
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 1) * 4]) = u_hi;
  }
  __syncthreads();

  // Per-lane Volta m8n8k4 MMA coordinates (4 warps x 8 rows = 32 grouped
  // queries).
  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = warp * 8 + in_quad;
  const int32_t k_row_smem = quad * 8 + in_quad;
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t c0 = quad * 8 + (lane & 2);
  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = quad * 2 + ((lane & 16) >> 4);

  const bool warp_active = (q_tile_base + warp * 8 < num_group_queries);
  const int32_t gq_e = q_tile_base + r_e;
  const int32_t gq_o = q_tile_base + r_o;
  const bool q_active_e = (gq_e < num_group_queries);
  const bool q_active_o = (gq_o < num_group_queries);

  const int32_t qi_e = s_qi[r_e];
  const int32_t qi_o = s_qi[r_o];
  uint32_t sees_e = 0u;
  uint32_t sees_o = 0u;
  if constexpr (kTree) {
    sees_e = __ldg(row_sees + q_start + qi_e);
    sees_o = __ldg(row_sees + q_start + qi_o);
  }
  const int32_t q_pos_e = prefix_len + (kTree ? __popc(sees_e) - 1 : qi_e);
  const int32_t q_pos_o = prefix_len + (kTree ? __popc(sees_o) - 1 : qi_o);

  const int32_t my_kv_lo_e =
      (sliding_window > 0) ? max(0, q_pos_e - sliding_window + 1) : 0;
  const int32_t my_kv_lo_o =
      (sliding_window > 0) ? max(0, q_pos_o - sliding_window + 1) : 0;
  int32_t my_kv_hi_e = kv_len;
  int32_t my_kv_hi_o = kv_len;
  if (is_causal) {
    my_kv_hi_e = min(kv_len, q_pos_e + 1);
    my_kv_hi_o = min(kv_len, q_pos_o + 1);
  } else if (sliding_window > 0) {
    my_kv_hi_e = min(kv_len, q_pos_e + sliding_window);
    my_kv_hi_o = min(kv_len, q_pos_o + sliding_window);
  }

  // Whether a row reads the key at kv: one of the cached tokens in its window, or
  // one of the round's own.
  auto reads = [&](int32_t kv, int32_t lo, int32_t hi, uint32_t sees) -> bool {
    if constexpr (kTree) {
      const int32_t own = kv - prefix_len;
      return kv >= lo &&
             (own < 0 ||
              (own < 32 && ((sees >> static_cast<uint32_t>(own)) & 1u) != 0u));
    } else {
      return kv >= lo && kv < hi;
    }
  };

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;

  FlashOAccum<kHeadDim> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX;
  float l_e = 0.0f;
  float m_o = -FLT_MAX;
  float l_o = 0.0f;

  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  for (int32_t kv_tile = sp_kv_begin; kv_tile < sp_kv_end; kv_tile += kBN) {
    // 1. Pre-resolve physical KV slots & scales for 32 tokens once across all
    // queries.
    if (tid < kBN) {
      const int32_t kv_pos = kv_tile + tid;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = 1.0f;
      float vs = 1.0f;
      if (kv_pos < sp_kv_end) {
        const int32_t logical_block = kv_pos / block_size;
        const int32_t block_off = kv_pos - logical_block * block_size;
        const int32_t phys_block =
            (logical_block >= 0 && logical_block < max_blocks_per_seq)
                ? __ldg(seq_blocks + logical_block)
                : -1;
        if (phys_block >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(phys_block) * block_size + block_off) *
                   num_kv_heads +
               kv_head;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(static_cast<const float*>(k_scales) + sh) * 128.0f;
            vs = __ldg(static_cast<const float*>(v_scales) + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(static_cast<const float*>(k_scales) + sh) * 256.0f;
            vs = __ldg(static_cast<const float*>(v_scales) + sh) * 256.0f;
          }
        }
      }
      s_valid[tid] = valid;
      s_slot_head[tid] = sh;
      s_ks[tid] = ks * scale_log2;
      s_vs[tid] = vs;
    }
    __syncthreads();

    // 2. QK^T via Volta HMMA884 (loads K ONCE for all up to 32 grouped
    // queries).
    MmaTile8x32 s_acc;
    s_acc.zero();

    load_kv_chunk_to_smem<kHeadDim, kDChunk, kCodec, 128, true, false>(
        &s_kv[0][0], k_cache, s_slot_head, s_valid, 0, tid, k_scales);
    if constexpr (kHeadDim == 256) {
      // Zero-reg L2 prefetch of K chunk 1 (128..255) while QK0 executes.
      const int32_t pr = tid >> 2;  // 0..31 (one row per 4 threads)
      if (s_valid[pr] != 0u) {
        const int64_t k1_off =
            s_slot_head[pr] * kHeadDim + 128 + static_cast<int64_t>(tid & 3) * 32;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          attn_prefetch_l2(static_cast<const __half*>(k_cache) + k1_off);
        } else {
          attn_prefetch_l2(static_cast<const uint8_t*>(k_cache) + k1_off);
        }
      }
    }
    __syncthreads();
    if (warp_active) {
      qk_accumulate_chunk<kHeadDim, kDChunk>(s_acc, &s_q[0][0], &s_kv[0][0],
                                             q_row_smem, k_row_smem, 0);
    }

    if constexpr (kHeadDim == 256) {
      __syncthreads();
      load_kv_chunk_to_smem<kHeadDim, kDChunk, kCodec, 128, true, false>(
          &s_kv[0][0], k_cache, s_slot_head, s_valid, 128, tid, k_scales);
      // Zero-reg L2 prefetch of V chunk 0 while QK1 + online softmax execute.
      {
        const int32_t pr = tid >> 2;
        if (s_valid[pr] != 0u) {
          const int64_t v0_off =
              s_slot_head[pr] * kHeadDim + static_cast<int64_t>(tid & 3) * 32;
          if constexpr (kCodec == ONECAT_KV_FP16) {
            attn_prefetch_l2(static_cast<const __half*>(v_cache) + v0_off);
          } else if constexpr (kCodec == ONECAT_KV_K8V4) {
            attn_prefetch_l2(static_cast<const uint8_t*>(v_cache) +
                             (v0_off >> 1));
          } else {
            attn_prefetch_l2(static_cast<const uint8_t*>(v_cache) + v0_off);
          }
        }
      }
      __syncthreads();
      if (warp_active) {
        qk_accumulate_chunk<kHeadDim, kDChunk>(s_acc, &s_q[0][0], &s_kv[0][0],
                                               q_row_smem, k_row_smem, 32);
      }
    }

    // 3. Branch-free in-register online softmax & P packing for active warps.
    if (warp_active) {
      const int32_t kv0 = kv_tile + c0 + 0;
      const int32_t kv1 = kv_tile + c0 + 1;
      const int32_t kv4 = kv_tile + c0 + 4;
      const int32_t kv5 = kv_tile + c0 + 5;
      const bool vld0 = (s_valid[c0 + 0] != 0u);
      const bool vld1 = (s_valid[c0 + 1] != 0u);
      const bool vld4 = (s_valid[c0 + 4] != 0u);
      const bool vld5 = (s_valid[c0 + 5] != 0u);
      constexpr bool kPreScaled =
          (kCodec == ONECAT_KV_FP16 || kCodec == ONECAT_KV_K8V4);
      const float ks0 = kPreScaled ? scale_log2 : s_ks[c0 + 0];
      const float ks1 = kPreScaled ? scale_log2 : s_ks[c0 + 1];
      const float ks4 = kPreScaled ? scale_log2 : s_ks[c0 + 4];
      const float ks5 = kPreScaled ? scale_log2 : s_ks[c0 + 5];

      const bool ok_e0 =
          q_active_e && vld0 && reads(kv0, my_kv_lo_e, my_kv_hi_e, sees_e);
      const bool ok_e1 =
          q_active_e && vld1 && reads(kv1, my_kv_lo_e, my_kv_hi_e, sees_e);
      const bool ok_e4 =
          q_active_e && vld4 && reads(kv4, my_kv_lo_e, my_kv_hi_e, sees_e);
      const bool ok_e5 =
          q_active_e && vld5 && reads(kv5, my_kv_lo_e, my_kv_hi_e, sees_e);

      const float se0 = ok_e0 ? (s_acc.v0 * ks0) : -FLT_MAX;
      const float se1 = ok_e1 ? (s_acc.v1 * ks1) : -FLT_MAX;
      const float se4 = ok_e4 ? (s_acc.v4 * ks4) : -FLT_MAX;
      const float se5 = ok_e5 ? (s_acc.v5 * ks5) : -FLT_MAX;

      const float tile_max_e =
          row_reduce_max_8(fmaxf(fmaxf(se0, se1), fmaxf(se4, se5)));
      const bool has_e = (tile_max_e > -1e30f);
      const float m_new_e = has_e ? fmaxf(m_e, tile_max_e) : m_e;
      const float alpha_e =
          has_e ? ((l_e > 0.0f) ? fast_exp2(m_e - m_new_e) : 0.0f) : 1.0f;
      const float pe0 = (has_e && ok_e0) ? fast_exp2(se0 - m_new_e) : 0.0f;
      const float pe1 = (has_e && ok_e1) ? fast_exp2(se1 - m_new_e) : 0.0f;
      const float pe4 = (has_e && ok_e4) ? fast_exp2(se4 - m_new_e) : 0.0f;
      const float pe5 = (has_e && ok_e5) ? fast_exp2(se5 - m_new_e) : 0.0f;
      const float tile_l_e = row_reduce_sum_8((pe0 + pe1) + (pe4 + pe5));
      if (has_e) {
        l_e = l_e * alpha_e + tile_l_e;
        m_e = m_new_e;
      }

      const bool ok_o2 =
          q_active_o && vld0 && reads(kv0, my_kv_lo_o, my_kv_hi_o, sees_o);
      const bool ok_o3 =
          q_active_o && vld1 && reads(kv1, my_kv_lo_o, my_kv_hi_o, sees_o);
      const bool ok_o6 =
          q_active_o && vld4 && reads(kv4, my_kv_lo_o, my_kv_hi_o, sees_o);
      const bool ok_o7 =
          q_active_o && vld5 && reads(kv5, my_kv_lo_o, my_kv_hi_o, sees_o);

      const float so2 = ok_o2 ? (s_acc.v2 * ks0) : -FLT_MAX;
      const float so3 = ok_o3 ? (s_acc.v3 * ks1) : -FLT_MAX;
      const float so6 = ok_o6 ? (s_acc.v6 * ks4) : -FLT_MAX;
      const float so7 = ok_o7 ? (s_acc.v7 * ks5) : -FLT_MAX;

      const float tile_max_o =
          row_reduce_max_8(fmaxf(fmaxf(so2, so3), fmaxf(so6, so7)));
      const bool has_o = (tile_max_o > -1e30f);
      const float m_new_o = has_o ? fmaxf(m_o, tile_max_o) : m_o;
      const float alpha_o =
          has_o ? ((l_o > 0.0f) ? fast_exp2(m_o - m_new_o) : 0.0f) : 1.0f;
      const float po2 = (has_o && ok_o2) ? fast_exp2(so2 - m_new_o) : 0.0f;
      const float po3 = (has_o && ok_o3) ? fast_exp2(so3 - m_new_o) : 0.0f;
      const float po6 = (has_o && ok_o6) ? fast_exp2(so6 - m_new_o) : 0.0f;
      const float po7 = (has_o && ok_o7) ? fast_exp2(so7 - m_new_o) : 0.0f;
      const float tile_l_o = row_reduce_sum_8((po2 + po3) + (po6 + po7));
      if (has_o) {
        l_o = l_o * alpha_o + tile_l_o;
        m_o = m_new_o;
      }

      o_acc.scale_rows(alpha_e, alpha_o);

      if constexpr (kCodec == ONECAT_KV_FP16 || kCodec == ONECAT_KV_K8V4) {
        *reinterpret_cast<half2*>(&s_p[r_e][c0 + 0]) =
            __floats2half2_rn(pe0, pe1);
        *reinterpret_cast<half2*>(&s_p[r_e][c0 + 4]) =
            __floats2half2_rn(pe4, pe5);
        *reinterpret_cast<half2*>(&s_p[r_o][c0 + 0]) =
            __floats2half2_rn(po2, po3);
        *reinterpret_cast<half2*>(&s_p[r_o][c0 + 4]) =
            __floats2half2_rn(po6, po7);
      } else {
        const float vs0 = s_vs[c0 + 0];
        const float vs1 = s_vs[c0 + 1];
        const float vs4 = s_vs[c0 + 4];
        const float vs5 = s_vs[c0 + 5];
        *reinterpret_cast<half2*>(&s_p[r_e][c0 + 0]) =
            __floats2half2_rn(pe0 * vs0, pe1 * vs1);
        *reinterpret_cast<half2*>(&s_p[r_e][c0 + 4]) =
            __floats2half2_rn(pe4 * vs4, pe5 * vs5);
        *reinterpret_cast<half2*>(&s_p[r_o][c0 + 0]) =
            __floats2half2_rn(po2 * vs0, po3 * vs1);
        *reinterpret_cast<half2*>(&s_p[r_o][c0 + 4]) =
            __floats2half2_rn(po6 * vs4, po7 * vs5);
      }
    }
    __syncthreads();

    // 4. PV via Volta HMMA884 (loads V ONCE for all up to 32 grouped queries).
    load_kv_chunk_to_smem<kHeadDim, kDChunk, kCodec, 128, true, true>(
        &s_kv[0][0], v_cache, s_slot_head, s_valid, 0, tid, v_scales);
    if constexpr (kHeadDim == 256) {
      // Zero-reg L2 prefetch of V chunk 1 (128..255) while PV0 executes.
      const int32_t pr = tid >> 2;
      if (s_valid[pr] != 0u) {
        const int64_t v1_off =
            s_slot_head[pr] * kHeadDim + 128 + static_cast<int64_t>(tid & 3) * 32;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          attn_prefetch_l2(static_cast<const __half*>(v_cache) + v1_off);
        } else if constexpr (kCodec == ONECAT_KV_K8V4) {
          attn_prefetch_l2(static_cast<const uint8_t*>(v_cache) +
                           (v1_off >> 1));
        } else {
          attn_prefetch_l2(static_cast<const uint8_t*>(v_cache) + v1_off);
        }
      }
    }
    __syncthreads();

    if constexpr (kHeadDim == 64) {
      if (warp_active) {
        pv_accumulate_2tiles(o_acc.t0, o_acc.t1, &s_p[q_row_smem][0],
                             &s_kv[0][0], pv_base_c4, v_k_sub);
      }
    } else if constexpr (kHeadDim == 128) {
      if (warp_active) {
        if constexpr (kCodec == ONECAT_KV_FP16 ||
                      kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
                      kCodec == ONECAT_KV_K8V4) {
          pv_accumulate_4tiles_unrolled(o_acc.t0, o_acc.t1, o_acc.t2, o_acc.t3,
                                        &s_p[q_row_smem][0], &s_kv[0][0],
                                        pv_base_c4, v_k_sub);
        } else {
          pv_accumulate_4tiles(o_acc.t0, o_acc.t1, o_acc.t2, o_acc.t3,
                               &s_p[q_row_smem][0], &s_kv[0][0], pv_base_c4,
                               v_k_sub);
        }
      }
    } else {
      if (warp_active) {
        pv_accumulate_4tiles(o_acc.t0, o_acc.t1, o_acc.t2, o_acc.t3,
                             &s_p[q_row_smem][0], &s_kv[0][0], pv_base_c4,
                             v_k_sub);
      }
      __syncthreads();
      load_kv_chunk_to_smem<kHeadDim, kDChunk, kCodec, 128, true, true>(
          &s_kv[0][0], v_cache, s_slot_head, s_valid, 128, tid, v_scales);
      __syncthreads();
      if (warp_active) {
        pv_accumulate_4tiles(o_acc.t4, o_acc.t5, o_acc.t6, o_acc.t7,
                             &s_p[q_row_smem][0], &s_kv[0][0], pv_base_c4,
                             v_k_sub);
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: stage normalized FP16 outputs into now-dead s_q, then emit
  // 100% coalesced uint4 stores directly to output (num_splits == 1) or FP16
  // partial_o + natural-log LSE (num_splits > 1).
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;

  if (warp_active) {
    o_acc.store_half_smem(&s_q[0][0], r_e, r_o, c0, inv_l_e, inv_l_o);
    if (num_splits > 1 && (lane & 14) == 0) {
      constexpr float kLn2 = 0.69314718055994530942f;
      const int64_t qr_e = s_q_row[r_e];
      if (qr_e >= 0) {
        partial_lse[qr_e * num_splits + split_idx] =
            (l_e > 0.0f) ? ((m_e + __log2f(l_e)) * kLn2) : -FLT_MAX;
      }
      const int64_t qr_o = s_q_row[r_o];
      if (qr_o >= 0) {
        partial_lse[qr_o * num_splits + split_idx] =
            (l_o > 0.0f) ? ((m_o + __log2f(l_o)) * kLn2) : -FLT_MAX;
      }
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += 128) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    const int64_t q_row = s_q_row[r];
    if (q_row >= 0) {
      __half* dst_p =
          (num_splits == 1)
              ? (output + q_row * kHeadDim + c8 * 8)
              : (partial_o + (q_row * num_splits + split_idx) * kHeadDim +
                 c8 * 8);
      const uint4 val = *reinterpret_cast<const uint4*>(&s_q[r][c8 * 8]);
      if ((reinterpret_cast<uintptr_t>(dst_p) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst_p) = val;
      } else {
        const __half* src_h = reinterpret_cast<const __half*>(&val);
        for (int32_t j = 0; j < 8; ++j) {
          dst_p[j] = src_h[j];
        }
      }
    }
  }
}


template <int kHeadDim, OnecatKvCodec kCodec, bool kTree>
OnecatStatus launch_paged_gqa_decode_impl(const OnecatPagedAttnDesc* desc,
                                          const __half* gate,
                                          bool& gate_applied,
                                          cudaStream_t cu_stream,
                                          const uint32_t* row_sees) {
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t max_group_queries = desc->max_q_len * gqa_ratio;

  // Fast Grouped GQA + Multi-Query Volta HMMA884 Split-K Decode/Verify
  // Path for head_dim = 64, 128.
  if constexpr (kHeadDim >= 128) {
    static onecat::sm70::FuncAttrOnce carveout;
    int cur_dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&cur_dev);
    if (dev_err != cudaSuccess) {
      return onecat::detail::check_cuda(
          dev_err, "onecat_paged_attention(gqa_decode, cudaGetDevice)");
    }
    const OnecatStatus carveout_status = carveout.ensure_carveout(
        reinterpret_cast<const void*>(flash_v100_paged_gqa_decode_kernel<kHeadDim, kCodec, kTree>),
        cur_dev, 100, "onecat_paged_attention(gqa_decode)");
    if (carveout_status != ONECAT_OK) {
      return carveout_status;
    }
  }

  const int32_t num_q_tiles = (max_group_queries + 31) / 32;
  const int64_t base_ctas = static_cast<int64_t>(desc->num_seqs) *
                            desc->num_kv_heads * num_q_tiles;
  const int64_t base_rows =
      static_cast<int64_t>(desc->num_tokens) * desc->num_q_heads;

  int32_t num_splits = 1;
  __half* partial_o = nullptr;
  float* partial_lse = nullptr;

  int32_t eff_kv = desc->max_kv_len;
  if (desc->sliding_window > 0) {
    const int64_t sw_cap = static_cast<int64_t>(desc->sliding_window) +
                           static_cast<int64_t>(desc->max_q_len);
    if (sw_cap < static_cast<int64_t>(eff_kv)) {
      eff_kv = static_cast<int32_t>(sw_cap);
    }
  }

  if (desc->workspace != nullptr && eff_kv >= 64) {
    const int32_t target_ctas = 240;  // 3 waves x 80 SMs
    int32_t desired = static_cast<int32_t>(
        (target_ctas + base_ctas - 1) / (base_ctas > 0 ? base_ctas : 1));
    const int32_t max_by_len = (eff_kv + 31) / 32;
    if (desired > max_by_len) desired = max_by_len;
    const int32_t max_splits_cap =
        (base_ctas == 1 && eff_kv >= 65536) ? 240 : 160;
    if (desired > max_splits_cap) desired = max_splits_cap;
    if (desired < 1) desired = 1;

    while (desired > 1) {
      const size_t po_bytes =
          (static_cast<size_t>(base_rows) * desired * kHeadDim * sizeof(__half) +
           255u) &
          ~static_cast<size_t>(255u);
      const size_t lse_bytes =
          static_cast<size_t>(base_rows) * desired * sizeof(float);
      if (po_bytes + lse_bytes <= desc->workspace_bytes) {
        num_splits = desired;
        partial_o = static_cast<__half*>(desc->workspace);
        partial_lse = reinterpret_cast<float*>(
            static_cast<uint8_t*>(desc->workspace) + po_bytes);
        break;
      }
      desired /= 2;
    }
  }

  const dim3 grid(
      static_cast<unsigned int>(desc->num_seqs * desc->num_kv_heads),
      static_cast<unsigned int>(num_q_tiles),
      static_cast<unsigned int>(num_splits));
  flash_v100_paged_gqa_decode_kernel<kHeadDim, kCodec, kTree>
      <<<grid, 128, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales, desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<__half*>(desc->output), partial_o, partial_lse,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->is_causal, num_splits, row_sees);

  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_paged_attention(gqa_decode)");
  if (st != ONECAT_OK) {
    return st;
  }

  if (num_splits > 1) {
    gate_applied = true;
    return onecat::paged_attn_detail::launch_splitk_combine_fp16(
        partial_o, partial_lse, static_cast<__half*>(desc->output), gate,
        desc->num_tokens, desc->num_q_heads, kHeadDim, num_splits, nullptr,
        nullptr, 0, 0, 0, false, 0, 1u, cu_stream);
  }
  return ONECAT_OK;
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_codec(const OnecatPagedAttnDesc* desc,
                                           const __half* gate,
                                           bool& gate_applied,
                                           cudaStream_t cu_stream,
                                           const uint32_t* row_sees) {
  const bool tree = row_sees != nullptr;
  switch (desc->head_dim) {
    case 64:
      return tree ? launch_paged_gqa_decode_impl<64, kCodec, true>(
                        desc, gate, gate_applied, cu_stream, row_sees)
                  : launch_paged_gqa_decode_impl<64, kCodec, false>(
                        desc, gate, gate_applied, cu_stream, row_sees);
    case 128:
      return tree ? launch_paged_gqa_decode_impl<128, kCodec, true>(
                        desc, gate, gate_applied, cu_stream, row_sees)
                  : launch_paged_gqa_decode_impl<128, kCodec, false>(
                        desc, gate, gate_applied, cu_stream, row_sees);
    default:
      onecat::detail::set_last_error(
          "onecat_paged_attention(gqa_decode): unsupported head_dim");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace

namespace onecat::paged_attn_detail {

OnecatStatus launch_paged_gqa_decode(const OnecatPagedAttnDesc* desc,
                                     const __half* gate, bool& gate_applied,
                                     cudaStream_t cu_stream,
                                     const uint32_t* row_sees) {
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_paged_gqa_decode_codec<ONECAT_KV_FP16>(
          desc, gate, gate_applied, cu_stream, row_sees);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_paged_gqa_decode_codec<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, gate, gate_applied, cu_stream, row_sees);
    case ONECAT_KV_FP8_E4M3:
      return launch_paged_gqa_decode_codec<ONECAT_KV_FP8_E4M3>(
          desc, gate, gate_applied, cu_stream, row_sees);
    case ONECAT_KV_K8V4:
      return launch_paged_gqa_decode_codec<ONECAT_KV_K8V4>(
          desc, gate, gate_applied, cu_stream, row_sees);
    default:
      onecat::detail::set_last_error(
          "onecat_paged_attention: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::paged_attn_detail

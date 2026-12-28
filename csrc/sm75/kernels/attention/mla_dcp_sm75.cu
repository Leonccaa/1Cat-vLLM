// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 MLA Indexer (Partial FP32/FP16 & INT8 DCP TC),
// Causal Top-K, Sliding Window Ring Prep/Commit, DCP INT8 MLA & InvRoPE Combine.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.

#include "onecat/comm.h"
#include "onecat/ops_attention.h"
#include "onecat/ops_attention_mla.h"

#include "kernels/common/dcp_block_sm75.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::int8x4_to_h2x2;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u2;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::resolve_device;
using onecat::sm75::smem_u32_addr;
using onecat::sm75::warp_reduce_sum;

constexpr float kNegInf = -1e30f;

// ============================================================================
// 1. MLA Indexer Score Partial (FP32 / FP16) & Causal Top-K
// ============================================================================

template <bool OUT_FP16>
__global__ __launch_bounds__(128, 4) void mla_index_score_partial_sm75_kernel(
    const half* __restrict__ q_idx, const half* __restrict__ k_idx_cache,
    const float* __restrict__ q_weights, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, void* __restrict__ out_scores,
    int32_t num_rows, int32_t idx_heads, int32_t page_size_comp,
    int32_t max_blocks_per_seq, int32_t ratio, int32_t max_comp_len) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t c_tile = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t cpos = c_tile * 4 + warp;
  if (cpos >= max_comp_len) return;

  const int32_t pos = __ldg(positions + row);
  const int32_t max_valid_c = (pos + 1) / max(1, ratio);
  const size_t out_idx = static_cast<size_t>(row) * max_comp_len + cpos;
  if (cpos >= max_valid_c) {
    if (lane == 0) {
      if constexpr (OUT_FP16) {
        static_cast<half*>(out_scores)[out_idx] = __float2half(-65504.0f);
      } else {
        static_cast<float*>(out_scores)[out_idx] = -INFINITY;
      }
    }
    return;
  }

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t blk = __ldg(
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq +
      (cpos / page_size_comp));
  if (blk < 0) return;
  const int32_t boff = cpos % page_size_comp;
  const half* kp =
      k_idx_cache + (static_cast<size_t>(blk) * page_size_comp + boff) * 128;
  const half* qb = q_idx + static_cast<size_t>(row) * idx_heads * 128;

  float total = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const half* qp = qb + static_cast<size_t>(h) * 128;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + i * 32;
      dot = fmaf(__half2float(__ldg(qp + d)), __half2float(__ldcs(kp + d)), dot);
    }
    const float hs = fmaxf(warp_reduce_sum(dot), 0.0f);
    const float w = (q_weights != nullptr)
                        ? __ldg(q_weights + static_cast<size_t>(row) * idx_heads + h)
                        : 1.0f;
    total = fmaf(hs, w, total);
  }
  if (lane == 0) {
    if constexpr (OUT_FP16) {
      static_cast<half*>(out_scores)[out_idx] = __float2half(total);
    } else {
      static_cast<float*>(out_scores)[out_idx] = total;
    }
  }
}

template <bool IN_FP16>
__global__ __launch_bounds__(256, 2) void mla_index_topk_causal_sm75_kernel(
    const void* __restrict__ scores, const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk, int32_t num_rows, int32_t ratio,
    int32_t max_comp_len, int32_t topk) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows || threadIdx.x != 0) return;
  const int32_t pos = positions[row];
  const int32_t vis = min(max_comp_len, (pos + 1) / max(1, ratio));
  int32_t* dst = out_topk + static_cast<size_t>(row) * topk;
  for (int k = 0; k < topk; ++k) dst[k] = -1;
  if (vis <= topk) {
    for (int c = 0; c < vis; ++c) dst[c] = c;
    return;
  }
  for (int k = 0; k < topk; ++k) {
    float bv = -INFINITY;
    int32_t bi = -1;
    for (int c = 0; c < vis; ++c) {
      const size_t idx = static_cast<size_t>(row) * max_comp_len + c;
      const float v =
          IN_FP16 ? __half2float(static_cast<const half*>(scores)[idx])
                  : static_cast<const float*>(scores)[idx];
      if (!(v > bv)) continue;
      bool dup = false;
      for (int j = 0; j < k; ++j) {
        if (dst[j] == c) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        bv = v;
        bi = c;
      }
    }
    dst[k] = bi;
  }
}

// ============================================================================
// 2. MLA Sliding Window Ring Prep & Commit
// ============================================================================

// RoPE acts on the last 64 elements of a head or key vector, on the interleaved
// pairs (448 + 2k, 449 + 2k); the table row holds cos[0..31], then sin[0..31].
__device__ __forceinline__ void rope_pair_sm75(float c, float s, float& a,
                                               float& b) {
  const float x = a;
  const float y = b;
  a = x * c - y * s;
  b = x * s + y * c;
}

__device__ __forceinline__ uint32_t rope_half2_sm75(uint32_t bits, float c,
                                                    float s) {
  float2 v = __half22float2(*reinterpret_cast<const half2*>(&bits));
  rope_pair_sm75(c, s, v.x, v.y);
  const half2 out = __floats2half2_rn(v.x, v.y);
  return *reinterpret_cast<const uint32_t*>(&out);
}

__global__ __launch_bounds__(128, 4) void mla_ring_prep_sm75_kernel(
    half* __restrict__ q_inout, const half* __restrict__ kv_raw,
    const half* __restrict__ kv_norm_w, half* __restrict__ kv_normed_out,
    half* __restrict__ win_ring, const float* __restrict__ cos_sin,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_q_heads, int32_t win_ring_len, int32_t max_position,
    float norm_eps, int32_t direct_ring_write) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];
  const int32_t pos = positions[tok];
  const float* cs =
      cos_sin + static_cast<size_t>(min(max(pos, 0), max_position - 1)) * 64;

  // Thread tid owns elements 4 * tid .. 4 * tid + 3 of the key.
  const uint2 xu = __ldg(
      reinterpret_cast<const uint2*>(kv_raw + static_cast<size_t>(tok) * 512) +
      tid);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
  const float sq = warp_reduce_sum(
      fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, f0.x * f0.x))));
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  const float rstd =
      rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 512.0f) + norm_eps);
  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(kv_norm_w) + tid);
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  half2 h0 = __floats2half2_rn(f0.x * rstd * w0.x, f0.y * rstd * w0.y);
  half2 h1 = __floats2half2_rn(f1.x * rstd * w1.x, f1.y * rstd * w1.y);
  // A stored key is the FP16 norm result, rotated and rounded once more.
  if (tid >= 112) {
    const int32_t k = 2 * (tid - 112);
    float2 p0 = __half22float2(h0);
    float2 p1 = __half22float2(h1);
    rope_pair_sm75(cs[k], cs[32 + k], p0.x, p0.y);
    rope_pair_sm75(cs[k + 1], cs[33 + k], p1.x, p1.y);
    h0 = __floats2half2_rn(p0.x, p0.y);
    h1 = __floats2half2_rn(p1.x, p1.y);
  }
  const uint2 key = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                               *reinterpret_cast<const uint32_t*>(&h1));
  // kv_normed_out may alias kv_raw: every thread has read its quad by now.
  if (kv_normed_out != nullptr) {
    reinterpret_cast<uint2*>(kv_normed_out +
                             static_cast<size_t>(tok) * 512)[tid] = key;
  }
  // A row without a sequence or before position 0 has no window slot.
  if (direct_ring_write != 0 && pos >= 0) {
    const int32_t seq = token_to_seq[tok];
    const int32_t slot = seq >= 0 ? state_slots[seq] : -1;
    if (slot >= 0) {
      reinterpret_cast<uint2*>(win_ring + (static_cast<size_t>(slot) *
                                               win_ring_len +
                                           (pos % win_ring_len)) *
                                              512)[tid] = key;
    }
  }

  // Eight lanes hold the 64 rotary elements of one head (four pairs each), so a
  // warp rotates four heads at once.
  const int32_t quad = lane & 7;
  const float4 c = __ldg(reinterpret_cast<const float4*>(cs) + quad);
  const float4 s = __ldg(reinterpret_cast<const float4*>(cs + 32) + quad);
  for (int first = warp; first < num_q_heads; first += 16) {
    const int32_t h = first + 4 * (lane >> 3);
    if (h >= num_q_heads) continue;
    uint4* qp = reinterpret_cast<uint4*>(
        q_inout + (static_cast<size_t>(tok) * num_q_heads + h) * 512 + 448 +
        8 * quad);
    uint4 v = *qp;
    v.x = rope_half2_sm75(v.x, c.x, s.x);
    v.y = rope_half2_sm75(v.y, c.y, s.y);
    v.z = rope_half2_sm75(v.z, c.z, s.z);
    v.w = rope_half2_sm75(v.w, c.w, s.w);
    *qp = v;
  }
}

__global__ __launch_bounds__(128, 4) void mla_ring_commit_sm75_kernel(
    const half* __restrict__ kv_normed, half* __restrict__ win_ring,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_seqs,
    int32_t window_size, int32_t win_ring_len) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int32_t q_beg = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  const int32_t slot = state_slots[seq];
  if (slot < 0 || q_end <= q_beg) return;
  const int32_t start_tok = max(q_beg, q_end - window_size);
  for (int32_t tok = start_tok; tok < q_end; ++tok) {
    const int32_t pos = positions[tok];
    half* dst = win_ring +
                (static_cast<size_t>(slot) * win_ring_len +
                 (pos % win_ring_len)) *
                    512;
    const half* src = kv_normed + static_cast<size_t>(tok) * 512;
    for (int d = static_cast<int32_t>(threadIdx.x); d < 512; d += 128) {
      dst[d] = src[d];
    }
  }
}

// ============================================================================
// 3. DCP-Sharded INT8 MLA Indexer (Native SM75 TC), Attention & Combine+InvRoPE
// ============================================================================

// Single-buffered s_q + s_k = 25,600 B (25.0 KiB -> 2 CTAs/SM <= 64 KiB!)
struct __align__(16) SmemMlaIdxI8TcSm75 {
  half s_k[64][128];       // 16,384 B (exact INT8->FP16, XOR-swizzled)
  half s_q[32][128];       //  8,192 B (XOR-swizzled)
  float s_ks0[64];         //    256 B
  float s_ks1[64];         //    256 B
  int32_t s_k_slot[64];    //    256 B
  int32_t s_row_seq[32];   //    128 B
  int32_t s_row_vis[32];   //    128 B
};

static_assert(sizeof(SmemMlaIdxI8TcSm75) <= kSm75MaxSharedBytes,
              "SmemMlaIdxI8TcSm75 exceeds SM75 64 KiB SMEM ceiling");
static_assert(sizeof(SmemMlaIdxI8TcSm75) <= 49152u,
              "SmemMlaIdxI8TcSm75 must stay <= 48 KiB static SMEM");

// Native Turing SM75 TC Prefill MLA INT8 DCP Indexer Scorer (BM=32, BN=64, D=128).
// Loads K_i8[64][128] once per CTA (exact INT8->FP16 in [-128,127] via int8x4_to_h2x2),
// streams Q[32][128] across idx_heads via coalesced uint4 loads, runs native
// paired m16n8k8 on d=0..63 and d=64..127 so per-64 FP32 scales ks0/ks1 apply
// with full FP32 range, and skips upper-triangle causal tiles immediately.
__global__ __launch_bounds__(128, 2) void mla_index_score_int8_dcp_prefill_tc_sm75_kernel(
    const half* __restrict__ q_idx, const int8_t* __restrict__ k_i8,
    const float* __restrict__ k_scales, const float* __restrict__ q_weights,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, half* __restrict__ out_scores,
    int32_t num_rows, int32_t idx_heads, int32_t page_size_comp,
    int32_t max_blocks_per_seq, int32_t ratio, int32_t max_comp_len,
    int32_t score_stride, int32_t dcp_size, int32_t dcp_rank,
    int32_t v_dummy, int32_t p_dummy) {
  __shared__ SmemMlaIdxI8TcSm75 sm;

  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 64;
  if (row0 >= num_rows || col0 >= score_stride) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = warp >> 1;   // 0..1 (16 rows each)
  const int32_t wn = warp & 1;    // 0..1 (32 cols each)
  const int32_t g = lane >> 2;    // 0..7
  const int32_t t = lane & 3;     // 0..3

  const int32_t row_cnt = min(32, num_rows - row0);
  const int32_t col_cnt = min(64, score_stride - col0);
  const int32_t dcp_step = max(1, dcp_size);
  const int32_t dcp_shift = __ffs(dcp_step) - 1;
  const int32_t phys_bs = max(1, page_size_comp >> dcp_shift);
  const int32_t ratio_safe = max(1, ratio);
  const int32_t cpos0 = col0 * dcp_step + dcp_rank;

  if (tid < 32) {
    if (tid < row_cnt) {
      const int32_t r = row0 + tid;
      sm.s_row_seq[tid] = __ldg(token_to_seq + r);
      const int32_t pos = __ldg(positions + r);
      sm.s_row_vis[tid] = min(max_comp_len, (pos + 1) / ratio_safe);
    } else {
      sm.s_row_seq[tid] = -1;
      sm.s_row_vis[tid] = 0;
    }
  }
  __syncthreads();

  int32_t tile_max_vis = 0;
#pragma unroll 1
  for (int i = 0; i < row_cnt; ++i) {
    tile_max_vis = max(tile_max_vis, sm.s_row_vis[i]);
  }
  if (cpos0 >= tile_max_vis) {
    const half neg_inf = __float2half(-65504.0f);
    const int32_t total_elems = row_cnt * col_cnt;
#pragma unroll 1
    for (int idx = tid; idx < total_elems; idx += 128) {
      const int32_t rr = idx / col_cnt;
      const int32_t cc = idx - rr * col_cnt;
      out_scores[static_cast<size_t>(row0 + rr) * score_stride + (col0 + cc)] =
          neg_inf;
    }
    return;
  }

  uint32_t pending =
      (row_cnt >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(row_cnt)) - 1u);
  while (pending != 0u) {
    const int first_r = __ffs(pending) - 1;
    const int32_t cur_seq = sm.s_row_seq[first_r];
    uint32_t cur_mask = 0u;
    int32_t cur_max_vis = 0;
#pragma unroll 1
    for (int i = 0; i < row_cnt; ++i) {
      if (((pending >> i) & 1u) != 0u && sm.s_row_seq[i] == cur_seq) {
        cur_mask |= (1u << i);
        cur_max_vis = max(cur_max_vis, sm.s_row_vis[i]);
      }
    }
    pending &= ~cur_mask;

    if (cpos0 >= cur_max_vis || cur_seq < 0) {
      const half neg_inf = __float2half(-65504.0f);
      const int32_t total_elems = row_cnt * col_cnt;
#pragma unroll 1
      for (int idx = tid; idx < total_elems; idx += 128) {
        const int32_t rr = idx / col_cnt;
        if (((cur_mask >> rr) & 1u) != 0u) {
          const int32_t cc = idx - rr * col_cnt;
          out_scores[static_cast<size_t>(row0 + rr) * score_stride +
                     (col0 + cc)] = neg_inf;
        }
      }
      continue;
    }

    if (tid < 64) {
      const int32_t c_global = col0 + tid;
      const int32_t cpos = c_global * dcp_step + dcp_rank;
      int32_t slot = -1;
      float ks0 = 0.0f;
      float ks1 = 0.0f;
      if (c_global < score_stride && cpos >= 0 && cpos < cur_max_vis) {
        const int32_t lblk = cpos / page_size_comp;
        const int32_t vblk =
            __ldg(block_table +
                  static_cast<size_t>(cur_seq) * max_blocks_per_seq + lblk);
        if (vblk >= 0) {
          const int32_t pblk = (v_dummy > 0 && vblk == v_dummy) ? p_dummy : vblk;
          const int32_t boff = (cpos % page_size_comp) >> dcp_shift;
          slot = pblk * phys_bs + boff;
          ks0 = __ldg(k_scales + static_cast<size_t>(slot) * 2u + 0u);
          ks1 = __ldg(k_scales + static_cast<size_t>(slot) * 2u + 1u);
        }
      }
      sm.s_k_slot[tid] = slot;
      sm.s_ks0[tid] = ks0;
      sm.s_ks1[tid] = ks1;
    }
    __syncthreads();

    // Stage K_i8[64][128] once per sequence group via streaming loads + exact INT8->FP16
#pragma unroll 1
    for (int idx = tid; idx < 64 * 16; idx += 128) {
      const int kr = idx >> 4;
      const int c8 = idx & 15;
      const int32_t slot = sm.s_k_slot[kr];
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const uint2 q8 = ld_global_cs_u2(
            k_i8 + static_cast<size_t>(slot) * 128u +
            static_cast<size_t>(c8) * 8u);
        int8x4_to_h2x2(q8.x, val.x, val.y);
        int8x4_to_h2x2(q8.y, val.z, val.w);
      }
      *reinterpret_cast<uint4*>(&sm.s_k[kr][(c8 ^ (kr & 7)) * 8]) = val;
    }

    float tot[4][4] = {{0.0f}};
    const int r_lo = wm * 16 + g;
    const int r_hi = r_lo + 8;
    const bool r_lo_ok = ((cur_mask >> r_lo) & 1u) != 0u;
    const bool r_hi_ok = ((cur_mask >> r_hi) & 1u) != 0u;

    for (int h = 0; h < idx_heads; ++h) {
      // Coalesced 128-bit load of Q[32][128] for head h
#pragma unroll 1
      for (int idx = tid; idx < 32 * 16; idx += 128) {
        const int qr = idx >> 4;
        const int c8 = idx & 15;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (((cur_mask >> qr) & 1u) != 0u) {
          const half* src =
              q_idx + (static_cast<size_t>(row0 + qr) * idx_heads + h) * 128u +
              static_cast<size_t>(c8) * 8u;
          qv = __ldg(reinterpret_cast<const uint4*>(src));
        }
        *reinterpret_cast<uint4*>(&sm.s_q[qr][(c8 ^ (qr & 7)) * 8]) = qv;
      }
      __syncthreads();

      float d0[4][4] = {{0.0f}};
      float d1[4][4] = {{0.0f}};

#pragma unroll 1
      for (int ki = 0; ki < 4; ++ki) {
        const int k_c8 = ki * 2;
        const int a_r = wm * 16 + (lane & 15);
        const int a_c8 = k_c8 + (lane >> 4);
        const uint4 qa = ldmatrix_x4<false>(
            smem_u32_addr(&sm.s_q[a_r][(a_c8 ^ (a_r & 7)) * 8]));
#pragma unroll
        for (int nb = 0; nb < 4; nb += 2) {
          const int b_r = wn * 32 + nb * 8 + ((lane >> 4) * 8) + (lane & 7);
          const int b_c8 = k_c8 + ((lane >> 3) & 1);
          const uint4 kb = ldmatrix_x4<false>(
              smem_u32_addr(&sm.s_k[b_r][(b_c8 ^ (b_r & 7)) * 8]));
          mma_m16n8k8_pair_f16_f32(d0[nb][0], d0[nb][1], d0[nb][2], d0[nb][3],
                                   qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
          mma_m16n8k8_pair_f16_f32(d0[nb + 1][0], d0[nb + 1][1], d0[nb + 1][2],
                                   d0[nb + 1][3], qa.x, qa.y, qa.z, qa.w,
                                   kb.z, kb.w);
        }
      }

#pragma unroll 1
      for (int ki = 0; ki < 4; ++ki) {
        const int k_c8 = 8 + ki * 2;
        const int a_r = wm * 16 + (lane & 15);
        const int a_c8 = k_c8 + (lane >> 4);
        const uint4 qa = ldmatrix_x4<false>(
            smem_u32_addr(&sm.s_q[a_r][(a_c8 ^ (a_r & 7)) * 8]));
#pragma unroll
        for (int nb = 0; nb < 4; nb += 2) {
          const int b_r = wn * 32 + nb * 8 + ((lane >> 4) * 8) + (lane & 7);
          const int b_c8 = k_c8 + ((lane >> 3) & 1);
          const uint4 kb = ldmatrix_x4<false>(
              smem_u32_addr(&sm.s_k[b_r][(b_c8 ^ (b_r & 7)) * 8]));
          mma_m16n8k8_pair_f16_f32(d1[nb][0], d1[nb][1], d1[nb][2], d1[nb][3],
                                   qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
          mma_m16n8k8_pair_f16_f32(d1[nb + 1][0], d1[nb + 1][1], d1[nb + 1][2],
                                   d1[nb + 1][3], qa.x, qa.y, qa.z, qa.w,
                                   kb.z, kb.w);
        }
      }

      const float w_lo =
          (q_weights != nullptr && r_lo_ok)
              ? __ldg(q_weights + static_cast<size_t>(row0 + r_lo) * idx_heads + h)
              : 1.0f;
      const float w_hi =
          (q_weights != nullptr && r_hi_ok)
              ? __ldg(q_weights + static_cast<size_t>(row0 + r_hi) * idx_heads + h)
              : 1.0f;
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        const int ce = wn * 32 + nb * 8 + 2 * t;
        const float ks0e = sm.s_ks0[ce];
        const float ks0o = sm.s_ks0[ce + 1];
        const float ks1e = sm.s_ks1[ce];
        const float ks1o = sm.s_ks1[ce + 1];
        tot[nb][0] = fmaf(fmaxf(fmaf(d0[nb][0], ks0e, d1[nb][0] * ks1e), 0.0f),
                          w_lo, tot[nb][0]);
        tot[nb][1] = fmaf(fmaxf(fmaf(d0[nb][1], ks0o, d1[nb][1] * ks1o), 0.0f),
                          w_lo, tot[nb][1]);
        tot[nb][2] = fmaf(fmaxf(fmaf(d0[nb][2], ks0e, d1[nb][2] * ks1e), 0.0f),
                          w_hi, tot[nb][2]);
        tot[nb][3] = fmaf(fmaxf(fmaf(d0[nb][3], ks0o, d1[nb][3] * ks1o), 0.0f),
                          w_hi, tot[nb][3]);
      }
      __syncthreads();
    }

    auto store_row = [&](int r_local, int sub_off) {
      if (((cur_mask >> r_local) & 1u) == 0u) return;
      const int32_t r_global = row0 + r_local;
      const int32_t vis = sm.s_row_vis[r_local];
      half* out_row =
          out_scores + static_cast<size_t>(r_global) * score_stride;
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int c_local = wn * 32 + nb * 8 + 2 * t + e;
          const int32_t c_global = col0 + c_local;
          if (c_global < score_stride) {
            const int32_t cpos = c_global * dcp_step + dcp_rank;
            if (cpos < 0 || cpos >= vis) {
              out_row[c_global] = __float2half(-65504.0f);
            } else if (sm.s_k_slot[c_local] >= 0) {
              out_row[c_global] = __float2half(tot[nb][sub_off + e]);
            }
          }
        }
      }
    };
    store_row(r_lo, 0);
    store_row(r_hi, 2);
    __syncthreads();
  }
}

__global__ __launch_bounds__(128, 4) void mla_index_score_int8_dcp_sm75_kernel(
    const half* __restrict__ q_idx, const int8_t* __restrict__ k_i8,
    const float* __restrict__ k_scales, const float* __restrict__ q_weights,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ cand_blocks, half* __restrict__ out_scores,
    half* __restrict__ out_blk_max, int32_t* __restrict__ out_owned_lb,
    int32_t* __restrict__ out_owned_counts, int32_t num_rows, int32_t idx_heads,
    int32_t page_size_comp, int32_t max_blocks_per_seq,
    int32_t max_owned_blocks, int32_t ratio, int32_t max_comp_len,
    int32_t score_stride, int32_t num_cand_blocks, int32_t dcp_size,
    int32_t dcp_rank, int32_t v_dummy, int32_t p_dummy) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t idx_c = static_cast<int32_t>(blockIdx.x) * 4 +
                        (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (row >= num_rows || idx_c >= score_stride) return;

  const int32_t seq = token_to_seq[row];
  const int32_t pos = positions[row];
  const int32_t vis = min(max_comp_len, (pos + 1) / max(1, ratio));
  const int32_t dcp_shift = __ffs(max(1, dcp_size)) - 1;
  const int32_t phys_bs = max(1, page_size_comp >> dcp_shift);

  int32_t cpos = -1;
  if (num_cand_blocks > 0 && cand_blocks != nullptr) {
    const int32_t cb = idx_c >> 3;
    if (cb < num_cand_blocks) {
      const int32_t blk8 =
          cand_blocks[static_cast<size_t>(row) * num_cand_blocks + cb];
      if (blk8 >= 0) cpos = blk8 * 8 + (idx_c & 7);
    }
  } else {
    cpos = idx_c * max(1, dcp_size) + dcp_rank;
  }

  if (cpos < 0 || cpos >= vis) {
    if (lane == 0) {
      out_scores[static_cast<size_t>(row) * score_stride + idx_c] =
          __float2half(-65504.0f);
    }
    return;
  }

  const int32_t lblk = cpos / page_size_comp;
  const int32_t vblk =
      block_table[static_cast<size_t>(seq) * max_blocks_per_seq + lblk];
  if (vblk < 0) return;
  const int32_t pblk = (v_dummy > 0 && vblk == v_dummy) ? p_dummy : vblk;
  const int32_t boff = (cpos % page_size_comp) >> dcp_shift;
  const size_t slot = static_cast<size_t>(pblk) * phys_bs + boff;
  const int8_t* kp = k_i8 + slot * 128;
  const float ks0 = k_scales[slot * 2 + 0];
  const float ks1 = k_scales[slot * 2 + 1];
  const half* qb = q_idx + static_cast<size_t>(row) * idx_heads * 128;

  float total = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const half* qp = qb + static_cast<size_t>(h) * 128;
    float d0 = 0.0f, d1 = 0.0f;
    d0 = fmaf(__half2float(__ldg(qp + lane)),
              static_cast<float>(__ldcs(kp + lane)), d0);
    d0 = fmaf(__half2float(__ldg(qp + lane + 32)),
              static_cast<float>(__ldcs(kp + lane + 32)), d0);
    d1 = fmaf(__half2float(__ldg(qp + lane + 64)),
              static_cast<float>(__ldcs(kp + lane + 64)), d1);
    d1 = fmaf(__half2float(__ldg(qp + lane + 96)),
              static_cast<float>(__ldcs(kp + lane + 96)), d1);
    const float hs = fmaxf(warp_reduce_sum(d0 * ks0 + d1 * ks1), 0.0f);
    const float w = (q_weights != nullptr)
                        ? __ldg(q_weights + static_cast<size_t>(row) * idx_heads + h)
                        : 1.0f;
    total = fmaf(hs, w, total);
  }
  if (lane == 0) {
    out_scores[static_cast<size_t>(row) * score_stride + idx_c] =
        __float2half(total);
    if (out_blk_max != nullptr && (idx_c & 7) == 0) {
      out_blk_max[static_cast<size_t>(row) * (score_stride >> 3) + (idx_c >> 3)] =
          __float2half(total);
    }
  }
  (void)out_owned_lb;
  (void)out_owned_counts;
  (void)max_owned_blocks;
}

__global__ __launch_bounds__(128, 2) void mla_dcp_int8_attn_sm75_kernel(
    const half* __restrict__ q_fp16, const half* __restrict__ win_ring,
    const half* __restrict__ kv_normed,
    const int32_t* __restrict__ query_start_loc,
    const int8_t* __restrict__ comp_i8, const float* __restrict__ comp_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local,
    float* __restrict__ lse_local, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t local_q_heads,
    int32_t head_dim, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t ratio, int32_t window_size, int32_t win_ring_len, int32_t topk,
    int32_t dcp_size, int32_t dcp_rank, int32_t v_dummy, int32_t p_dummy,
    float softmax_scale) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t sub = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || qh >= local_q_heads || sub >= dcp_size) return;

  const int32_t seq = token_to_seq[tok];
  const int32_t pos = positions[token_offset + tok];
  const int32_t slot = (seq >= 0) ? state_slots[seq] : -1;
  // Prefill steps commit the window ring after the attention: the positions of
  // this step are read from kv_normed.
  const int32_t q_start =
      (seq >= 0 && kv_normed != nullptr) ? query_start_loc[seq] : 0;
  const int32_t first_pos = (seq >= 0 && kv_normed != nullptr)
                                ? positions[q_start]
                                : 0x7FFFFFFF;
  const size_t q_sub_stride =
      static_cast<size_t>(num_tokens) * local_q_heads * head_dim;
  const size_t q_head_off = static_cast<size_t>(tok) * local_q_heads + qh;
  const half* qp =
      q_fp16 + static_cast<size_t>(sub) * q_sub_stride + q_head_off * head_dim;

  extern __shared__ float s_o[];
  __shared__ float s_w[4];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  for (int d = tid; d < head_dim; d += 128) s_o[d] = 0.0f;
  __syncthreads();

  float m_i = kNegInf;
  float l_i = 0.0f;

  // 1. Sliding window keys (owned by rank 0 in DCP, or all ranks if dcp_size==1)
  if (dcp_rank == 0 && win_ring != nullptr && window_size > 0 && slot >= 0) {
    const int32_t w_beg = max(0, pos - window_size + 1);
    for (int32_t p = w_beg; p <= pos; ++p) {
      const half* kp =
          (p >= first_pos)
              ? kv_normed + static_cast<size_t>(q_start + (p - first_pos)) * head_dim
              : win_ring + (static_cast<size_t>(slot) * win_ring_len +
                            (p % win_ring_len)) *
                               head_dim;
      float dot = 0.0f;
      for (int d = tid; d < head_dim; d += 128) {
        dot = fmaf(__half2float(__ldg(qp + d)), __half2float(__ldcs(kp + d)),
                   dot);
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_w[warp] = dot;
      __syncthreads();
      const float sc = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * softmax_scale;
      const float m_new = fmaxf(m_i, sc);
      const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
      const float pw = __expf(sc - m_new);
      l_i = l_i * eo + pw;
      m_i = m_new;
      for (int d = tid; d < head_dim; d += 128) {
        s_o[d] = fmaf(pw, __half2float(__ldcs(kp + d)), s_o[d] * eo);
      }
      __syncthreads();
    }
  }

  // 2. Compressed INT8 top-k keys owned by dcp_rank
  if (ratio > 0 && comp_i8 != nullptr && comp_scales != nullptr &&
      topk_indices != nullptr && topk > 0 && seq >= 0) {
    const int32_t comp_bs = max(1, block_size / ratio);
    const int32_t* bt =
        block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int32_t* tk = topk_indices + static_cast<size_t>(tok) * topk;
    // Resolve this rank's rows of the whole list in parallel (-1: not held here);
    // the loop below attends them in list order.
    int32_t* s_row = reinterpret_cast<int32_t*>(s_o + head_dim);
    for (int ki = tid; ki < topk; ki += 128) {
      int32_t row = -1;
      const int32_t cpos = tk[ki];
      if (cpos >= 0 && cpos / comp_bs < max_blocks_per_seq) {
        const int32_t pblk = onecat::sm75::dcp_phys_block(
            bt[cpos / comp_bs], dcp_size, dcp_rank, v_dummy, p_dummy);
        if (pblk >= 0) row = pblk * comp_bs + cpos % comp_bs;
      }
      s_row[ki] = row;
    }
    __syncthreads();
    for (int ki = 0; ki < topk; ++ki) {
      if (s_row[ki] < 0) continue;
      const size_t cslot = static_cast<size_t>(s_row[ki]);
      const int8_t* kp = comp_i8 + cslot * head_dim;
      const float* ksc = comp_scales + cslot * (head_dim >> 6);

      float dot = 0.0f;
      for (int d = tid; d < head_dim; d += 128) {
        const float kv = static_cast<float>(__ldcs(kp + d)) * __ldg(ksc + (d >> 6));
        dot = fmaf(__half2float(__ldg(qp + d)), kv, dot);
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_w[warp] = dot;
      __syncthreads();
      const float sc = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * softmax_scale;
      const float m_new = fmaxf(m_i, sc);
      const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
      const float pw = __expf(sc - m_new);
      l_i = l_i * eo + pw;
      m_i = m_new;
      for (int d = tid; d < head_dim; d += 128) {
        const float kv = static_cast<float>(__ldcs(kp + d)) * __ldg(ksc + (d >> 6));
        s_o[d] = fmaf(pw, kv, s_o[d] * eo);
      }
      __syncthreads();
    }
  }

  half* out_sub =
      (peer_stride_bytes > 0)
          ? reinterpret_cast<half*>(static_cast<uint8_t*>(out_local) +
                                    static_cast<int64_t>(sub) *
                                        peer_stride_bytes)
          : (static_cast<half*>(out_local) +
             static_cast<size_t>(sub) * q_sub_stride);
  float* lse_sub =
      (peer_stride_bytes > 0)
          ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(lse_local) +
                                     static_cast<int64_t>(sub) *
                                         peer_stride_bytes)
          : (lse_local +
             static_cast<size_t>(sub) * num_tokens * local_q_heads);

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  for (int d = tid; d < head_dim; d += 128) {
    out_sub[q_head_off * head_dim + d] = __float2half(s_o[d] * inv_l);
  }
  if (tid == 0) {
    lse_sub[q_head_off] = (l_i > 0.0f) ? (m_i + __logf(l_i)) : -INFINITY;
  }
}

__global__ __launch_bounds__(128, 4) void mla_dcp_combine_invrope_sm75_kernel(
    const void* __restrict__ out_partials,
    const float* __restrict__ lse_partials,
    const float* __restrict__ attn_sink, const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions, half* __restrict__ out_fp16,
    int64_t peer_stride_bytes, int32_t num_tokens, int32_t num_q_heads,
    int32_t head_dim, int32_t num_shards, int32_t max_position,
    int32_t group2_layout, int32_t out_group_stride_tokens,
    int32_t out_token_offset) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || qh >= num_q_heads) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const size_t head_off = static_cast<size_t>(tok) * num_q_heads + qh;
  const size_t o_sub_stride =
      static_cast<size_t>(num_tokens) * num_q_heads * head_dim;
  const size_t l_sub_stride = static_cast<size_t>(num_tokens) * num_q_heads;

  float m_max = (attn_sink != nullptr) ? __ldg(attn_sink + qh) : kNegInf;
  for (int s = 0; s < num_shards; ++s) {
    const float* lp =
        (peer_stride_bytes > 0)
            ? reinterpret_cast<const float*>(
                  reinterpret_cast<const uint8_t*>(lse_partials) +
                  static_cast<int64_t>(s) * peer_stride_bytes)
            : (lse_partials + static_cast<size_t>(s) * l_sub_stride);
    m_max = fmaxf(m_max, lp[head_off]);
  }

  float denom =
      (attn_sink != nullptr && m_max > kNegInf * 0.5f)
          ? __expf(__ldg(attn_sink + qh) - m_max)
          : 0.0f;
  for (int s = 0; s < num_shards; ++s) {
    const float* lp =
        (peer_stride_bytes > 0)
            ? reinterpret_cast<const float*>(
                  reinterpret_cast<const uint8_t*>(lse_partials) +
                  static_cast<int64_t>(s) * peer_stride_bytes)
            : (lse_partials + static_cast<size_t>(s) * l_sub_stride);
    const float lse = lp[head_off];
    if (lse > kNegInf * 0.5f) denom += __expf(lse - m_max);
  }
  const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

  extern __shared__ float s_v[];
  for (int d = tid; d < head_dim; d += 128) s_v[d] = 0.0f;
  for (int s = 0; s < num_shards; ++s) {
    const float* lp =
        (peer_stride_bytes > 0)
            ? reinterpret_cast<const float*>(
                  reinterpret_cast<const uint8_t*>(lse_partials) +
                  static_cast<int64_t>(s) * peer_stride_bytes)
            : (lse_partials + static_cast<size_t>(s) * l_sub_stride);
    const float lse = lp[head_off];
    if (!(lse > kNegInf * 0.5f)) continue;
    const float weight = __expf(lse - m_max);
    const half* op =
        (peer_stride_bytes > 0)
            ? reinterpret_cast<const half*>(
                  static_cast<const uint8_t*>(out_partials) +
                  static_cast<int64_t>(s) * peer_stride_bytes)
            : (static_cast<const half*>(out_partials) +
               static_cast<size_t>(s) * o_sub_stride);
    for (int d = tid; d < head_dim; d += 128) {
      s_v[d] = fmaf(weight, __half2float(op[head_off * head_dim + d]), s_v[d]);
    }
  }
  for (int d = tid; d < head_dim; d += 128) s_v[d] *= inv_d;
  __syncthreads();

  if (cos_sin != nullptr && positions != nullptr && head_dim >= 64 && tid < 32) {
    int32_t pos = positions[tok];
    if (pos < 0) pos = 0;
    if (pos >= max_position) pos = max_position - 1;
    const float c = cos_sin[static_cast<size_t>(pos) * 64 + tid];
    const float s = -cos_sin[static_cast<size_t>(pos) * 64 + 32 + tid];
    const int base = head_dim - 64;
    const int pair = base + 2 * tid;
    const float x0 = s_v[pair];
    const float x1 = s_v[pair + 1];
    s_v[pair] = fmaf(x0, c, -x1 * s);
    s_v[pair + 1] = fmaf(x1, c, x0 * s);
  }
  __syncthreads();

  // A chunked step writes its rows at out_token_offset in either layout.
  size_t dst_head_off =
      head_off + static_cast<size_t>(out_token_offset) * num_q_heads;
  if (group2_layout != 0) {
    const int32_t half_h = num_q_heads >> 1;
    const int32_t grp = (qh >= half_h) ? 1 : 0;
    const int32_t lh = qh - grp * half_h;
    dst_head_off =
        (static_cast<size_t>(grp) * out_group_stride_tokens +
         (out_token_offset + tok)) *
            half_h +
        lh;
  }
  for (int d = tid; d < head_dim; d += 128) {
    out_fp16[dst_head_off * head_dim + d] = __float2half(s_v[d]);
  }
}

}  // namespace

// ============================================================================
// Public C ABI Exports (14 Symbols)
// ============================================================================

extern "C" OnecatStatus onecat_attn_mla_index_score_partial(
    OnecatSession sess, const OnecatMlaIndexPartialDesc* desc,
    OnecatStream stream) {
  if (!desc || desc->num_rows <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mip");
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->max_comp_len, 4)),
                  static_cast<unsigned>(desc->num_rows));
  mla_index_score_partial_sm75_kernel<false><<<
      grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q_idx_fp16),
      static_cast<const half*>(desc->k_idx_cache_fp16), desc->q_weights_fp32,
      desc->block_table, desc->token_to_seq, desc->positions, desc->out_scores,
      desc->num_rows, desc->idx_heads, desc->page_size_comp,
      desc->max_blocks_per_seq, desc->ratio, desc->max_comp_len);
  return check_kernel_launch("mla_index_score_partial_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_index_score_partial_fp16(
    OnecatSession sess, const OnecatMlaIndexPartialDesc* desc,
    OnecatStream stream) {
  if (!desc || desc->num_rows <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mip16");
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->max_comp_len, 4)),
                  static_cast<unsigned>(desc->num_rows));
  mla_index_score_partial_sm75_kernel<true><<<
      grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q_idx_fp16),
      static_cast<const half*>(desc->k_idx_cache_fp16), desc->q_weights_fp32,
      desc->block_table, desc->token_to_seq, desc->positions, desc->out_scores,
      desc->num_rows, desc->idx_heads, desc->page_size_comp,
      desc->max_blocks_per_seq, desc->ratio, desc->max_comp_len);
  return check_kernel_launch("mla_index_score_partial_fp16_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_index_topk_causal(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_rows <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mtk");
  mla_index_topk_causal_sm75_kernel<false><<<
      static_cast<unsigned>(desc->num_rows), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      desc->scores, desc->positions, desc->out_topk_i32, desc->num_rows,
      desc->ratio, desc->max_comp_len, desc->topk);
  return check_kernel_launch("mla_index_topk_causal_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_index_topk_causal_fp16(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_rows <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mtk16");
  mla_index_topk_causal_sm75_kernel<true><<<
      static_cast<unsigned>(desc->num_rows), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      desc->scores, desc->positions, desc->out_topk_i32, desc->num_rows,
      desc->ratio, desc->max_comp_len, desc->topk);
  return check_kernel_launch("mla_index_topk_causal_fp16_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_ring_prep_fp16(
    const OnecatMlaRingPrepDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_attn_mla_ring_prep_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->q_inout || !desc->kv_raw_fp16 || !desc->kv_norm_w_fp16 ||
      !desc->cos_sin_cache || !desc->positions || desc->num_q_heads <= 0 ||
      desc->head_dim != 512 || desc->max_position <= 0 ||
      (desc->direct_ring_write != 0 &&
       (!desc->win_ring_fp16 || !desc->token_to_seq || !desc->state_slots ||
        desc->win_ring_len <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring_prep_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mrp");
  mla_ring_prep_sm75_kernel<<<static_cast<unsigned>(desc->num_tokens), 128, 0,
                              onecat::detail::unwrap_stream(stream)>>>(
      static_cast<half*>(desc->q_inout),
      static_cast<const half*>(desc->kv_raw_fp16),
      static_cast<const half*>(desc->kv_norm_w_fp16),
      static_cast<half*>(desc->kv_normed_out_fp16),
      static_cast<half*>(desc->win_ring_fp16), desc->cos_sin_cache,
      desc->token_to_seq, desc->state_slots, desc->positions, desc->num_tokens,
      desc->num_q_heads, desc->win_ring_len, desc->max_position,
      desc->norm_eps, desc->direct_ring_write);
  return check_kernel_launch("mla_ring_prep_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_ring_prep_dcp_ag_fp16(
    OnecatComm comm, const OnecatMlaRingPrepDesc* desc, void* q_ag_out_fp16,
    OnecatStream stream) {
  OnecatStatus st = onecat_attn_mla_ring_prep_fp16(desc, stream);
  if (st != ONECAT_OK) return st;
  if (comm != nullptr && q_ag_out_fp16 != nullptr && desc != nullptr &&
      desc->q_inout != nullptr) {
    const size_t cnt = static_cast<size_t>(desc->num_tokens) *
                       desc->num_q_heads * desc->head_dim;
    return onecat_comm_all_gather(comm, desc->q_inout, q_ag_out_fp16, cnt,
                                  ONECAT_DTYPE_FP16, stream);
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_attn_mla_ring_commit_fp16(
    const OnecatMlaRingCommitDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_seqs <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mrc");
  mla_ring_commit_sm75_kernel<<<static_cast<unsigned>(desc->num_seqs), 128, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->kv_normed_fp16),
      static_cast<half*>(desc->win_ring_fp16), desc->query_start_loc,
      desc->state_slots, desc->positions, desc->num_seqs, desc->window_size,
      desc->win_ring_len);
  return check_kernel_launch("mla_ring_commit_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_index_score_int8_dcp(
    OnecatSession sess, const OnecatMlaIndexInt8Desc* desc,
    OnecatStream stream) {
  if (!desc || desc->num_rows <= 0) return ONECAT_OK;
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mi8");
  if (desc->num_rows >= 16 && desc->num_cand_blocks == 0 &&
      desc->cand_blocks == nullptr && desc->out_blk_max_fp16 == nullptr &&
      desc->idx_heads > 0 && desc->score_stride > 0 &&
      ((reinterpret_cast<uintptr_t>(desc->q_idx_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->k_idx_cache_i8) & 7u) == 0u)) {
    static std::atomic<uint32_t> s_carveout_mask{0u};
    const uint32_t bit = 1u << (dev & 31);
    if ((s_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(
          reinterpret_cast<const void*>(
              mla_index_score_int8_dcp_prefill_tc_sm75_kernel),
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_carveout_mask.fetch_or(bit, std::memory_order_release);
    }
    const dim3 tc_grid(static_cast<unsigned>(ceil_div(desc->score_stride, 64)),
                       static_cast<unsigned>(ceil_div(desc->num_rows, 32)));
    mla_index_score_int8_dcp_prefill_tc_sm75_kernel<<<
        tc_grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->q_idx_fp16),
        static_cast<const int8_t*>(desc->k_idx_cache_i8),
        desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
        desc->token_to_seq, desc->positions,
        static_cast<half*>(desc->out_scores_fp16), desc->num_rows,
        desc->idx_heads, desc->page_size_comp, desc->max_blocks_per_seq,
        desc->ratio, desc->max_comp_len, desc->score_stride, desc->dcp_size,
        desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block);
    return check_kernel_launch("mla_index_score_int8_dcp_prefill_tc_sm75");
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->score_stride, 4)),
                  static_cast<unsigned>(desc->num_rows));
  mla_index_score_int8_dcp_sm75_kernel<<<
      grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q_idx_fp16),
      static_cast<const int8_t*>(desc->k_idx_cache_i8), desc->k_idx_scales_fp32,
      desc->q_weights_fp32, desc->block_table, desc->token_to_seq,
      desc->positions, desc->cand_blocks,
      static_cast<half*>(desc->out_scores_fp16),
      static_cast<half*>(desc->out_blk_max_fp16), desc->out_owned_lb,
      desc->out_owned_counts, desc->num_rows, desc->idx_heads,
      desc->page_size_comp, desc->max_blocks_per_seq, desc->max_owned_blocks,
      desc->ratio, desc->max_comp_len, desc->score_stride,
      desc->num_cand_blocks, desc->dcp_size, desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block);
  return check_kernel_launch("mla_index_score_int8_dcp_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_dcp_int8(
    OnecatSession sess, const OnecatMlaDcpInt8AttnDesc* desc,
    OnecatStream stream) {
  if (!desc || desc->num_tokens <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mdi8");
  const int32_t dcp_size = max(1, desc->dcp_size);
  if ((dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->local_q_heads),
                  static_cast<unsigned>(dcp_size));
  // s_o[head_dim] and the compressed row list [topk].
  const size_t smem =
      static_cast<size_t>(desc->head_dim + max(0, desc->topk)) * sizeof(float);
  if (smem + 64u > kSm75MaxSharedBytes) return ONECAT_ERR_UNSUPPORTED;
  mla_dcp_int8_attn_sm75_kernel<<<grid, 128, smem,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q_fp16),
      static_cast<const half*>(desc->win_ring_fp16),
      static_cast<const half*>(desc->kv_normed_fp16), desc->query_start_loc,
      static_cast<const int8_t*>(desc->comp_cache_i8), desc->comp_scales_fp32,
      desc->block_table, desc->token_to_seq, desc->state_slots, desc->positions,
      desc->topk_indices, desc->out_local_fp16, desc->lse_local_fp32,
      desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
      desc->local_q_heads, desc->head_dim, desc->max_blocks_per_seq,
      desc->block_size, desc->ratio, desc->window_size, desc->win_ring_len,
      desc->topk, dcp_size, desc->dcp_rank, desc->virtual_dummy_block,
      desc->phys_dummy_block, desc->softmax_scale);
  return check_kernel_launch("mla_dcp_int8_attn_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_dcp_combine_invrope(
    const OnecatMlaDcpCombineDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "mdc");
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_q_heads));
  const size_t smem = static_cast<size_t>(desc->head_dim) * sizeof(float);
  if (smem + 64u > kSm75MaxSharedBytes) return ONECAT_ERR_UNSUPPORTED;
  mla_dcp_combine_invrope_sm75_kernel<<<grid, 128, smem,
                                        onecat::detail::unwrap_stream(stream)>>>(
      desc->out_partials_fp16, desc->lse_partials_fp32, desc->attn_sink_fp32,
      desc->cos_sin_cache, desc->positions, static_cast<half*>(desc->out_fp16),
      desc->peer_stride_bytes, desc->num_tokens, desc->num_q_heads,
      desc->head_dim, desc->num_shards, desc->max_position, desc->group2_layout,
      desc->out_group_stride_tokens, desc->out_token_offset);
  return check_kernel_launch("mla_dcp_combine_invrope_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_dcp_int8_p2p(
    OnecatSession sess, OnecatComm comm, const OnecatMlaDcpInt8AttnDesc* desc,
    OnecatStream stream) {
  (void)sess; (void)comm; (void)desc; (void)stream;
  onecat::detail::set_last_error(
      "onecat_attn_mla_dcp_int8_p2p: full-mesh NVLink P2P TP4/8 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_attn_mla_dcp_int8_ll_fused(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* attn_desc,
    const OnecatMlaDcpCombineDesc* combine_desc, void* precompact_cache_buf,
    int32_t reuse_precompact, OnecatStream stream) {
  (void)sess; (void)comm; (void)attn_desc; (void)combine_desc;
  (void)precompact_cache_buf; (void)reuse_precompact; (void)stream;
  onecat::detail::set_last_error(
      "onecat_attn_mla_dcp_int8_ll_fused: full-mesh NVLink P2P TP4/8 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_attn_mla_idx_rope_qw_dcp_ag(
    OnecatComm comm, const void* q_in_fp16, const void* x_hidden_fp16,
    const void* weights_proj_fp16, const float* cos_sin_cache,
    const int32_t* positions, void* q_ag_out_fp16, float* w_ag_out_fp32,
    int32_t num_tokens, int32_t max_position, float weight_scale,
    OnecatStream stream) {
  (void)comm; (void)q_in_fp16; (void)x_hidden_fp16; (void)weights_proj_fp16;
  (void)cos_sin_cache; (void)positions; (void)q_ag_out_fp16;
  (void)w_ag_out_fp32; (void)num_tokens; (void)max_position;
  (void)weight_scale; (void)stream;
  onecat::detail::set_last_error(
      "onecat_attn_mla_idx_rope_qw_dcp_ag: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_attn_mla_dcp_ll_all_gather_u64(
    OnecatComm comm, const uint64_t* src_u64, uint64_t* dst_u64,
    int32_t count_u64, OnecatStream stream) {
  if (count_u64 <= 0) return ONECAT_OK;
  return onecat_comm_all_gather(comm, src_u64, dst_u64,
                                static_cast<size_t>(count_u64) * 2u,
                                ONECAT_DTYPE_INT32, stream);
}

__global__ __launch_bounds__(128, 2) void mla_dcp_latent576_sm75_kernel(
    const half* __restrict__ q_fp16, const half* __restrict__ win_ring_fp16,
    const half* __restrict__ kv_cur_fp16,
    const int8_t* __restrict__ c_kv_cache_i8,
    const float* __restrict__ c_kv_scales_fp32,
    const half* __restrict__ k_rope_cache_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t local_q_heads,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_size, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    float softmax_scale) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || grp >= dcp_size || h >= local_q_heads) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t seq = token_to_seq[tok];
  const int32_t pos = positions[token_offset + tok];
  const int32_t slot = (seq >= 0 && state_slots) ? state_slots[seq] : -1;
  const int32_t q_start = (seq >= 0) ? query_start_loc[seq] : 0;
  const int32_t first_pos =
      (seq >= 0 && kv_cur_fp16) ? positions[q_start] : 0x7FFFFFFF;
  const int32_t dcp_mask = dcp_size - 1;
  int32_t dcp_shift = 0;
  while ((1 << dcp_shift) < dcp_size) ++dcp_shift;

  const half* qp =
      q_fp16 +
      ((static_cast<size_t>(grp) * num_tokens + tok) * local_q_heads + h) * 576;

  __shared__ float s_dot[4];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m_val = kNegInf;
  float l_val = 0.0f;

  auto attend_key = [&](float c0, float c1, float c2, float c3, float dot_r) {
    float p = fmaf(__half2float(qp[tid]), c0,
                   fmaf(__half2float(qp[tid + 128]), c1,
                        fmaf(__half2float(qp[tid + 256]), c2,
                             __half2float(qp[tid + 384]) * c3)));
    p = warp_reduce_sum(p);
    if ((tid & 31) == 0) s_dot[tid >> 5] = p;
    __syncthreads();
    const float sc =
        ((s_dot[0] + s_dot[1]) + (s_dot[2] + s_dot[3]) + dot_r) * softmax_scale;
    const float m_new = fmaxf(m_val, sc);
    const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
    const float w = expf(sc - m_new);
    acc[0] = fmaf(acc[0], alpha, w * c0);
    acc[1] = fmaf(acc[1], alpha, w * c1);
    acc[2] = fmaf(acc[2], alpha, w * c2);
    acc[3] = fmaf(acc[3], alpha, w * c3);
    l_val = l_val * alpha + w;
    m_val = m_new;
    __syncthreads();
  };

  if (window_size > 0 && seq >= 0 && pos >= 0 && slot >= 0 && win_ring_fp16) {
    const int32_t win_start =
        (pos >= window_size) ? (pos - window_size + 1) : 0;
    const int32_t win_cap = min(pos - win_start + 1, 128);
    const half* sring =
        win_ring_fp16 + static_cast<size_t>(slot) * win_ring_len * 576;
    for (int32_t ki = 0; ki < win_cap; ++ki) {
      if (dcp_mask != 0 && (((ki >> 4) & dcp_mask) != dcp_rank)) continue;
      const int32_t wp = win_start + ki;
      const half* kp =
          (kv_cur_fp16 && wp >= first_pos)
              ? (kv_cur_fp16 +
                 static_cast<size_t>(q_start + (wp - first_pos)) * 576)
              : (sring + static_cast<size_t>(wp % win_ring_len) * 576);
      float rp = (tid < 64) ? (__half2float(qp[512 + tid]) *
                               __half2float(kp[512 + tid]))
                            : 0.0f;
      rp = warp_reduce_sum(rp);
      if ((tid & 31) == 0) s_dot[tid >> 5] = rp;
      __syncthreads();
      const float dot_r = s_dot[0] + s_dot[1];
      __syncthreads();
      attend_key(__half2float(kp[tid]), __half2float(kp[tid + 128]),
                 __half2float(kp[tid + 256]), __half2float(kp[tid + 384]),
                 dot_r);
    }
  }

  if (topk > 0 && seq >= 0 && pos >= 0 && c_kv_cache_i8 && c_kv_scales_fp32 &&
      k_rope_cache_fp16 && block_table && topk_indices) {
    const int32_t* sbt =
        block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int32_t* tkp = topk_indices + static_cast<size_t>(tok) * topk;
    for (int32_t i = 0; i < topk; ++i) {
      const int32_t tk = tkp[i];
      if (tk < 0 || tk > pos) continue;
      const int32_t lb = tk / block_size;
      if (lb < 0 || lb >= max_blocks_per_seq) continue;
      const int32_t vb = sbt[lb];
      if (vb < 0) continue;
      int32_t pb = -1;
      if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
        pb = phys_dummy_block;
      } else if (dcp_mask == 0) {
        pb = vb;
      } else if ((vb & dcp_mask) == dcp_rank) {
        pb = vb >> dcp_shift;
      }
      if (pb < 0) continue;
      const size_t row =
          static_cast<size_t>(pb) * block_size + (tk % block_size);
      const int8_t* ck = c_kv_cache_i8 + row * 512;
      const float* sc = c_kv_scales_fp32 + row * 8;
      const half* kr = k_rope_cache_fp16 + row * 64;
      float rp = (tid < 64)
                     ? (__half2float(qp[512 + tid]) * __half2float(kr[tid]))
                     : 0.0f;
      rp = warp_reduce_sum(rp);
      if ((tid & 31) == 0) s_dot[tid >> 5] = rp;
      __syncthreads();
      const float dot_r = s_dot[0] + s_dot[1];
      __syncthreads();
      attend_key(static_cast<float>(ck[tid]) * sc[tid >> 6],
                 static_cast<float>(ck[tid + 128]) * sc[(tid + 128) >> 6],
                 static_cast<float>(ck[tid + 256]) * sc[(tid + 256) >> 6],
                 static_cast<float>(ck[tid + 384]) * sc[(tid + 384) >> 6],
                 dot_r);
    }
  }

  auto* out_slot = reinterpret_cast<half*>(
      static_cast<uint8_t*>(out_local_fp16) +
      static_cast<int64_t>(grp) * peer_stride_bytes);
  auto* lse_slot = reinterpret_cast<float*>(
      reinterpret_cast<uint8_t*>(lse_local_fp32) +
      static_cast<int64_t>(grp) * peer_stride_bytes);
  if (tid == 0) {
    lse_slot[static_cast<size_t>(tok) * local_q_heads + h] =
        (l_val > 0.0f) ? (m_val + logf(l_val)) : kNegInf;
  }
  const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  half* odst =
      out_slot + (static_cast<size_t>(tok) * local_q_heads + h) * 512;
  odst[tid] = __float2half_rn(acc[0] * inv);
  odst[tid + 128] = __float2half_rn(acc[1] * inv);
  odst[tid + 256] = __float2half_rn(acc[2] * inv);
  odst[tid + 384] = __float2half_rn(acc[3] * inv);
}

extern "C" OnecatStatus onecat_attn_mla_dcp_latent576(
    OnecatSession sess, const OnecatMlaDcpLatent576AttnDesc* desc,
    OnecatStream stream) {
  if (!desc || desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(target_dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_attn_mla_dcp_latent576");
  }
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(dcp_size),
                  static_cast<unsigned>(desc->local_q_heads));
  mla_dcp_latent576_sm75_kernel<<<grid, 128, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q_fp16),
      static_cast<const half*>(desc->win_ring_fp16),
      static_cast<const half*>(desc->kv_cur_fp16),
      static_cast<const int8_t*>(desc->c_kv_cache_i8), desc->c_kv_scales_fp32,
      static_cast<const half*>(desc->k_rope_cache_fp16), desc->block_table,
      desc->token_to_seq, desc->query_start_loc, desc->state_slots,
      desc->positions, desc->topk_indices, desc->out_local_fp16,
      desc->lse_local_fp32, desc->peer_stride_bytes, desc->num_tokens,
      desc->token_offset, desc->local_q_heads, desc->max_blocks_per_seq,
      desc->block_size, desc->window_size, desc->win_ring_len, desc->topk,
      dcp_size, desc->dcp_rank, desc->virtual_dummy_block,
      desc->phys_dummy_block, desc->softmax_scale);
  return check_kernel_launch("mla_dcp_latent576_sm75");
}

extern "C" OnecatStatus onecat_attn_mla_dcp_latent576_p2p(
    OnecatSession /*sess*/, OnecatComm /*comm*/,
    const OnecatMlaDcpLatent576AttnDesc* /*desc*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_attn_mla_dcp_latent576_p2p: full-mesh NVLink P2P TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_attn_mla_dcp_latent576_ll_fused(
    OnecatSession /*sess*/, OnecatComm /*comm*/,
    const OnecatMlaDcpLatent576AttnDesc* /*desc*/,
    const OnecatMlaDcpCombineDesc* /*combine_desc*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_attn_mla_dcp_latent576_ll_fused: full-mesh NVLink P2P TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_attn_mla_idx_wk_wproj_fused_fp8(
    const OnecatMlaIdxWkWprojDesc* /*desc*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_attn_mla_idx_wk_wproj_fused_fp8: unsupported on SM75 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

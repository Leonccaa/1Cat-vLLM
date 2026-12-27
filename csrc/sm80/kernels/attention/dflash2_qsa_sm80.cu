// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 DFlash2-7 Speculative Paged GQA + 5-Layer
// Context KV Write, and Qwen4 QSA Indexer Scorer + Sparse/Dense Attention.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_attention.h"

#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::qsa_detail {
OnecatStatus try_launch_qsa_index_score_prefill_tc16_sm80(
    const OnecatQsaScorerDesc* desc, int32_t min_sparse_cblocks,
    int32_t shard_rank, int32_t shard_count, cudaStream_t stream,
    bool* launched);
}  // namespace onecat::sm80::qsa_detail

namespace onecat::sm80::attn_detail {
OnecatStatus launch_qsa_dense_decode_gqa_splitk_sm80(
    const OnecatQsaDenseDecodeDesc* desc, cudaStream_t cu_stream);
OnecatStatus launch_qsa_sparse_decode_gqa_splitk_sm80(
    const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, cudaStream_t cu_stream);
}  // namespace onecat::sm80::attn_detail

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::warp_reduce_sum;

constexpr float kNegInf = -1e30f;

// ============================================================================
// 1. DFlash2-7 Context K-Norm + NeoX RoPE + KV Cache Write (D=128)
// ============================================================================

struct DfCtx5Pod {
  const half *kn0, *kn1, *kn2, *kn3, *kn4;
  half *kc0, *kc1, *kc2, *kc3, *kc4;
  half *vc0, *vc1, *vc2, *vc3, *vc4;
};

__global__ __launch_bounds__(128, 8) void dflash2_ctx_kv_5l_sm80_kernel(
    const half* __restrict__ ctx_kv_all, DfCtx5Pod pod,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, int32_t num_tokens,
    int32_t num_kv_heads, float rms_eps) {
  __shared__ float s_k[128];
  __shared__ float s_warp[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t lh = static_cast<int32_t>(blockIdx.y);
  const int32_t layer = lh / num_kv_heads;
  const int32_t head = lh % num_kv_heads;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || layer >= 5) return;

  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;

  const int32_t kv_dim = num_kv_heads * 128;
  const int64_t row_base =
      static_cast<int64_t>(tok) * (5ll * 2 * kv_dim) +
      static_cast<int64_t>(layer) * (2 * kv_dim);
  const half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * 128;
  const half* v_src =
      ctx_kv_all + row_base + kv_dim + static_cast<int64_t>(head) * 128;

  const half* knw =
      (layer == 0)
          ? pod.kn0
          : ((layer == 1)
                 ? pod.kn1
                 : ((layer == 2) ? pod.kn2
                                 : ((layer == 3) ? pod.kn3 : pod.kn4)));
  const float val = __half2float(__ldg(k_src + tid));
  const half v_val = __ldg(v_src + tid);
  s_k[tid] = val;

  if (knw != nullptr) {
    float sq = warp_reduce_sum(val * val);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
    __syncthreads();
    const float rstd =
        rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f) +
               rms_eps);
    s_k[tid] = val * rstd * __half2float(__ldg(knw + tid));
  }
  __syncthreads();

  if (tid < 64) {
    const int32_t pos = __ldg(positions + tok);
    const float* cs = cos_sin_cache + static_cast<int64_t>(pos) * 128;
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 64 + tid);
    const float x1 = s_k[tid];
    const float x2 = s_k[tid + 64];
    s_k[tid] = fmaf(x1, c, -x2 * s);
    s_k[tid + 64] = fmaf(x2, c, x1 * s);
  }
  __syncthreads();

  half* kc =
      (layer == 0)
          ? pod.kc0
          : ((layer == 1)
                 ? pod.kc1
                 : ((layer == 2) ? pod.kc2
                                 : ((layer == 3) ? pod.kc3 : pod.kc4)));
  half* vc =
      (layer == 0)
          ? pod.vc0
          : ((layer == 1)
                 ? pod.vc1
                 : ((layer == 2) ? pod.vc2
                                 : ((layer == 3) ? pod.vc3 : pod.vc4)));
  const int64_t dst_off =
      (static_cast<int64_t>(slot) * num_kv_heads + head) * 128 + tid;
  kc[dst_off] = __float2half_rn(s_k[tid]);
  vc[dst_off] = v_val;
}

__global__ __launch_bounds__(128, 8) void dflash2_ctx_kv_layer_sm80_kernel(
    const half* __restrict__ ctx_kv_all, const half* __restrict__ knw,
    half* __restrict__ kc, half* __restrict__ vc,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, int32_t layer, int32_t num_layers,
    int32_t num_tokens, int32_t num_kv_heads, float rms_eps) {
  __shared__ float s_k[128];
  __shared__ float s_warp[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || head >= num_kv_heads) return;

  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;

  const int32_t kv_dim = num_kv_heads * 128;
  const int64_t row_base =
      static_cast<int64_t>(tok) * (static_cast<int64_t>(num_layers) * 2 * kv_dim) +
      static_cast<int64_t>(layer) * (2 * kv_dim);
  const half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * 128;
  const half* v_src =
      ctx_kv_all + row_base + kv_dim + static_cast<int64_t>(head) * 128;

  const float val = __half2float(__ldg(k_src + tid));
  const half v_val = __ldg(v_src + tid);
  s_k[tid] = val;

  if (knw != nullptr) {
    float sq = warp_reduce_sum(val * val);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
    __syncthreads();
    const float rstd =
        rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f) +
               rms_eps);
    s_k[tid] = val * rstd * __half2float(__ldg(knw + tid));
  }
  __syncthreads();

  if (tid < 64) {
    const int32_t pos = __ldg(positions + tok);
    const float* cs = cos_sin_cache + static_cast<int64_t>(pos) * 128;
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 64 + tid);
    const float x1 = s_k[tid];
    const float x2 = s_k[tid + 64];
    s_k[tid] = fmaf(x1, c, -x2 * s);
    s_k[tid + 64] = fmaf(x2, c, x1 * s);
  }
  __syncthreads();

  const int64_t dst_off =
      (static_cast<int64_t>(slot) * num_kv_heads + head) * 128 + tid;
  kc[dst_off] = __float2half_rn(s_k[tid]);
  vc[dst_off] = v_val;
}

// ============================================================================
// 2. DFlash2-7 Paged GQA M=8 D=128 TensorCore Kernel (4 Warps/CTA)
//    Packs all 8 queries per seq into one mma.m16n8k16 pass over K/V ->
//    8x lower KV HBM traffic and 100% TensorCore QK^T + PV with zero spill!
// ============================================================================

__global__ __launch_bounds__(128, 4) void dflash2_paged_gqa_m8_sm80_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens, half* __restrict__ output,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t block_size, int32_t sliding_window,
    float softmax_scale, bool is_causal) {
  constexpr int kDim = 128;
  constexpr int kWarps = 4;
  constexpr int kVStride = 136;  // bank-free 272B stride for transpose read
  __shared__ __align__(16) half s_q[8][kDim];
  __shared__ union {
    half v[kWarps][8][kVStride];
    float o[kWarps][8][kDim];
  } smem;
  __shared__ float s_m[kWarps][8];
  __shared__ float s_l[kWarps][8];

  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (seq >= num_seqs || qh >= num_q_heads) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;

  // Load all 8 queries [8, 128] coalesced (1 uint4 = 8 halves per thread!)
  {
    const int32_t qr = tid >> 4;
    const int32_t qc8 = (tid & 15) << 3;
    const size_t q_off =
        (static_cast<size_t>(seq * 8 + qr) * num_q_heads + qh) * kDim + qc8;
    *reinterpret_cast<uint4*>(&s_q[qr][qc8]) =
        __ldg(reinterpret_cast<const uint4*>(q + q_off));
  }
  __syncthreads();

  const int32_t seq_len = __ldg(seq_lens + seq);
  const int32_t q0_end = is_causal ? min(seq_len, max(0, seq_len - 7)) : seq_len;
  const int32_t kv_min_all =
      (sliding_window > 0 && q0_end > sliding_window) ? (q0_end - sliding_window)
                                                      : 0;
  const int32_t kv_max_all = seq_len;

  const int32_t qe_my =
      is_causal ? min(seq_len, max(0, seq_len - 8 + g_id + 1)) : seq_len;
  const int32_t qs_my =
      (sliding_window > 0 && qe_my > sliding_window) ? (qe_my - sliding_window) : 0;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;

  float m_i = kNegInf;
  float l_i = 0.0f;
  float o[16][2];
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    o[nb][0] = 0.0f;
    o[nb][1] = 0.0f;
  }

  for (int32_t pos0 = kv_min_all + warp * 8; pos0 < kv_max_all;
       pos0 += kWarps * 8) {
    const int32_t p_g = pos0 + g_id;
    const bool p_ok = (p_g >= 0 && p_g < kv_max_all);
    const half* kp = nullptr;
    const half* vp = nullptr;
    if (p_ok) {
      const int32_t blk = __ldg(bt + (p_g / block_size));
      const int32_t boff = p_g % block_size;
      const size_t kv_base =
          ((static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh) *
          kDim;
      kp = k_cache + kv_base;
      vp = v_cache + kv_base;
    }

    // 1. Q [8, 128] x K [8, 128]^T -> S [8, 8] via 8x mma.m16n8k16
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < kDim; ks += 16) {
      const uint32_t a0 =
          *reinterpret_cast<const uint32_t*>(&s_q[g_id][ks + 2 * t_id]);
      const uint32_t a2 =
          *reinterpret_cast<const uint32_t*>(&s_q[g_id][ks + 2 * t_id + 8]);
      const uint32_t b0 =
          p_ok ? __ldg(reinterpret_cast<const uint32_t*>(kp + ks + 2 * t_id)) : 0u;
      const uint32_t b1 =
          p_ok ? __ldg(reinterpret_cast<const uint32_t*>(kp + ks + 2 * t_id + 8)) : 0u;
      float t2 = 0.0f, t3 = 0.0f;
      onecat::sm80::mma_m16n8k16_f16(s0, s1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    }

    const int32_t p0_c = pos0 + 2 * t_id;
    const int32_t p1_c = p0_c + 1;
    s0 = (p0_c >= qs_my && p0_c < qe_my) ? (s0 * softmax_scale) : kNegInf;
    s1 = (p1_c >= qs_my && p1_c < qe_my) ? (s1 * softmax_scale) : kNegInf;

    // 2. Stage V [8, 128] for this warp (4 lanes per row, 4x uint4 = 32 halves/lane)
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* v4 = reinterpret_cast<const uint4*>(vp);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col8 = (c * 4 + t_id) * 8;
      *reinterpret_cast<uint4*>(&smem.v[warp][g_id][col8]) =
          p_ok ? __ldg(v4 + (c * 4 + t_id)) : zero_u4;
    }
    __syncwarp();

    // 3. Online softmax across 8 KV positions for query g_id (warp-uniform MMA!)
    float mt = fmaxf(s0, s1);
    mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
    mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
    const bool row_valid = (mt > kNegInf * 0.5f);
    if (__any_sync(0xffffffffu, row_valid)) {
      const float m_new = row_valid ? fmaxf(m_i, mt) : m_i;
      const float eo =
          row_valid ? ((m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f)
                    : 1.0f;
      const float p0 = (row_valid && s0 > kNegInf * 0.5f) ? __expf(s0 - m_new) : 0.0f;
      const float p1 = (row_valid && s1 > kNegInf * 0.5f) ? __expf(s1 - m_new) : 0.0f;
      float ls = p0 + p1;
      ls += __shfl_xor_sync(0xffffffffu, ls, 1);
      ls += __shfl_xor_sync(0xffffffffu, ls, 2);
      l_i = row_valid ? (l_i * eo + ls) : l_i;
      m_i = m_new;

      const half2 ph = __halves2half2(__float2half(p0), __float2half(p1));
      const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&ph);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        o[nb][0] *= eo;
        o[nb][1] *= eo;
        const int col_v = nb * 8 + g_id;
        const half2 vh = __halves2half2(smem.v[warp][2 * t_id][col_v],
                                        smem.v[warp][2 * t_id + 1][col_v]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vh);
        float t2 = 0.0f, t3 = 0.0f;
        onecat::sm80::mma_m16n8k16_f16(o[nb][0], o[nb][1], t2, t3,
                                       pa0, 0u, 0u, 0u, b0, 0u);
      }
    }
    __syncwarp();
  }

  // Ensure all warps finished reading smem.v before writing smem.o
  __syncthreads();
  if (t_id == 0) {
    s_m[warp][g_id] = m_i;
    s_l[warp][g_id] = l_i;
  }
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    smem.o[warp][g_id][nb * 8 + 2 * t_id] = o[nb][0];
    smem.o[warp][g_id][nb * 8 + 2 * t_id + 1] = o[nb][1];
  }
  __syncthreads();

  // Cross-warp softmax reduction (all 4 warps cooperate: 2 queries per warp)
  for (int r = warp; r < 8; r += kWarps) {
    const float mg =
        fmaxf(fmaxf(s_m[0][r], s_m[1][r]), fmaxf(s_m[2][r], s_m[3][r]));
    const float w0 = (s_l[0][r] > 0.0f) ? __expf(s_m[0][r] - mg) : 0.0f;
    const float w1 = (s_l[1][r] > 0.0f) ? __expf(s_m[1][r] - mg) : 0.0f;
    const float w2 = (s_l[2][r] > 0.0f) ? __expf(s_m[2][r] - mg) : 0.0f;
    const float w3 = (s_l[3][r] > 0.0f) ? __expf(s_m[3][r] - mg) : 0.0f;
    const float lg =
        s_l[0][r] * w0 + s_l[1][r] * w1 + s_l[2][r] * w2 + s_l[3][r] * w3;
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const size_t q_off =
        (static_cast<size_t>(seq * 8 + r) * num_q_heads + qh) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + i * 32;
      const float val = (smem.o[0][r][d] * w0 + smem.o[1][r][d] * w1 +
                         smem.o[2][r][d] * w2 + smem.o[3][r][d] * w3) *
                        inv_l;
      output[q_off + d] = __float2half(val);
    }
  }
}

// ============================================================================
// 3. Qwen4 QSA Indexer Scorer (ReLU-sum across idx_heads) + TopK
// ============================================================================

__global__ __launch_bounds__(128, 4) void qsa_index_score_sm80_kernel(
    const half* __restrict__ q_idx, const half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t idx_heads, int32_t idx_dim, int32_t page_size,
    int32_t max_pages, int32_t min_sparse_cblocks, int32_t shard_rank,
    int32_t shard_count) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (row >= num_rows) return;

  const int32_t total_cols = max_pages * page_size;
  const int32_t global_tiles = (total_cols + 31) >> 5;
  const int32_t local_tiles =
      (shard_count > 1) ? ((global_tiles + shard_count - 1) / shard_count)
                        : global_tiles;
  const int32_t out_stride = (shard_count > 1) ? (local_tiles * 32) : total_cols;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t raw_vis = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
  const int32_t vis = max(0, min(raw_vis, total_cols));
  if (min_sparse_cblocks > 0 && vis <= min_sparse_cblocks) return;

  const int32_t vis_gtiles = (vis + 31) >> 5;
  const int32_t vis_ltiles =
      (shard_count > 1) ? ((vis_gtiles + shard_count - 1) / shard_count)
                        : vis_gtiles;
  const int32_t tile_end =
      (min_sparse_cblocks > 0) ? min(local_tiles, vis_ltiles) : local_tiles;
  if (static_cast<int32_t>(blockIdx.x) >= tile_end) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t* bt =
      (seq >= 0) ? (block_table + static_cast<size_t>(seq) * max_pages) : nullptr;
  const half* q_base =
      q_idx + static_cast<size_t>(row) * idx_heads * idx_dim;

  for (int32_t l_tile = static_cast<int32_t>(blockIdx.x); l_tile < tile_end;
       l_tile += static_cast<int32_t>(gridDim.x)) {
    const int32_t g_tile =
        (shard_count > 1) ? (l_tile * shard_count + shard_rank) : l_tile;
    const int32_t g_col0 = g_tile * 32;
    const int32_t l_col0 = l_tile * 32;
    if (min_sparse_cblocks > 0 && g_col0 >= vis) break;

    // Each of 4 warps scores 8 columns in the 32-column tile
    for (int c_off = warp; c_off < 32; c_off += 4) {
      const int32_t g_col = g_col0 + c_off;
      const int32_t l_col = l_col0 + c_off;
      if (g_col >= total_cols) continue;
      if (g_col >= vis || bt == nullptr) {
        if (lane == 0) {
          out_scores[static_cast<size_t>(row) * out_stride + l_col] = -INFINITY;
        }
        continue;
      }
      const int32_t page = g_col / page_size;
      const int32_t poff = g_col % page_size;
      const int32_t blk = __ldg(bt + page);
      const half* kp =
          k_idx_cache +
          (static_cast<size_t>(blk) * page_size + poff) * idx_dim;

      float total_score = 0.0f;
      for (int h = 0; h < idx_heads; ++h) {
        const half* qp = q_base + static_cast<size_t>(h) * idx_dim;
        float dot = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
          dot = fmaf(__half2float(__ldg(qp + d)), __half2float(__ldg(kp + d)),
                     dot);
        }
        const float hs = warp_reduce_sum(dot);
        total_score += fmaxf(hs, 0.0f);
      }
      if (lane == 0) {
        out_scores[static_cast<size_t>(row) * out_stride + l_col] = total_score;
      }
    }
  }
}


// Fast 8-warp vectorized QSA Indexer Scorer for idx_heads == 4, idx_dim == 128.
// Caches all 4 Q heads in registers (16 floats/lane via uint2), loads each
// K_idx column ONCE via coalesced uint2 (4x less K traffic), and runs one
// interleaved 4-way warp reduction (zero integer division for pow2 page_size).
__global__ __launch_bounds__(256, 4) void qsa_index_score_h4_d128_sm80_kernel(
    const half* __restrict__ q_idx, const half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size, int32_t max_pages,
    int32_t min_sparse_cblocks, int32_t shard_rank, int32_t shard_count) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (row >= num_rows) return;

  const int32_t total_cols = max_pages * page_size;
  const int32_t global_tiles = (total_cols + 31) >> 5;
  const int32_t local_tiles =
      (shard_count > 1) ? ((global_tiles + shard_count - 1) / shard_count)
                        : global_tiles;
  const int32_t out_stride = (shard_count > 1) ? (local_tiles * 32) : total_cols;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t raw_vis = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
  const int32_t vis = max(0, min(raw_vis, total_cols));
  if (min_sparse_cblocks > 0 && vis <= min_sparse_cblocks) return;

  const int32_t vis_gtiles = (vis + 31) >> 5;
  const int32_t vis_ltiles =
      (shard_count > 1) ? ((vis_gtiles + shard_count - 1) / shard_count)
                        : vis_gtiles;
  const int32_t tile_end =
      (min_sparse_cblocks > 0) ? min(local_tiles, vis_ltiles) : local_tiles;
  if (static_cast<int32_t>(blockIdx.x) >= tile_end) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t* bt =
      (seq >= 0) ? (block_table + static_cast<size_t>(seq) * max_pages) : nullptr;
  const half* q_base = q_idx + static_cast<size_t>(row) * 512u;

  float q0[4], q1[4], q2[4], q3[4];
  auto load_q4 = [&](int h, float dst[4]) {
    const uint2 v =
        __ldg(reinterpret_cast<const uint2*>(q_base + h * 128) + lane);
    const half2* h2 = reinterpret_cast<const half2*>(&v);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
  };
  load_q4(0, q0);
  load_q4(1, q1);
  load_q4(2, q2);
  load_q4(3, q3);

  const bool ps_pow2 = (page_size & (page_size - 1)) == 0;
  const int32_t ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
  const int32_t ps_mask = page_size - 1;

  for (int32_t l_tile = static_cast<int32_t>(blockIdx.x); l_tile < tile_end;
       l_tile += static_cast<int32_t>(gridDim.x)) {
    const int32_t g_tile =
        (shard_count > 1) ? (l_tile * shard_count + shard_rank) : l_tile;
    const int32_t g_col0 = g_tile * 32;
    const int32_t l_col0 = l_tile * 32;
    if (min_sparse_cblocks > 0 && g_col0 >= vis) break;

#pragma unroll
    for (int c_off = warp; c_off < 32; c_off += 8) {
      const int32_t g_col = g_col0 + c_off;
      const int32_t l_col = l_col0 + c_off;
      if (g_col >= total_cols) continue;
      if (g_col >= vis || bt == nullptr) {
        if (lane == 0) {
          out_scores[static_cast<size_t>(row) * out_stride + l_col] = -INFINITY;
        }
        continue;
      }
      const int32_t page = ps_pow2 ? (g_col >> ps_shift) : (g_col / page_size);
      const int32_t poff = ps_pow2 ? (g_col & ps_mask) : (g_col % page_size);
      const int32_t blk = __ldg(bt + page);
      const half* kp =
          k_idx_cache +
          (static_cast<size_t>(blk) * page_size + poff) * 128u;
      const uint2 kv = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
      const half2* kh2 = reinterpret_cast<const half2*>(&kv);
      const float2 kf0 = __half22float2(kh2[0]);
      const float2 kf1 = __half22float2(kh2[1]);

      float d0 = fmaf(q0[0], kf0.x, fmaf(q0[1], kf0.y, fmaf(q0[2], kf1.x, q0[3] * kf1.y)));
      float d1 = fmaf(q1[0], kf0.x, fmaf(q1[1], kf0.y, fmaf(q1[2], kf1.x, q1[3] * kf1.y)));
      float d2 = fmaf(q2[0], kf0.x, fmaf(q2[1], kf0.y, fmaf(q2[2], kf1.x, q2[3] * kf1.y)));
      float d3 = fmaf(q3[0], kf0.x, fmaf(q3[1], kf0.y, fmaf(q3[2], kf1.x, q3[3] * kf1.y)));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        d3 += __shfl_xor_sync(0xffffffffu, d3, off);
      }
      if (lane == 0) {
        out_scores[static_cast<size_t>(row) * out_stride + l_col] =
            fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      }
    }
  }
}

__global__ __launch_bounds__(256, 2) void qsa_score_topk_sm80_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out_topk,
    int32_t num_rows, int32_t total_cols, int32_t topk) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;
  const float* srow = scores + static_cast<size_t>(row) * total_cols;
  int32_t* orow = out_topk + static_cast<size_t>(row) * topk;
  if (threadIdx.x != 0) return;

  for (int k = 0; k < topk; ++k) orow[k] = -1;
  // Simple selection for small topk (typically <= 256)
  for (int k = 0; k < topk; ++k) {
    float bv = -INFINITY;
    int32_t bi = -1;
    for (int c = 0; c < total_cols; ++c) {
      const float v = srow[c];
      if (!(v > bv)) continue;
      bool taken = false;
      for (int j = 0; j < k; ++j) {
        if (orow[j] == c) {
          taken = true;
          break;
        }
      }
      if (!taken) {
        bv = v;
        bi = c;
      }
    }
    orow[k] = bi;
  }
}

// ============================================================================
// 4. Qwen4 QSA Sparse & Dense Gated Attention Kernels (D256 & Generic)
// ============================================================================

static __device__ __forceinline__ float qsa_load_kv(
    const void* cache, const float* scales, size_t th_idx, int d, int head_dim,
    OnecatKvCodec codec) {
  const size_t idx = th_idx * head_dim + d;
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

__global__ __launch_bounds__(128, 4) void qsa_sparse_attn_sm80_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, const half* __restrict__ q_gate,
    half* __restrict__ output, int32_t num_tokens, int32_t topk_num_pages,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, float softmax_scale,
    OnecatKvCodec codec, int32_t min_sparse_kv_len) {
  constexpr int kWarps = 4;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || qh >= num_q_heads) return;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t seq_len = __ldg(seq_lens + seq);
  if (min_sparse_kv_len > 0 && seq_len <= min_sparse_kv_len) return;

  const int32_t q_pos =
      (query_positions != nullptr) ? __ldg(query_positions + tok) : (seq_len - 1);
  const int32_t kv_end = min(seq_len, q_pos + 1);
  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
  const int32_t* tp =
      topk_pages + static_cast<size_t>(tok) * topk_num_pages;

  extern __shared__ float smem[];
  float* s_o = smem;  // [4 * head_dim]
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const size_t q_head_idx = static_cast<size_t>(tok) * num_q_heads + qh;
  const half* q_ptr = q + q_head_idx * head_dim;

  for (int d = lane; d < head_dim; d += 32) {
    s_o[warp * head_dim + d] = 0.0f;
  }
  float m_i = kNegInf;
  float l_i = 0.0f;

  // Distribute top-k pages across 4 warps
  for (int pi = warp; pi < topk_num_pages; pi += kWarps) {
    const int32_t lpage = __ldg(tp + pi);
    if (lpage < 0 || lpage >= max_blocks_per_seq) continue;
    const int32_t pblk = __ldg(bt + lpage);
    if (pblk < 0) continue;
    const int32_t p_beg = lpage * block_size;
    const int32_t p_end = min(kv_end, p_beg + block_size);
    for (int32_t pos = p_beg; pos < p_end; ++pos) {
      const int32_t boff = pos - p_beg;
      const size_t th_idx =
          (static_cast<size_t>(pblk) * block_size + boff) * num_kv_heads + kvh;
      float dot = 0.0f;
      for (int d = lane; d < head_dim; d += 32) {
        dot = fmaf(__half2float(__ldg(q_ptr + d)),
                   qsa_load_kv(k_cache, k_scales, th_idx, d, head_dim, codec),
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
            p, qsa_load_kv(v_cache, v_scales, th_idx, d, head_dim, codec),
            s_o[warp * head_dim + d] * eo);
      }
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
    half* out_ptr = output + q_head_idx * head_dim;
    const half* g_ptr =
        (q_gate != nullptr) ? (q_gate + q_head_idx * head_dim) : nullptr;
    for (int d = lane; d < head_dim; d += 32) {
      float val = (s_o[0 * head_dim + d] * w0 + s_o[1 * head_dim + d] * w1 +
                   s_o[2 * head_dim + d] * w2 + s_o[3 * head_dim + d] * w3) *
                  inv_l;
      out_ptr[d] = (g_ptr != nullptr)
                       ? paged_attn_apply_gate_f32(val, __ldg(g_ptr + d))
                       : __float2half(val);
    }
  }
}

__global__ __launch_bounds__(256, 4) void qsa_dense_decode_d256_sm80_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, const half* __restrict__ q_gate,
    half* __restrict__ output, int32_t num_tokens, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    float softmax_scale, int32_t max_dense_kv_len) {
  constexpr int kDim = 256;
  constexpr int kWarps = 8;
  __shared__ float s_m[kWarps], s_l[kWarps], s_o[kWarps][kDim];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || qh >= num_q_heads) return;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t seq_len = __ldg(seq_lens + seq);
  if (max_dense_kv_len > 0 && seq_len > max_dense_kv_len) return;

  const int32_t q_pos =
      (query_positions != nullptr) ? __ldg(query_positions + tok) : (seq_len - 1);
  const int32_t kv_end = min(seq_len, q_pos + 1);
  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt = block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const size_t q_idx = static_cast<size_t>(tok) * num_q_heads + qh;

  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + q_idx * kDim) + lane);
  const half2* qh2 = reinterpret_cast<const half2*>(&qv);
  float qr[8], or_reg[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 qf = __half22float2(qh2[i]);
    qr[2 * i] = qf.x * softmax_scale; qr[2 * i + 1] = qf.y * softmax_scale;
    or_reg[2 * i] = 0.0f; or_reg[2 * i + 1] = 0.0f;
  }
  float m_i = kNegInf, l_i = 0.0f;

  for (int32_t pos = warp; pos < kv_end; pos += kWarps) {
    const int32_t blk = __ldg(bt + (pos / block_size));
    const int32_t boff = pos % block_size;
    const size_t kv_base =
        ((static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh) * kDim;
    const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_base) + lane);
    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_base) + lane);
    const half2* kh2 = reinterpret_cast<const half2*>(&kv);
    const half2* vh2 = reinterpret_cast<const half2*>(&vv);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 kf = __half22float2(kh2[i]);
      dot = fmaf(qr[2 * i], kf.x, fmaf(qr[2 * i + 1], kf.y, dot));
    }
    const float sc = warp_reduce_sum(dot);
    const float m_new = fmaxf(m_i, sc);
    const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - m_new) : 0.0f;
    const float p = __expf(sc - m_new);
    l_i = l_i * eo + p;
    m_i = m_new;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 vf = __half22float2(vh2[i]);
      or_reg[2 * i] = fmaf(p, vf.x, or_reg[2 * i] * eo);
      or_reg[2 * i + 1] = fmaf(p, vf.y, or_reg[2 * i + 1] * eo);
    }
  }

  if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_o[warp][lane * 8 + i] = or_reg[i];
  __syncthreads();

  if (warp == 0) {
    float mg = kNegInf, ww[kWarps], lg = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) mg = fmaxf(mg, s_m[w]);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ww[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - mg) : 0.0f;
      lg += s_l[w] * ww[w];
    }
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    half* out_ptr = output + q_idx * kDim;
    const half* g_ptr = (q_gate != nullptr) ? (q_gate + q_idx * kDim) : nullptr;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = lane * 8 + i;
      float acc = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) acc = fmaf(s_o[w][d], ww[w], acc);
      const float val = acc * inv_l;
      out_ptr[d] = (g_ptr != nullptr)
                       ? paged_attn_apply_gate_f32(val, __ldg(g_ptr + d))
                       : __float2half(val);
    }
  }
}

OnecatStatus launch_qsa_score_common(OnecatSession sess,
                                     const OnecatQsaScorerDesc* desc,
                                     int32_t min_sparse_cblocks,
                                     int32_t shard_rank, int32_t shard_count,
                                     OnecatStream stream) {
  if (!desc || desc->num_rows < 0 || desc->idx_heads <= 0 ||
      desc->idx_dim <= 0 || desc->page_size <= 0 || desc->max_pages < 0) {
    onecat::detail::set_last_error("onecat_qsa_index_score: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0 || desc->max_pages == 0) return ONECAT_OK;
  if (!desc->q_idx || !desc->k_idx_cache || !desc->block_table ||
      !desc->token_to_seq || !desc->seq_lens || !desc->out_scores) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_qsa_index_score");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_cols = desc->max_pages * desc->page_size;
  const int32_t global_tiles = ceil_div(total_cols, 32);
  const int32_t local_tiles =
      (shard_count > 1) ? ceil_div(global_tiles, shard_count) : global_tiles;
  bool ran_tc16 = false;
  OnecatStatus st = onecat::sm80::qsa_detail::try_launch_qsa_index_score_prefill_tc16_sm80(
      desc, min_sparse_cblocks, shard_rank, shard_count, cu_stream, &ran_tc16);
  if (st != ONECAT_OK) return st;
  if (!ran_tc16) {
    // Cap x-grid to ~324 total CTAs (1 full A100 wave) with persistent loop so
    // dense-regime CUDA Graphs (max_pages=16384, seq_len<=16K) exit in ~2us
    // instead of launching 65K-163K empty CTAs, while long-context sparse loads
    // Q once per persistent wave!
    const int32_t max_x = std::max<int32_t>(
        1, (324 + desc->num_rows - 1) / desc->num_rows);
    const int32_t grid_x = std::min<int32_t>(local_tiles, max_x);
    const dim3 grid(static_cast<unsigned>(grid_x),
                    static_cast<unsigned>(desc->num_rows));
    const bool fast_h4_d128 =
        (desc->idx_heads == 4 && desc->idx_dim == 128 &&
         ((reinterpret_cast<uintptr_t>(desc->q_idx) & 7u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(desc->k_idx_cache) & 7u) == 0u));
    if (fast_h4_d128) {
      qsa_index_score_h4_d128_sm80_kernel<<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->q_idx),
          static_cast<const half*>(desc->k_idx_cache), desc->block_table,
          desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
          desc->page_size, desc->max_pages, min_sparse_cblocks, shard_rank,
          shard_count);
      st = check_kernel_launch("qsa_index_score_h4_d128_sm80");
    } else {
      qsa_index_score_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->q_idx),
          static_cast<const half*>(desc->k_idx_cache), desc->block_table,
          desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
          desc->idx_heads, desc->idx_dim, desc->page_size, desc->max_pages,
          min_sparse_cblocks, shard_rank, shard_count);
      st = check_kernel_launch("qsa_index_score_sm80");
    }
    if (st != ONECAT_OK) return st;
  }

  if (desc->topk > 0 && desc->out_topk_indices != nullptr && shard_count <= 1) {
    qsa_score_topk_sm80_kernel<<<static_cast<unsigned>(desc->num_rows), 256, 0,
                                 cu_stream>>>(
        desc->out_scores, desc->out_topk_indices, desc->num_rows, total_cols,
        desc->topk);
    return check_kernel_launch("qsa_score_topk_sm80");
  }
  return ONECAT_OK;
}

OnecatStatus launch_qsa_sparse_common(OnecatSession sess,
                                      const OnecatQsaSparseAttnDesc* desc,
                                      const void* q_gate,
                                      int32_t min_sparse_kv_len,
                                      OnecatStream stream) {
  if (!desc || !desc->q || !desc->k_cache || !desc->v_cache ||
      !desc->block_table || !desc->topk_pages || !desc->token_to_seq ||
      !desc->seq_lens || !desc->output || desc->num_tokens < 0) {
    onecat::detail::set_last_error("onecat_qsa_sparse_attention: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_qsa_sparse_attention");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  OnecatStatus gqa_st =
      onecat::sm80::attn_detail::launch_qsa_sparse_decode_gqa_splitk_sm80(
          desc, q_gate, min_sparse_kv_len, cu_stream);
  if (gqa_st != ONECAT_ERR_UNSUPPORTED) return gqa_st;
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_q_heads));
  const size_t smem = static_cast<size_t>(4) * desc->head_dim * sizeof(float);
  qsa_sparse_attn_sm80_kernel<<<grid, 128, smem, cu_stream>>>(
      static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
      static_cast<const float*>(desc->k_scales),
      static_cast<const float*>(desc->v_scales), desc->block_table,
      desc->topk_pages, desc->token_to_seq, desc->seq_lens,
      desc->query_positions, static_cast<const half*>(q_gate),
      static_cast<half*>(desc->output), desc->num_tokens, desc->topk_num_pages,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->head_dim, desc->block_size, desc->softmax_scale, desc->kv_codec,
      min_sparse_kv_len);
  return check_kernel_launch("qsa_sparse_attn_sm80");
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" OnecatStatus onecat_spec_ctx_kv_norm_rope_write(
    const OnecatSpecCtxKvWriteDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0 || desc->num_kv_heads <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->ctx_kv_all || !desc->k_norm_ptrs || !desc->k_cache_ptrs ||
      !desc->v_cache_ptrs || !desc->cos_sin_cache || !desc->positions ||
      !desc->slot_mapping) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_layers = (desc->num_layers > 0) ? desc->num_layers : 5;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err,
                                      "onecat_spec_ctx_kv_norm_rope_write");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_layers == 5) {
    DfCtx5Pod pod{};
    pod.kn0 = static_cast<const half*>(desc->k_norm_ptrs[0]);
    pod.kn1 = static_cast<const half*>(desc->k_norm_ptrs[1]);
    pod.kn2 = static_cast<const half*>(desc->k_norm_ptrs[2]);
    pod.kn3 = static_cast<const half*>(desc->k_norm_ptrs[3]);
    pod.kn4 = static_cast<const half*>(desc->k_norm_ptrs[4]);
    pod.kc0 = static_cast<half*>(desc->k_cache_ptrs[0]);
    pod.kc1 = static_cast<half*>(desc->k_cache_ptrs[1]);
    pod.kc2 = static_cast<half*>(desc->k_cache_ptrs[2]);
    pod.kc3 = static_cast<half*>(desc->k_cache_ptrs[3]);
    pod.kc4 = static_cast<half*>(desc->k_cache_ptrs[4]);
    pod.vc0 = static_cast<half*>(desc->v_cache_ptrs[0]);
    pod.vc1 = static_cast<half*>(desc->v_cache_ptrs[1]);
    pod.vc2 = static_cast<half*>(desc->v_cache_ptrs[2]);
    pod.vc3 = static_cast<half*>(desc->v_cache_ptrs[3]);
    pod.vc4 = static_cast<half*>(desc->v_cache_ptrs[4]);
    const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                    static_cast<unsigned>(5 * desc->num_kv_heads));
    dflash2_ctx_kv_5l_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->ctx_kv_all), pod,
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->slot_mapping, desc->num_tokens, desc->num_kv_heads,
        desc->rms_eps);
    return check_kernel_launch("dflash2_ctx_kv_5l_sm80");
  }
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_kv_heads));
  for (int32_t l = 0; l < num_layers; ++l) {
    dflash2_ctx_kv_layer_sm80_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->ctx_kv_all),
        static_cast<const half*>(desc->k_norm_ptrs[l]),
        static_cast<half*>(desc->k_cache_ptrs[l]),
        static_cast<half*>(desc->v_cache_ptrs[l]),
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->slot_mapping, l, num_layers, desc->num_tokens, desc->num_kv_heads,
        desc->rms_eps);
  }
  return check_kernel_launch("dflash2_ctx_kv_layer_sm80");
}

extern "C" OnecatStatus onecat_spec_paged_gqa_fp16(
    const OnecatSpecPagedGqaDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_seqs < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_seqs == 0) return ONECAT_OK;
  if (!desc->q || !desc->k_cache || !desc->v_cache || !desc->block_table ||
      !desc->seq_lens || !desc->output || desc->num_q_heads <= 0 ||
      desc->num_kv_heads <= 0 || desc->block_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_spec_paged_gqa_fp16");
  }
  const dim3 grid(static_cast<unsigned>(desc->num_seqs),
                  static_cast<unsigned>(desc->num_q_heads));
  dflash2_paged_gqa_m8_sm80_kernel<<<grid, 128, 0,
                                     onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q), static_cast<const half*>(desc->k_cache),
      static_cast<const half*>(desc->v_cache), desc->block_table, desc->seq_lens,
      static_cast<half*>(desc->output), desc->num_seqs,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->block_size, desc->sliding_window, desc->softmax_scale,
      desc->is_causal);
  return check_kernel_launch("dflash2_paged_gqa_m8_sm80");
}

extern "C" OnecatStatus onecat_qsa_index_score(OnecatSession sess,
                                               const OnecatQsaScorerDesc* desc,
                                               OnecatStream stream) {
  return launch_qsa_score_common(sess, desc, 0, 0, 1, stream);
}

extern "C" OnecatStatus onecat_qsa_index_score_gated(
    OnecatSession sess, const OnecatQsaScorerDesc* desc,
    int32_t min_sparse_cblocks, OnecatStream stream) {
  return launch_qsa_score_common(sess, desc, min_sparse_cblocks, 0, 1, stream);
}

extern "C" OnecatStatus onecat_qsa_index_score_sharded(
    OnecatSession sess, const OnecatQsaScorerDesc* desc,
    int32_t min_sparse_cblocks, int32_t shard_rank, int32_t shard_count,
    OnecatStream stream) {
  return launch_qsa_score_common(sess, desc, min_sparse_cblocks, shard_rank,
                                 shard_count, stream);
}

extern "C" OnecatStatus onecat_qsa_sparse_attention(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc,
    OnecatStream stream) {
  return launch_qsa_sparse_common(sess, desc, nullptr, 0, stream);
}

extern "C" OnecatStatus onecat_qsa_sparse_decode_gated(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, OnecatStream stream) {
  return launch_qsa_sparse_common(sess, desc, q_gate, min_sparse_kv_len, stream);
}

namespace onecat::sm80::qsa_detail {
OnecatStatus launch_qsa_sparse_prefill_union_d256_sm80(
    const OnecatQsaSparseAttnDesc* d, const void* q_gate, int target_dev,
    cudaStream_t stream);
}

extern "C" OnecatStatus onecat_qsa_sparse_prefill_union_d256_fp16(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int target_dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(target_dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_qsa_sparse_prefill_union_d256_fp16");
  }
  OnecatStatus st = onecat::sm80::qsa_detail::launch_qsa_sparse_prefill_union_d256_sm80(
      desc, q_gate, target_dev, onecat::detail::unwrap_stream(stream));
  if (st != ONECAT_ERR_UNSUPPORTED) return st;
  return launch_qsa_sparse_common(sess, desc, q_gate, 0, stream);
}

extern "C" OnecatStatus onecat_qsa_dense_decode_g4_m8_fp16(
    const OnecatQsaDenseDecodeDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->q || !desc->k_cache || !desc->v_cache || !desc->block_table ||
      !desc->token_to_seq || !desc->seq_lens || !desc->output) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err,
                                      "onecat_qsa_dense_decode_g4_m8_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  OnecatStatus gqa_st =
      onecat::sm80::attn_detail::launch_qsa_dense_decode_gqa_splitk_sm80(
          desc, cu_stream);
  if (gqa_st != ONECAT_ERR_UNSUPPORTED) return gqa_st;
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_q_heads));
  qsa_dense_decode_d256_sm80_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const half*>(desc->q), static_cast<const half*>(desc->k_cache),
      static_cast<const half*>(desc->v_cache), desc->block_table,
      desc->token_to_seq, desc->seq_lens, desc->query_positions,
      static_cast<const half*>(desc->q_gate), static_cast<half*>(desc->output),
      desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
      desc->num_kv_heads, desc->block_size, desc->softmax_scale,
      desc->max_dense_kv_len);
  return check_kernel_launch("qsa_dense_decode_d256_sm80");
}

namespace {

struct DfCtxQuant5PodSm80 {
  const half *kn0, *kn1, *kn2, *kn3, *kn4;
  void *kc0, *kc1, *kc2, *kc3, *kc4;
  void *vc0, *vc1, *vc2, *vc3, *vc4;
  float *ks0, *ks1, *ks2, *ks3, *ks4;
  float *vs0, *vs1, *vs2, *vs3, *vs4;
};

template <typename T>
__device__ __forceinline__ T df_sel5_sm80(int32_t l, T a0, T a1, T a2, T a3,
                                          T a4) {
  return (l == 0) ? a0
                  : ((l == 1) ? a1 : ((l == 2) ? a2 : ((l == 3) ? a3 : a4)));
}

__device__ __forceinline__ float df_wsum_sm80(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

__device__ __forceinline__ float df_wmax_sm80(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}

__device__ __forceinline__ uint8_t df_fp32_to_fp8_sm80(float x) {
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

template <OnecatKvCodec kCodec, int kHeadDim>
__device__ __forceinline__ void df_ctx_write_warp_sm80(
    const half* __restrict__ k_src, const half* __restrict__ v_src,
    const half* __restrict__ knw, void* __restrict__ kc, void* __restrict__ vc,
    float* __restrict__ ks, float* __restrict__ vs, const float* __restrict__ cs,
    int64_t slot_head, float rms_eps, int32_t lane) {
  constexpr int kHalf = kHeadDim / 2;
  constexpr int kPairs = kHalf / 32;  // 1 for D=64, 2 for D=128
  float rk[kPairs * 2];
  float vv[kPairs * 2];
  float sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPairs; ++p) {
    const int i = lane * kPairs + p;
    rk[p] = __half2float(__ldg(k_src + i));
    rk[kPairs + p] = __half2float(__ldg(k_src + kHalf + i));
    vv[p] = __half2float(__ldg(v_src + i));
    vv[kPairs + p] = __half2float(__ldg(v_src + kHalf + i));
    sq = fmaf(rk[p], rk[p], fmaf(rk[kPairs + p], rk[kPairs + p], sq));
  }
  if (knw != nullptr) {
    const float rstd =
        rsqrtf(df_wsum_sm80(sq) * (1.0f / static_cast<float>(kHeadDim)) + rms_eps);
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
      const int i = lane * kPairs + p;
      rk[p] *= rstd * __half2float(__ldg(knw + i));
      rk[kPairs + p] *= rstd * __half2float(__ldg(knw + kHalf + i));
    }
  }
#pragma unroll
  for (int p = 0; p < kPairs; ++p) {
    const int i = lane * kPairs + p;
    const float c = __ldg(cs + i);
    const float s = __ldg(cs + kHalf + i);
    const float x1 = rk[p], x2 = rk[kPairs + p];
    rk[p] = fmaf(x1, c, -x2 * s);
    rk[kPairs + p] = fmaf(x2, c, x1 * s);
  }
  const int64_t kv_base = slot_head * kHeadDim;
  if constexpr (kCodec == ONECAT_KV_FP16) {
    auto* kd = static_cast<half*>(kc) + kv_base;
    auto* vd = static_cast<half*>(vc) + kv_base;
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
      const int i = lane * kPairs + p;
      kd[i] = __float2half_rn(rk[p]);
      kd[kHalf + i] = __float2half_rn(rk[kPairs + p]);
      vd[i] = __float2half_rn(vv[p]);
      vd[kHalf + i] = __float2half_rn(vv[kPairs + p]);
    }
  } else {
    float ka = 0.0f, va = 0.0f;
#pragma unroll
    for (int j = 0; j < kPairs * 2; ++j) {
      ka = fmaxf(ka, fabsf(rk[j]));
      va = fmaxf(va, fabsf(vv[j]));
    }
    const float denom =
        (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? (1.0f / 127.0f) : (1.0f / 448.0f);
    const float ksc = fmaxf(df_wmax_sm80(ka) * denom, 1e-6f);
    const float vsc = fmaxf(df_wmax_sm80(va) * denom, 1e-6f);
    const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
    if (lane == 0) {
      ks[slot_head] = ksc;
      vs[slot_head] = vsc;
    }
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      auto* kd = static_cast<int8_t*>(kc) + kv_base;
      auto* vd = static_cast<int8_t*>(vc) + kv_base;
#pragma unroll
      for (int p = 0; p < kPairs; ++p) {
        const int i = lane * kPairs + p;
        kd[i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(rk[p] * kinv), -127.0f), 127.0f)));
        kd[kHalf + i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(rk[kPairs + p] * kinv), -127.0f), 127.0f)));
        vd[i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(vv[p] * vinv), -127.0f), 127.0f)));
        vd[kHalf + i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(vv[kPairs + p] * vinv), -127.0f), 127.0f)));
      }
    } else {
      auto* kd = static_cast<uint8_t*>(kc) + kv_base;
      auto* vd = static_cast<uint8_t*>(vc) + kv_base;
#pragma unroll
      for (int p = 0; p < kPairs; ++p) {
        const int i = lane * kPairs + p;
        kd[i] = df_fp32_to_fp8_sm80(rk[p] * kinv);
        kd[kHalf + i] = df_fp32_to_fp8_sm80(rk[kPairs + p] * kinv);
        vd[i] = df_fp32_to_fp8_sm80(vv[p] * vinv);
        vd[kHalf + i] = df_fp32_to_fp8_sm80(vv[kPairs + p] * vinv);
      }
    }
  }
}

template <OnecatKvCodec kCodec, int kHeadDim>
__global__ void dflash2_ctx_kv_5l_quant_sm80_kernel(
    const half* __restrict__ ctx_kv_all, DfCtxQuant5PodSm80 pod,
    const float* __restrict__ cos_sin_cache, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, int32_t num_tokens,
    int32_t num_kv_heads, float rms_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t lh = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;
  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;
  const int32_t layer = lh / num_kv_heads;
  const int32_t head = lh - layer * num_kv_heads;
  const int32_t kv_dim = num_kv_heads * kHeadDim;
  const int64_t row_base = static_cast<int64_t>(tok) * (5 * 2 * kv_dim) +
                           static_cast<int64_t>(layer) * (2 * kv_dim);
  const half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * kHeadDim;
  const float* cs = cos_sin_cache + static_cast<int64_t>(__ldg(positions + tok)) * kHeadDim;
  df_ctx_write_warp_sm80<kCodec, kHeadDim>(
      k_src, k_src + kv_dim, df_sel5_sm80(layer, pod.kn0, pod.kn1, pod.kn2, pod.kn3, pod.kn4),
      df_sel5_sm80(layer, pod.kc0, pod.kc1, pod.kc2, pod.kc3, pod.kc4),
      df_sel5_sm80(layer, pod.vc0, pod.vc1, pod.vc2, pod.vc3, pod.vc4),
      df_sel5_sm80(layer, pod.ks0, pod.ks1, pod.ks2, pod.ks3, pod.ks4),
      df_sel5_sm80(layer, pod.vs0, pod.vs1, pod.vs2, pod.vs3, pod.vs4),
      cs, static_cast<int64_t>(slot) * num_kv_heads + head, rms_eps, lane);
}

template <OnecatKvCodec kCodec, int kHeadDim>
__global__ void dflash2_ctx_kv_1l_quant_sm80_kernel(
    const half* __restrict__ ctx_kv_all, const half* __restrict__ knw,
    void* __restrict__ kc, void* __restrict__ vc, float* __restrict__ ks,
    float* __restrict__ vs, const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ slot_mapping,
    int32_t layer, int32_t num_layers, int32_t num_tokens, int32_t num_kv_heads,
    float rms_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || head >= num_kv_heads) return;
  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;
  const int32_t kv_dim = num_kv_heads * kHeadDim;
  const int64_t row_base = static_cast<int64_t>(tok) * (static_cast<int64_t>(num_layers) * 2 * kv_dim) +
                           static_cast<int64_t>(layer) * (2 * kv_dim);
  const half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * kHeadDim;
  const float* cs = cos_sin_cache + static_cast<int64_t>(__ldg(positions + tok)) * kHeadDim;
  df_ctx_write_warp_sm80<kCodec, kHeadDim>(
      k_src, k_src + kv_dim, knw, kc, vc, ks, vs, cs,
      static_cast<int64_t>(slot) * num_kv_heads + head, rms_eps, lane);
}

template <OnecatKvCodec kCodec, int kHeadDim>
OnecatStatus launch_ctx_kv_quant_sm80(const OnecatSpecCtxKvWriteDesc* desc,
                                      float* const* ks, float* const* vs,
                                      int32_t num_layers, cudaStream_t cu_stream) {
  if (num_layers == 5) {
    DfCtxQuant5PodSm80 pod{};
    pod.kn0 = static_cast<const half*>(desc->k_norm_ptrs[0]);
    pod.kn1 = static_cast<const half*>(desc->k_norm_ptrs[1]);
    pod.kn2 = static_cast<const half*>(desc->k_norm_ptrs[2]);
    pod.kn3 = static_cast<const half*>(desc->k_norm_ptrs[3]);
    pod.kn4 = static_cast<const half*>(desc->k_norm_ptrs[4]);
    pod.kc0 = desc->k_cache_ptrs[0]; pod.kc1 = desc->k_cache_ptrs[1];
    pod.kc2 = desc->k_cache_ptrs[2]; pod.kc3 = desc->k_cache_ptrs[3];
    pod.kc4 = desc->k_cache_ptrs[4];
    pod.vc0 = desc->v_cache_ptrs[0]; pod.vc1 = desc->v_cache_ptrs[1];
    pod.vc2 = desc->v_cache_ptrs[2]; pod.vc3 = desc->v_cache_ptrs[3];
    pod.vc4 = desc->v_cache_ptrs[4];
    if (ks && vs) {
      pod.ks0 = ks[0]; pod.ks1 = ks[1]; pod.ks2 = ks[2]; pod.ks3 = ks[3]; pod.ks4 = ks[4];
      pod.vs0 = vs[0]; pod.vs1 = vs[1]; pod.vs2 = vs[2]; pod.vs3 = vs[3]; pod.vs4 = vs[4];
    }
    const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                    static_cast<unsigned>(5 * desc->num_kv_heads));
    dflash2_ctx_kv_5l_quant_sm80_kernel<kCodec, kHeadDim><<<grid, 32, 0, cu_stream>>>(
        static_cast<const half*>(desc->ctx_kv_all), pod,
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->slot_mapping, desc->num_tokens, desc->num_kv_heads, desc->rms_eps);
    return check_kernel_launch("dflash2_ctx_kv_5l_quant_sm80");
  }
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_kv_heads));
  for (int32_t l = 0; l < num_layers; ++l) {
    dflash2_ctx_kv_1l_quant_sm80_kernel<kCodec, kHeadDim><<<grid, 32, 0, cu_stream>>>(
        static_cast<const half*>(desc->ctx_kv_all),
        static_cast<const half*>(desc->k_norm_ptrs[l]), desc->k_cache_ptrs[l],
        desc->v_cache_ptrs[l], ks ? ks[l] : nullptr, vs ? vs[l] : nullptr,
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->slot_mapping, l, num_layers, desc->num_tokens, desc->num_kv_heads,
        desc->rms_eps);
  }
  return check_kernel_launch("dflash2_ctx_kv_1l_quant_sm80");
}

}  // namespace

extern "C" OnecatStatus onecat_spec_ctx_kv_norm_rope_write_quant(
    const OnecatSpecCtxKvWriteDesc* desc, float* const* k_scale_ptrs,
    float* const* v_scale_ptrs, int32_t head_dim, OnecatKvCodec kv_codec,
    OnecatStream stream) {
  if (!desc || desc->num_tokens < 0 || desc->num_kv_heads <= 0 ||
      (head_dim != 64 && head_dim != 128)) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  const bool needs_scales = (kv_codec != ONECAT_KV_FP16);
  if (!desc->ctx_kv_all || !desc->k_norm_ptrs || !desc->k_cache_ptrs ||
      !desc->v_cache_ptrs || !desc->cos_sin_cache || !desc->positions ||
      !desc->slot_mapping || (needs_scales && (!k_scale_ptrs || !v_scale_ptrs))) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_layers = (desc->num_layers > 0) ? desc->num_layers : 5;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err,
                                      "onecat_spec_ctx_kv_norm_rope_write_quant");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  switch (kv_codec) {
    case ONECAT_KV_FP16:
      return (head_dim == 64)
                 ? launch_ctx_kv_quant_sm80<ONECAT_KV_FP16, 64>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream)
                 : launch_ctx_kv_quant_sm80<ONECAT_KV_FP16, 128>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return (head_dim == 64)
                 ? launch_ctx_kv_quant_sm80<ONECAT_KV_INT8_PER_TOKEN_HEAD, 64>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream)
                 : launch_ctx_kv_quant_sm80<ONECAT_KV_INT8_PER_TOKEN_HEAD, 128>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return (head_dim == 64)
                 ? launch_ctx_kv_quant_sm80<ONECAT_KV_FP8_E4M3, 64>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream)
                 : launch_ctx_kv_quant_sm80<ONECAT_KV_FP8_E4M3, 128>(
                       desc, k_scale_ptrs, v_scale_ptrs, num_layers, cu_stream);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

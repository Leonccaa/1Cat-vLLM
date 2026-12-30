// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: INT8 index scores for four heads (Mistral 5),
// included by `mla_indexer_v4.cu` alone, after idx_dcp_filter_block,
// idx_neg_inf_half and MLA_IDX4_MMA_8N8K4, which it takes from there.
//
//   score(row, key) = sum over 4 heads of weight * max(0, q_head . key)
//
// A CTA has an SM to itself and takes up to 56 rows. It stages their queries in
// shared memory once; after that every warp works alone. A warp dequantizes 64
// keys into registers and multiplies them with all rows, two rows at a time, so
// 16 bytes from shared memory feed four multiplies: loading takes 4 cycles of
// the SM, the multiplies 8.
//
// The keys are the rows of the 8x8x4 multiply and the 2 x 4 heads of a pair of
// rows its columns, both in an order that leaves a lane with all four heads of
// one row for two neighbouring keys. Nothing is exchanged between lanes.
//
// 255 registers (two warps a scheduler), no stack.

#pragma once

#include <algorithm>
#include <cstdint>

#include "kernels/attention/mla_common.cuh"

namespace {

constexpr int kIdx4Dim = 128;
constexpr int kIdx4Threads = 256;
constexpr int kIdx4MaxRows = 56;
constexpr int kIdx4Keys = 512;       // of the eight warps together, at a time
constexpr int kIdx4Pitch = 128 + 8;  // FP16 a staged head: no bank conflicts

// Shared memory of a CTA with this many rows, and one more: a pair may start at
// the last one.
constexpr size_t idx4_shared_bytes(int32_t rows) {
  return static_cast<size_t>(rows + 1) * 4 * kIdx4Pitch * sizeof(__half);
}

__global__ __launch_bounds__(kIdx4Threads, 1)
void mla_index_score_int8_h4_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts, __half* __restrict__ out_scores,
    int32_t num_rows, int32_t rows_per_cta, int32_t page_shift,
    int32_t max_blocks_per_seq, int32_t max_owned_blocks, int32_t ratio,
    int32_t score_stride, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  constexpr int32_t kNoKey = 0x7FFFFFF0;  // later than any position
  extern __shared__ __half s_q[][kIdx4Pitch];
  __shared__ alignas(16) float s_w[kIdx4MaxRows + 1][4];
  __shared__ int32_t s_vis[kIdx4MaxRows + 1];
  __shared__ int32_t s_seq[kIdx4MaxRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int32_t row0 = static_cast<int32_t>(blockIdx.x) * rows_per_cta;
  const int32_t nt = min(rows_per_cta, num_rows - row0);
  if (nt <= 0) return;

  for (int32_t i = tid; i < nt * 64; i += kIdx4Threads) {
    *reinterpret_cast<uint4*>(&s_q[i >> 4][(i & 15) << 3]) =
        __ldg(reinterpret_cast<const uint4*>(
            q_idx_fp16 + static_cast<int64_t>(row0) * (4 * kIdx4Dim) +
            (static_cast<int64_t>(i) << 3)));
  }
  if (tid < nt * 4) {
    s_w[tid >> 2][tid & 3] =
        __ldg(q_weights_fp32 + static_cast<int64_t>(row0) * 4 + tid);
  }
  if (tid < nt) {
    const int32_t pos = __ldg(positions + row0 + tid);
    s_vis[tid] = (pos >= 0) ? ((pos + 1) / ratio) : 0;
    s_seq[tid] = __ldg(token_to_seq + row0 + tid);
  }
  __syncthreads();

  // A lane feeds the multiply one of its quads' eight keys and one head of the
  // pair, and gets back rows r, r + 2 and columns c, c + 1, c + 4, c + 5.
  const int qp = (lane >> 2) & 3;
  const int in = (lane & 3) + ((lane & 16) >> 2);
  const int key_in = qp * 8 + (((in & 1) << 1) | ((in >> 1) & 1) | (in & 4));
  const int head_in = ((in >> 1) & 1) * 4 + ((in & 1) | ((in & 4) >> 1));
  const int row_out = (lane >> 1) & 1;
  const int key_out = qp * 8 + (lane & 1) * 2 + ((lane & 16) >> 2);

  const int32_t page_mask = (1 << page_shift) - 1;
  const int32_t col_step = static_cast<int32_t>(gridDim.y) * kIdx4Keys;
  for (int32_t r0 = 0, r1; r0 < nt; r0 = r1) {  // runs of rows of one sequence
    const int32_t seq = s_seq[r0];
    int32_t max_vis = s_vis[r0];
    for (r1 = r0 + 1; r1 < nt && s_seq[r1] == seq; ++r1) {
      max_vis = max(max_vis, s_vis[r1]);
    }
    if (seq < 0) continue;
    const int32_t n_local =
        min(__ldg(owned_counts + seq) << page_shift, score_stride);
    const int32_t* seq_lb =
        owned_lb + static_cast<int64_t>(seq) * max_owned_blocks;
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

    int32_t lb0 = -1, lb[2];
    float2 scale[2];
    uint4 raw[2][8];
    auto load_keys = [&](int32_t col) {
      lb0 = __ldg(seq_lb + (col >> page_shift));
      int32_t krow[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int32_t lc = col + c * 32 + key_in;
        lb[c] = (lc < n_local) ? __ldg(seq_lb + (lc >> page_shift)) : -1;
      }
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int32_t pb =
            (lb[c] >= 0)
                ? idx_dcp_filter_block(__ldg(seq_bt + lb[c]), dcp_mask,
                                       dcp_shift, dcp_rank, virtual_dummy_block,
                                       phys_dummy_block)
                : -1;
        krow[c] = (pb >= 0) ? (pb << page_shift) +
                                  ((col + c * 32 + key_in) & page_mask)
                            : -1;
      }
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int64_t at = max(krow[c], 0);
        const uint4* src =
            reinterpret_cast<const uint4*>(k_idx_cache_i8 + at * kIdx4Dim);
        scale[c] =
            __ldcs(reinterpret_cast<const float2*>(k_idx_scales_fp32) + at);
        if (krow[c] < 0) scale[c] = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int u = 0; u < 8; ++u) raw[c][u] = __ldcs(src + u);
      }
    };

    int32_t col0 = static_cast<int32_t>(blockIdx.y) * kIdx4Keys + wid * 64;
    if (col0 < n_local) load_keys(col0);
    for (; col0 < n_local; col0 += col_step) {
      const int32_t g_first =
          (lb0 >= 0) ? (lb0 << page_shift) + (col0 & page_mask) : kNoKey;
      __half* dst = out_scores +
                    static_cast<int64_t>(row0 + r0 + row_out) * score_stride +
                    col0 + key_out;
      const bool second = col0 + 32 < score_stride;

      if (g_first >= max_vis) {  // later than every row of the run
        const half2 none = __half2half2(idx_neg_inf_half());
        for (int32_t t = r0 + row_out; t < r1; t += 2) {
          *reinterpret_cast<half2*>(dst) = none;
          if (second) *reinterpret_cast<half2*>(dst + 32) = none;
          dst += 2 * static_cast<int64_t>(score_stride);
        }
        if (col0 + col_step < n_local) load_keys(col0 + col_step);
        continue;
      }

      int32_t g[2];
      uint4 k[2][16];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        g[c] = (lb[c] >= 0) ? (lb[c] << page_shift) +
                                  ((col0 + c * 32 + key_out) & page_mask)
                            : kNoKey;
        const half2 s0 = __float2half2_rn(scale[c].x);
        const half2 s1 = __float2half2_rn(scale[c].y);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const uint4 v = raw[c][u];
          const half2 s = (u < 4) ? s0 : s1;
          k[c][2 * u] = onecat::mla_detail::dequant_i8x8_half(make_uint2(v.x, v.y), s);
          k[c][2 * u + 1] = onecat::mla_detail::dequant_i8x8_half(make_uint2(v.z, v.w), s);
        }
        const bool ok0 = onecat::mla_detail::scale_fits_half(scale[c].x);
        const bool ok1 = onecat::mla_detail::scale_fits_half(scale[c].y);
        if (!(ok0 && ok1)) {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            if ((u < 4) ? ok0 : ok1) continue;
            const uint4 v = raw[c][u];
            const float s = (u < 4) ? scale[c].x : scale[c].y;
            k[c][2 * u] = onecat::mla_detail::dequant_i8x8_exact(make_uint2(v.x, v.y), s);
            k[c][2 * u + 1] = onecat::mla_detail::dequant_i8x8_exact(make_uint2(v.z, v.w), s);
          }
        }
      }

      for (int32_t t = r0; t < r1; t += 2) {
        const uint4* q =
            reinterpret_cast<const uint4*>(&s_q[t * 4 + head_in][0]);
        float acc[2][8] = {};
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const uint4 h = q[u];
          MLA_IDX4_MMA_8N8K4(acc[0], k[0][u].x, k[0][u].y, h.x, h.y);
          MLA_IDX4_MMA_8N8K4(acc[1], k[1][u].x, k[1][u].y, h.x, h.y);
          MLA_IDX4_MMA_8N8K4(acc[0], k[0][u].z, k[0][u].w, h.z, h.w);
          MLA_IDX4_MMA_8N8K4(acc[1], k[1][u].z, k[1][u].w, h.z, h.w);
        }
        const int32_t tok = t + row_out, vis = s_vis[tok];
        const float4 w = *reinterpret_cast<const float4*>(&s_w[tok][0]);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const float* a = acc[c];
          const float x =
              (fmaxf(a[0], 0.0f) * w.x + fmaxf(a[4], 0.0f) * w.z) +
              (fmaxf(a[1], 0.0f) * w.y + fmaxf(a[5], 0.0f) * w.w);
          const float y =
              (fmaxf(a[2], 0.0f) * w.x + fmaxf(a[6], 0.0f) * w.z) +
              (fmaxf(a[3], 0.0f) * w.y + fmaxf(a[7], 0.0f) * w.w);
          const half2 xy = __floats2half2_rn((g[c] < vis) ? x : -INFINITY,
                                             (g[c] + 1 < vis) ? y : -INFINITY);
          if (tok < r1 && (c == 0 || second)) {
            *reinterpret_cast<half2*>(dst + c * 32) = xy;
          }
        }
        dst += 2 * static_cast<int64_t>(score_stride);
      }
      if (col0 + col_step < n_local) load_keys(col0 + col_step);
    }
  }
}

// Rows a CTA and rounds of 512 keys, dealt so that the busiest of the 80 SMs
// has the least to do. Loading and dequantizing 512 keys costs about as much as
// four rows of multiplies.
struct Idx4Grid {
  int32_t rows, gx, gy;
};

inline Idx4Grid idx4_grid(int32_t num_rows, int32_t columns) {
  constexpr int32_t kSms = 80;
  const int32_t rounds = std::max(1, (columns + kIdx4Keys - 1) / kIdx4Keys);
  Idx4Grid best{2, 1, 1};
  int64_t least = INT64_MAX;
  for (int32_t rows = 2; rows <= kIdx4MaxRows; rows += 2) {
    const int32_t gx = (num_rows + rows - 1) / rows;
    const int32_t gy = std::min(rounds, std::max(1, kSms / gx));
    const int64_t waves =
        (static_cast<int64_t>(gx) * gy + kSms - 1) / kSms;
    const int64_t cost = waves * ((rounds + gy - 1) / gy) * (rows + 4);
    if (cost < least) {
      least = cost;
      best = {rows, gx, gy};
    }
  }
  return best;
}

}  // namespace

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — SM70 H=32 page_size=16 Persistent & Reuse MLA INT8 Indexer Kernels.
// Included inside anonymous namespace of `mla_indexer_v4.cu` after shared helpers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#pragma once

#define IDX_P16_MMA(C, A0, A1, B0, B1)                              \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Single-check 16-byte INT8 -> 2x uint4 FP16 PRMT dequantizer (falls back to
// exact FP32 path outside [1e-4, 511.75]). Bit-identical to mla_detail::dequant_i8x8_fast.
__device__ __forceinline__ void idx_p16_dequant_i8x16_fast(
    uint4 raw16, float scale, uint4& lo, uint4& hi) {
  const float asc = fabsf(scale);
  if (__builtin_expect(asc >= 1e-4f && asc <= 511.75f, 1)) {
    const uint32_t exp1024 = 0x64006400u;
    const half2 bias = __half2half2(__ushort_as_half(0xE480u));
    const half2 sc2 = __float2half2_rn(scale);
    auto dq8 = [&](uint32_t rx, uint32_t ry) -> uint4 {
      const uint32_t u0 = rx ^ 0x80808080u;
      const uint32_t u1 = ry ^ 0x80808080u;
      uint32_t p0, p1, p2, p3;
      asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
      asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
      asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
      asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
      const half2 h0 =
          __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
      const half2 h1 =
          __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
      const half2 h2 =
          __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
      const half2 h3 =
          __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
      return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2),
                        *reinterpret_cast<const uint32_t*>(&h3));
    };
    lo = dq8(raw16.x, raw16.y);
    hi = dq8(raw16.z, raw16.w);
    return;
  }
  lo = onecat::mla_detail::dequant_i8x8_exact(make_uint2(raw16.x, raw16.y), scale);
  hi = onecat::mla_detail::dequant_i8x8_exact(make_uint2(raw16.z, raw16.w), scale);
}

// 4-lane parallel page_size==16 block-table lookup + streaming __ldcs INT8 K prefetch:
// All 128 threads in a half-CTA share the exact same 4 pages (1 page per u=0..3),
// replacing 1024 redundant seq_olb/seq_bt loads per tile with 8+4 lane loads + shfl.
__device__ __forceinline__ void idx_p16_prefetch_ks128(
    int tid, int lane, int32_t col0, int32_t ocnt, int32_t valid_cols,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const int32_t* __restrict__ seq_olb,
    const int32_t* __restrict__ seq_bt,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    uint4 raw_buf[4], float sc_buf[4], uint32_t& ok_mask, int32_t& lb_lane8) {
  const int half_cta = tid >> 7;
  const int32_t blk0 = col0 >> 4;
  lb_lane8 = -1;
  if (lane < 8 && (blk0 + lane) < ocnt) {
    lb_lane8 = __ldg(seq_olb + blk0 + lane);
  }
  const int32_t lb_my4 =
      __shfl_sync(0xFFFFFFFFu, lb_lane8, ((lane & 3) << 1) | half_cta);
  int32_t pb_lane4 = -1;
  if (lane < 4 && lb_my4 >= 0) {
    pb_lane4 = idx_dcp_filter_block(
        __ldg(seq_bt + lb_my4), dcp_mask, dcp_shift, dcp_rank,
        virtual_dummy_block, phys_dummy_block);
  }
  const int off16 = (tid >> 3) & 15;
  const int c = (tid & 7) << 4;
  const int c_sc = c >> 6;
  ok_mask = 0u;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int j = (tid + u * 256) >> 3;
    const int32_t pb = __shfl_sync(0xFFFFFFFFu, pb_lane4, u);
    if (j < valid_cols && pb >= 0) {
      const int64_t ridx = (static_cast<int64_t>(pb) << 4) | off16;
      raw_buf[u] =
          __ldcs(reinterpret_cast<const uint4*>(k_idx_cache_i8 + (ridx << 7) + c));
      sc_buf[u] = __ldg(k_idx_scales_fp32 + (ridx << 1) + c_sc);
      ok_mask |= (1u << u);
    } else {
      raw_buf[u] = make_uint4(0u, 0u, 0u, 0u);
      sc_buf[u] = 0.0f;
    }
  }
}

// 0-bank-conflict XOR-swizzled STS.128 into 32 KiB s_ks_u4 (flip=(i>>2)&1).
__device__ __forceinline__ void idx_p16_dequant_ks128_0bc(
    int tid, uint4* __restrict__ s_ks_u4,
    const uint4 raw_buf[4], const float sc_buf[4], uint32_t ok_mask) {
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + u * 256;
    const int j = i >> 3;
    const int c_u4 = (i & 7) << 1;
    const int flip = (i >> 2) & 1;
    const int swz = (j & 3) | ((j & 8) >> 1);
    uint4 lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 hi = make_uint4(0u, 0u, 0u, 0u);
    if ((ok_mask & (1u << u)) != 0u) {
      idx_p16_dequant_i8x16_fast(raw_buf[u], sc_buf[u], lo, hi);
    }
    s_ks_u4[(j << 4) | ((c_u4 | flip) ^ swz)] = flip ? hi : lo;
    s_ks_u4[(j << 4) | ((c_u4 | (flip ^ 1)) ^ swz)] = flip ? lo : hi;
  }
}

// Kernel 1: 1D Persistent 160-CTA H=32 P16 scorer for 1-token-per-seq decode
// (num_rows == num_seqs <= 64). Disjoint s_ks + s_q + s_wscores (43.8 KiB ->
// 2 CTAs/SM), exact dynamic per-row tile prefix sum (zero empty tail CTAs),
// permanent s_q across tiles of each row, software-pipelined raw_next prefetch
// overlapped with HMMA, and vectorized uint4 score writeback. lmem == 0B.
__global__ __launch_bounds__(256, 2) void idx_p16_pers_nt1_dyn_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    __half* __restrict__ out_scores,
    int32_t num_rows, int32_t max_blocks_per_seq, int32_t max_owned_blocks,
    int32_t ratio, int32_t score_stride, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  constexpr int kH = 32, kD = 128, kKTile = 128;
  __shared__ alignas(16) uint4 s_ks_u4[kKTile * 16];
  __shared__ alignas(16) __half s_q[2][kH][64];
  __shared__ float s_wscores[4][kKTile];
  __shared__ int32_t s_tile_off[65];
  __shared__ int32_t s_row_seq[64];
  __shared__ int32_t s_row_ocnt[64];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    int32_t acc = 0;
    s_tile_off[0] = 0;
    for (int32_t t = 0; t < num_rows; ++t) {
      const int32_t seq = __ldg(token_to_seq + t);
      const int32_t ocnt = (seq >= 0) ? __ldg(owned_counts + seq) : 0;
      const int32_t tot = min(ocnt << 4, score_stride);
      const int32_t ntiles = (tot > 0) ? ((tot + 127) >> 7) : 0;
      s_row_seq[t] = seq;
      s_row_ocnt[t] = ocnt;
      acc += ntiles;
      s_tile_off[t + 1] = acc;
    }
  }
  __syncthreads();
  const int32_t total_work = s_tile_off[num_rows];
  if (total_work <= 0) return;

  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t gdim = static_cast<int32_t>(gridDim.x);
  const int32_t w_beg = (bid * total_work) / gdim;
  const int32_t w_end = ((bid + 1) * total_work) / gdim;
  if (w_beg >= w_end) return;

  const int wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1;
  const int qp = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
  const int q_row = wm * 8 + r, q_swz = (q_row & 7) << 3;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int j0 = wn * 32 + qp * 8 + (lane & 2);
  const int q_ld_h = tid >> 3, q_ld_c = (tid & 7) << 3;
  const int q_ld_swz = q_ld_c ^ ((q_ld_h & 7) << 3);
  const int64_t q_ld_base = static_cast<int64_t>(q_ld_h) * kD + q_ld_c;
  const int w0_base = wm * 8 + row_a, w2_base = w0_base + 2;
  const __half neg_inf = idx_neg_inf_half();
  const bool out_a16 = ((reinterpret_cast<uintptr_t>(out_scores) & 15u) == 0u) &&
                       ((score_stride & 7) == 0);

  auto find_row = [&](int32_t w) -> int32_t {
    int32_t lo = 0, hi = num_rows - 1;
    while (lo < hi) {
      const int32_t mid = (lo + hi + 1) >> 1;
      if (s_tile_off[mid] <= w) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  };
  auto load_q_tok = [&](int32_t tok) {
    const __half* ql =
        q_idx_fp16 + q_ld_base + static_cast<int64_t>(tok) * (kH * kD);
    *reinterpret_cast<uint4*>(&s_q[0][q_ld_h][q_ld_swz]) =
        __ldg(reinterpret_cast<const uint4*>(ql));
    *reinterpret_cast<uint4*>(&s_q[1][q_ld_h][q_ld_swz]) =
        __ldg(reinterpret_cast<const uint4*>(ql + 64));
  };

  int32_t cur_tok = find_row(w_beg);
  int32_t cur_tx = w_beg - s_tile_off[cur_tok];
  int32_t cur_seq = s_row_seq[cur_tok];
  int32_t cur_ocnt = s_row_ocnt[cur_tok];
  const int32_t init_pos = __ldg(positions + cur_tok);
  int32_t cur_vis = (init_pos >= 0) ? ((init_pos + 1) / ratio) : 0;
  float cur_w0 = __ldg(q_weights_fp32 + static_cast<int64_t>(cur_tok) * kH + w0_base);
  float cur_w2 = __ldg(q_weights_fp32 + static_cast<int64_t>(cur_tok) * kH + w2_base);
  load_q_tok(cur_tok);

  uint4 raw_next[4];
  float sc_next[4];
  uint32_t ok_next = 0u;
  int32_t lb_cur = -1, lb_next = -1;
  int32_t cur_valid =
      min(kKTile, min(cur_ocnt << 4, score_stride) - (cur_tx << 7));
  {
    const int32_t* seq_olb =
        owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks;
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
    idx_p16_prefetch_ks128(tid, lane, cur_tx << 7, cur_ocnt, cur_valid,
                           k_idx_cache_i8, k_idx_scales_fp32, seq_olb, seq_bt,
                           dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block,
                           phys_dummy_block, raw_next, sc_next, ok_next, lb_cur);
    idx_p16_dequant_ks128_0bc(tid, s_ks_u4, raw_next, sc_next, ok_next);
  }
  __syncthreads();

  for (int32_t w = w_beg; w < w_end; ++w) {
    const int32_t cur_col0 = cur_tx << 7;
    const bool has_next = (w + 1 < w_end);
    int32_t nxt_tok = cur_tok, nxt_tx = cur_tx + 1;
    int32_t nxt_seq = cur_seq, nxt_ocnt = cur_ocnt, nxt_valid = 0;
    if (has_next) {
      if ((w + 1) >= s_tile_off[cur_tok + 1]) {
        nxt_tok = cur_tok + 1;
        while ((w + 1) >= s_tile_off[nxt_tok + 1]) ++nxt_tok;
        nxt_tx = (w + 1) - s_tile_off[nxt_tok];
        nxt_seq = s_row_seq[nxt_tok];
        nxt_ocnt = s_row_ocnt[nxt_tok];
      }
      nxt_valid = min(kKTile, min(nxt_ocnt << 4, score_stride) - (nxt_tx << 7));
      const int32_t* n_olb =
          owned_lb + static_cast<int64_t>(nxt_seq) * max_owned_blocks;
      const int32_t* n_bt =
          block_table + static_cast<int64_t>(nxt_seq) * max_blocks_per_seq;
      idx_p16_prefetch_ks128(tid, lane, nxt_tx << 7, nxt_ocnt, nxt_valid,
                             k_idx_cache_i8, k_idx_scales_fp32, n_olb, n_bt,
                             dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block,
                             phys_dummy_block, raw_next, sc_next, ok_next,
                             lb_next);
    }

    const int32_t lb0 = __shfl_sync(0xFFFFFFFFu, lb_cur, 0);
    const bool tile_vis = (lb0 >= 0) && ((lb0 << 4) < cur_vis);
    if (tile_vis) {
      float c0[8] = {}, c1[8] = {};
#pragma unroll
      for (int k8 = 0; k8 < 16; ++k8) {
        const int hk = k8 >> 3, k = (k8 & 7) << 3;
        const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[hk][q_row][k ^ q_swz]);
        const uint4 b0 = s_ks_u4[b_row * 16 + (k8 ^ b_swz)];
        const uint4 b1 = s_ks_u4[(b_row + 64) * 16 + (k8 ^ b_swz)];
        IDX_P16_MMA(c0, a0.x, a0.y, b0.x, b0.y);
        IDX_P16_MMA(c1, a0.x, a0.y, b1.x, b1.y);
        IDX_P16_MMA(c0, a0.z, a0.w, b0.z, b0.w);
        IDX_P16_MMA(c1, a0.z, a0.w, b1.z, b1.w);
      }
      auto red_h = [&](int off, const float c[8]) {
        float s0 = fmaxf(c[0], 0.0f) * cur_w0 + fmaxf(c[2], 0.0f) * cur_w2;
        float s1 = fmaxf(c[1], 0.0f) * cur_w0 + fmaxf(c[3], 0.0f) * cur_w2;
        float s4 = fmaxf(c[4], 0.0f) * cur_w0 + fmaxf(c[6], 0.0f) * cur_w2;
        float s5 = fmaxf(c[5], 0.0f) * cur_w0 + fmaxf(c[7], 0.0f) * cur_w2;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
        s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
        s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
        if ((lane & 17) == 0) {
          s_wscores[wm][off + j0 + 0] = s0;
          s_wscores[wm][off + j0 + 1] = s1;
          s_wscores[wm][off + j0 + 4] = s4;
          s_wscores[wm][off + j0 + 5] = s5;
        }
      };
      red_h(0, c0);
      red_h(64, c1);
      __syncthreads();
      if (tid < kKTile) {
        const int j = tid;
        const int32_t lb_j = __shfl_sync(0xFFFFFFFFu, lb_cur, j >> 4);
        const int32_t gcol =
            (j < cur_valid && lb_j >= 0) ? ((lb_j << 4) | (j & 15)) : -1;
        const bool ok = (j < cur_valid) && (gcol >= 0) && (gcol < cur_vis);
        float tot = 0.0f;
        if (ok) {
          tot = s_wscores[0][j];
          tot += s_wscores[1][j] + s_wscores[2][j] + s_wscores[3][j];
        }
        const uint16_t bits =
            __half_as_ushort(ok ? __float2half_rn(tot) : neg_inf);
        __half* out_row =
            out_scores + static_cast<int64_t>(cur_tok) * score_stride;
        if (out_a16 && (cur_col0 + kKTile <= score_stride)) {
          const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
          const unsigned w0u = static_cast<unsigned>(bits) | (hi << 16);
          const unsigned w1u = __shfl_down_sync(0xffffffffu, w0u, 2);
          const unsigned w2u = __shfl_down_sync(0xffffffffu, w0u, 4);
          const unsigned w3u = __shfl_down_sync(0xffffffffu, w0u, 6);
          if ((j & 7) == 0) {
            *reinterpret_cast<uint4*>(out_row + cur_col0 + j) =
                make_uint4(w0u, w1u, w2u, w3u);
          }
        } else if ((cur_col0 + j) < score_stride) {
          out_row[cur_col0 + j] = __ushort_as_half(bits);
        }
      }
    } else {
      if (tid < kKTile && (cur_col0 + tid) < score_stride) {
        out_scores[static_cast<int64_t>(cur_tok) * score_stride + cur_col0 +
                   tid] = neg_inf;
      }
    }

    if (has_next) {
      __syncthreads();
      idx_p16_dequant_ks128_0bc(tid, s_ks_u4, raw_next, sc_next, ok_next);
      if (nxt_tok != cur_tok) {
        load_q_tok(nxt_tok);
        const int32_t np = __ldg(positions + nxt_tok);
        cur_vis = (np >= 0) ? ((np + 1) / ratio) : 0;
        cur_w0 =
            __ldg(q_weights_fp32 + static_cast<int64_t>(nxt_tok) * kH + w0_base);
        cur_w2 =
            __ldg(q_weights_fp32 + static_cast<int64_t>(nxt_tok) * kH + w2_base);
      }
      cur_tok = nxt_tok;
      cur_tx = nxt_tx;
      cur_seq = nxt_seq;
      cur_ocnt = nxt_ocnt;
      cur_valid = nxt_valid;
      lb_cur = lb_next;
      __syncthreads();
    }
  }
}

// Kernel 2: 1D Persistent 160-CTA flex-pair H=32 P16 scorer (even multi-token
// decode/verify batches, num_rows <= 64). Keeps 2-token s_q (16 KiB) permanent
// across tiles while unioning s_ks (32 KiB) with wscores (4 KiB) for exact
// 48 KiB SMEM (2 CTAs/SM), overlapping raw_next prefetch with HMMA. lmem == 0B.
__global__ __launch_bounds__(256, 2) void idx_p16_pers_flex_dyn_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    __half* __restrict__ out_scores,
    int32_t num_rows, int32_t max_blocks_per_seq, int32_t max_owned_blocks,
    int32_t ratio, int32_t score_stride, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  constexpr int kH = 32, kD = 128, kKTile = 128;
  __shared__ union {
    alignas(16) uint4 ks_u4[kKTile * 16];
    float wscores[2][4][kKTile];
  } s_k;
  __shared__ alignas(16) __half s_q[4][kH][64];

  uint64_t pair_mask = 0ull;
  uint8_t num_chunks = 0;
  int32_t tiles_per_seq = 0;
  {
    int32_t t = 0;
    while (t < num_rows) {
      const int32_t s0 = __ldg(token_to_seq + t);
      const int32_t oc = (s0 >= 0) ? __ldg(owned_counts + s0) : 0;
      const int32_t tot = min(oc << 4, score_stride);
      const int32_t nt = (tot > 0) ? ((tot + 127) >> 7) : 0;
      if (nt > tiles_per_seq) tiles_per_seq = nt;
      if ((t + 1) < num_rows && __ldg(token_to_seq + t + 1) == s0) {
        pair_mask |= (1ull << num_chunks);
        t += 2;
      } else {
        t += 1;
      }
      ++num_chunks;
    }
  }
  if (tiles_per_seq <= 0 || num_chunks == 0) return;

  const int32_t total_work = static_cast<int32_t>(num_chunks) * tiles_per_seq;
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t gdim = static_cast<int32_t>(gridDim.x);
  const int32_t w_beg = (bid * total_work) / gdim;
  const int32_t w_end = ((bid + 1) * total_work) / gdim;
  if (w_beg >= w_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1;
  const int qp = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
  const int q_row = wm * 8 + r, q_swz = (q_row & 7) << 3;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int j0 = wn * 32 + qp * 8 + (lane & 2);
  const int q_ld_h = tid >> 3, q_ld_c = (tid & 7) << 3;
  const int q_ld_swz = q_ld_c ^ ((q_ld_h & 7) << 3);
  const int64_t q_ld_base = static_cast<int64_t>(q_ld_h) * kD + q_ld_c;
  const int w0_base = wm * 8 + row_a, w2_base = w0_base + 2;
  const __half neg_inf = idx_neg_inf_half();
  const bool out_a16 = ((reinterpret_cast<uintptr_t>(out_scores) & 15u) == 0u) &&
                       ((score_stride & 7) == 0);

  auto chunk_tok0 = [&](int32_t c) -> int32_t {
    const uint64_t below =
        (c == 0) ? 0ull : (pair_mask & ((1ull << c) - 1ull));
    return c + __popcll(below);
  };
  auto chunk_has_t1 = [&](int32_t c) -> bool {
    return ((pair_mask >> c) & 1ull) != 0ull;
  };
  auto load_q_chunk = [&](int32_t tok0, bool has_t1) {
    const __half* ql0 =
        q_idx_fp16 + q_ld_base + static_cast<int64_t>(tok0) * (kH * kD);
    *reinterpret_cast<uint4*>(&s_q[0][q_ld_h][q_ld_swz]) =
        __ldg(reinterpret_cast<const uint4*>(ql0));
    *reinterpret_cast<uint4*>(&s_q[1][q_ld_h][q_ld_swz]) =
        __ldg(reinterpret_cast<const uint4*>(ql0 + 64));
    if (has_t1) {
      const __half* ql1 = ql0 + kH * kD;
      *reinterpret_cast<uint4*>(&s_q[2][q_ld_h][q_ld_swz]) =
          __ldg(reinterpret_cast<const uint4*>(ql1));
      *reinterpret_cast<uint4*>(&s_q[3][q_ld_h][q_ld_swz]) =
          __ldg(reinterpret_cast<const uint4*>(ql1 + 64));
    }
  };

  int32_t cur_c = w_beg / tiles_per_seq;
  int32_t cur_tx = w_beg - cur_c * tiles_per_seq;
  int32_t cur_tok0 = chunk_tok0(cur_c);
  bool cur_has1 = chunk_has_t1(cur_c);
  int32_t cur_seq = __ldg(token_to_seq + cur_tok0);
  int32_t cur_ocnt = (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
  int32_t cur_valid =
      max(0, min(kKTile, min(cur_ocnt << 4, score_stride) - (cur_tx << 7)));
  load_q_chunk(cur_tok0, cur_has1);

  uint4 raw_next[4];
  float sc_next[4];
  uint32_t ok_next = 0u;
  int32_t lb_cur = -1, lb_next = -1;
  if (cur_valid > 0) {
    const int32_t* seq_olb =
        owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks;
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
    idx_p16_prefetch_ks128(tid, lane, cur_tx << 7, cur_ocnt, cur_valid,
                           k_idx_cache_i8, k_idx_scales_fp32, seq_olb, seq_bt,
                           dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block,
                           phys_dummy_block, raw_next, sc_next, ok_next, lb_cur);
    idx_p16_dequant_ks128_0bc(tid, s_k.ks_u4, raw_next, sc_next, ok_next);
  }
  __syncthreads();

  for (int32_t w = w_beg; w < w_end; ++w) {
    const int32_t cur_col0 = cur_tx << 7;
    const bool has_next = (w + 1 < w_end);
    int32_t nxt_c = cur_c, nxt_tx = cur_tx + 1, nxt_tok0 = cur_tok0;
    int32_t nxt_seq = cur_seq, nxt_ocnt = cur_ocnt, nxt_valid = 0;
    bool nxt_has1 = cur_has1;
    if (has_next) {
      if (nxt_tx >= tiles_per_seq) {
        nxt_tx = 0;
        ++nxt_c;
        nxt_tok0 = chunk_tok0(nxt_c);
        nxt_has1 = chunk_has_t1(nxt_c);
        nxt_seq = __ldg(token_to_seq + nxt_tok0);
        nxt_ocnt = (nxt_seq >= 0) ? __ldg(owned_counts + nxt_seq) : 0;
      }
      nxt_valid =
          max(0, min(kKTile, min(nxt_ocnt << 4, score_stride) - (nxt_tx << 7)));
      if (nxt_valid > 0) {
        const int32_t* n_olb =
            owned_lb + static_cast<int64_t>(nxt_seq) * max_owned_blocks;
        const int32_t* n_bt =
            block_table + static_cast<int64_t>(nxt_seq) * max_blocks_per_seq;
        idx_p16_prefetch_ks128(tid, lane, nxt_tx << 7, nxt_ocnt, nxt_valid,
                               k_idx_cache_i8, k_idx_scales_fp32, n_olb, n_bt,
                               dcp_mask, dcp_shift, dcp_rank,
                               virtual_dummy_block, phys_dummy_block, raw_next,
                               sc_next, ok_next, lb_next);
      } else {
        lb_next = -1;
        ok_next = 0u;
      }
    }

    if (cur_valid > 0) {
      auto red_h = [&](int slot, int off, float w0, float w2,
                       const float c[8]) {
        float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
        float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
        float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
        float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
        s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
        s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
        if ((lane & 17) == 0) {
          s_k.wscores[slot][wm][off + j0 + 0] = s0;
          s_k.wscores[slot][wm][off + j0 + 1] = s1;
          s_k.wscores[slot][wm][off + j0 + 4] = s4;
          s_k.wscores[slot][wm][off + j0 + 5] = s5;
        }
      };

      if (cur_has1) {
        float c00[8] = {}, c01[8] = {}, c10[8] = {}, c11[8] = {};
#pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
          const int hk = k8 >> 3, k = (k8 & 7) << 3;
          const uint4 a0 =
              *reinterpret_cast<const uint4*>(&s_q[hk][q_row][k ^ q_swz]);
          const uint4 a1 =
              *reinterpret_cast<const uint4*>(&s_q[2 | hk][q_row][k ^ q_swz]);
          const uint4 b0 = s_k.ks_u4[b_row * 16 + (k8 ^ b_swz)];
          const uint4 b1 = s_k.ks_u4[(b_row + 64) * 16 + (k8 ^ b_swz)];
          IDX_P16_MMA(c00, a0.x, a0.y, b0.x, b0.y);
          IDX_P16_MMA(c01, a0.x, a0.y, b1.x, b1.y);
          IDX_P16_MMA(c10, a1.x, a1.y, b0.x, b0.y);
          IDX_P16_MMA(c11, a1.x, a1.y, b1.x, b1.y);
          IDX_P16_MMA(c00, a0.z, a0.w, b0.z, b0.w);
          IDX_P16_MMA(c01, a0.z, a0.w, b1.z, b1.w);
          IDX_P16_MMA(c10, a1.z, a1.w, b0.z, b0.w);
          IDX_P16_MMA(c11, a1.z, a1.w, b1.z, b1.w);
        }
        __syncthreads();
        const float w00 =
            __ldg(q_weights_fp32 + static_cast<int64_t>(cur_tok0) * kH + w0_base);
        const float w02 =
            __ldg(q_weights_fp32 + static_cast<int64_t>(cur_tok0) * kH + w2_base);
        const float w10 = __ldg(
            q_weights_fp32 + static_cast<int64_t>(cur_tok0 + 1) * kH + w0_base);
        const float w12 = __ldg(
            q_weights_fp32 + static_cast<int64_t>(cur_tok0 + 1) * kH + w2_base);
        red_h(0, 0, w00, w02, c00);
        red_h(0, 64, w00, w02, c01);
        red_h(1, 0, w10, w12, c10);
        red_h(1, 64, w10, w12, c11);
      } else {
        float c00[8] = {}, c01[8] = {};
#pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
          const int hk = k8 >> 3, k = (k8 & 7) << 3;
          const uint4 a0 =
              *reinterpret_cast<const uint4*>(&s_q[hk][q_row][k ^ q_swz]);
          const uint4 b0 = s_k.ks_u4[b_row * 16 + (k8 ^ b_swz)];
          const uint4 b1 = s_k.ks_u4[(b_row + 64) * 16 + (k8 ^ b_swz)];
          IDX_P16_MMA(c00, a0.x, a0.y, b0.x, b0.y);
          IDX_P16_MMA(c01, a0.x, a0.y, b1.x, b1.y);
          IDX_P16_MMA(c00, a0.z, a0.w, b0.z, b0.w);
          IDX_P16_MMA(c01, a0.z, a0.w, b1.z, b1.w);
        }
        __syncthreads();
        const float w00 =
            __ldg(q_weights_fp32 + static_cast<int64_t>(cur_tok0) * kH + w0_base);
        const float w02 =
            __ldg(q_weights_fp32 + static_cast<int64_t>(cur_tok0) * kH + w2_base);
        red_h(0, 0, w00, w02, c00);
        red_h(0, 64, w00, w02, c01);
      }
      __syncthreads();

      const int ti = tid >> 7, j = tid & 127;
      if (ti == 0 || cur_has1) {
        const int32_t lb_j = __shfl_sync(0xFFFFFFFFu, lb_cur, j >> 4);
        const int32_t gcol =
            (j < cur_valid && lb_j >= 0) ? ((lb_j << 4) | (j & 15)) : -1;
        const int32_t pos_i = __ldg(positions + cur_tok0 + ti);
        const int32_t vis_i = (pos_i >= 0) ? ((pos_i + 1) / ratio) : 0;
        const bool ok = (j < cur_valid) && (gcol >= 0) && (gcol < vis_i);
        float tot = 0.0f;
        if (ok) {
          tot = s_k.wscores[ti][0][j];
          tot += s_k.wscores[ti][1][j] + s_k.wscores[ti][2][j] +
                 s_k.wscores[ti][3][j];
        }
        const uint16_t bits =
            __half_as_ushort(ok ? __float2half_rn(tot) : neg_inf);
        __half* out_row =
            out_scores + static_cast<int64_t>(cur_tok0 + ti) * score_stride;
        if (out_a16 && (cur_col0 + kKTile <= score_stride)) {
          const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
          const unsigned w0u = static_cast<unsigned>(bits) | (hi << 16);
          const unsigned w1u = __shfl_down_sync(0xffffffffu, w0u, 2);
          const unsigned w2u = __shfl_down_sync(0xffffffffu, w0u, 4);
          const unsigned w3u = __shfl_down_sync(0xffffffffu, w0u, 6);
          if ((j & 7) == 0) {
            *reinterpret_cast<uint4*>(out_row + cur_col0 + j) =
                make_uint4(w0u, w1u, w2u, w3u);
          }
        } else if ((cur_col0 + j) < score_stride) {
          out_row[cur_col0 + j] = __ushort_as_half(bits);
        }
      }
    }

    if (has_next) {
      __syncthreads();
      if (nxt_valid > 0) {
        idx_p16_dequant_ks128_0bc(tid, s_k.ks_u4, raw_next, sc_next, ok_next);
      }
      if (nxt_c != cur_c) load_q_chunk(nxt_tok0, nxt_has1);
      cur_c = nxt_c;
      cur_tx = nxt_tx;
      cur_tok0 = nxt_tok0;
      cur_has1 = nxt_has1;
      cur_seq = nxt_seq;
      cur_ocnt = nxt_ocnt;
      cur_valid = nxt_valid;
      lb_cur = lb_next;
      __syncthreads();
    }
  }
}

// Kernel 3: Single-pass s_ks-reuse H=32 P16 scorer for odd multi-token sequences
// (e.g. 4seq x 3tok, ragged batches) and small-M single-seq DCP4 batches.
// Loads & dequantizes each 128-key tile ONCE per sequence with 4-lane P16 lookup,
// 0-BC STS.128, and vectorized uint4 output stores. lmem == 0B.
__global__ __launch_bounds__(256, 2) void idx_p16_reuse_k128_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    __half* __restrict__ out_scores,
    int32_t num_rows, int32_t t_tile, int32_t max_blocks_per_seq,
    int32_t max_owned_blocks, int32_t ratio, int32_t score_stride,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  constexpr int kH = 32, kD = 128, kKTile = 128;
  __shared__ alignas(16) uint4 s_ks_u4[kKTile * 16];
  __shared__ union {
    alignas(16) __half q[4][kH][64];
    float wscores[2][4][kKTile];
  } s_u;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1;
  const int qp = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
  const int q_row = wm * 8 + r, q_swz = (q_row & 7) << 3;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int j0 = wn * 32 + qp * 8 + (lane & 2);
  const int q_ld_h = tid >> 3, q_ld_c = (tid & 7) << 3;
  const int q_ld_swz = q_ld_c ^ ((q_ld_h & 7) << 3);
  const int64_t q_ld_base = static_cast<int64_t>(q_ld_h) * kD + q_ld_c;
  const int w0_base = wm * 8 + row_a, w2_base = w0_base + 2;
  const __half neg_inf = idx_neg_inf_half();
  const bool out_a16 = ((reinterpret_cast<uintptr_t>(out_scores) & 15u) == 0u) &&
                       ((score_stride & 7) == 0);

  auto load_q_pair = [&](int32_t t0, bool has1) {
    const __half* ql0 =
        q_idx_fp16 + q_ld_base + static_cast<int64_t>(t0) * (kH * kD);
    *reinterpret_cast<uint4*>(&s_u.q[0][q_ld_h][q_ld_swz]) =
        __ldg(reinterpret_cast<const uint4*>(ql0));
    *reinterpret_cast<uint4*>(&s_u.q[1][q_ld_h][q_ld_swz]) =
        __ldg(reinterpret_cast<const uint4*>(ql0 + 64));
    if (has1) {
      const __half* ql1 = ql0 + kH * kD;
      *reinterpret_cast<uint4*>(&s_u.q[2][q_ld_h][q_ld_swz]) =
          __ldg(reinterpret_cast<const uint4*>(ql1));
      *reinterpret_cast<uint4*>(&s_u.q[3][q_ld_h][q_ld_swz]) =
          __ldg(reinterpret_cast<const uint4*>(ql1 + 64));
    }
  };
  auto red_h = [&](int slot, int off, float w0, float w2, const float c[8]) {
    float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
    float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
    float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
    float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
    if ((lane & 17) == 0) {
      s_u.wscores[slot][wm][off + j0 + 0] = s0;
      s_u.wscores[slot][wm][off + j0 + 1] = s1;
      s_u.wscores[slot][wm][off + j0 + 4] = s4;
      s_u.wscores[slot][wm][off + j0 + 5] = s5;
    }
  };

  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * kKTile;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKTile;
  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * t_tile;

  for (int32_t col0 = col_start; col0 < score_stride; col0 += col_step) {
    int32_t loaded_seq = -2, loaded_valid = 0, max_tot = 0, lb_cur = -1;
    for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * t_tile;
         t_beg < num_rows; t_beg += t_stride) {
      const int32_t t_end = min(num_rows, t_beg + t_tile);
      for (int32_t tok = t_beg; tok < t_end;) {
        const int32_t cur_seq = __ldg(token_to_seq + tok);
        if (cur_seq != loaded_seq) {
          const int32_t ocnt =
              (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
          const int32_t tot_loc = min(ocnt << 4, score_stride);
          if (tot_loc > max_tot) max_tot = tot_loc;
          const int32_t nvalid = max(0, min(kKTile, tot_loc - col0));
          loaded_seq = cur_seq;
          loaded_valid = nvalid;
          if (nvalid <= 0) {
            do {
              ++tok;
            } while (tok < t_end && __ldg(token_to_seq + tok) == cur_seq);
            continue;
          }
          const int32_t* seq_olb =
              owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks;
          const int32_t* seq_bt =
              block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
          uint4 raw[4];
          float sc[4];
          uint32_t okm = 0u;
          idx_p16_prefetch_ks128(tid, lane, col0, ocnt, nvalid, k_idx_cache_i8,
                                 k_idx_scales_fp32, seq_olb, seq_bt, dcp_mask,
                                 dcp_shift, dcp_rank, virtual_dummy_block,
                                 phys_dummy_block, raw, sc, okm, lb_cur);
          __syncthreads();
          idx_p16_dequant_ks128_0bc(tid, s_ks_u4, raw, sc, okm);
        }
        if (loaded_valid <= 0) {
          ++tok;
          continue;
        }
        const int32_t lb0 = __shfl_sync(0xFFFFFFFFu, lb_cur, 0);
        const int32_t gcol0 = (lb0 >= 0) ? (lb0 << 4) : -1;
        const int32_t pos0 = __ldg(positions + tok);
        const int32_t vis0 = (pos0 >= 0) ? ((pos0 + 1) / ratio) : 0;
        if (gcol0 < 0 || gcol0 >= vis0) {
          if (tid < kKTile && (col0 + tid) < score_stride) {
            out_scores[static_cast<int64_t>(tok) * score_stride + col0 + tid] =
                neg_inf;
          }
          ++tok;
          continue;
        }
        bool has1 = false;
        int32_t vis1 = 0;
        if ((tok + 1) < t_end && __ldg(token_to_seq + tok + 1) == cur_seq) {
          const int32_t pos1 = __ldg(positions + tok + 1);
          const int32_t v1 = (pos1 >= 0) ? ((pos1 + 1) / ratio) : 0;
          if (gcol0 < v1) {
            vis1 = v1;
            has1 = true;
          }
        }
        load_q_pair(tok, has1);
        __syncthreads();

        if (has1) {
          float c00[8] = {}, c01[8] = {}, c10[8] = {}, c11[8] = {};
#pragma unroll
          for (int k8 = 0; k8 < 16; ++k8) {
            const int hk = k8 >> 3, k = (k8 & 7) << 3;
            const uint4 a0 =
                *reinterpret_cast<const uint4*>(&s_u.q[hk][q_row][k ^ q_swz]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(
                &s_u.q[2 | hk][q_row][k ^ q_swz]);
            const uint4 b0 = s_ks_u4[b_row * 16 + (k8 ^ b_swz)];
            const uint4 b1 = s_ks_u4[(b_row + 64) * 16 + (k8 ^ b_swz)];
            IDX_P16_MMA(c00, a0.x, a0.y, b0.x, b0.y);
            IDX_P16_MMA(c01, a0.x, a0.y, b1.x, b1.y);
            IDX_P16_MMA(c10, a1.x, a1.y, b0.x, b0.y);
            IDX_P16_MMA(c11, a1.x, a1.y, b1.x, b1.y);
            IDX_P16_MMA(c00, a0.z, a0.w, b0.z, b0.w);
            IDX_P16_MMA(c01, a0.z, a0.w, b1.z, b1.w);
            IDX_P16_MMA(c10, a1.z, a1.w, b0.z, b0.w);
            IDX_P16_MMA(c11, a1.z, a1.w, b1.z, b1.w);
          }
          __syncthreads();
          const float w00 =
              __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH + w0_base);
          const float w02 =
              __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH + w2_base);
          const float w10 = __ldg(
              q_weights_fp32 + static_cast<int64_t>(tok + 1) * kH + w0_base);
          const float w12 = __ldg(
              q_weights_fp32 + static_cast<int64_t>(tok + 1) * kH + w2_base);
          red_h(0, 0, w00, w02, c00);
          red_h(0, 64, w00, w02, c01);
          red_h(1, 0, w10, w12, c10);
          red_h(1, 64, w10, w12, c11);
        } else {
          float c00[8] = {}, c01[8] = {};
#pragma unroll
          for (int k8 = 0; k8 < 16; ++k8) {
            const int hk = k8 >> 3, k = (k8 & 7) << 3;
            const uint4 a0 =
                *reinterpret_cast<const uint4*>(&s_u.q[hk][q_row][k ^ q_swz]);
            const uint4 b0 = s_ks_u4[b_row * 16 + (k8 ^ b_swz)];
            const uint4 b1 = s_ks_u4[(b_row + 64) * 16 + (k8 ^ b_swz)];
            IDX_P16_MMA(c00, a0.x, a0.y, b0.x, b0.y);
            IDX_P16_MMA(c01, a0.x, a0.y, b1.x, b1.y);
            IDX_P16_MMA(c00, a0.z, a0.w, b0.z, b0.w);
            IDX_P16_MMA(c01, a0.z, a0.w, b1.z, b1.w);
          }
          __syncthreads();
          const float w00 =
              __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH + w0_base);
          const float w02 =
              __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH + w2_base);
          red_h(0, 0, w00, w02, c00);
          red_h(0, 64, w00, w02, c01);
        }
        __syncthreads();

        const int ti = tid >> 7, j = tid & 127;
        if (ti == 0 || has1) {
          const int32_t lb_j = __shfl_sync(0xFFFFFFFFu, lb_cur, j >> 4);
          const int32_t gcol =
              (j < loaded_valid && lb_j >= 0) ? ((lb_j << 4) | (j & 15)) : -1;
          const int32_t vis_i = (ti == 0) ? vis0 : vis1;
          const bool ok = (j < loaded_valid) && (gcol >= 0) && (gcol < vis_i);
          float tot = 0.0f;
          if (ok) {
            tot = s_u.wscores[ti][0][j];
            tot += s_u.wscores[ti][1][j] + s_u.wscores[ti][2][j] +
                   s_u.wscores[ti][3][j];
          }
          const uint16_t bits =
              __half_as_ushort(ok ? __float2half_rn(tot) : neg_inf);
          __half* out_row =
              out_scores + static_cast<int64_t>(tok + ti) * score_stride;
          if (out_a16 && (col0 + kKTile <= score_stride)) {
            const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
            const unsigned w0u = static_cast<unsigned>(bits) | (hi << 16);
            const unsigned w1u = __shfl_down_sync(0xffffffffu, w0u, 2);
            const unsigned w2u = __shfl_down_sync(0xffffffffu, w0u, 4);
            const unsigned w3u = __shfl_down_sync(0xffffffffu, w0u, 6);
            if ((j & 7) == 0) {
              *reinterpret_cast<uint4*>(out_row + col0 + j) =
                  make_uint4(w0u, w1u, w2u, w3u);
            }
          } else if ((col0 + j) < score_stride) {
            out_row[col0 + j] = __ushort_as_half(bits);
          }
        }
        tok += has1 ? 2 : 1;
        __syncthreads();
      }
    }
    if (col0 + col_step >= max_tot) break;
  }
}

static inline void carve_mla_index_p16_h32() {
  (void)cudaFuncSetAttribute(idx_p16_pers_nt1_dyn_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(idx_p16_pers_flex_dyn_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(idx_p16_reuse_k128_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
}

static inline void launch_mla_index_p16_h32(
    const OnecatMlaIndexInt8Desc* desc, dim3 grid, int32_t t_tile,
    int32_t est_owned_tiles, int32_t dcp_mask, int32_t dcp_shift,
    cudaStream_t cu_stream) {
  const auto* q_h = static_cast<const __half*>(desc->q_idx_fp16);
  const auto* k_i8 = static_cast<const int8_t*>(desc->k_idx_cache_i8);
  auto* out_h = static_cast<__half*>(desc->out_scores_fp16);
  if (desc->num_rows == desc->num_seqs) {
    idx_p16_pers_nt1_dyn_kernel<<<160u, 256u, 0, cu_stream>>>(
        q_h, k_i8, desc->k_idx_scales_fp32, desc->q_weights_fp32,
        desc->block_table, desc->token_to_seq, desc->positions,
        desc->out_owned_lb, desc->out_owned_counts, out_h, desc->num_rows,
        desc->max_blocks_per_seq, desc->max_owned_blocks, desc->ratio,
        desc->score_stride, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block);
    return;
  }
  const bool use_reuse =
      (desc->num_rows > 2 * desc->num_seqs &&
       (desc->num_rows % (2 * desc->num_seqs)) != 0) ||
      (desc->num_seqs == 1 && desc->num_rows <= 8 && est_owned_tiles <= 160);
  if (use_reuse) {
    idx_p16_reuse_k128_kernel<<<grid, 256u, 0, cu_stream>>>(
        q_h, k_i8, desc->k_idx_scales_fp32, desc->q_weights_fp32,
        desc->block_table, desc->token_to_seq, desc->positions,
        desc->out_owned_lb, desc->out_owned_counts, out_h, desc->num_rows,
        t_tile, desc->max_blocks_per_seq, desc->max_owned_blocks, desc->ratio,
        desc->score_stride, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block);
  } else {
    idx_p16_pers_flex_dyn_kernel<<<160u, 256u, 0, cu_stream>>>(
        q_h, k_i8, desc->k_idx_scales_fp32, desc->q_weights_fp32,
        desc->block_table, desc->token_to_seq, desc->positions,
        desc->out_owned_lb, desc->out_owned_counts, out_h, desc->num_rows,
        desc->max_blocks_per_seq, desc->max_owned_blocks, desc->ratio,
        desc->score_stride, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block);
  }
}

#undef IDX_P16_MMA

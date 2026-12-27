// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — SM70 High-Throughput Prefill Mode-B Candidate Block
// H=32 INT8 HMMA884 Indexer Scorers:
//   1. `mla_index_score_int8_mode_b_pf_h32_kernel` (256t, 2 CTAs/SM, 47.8 KiB
//      static SMEM, 32-blk 32D double-buffered 2x2 HMMA, 0B spill, regs <= 128).
//   2. `mla_index_score_int8_mode_b_pf4_h32_kernel` (512t, 1 CTA/SM, 96.9 KiB
//      dynamic SMEM, 4-token union dedup up to 2560 unique blocks via uint16
//      compact indices, warp-aggregated Phase A with zero ht_slot clear,
//      popcount-ordered bucket sort, 32-blk 32D 4x2 HMMA + 64-blk 2x2 fallback,
//      0B spill, regs <= 128, 0-ULP bit-exact with mode_b_pf_h32).
// Included inside anonymous namespace of `mla_indexer_v4.cu` after
// `mla_indexer_prefill_p16.cuh`.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#pragma once

// Streaming L2-bypassing 128-bit & 32-bit global loads for one-shot inputs
// (`cand_blocks`, `q_idx_fp16`) so `k_idx_cache_i8` stays hot in V100 6 MB L2.
__device__ __forceinline__ uint4 idx_mode_b_ldcs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ int32_t idx_mode_b_ldcs_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

// Branchless single-16B INT8 -> 2x uint4 FP16 PRMT dequantizer + 0-BC SMEM
// store for 256-key x 32D quarter-slice (`uint4 s_ks[256 * 4]`, 16 KiB).
// Bit-exact with `idx_pf16_dq_store_half` including tiny scales (< 1e-4).
__device__ __forceinline__ void idx_mode_b_dq_store_qtr32(
    int tid, uint4* __restrict__ s_ks, uint4 raw16, float scale) {
  const float asc = fabsf(scale);
  const bool tiny = (asc > 0.0f && asc < 1e-4f);
  const uint32_t exp_w = tiny ? 0x3C003C00u : 0x64006400u;
  const half2 bias = __half2half2(__ushort_as_half(tiny ? 0xBC80u : 0xE480u));
  const half2 sc2 = __float2half2_rn(tiny ? (scale * 1024.0f) : scale);
  auto dq8 = [&](uint32_t rx, uint32_t ry) -> uint4 {
    const uint32_t u0 = rx ^ 0x80808080u;
    const uint32_t u1 = ry ^ 0x80808080u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp_w));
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
  const int j_ld = tid >> 1;
  const int bc = (tid & 1) << 1;
  const int swz = ((j_ld >> 1) & 1) | ((j_ld & 8) >> 2);
  s_ks[(j_ld << 2) | (bc ^ swz)] = dq8(raw16.x, raw16.y);
  s_ks[(j_ld << 2) | ((bc | 1) ^ swz)] = dq8(raw16.z, raw16.w);
}

// One 32-dim quarter-step of 2x2 Volta HMMA (128 SASS HMMA STEPs/warp, 0.50
// LDS/MMA, accumulator-interleaved, zero lookahead regs -> 0B spill).
__device__ __forceinline__ void idx_mode_b_hmma_qtr32_2x2(
    const uint4* __restrict__ q_p, const uint4* __restrict__ ks_p, int b_swz,
    int r, int q_k_off, float c00[8], float c01[8], float c10[8],
    float c11[8]) {
#pragma unroll
  for (int k8 = 0; k8 < 4; ++k8) {
    const int qk = (q_k_off + k8) ^ r;
    const int ks_i = k8 ^ b_swz;
    const uint4 b0 = ks_p[ks_i];
    const uint4 b1 = ks_p[32 * 4 + ks_i];
    const uint4 a0 = q_p[qk];
    const uint4 a1 = q_p[8 * 16 + qk];
    MLA_IDX4_MMA_8N8K4(c00, a0.x, a0.y, b0.x, b0.y);
    MLA_IDX4_MMA_8N8K4(c01, a0.x, a0.y, b1.x, b1.y);
    MLA_IDX4_MMA_8N8K4(c10, a1.x, a1.y, b0.x, b0.y);
    MLA_IDX4_MMA_8N8K4(c11, a1.x, a1.y, b1.x, b1.y);
    MLA_IDX4_MMA_8N8K4(c00, a0.z, a0.w, b0.z, b0.w);
    MLA_IDX4_MMA_8N8K4(c01, a0.z, a0.w, b1.z, b1.w);
    MLA_IDX4_MMA_8N8K4(c10, a1.z, a1.w, b0.z, b0.w);
    MLA_IDX4_MMA_8N8K4(c11, a1.z, a1.w, b1.z, b1.w);
  }
}

// One 32-dim quarter-step of 4x2 Volta HMMA (256 SASS HMMA STEPs/warp, 0.375
// LDS/MMA, software-pipelined LDS -> <= 128 regs, 0B stack/spill).
__device__ __forceinline__ void idx_mode_b_hmma_qtr32_4x2(
    const uint4* __restrict__ q_p, const uint4* __restrict__ ks_p, int b_swz,
    int r, int q_k_off, float c00[8], float c01[8], float c10[8], float c11[8],
    float c20[8], float c21[8], float c30[8], float c31[8]) {
  int qk = q_k_off ^ r;
  uint4 b0 = ks_p[b_swz];
  uint4 b1 = ks_p[32 * 4 + b_swz];
  uint4 a0 = q_p[qk];
  uint4 a1 = q_p[8 * 16 + qk];
#pragma unroll 1
  for (int k8 = 0; k8 < 4; ++k8) {
    MLA_IDX4_MMA_8N8K4(c00, a0.x, a0.y, b0.x, b0.y);
    MLA_IDX4_MMA_8N8K4(c00, a0.z, a0.w, b0.z, b0.w);
    MLA_IDX4_MMA_8N8K4(c01, a0.x, a0.y, b1.x, b1.y);
    MLA_IDX4_MMA_8N8K4(c01, a0.z, a0.w, b1.z, b1.w);
    a0 = q_p[16 * 16 + qk];
    MLA_IDX4_MMA_8N8K4(c10, a1.x, a1.y, b0.x, b0.y);
    MLA_IDX4_MMA_8N8K4(c11, a1.x, a1.y, b1.x, b1.y);
    MLA_IDX4_MMA_8N8K4(c10, a1.z, a1.w, b0.z, b0.w);
    MLA_IDX4_MMA_8N8K4(c11, a1.z, a1.w, b1.z, b1.w);
    a1 = q_p[24 * 16 + qk];
    MLA_IDX4_MMA_8N8K4(c20, a0.x, a0.y, b0.x, b0.y);
    MLA_IDX4_MMA_8N8K4(c21, a0.x, a0.y, b1.x, b1.y);
    MLA_IDX4_MMA_8N8K4(c20, a0.z, a0.w, b0.z, b0.w);
    MLA_IDX4_MMA_8N8K4(c21, a0.z, a0.w, b1.z, b1.w);
    const bool more = (k8 < 3);
    const int kn = (k8 + 1) & 3;
    qk = (q_k_off + kn) ^ r;
    const int k_swz = kn ^ b_swz;
    if (more) a0 = q_p[qk];
    MLA_IDX4_MMA_8N8K4(c30, a1.x, a1.y, b0.x, b0.y);
    MLA_IDX4_MMA_8N8K4(c30, a1.z, a1.w, b0.z, b0.w);
    if (more) b0 = ks_p[k_swz];
    MLA_IDX4_MMA_8N8K4(c31, a1.x, a1.y, b1.x, b1.y);
    MLA_IDX4_MMA_8N8K4(c31, a1.z, a1.w, b1.z, b1.w);
    if (more) {
      b1 = ks_p[32 * 4 + k_swz];
      a1 = q_p[8 * 16 + qk];
    }
  }
}

// ============================================================================
// 1. Single-Token 256-Thread 2-CTA/SM 2x2 HMMA Mode-B Scorer (47.8 KiB SMEM)
//    Used for dcp==1, num_cand_blocks > 2048, or kv > 512K; also exact
//    bit-parity reference for pf4_h32.
// ============================================================================
__global__ __launch_bounds__(256, 2) void mla_index_score_int8_mode_b_pf_h32_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ cand_blocks,
    __half* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size_comp, int32_t max_blocks_per_seq,
    int32_t ratio, int32_t score_stride, int32_t num_cand_blocks,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, int32_t q_layout) {
  constexpr int kH = 32, kD = 128, kKTile = 256, kMaxOwn = 384;

  // 8,192 + 32,768 + 2,048 + 4,608 + 128 + 32 + 4 = 47,780 B (<= 48 KiB -> 2 CTAs/SM).
  __shared__ alignas(16) uint4 s_q[kH * 16];
  __shared__ alignas(16) uint4 s_ks[2][kKTile * 4];
  __shared__ float s_wscores[2][kKTile];
  __shared__ int32_t s_own_bi[kMaxOwn];
  __shared__ int32_t s_own_cb[kMaxOwn];
  __shared__ int32_t s_own_pb[kMaxOwn];
  __shared__ float s_w[kH];
  __shared__ int32_t s_warp_cnt[8];
  __shared__ int32_t s_n_owned;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t cb_beg = (bx * num_cand_blocks) / gx;
  const int32_t cb_end = ((bx + 1) * num_cand_blocks) / gx;
  if (cb_beg >= cb_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 2;  // 0: heads 0..15, 1: heads 16..31
  const int wn = wid & 3;   // 0..3: 4 strips x 64 keys = 256 keys (32 blocks)
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = (wn << 6) + (qp << 3) + r;
  const int b_swz = ((b_row >> 1) & 1) | ((b_row & 8) >> 2);
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int j0 = (wn << 6) + (qp << 3) + (lane & 2);

  const uint4* const q_p = s_q + (wm * 16 + r) * 16;
  const uint4* const ks_p0 = s_ks[0] + (b_row << 2);

  const __half neg_inf = idx_neg_inf_half();
  const uint4 neg_inf_u4 =
      make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
  const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
  const int32_t p_mask = page_size_comp - 1;

  const bool is_ag = (q_layout != 0 && dcp_size > 1);
  const bool is_packed_qw = (q_layout == 2 && dcp_size > 1);
  const int lh_shift = is_ag ? (5 - dcp_shift) : 5;
  const int32_t local_h = 1 << lh_shift;
  const int lh_mask = local_h - 1;
  const int64_t q_rank_stride_h = static_cast<int64_t>(num_rows) * local_h *
                                  (is_packed_qw ? (kD + 2) : kD);
  const int64_t w_rank_stride_f = static_cast<int64_t>(num_rows) * local_h *
                                  (is_packed_qw ? (kD / 2 + 1) : 1);
  const int64_t w_in_rank_off_f =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD / 2)) : 0;

  const int qh = tid >> 3;
  const int qk8 = tid & 7;
  const int q_rg = is_ag ? (qh >> lh_shift) : 0;
  const int q_lh = is_ag ? (qh & lh_mask) : qh;
  const int q_c0 = qk8 ^ (qh & 7);
  const int q_c1 = (qk8 + 8) ^ (qh & 7);

  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_rows;
       tok += static_cast<int32_t>(gridDim.y)) {
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t pos = __ldg(positions + tok);
    const int32_t vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
    __half* const out_row =
        out_scores + static_cast<int64_t>(tok) * score_stride;

    if (seq < 0 || vis <= 0) {
      for (int32_t bi = cb_beg + tid; bi < cb_end; bi += 256) {
        const int32_t c0 = bi << 3;
        if (c0 + 8 <= score_stride) {
          idx_pf16_stcs_u4(reinterpret_cast<uint4*>(out_row + c0), neg_inf_u4);
        }
      }
      continue;
    }

    const __half* const q_line =
        q_idx_fp16 + static_cast<int64_t>(q_rg) * q_rank_stride_h +
        (static_cast<int64_t>(tok) * local_h + q_lh) * kD + (qk8 << 3);
    s_q[qh * 16 + q_c0] =
        idx_mode_b_ldcs_u4(reinterpret_cast<const uint4*>(q_line));
    s_q[qh * 16 + q_c1] =
        idx_mode_b_ldcs_u4(reinterpret_cast<const uint4*>(q_line + 64));
    if (tid < kH) {
      if (is_ag) {
        const int rg = tid >> lh_shift;
        const int lh = tid & lh_mask;
        s_w[tid] = __ldg(q_weights_fp32 +
                         static_cast<int64_t>(rg) * w_rank_stride_f +
                         w_in_rank_off_f +
                         static_cast<int64_t>(tok) * local_h + lh);
      } else {
        s_w[tid] = __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH + tid);
      }
    }

    const int32_t* const seq_bt =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
    const int32_t* const row_cand =
        cand_blocks + static_cast<int64_t>(tok) * num_cand_blocks;

    auto res2 = [&](int32_t o0, int32_t nk, int32_t ri_out[2]) {
      const int jb = tid >> 1;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int j = jb + (u << 7);
        int32_t ri = -1;
        if (j < nk) {
          const int32_t bl = o0 + (j >> 3);
          const int32_t gc = (s_own_cb[bl] << 3) + (j & 7);
          if (gc < vis) {
            const int32_t rib =
                (p_shift >= 0) ? (gc & p_mask) : (gc % page_size_comp);
            ri = s_own_pb[bl] * page_size_comp + rib;
          }
        }
        ri_out[u] = ri;
      }
    };

    auto ld2 = [&](const int32_t ri[2], int qtr, bool lsc, bool hi,
                   uint4 raw[2], float sc[2]) {
      const int coff = (qtr << 5) + ((tid & 1) << 4);
      const int hk = qtr >> 1;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int32_t r0 = (u == 0 || hi) ? ri[u] : -1;
        if (r0 >= 0) {
          const int64_t r64 = static_cast<int64_t>(r0);
          raw[u] = __ldg(reinterpret_cast<const uint4*>(
              k_idx_cache_i8 + (r64 << 7) + coff));
          if (lsc) sc[u] = __ldg(k_idx_scales_fp32 + (r64 << 1) + hk);
        } else {
          raw[u] = make_uint4(0u, 0u, 0u, 0u);
          if (lsc) sc[u] = 0.0f;
        }
      }
    };

    int32_t n_owned = 0;
    for (int32_t cbase = cb_beg; cbase < cb_end; cbase += 256) {
      const int32_t bi = cbase + tid;
      int32_t cb = -1, pb = -1;
      if (bi < cb_end && (bi << 3) + 8 <= score_stride) {
        cb = idx_mode_b_ldcs_i32(row_cand + bi);
        if (cb >= 0 && (cb << 3) < vis) {
          const int32_t lb = (p_shift >= 0) ? ((cb << 3) >> p_shift)
                                            : ((cb << 3) / page_size_comp);
          if (lb >= 0 && lb < max_blocks_per_seq) {
            pb = idx_dcp_filter_block(__ldg(seq_bt + lb), dcp_mask, dcp_shift,
                                      dcp_rank, virtual_dummy_block,
                                      phys_dummy_block);
          }
        }
      }
      const bool take = (pb >= 0);
      if (bi < cb_end && !take) {
        const int32_t c0 = bi << 3;
        if (c0 + 8 <= score_stride) {
          idx_pf16_stcs_u4(reinterpret_cast<uint4*>(out_row + c0), neg_inf_u4);
        }
      }
      const uint32_t bal = __ballot_sync(0xFFFFFFFFu, take);
      const int32_t loff = __popc(bal & ((1u << lane) - 1u));
      if (lane == 31) s_warp_cnt[wid] = __popc(bal);
      __syncthreads();
      if (wid == 0) {
        const int32_t c = (lane < 8) ? s_warp_cnt[lane] : 0;
        int32_t inc = c;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
          const int32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
          if (lane >= off) inc += v;
        }
        if (lane < 8) s_warp_cnt[lane] = n_owned + (inc - c);
        if (lane == 7) s_n_owned = n_owned + inc;
      }
      __syncthreads();
      n_owned = s_n_owned;
      if (take) {
        const int32_t dst = s_warp_cnt[wid] + loff;
        s_own_bi[dst] = bi;
        s_own_cb[dst] = cb;
        s_own_pb[dst] = pb;
      }

      const bool flush_now = (cbase + 256 >= cb_end) || (n_owned + 256 > kMaxOwn);
      if (!flush_now || n_owned == 0) continue;
      __syncthreads();

      uint4 raw[2];
      float sc[2] = {0.0f, 0.0f};
      int32_t cur_ri[2];
      const int32_t ib = min(32, n_owned);
      const bool ihi = (ib > 16);
      res2(0, ib << 3, cur_ri);
      ld2(cur_ri, 0, true, ihi, raw, sc);
      idx_mode_b_dq_store_qtr32(tid, s_ks[0], raw[0], sc[0]);
      if (ihi) idx_mode_b_dq_store_qtr32(tid + 256, s_ks[0], raw[1], sc[1]);
      __syncthreads();

      for (int32_t o0 = 0; o0 < n_owned; o0 += 32) {
        const int32_t cb_n = min(32, n_owned - o0);
        const bool hi = (cb_n > 16);
        const bool hn = (o0 + 32 < n_owned);
        const bool aw = ((wn << 3) < cb_n);

        float c00[8] = {}, c01[8] = {}, c10[8] = {}, c11[8] = {};
#pragma unroll 1
        for (int qtr = 0; qtr < 3; ++qtr) {
          const int nxt = qtr + 1;
          ld2(cur_ri, nxt, nxt == 2, hi, raw, sc);
          if (aw) {
            idx_mode_b_hmma_qtr32_2x2(q_p, ks_p0 + ((qtr & 1) << 10), b_swz, r,
                                      qtr << 2, c00, c01, c10, c11);
          }
          uint4* const dst = s_ks[nxt & 1];
          idx_mode_b_dq_store_qtr32(tid, dst, raw[0], sc[0]);
          if (hi) idx_mode_b_dq_store_qtr32(tid + 256, dst, raw[1], sc[1]);
          __syncthreads();
        }

        const int32_t nb = hn ? min(32, n_owned - (o0 + 32)) : 0;
        const bool nhi = (nb > 16);
        if (hn) {
          res2(o0 + 32, nb << 3, cur_ri);
          ld2(cur_ri, 0, true, nhi, raw, sc);
        }
        if (aw) {
          idx_mode_b_hmma_qtr32_2x2(q_p, ks_p0 + 1024, b_swz, r, 12, c00, c01,
                                    c10, c11);
          const float w00 = s_w[wm * 16 + row_a];
          const float w02 = s_w[wm * 16 + row_a + 2];
          const float w10 = s_w[wm * 16 + 8 + row_a];
          const float w12 = s_w[wm * 16 + 8 + row_a + 2];
          auto reduce_store = [&](int co, const float h0[8], const float h1[8]) {
            float s0 =
                (fmaxf(h0[0], 0.0f) * w00 + fmaxf(h0[2], 0.0f) * w02) +
                (fmaxf(h1[0], 0.0f) * w10 + fmaxf(h1[2], 0.0f) * w12);
            float s1 =
                (fmaxf(h0[1], 0.0f) * w00 + fmaxf(h0[3], 0.0f) * w02) +
                (fmaxf(h1[1], 0.0f) * w10 + fmaxf(h1[3], 0.0f) * w12);
            float s4 =
                (fmaxf(h0[4], 0.0f) * w00 + fmaxf(h0[6], 0.0f) * w02) +
                (fmaxf(h1[4], 0.0f) * w10 + fmaxf(h1[6], 0.0f) * w12);
            float s5 =
                (fmaxf(h0[5], 0.0f) * w00 + fmaxf(h0[7], 0.0f) * w02) +
                (fmaxf(h1[5], 0.0f) * w10 + fmaxf(h1[7], 0.0f) * w12);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
            s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
            s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
            if ((lane & 17) == 0) {
              s_wscores[wm][j0 + co + 0] = s0;
              s_wscores[wm][j0 + co + 1] = s1;
              s_wscores[wm][j0 + co + 4] = s4;
              s_wscores[wm][j0 + co + 5] = s5;
            }
          };
          reduce_store(0, c00, c10);
          reduce_store(32, c01, c11);
        }
        if (hn) {
          idx_mode_b_dq_store_qtr32(tid, s_ks[0], raw[0], sc[0]);
          if (nhi) idx_mode_b_dq_store_qtr32(tid + 256, s_ks[0], raw[1], sc[1]);
        }
        __syncthreads();

        const int bi_l = tid >> 3;
        const int o8 = tid & 7;
        const bool bok = (bi_l < cb_n);
        const int32_t bl = bok ? (o0 + bi_l) : 0;
        const int32_t oc0 = bok ? (s_own_bi[bl] << 3) : 0;
        const bool ok = bok && ((s_own_cb[bl] << 3) + o8 < vis);
        const uint16_t bits = __half_as_ushort(
            ok ? __float2half_rn(s_wscores[0][tid] + s_wscores[1][tid])
               : neg_inf);
        const unsigned hi_b = __shfl_down_sync(0xFFFFFFFFu, bits, 1);
        const unsigned w0u = static_cast<unsigned>(bits) | (hi_b << 16);
        const unsigned w1u = __shfl_down_sync(0xFFFFFFFFu, w0u, 2);
        const unsigned w2u = __shfl_down_sync(0xFFFFFFFFu, w0u, 4);
        const unsigned w3u = __shfl_down_sync(0xFFFFFFFFu, w0u, 6);
        if (bok && o8 == 0 && oc0 + 8 <= score_stride) {
          idx_pf16_stcs_u4(reinterpret_cast<uint4*>(out_row + oc0),
                           make_uint4(w0u, w1u, w2u, w3u));
        }
      }
      __syncthreads();
      n_owned = 0;
    }
  }
}

static inline void carve_mla_index_mode_b_pf_h32() {
  (void)cudaFuncSetAttribute(mla_index_score_int8_mode_b_pf_h32_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
}

// ============================================================================
// 2. 4-Token Shared-Union Prefill Mode-B H=32 Scorer (512t, 1 CTA/SM, 96.9 KiB)
//    - Compact uint16 uniq_cb/pb -> kMaxUniq = 2560 (zero 2-pass overflow on
//      skewed DCP ranks up to 2560 unique blocks/4 tokens for kv <= 512K!).
//    - Fast Phase A: zero 32 KiB ht_slot clear, warp-aggregated n_uniq,
//      register total_owned, streaming LDG.CS on cand_blocks & q_idx.
//    - Popcount-ordered bucket sort (p4 -> p3 -> p2 -> p1) + parallel lane
//      warp-work check + 0.90 union cutoff (eliminates 0.625 cliff!).
//    - Accumulator-interleaved unrolled 4x2 Union HMMA + 2x2 Fallback (32-bit
//      fb_{cb,pb,slot} handles arbitrary kv > 512K and duplicate cand_blocks).
// ============================================================================
struct alignas(16) ModeBPf4Smem {
  static constexpr int kH = 32;
  static constexpr int kD = 128;
  static constexpr int kMaxUniq = 2560;
  static constexpr int kHtSize = 4096;

  // Overlaid 96,256 B body:
  union alignas(16) {
    struct alignas(16) {
      alignas(16) uint16_t uniq_cb[kMaxUniq];          //  5,120 B
      alignas(16) uint16_t uniq_pb[kMaxUniq];          //  5,120 B
      alignas(16) int16_t uniq_slot0[kMaxUniq];        //  5,120 B
      alignas(16) int16_t uniq_slot123[3][kMaxUniq];   // 15,360 B -> 30,720 B
      union alignas(16) {
        struct alignas(16) {
          alignas(16) int32_t ht_cb[kHtSize];          // 16,384 B
          alignas(16) int16_t ht_slot[4][kHtSize];     // 32,768 B
          alignas(16) uint32_t ht_seen[kHtSize / 2];   //  8,192 B
          alignas(16) uint16_t ht_used_slot[kMaxUniq]; //  5,120 B
        } dedup;                                       // 62,464 B
        struct alignas(16) {
          alignas(16) uint4 q[4][kH * 16];             // 32,768 B
          alignas(16) uint4 ks[2][256 * 4];            // 32,768 B
        } qk;                                          // 65,536 B
      } phase;
    } shared_path;                                     // 96,256 B

    struct alignas(16) {
      alignas(16) uint4 q0[kH * 16];                   //  8,192 B
      alignas(16) uint4 ks_db[2][512 * 4];             // 65,536 B
      alignas(16) float wscores[2][512];               //  4,096 B
      alignas(16) int32_t own_cb[1024];                //  4,096 B
      alignas(16) int32_t own_pb[1024];                //  4,096 B
      alignas(16) int32_t own_slot[1024];              //  4,096 B
    } fb;                                              // 90,112 B
  } u;

  alignas(16) float w[4][kH];  // 512 B
  int32_t warp_cnt[16];        //  64 B
  int32_t vis[4];              //  16 B
  int32_t max_vis;             //   4 B
  int32_t n_uniq;              //   4 B
  int32_t total_owned;         //   4 B
  int32_t err_flags;           //   4 B
  int32_t p_shift;             //   4 B
  int32_t cur_tok0;            //   4 B
  int32_t cur_nt;              //   4 B
  int32_t cur_seq0;            //   4 B
  int32_t cur_can_union;       //   4 B
  int32_t cur_pass_state;      //   4 B
  int32_t fb_n_owned;          //   4 B
};

static constexpr size_t kModeBPf4SmemBytes = sizeof(ModeBPf4Smem);
static_assert(kModeBPf4SmemBytes <= 98304u,
              "ModeBPf4Smem must fit in 96 KiB SM70 dynamic SMEM");

// Map 4-bit token membership mask m in 1..15 to popcount-descending bucket
// 0..14: p4(0) -> p3(1..4) -> p2(5..10) -> p1(11..14).
__device__ __forceinline__ uint32_t idx_mode_b_mask_to_bkt(uint32_t m) {
  return static_cast<uint32_t>(
      (0x0125367B489CADEFull >> ((m & 15u) << 2)) & 15ull);
}

__global__ __launch_bounds__(512, 1) void mla_index_score_int8_mode_b_pf4_h32_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ cand_blocks, __half* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size_comp, int32_t max_blocks_per_seq,
    int32_t ratio, int32_t score_stride, int32_t num_cand_blocks,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, int32_t q_layout) {
  constexpr int kH = ModeBPf4Smem::kH;
  constexpr int kD = ModeBPf4Smem::kD;
  constexpr int kHtSize = ModeBPf4Smem::kHtSize;
  constexpr int kMaxUniq = ModeBPf4Smem::kMaxUniq;
  constexpr int kMaxProbe = 64;
  constexpr int32_t kErrCap = 1;
  constexpr int32_t kErrProbe = 2;
  constexpr int32_t kErrDup = 4;

  extern __shared__ uint4 s_mode_b_pf4_raw[];
  ModeBPf4Smem& sm = *reinterpret_cast<ModeBPf4Smem*>(s_mode_b_pf4_raw);

  if (threadIdx.x == 0) {
    const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
    sm.p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
    sm.cur_tok0 = static_cast<int32_t>(blockIdx.y) * 4;
  }
  __syncthreads();

  auto load_q_w_group = [&](uint4* q_dst_base, int32_t base_tok,
                            int32_t count) {
    int tid = 0;
    int32_t ql_loc = q_layout;
    int32_t ds_loc = dcp_size;
    int32_t nr_loc = num_rows;
    asm volatile("mov.u32 %0, %%tid.x;"
                 : "=r"(tid), "+r"(ql_loc), "+r"(ds_loc), "+r"(nr_loc));
    const bool is_ag = (ql_loc != 0 && ds_loc > 1);
    const bool is_packed_qw = (ql_loc == 2 && ds_loc > 1);
    const int lh_shift = is_ag ? (5 - dcp_shift) : 5;
    const int32_t local_h = 1 << lh_shift;
    const int lh_mask = local_h - 1;
    const int64_t q_tok_stride = static_cast<int64_t>(local_h) * kD;
    const int64_t q_rank_stride_h = static_cast<int64_t>(nr_loc) * local_h *
                                    (is_packed_qw ? (kD + 2) : kD);
    const int qh = tid >> 4;
    const int qk16 = tid & 15;
    const int q_rg = is_ag ? (qh >> lh_shift) : 0;
    const int q_lh = is_ag ? (qh & lh_mask) : qh;
    const int q_dst_col = qk16 ^ (qh & 7);
    const __half* ql = q_idx_fp16 +
                       static_cast<int64_t>(q_rg) * q_rank_stride_h +
                       static_cast<int64_t>(base_tok) * q_tok_stride +
                       static_cast<int64_t>(q_lh) * kD + (qk16 << 3);
    for (int t = 0; t < count; ++t) {
      q_dst_base[t * (kH * 16) + qh * 16 + q_dst_col] = idx_mode_b_ldcs_u4(
          reinterpret_cast<const uint4*>(
              ql + static_cast<int64_t>(t) * q_tok_stride));
    }
    if (tid < kH) {
      const float* wl = nullptr;
      if (is_ag) {
        const int64_t w_rank_stride_f = static_cast<int64_t>(nr_loc) * local_h *
                                        (is_packed_qw ? (kD / 2 + 1) : 1);
        const int64_t w_in_rank_off_f =
            is_packed_qw ? (static_cast<int64_t>(nr_loc) * local_h * (kD / 2))
                         : 0;
        wl = q_weights_fp32 +
             static_cast<int64_t>(tid >> lh_shift) * w_rank_stride_f +
             w_in_rank_off_f + static_cast<int64_t>(base_tok) * local_h +
             (tid & lh_mask);
      } else {
        wl = q_weights_fp32 + static_cast<int64_t>(base_tok) * kH + tid;
      }
      for (int t = 0; t < count; ++t) {
        sm.w[t][tid] = __ldg(
            wl + static_cast<int64_t>(t) * static_cast<int64_t>(local_h));
      }
    }
  };

  while (sm.cur_tok0 < num_rows) {
    {
      const int32_t tok0 = sm.cur_tok0;
      const int32_t nt = min(4, num_rows - tok0);
      const int32_t seq0 = __ldg(token_to_seq + tok0);
      bool can_union = (nt >= 2 && seq0 >= 0);
      const int tid = static_cast<int>(threadIdx.x);
      int32_t max_vis_u = 0;
      int32_t my_vis_u = 0;
      if (can_union) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t < nt) {
            const int32_t st = __ldg(token_to_seq + tok0 + t);
            const int32_t pt = __ldg(positions + tok0 + t);
            const int32_t vt = (st >= 0 && pt >= 0) ? ((pt + 1) / ratio) : 0;
            if (st != seq0 || vt <= 0) can_union = false;
            if (vt > max_vis_u) max_vis_u = vt;
            if (tid == t) my_vis_u = vt;
          }
        }
      }
      if (can_union) {
        if (tid < 4) sm.vis[tid] = my_vis_u;
        if (tid == 0) sm.max_vis = max_vis_u;
      }
      if (tid == 0) {
        sm.cur_nt = nt;
        sm.cur_seq0 = seq0;
        sm.cur_can_union = can_union ? 1 : 0;
        sm.cur_pass_state = 0;
      }
    }
    __syncthreads();

    while (sm.cur_pass_state < 3) {
      // ======================================================================
      // Phase A: SMEM 4096-slot Dedup + STG.CS neg_inf (Zero ht_slot Clear,
      // Warp-Aggregated n_uniq, Register total_owned).
      // ======================================================================
      if (sm.cur_pass_state != 0 || sm.cur_can_union != 0) {
        const int32_t ps_a = sm.cur_pass_state;
        const int32_t half_a = num_cand_blocks >> 1;
        const int32_t w_beg = (ps_a == 2) ? half_a : 0;
        const int32_t w_end = (ps_a == 1) ? half_a : num_cand_blocks;
        const bool write_neg = (ps_a == 0);

        const int tid = static_cast<int>(threadIdx.x);
        const int wid = tid >> 5;
        const int lane = tid & 31;
        auto& sp = sm.u.shared_path;
        auto& dedup = sp.phase.dedup;

        // Clear ONLY ht_cb (16 KiB) + ht_seen (8 KiB); ht_slot is mask-gated!
        const int4 neg1_4 = make_int4(-1, -1, -1, -1);
        int4* const ht_cb4 = reinterpret_cast<int4*>(dedup.ht_cb);
#pragma unroll
        for (int i = 0; i < 2; ++i) ht_cb4[tid + i * 512] = neg1_4;
        reinterpret_cast<uint4*>(dedup.ht_seen)[tid] =
            make_uint4(0u, 0u, 0u, 0u);
        if (tid == 0) {
          sm.n_uniq = 0;
          sm.total_owned = 0;
          sm.err_flags = 0;
        }
        __syncthreads();

        const int32_t p_shift_a = sm.p_shift;
        const int32_t tok0_a = sm.cur_tok0;
        const int32_t nt_a = sm.cur_nt;
        const int32_t* const seq_bt =
            block_table + static_cast<int64_t>(sm.cur_seq0) * max_blocks_per_seq;
        const int32_t w_round = ((w_end - w_beg) + 511) & ~511;
        int32_t loc_owned = 0;

        for (int t = 0; t < nt_a; ++t) {
          const int32_t tok = tok0_a + t;
          const int32_t vis_t = sm.vis[t];
          const int32_t* const row_cand =
              cand_blocks + static_cast<int64_t>(tok) * num_cand_blocks;
          __half* const out_row =
              out_scores + static_cast<int64_t>(tok) * score_stride;

          for (int32_t off = tid; off < w_round; off += 512) {
            const int32_t bi = w_beg + off;
            int32_t cb = -1, pb = -1;
            if (bi < w_end && (bi << 3) + 8 <= score_stride) {
              cb = idx_mode_b_ldcs_i32(row_cand + bi);
              if (cb >= 0 && (cb << 3) < vis_t) {
                const int32_t lb = (p_shift_a >= 0)
                                       ? ((cb << 3) >> p_shift_a)
                                       : ((cb << 3) / page_size_comp);
                if (lb >= 0 && lb < max_blocks_per_seq) {
                  pb = idx_dcp_filter_block(__ldg(seq_bt + lb), dcp_mask,
                                            dcp_shift, dcp_rank,
                                            virtual_dummy_block,
                                            phys_dummy_block);
                }
              }
            }
            const bool take = (pb >= 0);
            if (write_neg && bi < w_end && !take) {
              const int32_t c0 = bi << 3;
              if (c0 + 8 <= score_stride) {
                idx_pf16_stcs_u4(
                    reinterpret_cast<uint4*>(out_row + c0),
                    make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u,
                               0xFC00FC00u));
              }
            }
            if (take) loc_owned++;

            bool is_new = false;
            uint16_t new_h = 0u;
            if (take) {
              if (cb > 65535 || pb > 65535) {
                atomicOr(&sm.err_flags, kErrCap);
              } else {
                uint32_t h = ((static_cast<uint32_t>(cb) * 2654435761u) >> 20) &
                             static_cast<uint32_t>(kHtSize - 1);
                bool placed = false;
                for (int probe = 0; probe < kMaxProbe; ++probe) {
                  const int32_t cur =
                      *reinterpret_cast<volatile int32_t*>(&dedup.ht_cb[h]);
                  if (cur == cb) {
                    placed = true;
                    break;
                  }
                  if (cur == -1) {
                    const int32_t prev = atomicCAS(&dedup.ht_cb[h], -1, cb);
                    if (prev == -1) {
                      is_new = true;
                      new_h = static_cast<uint16_t>(h);
                      placed = true;
                      break;
                    }
                    if (prev == cb) {
                      placed = true;
                      break;
                    }
                  }
                  h = (h + 1u) & static_cast<uint32_t>(kHtSize - 1);
                }
                if (placed) {
                  const uint32_t bit =
                      1u << (((h & 1u) << 2) + static_cast<uint32_t>(t));
                  const uint32_t prev_m = atomicOr(&dedup.ht_seen[h >> 1], bit);
                  if ((prev_m & bit) != 0u) {
                    atomicOr(&sm.err_flags, kErrDup);
                  } else {
                    dedup.ht_slot[t][h] = static_cast<int16_t>(bi);
                  }
                } else {
                  atomicOr(&sm.err_flags, kErrProbe);
                }
              }
            }
            // Warp-aggregated n_uniq allocation (32x fewer SMEM atomics!).
            const uint32_t nm = __ballot_sync(0xFFFFFFFFu, is_new);
            if (nm != 0u) {
              const int ldr = __ffs(nm) - 1;
              int32_t base_uid = 0;
              if (lane == ldr) base_uid = atomicAdd(&sm.n_uniq, __popc(nm));
              base_uid = __shfl_sync(0xFFFFFFFFu, base_uid, ldr);
              if (is_new) {
                const int32_t uid =
                    base_uid + __popc(nm & ((1u << lane) - 1u));
                if (uid < kMaxUniq) {
                  sp.uniq_cb[uid] = static_cast<uint16_t>(cb);
                  sp.uniq_pb[uid] = static_cast<uint16_t>(pb);
                  dedup.ht_used_slot[uid] = new_h;
                } else {
                  atomicOr(&sm.err_flags, kErrCap);
                }
              }
            }
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          loc_owned += __shfl_xor_sync(0xFFFFFFFFu, loc_owned, off);
        }
        if (lane == 0 && loc_owned > 0) atomicAdd(&sm.total_owned, loc_owned);
        __syncthreads();

        const int32_t err = sm.err_flags;
        const int32_t n_u = sm.n_uniq;
        const int32_t tot_o = sm.total_owned;
        // Phase A is already paid; Union 4x2 beats Fallback re-scan up to ~0.90!
        const bool high_overlap =
            (n_u == 0) || (nt_a >= 2 && n_u < 64) ||
            (nt_a >= 2 && n_u * 10 <= tot_o * 9);

        if (err == 0 && high_overlap) {
          // ==================================================================
          // Phase B (Union Mode): Popcount-Ordered Bucket Sort + 32-Blk 4x2!
          // ==================================================================
          if (n_u > 0) {
            {
              // Repurpose dead ht_cb (16 KiB) for uint16 tmp_cb/pb + bkt_cnt!
              uint16_t* const tmp_cb = reinterpret_cast<uint16_t*>(dedup.ht_cb);
              uint16_t* const tmp_pb = tmp_cb + kMaxUniq;
              uint32_t* const bkt_cnt =
                  reinterpret_cast<uint32_t*>(dedup.ht_cb) + 2560;
              if (tid < 16) bkt_cnt[tid] = 0u;
              __syncthreads();
              const int32_t n_u_round = (n_u + 511) & ~511;
              for (int32_t u = tid; u < n_u_round; u += 512) {
                uint32_t bkt = 16u;
                if (u < n_u) {
                  const uint16_t h = dedup.ht_used_slot[u];
                  const uint32_t m =
                      (dedup.ht_seen[h >> 1] >> ((h & 1u) << 2)) & 15u;
                  bkt = idx_mode_b_mask_to_bkt(m);
                  tmp_cb[u] = sp.uniq_cb[u];
                  tmp_pb[u] = sp.uniq_pb[u];
                }
                const uint32_t peers = __match_any_sync(0xFFFFFFFFu, bkt);
                if (bkt < 16u && lane == (__ffs(peers) - 1)) {
                  atomicAdd(&bkt_cnt[bkt],
                            static_cast<uint32_t>(__popc(peers)));
                }
              }
              __syncthreads();
              if (wid == 0) {
                const uint32_t c = (lane < 16) ? bkt_cnt[lane] : 0u;
                uint32_t inc = c;
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                  const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                  if (lane >= off) inc += v;
                }
                if (lane < 16) bkt_cnt[lane] = inc - c;
              }
              __syncthreads();
              for (int32_t u = tid; u < n_u_round; u += 512) {
                uint32_t bkt = 16u;
                uint32_t m = 0u;
                uint16_t h = 0u;
                if (u < n_u) {
                  h = dedup.ht_used_slot[u];
                  m = (dedup.ht_seen[h >> 1] >> ((h & 1u) << 2)) & 15u;
                  bkt = idx_mode_b_mask_to_bkt(m);
                }
                const uint32_t peers = __match_any_sync(0xFFFFFFFFu, bkt);
                const int leader = __ffs(peers) - 1;
                uint32_t base = 0u;
                if (bkt < 16u && lane == leader) {
                  base = atomicAdd(&bkt_cnt[bkt],
                                   static_cast<uint32_t>(__popc(peers)));
                }
                base = __shfl_sync(0xFFFFFFFFu, base, leader);
                if (bkt < 16u) {
                  const uint32_t dst =
                      base +
                      static_cast<uint32_t>(__popc(peers & ((1u << lane) - 1u)));
                  sp.uniq_cb[dst] = tmp_cb[u];
                  sp.uniq_pb[dst] = tmp_pb[u];
                  sp.uniq_slot0[dst] =
                      (m & 1u) ? dedup.ht_slot[0][h] : static_cast<int16_t>(-1);
                  sp.uniq_slot123[0][dst] =
                      (m & 2u) ? dedup.ht_slot[1][h] : static_cast<int16_t>(-1);
                  sp.uniq_slot123[1][dst] =
                      (m & 4u) ? dedup.ht_slot[2][h] : static_cast<int16_t>(-1);
                  sp.uniq_slot123[2][dst] =
                      (m & 8u) ? dedup.ht_slot[3][h] : static_cast<int16_t>(-1);
                }
              }
              __syncthreads();
            }

            auto& qk = sp.phase.qk;
            load_q_w_group(&qk.q[0][0], sm.cur_tok0, sm.cur_nt);

            int b_tid = 0;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(b_tid));
            const int r = (b_tid & 3) + ((b_tid & 16) ? 4 : 0);
            const int b_row = (((b_tid >> 5) & 3) << 6) +
                              (((b_tid >> 2) & 3) << 3) + r;
            const int b_swz = ((b_row >> 1) & 1) | ((b_row & 8) >> 2);
            const uint4* const q_p = qk.q[b_tid >> 7] + r * 16;
            const uint4* const ks_p0 = qk.ks[0] + (b_row << 2);

            auto resolve_ridx_u256 = [&](int32_t tile_o0,
                                         int32_t tile_n_keys) -> int32_t {
              const int j = b_tid >> 1;
              if (j < tile_n_keys) {
                const int32_t bi_loc = tile_o0 + (j >> 3);
                const int32_t gcol =
                    (static_cast<int32_t>(sp.uniq_cb[bi_loc]) << 3) + (j & 7);
                if (gcol < sm.max_vis) {
                  const int32_t rib = (sm.p_shift >= 0)
                                          ? (gcol & (page_size_comp - 1))
                                          : (gcol % page_size_comp);
                  return static_cast<int32_t>(sp.uniq_pb[bi_loc]) *
                             page_size_comp +
                         rib;
                }
              }
              return -1;
            };

            auto load_k_u256 = [&](int32_t ridx, int qtr, bool load_sc,
                                   uint4& raw_out, float& sc_out) {
              if (ridx >= 0) {
                const int64_t r64 = static_cast<int64_t>(ridx);
                raw_out = __ldg(reinterpret_cast<const uint4*>(
                    k_idx_cache_i8 + (r64 << 7) + (qtr << 5) +
                    ((b_tid & 1) << 4)));
                if (load_sc) {
                  sc_out = __ldg(k_idx_scales_fp32 + (r64 << 1) + (qtr >> 1));
                }
              } else {
                raw_out = make_uint4(0u, 0u, 0u, 0u);
                if (load_sc) sc_out = 0.0f;
              }
            };

            uint4 raw_k;
            float sc_k = 0.0f;
            int32_t cur_ridx = resolve_ridx_u256(0, min(32, sm.n_uniq) << 3);
            load_k_u256(cur_ridx, 0, true, raw_k, sc_k);
            idx_mode_b_dq_store_qtr32(b_tid, qk.ks[0], raw_k, sc_k);
            __syncthreads();

            for (int32_t o0 = 0; o0 < sm.n_uniq; o0 += 32) {
              // Parallel 1-cycle lane check for warp activity across 8 blocks!
              bool warp_has_work = false;
              {
                const int wt_c = b_tid >> 7;
                const int b_ln = b_tid & 31;
                bool ok_b = false;
                if (wt_c < sm.cur_nt && b_ln < 8) {
                  const int32_t u = o0 + (((b_tid >> 5) & 3) << 3) + b_ln;
                  if (u < sm.n_uniq) {
                    const int16_t* const my_slot =
                        (wt_c == 0) ? sp.uniq_slot0
                                    : sp.uniq_slot123[wt_c - 1];
                    ok_b = (my_slot[u] >= 0);
                  }
                }
                warp_has_work = (__any_sync(0xFFFFFFFFu, ok_b) != 0);
              }

              float c00[8] = {}, c01[8] = {};
              float c10[8] = {}, c11[8] = {};
              float c20[8] = {}, c21[8] = {};
              float c30[8] = {}, c31[8] = {};
#pragma unroll 1
              for (int qtr = 0; qtr < 3; ++qtr) {
                const int nxt_qtr = qtr + 1;
                load_k_u256(cur_ridx, nxt_qtr, (nxt_qtr == 2), raw_k, sc_k);
                if (warp_has_work) {
                  idx_mode_b_hmma_qtr32_4x2(q_p, ks_p0 + ((qtr & 1) << 10),
                                            b_swz, r, qtr << 2, c00, c01, c10,
                                            c11, c20, c21, c30, c31);
                }
                idx_mode_b_dq_store_qtr32(b_tid, qk.ks[nxt_qtr & 1], raw_k,
                                          sc_k);
                __syncthreads();
              }

              if (o0 + 32 < sm.n_uniq) {
                cur_ridx = resolve_ridx_u256(
                    o0 + 32, min(32, sm.n_uniq - (o0 + 32)) << 3);
                load_k_u256(cur_ridx, 0, true, raw_k, sc_k);
              }

              if (warp_has_work) {
                idx_mode_b_hmma_qtr32_4x2(q_p, ks_p0 + 1024, b_swz, r, 12, c00,
                                          c01, c10, c11, c20, c21, c30, c31);
                const int b_lane = b_tid & 31;
                const int wt = b_tid >> 7;
                const int wn = (b_tid >> 5) & 3;
                const int32_t cnt_blk = min(32, sm.n_uniq - o0);
                auto emit_union_4blk = [&](int blk_off, const float h0[8],
                                           const float h1[8], const float h2[8],
                                           const float h3[8]) {
                  const int row_a = (b_lane & 1) + ((b_lane & 16) ? 4 : 0);
                  float g0_0, g0_1, g0_4, g0_5;
                  {
                    const float w00 = sm.w[wt][row_a];
                    const float w02 = sm.w[wt][row_a + 2];
                    const float w10 = sm.w[wt][8 + row_a];
                    const float w12 = sm.w[wt][8 + row_a + 2];
                    g0_0 = (fmaxf(h0[0], 0.0f) * w00 +
                            fmaxf(h0[2], 0.0f) * w02) +
                           (fmaxf(h1[0], 0.0f) * w10 +
                            fmaxf(h1[2], 0.0f) * w12);
                    g0_1 = (fmaxf(h0[1], 0.0f) * w00 +
                            fmaxf(h0[3], 0.0f) * w02) +
                           (fmaxf(h1[1], 0.0f) * w10 +
                            fmaxf(h1[3], 0.0f) * w12);
                    g0_4 = (fmaxf(h0[4], 0.0f) * w00 +
                            fmaxf(h0[6], 0.0f) * w02) +
                           (fmaxf(h1[4], 0.0f) * w10 +
                            fmaxf(h1[6], 0.0f) * w12);
                    g0_5 = (fmaxf(h0[5], 0.0f) * w00 +
                            fmaxf(h0[7], 0.0f) * w02) +
                           (fmaxf(h1[5], 0.0f) * w10 +
                            fmaxf(h1[7], 0.0f) * w12);
                    g0_0 += __shfl_xor_sync(0xFFFFFFFFu, g0_0, 1);
                    g0_1 += __shfl_xor_sync(0xFFFFFFFFu, g0_1, 1);
                    g0_4 += __shfl_xor_sync(0xFFFFFFFFu, g0_4, 1);
                    g0_5 += __shfl_xor_sync(0xFFFFFFFFu, g0_5, 1);
                    g0_0 += __shfl_xor_sync(0xFFFFFFFFu, g0_0, 16);
                    g0_1 += __shfl_xor_sync(0xFFFFFFFFu, g0_1, 16);
                    g0_4 += __shfl_xor_sync(0xFFFFFFFFu, g0_4, 16);
                    g0_5 += __shfl_xor_sync(0xFFFFFFFFu, g0_5, 16);
                  }
                  float g1_0, g1_1, g1_4, g1_5;
                  {
                    const float w20 = sm.w[wt][16 + row_a];
                    const float w22 = sm.w[wt][16 + row_a + 2];
                    const float w30 = sm.w[wt][24 + row_a];
                    const float w32 = sm.w[wt][24 + row_a + 2];
                    g1_0 = (fmaxf(h2[0], 0.0f) * w20 +
                            fmaxf(h2[2], 0.0f) * w22) +
                           (fmaxf(h3[0], 0.0f) * w30 +
                            fmaxf(h3[2], 0.0f) * w32);
                    g1_1 = (fmaxf(h2[1], 0.0f) * w20 +
                            fmaxf(h2[3], 0.0f) * w22) +
                           (fmaxf(h3[1], 0.0f) * w30 +
                            fmaxf(h3[3], 0.0f) * w32);
                    g1_4 = (fmaxf(h2[4], 0.0f) * w20 +
                            fmaxf(h2[6], 0.0f) * w22) +
                           (fmaxf(h3[4], 0.0f) * w30 +
                            fmaxf(h3[6], 0.0f) * w32);
                    g1_5 = (fmaxf(h2[5], 0.0f) * w20 +
                            fmaxf(h2[7], 0.0f) * w22) +
                           (fmaxf(h3[5], 0.0f) * w30 +
                            fmaxf(h3[7], 0.0f) * w32);
                    g1_0 += __shfl_xor_sync(0xFFFFFFFFu, g1_0, 1);
                    g1_1 += __shfl_xor_sync(0xFFFFFFFFu, g1_1, 1);
                    g1_4 += __shfl_xor_sync(0xFFFFFFFFu, g1_4, 1);
                    g1_5 += __shfl_xor_sync(0xFFFFFFFFu, g1_5, 1);
                    g1_0 += __shfl_xor_sync(0xFFFFFFFFu, g1_0, 16);
                    g1_1 += __shfl_xor_sync(0xFFFFFFFFu, g1_1, 16);
                    g1_4 += __shfl_xor_sync(0xFFFFFFFFu, g1_4, 16);
                    g1_5 += __shfl_xor_sync(0xFFFFFFFFu, g1_5, 16);
                  }
                  const int blk_i = (wn << 3) + blk_off + ((b_lane >> 2) & 3);
                  const bool blk_ok = (blk_i < cnt_blk);
                  const int32_t u_idx = blk_ok ? (o0 + blk_i) : 0;
                  const int32_t my_vis = sm.vis[wt];
                  const __half neg_h = idx_neg_inf_half();
                  const int32_t gcol_base =
                      blk_ok ? ((static_cast<int32_t>(sp.uniq_cb[u_idx]) << 3) +
                                (b_lane & 2))
                             : 0;
                  const uint32_t hu0 = __half_as_ushort(
                      (blk_ok && (gcol_base + 0 < my_vis))
                          ? __float2half_rn(g0_0 + g1_0)
                          : neg_h);
                  const uint32_t hu1 = __half_as_ushort(
                      (blk_ok && (gcol_base + 1 < my_vis))
                          ? __float2half_rn(g0_1 + g1_1)
                          : neg_h);
                  const uint32_t hu4 = __half_as_ushort(
                      (blk_ok && (gcol_base + 4 < my_vis))
                          ? __float2half_rn(g0_4 + g1_4)
                          : neg_h);
                  const uint32_t hu5 = __half_as_ushort(
                      (blk_ok && (gcol_base + 5 < my_vis))
                          ? __float2half_rn(g0_5 + g1_5)
                          : neg_h);
                  const uint32_t w_lo = hu0 | (hu1 << 16);
                  const uint32_t w_hi = hu4 | (hu5 << 16);
                  const uint32_t w_23 = __shfl_xor_sync(0xFFFFFFFFu, w_lo, 2);
                  const uint32_t w_67 = __shfl_xor_sync(0xFFFFFFFFu, w_hi, 2);
                  if ((b_lane & 19) == 0 && blk_ok) {
                    const int16_t* const my_slot =
                        (wt == 0) ? sp.uniq_slot0 : sp.uniq_slot123[wt - 1];
                    const int32_t slot = static_cast<int32_t>(my_slot[u_idx]);
                    if (slot >= 0 && (slot << 3) + 8 <= score_stride) {
                      __half* const out_row_wt =
                          out_scores +
                          static_cast<int64_t>(sm.cur_tok0 + wt) * score_stride;
                      idx_pf16_stcs_u4(
                          reinterpret_cast<uint4*>(out_row_wt + (slot << 3)),
                          make_uint4(w_lo, w_23, w_hi, w_67));
                    }
                  }
                };
                emit_union_4blk(0, c00, c10, c20, c30);
                emit_union_4blk(4, c01, c11, c21, c31);
              }

              if (o0 + 32 < sm.n_uniq) {
                idx_mode_b_dq_store_qtr32(b_tid, qk.ks[0], raw_k, sc_k);
                __syncthreads();
              }
            }
          }

          __syncthreads();
          if (threadIdx.x == 0) {
            sm.cur_pass_state = (sm.cur_pass_state == 1) ? 2 : 3;
          }
          __syncthreads();
          continue;
        }

        if (ps_a == 0 && (err & kErrDup) == 0 &&
            (err & (kErrCap | kErrProbe)) != 0 && num_cand_blocks >= 2 &&
            high_overlap) {
          __syncthreads();
          if (threadIdx.x == 0) sm.cur_pass_state = 1;
          __syncthreads();
          continue;
        }
      }

      // ======================================================================
      // Fallback: 512-Thread 64-Block (512-Key) 2x2 HMMA Per-Token Path
      // (32-bit own_{cb,pb,slot}, handles kv > 512K, dups, non-union, or >0.90)
      // ======================================================================
      {
        int f_tid = 0;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(f_tid));
        const int f_wid = f_tid >> 5;
        const int f_lane = f_tid & 31;
        const int fb_wm = f_wid >> 3;
        const int fb_wn = f_wid & 7;
        const int qp = (f_lane >> 2) & 3;
        const int r = (f_lane & 3) + ((f_lane & 16) ? 4 : 0);
        const int b_row = (fb_wn << 6) + (qp << 3) + r;
        const int b_swz = ((b_row >> 1) & 1) | ((b_row & 8) >> 2);
        auto& fb = sm.u.fb;
        const uint4* const q_fb_p0 = fb.q0 + (fb_wm * 16 + r) * 16;
        const uint4* const ks_fb_p0 = fb.ks_db[0] + (b_row << 2);

        for (int32_t t = 0; t < sm.cur_nt; ++t) {
          const int32_t tok = sm.cur_tok0 + t;
          const int32_t seq = __ldg(token_to_seq + tok);
          const int32_t pos = __ldg(positions + tok);
          const int32_t vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
          __half* const out_row =
              out_scores + static_cast<int64_t>(tok) * score_stride;

          if (seq < 0 || vis <= 0) {
            if (sm.cur_pass_state == 0 && sm.cur_can_union == 0) {
              for (int32_t bi = f_tid; bi < num_cand_blocks; bi += 512) {
                const int32_t c0 = bi << 3;
                if (c0 + 8 <= score_stride) {
                  idx_pf16_stcs_u4(
                      reinterpret_cast<uint4*>(out_row + c0),
                      make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u,
                                 0xFC00FC00u));
                }
              }
            }
            continue;
          }

          load_q_w_group(fb.q0, tok, 1);

          const int32_t* const seq_bt =
              block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
          const int32_t* const row_cand =
              cand_blocks + static_cast<int64_t>(tok) * num_cand_blocks;

          auto resolve_ridx_fb512 = [&](int32_t tile_o0, int32_t tile_n_keys,
                                        int32_t ridx_out[2]) {
            const int j_base = f_tid >> 1;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const int j = j_base + (u << 8);
              int32_t ri = -1;
              if (j < tile_n_keys) {
                const int32_t bi_loc = tile_o0 + (j >> 3);
                const int32_t gcol = (fb.own_cb[bi_loc] << 3) + (j & 7);
                if (gcol < vis) {
                  const int32_t rib = (sm.p_shift >= 0)
                                          ? (gcol & (page_size_comp - 1))
                                          : (gcol % page_size_comp);
                  ri = fb.own_pb[bi_loc] * page_size_comp + rib;
                }
              }
              ridx_out[u] = ri;
            }
          };

          auto load_k_fb512 = [&](const int32_t ridx[2], int qtr, bool load_sc,
                                  bool has_hi, uint4 raw_out[2],
                                  float sc_out[2]) {
            const int c_off = (qtr << 5) + ((f_tid & 1) << 4);
            const int sc_hk = qtr >> 1;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const int32_t ri = (u == 0 || has_hi) ? ridx[u] : -1;
              if (ri >= 0) {
                const int64_t r64 = static_cast<int64_t>(ri);
                raw_out[u] = __ldg(reinterpret_cast<const uint4*>(
                    k_idx_cache_i8 + (r64 << 7) + c_off));
                if (load_sc) {
                  sc_out[u] = __ldg(k_idx_scales_fp32 + (r64 << 1) + sc_hk);
                }
              } else {
                raw_out[u] = make_uint4(0u, 0u, 0u, 0u);
                if (load_sc) sc_out[u] = 0.0f;
              }
            }
          };

          const int32_t ps_fb = sm.cur_pass_state;
          const int32_t half_fb = num_cand_blocks >> 1;
          const int32_t w_beg = (ps_fb == 2) ? half_fb : 0;
          const int32_t w_end = (ps_fb == 1) ? half_fb : num_cand_blocks;
          const bool fb_write_neg = (ps_fb == 0 && sm.cur_can_union == 0);
          int32_t n_own = 0;

          for (int32_t cbase = w_beg; cbase < w_end; cbase += 512) {
            const int32_t bi = cbase + f_tid;
            int32_t cb = -1, pb = -1;
            if (bi < w_end && (bi << 3) + 8 <= score_stride) {
              cb = idx_mode_b_ldcs_i32(row_cand + bi);
              if (cb >= 0 && (cb << 3) < vis) {
                const int32_t lb = (sm.p_shift >= 0)
                                       ? ((cb << 3) >> sm.p_shift)
                                       : ((cb << 3) / page_size_comp);
                if (lb >= 0 && lb < max_blocks_per_seq) {
                  pb = idx_dcp_filter_block(__ldg(seq_bt + lb), dcp_mask,
                                            dcp_shift, dcp_rank,
                                            virtual_dummy_block,
                                            phys_dummy_block);
                }
              }
            }
            const bool take = (pb >= 0);
            if (fb_write_neg && bi < w_end && !take) {
              const int32_t c0 = bi << 3;
              if (c0 + 8 <= score_stride) {
                idx_pf16_stcs_u4(
                    reinterpret_cast<uint4*>(out_row + c0),
                    make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u,
                               0xFC00FC00u));
              }
            }
            const uint32_t bal = __ballot_sync(0xFFFFFFFFu, take);
            const int32_t lane_off = __popc(bal & ((1u << f_lane) - 1u));
            if (f_lane == 31) sm.warp_cnt[f_wid] = __popc(bal);
            __syncthreads();
            if (f_wid == 0) {
              const int32_t c = (f_lane < 16) ? sm.warp_cnt[f_lane] : 0;
              int32_t inc = c;
#pragma unroll
              for (int off = 1; off < 16; off <<= 1) {
                const int32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                if (f_lane >= off) inc += v;
              }
              if (f_lane < 16) sm.warp_cnt[f_lane] = n_own + (inc - c);
              if (f_lane == 15) sm.fb_n_owned = n_own + inc;
            }
            __syncthreads();
            n_own = sm.fb_n_owned;
            if (take) {
              const int32_t dst = sm.warp_cnt[f_wid] + lane_off;
              fb.own_cb[dst] = cb;
              fb.own_pb[dst] = pb;
              fb.own_slot[dst] = bi;
            }

            const bool flush_now = (cbase + 512 >= w_end) || (n_own + 512 > 1024);
            if (!flush_now || n_own == 0) continue;
            __syncthreads();

            uint4 raw_k[2];
            float sc_k[2] = {0.0f, 0.0f};
            int32_t cur_ridx[2];
            const int32_t init_blk = min(64, n_own);
            const bool init_hi = (init_blk > 32);
            resolve_ridx_fb512(0, init_blk << 3, cur_ridx);
            load_k_fb512(cur_ridx, 0, true, init_hi, raw_k, sc_k);
            idx_mode_b_dq_store_qtr32(f_tid, fb.ks_db[0], raw_k[0], sc_k[0]);
            if (init_hi) {
              idx_mode_b_dq_store_qtr32(f_tid, fb.ks_db[0] + 1024, raw_k[1],
                                        sc_k[1]);
            }
            __syncthreads();

            for (int32_t o0 = 0; o0 < n_own; o0 += 64) {
              const int32_t cnt_blk = min(64, n_own - o0);
              const bool has_hi = (cnt_blk > 32);
              const bool has_next = (o0 + 64 < n_own);
              const bool active_warp = ((fb_wn << 3) < cnt_blk);

              float c00[8] = {}, c01[8] = {}, c10[8] = {}, c11[8] = {};
#pragma unroll 1
              for (int qtr = 0; qtr < 3; ++qtr) {
                const int nxt_qtr = qtr + 1;
                load_k_fb512(cur_ridx, nxt_qtr, (nxt_qtr == 2), has_hi, raw_k,
                             sc_k);
                if (active_warp) {
                  idx_mode_b_hmma_qtr32_2x2(q_fb_p0,
                                            ks_fb_p0 + ((qtr & 1) << 11), b_swz,
                                            r, qtr << 2, c00, c01, c10, c11);
                }
                uint4* const ks_dst = fb.ks_db[nxt_qtr & 1];
                idx_mode_b_dq_store_qtr32(f_tid, ks_dst, raw_k[0], sc_k[0]);
                if (has_hi) {
                  idx_mode_b_dq_store_qtr32(f_tid, ks_dst + 1024, raw_k[1],
                                            sc_k[1]);
                }
                __syncthreads();
              }

              const int32_t next_blk =
                  has_next ? min(64, n_own - (o0 + 64)) : 0;
              const bool next_hi = (next_blk > 32);
              if (has_next) {
                resolve_ridx_fb512(o0 + 64, next_blk << 3, cur_ridx);
                load_k_fb512(cur_ridx, 0, true, next_hi, raw_k, sc_k);
              }

              if (active_warp) {
                idx_mode_b_hmma_qtr32_2x2(q_fb_p0, ks_fb_p0 + 2048, b_swz, r,
                                          12, c00, c01, c10, c11);
                const int row_a = (f_lane & 1) + ((f_lane & 16) ? 4 : 0);
                const int j0 = (fb_wn << 6) + (qp << 3) + (f_lane & 2);
                const float w00 = sm.w[0][fb_wm * 16 + row_a];
                const float w02 = sm.w[0][fb_wm * 16 + row_a + 2];
                const float w10 = sm.w[0][fb_wm * 16 + 8 + row_a];
                const float w12 = sm.w[0][fb_wm * 16 + 8 + row_a + 2];
                auto reduce_store = [&](int col_off, const float h0[8],
                                        const float h1[8]) {
                  float s0 =
                      (fmaxf(h0[0], 0.0f) * w00 + fmaxf(h0[2], 0.0f) * w02) +
                      (fmaxf(h1[0], 0.0f) * w10 + fmaxf(h1[2], 0.0f) * w12);
                  float s1 =
                      (fmaxf(h0[1], 0.0f) * w00 + fmaxf(h0[3], 0.0f) * w02) +
                      (fmaxf(h1[1], 0.0f) * w10 + fmaxf(h1[3], 0.0f) * w12);
                  float s4 =
                      (fmaxf(h0[4], 0.0f) * w00 + fmaxf(h0[6], 0.0f) * w02) +
                      (fmaxf(h1[4], 0.0f) * w10 + fmaxf(h1[6], 0.0f) * w12);
                  float s5 =
                      (fmaxf(h0[5], 0.0f) * w00 + fmaxf(h0[7], 0.0f) * w02) +
                      (fmaxf(h1[5], 0.0f) * w10 + fmaxf(h1[7], 0.0f) * w12);
                  s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
                  s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
                  s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
                  s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
                  s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
                  s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
                  s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
                  s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
                  if ((f_lane & 17) == 0) {
                    fb.wscores[fb_wm][j0 + col_off + 0] = s0;
                    fb.wscores[fb_wm][j0 + col_off + 1] = s1;
                    fb.wscores[fb_wm][j0 + col_off + 4] = s4;
                    fb.wscores[fb_wm][j0 + col_off + 5] = s5;
                  }
                };
                reduce_store(0, c00, c10);
                reduce_store(32, c01, c11);
              }
              if (has_next) {
                idx_mode_b_dq_store_qtr32(f_tid, fb.ks_db[0], raw_k[0],
                                          sc_k[0]);
                if (next_hi) {
                  idx_mode_b_dq_store_qtr32(f_tid, fb.ks_db[0] + 1024, raw_k[1],
                                            sc_k[1]);
                }
              }
              __syncthreads();

              const int blk_i = f_tid >> 3;
              const int off8 = f_tid & 7;
              const bool blk_ok = (blk_i < cnt_blk);
              const int32_t bi_loc = blk_ok ? (o0 + blk_i) : 0;
              const int32_t out_c0 = blk_ok ? (fb.own_slot[bi_loc] << 3) : 0;
              const int32_t gcol =
                  blk_ok ? ((fb.own_cb[bi_loc] << 3) + off8) : -1;
              const bool ok = blk_ok && (gcol < vis);
              const float tot =
                  ok ? (fb.wscores[0][f_tid] + fb.wscores[1][f_tid]) : 0.0f;
              const uint16_t bits =
                  __half_as_ushort(ok ? __float2half_rn(tot)
                                      : idx_neg_inf_half());
              const unsigned hi_b = __shfl_down_sync(0xFFFFFFFFu, bits, 1);
              const unsigned w0u = static_cast<unsigned>(bits) | (hi_b << 16);
              const unsigned w1u = __shfl_down_sync(0xFFFFFFFFu, w0u, 2);
              const unsigned w2u = __shfl_down_sync(0xFFFFFFFFu, w0u, 4);
              const unsigned w3u = __shfl_down_sync(0xFFFFFFFFu, w0u, 6);
              if (blk_ok && off8 == 0 && (out_c0 + 8 <= score_stride)) {
                idx_pf16_stcs_u4(reinterpret_cast<uint4*>(out_row + out_c0),
                                 make_uint4(w0u, w1u, w2u, w3u));
              }
            }
            __syncthreads();
            n_own = 0;
          }
          __syncthreads();
        }
        if (threadIdx.x == 0) {
          sm.cur_pass_state = (sm.cur_pass_state == 1) ? 2 : 3;
        }
        __syncthreads();
      }
    }

    if (threadIdx.x == 0) sm.cur_tok0 += static_cast<int32_t>(gridDim.y) * 4;
    __syncthreads();
  }
}

static inline bool ensure_mla_index_mode_b_pf4_h32(int device_id) {
  static std::atomic<uint32_t> ok_mask{0u};
  static std::atomic<uint32_t> tried_mask{0u};
  const uint32_t dbit =
      (device_id >= 0 && device_id < 32) ? (1u << device_id) : 0u;
  if (dbit != 0u &&
      (tried_mask.load(std::memory_order_acquire) & dbit) != 0u) {
    return (ok_mask.load(std::memory_order_acquire) & dbit) != 0u;
  }
  cudaError_t err = cudaFuncSetAttribute(
      mla_index_score_int8_mode_b_pf4_h32_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(kModeBPf4SmemBytes));
  if (err != cudaSuccess) (void)cudaGetLastError();
  bool ok = (err == cudaSuccess);
  if (ok) {
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_b_pf4_h32_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
  }
  if (dbit != 0u) {
    if (ok) ok_mask.fetch_or(dbit, std::memory_order_release);
    tried_mask.fetch_or(dbit, std::memory_order_release);
  }
  return ok;
}

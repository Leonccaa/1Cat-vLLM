// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: Volta SM70 HMMA884 paged flash prefill,
// head_dim = 128, FP16 KV, block_size = 16.
//
// The reference prefill kernel is bound by instruction issue rather than the
// tensor pipe. This kernel keeps its layout contract (Q/K/V/output/block table)
// and changes the schedule:
//   * a CTA covers kWarps * 16 query rows; each warp owns two 8-row groups, so
//     every K/V shared-memory fragment feeds two MMAs;
//   * K and V live in separate shared-memory tiles of 32 * kNB keys, and P is
//     streamed through a 32 * kPNB column buffer, which keeps the CTA at
//     92 KB (kWarps = 8, kNB = 3, kPNB = 1) and removes the shared-KV barrier;
//   * the K swizzle offsets are derived from one row (swizzle_c4(r + 16) only
//     flips bit 2), which keeps registers under 255 with no local memory;
//   * tiles that are fully visible and in range take a mask-free softmax path.
// Block-table entries < 0 are zero-filled and masked as in the reference.

#pragma once

#include "paged_attn_common.cuh"

namespace {

template <int kWarps, int kNB, int kPNB, bool kDropKoff>
__global__
__launch_bounds__(kWarps * 32, (kWarps == 4) ? 2 : 1) void flash_v100_paged_prefill_d128_v5_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, float softmax_scale,
    bool is_causal) {
  static_assert(kWarps == 8,
                "swizzle_c4 offset folding assumes kLdRowStep == 16");
  static_assert(kNB % kPNB == 0, "kNB must be divisible by kPNB");

  constexpr int32_t kHD = 128;
  constexpr int32_t kBM = kWarps * 16;
  constexpr int32_t kThreads = kWarps * 32;
  constexpr int32_t kBN = 32 * kNB;
  constexpr int32_t kPBN = 32 * kPNB;
  constexpr int32_t kPS = kPBN + 8;
  constexpr int32_t kQS = kHD + 8;
  constexpr int32_t kGroupRows = kWarps * 8;
  constexpr int32_t kLdRowStep = kThreads / 16;  // 16 for 8 warps
  constexpr int32_t kLdRows = kBN / kLdRowStep;  // 6 for kNB=3

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* s_q = reinterpret_cast<__half*>(smem_raw);
  __half* s_k = s_q + kBM * kQS;
  __half* s_v = s_k + kBN * kHD;
  __half* s_p = s_v + kBN * kHD;
  uint8_t* s_valid_buf = reinterpret_cast<uint8_t*>(s_p + kBM * kPS);
  int32_t* s_any_inv = reinterpret_cast<int32_t*>(s_valid_buf + 2 * kBN);

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile_idx =
      (static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y);
  const int32_t q_tile_base = q_tile_idx * kBM;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  if (q_tile_base >= q_len) return;

  const int32_t kv_len = seq_lens[seq];
  const int32_t q_tile_end = min(q_len, q_tile_base + kBM);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t q_pos_min = prefix_len + q_tile_base;
  const int32_t q_pos_max = prefix_len + (q_tile_end - 1);

  int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  tile_kv_lo = (tile_kv_lo / kBN) * kBN;
  int32_t tile_kv_hi = kv_len;
  if (is_causal) {
    tile_kv_hi = min(kv_len, q_pos_max + 1);
  } else if (sliding_window > 0) {
    tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
  }

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_ratio;

  // ---- Q -> shared memory (padded) ----
  constexpr int32_t kQCols8 = kHD / 8;
  constexpr int32_t kQTotal8 = kBM * kQCols8;
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    if (q_tile_base + r < q_len) {
      const __half* qp =
          q +
          (static_cast<int64_t>(q_start + q_tile_base + r) * num_q_heads +
           q_head) *
              kHD +
          c8 * 8;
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
    *reinterpret_cast<uint2*>(&s_q[r * kQS + (c8 * 2 + 0) * 4]) = u_lo;
    *reinterpret_cast<uint2*>(&s_q[r * kQS + (c8 * 2 + 1) * 4]) = u_hi;
  }

  // ---- per-lane MMA coordinates ----
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row0 = warp * 8 + in_quad;
  const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t r_e0 = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t km = swizzle_c4(k_row, 0);
  int32_t koff[kDropKoff ? 1 : 16];
  if constexpr (!kDropKoff) {
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) koff[i] = (i ^ km) * 4;
  }

  int32_t row_lo[4], row_hi[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t row = r_e0 + (i >> 1) * kGroupRows + (i & 1) * 2;
    const int32_t qi = q_tile_base + row;
    if (qi < q_len) {
      const int32_t qp = prefix_len + qi;
      row_lo[i] = (sliding_window > 0) ? max(0, qp - sliding_window + 1) : 0;
      row_hi[i] = is_causal
                      ? min(kv_len, qp + 1)
                      : ((sliding_window > 0) ? min(kv_len, qp + sliding_window)
                                              : kv_len);
    } else {
      row_lo[i] = 0;
      row_hi[i] = 0;
    }
  }
  int32_t w_lo = max(max(row_lo[0], row_lo[1]), max(row_lo[2], row_lo[3]));
  int32_t w_hi = min(min(row_hi[0], row_hi[1]), min(row_hi[2], row_hi[3]));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    w_lo = max(w_lo, __shfl_xor_sync(0xFFFFFFFFu, w_lo, off));
    w_hi = min(w_hi, __shfl_xor_sync(0xFFFFFFFFu, w_hi, off));
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;

  FlashOAccum<128> o_acc0, o_acc1;
  o_acc0.zero();
  o_acc1.zero();
  float m_run[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t lc8 = tid & 15;
  const int32_t lrow0 = tid >> 4;
  // swizzle_c4(lrow0 + 16*j, 0) flips only bit 2 when j is odd, and bit 0 is
  // invariant!
  const int32_t m0 = swizzle_c4(lrow0, 0);
  const int32_t st_col0 = (lc8 ^ (m0 >> 1)) * 8;
  const int32_t st_col1 = (lc8 ^ ((m0 >> 1) ^ 2)) * 8;
  const bool st_swap0 = (m0 & 1) != 0;

  const int64_t blk_stride = static_cast<int64_t>(16) * num_kv_heads * kHD;
  const int64_t thr_off = static_cast<int64_t>(lrow0) * num_kv_heads * kHD +
                          static_cast<int64_t>(kv_head) * kHD + lc8 * 8;
  const __half* k_ld_base = static_cast<const __half*>(k_cache) + thr_off;
  const __half* v_ld_base = static_cast<const __half*>(v_cache) + thr_off;

  uint4 k_reg[kLdRows];
  uint4 v_reg[kLdRows];

  auto prefetch = [&](int32_t kv_tile, int32_t buf) {
    const bool full = (kv_tile + kBN <= tile_kv_hi);
    const int32_t lb_fast = kv_tile >> 4;
    if (block_size == 16 && full && lb_fast + (kBN / 16) <= max_blocks_per_seq) {
      int32_t pb[kBN / 16];
      int32_t pb_min = 0x7fffffff;
#pragma unroll
      for (int32_t b = 0; b < kBN / 16; ++b) {
        pb[b] = __ldg(seq_blocks + lb_fast + b);
        pb_min = min(pb_min, pb[b]);
      }
      if (pb_min >= 0) {
#pragma unroll
        for (int32_t j = 0; j < kLdRows; ++j) {
          const int32_t rj = kLdRowStep * j;
          const int64_t off =
              static_cast<int64_t>(pb[rj >> 4]) * blk_stride +
              static_cast<int64_t>(rj & 15) * num_kv_heads * kHD;
          k_reg[j] = __ldg(reinterpret_cast<const uint4*>(k_ld_base + off));
          v_reg[j] = __ldg(reinterpret_cast<const uint4*>(v_ld_base + off));
        }
        return;
      }
    }
    uint8_t* sv = s_valid_buf + buf * kBN;
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t r = lrow0 + kLdRowStep * j;
      const int32_t kv_pos = kv_tile + r;
      uint4 kr = make_uint4(0u, 0u, 0u, 0u);
      uint4 vr = make_uint4(0u, 0u, 0u, 0u);
      bool vld = false;
      if (kv_pos < tile_kv_hi) {
        const int32_t lb = kv_pos / block_size;
        const int32_t off = kv_pos - lb * block_size;
        const int32_t phys =
            (lb >= 0 && lb < max_blocks_per_seq) ? __ldg(seq_blocks + lb) : -1;
        if (phys >= 0) {
          const int64_t sh =
              (static_cast<int64_t>(phys) * block_size + off) * num_kv_heads +
              kv_head;
          kr = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const __half*>(k_cache) + sh * kHD + lc8 * 8));
          vr = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const __half*>(v_cache) + sh * kHD + lc8 * 8));
          vld = true;
        }
      }
      k_reg[j] = kr;
      v_reg[j] = vr;
      if (lc8 == 0) {
        sv[r] = vld ? 1u : 0u;
        if (!vld) s_any_inv[buf] = 1;
      }
    }
  };

  if (tid == 0) s_any_inv[0] = 0;
  __syncthreads();
  if (tile_kv_lo < tile_kv_hi) {
    prefetch(tile_kv_lo, 0);
  }
  int32_t cur_buf = 0;

  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  const int32_t pv_e = pv_base_c4 ^ (v_k_sub & 1);
  const int32_t pv_f = v_k_sub >> 1;
  const __half* q_ptr0 = s_q + q_row0 * kQS;
  const __half* q_ptr1 = s_q + (q_row0 + kGroupRows) * kQS;
  const __half* k_ptr = s_k + k_row * kHD;
  const __half* v_ptr = s_v + v_k_sub * kHD;
  const __half* p_ptr0 = s_p + q_row0 * kPS;
  const __half* p_ptr1 = s_p + (q_row0 + kGroupRows) * kPS;
  __half* p_row_w0 = s_p + r_e0 * kPS;

  for (int32_t kv_tile = tile_kv_lo; kv_tile < tile_kv_hi; kv_tile += kBN) {
    __syncthreads();
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t r = lrow0 + kLdRowStep * j;
      const int32_t so = r * kHD + ((j & 1) ? st_col1 : st_col0);
      uint4 kv = k_reg[j];
      uint4 vv = v_reg[j];
      if (st_swap0) {
        kv = make_uint4(kv.z, kv.w, kv.x, kv.y);
        vv = make_uint4(vv.z, vv.w, vv.x, vv.y);
      }
      *reinterpret_cast<uint4*>(s_k + so) = kv;
      *reinterpret_cast<uint4*>(s_v + so) = vv;
    }
    if (tid == 0) s_any_inv[cur_buf ^ 1] = 0;
    __syncthreads();
    const bool tile_all_valid = (s_any_inv[cur_buf] == 0);
    if (kv_tile + kBN < tile_kv_hi) {
      prefetch(kv_tile + kBN, cur_buf ^ 1);
    }

    // ---- S = Q K^T ----
    MmaTile8x32 s0[kNB], s1[kNB];
#pragma unroll
    for (int32_t b = 0; b < kNB; ++b) {
      s0[b].zero();
      s1[b].zero();
    }
#pragma unroll
    for (int32_t p = 0; p < kHD / 4; ++p) {
      const uint2 qa0 = *reinterpret_cast<const uint2*>(q_ptr0 + p * 4);
      const uint2 qa1 = *reinterpret_cast<const uint2*>(q_ptr1 + p * 4);
      const int32_t ko =
          kDropKoff ? ((p ^ km) * 4) : (koff[p & 15] + (p & 16) * 4);
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
        const uint2 kb =
            *reinterpret_cast<const uint2*>(k_ptr + b * 32 * kHD + ko);
        s0[b].mma_rc(qa0.x, qa0.y, kb.x, kb.y);
        s1[b].mma_rc(qa1.x, qa1.y, kb.x, kb.y);
      }
    }

    // ---- online softmax + P/PV (outer visible fast path, streamed through
    // kPNB-block s_p) ----
    const bool visible =
        tile_all_valid && (kv_tile >= w_lo) && (kv_tile + kBN <= w_hi);
    float alpha[4];
    float m_new_arr[4];
    if (visible) {
#pragma unroll
      for (int32_t g = 0; g < 2; ++g) {
#pragma unroll
        for (int32_t eo = 0; eo < 2; ++eo) {
          const int32_t ri = g * 2 + eo;
          float tmax = -FLT_MAX;
#pragma unroll
          for (int32_t b = 0; b < kNB; ++b) {
            const MmaTile8x32& s = (g == 0) ? s0[b] : s1[b];
            const float v0 = (eo == 0) ? s.v0 : s.v2;
            const float v1 = (eo == 0) ? s.v1 : s.v3;
            const float v2 = (eo == 0) ? s.v4 : s.v6;
            const float v3 = (eo == 0) ? s.v5 : s.v7;
            tmax = fmaxf(tmax, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
          }
          tmax = row_reduce_max_8(tmax) * scale_log2;
          const float m_new = fmaxf(m_run[ri], tmax);
          alpha[ri] = fast_exp2(m_run[ri] - m_new);
          m_new_arr[ri] = m_new;
          m_run[ri] = m_new;
          l_run[ri] *= alpha[ri];
        }
      }
      const bool moved = (alpha[0] != 1.0f) || (alpha[1] != 1.0f) ||
                         (alpha[2] != 1.0f) || (alpha[3] != 1.0f);
      if (__any_sync(0xFFFFFFFFu, moved)) {
        o_acc0.scale_rows(alpha[0], alpha[1]);
        o_acc1.scale_rows(alpha[2], alpha[3]);
      }
#pragma unroll
      for (int32_t b0 = 0; b0 < kNB; b0 += kPNB) {
#pragma unroll
        for (int32_t g = 0; g < 2; ++g) {
#pragma unroll
          for (int32_t eo = 0; eo < 2; ++eo) {
            const int32_t ri = g * 2 + eo;
            __half* p_row = p_row_w0 + g * kGroupRows * kPS + eo * 2 * kPS;
            const float m_new = m_new_arr[ri];
            float lsum = 0.0f;
#pragma unroll
            for (int32_t db = 0; db < kPNB; ++db) {
              const MmaTile8x32& s = (g == 0) ? s0[b0 + db] : s1[b0 + db];
              const float p0 =
                  fast_exp2(fmaf((eo == 0) ? s.v0 : s.v2, scale_log2, -m_new));
              const float p1 =
                  fast_exp2(fmaf((eo == 0) ? s.v1 : s.v3, scale_log2, -m_new));
              const float p2 =
                  fast_exp2(fmaf((eo == 0) ? s.v4 : s.v6, scale_log2, -m_new));
              const float p3 =
                  fast_exp2(fmaf((eo == 0) ? s.v5 : s.v7, scale_log2, -m_new));
              lsum += p0 + p1 + p2 + p3;
              *reinterpret_cast<half2*>(p_row + db * 32 + c0) =
                  __floats2half2_rn(p0, p1);
              *reinterpret_cast<half2*>(p_row + db * 32 + c0 + 4) =
                  __floats2half2_rn(p2, p3);
            }
            l_run[ri] += lsum;
          }
        }
        __syncwarp();
#pragma unroll
        for (int32_t kt = 0; kt < kPBN; kt += 4) {
          const uint2 pa0 = *reinterpret_cast<const uint2*>(p_ptr0 + kt);
          const uint2 pa1 = *reinterpret_cast<const uint2*>(p_ptr1 + kt);
          const int32_t ca = ((kt & 8) >> 2) | ((kt & 16) >> 2);
          const __half* vrow = v_ptr + (b0 * 32 + kt) * kHD;
          const int32_t ce = pv_e ^ ca;
          const uint2 vb0 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((0 ^ pv_f) << 3) | (0 << 4)) * 4);
          const uint2 vb1 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((1 ^ pv_f) << 3) | (0 << 4)) * 4);
          const uint2 vb2 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((0 ^ pv_f) << 3) | (1 << 4)) * 4);
          const uint2 vb3 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((1 ^ pv_f) << 3) | (1 << 4)) * 4);
          o_acc0.t0.mma_rr(pa0.x, pa0.y, vb0.x, vb0.y);
          o_acc1.t0.mma_rr(pa1.x, pa1.y, vb0.x, vb0.y);
          o_acc0.t1.mma_rr(pa0.x, pa0.y, vb1.x, vb1.y);
          o_acc1.t1.mma_rr(pa1.x, pa1.y, vb1.x, vb1.y);
          o_acc0.t2.mma_rr(pa0.x, pa0.y, vb2.x, vb2.y);
          o_acc1.t2.mma_rr(pa1.x, pa1.y, vb2.x, vb2.y);
          o_acc0.t3.mma_rr(pa0.x, pa0.y, vb3.x, vb3.y);
          o_acc1.t3.mma_rr(pa1.x, pa1.y, vb3.x, vb3.y);
        }
        __syncwarp();
      }
    } else {
#pragma unroll
      for (int32_t g = 0; g < 2; ++g) {
#pragma unroll
        for (int32_t eo = 0; eo < 2; ++eo) {
          const int32_t ri = g * 2 + eo;
          float tmax = -FLT_MAX;
#pragma unroll
          for (int32_t b = 0; b < kNB; ++b) {
            const MmaTile8x32& s = (g == 0) ? s0[b] : s1[b];
            const float vv[4] = {
                (eo == 0) ? s.v0 : s.v2, (eo == 0) ? s.v1 : s.v3,
                (eo == 0) ? s.v4 : s.v6, (eo == 0) ? s.v5 : s.v7};
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              const int32_t col = b * 32 + c0 + ((j < 2) ? j : j + 2);
              const int32_t kv = kv_tile + col;
              if ((tile_all_valid || s_valid_buf[cur_buf * kBN + col] != 0u) &&
                  kv >= row_lo[ri] && kv < row_hi[ri])
                tmax = fmaxf(tmax, vv[j]);
            }
          }
          tmax = row_reduce_max_8(tmax);
          const bool has = (tmax > -1e30f);
          const float m_new =
              has ? fmaxf(m_run[ri], tmax * scale_log2) : m_run[ri];
          alpha[ri] = has ? fast_exp2(m_run[ri] - m_new) : 1.0f;
          m_new_arr[ri] = m_new;
          m_run[ri] = m_new;
          l_run[ri] *= alpha[ri];
        }
      }
      const bool moved = (alpha[0] != 1.0f) || (alpha[1] != 1.0f) ||
                         (alpha[2] != 1.0f) || (alpha[3] != 1.0f);
      if (__any_sync(0xFFFFFFFFu, moved)) {
        o_acc0.scale_rows(alpha[0], alpha[1]);
        o_acc1.scale_rows(alpha[2], alpha[3]);
      }
#pragma unroll
      for (int32_t b0 = 0; b0 < kNB; b0 += kPNB) {
#pragma unroll
        for (int32_t g = 0; g < 2; ++g) {
#pragma unroll
          for (int32_t eo = 0; eo < 2; ++eo) {
            const int32_t ri = g * 2 + eo;
            __half* p_row = p_row_w0 + g * kGroupRows * kPS + eo * 2 * kPS;
            const float m_new = m_new_arr[ri];
            float lsum = 0.0f;
#pragma unroll
            for (int32_t db = 0; db < kPNB; ++db) {
              const int32_t b = b0 + db;
              const MmaTile8x32& s = (g == 0) ? s0[b] : s1[b];
              const float vv[4] = {
                  (eo == 0) ? s.v0 : s.v2, (eo == 0) ? s.v1 : s.v3,
                  (eo == 0) ? s.v4 : s.v6, (eo == 0) ? s.v5 : s.v7};
              float pv[4];
#pragma unroll
              for (int32_t j = 0; j < 4; ++j) {
                const int32_t col = b * 32 + c0 + ((j < 2) ? j : j + 2);
                const int32_t kv = kv_tile + col;
                const bool ok =
                    (tile_all_valid ||
                     s_valid_buf[cur_buf * kBN + col] != 0u) &&
                    (kv >= row_lo[ri]) && (kv < row_hi[ri]);
                pv[j] = ok ? fast_exp2(fmaf(vv[j], scale_log2, -m_new)) : 0.0f;
                lsum += pv[j];
              }
              *reinterpret_cast<half2*>(p_row + db * 32 + c0) =
                  __floats2half2_rn(pv[0], pv[1]);
              *reinterpret_cast<half2*>(p_row + db * 32 + c0 + 4) =
                  __floats2half2_rn(pv[2], pv[3]);
            }
            l_run[ri] += lsum;
          }
        }
        __syncwarp();
#pragma unroll
        for (int32_t kt = 0; kt < kPBN; kt += 4) {
          const uint2 pa0 = *reinterpret_cast<const uint2*>(p_ptr0 + kt);
          const uint2 pa1 = *reinterpret_cast<const uint2*>(p_ptr1 + kt);
          const int32_t ca = ((kt & 8) >> 2) | ((kt & 16) >> 2);
          const __half* vrow = v_ptr + (b0 * 32 + kt) * kHD;
          const int32_t ce = pv_e ^ ca;
          const uint2 vb0 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((0 ^ pv_f) << 3) | (0 << 4)) * 4);
          const uint2 vb1 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((1 ^ pv_f) << 3) | (0 << 4)) * 4);
          const uint2 vb2 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((0 ^ pv_f) << 3) | (1 << 4)) * 4);
          const uint2 vb3 = *reinterpret_cast<const uint2*>(
              vrow + (ce | ((1 ^ pv_f) << 3) | (1 << 4)) * 4);
          o_acc0.t0.mma_rr(pa0.x, pa0.y, vb0.x, vb0.y);
          o_acc1.t0.mma_rr(pa1.x, pa1.y, vb0.x, vb0.y);
          o_acc0.t1.mma_rr(pa0.x, pa0.y, vb1.x, vb1.y);
          o_acc1.t1.mma_rr(pa1.x, pa1.y, vb1.x, vb1.y);
          o_acc0.t2.mma_rr(pa0.x, pa0.y, vb2.x, vb2.y);
          o_acc1.t2.mma_rr(pa1.x, pa1.y, vb2.x, vb2.y);
          o_acc0.t3.mma_rr(pa0.x, pa0.y, vb3.x, vb3.y);
          o_acc1.t3.mma_rr(pa1.x, pa1.y, vb3.x, vb3.y);
        }
        __syncwarp();
      }
    }
    cur_buf ^= 1;
  }

  // ---- epilogue ----
  float l_tot[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) l_tot[i] = row_reduce_sum_8(l_run[i]);
  const float inv0e = (l_tot[0] > 0.0f) ? (1.0f / l_tot[0]) : 0.0f;
  const float inv0o = (l_tot[1] > 0.0f) ? (1.0f / l_tot[1]) : 0.0f;
  const float inv1e = (l_tot[2] > 0.0f) ? (1.0f / l_tot[2]) : 0.0f;
  const float inv1o = (l_tot[3] > 0.0f) ? (1.0f / l_tot[3]) : 0.0f;
  __syncwarp();
  o_acc0.t0.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 0 + c0, inv0e, inv0o);
  o_acc0.t1.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 32 + c0, inv0e, inv0o);
  o_acc0.t2.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 64 + c0, inv0e, inv0o);
  o_acc0.t3.store_half_smem(s_q, kQS, r_e0, r_e0 + 2, 96 + c0, inv0e, inv0o);
  o_acc1.t0.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            0 + c0, inv1e, inv1o);
  o_acc1.t1.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            32 + c0, inv1e, inv1o);
  o_acc1.t2.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            64 + c0, inv1e, inv1o);
  o_acc1.t3.store_half_smem(s_q, kQS, r_e0 + kGroupRows, r_e0 + kGroupRows + 2,
                            96 + c0, inv1e, inv1o);
  __syncwarp();
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t idx = lane + 32 * i;
    const int32_t r = idx >> 4;
    const int32_t row =
        (r < 8) ? (warp * 8 + r) : (kGroupRows + warp * 8 + (r - 8));
    const int32_t c8 = idx & 15;
    if (q_tile_base + row < q_len) {
      __half* out_p =
          output +
          (static_cast<int64_t>(q_start + q_tile_base + row) * num_q_heads +
           q_head) *
              kHD +
          c8 * 8;
      const uint4 val =
          *reinterpret_cast<const uint4*>(&s_q[row * kQS + c8 * 8]);
      if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(out_p) = val;
      } else {
        const __half* src_h = reinterpret_cast<const __half*>(&val);
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) out_p[j] = src_h[j];
      }
    }
  }
}

template <int kWarps, int kNB, int kPNB>
constexpr size_t prefill_d128_v5_smem_bytes() {
  constexpr size_t kBN = 32 * kNB;
  constexpr size_t kPBN = 32 * kPNB;
  return (kWarps * 16 * 136 + 2 * kBN * 128 + kWarps * 16 * (kPBN + 8)) *
             sizeof(__half) +
         2 * kBN + 2 * sizeof(int32_t);
}

template <int kWarps, int kNB, int kPNB, bool kDropKoff>
OnecatStatus launch_paged_prefill_d128_v5(const OnecatPagedAttnDesc* desc,
                                          cudaStream_t cu_stream) {
  static std::atomic<uint32_t> attr_mask{0u};
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  constexpr size_t kSmem = prefill_d128_v5_smem_bytes<kWarps, kNB, kPNB>();
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((attr_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    cudaFuncSetAttribute(
        flash_v100_paged_prefill_d128_v5_kernel<kWarps, kNB, kPNB, kDropKoff>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    cudaFuncSetAttribute(
        flash_v100_paged_prefill_d128_v5_kernel<kWarps, kNB, kPNB, kDropKoff>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }
  const int32_t num_q_tiles =
      (desc->max_q_len + kWarps * 16 - 1) / (kWarps * 16);
  const dim3 grid(static_cast<unsigned int>(desc->num_q_heads),
                  static_cast<unsigned int>(num_q_tiles),
                  static_cast<unsigned int>(desc->num_seqs));
  flash_v100_paged_prefill_d128_v5_kernel<kWarps, kNB, kPNB, kDropKoff>
      <<<grid, kWarps * 32, kSmem, cu_stream>>>(
          static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->block_table, desc->seq_lens, desc->query_start_loc,
          static_cast<__half*>(desc->output), desc->max_blocks_per_seq,
          desc->num_q_heads, desc->num_kv_heads, desc->block_size,
          desc->sliding_window, desc->softmax_scale, desc->is_causal);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_paged_attention(prefill d128 v5)");
}

}  // namespace

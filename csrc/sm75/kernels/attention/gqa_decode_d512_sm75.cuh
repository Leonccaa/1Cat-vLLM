// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 GQA-Shared Split-K FlashDecoding for D=512
// (Gemma-4 global layers: FP16 / INT8 / FP8 / TQ4-NC KV, k_eq_v 2x BW skip).
// Included inside anonymous namespace of gqa_decode_splitk_sm75.cu.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.
#pragma once

static __device__ __forceinline__ float d512_dot_u4(uint4 qv, uint4 kv,
                                                    float acc) {
  const half2* qh = reinterpret_cast<const half2*>(&qv);
  const half2* kh = reinterpret_cast<const half2*>(&kv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 qf = __half22float2(qh[i]);
    const float2 kf = __half22float2(kh[i]);
    acc = fmaf(qf.x, kf.x, acc);
    acc = fmaf(qf.y, kf.y, acc);
  }
  return acc;
}

static __device__ __forceinline__ void d512_axpy_u4(float w, uint4 vv,
                                                    float* __restrict__ dst) {
  const half2* vh = reinterpret_cast<const half2*>(&vv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 vf = __half22float2(vh[i]);
    dst[2 * i + 0] = fmaf(w, vf.x, dst[2 * i + 0]);
    dst[2 * i + 1] = fmaf(w, vf.y, dst[2 * i + 1]);
  }
}

static __device__ __forceinline__ void d512_store_part_o_u8(
    float* __restrict__ po_row, int32_t lane, const float* __restrict__ lo,
    const float* __restrict__ hi, float inv_l) {
  float4* dst = reinterpret_cast<float4*>(po_row);
  dst[lane * 2 + 0] =
      make_float4(lo[0] * inv_l, lo[1] * inv_l, lo[2] * inv_l, lo[3] * inv_l);
  dst[lane * 2 + 1] =
      make_float4(lo[4] * inv_l, lo[5] * inv_l, lo[6] * inv_l, lo[7] * inv_l);
  dst[64 + lane * 2 + 0] =
      make_float4(hi[0] * inv_l, hi[1] * inv_l, hi[2] * inv_l, hi[3] * inv_l);
  dst[64 + lane * 2 + 1] =
      make_float4(hi[4] * inv_l, hi[5] * inv_l, hi[6] * inv_l, hi[7] * inv_l);
}

// ============================================================================
// High-Bandwidth Split-K GQA Decode Kernel for HEAD_DIM = 512
//   Grid: (num_tokens, num_kv_heads, max_splits), Block: 256 (8 warps)
//   - kTile = 4 tokens/tile (256 threads = 4 x 64 uint4s -> 100% coalesced)
//   - SMEM: 4.0 KiB (kKEqV=true) or 8.0 KiB (kKEqV=false) -> 4+ CTAs/SM!
//   - When kKEqV == true (k_cache == v_cache && k_scales == v_scales), V is
//     never loaded from GDDR6; s_k is reused directly as V (2x BW win!).
//   - Q held as raw FP16 uint4 pairs (8 regs/head -> <= 100 regs even for
//     kHeadsPerWarp == 2, strictly <= 128 regs and lmem == 0B!).
// ============================================================================

template <int kHeadsPerWarp, OnecatKvCodec kCodec, bool kKEqV, bool kRowWindow>
__global__ __launch_bounds__(256, 2) void gqa_decode_d512_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, float softmax_scale,
    bool is_causal, int32_t max_splits) {
  constexpr int kDim = 512;
  constexpr int kTile = 4;
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;

  alignas(16) __shared__ half s_k[kTile][kDim];
  alignas(16) __shared__ half s_v[kKEqV ? 1 : kTile][kKEqV ? 8 : kDim];
  alignas(16) __shared__ half
      s_q[kHeadsPerWarp > 1 ? (8 * kHeadsPerWarp) : 1]
         [kHeadsPerWarp > 1 ? kDim : 8];
  __shared__ float s_ks[kTile];
  __shared__ float s_vs[kKEqV ? 1 : kTile];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;

  const int32_t seq_idx = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = __ldg(query_start_loc + seq_idx);
  const int32_t q_end = __ldg(query_start_loc + seq_idx + 1);
  const int32_t q_len = q_end - q_start;
  const int32_t q_off = tok - q_start;
  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  int32_t kv_end = is_causal ? (seq_len - q_len + q_off + 1) : seq_len;
  int32_t kv_start =
      (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window)
                                                      : 0;
  if constexpr (kRowWindow) {
    visible_kv_range(seq_len - q_len + q_off, seq_len, sliding_window, is_causal,
                     kv_start, kv_end);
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
          half* out_lo = output + q_head_idx * kDim + lane * 8;
          half* out_hi = output + q_head_idx * kDim + 256 + lane * 8;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            out_lo[i] = __float2half(0.0f);
            out_hi[i] = __float2half(0.0f);
          }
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

  uint4 qr_lo[kHeadsPerWarp > 1 ? 1 : kHeadsPerWarp];
  uint4 qr_hi[kHeadsPerWarp > 1 ? 1 : kHeadsPerWarp];
  float o_lo[kHeadsPerWarp][8];
  float o_hi[kHeadsPerWarp][8];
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
    for (int i = 0; i < 8; ++i) {
      o_lo[h][i] = 0.0f;
      o_hi[h][i] = 0.0f;
    }
    uint4 qv_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 qv_hi = make_uint4(0u, 0u, 0u, 0u);
    if (active_h[h]) {
      const size_t q_head_idx =
          static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + g_loc;
      const half* qp = q + q_head_idx * kDim;
      qv_lo = __ldg(reinterpret_cast<const uint4*>(qp + lane * 8));
      qv_hi = __ldg(reinterpret_cast<const uint4*>(qp + 256 + lane * 8));
    }
    if constexpr (kHeadsPerWarp > 1) {
      *reinterpret_cast<uint4*>(&s_q[g_loc][lane * 8]) = qv_lo;
      *reinterpret_cast<uint4*>(&s_q[g_loc][256 + lane * 8]) = qv_hi;
    } else {
      qr_lo[0] = qv_lo;
      qr_hi[0] = qv_hi;
    }
  }

  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
  const int32_t bs_mask = block_size - 1;
  const float q_scale = softmax_scale * kLog2e;

  const int32_t t_load = tid >> 6;  // 0..3
  const int32_t v_load = tid & 63;  // 0..63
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
      if constexpr (!kKEqV) {
        rv = fetch_kv_vec8_streaming<kCodec>(v_cache, th_idx, col, kDim);
      }
      if constexpr (kCodec != ONECAT_KV_FP16) {
        if (v_load == 0) {
          rks = fetch_kv_scale<kCodec>(k_scales, th_idx);
          if constexpr (!kKEqV) {
            rvs = fetch_kv_scale<kCodec>(v_scales, th_idx);
          }
        }
      }
    }
  };

  auto commit_tile = [&](const uint4& rk, const uint4& rv, float rks,
                         float rvs) {
    *reinterpret_cast<uint4*>(&s_k[t_load][col]) = rk;
    if constexpr (!kKEqV) {
      *reinterpret_cast<uint4*>(&s_v[t_load][col]) = rv;
    }
    if constexpr (kCodec != ONECAT_KV_FP16) {
      if (v_load == 0) {
        s_ks[t_load] = rks;
        if constexpr (!kKEqV) {
          s_vs[t_load] = rvs;
        }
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
      auto get_vs = [&](int idx) -> float {
        if constexpr (kCodec == ONECAT_KV_FP16) {
          (void)idx;
          return 1.0f;
        } else if constexpr (kKEqV) {
          return s_ks[idx];
        } else {
          return s_vs[idx];
        }
      };
      auto get_v_row = [&](int idx) -> const half* {
        if constexpr (kKEqV) {
          return s_k[idx];
        } else {
          return s_v[idx];
        }
      };

      if (t_lim == 4) {
        const float kqs0 =
            (kCodec != ONECAT_KV_FP16) ? (s_ks[0] * q_scale) : q_scale;
        const float kqs1 =
            (kCodec != ONECAT_KV_FP16) ? (s_ks[1] * q_scale) : q_scale;
        const float kqs2 =
            (kCodec != ONECAT_KV_FP16) ? (s_ks[2] * q_scale) : q_scale;
        const float kqs3 =
            (kCodec != ONECAT_KV_FP16) ? (s_ks[3] * q_scale) : q_scale;
        const float vs0 = get_vs(0);
        const float vs1 = get_vs(1);
        const float vs2 = get_vs(2);
        const float vs3 = get_vs(3);

#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          if (!active_h[h]) continue;
          const int32_t g_loc = warp * kHeadsPerWarp + h;
          const uint4 ql =
              (kHeadsPerWarp > 1)
                  ? *reinterpret_cast<const uint4*>(&s_q[g_loc][lane * 8])
                  : qr_lo[0];
          const uint4 qh =
              (kHeadsPerWarp > 1)
                  ? *reinterpret_cast<const uint4*>(&s_q[g_loc][256 + lane * 8])
                  : qr_hi[0];
          float sc0 = d512_dot_u4(
              ql, *reinterpret_cast<const uint4*>(&s_k[0][lane * 8]), 0.0f);
          sc0 = d512_dot_u4(
              qh, *reinterpret_cast<const uint4*>(&s_k[0][256 + lane * 8]),
              sc0);
          float sc1 = d512_dot_u4(
              ql, *reinterpret_cast<const uint4*>(&s_k[1][lane * 8]), 0.0f);
          sc1 = d512_dot_u4(
              qh, *reinterpret_cast<const uint4*>(&s_k[1][256 + lane * 8]),
              sc1);
          float sc2 = d512_dot_u4(
              ql, *reinterpret_cast<const uint4*>(&s_k[2][lane * 8]), 0.0f);
          sc2 = d512_dot_u4(
              qh, *reinterpret_cast<const uint4*>(&s_k[2][256 + lane * 8]),
              sc2);
          float sc3 = d512_dot_u4(
              ql, *reinterpret_cast<const uint4*>(&s_k[3][lane * 8]), 0.0f);
          sc3 = d512_dot_u4(
              qh, *reinterpret_cast<const uint4*>(&s_k[3][256 + lane * 8]),
              sc3);

          warp_reduce_sum4(sc0, sc1, sc2, sc3);
          sc0 *= kqs0;
          sc1 *= kqs1;
          sc2 *= kqs2;
          sc3 *= kqs3;
          const float m_blk = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
          const float m_new = fmaxf(m_i[h], m_blk);
          const float eo =
              (m_i[h] > kNegInf * 0.5f) ? fast_exp2_f32(m_i[h] - m_new) : 0.0f;
          const float e0 = fast_exp2_f32(sc0 - m_new);
          const float e1 = fast_exp2_f32(sc1 - m_new);
          const float e2 = fast_exp2_f32(sc2 - m_new);
          const float e3 = fast_exp2_f32(sc3 - m_new);
          l_i[h] = l_i[h] * eo + ((e0 + e1) + (e2 + e3));
          m_i[h] = m_new;
          const float p0 = (kCodec != ONECAT_KV_FP16) ? (e0 * vs0) : e0;
          const float p1 = (kCodec != ONECAT_KV_FP16) ? (e1 * vs1) : e1;
          const float p2 = (kCodec != ONECAT_KV_FP16) ? (e2 * vs2) : e2;
          const float p3 = (kCodec != ONECAT_KV_FP16) ? (e3 * vs3) : e3;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o_lo[h][i] *= eo;
            o_hi[h][i] *= eo;
          }
          d512_axpy_u4(
              p0, *reinterpret_cast<const uint4*>(get_v_row(0) + lane * 8),
              o_lo[h]);
          d512_axpy_u4(
              p0,
              *reinterpret_cast<const uint4*>(get_v_row(0) + 256 + lane * 8),
              o_hi[h]);
          d512_axpy_u4(
              p1, *reinterpret_cast<const uint4*>(get_v_row(1) + lane * 8),
              o_lo[h]);
          d512_axpy_u4(
              p1,
              *reinterpret_cast<const uint4*>(get_v_row(1) + 256 + lane * 8),
              o_hi[h]);
          d512_axpy_u4(
              p2, *reinterpret_cast<const uint4*>(get_v_row(2) + lane * 8),
              o_lo[h]);
          d512_axpy_u4(
              p2,
              *reinterpret_cast<const uint4*>(get_v_row(2) + 256 + lane * 8),
              o_hi[h]);
          d512_axpy_u4(
              p3, *reinterpret_cast<const uint4*>(get_v_row(3) + lane * 8),
              o_lo[h]);
          d512_axpy_u4(
              p3,
              *reinterpret_cast<const uint4*>(get_v_row(3) + 256 + lane * 8),
              o_hi[h]);
        }
      } else {
        for (int32_t t = 0; t < t_lim; ++t) {
          const uint4 k_lo = *reinterpret_cast<const uint4*>(&s_k[t][lane * 8]);
          const uint4 k_hi =
              *reinterpret_cast<const uint4*>(&s_k[t][256 + lane * 8]);
          const uint4 v_lo =
              *reinterpret_cast<const uint4*>(get_v_row(t) + lane * 8);
          const uint4 v_hi =
              *reinterpret_cast<const uint4*>(get_v_row(t) + 256 + lane * 8);
          const float kqs =
              (kCodec != ONECAT_KV_FP16) ? (s_ks[t] * q_scale) : q_scale;
          const float vs = get_vs(t);
#pragma unroll
          for (int h = 0; h < kHeadsPerWarp; ++h) {
            if (active_h[h]) {
              const int32_t g_loc = warp * kHeadsPerWarp + h;
              const uint4 ql =
                  (kHeadsPerWarp > 1)
                      ? *reinterpret_cast<const uint4*>(&s_q[g_loc][lane * 8])
                      : qr_lo[0];
              const uint4 qh =
                  (kHeadsPerWarp > 1)
                      ? *reinterpret_cast<const uint4*>(
                            &s_q[g_loc][256 + lane * 8])
                      : qr_hi[0];
              float dot = d512_dot_u4(ql, k_lo, 0.0f);
              dot = d512_dot_u4(qh, k_hi, dot);
              const float sc = warp_reduce_sum(dot) * kqs;
              const float m_new = fmaxf(m_i[h], sc);
              const float eo = (m_i[h] > kNegInf * 0.5f)
                                   ? fast_exp2_f32(m_i[h] - m_new)
                                   : 0.0f;
              const float e = fast_exp2_f32(sc - m_new);
              l_i[h] = l_i[h] * eo + e;
              m_i[h] = m_new;
              const float pv_sc = (kCodec != ONECAT_KV_FP16) ? (e * vs) : e;
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                o_lo[h][i] *= eo;
                o_hi[h][i] *= eo;
              }
              d512_axpy_u4(pv_sc, v_lo, o_lo[h]);
              d512_axpy_u4(pv_sc, v_hi, o_hi[h]);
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
      half* out_lo = output + q_head_idx * kDim + lane * 8;
      half* out_hi = output + q_head_idx * kDim + 256 + lane * 8;
      const half* g_lo = (gate != nullptr)
                             ? (gate + q_head_idx * kDim + lane * 8)
                             : nullptr;
      const half* g_hi = (gate != nullptr)
                             ? (gate + q_head_idx * kDim + 256 + lane * 8)
                             : nullptr;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float vlo = o_lo[h][i] * inv_l;
        const float vhi = o_hi[h][i] * inv_l;
        out_lo[i] = (g_lo != nullptr)
                        ? paged_attn_apply_gate_f32(vlo, __ldg(g_lo + i))
                        : __float2half(vlo);
        out_hi[i] = (g_hi != nullptr)
                        ? paged_attn_apply_gate_f32(vhi, __ldg(g_hi + i))
                        : __float2half(vhi);
      }
    } else {
      const size_t slot = q_head_idx * max_splits + sp;
      if (lane == 0) {
        part_lse[slot] =
            (l_i[h] > 0.0f) ? (m_i[h] * kLn2 + __logf(l_i[h])) : kNegInf;
      }
      d512_store_part_o_u8(part_o + slot * kDim, lane, o_lo[h], o_hi[h], inv_l);
    }
  }
}

// ============================================================================
// Split-K Combine Kernel for HEAD_DIM = 512 (256 threads, 2 elems/thread)
// ============================================================================

template <bool kRowWindow>
__global__ __launch_bounds__(256, 2)
void gqa_decode_splitk_combine_d512_sm75_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t num_tokens,
    int32_t num_q_heads, int32_t sliding_window, bool is_causal,
    int32_t max_splits) {
  constexpr int kDim = 512;
  __shared__ float s_lse[kMaxGqaSplits];
  __shared__ float s_w[kMaxGqaSplits];
  __shared__ float s_m_max;
  __shared__ float s_inv_denom;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || qh >= num_q_heads || tid >= 256) return;

  const int32_t seq_idx = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = __ldg(query_start_loc + seq_idx);
  const int32_t q_end = __ldg(query_start_loc + seq_idx + 1);
  const int32_t q_len = q_end - q_start;
  const int32_t q_off = tok - q_start;
  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  int32_t kv_end = is_causal ? (seq_len - q_len + q_off + 1) : seq_len;
  int32_t kv_start =
      (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window)
                                                      : 0;
  if constexpr (kRowWindow) {
    visible_kv_range(seq_len - q_len + q_off, seq_len, sliding_window, is_causal,
                     kv_start, kv_end);
  }
  const int32_t kv_span = max(0, kv_end - kv_start);
  const int32_t live_splits = gqa_active_splits(kv_span, max_splits);
  if (live_splits <= 1) return;

  const size_t row = static_cast<size_t>(tok) * num_q_heads + qh;
  const float* lse_row = part_lse + row * max_splits;
  for (int32_t s = tid; s < live_splits; s += 256) {
    s_lse[s] = __ldg(lse_row + s);
  }
  __syncthreads();

  if (tid == 0) {
    float mx = kNegInf;
    for (int32_t s = 0; s < live_splits; ++s) mx = fmaxf(mx, s_lse[s]);
    s_m_max = mx;
  }
  __syncthreads();

  const float m_max = s_m_max;
  const int32_t d0 = tid;
  const int32_t d1 = tid + 256;
  if (m_max <= kNegInf * 0.5f) {
    output[row * kDim + d0] = __float2half(0.0f);
    output[row * kDim + d1] = __float2half(0.0f);
    return;
  }

  for (int32_t s = tid; s < live_splits; s += 256) {
    const float lse = s_lse[s];
    s_w[s] = (lse > kNegInf * 0.5f) ? __expf(lse - m_max) : 0.0f;
  }
  __syncthreads();

  if (tid == 0) {
    float denom = 0.0f;
    for (int32_t s = 0; s < live_splits; ++s) denom += s_w[s];
    s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }
  __syncthreads();

  const float inv_denom = s_inv_denom;
  const float* po_base0 = part_o + (row * max_splits) * kDim + d0;
  const float* po_base1 = part_o + (row * max_splits) * kDim + d1;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int32_t s = 0; s < live_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      const size_t off = static_cast<size_t>(s) * kDim;
      acc0 = fmaf(w, po_base0[off], acc0);
      acc1 = fmaf(w, po_base1[off], acc1);
    }
  }
  const float v0 = acc0 * inv_denom;
  const float v1 = acc1 * inv_denom;
  const size_t idx0 = row * kDim + d0;
  const size_t idx1 = row * kDim + d1;
  output[idx0] = (gate != nullptr)
                     ? paged_attn_apply_gate_f32(v0, __ldg(gate + idx0))
                     : __float2half(v0);
  output[idx1] = (gate != nullptr)
                     ? paged_attn_apply_gate_f32(v1, __ldg(gate + idx1))
                     : __float2half(v1);
}

template <int kHeadsPerWarp, OnecatKvCodec kCodec, bool kKEqV>
static OnecatStatus dispatch_gqa_d512_inst(
    const OnecatPagedAttnDesc* desc, const half* gate, float* part_o,
    float* part_lse, int32_t max_sp, cudaStream_t cu_stream) {
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_kv_heads),
                  static_cast<unsigned>(max_sp));
  const bool row_window = needs_row_window(desc->is_causal, desc->sliding_window);
  auto* const kernel =
      row_window ? gqa_decode_d512_sm75_kernel<kHeadsPerWarp, kCodec, kKEqV, true>
                 : gqa_decode_d512_sm75_kernel<kHeadsPerWarp, kCodec, kKEqV, false>;
  kernel<<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          static_cast<const float*>(desc->k_scales),
          static_cast<const float*>(desc->v_scales), desc->block_table,
          desc->seq_lens, desc->query_start_loc, gate,
          static_cast<half*>(desc->output), part_o, part_lse, desc->num_seqs,
          desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->block_size, desc->sliding_window,
          desc->softmax_scale, desc->is_causal, max_sp);
  OnecatStatus st = check_kernel_launch("gqa_decode_d512_sm75");
  if (st != ONECAT_OK || max_sp <= 1) return st;
  const dim3 cgrid(static_cast<unsigned>(desc->num_tokens),
                   static_cast<unsigned>(desc->num_q_heads));
  auto* const combine = row_window
                            ? gqa_decode_splitk_combine_d512_sm75_kernel<true>
                            : gqa_decode_splitk_combine_d512_sm75_kernel<false>;
  combine<<<cgrid, 256, 0, cu_stream>>>(
      part_o, part_lse, desc->seq_lens, desc->query_start_loc, gate,
      static_cast<half*>(desc->output), desc->num_seqs, desc->num_tokens,
      desc->num_q_heads, desc->sliding_window, desc->is_causal, max_sp);
  return check_kernel_launch("gqa_decode_splitk_combine_d512_sm75");
}

template <int kHeadsPerWarp, OnecatKvCodec kCodec>
static OnecatStatus dispatch_gqa_d512_keqv(
    const OnecatPagedAttnDesc* desc, const half* gate, float* part_o,
    float* part_lse, int32_t max_sp, bool k_eq_v, cudaStream_t cu_stream) {
  return k_eq_v ? dispatch_gqa_d512_inst<kHeadsPerWarp, kCodec, true>(
                      desc, gate, part_o, part_lse, max_sp, cu_stream)
                : dispatch_gqa_d512_inst<kHeadsPerWarp, kCodec, false>(
                      desc, gate, part_o, part_lse, max_sp, cu_stream);
}

template <int kHeadsPerWarp>
static OnecatStatus dispatch_gqa_d512_codec(
    const OnecatPagedAttnDesc* desc, const half* gate, float* part_o,
    float* part_lse, int32_t max_sp, bool k_eq_v, cudaStream_t cu_stream) {
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return dispatch_gqa_d512_keqv<kHeadsPerWarp, ONECAT_KV_FP16>(
          desc, gate, part_o, part_lse, max_sp, k_eq_v, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_gqa_d512_keqv<kHeadsPerWarp,
                                    ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, gate, part_o, part_lse, max_sp, k_eq_v, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_gqa_d512_keqv<kHeadsPerWarp, ONECAT_KV_FP8_E4M3>(
          desc, gate, part_o, part_lse, max_sp, k_eq_v, cu_stream);
    case ONECAT_KV_TQ4_NC:
      return dispatch_gqa_d512_inst<kHeadsPerWarp, ONECAT_KV_TQ4_NC, false>(
          desc, gate, part_o, part_lse, max_sp, cu_stream);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

static OnecatStatus launch_gqa_paged_decode_d512_sm75(
    const OnecatPagedAttnDesc* desc, const void* gate, int32_t gqa,
    cudaStream_t cu_stream) {
  if (gqa < 1 || gqa > 16) return ONECAT_ERR_UNSUPPORTED;
  if ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u ||
      !codec_aligned_for_gqa(desc->kv_codec, desc->k_cache, desc->v_cache)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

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
                        512, cap_kv, dev, max_sp, part_lse, part_o);
  const bool k_eq_v =
      (desc->k_cache == desc->v_cache) && (desc->k_scales == desc->v_scales);
  const auto* g_ptr = static_cast<const half*>(gate);
  return (gqa <= 8)
             ? dispatch_gqa_d512_codec<1>(desc, g_ptr, part_o, part_lse, max_sp,
                                          k_eq_v, cu_stream)
             : dispatch_gqa_d512_codec<2>(desc, g_ptr, part_o, part_lse, max_sp,
                                          k_eq_v, cu_stream);
}

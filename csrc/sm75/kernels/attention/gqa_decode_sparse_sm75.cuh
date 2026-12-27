// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 QSA Sparse Decode GQA-Shared Streaming Split-K Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#pragma once

// ============================================================================
// 3. QSA Sparse Decode: GQA-Shared Streaming Split-K (FP16/INT8/FP8/TQ4)
//    Splits topk_pages across live_splits CTAs per (tok, kv_head) so all Q
//    heads share each streaming KV load. M=1..8 invariant split tree.
// ============================================================================

template <int kDim, int kHeadsPerWarp, OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 2) void gqa_sparse_decode_splitk_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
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

  alignas(16) __shared__ half s_k[kTile][kDim];
  alignas(16) __shared__ half s_v[kTile][kDim];
  __shared__ float s_ks[kTile];
  __shared__ float s_vs[kTile];
  __shared__ uint8_t s_valid[kTile];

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
  const int32_t col = v_load * 8;
  const int32_t tok_cnt = (p_end_idx - p_beg_idx) * block_size;
  const int32_t n_tiles = (tok_cnt + kTile - 1) / kTile;

  auto prefetch_tile = [&](int32_t tile_idx, uint4& rk, uint4& rv, float& rks,
                           float& rvs, uint8_t& rvalid) {
    rvalid = 0u;
    const int32_t s_off = tile_idx * kTile + t_load;
    if (s_off < tok_cnt) {
      const int32_t p_rel =
          bs_pow2 ? (s_off >> bs_shift) : (s_off / block_size);
      const int32_t boff = bs_pow2 ? (s_off & bs_mask) : (s_off % block_size);
      const int32_t lpage = __ldg(tp + (p_beg_idx + p_rel));
      if (lpage >= 0 && lpage < max_blocks_per_seq) {
        const int32_t pblk = __ldg(bt + lpage);
        const int32_t pos = lpage * block_size + boff;
        if (pblk >= 0 && pos < kv_end) {
          rvalid = 1u;
          const size_t th_idx =
              (static_cast<size_t>(pblk) * block_size + boff) * num_kv_heads +
              kvh;
          rk = fetch_kv_vec8_streaming<kCodec>(k_cache, th_idx, col, kDim);
          rv = fetch_kv_vec8_streaming<kCodec>(v_cache, th_idx, col, kDim);
          if constexpr (kCodec != ONECAT_KV_FP16) {
            if (v_load == 0) {
              rks = fetch_kv_scale<kCodec>(k_scales, th_idx);
              rvs = fetch_kv_scale<kCodec>(v_scales, th_idx);
            }
          }
        }
      }
    }
  };

  auto commit_tile = [&](const uint4& rk, const uint4& rv, float rks, float rvs,
                         uint8_t rvalid) {
    *reinterpret_cast<uint4*>(&s_k[t_load][col]) = rk;
    *reinterpret_cast<uint4*>(&s_v[t_load][col]) = rv;
    if (v_load == 0) {
      s_valid[t_load] = rvalid;
      if constexpr (kCodec != ONECAT_KV_FP16) {
        s_ks[t_load] = rks;
        s_vs[t_load] = rvs;
      }
    }
  };

  uint4 pk = make_uint4(0u, 0u, 0u, 0u), pv = make_uint4(0u, 0u, 0u, 0u);
  float pks = 1.0f, pvs = 1.0f;
  uint8_t pvalid = 0u;
  prefetch_tile(0, pk, pv, pks, pvs, pvalid);
  commit_tile(pk, pv, pks, pvs, pvalid);
  __syncthreads();

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    if (ti + 1 < n_tiles) {
      prefetch_tile(ti + 1, pk, pv, pks, pvs, pvalid);
    }

    const int32_t t_lim = min(kTile, tok_cnt - ti * kTile);
    if (warp_active) {
      int32_t t = 0;
      for (; t + 3 < t_lim; t += 4) {
        const uint8_t v0 = s_valid[t + 0];
        const uint8_t v1 = s_valid[t + 1];
        const uint8_t v2 = s_valid[t + 2];
        const uint8_t v3 = s_valid[t + 3];
        if ((v0 & v1 & v2 & v3) != 0u) {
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
                (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
            const float e0 = __expf(sc0[h] - m_new);
            const float e1 = __expf(sc1[h] - m_new);
            const float e2 = __expf(sc2[h] - m_new);
            const float e3 = __expf(sc3[h] - m_new);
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
        } else if ((v0 | v1 | v2 | v3) != 0u) {
          for (int k = 0; k < 4; ++k) {
            if (!s_valid[t + k]) continue;
            float kf[kElems], vf[kElems];
            load_smem_half_vec<kElems>(s_k[t + k], lane, kf);
            load_smem_half_vec<kElems>(s_v[t + k], lane, vf);
            const float ks = (kCodec != ONECAT_KV_FP16) ? s_ks[t + k] : 1.0f;
            const float vs = (kCodec != ONECAT_KV_FP16) ? s_vs[t + k] : 1.0f;
#pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h) {
              float dot = 0.0f;
#pragma unroll
              for (int i = 0; i < kElems; ++i) dot = fmaf(qr[h][i], kf[i], dot);
              const float sc =
                  (kCodec != ONECAT_KV_FP16) ? (warp_reduce_sum(dot) * ks)
                                             : warp_reduce_sum(dot);
              const float m_new = fmaxf(m_i[h], sc);
              const float eo =
                  (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
              const float e = __expf(sc - m_new);
              l_i[h] = l_i[h] * eo + e;
              m_i[h] = m_new;
              const float pv_sc = (kCodec != ONECAT_KV_FP16) ? (e * vs) : e;
#pragma unroll
              for (int i = 0; i < kElems; ++i)
                or_reg[h][i] = fmaf(pv_sc, vf[i], or_reg[h][i] * eo);
            }
          }
        }
      }
      for (; t < t_lim; ++t) {
        if (!s_valid[t]) continue;
        float kf[kElems], vf[kElems];
        load_smem_half_vec<kElems>(s_k[t], lane, kf);
        load_smem_half_vec<kElems>(s_v[t], lane, vf);
        const float ks = (kCodec != ONECAT_KV_FP16) ? s_ks[t] : 1.0f;
        const float vs = (kCodec != ONECAT_KV_FP16) ? s_vs[t] : 1.0f;
#pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < kElems; ++i) dot = fmaf(qr[h][i], kf[i], dot);
          const float sc =
              (kCodec != ONECAT_KV_FP16) ? (warp_reduce_sum(dot) * ks)
                                         : warp_reduce_sum(dot);
          const float m_new = fmaxf(m_i[h], sc);
          const float eo =
              (m_i[h] > kNegInf * 0.5f) ? __expf(m_i[h] - m_new) : 0.0f;
          const float e = __expf(sc - m_new);
          l_i[h] = l_i[h] * eo + e;
          m_i[h] = m_new;
          const float pv_sc = (kCodec != ONECAT_KV_FP16) ? (e * vs) : e;
#pragma unroll
          for (int i = 0; i < kElems; ++i)
            or_reg[h][i] = fmaf(pv_sc, vf[i], or_reg[h][i] * eo);
        }
      }
    }

    if (ti + 1 < n_tiles) {
      __syncthreads();
      commit_tile(pk, pv, pks, pvs, pvalid);
      __syncthreads();
    }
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
      store_part_o_vec<kElems>(part_o + (q_head_idx * max_splits + sp) * kDim,
                               lane, or_reg[h], inv_l);
    } else if (lane == 0) {
      part_lse[q_head_idx * max_splits + sp] = kNegInf;
    }
  }
}

template <int kDim>
__global__ __launch_bounds__(kDim, (kDim == 256) ? 2 : 4)
void gqa_sparse_decode_splitk_combine_sm75_kernel(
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

static bool codec_aligned_for_gqa(OnecatKvCodec codec, const void* k_cache,
                                  const void* v_cache) {
  const uintptr_t ka = reinterpret_cast<uintptr_t>(k_cache);
  const uintptr_t va = reinterpret_cast<uintptr_t>(v_cache);
  if (codec == ONECAT_KV_FP16) return ((ka | va) & 15u) == 0u;
  if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD || codec == ONECAT_KV_FP8_E4M3) {
    return ((ka | va) & 7u) == 0u;
  }
  if (codec == ONECAT_KV_TQ4_NC) return ((ka | va) & 3u) == 0u;
  return false;
}

template <int kDim, OnecatKvCodec kCodec>
static OnecatStatus launch_sparse_codec(
    const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, float* part_o, float* part_lse, int32_t max_sp,
    int32_t pages_per_split, int32_t live_splits, cudaStream_t cu_stream) {
  const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                  static_cast<unsigned>(desc->num_kv_heads),
                  static_cast<unsigned>(live_splits));
  gqa_sparse_decode_splitk_sm75_kernel<kDim, 1, kCodec>
      <<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          static_cast<const float*>(desc->k_scales),
          static_cast<const float*>(desc->v_scales), desc->block_table,
          desc->topk_pages, desc->token_to_seq, desc->seq_lens,
          desc->query_positions, static_cast<const half*>(q_gate),
          static_cast<half*>(desc->output), part_o, part_lse, desc->num_tokens,
          desc->topk_num_pages, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->block_size, desc->softmax_scale,
          min_sparse_kv_len, max_sp, pages_per_split, live_splits);
  OnecatStatus st = check_kernel_launch("gqa_sparse_decode_splitk_sm75");
  if (st != ONECAT_OK) return st;
  if (live_splits > 1) {
    const dim3 cgrid(static_cast<unsigned>(desc->num_tokens),
                     static_cast<unsigned>(desc->num_q_heads));
    gqa_sparse_decode_splitk_combine_sm75_kernel<kDim>
        <<<cgrid, kDim, 0, cu_stream>>>(
            part_o, part_lse, desc->token_to_seq, desc->seq_lens,
            static_cast<const half*>(q_gate), static_cast<half*>(desc->output),
            desc->num_tokens, desc->num_q_heads, min_sparse_kv_len, max_sp,
            live_splits);
    return check_kernel_launch("gqa_sparse_decode_splitk_combine_sm75");
  }
  return ONECAT_OK;
}

#include "kernels/attention/gqa_decode_d512_sm75.cuh"

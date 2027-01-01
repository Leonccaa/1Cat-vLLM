// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

// ============================================================================
// 6. Volta SM70 HMMA884 Split-K GQA-Grouped Decode/Verify Kernel for D=128
//    (max_q_len in [2..8], kv_group in [1..4], max_q_len * kv_group <= 32).
//    Replaces scalar FFMA rel_paged_attn_d128_gqa_tq8_kernel on DSpark/verify:
//    packs all M = q_len * kv_group queries sharing a KV head into s_q[32][128]
//    and computes Q@K^T and P@V via native Volta HMMA.884 with exact per-row
//    causal/SWA masks, relative bias, split-K FP32 combine, gate, and sinks.
//    Tile: BM=32, BN=32, 4 warps (128 threads), SMEM ~23.6 KiB, regs <= 128,
//    lmem == 0B, 2 CTAs/SM, CUDA-Graph safe.
// ============================================================================

struct RelGqaDecodeD128Params {
  const __half* q_in;
  const __half* r_in;
  const __half* rel_proj;
  const void* k_cache;
  const void* v_cache;
  const float* k_scales;
  const float* v_scales;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* query_start_loc;
  const __half* gate;
  const __half* sinks;
  __half* output;
  float* o_part;
  float* lse_part;
  int32_t num_seqs;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t d_rel;
  int32_t rel_extent;
  int32_t block_size;
  int32_t block_size_shift;
  int32_t sliding_window;
  int32_t num_splits;
  float softmax_scale;
};

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 2) void rel_paged_attn_d128_gqa_hmma_kernel(
    RelGqaDecodeD128Params p) {
  constexpr int32_t kBM = 32;
  constexpr int32_t kBN = 32;
  constexpr int32_t kThreads = 128;
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kLn2 = 0.69314718055994530942f;

  const int32_t sk = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  if (sk >= p.num_seqs * p.num_kv_heads || split >= p.num_splits) {
    return;
  }

  const int32_t seq = sk / p.num_kv_heads;
  const int32_t kvh = sk - seq * p.num_kv_heads;
  const int32_t kv_group = p.num_q_heads / p.num_kv_heads;
  const int32_t qh_base = kvh * kv_group;

  const int32_t q_start = __ldg(p.query_start_loc + seq);
  const int32_t q_len = __ldg(p.query_start_loc + seq + 1) - q_start;
  const int32_t kv_len = __ldg(p.seq_lens + seq);
  const int32_t M = q_len * kv_group;
  if (q_len <= 0 || M <= 0 || M > kBM) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t pos_q_min = kv_len - q_len;
  const int32_t pos_q_max = kv_len - 1;
  const int32_t u_lo =
      (p.sliding_window > 0) ? max(0, pos_q_min - p.sliding_window + 1) : 0;
  const int32_t u_hi = kv_len;
  const int32_t u_span = u_hi - u_lo;

  if (u_span <= 0) {
    if (p.num_splits == 1) {
#pragma unroll 1
      for (int32_t g = tid; g < M * 16; g += kThreads) {
        const int32_t r = g >> 4;
        const int32_t c8 = g & 15;
        const int32_t tq = r / kv_group;
        const int32_t grp = r - tq * kv_group;
        const int64_t th =
            static_cast<int64_t>(q_start + tq) * p.num_q_heads + (qh_base + grp);
        __half* out_p = p.output + th * 128LL + c8 * 8;
        if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u) {
          *reinterpret_cast<uint4*>(out_p) = make_uint4(0u, 0u, 0u, 0u);
        } else {
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) out_p[j] = __float2half_rn(0.0f);
        }
      }
    } else if (tid < M) {
      const int32_t tq = tid / kv_group;
      const int32_t grp = tid - tq * kv_group;
      const int64_t th =
          static_cast<int64_t>(q_start + tq) * p.num_q_heads + (qh_base + grp);
      p.lse_part[th * p.num_splits + split] = -INFINITY;
    }
    return;
  }

  const int32_t num_tiles = (u_span + kBN - 1) / kBN;
  const int32_t tiles_per_split = (num_tiles + p.num_splits - 1) / p.num_splits;
  const int32_t k_begin = u_lo + split * tiles_per_split * kBN;
  const int32_t k_end = min(u_hi, k_begin + tiles_per_split * kBN);
  if (k_begin >= k_end) {
    if (p.num_splits > 1 && tid < M) {
      const int32_t tq = tid / kv_group;
      const int32_t grp = tid - tq * kv_group;
      const int64_t th =
          static_cast<int64_t>(q_start + tq) * p.num_q_heads + (qh_base + grp);
      p.lse_part[th * p.num_splits + split] = -INFINITY;
    }
    return;
  }

  __shared__ alignas(16) __half s_q[kBM][128];
  __shared__ alignas(16) __half s_kv[kBN][128];
  __shared__ alignas(16) __half s_p[kBM][40];
  __shared__ alignas(16) __half s_r[kBM][kMaxDRel];
  __shared__ int64_t s_slot_head[kBN];
  __shared__ float s_ks[kBN];
  __shared__ float s_vs[kBN];
  __shared__ uint8_t s_valid[kBN];
  __shared__ int32_t s_q_lo[kBM];
  __shared__ int32_t s_q_hi[kBM];
  __shared__ int32_t s_q_pos[kBM];
  __shared__ int32_t s_q_th[kBM];
  __shared__ float s_sink[kBM];

  if (tid < kBM) {
    if (tid < M) {
      const int32_t tq = tid / kv_group;
      const int32_t grp = tid - tq * kv_group;
      const int32_t pos_q = pos_q_min + tq;
      s_q_th[tid] = (q_start + tq) * p.num_q_heads + (qh_base + grp);
      s_q_pos[tid] = pos_q;
      s_q_lo[tid] =
          (p.sliding_window > 0) ? max(0, pos_q - p.sliding_window + 1) : 0;
      s_q_hi[tid] = min(kv_len, pos_q + 1);
    } else {
      s_q_th[tid] = -1;
      s_q_pos[tid] = -1;
      s_q_lo[tid] = 0;
      s_q_hi[tid] = 0;
    }
    s_sink[tid] = 1.0f;
  }
  __syncthreads();

#pragma unroll 1
  for (int32_t g = tid; g < kBM * 16; g += kThreads) {
    const int32_t r = g >> 4;
    const int32_t c8 = g & 15;
    const int32_t th = s_q_th[r];
    uint2 u_lo_w = make_uint2(0u, 0u), u_hi_w = make_uint2(0u, 0u);
    if (th >= 0) {
      const __half* qp = p.q_in + static_cast<int64_t>(th) * 128LL + c8 * 8;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qp));
        u_lo_w = make_uint2(raw.x, raw.y);
        u_hi_w = make_uint2(raw.z, raw.w);
      } else {
        const half2 h01 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h23 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h45 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h67 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        u_lo_w = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23));
        u_hi_w = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                            *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 0) * 4]) = u_lo_w;
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 1) * 4]) = u_hi_w;
  }

  const bool use_rel = (p.r_in != nullptr && p.rel_proj != nullptr &&
                        p.d_rel > 0 && p.rel_extent > 0);
  if (use_rel) {
#pragma unroll 1
    for (int32_t g = tid; g < kBM * p.d_rel; g += kThreads) {
      const int32_t r = g / p.d_rel;
      const int32_t j = g - r * p.d_rel;
      const int32_t th = s_q_th[r];
      s_r[r][j] = (th >= 0)
                      ? __ldg(p.r_in + static_cast<int64_t>(th) * p.d_rel + j)
                      : __float2half_rn(0.0f);
    }
  }
  __syncthreads();

  const bool warp_active = (warp * 8 < M);
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = warp * 8 + in_quad;
  const int32_t k_row_smem = ((lane >> 2) & 3) * 8 + in_quad;
  const float scale_log2 = p.softmax_scale * kLog2E;

  FlashOAccum<128> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX, l_e = 0.0f, m_o = -FLT_MAX, l_o = 0.0f;
  const int32_t* seq_blocks =
      p.block_table + static_cast<int64_t>(seq) * p.max_blocks_per_seq;

#pragma unroll 1
  for (int32_t kv_tile = k_begin; kv_tile < k_end; kv_tile += kBN) {
    if (tid < kBN) {
      const int32_t kv_pos = kv_tile + tid;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = 1.0f, vs = 1.0f;
      if (kv_pos < k_end) {
        int32_t logical_blk = 0, blk_off = 0;
        kv_pos_to_block_off(kv_pos, p.block_size, p.block_size_shift,
                            logical_blk, blk_off);
        const int32_t phys_blk =
            (logical_blk >= 0 && logical_blk < p.max_blocks_per_seq)
                ? __ldg(seq_blocks + logical_blk)
                : -1;
        if (phys_blk >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(phys_blk) * p.block_size + blk_off) *
                   p.num_kv_heads +
               kvh;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(p.k_scales + sh) * 128.0f;
            vs = __ldg(p.v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(p.k_scales + sh) * 256.0f;
            vs = __ldg(p.v_scales + sh) * 256.0f;
          }
        }
      }
      s_valid[tid] = valid;
      s_slot_head[tid] = sh;
      s_ks[tid] = ks * scale_log2;
      s_vs[tid] = vs;
    }
    __syncthreads();

    load_kv_chunk_to_smem<128, 128, kCodec, kThreads, false>(
        &s_kv[0][0], p.k_cache, s_slot_head, s_valid, 0, tid);
    __syncthreads();

    if (warp_active) {
      MmaTile8x32 s_acc;
      s_acc.zero();
      rel_qk_accumulate_d128(s_acc, &s_q[0][0], &s_kv[0][0], q_row_smem,
                             k_row_smem);

      const bool tile_has_rel =
          use_rel && (pos_q_max >= kv_tile) &&
          (pos_q_min - (kv_tile + kBN - 1) < p.rel_extent);
      const int32_t kv0 = kv_tile + c0 + 0, kv1 = kv_tile + c0 + 1;
      const int32_t kv4 = kv_tile + c0 + 4, kv5 = kv_tile + c0 + 5;
      const bool vld0 = (s_valid[c0 + 0] != 0u), vld1 = (s_valid[c0 + 1] != 0u);
      const bool vld4 = (s_valid[c0 + 4] != 0u), vld5 = (s_valid[c0 + 5] != 0u);
      const float ks0 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 0];
      const float ks1 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 1];
      const float ks4 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 4];
      const float ks5 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 5];

      const float alpha_e = rel_softmax_row_step<kCodec>(
          r_e, c0, s_acc.v0, s_acc.v1, s_acc.v4, s_acc.v5, kv0, kv1, kv4, kv5,
          vld0, vld1, vld4, vld5, ks0, ks1, ks4, ks5, tile_has_rel, s_q_lo,
          s_q_hi, s_q_pos, s_r, p.rel_proj, p.d_rel, p.rel_extent, s_vs, s_p,
          m_e, l_e);
      const float alpha_o = rel_softmax_row_step<kCodec>(
          r_e + 2, c0, s_acc.v2, s_acc.v3, s_acc.v6, s_acc.v7, kv0, kv1, kv4,
          kv5, vld0, vld1, vld4, vld5, ks0, ks1, ks4, ks5, tile_has_rel, s_q_lo,
          s_q_hi, s_q_pos, s_r, p.rel_proj, p.d_rel, p.rel_extent, s_vs, s_p,
          m_o, l_o);

      o_acc.scale_rows(alpha_e, alpha_o);
    }
    __syncthreads();

    load_kv_chunk_to_smem<128, 128, kCodec, kThreads, false>(
        &s_kv[0][0], p.v_cache, s_slot_head, s_valid, 0, tid);
    __syncthreads();

    if (warp_active) {
      const int32_t v_k_sub = lane & 3;
      const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
      rel_pv_accumulate_d128(o_acc, &s_p[q_row_smem][0], &s_kv[0][0],
                             pv_base_c4, v_k_sub);
    }
    __syncthreads();
  }

  const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;

  if (p.num_splits > 1) {
    if (warp_active) {
      const int32_t th_e = s_q_th[r_e];
      const int32_t th_o = s_q_th[r_e + 2];
      const bool act_e = (th_e >= 0);
      const bool act_o = (th_o >= 0);
      float* dst_e =
          act_e
              ? (p.o_part +
                 (static_cast<int64_t>(th_e) * p.num_splits + split) * 128LL)
              : nullptr;
      float* dst_o =
          act_o
              ? (p.o_part +
                 (static_cast<int64_t>(th_o) * p.num_splits + split) * 128LL)
              : nullptr;
      o_acc.store_fp32_global(dst_e, dst_o, act_e, act_o, c0, inv_l_e, inv_l_o);
      if (c0 == 0) {
        if (act_e) {
          p.lse_part[static_cast<int64_t>(th_e) * p.num_splits + split] =
              (l_e > 0.0f) ? (m_e * kLn2 + logf(l_e)) : -INFINITY;
        }
        if (act_o) {
          p.lse_part[static_cast<int64_t>(th_o) * p.num_splits + split] =
              (l_o > 0.0f) ? (m_o * kLn2 + logf(l_o)) : -INFINITY;
        }
      }
    }
    return;
  }

  if (warp_active) {
    o_acc.store_half_smem(&s_q[0][0], r_e, r_e + 2, c0, inv_l_e, inv_l_o);
    if (p.sinks != nullptr && c0 == 0) {
      const int32_t th_e = s_q_th[r_e];
      if (th_e >= 0) {
        const float lse_e = (l_e > 0.0f) ? (m_e * kLn2 + logf(l_e)) : -INFINITY;
        s_sink[r_e] = sigmoid_f32(lse_e - __half2float(__ldg(p.sinks + th_e)));
      }
      const int32_t r_o = r_e + 2;
      const int32_t th_o = s_q_th[r_o];
      if (th_o >= 0) {
        const float lse_o = (l_o > 0.0f) ? (m_o * kLn2 + logf(l_o)) : -INFINITY;
        s_sink[r_o] = sigmoid_f32(lse_o - __half2float(__ldg(p.sinks + th_o)));
      }
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int32_t g = tid; g < kBM * 16; g += kThreads) {
    const int32_t r = g >> 4;
    const int32_t c8 = g & 15;
    const int32_t th = s_q_th[r];
    if (th >= 0) {
      const int64_t base_off = static_cast<int64_t>(th) * 128LL + c8 * 8;
      __half* out_p = p.output + base_off;
      if (p.gate == nullptr && p.sinks == nullptr) {
        const uint4 val = *reinterpret_cast<const uint4*>(&s_q[r][c8 * 8]);
        if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u) {
          *reinterpret_cast<uint4*>(out_p) = val;
        } else {
          const __half* sh = reinterpret_cast<const __half*>(&val);
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) out_p[j] = sh[j];
        }
      } else {
        const float sk_val = s_sink[r];
        const __half* src_h = &s_q[r][c8 * 8];
        const __half* gate_p = p.gate ? (p.gate + base_off) : nullptr;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          float v = __half2float(src_h[j]) * sk_val;
          if (gate_p != nullptr) {
            v *= sigmoid_f32(__half2float(__ldg(gate_p + j)));
          }
          out_p[j] = __float2half_rn(v);
        }
      }
    }
  }
}

inline OnecatStatus launch_rel_gqa_hmma(const OnecatRelPagedAttnDesc* desc,
                                        float* o_part, float* lse_part,
                                        int32_t block_shift, int32_t num_splits,
                                        cudaStream_t cu_stream) {
  RelGqaDecodeD128Params p{};
  p.q_in = static_cast<const __half*>(desc->q);
  p.r_in = static_cast<const __half*>(desc->r);
  p.rel_proj = static_cast<const __half*>(desc->rel_logits_proj);
  p.k_cache = desc->k_cache;
  p.v_cache = desc->v_cache;
  p.k_scales = desc->k_scales;
  p.v_scales = desc->v_scales;
  p.block_table = desc->block_table;
  p.seq_lens = desc->seq_lens;
  p.query_start_loc = desc->query_start_loc;
  p.gate = static_cast<const __half*>(desc->gate);
  p.sinks = static_cast<const __half*>(desc->sinks);
  p.output = static_cast<__half*>(desc->output);
  p.o_part = o_part;
  p.lse_part = lse_part;
  p.num_seqs = desc->num_seqs;
  p.max_blocks_per_seq = desc->max_blocks_per_seq;
  p.num_q_heads = desc->num_q_heads;
  p.num_kv_heads = desc->num_kv_heads;
  p.d_rel = desc->d_rel;
  p.rel_extent = desc->rel_extent;
  p.block_size = desc->block_size;
  p.block_size_shift = block_shift;
  p.sliding_window = desc->sliding_window;
  p.num_splits = num_splits;
  p.softmax_scale = desc->softmax_scale;

  const dim3 grid(static_cast<uint32_t>(desc->num_seqs * desc->num_kv_heads),
                  static_cast<uint32_t>(num_splits));
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      rel_paged_attn_d128_gqa_hmma_kernel<ONECAT_KV_FP16>
          <<<grid, 128, 0, cu_stream>>>(p);
      break;
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      rel_paged_attn_d128_gqa_hmma_kernel<ONECAT_KV_INT8_PER_TOKEN_HEAD>
          <<<grid, 128, 0, cu_stream>>>(p);
      break;
    case ONECAT_KV_FP8_E4M3:
      rel_paged_attn_d128_gqa_hmma_kernel<ONECAT_KV_FP8_E4M3>
          <<<grid, 128, 0, cu_stream>>>(p);
      break;
    default:
      onecat::detail::set_last_error(
          "onecat_rel_paged_attention(gqa_hmma): unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
  return check_kernel_launch("rel_paged_attn_d128_gqa_hmma_kernel");
}


OnecatStatus dispatch_rel_gqa_hmma_decode(
    const OnecatRelPagedAttnDesc* desc, int32_t target_dev,
    OnecatStream stream, cudaStream_t cu_stream, int32_t block_shift,
    int32_t total_th, const __half* g_h, const __half* sk_h, __half* out_h) {
  int32_t stream_sms = 0;
  const OnecatStatus sms_st = onecat::comm::query_onecat_stream_sm_count(
      target_dev, stream, &stream_sms);
  if (sms_st != ONECAT_OK) {
    return sms_st;
  }
  if (stream_sms <= 0) {
    onecat::detail::set_last_error(
        "onecat_rel_paged_attention: nonpositive stream SM count");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t gqa_splits = 1;
  if (desc->workspace != nullptr && desc->workspace_bytes > 0) {
    const int32_t eff_kv =
        (desc->sliding_window > 0)
            ? std::min<int32_t>(desc->max_kv_len,
                                desc->sliding_window + desc->max_q_len)
            : desc->max_kv_len;
    if (eff_kv > 128) {
      const int32_t base_ctas = desc->num_seqs * desc->num_kv_heads;
      const int32_t target_ctas = stream_sms * 2;
      const int32_t by_sm = (base_ctas > 0 && target_ctas > base_ctas)
                                ? (target_ctas / base_ctas)
                                : 1;
      const int32_t min_kv_per_split = (base_ctas <= 4) ? 32 : 64;
      const int32_t by_len = std::max<int32_t>(1, eff_kv / min_kv_per_split);
      const int32_t want =
          std::min<int32_t>(stream_sms, std::min<int32_t>(by_sm, by_len));
      const size_t per_split_bytes =
          static_cast<size_t>(total_th) * (128u + 1u) * sizeof(float);
      const int32_t max_fit =
          (per_split_bytes > 0)
              ? static_cast<int32_t>(
                    (desc->workspace_bytes > 512u
                         ? desc->workspace_bytes - 512u
                         : 0u) /
                    per_split_bytes)
              : 1;
      gqa_splits = std::max<int32_t>(1, std::min<int32_t>(want, max_fit));
    }
  }
  float* gqa_o_part = nullptr;
  float* gqa_lse_part = nullptr;
  if (gqa_splits > 1) {
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    const size_t o_bytes = onecat::sm70::align_up_size(
        static_cast<size_t>(total_th) * gqa_splits * 128u * sizeof(float),
        256u);
    gqa_o_part = reinterpret_cast<float*>(ws);
    gqa_lse_part = reinterpret_cast<float*>(ws + o_bytes);
  }
  OnecatStatus st = launch_rel_gqa_hmma(desc, gqa_o_part, gqa_lse_part,
                                        block_shift, gqa_splits, cu_stream);
  if (st != ONECAT_OK) {
    return st;
  }
  if (gqa_splits > 1) {
    rel_paged_attn_combine_d128_kernel<<<static_cast<uint32_t>(total_th),
                                         128, 0, cu_stream>>>(
        gqa_o_part, gqa_lse_part, g_h, sk_h, out_h, total_th, gqa_splits);
    return check_kernel_launch("rel_paged_attn_combine_d128_kernel");
  }
  return ONECAT_OK;
}

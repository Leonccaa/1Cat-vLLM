// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 m16n8k8 TensorCore GQA-16 Split-K Decode (D=128).
// Q[16x128] held in SMEM (4 KiB) + single-buffered register-prefetched KV tiles
// (8.7 KiB) -> 13 KiB total SMEM (4 CTAs/SM <= 64 KiB) and <= 128 regs (lmem == 0B).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, shared <= 64 KiB.
#pragma once

template <bool kIsQsaMode, OnecatKvCodec kCodec, bool kRowWindow>
__global__ __launch_bounds__(64, 4) void gqa_decode_tc_d128_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tok_to_seq_or_qstart,
    const int32_t* __restrict__ query_positions, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, int32_t max_dense_kv_len,
    float softmax_scale, bool is_causal, int32_t max_splits) {
  constexpr int kDim = 128;
  constexpr int kTile = 16;    // 2 warps x 8 tokens/warp
  constexpr int kStride = 136; // +8 halves bank-conflict-free padding
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;

  // Union keeps total SMEM <= 16.5 KiB (3-4 CTAs/SM on SM75 64 KiB!) and
  // keeps Q in SMEM so register usage drops from ~155 -> <= 120 regs!
  union SmemUnion {
    struct {
      alignas(16) half q[16][kStride];      // 4,352 B
      alignas(16) half k[kTile][kStride];   // 4,352 B
      alignas(16) half v[kTile][kStride];   // 4,352 B
      float ks[kTile];                      // 64 B
      float vs[kTile];                      // 64 B
    } kv;
    struct {
      float o[2][16][kDim];                 // 16,384 B
      float m[2][16];                       // 128 B
      float l[2][16];                       // 128 B
    } merge;
  };
  static_assert(sizeof(SmemUnion) <= 16896u,
                "gqa_decode_tc_d128_sm75 SMEM must fit 3+ CTAs/SM <= 64 KiB");
  __shared__ SmemUnion sm;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;

  int32_t seq_idx = 0, kv_start = 0, kv_end = 0;
  if (!resolve_kv_window<kIsQsaMode, kRowWindow>(tok, seq_lens, tok_to_seq_or_qstart,
                                     query_positions, num_seqs, sliding_window,
                                     max_dense_kv_len, is_causal, seq_idx,
                                     kv_start, kv_end)) {
    return;
  }

  const int32_t kv_span = max(0, kv_end - kv_start);
  const int32_t live_splits = gqa_active_splits(kv_span, max_splits);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;

  if (kv_span == 0) {
    if (sp == 0) {
      for (int32_t h = warp; h < gqa_ratio; h += 2) {
        const size_t qh =
            static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + h;
        *reinterpret_cast<uint2*>(output + qh * kDim + lane * 4) =
            make_uint2(0u, 0u);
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
      if (tid < gqa_ratio) {
        const size_t qh =
            static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + tid;
        part_lse[qh * max_splits + sp] = kNegInf;
      }
      return;
    }
  }

  // Stage Q[16 x 128] scaled by softmax_scale * log2(e) once into SMEM.
  const int32_t t_base = tid >> 4;  // 0..3
  const int32_t v_col = tid & 15;   // 0..15 -> col = v_col * 8
  const int32_t col = v_col * 8;
  const float q_scale = softmax_scale * kLog2e;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t h = t_base + it * 4;
    if (h < gqa_ratio) {
      const size_t qh =
          static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + h;
      const uint4 raw =
          __ldg(reinterpret_cast<const uint4*>(q + qh * kDim + col));
      const half2* h2 = reinterpret_cast<const half2*>(&raw);
      uint4 scaled;
      half2* sh2 = reinterpret_cast<half2*>(&scaled);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        sh2[i] = __float22half2_rn(make_float2(f.x * q_scale, f.y * q_scale));
      }
      *reinterpret_cast<uint4*>(&sm.kv.q[h][col]) = scaled;
    } else {
      *reinterpret_cast<uint4*>(&sm.kv.q[h][col]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  float o[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f;
    o[db][1] = 0.0f;
    o[db][2] = 0.0f;
    o[db][3] = 0.0f;
  }
  float m0 = kNegInf, l0 = 0.0f;
  float m1 = kNegInf, l1 = 0.0f;

  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
  const int32_t bs_mask = block_size - 1;

  const int32_t tok_cnt = pos_end - pos_beg;
  const int32_t n_tiles = (tok_cnt + kTile - 1) / kTile;

  auto prefetch_tile_regs = [&](int32_t tile_idx, uint4 pk[4], uint4 pv[4],
                                float pks[4], float pvs[4]) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t row = t_base + it * 4;
      const int32_t pos = pos_beg + tile_idx * kTile + row;
      if (pos < pos_end) {
        const int32_t bidx = bs_pow2 ? (pos >> bs_shift) : (pos / block_size);
        const int32_t boff = bs_pow2 ? (pos & bs_mask) : (pos % block_size);
        const int32_t blk = __ldg(bt + bidx);
        const size_t th_idx =
            (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads + kvh;
        pk[it] = fetch_kv_vec8_streaming<kCodec>(k_cache, th_idx, col, kDim);
        pv[it] = fetch_kv_vec8_streaming<kCodec>(v_cache, th_idx, col, kDim);
        if constexpr (kCodec != ONECAT_KV_FP16) {
          if (v_col == 0) {
            pks[it] = fetch_kv_scale<kCodec>(k_scales, th_idx);
            pvs[it] = fetch_kv_scale<kCodec>(v_scales, th_idx);
          }
        }
      }
    }
  };

  auto commit_tile_smem = [&](const uint4 pk[4], const uint4 pv[4],
                              const float pks[4], const float pvs[4]) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t row = t_base + it * 4;
      *reinterpret_cast<uint4*>(&sm.kv.k[row][col]) = pk[it];
      *reinterpret_cast<uint4*>(&sm.kv.v[row][col]) = pv[it];
      if constexpr (kCodec != ONECAT_KV_FP16) {
        if (v_col == 0) {
          sm.kv.ks[row] = pks[it];
          sm.kv.vs[row] = pvs[it];
        }
      }
    }
  };

  uint4 pk[4], pv[4];
  float pks[4], pvs[4];
  prefetch_tile_regs(0, pk, pv, pks, pvs);
  commit_tile_smem(pk, pv, pks, pvs);
  __syncthreads();

  const int32_t tok0 = warp * 8;
  const half* q_row0 = sm.kv.q[g];
  const half* q_row1 = sm.kv.q[g + 8];

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    if (ti + 1 < n_tiles) {
      prefetch_tile_regs(ti + 1, pk, pv, pks, pvs);
    }

    const int32_t t_lim = min(kTile, pos_end - (pos_beg + ti * kTile));
    if (tok0 < t_lim) {
      const int32_t k_row = tok0 + g;
      const bool k_ok = (k_row < t_lim);
      const half* k_ptr = sm.kv.k[k_ok ? k_row : tok0];

      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int32_t ko = kb * 16 + t * 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_row0 + ko);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_row1 + ko);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_row0 + ko + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_row1 + ko + 8);
        const uint32_t k0 =
            k_ok ? *reinterpret_cast<const uint32_t*>(k_ptr + ko) : 0u;
        const uint32_t k1 =
            k_ok ? *reinterpret_cast<const uint32_t*>(k_ptr + ko + 8) : 0u;
        onecat::sm75::mma_m16n8k8_pair_f16_f32(s0, s1, s2, s3, a0, a1, a2, a3,
                                               k0, k1);
      }

      const int32_t r_even = tok0 + 2 * t;
      const int32_t r_odd = r_even + 1;
      const bool e_ok = (r_even < t_lim);
      const bool o_ok = (r_odd < t_lim);
      if constexpr (kCodec != ONECAT_KV_FP16) {
        const float kse = e_ok ? sm.kv.ks[r_even] : 0.0f;
        const float kso = o_ok ? sm.kv.ks[r_odd] : 0.0f;
        s0 *= kse;
        s2 *= kse;
        s1 *= kso;
        s3 *= kso;
      }
      if (!e_ok) {
        s0 = kNegInf;
        s2 = kNegInf;
      }
      if (!o_ok) {
        s1 = kNegInf;
        s3 = kNegInf;
      }

      float mb0 = fmaxf(s0, s1);
      mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
      mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
      const float mn0 = fmaxf(m0, mb0);
      const float eo0 =
          (m0 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(m0 - mn0) : 0.0f;
      float p0 = (s0 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(s0 - mn0)
                                       : 0.0f;
      float p1 = (s1 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(s1 - mn0)
                                       : 0.0f;
      float la0 = p0 + p1;
      la0 += __shfl_xor_sync(0xffffffffu, la0, 1);
      la0 += __shfl_xor_sync(0xffffffffu, la0, 2);
      l0 = l0 * eo0 + la0;
      m0 = mn0;

      float mb1 = fmaxf(s2, s3);
      mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
      mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));
      const float mn1 = fmaxf(m1, mb1);
      const float eo1 =
          (m1 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(m1 - mn1) : 0.0f;
      float p2 = (s2 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(s2 - mn1)
                                       : 0.0f;
      float p3 = (s3 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(s3 - mn1)
                                       : 0.0f;
      float la1 = p2 + p3;
      la1 += __shfl_xor_sync(0xffffffffu, la1, 1);
      la1 += __shfl_xor_sync(0xffffffffu, la1, 2);
      l1 = l1 * eo1 + la1;
      m1 = mn1;

      if constexpr (kCodec != ONECAT_KV_FP16) {
        const float vse = e_ok ? sm.kv.vs[r_even] : 0.0f;
        const float vso = o_ok ? sm.kv.vs[r_odd] : 0.0f;
        p0 *= vse;
        p2 *= vse;
        p1 *= vso;
        p3 *= vso;
      }

      const half2 ph0 = __float22half2_rn(make_float2(p0, p1));
      const half2 ph1 = __float22half2_rn(make_float2(p2, p3));
      const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&ph0);
      const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&ph1);

      const half* ve_ptr = sm.kv.v[e_ok ? r_even : tok0];
      const half* vo_ptr = sm.kv.v[o_ok ? r_odd : tok0];
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        o[db][0] *= eo0;
        o[db][1] *= eo0;
        o[db][2] *= eo1;
        o[db][3] *= eo1;
        const int32_t d_col = db * 8 + g;
        const half vh0 = e_ok ? ve_ptr[d_col] : __float2half(0.0f);
        const half vh1 = o_ok ? vo_ptr[d_col] : __float2half(0.0f);
        const half2 vpack = __halves2half2(vh0, vh1);
        const uint32_t vb = *reinterpret_cast<const uint32_t*>(&vpack);
        onecat::sm75::mma_m16n8k8_f16_f32(o[db][0], o[db][1], o[db][2],
                                          o[db][3], pa0, pa1, vb);
      }
    }

    if (ti + 1 < n_tiles) {
      __syncthreads();
      commit_tile_smem(pk, pv, pks, pvs);
      __syncthreads();
    }
  }

  __syncthreads();
  const bool h0_ok = (g < gqa_ratio);
  const bool h1_ok = (g + 8 < gqa_ratio);
  if (h0_ok) {
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      sm.merge.o[warp][g][db * 8 + 2 * t] = o[db][0];
      sm.merge.o[warp][g][db * 8 + 2 * t + 1] = o[db][1];
    }
    if (t == 0) {
      sm.merge.m[warp][g] = m0;
      sm.merge.l[warp][g] = l0;
    }
  }
  if (h1_ok) {
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      sm.merge.o[warp][g + 8][db * 8 + 2 * t] = o[db][2];
      sm.merge.o[warp][g + 8][db * 8 + 2 * t + 1] = o[db][3];
    }
    if (t == 0) {
      sm.merge.m[warp][g + 8] = m1;
      sm.merge.l[warp][g + 8] = l1;
    }
  }
  __syncthreads();

  for (int32_t h = 0; h < gqa_ratio; ++h) {
    const float mw0 = sm.merge.m[0][h];
    const float lw0 = sm.merge.l[0][h];
    const float mw1 = sm.merge.m[1][h];
    const float lw1 = sm.merge.l[1][h];
    const float mt = fmaxf(mw0, mw1);
    const float w0 =
        (mw0 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(mw0 - mt) : 0.0f;
    const float w1 =
        (mw1 > kNegInf * 0.5f) ? onecat::sm75::fast_exp2_f32(mw1 - mt) : 0.0f;
    const float lt = lw0 * w0 + lw1 * w1;
    const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    const size_t qh =
        static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + h;

    const int32_t d0 = tid * 2;
    const float v0 =
        (sm.merge.o[0][h][d0] * w0 + sm.merge.o[1][h][d0] * w1) * inv_l;
    const float v1 =
        (sm.merge.o[0][h][d0 + 1] * w0 + sm.merge.o[1][h][d0 + 1] * w1) * inv_l;

    if (live_splits == 1) {
      half* out_ptr = output + qh * kDim + d0;
      const half* g_ptr = (gate != nullptr) ? (gate + qh * kDim + d0) : nullptr;
      out_ptr[0] = (g_ptr != nullptr)
                       ? paged_attn_apply_gate_f32(v0, __ldg(g_ptr + 0))
                       : __float2half(v0);
      out_ptr[1] = (g_ptr != nullptr)
                       ? paged_attn_apply_gate_f32(v1, __ldg(g_ptr + 1))
                       : __float2half(v1);
    } else {
      const size_t slot = qh * max_splits + sp;
      if (tid == 0) {
        part_lse[slot] = (lt > 0.0f) ? (mt * kLn2 + __logf(lt)) : kNegInf;
      }
      float* po = part_o + slot * kDim + d0;
      po[0] = v0;
      po[1] = v1;
    }
  }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 General FA2 Prefill (D=64/128/256, FP16/FP8/INT8/TQ4/NVFP4).
// Included inside anonymous namespace of flash_prefill_sm75.cu.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.
#pragma once

// ============================================================================
// 3. General FA2 Prefill (D=64 FP16/Quant & D=128/256 FP8/INT8/TQ4 & Any BS)
//    All SMEM <= 54.0 KiB <= 64 KiB on SM75!
// ============================================================================

template <int HEAD_DIM, int kBr, int kBc, int kMw, int kDw>
struct __align__(16) Fa2GenSmemSm75 {
  static constexpr int kVecsD = HEAD_DIM / 8;
  uint4 s_q[kBr * kVecsD];
  union {
    uint4 s_kv[kBc * kVecsD];
    float s_part[(kDw > 1) ? (kBr * kBc) : 1];
  };
  uint4 s_p[(kDw > 1) ? (kBr * (kBc / 8)) : 1];
  float s_so[(kDw > 1) ? kBr : 1];
  float s_invl[(kDw > 1) ? kBr : 1];
  int32_t s_blk[kBc];
  int32_t s_boff[kBc];
};
static_assert(sizeof(Fa2GenSmemSm75<64, 64, 64, 4, 1>) <= kSm75MaxSharedBytes);
static_assert(sizeof(Fa2GenSmemSm75<128, 64, 32, 4, 1>) <= kSm75MaxSharedBytes);
static_assert(sizeof(Fa2GenSmemSm75<256, 64, 32, 4, 2>) <= kSm75MaxSharedBytes);

template <int HEAD_DIM, int kBr, int kBc, int kMw, int kDw, bool Fp16Kv,
          bool kBoundAhead>
__global__ __launch_bounds__(kMw * kDw * 32, (kDw == 1) ? 2 : 1)
void flash_prefill_fa2_gen_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t sliding_window, float softmax_scale, OnecatKvCodec codec,
    bool is_causal) {
  constexpr int kVecsD = HEAD_DIM / 8;
  constexpr int kThreads = kMw * kDw * 32;
  constexpr int kDPerWarp = HEAD_DIM / kDw;
  constexpr int kOBlocks = kDPerWarp / 8;
  constexpr int kSBlocks = kBc / 8;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm =
      *reinterpret_cast<Fa2GenSmemSm75<HEAD_DIM, kBr, kBc, kMw, kDw>*>(raw_smem);

  const int32_t q_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
  if (seq_idx >= num_seqs || qh >= num_q_heads) return;

  const int32_t q_start = __ldg(query_start_loc + seq_idx);
  const int32_t q_end = __ldg(query_start_loc + seq_idx + 1);
  const int32_t q_len = q_end - q_start;
  const int32_t q_row0 = q_tile * kBr;
  if (q_row0 >= q_len) return;
  const int32_t q_rows = min(kBr, q_len - q_row0);

  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  const int32_t kv_base_pos = seq_len - q_len;
  const int32_t max_kv_end =
      is_causal ? min(seq_len, kv_base_pos + q_row0 + q_rows) : seq_len;
  const int32_t min_kv_start =
      (sliding_window > 0 && (kv_base_pos + q_row0 + 1) > sliding_window)
          ? (kv_base_pos + q_row0 + 1 - sliding_window)
          : 0;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = warp / kDw;
  const int32_t dw = warp % kDw;
  const int32_t d_slice0 = dw * kDPerWarp;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const float log2_scale = softmax_scale * kLog2E;

#pragma unroll 1
  for (int v = tid; v < kBr * kVecsD; v += kThreads) {
    const int r = v / kVecsD;
    const int c8 = v % kVecsD;
    const uint4 qv =
        (r < q_rows)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q + (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads +
                       qh) *
                          HEAD_DIM +
                  c8 * 8))
            : make_uint4(0u, 0u, 0u, 0u);
    sm.s_q[swiz_idx8<kVecsD>(r, c8)] = qv;
  }
  __syncthreads();

  float o[kOBlocks][4];
#pragma unroll
  for (int db = 0; db < kOBlocks; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;
  const int32_t r0 = mw * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t my_r = (dw == 0) ? r0 : r1;
  const int32_t peer_r = (dw == 0) ? r1 : r0;

  auto load_kv_tile = [&](int32_t kv_cnt, const void* cache,
                          const float* scales) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (int v = tid; v < kBc * kVecsD; v += kThreads) {
      const int c = v / kVecsD;
      const int c8 = v % kVecsD;
      uint4 out_v = z4;
      if (c < kv_cnt) {
        const size_t th_idx =
            (static_cast<size_t>(sm.s_blk[c]) * block_size + sm.s_boff[c]) *
                num_kv_heads +
            kvh;
        if constexpr (Fp16Kv) {
          out_v = ld_global_cs_u4(
              static_cast<const half*>(cache) + th_idx * HEAD_DIM + c8 * 8);
        } else {
          out_v = load_kv_vec8_nonfp16(cache, scales, th_idx, c8, HEAD_DIM,
                                       codec);
        }
      }
      sm.s_kv[swiz_idx8<kVecsD>(c, c8)] = out_v;
    }
  };

  for (int32_t kv0 = min_kv_start; kv0 < max_kv_end; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, max_kv_end - kv0);
    if (tid < kBc) {
      if (tid < kv_cnt) {
        const int32_t pos = kv0 + tid;
        sm.s_blk[tid] = __ldg(bt + pos / block_size);
        sm.s_boff[tid] = pos % block_size;
      } else {
        sm.s_blk[tid] = 0;
        sm.s_boff[tid] = 0;
      }
    }
    __syncthreads();

    load_kv_tile(kv_cnt, k_cache, k_scales);
    __syncthreads();

    float s[kSBlocks][4];
#pragma unroll
    for (int nb = 0; nb < kSBlocks; ++nb) {
      s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
    }
#pragma unroll 1
    for (int dk = 0; dk < kDPerWarp; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = ldmatrix_x4_nv<false>(smem_u32_addr(
          &sm.s_q[swiz_idx8<kVecsD>(mw * 16 + (lane & 15),
                                    c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < kSBlocks; nb += 2) {
        const uint4 kb = ldmatrix_x4_nv<false>(smem_u32_addr(
            &sm.s_kv[swiz_idx8<kVecsD>(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                                       c8_base + ((lane >> 3) & 1))]));
        mma_m16n8k8_pair_nv(s[nb][0], s[nb][1], s[nb][2], s[nb][3], qa.x, qa.y,
                            qa.z, qa.w, kb.x, kb.y);
        mma_m16n8k8_pair_nv(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2],
                            s[nb + 1][3], qa.x, qa.y, qa.z, qa.w, kb.z, kb.w);
      }
    }

    float so0 = 1.0f, so1 = 1.0f;
    uint32_t p_frags[(kDw == 1) ? (kBc / 16) : 1][4];

    if constexpr (kDw == 1) {
      const bool no_mask =
          (kv_cnt == kBc) &&
          (!is_causal || (kv0 + kBc - 1 <= kv_base_pos + q_row0)) &&
          (!kBoundAhead ||
           kv0 + kBc <= kv_base_pos + q_row0 + sliding_window) &&
          (sliding_window <= 0 ||
           kv0 >= kv_base_pos + q_row0 + q_rows - sliding_window);
      float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
      for (int nb = 0; nb < kSBlocks; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (no_mask) {
          s[nb][0] *= log2_scale; s[nb][1] *= log2_scale;
          s[nb][2] *= log2_scale; s[nb][3] *= log2_scale;
        } else {
          const int q_pos0 = kv_base_pos + q_row0 + r0;
          const int q_pos1 = q_pos0 + 8;
          const int min_k0 = (sliding_window > 0 && (q_pos0 + 1) > sliding_window)
                                 ? (q_pos0 + 1 - sliding_window)
                                 : 0;
          const int min_k1 = (sliding_window > 0 && (q_pos1 + 1) > sliding_window)
                                 ? (q_pos1 + 1 - sliding_window)
                                 : 0;
          const int p0 = kv0 + c0;
          const int p1 = kv0 + c1;
          s[nb][0] = ((c0 < kv_cnt) && (p0 >= min_k0) &&
                      (!is_causal || p0 <= q_pos0) &&
                      (!kBoundAhead || p0 < q_pos0 + sliding_window))
                         ? (s[nb][0] * log2_scale)
                         : kNegInf;
          s[nb][1] = ((c1 < kv_cnt) && (p1 >= min_k0) &&
                      (!is_causal || p1 <= q_pos0) &&
                      (!kBoundAhead || p1 < q_pos0 + sliding_window))
                         ? (s[nb][1] * log2_scale)
                         : kNegInf;
          s[nb][2] = ((c0 < kv_cnt) && (p0 >= min_k1) &&
                      (!is_causal || p0 <= q_pos1) &&
                      (!kBoundAhead || p0 < q_pos1 + sliding_window))
                         ? (s[nb][2] * log2_scale)
                         : kNegInf;
          s[nb][3] = ((c1 < kv_cnt) && (p1 >= min_k1) &&
                      (!is_causal || p1 <= q_pos1) &&
                      (!kBoundAhead || p1 < q_pos1 + sliding_window))
                         ? (s[nb][3] * log2_scale)
                         : kNegInf;
        }
        rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
        rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float nm0 = fmaxf(m0, rm0);
      const float nm1 = fmaxf(m1, rm1);
      const float nm0_s = (nm0 > -1e30f) ? nm0 : 0.0f;
      const float nm1_s = (nm1 > -1e30f) ? nm1 : 0.0f;
      so0 = fast_exp2_f32(m0 - nm0_s);
      so1 = fast_exp2_f32(m1 - nm1_s);
      l0 *= so0;
      l1 *= so1;

      float pl0 = 0.0f, pl1 = 0.0f;
#pragma unroll
      for (int nb = 0; nb < kSBlocks; ++nb) {
        s[nb][0] = fast_exp2_f32(s[nb][0] - nm0_s);
        s[nb][1] = fast_exp2_f32(s[nb][1] - nm0_s);
        s[nb][2] = fast_exp2_f32(s[nb][2] - nm1_s);
        s[nb][3] = fast_exp2_f32(s[nb][3] - nm1_s);
        pl0 += s[nb][0] + s[nb][1];
        pl1 += s[nb][2] + s[nb][3];
      }
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
      pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
      pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
      l0 += pl0;
      l1 += pl1;
      m0 = nm0;
      m1 = nm1;

#pragma unroll
      for (int kb = 0; kb < kBc / 16; ++kb) {
        p_frags[kb][0] = pack_f2h2(s[kb * 2 + 0][0], s[kb * 2 + 0][1]);
        p_frags[kb][1] = pack_f2h2(s[kb * 2 + 0][2], s[kb * 2 + 0][3]);
        p_frags[kb][2] = pack_f2h2(s[kb * 2 + 1][0], s[kb * 2 + 1][1]);
        p_frags[kb][3] = pack_f2h2(s[kb * 2 + 1][2], s[kb * 2 + 1][3]);
      }
      __syncthreads();
    } else {
      __syncthreads();
#pragma unroll
      for (int nb = 0; nb < kSBlocks; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        sm.s_part[peer_r * kBc + c0 + 0] = (dw == 0) ? s[nb][2] : s[nb][0];
        sm.s_part[peer_r * kBc + c0 + 1] = (dw == 0) ? s[nb][3] : s[nb][1];
      }
      __syncthreads();

      const bool no_mask =
          (kv_cnt == kBc) &&
          (!is_causal || (kv0 + kBc - 1 <= kv_base_pos + q_row0)) &&
          (!kBoundAhead ||
           kv0 + kBc <= kv_base_pos + q_row0 + sliding_window) &&
          (sliding_window <= 0 ||
           kv0 >= kv_base_pos + q_row0 + q_rows - sliding_window);
      const int qp = kv_base_pos + q_row0 + my_r;
      const int mk = (sliding_window > 0 && (qp + 1) > sliding_window)
                         ? (qp + 1 - sliding_window)
                         : 0;
      float rm = kNegInf;
#pragma unroll
      for (int nb = 0; nb < kSBlocks; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        const int c1 = c0 + 1;
        const float x0 =
            ((dw == 0) ? s[nb][0] : s[nb][2]) + sm.s_part[my_r * kBc + c0];
        const float x1 =
            ((dw == 0) ? s[nb][1] : s[nb][3]) + sm.s_part[my_r * kBc + c1];
        if (no_mask) {
          s[nb][0] = x0 * log2_scale;
          s[nb][1] = x1 * log2_scale;
        } else {
          const int p0 = kv0 + c0;
          const int p1 = kv0 + c1;
          s[nb][0] = ((c0 < kv_cnt) && (p0 >= mk) &&
                      (!is_causal || p0 <= qp) &&
                      (!kBoundAhead || p0 < qp + sliding_window))
                         ? (x0 * log2_scale)
                         : kNegInf;
          s[nb][1] = ((c1 < kv_cnt) && (p1 >= mk) &&
                      (!is_causal || p1 <= qp) &&
                      (!kBoundAhead || p1 < qp + sliding_window))
                         ? (x1 * log2_scale)
                         : kNegInf;
        }
        rm = fmaxf(rm, fmaxf(s[nb][0], s[nb][1]));
      }
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));

      const float nm = fmaxf(m0, rm);
      const float so =
          (m0 > -1e30f && nm > -1e30f) ? fast_exp2_f32(m0 - nm) : 0.0f;
      l0 *= so;
      float pl = 0.0f;
#pragma unroll
      for (int nb = 0; nb < kSBlocks; ++nb) {
        const float e0 =
            (s[nb][0] > -1e30f) ? fast_exp2_f32(s[nb][0] - nm) : 0.0f;
        const float e1 =
            (s[nb][1] > -1e30f) ? fast_exp2_f32(s[nb][1] - nm) : 0.0f;
        pl += e0 + e1;
        half* p_row = reinterpret_cast<half*>(&sm.s_p[swiz4(my_r, nb)]);
        *reinterpret_cast<half2*>(p_row + 2 * t) = __floats2half2_rn(e0, e1);
      }
      pl += __shfl_xor_sync(0xffffffffu, pl, 1);
      pl += __shfl_xor_sync(0xffffffffu, pl, 2);
      l0 += pl;
      m0 = nm;
      if (t == 0) sm.s_so[my_r] = so;
      __syncthreads();
      so0 = sm.s_so[r0];
      so1 = sm.s_so[r1];
    }

    // Load V tile into s_kv
    load_kv_tile(kv_cnt, v_cache, v_scales);
    __syncthreads();

#pragma unroll
    for (int db = 0; db < kOBlocks; ++db) {
      o[db][0] *= so0; o[db][1] *= so0;
      o[db][2] *= so1; o[db][3] *= so1;
    }

#pragma unroll
    for (int kb = 0; kb < kBc / 16; ++kb) {
      const int kv_k = kb * 16;
      uint32_t pa0, pa1, pa2, pa3;
      if constexpr (kDw == 1) {
        pa0 = p_frags[kb][0]; pa1 = p_frags[kb][1];
        pa2 = p_frags[kb][2]; pa3 = p_frags[kb][3];
      } else {
        const uint4 pa = ldmatrix_x4_nv<false>(smem_u32_addr(
            &sm.s_p[swiz4(mw * 16 + (lane & 15), kb * 2 + (lane >> 4))]));
        pa0 = pa.x; pa1 = pa.y; pa2 = pa.z; pa3 = pa.w;
      }
#pragma unroll
      for (int db = 0; db < kOBlocks; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = ldmatrix_x4_nv<true>(smem_u32_addr(
            &sm.s_kv[swiz_idx8<kVecsD>(kv_k + (lane & 15),
                                       c8_base + (lane >> 4))]));
        mma_m16n8k8_pair_nv(o[db][0], o[db][1], o[db][2], o[db][3], pa0, pa1,
                            pa2, pa3, vb.x, vb.y);
        mma_m16n8k8_pair_nv(o[db + 1][0], o[db + 1][1], o[db + 1][2],
                            o[db + 1][3], pa0, pa1, pa2, pa3, vb.z, vb.w);
      }
    }
    __syncthreads();
  }

  float inv_l0, inv_l1;
  if constexpr (kDw == 1) {
    inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  } else {
    if (t == 0) sm.s_invl[my_r] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    __syncthreads();
    inv_l0 = sm.s_invl[r0];
    inv_l1 = sm.s_invl[r1];
  }

  const bool r0_ok = (r0 < q_rows);
  const bool r1_ok = (r1 < q_rows);
  const size_t base0 =
      r0_ok ? (static_cast<size_t>(q_start + q_row0 + r0) * num_q_heads + qh) *
                  HEAD_DIM
            : 0u;
  const size_t base1 =
      r1_ok ? (static_cast<size_t>(q_start + q_row0 + r1) * num_q_heads + qh) *
                  HEAD_DIM
            : 0u;
#pragma unroll
  for (int db = 0; db < kOBlocks; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    if (r0_ok) {
      const float v0 = o[db][0] * inv_l0;
      const float v1 = o[db][1] * inv_l0;
      if (gate != nullptr) {
        const half2 gh =
            __ldg(reinterpret_cast<const half2*>(gate + base0 + d0));
        *reinterpret_cast<half2*>(output + base0 + d0) =
            __halves2half2(apply_gate_fa2(v0, gh.x), apply_gate_fa2(v1, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base0 + d0) =
            __floats2half2_rn(v0, v1);
      }
    }
    if (r1_ok) {
      const float v2 = o[db][2] * inv_l1;
      const float v3 = o[db][3] * inv_l1;
      if (gate != nullptr) {
        const half2 gh =
            __ldg(reinterpret_cast<const half2*>(gate + base1 + d0));
        *reinterpret_cast<half2*>(output + base1 + d0) =
            __halves2half2(apply_gate_fa2(v2, gh.x), apply_gate_fa2(v3, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base1 + d0) =
            __floats2half2_rn(v2, v3);
      }
    }
  }
}

template <int HEAD_DIM, int kBr, int kBc, int kMw, int kDw, bool Fp16Kv>
OnecatStatus launch_fa2_gen_codec(const OnecatPagedAttnDesc* desc, int dev,
                                  const half* gate, cudaStream_t stream) {
  constexpr size_t kSmemBytes =
      sizeof(Fa2GenSmemSm75<HEAD_DIM, kBr, kBc, kMw, kDw>);
  constexpr int kThreads = kMw * kDw * 32;
  const bool bound_ahead = needs_bound_ahead(desc->is_causal, desc->sliding_window,
                                             desc->max_q_len);
  auto* const kernel =
      bound_ahead ? flash_prefill_fa2_gen_sm75_kernel<HEAD_DIM, kBr, kBc, kMw,
                                                      kDw, Fp16Kv, true>
                  : flash_prefill_fa2_gen_sm75_kernel<HEAD_DIM, kBr, kBc, kMw,
                                                      kDw, Fp16Kv, false>;
  static std::atomic<uint32_t> s_init_mask[2] = {};
  if (kSmemBytes > 16384u && dev >= 0 && dev < 16) {
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((s_init_mask[bound_ahead].load(std::memory_order_acquire) & bit) == 0u) {
      if (kSmemBytes > 49152u) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmemBytes));
      }
      cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                           100);
      s_init_mask[bound_ahead].fetch_or(bit, std::memory_order_release);
    }
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->max_q_len, kBr)),
                  static_cast<unsigned>(desc->num_q_heads),
                  static_cast<unsigned>(desc->num_seqs));
  kernel<<<grid, kThreads, kSmemBytes, stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          static_cast<const float*>(desc->k_scales),
          static_cast<const float*>(desc->v_scales), desc->block_table,
          desc->seq_lens, desc->query_start_loc, gate,
          static_cast<half*>(desc->output), desc->num_seqs,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->kv_codec, desc->is_causal);
  return check_kernel_launch("flash_prefill_fa2_gen_sm75");
}

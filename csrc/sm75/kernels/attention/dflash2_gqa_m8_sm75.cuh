// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 DFlash2 Paged GQA M=8 D=128 Split-K Kernel:
//   - 4 Q-heads x 8 query rows = 32 Q rows/CTA via m16n8k8 -> 32x KV reuse
//   - 4 warps = 128T (kMw=2 x kDw=2, 64 D/warp -> 32 O regs, <=128 regs, 0B lmem)
//   - 18.5 KiB SMEM -> 3 CTAs/SM <= 64 KiB on SM75 Turing!
//   - Exact sliding window: causal_q_offset = max(seq_len - 8, 0),
//     window_left = sliding_window > 0 ? sliding_window - 1 : -1,
//     lo_r = window_left >= 0 ? max(0, causal_q_offset + r - window_left) : 0.
// Included inside anonymous namespace of dflash2_qsa_sm75.cu.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.
#pragma once

constexpr int32_t kDfDim = 128;
constexpr int32_t kDfBr = 32;
constexpr int32_t kDfBc = 32;
constexpr int32_t kDfMaxSplits = 68;
constexpr float kDfLog2E = 1.4426950408889634074f;
constexpr float kDfLn2 = 0.6931471805599453094f;

static __device__ __forceinline__ int df_swiz16(int row, int c8) {
  return row * 16 + (c8 ^ (row & 7));
}

static __device__ __forceinline__ int df_swiz4(int row, int c8) {
  return row * 4 + (c8 ^ (row & 3));
}

static __device__ __forceinline__ uint4 df_load_u4_ldg(const half* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
  }
  const half2 h01 = __halves2half2(__ldg(ptr + 0), __ldg(ptr + 1));
  const half2 h23 = __halves2half2(__ldg(ptr + 2), __ldg(ptr + 3));
  const half2 h45 = __halves2half2(__ldg(ptr + 4), __ldg(ptr + 5));
  const half2 h67 = __halves2half2(__ldg(ptr + 6), __ldg(ptr + 7));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

static __device__ __forceinline__ uint4 df_load_u4_cs(const half* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    return ld_global_cs_u4(ptr);
  }
  const half2 h01 = __halves2half2(__ldcs(ptr + 0), __ldcs(ptr + 1));
  const half2 h23 = __halves2half2(__ldcs(ptr + 2), __ldcs(ptr + 3));
  const half2 h45 = __halves2half2(__ldcs(ptr + 4), __ldcs(ptr + 5));
  const half2 h67 = __halves2half2(__ldcs(ptr + 6), __ldcs(ptr + 7));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

static __device__ __forceinline__ void df_compute_window_and_splits(
    int32_t actual_N, int32_t window_left, bool is_causal,
    int32_t block_size_shift, int32_t eff_splits, int32_t& causal_q_offset,
    int32_t& win_lo, int32_t& win_hi_excl, int32_t& k_start, int32_t& n_tiles,
    int32_t& active_splits) {
  causal_q_offset = max(actual_N - 8, 0);
  win_lo = (window_left >= 0) ? max(0, causal_q_offset - window_left) : 0;
  int32_t hi7 = actual_N - 1;
  if (is_causal) hi7 = min(hi7, causal_q_offset + 7);
  win_hi_excl = (actual_N > 0) ? (hi7 + 1) : 0;
  if (win_hi_excl <= win_lo) {
    k_start = win_lo;
    n_tiles = 0;
    active_splits = 0;
    return;
  }
  k_start = (block_size_shift >= 4) ? (win_lo & ~15) : win_lo;
  n_tiles = (win_hi_excl - k_start + kDfBc - 1) >> 5;
  active_splits = min(eff_splits, max(1, (n_tiles + 1) >> 1));
}

struct __align__(16) DfGqaM8SmemSm75 {
  uint4 s_q[32 * 16];      // 8,192 B (32 Q rows x 128 FP16, XOR-swizzled)
  union {
    uint4 s_kv[32 * 16];   // 8,192 B (32 KV tokens x 128 FP16, XOR-swizzled)
    float s_part[32 * 32]; // 4,096 B (dw row-half exchange)
  };
  uint4 s_p[32 * 4];       // 2,048 B (32 x 32 FP16 P, swiz4)
  float s_so[32];          //   128 B
  float s_invl[32];        //   128 B
  int32_t s_blk[32];       //   128 B
  int32_t s_boff[32];      //   128 B
};

static_assert(sizeof(DfGqaM8SmemSm75) <= 21504u,
              "DfGqaM8SmemSm75 must fit 3 CTAs/SM <= 64 KiB on SM75");

// Last key the query at `q_pos` sees; kBoundAhead is for non-causal calls whose window is shorter
// than the eight rows.
template <bool kBoundAhead>
static __device__ __forceinline__ int32_t df_last_key(
    int32_t actual_N, int32_t q_pos, int32_t window_left, bool is_causal) {
  if constexpr (kBoundAhead) return min(actual_N - 1, q_pos + window_left);
  return is_causal ? min(actual_N - 1, q_pos) : (actual_N - 1);
}

template <bool kBoundAhead>
__global__ __launch_bounds__(128, 2) void dflash2_paged_gqa_m8_g4_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens, half* __restrict__ output,
    half* __restrict__ part_o, float* __restrict__ part_lse, int32_t num_seqs,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t groups_per_kv, int32_t block_size, int32_t block_size_shift,
    int32_t window_left, float softmax_scale, bool is_causal,
    int32_t eff_splits) {
  __shared__ DfGqaM8SmemSm75 sm;

  const int32_t total_q_groups = num_kv_heads * groups_per_kv;
  const int32_t sg = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t seq = sg / total_q_groups;
  const int32_t grp = sg - seq * total_q_groups;
  if (seq >= num_seqs || split >= eff_splits) return;

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kvh = grp / groups_per_kv;
  const int32_t sub_g = grp - kvh * groups_per_kv;
  const int32_t qh_base = kvh * gqa_ratio + sub_g * 4;
  const int32_t qh_cnt = min(4, (kvh + 1) * gqa_ratio - qh_base);

  const int32_t actual_N = __ldg(seq_lens + seq);
  int32_t causal_q_offset = 0, win_lo = 0, win_hi_excl = 0;
  int32_t k_start = 0, n_tiles = 0, active_splits = 0;
  df_compute_window_and_splits(actual_N, window_left, is_causal,
                               block_size_shift, eff_splits, causal_q_offset,
                               win_lo, win_hi_excl, k_start, n_tiles,
                               active_splits);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (win_hi_excl <= win_lo) {
    if (split == 0) {
      const int32_t r0 = tid >> 4;
      const int32_t c8 = (tid & 15) * 8;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int32_t r32 = it * 8 + r0;
        const int32_t qh_loc = r32 >> 3;
        if (qh_loc < qh_cnt) {
          const int32_t rm = r32 & 7;
          half* op = output +
                     (static_cast<size_t>(seq * 8 + rm) * num_q_heads +
                      (qh_base + qh_loc)) *
                         kDfDim +
                     c8;
#pragma unroll
          for (int j = 0; j < 8; ++j) op[j] = __float2half_rn(0.0f);
        }
      }
    }
    return;
  }

  if (split >= active_splits) return;

  const int32_t cta_t0 = (split * n_tiles) / active_splits;
  const int32_t cta_t1 = ((split + 1) * n_tiles) / active_splits;

  const int32_t warp = tid >> 5;  // 0..3
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 1;   // 0..1
  const int32_t dw = warp & 1;    // 0..1
  const int32_t d_slice0 = dw * 64;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r0 = mw * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t my_r = (dw == 0) ? r0 : r1;
  const int32_t peer_r = (dw == 0) ? r1 : r0;

  // Stage Q[32 x 128] (4 Q heads x 8 query rows) into XOR-swizzled SMEM
  const int32_t my_c8 = tid & 15;
  const int32_t my_r0 = tid >> 4;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t r32 = it * 8 + my_r0;
    const int32_t qh_loc = r32 >> 3;
    const int32_t rm = r32 & 7;
    uint4 qv = z4;
    if (qh_loc < qh_cnt) {
      const half* qp =
          q +
          (static_cast<size_t>(seq * 8 + rm) * num_q_heads +
           (qh_base + qh_loc)) *
              kDfDim +
          static_cast<size_t>(my_c8) * 8u;
      qv = df_load_u4_ldg(qp);
    }
    sm.s_q[df_swiz16(r32, my_c8)] = qv;
  }
  __syncthreads();

  float o[8][4];
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    o[db][0] = 0.0f;
    o[db][1] = 0.0f;
    o[db][2] = 0.0f;
    o[db][3] = 0.0f;
  }
  float m_my = kNegInf;
  float l_my = 0.0f;

  const int32_t* bt =
      block_table + static_cast<size_t>(seq) * max_blocks_per_seq;
  const float scale_log2 = softmax_scale * kDfLog2E;
  const int32_t my_rm = my_r & 7;
  const int32_t my_qp = causal_q_offset + my_rm;
  const int32_t my_lo =
      (window_left >= 0) ? max(0, my_qp - window_left) : 0;
  const int32_t my_hi =
      df_last_key<kBoundAhead>(actual_N, my_qp, window_left, is_causal);
  const int32_t lo_max =
      (window_left >= 0) ? max(0, causal_q_offset + 7 - window_left) : 0;
  const int32_t hi_min = df_last_key<kBoundAhead>(actual_N, causal_q_offset,
                                                  window_left, is_causal);

  auto load_kv32 = [&](const half* cache) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t c = it * 8 + my_r0;
      const int32_t blk = sm.s_blk[c];
      uint4 v = z4;
      if (blk >= 0) {
        const size_t th_idx =
            (static_cast<size_t>(blk) * block_size + sm.s_boff[c]) *
                num_kv_heads +
            kvh;
        v = df_load_u4_cs(cache + th_idx * kDfDim +
                          static_cast<size_t>(my_c8) * 8u);
      }
      sm.s_kv[df_swiz16(c, my_c8)] = v;
    }
  };

#pragma unroll 1
  for (int32_t ti = cta_t0; ti < cta_t1; ++ti) {
    const int32_t kb = k_start + (ti << 5);
    if (tid < kDfBc) {
      const int32_t pos = kb + tid;
      int32_t phys = -1;
      int32_t boff = 0;
      if (pos >= 0 && pos < win_hi_excl) {
        int32_t lblk = 0;
        kv_pos_to_block_off(pos, block_size, block_size_shift, lblk, boff);
        if (lblk >= 0 && lblk < max_blocks_per_seq) {
          phys = __ldg(bt + lblk);
        }
      }
      sm.s_blk[tid] = phys;
      sm.s_boff[tid] = boff;
    }
    __syncthreads();

    // 1. Load K[32 x 128] into s_kv, compute Q[16x64] @ K[32x64]^T
    load_kv32(k_cache);
    __syncthreads();

    float s[4][4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      s[nb][0] = 0.0f;
      s[nb][1] = 0.0f;
      s[nb][2] = 0.0f;
      s[nb][3] = 0.0f;
    }
#pragma unroll 1
    for (int dk = 0; dk < 64; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = onecat::sm75::ldmatrix_x4<false>(
          onecat::sm75::smem_u32_addr(
              &sm.s_q[df_swiz16(mw * 16 + (lane & 15),
                                c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const uint4 kb_f = onecat::sm75::ldmatrix_x4<false>(
            onecat::sm75::smem_u32_addr(
                &sm.s_kv[df_swiz16(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                                   c8_base + ((lane >> 3) & 1))]));
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            s[nb][0], s[nb][1], s[nb][2], s[nb][3], qa.x, qa.y, qa.z, qa.w,
            kb_f.x, kb_f.y);
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            s[nb + 1][0], s[nb + 1][1], s[nb + 1][2], s[nb + 1][3], qa.x, qa.y,
            qa.z, qa.w, kb_f.z, kb_f.w);
      }
    }
    __syncthreads();  // Done reading s_kv; alias s_part inside s_kv

    // 2. Exchange disjoint row halves between dw=0 and dw=1
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      sm.s_part[peer_r * 32 + c0 + 0] = (dw == 0) ? s[nb][2] : s[nb][0];
      sm.s_part[peer_r * 32 + c0 + 1] = (dw == 0) ? s[nb][3] : s[nb][1];
    }
    __syncthreads();

    // 3. Parallel row-split online softmax
    const bool no_mask = (kb >= lo_max) && (kb + kDfBc - 1 <= hi_min);
    float rm = kNegInf;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const float x0 =
          ((dw == 0) ? s[nb][0] : s[nb][2]) + sm.s_part[my_r * 32 + c0];
      const float x1 =
          ((dw == 0) ? s[nb][1] : s[nb][3]) + sm.s_part[my_r * 32 + c1];
      if (no_mask) {
        s[nb][0] = x0 * scale_log2;
        s[nb][1] = x1 * scale_log2;
      } else {
        const int32_t p0 = kb + c0;
        const int32_t p1 = kb + c1;
        s[nb][0] = (sm.s_blk[c0] >= 0 && p0 >= my_lo && p0 <= my_hi)
                       ? (x0 * scale_log2)
                       : kNegInf;
        s[nb][1] = (sm.s_blk[c1] >= 0 && p1 >= my_lo && p1 <= my_hi)
                       ? (x1 * scale_log2)
                       : kNegInf;
      }
      rm = fmaxf(rm, fmaxf(s[nb][0], s[nb][1]));
    }
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));

    const bool has_v = (rm > kNegInf * 0.5f);
    const float nm = has_v ? fmaxf(m_my, rm) : m_my;
    const float so =
        has_v ? ((l_my > 0.0f) ? onecat::sm75::fast_exp2_f32(m_my - nm) : 0.0f)
              : 1.0f;
    l_my *= so;

    float pl = 0.0f;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const float e0 = (has_v && s[nb][0] > kNegInf * 0.5f)
                           ? onecat::sm75::fast_exp2_f32(s[nb][0] - nm)
                           : 0.0f;
      const float e1 = (has_v && s[nb][1] > kNegInf * 0.5f)
                           ? onecat::sm75::fast_exp2_f32(s[nb][1] - nm)
                           : 0.0f;
      pl += e0 + e1;
      half* p_row = reinterpret_cast<half*>(&sm.s_p[df_swiz4(my_r, nb)]);
      *reinterpret_cast<half2*>(p_row + 2 * t) = __floats2half2_rn(e0, e1);
    }
    pl += __shfl_xor_sync(0xffffffffu, pl, 1);
    pl += __shfl_xor_sync(0xffffffffu, pl, 2);
    if (has_v) {
      l_my += pl;
      m_my = nm;
    }
    if (t == 0) sm.s_so[my_r] = so;
    __syncthreads();

    // 4. Load V[32 x 128] into s_kv, rescale O, compute P[16x32] @ V[32x64]
    load_kv32(v_cache);
    __syncthreads();

    const float so0 = sm.s_so[r0];
    const float so1 = sm.s_so[r1];
#pragma unroll
    for (int db = 0; db < 8; ++db) {
      o[db][0] *= so0;
      o[db][1] *= so0;
      o[db][2] *= so1;
      o[db][3] *= so1;
    }

#pragma unroll
    for (int kb_i = 0; kb_i < 2; ++kb_i) {
      const uint4 pa = onecat::sm75::ldmatrix_x4<false>(
          onecat::sm75::smem_u32_addr(
              &sm.s_p[df_swiz4(mw * 16 + (lane & 15),
                               kb_i * 2 + (lane >> 4))]));
      const int kv_k = kb_i * 16;
#pragma unroll
      for (int db = 0; db < 8; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = onecat::sm75::ldmatrix_x4<true>(
            onecat::sm75::smem_u32_addr(
                &sm.s_kv[df_swiz16(kv_k + (lane & 15),
                                   c8_base + (lane >> 4))]));
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            o[db][0], o[db][1], o[db][2], o[db][3], pa.x, pa.y, pa.z, pa.w,
            vb.x, vb.y);
        onecat::sm75::mma_m16n8k8_pair_f16_f32(
            o[db + 1][0], o[db + 1][1], o[db + 1][2], o[db + 1][3], pa.x, pa.y,
            pa.z, pa.w, vb.z, vb.w);
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: write directly to output (active_splits == 1) or workspace
  if (t == 0) {
    sm.s_invl[my_r] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
    if (active_splits > 1 && (my_r >> 3) < qh_cnt) {
      const int32_t my_qh = qh_base + (my_r >> 3);
      const size_t slot =
          ((static_cast<size_t>(seq) * num_q_heads + my_qh) * 8u + (my_r & 7)) *
              eff_splits +
          split;
      part_lse[slot] =
          (l_my > 0.0f) ? (m_my * kDfLn2 + logf(l_my)) : kNegInf;
    }
  }
  __syncthreads();

  const float inv_l0 = sm.s_invl[r0];
  const float inv_l1 = sm.s_invl[r1];
  const int32_t qh0_loc = r0 >> 3;
  const int32_t qh1_loc = r1 >> 3;
  const bool r0_ok = (qh0_loc < qh_cnt);
  const bool r1_ok = (qh1_loc < qh_cnt);

  half* dst0 = nullptr;
  half* dst1 = nullptr;
  if (active_splits == 1) {
    if (r0_ok) {
      dst0 = output +
             (static_cast<size_t>(seq * 8 + (r0 & 7)) * num_q_heads +
              (qh_base + qh0_loc)) *
                 kDfDim;
    }
    if (r1_ok) {
      dst1 = output +
             (static_cast<size_t>(seq * 8 + (r1 & 7)) * num_q_heads +
              (qh_base + qh1_loc)) *
                 kDfDim;
    }
  } else {
    if (r0_ok) {
      const size_t slot0 =
          ((static_cast<size_t>(seq) * num_q_heads + (qh_base + qh0_loc)) * 8u +
           (r0 & 7)) *
              eff_splits +
          split;
      dst0 = part_o + slot0 * kDfDim;
    }
    if (r1_ok) {
      const size_t slot1 =
          ((static_cast<size_t>(seq) * num_q_heads + (qh_base + qh1_loc)) * 8u +
           (r1 & 7)) *
              eff_splits +
          split;
      dst1 = part_o + slot1 * kDfDim;
    }
  }

#pragma unroll
  for (int db = 0; db < 8; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    if (r0_ok) {
      half* p0 = dst0 + d0;
      const half2 h01 = __floats2half2_rn(o[db][0] * inv_l0, o[db][1] * inv_l0);
      if ((reinterpret_cast<uintptr_t>(p0) & 3u) == 0u) {
        *reinterpret_cast<half2*>(p0) = h01;
      } else {
        p0[0] = h01.x;
        p0[1] = h01.y;
      }
    }
    if (r1_ok) {
      half* p1 = dst1 + d0;
      const half2 h23 = __floats2half2_rn(o[db][2] * inv_l1, o[db][3] * inv_l1);
      if ((reinterpret_cast<uintptr_t>(p1) & 3u) == 0u) {
        *reinterpret_cast<half2*>(p1) = h23;
      } else {
        p1[0] = h23.x;
        p1[1] = h23.y;
      }
    }
  }
}

// Zero-SMEM 8-warp Split-K combine (1 CTA per (seq, q_head), 1 warp per row 0..7)
__global__ __launch_bounds__(256, 4)
void dflash2_paged_gqa_m8_combine_sm75_kernel(
    const half* __restrict__ part_o, const float* __restrict__ part_lse,
    const int32_t* __restrict__ seq_lens, half* __restrict__ output,
    int32_t num_seqs, int32_t num_q_heads, int32_t block_size_shift,
    int32_t window_left, bool is_causal, int32_t eff_splits) {
  const int32_t sqh = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = sqh / num_q_heads;
  const int32_t qh = sqh - seq * num_q_heads;
  if (seq >= num_seqs) return;

  const int32_t actual_N = __ldg(seq_lens + seq);
  int32_t causal_q_offset = 0, win_lo = 0, win_hi_excl = 0;
  int32_t k_start = 0, n_tiles = 0, active_splits = 0;
  df_compute_window_and_splits(actual_N, window_left, is_causal,
                               block_size_shift, eff_splits, causal_q_offset,
                               win_lo, win_hi_excl, k_start, n_tiles,
                               active_splits);
  if (active_splits <= 1) return;

  const int32_t row = static_cast<int32_t>(threadIdx.x) >> 5;  // 0..7
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const size_t base_slot =
      (static_cast<size_t>(sqh) * 8u + row) * static_cast<size_t>(eff_splits);
  const float* lse_ptr = part_lse + base_slot;

  const float l0 = (lane < active_splits) ? __ldg(lse_ptr + lane) : kNegInf;
  const float l1 = (active_splits > 32 && 32 + lane < active_splits)
                       ? __ldg(lse_ptr + 32 + lane)
                       : kNegInf;
  const float l2 = (active_splits > 64 && 64 + lane < active_splits)
                       ? __ldg(lse_ptr + 64 + lane)
                       : kNegInf;

  float mx = fmaxf(l0, fmaxf(l1, l2));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  }

  const int32_t c4 = lane * 4;
  half* out_row =
      output + (static_cast<size_t>(seq * 8 + row) * num_q_heads + qh) * kDfDim +
      c4;
  if (!(mx > kNegInf * 0.5f)) {
    if ((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u) {
      *reinterpret_cast<uint2*>(out_row) = make_uint2(0u, 0u);
    } else {
      out_row[0] = __float2half_rn(0.0f);
      out_row[1] = __float2half_rn(0.0f);
      out_row[2] = __float2half_rn(0.0f);
      out_row[3] = __float2half_rn(0.0f);
    }
    return;
  }

  float w0 = (l0 > kNegInf * 0.5f)
                 ? onecat::sm75::fast_exp2_f32((l0 - mx) * kDfLog2E)
                 : 0.0f;
  float w1 = (l1 > kNegInf * 0.5f)
                 ? onecat::sm75::fast_exp2_f32((l1 - mx) * kDfLog2E)
                 : 0.0f;
  float w2 = (l2 > kNegInf * 0.5f)
                 ? onecat::sm75::fast_exp2_f32((l2 - mx) * kDfLog2E)
                 : 0.0f;
  float den = w0 + w1 + w2;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    den += __shfl_xor_sync(0xffffffffu, den, off);
  }
  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
  w0 *= inv_den;
  w1 *= inv_den;
  w2 *= inv_den;

  const half* po_base = part_o + base_slot * kDfDim + c4;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto accum_chunk = [&](int32_t s_base, int32_t len, float my_w) {
    for (int32_t s = 0; s < len; ++s) {
      const float ws = __shfl_sync(0xffffffffu, my_w, s);
      if (ws > 0.0f) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(
            po_base + static_cast<size_t>(s_base + s) * kDfDim));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        acc.x = fmaf(ws, f0.x, acc.x);
        acc.y = fmaf(ws, f0.y, acc.y);
        acc.z = fmaf(ws, f1.x, acc.z);
        acc.w = fmaf(ws, f1.y, acc.w);
      }
    }
  };

  accum_chunk(0, min(active_splits, 32), w0);
  if (active_splits > 32) {
    accum_chunk(32, min(active_splits - 32, 32), w1);
    if (active_splits > 64) {
      accum_chunk(64, active_splits - 64, w2);
    }
  }

  const half2 h01 = __floats2half2_rn(acc.x, acc.y);
  const half2 h23 = __floats2half2_rn(acc.z, acc.w);
  if ((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u) {
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(out_row) = u;
  } else {
    out_row[0] = h01.x;
    out_row[1] = h01.y;
    out_row[2] = h23.x;
    out_row[3] = h23.y;
  }
}

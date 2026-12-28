// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 FlashAttention-2 m16n8k8 Prefill for D=512
// (Gemma-4 global layers: Br=32, Bc=16, kMw=2 x kDw=4 = 8 warps, 57.5 KiB SMEM,
//  FP16 / INT8 / FP8 / TQ4-NC KV, k_eq_v zero-V-load optimization, lmem == 0B).
// Included inside anonymous namespace of flash_prefill_sm75.cu.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.
#pragma once

struct __align__(16) Fa2D512SmemSm75 {
  uint4 s_q[32 * 64];       // 32,768 B (32 x 512 FP16, XOR-swizzled)
  uint4 s_kv[16 * 64];      // 16,384 B (16 x 512 FP16, XOR-swizzled)
  float s_s[2][4][16][16];  //  8,192 B (4 D-warp partials per M-warp)
  uint4 s_p[32 * 2];        //  1,024 B (32 x 16 FP16 P, bank-free swiz2)
  float s_m[32];            //    128 B
  float s_l[32];            //    128 B
  float s_so[32];           //    128 B
};

static_assert(sizeof(Fa2D512SmemSm75) == 58752u &&
                  sizeof(Fa2D512SmemSm75) <= kSm75MaxSharedBytes,
              "Fa2D512SmemSm75 must stay <= 64 KiB on SM75 Turing");

static __device__ __forceinline__ int d512_swiz_p2(int row, int c8) {
  return row * 2 + (c8 ^ ((row >> 2) & 1));
}

template <bool Fp16Kv, bool kKEqV, bool kBoundAhead>
__global__ __launch_bounds__(256, 1) void flash_prefill_fa2_d512_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t sliding_window, float softmax_scale, OnecatKvCodec codec,
    bool is_causal) {
  constexpr int kD = 512;
  constexpr int kVecsD = 64;
  constexpr int kBr = 32;
  constexpr int kBc = 16;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<Fa2D512SmemSm75*>(raw_smem);

  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t num_q_tiles = static_cast<int32_t>(gridDim.y);
  const int32_t raw_qt = static_cast<int32_t>(blockIdx.y);
  const int32_t q_tile = is_causal ? (num_q_tiles - 1 - raw_qt) : raw_qt;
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
  const int32_t raw_kv_start =
      (sliding_window > 0 && (kv_base_pos + q_row0 + 1) > sliding_window)
          ? (kv_base_pos + q_row0 + 1 - sliding_window)
          : 0;
  const int32_t min_kv_start =
      (block_size == 16) ? (raw_kv_start & ~15) : raw_kv_start;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;  // 0..7
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 2;   // 0..1 (16 Q rows/M-warp)
  const int32_t dw = warp & 3;    // 0..3 (128 D cols/D-warp)
  const int32_t d_slice0 = dw * 128;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
  const int32_t bs_mask = block_size - 1;
  const float log2_scale = softmax_scale * kLog2E;

  // Stage Q[32 x 512] into XOR-swizzled SMEM (8 coalesced uint4s/thread)
  const int32_t my_c8 = tid & 63;
  const int32_t my_r0 = tid >> 6;  // 0..3
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = it * 4 + my_r0;
    const uint4 qv =
        (r < q_rows)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q + (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads +
                       qh) *
                          kD +
                  my_c8 * 8))
            : z4;
    sm.s_q[swiz_idx8<kVecsD>(r, my_c8)] = qv;
  }
  if (tid < kBr) {
    sm.s_m[tid] = kNegInf;
    sm.s_l[tid] = 0.0f;
    sm.s_so[tid] = 0.0f;
  }
  __syncthreads();

  float o[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f;
    o[db][1] = 0.0f;
    o[db][2] = 0.0f;
    o[db][3] = 0.0f;
  }

  // Register-staged KV prefetch using L2-cached __ldg (critical for GQA 4-8x!)
  // Fast block_size == 16 path avoids s_blk SMEM + barrier completely.
  auto prefetch_kv_regs = [&](int32_t kv0_arg, int32_t kv_cnt,
                              const void* cache, const float* scales,
                              uint4 reg_v[4]) {
    const bool fast_bs16 = (block_size == 16);
    const int32_t blk16 = fast_bs16 ? __ldg(bt + (kv0_arg >> 4)) : -1;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int c = it * 4 + my_r0;
      uint4 out_v = z4;
      if (c < kv_cnt) {
        int32_t blk = blk16;
        int32_t boff = c;
        if (!fast_bs16) {
          const int32_t pos = kv0_arg + c;
          const int32_t bidx =
              bs_pow2 ? (pos >> bs_shift) : (pos / block_size);
          boff = bs_pow2 ? (pos & bs_mask) : (pos % block_size);
          blk = __ldg(bt + bidx);
        }
        if (blk >= 0) {
          const size_t th_idx =
              (static_cast<size_t>(blk) * block_size + boff) * num_kv_heads +
              kvh;
          if constexpr (Fp16Kv) {
            out_v = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const half*>(cache) + th_idx * kD + my_c8 * 8));
          } else {
            out_v =
                load_kv_vec8_nonfp16(cache, scales, th_idx, my_c8, kD, codec);
          }
        }
      }
      reg_v[it] = out_v;
    }
  };

  auto store_kv_regs = [&](const uint4 reg_v[4]) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int c = it * 4 + my_r0;
      sm.s_kv[swiz_idx8<kVecsD>(c, my_c8)] = reg_v[it];
    }
  };

  // Softmax thread mapping: 32 rows x 8 lanes/row (2 cols/lane) = 256 threads
  const int32_t sm_r = tid >> 3;       // 0..31
  const int32_t sm_mw = sm_r >> 4;     // 0..1
  const int32_t sm_lr = sm_r & 15;     // 0..15
  const int32_t sm_cp = tid & 7;       // 0..7
  const int32_t sm_c0 = sm_cp * 2;     // 0, 2, ..., 14
  const int32_t sm_c1 = sm_c0 + 1;
  const int32_t sm_p_c8 = sm_cp >> 2;  // 0..1
  const int32_t sm_qp = kv_base_pos + q_row0 + sm_r;
  const int32_t sm_mk =
      (sliding_window > 0 && (sm_qp + 1) > sliding_window)
          ? (sm_qp + 1 - sliding_window)
          : 0;

  const int32_t r0 = mw * 16 + g;
  const int32_t r1 = r0 + 8;

  // Prime first K tile into sm.s_kv
  if (min_kv_start < max_kv_end) {
    uint4 init_k[4];
    prefetch_kv_regs(min_kv_start, min(kBc, max_kv_end - min_kv_start), k_cache,
                     k_scales, init_k);
    store_kv_regs(init_k);
    __syncthreads();
  }

  for (int32_t kv0 = min_kv_start; kv0 < max_kv_end; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, max_kv_end - kv0);

    // 1. Issue V[16 x 512] prefetch into registers to overlap with Q @ K!
    uint4 kv_reg[4];
    if constexpr (!kKEqV) {
      prefetch_kv_regs(kv0, kv_cnt, v_cache, v_scales, kv_reg);
    }

    // 2. Q[16 x 128] @ K[16 x 128]^T per (mw, dw) warp via native m16n8k8
    float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
    float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll 2
    for (int dk = 0; dk < 128; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = ldmatrix_x4_nv<false>(smem_u32_addr(
          &sm.s_q[swiz_idx8<kVecsD>(mw * 16 + (lane & 15),
                                    c8_base + (lane >> 4))]));
      const uint4 kb = ldmatrix_x4_nv<false>(smem_u32_addr(
          &sm.s_kv[swiz_idx8<kVecsD>(((lane >> 4) * 8) + (lane & 7),
                                     c8_base + ((lane >> 3) & 1))]));
      mma_m16n8k8_pair_nv(s0_0, s0_1, s0_2, s0_3, qa.x, qa.y, qa.z, qa.w, kb.x,
                          kb.y);
      mma_m16n8k8_pair_nv(s1_0, s1_1, s1_2, s1_3, qa.x, qa.y, qa.z, qa.w, kb.z,
                          kb.w);
    }

    sm.s_s[mw][dw][g][2 * t + 0] = s0_0;
    sm.s_s[mw][dw][g][2 * t + 1] = s0_1;
    sm.s_s[mw][dw][g + 8][2 * t + 0] = s0_2;
    sm.s_s[mw][dw][g + 8][2 * t + 1] = s0_3;
    sm.s_s[mw][dw][g][8 + 2 * t + 0] = s1_0;
    sm.s_s[mw][dw][g][8 + 2 * t + 1] = s1_1;
    sm.s_s[mw][dw][g + 8][8 + 2 * t + 0] = s1_2;
    sm.s_s[mw][dw][g + 8][8 + 2 * t + 1] = s1_3;
    __syncthreads();

    // 3. Parallel online softmax + commit prefetched V into s_kv (1 barrier!)
    {
      const float x0 =
          (sm.s_s[sm_mw][0][sm_lr][sm_c0] + sm.s_s[sm_mw][1][sm_lr][sm_c0]) +
          (sm.s_s[sm_mw][2][sm_lr][sm_c0] + sm.s_s[sm_mw][3][sm_lr][sm_c0]);
      const float x1 =
          (sm.s_s[sm_mw][0][sm_lr][sm_c1] + sm.s_s[sm_mw][1][sm_lr][sm_c1]) +
          (sm.s_s[sm_mw][2][sm_lr][sm_c1] + sm.s_s[sm_mw][3][sm_lr][sm_c1]);
      const int32_t p0 = kv0 + sm_c0;
      const int32_t p1 = kv0 + sm_c1;
      const bool ok0 =
          (sm_c0 < kv_cnt) && (p0 >= sm_mk) && (!is_causal || p0 <= sm_qp);
      const bool ok1 =
          (sm_c1 < kv_cnt) && (p1 >= sm_mk) && (!is_causal || p1 <= sm_qp);
      float sc0 = ok0 ? (x0 * log2_scale) : kNegInf;
      float sc1 = ok1 ? (x1 * log2_scale) : kNegInf;
      if constexpr (kBoundAhead) {
        if (p0 >= sm_qp + sliding_window) sc0 = kNegInf;
        if (p1 >= sm_qp + sliding_window) sc1 = kNegInf;
      }

      float rm = fmaxf(sc0, sc1);
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 4));

      const float m_old = sm.s_m[sm_r];
      const float nm = fmaxf(m_old, rm);
      const float so =
          (m_old > -1e30f && nm > -1e30f) ? fast_exp2_f32(m_old - nm) : 0.0f;
      const float e0 = (sc0 > -1e30f) ? fast_exp2_f32(sc0 - nm) : 0.0f;
      const float e1 = (sc1 > -1e30f) ? fast_exp2_f32(sc1 - nm) : 0.0f;
      float pl = e0 + e1;
      pl += __shfl_xor_sync(0xffffffffu, pl, 1);
      pl += __shfl_xor_sync(0xffffffffu, pl, 2);
      pl += __shfl_xor_sync(0xffffffffu, pl, 4);

      half* p_row =
          reinterpret_cast<half*>(&sm.s_p[d512_swiz_p2(sm_r, sm_p_c8)]);
      *reinterpret_cast<half2*>(p_row + (sm_c0 & 7)) =
          __floats2half2_rn(e0, e1);
      if (sm_cp == 0) {
        sm.s_so[sm_r] = so;
        sm.s_m[sm_r] = nm;
        sm.s_l[sm_r] = sm.s_l[sm_r] * so + pl;
      }
    }
    if constexpr (!kKEqV) {
      store_kv_regs(kv_reg);
    }
    __syncthreads();

    // 4. Prefetch NEXT K tile into registers to overlap with P @ V!
    const int32_t next_kv0 = kv0 + kBc;
    if (next_kv0 < max_kv_end) {
      prefetch_kv_regs(next_kv0, min(kBc, max_kv_end - next_kv0), k_cache,
                       k_scales, kv_reg);
    }

    // 5. Rescale O and compute P[16 x 16] @ V[16 x 128] per (mw, dw) warp
    const float so0 = sm.s_so[r0];
    const float so1 = sm.s_so[r1];
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      o[db][0] *= so0;
      o[db][1] *= so0;
      o[db][2] *= so1;
      o[db][3] *= so1;
    }

    const uint4 pa = ldmatrix_x4_nv<false>(smem_u32_addr(
        &sm.s_p[d512_swiz_p2(mw * 16 + (lane & 15), lane >> 4)]));
#pragma unroll
    for (int db = 0; db < 16; db += 2) {
      const int c8_base = (d_slice0 + db * 8) >> 3;
      const uint4 vb = ldmatrix_x4_nv<true>(smem_u32_addr(
          &sm.s_kv[swiz_idx8<kVecsD>(lane & 15, c8_base + (lane >> 4))]));
      mma_m16n8k8_pair_nv(o[db][0], o[db][1], o[db][2], o[db][3], pa.x, pa.y,
                          pa.z, pa.w, vb.x, vb.y);
      mma_m16n8k8_pair_nv(o[db + 1][0], o[db + 1][1], o[db + 1][2],
                          o[db + 1][3], pa.x, pa.y, pa.z, pa.w, vb.z, vb.w);
    }

    if (next_kv0 < max_kv_end) {
      __syncthreads();
      store_kv_regs(kv_reg);
      __syncthreads();
    }
  }

  // 6. Epilogue: normalize by 1/l and apply optional sigmoid gate
  const float inv_l0 = (sm.s_l[r0] > 0.0f) ? (1.0f / sm.s_l[r0]) : 0.0f;
  const float inv_l1 = (sm.s_l[r1] > 0.0f) ? (1.0f / sm.s_l[r1]) : 0.0f;
  const bool r0_ok = (r0 < q_rows);
  const bool r1_ok = (r1 < q_rows);
  const size_t base0 =
      r0_ok ? (static_cast<size_t>(q_start + q_row0 + r0) * num_q_heads + qh) *
                  kD
            : 0u;
  const size_t base1 =
      r1_ok ? (static_cast<size_t>(q_start + q_row0 + r1) * num_q_heads + qh) *
                  kD
            : 0u;

#pragma unroll
  for (int db = 0; db < 16; ++db) {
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

template <bool Fp16Kv, bool kKEqV>
static OnecatStatus launch_fa2_d512_inst(const OnecatPagedAttnDesc* desc,
                                         int dev, const half* gate,
                                         cudaStream_t stream) {
  constexpr size_t kSmemBytes = sizeof(Fa2D512SmemSm75);
  const bool bound_ahead = needs_bound_ahead(desc->is_causal, desc->sliding_window,
                                             desc->max_q_len);
  auto* const kernel =
      bound_ahead ? flash_prefill_fa2_d512_sm75_kernel<Fp16Kv, kKEqV, true>
                  : flash_prefill_fa2_d512_sm75_kernel<Fp16Kv, kKEqV, false>;
  static std::atomic<uint32_t> s_init_mask[2] = {};
  if (dev >= 0 && dev < 16) {
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((s_init_mask[bound_ahead].load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(kSmemBytes));
      cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                           100);
      s_init_mask[bound_ahead].fetch_or(bit, std::memory_order_release);
    }
  }
  const dim3 grid(static_cast<unsigned>(desc->num_q_heads),
                  static_cast<unsigned>(ceil_div(desc->max_q_len, 32)),
                  static_cast<unsigned>(desc->num_seqs));
  kernel<<<grid, 256, kSmemBytes, stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          static_cast<const float*>(desc->k_scales),
          static_cast<const float*>(desc->v_scales), desc->block_table,
          desc->seq_lens, desc->query_start_loc, gate,
          static_cast<half*>(desc->output), desc->num_seqs,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->kv_codec, desc->is_causal);
  return check_kernel_launch("flash_prefill_fa2_d512_sm75");
}

static OnecatStatus launch_fa2_d512_sm75(const OnecatPagedAttnDesc* desc,
                                         int dev, const half* gate,
                                         cudaStream_t stream) {
  const bool is_fp16 = (desc->kv_codec == ONECAT_KV_FP16);
  const bool k_eq_v =
      (desc->k_cache == desc->v_cache) && (desc->k_scales == desc->v_scales);
  if (is_fp16) {
    return k_eq_v ? launch_fa2_d512_inst<true, true>(desc, dev, gate, stream)
                  : launch_fa2_d512_inst<true, false>(desc, dev, gate, stream);
  }
  return k_eq_v ? launch_fa2_d512_inst<false, true>(desc, dev, gate, stream)
                : launch_fa2_d512_inst<false, false>(desc, dev, gate, stream);
}

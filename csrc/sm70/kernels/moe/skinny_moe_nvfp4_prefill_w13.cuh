// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Single-CTA All-N NVFP4 MoE Prefill W13+SwiGLU/GeGLU (SM70).
// Included inside the anonymous namespace of skinny_moe_nvfp4_prefill.cu.
// Computes ALL gate+up columns of an expert M-tile (BM=96) in ONE CTA:
//   - I=160 (Flash-Next, kHalfTiles=5): 640 threads (4 M-warps x 5 N-tiles =
//     20 warps = 10 B-tiles x 2 K-groups), 56,320 B dynamic SMEM -> 1 CTA/SM
//     (20 warps/SM, <= 96 regs/thread, lmem == 0B). Cuts scattered x HBM2 reads
//     3.0x (629 -> 210 MB/layer) and eliminates the odd-tail CTA completely.
//   - I=128 (Qwen4-35B, kHalfTiles=4): 512 threads (4 M-warps x 4 N-tiles =
//     16 warps = 8 B-tiles x 2 K-groups), 48,128 B dynamic SMEM -> 1 CTA/SM
//     (16 warps/SM, <= 128 regs/thread, lmem == 0B). Cuts x HBM2 reads 2.0x.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

template <int kHalfTiles>
union SharedW13AllN {
  static constexpr int kNTiles = kHalfTiles * 2;
  static constexpr int kInter = kHalfTiles * 32;
  static constexpr int kAsStride = 40;  // BK=32 + 8 (bank-conflict-free)
  struct {
    half As[2][kNvfp4PfTileM][kAsStride];  // 15,360 B (2 * 96 * 40 * 2)
    uint4 Bs_lo[2][kNTiles][2][32];        // 20,480 B (I=160) / 16,384 B (I=128)
    uint4 Bs_hi[2][kNTiles][2][32];        // 20,480 B (I=160) / 16,384 B (I=128)
  } ml;
  half s_out[32][kInter + 8];              // 10,752 B (I=160) /  8,704 B (I=128)
};

// HMMA884 half-step of k = 16 (columns g * 16 .. + 15): this warp's 8 rows in
// each of kBands bands against its gate tile and its up tile. Both B tiles stay
// in registers while the bands go by, so every row of A is read from shared
// memory once for the two of them: 5 loads per 12 HMMAs with three bands instead
// of 8. Shared memory gives an SM 128 B per clock, and with 8 loads that, not the
// tensor cores, set the time of a full tile.
template <int kBands, int kBsTiles, int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_mma_k16_all_n(
    float (&cg)[3][8], float (&cu)[3][8], const half (&As)[kBM][kAsStride],
    const uint4 (&Bs_lo)[kBsTiles][2][32],
    const uint4 (&Bs_hi)[kBsTiles][2][32], int b0_idx, int g, int lane,
    int rr0) {
  auto k8 = [&](const uint4& bg, const uint4& bu, int col) {
    auto band = [&](float (&acc_g)[8], float (&acc_u)[8], int row) {
      const uint4 a = *reinterpret_cast<const uint4*>(&As[row][col]);
      mma_m8n8k4_f32(acc_g, a.x, a.y, bg.x, bg.y);
      mma_m8n8k4_f32(acc_u, a.x, a.y, bu.x, bu.y);
      mma_m8n8k4_f32(acc_g, a.z, a.w, bg.z, bg.w);
      mma_m8n8k4_f32(acc_u, a.z, a.w, bu.z, bu.w);
    };
    band(cg[0], cu[0], rr0);
    if constexpr (kBands >= 2) band(cg[1], cu[1], rr0 + 32);
    if constexpr (kBands >= 3) band(cg[2], cu[2], rr0 + 64);
  };
  {
    const uint4 bg = Bs_lo[b0_idx][g][lane], bu = Bs_lo[b0_idx + 1][g][lane];
    k8(bg, bu, g * 16);
  }
  {
    const uint4 bg = Bs_hi[b0_idx][g][lane], bu = Bs_hi[b0_idx + 1][g][lane];
    k8(bg, bu, g * 16 + 8);
  }
}

template <bool Vec4, bool IsGeglu, int kHalfTiles>
__global__ __launch_bounds__(kHalfTiles * 128, 1) void nvfp4_pf_w13_all_n_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ x, half* __restrict__ act_sorted,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int K, float swiglu_limit) {
  constexpr int BK = 32;
  constexpr int kNTiles = kHalfTiles * 2;
  constexpr int kInter = kHalfTiles * 32;
  constexpr int kVecsPerRow = kInter / 8;  // 20 (I=160) / 16 (I=128)
  static_assert(kHalfTiles == 4 || kHalfTiles == 5, "kHalfTiles must be 4 or 5");
  static_assert(32 * kVecsPerRow == kHalfTiles * 128, "exact 1:1 epilogue");

  const int t_idx = static_cast<int>(blockIdx.x);
  if (t_idx >= __ldg(num_tiles)) return;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto* smem = reinterpret_cast<SharedW13AllN<kHalfTiles>*>(smem_raw);
  __shared__ int s_meta[4];  // [e, m_start, rows, n_ksteps]
  const int tid = static_cast<int>(threadIdx.x);
  const int n_ksteps = K >> 5;
  if (tid == 0) {
    s_meta[0] = e;
    s_meta[1] = m_start;
    s_meta[2] = rows;
    s_meta[3] = n_ksteps;
  }

  // Where this thread reads, as unsigned 32-bit positions: a CTA of 640 threads
  // has 96 registers a thread, and three pointers would take six of them.
  // A: threads 0..383 cover all 96 rows x 32 halfs of a step.
  constexpr uint32_t kNoRow = ~0u;
  uint32_t a_pos = kNoRow;
  if (tid < 384) {
    const int a_r = tid >> 2;
    if (a_r < rows) {
      a_pos = static_cast<uint32_t>(__ldg(sorted_tok + m_start + a_r)) * K +
              (tid & 3) * 8;
    }
  }
  // B, vec4: 16 bytes hold a gate column and its up column, so one warp unpacks
  // both, and half of the warps bring in the even steps, half the odd ones.
  // B, qpn2: every warp has a load of its own in every step.
  constexpr int kTurns = Vec4 ? 2 : 1;
  constexpr int kTasks = kHalfTiles * 4 / kTurns;
  auto b_task = [](int thread) {
    const int warp = thread >> 5;
    return kTurns == 1 ? warp : warp % kTasks;
  };
  uint32_t b_pos;
  {
    const int task = b_task(tid);
    if constexpr (Vec4) {
      b_pos = (e * kHalfTiles + (task >> 1)) * n_ksteps * 32;
    } else {
      const int b_tile = (task >> 2) + ((task >> 1) & 1) * kHalfTiles;
      b_pos = (e * kNTiles + b_tile) * n_ksteps * 64 + (task & 1) * 32 +
              (tid & 31);
    }
  }
  // One step's worth of this warp's weight loads.
  struct BLoad {
    uint4 q;
    uint32_t sc;
  };
  auto load_b = [&](int ks, BLoad& r) {
    const int tx = static_cast<int>(threadIdx.x);
    if constexpr (Vec4) {
      const uint32_t at = b_pos + ks * 32;
      r.q = __ldg(reinterpret_cast<const uint4*>(qcodes) + at * 2 + (tx & 63));
      r.sc = __ldg(reinterpret_cast<const uint32_t*>(qscales) + at + (tx & 31));
    } else {
      const uint32_t at = b_pos + ks * 64;
      const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(qcodes) + at);
      r.q.x = q2.x;
      r.q.y = q2.y;
      r.sc = __ldg(qscales + at);
    }
  };
  auto store_b = [&](int buf, const BLoad& r) {
    const int tx = static_cast<int>(threadIdx.x);
    const int g = (tx >> 5) & 1, lane_b = tx & 31;
    const int task = b_task(tx);
    auto put = [&](int tile, uint32_t qx, uint32_t qy, uint32_t sc) {
      nvfp4_dequant16_to_smem(make_uint2(qx, qy), static_cast<uint8_t>(sc),
                              smem->ml.Bs_lo[buf][tile][g][lane_b],
                              smem->ml.Bs_hi[buf][tile][g][lane_b]);
    };
    if constexpr (Vec4) {
      const uint32_t s2 = r.sc >> (g * 16);
      put(task & ~1, r.q.x, r.q.y, s2 & 0xFFu);
      put(task | 1, r.q.z, r.q.w, (s2 >> 8) & 0xFFu);
    } else {
      put(task >> 1, r.q.x, r.q.y, r.sc);
    }
  };

  float cg[3][8] = {};
  float cu[3][8] = {};

  // 4 M-warps x kHalfTiles N-warps. The N-warp is worked out again where it is
  // used, which leaves a register free.
  const int lane_m = static_cast<int>(threadIdx.x) & 31;
  const int wm_init = (static_cast<int>(threadIdx.x) >> 5) / kHalfTiles;
  const int rr0 = wm_init * 8 + (lane_m & 3) + ((lane_m & 16) ? 4 : 0);

  // Rows wm * 8 .. + 7 of a band are this warp's. A tile whose last band is not
  // full leaves some warps with a band less, and they skip it.
  const int my_rows = rows - wm_init * 8;

  // Each step waits in registers on its way from HBM2, kAhead steps of A and of
  // B. It goes to shared memory between the two halves of the multiply before it,
  // so the unpacking runs beside the tensor cores.
  auto load_a = [&](int ks, uint4& r) {
    if (a_pos != kNoRow) {
      const uint32_t at = a_pos + ks * BK;
      r = __ldg(reinterpret_cast<const uint4*>(x + at));
    }
  };
  auto store_a = [&](int buf, const uint4& r) {
    if (a_pos != kNoRow) {
      const int tx = static_cast<int>(threadIdx.x);
      *reinterpret_cast<uint4*>(&smem->ml.As[buf][tx >> 2][(tx & 3) * 8]) = r;
    }
  };

  auto run_kloop = [&]<int kBands, int kAhead>() {
    static_assert(kAhead == 1 || kAhead == 2, "one or two steps ahead");
    constexpr int kBAhead = kAhead > kTurns ? kAhead / kTurns : 1;
    const bool has_last_band = my_rows > (kBands - 1) * 32;
    // This warp brings in the weights of steps `turn`, `turn` + kTurns, ...
    const int warp_b = static_cast<int>(threadIdx.x) >> 5;
    const int turn = kTurns == 1 ? 0 : warp_b / kTasks;
    uint4 a_pf[kAhead];
    BLoad b_pf[kBAhead];
    {
      uint4 a_reg;
      BLoad b_reg;
      load_a(0, a_reg);
      if (turn == 0) load_b(0, b_reg);
      for (int i = 0; i < kAhead; ++i) {
        if (i + 1 < n_ksteps) load_a(i + 1, a_pf[i]);
      }
      for (int i = 0; i < kBAhead; ++i) {
        const int ks = turn == 0 ? (i + 1) * kTurns : i * kTurns + 1;
        if (ks < n_ksteps) load_b(ks, b_pf[i]);
      }
      store_a(0, a_reg);
      if (turn == 0) store_b(0, b_reg);
    }
    __syncthreads();

    auto mma_half = [&](int cur, int g) {
      const int tx = static_cast<int>(threadIdx.x);
      const int ln = tx & 31;
      const int b0_idx = ((tx >> 5) - (rr0 >> 3) * kHalfTiles) * 2;
      if (has_last_band) {
        nvfp4_pf_mma_k16_all_n<kBands>(cg, cu, smem->ml.As[cur],
                                       smem->ml.Bs_lo[cur], smem->ml.Bs_hi[cur],
                                       b0_idx, g, ln, rr0);
      } else if constexpr (kBands >= 2) {
        nvfp4_pf_mma_k16_all_n<kBands - 1>(
            cg, cu, smem->ml.As[cur], smem->ml.Bs_lo[cur], smem->ml.Bs_hi[cur],
            b0_idx, g, ln, rr0);
      }
    };
    // kSlot = ks % kAhead: which registers hold step ks + 1.
    auto step = [&]<int kSlot>(int ks) {
      const int cur = kAhead == 1 ? ks & 1 : kSlot & 1;
      const int next = ks + 1;
      mma_half(cur, 0);
      if (next < n_ksteps) {
        store_a(cur ^ 1, a_pf[kSlot]);
        if (next + kAhead < n_ksteps) load_a(next + kAhead, a_pf[kSlot]);
        if (kTurns == 1 || (next & 1) == turn) {
          BLoad& b = b_pf[(kSlot / kTurns) % kBAhead];
          store_b(cur ^ 1, b);
          if (next + kBAhead * kTurns < n_ksteps) {
            load_b(next + kBAhead * kTurns, b);
          }
        }
      }
      mma_half(cur, 1);
      if (next < n_ksteps) __syncthreads();
    };
    for (int ks = 0; ks < n_ksteps; ks += kAhead) {
      step.template operator()<0>(ks);
      if constexpr (kAhead == 2) {
        if (ks + 1 < n_ksteps) step.template operator()<1>(ks + 1);
      }
    }
  };
  if (rows > 64) {
    run_kloop.template operator()<3, 1>();
  } else if (rows > 32) {
    run_kloop.template operator()<2, 1>();
  } else {
    // One band is computed faster than its weights arrive.
    run_kloop.template operator()<1, 2>();
  }

  // Banded 32-row epilogue: 32 * kVecsPerRow == kThreads (exact 1:1 store).
  __syncthreads();
  const int tx_ep = static_cast<int>(threadIdx.x);
  const int wid_ep = tx_ep >> 5;
  const int lane_ep = tx_ep & 31;
  const int wm_ep = wid_ep / kHalfTiles;
  const int wn_ep = wid_ep - wm_ep * kHalfTiles;
  const int e_ep = s_meta[0];
  const int m_start_ep = s_meta[1];
  const int rows_ep = s_meta[2];
  const float ep_sc = nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f;
  const int qp = (lane_ep >> 2) & 3;
  const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
  const int col_a = (lane_ep & 2);
  const int nbase = wn_ep * 32 + qp * 8;
  const int er = tx_ep / kVecsPerRow;
  const int ec8 = (tx_ep - er * kVecsPerRow) * 8;

  auto flush_band = [&](const float (&bg)[8], const float (&bu)[8], int mb,
                        bool has_next_band) {
    const int base_row = mb * 32;
    const int r0 = wm_ep * 8 + row_a;
    const int r2 = r0 + 2;
    if (base_row + r0 < rows_ep) {
      *reinterpret_cast<half2*>(&smem->s_out[r0][nbase + col_a]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[0], bg[1], bu[0], bu[1], ep_sc,
                                     swiglu_limit);
      *reinterpret_cast<half2*>(&smem->s_out[r0][nbase + col_a + 4]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[4], bg[5], bu[4], bu[5], ep_sc,
                                     swiglu_limit);
    }
    if (base_row + r2 < rows_ep) {
      *reinterpret_cast<half2*>(&smem->s_out[r2][nbase + col_a]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[2], bg[3], bu[2], bu[3], ep_sc,
                                     swiglu_limit);
      *reinterpret_cast<half2*>(&smem->s_out[r2][nbase + col_a + 4]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[6], bg[7], bu[6], bu[7], ep_sc,
                                     swiglu_limit);
    }
    __syncthreads();
    if (base_row + er < rows_ep) {
      const uint4 v = *reinterpret_cast<const uint4*>(&smem->s_out[er][ec8]);
      nvfp4_pf_stg_cs_u4(
          act_sorted + static_cast<size_t>(m_start_ep + base_row + er) * kInter +
              ec8,
          v);
    }
    if (has_next_band) __syncthreads();
  };

  flush_band(cg[0], cu[0], 0, rows_ep > 32);
  if (rows_ep > 32) {
    flush_band(cg[1], cu[1], 1, rows_ep > 64);
  }
  if (rows_ep > 64) {
    flush_band(cg[2], cu[2], 2, false);
  }
}

template <typename Fn>
static void set_w13_all_n_smem(Fn* fn, int smem_bytes) {
  cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       smem_bytes);
}

static void configure_w13_all_n_smem() {
  constexpr int kSmem5 = static_cast<int>(sizeof(SharedW13AllN<5>));
  constexpr int kSmem4 = static_cast<int>(sizeof(SharedW13AllN<4>));
  static_assert(kSmem5 == 56320, "SharedW13AllN<5> expected 56,320 B");
  static_assert(kSmem4 == 48128, "SharedW13AllN<4> expected 48,128 B");
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, false, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, false, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, true, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, true, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, false, 4>, kSmem4);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, false, 4>, kSmem4);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, true, 4>, kSmem4);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, true, 4>, kSmem4);
}

template <bool Vec4, bool IsGeglu>
static bool try_launch_w13_all_n(int32_t max_tiles, cudaStream_t cs,
                                 const OnecatMoeNvfp4GroupedDesc* d,
                                 half* inter_sorted, const int32_t* sorted_tok,
                                 const int32_t* tile_exp,
                                 const int32_t* tile_start,
                                 const int32_t* tile_count,
                                 const int32_t* num_tiles_p) {
  if (d->num_tokens < 512) return false;
  const dim3 g1(static_cast<unsigned>(max_tiles));
  if (d->intermediate_size == 160) {
    constexpr size_t kSmem = sizeof(SharedW13AllN<5>);
    nvfp4_pf_w13_all_n_kernel<Vec4, IsGeglu, 5><<<g1, 640, kSmem, cs>>>(
        static_cast<const uint8_t*>(d->w13_codes),
        static_cast<const uint8_t*>(d->w13_scales), d->w13_gscales,
        d->w13_global_scale_host, static_cast<const half*>(d->hidden_states),
        inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p,
        d->hidden_size, d->swiglu_limit);
    return true;
  }
  if (d->intermediate_size == 128) {
    constexpr size_t kSmem = sizeof(SharedW13AllN<4>);
    nvfp4_pf_w13_all_n_kernel<Vec4, IsGeglu, 4><<<g1, 512, kSmem, cs>>>(
        static_cast<const uint8_t*>(d->w13_codes),
        static_cast<const uint8_t*>(d->w13_scales), d->w13_gscales,
        d->w13_global_scale_host, static_cast<const half*>(d->hidden_states),
        inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p,
        d->hidden_size, d->swiglu_limit);
    return true;
  }
  return false;
}

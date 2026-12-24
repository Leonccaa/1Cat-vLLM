// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Resident-As NVFP4 MoE Prefill W2 (SM70).
// Included inside the anonymous namespace of skinny_moe_nvfp4_prefill.cu.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

// Resident-As multi-slice W2 fast path (K <= kMaxK, K % 32 == 0, cur_slices >= 4):
// Loads act_sorted[BM, K] ONCE per CTA into persistent SMEM As[BM][kMaxK + 8]
// (32,256 B for BM=96, kMaxK=160) and amortizes it across up to 4 consecutive
// BN=128 slices (5 CTAs/tile for H=2560, 4 CTAs/tile for H=2048).
// The weights of all slices come in as one run of steps of 32 k. A band of
// results (s_out[32][136], 8,704 B) goes over the buffer of the slice's last step
// and the 512 B between the two buffers, so the other buffer already holds the
// next slice's first step. 49,152 B -> 2 CTAs/SM @ 96 KiB, 128 regs/thread
// budget -> guaranteed lmem == 0B.
template <bool Vec4, int kMaxK>
__global__ __launch_bounds__(256, 2) void nvfp4_pf_w2_resident_as_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int cur_slices, int y_stride) {
  constexpr int BM = kNvfp4PfTileM;  // 96 (3 x 32-row bands)
  constexpr int BK = 32;
  constexpr int MB = 3;
  constexpr int kSlicesPerCta = 4;
  constexpr int kMaxKSteps = kMaxK / BK;
  constexpr int AS_STRIDE = kMaxK + 8;  // 168 = 160 + 8 (bank-conflict-free)
  static_assert(kMaxK % BK == 0, "kMaxK must be a multiple of BK=32");
  static_assert(AS_STRIDE % 8 == 0, "AS_STRIDE must preserve 16B alignment");
  // vec4: 16 bytes hold both k16 halves of a step, so one warp unpacks both, and
  // half of the warps bring in the even steps, half the odd ones. qpn2: every
  // warp has a load of its own in every step.
  constexpr int kTurns = Vec4 ? 2 : 1;
  constexpr int kTasks = 8 / kTurns;

  const int n_slice_groups = (cur_slices + kSlicesPerCta - 1) / kSlicesPerCta;
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_slice_groups;
  if (t_idx >= __ldg(num_tiles)) return;
  const int sg = bid - t_idx * n_slice_groups;
  const int local_n_blk0 = sg * kSlicesPerCta;
  if (local_n_blk0 >= cur_slices) return;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;
  const int wn = wid & 1;

  struct BStep {
    uint4 lo[4][2][32];
    uint4 hi[4][2][32];
  };
  using OutBand = half[32][136];
  struct SharedW2ResidentAs {
    half As[BM][AS_STRIDE];  // 32,256 B (96 * 168 * 2)
    uint4 rest[1056];        // 16,896 B: BStep, 512 B, BStep
  };
  static_assert(sizeof(BStep) == 8192 && sizeof(OutBand) == 8704);
  static_assert(sizeof(SharedW2ResidentAs) == 49152,
                "SharedW2ResidentAs must be 48 KiB -> 2 CTAs/SM @ 96 KiB");
  __shared__ __align__(16) SharedW2ResidentAs smem;
  auto step_buf = [&](int buf) -> BStep& {
    return *reinterpret_cast<BStep*>(&smem.rest[buf * 544]);
  };
  auto out_over = [&](int buf) -> OutBand& {
    return *reinterpret_cast<OutBand*>(&smem.rest[buf * 512]);
  };

  const int n_ksteps = K >> 5;
  const int n_tiles = N >> 5;
  const int n_sl = min(kSlicesPerCta, cur_slices - local_n_blk0);
  const int n_steps = n_sl * n_ksteps;
  const int task = wid % kTasks;
  const int turn = wid / kTasks;
  const int b_tn0 =
      (n_blk_base + local_n_blk0) * 4 + (Vec4 ? task : task >> 1);
  // step / n_ksteps for steps of at most kSlicesPerCta * kMaxKSteps = 20.
  const int per_slice = (256 + n_ksteps - 1) / n_ksteps;

  struct BLoad {
    uint4 q;
    uint32_t sc;
  };
  // Reads this warp's weights of a step, counted over the slices of the CTA.
  auto load_step = [&](int step, BLoad& r) {
    if (step >= n_steps) return;
    const int sl_b = (step * per_slice) >> 8;
    const int ks_b = step - sl_b * n_ksteps;
    const int tn = b_tn0 + sl_b * 4;
    if (tn >= n_tiles) {
      r.q = make_uint4(0u, 0u, 0u, 0u);
      r.sc = 0u;
      return;
    }
    const uint32_t at =
        static_cast<uint32_t>((e * n_tiles + tn) * n_ksteps + ks_b);
    if constexpr (Vec4) {
      const uint32_t v = at * 32u + lane;
      r.q = __ldg(reinterpret_cast<const uint4*>(qcodes) + v);
      r.sc = __ldg(reinterpret_cast<const uint16_t*>(qscales) + v);
    } else {
      const uint32_t v = (at * 2u + (task & 1)) * 32u + lane;
      const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(qcodes) + v);
      r.q.x = q2.x;
      r.q.y = q2.y;
      r.sc = __ldg(qscales + v);
    }
  };
  auto store_step = [&](int buf, const BLoad& r) {
    BStep& b = step_buf(buf);
    auto put = [&](int tile, int g, uint32_t qx, uint32_t qy, uint32_t sc) {
      nvfp4_dequant16_to_smem(make_uint2(qx, qy), static_cast<uint8_t>(sc),
                              b.lo[tile][g][lane], b.hi[tile][g][lane]);
    };
    if constexpr (Vec4) {
      put(task, 0, r.q.x, r.q.y, r.sc & 0xFFu);
      put(task, 1, r.q.z, r.q.w, (r.sc >> 8) & 0xFFu);
    } else {
      put(task >> 1, task & 1, r.q.x, r.q.y, r.sc);
    }
  };

  // Weights on their way: a warp's step n (n > 0) waits in b_pf0 or b_pf1, by
  // (n / kTurns) & 1.
  BLoad b_pf0, b_pf1;
  {
    BLoad first;
    if (turn == 0) load_step(0, first);
    if constexpr (kTurns == 2) {
      load_step(turn == 0 ? 4 : 1, b_pf0);
      load_step(turn == 0 ? 2 : 3, b_pf1);
    } else {
      load_step(2, b_pf0);
      load_step(1, b_pf1);
    }
    // Load act_sorted[BM, K] ONCE per CTA into resident smem.As with full MLP.
    const int a_r0 = tid >> 2;
    const int a_c = (tid & 3) * 8;
    auto load_ksteps = [&](int row, uint4 (&buf)[kMaxKSteps]) {
      if (row >= rows) return;
      const half* ptr =
          act_sorted + static_cast<size_t>(m_start + row) * K + a_c;
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        if (ks < n_ksteps) {
          buf[ks] = __ldg(reinterpret_cast<const uint4*>(ptr + ks * BK));
        }
      }
    };
    auto store_ksteps = [&](int row, const uint4 (&buf)[kMaxKSteps]) {
      if (row >= rows) return;
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        if (ks < n_ksteps) {
          *reinterpret_cast<uint4*>(&smem.As[row][ks * BK + a_c]) = buf[ks];
        }
      }
    };
    uint4 a_buf0[kMaxKSteps];
    load_ksteps(a_r0, a_buf0);
    if (rows > 64 && tid < 128) {
      uint4 a_buf1[kMaxKSteps];
      load_ksteps(a_r0 + 64, a_buf1);
      store_ksteps(a_r0, a_buf0);
      store_ksteps(a_r0 + 64, a_buf1);
    } else {
      store_ksteps(a_r0, a_buf0);
    }
    if (turn == 0) store_step(0, first);
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;
  const int rr0 = wm * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  const float ep_sc = nvfp4_load_gscale(gscales, e, gscale_host) * 128.0f *
                      nvfp4_load_expert_scale(per_expert_scale, e);
  // Rows wm * 8 .. + 7 of a band are this warp's. A tile whose last band is not
  // full leaves some warps with a band less, and they skip it.
  const int my_rows = rows - wm * 8;

  int step = 0;
#pragma unroll 1
  for (int sl = 0; sl < n_sl; ++sl) {
    const int local_n_blk = local_n_blk0 + sl;
    const int n_blk = n_blk_base + local_n_blk;
    const int tn0 = (n_blk * 2 + wn) * 2;
    const bool v0_col = (tn0 < n_tiles);
    const bool v1_col = (tn0 + 1 < n_tiles);

    float c0[MB][8] = {};
    float c1[MB][8] = {};

    auto run_res_kloop = [&]<int kBands>() {
      const bool has_last_band = my_rows > (kBands - 1) * 32;
      auto mma_half = [&](int ks, int g) {
        const BStep& b = step_buf(step & 1);
        if (has_last_band) {
          nvfp4_pf_mma_k16_bands<kBands, 32>(c0, c1, smem.As, b.lo, b.hi,
                                             b0_idx, b1_idx, g, lane, rr0,
                                             ks * BK + g * 16);
        } else if constexpr (kBands >= 2) {
          nvfp4_pf_mma_k16_bands<kBands - 1, 32>(c0, c1, smem.As, b.lo, b.hi,
                                                 b0_idx, b1_idx, g, lane, rr0,
                                                 ks * BK + g * 16);
        }
      };
#pragma unroll 1
      for (int ks = 0; ks < n_ksteps; ++ks) {
        mma_half(ks, 0);
        // The next step goes to the other buffer between the two halves of this
        // one, so the unpacking runs beside the tensor cores.
        const int next = step + 1;
        if (next < n_steps && (kTurns == 1 || (next & 1) == turn)) {
          if (((next / kTurns) & 1) == 0) {
            store_step(next & 1, b_pf0);
            load_step(next + 2 * kTurns, b_pf0);
          } else {
            store_step(next & 1, b_pf1);
            load_step(next + 2 * kTurns, b_pf1);
          }
        }
        mma_half(ks, 1);
        __syncthreads();
        ++step;
      }
    };
    if (rows > 64) {
      run_res_kloop.template operator()<3>();
    } else if (rows > 32) {
      run_res_kloop.template operator()<2>();
    } else {
      run_res_kloop.template operator()<1>();
    }

    nvfp4_pf_w2_flush_all(out_over((step - 1) & 1), c0, c1, v0_col, v1_col, wm,
                          row_a, col_a, nb0, nb1, ep_sc, rows, tid, m_start,
                          n_blk * 128, local_n_blk * 128, N, y_stride, y_slots);
    if (sl + 1 < n_sl) __syncthreads();
  }
}

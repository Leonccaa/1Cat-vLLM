// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 Grouped Gated NVFP4 W13 Prefill TensorCore.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#pragma once

// ============================================================================
// Grouped Turing TensorCore Gated NVFP4 W13 + SwiGLU/GeGLU (QPN2 & RAW)
//   4 warps (128 threads), warp-level Gate/Up split (zero doubled acc regs!).
//   QPN2 is instantiated with BM=16 only, BM=64 and BM=32 serve RAW:
//     BM=64: 2 M-warps x (Gate, Up), BN_half=32, union SMEM = 10.5 KiB
//     BM=32: 2 M-warps x (Gate, Up), BN_half=32, union SMEM =  5.3 KiB
//     BM=16: 2 N-warps x (Gate, Up), BN_half=64, union SMEM =  4.2 KiB
// ============================================================================
template <bool IS_RAW, int kBM, bool IS_SOFTCAP = false, bool S6 = false>
__global__
__launch_bounds__(128, (kBM == 64) ? 3 : 4) void moe_fp4_qpn2_tc_w13_sm75_kernel(
    const half* __restrict__ a_in, const void* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t inter_size, int32_t hidden_size, int32_t top_k, float swiglu_limit,
    OnecatMoeActivation act, float up_softcap = 0.0f) {
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;  // 40 halves = 80 B (bank-free ldmatrix_x4)
  constexpr int kMw = (kBM >= 32) ? 2 : 1;
  constexpr int kNw = (kBM >= 32) ? 1 : 2;
  constexpr int kBNHalf = kNw * 32;
  constexpr int kMTiles = (kBM / kMw) / 16;   // 2 for BM=64, 1 for BM=32/16
  constexpr int kTotalVecs = kBM * (kBK / 8);  // 256 / 128 / 64
  constexpr int kLoadIters = (kTotalVecs + 127) / 128;

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeFp4TileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBNHalf;
  if (n_base >= inter_size) return;

  union SmemW13 {
    half A[2][kBM * kStride];
    float gate[kBM * kBNHalf];
  };
  __shared__ __align__(16) SmemW13 smem;
  __shared__ int32_t s_tok[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int32_t is_up = warp >> 1;
  const int32_t sub = warp & 1;
  const int32_t mw = (kBM >= 32) ? sub : 0;
  const int32_t nw = (kBM >= 32) ? 0 : sub;

  if (tid < kBM) {
    s_tok[tid] = (tid < cnt) ? (__ldg(perm + beg + tid) / top_k) : -1;
  }
  __syncthreads();

  const int32_t n_tiles_inter = inter_size >> 5;
  const int32_t n_tiles_full = 2 * n_tiles_inter;
  const int32_t qpn_tile_half = (n_base >> 5) + nw;
  const bool n_valid = (qpn_tile_half < n_tiles_inter);
  const int32_t qpn_tile = qpn_tile_half + (is_up ? n_tiles_inter : 0);
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t g32_cnt = hidden_size >> 5;

  const uint2* ec =
      static_cast<const uint2*>(w13_codes) +
      (static_cast<size_t>(e) * n_tiles_full + qpn_tile) * g16_cnt * 32u + lane;
  const uint8_t* es =
      w13_scales +
      (static_cast<size_t>(e) * n_tiles_full + qpn_tile) * g16_cnt * 32u + lane;
  // Six-bit planes; tiles beyond the intermediate size have none.
  static_assert(!S6 || !IS_RAW);
  [[maybe_unused]] S6TiledSrc planes{};
  if constexpr (S6) {
    if (n_valid) {
      planes = S6TiledSrc::open(
          w13_scales, static_cast<size_t>(e) * n_tiles_full + qpn_tile,
          g16_cnt, lane);
    }
  }
  const int32_t n_full = 2 * inter_size;
  const uint8_t* ec_raw = static_cast<const uint8_t*>(w13_codes) +
                          static_cast<size_t>(e) * n_full * (hidden_size >> 1);
  const uint8_t* es_raw =
      w13_scales + static_cast<size_t>(e) * n_full * g16_cnt;

  auto prefetch_A_regs = [&](int32_t g32, uint4 reg_a[kLoadIters]) {
    const int32_t k_base = g32 << 5;
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kTotalVecs) {
        const int32_t r = v >> 2;
        const int32_t c8 = v & 3;
        const int32_t tok = s_tok[r];
        reg_a[it] =
            (tok >= 0)
                ? __ldg(reinterpret_cast<const uint4*>(
                      a_in + static_cast<size_t>(tok) * hidden_size + k_base +
                      c8 * 8))
                : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_A_regs = [&](int32_t stage, const uint4 reg_a[kLoadIters]) {
    half* dst_base = smem.A[stage];
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kTotalVecs) {
        const int32_t r = v >> 2;
        const int32_t c8 = v & 3;
        *reinterpret_cast<uint4*>(dst_base + r * kStride + c8 * 8) = reg_a[it];
      }
    }
  };

  float acc[kMTiles][4][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      acc[mi][cb][0] = 0.f;
      acc[mi][cb][1] = 0.f;
      acc[mi][cb][2] = 0.f;
      acc[mi][cb][3] = 0.f;
    }
  }

  {
    uint4 init_a[kLoadIters]{};
    prefetch_A_regs(0, init_a);
    store_A_regs(0, init_a);
  }
  __syncthreads();

  for (int32_t g32 = 0; g32 < g32_cnt; ++g32) {
    const int32_t cur_stage = g32 & 1;
    uint4 next_a[kLoadIters]{};
    if (g32 + 1 < g32_cnt) {
      prefetch_A_regs(g32 + 1, next_a);
    }

    if (n_valid) {
      const half* a_smem = smem.A[cur_stage];
      const int32_t g0 = g32 * 2;
      uint4 af0[kMTiles];
      uint4 af1[kMTiles];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        const int32_t r = mw * (kMTiles * 16) + mi * 16 + (lane & 15);
        const int32_t c0 = (lane >> 4) << 3;
        af0[mi] = ldmatrix_x4<false>(smem_u32_addr(a_smem + r * kStride + c0));
        af1[mi] =
            ldmatrix_x4<false>(smem_u32_addr(a_smem + r * kStride + 16 + c0));
      }

      if constexpr (IS_RAW) {
        const int qbase = g_id << 2;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int32_t col_w = qpn_tile * 32 + cb * 8 + g_id;
          const uint32_t* cr32 = reinterpret_cast<const uint32_t*>(
              ec_raw + static_cast<size_t>(col_w) * (hidden_size >> 1) +
              static_cast<size_t>(g32) * 16u);
          const uint16_t s16 = __ldg(reinterpret_cast<const uint16_t*>(
              es_raw + static_cast<size_t>(col_w) * g16_cnt + g0));
          const half2 sc0 =
              fp8_e4m3_to_half2_pow7_dup(static_cast<uint8_t>(s16 & 0xFFu));
          const half2 sc1 = fp8_e4m3_to_half2_pow7_dup(
              static_cast<uint8_t>((s16 >> 8) & 0xFFu));
          const uint32_t w_lane = __ldg(cr32 + t_id);
          const uint32_t w0 = __shfl_sync(0xffffffffu, w_lane, qbase + 0);
          const uint32_t w1 = __shfl_sync(0xffffffffu, w_lane, qbase + 1);
          const uint32_t w2 = __shfl_sync(0xffffffffu, w_lane, qbase + 2);
          const uint32_t w3 = __shfl_sync(0xffffffffu, w_lane, qbase + 3);
          const uint32_t bshift = static_cast<uint32_t>(t_id << 3);
          const uint32_t b0_0 = dequant_raw_byte_u32(
              static_cast<uint8_t>((w0 >> bshift) & 0xFFu), sc0);
          const uint32_t b1_0 = dequant_raw_byte_u32(
              static_cast<uint8_t>((w1 >> bshift) & 0xFFu), sc0);
          const uint32_t b0_1 = dequant_raw_byte_u32(
              static_cast<uint8_t>((w2 >> bshift) & 0xFFu), sc1);
          const uint32_t b1_1 = dequant_raw_byte_u32(
              static_cast<uint8_t>((w3 >> bshift) & 0xFFu), sc1);
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            mma_m16n8k8_pair_f16_f32(acc[mi][cb][0], acc[mi][cb][1],
                                     acc[mi][cb][2], acc[mi][cb][3], af0[mi].x,
                                     af0[mi].y, af0[mi].z, af0[mi].w, b0_0,
                                     b1_0);
            mma_m16n8k8_pair_f16_f32(acc[mi][cb][0], acc[mi][cb][1],
                                     acc[mi][cb][2], acc[mi][cb][3], af1[mi].x,
                                     af1[mi].y, af1[mi].z, af1[mi].w, b0_1,
                                     b1_1);
          }
        }
      } else {
        const uint2 q0 = __ldg(ec + static_cast<size_t>(g0) * 32u);
        const uint2 q1 = __ldg(ec + static_cast<size_t>(g0 + 1) * 32u);
        uint32_t sc0_u, sc1_u;
        if constexpr (S6) {
          sc0_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(planes.at(g0)));
          sc1_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(planes.at(g0 + 1)));
        } else {
          sc0_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(
              __ldg(es + static_cast<size_t>(g0) * 32u)));
          sc1_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(
              __ldg(es + static_cast<size_t>(g0 + 1) * 32u)));
        }
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int sl = qpn2_lane_from_col(cb * 8 + g_id);
          const uint32_t q0x = __shfl_sync(0xffffffffu, q0.x, sl);
          const uint32_t q0y = __shfl_sync(0xffffffffu, q0.y, sl);
          const uint32_t s0 = __shfl_sync(0xffffffffu, sc0_u, sl);
          const uint32_t q1x = __shfl_sync(0xffffffffu, q1.x, sl);
          const uint32_t q1y = __shfl_sync(0xffffffffu, q1.y, sl);
          const uint32_t s1 = __shfl_sync(0xffffffffu, sc1_u, sl);
          uint32_t b0_0, b1_0, b0_1, b1_1;
          dequant_qpn2_pair_u32(q0x, q0y, *reinterpret_cast<const half2*>(&s0),
                                sh, b0_0, b1_0);
          dequant_qpn2_pair_u32(q1x, q1y, *reinterpret_cast<const half2*>(&s1),
                                sh, b0_1, b1_1);
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            mma_m16n8k8_pair_f16_f32(acc[mi][cb][0], acc[mi][cb][1],
                                     acc[mi][cb][2], acc[mi][cb][3], af0[mi].x,
                                     af0[mi].y, af0[mi].z, af0[mi].w, b0_0,
                                     b1_0);
            mma_m16n8k8_pair_f16_f32(acc[mi][cb][0], acc[mi][cb][1],
                                     acc[mi][cb][2], acc[mi][cb][3], af1[mi].x,
                                     af1[mi].y, af1[mi].z, af1[mi].w, b0_1,
                                     b1_1);
          }
        }
      }
    }

    if (g32 + 1 < g32_cnt) {
      store_A_regs(cur_stage ^ 1, next_a);
      __syncthreads();
    }
  }

  // Ensure all warps finish reading smem.A before Gate warps reuse smem.gate!
  __syncthreads();

  const float gs =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + e) : gscale_host;
  const float mult = gs * 128.0f;

  if (is_up == 0 && n_valid) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
      const int32_t r1 = r0 + 8;
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int32_t lc = nw * 32 + cb * 8 + 2 * t_id;
        if (r0 < cnt) {
          smem.gate[r0 * kBNHalf + lc] = acc[mi][cb][0] * mult;
          smem.gate[r0 * kBNHalf + lc + 1] = acc[mi][cb][1] * mult;
        }
        if (r1 < cnt) {
          smem.gate[r1 * kBNHalf + lc] = acc[mi][cb][2] * mult;
          smem.gate[r1 * kBNHalf + lc + 1] = acc[mi][cb][3] * mult;
        }
      }
    }
  }
  __syncthreads();

  if (is_up == 1 && n_valid) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
      const int32_t r1 = r0 + 8;
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int32_t lc = nw * 32 + cb * 8 + 2 * t_id;
        const int32_t col = n_base + lc;
        if (r0 < cnt) {
          const float g0 = smem.gate[r0 * kBNHalf + lc];
          const float g1 = smem.gate[r0 * kBNHalf + lc + 1];
          const float u0 = acc[mi][cb][0] * mult;
          const float u1 = acc[mi][cb][1] * mult;
          const half h0 = __float2half_rn(
              IS_SOFTCAP ? apply_softcap_swiglu_pf(g0, u0, swiglu_limit, up_softcap)
                         : apply_gated_act(g0, u0, swiglu_limit, act));
          const half h1 = __float2half_rn(
              IS_SOFTCAP ? apply_softcap_swiglu_pf(g1, u1, swiglu_limit, up_softcap)
                         : apply_gated_act(g1, u1, swiglu_limit, act));
          *reinterpret_cast<half2*>(
              inter_sorted + static_cast<size_t>(beg + r0) * inter_size + col) =
              __halves2half2(h0, h1);
        }
        if (r1 < cnt) {
          const float g2 = smem.gate[r1 * kBNHalf + lc];
          const float g3 = smem.gate[r1 * kBNHalf + lc + 1];
          const float u2 = acc[mi][cb][2] * mult;
          const float u3 = acc[mi][cb][3] * mult;
          const half h2 = __float2half_rn(
              IS_SOFTCAP ? apply_softcap_swiglu_pf(g2, u2, swiglu_limit, up_softcap)
                         : apply_gated_act(g2, u2, swiglu_limit, act));
          const half h3 = __float2half_rn(
              IS_SOFTCAP ? apply_softcap_swiglu_pf(g3, u3, swiglu_limit, up_softcap)
                         : apply_gated_act(g3, u3, swiglu_limit, act));
          *reinterpret_cast<half2*>(
              inter_sorted + static_cast<size_t>(beg + r1) * inter_size + col) =
              __halves2half2(h2, h3);
        }
      }
    }
  }
}

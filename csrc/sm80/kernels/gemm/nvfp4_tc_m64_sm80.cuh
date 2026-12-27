// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Single-Pass Weight-Reusing Cooperative NVFP4 QPN2
// TensorCore Kernel (M = 9..64, gridDim.y == 1, ZERO __shfl_sync, ZERO bank
// conflicts via kStride=72, 1 barrier per K=64 tile).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

// Cooperative 128-thread (4-warp) double-buffered NVFP4 QPN2 TensorCore GEMM
// for M = 2..64. Single barrier per K=64 tile, ZERO __shfl_sync, ZERO SMEM bank
// conflicts via XOR swizzle c8 ^ (row & 7), optional deterministic Split-K when
// N/32 < 324:
//   kBM=8  (2..8)   : 10.25/18.25 KiB SMEM (1 M-warp x 4 N-warps, half s_A!)
//   kBM=16 (9..16)  : 12.5 /20.5  KiB SMEM (1 M-warp x 4 N-warps)
//   kBM=32 (17..32) : 17.0 /25.0  KiB SMEM (2 M-warps x 2 N-warps)
//   kBM=64 (33..64) : 26.0 /34.0  KiB SMEM (4 M-warps x 1 N-warp)
template <int kBM, bool FUSE_SILU, bool WRITE_K16 = false, bool SPLIT_K = false>
__global__ __launch_bounds__(128, (kBM == 64 && FUSE_SILU) ? 4 : 5)
void nvfp4_qpn2_tc_coop_sm80_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16,
    float* __restrict__ partial, int m_actual, int n_out, int k, int split_k) {
  constexpr int kBN = 32;
  constexpr int kBK = 64;
  constexpr int kStride = 72;  // s_A stride: 72 halves = 144B (0 bank conflict)
  constexpr int kMw = (kBM >= 16) ? (kBM / 16) : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kNb = (kBN / kNw) / 8;

  __shared__ __align__(16) half s_A[2][kBM * kStride];
  __shared__ __align__(16) half s_Bg[2][kBN * kBK];
  __shared__ __align__(16) half s_Bu[2][(FUSE_SILU ? kBN : 1) * kBK];

  const int tile = static_cast<int>(blockIdx.x);
  const int kz = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int mw = warp / kNw;
  const int nw = warp % kNw;

  const int groups = k >> 4;
  const int g64_cnt = k >> 6;
  const int g64_per = SPLIT_K ? ((g64_cnt + split_k - 1) / split_k) : g64_cnt;
  const int g64_beg = SPLIT_K ? (kz * g64_per) : 0;
  const int g64_end = SPLIT_K ? min(g64_cnt, g64_beg + g64_per) : g64_cnt;
  const int num_iters = g64_end - g64_beg;
  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * tile_stride + lane;
  const int col_loc = qpn2_col_from_lane(lane);
  const int sw_c8_0 = (warp * 2) ^ (col_loc & 7);
  const int sw_c8_1 = (warp * 2 + 1) ^ (col_loc & 7);

  auto load_A_stage = [&](int g64, int stage) {
    half* dst = s_A[stage];
    const int k_base = g64 << 6;
    constexpr int kTotalVecs = kBM * (kBK / 8);
#pragma unroll
    for (int v = tid; v < kTotalVecs; v += 128) {
      const int r = v >> 3;
      const int c8 = v & 7;
      const bool ok = (r < m_actual);
      const half* gptr =
          ok ? (a_fp16 + static_cast<size_t>(r) * k + k_base + c8 * 8) : a_fp16;
      onecat::sm80::cp_async16_cg_zfill(dst + r * kStride + c8 * 8, gptr, ok);
    }
    onecat::sm80::cp_async_commit();
  };

  auto prefetch_B = [&](int g64, uint2& qg_o, uint8_t& sg_o, uint2& qu_o, uint8_t& su_o) {
    const size_t goff = static_cast<size_t>((g64 << 2) + warp) * 32u;
    qg_o = __ldcs(c_base + goff);
    sg_o = __ldg(s_base + goff);
    if constexpr (FUSE_SILU) {
      qu_o = __ldcs(c_base + up_tile_off + goff);
      su_o = __ldg(s_base + up_tile_off + goff);
    }
  };

  auto store_B_stage = [&](uint2 qg, uint8_t sg, uint2 qu, uint8_t su, int stage) {
    const half2 scg = fp8_e4m3_to_half2_pow7_dup(sg);
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    dequant_e2m1x8_qpn2<true>(qg.x, scg, w0, w1, w2, w3);
    dequant_e2m1x8_qpn2<true>(qg.y, scg, w4, w5, w6, w7);
    half* dg = &s_Bg[stage][col_loc * kBK];
    *reinterpret_cast<uint4*>(dg + sw_c8_0 * 8) = make_uint4(
        pack_h2_u32(w0), pack_h2_u32(w1), pack_h2_u32(w2), pack_h2_u32(w3));
    *reinterpret_cast<uint4*>(dg + sw_c8_1 * 8) = make_uint4(
        pack_h2_u32(w4), pack_h2_u32(w5), pack_h2_u32(w6), pack_h2_u32(w7));
    if constexpr (FUSE_SILU) {
      const half2 scu = fp8_e4m3_to_half2_pow7_dup(su);
      dequant_e2m1x8_qpn2<true>(qu.x, scu, w0, w1, w2, w3);
      dequant_e2m1x8_qpn2<true>(qu.y, scu, w4, w5, w6, w7);
      half* du = &s_Bu[stage][col_loc * kBK];
      *reinterpret_cast<uint4*>(du + sw_c8_0 * 8) = make_uint4(
          pack_h2_u32(w0), pack_h2_u32(w1), pack_h2_u32(w2), pack_h2_u32(w3));
      *reinterpret_cast<uint4*>(du + sw_c8_1 * 8) = make_uint4(
          pack_h2_u32(w4), pack_h2_u32(w5), pack_h2_u32(w6), pack_h2_u32(w7));
    }
  };

  float cg[kNb][4];
  float cu[FUSE_SILU ? kNb : 1][4];
#pragma unroll
  for (int nb = 0; nb < kNb; ++nb) {
    cg[nb][0] = 0.f; cg[nb][1] = 0.f; cg[nb][2] = 0.f; cg[nb][3] = 0.f;
    if constexpr (FUSE_SILU) {
      cu[nb][0] = 0.f; cu[nb][1] = 0.f; cu[nb][2] = 0.f; cu[nb][3] = 0.f;
    }
  }

  const int r0 = mw * 16 + g_id;
  const int r1 = r0 + 8;

  if (num_iters > 0) {
    uint2 qg_p = make_uint2(0u, 0u), qu_p = make_uint2(0u, 0u);
    uint8_t sg_p = 0u, su_p = 0u;
    load_A_stage(g64_beg, 0);
    prefetch_B(g64_beg, qg_p, sg_p, qu_p, su_p);
    store_B_stage(qg_p, sg_p, qu_p, su_p, 0);
    onecat::sm80::cp_async_wait<0>();
    __syncthreads();

    for (int iter = 0; iter < num_iters; ++iter) {
      const int cur = iter & 1;
      const int nxt = cur ^ 1;
      const bool has_nxt = (iter + 1 < num_iters);
      if (has_nxt) {
        load_A_stage(g64_beg + iter + 1, nxt);
        prefetch_B(g64_beg + iter + 1, qg_p, sg_p, qu_p, su_p);
      }

      const half* a_sm = s_A[cur];
      const half* bg_sm = s_Bg[cur];
      const half* bu_sm = s_Bu[cur];
#pragma unroll
      for (int ks = 0; ks < 64; ks += 16) {
        const int c8_lo = (ks >> 3) ^ g_id;
        const int c8_hi = ((ks >> 3) + 1) ^ g_id;
        const uint32_t a0 =
            *reinterpret_cast<const uint32_t*>(a_sm + r0 * kStride + ks + 2 * t_id);
        const uint32_t a1 =
            (kBM >= 16)
                ? *reinterpret_cast<const uint32_t*>(a_sm + r1 * kStride + ks + 2 * t_id)
                : 0u;
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
            a_sm + r0 * kStride + ks + 2 * t_id + 8);
        const uint32_t a3 =
            (kBM >= 16)
                ? *reinterpret_cast<const uint32_t*>(
                      a_sm + r1 * kStride + ks + 2 * t_id + 8)
                : 0u;
#pragma unroll
        for (int nb = 0; nb < kNb; ++nb) {
          const int brow = nw * (kNb * 8) + nb * 8 + g_id;
          const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(
              bg_sm + brow * kBK + c8_lo * 8 + 2 * t_id);
          const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(
              bg_sm + brow * kBK + c8_hi * 8 + 2 * t_id);
          onecat::sm80::mma_m16n8k16_f16(cg[nb][0], cg[nb][1], cg[nb][2],
                                         cg[nb][3], a0, a1, a2, a3, bg0, bg1);
          if constexpr (FUSE_SILU) {
            const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(
                bu_sm + brow * kBK + c8_lo * 8 + 2 * t_id);
            const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(
                bu_sm + brow * kBK + c8_hi * 8 + 2 * t_id);
            onecat::sm80::mma_m16n8k16_f16(cu[nb][0], cu[nb][1], cu[nb][2],
                                           cu[nb][3], a0, a1, a2, a3, bu0, bu1);
          }
        }
      }

      if (has_nxt) {
        store_B_stage(qg_p, sg_p, qu_p, su_p, nxt);
        onecat::sm80::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT_K) {
    const int n_weight = FUSE_SILU ? (n_out * 2) : n_out;
    const size_t sk_off = static_cast<size_t>(kz) * m_actual * n_weight;
    float* pbase = partial + sk_off;
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
      const int c0 = tile * 32 + nw * (kNb * 8) + nb * 8 + 2 * t_id;
      if (r0 < m_actual) {
        *reinterpret_cast<float2*>(pbase + static_cast<size_t>(r0) * n_weight + c0) =
            make_float2(cg[nb][0], cg[nb][1]);
        if constexpr (FUSE_SILU) {
          *reinterpret_cast<float2*>(
              pbase + static_cast<size_t>(r0) * n_weight + n_out + c0) =
              make_float2(cu[nb][0], cu[nb][1]);
        }
      }
      if (r1 < m_actual) {
        *reinterpret_cast<float2*>(pbase + static_cast<size_t>(r1) * n_weight + c0) =
            make_float2(cg[nb][2], cg[nb][3]);
        if constexpr (FUSE_SILU) {
          *reinterpret_cast<float2*>(
              pbase + static_cast<size_t>(r1) * n_weight + n_out + c0) =
              make_float2(cu[nb][2], cu[nb][3]);
        }
      }
    }
    return;
  }

  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;

#pragma unroll
  for (int nb = 0; nb < kNb; ++nb) {
    const int c0 = tile * 32 + nw * (kNb * 8) + nb * 8 + 2 * t_id;
    const int c1 = c0 + 1;
    if constexpr (FUSE_SILU) {
      if (r0 < m_actual) {
        const half h0 = __float2half(silu_f32(cg[nb][0] * scale128) * (cu[nb][0] * scale128));
        const half h1 = __float2half(silu_f32(cg[nb][1] * scale128) * (cu[nb][1] * scale128));
        *reinterpret_cast<half2*>(out_fp16 + static_cast<size_t>(r0) * n_out + c0) =
            __halves2half2(h0, h1);
        if constexpr (WRITE_K16) {
          out_k16[k16_half_index(r0, c0, m_actual)] = h0;
          out_k16[k16_half_index(r0, c1, m_actual)] = h1;
        }
      }
      if (r1 < m_actual) {
        const half h2 = __float2half(silu_f32(cg[nb][2] * scale128) * (cu[nb][2] * scale128));
        const half h3 = __float2half(silu_f32(cg[nb][3] * scale128) * (cu[nb][3] * scale128));
        *reinterpret_cast<half2*>(out_fp16 + static_cast<size_t>(r1) * n_out + c0) =
            __halves2half2(h2, h3);
        if constexpr (WRITE_K16) {
          out_k16[k16_half_index(r1, c0, m_actual)] = h2;
          out_k16[k16_half_index(r1, c1, m_actual)] = h3;
        }
      }
    } else {
      const float b0 = (bias != nullptr) ? __half2float(__ldg(bias + c0)) : 0.0f;
      const float b1 = (bias != nullptr) ? __half2float(__ldg(bias + c1)) : 0.0f;
      if (r0 < m_actual) {
        const half h0 = __float2half(fmaf(cg[nb][0], scale128, b0));
        const half h1 = __float2half(fmaf(cg[nb][1], scale128, b1));
        *reinterpret_cast<half2*>(out_fp16 + static_cast<size_t>(r0) * n_out + c0) =
            __halves2half2(h0, h1);
        if constexpr (WRITE_K16) {
          out_k16[k16_half_index(r0, c0, m_actual)] = h0;
          out_k16[k16_half_index(r0, c1, m_actual)] = h1;
        }
      }
      if (r1 < m_actual) {
        const half h2 = __float2half(fmaf(cg[nb][2], scale128, b0));
        const half h3 = __float2half(fmaf(cg[nb][3], scale128, b1));
        *reinterpret_cast<half2*>(out_fp16 + static_cast<size_t>(r1) * n_out + c0) =
            __halves2half2(h2, h3);
        if constexpr (WRITE_K16) {
          out_k16[k16_half_index(r1, c0, m_actual)] = h2;
          out_k16[k16_half_index(r1, c1, m_actual)] = h3;
        }
      }
    }
  }
}

template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(128, 4) void nvfp4_qpn2_tc16_sm80_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int m_actual,
    int n_out, int k, DirectPushMailbox mb, int push_world) {
  union SmemBuf {
    float red[4][16][32];
    half dp[16 * 32];
  };
  __shared__ SmemBuf smem;
  const int tile = static_cast<int>(blockIdx.x), m0 = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = min(16, m_actual - m0);
  if (m_rem <= 0) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int groups = k >> 4;
  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off = FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base = w_scales + static_cast<size_t>(tile) * tile_stride + lane;
  const bool r0_ok = (g_id < m_rem), r1_ok = ((g_id + 8) < m_rem);
  const half* a_r0 = a_fp16 + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * k;
  const half* a_r1 = a_fp16 + static_cast<size_t>(m0 + (r1_ok ? (g_id + 8) : 0)) * k;

  float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
  float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
  float c2_0 = 0.f, c2_1 = 0.f, c2_2 = 0.f, c2_3 = 0.f;
  float c3_0 = 0.f, c3_1 = 0.f, c3_2 = 0.f, c3_3 = 0.f;
  float u0_0 = 0.f, u0_1 = 0.f, u0_2 = 0.f, u0_3 = 0.f;
  float u1_0 = 0.f, u1_1 = 0.f, u1_2 = 0.f, u1_3 = 0.f;
  float u2_0 = 0.f, u2_1 = 0.f, u2_2 = 0.f, u2_3 = 0.f;
  float u3_0 = 0.f, u3_1 = 0.f, u3_2 = 0.f, u3_3 = 0.f;

  auto run4 = [&](uint2 qv, uint8_t sbv, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                  float& r00, float& r01, float& r02, float& r03,
                  float& r10, float& r11, float& r12, float& r13,
                  float& r20, float& r21, float& r22, float& r23,
                  float& r30, float& r31, float& r32, float& r33) {
    const uint32_t sc_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(sbv));
    auto cb_step = [&](int cb, float& d0, float& d1, float& d2, float& d3) {
      const int sl = qpn2_lane_from_col(cb * 8 + g_id);
      uint32_t b0, b1;
      dequant_qpn2_tid_pair(__shfl_sync(0xffffffffu, qv.x, sl),
                            __shfl_sync(0xffffffffu, qv.y, sl),
                            __shfl_sync(0xffffffffu, sc_u, sl), sh, b0, b1);
      onecat::sm80::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    };
    cb_step(0, r00, r01, r02, r03); cb_step(1, r10, r11, r12, r13);
    cb_step(2, r20, r21, r22, r23); cb_step(3, r30, r31, r32, r33);
  };

  for (int g = warp; g < groups; g += 4) {
    const int k_off = g * 16;
    const size_t goff = static_cast<size_t>(g) * 32u;
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;
    const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id)) : 0u;
    const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id + 8)) : 0u;
    run4(__ldcs(c_base + goff), __ldg(s_base + goff), a0, a1, a2, a3,
         c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, c2_0, c2_1, c2_2, c2_3, c3_0, c3_1, c3_2, c3_3);
    if constexpr (FUSE_SILU) {
      run4(__ldcs(c_base + up_tile_off + goff), __ldg(s_base + up_tile_off + goff), a0, a1, a2, a3,
           u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2, u2_3, u3_0, u3_1, u3_2, u3_3);
    }
  }
  auto scatter16 = [&](float r00, float r01, float r02, float r03, float r10, float r11, float r12, float r13,
                       float r20, float r21, float r22, float r23, float r30, float r31, float r32, float r33) {
    smem.red[warp][g_id][2 * t_id] = r00; smem.red[warp][g_id][2 * t_id + 1] = r01;
    smem.red[warp][g_id + 8][2 * t_id] = r02; smem.red[warp][g_id + 8][2 * t_id + 1] = r03;
    smem.red[warp][g_id][8 + 2 * t_id] = r10; smem.red[warp][g_id][8 + 2 * t_id + 1] = r11;
    smem.red[warp][g_id + 8][8 + 2 * t_id] = r12; smem.red[warp][g_id + 8][8 + 2 * t_id + 1] = r13;
    smem.red[warp][g_id][16 + 2 * t_id] = r20; smem.red[warp][g_id][16 + 2 * t_id + 1] = r21;
    smem.red[warp][g_id + 8][16 + 2 * t_id] = r22; smem.red[warp][g_id + 8][16 + 2 * t_id + 1] = r23;
    smem.red[warp][g_id][24 + 2 * t_id] = r30; smem.red[warp][g_id][24 + 2 * t_id + 1] = r31;
    smem.red[warp][g_id + 8][24 + 2 * t_id] = r32; smem.red[warp][g_id + 8][24 + 2 * t_id + 1] = r33;
  };
  scatter16(c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, c2_0, c2_1, c2_2, c2_3, c3_0, c3_1, c3_2, c3_3);
  __syncthreads();
  const float gs = (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;
  auto red = [&](int r) { return smem.red[0][r][lane] + smem.red[1][r][lane] + smem.red[2][r][lane] + smem.red[3][r][lane]; };
  float g0 = red(warp), g1 = red(warp + 4), g2 = red(warp + 8), g3 = red(warp + 12);
  if constexpr (FUSE_SILU) {
    __syncthreads();
    scatter16(u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2, u2_3, u3_0, u3_1, u3_2, u3_3);
    __syncthreads();
    g0 = silu_f32(g0 * scale128) * (red(warp) * scale128);
    g1 = silu_f32(g1 * scale128) * (red(warp + 4) * scale128);
    g2 = silu_f32(g2 * scale128) * (red(warp + 8) * scale128);
    g3 = silu_f32(g3 * scale128) * (red(warp + 12) * scale128);
  } else {
    const float bv = bias ? __half2float(__ldg(bias + tile * 32 + lane)) : 0.f;
    g0 = g0 * scale128 + bv; g1 = g1 * scale128 + bv; g2 = g2 * scale128 + bv; g3 = g3 * scale128 + bv;
  }
  if constexpr (DIRECT_PUSH) __syncthreads();
  const int col = tile * 32 + lane;
  auto st = [&](int rl, float val) {
    if (rl >= m_rem) return;
    const int mi = m0 + rl;
    const half vh = __float2half(val);
    out_fp16[static_cast<size_t>(mi) * n_out + col] = vh;
    if constexpr (WRITE_K16) out_k16[k16_half_index(mi, col, m_actual)] = vh;
    if constexpr (DIRECT_PUSH) smem.dp[rl * 32 + lane] = vh;
  };
  st(warp, g0); st(warp + 4, g1); st(warp + 8, g2); st(warp + 12, g3);
  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    emit_direct_push_tile32(smem.dp, m_rem, m0, tile, n_out, mb, push_world);
  }
}

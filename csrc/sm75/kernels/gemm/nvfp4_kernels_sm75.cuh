// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 NVFP4 Device Kernels (QPN2 M=1 GEMV,
// m16n8k8 TC8/TC16/TC64, Split-K, RAW Decode, Split-4, M=1 Argmax & Epilogues).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.
#pragma once

__device__ uint32_t g_sm75_qpn2_argmax_done = 0u;

static __device__ __forceinline__ float dot16_qpn2_row(
    const half2& w0, const half2& w1, const half2& w2, const half2& w3,
    const half2& w4, const half2& w5, const half2& w6, const half2& w7,
    const uint4* __restrict__ ap) {
  const uint4 a01 = __ldg(ap);
  half2 p = __hmul2(w0, *reinterpret_cast<const half2*>(&a01.x));
  p = __hfma2(w1, *reinterpret_cast<const half2*>(&a01.y), p);
  p = __hfma2(w2, *reinterpret_cast<const half2*>(&a01.z), p);
  p = __hfma2(w3, *reinterpret_cast<const half2*>(&a01.w), p);
  const uint4 a23 = __ldg(ap + 1);
  p = __hfma2(w4, *reinterpret_cast<const half2*>(&a23.x), p);
  p = __hfma2(w5, *reinterpret_cast<const half2*>(&a23.y), p);
  p = __hfma2(w6, *reinterpret_cast<const half2*>(&a23.z), p);
  p = __hfma2(w7, *reinterpret_cast<const half2*>(&a23.w), p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
}

static __device__ __forceinline__ void emit_direct_push_tile32(
    const half* __restrict__ s_tile, int m_rows, int row_base, int tile,
    int n_out, DirectPushMailbox mb, int push_world) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid >= 4 * m_rows) return;
  const int r_loc = tid >> 2, row = row_base + r_loc, vidx = tid & 3;
  const uint32_t gen = dp_ld_cv_u32(mb.push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const uint16_t* row_u16 =
      reinterpret_cast<const uint16_t*>(s_tile + r_loc * 32 + vidx * 8);
  const uint32_t w0 = static_cast<uint32_t>(dp_escape_u16(row_u16[0])) |
                      (static_cast<uint32_t>(dp_escape_u16(row_u16[1])) << 16);
  const uint32_t w1 = static_cast<uint32_t>(dp_escape_u16(row_u16[2])) |
                      (static_cast<uint32_t>(dp_escape_u16(row_u16[3])) << 16);
  const uint32_t w2 = static_cast<uint32_t>(dp_escape_u16(row_u16[4])) |
                      (static_cast<uint32_t>(dp_escape_u16(row_u16[5])) << 16);
  const uint32_t w3 = static_cast<uint32_t>(dp_escape_u16(row_u16[6])) |
                      (static_cast<uint32_t>(dp_escape_u16(row_u16[7])) << 16);
  const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
  const size_t pack =
      static_cast<size_t>(row) * (n_out >> 3) + static_cast<size_t>(tile) * 4u +
      static_cast<size_t>(vidx);
  uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
  if (push_world == 4) {
    uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
    uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
    const int p0 = (tile + row) % 3;
    uint4* const d0 = (p0 == 0) ? tx0 : ((p0 == 1) ? tx1 : tx2);
    uint4* const d1 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx0);
    uint4* const d2 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx0 : tx1);
    dp_st_vol_v4(d0 + pack, pack_v4);
    dp_st_vol_v4(d1 + pack, pack_v4);
    dp_st_vol_v4(d2 + pack, pack_v4);
  } else {
    dp_st_vol_v4(tx0 + pack, pack_v4);
  }
}

static __device__ __forceinline__ void dequant_qpn2_tid_pair(
    uint32_t qx, uint32_t qy, uint32_t sc_u32, uint32_t sh, uint32_t& b0,
    uint32_t& b1) {
  const uint32_t vx = qx << sh;
  const uint32_t vy = qy << sh;
  const uint32_t hx = (vx & 0x80008000u) | ((vx >> 3) & 0x0E000E00u);
  const uint32_t hy = (vy & 0x80008000u) | ((vy >> 3) & 0x0E000E00u);
  const half2 sc = *reinterpret_cast<const half2*>(&sc_u32);
  b0 = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&hx), sc));
  b1 = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&hy), sc));
}

// 1. Native SM75 QPN2 M=1 Decode GEMV (8 Warps/CTA, Coalesced 256B __ldcs)
template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(256, FUSE_SILU ? 2 : 3)
void nvfp4_qpn2_decode_m1_sm75_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int n_out, int k,
    DirectPushMailbox mb, int push_world) {
  constexpr int kWarps = 8;
  __shared__ float s_acc[kWarps][32];
  __shared__ float s_up[FUSE_SILU ? kWarps : 1][32];
  __shared__ half s_dp[DIRECT_PUSH ? 32 : 1];

  const int tile = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col_local = qpn2_col_from_lane(lane);
  const int col = tile * 32 + col_local;
  const int groups = k >> 4;

  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * tile_stride + lane;
  const uint4* a_base = reinterpret_cast<const uint4*>(a_fp16);

  float acc = 0.0f;
  float acc_up = 0.0f;

  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sb_cur =
      (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;
  uint2 qu_cur =
      (FUSE_SILU && warp < groups)
          ? __ldcs(c_base + up_tile_off + static_cast<size_t>(warp) * 32u)
          : make_uint2(0u, 0u);
  uint8_t su_cur =
      (FUSE_SILU && warp < groups)
          ? __ldg(s_base + up_tile_off + static_cast<size_t>(warp) * 32u)
          : 0u;

  for (int g = warp; g < groups; g += kWarps) {
    const int g_nxt = g + kWarps;
    uint2 q_nxt = make_uint2(0u, 0u), qu_nxt = make_uint2(0u, 0u);
    uint8_t sb_nxt = 0u, su_nxt = 0u;
    if (g_nxt < groups) {
      const size_t noff = static_cast<size_t>(g_nxt) * 32u;
      q_nxt = __ldcs(c_base + noff);
      sb_nxt = __ldg(s_base + noff);
      if constexpr (FUSE_SILU) {
        qu_nxt = __ldcs(c_base + up_tile_off + noff);
        su_nxt = __ldg(s_base + up_tile_off + noff);
      }
    }

    const uint4 a01 = __ldg(a_base + g * 2);
    const uint4 a23 = __ldg(a_base + g * 2 + 1);
    auto d16 = [&](half2 u0, half2 u1, half2 u2, half2 u3, half2 u4, half2 u5,
                   half2 u6, half2 u7) -> float {
      half2 p = __hmul2(u0, *reinterpret_cast<const half2*>(&a01.x));
      p = __hfma2(u1, *reinterpret_cast<const half2*>(&a01.y), p);
      p = __hfma2(u2, *reinterpret_cast<const half2*>(&a01.z), p);
      p = __hfma2(u3, *reinterpret_cast<const half2*>(&a01.w), p);
      p = __hfma2(u4, *reinterpret_cast<const half2*>(&a23.x), p);
      p = __hfma2(u5, *reinterpret_cast<const half2*>(&a23.y), p);
      p = __hfma2(u6, *reinterpret_cast<const half2*>(&a23.z), p);
      p = __hfma2(u7, *reinterpret_cast<const half2*>(&a23.w), p);
      const float2 pf = __half22float2(p);
      return pf.x + pf.y;
    };

    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb_cur);
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    dequant_e2m1x8_qpn2<true>(q_cur.x, sc7, w0, w1, w2, w3);
    dequant_e2m1x8_qpn2<true>(q_cur.y, sc7, w4, w5, w6, w7);
    acc += d16(w0, w1, w2, w3, w4, w5, w6, w7);

    if constexpr (FUSE_SILU) {
      const half2 scu = fp8_e4m3_to_half2_pow7_dup(su_cur);
      dequant_e2m1x8_qpn2<true>(qu_cur.x, scu, w0, w1, w2, w3);
      dequant_e2m1x8_qpn2<true>(qu_cur.y, scu, w4, w5, w6, w7);
      acc_up += d16(w0, w1, w2, w3, w4, w5, w6, w7);
    }

    q_cur = q_nxt;
    sb_cur = sb_nxt;
    if constexpr (FUSE_SILU) {
      qu_cur = qu_nxt;
      su_cur = su_nxt;
    }
  }

  s_acc[warp][lane] = acc;
  if constexpr (FUSE_SILU) s_up[warp][lane] = acc_up;
  __syncthreads();

  if (warp == 0) {
    const float gs =
        (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
    const float scale128 = gs * 128.0f;
    float gsum = ((s_acc[0][lane] + s_acc[1][lane]) +
                  (s_acc[2][lane] + s_acc[3][lane])) +
                 ((s_acc[4][lane] + s_acc[5][lane]) +
                  (s_acc[6][lane] + s_acc[7][lane]));
    float val = gsum * scale128;
    if constexpr (FUSE_SILU) {
      const float usum = ((s_up[0][lane] + s_up[1][lane]) +
                          (s_up[2][lane] + s_up[3][lane])) +
                         ((s_up[4][lane] + s_up[5][lane]) +
                          (s_up[6][lane] + s_up[7][lane]));
      val = silu_f32(val) * (usum * scale128);
    } else if (bias != nullptr) {
      val += __half2float(__ldg(bias + col));
    }
    const half vh = __float2half(val);
    out_fp16[col] = vh;
    if constexpr (WRITE_K16) {
      out_k16[k16_half_index(0, col, 1)] = vh;
    }
    if constexpr (DIRECT_PUSH) {
      s_dp[col_local] = vh;
    }
  }
  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    emit_direct_push_tile32(s_dp, 1, 0, tile, n_out, mb, push_world);
  }
}

// 1b. 8-Warp (256-thread) Coalesced BN=32 Turing Transposed m16n8k8 TC Kernel (M = 2..8)
// Computes C^T[32, 8] = W[32, K] @ A[8, K]^T via 2 full 16x8 m16n8k8 pairs
// (4 MMAs instead of 8 MMAs, 0 dead rows, exact FP32 accumulation, 0.00000 max_err).
template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(256, FUSE_SILU ? 2 : 3)
void nvfp4_qpn2_tc8_w8_sm75_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int m_actual,
    int n_out, int k, DirectPushMailbox mb, int push_world) {
  constexpr int kWarps = 8;
  union SmemBuf {
    float red[kWarps][8][33];
    half dp[8 * 32];
  };
  __shared__ SmemBuf smem;

  const int tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);

  const int groups = k >> 4;
  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * tile_stride + lane;

  const bool r0_ok = (g_id < m_actual);
  const half* a_r0 = a_fp16 + static_cast<size_t>(r0_ok ? g_id : 0) * k;

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;
  float u00 = 0.f, u01 = 0.f, u10 = 0.f, u11 = 0.f;
  float u20 = 0.f, u21 = 0.f, u30 = 0.f, u31 = 0.f;

  // Unscaled E2M1 dequant (no __hmul2 in dequant) + post-MMA FP32 scale FMA:
  // cuts 8 __hmul2 ops per K16 group and keeps exact FP32 accumulation.
  const int sl0 = qpn2_lane_from_col(g_id);
  const int sl1 = qpn2_lane_from_col(8 + g_id);
  const int sl2 = qpn2_lane_from_col(16 + g_id);
  const int sl3 = qpn2_lane_from_col(24 + g_id);
  auto dequant_unscaled = [&](uint32_t qx, uint32_t qy, uint32_t& b0,
                              uint32_t& b1) {
    const uint32_t vx = qx << sh;
    const uint32_t vy = qy << sh;
    b0 = (vx & 0x80008000u) | ((vx >> 3) & 0x0E000E00u);
    b1 = (vy & 0x80008000u) | ((vy >> 3) & 0x0E000E00u);
  };
  auto run2 = [&](uint2 qv, uint8_t sbv, uint32_t a0, uint32_t a2, float& r00,
                  float& r01, float& r10, float& r11, float& r20, float& r21,
                  float& r30, float& r31) {
    const float sc_f = __half2float(__low2half(fp8_e4m3_to_half2_pow7_dup(sbv)));
    uint32_t w0_k0, w0_k8, w1_k0, w1_k8;
    dequant_unscaled(__shfl_sync(0xffffffffu, qv.x, sl0),
                     __shfl_sync(0xffffffffu, qv.y, sl0), w0_k0, w0_k8);
    dequant_unscaled(__shfl_sync(0xffffffffu, qv.x, sl1),
                     __shfl_sync(0xffffffffu, qv.y, sl1), w1_k0, w1_k8);
    const float s0 = __shfl_sync(0xffffffffu, sc_f, sl0);
    const float s1 = __shfl_sync(0xffffffffu, sc_f, sl1);
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
    mma_m16n8k8_pair_f16_f32(t0, t1, t2, t3, w0_k0, w1_k0, w0_k8, w1_k8, a0, a2);
    r00 = fmaf(t0, s0, r00);
    r01 = fmaf(t1, s0, r01);
    r10 = fmaf(t2, s1, r10);
    r11 = fmaf(t3, s1, r11);

    dequant_unscaled(__shfl_sync(0xffffffffu, qv.x, sl2),
                     __shfl_sync(0xffffffffu, qv.y, sl2), w0_k0, w0_k8);
    dequant_unscaled(__shfl_sync(0xffffffffu, qv.x, sl3),
                     __shfl_sync(0xffffffffu, qv.y, sl3), w1_k0, w1_k8);
    const float s2 = __shfl_sync(0xffffffffu, sc_f, sl2);
    const float s3 = __shfl_sync(0xffffffffu, sc_f, sl3);
    t0 = 0.f; t1 = 0.f; t2 = 0.f; t3 = 0.f;
    mma_m16n8k8_pair_f16_f32(t0, t1, t2, t3, w0_k0, w1_k0, w0_k8, w1_k8, a0, a2);
    r20 = fmaf(t0, s2, r20);
    r21 = fmaf(t1, s2, r21);
    r30 = fmaf(t2, s3, r30);
    r31 = fmaf(t3, s3, r31);
  };

  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sb_cur =
      (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;

  for (int g = warp; g < groups; g += kWarps) {
    const int k_off = g * 16;
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id))
              : 0u;
    const uint32_t a2 =
        r0_ok
            ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8))
            : 0u;

    if constexpr (FUSE_SILU) {
      const size_t goff = static_cast<size_t>(g) * 32u;
      const uint2 qu = __ldcs(c_base + up_tile_off + goff);
      const uint8_t su = __ldg(s_base + up_tile_off + goff);
      run2(q_cur, sb_cur, a0, a2, c00, c01, c10, c11, c20, c21, c30, c31);
      const int g_nxt = g + kWarps;
      if (g_nxt < groups) {
        const size_t noff = static_cast<size_t>(g_nxt) * 32u;
        q_cur = __ldcs(c_base + noff);
        sb_cur = __ldg(s_base + noff);
      }
      run2(qu, su, a0, a2, u00, u01, u10, u11, u20, u21, u30, u31);
    } else {
      const int g_nxt = g + kWarps;
      uint2 q_nxt = make_uint2(0u, 0u);
      uint8_t sb_nxt = 0u;
      if (g_nxt < groups) {
        const size_t noff = static_cast<size_t>(g_nxt) * 32u;
        q_nxt = __ldcs(c_base + noff);
        sb_nxt = __ldg(s_base + noff);
      }
      run2(q_cur, sb_cur, a0, a2, c00, c01, c10, c11, c20, c21, c30, c31);
      q_cur = q_nxt;
      sb_cur = sb_nxt;
    }
  }

  auto scatter8 = [&](float r00, float r01, float r10, float r11, float r20,
                      float r21, float r30, float r31) {
    smem.red[warp][2 * t_id][g_id] = r00;
    smem.red[warp][2 * t_id + 1][g_id] = r01;
    smem.red[warp][2 * t_id][8 + g_id] = r10;
    smem.red[warp][2 * t_id + 1][8 + g_id] = r11;
    smem.red[warp][2 * t_id][16 + g_id] = r20;
    smem.red[warp][2 * t_id + 1][16 + g_id] = r21;
    smem.red[warp][2 * t_id][24 + g_id] = r30;
    smem.red[warp][2 * t_id + 1][24 + g_id] = r31;
  };
  scatter8(c00, c01, c10, c11, c20, c21, c30, c31);
  __syncthreads();

  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;
  float gsum = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) gsum += smem.red[w][warp][lane];

  if constexpr (FUSE_SILU) {
    __syncthreads();
    scatter8(u00, u01, u10, u11, u20, u21, u30, u31);
    __syncthreads();
    float usum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) usum += smem.red[w][warp][lane];
    gsum = silu_f32(gsum * scale128) * (usum * scale128);
  } else {
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + tile * 32 + lane)) : 0.0f;
    gsum = gsum * scale128 + bval;
  }

  if constexpr (DIRECT_PUSH) __syncthreads();
  const int col = tile * 32 + lane;
  if (warp < m_actual) {
    const half vh = __float2half(gsum);
    out_fp16[static_cast<size_t>(warp) * n_out + col] = vh;
    if constexpr (WRITE_K16) out_k16[k16_half_index(warp, col, m_actual)] = vh;
    if constexpr (DIRECT_PUSH) smem.dp[warp * 32 + lane] = vh;
  }
  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    emit_direct_push_tile32(smem.dp, m_actual, 0, tile, n_out, mb, push_world);
  }
}

// 1c. 4-Warp (128-thread) BN=32 BM=16 Turing m16n8k8 TC Kernel (M = 9..32+)
template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(128, 4) void nvfp4_qpn2_tc16_sm75_kernel(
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
  const int tile = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = min(16, m_actual - m0);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int groups = k >> 4;
  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * tile_stride + lane;
  const bool r0_ok = (g_id < m_rem), r1_ok = ((g_id + 8) < m_rem);
  const half* a_r0 = a_fp16 + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * k;
  const half* a_r1 =
      a_fp16 + static_cast<size_t>(m0 + (r1_ok ? (g_id + 8) : 0)) * k;

  float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
  float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
  float c2_0 = 0.f, c2_1 = 0.f, c2_2 = 0.f, c2_3 = 0.f;
  float c3_0 = 0.f, c3_1 = 0.f, c3_2 = 0.f, c3_3 = 0.f;
  float u0_0 = 0.f, u0_1 = 0.f, u0_2 = 0.f, u0_3 = 0.f;
  float u1_0 = 0.f, u1_1 = 0.f, u1_2 = 0.f, u1_3 = 0.f;
  float u2_0 = 0.f, u2_1 = 0.f, u2_2 = 0.f, u2_3 = 0.f;
  float u3_0 = 0.f, u3_1 = 0.f, u3_2 = 0.f, u3_3 = 0.f;

  auto run4 = [&](uint2 qv, uint8_t sbv, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, float& r00, float& r01, float& r02, float& r03,
                  float& r10, float& r11, float& r12, float& r13, float& r20,
                  float& r21, float& r22, float& r23, float& r30, float& r31,
                  float& r32, float& r33) {
    const uint32_t sc_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(sbv));
    auto cb_step = [&](int cb, float& d0, float& d1, float& d2, float& d3) {
      const int sl = qpn2_lane_from_col(cb * 8 + g_id);
      uint32_t b0, b1;
      dequant_qpn2_tid_pair(__shfl_sync(0xffffffffu, qv.x, sl),
                            __shfl_sync(0xffffffffu, qv.y, sl),
                            __shfl_sync(0xffffffffu, sc_u, sl), sh, b0, b1);
      mma_m16n8k8_pair_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    };
    cb_step(0, r00, r01, r02, r03);
    cb_step(1, r10, r11, r12, r13);
    cb_step(2, r20, r21, r22, r23);
    cb_step(3, r30, r31, r32, r33);
  };

  for (int g = warp; g < groups; g += 4) {
    const size_t goff = static_cast<size_t>(g) * 32u;
    const int k_off = g * 16;
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id))
              : 0u;
    const uint32_t a2 =
        r0_ok
            ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8))
            : 0u;
    const uint32_t a1 =
        r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id))
              : 0u;
    const uint32_t a3 =
        r1_ok
            ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id + 8))
            : 0u;
    run4(__ldcs(c_base + goff), __ldg(s_base + goff), a0, a1, a2, a3, c0_0,
         c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, c2_0, c2_1, c2_2, c2_3, c3_0,
         c3_1, c3_2, c3_3);
    if constexpr (FUSE_SILU) {
      run4(__ldcs(c_base + up_tile_off + goff),
           __ldg(s_base + up_tile_off + goff), a0, a1, a2, a3, u0_0, u0_1, u0_2,
           u0_3, u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2, u2_3, u3_0, u3_1,
           u3_2, u3_3);
    }
  }

  auto scatter16 = [&](float r00, float r01, float r02, float r03, float r10,
                       float r11, float r12, float r13, float r20, float r21,
                       float r22, float r23, float r30, float r31, float r32,
                       float r33) {
    smem.red[warp][g_id][2 * t_id] = r00;
    smem.red[warp][g_id][2 * t_id + 1] = r01;
    smem.red[warp][g_id + 8][2 * t_id] = r02;
    smem.red[warp][g_id + 8][2 * t_id + 1] = r03;
    smem.red[warp][g_id][8 + 2 * t_id] = r10;
    smem.red[warp][g_id][8 + 2 * t_id + 1] = r11;
    smem.red[warp][g_id + 8][8 + 2 * t_id] = r12;
    smem.red[warp][g_id + 8][8 + 2 * t_id + 1] = r13;
    smem.red[warp][g_id][16 + 2 * t_id] = r20;
    smem.red[warp][g_id][16 + 2 * t_id + 1] = r21;
    smem.red[warp][g_id + 8][16 + 2 * t_id] = r22;
    smem.red[warp][g_id + 8][16 + 2 * t_id + 1] = r23;
    smem.red[warp][g_id][24 + 2 * t_id] = r30;
    smem.red[warp][g_id][24 + 2 * t_id + 1] = r31;
    smem.red[warp][g_id + 8][24 + 2 * t_id] = r32;
    smem.red[warp][g_id + 8][24 + 2 * t_id + 1] = r33;
  };
  scatter16(c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, c2_0, c2_1, c2_2,
            c2_3, c3_0, c3_1, c3_2, c3_3);
  __syncthreads();

  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;
  auto red = [&](int r) {
    return (smem.red[0][r][lane] + smem.red[1][r][lane]) +
           (smem.red[2][r][lane] + smem.red[3][r][lane]);
  };
  float g0 = red(warp), g1 = red(warp + 4), g2 = red(warp + 8),
        g3 = red(warp + 12);
  if constexpr (FUSE_SILU) {
    __syncthreads();
    scatter16(u0_0, u0_1, u0_2, u0_3, u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2,
              u2_3, u3_0, u3_1, u3_2, u3_3);
    __syncthreads();
    g0 = silu_f32(g0 * scale128) * (red(warp) * scale128);
    g1 = silu_f32(g1 * scale128) * (red(warp + 4) * scale128);
    g2 = silu_f32(g2 * scale128) * (red(warp + 8) * scale128);
    g3 = silu_f32(g3 * scale128) * (red(warp + 12) * scale128);
  } else {
    const float bv =
        bias ? __half2float(__ldg(bias + tile * 32 + lane)) : 0.f;
    g0 = g0 * scale128 + bv;
    g1 = g1 * scale128 + bv;
    g2 = g2 * scale128 + bv;
    g3 = g3 * scale128 + bv;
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
  st(warp, g0);
  st(warp + 4, g1);
  st(warp + 8, g2);
  st(warp + 12, g3);
  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    emit_direct_push_tile32(smem.dp, m_rem, m0, tile, n_out, mb, push_world);
  }
}

// 1d. 4-Warp (128-thread) Direct Shared-Weight BM=64 BN=32 Turing m16n8k8 +
// ldmatrix_x4 TC Kernel (M = 17..128; avoids dequant->GDDR6 amplification).
// SMEM: !FUSE_SILU (BK=64, stride=72) = 13.5 KiB; FUSE_SILU (BK=32, stride=40)
// = 10.0 KiB -> 4 CTAs/SM on RTX 2080 Ti (68 SMs).
template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(128, 4) void nvfp4_qpn2_tc64_sm75_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int m_actual,
    int n_out, int k, DirectPushMailbox mb, int push_world) {
  constexpr int kGroups = FUSE_SILU ? 2 : 4;
  constexpr int kBK = kGroups * 16;                  // 32 or 64
  constexpr int kStride = kBK + 8;                   // 40 or 72 halves
  constexpr int kVecShift = FUSE_SILU ? 2 : 3;       // log2(kBK / 8)
  constexpr int kVecMask = (1 << kVecShift) - 1;     // 3 or 7
  constexpr int kAIters = (64 * (kBK / 8)) / 128;    // 2 or 4 uint4s/thread

  struct StageBuf {
    half a[64 * kStride];
    half w[32 * kStride];
    half wu[FUSE_SILU ? (32 * kStride) : 1];
  };
  union SmemBuf {
    StageBuf st;
    half dp[DIRECT_PUSH ? (64 * 32) : 1];
  };
  __shared__ __align__(16) SmemBuf smem;

  const int tile = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  const int m_rem = min(64, m_actual - m0);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col_local = qpn2_col_from_lane(lane);
  const int groups = k >> 4;

  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const bool is_up_warp = FUSE_SILU && (warp >= 2);
  const int w_g = FUSE_SILU ? (warp & 1) : warp;
  const size_t w_base_off = static_cast<size_t>(tile) * tile_stride +
                            (is_up_warp ? up_tile_off : 0u) +
                            static_cast<size_t>(lane);
  const uint2* const c_base = w_codes + w_base_off;
  const uint8_t* const s_base = w_scales + w_base_off;
  const half* const a_base = a_fp16 + static_cast<size_t>(m0) * k;

  half* w_smem_dst = smem.st.w + col_local * kStride + w_g * 16;
  if constexpr (FUSE_SILU) {
    if (warp >= 2) {
      w_smem_dst = smem.st.wu + col_local * kStride + w_g * 16;
    }
  }

  auto prefetch_step = [&](int g_base, uint2& q_out, uint8_t& sb_out,
                           uint4 ra[kAIters]) {
    const int gw = g_base + w_g;
    if (gw < groups) {
      const size_t goff = static_cast<size_t>(gw) * 32u;
      q_out = __ldcs(c_base + goff);
      sb_out = __ldg(s_base + goff);
    } else {
      q_out = make_uint2(0u, 0u);
      sb_out = 0u;
    }
    const int k_base = g_base * 16;
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int v = tid + it * 128;
      const int r = v >> kVecShift;
      const int c8 = v & kVecMask;
      const int gk = k_base + c8 * 8;
      ra[it] = (r < m_rem && gk < k)
                   ? __ldg(reinterpret_cast<const uint4*>(
                         a_base + static_cast<size_t>(r) * k + gk))
                   : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto store_step = [&](uint2 q_v, uint8_t sb_v, const uint4 ra[kAIters]) {
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb_v);
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    dequant_e2m1x8_qpn2<true>(q_v.x, sc7, w0, w1, w2, w3);
    dequant_e2m1x8_qpn2<true>(q_v.y, sc7, w4, w5, w6, w7);
    *reinterpret_cast<uint4*>(w_smem_dst) =
        make_uint4(pack_h2_u32(w0), pack_h2_u32(w1), pack_h2_u32(w2),
                   pack_h2_u32(w3));
    *reinterpret_cast<uint4*>(w_smem_dst + 8) =
        make_uint4(pack_h2_u32(w4), pack_h2_u32(w5), pack_h2_u32(w6),
                   pack_h2_u32(w7));
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int v = tid + it * 128;
      const int r = v >> kVecShift;
      const int c8 = v & kVecMask;
      *reinterpret_cast<uint4*>(smem.st.a + r * kStride + c8 * 8) = ra[it];
    }
  };

  float c[4][4];
  float u[FUSE_SILU ? 4 : 1][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    c[ni][0] = 0.f;
    c[ni][1] = 0.f;
    c[ni][2] = 0.f;
    c[ni][3] = 0.f;
    if constexpr (FUSE_SILU) {
      u[ni][0] = 0.f;
      u[ni][1] = 0.f;
      u[ni][2] = 0.f;
      u[ni][3] = 0.f;
    }
  }

  const int ar_off = (warp * 16 + (lane & 15)) * kStride + ((lane >> 4) << 3);
  const int br0_off =
      (((lane >> 4) * 8) + (lane & 7)) * kStride + (((lane >> 3) & 1) << 3);
  const int br1_off = br0_off + 16 * kStride;
  const uint32_t sa_addr = smem_u32_addr(smem.st.a + ar_off);
  const uint32_t sw0_addr = smem_u32_addr(smem.st.w + br0_off);
  const uint32_t sw1_addr = smem_u32_addr(smem.st.w + br1_off);
  uint32_t swu0_addr = 0u;
  uint32_t swu1_addr = 0u;
  if constexpr (FUSE_SILU) {
    swu0_addr = smem_u32_addr(smem.st.wu + br0_off);
    swu1_addr = smem_u32_addr(smem.st.wu + br1_off);
  }
  (void)u;
  (void)swu0_addr;
  (void)swu1_addr;

  {
    uint2 q0 = make_uint2(0u, 0u);
    uint8_t sb0 = 0u;
    uint4 ra0[kAIters]{};
    prefetch_step(0, q0, sb0, ra0);
    store_step(q0, sb0, ra0);
  }
  __syncthreads();

  for (int g = 0; g < groups; g += kGroups) {
    const int g_nxt = g + kGroups;
    uint2 q_nxt = make_uint2(0u, 0u);
    uint8_t sb_nxt = 0u;
    uint4 ra_nxt[kAIters]{};
    if (g_nxt < groups) {
      prefetch_step(g_nxt, q_nxt, sb_nxt, ra_nxt);
    }

    if (warp * 16 < m_rem) {
#pragma unroll
      for (int kk = 0; kk < kGroups; ++kk) {
        const uint32_t k_bytes = static_cast<uint32_t>(kk * 32);
        const uint4 af = ldmatrix_x4<false>(sa_addr + k_bytes);
        const uint4 bf0 = ldmatrix_x4<false>(sw0_addr + k_bytes);
        const uint4 bf1 = ldmatrix_x4<false>(sw1_addr + k_bytes);
        mma_m16n8k8_pair_f16_f32(c[0][0], c[0][1], c[0][2], c[0][3], af.x,
                                 af.y, af.z, af.w, bf0.x, bf0.y);
        mma_m16n8k8_pair_f16_f32(c[1][0], c[1][1], c[1][2], c[1][3], af.x,
                                 af.y, af.z, af.w, bf0.z, bf0.w);
        mma_m16n8k8_pair_f16_f32(c[2][0], c[2][1], c[2][2], c[2][3], af.x,
                                 af.y, af.z, af.w, bf1.x, bf1.y);
        mma_m16n8k8_pair_f16_f32(c[3][0], c[3][1], c[3][2], c[3][3], af.x,
                                 af.y, af.z, af.w, bf1.z, bf1.w);
        if constexpr (FUSE_SILU) {
          const uint4 bu0 = ldmatrix_x4<false>(swu0_addr + k_bytes);
          const uint4 bu1 = ldmatrix_x4<false>(swu1_addr + k_bytes);
          mma_m16n8k8_pair_f16_f32(u[0][0], u[0][1], u[0][2], u[0][3], af.x,
                                   af.y, af.z, af.w, bu0.x, bu0.y);
          mma_m16n8k8_pair_f16_f32(u[1][0], u[1][1], u[1][2], u[1][3], af.x,
                                   af.y, af.z, af.w, bu0.z, bu0.w);
          mma_m16n8k8_pair_f16_f32(u[2][0], u[2][1], u[2][2], u[2][3], af.x,
                                   af.y, af.z, af.w, bu1.x, bu1.y);
          mma_m16n8k8_pair_f16_f32(u[3][0], u[3][1], u[3][2], u[3][3], af.x,
                                   af.y, af.z, af.w, bu1.z, bu1.w);
        }
      }
    }

    if (g_nxt < groups) {
      __syncthreads();
      store_step(q_nxt, sb_nxt, ra_nxt);
      __syncthreads();
    }
  }

  if constexpr (DIRECT_PUSH) __syncthreads();

  if (warp * 16 < m_rem) {
    const float gs =
        (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
    const float scale128 = gs * 128.0f;
    const int g_id = lane >> 2;
    const int t_id = lane & 3;
    const int rl0 = warp * 16 + g_id;
    const int rl1 = rl0 + 8;
    const bool r0_ok = (rl0 < m_rem);
    const bool r1_ok = (rl1 < m_rem);
    const int mi0 = m0 + rl0;
    const int mi1 = m0 + rl1;

    auto emit_pair = [&](int ni, float g0, float g1, float g2, float g3,
                         float u0, float u1, float u2, float u3) {
      const int cl0 = ni * 8 + 2 * t_id;
      const int col0 = tile * 32 + cl0;
      float v0 = g0 * scale128;
      float v1 = g1 * scale128;
      float v2 = g2 * scale128;
      float v3 = g3 * scale128;
      if constexpr (FUSE_SILU) {
        float uv0 = u0 * scale128;
        float uv1 = u1 * scale128;
        float uv2 = u2 * scale128;
        float uv3 = u3 * scale128;
        if (bias != nullptr) {
          const float bg0 = __half2float(__ldg(bias + col0));
          const float bg1 = __half2float(__ldg(bias + col0 + 1));
          const float bu0 = __half2float(__ldg(bias + n_out + col0));
          const float bu1 = __half2float(__ldg(bias + n_out + col0 + 1));
          v0 += bg0;
          v1 += bg1;
          v2 += bg0;
          v3 += bg1;
          uv0 += bu0;
          uv1 += bu1;
          uv2 += bu0;
          uv3 += bu1;
        }
        v0 = silu_f32(v0) * uv0;
        v1 = silu_f32(v1) * uv1;
        v2 = silu_f32(v2) * uv2;
        v3 = silu_f32(v3) * uv3;
      } else if (bias != nullptr) {
        const float b0 = __half2float(__ldg(bias + col0));
        const float b1 = __half2float(__ldg(bias + col0 + 1));
        v0 += b0;
        v1 += b1;
        v2 += b0;
        v3 += b1;
      }
      if (r0_ok) {
        const half2 h01 = __halves2half2(__float2half(v0), __float2half(v1));
        *reinterpret_cast<half2*>(
            out_fp16 + static_cast<size_t>(mi0) * n_out + col0) = h01;
        if constexpr (WRITE_K16) {
          *reinterpret_cast<half2*>(
              out_k16 + k16_half_index(mi0, col0, m_actual)) = h01;
        }
        if constexpr (DIRECT_PUSH) {
          *reinterpret_cast<half2*>(smem.dp + rl0 * 32 + cl0) = h01;
        }
      }
      if (r1_ok) {
        const half2 h23 = __halves2half2(__float2half(v2), __float2half(v3));
        *reinterpret_cast<half2*>(
            out_fp16 + static_cast<size_t>(mi1) * n_out + col0) = h23;
        if constexpr (WRITE_K16) {
          *reinterpret_cast<half2*>(
              out_k16 + k16_half_index(mi1, col0, m_actual)) = h23;
        }
        if constexpr (DIRECT_PUSH) {
          *reinterpret_cast<half2*>(smem.dp + rl1 * 32 + cl0) = h23;
        }
      }
    };

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      if constexpr (FUSE_SILU) {
        emit_pair(ni, c[ni][0], c[ni][1], c[ni][2], c[ni][3], u[ni][0],
                  u[ni][1], u[ni][2], u[ni][3]);
      } else {
        emit_pair(ni, c[ni][0], c[ni][1], c[ni][2], c[ni][3], 0.f, 0.f, 0.f,
                  0.f);
      }
    }
  }

  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    const int r0_cnt = min(32, m_rem);
    emit_direct_push_tile32(smem.dp, r0_cnt, m0, tile, n_out, mb, push_world);
    if (m_rem > 32) {
      emit_direct_push_tile32(smem.dp + 32 * 32, m_rem - 32, m0 + 32, tile,
                              n_out, mb, push_world);
    }
  }
}

// 2. Split-K M=1 Kernel (saturates 68 SMs on 2080 Ti for narrow N)
__global__ __launch_bounds__(128, 6) void nvfp4_qpn2_splitk_part_m1_sm75_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, float* __restrict__ partial, int n_out,
    int k, int split_k) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = tile * 32 + qpn2_col_from_lane(lane);
  const int groups = k >> 4;

  const int g_per = (groups + split_k - 1) / split_k;
  const int g_beg = sk * g_per;
  const int g_end = min(groups, g_beg + g_per);

  const uint2* c_base =
      w_codes + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint4* a_base = reinterpret_cast<const uint4*>(a_fp16);

  float acc = 0.0f;
  for (int g = g_beg + warp; g < g_end; g += kWarps) {
    const size_t goff = static_cast<size_t>(g) * 32u;
    const uint2 q = __ldcs(c_base + goff);
    const uint8_t sb = __ldg(s_base + goff);
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb);
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
    dequant_e2m1x8_qpn2<true>(q.y, sc7, w4, w5, w6, w7);
    acc += dot16_qpn2_row(w0, w1, w2, w3, w4, w5, w6, w7, a_base + g * 2);
  }

  s_acc[warp][lane] = acc;
  __syncthreads();
  if (warp == 0) {
    const float sum = (s_acc[0][lane] + s_acc[1][lane]) +
                      (s_acc[2][lane] + s_acc[3][lane]);
    partial[static_cast<size_t>(sk) * n_out + col] = sum;
  }
}

__global__ __launch_bounds__(256, 4) void nvfp4_splitk_reduce_sm75_kernel(
    const float* __restrict__ partial, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, int m, int n, int split_k, bool fuse_silu,
    half* __restrict__ out_k16) {
  const int n_out = fuse_silu ? (n >> 1) : n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  const size_t total = static_cast<size_t>(m) * n_out;
  if (idx >= total) return;
  const int mi = static_cast<int>(idx / n_out);
  const int col = static_cast<int>(idx % n_out);
  const size_t sk_stride = static_cast<size_t>(m) * n;
  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;

  float g = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    g += partial[static_cast<size_t>(s) * sk_stride +
                 static_cast<size_t>(mi) * n + col];
  }
  float val = g * scale128;
  if (fuse_silu) {
    float u = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      u += partial[static_cast<size_t>(s) * sk_stride +
                   static_cast<size_t>(mi) * n + (col + n_out)];
    }
    val = silu_f32(val) * (u * scale128);
  } else if (bias != nullptr) {
    val += __half2float(__ldg(bias + col));
  }
  const half vh = __float2half(val);
  out_fp16[idx] = vh;
  if (out_k16 != nullptr) {
    out_k16[k16_half_index(mi, col, m)] = vh;
  }
}

// 3. RAW Layout NVFP4 Decode Kernel (Branchless Zero-LUT e2m1_to_f32)
__global__ __launch_bounds__(256, 3) void nvfp4_raw_decode_sm75_kernel(
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, int m, int n_out, int k, bool fuse_silu) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = static_cast<int>(blockIdx.x) * 8 + warp_id;
  if (col >= n_out) return;
  const int groups = k >> 4;
  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;

  auto row_dot = [&](int row_idx, int mi) -> float {
    const uint8_t* c_row = w_codes + static_cast<size_t>(row_idx) * (k >> 1);
    const uint8_t* s_row = w_scales + static_cast<size_t>(row_idx) * groups;
    const half* a_row = a_fp16 + static_cast<size_t>(mi) * k;
    float sum = 0.0f;
    for (int g = lane; g < groups; g += 32) {
      const float sc = fp8_e4m3_to_f32(__ldg(s_row + g)) * gs;
      const uint2 raw8 = load_u2_unaligned(c_row + static_cast<size_t>(g) * 8);
      const half* ag = a_row + g * 16;
      float gsum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint8_t nib = static_cast<uint8_t>((raw8.x >> (i * 4)) & 0xFu);
        gsum = fmaf(e2m1_to_f32(nib), __half2float(ag[i]), gsum);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint8_t nib = static_cast<uint8_t>((raw8.y >> (i * 4)) & 0xFu);
        gsum = fmaf(e2m1_to_f32(nib), __half2float(ag[i + 8]), gsum);
      }
      sum = fmaf(gsum, sc, sum);
    }
    return onecat::sm75::warp_reduce_sum(sum);
  };

  for (int mi = 0; mi < m; ++mi) {
    float v = row_dot(col, mi);
    if (fuse_silu) {
      float u = row_dot(col + n_out, mi);
      if (lane == 0) {
        out_fp16[static_cast<size_t>(mi) * n_out + col] =
            __float2half(silu_f32(v) * u);
      }
    } else if (lane == 0) {
      if (bias != nullptr) v += __half2float(__ldg(bias + col));
      out_fp16[static_cast<size_t>(mi) * n_out + col] = __float2half(v);
    }
  }
}

// 4. Fused Split-4 QPN2 Decode Kernels (M=1 GEMV + M=2..16 Native Turing TC)
__global__ __launch_bounds__(128, 6) void nvfp4_qpn2_split4_m1_sm75_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, float global_scale,
    half* __restrict__ out0, half* __restrict__ out1, half* __restrict__ out2,
    half* __restrict__ out3, int w0, int w1, int w2, int w3, int k) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = tile * 32 + qpn2_col_from_lane(lane);
  const int groups = k >> 4;

  const uint2* c_base =
      w_codes + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint4* a_base = reinterpret_cast<const uint4*>(a_fp16);

  float acc = 0.0f;
  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sb_cur =
      (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;

  for (int g = warp; g < groups; g += kWarps) {
    const int g_nxt = g + kWarps;
    uint2 q_nxt = make_uint2(0u, 0u);
    uint8_t sb_nxt = 0u;
    if (g_nxt < groups) {
      const size_t noff = static_cast<size_t>(g_nxt) * 32u;
      q_nxt = __ldcs(c_base + noff);
      sb_nxt = __ldg(s_base + noff);
    }
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb_cur);
    half2 h0, h1, h2, h3, h4, h5, h6, h7;
    dequant_e2m1x8_qpn2<true>(q_cur.x, sc7, h0, h1, h2, h3);
    dequant_e2m1x8_qpn2<true>(q_cur.y, sc7, h4, h5, h6, h7);
    acc += dot16_qpn2_row(h0, h1, h2, h3, h4, h5, h6, h7, a_base + g * 2);
    q_cur = q_nxt;
    sb_cur = sb_nxt;
  }

  s_acc[warp][lane] = acc;
  __syncthreads();
  if (warp != 0) return;

  const half vh = __float2half(
      ((s_acc[0][lane] + s_acc[1][lane]) + (s_acc[2][lane] + s_acc[3][lane])) *
      (global_scale * 128.0f));
  const int o1 = w0, o2 = w0 + w1, o3 = o2 + w2;
  if (col < o1) {
    if (out0) out0[col] = vh;
  } else if (col < o2) {
    if (out1) out1[col - o1] = vh;
  } else if (col < o3) {
    if (out2) out2[col - o2] = vh;
  } else {
    if (out3) out3[col - o3] = vh;
  }
}

__global__ __launch_bounds__(256, 3) void nvfp4_qpn2_split4_tc8_w8_sm75_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, float global_scale,
    half* __restrict__ out0, half* __restrict__ out1, half* __restrict__ out2,
    half* __restrict__ out3, int w0, int w1, int w2, int w3, int m_actual,
    int m_off, int k) {
  constexpr int kWarps = 8;
  __shared__ float s_red[kWarps][8][32];
  const int tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, g_id = lane >> 2, t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int groups = k >> 4;
  const uint2* c_base =
      w_codes + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * groups * 32u + lane;
  const bool r0_ok = (g_id < m_actual);
  const half* a_r0 =
      a_fp16 + static_cast<size_t>(m_off + (r0_ok ? g_id : 0)) * k;

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;
  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sb_cur =
      (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;
  for (int g = warp; g < groups; g += kWarps) {
    const int g_nxt = g + kWarps;
    const uint2 q_nxt =
        (g_nxt < groups) ? __ldcs(c_base + static_cast<size_t>(g_nxt) * 32u)
                         : make_uint2(0u, 0u);
    const uint8_t sb_nxt =
        (g_nxt < groups) ? __ldg(s_base + static_cast<size_t>(g_nxt) * 32u) : 0u;
    const int k_off = g * 16;
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id))
              : 0u;
    const uint32_t a2 =
        r0_ok
            ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8))
            : 0u;
    const uint32_t sc_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(sb_cur));
    auto cb_step = [&](int cb, float& d0, float& d1) {
      const int sl = qpn2_lane_from_col(cb * 8 + g_id);
      uint32_t b0, b1;
      dequant_qpn2_tid_pair(__shfl_sync(0xffffffffu, q_cur.x, sl),
                            __shfl_sync(0xffffffffu, q_cur.y, sl),
                            __shfl_sync(0xffffffffu, sc_u, sl), sh, b0, b1);
      float t2 = 0.f, t3 = 0.f;
      mma_m16n8k8_pair_f16_f32(d0, d1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    };
    cb_step(0, c00, c01);
    cb_step(1, c10, c11);
    cb_step(2, c20, c21);
    cb_step(3, c30, c31);
    q_cur = q_nxt;
    sb_cur = sb_nxt;
  }
  s_red[warp][g_id][2 * t_id] = c00;
  s_red[warp][g_id][2 * t_id + 1] = c01;
  s_red[warp][g_id][8 + 2 * t_id] = c10;
  s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
  s_red[warp][g_id][16 + 2 * t_id] = c20;
  s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
  s_red[warp][g_id][24 + 2 * t_id] = c30;
  s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
  __syncthreads();
  if (warp >= m_actual) return;
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) sum += s_red[w][warp][lane];
  const half vh = __float2half(sum * (global_scale * 128.0f));
  const int row_out = m_off + warp;
  const int col = tile * 32 + lane, o1 = w0, o2 = w0 + w1, o3 = o2 + w2;
  if (col < o1) {
    if (out0) out0[static_cast<size_t>(row_out) * w0 + col] = vh;
  } else if (col < o2) {
    if (out1) out1[static_cast<size_t>(row_out) * w1 + (col - o1)] = vh;
  } else if (col < o3) {
    if (out2) out2[static_cast<size_t>(row_out) * w2 + (col - o2)] = vh;
  } else {
    if (out3) out3[static_cast<size_t>(row_out) * w3 + (col - o3)] = vh;
  }
}

// 5. M=1 NVFP4 QPN2 Argmax + Vocab Remap Kernel (Single-Pass)
__global__ __launch_bounds__(128, 4) void nvfp4_qpn2_m1_argmax_remap_sm75_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ input, const int32_t* __restrict__ vocab_map,
    uint2* __restrict__ blk_max, uint2* __restrict__ out_packed, int n_tiles,
    int k, float global_scale) {
  constexpr int kWarps = 4;
  __shared__ float partials[kWarps][32];
  __shared__ float s_bv[kWarps];
  __shared__ int32_t s_bi[kWarps];
  __shared__ bool s_is_last;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int out_tile = static_cast<int>(blockIdx.x);
  const int groups = k >> 4;
  const int per_warp = groups / kWarps;
  const int g_begin = warp * per_warp;

  const uint2* c_ptr =
      w_codes + static_cast<size_t>(out_tile) * groups * 32u +
      static_cast<size_t>(g_begin) * 32u + lane;
  const uint8_t* s_ptr =
      w_scales + static_cast<size_t>(out_tile) * groups * 32u +
      static_cast<size_t>(g_begin) * 32u + lane;
  const uint4* a_ptr =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(g_begin) * 16u);

  float acc = 0.0f;
  for (int it = 0; it < per_warp; ++it) {
    const uint2 q = __ldcs(c_ptr + static_cast<size_t>(it) * 32u);
    const uint8_t sb = __ldg(s_ptr + static_cast<size_t>(it) * 32u);
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb);
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
    dequant_e2m1x8_qpn2<true>(q.y, sc7, w4, w5, w6, w7);
    acc += dot16_qpn2_row(w0, w1, w2, w3, w4, w5, w6, w7, a_ptr + it * 2);
  }

  partials[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    float v = ((partials[0][lane] + partials[1][lane]) +
               (partials[2][lane] + partials[3][lane])) *
              (global_scale * 128.0f);
    const int32_t col = out_tile * 32 + qpn2_col_from_lane(lane);
    int32_t gid = (vocab_map != nullptr) ? __ldg(vocab_map + col) : col;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, gid, off);
      if (ov > v || (ov == v && oi < gid)) {
        v = ov;
        gid = oi;
      }
    }
    if (lane == 0) {
      const uint32_t vb = __float_as_uint(v);
      const uint32_t gb = static_cast<uint32_t>(gid);
      asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
                   :
                   : "l"(blk_max + out_tile), "r"(vb), "r"(gb)
                   : "memory");
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_sm75_qpn2_argmax_done)
                 : "memory");
    s_is_last = (prev == static_cast<uint32_t>(n_tiles - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_sm75_qpn2_argmax_done)
                   : "memory");
    }
  }
  __syncthreads();
  if (s_is_last) {
    __threadfence();
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;
    for (int i = static_cast<int>(threadIdx.x); i < n_tiles; i += 128) {
      const uint2 p = __ldcg(blk_max + i);
      const float v = __uint_as_float(p.x);
      const int32_t id = static_cast<int32_t>(p.y);
      if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_bv[warp] = bv;
      s_bi[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float fbv = s_bv[0];
      int32_t fbi = s_bi[0];
      for (int w = 1; w < kWarps; ++w) {
        if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) {
          fbv = s_bv[w];
          fbi = s_bi[w];
        }
      }
      out_packed[0] =
          make_uint2(__float_as_uint(fbv), static_cast<uint32_t>(fbi));
    }
  }
}

// 6. Prefill Epilogue Helpers (Split-4 Copy, DirectPush Copy)
__global__ __launch_bounds__(256, 4) void split4_copy_epilogue_sm75_kernel(
    const half* __restrict__ src, half* __restrict__ out0,
    half* __restrict__ out1, half* __restrict__ out2, half* __restrict__ out3,
    int m, int w0, int w1, int w2, int w3) {
  const int n_tot = w0 + w1 + w2 + w3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  const size_t total = static_cast<size_t>(m) * n_tot;
  if (idx >= total) return;
  const int mi = static_cast<int>(idx / n_tot);
  const int col = static_cast<int>(idx % n_tot);
  const half v = src[idx];
  if (col < w0) {
    if (out0) out0[static_cast<size_t>(mi) * w0 + col] = v;
  } else if (col < w0 + w1) {
    if (out1) out1[static_cast<size_t>(mi) * w1 + (col - w0)] = v;
  } else if (col < w0 + w1 + w2) {
    if (out2) out2[static_cast<size_t>(mi) * w2 + (col - w0 - w1)] = v;
  } else {
    if (out3) out3[static_cast<size_t>(mi) * w3 + (col - w0 - w1 - w2)] = v;
  }
}

__global__ __launch_bounds__(256, 4) void direct_push_copy_epilogue_sm75_kernel(
    const half* __restrict__ out_fp16, int m, int n, DirectPushMailbox mb,
    int push_world) {
  const int vec_n = n >> 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  const size_t total = static_cast<size_t>(m) * vec_n;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / vec_n);
  const int vcol = static_cast<int>(idx % vec_n);
  const uint32_t gen = dp_ld_cv_u32(mb.push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const uint16_t* p = reinterpret_cast<const uint16_t*>(out_fp16 + idx * 8u);
  const uint4 pack_v4 = make_uint4(
      static_cast<uint32_t>(dp_escape_u16(p[0])) |
          (static_cast<uint32_t>(dp_escape_u16(p[1])) << 16),
      static_cast<uint32_t>(dp_escape_u16(p[2])) |
          (static_cast<uint32_t>(dp_escape_u16(p[3])) << 16),
      static_cast<uint32_t>(dp_escape_u16(p[4])) |
          (static_cast<uint32_t>(dp_escape_u16(p[5])) << 16),
      static_cast<uint32_t>(dp_escape_u16(p[6])) |
          (static_cast<uint32_t>(dp_escape_u16(p[7])) << 16));
  uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
  if (push_world == 4) {
    uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
    uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
    const int p0 = (vcol + row) % 3;
    uint4* const d0 = (p0 == 0) ? tx0 : ((p0 == 1) ? tx1 : tx2);
    uint4* const d1 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx0);
    uint4* const d2 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx0 : tx1);
    dp_st_vol_v4(d0 + idx, pack_v4);
    dp_st_vol_v4(d1 + idx, pack_v4);
    dp_st_vol_v4(d2 + idx, pack_v4);
  } else {
    dp_st_vol_v4(tx0 + idx, pack_v4);
  }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM86 NVFP4 (QPN2 & RAW) GEMM, DirectPush,
// Fused SiLU-Mul, Split-4, QKVZ+BA & M=1 Argmax Remap Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_gemm.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm86_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm70::nvfp4_detail::pack_h2_u32;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_escape_u16;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_st_vol_v4;
using onecat::sm70::nvfp4_detail::k16_half_index;
using onecat::sm70::nvfp4_detail::load_u2_unaligned;

__device__ uint32_t g_sm86_qpn2_argmax_done = 0u;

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
    const half* __restrict__ s_tile, int m_rows, int row_base, int tile, int n_out,
    DirectPushMailbox mb, int push_world) {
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

// ============================================================================
// 1. Native SM86 QPN2 Decode Kernel (M = 1..16, 4 Warps/CTA, Coalesced 256B)
// ============================================================================

template <int M_MAX, bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(256, 4)
void nvfp4_qpn2_decode_sm86_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int m_actual,
    int n_out, int k, DirectPushMailbox mb, int push_world) {
  constexpr int kWarps = 8;
  __shared__ float s_acc[kWarps][M_MAX][32];
  __shared__ float s_up[FUSE_SILU ? kWarps : 1][FUSE_SILU ? M_MAX : 1][32];
  __shared__ half s_dp[DIRECT_PUSH ? (M_MAX * 32) : 1];

  const int tile = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col_local = qpn2_col_from_lane(lane);
  const int col = tile * 32 + col_local;
  const int groups = k >> 4;
  const int k_vec = k >> 3;

  const size_t tile_stride = static_cast<size_t>(groups) * 32u;
  const size_t up_tile_off =
      FUSE_SILU ? (static_cast<size_t>(n_out >> 5) * tile_stride) : 0u;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * tile_stride + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * tile_stride + lane;
  const uint4* a_base = reinterpret_cast<const uint4*>(a_fp16);

  float acc[M_MAX];
  float acc_up[FUSE_SILU ? M_MAX : 1];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) {
    acc[mi] = 0.0f;
    if constexpr (FUSE_SILU) acc_up[mi] = 0.0f;
  }

  // 2-deep software prefetch of QPN2 codes & FP8 scales overlaps DRAM with HFMA2!
  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sb_cur =
      (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;
  uint2 qu_cur = (FUSE_SILU && warp < groups)
                     ? __ldcs(c_base + up_tile_off + static_cast<size_t>(warp) * 32u)
                     : make_uint2(0u, 0u);
  uint8_t su_cur = (FUSE_SILU && warp < groups)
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

    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb_cur);
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    dequant_e2m1x8_qpn2<true>(q_cur.x, sc7, w0, w1, w2, w3);
    dequant_e2m1x8_qpn2<true>(q_cur.y, sc7, w4, w5, w6, w7);

    if constexpr (FUSE_SILU && M_MAX == 1) {
      const uint4 a01 = __ldg(a_base + g * 2), a23 = __ldg(a_base + g * 2 + 1);
      auto d16 = [&](half2 u0, half2 u1, half2 u2, half2 u3, half2 u4, half2 u5, half2 u6, half2 u7) -> float {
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
      acc[0] += d16(w0, w1, w2, w3, w4, w5, w6, w7);
      const half2 scu = fp8_e4m3_to_half2_pow7_dup(su_cur);
      dequant_e2m1x8_qpn2<true>(qu_cur.x, scu, w0, w1, w2, w3);
      dequant_e2m1x8_qpn2<true>(qu_cur.y, scu, w4, w5, w6, w7);
      acc_up[0] += d16(w0, w1, w2, w3, w4, w5, w6, w7);
    } else {
#pragma unroll
      for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi < m_actual) {
          const uint4* ap = a_base + static_cast<size_t>(mi) * k_vec + g * 2;
          acc[mi] += dot16_qpn2_row(w0, w1, w2, w3, w4, w5, w6, w7, ap);
        }
      }
      if constexpr (FUSE_SILU) {
        const half2 scu = fp8_e4m3_to_half2_pow7_dup(su_cur);
        dequant_e2m1x8_qpn2<true>(qu_cur.x, scu, w0, w1, w2, w3);
        dequant_e2m1x8_qpn2<true>(qu_cur.y, scu, w4, w5, w6, w7);
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
          if (mi < m_actual) {
            const uint4* ap = a_base + static_cast<size_t>(mi) * k_vec + g * 2;
            acc_up[mi] += dot16_qpn2_row(w0, w1, w2, w3, w4, w5, w6, w7, ap);
          }
        }
      }
    }
    q_cur = q_nxt;
    sb_cur = sb_nxt;
    if constexpr (FUSE_SILU) {
      qu_cur = qu_nxt;
      su_cur = su_nxt;
    }
  }

  // Single-barrier cooperative reduction across all M_MAX rows!
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) {
    if (mi < m_actual) {
      s_acc[warp][mi][lane] = acc[mi];
      if constexpr (FUSE_SILU) s_up[warp][mi][lane] = acc_up[mi];
    }
  }
  __syncthreads();

  const float gs =
      (d_global_scale != nullptr) ? __ldg(d_global_scale) : h_global_scale;
  const float scale128 = gs * 128.0f;
  const float bval = (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;

  for (int mi = warp; mi < m_actual; mi += kWarps) {
    float gsum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) gsum += s_acc[w][mi][lane];
    float val = gsum * scale128;
    if constexpr (FUSE_SILU) {
      float usum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) usum += s_up[w][mi][lane];
      val = silu_f32(val) * (usum * scale128);
    } else {
      val += bval;
    }
    const half vh = __float2half(val);
    out_fp16[static_cast<size_t>(mi) * n_out + col] = vh;
    if constexpr (WRITE_K16) {
      out_k16[k16_half_index(mi, col, m_actual)] = vh;
    }
    if constexpr (DIRECT_PUSH) {
      s_dp[mi * 32 + col_local] = vh;
    }
  }
  if constexpr (DIRECT_PUSH) {
    __syncthreads();
    emit_direct_push_tile32(s_dp, m_actual, 0, tile, n_out, mb, push_world);
  }
}


// ============================================================================
// 1b. 8-Warp (256-thread) Coalesced BN=32 Register-Shuffle Ampere TC Kernel
//     M=2..8: 8 warps split K -> 16-32 warps/SM on grid=160/256/272,
//     100% coalesced 256B loads, 4x/8x A reuse, alternating Gate/Up prefetch.
// ============================================================================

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

template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(256, 4) void nvfp4_qpn2_tc8_w8_sm86_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, half* __restrict__ out_k16, int m_actual,
    int n_out, int k, DirectPushMailbox mb, int push_world) {
  constexpr int kWarps = 8;
  union SmemBuf {
    float red[kWarps][8][32];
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

  auto run4 = [&](uint2 qv, uint8_t sbv, uint32_t a0, uint32_t a2,
                  float& r00, float& r01, float& r10, float& r11,
                  float& r20, float& r21, float& r30, float& r31) {
    const uint32_t sc_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(sbv));
    auto cb_step = [&](int cb, float& d0, float& d1) {
      const int sl = qpn2_lane_from_col(cb * 8 + g_id);
      const uint32_t qx = __shfl_sync(0xffffffffu, qv.x, sl);
      const uint32_t qy = __shfl_sync(0xffffffffu, qv.y, sl);
      const uint32_t sc = __shfl_sync(0xffffffffu, sc_u, sl);
      uint32_t b0, b1;
      dequant_qpn2_tid_pair(qx, qy, sc, sh, b0, b1);
      float t2 = 0.f, t3 = 0.f;
      onecat::sm86::mma_m16n8k16_f16(d0, d1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    };
    cb_step(0, r00, r01); cb_step(1, r10, r11);
    cb_step(2, r20, r21); cb_step(3, r30, r31);
  };

  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sb_cur =
      (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;

  for (int g = warp; g < groups; g += kWarps) {
    const int k_off = g * 16;
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
    const uint32_t a2 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;

    if constexpr (FUSE_SILU) {
      const size_t goff = static_cast<size_t>(g) * 32u;
      const uint2 qu = __ldcs(c_base + up_tile_off + goff);
      const uint8_t su = __ldg(s_base + up_tile_off + goff);
      run4(q_cur, sb_cur, a0, a2, c00, c01, c10, c11, c20, c21, c30, c31);
      const int g_nxt = g + kWarps;
      if (g_nxt < groups) {
        const size_t noff = static_cast<size_t>(g_nxt) * 32u;
        q_cur = __ldcs(c_base + noff);
        sb_cur = __ldg(s_base + noff);
      }
      run4(qu, su, a0, a2, u00, u01, u10, u11, u20, u21, u30, u31);
    } else {
      const int g_nxt = g + kWarps;
      uint2 q_nxt = make_uint2(0u, 0u);
      uint8_t sb_nxt = 0u;
      if (g_nxt < groups) {
        const size_t noff = static_cast<size_t>(g_nxt) * 32u;
        q_nxt = __ldcs(c_base + noff);
        sb_nxt = __ldg(s_base + noff);
      }
      run4(q_cur, sb_cur, a0, a2, c00, c01, c10, c11, c20, c21, c30, c31);
      q_cur = q_nxt;
      sb_cur = sb_nxt;
    }
  }

  auto scatter8 = [&](float r00, float r01, float r10, float r11,
                      float r20, float r21, float r30, float r31) {
    smem.red[warp][g_id][2 * t_id] = r00; smem.red[warp][g_id][2 * t_id + 1] = r01;
    smem.red[warp][g_id][8 + 2 * t_id] = r10; smem.red[warp][g_id][8 + 2 * t_id + 1] = r11;
    smem.red[warp][g_id][16 + 2 * t_id] = r20; smem.red[warp][g_id][16 + 2 * t_id + 1] = r21;
    smem.red[warp][g_id][24 + 2 * t_id] = r30; smem.red[warp][g_id][24 + 2 * t_id + 1] = r31;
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

template <bool FUSE_SILU, bool WRITE_K16, bool DIRECT_PUSH>
__global__ __launch_bounds__(128, 4) void nvfp4_qpn2_tc16_sm86_kernel(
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
      onecat::sm86::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    };
    cb_step(0, r00, r01, r02, r03); cb_step(1, r10, r11, r12, r13);
    cb_step(2, r20, r21, r22, r23); cb_step(3, r30, r31, r32, r33);
  };

  for (int g = warp; g < groups; g += 4) {
    const size_t goff = static_cast<size_t>(g) * 32u;
    const int k_off = g * 16;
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

__global__ __launch_bounds__(256, 4) void nvfp4_qpn2_split4_tc8_w8_sm86_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, float global_scale,
    half* __restrict__ out0, half* __restrict__ out1, half* __restrict__ out2,
    half* __restrict__ out3, int w0, int w1, int w2, int w3, int m_actual, int k) {
  constexpr int kWarps = 8;
  __shared__ float s_red[kWarps][8][32];
  const int tile = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, g_id = lane >> 2, t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int groups = k >> 4;
  const uint2* c_base = w_codes + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint8_t* s_base = w_scales + static_cast<size_t>(tile) * groups * 32u + lane;
  const bool r0_ok = (g_id < m_actual);
  const half* a_r0 = a_fp16 + static_cast<size_t>(r0_ok ? g_id : 0) * k;

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;
  uint2 q_cur = (warp < groups) ? __ldcs(c_base + static_cast<size_t>(warp) * 32u) : make_uint2(0u, 0u);
  uint8_t sb_cur = (warp < groups) ? __ldg(s_base + static_cast<size_t>(warp) * 32u) : 0u;
  for (int g = warp; g < groups; g += kWarps) {
    const int g_nxt = g + kWarps;
    uint2 q_nxt = (g_nxt < groups) ? __ldcs(c_base + static_cast<size_t>(g_nxt) * 32u) : make_uint2(0u, 0u);
    uint8_t sb_nxt = (g_nxt < groups) ? __ldg(s_base + static_cast<size_t>(g_nxt) * 32u) : 0u;
    const int k_off = g * 16;
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;
    const uint32_t sc_u = pack_h2_u32(fp8_e4m3_to_half2_pow7_dup(sb_cur));
    auto cb_step = [&](int cb, float& d0, float& d1) {
      const int sl = qpn2_lane_from_col(cb * 8 + g_id);
      uint32_t b0, b1;
      dequant_qpn2_tid_pair(__shfl_sync(0xffffffffu, q_cur.x, sl),
                            __shfl_sync(0xffffffffu, q_cur.y, sl),
                            __shfl_sync(0xffffffffu, sc_u, sl), sh, b0, b1);
      float t2 = 0.f, t3 = 0.f;
      onecat::sm86::mma_m16n8k16_f16(d0, d1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    };
    cb_step(0, c00, c01); cb_step(1, c10, c11); cb_step(2, c20, c21); cb_step(3, c30, c31);
    q_cur = q_nxt; sb_cur = sb_nxt;
  }
  s_red[warp][g_id][2 * t_id] = c00; s_red[warp][g_id][2 * t_id + 1] = c01;
  s_red[warp][g_id][8 + 2 * t_id] = c10; s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
  s_red[warp][g_id][16 + 2 * t_id] = c20; s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
  s_red[warp][g_id][24 + 2 * t_id] = c30; s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
  __syncthreads();
  if (warp >= m_actual) return;
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) sum += s_red[w][warp][lane];
  const half vh = __float2half(sum * (global_scale * 128.0f));
  const int col = tile * 32 + lane, o1 = w0, o2 = w0 + w1, o3 = o2 + w2;
  if (col < o1) { if (out0) out0[static_cast<size_t>(warp) * w0 + col] = vh; }
  else if (col < o2) { if (out1) out1[static_cast<size_t>(warp) * w1 + (col - o1)] = vh; }
  else if (col < o3) { if (out2) out2[static_cast<size_t>(warp) * w2 + (col - o2)] = vh; }
  else { if (out3) out3[static_cast<size_t>(warp) * w3 + (col - o3)] = vh; }
}

// Split-K variant for small N (e.g. N/32 < 164) to saturate all 82 SMs on 3090.
template <int M_MAX>
__global__ __launch_bounds__(128, 6) void nvfp4_qpn2_splitk_part_sm86_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, float* __restrict__ partial, int m_actual,
    int n_out, int k, int split_k) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = tile * 32 + qpn2_col_from_lane(lane);
  const int groups = k >> 4;
  const int k_vec = k >> 3;

  const int g_per = (groups + split_k - 1) / split_k;
  const int g_beg = sk * g_per;
  const int g_end = min(groups, g_beg + g_per);

  const uint2* c_base =
      w_codes + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint4* a_base = reinterpret_cast<const uint4*>(a_fp16);

  float acc[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

  for (int g = g_beg + warp; g < g_end; g += kWarps) {
    const size_t goff = static_cast<size_t>(g) * 32u;
    const uint2 q = __ldcs(c_base + goff);
    const uint8_t sb = __ldg(s_base + goff);
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb);
    half2 w0, w1, w2, w3, w4, w5, w6, w7;
    dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
    dequant_e2m1x8_qpn2<true>(q.y, sc7, w4, w5, w6, w7);
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        const uint4* ap = a_base + static_cast<size_t>(mi) * k_vec + g * 2;
        acc[mi] += dot16_qpn2_row(w0, w1, w2, w3, w4, w5, w6, w7, ap);
      }
    }
  }

  const size_t sk_stride = static_cast<size_t>(m_actual) * n_out;
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) {
    if (mi >= m_actual) break;
    s_acc[warp][lane] = acc[mi];
    __syncthreads();
    if (warp == 0) {
      const float sum = s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] +
                        s_acc[3][lane];
      partial[static_cast<size_t>(sk) * sk_stride +
              static_cast<size_t>(mi) * n_out + col] = sum;
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256, 4) void nvfp4_splitk_reduce_sm86_kernel(
    const float* __restrict__ partial, const half* __restrict__ bias,
    const float* __restrict__ d_global_scale, float h_global_scale,
    half* __restrict__ out_fp16, int m, int n, int split_k, bool fuse_silu,
    half* __restrict__ out_k16) {
  const int n_out = fuse_silu ? (n >> 1) : n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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

// ============================================================================
// 2. RAW Layout NVFP4 Decode Kernel (when layout == ONECAT_LAYOUT_NVFP4_RAW)
// ============================================================================

static __device__ __forceinline__ float decode_e2m1_nibble(uint32_t nib) {
  constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float mag = kLut[nib & 7u];
  return (nib & 8u) ? -mag : mag;
}

__global__ __launch_bounds__(256, 4) void nvfp4_raw_decode_sm86_kernel(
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
        const uint32_t nib = (raw8.x >> (i * 4)) & 0xFu;
        gsum = fmaf(decode_e2m1_nibble(nib), __half2float(ag[i]), gsum);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (raw8.y >> (i * 4)) & 0xFu;
        gsum = fmaf(decode_e2m1_nibble(nib), __half2float(ag[i + 8]), gsum);
      }
      sum = fmaf(gsum, sc, sum);
    }
    return onecat::sm70::warp_reduce_sum(sum);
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

// ============================================================================
// 3. Fused Split-4 QPN2 Decode Kernel
// ============================================================================

template <int M_MAX>
__global__ __launch_bounds__(128, (M_MAX <= 4) ? 8 : 6) void nvfp4_qpn2_split4_sm86_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ a_fp16, float global_scale,
    half* __restrict__ out0, half* __restrict__ out1, half* __restrict__ out2,
    half* __restrict__ out3, int w0, int w1, int w2, int w3, int m_actual,
    int k) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][M_MAX][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = tile * 32 + qpn2_col_from_lane(lane);
  const int groups = k >> 4;
  const int k_vec = k >> 3;

  const uint2* c_base =
      w_codes + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint8_t* s_base =
      w_scales + static_cast<size_t>(tile) * groups * 32u + lane;
  const uint4* a_base = reinterpret_cast<const uint4*>(a_fp16);

  float acc[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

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
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        const uint4* ap = a_base + static_cast<size_t>(mi) * k_vec + g * 2;
        acc[mi] += dot16_qpn2_row(h0, h1, h2, h3, h4, h5, h6, h7, ap);
      }
    }
    q_cur = q_nxt;
    sb_cur = sb_nxt;
  }

#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) s_acc[warp][mi][lane] = acc[mi];
  __syncthreads();

  const float scale128 = global_scale * 128.0f;
  const int o1 = w0, o2 = w0 + w1, o3 = o2 + w2;
  for (int mi = warp; mi < m_actual; mi += kWarps) {
    const half vh = __float2half(
        (s_acc[0][mi][lane] + s_acc[1][mi][lane] + s_acc[2][mi][lane] +
         s_acc[3][mi][lane]) *
        scale128);
    if (col < o1) {
      if (out0 != nullptr) out0[static_cast<size_t>(mi) * w0 + col] = vh;
    } else if (col < o2) {
      if (out1 != nullptr) out1[static_cast<size_t>(mi) * w1 + (col - o1)] = vh;
    } else if (col < o3) {
      if (out2 != nullptr) out2[static_cast<size_t>(mi) * w2 + (col - o2)] = vh;
    } else {
      if (out3 != nullptr) out3[static_cast<size_t>(mi) * w3 + (col - o3)] = vh;
    }
  }
}

// ============================================================================
// 4. M=1 NVFP4 QPN2 Argmax + Vocab Remap Kernel (Single-Pass)
// ============================================================================

__global__ __launch_bounds__(128, 6) void nvfp4_qpn2_m1_argmax_remap_sm86_kernel(
    const uint2* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const half* __restrict__ input, const int32_t* __restrict__ vocab_map,
    uint2* __restrict__ blk_max, uint2* __restrict__ out_packed, int n_tiles,
    int k, float global_scale) {
  constexpr int kWarps = 4;
  __shared__ float partials[kWarps][32];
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
    float v = (partials[0][lane] + partials[1][lane] + partials[2][lane] +
               partials[3][lane]) *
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
                 : "l"(&g_sm86_qpn2_argmax_done)
                 : "memory");
    s_is_last = (prev == static_cast<uint32_t>(n_tiles - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_sm86_qpn2_argmax_done)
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
    // Warp reduce then block reduce in partials[0..3][0]
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    __shared__ float s_bv[kWarps];
    __shared__ int32_t s_bi[kWarps];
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

// ============================================================================
// 5. Prefill Helpers (SiLU-Mul, K16 Pack, Split-4, DirectPush Epilogue)
// ============================================================================

__global__ void split4_copy_epilogue_kernel(const half* __restrict__ src,
                                            half* __restrict__ out0,
                                            half* __restrict__ out1,
                                            half* __restrict__ out2,
                                            half* __restrict__ out3, int m,
                                            int w0, int w1, int w2, int w3) {
  const int n_tot = w0 + w1 + w2 + w3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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

__global__ void direct_push_copy_epilogue_kernel(
    const half* __restrict__ out_fp16, int m, int n, DirectPushMailbox mb,
    int push_world) {
  const int vec_n = n >> 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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

// Unified launcher for QPN2 decode (M <= 16) + prefill fallback (M > 16)
OnecatStatus launch_qpn2_gemm_internal(
    OnecatSession sess, const void* a_fp16, const void* w_codes,
    const void* w_scales, const float* d_global_scale, float h_global_scale,
    const void* bias, void* out_fp16, void* out_k16, void* workspace,
    size_t workspace_bytes, int32_t m, int32_t n_weight, int32_t k,
    bool fuse_silu, DirectPushMailbox mb, int32_t push_world,
    OnecatStream stream, cudaStream_t cu_stream) {
  if (m <= 0 || n_weight <= 0 || k <= 0) return ONECAT_OK;
  const int32_t n_out = fuse_silu ? (n_weight >> 1) : n_weight;
  const bool has_dp = (push_world == 2 || push_world == 4) &&
                      mb.slot0[0] != nullptr && mb.push_gen != nullptr;
  const bool has_k16 = (out_k16 != nullptr);

  if ((m <= 32 || sess == nullptr) && (n_out % 32) == 0 && (k % 16) == 0 &&
      ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u)) {
    const int32_t n_tiles = n_out >> 5;
    // Use Split-K when grid is under-occupied (<164 tiles on 82 SMs) and no DP
    if (m == 1 && !has_dp && n_tiles < 82 && (k >> 4) >= 64 && workspace != nullptr) {
      int32_t sk = (n_tiles <= 42) ? 4 : 2;
      const size_t need =
          static_cast<size_t>(sk) * m * n_weight * sizeof(float);
      if (workspace_bytes >= need) {
        const dim3 grid(static_cast<unsigned>(n_weight >> 5),
                        static_cast<unsigned>(sk));
        auto* part = static_cast<float*>(workspace);
        nvfp4_qpn2_splitk_part_sm86_kernel<1><<<grid, 128, 0, cu_stream>>>(
            static_cast<const uint2*>(w_codes), static_cast<const uint8_t*>(w_scales),
            static_cast<const half*>(a_fp16), part, m, n_weight, k, sk);
        OnecatStatus st = check_kernel_launch("nvfp4_qpn2_splitk_part_sm86");
        if (st != ONECAT_OK) return st;
        const size_t total = static_cast<size_t>(m) * n_out;
        nvfp4_splitk_reduce_sm86_kernel<<<
            static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
            part, static_cast<const half*>(bias), d_global_scale,
            h_global_scale, static_cast<half*>(out_fp16), m, n_weight, sk,
            fuse_silu, static_cast<half*>(out_k16));
        return check_kernel_launch("nvfp4_splitk_reduce_sm86");
      }
    }

    auto dispatch_m = [&]<bool FS, bool K16, bool DP>() -> OnecatStatus {
      const auto* wc = static_cast<const uint2*>(w_codes);
      const auto* ws = static_cast<const uint8_t*>(w_scales);
      const auto* af = static_cast<const half*>(a_fp16);
      const auto* bp = static_cast<const half*>(bias);
      auto* of = static_cast<half*>(out_fp16);
      auto* ok = static_cast<half*>(out_k16);
      const dim3 grid(static_cast<unsigned>(n_tiles));
      if (m == 1) {
        nvfp4_qpn2_decode_sm86_kernel<1, FS, K16, DP><<<grid, 256, 0, cu_stream>>>(
            wc, ws, af, bp, d_global_scale, h_global_scale, of, ok, m, n_out, k, mb, push_world);
      } else if (m <= 8) {
        nvfp4_qpn2_tc8_w8_sm86_kernel<FS, K16, DP><<<grid, 256, 0, cu_stream>>>(
            wc, ws, af, bp, d_global_scale, h_global_scale, of, ok, m, n_out, k, mb, push_world);
      } else {
        const dim3 grid_tc(static_cast<unsigned>(n_tiles),
                           static_cast<unsigned>(ceil_div(m, 16)));
        nvfp4_qpn2_tc16_sm86_kernel<FS, K16, DP><<<grid_tc, 128, 0, cu_stream>>>(
            wc, ws, af, bp, d_global_scale, h_global_scale, of, ok, m, n_out, k, mb, push_world);
      }
      return check_kernel_launch("nvfp4_qpn2_decode_sm86");
    };

    if (fuse_silu) {
      if (has_k16) return dispatch_m.template operator()<true, true, false>();
      return dispatch_m.template operator()<true, false, false>();
    }
    if (has_dp) return dispatch_m.template operator()<false, false, true>();
    if (has_k16) return dispatch_m.template operator()<false, true, false>();
    return dispatch_m.template operator()<false, false, false>();
  }

  // Prefill path (M > 16): delegate to core dequant+cuBLASLt via onecat_gemm_nvfp4
  if (sess == nullptr) return ONECAT_ERR_INVALID_ARG;
  OnecatStream wrapped = stream;
  OnecatGemmNvfp4Desc gdesc{};
  gdesc.input = a_fp16;
  gdesc.weight_codes = w_codes;
  gdesc.weight_scales = w_scales;
  gdesc.global_scale = d_global_scale;
  gdesc.global_scale_host = h_global_scale;
  gdesc.bias = bias;
  gdesc.output = out_fp16;
  gdesc.workspace = workspace;
  gdesc.workspace_bytes = workspace_bytes;
  gdesc.m = m;
  gdesc.n = n_weight;
  gdesc.k = k;
  gdesc.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  gdesc.fuse_silu_mul = fuse_silu;
  OnecatStatus st = onecat_gemm_nvfp4(sess, &gdesc, wrapped);
  if (st != ONECAT_OK) return st;
  if (has_dp) {
    const size_t total = static_cast<size_t>(m) * (n_out >> 3);
    direct_push_copy_epilogue_kernel<<<
        static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
        static_cast<const half*>(out_fp16), m, n_out, mb, push_world);
    return check_kernel_launch("direct_push_copy_epilogue");
  }
  return ONECAT_OK;
}

}  // namespace

// ============================================================================
// Core Cross-TU Hook: onecat::sm70::nvfp4_detail::launch_nvfp4_direct_kernel
// ============================================================================

namespace onecat::sm70::nvfp4_detail {

OnecatStatus launch_nvfp4_direct_kernel(const OnecatGemmNvfp4Desc* desc,
                                        cudaStream_t stream) {
  if (desc == nullptr) return ONECAT_ERR_INVALID_ARG;
  const int32_t m = desc->m;
  const int32_t n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  const int32_t k = desc->k;
  if (m <= 0 || n_out <= 0 || k <= 0) return ONECAT_OK;

  if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 &&
      (n_out % 32) == 0 && (k % 16) == 0 &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u)) {
    DirectPushMailbox empty_mb{};
    return launch_qpn2_gemm_internal(
        nullptr, desc->input, desc->weight_codes, desc->weight_scales,
        static_cast<const float*>(desc->global_scale), desc->global_scale_host,
        desc->bias, desc->output, nullptr, desc->workspace,
        desc->workspace_bytes, m, desc->n, k, desc->fuse_silu_mul, empty_mb, 0,
        OnecatStream{nullptr}, stream);
  }

  // Fallback for RAW layout or unaligned input / non-multiple-of-32 N
  if (desc->layout == ONECAT_LAYOUT_NVFP4_RAW) {
    const dim3 grid(static_cast<unsigned>(ceil_div(n_out, 8)));
    nvfp4_raw_decode_sm86_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(desc->weight_codes),
        static_cast<const uint8_t*>(desc->weight_scales),
        static_cast<const half*>(desc->input),
        static_cast<const half*>(desc->bias),
        static_cast<const float*>(desc->global_scale), desc->global_scale_host,
        static_cast<half*>(desc->output), m, n_out, k, desc->fuse_silu_mul);
    return check_kernel_launch("nvfp4_raw_decode_sm86");
  }

  onecat::detail::set_last_error(
      "launch_nvfp4_direct_kernel(sm86): unsupported layout/shape");
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace onecat::sm70::nvfp4_detail

// ============================================================================
// SM86 Unified Dense Linear Ex Hook (called from fp8_gemm_sm86.cu)
// ============================================================================

namespace onecat::sm86::gemm_detail {

OnecatStatus launch_nvfp4_dense_ex_sm86(OnecatSession sess,
                                        const OnecatDenseLinearExDesc* desc,
                                        OnecatStream stream) {
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc == nullptr || desc->a_fp16 == nullptr || desc->w_codes == nullptr ||
      desc->w_scales == nullptr || desc->outputs == nullptr ||
      desc->w_n_list == nullptr || desc->out_n_list == nullptr ||
      desc->num_weights <= 0 || desc->num_outs <= 0) {
    onecat::detail::set_last_error("launch_nvfp4_dense_ex_sm86: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatStream wrapped = stream;
  DirectPushMailbox mb{};
  mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
  mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
  mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
  mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
  mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
  mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
  mb.push_gen = desc->push_gen;

  const float gs0 = (desc->global_scales != nullptr) ? desc->global_scales[0]
                                                     : 1.0f;

  // Single-weight -> multi-output Split-4
  if (desc->num_weights == 1 && desc->num_outs > 1 && !desc->fuse_silu_mul) {
    OnecatNvfp4Qpn2Split4Desc sp{};
    sp.a_fp16 = desc->a_fp16;
    sp.a_k16 = desc->a_k16;
    sp.w_codes = desc->w_codes[0];
    sp.w_scales = desc->w_scales[0];
    sp.global_scale = gs0;
    sp.out0 = (desc->num_outs > 0) ? desc->outputs[0] : nullptr;
    sp.out1 = (desc->num_outs > 1) ? desc->outputs[1] : nullptr;
    sp.out2 = (desc->num_outs > 2) ? desc->outputs[2] : nullptr;
    sp.out3 = (desc->num_outs > 3) ? desc->outputs[3] : nullptr;
    sp.w0 = (desc->num_outs > 0) ? desc->out_n_list[0] : 0;
    sp.w1 = (desc->num_outs > 1) ? desc->out_n_list[1] : 0;
    sp.w2 = (desc->num_outs > 2) ? desc->out_n_list[2] : 0;
    sp.w3 = (desc->num_outs > 3) ? desc->out_n_list[3] : 0;
    sp.workspace = desc->workspace;
    sp.workspace_bytes = desc->workspace_bytes;
    sp.m = desc->m;
    sp.k = desc->k;
    OnecatStatus st = onecat_nvfp4_gemm_qpn2_split4(sess, &sp, wrapped);
    if (st != ONECAT_OK) return st;
  } else {
    // 1..4 weights -> 1..4 outputs (or fused Gate+Up)
    for (int32_t i = 0; i < desc->num_weights; ++i) {
      const float gsi =
          (desc->global_scales != nullptr) ? desc->global_scales[i] : 1.0f;
      const int32_t nw = desc->w_n_list[i];
      void* out_i = desc->outputs[i];
      void* k16_i = (i == 0) ? desc->out_k16 : nullptr;
      const int32_t pw = (i == 0) ? desc->push_world_size : 0;
      OnecatStatus st = launch_qpn2_gemm_internal(
          sess, desc->a_fp16, desc->w_codes[i], desc->w_scales[i], nullptr, gsi,
          nullptr, out_i, k16_i, desc->workspace, desc->workspace_bytes,
          desc->m, nw, desc->k, desc->fuse_silu_mul, mb, pw, stream, cu_stream);
      if (st != ONECAT_OK) return st;
    }
  }

  // Optional FP16 BA tail projection
  if (desc->ba_fp16_weight != nullptr && desc->out_ba != nullptr &&
      desc->n_ba > 0) {
    OnecatGemmFp16Desc ba{};
    ba.a = desc->a_fp16;
    ba.b = desc->ba_fp16_weight;
    ba.c = desc->out_ba;
    ba.m = desc->m;
    ba.n = desc->n_ba;
    ba.k = desc->k;
    ba.alpha = 1.0f;
    ba.beta = 0.0f;
    ba.accumulate_fp32 = true;
    return onecat_gemm_fp16(sess, &ba, wrapped);
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm86::gemm_detail

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_ex(
    OnecatSession sess, const OnecatNvfp4Qpn2ExDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr ||
      desc->out_fp16 == nullptr || desc->m < 0 || desc->n <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error("onecat_nvfp4_gemm_qpn2_ex: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_qpn2_ex");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox empty_mb{};
  return launch_qpn2_gemm_internal(
      sess, desc->a_fp16, desc->w_codes, desc->w_scales, nullptr,
      desc->global_scale, nullptr, desc->out_fp16, desc->out_k16,
      desc->workspace, desc->workspace_bytes, desc->m, desc->n, desc->k,
      desc->fuse_silu_mul, empty_mb, 0, stream, cu_stream);
}

extern "C" OnecatStatus onecat_nvfp4_gemm_direct_push(
    OnecatSession sess, const OnecatNvfp4DirectPushDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr ||
      desc->out_fp16 == nullptr || desc->m < 0 || desc->n <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_direct_push: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_direct_push");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox mb{};
  mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
  mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
  mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
  mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
  mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
  mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
  mb.push_gen = desc->push_gen;
  return launch_qpn2_gemm_internal(
      sess, desc->a_fp16, desc->w_codes, desc->w_scales, nullptr,
      desc->global_scale, nullptr, desc->out_fp16, nullptr, desc->workspace,
      desc->workspace_bytes, desc->m, desc->n, desc->k, false, mb,
      desc->push_world_size, stream, cu_stream);
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qkvz_ba_m8(
    OnecatSession sess, const OnecatNvfp4QkvzBaDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->qkvz_codes == nullptr || desc->qkvz_scales == nullptr ||
      desc->out_qkvz == nullptr || desc->m < 0 || desc->n_qkvz <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error("onecat_nvfp4_gemm_qkvz_ba_m8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_qkvz_ba_m8");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox empty_mb{};
  OnecatStatus st = launch_qpn2_gemm_internal(
      sess, desc->a_fp16, desc->qkvz_codes, desc->qkvz_scales, nullptr,
      desc->qkvz_global_scale, nullptr, desc->out_qkvz, nullptr, nullptr, 0,
      desc->m, desc->n_qkvz, desc->k, false, empty_mb, 0, stream, cu_stream);
  if (st != ONECAT_OK) return st;
  if (desc->ba_fp16_weight != nullptr && desc->out_ba != nullptr &&
      desc->n_ba > 0) {
    OnecatGemmFp16Desc ba{};
    ba.a = desc->a_fp16;
    ba.b = desc->ba_fp16_weight;
    ba.c = desc->out_ba;
    ba.m = desc->m;
    ba.n = desc->n_ba;
    ba.k = desc->k;
    ba.alpha = 1.0f;
    ba.beta = 0.0f;
    ba.accumulate_fp32 = true;
    return onecat_gemm_fp16(sess, &ba, stream);
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_split4(
    OnecatSession sess, const OnecatNvfp4Qpn2Split4Desc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr || desc->m < 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error("onecat_nvfp4_gemm_qpn2_split4: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n_tot = desc->w0 + desc->w1 + desc->w2 + desc->w3;
  if (desc->m == 0 || n_tot <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_qpn2_split4");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t m = desc->m;
  if (m <= 16 && (n_tot % 32) == 0 && (desc->k % 16) == 0 &&
      ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 15u) == 0u)) {
    const dim3 grid(static_cast<unsigned>(n_tot >> 5));
    if (m == 1) {
      nvfp4_qpn2_split4_sm86_kernel<1><<<grid, 128, 0, cu_stream>>>(
          static_cast<const uint2*>(desc->w_codes),
          static_cast<const uint8_t*>(desc->w_scales),
          static_cast<const half*>(desc->a_fp16), desc->global_scale,
          static_cast<half*>(desc->out0), static_cast<half*>(desc->out1),
          static_cast<half*>(desc->out2), static_cast<half*>(desc->out3),
          desc->w0, desc->w1, desc->w2, desc->w3, m, desc->k);
    } else if (m <= 8) {
      nvfp4_qpn2_split4_tc8_w8_sm86_kernel<<<grid, 256, 0, cu_stream>>>(
          static_cast<const uint2*>(desc->w_codes), static_cast<const uint8_t*>(desc->w_scales),
          static_cast<const half*>(desc->a_fp16), desc->global_scale,
          static_cast<half*>(desc->out0), static_cast<half*>(desc->out1),
          static_cast<half*>(desc->out2), static_cast<half*>(desc->out3),
          desc->w0, desc->w1, desc->w2, desc->w3, m, desc->k);
    } else {
      nvfp4_qpn2_split4_sm86_kernel<16><<<grid, 128, 0, cu_stream>>>(
          static_cast<const uint2*>(desc->w_codes), static_cast<const uint8_t*>(desc->w_scales),
          static_cast<const half*>(desc->a_fp16), desc->global_scale,
          static_cast<half*>(desc->out0), static_cast<half*>(desc->out1),
          static_cast<half*>(desc->out2), static_cast<half*>(desc->out3),
          desc->w0, desc->w1, desc->w2, desc->w3, m, desc->k);
    }
    return check_kernel_launch("nvfp4_qpn2_split4_sm86");
  }

  // Prefill fallback: compute into workspace temp [m, n_tot], then split-copy
  const size_t out_bytes = static_cast<size_t>(m) * n_tot * sizeof(half);
  const size_t out_aligned = (out_bytes + 255u) & ~size_t(255u);
  if (desc->workspace == nullptr || desc->workspace_bytes <= out_aligned) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_split4: workspace too small for prefill");
    return ONECAT_ERR_INVALID_ARG;
  }
  auto* tmp_out = static_cast<half*>(desc->workspace);
  void* rem_ws = static_cast<uint8_t*>(desc->workspace) + out_aligned;
  size_t rem_bytes = desc->workspace_bytes - out_aligned;
  OnecatGemmNvfp4Desc gdesc{};
  gdesc.input = desc->a_fp16;
  gdesc.weight_codes = desc->w_codes;
  gdesc.weight_scales = desc->w_scales;
  gdesc.global_scale_host = desc->global_scale;
  gdesc.output = tmp_out;
  gdesc.workspace = rem_ws;
  gdesc.workspace_bytes = rem_bytes;
  gdesc.m = m;
  gdesc.n = n_tot;
  gdesc.k = desc->k;
  gdesc.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  OnecatStatus st = onecat_gemm_nvfp4(sess, &gdesc, stream);
  if (st != ONECAT_OK) return st;
  const size_t total = static_cast<size_t>(m) * n_tot;
  split4_copy_epilogue_kernel<<<static_cast<unsigned>((total + 255u) / 256u),
                                256, 0, cu_stream>>>(
      tmp_out, static_cast<half*>(desc->out0), static_cast<half*>(desc->out1),
      static_cast<half*>(desc->out2), static_cast<half*>(desc->out3), m,
      desc->w0, desc->w1, desc->w2, desc->w3);
  return check_kernel_launch("split4_copy_epilogue");
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_m1_argmax_remap(
    OnecatSession sess, const OnecatNvfp4ArgmaxRemapDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr ||
      desc->out_packed == nullptr || desc->workspace == nullptr ||
      desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_m1_argmax_remap: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const int32_t n_tiles = n >> 5;
  if ((n % 32) != 0 || (k % 64) != 0 ||
      ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 15u) != 0u) ||
      desc->workspace_bytes < static_cast<size_t>(n_tiles) * sizeof(uint2)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dg.err, "onecat_nvfp4_gemm_qpn2_m1_argmax_remap");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  nvfp4_qpn2_m1_argmax_remap_sm86_kernel<<<static_cast<unsigned>(n_tiles), 128,
                                           0, cu_stream>>>(
      static_cast<const uint2*>(desc->w_codes),
      static_cast<const uint8_t*>(desc->w_scales),
      static_cast<const half*>(desc->a_fp16), desc->vocab_map,
      static_cast<uint2*>(desc->workspace),
      static_cast<uint2*>(desc->out_packed), n_tiles, k, desc->global_scale);
  return check_kernel_launch("nvfp4_qpn2_m1_argmax_remap_sm86");
}

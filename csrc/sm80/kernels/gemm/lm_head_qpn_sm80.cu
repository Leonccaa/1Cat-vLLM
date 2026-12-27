// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 INT8-QPN8 & INT4-QPN4 Linear + Quantized
// LM-Head (Argmax / Hot-Argmax / Certify-FP16 / Top-K) & Bounded INT8 LM-Head.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_gemm.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

constexpr int kMaxTopKCert = 32;

struct PackConcatPod {
  const half *s0, *s1, *s2, *s3, *s4;
  int e0, e1, e2, e3, e4;
  int num_srcs;
};

static __device__ __forceinline__ const half* locate_src_row(
    const PackConcatPod& pod, int g_row, int k) {
  if (g_row < pod.e0) return pod.s0 + static_cast<size_t>(g_row) * k;
  if (g_row < pod.e1) return pod.s1 + static_cast<size_t>(g_row - pod.e0) * k;
  if (g_row < pod.e2) return pod.s2 + static_cast<size_t>(g_row - pod.e1) * k;
  if (g_row < pod.e3) return pod.s3 + static_cast<size_t>(g_row - pod.e2) * k;
  return pod.s4 + static_cast<size_t>(g_row - pod.e3) * k;
}

// ============================================================================
// 1. SM80 INT8-QPN8 Packer:
//    dst_codes     : [N/32, K/16, 32] of uint4 (16 int8 per lane = 512B/warp!)
//    dst_scales_f16: [K/128, N] of half (group size 128)
// ============================================================================

__global__ __launch_bounds__(128, 4) void int8_qpn8_quant_pack_sm80_kernel(
    PackConcatPod pod, uint4* __restrict__ dst_codes,
    half* __restrict__ dst_scales_f16, int n, int k) {
  __shared__ float s_wmax[4];
  __shared__ int8_t s_q[128];

  const int g_row = static_cast<int>(blockIdx.x);
  const int kb128 = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (g_row >= n) return;

  const half* row_ptr = locate_src_row(pod, g_row, k);
  const float v = __half2float(__ldg(row_ptr + kb128 * 128 + tid));
  float amax = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  }
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();

  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]),
                           fmaxf(s_wmax[2], s_wmax[3]));
  const float scale = gmax / 127.0f;
  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) {
    const float sc =
        isfinite(scale) ? fminf(fmaxf(scale, -65504.0f), 65504.0f) : 0.0f;
    dst_scales_f16[static_cast<size_t>(kb128) * n + g_row] = __float2half_rn(sc);
  }
  int qi = __float2int_rn(v * inv_s);
  qi = max(-127, min(127, qi));
  s_q[tid] = static_cast<int8_t>(qi);
  __syncthreads();

  // 8 sub-groups of 16 bytes each -> coalesced [N/32, K/16, 32] uint4 layout
  if (tid < 8) {
    const int tile = g_row >> 5;
    const int rlane = g_row & 31;
    const int g16 = kb128 * 8 + tid;
    const int groups16 = k >> 4;
    const uint4* src16 = reinterpret_cast<const uint4*>(s_q + tid * 16);
    dst_codes[(static_cast<size_t>(tile) * groups16 + g16) * 32u + rlane] =
        *src16;
  }
}

// ============================================================================
// 2. SM80 INT4-QPN4 Packer:
//    dst_codes     : [N/32, K/16, 32] of uint2 (16 nibbles +8 bias = 256B/warp)
//    dst_scales_f16: [K/64, N] of half (group size 64)
// ============================================================================

__global__ __launch_bounds__(64, 8) void int4_qpn4_quant_pack_sm80_kernel(
    const half* __restrict__ src, uint2* __restrict__ dst_codes,
    half* __restrict__ dst_scales_f16, int n, int k) {
  __shared__ float s_wmax[2];
  __shared__ uint8_t s_q[64];

  const int g_row = static_cast<int>(blockIdx.x);
  const int kb64 = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (g_row >= n) return;

  const float v = __half2float(
      __ldg(src + static_cast<size_t>(g_row) * k + kb64 * 64 + tid));
  float amax = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  }
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();

  const float gmax = fmaxf(s_wmax[0], s_wmax[1]);
  const float scale = gmax / 7.0f;
  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) {
    const float sc =
        isfinite(scale) ? fminf(fmaxf(scale, -65504.0f), 65504.0f) : 0.0f;
    dst_scales_f16[static_cast<size_t>(kb64) * n + g_row] = __float2half_rn(sc);
  }
  int qi = __float2int_rn(v * inv_s);
  qi = max(-7, min(7, qi));
  s_q[tid] = static_cast<uint8_t>(qi + 8);
  __syncthreads();

  // 4 sub-groups of 16 nibbles (uint2 = 8B each) -> [N/32, K/16, 32] uint2
  if (tid < 4) {
    const uint8_t* p = s_q + tid * 16;
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w0 |= (static_cast<uint32_t>(p[i]) & 0xFu) << (i * 4);
      w1 |= (static_cast<uint32_t>(p[i + 8]) & 0xFu) << (i * 4);
    }
    const int tile = g_row >> 5;
    const int rlane = g_row & 31;
    const int g16 = kb64 * 4 + tid;
    const int groups16 = k >> 4;
    dst_codes[(static_cast<size_t>(tile) * groups16 + g16) * 32u + rlane] =
        make_uint2(w0, w1);
  }
}

// ============================================================================
// 4. QPN8 / QPN4 Linear GEMM (Multi-output Split + Optional FP16 BA Tail)
// ============================================================================

struct MultiOutPod {
  half *o0, *o1, *o2, *o3, *o4;
  int e0, e1, e2, e3, e4;
  int w0, w1, w2, w3, w4;
  int num_outs;
};

#include "kernels/gemm/gemm_qpn_sm80.cuh"

static __device__ __forceinline__ float dot16_h2_u4(
    const half2 w[8], const uint4* __restrict__ ap) {
  const uint4 a01 = __ldg(ap), a23 = __ldg(ap + 1);
  half2 p0 = __hmul2(w[0], *reinterpret_cast<const half2*>(&a01.x));
  p0 = __hfma2(w[1], *reinterpret_cast<const half2*>(&a01.y), p0);
  p0 = __hfma2(w[2], *reinterpret_cast<const half2*>(&a01.z), p0);
  p0 = __hfma2(w[3], *reinterpret_cast<const half2*>(&a01.w), p0);
  half2 p1 = __hmul2(w[4], *reinterpret_cast<const half2*>(&a23.x));
  p1 = __hfma2(w[5], *reinterpret_cast<const half2*>(&a23.y), p1);
  p1 = __hfma2(w[6], *reinterpret_cast<const half2*>(&a23.z), p1);
  p1 = __hfma2(w[7], *reinterpret_cast<const half2*>(&a23.w), p1);
  const float2 f0 = __half22float2(p0), f1 = __half22float2(p1);
  return (f0.x + f0.y) + (f1.x + f1.y);
}

template <bool IS_INT4, int M_MAX>
__global__ __launch_bounds__(128, (M_MAX <= 4) ? 8 : 6) void gemm_qpn_sm80_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int m_actual,
    int m_off, int n, int k, float alpha) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][M_MAX][32];
  const int tile = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = tile * 32 + lane;
  const bool col_ok = (col < n);
  const int groups16 = k >> 4, g_shift = IS_INT4 ? 2 : 3, k_vec = k >> 3;
  const uint4* a_base =
      reinterpret_cast<const uint4*>(a + static_cast<size_t>(m_off) * k);
  float acc[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

  if (col_ok) {
    for (int g = warp; g < groups16; g += kWarps) {
      const half2 sc2 = __half2half2(
          __ldg(scales_f16 + static_cast<size_t>(g >> g_shift) * n + col));
      const size_t idx = (static_cast<size_t>(tile) * groups16 + g) * 32u + lane;
      half2 w[8];
      if constexpr (IS_INT4) {
        const uint2 q = __ldcs(static_cast<const uint2*>(codes) + idx);
        const uint32_t ws[2] = {q.x, q.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint32_t wd = ws[i];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            w[4 * i + j] = __hmul2(
                __floats2half2_rn(
                    static_cast<float>(static_cast<int>((wd >> (j * 8)) & 0xFu) - 8),
                    static_cast<float>(static_cast<int>((wd >> (j * 8 + 4)) & 0xFu) - 8)),
                sc2);
          }
        }
      } else {
        const uint4 q = __ldcs(static_cast<const uint4*>(codes) + idx);
        const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t wd = ws[i];
          w[2 * i] = __hmul2(
              __floats2half2_rn(static_cast<float>(static_cast<int8_t>(wd & 0xFFu)),
                                static_cast<float>(static_cast<int8_t>((wd >> 8) & 0xFFu))),
              sc2);
          w[2 * i + 1] = __hmul2(
              __floats2half2_rn(static_cast<float>(static_cast<int8_t>((wd >> 16) & 0xFFu)),
                                static_cast<float>(static_cast<int8_t>((wd >> 24) & 0xFFu))),
              sc2);
        }
      }
#pragma unroll
      for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi < m_actual) acc[mi] += dot16_h2_u4(w, a_base + static_cast<size_t>(mi) * k_vec + g * 2);
      }
    }
  }
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) s_acc[warp][mi][lane] = acc[mi];
  __syncthreads();
  if (col_ok) {
    for (int mi = warp; mi < m_actual; mi += kWarps) {
      const int row_out = m_off + mi;
      const half vh = __float2half(
          (s_acc[0][mi][lane] + s_acc[1][mi][lane] + s_acc[2][mi][lane] +
           s_acc[3][mi][lane]) *
          alpha);
      if (col < pod.e0) { if (pod.o0) pod.o0[static_cast<size_t>(row_out) * pod.w0 + col] = vh; }
      else if (col < pod.e1) { if (pod.o1) pod.o1[static_cast<size_t>(row_out) * pod.w1 + (col - pod.e0)] = vh; }
      else if (col < pod.e2) { if (pod.o2) pod.o2[static_cast<size_t>(row_out) * pod.w2 + (col - pod.e1)] = vh; }
      else if (col < pod.e3) { if (pod.o3) pod.o3[static_cast<size_t>(row_out) * pod.w3 + (col - pod.e2)] = vh; }
      else { if (pod.o4) pod.o4[static_cast<size_t>(row_out) * pod.w4 + (col - pod.e3)] = vh; }
    }
  }
}


template <bool IS_INT4, bool M_LE8>
__global__ __launch_bounds__(128, M_LE8 ? 10 : 8) void gemm_qpn_tc_n8_sm80_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int m_actual, int n,
    int k, float alpha) {
  __shared__ float s_red[4][32][M_LE8 ? 2 : 4];
  const int bn8 = static_cast<int>(blockIdx.x), tile = bn8 >> 2, cb = bn8 & 3;
  const int m0 = M_LE8 ? 0 : (static_cast<int>(blockIdx.y) * 16);
  const int m_rem = M_LE8 ? m_actual : min(16, m_actual - m0);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const int src_lane = cb * 8 + g_id;
  const int col_w = tile * 32 + src_lane;
  const bool col_w_ok = (col_w < n);
  const int groups16 = k >> 4, g_shift = IS_INT4 ? 2 : 3;

  const bool r0_ok = (g_id < m_rem), r1_ok = (!M_LE8) && ((g_id + 8) < m_rem);
  const half* a_r0 = a + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * k;
  const half* a_r1 = a + static_cast<size_t>(m0 + (r1_ok ? (g_id + 8) : 0)) * k;

  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  auto load_q8 = [&](int g) -> uint4 {
    if (!col_w_ok || g >= groups16) return make_uint4(0u, 0u, 0u, 0u);
    return __ldcs(static_cast<const uint4*>(codes) +
                  (static_cast<size_t>(tile) * groups16 + g) * 32u + src_lane);
  };
  auto load_q4 = [&](int g) -> uint2 {
    if (!col_w_ok || g >= groups16) return make_uint2(0u, 0u);
    return __ldcs(static_cast<const uint2*>(codes) +
                  (static_cast<size_t>(tile) * groups16 + g) * 32u + src_lane);
  };
  auto load_sc = [&](int g) -> half2 {
    const half sh_v = (col_w_ok && g < groups16)
                          ? __ldg(scales_f16 + static_cast<size_t>(g >> g_shift) * n + col_w)
                          : __float2half(0.0f);
    return __half2half2(sh_v);
  };

  uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(warp);
  uint2 q4_cur = IS_INT4 ? load_q4(warp) : make_uint2(0u, 0u);
  half2 sc_cur = load_sc(warp);

  for (int g = warp; g < groups16; g += 4) {
    const int g_nxt = g + 4;
    uint4 q8_nxt = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(g_nxt);
    uint2 q4_nxt = IS_INT4 ? load_q4(g_nxt) : make_uint2(0u, 0u);
    half2 sc_nxt = load_sc(g_nxt);

    const int k_off = g * 16;
    const uint32_t a0 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
    const uint32_t a2 = r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;
    const uint32_t a1 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id)) : 0u;
    const uint32_t a3 = r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + k_off + 2 * t_id + 8)) : 0u;

    half2 b0h, b1h;
    if constexpr (IS_INT4) {
      const uint32_t wl = q4_cur.x >> (t_id * 8), wh = q4_cur.y >> (t_id * 8);
      b0h = __hmul2(lm_decode_i4_byte_h2(wl), sc_cur);
      b1h = __hmul2(lm_decode_i4_byte_h2(wh), sc_cur);
    } else {
      const uint32_t wl = ((t_id < 2) ? q8_cur.x : q8_cur.y) >> ((t_id & 1) * 16);
      const uint32_t wh = ((t_id < 2) ? q8_cur.z : q8_cur.w) >> ((t_id & 1) * 16);
      b0h = __hmul2(lm_decode_i8_pair_h2(wl), sc_cur);
      b1h = __hmul2(lm_decode_i8_pair_h2(wh), sc_cur);
    }
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b0h);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b1h);
    if constexpr (M_LE8) {
      float t2 = 0.f, t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(c0, c1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    } else {
      onecat::sm80::mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
    q8_cur = q8_nxt; q4_cur = q4_nxt; sc_cur = sc_nxt;
  }

  s_red[warp][lane][0] = c0; s_red[warp][lane][1] = c1;
  if constexpr (!M_LE8) { s_red[warp][lane][2] = c2; s_red[warp][lane][3] = c3; }
  __syncthreads();
  if (warp != 0) return;

  const int col0 = bn8 * 8 + 2 * t_id;
  auto store_col = [&](int r_local, int col, float v) {
    if (col >= n) return;
    const half vh = __float2half(v * alpha);
    const int row_out = m0 + r_local;
    if (col < pod.e0) { if (pod.o0) pod.o0[static_cast<size_t>(row_out) * pod.w0 + col] = vh; }
    else if (col < pod.e1) { if (pod.o1) pod.o1[static_cast<size_t>(row_out) * pod.w1 + (col - pod.e0)] = vh; }
    else if (col < pod.e2) { if (pod.o2) pod.o2[static_cast<size_t>(row_out) * pod.w2 + (col - pod.e1)] = vh; }
    else if (col < pod.e3) { if (pod.o3) pod.o3[static_cast<size_t>(row_out) * pod.w3 + (col - pod.e2)] = vh; }
    else { if (pod.o4) pod.o4[static_cast<size_t>(row_out) * pod.w4 + (col - pod.e3)] = vh; }
  };
  if (r0_ok) {
    store_col(g_id, col0, s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0]);
    store_col(g_id, col0 + 1, s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1]);
  }
  if constexpr (!M_LE8) {
    if (r1_ok) {
      store_col(g_id + 8, col0, s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2]);
      store_col(g_id + 8, col0 + 1, s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3]);
    }
  }
}

__global__ __launch_bounds__(128, 4) void ba_fp16_tail_kernel(
    const half* __restrict__ a, const half* __restrict__ ba_w,
    half* __restrict__ b_out, half* __restrict__ a_out, int m, int ba_n,
    int k, float alpha) {
  const int row_out = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row_out >= ba_n) return;
  const int half_ba = ba_n >> 1;
  const half* w_row = ba_w + static_cast<size_t>(row_out) * k;
  for (int mi = 0; mi < m; ++mi) {
    const half* a_row = a + static_cast<size_t>(mi) * k;
    float acc = 0.0f;
    for (int i = lane; i < k; i += 32) {
      acc = fmaf(__half2float(__ldg(a_row + i)),
                 __half2float(__ldg(w_row + i)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      const half val = __float2half_rn(acc * alpha);
      if (a_out == nullptr) {
        if (b_out) b_out[static_cast<size_t>(mi) * ba_n + row_out] = val;
      } else if (row_out < half_ba) {
        if (b_out) b_out[static_cast<size_t>(mi) * half_ba + row_out] = val;
      } else {
        a_out[static_cast<size_t>(mi) * half_ba + (row_out - half_ba)] = val;
      }
    }
  }
}

// ============================================================================
// 5. Quantized LM-Head Argmax / Hot-Argmax / Certify-FP16 / Top-K (SM80)
//    Two-stage:
//      Stage 1: Persistent 240-CTA quantized scan -> per-CTA top-K candidates
//      Stage 2: 1 CTA per row reduces across CTAs, optionally certifies exact
//               FP16 scores against fp16_weight, and emits sorted top-K.
// ============================================================================

#include "kernels/gemm/lm_head_qpn_scan_sm80.cuh"

// Per-device reusable scratch for quantized LM-head stage 1 -> stage 2
struct LmHeadScratch {
  float* vals = nullptr;
  int32_t* ids = nullptr;
  size_t cap_elems = 0;
};
LmHeadScratch g_lm_scratch[8];

bool g_qpn_carveout_set[8] = {false};

void ensure_qpn_sm80_carveout(int dev) {
  if (dev < 0 || dev >= 8) dev = 0;
  if (g_qpn_carveout_set[dev]) return;
  g_qpn_carveout_set[dev] = true;
  // Select 100 KiB SMEM + 92 KiB L1 on A100 (192 KiB unified cache) so 14-24 KiB
  // TC QPN kernels run 4 CTAs/SM (432 CTAs in 1.0 FULL WAVE) with 92 KiB L1!
  constexpr int kCarveout = 55;
  (void)cudaFuncSetAttribute(gemm_qpn_tc_n32_mt_sm80_kernel<false, 1>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
  (void)cudaFuncSetAttribute(gemm_qpn_tc_n32_mt_sm80_kernel<true, 1>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
  (void)cudaFuncSetAttribute(gemm_qpn_tc_n32_mt_sm80_kernel<false, 2>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
  (void)cudaFuncSetAttribute(gemm_qpn_tc_n32_mt_sm80_kernel<true, 2>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
  (void)cudaFuncSetAttribute(lm_head_qpn_scan_tc8_sm80_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
  (void)cudaFuncSetAttribute(lm_head_qpn_scan_tc8_sm80_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
  (void)cudaFuncSetAttribute(lm_head_qpn_scan_m32n32_sm80_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
  (void)cudaFuncSetAttribute(lm_head_qpn_scan_m32n32_sm80_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, kCarveout);
}

OnecatStatus ensure_lm_scratch(int dev, size_t need_elems, float** out_v,
                               int32_t** out_i) {
  if (dev < 0 || dev >= 8) dev = 0;
  ensure_qpn_sm80_carveout(dev);
  auto& sc = g_lm_scratch[dev];
  if (sc.cap_elems < need_elems) {
    if (sc.vals) cudaFree(sc.vals);
    if (sc.ids) cudaFree(sc.ids);
    sc.vals = nullptr;
    sc.ids = nullptr;
    sc.cap_elems = 0;
    size_t alloc = std::max<size_t>(need_elems, 65536u);
    cudaError_t e1 = cudaMalloc(&sc.vals, alloc * sizeof(float));
    cudaError_t e2 = cudaMalloc(&sc.ids, alloc * sizeof(int32_t));
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      return onecat::detail::check_cuda(e1 != cudaSuccess ? e1 : e2,
                                        "ensure_lm_scratch");
    }
    sc.cap_elems = alloc;
  }
  *out_v = sc.vals;
  *out_i = sc.ids;
  return ONECAT_OK;
}

template <bool IS_INT4>
OnecatStatus dispatch_lm_head_qpn_sm80(const OnecatLmHeadQpnDesc* desc,
                                       bool hot_mode, bool certify_fp16,
                                       int32_t top_k, const char* tag,
                                       OnecatStream stream) {
  if (desc == nullptr || desc->input == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->out_vals == nullptr ||
      desc->out_ids == nullptr || desc->m < 0 || desc->n <= 0 ||
      (desc->n % 32) != 0 || desc->k <= 0 || (desc->k % 64) != 0 ||
      top_k < 1 || top_k > kMaxTopKCert) {
    onecat::detail::set_last_error(tag);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, tag);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int cand_k =
      std::min<int>(kMaxTopKCert, std::max<int>(top_k, certify_fp16 ? 16 : top_k));
  const size_t need =
      static_cast<size_t>(desc->m) * kLmCtas * static_cast<size_t>(cand_k);
  float* d_v = nullptr;
  int32_t* d_i = nullptr;
  OnecatStatus st = ensure_lm_scratch(dev, need, &d_v, &d_i);
  if (st != ONECAT_OK) return st;

  const int32_t valid_n =
      (!hot_mode && desc->unpadded_vocab_size > 0)
          ? std::max<int32_t>(0, std::min<int32_t>(desc->n, desc->unpadded_vocab_size - desc->vocab_offset))
          : desc->n;
  if (desc->m == 1) {
    const dim3 grid(static_cast<unsigned>(kLmCtas), 1u);
    lm_head_qpn_scan_sm80_kernel<IS_INT4><<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->input), desc->codes,
        static_cast<const half*>(desc->scales_f16), d_v, d_i, 1, desc->n,
        valid_n, desc->k, cand_k);
  } else if (desc->m <= 8) {
    lm_head_qpn_scan_tc8_sm80_kernel<IS_INT4><<<kLmCtas, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->input), desc->codes,
        static_cast<const half*>(desc->scales_f16), d_v, d_i, desc->m, 0,
        desc->n, valid_n, desc->k, cand_k);
  } else {
    for (int32_t m0 = 0; m0 < desc->m; m0 += 32) {
      const int32_t bm = std::min<int32_t>(32, desc->m - m0);
      if (bm <= 8) {
        lm_head_qpn_scan_tc8_sm80_kernel<IS_INT4>
            <<<kLmCtas, 256, 0, cu_stream>>>(
                static_cast<const half*>(desc->input), desc->codes,
                static_cast<const half*>(desc->scales_f16), d_v, d_i, bm, m0,
                desc->n, valid_n, desc->k, cand_k);
      } else {
        lm_head_qpn_scan_m32n32_sm80_kernel<IS_INT4>
            <<<kLmCtas, 128, 0, cu_stream>>>(
                static_cast<const half*>(desc->input), desc->codes,
                static_cast<const half*>(desc->scales_f16), d_v, d_i, bm, m0,
                desc->n, valid_n, desc->k, cand_k);
      }
    }
  }
  st = check_kernel_launch(tag);
  if (st != ONECAT_OK) return st;

  lm_head_reduce_certify_sm80_kernel<<<static_cast<unsigned>(desc->m), 512, 0,
                                       cu_stream>>>(
      static_cast<const half*>(desc->input),
      static_cast<const half*>(desc->fp16_weight),
      hot_mode ? desc->hot_ids : nullptr, d_v, d_i, desc->out_vals,
      desc->out_ids, desc->k, desc->vocab_offset, cand_k, top_k, certify_fp16);
  return check_kernel_launch(tag);
}

// ============================================================================
// 6. Gather Rows FP16 & Bounded INT8 LM-Head (Exact Certified Argmax)
// ============================================================================

__global__ __launch_bounds__(256, 4) void qpn_gather_rows_fp16_kernel(
    const half* __restrict__ src, const int32_t* __restrict__ row_ids,
    half* __restrict__ dst, int num_rows, int k) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= num_rows) return;
  const int32_t src_r = row_ids[r];
  const int vec_k = k >> 3;
  const uint4* sp =
      reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_r) * k);
  uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * k);
  for (int i = static_cast<int>(threadIdx.x); i < vec_k; i += 256) {
    dp[i] = sp[i];
  }
}

__global__ __launch_bounds__(128, 4) void quantize_fp16_int8_g128_bounded_kernel(
    const half* __restrict__ w_fp16, int8_t* __restrict__ w_i8,
    half* __restrict__ s_g128_fp16, float* __restrict__ e_row_l2, int n,
    int k) {
  __shared__ float s_wmax[4];
  __shared__ float s_err[4];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= n) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groups = k >> 7;
  const half* w_row = w_fp16 + static_cast<size_t>(row) * k;
  int8_t* q_row = w_i8 + static_cast<size_t>(row) * k;
  half* sc_row = s_g128_fp16 + static_cast<size_t>(row) * groups;

  float row_err_sq = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const float v = __half2float(__ldg(w_row + g * 128 + tid));
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]),
                             fmaxf(s_wmax[2], s_wmax[3]));
    const float sc = gmax / 127.0f;
    const half sc_h = __float2half_rn(
        isfinite(sc) ? fminf(fmaxf(sc, -65504.0f), 65504.0f) : 0.0f);
    const float sc_f = __half2float(sc_h);
    const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (tid == 0) sc_row[g] = sc_h;
    int qi = max(-127, min(127, __float2int_rn(v * inv_s)));
    q_row[g * 128 + tid] = static_cast<int8_t>(qi);
    const float diff = v - static_cast<float>(qi) * sc_f;
    row_err_sq = fmaf(diff, diff, row_err_sq);
    __syncthreads();
  }
  float wsum = warp_reduce_sum(row_err_sq);
  if (lane == 0) s_err[warp] = wsum;
  __syncthreads();
  if (tid == 0) {
    e_row_l2[row] = sqrtf(s_err[0] + s_err[1] + s_err[2] + s_err[3]);
  }
}

constexpr int kBoundedCtas = 328;

static __device__ __forceinline__ int32_t float_to_ordered(float f) {
  int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7fffffff);
}

static __device__ __forceinline__ float ordered_to_float(int32_t i) {
  return __int_as_float((i >= 0) ? i : (i ^ 0x7fffffff));
}

__global__ __launch_bounds__(128, 4) void bounded_quant_x_sm80_kernel(
    const half* __restrict__ x_fp16, int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc, float* __restrict__ x_l2,
    float* __restrict__ x_err_l2, int32_t* __restrict__ g_lb, int m, int k) {
  __shared__ float s_wmax[4];
  __shared__ float s_x2[4];
  __shared__ float s_e2[4];
  const int mi = static_cast<int>(blockIdx.x);
  if (mi >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groups = k >> 7;
  const half* x_row = x_fp16 + static_cast<size_t>(mi) * k;
  int8_t* q_row = x_i8 + static_cast<size_t>(mi) * k;
  float* sc_row = x_sc + static_cast<size_t>(mi) * groups;

  float x_sq = 0.0f;
  float e_sq = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const float v = __half2float(__ldg(x_row + g * 128 + tid));
    x_sq = fmaf(v, v, x_sq);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]),
                             fmaxf(s_wmax[2], s_wmax[3]));
    const float sc = gmax / 127.0f;
    const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) sc_row[g] = sc;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_s)));
    q_row[g * 128 + tid] = static_cast<int8_t>(qi);
    const float diff = v - static_cast<float>(qi) * sc;
    e_sq = fmaf(diff, diff, e_sq);
    __syncthreads();
  }
  const float wx = warp_reduce_sum(x_sq);
  const float we = warp_reduce_sum(e_sq);
  if (lane == 0) {
    s_x2[warp] = wx;
    s_e2[warp] = we;
  }
  __syncthreads();
  if (tid == 0) {
    x_l2[mi] = sqrtf(s_x2[0] + s_x2[1] + s_x2[2] + s_x2[3]);
    x_err_l2[mi] = sqrtf(s_e2[0] + s_e2[1] + s_e2[2] + s_e2[3]);
    g_lb[mi] = float_to_ordered(-1e30f);
  }
}

static __device__ __forceinline__ float exact_fp16_row_dot_warp(
    const half* __restrict__ x_row, const half* __restrict__ w_row, int k,
    int lane) {
  const int k_vec = k >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x_row);
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);
  float acc = 0.0f;
  for (int i = lane; i < k_vec; i += 32) {
    const uint4 a = __ldg(xv + i);
    const uint4 b = __ldcs(wv + i);
    const half2* ah = reinterpret_cast<const half2*>(&a);
    const half2* bh = reinterpret_cast<const half2*>(&b);
    float2 p0 = __half22float2(__hmul2(ah[0], bh[0]));
    float2 p1 = __half22float2(__hmul2(ah[1], bh[1]));
    float2 p2 = __half22float2(__hmul2(ah[2], bh[2]));
    float2 p3 = __half22float2(__hmul2(ah[3], bh[3]));
    acc += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
  }
  return warp_reduce_sum(acc);
}

template <int M_CHUNK>
__global__ __launch_bounds__(128, 6) void bounded_int8_scan_cert_sm80_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const int8_t* __restrict__ w_i8, const half* __restrict__ s_g128_fp16,
    const float* __restrict__ e_row_l2, const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc, const float* __restrict__ x_l2,
    const float* __restrict__ x_err_l2, int32_t* __restrict__ g_lb,
    uint2* __restrict__ cta_best, int m_actual, int m_off, int m_total,
    int n_local, int k, int vocab_offset, int num_ctas) {
  __shared__ float s_xl2[M_CHUNK], s_xel2[M_CHUNK];
  __shared__ float s_bv[4][M_CHUNK], s_lb[4][M_CHUNK];
  __shared__ int32_t s_bi[4][M_CHUNK];
  const int cta = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, groups = k >> 7, k_i4 = k >> 4;
  const int g_sub_lane = lane >> 3;

  if (tid < M_CHUNK) {
    const bool ok = (tid < m_actual);
    s_xl2[tid] = ok ? x_l2[m_off + tid] : 0.0f;
    s_xel2[tid] = ok ? x_err_l2[m_off + tid] : 0.0f;
  }
  if (lane < M_CHUNK) {
    s_bv[warp][lane] = -1e30f;
    s_lb[warp][lane] = -1e30f;
    s_bi[warp][lane] = 0x7fffffff;
  }
  __syncthreads();

  const int row_step = num_ctas * 4;
  for (int row = cta * 4 + warp; row < n_local; row += row_step) {
    const int4* w_i4 =
        reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(row) * k);
    const half* sw_row = s_g128_fp16 + static_cast<size_t>(row) * groups;
    float approx[M_CHUNK];
#pragma unroll
    for (int mi = 0; mi < M_CHUNK; ++mi) approx[mi] = 0.0f;
    float wq_sq = 0.0f;

    int4 w4_cur = __ldcs(w_i4 + lane);
    half sw_cur = __ldg(sw_row + g_sub_lane);
    for (int base = 0; base < k_i4; base += 32) {
      const int idx = base + lane, g = (base >> 3) + g_sub_lane;
      const int base_nxt = base + 32;
      int4 w4_nxt = make_int4(0, 0, 0, 0);
      half sw_nxt = __float2half(0.0f);
      if (base_nxt < k_i4) {
        w4_nxt = __ldcs(w_i4 + base_nxt + lane);
        sw_nxt = __ldg(sw_row + (base_nxt >> 3) + g_sub_lane);
      }
      const float sw = __half2float(sw_cur);
      int w2 = __dp4a(w4_cur.x, w4_cur.x, 0);
      w2 = __dp4a(w4_cur.y, w4_cur.y, w2);
      w2 = __dp4a(w4_cur.z, w4_cur.z, w2);
      w2 = __dp4a(w4_cur.w, w4_cur.w, w2);
      wq_sq = fmaf(sw * sw, static_cast<float>(w2), wq_sq);
#pragma unroll
      for (int mi = 0; mi < M_CHUNK; ++mi) {
        if (mi < m_actual) {
          const int4* x_i4 = reinterpret_cast<const int4*>(
              x_i8 + static_cast<size_t>(m_off + mi) * k);
          const int4 x4 = __ldg(x_i4 + idx);
          int d = __dp4a(w4_cur.x, x4.x, 0);
          d = __dp4a(w4_cur.y, x4.y, d);
          d = __dp4a(w4_cur.z, x4.z, d);
          d = __dp4a(w4_cur.w, x4.w, d);
          const float sx =
              __ldg(x_sc + static_cast<size_t>(m_off + mi) * groups + g);
          approx[mi] = fmaf(sw * sx, static_cast<float>(d), approx[mi]);
        }
      }
      w4_cur = w4_nxt;
      sw_cur = sw_nxt;
    }

    const float wq_l2 = sqrtf(fmaxf(0.0f, warp_reduce_sum(wq_sq)));
    const float erow = __ldg(e_row_l2 + row);
#pragma unroll
    for (int mi = 0; mi < M_CHUNK; ++mi) {
      if (mi < m_actual) {
        const float ap = warp_reduce_sum(approx[mi]);
        int need = 0;
        if (lane == 0) {
          const float bound = s_xl2[mi] * erow + s_xel2[mi] * wq_l2 +
                              1e-3f * (fabsf(ap) + 1.0f);
          const float ub = ap + bound;
          if (ub >= s_lb[warp][mi]) {
            s_lb[warp][mi] = ordered_to_float(atomicAdd(&g_lb[m_off + mi], 0));
            need = (ub >= s_lb[warp][mi]) ? 1 : 0;
          }
        }
        if (__shfl_sync(0xffffffffu, need, 0)) {
          const float exact = exact_fp16_row_dot_warp(
              x_fp16 + static_cast<size_t>(m_off + mi) * k,
              w_fp16 + static_cast<size_t>(row) * k, k, lane);
          if (lane == 0) {
            if (exact > s_bv[warp][mi] ||
                (exact == s_bv[warp][mi] && row < s_bi[warp][mi])) {
              s_bv[warp][mi] = exact;
              s_bi[warp][mi] = row;
            }
            if (exact > s_lb[warp][mi]) s_lb[warp][mi] = exact;
            atomicMax(&g_lb[m_off + mi], float_to_ordered(exact));
          }
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0 && lane < m_actual) {
    float fbv = s_bv[0][lane];
    int32_t fbi = s_bi[0][lane];
    for (int w = 1; w < 4; ++w) {
      if (s_bv[w][lane] > fbv ||
          (s_bv[w][lane] == fbv && s_bi[w][lane] < fbi)) {
        fbv = s_bv[w][lane];
        fbi = s_bi[w][lane];
      }
    }
    cta_best[static_cast<size_t>(cta) * m_total + (m_off + lane)] = make_uint2(
        __float_as_uint(fbv),
        (fbi < n_local) ? static_cast<uint32_t>(vocab_offset + fbi)
                        : 0x7fffffffu);
  }
}

__global__ __launch_bounds__(256, 2) void bounded_int8_reduce_sm80_kernel(
    const uint2* __restrict__ cta_best, uint2* __restrict__ out_packed,
    int m_total, int num_ctas) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const int mi = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float bv = -1e30f;
  uint32_t bi = 0x7fffffffu;
  for (int c = tid; c < num_ctas; c += 256) {
    const uint2 p = cta_best[static_cast<size_t>(c) * m_total + mi];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y < bi)) {
      bv = v;
      bi = p.y;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fbv = s_v[0];
    uint32_t fbi = s_i[0];
    for (int w = 1; w < 8; ++w) {
      if (s_v[w] > fbv || (s_v[w] == fbv && s_i[w] < fbi)) {
        fbv = s_v[w];
        fbi = s_i[w];
      }
    }
    out_packed[mi] = make_uint2(__float_as_uint(fbv), fbi);
  }
}

__global__ __launch_bounds__(256, 2) void bounded_lm_head_exact_argmax_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    uint2* __restrict__ out_packed, int m, int n_local, int k,
    int vocab_offset) {
  __shared__ float s_bv[8];
  __shared__ int32_t s_bi[8];
  const int mi = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const half* x_row = x_fp16 + static_cast<size_t>(mi) * k;

  float best_v = -1e30f;
  int32_t best_r = 0;
  for (int row = warp; row < n_local; row += 8) {
    const float val = exact_fp16_row_dot_warp(
        x_row, w_fp16 + static_cast<size_t>(row) * k, k, lane);
    if (lane == 0 && (val > best_v || (val == best_v && row < best_r))) {
      best_v = val;
      best_r = row;
    }
  }
  if (lane == 0) {
    s_bv[warp] = best_v;
    s_bi[warp] = best_r;
  }
  __syncthreads();
  if (tid == 0) {
    float fbv = s_bv[0];
    int32_t fbi = s_bi[0];
    for (int w = 1; w < 8; ++w) {
      if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) {
        fbv = s_bv[w];
        fbi = s_bi[w];
      }
    }
    out_packed[mi] = make_uint2(__float_as_uint(fbv),
                                static_cast<uint32_t>(vocab_offset + fbi));
  }
}

__global__ void bounded_lm_head_phase2_merge_kernel(
    const uint2* __restrict__ gather_packed, uint2* __restrict__ out_packed,
    int tp_size, int m) {
  const int mi = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (mi >= m) return;
  float bv = -1e30f;
  uint32_t bi = 0x7fffffffu;
  for (int r = 0; r < tp_size; ++r) {
    const uint2 p = gather_packed[static_cast<size_t>(r) * m + mi];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y < bi)) {
      bv = v;
      bi = p.y;
    }
  }
  out_packed[mi] = make_uint2(__float_as_uint(bv), bi);
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

// Per-device static 512 KB Split-K partial buffer for small-N QPN TC GEMM
// (pre-allocated at quant_pack time so CUDA graph capture sees zero cudaMalloc!).
float* g_qpn_splitk_buf[8] = {nullptr};

float* ensure_qpn_splitk_buf(int dev) {
  if (dev < 0 || dev >= 8) dev = 0;
  ensure_qpn_sm80_carveout(dev);
  if (g_qpn_splitk_buf[dev] == nullptr) {
    float* ptr = nullptr;
    if (cudaMalloc(&ptr, static_cast<size_t>(kQpnSplitK) * 8u * 4096u * sizeof(float)) == cudaSuccess) {
      g_qpn_splitk_buf[dev] = ptr;
    }
  }
  return g_qpn_splitk_buf[dev];
}

extern "C" OnecatStatus onecat_int8_qpn8_quant_pack_fp16(
    const void* const* srcs, const int32_t* n_list, int32_t num_srcs,
    void* dst_codes, void* dst_scales_f16, int32_t k, OnecatStream stream) {
  if (srcs == nullptr || n_list == nullptr || dst_codes == nullptr ||
      dst_scales_f16 == nullptr || num_srcs <= 0 || num_srcs > 5 || k <= 0 ||
      (k % 128) != 0) {
    onecat::detail::set_last_error("onecat_int8_qpn8_quant_pack_fp16: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  PackConcatPod pod{};
  pod.num_srcs = num_srcs;
  int32_t total_n = 0;
  for (int i = 0; i < num_srcs; ++i) {
    if (srcs[i] == nullptr || n_list[i] <= 0) return ONECAT_ERR_INVALID_ARG;
    total_n += n_list[i];
    if (i == 0) { pod.s0 = static_cast<const half*>(srcs[i]); pod.e0 = total_n; }
    else if (i == 1) { pod.s1 = static_cast<const half*>(srcs[i]); pod.e1 = total_n; }
    else if (i == 2) { pod.s2 = static_cast<const half*>(srcs[i]); pod.e2 = total_n; }
    else if (i == 3) { pod.s3 = static_cast<const half*>(srcs[i]); pod.e3 = total_n; }
    else { pod.s4 = static_cast<const half*>(srcs[i]); pod.e4 = total_n; }
  }
  if ((total_n % 32) != 0) return ONECAT_ERR_INVALID_ARG;
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "int8_qpn8_quant_pack_fp16");
  }
  (void)ensure_qpn_splitk_buf(dev);
  const dim3 grid(static_cast<unsigned>(total_n),
                  static_cast<unsigned>(k >> 7));
  int8_qpn8_quant_pack_sm80_kernel<<<grid, 128, 0,
                                     onecat::detail::unwrap_stream(stream)>>>(
      pod, static_cast<uint4*>(dst_codes), static_cast<half*>(dst_scales_f16),
      total_n, k);
  return check_kernel_launch("int8_qpn8_quant_pack_sm80");
}

extern "C" OnecatStatus onecat_int4_qpn4_quant_pack_fp16(
    const void* src_fp16, void* dst_codes, void* dst_scales_f16, int32_t n,
    int32_t k, OnecatStream stream) {
  if (src_fp16 == nullptr || dst_codes == nullptr || dst_scales_f16 == nullptr ||
      n <= 0 || (n % 32) != 0 || k <= 0 || (k % 64) != 0) {
    onecat::detail::set_last_error("onecat_int4_qpn4_quant_pack_fp16: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "int4_qpn4_quant_pack_fp16");
  }
  ensure_qpn_sm80_carveout(onecat::detail::unwrap_stream_device(stream));
  const dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(k >> 6));
  int4_qpn4_quant_pack_sm80_kernel<<<grid, 64, 0,
                                     onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(src_fp16), static_cast<uint2*>(dst_codes),
      static_cast<half*>(dst_scales_f16), n, k);
  return check_kernel_launch("int4_qpn4_quant_pack_sm80");
}

static OnecatStatus dispatch_gemm_qpn(const OnecatGemmInt8Qpn8Desc* desc,
                                      bool is_int4, OnecatStream stream) {
  if (desc == nullptr || desc->a == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->outputs == nullptr ||
      desc->n_list == nullptr || desc->num_outs <= 0 || desc->num_outs > 5 ||
      desc->m < 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_gemm_qpn_sm80: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  MultiOutPod pod{};
  pod.num_outs = desc->num_outs;
  int32_t total_n = 0;
  for (int i = 0; i < desc->num_outs; ++i) {
    total_n += desc->n_list[i];
    if (i == 0) { pod.o0 = static_cast<half*>(desc->outputs[i]); pod.e0 = total_n; pod.w0 = desc->n_list[i]; }
    else if (i == 1) { pod.o1 = static_cast<half*>(desc->outputs[i]); pod.e1 = total_n; pod.w1 = desc->n_list[i]; }
    else if (i == 2) { pod.o2 = static_cast<half*>(desc->outputs[i]); pod.e2 = total_n; pod.w2 = desc->n_list[i]; }
    else if (i == 3) { pod.o3 = static_cast<half*>(desc->outputs[i]); pod.e3 = total_n; pod.w3 = desc->n_list[i]; }
    else { pod.o4 = static_cast<half*>(desc->outputs[i]); pod.e4 = total_n; pod.w4 = desc->n_list[i]; }
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_gemm_qpn_sm80");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->m == 1 && (desc->k % 128) == 0) {
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 32)));
    if (is_int4) {
      gemm_qpn_m1_sm80_kernel<true><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, total_n, desc->k,
          desc->alpha);
    } else {
      gemm_qpn_m1_sm80_kernel<false><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, total_n, desc->k,
          desc->alpha);
    }
  } else if (desc->m >= 2 && desc->m <= 8 && (desc->k % 128) == 0 &&
             total_n <= 4096 && desc->k >= 2048 &&
             ensure_qpn_splitk_buf(dev) != nullptr) {
    // Split-K=4 512B-contiguous TC (e.g. O_proj N=2048, K=4096 -> 64x4 = 256
    // CTAs across all 108 A100 SMs at full ~1,200+ GB/s DRAM burst!).
    float* d_part = ensure_qpn_splitk_buf(dev);
    const dim3 g1(static_cast<unsigned>(ceil_div(total_n, 32)),
                  static_cast<unsigned>(kQpnSplitK));
    if (is_int4) {
      gemm_qpn_tc_n32_m8_splitk_sm80_kernel<true><<<g1, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), d_part, desc->m, total_n,
          desc->k);
    } else {
      gemm_qpn_tc_n32_m8_splitk_sm80_kernel<false><<<g1, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), d_part, desc->m, total_n,
          desc->k);
    }
    OnecatStatus st_sk = check_kernel_launch("gemm_qpn_tc_n32_m8_splitk");
    if (st_sk != ONECAT_OK) return st_sk;
    gemm_qpn_splitk_reduce_m8_sm80_kernel<<<
        static_cast<unsigned>(ceil_div(total_n, 32)), 256, 0, cu_stream>>>(
        d_part, pod, desc->m, total_n, desc->alpha);
  } else if (desc->m >= 2 && desc->m <= 8 && (desc->k % 128) == 0) {
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 32)), 1u);
    if (is_int4) {
      gemm_qpn_tc_n32_m8_sm80_kernel<true><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    } else {
      gemm_qpn_tc_n32_m8_sm80_kernel<false><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    }
  } else if (desc->m > 8 &&
             (desc->m <= 16 || (desc->m <= 32 && total_n <= 4096)) &&
             (desc->k % 128) == 0) {
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 32)),
                    static_cast<unsigned>(ceil_div(desc->m, 16)));
    if (is_int4) {
      gemm_qpn_tc_n32_mt_sm80_kernel<true, 1><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    } else {
      gemm_qpn_tc_n32_mt_sm80_kernel<false, 1><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    }
  } else if (desc->m > 16 && (desc->k % 128) == 0) {
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 32)),
                    static_cast<unsigned>(ceil_div(desc->m, 32)));
    if (is_int4) {
      gemm_qpn_tc_n32_mt_sm80_kernel<true, 2><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    } else {
      gemm_qpn_tc_n32_mt_sm80_kernel<false, 2><<<grid, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    }
  } else if (desc->m == 1) {
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 32)));
    if (is_int4) {
      gemm_qpn_sm80_kernel<true, 1><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, 1, 0, total_n,
          desc->k, desc->alpha);
    } else {
      gemm_qpn_sm80_kernel<false, 1><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, 1, 0, total_n,
          desc->k, desc->alpha);
    }
  } else if (desc->m <= 8) {
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 8)));
    if (is_int4) {
      gemm_qpn_tc_n8_sm80_kernel<true, true><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    } else {
      gemm_qpn_tc_n8_sm80_kernel<false, true><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 8)),
                    static_cast<unsigned>(ceil_div(desc->m, 16)));
    if (is_int4) {
      gemm_qpn_tc_n8_sm80_kernel<true, false><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    } else {
      gemm_qpn_tc_n8_sm80_kernel<false, false><<<grid, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
          desc->k, desc->alpha);
    }
  }
  OnecatStatus st = check_kernel_launch("gemm_qpn_sm80");
  if (st != ONECAT_OK) return st;
  if (desc->ba_weight != nullptr && desc->ba_n > 0) {
    if ((desc->k % 8) == 0) {
      const dim3 bg(static_cast<unsigned>(desc->ba_n),
                    static_cast<unsigned>(ceil_div(desc->m, 8)));
      ba_fp16_tail_m8_sm80_kernel<<<bg, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a),
          static_cast<const half*>(desc->ba_weight),
          static_cast<half*>(desc->b_out), static_cast<half*>(desc->a_out),
          desc->m, desc->ba_n, desc->k, desc->alpha);
    } else {
      const dim3 bg(static_cast<unsigned>(ceil_div(desc->ba_n, 4)));
      ba_fp16_tail_kernel<<<bg, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a),
          static_cast<const half*>(desc->ba_weight),
          static_cast<half*>(desc->b_out), static_cast<half*>(desc->a_out),
          desc->m, desc->ba_n, desc->k, desc->alpha);
    }
    return check_kernel_launch("ba_fp16_tail");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_gemm_int8_qpn8_sm70(
    const OnecatGemmInt8Qpn8Desc* desc, OnecatStream stream) {
  return dispatch_gemm_qpn(desc, false, stream);
}

extern "C" OnecatStatus onecat_gemm_int4_qpn4_sm70(
    const OnecatGemmInt8Qpn8Desc* desc, OnecatStream stream) {
  return dispatch_gemm_qpn(desc, true, stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<false>(desc, false, false, 1,
                                          "lm_head_int8_qpn8_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<false>(
      desc, true, false, 1, "lm_head_int8_qpn8_hot_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<false>(
      desc, false, true, 1, "lm_head_int8_qpn8_certify_fp16", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<false>(
      desc, false, desc && desc->fp16_weight != nullptr, top_k,
      "lm_head_int8_qpn8_topk", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<true>(desc, false, false, 1,
                                         "lm_head_int4_qpn4_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<true>(
      desc, true, false, 1, "lm_head_int4_qpn4_hot_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<true>(
      desc, false, true, 1, "lm_head_int4_qpn4_certify_fp16", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm80<true>(
      desc, false, desc && desc->fp16_weight != nullptr, top_k,
      "lm_head_int4_qpn4_topk", stream);
}

extern "C" OnecatStatus onecat_qpn_gather_rows_fp16(
    const void* src, const int32_t* row_ids, void* dst, int32_t num_rows,
    int32_t k, OnecatStream stream) {
  if (src == nullptr || row_ids == nullptr || dst == nullptr || num_rows < 0 ||
      k <= 0 || (k & 7) != 0) {
    onecat::detail::set_last_error("onecat_qpn_gather_rows_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_qpn_gather_rows_fp16");
  }
  qpn_gather_rows_fp16_kernel<<<static_cast<unsigned>(num_rows), 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(src), row_ids, static_cast<half*>(dst), num_rows,
      k);
  return check_kernel_launch("qpn_gather_rows_fp16");
}

extern "C" OnecatStatus onecat_quantize_fp16_to_int8_g128_bounded(
    const void* w_fp16, void* w_i8, void* s_g128_fp16, float* e_row_l2,
    int32_t n, int32_t k, OnecatStream stream) {
  if (w_fp16 == nullptr || w_i8 == nullptr || s_g128_fp16 == nullptr ||
      e_row_l2 == nullptr || n <= 0 || k <= 0 || (k % 128) != 0) {
    onecat::detail::set_last_error(
        "onecat_quantize_fp16_to_int8_g128_bounded: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "quantize_int8_g128_bounded");
  }
  quantize_fp16_int8_g128_bounded_kernel<<<
      static_cast<unsigned>(n), 128, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(w_fp16), static_cast<int8_t*>(w_i8),
      static_cast<half*>(s_g128_fp16), e_row_l2, n, k);
  return check_kernel_launch("quantize_fp16_int8_g128_bounded");
}

extern "C" OnecatStatus onecat_bounded_int8_lm_head_phase1(
    const OnecatBoundedLmHeadDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->x_fp16 == nullptr || desc->w_fp16 == nullptr ||
      desc->out_packed == nullptr || desc->m <= 0 || desc->n_local <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error("bounded_int8_lm_head_phase1: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "bounded_int8_lm_head_phase1");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  const int32_t eff_n_local =
      (desc->unpadded_vocab_size > 0)
          ? std::max<int32_t>(0, std::min<int32_t>(desc->n_local, desc->unpadded_vocab_size - desc->vocab_offset))
          : desc->n_local;
  const int32_t groups = k >> 7;
  const size_t x_i8_bytes = onecat::sm70::align_up_size(static_cast<size_t>(m) * k, 256u);
  const size_t x_sc_bytes =
      onecat::sm70::align_up_size(static_cast<size_t>(m) * groups * sizeof(float), 256u);
  const size_t vec_bytes =
      onecat::sm70::align_up_size(static_cast<size_t>(m) * sizeof(float), 256u);
  const size_t fixed_bytes = x_i8_bytes + x_sc_bytes + 3u * vec_bytes;
  int num_ctas = 492;
  const size_t cta_bytes_492 = onecat::sm70::align_up_size(
      static_cast<size_t>(492) * m * sizeof(uint2), 256u);
  const size_t cta_bytes_min = onecat::sm70::align_up_size(
      static_cast<size_t>(kBoundedCtas) * m * sizeof(uint2), 256u);
  if (desc->workspace_bytes < fixed_bytes + cta_bytes_492) num_ctas = kBoundedCtas;
  const size_t need_bytes = fixed_bytes + cta_bytes_min;

  if (desc->w_i8 != nullptr && desc->s_g128_fp16 != nullptr &&
      desc->e_row_l2 != nullptr && desc->workspace != nullptr &&
      desc->workspace_bytes >= need_bytes && (k % 512) == 0) {
    auto* base = static_cast<uint8_t*>(desc->workspace);
    auto* x_i8 = reinterpret_cast<int8_t*>(base);
    auto* x_sc = reinterpret_cast<float*>(base + x_i8_bytes);
    auto* x_l2 = reinterpret_cast<float*>(base + x_i8_bytes + x_sc_bytes);
    auto* x_err_l2 =
        reinterpret_cast<float*>(base + x_i8_bytes + x_sc_bytes + vec_bytes);
    auto* g_lb = reinterpret_cast<int32_t*>(base + x_i8_bytes + x_sc_bytes +
                                            2u * vec_bytes);
    auto* cta_best = reinterpret_cast<uint2*>(base + x_i8_bytes + x_sc_bytes +
                                              3u * vec_bytes);

    bounded_quant_x_sm80_kernel<<<static_cast<unsigned>(m), 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x_fp16), x_i8, x_sc, x_l2, x_err_l2,
        g_lb, m, k);
    OnecatStatus st = check_kernel_launch("bounded_quant_x_sm80");
    if (st != ONECAT_OK) return st;

    for (int32_t m0 = 0; m0 < m; m0 += 8) {
      const int32_t bm = std::min(8, m - m0);
      auto launch_scan = [&](auto tag) {
        constexpr int MC = decltype(tag)::value;
        bounded_int8_scan_cert_sm80_kernel<MC><<<num_ctas, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->x_fp16),
            static_cast<const half*>(desc->w_fp16),
            static_cast<const int8_t*>(desc->w_i8),
            static_cast<const half*>(desc->s_g128_fp16), desc->e_row_l2, x_i8,
            x_sc, x_l2, x_err_l2, g_lb, cta_best, bm, m0, m, eff_n_local, k,
            desc->vocab_offset, num_ctas);
      };
      if (bm == 1) launch_scan(std::integral_constant<int, 1>{});
      else if (bm <= 4) launch_scan(std::integral_constant<int, 4>{});
      else launch_scan(std::integral_constant<int, 8>{});
      st = check_kernel_launch("bounded_int8_scan_cert_sm80");
      if (st != ONECAT_OK) return st;
    }

    bounded_int8_reduce_sm80_kernel<<<static_cast<unsigned>(m), 256, 0,
                                      cu_stream>>>(
        cta_best, static_cast<uint2*>(desc->out_packed), m, num_ctas);
    return check_kernel_launch("bounded_int8_reduce_sm80");
  }

  bounded_lm_head_exact_argmax_kernel<<<static_cast<unsigned>(m), 256, 0,
                                        cu_stream>>>(
      static_cast<const half*>(desc->x_fp16),
      static_cast<const half*>(desc->w_fp16),
      static_cast<uint2*>(desc->out_packed), m, eff_n_local, k,
      desc->vocab_offset);
  return check_kernel_launch("bounded_lm_head_exact_argmax");
}

extern "C" OnecatStatus onecat_bounded_int8_lm_head_phase2(
    const OnecatBoundedLmHeadDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->gather_packed == nullptr ||
      desc->out_packed == nullptr || desc->tp_size <= 0 || desc->m <= 0) {
    onecat::detail::set_last_error("bounded_int8_lm_head_phase2: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "bounded_int8_lm_head_phase2");
  }
  bounded_lm_head_phase2_merge_kernel<<<
      static_cast<unsigned>(ceil_div(desc->m, 64)), 64, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint2*>(desc->gather_packed),
      static_cast<uint2*>(desc->out_packed), desc->tp_size, desc->m);
  return check_kernel_launch("bounded_lm_head_phase2_merge");
}

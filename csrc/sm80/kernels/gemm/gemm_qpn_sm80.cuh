// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 High-Bandwidth QPN8/QPN4 Linear (M=1 & TC M=2..8)
// and Vectorized BA FP16 Tail Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

static __device__ __forceinline__ half2 lm_decode_i4_byte_h2(uint32_t b8) {
  const uint32_t u = (b8 & 0x0Fu) | ((b8 & 0xF0u) << 12) | 0x64006400u;
  const uint32_t c = 0x64086408u;  // half2(1032.0, 1032.0) -> exact (nib - 8)
  return __hsub2(*reinterpret_cast<const half2*>(&u),
                 *reinterpret_cast<const half2*>(&c));
}

static __device__ __forceinline__ half2 lm_decode_i8_pair_h2(uint32_t b16) {
  const uint32_t x = b16 ^ 0x8080u;  // signed int8 -> unsigned [0..255]
  const uint32_t u = (x & 0xFFu) | ((x & 0xFF00u) << 8) | 0x64006400u;
  const uint32_t c = 0x64806480u;  // half2(1152.0, 1152.0) -> exact [-128..127]
  return __hsub2(*reinterpret_cast<const half2*>(&u),
                 *reinterpret_cast<const half2*>(&c));
}

static __device__ __forceinline__ float lm_dot16_i4_scaled_h2(
    uint2 q, half2 sc2, const uint4* __restrict__ ap) {
  const uint4 a01 = __ldg(ap);
  const uint4 a23 = __ldg(ap + 1);
  half2 p0 = __hmul2(__hmul2(lm_decode_i4_byte_h2(q.x), sc2),
                     *reinterpret_cast<const half2*>(&a01.x));
  p0 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.x >> 8), sc2),
               *reinterpret_cast<const half2*>(&a01.y), p0);
  p0 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.x >> 16), sc2),
               *reinterpret_cast<const half2*>(&a01.z), p0);
  p0 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.x >> 24), sc2),
               *reinterpret_cast<const half2*>(&a01.w), p0);
  half2 p1 = __hmul2(__hmul2(lm_decode_i4_byte_h2(q.y), sc2),
                     *reinterpret_cast<const half2*>(&a23.x));
  p1 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.y >> 8), sc2),
               *reinterpret_cast<const half2*>(&a23.y), p1);
  p1 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.y >> 16), sc2),
               *reinterpret_cast<const half2*>(&a23.z), p1);
  p1 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.y >> 24), sc2),
               *reinterpret_cast<const half2*>(&a23.w), p1);
  const float2 f0 = __half22float2(p0);
  const float2 f1 = __half22float2(p1);
  return (f0.x + f0.y) + (f1.x + f1.y);
}

static __device__ __forceinline__ float lm_dot16_i8_scaled_h2(
    uint4 q, half2 sc2, const uint4* __restrict__ ap) {
  float sum = 0.0f;
  {
    const uint4 a01 = __ldg(ap);
    half2 p0 = __hmul2(__hmul2(lm_decode_i8_pair_h2(q.x), sc2),
                       *reinterpret_cast<const half2*>(&a01.x));
    p0 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.x >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a01.y), p0);
    p0 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.y), sc2),
                 *reinterpret_cast<const half2*>(&a01.z), p0);
    p0 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.y >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a01.w), p0);
    const float2 f0 = __half22float2(p0);
    sum += f0.x + f0.y;
  }
  {
    const uint4 a23 = __ldg(ap + 1);
    half2 p1 = __hmul2(__hmul2(lm_decode_i8_pair_h2(q.z), sc2),
                       *reinterpret_cast<const half2*>(&a23.x));
    p1 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.z >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a23.y), p1);
    p1 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.w), sc2),
                 *reinterpret_cast<const half2*>(&a23.z), p1);
    p1 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.w >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a23.w), p1);
    const float2 f1 = __half22float2(p1);
    sum += f1.x + f1.y;
  }
  return sum;
}

static __device__ __forceinline__ void store_multi_out_pod(
    const MultiOutPod& pod, int row_out, int col, half vh) {
  if (col < pod.e0) {
    if (pod.o0) pod.o0[static_cast<size_t>(row_out) * pod.w0 + col] = vh;
  } else if (col < pod.e1) {
    if (pod.o1) pod.o1[static_cast<size_t>(row_out) * pod.w1 + (col - pod.e0)] = vh;
  } else if (col < pod.e2) {
    if (pod.o2) pod.o2[static_cast<size_t>(row_out) * pod.w2 + (col - pod.e1)] = vh;
  } else if (col < pod.e3) {
    if (pod.o3) pod.o3[static_cast<size_t>(row_out) * pod.w3 + (col - pod.e2)] = vh;
  } else {
    if (pod.o4) pod.o4[static_cast<size_t>(row_out) * pod.w4 + (col - pod.e3)] = vh;
  }
}

template <bool IS_INT4>
__global__ __launch_bounds__(256, IS_INT4 ? 4 : 3) void gemm_qpn_m1_sm80_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int n, int k,
    float alpha) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  __shared__ float s_acc[kWarps][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = tile * 32 + lane;
  const bool col_ok = (col < n);
  const int groups16 = k >> 4;
  const int groups_sc = IS_INT4 ? (k >> 6) : (k >> 7);
  const uint4* a_row = reinterpret_cast<const uint4*>(a);
  const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;

  float acc = 0.0f;
  if (col_ok) {
    for (int gb = warp; gb < groups_sc; gb += kWarps) {
      const half2 sc2 = __half2half2(
          __ldg(scales_f16 + static_cast<size_t>(gb) * n + col));
      const int g0 = gb * kSubG;
      if constexpr (IS_INT4) {
        const uint2* cp = static_cast<const uint2*>(codes) + tile_base +
                          static_cast<size_t>(g0) * 32u;
        uint2 q_cur = __ldcs(cp);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint2 q_nxt = (s < 3) ? __ldcs(cp + (s + 1) * 32u) : make_uint2(0u, 0u);
          acc += lm_dot16_i4_scaled_h2(q_cur, sc2, a_row + (g0 + s) * 2);
          q_cur = q_nxt;
        }
      } else {
        const uint4* cp = static_cast<const uint4*>(codes) + tile_base +
                          static_cast<size_t>(g0) * 32u;
#pragma unroll 2
        for (int s = 0; s < 8; ++s) {
          acc += lm_dot16_i8_scaled_h2(__ldcs(cp + s * 32u), sc2,
                                       a_row + (g0 + s) * 2);
        }
      }
    }
  }
  s_acc[warp][lane] = acc;
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float v = (((s_acc[0][lane] + s_acc[1][lane]) +
                      (s_acc[2][lane] + s_acc[3][lane])) +
                     ((s_acc[4][lane] + s_acc[5][lane]) +
                      (s_acc[6][lane] + s_acc[7][lane]))) *
                    alpha;
    store_multi_out_pod(pod, 0, col, __float2half(v));
  }
}

template <bool IS_INT4>
__global__ __launch_bounds__(256, 4) void gemm_qpn_tc_n32_m8_sm80_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int m_actual, int n,
    int k, float alpha) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  __shared__ float s_red[kWarps][8][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  const int m_rem = min(8, m_actual - m0);
  if (m_rem <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int col_w = tile * 32 + lane;
  const bool col_w_ok = (col_w < n);
  const int groups16 = k >> 4;
  const int groups_sc = IS_INT4 ? (k >> 6) : (k >> 7);
  const bool r0_ok = (g_id < m_rem);
  const half* a_r0 = a + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * k;
  const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;

  for (int gb = warp; gb < groups_sc; gb += kWarps) {
    const half2 sc_lane = __half2half2(
        col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(gb) * n + col_w)
                 : __float2half(0.0f));
    const uint32_t sc_u_lane = *reinterpret_cast<const uint32_t*>(&sc_lane);
    const uint32_t sc_u0 = __shfl_sync(0xffffffffu, sc_u_lane, 0 * 8 + g_id);
    const uint32_t sc_u1 = __shfl_sync(0xffffffffu, sc_u_lane, 1 * 8 + g_id);
    const uint32_t sc_u2 = __shfl_sync(0xffffffffu, sc_u_lane, 2 * 8 + g_id);
    const uint32_t sc_u3 = __shfl_sync(0xffffffffu, sc_u_lane, 3 * 8 + g_id);
    const half2 sc0 = *reinterpret_cast<const half2*>(&sc_u0);
    const half2 sc1 = *reinterpret_cast<const half2*>(&sc_u1);
    const half2 sc2 = *reinterpret_cast<const half2*>(&sc_u2);
    const half2 sc3 = *reinterpret_cast<const half2*>(&sc_u3);

    const int g0 = gb * kSubG;
    auto load_q8 = [&](int s) -> uint4 {
      return col_w_ok ? __ldcs(static_cast<const uint4*>(codes) + tile_base +
                               static_cast<size_t>(g0 + s) * 32u)
                      : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_q4 = [&](int s) -> uint2 {
      return col_w_ok ? __ldcs(static_cast<const uint2*>(codes) + tile_base +
                               static_cast<size_t>(g0 + s) * 32u)
                      : make_uint2(0u, 0u);
    };

    uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(0);
    uint2 q4_cur = IS_INT4 ? load_q4(0) : make_uint2(0u, 0u);

#pragma unroll
    for (int s = 0; s < kSubG; ++s) {
      uint4 q8_nxt = (IS_INT4 || s + 1 >= kSubG) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(s + 1);
      uint2 q4_nxt = (!IS_INT4 || s + 1 >= kSubG) ? make_uint2(0u, 0u) : load_q4(s + 1);
      const int k_off = (g0 + s) * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;

      auto step_cb = [&](int cb, half2 sc_cb, float& r0, float& r1) {
        const int src = cb * 8 + g_id;
        half2 b0h, b1h;
        if constexpr (IS_INT4) {
          const uint32_t wl = __shfl_sync(0xffffffffu, q4_cur.x, src) >> (t_id * 8);
          const uint32_t wh = __shfl_sync(0xffffffffu, q4_cur.y, src) >> (t_id * 8);
          b0h = __hmul2(lm_decode_i4_byte_h2(wl), sc_cb);
          b1h = __hmul2(lm_decode_i4_byte_h2(wh), sc_cb);
        } else {
          const uint32_t qx = __shfl_sync(0xffffffffu, q8_cur.x, src);
          const uint32_t qy = __shfl_sync(0xffffffffu, q8_cur.y, src);
          const uint32_t qz = __shfl_sync(0xffffffffu, q8_cur.z, src);
          const uint32_t qw = __shfl_sync(0xffffffffu, q8_cur.w, src);
          const uint32_t wl = ((t_id < 2) ? qx : qy) >> ((t_id & 1) * 16);
          const uint32_t wh = ((t_id < 2) ? qz : qw) >> ((t_id & 1) * 16);
          b0h = __hmul2(lm_decode_i8_pair_h2(wl), sc_cb);
          b1h = __hmul2(lm_decode_i8_pair_h2(wh), sc_cb);
        }
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(r0, r1, t2, t3, a0, 0u, a2, 0u,
                                       *reinterpret_cast<const uint32_t*>(&b0h),
                                       *reinterpret_cast<const uint32_t*>(&b1h));
      };
      step_cb(0, sc0, c00, c01);
      step_cb(1, sc1, c10, c11);
      step_cb(2, sc2, c20, c21);
      step_cb(3, sc3, c30, c31);
      q8_cur = q8_nxt;
      q4_cur = q4_nxt;
    }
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

  if (warp < m_rem && col_w_ok) {
    const float v = (((s_red[0][warp][lane] + s_red[1][warp][lane]) +
                      (s_red[2][warp][lane] + s_red[3][warp][lane])) +
                     ((s_red[4][warp][lane] + s_red[5][warp][lane]) +
                      (s_red[6][warp][lane] + s_red[7][warp][lane]))) *
                    alpha;
    store_multi_out_pod(pod, m0 + warp, col_w, __float2half(v));
  }
}

// Multi-M-tile (16 or 32 rows per single HBM weight read!) Ampere SM80 QPN8/QPN4 TC GEMM.
// Fills all 16 M-rows of mma.m16n8k16 (a0,a1,a2,a3) and processes kMt*16 rows
// per CTA (kMt=1 for M=9..16, kMt=2 for M>=17 -> up to 4x fewer weight reads!).
template <bool IS_INT4, int kMt>
__global__ __launch_bounds__(256, 3) void gemm_qpn_tc_n32_mt_sm80_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int m_actual, int n,
    int k, float alpha) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  __shared__ float s_red[kWarps][16][32];  // 16 KiB (reused per mt group)

  const int tile = static_cast<int>(blockIdx.x);
  const int m0_blk = static_cast<int>(blockIdx.y) * (kMt * 16);
  if (m0_blk >= m_actual) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int col_w = tile * 32 + lane;
  const bool col_w_ok = (col_w < n);
  const int groups16 = k >> 4;
  const int groups_sc = IS_INT4 ? (k >> 6) : (k >> 7);
  const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;

  bool r0_ok[kMt], r1_ok[kMt];
  const half* a_r0[kMt];
  const half* a_r1[kMt];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int row0 = m0_blk + mt * 16 + g_id;
    const int row1 = row0 + 8;
    r0_ok[mt] = (row0 < m_actual);
    r1_ok[mt] = (row1 < m_actual);
    a_r0[mt] = a + static_cast<size_t>(r0_ok[mt] ? row0 : 0) * k;
    a_r1[mt] = a + static_cast<size_t>(r1_ok[mt] ? row1 : 0) * k;
  }

  float c[kMt][4][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      c[mt][cb][0] = 0.f; c[mt][cb][1] = 0.f;
      c[mt][cb][2] = 0.f; c[mt][cb][3] = 0.f;
    }
  }

  for (int gb = warp; gb < groups_sc; gb += kWarps) {
    const half2 sc_lane = __half2half2(
        col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(gb) * n + col_w)
                 : __float2half(0.0f));
    const uint32_t sc_u_lane = *reinterpret_cast<const uint32_t*>(&sc_lane);
    const uint32_t sc_u0 = __shfl_sync(0xffffffffu, sc_u_lane, 0 * 8 + g_id);
    const uint32_t sc_u1 = __shfl_sync(0xffffffffu, sc_u_lane, 1 * 8 + g_id);
    const uint32_t sc_u2 = __shfl_sync(0xffffffffu, sc_u_lane, 2 * 8 + g_id);
    const uint32_t sc_u3 = __shfl_sync(0xffffffffu, sc_u_lane, 3 * 8 + g_id);
    const half2 sc_cb_arr[4] = {
        *reinterpret_cast<const half2*>(&sc_u0),
        *reinterpret_cast<const half2*>(&sc_u1),
        *reinterpret_cast<const half2*>(&sc_u2),
        *reinterpret_cast<const half2*>(&sc_u3),
    };

    const int g0 = gb * kSubG;
    auto load_q8 = [&](int s) -> uint4 {
      return col_w_ok ? __ldcs(static_cast<const uint4*>(codes) + tile_base +
                               static_cast<size_t>(g0 + s) * 32u)
                      : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_q4 = [&](int s) -> uint2 {
      return col_w_ok ? __ldcs(static_cast<const uint2*>(codes) + tile_base +
                               static_cast<size_t>(g0 + s) * 32u)
                      : make_uint2(0u, 0u);
    };

    uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(0);
    uint2 q4_cur = IS_INT4 ? load_q4(0) : make_uint2(0u, 0u);

#pragma unroll 1
    for (int s = 0; s < kSubG; ++s) {
      uint4 q8_nxt = (IS_INT4 || s + 1 >= kSubG) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(s + 1);
      uint2 q4_nxt = (!IS_INT4 || s + 1 >= kSubG) ? make_uint2(0u, 0u) : load_q4(s + 1);
      const int k_off = (g0 + s) * 16;

      uint32_t a0[kMt], a1[kMt], a2[kMt], a3[kMt];
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        a0[mt] = r0_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r0[mt] + k_off + 2 * t_id)) : 0u;
        a1[mt] = r1_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r1[mt] + k_off + 2 * t_id)) : 0u;
        a2[mt] = r0_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r0[mt] + k_off + 2 * t_id + 8)) : 0u;
        a3[mt] = r1_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r1[mt] + k_off + 2 * t_id + 8)) : 0u;
      }

#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int src = cb * 8 + g_id;
        half2 b0h, b1h;
        if constexpr (IS_INT4) {
          const uint32_t wl = __shfl_sync(0xffffffffu, q4_cur.x, src) >> (t_id * 8);
          const uint32_t wh = __shfl_sync(0xffffffffu, q4_cur.y, src) >> (t_id * 8);
          b0h = __hmul2(lm_decode_i4_byte_h2(wl), sc_cb_arr[cb]);
          b1h = __hmul2(lm_decode_i4_byte_h2(wh), sc_cb_arr[cb]);
        } else {
          const uint32_t qx = __shfl_sync(0xffffffffu, q8_cur.x, src);
          const uint32_t qy = __shfl_sync(0xffffffffu, q8_cur.y, src);
          const uint32_t qz = __shfl_sync(0xffffffffu, q8_cur.z, src);
          const uint32_t qw = __shfl_sync(0xffffffffu, q8_cur.w, src);
          const uint32_t wl = ((t_id < 2) ? qx : qy) >> ((t_id & 1) * 16);
          const uint32_t wh = ((t_id < 2) ? qz : qw) >> ((t_id & 1) * 16);
          b0h = __hmul2(lm_decode_i8_pair_h2(wl), sc_cb_arr[cb]);
          b1h = __hmul2(lm_decode_i8_pair_h2(wh), sc_cb_arr[cb]);
        }
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b0h);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b1h);
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          onecat::sm80::mma_m16n8k16_f16(
              c[mt][cb][0], c[mt][cb][1], c[mt][cb][2], c[mt][cb][3],
              a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
        }
      }
      q8_cur = q8_nxt;
      q4_cur = q4_nxt;
    }
  }

#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int m_base = m0_blk + mt * 16;
    if (m_base >= m_actual) break;
    const int m_rem = min(16, m_actual - m_base);
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      s_red[warp][g_id][cb * 8 + 2 * t_id] = c[mt][cb][0];
      s_red[warp][g_id][cb * 8 + 2 * t_id + 1] = c[mt][cb][1];
      s_red[warp][g_id + 8][cb * 8 + 2 * t_id] = c[mt][cb][2];
      s_red[warp][g_id + 8][cb * 8 + 2 * t_id + 1] = c[mt][cb][3];
    }
    __syncthreads();
    if (col_w_ok) {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int r_loc = warp + pass * 8;
        if (r_loc < m_rem) {
          const float v = (((s_red[0][r_loc][lane] + s_red[1][r_loc][lane]) +
                            (s_red[2][r_loc][lane] + s_red[3][r_loc][lane])) +
                           ((s_red[4][r_loc][lane] + s_red[5][r_loc][lane]) +
                            (s_red[6][r_loc][lane] + s_red[7][r_loc][lane]))) *
                          alpha;
          store_multi_out_pod(pod, m_base + r_loc, col_w, __float2half(v));
        }
      }
    }
    if (mt + 1 < kMt) __syncthreads();
  }
}

__global__ __launch_bounds__(128, 6) void ba_fp16_tail_m8_sm80_kernel(
    const half* __restrict__ a, const half* __restrict__ ba_w,
    half* __restrict__ b_out, half* __restrict__ a_out, int m, int ba_n,
    int k, float alpha) {
  __shared__ float s_w[4][8];
  const int row_out = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  const int m_rem = min(8, m - m0);
  if (row_out >= ba_n || m_rem <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vec = k >> 3;
  const uint4* w4 =
      reinterpret_cast<const uint4*>(ba_w + static_cast<size_t>(row_out) * k);

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int kv = tid; kv < k_vec; kv += 128) {
    const uint4 wv = __ldcs(w4 + kv);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
      if (mi < m_rem) {
        const uint4 av = __ldg(
            reinterpret_cast<const uint4*>(a + static_cast<size_t>(m0 + mi) * k) + kv);
        const half2* ah = reinterpret_cast<const half2*>(&av);
        half2 p = __hmul2(ah[0], wh[0]);
        p = __hfma2(ah[1], wh[1], p);
        p = __hfma2(ah[2], wh[2], p);
        p = __hfma2(ah[3], wh[3], p);
        const float2 pf = __half22float2(p);
        acc[mi] += pf.x + pf.y;
      }
    }
  }
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi < m_rem) {
      const float s = warp_reduce_sum(acc[mi]);
      if (lane == 0) s_w[warp][mi] = s;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < m_rem) {
    const float tot = s_w[0][lane] + s_w[1][lane] + s_w[2][lane] + s_w[3][lane];
    const half val = __float2half_rn(tot * alpha);
    const int half_ba = ba_n >> 1;
    const int r_out = m0 + lane;
    if (a_out == nullptr) {
      if (b_out) b_out[static_cast<size_t>(r_out) * ba_n + row_out] = val;
    } else if (row_out < half_ba) {
      if (b_out) b_out[static_cast<size_t>(r_out) * half_ba + row_out] = val;
    } else {
      a_out[static_cast<size_t>(r_out) * half_ba + (row_out - half_ba)] = val;
    }
  }
}

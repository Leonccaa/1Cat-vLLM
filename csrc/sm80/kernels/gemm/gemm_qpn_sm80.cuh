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

// Bit-exact Ampere LOP3+PRMT fast path: decodes 8 INT4 nibbles (uint32_t) ->
// 4 scaled half2 words in 3 shifts + 4 LOP3 + 4 PRMT + 4 HSUB2 + 4 HMUL2!
static __device__ __forceinline__ uint4 lm_decode_i4_oct_scaled_u4(
    uint32_t w, half2 sc2) {
  const uint32_t h0 = (w & 0x000F000Fu) | 0x64006400u;
  const uint32_t h1 = ((w >> 4) & 0x000F000Fu) | 0x64006400u;
  const uint32_t h2 = ((w >> 8) & 0x000F000Fu) | 0x64006400u;
  const uint32_t h3 = ((w >> 12) & 0x000F000Fu) | 0x64006400u;
  const uint32_t u01 = __byte_perm(h0, h1, 0x5410u);
  const uint32_t u23 = __byte_perm(h2, h3, 0x5410u);
  const uint32_t u45 = __byte_perm(h0, h1, 0x7632u);
  const uint32_t u67 = __byte_perm(h2, h3, 0x7632u);
  const uint32_t c = 0x64086408u;
  auto fin = [&](uint32_t u) -> uint32_t {
    const half2 v = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&u),
                                    *reinterpret_cast<const half2*>(&c)),
                            sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
  };
  return make_uint4(fin(u01), fin(u23), fin(u45), fin(u67));
}

static __device__ __forceinline__ half2 lm_decode_i8_pair_h2(uint32_t b16) {
  const uint32_t x = b16 ^ 0x8080u;  // signed int8 -> unsigned [0..255]
  const uint32_t u = (x & 0xFFu) | ((x & 0xFF00u) << 8) | 0x64006400u;
  const uint32_t c = 0x64806480u;  // half2(1152.0, 1152.0) -> exact [-128..127]
  return __hsub2(*reinterpret_cast<const half2*>(&u),
                 *reinterpret_cast<const half2*>(&c));
}

// Bit-exact Ampere PRMT fast path: decodes 4 signed INT8 weights -> 2 scaled
// half2 words in 1 XOR + 2 PRMT + 2 HSUB2 + 2 HMUL2 (2.3x fewer ALU ops!).
static __device__ __forceinline__ void lm_decode_i8_quad_scaled_u32(
    uint32_t b32, half2 sc2, uint32_t& out_lo, uint32_t& out_hi) {
  const uint32_t x = b32 ^ 0x80808080u;
  const uint32_t u0 = __byte_perm(x, 0x6400u, 0x5150u);
  const uint32_t u1 = __byte_perm(x, 0x6400u, 0x5352u);
  const uint32_t c = 0x64806480u;
  const half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&u0),
                                   *reinterpret_cast<const half2*>(&c)),
                           sc2);
  const half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&u1),
                                   *reinterpret_cast<const half2*>(&c)),
                           sc2);
  out_lo = *reinterpret_cast<const uint32_t*>(&h0);
  out_hi = *reinterpret_cast<const uint32_t*>(&h1);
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
  // 8-warp (256T -> 4 CTAs/SM = 432 CTAs/wave -> 1 wave & 28.4 warps/SM for N=12288!)
  // Warp-private bank-free SMEM staging (12 KiB -> 48 KiB for 4 CTAs/SM, aliased
  // with s_red): single dequant per weight + ldmatrix.x4 (ZERO __shfl_sync!).
  union __align__(16) SmemQpnM8 {
    half s_B[kWarps][32][24];
    float s_red[kWarps][8][32];
  };
  __shared__ SmemQpnM8 sm;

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

  const int b_r_loc = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_loc = ((lane >> 3) & 1) << 3;
  const uint32_t b_ld0 =
      onecat::sm80::smem_u32_addr(&sm.s_B[warp][b_r_loc][b_c_loc]);
  const uint32_t b_ld1 =
      onecat::sm80::smem_u32_addr(&sm.s_B[warp][16 + b_r_loc][b_c_loc]);

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;

  auto load_q8 = [&](int g_idx) -> uint4 {
    return col_w_ok ? __ldcs(static_cast<const uint4*>(codes) + tile_base +
                             static_cast<size_t>(g_idx) * 32u)
                    : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_q4 = [&](int g_idx) -> uint2 {
    return col_w_ok ? __ldcs(static_cast<const uint2*>(codes) + tile_base +
                             static_cast<size_t>(g_idx) * 32u)
                    : make_uint2(0u, 0u);
  };

  if (warp < groups_sc) {
    half2 sc_cur = __half2half2(
        col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(warp) * n + col_w)
                 : __float2half(0.0f));
    uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(warp * kSubG);
    uint2 q4_cur = IS_INT4 ? load_q4(warp * kSubG) : make_uint2(0u, 0u);

    for (int gb = warp; gb < groups_sc; gb += kWarps) {
      const int g0 = gb * kSubG;
      const int gb_nxt = gb + kWarps;
      const bool has_nxt_gb = (gb_nxt < groups_sc);
      half2 sc_nxt = has_nxt_gb
          ? __half2half2(col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(gb_nxt) * n + col_w)
                                  : __float2half(0.0f))
          : sc_cur;

#pragma unroll 1
      for (int s = 0; s < kSubG; ++s) {
        const bool is_last_s = (s + 1 >= kSubG);
        const int g_nxt = is_last_s ? (gb_nxt * kSubG) : (g0 + s + 1);
        const bool do_pf = !is_last_s || has_nxt_gb;
        uint4 q8_nxt = (IS_INT4 || !do_pf) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(g_nxt);
        uint2 q4_nxt = (!IS_INT4 || !do_pf) ? make_uint2(0u, 0u) : load_q4(g_nxt);
        const int k_off = (g0 + s) * 16;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;

        half* dst = &sm.s_B[warp][lane][0];
        if constexpr (IS_INT4) {
          *reinterpret_cast<uint4*>(dst) = lm_decode_i4_oct_scaled_u4(q4_cur.x, sc_cur);
          *reinterpret_cast<uint4*>(dst + 8) = lm_decode_i4_oct_scaled_u4(q4_cur.y, sc_cur);
        } else {
          uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
          lm_decode_i8_quad_scaled_u32(q8_cur.x, sc_cur, d0, d1);
          lm_decode_i8_quad_scaled_u32(q8_cur.y, sc_cur, d2, d3);
          lm_decode_i8_quad_scaled_u32(q8_cur.z, sc_cur, d4, d5);
          lm_decode_i8_quad_scaled_u32(q8_cur.w, sc_cur, d6, d7);
          *reinterpret_cast<uint4*>(dst) = make_uint4(d0, d1, d2, d3);
          *reinterpret_cast<uint4*>(dst + 8) = make_uint4(d4, d5, d6, d7);
        }
        __syncwarp();
        const uint4 bv01 = onecat::sm80::ldmatrix_x4<false>(b_ld0);
        const uint4 bv23 = onecat::sm80::ldmatrix_x4<false>(b_ld1);
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c00, c01, t2, t3, a0, 0u, a2, 0u, bv01.x, bv01.y);
        t2 = 0.f; t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c10, c11, t2, t3, a0, 0u, a2, 0u, bv01.z, bv01.w);
        t2 = 0.f; t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c20, c21, t2, t3, a0, 0u, a2, 0u, bv23.x, bv23.y);
        t2 = 0.f; t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c30, c31, t2, t3, a0, 0u, a2, 0u, bv23.z, bv23.w);
        __syncwarp();
        q8_cur = q8_nxt;
        q4_cur = q4_nxt;
      }
      sc_cur = sc_nxt;
    }
  }

  __syncthreads();
  sm.s_red[warp][g_id][2 * t_id] = c00;
  sm.s_red[warp][g_id][2 * t_id + 1] = c01;
  sm.s_red[warp][g_id][8 + 2 * t_id] = c10;
  sm.s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
  sm.s_red[warp][g_id][16 + 2 * t_id] = c20;
  sm.s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
  sm.s_red[warp][g_id][24 + 2 * t_id] = c30;
  sm.s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
  __syncthreads();

  if (col_w_ok && warp < m_rem) {
    const float v = (((sm.s_red[0][warp][lane] + sm.s_red[1][warp][lane]) +
                      (sm.s_red[2][warp][lane] + sm.s_red[3][warp][lane])) +
                     ((sm.s_red[4][warp][lane] + sm.s_red[5][warp][lane]) +
                      (sm.s_red[6][warp][lane] + sm.s_red[7][warp][lane]))) *
                    alpha;
    store_multi_out_pod(pod, m0 + warp, col_w, __float2half(v));
  }
}

// Split-K=4 512B-contiguous QPN8/QPN4 TC GEMM for small-N (e.g., O_proj
// N=2048, K=4096 -> 64x4 = 256 CTAs across all 108 A100 SMs with the EXACT
// 512B contiguous DRAM burst pattern of n32_m8 -> ~1,200+ GB/s!).
constexpr int kQpnSplitK = 4;

template <bool IS_INT4>
__global__ __launch_bounds__(256, 4) void gemm_qpn_tc_n32_m8_splitk_sm80_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, float* __restrict__ d_part,
    int m_actual, int n, int k) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  union __align__(16) SmemQpnSk {
    half s_B[kWarps][32][24];
    float s_red[kWarps][8][32];
  };
  __shared__ SmemQpnSk sm;

  const int tile = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int col_w = tile * 32 + lane;
  const bool col_w_ok = (col_w < n);
  const int groups16 = k >> 4;
  const int groups_sc = IS_INT4 ? (k >> 6) : (k >> 7);
  const int g_per_sk = (groups_sc + kQpnSplitK - 1) / kQpnSplitK;
  const int gb_beg = sk * g_per_sk;
  const int gb_end = min(groups_sc, gb_beg + g_per_sk);
  const bool r0_ok = (g_id < m_actual);
  const half* a_r0 = a + static_cast<size_t>(r0_ok ? g_id : 0) * k;
  const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;

  const int b_r_loc = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_loc = ((lane >> 3) & 1) << 3;
  const uint32_t b_ld0 =
      onecat::sm80::smem_u32_addr(&sm.s_B[warp][b_r_loc][b_c_loc]);
  const uint32_t b_ld1 =
      onecat::sm80::smem_u32_addr(&sm.s_B[warp][16 + b_r_loc][b_c_loc]);

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;

  auto load_q8 = [&](int g_idx) -> uint4 {
    return col_w_ok ? __ldcs(static_cast<const uint4*>(codes) + tile_base +
                             static_cast<size_t>(g_idx) * 32u)
                    : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_q4 = [&](int g_idx) -> uint2 {
    return col_w_ok ? __ldcs(static_cast<const uint2*>(codes) + tile_base +
                             static_cast<size_t>(g_idx) * 32u)
                    : make_uint2(0u, 0u);
  };

  if (gb_beg + warp < gb_end) {
    half2 sc_cur = __half2half2(
        col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(gb_beg + warp) * n + col_w)
                 : __float2half(0.0f));
    uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u)
                           : load_q8((gb_beg + warp) * kSubG);
    uint2 q4_cur = IS_INT4 ? load_q4((gb_beg + warp) * kSubG) : make_uint2(0u, 0u);

    for (int gb = gb_beg + warp; gb < gb_end; gb += kWarps) {
      const int g0 = gb * kSubG;
      const int gb_nxt = gb + kWarps;
      const bool has_nxt_gb = (gb_nxt < gb_end);
      half2 sc_nxt = has_nxt_gb
          ? __half2half2(col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(gb_nxt) * n + col_w)
                                  : __float2half(0.0f))
          : sc_cur;

#pragma unroll 1
      for (int s = 0; s < kSubG; ++s) {
        const bool is_last_s = (s + 1 >= kSubG);
        const int g_nxt = is_last_s ? (gb_nxt * kSubG) : (g0 + s + 1);
        const bool do_pf = !is_last_s || has_nxt_gb;
        uint4 q8_nxt = (IS_INT4 || !do_pf) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(g_nxt);
        uint2 q4_nxt = (!IS_INT4 || !do_pf) ? make_uint2(0u, 0u) : load_q4(g_nxt);
        const int k_off = (g0 + s) * 16;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;

        half* dst = &sm.s_B[warp][lane][0];
        if constexpr (IS_INT4) {
          *reinterpret_cast<uint4*>(dst) = lm_decode_i4_oct_scaled_u4(q4_cur.x, sc_cur);
          *reinterpret_cast<uint4*>(dst + 8) = lm_decode_i4_oct_scaled_u4(q4_cur.y, sc_cur);
        } else {
          uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
          lm_decode_i8_quad_scaled_u32(q8_cur.x, sc_cur, d0, d1);
          lm_decode_i8_quad_scaled_u32(q8_cur.y, sc_cur, d2, d3);
          lm_decode_i8_quad_scaled_u32(q8_cur.z, sc_cur, d4, d5);
          lm_decode_i8_quad_scaled_u32(q8_cur.w, sc_cur, d6, d7);
          *reinterpret_cast<uint4*>(dst) = make_uint4(d0, d1, d2, d3);
          *reinterpret_cast<uint4*>(dst + 8) = make_uint4(d4, d5, d6, d7);
        }
        __syncwarp();
        const uint4 bv01 = onecat::sm80::ldmatrix_x4<false>(b_ld0);
        const uint4 bv23 = onecat::sm80::ldmatrix_x4<false>(b_ld1);
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c00, c01, t2, t3, a0, 0u, a2, 0u, bv01.x, bv01.y);
        t2 = 0.f; t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c10, c11, t2, t3, a0, 0u, a2, 0u, bv01.z, bv01.w);
        t2 = 0.f; t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c20, c21, t2, t3, a0, 0u, a2, 0u, bv23.x, bv23.y);
        t2 = 0.f; t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c30, c31, t2, t3, a0, 0u, a2, 0u, bv23.z, bv23.w);
        __syncwarp();
        q8_cur = q8_nxt;
        q4_cur = q4_nxt;
      }
      sc_cur = sc_nxt;
    }
  }

  __syncthreads();
  sm.s_red[warp][g_id][2 * t_id] = c00;
  sm.s_red[warp][g_id][2 * t_id + 1] = c01;
  sm.s_red[warp][g_id][8 + 2 * t_id] = c10;
  sm.s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
  sm.s_red[warp][g_id][16 + 2 * t_id] = c20;
  sm.s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
  sm.s_red[warp][g_id][24 + 2 * t_id] = c30;
  sm.s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
  __syncthreads();

  if (col_w_ok && warp < m_actual) {
    const float v = ((sm.s_red[0][warp][lane] + sm.s_red[1][warp][lane]) +
                     (sm.s_red[2][warp][lane] + sm.s_red[3][warp][lane])) +
                    ((sm.s_red[4][warp][lane] + sm.s_red[5][warp][lane]) +
                     (sm.s_red[6][warp][lane] + sm.s_red[7][warp][lane]));
    d_part[(static_cast<size_t>(sk) * m_actual + warp) * n + col_w] = v;
  }
}

__global__ __launch_bounds__(256, 4) void gemm_qpn_splitk_reduce_m8_sm80_kernel(
    const float* __restrict__ d_part, MultiOutPod pod, int m_actual, int n,
    float alpha) {
  const int col = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) & 31);
  const int row = static_cast<int>(threadIdx.x) >> 5;
  if (col >= n || row >= m_actual) return;
  const size_t stride = static_cast<size_t>(m_actual) * n;
  const size_t off = static_cast<size_t>(row) * n + col;
  const float v = ((d_part[off] + d_part[stride + off]) +
                   (d_part[2 * stride + off] + d_part[3 * stride + off])) *
                  alpha;
  store_multi_out_pod(pod, row, col, __float2half(v));
}

// Multi-M-tile (16 or 32 rows per single HBM weight read!) Ampere SM80 QPN8/QPN4 TC GEMM.
// Fills all 16 M-rows of mma.m16n8k16 (a0,a1,a2,a3) with cross-gb prefetch,
// scoped bv reuse, and 100 KiB SMEM carveout -> <=64 regs, 4 CTAs/SM (1 FULL wave!).
template <bool IS_INT4, int kMt>
__global__ __launch_bounds__(256, 4) void gemm_qpn_tc_n32_mt_sm80_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int m_actual, int n,
    int k, float alpha) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  union __align__(16) SmemQpnMt {
    half s_B[kWarps][32][24];
    float s_red[kWarps][16][32];
  };
  __shared__ SmemQpnMt sm;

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
  const int m_rem_blk = m_actual - m0_blk;

  float c[kMt][4][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      c[mt][cb][0] = 0.f; c[mt][cb][1] = 0.f;
      c[mt][cb][2] = 0.f; c[mt][cb][3] = 0.f;
    }
  }

  auto load_q8 = [&](int g_idx) -> uint4 {
    return col_w_ok ? __ldcs(static_cast<const uint4*>(codes) + tile_base +
                             static_cast<size_t>(g_idx) * 32u)
                    : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_q4 = [&](int g_idx) -> uint2 {
    return col_w_ok ? __ldcs(static_cast<const uint2*>(codes) + tile_base +
                             static_cast<size_t>(g_idx) * 32u)
                    : make_uint2(0u, 0u);
  };

  if (warp < groups_sc) {
    half2 sc_cur = __half2half2(
        col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(warp) * n + col_w)
                 : __float2half(0.0f));
    uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(warp * kSubG);
    uint2 q4_cur = IS_INT4 ? load_q4(warp * kSubG) : make_uint2(0u, 0u);

    for (int gb = warp; gb < groups_sc; gb += kWarps) {
      const int g0 = gb * kSubG;
      const int gb_nxt = gb + kWarps;
      const bool has_nxt_gb = (gb_nxt < groups_sc);
      half2 sc_nxt = has_nxt_gb
          ? __half2half2(col_w_ok ? __ldg(scales_f16 + static_cast<size_t>(gb_nxt) * n + col_w)
                                  : __float2half(0.0f))
          : sc_cur;

#pragma unroll 1
      for (int s = 0; s < kSubG; ++s) {
        const bool is_last_s = (s + 1 >= kSubG);
        const int g_nxt = is_last_s ? (gb_nxt * kSubG) : (g0 + s + 1);
        const bool do_pf = !is_last_s || has_nxt_gb;
        uint4 q8_nxt = (IS_INT4 || !do_pf) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(g_nxt);
        uint2 q4_nxt = (!IS_INT4 || !do_pf) ? make_uint2(0u, 0u) : load_q4(g_nxt);
        const int k_off = (g0 + s) * 16 + 2 * t_id;

        half* dst = &sm.s_B[warp][lane][0];
        if constexpr (IS_INT4) {
          *reinterpret_cast<uint4*>(dst) = lm_decode_i4_oct_scaled_u4(q4_cur.x, sc_cur);
          *reinterpret_cast<uint4*>(dst + 8) = lm_decode_i4_oct_scaled_u4(q4_cur.y, sc_cur);
        } else {
          uint32_t d0, d1, d2, d3;
          lm_decode_i8_quad_scaled_u32(q8_cur.x, sc_cur, d0, d1);
          lm_decode_i8_quad_scaled_u32(q8_cur.y, sc_cur, d2, d3);
          *reinterpret_cast<uint4*>(dst) = make_uint4(d0, d1, d2, d3);
          lm_decode_i8_quad_scaled_u32(q8_cur.z, sc_cur, d0, d1);
          lm_decode_i8_quad_scaled_u32(q8_cur.w, sc_cur, d2, d3);
          *reinterpret_cast<uint4*>(dst + 8) = make_uint4(d0, d1, d2, d3);
        }
        __syncwarp();
        const uint32_t b_ld0 = onecat::sm80::smem_u32_addr(
            &sm.s_B[warp][((lane >> 4) << 3) + (lane & 7)][((lane >> 3) & 1) << 3]);
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const int r0 = mt * 16 + g_id;
          const int r1 = r0 + 8;
          const half* a_r0 = a + static_cast<size_t>(m0_blk + r0) * k + k_off;
          const half* a_r1 = a + static_cast<size_t>(m0_blk + r1) * k + k_off;
          const uint32_t a0 = (r0 < m_rem_blk) ? __ldg(reinterpret_cast<const uint32_t*>(a_r0)) : 0u;
          const uint32_t a1 = (r1 < m_rem_blk) ? __ldg(reinterpret_cast<const uint32_t*>(a_r1)) : 0u;
          const uint32_t a2 = (r0 < m_rem_blk) ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + 8)) : 0u;
          const uint32_t a3 = (r1 < m_rem_blk) ? __ldg(reinterpret_cast<const uint32_t*>(a_r1 + 8)) : 0u;
          {
            const uint4 bv = onecat::sm80::ldmatrix_x4<false>(b_ld0);
            onecat::sm80::mma_m16n8k16_f16(
                c[mt][0][0], c[mt][0][1], c[mt][0][2], c[mt][0][3],
                a0, a1, a2, a3, bv.x, bv.y);
            onecat::sm80::mma_m16n8k16_f16(
                c[mt][1][0], c[mt][1][1], c[mt][1][2], c[mt][1][3],
                a0, a1, a2, a3, bv.z, bv.w);
          }
          {
            const uint4 bv = onecat::sm80::ldmatrix_x4<false>(b_ld0 + 16u * 24u * 2u);
            onecat::sm80::mma_m16n8k16_f16(
                c[mt][2][0], c[mt][2][1], c[mt][2][2], c[mt][2][3],
                a0, a1, a2, a3, bv.x, bv.y);
            onecat::sm80::mma_m16n8k16_f16(
                c[mt][3][0], c[mt][3][1], c[mt][3][2], c[mt][3][3],
                a0, a1, a2, a3, bv.z, bv.w);
          }
        }
        __syncwarp();
        q8_cur = q8_nxt;
        q4_cur = q4_nxt;
      }
      sc_cur = sc_nxt;
    }
  }

  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int m_base = m0_blk + mt * 16;
    if (m_base >= m_actual) break;
    const int m_rem = min(16, m_actual - m_base);
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      sm.s_red[warp][g_id][cb * 8 + 2 * t_id] = c[mt][cb][0];
      sm.s_red[warp][g_id][cb * 8 + 2 * t_id + 1] = c[mt][cb][1];
      sm.s_red[warp][g_id + 8][cb * 8 + 2 * t_id] = c[mt][cb][2];
      sm.s_red[warp][g_id + 8][cb * 8 + 2 * t_id + 1] = c[mt][cb][3];
    }
    __syncthreads();
    if (col_w_ok) {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int r_loc = warp + pass * 8;
        if (r_loc < m_rem) {
          const float v = (((sm.s_red[0][r_loc][lane] + sm.s_red[1][r_loc][lane]) +
                            (sm.s_red[2][r_loc][lane] + sm.s_red[3][r_loc][lane])) +
                           ((sm.s_red[4][r_loc][lane] + sm.s_red[5][r_loc][lane]) +
                            (sm.s_red[6][r_loc][lane] + sm.s_red[7][r_loc][lane]))) *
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

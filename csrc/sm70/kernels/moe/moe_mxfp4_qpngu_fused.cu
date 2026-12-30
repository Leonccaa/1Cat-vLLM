// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Interleaved Gate/Up QPN_GU Repack, Cooperative Router,
// Per-Channel FP8 QPN8_GU Shared Expert & Fused AtomF32 MXFP4 MoE (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "moe_fused_common.cuh"

namespace onecat::sm70 {
OnecatStatus launch_moe_mxfp4_qpngu_prefill_f32(
    OnecatSession sess, const OnecatMoeMxfp4QpnGuForwardDesc* desc,
    OnecatStream stream);
}  // namespace onecat::sm70

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8x8_qpn8_to_half2x4_unscaled;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#define ONECAT_QPNGU_MMA_884(C, A0, A1, B0, B1)                     \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

#define ONECAT_QPNGU_MMA_884_S(c0, c1, c2, c3, c4, c5, c6, c7, a0, a1, b0, b1) \
  asm volatile(                                                                \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                       \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                        \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                           \
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),  \
        "+f"(c7)                                                               \
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1))
#else
#define ONECAT_QPNGU_MMA_884(C, A0, A1, B0, B1) \
  do { (void)(C); (void)(A0); (void)(A1); (void)(B0); (void)(B1); } while (0)
#define ONECAT_QPNGU_MMA_884_S(c0, c1, c2, c3, c4, c5, c6, c7, a0, a1, b0, b1) \
  do { (void)(c0); (void)(c1); (void)(c2); (void)(c3); (void)(c4); (void)(c5); \
       (void)(c6); (void)(c7); (void)(a0); (void)(a1); (void)(b0); (void)(b1); \
  } while (0)
#endif

static __device__ __forceinline__ uint32_t h2u(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
  return __frcp_rn(1.0f + __expf(-x));
}

static __device__ __forceinline__ uint32_t ld_vol_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

static __device__ __forceinline__ void st_vol_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ void st_cg_s32(int32_t* p, int32_t v) {
  asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void store_mma_8x32(
    const float c[8], float* dst, int row_off, int lane) {
  const int qp_col = ((lane >> 2) & 3) * 8;
  const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
  const int c_base = qp_col + (((lane >> 1) & 1) << 1);
  dst[(r_base + 0) * 32 + c_base + 0] = c[0];
  dst[(r_base + 0) * 32 + c_base + 1] = c[1];
  dst[(r_base + 2) * 32 + c_base + 0] = c[2];
  dst[(r_base + 2) * 32 + c_base + 1] = c[3];
  dst[(r_base + 0) * 32 + c_base + 4] = c[4];
  dst[(r_base + 0) * 32 + c_base + 5] = c[5];
  dst[(r_base + 2) * 32 + c_base + 4] = c[6];
  dst[(r_base + 2) * 32 + c_base + 5] = c[7];
}

static __device__ __forceinline__ void store_mma_8x16_qp(
    const float c[8], float* dst_g, float* dst_u, int row_off, int lane) {
  const int qp = (lane >> 2) & 3;
  float* dst = (qp < 2) ? dst_g : dst_u;
  const int qp_col = (qp & 1) * 8;
  const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
  const int c_base = qp_col + (((lane >> 1) & 1) << 1);
  dst[(r_base + 0) * 16 + c_base + 0] = c[0];
  dst[(r_base + 0) * 16 + c_base + 1] = c[1];
  dst[(r_base + 2) * 16 + c_base + 0] = c[2];
  dst[(r_base + 2) * 16 + c_base + 1] = c[3];
  dst[(r_base + 0) * 16 + c_base + 4] = c[4];
  dst[(r_base + 0) * 16 + c_base + 5] = c[5];
  dst[(r_base + 2) * 16 + c_base + 4] = c[6];
  dst[(r_base + 2) * 16 + c_base + 5] = c[7];
}

static __device__ __forceinline__ void store_u4_safe(half* dst, uint4 v,
                                                     bool aligned16) {
  if (aligned16) {
    *reinterpret_cast<uint4*>(dst) = v;
  } else {
    auto* p = reinterpret_cast<uint32_t*>(dst);
    p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
  }
}

// ============================================================================
// 1. MXFP4 MoE W13 QPN -> QPN_GU Repack, Fused QP16 SK=8 W13, Zero-SMEM W2
// ============================================================================

__global__ void moe_mxfp4_repack_qpn_to_qpngu_kernel(
    const uint2* __restrict__ src_c, const uint8_t* __restrict__ src_s,
    uint2* __restrict__ dst_c, uint8_t* __restrict__ dst_s,
    int E, int I, int K) {
  const int G = K >> 4, SG = K >> 5, n_tiles32 = (2 * I) >> 5;
  const int out_tile = static_cast<int>(blockIdx.x);
  const int e = static_cast<int>(blockIdx.y);
  if (e >= E || out_tile >= n_tiles32) return;
  const int lane = static_cast<int>(threadIdx.x);
  const int qp = (lane >> 2) & 3, proj = qp >> 1, local_qp = qp & 1;
  const int src_lane = (lane & 19) | ((local_qp + (out_tile & 1) * 2) << 2);
  const int src_tile32 = (out_tile >> 1) + proj * (I >> 5);
  const size_t src_t = static_cast<size_t>(e) * n_tiles32 + src_tile32;
  const size_t dst_t = static_cast<size_t>(e) * n_tiles32 + out_tile;
  for (int g = 0; g < G; ++g) {
    dst_c[(dst_t * G + g) * 32 + lane] = src_c[(src_t * G + g) * 32 + src_lane];
  }
  for (int sg = 0; sg < SG; ++sg) {
    dst_s[(dst_t * SG + sg) * 32 + lane] =
        src_s[(src_t * SG + sg) * 32 + src_lane];
  }
}

static __device__ __forceinline__ void qpn_mma_half_step_ldg(
    float c[8], const half* xr, uint2 q, half2 sc2) {
  half2 b0, b1, b2, b3;
  {
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(xr));
    qpn_dequant8_tm(q.x, sc2, b0, b1, b2, b3);
    ONECAT_QPNGU_MMA_884(c, a01.x, a01.y, h2u(b0), h2u(b1));
    ONECAT_QPNGU_MMA_884(c, a01.z, a01.w, h2u(b2), h2u(b3));
  }
  {
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(xr + 8));
    qpn_dequant8_tm(q.y, sc2, b0, b1, b2, b3);
    ONECAT_QPNGU_MMA_884(c, a23.x, a23.y, h2u(b0), h2u(b1));
    ONECAT_QPNGU_MMA_884(c, a23.z, a23.w, h2u(b2), h2u(b3));
  }
}

static __device__ __forceinline__ void qpn_mma_half_step_smem(
    float c[8], uint4 a01, uint4 a23, uint2 q, half2 sc2) {
  half2 b0, b1, b2, b3;
  qpn_dequant8_tm(q.x, sc2, b0, b1, b2, b3);
  ONECAT_QPNGU_MMA_884(c, a01.x, a01.y, h2u(b0), h2u(b1));
  ONECAT_QPNGU_MMA_884(c, a01.z, a01.w, h2u(b2), h2u(b3));
  qpn_dequant8_tm(q.y, sc2, b0, b1, b2, b3);
  ONECAT_QPNGU_MMA_884(c, a23.x, a23.y, h2u(b0), h2u(b1));
  ONECAT_QPNGU_MMA_884(c, a23.z, a23.w, h2u(b2), h2u(b3));
}

// 16-warp Split-K QPN_GU W13 (512t, 2 CTAs/SM = 160 CTAs/wave, exact 16 KB SMEM ->
// 32 KB SMEM + 96 KB L1/SM, rolling pointers, single-barrier epilogue, 63 regs, 0B lmem).
template <int K = 6144, int TopK = 8, bool IsQpnGu = true>
__global__ __launch_bounds__(512, 2) void moe_mxfp4_w13_qp16_sk16_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    const float* __restrict__ probs, half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int I, int topk, float swiglu_limit) {
  static_assert((K % 512) == 0);
  constexpr int G = K / 16, SG = K / 32, NW = 16, ITERS = SG / NW;
  __shared__ float cs[2][NW][8 * 16];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;

  const int out_tile = static_cast<int>(blockIdx.x);
  const int e = __ldg(gids + grp);
  const int N = 2 * I;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int qp = (lane >> 2) & 3, proj = qp >> 1, local_qp = qp & 1;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const uint2* cb_init;
  const uint8_t* sb_init;
  if constexpr (IsQpnGu) {
    const size_t tile_idx = static_cast<size_t>(e) * (N >> 5) + out_tile;
    cb_init = reinterpret_cast<const uint2*>(qcodes) +
              tile_idx * G * 32 + lane + warp * 64;
    sb_init = qscales + tile_idx * SG * 32 + lane + warp * 32;
  } else {
    const int mapped_lane =
        (lane & 19) | ((local_qp + (out_tile & 1) * 2) << 2);
    const int tile = (out_tile >> 1) + proj * (I >> 5);
    const size_t tile_idx = static_cast<size_t>(e) * (N >> 5) + tile;
    cb_init = reinterpret_cast<const uint2*>(qcodes) +
              tile_idx * G * 32 + mapped_lane + warp * 64;
    sb_init = qscales + tile_idx * SG * 32 + mapped_lane + warp * 32;
  }

  for (int base = 0; base < cnt; base += 8) {
    if (base > 0) __syncthreads();
    const int rows = min(8, cnt - base);
    const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
    const int safe_tok =
        (my_slot >= 0) ? ((TopK == 8) ? (my_slot >> 3) : (my_slot / topk)) : 0;
    const half* xr = x + static_cast<size_t>(safe_tok) * K + warp * 32;
    const uint2* cb = cb_init;
    const uint8_t* sb = sb_init;

    float c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint2 q0_n = __ldcs(cb);
    uint2 q1_n = __ldcs(cb + 32);
    uint8_t sc_n = __ldcs(sb);

#pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
      const uint2 q0 = q0_n, q1 = q1_n;
      const uint8_t sc = sc_n;
      if (it + 1 < ITERS) {
        cb += NW * 64;
        sb += NW * 32;
        q0_n = __ldcs(cb);
        q1_n = __ldcs(cb + 32);
        sc_n = __ldcs(sb);
      }
      const half2 sc2 = qpn_e8m0_to_half2(sc);
      qpn_mma_half_step_ldg(c, xr, q0, sc2);
      qpn_mma_half_step_ldg(c, xr + 16, q1, sc2);
      xr += NW * 32;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[proj][warp][row * 16 + local_qp * 8 + col] = c[i];
    }
    __syncthreads();

    const int col_base = out_tile * 16;
    if (tid < rows * 16) {
      const int row = tid >> 4, col = tid & 15;
      const float gsum =
          (((cs[0][0][tid] + cs[0][1][tid]) + (cs[0][2][tid] + cs[0][3][tid])) +
           ((cs[0][4][tid] + cs[0][5][tid]) + (cs[0][6][tid] + cs[0][7][tid]))) +
          (((cs[0][8][tid] + cs[0][9][tid]) + (cs[0][10][tid] + cs[0][11][tid])) +
           ((cs[0][12][tid] + cs[0][13][tid]) + (cs[0][14][tid] + cs[0][15][tid])));
      const float usum =
          (((cs[1][0][tid] + cs[1][1][tid]) + (cs[1][2][tid] + cs[1][3][tid])) +
           ((cs[1][4][tid] + cs[1][5][tid]) + (cs[1][6][tid] + cs[1][7][tid]))) +
          (((cs[1][8][tid] + cs[1][9][tid]) + (cs[1][10][tid] + cs[1][11][tid])) +
           ((cs[1][12][tid] + cs[1][13][tid]) + (cs[1][14][tid] + cs[1][15][tid])));
      const float ep_sc = __ldg(gscales + e) * 16384.0f;
      float gate = __half2float(__float2half_rn(gsum * ep_sc));
      float up = __half2float(__float2half_rn(usum * ep_sc));
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      const int sl = __ldg(perm + beg + base + row);
      const float pr = __ldg(probs + sl);
      act_slots[static_cast<size_t>(sl) * I + col_base + col] =
          __float2half_rn((gate / (1.0f + __expf(-gate))) * up * pr);
    }
  }
}

// 8-warp SMEM-cached-activation + coalesced uint4 SMEM-cached-scale QPN W2
// (256t, 3 CTAs/SM, 12 KB SMEM = 8 KB act + 4 KB qscales; 2-step double-buffered
// qcodes unroll + L2-pinned RED.E.ADD.F32, 79 regs, 0B lmem).
template <int K = 512, int TopK = 8>
__global__ __launch_bounds__(256, 3) void moe_mxfp4_w2_emajor_zb_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, float* __restrict__ out_f32,
    int N, int topk, int ngroups_max) {
  static_assert((K % 64) == 0, "W2 2-step unroll requires K multiple of 64");
  constexpr int G = K / 16, SG_K = K / 32, kU4 = K >> 3;
  constexpr int kScU4 = (SG_K * 32) / 16;
  __shared__ uint4 a_smem[8][kU4];
  __shared__ uint8_t s_sc[8][SG_K * 32];

  const int grp = static_cast<int>(blockIdx.y);
  if (grp >= ngroups_max) return;
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid_tile = (tile < (N >> 5));
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int e = __ldg(gids + grp);
  const size_t tile_idx =
      static_cast<size_t>(e) * (N >> 5) + (valid_tile ? tile : 0);
  const uint2* const cb_init =
      reinterpret_cast<const uint2*>(qcodes) + tile_idx * G * 32 + lane;

  if (valid_tile) {
    const uint4* const sc_v =
        reinterpret_cast<const uint4*>(qscales + tile_idx * SG_K * 32);
    uint4* const ssc_v = reinterpret_cast<uint4*>(s_sc[warp]);
#pragma unroll
    for (int i = lane; i < kScU4; i += 32) {
      ssc_v[i] = __ldg(sc_v + i);
    }
  }

  for (int base = 0; base < cnt; base += 8) {
    if (base > 0) __syncthreads();
    const int rows = min(8, cnt - base);
    for (int idx = tid; idx < rows * kU4; idx += 256) {
      const int rw = idx / kU4, c8 = idx - rw * kU4;
      const int sl = __ldg(perm + beg + base + rw);
      a_smem[rw][c8] = __ldg(
          reinterpret_cast<const uint4*>(act_slots + static_cast<size_t>(sl) * K) + c8);
    }
    __syncthreads();

    if (!valid_tile) continue;
    const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
    const uint4* const asr = a_smem[(r < rows) ? r : 0];
    const uint2* cb = cb_init;
    float c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    uint2 q0_n = __ldcs(cb), q1_n = __ldcs(cb + 32);
#pragma unroll 1
    for (int sgi = 0; sgi < SG_K; sgi += 2) {
      const uint2 q0 = q0_n, q1 = q1_n;
      const uint2 q2 = __ldcs(cb + 64), q3 = __ldcs(cb + 96);
      const half2 sc0 = qpn_e8m0_to_half2(s_sc[warp][sgi * 32 + lane]);
      const int c_off = sgi * 4;
      qpn_mma_half_step_smem(c, asr[c_off + 0], asr[c_off + 1], q0, sc0);
      qpn_mma_half_step_smem(c, asr[c_off + 2], asr[c_off + 3], q1, sc0);
      if (sgi + 2 < SG_K) {
        cb += 128;
        q0_n = __ldcs(cb);
        q1_n = __ldcs(cb + 32);
      }
      const half2 sc1 = qpn_e8m0_to_half2(s_sc[warp][(sgi + 1) * 32 + lane]);
      qpn_mma_half_step_smem(c, asr[c_off + 4], asr[c_off + 5], q2, sc1);
      qpn_mma_half_step_smem(c, asr[c_off + 6], asr[c_off + 7], q3, sc1);
    }

    const float ep_sc = __ldg(gscales + e) * 16384.0f;
    const int qp = (lane >> 2) & 3;
    const int row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int row2 = row0 | 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int lane_r0 = (lane & ~3) | (lane & 1);
    const int lane_r2 = lane_r0 | 2;
    const int my_tok =
        (my_slot >= 0) ? ((TopK == 8) ? (my_slot >> 3) : (my_slot / topk)) : -1;
    const int tok0 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r0);
    const int tok2 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r2);
    if (row0 < rows && tok0 >= 0) {
      float* dst0 = out_f32 + static_cast<size_t>(tok0) * N + tile * 32 + col0;
      atomicAdd(dst0 + 0, c[0] * ep_sc);
      atomicAdd(dst0 + 1, c[1] * ep_sc);
      atomicAdd(dst0 + 4, c[4] * ep_sc);
      atomicAdd(dst0 + 5, c[5] * ep_sc);
    }
    if (row2 < rows && tok2 >= 0) {
      float* dst2 = out_f32 + static_cast<size_t>(tok2) * N + tile * 32 + col0;
      atomicAdd(dst2 + 0, c[2] * ep_sc);
      atomicAdd(dst2 + 1, c[3] * ep_sc);
      atomicAdd(dst2 + 4, c[6] * ep_sc);
      atomicAdd(dst2 + 5, c[7] * ep_sc);
    }
  }
}

__global__ void moe_f32_to_f16_and_zero_kernel(
    float* __restrict__ in_f32, half* __restrict__ out_f16, int n_elems) {
  const int idx = (static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)) * 4;
  if (idx + 3 < n_elems) {
    const float4 v = *reinterpret_cast<const float4*>(in_f32 + idx);
    *reinterpret_cast<float4*>(in_f32 + idx) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    *reinterpret_cast<uint2*>(out_f16 + idx) = make_uint2(h2u(h0), h2u(h1));
  } else if (idx < n_elems) {
    for (int j = idx; j < n_elems; ++j) {
      out_f16[j] = __float2half_rn(in_f32[j]);
      in_f32[j] = 0.0f;
    }
  }
}

__global__ void moe_f32_to_f16_and_zero_scalar_kernel(
    float* __restrict__ in_f32, half* __restrict__ out_f16, int n_elems) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < n_elems) {
    out_f16[idx] = __float2half_rn(in_f32[idx]);
    in_f32[idx] = 0.0f;
  }
}

// ============================================================================
// 2. Cooperative Split-K HMMA884 Router + 1-Sync Bitonic Top-8 + RoutePlan
// ============================================================================

static __device__ __forceinline__ float router_red4(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  return v;
}

static __device__ __forceinline__ uint32_t ordered_f32_u32(float v) {
  if (isnan(v)) v = INFINITY;
  else if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

static __device__ __forceinline__ uint64_t pack_key_id64(float sel, int32_t id) {
  return (static_cast<uint64_t>(ordered_f32_u32(sel)) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
}

static __device__ __forceinline__ int32_t unpack_id64(uint64_t p) {
  return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(p & 0xFFFFFFFFull));
}

static __device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), mask);
  const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

static __device__ __forceinline__ void cas64(uint64_t& v, int mask, bool dir_desc) {
  const uint64_t o = shfl_xor_u64(v, mask);
  const bool take_hi = ((threadIdx.x & mask) == 0) ? dir_desc : !dir_desc;
  v = take_hi ? ((o > v) ? o : v) : ((o < v) ? o : v);
}

static __device__ __forceinline__ uint64_t warp_sort32_u64(uint64_t v) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  cas64(v, 1, (lane & 2) == 0);
  { bool d = (lane & 4) == 0; cas64(v, 2, d); cas64(v, 1, d); }
  { bool d = (lane & 8) == 0; cas64(v, 4, d); cas64(v, 2, d); cas64(v, 1, d); }
  { bool d = (lane & 16) == 0; cas64(v, 8, d); cas64(v, 4, d); cas64(v, 2, d); cas64(v, 1, d); }
  cas64(v, 16, true); cas64(v, 8, true); cas64(v, 4, true); cas64(v, 2, true); cas64(v, 1, true);
  return v;
}

static __device__ __forceinline__ uint64_t merge16_u64(uint64_t v) {
  cas64(v, 8, true); cas64(v, 4, true); cas64(v, 2, true); cas64(v, 1, true);
  return v;
}

// Single-kernel cooperative Split-K HMMA884 router with burst weight prefetch,
// dynamic last-M CTA epilogue election (eliminates Barrier-1 spin-wait during
// GEMM), warp-0-only Barrier-2 fence, pre-zeroed s_cnt, and packed 32-bit
// (act<<16|cnt) single-shuffle prefix-sum route planner.
template <int MTILES>
__global__ __launch_bounds__(256, 2) void moe_router_1k_coop_sk5_kernel(
    const half* __restrict__ hidden, const half* __restrict__ gate_weight,
    const float* __restrict__ bias_fp32, float* __restrict__ ws_part,
    uint32_t* __restrict__ ctrl, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t* __restrict__ out_perm,
    int32_t* __restrict__ out_gids, int32_t* __restrict__ out_goff,
    int num_tokens, float routed_scale) {
  constexpr int H = 6144, E = 256, K = 8;
  constexpr uint32_t TOTAL_CTAS = 160u;
  __shared__ union {
    float sred[8][MTILES * 8][8];
    struct {
      union {
        struct { uint64_t s_c64[64]; float s_sc[256]; } tk;
        struct { int32_t s_cur[256]; uint32_t s_wpk[8]; int32_t s_ng, s_pos; } rp;
      } u;
      int32_t s_cnt[256];
    } ep;
  } sm;
  __shared__ uint32_t s_base_gen;
  __shared__ int s_my_tok;
  __shared__ bool s_is_last;

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (warp << 2) | quad;
  const int n_base = static_cast<int>(blockIdx.x) * 8, sk = static_cast<int>(blockIdx.y);
  if (tid == 0) s_base_gen = ld_vol_u32(ctrl + 1);

  const int g0 = sk * 160 + split;
  const bool has5 = (sk < 4);
  const uint4* const b_v =
      reinterpret_cast<const uint4*>(gate_weight + static_cast<size_t>(n_base + r) * H);
  const int r0 = (r < num_tokens) ? r : 0;
  const uint4* const a0_v = reinterpret_cast<const uint4*>(hidden + static_cast<size_t>(r0) * H);
  const int r1 = (MTILES == 2 && (8 + r) < num_tokens) ? (8 + r) : 0;
  const uint4* const a1_v = reinterpret_cast<const uint4*>(hidden + static_cast<size_t>(r1) * H);

  float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
  const uint4 b0 = __ldcs(b_v + g0);
  const uint4 b1 = __ldcs(b_v + g0 + 32);
  const uint4 b2 = __ldcs(b_v + g0 + 64);
  const uint4 b3 = __ldcs(b_v + g0 + 96);
  uint4 b4 = make_uint4(0, 0, 0, 0);
  if (has5) b4 = __ldcs(b_v + g0 + 128);
  auto step_mma = [&](int g_idx, uint4 bv) {
    if constexpr (MTILES == 1) {
      const uint4 a0 = __ldg(a0_v + g_idx);
      ONECAT_QPNGU_MMA_884_S(c0,c1,c2,c3,c4,c5,c6,c7, a0.x,a0.y, bv.x,bv.y);
      ONECAT_QPNGU_MMA_884_S(d0,d1,d2,d3,d4,d5,d6,d7, a0.z,a0.w, bv.z,bv.w);
    } else {
      const uint4 a00 = __ldg(a0_v + g_idx), a10 = __ldg(a1_v + g_idx);
      ONECAT_QPNGU_MMA_884_S(c0,c1,c2,c3,c4,c5,c6,c7, a00.x,a00.y, bv.x,bv.y);
      ONECAT_QPNGU_MMA_884_S(d0,d1,d2,d3,d4,d5,d6,d7, a10.x,a10.y, bv.x,bv.y);
      ONECAT_QPNGU_MMA_884_S(c0,c1,c2,c3,c4,c5,c6,c7, a00.z,a00.w, bv.z,bv.w);
      ONECAT_QPNGU_MMA_884_S(d0,d1,d2,d3,d4,d5,d6,d7, a10.z,a10.w, bv.z,bv.w);
    }
  };
  step_mma(g0, b0);
  step_mma(g0 + 32, b1);
  step_mma(g0 + 64, b2);
  step_mma(g0 + 96, b3);
  if (has5) step_mma(g0 + 128, b4);

  if constexpr (MTILES == 1) {
    c0 += d0; c1 += d1; c2 += d2; c3 += d3; c4 += d4; c5 += d5; c6 += d6; c7 += d7;
    c0 = router_red4(c0); c1 = router_red4(c1); c2 = router_red4(c2); c3 = router_red4(c3);
    c4 = router_red4(c4); c5 = router_red4(c5); c6 = router_red4(c6); c7 = router_red4(c7);
    if (quad == 0) {
      const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1), r_o = r_e | 2, col0 = lane & 2;
      sm.sred[warp][r_e][col0] = c0; sm.sred[warp][r_e][col0 + 1] = c1;
      sm.sred[warp][r_o][col0] = c2; sm.sred[warp][r_o][col0 + 1] = c3;
      sm.sred[warp][r_e][col0 + 4] = c4; sm.sred[warp][r_e][col0 + 5] = c5;
      sm.sred[warp][r_o][col0 + 4] = c6; sm.sred[warp][r_o][col0 + 5] = c7;
    }
  } else {
    c0 = router_red4(c0); c1 = router_red4(c1); c2 = router_red4(c2); c3 = router_red4(c3);
    c4 = router_red4(c4); c5 = router_red4(c5); c6 = router_red4(c6); c7 = router_red4(c7);
    d0 = router_red4(d0); d1 = router_red4(d1); d2 = router_red4(d2); d3 = router_red4(d3);
    d4 = router_red4(d4); d5 = router_red4(d5); d6 = router_red4(d6); d7 = router_red4(d7);
    if (quad == 0) {
      const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1), r_o = r_e | 2, col0 = lane & 2;
      sm.sred[warp][r_e][col0] = c0; sm.sred[warp][r_e][col0 + 1] = c1;
      sm.sred[warp][r_o][col0] = c2; sm.sred[warp][r_o][col0 + 1] = c3;
      sm.sred[warp][r_e][col0 + 4] = c4; sm.sred[warp][r_e][col0 + 5] = c5;
      sm.sred[warp][r_o][col0 + 4] = c6; sm.sred[warp][r_o][col0 + 5] = c7;
      sm.sred[warp][8 + r_e][col0] = d0; sm.sred[warp][8 + r_e][col0 + 1] = d1;
      sm.sred[warp][8 + r_o][col0] = d2; sm.sred[warp][8 + r_o][col0 + 1] = d3;
      sm.sred[warp][8 + r_e][col0 + 4] = d4; sm.sred[warp][8 + r_e][col0 + 5] = d5;
      sm.sred[warp][8 + r_o][col0 + 4] = d6; sm.sred[warp][8 + r_o][col0 + 5] = d7;
    }
  }
  __syncthreads();

  if (tid < num_tokens * 8) {
    const int tok = tid >> 3, col = tid & 7;
    const float sum =
        ((sm.sred[0][tok][col] + sm.sred[1][tok][col]) +
         (sm.sred[2][tok][col] + sm.sred[3][tok][col])) +
        ((sm.sred[4][tok][col] + sm.sred[5][tok][col]) +
         (sm.sred[6][tok][col] + sm.sred[7][tok][col]));
    atomicAdd(ws_part + static_cast<size_t>(tok) * E + n_base + col, sum);
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t old = atomicAdd(ctrl + 0, 1u);
    const int rank_from_end = static_cast<int>(TOTAL_CTAS - 1u - old);
    if (rank_from_end >= num_tokens) {
      s_my_tok = -1;
    } else {
      s_my_tok = rank_from_end;
      if (rank_from_end == 0) {
        st_vol_u32(ctrl + 1, s_base_gen + 1u);
        st_vol_u32(ctrl + 0, 0u);
      } else {
        const uint32_t expect = s_base_gen;
        const long long t0 = clock64();
        unsigned iter = 0u;
        while (ld_vol_u32(ctrl + 1) == expect) {
          if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
            __trap();
          }
        }
      }
    }
  }
  __syncthreads();
  const int my_tok = s_my_tok;
  if (my_tok < 0) return;

  const size_t idx = static_cast<size_t>(my_tok) * E + tid;
  const float lg = __ldcg(ws_part + idx);
  st_cg_f32(ws_part + idx, 0.0f);
  const float sc = fast_sigmoid(lg);
  const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + tid) : 0.0f;
  sm.ep.u.tk.s_sc[tid] = sc;
  sm.ep.s_cnt[tid] = 0;  // Pre-zeroed before sync to save 1 barrier in route planner.
  const uint64_t key = warp_sort32_u64(pack_key_id64(sc + b, tid));
  if (lane < 8) sm.ep.u.tk.s_c64[warp * 8 + lane] = key;
  __syncthreads();

  if (warp == 0) {
    const int g8 = lane >> 3, l8 = lane & 7;
    const int idx_in = (g8 & 1) ? (7 - l8) : l8;
    uint64_t va = merge16_u64(sm.ep.u.tk.s_c64[g8 * 8 + idx_in]);
    uint64_t vb = merge16_u64(sm.ep.u.tk.s_c64[(4 + g8) * 8 + idx_in]);
    const uint32_t la = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(va), 16 + (15 - lane));
    const uint32_t ha = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(va >> 32), 16 + (15 - lane));
    const uint32_t lb = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(vb), 16 + (15 - lane));
    const uint32_t hb = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(vb >> 32), 16 + (15 - lane));
    if (lane >= 8 && lane < 16) {
      va = (static_cast<uint64_t>(ha) << 32) | la;
      vb = (static_cast<uint64_t>(hb) << 32) | lb;
    }
    va = merge16_u64(va);
    vb = merge16_u64(vb);
    const uint32_t lr = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(vb), 15 - lane);
    const uint32_t hr = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(vb >> 32), 15 - lane);
    if (lane >= 8 && lane < 16) va = (static_cast<uint64_t>(hr) << 32) | lr;
    va = merge16_u64(va);

    const int32_t eid = (lane < K) ? unpack_id64(va) : 0;
    const float w = (lane < K) ? sm.ep.u.tk.s_sc[eid] : 0.0f;
    float wsum = w;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    if (lane < K) {
      const size_t off = static_cast<size_t>(my_tok) * K + lane;
      st_cg_s32(out_ids + off, eid);
      out_weights[off] = (wsum > 0.0f) ? ((w / wsum) * routed_scale) : 0.0f;
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) {
      const bool last = (atomicAdd(ctrl + 2, 1u) == static_cast<uint32_t>(num_tokens - 1));
      s_is_last = last;
      if (last) st_vol_u32(ctrl + 2, 0u);
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  const int S = num_tokens * K;
  const int ngroups_max = (S < E) ? S : E;
  int32_t my_e = -1;
  if (tid < S) {
    const int32_t e = __ldcg(out_ids + tid);
    if (e >= 0 && e < E) { my_e = e; atomicAdd(&sm.ep.s_cnt[e], 1); }
  }
  __syncthreads();
  const uint32_t c = static_cast<uint32_t>(sm.ep.s_cnt[tid]);
  const uint32_t act = (c > 0u) ? 1u : 0u;
  const uint32_t pk = (act << 16) | c;
  uint32_t pk_inc = pk;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, pk_inc, off);
    if (lane >= off) pk_inc += n;
  }
  if (lane == 31) sm.ep.u.rp.s_wpk[warp] = pk_inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t w = (lane < 8) ? sm.ep.u.rp.s_wpk[lane] : 0u;
    uint32_t wi = w;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, off);
      if (lane >= off) wi += n;
    }
    if (lane < 8) sm.ep.u.rp.s_wpk[lane] = wi - w;
    if (lane == 7) {
      sm.ep.u.rp.s_ng = static_cast<int32_t>(wi >> 16);
      sm.ep.u.rp.s_pos = static_cast<int32_t>(wi & 0xFFFFu);
    }
  }
  __syncthreads();
  const uint32_t exc = sm.ep.u.rp.s_wpk[warp] + pk_inc - pk;
  const int32_t p_exc = static_cast<int32_t>(exc & 0xFFFFu);
  sm.ep.u.rp.s_cur[tid] = p_exc;
  if (act) {
    const uint32_t g_exc = exc >> 16;
    out_gids[g_exc] = tid;
    out_goff[g_exc] = p_exc;
  }
  __syncthreads();
  const int tot_ng = sm.ep.u.rp.s_ng, tot_pos = sm.ep.u.rp.s_pos;
  for (int g = tot_ng + tid; g <= ngroups_max; g += 256) {
    out_goff[g] = tot_pos;
    if (g < ngroups_max) out_gids[g] = 0;
  }
  if (my_e >= 0) out_perm[atomicAdd(&sm.ep.u.rp.s_cur[my_e], 1)] = tid;
}

// ============================================================================
// 3. Per-Channel FP8 QPN8_GU Shared Expert (Repack, Dequant, Fused Decode)
// ============================================================================

__global__ void fp8_repack_qpn8_to_qpn8gu_kernel(
    const uint4* __restrict__ src_qpn8, uint4* __restrict__ dst_qpn8_gu,
    int I, int K) {
  const int groups_k16 = K >> 4;
  const int out_tile = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int qp = (lane >> 2) & 3, proj = qp >> 1, local_qp = qp & 1;
  const int src_lane = (lane & 19) | ((local_qp + (out_tile & 1) * 2) << 2);
  const int src_tile32 = (out_tile >> 1) + proj * (I >> 5);
  dst_qpn8_gu[(static_cast<size_t>(out_tile) * groups_k16 + g) * 32 + lane] =
      src_qpn8[(static_cast<size_t>(src_tile32) * groups_k16 + g) * 32 + src_lane];
}

// Coalesced 2-phase XOR-swizzled QPN8_GU -> row-major FP16 [2*I, H] dequantizer.
__global__ __launch_bounds__(128, 8) void fp8_qpn8gu_dequant_fp16_kernel(
    const uint4* __restrict__ qpn8_gu_codes, const float* __restrict__ w_scales,
    half* __restrict__ out_fp16, int I, int H) {
  __shared__ uint4 smem[32][8];
  const int groups_k16 = H >> 4;
  const int out_tile = static_cast<int>(blockIdx.y);
  const int group_base = static_cast<int>(blockIdx.x) * 4;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int group = group_base + warp;

  if (group < groups_k16) {
    const int qp = (lane >> 2) & 3, proj = qp >> 1, local_qp = qp & 1;
    const int r_in_proj = local_qp * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const int local_row = proj * 16 + r_in_proj;
    const float sc = __ldg(w_scales + proj * I + out_tile * 16 + r_in_proj) * 256.0f;
    const uint4 q16 = __ldcs(
        qpn8_gu_codes + (static_cast<size_t>(out_tile) * groups_k16 + group) * 32 + lane);
    half2 h0, h1, h2, h3, h4, h5, h6, h7;
    fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), h0, h1, h2, h3);
    fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), h4, h5, h6, h7);
    auto scale_h2 = [sc](half2 h) -> uint32_t {
      const float2 f = __half22float2(h);
      return h2u(__floats2half2_rn(f.x * sc, f.y * sc));
    };
    const int swiz = (local_row & 3) | ((local_row & 8) >> 1);
    smem[local_row][(warp * 2 + 0) ^ swiz] =
        make_uint4(scale_h2(h0), scale_h2(h1), scale_h2(h2), scale_h2(h3));
    smem[local_row][(warp * 2 + 1) ^ swiz] =
        make_uint4(scale_h2(h4), scale_h2(h5), scale_h2(h6), scale_h2(h7));
  }
  __syncthreads();

  const int c_u4 = tid & 7;
  if (c_u4 < min(4, groups_k16 - group_base) * 2) {
    const int r0 = tid >> 3, r1 = r0 + 16;
    const uint4 val0 = smem[r0][c_u4 ^ ((r0 & 3) | ((r0 & 8) >> 1))];
    const uint4 val1 = smem[r1][c_u4 ^ ((r1 & 3) | ((r1 & 8) >> 1))];
    const int k_col = group_base * 16 + c_u4 * 8;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u);
    const int g_row = out_tile * 16 + r0;
    store_u4_safe(out_fp16 + static_cast<size_t>(g_row) * H + k_col, val0, aligned16);
    store_u4_safe(out_fp16 + static_cast<size_t>(I + g_row) * H + k_col, val1, aligned16);
  }
}

template <int RowTiles, int SK = 5, int NW = 8, int MinBlocks = 2>
__global__ __launch_bounds__(NW * 32, MinBlocks) void
shared_gu_silu_qpn8gu_atom_kernel(
    const uint4* __restrict__ qpn8_gu_codes, const float* __restrict__ w_scales,
    const half* __restrict__ input, float* __restrict__ ws_part,
    uint32_t* __restrict__ tile_done, half* __restrict__ out_mid,
    int m, int I, int K) {
  static_assert(RowTiles == 1 || RowTiles == 2);
  constexpr int kElems16 = RowTiles * 128;
  __shared__ float s_part[2][NW][kElems16];

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int out_tile = static_cast<int>(blockIdx.x), sk = static_cast<int>(blockIdx.y);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int groups_k16 = K >> 4;
  const int base_g = groups_k16 / SK, rem_g = groups_k16 - base_g * SK;
  const int g_beg = sk * base_g + (sk < rem_g ? sk : rem_g);
  const int g_end = g_beg + base_g + (sk < rem_g ? 1 : 0);
  const int g0 = g_beg + warp;

  const uint4* tc =
      qpn8_gu_codes + (static_cast<size_t>(out_tile) * groups_k16 + g0) * 32 + lane;
  const int r0 = (local_row < m) ? local_row : 0;
  const int r1 = (RowTiles == 2 && (8 + local_row) < m) ? (8 + local_row) : 0;
  const half* a0 = input + static_cast<size_t>(r0) * K + g0 * 16;
  const half* a1 = input + static_cast<size_t>(r1) * K + g0 * 16;

  float c0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float c1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  auto mma_step = [&](uint4 q16, const half* pa0, const half* pa1) {
    half2 w0, w1, w2, w3;
    {
      fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), w0, w1, w2, w3);
      const uint32_t b0 = h2u(w0), b1 = h2u(w1), b2 = h2u(w2), b3 = h2u(w3);
      const uint4 a0_01 = __ldg(reinterpret_cast<const uint4*>(pa0));
      ONECAT_QPNGU_MMA_884(c0, a0_01.x, a0_01.y, b0, b1);
      ONECAT_QPNGU_MMA_884(c0, a0_01.z, a0_01.w, b2, b3);
      if constexpr (RowTiles == 2) {
        const uint4 a1_01 = __ldg(reinterpret_cast<const uint4*>(pa1));
        ONECAT_QPNGU_MMA_884(c1, a1_01.x, a1_01.y, b0, b1);
        ONECAT_QPNGU_MMA_884(c1, a1_01.z, a1_01.w, b2, b3);
      }
    }
    {
      fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), w0, w1, w2, w3);
      const uint32_t b0 = h2u(w0), b1 = h2u(w1), b2 = h2u(w2), b3 = h2u(w3);
      const uint4 a0_23 = __ldg(reinterpret_cast<const uint4*>(pa0 + 8));
      ONECAT_QPNGU_MMA_884(c0, a0_23.x, a0_23.y, b0, b1);
      ONECAT_QPNGU_MMA_884(c0, a0_23.z, a0_23.w, b2, b3);
      if constexpr (RowTiles == 2) {
        const uint4 a1_23 = __ldg(reinterpret_cast<const uint4*>(pa1 + 8));
        ONECAT_QPNGU_MMA_884(c1, a1_23.x, a1_23.y, b0, b1);
        ONECAT_QPNGU_MMA_884(c1, a1_23.z, a1_23.w, b2, b3);
      }
    }
  };

  if (g0 < g_end) {
    uint4 q_next = __ldcs(tc);
    int g = g0;
#pragma unroll 1
    for (; g + NW < g_end; g += 2 * NW) {
      const uint4 q0 = q_next;
      const uint4 q1 = __ldcs(tc + NW * 32);
      mma_step(q0, a0, a1);
      if (g + 2 * NW < g_end) {
        tc += 2 * NW * 32;
        q_next = __ldcs(tc);
      }
      mma_step(q1, a0 + NW * 16, a1 + NW * 16);
      a0 += 2 * NW * 16;
      if constexpr (RowTiles == 2) a1 += 2 * NW * 16;
    }
    if (g < g_end) mma_step(q_next, a0, a1);
  }

  store_mma_8x16_qp(c0, s_part[0][warp], s_part[1][warp], 0, lane);
  if constexpr (RowTiles == 2) {
    store_mma_8x16_qp(c1, s_part[0][warp], s_part[1][warp], 8, lane);
  }
  __syncthreads();

  const int col_base = out_tile * 16;
  for (int idx = tid; idx < 2 * kElems16; idx += NW * 32) {
    const int p = idx / kElems16, e = idx - p * kElems16;
    const int r = e >> 4, c = e & 15;
    if (r < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) sum += s_part[p][w][e];
      atomicAdd(ws_part + static_cast<size_t>(r) * 2 * I + p * I + col_base + c, sum);
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t done = atomicAdd(tile_done + out_tile, 1u);
    const bool last = (done == static_cast<uint32_t>(SK - 1));
    *reinterpret_cast<uint32_t*>(&s_part[0][0][0]) = last ? 1u : 0u;
    if (last) tile_done[out_tile] = 0u;
  }
  __syncthreads();
  if (*reinterpret_cast<uint32_t*>(&s_part[0][0][0]) == 0u) return;

  for (int e = tid; e < kElems16; e += NW * 32) {
    const int r = e >> 4, c = e & 15;
    if (r < m) {
      const size_t dst = static_cast<size_t>(r) * 2 * I + col_base + c;
      const float gs = __ldcg(ws_part + dst);
      const float us = __ldcg(ws_part + dst + I);
      ws_part[dst] = 0.0f;
      ws_part[dst + I] = 0.0f;
      const float gate = gs * __ldg(w_scales + col_base + c) * 256.0f;
      const float up = us * __ldg(w_scales + I + col_base + c) * 256.0f;
      out_mid[static_cast<size_t>(r) * I + col_base + c] =
          __float2half_rn(silu_f32(gate) * up);
    }
  }
}

template <int RowTiles, int SK_grid, int NW, int MinBlocks,
          bool AtomicF32 = true>
__global__ __launch_bounds__(NW * 32, MinBlocks) void shared_down_qpn8_kernel(
    const uint4* __restrict__ qpn8_codes, const float* __restrict__ w_scales,
    const half* __restrict__ input, void* __restrict__ output,
    int m, int n, int k) {
  static_assert(RowTiles == 1 || RowTiles == 2);
  constexpr int kElems = RowTiles * 256;
  __shared__ float partials[NW][kElems];

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x), sk = static_cast<int>(blockIdx.y);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int base_g = groups_k16 / SK_grid, rem_g = groups_k16 - base_g * SK_grid;
  const int g_beg = sk * base_g + (sk < rem_g ? sk : rem_g);
  const int g_end = g_beg + base_g + (sk < rem_g ? 1 : 0);
  const int g0 = g_beg + warp;

  const uint4* tc =
      qpn8_codes + (static_cast<size_t>(tile) * groups_k16 + g0) * 32 + lane;
  const int r0 = (local_row < m) ? local_row : 0;
  const int r1 = (RowTiles == 2 && (8 + local_row) < m) ? (8 + local_row) : 0;
  const half* a0 = input + static_cast<size_t>(r0) * k + g0 * 16;
  const half* a1 = input + static_cast<size_t>(r1) * k + g0 * 16;

  float c0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float c1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  if (g0 < g_end) {
    uint4 q_next = __ldcs(tc);
#pragma unroll 1
    for (int g = g0; g < g_end; g += NW) {
      const uint4 q16 = q_next;
      if (g + NW < g_end) {
        tc += NW * 32;
        q_next = __ldcs(tc);
      }
      half2 w0, w1, w2, w3;
      {
        fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), w0, w1, w2, w3);
        const uint32_t b0 = h2u(w0), b1 = h2u(w1), b2 = h2u(w2), b3 = h2u(w3);
        const uint4 a0_01 = __ldg(reinterpret_cast<const uint4*>(a0));
        ONECAT_QPNGU_MMA_884(c0, a0_01.x, a0_01.y, b0, b1);
        ONECAT_QPNGU_MMA_884(c0, a0_01.z, a0_01.w, b2, b3);
        if constexpr (RowTiles == 2) {
          const uint4 a1_01 = __ldg(reinterpret_cast<const uint4*>(a1));
          ONECAT_QPNGU_MMA_884(c1, a1_01.x, a1_01.y, b0, b1);
          ONECAT_QPNGU_MMA_884(c1, a1_01.z, a1_01.w, b2, b3);
        }
      }
      {
        fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), w0, w1, w2, w3);
        const uint32_t b0 = h2u(w0), b1 = h2u(w1), b2 = h2u(w2), b3 = h2u(w3);
        const uint4 a0_23 = __ldg(reinterpret_cast<const uint4*>(a0 + 8));
        ONECAT_QPNGU_MMA_884(c0, a0_23.x, a0_23.y, b0, b1);
        ONECAT_QPNGU_MMA_884(c0, a0_23.z, a0_23.w, b2, b3);
        if constexpr (RowTiles == 2) {
          const uint4 a1_23 = __ldg(reinterpret_cast<const uint4*>(a1 + 8));
          ONECAT_QPNGU_MMA_884(c1, a1_23.x, a1_23.y, b0, b1);
          ONECAT_QPNGU_MMA_884(c1, a1_23.z, a1_23.w, b2, b3);
        }
      }
      a0 += NW * 16;
      if constexpr (RowTiles == 2) a1 += NW * 16;
    }
  }

  store_mma_8x32(c0, partials[warp], 0, lane);
  if constexpr (RowTiles == 2) store_mma_8x32(c1, partials[warp], 8, lane);
  __syncthreads();

  for (int e = tid; e < kElems; e += NW * 32) {
    const int r = e >> 5, col = tile * 32 + (e & 31);
    if (r < m && col < n) {
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) s += partials[w][e];
      const float val = s * __ldg(w_scales + col) * 256.0f;
      if constexpr (AtomicF32) {
        atomicAdd(reinterpret_cast<float*>(output) + static_cast<size_t>(r) * n + col, val);
      } else {
        reinterpret_cast<half*>(output)[static_cast<size_t>(r) * n + col] = __float2half_rn(val);
      }
    }
  }
}

#undef ONECAT_QPNGU_MMA_884
#undef ONECAT_QPNGU_MMA_884_S

}  // namespace

// ============================================================================
// Public C ABI Entry Points
// ============================================================================

extern "C" OnecatStatus onecat_moe_mxfp4_qpngu_repack(
    const OnecatMoeMxfp4QpnGuRepackDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_qpngu_repack: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t E = desc->num_experts, I = desc->intermediate_size, K = desc->hidden_size;
  if (E == 0) return ONECAT_OK;
  if (E < 0 || I <= 0 || K <= 0 || (I % 32) != 0 || (K % 32) != 0 ||
      desc->qcodes == nullptr || desc->qscales == nullptr || desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpngu_repack: invalid args (require I%32==0, K%32==0)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (((reinterpret_cast<uintptr_t>(desc->qcodes) & 7u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->workspace) & 7u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpngu_repack: qcodes/workspace must be 8B aligned");
    return ONECAT_ERR_INVALID_ARG;
  }

  const size_t expert_codes_bytes = static_cast<size_t>(I) * static_cast<size_t>(K);
  const size_t expert_scales_bytes = static_cast<size_t>(I) * static_cast<size_t>(K >> 4);
  const size_t bytes_per_expert = expert_codes_bytes + expert_scales_bytes;
  if (desc->workspace_bytes < bytes_per_expert) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpngu_repack: workspace too small (got %zu B, need >= %zu B)",
        desc->workspace_bytes, bytes_per_expert);
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_mxfp4_qpngu_repack");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t chunk_e = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(E),
      std::min<size_t>(desc->workspace_bytes / bytes_per_expert, 65535u)));
  auto* base_c = static_cast<uint8_t*>(desc->qcodes);
  auto* base_s = static_cast<uint8_t*>(desc->qscales);
  auto* ws = static_cast<uint8_t*>(desc->workspace);

  for (int32_t e0 = 0; e0 < E; e0 += chunk_e) {
    const int32_t cur_e = std::min(chunk_e, E - e0);
    const size_t cur_c_bytes = static_cast<size_t>(cur_e) * expert_codes_bytes;
    const size_t cur_s_bytes = static_cast<size_t>(cur_e) * expert_scales_bytes;
    uint8_t* dst_c_raw = base_c + static_cast<size_t>(e0) * expert_codes_bytes;
    uint8_t* dst_s_raw = base_s + static_cast<size_t>(e0) * expert_scales_bytes;
    auto* ws_c = reinterpret_cast<uint2*>(ws);
    uint8_t* ws_s = ws + cur_c_bytes;

    moe_mxfp4_repack_qpn_to_qpngu_kernel
        <<<dim3(static_cast<unsigned>(I >> 4), static_cast<unsigned>(cur_e)), 32, 0, cu_stream>>>(
            reinterpret_cast<const uint2*>(dst_c_raw), dst_s_raw, ws_c, ws_s, cur_e, I, K);
    OnecatStatus st = check_kernel_launch("moe_mxfp4_repack_qpn_to_qpngu");
    if (st != ONECAT_OK) return st;

    st = onecat::detail::check_cuda(
        cudaMemcpyAsync(dst_c_raw, ws_c, cur_c_bytes, cudaMemcpyDeviceToDevice, cu_stream),
        "onecat_moe_mxfp4_qpngu_repack cudaMemcpyAsync(codes)");
    if (st != ONECAT_OK) return st;
    st = onecat::detail::check_cuda(
        cudaMemcpyAsync(dst_s_raw, ws_s, cur_s_bytes, cudaMemcpyDeviceToDevice, cu_stream),
        "onecat_moe_mxfp4_qpngu_repack cudaMemcpyAsync(scales)");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_fp8_qpn8gu_repack(
    const OnecatMoeFp8Qpn8GuRepackDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_fp8_qpn8gu_repack: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t I = desc->intermediate_size, K = desc->hidden_size;
  if (I <= 0 || K <= 0 || (I % 32) != 0 || (K % 16) != 0 ||
      desc->qpn8_codes == nullptr || desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_qpn8gu_repack: invalid args (require I%32==0, K%16==0)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (((reinterpret_cast<uintptr_t>(desc->qpn8_codes) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->workspace) & 15u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_qpn8gu_repack: pointers must be 16B aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t total_bytes = static_cast<size_t>(2 * I) * static_cast<size_t>(K);
  if (desc->workspace_bytes < total_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_qpn8gu_repack: workspace too small (got %zu B, need %zu B)",
        desc->workspace_bytes, total_bytes);
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_fp8_qpn8gu_repack");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  fp8_repack_qpn8_to_qpn8gu_kernel
      <<<dim3(static_cast<unsigned>(I >> 4), static_cast<unsigned>(K >> 4)), 32, 0, cu_stream>>>(
          reinterpret_cast<const uint4*>(desc->qpn8_codes),
          reinterpret_cast<uint4*>(desc->workspace), I, K);
  OnecatStatus st = check_kernel_launch("fp8_repack_qpn8_to_qpn8gu_kernel");
  if (st != ONECAT_OK) return st;

  return onecat::detail::check_cuda(
      cudaMemcpyAsync(desc->qpn8_codes, desc->workspace, total_bytes,
                      cudaMemcpyDeviceToDevice, cu_stream),
      "onecat_moe_fp8_qpn8gu_repack cudaMemcpyAsync");
}

extern "C" OnecatStatus onecat_moe_router_sigmoid_topk_plan_fp16(
    const OnecatMoeRouterCoopPlanDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_router_sigmoid_topk_plan_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->num_tokens < 0 || desc->hidden_size <= 0 ||
      desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_fp16 == nullptr || desc->gate_weight_fp16 == nullptr ||
      desc->ws_logits_zeroed == nullptr || desc->ctrl_zeroed == nullptr ||
      desc->out_ids == nullptr || desc->out_weights == nullptr ||
      desc->out_perm == nullptr || desc->out_gids == nullptr ||
      desc->out_goff == nullptr) {
    onecat::detail::set_last_error("onecat_moe_router_sigmoid_topk_plan_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens > 16 || desc->hidden_size != 6144 ||
      desc->num_experts != 256 || desc->top_k != 8 ||
      ((reinterpret_cast<uintptr_t>(desc->hidden_fp16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->gate_weight_fp16) & 15u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t sm_cap = onecat::detail::unwrap_stream_exec_sm_cap(stream);
  if (sm_cap > 0 && sm_cap < 80) return ONECAT_ERR_UNSUPPORTED;

  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_router_sigmoid_topk_plan_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* hidden = static_cast<const half*>(desc->hidden_fp16);
  const auto* gate_w = static_cast<const half*>(desc->gate_weight_fp16);
  if (desc->num_tokens <= 8) {
    moe_router_1k_coop_sk5_kernel<1><<<dim3(32, 5), 256, 0, cu_stream>>>(
        hidden, gate_w, desc->bias_fp32, desc->ws_logits_zeroed, desc->ctrl_zeroed,
        desc->out_ids, desc->out_weights, desc->out_perm, desc->out_gids,
        desc->out_goff, desc->num_tokens, desc->routed_scale);
  } else {
    moe_router_1k_coop_sk5_kernel<2><<<dim3(32, 5), 256, 0, cu_stream>>>(
        hidden, gate_w, desc->bias_fp32, desc->ws_logits_zeroed, desc->ctrl_zeroed,
        desc->out_ids, desc->out_weights, desc->out_perm, desc->out_gids,
        desc->out_goff, desc->num_tokens, desc->routed_scale);
  }
  return check_kernel_launch("moe_router_1k_coop_sk5_kernel");
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpngu_forward_f32(
    OnecatSession sess, const OnecatMoeMxfp4QpnGuForwardDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_qpngu_forward_f32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0 ||
      (desc->hidden_size % 32) != 0 || (desc->intermediate_size % 32) != 0 ||
      desc->w13_qcodes_qpngu == nullptr || desc->w13_qscales_qpngu == nullptr ||
      desc->w13_gscales == nullptr || desc->w2_qcodes_qpn == nullptr ||
      desc->w2_qscales_qpn == nullptr || desc->w2_gscales == nullptr ||
      desc->hidden_fp16 == nullptr || desc->expert_weights == nullptr ||
      desc->moe_out_f32 == nullptr || desc->workspace == nullptr) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_qpngu_forward_f32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  if (desc->num_tokens <= 16 && desc->perm != nullptr &&
      desc->gids != nullptr && desc->goff != nullptr &&
      desc->hidden_size == 6144 && desc->intermediate_size == 512 &&
      desc->top_k == 8) {
    const int32_t S = desc->num_tokens * desc->top_k;
    const size_t act_bytes =
        static_cast<size_t>(S) * static_cast<size_t>(desc->intermediate_size) * sizeof(half);
    if (desc->workspace_bytes < act_bytes) {
      onecat::detail::set_last_error(
          "onecat_moe_mxfp4_qpngu_forward_f32: decode workspace too small");
      return ONECAT_ERR_OOM;
    }
    onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
    if (dev_guard.err != cudaSuccess) {
      return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_mxfp4_qpngu_forward_f32");
    }
    const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
    const int ngroups_max = std::min(S, desc->num_experts);
    auto* act_slots = static_cast<half*>(desc->workspace);
    moe_mxfp4_w13_qp16_sk16_kernel<6144, 8, true>
        <<<dim3(static_cast<unsigned>(desc->intermediate_size >> 4),
                static_cast<unsigned>(ngroups_max)),
           512, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->w13_qcodes_qpngu),
            static_cast<const uint8_t*>(desc->w13_qscales_qpngu),
            desc->w13_gscales, static_cast<const half*>(desc->hidden_fp16),
            desc->expert_weights, act_slots, desc->perm, desc->gids, desc->goff,
            desc->intermediate_size, desc->top_k, desc->swiglu_limit);
    OnecatStatus st = check_kernel_launch("moe_mxfp4_w13_qp16_sk16_kernel");
    if (st != ONECAT_OK) return st;

    moe_mxfp4_w2_emajor_zb_kernel<512, 8>
        <<<dim3(static_cast<unsigned>(ceil_div(desc->hidden_size, 256)),
                static_cast<unsigned>(ngroups_max)),
           256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->w2_qcodes_qpn),
            static_cast<const uint8_t*>(desc->w2_qscales_qpn), desc->w2_gscales,
            act_slots, desc->perm, desc->gids, desc->goff, desc->moe_out_f32,
            desc->hidden_size, desc->top_k, ngroups_max);
    return check_kernel_launch("moe_mxfp4_w2_emajor_zb_kernel");
  }

  return onecat::sm70::launch_moe_mxfp4_qpngu_prefill_f32(sess, desc, stream);
}

extern "C" OnecatStatus onecat_moe_fp8_qpn8gu_shared_atom_f32(
    OnecatSession sess, const OnecatMoeFp8Qpn8GuSharedDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_fp8_qpn8gu_shared_atom_f32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t M = desc->num_tokens, H = desc->hidden_size, I = desc->intermediate_size;
  if (M == 0) return ONECAT_OK;
  if (M < 0 || H <= 0 || I <= 0 || (H % 32) != 0 || (I % 32) != 0 ||
      desc->gu_qpn8gu_codes == nullptr || desc->gu_scales == nullptr ||
      desc->dn_qpn8_codes == nullptr || desc->dn_scales == nullptr ||
      desc->input_fp16 == nullptr || desc->mid_fp16 == nullptr) {
    onecat::detail::set_last_error("onecat_moe_fp8_qpn8gu_shared_atom_f32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_fp8_qpn8gu_shared_atom_f32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Decode AtomF32 path (M <= 16, H == 6144, I == 512, out_fp16 == nullptr).
  if (desc->moe_out_f32 != nullptr && desc->out_fp16 == nullptr) {
    if (M > 16 || H != 6144 || I != 512) return ONECAT_ERR_UNSUPPORTED;
    if (desc->ws_gu_atom_zeroed == nullptr || desc->tile_done_zeroed == nullptr) {
      onecat::detail::set_last_error(
          "onecat_moe_fp8_qpn8gu_shared_atom_f32: null decode scratch");
      return ONECAT_ERR_INVALID_ARG;
    }
    const auto* gu_c = reinterpret_cast<const uint4*>(desc->gu_qpn8gu_codes);
    const auto* dn_c = reinterpret_cast<const uint4*>(desc->dn_qpn8_codes);
    const auto* x_h = static_cast<const half*>(desc->input_fp16);
    auto* mid_h = static_cast<half*>(desc->mid_fp16);
    if (M <= 8) {
      shared_gu_silu_qpn8gu_atom_kernel<1, 5, 8, 4>
          <<<dim3(static_cast<unsigned>(I >> 4), 5u), 256, 0, cu_stream>>>(
              gu_c, desc->gu_scales, x_h, desc->ws_gu_atom_zeroed,
              desc->tile_done_zeroed, mid_h, M, I, H);
      OnecatStatus st = check_kernel_launch("shared_gu_silu_qpn8gu_atom<1>");
      if (st != ONECAT_OK) return st;
      shared_down_qpn8_kernel<1, 1, 8, 3, true>
          <<<dim3(static_cast<unsigned>(H >> 5), 1u), 256, 0, cu_stream>>>(
              dn_c, desc->dn_scales, mid_h, desc->moe_out_f32, M, H, I);
      return check_kernel_launch("shared_down_qpn8_kernel<1>");
    }
    shared_gu_silu_qpn8gu_atom_kernel<2, 5, 8, 2>
        <<<dim3(static_cast<unsigned>(I >> 4), 5u), 256, 0, cu_stream>>>(
            gu_c, desc->gu_scales, x_h, desc->ws_gu_atom_zeroed,
            desc->tile_done_zeroed, mid_h, M, I, H);
    OnecatStatus st = check_kernel_launch("shared_gu_silu_qpn8gu_atom<2>");
    if (st != ONECAT_OK) return st;
    shared_down_qpn8_kernel<2, 2, 4, 5, true>
        <<<dim3(static_cast<unsigned>(H >> 5), 2u), 128, 0, cu_stream>>>(
            dn_c, desc->dn_scales, mid_h, desc->moe_out_f32, M, H, I);
    return check_kernel_launch("shared_down_qpn8_kernel<2>");
  }

  // Prefill FP16 output path (dequant QPN8_GU -> cuBLAS -> SiLU*Mul -> QPN8 down).
  if (desc->out_fp16 == nullptr || desc->workspace == nullptr || sess == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_qpn8gu_shared_atom_f32: prefill requires sess, out_fp16, workspace");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t w_gu_bytes =
      align_up_size(static_cast<size_t>(2 * I) * static_cast<size_t>(H) * sizeof(half), 256u);
  const size_t gu_row_bytes = static_cast<size_t>(2 * I) * sizeof(half);
  if (desc->workspace_bytes < w_gu_bytes + gu_row_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_qpn8gu_shared_atom_f32: workspace too small (got %zu B, need >= %zu B)",
        desc->workspace_bytes, w_gu_bytes + gu_row_bytes);
    return ONECAT_ERR_OOM;
  }

  auto* ws_u8 = static_cast<uint8_t*>(desc->workspace);
  auto* w_gu_fp16 = reinterpret_cast<half*>(ws_u8);
  auto* gu_out_fp16 = reinterpret_cast<half*>(ws_u8 + w_gu_bytes);
  const int32_t max_chunk_m = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M), (desc->workspace_bytes - w_gu_bytes) / gu_row_bytes));

  fp8_qpn8gu_dequant_fp16_kernel
      <<<dim3(static_cast<unsigned>(ceil_div(H >> 4, 4)), static_cast<unsigned>(I >> 4)),
         128, 0, cu_stream>>>(
          reinterpret_cast<const uint4*>(desc->gu_qpn8gu_codes), desc->gu_scales,
          w_gu_fp16, I, H);
  OnecatStatus st = check_kernel_launch("fp8_qpn8gu_dequant_fp16_kernel");
  if (st != ONECAT_OK) return st;

  cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
  if (cublas == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_qpn8gu_shared_atom_f32: null cuBLAS handle");
    return ONECAT_ERR_INVALID_ARG;
  }
  st = check_cublas(cublasSetStream(cublas, cu_stream),
                    "onecat_moe_fp8_qpn8gu_shared_atom_f32 cublasSetStream");
  if (st != ONECAT_OK) return st;

  const auto* x_base = static_cast<const half*>(desc->input_fp16);
  auto* mid_base = static_cast<half*>(desc->mid_fp16);
  const float alpha = 1.0f, beta = 0.0f;
  for (int32_t t0 = 0; t0 < M; t0 += max_chunk_m) {
    const int32_t cm = std::min(max_chunk_m, M - t0);
    cublasStatus_t cb = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * I, cm, H, &alpha, w_gu_fp16,
        CUDA_R_16F, H, x_base + static_cast<size_t>(t0) * H, CUDA_R_16F, H,
        &beta, gu_out_fp16, CUDA_R_16F, 2 * I, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * I, cm, H, &alpha, w_gu_fp16,
          CUDA_R_16F, H, x_base + static_cast<size_t>(t0) * H, CUDA_R_16F, H,
          &beta, gu_out_fp16, CUDA_R_16F, 2 * I, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT);
    }
    st = check_cublas(cb, "onecat_moe_fp8_qpn8gu_shared_atom_f32 cublasGemmEx");
    if (st != ONECAT_OK) return st;

    st = onecat_silu_and_mul_fp16(gu_out_fp16, mid_base + static_cast<size_t>(t0) * I,
                                  cm, I, 0.0f, stream);
    if (st != ONECAT_OK) return st;
  }

  OnecatGemmFp8Desc dn_desc{};
  dn_desc.input = desc->mid_fp16;
  dn_desc.weight_codes = desc->dn_qpn8_codes;
  dn_desc.weight_scales = desc->dn_scales;
  dn_desc.output = desc->out_fp16;
  dn_desc.workspace = desc->workspace;
  dn_desc.workspace_bytes = desc->workspace_bytes;
  dn_desc.m = M;
  dn_desc.n = H;
  dn_desc.k = I;
  dn_desc.block_n = 1;
  dn_desc.block_k = I;
  dn_desc.layout = ONECAT_LAYOUT_FP8_QPN8;
  return onecat_gemm_fp8(sess, &dn_desc, stream);
}

extern "C" OnecatStatus onecat_moe_f32_to_f16_zero(
    float* moe_out_f32, void* out_f16, int32_t numel, OnecatStream stream) {
  if (numel == 0) return ONECAT_OK;
  if (numel < 0 || moe_out_f32 == nullptr || out_f16 == nullptr) {
    onecat::detail::set_last_error("onecat_moe_f32_to_f16_zero: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_f32_to_f16_zero");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* dst_h = static_cast<half*>(out_f16);
  const bool aligned_vec =
      ((reinterpret_cast<uintptr_t>(moe_out_f32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_h) & 7u) == 0u);
  if (aligned_vec) {
    moe_f32_to_f16_and_zero_kernel
        <<<static_cast<unsigned>(ceil_div(ceil_div(numel, 4), 256)), 256, 0, cu_stream>>>(
            moe_out_f32, dst_h, numel);
    return check_kernel_launch("moe_f32_to_f16_and_zero_kernel");
  }
  moe_f32_to_f16_and_zero_scalar_kernel
      <<<static_cast<unsigned>(ceil_div(numel, 256)), 256, 0, cu_stream>>>(
          moe_out_f32, dst_h, numel);
  return check_kernel_launch("moe_f32_to_f16_and_zero_scalar_kernel");
}

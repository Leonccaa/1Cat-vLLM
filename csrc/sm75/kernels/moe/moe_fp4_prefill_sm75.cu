// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Grouped TensorCore (mma.m16n8k8 + ldmatrix)
// MXFP4/NVFP4 MoE Prefill with Register-Staged Double-Buffered SMEM.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_moe.h"

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "kernels/moe/moe_gated_act_sm75.cuh"
#include "kernels/moe/moe_fp4_rows64_sm75.h"
#include "kernels/moe/moe_fp4_scales_sm75.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <math.h>
#include <type_traits>

namespace onecat::sm75::moe_detail {

namespace {

using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

static __device__ __forceinline__ uint32_t pack_h2_u32(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ float ue8m0_to_f32_pf(uint8_t e8m0) {
  if (e8m0 == 0u) return 0.0f;
  return __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
}

static __device__ __forceinline__ float clamped_relu2_f32_pf(float x,
                                                             float limit) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

static __device__ __forceinline__ float apply_softcap_swiglu_pf(
    float g, float u, float gate_cap, float up_cap) {
  const float gf = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
  const float uf = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
  return gf * (1.0f / (1.0f + __expf(-g))) * uf;
}

static __device__ __forceinline__ uint32_t dequant_raw_byte_u32(uint8_t byte,
                                                                half2 sc) {
  const uint32_t lo = static_cast<uint32_t>(byte) & 0x0Fu;
  const uint32_t hi = (static_cast<uint32_t>(byte) >> 4) & 0x0Fu;
  const uint32_t v = (((lo & 8u) << 12) | ((lo & 7u) << 9)) |
                     ((((hi & 8u) << 12) | ((hi & 7u) << 9)) << 16);
  return pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&v), sc));
}

static __device__ __forceinline__ void dequant_qpn2_pair_u32(
    uint32_t qx, uint32_t qy, half2 sc, uint32_t sh, uint32_t& b0,
    uint32_t& b1) {
  const uint32_t vx = qx << sh;
  const uint32_t vy = qy << sh;
  const uint32_t hx = (vx & 0x80008000u) | ((vx >> 3) & 0x0E000E00u);
  const uint32_t hy = (vy & 0x80008000u) | ((vy >> 3) & 0x0E000E00u);
  b0 = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&hx), sc));
  b1 = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&hy), sc));
}

__global__ __launch_bounds__(256, 4) void moe_fp4_count_experts_sm75_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ counts,
    int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(ids + idx);
    if (e >= 0 && e < num_experts) atomicAdd(counts + e, 1);
  }
}

__global__ __launch_bounds__(256, 2) void moe_fp4_build_tiles_sm75_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ cursors,
    MoeFp4TileDesc* __restrict__ tiles, int32_t* __restrict__ num_tiles_out,
    int32_t num_experts, int32_t bm) {
  __shared__ int32_t s_cnt[1024];
  __shared__ int32_t s_off[1025];
  __shared__ int32_t s_toff[1025];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t e = tid; e < num_experts; e += 256) s_cnt[e] = counts[e];
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0, tacc = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      s_off[e] = acc;
      s_toff[e] = tacc;
      const int32_t c = s_cnt[e];
      acc += c;
      tacc += (c + bm - 1) / bm;
    }
    s_off[num_experts] = acc;
    s_toff[num_experts] = tacc;
    *num_tiles_out = tacc;
  }
  __syncthreads();
  for (int32_t e = tid; e < num_experts; e += 256) {
    const int32_t off = s_off[e];
    const int32_t c = s_cnt[e];
    cursors[e] = off;
    const int32_t tb = s_toff[e];
    const int32_t nt = (c + bm - 1) / bm;
    for (int32_t j = 0; j < nt; ++j) {
      const int32_t rem = c - j * bm;
      tiles[tb + j] = MoeFp4TileDesc{e, off + j * bm, (rem < bm) ? rem : bm};
    }
  }
}

__global__ __launch_bounds__(256, 4) void moe_fp4_scatter_perm_sm75_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ perm, int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(ids + idx);
    if (e >= 0 && e < num_experts) {
      const int32_t pos = atomicAdd(cursors + e, 1);
      perm[pos] = idx;
    }
  }
}

// ============================================================================
// Grouped Turing TensorCore MXFP4 / NVFP4 QPN2 Linear (W1+ReLU^2 or W2)
//   4 warps (128 threads):
//     BM=64: 2 M-warps (32 rows = 2 m16) x 2 N-warps (BN=64), 10.5 KiB SMEM
//     BM=32: 2 M-warps (16 rows = 1 m16) x 2 N-warps (BN=64),  5.3 KiB SMEM
//     BM=16: 1 M-warp  (16 rows = 1 m16) x 4 N-warps (BN=128), 2.7 KiB SMEM
//   Register-staged double-buffered s_A + bank-free ldmatrix_x4 +
//   mma_m16n8k8_pair_f16_f32, single barrier per K-tile, zero spill.
// ============================================================================
template <bool IS_MXFP4, bool IS_RAW, int kBM, bool IS_W1, bool OUT_FP32,
          bool S6 = false>
__global__
__launch_bounds__(128, (kBM == 64) ? 3 : 4) void moe_fp4_qpn2_tc_sm75_kernel(
    const half* __restrict__ a_in, const void* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales, const float* __restrict__ w_gscales,
    float gscale_host, const int32_t* __restrict__ perm,
    const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, void* __restrict__ out_ptr,
    int32_t n_dim, int32_t k_dim, int32_t top_k, float clamp_limit) {
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;  // 40 halves = 80 B (bank-free ldmatrix_x4)
  constexpr int kMw = (kBM >= 32) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kBN = kNw * 32;
  constexpr int kMTiles = (kBM / kMw) / 16;   // 2 for BM=64, 1 for BM=32/16
  constexpr int kTotalVecs = kBM * (kBK / 8);  // 256 / 128 / 64
  constexpr int kLoadIters = (kTotalVecs + 127) / 128;  // 2 / 1 / 1

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeFp4TileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  if (n_base >= n_dim) return;

  __shared__ __align__(16) half s_A[2][kBM * kStride];
  __shared__ int32_t s_row_idx[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int32_t mw = warp / kNw;
  const int32_t nw = warp % kNw;

  if (tid < kBM) {
    if (tid < cnt) {
      const int32_t sl = __ldg(perm + beg + tid);
      s_row_idx[tid] = IS_W1 ? (sl / top_k) : sl;
    } else {
      s_row_idx[tid] = -1;
    }
  }
  __syncthreads();

  const int32_t qpn_tile = (n_base >> 5) + nw;
  const bool n_valid = (qpn_tile * 32 < n_dim);
  const int32_t g16_cnt = k_dim >> 4;
  const int32_t g32_cnt = k_dim >> 5;
  const int32_t n_tiles = n_dim >> 5;

  const uint2* ec =
      static_cast<const uint2*>(w_codes) +
      (static_cast<size_t>(e) * n_tiles + qpn_tile) * g16_cnt * 32u + lane;
  const uint8_t* es = w_scales +
                      (static_cast<size_t>(e) * n_tiles + qpn_tile) *
                          (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
                      lane;
  const uint8_t* ec_raw = static_cast<const uint8_t*>(w_codes) +
                          static_cast<size_t>(e) * n_dim * (k_dim >> 1);
  const uint8_t* es_raw = w_scales + static_cast<size_t>(e) * n_dim * g16_cnt;
  // Six-bit planes; tiles beyond n_dim have none.
  static_assert(!S6 || (!IS_MXFP4 && !IS_RAW));
  [[maybe_unused]] S6TiledSrc planes{};
  if constexpr (S6) {
    if (n_valid) {
      planes = S6TiledSrc::open(
          w_scales, static_cast<size_t>(e) * n_tiles + qpn_tile, g16_cnt, lane);
    }
  }

  auto prefetch_A_regs = [&](int32_t g32, uint4 reg_a[kLoadIters]) {
    const int32_t k_base = g32 << 5;
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kTotalVecs) {
        const int32_t r = v >> 2;
        const int32_t c8 = v & 3;
        const bool ok = (r < cnt);
        const int32_t src_row = IS_W1 ? s_row_idx[r] : (beg + r);
        reg_a[it] =
            ok ? __ldg(reinterpret_cast<const uint4*>(
                     a_in + static_cast<size_t>(src_row) * k_dim + k_base +
                     c8 * 8))
               : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_A_regs = [&](int32_t stage, const uint4 reg_a[kLoadIters]) {
    half* dst_base = s_A[stage];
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

  const half2 h_pow14 = __float2half2_rn(16384.0f);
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
      const half* a_smem = s_A[cur_stage];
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
              ec_raw + static_cast<size_t>(col_w) * (k_dim >> 1) +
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
        if constexpr (IS_MXFP4) {
          const float sc_lane =
              ue8m0_to_f32_pf(__ldg(es + static_cast<size_t>(g32) * 32u));
#pragma unroll
          for (int cb = 0; cb < 4; ++cb) {
            const int sl = qpn2_lane_from_col(cb * 8 + g_id);
            const uint32_t q0x = __shfl_sync(0xffffffffu, q0.x, sl);
            const uint32_t q0y = __shfl_sync(0xffffffffu, q0.y, sl);
            const uint32_t q1x = __shfl_sync(0xffffffffu, q1.x, sl);
            const uint32_t q1y = __shfl_sync(0xffffffffu, q1.y, sl);
            uint32_t b0_0, b1_0, b0_1, b1_1;
            dequant_qpn2_pair_u32(q0x, q0y, h_pow14, sh, b0_0, b1_0);
            dequant_qpn2_pair_u32(q1x, q1y, h_pow14, sh, b0_1, b1_1);
            const float sc_c0 = __shfl_sync(
                0xffffffffu, sc_lane, qpn2_lane_from_col(cb * 8 + 2 * t_id));
            const float sc_c1 = __shfl_sync(
                0xffffffffu, sc_lane,
                qpn2_lane_from_col(cb * 8 + 2 * t_id + 1));
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
              float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
              mma_m16n8k8_pair_f16_f32(t0, t1, t2, t3, af0[mi].x, af0[mi].y,
                                       af0[mi].z, af0[mi].w, b0_0, b1_0);
              mma_m16n8k8_pair_f16_f32(t0, t1, t2, t3, af1[mi].x, af1[mi].y,
                                       af1[mi].z, af1[mi].w, b0_1, b1_1);
              acc[mi][cb][0] = fmaf(t0, sc_c0, acc[mi][cb][0]);
              acc[mi][cb][1] = fmaf(t1, sc_c1, acc[mi][cb][1]);
              acc[mi][cb][2] = fmaf(t2, sc_c0, acc[mi][cb][2]);
              acc[mi][cb][3] = fmaf(t3, sc_c1, acc[mi][cb][3]);
            }
          }
        } else {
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
            dequant_qpn2_pair_u32(q0x, q0y,
                                  *reinterpret_cast<const half2*>(&s0), sh,
                                  b0_0, b1_0);
            dequant_qpn2_pair_u32(q1x, q1y,
                                  *reinterpret_cast<const half2*>(&s1), sh,
                                  b0_1, b1_1);
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
              mma_m16n8k8_pair_f16_f32(acc[mi][cb][0], acc[mi][cb][1],
                                       acc[mi][cb][2], acc[mi][cb][3],
                                       af0[mi].x, af0[mi].y, af0[mi].z,
                                       af0[mi].w, b0_0, b1_0);
              mma_m16n8k8_pair_f16_f32(acc[mi][cb][0], acc[mi][cb][1],
                                       acc[mi][cb][2], acc[mi][cb][3],
                                       af1[mi].x, af1[mi].y, af1[mi].z,
                                       af1[mi].w, b0_1, b1_1);
            }
          }
        }
      }
    }

    if (g32 + 1 < g32_cnt) {
      store_A_regs(cur_stage ^ 1, next_a);
      __syncthreads();
    }
  }

  if (!n_valid) return;

  const float gs = (w_gscales != nullptr) ? __ldg(w_gscales + e) : gscale_host;
  const float mult = IS_MXFP4 ? gs : (gs * 128.0f);

#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
    const int32_t r1 = r0 + 8;
    const int32_t dst0 = (r0 < cnt) ? (IS_W1 ? (beg + r0) : s_row_idx[r0]) : -1;
    const int32_t dst1 = (r1 < cnt) ? (IS_W1 ? (beg + r1) : s_row_idx[r1]) : -1;
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      const int32_t col = qpn_tile * 32 + cb * 8 + 2 * t_id;
      if constexpr (IS_W1) {
        auto* out_h = static_cast<half*>(out_ptr);
        if (dst0 >= 0) {
          const half h0 = __float2half(
              clamped_relu2_f32_pf(acc[mi][cb][0] * mult, clamp_limit));
          const half h1 = __float2half(
              clamped_relu2_f32_pf(acc[mi][cb][1] * mult, clamp_limit));
          *reinterpret_cast<half2*>(
              out_h + static_cast<size_t>(dst0) * n_dim + col) =
              __halves2half2(h0, h1);
        }
        if (dst1 >= 0) {
          const half h2 = __float2half(
              clamped_relu2_f32_pf(acc[mi][cb][2] * mult, clamp_limit));
          const half h3 = __float2half(
              clamped_relu2_f32_pf(acc[mi][cb][3] * mult, clamp_limit));
          *reinterpret_cast<half2*>(
              out_h + static_cast<size_t>(dst1) * n_dim + col) =
              __halves2half2(h2, h3);
        }
      } else if constexpr (OUT_FP32) {
        auto* out_f = static_cast<float*>(out_ptr);
        if (dst0 >= 0) {
          out_f[static_cast<size_t>(dst0) * n_dim + col + 0] =
              acc[mi][cb][0] * mult;
          out_f[static_cast<size_t>(dst0) * n_dim + col + 1] =
              acc[mi][cb][1] * mult;
        }
        if (dst1 >= 0) {
          out_f[static_cast<size_t>(dst1) * n_dim + col + 0] =
              acc[mi][cb][2] * mult;
          out_f[static_cast<size_t>(dst1) * n_dim + col + 1] =
              acc[mi][cb][3] * mult;
        }
      } else {
        auto* out_h = static_cast<half*>(out_ptr);
        if (dst0 >= 0) {
          *reinterpret_cast<half2*>(
              out_h + static_cast<size_t>(dst0) * n_dim + col) =
              __halves2half2(__float2half(acc[mi][cb][0] * mult),
                             __float2half(acc[mi][cb][1] * mult));
        }
        if (dst1 >= 0) {
          *reinterpret_cast<half2*>(
              out_h + static_cast<size_t>(dst1) * n_dim + col) =
              __halves2half2(__float2half(acc[mi][cb][2] * mult),
                             __float2half(acc[mi][cb][3] * mult));
        }
      }
    }
  }
}

#include "kernels/moe/moe_fp4_w13_tc_sm75.cuh"
template <bool OUT_FP32>
__global__ __launch_bounds__(128, 4) void moe_fp4_scatter_reduce_sm75_kernel(
    const void* __restrict__ out_slots, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, void* __restrict__ output,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col2 = static_cast<int32_t>(blockIdx.x) * 128 + threadIdx.x;
  const int32_t col = col2 * 2;
  if (tok >= num_tokens || col >= hidden_size) return;

  float a0 = 0.0f, a1 = 0.0f;
  const int32_t slot0 = tok * top_k;
  if constexpr (OUT_FP32) {
    const auto* sl_f = static_cast<const float*>(out_slots);
    for (int32_t ki = 0; ki < top_k; ++ki) {
      const int32_t sl = slot0 + ki;
      const int32_t e = (expert_ids != nullptr) ? __ldg(expert_ids + sl) : 0;
      if (expert_ids != nullptr && (e < 0 || e >= num_experts)) continue;
      float wt = __ldg(topk_weights + sl);
      if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
      const size_t base = static_cast<size_t>(sl) * hidden_size + col;
      a0 = fmaf(sl_f[base + 0], wt, a0);
      a1 = fmaf(sl_f[base + 1], wt, a1);
    }
    if (shared_out != nullptr) {
      float sg = 1.0f;
      if (shared_gate_logits != nullptr) {
        sg = 1.0f /
             (1.0f + __expf(-__half2float(__ldg(shared_gate_logits + tok))));
      }
      const half2 sv = *reinterpret_cast<const half2*>(
          shared_out + static_cast<size_t>(tok) * hidden_size + col);
      const float2 sf = __half22float2(sv);
      a0 = fmaf(sf.x, sg, a0);
      a1 = fmaf(sf.y, sg, a1);
    }
    auto* dst = static_cast<float*>(output);
    dst[static_cast<size_t>(tok) * hidden_size + col + 0] = a0;
    dst[static_cast<size_t>(tok) * hidden_size + col + 1] = a1;
  } else {
    const auto* sl_h = static_cast<const half*>(out_slots);
    for (int32_t ki = 0; ki < top_k; ++ki) {
      const int32_t sl = slot0 + ki;
      const int32_t e = (expert_ids != nullptr) ? __ldg(expert_ids + sl) : 0;
      if (expert_ids != nullptr && (e < 0 || e >= num_experts)) continue;
      float wt = __ldg(topk_weights + sl);
      if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
      const half2 v = *reinterpret_cast<const half2*>(
          sl_h + static_cast<size_t>(sl) * hidden_size + col);
      const float2 vf = __half22float2(v);
      a0 = fmaf(vf.x, wt, a0);
      a1 = fmaf(vf.y, wt, a1);
    }
    if (shared_out != nullptr) {
      float sg = 1.0f;
      if (shared_gate_logits != nullptr) {
        sg = 1.0f /
             (1.0f + __expf(-__half2float(__ldg(shared_gate_logits + tok))));
      }
      const half2 sv = *reinterpret_cast<const half2*>(
          shared_out + static_cast<size_t>(tok) * hidden_size + col);
      const float2 sf = __half22float2(sv);
      a0 = fmaf(sf.x, sg, a0);
      a1 = fmaf(sf.y, sg, a1);
    }
    *reinterpret_cast<half2*>(static_cast<half*>(output) +
                              static_cast<size_t>(tok) * hidden_size + col) =
        __halves2half2(__float2half(a0), __float2half(a1));
  }
}

// 16-byte vectorized uint4 weighted reduction + optional shared expert fusion.
__global__ __launch_bounds__(128, 4) void moe_fp4_scatter_reduce_u4_sm75_kernel(
    const half* __restrict__ out_slots, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, half* __restrict__ output,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col =
      (static_cast<int32_t>(blockIdx.x) * 128 +
       static_cast<int32_t>(threadIdx.x)) *
      8;
  if (tok >= num_tokens || col >= hidden_size) return;

  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  const int32_t slot0 = tok * top_k;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const int32_t sl = slot0 + ki;
    const int32_t e = __ldg(expert_ids + sl);
    if (e < 0 || e >= num_experts) continue;
    float wt = __ldg(topk_weights + sl);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
        out_slots + static_cast<size_t>(sl) * hidden_size + col));
    const half2* vh = reinterpret_cast<const half2*>(&v);
    const float2 f0 = __half22float2(vh[0]);
    const float2 f1 = __half22float2(vh[1]);
    const float2 f2 = __half22float2(vh[2]);
    const float2 f3 = __half22float2(vh[3]);
    a0 = fmaf(f0.x, wt, a0);
    a1 = fmaf(f0.y, wt, a1);
    a2 = fmaf(f1.x, wt, a2);
    a3 = fmaf(f1.y, wt, a3);
    a4 = fmaf(f2.x, wt, a4);
    a5 = fmaf(f2.y, wt, a5);
    a6 = fmaf(f3.x, wt, a6);
    a7 = fmaf(f3.y, wt, a7);
  }
  if (shared_out != nullptr) {
    float sg = 1.0f;
    if (shared_gate_logits != nullptr) {
      sg = 1.0f /
           (1.0f + __expf(-__half2float(__ldg(shared_gate_logits + tok))));
    }
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
        shared_out + static_cast<size_t>(tok) * hidden_size + col));
    const half2* sh = reinterpret_cast<const half2*>(&sv);
    const float2 s0 = __half22float2(sh[0]);
    const float2 s1 = __half22float2(sh[1]);
    const float2 s2 = __half22float2(sh[2]);
    const float2 s3 = __half22float2(sh[3]);
    a0 = fmaf(s0.x, sg, a0);
    a1 = fmaf(s0.y, sg, a1);
    a2 = fmaf(s1.x, sg, a2);
    a3 = fmaf(s1.y, sg, a3);
    a4 = fmaf(s2.x, sg, a4);
    a5 = fmaf(s2.y, sg, a5);
    a6 = fmaf(s3.x, sg, a6);
    a7 = fmaf(s3.y, sg, a7);
  }
  half2 h[4];
  h[0] = __halves2half2(__float2half_rn(a0), __float2half_rn(a1));
  h[1] = __halves2half2(__float2half_rn(a2), __float2half_rn(a3));
  h[2] = __halves2half2(__float2half_rn(a4), __float2half_rn(a5));
  h[3] = __halves2half2(__float2half_rn(a6), __float2half_rn(a7));
  *reinterpret_cast<uint4*>(output + static_cast<size_t>(tok) * hidden_size +
                            col) = *reinterpret_cast<const uint4*>(h);
}

}  // namespace

OnecatStatus launch_moe_mxfp4_latent_prefill_tc(
    const OnecatMoeMxfp4LatentDesc* desc, const int32_t* ids, const float* wts,
    cudaStream_t cu_stream) {
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t K = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  if (M <= 8 || E <= 0 || E > 1024 || K <= 0 || (H % 64) != 0 ||
      (I % 64) != 0 || desc->workspace == nullptr || desc->defer_route_sum) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const bool is_mxfp4 = (desc->scale_mode == 0);
  const bool out_fp32 = desc->out_fp32;
  const size_t slot_elem_bytes = out_fp32 ? sizeof(float) : sizeof(half);
  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(E) * 8u + 256u, 256u) +
      align_up_size(static_cast<size_t>(E) * sizeof(MoeFp4TileDesc) + 256u,
                    256u);
  const size_t per_tok_bytes =
      static_cast<size_t>(K) *
      (2u * static_cast<size_t>(I) + slot_elem_bytes * static_cast<size_t>(H) +
       16u);
  if (desc->workspace_bytes < meta_fixed + per_tok_bytes * 16u + 4096u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M),
      (desc->workspace_bytes - meta_fixed - 4096u) / per_tok_bytes));
  if (max_chunk < 16) return ONECAT_ERR_UNSUPPORTED;

  uint8_t* ws_base = static_cast<uint8_t*>(desc->workspace);
  const half* x_all = static_cast<const half*>(desc->hidden_states);

  for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, M - m0);
    const int32_t S = mc * K;
    const int32_t bm = (S / E >= 24) ? 64 : ((S / E >= 12) ? 32 : 16);
    const int32_t max_tiles = (S + bm - 1) / bm + E;
    const int32_t bn = (bm >= 32) ? 64 : 128;

    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ws_base + off;
      off = align_up_size(off + bytes, 256u);
      return p;
    };
    auto* counts = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeFp4TileDesc*>(
        alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeFp4TileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    void* out_slots = alloc_ws(static_cast<size_t>(S) * H * slot_elem_bytes);

    const int32_t* ids_c = ids + static_cast<size_t>(m0) * K;
    const float* wts_c = wts + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    void* out_c = static_cast<uint8_t*>(desc->output) +
                  static_cast<size_t>(m0) * H * slot_elem_bytes;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                    cu_stream);
    moe_fp4_count_experts_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_fp4_build_tiles_sm75_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, tiles, num_tiles_dev, E, bm);
    moe_fp4_scatter_perm_sm75_kernel<<<static_cast<unsigned>(ceil_div(S, 256)),
                                       256, 0, cu_stream>>>(ids_c, cursors,
                                                            perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_fp4_prefill_group_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g1(static_cast<unsigned>(ceil_div(I, bn)),
                  static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, bn)),
                  static_cast<unsigned>(max_tiles));

    auto run_pair = [&](auto tag_mx, auto tag_bm,
                        auto tag_f32) -> OnecatStatus {
      constexpr bool kMx = decltype(tag_mx)::value;
      constexpr int kBm = decltype(tag_bm)::value;
      constexpr bool kF32 = decltype(tag_f32)::value;
      moe_fp4_qpn2_tc_sm75_kernel<kMx, false, kBm, true, false>
          <<<g1, 128, 0, cu_stream>>>(
              x_c, desc->w1_qcodes,
              static_cast<const uint8_t*>(desc->w1_qscales), desc->w1_gscales,
              1.0f, perm, tiles, num_tiles_dev, inter_sorted, I, H, K,
              desc->clamp_limit);
      OnecatStatus s1 = check_kernel_launch("moe_fp4_prefill_w1_sm75");
      if (s1 != ONECAT_OK) return s1;
      moe_fp4_qpn2_tc_sm75_kernel<kMx, false, kBm, false, kF32>
          <<<g2, 128, 0, cu_stream>>>(
              inter_sorted, desc->w2_qcodes,
              static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales,
              1.0f, perm, tiles, num_tiles_dev, out_slots, H, I, K, 0.0f);
      return check_kernel_launch("moe_fp4_prefill_w2_sm75");
    };

    auto dispatch_bm = [&](auto tag_mx, auto tag_f32) -> OnecatStatus {
      if (bm == 64) {
        return run_pair(tag_mx, std::integral_constant<int, 64>{}, tag_f32);
      }
      if (bm == 32) {
        return run_pair(tag_mx, std::integral_constant<int, 32>{}, tag_f32);
      }
      return run_pair(tag_mx, std::integral_constant<int, 16>{}, tag_f32);
    };

    if (is_mxfp4 && out_fp32) {
      st = dispatch_bm(std::true_type{}, std::true_type{});
    } else if (is_mxfp4) {
      st = dispatch_bm(std::true_type{}, std::false_type{});
    } else if (out_fp32) {
      st = dispatch_bm(std::false_type{}, std::true_type{});
    } else {
      st = dispatch_bm(std::false_type{}, std::false_type{});
    }
    if (st != ONECAT_OK) return st;

    const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                  static_cast<unsigned>(mc));
    if (out_fp32) {
      moe_fp4_scatter_reduce_sm75_kernel<true><<<gr, 128, 0, cu_stream>>>(
          out_slots, ids_c, wts_c, nullptr, nullptr, nullptr, out_c, mc, E, K,
          H);
    } else {
      moe_fp4_scatter_reduce_sm75_kernel<false><<<gr, 128, 0, cu_stream>>>(
          out_slots, ids_c, wts_c, nullptr, nullptr, nullptr, out_c, mc, E, K,
          H);
    }
    st = check_kernel_launch("moe_fp4_scatter_reduce_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

namespace {

// QPN2 takes the kernels over 64-row tiles (moe_fp4_rows64_sm75.cu) from this
// many rows per expert on, and below it where covers_sms_with_rows64() holds.
constexpr int32_t kRows64MinRowsPerExpert = 24;
// Rows per expert from which the RAW path takes 64-row tiles.
constexpr int32_t kRawTile64MinRowsPerExpert = 24;

// Whether the 64-row kernels are certain to fill the GPU. However the rows
// spread over the experts, they fill at least ceil(slots / 64) tiles; W13 and W2
// must each have as many CTAs for these as all SMs run at a time. With fewer,
// the 16-row kernels, with up to four times the tiles and two CTAs where the
// 64-row kernels have one, keep more SMs busy; with that many, the 64-row
// kernels read each weight once for four times as many rows. Where a size is no
// multiple of the columns of a CTA, part of the last CTA of every tile idles;
// such sizes keep the 16-row kernels.
bool covers_sms_with_rows64(int32_t slots, int32_t hidden, int32_t inter,
                            int32_t sms) {
  if (hidden % kRows64W2Columns != 0 || inter % kRows64W13Columns != 0) {
    return false;
  }
  const int32_t ctas_per_tile =
      std::min(inter / kRows64W13Columns, hidden / kRows64W2Columns);
  return ceil_div(slots, kRows64TileRows) * ctas_per_tile >=
         kRows64CtasPerSm * sms;
}

}  // namespace

size_t nvfp4_grouped_tiled_bytes(int32_t num_tokens, int32_t num_experts, int32_t top_k,
                                 int32_t hidden_size, int32_t intermediate_size) {
  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(num_experts) * 8u + 256u, 256u) +
      align_up_size(static_cast<size_t>(num_experts) * sizeof(MoeFp4TileDesc) + 256u, 256u) +
      4096u;
  const size_t per_token =
      static_cast<size_t>(top_k) *
      (2u * static_cast<size_t>(intermediate_size) + 2u * static_cast<size_t>(hidden_size) + 16u);
  return meta_fixed + per_token * static_cast<size_t>(num_tokens);
}

OnecatStatus launch_moe_nvfp4_grouped_prefill_tc(
    const OnecatMoeNvfp4GroupedDesc* desc, cudaStream_t cu_stream) {
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t K = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const bool is_raw = (desc->layout == ONECAT_LAYOUT_NVFP4_RAW);
  if (M < 8 || E <= 0 || E > 1024 || K <= 0 || (H % 32) != 0 || (I % 32) != 0 ||
      desc->workspace == nullptr ||
      (reinterpret_cast<uintptr_t>(desc->hidden_states) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(desc->output) & 3u) != 0u ||
      (desc->shared_out != nullptr &&
       (reinterpret_cast<uintptr_t>(desc->shared_out) & 3u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const size_t fixed_bytes = nvfp4_grouped_tiled_bytes(0, E, K, H, I);
  const size_t per_tok_bytes = nvfp4_grouped_tiled_bytes(1, E, K, H, I) - fixed_bytes;
  if (desc->workspace_bytes < nvfp4_grouped_tiled_bytes(8, E, K, H, I)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M), (desc->workspace_bytes - fixed_bytes) / per_tok_bytes));

  // The caller has made the stream's device current.
  int device = 0;
  if (const cudaError_t err = cudaGetDevice(&device); err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "moe_nvfp4_grouped_prefill_tc");
  }
  int32_t sms = 0;
  if (const OnecatStatus st = onecat::detail::device_sm_count(device, &sms);
      st != ONECAT_OK) {
    return st;
  }

  uint8_t* ws_base = static_cast<uint8_t*>(desc->workspace);
  const half* x_all = static_cast<const half*>(desc->hidden_states);
  const half* sh_all = static_cast<const half*>(desc->shared_out);
  const half* shg_all = static_cast<const half*>(desc->shared_gate_logits);
  half* out_all = static_cast<half*>(desc->output);
  const bool u4_reduce_ok =
      ((reinterpret_cast<uintptr_t>(desc->output) & 15u) == 0u) &&
      (desc->shared_out == nullptr ||
       (reinterpret_cast<uintptr_t>(desc->shared_out) & 15u) == 0u);

  for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, M - m0);
    const int32_t S = mc * K;
    const bool many_rows = S >= kRows64MinRowsPerExpert * E;
    const bool rows64 =
        !is_raw && (many_rows || covers_sms_with_rows64(S, H, I, sms));
    // Rows per expert tile of the kernels in run_pair. QPN2 uses 16-row tiles
    // whenever it does not take the 64-row kernels.
    const int32_t bm = !is_raw ? 16
                               : ((S / E >= kRawTile64MinRowsPerExpert)
                                      ? 64
                                      : ((S / E >= 12) ? 32 : 16));
    const int32_t tile_rows = rows64 ? kRows64TileRows : bm;
    const int32_t max_tiles = (S + tile_rows - 1) / tile_rows + E;
    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ws_base + off;
      off = align_up_size(off + bytes, 256u);
      return p;
    };
    auto* counts = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeFp4TileDesc*>(
        alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeFp4TileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    auto* out_slots = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * H * sizeof(half)));

    const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    const half* sh_c =
        (sh_all != nullptr) ? (sh_all + static_cast<size_t>(m0) * H) : nullptr;
    const half* shg_c = (shg_all != nullptr) ? (shg_all + m0) : nullptr;
    half* out_c = out_all + static_cast<size_t>(m0) * H;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                    cu_stream);
    moe_fp4_count_experts_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_fp4_build_tiles_sm75_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, tiles, num_tiles_dev, E, tile_rows);
    moe_fp4_scatter_perm_sm75_kernel<<<static_cast<unsigned>(ceil_div(S, 256)),
                                       256, 0, cu_stream>>>(ids_c, cursors,
                                                            perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_nvfp4_grouped_plan_sm75");
    if (st != ONECAT_OK) return st;

    auto run_pair = [&]<bool kRaw, int kBm, bool kS6>() -> OnecatStatus {
      const dim3 g13(static_cast<unsigned>(ceil_div(I, kBm >= 32 ? 32 : 64)),
                     static_cast<unsigned>(max_tiles));
      const dim3 g2(static_cast<unsigned>(ceil_div(H, kBm >= 32 ? 64 : 128)),
                    static_cast<unsigned>(max_tiles));
      moe_fp4_qpn2_tc_w13_sm75_kernel<kRaw, kBm, false, kS6>
          <<<g13, 128, 0, cu_stream>>>(
              x_c, desc->w13_codes,
              static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
              desc->w13_global_scale_host, perm, tiles, num_tiles_dev,
              inter_sorted, I, H, K, desc->swiglu_limit, desc->activation);
      OnecatStatus s1 = check_kernel_launch("moe_nvfp4_grouped_w13_tc_sm75");
      if (s1 != ONECAT_OK) return s1;
      moe_fp4_qpn2_tc_sm75_kernel<false, kRaw, kBm, false, false, kS6>
          <<<g2, 128, 0, cu_stream>>>(
              inter_sorted, desc->w2_codes,
              static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
              desc->w2_global_scale_host, perm, tiles, num_tiles_dev, out_slots,
              H, I, K, 0.0f);
      return check_kernel_launch("moe_nvfp4_grouped_w2_tc_sm75");
    };

    if (rows64) {
      st = launch_nvfp4_rows64_w13(*desc, x_c, inter_sorted, perm, tiles,
                                   num_tiles_dev, max_tiles,
                                   /*skip_empty_blocks=*/!many_rows, cu_stream);
      if (st != ONECAT_OK) return st;
      st = launch_nvfp4_rows64_w2(*desc, inter_sorted, out_slots, perm, tiles,
                                  num_tiles_dev, max_tiles, cu_stream);
    } else if (is_raw) {
      if (bm == 64) {
        st = run_pair.template operator()<true, 64, false>();
      } else if (bm == 32) {
        st = run_pair.template operator()<true, 32, false>();
      } else {
        st = run_pair.template operator()<true, 16, false>();
      }
    } else {
      with_s6(desc->scale_format, [&](auto s6) {
        st = run_pair.template operator()<false, 16, s6()>();
      });
    }
    if (st != ONECAT_OK) return st;

    if (u4_reduce_ok) {
      const dim3 gr(static_cast<unsigned>(ceil_div(H, 1024)),
                    static_cast<unsigned>(mc));
      moe_fp4_scatter_reduce_u4_sm75_kernel<<<gr, 128, 0, cu_stream>>>(
          out_slots, ids_c, wts_c, desc->per_expert_scale, sh_c, shg_c, out_c,
          mc, E, K, H);
    } else {
      const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                    static_cast<unsigned>(mc));
      moe_fp4_scatter_reduce_sm75_kernel<false><<<gr, 128, 0, cu_stream>>>(
          out_slots, ids_c, wts_c, desc->per_expert_scale, sh_c, shg_c, out_c,
          mc, E, K, H);
    }
    st = check_kernel_launch("moe_nvfp4_grouped_reduce_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus launch_moe_nvfp4_softcap_prefill_tc(
    const OnecatMoeNvfp4SoftcapDesc* desc, cudaStream_t cu_stream) {
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t K = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  if (M < 12 || E <= 0 || E > 1024 || K <= 0 || (H % 32) != 0 ||
      (I % 32) != 0 || desc->workspace == nullptr ||
      desc->layout != ONECAT_LAYOUT_NVFP4_RAW ||
      (reinterpret_cast<uintptr_t>(desc->hidden_states) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(desc->output) & 3u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(E) * 8u + 256u, 256u) +
      align_up_size(static_cast<size_t>(E) * sizeof(MoeFp4TileDesc) + 256u,
                    256u);
  const size_t per_tok_bytes =
      static_cast<size_t>(K) *
      (2u * static_cast<size_t>(I) + 2u * static_cast<size_t>(H) + 16u);
  if (desc->workspace_bytes < meta_fixed + per_tok_bytes * 12u + 4096u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M),
      (desc->workspace_bytes - meta_fixed - 4096u) / per_tok_bytes));
  if (max_chunk < 12) return ONECAT_ERR_UNSUPPORTED;

  uint8_t* ws_base = static_cast<uint8_t*>(desc->workspace);
  const half* x_all = static_cast<const half*>(desc->hidden_states);
  half* out_all = static_cast<half*>(desc->output);
  const bool u4_reduce_ok =
      ((reinterpret_cast<uintptr_t>(desc->output) & 15u) == 0u);

  for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, M - m0);
    const int32_t S = mc * K;
    const int32_t bm = (S / E >= 24) ? 64 : ((S / E >= 10) ? 32 : 16);
    const int32_t max_tiles = (S + bm - 1) / bm + E;
    const int32_t bn_w13 = (bm >= 32) ? 32 : 64;
    const int32_t bn_w2 = (bm >= 32) ? 64 : 128;

    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ws_base + off;
      off = align_up_size(off + bytes, 256u);
      return p;
    };
    auto* counts = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeFp4TileDesc*>(
        alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeFp4TileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    auto* out_slots = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * H * sizeof(half)));

    const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    half* out_c = out_all + static_cast<size_t>(m0) * H;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                    cu_stream);
    moe_fp4_count_experts_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_fp4_build_tiles_sm75_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, tiles, num_tiles_dev, E, bm);
    moe_fp4_scatter_perm_sm75_kernel<<<static_cast<unsigned>(ceil_div(S, 256)),
                                       256, 0, cu_stream>>>(ids_c, cursors,
                                                            perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_nvfp4_softcap_plan_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, bn_w13)),
                   static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, bn_w2)),
                  static_cast<unsigned>(max_tiles));

    auto run_pair = [&]<int kBm>() -> OnecatStatus {
      moe_fp4_qpn2_tc_w13_sm75_kernel<true, kBm, true>
          <<<g13, 128, 0, cu_stream>>>(
              x_c, desc->w13_codes,
              static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
              desc->w13_global_scale_host, perm, tiles, num_tiles_dev,
              inter_sorted, I, H, K, desc->gate_softcap, ONECAT_MOE_ACT_SWIGLU,
              desc->up_softcap);
      OnecatStatus s1 = check_kernel_launch("moe_nvfp4_softcap_w13_tc_sm75");
      if (s1 != ONECAT_OK) return s1;
      moe_fp4_qpn2_tc_sm75_kernel<false, true, kBm, false, false>
          <<<g2, 128, 0, cu_stream>>>(
              inter_sorted, desc->w2_codes,
              static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
              desc->w2_global_scale_host, perm, tiles, num_tiles_dev, out_slots,
              H, I, K, 0.0f);
      return check_kernel_launch("moe_nvfp4_softcap_w2_tc_sm75");
    };

    if (bm == 64) {
      st = run_pair.template operator()<64>();
    } else if (bm == 32) {
      st = run_pair.template operator()<32>();
    } else {
      st = run_pair.template operator()<16>();
    }
    if (st != ONECAT_OK) return st;

    if (u4_reduce_ok) {
      const dim3 gr(static_cast<unsigned>(ceil_div(H, 1024)),
                    static_cast<unsigned>(mc));
      moe_fp4_scatter_reduce_u4_sm75_kernel<<<gr, 128, 0, cu_stream>>>(
          out_slots, ids_c, wts_c, nullptr, nullptr, nullptr, out_c, mc, E, K,
          H);
    } else {
      const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                    static_cast<unsigned>(mc));
      moe_fp4_scatter_reduce_sm75_kernel<false><<<gr, 128, 0, cu_stream>>>(
          out_slots, ids_c, wts_c, nullptr, nullptr, nullptr, out_c, mc, E, K,
          H);
    }
    st = check_kernel_launch("moe_nvfp4_softcap_reduce_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}
}  // namespace onecat::sm75::moe_detail

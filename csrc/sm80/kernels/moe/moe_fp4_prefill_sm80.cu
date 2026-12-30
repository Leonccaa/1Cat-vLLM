// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 Grouped TensorCore (mma.m16n8k16) MXFP4/NVFP4 MoE Prefill.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_moe.h"

#include "kernels/common/sm80_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::moe_detail {

namespace {

using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm80::align_up_size;
using onecat::sm80::ceil_div;
using onecat::sm80::check_kernel_launch;
using onecat::sm80::clamp_silu_mul_f32;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4;
using onecat::sm80::fp8_e4m3_to_h2_pow7_fast;
using onecat::sm80::gelu_tanh_f32;
using onecat::sm80::ldmatrix_x4;
using onecat::sm80::mma_m16n8k16_f16;
using onecat::sm80::smem_u32_addr;

struct MoeFp4TileDesc {
  int32_t expert;
  int32_t beg;
  int32_t cnt;
};

static __device__ __forceinline__ uint32_t pack_h2_u32(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ float ue8m0_to_f32_pf(uint8_t e8m0) {
  if (e8m0 == 0u) return 0.0f;
  return __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
}

static __device__ __forceinline__ float clamped_relu2_f32_pf(float x, float limit) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

static __device__ __forceinline__ void dequant_qpn2_pair_u32(
    uint32_t qx, uint32_t qy, half2 sc, uint32_t sh, uint32_t& b0, uint32_t& b1) {
  const uint32_t vx = qx << sh;
  const uint32_t vy = qy << sh;
  const uint32_t hx = (vx & 0x80008000u) | ((vx >> 3) & 0x0E000E00u);
  const uint32_t hy = (vy & 0x80008000u) | ((vy >> 3) & 0x0E000E00u);
  b0 = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&hx), sc));
  b1 = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&hy), sc));
}

__global__ __launch_bounds__(256, 4) void moe_fp4_count_experts_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ counts,
    int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(ids + idx);
    if (e >= 0 && e < num_experts) atomicAdd(counts + e, 1);
  }
}

__global__ __launch_bounds__(256, 2) void moe_fp4_build_tiles_kernel(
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

__global__ __launch_bounds__(256, 4) void moe_fp4_scatter_perm_kernel(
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
// Grouped TensorCore MXFP4 / NVFP4 QPN2 Linear (W1+ReLU^2 or W2)
//   BM=64 (2 M-warps x 2 N-warps) or BM=16 (1 M-warp x 4 N-warps? No: BN=64
//   with 2 N-warps each owning 1 QPN2 32-col tile -> for BM=16 use 2 warps?
//   Better: always 4 warps = 128 threads:
//     BM=64: 2 M-warps (32 rows = 2 m16) x 2 N-warps (32 cols = 1 QPN2 tile)
//     BM=32: 2 M-warps (16 rows = 1 m16) x 2 N-warps (32 cols = 1 QPN2 tile)
//     BM=16: 1 M-warp  (16 rows = 1 m16) x 4 N-warps (32 cols each -> BN=128)
//   Exact per-column UE8M0 FP32 scaling (IS_MXFP4) -> zero overflow, zero spill!
// ============================================================================
template <bool IS_MXFP4, int kBM, bool IS_W1, bool OUT_FP32>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4) void moe_fp4_qpn2_tc_sm80_kernel(
    const half* __restrict__ a_in, const uint2* __restrict__ w_qcodes,
    const uint8_t* __restrict__ w_qscales, const float* __restrict__ w_gscales,
    float gscale_host, const int32_t* __restrict__ perm,
    const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, void* __restrict__ out_ptr,
    int32_t n_dim, int32_t k_dim, int32_t top_k, float clamp_limit) {
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;  // 40 halves = 80 B (16B aligned, bank-free)
  constexpr int kMw = (kBM >= 32) ? 2 : 1;
  constexpr int kNw = 4 / kMw;       // 2 for BM=64/32 (BN=64), 4 for BM=16 (BN=128)
  constexpr int kBN = kNw * 32;
  constexpr int kMTiles = (kBM / kMw) / 16;  // 2 for BM=64, 1 for BM=32/16

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeFp4TileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  if (n_base >= n_dim) return;

  __shared__ half s_A[2][kBM * kStride];
  __shared__ half s_B[2][(kBM >= 32 ? 64 : 1) * kStride];
  __shared__ float s_sc[2][kBM >= 32 ? 64 : 1];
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
      w_qcodes + (static_cast<size_t>(e) * n_tiles + qpn_tile) * g16_cnt * 32u + lane;
  const uint8_t* es =
      w_qscales +
      (static_cast<size_t>(e) * n_tiles + qpn_tile) *
          (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
      lane;

  auto load_A_stage = [&](int32_t g32, int32_t stage) {
    half* dst_base = s_A[stage];
    const int32_t k_base = g32 << 5;
    constexpr int kVecsPerRow = kBK / 8;  // 4
    constexpr int kTotalVecs = kBM * kVecsPerRow;
#pragma unroll
    for (int v = tid; v < kTotalVecs; v += 128) {
      const int32_t r = v >> 2;
      const int32_t c8 = v & 3;
      const bool ok = (r < cnt);
      const int32_t src_row = IS_W1 ? s_row_idx[r] : (beg + r);
      const half* gptr =
          ok ? (a_in + static_cast<size_t>(src_row) * k_dim + k_base + c8 * 8) : a_in;
      cp_async16_cg_zfill(dst_base + r * kStride + c8 * 8, gptr, ok);
    }
    cp_async_commit();
  };

  float acc[kMTiles][4][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      acc[mi][cb][0] = 0.f; acc[mi][cb][1] = 0.f; acc[mi][cb][2] = 0.f; acc[mi][cb][3] = 0.f;
    }
  }

  const half2 h_pow14 = __float2half2_rn(16384.0f);

  if constexpr (kBM >= 32) {
    // Cooperative 128-thread SMEM weight dequant (ZERO __shfl_sync, 1 barrier/K32, 0 bank conflicts!)
    const int32_t b_nt = warp >> 1;
    const int32_t b_gs = warp & 1;
    const int32_t b_qt = (n_base >> 5) + b_nt;
    const bool b_ok = (b_qt * 32 < n_dim);
    const int32_t b_col_loc = b_nt * 32 + qpn2_col_from_lane(lane);
    const uint2* b_ec =
        w_qcodes + (static_cast<size_t>(e) * n_tiles + b_qt) * g16_cnt * 32u + lane;
    const uint8_t* b_es =
        w_qscales + (static_cast<size_t>(e) * n_tiles + b_qt) *
                        (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u + lane;
    auto prefetch_B = [&](int32_t g32, uint2& q_o, uint8_t& s_o) {
      if (!b_ok) return;
      const int32_t g16 = g32 * 2 + b_gs;
      q_o = __ldcs(b_ec + static_cast<size_t>(g16) * 32u);
      s_o = __ldg(b_es + static_cast<size_t>(IS_MXFP4 ? g32 : g16) * 32u);
    };
    auto store_B_stage = [&](uint2 q, uint8_t sb, int32_t stage) {
      if (!b_ok) return;
      half2 sc_h;
      if constexpr (IS_MXFP4) {
        sc_h = h_pow14;
        if (b_gs == 0) s_sc[stage][b_col_loc] = ue8m0_to_f32_pf(sb);
      } else {
        const uint32_t su = fp8_e4m3_to_h2_pow7_fast(sb);
        sc_h = *reinterpret_cast<const half2*>(&su);
      }
      half* dst = &s_B[stage][b_col_loc * kStride + b_gs * 16];
      *reinterpret_cast<uint4*>(dst) = dequant_e2m1x8_qpn2_prmt_u4(q.x, sc_h);
      *reinterpret_cast<uint4*>(dst + 8) =
          dequant_e2m1x8_qpn2_prmt_u4(q.y, sc_h);
    };

    const int32_t a_r_loc = lane & 15;
    const int32_t a_c_loc = (lane >> 4) << 3;
    const int32_t b_r_loc = ((lane >> 4) << 3) + (lane & 7);
    const int32_t b_c_loc = ((lane >> 3) & 1) << 3;

    uint2 qp = make_uint2(0u, 0u);
    uint8_t sp = 0u;
    load_A_stage(0, 0);
    prefetch_B(0, qp, sp);
    store_B_stage(qp, sp, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int32_t g32 = 0; g32 < g32_cnt; ++g32) {
      const int32_t cur = g32 & 1;
      const int32_t nxt = cur ^ 1;
      const bool has_nxt = (g32 + 1 < g32_cnt);
      if (has_nxt) {
        load_A_stage(g32 + 1, nxt);
        prefetch_B(g32 + 1, qp, sp);
      }

      if (n_valid) {
        const half* a_smem = s_A[cur];
        const half* b_smem = s_B[cur];
        uint4 av0[kMTiles], av1[kMTiles];
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int32_t ar = mw * (kMTiles * 16) + mi * 16 + a_r_loc;
          av0[mi] = ldmatrix_x4<false>(
              smem_u32_addr(a_smem + ar * kStride + a_c_loc));
          av1[mi] = ldmatrix_x4<false>(
              smem_u32_addr(a_smem + ar * kStride + 16 + a_c_loc));
        }
#pragma unroll
        for (int cb = 0; cb < 4; cb += 2) {
          const int32_t br = nw * 32 + cb * 8 + b_r_loc;
          const uint4 bv0 = ldmatrix_x4<false>(
              smem_u32_addr(b_smem + br * kStride + b_c_loc));
          const uint4 bv1 = ldmatrix_x4<false>(
              smem_u32_addr(b_smem + br * kStride + 16 + b_c_loc));
          if constexpr (IS_MXFP4) {
            const float sc0_0 = s_sc[cur][nw * 32 + cb * 8 + 2 * t_id];
            const float sc0_1 = s_sc[cur][nw * 32 + cb * 8 + 2 * t_id + 1];
            const float sc1_0 = s_sc[cur][nw * 32 + (cb + 1) * 8 + 2 * t_id];
            const float sc1_1 = s_sc[cur][nw * 32 + (cb + 1) * 8 + 2 * t_id + 1];
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
              float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
              mma_m16n8k16_f16(t0, t1, t2, t3, av0[mi].x, av0[mi].y, av0[mi].z, av0[mi].w, bv0.x, bv0.y);
              mma_m16n8k16_f16(t0, t1, t2, t3, av1[mi].x, av1[mi].y, av1[mi].z, av1[mi].w, bv1.x, bv1.y);
              acc[mi][cb][0] = fmaf(t0, sc0_0, acc[mi][cb][0]);
              acc[mi][cb][1] = fmaf(t1, sc0_1, acc[mi][cb][1]);
              acc[mi][cb][2] = fmaf(t2, sc0_0, acc[mi][cb][2]);
              acc[mi][cb][3] = fmaf(t3, sc0_1, acc[mi][cb][3]);
              float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
              mma_m16n8k16_f16(u0, u1, u2, u3, av0[mi].x, av0[mi].y, av0[mi].z, av0[mi].w, bv0.z, bv0.w);
              mma_m16n8k16_f16(u0, u1, u2, u3, av1[mi].x, av1[mi].y, av1[mi].z, av1[mi].w, bv1.z, bv1.w);
              acc[mi][cb + 1][0] = fmaf(u0, sc1_0, acc[mi][cb + 1][0]);
              acc[mi][cb + 1][1] = fmaf(u1, sc1_1, acc[mi][cb + 1][1]);
              acc[mi][cb + 1][2] = fmaf(u2, sc1_0, acc[mi][cb + 1][2]);
              acc[mi][cb + 1][3] = fmaf(u3, sc1_1, acc[mi][cb + 1][3]);
            }
          } else {
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
              mma_m16n8k16_f16(acc[mi][cb][0], acc[mi][cb][1], acc[mi][cb][2], acc[mi][cb][3],
                               av0[mi].x, av0[mi].y, av0[mi].z, av0[mi].w, bv0.x, bv0.y);
              mma_m16n8k16_f16(acc[mi][cb][0], acc[mi][cb][1], acc[mi][cb][2], acc[mi][cb][3],
                               av1[mi].x, av1[mi].y, av1[mi].z, av1[mi].w, bv1.x, bv1.y);
              mma_m16n8k16_f16(acc[mi][cb + 1][0], acc[mi][cb + 1][1], acc[mi][cb + 1][2], acc[mi][cb + 1][3],
                               av0[mi].x, av0[mi].y, av0[mi].z, av0[mi].w, bv0.z, bv0.w);
              mma_m16n8k16_f16(acc[mi][cb + 1][0], acc[mi][cb + 1][1], acc[mi][cb + 1][2], acc[mi][cb + 1][3],
                               av1[mi].x, av1[mi].y, av1[mi].z, av1[mi].w, bv1.z, bv1.w);
            }
          }
        }
      }
      if (has_nxt) {
        store_B_stage(qp, sp, nxt);
        cp_async_wait<0>();
        __syncthreads();
      }
    }
  } else {
  load_A_stage(0, 0);

  for (int32_t g32 = 0; g32 < g32_cnt; ++g32) {
    const int32_t cur_stage = g32 & 1;
    if (g32 + 1 < g32_cnt) {
      load_A_stage(g32 + 1, cur_stage ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (n_valid) {
      const half* a_smem = s_A[cur_stage];
      const int32_t g0 = g32 * 2;
      const uint2 q0 = __ldcs(ec + static_cast<size_t>(g0) * 32u);
      const uint2 q1 = __ldcs(ec + static_cast<size_t>(g0 + 1) * 32u);

      if constexpr (IS_MXFP4) {
        const float sc_lane = ue8m0_to_f32_pf(__ldg(es + static_cast<size_t>(g32) * 32u));
        // Load A for both k16 halves into registers for kMTiles
        uint32_t a0_0[kMTiles], a1_0[kMTiles], a2_0[kMTiles], a3_0[kMTiles];
        uint32_t a0_1[kMTiles], a1_1[kMTiles], a2_1[kMTiles], a3_1[kMTiles];
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
          const int32_t r1 = r0 + 8;
          a0_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 2 * t_id);
          a1_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 2 * t_id);
          a2_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 2 * t_id + 8);
          a3_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 2 * t_id + 8);
          a0_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 16 + 2 * t_id);
          a1_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 16 + 2 * t_id);
          a2_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 16 + 2 * t_id + 8);
          a3_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 16 + 2 * t_id + 8);
        }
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
          const float sc_c0 =
              __shfl_sync(0xffffffffu, sc_lane, qpn2_lane_from_col(cb * 8 + 2 * t_id));
          const float sc_c1 =
              __shfl_sync(0xffffffffu, sc_lane, qpn2_lane_from_col(cb * 8 + 2 * t_id + 1));
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
            mma_m16n8k16_f16(t0, t1, t2, t3, a0_0[mi], a1_0[mi], a2_0[mi], a3_0[mi], b0_0, b1_0);
            mma_m16n8k16_f16(t0, t1, t2, t3, a0_1[mi], a1_1[mi], a2_1[mi], a3_1[mi], b0_1, b1_1);
            acc[mi][cb][0] = fmaf(t0, sc_c0, acc[mi][cb][0]);
            acc[mi][cb][1] = fmaf(t1, sc_c1, acc[mi][cb][1]);
            acc[mi][cb][2] = fmaf(t2, sc_c0, acc[mi][cb][2]);
            acc[mi][cb][3] = fmaf(t3, sc_c1, acc[mi][cb][3]);
          }
        }
      } else {
        const uint32_t sc0_u =
            fp8_e4m3_to_h2_pow7_fast(__ldg(es + static_cast<size_t>(g0) * 32u));
        const uint32_t sc1_u =
            fp8_e4m3_to_h2_pow7_fast(__ldg(es + static_cast<size_t>(g0 + 1) * 32u));
        uint32_t a0_0[kMTiles], a1_0[kMTiles], a2_0[kMTiles], a3_0[kMTiles];
        uint32_t a0_1[kMTiles], a1_1[kMTiles], a2_1[kMTiles], a3_1[kMTiles];
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
          const int32_t r1 = r0 + 8;
          a0_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 2 * t_id);
          a1_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 2 * t_id);
          a2_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 2 * t_id + 8);
          a3_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 2 * t_id + 8);
          a0_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 16 + 2 * t_id);
          a1_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 16 + 2 * t_id);
          a2_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 16 + 2 * t_id + 8);
          a3_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 16 + 2 * t_id + 8);
        }
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int sl = qpn2_lane_from_col(cb * 8 + g_id);
          const uint32_t q0x = __shfl_sync(0xffffffffu, q0.x, sl);
          const uint32_t q0y = __shfl_sync(0xffffffffu, q0.y, sl);
          const uint32_t s0  = __shfl_sync(0xffffffffu, sc0_u, sl);
          const uint32_t q1x = __shfl_sync(0xffffffffu, q1.x, sl);
          const uint32_t q1y = __shfl_sync(0xffffffffu, q1.y, sl);
          const uint32_t s1  = __shfl_sync(0xffffffffu, sc1_u, sl);
          uint32_t b0_0, b1_0, b0_1, b1_1;
          dequant_qpn2_pair_u32(q0x, q0y, *reinterpret_cast<const half2*>(&s0), sh, b0_0, b1_0);
          dequant_qpn2_pair_u32(q1x, q1y, *reinterpret_cast<const half2*>(&s1), sh, b0_1, b1_1);
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            mma_m16n8k16_f16(acc[mi][cb][0], acc[mi][cb][1], acc[mi][cb][2], acc[mi][cb][3],
                             a0_0[mi], a1_0[mi], a2_0[mi], a3_0[mi], b0_0, b1_0);
            mma_m16n8k16_f16(acc[mi][cb][0], acc[mi][cb][1], acc[mi][cb][2], acc[mi][cb][3],
                             a0_1[mi], a1_1[mi], a2_1[mi], a3_1[mi], b0_1, b1_1);
          }
        }
      }
    }
    __syncthreads();
  }
  }

  if (!n_valid) return;

  const float gs = (w_gscales != nullptr) ? __ldg(w_gscales + e) : gscale_host;
  // For IS_MXFP4, h_pow14 already applied 16384.0f -> final multiplier is just gs!
  // For NVFP4, pow7 applied 128.0f -> final multiplier is gs * 128.0f.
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
          const half h0 = __float2half(clamped_relu2_f32_pf(acc[mi][cb][0] * mult, clamp_limit));
          const half h1 = __float2half(clamped_relu2_f32_pf(acc[mi][cb][1] * mult, clamp_limit));
          *reinterpret_cast<half2*>(out_h + static_cast<size_t>(dst0) * n_dim + col) =
              __halves2half2(h0, h1);
        }
        if (dst1 >= 0) {
          const half h2 = __float2half(clamped_relu2_f32_pf(acc[mi][cb][2] * mult, clamp_limit));
          const half h3 = __float2half(clamped_relu2_f32_pf(acc[mi][cb][3] * mult, clamp_limit));
          *reinterpret_cast<half2*>(out_h + static_cast<size_t>(dst1) * n_dim + col) =
              __halves2half2(h2, h3);
        }
      } else if constexpr (OUT_FP32) {
        auto* out_f = static_cast<float*>(out_ptr);
        if (dst0 >= 0) {
          out_f[static_cast<size_t>(dst0) * n_dim + col + 0] = acc[mi][cb][0] * mult;
          out_f[static_cast<size_t>(dst0) * n_dim + col + 1] = acc[mi][cb][1] * mult;
        }
        if (dst1 >= 0) {
          out_f[static_cast<size_t>(dst1) * n_dim + col + 0] = acc[mi][cb][2] * mult;
          out_f[static_cast<size_t>(dst1) * n_dim + col + 1] = acc[mi][cb][3] * mult;
        }
      } else {
        auto* out_h = static_cast<half*>(out_ptr);
        if (dst0 >= 0) {
          *reinterpret_cast<half2*>(out_h + static_cast<size_t>(dst0) * n_dim + col) =
              __halves2half2(__float2half(acc[mi][cb][0] * mult), __float2half(acc[mi][cb][1] * mult));
        }
        if (dst1 >= 0) {
          *reinterpret_cast<half2*>(out_h + static_cast<size_t>(dst1) * n_dim + col) =
              __halves2half2(__float2half(acc[mi][cb][2] * mult), __float2half(acc[mi][cb][3] * mult));
        }
      }
    }
  }
}

// ============================================================================
// Grouped TensorCore NVFP4 / MXFP4 QPN2 W13 + SwiGLU/GeGLU Kernel
//   BM=64: 4 M-warps (16 rows each, kMTiles=1) x 1 N-warp (32 gate + 32 up cols)
//   BM=32: 2 M-warps (16 rows each, kMTiles=1) x 2 N-warps (64 gate + 64 up cols)
//   BM=16: 1 M-warp  (16 rows,       kMTiles=1) x 4 N-warps (128 gate + 128 up cols)
// Always kMTiles == 1 -> ONLY 32 FP32 acc regs total -> <= 128 regs, 4 CTAs/SM!
// ============================================================================
template <bool IS_MXFP4, int kBM>
__global__ __launch_bounds__(128, 4) void moe_fp4_qpn2_w13_tc_sm80_kernel(
    const half* __restrict__ a_in, const uint2* __restrict__ w13_qcodes,
    const uint8_t* __restrict__ w13_qscales, const float* __restrict__ w13_gscales,
    float gscale_host, const int32_t* __restrict__ perm,
    const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t inter_size, int32_t hidden_size, int32_t top_k, float swiglu_limit,
    OnecatMoeActivation act) {
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;
  constexpr int kMw = (kBM >= 32) ? 2 : 1;   // 2 (BM=64/32), 1 (BM=16)
  constexpr int kNw = 4 / kMw;               // 2 (BM=64/32), 4 (BM=16)
  constexpr int kBN = kNw * 32;              // 64 (BM=64/32) or 128 (BM=16)
  constexpr int kMTiles = (kBM / kMw) / 16;  // 2 (BM=64), 1 (BM=32/16)

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeFp4TileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  if (n_base >= inter_size) return;

  __shared__ half s_A[2][kBM * kStride];
  __shared__ half s_Bg[2][(kBM >= 32 ? 64 : 1) * kStride];
  __shared__ half s_Bu[2][(kBM >= 32 ? 64 : 1) * kStride];
  __shared__ float s_scg[2][kBM >= 32 ? 64 : 1];
  __shared__ float s_scu[2][kBM >= 32 ? 64 : 1];
  __shared__ int32_t s_tok[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int32_t mw = warp / kNw;
  const int32_t nw = warp % kNw;

  if (tid < kBM) {
    s_tok[tid] = (tid < cnt) ? (__ldg(perm + beg + tid) / top_k) : -1;
  }
  __syncthreads();

  const int32_t qpn_tile = (n_base >> 5) + nw;
  const bool n_valid = (qpn_tile * 32 < inter_size);
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t g32_cnt = hidden_size >> 5;
  const int32_t n_tiles_inter = inter_size >> 5;
  const int32_t n_tiles_full = 2 * n_tiles_inter;
  const size_t code_tile_stride = static_cast<size_t>(g16_cnt) * 32u;
  const size_t scale_tile_stride =
      static_cast<size_t>(IS_MXFP4 ? g32_cnt : g16_cnt) * 32u;

  auto load_A_stage = [&](int32_t g32, int32_t stage) {
    half* dst_base = s_A[stage];
    const int32_t k_base = g32 << 5;
    constexpr int kTotalVecs = kBM * (kBK / 8);
#pragma unroll
    for (int v = tid; v < kTotalVecs; v += 128) {
      const int32_t r = v >> 2;
      const int32_t c8 = v & 3;
      const int32_t tok = s_tok[r];
      const half* gptr =
          (tok >= 0) ? (a_in + static_cast<size_t>(tok) * hidden_size + k_base + c8 * 8) : a_in;
      cp_async16_cg_zfill(dst_base + r * kStride + c8 * 8, gptr, tok >= 0);
    }
    cp_async_commit();
  };

  float cg[kMTiles][4][4], cu[kMTiles][4][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      cg[mi][cb][0] = 0.f; cg[mi][cb][1] = 0.f; cg[mi][cb][2] = 0.f; cg[mi][cb][3] = 0.f;
      cu[mi][cb][0] = 0.f; cu[mi][cb][1] = 0.f; cu[mi][cb][2] = 0.f; cu[mi][cb][3] = 0.f;
    }
  }

  const half2 h_pow14 = __float2half2_rn(16384.0f);

  if constexpr (kBM >= 32) {
    // Cooperative 128-thread SMEM weight dequant for gate+up (ZERO __shfl_sync, 1 barrier/K32!)
    const int32_t b_nt = warp >> 1;
    const int32_t b_gs = warp & 1;
    const int32_t b_qt = (n_base >> 5) + b_nt;
    const bool b_ok = (b_qt * 32 < inter_size);
    const int32_t b_col_loc = b_nt * 32 + qpn2_col_from_lane(lane);
    const size_t b_code_off =
        (static_cast<size_t>(e) * n_tiles_full + b_qt) * code_tile_stride + lane;
    const size_t b_scale_off =
        (static_cast<size_t>(e) * n_tiles_full + b_qt) * scale_tile_stride + lane;

    auto prefetch_B13 = [&](int32_t g32, uint2& qg_o, uint8_t& sg_o, uint2& qu_o, uint8_t& su_o) {
      if (!b_ok) return;
      const int32_t g16 = g32 * 2 + b_gs;
      const size_t coff = b_code_off + static_cast<size_t>(g16) * 32u;
      const size_t soff = b_scale_off + static_cast<size_t>(IS_MXFP4 ? g32 : g16) * 32u;
      qg_o = __ldcs(w13_qcodes + coff);
      qu_o = __ldcs(w13_qcodes + coff + static_cast<size_t>(n_tiles_inter) * code_tile_stride);
      sg_o = __ldg(w13_qscales + soff);
      su_o = __ldg(w13_qscales + soff + static_cast<size_t>(n_tiles_inter) * scale_tile_stride);
    };
    auto store_B13_stage = [&](uint2 qg, uint8_t sg, uint2 qu, uint8_t su, int32_t stage) {
      if (!b_ok) return;
      half2 scg_h, scu_h;
      if constexpr (IS_MXFP4) {
        scg_h = h_pow14;
        scu_h = h_pow14;
        if (b_gs == 0) {
          s_scg[stage][b_col_loc] = ue8m0_to_f32_pf(sg);
          s_scu[stage][b_col_loc] = ue8m0_to_f32_pf(su);
        }
      } else {
        const uint32_t sgu = fp8_e4m3_to_h2_pow7_fast(sg);
        const uint32_t suu = fp8_e4m3_to_h2_pow7_fast(su);
        scg_h = *reinterpret_cast<const half2*>(&sgu);
        scu_h = *reinterpret_cast<const half2*>(&suu);
      }
      half* dg = &s_Bg[stage][b_col_loc * kStride + b_gs * 16];
      *reinterpret_cast<uint4*>(dg) = dequant_e2m1x8_qpn2_prmt_u4(qg.x, scg_h);
      *reinterpret_cast<uint4*>(dg + 8) =
          dequant_e2m1x8_qpn2_prmt_u4(qg.y, scg_h);
      half* du = &s_Bu[stage][b_col_loc * kStride + b_gs * 16];
      *reinterpret_cast<uint4*>(du) = dequant_e2m1x8_qpn2_prmt_u4(qu.x, scu_h);
      *reinterpret_cast<uint4*>(du + 8) =
          dequant_e2m1x8_qpn2_prmt_u4(qu.y, scu_h);
    };

    const int32_t a_r_loc = lane & 15;
    const int32_t a_c_loc = (lane >> 4) << 3;
    const int32_t b_r_loc = ((lane >> 4) << 3) + (lane & 7);
    const int32_t b_c_loc = ((lane >> 3) & 1) << 3;

    uint2 qgp = make_uint2(0u, 0u), qup = make_uint2(0u, 0u);
    uint8_t sgp = 0u, sup = 0u;
    load_A_stage(0, 0);
    prefetch_B13(0, qgp, sgp, qup, sup);
    store_B13_stage(qgp, sgp, qup, sup, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int32_t g32 = 0; g32 < g32_cnt; ++g32) {
      const int32_t cur = g32 & 1;
      const int32_t nxt = cur ^ 1;
      const bool has_nxt = (g32 + 1 < g32_cnt);
      if (has_nxt) {
        load_A_stage(g32 + 1, nxt);
        if constexpr (!IS_MXFP4) prefetch_B13(g32 + 1, qgp, sgp, qup, sup);
      }

      if (n_valid) {
        const half* a_smem = s_A[cur];
#pragma unroll 1
        for (int ks = 0; ks < 32; ks += 16) {
          uint4 av[kMTiles];
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            const int32_t ar = mw * (kMTiles * 16) + mi * 16 + a_r_loc;
            av[mi] = ldmatrix_x4<false>(
                smem_u32_addr(a_smem + ar * kStride + ks + a_c_loc));
          }
          auto run_smem_half = [&](const half* b_smem, const float* sc_smem,
                                   float acc_out[kMTiles][4][4]) {
#pragma unroll
            for (int cb = 0; cb < 4; cb += 2) {
              const int32_t br = nw * 32 + cb * 8 + b_r_loc;
              const uint4 bv = ldmatrix_x4<false>(
                  smem_u32_addr(b_smem + br * kStride + ks + b_c_loc));
              if constexpr (IS_MXFP4) {
                const float sc0_0 = sc_smem[nw * 32 + cb * 8 + 2 * t_id];
                const float sc0_1 = sc_smem[nw * 32 + cb * 8 + 2 * t_id + 1];
                const float sc1_0 = sc_smem[nw * 32 + (cb + 1) * 8 + 2 * t_id];
                const float sc1_1 = sc_smem[nw * 32 + (cb + 1) * 8 + 2 * t_id + 1];
#pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi) {
                  float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                  mma_m16n8k16_f16(t0, t1, t2, t3, av[mi].x, av[mi].y, av[mi].z, av[mi].w, bv.x, bv.y);
                  acc_out[mi][cb][0] = fmaf(t0, sc0_0, acc_out[mi][cb][0]);
                  acc_out[mi][cb][1] = fmaf(t1, sc0_1, acc_out[mi][cb][1]);
                  acc_out[mi][cb][2] = fmaf(t2, sc0_0, acc_out[mi][cb][2]);
                  acc_out[mi][cb][3] = fmaf(t3, sc0_1, acc_out[mi][cb][3]);
                  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
                  mma_m16n8k16_f16(u0, u1, u2, u3, av[mi].x, av[mi].y, av[mi].z, av[mi].w, bv.z, bv.w);
                  acc_out[mi][cb + 1][0] = fmaf(u0, sc1_0, acc_out[mi][cb + 1][0]);
                  acc_out[mi][cb + 1][1] = fmaf(u1, sc1_1, acc_out[mi][cb + 1][1]);
                  acc_out[mi][cb + 1][2] = fmaf(u2, sc1_0, acc_out[mi][cb + 1][2]);
                  acc_out[mi][cb + 1][3] = fmaf(u3, sc1_1, acc_out[mi][cb + 1][3]);
                }
              } else {
#pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi) {
                  mma_m16n8k16_f16(acc_out[mi][cb][0], acc_out[mi][cb][1], acc_out[mi][cb][2], acc_out[mi][cb][3],
                                   av[mi].x, av[mi].y, av[mi].z, av[mi].w, bv.x, bv.y);
                  mma_m16n8k16_f16(acc_out[mi][cb + 1][0], acc_out[mi][cb + 1][1], acc_out[mi][cb + 1][2], acc_out[mi][cb + 1][3],
                                   av[mi].x, av[mi].y, av[mi].z, av[mi].w, bv.z, bv.w);
                }
              }
            }
          };
          run_smem_half(s_Bg[cur], s_scg[cur], cg);
          run_smem_half(s_Bu[cur], s_scu[cur], cu);
        }
      }
      if (has_nxt) {
        if constexpr (IS_MXFP4) prefetch_B13(g32 + 1, qgp, sgp, qup, sup);
        store_B13_stage(qgp, sgp, qup, sup, nxt);
        cp_async_wait<0>();
        __syncthreads();
      }
    }
  } else {
  const uint2* ec_g =
      w13_qcodes + (static_cast<size_t>(e) * n_tiles_full + qpn_tile) * code_tile_stride + lane;
  const uint2* ec_u = ec_g + static_cast<size_t>(n_tiles_inter) * code_tile_stride;
  const uint8_t* es_g =
      w13_qscales + (static_cast<size_t>(e) * n_tiles_full + qpn_tile) * scale_tile_stride + lane;
  const uint8_t* es_u = es_g + static_cast<size_t>(n_tiles_inter) * scale_tile_stride;
  load_A_stage(0, 0);

  for (int32_t g32 = 0; g32 < g32_cnt; ++g32) {
    const int32_t cur_stage = g32 & 1;
    if (g32 + 1 < g32_cnt) {
      load_A_stage(g32 + 1, cur_stage ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (n_valid) {
      const half* a_smem = s_A[cur_stage];
      const int32_t g0 = g32 * 2;
      uint32_t a0_0[kMTiles], a1_0[kMTiles], a2_0[kMTiles], a3_0[kMTiles];
      uint32_t a0_1[kMTiles], a1_1[kMTiles], a2_1[kMTiles], a3_1[kMTiles];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
        const int32_t r1 = r0 + 8;
        a0_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 2 * t_id);
        a1_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 2 * t_id);
        a2_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 2 * t_id + 8);
        a3_0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 2 * t_id + 8);
        a0_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 16 + 2 * t_id);
        a1_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 16 + 2 * t_id);
        a2_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + 16 + 2 * t_id + 8);
        a3_1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + 16 + 2 * t_id + 8);
      }

      auto run_half = [&](const uint2* ec, const uint8_t* es, float acc_out[kMTiles][4][4]) {
        const uint2 q0 = __ldcs(ec + static_cast<size_t>(g0) * 32u);
        const uint2 q1 = __ldcs(ec + static_cast<size_t>(g0 + 1) * 32u);
        if constexpr (IS_MXFP4) {
          const float sc_lane = ue8m0_to_f32_pf(__ldg(es + static_cast<size_t>(g32) * 32u));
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
            const float sc_c0 =
                __shfl_sync(0xffffffffu, sc_lane, qpn2_lane_from_col(cb * 8 + 2 * t_id));
            const float sc_c1 =
                __shfl_sync(0xffffffffu, sc_lane, qpn2_lane_from_col(cb * 8 + 2 * t_id + 1));
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
              float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
              mma_m16n8k16_f16(t0, t1, t2, t3, a0_0[mi], a1_0[mi], a2_0[mi], a3_0[mi], b0_0, b1_0);
              mma_m16n8k16_f16(t0, t1, t2, t3, a0_1[mi], a1_1[mi], a2_1[mi], a3_1[mi], b0_1, b1_1);
              acc_out[mi][cb][0] = fmaf(t0, sc_c0, acc_out[mi][cb][0]);
              acc_out[mi][cb][1] = fmaf(t1, sc_c1, acc_out[mi][cb][1]);
              acc_out[mi][cb][2] = fmaf(t2, sc_c0, acc_out[mi][cb][2]);
              acc_out[mi][cb][3] = fmaf(t3, sc_c1, acc_out[mi][cb][3]);
            }
          }
        } else {
          const uint32_t sc0_u =
              fp8_e4m3_to_h2_pow7_fast(__ldg(es + static_cast<size_t>(g0) * 32u));
          const uint32_t sc1_u =
              fp8_e4m3_to_h2_pow7_fast(__ldg(es + static_cast<size_t>(g0 + 1) * 32u));
#pragma unroll
          for (int cb = 0; cb < 4; ++cb) {
            const int sl = qpn2_lane_from_col(cb * 8 + g_id);
            const uint32_t q0x = __shfl_sync(0xffffffffu, q0.x, sl);
            const uint32_t q0y = __shfl_sync(0xffffffffu, q0.y, sl);
            const uint32_t s0  = __shfl_sync(0xffffffffu, sc0_u, sl);
            const uint32_t q1x = __shfl_sync(0xffffffffu, q1.x, sl);
            const uint32_t q1y = __shfl_sync(0xffffffffu, q1.y, sl);
            const uint32_t s1  = __shfl_sync(0xffffffffu, sc1_u, sl);
            uint32_t b0_0, b1_0, b0_1, b1_1;
            dequant_qpn2_pair_u32(q0x, q0y, *reinterpret_cast<const half2*>(&s0), sh, b0_0, b1_0);
            dequant_qpn2_pair_u32(q1x, q1y, *reinterpret_cast<const half2*>(&s1), sh, b0_1, b1_1);
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
              mma_m16n8k16_f16(acc_out[mi][cb][0], acc_out[mi][cb][1], acc_out[mi][cb][2], acc_out[mi][cb][3],
                               a0_0[mi], a1_0[mi], a2_0[mi], a3_0[mi], b0_0, b1_0);
              mma_m16n8k16_f16(acc_out[mi][cb][0], acc_out[mi][cb][1], acc_out[mi][cb][2], acc_out[mi][cb][3],
                               a0_1[mi], a1_1[mi], a2_1[mi], a3_1[mi], b0_1, b1_1);
            }
          }
        }
      };

      run_half(ec_g, es_g, cg);
      run_half(ec_u, es_u, cu);
    }
    __syncthreads();
  }
  }

  if (!n_valid) return;
  const float gs = (w13_gscales != nullptr) ? __ldg(w13_gscales + e) : gscale_host;
  const float mult = IS_MXFP4 ? gs : (gs * 128.0f);
  auto act_fn = [&](float g, float u) -> float {
    return (act == ONECAT_MOE_ACT_GEGLU) ? (gelu_tanh_f32(g) * u)
                                         : clamp_silu_mul_f32(g, u, swiglu_limit);
  };
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      const int32_t col = qpn_tile * 32 + cb * 8 + 2 * t_id;
      if (r0 < cnt) {
        const half h0 = __float2half(act_fn(cg[mi][cb][0] * mult, cu[mi][cb][0] * mult));
        const half h1 = __float2half(act_fn(cg[mi][cb][1] * mult, cu[mi][cb][1] * mult));
        *reinterpret_cast<half2*>(
            inter_sorted + static_cast<size_t>(beg + r0) * inter_size + col) =
            __halves2half2(h0, h1);
      }
      if (r1 < cnt) {
        const half h2 = __float2half(act_fn(cg[mi][cb][2] * mult, cu[mi][cb][2] * mult));
        const half h3 = __float2half(act_fn(cg[mi][cb][3] * mult, cu[mi][cb][3] * mult));
        *reinterpret_cast<half2*>(
            inter_sorted + static_cast<size_t>(beg + r1) * inter_size + col) =
            __halves2half2(h2, h3);
      }
    }
  }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(128, 8) void moe_fp4_scatter_reduce_sm80_kernel(
    const void* __restrict__ out_slots, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, void* __restrict__ output,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col2 = static_cast<int32_t>(blockIdx.x) * 128 + threadIdx.x;
  const int32_t col = col2 * 2;
  if (tok >= num_tokens || col >= hidden_size) return;

  float a0 = 0.0f, a1 = 0.0f;
  const int32_t slot0 = tok * top_k;
  if constexpr (OUT_FP32) {
    const auto* sl_f = static_cast<const float*>(out_slots);
    for (int32_t ki = 0; ki < top_k; ++ki) {
      float wt = __ldg(topk_weights + slot0 + ki);
      if (per_expert_scale != nullptr && expert_ids != nullptr) {
        wt *= __ldg(per_expert_scale + __ldg(expert_ids + slot0 + ki));
      }
      const size_t base = static_cast<size_t>(slot0 + ki) * hidden_size + col;
      a0 = fmaf(sl_f[base + 0], wt, a0);
      a1 = fmaf(sl_f[base + 1], wt, a1);
    }
    if (shared_out != nullptr) {
      float sg = 1.0f;
      if (shared_gate_logits != nullptr) {
        const float gl = __half2float(__ldg(shared_gate_logits + tok));
        sg = 1.0f / (1.0f + __expf(-gl));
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
      float wt = __ldg(topk_weights + slot0 + ki);
      if (per_expert_scale != nullptr && expert_ids != nullptr) {
        wt *= __ldg(per_expert_scale + __ldg(expert_ids + slot0 + ki));
      }
      const half2 v = *reinterpret_cast<const half2*>(
          sl_h + static_cast<size_t>(slot0 + ki) * hidden_size + col);
      const float2 vf = __half22float2(v);
      a0 = fmaf(vf.x, wt, a0);
      a1 = fmaf(vf.y, wt, a1);
    }
    if (shared_out != nullptr) {
      float sg = 1.0f;
      if (shared_gate_logits != nullptr) {
        const float gl = __half2float(__ldg(shared_gate_logits + tok));
        sg = 1.0f / (1.0f + __expf(-gl));
      }
      const half2 sv = *reinterpret_cast<const half2*>(
          shared_out + static_cast<size_t>(tok) * hidden_size + col);
      const float2 sf = __half22float2(sv);
      a0 = fmaf(sf.x, sg, a0);
      a1 = fmaf(sf.y, sg, a1);
    }
    *reinterpret_cast<half2*>(
        static_cast<half*>(output) + static_cast<size_t>(tok) * hidden_size + col) =
        __halves2half2(__float2half(a0), __float2half(a1));
  }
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
  if (M <= 8 || E <= 0 || E > 1024 || K <= 0 || (H % 64) != 0 || (I % 64) != 0 ||
      desc->workspace == nullptr || desc->defer_route_sum) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const bool is_mxfp4 = (desc->scale_mode == 0);
  const bool out_fp32 = desc->out_fp32;
  const size_t slot_elem_bytes = out_fp32 ? sizeof(float) : sizeof(half);
  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(E) * 8u + 256u, 256u) +
      align_up_size(static_cast<size_t>(E) * sizeof(MoeFp4TileDesc) + 256u, 256u);
  const size_t per_tok_bytes =
      static_cast<size_t>(K) * (2u * static_cast<size_t>(I) +
                                slot_elem_bytes * static_cast<size_t>(H) + 16u);
  if (desc->workspace_bytes < meta_fixed + per_tok_bytes * 16u + 4096u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t max_chunk = static_cast<int32_t>(
      std::min<size_t>(static_cast<size_t>(M),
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
    auto* counts = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeFp4TileDesc*>(alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeFp4TileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    void* out_slots = alloc_ws(static_cast<size_t>(S) * H * slot_elem_bytes);

    const int32_t* ids_c = ids + static_cast<size_t>(m0) * K;
    const float* wts_c = wts + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    void* out_c = static_cast<uint8_t*>(desc->output) +
                  static_cast<size_t>(m0) * H * slot_elem_bytes;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream);
    moe_fp4_count_experts_kernel<<<static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_fp4_build_tiles_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, tiles, num_tiles_dev, E, bm);
    moe_fp4_scatter_perm_kernel<<<static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, cursors, perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_fp4_prefill_group");
    if (st != ONECAT_OK) return st;

    const dim3 g1(static_cast<unsigned>(ceil_div(I, bn)),
                  static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, bn)),
                  static_cast<unsigned>(max_tiles));

    auto run_pair = [&](auto tag_mx, auto tag_bm, auto tag_f32) -> OnecatStatus {
      constexpr bool kMx = decltype(tag_mx)::value;
      constexpr int kBm = decltype(tag_bm)::value;
      constexpr bool kF32 = decltype(tag_f32)::value;
      auto* k_w1 = moe_fp4_qpn2_tc_sm80_kernel<kMx, kBm, true, false>;
      auto* k_w2 = moe_fp4_qpn2_tc_sm80_kernel<kMx, kBm, false, kF32>;
      if constexpr (kBm >= 32) {
        static bool s_carved = [&]() {
          cudaFuncSetAttribute(
              k_w1, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(
              k_w2, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          return true;
        }();
        (void)s_carved;
      }
      k_w1<<<g1, 128, 0, cu_stream>>>(
          x_c, static_cast<const uint2*>(desc->w1_qcodes),
          static_cast<const uint8_t*>(desc->w1_qscales), desc->w1_gscales, 1.0f,
          perm, tiles, num_tiles_dev, inter_sorted, I, H, K, desc->clamp_limit);
      OnecatStatus s1 = check_kernel_launch("moe_fp4_prefill_w1");
      if (s1 != ONECAT_OK) return s1;
      k_w2<<<g2, 128, 0, cu_stream>>>(
          inter_sorted, static_cast<const uint2*>(desc->w2_qcodes),
          static_cast<const uint8_t*>(desc->w2_qscales), desc->w2_gscales, 1.0f,
          perm, tiles, num_tiles_dev, out_slots, H, I, K, 0.0f);
      return check_kernel_launch("moe_fp4_prefill_w2");
    };

    auto dispatch_bm = [&](auto tag_mx, auto tag_f32) -> OnecatStatus {
      if (bm == 64) return run_pair(tag_mx, std::integral_constant<int, 64>{}, tag_f32);
      if (bm == 32) return run_pair(tag_mx, std::integral_constant<int, 32>{}, tag_f32);
      return run_pair(tag_mx, std::integral_constant<int, 16>{}, tag_f32);
    };

    if (is_mxfp4 && out_fp32) st = dispatch_bm(std::true_type{}, std::true_type{});
    else if (is_mxfp4) st = dispatch_bm(std::true_type{}, std::false_type{});
    else if (out_fp32) st = dispatch_bm(std::false_type{}, std::true_type{});
    else st = dispatch_bm(std::false_type{}, std::false_type{});
    if (st != ONECAT_OK) return st;

    const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                  static_cast<unsigned>(mc));
    if (out_fp32) {
      moe_fp4_scatter_reduce_sm80_kernel<true><<<gr, 128, 0, cu_stream>>>(
          out_slots, nullptr, wts_c, nullptr, nullptr, nullptr, out_c, mc, K, H);
    } else {
      moe_fp4_scatter_reduce_sm80_kernel<false><<<gr, 128, 0, cu_stream>>>(
          out_slots, nullptr, wts_c, nullptr, nullptr, nullptr, out_c, mc, K, H);
    }
    st = check_kernel_launch("moe_fp4_scatter_reduce");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

// Workspace with which the tiled prefill runs `M` tokens in one chunk.
static size_t gated_prefill_bytes(int32_t M, int32_t E, int32_t K, int32_t H, int32_t I,
                                  size_t slot_elem_bytes) {
  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(E) * 8u + 256u, 256u) +
      align_up_size(static_cast<size_t>(E) * sizeof(MoeFp4TileDesc) + 256u, 256u) + 4096u;
  const size_t per_token =
      static_cast<size_t>(K) *
      (2u * static_cast<size_t>(I) + slot_elem_bytes * static_cast<size_t>(H) + 16u);
  return meta_fixed + per_token * static_cast<size_t>(M);
}

size_t nvfp4_grouped_tiled_bytes(int32_t num_tokens, int32_t num_experts, int32_t top_k,
                                 int32_t hidden_size, int32_t intermediate_size) {
  return gated_prefill_bytes(num_tokens, num_experts, top_k, hidden_size, intermediate_size,
                             sizeof(half));
}

template <bool IS_MXFP4, bool OUT_FP32>
static OnecatStatus launch_moe_fp4_gated_prefill_tc_impl(
    const void* hidden_states, const void* w13_codes, const void* w13_scales,
    const float* w13_gscales, float w13_gscale_host, const void* w2_codes,
    const void* w2_scales, const float* w2_gscales, float w2_gscale_host,
    const int32_t* ids, const float* wts, const float* per_expert_scale,
    const void* shared_out, const void* shared_gate_logits, void* output,
    void* workspace, size_t workspace_bytes, int32_t M, int32_t E, int32_t K,
    int32_t H, int32_t I, float swiglu_limit, OnecatMoeActivation act,
    cudaStream_t cu_stream) {
  if (M < 8 || E <= 0 || E > 1024 || K <= 0 || (H % 64) != 0 || (I % 64) != 0 ||
      workspace == nullptr) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t slot_elem_bytes = OUT_FP32 ? sizeof(float) : sizeof(half);
  const size_t fixed_bytes = gated_prefill_bytes(0, E, K, H, I, slot_elem_bytes);
  const size_t per_tok_bytes = gated_prefill_bytes(1, E, K, H, I, slot_elem_bytes) - fixed_bytes;
  if (workspace_bytes < gated_prefill_bytes(8, E, K, H, I, slot_elem_bytes)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M), (workspace_bytes - fixed_bytes) / per_tok_bytes));

  uint8_t* ws_base = static_cast<uint8_t*>(workspace);
  const half* x_all = static_cast<const half*>(hidden_states);
  const half* sh_all = static_cast<const half*>(shared_out);
  const half* shg_all = static_cast<const half*>(shared_gate_logits);

  for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, M - m0);
    const int32_t S = mc * K;
    const int32_t bm = (S / E >= 24) ? 64 : ((S / E >= 12) ? 32 : 16);
    const int32_t max_tiles = (S + bm - 1) / bm + E;
    const int32_t bn_w13 = (bm >= 32) ? 64 : 128;
    const int32_t bn_w2 = (bm >= 32) ? 64 : 128;

    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ws_base + off;
      off = align_up_size(off + bytes, 256u);
      return p;
    };
    auto* counts = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeFp4TileDesc*>(alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeFp4TileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    void* out_slots = alloc_ws(static_cast<size_t>(S) * H * slot_elem_bytes);

    const int32_t* ids_c = ids + static_cast<size_t>(m0) * K;
    const float* wts_c = wts + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    const half* sh_c = (sh_all != nullptr) ? (sh_all + static_cast<size_t>(m0) * H) : nullptr;
    const half* shg_c = (shg_all != nullptr) ? (shg_all + m0) : nullptr;
    void* out_c = static_cast<uint8_t*>(output) + static_cast<size_t>(m0) * H * slot_elem_bytes;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream);
    moe_fp4_count_experts_kernel<<<static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_fp4_build_tiles_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, tiles, num_tiles_dev, E, bm);
    moe_fp4_scatter_perm_kernel<<<static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, cursors, perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_fp4_gated_group");
    if (st != ONECAT_OK) return st;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, bn_w13)),
                   static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, bn_w2)),
                  static_cast<unsigned>(max_tiles));

    auto run_bm = [&](auto tag_bm) -> OnecatStatus {
      constexpr int kBm = decltype(tag_bm)::value;
      auto* k_w13 = moe_fp4_qpn2_w13_tc_sm80_kernel<IS_MXFP4, kBm>;
      auto* k_w2 = moe_fp4_qpn2_tc_sm80_kernel<IS_MXFP4, kBm, false, OUT_FP32>;
      if constexpr (kBm >= 32) {
        static bool s_carved = [&]() {
          cudaFuncSetAttribute(
              k_w13, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          cudaFuncSetAttribute(
              k_w2, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
          return true;
        }();
        (void)s_carved;
      }
      k_w13<<<g13, 128, 0, cu_stream>>>(
          x_c, static_cast<const uint2*>(w13_codes),
          static_cast<const uint8_t*>(w13_scales), w13_gscales, w13_gscale_host,
          perm, tiles, num_tiles_dev, inter_sorted, I, H, K, swiglu_limit, act);
      OnecatStatus s1 = check_kernel_launch("moe_fp4_gated_w13_tc");
      if (s1 != ONECAT_OK) return s1;
      k_w2<<<g2, 128, 0, cu_stream>>>(
          inter_sorted, static_cast<const uint2*>(w2_codes),
          static_cast<const uint8_t*>(w2_scales), w2_gscales, w2_gscale_host,
          perm, tiles, num_tiles_dev, out_slots, H, I, K, 0.0f);
      return check_kernel_launch("moe_fp4_gated_w2_tc");
    };

    if (bm == 64) st = run_bm(std::integral_constant<int, 64>{});
    else if (bm == 32) st = run_bm(std::integral_constant<int, 32>{});
    else st = run_bm(std::integral_constant<int, 16>{});
    if (st != ONECAT_OK) return st;

    const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                  static_cast<unsigned>(mc));
    moe_fp4_scatter_reduce_sm80_kernel<OUT_FP32><<<gr, 128, 0, cu_stream>>>(
        out_slots, ids_c, wts_c, per_expert_scale, sh_c, shg_c, out_c, mc, K, H);
    st = check_kernel_launch("moe_fp4_gated_scatter_reduce");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus launch_moe_nvfp4_grouped_prefill_tc(
    const OnecatMoeNvfp4GroupedDesc* desc, cudaStream_t cu_stream) {
  // Note: SM80 onecat_moe_nvfp4_qpn_prepack always packs pure QPN2 regardless
  // of vec4_interleaved, so both vec4_interleaved=false and true are QPN2!
  if (desc->layout != ONECAT_LAYOUT_NVFP4_QPN2) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  return launch_moe_fp4_gated_prefill_tc_impl<false, false>(
      desc->hidden_states, desc->w13_codes, desc->w13_scales, desc->w13_gscales,
      desc->w13_global_scale_host, desc->w2_codes, desc->w2_scales,
      desc->w2_gscales, desc->w2_global_scale_host, desc->expert_ids,
      desc->expert_weights, desc->per_expert_scale, desc->shared_out,
      desc->shared_gate_logits, desc->output, desc->workspace,
      desc->workspace_bytes, desc->num_tokens, desc->num_experts, desc->top_k,
      desc->hidden_size, desc->intermediate_size, desc->swiglu_limit,
      desc->activation, cu_stream);
}

OnecatStatus launch_moe_mxfp4_swiglu_prefill_tc(
    const OnecatMoeMxfp4ForwardDesc* desc, cudaStream_t cu_stream) {
  return launch_moe_fp4_gated_prefill_tc_impl<true, true>(
      desc->hidden_states, desc->w13_qcodes, desc->w13_qscales, desc->w13_gscales,
      1.0f, desc->w2_qcodes, desc->w2_qscales, desc->w2_gscales, 1.0f,
      desc->expert_ids, desc->expert_weights, nullptr, desc->shared_out_fp16,
      nullptr, desc->output_fp32, desc->workspace, desc->workspace_bytes,
      desc->num_tokens, desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->swiglu_limit, ONECAT_MOE_ACT_SWIGLU,
      cu_stream);
}

}  // namespace onecat::sm80::moe_detail

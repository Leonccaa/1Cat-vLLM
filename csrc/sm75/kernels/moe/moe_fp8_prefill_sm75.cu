// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Grouped TensorCore (mma.m16n8k8 + ldmatrix)
// FP8 QPN8 MoE Prefill with Register-Staged Double-Buffered SMEM.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_moe.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace onecat::sm75::moe_detail {

namespace {

using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::clamp_silu_mul_f32;
using onecat::sm75::fp8x4_to_h2x2_unscaled;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

struct MoeTileDesc {
  int32_t expert;
  int32_t beg;
  int32_t cnt;
};

__global__ __launch_bounds__(256, 4) void moe_fp8_count_experts_sm75_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts,
    int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(topk_ids + idx);
    if (e >= 0 && e < num_experts) {
      atomicAdd(counts + e, 1);
    }
  }
}

__global__ __launch_bounds__(256, 2) void moe_fp8_build_tiles_sm75_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, MoeTileDesc* __restrict__ tiles,
    int32_t* __restrict__ num_tiles_out, int32_t num_experts, int32_t bm) {
  __shared__ int32_t s_cnt[1024];
  __shared__ int32_t s_off[1025];
  __shared__ int32_t s_toff[1025];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t e = tid; e < num_experts; e += 256) {
    s_cnt[e] = counts[e];
  }
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0;
    int32_t tacc = 0;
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
    offsets[e] = off;
    cursors[e] = off;
    const int32_t tb = s_toff[e];
    const int32_t nt = (c + bm - 1) / bm;
    for (int32_t j = 0; j < nt; ++j) {
      const int32_t rem = c - j * bm;
      tiles[tb + j] = MoeTileDesc{e, off + j * bm, (rem < bm) ? rem : bm};
    }
  }
  if (tid == 0) {
    offsets[num_experts] = s_off[num_experts];
  }
}

__global__ __launch_bounds__(256, 4) void moe_fp8_scatter_perm_sm75_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ perm, int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(topk_ids + idx);
    if (e >= 0 && e < num_experts) {
      const int32_t pos = atomicAdd(cursors + e, 1);
      perm[pos] = idx;
    }
  }
}

// ============================================================================
// Grouped Turing TensorCore FP8 QPN8 W13 + SwiGLU (BM=64 or 16, BN_half=32, BK=64)
// 4 warps (128 threads):
//   BM=64: 2 M-warps (32 rows = 2 m16) x 2 N-warps (16 gate + 16 up), 18.7 KiB SMEM
//   BM=16: 1 M-warp  (16 rows = 1 m16) x 4 N-warps (8 gate + 8 up),    4.7 KiB SMEM
// Zero-SMEM weights, register-staged double-buffered A tiles, ldmatrix_x4 +
// mma_m16n8k8_pair_f16_f32, single barrier per K-tile.
// ============================================================================
template <int kBM>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4)
void moe_fp8_qpn8_w13_tc_sm75_kernel(
    const half* __restrict__ x, const uint4* __restrict__ w13_qcodes,
    const half* __restrict__ w13_scales_f16, const int32_t* __restrict__ perm,
    const MoeTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t hidden_size, int32_t inter_size, int32_t top_k,
    float swiglu_limit) {
  constexpr int kBK = 64;
  constexpr int kStride = kBK + 8;  // 72 halves = 144 B (bank-free ldmatrix_x4)
  constexpr int kMw = (kBM == 64) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kMTiles = (kBM / kMw) / 16;   // 2 for BM=64, 1 for BM=16
  constexpr int kNTiles = (32 / kNw) / 8;     // 2 for BM=64, 1 for BM=16
  constexpr int kLoadIters = (kBM * (kBK / 8)) / 128;  // 4 for BM=64, 1 for BM=16

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeTileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_block = static_cast<int32_t>(blockIdx.x);
  const int32_t n_half_base = n_block * 32;
  if (n_half_base >= inter_size) return;

  __shared__ __align__(16) half s_A[2][kBM * kStride];
  __shared__ int32_t s_tok[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t mw = warp / kNw;
  const int32_t nw = warp % kNw;

  if (tid < kBM) {
    s_tok[tid] = (tid < cnt) ? (__ldg(perm + beg + tid) / top_k) : -1;
  }
  __syncthreads();

  const int32_t k_tiles = hidden_size >> 6;
  const int32_t n_full = 2 * inter_size;
  const int32_t n_tiles_inter = inter_size >> 3;
  const size_t exp_q_stride = static_cast<size_t>(n_full >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(n_full, 128);
  const int32_t sc_k = ceil_div(hidden_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;

  const uint4* w_exp = w13_qcodes + static_cast<size_t>(e) * exp_q_stride;
  const half* s_exp = w13_scales_f16 + static_cast<size_t>(e) * exp_s_stride;

  const int32_t warp_nt0 = (n_half_base >> 3) + nw * kNTiles;
  const half* sg_row = s_exp + static_cast<size_t>((warp_nt0 << 3) >> 7) * sc_k;
  const half* su_row =
      s_exp + static_cast<size_t>(((warp_nt0 << 3) + inter_size) >> 7) * sc_k;

  auto prefetch_A_regs = [&](int32_t kt, uint4 reg_a[kLoadIters]) {
    const int32_t k_base = kt << 6;
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      const int32_t r = v >> 3;
      const int32_t c8 = v & 7;
      const int32_t tok = s_tok[r];
      reg_a[it] =
          (tok >= 0)
              ? __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(tok) * hidden_size + k_base +
                    c8 * 8))
              : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto store_A_regs = [&](int32_t stage, const uint4 reg_a[kLoadIters]) {
    half* dst_base = s_A[stage];
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      const int32_t r = v >> 3;
      const int32_t c8 = v & 7;
      *reinterpret_cast<uint4*>(dst_base + r * kStride + c8 * 8) = reg_a[it];
    }
  };

  float cg[kMTiles][kNTiles][4];
  float cu[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      cg[mi][ni][0] = 0.f;
      cg[mi][ni][1] = 0.f;
      cg[mi][ni][2] = 0.f;
      cg[mi][ni][3] = 0.f;
      cu[mi][ni][0] = 0.f;
      cu[mi][ni][1] = 0.f;
      cu[mi][ni][2] = 0.f;
      cu[mi][ni][3] = 0.f;
    }
  }

  // Stage kt = 0 into s_A[0]
  {
    uint4 init_a[kLoadIters];
    prefetch_A_regs(0, init_a);
    store_A_regs(0, init_a);
  }
  __syncthreads();

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const int32_t cur_stage = kt & 1;
    uint4 next_a[kLoadIters];
    if (kt + 1 < k_tiles) {
      prefetch_A_regs(kt + 1, next_a);
    }

    const half* a_smem = s_A[cur_stage];
    const int32_t kb = kt >> 1;
    const float scg = __half2float(__ldg(sg_row + kb));
    const float scu = __half2float(__ldg(su_row + kb));

    // Process 1 N-tile at a time to keep live temp accumulators tiny (lmem==0B).
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t nt = warp_nt0 + ni;
      const uint4 qg = ld_global_cs_u4(
          w_exp + (static_cast<size_t>(nt) * k_tiles + kt) * 32u + lane);
      const uint4 qu = ld_global_cs_u4(
          w_exp + (static_cast<size_t>(nt + n_tiles_inter) * k_tiles + kt) * 32u +
          lane);

      float tg[kMTiles][4];
      float tu[kMTiles][4];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        tg[mi][0] = 0.f;
        tg[mi][1] = 0.f;
        tg[mi][2] = 0.f;
        tg[mi][3] = 0.f;
        tu[mi][0] = 0.f;
        tu[mi][1] = 0.f;
        tu[mi][2] = 0.f;
        tu[mi][3] = 0.f;
      }

#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int32_t k_off = s * 16;
        const uint32_t gw =
            (s == 0) ? qg.x : ((s == 1) ? qg.y : ((s == 2) ? qg.z : qg.w));
        const uint32_t uw =
            (s == 0) ? qu.x : ((s == 1) ? qu.y : ((s == 2) ? qu.z : qu.w));
        uint32_t bg0, bg1, bu0, bu1;
        fp8x4_to_h2x2_unscaled(gw, bg0, bg1);
        fp8x4_to_h2x2_unscaled(uw, bu0, bu1);
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int32_t r = mw * (kMTiles * 16) + mi * 16 + (lane & 15);
          const int32_t c = k_off + ((lane >> 4) << 3);
          const uint4 af =
              ldmatrix_x4<false>(smem_u32_addr(a_smem + r * kStride + c));
          mma_m16n8k8_pair_f16_f32(tg[mi][0], tg[mi][1], tg[mi][2], tg[mi][3],
                                   af.x, af.y, af.z, af.w, bg0, bg1);
          mma_m16n8k8_pair_f16_f32(tu[mi][0], tu[mi][1], tu[mi][2], tu[mi][3],
                                   af.x, af.y, af.z, af.w, bu0, bu1);
        }
      }
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        cg[mi][ni][0] = fmaf(tg[mi][0], scg, cg[mi][ni][0]);
        cg[mi][ni][1] = fmaf(tg[mi][1], scg, cg[mi][ni][1]);
        cg[mi][ni][2] = fmaf(tg[mi][2], scg, cg[mi][ni][2]);
        cg[mi][ni][3] = fmaf(tg[mi][3], scg, cg[mi][ni][3]);
        cu[mi][ni][0] = fmaf(tu[mi][0], scu, cu[mi][ni][0]);
        cu[mi][ni][1] = fmaf(tu[mi][1], scu, cu[mi][ni][1]);
        cu[mi][ni][2] = fmaf(tu[mi][2], scu, cu[mi][ni][2]);
        cu[mi][ni][3] = fmaf(tu[mi][3], scu, cu[mi][ni][3]);
      }
    }

    if (kt + 1 < k_tiles) {
      store_A_regs(cur_stage ^ 1, next_a);
      __syncthreads();
    }
  }

  // Epilogue: Fused SiLU(gate) * up -> coalesced half2 store into inter_sorted
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g;
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t col = ((warp_nt0 + ni) << 3) + 2 * t;
      if (r0 < cnt) {
        const half h0 = __float2half(
            clamp_silu_mul_f32(cg[mi][ni][0], cu[mi][ni][0], swiglu_limit));
        const half h1 = __float2half(
            clamp_silu_mul_f32(cg[mi][ni][1], cu[mi][ni][1], swiglu_limit));
        *reinterpret_cast<half2*>(
            inter_sorted + static_cast<size_t>(beg + r0) * inter_size + col) =
            __halves2half2(h0, h1);
      }
      if (r1 < cnt) {
        const half h2 = __float2half(
            clamp_silu_mul_f32(cg[mi][ni][2], cu[mi][ni][2], swiglu_limit));
        const half h3 = __float2half(
            clamp_silu_mul_f32(cg[mi][ni][3], cu[mi][ni][3], swiglu_limit));
        *reinterpret_cast<half2*>(
            inter_sorted + static_cast<size_t>(beg + r1) * inter_size + col) =
            __halves2half2(h2, h3);
      }
    }
  }
}

// ============================================================================
// Grouped Turing TensorCore FP8 QPN8 W2 (BM=64 or 16, BN=64, BK=64)
// Reads contiguous inter_sorted[beg..beg+cnt], writes out_slots[orig_slot, H].
// ============================================================================
template <int kBM>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4)
void moe_fp8_qpn8_w2_tc_sm75_kernel(
    const half* __restrict__ inter_sorted, const uint4* __restrict__ w2_qcodes,
    const half* __restrict__ w2_scales_f16, const int32_t* __restrict__ perm,
    const MoeTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ out_slots,
    int32_t hidden_size, int32_t inter_size) {
  constexpr int kBK = 64;
  constexpr int kStride = kBK + 8;  // 72 halves = 144 B (bank-free ldmatrix_x4)
  constexpr int kMw = (kBM == 64) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kMTiles = (kBM / kMw) / 16;  // 2 for BM=64, 1 for BM=16
  constexpr int kNTiles = (64 / kNw) / 8;    // 4 for BM=64, 2 for BM=16
  constexpr int kLoadIters = (kBM * (kBK / 8)) / 128;

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeTileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 64;
  if (n_base >= hidden_size) return;

  __shared__ __align__(16) half s_A[2][kBM * kStride];
  __shared__ int32_t s_slot[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t mw = warp / kNw;
  const int32_t nw = warp % kNw;

  if (tid < kBM) {
    s_slot[tid] = (tid < cnt) ? __ldg(perm + beg + tid) : -1;
  }
  __syncthreads();

  const int32_t k_tiles = inter_size >> 6;
  const size_t exp_q_stride =
      static_cast<size_t>(hidden_size >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(hidden_size, 128);
  const int32_t sc_k = ceil_div(inter_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;

  const uint4* w_exp = w2_qcodes + static_cast<size_t>(e) * exp_q_stride;
  const half* s_exp = w2_scales_f16 + static_cast<size_t>(e) * exp_s_stride;

  const int32_t warp_nt0 = (n_base >> 3) + nw * kNTiles;
  const half* s_row = s_exp + static_cast<size_t>((warp_nt0 << 3) >> 7) * sc_k;

  auto prefetch_A_regs = [&](int32_t kt, uint4 reg_a[kLoadIters]) {
    const int32_t k_base = kt << 6;
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      const int32_t r = v >> 3;
      const int32_t c8 = v & 7;
      reg_a[it] =
          (r < cnt)
              ? __ldg(reinterpret_cast<const uint4*>(
                    inter_sorted + static_cast<size_t>(beg + r) * inter_size +
                    k_base + c8 * 8))
              : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto store_A_regs = [&](int32_t stage, const uint4 reg_a[kLoadIters]) {
    half* dst_base = s_A[stage];
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      const int32_t r = v >> 3;
      const int32_t c8 = v & 7;
      *reinterpret_cast<uint4*>(dst_base + r * kStride + c8 * 8) = reg_a[it];
    }
  };

  float acc[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      acc[mi][ni][0] = 0.f;
      acc[mi][ni][1] = 0.f;
      acc[mi][ni][2] = 0.f;
      acc[mi][ni][3] = 0.f;
    }
  }

  {
    uint4 init_a[kLoadIters];
    prefetch_A_regs(0, init_a);
    store_A_regs(0, init_a);
  }
  __syncthreads();

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const int32_t cur_stage = kt & 1;
    uint4 next_a[kLoadIters];
    if (kt + 1 < k_tiles) {
      prefetch_A_regs(kt + 1, next_a);
    }

    const half* a_smem = s_A[cur_stage];
    const float sc = __half2float(__ldg(s_row + (kt >> 1)));

    // Process 2 N-tiles at a time (<= 16 temp floats, zero spill!).
    constexpr int kChunkN = (kNTiles >= 2) ? 2 : 1;
#pragma unroll
    for (int nc = 0; nc < kNTiles; nc += kChunkN) {
      uint4 wv[kChunkN];
#pragma unroll
      for (int ni = 0; ni < kChunkN; ++ni) {
        const int32_t nt = warp_nt0 + nc + ni;
        wv[ni] = ld_global_cs_u4(
            w_exp + (static_cast<size_t>(nt) * k_tiles + kt) * 32u + lane);
      }
      float tmp[kMTiles][kChunkN][4];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kChunkN; ++ni) {
          tmp[mi][ni][0] = 0.f;
          tmp[mi][ni][1] = 0.f;
          tmp[mi][ni][2] = 0.f;
          tmp[mi][ni][3] = 0.f;
        }
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int32_t k_off = s * 16;
        uint4 af[kMTiles];
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int32_t r = mw * (kMTiles * 16) + mi * 16 + (lane & 15);
          const int32_t c = k_off + ((lane >> 4) << 3);
          af[mi] = ldmatrix_x4<false>(smem_u32_addr(a_smem + r * kStride + c));
        }
#pragma unroll
        for (int ni = 0; ni < kChunkN; ++ni) {
          const uint32_t ww =
              (s == 0) ? wv[ni].x
                       : ((s == 1) ? wv[ni].y : ((s == 2) ? wv[ni].z : wv[ni].w));
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(ww, b0, b1);
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            mma_m16n8k8_pair_f16_f32(tmp[mi][ni][0], tmp[mi][ni][1],
                                     tmp[mi][ni][2], tmp[mi][ni][3], af[mi].x,
                                     af[mi].y, af[mi].z, af[mi].w, b0, b1);
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kChunkN; ++ni) {
          acc[mi][nc + ni][0] = fmaf(tmp[mi][ni][0], sc, acc[mi][nc + ni][0]);
          acc[mi][nc + ni][1] = fmaf(tmp[mi][ni][1], sc, acc[mi][nc + ni][1]);
          acc[mi][nc + ni][2] = fmaf(tmp[mi][ni][2], sc, acc[mi][nc + ni][2]);
          acc[mi][nc + ni][3] = fmaf(tmp[mi][ni][3], sc, acc[mi][nc + ni][3]);
        }
      }
    }

    if (kt + 1 < k_tiles) {
      store_A_regs(cur_stage ^ 1, next_a);
      __syncthreads();
    }
  }

  // Write out_slots[orig_slot, col] via half2
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g;
    const int32_t r1 = r0 + 8;
    const int32_t sl0 = (r0 < cnt) ? s_slot[r0] : -1;
    const int32_t sl1 = (r1 < cnt) ? s_slot[r1] : -1;
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t col = ((warp_nt0 + ni) << 3) + 2 * t;
      if (sl0 >= 0) {
        *reinterpret_cast<half2*>(
            out_slots + static_cast<size_t>(sl0) * hidden_size + col) =
            __halves2half2(__float2half(acc[mi][ni][0]),
                           __float2half(acc[mi][ni][1]));
      }
      if (sl1 >= 0) {
        *reinterpret_cast<half2*>(
            out_slots + static_cast<size_t>(sl1) * hidden_size + col) =
            __halves2half2(__float2half(acc[mi][ni][2]),
                           __float2half(acc[mi][ni][3]));
      }
    }
  }
}

// Deterministic zero-atomic token reduction + shared-expert sigmoid gate.
__global__ __launch_bounds__(128, 4) void moe_fp8_scatter_reduce_sm75_kernel(
    const half* __restrict__ out_slots, const float* __restrict__ topk_weights,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, half* __restrict__ output,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col2 = static_cast<int32_t>(blockIdx.x) * 128 + threadIdx.x;
  const int32_t col = col2 * 2;
  if (tok >= num_tokens || col >= hidden_size) return;

  float a0 = 0.0f, a1 = 0.0f;
  const int32_t slot0 = tok * top_k;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    const float wt = __ldg(topk_weights + slot0 + ki);
    const half2 v = *reinterpret_cast<const half2*>(
        out_slots + static_cast<size_t>(slot0 + ki) * hidden_size + col);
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
  *reinterpret_cast<half2*>(output + static_cast<size_t>(tok) * hidden_size +
                            col) =
      __halves2half2(__float2half(a0), __float2half(a1));
}

}  // namespace

OnecatStatus launch_moe_skinny_fp8_prefill_tc(
    const OnecatMoeSkinnyPrefillDesc* desc, cudaStream_t cu_stream) {
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t K = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->inter_size;
  if (M <= 0 || E <= 0 || E > 1024 || K <= 0 || (H % 64) != 0 ||
      (I % 64) != 0 || desc->workspace == nullptr) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(E) * 12u + 256u, 256u) +
      align_up_size(static_cast<size_t>(E) * sizeof(MoeTileDesc) + 256u, 256u);
  const size_t per_tok_bytes =
      static_cast<size_t>(K) *
      (2u * static_cast<size_t>(I) + 2u * static_cast<size_t>(H) + 16u);
  if (desc->workspace_bytes < meta_fixed + per_tok_bytes * 16u + 4096u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M),
      (desc->workspace_bytes - meta_fixed - 4096u) / per_tok_bytes));
  if (max_chunk < 16) return ONECAT_ERR_UNSUPPORTED;

  uint8_t* ws_base = static_cast<uint8_t*>(desc->workspace);
  const half* x_all = static_cast<const half*>(desc->x);
  const half* sh_all = static_cast<const half*>(desc->shared_out);
  const half* shg_all = static_cast<const half*>(desc->shared_gate_logits);
  half* out_all = static_cast<half*>(desc->output);

  for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, M - m0);
    const int32_t S = mc * K;
    const int32_t bm = (S / E >= 24) ? 64 : 16;
    const int32_t max_tiles = (S + bm - 1) / bm + E;

    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ws_base + off;
      off = align_up_size(off + bytes, 256u);
      return p;
    };
    auto* counts = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* offsets = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E + 1) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(
        alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeTileDesc*>(
        alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeTileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    auto* out_slots = reinterpret_cast<half*>(
        alloc_ws(static_cast<size_t>(S) * H * sizeof(half)));

    const int32_t* ids_c = desc->topk_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = desc->topk_weights + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    const half* sh_c =
        (sh_all != nullptr) ? (sh_all + static_cast<size_t>(m0) * H) : nullptr;
    const half* shg_c = (shg_all != nullptr) ? (shg_all + m0) : nullptr;
    half* out_c = out_all + static_cast<size_t>(m0) * H;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                    cu_stream);
    moe_fp8_count_experts_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_fp8_build_tiles_sm75_kernel<<<1, 256, 0, cu_stream>>>(
        counts, offsets, cursors, tiles, num_tiles_dev, E, bm);
    moe_fp8_scatter_perm_sm75_kernel<<<static_cast<unsigned>(ceil_div(S, 256)),
                                       256, 0, cu_stream>>>(ids_c, cursors,
                                                            perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_fp8_prefill_group_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                   static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, 64)),
                  static_cast<unsigned>(max_tiles));
    if (bm == 64) {
      moe_fp8_qpn8_w13_tc_sm75_kernel<64><<<g13, 128, 0, cu_stream>>>(
          x_c, static_cast<const uint4*>(desc->w13_qcodes),
          static_cast<const half*>(desc->w13_scales_f16), perm, tiles,
          num_tiles_dev, inter_sorted, H, I, K, desc->swiglu_limit);
      st = check_kernel_launch("moe_fp8_qpn8_w13_tc64_sm75");
      if (st != ONECAT_OK) return st;
      moe_fp8_qpn8_w2_tc_sm75_kernel<64><<<g2, 128, 0, cu_stream>>>(
          inter_sorted, static_cast<const uint4*>(desc->w2_qcodes),
          static_cast<const half*>(desc->w2_scales_f16), perm, tiles,
          num_tiles_dev, out_slots, H, I);
      st = check_kernel_launch("moe_fp8_qpn8_w2_tc64_sm75");
      if (st != ONECAT_OK) return st;
    } else {
      moe_fp8_qpn8_w13_tc_sm75_kernel<16><<<g13, 128, 0, cu_stream>>>(
          x_c, static_cast<const uint4*>(desc->w13_qcodes),
          static_cast<const half*>(desc->w13_scales_f16), perm, tiles,
          num_tiles_dev, inter_sorted, H, I, K, desc->swiglu_limit);
      st = check_kernel_launch("moe_fp8_qpn8_w13_tc16_sm75");
      if (st != ONECAT_OK) return st;
      moe_fp8_qpn8_w2_tc_sm75_kernel<16><<<g2, 128, 0, cu_stream>>>(
          inter_sorted, static_cast<const uint4*>(desc->w2_qcodes),
          static_cast<const half*>(desc->w2_scales_f16), perm, tiles,
          num_tiles_dev, out_slots, H, I);
      st = check_kernel_launch("moe_fp8_qpn8_w2_tc16_sm75");
      if (st != ONECAT_OK) return st;
    }

    const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                  static_cast<unsigned>(mc));
    moe_fp8_scatter_reduce_sm75_kernel<<<gr, 128, 0, cu_stream>>>(
        out_slots, wts_c, sh_c, shg_c, out_c, mc, K, H);
    st = check_kernel_launch("moe_fp8_scatter_reduce_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm75::moe_detail

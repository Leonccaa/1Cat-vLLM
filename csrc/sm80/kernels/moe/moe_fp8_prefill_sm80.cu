// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 Grouped TensorCore (mma.m16n8k16) FP8 QPN8 MoE Prefill.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_moe.h"

#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace onecat::sm80::moe_detail {

namespace {

using onecat::sm80::align_up_size;
using onecat::sm80::ceil_div;
using onecat::sm80::check_kernel_launch;
using onecat::sm80::clamp_silu_mul_f32;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::fp8x4_to_h2x2_unscaled;
using onecat::sm80::gelu_tanh_f32;
using onecat::sm80::mma_m16n8k16_f16;

struct MoeTileDesc {
  int32_t expert;
  int32_t beg;
  int32_t cnt;
};

__global__ __launch_bounds__(256, 4) void moe_fp8_count_experts_kernel(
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

__global__ __launch_bounds__(256, 2) void moe_fp8_build_tiles_kernel(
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

__global__ __launch_bounds__(256, 4) void moe_fp8_scatter_perm_kernel(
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
// Grouped TensorCore FP8 QPN8 W13 + SwiGLU (BM=64 or BM=16, BN_half=32, BK=64)
// 4 warps (128 threads):
//   BM=64: 2 M-warps (32 rows each = 2 m16) x 2 N-warps (16 gate + 16 up)
//   BM=16: 1 M-warp  (16 rows      = 1 m16) x 4 N-warps (8 gate + 8 up)
// Zero-SMEM weights, double-buffered cp.async A tiles, FP32 block-128 scaling.
// ============================================================================
template <int kBM, bool SCALES_F32>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4) void moe_fp8_qpn8_w13_tc_sm80_kernel(
    const half* __restrict__ x, const uint4* __restrict__ w13_qcodes,
    const void* __restrict__ w13_scales, const int32_t* __restrict__ perm,
    const MoeTileDesc* __restrict__ tiles, const int32_t* __restrict__ num_tiles_ptr,
    half* __restrict__ inter_sorted, int32_t hidden_size, int32_t inter_size,
    int32_t top_k, float swiglu_limit, OnecatMoeActivation act) {
  constexpr int kBK = 64;
  constexpr int kStride = kBK + 8;  // 72 halves = 144 B (16B aligned, bank-free)
  constexpr int kMw = (kBM >= 32) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kMTiles = (kBM / kMw) / 16;  // 2 for BM=64, 1 for BM=32/16
  constexpr int kNTiles = (32 / kNw) / 8;    // 2 for BM=64/32, 1 for BM=16

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeTileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_block = static_cast<int32_t>(blockIdx.x);
  const int32_t n_half_base = n_block * 32;
  if (n_half_base >= inter_size) return;

  __shared__ half s_A[2][kBM * kStride];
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
  const int32_t warp_nt0 = (n_half_base >> 3) + nw * kNTiles;
  const size_t sg_off = static_cast<size_t>(e) * exp_s_stride +
                        static_cast<size_t>((warp_nt0 << 3) >> 7) * sc_k;
  const size_t su_off = static_cast<size_t>(e) * exp_s_stride +
                        static_cast<size_t>(((warp_nt0 << 3) + inter_size) >> 7) * sc_k;

  auto load_A_stage = [&](int32_t kt, int32_t stage) {
    half* dst_base = s_A[stage];
    const int32_t k_base = kt << 6;
    // 128 threads load kBM rows * 8 uint4s (64 halves = 128 bytes/row)
    constexpr int kVecsPerRow = kBK / 8;  // 8
    constexpr int kTotalVecs = kBM * kVecsPerRow;
#pragma unroll
    for (int v = tid; v < kTotalVecs; v += 128) {
      const int32_t r = v >> 3;
      const int32_t c8 = v & 7;
      const int32_t tok = s_tok[r];
      const half* gptr =
          (tok >= 0) ? (x + static_cast<size_t>(tok) * hidden_size + k_base + c8 * 8)
                     : x;
      cp_async16_cg_zfill(dst_base + r * kStride + c8 * 8, gptr, tok >= 0);
    }
    cp_async_commit();
  };

  float cg[kMTiles][kNTiles][4];
  float cu[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      cg[mi][ni][0] = 0.f; cg[mi][ni][1] = 0.f; cg[mi][ni][2] = 0.f; cg[mi][ni][3] = 0.f;
      cu[mi][ni][0] = 0.f; cu[mi][ni][1] = 0.f; cu[mi][ni][2] = 0.f; cu[mi][ni][3] = 0.f;
    }
  }

  load_A_stage(0, 0);

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const int32_t cur_stage = kt & 1;
    if (kt + 1 < k_tiles) {
      load_A_stage(kt + 1, cur_stage ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const half* a_smem = s_A[cur_stage];
    const int32_t kb = kt >> 1;
    const float scg =
        SCALES_F32
            ? (__ldg(static_cast<const float*>(w13_scales) + sg_off + kb) * 256.0f)
            : __half2float(__ldg(static_cast<const half*>(w13_scales) + sg_off + kb));
    const float scu =
        SCALES_F32
            ? (__ldg(static_cast<const float*>(w13_scales) + su_off + kb) * 256.0f)
            : __half2float(__ldg(static_cast<const half*>(w13_scales) + su_off + kb));

    // Preload A fragments for all 4 k16 steps & kMTiles? No — load per k16 step
    // to keep register pressure tiny (lmem == 0B!).
    // Load all kNTiles gate & up uint4 weights for this kt.
    uint4 wg[kNTiles];
    uint4 wu[kNTiles];
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t nt = warp_nt0 + ni;
      wg[ni] = __ldcs(w_exp + (static_cast<size_t>(nt) * k_tiles + kt) * 32u + lane);
      wu[ni] = __ldcs(w_exp + (static_cast<size_t>(nt + n_tiles_inter) * k_tiles + kt) * 32u + lane);
    }

    // Pass 1: Gate into temp accumulators -> scale into cg
    float tmp[kMTiles][kNTiles][4];
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        tmp[mi][ni][0] = 0.f; tmp[mi][ni][1] = 0.f; tmp[mi][ni][2] = 0.f; tmp[mi][ni][3] = 0.f;
      }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int32_t k_off = s * 16;
      uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g;
        const int32_t r1 = r0 + 8;
        a0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + k_off + 2 * t);
        a1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + k_off + 2 * t);
        a2[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + k_off + 2 * t + 8);
        a3[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + k_off + 2 * t + 8);
      }
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const uint32_t wword = (s == 0) ? wg[ni].x : (s == 1) ? wg[ni].y : (s == 2) ? wg[ni].z : wg[ni].w;
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(wword, b0, b1);
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          mma_m16n8k16_f16(tmp[mi][ni][0], tmp[mi][ni][1], tmp[mi][ni][2], tmp[mi][ni][3],
                           a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        cg[mi][ni][0] = fmaf(tmp[mi][ni][0], scg, cg[mi][ni][0]);
        cg[mi][ni][1] = fmaf(tmp[mi][ni][1], scg, cg[mi][ni][1]);
        cg[mi][ni][2] = fmaf(tmp[mi][ni][2], scg, cg[mi][ni][2]);
        cg[mi][ni][3] = fmaf(tmp[mi][ni][3], scg, cg[mi][ni][3]);
        tmp[mi][ni][0] = 0.f; tmp[mi][ni][1] = 0.f; tmp[mi][ni][2] = 0.f; tmp[mi][ni][3] = 0.f;
      }
    }

    // Pass 2: Up reusing the exact same tmp registers -> scale into cu
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int32_t k_off = s * 16;
      uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
        const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g;
        const int32_t r1 = r0 + 8;
        a0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + k_off + 2 * t);
        a1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + k_off + 2 * t);
        a2[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + k_off + 2 * t + 8);
        a3[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + k_off + 2 * t + 8);
      }
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        const uint32_t wword = (s == 0) ? wu[ni].x : (s == 1) ? wu[ni].y : (s == 2) ? wu[ni].z : wu[ni].w;
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(wword, b0, b1);
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          mma_m16n8k16_f16(tmp[mi][ni][0], tmp[mi][ni][1], tmp[mi][ni][2], tmp[mi][ni][3],
                           a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kNTiles; ++ni) {
        cu[mi][ni][0] = fmaf(tmp[mi][ni][0], scu, cu[mi][ni][0]);
        cu[mi][ni][1] = fmaf(tmp[mi][ni][1], scu, cu[mi][ni][1]);
        cu[mi][ni][2] = fmaf(tmp[mi][ni][2], scu, cu[mi][ni][2]);
        cu[mi][ni][3] = fmaf(tmp[mi][ni][3], scu, cu[mi][ni][3]);
      }
    }
    __syncthreads();
  }

  // Epilogue: Fused SwiGLU / GeGLU -> coalesced half2 store into inter_sorted
  auto act_fn = [&](float gv, float uv) -> float {
    return (act == ONECAT_MOE_ACT_GEGLU) ? (gelu_tanh_f32(gv) * uv)
                                         : clamp_silu_mul_f32(gv, uv, swiglu_limit);
  };
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g;
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t col = ((warp_nt0 + ni) << 3) + 2 * t;
      if (r0 < cnt) {
        const half h0 = __float2half(act_fn(cg[mi][ni][0], cu[mi][ni][0]));
        const half h1 = __float2half(act_fn(cg[mi][ni][1], cu[mi][ni][1]));
        *reinterpret_cast<half2*>(
            inter_sorted + static_cast<size_t>(beg + r0) * inter_size + col) =
            __halves2half2(h0, h1);
      }
      if (r1 < cnt) {
        const half h2 = __float2half(act_fn(cg[mi][ni][2], cu[mi][ni][2]));
        const half h3 = __float2half(act_fn(cg[mi][ni][3], cu[mi][ni][3]));
        *reinterpret_cast<half2*>(
            inter_sorted + static_cast<size_t>(beg + r1) * inter_size + col) =
            __halves2half2(h2, h3);
      }
    }
  }
}

// ============================================================================
// Grouped TensorCore FP8 QPN8 W2 (BM=64, 32, or 16, BN=64, BK=64)
// Reads contiguous inter_sorted[beg..beg+cnt], writes out_slots[orig_slot, H].
// ============================================================================
template <int kBM, bool SCALES_F32, bool OUT_FP32>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4) void moe_fp8_qpn8_w2_tc_sm80_kernel(
    const half* __restrict__ inter_sorted, const uint4* __restrict__ w2_qcodes,
    const void* __restrict__ w2_scales, const int32_t* __restrict__ perm,
    const MoeTileDesc* __restrict__ tiles, const int32_t* __restrict__ num_tiles_ptr,
    void* __restrict__ out_slots, int32_t hidden_size, int32_t inter_size) {
  constexpr int kBK = 64;
  constexpr int kStride = kBK + 8;
  constexpr int kMw = (kBM >= 32) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kMTiles = (kBM / kMw) / 16;  // 2 for BM=64, 1 for BM=32/16
  constexpr int kNTiles = (64 / kNw) / 8;    // 4 for BM=64/32, 2 for BM=16

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeTileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 64;
  if (n_base >= hidden_size) return;

  __shared__ half s_A[2][kBM * kStride];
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
  const size_t exp_q_stride = static_cast<size_t>(hidden_size >> 3) * k_tiles * 32u;
  const int32_t sc_n = ceil_div(hidden_size, 128);
  const int32_t sc_k = ceil_div(inter_size, 128);
  const size_t exp_s_stride = static_cast<size_t>(sc_n) * sc_k;

  const uint4* w_exp = w2_qcodes + static_cast<size_t>(e) * exp_q_stride;
  const int32_t warp_nt0 = (n_base >> 3) + nw * kNTiles;
  // Since kNTiles*8 <= 32 and n_base is multiple of 64, all warp cols share one 128-col scale row!
  const size_t s_off = static_cast<size_t>(e) * exp_s_stride +
                       static_cast<size_t>((warp_nt0 << 3) >> 7) * sc_k;

  auto load_A_stage = [&](int32_t kt, int32_t stage) {
    half* dst_base = s_A[stage];
    const int32_t k_base = kt << 6;
    constexpr int kTotalVecs = kBM * (kBK / 8);
#pragma unroll
    for (int v = tid; v < kTotalVecs; v += 128) {
      const int32_t r = v >> 3;
      const int32_t c8 = v & 7;
      const bool ok = (r < cnt);
      const half* gptr =
          ok ? (inter_sorted + static_cast<size_t>(beg + r) * inter_size + k_base + c8 * 8)
             : inter_sorted;
      cp_async16_cg_zfill(dst_base + r * kStride + c8 * 8, gptr, ok);
    }
    cp_async_commit();
  };

  float acc[kMTiles][kNTiles][4];
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      acc[mi][ni][0] = 0.f; acc[mi][ni][1] = 0.f; acc[mi][ni][2] = 0.f; acc[mi][ni][3] = 0.f;
    }
  }

  load_A_stage(0, 0);

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const int32_t cur_stage = kt & 1;
    if (kt + 1 < k_tiles) {
      load_A_stage(kt + 1, cur_stage ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const half* a_smem = s_A[cur_stage];
    const float sc =
        SCALES_F32
            ? (__ldg(static_cast<const float*>(w2_scales) + s_off + (kt >> 1)) * 256.0f)
            : __half2float(__ldg(static_cast<const half*>(w2_scales) + s_off + (kt >> 1)));

    // Process 2 N-tiles at a time to keep temp accumulators <= 16 floats (zero spill!)
    constexpr int kChunkN = (kNTiles >= 2) ? 2 : 1;
#pragma unroll
    for (int nc = 0; nc < kNTiles; nc += kChunkN) {
      uint4 wv[kChunkN];
#pragma unroll
      for (int ni = 0; ni < kChunkN; ++ni) {
        const int32_t nt = warp_nt0 + nc + ni;
        wv[ni] = __ldcs(w_exp + (static_cast<size_t>(nt) * k_tiles + kt) * 32u + lane);
      }
      float tmp[kMTiles][kChunkN][4];
#pragma unroll
      for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kChunkN; ++ni) {
          tmp[mi][ni][0] = 0.f; tmp[mi][ni][1] = 0.f; tmp[mi][ni][2] = 0.f; tmp[mi][ni][3] = 0.f;
        }
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int32_t k_off = s * 16;
        uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g;
          const int32_t r1 = r0 + 8;
          a0[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + k_off + 2 * t);
          a1[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + k_off + 2 * t);
          a2[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r0 * kStride + k_off + 2 * t + 8);
          a3[mi] = *reinterpret_cast<const uint32_t*>(a_smem + r1 * kStride + k_off + 2 * t + 8);
        }
#pragma unroll
        for (int ni = 0; ni < kChunkN; ++ni) {
          const uint32_t wword = (s == 0) ? wv[ni].x : (s == 1) ? wv[ni].y : (s == 2) ? wv[ni].z : wv[ni].w;
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(wword, b0, b1);
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            mma_m16n8k16_f16(tmp[mi][ni][0], tmp[mi][ni][1], tmp[mi][ni][2], tmp[mi][ni][3],
                             a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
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
    __syncthreads();
  }

  // Write out_slots[orig_slot, col]
#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g;
    const int32_t r1 = r0 + 8;
    const int32_t sl0 = (r0 < cnt) ? s_slot[r0] : -1;
    const int32_t sl1 = (r1 < cnt) ? s_slot[r1] : -1;
#pragma unroll
    for (int ni = 0; ni < kNTiles; ++ni) {
      const int32_t col = ((warp_nt0 + ni) << 3) + 2 * t;
      if constexpr (OUT_FP32) {
        auto* dst = static_cast<float*>(out_slots);
        if (sl0 >= 0) {
          dst[static_cast<size_t>(sl0) * hidden_size + col + 0] = acc[mi][ni][0];
          dst[static_cast<size_t>(sl0) * hidden_size + col + 1] = acc[mi][ni][1];
        }
        if (sl1 >= 0) {
          dst[static_cast<size_t>(sl1) * hidden_size + col + 0] = acc[mi][ni][2];
          dst[static_cast<size_t>(sl1) * hidden_size + col + 1] = acc[mi][ni][3];
        }
      } else {
        auto* dst = static_cast<half*>(out_slots);
        if (sl0 >= 0) {
          *reinterpret_cast<half2*>(
              dst + static_cast<size_t>(sl0) * hidden_size + col) =
              __halves2half2(__float2half(acc[mi][ni][0]), __float2half(acc[mi][ni][1]));
        }
        if (sl1 >= 0) {
          *reinterpret_cast<half2*>(
              dst + static_cast<size_t>(sl1) * hidden_size + col) =
              __halves2half2(__float2half(acc[mi][ni][2]), __float2half(acc[mi][ni][3]));
        }
      }
    }
  }
}

// Deterministic zero-atomic token reduction + per_expert_scale + shared-expert sigmoid gate.
template <bool OUT_FP32>
__global__ __launch_bounds__(128, 8) void moe_fp8_scatter_reduce_sm80_kernel(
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
  if constexpr (OUT_FP32) {
    auto* dst = static_cast<float*>(output);
    dst[static_cast<size_t>(tok) * hidden_size + col + 0] = a0;
    dst[static_cast<size_t>(tok) * hidden_size + col + 1] = a1;
  } else {
    *reinterpret_cast<half2*>(static_cast<half*>(output) +
                              static_cast<size_t>(tok) * hidden_size + col) =
        __halves2half2(__float2half(a0), __float2half(a1));
  }
}

}  // namespace

template <bool SCALES_F32, bool OUT_FP32>
static OnecatStatus launch_moe_fp8_prefill_tc_impl(
    const void* x, const void* w13_qcodes, const void* w13_scales,
    const void* w2_qcodes, const void* w2_scales, const int32_t* topk_ids,
    const float* topk_weights, const float* per_expert_scale,
    const void* shared_out, const void* shared_gate_logits, void* output,
    void* workspace, size_t workspace_bytes, int32_t M, int32_t E, int32_t K,
    int32_t H, int32_t I, float swiglu_limit, OnecatMoeActivation act,
    cudaStream_t cu_stream) {
  if (M <= 0 || E <= 0 || E > 1024 || K <= 0 || (H % 64) != 0 || (I % 64) != 0 ||
      workspace == nullptr) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t slot_elem_bytes = OUT_FP32 ? sizeof(float) : sizeof(half);
  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(E) * 12u + 256u, 256u) +
      align_up_size(static_cast<size_t>(E) * sizeof(MoeTileDesc) + 256u, 256u);
  const size_t per_tok_bytes =
      static_cast<size_t>(K) * (2u * static_cast<size_t>(I) +
                                slot_elem_bytes * static_cast<size_t>(H) + 16u);
  if (workspace_bytes < meta_fixed + per_tok_bytes * 8u + 4096u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t max_chunk = static_cast<int32_t>(
      std::min<size_t>(static_cast<size_t>(M),
                       (workspace_bytes - meta_fixed - 4096u) / per_tok_bytes));
  if (max_chunk < 8) return ONECAT_ERR_UNSUPPORTED;

  uint8_t* ws_base = static_cast<uint8_t*>(workspace);
  const half* x_all = static_cast<const half*>(x);
  const half* sh_all = static_cast<const half*>(shared_out);
  const half* shg_all = static_cast<const half*>(shared_gate_logits);

  for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
    const int32_t mc = std::min(max_chunk, M - m0);
    const int32_t S = mc * K;
    const int32_t bm = (S / E >= 24) ? 64 : ((S / E >= 12) ? 32 : 16);
    const int32_t max_tiles = (S + bm - 1) / bm + E;

    size_t off = 0;
    auto alloc_ws = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = ws_base + off;
      off = align_up_size(off + bytes, 256u);
      return p;
    };
    auto* counts = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* offsets = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(E + 1) * sizeof(int32_t)));
    auto* cursors = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(E) * sizeof(int32_t)));
    auto* num_tiles_dev = reinterpret_cast<int32_t*>(alloc_ws(sizeof(int32_t)));
    auto* perm = reinterpret_cast<int32_t*>(alloc_ws(static_cast<size_t>(S) * sizeof(int32_t)));
    auto* tiles = reinterpret_cast<MoeTileDesc*>(alloc_ws(static_cast<size_t>(max_tiles) * sizeof(MoeTileDesc)));
    auto* inter_sorted = reinterpret_cast<half*>(alloc_ws(static_cast<size_t>(S) * I * sizeof(half)));
    void* out_slots = alloc_ws(static_cast<size_t>(S) * H * slot_elem_bytes);

    const int32_t* ids_c = topk_ids + static_cast<size_t>(m0) * K;
    const float* wts_c = topk_weights + static_cast<size_t>(m0) * K;
    const half* x_c = x_all + static_cast<size_t>(m0) * H;
    const half* sh_c = (sh_all != nullptr) ? (sh_all + static_cast<size_t>(m0) * H) : nullptr;
    const half* shg_c = (shg_all != nullptr) ? (shg_all + m0) : nullptr;
    void* out_c = static_cast<uint8_t*>(output) + static_cast<size_t>(m0) * H * slot_elem_bytes;

    cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream);
    moe_fp8_count_experts_kernel<<<static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, counts, S, E);
    moe_fp8_build_tiles_kernel<<<1, 256, 0, cu_stream>>>(
        counts, offsets, cursors, tiles, num_tiles_dev, E, bm);
    moe_fp8_scatter_perm_kernel<<<static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, cursors, perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_fp8_prefill_group");
    if (st != ONECAT_OK) return st;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)),
                   static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, 64)),
                  static_cast<unsigned>(max_tiles));
    auto run_bm = [&](auto tag_bm) -> OnecatStatus {
      constexpr int kBm = decltype(tag_bm)::value;
      moe_fp8_qpn8_w13_tc_sm80_kernel<kBm, SCALES_F32><<<g13, 128, 0, cu_stream>>>(
          x_c, static_cast<const uint4*>(w13_qcodes), w13_scales, perm, tiles,
          num_tiles_dev, inter_sorted, H, I, K, swiglu_limit, act);
      OnecatStatus s1 = check_kernel_launch("moe_fp8_qpn8_w13_tc");
      if (s1 != ONECAT_OK) return s1;
      moe_fp8_qpn8_w2_tc_sm80_kernel<kBm, SCALES_F32, OUT_FP32><<<g2, 128, 0, cu_stream>>>(
          inter_sorted, static_cast<const uint4*>(w2_qcodes), w2_scales, perm,
          tiles, num_tiles_dev, out_slots, H, I);
      return check_kernel_launch("moe_fp8_qpn8_w2_tc");
    };
    if (bm == 64) st = run_bm(std::integral_constant<int, 64>{});
    else if (bm == 32) st = run_bm(std::integral_constant<int, 32>{});
    else st = run_bm(std::integral_constant<int, 16>{});
    if (st != ONECAT_OK) return st;

    const dim3 gr(static_cast<unsigned>(ceil_div(H, 256)),
                  static_cast<unsigned>(mc));
    moe_fp8_scatter_reduce_sm80_kernel<OUT_FP32><<<gr, 128, 0, cu_stream>>>(
        out_slots, ids_c, wts_c, per_expert_scale, sh_c, shg_c, out_c, mc, K, H);
    st = check_kernel_launch("moe_fp8_scatter_reduce");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus launch_moe_skinny_fp8_prefill_tc(
    const OnecatMoeSkinnyPrefillDesc* desc, cudaStream_t cu_stream) {
  return launch_moe_fp8_prefill_tc_impl<false, false>(
      desc->x, desc->w13_qcodes, desc->w13_scales_f16, desc->w2_qcodes,
      desc->w2_scales_f16, desc->topk_ids, desc->topk_weights, nullptr,
      desc->shared_out, desc->shared_gate_logits, desc->output, desc->workspace,
      desc->workspace_bytes, desc->num_tokens, desc->num_experts, desc->top_k,
      desc->hidden_size, desc->inter_size, desc->swiglu_limit,
      ONECAT_MOE_ACT_SWIGLU, cu_stream);
}

OnecatStatus launch_moe_fp8_fused_prefill_tc(const OnecatMoeFusedDesc* desc,
                                             bool out_fp32,
                                             cudaStream_t cu_stream) {
  const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
  const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
  if (desc->num_tokens < 8 || desc->layout != ONECAT_LAYOUT_FP8_QPN8 ||
      bn != 128 || bk != 128) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (out_fp32) {
    return launch_moe_fp8_prefill_tc_impl<true, true>(
        desc->hidden_states, desc->w13_codes, desc->w13_scales, desc->w2_codes,
        desc->w2_scales, desc->expert_ids, desc->expert_weights,
        desc->per_expert_scale, nullptr, nullptr, desc->output, desc->workspace,
        desc->workspace_bytes, desc->num_tokens, desc->num_experts, desc->top_k,
        desc->hidden_size, desc->intermediate_size, desc->swiglu_limit,
        desc->activation, cu_stream);
  }
  return launch_moe_fp8_prefill_tc_impl<true, false>(
      desc->hidden_states, desc->w13_codes, desc->w13_scales, desc->w2_codes,
      desc->w2_scales, desc->expert_ids, desc->expert_weights,
      desc->per_expert_scale, nullptr, nullptr, desc->output, desc->workspace,
      desc->workspace_bytes, desc->num_tokens, desc->num_experts, desc->top_k,
      desc->hidden_size, desc->intermediate_size, desc->swiglu_limit,
      desc->activation, cu_stream);
}

}  // namespace onecat::sm80::moe_detail

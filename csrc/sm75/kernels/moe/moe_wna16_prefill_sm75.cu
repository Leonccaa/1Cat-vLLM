// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 High-Throughput Grouped TensorCore
// (BM=64/32/16 Double-Buffered SMEM s_A + ldmatrix_x4 + mma.m16n8k8 +
//  16-byte uint4 scatter-reduce epilogue, zero L2 atomic contention)
// W4A16 WNA16 MoE Prefill (AWQ_QPN & ROW_MAJOR, SwiGLU & GeGLU).
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_moe.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <math.h>
#include <type_traits>

namespace onecat::sm75::moe_detail {

namespace {

using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::gelu_tanh_f32;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::silu_f32;
using onecat::sm75::smem_u32_addr;

struct MoeWna16PrefillTileDesc {
  int32_t expert;
  int32_t beg;
  int32_t cnt;
};

static __device__ __forceinline__ float apply_wna16_act_pf(
    float g, float u, float swiglu_limit, OnecatMoeActivation act) {
  if (act == ONECAT_MOE_ACT_GEGLU) return gelu_tanh_f32(g) * u;
  if (swiglu_limit > 0.0f) {
    if (g > swiglu_limit) g = swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (u < -swiglu_limit) u = -swiglu_limit;
  }
  return silu_f32(g) * u;
}

template <bool IS_QPN>
static __device__ __forceinline__ half2 load_wna16_sc_h2(
    const half* scales, int32_t col, int32_t g, int32_t n, int32_t ng) {
  const half h = __ldg(IS_QPN ? (scales + static_cast<size_t>(g) * n + col)
                              : (scales + static_cast<size_t>(col) * ng + g));
  return __half2half2(h);
}

template <bool ZEROS_FP16, bool IS_QPN>
static __device__ __forceinline__ half2 load_wna16_zp_arg_h2(
    const void* qzeros, int32_t col, int32_t g, int32_t n, int32_t ng,
    bool has_zero) {
  if (!has_zero || qzeros == nullptr) {
    if constexpr (ZEROS_FP16) {
      return __half2half2(__ushort_as_half(0x4800u));
    } else {
      return __half2half2(__ushort_as_half(0x6408u));
    }
  }
  if constexpr (ZEROS_FP16) {
    const half* zp = static_cast<const half*>(qzeros);
    const half h = __ldg(IS_QPN ? (zp + static_cast<size_t>(g) * n + col)
                                : (zp + static_cast<size_t>(col) * ng + g));
    return __half2half2(h);
  } else {
    const uint8_t* zp = static_cast<const uint8_t*>(qzeros);
    const int32_t gb = g >> 1;
    const int32_t packed_cols = (ng + 1) >> 1;
    const uint8_t byte = __ldg(
        IS_QPN ? (zp + static_cast<size_t>(gb) * n + col)
               : (zp + static_cast<size_t>(col) * packed_cols + gb));
    const uint32_t nib = (g & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
    return __half2half2(__ushort_as_half(static_cast<uint16_t>(0x6400u | nib)));
  }
}

template <bool ZEROS_FP16, bool IS_QPN>
static __device__ __forceinline__ uint32_t wna16_dequant_pair_u32(
    uint32_t word, int32_t pair_idx, half2 k1024_h2, half2 zp_arg,
    half2 sc_h2) {
  uint32_t u;
  if constexpr (IS_QPN) {
    const uint32_t sw = word >> static_cast<uint32_t>(pair_idx * 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(u)
        : "r"(sw), "n"(0x000F000Fu), "n"(0x64006400u));
#else
    u = (sw & 0x000F000Fu) | 0x64006400u;
#endif
  } else {
    const uint32_t sb = word >> static_cast<uint32_t>(pair_idx * 8);
    u = 0x64006400u | (sb & 0x0Fu) | ((sb & 0xF0u) << 12);
  }
  half2 h;
  if constexpr (ZEROS_FP16) {
    h = __hmul2(__hsub2(__hsub2(*reinterpret_cast<const half2*>(&u), k1024_h2),
                        zp_arg),
                sc_h2);
  } else {
    h = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&u), zp_arg), sc_h2);
  }
  return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ __launch_bounds__(256, 4) void moe_wna16_pf_count_sm75_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ counts,
    int32_t num_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < num_slots) {
    const int32_t e = __ldg(ids + idx);
    if (e >= 0 && e < num_experts) atomicAdd(counts + e, 1);
  }
}

__global__ __launch_bounds__(256, 2) void moe_wna16_pf_build_tiles_sm75_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ cursors,
    MoeWna16PrefillTileDesc* __restrict__ tiles,
    int32_t* __restrict__ num_tiles_out, int32_t num_experts, int32_t bm) {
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
      tiles[tb + j] =
          MoeWna16PrefillTileDesc{e, off + j * bm, (rem < bm) ? rem : bm};
    }
  }
}

__global__ __launch_bounds__(256, 4) void moe_wna16_pf_scatter_perm_sm75_kernel(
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
// Grouped Turing TensorCore W4A16 W13 + SwiGLU/GeGLU (AWQ_QPN & ROW_MAJOR)
//   4 warps (128 threads), warp-level Gate/Up split, 3 CTAs/SM at BM=64!
// ============================================================================
template <int kBM, bool ZEROS_FP16, bool IS_QPN>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4)
void moe_wna16_w13_tc64_sm75_kernel(
    const half* __restrict__ a_in, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ perm,
    const MoeWna16PrefillTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t top_k, int32_t hidden_size, int32_t inter_size, int32_t eff_group,
    int32_t ng, bool has_zero, float swiglu_limit, OnecatMoeActivation act,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;
  constexpr int kMw = (kBM >= 32) ? 2 : 1;
  constexpr int kNw = (kBM >= 32) ? 1 : 2;
  constexpr int kBNHalf = kNw * 32;
  constexpr int kMTiles = (kBM / kMw) / 16;
  constexpr int kTotalVecs = kBM * (kBK / 8);
  constexpr int kLoadIters = (kTotalVecs + 127) / 128;

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeWna16PrefillTileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBNHalf;
  if (n_base >= inter_size) return;

  union SmemW13 {
    half A[2][kBM * kStride];
    float gate[kBM * kBNHalf];
  };
  __shared__ __align__(16) SmemW13 smem;
  __shared__ int32_t s_tok[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t is_up = warp >> 1;
  const int32_t sub = warp & 1;
  const int32_t mw = (kBM >= 32) ? sub : 0;
  const int32_t nw = (kBM >= 32) ? 0 : sub;

  if (tid < kBM) {
    s_tok[tid] = (tid < cnt) ? (__ldg(perm + beg + tid) / top_k) : -1;
  }
  __syncthreads();

  const int32_t n_full = 2 * inter_size;
  const int32_t col_tile_half = (n_base >> 5) + nw;
  const int32_t n_tiles_inter = inter_size >> 5;
  const bool n_valid = (col_tile_half < n_tiles_inter);
  const int32_t col_tile = col_tile_half + (is_up ? n_tiles_inter : 0);
  const int32_t col_tile_base = col_tile << 5;

  const int32_t k_chunks = hidden_size >> 3;
  const int32_t g32_cnt = hidden_size >> 5;
  const int32_t g32_per_g = eff_group >> 5;

  const uint32_t* e_qw = reinterpret_cast<const uint32_t*>(
      w13_qw + static_cast<size_t>(e) * qw_stride);
  const half* e_sc =
      reinterpret_cast<const half*>(w13_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz = (has_zero && w13_qz != nullptr)
                         ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;
  const uint32_t* qpn_base =
      e_qw + static_cast<size_t>(col_tile) * k_chunks * 32u + lane;

  auto prefetch_A_regs = [&](int32_t g32, uint4 reg_a[kLoadIters]) {
    const int32_t k_base = g32 << 5;
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kTotalVecs) {
        const int32_t r = v >> 2;
        const int32_t c8 = v & 3;
        const int32_t tok = s_tok[r];
        reg_a[it] =
            (tok >= 0)
                ? __ldg(reinterpret_cast<const uint4*>(
                      a_in + static_cast<size_t>(tok) * hidden_size + k_base +
                      c8 * 8))
                : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_A_regs = [&](int32_t stage, const uint4 reg_a[kLoadIters]) {
    half* dst_base = smem.A[stage];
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

  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024_h2 = *reinterpret_cast<const half2*>(&k1024u);

  {
    uint4 init_a[kLoadIters]{};
    prefetch_A_regs(0, init_a);
    store_A_regs(0, init_a);
  }
  __syncthreads();

  half2 sc_cb[4];
  half2 zp_cb[4];
  int32_t g_idx = 0;
  int32_t g_step = 0;

  for (int32_t g32 = 0; g32 < g32_cnt; ++g32) {
    const int32_t cur_stage = g32 & 1;
    uint4 next_a[kLoadIters]{};
    if (g32 + 1 < g32_cnt) {
      prefetch_A_regs(g32 + 1, next_a);
    }

    if (n_valid) {
      if (g_step == 0) {
        if constexpr (IS_QPN) {
          const half2 sc_l = load_wna16_sc_h2<true>(
              e_sc, col_tile_base + lane, g_idx, n_full, ng);
          const half2 zp_l = load_wna16_zp_arg_h2<ZEROS_FP16, true>(
              e_qz, col_tile_base + lane, g_idx, n_full, ng, has_zero);
          const uint32_t scu = *reinterpret_cast<const uint32_t*>(&sc_l);
          const uint32_t zpu = *reinterpret_cast<const uint32_t*>(&zp_l);
#pragma unroll
          for (int cb = 0; cb < 4; ++cb) {
            const uint32_t s = __shfl_sync(0xffffffffu, scu, cb * 8 + g_id);
            const uint32_t z = __shfl_sync(0xffffffffu, zpu, cb * 8 + g_id);
            sc_cb[cb] = *reinterpret_cast<const half2*>(&s);
            zp_cb[cb] = *reinterpret_cast<const half2*>(&z);
          }
        } else {
#pragma unroll
          for (int cb = 0; cb < 4; ++cb) {
            const int32_t col_w = col_tile_base + cb * 8 + g_id;
            sc_cb[cb] =
                load_wna16_sc_h2<false>(e_sc, col_w, g_idx, n_full, ng);
            zp_cb[cb] = load_wna16_zp_arg_h2<ZEROS_FP16, false>(
                e_qz, col_w, g_idx, n_full, ng, has_zero);
          }
        }
      }
      if (++g_step == g32_per_g) {
        g_step = 0;
        ++g_idx;
      }

      const half* a_smem = smem.A[cur_stage];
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

      const int32_t kc0 = g32 << 2;
      if constexpr (IS_QPN) {
        const uint32_t* qw_g = qpn_base + static_cast<size_t>(kc0) * 32u;
        const uint32_t q0 = __ldg(qw_g + 0u);
        const uint32_t q1 = __ldg(qw_g + 32u);
        const uint32_t q2 = __ldg(qw_g + 64u);
        const uint32_t q3 = __ldg(qw_g + 96u);
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int sl = cb * 8 + g_id;
          const uint32_t b0_0 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q0, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
          const uint32_t b1_0 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q1, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
          const uint32_t b0_1 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q2, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
          const uint32_t b1_1 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q3, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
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
        const int qbase = g_id << 2;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int32_t col_w = col_tile_base + cb * 8 + g_id;
          const uint32_t w_lane =
              __ldg(e_qw + static_cast<size_t>(col_w) * k_chunks + kc0 + t_id);
          const uint32_t b0_0 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 0), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
          const uint32_t b1_0 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 1), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
          const uint32_t b0_1 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 2), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
          const uint32_t b1_1 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 3), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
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
      }
    }

    if (g32 + 1 < g32_cnt) {
      store_A_regs(cur_stage ^ 1, next_a);
      __syncthreads();
    }
  }

  __syncthreads();

  if (is_up == 0 && n_valid) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
      const int32_t r1 = r0 + 8;
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int32_t lc = nw * 32 + cb * 8 + 2 * t_id;
        if (r0 < cnt) {
          smem.gate[r0 * kBNHalf + lc] = acc[mi][cb][0];
          smem.gate[r0 * kBNHalf + lc + 1] = acc[mi][cb][1];
        }
        if (r1 < cnt) {
          smem.gate[r1 * kBNHalf + lc] = acc[mi][cb][2];
          smem.gate[r1 * kBNHalf + lc + 1] = acc[mi][cb][3];
        }
      }
    }
  }
  __syncthreads();

  if (is_up == 1 && n_valid) {
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
      const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
      const int32_t r1 = r0 + 8;
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int32_t lc = nw * 32 + cb * 8 + 2 * t_id;
        const int32_t col = n_base + lc;
        if (r0 < cnt) {
          const half h0 = __float2half_rn(apply_wna16_act_pf(
              smem.gate[r0 * kBNHalf + lc], acc[mi][cb][0], swiglu_limit, act));
          const half h1 = __float2half_rn(apply_wna16_act_pf(
              smem.gate[r0 * kBNHalf + lc + 1], acc[mi][cb][1], swiglu_limit,
              act));
          *reinterpret_cast<half2*>(
              inter_sorted + static_cast<size_t>(beg + r0) * inter_size + col) =
              __halves2half2(h0, h1);
        }
        if (r1 < cnt) {
          const half h2 = __float2half_rn(apply_wna16_act_pf(
              smem.gate[r1 * kBNHalf + lc], acc[mi][cb][2], swiglu_limit, act));
          const half h3 = __float2half_rn(apply_wna16_act_pf(
              smem.gate[r1 * kBNHalf + lc + 1], acc[mi][cb][3], swiglu_limit,
              act));
          *reinterpret_cast<half2*>(
              inter_sorted + static_cast<size_t>(beg + r1) * inter_size + col) =
              __halves2half2(h2, h3);
        }
      }
    }
  }
}

// ============================================================================
// Grouped Turing TensorCore W4A16 W2 (AWQ_QPN & ROW_MAJOR)
//   4 warps (128 threads), 3 CTAs/SM at BM=64, coalesced half2 out_slots writes
//   paired with 16-byte uint4 scatter-reduce (zero L2 atomic contention!).
// ============================================================================
template <int kBM, bool ZEROS_FP16, bool IS_QPN>
__global__ __launch_bounds__(128, (kBM == 64) ? 3 : 4)
void moe_wna16_w2_tc64_sm75_kernel(
    const half* __restrict__ inter_sorted, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ perm,
    const MoeWna16PrefillTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ out_slots,
    int32_t hidden_size, int32_t inter_size, int32_t eff_group, int32_t ng,
    bool has_zero, size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kBK = 32;
  constexpr int kStride = kBK + 8;
  constexpr int kMw = (kBM >= 32) ? 2 : 1;
  constexpr int kNw = 4 / kMw;
  constexpr int kBN = kNw * 32;
  constexpr int kMTiles = (kBM / kMw) / 16;
  constexpr int kTotalVecs = kBM * (kBK / 8);
  constexpr int kLoadIters = (kTotalVecs + 127) / 128;

  const int32_t tile_id = static_cast<int32_t>(blockIdx.y);
  if (tile_id >= __ldg(num_tiles_ptr)) return;

  const MoeWna16PrefillTileDesc td = tiles[tile_id];
  const int32_t e = td.expert;
  const int32_t beg = td.beg;
  const int32_t cnt = td.cnt;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  if (n_base >= hidden_size) return;

  __shared__ __align__(16) half s_A[2][kBM * kStride];
  __shared__ int32_t s_slot[kBM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t mw = warp / kNw;
  const int32_t nw = warp % kNw;

  if (tid < kBM) {
    s_slot[tid] = (tid < cnt) ? __ldg(perm + beg + tid) : -1;
  }
  __syncthreads();

  const int32_t col_tile = (n_base >> 5) + nw;
  const int32_t col_tile_base = col_tile << 5;
  const bool n_valid = (col_tile_base < hidden_size);

  const int32_t k_chunks = inter_size >> 3;
  const int32_t g32_cnt = inter_size >> 5;
  const int32_t g32_per_g = eff_group >> 5;

  const uint32_t* e_qw = reinterpret_cast<const uint32_t*>(
      w2_qw + static_cast<size_t>(e) * qw_stride);
  const half* e_sc =
      reinterpret_cast<const half*>(w2_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz = (has_zero && w2_qz != nullptr)
                         ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;
  const uint32_t* qpn_base =
      e_qw + static_cast<size_t>(col_tile) * k_chunks * 32u + lane;

  auto prefetch_A_regs = [&](int32_t g32, uint4 reg_a[kLoadIters]) {
    const int32_t k_base = g32 << 5;
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int32_t v = tid + it * 128;
      if (v < kTotalVecs) {
        const int32_t r = v >> 2;
        const int32_t c8 = v & 3;
        reg_a[it] =
            (r < cnt) ? __ldg(reinterpret_cast<const uint4*>(
                            inter_sorted +
                            static_cast<size_t>(beg + r) * inter_size + k_base +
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

  constexpr uint32_t k1024u = 0x64006400u;
  const half2 k1024_h2 = *reinterpret_cast<const half2*>(&k1024u);

  {
    uint4 init_a[kLoadIters]{};
    prefetch_A_regs(0, init_a);
    store_A_regs(0, init_a);
  }
  __syncthreads();

  half2 sc_cb[4];
  half2 zp_cb[4];
  int32_t g_idx = 0;
  int32_t g_step = 0;

  for (int32_t g32 = 0; g32 < g32_cnt; ++g32) {
    const int32_t cur_stage = g32 & 1;
    uint4 next_a[kLoadIters]{};
    if (g32 + 1 < g32_cnt) {
      prefetch_A_regs(g32 + 1, next_a);
    }

    if (n_valid) {
      if (g_step == 0) {
        if constexpr (IS_QPN) {
          const half2 sc_l = load_wna16_sc_h2<true>(
              e_sc, col_tile_base + lane, g_idx, hidden_size, ng);
          const half2 zp_l = load_wna16_zp_arg_h2<ZEROS_FP16, true>(
              e_qz, col_tile_base + lane, g_idx, hidden_size, ng, has_zero);
          const uint32_t scu = *reinterpret_cast<const uint32_t*>(&sc_l);
          const uint32_t zpu = *reinterpret_cast<const uint32_t*>(&zp_l);
#pragma unroll
          for (int cb = 0; cb < 4; ++cb) {
            const uint32_t s = __shfl_sync(0xffffffffu, scu, cb * 8 + g_id);
            const uint32_t z = __shfl_sync(0xffffffffu, zpu, cb * 8 + g_id);
            sc_cb[cb] = *reinterpret_cast<const half2*>(&s);
            zp_cb[cb] = *reinterpret_cast<const half2*>(&z);
          }
        } else {
#pragma unroll
          for (int cb = 0; cb < 4; ++cb) {
            const int32_t col_w = col_tile_base + cb * 8 + g_id;
            sc_cb[cb] =
                load_wna16_sc_h2<false>(e_sc, col_w, g_idx, hidden_size, ng);
            zp_cb[cb] = load_wna16_zp_arg_h2<ZEROS_FP16, false>(
                e_qz, col_w, g_idx, hidden_size, ng, has_zero);
          }
        }
      }
      if (++g_step == g32_per_g) {
        g_step = 0;
        ++g_idx;
      }

      const half* a_smem = s_A[cur_stage];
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

      const int32_t kc0 = g32 << 2;
      if constexpr (IS_QPN) {
        const uint32_t* qw_g = qpn_base + static_cast<size_t>(kc0) * 32u;
        const uint32_t q0 = __ldg(qw_g + 0u);
        const uint32_t q1 = __ldg(qw_g + 32u);
        const uint32_t q2 = __ldg(qw_g + 64u);
        const uint32_t q3 = __ldg(qw_g + 96u);
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int sl = cb * 8 + g_id;
          const uint32_t b0_0 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q0, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
          const uint32_t b1_0 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q1, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
          const uint32_t b0_1 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q2, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
          const uint32_t b1_1 = wna16_dequant_pair_u32<ZEROS_FP16, true>(
              __shfl_sync(0xffffffffu, q3, sl), t_id, k1024_h2, zp_cb[cb],
              sc_cb[cb]);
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
        const int qbase = g_id << 2;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int32_t col_w = col_tile_base + cb * 8 + g_id;
          const uint32_t w_lane =
              __ldg(e_qw + static_cast<size_t>(col_w) * k_chunks + kc0 + t_id);
          const uint32_t b0_0 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 0), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
          const uint32_t b1_0 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 1), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
          const uint32_t b0_1 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 2), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
          const uint32_t b1_1 = wna16_dequant_pair_u32<ZEROS_FP16, false>(
              __shfl_sync(0xffffffffu, w_lane, qbase + 3), t_id, k1024_h2,
              zp_cb[cb], sc_cb[cb]);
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
      }
    }

    if (g32 + 1 < g32_cnt) {
      store_A_regs(cur_stage ^ 1, next_a);
      __syncthreads();
    }
  }

  if (!n_valid) return;

#pragma unroll
  for (int mi = 0; mi < kMTiles; ++mi) {
    const int32_t r0 = mw * (kMTiles * 16) + mi * 16 + g_id;
    const int32_t r1 = r0 + 8;
    const int32_t dst0 = (r0 < cnt) ? s_slot[r0] : -1;
    const int32_t dst1 = (r1 < cnt) ? s_slot[r1] : -1;
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      const int32_t col = col_tile_base + cb * 8 + 2 * t_id;
      if (dst0 >= 0) {
        *reinterpret_cast<half2*>(
            out_slots + static_cast<size_t>(dst0) * hidden_size + col) =
            __halves2half2(__float2half_rn(acc[mi][cb][0]),
                           __float2half_rn(acc[mi][cb][1]));
      }
      if (dst1 >= 0) {
        *reinterpret_cast<half2*>(
            out_slots + static_cast<size_t>(dst1) * hidden_size + col) =
            __halves2half2(__float2half_rn(acc[mi][cb][2]),
                           __float2half_rn(acc[mi][cb][3]));
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void moe_wna16_pf_reduce_u4_sm75_kernel(
    const half* __restrict__ out_slots, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, half* __restrict__ output,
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
    float wt = __ldg(expert_weights + sl);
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
  half2 out_h[4];
  out_h[0] = __halves2half2(__float2half_rn(a0), __float2half_rn(a1));
  out_h[1] = __halves2half2(__float2half_rn(a2), __float2half_rn(a3));
  out_h[2] = __halves2half2(__float2half_rn(a4), __float2half_rn(a5));
  out_h[3] = __halves2half2(__float2half_rn(a6), __float2half_rn(a7));
  *reinterpret_cast<uint4*>(output + static_cast<size_t>(tok) * hidden_size +
                            col) = *reinterpret_cast<const uint4*>(out_h);
}

}  // namespace

OnecatStatus launch_moe_wna16_prefill_tc_sm75(
    const OnecatMoeWna16Desc* desc, int32_t eff_g13, int32_t ng13,
    int32_t eff_g2, int32_t ng2, bool is_qpn, bool has_zp13, bool has_zp2,
    size_t w13_qw_stride, size_t w13_sc_stride, size_t w13_qz_stride,
    size_t w2_qw_stride, size_t w2_sc_stride, size_t w2_qz_stride,
    cudaStream_t cu_stream) {
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t K = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  if (desc->bits != 4 || M < 8 || E <= 0 || E > 1024 || (H % 32) != 0 ||
      (I % 32) != 0 || eff_g13 < 32 || (eff_g13 % 32) != 0 || eff_g2 < 32 ||
      (eff_g2 % 32) != 0 || desc->workspace == nullptr ||
      (reinterpret_cast<uintptr_t>(desc->hidden_states) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(desc->output) & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const size_t meta_fixed =
      align_up_size(static_cast<size_t>(E) * 8u + 256u, 256u) +
      align_up_size(
          static_cast<size_t>(E) * sizeof(MoeWna16PrefillTileDesc) + 256u,
          256u);
  const size_t per_tok_bytes =
      static_cast<size_t>(K) *
      (2u * static_cast<size_t>(I) + 2u * static_cast<size_t>(H) + 16u);
  if (desc->workspace_bytes < meta_fixed + per_tok_bytes * 8u + 4096u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(M),
      (desc->workspace_bytes - meta_fixed - 4096u) / per_tok_bytes));
  if (max_chunk < 8) return ONECAT_ERR_UNSUPPORTED;

  uint8_t* ws_base = static_cast<uint8_t*>(desc->workspace);
  const half* x_all = static_cast<const half*>(desc->hidden_states);
  half* out_all = static_cast<half*>(desc->output);
  const bool fp16_zp13 = has_zp13 && desc->zeros_are_fp16;
  const bool fp16_zp2 = has_zp2 && desc->zeros_are_fp16;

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
    auto* tiles = reinterpret_cast<MoeWna16PrefillTileDesc*>(alloc_ws(
        static_cast<size_t>(max_tiles) * sizeof(MoeWna16PrefillTileDesc)));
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
    moe_wna16_pf_count_sm75_kernel<<<static_cast<unsigned>(ceil_div(S, 256)),
                                     256, 0, cu_stream>>>(ids_c, counts, S, E);
    moe_wna16_pf_build_tiles_sm75_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, tiles, num_tiles_dev, E, bm);
    moe_wna16_pf_scatter_perm_sm75_kernel<<<
        static_cast<unsigned>(ceil_div(S, 256)), 256, 0, cu_stream>>>(
        ids_c, cursors, perm, S, E);
    OnecatStatus st = check_kernel_launch("moe_wna16_pf_plan_sm75");
    if (st != ONECAT_OK) return st;

    const dim3 g13(static_cast<unsigned>(ceil_div(I, bn_w13)),
                   static_cast<unsigned>(max_tiles));
    const dim3 g2(static_cast<unsigned>(ceil_div(H, bn_w2)),
                  static_cast<unsigned>(max_tiles));

    auto run_w13 = [&]<int kBm, bool kFp16Zp, bool kQpn>() -> OnecatStatus {
      moe_wna16_w13_tc64_sm75_kernel<kBm, kFp16Zp, kQpn>
          <<<g13, 128, 0, cu_stream>>>(
              x_c, static_cast<const uint8_t*>(desc->w13_qweight),
              static_cast<const uint8_t*>(desc->w13_scales),
              static_cast<const uint8_t*>(desc->w13_qzeros), perm, tiles,
              num_tiles_dev, inter_sorted, K, H, I, eff_g13, ng13, has_zp13,
              desc->swiglu_limit, desc->activation, w13_qw_stride,
              w13_sc_stride, w13_qz_stride);
      return check_kernel_launch("moe_wna16_w13_tc64_sm75");
    };
    auto run_w2 = [&]<int kBm, bool kFp16Zp, bool kQpn>() -> OnecatStatus {
      moe_wna16_w2_tc64_sm75_kernel<kBm, kFp16Zp, kQpn>
          <<<g2, 128, 0, cu_stream>>>(
              inter_sorted, static_cast<const uint8_t*>(desc->w2_qweight),
              static_cast<const uint8_t*>(desc->w2_scales),
              static_cast<const uint8_t*>(desc->w2_qzeros), perm, tiles,
              num_tiles_dev, out_slots, H, I, eff_g2, ng2, has_zp2,
              w2_qw_stride, w2_sc_stride, w2_qz_stride);
      return check_kernel_launch("moe_wna16_w2_tc64_sm75");
    };
    auto run_pair = [&]<int kBm, bool kQpn>() -> OnecatStatus {
      OnecatStatus s =
          fp16_zp13 ? run_w13.template operator()<kBm, true, kQpn>()
                    : run_w13.template operator()<kBm, false, kQpn>();
      if (s != ONECAT_OK) return s;
      return fp16_zp2 ? run_w2.template operator()<kBm, true, kQpn>()
                      : run_w2.template operator()<kBm, false, kQpn>();
    };

    if (bm == 64) {
      st = is_qpn ? run_pair.template operator()<64, true>()
                  : run_pair.template operator()<64, false>();
    } else if (bm == 32) {
      st = is_qpn ? run_pair.template operator()<32, true>()
                  : run_pair.template operator()<32, false>();
    } else {
      st = is_qpn ? run_pair.template operator()<16, true>()
                  : run_pair.template operator()<16, false>();
    }
    if (st != ONECAT_OK) return st;

    const dim3 gr(static_cast<unsigned>(ceil_div(H, 1024)),
                  static_cast<unsigned>(mc));
    moe_wna16_pf_reduce_u4_sm75_kernel<<<gr, 128, 0, cu_stream>>>(
        out_slots, ids_c, wts_c, desc->per_expert_scale, out_c, mc, E, K, H);
    st = check_kernel_launch("moe_wna16_pf_reduce_u4_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm75::moe_detail

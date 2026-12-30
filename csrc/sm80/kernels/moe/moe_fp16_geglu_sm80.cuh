// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Native FP16 GeGLU MoE (for Gemma-4-26B-A4B-it):
//   - Decode (M < 16): 128-bit uint4 + FP32 FMA + 2-deep __ldcs prefetch +
//     4-warp parallel top_k W2 reduction.
//   - Prefill/Batched (M >= 16): Single-launch GPU-only Grouped mma.m16n8k16 TC
//     with 2-stage cp.async.cg.16B double-buffered SMEM for BOTH activations
//     and weights (zero host sync, 100% coalesced 128B loads, workspace-chunked).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

#include "onecat/ops_moe.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"

#include <algorithm>
#include <cstdint>

namespace onecat::sm80::geglu_detail {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::gelu_tanh_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::mma_m16n8k16_f16;

constexpr int32_t kGegluTileM = 32;

struct GegluTileDesc {
  int32_t expert;
  int32_t start;
  int32_t count;
};

__global__ __launch_bounds__(128, 8) void moe_fp16_geglu_w13_vec_sm80_kernel(
    const half* __restrict__ hidden_states, const half* __restrict__ w13,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (slot >= num_tokens * top_k || col >= inter_size) return;

  const int32_t tok = slot / top_k;
  const int32_t e = __ldg(expert_ids + slot);
  const int32_t h_vec = hidden_size >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(
      hidden_states + static_cast<size_t>(tok) * hidden_size);
  const half* wb = w13 + static_cast<size_t>(e) * (2 * inter_size) * hidden_size;
  const uint4* wg = reinterpret_cast<const uint4*>(wb + static_cast<size_t>(col) * hidden_size);
  const uint4* wu = reinterpret_cast<const uint4*>(wb + static_cast<size_t>(col + inter_size) * hidden_size);

  float g = 0.0f, u = 0.0f;
  uint4 g_cur = (lane < h_vec) ? __ldcs(wg + lane) : make_uint4(0u, 0u, 0u, 0u);
  uint4 u_cur = (lane < h_vec) ? __ldcs(wu + lane) : make_uint4(0u, 0u, 0u, 0u);
  for (int32_t j = lane; j < h_vec; j += 32) {
    const int32_t jn = j + 32;
    uint4 g_nxt = (jn < h_vec) ? __ldcs(wg + jn) : make_uint4(0u, 0u, 0u, 0u);
    uint4 u_nxt = (jn < h_vec) ? __ldcs(wu + jn) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 xv = __ldg(xr + j);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* gh = reinterpret_cast<const half2*>(&g_cur);
    const half2* uh = reinterpret_cast<const half2*>(&u_cur);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 xf = __half22float2(xh[p]);
      const float2 gf = __half22float2(gh[p]);
      const float2 uf = __half22float2(uh[p]);
      g = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, g));
      u = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, u));
    }
    g_cur = g_nxt;
    u_cur = u_nxt;
  }
  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);
  if (lane == 0) {
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half(gelu_tanh_f32(g) * u);
  }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(128, 8) void moe_fp16_geglu_w2_vec_sm80_kernel(
    const half* __restrict__ inter_slots, const half* __restrict__ w2,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, void* __restrict__ output,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  __shared__ float s_part[4];
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (tok >= num_tokens || col >= hidden_size) return;

  const int32_t i_vec = inter_size >> 3;
  float acc = 0.0f;
  for (int32_t ki = warp; ki < top_k; ki += 4) {
    const int32_t slot = tok * top_k + ki;
    const int32_t e = __ldg(expert_ids + slot);
    float wt = __ldg(expert_weights + slot);
    if (per_expert_scale != nullptr) wt *= __ldg(per_expert_scale + e);
    const uint4* ir = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(slot) * inter_size);
    const uint4* wr = reinterpret_cast<const uint4*>(
        w2 + (static_cast<size_t>(e) * hidden_size + col) * inter_size);
    float d = 0.0f;
    uint4 w_cur = (lane < i_vec) ? __ldcs(wr + lane) : make_uint4(0u, 0u, 0u, 0u);
    for (int32_t j = lane; j < i_vec; j += 32) {
      const int32_t jn = j + 32;
      uint4 w_nxt = (jn < i_vec) ? __ldcs(wr + jn) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 iv = __ldg(ir + j);
      const half2* ih = reinterpret_cast<const half2*>(&iv);
      const half2* wh = reinterpret_cast<const half2*>(&w_cur);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 inf = __half22float2(ih[p]);
        const float2 wf = __half22float2(wh[p]);
        d = fmaf(inf.x, wf.x, fmaf(inf.y, wf.y, d));
      }
      w_cur = w_nxt;
    }
    d = warp_reduce_sum(d);
    if (lane == 0) acc = fmaf(d, wt, acc);
  }
  if (lane == 0) s_part[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float sum = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
    const size_t idx = static_cast<size_t>(tok) * hidden_size + col;
    if constexpr (OUT_FP32) {
      static_cast<float*>(output)[idx] = sum;
    } else {
      static_cast<half*>(output)[idx] = __float2half(sum);
    }
  }
}

__global__ __launch_bounds__(256, 4) void geglu_count_experts_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t S, int32_t E) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= S) return;
  const int32_t e = __ldg(expert_ids + idx);
  if (e >= 0 && e < E) atomicAdd(counts + e, 1);
}

__global__ __launch_bounds__(128, 4) void geglu_build_tiles_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ cursors,
    GegluTileDesc* __restrict__ tiles, int32_t* __restrict__ num_tiles_out,
    int32_t E) {
  if (threadIdx.x != 0) return;
  int32_t sum = 0;
  int32_t nt = 0;
  for (int32_t e = 0; e < E; ++e) {
    cursors[e] = sum;
    const int32_t c = counts[e];
    for (int32_t off = 0; off < c; off += kGegluTileM) {
      const int32_t cnt = (c - off < kGegluTileM) ? (c - off) : kGegluTileM;
      tiles[nt++] = GegluTileDesc{e, sum + off, cnt};
    }
    sum += c;
  }
  num_tiles_out[0] = nt;
}

__global__ __launch_bounds__(256, 4) void geglu_scatter_slots_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_slots, int32_t S, int32_t E) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= S) return;
  const int32_t e = __ldg(expert_ids + idx);
  if (e >= 0 && e < E) {
    const int32_t dst = atomicAdd(cursors + e, 1);
    sorted_slots[dst] = idx;
  }
}

__global__ __launch_bounds__(256, 4) void geglu_f32_to_fp16_kernel(
    const float* __restrict__ src, half* __restrict__ dst, size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
       i < numel; i += stride) {
    dst[i] = __float2half(src[i]);
  }
}

// 2-Stage cp.async.cg.16B Double-Buffered Grouped SM80 TC W13+GeGLU
__global__ __launch_bounds__(128, 4) void moe_fp16_geglu_w13_tc_sm80_kernel(
    const half* __restrict__ hidden, const half* __restrict__ w13,
    const int32_t* __restrict__ sorted_slots,
    const GegluTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t top_k, int32_t hidden_size, int32_t inter_size) {
  constexpr int kStride = 40;
  __shared__ __align__(16) half s_a[2][32][kStride];
  __shared__ __align__(16) half s_wg[2][32][kStride];
  __shared__ __align__(16) half s_wu[2][32][kStride];
  __shared__ int32_t s_tok[32];

  const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const GegluTileDesc td = tiles[tile_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t col_base = cta_col + warp * 8;
  if (cta_col >= inter_size) return;

  if (tid < 32) {
    s_tok[tid] = (tid < td.count)
                     ? (__ldg(sorted_slots + td.start + tid) / top_k)
                     : -1;
  }
  __syncthreads();

  const half* wb = w13 + static_cast<size_t>(td.expert) * (2 * inter_size) * hidden_size;
  const int32_t r_ld = tid >> 2;
  const int32_t c8_ld = (tid & 3) << 3;
  const int32_t a_tok = s_tok[r_ld];
  const int32_t w_col = cta_col + r_ld;
  const bool w_ok = (w_col < inter_size);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = (a_tok >= 0) ? (hidden + static_cast<size_t>(a_tok) * hidden_size + k0 + c8_ld) : hidden;
    const half* gp = w_ok ? (wb + static_cast<size_t>(w_col) * hidden_size + k0 + c8_ld) : wb;
    const half* up = w_ok ? (wb + static_cast<size_t>(inter_size + w_col) * hidden_size + k0 + c8_ld) : wb;
    cp_async16_cg_zfill(&s_a[st][r_ld][c8_ld], aptr, a_tok >= 0);
    cp_async16_cg_zfill(&s_wg[st][r_ld][c8_ld], gp, w_ok);
    cp_async16_cg_zfill(&s_wu[st][r_ld][c8_ld], up, w_ok);
    cp_async_commit();
  };

  float cg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float cu[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < hidden_size; k0 += 32) {
    if (k0 + 32 < hidden_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t row_w = warp * 8 + g;
#pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&s_wg[st][row_w][ks + 2 * t]);
      const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&s_wg[st][row_w][ks + 2 * t + 8]);
      const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&s_wu[st][row_w][ks + 2 * t]);
      const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&s_wu[st][row_w][ks + 2 * t + 8]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int32_t r0 = mt * 16 + g;
        const int32_t r1 = r0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t + 8]);
        mma_m16n8k16_f16(cg[mt][0], cg[mt][1], cg[mt][2], cg[mt][3], a0, a1, a2, a3, bg0, bg1);
        mma_m16n8k16_f16(cu[mt][0], cu[mt][1], cu[mt][2], cu[mt][3], a0, a1, a2, a3, bu0, bu1);
      }
    }
    __syncthreads();
    st ^= 1;
  }

  const int32_t c0 = col_base + 2 * t;
  const int32_t c1 = c0 + 1;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t r0 = mt * 16 + g;
    const int32_t r1 = r0 + 8;
    if (r0 < td.count) {
      half* dst = inter_sorted + static_cast<size_t>(td.start + r0) * inter_size;
      if (c0 < inter_size) dst[c0] = __float2half(gelu_tanh_f32(cg[mt][0]) * cu[mt][0]);
      if (c1 < inter_size) dst[c1] = __float2half(gelu_tanh_f32(cg[mt][1]) * cu[mt][1]);
    }
    if (r1 < td.count) {
      half* dst = inter_sorted + static_cast<size_t>(td.start + r1) * inter_size;
      if (c0 < inter_size) dst[c0] = __float2half(gelu_tanh_f32(cg[mt][2]) * cu[mt][2]);
      if (c1 < inter_size) dst[c1] = __float2half(gelu_tanh_f32(cg[mt][3]) * cu[mt][3]);
    }
  }
}

// 2-Stage cp.async.cg.16B Double-Buffered Grouped SM80 TC W2
__global__ __launch_bounds__(128, 4) void moe_fp16_geglu_w2_tc_sm80_kernel(
    const half* __restrict__ inter_sorted, const half* __restrict__ w2,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale,
    const GegluTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, float* __restrict__ out_f32,
    int32_t top_k, int32_t hidden_size, int32_t inter_size) {
  constexpr int kStride = 40;
  __shared__ __align__(16) half s_a[2][32][kStride];
  __shared__ __align__(16) half s_w[2][64][kStride];
  __shared__ int32_t s_tok[32];
  __shared__ float s_wt[32];

  const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const GegluTileDesc td = tiles[tile_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t col_base = cta_col + warp * 16;
  if (cta_col >= hidden_size) return;

  const float esc = (per_expert_scale != nullptr) ? __ldg(per_expert_scale + td.expert) : 1.0f;
  if (tid < 32) {
    if (tid < td.count) {
      const int32_t sl = __ldg(sorted_slots + td.start + tid);
      s_tok[tid] = sl / top_k;
      s_wt[tid] = __ldg(expert_weights + sl) * esc;
    } else {
      s_tok[tid] = -1;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  const half* wb = w2 + static_cast<size_t>(td.expert) * hidden_size * inter_size;
  const int32_t r_ld = tid >> 2;
  const int32_t c8_ld = (tid & 3) << 3;
  const bool a_ok = (r_ld < td.count);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = a_ok ? (inter_sorted + static_cast<size_t>(td.start + r_ld) * inter_size + k0 + c8_ld) : inter_sorted;
    cp_async16_cg_zfill(&s_a[st][r_ld][c8_ld], aptr, a_ok);
#pragma unroll
    for (int wb_i = 0; wb_i < 2; ++wb_i) {
      const int32_t wr = wb_i * 32 + r_ld;
      const int32_t wcol = cta_col + wr;
      const bool wok = (wcol < hidden_size);
      const half* wp = wok ? (wb + static_cast<size_t>(wcol) * inter_size + k0 + c8_ld) : wb;
      cp_async16_cg_zfill(&s_w[st][wr][c8_ld], wp, wok);
    }
    cp_async_commit();
  };

  float acc[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      acc[mt][nb][0] = 0.f; acc[mt][nb][1] = 0.f;
      acc[mt][nb][2] = 0.f; acc[mt][nb][3] = 0.f;
    }
  }

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < inter_size; k0 += 32) {
    if (k0 + 32 < inter_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t rw0 = warp * 16 + g;
    const int32_t rw1 = rw0 + 8;
#pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_w[st][rw0][ks + 2 * t]);
      const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_w[st][rw0][ks + 2 * t + 8]);
      const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_w[st][rw1][ks + 2 * t]);
      const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_w[st][rw1][ks + 2 * t + 8]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int32_t r0 = mt * 16 + g;
        const int32_t r1 = r0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t + 8]);
        mma_m16n8k16_f16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b10, b11);
      }
    }
    __syncthreads();
    st ^= 1;
  }

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t r0 = mt * 16 + g;
    const int32_t r1 = r0 + 8;
    const int32_t t0 = s_tok[r0];
    const int32_t t1 = s_tok[r1];
    const float w0 = s_wt[r0];
    const float w1 = s_wt[r1];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int32_t c_lo = col_base + nb * 8 + 2 * t;
      const int32_t c_hi = c_lo + 1;
      if (t0 >= 0) {
        float* row = out_f32 + static_cast<size_t>(t0) * hidden_size;
        if (c_lo < hidden_size) atomicAdd(row + c_lo, acc[mt][nb][0] * w0);
        if (c_hi < hidden_size) atomicAdd(row + c_hi, acc[mt][nb][1] * w0);
      }
      if (t1 >= 0) {
        float* row = out_f32 + static_cast<size_t>(t1) * hidden_size;
        if (c_lo < hidden_size) atomicAdd(row + c_lo, acc[mt][nb][2] * w1);
        if (c_hi < hidden_size) atomicAdd(row + c_hi, acc[mt][nb][3] * w1);
      }
    }
  }
}

inline OnecatStatus try_launch_fp16_geglu_sm80(
    const OnecatMoeDenseDesc* desc, const float* per_expert_scale,
    cudaStream_t cu_stream, bool& handled) {
  handled = false;
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t tk = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t S = M * tk;

  const bool tc_ok =
      (M >= 16) && (E > 0) && ((H % 32) == 0) && ((I % 32) == 0) &&
      (desc->workspace != nullptr) &&
      ((reinterpret_cast<uintptr_t>(desc->hidden_states) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w13_weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w2_weight) & 15u) == 0u);
  if (tc_ok) {
    const size_t fixed_b =
        align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u) * 2u +
        align_up_size(static_cast<size_t>(E + 2) * sizeof(GegluTileDesc), 256u) +
        4096u;
    const size_t per_tok_b =
        static_cast<size_t>(tk) * (static_cast<size_t>(I) * sizeof(half) + 8u) +
        (desc->out_fp32 ? 0u : static_cast<size_t>(H) * sizeof(float));
    if (desc->workspace_bytes > fixed_b + per_tok_b * 16u) {
      handled = true;
      const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
          static_cast<size_t>(M), (desc->workspace_bytes - fixed_b) / per_tok_b));
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      const auto* x_all = static_cast<const half*>(desc->hidden_states);
      for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
        const int32_t mc = std::min(max_chunk, M - m0);
        const int32_t sc = mc * tk;
        const int32_t max_tiles = (sc + kGegluTileM - 1) / kGegluTileM + E;
        size_t pos = 0;
        auto alloc_w = [&](size_t b) -> uint8_t* {
          uint8_t* p = ws + pos;
          pos = align_up_size(pos + b, 256u);
          return p;
        };
        auto* inter_sorted = reinterpret_cast<half*>(alloc_w(static_cast<size_t>(sc) * I * sizeof(half)));
        float* out_f32 = desc->out_fp32
                             ? (static_cast<float*>(desc->output) + static_cast<size_t>(m0) * H)
                             : reinterpret_cast<float*>(alloc_w(static_cast<size_t>(mc) * H * sizeof(float)));
        auto* counts = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E) * sizeof(int32_t)));
        auto* cursors = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E) * sizeof(int32_t)));
        auto* sorted_slots = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(sc) * sizeof(int32_t)));
        auto* tiles = reinterpret_cast<GegluTileDesc*>(alloc_w(static_cast<size_t>(max_tiles) * sizeof(GegluTileDesc)));
        auto* num_tiles = reinterpret_cast<int32_t*>(alloc_w(sizeof(int32_t)));

        const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * tk;
        const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * tk;
        ONECAT_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, static_cast<size_t>(mc) * H * sizeof(float), cu_stream));
        ONECAT_CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream));
        const unsigned sblks = static_cast<unsigned>(ceil_div(sc, 256));
        geglu_count_experts_kernel<<<sblks, 256, 0, cu_stream>>>(ids_c, counts, sc, E);
        geglu_build_tiles_kernel<<<1, 128, 0, cu_stream>>>(counts, cursors, tiles, num_tiles, E);
        geglu_scatter_slots_kernel<<<sblks, 256, 0, cu_stream>>>(ids_c, cursors, sorted_slots, sc, E);
        OnecatStatus st = check_kernel_launch("geglu_group_tiles_sm80");
        if (st != ONECAT_OK) return st;

        const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)), static_cast<unsigned>(max_tiles));
        moe_fp16_geglu_w13_tc_sm80_kernel<<<g13, 128, 0, cu_stream>>>(
            x_all + static_cast<size_t>(m0) * H,
            static_cast<const half*>(desc->w13_weight), sorted_slots, tiles,
            num_tiles, inter_sorted, tk, H, I);
        st = check_kernel_launch("moe_fp16_geglu_w13_tc_sm80");
        if (st != ONECAT_OK) return st;

        const dim3 g2(static_cast<unsigned>(ceil_div(H, 64)), static_cast<unsigned>(max_tiles));
        moe_fp16_geglu_w2_tc_sm80_kernel<<<g2, 128, 0, cu_stream>>>(
            inter_sorted, static_cast<const half*>(desc->w2_weight), sorted_slots,
            wts_c, per_expert_scale, tiles, num_tiles, out_f32, tk, H, I);
        st = check_kernel_launch("moe_fp16_geglu_w2_tc_sm80");
        if (st != ONECAT_OK) return st;

        if (!desc->out_fp32) {
          const size_t out_numel = static_cast<size_t>(mc) * H;
          const unsigned cblks = static_cast<unsigned>(
              std::min<size_t>(ceil_div<size_t>(out_numel, 256u), 65535u));
          geglu_f32_to_fp16_kernel<<<cblks, 256, 0, cu_stream>>>(
              out_f32, static_cast<half*>(desc->output) + static_cast<size_t>(m0) * H, out_numel);
          st = check_kernel_launch("geglu_f32_to_fp16_sm80");
          if (st != ONECAT_OK) return st;
        }
      }
      return ONECAT_OK;
    }
  }

  // Path 2: Vectorized 128-bit Decode + 4-warp parallel W2
  if ((H % 8) == 0 && (I % 8) == 0 && desc->workspace != nullptr &&
      desc->workspace_bytes >= static_cast<size_t>(S) * I * sizeof(half) &&
      ((reinterpret_cast<uintptr_t>(desc->hidden_states) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w13_weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w2_weight) & 15u) == 0u)) {
    handled = true;
    auto* inter_buf = static_cast<half*>(desc->workspace);
    const dim3 g13(static_cast<unsigned>(ceil_div(I, 4)), static_cast<unsigned>(S));
    moe_fp16_geglu_w13_vec_sm80_kernel<<<g13, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states),
        static_cast<const half*>(desc->w13_weight), desc->expert_ids, inter_buf,
        M, tk, H, I);
    OnecatStatus st = check_kernel_launch("moe_fp16_geglu_w13_vec_sm80");
    if (st != ONECAT_OK) return st;
    const dim3 g2(static_cast<unsigned>(H), static_cast<unsigned>(M));
    if (desc->out_fp32) {
      moe_fp16_geglu_w2_vec_sm80_kernel<true><<<g2, 128, 0, cu_stream>>>(
          inter_buf, static_cast<const half*>(desc->w2_weight), desc->expert_ids,
          desc->expert_weights, per_expert_scale, desc->output, M, tk, H, I);
    } else {
      moe_fp16_geglu_w2_vec_sm80_kernel<false><<<g2, 128, 0, cu_stream>>>(
          inter_buf, static_cast<const half*>(desc->w2_weight), desc->expert_ids,
          desc->expert_weights, per_expert_scale, desc->output, M, tk, H, I);
    }
    return check_kernel_launch("moe_fp16_geglu_w2_vec_sm80");
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm80::geglu_detail

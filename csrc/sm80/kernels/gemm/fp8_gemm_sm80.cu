// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Native m16n8k16 + cp.async FP8 E4M3 GEMM & Unified Dense Linear.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0 on SM80.

#include "kernels/common/sm80_mma.cuh"
#include "kernels/gemm/fp8_tc_sm80.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "kernels/gemm/cublaslt_nn_cache.cuh"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace onecat::sm80::gemm_detail {

// Declared in nvfp4_gemm_sm80.cu for unified dense_linear_ex dispatch.
OnecatStatus launch_nvfp4_dense_ex_sm80(OnecatSession sess,
                                        const OnecatDenseLinearExDesc* desc,
                                        OnecatStream stream);

}  // namespace onecat::sm80::gemm_detail

namespace {

using onecat::sm80::ceil_div;
using onecat::sm80::check_kernel_launch;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::fp8x4_to_h2x2_unscaled;
using onecat::sm80::mma_m16n8k16_f16;
using onecat::sm80::resolve_device;
using onecat::sm80::silu_f32;

// ============================================================================
// Ampere FP8 Coalesced Layout: [E, N/8, K/64, 32_lanes, 16B (uint4)]
// Exact same byte size as row-major [E, N, K].
// Each lane (g = lane>>2 in 0..7 col, t = lane&3 in 0..3 K-pair) holds 4 K16
// steps = 16 bytes -> 1 single LDG.E.128 feeds 4 mma.sync.aligned.m16n8k16!
// ============================================================================

__global__ __launch_bounds__(256, 4) void fp8_prepack_ampere_kernel(
    const uint8_t* __restrict__ src, uint4* __restrict__ dst, int32_t num_experts,
    int32_t n, int32_t k) {
  const int32_t n_tiles = n >> 3;
  const int32_t k_tiles = k >> 6;
  const int64_t total_lanes =
      static_cast<int64_t>(num_experts) * n_tiles * k_tiles * 32;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_lanes) return;

  const int32_t lane = static_cast<int32_t>(idx & 31);
  const int64_t tile_idx = idx >> 5;
  const int32_t kt = static_cast<int32_t>(tile_idx % k_tiles);
  const int64_t rem = tile_idx / k_tiles;
  const int32_t nt = static_cast<int32_t>(rem % n_tiles);
  const int32_t e = static_cast<int32_t>(rem / n_tiles);

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col = (nt << 3) + g;
  const int32_t k_base = kt << 6;
  const uint8_t* row = src + (static_cast<int64_t>(e) * n + col) * k + k_base;

  uint32_t w[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int32_t ko = s * 16 + t * 2;
    const uint32_t b0 = row[ko + 0];
    const uint32_t b1 = row[ko + 1];
    const uint32_t b2 = row[ko + 8];
    const uint32_t b3 = row[ko + 9];
    w[s] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  dst[idx] = make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ __launch_bounds__(256, 4) void fp8_copy_raw_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nbytes) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < nbytes) dst[idx] = src[idx];
}

__global__ __launch_bounds__(256, 4) void fp8_prescale_f32_to_f16_kernel(
    const float* __restrict__ src, half* __restrict__ dst, int32_t count) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < count) dst[idx] = __float2half_rn(__ldg(src + idx) * 256.0f);
}

// ============================================================================
// Ampere SM80 Zero-SMEM-K BN=8 4-Warp K-Split FP8 Decode Kernel (1 <= M <= 8)
//   - Reads native [N/8, K/64, 32, uint4] prepacked layout (100% coalesced 512B!)
//   - 1 CTA = 8 cols (4x grid size -> eliminates tail waves on 108 A100 SMs!)
//   - Supports BOTH Blockwise (bn >= 8) AND Per-Channel (bn == 1, bk >= K) FP8-QPN8!
//   - Zero K-loop SMEM, zero K-loop __syncthreads(), 2-deep __ldcs prefetch,
//     1-barrier 1-2KB SMEM epilogue, fused SiLU*Mul, DirectPush, and Split-4!
// ============================================================================

struct Fp8Split4Pod {
  half *o0, *o1, *o2, *o3;
  int32_t e0, e1, e2, e3;
  int32_t w0, w1, w2, w3;
};

template <bool PER_CHAN>
static __device__ __forceinline__ void fp8_k64_mma_m8_step(
    uint4 wq, const half* __restrict__ a_row, bool r0_ok, int32_t kt, int32_t t,
    const float* __restrict__ s_row, int32_t block_k, float& acc0, float& acc1) {
  const uint32_t ws[4] = {wq.x, wq.y, wq.z, wq.w};
  const int32_t k_base = kt << 6;
  if constexpr (PER_CHAN) {
    // Zero K-loop scale overhead: per-channel scale applied once in epilogue!
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int32_t ks = k_base + u * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2)) : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8)) : 0u;
      uint32_t b0, b1;
      fp8x4_to_h2x2_unscaled(ws[u], b0, b1);
      float t2 = 0.0f, t3 = 0.0f;
      mma_m16n8k16_f16(acc0, acc1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    }
  } else if (block_k >= 64) {
    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int32_t ks = k_base + u * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2)) : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8)) : 0u;
      uint32_t b0, b1;
      fp8x4_to_h2x2_unscaled(ws[u], b0, b1);
      float t2 = 0.0f, t3 = 0.0f;
      mma_m16n8k16_f16(p0, p1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    }
    const float sc = __ldg(s_row + (k_base / block_k)) * 256.0f;
    acc0 = fmaf(p0, sc, acc0);
    acc1 = fmaf(p1, sc, acc1);
  } else {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int32_t ks = k_base + (sub * 2 + u) * 16;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2)) : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8)) : 0u;
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(ws[sub * 2 + u], b0, b1);
        float t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k16_f16(p0, p1, t2, t3, a0, 0u, a2, 0u, b0, b1);
      }
      const float sc = __ldg(s_row + ((k_base + sub * 32) / block_k)) * 256.0f;
      acc0 = fmaf(p0, sc, acc0);
      acc1 = fmaf(p1, sc, acc1);
    }
  }
}

template <bool FUSE_SILU, bool DIRECT_PUSH, bool PER_CHAN = false>
__global__ __launch_bounds__(128, 8)
void fp8_ampere_k4_n8_sm80_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_pre,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m, int32_t n_out, int32_t k,
    int32_t block_n, int32_t block_k,
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb, int32_t push_world) {
  __shared__ float s_red[4][32][FUSE_SILU ? 4 : 2];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t k_tiles = k >> 6;
  const int32_t k_blocks = PER_CHAN ? 1 : ceil_div(k, block_k);
  const int32_t n_out_tiles = n_out >> 3;

  const uint4* w_base =
      w_pre + static_cast<size_t>(nt) * k_tiles * 32 + lane;
  const float* s_row =
      PER_CHAN ? scales : (scales + static_cast<size_t>((nt << 3) / block_n) * k_blocks);
  const size_t up_w_off =
      FUSE_SILU ? (static_cast<size_t>(n_out_tiles) * k_tiles * 32) : 0u;
  const float* s_row_u =
      (FUSE_SILU && !PER_CHAN)
          ? (scales + static_cast<size_t>(((nt + n_out_tiles) << 3) / block_n) * k_blocks)
          : s_row;

  const bool r0_ok = (g < m);
  const half* a_row = a + static_cast<size_t>(r0_ok ? g : 0) * k;

  float acc0 = 0.0f, acc1 = 0.0f;
  float uacc0 = 0.0f, uacc1 = 0.0f;

  if constexpr (!FUSE_SILU && !PER_CHAN) {
    if (block_k == 128 && (k_tiles & 1) == 0) {
      // 2-deep 128-K pair loop: 2 uint4s (1 KB/warp) in flight & 1 scale load per 128 K!
      const int32_t k_pairs = k_tiles >> 1;
      for (int32_t kp = warp; kp < k_pairs; kp += 4) {
        const int32_t kt0 = kp << 1;
        const uint4 w0 = __ldcs(w_base + static_cast<size_t>(kt0) * 32);
        const uint4 w1 = __ldcs(w_base + static_cast<size_t>(kt0 + 1) * 32);
        const uint32_t ws0[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t ws1[4] = {w1.x, w1.y, w1.z, w1.w};
        const float sc = __ldg(s_row + kp) * 256.0f;
        float p0 = 0.0f, p1 = 0.0f;
        const int32_t kb0 = kt0 << 6;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int32_t ks = kb0 + u * 16;
          const uint32_t a0 =
              r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2)) : 0u;
          const uint32_t a2 =
              r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8)) : 0u;
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(ws0[u], b0, b1);
          float t2 = 0.0f, t3 = 0.0f;
          mma_m16n8k16_f16(p0, p1, t2, t3, a0, 0u, a2, 0u, b0, b1);
        }
        const int32_t kb1 = (kt0 + 1) << 6;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int32_t ks = kb1 + u * 16;
          const uint32_t a0 =
              r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2)) : 0u;
          const uint32_t a2 =
              r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8)) : 0u;
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(ws1[u], b0, b1);
          float t2 = 0.0f, t3 = 0.0f;
          mma_m16n8k16_f16(p0, p1, t2, t3, a0, 0u, a2, 0u, b0, b1);
        }
        acc0 = fmaf(p0, sc, acc0);
        acc1 = fmaf(p1, sc, acc1);
      }
    } else {
      uint4 w_cur = (warp < k_tiles) ? __ldcs(w_base + static_cast<size_t>(warp) * 32)
                                     : make_uint4(0u, 0u, 0u, 0u);
      for (int32_t kt = warp; kt < k_tiles; kt += 4) {
        const int32_t kt_nxt = kt + 4;
        uint4 w_nxt = (kt_nxt < k_tiles) ? __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32)
                                         : make_uint4(0u, 0u, 0u, 0u);
        fp8_k64_mma_m8_step<PER_CHAN>(w_cur, a_row, r0_ok, kt, t, s_row, block_k, acc0, acc1);
        w_cur = w_nxt;
      }
    }
  } else {
    uint4 w_cur = (warp < k_tiles) ? __ldcs(w_base + static_cast<size_t>(warp) * 32)
                                   : make_uint4(0u, 0u, 0u, 0u);

    for (int32_t kt = warp; kt < k_tiles; kt += 4) {
      if constexpr (FUSE_SILU) {
        const uint4 wu = __ldcs(w_base + up_w_off + static_cast<size_t>(kt) * 32);
        fp8_k64_mma_m8_step<PER_CHAN>(w_cur, a_row, r0_ok, kt, t, s_row, block_k, acc0, acc1);
        const int32_t kt_nxt = kt + 4;
        if (kt_nxt < k_tiles) w_cur = __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32);
        fp8_k64_mma_m8_step<PER_CHAN>(wu, a_row, r0_ok, kt, t, s_row_u, block_k, uacc0, uacc1);
      } else {
        const int32_t kt_nxt = kt + 4;
        uint4 w_nxt = (kt_nxt < k_tiles) ? __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32)
                                         : make_uint4(0u, 0u, 0u, 0u);
        fp8_k64_mma_m8_step<PER_CHAN>(w_cur, a_row, r0_ok, kt, t, s_row, block_k, acc0, acc1);
        w_cur = w_nxt;
      }
    }
  }

  s_red[warp][lane][0] = acc0;
  s_red[warp][lane][1] = acc1;
  if constexpr (FUSE_SILU) {
    s_red[warp][lane][2] = uacc0;
    s_red[warp][lane][3] = uacc1;
  }
  __syncthreads();
  if (warp != 0) return;

  float v0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
  float v1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
  const int32_t col0 = (nt << 3) + 2 * t;
  if constexpr (PER_CHAN) {
    v0 *= __ldg(scales + col0) * 256.0f;
    v1 *= __ldg(scales + col0 + 1) * 256.0f;
  }
  if constexpr (FUSE_SILU) {
    float u0 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
    float u1 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];
    if constexpr (PER_CHAN) {
      u0 *= __ldg(scales + n_out + col0) * 256.0f;
      u1 *= __ldg(scales + n_out + col0 + 1) * 256.0f;
    }
    v0 = silu_f32(v0) * u0;
    v1 = silu_f32(v1) * u1;
  } else if (bias != nullptr) {
    v0 += __half2float(__ldg(bias + col0));
    v1 += __half2float(__ldg(bias + col0 + 1));
  }

  const half h0 = __float2half_rn(v0);
  const half h1 = __float2half_rn(v1);
  if (r0_ok) {
    *reinterpret_cast<half2*>(out + static_cast<size_t>(g) * n_out + col0) =
        __halves2half2(h0, h1);
  }
  if constexpr (DIRECT_PUSH) {
    const uint32_t w0 =
        static_cast<uint32_t>(onecat::sm70::nvfp4_detail::dp_escape_u16(__half_as_ushort(h0))) |
        (static_cast<uint32_t>(onecat::sm70::nvfp4_detail::dp_escape_u16(__half_as_ushort(h1))) << 16);
    const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 1);
    const uint32_t w2 = __shfl_down_sync(0xffffffffu, w0, 2);
    const uint32_t w3 = __shfl_down_sync(0xffffffffu, w0, 3);
    if (t == 0 && r0_ok) {
      const uint32_t gen = onecat::sm70::nvfp4_detail::dp_ld_cv_u32(mb.push_gen) + 1u;
      const uint32_t slot = gen & 1u;
      const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
      const size_t pack =
          static_cast<size_t>(g) * (n_out >> 3) + static_cast<size_t>(nt);
      uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
      if (push_world == 4) {
        uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
        uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
        const int p0 = ((nt >> 2) + g) % 3;
        uint4* const d0 = (p0 == 0) ? tx0 : ((p0 == 1) ? tx1 : tx2);
        uint4* const d1 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx0);
        uint4* const d2 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx0 : tx1);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d0 + pack, pack_v4);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d1 + pack, pack_v4);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d2 + pack, pack_v4);
      } else {
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + pack, pack_v4);
      }
    }
  }
}

template <bool PER_CHAN = false>
__global__ __launch_bounds__(128, 10)
void fp8_ampere_k4_n8_split4_sm80_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_pre,
    const float* __restrict__ scales, Fp8Split4Pod pod, int32_t m, int32_t k,
    int32_t block_n, int32_t block_k) {
  __shared__ float s_red[4][32][2];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t g = lane >> 2, t = lane & 3;
  const int32_t k_tiles = k >> 6;
  const int32_t k_blocks = PER_CHAN ? 1 : ceil_div(k, block_k);

  const uint4* w_base = w_pre + static_cast<size_t>(nt) * k_tiles * 32 + lane;
  const float* s_row =
      PER_CHAN ? scales : (scales + static_cast<size_t>((nt << 3) / block_n) * k_blocks);
  const bool r0_ok = (g < m);
  const half* a_row = a + static_cast<size_t>(r0_ok ? g : 0) * k;

  float acc0 = 0.0f, acc1 = 0.0f;
  uint4 w_cur = (warp < k_tiles) ? __ldcs(w_base + static_cast<size_t>(warp) * 32)
                                 : make_uint4(0u, 0u, 0u, 0u);
  for (int32_t kt = warp; kt < k_tiles; kt += 4) {
    const int32_t kt_nxt = kt + 4;
    uint4 w_nxt = (kt_nxt < k_tiles) ? __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32)
                                     : make_uint4(0u, 0u, 0u, 0u);
    fp8_k64_mma_m8_step<PER_CHAN>(w_cur, a_row, r0_ok, kt, t, s_row, block_k, acc0, acc1);
    w_cur = w_nxt;
  }

  s_red[warp][lane][0] = acc0;
  s_red[warp][lane][1] = acc1;
  __syncthreads();
  if (warp != 0 || !r0_ok) return;

  const int32_t col0 = (nt << 3) + 2 * t;
  float v0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
  float v1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
  if constexpr (PER_CHAN) {
    v0 *= __ldg(scales + col0) * 256.0f;
    v1 *= __ldg(scales + col0 + 1) * 256.0f;
  }
  const half h0 = __float2half_rn(v0);
  const half h1 = __float2half_rn(v1);
  auto store_col = [&](int32_t col, half vh) {
    if (col < pod.e0) { if (pod.o0) pod.o0[static_cast<size_t>(g) * pod.w0 + col] = vh; }
    else if (col < pod.e1) { if (pod.o1) pod.o1[static_cast<size_t>(g) * pod.w1 + (col - pod.e0)] = vh; }
    else if (col < pod.e2) { if (pod.o2) pod.o2[static_cast<size_t>(g) * pod.w2 + (col - pod.e1)] = vh; }
    else { if (pod.o3) pod.o3[static_cast<size_t>(g) * pod.w3 + (col - pod.e2)] = vh; }
  };
  store_col(col0, h0);
  store_col(col0 + 1, h1);
}

__global__ __launch_bounds__(256, 4) void fp8_splitk_reduce_fp16_kernel(
    const float* __restrict__ partials, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m, int32_t n, int32_t num_splits) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  float sum = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    sum += partials[static_cast<size_t>(s) * total + idx];
  }
  if (bias) {
    const int32_t col = static_cast<int32_t>(idx % static_cast<size_t>(n));
    sum += __half2float(__ldg(bias + col));
  }
  out[idx] = __float2half_rn(sum);
}

// Coalesced raw row-major FP8 E4M3 GEMV for M=1..8 (fallback when not prepacked)
template <int M_MAX>
__global__ __launch_bounds__(128, 4) void fp8_raw_gemv_sm80_kernel(
    const half* __restrict__ a, const uint8_t* __restrict__ w,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m, int32_t n, int32_t k, int32_t block_n,
    int32_t block_k) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= n) return;

  const int k_blocks = ceil_div(k, block_k);
  const float* s_row = scales + static_cast<size_t>(col / block_n) * k_blocks;
  const uint8_t* w_row = w + static_cast<size_t>(col) * k;

  float acc[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) acc[r] = 0.0f;

  for (int kb = 0; kb < k_blocks; ++kb) {
    const int k0 = kb * block_k;
    const int k1 = min(k, k0 + block_k);
    const float sc = __ldg(s_row + kb) * 256.0f;
    float sub[M_MAX];
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) sub[r] = 0.0f;
    for (int i = k0 + lane * 4; i < k1; i += 128) {
      if (i + 4 <= k1) {
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_row + i);
        uint32_t h0, h1;
        fp8x4_to_h2x2_unscaled(q4, h0, h1);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
#pragma unroll
        for (int r = 0; r < M_MAX; ++r) {
          if (r < m) {
            const uint2 av =
                *reinterpret_cast<const uint2*>(a + static_cast<size_t>(r) * k + i);
            const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
            sub[r] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sub[r]))));
          }
        }
      } else {
        for (int j = i; j < k1; ++j) {
          const float wv = onecat::sm70::fp8_e4m3_to_f32(w_row[j]) * (1.0f / 256.0f);
#pragma unroll
          for (int r = 0; r < M_MAX; ++r) {
            if (r < m) {
              sub[r] = fmaf(__half2float(a[static_cast<size_t>(r) * k + j]), wv, sub[r]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m) acc[r] = fmaf(sub[r], sc, acc[r]);
    }
  }

  const float bval = bias ? __half2float(__ldg(bias + col)) : 0.0f;
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m) {
      float s = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
      }
      if (lane == 0) {
        out[static_cast<size_t>(r) * n + col] = __float2half_rn(s + bval);
      }
    }
  }
}

// Dequantize raw row-major FP8 slice [n_off .. n_off+n_slice, K] -> FP16
__global__ __launch_bounds__(256, 4) void fp8_raw_dequant_slice_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    half* __restrict__ dst_fp16, int32_t n_off, int32_t n_slice, int32_t k,
    int32_t block_n, int32_t block_k) {
  const int64_t total = static_cast<int64_t>(n_slice) * k;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int32_t row_local = static_cast<int32_t>(idx / k);
  const int32_t col_k = static_cast<int32_t>(idx - static_cast<int64_t>(row_local) * k);
  const int32_t row_global = n_off + row_local;
  const int32_t k_blocks = ceil_div(k, block_k);
  const float sc =
      __ldg(scales + static_cast<size_t>(row_global / block_n) * k_blocks +
            (col_k / block_k));
  const uint8_t b = w[static_cast<size_t>(row_global) * k + col_k];
  dst_fp16[idx] = __float2half_rn(onecat::sm70::fp8_e4m3_to_f32(b) * sc);
}

__global__ __launch_bounds__(256, 4) void add_bias_fp16_sm80_kernel(
    half* __restrict__ out, const half* __restrict__ bias, int32_t m,
    int32_t n) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % static_cast<size_t>(n));
  out[idx] = __float2half_rn(__half2float(out[idx]) + __half2float(__ldg(bias + col)));
}

__global__ __launch_bounds__(256, 4) void copy_subcols_fp16_kernel(
    const half* __restrict__ src, int32_t src_ld, half* __restrict__ dst,
    int32_t dst_ld, int32_t m, int32_t cols) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (r < m && c < cols) {
    dst[static_cast<size_t>(r) * dst_ld + c] =
        __ldg(src + static_cast<size_t>(r) * src_ld + c);
  }
}


__global__ __launch_bounds__(256, 4) void fp8_direct_push_copy_sm80_kernel(
    const half* __restrict__ src, int32_t m, int32_t n_out,
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb, int32_t push_world) {
  const size_t total = static_cast<size_t>(m) * (n_out >> 3);
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t gen = onecat::sm70::nvfp4_detail::dp_ld_cv_u32(mb.push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src) + idx * 8u;
  using onecat::sm70::nvfp4_detail::dp_escape_u16;
  const uint32_t w0 = static_cast<uint32_t>(dp_escape_u16(u16[0])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[1])) << 16);
  const uint32_t w1 = static_cast<uint32_t>(dp_escape_u16(u16[2])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[3])) << 16);
  const uint32_t w2 = static_cast<uint32_t>(dp_escape_u16(u16[4])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[5])) << 16);
  const uint32_t w3 = static_cast<uint32_t>(dp_escape_u16(u16[6])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[7])) << 16);
  const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
  uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
  if (push_world == 4) {
    uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
    uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx, pack_v4);
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx, pack_v4);
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx, pack_v4);
  } else {
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx, pack_v4);
  }
}

OnecatStatus launch_fp8_single_sm80(OnecatSession sess, const void* input,
                                    const void* w_codes, const void* w_scales,
                                    const void* bias, void* output,
                                    void* workspace, size_t workspace_bytes,
                                    int32_t m, int32_t n, int32_t k,
                                    int32_t block_n, int32_t block_k,
                                    OnecatQuantLayout layout,
                                    cudaStream_t cu_stream) {
  if (m == 0) return ONECAT_OK;
  const int32_t bn = (block_n > 0) ? block_n : 128;
  const int32_t bk = (block_k > 0) ? block_k : 128;
  const bool prepacked =
      (layout == ONECAT_LAYOUT_FP8_QPN8) && ((n % 8) == 0) && ((k % 64) == 0);
  const auto* a = static_cast<const half*>(input);
  const auto* sc = static_cast<const float*>(w_scales);
  const auto* bptr = static_cast<const half*>(bias);

  const bool is_per_chan = (bn == 1 && bk >= k);
  const bool is_block_ok = (bk == 128 || bk == 64 || bk == 32) && bn >= 8 && (bn % 8) == 0;

  // Ultra-fast zero-SMEM-K BN=8 4-warp K-split path for 1 <= M <= 8 (blockwise & per-channel!)
  if (prepacked && m <= 8 && (is_per_chan || is_block_ok) &&
      ((reinterpret_cast<uintptr_t>(a) & 3u) == 0u)) {
    onecat::sm70::nvfp4_detail::DirectPushMailbox empty_mb{};
    if (is_per_chan) {
      fp8_ampere_k4_n8_sm80_kernel<false, false, true>
          <<<static_cast<unsigned>(n >> 3), 128, 0, cu_stream>>>(
              a, static_cast<const uint4*>(w_codes), sc, bptr,
              static_cast<half*>(output), m, n, k, bn, bk, empty_mb, 0);
    } else {
      fp8_ampere_k4_n8_sm80_kernel<false, false, false>
          <<<static_cast<unsigned>(n >> 3), 128, 0, cu_stream>>>(
              a, static_cast<const uint4*>(w_codes), sc, bptr,
              static_cast<half*>(output), m, n, k, bn, bk, empty_mb, 0);
    }
    return check_kernel_launch("fp8_ampere_k4_n8_sm80_kernel");
  }

  // Fast fused register-dequant TC path: 9 <= M <= 64 (zero HBM dequant round-trip!)
  if (prepacked && m <= 64 && (is_per_chan || is_block_ok) &&
      ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u)) {
    const int32_t grid_x = ceil_div(n, 32);
    const int32_t k_tiles = k >> 6;
    int32_t splits = 1;
    if (grid_x < 108 && k_tiles >= 8 && workspace != nullptr) {
      int32_t target = (grid_x <= 54) ? 4 : 2;
      while (target > 1 &&
             (static_cast<size_t>(target) * m * n * sizeof(float) >
                  workspace_bytes ||
              target > k_tiles)) {
        target >>= 1;
      }
      splits = target;
    }
    auto launch_mt = [&]<int kMt>() -> OnecatStatus {
      if (splits > 1) {
        const dim3 grid(static_cast<unsigned>(grid_x),
                        static_cast<unsigned>(splits));
        if (is_per_chan) {
          onecat::sm80::fp8_tc_detail::fp8_ampere_tc_mt_sm80_kernel<kMt, true, true>
              <<<grid, 128, 0, cu_stream>>>(a, static_cast<const uint4*>(w_codes),
                                            sc, bptr, workspace, m, n, k, bn, bk,
                                            splits);
        } else {
          onecat::sm80::fp8_tc_detail::fp8_ampere_tc_mt_sm80_kernel<kMt, true, false>
              <<<grid, 128, 0, cu_stream>>>(a, static_cast<const uint4*>(w_codes),
                                            sc, bptr, workspace, m, n, k, bn, bk,
                                            splits);
        }
        OnecatStatus st = check_kernel_launch("fp8_ampere_tc_mt_sm80(sk)");
        if (st != ONECAT_OK) return st;
        const unsigned rblk =
            static_cast<unsigned>((static_cast<size_t>(m) * n + 255) / 256);
        fp8_splitk_reduce_fp16_kernel<<<rblk, 256, 0, cu_stream>>>(
            static_cast<const float*>(workspace), bptr,
            static_cast<half*>(output), m, n, splits);
        return check_kernel_launch("fp8_splitk_reduce_fp16_kernel");
      }
      if (is_per_chan) {
        onecat::sm80::fp8_tc_detail::fp8_ampere_tc_mt_sm80_kernel<kMt, false, true>
            <<<static_cast<unsigned>(grid_x), 128, 0, cu_stream>>>(
                a, static_cast<const uint4*>(w_codes), sc, bptr, output, m, n, k,
                bn, bk, 1);
      } else {
        onecat::sm80::fp8_tc_detail::fp8_ampere_tc_mt_sm80_kernel<kMt, false, false>
            <<<static_cast<unsigned>(grid_x), 128, 0, cu_stream>>>(
                a, static_cast<const uint4*>(w_codes), sc, bptr, output, m, n, k,
                bn, bk, 1);
      }
      return check_kernel_launch("fp8_ampere_tc_mt_sm80");
    };
    if (m <= 16) return launch_mt.template operator()<1>();
    if (m <= 32) return launch_mt.template operator()<2>();
    return launch_mt.template operator()<4>();
  }

  // Raw FP8 small-M decode path (1 <= M <= 8)
  if (!prepacked && m <= 8) {
    const unsigned blocks = static_cast<unsigned>(ceil_div(n, 4));
    if (m == 1) {
      fp8_raw_gemv_sm80_kernel<1><<<blocks, 128, 0, cu_stream>>>(
          a, static_cast<const uint8_t*>(w_codes), sc, bptr,
          static_cast<half*>(output), m, n, k, bn, bk);
    } else if (m <= 2) {
      fp8_raw_gemv_sm80_kernel<2><<<blocks, 128, 0, cu_stream>>>(
          a, static_cast<const uint8_t*>(w_codes), sc, bptr,
          static_cast<half*>(output), m, n, k, bn, bk);
    } else if (m <= 4) {
      fp8_raw_gemv_sm80_kernel<4><<<blocks, 128, 0, cu_stream>>>(
          a, static_cast<const uint8_t*>(w_codes), sc, bptr,
          static_cast<half*>(output), m, n, k, bn, bk);
    } else {
      fp8_raw_gemv_sm80_kernel<8><<<blocks, 128, 0, cu_stream>>>(
          a, static_cast<const uint8_t*>(w_codes), sc, bptr,
          static_cast<half*>(output), m, n, k, bn, bk);
    }
    return check_kernel_launch("fp8_raw_gemv_sm80_kernel");
  }

  // Large-M Prefill: dequant FP8 into FP16 workspace in N-slices + cuBLASLt NN
  if (!workspace || workspace_bytes < static_cast<size_t>(k) * 16 * sizeof(half)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8 (sm80 prefill): workspace too small (%zu bytes)",
        workspace_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t align_n = prepacked ? 8 : 1;
  int32_t max_slice = static_cast<int32_t>(
      workspace_bytes / (static_cast<size_t>(k) * sizeof(half)));
  max_slice = (max_slice / align_n) * align_n;
  if (max_slice <= 0) {
    onecat::detail::set_last_error("onecat_gemm_fp8 (sm80): workspace < 1 slice");
    return ONECAT_ERR_INVALID_ARG;
  }

  auto* w_fp16 = static_cast<half*>(workspace);
  auto* out_fp16 = static_cast<half*>(output);
  for (int32_t n0 = 0; n0 < n; n0 += max_slice) {
    const int32_t ns = std::min(max_slice, n - n0);
    if (prepacked) {
      const int64_t total_tiles = static_cast<int64_t>(ns >> 3) * (k >> 6);
      const unsigned blk = static_cast<unsigned>((total_tiles + 7) / 8);
      onecat::sm80::fp8_tc_detail::fp8_prepacked_dequant_vec16_sm80_kernel
          <<<blk, 256, 0, cu_stream>>>(
              static_cast<const uint4*>(w_codes), sc, w_fp16, n0, ns, k, bn, bk);
      OnecatStatus st = check_kernel_launch("fp8_prepacked_dequant_vec16_sm80");
      if (st != ONECAT_OK) return st;
    } else {
      const int64_t elems = static_cast<int64_t>(ns) * k;
      const unsigned blk = static_cast<unsigned>((elems + 255) / 256);
      fp8_raw_dequant_slice_kernel<<<blk, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(w_codes), sc, w_fp16, n0, ns, k, bn, bk);
      OnecatStatus st = check_kernel_launch("fp8_raw_dequant_slice");
      if (st != ONECAT_OK) return st;
    }
    // C_slice = A [M, K] @ W_slice^T [K, ns] -> out[:, n0..n0+ns] with ld = n
    cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
    ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu_stream));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t cst = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, ns, m, k, &alpha, w_fp16, CUDA_R_16F,
        k, a, CUDA_R_16F, k, &beta, out_fp16 + n0, CUDA_R_16F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cst != CUBLAS_STATUS_SUCCESS) {
      return onecat::detail::check_cublas(cst, "fp8_prefill_cublas", __LINE__);
    }
  }
  if (bptr) {
    const unsigned blk =
        static_cast<unsigned>((static_cast<size_t>(m) * n + 255) / 256);
    add_bias_fp16_sm80_kernel<<<blk, 256, 0, cu_stream>>>(out_fp16, bptr, m, n);
    return check_kernel_launch("add_bias_fp16_sm80_kernel");
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_fp8_qpn8_prepack(const void* src_qweight,
                                         void* dst_qcodes, int32_t num_experts,
                                         int32_t n, int32_t k,
                                         OnecatStream stream) {
  if (!src_qweight || !dst_qcodes || num_experts <= 0 || n <= 0 || k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if ((n % 8) == 0 && (k % 64) == 0) {
    const int64_t total_lanes =
        static_cast<int64_t>(num_experts) * (n >> 3) * (k >> 6) * 32;
    const unsigned blocks = static_cast<unsigned>((total_lanes + 255) / 256);
    fp8_prepack_ampere_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight), static_cast<uint4*>(dst_qcodes),
        num_experts, n, k);
    return check_kernel_launch("fp8_prepack_ampere_kernel");
  }
  const int64_t nbytes = static_cast<int64_t>(num_experts) * n * k;
  const unsigned blocks = static_cast<unsigned>((nbytes + 255) / 256);
  fp8_copy_raw_kernel<<<blocks, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(src_qweight),
      static_cast<uint8_t*>(dst_qcodes), nbytes);
  return check_kernel_launch("fp8_copy_raw_kernel");
}

OnecatStatus onecat_moe_fp8_prescale_f32_to_f16(const float* src_scale_inv,
                                                void* dst_scale_f16,
                                                int32_t count,
                                                OnecatStream stream) {
  if (!src_scale_inv || !dst_scale_f16 || count < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  const unsigned blocks = static_cast<unsigned>(ceil_div(count, 256));
  fp8_prescale_f32_to_f16_kernel<<<blocks, 256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      src_scale_inv, static_cast<half*>(dst_scale_f16), count);
  return check_kernel_launch("fp8_prescale_f32_to_f16_kernel");
}

OnecatStatus onecat_gemm_fp8(OnecatSession sess, const OnecatGemmFp8Desc* desc,
                             OnecatStream stream) {
  if (!sess || !desc || !desc->input || !desc->weight_codes ||
      !desc->weight_scales || !desc->output || desc->m < 0 || desc->n <= 0 ||
      desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8: ONECAT_LAYOUT_FP8_MX32 is not "
        "supported");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  ONECAT_CUDA_CHECK(dg.err);
  return launch_fp8_single_sm80(
      sess, desc->input, desc->weight_codes, desc->weight_scales, desc->bias,
      desc->output, desc->workspace, desc->workspace_bytes, desc->m, desc->n,
      desc->k, desc->block_n, desc->block_k, desc->layout,
      onecat::detail::unwrap_stream(stream));
}

OnecatStatus onecat_gemm_fp8_grouped2_sm70(OnecatSession sess,
                                           const OnecatGemmFp8Desc* desc,
                                           OnecatStream stream) {
  if (!sess || !desc || !desc->input || !desc->weight_codes ||
      !desc->weight_scales || !desc->output || desc->m < 0 || desc->n <= 0 ||
      (desc->n % 2) != 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_grouped2_sm70: ONECAT_LAYOUT_FP8_MX32 is not "
        "supported");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t half_n = desc->n / 2;
  const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
  const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
  const size_t w_half_bytes = static_cast<size_t>(half_n) * desc->k;
  const size_t s_half_elems =
      static_cast<size_t>(ceil_div(half_n, bn)) * ceil_div(desc->k, bk);
  const auto* in_h = static_cast<const half*>(desc->input);
  const auto* wc = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* ws = static_cast<const float*>(desc->weight_scales);
  auto* out_h = static_cast<half*>(desc->output);

  // Need temp buffer for each group's [M, half_n] if M > 1, else direct
  const size_t grp_out_bytes = static_cast<size_t>(desc->m) * half_n * sizeof(half);
  if (desc->m == 1) {
    for (int g = 0; g < 2; ++g) {
      OnecatStatus st = launch_fp8_single_sm80(
          sess, in_h + static_cast<size_t>(g) * desc->k, wc + g * w_half_bytes,
          ws + g * s_half_elems, nullptr, out_h + g * half_n, desc->workspace,
          desc->workspace_bytes, 1, half_n, desc->k, bn, bk, desc->layout,
          cu_stream);
      if (st != ONECAT_OK) return st;
    }
    return ONECAT_OK;
  }
  if (!desc->workspace || desc->workspace_bytes < grp_out_bytes + 4096) {
    return ONECAT_ERR_INVALID_ARG;
  }
  void* tmp_out = desc->workspace;
  void* sub_ws = static_cast<uint8_t*>(desc->workspace) +
                 onecat::sm80::align_up_size(grp_out_bytes, 256);
  size_t sub_ws_bytes =
      desc->workspace_bytes - onecat::sm80::align_up_size(grp_out_bytes, 256);
  for (int g = 0; g < 2; ++g) {
    OnecatStatus st = launch_fp8_single_sm80(
        sess, in_h + static_cast<size_t>(g) * desc->m * desc->k,
        wc + g * w_half_bytes, ws + g * s_half_elems, nullptr, tmp_out, sub_ws,
        sub_ws_bytes, desc->m, half_n, desc->k, bn, bk, desc->layout,
        cu_stream);
    if (st != ONECAT_OK) return st;
    const dim3 grid(static_cast<unsigned>(ceil_div(half_n, 256)),
                    static_cast<unsigned>(desc->m));
    copy_subcols_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(tmp_out), half_n, out_h + g * half_n, desc->n,
        desc->m, half_n);
    st = check_kernel_launch("copy_subcols_fp16_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus onecat_dense_linear_ex(OnecatSession sess,
                                    const OnecatDenseLinearExDesc* desc,
                                    OnecatStream stream) {
  if (!sess || !desc || !desc->a_fp16 || !desc->w_codes || !desc->outputs ||
      !desc->w_n_list || !desc->out_n_list || desc->num_weights <= 0 ||
      desc->num_outs <= 0 || desc->m < 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3 &&
      desc->layout == ONECAT_LAYOUT_FP8_MX32) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex: ONECAT_LAYOUT_FP8_MX32 is not "
        "supported");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Delegate NVFP4 to nvfp4_gemm_sm80.cu
  if (desc->weight_dtype == ONECAT_DTYPE_NVFP4_E2M1) {
    return onecat::sm80::gemm_detail::launch_nvfp4_dense_ex_sm80(sess, desc, stream);
  }

  // Handle single or multi-weight projections across FP8/FP16/BF16/WNA16/GGUF
  const bool multi_split =
      (desc->num_weights == 1 && desc->num_outs > 1 && !desc->fuse_silu_mul);
  if (desc->fuse_silu_mul) {
    // Gate+Up [2*N_out, K] -> silu(gate)*up [M, N_out]
    const int32_t total_n = desc->w_n_list[0];
    const int32_t half_n = total_n / 2;
    const size_t tmp_bytes =
        onecat::sm80::align_up_size(static_cast<size_t>(desc->m) * total_n * sizeof(half), 256);
    if (!desc->workspace || desc->workspace_bytes < tmp_bytes) {
      onecat::detail::set_last_error(
          "onecat_dense_linear_ex(fuse_silu_mul): workspace too small");
      return ONECAT_ERR_INVALID_ARG;
    }
    void* gate_up = desc->workspace;
    void* sub_ws = static_cast<uint8_t*>(desc->workspace) + tmp_bytes;
    size_t sub_ws_bytes = desc->workspace_bytes - tmp_bytes;

    OnecatStatus st = ONECAT_ERR_UNSUPPORTED;
    if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
      const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
      const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
      const bool is_pc = (bn == 1 && bk >= desc->k);
      const bool is_blk =
          (bk == 128 || bk == 64 || bk == 32) && bn >= 8 && (bn % 8) == 0 && (half_n % bn) == 0;
      if (desc->layout == ONECAT_LAYOUT_FP8_QPN8 && desc->m <= 8 &&
          (half_n % 8) == 0 && (desc->k % 64) == 0 && (is_pc || is_blk) &&
          ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 3u) == 0u)) {
        onecat::sm70::nvfp4_detail::DirectPushMailbox empty_mb{};
        if (is_pc) {
          fp8_ampere_k4_n8_sm80_kernel<true, false, true>
              <<<static_cast<unsigned>(half_n >> 3), 128, 0, cu_stream>>>(
                  static_cast<const half*>(desc->a_fp16),
                  static_cast<const uint4*>(desc->w_codes[0]),
                  static_cast<const float*>(desc->w_scales[0]), nullptr,
                  static_cast<half*>(desc->outputs[0]), desc->m, half_n, desc->k,
                  bn, bk, empty_mb, 0);
        } else {
          fp8_ampere_k4_n8_sm80_kernel<true, false, false>
              <<<static_cast<unsigned>(half_n >> 3), 128, 0, cu_stream>>>(
                  static_cast<const half*>(desc->a_fp16),
                  static_cast<const uint4*>(desc->w_codes[0]),
                  static_cast<const float*>(desc->w_scales[0]), nullptr,
                  static_cast<half*>(desc->outputs[0]), desc->m, half_n, desc->k,
                  bn, bk, empty_mb, 0);
        }
        return check_kernel_launch("fp8_ampere_k4_n8_silu_sm80");
      }
      st = launch_fp8_single_sm80(
          sess, desc->a_fp16, desc->w_codes[0], desc->w_scales[0], nullptr,
          gate_up, sub_ws, sub_ws_bytes, desc->m, total_n, desc->k,
          desc->block_n, desc->block_k, desc->layout, cu_stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_FP16) {
      OnecatGemmFp16Desc gd{desc->a_fp16, desc->w_codes[0], nullptr, gate_up,
                            desc->m,      total_n,          desc->k, 1.0f,
                            0.0f,         false,            true};
      st = onecat_gemm_fp16(sess, &gd, stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
      OnecatGemmBf16Desc bd{desc->a_fp16, desc->w_codes[0], nullptr, gate_up,
                            sub_ws,       sub_ws_bytes,     desc->m, total_n,
                            desc->k,      1.0f,             false,   false,
                            false};
      st = onecat_gemm_bf16_forward(sess, &bd, stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_INT4_AWQ ||
               desc->weight_dtype == ONECAT_DTYPE_INT4_GPTQ ||
               desc->weight_dtype == ONECAT_DTYPE_W8A16) {
      OnecatGemmWna16Desc wd{};
      wd.input = desc->a_fp16;
      wd.qweight = desc->w_codes[0];
      wd.scales = desc->w_scales[0];
      wd.qzeros = desc->w_zeros ? desc->w_zeros[0] : nullptr;
      wd.output = desc->outputs[0];
      wd.workspace = desc->workspace;
      wd.workspace_bytes = desc->workspace_bytes;
      wd.m = desc->m;
      wd.n = total_n;
      wd.k = desc->k;
      wd.bits = desc->block_n;
      wd.group_size = desc->block_k;
      wd.has_zero_point = desc->has_zero_point;
      wd.zeros_are_fp16 = desc->zeros_are_fp16;
      wd.fuse_silu_mul = true;
      wd.layout = desc->layout;
      return onecat_gemm_wna16(sess, &wd, stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_GGUF_RAW) {
      OnecatGemmGgufDesc gd{};
      gd.input = desc->a_fp16;
      gd.weight = desc->w_codes[0];
      gd.output = desc->outputs[0];
      gd.workspace = desc->workspace;
      gd.workspace_bytes = desc->workspace_bytes;
      gd.m = desc->m;
      gd.n = total_n;
      gd.k = desc->k;
      gd.ggml_type = desc->ggml_type;
      gd.fuse_silu_mul = true;
      return onecat_gemm_gguf(sess, &gd, stream);
    }
    if (st != ONECAT_OK) return st;
    return onecat_silu_and_mul_fp16(gate_up, desc->outputs[0], desc->m, half_n,
                                    0.0f, stream);
  }

  bool dp_already_pushed = false;
  if (multi_split) {
    // 1 combined weight split into multiple outputs
    const int32_t total_n = desc->w_n_list[0];
    const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
    const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
    const bool is_pc = (bn == 1 && bk >= desc->k);
    const bool is_blk = (bk == 128 || bk == 64 || bk == 32) && bn >= 8 && (bn % 8) == 0;
    if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3 &&
        desc->layout == ONECAT_LAYOUT_FP8_QPN8 && desc->m <= 8 &&
        desc->num_outs <= 4 && (total_n % 8) == 0 && (desc->k % 64) == 0 &&
        (is_pc || is_blk) &&
        ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 3u) == 0u)) {
      Fp8Split4Pod pod{};
      int32_t acc_n = 0;
      for (int32_t i = 0; i < desc->num_outs; ++i) {
        acc_n += desc->out_n_list[i];
        if (i == 0) { pod.o0 = static_cast<half*>(desc->outputs[0]); pod.e0 = acc_n; pod.w0 = desc->out_n_list[0]; }
        else if (i == 1) { pod.o1 = static_cast<half*>(desc->outputs[1]); pod.e1 = acc_n; pod.w1 = desc->out_n_list[1]; }
        else if (i == 2) { pod.o2 = static_cast<half*>(desc->outputs[2]); pod.e2 = acc_n; pod.w2 = desc->out_n_list[2]; }
        else { pod.o3 = static_cast<half*>(desc->outputs[3]); pod.e3 = acc_n; pod.w3 = desc->out_n_list[3]; }
      }
      if (is_pc) {
        fp8_ampere_k4_n8_split4_sm80_kernel<true>
            <<<static_cast<unsigned>(total_n >> 3), 128, 0, cu_stream>>>(
                static_cast<const half*>(desc->a_fp16),
                static_cast<const uint4*>(desc->w_codes[0]),
                static_cast<const float*>(desc->w_scales[0]), pod, desc->m, desc->k, bn, bk);
      } else {
        fp8_ampere_k4_n8_split4_sm80_kernel<false>
            <<<static_cast<unsigned>(total_n >> 3), 128, 0, cu_stream>>>(
                static_cast<const half*>(desc->a_fp16),
                static_cast<const uint4*>(desc->w_codes[0]),
                static_cast<const float*>(desc->w_scales[0]), pod, desc->m, desc->k, bn, bk);
      }
      OnecatStatus st_s4 = check_kernel_launch("fp8_ampere_k4_n8_split4_sm80");
      if (st_s4 != ONECAT_OK) return st_s4;
    } else {
    const size_t tmp_bytes =
        onecat::sm80::align_up_size(static_cast<size_t>(desc->m) * total_n * sizeof(half), 256);
    if (!desc->workspace || desc->workspace_bytes < tmp_bytes) {
      return ONECAT_ERR_INVALID_ARG;
    }
    void* combined = desc->workspace;
    void* sub_ws = static_cast<uint8_t*>(desc->workspace) + tmp_bytes;
    size_t sub_ws_bytes = desc->workspace_bytes - tmp_bytes;

    OnecatStatus st = ONECAT_ERR_UNSUPPORTED;
    if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
      st = launch_fp8_single_sm80(
          sess, desc->a_fp16, desc->w_codes[0], desc->w_scales[0], nullptr,
          combined, sub_ws, sub_ws_bytes, desc->m, total_n, desc->k,
          desc->block_n, desc->block_k, desc->layout, cu_stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_FP16) {
      OnecatGemmFp16Desc gd{desc->a_fp16, desc->w_codes[0], nullptr, combined,
                            desc->m,      total_n,          desc->k, 1.0f,
                            0.0f,         false,            true};
      st = onecat_gemm_fp16(sess, &gd, stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
      OnecatGemmBf16Desc bd{desc->a_fp16, desc->w_codes[0], nullptr, combined,
                            sub_ws,       sub_ws_bytes,     desc->m, total_n,
                            desc->k,      1.0f,             false,   false,
                            false};
      st = onecat_gemm_bf16_forward(sess, &bd, stream);
    }
    if (st != ONECAT_OK) return st;

    int32_t col_off = 0;
    for (int32_t i = 0; i < desc->num_outs; ++i) {
      const int32_t cols = desc->out_n_list[i];
      if (cols > 0 && desc->outputs[i]) {
        const dim3 grid(static_cast<unsigned>(ceil_div(cols, 256)),
                        static_cast<unsigned>(desc->m));
        copy_subcols_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
            static_cast<const half*>(combined) + col_off, total_n,
            static_cast<half*>(desc->outputs[i]), cols, desc->m, cols);
        st = check_kernel_launch("copy_subcols_fp16_kernel");
        if (st != ONECAT_OK) return st;
      }
      col_off += cols;
    }
    }
  } else {
    // 1:1 num_weights == num_outs
    const bool want_dp =
        (desc->push_world_size == 2 || desc->push_world_size == 4) &&
        desc->slot0_peer0 != nullptr && desc->push_gen != nullptr &&
        desc->num_weights == 1 && desc->outputs[0] != nullptr;
    for (int32_t i = 0; i < desc->num_weights; ++i) {
      const int32_t n = desc->w_n_list[i];
      if (n <= 0) continue;
      OnecatStatus st = ONECAT_ERR_UNSUPPORTED;
      if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
        const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
        const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
        const bool is_pc = (bn == 1 && bk >= desc->k);
        const bool is_blk = (bk == 128 || bk == 64 || bk == 32) && bn >= 8 && (bn % 8) == 0;
        if (want_dp && i == 0 && desc->layout == ONECAT_LAYOUT_FP8_QPN8 &&
            desc->m <= 8 && (n % 8) == 0 && (desc->k % 64) == 0 &&
            (is_pc || is_blk) &&
            ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 3u) == 0u)) {
          onecat::sm70::nvfp4_detail::DirectPushMailbox mb{};
          mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
          mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
          mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
          mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
          mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
          mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
          mb.push_gen = desc->push_gen;
          if (is_pc) {
            fp8_ampere_k4_n8_sm80_kernel<false, true, true>
                <<<static_cast<unsigned>(n >> 3), 128, 0, cu_stream>>>(
                    static_cast<const half*>(desc->a_fp16),
                    static_cast<const uint4*>(desc->w_codes[0]),
                    static_cast<const float*>(desc->w_scales[0]), nullptr,
                    static_cast<half*>(desc->outputs[0]), desc->m, n, desc->k, bn, bk,
                    mb, desc->push_world_size);
          } else {
            fp8_ampere_k4_n8_sm80_kernel<false, true, false>
                <<<static_cast<unsigned>(n >> 3), 128, 0, cu_stream>>>(
                    static_cast<const half*>(desc->a_fp16),
                    static_cast<const uint4*>(desc->w_codes[0]),
                    static_cast<const float*>(desc->w_scales[0]), nullptr,
                    static_cast<half*>(desc->outputs[0]), desc->m, n, desc->k, bn, bk,
                    mb, desc->push_world_size);
          }
          st = check_kernel_launch("fp8_ampere_k4_n8_dp_sm80");
          dp_already_pushed = (st == ONECAT_OK);
        } else {
          st = launch_fp8_single_sm80(
              sess, desc->a_fp16, desc->w_codes[i], desc->w_scales[i], nullptr,
              desc->outputs[i], desc->workspace, desc->workspace_bytes, desc->m, n,
              desc->k, desc->block_n, desc->block_k, desc->layout, cu_stream);
        }
      } else if (desc->weight_dtype == ONECAT_DTYPE_FP16) {
        OnecatGemmFp16Desc gd{desc->a_fp16, desc->w_codes[i], nullptr,
                              desc->outputs[i], desc->m, n, desc->k, 1.0f,
                              0.0f, false, true};
        st = onecat_gemm_fp16(sess, &gd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
        OnecatGemmBf16Desc bd{desc->a_fp16, desc->w_codes[i], nullptr,
                              desc->outputs[i], desc->workspace,
                              desc->workspace_bytes, desc->m, n, desc->k, 1.0f,
                              false, false, false};
        st = onecat_gemm_bf16_forward(sess, &bd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_INT4_AWQ ||
                 desc->weight_dtype == ONECAT_DTYPE_INT4_GPTQ ||
                 desc->weight_dtype == ONECAT_DTYPE_W8A16) {
        OnecatGemmWna16Desc wd{};
        wd.input = desc->a_fp16;
        wd.qweight = desc->w_codes[i];
        wd.scales = desc->w_scales[i];
        wd.qzeros = desc->w_zeros ? desc->w_zeros[i] : nullptr;
        wd.output = desc->outputs[i];
        wd.workspace = desc->workspace;
        wd.workspace_bytes = desc->workspace_bytes;
        wd.m = desc->m;
        wd.n = n;
        wd.k = desc->k;
        wd.bits = desc->block_n;
        wd.group_size = desc->block_k;
        wd.has_zero_point = desc->has_zero_point;
        wd.zeros_are_fp16 = desc->zeros_are_fp16;
        wd.layout = desc->layout;
        st = onecat_gemm_wna16(sess, &wd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_GGUF_RAW) {
        OnecatGemmGgufDesc gd{};
        gd.input = desc->a_fp16;
        gd.weight = desc->w_codes[i];
        gd.output = desc->outputs[i];
        gd.workspace = desc->workspace;
        gd.workspace_bytes = desc->workspace_bytes;
        gd.m = desc->m;
        gd.n = n;
        gd.k = desc->k;
        gd.ggml_type = desc->ggml_type;
        st = onecat_gemm_gguf(sess, &gd, stream);
      }
      if (st != ONECAT_OK) return st;
    }
  }

  // Optional FP16 BA tail projection (GDN in_proj_ba)
  if (desc->n_ba > 0 && desc->ba_fp16_weight && desc->out_ba) {
    OnecatGemmFp16Desc bd{desc->a_fp16, desc->ba_fp16_weight, nullptr,
                          desc->out_ba, desc->m, desc->n_ba, desc->k, 1.0f,
                          0.0f, false, true};
    OnecatStatus st = onecat_gemm_fp16(sess, &bd, stream);
    if (st != ONECAT_OK) return st;
  }

  // Optional DirectPush NVLink P2P mailbox epilogue (TP2/TP4)
  if (!dp_already_pushed && (desc->push_world_size == 2 || desc->push_world_size == 4) &&
      desc->slot0_peer0 != nullptr && desc->push_gen != nullptr &&
      desc->outputs[0] != nullptr && desc->out_n_list[0] > 0) {
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb{};
    mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
    mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
    mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
    mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
    mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
    mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
    mb.push_gen = desc->push_gen;
    const int32_t dp_n = desc->out_n_list[0];
    const size_t total = static_cast<size_t>(desc->m) * (dp_n >> 3);
    fp8_direct_push_copy_sm80_kernel<<<
        static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->outputs[0]), desc->m, dp_n, mb,
        desc->push_world_size);
    OnecatStatus st = check_kernel_launch("fp8_direct_push_copy_sm80");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus onecat_dense_linear_ex_rmsnorm(
    OnecatSession sess, const OnecatDenseLinearExDesc* desc,
    const void* norm_weight_fp16, float norm_eps, OnecatStream stream) {
  if (!sess || !desc || !norm_weight_fp16) return ONECAT_ERR_INVALID_ARG;
  if (desc->m == 0) return ONECAT_OK;
  const size_t x_bytes = onecat::sm80::align_up_size(
      static_cast<size_t>(desc->m) * desc->k * sizeof(half), 256);
  if (!desc->workspace || desc->workspace_bytes < x_bytes) {
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatRmsNormDesc nd{};
  nd.input = desc->a_fp16;
  nd.weight = norm_weight_fp16;
  nd.output = desc->workspace;
  nd.num_tokens = desc->m;
  nd.hidden_size = desc->k;
  nd.eps = norm_eps;
  nd.gemma_style = false;
  OnecatStatus st = onecat_rms_norm_fp16(&nd, stream);
  if (st != ONECAT_OK) return st;
  OnecatDenseLinearExDesc sub = *desc;
  sub.a_fp16 = desc->workspace;
  sub.workspace = static_cast<uint8_t*>(desc->workspace) + x_bytes;
  sub.workspace_bytes = desc->workspace_bytes - x_bytes;
  return onecat_dense_linear_ex(sess, &sub, stream);
}

OnecatStatus onecat_gemm_fp8_qpn8_strided_dp(
    OnecatComm comm, const OnecatGemmFp8Qpn8StridedDpDesc* desc,
    OnecatStream stream) {
  (void)comm;
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_gemm_fp8_qpn8_strided_dp: unsupported on SM80 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

}  // extern "C"

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: building blocks shared by the chunked WY prefill kernels.
//
// The steps of gdn_chunk_prefill.cu that do not depend on how the gate enters the recurrence, as
// functions on shared-memory pointers so that a second chunked delta-rule kernel can reuse them: the
// 64x64 triangular inversion on a shared-memory tile, the A_bar writer and the dynamic FP16 state
// scale per 8-column group. Nothing in this header is specific to an MMA shape: the Volta MMA wrappers
// and the accumulator built on them are in chunk_wy_volta.cuh.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::chunk_wy {

// Row stride (floats) of the 64x64 shared tile the inversion works on: odd, so that the column
// walks of the merge stages hit 0 bank conflicts.
constexpr int32_t kInvStride = 65;

// Clamp to the finite FP16 range. A NaN stays NaN: fminf / fmaxf would return the bound instead and
// hand it on as a large finite value.
__device__ __forceinline__ float clamp_fp16(float v) {
  return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

// In-place inverse of the unit lower-triangular 64x64 tile `s_A` (1 on the diagonal, the strictly
// lower part holds A, the rest is never read). 256 threads, all of them must call this. `s_tmp`
// is a 32 x kInvStride scratch tile; it may alias memory that is dead at the call (the GDN prep
// kernel reuses its P tile). Ends with a barrier, so the result is visible to every thread.
//
// 4a-1: eight warps invert eight 8x8 diagonal blocks, 4a-2: merge to four 16x16 blocks,
// 4b: merge to two 32x32 blocks, 4c: merge to the 64x64 block, each via s_tmp.
__device__ __forceinline__ void invert_unit_lower_64(float (*s_A)[kInvStride],
                                                     float (*s_tmp)[kInvStride],
                                                     int32_t tid) {
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // 4a-1: All 8 warps invert eight 8x8 diagonal blocks in parallel.
  {
    const int32_t base = warp * 8;
#pragma unroll
    for (int32_t i = 1; i < 8; ++i) {
      const int32_t r = base + i;
      const float a_rc = (lane < i) ? s_A[r][base + lane] : 0.0f;
      float sum = 0.0f;
#pragma unroll
      for (int32_t m = 1; m < i; ++m) {
        const float nl = __shfl_sync(0xFFFFFFFFu, a_rc, m);
        if (lane < m) {
          sum = __fmaf_rn(nl, s_A[base + m][base + lane], sum);
        }
      }
      if (lane < i) s_A[r][base + lane] = a_rc + sum;
      __syncwarp(0xFFFFFFFFu);
    }
  }
  __syncthreads();  // Also completes the caller's tile flush before s_tmp is written.

  // 4a-2: Merge 8x8 -> four 16x16 blocks via s_tmp (triangular bounds).
  {
    const int32_t blk = tid >> 6;
    const int32_t lr = (tid >> 3) & 7;
    const int32_t lc = tid & 7;
    const int32_t b0 = blk * 16;
    float t = s_A[b0 + 8 + lr][b0 + lc];
    for (int32_t m = lc + 1; m < 8; ++m) {
      t = __fmaf_rn(s_A[b0 + 8 + lr][b0 + m], s_A[b0 + m][b0 + lc], t);
    }
    s_tmp[blk * 8 + lr][lc] = t;
    __syncthreads();
    float a = t;
    for (int32_t m = 0; m < lr; ++m) {
      a = __fmaf_rn(s_A[b0 + 8 + lr][b0 + 8 + m], s_tmp[blk * 8 + m][lc], a);
    }
    s_A[b0 + 8 + lr][b0 + lc] = a;
    __syncthreads();
  }

  // 4b: Merge 16x16 -> two 32x32 blocks via s_tmp (triangular bounds).
  {
    const int32_t lr = tid >> 4;
    const int32_t lc = tid & 15;
    float t10 = s_A[16 + lr][lc];
    float t32 = s_A[48 + lr][32 + lc];
    for (int32_t m = lc + 1; m < 16; ++m) {
      t10 = __fmaf_rn(s_A[16 + lr][m], s_A[m][lc], t10);
      t32 = __fmaf_rn(s_A[48 + lr][32 + m], s_A[32 + m][32 + lc], t32);
    }
    s_tmp[lr][lc] = t10;
    s_tmp[16 + lr][lc] = t32;
    __syncthreads();
    float a10 = t10;
    float a32 = t32;
    for (int32_t m = 0; m < lr; ++m) {
      a10 = __fmaf_rn(s_A[16 + lr][16 + m], s_tmp[m][lc], a10);
      a32 = __fmaf_rn(s_A[48 + lr][48 + m], s_tmp[16 + m][lc], a32);
    }
    s_A[16 + lr][lc] = a10;
    s_A[48 + lr][32 + lc] = a32;
    __syncthreads();
  }

  // 4c: Merge 32x32 -> 64x64 via s_tmp (triangular bounds).
  {
    const int32_t lr = tid >> 3;
    const int32_t c_base = (tid & 7) * 4;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int32_t m = c_base; m < 32; ++m) {
      const float lhs = s_A[32 + lr][m];
      t0 = __fmaf_rn(lhs, s_A[m][c_base + 0], t0);
      t1 = __fmaf_rn(lhs, s_A[m][c_base + 1], t1);
      t2 = __fmaf_rn(lhs, s_A[m][c_base + 2], t2);
      t3 = __fmaf_rn(lhs, s_A[m][c_base + 3], t3);
    }
    s_tmp[lr][c_base + 0] = t0;
    s_tmp[lr][c_base + 1] = t1;
    s_tmp[lr][c_base + 2] = t2;
    s_tmp[lr][c_base + 3] = t3;
    __syncthreads();
    float m0 = t0, m1 = t1, m2 = t2, m3 = t3;
    for (int32_t m = 0; m < lr; ++m) {
      const float lhs = s_A[32 + lr][32 + m];
      m0 = __fmaf_rn(lhs, s_tmp[m][c_base + 0], m0);
      m1 = __fmaf_rn(lhs, s_tmp[m][c_base + 1], m1);
      m2 = __fmaf_rn(lhs, s_tmp[m][c_base + 2], m2);
      m3 = __fmaf_rn(lhs, s_tmp[m][c_base + 3], m3);
    }
    s_A[32 + lr][c_base + 0] = m0;
    s_A[32 + lr][c_base + 1] = m1;
    s_A[32 + lr][c_base + 2] = m2;
    s_A[32 + lr][c_base + 3] = m3;
    __syncthreads();
  }
}

// A_bar = inv[r][c] * beta[c] for r >= c < chunk_len, 0 elsewhere, clamped to the FP16 range, as
// row-major [token][64] FP16 rows of `a_bar_out` starting at token row `tok_base`. 256 threads.
__device__ __forceinline__ void store_a_bar(const float (*s_inv)[kInvStride],
                                            const float* s_beta,
                                            __half* __restrict__ a_bar_out,
                                            int64_t tok_base,
                                            int32_t chunk_len, int32_t tid) {
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    const int32_t idx = tid + i * 256;
    const int32_t r = idx >> 3;
    const int32_t c0 = (idx & 7) * 8;
    if (r < chunk_len) {
      auto eval_ab = [&](int32_t c) -> float {
        const float v = (r >= c && c < chunk_len) ? (s_inv[r][c] * s_beta[c]) : 0.0f;
        return clamp_fp16(v);
      };
      const half2 h01 = __floats2half2_rn(eval_ab(c0 + 0), eval_ab(c0 + 1));
      const half2 h23 = __floats2half2_rn(eval_ab(c0 + 2), eval_ab(c0 + 3));
      const half2 h45 = __floats2half2_rn(eval_ab(c0 + 4), eval_ab(c0 + 5));
      const half2 h67 = __floats2half2_rn(eval_ab(c0 + 6), eval_ab(c0 + 7));
      *reinterpret_cast<uint4*>(a_bar_out + (tok_base + r) * 64 + c0) =
          make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23),
                     *reinterpret_cast<const uint32_t*>(&h45),
                     *reinterpret_cast<const uint32_t*>(&h67));
    }
  }
}

// Dynamic FP16 scale of the recurrent state for one 8-column quad: `warp_max[w][quad]` holds the
// max |value| each of the eight warps saw in that quad. Returns the scale (sc = max / 64, so the
// FP16 operand stays <= 64), its inverse, and whether any lane of the warp holds a non-zero state.
__device__ __forceinline__ void slice_q_scale(const float (*warp_max)[4],
                                              int32_t quad, float& sc,
                                              float& inv_sc, bool& has_h) {
  const float qm =
      fmaxf(fmaxf(fmaxf(warp_max[0][quad], warp_max[1][quad]),
                  fmaxf(warp_max[2][quad], warp_max[3][quad])),
            fmaxf(fmaxf(warp_max[4][quad], warp_max[5][quad]),
                  fmaxf(warp_max[6][quad], warp_max[7][quad])));
  // Only an empty slice is skipped. fmaxf drops a NaN next to a number, so the maximum is NaN only
  // for a slice of NaNs: that one is not empty, and any scale keeps its values NaN. A slice of NaNs and
  // zeros still counts as empty.
  const bool used = !(qm <= 1e-30f);
  const float magnitude = (qm > 1e-30f) ? qm : 64.0f;
  sc = used ? (magnitude * (1.0f / 64.0f)) : 0.0f;
  inv_sc = used ? (64.0f / magnitude) : 0.0f;
  has_h = (__any_sync(0xFFFFFFFFu, used) != 0);
}

}  // namespace onecat::chunk_wy

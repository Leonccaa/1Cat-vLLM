// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: the mma.m8n8k4 part of the chunked WY prefill kernels.
//
// Moved out of gdn_chunk_prefill.cu: the HMMA m8n8k4 wrappers, the explicit 8-register
// accumulator built on them and the max over the lanes that hold one 8-column group of such a
// fragment. A native Turing kernel (`*_sm75.cu`) uses mma.m16n8k8 from csrc/sm75/kernels/common/sm75_mma.cuh
// and must not include this header; what it can share is in chunk_wy_common.cuh.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::chunk_wy {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
__device__ __forceinline__ void gdn_mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_m8n8k4_rr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_m8n8k4_cr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void gdn_mma_m8n8k4_rc(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
__device__ __forceinline__ void gdn_mma_m8n8k4_rr(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
__device__ __forceinline__ void gdn_mma_m8n8k4_cr(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
#endif

__device__ __forceinline__ float quad_reduce_max_abs(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
  return val;
}

// Explicit 8-register MMA accumulator (ZERO arrays -> guaranteed lmem == 0).
struct GdnMma8x32 {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
  }

  // Per-row scale in the state layout of the recurrence kernels: v0, v1, v4, v5 sit in one K row,
  // v2, v3, v6, v7 in another (a per-channel gate decays the K rows of the state).
  __device__ __forceinline__ void scale_rows(float s_lo, float s_hi) {
    v0 *= s_lo;
    v1 *= s_lo;
    v4 *= s_lo;
    v5 *= s_lo;
    v2 *= s_hi;
    v3 *= s_hi;
    v6 *= s_hi;
    v7 *= s_hi;
  }

  __device__ __forceinline__ float max_abs() const {
    const float a01 = fmaxf(fabsf(v0), fabsf(v1));
    const float a23 = fmaxf(fabsf(v2), fabsf(v3));
    const float a45 = fmaxf(fabsf(v4), fabsf(v5));
    const float a67 = fmaxf(fabsf(v6), fabsf(v7));
    return fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
  }

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_cr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_cr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void store_scaled_half_smem(
      __half* __restrict__ dst, int32_t stride, int32_t k0, int32_t r_e,
      int32_t r_o, int32_t c0, float inv_sc) const {
    *reinterpret_cast<half2*>(dst + (k0 + r_e) * stride + c0 + 0) =
        __floats2half2_rn(v0 * inv_sc, v1 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_e) * stride + c0 + 4) =
        __floats2half2_rn(v4 * inv_sc, v5 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_o) * stride + c0 + 0) =
        __floats2half2_rn(v2 * inv_sc, v3 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_o) * stride + c0 + 4) =
        __floats2half2_rn(v6 * inv_sc, v7 * inv_sc);
  }
};

}  // namespace onecat::chunk_wy

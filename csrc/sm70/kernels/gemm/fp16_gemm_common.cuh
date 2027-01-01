// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Volta SM70 MMA helpers for FP16 GEMM layered over fp16_gemm_core.cuh.
#pragma once

#include "kernels/gemm/fp16_gemm_core.cuh"
#include "../common/sm70_common.cuh"

namespace onecat::sm70::fp16_detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
static __device__ __forceinline__ void fp16_mma_m8n8k4_rc(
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
#else
static __device__ __forceinline__ void fp16_mma_m8n8k4_rc(
    float&, float&, float&, float&, float&, float&, float&, float&, uint32_t,
    uint32_t, uint32_t, uint32_t) {}
#endif

static __device__ __forceinline__ void hmma_k8_smem_step(
    const uint4* smem_u4, int sb_cur, int sa_cur, int rd_b, int rd_a,
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5,
    float& c6, float& c7) {
  const uint4 w0 = smem_u4[sb_cur + rd_b];
  const uint4 a0 = smem_u4[sa_cur + rd_a];
  fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, a0.x, a0.y, w0.x, w0.y);
  fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, a0.z, a0.w, w0.z, w0.w);
}

static __device__ __forceinline__ void hmma_k16_smem_step(
    const uint4* smem_u4, int sb_cur, int sa_cur, int rd_b0, int rd_a0,
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5,
    float& c6, float& c7) {
  hmma_k8_smem_step(smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4,
                    c5, c6, c7);
  hmma_k8_smem_step(smem_u4, sb_cur, sa_cur, rd_b0 ^ 1, rd_a0 ^ 1, c0, c1, c2,
                    c3, c4, c5, c6, c7);
}

static __device__ __forceinline__ float m8_clamped_relu2(float x, float lim) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (lim > 0.0f) ? (lim * tanhf(xf / lim)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

// Internal cross-TU host launcher for skinny/tiny-N FP16 decode paths.
// Sets *handled = true if a decode kernel was launched.

}  // namespace onecat::sm70::fp16_detail

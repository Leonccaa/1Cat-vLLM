// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — Volta SM70 MMA (m8n8k4) helpers layered over core_common.cuh.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
#pragma once

#include "kernels/common/core_common.cuh"

namespace onecat {
namespace sm70 {

// Volta SM70 native m8n8k4 FP16->FP32 TensorCore MMA instruction.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  #define ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a0, a1, \
                                     b0, b1)                                 \
    asm volatile(                                                            \
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                   \
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                    \
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                       \
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5),        \
          "+f"(c6), "+f"(c7)                                                 \
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1))
#else
  #define ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a0, a1, \
                                     b0, b1)                                 \
    do {                                                                     \
      (void)(c0);                                                            \
      (void)(c1);                                                            \
      (void)(c2);                                                            \
      (void)(c3);                                                            \
      (void)(c4);                                                            \
      (void)(c5);                                                            \
      (void)(c6);                                                            \
      (void)(c7);                                                            \
      (void)(a0);                                                            \
      (void)(a1);                                                            \
      (void)(b0);                                                            \
      (void)(b1);                                                            \
    } while (0)
#endif

// Explicit 8-register accumulator struct to ensure zero local-memory spill
// when invoking ONECAT_SM70_MMA_M8N8K4_F32.
struct MmaAcc8 {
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

  __device__ __forceinline__ void mma(uint32_t a0, uint32_t a1, uint32_t b0,
                                      uint32_t b1) {
    ONECAT_SM70_MMA_M8N8K4_F32(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void add(const MmaAcc8& other) {
    v0 += other.v0;
    v1 += other.v1;
    v2 += other.v2;
    v3 += other.v3;
    v4 += other.v4;
    v5 += other.v5;
    v6 += other.v6;
    v7 += other.v7;
  }

  // Scatter this quadpair's 8x8 C fragment into shared memory buffer
  // `dst[row * stride + quadpair * 8 + col]`.
  __device__ __forceinline__ void store_smem(float* dst, int row_off,
                                             int stride, int lane) const {
    const int qp_col = ((lane >> 2) & 3) * 8;
    const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int c_base = qp_col + (((lane >> 1) & 1) << 1);
    dst[(r_base + 0) * stride + c_base + 0] = v0;
    dst[(r_base + 0) * stride + c_base + 1] = v1;
    dst[(r_base + 2) * stride + c_base + 0] = v2;
    dst[(r_base + 2) * stride + c_base + 1] = v3;
    dst[(r_base + 0) * stride + c_base + 4] = v4;
    dst[(r_base + 0) * stride + c_base + 5] = v5;
    dst[(r_base + 2) * stride + c_base + 4] = v6;
    dst[(r_base + 2) * stride + c_base + 5] = v7;
  }

  // Scatter this quadpair's 8x8 C fragment into `dst[row * TileCols + col]`,
  // supporting both 32-column (4 quadpairs/tile) and 16-column (2
  // quadpairs/tile).
  template <int TileCols>
  __device__ __forceinline__ void store_smem_tile(float* dst, int row_off,
                                                  int lane) const {
    static_assert(TileCols == 16 || TileCols == 32,
                  "TileCols must be 16 or 32");
    constexpr int kQuadsMask = (TileCols / 8) - 1;
    const int qp_col = (((lane >> 2) & 3) & kQuadsMask) * 8;
    const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int c_base = qp_col + (((lane >> 1) & 1) << 1);
    dst[(r_base + 0) * TileCols + c_base + 0] = v0;
    dst[(r_base + 0) * TileCols + c_base + 1] = v1;
    dst[(r_base + 2) * TileCols + c_base + 0] = v2;
    dst[(r_base + 2) * TileCols + c_base + 1] = v3;
    dst[(r_base + 0) * TileCols + c_base + 4] = v4;
    dst[(r_base + 0) * TileCols + c_base + 5] = v5;
    dst[(r_base + 2) * TileCols + c_base + 4] = v6;
    dst[(r_base + 2) * TileCols + c_base + 5] = v7;
  }
};

}  // namespace sm70
}  // namespace onecat

// SPDX-License-Identifier: Apache-2.0
// Volta (mma.m8n8k4) building blocks of the tensor-core decode GEMMs whose weights are the MMA
// operand A (rows = output columns) and whose activations are the operand B (columns = tokens):
// fp16_dense_tc.cu today, the block-scaled FP8 decode GEMM next. The warp is four quad pairs; QP q
// reads the 16 K of chunk q of a 64-K window, a thread supplies row j of operand A and column j of
// operand B. STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
#pragma once

#include <cuda_fp16.h>

#include "../common/sm70_common.cuh"

namespace onecat::sm70::dense_tc {

using onecat::sm70::MmaAcc8;

// acc += A(8 rows x 16 K) * B(16 K x 8 tokens) for an FP16 row: its 16 K are two 16-byte loads,
// K 0..7 and 8..15; four m8n8k4 steps.
__device__ __forceinline__ void mma_chunk_fp16(MmaAcc8& acc, const uint4 w_first,
                                               const uint4 w_second, const uint4 x_first,
                                               const uint4 x_second) {
  acc.mma(w_first.x, w_first.y, x_first.x, x_first.y);
  acc.mma(w_first.z, w_first.w, x_first.z, x_first.w);
  acc.mma(w_second.x, w_second.y, x_second.x, x_second.y);
  acc.mma(w_second.z, w_second.w, x_second.z, x_second.w);
}

// Sum over the four QPs (lane bits 2 and 3).
__device__ __forceinline__ float sum_quad_pairs(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 8);
}

__device__ __forceinline__ void reduce_quad_pairs(MmaAcc8& v) {
  v.v0 = sum_quad_pairs(v.v0);
  v.v1 = sum_quad_pairs(v.v1);
  v.v2 = sum_quad_pairs(v.v2);
  v.v3 = sum_quad_pairs(v.v3);
  v.v4 = sum_quad_pairs(v.v4);
  v.v5 = sum_quad_pairs(v.v5);
  v.v6 = sum_quad_pairs(v.v6);
  v.v7 = sum_quad_pairs(v.v7);
}

}  // namespace onecat::sm70::dense_tc

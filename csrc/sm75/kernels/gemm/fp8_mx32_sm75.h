// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing side of ONECAT_LAYOUT_FP8_MX32 (MXFP8: FP8 E4M3 weight [N, K] with one
// E8M0 exponent byte per 1 x 32 block) behind onecat_gemm_fp8.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "onecat/ops_gemm.h"

namespace onecat::sm75::gemm_detail {

// Rows of a decode step: up to here every call runs on the direct path.
inline constexpr int kMx32DecodeMaxRows = 16;
// Rows up to which a call with a prefill workspace can stay on the direct path
// instead of dequantising the whole weight for cuBLAS
// (mx32_direct_rows_sm75 says for which calls).
inline constexpr int kMx32DirectMaxRows = 48;

// The MX32 block shape; anything else is a caller error.
inline bool mx32_blocks_valid(int k, int block_n, int block_k) {
  return block_n == 1 && block_k == 32 && (k % 32) == 0;
}

// Whether a call of more than kMx32DecodeMaxRows and at most kMx32DirectMaxRows
// rows that carries a prefill workspace stays on the direct path: where the
// tensor cores are the faster way (codes and input they take, whole 128-K steps
// with word-aligned scales, and no long K on a weight of few outputs; timed on
// RTX 8000), and for an input off a 16-byte boundary, which cuBLAS refuses. M
// does not enter.
bool mx32_direct_rows_sm75(const OnecatGemmFp8Desc* desc, int sm_count);

// The call without a workspace, on the device the caller made current: tensor
// cores for the weights they serve, else the CUDA-core GEMV. Arguments are
// those of a validated onecat_gemm_fp8 call; `sm_count` belongs to the
// stream's device.
OnecatStatus launch_fp8_mx32_direct_sm75(const OnecatGemmFp8Desc* desc,
                                         int sm_count, cudaStream_t stream);

// Weight rows [n_offset, n_offset + n_count) as FP16 [n_count, K].
OnecatStatus launch_fp8_mx32_dequant_sm75(const uint8_t* codes,
                                          const uint8_t* scales, half* out,
                                          int n_offset, int n_count, int k,
                                          cudaStream_t stream);

}  // namespace onecat::sm75::gemm_detail

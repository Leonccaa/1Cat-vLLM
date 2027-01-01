// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the two kernels of onecat_gemm_fp16_rows share: up to 16 rows
// (fp16_rows_decode.cu) and up to 256 (fp16_rows_verify.cu).

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "fp8_gemm_common.cuh"
#include "onecat/runtime.h"

namespace onecat::sm70::fp16_rows {

constexpr int kDecodeRows = 16;   // up to here fp16_rows_decode.cu
constexpr int kVerifyRows = 256;  // and up to here fp16_rows_verify.cu
constexpr int kWindow = 64;       // columns a warp reads at a time

struct RowsPod {
  const half* w[3];
  int end[3];      // first row after each matrix
  const half* w1;  // beside w[0]
  const half* a;
  const half* a1;  // K-concat: input of w1; else of the rows from `split_a` on
  int lda, lda1;
  int split_a;
  int m, n, k, k0;
  int interleave;
  float clamp;   // applied to the rows from `split_a` on
  int out_fp32;  // bit i: output i is FP32
};

// 17 to 256 rows. `shape` >= 0 (benchmarks, tests) sets the blocks: tiles of
// tokens * 10000 + pairs of row groups * 100 + warps that share the columns.
OnecatStatus launch_verify(const RowsPod& d, const fp8_detail::SplitOutPod& out,
                           int shape, cudaStream_t stream);

}  // namespace onecat::sm70::fp16_rows

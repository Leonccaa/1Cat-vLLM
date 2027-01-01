// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): FP16 GEMM of a few rows, or of few output columns, on tensor cores
// (fp16_tc_sm75.cu).
#pragma once

#include <cuda_runtime.h>

#include "onecat/ops_gemm.h"

namespace onecat::sm75::fp16_tc {

// Launches the call if the tensor cores serve it (*handled then is true), else leaves it to the
// caller's kernels. The current device is the one of `stream`.
OnecatStatus try_launch(OnecatSession sess, const OnecatGemmFp16Desc* desc, cudaStream_t stream,
                        bool* handled);

}  // namespace onecat::sm75::fp16_tc

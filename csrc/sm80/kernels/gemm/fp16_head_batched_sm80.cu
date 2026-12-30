// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L2 FP16 head-batched GEMM of the sm_80 library: cuBLAS only, no kernel of its own.
#include "kernels/gemm/fp16_head_batched_cublas.cuh"

extern "C" OnecatStatus onecat_gemm_fp16_head_batched(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc,
    OnecatStream stream) {
  return onecat::head_batched::run_head_batched_cublas(sess, desc, stream);
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) INT8-QPN8 GEMM on mma.sync.m16n8k8 for the pre-pack of
// onecat_int8_qpn8_quant_pack_fp16 of this backend: signed codes
// [N/32][K/16][32 columns][16 k], one FP16 scale per column and 128-K block
// [K/128][N].
#pragma once

#include "kernels/gemm/qpn_multi_out_sm75.cuh"
#include "onecat/ops_gemm.h"

#include <cstdint>

namespace onecat::sm75 {

// Whether the kernel of 1 to 8 rows takes this shape: k % 128 == 0, n % 32 == 0
// (at most 5760 for a single row) and `a_fp16` aligned to 16 bytes.
bool int8_qpn8_few_rows_serves(const void* a_fp16, int32_t m, int32_t n,
                               int32_t k);

// Whether the kernel of 17 to 64 rows takes this shape: n >= 1024, every output
// a multiple of 32 columns wide and aligned to 8 bytes, k >= 1024 with
// k % 128 == 0 and `a_fp16` aligned to 16 bytes.
bool int8_qpn8_rows_serves(const void* a_fp16, const MultiOutPod& mo,
                           int32_t m, int32_t n, int32_t k);

// Both launchers require the matching *_serves shape.
OnecatStatus launch_int8_qpn8_few_rows(const half* a_fp16, const void* codes,
                                       const half* scales_f16,
                                       const MultiOutPod& mo, int32_t m,
                                       int32_t n, int32_t k, float alpha,
                                       OnecatStream stream);

OnecatStatus launch_int8_qpn8_rows(const half* a_fp16, const void* codes,
                                   const half* scales_f16,
                                   const MultiOutPod& mo, int32_t m, int32_t n,
                                   int32_t k, float alpha, OnecatStream stream);

}  // namespace onecat::sm75

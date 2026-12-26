// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Launchers for dense Per-Channel FP8-QPN8 & INT8-QPN8 row-streamed HMMA884
// GEMM of 17 to 256 rows (SM70, zero workspace, zero split-K reduce launch).
#pragma once

#include "dense_tiled_hmma.cuh"

namespace onecat::sm70::dense_detail {

// Per-Channel FP8-QPN8 (`block_n == 1 && block_k >= k`) single-launch GEMM
// with double-buffered SMEM activations, zero scale loads inside the K-loop,
// and exact FP32 per-channel scaling in the epilogue (Standard, Multi-Output,
// Fused Gate+Up SiLU-Mul, and TP2/TP4 DirectPush).
OnecatStatus launch_fp8_per_channel_rows(const uint8_t* codes,
                                         const float* scales_f32,
                                         const half* a_fp16,
                                         const MultiOutPod& mo, half* out_k16,
                                         DirectPushMailbox mb,
                                         int32_t push_world, bool fuse_silu_mul,
                                         int m, int n_out, int k,
                                         cudaStream_t stream);

// Signed INT8-QPN8 (`K=128` FP16 group scales) single-launch GEMM for DFlash2
// draft & context KV projections (`M = 17..128`, zero workspace, 100% SM
// saturation across `dflash2.fc` K=25600 and all draft linears).
OnecatStatus launch_int8_qpn8_rows(const uint8_t* codes, const half* scales_f16,
                                   const half* a_fp16, const MultiOutPod& mo,
                                   float alpha, int m, int n_out, int k,
                                   cudaStream_t stream);

}  // namespace onecat::sm70::dense_detail

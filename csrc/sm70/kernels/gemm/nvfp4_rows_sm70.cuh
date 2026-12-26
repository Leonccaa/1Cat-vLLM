// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Launcher of the dense NVFP4 (QPN2) GEMM of 17 to 512 rows (SM70).
#pragma once

#include "dense_tiled_hmma.cuh"

namespace onecat::sm70::dense_detail {

// output = a [m, k] x weight, cut into `mo`; with `fuse_silu_mul` the weight
// holds the gate and then the up projection, each `n_out` wide, and `out_k16`
// may take a K16-packed twin. Needs neither workspace nor K16-packed input.
// ONECAT_ERR_UNSUPPORTED, with nothing launched, for shapes that other kernels
// serve as fast or faster.
OnecatStatus launch_nvfp4_rows(const uint8_t* codes, const uint8_t* scales,
                               float global_scale, const half* a_fp16,
                               const MultiOutPod& mo, half* out_k16,
                               DirectPushMailbox mb, int32_t push_world,
                               bool fuse_silu_mul, int m, int n_out, int k,
                               cudaStream_t stream);

}  // namespace onecat::sm70::dense_detail

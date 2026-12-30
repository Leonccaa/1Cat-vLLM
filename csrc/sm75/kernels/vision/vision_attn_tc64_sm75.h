// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "onecat/ops_vision.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::sm75 {

// The head_dim 64 kernel below serves only q, k, v and output that all start on a multiple of this many
// bytes (one row of a head). With 16, 32 or 64 bytes it is slower than the kernel of
// vision_attn_tc_sm75.cu on calls with many small images, so that one keeps such buffers.
inline constexpr uintptr_t kVisionTc64Alignment = 128;

// Turing kernel of the varlen vision self-attention for head_dim 64. Arguments are validated by the
// caller: q, k, v, output `[total_tokens, num_heads, 64]` FP16, aligned to kVisionTc64Alignment.
OnecatStatus launch_vision_varlen_sdpa_tc64(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t total_tokens,
    int32_t num_images, int32_t num_heads, float softmax_scale,
    cudaStream_t stream);

}  // namespace onecat::sm75

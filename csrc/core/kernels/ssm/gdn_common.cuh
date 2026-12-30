// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 SSM/GDN Common Device Helpers & Internal Launchers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include "kernels/common/core_common.cuh"

#include <cstdint>

// ============================================================================
// Canonical SM70 Primitives Imported from sm70_common.cuh (lmem == 0)
// ============================================================================

using onecat::sm70::sigmoid_f32;
using onecat::sm70::silu_f32;
using onecat::sm70::softplus_f32;
using onecat::sm70::warp_reduce_sum;

namespace onecat::gdn_detail {

OnecatStatus try_launch_gdn_chunk_prefill(const OnecatGdnStepDesc* desc,
                                          int target_dev,
                                          cudaStream_t cu_stream,
                                          bool state_vk,
                                          bool* ran_chunked_wy);
// Whether that function takes sequences shorter than a chunk of 64 tokens too.
bool takes_short_prompts(bool state_vk);

#ifdef ONECAT_SM80_BACKEND
OnecatStatus try_launch_gdn_decode_splitv_sm80(const OnecatGdnStepDesc* desc,
                                               cudaStream_t cu_stream,
                                               bool* ran_splitv);
OnecatStatus try_launch_gdn_decode_vk_sm80(const OnecatGdnStepDesc* desc,
                                           cudaStream_t cu_stream,
                                           bool* ran_vk);
#endif

}  // namespace onecat::gdn_detail

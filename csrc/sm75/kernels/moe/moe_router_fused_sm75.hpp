// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Host interface of the fused MoE router kernels of moe_router_fused_sm75.cu.
#pragma once

#include "onecat/ops_moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace onecat::sm75 {

// Rows up to which router_fused_launch also writes perm / gids / goff. Above it, it writes the
// logits, shared_out, the weights and the expert id of every slot into perm; the caller builds the plan.
inline constexpr int32_t kRouterFusedPlanRows = 512;

// Shapes whose weights onecat_router_pack_fp16_weights reorders for these kernels.
bool router_fused_shape(int32_t num_experts, int32_t hidden_size, int32_t shared_inter,
                        int32_t top_k);

size_t router_fused_scratch_bytes();

// desc->rw_packed / sw_packed in packed order. router_out may be null for up to 8 rows; scratch is
// needed up to 16 rows.
OnecatStatus router_fused_launch(const OnecatMoeRouterPlanDesc* desc, int32_t shared_inter,
                                 cudaStream_t stream);

// Router weights [256, 2048] and one 256-row slice of the shared gate/up weights.
OnecatStatus router_fused_pack(const void* src_rw, void* dst_rw, const void* src_sw, void* dst_sw,
                               cudaStream_t stream);

}  // namespace onecat::sm75

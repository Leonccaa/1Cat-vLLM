// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Gated activation of the Turing NVFP4 and MXFP4 MoE kernels: SwiGLU with the
// optional clamp of gate and up, or GeGLU (not clamped). NaN in either operand
// stays NaN.
#pragma once

#include "onecat/ops_moe.h"

#include "kernels/common/sm75_mma.cuh"

namespace onecat::sm75::moe_detail {

static __device__ __forceinline__ float apply_gated_act(
    float g, float u, float swiglu_limit, OnecatMoeActivation act) {
  if (act == ONECAT_MOE_ACT_GEGLU) return onecat::sm75::gelu_tanh_f32(g) * u;
  if (swiglu_limit > 0.0f) {
    if (g > swiglu_limit) g = swiglu_limit;
    if (u > swiglu_limit) u = swiglu_limit;
    if (u < -swiglu_limit) u = -swiglu_limit;
  }
  return onecat::sm75::silu_f32(g) * u;
}

}  // namespace onecat::sm75::moe_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — SM70 Row-Trellis (LookAtMyQuant 32GB) 2..3 bit Latent MoE.
//
// Prepacks the per-row bit streams into word-major layout for coalesced reads,
// applies the forward Hadamard rotation to activations (packed weights already
// live in the rotated basis), then computes the non-gated Clamped-ReLU^2
// 2-matrix latent MoE via a 12-bit state lookup against a 4096-entry codebook.
//
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero cudaMalloc / host sync.
// lmem == 0B, regs <= 128.

#include "kernels/common/core_common.cuh"
#include "moe_fused_common.cuh"

#include <algorithm>
#include <cstdint>

void onecat_moe_latent_fused_router(
    const float* logits, const float* biases, int32_t* out_ids, float* out_weights,
    int32_t* perm, int32_t* gids, int32_t* goff, int M, int E, int top_k,
    int ngroups_max, float routed_scale, cudaStream_t cu);

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int kRates = 5;
constexpr int kSgBits[kRates] = {64, 72, 80, 88, 96};
__device__ __constant__ int dSgBits[kRates] = {64, 72, 80, 88, 96};
// Precomputed reversed intra-SG bit offsets for all 5 rates (32 columns each).
__device__ __constant__ int dSgOff[kRates][32] = {
    {62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0},
    {70, 68, 66, 63, 61, 59, 57, 54, 52, 50, 48, 45, 43, 41, 39, 36, 34, 32, 30, 27, 25, 23, 21, 18, 16, 14, 12, 9, 7, 5, 3, 0},
    {78, 75, 73, 70, 68, 65, 63, 60, 58, 55, 53, 50, 48, 45, 43, 40, 38, 35, 33, 30, 28, 25, 23, 20, 18, 15, 13, 10, 8, 5, 3, 0},
    {86, 83, 80, 77, 75, 72, 69, 66, 64, 61, 58, 55, 53, 50, 47, 44, 42, 39, 36, 33, 31, 28, 25, 22, 20, 17, 14, 11, 9, 6, 3, 0},
    {93, 90, 87, 84, 81, 78, 75, 72, 69, 66, 63, 60, 57, 54, 51, 48, 45, 42, 39, 36, 33, 30, 27, 24, 21, 18, 15, 12, 9, 6, 3, 0},
};

__device__ __forceinline__ float clamped_relu2(float xf, float limit) {
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

// Paley order 12 (S + I), used for K=768 = 64 x 12.
__device__ const float kPaley12[144] = {
    1,1,1,1,1,1,1,1,1,1,1,1,
    -1,1,1,-1,1,1,1,-1,-1,-1,1,-1,
    -1,-1,1,1,-1,1,1,1,-1,-1,-1,1,
    -1,1,-1,1,1,-1,1,1,1,-1,-1,-1,
    -1,-1,1,-1,1,1,-1,1,1,1,-1,-1,
    -1,-1,-1,1,-1,1,1,-1,1,1,1,-1,
    -1,-1,-1,-1,1,-1,1,1,-1,1,1,1,
    -1,1,-1,-1,-1,1,-1,1,1,-1,1,1,
    -1,1,1,-1,-1,-1,1,-1,1,1,-1,1,
    -1,1,1,1,-1,-1,-1,1,-1,1,1,-1,
    -1,-1,1,1,1,-1,-1,-1,1,-1,1,1,
    -1,1,-1,1,1,1,-1,-1,-1,1,-1,1};

__device__ const float kSigns768[768] = {
  1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f

};
__device__ const float kSigns4096[4096] = {
  1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,
  1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,
  1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,
  1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,
  1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,-1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,
  -1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,
  -1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,
  1.0f,1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
  1.0f,-1.0f,1.0f,1.0f,-1.0f,1.0f,1.0f,-1.0f,-1.0f,-1.0f,-1.0f,1.0f,-1.0f,-1.0f,-1.0f,1.0f

};

// Forward Hadamard rotation dst[row,:] = H_K * src[row,:] with K=768 or 4096.
__global__ __launch_bounds__(256, 4) void trellis_rotate_kernel(
    const half* __restrict__ src, half* __restrict__ dst, int rows, int K) {
  __shared__ float sm[4096];
  const int tid = static_cast<int>(threadIdx.x);
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const half* s = src + static_cast<size_t>(row) * K;
    half* d = dst + static_cast<size_t>(row) * K;
    for (int i = tid; i < K; i += static_cast<int>(blockDim.x)) {
      sm[i] = __half2float(s[i]) * __ldg((K == 768) ? (kSigns768 + i) : (kSigns4096 + i));
    }
    __syncthreads();
    if (K == 768) {
      for (int stride = 1; stride < 64; stride <<= 1) {
        for (int j = tid; j < 384; j += static_cast<int>(blockDim.x)) {
          const int col = j % 12;
          const int rr = j / 12;
          const int low = rr & (stride - 1);
          const int r = ((rr & ~(stride - 1)) << 1) | low;
          const int partner = r | stride;
          const float u = sm[r * 12 + col];
          const float v = sm[partner * 12 + col];
          sm[r * 12 + col] = u + v;
          sm[partner * 12 + col] = u - v;
        }
        __syncthreads();
      }
      for (int flat = tid; flat < 768; flat += static_cast<int>(blockDim.x)) {
        const int r = flat / 12;
        const int col = flat % 12;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 12; ++j) acc += __ldg(kPaley12 + col * 12 + j) * sm[r * 12 + j];
        d[r * 12 + col] = __float2half_rn(acc * 0.036177218f);  // 1/sqrt(768)
      }
    } else {
      for (int stride = 1; stride < K; stride <<= 1) {
        for (int j = tid; j < (K >> 1); j += static_cast<int>(blockDim.x)) {
          const int low = j & (stride - 1);
          const int i = ((j & ~(stride - 1)) << 1) | low;
          const int partner = i | stride;
          const float u = sm[i];
          const float v = sm[partner];
          sm[i] = u + v;
          sm[partner] = u - v;
        }
        __syncthreads();
      }
      for (int i = tid; i < K; i += static_cast<int>(blockDim.x)) {
        d[i] = __float2half_rn(sm[i] * rsqrtf(static_cast<float>(K)));
      }
    }
    __syncthreads();
  }
}

// Full-width Hadamard rotation assembled from rank-major all-gather blocks:
// blocks[(b * S + slot) * I_loc + c] holds rank b's contiguous I_loc slice of
// the full intermediate row. Emits this rank's rotated slice to dst.
__global__ __launch_bounds__(256, 4) void trellis_rotate_gathered_kernel(
    const half* __restrict__ blocks, half* __restrict__ dst, int S, int I_loc,
    int tp_size, int rank) {
  __shared__ float sm[4096];
  const int full = I_loc * tp_size;
  const int tid = static_cast<int>(threadIdx.x);
  const float inv = rsqrtf(static_cast<float>(full));
  for (int slot = static_cast<int>(blockIdx.x); slot < S;
       slot += static_cast<int>(gridDim.x)) {
    for (int i = tid; i < full; i += 256) {
      const int b = i / I_loc;
      const int c = i - b * I_loc;
      const size_t src = (static_cast<size_t>(b) * S + slot) * I_loc + c;
      sm[i] = __half2float(blocks[src]) * __ldg(kSigns4096 + i);
    }
    __syncthreads();
    for (int stride = 1; stride < full; stride <<= 1) {
      for (int j = tid; j < (full >> 1); j += static_cast<int>(blockDim.x)) {
        const int low = j & (stride - 1);
        const int i = ((j & ~(stride - 1)) << 1) | low;
        const int partner = i | stride;
        const float u = sm[i];
        const float v = sm[partner];
        sm[i] = u + v;
        sm[partner] = u - v;
      }
      __syncthreads();
    }
    const int base = rank * I_loc;
    for (int c = tid; c < I_loc; c += 256) {
      dst[static_cast<size_t>(slot) * I_loc + c] =
          __float2half_rn(sm[base + c] * inv);
    }
    __syncthreads();
  }
}

// Local slice of the decomposed TP rotation: multiply signs for the rank's
// contiguous K-wide slice, apply normalized H_K, and store FP16 in place.
__global__ __launch_bounds__(256, 4) void trellis_rotate_chunk_kernel(
    const half* __restrict__ src, half* __restrict__ dst, int rows, int K,
    int sign_offset) {
  extern __shared__ float sm[];
  const int tid = static_cast<int>(threadIdx.x);
  const float inv = rsqrtf(static_cast<float>(K));
  for (int row = static_cast<int>(blockIdx.x); row < rows;
       row += static_cast<int>(gridDim.x)) {
    const half* s = src + static_cast<size_t>(row) * K;
    half* d = dst + static_cast<size_t>(row) * K;
    for (int i = tid; i < K; i += static_cast<int>(blockDim.x)) {
      sm[i] = __half2float(s[i]) * __ldg(kSigns4096 + sign_offset + i);
    }
    __syncthreads();
    for (int stride = 1; stride < K; stride <<= 1) {
      for (int j = tid; j < (K >> 1); j += static_cast<int>(blockDim.x)) {
        const int low = j & (stride - 1);
        const int i = ((j & ~(stride - 1)) << 1) | low;
        const int partner = i | stride;
        const float u = sm[i];
        const float v = sm[partner];
        sm[i] = u + v;
        sm[partner] = u - v;
      }
      __syncthreads();
    }
    for (int i = tid; i < K; i += static_cast<int>(blockDim.x)) {
      d[i] = __float2half_rn(sm[i] * inv);
    }
    __syncthreads();
  }
}

// Cross-rank H_tp mix of already locally rotated blocks: output rank's slice of
// H_tp x [blocks_0 .. blocks_{tp-1}] with the remaining 1/sqrt(tp) factor.
__global__ __launch_bounds__(256, 4) void trellis_mix_gathered_kernel(
    const half* __restrict__ blocks, half* __restrict__ dst, int S, int I,
    int tp_size, int rank) {
  const int tid = static_cast<int>(threadIdx.x);
  const float inv = rsqrtf(static_cast<float>(tp_size));
  for (int slot = static_cast<int>(blockIdx.x); slot < S;
       slot += static_cast<int>(gridDim.x)) {
    for (int c = tid; c < I; c += static_cast<int>(blockDim.x)) {
      float acc = 0.0f;
      for (int b = 0; b < tp_size; ++b) {
        const float z = __half2float(
            blocks[(static_cast<size_t>(b) * S + slot) * I + c]);
        acc += (__popc(b & rank) & 1) ? -z : z;
      }
      dst[static_cast<size_t>(slot) * I + c] = __float2half_rn(acc * inv);
    }
  }
}

// Word-major prepack: raw [E, N, words_per_row] -> dst [E, words_per_row, N].
__global__ __launch_bounds__(256, 4) void trellis_prepack_kernel(
    const uint32_t* __restrict__ raw_codes, const half* __restrict__ raw_scales,
    uint32_t* __restrict__ dst_codes, half* __restrict__ dst_scales,
    int E, int N, int words_per_row) {
  const int w = static_cast<int>(blockIdx.x);
  const int e = static_cast<int>(blockIdx.y);
  for (int n = static_cast<int>(threadIdx.x); n < N; n += blockDim.x) {
    dst_codes[(static_cast<size_t>(e) * words_per_row + w) * N + n] =
        raw_codes[(static_cast<size_t>(e) * N + n) * words_per_row + w];
    if (w == 0) dst_scales[static_cast<size_t>(e) * N + n] = raw_scales[static_cast<size_t>(e) * N + n];
  }
}

__global__ __launch_bounds__(128, 4) void trellis_count_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts, int S, int E) {
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += gridDim.x * blockDim.x) {
    const int e = expert_ids[i];
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
  }
}

__global__ __launch_bounds__(32, 1) void trellis_scan_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ goff,
    int32_t* __restrict__ cursors, int32_t* __restrict__ gids, int E, int ngroups_max) {
  const int lane = static_cast<int>(threadIdx.x);
  int acc = 0, ng = 0;
  for (int base = 0; base < E; base += 32) {
    const int e = base + lane;
    const int c = (e < E) ? __ldg(counts + e) : 0;
    const int act = (c > 0) ? 1 : 0;
    int a_inc = act, c_inc = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
      if (lane >= off) { a_inc += na; c_inc += nc; }
    }
    const int chunk_ng = __shfl_sync(0xFFFFFFFFu, a_inc, 31);
    const int chunk_acc = __shfl_sync(0xFFFFFFFFu, c_inc, 31);
    const int ng_base = ng + (a_inc - act);
    const int acc_base = acc + (c_inc - c);
    if (act && ng_base < ngroups_max) {
      gids[ng_base] = e;
      goff[ng_base] = acc_base;
      cursors[e] = acc_base;
    }
    ng += chunk_ng;
    acc += chunk_acc;
    if (lane == 31 && ng <= ngroups_max) goff[ng] = acc;
  }
  for (int g = ng + lane; g <= ngroups_max; g += 32) {
    goff[g] = acc;
    if (g < ngroups_max) gids[g] = 0;
  }
}

__global__ __launch_bounds__(128, 4) void trellis_scatter_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ perm, int S, int E) {
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += gridDim.x * blockDim.x) {
    const int e = expert_ids[i];
    if (e >= 0 && e < E) perm[atomicAdd(cursors + e, 1)] = i;
  }
}

template <bool IsW1, int kCols>
__global__ __launch_bounds__(512, 2) void trellis_matmul_kernel(
    const uint32_t* __restrict__ codes, const half* __restrict__ scales,
    const half* __restrict__ lut, const half* __restrict__ act, void* __restrict__ out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int N, int K, int rate_id, int words_per_row,
    int k_bit_offset, float clamp_limit, int top_k) {
  constexpr int kWarps = 16;
  constexpr int kLanesPerRow = 32 / kCols;
  constexpr int kSlotChunk = (kCols >= 8) ? 2 : 4;
  __shared__ float s_lut[4096];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_base = static_cast<int>(blockIdx.x) * (kWarps * kCols);
  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  const half* rate_lut = lut + static_cast<size_t>(rate_id) * 4096;
  for (int i = tid; i < 4096; i += 512) s_lut[i] = __half2float(rate_lut[i]);
  __syncthreads();
  const int e = __ldg(gids + grp);
  const int sg_bits = dSgBits[rate_id];
  const int sg_count = K >> 5;
  const int r = lane / kLanesPerRow;
  const int l = lane % kLanesPerRow;
  const int n = n_base + warp * kCols + r;
  const bool valid = n < N;
  const float sc = valid
                       ? __half2float(__ldg(scales + static_cast<size_t>(e) * N + n))
                       : 0.0f;
  const uint32_t* e_codes =
      valid ? codes + (static_cast<size_t>(e) * N + n) * words_per_row : nullptr;
  const int c0 = l * kCols;
  int offv[kCols];
#pragma unroll
  for (int q = 0; q < kCols; ++q) offv[q] = dSgOff[rate_id][c0 + q];
  if (cnt == 1) {
    const int slot = __ldg(perm + beg);
    const int row = IsW1 ? (slot / top_k) : slot;
    const half* xp = act + static_cast<size_t>(row) * K + c0;
    int bp = k_bit_offset + (sg_count - 1) * sg_bits;
    float acc = 0.0f;
    for (int sg = 0; sg < sg_count; ++sg) {
      const int wi = (bp + offv[kCols - 1]) >> 5;
      uint32_t w0 = 0u, w1 = 0u;
      if (e_codes != nullptr) {
        w0 = (wi < words_per_row) ? e_codes[wi] : 0u;
        w1 = (wi + 1 < words_per_row) ? e_codes[wi + 1] : 0u;
      }
      const uint64_t bits =
          static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
      const int wbase = wi << 5;
#pragma unroll
      for (int p = 0; p < kCols / 2; ++p) {
        const half2 h = *reinterpret_cast<const half2*>(xp + sg * 32 + 2 * p);
        const float2 f = __half22float2(h);
        const int d0 = bp + offv[2 * p] - wbase;
        const int d1 = bp + offv[2 * p + 1] - wbase;
        acc += s_lut[(bits >> d0) & 0xFFFu] * f.x +
               s_lut[(bits >> d1) & 0xFFFu] * f.y;
      }
      bp -= sg_bits;
    }
#pragma unroll
    for (int off = kLanesPerRow / 2; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, kLanesPerRow);
    }
    if (l == 0 && valid) {
      const float v = acc * sc;
      if constexpr (IsW1) {
        static_cast<half*>(out)[static_cast<size_t>(slot) * N + n] =
            __float2half_rn(clamped_relu2(__half2float(__float2half_rn(v)), clamp_limit));
      } else {
        static_cast<float*>(out)[static_cast<size_t>(slot) * N + n] = v;
      }
    }
    return;
  }
  for (int si0 = 0; si0 < cnt; si0 += kSlotChunk) {
    const int ns = min(kSlotChunk, cnt - si0);
    int slot[kSlotChunk];
    const half* xp[kSlotChunk];
    float acc[kSlotChunk];
#pragma unroll
    for (int j = 0; j < kSlotChunk; ++j) {
      if (j < ns) {
        slot[j] = __ldg(perm + beg + si0 + j);
        const int row = IsW1 ? (slot[j] / top_k) : slot[j];
        xp[j] = act + static_cast<size_t>(row) * K + c0;
      }
      acc[j] = 0.0f;
    }
    int bp = k_bit_offset + (sg_count - 1) * sg_bits;
    for (int sg = 0; sg < sg_count; ++sg) {
      const int wi = (bp + offv[kCols - 1]) >> 5;
      uint32_t w0 = 0u, w1 = 0u;
      if (e_codes != nullptr) {
        w0 = (wi < words_per_row) ? e_codes[wi] : 0u;
        w1 = (wi + 1 < words_per_row) ? e_codes[wi + 1] : 0u;
      }
      const uint64_t bits =
          static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
      const int wbase = wi << 5;
      float wv[kCols];
#pragma unroll
      for (int q = 0; q < kCols; ++q) {
        const int d = bp + offv[q] - wbase;
        wv[q] = s_lut[(bits >> d) & 0xFFFu];
      }
#pragma unroll
      for (int j = 0; j < kSlotChunk; ++j) {
        if (j < ns) {
#pragma unroll
          for (int p = 0; p < kCols / 2; ++p) {
            const half2 h = *reinterpret_cast<const half2*>(xp[j] + sg * 32 + 2 * p);
            const float2 f = __half22float2(h);
            acc[j] += wv[2 * p] * f.x + wv[2 * p + 1] * f.y;
          }
        }
      }
      bp -= sg_bits;
    }
#pragma unroll
    for (int j = 0; j < kSlotChunk; ++j) {
      if (j < ns) {
        float v = acc[j];
#pragma unroll
        for (int off = kLanesPerRow / 2; off > 0; off >>= 1) {
          v += __shfl_down_sync(0xFFFFFFFFu, v, off, kLanesPerRow);
        }
        if (l == 0 && valid) {
          v *= sc;
          if constexpr (IsW1) {
            static_cast<half*>(out)[static_cast<size_t>(slot[j]) * N + n] =
                __float2half_rn(clamped_relu2(__half2float(__float2half_rn(v)), clamp_limit));
          } else {
            static_cast<float*>(out)[static_cast<size_t>(slot[j]) * N + n] = v;
          }
        }
      }
    }
  }
}

template <bool IsW1, int kCols>
void launch_trellis_matmul_cols(
    const uint32_t* codes, const half* scales, const half* lut, const half* act,
    void* out, const int32_t* perm, const int32_t* gids, const int32_t* goff,
    int N, int K, int rate_id, int words_per_row, int k_bit_offset,
    float clamp_limit, int top_k, int ng_max, cudaStream_t cu) {
  const dim3 grid((N + 16 * kCols - 1) / (16 * kCols), ng_max);
  trellis_matmul_kernel<IsW1, kCols><<<grid, 512, 0, cu>>>(
      codes, scales, lut, act, out, perm, gids, goff, N, K, rate_id,
      words_per_row, k_bit_offset, clamp_limit, top_k);
}

template <bool IsW1>
void launch_trellis_matmul(
    const uint32_t* codes, const half* scales, const half* lut, const half* act,
    void* out, const int32_t* perm, const int32_t* gids, const int32_t* goff,
    int N, int K, int rate_id, int words_per_row, int k_bit_offset,
    float clamp_limit, int top_k, int ng_max, cudaStream_t cu) {
  if (ng_max >= 128) {
    launch_trellis_matmul_cols<IsW1, 8>(codes, scales, lut, act, out, perm, gids,
                                        goff, N, K, rate_id, words_per_row,
                                        k_bit_offset, clamp_limit, top_k, ng_max, cu);
  } else if (ng_max >= 16) {
    launch_trellis_matmul_cols<IsW1, 4>(codes, scales, lut, act, out, perm, gids,
                                        goff, N, K, rate_id, words_per_row,
                                        k_bit_offset, clamp_limit, top_k, ng_max, cu);
  } else {
    launch_trellis_matmul_cols<IsW1, 2>(codes, scales, lut, act, out, perm, gids,
                                        goff, N, K, rate_id, words_per_row,
                                        k_bit_offset, clamp_limit, top_k, ng_max, cu);
  }
}

template <bool IsW1>
__global__ __launch_bounds__(256, 2) void trellis_matmul_tiled_kernel(
    const uint32_t* __restrict__ codes, const half* __restrict__ scales,
    const half* __restrict__ lut, const half* __restrict__ act, void* __restrict__ out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int N, int K, int rate_id, int words_per_row,
    int k_bit_offset, float clamp_limit, int top_k) {
  constexpr int BM = 32;
  constexpr int BN = 32;
  constexpr int kWStride = 34;
  constexpr int kAStride = 36;
  __shared__ half s_lut[4096];
  __shared__ half s_w[2][BN * kWStride];
  __shared__ half s_a[2][BM * kAStride];
  __shared__ int s_slot[BM];
  const int tid = static_cast<int>(threadIdx.x);
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int grp = static_cast<int>(blockIdx.y);
  const half* rate_lut = lut + static_cast<size_t>(rate_id) * 4096;
  for (int i = tid; i < 4096; i += 256) s_lut[i] = rate_lut[i];
  __syncthreads();
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  const int e = __ldg(gids + grp);
  const int sg_bits = dSgBits[rate_id];
  const int sg_count = K >> 5;
  const int wrow = tid >> 3;
  const int wcol0 = (tid & 7) * 4;
  const int cslot = tid >> 3;
  const int cbase = (tid & 7) * 4;
  const int n_w = n_base + wrow;
  const uint32_t* e_codes =
      (n_w < N) ? codes + (static_cast<size_t>(e) * N + n_w) * words_per_row : nullptr;
  int offv[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) offv[q] = dSgOff[rate_id][wcol0 + q];
  float scq[4];
  bool rowok[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int nr = n_base + cbase + q;
    rowok[q] = nr < N;
    scq[q] = rowok[q]
                 ? __half2float(__ldg(scales + static_cast<size_t>(e) * N + nr))
                 : 0.0f;
  }
  for (int si0 = 0; si0 < cnt; si0 += BM) {
    const int ns = min(BM, cnt - si0);
    if (tid < ns) s_slot[tid] = __ldg(perm + beg + si0 + tid);
    __syncthreads();
    const bool active = cslot < ns;
    const int my_slot = active ? s_slot[cslot] : 0;
    const int arow = active ? (IsW1 ? (my_slot / top_k) : my_slot) : 0;
    const half* ax_base = act + static_cast<size_t>(arow) * K + cbase;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int base = k_bit_offset + (sg_count - 1) * sg_bits;
    for (int sg = 0; sg < sg_count; ++sg) {
      const int buf = sg & 1;
      if (n_w < N) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int bpv = base + offv[q];
          const int wi = bpv >> 5, sh = bpv & 31;
          const uint32_t hi = (wi + 1 < words_per_row) ? e_codes[wi + 1] : 0u;
          const uint64_t bits = e_codes[wi] | (static_cast<uint64_t>(hi) << 32);
          s_w[buf][wrow * kWStride + wcol0 + q] =
              __float2half(__half2float(s_lut[(bits >> sh) & 0xFFFu]));
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          s_w[buf][wrow * kWStride + wcol0 + q] = __float2half(0.0f);
      }
      if (active) {
        const uint2 v = *reinterpret_cast<const uint2*>(ax_base + sg * 32);
        *reinterpret_cast<uint2*>(&s_a[buf][cslot * kAStride + cbase]) = v;
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) s_a[buf][cslot * kAStride + cbase + q] = __float2half(0.0f);
      }
      __syncthreads();
      if (active) {
        const half* ap = &s_a[buf][cslot * kAStride];
        const half* w0 = &s_w[buf][(cbase + 0) * kWStride];
        const half* w1 = &s_w[buf][(cbase + 1) * kWStride];
        const half* w2 = &s_w[buf][(cbase + 2) * kWStride];
        const half* w3 = &s_w[buf][(cbase + 3) * kWStride];
#pragma unroll
        for (int q = 0; q < 32; q += 2) {
          const float2 af = __half22float2(*reinterpret_cast<const half2*>(ap + q));
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(w0 + q));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(w1 + q));
          const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(w2 + q));
          const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(w3 + q));
          acc0 += f0.x * af.x + f0.y * af.y;
          acc1 += f1.x * af.x + f1.y * af.y;
          acc2 += f2.x * af.x + f2.y * af.y;
          acc3 += f3.x * af.x + f3.y * af.y;
        }
      }
      base -= sg_bits;
    }
    if (active) {
      const float acc[4] = {acc0, acc1, acc2, acc3};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (rowok[q]) {
          const int nrow = n_base + cbase + q;
          const float v = acc[q] * scq[q];
          if constexpr (IsW1) {
            static_cast<half*>(out)[static_cast<size_t>(my_slot) * N + nrow] =
                __float2half_rn(clamped_relu2(__half2float(__float2half_rn(v)), clamp_limit));
          } else {
            static_cast<float*>(out)[static_cast<size_t>(my_slot) * N + nrow] = v;
          }
        }
      }
    }
    __syncthreads();
  }
}

template <bool IsW1>
__global__ __launch_bounds__(256, 2) void trellis_matmul_hmma_kernel(
    const uint32_t* __restrict__ codes, const half* __restrict__ scales,
    const half* __restrict__ lut, const half* __restrict__ act, void* __restrict__ out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int N, int K, int rate_id, int words_per_row,
    int k_bit_offset, float clamp_limit, int top_k) {
  constexpr int BM = 32;
  constexpr int BN = 32;
  constexpr int kWStride = 36;
  constexpr int kAStride = 40;
  __shared__ half s_lut[4096];
  __shared__ __align__(16) half s_w[2][BN * kWStride];
  __shared__ __align__(16) half s_a[2][BM * kAStride];
  __shared__ int s_slot[BM];
  __shared__ float s_sc[BN];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  const half* rate_lut = lut + static_cast<size_t>(rate_id) * 4096;
  for (int i = tid; i < 4096; i += 256) s_lut[i] = rate_lut[i];
  __syncthreads();
  const int e = __ldg(gids + grp);
  const int sg_bits = dSgBits[rate_id];
  const int sg_count = K >> 5;
  if (tid < BN) {
    const int nr = n_base + tid;
    s_sc[tid] = (nr < N)
                    ? __half2float(__ldg(scales + static_cast<size_t>(e) * N + nr))
                    : 0.0f;
  }
  const int wrow = tid >> 3;
  const int wcol0 = (tid & 7) * 4;
  const int n_w = n_base + wrow;
  const uint32_t* e_codes =
      (n_w < N) ? codes + (static_cast<size_t>(e) * N + n_w) * words_per_row
                : nullptr;
  int offv[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) offv[q] = dSgOff[rate_id][wcol0 + q];
  const int cslot = tid >> 3;
  const int cbase = (tid & 7) * 4;
  const int r_frag = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int g_frag = (lane >> 2) & 3;
  const int b0 = lane & 1;
  const int b1 = (lane >> 1) & 1;
  const int b4 = (lane >> 4) & 1;
  const int r0 = b0 + 4 * b4;
  const int colA = 8 * g_frag + 2 * b1;
  for (int si0 = 0; si0 < cnt; si0 += BM) {
    const int ns = min(BM, cnt - si0);
    if (tid < ns) s_slot[tid] = __ldg(perm + beg + si0 + tid);
    __syncthreads();
    const int my_slot = (cslot < ns) ? s_slot[cslot] : 0;
    const int arow = IsW1 ? (my_slot / top_k) : my_slot;
    const half* ax = act + static_cast<size_t>(arow) * K + cbase;
    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto load_chunk = [&](int sg, int buf) {
      const int base = k_bit_offset + (sg_count - 1 - sg) * sg_bits;
      half* wdst = &s_w[buf][wrow * kWStride + wcol0];
      if (e_codes != nullptr) {
        const int bp_lo = base + offv[3];
        const int wi0 = bp_lo >> 5;
        const uint32_t w0 = (wi0 < words_per_row) ? e_codes[wi0] : 0u;
        const uint32_t w1 =
            (wi0 + 1 < words_per_row) ? e_codes[wi0 + 1] : 0u;
        const uint64_t bits =
            static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
        const int wbase = wi0 << 5;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int d = base + offv[q] - wbase;
          wdst[q] = s_lut[(bits >> d) & 0xFFFu];
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) wdst[q] = __float2half(0.0f);
      }
      uint2* adst =
          reinterpret_cast<uint2*>(&s_a[buf][cslot * kAStride + cbase]);
      if (cslot < ns) {
        *adst = *reinterpret_cast<const uint2*>(ax + sg * 32);
      } else {
        *adst = make_uint2(0u, 0u);
      }
    };
    load_chunk(0, 0);
    __syncthreads();
    for (int sg = 0; sg < sg_count; ++sg) {
      const int cur = sg & 1;
      if (sg + 1 < sg_count) load_chunk(sg + 1, cur ^ 1);
      if (warp < 4) {
        const half* aw = &s_a[cur][(warp * 8 + r_frag) * kAStride];
        const half* bw = &s_w[cur][(8 * g_frag + r_frag) * kWStride];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const uint2 a = *reinterpret_cast<const uint2*>(aw + kk * 4);
          const uint2 b = *reinterpret_cast<const uint2*>(bw + kk * 4);
          ONECAT_QPN_MMA_8N8K4(c, a.x, a.y, b.x, b.y);
        }
      }
      if (sg + 1 < sg_count) __syncthreads();
    }
    __syncthreads();
    float* s_out = reinterpret_cast<float*>(s_a);
    const int rowA = warp * 8 + r0;
    const int rowB = rowA + 2;
    if (warp < 4 && rowA < ns) {
      const int o = rowA * 33;
      s_out[o + colA] = c[0] * s_sc[colA];
      s_out[o + colA + 1] = c[1] * s_sc[colA + 1];
      s_out[o + colA + 4] = c[4] * s_sc[colA + 4];
      s_out[o + colA + 5] = c[5] * s_sc[colA + 5];
    }
    if (warp < 4 && rowB < ns) {
      const int o = rowB * 33;
      s_out[o + colA] = c[2] * s_sc[colA];
      s_out[o + colA + 1] = c[3] * s_sc[colA + 1];
      s_out[o + colA + 4] = c[6] * s_sc[colA + 4];
      s_out[o + colA + 5] = c[7] * s_sc[colA + 5];
    }
    __syncthreads();
    const int total = ns * BN;
    for (int idx = tid; idx < total; idx += 256) {
      const int row = idx >> 5;
      const int col = idx & 31;
      const int n = n_base + col;
      if (n >= N) continue;
      float v = s_out[row * 33 + col];
      if constexpr (IsW1) {
        v = clamped_relu2(__half2float(__float2half_rn(v)), clamp_limit);
        static_cast<half*>(out)[static_cast<size_t>(s_slot[row]) * N + n] =
            __float2half_rn(v);
      } else {
        static_cast<float*>(out)[static_cast<size_t>(s_slot[row]) * N + n] = v;
      }
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(128, 4) void trellis_route_sum_kernel(
    const float* __restrict__ down, const float* __restrict__ expert_weights,
    void* __restrict__ output, int M, int top_k, int H, bool out_fp32) {
  const int tok = static_cast<int>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (h >= H) return;
  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    acc += down[(static_cast<size_t>(tok) * top_k + k) * H + h] *
           expert_weights[static_cast<size_t>(tok) * top_k + k];
  }
  if (out_fp32) {
    static_cast<float*>(output)[static_cast<size_t>(tok) * H + h] = acc;
  } else {
    static_cast<half*>(output)[static_cast<size_t>(tok) * H + h] = __float2half_rn(acc);
  }
}

constexpr size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

size_t trellis_workspace_bytes(int M, int E, int top_k, int H, int I) {
  const int S = M * top_k;
  const int ng = std::min(S, E) + 1;
  size_t b = 0;
  b += align256(sizeof(int32_t) * E);              // counts
  b += align256(sizeof(int32_t) * E);              // cursors
  b += align256(sizeof(int32_t) * ng);             // goff
  b += align256(sizeof(int32_t) * ng);             // gids
  b += align256(sizeof(int32_t) * S);              // perm
  b += align256(sizeof(half) * M * H);             // x_rot (per token)
  b += align256(sizeof(half) * S * I);             // inter / inter_rot (in place)
  b += align256(sizeof(float) * S * H);            // down
  return b;
}

template <bool OutFp32>
OnecatStatus trellis_forward_impl(const OnecatMoeMxfp4LatentDesc* desc,
                                 cudaStream_t cu) {
  const int M = desc->num_tokens, E = desc->num_experts, top_k = desc->top_k;
  const int H = desc->hidden_size, I = desc->intermediate_size;
  const int S = M * top_k;
  const int ng_max = std::min(S, E);
  const int rate = desc->trellis_rate_id;
  const int phase = desc->trellis_phase;
  if (phase < 0 || phase > 2) {
    onecat::detail::set_last_error("trellis: invalid trellis phase");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (phase != 0 &&
      (desc->trellis_tp_size < 1 || desc->trellis_tp_rank < 0 ||
       desc->trellis_tp_rank >= desc->trellis_tp_size)) {
    onecat::detail::set_last_error("trellis: invalid trellis TP rank/size");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int tp_size = (phase == 0) ? 1 : desc->trellis_tp_size;
  const int full_I = I * tp_size;
  if (phase == 2 &&
      (desc->trellis_inter_gathered == nullptr || full_I > 4096 ||
       (full_I & (full_I - 1)) != 0)) {
    onecat::detail::set_last_error(
        "trellis phase 2 requires [tp][S][I] gathered blocks, tp*I power of two <= 4096");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool use_chunk_rot =
      tp_size > 1 && full_I <= 4096 && (tp_size & (tp_size - 1)) == 0 &&
      (I & (I - 1)) == 0;
  const int w1_words = (H * kSgBits[rate] / 32) >> 5;
  const int w2_words = (I * kSgBits[rate] / 32 + 11 + 31) / 32;
  const size_t need = trellis_workspace_bytes(M, E, top_k, H, I);
  if (desc->workspace_bytes < need) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "onecat_moe_mxfp4_qpn_latent_forward: trellis workspace %zu < %zu",
                  desc->workspace_bytes, need);
    onecat::detail::set_last_error(msg);
    return ONECAT_ERR_OOM;
  }
  uint8_t* ws = static_cast<uint8_t*>(desc->workspace);
  int32_t* counts = reinterpret_cast<int32_t*>(ws); ws += align256(sizeof(int32_t) * E);
  int32_t* cursors = reinterpret_cast<int32_t*>(ws); ws += align256(sizeof(int32_t) * E);
  int32_t* goff = reinterpret_cast<int32_t*>(ws); ws += align256(sizeof(int32_t) * (ng_max + 1));
  int32_t* gids = reinterpret_cast<int32_t*>(ws); ws += align256(sizeof(int32_t) * (ng_max + 1));
  int32_t* perm = reinterpret_cast<int32_t*>(ws); ws += align256(sizeof(int32_t) * S);
  half* x_rot = reinterpret_cast<half*>(ws); ws += align256(sizeof(half) * M * H);
  half* inter = reinterpret_cast<half*>(ws); ws += align256(sizeof(half) * S * I);
  half* inter_rot = inter;
  float* down = reinterpret_cast<float*>(ws);

  OnecatStatus st = ONECAT_OK;
  const bool use_prefill = M >= 128;
  if (phase != 2) {
    // Route plan (CSR grouped by expert).
    if (desc->router_logits_fp32 != nullptr) {
      if (M > 64 || S > 640 || E > 512 || top_k > 16) {
        onecat::detail::set_last_error("trellis fused router requires M<=64, S<=640");
        return ONECAT_ERR_INVALID_ARG;
      }
      // Reuse the existing fused sigmoid+bias topk and CSR route planner.
      onecat_moe_latent_fused_router(
          desc->router_logits_fp32, desc->router_biases, desc->out_expert_ids,
          desc->out_expert_weights, perm, gids, goff, M, E, top_k, ng_max,
          desc->routed_scale, cu);
      st = check_kernel_launch("moe_latent_sigmoid_topk_plan_mid_kernel");
      if (st != ONECAT_OK) return st;
    } else {
      cudaError_t mz = cudaMemsetAsync(counts, 0, sizeof(int32_t) * E, cu);
      if (mz != cudaSuccess) {
        return onecat::detail::check_cuda(mz, "trellis_zero_counts");
      }
      trellis_count_kernel<<<std::min(64, (S + 127) / 128), 128, 0, cu>>>(
          desc->expert_ids, counts, S, E);
      st = check_kernel_launch("trellis_count_kernel");
      if (st != ONECAT_OK) return st;
      trellis_scan_kernel<<<1, 32, 0, cu>>>(counts, goff, cursors, gids, E, ng_max);
      st = check_kernel_launch("trellis_scan_kernel");
      if (st != ONECAT_OK) return st;
      trellis_scatter_kernel<<<std::min(64, (S + 127) / 128), 128, 0, cu>>>(
          desc->expert_ids, cursors, perm, S, E);
      st = check_kernel_launch("trellis_scatter_kernel");
      if (st != ONECAT_OK) return st;
    }

    // Apply the forward Hadamard rotation once per token (slots share it).
    trellis_rotate_kernel<<<std::min(1024, M), 256, 0, cu>>>(
        static_cast<const half*>(desc->hidden_states), x_rot, M, H);
    st = check_kernel_launch("trellis_rotate_kernel(w1)");
    if (st != ONECAT_OK) return st;

    const dim3 grid_w1_pf((I + 31) / 32, ng_max);
    if (phase == 1) {
      if (use_prefill) {
        trellis_matmul_hmma_kernel<true><<<grid_w1_pf, 256, 0, cu>>>(
            static_cast<const uint32_t*>(desc->w1_qcodes),
            static_cast<const half*>(desc->w1_qscales),
            static_cast<const half*>(desc->trellis_codebooks),
            x_rot, static_cast<half*>(desc->output), perm, gids, goff, I, H,
            rate, w1_words, 0, desc->clamp_limit, top_k);
      } else {
        launch_trellis_matmul<true>(
            static_cast<const uint32_t*>(desc->w1_qcodes),
            static_cast<const half*>(desc->w1_qscales),
            static_cast<const half*>(desc->trellis_codebooks),
            x_rot, static_cast<half*>(desc->output), perm, gids, goff, I, H,
            rate, w1_words, 0, desc->clamp_limit, top_k, ng_max, cu);
      }
      st = check_kernel_launch("trellis_matmul_kernel(w1)");
      if (st != ONECAT_OK) return st;
      if (use_chunk_rot) {
        half* local = static_cast<half*>(desc->output);
        trellis_rotate_chunk_kernel<<<std::min(1024, S), 256,
                                      sizeof(float) * I, cu>>>(
            local, local, S, I, desc->trellis_tp_rank * I);
        st = check_kernel_launch("trellis_rotate_chunk_kernel");
      }
      return st;
    }
    if (use_prefill) {
      trellis_matmul_hmma_kernel<true><<<grid_w1_pf, 256, 0, cu>>>(
          static_cast<const uint32_t*>(desc->w1_qcodes),
          static_cast<const half*>(desc->w1_qscales),
          static_cast<const half*>(desc->trellis_codebooks),
          x_rot, inter, perm, gids, goff, I, H, rate, w1_words, 0,
          desc->clamp_limit, top_k);
    } else {
      launch_trellis_matmul<true>(
          static_cast<const uint32_t*>(desc->w1_qcodes),
          static_cast<const half*>(desc->w1_qscales),
          static_cast<const half*>(desc->trellis_codebooks),
          x_rot, inter, perm, gids, goff, I, H, rate, w1_words, 0,
          desc->clamp_limit, top_k, ng_max, cu);
    }
    st = check_kernel_launch("trellis_matmul_kernel(w1)");
    if (st != ONECAT_OK) return st;

    trellis_rotate_kernel<<<std::min(1024, S), 256, 0, cu>>>(inter, inter, S, I);
    st = check_kernel_launch("trellis_rotate_kernel(w2)");
    if (st != ONECAT_OK) return st;
  } else if (use_chunk_rot) {
    trellis_mix_gathered_kernel<<<std::min(1024, S), 256, 0, cu>>>(
        static_cast<const half*>(desc->trellis_inter_gathered), inter_rot, S, I,
        tp_size, desc->trellis_tp_rank);
    st = check_kernel_launch("trellis_mix_gathered_kernel");
    if (st != ONECAT_OK) return st;
  } else {
    trellis_rotate_gathered_kernel<<<std::min(1024, S), 256, 0, cu>>>(
        static_cast<const half*>(desc->trellis_inter_gathered), inter_rot, S, I,
        tp_size, desc->trellis_tp_rank);
    st = check_kernel_launch("trellis_rotate_gathered_kernel");
    if (st != ONECAT_OK) return st;
  }

  const dim3 grid_w2_pf((H + 31) / 32, ng_max);
  if (use_prefill) {
    trellis_matmul_hmma_kernel<false><<<grid_w2_pf, 256, 0, cu>>>(
        static_cast<const uint32_t*>(desc->w2_qcodes),
        static_cast<const half*>(desc->w2_qscales),
        static_cast<const half*>(desc->trellis_codebooks),
        inter_rot, down, perm, gids, goff, H, I, rate, w2_words,
        desc->trellis_w2_bit_offset, 0.0f, top_k);
  } else {
    launch_trellis_matmul<false>(
        static_cast<const uint32_t*>(desc->w2_qcodes),
        static_cast<const half*>(desc->w2_qscales),
        static_cast<const half*>(desc->trellis_codebooks),
        inter_rot, down, perm, gids, goff, H, I, rate, w2_words,
        desc->trellis_w2_bit_offset, 0.0f, top_k, ng_max, cu);
  }
  st = check_kernel_launch("trellis_matmul_kernel(w2)");
  if (st != ONECAT_OK) return st;

  if (desc->defer_route_sum) {
    const size_t bytes = sizeof(float) * S * H;
    cudaError_t ce = cudaMemcpyAsync(desc->output, down, bytes, cudaMemcpyDeviceToDevice, cu);
    return onecat::detail::check_cuda(ce, "trellis defer_route_sum");
  }
  const dim3 grid_sum((H + 127) / 128, M);
  trellis_route_sum_kernel<<<grid_sum, 128, 0, cu>>>(
      down, desc->expert_weights, desc->output, M, top_k, H, OutFp32);
  return check_kernel_launch("trellis_route_sum_kernel");
}

}  // namespace

OnecatStatus onecat_trellis_latent_forward_impl(
    const OnecatMoeMxfp4LatentDesc* desc, cudaStream_t cu) {
  if (desc->out_fp32) return trellis_forward_impl<true>(desc, cu);
  return trellis_forward_impl<false>(desc, cu);
}

extern "C" OnecatStatus onecat_moe_trellis_qpn_prepack(
    const OnecatMoeTrellisPrepackDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_trellis_qpn_prepack: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rate_id < 0 || desc->rate_id >= kRates ||
      desc->hidden_size % 32 != 0 || desc->intermediate_size % 32 != 0) {
    onecat::detail::set_last_error("onecat_moe_trellis_qpn_prepack: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "trellis prepack");
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const int E = desc->num_experts;
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  const int w1_words = (H * kSgBits[desc->rate_id] / 32) >> 5;
  const int w2_words = (I * kSgBits[desc->rate_id] / 32 + 11 + 31) / 32;
  trellis_prepack_kernel<<<dim3(w1_words, E), 256, 0, cu>>>(
      static_cast<const uint32_t*>(desc->raw_w1_codes),
      static_cast<const half*>(desc->raw_w1_scales),
      static_cast<uint32_t*>(desc->dst_w1_codes),
      static_cast<half*>(desc->dst_w1_scales), E, I, w1_words);
  OnecatStatus st = check_kernel_launch("trellis_prepack_kernel(w1)");
  if (st != ONECAT_OK) return st;
  trellis_prepack_kernel<<<dim3(w2_words, E), 256, 0, cu>>>(
      static_cast<const uint32_t*>(desc->raw_w2_codes),
      static_cast<const half*>(desc->raw_w2_scales),
      static_cast<uint32_t*>(desc->dst_w2_codes),
      static_cast<half*>(desc->dst_w2_scales), E, H, w2_words);
  return check_kernel_launch("trellis_prepack_kernel(w2)");
}

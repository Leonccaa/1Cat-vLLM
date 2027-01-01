// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 NVFP4 & MXFP4 MoE prepack kernels.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.
#pragma once

// Included inside anonymous namespace of moe_fp4_sm75.cu.

// S6: the scales are six-bit planes, which moe_fp4_s6_repack_sm75.cuh repacks.
template <bool S6>
__global__ __launch_bounds__(256, 4) void moe_nvfp4_prepack_sm75_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint2* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales, int32_t num_experts, int32_t n_rows,
    int32_t k_cols) {
  const int32_t groups16 = k_cols >> 4;
  const int32_t n_tiles = n_rows >> 5;
  const size_t exp_total = static_cast<size_t>(n_tiles) * groups16 * 32u;
  const size_t total = static_cast<size_t>(num_experts) * exp_total;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t lane = static_cast<int32_t>(idx & 31u);
    const size_t outer = idx >> 5;
    const int32_t g = static_cast<int32_t>(outer % groups16);
    const size_t rem = outer / groups16;
    const int32_t nt = static_cast<int32_t>(rem % n_tiles);
    const int32_t e = static_cast<int32_t>(rem / n_tiles);
    const int32_t col = nt * 32 + qpn2_col_from_lane(lane);
    const size_t src_row = static_cast<size_t>(e) * n_rows + col;
    const uint2 raw8 =
        load_u2_unaligned(raw_codes + (src_row * groups16 + g) * 8u);
    dst_codes[idx] = make_uint2(pack_qpn2_word(raw8.x), pack_qpn2_word(raw8.y));
    if constexpr (!S6) dst_scales[idx] = raw_scales[src_row * groups16 + g];
  }
}

__global__ __launch_bounds__(256, 4) void moe_mxfp4_prepack_expert_sm75_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint2* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales, int32_t n_rows, int32_t k_cols) {
  const int32_t groups16 = k_cols >> 4;
  const int32_t groups32 = k_cols >> 5;
  const int32_t n_tiles = n_rows >> 5;
  const size_t total_c = static_cast<size_t>(n_tiles) * groups16 * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_c; idx += stride) {
    const int32_t lane = static_cast<int32_t>(idx & 31u);
    const size_t outer = idx >> 5;
    const int32_t g16 = static_cast<int32_t>(outer % groups16);
    const int32_t nt = static_cast<int32_t>(outer / groups16);
    const int32_t col = nt * 32 + qpn2_col_from_lane(lane);
    const uint2 raw8 = load_u2_unaligned(
        raw_codes + (static_cast<size_t>(col) * groups16 + g16) * 8u);
    dst_codes[idx] = make_uint2(pack_qpn2_word(raw8.x), pack_qpn2_word(raw8.y));
    if ((g16 & 1) == 0) {
      const int32_t g32 = g16 >> 1;
      dst_scales[(static_cast<size_t>(nt) * groups32 + g32) * 32u + lane] =
          raw_scales[static_cast<size_t>(col) * groups32 + g32];
    }
  }
}

__global__ __launch_bounds__(256, 4) void fill_ones_f32_sm75_kernel(
    float* dst, int32_t count) {
  const int32_t i =
      static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = 1.0f;
}

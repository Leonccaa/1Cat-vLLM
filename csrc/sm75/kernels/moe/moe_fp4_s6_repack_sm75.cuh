// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): the load-time repack of the six-bit scale planes into the card
// layout of moe_fp4_scales_sm75.cuh. Included by moe_fp4_sm75.cu only: it
// defines a kernel.
#pragma once

#include "kernels/gemm/nvfp4_common.cuh"
#include "kernels/moe/moe_fp4_scales_sm75.cuh"

namespace onecat::sm75::moe_detail::inline scale_planes {

using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::nvfp4_detail::load_u2_unaligned;

// Raw six-bit planes (crates/onecat-weights/src/scale_planes.rs: per expert
// base[N], lo[N * G / 2], hi[N * G / 4]) into the card layout of
// moe_fp4_scales_sm75.cuh: thread = (expert, tile, lane), the lane takes the
// row whose codes it holds. Bits are rearranged, no scale is rebuilt.
__global__
__launch_bounds__(256, 4) void moe_nvfp4_prepack_s6_scales_sm75_kernel(
    const uint8_t* __restrict__ raw, uint8_t* __restrict__ dst,
    int32_t num_experts, int32_t n_rows, int32_t groups) {
  const int32_t n_tiles = n_rows >> 5;
  const int32_t chunks = groups >> 4;
  const size_t tile_bytes = s6_tile_bytes(groups);
  const size_t expert_bytes = static_cast<size_t>(n_rows) *
                              (1u + 3u * static_cast<size_t>(groups) / 4u);
  const size_t total = static_cast<size_t>(num_experts) * n_tiles * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t lane = static_cast<int32_t>(idx & 31u);
    const size_t et = idx >> 5;  // expert * n_tiles + tile
    const int32_t nt = static_cast<int32_t>(et % n_tiles);
    const int32_t row = nt * 32 + qpn2_col_from_lane(lane);
    const uint8_t* base = raw + (et / n_tiles) * expert_bytes;
    const uint8_t* lo =
        base + n_rows + static_cast<size_t>(row) * (groups >> 1);
    const uint8_t* hi = base + n_rows +
                        static_cast<size_t>(n_rows) * (groups >> 1) +
                        static_cast<size_t>(row) * (groups >> 2);
    uint8_t* out = dst + et * tile_bytes;
    out[lane] = __ldg(base + row);
    uint32_t* words = reinterpret_cast<uint32_t*>(out + 32) + lane;
    for (int32_t c = 0; c < chunks; ++c) {
      const uint2 nibbles = load_u2_unaligned(lo + c * 8);
      const uint8_t* h = hi + c * 4;
      const uint32_t high = static_cast<uint32_t>(__ldg(h)) |
                            (static_cast<uint32_t>(__ldg(h + 1)) << 8) |
                            (static_cast<uint32_t>(__ldg(h + 2)) << 16) |
                            (static_cast<uint32_t>(__ldg(h + 3)) << 24);
      uint32_t card[3] = {0u, 0u, 0u};
      for (int g = 0; g < 16; ++g) {
        const uint32_t delta =
            (((g < 8 ? nibbles.x : nibbles.y) >> (4 * (g & 7))) & 15u) |
            (((high >> (2 * g)) & 3u) << 4);
        if (g < 12) {
          card[g >> 2] |= delta << (8 * (g & 3));
        } else {
          // Groups 12..15: two bits each on top of the three words' bytes.
          for (int j = 0; j < 3; ++j)
            card[j] |= ((delta >> (2 * j)) & 3u) << (8 * (g & 3) + 6);
        }
      }
      for (int j = 0; j < 3; ++j) words[(c * 3 + j) * 32] = card[j];
    }
  }
}

// The scale planes of a QPN2 prepack, after its codes.
inline OnecatStatus launch_nvfp4_prepack_s6_scales(
    const OnecatMoeNvfp4PrepackDesc& desc, cudaStream_t stream) {
  const size_t lanes =
      static_cast<size_t>(desc.num_experts) * (desc.n_rows >> 5) * 32u;
  moe_nvfp4_prepack_s6_scales_sm75_kernel<<<
      static_cast<unsigned>(std::min<size_t>((lanes + 255u) / 256u, 65535u)),
      256, 0, stream>>>(static_cast<const uint8_t*>(desc.raw_scales),
                        static_cast<uint8_t*>(desc.dst_qscales),
                        desc.num_experts, desc.n_rows, desc.k_cols >> 4);
  return check_kernel_launch("moe_nvfp4_prepack_s6_scales_sm75");
}

}  // namespace onecat::sm75::moe_detail::inline scale_planes

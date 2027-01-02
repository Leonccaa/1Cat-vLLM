// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Launchers of the dense NVFP4 (QPN2) GEMMs of 17 to 512 rows (SM70).
#pragma once

#include "dense_tiled_hmma.cuh"

namespace onecat::sm70::dense_detail {

// Eight E2M1 weights in QPN2 order to four pairs in FP16, times their scale. A
// nibble's sign has to stand four places above its three other bits: the even
// nibbles get it moved up, the odd ones get the rest moved down.
__device__ __forceinline__ void unpack_e2m1x8(uint32_t p, half2 scale,
                                              uint32_t (&w)[4]) {
  constexpr uint32_t kBits = 0x8E008E00u;
  constexpr uint32_t kEvenSign = 0x40404040u;
  constexpr uint32_t kOddSign = 0x80808080u;
  const uint32_t up = p << 3;
  const uint32_t down = p >> 3;
  const uint32_t even = (up & kEvenSign) | (p & ~kEvenSign);
  const uint32_t odd = (p & kOddSign) | (down & ~kOddSign);
  const uint32_t v[4] = {(even << 9) & kBits, (odd << 8) & kBits,
                         (even << 1) & kBits, odd & kBits};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[i] = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&v[i]), scale));
  }
}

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

// Whether nvfp4_tiles_sm70.cu is the fastest for a product without a gate.
bool nvfp4_tiles_take(int n_out, int m, int k);
OnecatStatus launch_nvfp4_tiles(const uint8_t* codes, const uint8_t* scales,
                                float global_scale, const half* a_fp16,
                                const MultiOutPod& mo, int m, int n_out, int k,
                                cudaStream_t stream);

}  // namespace onecat::sm70::dense_detail

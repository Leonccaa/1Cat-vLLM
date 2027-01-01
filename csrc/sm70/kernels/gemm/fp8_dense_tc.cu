// SPDX-License-Identifier: Apache-2.0
// Launches of the block-scaled FP8 tensor-core decode GEMM on Volta (kernel:
// fp8_dense_tc_kernels.cuh; design and selection: fp8_dense_tc.h). STRICT
// HYGIENE: Zero Torch / Python / getenv. lmem == 0.

// Volta only (see fp16_dense_tc.cu): the Turing library does not build this
// route.
#if !defined(ONECAT_TARGET_SM75)

#include "fp8_dense_tc.h"
#include "fp8_dense_tc_kernels.cuh"

namespace onecat::sm70::fp8_detail {

namespace {

template <typename ScaleT>
OnecatStatus launch_fp8_tc_shape(const OnecatGemmFp8Desc* desc,
                                 const Fp8TcShape& shape, int block_n,
                                 int block_k, cudaStream_t stream) {
  // One row reaches this path with byte scales only (fp8_tc_decode_served).
  if constexpr (std::is_same_v<ScaleT, uint8_t>) {
    if (desc->m == 1) {
      if (shape.warps == 8) {
        return launch_fp8_tc_kernel<8, 1, 1, true, ScaleT>(desc, block_n,
                                                           block_k, stream);
      }
      return shape.row_tiles == 2 ? launch_fp8_tc_kernel<4, 2, 1, true, ScaleT>(
                                        desc, block_n, block_k, stream)
                                  : launch_fp8_tc_kernel<4, 1, 1, true, ScaleT>(
                                        desc, block_n, block_k, stream);
    }
  }
  if (shape.warps == 8) {
    return shape.token_groups == 2
               ? launch_fp8_tc_kernel<8, 1, 2, false, ScaleT>(desc, block_n,
                                                              block_k, stream)
               : launch_fp8_tc_kernel<8, 1, 1, false, ScaleT>(desc, block_n,
                                                              block_k, stream);
  }
  if (shape.row_tiles == 2 && shape.token_groups == 2) {
    return launch_fp8_tc_kernel<4, 2, 2, false, ScaleT>(desc, block_n, block_k,
                                                        stream);
  }
  // Two row tiles with one token group: a shape of the byte scales only.
  if constexpr (std::is_same_v<ScaleT, uint8_t>) {
    if (shape.row_tiles == 2) {
      return launch_fp8_tc_kernel<4, 2, 1, false, ScaleT>(desc, block_n,
                                                          block_k, stream);
    }
  }
  return shape.token_groups == 2
             ? launch_fp8_tc_kernel<4, 1, 2, false, ScaleT>(desc, block_n,
                                                            block_k, stream)
             : launch_fp8_tc_kernel<4, 1, 1, false, ScaleT>(desc, block_n,
                                                            block_k, stream);
}

}  // namespace

OnecatStatus launch_fp8_tc_decode(const OnecatGemmFp8Desc* desc, int block_n,
                                  int block_k, int sm_count,
                                  cudaStream_t stream) {
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) {
    return launch_fp8_tc_shape<uint8_t>(
        desc, select_fp8_tc_shape_mx32(desc->m, desc->n, sm_count), block_n,
        block_k, stream);
  }
  return launch_fp8_tc_shape<float>(
      desc, select_fp8_tc_shape(desc->m, desc->n, sm_count), block_n, block_k,
      stream);
}

}  // namespace onecat::sm70::fp8_detail

#endif  // !ONECAT_TARGET_SM75

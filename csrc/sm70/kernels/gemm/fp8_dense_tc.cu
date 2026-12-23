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

OnecatStatus launch_fp8_tc_decode(const OnecatGemmFp8Desc* desc, int block_n,
                                  int block_k, int sm_count,
                                  cudaStream_t stream) {
  const Fp8TcShape shape = select_fp8_tc_shape(desc->m, desc->n, sm_count);
  if (shape.warps == 8) {
    return shape.token_groups == 2
               ? launch_fp8_tc_kernel<8, 1, 2>(desc, block_n, block_k, stream)
               : launch_fp8_tc_kernel<8, 1, 1>(desc, block_n, block_k, stream);
  }
  if (shape.row_tiles == 2) {
    return launch_fp8_tc_kernel<4, 2, 2>(desc, block_n, block_k, stream);
  }
  return shape.token_groups == 2
             ? launch_fp8_tc_kernel<4, 1, 2>(desc, block_n, block_k, stream)
             : launch_fp8_tc_kernel<4, 1, 1>(desc, block_n, block_k, stream);
}

}  // namespace onecat::sm70::fp8_detail

#endif  // !ONECAT_TARGET_SM75

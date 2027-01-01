// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for FP16 weights stored row-major [N, K] (C = alpha * A @ W^T for a
// handful of rows A). The weight is the MMA operand A (rows = output columns), the activations
// the operand B (columns = tokens), so one warp instruction serves 8 tokens at the price of one
// and the time of M = 2 and M = 8 is the weight traffic; the FP32 accumulation is the MMA's,
// rounded once to FP16 (or kept, for FP32 outputs such as router logits). Compared with cuBLAS
// the sum over K is taken in a different order (per quad pair / warp partial sums), not
// bit-identical. Volta: mma.m8n8k4, K in steps of 64 (fp16_dense_tc.cu, kernels in
// fp16_dense_tc_kernels.cuh).
//
// One selection point: `fp16_tc_decode_served`, one launch entry:
// `launch_fp16_tc_decode`. In fp16_hmma_decode.cu, try_launch_fp16_decode calls
// the two and launch_fp16_row_invariant only the launch.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "onecat/ops_gemm.h"

namespace onecat::sm70::fp16_detail {

// CTA shape of a launch: warps splitting K, and the K steps a warp loads before it computes.
struct Fp16TcShape {
  int warps;
  int steps;
};

// Tokens a call may have: the 8 columns of one MMA (the n of mma.m8n8k4). Larger M keeps its
// paths: the prefix-cache contract (test_prefix_numerics) needs equal results for equal rows at
// chunk sizes of 16 and more.
inline constexpr int kTcMaxTokens = 8;

// Whether the tensor-core GEMM is not slower than the route the call took before (see
// try_launch_fp16_decode: the m8 HMMA kernel for M of 2..8 with FP16 output, N >= 512 a multiple
// of 32 and K a multiple of 64; otherwise the CUDA-core GEMV for M <= 4, and for M of 5..8 with
// N < 256, N > 4096 or K < 1024; otherwise cuBLAS). Where both routes stream the
// weights at the memory roofline (wide N, mid K) they are within a few percent of each other, and
// the old route is kept. The bounds were fitted on V100 sweeps of four shape sets (N = 64..151936,
// K = 64..16384, M = 2..8, FP16 and FP32 output, each call timed in a CUDA graph over rotating
// copies of the weights); a fifth set of shapes that took no part in the fit is the check quoted
// in the commit message, with the calls on which the rule is slower than the old route.
//  - Too few output rows for the weight stream: N below 64 for K < 1024; N below 96 for K of 1024
//    or more; N <= 128 from K = 1280 at M <= 4, where the GEMV splits K over more blocks.
//  - FP32 output at M <= 5 with a very wide N (lm_head logits, N >= 65536, K >= 512): both routes
//    are bound by the weight stream, the tensor cores are 1 to 5 % slower.
//  - K <= 128: served (the GEMV is at its worst on a short K).
//  - N not a multiple of 8 at M >= 5: served (above the minimum N of the first item). The old route is plain cuBLAS there; the tensor
//    cores take 50 to 63 % less time, and cuBLAS was up to 81 times over the FP16 rounding bound
//    (split-K with FP16 partial sums).
//  - FP32 output at M >= 5 (no m8 HMMA kernel, cuBLAS FP32): served at every N, 13 to 85 % faster.
//  - FP32 output at M <= 4: served up to N = 768 (N = 1024 from K = 1024); wider calls are parity.
//  - FP16 output at M <= 4: up to N = 768 for K <= 384, up to N = 1536 for K below 1024 and up to
//    N = 1536 or from K = 2560 beyond.
//  - FP16 output at M >= 5: up to N = 1536 below K = 1024; from K = 1024 N <= 576 and N >= 1024,
//    except N >= 3584 below K = 2560.
inline constexpr bool tc_beats_old_route(int tokens, int n, int k, bool out_fp32) {
  const int min_rows = k < 1024 ? 64 : ((tokens <= 4 && k >= 1280) ? 129 : 96);
  if (n < min_rows) return false;
  if (out_fp32 && tokens <= 5 && n >= 65536 && k >= 512) return false;
  if (k <= 128 || (n % 8 != 0 && tokens >= 5)) return true;
  if (out_fp32) return tokens >= 5 || n <= (k >= 1024 ? 1024 : 768);
  if (tokens <= 4) {
    if (k <= 384) return n <= 768;
    if (k < 1024) return n <= 1536;
    return n <= 1536 || k >= 2560;
  }
  if (k < 1024) return n <= 1536;
  if (n <= 576) return true;
  return n >= 1024 && !(n >= 3584 && k < 2560);
}

// Whether the tensor-core GEMM serves the call: 2 <= M <= kTcMaxTokens, K a multiple of the
// K step, 16-byte aligned operands, beta 0 and no bias (the epilogue is alpha times the
// product). Without row_invariant M = 1 stays on the CUDA-core GEMV: one token
// wastes seven of the eight MMA columns. So do the calls tc_beats_old_route
// rejects.
bool fp16_tc_decode_served(const OnecatGemmFp16Desc* desc);

// The CTA shape the library uses for the call on a device with `sm_count` SMs: 16 warps splitting
// K when K >= 2048 and the call has fewer than half as many 8-row tiles as the device has SMs, else
// 4; two 64-K windows per load step for K of 320..768 and, on those narrow calls, from K = 3072,
// else one. Measured over the calls above: on average 1.5 percent above the best of the 9 shapes
// per call (16 / 8 / 4 warps x 1 / 2 windows).
Fp16TcShape select_fp16_tc_shape(const OnecatGemmFp16Desc* desc, int sm_count);

// Launches the kernel on the current device for a call `fp16_tc_decode_served`
// accepted, or for 1 to 8 rows of a row_invariant call
// (launch_fp16_row_invariant).
OnecatStatus launch_fp16_tc_decode(const OnecatGemmFp16Desc* desc, cudaStream_t stream);

}  // namespace onecat::sm70::fp16_detail

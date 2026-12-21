// SPDX-License-Identifier: Apache-2.0
// The kernel of the FP16 tensor-core decode GEMM (design: fp16_dense_tc.h), with the CTA shape as
// template parameters. Included by fp16_dense_tc.cu (the launches) and by the benchmark, which
// sweeps the shapes the library picks from. STRICT HYGIENE: Zero Torch / Python / getenv.
// lmem == 0.
//
// Volta fragment mapping (shared helpers: dense_tc_mma_sm70.cuh): the warp is four quad pairs, QP
// q reads the 16 K of chunk q of a 64-K window, a thread supplies row j of operand A (a weight
// row) and column j of operand B (a token).
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "../common/sm70_common.cuh"
#include "dense_tc_mma_sm70.cuh"

namespace onecat::sm70::fp16_detail {
namespace {  // internal linkage: every includer holds its own instantiations

inline constexpr int kTcTokenGroup = 8;      // tokens one MMA column group serves
inline constexpr int kVoltaWindow = 64;      // K of a Volta window: four 16-K chunks, one per QP

// Warps: warps splitting K; kWindowsPerStep: 64-K windows a warp loads before it computes (the
// memory-level parallelism of the weight stream); kOutFp32: FP32 output (else FP16). One 8-row
// tile of weights and the eight tokens of one MMA column group per CTA.
template <int Warps, int kWindowsPerStep, bool kOutFp32>
__global__ __launch_bounds__(Warps * 32, 16 / Warps) void fp16_tc_kernel(
    const half* __restrict__ weight, const half* __restrict__ input, void* __restrict__ output,
    int m, int n, int k, float alpha) {
  constexpr int kRows = 8;
  __shared__ float partials[Warps][kTcTokenGroup][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad_pair = (lane >> 2) & 3;
  const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int windows = k / kVoltaWindow;
  const int row0 = static_cast<int>(blockIdx.x) * kRows;

  // Own weight row j (operand A) and own token j (operand B); the 16-K chunk of this QP is two
  // 16-byte loads.
  const int own_row = min(row0 + j, n - 1);
  const uint4* w_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(own_row) * k) + 2 * quad_pair;
  const int token = min(j, m - 1);
  const uint4* x_ptr =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) + 2 * quad_pair;
  // C fragment rows of this thread: r = 4 * (lane bit 4) + (lane & 1), and r + 2.
  const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);

  onecat::sm70::MmaAcc8 total;
  total.zero();
  for (int window0 = warp * kWindowsPerStep; window0 < windows;
       window0 += Warps * kWindowsPerStep) {
    uint4 q[kWindowsPerStep][2], xa[kWindowsPerStep], xb[kWindowsPerStep];
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
      const int window = window0 + u;
      if (window < windows) {
        q[u][0] = __ldcs(w_ptr + 8 * window);
        q[u][1] = __ldcs(w_ptr + 8 * window + 1);
        xa[u] = __ldg(x_ptr + 8 * window);
        xb[u] = __ldg(x_ptr + 8 * window + 1);
      } else {
        q[u][0] = q[u][1] = xa[u] = xb[u] = make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
      onecat::sm70::dense_tc::mma_chunk_fp16(total, q[u][0], q[u][1], xa[u], xb[u]);
    }
  }

  // Sum the four QPs, then the warps. After the shuffles every lane of a row-column position of
  // QP 0 (lane bits 2..3 == 0) holds the sum; those eight lanes write the 8 x 8 tile.
  onecat::sm70::dense_tc::reduce_quad_pairs(total);
  if (quad_pair == 0) {
    const int c_token = 2 * ((lane >> 1) & 1);
    partials[warp][c_token + 0][c_row] = total.v0;
    partials[warp][c_token + 1][c_row] = total.v1;
    partials[warp][c_token + 0][c_row + 2] = total.v2;
    partials[warp][c_token + 1][c_row + 2] = total.v3;
    partials[warp][c_token + 4][c_row] = total.v4;
    partials[warp][c_token + 5][c_row] = total.v5;
    partials[warp][c_token + 4][c_row + 2] = total.v6;
    partials[warp][c_token + 5][c_row + 2] = total.v7;
  }
  __syncthreads();
  for (int e = tid; e < kTcTokenGroup * kRows; e += Warps * 32) {
    const int out_token = e / kRows;
    const int row = e % kRows;
    const int col = row0 + row;
    if (out_token < m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += partials[w][out_token][row];
      if constexpr (kOutFp32) {
        static_cast<float*>(output)[static_cast<size_t>(out_token) * n + col] = alpha * sum;
      } else {
        static_cast<half*>(output)[static_cast<size_t>(out_token) * n + col] =
            __float2half_rn(alpha * sum);
      }
    }
  }
}

// Launches of a call (`desc` as OnecatGemmFp16Desc: a = activations, b = weights).
template <int Warps, int kWindowsPerStep>
OnecatStatus launch_fp16_tc_kernel(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, 8));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_kernel<Warps, kWindowsPerStep, true><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_kernel<Warps, kWindowsPerStep, false><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_kernel");
}

}  // namespace
}  // namespace onecat::sm70::fp16_detail

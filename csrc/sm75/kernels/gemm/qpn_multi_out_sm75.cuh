// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The up to five output matrices of one QPN GEMM, which split the N columns of
// the packed weight between them.
#pragma once

#include <cuda_fp16.h>

#include <cstddef>

namespace onecat::sm75 {

struct MultiOutPod {
  half *o0, *o1, *o2, *o3, *o4;
  int e0, e1, e2, e3, e4;
  int w0, w1, w2, w3, w4;
  int num_outs;
};

static __device__ __forceinline__ void qpn_store_multi_out(
    const MultiOutPod& pod, int row_out, int col, int n, half vh) {
  if (col >= n) return;
  if (col < pod.e0) {
    if (pod.o0) pod.o0[static_cast<size_t>(row_out) * pod.w0 + col] = vh;
  } else if (col < pod.e1) {
    if (pod.o1)
      pod.o1[static_cast<size_t>(row_out) * pod.w1 + (col - pod.e0)] = vh;
  } else if (col < pod.e2) {
    if (pod.o2)
      pod.o2[static_cast<size_t>(row_out) * pod.w2 + (col - pod.e1)] = vh;
  } else if (col < pod.e3) {
    if (pod.o3)
      pod.o3[static_cast<size_t>(row_out) * pod.w3 + (col - pod.e2)] = vh;
  } else {
    if (pod.o4)
      pod.o4[static_cast<size_t>(row_out) * pod.w4 + (col - pod.e3)] = vh;
  }
}

// Output matrix of the column tile that starts at `col`: its base pointer, its
// row length and the tile's first column in it. A tile must not straddle two
// outputs.
__device__ __forceinline__ void qpn_resolve_tile(const MultiOutPod& pod,
                                                 int col, half*& dst,
                                                 int& stride, int& col0) {
  if (col < pod.e0) {
    dst = pod.o0;
    stride = pod.w0;
    col0 = col;
  } else if (col < pod.e1) {
    dst = pod.o1;
    stride = pod.w1;
    col0 = col - pod.e0;
  } else if (col < pod.e2) {
    dst = pod.o2;
    stride = pod.w2;
    col0 = col - pod.e1;
  } else if (col < pod.e3) {
    dst = pod.o3;
    stride = pod.w3;
    col0 = col - pod.e2;
  } else {
    dst = pod.o4;
    stride = pod.w4;
    col0 = col - pod.e3;
  }
}

}  // namespace onecat::sm75

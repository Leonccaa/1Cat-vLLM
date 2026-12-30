// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Exact FP16 decode GEMM (1 <= M <= 32) that reads the weights where prefill keeps them, row-major,
// so a model needs no packed second copy of them. A block computes 8 weight rows; its warps share the
// columns, and each reads whole 128-byte lines (64 columns of 8 rows), which are whole HBM2 bursts.
// The weight is the MMA operand A; partial sums over K are FP32.
//
// The weight may be up to three matrices one below the other (`weights`, all [n_i, k]) or two side
// by side (`weights[0]` [n, k0] and `weight1` [n, k1], with an input of its own for each), and the
// output may be cut into up to five. STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <cuda_runtime.h>

#include <algorithm>

#include "dense_tc_mma_sm70.cuh"
#include "fp16_gemm_common.cuh"
#include "fp16_m16_packed.cuh"
#include "fp8_gemm_common.cuh"
#include "onecat/ops.h"
#include "runtime/internal.hpp"

namespace {

using onecat::sm70::MmaAcc8;
using onecat::sm70::dense_tc::mma_chunk_fp16;
using onecat::sm70::dense_tc::reduce_quad_pairs;
using onecat::sm70::fp16_detail::m8_clamped_relu2;
using onecat::sm70::fp8_detail::SplitOutPod;

struct RowsPod {
  const half* w[3];
  int end[3];            // first row after each matrix
  const half* w1;        // beside w[0]
  const half* a;
  const half* a1;        // K-concat: input of w1; else input of the rows from `split_a` on
  int lda, lda1;
  int split_a;
  int m, n, k, k0;
  int interleave;
  float clamp;           // applied to the rows from `split_a` on
  int out_fp32;          // bit i: output i is FP32
};

__device__ __forceinline__ void load_line(uint4& lo, uint4& hi, const half* p) {
  lo = __ldg(reinterpret_cast<const uint4*>(p));
  hi = __ldg(reinterpret_cast<const uint4*>(p) + 1);
}

constexpr int kRows = 8;     // weight rows of a block
constexpr int kWindow = 64;  // columns a warp reads at a time

template <int Warps, int Groups, bool kConcat>
__global__ __launch_bounds__(Warps * 32, Warps == 4 ? 4 : 2) void fp16_rows_decode_kernel(
    const RowsPod d, const SplitOutPod out) {
  __shared__ float partials[Warps][Groups * 8][kRows + 1];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;  // which 16 of the window's columns
  const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int row0 = blockIdx.x * kRows;

  // Never index `d` with a value known at run time only: the compiler then copies all of it to the stack.
  const bool in0 = row0 < d.end[0], in1 = row0 < d.end[1];
  const half* const matrix = in0 ? d.w[0] : (in1 ? d.w[1] : d.w[2]);
  const int seg_begin = in0 ? 0 : (in1 ? d.end[0] : d.end[1]);
  const int seg_end = in0 ? d.end[0] : (in1 ? d.end[1] : d.end[2]);
  // Rows past the last one are computed from it and thrown away.
  const int row = min(row0 + j, seg_end - 1) - seg_begin;
  const bool second_input = !kConcat && d.a1 != nullptr && row0 >= d.split_a;
  const half* input = second_input ? d.a1 : d.a;
  const int lda = second_input ? d.lda1 : d.lda;

  const int windows = d.k / kWindow, windows0 = d.k0 / kWindow;
  const int per = windows / Warps, extra = windows % Warps;
  const int first = d.interleave ? warp : warp * per + min(warp, extra);
  const int count = d.interleave ? (windows - warp + Warps - 1) / Warps : per + (warp < extra);
  const int step = d.interleave ? Warps : 1;

  const half* const wa = matrix + static_cast<size_t>(row) * (kConcat ? d.k0 : d.k) + quad * 16;
  const half* const wb = kConcat ? d.w1 + static_cast<size_t>(row) * (d.k - d.k0) + quad * 16 : nullptr;
  const half* xa[Groups];
  const half* xb[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const int token = g * 8 + j;
    xa[g] = token < d.m ? input + static_cast<size_t>(token) * lda + quad * 16 : nullptr;
    xb[g] = kConcat && token < d.m ? d.a1 + static_cast<size_t>(token) * d.lda1 + quad * 16 : nullptr;
  }
  auto weight_at = [&](int window) {
    return kConcat && window >= windows0 ? wb + (window - windows0) * kWindow : wa + window * kWindow;
  };

  MmaAcc8 acc[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g) acc[g].zero();

  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 w0 = zero, w1 = zero;
  if (count > 0) {
    const uint4* p = reinterpret_cast<const uint4*>(weight_at(first));
    w0 = __ldcs(p);
    w1 = __ldcs(p + 1);
  }
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    const int window = first + i * step;
    uint4 n0 = zero, n1 = zero;
    if (i + 1 < count) {
      const uint4* p = reinterpret_cast<const uint4*>(weight_at(window + step));
      n0 = __ldcs(p);
      n1 = __ldcs(p + 1);
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      if (Groups > 1 && g * 8 >= d.m) continue;
      uint4 x0 = zero, x1 = zero;
      if (xa[g] != nullptr) {
        load_line(x0, x1, kConcat && window >= windows0 ? xb[g] + (window - windows0) * kWindow : xa[g] + window * kWindow);
      }
      mma_chunk_fp16(acc[g], w0, w1, x0, x1);
    }
    w0 = n0;
    w1 = n1;
  }

  const int r = 4 * ((lane >> 4) & 1) + (lane & 1);
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    reduce_quad_pairs(acc[g]);
    if (quad == 0) {
      const int t = 2 * ((lane >> 1) & 1) + g * 8;
      partials[warp][t][r] = acc[g].v0;
      partials[warp][t + 1][r] = acc[g].v1;
      partials[warp][t][r + 2] = acc[g].v2;
      partials[warp][t + 1][r + 2] = acc[g].v3;
      partials[warp][t + 4][r] = acc[g].v4;
      partials[warp][t + 5][r] = acc[g].v5;
      partials[warp][t + 4][r + 2] = acc[g].v6;
      partials[warp][t + 5][r + 2] = acc[g].v7;
    }
  }
  __syncthreads();

  const int tokens = min(d.m, Groups * 8);
  for (int e = threadIdx.x; e < tokens * kRows; e += Warps * 32) {
    const int token = e / kRows, local = e - token * kRows, col = row0 + local;
    float value = 0.0f;
#pragma unroll
    for (int part = 0; part < Warps; ++part) value += partials[part][token][local];
    half* dst = nullptr;
    int ld = 0, begin = 0, index = 0;
    if (col < out.e0) {
      dst = out.o0; ld = out.n0;
    } else if (col < out.e1) {
      dst = out.o1; ld = out.n1; begin = out.e0; index = 1;
    } else if (col < out.e2) {
      dst = out.o2; ld = out.n2; begin = out.e1; index = 2;
    } else if (col < out.e3) {
      dst = out.o3; ld = out.n3; begin = out.e2; index = 3;
    } else if (col < out.e4) {
      dst = out.o4; ld = out.n4; begin = out.e3; index = 4;
    }
    if (dst == nullptr) continue;
    const size_t at = static_cast<size_t>(token) * ld + (col - begin);
    if ((d.out_fp32 >> index) & 1) {
      reinterpret_cast<float*>(dst)[at] = value;
    } else {
      if (d.clamp != 0.0f && col >= d.split_a) value = m8_clamped_relu2(value, d.clamp);
      dst[at] = __float2half_rn(value);
    }
  }
}

template <int Warps, bool kConcat>
void launch(const RowsPod& d, const SplitOutPod& out, cudaStream_t stream) {
  const unsigned int blocks = static_cast<unsigned int>((d.n + kRows - 1) / kRows);
  if (d.m <= 8) {
    fp16_rows_decode_kernel<Warps, 1, kConcat><<<blocks, Warps * 32, 0, stream>>>(d, out);
  } else if (d.m <= 16) {
    fp16_rows_decode_kernel<Warps, 2, kConcat><<<blocks, Warps * 32, 0, stream>>>(d, out);
  } else {
    fp16_rows_decode_kernel<Warps, 4, kConcat><<<blocks, Warps * 32, 0, stream>>>(d, out);
  }
}

constexpr int kInterleaved = 1, kEightWarps = 2;

// The fastest shape by measurement on V100-SXM2 at 1530 MHz: four warps where one wave
// of blocks or little more covers the rows, eight where there are few rows or several waves.
int pick_shape(int m, int n, int k) {
  if (n >= 16384) return m <= 16 ? (kEightWarps | kInterleaved) : kInterleaved;
  if (n <= 1024) return kEightWarps;
  if (m <= 8) return 0;
  if (k > 4096) return kInterleaved;
  return n <= 2048 || n > 4096 ? kEightWarps : 0;
}

OnecatStatus bad(const char* why) {
  onecat::detail::set_last_error("onecat_gemm_fp16_rows: %s", why);
  return ONECAT_ERR_INVALID_ARG;
}

bool aligned(const void* p, uintptr_t to) { return (reinterpret_cast<uintptr_t>(p) & (to - 1)) == 0; }

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp16_rows(const OnecatGemmFp16RowsDesc* desc, OnecatStream stream) {
  if (desc == nullptr) return bad("null desc");
  const int m = desc->m, k = desc->k;
  if (m == 0) return ONECAT_OK;
  if (m < 0 || m > 32 || k <= 0 || k % kWindow != 0) return bad("1 <= m <= 32 and k a multiple of 64 needed");
  if (desc->a == nullptr || !aligned(desc->a, 16) || !aligned(desc->a1, 16)) return bad("input");
  RowsPod d{};
  for (int i = 0; i < 3; ++i) {
    if (desc->weights[i] != nullptr) {
      if (desc->weight_rows[i] <= 0 || d.n % kRows != 0 || !aligned(desc->weights[i], 16)) return bad("weight");
      d.n += desc->weight_rows[i];
    } else if (i == 0) {
      return bad("weight");
    }
    d.w[i] = static_cast<const half*>(desc->weights[i]);
    d.end[i] = d.n;
  }
  const bool concat = desc->weight1 != nullptr;
  if (concat && (desc->a1 == nullptr || desc->k0 <= 0 || desc->k0 >= k || desc->k0 % kWindow != 0 ||
                 desc->weights[1] != nullptr || desc->clamp_limit != 0.0f || !aligned(desc->weight1, 16))) {
    return bad("second weight");
  }
  if (!concat && desc->a1 != nullptr && (desc->split_a <= 0 || desc->split_a % kRows != 0)) return bad("second input");
  d.w1 = static_cast<const half*>(desc->weight1);
  d.a = static_cast<const half*>(desc->a);
  d.a1 = static_cast<const half*>(desc->a1);
  d.k0 = concat ? desc->k0 : k;
  d.lda = desc->a_row_stride > 0 ? desc->a_row_stride : d.k0;
  d.lda1 = desc->a1_row_stride > 0 ? desc->a1_row_stride : (concat ? k - d.k0 : k);
  if (d.lda < d.k0 || d.lda % 8 != 0) return bad("row stride");
  if (d.a1 != nullptr && (d.lda1 < (concat ? k - d.k0 : k) || d.lda1 % 8 != 0)) return bad("row stride of a1");
  d.split_a = concat || desc->split_a <= 0 ? 0 : desc->split_a;
  d.m = m;
  d.k = k;
  d.clamp = desc->clamp_limit;
  d.out_fp32 = desc->out_fp32;

  SplitOutPod out{};
  half** o[5] = {&out.o0, &out.o1, &out.o2, &out.o3, &out.o4};
  int32_t* e[5] = {&out.e0, &out.e1, &out.e2, &out.e3, &out.e4};
  int32_t* ld[5] = {&out.n0, &out.n1, &out.n2, &out.n3, &out.n4};
  if (desc->num_outs <= 0 || desc->num_outs > 5) return bad("outputs");
  int total = 0;
  for (int i = 0; i < 5; ++i) {
    if (i < desc->num_outs) {
      if (desc->outputs[i] == nullptr || desc->n_list[i] <= 0 ||
          !aligned(desc->outputs[i], (desc->out_fp32 >> i) & 1 ? 4 : 2)) {
        return bad("outputs");
      }
      if (((desc->out_fp32 >> i) & 1) != 0 && desc->clamp_limit != 0.0f && total + desc->n_list[i] > d.split_a) {
        return bad("no activation on an FP32 output");
      }
      *o[i] = static_cast<half*>(desc->outputs[i]);
      *ld[i] = desc->n_list[i];
      total += desc->n_list[i];
    }
    *e[i] = total;
  }
  if (total != d.n) return bad("the outputs have to cover the weight's rows");

  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, "onecat_gemm_fp16_rows");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const int shape = desc->shape >= 0 ? desc->shape : pick_shape(m, d.n, k);
  d.interleave = shape & kInterleaved;
  if ((shape & kEightWarps) != 0) {
    concat ? launch<8, true>(d, out, cs) : launch<8, false>(d, out, cs);
  } else {
    concat ? launch<4, true>(d, out, cs) : launch<4, false>(d, out, cs);
  }
  return onecat::sm70::check_kernel_launch("fp16_rows_decode_kernel");
}

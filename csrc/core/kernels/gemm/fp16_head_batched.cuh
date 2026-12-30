// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L2 FP16 head-batched GEMM, FP32 accumulation: what the per-architecture entries
// (csrc/sm70 and csrc/sm75, fp16_head_batched*.cu) share. Each entry holds the skinny tensor-core
// kernel of its architecture for a few rows; every other call runs on cuBLAS strided batched.
//
// out[t, h, :n] = x[t, h, :k] @ w[h] for a handful of rows t. With so few rows the product is
// bound by reading the per-head weight matrices once; the kernels read each weight element once
// for all rows and run the dot on tensor cores (FP32 accumulation, one rounding to FP16 at the
// end, like the cuBLAS path they stand next to).
//
//   Volta  (csrc/sm70)  the rows are the 8 rows of A of its mma.
//   Turing (csrc/sm75)  the rows are the 16 rows of A of its mma.
//
// `launch_skinny` takes x [m, heads, k] and w [heads, k, n] (n contiguous), both 16-byte aligned,
// and out [m, heads, n] for a product in `kSkinny`. One rule decides which calls it gets:
// `skinny_served`.
#pragma once

#include "kernels/gemm/fp16_head_batched_cublas.cuh"

#include <cstdint>
#include <type_traits>
#include <utility>

namespace onecat::head_batched {

// The products the kernel takes. The kernel fixes three of the bounds: the rows of A of its mma
// (one mma covers all rows, so the weights are read once), the columns of one CTA and the k rows
// of one loop iteration of a warp. The others come from timings against cuBLAS on the card of the
// architecture (Tesla V100, Quadro RTX 8000): heads, k and n stay inside the grid that was timed
// (4 to 128 heads, k 128 to 1024, n 256 and 512, on Turing also 320, 384 and 448; values between
// the grid points of heads and k were only sampled), and the CTA count, the weight volume and on
// Turing the smallest k cut off the part of it where cuBLAS was the faster one (on Turing two
// rows at k 128). What lies outside stays on cuBLAS. A bound that the others imply on one
// architecture still binds on the other.
struct SkinnyRange {
  int32_t max_rows;     // rows of A of the mma (Volta: 8, Turing: 16)
  int32_t n_multiple;   // columns one CTA owns
  int32_t k_multiple;   // k rows one loop iteration of a warp reads
  int32_t min_rows;     // with one row cuBLAS is the faster one in part of the shapes
  int32_t min_heads;    // fewest heads measured
  int32_t max_heads;    // most heads measured
  int32_t min_k;        // smallest k served
  int32_t max_k;        // largest k measured
  int32_t min_n;        // smallest n measured
  int32_t max_n;        // largest n measured
  int64_t min_ctas;     // smallest heads * n / n_multiple at which the kernel was the faster one
  int64_t max_weights;  // largest heads * k * n at which the kernel was the faster one
};

// The range of the library's kernel and the kernel itself (x and w 16-byte aligned, the product
// in `kSkinny`), both defined by the architecture's entry file.
extern const SkinnyRange kSkinny;
OnecatStatus launch_skinny(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                           int32_t k, int32_t n, cudaStream_t stream);

// m rows of `heads` heads with a [k, n] weight each, all positive.
inline bool skinny_in_range(int32_t m, int32_t heads, int32_t k, int32_t n) {
  if (m < kSkinny.min_rows || m > kSkinny.max_rows || heads < kSkinny.min_heads ||
      heads > kSkinny.max_heads || k < kSkinny.min_k || k > kSkinny.max_k || n < kSkinny.min_n ||
      n > kSkinny.max_n || k % kSkinny.k_multiple != 0 || n % kSkinny.n_multiple != 0) {
    return false;
  }
  const int64_t ctas = int64_t{heads} * (n / kSkinny.n_multiple);
  return ctas >= kSkinny.min_ctas && int64_t{heads} * k * n <= kSkinny.max_weights;
}

// {w[r0][j], w[r1][j]} as one half2 register, for the 8-column loads a and b of weight rows r0
// and r1: register kColumn / 2 of a load holds two adjacent columns, the permute takes the low
// (even kColumn) or the high (odd kColumn) half of it from both rows.
template <int kColumn>
__device__ __forceinline__ uint32_t k_pair(const uint32_t (&a)[4], const uint32_t (&b)[4]) {
  return __byte_perm(a[kColumn >> 1], b[kColumn >> 1], (kColumn & 1) ? 0x7632 : 0x5410);
}

// f(std::integral_constant<int, c>) for c = 0 .. kCount - 1, unrolled at compile time: the
// per-column accumulator index stays a constant and the accumulators stay in registers.
template <typename F, int... kColumns>
__device__ __forceinline__ void for_each_column_impl(F&& f, std::integer_sequence<int, kColumns...>) {
  (f(std::integral_constant<int, kColumns>{}), ...);
}
template <int kCount, typename F>
__device__ __forceinline__ void for_each_column(F&& f) {
  for_each_column_impl(f, std::make_integer_sequence<int, kCount>{});
}

// The single rule that sends a call to the skinny kernel: a product in its range (`kSkinny`) with
// x and w readable by its 16-byte loads (it stores the result value by value).
inline bool skinny_served(const OnecatGemmFp16HeadBatchedDesc* desc) {
  const auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
  return skinny_in_range(desc->m, desc->heads, desc->k, desc->n) &&
         aligned16(desc->x) && aligned16(desc->w);
}

inline OnecatStatus run_head_batched(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc,
    OnecatStream stream) {
  return run_head_batched_with(
      sess, desc, stream,
      [](const OnecatGemmFp16HeadBatchedDesc* call, cudaStream_t cuda_stream) {
        std::optional<OnecatStatus> served;
        if (skinny_served(call)) {
          served = launch_skinny(
              static_cast<const half*>(call->x), static_cast<const half*>(call->w),
              static_cast<half*>(call->out), call->m, call->heads, call->k, call->n,
              cuda_stream);
        }
        return served;
      });
}

}  // namespace onecat::head_batched

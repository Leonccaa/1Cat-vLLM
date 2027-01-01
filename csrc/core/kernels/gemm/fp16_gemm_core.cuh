// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for FP16 GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include <atomic>

#include "kernels/common/core_common.cuh"

namespace onecat::sm70::fp16_detail {

template <typename KernelFn>
inline void ensure_max_shared_carveout(std::atomic<uint32_t>& mask,
                                       KernelFn fn) {
  int dev = 0;
  (void)cudaGetDevice(&dev);
  const uint32_t dbit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (dbit == 0u || (mask.load(std::memory_order_relaxed) & dbit) == 0u) {
    if (cudaFuncSetAttribute(fn,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
        dbit != 0u) {
      mask.fetch_or(dbit, std::memory_order_relaxed);
    }
  }
}

inline constexpr float kNegInfF32 = -3.402823466e+38f;

static __device__ __forceinline__ float dot8_u4_f32(uint4 av, float w0, float w1,
                                             float w2, float w3, float w4,
                                             float w5, float w6, float w7) {
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(a01.x, w0, a01.y * w1);
  s = fmaf(a23.x, w2, s);
  s = fmaf(a23.y, w3, s);
  s = fmaf(a45.x, w4, s);
  s = fmaf(a45.y, w5, s);
  s = fmaf(a67.x, w6, s);
  s = fmaf(a67.y, w7, s);
  return s;
}

template <bool OutFp32>
static __device__ __forceinline__ void write_gemv_elem(void* c_ptr, size_t idx,
                                                float acc, float alpha,
                                                float beta, float bias_val) {
  float val = alpha * acc;
  if (beta != 0.0f) {
    if constexpr (OutFp32) {
      val = fmaf(beta, static_cast<const float*>(c_ptr)[idx], val);
    } else {
      val = fmaf(beta, __half2float(static_cast<const half*>(c_ptr)[idx]), val);
    }
  }
  val += bias_val;
  if constexpr (OutFp32) {
    static_cast<float*>(c_ptr)[idx] = val;
  } else {
    static_cast<half*>(c_ptr)[idx] = __float2half_rn(val);
  }
}


static __device__ __forceinline__ void bounded_warp_argmax(float& val, int32_t& idx) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float o_val = __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    const int32_t o_idx = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (o_val > val || (o_val == val && o_idx < idx)) {
      val = o_val;
      idx = o_idx;
    }
  }
}

OnecatStatus try_launch_fp16_strided_batched_decode(
    const OnecatGemmFp16StridedBatchedDesc* desc, cudaStream_t cu_stream,
    bool* handled);

OnecatStatus try_launch_fp16_decode(OnecatSession sess,
                                    const OnecatGemmFp16Desc* desc,
                                    cudaStream_t cu_stream, bool* handled);

// The decode route of a row_invariant call (ops_gemm.h) of 1 to 8 rows whose
// operands onecat_gemm_fp16 has checked: chosen by N, K and the device, never
// by M, so a row has the same bytes at every M. A backend without such a route
// fails the call.
OnecatStatus launch_fp16_row_invariant(const OnecatGemmFp16Desc* desc,
                                       cudaStream_t cu_stream);

// Internal cross-TU cuBLAS GEMM with FP16 operands and FP32 accumulation, the one behind
// onecat_gemm_fp16: row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]. The N
// output columns are written with a row stride of `ldc` (N for a whole output; wider when the
// caller fills a column range of a larger one). `cublas` is the session handle, already bound
// to `cu_stream`. An FP16 output never takes a split-K whose partial sums are reduced in FP16.
// `row_invariant` asks for an algorithm whose result for a row does not depend on M
// (onecat_gemm_fp16); a call it has no such algorithm for takes cublasGemmEx, as before.
// Without it the algorithm is the first one the cuBLASLt heuristic offers for the row bucket
// of the call, with its partial sums in FP32 (the FP8 block prefill, which was never
// row-invariant); such a call never takes cublasGemmEx for an FP16 output, it fails instead.
// `caller` names the entry point in error texts.
OnecatStatus gemm_fp16_tn_fp32acc(OnecatSession sess, cublasHandle_t cublas,
                                  int dev, int m, int n, int k, float alpha,
                                  float beta, const void* a, const void* b,
                                  void* c, int ldc, bool out_fp32,
                                  bool row_invariant, const char* caller,
                                  cudaStream_t cu_stream);

// Internal cross-TU host launcher for bank-free BK=128 (with tail64) TileN=32
// M<=8 HMMA884 (256 threads / 8 warps) with optional deterministic Split-K.
OnecatStatus launch_fp16_bk64_n32_m8_splitk(
    const half* a, const half* b, half* c, float* splitk_partial,
    unsigned int* splitk_done, int m, int n, int k, int split_k, float alpha,
    float beta, cudaStream_t cu_stream);

// Internal cross-TU host launcher for bank-free XOR-swizzled BK=128 TileN=8
// M<=8 HMMA884 (wave-balanced zero-Split-K path, e.g. N=3072 K=1024).
OnecatStatus launch_fp16_bk128_n8_m8(const half* a, const half* b, half* c,
                                     int m, int n, int k, float alpha,
                                     float beta, cudaStream_t cu_stream);

// Internal cross-TU host launcher for extended BoundedW8A8 LM Head (M=41..256).
OnecatStatus launch_bounded_lm_head_w8a16_ext(
    const half* x_fp16, const float* x_l2, const int8_t* w_i8,
    const half* s_g128, const float2* ew_row_l2, float* cta_best_u,
    int32_t* cta_best_id, float* cta_sec_u, int32_t m, int32_t n_local,
    int32_t k, int32_t num_ctas, cudaStream_t cu_stream);

}  // namespace onecat::sm70::fp16_detail

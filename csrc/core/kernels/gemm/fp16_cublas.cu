// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 FP16 cuBLAS/cuBLASLt GEMM, Quant/Remap & MTP Helpers (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "kernels/gemm/fp16_gemm_core.cuh"
#include "runtime/internal.hpp"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp16_detail::bounded_warp_argmax;
using onecat::sm70::fp16_detail::kNegInfF32;
using onecat::sm70::fp16_detail::try_launch_fp16_decode;
using onecat::sm70::fp16_detail::try_launch_fp16_strided_batched_decode;
using onecat::sm70::fp16_detail::write_gemv_elem;

template <bool OutFp32>
__global__ void fp16_gemm_add_bias_kernel(void* __restrict__ c,
                                          const half* __restrict__ bias, int m,
                                          int n) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int col = static_cast<int>(idx % static_cast<size_t>(n));
    const float bval = __half2float(__ldg(bias + col));
    if constexpr (OutFp32) {
      static_cast<float*>(c)[idx] += bval;
    } else {
      half* out = static_cast<half*>(c);
      out[idx] = __float2half_rn(__half2float(out[idx]) + bval);
    }
  }
}

__global__ __launch_bounds__(256, 4) void fp16_gemm_add_bias_vec8_kernel(
    half* __restrict__ c, const half* __restrict__ bias, int m, int n8) {
  const uint4* __restrict__ b_vec = reinterpret_cast<const uint4*>(bias);
  for (int row = static_cast<int>(blockIdx.y); row < m;
       row += static_cast<int>(gridDim.y)) {
    uint4* __restrict__ c_row = reinterpret_cast<uint4*>(
        c + static_cast<size_t>(row) * (static_cast<size_t>(n8) << 3));
    for (int col8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         col8 < n8; col8 += static_cast<int>(gridDim.x) * blockDim.x) {
      const uint4 cv = c_row[col8];
      const uint4 bv = __ldg(b_vec + col8);
      auto add2 = [](uint32_t cu, uint32_t bu) -> uint32_t {
        half2 ch, bh;
        memcpy(&ch, &cu, sizeof(ch));
        memcpy(&bh, &bu, sizeof(bh));
        const float2 cf = __half22float2(ch);
        const float2 bf = __half22float2(bh);
        const half2 oh = __floats2half2_rn(cf.x + bf.x, cf.y + bf.y);
        uint32_t out;
        memcpy(&out, &oh, sizeof(out));
        return out;
      };
      c_row[col8] = make_uint4(add2(cv.x, bv.x), add2(cv.y, bv.y),
                               add2(cv.z, bv.z), add2(cv.w, bv.w));
    }
  }
}

template <bool OutFp32>
__global__ void fp16_gemm_k0_kernel(void* __restrict__ c,
                                    const half* __restrict__ bias, int m, int n,
                                    float beta) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int col = static_cast<int>(idx % static_cast<size_t>(n));
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
    write_gemv_elem<OutFp32>(c, idx, 0.0f, 0.0f, beta, bval);
  }
}

// 2D (N, M) multi-CTA vectorized FP16 GEMV for tiny-N multi-token decode
// (e.g., GDN in_proj_ba N=24, K=5120, M=2..8 -> 24*5=120 CTAs across 80 SMs!).
// B (245 KB) broadcasts through V100's 6 MiB L2 while every CTA does 1 exact
// dot product with 4 warps (128 threads, 5 uint4/thread, zero tail, lmem == 0).

// ============================================================================
// Boot-Time FP16 -> NVFP4 (Group-16 E2M1 + FP8 E4M3FN) Quantizer & MTP Helpers
// STRICT HYGIENE: Zero local memory spill (lmem == 0), regs <= 64.
// ============================================================================

__device__ __forceinline__ uint8_t float_pos_to_fp8_e4m3fn_rn(float x) {
  if (!(x > 0.0f)) {
    return 0u;
  }
  if (x >= 448.0f) {
    return 0x7Eu;  // max finite E4M3FN = 448.0 (never NaN 0x7F)
  }
  if (x < 0.015625f) {
    // Subnormal range [0, 2^-6): mantissa step = 2^-9 (= 1/512)
    int m = __float2int_rn(x * 512.0f);
    if (m <= 0) return 0u;
    if (m >= 8) return 0x08u;  // exact 2^-6 normal
    return static_cast<uint8_t>(m);
  }
  const uint32_t u = __float_as_uint(x);
  int exp8 = static_cast<int>((u >> 23) & 0xFFu) - 120;  // exp32 - 127 + 7
  const uint32_t mant = u & 0x7FFFFFu;
  uint32_t top3 = mant >> 20;
  const uint32_t rem = mant & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (top3 & 1u))) {
    ++top3;
    if (top3 == 8u) {
      top3 = 0u;
      ++exp8;
    }
  }
  if (exp8 >= 15 && top3 >= 7u) {
    return 0x7Eu;
  }
  return static_cast<uint8_t>((exp8 << 3) | static_cast<int>(top3));
}

__device__ __forceinline__ uint32_t quant_e2m1_nibble(float v, float inv_eff) {
  const uint32_t sign = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v) * inv_eff;
  uint32_t mag = 0u;
  if (a >= 5.0f) {
    mag = 7u;
  } else if (a >= 3.5f) {
    mag = 6u;
  } else if (a >= 2.5f) {
    mag = 5u;
  } else if (a >= 1.75f) {
    mag = 4u;
  } else if (a >= 1.25f) {
    mag = 3u;
  } else if (a >= 0.75f) {
    mag = 2u;
  } else if (a >= 0.25f) {
    mag = 1u;
  }
  return sign | mag;
}

__global__ __launch_bounds__(256, 4) void fp16_absmax_kernel(
    const half* __restrict__ data, int64_t numel, float* __restrict__ out_max) {
  __shared__ float s_warp[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float mx = 0.0f;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(data) & 15u) == 0u);
  const int64_t vec_n = aligned16 ? (numel >> 3) : 0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if (vec_n > 0) {
    const uint4* vptr = reinterpret_cast<const uint4*>(data);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         i < vec_n; i += stride) {
      const uint4 raw = __ldcs(vptr + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
      mx = fmaxf(mx, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      mx = fmaxf(mx, fmaxf(fabsf(f1.x), fabsf(f1.y)));
      mx = fmaxf(mx, fmaxf(fabsf(f2.x), fabsf(f2.y)));
      mx = fmaxf(mx, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
  }
  for (int64_t i =
           (vec_n << 3) + static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
       i < numel; i += stride) {
    mx = fmaxf(mx, fabsf(__half2float(__ldg(data + i))));
  }

  mx = onecat::sm70::warp_reduce_max(mx);
  if (lane == 0) s_warp[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_warp[lane] : 0.0f;
    v = onecat::sm70::warp_reduce_max(v);
    if (lane == 0 && v > 0.0f) {
      // Positive IEEE FP32 bit patterns are monotonically ordered as uint32_t.
      atomicMax(reinterpret_cast<unsigned int*>(out_max), __float_as_uint(v));
    }
  }
}

__global__ __launch_bounds__(256, 4) void quantize_fp16_to_nvfp4_raw_kernel(
    const half* __restrict__ src_fp16, const int32_t* __restrict__ row_indices,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
    int32_t num_rows, int32_t k, float global_scale) {
  const int32_t groups_k16 = k >> 4;
  const size_t total = static_cast<size_t>(num_rows) * groups_k16;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const float inv_6gs = 1.0f / (6.0f * fmaxf(global_scale, 1e-12f));

  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t dst_row =
        static_cast<int32_t>(idx / static_cast<size_t>(groups_k16));
    const int32_t g =
        static_cast<int32_t>(idx - static_cast<size_t>(dst_row) * groups_k16);
    const int32_t src_row =
        (row_indices != nullptr) ? __ldg(row_indices + dst_row) : dst_row;

    const half* row_ptr = src_fp16 + static_cast<size_t>(src_row) * k +
                          static_cast<size_t>(g) * 16;
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(row_ptr));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(row_ptr + 8));

    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&r0.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&r0.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&r0.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&r0.w));
    const float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&r1.x));
    const float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&r1.y));
    const float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&r1.z));
    const float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&r1.w));

    float amax =
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                             fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)),
                             fmaxf(fabsf(f5.x), fabsf(f5.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)),
                             fmaxf(fabsf(f7.x), fabsf(f7.y))));

    const uint8_t sb = float_pos_to_fp8_e4m3fn_rn(amax * inv_6gs);
    const float eff =
        fmaxf(onecat::sm70::fp8_e4m3_to_f32(sb) * global_scale, 1e-12f);
    const float inv_eff = 1.0f / eff;

    const uint32_t b0 = quant_e2m1_nibble(f0.x, inv_eff) |
                        (quant_e2m1_nibble(f0.y, inv_eff) << 4);
    const uint32_t b1 = quant_e2m1_nibble(f1.x, inv_eff) |
                        (quant_e2m1_nibble(f1.y, inv_eff) << 4);
    const uint32_t b2 = quant_e2m1_nibble(f2.x, inv_eff) |
                        (quant_e2m1_nibble(f2.y, inv_eff) << 4);
    const uint32_t b3 = quant_e2m1_nibble(f3.x, inv_eff) |
                        (quant_e2m1_nibble(f3.y, inv_eff) << 4);
    const uint32_t b4 = quant_e2m1_nibble(f4.x, inv_eff) |
                        (quant_e2m1_nibble(f4.y, inv_eff) << 4);
    const uint32_t b5 = quant_e2m1_nibble(f5.x, inv_eff) |
                        (quant_e2m1_nibble(f5.y, inv_eff) << 4);
    const uint32_t b6 = quant_e2m1_nibble(f6.x, inv_eff) |
                        (quant_e2m1_nibble(f6.y, inv_eff) << 4);
    const uint32_t b7 = quant_e2m1_nibble(f7.x, inv_eff) |
                        (quant_e2m1_nibble(f7.y, inv_eff) << 4);

    const uint2 packed = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                    b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    reinterpret_cast<uint2*>(out_codes)[idx] = packed;
    out_scales[idx] = sb;
  }
}

__global__ __launch_bounds__(256, 4) void gather_rows_fp16_kernel(
    const half* __restrict__ src, const int32_t* __restrict__ indices,
    half* __restrict__ dst, int32_t num_seqs, int32_t stride_rows,
    int32_t hidden_size) {
  const int32_t b = blockIdx.x;
  if (b >= num_seqs) return;
  const int32_t local_idx = __ldg(indices + b);
  const int32_t src_row = b * stride_rows + local_idx;
  const int32_t h_vec = hidden_size >> 3;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      src + static_cast<size_t>(src_row) * hidden_size);
  uint4* dst_v =
      reinterpret_cast<uint4*>(dst + static_cast<size_t>(b) * hidden_size);
  for (int32_t i = threadIdx.x; i < h_vec; i += blockDim.x) {
    dst_v[i] = __ldg(src_v + i);
  }
}

__global__ __launch_bounds__(64, 4) void remap_ids_i32_kernel(
    int32_t* __restrict__ ids, const int32_t* __restrict__ vocab_map,
    int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const int32_t local_id = ids[i];
    ids[i] = __ldg(vocab_map + local_id);
  }
}

// A row_invariant call (ops_gemm.h): the backend's one route for its N and K,
// in groups of the rows that route takes at once.
OnecatStatus launch_row_invariant_groups(const OnecatGemmFp16Desc* desc,
                                         cudaStream_t cu_stream) {
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(desc->b) & 15u) == 0u);
  if ((desc->k % 64) != 0 || !aligned16 || desc->beta != 0.0f ||
      desc->bias != nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16: row_invariant needs K a multiple of 64, a and b on "
        "16 bytes, beta 0 and no bias");
    return ONECAT_ERR_UNSUPPORTED;
  }
  constexpr int32_t kGroupRows = 8;
  const size_t out_elem = desc->out_fp32 ? sizeof(float) : sizeof(half);
  for (int32_t first = 0; first < desc->m; first += kGroupRows) {
    OnecatGemmFp16Desc group = *desc;
    group.a = static_cast<const half*>(desc->a) +
              static_cast<size_t>(first) * desc->k;
    group.c = static_cast<char*>(desc->c) +
              static_cast<size_t>(first) * desc->n * out_elem;
    group.m = std::min(kGroupRows, desc->m - first);
    const OnecatStatus st =
        onecat::sm70::fp16_detail::launch_fp16_row_invariant(&group, cu_stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp16(OnecatSession sess,
                                         const OnecatGemmFp16Desc* desc,
                                         OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) {
    return ONECAT_OK;
  }
  if (desc->c == nullptr ||
      (desc->k > 0 && (desc->a == nullptr || desc->b == nullptr))) {
    onecat::detail::set_last_error("onecat_gemm_fp16: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->k == 0) {
    const size_t total = static_cast<size_t>(desc->m) * desc->n;
    const int threads = 256;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
    if (desc->out_fp32) {
      fp16_gemm_k0_kernel<true><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n,
          desc->beta);
    } else {
      fp16_gemm_k0_kernel<false><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n,
          desc->beta);
    }
    return check_kernel_launch("fp16_gemm_k0_kernel");
  }

  if (desc->row_invariant) {
    return launch_row_invariant_groups(desc, cu_stream);
  }

  {
    bool decode_handled = false;
    OnecatStatus dec_st =
        try_launch_fp16_decode(sess, desc, cu_stream, &decode_handled);
    if (decode_handled) {
      return dec_st;
    }
  }

  // General / Prefill path: cuBLAS TensorCore GEMM.
  // Row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
  // <=> Col-major C^T[N, M] = alpha * (B^T[K, N])^T @ A^T[K, M] + beta * C^T[N,
  // M]
  // => transa = OP_T (B_cm[K,N], lda=K), transb = OP_N (A_cm[K,M], ldb=K),
  //    m_bl = N, n_bl = M, k_bl = K, ldc = N.
  cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
  OnecatStatus st = check_cublas(cublasSetStream(cublas, cu_stream),
                                 "onecat_gemm_fp16 cublasSetStream");
  if (st != ONECAT_OK) {
    return st;
  }

  const bool use_fp32_accum = desc->out_fp32 || desc->accumulate_fp32;

  if (use_fp32_accum) {
    st = onecat::sm70::fp16_detail::gemm_fp16_tn_fp32acc(
        sess, cublas, onecat::sm70::resolve_device(sess, stream), desc->m,
        desc->n, desc->k, desc->alpha, desc->beta, desc->a, desc->b, desc->c,
        desc->n, desc->out_fp32, true, "onecat_gemm_fp16", cu_stream);
  } else {
    const __half alpha_h = __float2half(desc->alpha);
    const __half beta_h = __float2half(desc->beta);
    cublasStatus_t cb_st =
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                     desc->k, &alpha_h, desc->b, CUDA_R_16F, desc->k, desc->a,
                     CUDA_R_16F, desc->k, &beta_h, desc->c, CUDA_R_16F, desc->n,
                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m,
                           desc->k, &alpha_h, desc->b, CUDA_R_16F, desc->k,
                           desc->a, CUDA_R_16F, desc->k, &beta_h, desc->c,
                           CUDA_R_16F, desc->n, CUBLAS_COMPUTE_16F,
                           CUBLAS_GEMM_DEFAULT);
    }
    st = check_cublas(cb_st, "onecat_gemm_fp16 cublasGemmEx(FP16)");
  }
  if (st != ONECAT_OK) {
    return st;
  }

  if (desc->bias != nullptr) {
    if (!desc->out_fp32 && (desc->n & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(desc->c) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(desc->bias) & 15u) == 0u) {
      const int n8 = desc->n >> 3;
      const int threads = 256;
      const unsigned int gx =
          static_cast<unsigned int>(std::min(ceil_div(n8, threads), 64));
      const unsigned int gy =
          static_cast<unsigned int>(std::min(desc->m, 65535));
      fp16_gemm_add_bias_vec8_kernel<<<dim3(gx, gy, 1u), threads, 0,
                                       cu_stream>>>(
          static_cast<half*>(desc->c), static_cast<const half*>(desc->bias),
          desc->m, n8);
      return check_kernel_launch("fp16_gemm_add_bias_vec8_kernel");
    }
    const size_t total = static_cast<size_t>(desc->m) * desc->n;
    const int threads = 256;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
    if (desc->out_fp32) {
      fp16_gemm_add_bias_kernel<true><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n);
    } else {
      fp16_gemm_add_bias_kernel<false><<<blocks, threads, 0, cu_stream>>>(
          desc->c, static_cast<const half*>(desc->bias), desc->m, desc->n);
    }
    return check_kernel_launch("fp16_gemm_add_bias_kernel");
  }

  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_gemm_fp16_load_code(OnecatSession sess,
                                                   OnecatStream stream) {
  if (sess == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_load_code: no session");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  ONECAT_CUDA_CHECK(dev_guard.err);
  // With FP32 sums and an FP16 output the first three load everything that a
  // grid of 3,780 shapes from 9 x 8 x 64 to 4,096 x 13,312 x 10,240 needs of
  // cuBLAS 12.8, the others up to the ninth are for versions that choose
  // differently. An FP32 output takes code of its own on Turing (the tenth).
  // FP16 sums take code of their own on Volta and Turing (the last one, with 17
  // rows: no backend serves that shape with a kernel of its own).
  struct Dims {
    int32_t m, n, k;
    bool out_fp32 = false, fp32_sums = true;
  };
  constexpr Dims kShapes[] = {
      {4096, 2048, 2048}, {4096, 256, 4096}, {9, 256, 4096},
      {9, 2048, 2048},    {17, 160, 1024},   {40, 320, 2560},
      {100, 2048, 1024},  {300, 1024, 128},  {1025, 2048, 2560},
      {4096, 256, 2048, true},
      {17, 256, 4096, false, false}};
  constexpr size_t kIn = 4096u * 4096u * sizeof(half),
                   kOut = 4096u * 2048u * sizeof(half);
  void* room = nullptr;
  ONECAT_CUDA_CHECK(cudaMalloc(&room, kIn + kOut));
  OnecatStatus st = onecat::detail::check_cuda(
      cudaMemsetAsync(room, 0, kIn, onecat::detail::unwrap_stream(stream)),
      "onecat_gemm_fp16_load_code");
  for (const Dims& d : kShapes) {
    if (st != ONECAT_OK) break;
    OnecatGemmFp16Desc desc{};
    desc.a = room;
    desc.b = room;
    desc.c = static_cast<char*>(room) + kIn;
    desc.m = d.m;
    desc.n = d.n;
    desc.k = d.k;
    desc.alpha = 1.0f;
    desc.accumulate_fp32 = d.fp32_sums;
    desc.out_fp32 = d.out_fp32;
    st = onecat_gemm_fp16(sess, &desc, stream);
  }
  const OnecatStatus done = onecat_stream_sync(stream);
  (void)cudaFree(room);
  return st != ONECAT_OK ? st : done;
}

extern "C" OnecatStatus onecat_fp16_absmax(const void* data, int64_t numel,
                                           float* dev_out_max,
                                           OnecatStream stream) {
  if (data == nullptr || dev_out_max == nullptr || numel < 0) {
    onecat::detail::set_last_error("onecat_fp16_absmax: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_fp16_absmax");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  cudaError_t err = cudaMemsetAsync(dev_out_max, 0, sizeof(float), cu_stream);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "onecat_fp16_absmax memset");
  }
  if (numel == 0) {
    return ONECAT_OK;
  }
  const int threads = 256;
  const int64_t work = (numel + 7) >> 3;
  const int blocks = static_cast<int>(
      std::min<int64_t>(ceil_div<int64_t>(work, threads), 1024));
  fp16_absmax_kernel<<<blocks, threads, 0, cu_stream>>>(
      static_cast<const half*>(data), numel, dev_out_max);
  return check_kernel_launch("fp16_absmax_kernel");
}

extern "C" OnecatStatus onecat_quantize_fp16_to_nvfp4_raw(
    const OnecatQuantizeNvfp4Desc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->src_fp16 == nullptr ||
      desc->out_codes == nullptr || desc->out_scales == nullptr ||
      desc->num_rows < 0 || desc->k <= 0 || (desc->k & 15) != 0) {
    onecat::detail::set_last_error(
        "onecat_quantize_fp16_to_nvfp4_raw: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_quantize_fp16_to_nvfp4_raw");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const size_t total =
      static_cast<size_t>(desc->num_rows) * static_cast<size_t>(desc->k >> 4);
  const int threads = 256;
  const int blocks = static_cast<int>(
      std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
  quantize_fp16_to_nvfp4_raw_kernel<<<blocks, threads, 0, cu_stream>>>(
      static_cast<const half*>(desc->src_fp16), desc->row_indices,
      static_cast<uint8_t*>(desc->out_codes),
      static_cast<uint8_t*>(desc->out_scales), desc->num_rows, desc->k,
      desc->global_scale);
  return check_kernel_launch("quantize_fp16_to_nvfp4_raw_kernel");
}

extern "C" OnecatStatus onecat_gather_rows_fp16(
    const void* src, const int32_t* indices, void* dst, int32_t num_seqs,
    int32_t stride_rows, int32_t hidden_size, OnecatStream stream) {
  if (src == nullptr || indices == nullptr || dst == nullptr || num_seqs < 0 ||
      stride_rows <= 0 || hidden_size <= 0 || (hidden_size & 7) != 0) {
    onecat::detail::set_last_error(
        "onecat_gather_rows_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_seqs == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gather_rows_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  gather_rows_fp16_kernel<<<num_seqs, 256, 0, cu_stream>>>(
      static_cast<const half*>(src), indices, static_cast<half*>(dst), num_seqs,
      stride_rows, hidden_size);
  return check_kernel_launch("gather_rows_fp16_kernel");
}

extern "C" OnecatStatus onecat_remap_ids_i32(int32_t* ids,
                                             const int32_t* vocab_map,
                                             int32_t count,
                                             OnecatStream stream) {
  if (ids == nullptr || vocab_map == nullptr || count < 0) {
    onecat::detail::set_last_error("onecat_remap_ids_i32: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_remap_ids_i32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int threads = 64;
  const int blocks = ceil_div(count, threads);
  remap_ids_i32_kernel<<<blocks, threads, 0, cu_stream>>>(ids, vocab_map,
                                                          count);
  return check_kernel_launch("remap_ids_i32_kernel");
}

namespace {

__global__ __launch_bounds__(1024, 1) void local_argmax_remap_fp16_kernel(
    const half* __restrict__ logits, const int32_t* __restrict__ vocab_map,
    uint2* __restrict__ out_packed, int32_t vocab_local) {
  __shared__ float s_wv[32];
  __shared__ int32_t s_wi[32];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const half* row_ptr = logits + static_cast<size_t>(row) * vocab_local;

  float bv = kNegInfF32;
  int32_t bi = 0;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  const int32_t v8 = aligned16 ? (vocab_local >> 3) : 0;
  if (v8 > 0) {
    const uint4* u4_ptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int32_t i = tid; i < v8; i += 1024) {
      const uint4 raw = __ldg(u4_ptr + i);
      const int32_t base = i << 3;
      const float2 f0 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      const float2 f2 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.z));
      const float2 f3 =
          __half22float2(*reinterpret_cast<const half2*>(&raw.w));
      if (f0.x > bv) {
        bv = f0.x;
        bi = base + 0;
      }
      if (f0.y > bv) {
        bv = f0.y;
        bi = base + 1;
      }
      if (f1.x > bv) {
        bv = f1.x;
        bi = base + 2;
      }
      if (f1.y > bv) {
        bv = f1.y;
        bi = base + 3;
      }
      if (f2.x > bv) {
        bv = f2.x;
        bi = base + 4;
      }
      if (f2.y > bv) {
        bv = f2.y;
        bi = base + 5;
      }
      if (f3.x > bv) {
        bv = f3.x;
        bi = base + 6;
      }
      if (f3.y > bv) {
        bv = f3.y;
        bi = base + 7;
      }
    }
  }
  const int32_t tail = v8 << 3;
  for (int32_t i = tail + tid; i < vocab_local; i += 1024) {
    const float v = __half2float(__ldg(row_ptr + i));
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }

  bounded_warp_argmax(bv, bi);
  if (lane == 0) {
    s_wv[warp] = bv;
    s_wi[warp] = bi;
  }
  __syncthreads();

  if (warp == 0) {
    float fv = s_wv[lane];
    int32_t fi = s_wi[lane];
    bounded_warp_argmax(fv, fi);
    if (lane == 0) {
      const int32_t gid = (vocab_map != nullptr) ? __ldg(vocab_map + fi) : fi;
      out_packed[row] =
          make_uint2(__float_as_uint(fv), static_cast<uint32_t>(gid));
    }
  }
}

__global__ __launch_bounds__(64, 4) void reduce_packed_argmax_kernel(
    const uint2* __restrict__ gather_packed, int32_t* __restrict__ out_ids,
    int32_t tp_size, int32_t num_rows) {
  const int32_t row =
      static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows) {
    return;
  }
  float bv = kNegInfF32;
  int32_t bi = 0;
  for (int32_t r = 0; r < tp_size; ++r) {
    const uint2 p = __ldg(gather_packed + r * num_rows + row);
    const float v = __uint_as_float(p.x);
    const int32_t id = static_cast<int32_t>(p.y);
    if (v > bv || (v == bv && id < bi)) {
      bv = v;
      bi = id;
    }
  }
  out_ids[row] = bi;
}

// Coalesced single-kernel MTP round metadata scatter + Step C hidden/draft0
// seed (replaces 16 serial H2D/D2D cudaMemcpyAsync calls with 1 H2D + 1 3-us
// launch).
__global__ __launch_bounds__(256, 2) void mtp_prep_round_kernel(
    const int32_t* __restrict__ meta, int32_t* __restrict__ d_token_ids,
    int32_t* __restrict__ d_positions, int32_t* __restrict__ d_slot_mapping,
    int32_t* __restrict__ d_seq_lens, int32_t* __restrict__ d_query_start_loc,
    int32_t* __restrict__ d_state_slots,
    int32_t* __restrict__ mtp_d_out_state_slots,
    int32_t* __restrict__ mtp_d_token_ids,
    int32_t* __restrict__ mtp_d_positions,
    int32_t* __restrict__ mtp_d_slot_mapping,
    int32_t* __restrict__ mtp_d_seq_lens,
    int32_t* __restrict__ mtp_d_query_start_loc,
    int32_t* __restrict__ mtp_d_draft_out,
    const half* __restrict__ mtp_d_seq_hidden,
    const int32_t* __restrict__ mtp_d_seq_draft0,
    half* __restrict__ mtp_d_in_hidden, int32_t actual_b, int32_t eff_b,
    int32_t k, int32_t hidden_size) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k1 = k + 1;
  const int32_t verify_toks = eff_b * k1;
  const int32_t off_v_tok = 0;
  const int32_t off_v_pos = verify_toks;
  const int32_t off_v_slot = 2 * verify_toks;
  const int32_t off_v_out_ss = 3 * verify_toks;
  const int32_t off_v_seq = 4 * verify_toks;
  const int32_t off_v_qs = off_v_seq + eff_b;
  const int32_t off_v_ss = off_v_qs + eff_b + 1;
  const int32_t off_seq_slots = off_v_ss + eff_b;
  const int32_t draft_stride = (k > 1) ? (k - 1) * eff_b : 0;
  const int32_t off_d_pos = off_seq_slots + eff_b;
  const int32_t off_d_slot = off_d_pos + draft_stride;
  const int32_t off_d_seq = off_d_slot + draft_stride;

  for (int32_t i = tid; i < verify_toks; i += 256) {
    d_token_ids[i] = meta[off_v_tok + i];
    d_positions[i] = meta[off_v_pos + i];
    d_slot_mapping[i] = meta[off_v_slot + i];
    mtp_d_out_state_slots[i] = meta[off_v_out_ss + i];
  }
  for (int32_t i = tid; i < eff_b; i += 256) {
    d_seq_lens[i] = meta[off_v_seq + i];
    d_state_slots[i] = meta[off_v_ss + i];
    if (k > 1) {
      mtp_d_positions[i] = meta[off_d_pos + i];
      mtp_d_slot_mapping[i] = meta[off_d_slot + i];
      mtp_d_seq_lens[i] = meta[off_d_seq + i];
    }
  }
  for (int32_t i = tid; i <= eff_b; i += 256) {
    d_query_start_loc[i] = meta[off_v_qs + i];
    mtp_d_query_start_loc[i] = i;
  }
  __syncthreads();

  // Step C: seed d_in_hidden, mtp_d_token_ids, d_token_ids[b*k1+1],
  // mtp_d_draft_out[b*k]
  const int32_t h_vec = hidden_size >> 3;
  for (int32_t b = 0; b < actual_b; ++b) {
    const int32_t slot = meta[off_seq_slots + b];
    if (slot < 0) {
      continue;
    }
    const uint4* src_v = reinterpret_cast<const uint4*>(
        mtp_d_seq_hidden + static_cast<size_t>(slot) * hidden_size);
    uint4* dst_v = reinterpret_cast<uint4*>(
        mtp_d_in_hidden + static_cast<size_t>(b) * hidden_size);
    for (int32_t i = tid; i < h_vec; i += 256) {
      dst_v[i] = __ldg(src_v + i);
    }
  }
  for (int32_t i = tid; i < eff_b; i += static_cast<int32_t>(blockDim.x)) {
    if (i < actual_b) {
      const int32_t slot = meta[off_seq_slots + i];
      if (slot >= 0) {
        const int32_t tok0 = mtp_d_seq_draft0[slot];
        mtp_d_token_ids[i] = tok0;
        d_token_ids[i * k1 + 1] = tok0;
        mtp_d_draft_out[i * k] = tok0;
      } else {
        mtp_d_token_ids[i] = 0;
      }
    } else {
      mtp_d_token_ids[i] = 0;
    }
  }
}

// Single-kernel draft step transition (replaces 6 serial H2D/D2D memcpys per
// step).
__global__ __launch_bounds__(128, 4) void mtp_advance_draft_kernel(
    const int32_t* __restrict__ meta,
    const int32_t* __restrict__ mtp_d_draft_next_tok,
    int32_t* __restrict__ mtp_d_token_ids, int32_t* __restrict__ d_token_ids,
    int32_t* __restrict__ mtp_d_draft_out,
    int32_t* __restrict__ mtp_d_positions,
    int32_t* __restrict__ mtp_d_slot_mapping,
    int32_t* __restrict__ mtp_d_seq_lens, int32_t actual_b, int32_t eff_b,
    int32_t k, int32_t step_s) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k1 = k + 1;
  const int32_t verify_toks = eff_b * k1;
  const int32_t off_seq_slots = 4 * verify_toks + 3 * eff_b + 1;
  for (int32_t i = tid; i < actual_b; i += static_cast<int32_t>(blockDim.x)) {
    if (meta[off_seq_slots + i] >= 0) {
      const int32_t tok = mtp_d_draft_next_tok[i];
      if (step_s + 1 < k) {
        mtp_d_token_ids[i] = tok;
      }
      d_token_ids[i * k1 + 1 + step_s] = tok;
      mtp_d_draft_out[i * k + step_s] = tok;
    }
  }
  if (step_s + 1 < k) {
    const int32_t off_d_pos = off_seq_slots + eff_b;
    const int32_t draft_stride = (k - 1) * eff_b;
    for (int32_t i = tid; i < eff_b; i += static_cast<int32_t>(blockDim.x)) {
      const int32_t step_off = step_s * eff_b + i;  // step_s=1 -> idx 1 (s=2)
      mtp_d_positions[i] = meta[off_d_pos + step_off];
      mtp_d_slot_mapping[i] = meta[off_d_pos + draft_stride + step_off];
      mtp_d_seq_lens[i] = meta[off_d_pos + 2 * draft_stride + step_off];
    }
  }
}

__global__ __launch_bounds__(128, 4) void mtp_prep_sync_kernel(
    const int32_t* __restrict__ sync_meta,
    int32_t* __restrict__ mtp_d_token_ids,
    int32_t* __restrict__ mtp_d_accept_indices, int32_t total_toks,
    int32_t eff_b) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t i = tid; i < total_toks; i += 128) {
    mtp_d_token_ids[i] = sync_meta[i];
  }
  for (int32_t i = tid; i < eff_b; i += 128) {
    mtp_d_accept_indices[i] = sync_meta[total_toks + i];
  }
}

__global__ __launch_bounds__(256, 2) void mtp_commit_sync_kernel(
    const int32_t* __restrict__ sync_meta,
    const half* __restrict__ d_last_hidden,
    const int32_t* __restrict__ mtp_d_draft_next_tok,
    half* __restrict__ mtp_d_seq_hidden, int32_t* __restrict__ mtp_d_seq_draft0,
    int32_t slots_offset, int32_t actual_b, int32_t hidden_size) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= actual_b) {
    return;
  }
  const int32_t slot = sync_meta[slots_offset + b];
  if (slot < 0) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h_vec = hidden_size >> 3;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      d_last_hidden + static_cast<size_t>(b) * hidden_size);
  uint4* dst_v = reinterpret_cast<uint4*>(
      mtp_d_seq_hidden + static_cast<size_t>(slot) * hidden_size);
  for (int32_t i = tid; i < h_vec; i += 256) {
    dst_v[i] = __ldg(src_v + i);
  }
  if (tid == 0) {
    mtp_d_seq_draft0[slot] = mtp_d_draft_next_tok[b];
  }
}

}  // namespace

extern "C" OnecatStatus onecat_local_argmax_remap_fp16(
    const void* logits, const int32_t* vocab_map, void* out_packed,
    int32_t num_rows, int32_t vocab_local, OnecatStream stream) {
  if (logits == nullptr || out_packed == nullptr || num_rows < 0 ||
      vocab_local <= 0) {
    onecat::detail::set_last_error(
        "onecat_local_argmax_remap_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_local_argmax_remap_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  local_argmax_remap_fp16_kernel<<<num_rows, 1024, 0, cu_stream>>>(
      static_cast<const half*>(logits), vocab_map,
      static_cast<uint2*>(out_packed), vocab_local);
  return check_kernel_launch("local_argmax_remap_fp16_kernel");
}

extern "C" OnecatStatus onecat_reduce_packed_argmax(const void* gather_packed,
                                                    int32_t* out_ids,
                                                    int32_t tp_size,
                                                    int32_t num_rows,
                                                    OnecatStream stream) {
  if (gather_packed == nullptr || out_ids == nullptr || tp_size <= 0 ||
      num_rows < 0) {
    onecat::detail::set_last_error(
        "onecat_reduce_packed_argmax: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_reduce_packed_argmax");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int blocks = ceil_div(num_rows, 64);
  reduce_packed_argmax_kernel<<<blocks, 64, 0, cu_stream>>>(
      static_cast<const uint2*>(gather_packed), out_ids, tp_size, num_rows);
  return check_kernel_launch("reduce_packed_argmax_kernel");
}

extern "C" OnecatStatus onecat_mtp_prep_round(
    const OnecatMtpPrepRoundDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->meta == nullptr || desc->actual_b < 0 ||
      desc->eff_b <= 0 || desc->actual_b > desc->eff_b || desc->k <= 0 ||
      (desc->hidden_size & 7) != 0) {
    onecat::detail::set_last_error("onecat_mtp_prep_round: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mtp_prep_round");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_prep_round_kernel<<<1, 256, 0, cu_stream>>>(
      desc->meta, desc->d_token_ids, desc->d_positions, desc->d_slot_mapping,
      desc->d_seq_lens, desc->d_query_start_loc, desc->d_state_slots,
      desc->mtp_d_out_state_slots, desc->mtp_d_token_ids, desc->mtp_d_positions,
      desc->mtp_d_slot_mapping, desc->mtp_d_seq_lens,
      desc->mtp_d_query_start_loc, desc->mtp_d_draft_out,
      static_cast<const half*>(desc->mtp_d_seq_hidden), desc->mtp_d_seq_draft0,
      static_cast<half*>(desc->mtp_d_in_hidden), desc->actual_b, desc->eff_b,
      desc->k, desc->hidden_size);
  return check_kernel_launch("mtp_prep_round_kernel");
}

extern "C" OnecatStatus onecat_mtp_advance_draft(
    const OnecatMtpAdvanceDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->meta == nullptr ||
      desc->mtp_d_draft_next_tok == nullptr || desc->actual_b < 0 ||
      desc->eff_b <= 0 || desc->actual_b > desc->eff_b || desc->k <= 0 ||
      desc->step_s < 0 || desc->step_s >= desc->k) {
    onecat::detail::set_last_error(
        "onecat_mtp_advance_draft: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_mtp_advance_draft");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_advance_draft_kernel<<<1, 128, 0, cu_stream>>>(
      desc->meta, desc->mtp_d_draft_next_tok, desc->mtp_d_token_ids,
      desc->d_token_ids, desc->mtp_d_draft_out, desc->mtp_d_positions,
      desc->mtp_d_slot_mapping, desc->mtp_d_seq_lens, desc->actual_b,
      desc->eff_b, desc->k, desc->step_s);
  return check_kernel_launch("mtp_advance_draft_kernel");
}

extern "C" OnecatStatus onecat_mtp_prep_sync(const int32_t* sync_meta,
                                             int32_t* mtp_d_token_ids,
                                             int32_t* mtp_d_accept_indices,
                                             int32_t total_toks, int32_t eff_b,
                                             OnecatStream stream) {
  if (sync_meta == nullptr || mtp_d_token_ids == nullptr ||
      mtp_d_accept_indices == nullptr || total_toks < 0 || eff_b < 0) {
    onecat::detail::set_last_error("onecat_mtp_prep_sync: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mtp_prep_sync");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_prep_sync_kernel<<<1, 128, 0, cu_stream>>>(
      sync_meta, mtp_d_token_ids, mtp_d_accept_indices, total_toks, eff_b);
  return check_kernel_launch("mtp_prep_sync_kernel");
}

extern "C" OnecatStatus onecat_mtp_commit_sync(
    const OnecatMtpCommitSyncDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->sync_meta == nullptr ||
      desc->d_last_hidden == nullptr || desc->mtp_d_draft_next_tok == nullptr ||
      desc->mtp_d_seq_hidden == nullptr || desc->mtp_d_seq_draft0 == nullptr ||
      desc->actual_b < 0 || (desc->hidden_size & 7) != 0) {
    onecat::detail::set_last_error("onecat_mtp_commit_sync: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->actual_b == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mtp_commit_sync");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  mtp_commit_sync_kernel<<<desc->actual_b, 256, 0, cu_stream>>>(
      desc->sync_meta, static_cast<const half*>(desc->d_last_hidden),
      desc->mtp_d_draft_next_tok, static_cast<half*>(desc->mtp_d_seq_hidden),
      desc->mtp_d_seq_draft0, desc->slots_offset, desc->actual_b,
      desc->hidden_size);
  return check_kernel_launch("mtp_commit_sync_kernel");
}

// ============================================================================
// Page-Locked (Pinned) Host Helpers for Zero-Bubble Async MTP Metadata H2D/D2H
// ============================================================================

extern "C" OnecatStatus onecat_pinned_alloc(void** out_ptr, size_t bytes) {
  if (out_ptr == nullptr) {
    onecat::detail::set_last_error("onecat_pinned_alloc: null out_ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (bytes == 0) {
    return ONECAT_OK;
  }
  return onecat::detail::check_cuda_pinned_alloc(
      cudaHostAlloc(out_ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped),
      "onecat_pinned_alloc", bytes);
}

extern "C" OnecatStatus onecat_gemm_fp16_strided_batched(
    OnecatSession sess, const OnecatGemmFp16StridedBatchedDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_strided_batched: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0 || desc->batch_count == 0) {
    return ONECAT_OK;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k <= 0 || desc->batch_count < 0 ||
      desc->a == nullptr || desc->b == nullptr || desc->c == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_strided_batched: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_strided_batched");
  }
  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  if (handle == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_strided_batched: null session cuBLAS handle");
    return ONECAT_ERR_INVALID_ARG;
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  bool bmm_handled = false;
  OnecatStatus st = try_launch_fp16_strided_batched_decode(desc, cu_stream, &bmm_handled);
  if (st != ONECAT_OK || bmm_handled) return st;
  st = check_cublas(cublasSetStream(handle, cu_stream),
                    "cublasSetStream(strided_batched)");
  if (st != ONECAT_OK) return st;

  const int32_t lda = (desc->lda > 0) ? desc->lda : desc->k;
  const int32_t ldb = (desc->ldb > 0) ? desc->ldb : desc->k;
  const int32_t ldc = (desc->ldc > 0) ? desc->ldc : desc->n;
  const float alpha = desc->alpha;
  const float beta = desc->beta;
  // Row-major C[m, n] = A[m, k] @ B[n, k]^T <=> Col-major C^T[n, m] = B^T^T[n, k] @ A^T[k, m]
  // i.e. cublas(OP_T, OP_N, m=N, n=M, k=K, B_rm, ldb, strideB, A_rm, lda, strideA, C_rm, ldc, strideC).
  cublasStatus_t cb = cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m, desc->k, &alpha,
      desc->b, CUDA_R_16F, ldb, desc->stride_b, desc->a, CUDA_R_16F, lda,
      desc->stride_a, &beta, desc->c, CUDA_R_16F, ldc, desc->stride_c,
      desc->batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cb == CUBLAS_STATUS_NOT_SUPPORTED) {
    cb = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, desc->n, desc->m, desc->k, &alpha,
        desc->b, CUDA_R_16F, ldb, desc->stride_b, desc->a, CUDA_R_16F, lda,
        desc->stride_a, &beta, desc->c, CUDA_R_16F, ldc, desc->stride_c,
        desc->batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  }
  return check_cublas(cb, "cublasGemmStridedBatchedEx(fp16)");
}

extern "C" OnecatStatus onecat_pinned_free(void* ptr) {
  if (ptr == nullptr) {
    return ONECAT_OK;
  }
  bool prefaulted = false;
  const cudaError_t err = onecat::detail::release_prefaulted(ptr, &prefaulted);
  return onecat::detail::check_cuda(prefaulted ? err : cudaFreeHost(ptr),
                                    "onecat_pinned_free");
}

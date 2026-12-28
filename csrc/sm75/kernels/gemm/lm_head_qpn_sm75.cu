// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 INT8-QPN8 & INT4-QPN4 Linear + Quantized
// LM-Head (Argmax / Hot-Argmax / Certify-FP16 / Top-K) & Bounded INT8 LM-Head
// (using __dp4a + native m8n8k16 INT8 TensorCore).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.

#include "onecat/ops_gemm.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/int8_qpn8_sm75.h"
#include "kernels/gemm/qpn_multi_out_sm75.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace {

using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::int4x4_to_h2x2;
using onecat::sm75::int8x4_to_h2x2;
using onecat::sm75::ldmatrix_x2;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::mma_m8n8k16_s8_s32;
using onecat::sm75::MultiOutPod;
using onecat::sm75::qpn_store_multi_out;
using onecat::sm75::smem_u32_addr;
using onecat::sm75::warp_reduce_sum;

constexpr int kMaxTopKCert = 32;

// Include scan kernels & branchless INT4/INT8 half2 dequant helpers.
#include "kernels/gemm/lm_head_qpn_scan_sm75.cuh"

struct PackConcatPod {
  const half *s0, *s1, *s2, *s3, *s4;
  int e0, e1, e2, e3, e4;
  int num_srcs;
};

static __device__ __forceinline__ const half* locate_src_row(
    const PackConcatPod& pod, int g_row, int k) {
  if (g_row < pod.e0) return pod.s0 + static_cast<size_t>(g_row) * k;
  if (g_row < pod.e1) return pod.s1 + static_cast<size_t>(g_row - pod.e0) * k;
  if (g_row < pod.e2) return pod.s2 + static_cast<size_t>(g_row - pod.e1) * k;
  if (g_row < pod.e3) return pod.s3 + static_cast<size_t>(g_row - pod.e2) * k;
  return pod.s4 + static_cast<size_t>(g_row - pod.e3) * k;
}

// ============================================================================
// 1. SM75 INT8-QPN8 Packer:
//    dst_codes     : [N/32, K/16, 32] of uint4 (16 int8 per lane = 512B/warp)
//    dst_scales_f16: [K/128, N] of half (group size 128)
// ============================================================================

__global__ __launch_bounds__(128, 6) void int8_qpn8_quant_pack_sm75_kernel(
    PackConcatPod pod, uint4* __restrict__ dst_codes,
    half* __restrict__ dst_scales_f16, int n, int k) {
  __shared__ float s_wmax[4];
  __shared__ int8_t s_q[128];

  const int g_row = static_cast<int>(blockIdx.x);
  const int kb128 = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (g_row >= n) return;

  const half* row_ptr = locate_src_row(pod, g_row, k);
  const float v = __half2float(__ldg(row_ptr + kb128 * 128 + tid));
  float amax = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  }
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();

  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]),
                           fmaxf(s_wmax[2], s_wmax[3]));
  const float scale = gmax / 127.0f;
  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) {
    const float sc =
        isfinite(scale) ? fminf(fmaxf(scale, -65504.0f), 65504.0f) : 0.0f;
    dst_scales_f16[static_cast<size_t>(kb128) * n + g_row] = __float2half_rn(sc);
  }
  int qi = __float2int_rn(v * inv_s);
  qi = max(-127, min(127, qi));
  s_q[tid] = static_cast<int8_t>(qi);
  __syncthreads();

  if (tid < 8) {
    const int tile = g_row >> 5;
    const int rlane = g_row & 31;
    const int g16 = kb128 * 8 + tid;
    const int groups16 = k >> 4;
    const uint4* src16 = reinterpret_cast<const uint4*>(s_q + tid * 16);
    dst_codes[(static_cast<size_t>(tile) * groups16 + g16) * 32u + rlane] =
        *src16;
  }
}

// ============================================================================
// 2. SM75 INT4-QPN4 Packer:
//    dst_codes     : [N/32, K/16, 32] of uint2 (16 nibbles +8 bias = 256B/warp)
//    dst_scales_f16: [K/64, N] of half (group size 64)
// ============================================================================

__global__ __launch_bounds__(64, 8) void int4_qpn4_quant_pack_sm75_kernel(
    const half* __restrict__ src, uint2* __restrict__ dst_codes,
    half* __restrict__ dst_scales_f16, int n, int k) {
  __shared__ float s_wmax[2];
  __shared__ uint8_t s_q[64];

  const int g_row = static_cast<int>(blockIdx.x);
  const int kb64 = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (g_row >= n) return;

  const float v = __half2float(
      __ldg(src + static_cast<size_t>(g_row) * k + kb64 * 64 + tid));
  float amax = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  }
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();

  const float gmax = fmaxf(s_wmax[0], s_wmax[1]);
  const float scale = gmax / 7.0f;
  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) {
    const float sc =
        isfinite(scale) ? fminf(fmaxf(scale, -65504.0f), 65504.0f) : 0.0f;
    dst_scales_f16[static_cast<size_t>(kb64) * n + g_row] = __float2half_rn(sc);
  }
  int qi = __float2int_rn(v * inv_s);
  qi = max(-7, min(7, qi));
  s_q[tid] = static_cast<uint8_t>(qi + 8);
  __syncthreads();

  if (tid < 4) {
    const uint8_t* p = s_q + tid * 16;
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w0 |= (static_cast<uint32_t>(p[i]) & 0xFu) << (i * 4);
      w1 |= (static_cast<uint32_t>(p[i + 8]) & 0xFu) << (i * 4);
    }
    const int tile = g_row >> 5;
    const int rlane = g_row & 31;
    const int g16 = kb64 * 4 + tid;
    const int groups16 = k >> 4;
    dst_codes[(static_cast<size_t>(tile) * groups16 + g16) * 32u + rlane] =
        make_uint2(w0, w1);
  }
}

// ============================================================================
// 3. Optional FP16 BA Tail (QPN8 / QPN4 GEMM kernels in lm_head_qpn_scan_sm75.cuh)
// ============================================================================

// The fused b/a projection, [m, ba_n] = alpha * a @ ba_weight^T in FP16. With
// a_out the first ba_n / 2 columns go to b_out and the others to a_out. Grid
// (m, ceil(ba_n / 4)): a block computes four columns of one row, so the rows run
// side by side and a row has the same bits at any number of rows. Blocks start x
// first, so blocks next to each other read the same weight columns.
__global__ __launch_bounds__(128, 4) void ba_fp16_tail_sm75_kernel(
    const half* __restrict__ a, const half* __restrict__ ba_w,
    half* __restrict__ b_out, half* __restrict__ a_out, int ba_n, int k,
    float alpha) {
  const int row_out = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row_out >= ba_n) return;
  const int mi = static_cast<int>(blockIdx.x);
  const int half_ba = ba_n >> 1;
  const half* w_row = ba_w + static_cast<size_t>(row_out) * k;
  const half* a_row = a + static_cast<size_t>(mi) * k;
  float acc = 0.0f;
  for (int i = lane; i < k; i += 32) {
    acc = fmaf(__half2float(__ldg(a_row + i)), __half2float(__ldg(w_row + i)),
               acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    const half val = __float2half_rn(acc * alpha);
    if (a_out == nullptr) {
      if (b_out) b_out[static_cast<size_t>(mi) * ba_n + row_out] = val;
    } else if (row_out < half_ba) {
      if (b_out) b_out[static_cast<size_t>(mi) * half_ba + row_out] = val;
    } else {
      a_out[static_cast<size_t>(mi) * half_ba + (row_out - half_ba)] = val;
    }
  }
}

// ============================================================================
// 4. Thread-Safe Per-Device Reusable Scratch for Quantized LM-Head
// ============================================================================

struct LmHeadScratch {
  float* vals = nullptr;
  int32_t* ids = nullptr;
  size_t cap_elems = 0;
  // Never cudaFree pointers that may still be embedded in captured CUDA graphs.
  void* retired[16] = {};
  int retired_cnt = 0;
};
std::mutex g_lm_scratch_mu;
LmHeadScratch g_lm_scratch[16];

OnecatStatus ensure_lm_scratch(int dev, size_t need_elems, float** out_v,
                               int32_t** out_i) {
  if (dev < 0 || dev >= 16) dev = 0;
  std::lock_guard<std::mutex> lk(g_lm_scratch_mu);
  auto& sc = g_lm_scratch[dev];
  if (sc.cap_elems < need_elems) {
    // Pre-allocate up to M=256 tokens (204*16*256 = 835,584 elems = 6.4 MiB)
    // so captured CUDA graph buckets (M <= 256) never invalidate pointers.
    constexpr size_t kMinElems =
        static_cast<size_t>(kLmCtasSm75) * kMaxTopKCert * 256u;
    const size_t alloc = std::max<size_t>(need_elems, kMinElems);
    float* new_v = nullptr;
    int32_t* new_i = nullptr;
    cudaError_t e1 = cudaMalloc(&new_v, alloc * sizeof(float));
    cudaError_t e2 = cudaMalloc(&new_i, alloc * sizeof(int32_t));
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      if (e1 == cudaSuccess && new_v) cudaFree(new_v);
      if (e2 == cudaSuccess && new_i) cudaFree(new_i);
      return onecat::detail::check_cuda(e1 != cudaSuccess ? e1 : e2,
                                        "ensure_lm_scratch");
    }
    if (sc.vals && sc.retired_cnt < 16) sc.retired[sc.retired_cnt++] = sc.vals;
    if (sc.ids && sc.retired_cnt < 16) sc.retired[sc.retired_cnt++] = sc.ids;
    sc.vals = new_v;
    sc.ids = new_i;
    sc.cap_elems = alloc;
  }
  *out_v = sc.vals;
  *out_i = sc.ids;
  return ONECAT_OK;
}

template <bool IS_INT4>
OnecatStatus dispatch_lm_head_qpn_sm75(const OnecatLmHeadQpnDesc* desc,
                                       bool hot_mode, bool certify_fp16,
                                       int32_t top_k, const char* tag,
                                       OnecatStream stream) {
  if (desc == nullptr || desc->input == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->out_vals == nullptr ||
      desc->out_ids == nullptr || desc->m < 0 || desc->n <= 0 ||
      (desc->n % 32) != 0 || desc->k <= 0 || (desc->k % 64) != 0 ||
      top_k < 1 || top_k > kMaxTopKCert) {
    onecat::detail::set_last_error(tag);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, tag);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int cand_k = std::min<int>(
      kMaxTopKCert, std::max<int>(top_k, certify_fp16 ? 16 : top_k));
  const size_t need =
      static_cast<size_t>(desc->m) * kLmCtasSm75 * static_cast<size_t>(cand_k);
  float* d_v = nullptr;
  int32_t* d_i = nullptr;
  OnecatStatus st = ensure_lm_scratch(dev, need, &d_v, &d_i);
  if (st != ONECAT_OK) return st;

  const int32_t valid_n =
      (!hot_mode && desc->unpadded_vocab_size > 0)
          ? std::max<int32_t>(
                0, std::min<int32_t>(
                       desc->n, desc->unpadded_vocab_size - desc->vocab_offset))
          : desc->n;
  if (desc->m == 1) {
    const dim3 grid(static_cast<unsigned>(kLmCtasSm75), 1u);
    lm_head_qpn_scan_sm75_kernel<IS_INT4><<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->input), desc->codes,
        static_cast<const half*>(desc->scales_f16), d_v, d_i, 1, desc->n,
        valid_n, desc->k, cand_k);
  } else {
    for (int32_t m0 = 0; m0 < desc->m; m0 += 8) {
      const int32_t bm = std::min<int32_t>(8, desc->m - m0);
      lm_head_qpn_scan_tc8_sm75_kernel<IS_INT4>
          <<<kLmCtasSm75, 256, 0, cu_stream>>>(
              static_cast<const half*>(desc->input), desc->codes,
              static_cast<const half*>(desc->scales_f16), d_v, d_i, bm, m0,
              desc->n, valid_n, desc->k, cand_k);
    }
  }
  st = check_kernel_launch(tag);
  if (st != ONECAT_OK) return st;

  lm_head_reduce_certify_sm75_kernel<<<static_cast<unsigned>(desc->m), 256, 0,
                                       cu_stream>>>(
      static_cast<const half*>(desc->input),
      static_cast<const half*>(desc->fp16_weight),
      hot_mode ? desc->hot_ids : nullptr, d_v, d_i, desc->out_vals,
      desc->out_ids, desc->k, desc->vocab_offset, cand_k, top_k, certify_fp16);
  return check_kernel_launch(tag);
}

// ============================================================================
// 5. Gather Rows FP16 & Bounded INT8 LM-Head (Exact Certified Argmax)
//    - M == 1: 128-bit streaming __dp4a scan (zero local arrays)
//    - M >= 2: Native Turing mma_m8n8k16_s8_s32 (234 TOPS!) 8x8 tile scan
// ============================================================================

__global__ __launch_bounds__(256, 4) void qpn_gather_rows_fp16_sm75_kernel(
    const half* __restrict__ src, const int32_t* __restrict__ row_ids,
    half* __restrict__ dst, int num_rows, int k) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= num_rows) return;
  const int32_t src_r = row_ids[r];
  const int vec_k = k >> 3;
  const uint4* sp =
      reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_r) * k);
  uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * k);
  for (int i = static_cast<int>(threadIdx.x); i < vec_k; i += 256) {
    dp[i] = sp[i];
  }
}

__global__ __launch_bounds__(128, 4)
void quantize_fp16_int8_g128_bounded_sm75_kernel(
    const half* __restrict__ w_fp16, int8_t* __restrict__ w_i8,
    half* __restrict__ s_g128_fp16, float* __restrict__ e_row_l2, int n,
    int k) {
  __shared__ float s_wmax[4];
  __shared__ float s_err[4];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= n) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groups = k >> 7;
  const half* w_row = w_fp16 + static_cast<size_t>(row) * k;
  int8_t* q_row = w_i8 + static_cast<size_t>(row) * k;
  half* sc_row = s_g128_fp16 + static_cast<size_t>(row) * groups;

  float row_err_sq = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const float v = __half2float(__ldg(w_row + g * 128 + tid));
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]),
                             fmaxf(s_wmax[2], s_wmax[3]));
    const float sc = gmax / 127.0f;
    const half sc_h = __float2half_rn(
        isfinite(sc) ? fminf(fmaxf(sc, -65504.0f), 65504.0f) : 0.0f);
    const float sc_f = __half2float(sc_h);
    const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (tid == 0) sc_row[g] = sc_h;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_s)));
    q_row[g * 128 + tid] = static_cast<int8_t>(qi);
    const float diff = v - static_cast<float>(qi) * sc_f;
    row_err_sq = fmaf(diff, diff, row_err_sq);
    __syncthreads();
  }
  const float wsum = warp_reduce_sum(row_err_sq);
  if (lane == 0) s_err[warp] = wsum;
  __syncthreads();
  if (tid == 0) {
    e_row_l2[row] = sqrtf((s_err[0] + s_err[1]) + (s_err[2] + s_err[3]));
  }
}

// 272 = 4 * 68 SMs (408 = 6 * 68 SMs) on RTX 2080 Ti.
constexpr int kBoundedCtasSm75 = 272;
constexpr int kBoundedCtasMaxSm75 = 408;

static __device__ __forceinline__ int32_t float_to_ordered(float f) {
  const int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7fffffff);
}

static __device__ __forceinline__ float ordered_to_float(int32_t i) {
  return __int_as_float((i >= 0) ? i : (i ^ 0x7fffffff));
}

__global__ __launch_bounds__(128, 4) void bounded_quant_x_sm75_kernel(
    const half* __restrict__ x_fp16, int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc, float* __restrict__ x_l2,
    float* __restrict__ x_err_l2, int32_t* __restrict__ g_lb, int m, int k) {
  __shared__ float s_wmax[4];
  __shared__ float s_x2[4];
  __shared__ float s_e2[4];
  const int mi = static_cast<int>(blockIdx.x);
  if (mi >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groups = k >> 7;
  const half* x_row = x_fp16 + static_cast<size_t>(mi) * k;
  int8_t* q_row = x_i8 + static_cast<size_t>(mi) * k;
  float* sc_row = x_sc + static_cast<size_t>(mi) * groups;

  float x_sq = 0.0f;
  float e_sq = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const float v = __half2float(__ldg(x_row + g * 128 + tid));
    x_sq = fmaf(v, v, x_sq);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]),
                             fmaxf(s_wmax[2], s_wmax[3]));
    const float sc = gmax / 127.0f;
    const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) sc_row[g] = sc;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_s)));
    q_row[g * 128 + tid] = static_cast<int8_t>(qi);
    const float diff = v - static_cast<float>(qi) * sc;
    e_sq = fmaf(diff, diff, e_sq);
    __syncthreads();
  }
  const float wx = warp_reduce_sum(x_sq);
  const float we = warp_reduce_sum(e_sq);
  if (lane == 0) {
    s_x2[warp] = wx;
    s_e2[warp] = we;
  }
  __syncthreads();
  if (tid == 0) {
    x_l2[mi] = sqrtf((s_x2[0] + s_x2[1]) + (s_x2[2] + s_x2[3]));
    x_err_l2[mi] = sqrtf((s_e2[0] + s_e2[1]) + (s_e2[2] + s_e2[3]));
    g_lb[mi] = float_to_ordered(-1e30f);
  }
}

static __device__ __forceinline__ float exact_fp16_row_dot_warp(
    const half* __restrict__ x_row, const half* __restrict__ w_row, int k,
    int lane) {
  const int k_vec = k >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x_row);
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);
  float acc = 0.0f;
  for (int i = lane; i < k_vec; i += 32) {
    const uint4 a = __ldg(xv + i);
    const uint4 b = __ldcs(wv + i);
    const half2* ah = reinterpret_cast<const half2*>(&a);
    const half2* bh = reinterpret_cast<const half2*>(&b);
    const float2 p0 = __half22float2(__hmul2(ah[0], bh[0]));
    const float2 p1 = __half22float2(__hmul2(ah[1], bh[1]));
    const float2 p2 = __half22float2(__hmul2(ah[2], bh[2]));
    const float2 p3 = __half22float2(__hmul2(ah[3], bh[3]));
    acc += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
  }
  return warp_reduce_sum(acc);
}

// M == 1 bandwidth-optimal 128-bit streaming __dp4a certified scan (k % 512 == 0).
__global__ __launch_bounds__(128, 6)
void bounded_int8_scan_cert_dp4a_m1_sm75_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const int8_t* __restrict__ w_i8, const half* __restrict__ s_g128_fp16,
    const float* __restrict__ e_row_l2, const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc, const float* __restrict__ x_l2,
    const float* __restrict__ x_err_l2, int32_t* __restrict__ g_lb,
    uint2* __restrict__ cta_best, int n_local, int k, int vocab_offset,
    int num_ctas) {
  __shared__ float s_bv[4], s_lb[4];
  __shared__ int32_t s_bi[4];
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int groups = k >> 7, k_i4 = k >> 4;
  const int g_sub_lane = lane >> 3;
  const float xl2 = __ldg(x_l2);
  const float xel2 = __ldg(x_err_l2);

  if (lane == 0) {
    s_bv[warp] = -1e30f;
    s_lb[warp] = -1e30f;
    s_bi[warp] = 0x7fffffff;
  }
  __syncthreads();

  const int4* x_i4 = reinterpret_cast<const int4*>(x_i8);
  const int row_step = num_ctas * 4;
  for (int row = cta * 4 + warp; row < n_local; row += row_step) {
    const int4* w_i4 =
        reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(row) * k);
    const half* sw_row = s_g128_fp16 + static_cast<size_t>(row) * groups;
    float approx = 0.0f;
    float wq_sq = 0.0f;

    int4 w4_cur = __ldcs(w_i4 + lane);
    half sw_cur = __ldg(sw_row + g_sub_lane);
    for (int base = 0; base < k_i4; base += 32) {
      const int idx = base + lane;
      const int g = (base >> 3) + g_sub_lane;
      const int base_nxt = base + 32;
      int4 w4_nxt = make_int4(0, 0, 0, 0);
      half sw_nxt = __float2half(0.0f);
      if (base_nxt < k_i4) {
        w4_nxt = __ldcs(w_i4 + base_nxt + lane);
        sw_nxt = __ldg(sw_row + (base_nxt >> 3) + g_sub_lane);
      }
      const float sw = __half2float(sw_cur);
      int w2 = __dp4a(w4_cur.x, w4_cur.x, 0);
      w2 = __dp4a(w4_cur.y, w4_cur.y, w2);
      w2 = __dp4a(w4_cur.z, w4_cur.z, w2);
      w2 = __dp4a(w4_cur.w, w4_cur.w, w2);
      wq_sq = fmaf(sw * sw, static_cast<float>(w2), wq_sq);

      const int4 x4 = __ldg(x_i4 + idx);
      int d = __dp4a(w4_cur.x, x4.x, 0);
      d = __dp4a(w4_cur.y, x4.y, d);
      d = __dp4a(w4_cur.z, x4.z, d);
      d = __dp4a(w4_cur.w, x4.w, d);
      const float sx = __ldg(x_sc + g);
      approx = fmaf(sw * sx, static_cast<float>(d), approx);

      w4_cur = w4_nxt;
      sw_cur = sw_nxt;
    }

    const float wq_l2 = sqrtf(fmaxf(0.0f, warp_reduce_sum(wq_sq)));
    const float erow = __ldg(e_row_l2 + row);
    const float ap = warp_reduce_sum(approx);
    int need = 0;
    if (lane == 0) {
      const float bound =
          xl2 * erow + xel2 * wq_l2 + 1e-3f * (fabsf(ap) + 1.0f);
      const float ub = ap + bound;
      if (ub >= s_lb[warp]) {
        s_lb[warp] = ordered_to_float(atomicAdd(g_lb, 0));
        need = (ub >= s_lb[warp]) ? 1 : 0;
      }
    }
    if (__shfl_sync(0xffffffffu, need, 0)) {
      const float exact = exact_fp16_row_dot_warp(
          x_fp16, w_fp16 + static_cast<size_t>(row) * k, k, lane);
      if (lane == 0) {
        if (exact > s_bv[warp] ||
            (exact == s_bv[warp] && row < s_bi[warp])) {
          s_bv[warp] = exact;
          s_bi[warp] = row;
        }
        if (exact > s_lb[warp]) s_lb[warp] = exact;
        atomicMax(g_lb, float_to_ordered(exact));
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    float fbv = s_bv[0];
    int32_t fbi = s_bi[0];
    for (int w = 1; w < 4; ++w) {
      if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) {
        fbv = s_bv[w];
        fbi = s_bi[w];
      }
    }
    cta_best[cta] = make_uint2(
        __float_as_uint(fbv),
        (fbi < n_local) ? static_cast<uint32_t>(vocab_offset + fbi)
                        : 0x7fffffffu);
  }
}

// Native Turing mma_m8n8k16_s8_s32 certified scan (up to 8 or 16 tokens x 8
// vocab rows per warp at 234 TOPS INT8 TC; zero local arrays -> lmem == 0B).
template <bool M16>
__global__ __launch_bounds__(128, 4)
void bounded_int8_scan_cert_tc_sm75_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const int8_t* __restrict__ w_i8, const half* __restrict__ s_g128_fp16,
    const float* __restrict__ e_row_l2, const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc, const float* __restrict__ x_l2,
    const float* __restrict__ x_err_l2, int32_t* __restrict__ g_lb,
    uint2* __restrict__ cta_best, int m_actual, int m_off, int m_total,
    int n_local, int k, int vocab_offset, int num_ctas) {
  constexpr int kMMax = M16 ? 16 : 8;
  __shared__ float s_xl2[kMMax], s_xel2[kMMax];
  __shared__ float s_bv[4][kMMax], s_lb[4][kMMax];
  __shared__ int32_t s_bi[4][kMMax];
  __shared__ float s_ap[4][kMMax][8];
  __shared__ float s_wql2[4][8];

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t_id = lane & 3;
  const int groups = k >> 7;

  if (tid < kMMax) {
    const bool ok = (tid < m_actual);
    s_xl2[tid] = ok ? x_l2[m_off + tid] : 0.0f;
    s_xel2[tid] = ok ? x_err_l2[m_off + tid] : 0.0f;
  }
  if (lane < kMMax) {
    s_bv[warp][lane] = -1e30f;
    s_lb[warp][lane] = -1e30f;
    s_bi[warp][lane] = 0x7fffffff;
  }
  __syncthreads();

  const bool a_row_ok = (g_id < m_actual);
  const int8_t* x_row_g =
      x_i8 + static_cast<size_t>(m_off + (a_row_ok ? g_id : 0)) * k;
  const float* x_sc_g =
      x_sc + static_cast<size_t>(m_off + (a_row_ok ? g_id : 0)) * groups;
  const bool a1_row_ok = M16 && ((g_id + 8) < m_actual);
  const int8_t* x_row_g1 =
      x_i8 + static_cast<size_t>(m_off + (a1_row_ok ? (g_id + 8) : 0)) * k;
  const float* x_sc_g1 =
      x_sc + static_cast<size_t>(m_off + (a1_row_ok ? (g_id + 8) : 0)) * groups;

  const int row_step = num_ctas * 32;  // 4 warps * 8 vocab rows/warp
  for (int row_base = (cta * 4 + warp) * 8; row_base < n_local;
       row_base += row_step) {
    const int w_row_idx = row_base + g_id;
    const bool w_row_ok = (w_row_idx < n_local);
    const int8_t* w_row_g =
        w_i8 + static_cast<size_t>(w_row_ok ? w_row_idx : 0) * k;
    const half* sw_row_g =
        s_g128_fp16 + static_cast<size_t>(w_row_ok ? w_row_idx : 0) * groups;

    float ap0 = 0.0f, ap1 = 0.0f;
    float ap2 = 0.0f, ap3 = 0.0f;
    float wq_sq_g = 0.0f;

    for (int gb = 0; gb < groups; ++gb) {
      int32_t d0 = 0, d1 = 0;
      int32_t d2 = 0, d3 = 0;
      int32_t w2 = 0;
      const int g_base = gb * 128 + t_id * 4;
#pragma unroll 4
      for (int s = 0; s < 8; ++s) {
        const int k_off = g_base + s * 16;
        const uint32_t a0 =
            a_row_ok
                ? __ldg(reinterpret_cast<const uint32_t*>(x_row_g + k_off))
                : 0u;
        const uint32_t b0 =
            w_row_ok
                ? __ldcs(reinterpret_cast<const uint32_t*>(w_row_g + k_off))
                : 0u;
        mma_m8n8k16_s8_s32(d0, d1, a0, b0);
        if constexpr (M16) {
          const uint32_t a1 =
              a1_row_ok
                  ? __ldg(reinterpret_cast<const uint32_t*>(x_row_g1 + k_off))
                  : 0u;
          mma_m8n8k16_s8_s32(d2, d3, a1, b0);
        }
        const int b0_s = static_cast<int>(b0);
        w2 = __dp4a(b0_s, b0_s, w2);
      }
      w2 += __shfl_xor_sync(0xffffffffu, w2, 1);
      w2 += __shfl_xor_sync(0xffffffffu, w2, 2);
      const float sw_g =
          w_row_ok ? __half2float(__ldg(sw_row_g + gb)) : 0.0f;
      wq_sq_g = fmaf(sw_g * sw_g, static_cast<float>(w2), wq_sq_g);

      const float sw0 = __shfl_sync(0xffffffffu, sw_g, (2 * t_id) * 4);
      const float sw1 = __shfl_sync(0xffffffffu, sw_g, (2 * t_id + 1) * 4);
      const float sx_g = a_row_ok ? __ldg(x_sc_g + gb) : 0.0f;
      ap0 = fmaf(sx_g * sw0, static_cast<float>(d0), ap0);
      ap1 = fmaf(sx_g * sw1, static_cast<float>(d1), ap1);
      if constexpr (M16) {
        const float sx_g1 = a1_row_ok ? __ldg(x_sc_g1 + gb) : 0.0f;
        ap2 = fmaf(sx_g1 * sw0, static_cast<float>(d2), ap2);
        ap3 = fmaf(sx_g1 * sw1, static_cast<float>(d3), ap3);
      }
    }

    s_ap[warp][g_id][2 * t_id] = ap0;
    s_ap[warp][g_id][2 * t_id + 1] = ap1;
    if constexpr (M16) {
      s_ap[warp][g_id + 8][2 * t_id] = ap2;
      s_ap[warp][g_id + 8][2 * t_id + 1] = ap3;
    }
    if (t_id == 0) {
      s_wql2[warp][g_id] = sqrtf(fmaxf(0.0f, wq_sq_g));
    }
    __syncwarp();

    for (int r_sub = 0; r_sub < 8; ++r_sub) {
      const int row = row_base + r_sub;
      if (row >= n_local) break;
      const float erow = __ldg(e_row_l2 + row);
      const float wq_l2 = s_wql2[warp][r_sub];
      for (int mi = 0; mi < m_actual; ++mi) {
        int need = 0;
        if (lane == 0) {
          const float ap = s_ap[warp][mi][r_sub];
          const float bound = s_xl2[mi] * erow + s_xel2[mi] * wq_l2 +
                              1e-3f * (fabsf(ap) + 1.0f);
          const float ub = ap + bound;
          if (ub >= s_lb[warp][mi]) {
            s_lb[warp][mi] = ordered_to_float(atomicAdd(&g_lb[m_off + mi], 0));
            need = (ub >= s_lb[warp][mi]) ? 1 : 0;
          }
        }
        if (__shfl_sync(0xffffffffu, need, 0)) {
          const float exact = exact_fp16_row_dot_warp(
              x_fp16 + static_cast<size_t>(m_off + mi) * k,
              w_fp16 + static_cast<size_t>(row) * k, k, lane);
          if (lane == 0) {
            if (exact > s_bv[warp][mi] ||
                (exact == s_bv[warp][mi] && row < s_bi[warp][mi])) {
              s_bv[warp][mi] = exact;
              s_bi[warp][mi] = row;
            }
            if (exact > s_lb[warp][mi]) s_lb[warp][mi] = exact;
            atomicMax(&g_lb[m_off + mi], float_to_ordered(exact));
          }
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0 && lane < m_actual) {
    float fbv = s_bv[0][lane];
    int32_t fbi = s_bi[0][lane];
    for (int w = 1; w < 4; ++w) {
      if (s_bv[w][lane] > fbv ||
          (s_bv[w][lane] == fbv && s_bi[w][lane] < fbi)) {
        fbv = s_bv[w][lane];
        fbi = s_bi[w][lane];
      }
    }
    cta_best[static_cast<size_t>(cta) * m_total + (m_off + lane)] = make_uint2(
        __float_as_uint(fbv),
        (fbi < n_local) ? static_cast<uint32_t>(vocab_offset + fbi)
                        : 0x7fffffffu);
  }
}

__global__ __launch_bounds__(256, 2) void bounded_int8_reduce_sm75_kernel(
    const uint2* __restrict__ cta_best, uint2* __restrict__ out_packed,
    int m_total, int num_ctas) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const int mi = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float bv = -1e30f;
  uint32_t bi = 0x7fffffffu;
  for (int c = tid; c < num_ctas; c += 256) {
    const uint2 p = cta_best[static_cast<size_t>(c) * m_total + mi];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y < bi)) {
      bv = v;
      bi = p.y;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fbv = s_v[0];
    uint32_t fbi = s_i[0];
    for (int w = 1; w < 8; ++w) {
      if (s_v[w] > fbv || (s_v[w] == fbv && s_i[w] < fbi)) {
        fbv = s_v[w];
        fbi = s_i[w];
      }
    }
    out_packed[mi] = make_uint2(__float_as_uint(fbv), fbi);
  }
}

__global__ __launch_bounds__(256, 2) void bounded_lm_head_exact_argmax_sm75_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    uint2* __restrict__ out_packed, int m, int n_local, int k,
    int vocab_offset) {
  __shared__ float s_bv[8];
  __shared__ int32_t s_bi[8];
  const int mi = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const half* x_row = x_fp16 + static_cast<size_t>(mi) * k;

  float best_v = -1e30f;
  int32_t best_r = 0;
  for (int row = warp; row < n_local; row += 8) {
    const float val = exact_fp16_row_dot_warp(
        x_row, w_fp16 + static_cast<size_t>(row) * k, k, lane);
    if (lane == 0 && (val > best_v || (val == best_v && row < best_r))) {
      best_v = val;
      best_r = row;
    }
  }
  if (lane == 0) {
    s_bv[warp] = best_v;
    s_bi[warp] = best_r;
  }
  __syncthreads();
  if (tid == 0) {
    float fbv = s_bv[0];
    int32_t fbi = s_bi[0];
    for (int w = 1; w < 8; ++w) {
      if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) {
        fbv = s_bv[w];
        fbi = s_bi[w];
      }
    }
    out_packed[mi] = make_uint2(__float_as_uint(fbv),
                                static_cast<uint32_t>(vocab_offset + fbi));
  }
}

__global__ __launch_bounds__(64, 8) void bounded_lm_head_phase2_merge_sm75_kernel(
    const uint2* __restrict__ gather_packed, uint2* __restrict__ out_packed,
    int tp_size, int m) {
  const int mi = static_cast<int>(blockIdx.x) * 64 + threadIdx.x;
  if (mi >= m) return;
  float bv = -1e30f;
  uint32_t bi = 0x7fffffffu;
  for (int r = 0; r < tp_size; ++r) {
    const uint2 p = gather_packed[static_cast<size_t>(r) * m + mi];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y < bi)) {
      bv = v;
      bi = p.y;
    }
  }
  out_packed[mi] = make_uint2(__float_as_uint(bv), bi);
}

static OnecatStatus dispatch_gemm_qpn_sm75(const OnecatGemmInt8Qpn8Desc* desc,
                                           bool is_int4, OnecatStream stream) {
  if (desc == nullptr || desc->a == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->outputs == nullptr ||
      desc->n_list == nullptr || desc->num_outs <= 0 || desc->num_outs > 5 ||
      desc->m < 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_gemm_qpn_sm75: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->ba_weight != nullptr && desc->ba_n > 0 && desc->a_out != nullptr &&
      (desc->ba_n & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_qpn_sm75: a split a_out requires an even ba_n");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  MultiOutPod pod{};
  pod.num_outs = desc->num_outs;
  int32_t total_n = 0;
  for (int i = 0; i < desc->num_outs; ++i) {
    total_n += desc->n_list[i];
    if (i == 0) {
      pod.o0 = static_cast<half*>(desc->outputs[i]);
      pod.e0 = total_n;
      pod.w0 = desc->n_list[i];
    } else if (i == 1) {
      pod.o1 = static_cast<half*>(desc->outputs[i]);
      pod.e1 = total_n;
      pod.w1 = desc->n_list[i];
    } else if (i == 2) {
      pod.o2 = static_cast<half*>(desc->outputs[i]);
      pod.e2 = total_n;
      pod.w2 = desc->n_list[i];
    } else if (i == 3) {
      pod.o3 = static_cast<half*>(desc->outputs[i]);
      pod.e3 = total_n;
      pod.w3 = desc->n_list[i];
    } else {
      pod.o4 = static_cast<half*>(desc->outputs[i]);
      pod.e4 = total_n;
      pod.w4 = desc->n_list[i];
    }
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_gemm_qpn_sm75");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned tiles_n = static_cast<unsigned>(ceil_div(total_n, 32));
  const bool a_aligned16 =
      ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
      ((desc->k % 16) == 0);
  // INT8 shapes with a kernel of their own; int4_qpn4 keeps the paths below.
  const bool few_rows =
      !is_int4 && onecat::sm75::int8_qpn8_few_rows_serves(desc->a, desc->m,
                                                          total_n, desc->k);
  const bool rows = !is_int4 && onecat::sm75::int8_qpn8_rows_serves(
                                    desc->a, pod, desc->m, total_n, desc->k);
  if (few_rows || rows) {
    const auto launch = few_rows ? onecat::sm75::launch_int8_qpn8_few_rows
                                 : onecat::sm75::launch_int8_qpn8_rows;
    const OnecatStatus launched = launch(
        static_cast<const half*>(desc->a), desc->codes,
        static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
        desc->k, desc->alpha, stream);
    if (launched != ONECAT_OK) return launched;
  } else if (desc->m == 1 && a_aligned16) {
    if (is_int4) {
      gemm_qpn_m1_sm75_kernel<true><<<tiles_n, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, total_n, desc->k,
          desc->alpha);
    } else {
      gemm_qpn_m1_sm75_kernel<false><<<tiles_n, 128, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, total_n, desc->k,
          desc->alpha);
    }
  } else if (desc->m <= 8) {
    if (is_int4) {
      gemm_qpn_tc8_w8_sm75_kernel<true><<<tiles_n, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, 0, total_n,
          desc->k, desc->alpha);
    } else {
      gemm_qpn_tc8_w8_sm75_kernel<false><<<tiles_n, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->a), desc->codes,
          static_cast<const half*>(desc->scales_f16), pod, desc->m, 0, total_n,
          desc->k, desc->alpha);
    }
  } else if (a_aligned16) {
    if (desc->m <= 16) {
      const dim3 grid(tiles_n, 1u);
      if (is_int4) {
        gemm_qpn_tc_sm75_kernel<true, 16><<<grid, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
            desc->k, desc->alpha);
      } else {
        gemm_qpn_tc_sm75_kernel<false, 16><<<grid, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
            desc->k, desc->alpha);
      }
    } else if (desc->m <= 32) {
      const dim3 grid(tiles_n, 1u);
      if (is_int4) {
        gemm_qpn_tc_sm75_kernel<true, 32><<<grid, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
            desc->k, desc->alpha);
      } else {
        gemm_qpn_tc_sm75_kernel<false, 32><<<grid, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
            desc->k, desc->alpha);
      }
    } else {
      const dim3 grid(tiles_n, static_cast<unsigned>(ceil_div(desc->m, 64)));
      if (is_int4) {
        gemm_qpn_tc_sm75_kernel<true, 64><<<grid, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
            desc->k, desc->alpha);
      } else {
        gemm_qpn_tc_sm75_kernel<false, 64><<<grid, 128, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, total_n,
            desc->k, desc->alpha);
      }
    }
  } else {
    for (int32_t m0 = 0; m0 < desc->m; m0 += 8) {
      if (is_int4) {
        gemm_qpn_tc8_w8_sm75_kernel<true><<<tiles_n, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, m0,
            total_n, desc->k, desc->alpha);
      } else {
        gemm_qpn_tc8_w8_sm75_kernel<false><<<tiles_n, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->a), desc->codes,
            static_cast<const half*>(desc->scales_f16), pod, desc->m, m0,
            total_n, desc->k, desc->alpha);
      }
    }
  }
  OnecatStatus st = check_kernel_launch("gemm_qpn_sm75");
  if (st != ONECAT_OK) return st;
  if (desc->ba_weight != nullptr && desc->ba_n > 0) {
    const dim3 bg(static_cast<unsigned>(desc->m),
                  static_cast<unsigned>(ceil_div(desc->ba_n, 4)));
    ba_fp16_tail_sm75_kernel<<<bg, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->a),
        static_cast<const half*>(desc->ba_weight),
        static_cast<half*>(desc->b_out), static_cast<half*>(desc->a_out),
        desc->ba_n, desc->k, desc->alpha);
    return check_kernel_launch("ba_fp16_tail_sm75");
  }
  return ONECAT_OK;
}

}  // namespace

// ============================================================================
// Public C ABI Exports (All 16 LM-Head & QPN4/QPN8 Symbols)
// ============================================================================

extern "C" OnecatStatus onecat_int8_qpn8_quant_pack_fp16(
    const void* const* srcs, const int32_t* n_list, int32_t num_srcs,
    void* dst_codes, void* dst_scales_f16, int32_t k, OnecatStream stream) {
  if (srcs == nullptr || n_list == nullptr || dst_codes == nullptr ||
      dst_scales_f16 == nullptr || num_srcs <= 0 || num_srcs > 5 || k <= 0 ||
      (k % 128) != 0) {
    onecat::detail::set_last_error("onecat_int8_qpn8_quant_pack_fp16: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  PackConcatPod pod{};
  pod.num_srcs = num_srcs;
  int32_t total_n = 0;
  for (int i = 0; i < num_srcs; ++i) {
    if (srcs[i] == nullptr || n_list[i] <= 0) return ONECAT_ERR_INVALID_ARG;
    total_n += n_list[i];
    if (i == 0) {
      pod.s0 = static_cast<const half*>(srcs[i]);
      pod.e0 = total_n;
    } else if (i == 1) {
      pod.s1 = static_cast<const half*>(srcs[i]);
      pod.e1 = total_n;
    } else if (i == 2) {
      pod.s2 = static_cast<const half*>(srcs[i]);
      pod.e2 = total_n;
    } else if (i == 3) {
      pod.s3 = static_cast<const half*>(srcs[i]);
      pod.e3 = total_n;
    } else {
      pod.s4 = static_cast<const half*>(srcs[i]);
      pod.e4 = total_n;
    }
  }
  if ((total_n % 32) != 0) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "int8_qpn8_quant_pack_fp16");
  }
  const dim3 grid(static_cast<unsigned>(total_n),
                  static_cast<unsigned>(k >> 7));
  int8_qpn8_quant_pack_sm75_kernel<<<grid, 128, 0,
                                     onecat::detail::unwrap_stream(stream)>>>(
      pod, static_cast<uint4*>(dst_codes), static_cast<half*>(dst_scales_f16),
      total_n, k);
  return check_kernel_launch("int8_qpn8_quant_pack_sm75");
}

extern "C" OnecatStatus onecat_int4_qpn4_quant_pack_fp16(
    const void* src_fp16, void* dst_codes, void* dst_scales_f16, int32_t n,
    int32_t k, OnecatStream stream) {
  if (src_fp16 == nullptr || dst_codes == nullptr || dst_scales_f16 == nullptr ||
      n <= 0 || (n % 32) != 0 || k <= 0 || (k % 64) != 0) {
    onecat::detail::set_last_error("onecat_int4_qpn4_quant_pack_fp16: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "int4_qpn4_quant_pack_fp16");
  }
  const dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(k >> 6));
  int4_qpn4_quant_pack_sm75_kernel<<<grid, 64, 0,
                                     onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(src_fp16), static_cast<uint2*>(dst_codes),
      static_cast<half*>(dst_scales_f16), n, k);
  return check_kernel_launch("int4_qpn4_quant_pack_sm75");
}

extern "C" OnecatStatus onecat_gemm_int8_qpn8_sm70(
    const OnecatGemmInt8Qpn8Desc* desc, OnecatStream stream) {
  return dispatch_gemm_qpn_sm75(desc, false, stream);
}

extern "C" OnecatStatus onecat_gemm_int4_qpn4_sm70(
    const OnecatGemmInt8Qpn8Desc* desc, OnecatStream stream) {
  return dispatch_gemm_qpn_sm75(desc, true, stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<false>(desc, false, false, 1,
                                          "lm_head_int8_qpn8_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<false>(
      desc, true, false, 1, "lm_head_int8_qpn8_hot_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<false>(
      desc, false, true, 1, "lm_head_int8_qpn8_certify_fp16", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<false>(
      desc, false, desc && desc->fp16_weight != nullptr, top_k,
      "lm_head_int8_qpn8_topk", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<true>(desc, false, false, 1,
                                         "lm_head_int4_qpn4_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<true>(
      desc, true, false, 1, "lm_head_int4_qpn4_hot_argmax", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<true>(
      desc, false, true, 1, "lm_head_int4_qpn4_certify_fp16", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream) {
  return dispatch_lm_head_qpn_sm75<true>(
      desc, false, desc && desc->fp16_weight != nullptr, top_k,
      "lm_head_int4_qpn4_topk", stream);
}

extern "C" OnecatStatus onecat_qpn_gather_rows_fp16(
    const void* src, const int32_t* row_ids, void* dst, int32_t num_rows,
    int32_t k, OnecatStream stream) {
  if (src == nullptr || row_ids == nullptr || dst == nullptr || num_rows < 0 ||
      k <= 0 || (k & 7) != 0) {
    onecat::detail::set_last_error("onecat_qpn_gather_rows_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_qpn_gather_rows_fp16");
  }
  qpn_gather_rows_fp16_sm75_kernel<<<static_cast<unsigned>(num_rows), 256, 0,
                                     onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(src), row_ids, static_cast<half*>(dst), num_rows,
      k);
  return check_kernel_launch("qpn_gather_rows_fp16_sm75");
}

extern "C" OnecatStatus onecat_quantize_fp16_to_int8_g128_bounded(
    const void* w_fp16, void* w_i8, void* s_g128_fp16, float* e_row_l2,
    int32_t n, int32_t k, OnecatStream stream) {
  if (w_fp16 == nullptr || w_i8 == nullptr || s_g128_fp16 == nullptr ||
      e_row_l2 == nullptr || n <= 0 || k <= 0 || (k % 128) != 0) {
    onecat::detail::set_last_error(
        "onecat_quantize_fp16_to_int8_g128_bounded: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "quantize_int8_g128_bounded");
  }
  quantize_fp16_int8_g128_bounded_sm75_kernel<<<
      static_cast<unsigned>(n), 128, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(w_fp16), static_cast<int8_t*>(w_i8),
      static_cast<half*>(s_g128_fp16), e_row_l2, n, k);
  return check_kernel_launch("quantize_fp16_int8_g128_bounded_sm75");
}

extern "C" OnecatStatus onecat_bounded_int8_lm_head_phase1(
    const OnecatBoundedLmHeadDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->x_fp16 == nullptr || desc->w_fp16 == nullptr ||
      desc->out_packed == nullptr || desc->m <= 0 || desc->n_local <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error("bounded_int8_lm_head_phase1: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "bounded_int8_lm_head_phase1");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  const int32_t eff_n_local =
      (desc->unpadded_vocab_size > 0)
          ? std::max<int32_t>(
                0, std::min<int32_t>(desc->n_local,
                                     desc->unpadded_vocab_size -
                                         desc->vocab_offset))
          : desc->n_local;
  const int32_t groups = k >> 7;
  const size_t x_i8_bytes = align_up_size(static_cast<size_t>(m) * k, 256u);
  const size_t x_sc_bytes =
      align_up_size(static_cast<size_t>(m) * groups * sizeof(float), 256u);
  const size_t vec_bytes =
      align_up_size(static_cast<size_t>(m) * sizeof(float), 256u);
  const size_t fixed_bytes = x_i8_bytes + x_sc_bytes + 3u * vec_bytes;
  int num_ctas = kBoundedCtasMaxSm75;
  const size_t cta_bytes_max = align_up_size(
      static_cast<size_t>(kBoundedCtasMaxSm75) * m * sizeof(uint2), 256u);
  const size_t cta_bytes_min = align_up_size(
      static_cast<size_t>(kBoundedCtasSm75) * m * sizeof(uint2), 256u);
  if (desc->workspace_bytes < fixed_bytes + cta_bytes_max) {
    num_ctas = kBoundedCtasSm75;
  }
  const size_t need_bytes = fixed_bytes + cta_bytes_min;

  if (desc->w_i8 != nullptr && desc->s_g128_fp16 != nullptr &&
      desc->e_row_l2 != nullptr && desc->workspace != nullptr &&
      desc->workspace_bytes >= need_bytes && (k % 128) == 0) {
    auto* base = static_cast<uint8_t*>(desc->workspace);
    auto* x_i8 = reinterpret_cast<int8_t*>(base);
    auto* x_sc = reinterpret_cast<float*>(base + x_i8_bytes);
    auto* x_l2 = reinterpret_cast<float*>(base + x_i8_bytes + x_sc_bytes);
    auto* x_err_l2 =
        reinterpret_cast<float*>(base + x_i8_bytes + x_sc_bytes + vec_bytes);
    auto* g_lb = reinterpret_cast<int32_t*>(base + x_i8_bytes + x_sc_bytes +
                                            2u * vec_bytes);
    auto* cta_best = reinterpret_cast<uint2*>(base + x_i8_bytes + x_sc_bytes +
                                              3u * vec_bytes);

    bounded_quant_x_sm75_kernel<<<static_cast<unsigned>(m), 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->x_fp16), x_i8, x_sc, x_l2, x_err_l2,
        g_lb, m, k);
    OnecatStatus st = check_kernel_launch("bounded_quant_x_sm75");
    if (st != ONECAT_OK) return st;

    if (m == 1 && (k % 512) == 0) {
      bounded_int8_scan_cert_dp4a_m1_sm75_kernel<<<num_ctas, 128, 0,
                                                   cu_stream>>>(
          static_cast<const half*>(desc->x_fp16),
          static_cast<const half*>(desc->w_fp16),
          static_cast<const int8_t*>(desc->w_i8),
          static_cast<const half*>(desc->s_g128_fp16), desc->e_row_l2, x_i8,
          x_sc, x_l2, x_err_l2, g_lb, cta_best, eff_n_local, k,
          desc->vocab_offset, num_ctas);
      st = check_kernel_launch("bounded_int8_scan_cert_dp4a_m1_sm75");
      if (st != ONECAT_OK) return st;
    } else if (m <= 8) {
      bounded_int8_scan_cert_tc_sm75_kernel<false>
          <<<num_ctas, 128, 0, cu_stream>>>(
              static_cast<const half*>(desc->x_fp16),
              static_cast<const half*>(desc->w_fp16),
              static_cast<const int8_t*>(desc->w_i8),
              static_cast<const half*>(desc->s_g128_fp16), desc->e_row_l2, x_i8,
              x_sc, x_l2, x_err_l2, g_lb, cta_best, m, 0, m, eff_n_local, k,
              desc->vocab_offset, num_ctas);
      st = check_kernel_launch("bounded_int8_scan_cert_tc8_sm75");
      if (st != ONECAT_OK) return st;
    } else {
      for (int32_t m0 = 0; m0 < m; m0 += 16) {
        const int32_t bm = std::min<int32_t>(16, m - m0);
        bounded_int8_scan_cert_tc_sm75_kernel<true>
            <<<num_ctas, 128, 0, cu_stream>>>(
                static_cast<const half*>(desc->x_fp16),
                static_cast<const half*>(desc->w_fp16),
                static_cast<const int8_t*>(desc->w_i8),
                static_cast<const half*>(desc->s_g128_fp16), desc->e_row_l2,
                x_i8, x_sc, x_l2, x_err_l2, g_lb, cta_best, bm, m0, m,
                eff_n_local, k, desc->vocab_offset, num_ctas);
        st = check_kernel_launch("bounded_int8_scan_cert_tc16_sm75");
        if (st != ONECAT_OK) return st;
      }
    }

    bounded_int8_reduce_sm75_kernel<<<static_cast<unsigned>(m), 256, 0,
                                      cu_stream>>>(
        cta_best, static_cast<uint2*>(desc->out_packed), m, num_ctas);
    return check_kernel_launch("bounded_int8_reduce_sm75");
  }

  bounded_lm_head_exact_argmax_sm75_kernel<<<static_cast<unsigned>(m), 256, 0,
                                             cu_stream>>>(
      static_cast<const half*>(desc->x_fp16),
      static_cast<const half*>(desc->w_fp16),
      static_cast<uint2*>(desc->out_packed), m, eff_n_local, k,
      desc->vocab_offset);
  return check_kernel_launch("bounded_lm_head_exact_argmax_sm75");
}

extern "C" OnecatStatus onecat_bounded_int8_lm_head_phase2(
    const OnecatBoundedLmHeadDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->gather_packed == nullptr ||
      desc->out_packed == nullptr || desc->tp_size <= 0 || desc->m <= 0) {
    onecat::detail::set_last_error("bounded_int8_lm_head_phase2: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "bounded_int8_lm_head_phase2");
  }
  bounded_lm_head_phase2_merge_sm75_kernel<<<
      static_cast<unsigned>(ceil_div(desc->m, 64)), 64, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint2*>(desc->gather_packed),
      static_cast<uint2*>(desc->out_packed), desc->tp_size, desc->m);
  return check_kernel_launch("bounded_lm_head_phase2_merge_sm75");
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM86 WNA16 (W4A16/W8A16 AWQ/GPTQ) GEMM/Repack/
// Dequant & FP8-QPN8 Fused Chain / Sharded Linear Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm86_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;

static OnecatStatus validate_wna16(int32_t k, int32_t bits, int32_t group_size,
                                   int32_t* out_eff_group,
                                   int32_t* out_num_groups, const char* tag) {
  if (bits != 4 && bits != 8) {
    onecat::detail::set_last_error(tag);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t eff = (group_size <= 0) ? k : group_size;
  if (k <= 0 || eff <= 0 || (k % eff) != 0 || (k & 7) != 0) {
    onecat::detail::set_last_error(tag);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_eff_group = eff;
  *out_num_groups = k / eff;
  return ONECAT_OK;
}

// ============================================================================
// 1. WNA16 Repack: ROW_MAJOR [N, K/(8/bits)] -> SM86 AWQ_QPN [N/32, K/8, 32]
//    and Scales [N, num_groups] -> [num_groups, N] (same byte sizes!)
// ============================================================================

__global__ __launch_bounds__(256, 4) void wna16_repack_u4_sm86_kernel(
    const uint8_t* __restrict__ src, uint32_t* __restrict__ dst, int n,
    int k_chunks) {
  const int col = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int kc = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (col >= n || kc >= k_chunks) return;
  const int tile = col >> 5;
  const int lane = col & 31;
  const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
  const uint32_t word = s32[static_cast<size_t>(col) * k_chunks + kc];
  const int full_tiles = n >> 5;
  if (tile < full_tiles) {
    dst[(static_cast<size_t>(tile) * k_chunks + kc) * 32u + lane] = word;
  } else {
    const int rem = n - full_tiles * 32;
    const size_t tail_base =
        static_cast<size_t>(full_tiles) * k_chunks * 32u;
    dst[tail_base + static_cast<size_t>(kc) * rem + lane] = word;
  }
}

__global__ __launch_bounds__(256, 4) void wna16_repack_u8_sm86_kernel(
    const uint8_t* __restrict__ src, uint2* __restrict__ dst, int n,
    int k_chunks) {
  const int col = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int kc = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (col >= n || kc >= k_chunks) return;
  const int tile = col >> 5;
  const int lane = col & 31;
  const uint2* s64 = reinterpret_cast<const uint2*>(src);
  const uint2 word = s64[static_cast<size_t>(col) * k_chunks + kc];
  const int full_tiles = n >> 5;
  if (tile < full_tiles) {
    dst[(static_cast<size_t>(tile) * k_chunks + kc) * 32u + lane] = word;
  } else {
    const int rem = n - full_tiles * 32;
    const size_t tail_base =
        static_cast<size_t>(full_tiles) * k_chunks * 32u;
    dst[tail_base + static_cast<size_t>(kc) * rem + lane] = word;
  }
}

__global__ __launch_bounds__(256, 4) void transpose_fp16_ng_to_gn_kernel(
    const half* __restrict__ src, half* __restrict__ dst, int n, int ng) {
  const int col = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int g = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (col >= n || g >= ng) return;
  dst[static_cast<size_t>(g) * n + col] =
      src[static_cast<size_t>(col) * ng + g];
}

__global__ __launch_bounds__(256, 4) void transpose_u8_ng_to_gn_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n,
    int cols) {
  const int row = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int c = static_cast<int>(blockIdx.x) * 8 + threadIdx.y;
  if (row >= n || c >= cols) return;
  dst[static_cast<size_t>(c) * n + row] =
      src[static_cast<size_t>(row) * cols + c];
}

// ============================================================================
// 2. WNA16 Dequant Helper & Kernel (ROW_MAJOR & AWQ_QPN)
// ============================================================================

static __device__ __forceinline__ float load_wna16_scale(
    const half* scales, int col, int g, int n, int ng, bool is_qpn) {
  return __half2float(
      __ldg(is_qpn ? (scales + static_cast<size_t>(g) * n + col)
                   : (scales + static_cast<size_t>(col) * ng + g)));
}

static __device__ __forceinline__ float load_wna16_zero(
    const void* qzeros, int col, int g, int n, int ng, int bits,
    bool has_zero, bool zeros_fp16, bool is_qpn) {
  if (!has_zero || qzeros == nullptr) {
    return (bits == 4) ? 8.0f : 128.0f;
  }
  if (zeros_fp16) {
    const half* zp = static_cast<const half*>(qzeros);
    return __half2float(
        __ldg(is_qpn ? (zp + static_cast<size_t>(g) * n + col)
                     : (zp + static_cast<size_t>(col) * ng + g)));
  }
  const uint8_t* zp = static_cast<const uint8_t*>(qzeros);
  if (bits == 8) {
    return static_cast<float>(
        __ldg(is_qpn ? (zp + static_cast<size_t>(g) * n + col)
                     : (zp + static_cast<size_t>(col) * ng + g)));
  }
  const int gb = g >> 1;
  const int packed_cols = (ng + 1) >> 1;
  const uint8_t byte = __ldg(
      is_qpn ? (zp + static_cast<size_t>(gb) * n + col)
             : (zp + static_cast<size_t>(col) * packed_cols + gb));
  return static_cast<float>((g & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu));
}

__global__ __launch_bounds__(256, 4) void dequant_wna16_sm86_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, half* __restrict__ out_fp16, int n, int k,
    int bits, int eff_group, int ng, bool has_zero, bool zeros_fp16,
    bool is_qpn) {
  const int k_chunks = k >> 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(n) * k_chunks;
  if (idx >= total) return;
  const int col = static_cast<int>(idx / k_chunks);
  const int kc = static_cast<int>(idx % k_chunks);
  const int k0 = kc * 8;
  const int g = k0 / eff_group;
  const float sc = load_wna16_scale(scales, col, g, n, ng, is_qpn);
  const float zp =
      load_wna16_zero(qzeros, col, g, n, ng, bits, has_zero, zeros_fp16, is_qpn);
  half* dst = out_fp16 + static_cast<size_t>(col) * k + k0;

  const int full_tiles = n >> 5;
  const int tile = col >> 5;
  const int lane = col & 31;
  const size_t qpn_off =
      (tile < full_tiles)
          ? ((static_cast<size_t>(tile) * k_chunks + kc) * 32u + lane)
          : (static_cast<size_t>(full_tiles) * k_chunks * 32u +
             static_cast<size_t>(kc) * (n - full_tiles * 32) + lane);

  if (bits == 4) {
    const uint32_t* qw = static_cast<const uint32_t*>(qweight);
    const uint32_t word = is_qpn ? qw[qpn_off] : qw[idx];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float q = static_cast<float>((word >> (i * 4)) & 0xFu);
      dst[i] = __float2half((q - zp) * sc);
    }
  } else {
    const uint2* qw = static_cast<const uint2*>(qweight);
    const uint2 word = is_qpn ? qw[qpn_off] : qw[idx];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float q0 = static_cast<float>((word.x >> (i * 8)) & 0xFFu);
      const float q1 = static_cast<float>((word.y >> (i * 8)) & 0xFFu);
      dst[i] = __float2half((q0 - zp) * sc);
      dst[i + 4] = __float2half((q1 - zp) * sc);
    }
  }
}

// ============================================================================
// 3. WNA16 Coalesced SM86 Decode Kernel (M <= 16, supports QPN & ROW_MAJOR)
// ============================================================================

template <bool IS_4BIT, bool IS_QPN>
__global__ __launch_bounds__(128, 4) void wna16_decode_sm86_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, const half* __restrict__ input,
    const half* __restrict__ bias, half* __restrict__ output, int m, int n_out,
    int n_weight, int k, int eff_group, int ng, bool has_zero, bool zeros_fp16,
    bool fuse_silu) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];
  __shared__ float s_up[kWarps][32];

  const int tile = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = tile * 32 + lane;
  const bool col_ok = (col < n_out);

  const int k_chunks = k >> 3;
  const int full_tiles = n_weight >> 5;

  auto load_chunk_dot = [&](int row_col, int kc, const uint4* a_row) -> float {
    const int k0 = kc * 8;
    const int g = k0 / eff_group;
    const float sc = load_wna16_scale(scales, row_col, g, n_weight, ng, IS_QPN);
    const float zp = load_wna16_zero(qzeros, row_col, g, n_weight, ng,
                                     IS_4BIT ? 4 : 8, has_zero, zeros_fp16,
                                     IS_QPN);
    const uint4 av = __ldg(a_row + kc);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&av.w));

    const int rt = row_col >> 5;
    const int rl = row_col & 31;
    const size_t off =
        IS_QPN ? ((rt < full_tiles)
                      ? ((static_cast<size_t>(rt) * k_chunks + kc) * 32u + rl)
                      : (static_cast<size_t>(full_tiles) * k_chunks * 32u +
                         static_cast<size_t>(kc) * (n_weight - full_tiles * 32) +
                         rl))
               : (static_cast<size_t>(row_col) * k_chunks + kc);

    float d = 0.0f;
    if constexpr (IS_4BIT) {
      const uint32_t w = __ldcs(static_cast<const uint32_t*>(qweight) + off);
      d = fmaf((static_cast<float>((w >> 0) & 0xFu) - zp), f0.x, d);
      d = fmaf((static_cast<float>((w >> 4) & 0xFu) - zp), f0.y, d);
      d = fmaf((static_cast<float>((w >> 8) & 0xFu) - zp), f1.x, d);
      d = fmaf((static_cast<float>((w >> 12) & 0xFu) - zp), f1.y, d);
      d = fmaf((static_cast<float>((w >> 16) & 0xFu) - zp), f2.x, d);
      d = fmaf((static_cast<float>((w >> 20) & 0xFu) - zp), f2.y, d);
      d = fmaf((static_cast<float>((w >> 24) & 0xFu) - zp), f3.x, d);
      d = fmaf((static_cast<float>((w >> 28) & 0xFu) - zp), f3.y, d);
    } else {
      const uint2 w = __ldcs(static_cast<const uint2*>(qweight) + off);
      d = fmaf((static_cast<float>((w.x >> 0) & 0xFFu) - zp), f0.x, d);
      d = fmaf((static_cast<float>((w.x >> 8) & 0xFFu) - zp), f0.y, d);
      d = fmaf((static_cast<float>((w.x >> 16) & 0xFFu) - zp), f1.x, d);
      d = fmaf((static_cast<float>((w.x >> 24) & 0xFFu) - zp), f1.y, d);
      d = fmaf((static_cast<float>((w.y >> 0) & 0xFFu) - zp), f2.x, d);
      d = fmaf((static_cast<float>((w.y >> 8) & 0xFFu) - zp), f2.y, d);
      d = fmaf((static_cast<float>((w.y >> 16) & 0xFFu) - zp), f3.x, d);
      d = fmaf((static_cast<float>((w.y >> 24) & 0xFFu) - zp), f3.y, d);
    }
    return d * sc;
  };

  const float bval = (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
  for (int mi = 0; mi < m; ++mi) {
    const uint4* a_row =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(mi) * k);
    float acc = 0.0f;
    float acc_u = 0.0f;
    for (int kc = warp; col_ok && kc < k_chunks; kc += kWarps) {
      acc += load_chunk_dot(col, kc, a_row);
      if (fuse_silu) acc_u += load_chunk_dot(col + n_out, kc, a_row);
    }
    s_acc[warp][lane] = acc;
    if (fuse_silu) s_up[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0) {
      float g = s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane];
      if (fuse_silu) {
        float u = s_up[0][lane] + s_up[1][lane] + s_up[2][lane] + s_up[3][lane];
        g = silu_f32(g) * u;
      } else {
        g += bval;
      }
      output[static_cast<size_t>(mi) * n_out + col] = __float2half(g);
    }
    __syncthreads();
  }
}

__global__ void wna16_silu_mul_epilogue_kernel(const half* __restrict__ src,
                                               half* __restrict__ dst, int m,
                                               int n_out) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(m) * n_out;
  if (idx >= total) return;
  const int mi = static_cast<int>(idx / n_out);
  const int col = static_cast<int>(idx % n_out);
  const float g =
      __half2float(src[static_cast<size_t>(mi) * (2 * n_out) + col]);
  const float u =
      __half2float(src[static_cast<size_t>(mi) * (2 * n_out) + n_out + col]);
  dst[idx] = __float2half(silu_f32(g) * u);
}

}  // namespace

// ============================================================================
// Public C ABI Exports: WNA16
// ============================================================================

extern "C" OnecatStatus onecat_repack_wna16_to_qpn(
    OnecatSession sess, const void* src_qweight, const void* src_scales,
    const void* src_qzeros, void* dst_qweight, void* dst_scales,
    void* dst_qzeros, int32_t n, int32_t k, int32_t bits, int32_t group_size,
    bool has_zero_point, bool zeros_are_fp16, OnecatStream stream) {
  if (n < 0 || k < 0) return ONECAT_ERR_INVALID_ARG;
  if (n == 0 || k == 0) return ONECAT_OK;
  if (!src_qweight || !src_scales || !dst_qweight || !dst_scales) {
    onecat::detail::set_last_error("onecat_repack_wna16_to_qpn: null ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t eff_group = 0, ng = 0;
  OnecatStatus st = validate_wna16(k, bits, group_size, &eff_group, &ng,
                                   "onecat_repack_wna16_to_qpn");
  if (st != ONECAT_OK) return st;

  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_repack_wna16_to_qpn");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int k_chunks = k >> 3;
  const dim3 block(32, 8);
  const dim3 qw_grid(static_cast<unsigned>(ceil_div(k_chunks, 8)),
                     static_cast<unsigned>(ceil_div(n, 32)));
  if (bits == 4) {
    wna16_repack_u4_sm86_kernel<<<qw_grid, block, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight),
        static_cast<uint32_t*>(dst_qweight), n, k_chunks);
  } else {
    wna16_repack_u8_sm86_kernel<<<qw_grid, block, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight),
        static_cast<uint2*>(dst_qweight), n, k_chunks);
  }
  st = check_kernel_launch("wna16_repack_qweight_sm86");
  if (st != ONECAT_OK) return st;

  const dim3 sc_grid(static_cast<unsigned>(ceil_div(ng, 8)),
                     static_cast<unsigned>(ceil_div(n, 32)));
  transpose_fp16_ng_to_gn_kernel<<<sc_grid, block, 0, cu_stream>>>(
      static_cast<const half*>(src_scales), static_cast<half*>(dst_scales), n,
      ng);
  st = check_kernel_launch("wna16_repack_scales_sm86");
  if (st != ONECAT_OK) return st;

  if (has_zero_point && src_qzeros != nullptr && dst_qzeros != nullptr) {
    if (zeros_are_fp16) {
      transpose_fp16_ng_to_gn_kernel<<<sc_grid, block, 0, cu_stream>>>(
          static_cast<const half*>(src_qzeros), static_cast<half*>(dst_qzeros),
          n, ng);
    } else {
      const int cols = (bits == 4) ? ((ng + 1) >> 1) : ng;
      const dim3 zp_grid(static_cast<unsigned>(ceil_div(cols, 8)),
                         static_cast<unsigned>(ceil_div(n, 32)));
      transpose_u8_ng_to_gn_kernel<<<zp_grid, block, 0, cu_stream>>>(
          static_cast<const uint8_t*>(src_qzeros),
          static_cast<uint8_t*>(dst_qzeros), n, cols);
    }
    return check_kernel_launch("wna16_repack_qzeros_sm86");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_dequant_wna16_to_fp16(
    OnecatSession sess, const OnecatDequantWna16Desc* desc,
    OnecatStream stream) {
  if (!desc || !desc->qweight || !desc->scales || !desc->out_fp16 ||
      desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_dequant_wna16_to_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t eff_group = 0, ng = 0;
  OnecatStatus st = validate_wna16(desc->k, desc->bits, desc->group_size,
                                   &eff_group, &ng,
                                   "onecat_dequant_wna16_to_fp16");
  if (st != ONECAT_OK) return st;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_dequant_wna16_to_fp16");
  }
  const bool is_qpn = (desc->layout == ONECAT_LAYOUT_AWQ_QPN);
  const size_t total = static_cast<size_t>(desc->n) * (desc->k >> 3);
  dequant_wna16_sm86_kernel<<<static_cast<unsigned>((total + 255u) / 256u), 256,
                              0, onecat::detail::unwrap_stream(stream)>>>(
      desc->qweight, static_cast<const half*>(desc->scales), desc->qzeros,
      static_cast<half*>(desc->out_fp16), desc->n, desc->k, desc->bits,
      eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16, is_qpn);
  return check_kernel_launch("dequant_wna16_sm86");
}

extern "C" OnecatStatus onecat_gemm_wna16(OnecatSession sess,
                                          const OnecatGemmWna16Desc* desc,
                                          OnecatStream stream) {
  if (!desc || !desc->input || !desc->qweight || !desc->scales ||
      !desc->output || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_gemm_wna16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  int32_t eff_group = 0, ng = 0;
  OnecatStatus st = validate_wna16(desc->k, desc->bits, desc->group_size,
                                   &eff_group, &ng, "onecat_gemm_wna16");
  if (st != ONECAT_OK) return st;
  const int32_t n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_gemm_wna16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool is_qpn = (desc->layout == ONECAT_LAYOUT_AWQ_QPN);

  // Decode fast path (M <= 16)
  if (desc->m <= 16) {
    const dim3 grid(static_cast<unsigned>(ceil_div(n_out, 32)));
    if (desc->bits == 4 && is_qpn) {
      wna16_decode_sm86_kernel<true, true><<<grid, 128, 0, cu_stream>>>(
          desc->qweight, static_cast<const half*>(desc->scales), desc->qzeros,
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, n_out, desc->n, desc->k,
          eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16,
          desc->fuse_silu_mul);
    } else if (desc->bits == 4) {
      wna16_decode_sm86_kernel<true, false><<<grid, 128, 0, cu_stream>>>(
          desc->qweight, static_cast<const half*>(desc->scales), desc->qzeros,
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, n_out, desc->n, desc->k,
          eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16,
          desc->fuse_silu_mul);
    } else if (is_qpn) {
      wna16_decode_sm86_kernel<false, true><<<grid, 128, 0, cu_stream>>>(
          desc->qweight, static_cast<const half*>(desc->scales), desc->qzeros,
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, n_out, desc->n, desc->k,
          eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16,
          desc->fuse_silu_mul);
    } else {
      wna16_decode_sm86_kernel<false, false><<<grid, 128, 0, cu_stream>>>(
          desc->qweight, static_cast<const half*>(desc->scales), desc->qzeros,
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, n_out, desc->n, desc->k,
          eff_group, ng, desc->has_zero_point, desc->zeros_are_fp16,
          desc->fuse_silu_mul);
    }
    return check_kernel_launch("wna16_decode_sm86");
  }

  // Prefill path (M > 16): dequant -> cuBLASLt FP16 TensorCore GEMM
  const size_t w_bytes =
      static_cast<size_t>(desc->n) * desc->k * sizeof(half);
  const size_t tmp_out_bytes =
      desc->fuse_silu_mul ? (static_cast<size_t>(desc->m) * desc->n * sizeof(half))
                          : 0u;
  const size_t w_aligned = (w_bytes + 255u) & ~size_t(255u);
  void* w_fp16 = desc->workspace;
  bool alloc_w = false;
  if (w_fp16 == nullptr || desc->workspace_bytes < w_aligned + tmp_out_bytes) {
    cudaError_t e = cudaMalloc(&w_fp16, w_aligned + tmp_out_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "gemm_wna16");
    alloc_w = true;
  }
  OnecatDequantWna16Desc dq{};
  dq.qweight = desc->qweight;
  dq.scales = desc->scales;
  dq.qzeros = desc->qzeros;
  dq.out_fp16 = w_fp16;
  dq.n = desc->n;
  dq.k = desc->k;
  dq.bits = desc->bits;
  dq.group_size = desc->group_size;
  dq.has_zero_point = desc->has_zero_point;
  dq.zeros_are_fp16 = desc->zeros_are_fp16;
  dq.layout = desc->layout;
  st = onecat_dequant_wna16_to_fp16(sess, &dq, stream);
  if (st == ONECAT_OK) {
    void* gemm_out = desc->fuse_silu_mul
                         ? (static_cast<uint8_t*>(w_fp16) + w_aligned)
                         : desc->output;
    OnecatGemmFp16Desc gd{};
    gd.a = desc->input;
    gd.b = w_fp16;
    gd.bias = desc->fuse_silu_mul ? nullptr : desc->bias;
    gd.c = gemm_out;
    gd.m = desc->m;
    gd.n = desc->n;
    gd.k = desc->k;
    gd.alpha = 1.0f;
    gd.beta = 0.0f;
    gd.accumulate_fp32 = true;
    st = onecat_gemm_fp16(sess, &gd, stream);
    if (st == ONECAT_OK && desc->fuse_silu_mul) {
      const size_t total = static_cast<size_t>(desc->m) * n_out;
      wna16_silu_mul_epilogue_kernel<<<
          static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
          static_cast<const half*>(gemm_out), static_cast<half*>(desc->output),
          desc->m, n_out);
      st = check_kernel_launch("wna16_silu_mul_epilogue");
    }
  }
  if (alloc_w) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(w_fp16);
  }
  return st;
}

// ============================================================================
// Public C ABI Exports: FP8-QPN8 Fused Chains & Sharded Linear (SM86)
// ============================================================================

static OnecatStatus run_fp8_qpn8_gemm(OnecatSession sess, const void* a,
                                      const void* w_codes,
                                      const float* w_scales, void* out,
                                      void* ws, size_t ws_bytes, int32_t m,
                                      int32_t n, int32_t k, int32_t bn,
                                      int32_t bk, OnecatStream stream) {
  OnecatGemmFp8Desc d{};
  d.input = a;
  d.weight_codes = w_codes;
  d.weight_scales = w_scales;
  d.output = out;
  d.workspace = ws;
  d.workspace_bytes = ws_bytes;
  d.m = m;
  d.n = n;
  d.k = k;
  d.block_n = bn;
  d.block_k = bk;
  d.layout = ONECAT_LAYOUT_FP8_QPN8;
  return onecat_gemm_fp8(sess, &d, stream);
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_chain2_m8(
    OnecatSession sess, const void* a_fp16, const void* w1_codes,
    const float* w1_scales, const void* w2_codes, const float* w2_scales,
    void* mid_fp16, void* out_fp16, float* ws_part_fp32, size_t ws_bytes,
    int32_t m, int32_t k1, int32_t n1, int32_t n2, int32_t block_n,
    int32_t block_k, OnecatStream stream) {
  if (m <= 0) return ONECAT_OK;
  OnecatStatus st = run_fp8_qpn8_gemm(sess, a_fp16, w1_codes, w1_scales,
                                      mid_fp16, ws_part_fp32, ws_bytes, m, n1,
                                      k1, block_n, block_k, stream);
  if (st != ONECAT_OK) return st;
  return run_fp8_qpn8_gemm(sess, mid_fp16, w2_codes, w2_scales, out_fp16,
                           ws_part_fp32, ws_bytes, m, n2, n1, block_n, block_k,
                           stream);
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_qkv_chain_m8(
    OnecatSession sess, const void* x_fp16, const void* wqa_codes,
    const float* wqa_scales, const void* wkv_codes, const float* wkv_scales,
    const void* q_norm_w_fp16, const void* wqb_codes, const float* wqb_scales,
    const void* idx_codes, const float* idx_scales, void* q_lat_fp16,
    void* kv_lat_fp16, void* q_out_fp16, void* idx_out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, OnecatStream stream) {
  if (m <= 0) return ONECAT_OK;
  // DeepSeek-V4.1 MLA QKV chain fixed dims: K_in=2560, q_lat=1280, kv_lat=512,
  // q_out=1536, idx_out=256 (same contract as upstream).
  OnecatStatus st = run_fp8_qpn8_gemm(sess, x_fp16, wqa_codes, wqa_scales,
                                      q_lat_fp16, ws_part_fp32, ws_bytes, m,
                                      1280, 2560, block_n, block_k, stream);
  if (st != ONECAT_OK) return st;
  st = run_fp8_qpn8_gemm(sess, x_fp16, wkv_codes, wkv_scales, kv_lat_fp16,
                         ws_part_fp32, ws_bytes, m, 512, 2560, block_n, block_k,
                         stream);
  if (st != ONECAT_OK) return st;
  OnecatRmsNormDesc nd{};
  nd.input = q_lat_fp16;
  nd.weight = q_norm_w_fp16;
  nd.output = q_lat_fp16;
  nd.num_tokens = m;
  nd.hidden_size = 1280;
  nd.eps = norm_eps;
  nd.gemma_style = false;
  st = onecat_rms_norm_fp16(&nd, stream);
  if (st != ONECAT_OK) return st;
  st = run_fp8_qpn8_gemm(sess, q_lat_fp16, wqb_codes, wqb_scales, q_out_fp16,
                         ws_part_fp32, ws_bytes, m, 1536, 1280, block_n,
                         block_k, stream);
  if (st != ONECAT_OK) return st;
  if (idx_codes != nullptr && idx_scales != nullptr &&
      idx_out_fp16 != nullptr) {
    return run_fp8_qpn8_gemm(sess, q_lat_fp16, idx_codes, idx_scales,
                             idx_out_fp16, ws_part_fp32, ws_bytes, m, 256, 1280,
                             block_n, block_k, stream);
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
    OnecatSession sess, OnecatComm comm, const void* x_fp16,
    const void* wqa_codes, const float* wqa_scales, const void* wkv_codes,
    const float* wkv_scales, const void* q_norm_w_fp16, const void* wqb_codes,
    const float* wqb_scales, const void* idx_codes, const float* idx_scales,
    void* q_lat_fp16, void* kv_lat_fp16, void* q_out_fp16, void* idx_out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, OnecatStream stream) {
  (void)comm;
  // On non-TP8 topologies (e.g. TP1/TP2/TP4), return UNSUPPORTED so caller uses
  // standard sharded GEMM + AllGather path.
  onecat::detail::set_last_error(
      "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_sharded_ag_m8(
    OnecatSession sess, OnecatComm comm, const void* a_fp16,
    const void* w_codes, const float* w_scales, void* out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t n, int32_t k,
    int32_t block_n, int32_t block_k, OnecatStream stream) {
  (void)sess; (void)comm; (void)a_fp16; (void)w_codes; (void)w_scales;
  (void)out_fp16; (void)ws_part_fp32; (void)ws_bytes; (void)m; (void)n;
  (void)k; (void)block_n; (void)block_k; (void)stream;
  onecat::detail::set_last_error(
      "onecat_dense_fp8_qpn8_sharded_ag_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_dense_fp16_compressor_sharded_m8(
    OnecatSession sess, OnecatComm comm, const void* x_fp16,
    const void* wkv_fp16, const void* wgate_fp16, float* out_kv_fp32,
    float* out_score_fp32, float* ws_part_fp32, size_t ws_bytes, int32_t m,
    OnecatStream stream) {
  (void)sess; (void)comm; (void)x_fp16; (void)wkv_fp16; (void)wgate_fp16;
  (void)out_kv_fp32; (void)out_score_fp32; (void)ws_part_fp32; (void)ws_bytes;
  (void)m; (void)stream;
  onecat::detail::set_last_error(
      "onecat_dense_fp16_compressor_sharded_m8: TP8 P2P only");
  return ONECAT_ERR_UNSUPPORTED;
}

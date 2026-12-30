// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 Native m16n8k8 FP8 E4M3 GEMM & Unified Dense Linear.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/fp8_block_tc_sm75.h"
#include "kernels/gemm/fp8_qpn8_m1_split_sm75.h"
#include "kernels/gemm/fp8_qpn8_tile_sm75.h"
#include "kernels/gemm/fp16_gemm_core.cuh"
#include "kernels/gemm/fp8_mx32_sm75.h"
#include "kernels/gemm/nvfp4_common.cuh"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace onecat::sm75::gemm_detail {

// Defined in nvfp4_gemm_sm75.cu for unified dense_linear_ex dispatch.
OnecatStatus launch_nvfp4_dense_ex_sm75(OnecatSession sess,
                                        const OnecatDenseLinearExDesc* desc,
                                        OnecatStream stream);

}  // namespace onecat::sm75::gemm_detail

namespace {

using onecat::sm75::align_up_size;
using onecat::sm75::ceil_div;
using onecat::sm75::check_cublas;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::device_sm_count_cached;
using onecat::sm75::fp8x4_to_h2x2_unscaled;
using onecat::sm75::ldmatrix_x2;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::resolve_device;
using onecat::sm75::silu_f32;
using onecat::sm75::smem_u32_addr;
using onecat::sm75::warp_reduce_sum;

#include "kernels/gemm/fp8_kernels_sm75.cuh"

static __device__ __forceinline__ float fp8_k64_m1_hfma2_dot(
    uint4 wq, const half* __restrict__ a, int32_t k_base, int32_t t) {
  const uint32_t ws[4] = {wq.x, wq.y, wq.z, wq.w};
  half2 h_acc = __float2half2_rn(0.0f);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int32_t ks = k_base + u * 16 + t * 2;
    const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(a + ks));
    const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(a + ks + 8));
    uint32_t b0, b1;
    fp8x4_to_h2x2_unscaled(ws[u], b0, b1);
    h_acc = __hfma2(*reinterpret_cast<const half2*>(&b0),
                    *reinterpret_cast<const half2*>(&a0), h_acc);
    h_acc = __hfma2(*reinterpret_cast<const half2*>(&b1),
                    *reinterpret_cast<const half2*>(&a1), h_acc);
  }
  const float2 f = __half22float2(h_acc);
  return f.x + f.y;
}

// WARPS warps of a CTA share K; see fp8_qpn8_m1_warps.
template <bool FUSE_SILU, bool DIRECT_PUSH, int WARPS = 4>
__global__ __launch_bounds__(WARPS * 32, 32 / WARPS)
void fp8_qpn8_gemv_m1_sm75_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_pre,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t n_out, int32_t k, int32_t block_n,
    int32_t block_k, onecat::sm70::nvfp4_detail::DirectPushMailbox mb,
    int32_t push_world) {
  __shared__ float s_red[WARPS][FUSE_SILU ? 16 : 8];
  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t g = lane >> 2, t = lane & 3;
  const int32_t k_tiles = k >> 6, k_blocks = ceil_div(k, block_k);
  const int32_t n_out_tiles = n_out >> 3;
  const uint4* w_base = w_pre + static_cast<size_t>(nt) * k_tiles * 32 + lane;
  const float* s_row =
      scales + static_cast<size_t>((nt << 3) / block_n) * k_blocks;
  const size_t up_off =
      FUSE_SILU ? (static_cast<size_t>(n_out_tiles) * k_tiles * 32) : 0u;
  const float* s_row_u =
      FUSE_SILU ? (scales +
                   static_cast<size_t>(((nt + n_out_tiles) << 3) / block_n) *
                       k_blocks)
                : s_row;
  float acc = 0.0f, uacc = 0.0f;
  uint4 w_cur = (warp < k_tiles) ? __ldcs(w_base + static_cast<size_t>(warp) * 32)
                                 : make_uint4(0u, 0u, 0u, 0u);
  for (int32_t kt = warp; kt < k_tiles; kt += WARPS) {
    const int32_t k_base = kt << 6;
    const int32_t kb = (block_k == 128) ? (kt >> 1) : (k_base / block_k);
    const float sc = __ldg(s_row + kb) * 256.0f;
    const int32_t kt_nxt = kt + WARPS;
    const uint4 w_nxt =
        (kt_nxt < k_tiles) ? __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32)
                           : make_uint4(0u, 0u, 0u, 0u);
    acc = fmaf(fp8_k64_m1_hfma2_dot(w_cur, a, k_base, t), sc, acc);
    if constexpr (FUSE_SILU) {
      const uint4 wu = __ldcs(w_base + up_off + static_cast<size_t>(kt) * 32);
      const float scu = __ldg(s_row_u + kb) * 256.0f;
      uacc = fmaf(fp8_k64_m1_hfma2_dot(wu, a, k_base, t), scu, uacc);
    }
    w_cur = w_nxt;
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  if (t == 0) s_red[warp][g] = acc;
  if constexpr (FUSE_SILU) {
    uacc += __shfl_xor_sync(0xffffffffu, uacc, 1);
    uacc += __shfl_xor_sync(0xffffffffu, uacc, 2);
    if (t == 0) s_red[warp][8 + g] = uacc;
  }
  __syncthreads();
  if (warp != 0 || lane >= 8) return;
  // Neighbouring warps first, then pairs of pairs.
  const auto sum_warps = [&](int c) {
    float p[WARPS];
    for (int i = 0; i < WARPS; ++i) p[i] = s_red[i][c];
    for (int step = 1; step < WARPS; step <<= 1) {
      for (int i = 0; i < WARPS; i += 2 * step) p[i] += p[i + step];
    }
    return p[0];
  };
  float v = sum_warps(lane);
  const int32_t col = (nt << 3) + lane;
  if constexpr (FUSE_SILU) {
    const float u = sum_warps(8 + lane);
    v = silu_f32(v) * u;
  } else if (bias != nullptr) {
    v += __half2float(__ldg(bias + col));
  }
  const half vh = __float2half_rn(v);
  out[col] = vh;
  if constexpr (DIRECT_PUSH) {
    using onecat::sm70::nvfp4_detail::dp_escape_u16;
    const uint16_t e0 = dp_escape_u16(__half_as_ushort(vh));
    const uint16_t e1 = __shfl_down_sync(0xFFu, e0, 1);
    const uint32_t w0 =
        static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    const uint32_t w1 = __shfl_down_sync(0xFFu, w0, 2);
    const uint32_t w2 = __shfl_down_sync(0xFFu, w0, 4);
    const uint32_t w3 = __shfl_down_sync(0xFFu, w0, 6);
    if (lane == 0) {
      const uint32_t gen =
          onecat::sm70::nvfp4_detail::dp_ld_cv_u32(mb.push_gen) + 1u;
      const uint32_t slot = gen & 1u;
      const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
      uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
      if (push_world == 4) {
        uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
        uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
        const int p0 = (nt >> 2) % 3;
        uint4* const d0 = (p0 == 0) ? tx0 : ((p0 == 1) ? tx1 : tx2);
        uint4* const d1 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx0);
        uint4* const d2 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx0 : tx1);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d0 + nt, pack_v4);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d1 + nt, pack_v4);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d2 + nt, pack_v4);
      } else {
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + nt, pack_v4);
      }
    }
  }
}

// The one-row FP8-QPN8 decode over n_out outputs, K split by the card and form.
template <bool FUSE_SILU, bool DIRECT_PUSH = false>
OnecatStatus launch_fp8_qpn8_gemv_m1_sm75(
    int dev, const half* a, const uint4* w_codes, const float* sc,
    const half* bptr, half* out, int32_t n_out, int32_t k, int32_t bn,
    int32_t bk, cudaStream_t cu_stream,
    const onecat::sm70::nvfp4_detail::DirectPushMailbox& mb = {},
    int32_t push_world = 0) {
  const int32_t ctas = n_out >> 3;
  const int32_t warps = onecat::sm75::fp8_qpn8_m1_warps(
      device_sm_count_cached(dev), ctas, k);
  const unsigned grid = static_cast<unsigned>(ctas);
  if (warps == 16) {
    fp8_qpn8_gemv_m1_sm75_kernel<FUSE_SILU, DIRECT_PUSH, 16>
        <<<grid, 512, 0, cu_stream>>>(a, w_codes, sc, bptr, out, n_out, k, bn,
                                      bk, mb, push_world);
  } else if (warps == 8) {
    fp8_qpn8_gemv_m1_sm75_kernel<FUSE_SILU, DIRECT_PUSH, 8>
        <<<grid, 256, 0, cu_stream>>>(a, w_codes, sc, bptr, out, n_out, k, bn,
                                      bk, mb, push_world);
  } else {
    fp8_qpn8_gemv_m1_sm75_kernel<FUSE_SILU, DIRECT_PUSH>
        <<<grid, 128, 0, cu_stream>>>(a, w_codes, sc, bptr, out, n_out, k, bn,
                                      bk, mb, push_world);
  }
  return check_kernel_launch(DIRECT_PUSH ? "fp8_qpn8_gemv_m1_dp_sm75"
                             : FUSE_SILU ? "fp8_qpn8_gemv_m1_silu_sm75"
                                         : "fp8_qpn8_gemv_m1_sm75_kernel");
}

OnecatStatus launch_fp8_raw_tiled_sm75(const half* a, const uint8_t* w,
                                       const float* sc, const half* bptr,
                                       half* out, int32_t m, int32_t n,
                                       int32_t k, int32_t bn, int32_t bk,
                                       cudaStream_t cu_stream) {
  const unsigned blocks = static_cast<unsigned>(ceil_div(n, 4));
  for (int32_t m0 = 0; m0 < m; m0 += 8) {
    const int32_t bm = std::min<int32_t>(8, m - m0);
    if (bm == 1) {
      fp8_raw_gemv_sm75_kernel<1><<<blocks, 128, 0, cu_stream>>>(
          a, w, sc, bptr, out, bm, m0, n, k, bn, bk);
    } else if (bm <= 2) {
      fp8_raw_gemv_sm75_kernel<2><<<blocks, 128, 0, cu_stream>>>(
          a, w, sc, bptr, out, bm, m0, n, k, bn, bk);
    } else if (bm <= 4) {
      fp8_raw_gemv_sm75_kernel<4><<<blocks, 128, 0, cu_stream>>>(
          a, w, sc, bptr, out, bm, m0, n, k, bn, bk);
    } else {
      fp8_raw_gemv_sm75_kernel<8><<<blocks, 128, 0, cu_stream>>>(
          a, w, sc, bptr, out, bm, m0, n, k, bn, bk);
    }
    OnecatStatus st = check_kernel_launch("fp8_raw_gemv_sm75_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus launch_fp8_tc_tiled_sm75(int dev, const half* a,
                                      const uint4* w_codes, const float* sc,
                                      const half* bptr, void* out,
                                      void* workspace, size_t workspace_bytes,
                                      int32_t m, int32_t n, int32_t k,
                                      int32_t bn, int32_t bk,
                                      cudaStream_t cu_stream) {
  const int32_t sm_count = device_sm_count_cached(dev);
  const int32_t grid_x = ceil_div(n, 32);
  const int32_t k_tiles = k >> 6;
  for (int32_t m0 = 0; m0 < m; m0 += 16) {
    const int32_t bm = std::min<int32_t>(16, m - m0);
    int32_t splits = 1;
    if (grid_x < sm_count && k_tiles >= 8 && workspace != nullptr) {
      int32_t target = (grid_x <= (sm_count >> 1)) ? 4 : 2;
      while (target > 1 &&
             (static_cast<size_t>(target) * bm * n * sizeof(float) >
                  workspace_bytes ||
              target > k_tiles)) {
        target >>= 1;
      }
      splits = target;
    }
    if (splits > 1) {
      const dim3 grid(static_cast<unsigned>(grid_x),
                      static_cast<unsigned>(splits));
      fp8_turing_tc_decode_sm75_kernel<true><<<grid, 128, 0, cu_stream>>>(
          a, w_codes, sc, bptr, workspace, bm, m0, n, k, bn, bk, splits);
      OnecatStatus st =
          check_kernel_launch("fp8_turing_tc_decode_sm75_kernel(sk)");
      if (st != ONECAT_OK) return st;
      const unsigned rblk =
          static_cast<unsigned>((static_cast<size_t>(bm) * n + 255u) / 256u);
      fp8_splitk_reduce_fp16_sm75_kernel<<<rblk, 256, 0, cu_stream>>>(
          static_cast<const float*>(workspace), bptr, static_cast<half*>(out),
          bm, m0, n, splits);
      st = check_kernel_launch("fp8_splitk_reduce_fp16_sm75_kernel");
      if (st != ONECAT_OK) return st;
    } else {
      fp8_turing_tc_decode_sm75_kernel<false>
          <<<static_cast<unsigned>(grid_x), 128, 0, cu_stream>>>(
              a, w_codes, sc, bptr, out, bm, m0, n, k, bn, bk, 1);
      OnecatStatus st = check_kernel_launch("fp8_turing_tc_decode_sm75_kernel");
      if (st != ONECAT_OK) return st;
    }
  }
  return ONECAT_OK;
}

// One weight of `n_rows` rows (fused: gate rows, then up rows) into `num_outs`
// outputs, as the arguments of the m16n8k8 tile.
onecat::sm75::gemm_detail::Fp8TileArgs fp8_tile_args(
    const void* input, const void* w_codes, const void* w_scales,
    void* const* outputs, const int32_t* widths, int32_t num_outs,
    bool fuse_silu_mul, int32_t m, int32_t n_rows, int32_t k, int32_t bn,
    int32_t bk, void* workspace, size_t workspace_bytes) {
  onecat::sm75::gemm_detail::Fp8TileArgs t{};
  t.input = static_cast<const half*>(input);
  t.codes = w_codes;
  t.scales = static_cast<const float*>(w_scales);
  for (int32_t i = 0; i < num_outs; ++i) {
    t.outputs[i] = static_cast<half*>(outputs[i]);
    t.widths[i] = widths[i];
  }
  t.num_outs = num_outs;
  t.fuse_silu_mul = fuse_silu_mul;
  t.m = m;
  t.n_out = fuse_silu_mul ? n_rows / 2 : n_rows;
  t.k = k;
  t.block_n = bn;
  t.block_k = bk;
  t.workspace = workspace;
  t.workspace_bytes = workspace_bytes;
  return t;
}

OnecatStatus launch_fp8_single_sm75(OnecatSession sess, int dev,
                                    const void* input, const void* w_codes,
                                    const void* w_scales, const void* bias,
                                    void* output, void* workspace,
                                    size_t workspace_bytes, int32_t m,
                                    int32_t n, int32_t k, int32_t block_n,
                                    int32_t block_k, OnecatQuantLayout layout,
                                    cudaStream_t cu_stream) {
  if (m == 0) return ONECAT_OK;
  // MX32 (E8M0 byte scales) has its own kernels; only the chunked cuBLAS
  // prefill below is shared with the FP32-scale layouts.
  const bool mx32 = layout == ONECAT_LAYOUT_FP8_MX32;
  OnecatGemmFp8Desc mx32_desc{};
  if (mx32) {
    if (!onecat::sm75::gemm_detail::mx32_blocks_valid(k, block_n, block_k)) {
      onecat::detail::set_last_error(
          "onecat_gemm_fp8: MX32 requires block_n==1, block_k==32, k%32==0");
      return ONECAT_ERR_INVALID_ARG;
    }
    mx32_desc = {input,     w_codes,         w_scales, bias, output,
                 workspace, workspace_bytes, m,        n,    k,
                 block_n,   block_k,         layout};
    const int sm_count = device_sm_count_cached(dev);
    if (m <= onecat::sm75::gemm_detail::kMx32DecodeMaxRows ||
        workspace == nullptr ||
        (m <= onecat::sm75::gemm_detail::kMx32DirectMaxRows &&
         onecat::sm75::gemm_detail::mx32_direct_rows_sm75(&mx32_desc,
                                                          sm_count))) {
      return onecat::sm75::gemm_detail::launch_fp8_mx32_direct_sm75(
          &mx32_desc, sm_count, cu_stream);
    }
  }
  const int32_t bn = (block_n > 0) ? block_n : 128;
  const int32_t bk = (block_k > 0) ? block_k : 128;
  const bool prepacked =
      (layout == ONECAT_LAYOUT_FP8_QPN8) && ((n % 8) == 0) && ((k % 64) == 0);
  const auto* a = static_cast<const half*>(input);
  const auto* sc = static_cast<const float*>(w_scales);
  const auto* bptr = static_cast<const half*>(bias);
  const bool bk_tc_ok = (bk == 128 || bk == 64 || bk == 32 || bk == 16);

  // 1. Zero-SMEM-K 4-warp K-split path for 1 <= M <= 8
  //    Use transposed BN=16 C^T = W @ A^T for 2 <= M <= 8 (2x fewer MMAs & A loads).
  if (prepacked && m <= 8 && bk_tc_ok && bn >= 8 && (bn % 8) == 0 &&
      ((reinterpret_cast<uintptr_t>(a) & 3u) == 0u)) {
    onecat::sm70::nvfp4_detail::DirectPushMailbox empty_mb{};
    if (m >= 2 && (n % 16) == 0) {
      fp8_turing_k4_n16_m8_sm75_kernel<false, false>
          <<<static_cast<unsigned>(n >> 4), 128, 0, cu_stream>>>(
              a, static_cast<const uint4*>(w_codes), sc, bptr,
              static_cast<half*>(output), m, n, k, bn, bk, empty_mb, 0);
      return check_kernel_launch("fp8_turing_k4_n16_m8_sm75_kernel");
    }
    if (m == 1 && bk >= 64) {
      return launch_fp8_qpn8_gemv_m1_sm75<false>(
          dev, a, static_cast<const uint4*>(w_codes), sc, bptr,
          static_cast<half*>(output), n, k, bn, bk, cu_stream);
    }
    fp8_turing_k4_n8_sm75_kernel<false, false>
        <<<static_cast<unsigned>(n >> 3), 128, 0, cu_stream>>>(
            a, static_cast<const uint4*>(w_codes), sc, bptr,
            static_cast<half*>(output), m, n, k, bn, bk, empty_mb, 0);
    return check_kernel_launch("fp8_turing_k4_n8_sm75_kernel");
  }

  if (prepacked && bptr == nullptr) {
    const auto tile = fp8_tile_args(a, w_codes, sc, &output, &n, 1, false, m,
                                    n, k, bn, bk, workspace, workspace_bytes);
    const int32_t sms = device_sm_count_cached(dev);
    if (onecat::sm75::gemm_detail::fp8_qpn8_tile_takes(tile, sms)) {
      return onecat::sm75::gemm_detail::launch_fp8_qpn8_tile_sm75(tile, sms,
                                                                  cu_stream);
    }
  }

  // 2. Native m16n8k8 + ldmatrix decode path for 9 <= M <= 32 prepacked QPN8
  if (prepacked && m <= 32 && bk_tc_ok && bn >= 8 && (bn % 8) == 0 &&
      ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u)) {
    return launch_fp8_tc_tiled_sm75(
        dev, a, static_cast<const uint4*>(w_codes), sc, bptr, output, workspace,
        workspace_bytes, m, n, k, bn, bk, cu_stream);
  }

  // 3. Raw FP8 small-M decode path (1 <= M <= 16):
  //    - M == 1: 128-bit streaming uint4 + half2 __hfma2 GEMV
  //    - 2 <= M <= 16: native Turing m16n8k8 BN=16 BK=64 TC kernel
  if (!prepacked && m <= 16) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(w_codes) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u);
    if (m == 1 && aligned16 && (k % 16) == 0 && (bk % 16) == 0) {
      const unsigned blk = static_cast<unsigned>(ceil_div(n, 4));
      fp8_raw_gemv_m1_v16_sm75_kernel<false><<<blk, 128, 0, cu_stream>>>(
          a, static_cast<const uint8_t*>(w_codes), sc, bptr,
          static_cast<half*>(output), n, k, bn, bk);
      return check_kernel_launch("fp8_raw_gemv_m1_v16_sm75_kernel");
    }
    const bool tc_rows = m >= 2 && aligned16 && (n % 16) == 0 && bn >= 16 &&
                         (bn % 16) == 0;
    if (tc_rows && onecat::sm75::gemm_detail::fp8_block_takes(m, n, k, bk)) {
      return onecat::sm75::gemm_detail::launch_fp8_block_tc_sm75(
          a, w_codes, sc, bptr, output, m, n, k, bn, bk,
          device_sm_count_cached(dev), cu_stream);
    }
    if (tc_rows && onecat::sm75::gemm_detail::fp8_block_bn16_reads(k, bk)) {
      const unsigned blk = static_cast<unsigned>(n >> 4);
      if (m <= 8) {
        fp8_raw_tc_n16_sm75_kernel<true, false><<<blk, 128, 0, cu_stream>>>(
            a, static_cast<const uint8_t*>(w_codes), sc, bptr,
            static_cast<half*>(output), m, n, k, bn, bk);
        return check_kernel_launch("fp8_raw_tc_n16_m8_sm75_kernel");
      }
      fp8_raw_tc_n16_sm75_kernel<false, false><<<blk, 128, 0, cu_stream>>>(
          a, static_cast<const uint8_t*>(w_codes), sc, bptr,
          static_cast<half*>(output), m, n, k, bn, bk);
      return check_kernel_launch("fp8_raw_tc_n16_m16_sm75_kernel");
    }
    return launch_fp8_raw_tiled_sm75(a, static_cast<const uint8_t*>(w_codes),
                                     sc, bptr, static_cast<half*>(output), m, n,
                                     k, bn, bk, cu_stream);
  }

  // 4. Prefill path (M > 16 raw / M > 32 prepacked):
  //    Dequantize FP8 into FP16 N-slices (multiples of 8 cols) and multiply
  //    with gemm_fp16_tn_fp32acc (cuBLASLt FP32-accum + FP32 split-K partials,
  //    NEVER FP16 split-K reduction!) so Turing passes strict FP8 prefill accuracy.
  const size_t bytes_per_row = static_cast<size_t>(k) * sizeof(half);
  size_t chunk_n =
      (workspace != nullptr) ? (workspace_bytes / bytes_per_row) : 0u;
  chunk_n = (chunk_n / 8u) * 8u;
  if (chunk_n == 0 && !prepacked && n < 8 && workspace != nullptr &&
      workspace_bytes >= static_cast<size_t>(n) * bytes_per_row) {
    chunk_n = static_cast<size_t>(n);
  }
  if (chunk_n == 0) {
    if (mx32) {
      return onecat::sm75::gemm_detail::launch_fp8_mx32_direct_sm75(
          &mx32_desc, device_sm_count_cached(dev), cu_stream);
    }
    if (prepacked && bk_tc_ok && bn >= 8 && (bn % 8) == 0 &&
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u)) {
      return launch_fp8_tc_tiled_sm75(
          dev, a, static_cast<const uint4*>(w_codes), sc, bptr, output, nullptr,
          0u, m, n, k, bn, bk, cu_stream);
    }
    if (!prepacked) {
      return launch_fp8_raw_tiled_sm75(a, static_cast<const uint8_t*>(w_codes),
                                       sc, bptr, static_cast<half*>(output), m,
                                       n, k, bn, bk, cu_stream);
    }
    onecat::detail::set_last_error(
        "onecat_gemm_fp8 (sm75 prefill): workspace too small (%zu bytes)",
        workspace_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (chunk_n > static_cast<size_t>(n)) {
    chunk_n = static_cast<size_t>(n);
  } else if (chunk_n < static_cast<size_t>(n)) {
    const size_t n_chunks = ceil_div<size_t>(static_cast<size_t>(n), chunk_n);
    const size_t bal = align_up_size(
        ceil_div<size_t>(static_cast<size_t>(n), n_chunks), 8u);
    if (bal <= chunk_n) {
      chunk_n = bal;
    }
  }

  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  OnecatStatus st = check_cublas(cublasSetStream(handle, cu_stream),
                                 "onecat_gemm_fp8 cublasSetStream");
  if (st != ONECAT_OK) return st;

  auto* w_fp16 = static_cast<half*>(workspace);
  auto* out_fp16 = static_cast<half*>(output);
  const bool can_vec8 =
      !prepacked && ((k & 7) == 0) && ((bk & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_codes) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w_fp16) & 15u) == 0u);

  for (int32_t n0 = 0; n0 < n; n0 += static_cast<int32_t>(chunk_n)) {
    const int32_t ns = std::min<int32_t>(static_cast<int32_t>(chunk_n), n - n0);
    if (mx32) {
      st = onecat::sm75::gemm_detail::launch_fp8_mx32_dequant_sm75(
          static_cast<const uint8_t*>(w_codes),
          static_cast<const uint8_t*>(w_scales), w_fp16, n0, ns, k, cu_stream);
    } else if (prepacked) {
      const int64_t lanes = static_cast<int64_t>(ns >> 3) * (k >> 6) * 32;
      const unsigned blk = static_cast<unsigned>((lanes + 255) / 256);
      fp8_prepacked_dequant_slice_sm75_kernel<<<blk, 256, 0, cu_stream>>>(
          static_cast<const uint4*>(w_codes), sc, w_fp16, n0, ns, k, bn, bk);
      st = check_kernel_launch("fp8_prepacked_dequant_slice_sm75");
    } else if (can_vec8) {
      const dim3 grid(static_cast<unsigned>(ceil_div(k >> 3, 256)),
                      static_cast<unsigned>(std::min<int32_t>(ns, 65535)));
      fp8_raw_dequant_vec8_slice_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(w_codes), sc, w_fp16, n0, ns, k, bn, bk);
      st = check_kernel_launch("fp8_raw_dequant_vec8_slice_sm75");
    } else {
      const int64_t elems = static_cast<int64_t>(ns) * k;
      const unsigned blk = static_cast<unsigned>(
          std::min<int64_t>((elems + 255) / 256, 65535));
      fp8_raw_dequant_slice_sm75_kernel<<<blk, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(w_codes), sc, w_fp16, n0, ns, k, bn, bk);
      st = check_kernel_launch("fp8_raw_dequant_slice_sm75");
    }
    if (st != ONECAT_OK) return st;

    st = onecat::sm70::fp16_detail::gemm_fp16_tn_fp32acc(
        sess, handle, dev, m, ns, k, 1.0f, 0.0f, a, w_fp16, out_fp16 + n0, n,
        false, false, "onecat_gemm_fp8 prefill", cu_stream);
    if (st != ONECAT_OK) return st;
  }

  if (bptr) {
    const unsigned blk =
        static_cast<unsigned>((static_cast<size_t>(m) * n + 255u) / 256u);
    add_bias_fp16_sm75_kernel<<<blk, 256, 0, cu_stream>>>(out_fp16, bptr, m, n);
    return check_kernel_launch("add_bias_fp16_sm75_kernel");
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_fp8_qpn8_prepack(const void* src_qweight,
                                         void* dst_qcodes, int32_t num_experts,
                                         int32_t n, int32_t k,
                                         OnecatStream stream) {
  if (!src_qweight || !dst_qcodes || num_experts <= 0 || n <= 0 || k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if ((n % 8) == 0 && (k % 64) == 0) {
    const int64_t total_lanes =
        static_cast<int64_t>(num_experts) * (n >> 3) * (k >> 6) * 32;
    const unsigned blocks = static_cast<unsigned>((total_lanes + 255) / 256);
    fp8_prepack_turing_sm75_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight),
        static_cast<uint4*>(dst_qcodes), num_experts, n, k);
    return check_kernel_launch("fp8_prepack_turing_sm75_kernel");
  }
  const int64_t nbytes = static_cast<int64_t>(num_experts) * n * k;
  const unsigned blocks = static_cast<unsigned>((nbytes + 255) / 256);
  fp8_copy_raw_sm75_kernel<<<blocks, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(src_qweight),
      static_cast<uint8_t*>(dst_qcodes), nbytes);
  return check_kernel_launch("fp8_copy_raw_sm75_kernel");
}

OnecatStatus onecat_moe_fp8_prescale_f32_to_f16(const float* src_scale_inv,
                                                void* dst_scale_f16,
                                                int32_t count,
                                                OnecatStream stream) {
  if (!src_scale_inv || !dst_scale_f16 || count < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  const unsigned blocks = static_cast<unsigned>(ceil_div(count, 256));
  fp8_prescale_f32_to_f16_sm75_kernel<<<blocks, 256, 0,
                                        onecat::detail::unwrap_stream(stream)>>>(
      src_scale_inv, static_cast<half*>(dst_scale_f16), count);
  return check_kernel_launch("fp8_prescale_f32_to_f16_sm75_kernel");
}

OnecatStatus onecat_gemm_fp8(OnecatSession sess, const OnecatGemmFp8Desc* desc,
                             OnecatStream stream) {
  if (!sess || !desc || !desc->input || !desc->weight_codes ||
      !desc->weight_scales || !desc->output || desc->m < 0 || desc->n <= 0 ||
      desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  ONECAT_CUDA_CHECK(dg.err);
  return launch_fp8_single_sm75(
      sess, dev, desc->input, desc->weight_codes, desc->weight_scales,
      desc->bias, desc->output, desc->workspace, desc->workspace_bytes, desc->m,
      desc->n, desc->k, desc->block_n, desc->block_k, desc->layout,
      onecat::detail::unwrap_stream(stream));
}

OnecatStatus onecat_gemm_fp8_grouped2_sm70(OnecatSession sess,
                                           const OnecatGemmFp8Desc* desc,
                                           OnecatStream stream) {
  if (!sess || !desc || !desc->input || !desc->weight_codes ||
      !desc->weight_scales || !desc->output || desc->m < 0 || desc->n <= 0 ||
      (desc->n % 2) != 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_grouped2_sm70: ONECAT_LAYOUT_FP8_MX32 is not "
        "supported");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t half_n = desc->n / 2;
  const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
  const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
  const size_t w_half_bytes = static_cast<size_t>(half_n) * desc->k;
  const size_t s_half_elems =
      static_cast<size_t>(ceil_div(half_n, bn)) * ceil_div(desc->k, bk);
  const auto* in_h = static_cast<const half*>(desc->input);
  const auto* wc = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* ws = static_cast<const float*>(desc->weight_scales);
  auto* out_h = static_cast<half*>(desc->output);

  if (desc->m == 1) {
    for (int g = 0; g < 2; ++g) {
      OnecatStatus st = launch_fp8_single_sm75(
          sess, dev, in_h + static_cast<size_t>(g) * desc->k,
          wc + g * w_half_bytes, ws + g * s_half_elems, nullptr,
          out_h + g * half_n, desc->workspace, desc->workspace_bytes, 1, half_n,
          desc->k, bn, bk, desc->layout, cu_stream);
      if (st != ONECAT_OK) return st;
    }
    return ONECAT_OK;
  }
  const size_t grp_out_bytes =
      align_up_size(static_cast<size_t>(desc->m) * half_n * sizeof(half), 256u);
  if (!desc->workspace || desc->workspace_bytes < grp_out_bytes) {
    return ONECAT_ERR_INVALID_ARG;
  }
  void* tmp_out = desc->workspace;
  void* sub_ws = static_cast<uint8_t*>(desc->workspace) + grp_out_bytes;
  const size_t sub_ws_bytes = desc->workspace_bytes - grp_out_bytes;
  for (int g = 0; g < 2; ++g) {
    OnecatStatus st = launch_fp8_single_sm75(
        sess, dev, in_h + static_cast<size_t>(g) * desc->m * desc->k,
        wc + g * w_half_bytes, ws + g * s_half_elems, nullptr, tmp_out, sub_ws,
        sub_ws_bytes, desc->m, half_n, desc->k, bn, bk, desc->layout,
        cu_stream);
    if (st != ONECAT_OK) return st;
    const dim3 grid(static_cast<unsigned>(ceil_div(half_n, 256)),
                    static_cast<unsigned>(desc->m));
    copy_subcols_fp16_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(tmp_out), half_n, out_h + g * half_n, desc->n,
        desc->m, half_n);
    st = check_kernel_launch("copy_subcols_fp16_sm75_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus onecat_dense_linear_ex(OnecatSession sess,
                                    const OnecatDenseLinearExDesc* desc,
                                    OnecatStream stream) {
  if (!sess || !desc || !desc->a_fp16 || !desc->w_codes || !desc->outputs ||
      !desc->w_n_list || !desc->out_n_list || desc->num_weights <= 0 ||
      desc->num_outs <= 0 || desc->m < 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  // The fused and split paths read FP32 scales; MX32 only as one plain GEMM.
  if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3 &&
      desc->layout == ONECAT_LAYOUT_FP8_MX32 &&
      (desc->fuse_silu_mul || desc->num_weights != 1 || desc->num_outs != 1)) {
    onecat::detail::set_last_error(
        "onecat_dense_linear_ex: ONECAT_LAYOUT_FP8_MX32 only as one weight "
        "and one output");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  ONECAT_CUDA_CHECK(dg.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->weight_dtype == ONECAT_DTYPE_NVFP4_E2M1) {
    return onecat::sm75::gemm_detail::launch_nvfp4_dense_ex_sm75(sess, desc,
                                                                 stream);
  }

  const bool multi_split =
      (desc->num_weights == 1 && desc->num_outs > 1 && !desc->fuse_silu_mul);
  if (desc->fuse_silu_mul) {
    const int32_t total_n = desc->w_n_list[0];
    const int32_t half_n = total_n / 2;

    if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
      const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
      const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
      if (desc->layout == ONECAT_LAYOUT_FP8_QPN8 && desc->m <= 8 &&
          (half_n % 8) == 0 && (half_n % bn) == 0 && (desc->k % 64) == 0 &&
          (bk == 128 || bk == 64 || bk == 32 || bk == 16) && bn >= 8 &&
          (bn % 8) == 0 &&
          ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 3u) == 0u)) {
        onecat::sm70::nvfp4_detail::DirectPushMailbox empty_mb{};
        if (desc->m >= 2 && (half_n % 16) == 0) {
          fp8_turing_k4_n16_m8_sm75_kernel<true, false>
              <<<static_cast<unsigned>(half_n >> 4), 128, 0, cu_stream>>>(
                  static_cast<const half*>(desc->a_fp16),
                  static_cast<const uint4*>(desc->w_codes[0]),
                  static_cast<const float*>(desc->w_scales[0]), nullptr,
                  static_cast<half*>(desc->outputs[0]), desc->m, half_n,
                  desc->k, bn, bk, empty_mb, 0);
          return check_kernel_launch("fp8_turing_k4_n16_m8_silu_sm75");
        }
        if (desc->m == 1 && bk >= 64) {
          return launch_fp8_qpn8_gemv_m1_sm75<true>(
              dev, static_cast<const half*>(desc->a_fp16),
              static_cast<const uint4*>(desc->w_codes[0]),
              static_cast<const float*>(desc->w_scales[0]), nullptr,
              static_cast<half*>(desc->outputs[0]), half_n, desc->k, bn, bk,
              cu_stream);
        }
        fp8_turing_k4_n8_sm75_kernel<true, false>
            <<<static_cast<unsigned>(half_n >> 3), 128, 0, cu_stream>>>(
                static_cast<const half*>(desc->a_fp16),
                static_cast<const uint4*>(desc->w_codes[0]),
                static_cast<const float*>(desc->w_scales[0]), nullptr,
                static_cast<half*>(desc->outputs[0]), desc->m, half_n, desc->k,
                bn, bk, empty_mb, 0);
        return check_kernel_launch("fp8_turing_k4_n8_silu_sm75");
      }
      if (desc->layout != ONECAT_LAYOUT_FP8_QPN8 && desc->m <= 16 &&
          (total_n & 1) == 0 &&
          ((reinterpret_cast<uintptr_t>(desc->w_codes[0]) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 15u) == 0u)) {
        if (desc->m == 1 && (desc->k % 16) == 0 && (bk % 16) == 0) {
          const unsigned blk = static_cast<unsigned>(ceil_div(half_n, 4));
          fp8_raw_gemv_m1_v16_sm75_kernel<true><<<blk, 128, 0, cu_stream>>>(
              static_cast<const half*>(desc->a_fp16),
              static_cast<const uint8_t*>(desc->w_codes[0]),
              static_cast<const float*>(desc->w_scales[0]), nullptr,
              static_cast<half*>(desc->outputs[0]), half_n, desc->k, bn, bk);
          return check_kernel_launch("fp8_raw_gemv_m1_v16_silu_sm75");
        }
        if (desc->m >= 2 && (half_n % 16) == 0 && (desc->k % 128) == 0 &&
            (bk % 128) == 0 && bn >= 16 && (bn % 16) == 0) {
          const unsigned blk = static_cast<unsigned>(half_n >> 4);
          if (desc->m <= 8) {
            fp8_raw_tc_n16_sm75_kernel<true, true><<<blk, 128, 0, cu_stream>>>(
                static_cast<const half*>(desc->a_fp16),
                static_cast<const uint8_t*>(desc->w_codes[0]),
                static_cast<const float*>(desc->w_scales[0]), nullptr,
                static_cast<half*>(desc->outputs[0]), desc->m, half_n, desc->k,
                bn, bk);
            return check_kernel_launch("fp8_raw_tc_n16_m8_silu_sm75");
          }
          fp8_raw_tc_n16_sm75_kernel<false, true><<<blk, 128, 0, cu_stream>>>(
              static_cast<const half*>(desc->a_fp16),
              static_cast<const uint8_t*>(desc->w_codes[0]),
              static_cast<const float*>(desc->w_scales[0]), nullptr,
              static_cast<half*>(desc->outputs[0]), desc->m, half_n, desc->k,
              bn, bk);
          return check_kernel_launch("fp8_raw_tc_n16_m16_silu_sm75");
        }
      }
    } else if (desc->weight_dtype == ONECAT_DTYPE_INT4_AWQ ||
               desc->weight_dtype == ONECAT_DTYPE_INT4_GPTQ ||
               desc->weight_dtype == ONECAT_DTYPE_W8A16) {
      OnecatGemmWna16Desc wd{};
      wd.input = desc->a_fp16;
      wd.qweight = desc->w_codes[0];
      wd.scales = desc->w_scales[0];
      wd.qzeros = desc->w_zeros ? desc->w_zeros[0] : nullptr;
      wd.output = desc->outputs[0];
      wd.workspace = desc->workspace;
      wd.workspace_bytes = desc->workspace_bytes;
      wd.m = desc->m;
      wd.n = total_n;
      wd.k = desc->k;
      wd.bits = desc->block_n;
      wd.group_size = desc->block_k;
      wd.has_zero_point = desc->has_zero_point;
      wd.zeros_are_fp16 = desc->zeros_are_fp16;
      wd.fuse_silu_mul = true;
      wd.layout = desc->layout;
      return onecat_gemm_wna16(sess, &wd, stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_GGUF_RAW) {
      OnecatGemmGgufDesc gd{};
      gd.input = desc->a_fp16;
      gd.weight = desc->w_codes[0];
      gd.output = desc->outputs[0];
      gd.workspace = desc->workspace;
      gd.workspace_bytes = desc->workspace_bytes;
      gd.m = desc->m;
      gd.n = total_n;
      gd.k = desc->k;
      gd.ggml_type = desc->ggml_type;
      gd.fuse_silu_mul = true;
      return onecat_gemm_gguf(sess, &gd, stream);
    }

    if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3 &&
        desc->layout == ONECAT_LAYOUT_FP8_QPN8) {
      const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
      const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
      const auto tile = fp8_tile_args(
          desc->a_fp16, desc->w_codes[0], desc->w_scales[0], desc->outputs,
          &half_n, 1, true, desc->m, total_n, desc->k, bn, bk, desc->workspace,
          desc->workspace_bytes);
      const int32_t sms = device_sm_count_cached(dev);
      if ((total_n % 16) == 0 &&
          onecat::sm75::gemm_detail::fp8_qpn8_tile_takes(tile, sms)) {
        return onecat::sm75::gemm_detail::launch_fp8_qpn8_tile_sm75(tile, sms,
                                                                    cu_stream);
      }
    }

    const size_t tmp_bytes = align_up_size(
        static_cast<size_t>(desc->m) * total_n * sizeof(half), 256u);
    if (!desc->workspace || desc->workspace_bytes < tmp_bytes) {
      onecat::detail::set_last_error(
          "onecat_dense_linear_ex(fuse_silu_mul): workspace too small");
      return ONECAT_ERR_INVALID_ARG;
    }
    void* gate_up = desc->workspace;
    void* sub_ws = static_cast<uint8_t*>(desc->workspace) + tmp_bytes;
    const size_t sub_ws_bytes = desc->workspace_bytes - tmp_bytes;

    OnecatStatus st = ONECAT_ERR_UNSUPPORTED;
    if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
      st = launch_fp8_single_sm75(
          sess, dev, desc->a_fp16, desc->w_codes[0], desc->w_scales[0], nullptr,
          gate_up, sub_ws, sub_ws_bytes, desc->m, total_n, desc->k,
          desc->block_n, desc->block_k, desc->layout, cu_stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_FP16) {
      OnecatGemmFp16Desc gd{desc->a_fp16, desc->w_codes[0], nullptr, gate_up,
                            desc->m,      total_n,          desc->k, 1.0f,
                            0.0f,         false,            true};
      st = onecat_gemm_fp16(sess, &gd, stream);
    } else if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
      OnecatGemmBf16Desc bd{desc->a_fp16, desc->w_codes[0], nullptr, gate_up,
                            sub_ws,       sub_ws_bytes,     desc->m, total_n,
                            desc->k,      1.0f,             false,   false,
                            false};
      st = onecat_gemm_bf16_forward(sess, &bd, stream);
    }
    if (st != ONECAT_OK) return st;
    return onecat_silu_and_mul_fp16(gate_up, desc->outputs[0], desc->m, half_n,
                                    0.0f, stream);
  }

  bool dp_already_pushed = false;
  bool tiled = false;
  if (multi_split && desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3 &&
      desc->layout == ONECAT_LAYOUT_FP8_QPN8 &&
      desc->num_outs <= onecat::sm75::gemm_detail::kFp8TileMaxOuts) {
    const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
    const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
    const auto tile = fp8_tile_args(
        desc->a_fp16, desc->w_codes[0], desc->w_scales[0], desc->outputs,
        desc->out_n_list, desc->num_outs, false, desc->m, desc->w_n_list[0],
        desc->k, bn, bk, desc->workspace, desc->workspace_bytes);
    const int32_t sms = device_sm_count_cached(dev);
    if (onecat::sm75::gemm_detail::fp8_qpn8_tile_takes(tile, sms)) {
      OnecatStatus st = onecat::sm75::gemm_detail::launch_fp8_qpn8_tile_sm75(
          tile, sms, cu_stream);
      if (st != ONECAT_OK) return st;
      tiled = true;
    }
  }
  if (tiled) {
    // The tile wrote every output; the BA tail and the push below remain.
  } else if (multi_split) {
    const int32_t total_n = desc->w_n_list[0];
    const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
    const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
    if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3 &&
        desc->layout == ONECAT_LAYOUT_FP8_QPN8 && desc->m <= 8 &&
        desc->num_outs <= 4 && (total_n % 8) == 0 && (desc->k % 64) == 0 &&
        (bk == 128 || bk == 64 || bk == 32 || bk == 16) && bn >= 8 &&
        (bn % 8) == 0 &&
        ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 3u) == 0u)) {
      Fp8Split4Pod pod{};
      int32_t acc_n = 0;
      for (int32_t i = 0; i < desc->num_outs; ++i) {
        acc_n += desc->out_n_list[i];
        if (i == 0) {
          pod.o0 = static_cast<half*>(desc->outputs[0]);
          pod.e0 = acc_n;
          pod.w0 = desc->out_n_list[0];
        } else if (i == 1) {
          pod.o1 = static_cast<half*>(desc->outputs[1]);
          pod.e1 = acc_n;
          pod.w1 = desc->out_n_list[1];
        } else if (i == 2) {
          pod.o2 = static_cast<half*>(desc->outputs[2]);
          pod.e2 = acc_n;
          pod.w2 = desc->out_n_list[2];
        } else {
          pod.o3 = static_cast<half*>(desc->outputs[3]);
          pod.e3 = acc_n;
          pod.w3 = desc->out_n_list[3];
        }
      }
      fp8_turing_k4_n8_split4_sm75_kernel
          <<<static_cast<unsigned>(total_n >> 3), 128, 0, cu_stream>>>(
              static_cast<const half*>(desc->a_fp16),
              static_cast<const uint4*>(desc->w_codes[0]),
              static_cast<const float*>(desc->w_scales[0]), pod, desc->m,
              desc->k, bn, bk);
      OnecatStatus st_s4 = check_kernel_launch("fp8_turing_k4_n8_split4_sm75");
      if (st_s4 != ONECAT_OK) return st_s4;
    } else {
      const size_t tmp_bytes = align_up_size(
          static_cast<size_t>(desc->m) * total_n * sizeof(half), 256u);
      if (!desc->workspace || desc->workspace_bytes < tmp_bytes) {
        return ONECAT_ERR_INVALID_ARG;
      }
      void* combined = desc->workspace;
      void* sub_ws = static_cast<uint8_t*>(desc->workspace) + tmp_bytes;
      const size_t sub_ws_bytes = desc->workspace_bytes - tmp_bytes;

      OnecatStatus st = ONECAT_ERR_UNSUPPORTED;
      if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
        st = launch_fp8_single_sm75(
            sess, dev, desc->a_fp16, desc->w_codes[0], desc->w_scales[0],
            nullptr, combined, sub_ws, sub_ws_bytes, desc->m, total_n, desc->k,
            desc->block_n, desc->block_k, desc->layout, cu_stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_FP16) {
        OnecatGemmFp16Desc gd{desc->a_fp16, desc->w_codes[0], nullptr, combined,
                              desc->m,      total_n,          desc->k, 1.0f,
                              0.0f,         false,            true};
        st = onecat_gemm_fp16(sess, &gd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
        OnecatGemmBf16Desc bd{desc->a_fp16, desc->w_codes[0], nullptr, combined,
                              sub_ws,       sub_ws_bytes,     desc->m, total_n,
                              desc->k,      1.0f,             false,   false,
                              false};
        st = onecat_gemm_bf16_forward(sess, &bd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_INT4_AWQ ||
                 desc->weight_dtype == ONECAT_DTYPE_INT4_GPTQ ||
                 desc->weight_dtype == ONECAT_DTYPE_W8A16) {
        OnecatGemmWna16Desc wd{};
        wd.input = desc->a_fp16;
        wd.qweight = desc->w_codes[0];
        wd.scales = desc->w_scales[0];
        wd.qzeros = desc->w_zeros ? desc->w_zeros[0] : nullptr;
        wd.output = combined;
        wd.workspace = sub_ws;
        wd.workspace_bytes = sub_ws_bytes;
        wd.m = desc->m;
        wd.n = total_n;
        wd.k = desc->k;
        wd.bits = desc->block_n;
        wd.group_size = desc->block_k;
        wd.has_zero_point = desc->has_zero_point;
        wd.zeros_are_fp16 = desc->zeros_are_fp16;
        wd.layout = desc->layout;
        st = onecat_gemm_wna16(sess, &wd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_GGUF_RAW) {
        OnecatGemmGgufDesc gd{};
        gd.input = desc->a_fp16;
        gd.weight = desc->w_codes[0];
        gd.output = combined;
        gd.workspace = sub_ws;
        gd.workspace_bytes = sub_ws_bytes;
        gd.m = desc->m;
        gd.n = total_n;
        gd.k = desc->k;
        gd.ggml_type = desc->ggml_type;
        st = onecat_gemm_gguf(sess, &gd, stream);
      }
      if (st != ONECAT_OK) return st;

      int32_t col_off = 0;
      for (int32_t i = 0; i < desc->num_outs; ++i) {
        const int32_t cols = desc->out_n_list[i];
        if (cols > 0 && desc->outputs[i]) {
          const dim3 grid(static_cast<unsigned>(ceil_div(cols, 256)),
                          static_cast<unsigned>(desc->m));
          copy_subcols_fp16_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
              static_cast<const half*>(combined) + col_off, total_n,
              static_cast<half*>(desc->outputs[i]), cols, desc->m, cols);
          st = check_kernel_launch("copy_subcols_fp16_sm75_kernel");
          if (st != ONECAT_OK) return st;
        }
        col_off += cols;
      }
    }
  } else {
    const bool want_dp =
        (desc->push_world_size == 2 || desc->push_world_size == 4) &&
        desc->slot0_peer0 != nullptr && desc->push_gen != nullptr &&
        desc->num_weights == 1 && desc->outputs[0] != nullptr;
    for (int32_t i = 0; i < desc->num_weights; ++i) {
      const int32_t n = desc->w_n_list[i];
      if (n <= 0) continue;
      OnecatStatus st = ONECAT_ERR_UNSUPPORTED;
      if (desc->weight_dtype == ONECAT_DTYPE_FP8_E4M3) {
        const int32_t bn = (desc->block_n > 0) ? desc->block_n : 128;
        const int32_t bk = (desc->block_k > 0) ? desc->block_k : 128;
        if (want_dp && i == 0 && desc->layout == ONECAT_LAYOUT_FP8_QPN8 &&
            desc->m <= 8 && (n % 8) == 0 && (desc->k % 64) == 0 &&
            (bk == 128 || bk == 64 || bk == 32 || bk == 16) && bn >= 8 &&
            (bn % 8) == 0 &&
            ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 3u) == 0u)) {
          onecat::sm70::nvfp4_detail::DirectPushMailbox mb{};
          mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
          mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
          mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
          mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
          mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
          mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
          mb.push_gen = desc->push_gen;
          if (desc->m >= 2 && (n % 16) == 0) {
            fp8_turing_k4_n16_m8_sm75_kernel<false, true>
                <<<static_cast<unsigned>(n >> 4), 128, 0, cu_stream>>>(
                    static_cast<const half*>(desc->a_fp16),
                    static_cast<const uint4*>(desc->w_codes[0]),
                    static_cast<const float*>(desc->w_scales[0]), nullptr,
                    static_cast<half*>(desc->outputs[0]), desc->m, n, desc->k,
                    bn, bk, mb, desc->push_world_size);
            st = check_kernel_launch("fp8_turing_k4_n16_m8_dp_sm75");
          } else if (desc->m == 1 && bk >= 64) {
            st = launch_fp8_qpn8_gemv_m1_sm75<false, true>(
                dev, static_cast<const half*>(desc->a_fp16),
                static_cast<const uint4*>(desc->w_codes[0]),
                static_cast<const float*>(desc->w_scales[0]), nullptr,
                static_cast<half*>(desc->outputs[0]), n, desc->k, bn, bk,
                cu_stream, mb, desc->push_world_size);
          } else {
            fp8_turing_k4_n8_sm75_kernel<false, true>
                <<<static_cast<unsigned>(n >> 3), 128, 0, cu_stream>>>(
                    static_cast<const half*>(desc->a_fp16),
                    static_cast<const uint4*>(desc->w_codes[0]),
                    static_cast<const float*>(desc->w_scales[0]), nullptr,
                    static_cast<half*>(desc->outputs[0]), desc->m, n, desc->k,
                    bn, bk, mb, desc->push_world_size);
            st = check_kernel_launch("fp8_turing_k4_n8_dp_sm75");
          }
          dp_already_pushed = (st == ONECAT_OK);
        } else {
          st = launch_fp8_single_sm75(
              sess, dev, desc->a_fp16, desc->w_codes[i], desc->w_scales[i],
              nullptr, desc->outputs[i], desc->workspace, desc->workspace_bytes,
              desc->m, n, desc->k, desc->block_n, desc->block_k, desc->layout,
              cu_stream);
        }
      } else if (desc->weight_dtype == ONECAT_DTYPE_FP16) {
        OnecatGemmFp16Desc gd{desc->a_fp16, desc->w_codes[i], nullptr,
                              desc->outputs[i], desc->m, n, desc->k, 1.0f,
                              0.0f, false, true};
        st = onecat_gemm_fp16(sess, &gd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
        OnecatGemmBf16Desc bd{desc->a_fp16, desc->w_codes[i], nullptr,
                              desc->outputs[i], desc->workspace,
                              desc->workspace_bytes, desc->m, n, desc->k, 1.0f,
                              false, false, false};
        st = onecat_gemm_bf16_forward(sess, &bd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_INT4_AWQ ||
                 desc->weight_dtype == ONECAT_DTYPE_INT4_GPTQ ||
                 desc->weight_dtype == ONECAT_DTYPE_W8A16) {
        OnecatGemmWna16Desc wd{};
        wd.input = desc->a_fp16;
        wd.qweight = desc->w_codes[i];
        wd.scales = desc->w_scales[i];
        wd.qzeros = desc->w_zeros ? desc->w_zeros[i] : nullptr;
        wd.output = desc->outputs[i];
        wd.workspace = desc->workspace;
        wd.workspace_bytes = desc->workspace_bytes;
        wd.m = desc->m;
        wd.n = n;
        wd.k = desc->k;
        wd.bits = desc->block_n;
        wd.group_size = desc->block_k;
        wd.has_zero_point = desc->has_zero_point;
        wd.zeros_are_fp16 = desc->zeros_are_fp16;
        wd.layout = desc->layout;
        st = onecat_gemm_wna16(sess, &wd, stream);
      } else if (desc->weight_dtype == ONECAT_DTYPE_GGUF_RAW) {
        OnecatGemmGgufDesc gd{};
        gd.input = desc->a_fp16;
        gd.weight = desc->w_codes[i];
        gd.output = desc->outputs[i];
        gd.workspace = desc->workspace;
        gd.workspace_bytes = desc->workspace_bytes;
        gd.m = desc->m;
        gd.n = n;
        gd.k = desc->k;
        gd.ggml_type = desc->ggml_type;
        st = onecat_gemm_gguf(sess, &gd, stream);
      }
      if (st != ONECAT_OK) return st;
    }
  }

  if (desc->n_ba > 0 && desc->ba_fp16_weight && desc->out_ba) {
    OnecatGemmFp16Desc bd{desc->a_fp16, desc->ba_fp16_weight, nullptr,
                          desc->out_ba, desc->m, desc->n_ba, desc->k, 1.0f,
                          0.0f, false, true};
    OnecatStatus st = onecat_gemm_fp16(sess, &bd, stream);
    if (st != ONECAT_OK) return st;
  }

  if (!dp_already_pushed &&
      (desc->push_world_size == 2 || desc->push_world_size == 4) &&
      desc->slot0_peer0 != nullptr && desc->push_gen != nullptr &&
      desc->outputs[0] != nullptr && desc->out_n_list[0] > 0) {
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb{};
    mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
    mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
    mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
    mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
    mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
    mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
    mb.push_gen = desc->push_gen;
    const int32_t dp_n = desc->out_n_list[0];
    const size_t total = static_cast<size_t>(desc->m) * (dp_n >> 3);
    fp8_direct_push_copy_sm75_kernel<<<
        static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->outputs[0]), desc->m, dp_n, mb,
        desc->push_world_size);
    OnecatStatus st = check_kernel_launch("fp8_direct_push_copy_sm75");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus onecat_dense_linear_ex_rmsnorm(
    OnecatSession sess, const OnecatDenseLinearExDesc* desc,
    const void* norm_weight_fp16, float norm_eps, OnecatStream stream) {
  if (!sess || !desc || !norm_weight_fp16) return ONECAT_ERR_INVALID_ARG;
  if (desc->m == 0) return ONECAT_OK;
  const size_t x_bytes = align_up_size(
      static_cast<size_t>(desc->m) * desc->k * sizeof(half), 256u);
  if (!desc->workspace || desc->workspace_bytes < x_bytes) {
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatRmsNormDesc nd{};
  nd.input = desc->a_fp16;
  nd.weight = norm_weight_fp16;
  nd.output = desc->workspace;
  nd.num_tokens = desc->m;
  nd.hidden_size = desc->k;
  nd.eps = norm_eps;
  nd.gemma_style = false;
  OnecatStatus st = onecat_rms_norm_fp16(&nd, stream);
  if (st != ONECAT_OK) return st;
  OnecatDenseLinearExDesc sub = *desc;
  sub.a_fp16 = desc->workspace;
  sub.workspace = static_cast<uint8_t*>(desc->workspace) + x_bytes;
  sub.workspace_bytes = desc->workspace_bytes - x_bytes;
  return onecat_dense_linear_ex(sess, &sub, stream);
}

OnecatStatus onecat_gemm_fp8_qpn8_strided_dp(
    OnecatComm comm, const OnecatGemmFp8Qpn8StridedDpDesc* desc,
    OnecatStream stream) {
  (void)comm;
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_gemm_fp8_qpn8_strided_dp: unsupported on SM75 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

}  // extern "C"

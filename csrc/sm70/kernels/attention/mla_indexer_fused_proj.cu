// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: HMMA884 Fused 80-CTA Split-K Indexer
// wk (FP8 row-major [128, 6144]) + weights_proj (FP16 [32, 6144]) (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "kernels/common/sm70_common.cuh"
#include "onecat/ops_attention_mla.h"

#include <cstdint>
#include <cstring>

namespace {

static __device__ __forceinline__ uint32_t idx_h2_u32(half2 h) {
  uint32_t u;
  memcpy(&u, &h, sizeof(u));
  return u;
}

template <int RowTiles>
__global__ __launch_bounds__(256, 3)
void fused_idx_wk_wproj_hmma_splitk_kernel(
    const half* __restrict__ normed_fp16,
    const uint8_t* __restrict__ wk_fp8_codes,
    const half* __restrict__ wproj_fp16,
    float* __restrict__ part_f32,
    int m, int k) {
  constexpr int kWarps = 8;
  constexpr int kCols = 8;
  __shared__ float s_part[kWarps][RowTiles * 8 * kCols];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int n_tile = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int k_chunk = k >> 2;
  const int k_beg = sk * k_chunk;

  const int local_rc = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int kslice = warp * 4 + qp;
  const int ks_off = k_beg + kslice * 48;

  const half* a0_ptr =
      (local_rc < m)
          ? (normed_fp16 + static_cast<size_t>(local_rc) * k + ks_off)
          : nullptr;
  const half* a1_ptr =
      (RowTiles == 2 && (8 + local_rc) < m)
          ? (normed_fp16 + static_cast<size_t>(8 + local_rc) * k + ks_off)
          : nullptr;

  onecat::sm70::MmaAcc8 t0, t1;
  t0.zero();
  t1.zero();

  if (n_tile < 16) {
    const int col = n_tile * 8 + local_rc;
    const uint2* w_u2 = reinterpret_cast<const uint2*>(
        wk_fp8_codes + static_cast<size_t>(col) * k + ks_off);
#pragma unroll
    for (int g = 0; g < 6; ++g) {
      const uint2 q = __ldcs(w_u2 + g);
      half2 h0, h1, h2, h3;
      onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.x, h0, h1);
      onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.y, h2, h3);
      const uint32_t b0 = idx_h2_u32(h0);
      const uint32_t b1 = idx_h2_u32(h1);
      const uint32_t b2 = idx_h2_u32(h2);
      const uint32_t b3 = idx_h2_u32(h3);
      const uint4 a0v =
          (a0_ptr != nullptr)
              ? __ldg(reinterpret_cast<const uint4*>(a0_ptr + g * 8))
              : make_uint4(0u, 0u, 0u, 0u);
      t0.mma(a0v.x, a0v.y, b0, b1);
      t0.mma(a0v.z, a0v.w, b2, b3);
      if constexpr (RowTiles == 2) {
        const uint4 a1v =
            (a1_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(a1_ptr + g * 8))
                : make_uint4(0u, 0u, 0u, 0u);
        t1.mma(a1v.x, a1v.y, b0, b1);
        t1.mma(a1v.z, a1v.w, b2, b3);
      }
    }
  } else {
    const int col = (n_tile - 16) * 8 + local_rc;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        wproj_fp16 + static_cast<size_t>(col) * k + ks_off);
#pragma unroll
    for (int g = 0; g < 6; ++g) {
      const uint4 wv = __ldcs(w_u4 + g);
      const uint4 a0v =
          (a0_ptr != nullptr)
              ? __ldg(reinterpret_cast<const uint4*>(a0_ptr + g * 8))
              : make_uint4(0u, 0u, 0u, 0u);
      t0.mma(a0v.x, a0v.y, wv.x, wv.y);
      t0.mma(a0v.z, a0v.w, wv.z, wv.w);
      if constexpr (RowTiles == 2) {
        const uint4 a1v =
            (a1_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(a1_ptr + g * 8))
                : make_uint4(0u, 0u, 0u, 0u);
        t1.mma(a1v.x, a1v.y, wv.x, wv.y);
        t1.mma(a1v.z, a1v.w, wv.z, wv.w);
      }
    }
  }

  auto qp_red = [](onecat::sm70::MmaAcc8& a) {
    auto r = [](float v) {
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      return v;
    };
    a.v0 = r(a.v0);
    a.v1 = r(a.v1);
    a.v2 = r(a.v2);
    a.v3 = r(a.v3);
    a.v4 = r(a.v4);
    a.v5 = r(a.v5);
    a.v6 = r(a.v6);
    a.v7 = r(a.v7);
  };
  qp_red(t0);
  if constexpr (RowTiles == 2) qp_red(t1);

  if (qp == 0) {
    const int r_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int c_base = ((lane >> 1) & 1) << 1;
    auto st8 = [&](float* dst, int roff, const onecat::sm70::MmaAcc8& a) {
      dst[(roff + r_base + 0) * 8 + c_base + 0] = a.v0;
      dst[(roff + r_base + 0) * 8 + c_base + 1] = a.v1;
      dst[(roff + r_base + 2) * 8 + c_base + 0] = a.v2;
      dst[(roff + r_base + 2) * 8 + c_base + 1] = a.v3;
      dst[(roff + r_base + 0) * 8 + c_base + 4] = a.v4;
      dst[(roff + r_base + 0) * 8 + c_base + 5] = a.v5;
      dst[(roff + r_base + 2) * 8 + c_base + 4] = a.v6;
      dst[(roff + r_base + 2) * 8 + c_base + 5] = a.v7;
    };
    st8(s_part[warp], 0, t0);
    if constexpr (RowTiles == 2) st8(s_part[warp], 8, t1);
  }
  __syncthreads();

  const int total_elems = RowTiles * 8 * 8;
  if (tid < total_elems) {
    const int r = tid >> 3;
    const int c = tid & 7;
    if (r < m) {
      const float sum = ((s_part[0][tid] + s_part[1][tid]) +
                         (s_part[2][tid] + s_part[3][tid])) +
                        ((s_part[4][tid] + s_part[5][tid]) +
                         (s_part[6][tid] + s_part[7][tid]));
      part_f32[(static_cast<size_t>(sk) * m + r) * 160u +
               static_cast<size_t>(n_tile) * 8u + c] = sum;
    }
  }
}

__global__ __launch_bounds__(160, 4)
void fused_idx_wk_wproj_red_kernel(
    const float* __restrict__ part_f32,
    const float* __restrict__ wk_scales,
    half* __restrict__ out_k,
    float* __restrict__ out_w_f32,
    float weight_scale,
    int m) {
  const int r = static_cast<int>(blockIdx.x);
  const int col = static_cast<int>(threadIdx.x);
  const size_t stride = static_cast<size_t>(m) * 160u;
  const size_t idx = static_cast<size_t>(r) * 160u + static_cast<size_t>(col);
  const float sum =
      (__ldg(part_f32 + idx) + __ldg(part_f32 + stride + idx)) +
      (__ldg(part_f32 + 2u * stride + idx) +
       __ldg(part_f32 + 3u * stride + idx));
  if (col < 128) {
    out_k[static_cast<size_t>(r) * 128u + static_cast<size_t>(col)] =
        __float2half_rn(sum * __ldg(wk_scales + col) * 256.0f);
  } else {
    out_w_f32[static_cast<size_t>(r) * 32u + static_cast<size_t>(col - 128)] =
        sum * weight_scale;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_attn_mla_idx_wk_wproj_fused_fp8(
    const OnecatMlaIdxWkWprojDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0 || desc->k <= 0 || desc->n_wk <= 0 ||
      desc->n_wproj <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_idx_wk_wproj_fused_fp8: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (!desc->normed_fp16 || !desc->wk_fp8_codes || !desc->wk_scales ||
      !desc->wproj_fp16 || !desc->out_wk_fp16 || !desc->out_weights_fp32) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_idx_wk_wproj_fused_fp8: null data pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t need_ws = static_cast<size_t>(4) *
                         static_cast<size_t>(desc->num_tokens) * 160u *
                         sizeof(float);
  const bool ptrs_aligned =
      ((reinterpret_cast<uintptr_t>(desc->normed_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->wk_fp8_codes) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->wproj_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->workspace) & 3u) == 0u);
  if (desc->num_tokens > 16 || desc->k != 6144 || desc->n_wk != 128 ||
      desc->n_wproj != 32 || !desc->workspace ||
      desc->workspace_bytes < need_ws || !ptrs_aligned) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_idx_wk_wproj_fused_fp8");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* part_f32 = static_cast<float*>(desc->workspace);
  const auto* normed = static_cast<const half*>(desc->normed_fp16);
  const auto* wk_codes = static_cast<const uint8_t*>(desc->wk_fp8_codes);
  const auto* wproj = static_cast<const half*>(desc->wproj_fp16);
  auto* out_k = static_cast<half*>(desc->out_wk_fp16);

  const dim3 grid_sk(20u, 4u);
  if (desc->num_tokens <= 8) {
    fused_idx_wk_wproj_hmma_splitk_kernel<1><<<grid_sk, 256u, 0, cu_stream>>>(
        normed, wk_codes, wproj, part_f32, desc->num_tokens, desc->k);
  } else {
    fused_idx_wk_wproj_hmma_splitk_kernel<2><<<grid_sk, 256u, 0, cu_stream>>>(
        normed, wk_codes, wproj, part_f32, desc->num_tokens, desc->k);
  }
  fused_idx_wk_wproj_red_kernel<<<static_cast<unsigned>(desc->num_tokens), 160u,
                                  0, cu_stream>>>(
      part_f32, desc->wk_scales, out_k, desc->out_weights_fp32,
      desc->weight_scale, desc->num_tokens);
  return onecat::sm70::check_kernel_launch(
      "onecat_attn_mla_idx_wk_wproj_fused_fp8");
}

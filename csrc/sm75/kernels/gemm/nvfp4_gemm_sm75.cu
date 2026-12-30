// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 NVFP4 (QPN2 & RAW) GEMM, DirectPush,
// Fused SiLU-Mul, Split-4, QKVZ+BA & M=1 Argmax Remap Host Launchers & C ABI.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.

#include "onecat/ops_gemm.h"

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::e2m1_to_f32;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_escape_u16;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_st_vol_v4;
using onecat::sm70::nvfp4_detail::k16_half_index;
using onecat::sm70::nvfp4_detail::load_u2_unaligned;
using onecat::sm70::nvfp4_detail::pack_h2_u32;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::device_sm_count_cached;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::resolve_device;
using onecat::sm75::silu_f32;
using onecat::sm75::smem_u32_addr;

#include "kernels/gemm/nvfp4_kernels_sm75.cuh"

OnecatStatus launch_qpn2_gemm_internal_sm75(
    OnecatSession sess, int dev, const void* a_fp16, const void* w_codes,
    const void* w_scales, const float* d_global_scale, float h_global_scale,
    const void* bias, void* out_fp16, void* out_k16, void* workspace,
    size_t workspace_bytes, int32_t m, int32_t n_weight, int32_t k,
    bool fuse_silu, DirectPushMailbox mb, int32_t push_world,
    OnecatStream stream, cudaStream_t cu_stream) {
  if (m <= 0 || n_weight <= 0 || k <= 0) return ONECAT_OK;
  const int32_t n_out = fuse_silu ? (n_weight >> 1) : n_weight;
  const bool has_dp = (push_world == 2 || push_world == 4) &&
                      mb.slot0[0] != nullptr && mb.push_gen != nullptr;
  const bool has_k16 = (out_k16 != nullptr);

  if ((m <= 128 || sess == nullptr) && (n_out % 32) == 0 && (k % 16) == 0 &&
      ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u)) {
    const int32_t n_tiles = n_out >> 5;
    const int32_t sm_count = device_sm_count_cached(dev);
    if (m == 1 && !has_dp && n_tiles < sm_count && (k >> 4) >= 64 &&
        workspace != nullptr) {
      const int32_t sk = (n_tiles <= (sm_count >> 1)) ? 4 : 2;
      const size_t need =
          static_cast<size_t>(sk) * m * n_weight * sizeof(float);
      if (workspace_bytes >= need) {
        const dim3 grid(static_cast<unsigned>(n_weight >> 5),
                        static_cast<unsigned>(sk));
        auto* part = static_cast<float*>(workspace);
        nvfp4_qpn2_splitk_part_m1_sm75_kernel<<<grid, 128, 0, cu_stream>>>(
            static_cast<const uint2*>(w_codes),
            static_cast<const uint8_t*>(w_scales),
            static_cast<const half*>(a_fp16), part, n_weight, k, sk);
        OnecatStatus st = check_kernel_launch("nvfp4_qpn2_splitk_part_m1_sm75");
        if (st != ONECAT_OK) return st;
        const size_t total = static_cast<size_t>(m) * n_out;
        nvfp4_splitk_reduce_sm75_kernel<<<
            static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
            part, static_cast<const half*>(bias), d_global_scale,
            h_global_scale, static_cast<half*>(out_fp16), m, n_weight, sk,
            fuse_silu, static_cast<half*>(out_k16));
        return check_kernel_launch("nvfp4_splitk_reduce_sm75");
      }
    }

    auto dispatch_m = [&]<bool FS, bool K16, bool DP>() -> OnecatStatus {
      const auto* wc = static_cast<const uint2*>(w_codes);
      const auto* ws = static_cast<const uint8_t*>(w_scales);
      const auto* af = static_cast<const half*>(a_fp16);
      const auto* bp = static_cast<const half*>(bias);
      auto* of = static_cast<half*>(out_fp16);
      auto* ok = static_cast<half*>(out_k16);
      const dim3 grid(static_cast<unsigned>(n_tiles));
      if (m == 1) {
        nvfp4_qpn2_decode_m1_sm75_kernel<FS, K16, DP>
            <<<grid, 256, 0, cu_stream>>>(
                wc, ws, af, bp, d_global_scale, h_global_scale, of, ok, n_out,
                k, mb, push_world);
      } else if (m <= 8) {
        nvfp4_qpn2_tc8_w8_sm75_kernel<FS, K16, DP><<<grid, 256, 0, cu_stream>>>(
            wc, ws, af, bp, d_global_scale, h_global_scale, of, ok, m, n_out, k,
            mb, push_world);
      } else if (m <= 16) {
        const dim3 grid_tc(static_cast<unsigned>(n_tiles),
                           static_cast<unsigned>(ceil_div(m, 16)));
        nvfp4_qpn2_tc16_sm75_kernel<FS, K16, DP>
            <<<grid_tc, 128, 0, cu_stream>>>(
                wc, ws, af, bp, d_global_scale, h_global_scale, of, ok, m,
                n_out, k, mb, push_world);
      } else {
        const dim3 grid_tc64(static_cast<unsigned>(n_tiles),
                             static_cast<unsigned>(ceil_div(m, 64)));
        nvfp4_qpn2_tc64_sm75_kernel<FS, K16, DP>
            <<<grid_tc64, 128, 0, cu_stream>>>(
                wc, ws, af, bp, d_global_scale, h_global_scale, of, ok, m,
                n_out, k, mb, push_world);
      }
      return check_kernel_launch("nvfp4_qpn2_decode_sm75");
    };

    if (fuse_silu) {
      if (has_k16) return dispatch_m.template operator()<true, true, false>();
      return dispatch_m.template operator()<true, false, false>();
    }
    if (has_dp) return dispatch_m.template operator()<false, false, true>();
    if (has_k16) return dispatch_m.template operator()<false, true, false>();
    return dispatch_m.template operator()<false, false, false>();
  }

  // Prefill path (M > 128): delegate to core dequant+cuBLAS via onecat_gemm_nvfp4
  if (sess == nullptr) return ONECAT_ERR_INVALID_ARG;
  OnecatGemmNvfp4Desc gdesc{};
  gdesc.input = a_fp16;
  gdesc.weight_codes = w_codes;
  gdesc.weight_scales = w_scales;
  gdesc.global_scale = d_global_scale;
  gdesc.global_scale_host = h_global_scale;
  gdesc.bias = bias;
  gdesc.output = out_fp16;
  gdesc.workspace = workspace;
  gdesc.workspace_bytes = workspace_bytes;
  gdesc.m = m;
  gdesc.n = n_weight;
  gdesc.k = k;
  gdesc.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  gdesc.fuse_silu_mul = fuse_silu;
  OnecatStatus st = onecat_gemm_nvfp4(sess, &gdesc, stream);
  if (st != ONECAT_OK) return st;
  if (has_dp) {
    const size_t total = static_cast<size_t>(m) * (n_out >> 3);
    direct_push_copy_epilogue_sm75_kernel<<<
        static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
        static_cast<const half*>(out_fp16), m, n_out, mb, push_world);
    return check_kernel_launch("direct_push_copy_epilogue_sm75");
  }
  return ONECAT_OK;
}

}  // namespace

// ============================================================================
// Core Cross-TU Hook: onecat::sm70::nvfp4_detail::launch_nvfp4_direct_kernel
// ============================================================================

namespace onecat::sm70::nvfp4_detail {

OnecatStatus launch_nvfp4_direct_kernel(const OnecatGemmNvfp4Desc* desc,
                                        cudaStream_t stream) {
  if (desc == nullptr) return ONECAT_ERR_INVALID_ARG;
  const int32_t m = desc->m;
  const int32_t n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  const int32_t k = desc->k;
  if (m <= 0 || n_out <= 0 || k <= 0) return ONECAT_OK;

  if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 && (n_out % 32) == 0 &&
      (k % 16) == 0 &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u)) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    DirectPushMailbox empty_mb{};
    return launch_qpn2_gemm_internal_sm75(
        nullptr, dev, desc->input, desc->weight_codes, desc->weight_scales,
        static_cast<const float*>(desc->global_scale), desc->global_scale_host,
        desc->bias, desc->output, nullptr, desc->workspace,
        desc->workspace_bytes, m, desc->n, k, desc->fuse_silu_mul, empty_mb, 0,
        OnecatStream{nullptr}, stream);
  }

  if (desc->layout == ONECAT_LAYOUT_NVFP4_RAW) {
    const dim3 grid(static_cast<unsigned>(ceil_div(n_out, 8)));
    nvfp4_raw_decode_sm75_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(desc->weight_codes),
        static_cast<const uint8_t*>(desc->weight_scales),
        static_cast<const half*>(desc->input),
        static_cast<const half*>(desc->bias),
        static_cast<const float*>(desc->global_scale), desc->global_scale_host,
        static_cast<half*>(desc->output), m, n_out, k, desc->fuse_silu_mul);
    return check_kernel_launch("nvfp4_raw_decode_sm75");
  }

  return launch_nvfp4_warp_gemm(desc, stream);
}

}  // namespace onecat::sm70::nvfp4_detail

// ============================================================================
// SM75 Unified Dense Linear Ex Hook (called from fp8_gemm_sm75.cu)
// ============================================================================

namespace onecat::sm75::gemm_detail {

OnecatStatus launch_nvfp4_dense_ex_sm75(OnecatSession sess,
                                        const OnecatDenseLinearExDesc* desc,
                                        OnecatStream stream) {
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc == nullptr || desc->a_fp16 == nullptr || desc->w_codes == nullptr ||
      desc->w_scales == nullptr || desc->outputs == nullptr ||
      desc->w_n_list == nullptr || desc->out_n_list == nullptr ||
      desc->num_weights <= 0 || desc->num_outs <= 0) {
    onecat::detail::set_last_error("launch_nvfp4_dense_ex_sm75: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = resolve_device(sess, stream);
  DirectPushMailbox mb{};
  mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
  mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
  mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
  mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
  mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
  mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
  mb.push_gen = desc->push_gen;

  const float gs0 =
      (desc->global_scales != nullptr) ? desc->global_scales[0] : 1.0f;

  if (desc->num_weights == 1 && desc->num_outs > 1 && !desc->fuse_silu_mul) {
    OnecatNvfp4Qpn2Split4Desc sp{};
    sp.a_fp16 = desc->a_fp16;
    sp.a_k16 = desc->a_k16;
    sp.w_codes = desc->w_codes[0];
    sp.w_scales = desc->w_scales[0];
    sp.global_scale = gs0;
    sp.out0 = (desc->num_outs > 0) ? desc->outputs[0] : nullptr;
    sp.out1 = (desc->num_outs > 1) ? desc->outputs[1] : nullptr;
    sp.out2 = (desc->num_outs > 2) ? desc->outputs[2] : nullptr;
    sp.out3 = (desc->num_outs > 3) ? desc->outputs[3] : nullptr;
    sp.w0 = (desc->num_outs > 0) ? desc->out_n_list[0] : 0;
    sp.w1 = (desc->num_outs > 1) ? desc->out_n_list[1] : 0;
    sp.w2 = (desc->num_outs > 2) ? desc->out_n_list[2] : 0;
    sp.w3 = (desc->num_outs > 3) ? desc->out_n_list[3] : 0;
    sp.workspace = desc->workspace;
    sp.workspace_bytes = desc->workspace_bytes;
    sp.m = desc->m;
    sp.k = desc->k;
    OnecatStatus st = onecat_nvfp4_gemm_qpn2_split4(sess, &sp, stream);
    if (st != ONECAT_OK) return st;
  } else {
    for (int32_t i = 0; i < desc->num_weights; ++i) {
      const float gsi =
          (desc->global_scales != nullptr) ? desc->global_scales[i] : 1.0f;
      const int32_t nw = desc->w_n_list[i];
      void* out_i = desc->outputs[i];
      void* k16_i = (i == 0) ? desc->out_k16 : nullptr;
      const int32_t pw = (i == 0) ? desc->push_world_size : 0;
      OnecatStatus st = launch_qpn2_gemm_internal_sm75(
          sess, dev, desc->a_fp16, desc->w_codes[i], desc->w_scales[i], nullptr,
          gsi, nullptr, out_i, k16_i, desc->workspace, desc->workspace_bytes,
          desc->m, nw, desc->k, desc->fuse_silu_mul, mb, pw, stream, cu_stream);
      if (st != ONECAT_OK) return st;
    }
  }

  if (desc->ba_fp16_weight != nullptr && desc->out_ba != nullptr &&
      desc->n_ba > 0) {
    OnecatGemmFp16Desc ba{};
    ba.a = desc->a_fp16;
    ba.b = desc->ba_fp16_weight;
    ba.c = desc->out_ba;
    ba.m = desc->m;
    ba.n = desc->n_ba;
    ba.k = desc->k;
    ba.alpha = 1.0f;
    ba.beta = 0.0f;
    ba.accumulate_fp32 = true;
    return onecat_gemm_fp16(sess, &ba, stream);
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm75::gemm_detail

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_ex(
    OnecatSession sess, const OnecatNvfp4Qpn2ExDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr ||
      desc->out_fp16 == nullptr || desc->m < 0 || desc->n <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error("onecat_nvfp4_gemm_qpn2_ex: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_qpn2_ex");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox empty_mb{};
  return launch_qpn2_gemm_internal_sm75(
      sess, dev, desc->a_fp16, desc->w_codes, desc->w_scales, nullptr,
      desc->global_scale, nullptr, desc->out_fp16, desc->out_k16,
      desc->workspace, desc->workspace_bytes, desc->m, desc->n, desc->k,
      desc->fuse_silu_mul, empty_mb, 0, stream, cu_stream);
}

extern "C" OnecatStatus onecat_nvfp4_gemm_direct_push(
    OnecatSession sess, const OnecatNvfp4DirectPushDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr ||
      desc->out_fp16 == nullptr || desc->m < 0 || desc->n <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_direct_push: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_direct_push");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox mb{};
  mb.slot0[0] = static_cast<uint4*>(desc->slot0_peer0);
  mb.slot0[1] = static_cast<uint4*>(desc->slot0_peer1);
  mb.slot0[2] = static_cast<uint4*>(desc->slot0_peer2);
  mb.slot1[0] = static_cast<uint4*>(desc->slot1_peer0);
  mb.slot1[1] = static_cast<uint4*>(desc->slot1_peer1);
  mb.slot1[2] = static_cast<uint4*>(desc->slot1_peer2);
  mb.push_gen = desc->push_gen;
  return launch_qpn2_gemm_internal_sm75(
      sess, dev, desc->a_fp16, desc->w_codes, desc->w_scales, nullptr,
      desc->global_scale, nullptr, desc->out_fp16, nullptr, desc->workspace,
      desc->workspace_bytes, desc->m, desc->n, desc->k, false, mb,
      desc->push_world_size, stream, cu_stream);
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qkvz_ba_m8(
    OnecatSession sess, const OnecatNvfp4QkvzBaDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->qkvz_codes == nullptr || desc->qkvz_scales == nullptr ||
      desc->out_qkvz == nullptr || desc->m < 0 || desc->n_qkvz <= 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error("onecat_nvfp4_gemm_qkvz_ba_m8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_qkvz_ba_m8");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox empty_mb{};
  OnecatStatus st = launch_qpn2_gemm_internal_sm75(
      sess, dev, desc->a_fp16, desc->qkvz_codes, desc->qkvz_scales, nullptr,
      desc->qkvz_global_scale, nullptr, desc->out_qkvz, nullptr, nullptr, 0,
      desc->m, desc->n_qkvz, desc->k, false, empty_mb, 0, stream, cu_stream);
  if (st != ONECAT_OK) return st;
  if (desc->ba_fp16_weight != nullptr && desc->out_ba != nullptr &&
      desc->n_ba > 0) {
    OnecatGemmFp16Desc ba{};
    ba.a = desc->a_fp16;
    ba.b = desc->ba_fp16_weight;
    ba.c = desc->out_ba;
    ba.m = desc->m;
    ba.n = desc->n_ba;
    ba.k = desc->k;
    ba.alpha = 1.0f;
    ba.beta = 0.0f;
    ba.accumulate_fp32 = true;
    return onecat_gemm_fp16(sess, &ba, stream);
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_split4(
    OnecatSession sess, const OnecatNvfp4Qpn2Split4Desc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr || desc->m < 0 ||
      desc->k <= 0) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_split4: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n_tot = desc->w0 + desc->w1 + desc->w2 + desc->w3;
  if (desc->m == 0 || n_tot <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_nvfp4_gemm_qpn2_split4");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t m = desc->m;
  if (m <= 16 && (n_tot % 32) == 0 && (desc->k % 16) == 0 &&
      ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 15u) == 0u)) {
    const dim3 grid(static_cast<unsigned>(n_tot >> 5));
    if (m == 1) {
      nvfp4_qpn2_split4_m1_sm75_kernel<<<grid, 128, 0, cu_stream>>>(
          static_cast<const uint2*>(desc->w_codes),
          static_cast<const uint8_t*>(desc->w_scales),
          static_cast<const half*>(desc->a_fp16), desc->global_scale,
          static_cast<half*>(desc->out0), static_cast<half*>(desc->out1),
          static_cast<half*>(desc->out2), static_cast<half*>(desc->out3),
          desc->w0, desc->w1, desc->w2, desc->w3, desc->k);
    } else {
      for (int32_t m0 = 0; m0 < m; m0 += 8) {
        const int32_t bm = std::min<int32_t>(8, m - m0);
        nvfp4_qpn2_split4_tc8_w8_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
            static_cast<const uint2*>(desc->w_codes),
            static_cast<const uint8_t*>(desc->w_scales),
            static_cast<const half*>(desc->a_fp16), desc->global_scale,
            static_cast<half*>(desc->out0), static_cast<half*>(desc->out1),
            static_cast<half*>(desc->out2), static_cast<half*>(desc->out3),
            desc->w0, desc->w1, desc->w2, desc->w3, bm, m0, desc->k);
      }
    }
    return check_kernel_launch("nvfp4_qpn2_split4_sm75");
  }

  // M > 16 path (direct TC64 for 17..128, cuBLASLt prefill for M > 128):
  // compute into workspace temp [m, n_tot], then split-copy.
  const size_t out_bytes = static_cast<size_t>(m) * n_tot * sizeof(half);
  const size_t out_aligned = (out_bytes + 255u) & ~size_t(255u);
  if (desc->workspace == nullptr ||
      (m > 128 ? (desc->workspace_bytes <= out_aligned)
               : (desc->workspace_bytes < out_bytes))) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_split4: workspace too small for prefill");
    return ONECAT_ERR_INVALID_ARG;
  }
  auto* tmp_out = static_cast<half*>(desc->workspace);
  void* rem_ws = (desc->workspace_bytes > out_aligned)
                     ? (static_cast<uint8_t*>(desc->workspace) + out_aligned)
                     : nullptr;
  const size_t rem_bytes = (desc->workspace_bytes > out_aligned)
                               ? (desc->workspace_bytes - out_aligned)
                               : 0u;
  OnecatGemmNvfp4Desc gdesc{};
  gdesc.input = desc->a_fp16;
  gdesc.weight_codes = desc->w_codes;
  gdesc.weight_scales = desc->w_scales;
  gdesc.global_scale_host = desc->global_scale;
  gdesc.output = tmp_out;
  gdesc.workspace = rem_ws;
  gdesc.workspace_bytes = rem_bytes;
  gdesc.m = m;
  gdesc.n = n_tot;
  gdesc.k = desc->k;
  gdesc.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  OnecatStatus st = onecat_gemm_nvfp4(sess, &gdesc, stream);
  if (st != ONECAT_OK) return st;
  const size_t total = static_cast<size_t>(m) * n_tot;
  split4_copy_epilogue_sm75_kernel<<<
      static_cast<unsigned>((total + 255u) / 256u), 256, 0, cu_stream>>>(
      tmp_out, static_cast<half*>(desc->out0), static_cast<half*>(desc->out1),
      static_cast<half*>(desc->out2), static_cast<half*>(desc->out3), m,
      desc->w0, desc->w1, desc->w2, desc->w3);
  return check_kernel_launch("split4_copy_epilogue_sm75");
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_m1_argmax_remap(
    OnecatSession sess, const OnecatNvfp4ArgmaxRemapDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr ||
      desc->out_packed == nullptr || desc->workspace == nullptr ||
      desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_m1_argmax_remap: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const int32_t n_tiles = n >> 5;
  if ((n % 32) != 0 || (k % 64) != 0 ||
      ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 15u) != 0u) ||
      desc->workspace_bytes < static_cast<size_t>(n_tiles) * sizeof(uint2)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dg.err, "onecat_nvfp4_gemm_qpn2_m1_argmax_remap");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  nvfp4_qpn2_m1_argmax_remap_sm75_kernel<<<static_cast<unsigned>(n_tiles), 128,
                                           0, cu_stream>>>(
      static_cast<const uint2*>(desc->w_codes),
      static_cast<const uint8_t*>(desc->w_scales),
      static_cast<const half*>(desc->a_fp16), desc->vocab_map,
      static_cast<uint2*>(desc->workspace),
      static_cast<uint2*>(desc->out_packed), n_tiles, k, desc->global_scale);
  return check_kernel_launch("nvfp4_qpn2_m1_argmax_remap_sm75");
}

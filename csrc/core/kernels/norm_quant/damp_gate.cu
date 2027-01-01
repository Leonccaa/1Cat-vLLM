// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 Core Norm: Weightless-RMSNorm Sigmoid Damp Gate (Entry & Exit).
// Portable across SM70 & SM86. Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_norm_quant.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

__global__ __launch_bounds__(256, 4) void damp_gate_entry_fp16_kernel(
    const __half* __restrict__ x_in, __half* __restrict__ x_entry,
    const float* __restrict__ gate_w_fp32, const float* __restrict__ gate_b_fp32,
    float* __restrict__ beta_fp32, int32_t num_tokens, int32_t hidden_size,
    float eps) {
  __shared__ float s_sq[8];
  __shared__ float s_dot[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const __half* x_row = x_in + static_cast<int64_t>(tok) * hidden_size;
  __half* dst_row =
      (x_entry != nullptr) ? (x_entry + static_cast<int64_t>(tok) * hidden_size)
                           : nullptr;

  float sq = 0.0f;
  float dot = 0.0f;

  const bool vec_ok =
      ((hidden_size & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gate_w_fp32) & 15u) == 0u) &&
      (dst_row == nullptr ||
       (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);

  if (vec_ok) {
    const int32_t n8 = hidden_size >> 3;
    const auto* x8 = reinterpret_cast<const uint4*>(x_row);
    const auto* w4 = reinterpret_cast<const float4*>(gate_w_fp32);
    auto* d8 = reinterpret_cast<uint4*>(dst_row);
    for (int32_t i = tid; i < n8; i += 256) {
      const uint4 xv = __ldg(x8 + i);
      if (d8 != nullptr) d8[i] = xv;
      const float4 wa = __ldg(w4 + (i << 1));
      const float4 wb = __ldg(w4 + (i << 1) + 1);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
      sq = fmaf(f0.x, f0.x, sq);
      sq = fmaf(f0.y, f0.y, sq);
      sq = fmaf(f1.x, f1.x, sq);
      sq = fmaf(f1.y, f1.y, sq);
      sq = fmaf(f2.x, f2.x, sq);
      sq = fmaf(f2.y, f2.y, sq);
      sq = fmaf(f3.x, f3.x, sq);
      sq = fmaf(f3.y, f3.y, sq);
      dot = fmaf(f0.x, wa.x, dot);
      dot = fmaf(f0.y, wa.y, dot);
      dot = fmaf(f1.x, wa.z, dot);
      dot = fmaf(f1.y, wa.w, dot);
      dot = fmaf(f2.x, wb.x, dot);
      dot = fmaf(f2.y, wb.y, dot);
      dot = fmaf(f3.x, wb.z, dot);
      dot = fmaf(f3.y, wb.w, dot);
    }
  } else {
    for (int32_t i = tid; i < hidden_size; i += 256) {
      const __half hv = __ldg(x_row + i);
      if (dst_row != nullptr) dst_row[i] = hv;
      const float v = __half2float(hv);
      sq = fmaf(v, v, sq);
      dot = fmaf(v, __ldg(gate_w_fp32 + i), dot);
    }
  }

  const float tot_sq = block_reduce_sum<8>(sq, s_sq);
  const float tot_dot = block_reduce_sum<8>(dot, s_dot);
  if (tid == 0) {
    const float inv_rms =
        rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);
    const float bias = (gate_b_fp32 != nullptr) ? __ldg(gate_b_fp32) : 0.0f;
    const float logit = fmaf(tot_dot, inv_rms, bias);
    beta_fp32[tok] = 1.0f / (1.0f + expf(-logit));
  }
}

__global__ __launch_bounds__(256, 4) void damp_gate_exit_fp16_kernel(
    const __half* __restrict__ z_in, const __half* __restrict__ x_entry,
    const float* __restrict__ beta_fp32, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens) return;
  const float beta = __ldg(beta_fp32 + tok);
  const int64_t row_off = static_cast<int64_t>(tok) * hidden_size;
  const __half* zr = z_in + row_off;
  const __half* er = x_entry + row_off;
  __half* orow = out_fp16 + row_off;

  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 +
                      static_cast<int32_t>(threadIdx.x);
  const bool vec_ok =
      ((hidden_size & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(zr) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(er) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u);
  if (vec_ok) {
    const int32_t n8 = hidden_size >> 3;
    if (idx >= n8) return;
    const uint4 zv = __ldg(reinterpret_cast<const uint4*>(zr) + idx);
    const uint4 ev = __ldg(reinterpret_cast<const uint4*>(er) + idx);
    auto mix2 = [beta](uint32_t zu, uint32_t eu) -> uint32_t {
      const float2 zf = __half22float2(*reinterpret_cast<const half2*>(&zu));
      const float2 ef = __half22float2(*reinterpret_cast<const half2*>(&eu));
      const half2 oh = __floats2half2_rn(fmaf(beta, zf.x - ef.x, ef.x),
                                         fmaf(beta, zf.y - ef.y, ef.y));
      return *reinterpret_cast<const uint32_t*>(&oh);
    };
    reinterpret_cast<uint4*>(orow)[idx] =
        make_uint4(mix2(zv.x, ev.x), mix2(zv.y, ev.y), mix2(zv.z, ev.z),
                   mix2(zv.w, ev.w));
  } else {
    if (idx >= hidden_size) return;
    const float zf = __half2float(__ldg(zr + idx));
    const float ef = __half2float(__ldg(er + idx));
    orow[idx] = __float2half_rn(fmaf(beta, zf - ef, ef));
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_norm_damp_gate_entry_fp16(const OnecatDampGateDesc* desc,
                                              OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_norm_damp_gate_entry_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->x_in || !desc->gate_w_fp32 || !desc->beta_fp32 ||
      desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_norm_damp_gate_entry_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_norm_damp_gate_entry_fp16");
  }
  damp_gate_entry_fp16_kernel<<<static_cast<unsigned int>(desc->num_tokens),
                                256, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->x_in),
      static_cast<__half*>(desc->x_entry), desc->gate_w_fp32, desc->gate_b_fp32,
      desc->beta_fp32, desc->num_tokens, desc->hidden_size, desc->eps);
  return check_kernel_launch("onecat_norm_damp_gate_entry_fp16");
}

OnecatStatus onecat_norm_damp_gate_exit_fp16(const OnecatDampGateDesc* desc,
                                             OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_norm_damp_gate_exit_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->x_in || !desc->x_entry || !desc->beta_fp32 || !desc->out_fp16 ||
      desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_norm_damp_gate_exit_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_norm_damp_gate_exit_fp16");
  }
  const bool vec_ok =
      ((desc->hidden_size & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->x_in) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->x_entry) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out_fp16) & 15u) == 0u);
  const int32_t work = vec_ok ? (desc->hidden_size >> 3) : desc->hidden_size;
  const dim3 grid(static_cast<unsigned int>((work + 255) / 256),
                  static_cast<unsigned int>(desc->num_tokens));
  damp_gate_exit_fp16_kernel<<<grid, 256, 0,
                               onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->x_in),
      static_cast<const __half*>(desc->x_entry), desc->beta_fp32,
      static_cast<__half*>(desc->out_fp16), desc->num_tokens,
      desc->hidden_size);
  return check_kernel_launch("onecat_norm_damp_gate_exit_fp16");
}

}  // extern "C"

namespace {
__global__ __launch_bounds__(256) void f32_to_f16_vec4_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t numel,
    bool vec_ok) {
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       static_cast<int64_t>(threadIdx.x)) *
                      4;
  if (vec_ok && idx + 3 < numel) {
    const float4 v = *reinterpret_cast<const float4*>(src + idx);
    half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    *reinterpret_cast<uint2*>(dst + idx) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                   *reinterpret_cast<const uint32_t*>(&h1));
  } else {
    for (int64_t i = idx; i < numel && i < idx + 4; ++i) {
      dst[i] = __float2half_rn(src[i]);
    }
  }
}
}  // namespace

extern "C" OnecatStatus onecat_norm_f32_to_f16(const float* src_fp32,
                                               void* dst_fp16, int64_t numel,
                                               OnecatStream stream) {
  if (numel <= 0) return ONECAT_OK;
  if (!src_fp32 || !dst_fp16) {
    onecat::detail::set_last_error("onecat_norm_f32_to_f16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_norm_f32_to_f16");
  }
  const bool vec_ok =
      ((reinterpret_cast<uintptr_t>(src_fp32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_fp16) & 7u) == 0u);
  const int64_t n4 = (numel + 3) / 4;
  const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
  f32_to_f16_vec4_kernel<<<blocks, 256, 0,
                           onecat::detail::unwrap_stream(stream)>>>(
      src_fp32, static_cast<__half*>(dst_fp16), numel, vec_ok);
  return check_kernel_launch("onecat_norm_f32_to_f16");
}

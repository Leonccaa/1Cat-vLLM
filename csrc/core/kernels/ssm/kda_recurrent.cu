// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: KDA (Kimi Delta Attention) recurrent forward and gated RMSNorm.
//
// KDA is the delta rule of GDN with a decay per key channel instead of per head:
//   h *= exp(gate[k]);  v' = beta * (v - h k);  h += v' (x) k;  o = h q
// with q, k L2-normalised, gate[k] = lower_bound * sigmoid(exp(a_log) * (g_raw + dt_bias)) and
// beta = sigmoid(beta_raw). One state slot is `[heads, V = 128, K = 128]` FP32.
//
// The recurrence runs token by token, so it serves decode, verify and (unchunked) prefill alike.
// Each warp keeps 8 state rows in registers (4 key channels per lane). The output
// `o = h_decayed q + v' (k . q)` needs the same two reductions as `h_decayed k`, so one pass over
// the rows suffices.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.

#include "kernels/common/core_common.cuh"

#include <cstdint>

namespace {

using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

constexpr int kHeadDim = 128;
constexpr int kLanes = 32;
constexpr int kKeysPerLane = kHeadDim / kLanes;  // 4
constexpr int kWarpsPerBlock = 4;
constexpr int kRowsPerWarp = 8;
constexpr int kRowsPerBlock = kWarpsPerBlock * kRowsPerWarp;  // 32 -> 4 blocks per head
constexpr float kL2Eps = 1e-6f;

bool is_aligned(const void* p, uintptr_t bytes) {
  return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}

__device__ __forceinline__ void load_half4(const __half* p, float (&out)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = hi.x;
  out[3] = hi.y;
}

__global__ __launch_bounds__(kWarpsPerBlock* kLanes) void kda_recurrent_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ g_raw,
    const __half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, float* __restrict__ output,
    int32_t num_heads, int64_t qkv_row_stride, int64_t beta_row_stride,
    float lower_bound, float scale) {
  const int seq = blockIdx.z;
  const int head = blockIdx.y;
  const int lane = threadIdx.x & (kLanes - 1);
  const int warp = threadIdx.x / kLanes;
  const int slot = state_slots[seq];
  if (slot < 0) {
    return;
  }
  const int64_t t_begin = query_start_loc[seq];
  const int64_t t_end = query_start_loc[seq + 1];
  const int64_t hd = static_cast<int64_t>(num_heads) * kHeadDim;
  const int row0 = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp;

  float* state = ssm_state + (static_cast<int64_t>(slot) * num_heads + head) *
                                 kHeadDim * kHeadDim;
  float h[kRowsPerWarp][kKeysPerLane];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const float4 s = *reinterpret_cast<const float4*>(
        state + static_cast<int64_t>(row0 + r) * kHeadDim + lane * kKeysPerLane);
    h[r][0] = s.x;
    h[r][1] = s.y;
    h[r][2] = s.z;
    h[r][3] = s.w;
  }

  const float gate_scale = expf(a_log[head]);
  float bias[kKeysPerLane];
#pragma unroll
  for (int j = 0; j < kKeysPerLane; ++j) {
    bias[j] = dt_bias[head * kHeadDim + lane * kKeysPerLane + j];
  }

  for (int64_t t = t_begin; t < t_end; ++t) {
    const __half* row = qkv + t * qkv_row_stride + head * kHeadDim;
    float q[kKeysPerLane], k[kKeysPerLane], g[kKeysPerLane];
    load_half4(row + lane * kKeysPerLane, q);
    load_half4(row + hd + lane * kKeysPerLane, k);
    load_half4(g_raw + t * hd + head * kHeadDim + lane * kKeysPerLane, g);

    float q_sq = 0.0f, k_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) {
      q_sq += q[j] * q[j];
      k_sq += k[j] * k[j];
    }
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    const float q_norm = scale / sqrtf(q_sq + kL2Eps);
    const float k_norm = 1.0f / sqrtf(k_sq + kL2Eps);
    float decay[kKeysPerLane];
    float kq = 0.0f;
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) {
      q[j] *= q_norm;
      k[j] *= k_norm;
      kq += k[j] * q[j];
      decay[j] = expf(lower_bound * sigmoid_f32(gate_scale * (g[j] + bias[j])));
    }
    kq = warp_reduce_sum(kq);
    const float beta = sigmoid_f32(
        __half2float(beta_raw[t * beta_row_stride + head]));

    // h_decayed . k and h_decayed . q for every row of this warp.
    float hk[kRowsPerWarp], hq[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      float a = 0.0f, b = 0.0f;
#pragma unroll
      for (int j = 0; j < kKeysPerLane; ++j) {
        h[r][j] *= decay[j];
        a = fmaf(h[r][j], k[j], a);
        b = fmaf(h[r][j], q[j], b);
      }
      hk[r] = a;
      hq[r] = b;
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      hk[r] = warp_reduce_sum(hk[r]);
      hq[r] = warp_reduce_sum(hq[r]);
    }
    const __half* v_row = row + 2 * hd;
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const float v = __half2float(v_row[row0 + r]);
      const float v_new = beta * (v - hk[r]);
#pragma unroll
      for (int j = 0; j < kKeysPerLane; ++j) {
        h[r][j] = fmaf(v_new, k[j], h[r][j]);
      }
      if (lane == 0) {
        output[(t * num_heads + head) * kHeadDim + row0 + r] =
            fmaf(v_new, kq, hq[r]);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    *reinterpret_cast<float4*>(state + static_cast<int64_t>(row0 + r) * kHeadDim +
                               lane * kKeysPerLane) =
        make_float4(h[r][0], h[r][1], h[r][2], h[r][3]);
  }
}

// One warp per row of 128 values (4 per lane).
__global__ __launch_bounds__(256) void kda_gated_rmsnorm_kernel(
    const float* __restrict__ x, const __half* __restrict__ gate,
    const __half* __restrict__ weight, __half* __restrict__ out,
    int32_t num_rows, float eps) {
  const int lane = threadIdx.x & (kLanes - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kLanes) +
                      threadIdx.x / kLanes;
  if (row >= num_rows) {
    return;
  }
  const int64_t base = row * kHeadDim + lane * kKeysPerLane;
  const float4 xv = *reinterpret_cast<const float4*>(x + base);
  float gv[4], wv[4];
  load_half4(gate + base, gv);
  load_half4(weight + lane * kKeysPerLane, wv);
  const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sq += xs[j] * xs[j];
  }
  sq = warp_reduce_sum(sq);
  const float rstd = 1.0f / sqrtf(sq * (1.0f / kHeadDim) + eps);
  float y[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    y[j] = xs[j] * rstd * wv[j] * sigmoid_f32(gv[j]);
  }
  const __half2 lo = __floats2half2_rn(y[0], y[1]);
  const __half2 hi = __floats2half2_rn(y[2], y[3]);
  *reinterpret_cast<uint2*>(out + base) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                 *reinterpret_cast<const uint32_t*>(&hi));
}

}  // namespace

extern "C" {

OnecatStatus onecat_kda_recurrent_forward(const OnecatKdaRecurrentDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_kda_recurrent_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->head_dim != kHeadDim || desc->num_heads <= 0 ||
      desc->num_seqs < 0 || desc->num_tokens < 0 ||
      desc->qkv_row_stride <
          3 * static_cast<int64_t>(desc->num_heads) * kHeadDim ||
      desc->beta_row_stride < desc->num_heads) {
    onecat::detail::set_last_error(
        "onecat_kda_recurrent_forward: invalid dimensions (head_dim must be 128)");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The kernel loads q, k, v and g as 8-byte groups of four halves, so a row
  // stride that is not a multiple of 4 elements would read misaligned.
  if (desc->qkv_row_stride % 4 != 0) {
    onecat::detail::set_last_error(
        "onecat_kda_recurrent_forward: qkv_row_stride must be a multiple of 4");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->qkv == nullptr || desc->g_raw == nullptr ||
      desc->beta_raw == nullptr || desc->a_log == nullptr ||
      desc->dt_bias == nullptr || desc->ssm_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_kda_recurrent_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!is_aligned(desc->qkv, 8) || !is_aligned(desc->g_raw, 8) ||
      !is_aligned(desc->ssm_state, 16)) {
    onecat::detail::set_last_error(
        "onecat_kda_recurrent_forward: qkv and g_raw must be 8-byte aligned, "
        "ssm_state 16-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The remaining buffers are read and written element by element, so each
  // needs the alignment of its element type.
  if (!is_aligned(desc->a_log, 4) || !is_aligned(desc->dt_bias, 4) ||
      !is_aligned(desc->state_slots, 4) ||
      !is_aligned(desc->query_start_loc, 4) || !is_aligned(desc->output, 4) ||
      !is_aligned(desc->beta_raw, 2)) {
    onecat::detail::set_last_error(
        "onecat_kda_recurrent_forward: a_log, dt_bias, state_slots, "
        "query_start_loc and output must be 4-byte aligned, beta_raw 2-byte "
        "aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_kda_recurrent_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(kHeadDim / kRowsPerBlock,
                  static_cast<unsigned int>(desc->num_heads),
                  static_cast<unsigned int>(desc->num_seqs));
  kda_recurrent_kernel<<<grid, kWarpsPerBlock * kLanes, 0, cu_stream>>>(
      static_cast<const __half*>(desc->qkv),
      static_cast<const __half*>(desc->g_raw),
      static_cast<const __half*>(desc->beta_raw),
      static_cast<const float*>(desc->a_log),
      static_cast<const float*>(desc->dt_bias),
      static_cast<float*>(desc->ssm_state), desc->state_slots,
      desc->query_start_loc, static_cast<float*>(desc->output),
      desc->num_heads, desc->qkv_row_stride, desc->beta_row_stride,
      desc->lower_bound, desc->scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_kda_recurrent_forward");
}

OnecatStatus onecat_kda_gated_rmsnorm(const void* x_fp32, const void* gate,
                                      const void* weight, void* out,
                                      int32_t num_rows, float eps,
                                      OnecatStream stream) {
  if (num_rows < 0) {
    onecat::detail::set_last_error("onecat_kda_gated_rmsnorm: negative num_rows");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) {
    return ONECAT_OK;
  }
  if (x_fp32 == nullptr || gate == nullptr || weight == nullptr ||
      out == nullptr) {
    onecat::detail::set_last_error("onecat_kda_gated_rmsnorm: null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!is_aligned(x_fp32, 16) || !is_aligned(gate, 8) ||
      !is_aligned(weight, 8) || !is_aligned(out, 8)) {
    onecat::detail::set_last_error(
        "onecat_kda_gated_rmsnorm: x must be 16-byte aligned, gate, weight and "
        "out 8-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_kda_gated_rmsnorm");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  constexpr int kRowsPerBlock8 = 8;  // 256 threads = 8 warps
  const unsigned int blocks =
      static_cast<unsigned int>((num_rows + kRowsPerBlock8 - 1) / kRowsPerBlock8);
  kda_gated_rmsnorm_kernel<<<blocks, 256, 0, cu_stream>>>(
      static_cast<const float*>(x_fp32), static_cast<const __half*>(gate),
      static_cast<const __half*>(weight), static_cast<__half*>(out), num_rows,
      eps);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_kda_gated_rmsnorm");
}

}  // extern "C"

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM86 Dense Flash SDPA (m16n8k16) for Vision ViT.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm86_mma.cuh"
#include "runtime/internal.hpp"

#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;
using onecat::sm86::mma_m16n8k16_f16;

constexpr float kNegInf = -1e30f;

template <int HEAD_DIM>
__global__ __launch_bounds__(128, 2) void dense_flash_sdpa_sm86_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, int32_t seq,
    int32_t heads, bool causal, float scale) {
  constexpr int kBr = 16;
  constexpr int kBc = 16;
  constexpr int kStride = HEAD_DIM + 8;

  __shared__ half s_q[kBr * kStride];
  __shared__ half s_k[kBc * kStride];
  __shared__ half s_v[kBc * kStride];
  __shared__ float s_o[kBr * HEAD_DIM];
  __shared__ float s_s[kBr * kBc];
  __shared__ float s_m[kBr];
  __shared__ float s_l[kBr];
  __shared__ float s_so[kBr];

  const int32_t q_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t bh = static_cast<int32_t>(blockIdx.y);
  const int32_t q_row0 = q_tile * kBr;
  if (q_row0 >= seq) return;
  const int32_t q_rows = min(kBr, seq - q_row0);
  const int32_t kv_lim = causal ? min(seq, q_row0 + q_rows) : seq;

  const size_t base = static_cast<size_t>(bh) * seq * HEAD_DIM;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  for (int i = tid; i < kBr * HEAD_DIM; i += 128) {
    const int r = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    s_q[r * kStride + d] =
        (r < q_rows) ? __ldg(q + base + static_cast<size_t>(q_row0 + r) * HEAD_DIM + d)
                     : __float2half(0.0f);
    s_o[i] = 0.0f;
  }
  if (tid < kBr) {
    s_m[tid] = kNegInf;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  for (int32_t kv0 = 0; kv0 < kv_lim; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, kv_lim - kv0);
    for (int i = tid; i < kBc * HEAD_DIM; i += 128) {
      const int c = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      if (c < kv_cnt) {
        const size_t off = base + static_cast<size_t>(kv0 + c) * HEAD_DIM + d;
        s_k[c * kStride + d] = __ldg(k + off);
        s_v[c * kStride + d] = __ldg(v + off);
      } else {
        s_k[c * kStride + d] = __float2half(0.0f);
        s_v[c * kStride + d] = __float2half(0.0f);
      }
    }
    __syncthreads();

    if (warp < 2) {
      const int n0 = warp * 8;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      for (int dk = 0; dk < HEAD_DIM; dk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q + g * kStride + dk + t * 2);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q + (g + 8) * kStride + dk + t * 2);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_q + g * kStride + dk + t * 2 + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_q + (g + 8) * kStride + dk + t * 2 + 8);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_k + (n0 + g) * kStride + dk + t * 2);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_k + (n0 + g) * kStride + dk + t * 2 + 8);
        mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      s_s[g * kBc + n0 + 2 * t] = c0 * scale;
      s_s[g * kBc + n0 + 2 * t + 1] = c1 * scale;
      s_s[(g + 8) * kBc + n0 + 2 * t] = c2 * scale;
      s_s[(g + 8) * kBc + n0 + 2 * t + 1] = c3 * scale;
    }
    __syncthreads();

    if (tid < kBr) {
      const int r = tid;
      float rm = kNegInf;
      for (int c = 0; c < kBc; ++c) {
        const bool ok = (c < kv_cnt) && (!causal || (kv0 + c) <= (q_row0 + r));
        const float sc = ok ? s_s[r * kBc + c] : kNegInf;
        s_s[r * kBc + c] = sc;
        rm = fmaxf(rm, sc);
      }
      const float mo = s_m[r];
      const float mn = fmaxf(mo, rm);
      const float eo = (mo > kNegInf * 0.5f && mn > kNegInf * 0.5f) ? __expf(mo - mn) : 0.0f;
      float lt = 0.0f;
      if (mn > kNegInf * 0.5f) {
        for (int c = 0; c < kBc; ++c) {
          const float v = s_s[r * kBc + c];
          const float p = (v > kNegInf * 0.5f) ? __expf(v - mn) : 0.0f;
          s_s[r * kBc + c] = p;
          lt += p;
        }
      } else {
        for (int c = 0; c < kBc; ++c) s_s[r * kBc + c] = 0.0f;
      }
      s_so[r] = eo;
      s_m[r] = mn;
      s_l[r] = s_l[r] * eo + lt;
    }
    __syncthreads();

    for (int d0 = warp * 8; d0 < HEAD_DIM; d0 += 32) {
      const half2 ha0 = __floats2half2_rn(s_s[g * kBc + 2 * t], s_s[g * kBc + 2 * t + 1]);
      const half2 ha1 = __floats2half2_rn(s_s[(g + 8) * kBc + 2 * t], s_s[(g + 8) * kBc + 2 * t + 1]);
      const half2 ha2 = __floats2half2_rn(s_s[g * kBc + 2 * t + 8], s_s[g * kBc + 2 * t + 9]);
      const half2 ha3 = __floats2half2_rn(s_s[(g + 8) * kBc + 2 * t + 8], s_s[(g + 8) * kBc + 2 * t + 9]);
      const half2 bv0 = __halves2half2(s_v[(2 * t) * kStride + d0 + g], s_v[(2 * t + 1) * kStride + d0 + g]);
      const half2 bv1 = __halves2half2(s_v[(2 * t + 8) * kStride + d0 + g], s_v[(2 * t + 9) * kStride + d0 + g]);
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      mma_m16n8k16_f16(
          c0, c1, c2, c3, *reinterpret_cast<const uint32_t*>(&ha0),
          *reinterpret_cast<const uint32_t*>(&ha1),
          *reinterpret_cast<const uint32_t*>(&ha2),
          *reinterpret_cast<const uint32_t*>(&ha3),
          *reinterpret_cast<const uint32_t*>(&bv0),
          *reinterpret_cast<const uint32_t*>(&bv1));
      const float eo0 = s_so[g];
      const float eo1 = s_so[g + 8];
      s_o[g * HEAD_DIM + d0 + 2 * t] = fmaf(s_o[g * HEAD_DIM + d0 + 2 * t], eo0, c0);
      s_o[g * HEAD_DIM + d0 + 2 * t + 1] = fmaf(s_o[g * HEAD_DIM + d0 + 2 * t + 1], eo0, c1);
      s_o[(g + 8) * HEAD_DIM + d0 + 2 * t] = fmaf(s_o[(g + 8) * HEAD_DIM + d0 + 2 * t], eo1, c2);
      s_o[(g + 8) * HEAD_DIM + d0 + 2 * t + 1] = fmaf(s_o[(g + 8) * HEAD_DIM + d0 + 2 * t + 1], eo1, c3);
    }
    __syncthreads();
  }

  for (int i = tid; i < q_rows * HEAD_DIM; i += 128) {
    const int r = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
    out[base + static_cast<size_t>(q_row0 + r) * HEAD_DIM + d] =
        __float2half(s_o[r * HEAD_DIM + d] * inv_l);
  }
  (void)heads;
}

__global__ __launch_bounds__(128, 4) void dense_flash_sdpa_generic_sm86_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, int32_t seq,
    int32_t dim, bool causal, float scale) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t bh = static_cast<int32_t>(blockIdx.y);
  if (r >= seq) return;
  const size_t base = static_cast<size_t>(bh) * seq * dim;
  const half* qp = q + base + static_cast<size_t>(r) * dim;
  const int32_t kv_lim = causal ? (r + 1) : seq;
  extern __shared__ float s_o[];
  __shared__ float s_w[4];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  for (int d = tid; d < dim; d += 128) s_o[d] = 0.0f;
  __syncthreads();
  float m_i = kNegInf, l_i = 0.0f;
  for (int32_t c = 0; c < kv_lim; ++c) {
    const half* kp = k + base + static_cast<size_t>(c) * dim;
    const half* vp = v + base + static_cast<size_t>(c) * dim;
    float dot = 0.0f;
    for (int d = tid; d < dim; d += 128) {
      dot = fmaf(__half2float(__ldg(qp + d)), __half2float(__ldg(kp + d)), dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) s_w[warp] = dot;
    __syncthreads();
    const float sc = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
    const float mn = fmaxf(m_i, sc);
    const float eo = (m_i > kNegInf * 0.5f) ? __expf(m_i - mn) : 0.0f;
    const float p = __expf(sc - mn);
    l_i = l_i * eo + p;
    m_i = mn;
    for (int d = tid; d < dim; d += 128) {
      s_o[d] = fmaf(p, __half2float(__ldg(vp + d)), s_o[d] * eo);
    }
    __syncthreads();
  }
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  for (int d = tid; d < dim; d += 128) {
    out[base + static_cast<size_t>(r) * dim + d] = __float2half(s_o[d] * inv_l);
  }
}

}  // namespace

namespace onecat::vision_detail {

OnecatStatus launch_dense_flash_sdpa(const __half* q, const __half* k,
                                     const __half* v, __half* out,
                                     int32_t batch, int32_t seq, int32_t heads,
                                     int32_t dim, bool causal, int32_t cur_dev,
                                     cudaStream_t cu) {
  (void)cur_dev;
  if (batch <= 0 || seq <= 0 || heads <= 0 || dim <= 0) return ONECAT_OK;
  const float scale = rsqrtf(static_cast<float>(dim));
  const int32_t bh = batch * heads;
  if (dim == 64 || dim == 128 || dim == 256) {
    const dim3 grid(static_cast<unsigned>(ceil_div(seq, 16)),
                    static_cast<unsigned>(bh));
    if (dim == 64) {
      dense_flash_sdpa_sm86_kernel<64><<<grid, 128, 0, cu>>>(q, k, v, out, seq,
                                                             heads, causal, scale);
    } else if (dim == 128) {
      dense_flash_sdpa_sm86_kernel<128><<<grid, 128, 0, cu>>>(q, k, v, out, seq,
                                                              heads, causal, scale);
    } else {
      dense_flash_sdpa_sm86_kernel<256><<<grid, 128, 0, cu>>>(q, k, v, out, seq,
                                                              heads, causal, scale);
    }
    return check_kernel_launch("dense_flash_sdpa_sm86");
  }
  const dim3 grid(static_cast<unsigned>(seq), static_cast<unsigned>(bh));
  dense_flash_sdpa_generic_sm86_kernel<<<grid, 128,
                                         static_cast<size_t>(dim) * sizeof(float),
                                         cu>>>(q, k, v, out, seq, dim, causal,
                                               scale);
  return check_kernel_launch("dense_flash_sdpa_generic_sm86");
}

// No HMMA kernel for the variable-length ViT attention here yet: the caller
// keeps its generic one.
OnecatStatus launch_varlen_flash_sdpa(const __half*, const __half*,
                                      const __half*, const int32_t*, __half*,
                                      int32_t, int32_t, int32_t, int32_t,
                                      float, int32_t, cudaStream_t) {
  return ONECAT_ERR_UNSUPPORTED;
}

// No kernel for a part of the rows here yet: every GPU encodes whole pictures.
OnecatStatus launch_varlen_flash_sdpa_rows(const __half*, const __half*,
                                           const __half*, const int32_t*,
                                           __half*, int32_t, int32_t, int32_t,
                                           int32_t, int32_t, float, int32_t,
                                           cudaStream_t) {
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace onecat::vision_detail

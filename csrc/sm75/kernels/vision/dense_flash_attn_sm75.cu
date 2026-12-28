// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Dense Flash SDPA (paired m16n8k8) for Vision ViT
// (MiniMax H3 Image & Ref2VA). Single shared s_kv tile (<= 33.7 KiB SMEM).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <atomic>
#include <cstdint>
#include <math.h>

namespace {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::fast_exp2_f32;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::warp_reduce_sum;

constexpr float kNegInf = -1e30f;
constexpr float kLog2E = 1.44269504088896340736f;

template <int HEAD_DIM>
struct __align__(16) DenseFlashSmemSm75 {
  static constexpr int kBr = 16;
  static constexpr int kBc = 16;
  static constexpr int kStride = HEAD_DIM + 8;
  half s_q[kBr * kStride];
  half s_kv[kBc * kStride];  // Shared between K (QK^T) and V (P@V)
  float s_o[kBr * HEAD_DIM];
  float s_s[kBr * kBc];
  float s_m[kBr];
  float s_l[kBr];
  float s_so[kBr];
};

static_assert(sizeof(DenseFlashSmemSm75<64>) <= kSm75MaxSharedBytes);
static_assert(sizeof(DenseFlashSmemSm75<128>) <= kSm75MaxSharedBytes);
static_assert(sizeof(DenseFlashSmemSm75<256>) <= kSm75MaxSharedBytes);
static_assert(sizeof(DenseFlashSmemSm75<256>) <= 49152u);

template <int HEAD_DIM>
__global__ __launch_bounds__(128, (HEAD_DIM <= 128) ? 2 : 1)
void dense_flash_sdpa_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, int32_t seq,
    int32_t heads, bool causal, float scale) {
  constexpr int kBr = 16;
  constexpr int kBc = 16;
  constexpr int kStride = HEAD_DIM + 8;

  __shared__ DenseFlashSmemSm75<HEAD_DIM> sm;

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
  const float scale_log2 = scale * kLog2E;

  for (int i = tid; i < kBr * HEAD_DIM; i += 128) {
    const int r = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    sm.s_q[r * kStride + d] =
        (r < q_rows)
            ? __ldg(q + base + static_cast<size_t>(q_row0 + r) * HEAD_DIM + d)
            : __float2half(0.0f);
    sm.s_o[i] = 0.0f;
  }
  if (tid < kBr) {
    sm.s_m[tid] = kNegInf;
    sm.s_l[tid] = 0.0f;
  }
  __syncthreads();

  for (int32_t kv0 = 0; kv0 < kv_lim; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, kv_lim - kv0);

    // 1. Load K tile into shared s_kv
    for (int i = tid; i < kBc * HEAD_DIM; i += 128) {
      const int c = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      sm.s_kv[c * kStride + d] =
          (c < kv_cnt)
              ? __ldcs(k + base + static_cast<size_t>(kv0 + c) * HEAD_DIM + d)
              : __float2half(0.0f);
    }
    __syncthreads();

    // 2. S = Q @ K^T via native Turing paired m16n8k8
    if (warp < 2) {
      const int n0 = warp * 8;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll 1
      for (int dk = 0; dk < HEAD_DIM; dk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
            sm.s_q + g * kStride + dk + t * 2);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
            sm.s_q + (g + 8) * kStride + dk + t * 2);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
            sm.s_q + g * kStride + dk + t * 2 + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
            sm.s_q + (g + 8) * kStride + dk + t * 2 + 8);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
            sm.s_kv + (n0 + g) * kStride + dk + t * 2);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
            sm.s_kv + (n0 + g) * kStride + dk + t * 2 + 8);
        mma_m16n8k8_pair_f16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      }
      sm.s_s[g * kBc + n0 + 2 * t] = c0 * scale_log2;
      sm.s_s[g * kBc + n0 + 2 * t + 1] = c1 * scale_log2;
      sm.s_s[(g + 8) * kBc + n0 + 2 * t] = c2 * scale_log2;
      sm.s_s[(g + 8) * kBc + n0 + 2 * t + 1] = c3 * scale_log2;
    }
    __syncthreads();

    // 3. Online softmax (log2 domain) + load V tile into s_kv
    if (tid < kBr) {
      const int r = tid;
      float rm = kNegInf;
      for (int c = 0; c < kBc; ++c) {
        const bool ok = (c < kv_cnt) && (!causal || (kv0 + c) <= (q_row0 + r));
        const float sc = ok ? sm.s_s[r * kBc + c] : kNegInf;
        sm.s_s[r * kBc + c] = sc;
        rm = fmaxf(rm, sc);
      }
      const float mo = sm.s_m[r];
      const float mn = fmaxf(mo, rm);
      const float eo = (mo > kNegInf * 0.5f && mn > kNegInf * 0.5f)
                           ? fast_exp2_f32(mo - mn)
                           : 0.0f;
      float lt = 0.0f;
      if (mn > kNegInf * 0.5f) {
        for (int c = 0; c < kBc; ++c) {
          const float val = sm.s_s[r * kBc + c];
          const float p = (val > kNegInf * 0.5f) ? fast_exp2_f32(val - mn) : 0.0f;
          sm.s_s[r * kBc + c] = p;
          lt += p;
        }
      } else {
        for (int c = 0; c < kBc; ++c) sm.s_s[r * kBc + c] = 0.0f;
      }
      sm.s_so[r] = eo;
      sm.s_m[r] = mn;
      sm.s_l[r] = sm.s_l[r] * eo + lt;
    }
    for (int i = tid; i < kBc * HEAD_DIM; i += 128) {
      const int c = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      sm.s_kv[c * kStride + d] =
          (c < kv_cnt)
              ? __ldcs(v + base + static_cast<size_t>(kv0 + c) * HEAD_DIM + d)
              : __float2half(0.0f);
    }
    __syncthreads();

    // 4. O = diag(eo) * O + P @ V via native Turing paired m16n8k8
    for (int d0 = warp * 8; d0 < HEAD_DIM; d0 += 32) {
      const half2 ha0 = __floats2half2_rn(sm.s_s[g * kBc + 2 * t],
                                          sm.s_s[g * kBc + 2 * t + 1]);
      const half2 ha1 = __floats2half2_rn(sm.s_s[(g + 8) * kBc + 2 * t],
                                          sm.s_s[(g + 8) * kBc + 2 * t + 1]);
      const half2 ha2 = __floats2half2_rn(sm.s_s[g * kBc + 2 * t + 8],
                                          sm.s_s[g * kBc + 2 * t + 9]);
      const half2 ha3 = __floats2half2_rn(sm.s_s[(g + 8) * kBc + 2 * t + 8],
                                          sm.s_s[(g + 8) * kBc + 2 * t + 9]);
      const half2 bv0 = __halves2half2(sm.s_kv[(2 * t) * kStride + d0 + g],
                                       sm.s_kv[(2 * t + 1) * kStride + d0 + g]);
      const half2 bv1 = __halves2half2(sm.s_kv[(2 * t + 8) * kStride + d0 + g],
                                       sm.s_kv[(2 * t + 9) * kStride + d0 + g]);
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      mma_m16n8k8_pair_f16_f32(
          c0, c1, c2, c3, *reinterpret_cast<const uint32_t*>(&ha0),
          *reinterpret_cast<const uint32_t*>(&ha1),
          *reinterpret_cast<const uint32_t*>(&ha2),
          *reinterpret_cast<const uint32_t*>(&ha3),
          *reinterpret_cast<const uint32_t*>(&bv0),
          *reinterpret_cast<const uint32_t*>(&bv1));
      const float eo0 = sm.s_so[g];
      const float eo1 = sm.s_so[g + 8];
      sm.s_o[g * HEAD_DIM + d0 + 2 * t] =
          fmaf(sm.s_o[g * HEAD_DIM + d0 + 2 * t], eo0, c0);
      sm.s_o[g * HEAD_DIM + d0 + 2 * t + 1] =
          fmaf(sm.s_o[g * HEAD_DIM + d0 + 2 * t + 1], eo0, c1);
      sm.s_o[(g + 8) * HEAD_DIM + d0 + 2 * t] =
          fmaf(sm.s_o[(g + 8) * HEAD_DIM + d0 + 2 * t], eo1, c2);
      sm.s_o[(g + 8) * HEAD_DIM + d0 + 2 * t + 1] =
          fmaf(sm.s_o[(g + 8) * HEAD_DIM + d0 + 2 * t + 1], eo1, c3);
    }
    __syncthreads();
  }

  // Output is [B, S, H, D] (q/k/v are [B, H, S, D]).
  const int32_t batch_idx = bh / heads;
  const int32_t head_idx = bh - batch_idx * heads;
  constexpr int kVec = HEAD_DIM / 8;
  for (int i = tid; i < q_rows * kVec; i += 128) {
    const int r = i / kVec;
    const int d = (i - r * kVec) * 8;
    const float inv_l = (sm.s_l[r] > 0.0f) ? (1.0f / sm.s_l[r]) : 0.0f;
    const float* o = sm.s_o + r * HEAD_DIM + d;
    const half2 h0 = __floats2half2_rn(o[0] * inv_l, o[1] * inv_l);
    const half2 h1 = __floats2half2_rn(o[2] * inv_l, o[3] * inv_l);
    const half2 h2 = __floats2half2_rn(o[4] * inv_l, o[5] * inv_l);
    const half2 h3 = __floats2half2_rn(o[6] * inv_l, o[7] * inv_l);
    const size_t row = static_cast<size_t>(batch_idx) * seq + q_row0 + r;
    *reinterpret_cast<uint4*>(out + (row * heads + head_idx) * HEAD_DIM + d) =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                   *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2),
                   *reinterpret_cast<const uint32_t*>(&h3));
  }
}

__global__ __launch_bounds__(128, 4) void dense_flash_sdpa_generic_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ out, int32_t seq,
    int32_t heads, int32_t dim, bool causal, float scale) {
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
      dot = fmaf(__half2float(__ldg(qp + d)), __half2float(__ldcs(kp + d)), dot);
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
      s_o[d] = fmaf(p, __half2float(__ldcs(vp + d)), s_o[d] * eo);
    }
    __syncthreads();
  }
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  const int32_t batch_idx = bh / heads;
  const size_t row = static_cast<size_t>(batch_idx) * seq + r;
  half* op = out + (row * heads + (bh - batch_idx * heads)) * dim;
  for (int d = tid; d < dim; d += 128) op[d] = __float2half(s_o[d] * inv_l);
}

}  // namespace

namespace onecat::vision_detail {

OnecatStatus launch_dense_flash_sdpa(const __half* q, const __half* k,
                                     const __half* v, __half* out,
                                     int32_t batch, int32_t seq, int32_t heads,
                                     int32_t dim, bool causal, int32_t cur_dev,
                                     cudaStream_t cu) {
  if (batch <= 0 || seq <= 0 || heads <= 0 || dim <= 0) return ONECAT_OK;
  const float scale = rsqrtf(static_cast<float>(dim));
  const int32_t bh = batch * heads;
  if (dim == 64 || dim == 128 || dim == 256) {
    const dim3 grid(static_cast<unsigned>(ceil_div(seq, 16)),
                    static_cast<unsigned>(bh));
    if (dim == 64) {
      dense_flash_sdpa_sm75_kernel<64><<<grid, 128, 0, cu>>>(
          q, k, v, out, seq, heads, causal, scale);
    } else if (dim == 128) {
      dense_flash_sdpa_sm75_kernel<128><<<grid, 128, 0, cu>>>(
          q, k, v, out, seq, heads, causal, scale);
    } else {
      static std::atomic<uint32_t> s_carveout_mask{0u};
      const uint32_t bit = 1u << ((cur_dev >= 0 ? cur_dev : 0) & 31);
      if ((s_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
        cudaFuncSetAttribute(
            reinterpret_cast<const void*>(dense_flash_sdpa_sm75_kernel<256>),
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carveout_mask.fetch_or(bit, std::memory_order_release);
      }
      dense_flash_sdpa_sm75_kernel<256><<<grid, 128, 0, cu>>>(
          q, k, v, out, seq, heads, causal, scale);
    }
    return check_kernel_launch("dense_flash_sdpa_sm75");
  }
  const size_t smem = static_cast<size_t>(dim) * sizeof(float);
  if (smem + 64u > kSm75MaxSharedBytes) return ONECAT_ERR_UNSUPPORTED;
  const dim3 grid(static_cast<unsigned>(seq), static_cast<unsigned>(bh));
  dense_flash_sdpa_generic_sm75_kernel<<<grid, 128, smem, cu>>>(
      q, k, v, out, seq, heads, dim, causal, scale);
  return check_kernel_launch("dense_flash_sdpa_generic_sm75");
}

}  // namespace onecat::vision_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Variable-Length Multi-Image Flash Vision SDPA
// (paired m16n8k8 + ldmatrix.x4/.trans + fast_exp2_f32 + in-register softmax).
// Supports Qwen-VL / Gemma4-ViT / Pixtral / Muse-Glimmer / Inkling-2 Vision
// head_dim in {64, 72, 80, 96, 128} with <= 26.5 KiB SMEM (2 CTAs/SM <= 64 KiB)
// (head_dim 64 with buffers aligned to kVisionTc64Alignment: vision_attn_tc64_sm75.cu)
// and safe fallback to onecat_vision_varlen_sdpa_fp16 for unsupported shapes.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B. SMEM <= 64 KiB.

#include "onecat/ops_vision.h"

#include "kernels/common/sm75_mma.cuh"
#include "kernels/vision/vision_attn_tc64_sm75.h"
#include "kernels/vision/vision_common.cuh"
#include "runtime/internal.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::fast_exp2_f32;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

constexpr float kNegInf = -1e38f;
constexpr float kLog2E = 1.44269504088896340736f;

static inline bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

static __device__ __forceinline__ uint32_t pack_f2h2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// SMEM budget (<= 27.1 KiB for all D in {64, 72, 80, 96, 128} -> 2 CTAs/SM <= 64 KiB!):
//   D=64  (BN=64, Stride= 72): 9,216 + 9,216 + 512 = 18,944 B (18.5 KiB)
//   D=72  (BN=64, Stride= 88): 11,264 + 11,264 + 512 = 23,040 B (22.5 KiB)
//   D=80  (BN=64, Stride= 88): 11,264 + 11,264 + 512 = 23,040 B (22.5 KiB)
//   D=96  (BN=64, Stride=104): 13,312 + 13,312 + 512 = 27,136 B (26.5 KiB)
//   D=128 (BN=32, Stride=136): 17,408 + 8,704 + 512 = 26,624 B (26.0 KiB)
template <int32_t kD, int32_t kBN>
struct __align__(16) SmemVisionVarlenSm75 {
  static constexpr int32_t kBM = 64;
  static constexpr int32_t kDPad = (kD + 15) & ~15;
  static constexpr int32_t kStride = kDPad + 8;  // 16B aligned, bank-friendly
  __half s_q[kBM][kStride];
  __half s_kv[kBN][kStride];  // Reused for K then V
  int32_t s_q_lo[kBM];
  int32_t s_q_hi[kBM];
};

static_assert(sizeof(SmemVisionVarlenSm75<64, 64>) <= 32768u);
static_assert(sizeof(SmemVisionVarlenSm75<72, 64>) <= 32768u);
static_assert(sizeof(SmemVisionVarlenSm75<80, 64>) <= 32768u);
static_assert(sizeof(SmemVisionVarlenSm75<96, 64>) <= 32768u);
static_assert(sizeof(SmemVisionVarlenSm75<128, 32>) <= 32768u);
static_assert(sizeof(SmemVisionVarlenSm75<128, 32>) <= kSm75MaxSharedBytes);

template <int32_t kD, int32_t kBN>
__global__ __launch_bounds__(128, 2) void vision_varlen_sdpa_tc_sm75_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ output, int32_t total_tokens, int32_t num_images,
    int32_t num_heads, float softmax_scale) {
  static_assert(kD == 64 || kD == 72 || kD == 80 || kD == 96 || kD == 128,
                "Unsupported vision TC head_dim");
  static_assert(kBN == 32 || kBN == 64, "kBN must be 32 or 64");

  constexpr int32_t kBM = 64;
  constexpr int32_t kThreads = 128;
  constexpr int32_t kDPad = (kD + 15) & ~15;
  constexpr int32_t kDVec8 = kD / 8;
  constexpr int32_t kDPadVec8 = kDPad / 8;
  constexpr int32_t kDBlocks = kDPad / 8;   // Always even: 8, 10, 10, 12, 16
  constexpr int32_t kNb = kBN / 8;          // 4 or 8
  constexpr int32_t kKb = kBN / 16;         // 2 or 4

  __shared__ SmemVisionVarlenSm75<kD, kBN> sm;

  const int32_t tile_base = static_cast<int32_t>(blockIdx.x) * kBM;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t valid_end =
      onecat::vision::valid_token_end(total_tokens, cu_seqlens, num_images);
  if (tile_base >= valid_end) return;

  const onecat::vision::ImageSpan keys = onecat::vision::key_span_of_tile(
      tile_base, kBM, valid_end, cu_seqlens, num_images);
  const int32_t kv_begin = keys.begin;
  const int32_t kv_end = keys.end;

  // Stage Q[tile_base .. +kBM-1, head, 0..kD-1] (zero-pad rows >= valid_end & cols >= kD)
#pragma unroll 1
  for (int32_t idx = tid; idx < kBM * kDPadVec8; idx += kThreads) {
    const int32_t r = idx / kDPadVec8;
    const int32_t c8 = idx - r * kDPadVec8;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (tile_base + r < valid_end && c8 < kDVec8) {
      qv = __ldg(reinterpret_cast<const uint4*>(
          q +
          (static_cast<int64_t>(tile_base + r) * num_heads + head) * kD +
          c8 * 8));
    }
    *reinterpret_cast<uint4*>(&sm.s_q[r][c8 * 8]) = qv;
  }
  if (tid < kBM) {
    const onecat::vision::ImageSpan span = onecat::vision::image_span_of_token(
        tile_base + tid, valid_end, cu_seqlens, num_images);
    sm.s_q_lo[tid] = span.begin;
    sm.s_q_hi[tid] = span.end;
  }
  __syncthreads();

  const int32_t r0 = warp * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t lo0 = sm.s_q_lo[r0];
  const int32_t hi0 = sm.s_q_hi[r0];
  const int32_t lo1 = sm.s_q_lo[r1];
  const int32_t hi1 = sm.s_q_hi[r1];
  const float scale_log2 = softmax_scale * kLog2E;

  float o[kDBlocks][4];
#pragma unroll
  for (int db = 0; db < kDBlocks; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;

  for (int32_t kv0 = kv_begin; kv0 < kv_end; kv0 += kBN) {
    // 1. Streaming 128-bit load K[kBN x kDPad] into s_kv
#pragma unroll 1
    for (int32_t idx = tid; idx < kBN * kDPadVec8; idx += kThreads) {
      const int32_t r = idx / kDPadVec8;
      const int32_t c8 = idx - r * kDPadVec8;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      const int32_t kv_pos = kv0 + r;
      if (kv_pos < kv_end && c8 < kDVec8) {
        kv = ld_global_cs_u4(
            k + (static_cast<int64_t>(kv_pos) * num_heads + head) * kD + c8 * 8);
      }
      *reinterpret_cast<uint4*>(&sm.s_kv[r][c8 * 8]) = kv;
    }
    __syncthreads();

    // 2. S[16 x kBN] = Q[16 x kDPad] @ K[kBN x kDPad]^T via paired m16n8k8
    float s[kNb][4];
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
      s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
    }
#pragma unroll 1
    for (int dk = 0; dk < kDPad; dk += 16) {
      const int a_r = warp * 16 + (lane & 15);
      const int a_col = dk + (lane >> 4) * 8;
      const uint4 qa = ldmatrix_x4<false>(smem_u32_addr(&sm.s_q[a_r][a_col]));
#pragma unroll
      for (int nb = 0; nb < kNb; nb += 2) {
        const int b_r = nb * 8 + ((lane >> 4) * 8) + (lane & 7);
        const int b_col = dk + ((lane >> 3) & 1) * 8;
        const uint4 kb = ldmatrix_x4<false>(smem_u32_addr(&sm.s_kv[b_r][b_col]));
        mma_m16n8k8_pair_f16_f32(s[nb][0], s[nb][1], s[nb][2], s[nb][3],
                                 qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
        mma_m16n8k8_pair_f16_f32(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2],
                                 s[nb + 1][3], qa.x, qa.y, qa.z, qa.w,
                                 kb.z, kb.w);
      }
    }

    // 3. In-register per-image masked online softmax (zero SMEM for P!)
    float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
      const int32_t c0 = kv0 + nb * 8 + 2 * t;
      const int32_t c1 = c0 + 1;
      const bool ok00 = (c0 >= lo0 && c0 < hi0);
      const bool ok01 = (c1 >= lo0 && c1 < hi0);
      const bool ok10 = (c0 >= lo1 && c0 < hi1);
      const bool ok11 = (c1 >= lo1 && c1 < hi1);
      s[nb][0] = ok00 ? (s[nb][0] * scale_log2) : kNegInf;
      s[nb][1] = ok01 ? (s[nb][1] * scale_log2) : kNegInf;
      s[nb][2] = ok10 ? (s[nb][2] * scale_log2) : kNegInf;
      s[nb][3] = ok11 ? (s[nb][3] * scale_log2) : kNegInf;
      rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
      rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

    const bool has0 = (rm0 > -1e30f);
    const bool has1 = (rm1 > -1e30f);
    const float nm0 = has0 ? fmaxf(m0, rm0) : m0;
    const float nm1 = has1 ? fmaxf(m1, rm1) : m1;
    const float so0 = has0 ? ((l0 > 0.0f) ? fast_exp2_f32(m0 - nm0) : 0.0f) : 1.0f;
    const float so1 = has1 ? ((l1 > 0.0f) ? fast_exp2_f32(m1 - nm1) : 0.0f) : 1.0f;

    float pl0 = 0.0f, pl1 = 0.0f;
    uint32_t pf[kKb][4];
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
      s[nb][0] = (has0 && s[nb][0] > -1e30f) ? fast_exp2_f32(s[nb][0] - nm0) : 0.0f;
      s[nb][1] = (has0 && s[nb][1] > -1e30f) ? fast_exp2_f32(s[nb][1] - nm0) : 0.0f;
      s[nb][2] = (has1 && s[nb][2] > -1e30f) ? fast_exp2_f32(s[nb][2] - nm1) : 0.0f;
      s[nb][3] = (has1 && s[nb][3] > -1e30f) ? fast_exp2_f32(s[nb][3] - nm1) : 0.0f;
      pl0 += s[nb][0] + s[nb][1];
      pl1 += s[nb][2] + s[nb][3];
    }
    pl0 += __shfl_xor_sync(0xFFFFFFFFu, pl0, 1);
    pl0 += __shfl_xor_sync(0xFFFFFFFFu, pl0, 2);
    pl1 += __shfl_xor_sync(0xFFFFFFFFu, pl1, 1);
    pl1 += __shfl_xor_sync(0xFFFFFFFFu, pl1, 2);
    if (has0) {
      l0 = l0 * so0 + pl0;
      m0 = nm0;
    }
    if (has1) {
      l1 = l1 * so1 + pl1;
      m1 = nm1;
    }
#pragma unroll
    for (int kb = 0; kb < kKb; ++kb) {
      pf[kb][0] = pack_f2h2(s[kb * 2][0], s[kb * 2][1]);
      pf[kb][1] = pack_f2h2(s[kb * 2][2], s[kb * 2][3]);
      pf[kb][2] = pack_f2h2(s[kb * 2 + 1][0], s[kb * 2 + 1][1]);
      pf[kb][3] = pack_f2h2(s[kb * 2 + 1][2], s[kb * 2 + 1][3]);
    }
#pragma unroll
    for (int db = 0; db < kDBlocks; ++db) {
      o[db][0] *= so0; o[db][1] *= so0;
      o[db][2] *= so1; o[db][3] *= so1;
    }
    __syncthreads();

    // 4. Streaming 128-bit load V[kBN x kDPad] into shared s_kv
#pragma unroll 1
    for (int32_t idx = tid; idx < kBN * kDPadVec8; idx += kThreads) {
      const int32_t r = idx / kDPadVec8;
      const int32_t c8 = idx - r * kDPadVec8;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      const int32_t kv_pos = kv0 + r;
      if (kv_pos < kv_end && c8 < kDVec8) {
        vv = ld_global_cs_u4(
            v + (static_cast<int64_t>(kv_pos) * num_heads + head) * kD + c8 * 8);
      }
      *reinterpret_cast<uint4*>(&sm.s_kv[r][c8 * 8]) = vv;
    }
    __syncthreads();

    // 5. O += P @ V via ldmatrix.x4.trans + paired m16n8k8
#pragma unroll
    for (int kb = 0; kb < kKb; ++kb) {
      const int kv_k = kb * 16;
#pragma unroll
      for (int db = 0; db < kDBlocks; db += 2) {
        const int b_r = kv_k + (lane & 15);
        const int b_col = db * 8 + (lane >> 4) * 8;
        const uint4 vb = ldmatrix_x4<true>(smem_u32_addr(&sm.s_kv[b_r][b_col]));
        mma_m16n8k8_pair_f16_f32(o[db][0], o[db][1], o[db][2], o[db][3],
                                 pf[kb][0], pf[kb][1], pf[kb][2], pf[kb][3],
                                 vb.x, vb.y);
        mma_m16n8k8_pair_f16_f32(o[db + 1][0], o[db + 1][1], o[db + 1][2],
                                 o[db + 1][3], pf[kb][0], pf[kb][1], pf[kb][2],
                                 pf[kb][3], vb.z, vb.w);
      }
    }
    __syncthreads();
  }

  // 6. Epilogue: normalize through dead s_q, then coalesced 16B stores (< valid_end only!)
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
  for (int db = 0; db < kDBlocks; ++db) {
    const int d0 = db * 8 + 2 * t;
    if (d0 < kD) {
      *reinterpret_cast<half2*>(&sm.s_q[r0][d0]) =
          __floats2half2_rn(o[db][0] * inv0, o[db][1] * inv0);
      *reinterpret_cast<half2*>(&sm.s_q[r1][d0]) =
          __floats2half2_rn(o[db][2] * inv1, o[db][3] * inv1);
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int32_t idx = tid; idx < kBM * kDVec8; idx += kThreads) {
    const int32_t r = idx / kDVec8;
    const int32_t c8 = idx - r * kDVec8;
    if (tile_base + r < valid_end) {
      *reinterpret_cast<uint4*>(
          output +
          (static_cast<int64_t>(tile_base + r) * num_heads + head) * kD +
          c8 * 8) = *reinterpret_cast<const uint4*>(&sm.s_q[r][c8 * 8]);
    }
  }
}

template <int32_t kD, int32_t kBN>
OnecatStatus launch_vision_tc_impl(const __half* q, const __half* k,
                                   const __half* v, const int32_t* cu_seqlens,
                                   __half* output, int32_t total_tokens,
                                   int32_t num_images, int32_t num_heads,
                                   float softmax_scale, int32_t cur_dev,
                                   cudaStream_t cu) {
  static std::atomic<uint32_t> s_carveout_mask{0u};
  const uint32_t bit = 1u << ((cur_dev >= 0 ? cur_dev : 0) & 31);
  if ((s_carveout_mask.load(std::memory_order_acquire) & bit) == 0u) {
    cudaFuncSetAttribute(
        reinterpret_cast<const void*>(vision_varlen_sdpa_tc_sm75_kernel<kD, kBN>),
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    s_carveout_mask.fetch_or(bit, std::memory_order_release);
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(total_tokens, 64)),
                  static_cast<unsigned>(num_heads), 1u);
  vision_varlen_sdpa_tc_sm75_kernel<kD, kBN><<<grid, 128, 0, cu>>>(
      q, k, v, cu_seqlens, output, total_tokens, num_images, num_heads,
      softmax_scale);
  return check_kernel_launch("vision_varlen_sdpa_tc_sm75");
}

}  // namespace

namespace onecat::vision_detail {

OnecatStatus launch_varlen_flash_sdpa(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t total_tokens,
    int32_t num_images, int32_t num_heads, int32_t head_dim,
    float softmax_scale, int32_t cur_dev, cudaStream_t cu) {
  if (total_tokens <= 0 || num_images <= 0 || num_heads <= 0) return ONECAT_OK;
  if (!is_aligned16(q) || !is_aligned16(k) || !is_aligned16(v) ||
      !is_aligned16(output)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (head_dim == 64) {
    const uintptr_t addresses =
        reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
        reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(output);
    if (addresses % onecat::sm75::kVisionTc64Alignment == 0u) {
      return onecat::sm75::launch_vision_varlen_sdpa_tc64(
          q, k, v, cu_seqlens, output, total_tokens, num_images, num_heads,
          softmax_scale, cu);
    }
    return launch_vision_tc_impl<64, 64>(q, k, v, cu_seqlens, output,
                                         total_tokens, num_images, num_heads,
                                         softmax_scale, cur_dev, cu);
  }
  if (head_dim == 72) {
    return launch_vision_tc_impl<72, 64>(q, k, v, cu_seqlens, output,
                                         total_tokens, num_images, num_heads,
                                         softmax_scale, cur_dev, cu);
  }
  if (head_dim == 80) {
    return launch_vision_tc_impl<80, 64>(q, k, v, cu_seqlens, output,
                                         total_tokens, num_images, num_heads,
                                         softmax_scale, cur_dev, cu);
  }
  if (head_dim == 96) {
    return launch_vision_tc_impl<96, 64>(q, k, v, cu_seqlens, output,
                                         total_tokens, num_images, num_heads,
                                         softmax_scale, cur_dev, cu);
  }
  if (head_dim == 128) {
    return launch_vision_tc_impl<128, 32>(q, k, v, cu_seqlens, output,
                                          total_tokens, num_images, num_heads,
                                          softmax_scale, cur_dev, cu);
  }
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

extern "C" OnecatStatus onecat_vision_varlen_sdpa_tc_fp16(
    const OnecatVisionSdpaDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->total_tokens < 0 || desc->num_images < 0 || desc->num_heads < 0 ||
      desc->head_dim < 0 || desc->num_heads > 65535) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->total_tokens == 0 || desc->num_images == 0 ||
      desc->num_heads == 0 || desc->head_dim == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k == nullptr || desc->v == nullptr ||
      desc->cu_seqlens == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t d = desc->head_dim;
  const bool tc_dim_ok =
      (d == 64 || d == 72 || d == 80 || d == 96 || d == 128);
  const bool aligned = is_aligned16(desc->q) && is_aligned16(desc->k) &&
                       is_aligned16(desc->v) && is_aligned16(desc->output);
  if (!tc_dim_ok || !aligned) {
    return onecat_vision_varlen_sdpa_fp16(desc, stream);
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_varlen_sdpa_tc");
  }
  const float scale = (desc->softmax_scale > 0.0f)
                          ? desc->softmax_scale
                          : (1.0f / std::sqrt(static_cast<float>(d)));
  return onecat::vision_detail::launch_varlen_flash_sdpa(
      static_cast<const __half*>(desc->q),
      static_cast<const __half*>(desc->k),
      static_cast<const __half*>(desc->v), desc->cu_seqlens,
      static_cast<__half*>(desc->output), desc->total_tokens, desc->num_images,
      desc->num_heads, d, scale, dev, onecat::detail::unwrap_stream(stream));
}

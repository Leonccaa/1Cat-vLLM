// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 TensorCore Varlen Bidirectional Vision SDPA (D=64).
// Uses mma.sync.aligned.m16n8k16 + cp.async.cg + ldmatrix.x4/.trans + ex2.approx.ftz.f32.
// Br=64, Bc=64, 4 warps (128 threads), 2-stage K/V SMEM -> high occupancy on 108 SMs!
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0 on SM80.

#include "onecat/ops_vision.h"

#include "kernels/common/sm80_mma.cuh"
#include "kernels/vision/vision_common.cuh"
#include "runtime/internal.hpp"

#include <cstdint>
#include <float.h>

namespace {

using onecat::sm80::ceil_div;
using onecat::sm80::check_kernel_launch;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::ldmatrix_x4;
using onecat::sm80::mma_m16n8k16_f16;
using onecat::sm80::smem_u32_addr;
using onecat::vision::image_span_of_token;
using onecat::vision::key_span_of_tile;
using onecat::vision::valid_token_end;

constexpr int32_t kHeadDim = 64;
constexpr int32_t kVecsD = kHeadDim / 8;  // 8 uint4 per row
constexpr int32_t kBr = 64;               // 4 warps * 16 rows
constexpr int32_t kBc = 64;               // 8 tiles of 8 cols
constexpr int32_t kThreads = 128;
constexpr float kNegInf = -1e38f;
constexpr float kLog2E = 1.4426950408889634074f;

static __device__ __forceinline__ int swiz8(int r, int c8) {
  return r * kVecsD + (c8 ^ (r & 7));
}

static __device__ __forceinline__ float fast_exp2f(float x) {
  float r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
#else
  r = exp2f(x);
#endif
  return r;
}

static __device__ __forceinline__ uint32_t pack_f2h2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

static bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__global__ __launch_bounds__(kThreads, 4) void vision_varlen_sdpa_tc_sm80_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, const int32_t* __restrict__ cu_seqlens,
    half* __restrict__ output, int32_t total_tokens, int32_t num_images,
    int32_t num_heads, float softmax_scale) {
  __shared__ __align__(16) uint4 s_q[kBr * kVecsD];
  __shared__ __align__(16) uint4 s_k[kBc * kVecsD];
  __shared__ __align__(16) uint4 s_v[kBc * kVecsD];
  __shared__ int32_t s_q_lo[kBr];
  __shared__ int32_t s_q_hi[kBr];

  const int32_t tile_base = static_cast<int32_t>(blockIdx.x) * kBr;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t valid_end = valid_token_end(total_tokens, cu_seqlens, num_images);
  if (tile_base >= valid_end) return;

  const onecat::vision::ImageSpan keys =
      key_span_of_tile(tile_base, kBr, valid_end, cu_seqlens, num_images);
  const int32_t kv_begin = keys.begin;
  const int32_t kv_end = keys.end;

  // Stage Q tile with cp.async.cg into XOR-swizzled SMEM
  for (int idx = tid; idx < kBr * kVecsD; idx += kThreads) {
    const int r = idx >> 3;
    const int c8 = idx & 7;
    const int32_t tok = tile_base + r;
    const bool ok = (tok < valid_end);
    const half* gp =
        ok ? (q + (static_cast<int64_t>(tok) * num_heads + head) * kHeadDim + c8 * 8)
           : q;
    cp_async16_cg_zfill(&s_q[swiz8(r, c8)], gp, ok);
  }
  if (tid < kBr) {
    const onecat::vision::ImageSpan span =
        image_span_of_token(tile_base + tid, valid_end, cu_seqlens, num_images);
    s_q_lo[tid] = span.begin;
    s_q_hi[tid] = span.end;
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int32_t r0 = warp * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t lo0 = s_q_lo[r0], hi0 = s_q_hi[r0];
  const int32_t lo1 = s_q_lo[r1], hi1 = s_q_hi[r1];
  const float l2s = softmax_scale * kLog2E;

  const int q_r = warp * 16 + (lane & 15);
  const int l_hi = lane >> 4;
  const int kb_r = ((lane >> 4) * 8) + (lane & 7);
  const int kb_c = (lane >> 3) & 1;
  const int v_r = lane & 15;

  const uint32_t q_base[4] = {
      smem_u32_addr(&s_q[swiz8(q_r, 0 + l_hi)]),
      smem_u32_addr(&s_q[swiz8(q_r, 2 + l_hi)]),
      smem_u32_addr(&s_q[swiz8(q_r, 4 + l_hi)]),
      smem_u32_addr(&s_q[swiz8(q_r, 6 + l_hi)]),
  };
  const uint32_t k_base[4] = {
      smem_u32_addr(&s_k[swiz8(kb_r, 0 + kb_c)]),
      smem_u32_addr(&s_k[swiz8(kb_r, 2 + kb_c)]),
      smem_u32_addr(&s_k[swiz8(kb_r, 4 + kb_c)]),
      smem_u32_addr(&s_k[swiz8(kb_r, 6 + kb_c)]),
  };
  const uint32_t v_base[4] = {
      smem_u32_addr(&s_v[swiz8(v_r, 0 + l_hi)]),
      smem_u32_addr(&s_v[swiz8(v_r, 2 + l_hi)]),
      smem_u32_addr(&s_v[swiz8(v_r, 4 + l_hi)]),
      smem_u32_addr(&s_v[swiz8(v_r, 6 + l_hi)]),
  };
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kHeadDim * 2);

  auto issue_tile = [&](int32_t kv0, const half* src, uint4* dst) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * kThreads;
      const int c = idx >> 3;
      const int c8 = idx & 7;
      const int32_t pos = kv0 + c;
      const bool ok = (pos < kv_end);
      const half* gp =
          ok ? (src + (static_cast<int64_t>(pos) * num_heads + head) * kHeadDim + c8 * 8)
             : src;
      cp_async16_cg_zfill(&dst[swiz8(c, c8)], gp, ok);
    }
    cp_async_commit();
  };

  float o[8][4];
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;

  if (kv_begin < kv_end) {
    issue_tile(kv_begin, k, s_k);
    cp_async_wait<0>();
    __syncthreads();
  }

  for (int32_t kv0 = kv_begin; kv0 < kv_end; kv0 += kBc) {
    const bool has_nxt = (kv0 + kBc < kv_end);
    // Overlap V[kv0] copy with Q @ K^T
    issue_tile(kv0, v, s_v);

    union {
      float f[8][4];
      uint32_t u[4][4];
    } sp;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      sp.f[nb][0] = 0.0f; sp.f[nb][1] = 0.0f;
      sp.f[nb][2] = 0.0f; sp.f[nb][3] = 0.0f;
    }

#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      const uint4 qa = ldmatrix_x4<false>(q_base[s4]);
      const uint32_t kb_a = k_base[s4];
      const uint4 kb0 = ldmatrix_x4<false>(kb_a);
      const uint4 kb1 = ldmatrix_x4<false>(kb_a + 16u * kRowBytes);
      mma_m16n8k16_f16(sp.f[0][0], sp.f[0][1], sp.f[0][2], sp.f[0][3], qa.x, qa.y, qa.z, qa.w, kb0.x, kb0.y);
      mma_m16n8k16_f16(sp.f[1][0], sp.f[1][1], sp.f[1][2], sp.f[1][3], qa.x, qa.y, qa.z, qa.w, kb0.z, kb0.w);
      const uint4 kb2 = ldmatrix_x4<false>(kb_a + 32u * kRowBytes);
      mma_m16n8k16_f16(sp.f[2][0], sp.f[2][1], sp.f[2][2], sp.f[2][3], qa.x, qa.y, qa.z, qa.w, kb1.x, kb1.y);
      mma_m16n8k16_f16(sp.f[3][0], sp.f[3][1], sp.f[3][2], sp.f[3][3], qa.x, qa.y, qa.z, qa.w, kb1.z, kb1.w);
      const uint4 kb3 = ldmatrix_x4<false>(kb_a + 48u * kRowBytes);
      mma_m16n8k16_f16(sp.f[4][0], sp.f[4][1], sp.f[4][2], sp.f[4][3], qa.x, qa.y, qa.z, qa.w, kb2.x, kb2.y);
      mma_m16n8k16_f16(sp.f[5][0], sp.f[5][1], sp.f[5][2], sp.f[5][3], qa.x, qa.y, qa.z, qa.w, kb2.z, kb2.w);
      mma_m16n8k16_f16(sp.f[6][0], sp.f[6][1], sp.f[6][2], sp.f[6][3], qa.x, qa.y, qa.z, qa.w, kb3.x, kb3.y);
      mma_m16n8k16_f16(sp.f[7][0], sp.f[7][1], sp.f[7][2], sp.f[7][3], qa.x, qa.y, qa.z, qa.w, kb3.z, kb3.w);
    }

    // Finish V[kv0], then overlap K[kv0 + kBc] with softmax + P @ V
    cp_async_wait<0>();
    __syncthreads();
    if (has_nxt) {
      issue_tile(kv0 + kBc, k, s_k);
    }

    float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int32_t p0 = kv0 + nb * 8 + 2 * t;
      const int32_t p1 = p0 + 1;
      if (!(p0 < kv_end && p0 >= lo0 && p0 < hi0)) sp.f[nb][0] = kNegInf;
      if (!(p1 < kv_end && p1 >= lo0 && p1 < hi0)) sp.f[nb][1] = kNegInf;
      if (!(p0 < kv_end && p0 >= lo1 && p0 < hi1)) sp.f[nb][2] = kNegInf;
      if (!(p1 < kv_end && p1 >= lo1 && p1 < hi1)) sp.f[nb][3] = kNegInf;
      rm0 = fmaxf(rm0, fmaxf(sp.f[nb][0], sp.f[nb][1]));
      rm1 = fmaxf(rm1, fmaxf(sp.f[nb][2], sp.f[nb][3]));
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const bool has0 = (rm0 > -1e30f);
    const bool has1 = (rm1 > -1e30f);
    const float nm0 = has0 ? fmaxf(m0, rm0) : m0;
    const float nm1 = has1 ? fmaxf(m1, rm1) : m1;
    const float nm0_sc = (nm0 > -1e30f) ? (nm0 * l2s) : 0.0f;
    const float nm1_sc = (nm1 > -1e30f) ? (nm1 * l2s) : 0.0f;
    if (__any_sync(0xffffffffu, (nm0 != m0) || (nm1 != m1))) {
      const float so0 =
          (!has0 || nm0 == m0) ? 1.0f : ((m0 > -1e30f) ? fast_exp2f(fmaf(m0, l2s, -nm0_sc)) : 0.0f);
      const float so1 =
          (!has1 || nm1 == m1) ? 1.0f : ((m1 > -1e30f) ? fast_exp2f(fmaf(m1, l2s, -nm1_sc)) : 0.0f);
      l0 *= so0;
      l1 *= so1;
#pragma unroll
      for (int db = 0; db < 8; ++db) {
        o[db][0] *= so0; o[db][1] *= so0;
        o[db][2] *= so1; o[db][3] *= so1;
      }
    }

    float pl0 = 0.0f, pl1 = 0.0f;
#pragma unroll
    for (int kb_i = 0; kb_i < 4; ++kb_i) {
      const float e00 = has0 && (sp.f[kb_i * 2 + 0][0] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 0][0], l2s, -nm0_sc)) : 0.0f;
      const float e01 = has0 && (sp.f[kb_i * 2 + 0][1] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 0][1], l2s, -nm0_sc)) : 0.0f;
      const float e02 = has1 && (sp.f[kb_i * 2 + 0][2] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 0][2], l2s, -nm1_sc)) : 0.0f;
      const float e03 = has1 && (sp.f[kb_i * 2 + 0][3] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 0][3], l2s, -nm1_sc)) : 0.0f;
      const float e10 = has0 && (sp.f[kb_i * 2 + 1][0] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 1][0], l2s, -nm0_sc)) : 0.0f;
      const float e11 = has0 && (sp.f[kb_i * 2 + 1][1] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 1][1], l2s, -nm0_sc)) : 0.0f;
      const float e12 = has1 && (sp.f[kb_i * 2 + 1][2] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 1][2], l2s, -nm1_sc)) : 0.0f;
      const float e13 = has1 && (sp.f[kb_i * 2 + 1][3] > -1e30f) ? fast_exp2f(fmaf(sp.f[kb_i * 2 + 1][3], l2s, -nm1_sc)) : 0.0f;
      pl0 += (e00 + e01) + (e10 + e11);
      pl1 += (e02 + e03) + (e12 + e13);
      sp.u[kb_i][0] = pack_f2h2(e00, e01);
      sp.u[kb_i][1] = pack_f2h2(e02, e03);
      sp.u[kb_i][2] = pack_f2h2(e10, e11);
      sp.u[kb_i][3] = pack_f2h2(e12, e13);
    }
    pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
    pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
    pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
    pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
    if (has0) { l0 += pl0; m0 = nm0; }
    if (has1) { l1 += pl1; m1 = nm1; }

    // P @ V (m16n8k16)
#pragma unroll
    for (int kb_i = 0; kb_i < 4; ++kb_i) {
      const uint32_t row_off = static_cast<uint32_t>(kb_i * 16u * kRowBytes);
      const uint32_t pa0 = sp.u[kb_i][0];
      const uint32_t pa1 = sp.u[kb_i][1];
      const uint32_t pa2 = sp.u[kb_i][2];
      const uint32_t pa3 = sp.u[kb_i][3];
      const uint4 vb0 = ldmatrix_x4<true>(v_base[0] + row_off);
      const uint4 vb1 = ldmatrix_x4<true>(v_base[1] + row_off);
      mma_m16n8k16_f16(o[0][0], o[0][1], o[0][2], o[0][3], pa0, pa1, pa2, pa3, vb0.x, vb0.y);
      mma_m16n8k16_f16(o[1][0], o[1][1], o[1][2], o[1][3], pa0, pa1, pa2, pa3, vb0.z, vb0.w);
      const uint4 vb2 = ldmatrix_x4<true>(v_base[2] + row_off);
      mma_m16n8k16_f16(o[2][0], o[2][1], o[2][2], o[2][3], pa0, pa1, pa2, pa3, vb1.x, vb1.y);
      mma_m16n8k16_f16(o[3][0], o[3][1], o[3][2], o[3][3], pa0, pa1, pa2, pa3, vb1.z, vb1.w);
      const uint4 vb3 = ldmatrix_x4<true>(v_base[3] + row_off);
      mma_m16n8k16_f16(o[4][0], o[4][1], o[4][2], o[4][3], pa0, pa1, pa2, pa3, vb2.x, vb2.y);
      mma_m16n8k16_f16(o[5][0], o[5][1], o[5][2], o[5][3], pa0, pa1, pa2, pa3, vb2.z, vb2.w);
      mma_m16n8k16_f16(o[6][0], o[6][1], o[6][2], o[6][3], pa0, pa1, pa2, pa3, vb3.x, vb3.y);
      mma_m16n8k16_f16(o[7][0], o[7][1], o[7][2], o[7][3], pa0, pa1, pa2, pa3, vb3.z, vb3.w);
    }

    if (has_nxt) cp_async_wait<0>();
    __syncthreads();
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int32_t tok0 = tile_base + r0;
  const int32_t tok1 = tile_base + r1;
  const bool ok0 = (tok0 < valid_end);
  const bool ok1 = (tok1 < valid_end);
  const int64_t base0 = ok0 ? ((static_cast<int64_t>(tok0) * num_heads + head) * kHeadDim) : 0;
  const int64_t base1 = ok1 ? ((static_cast<int64_t>(tok1) * num_heads + head) * kHeadDim) : 0;

#pragma unroll
  for (int db = 0; db < 8; ++db) {
    const int d0 = db * 8 + 2 * t;
    if (ok0) {
      *reinterpret_cast<half2*>(output + base0 + d0) =
          __floats2half2_rn(o[db][0] * inv_l0, o[db][1] * inv_l0);
    }
    if (ok1) {
      *reinterpret_cast<half2*>(output + base1 + d0) =
          __floats2half2_rn(o[db][2] * inv_l1, o[db][3] * inv_l1);
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_vision_varlen_sdpa_tc_fp16(
    const OnecatVisionSdpaDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->total_tokens < 0 || desc->num_images < 0 || desc->num_heads < 0 ||
      desc->num_heads > 65535) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->head_dim != kHeadDim) {
    onecat::detail::set_last_error(
        "vision_varlen_sdpa_tc: only head_dim 64 is supported");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->total_tokens == 0 || desc->num_images == 0 ||
      desc->num_heads == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k == nullptr || desc->v == nullptr ||
      desc->cu_seqlens == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!is_aligned16(desc->q) || !is_aligned16(desc->k) ||
      !is_aligned16(desc->v) || !is_aligned16(desc->output)) {
    return onecat_vision_varlen_sdpa_fp16(desc, stream);
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(dg.err);
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->total_tokens, kBr)),
                  static_cast<unsigned>(desc->num_heads), 1u);
  vision_varlen_sdpa_tc_sm80_kernel<<<grid, kThreads, 0,
                                      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->q), static_cast<const half*>(desc->k),
      static_cast<const half*>(desc->v), desc->cu_seqlens,
      static_cast<half*>(desc->output), desc->total_tokens, desc->num_images,
      desc->num_heads, desc->softmax_scale);
  return check_kernel_launch("vision_varlen_sdpa_tc_sm80_kernel");
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Volta SM70 PagedAttention m8n8k4 helpers layered over paged_attn_core.cuh.
#pragma once

#include "kernels/attention/paged_attn_core.cuh"
#include "../common/sm70_common.cuh"

// ============================================================================
// Fast Prefill Path (max_q_len > 8): Volta SM70 HMMA884 Flash-V100 Prefill
// Uses native Volta Tensor Cores (mma.sync.aligned.m8n8k4) for BOTH S = Q @ K^T
// and O += P @ V across D = 64, 128, 256 and FP16 / INT8 (#1740) / FP8 KV.
// Tile: BM = 64, BN = 32, 8 warps (256 threads), D_chunk = min(D, 128).
// Static SMEM <= 45.6 KiB (<= 48 KiB), explicit scalar regs -> lmem == 0!
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
static __device__ __forceinline__ void mma_m8n8k4_rc(float& c0, float& c1, float& c2,
                                              float& c3, float& c4, float& c5,
                                              float& c6, float& c7, uint32_t a0,
                                              uint32_t a1, uint32_t b0,
                                              uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m8n8k4_rr(float& c0, float& c1, float& c2,
                                              float& c3, float& c4, float& c5,
                                              float& c6, float& c7, uint32_t a0,
                                              uint32_t a1, uint32_t b0,
                                              uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
static __device__ __forceinline__ void mma_m8n8k4_rc(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
static __device__ __forceinline__ void mma_m8n8k4_rr(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
#endif

struct MmaTile8x32 {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void scale_rows(float a_even, float a_odd) {
    v0 *= a_even;
    v1 *= a_even;
    v4 *= a_even;
    v5 *= a_even;
    v2 *= a_odd;
    v3 *= a_odd;
    v6 *= a_odd;
    v7 *= a_odd;
  }

  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t stride,
                                                  int32_t r_e, int32_t r_o,
                                                  int32_t col_base,
                                                  float inv_l_e,
                                                  float inv_l_o) const {
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 0) =
        __floats2half2_rn(v0 * inv_l_e, v1 * inv_l_e);
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 4) =
        __floats2half2_rn(v4 * inv_l_e, v5 * inv_l_e);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 0) =
        __floats2half2_rn(v2 * inv_l_o, v3 * inv_l_o);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 4) =
        __floats2half2_rn(v6 * inv_l_o, v7 * inv_l_o);
  }

  __device__ __forceinline__ void store_fp32_global(
      float* dst_e, float* dst_o, bool active_e, bool active_o,
      int32_t col_base, float inv_l_e, float inv_l_o) const {
    if (active_e) {
      *reinterpret_cast<float2*>(dst_e + col_base + 0) =
          make_float2(v0 * inv_l_e, v1 * inv_l_e);
      *reinterpret_cast<float2*>(dst_e + col_base + 4) =
          make_float2(v4 * inv_l_e, v5 * inv_l_e);
    }
    if (active_o) {
      *reinterpret_cast<float2*>(dst_o + col_base + 0) =
          make_float2(v2 * inv_l_o, v3 * inv_l_o);
      *reinterpret_cast<float2*>(dst_o + col_base + 4) =
          make_float2(v6 * inv_l_o, v7 * inv_l_o);
    }
  }
};

static __device__ __forceinline__ void pv_2cta_rescale_only(
    MmaTile8x32& o, int32_t rt, const float* row_scale, int32_t lane) {
  const int32_t r0 = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
  const float s0 = row_scale[r0];
  const float s1 = row_scale[r0 + 2];
  if (s0 != 1.0f || s1 != 1.0f) {
    o.scale_rows(s0, s1);
  }
}

template <int32_t kPStride, bool kPSwizzle>
static __device__ __forceinline__ void pv_2cta_mma_step(
    MmaTile8x32& o, uint32_t p_nz_mask, int32_t rt, const __half* s_p,
    int32_t a_row, int32_t g, uint2 vh) {
  if ((p_nz_mask & (1u << rt)) != 0u) {
    const int32_t pg = kPSwizzle ? (g ^ a_row) : g;
    const uint2 pa =
        *reinterpret_cast<const uint2*>(s_p + (rt * 8 + a_row) * kPStride +
                                        (pg << 2));
    o.mma_rr(pa.x, pa.y, vh.x, vh.y);
  }
}

template <int kHeadDim>
struct FlashOAccum;

template <>
struct FlashOAccum<64> {
  MmaTile8x32 t0, t1;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t r_e,
                                                  int32_t r_o, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 64, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 64, r_e, r_o, 32 + c0, inv_e, inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(float* dst_e, float* dst_o,
                                                    bool active_e,
                                                    bool active_o, int32_t c0,
                                                    float inv_e,
                                                    float inv_o) const {
    t0.store_fp32_global(dst_e, dst_o, active_e, active_o, 0 + c0, inv_e,
                         inv_o);
    t1.store_fp32_global(dst_e, dst_o, active_e, active_o, 32 + c0, inv_e,
                         inv_o);
  }
};

template <>
struct FlashOAccum<128> {
  MmaTile8x32 t0, t1, t2, t3;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
    t3.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o);
    t3.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t r_e,
                                                  int32_t r_o, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 128, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 128, r_e, r_o, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(dst, 128, r_e, r_o, 64 + c0, inv_e, inv_o);
    t3.store_half_smem(dst, 128, r_e, r_o, 96 + c0, inv_e, inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(float* dst_e, float* dst_o,
                                                    bool active_e,
                                                    bool active_o, int32_t c0,
                                                    float inv_e,
                                                    float inv_o) const {
    t0.store_fp32_global(dst_e, dst_o, active_e, active_o, 0 + c0, inv_e,
                         inv_o);
    t1.store_fp32_global(dst_e, dst_o, active_e, active_o, 32 + c0, inv_e,
                         inv_o);
    t2.store_fp32_global(dst_e, dst_o, active_e, active_o, 64 + c0, inv_e,
                         inv_o);
    t3.store_fp32_global(dst_e, dst_o, active_e, active_o, 96 + c0, inv_e,
                         inv_o);
  }
};

template <>
struct FlashOAccum<256> {
  MmaTile8x32 t0, t1, t2, t3, t4, t5, t6, t7;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
    t3.zero();
    t4.zero();
    t5.zero();
    t6.zero();
    t7.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o);
    t3.scale_rows(a_e, a_o);
    t4.scale_rows(a_e, a_o);
    t5.scale_rows(a_e, a_o);
    t6.scale_rows(a_e, a_o);
    t7.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t r_e,
                                                  int32_t r_o, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 256, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 256, r_e, r_o, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(dst, 256, r_e, r_o, 64 + c0, inv_e, inv_o);
    t3.store_half_smem(dst, 256, r_e, r_o, 96 + c0, inv_e, inv_o);
    t4.store_half_smem(dst, 256, r_e, r_o, 128 + c0, inv_e, inv_o);
    t5.store_half_smem(dst, 256, r_e, r_o, 160 + c0, inv_e, inv_o);
    t6.store_half_smem(dst, 256, r_e, r_o, 192 + c0, inv_e, inv_o);
    t7.store_half_smem(dst, 256, r_e, r_o, 224 + c0, inv_e, inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(float* dst_e, float* dst_o,
                                                    bool active_e,
                                                    bool active_o, int32_t c0,
                                                    float inv_e,
                                                    float inv_o) const {
    t0.store_fp32_global(dst_e, dst_o, active_e, active_o, 0 + c0, inv_e,
                         inv_o);
    t1.store_fp32_global(dst_e, dst_o, active_e, active_o, 32 + c0, inv_e,
                         inv_o);
    t2.store_fp32_global(dst_e, dst_o, active_e, active_o, 64 + c0, inv_e,
                         inv_o);
    t3.store_fp32_global(dst_e, dst_o, active_e, active_o, 96 + c0, inv_e,
                         inv_o);
    t4.store_fp32_global(dst_e, dst_o, active_e, active_o, 128 + c0, inv_e,
                         inv_o);
    t5.store_fp32_global(dst_e, dst_o, active_e, active_o, 160 + c0, inv_e,
                         inv_o);
    t6.store_fp32_global(dst_e, dst_o, active_e, active_o, 192 + c0, inv_e,
                         inv_o);
    t7.store_fp32_global(dst_e, dst_o, active_e, active_o, 224 + c0, inv_e,
                         inv_o);
  }
};

template <int kHeadDim, int kDChunk>
static __device__ __forceinline__ void qk_accumulate_chunk(
    MmaTile8x32& s_acc, const __half* __restrict__ s_q,
    const __half* __restrict__ s_kv, int32_t q_row, int32_t k_row,
    int32_t d_chunk_c4_base) {
  constexpr int32_t kC4Steps = kDChunk / 4;
  const __half* q_row_ptr = s_q + q_row * kHeadDim;
  const __half* k_row_ptr = s_kv + k_row * kDChunk;
  const int32_t qm = swizzle_c4(q_row, 0);
  const int32_t km = swizzle_c4(k_row, 0);
#pragma unroll 4
  for (int32_t dc4 = 0; dc4 < kC4Steps; ++dc4) {
    const uint2 qa = *reinterpret_cast<const uint2*>(
        q_row_ptr + ((d_chunk_c4_base + dc4) ^ qm) * 4);
    const uint2 kb =
        *reinterpret_cast<const uint2*>(k_row_ptr + (dc4 ^ km) * 4);
    s_acc.mma_rc(qa.x, qa.y, kb.x, kb.y);
  }
}

// Dual-accumulator QK^T HMMA884 inner loop: interleaves even & odd K-slices
// across two independent accumulators to break Volta's 8-cycle HMMA RAW stall.
template <int kHeadDim, int kDChunk>
static __device__ __forceinline__ void qk_accumulate_chunk_dual(
    MmaTile8x32& s_acc, const __half* __restrict__ s_q,
    const __half* __restrict__ s_kv, int32_t q_row, int32_t k_row,
    int32_t d_chunk_c4_base) {
  constexpr int32_t kC4Steps = kDChunk / 4;
  const __half* q_row_ptr = s_q + q_row * kHeadDim;
  const __half* k_row_ptr = s_kv + k_row * kDChunk;
  MmaTile8x32 s_odd;
  s_odd.zero();
#pragma unroll
  for (int32_t dc4 = 0; dc4 < kC4Steps; dc4 += 2) {
    const uint2 qa0 = *reinterpret_cast<const uint2*>(
        q_row_ptr + swizzle_c4(q_row, d_chunk_c4_base + dc4) * 4);
    const uint2 kb0 =
        *reinterpret_cast<const uint2*>(k_row_ptr + swizzle_c4(k_row, dc4) * 4);
    const uint2 qa1 = *reinterpret_cast<const uint2*>(
        q_row_ptr + swizzle_c4(q_row, d_chunk_c4_base + dc4 + 1) * 4);
    const uint2 kb1 = *reinterpret_cast<const uint2*>(
        k_row_ptr + swizzle_c4(k_row, dc4 + 1) * 4);
    s_acc.mma_rc(qa0.x, qa0.y, kb0.x, kb0.y);
    s_odd.mma_rc(qa1.x, qa1.y, kb1.x, kb1.y);
  }
  s_acc.v0 += s_odd.v0;
  s_acc.v1 += s_odd.v1;
  s_acc.v2 += s_odd.v2;
  s_acc.v3 += s_odd.v3;
  s_acc.v4 += s_odd.v4;
  s_acc.v5 += s_odd.v5;
  s_acc.v6 += s_odd.v6;
  s_acc.v7 += s_odd.v7;
}

static __device__ __forceinline__ void pv_accumulate_2tiles(
    MmaTile8x32& t0, MmaTile8x32& t1, const __half* __restrict__ s_p_row,
    const __half* __restrict__ s_kv, int32_t base_c4, int32_t v_k_sub) {
#pragma unroll
  for (int32_t kt = 0; kt < 32; kt += 4) {
    const uint2 pa = *reinterpret_cast<const uint2*>(s_p_row + kt);
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 64;
    const uint2 vb0 = *reinterpret_cast<const uint2*>(
        v_ptr + swizzle_c4(v_row, 0 + base_c4) * 4);
    const uint2 vb1 = *reinterpret_cast<const uint2*>(
        v_ptr + swizzle_c4(v_row, 8 + base_c4) * 4);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
  }
}

static __device__ __forceinline__ void pv_accumulate_4tiles(
    MmaTile8x32& t0, MmaTile8x32& t1, MmaTile8x32& t2, MmaTile8x32& t3,
    const __half* __restrict__ s_p_row, const __half* __restrict__ s_kv,
    int32_t base_c4, int32_t v_k_sub) {
#pragma unroll 2
  for (int32_t kt = 0; kt < 32; kt += 4) {
    const uint2 pa = *reinterpret_cast<const uint2*>(s_p_row + kt);
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 128;
    const int32_t vm = swizzle_c4(v_row, 0);
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_ptr + ((0 + base_c4) ^ vm) * 4);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_ptr + ((8 + base_c4) ^ vm) * 4);
    const uint2 vb2 =
        *reinterpret_cast<const uint2*>(v_ptr + ((16 + base_c4) ^ vm) * 4);
    const uint2 vb3 =
        *reinterpret_cast<const uint2*>(v_ptr + ((24 + base_c4) ^ vm) * 4);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
    t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
  }
}

namespace onecat::paged_attn_detail {
// Prefill at head_dim 128 with all query heads of a KV head in one tile and split KV.
// `handled` stays false when the request is not one it takes.
OnecatStatus try_launch_paged_prefill_d128(const OnecatPagedAttnDesc* desc, int cur_dev,
                                           cudaStream_t cu_stream, bool& handled);
}  // namespace onecat::paged_attn_detail

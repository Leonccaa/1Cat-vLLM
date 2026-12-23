// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Vision: Volta SM70 HMMA884 Bidirectional & Causal
// FlashAttention-2 for Dense Vision/DiT Transformers (D = 64, 128).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero local-memory spill
// (lmem == 0B), FP32 QK/PV accumulation & FP32 online softmax.

#include "../common/sm70_common.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace onecat::vision_detail {

namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
__device__ __forceinline__ void mma_m8n8k4_rc(float& c0, float& c1, float& c2,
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

__device__ __forceinline__ void mma_m8n8k4_rr(float& c0, float& c1, float& c2,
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
__device__ __forceinline__ void mma_m8n8k4_rc(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
__device__ __forceinline__ void mma_m8n8k4_rr(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
#endif

__device__ __forceinline__ float flash_exp2(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ int32_t swz_c4(int32_t row, int32_t c4) {
  const int32_t m =
      (row & 1) | ((row & 2) << 2) | ((row & 8) >> 2) | ((row & 16) >> 2);
  return c4 ^ m;
}

__device__ __forceinline__ int32_t swz_c8(int32_t row, int32_t c8) {
  return c8 ^ ((row & 3) | ((((row >> 2) ^ (row >> 3)) & 1) << 2));
}

__device__ __forceinline__ int32_t swz_v_c4(int32_t row, int32_t c4) {
  return c4 ^ ((row & 1) | ((row & 2) << 2));
}

__device__ __forceinline__ uint32_t pack_half2_rn(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  uint32_t u;
  memcpy(&u, &h, sizeof(u));
  return u;
}

__device__ __forceinline__ uint4 scale_u4_f16(uint4 v, float sc) {
  auto s1 = [&](uint32_t u) -> uint32_t {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    const float2 f = __half22float2(h);
    const half2 o = __floats2half2_rn(f.x * sc, f.y * sc);
    uint32_t r;
    memcpy(&r, &o, sizeof(r));
    return r;
  };
  return make_uint4(s1(v.x), s1(v.y), s1(v.z), s1(v.w));
}

struct PRegTile {
  uint32_t a0, a1, a2, a3;
};

__device__ __forceinline__ float row_max_8(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  return v;
}

__device__ __forceinline__ float row_sum_8(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  return v;
}

struct Mma8x32 {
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

  __device__ __forceinline__ void scale_rows(float ae, float ao) {
    v0 *= ae;
    v1 *= ae;
    v4 *= ae;
    v5 *= ae;
    v2 *= ao;
    v3 *= ao;
    v6 *= ao;
    v7 *= ao;
  }

  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t stride,
                                                  int32_t re, int32_t ro,
                                                  int32_t c_base, float inv_e,
                                                  float inv_o) const {
    *reinterpret_cast<half2*>(dst + re * stride + c_base + 0) =
        __floats2half2_rn(v0 * inv_e, v1 * inv_e);
    *reinterpret_cast<half2*>(dst + re * stride + c_base + 4) =
        __floats2half2_rn(v4 * inv_e, v5 * inv_e);
    *reinterpret_cast<half2*>(dst + ro * stride + c_base + 0) =
        __floats2half2_rn(v2 * inv_o, v3 * inv_o);
    *reinterpret_cast<half2*>(dst + ro * stride + c_base + 4) =
        __floats2half2_rn(v6 * inv_o, v7 * inv_o);
  }
};

template <int kHeadDim>
struct DenseOAccum;

template <>
struct DenseOAccum<64> {
  Mma8x32 t0, t1;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
  }
  __device__ __forceinline__ void scale_rows(float ae, float ao) {
    t0.scale_rows(ae, ao);
    t1.scale_rows(ae, ao);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t re,
                                                  int32_t ro, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 64, re, ro, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 64, re, ro, 32 + c0, inv_e, inv_o);
  }
};

template <>
struct DenseOAccum<128> {
  Mma8x32 t0, t1, t2, t3;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
    t3.zero();
  }
  __device__ __forceinline__ void scale_rows(float ae, float ao) {
    t0.scale_rows(ae, ao);
    t1.scale_rows(ae, ao);
    t2.scale_rows(ae, ao);
    t3.scale_rows(ae, ao);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t re,
                                                  int32_t ro, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 128, re, ro, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 128, re, ro, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(dst, 128, re, ro, 64 + c0, inv_e, inv_o);
    t3.store_half_smem(dst, 128, re, ro, 96 + c0, inv_e, inv_o);
  }
};

template <int kHeadDim>
struct FlashSmem;

// D = 128: BM = 128, BN = 64, 512 threads (16 warps/SM, 1 CTA/SM).
// Separate K and V tiles cut barriers to 2 per 64-token KV tile and halve HBM
// K/V traffic relative to BM = 64 (83,968 B <= 96 KiB SM70 dynamic SMEM).
template <>
struct FlashSmem<128> {
  static constexpr int32_t kBM = 128;
  static constexpr int32_t kThreads = 512;
  static constexpr int32_t kMinBlocks = 1;
  alignas(16) __half Q[128][128];
  alignas(16) __half K[64][128];
  alignas(16) __half V[64][128];
  alignas(16) __half P[128][72];
};

// D = 64: BM = 64, BN = 64, 256 threads (2 CTAs/SM = 16 warps/SM).
// Separate K and V tiles: 33,792 B * 2 = 67,584 B <= 96 KiB SM70 SMEM.
template <>
struct FlashSmem<64> {
  static constexpr int32_t kBM = 64;
  static constexpr int32_t kThreads = 256;
  static constexpr int32_t kMinBlocks = 2;
  alignas(16) __half Q[64][64];
  alignas(16) __half K[64][64];
  alignas(16) __half V[64][64];
  alignas(16) __half P[64][72];
};

template <int kHeadDim>
__device__ __forceinline__ void store_2u4(__half (&dst)[64][kHeadDim],
                                          int32_t r0, int32_t c8, uint4 v0,
                                          uint4 v1) {
  *reinterpret_cast<uint2*>(&dst[r0][swz_c4(r0, c8 * 2 + 0) * 4]) =
      make_uint2(v0.x, v0.y);
  *reinterpret_cast<uint2*>(&dst[r0][swz_c4(r0, c8 * 2 + 1) * 4]) =
      make_uint2(v0.z, v0.w);
  *reinterpret_cast<uint2*>(&dst[r0 + 32][swz_c4(r0 + 32, c8 * 2 + 0) * 4]) =
      make_uint2(v1.x, v1.y);
  *reinterpret_cast<uint2*>(&dst[r0 + 32][swz_c4(r0 + 32, c8 * 2 + 1) * 4]) =
      make_uint2(v1.z, v1.w);
}

// Single-loop 2-barrier software-pipelined Volta SM70 HMMA884 FlashAttention-2.
// Keeping one unified loop holds register pressure <= 102 regs/thread with 0B
// spill so V prefetch fully overlaps QK MMA and next-K prefetch overlaps PV.
template <int kHeadDim, bool kCausal>
__global__ __launch_bounds__(FlashSmem<kHeadDim>::kThreads,
                             FlashSmem<kHeadDim>::kMinBlocks)
    void dense_flash_v100_bn64_kernel(
        const __half* __restrict__ q_base, const __half* __restrict__ k_base,
        const __half* __restrict__ v_base, __half* __restrict__ out_base,
        int32_t seq, int32_t heads, float scale_log2) {
  using Smem = FlashSmem<kHeadDim>;
  constexpr int32_t kBM = Smem::kBM;
  constexpr int32_t kBN = 64;
  constexpr int32_t kThreads = Smem::kThreads;
  constexpr int32_t kCols8 = kHeadDim / 8;
  constexpr int32_t kCols8Shift = (kHeadDim == 128) ? 4 : 3;
  constexpr int32_t kC4Steps = kHeadDim / 4;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<Smem*>(smem_raw);

  const int32_t bh = static_cast<int32_t>(blockIdx.z);
  const int32_t b = bh / heads;
  const int32_t h = bh - b * heads;
  const int32_t q_tile_idx =
      kCausal
          ? ((static_cast<int32_t>(gridDim.x) - 1) -
             static_cast<int32_t>(blockIdx.x))
          : static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile_base = q_tile_idx * kBM;
  if (q_tile_base >= seq) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r0 = tid >> kCols8Shift;
  const int32_t c8 = tid & (kCols8 - 1);

  const int64_t head_stride = static_cast<int64_t>(seq) * kHeadDim;
  const __half* q_head = q_base + static_cast<int64_t>(bh) * head_stride;
  const __half* k_head = k_base + static_cast<int64_t>(bh) * head_stride;
  const __half* v_head = v_base + static_cast<int64_t>(bh) * head_stride;

  const int32_t kv_end = kCausal ? min(seq, q_tile_base + kBM) : seq;
  const int32_t full_limit = kCausal ? (q_tile_base + 1) : seq;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  // Stage Q[q_tile_base .. +kBM-1, 0..D-1] into swizzled sm.Q.
  constexpr int32_t kQTotal8 = kBM * kCols8;
#pragma unroll
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g >> kCols8Shift;
    const int32_t col8 = g & (kCols8 - 1);
    const uint4 raw =
        (q_tile_base + r < seq)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q_head + static_cast<int64_t>(q_tile_base + r) * kHeadDim +
                  col8 * 8))
            : z4;
    *reinterpret_cast<uint2*>(&sm.Q[r][swz_c4(r, col8 * 2 + 0) * 4]) =
        make_uint2(raw.x, raw.y);
    *reinterpret_cast<uint2*>(&sm.Q[r][swz_c4(r, col8 * 2 + 1) * 4]) =
        make_uint2(raw.z, raw.w);
  }

  // Preload K tile 0 into sm.K before entering the unified 2-barrier loop.
  if (kv_end > 0) {
    const uint4 k0 =
        (r0 < seq) ? __ldg(reinterpret_cast<const uint4*>(
                         k_head + static_cast<int64_t>(r0) * kHeadDim + c8 * 8))
                   : z4;
    const uint4 k1 =
        (r0 + 32 < seq)
            ? __ldg(reinterpret_cast<const uint4*>(
                  k_head + static_cast<int64_t>(r0 + 32) * kHeadDim + c8 * 8))
            : z4;
    store_2u4<kHeadDim>(sm.K, r0, c8, k0, k1);
  }
  __syncthreads();

  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = warp * 8 + in_quad;
  const int32_t k_row_smem0 = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t k_row_smem1 = k_row_smem0 + 32;
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  const int32_t qm = swz_c4(q_row_smem, 0);
  const int32_t k0m = swz_c4(k_row_smem0, 0);
  const int32_t k1m = swz_c4(k_row_smem1, 0);
  const int32_t hi_e = kCausal ? min(seq, q_tile_base + r_e + 1) : seq;
  const int32_t hi_o = kCausal ? min(seq, q_tile_base + r_o + 1) : seq;

  DenseOAccum<kHeadDim> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX;
  float l_e = 0.0f;
  float m_o = -FLT_MAX;
  float l_o = 0.0f;

#pragma unroll 1
  for (int32_t kv_tile = 0; kv_tile < kv_end; kv_tile += kBN) {
    // Issue V global loads BEFORE QK MMA so memory latency hides behind HMMA.
    const int32_t vr0 = kv_tile + r0;
    const int32_t vr1 = vr0 + 32;
    const uint4 v0 =
        (vr0 < seq) ? __ldg(reinterpret_cast<const uint4*>(
                          v_head + static_cast<int64_t>(vr0) * kHeadDim +
                          c8 * 8))
                    : z4;
    const uint4 v1 =
        (vr1 < seq) ? __ldg(reinterpret_cast<const uint4*>(
                          v_head + static_cast<int64_t>(vr1) * kHeadDim +
                          c8 * 8))
                    : z4;

    Mma8x32 s0, s1;
    s0.zero();
    s1.zero();
#pragma unroll 4
    for (int32_t dc4 = 0; dc4 < kC4Steps; ++dc4) {
      const uint2 qa =
          *reinterpret_cast<const uint2*>(&sm.Q[q_row_smem][(dc4 ^ qm) * 4]);
      const uint2 kb0 =
          *reinterpret_cast<const uint2*>(&sm.K[k_row_smem0][(dc4 ^ k0m) * 4]);
      const uint2 kb1 =
          *reinterpret_cast<const uint2*>(&sm.K[k_row_smem1][(dc4 ^ k1m) * 4]);
      s0.mma_rc(qa.x, qa.y, kb0.x, kb0.y);
      s1.mma_rc(qa.x, qa.y, kb1.x, kb1.y);
    }
    store_2u4<kHeadDim>(sm.V, r0, c8, v0, v1);

    const bool full_tile = (kv_tile + kBN <= full_limit);
    float alpha_e = 1.0f;
    float alpha_o = 1.0f;
    if (full_tile) {
      {
        const float se0 = s0.v0 * scale_log2;
        const float se1 = s0.v1 * scale_log2;
        const float se4 = s0.v4 * scale_log2;
        const float se5 = s0.v5 * scale_log2;
        const float se8 = s1.v0 * scale_log2;
        const float se9 = s1.v1 * scale_log2;
        const float sec = s1.v4 * scale_log2;
        const float sed = s1.v5 * scale_log2;

        const float tmax =
            row_max_8(fmaxf(fmaxf(fmaxf(se0, se1), fmaxf(se4, se5)),
                            fmaxf(fmaxf(se8, se9), fmaxf(sec, sed))));
        const float m_new = fmaxf(m_e, tmax);
        alpha_e = (l_e > 0.0f) ? flash_exp2(m_e - m_new) : 0.0f;

        const float p0 = flash_exp2(se0 - m_new);
        const float p1 = flash_exp2(se1 - m_new);
        const float p4 = flash_exp2(se4 - m_new);
        const float p5 = flash_exp2(se5 - m_new);
        const float p8 = flash_exp2(se8 - m_new);
        const float p9 = flash_exp2(se9 - m_new);
        const float pc = flash_exp2(sec - m_new);
        const float pd = flash_exp2(sed - m_new);

        l_e = l_e * alpha_e +
              row_sum_8(((p0 + p1) + (p4 + p5)) + ((p8 + p9) + (pc + pd)));
        m_e = m_new;

        *reinterpret_cast<half2*>(&sm.P[r_e][c0 + 0]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&sm.P[r_e][c0 + 4]) =
            __floats2half2_rn(p4, p5);
        *reinterpret_cast<half2*>(&sm.P[r_e][32 + c0 + 0]) =
            __floats2half2_rn(p8, p9);
        *reinterpret_cast<half2*>(&sm.P[r_e][32 + c0 + 4]) =
            __floats2half2_rn(pc, pd);
      }
      {
        const float so2 = s0.v2 * scale_log2;
        const float so3 = s0.v3 * scale_log2;
        const float so6 = s0.v6 * scale_log2;
        const float so7 = s0.v7 * scale_log2;
        const float soa = s1.v2 * scale_log2;
        const float sob = s1.v3 * scale_log2;
        const float soe = s1.v6 * scale_log2;
        const float sof = s1.v7 * scale_log2;

        const float tmax =
            row_max_8(fmaxf(fmaxf(fmaxf(so2, so3), fmaxf(so6, so7)),
                            fmaxf(fmaxf(soa, sob), fmaxf(soe, sof))));
        const float m_new = fmaxf(m_o, tmax);
        alpha_o = (l_o > 0.0f) ? flash_exp2(m_o - m_new) : 0.0f;

        const float p2 = flash_exp2(so2 - m_new);
        const float p3 = flash_exp2(so3 - m_new);
        const float p6 = flash_exp2(so6 - m_new);
        const float p7 = flash_exp2(so7 - m_new);
        const float pa = flash_exp2(soa - m_new);
        const float pb = flash_exp2(sob - m_new);
        const float pe = flash_exp2(soe - m_new);
        const float pf = flash_exp2(sof - m_new);

        l_o = l_o * alpha_o +
              row_sum_8(((p2 + p3) + (p6 + p7)) + ((pa + pb) + (pe + pf)));
        m_o = m_new;

        *reinterpret_cast<half2*>(&sm.P[r_o][c0 + 0]) =
            __floats2half2_rn(p2, p3);
        *reinterpret_cast<half2*>(&sm.P[r_o][c0 + 4]) =
            __floats2half2_rn(p6, p7);
        *reinterpret_cast<half2*>(&sm.P[r_o][32 + c0 + 0]) =
            __floats2half2_rn(pa, pb);
        *reinterpret_cast<half2*>(&sm.P[r_o][32 + c0 + 4]) =
            __floats2half2_rn(pe, pf);
      }
    } else {
      const int32_t kb = kv_tile + c0;
      auto mask_row = [&](int32_t hi, int32_t row_sm, float x0, float x1,
                          float x4, float x5, float x8, float x9, float xc,
                          float xd, float& m, float& l) -> float {
        const bool ok0 = (kb + 0 < hi);
        const bool ok1 = (kb + 1 < hi);
        const bool ok4 = (kb + 4 < hi);
        const bool ok5 = (kb + 5 < hi);
        const bool ok8 = (kb + 32 < hi);
        const bool ok9 = (kb + 33 < hi);
        const bool okc = (kb + 36 < hi);
        const bool okd = (kb + 37 < hi);
        x0 = ok0 ? (x0 * scale_log2) : -FLT_MAX;
        x1 = ok1 ? (x1 * scale_log2) : -FLT_MAX;
        x4 = ok4 ? (x4 * scale_log2) : -FLT_MAX;
        x5 = ok5 ? (x5 * scale_log2) : -FLT_MAX;
        x8 = ok8 ? (x8 * scale_log2) : -FLT_MAX;
        x9 = ok9 ? (x9 * scale_log2) : -FLT_MAX;
        xc = okc ? (xc * scale_log2) : -FLT_MAX;
        xd = okd ? (xd * scale_log2) : -FLT_MAX;
        const float tmax =
            row_max_8(fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x4, x5)),
                            fmaxf(fmaxf(x8, x9), fmaxf(xc, xd))));
        const bool has = (tmax > -1e30f);
        const float m_new = has ? fmaxf(m, tmax) : m;
        const float al = has ? ((l > 0.0f) ? flash_exp2(m - m_new) : 0.0f) : 1.0f;
        const float p0 = (has && ok0) ? flash_exp2(x0 - m_new) : 0.0f;
        const float p1 = (has && ok1) ? flash_exp2(x1 - m_new) : 0.0f;
        const float p4 = (has && ok4) ? flash_exp2(x4 - m_new) : 0.0f;
        const float p5 = (has && ok5) ? flash_exp2(x5 - m_new) : 0.0f;
        const float p8 = (has && ok8) ? flash_exp2(x8 - m_new) : 0.0f;
        const float p9 = (has && ok9) ? flash_exp2(x9 - m_new) : 0.0f;
        const float pc = (has && okc) ? flash_exp2(xc - m_new) : 0.0f;
        const float pd = (has && okd) ? flash_exp2(xd - m_new) : 0.0f;
        const float tsum =
            row_sum_8(((p0 + p1) + (p4 + p5)) + ((p8 + p9) + (pc + pd)));
        if (has) {
          l = l * al + tsum;
          m = m_new;
        }
        *reinterpret_cast<half2*>(&sm.P[row_sm][c0 + 0]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&sm.P[row_sm][c0 + 4]) =
            __floats2half2_rn(p4, p5);
        *reinterpret_cast<half2*>(&sm.P[row_sm][32 + c0 + 0]) =
            __floats2half2_rn(p8, p9);
        *reinterpret_cast<half2*>(&sm.P[row_sm][32 + c0 + 4]) =
            __floats2half2_rn(pc, pd);
        return al;
      };
      alpha_e = mask_row(hi_e, r_e, s0.v0, s0.v1, s0.v4, s0.v5, s1.v0, s1.v1,
                         s1.v4, s1.v5, m_e, l_e);
      alpha_o = mask_row(hi_o, r_o, s0.v2, s0.v3, s0.v6, s0.v7, s1.v2, s1.v3,
                         s1.v6, s1.v7, m_o, l_o);
    }

    o_acc.scale_rows(alpha_e, alpha_o);
    __syncthreads();  // Barrier 1: sm.V and sm.P ready; sm.K free for next K.

    const int32_t next_kv = kv_tile + kBN;
    uint4 nk0 = z4;
    uint4 nk1 = z4;
    if (next_kv < kv_end) {
      const int32_t kr0 = next_kv + r0;
      const int32_t kr1 = kr0 + 32;
      nk0 = (kr0 < seq) ? __ldg(reinterpret_cast<const uint4*>(
                              k_head + static_cast<int64_t>(kr0) * kHeadDim +
                              c8 * 8))
                        : z4;
      nk1 = (kr1 < seq) ? __ldg(reinterpret_cast<const uint4*>(
                              k_head + static_cast<int64_t>(kr1) * kHeadDim +
                              c8 * 8))
                        : z4;
    }

#pragma unroll 2
    for (int32_t k = 0; k < 64; k += 4) {
      const uint2 pa = *reinterpret_cast<const uint2*>(&sm.P[q_row_smem][k]);
      const int32_t v_row = k + v_k_sub;
      const int32_t vm = swz_c4(v_row, 0);
      const __half* vp = &sm.V[v_row][0];
      const uint2 vb0 =
          *reinterpret_cast<const uint2*>(vp + ((0 + pv_base_c4) ^ vm) * 4);
      const uint2 vb1 =
          *reinterpret_cast<const uint2*>(vp + ((8 + pv_base_c4) ^ vm) * 4);
      o_acc.t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
      o_acc.t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
      if constexpr (kHeadDim == 128) {
        const uint2 vb2 =
            *reinterpret_cast<const uint2*>(vp + ((16 + pv_base_c4) ^ vm) * 4);
        const uint2 vb3 =
            *reinterpret_cast<const uint2*>(vp + ((24 + pv_base_c4) ^ vm) * 4);
        o_acc.t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
        o_acc.t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
      }
    }

    if (next_kv < kv_end) {
      store_2u4<kHeadDim>(sm.K, r0, c8, nk0, nk1);
    }
    __syncthreads();  // Barrier 2: sm.K (next) ready; sm.V free.
  }

  // Epilogue: normalize O via now-dead sm.Q, then coalesced uint4 writes to
  // output[b, q_row, h, 0..D-1].
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
  o_acc.store_half_smem(&sm.Q[0][0], r_e, r_o, c0, inv_l_e, inv_l_o);
  __syncthreads();

#pragma unroll
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g >> kCols8Shift;
    const int32_t col8 = g & (kCols8 - 1);
    const int32_t row = q_tile_base + r;
    if (row < seq) {
      __half* out_p =
          out_base +
          ((static_cast<int64_t>(b) * seq + row) * heads + h) * kHeadDim +
          col8 * 8;
      *reinterpret_cast<uint4*>(out_p) =
          *reinterpret_cast<const uint4*>(&sm.Q[r][col8 * 8]);
    }
  }
}

// Register-P Bidirectional Volta SM70 HMMA884 FlashAttention-2 (D = 64, 128):
// BM = 128, BN = 128, 256 threads (8 warps x 16 Q rows/warp, 1 CTA/SM).
// Keeps softmax probabilities P 100% in registers via warp shuffles (zero sm.P
// SMEM traffic), freeing 32 KiB SMEM so Q, K, and V fit in dedicated buffers
// (96 KiB for D=128, 48 KiB for D=64) with only 2 barriers per 128-key tile,
// full 2M x 4N QK + PV tensor-core reuse, rolling double-buffered Q/K loads,
// HBM prefetch overlap, and 0B stack/spill.
template <int kHeadDim>
struct FlashRegPSmem {
  alignas(16) __half Q[128][kHeadDim];
  alignas(16) __half K[128][kHeadDim];
  alignas(16) __half V[128][kHeadDim];
};

template <int kHeadDim>
__global__ __launch_bounds__(256, 1) void dense_flash_v100_regp_kernel(
    const __half* __restrict__ q_base, const __half* __restrict__ k_base,
    const __half* __restrict__ v_base, __half* __restrict__ out_base,
    int32_t seq, int32_t heads, float scale_log2) {
  using Smem = FlashRegPSmem<kHeadDim>;
  constexpr int32_t kBM = 128;
  constexpr int32_t kBN = 128;
  constexpr int32_t kCols8 = kHeadDim / 8;
  constexpr int32_t kCols8Shift = (kHeadDim == 128) ? 4 : 3;
  constexpr int32_t kRowsPerPass = 256 / kCols8;  // 16 (D=128), 32 (D=64)
  constexpr int32_t kPasses = kBN / kRowsPerPass;  // 8 (D=128), 4 (D=64)

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<Smem*>(smem_raw);

  const int32_t bh = static_cast<int32_t>(blockIdx.z);
  const int32_t q_tile_base = static_cast<int32_t>(blockIdx.x) * kBM;
  if (q_tile_base >= seq) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t r0 = tid >> kCols8Shift;
  const int32_t c8 = tid & (kCols8 - 1);
  const int64_t bh_off =
      static_cast<int64_t>(bh) * static_cast<int64_t>(seq) * kHeadDim;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t v_c8_swz = c8 ^ ((r0 & 2) << 1);
  const bool v_swap = (r0 & 1) != 0;

  // Stage pre-scaled Q[q_tile_base..+128, 0..D] into zero-conflict swizzled sm.Q.
  {
    const __half* q_head = q_base + bh_off + c8 * 8;
#pragma unroll
    for (int32_t p = 0; p < kPasses; ++p) {
      const int32_t r = r0 + p * kRowsPerPass;
      const uint4 raw =
          (q_tile_base + r < seq)
              ? scale_u4_f16(__ldg(reinterpret_cast<const uint4*>(
                                 q_head + static_cast<int64_t>(q_tile_base + r) *
                                              kHeadDim)),
                             scale_log2)
              : z4;
      *reinterpret_cast<uint4*>(&sm.Q[r][swz_c8(r, c8) * 8]) = raw;
    }
  }

  auto ld_full = [&](const __half* base, int32_t kv_t, uint4 dst[kPasses]) {
    const __half* ptr =
        base + bh_off + static_cast<int64_t>(kv_t + r0) * kHeadDim + c8 * 8;
#pragma unroll
    for (int32_t p = 0; p < kPasses; ++p) {
      dst[p] = __ldg(reinterpret_cast<const uint4*>(
          ptr + static_cast<int64_t>(p * kRowsPerPass) * kHeadDim));
    }
  };
  auto ld_safe = [&](const __half* base, int32_t kv_t, uint4 dst[kPasses]) {
    const __half* ptr = base + bh_off + c8 * 8;
#pragma unroll
    for (int32_t p = 0; p < kPasses; ++p) {
      const int32_t rr = kv_t + r0 + p * kRowsPerPass;
      dst[p] = (rr < seq) ? __ldg(reinterpret_cast<const uint4*>(
                                ptr + static_cast<int64_t>(rr) * kHeadDim))
                          : z4;
    }
  };
  auto st_k = [&](const uint4 src[kPasses]) {
#pragma unroll
    for (int32_t p = 0; p < kPasses; ++p) {
      const int32_t r = r0 + p * kRowsPerPass;
      *reinterpret_cast<uint4*>(&sm.K[r][swz_c8(r, c8) * 8]) = src[p];
    }
  };
  auto st_v = [&](const uint4 src[kPasses]) {
#pragma unroll
    for (int32_t p = 0; p < kPasses; ++p) {
      const int32_t r = r0 + p * kRowsPerPass;
      const uint4 v = src[p];
      *reinterpret_cast<uint4*>(&sm.V[r][v_c8_swz * 8]) =
          v_swap ? make_uint4(v.z, v.w, v.x, v.y) : v;
    }
  };

  // Preload K[0] into sm.K before entering the 2-barrier loop.
  {
    uint4 k0[kPasses];
    if (kBN <= seq) {
      ld_full(k_base, 0, k0);
    } else {
      ld_safe(k_base, 0, k0);
    }
    st_k(k0);
  }
  __syncthreads();

  DenseOAccum<kHeadDim> o0, o1;
  o0.zero();
  o1.zero();
  float m_e0 = -FLT_MAX, l_e0 = 0.0f;
  float m_o0 = -FLT_MAX, l_o0 = 0.0f;
  float m_e1 = -FLT_MAX, l_e1 = 0.0f;
  float m_o1 = -FLT_MAX, l_o1 = 0.0f;

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const bool is_odd = (lane & 2) != 0;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row0 = warp * 16 + in_quad;
  const int32_t k_row0 = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t q0m = swz_c8(q_row0, 0);
  const int32_t km = swz_c8(k_row0, 0);
  const int32_t r_e0 = warp * 16 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t lane_g0 = lane & ~12;

  auto run_qk = [&](Mma8x32& s00, Mma8x32& s01, Mma8x32& s02, Mma8x32& s03,
                    Mma8x32& s10, Mma8x32& s11, Mma8x32& s12, Mma8x32& s13) {
    s00.zero();
    s01.zero();
    s02.zero();
    s03.zero();
    s10.zero();
    s11.zero();
    s12.zero();
    s13.zero();
    const int32_t q1m = q0m ^ 4;
#pragma unroll
    for (int32_t dc8 = 0; dc8 < kCols8; ++dc8) {
      const uint4 qa0 =
          *reinterpret_cast<const uint4*>(&sm.Q[q_row0][(dc8 ^ q0m) * 8]);
      const uint4 qa1 =
          *reinterpret_cast<const uint4*>(&sm.Q[q_row0 + 8][(dc8 ^ q1m) * 8]);
      const uint4 kb0 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 0][(dc8 ^ km) * 8]);
      const uint4 kb1 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 32][(dc8 ^ km) * 8]);
      const uint4 kb2 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 64][(dc8 ^ km) * 8]);
      const uint4 kb3 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 96][(dc8 ^ km) * 8]);
      s00.mma_rc(qa0.x, qa0.y, kb0.x, kb0.y);
      s10.mma_rc(qa1.x, qa1.y, kb0.x, kb0.y);
      s01.mma_rc(qa0.x, qa0.y, kb1.x, kb1.y);
      s11.mma_rc(qa1.x, qa1.y, kb1.x, kb1.y);
      s02.mma_rc(qa0.x, qa0.y, kb2.x, kb2.y);
      s12.mma_rc(qa1.x, qa1.y, kb2.x, kb2.y);
      s03.mma_rc(qa0.x, qa0.y, kb3.x, kb3.y);
      s13.mma_rc(qa1.x, qa1.y, kb3.x, kb3.y);
      s00.mma_rc(qa0.z, qa0.w, kb0.z, kb0.w);
      s10.mma_rc(qa1.z, qa1.w, kb0.z, kb0.w);
      s01.mma_rc(qa0.z, qa0.w, kb1.z, kb1.w);
      s11.mma_rc(qa1.z, qa1.w, kb1.z, kb1.w);
      s02.mma_rc(qa0.z, qa0.w, kb2.z, kb2.w);
      s12.mma_rc(qa1.z, qa1.w, kb2.z, kb2.w);
      s03.mma_rc(qa0.z, qa0.w, kb3.z, kb3.w);
      s13.mma_rc(qa1.z, qa1.w, kb3.z, kb3.w);
    }
  };

  auto run_qk_tail = [&](Mma8x32& s00, Mma8x32& s01, Mma8x32& s02, Mma8x32& s03,
                         Mma8x32& s10, Mma8x32& s11, Mma8x32& s12,
                         Mma8x32& s13) {
    s00.zero();
    s01.zero();
    s02.zero();
    s03.zero();
    s10.zero();
    s11.zero();
    s12.zero();
    s13.zero();
    const int32_t q1m = q0m ^ 4;
#pragma unroll 1
    for (int32_t dc8 = 0; dc8 < kCols8; ++dc8) {
      const uint4 qa0 =
          *reinterpret_cast<const uint4*>(&sm.Q[q_row0][(dc8 ^ q0m) * 8]);
      const uint4 qa1 =
          *reinterpret_cast<const uint4*>(&sm.Q[q_row0 + 8][(dc8 ^ q1m) * 8]);
      const uint4 kb0 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 0][(dc8 ^ km) * 8]);
      const uint4 kb1 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 32][(dc8 ^ km) * 8]);
      const uint4 kb2 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 64][(dc8 ^ km) * 8]);
      const uint4 kb3 =
          *reinterpret_cast<const uint4*>(&sm.K[k_row0 + 96][(dc8 ^ km) * 8]);
      s00.mma_rc(qa0.x, qa0.y, kb0.x, kb0.y);
      s10.mma_rc(qa1.x, qa1.y, kb0.x, kb0.y);
      s01.mma_rc(qa0.x, qa0.y, kb1.x, kb1.y);
      s11.mma_rc(qa1.x, qa1.y, kb1.x, kb1.y);
      s02.mma_rc(qa0.x, qa0.y, kb2.x, kb2.y);
      s12.mma_rc(qa1.x, qa1.y, kb2.x, kb2.y);
      s03.mma_rc(qa0.x, qa0.y, kb3.x, kb3.y);
      s13.mma_rc(qa1.x, qa1.y, kb3.x, kb3.y);
      s00.mma_rc(qa0.z, qa0.w, kb0.z, kb0.w);
      s10.mma_rc(qa1.z, qa1.w, kb0.z, kb0.w);
      s01.mma_rc(qa0.z, qa0.w, kb1.z, kb1.w);
      s11.mma_rc(qa1.z, qa1.w, kb1.z, kb1.w);
      s02.mma_rc(qa0.z, qa0.w, kb2.z, kb2.w);
      s12.mma_rc(qa1.z, qa1.w, kb2.z, kb2.w);
      s03.mma_rc(qa0.z, qa0.w, kb3.z, kb3.w);
      s13.mma_rc(qa1.z, qa1.w, kb3.z, kb3.w);
    }
  };

  auto pack_p_tile = [&](const Mma8x32& s, PRegTile& out) {
    const uint32_t he01 = pack_half2_rn(s.v0, s.v1);
    const uint32_t he45 = pack_half2_rn(s.v4, s.v5);
    const uint32_t ho01 = pack_half2_rn(s.v2, s.v3);
    const uint32_t ho45 = pack_half2_rn(s.v6, s.v7);
    const uint32_t r01 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? he01 : ho01, 2);
    const uint32_t r45 = __shfl_xor_sync(0xFFFFFFFFu, is_odd ? he45 : ho45, 2);
    out.a0 = is_odd ? r01 : he01;
    out.a1 = is_odd ? ho01 : r01;
    out.a2 = is_odd ? r45 : he45;
    out.a3 = is_odd ? ho45 : r45;
  };

  auto softmax_full = [&](Mma8x32& s0, Mma8x32& s1, Mma8x32& s2, Mma8x32& s3,
                          float& me, float& le, float& mo, float& lo,
                          DenseOAccum<kHeadDim>& oacc, PRegTile pt[4]) {
    const float mxe = row_max_8(fmaxf(
        fmaxf(fmaxf(fmaxf(s0.v0, s0.v1), fmaxf(s0.v4, s0.v5)),
              fmaxf(fmaxf(s1.v0, s1.v1), fmaxf(s1.v4, s1.v5))),
        fmaxf(fmaxf(fmaxf(s2.v0, s2.v1), fmaxf(s2.v4, s2.v5)),
              fmaxf(fmaxf(s3.v0, s3.v1), fmaxf(s3.v4, s3.v5)))));
    const float mxo = row_max_8(fmaxf(
        fmaxf(fmaxf(fmaxf(s0.v2, s0.v3), fmaxf(s0.v6, s0.v7)),
              fmaxf(fmaxf(s1.v2, s1.v3), fmaxf(s1.v6, s1.v7))),
        fmaxf(fmaxf(fmaxf(s2.v2, s2.v3), fmaxf(s2.v6, s2.v7)),
              fmaxf(fmaxf(s3.v2, s3.v3), fmaxf(s3.v6, s3.v7)))));
    const float me_n = fmaxf(me, mxe);
    const float mo_n = fmaxf(mo, mxo);
    const float ae =
        (le > 0.0f) ? ((me_n == me) ? 1.0f : flash_exp2(me - me_n)) : 0.0f;
    const float ao =
        (lo > 0.0f) ? ((mo_n == mo) ? 1.0f : flash_exp2(mo - mo_n)) : 0.0f;
    if (ae != 1.0f || ao != 1.0f) {
      oacc.scale_rows(ae, ao);
    }
    auto exp_tile = [&](Mma8x32& s, float& se, float& so, PRegTile& out) {
      s.v0 = flash_exp2(s.v0 - me_n);
      s.v1 = flash_exp2(s.v1 - me_n);
      s.v4 = flash_exp2(s.v4 - me_n);
      s.v5 = flash_exp2(s.v5 - me_n);
      s.v2 = flash_exp2(s.v2 - mo_n);
      s.v3 = flash_exp2(s.v3 - mo_n);
      s.v6 = flash_exp2(s.v6 - mo_n);
      s.v7 = flash_exp2(s.v7 - mo_n);
      se += (s.v0 + s.v1) + (s.v4 + s.v5);
      so += (s.v2 + s.v3) + (s.v6 + s.v7);
      pack_p_tile(s, out);
    };
    float se = 0.0f, so = 0.0f;
    exp_tile(s0, se, so, pt[0]);
    exp_tile(s1, se, so, pt[1]);
    exp_tile(s2, se, so, pt[2]);
    exp_tile(s3, se, so, pt[3]);
    le = le * ae + row_sum_8(se);
    lo = lo * ao + row_sum_8(so);
    me = me_n;
    mo = mo_n;
  };

  auto run_pv = [&](const PRegTile p0[4], const PRegTile p1[4]) {
    const int32_t v_k_sub = lane & 3;
    const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
    const int32_t vm_fixed = swz_v_c4(v_k_sub, 0);
    const int32_t c_t0 = ((0 + pv_base_c4) ^ vm_fixed) * 4;
    const int32_t c_t1 = ((8 + pv_base_c4) ^ vm_fixed) * 4;
    const int32_t c_t2 = ((16 + pv_base_c4) ^ vm_fixed) * 4;
    const int32_t c_t3 = ((24 + pv_base_c4) ^ vm_fixed) * 4;
#pragma unroll
    for (int32_t n = 0; n < 4; ++n) {
#pragma unroll
      for (int32_t g = 0; g < 4; ++g) {
        const int32_t src = lane_g0 | (g << 2);
        const uint32_t pa0x = __shfl_sync(0xFFFFFFFFu, p0[n].a0, src);
        const uint32_t pa0y = __shfl_sync(0xFFFFFFFFu, p0[n].a1, src);
        const uint32_t pa1x = __shfl_sync(0xFFFFFFFFu, p1[n].a0, src);
        const uint32_t pa1y = __shfl_sync(0xFFFFFFFFu, p1[n].a1, src);
        const int32_t k0 = n * 32 + g * 8;
        const __half* vp0 = &sm.V[k0 + v_k_sub][0];
        const uint2 vb0 = *reinterpret_cast<const uint2*>(vp0 + c_t0);
        const uint2 vb1 = *reinterpret_cast<const uint2*>(vp0 + c_t1);
        o0.t0.mma_rr(pa0x, pa0y, vb0.x, vb0.y);
        o1.t0.mma_rr(pa1x, pa1y, vb0.x, vb0.y);
        o0.t1.mma_rr(pa0x, pa0y, vb1.x, vb1.y);
        o1.t1.mma_rr(pa1x, pa1y, vb1.x, vb1.y);
        if constexpr (kHeadDim == 128) {
          const uint2 vb2 = *reinterpret_cast<const uint2*>(vp0 + c_t2);
          const uint2 vb3 = *reinterpret_cast<const uint2*>(vp0 + c_t3);
          o0.t2.mma_rr(pa0x, pa0y, vb2.x, vb2.y);
          o1.t2.mma_rr(pa1x, pa1y, vb2.x, vb2.y);
          o0.t3.mma_rr(pa0x, pa0y, vb3.x, vb3.y);
          o1.t3.mma_rr(pa1x, pa1y, vb3.x, vb3.y);
        }

        const uint32_t pa0z = __shfl_sync(0xFFFFFFFFu, p0[n].a2, src);
        const uint32_t pa0w = __shfl_sync(0xFFFFFFFFu, p0[n].a3, src);
        const uint32_t pa1z = __shfl_sync(0xFFFFFFFFu, p1[n].a2, src);
        const uint32_t pa1w = __shfl_sync(0xFFFFFFFFu, p1[n].a3, src);
        const __half* vp1 = &sm.V[k0 + 4 + v_k_sub][0];
        const uint2 wb0 = *reinterpret_cast<const uint2*>(vp1 + c_t0);
        const uint2 wb1 = *reinterpret_cast<const uint2*>(vp1 + c_t1);
        o0.t0.mma_rr(pa0z, pa0w, wb0.x, wb0.y);
        o1.t0.mma_rr(pa1z, pa1w, wb0.x, wb0.y);
        o0.t1.mma_rr(pa0z, pa0w, wb1.x, wb1.y);
        o1.t1.mma_rr(pa1z, pa1w, wb1.x, wb1.y);
        if constexpr (kHeadDim == 128) {
          const uint2 wb2 = *reinterpret_cast<const uint2*>(vp1 + c_t2);
          const uint2 wb3 = *reinterpret_cast<const uint2*>(vp1 + c_t3);
          o0.t2.mma_rr(pa0z, pa0w, wb2.x, wb2.y);
          o1.t2.mma_rr(pa1z, pa1w, wb2.x, wb2.y);
          o0.t3.mma_rr(pa0z, pa0w, wb3.x, wb3.y);
          o1.t3.mma_rr(pa1z, pa1w, wb3.x, wb3.y);
        }
      }
    }
  };

  // Hot branchless main loop over all full 128-key tiles.
  const int32_t full_end = seq & ~127;
#pragma unroll 1
  for (int32_t kv_tile = 0; kv_tile < full_end; kv_tile += kBN) {
    Mma8x32 s00, s01, s02, s03, s10, s11, s12, s13;
    run_qk(s00, s01, s02, s03, s10, s11, s12, s13);
    // Issue V global loads BEFORE softmax so HBM/L2 latency hides behind EX2!
    uint4 vr[kPasses];
    ld_full(v_base, kv_tile, vr);
    PRegTile p0[4], p1[4];
    softmax_full(s00, s01, s02, s03, m_e0, l_e0, m_o0, l_o0, o0, p0);
    softmax_full(s10, s11, s12, s13, m_e1, l_e1, m_o1, l_o1, o1, p1);
    st_v(vr);
    __syncthreads();  // Barrier 1: sm.V ready; sm.K free for next K.

    // Issue next-K global loads BEFORE PV MMA so HBM latency hides behind PV!
    const int32_t next_kv = kv_tile + kBN;
    uint4 nk[kPasses];
    if (next_kv + kBN <= seq) {
      ld_full(k_base, next_kv, nk);
    } else if (next_kv < seq) {
      ld_safe(k_base, next_kv, nk);
    }
    run_pv(p0, p1);
    if (next_kv < seq) {
      st_k(nk);
    }
    __syncthreads();  // Barrier 2: sm.K (next) ready; sm.V free.
  }

  // Optional single tail tile when seq % 128 != 0 (handles seq < 128 too).
  if (full_end < seq) {
    Mma8x32 s00, s01, s02, s03, s10, s11, s12, s13;
    run_qk_tail(s00, s01, s02, s03, s10, s11, s12, s13);
    uint4 vr[kPasses];
    ld_safe(v_base, full_end, vr);
    const int32_t kb = full_end + c0;
    auto softmax_tail = [&](Mma8x32& s0, Mma8x32& s1, Mma8x32& s2, Mma8x32& s3,
                            float& me, float& le, float& mo, float& lo,
                            DenseOAccum<kHeadDim>& oacc, PRegTile pt[4]) {
      auto mask_s = [&](Mma8x32& s, int32_t off) {
        if (kb + off + 0 >= seq) {
          s.v0 = -FLT_MAX;
          s.v2 = -FLT_MAX;
        }
        if (kb + off + 1 >= seq) {
          s.v1 = -FLT_MAX;
          s.v3 = -FLT_MAX;
        }
        if (kb + off + 4 >= seq) {
          s.v4 = -FLT_MAX;
          s.v6 = -FLT_MAX;
        }
        if (kb + off + 5 >= seq) {
          s.v5 = -FLT_MAX;
          s.v7 = -FLT_MAX;
        }
      };
      mask_s(s0, 0);
      mask_s(s1, 32);
      mask_s(s2, 64);
      mask_s(s3, 96);
      const float mxe = row_max_8(fmaxf(
          fmaxf(fmaxf(fmaxf(s0.v0, s0.v1), fmaxf(s0.v4, s0.v5)),
                fmaxf(fmaxf(s1.v0, s1.v1), fmaxf(s1.v4, s1.v5))),
          fmaxf(fmaxf(fmaxf(s2.v0, s2.v1), fmaxf(s2.v4, s2.v5)),
                fmaxf(fmaxf(s3.v0, s3.v1), fmaxf(s3.v4, s3.v5)))));
      const float mxo = row_max_8(fmaxf(
          fmaxf(fmaxf(fmaxf(s0.v2, s0.v3), fmaxf(s0.v6, s0.v7)),
                fmaxf(fmaxf(s1.v2, s1.v3), fmaxf(s1.v6, s1.v7))),
          fmaxf(fmaxf(fmaxf(s2.v2, s2.v3), fmaxf(s2.v6, s2.v7)),
                fmaxf(fmaxf(s3.v2, s3.v3), fmaxf(s3.v6, s3.v7)))));
      const float me_n = fmaxf(me, mxe);
      const float mo_n = fmaxf(mo, mxo);
      const float ae = (le > 0.0f) ? flash_exp2(me - me_n) : 0.0f;
      const float ao = (lo > 0.0f) ? flash_exp2(mo - mo_n) : 0.0f;
      oacc.scale_rows(ae, ao);
      auto exp_m = [&](Mma8x32& s, int32_t off, float& se, float& so,
                       PRegTile& out) {
        s.v0 = (kb + off + 0 < seq) ? flash_exp2(s.v0 - me_n) : 0.0f;
        s.v1 = (kb + off + 1 < seq) ? flash_exp2(s.v1 - me_n) : 0.0f;
        s.v4 = (kb + off + 4 < seq) ? flash_exp2(s.v4 - me_n) : 0.0f;
        s.v5 = (kb + off + 5 < seq) ? flash_exp2(s.v5 - me_n) : 0.0f;
        s.v2 = (kb + off + 0 < seq) ? flash_exp2(s.v2 - mo_n) : 0.0f;
        s.v3 = (kb + off + 1 < seq) ? flash_exp2(s.v3 - mo_n) : 0.0f;
        s.v6 = (kb + off + 4 < seq) ? flash_exp2(s.v6 - mo_n) : 0.0f;
        s.v7 = (kb + off + 5 < seq) ? flash_exp2(s.v7 - mo_n) : 0.0f;
        se += (s.v0 + s.v1) + (s.v4 + s.v5);
        so += (s.v2 + s.v3) + (s.v6 + s.v7);
        pack_p_tile(s, out);
      };
      float se = 0.0f, so = 0.0f;
      exp_m(s0, 0, se, so, pt[0]);
      exp_m(s1, 32, se, so, pt[1]);
      exp_m(s2, 64, se, so, pt[2]);
      exp_m(s3, 96, se, so, pt[3]);
      le = le * ae + row_sum_8(se);
      lo = lo * ao + row_sum_8(so);
      me = me_n;
      mo = mo_n;
    };
    PRegTile p0[4], p1[4];
    softmax_tail(s00, s01, s02, s03, m_e0, l_e0, m_o0, l_o0, o0, p0);
    softmax_tail(s10, s11, s12, s13, m_e1, l_e1, m_o1, l_o1, o1, p1);
    st_v(vr);
    __syncthreads();
    run_pv(p0, p1);
    __syncthreads();
  }

  o0.store_half_smem(&sm.Q[0][0], r_e0, r_e0 + 2, c0,
                     (l_e0 > 0.0f) ? (1.0f / l_e0) : 0.0f,
                     (l_o0 > 0.0f) ? (1.0f / l_o0) : 0.0f);
  o1.store_half_smem(&sm.Q[0][0], r_e0 + 8, r_e0 + 10, c0,
                     (l_e1 > 0.0f) ? (1.0f / l_e1) : 0.0f,
                     (l_o1 > 0.0f) ? (1.0f / l_o1) : 0.0f);
  __syncthreads();

  const int32_t b = bh / heads;
  const int32_t h = bh - b * heads;
#pragma unroll
  for (int32_t p = 0; p < kPasses; ++p) {
    const int32_t r = r0 + p * kRowsPerPass;
    const int32_t row = q_tile_base + r;
    if (row < seq) {
      __half* out_p =
          out_base +
          ((static_cast<int64_t>(b) * seq + row) * heads + h) * kHeadDim +
          c8 * 8;
      *reinterpret_cast<uint4*>(out_p) =
          *reinterpret_cast<const uint4*>(&sm.Q[r][c8 * 8]);
    }
  }
}

template <int kHeadDim>
OnecatStatus launch_regp(const __half* q, const __half* k, const __half* v,
                         __half* out, int32_t batch, int32_t seq, int32_t heads,
                         int32_t cur_dev, cudaStream_t cu) {
  constexpr size_t kSmemBytes = sizeof(FlashRegPSmem<kHeadDim>);
  static std::atomic<uint32_t> carveout_mask{0u};
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    (void)cudaFuncSetAttribute(dense_flash_v100_regp_kernel<kHeadDim>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSmemBytes));
    (void)cudaFuncSetAttribute(dense_flash_v100_regp_kernel<kHeadDim>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
    carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 =
      (1.0f / std::sqrt(static_cast<float>(kHeadDim))) * kLog2E;
  const int32_t q_tiles = (seq + 127) / 128;
  const dim3 grid(static_cast<unsigned int>(q_tiles), 1u,
                  static_cast<unsigned int>(batch * heads));
  dense_flash_v100_regp_kernel<kHeadDim>
      <<<grid, 256, kSmemBytes, cu>>>(q, k, v, out, seq, heads, scale_log2);
  return onecat::sm70::check_kernel_launch("dense_flash_v100_regp_kernel");
}

template <int kHeadDim, bool kCausal>
OnecatStatus launch_impl(const __half* q, const __half* k, const __half* v,
                         __half* out, int32_t batch, int32_t seq, int32_t heads,
                         int32_t cur_dev, cudaStream_t cu) {
  using Smem = FlashSmem<kHeadDim>;
  constexpr size_t kSmemBytes = sizeof(Smem);
  static std::atomic<uint32_t> carveout_mask{0u};
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    (void)cudaFuncSetAttribute(
        dense_flash_v100_bn64_kernel<kHeadDim, kCausal>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
    (void)cudaFuncSetAttribute(
        dense_flash_v100_bn64_kernel<kHeadDim, kCausal>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 =
      (1.0f / std::sqrt(static_cast<float>(kHeadDim))) * kLog2E;
  const int32_t q_tiles = (seq + Smem::kBM - 1) / Smem::kBM;
  const dim3 grid(static_cast<unsigned int>(q_tiles), 1u,
                  static_cast<unsigned int>(batch * heads));
  dense_flash_v100_bn64_kernel<kHeadDim, kCausal>
      <<<grid, Smem::kThreads, kSmemBytes, cu>>>(q, k, v, out, seq, heads,
                                                 scale_log2);
  return onecat::sm70::check_kernel_launch("dense_flash_v100_bn64_kernel");
}

}  // namespace

OnecatStatus launch_dense_flash_sdpa(const __half* q, const __half* k,
                                     const __half* v, __half* out,
                                     int32_t batch, int32_t seq, int32_t heads,
                                     int32_t dim, bool causal, int32_t cur_dev,
                                     cudaStream_t cu) {
  if (dim == 128) {
    return causal ? launch_impl<128, true>(q, k, v, out, batch, seq, heads,
                                           cur_dev, cu)
                  : launch_regp<128>(q, k, v, out, batch, seq, heads, cur_dev,
                                     cu);
  }
  if (dim == 64) {
    return causal ? launch_impl<64, true>(q, k, v, out, batch, seq, heads,
                                          cur_dev, cu)
                  : launch_regp<64>(q, k, v, out, batch, seq, heads, cur_dev,
                                    cu);
  }
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace onecat::vision_detail

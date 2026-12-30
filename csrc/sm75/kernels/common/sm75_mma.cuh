// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 Native m16n8k8 FP16, m8n8k16 INT8, m8n8k32 INT4
// TensorCore, ldmatrix/movmatrix, Streaming GDDR6 Loads & In-Register Dequant.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>

#include "kernels/common/core_common.cuh"

namespace onecat::sm75 {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

/// Turing SM75 hardware per-SM / per-CTA shared memory ceiling (64 KiB).
inline constexpr size_t kSm75MaxSharedBytes = 64u * 1024u;

/// Per-device cached SM count (68 on RTX 2080 Ti, 72 on RTX 8000, 40 on T4).
inline int device_sm_count_cached(int dev_id) {
  static std::atomic<int> s_sms[16]{};
  const int slot = (dev_id >= 0 && dev_id < 16) ? dev_id : 0;
  int v = s_sms[slot].load(std::memory_order_relaxed);
  if (v <= 0) {
    int q = 68;
    if (cudaDeviceGetAttribute(&q, cudaDevAttrMultiProcessorCount,
                               (dev_id >= 0) ? dev_id : 0) != cudaSuccess ||
        q <= 0) {
      q = 68;
    }
    s_sms[slot].store(q, std::memory_order_relaxed);
    v = q;
  }
  return v;
}

// ============================================================================
// Turing SM75 Native TensorCore MMA Instructions
// ============================================================================
// 1. FP16 -> FP32: mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//    Lane mapping (lane = g * 4 + t, g = lane >> 2 in 0..7, t = lane & 3 in 0..3):
//      A [16 x 8 row-major]:  a0 = (g, 2t..2t+1), a1 = (g+8, 2t..2t+1)
//      B [8 x 8 col-major == W [8 x 8 row-major]]: b0 = (col=g, 2t..2t+1)
//      C/D [16 x 8 row-major FP32]:
//        d0 = (g, 2t), d1 = (g, 2t+1), d2 = (g+8, 2t), d3 = (g+8, 2t+1)

static __device__ __forceinline__ void mma_m16n8k8_f16_f32(
    float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
    uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(b0));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)b0;
#endif
}

// Paired 2x K-step helper: computes [16x8] += [16x16] * [16x8] via two
// back-to-back native m16n8k8 instructions (a0=(g,0..7), a1=(g+8,0..7),
// a2=(g,8..15), a3=(g+8,8..15); b0=(col=g,0..7), b1=(col=g,8..15)).
static __device__ __forceinline__ void mma_m16n8k8_pair_f16_f32(
    float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  mma_m16n8k8_f16_f32(c0, c1, c2, c3, a0, a1, b0);
  mma_m16n8k8_f16_f32(c0, c1, c2, c3, a2, a3, b1);
}

// 2. FP16 -> FP16 (full-rate ~107-117 TFLOPS on GeForce RTX 2080 Ti!):
//    d0 = half2((g, 2t), (g, 2t+1)), d1 = half2((g+8, 2t), (g+8, 2t+1))
static __device__ __forceinline__ void mma_m16n8k8_f16_f16(
    uint32_t& c0, uint32_t& c1, uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
      : "+r"(c0), "+r"(c1)
      : "r"(a0), "r"(a1), "r"(b0));
#else
  (void)c0; (void)c1; (void)a0; (void)a1; (void)b0;
#endif
}

// 3. INT8 -> INT32: mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
//    ~215-234 TOPS on RTX 2080 Ti (4x FP32-accum FP16 TC!).
//    Lane mapping (g = lane >> 2 in 0..7, t = lane & 3 in 0..3):
//      A [8 x 16 row-major s8]: a0 = 4 bytes (g, 4t..4t+3)
//      B [16 x 8 col-major s8 == W [8 x 16 row-major s8]]: b0 = 4 bytes (col=g, 4t..4t+3)
//      C/D [8 x 8 row-major s32]: d0 = (g, 2t), d1 = (g, 2t+1)
static __device__ __forceinline__ void mma_m8n8k16_s8_s32(
    int32_t& c0, int32_t& c1, uint32_t a0, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
      "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
      : "+r"(c0), "+r"(c1)
      : "r"(a0), "r"(b0));
#else
  (void)c0; (void)c1; (void)a0; (void)b0;
#endif
}

// 4. INT4 -> INT32: mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32
//    ~430-468 TOPS on RTX 2080 Ti!
static __device__ __forceinline__ void mma_m8n8k32_s4_s32(
    int32_t& c0, int32_t& c1, uint32_t a0, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
      "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
      : "+r"(c0), "+r"(c1)
      : "r"(a0), "r"(b0));
#else
  (void)c0; (void)c1; (void)a0; (void)b0;
#endif
}

// ============================================================================
// Turing SM75 Native ldmatrix & movmatrix & Streaming GDDR6 Loads
// ============================================================================

static __device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

template <bool Transpose = false>
static __device__ __forceinline__ uint32_t ldmatrix_x1(uint32_t smem_addr) {
  uint32_t x = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  if constexpr (Transpose) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n"
                 : "=r"(x)
                 : "r"(smem_addr));
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                 : "=r"(x)
                 : "r"(smem_addr));
  }
#else
  (void)smem_addr;
#endif
  return x;
}

template <bool Transpose = false>
static __device__ __forceinline__ uint2 ldmatrix_x2(uint32_t smem_addr) {
  uint2 x{0, 0};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  if constexpr (Transpose) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(x.x), "=r"(x.y)
        : "r"(smem_addr));
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(x.x), "=r"(x.y)
                 : "r"(smem_addr));
  }
#else
  (void)smem_addr;
#endif
  return x;
}

template <bool Transpose = false>
static __device__ __forceinline__ uint4 ldmatrix_x4(uint32_t smem_addr) {
  uint4 x{0, 0, 0, 0};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  if constexpr (Transpose) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"
        : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
        : "r"(smem_addr));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"
        : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
        : "r"(smem_addr));
  }
#else
  (void)smem_addr;
#endif
  return x;
}

static __device__ __forceinline__ uint32_t movmatrix_trans_b16(uint32_t src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  uint32_t dst;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n"
               : "=r"(dst)
               : "r"(src));
  return dst;
#else
  return src;
#endif
}

static __device__ __forceinline__ uint32_t movmatrix_trans_f16(half2 h) {
  const uint32_t src = *reinterpret_cast<const uint32_t*>(&h);
  return movmatrix_trans_b16(src);
}

// Streaming 128-bit load (evict-first in L1/L2 to keep activations resident).
static __device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
  return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

static __device__ __forceinline__ uint2 ld_global_cs_u2(const void* ptr) {
  return __ldcs(reinterpret_cast<const uint2*>(ptr));
}

static __device__ __forceinline__ uint4 ld_global_ca_u4(const void* ptr) {
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

// Hardware SFU fast 2^x (exact match to FA2 softmax speed path).
static __device__ __forceinline__ float fast_exp2_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

// ============================================================================
// Branchless In-Register FP8 / NVFP4 / MXFP4 / INT8 / INT4 Dequant Primitives
// ============================================================================

// fp8x4_to_h2x2_unscaled returns the value divided by this.
inline constexpr float kFp8UnscaledGain = 256.0f;

static __device__ __forceinline__ void fp8x4_to_h2x2_unscaled(
    uint32_t q4, uint32_t& out0, uint32_t& out1) {
  const uint32_t p01 = __byte_perm(q4, 0u, 0x4140u);
  const uint32_t p23 = __byte_perm(q4, 0u, 0x4342u);
  out0 = ((p01 & 0x00800080u) << 8) | ((p01 & 0x007F007Fu) << 7);
  out1 = ((p23 & 0x00800080u) << 8) | ((p23 & 0x007F007Fu) << 7);
}

static __device__ __forceinline__ void e2m1x4_to_h2x2_scaled(
    uint32_t q16, half2 scale_h2, uint32_t& out0, uint32_t& out1) {
  const uint32_t n0 = (q16 & 0x0Fu);
  const uint32_t n1 = ((q16 >> 4) & 0x0Fu);
  const uint32_t n2 = ((q16 >> 8) & 0x0Fu);
  const uint32_t n3 = ((q16 >> 12) & 0x0Fu);
  const uint32_t v0 = (((n0 & 8u) << 12) | ((n0 & 7u) << 9)) |
                      ((((n1 & 8u) << 12) | ((n1 & 7u) << 9)) << 16);
  const uint32_t v1 = (((n2 & 8u) << 12) | ((n2 & 7u) << 9)) |
                      ((((n3 & 8u) << 12) | ((n3 & 7u) << 9)) << 16);
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&v0), scale_h2);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&v1), scale_h2);
  out0 = *reinterpret_cast<const uint32_t*>(&h0);
  out1 = *reinterpret_cast<const uint32_t*>(&h1);
}

static __device__ __forceinline__ half2 fp8_scale_to_h2_pow8(uint8_t b) {
  const uint32_t h = (((static_cast<uint32_t>(b) & 0x80u) << 8) |
                      ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  const uint32_t h2 = h | (h << 16);
  return *reinterpret_cast<const half2*>(&h2);
}

static __device__ __forceinline__ half2 e8m0_to_half2(uint8_t b) {
  const uint32_t bits =
      (b == 0u) ? (1u << 22) : (static_cast<uint32_t>(b) << 23);
  return __float2half2_rn(__uint_as_float(bits));
}

static __device__ __forceinline__ void int8x4_to_h2x2(
    uint32_t q4, uint32_t& out0, uint32_t& out1) {
  constexpr uint32_t kBias = 0x64806480u;  // 1024 + 128 = 1152 in FP16
  const uint32_t p01 = __byte_perm(q4, 0x64646464u, 0x5140u) ^ 0x00800080u;
  const uint32_t p23 = __byte_perm(q4, 0x64646464u, 0x7362u) ^ 0x00800080u;
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&p01),
                           *reinterpret_cast<const half2*>(&kBias));
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&p23),
                           *reinterpret_cast<const half2*>(&kBias));
  out0 = *reinterpret_cast<const uint32_t*>(&h0);
  out1 = *reinterpret_cast<const uint32_t*>(&h1);
}

static __device__ __forceinline__ void int4x4_to_h2x2(
    uint32_t q16, uint32_t& out0, uint32_t& out1) {
  constexpr uint32_t kExp = 0x64006400u;  // FP16 1024.0
  constexpr uint32_t kSub = 0x64086408u;  // FP16 1032.0 (1024 + 8)
  const uint32_t p01 = kExp | (q16 & 0x0Fu) | (((q16 >> 4) & 0x0Fu) << 16);
  const uint32_t p23 = kExp | ((q16 >> 8) & 0x0Fu) | (((q16 >> 12) & 0x0Fu) << 16);
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&p01),
                           *reinterpret_cast<const half2*>(&kSub));
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&p23),
                           *reinterpret_cast<const half2*>(&kSub));
  out0 = *reinterpret_cast<const uint32_t*>(&h0);
  out1 = *reinterpret_cast<const uint32_t*>(&h1);
}

static __device__ __forceinline__ float clamp_silu_mul_f32(float g, float u,
                                                           float limit) {
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return silu_f32(g) * u;
}

static __device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

}  // namespace onecat::sm75

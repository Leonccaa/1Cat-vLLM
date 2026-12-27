// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 (A100) Native TensorCore (FP16/BF16 312 TF, INT8 624 TOPS),
// cp.async, ldmatrix, L2 Cache-Hint, and Branchless In-Register Dequant Primitives.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0 on SM80.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "kernels/common/core_common.cuh"

namespace onecat::sm80 {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;

// ============================================================================
// NVIDIA A100 (SM80) Silicon Constants
// ============================================================================
inline constexpr int32_t kSm80SmCount = 108;
inline constexpr int32_t kSm80MaxGqaSplits = 324;      // 3 full waves on 108 SMs
inline constexpr int32_t kSm80LmCtas = 324;            // 3 full waves on 108 SMs
inline constexpr size_t kSm80MaxSmemBytes = 163u * 1024u;
inline constexpr size_t kSm80L2CacheBytes = 40u * 1024u * 1024u;

// ============================================================================
// Ampere SM80 TensorCore mma.sync.aligned.m16n8k16 (FP16 & BF16 -> FP32, FULL 312 TF)
// ============================================================================
static __device__ __forceinline__ void mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ============================================================================
// Ampere SM80 INT8 TensorCore mma.sync.aligned.m16n8k32 (624 TOPS on A100!)
// ============================================================================
static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3, uint32_t a0,
    uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ============================================================================
// A100 40 MiB L2 Cache-Hinted Streaming Loads (Protect Activations/States in L2)
// ============================================================================
static __device__ __forceinline__ uint4 ld_evict_first_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm volatile(
      "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
#else
  return __ldcs(ptr);
#endif
}

static __device__ __forceinline__ uint4 ld_evict_last_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

// ============================================================================
// Ampere Hardware Async Copy & ldmatrix / movmatrix
// ============================================================================
static __device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static __device__ __forceinline__ void cp_async16_cg(void* smem_ptr,
                                                     const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = smem_u32_addr(smem_ptr);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(dst), "l"(gmem_ptr)
               : "memory");
#else
  *static_cast<uint4*>(smem_ptr) = *static_cast<const uint4*>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void cp_async16_cg_zfill(void* smem_ptr,
                                                           const void* gmem_ptr,
                                                           bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = smem_u32_addr(smem_ptr);
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(dst), "l"(gmem_ptr), "r"(src_size)
               : "memory");
#else
  if (pred) {
    *static_cast<uint4*>(smem_ptr) = *static_cast<const uint4*>(gmem_ptr);
  } else {
    *static_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
  }
#endif
}

static __device__ __forceinline__ void cp_async16_ca_zfill(void* smem_ptr,
                                                           const void* gmem_ptr,
                                                           bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = smem_u32_addr(smem_ptr);
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(dst), "l"(gmem_ptr), "r"(src_size)
               : "memory");
#else
  if (pred) {
    *static_cast<uint4*>(smem_ptr) = *static_cast<const uint4*>(gmem_ptr);
  } else {
    *static_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
  }
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

template <bool Transpose = false>
static __device__ __forceinline__ uint4 ldmatrix_x4(uint32_t smem_addr) {
  uint4 x;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (Transpose) {
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
        : "r"(smem_addr));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
        : "r"(smem_addr));
  }
#else
  x = make_uint4(0u, 0u, 0u, 0u);
  (void)smem_addr;
#endif
  return x;
}

static __device__ __forceinline__ uint32_t movmatrix_trans_f2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  const uint32_t src = *reinterpret_cast<const uint32_t*>(&h);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t dst;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n"
               : "=r"(dst)
               : "r"(src));
  return dst;
#else
  return src;
#endif
}

// ============================================================================
// Branchless In-Register FP8 E4M3FN -> half2 (Scaled by 2^-8; epilogue *256.0f)
// ============================================================================
static __device__ __forceinline__ void fp8x4_to_h2x2_unscaled(
    uint32_t q4, uint32_t& out0, uint32_t& out1) {
  const uint32_t p01 = __byte_perm(q4, 0u, 0x4140u);
  const uint32_t p23 = __byte_perm(q4, 0u, 0x4342u);
  out0 = ((p01 & 0x00800080u) << 8) | ((p01 & 0x007F007Fu) << 7);
  out1 = ((p23 & 0x00800080u) << 8) | ((p23 & 0x007F007Fu) << 7);
}

// ============================================================================
// Branchless In-Register NVFP4 / MXFP4 E2M1 -> half2 (Scaled by 2^-14; *16384)
// Input u16 holds 4 nibbles: [n0, n1, n2, n3] -> out0=(n0,n1), out1=(n2,n3)
// ============================================================================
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

// Exact FP8 E4M3FN byte -> FP16 * 2^8
static __device__ __forceinline__ half2 fp8_scale_to_h2_pow8(uint8_t b) {
  const uint32_t h = (((static_cast<uint32_t>(b) & 0x80u) << 8) |
                      ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  const uint32_t h2 = h | (h << 16);
  return *reinterpret_cast<const half2*>(&h2);
}

// Exact UE8M0 scale byte -> half2
static __device__ __forceinline__ half2 e8m0_to_half2(uint8_t b) {
  const uint32_t bits =
      (b == 0u) ? (1u << 22) : (static_cast<uint32_t>(b) << 23);
  return __float2half2_rn(__uint_as_float(bits));
}

// Branchless signed INT8x4 -> two half2 pairs (exact in [-128, 127])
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

// Branchless signed INT4x4 (biased by +8 in [0..15] -> [-8..+7]) -> two half2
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

// Fast branchless FP8 E4M3 -> half2 * 2^7 (exact for all normal/subnormal E4M3)
static __device__ __forceinline__ uint32_t fp8_e4m3_to_h2_pow7_fast(uint32_t b) {
  const uint32_t h = (b + (b & 0x80u)) << 7;
  const uint32_t h2 = __byte_perm(h, h, 0x1010u);
  const uint32_t k32768 = 0x78007800u;
  const half2 r = __hmul2(*reinterpret_cast<const half2*>(&h2),
                          *reinterpret_cast<const half2*>(&k32768));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// 11-op Ampere lop3 + PRMT QPN2 E2M1x8 -> 8x FP16 (uint4 = 4 half2 pairs)
static __device__ __forceinline__ uint4 dequant_e2m1x8_qpn2_prmt_u4(
    uint32_t packed, half2 scale_h2) {
  uint32_t t02, t13;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t a02 = packed << 4;
  const uint32_t b02 = (packed << 1) & 0x0E0E0E0Eu;
  const uint32_t b13 = (packed >> 3) & 0x0E0E0E0Eu;
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xEC;\n"
      : "=r"(t02)
      : "r"(a02), "r"(b02));
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xEC;\n"
      : "=r"(t13)
      : "r"(packed), "r"(b13));
#else
  t02 = ((packed << 4) & 0x80808080u) | ((packed << 1) & 0x0E0E0E0Eu);
  t13 = (packed & 0x80808080u) | ((packed >> 3) & 0x0E0E0E0Eu);
#endif
  const uint32_t v0 = __byte_perm(t02, 0u, 0x2404u);
  const uint32_t v1 = __byte_perm(t13, 0u, 0x2404u);
  const uint32_t v2 = __byte_perm(t02, 0u, 0x3414u);
  const uint32_t v3 = __byte_perm(t13, 0u, 0x3414u);
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&v0), scale_h2);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&v1), scale_h2);
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&v2), scale_h2);
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&v3), scale_h2);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

static __device__ __forceinline__ float dot16_qpn2_u4_row(
    uint4 w_lo, uint4 w_hi, const uint4* __restrict__ ap) {
  const uint4 a01 = __ldg(ap);
  half2 p = __hmul2(*reinterpret_cast<const half2*>(&w_lo.x),
                    *reinterpret_cast<const half2*>(&a01.x));
  p = __hfma2(*reinterpret_cast<const half2*>(&w_lo.y),
              *reinterpret_cast<const half2*>(&a01.y), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_lo.z),
              *reinterpret_cast<const half2*>(&a01.z), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_lo.w),
              *reinterpret_cast<const half2*>(&a01.w), p);
  const uint4 a23 = __ldg(ap + 1);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_hi.x),
              *reinterpret_cast<const half2*>(&a23.x), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_hi.y),
              *reinterpret_cast<const half2*>(&a23.y), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_hi.z),
              *reinterpret_cast<const half2*>(&a23.z), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_hi.w),
              *reinterpret_cast<const half2*>(&a23.w), p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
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

}  // namespace onecat::sm80

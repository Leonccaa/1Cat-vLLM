// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for FP8 / QPN8 / M8 GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

#include <mma.h>

#define FP16_MMA_8N8K4(C, A0, A1, B0, B1)                           \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace onecat::sm70::fp8_detail {

// One block scale as FP32. FP32 scales (block-32 / block-128 checkpoints) are
// used as stored; MX32 scales are E8M0 bytes, exactly 2^(e - 127), rebuilt from
// the byte without a table.
__device__ __forceinline__ float block_scale_f32(float scale) { return scale; }
__device__ __forceinline__ float block_scale_f32(uint8_t e8m0) {
  return onecat::sm70::e8m0_to_f32(e8m0);
}

// The factor of E8M0 byte `index` of a word of four.
__device__ __forceinline__ float block_scale_f32(uint32_t e8m0x4, int index) {
  return block_scale_f32(static_cast<uint8_t>(e8m0x4 >> (8 * index)));
}

// Scale block of weight row `row` / K element `k_index`. MX32 (byte scales) has
// the fixed 1 x 32 block, so no integer division by the runtime block size is
// needed.
template <typename ScaleT>
__device__ __forceinline__ int scale_row_block(int row, int block_n) {
  if constexpr (std::is_same_v<ScaleT, uint8_t>) {
    return row;
  } else {
    return row / block_n;
  }
}

template <typename ScaleT>
__device__ __forceinline__ int scale_k_block(int k_index, int block_k) {
  if constexpr (std::is_same_v<ScaleT, uint8_t>) {
    return k_index >> 5;
  } else {
    return k_index / block_k;
  }
}

static __device__ __forceinline__ void fp8_scale_h2x4_safe(
    half2& h0, half2& h1, half2& h2, half2& h3, float sc) {
  const float asc = fabsf(sc);
  if (asc >= 0.01f && asc <= 32768.0f) {
    const half2 sc2 = __float2half2_rn(sc);
    h0 = __hmul2(h0, sc2);
    h1 = __hmul2(h1, sc2);
    h2 = __hmul2(h2, sc2);
    h3 = __hmul2(h3, sc2);
  } else {
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
  }
}

static __device__ __forceinline__ void apply_scale_half2x4(
    half2& h0, half2& h1, half2& h2, half2& h3, float sc, half2 sc2,
    bool fast_sc) {
  if (fast_sc) {
    h0 = __hmul2(h0, sc2);
    h1 = __hmul2(h1, sc2);
    h2 = __hmul2(h2, sc2);
    h3 = __hmul2(h3, sc2);
  } else {
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
  }
}

static __device__ __forceinline__ void acc_fma_scale(MmaAcc8& dst,
                                                     const MmaAcc8& src,
                                                     float sc) {
  dst.v0 = fmaf(src.v0, sc, dst.v0);
  dst.v1 = fmaf(src.v1, sc, dst.v1);
  dst.v2 = fmaf(src.v2, sc, dst.v2);
  dst.v3 = fmaf(src.v3, sc, dst.v3);
  dst.v4 = fmaf(src.v4, sc, dst.v4);
  dst.v5 = fmaf(src.v5, sc, dst.v5);
  dst.v6 = fmaf(src.v6, sc, dst.v6);
  dst.v7 = fmaf(src.v7, sc, dst.v7);
}

static __device__ __forceinline__ float dot8_u4_w_f32(uint4 a4, float2 w0,
                                                      float2 w1, float2 w2,
                                                      float2 w3) {
  const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a4.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a4.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a4.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a4.w));
  return fmaf(a0.x, w0.x,
              fmaf(a0.y, w0.y,
                   fmaf(a1.x, w1.x,
                        fmaf(a1.y, w1.y,
                             fmaf(a2.x, w2.x,
                                  fmaf(a2.y, w2.y,
                                       fmaf(a3.x, w3.x, a3.y * w3.y)))))));
}

struct PackConcatPod {
  const half* s0;
  const half* s1;
  const half* s2;
  const half* s3;
  const half* s4;
  int32_t e0, e1, e2, e3, e4;
  int32_t num_srcs;
};

struct SplitOutPod {
  half* o0;
  half* o1;
  half* o2;
  half* o3;
  half* o4;
  int32_t e0, e1, e2, e3, e4;
  int32_t n0, n1, n2, n3, n4;
};

static __device__ __forceinline__ void int8x8_to_u32x4_fast(uint2 q, unsigned& b0,
                                                     unsigned& b1, unsigned& b2,
                                                     unsigned& b3) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const unsigned p0 = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  const unsigned p1 = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  const unsigned p2 = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  const unsigned p3 = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&p0), kNine);
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&p1), kNine);
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&p2), kNine);
  const half2 h3 = __hsub2(*reinterpret_cast<const half2*>(&p3), kNine);
  b0 = *reinterpret_cast<const unsigned*>(&h0);
  b1 = *reinterpret_cast<const unsigned*>(&h1);
  b2 = *reinterpret_cast<const unsigned*>(&h2);
  b3 = *reinterpret_cast<const unsigned*>(&h3);
}

template <bool kSplitOut>
static __device__ __forceinline__ void qpn8_store_elem(half* __restrict__ output,
                                                const SplitOutPod& pod,
                                                int out_row, int col, int n,
                                                float val, float alpha) {
  const half hval = __float2half_rn(val * alpha);
  if constexpr (kSplitOut) {
    half* dst = nullptr;
    int ld = 0;
    int lcol = 0;
    if (col < pod.e0) {
      dst = pod.o0;
      ld = pod.n0;
      lcol = col;
    } else if (col < pod.e1) {
      dst = pod.o1;
      ld = pod.n1;
      lcol = col - pod.e0;
    } else if (col < pod.e2) {
      dst = pod.o2;
      ld = pod.n2;
      lcol = col - pod.e1;
    } else if (col < pod.e3) {
      dst = pod.o3;
      ld = pod.n3;
      lcol = col - pod.e2;
    } else if (col < pod.e4) {
      dst = pod.o4;
      ld = pod.n4;
      lcol = col - pod.e3;
    }
    if (dst != nullptr) {
      dst[static_cast<size_t>(out_row) * ld + lcol] = hval;
    }
  } else {
    output[static_cast<size_t>(out_row) * n + col] = hval;
  }
}

// Internal cross-TU host launchers (no cross-TU __global__ launches).
OnecatStatus launch_fp8_direct_kernel(const OnecatGemmFp8Desc* desc,
                                      int block_n, int block_k, int num_kb,
                                      cudaStream_t stream);

OnecatStatus launch_fp8_qpn8_grouped2_prefill_sm70(
    OnecatSession sess, const OnecatGemmFp8Desc* desc, OnecatStream stream);

OnecatStatus launch_int8_qpn8_non2048(const half* ah, const uint8_t* cw,
                                      const half* sc, half* out0,
                                      const SplitOutPod& pod, int32_t total_n,
                                      int32_t m, int32_t k, float alpha,
                                      bool split_out, cudaStream_t cu_stream);

OnecatStatus launch_int8_qpn8_k2560(
    const half* ah, const uint8_t* cw, const half* sc, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t num_outs, int32_t m, float alpha, bool split_out,
    bool fused_ba, cudaStream_t cu_stream);

}  // namespace onecat::sm70::fp8_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM and TurboMind portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — Internal shared helpers for Skinny MoE (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

#include <mma.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace onecat::sm70::skinny_moe_detail {

enum SkinnyScaleMode {
  SCALE_NVFP4_FP8_16 = 0,
  SCALE_MXFP4_E8M0_32 = 1,
  SCALE_FP8_BLOCK_128 = 2,
};

static __device__ __forceinline__ int ld_nc_s32_nocse(const int* ptr) {
  int val;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
  return val;
}

static __device__ __forceinline__ void apply_swiglu_limit(float& gf, float& uf,
                                                   float limit) {
  if (limit > 0.0f) {
    gf = fminf(gf, limit);
    uf = fminf(fmaxf(uf, -limit), limit);
  }
}

[[maybe_unused]] static __device__ __forceinline__ half2
fp8e4m3_to_half2(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs =
      __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00));  // *256
  return __halves2half2(hs, hs);
}

[[maybe_unused]] static __device__ __forceinline__ half2
fp8e4m3_to_half2_raw(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

[[maybe_unused]] static __device__ __forceinline__ half2
e8m0_to_half2(unsigned char b) {
  const unsigned short hb = (unsigned short)(((int)b - 112) << 10);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

template <int MODE>
static __device__ __forceinline__ half2 decode_scale(uint8_t b) {
  if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
    return e8m0_to_half2(b);
  } else {
    return fp8e4m3_to_half2(b);
  }
}

[[maybe_unused]] static __device__ __forceinline__ void dequant8_tm(unsigned q,
                                                             half2 sc2p,
                                                             half2 out[4]) {
  const unsigned xe1 = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0E0E0E0Eu);
  const unsigned xo = (q & 0x80808080u) | ((q >> 3) & 0x0E0E0E0Eu);
  unsigned v0 = __byte_perm(xe1, 0u, 0x2404u);
  unsigned v1 = __byte_perm(xo, 0u, 0x2404u);
  unsigned v2 = xe1 & 0xFF00FF00u;
  unsigned v3 = xo & 0xFF00FF00u;
  out[0] = __hmul2(*reinterpret_cast<half2*>(&v0), sc2p);
  out[1] = __hmul2(*reinterpret_cast<half2*>(&v1), sc2p);
  out[2] = __hmul2(*reinterpret_cast<half2*>(&v2), sc2p);
  out[3] = __hmul2(*reinterpret_cast<half2*>(&v3), sc2p);
}

// Fast 12-op FP8-E4M3FN x8 -> FP16x8 (scaled by 2^-8; exact for normals and
// subnormals; cancelled by pre-scaled FP16 block scale = scale_inv * 256.0).
static __device__ __forceinline__ void fp8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned p0 = __byte_perm(q.x, q.y, 0x0400);
  unsigned p1 = __byte_perm(q.x, q.y, 0x0501);
  unsigned p2 = __byte_perm(q.x, q.y, 0x0602);
  unsigned p3 = __byte_perm(q.x, q.y, 0x0703);
  unsigned v0 = ((p0 << 8) & kSign) | ((p0 << 7) & kExponentMantissa);
  unsigned v1 = ((p1 << 8) & kSign) | ((p1 << 7) & kExponentMantissa);
  unsigned v2 = ((p2 << 8) & kSign) | ((p2 << 7) & kExponentMantissa);
  unsigned v3 = ((p3 << 8) & kSign) | ((p3 << 7) & kExponentMantissa);
  out[0] = *reinterpret_cast<const half2*>(&v0);
  out[1] = *reinterpret_cast<const half2*>(&v1);
  out[2] = *reinterpret_cast<const half2*>(&v2);
  out[3] = *reinterpret_cast<const half2*>(&v3);
}

static __device__ __forceinline__ void fp8x8_to_half2x4_scaled(uint2 q, half2 sc2,
                                                        half2 out[4]) {
  fp8x8_to_half2x4(q, out);
  out[0] = __hmul2(out[0], sc2);
  out[1] = __hmul2(out[1], sc2);
  out[2] = __hmul2(out[2], sc2);
  out[3] = __hmul2(out[3], sc2);
}

static __device__ __forceinline__ uint4 w2_ld_cg_u4_novol(const void* p) {
  uint4 v;
  asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

static __device__ __forceinline__ void w2_st_cg_u32(void* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void w2_fma8_u4(float acc[8], uint4 y4, float tw) {
  const half* yh = reinterpret_cast<const half*>(&y4);
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = fmaf(__half2float(yh[j]), tw, acc[j]);
}

inline size_t align256(size_t v) {
  return (v + 255u) & ~static_cast<size_t>(255u);
}

// The W2 of up to 8 rows that computes and sums the expert outputs in one launch. The outputs lie in
// the caller's workspace, tile by tile ([32-column tile][slot][32], then the shared expert's
// [tile][row][32]); the last block to arrive at a tile sums it. The tiles count their arrivals in the
// caller's counters, each on an L2 line of its own, and set them back to zero.
constexpr int32_t kOneLaunchW2MaxRows = 8;
constexpr int kTileCounterStride = 32;  // uint32 per tile

struct W2ModelShape {
  int32_t hidden_size, inter_size, top_k;
};

// The model shape the arguments stand for: a value <= 0 means the default of the W2 descriptors.
inline W2ModelShape w2_model_shape(int32_t hidden_size, int32_t inter_size, int32_t top_k) {
  return {hidden_size > 0 ? hidden_size : 2048, inter_size > 0 ? inter_size : 128,
          top_k > 0 ? top_k : 8};
}

inline bool fp8_w2_one_launch_shape(int32_t H, int32_t I, int32_t top_k) {
  return H == 2048 && (I == 128 || I == 256 || I == 512) && top_k == 8;
}

inline bool nvfp4_w2_one_launch_shape(int32_t H, int32_t I, int32_t top_k) {
  return (H == 2048 && I == 128 && top_k == 8) ||
         (H == 2560 && I == 160 && top_k == 10);
}

inline size_t tile_counter_bytes(int32_t H) {
  return static_cast<size_t>(H >> 5) * kTileCounterStride * sizeof(uint32_t);
}

// One 32-column tile of that memory. The strides are those of the largest call,
// whatever its rows: with strides that depend on the rows the compiler computes
// a 64-bit address of its own for every load of the sum, and the kernels get
// slower.
template <int kTopK>
using W2SlotTile = half[kOneLaunchW2MaxRows * kTopK][32];
using W2SharedTile = half[kOneLaunchW2MaxRows][32];
using W2TileCounter = uint32_t[kTileCounterStride];

// The kernels take the three as separate __restrict__ parameters: nvcc drops
// what it knows about aliasing when they arrive inside a struct.
template <int kTopK>
struct OneLaunchW2Memory {
  W2SlotTile<kTopK>* slots;
  W2SharedTile* shared;
  W2TileCounter* counters;
};

inline size_t one_launch_w2_bytes(int32_t H, int32_t top_k, bool has_shared) {
  return static_cast<size_t>(kOneLaunchW2MaxRows) *
         (top_k + (has_shared ? 1 : 0)) * H * sizeof(half);
}

// The memory of a call, or false (with the error set) when the caller passed too little.
template <int kTopK>
inline bool one_launch_w2_memory(void* workspace, size_t workspace_bytes,
                                 void* counters, size_t counter_bytes,
                                 int32_t H, bool has_shared,
                                 OneLaunchW2Memory<kTopK>* memory) {
  if (workspace == nullptr ||
      workspace_bytes < one_launch_w2_bytes(H, kTopK, has_shared) ||
      counters == nullptr || counter_bytes < tile_counter_bytes(H)) {
    onecat::detail::set_last_error(
        "skinny W2 of up to 8 rows: needs a workspace of 8 * (top_k + 1) * "
        "hidden_size halves and counters of "
        "onecat_moe_skinny_w2_counter_bytes");
    return false;
  }
  memory->slots = static_cast<W2SlotTile<kTopK>*>(workspace);
  memory->shared = reinterpret_cast<W2SharedTile*>(memory->slots + (H >> 5));
  memory->counters = static_cast<W2TileCounter*>(counters);
  return true;
}

}  // namespace onecat::sm70::skinny_moe_detail

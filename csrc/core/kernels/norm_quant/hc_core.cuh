// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for HyperConnection / PLE / DFlash2 (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "kernels/common/core_common.cuh"

#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>


extern "C" OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs);

namespace onecat::sm70::hc_detail {

using onecat::sm70::ceil_div;
using onecat::sm70::fast_sigmoid_f32;
using onecat::sm70::round_f32_to_bf16_rne;
using onecat::sm70::warp_reduce_sum;

static __device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
  return onecat::sm70::block_reduce_sum<8>(val, smem);
}

static __device__ __forceinline__ float silu_f32(float x) {
  return onecat::sm70::fast_silu_f32(x);
}

static __device__ __forceinline__ uint4 pack_f32x8_to_u4(float f0, float f1, float f2,
                                                  float f3, float f4, float f5,
                                                  float f6, float f7) {
  const half2 h01 = __floats2half2_rn(f0, f1);
  const half2 h23 = __floats2half2_rn(f2, f3);
  const half2 h45 = __floats2half2_rn(f4, f5);
  const half2 h67 = __floats2half2_rn(f6, f7);
  uint4 out;
  out.x = *reinterpret_cast<const unsigned int*>(&h01);
  out.y = *reinterpret_cast<const unsigned int*>(&h23);
  out.z = *reinterpret_cast<const unsigned int*>(&h45);
  out.w = *reinterpret_cast<const unsigned int*>(&h67);
  return out;
}

static __device__ __forceinline__ void unpack_u4_to_f32x8(const uint4& raw, float& f0,
                                                   float& f1, float& f2,
                                                   float& f3, float& f4,
                                                   float& f5, float& f6,
                                                   float& f7) {
  const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
  const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
  const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
  const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
  f0 = __low2float(h01);
  f1 = __high2float(h01);
  f2 = __low2float(h23);
  f3 = __high2float(h23);
  f4 = __low2float(h45);
  f5 = __high2float(h45);
  f6 = __low2float(h67);
  f7 = __high2float(h67);
}

static __device__ __forceinline__ float clamp_fp16_f32(float x) {
  return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

struct HcxTp4LlBufs {
  int32_t rank;
  int32_t device_id;
  uint4* ar[4];
  uint4* lora[4];
  uint4* hb[4];
  float* sq;
  float* dpart;
  uint32_t* bar;
  uint32_t* seq;
};

struct Hcx1HopArgs {
  const half* p0;
  const half* res;
  const half* inj;
  const half* nw;
  int32_t nw_full;
  float eps;
  const uint4* wd_fp16;  // FP16: [64,8,4,32] u4 (1MiB)
  const half* inj_w;     // FP16: [64,4,32] half (16KiB)
  const uint4* wu_fp16;  // FP16: [64,8,4,32] u4 (1MiB)
  half* res_out;
  half* blk_out;
  half* inj_out;
  float* sq;
  float* dpart;
  uint32_t* bar;
  uint32_t* seq;
  uint4* ar[4];
  uint4* lora[4];
  uint4* hb[4];
  int32_t rank;
  int32_t M;
  // Optional Stage-0 fused K=1024 -> N=2048 K=128 signed-INT8 QPN8 out_proj
  const uint4* oproj_codes;
  const half* oproj_scales;
};

static __device__ __forceinline__ void hcx_int8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr uint32_t kMask = 0x00ff00ffu;
  constexpr uint32_t kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const uint32_t p0 = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  const uint32_t p1 = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  const uint32_t p2 = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  const uint32_t p3 = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
  out[0] = __hsub2(*reinterpret_cast<const half2*>(&p0), kNine);
  out[1] = __hsub2(*reinterpret_cast<const half2*>(&p1), kNine);
  out[2] = __hsub2(*reinterpret_cast<const half2*>(&p2), kNine);
  out[3] = __hsub2(*reinterpret_cast<const half2*>(&p3), kNine);
}


static __device__ __forceinline__ void hcx_st_vol4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg_f4(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

static __device__ __forceinline__ void hcx_st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ uint4 hcx_ldcsv(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

static __device__ __forceinline__ void hcx_load_w4(uint4 (&wreg)[4],
                                            const uint4* wp, int stagger = 0) {
  if (stagger & 1) {
    wreg[2] = hcx_ldcsv(wp + 2 * 32);
    wreg[3] = hcx_ldcsv(wp + 3 * 32);
    wreg[0] = hcx_ldcsv(wp + 0 * 32);
    wreg[1] = hcx_ldcsv(wp + 1 * 32);
  } else {
    wreg[0] = hcx_ldcsv(wp + 0 * 32);
    wreg[1] = hcx_ldcsv(wp + 1 * 32);
    wreg[2] = hcx_ldcsv(wp + 2 * 32);
    wreg[3] = hcx_ldcsv(wp + 3 * 32);
  }
}

static __device__ __forceinline__ uint2 hcx_ldcg2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
  return r;
}

static __device__ __forceinline__ uint32_t hcx_ld_local_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

static __device__ __forceinline__ half hcx_ld_res_half(const half* p) {
  unsigned short v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return __ushort_as_half(v);
}

static __device__ __forceinline__ void hcx_st_res_half(half* p, half h) {
  unsigned short v = __half_as_ushort(h);
  asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory");
}

static __device__ __forceinline__ void hcx_pf_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

static __device__ __forceinline__ float hcx_fast_rsqrtf(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __device__ __forceinline__ float hcx_fast_rcpf(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __device__ __forceinline__ float hcx_sigm(float x) {
  return hcx_fast_rcpf(1.0f + __expf(-x));
}

static __device__ __forceinline__ bool hcx_has_sentinel_u4(const uint4& v) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(v.x, s) | __vcmpeq2(v.y, s) | __vcmpeq2(v.z, s) |
          __vcmpeq2(v.w, s)) != 0u;
}

static __device__ __forceinline__ uint16_t hcx_escape_sentinel_u16(uint16_t bits) {
  return (bits == 0x7f7fu) ? static_cast<uint16_t>(0x7e00u) : bits;
}

static __device__ __forceinline__ int hcx_dp_swz_np(int np, int rw, int b_out) {
  return np ^ ((rw & 1) << 1) ^ ((rw & 4) << 2) ^ ((b_out << 3) & 0x1c);
}

static __device__ __forceinline__ int hcx_lora_off_u4(int rw, int c32) {
  return (rw * 4 + (c32 >> 3)) * 16 + (c32 & 7);
}

static __device__ __forceinline__ int hcx_inj_off_u4(int rk_slot) {
  return rk_slot * 16 + 8;
}

static __device__ __forceinline__ void hcx_grid_bar_epoch(uint32_t* bar,
                                                   uint32_t target) {
  // Flush every thread's prior global writes to GPU scope before tid==0
  // publishes arrival, then invalidate on release so peer CTA writes are visible.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t value;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(value)
                 : "l"(bar)
                 : "memory");
    if (static_cast<int32_t>((value + 1u) - target) < 0) {
      const long long start = clock64();
      uint32_t iter = 0u;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(value)
                     : "l"(bar)
                     : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
          __trap();
        }
      } while (static_cast<int32_t>(value - target) < 0);
    }
  }
  __syncthreads();
  __threadfence();
}


// H=2560, LORA=320, HC=4, TP=4 (NC_T=80) shared P2P-LL ring contract.
// AR ring offsets MUST match DirectHcxPush (skinny_moe_w2_ws.cuh) byte-for-byte.
constexpr size_t kH2560Nc = 80u;
constexpr size_t kH2560ArM8PageU4 = 4u * kH2560Nc * 32u;         // 10,240 u4
constexpr size_t kH2560ArM8TotalU4 = 4u * kH2560ArM8PageU4;      // 40,960 u4 (655,360 B)
constexpr size_t kH2560ArM64PageU4 = 4u * kH2560Nc * 256u;       // 81,920 u4
constexpr size_t kH2560LoraM8PageU4 = 1024u;                     // 1,024 u4
constexpr size_t kH2560LoraM8TotalU4 = 4u * kH2560LoraM8PageU4;  // 4,096 u4 (65,536 B)
constexpr size_t kH2560LoraM64PageU4 = 5120u;                    // 5,120 u4
constexpr size_t kH2560LoraM8InjOffU4 = 512u;                    // 8*4*16 = 512
constexpr size_t kH2560LoraM64InjOffU4 = 4096u;                  // 64*4*16 = 4096
constexpr size_t kH2560HbM8PageU4 = 4u * kH2560Nc * 8u;          // 2,560 u4
constexpr size_t kH2560HbM8TotalU4 = 4u * kH2560HbM8PageU4;      // 10,240 u4 (163,840 B)
constexpr size_t kH2560HbM64PageU4 = 4u * kH2560Nc * 64u;        // 20,480 u4

static __device__ __forceinline__ int hcx_h2560_lora_off_u4(int rw, int src_rk,
                                                            int k10) {
  return (rw * 4 + src_rk) * 16 + k10;
}

static __device__ __forceinline__ int hcx_h2560_m8_inj_off_u4(int rk_slot) {
  return static_cast<int>(kH2560LoraM8InjOffU4) + rk_slot * 16;
}

static __device__ __forceinline__ int hcx_h2560_m64_inj_off_u4(int rk_slot,
                                                               int rg) {
  return static_cast<int>(kH2560LoraM64InjOffU4) + rk_slot * 16 + rg;
}

template <bool Backoff = false>
static __device__ __forceinline__ uint4 h2560_poll_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  if (__builtin_expect(hcx_has_sentinel_u4(v), 0)) {
    const long long start = clock64();
    uint32_t iter = 0u;
    do {
      if constexpr (Backoff) {
        if (iter >= 4u) asm volatile("nanosleep.u32 32;");
      }
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(p));
      if (((++iter & 0x3ffu) == 0u) && (clock64() - start > 45000000000LL)) {
        __trap();
      }
    } while (hcx_has_sentinel_u4(v));
  }
  return v;
}

static __device__ __forceinline__ void h2560_load_w4(uint4 (&wreg)[4],
                                                     const uint4* wp) {
  wreg[0] = hcx_ldcsv(wp + 0);
  wreg[1] = hcx_ldcsv(wp + 32);
  wreg[2] = hcx_ldcsv(wp + 64);
  wreg[3] = hcx_ldcsv(wp + 96);
}

static __device__ __forceinline__ void h2560_load_w5(uint4 (&wreg)[5],
                                                     const uint4* wp) {
  wreg[0] = hcx_ldcsv(wp + 0);
  wreg[1] = hcx_ldcsv(wp + 32);
  wreg[2] = hcx_ldcsv(wp + 64);
  wreg[3] = hcx_ldcsv(wp + 96);
  wreg[4] = hcx_ldcsv(wp + 128);
}

static __device__ __forceinline__ void h2560_st_cg4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void h2560_st_cg_f4(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

static __device__ __forceinline__ void h2560_st_cg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

static __device__ __forceinline__ void h2560_st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ uint4* h2560_ptr4(uint4* const (&p)[4],
                                                    int idx) {
  return (idx == 0) ? p[0] : ((idx == 1) ? p[1] : ((idx == 2) ? p[2] : p[3]));
}

static __device__ __forceinline__ void h2560_store_mma_f2(
    float* dst_rows, int ld, int rw_ev, int rw_od, int c_lo,
    const float (&acc)[8]) {
  *reinterpret_cast<float2*>(dst_rows + rw_ev * ld + c_lo) =
      make_float2(acc[0], acc[1]);
  *reinterpret_cast<float2*>(dst_rows + rw_od * ld + c_lo) =
      make_float2(acc[2], acc[3]);
  *reinterpret_cast<float2*>(dst_rows + rw_ev * ld + c_lo + 4) =
      make_float2(acc[4], acc[5]);
  *reinterpret_cast<float2*>(dst_rows + rw_od * ld + c_lo + 4) =
      make_float2(acc[6], acc[7]);
}

}  // namespace onecat::sm70::hc_detail

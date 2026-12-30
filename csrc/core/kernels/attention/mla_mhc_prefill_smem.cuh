// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: Vectorized Exact-FP32 SMEM-Collapse Prefill
// mHC Transition (smem4_fp32 primary on 96+ KiB SMEM GPUs, smem2_fp32 fallback
// on 64 KiB SMEM GPUs), Streaming Prefill Expand & Streaming Collapse-RMSNorm
// (H=5120, M>=128).
//
// smem4_fp32 (4 tokens/CTA, 512 threads = 16 warps/SM, 98,304 B dynamic SMEM):
//   - Cuts next_fn_fp16 L2 crossbar traffic in half vs 2-tok/CTA (1.01 vs 2.01 GB
//     at M=4096) while keeping BOTH s_cbuf[4][5120] and [4H -> 24] mixes in 100%
//     EXACT FP32.
//   - Vectorizes hidden_inout_fp32 to LDG.E.128/STG.E.128 (float4, CS),
//     next_fn_fp16 to LDG.E.128 (uint4 = 8 halfs, 8 warp-groups x 3 channels ->
//     120 LDG.128/thread vs 960 LDG.32 in smem2), and collapse_out_fp16 to
//     STG.E.128 (uint4, CS).
//   - Double-buffered XOR-4 bank-conflict-free s_stage[2][4][512] with full
//     next-iter HBM2 + next-stream L2 software prefetching, interleaved
//     stream stores, and parallel epilogue (Warps 0..3 Sinkhorn overlapped
//     with Warps 4..15 RMSNorm scale).
// STRICT HYGIENE: Zero Torch / Python / getenv, arch-neutral csrc/core/,
// zero static SMEM in smem4/smem2, <= 128 regs & STACK == 0 & LOCAL == 0 on SM70.
#pragma once

#include "mla_common.cuh"

namespace onecat::mla_detail {

namespace prefill_smem_detail {

static __device__ __forceinline__ void st_global_cs_f4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
#else
  *ptr = v;
#endif
}

static __device__ __forceinline__ void st_global_cs_f2(float2* ptr, float2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y)
               : "memory");
#else
  *ptr = v;
#endif
}

static __device__ __forceinline__ void st_global_cs_u2(uint2* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y)
               : "memory");
#else
  *ptr = v;
#endif
}

static __device__ __forceinline__ void st_global_cs_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *ptr = v;
#endif
}

// Primary 4-token/CTA exact-FP32 SMEM layout: 98,304 B (96.0 KiB exact) ->
// 1 CTA/SM x 512 threads (16 warps/SM) on 96+ KiB SMEM GPUs:
//   - s_cbuf[4][5120] float    = 81,920 B (EXACT FP32; zero FP16 rounding)
//   - s_stage[2][4][512] float = 16,384 B (double-buffered, XOR-4 conflict-free;
//                                          reused for s_red_acc/s_red_sq/s_tot)
constexpr int kMhcSmem4CbufBytes = 4 * 5120 * static_cast<int>(sizeof(float));
constexpr int kMhcSmem4StageBytes = 2 * 4 * 512 * static_cast<int>(sizeof(float));
constexpr int kMhcSmem4Bytes = kMhcSmem4CbufBytes + kMhcSmem4StageBytes;
static_assert(kMhcSmem4CbufBytes == 81920);
static_assert(kMhcSmem4StageBytes == 16384);
static_assert(kMhcSmem4Bytes == 98304);

// Fallback 2-token/CTA exact-FP32 SMEM layout for 64 KiB SMEM GPUs (e.g. SM75):
// 43,520 B (42.5 KiB <= 48 KiB):
//   - s_cbuf[2][5120] float = 40,960 B (EXACT FP32)
//   - s_params[2][24] float =    256 B (aliasing-safe prologue)
//   - s_red[2][8][32] float =  2,048 B (bank-conflict-free warp reduction)
//   - s_tot[2][32]    float =    256 B (reduced mixes[0..23], inv_rms, inv_c)
constexpr int kMhcSmem2CbufBytes = 2 * 5120 * static_cast<int>(sizeof(float));
constexpr int kMhcSmem2ParamsBytes = 256;
constexpr int kMhcSmem2RedBytes = 2 * 8 * 32 * static_cast<int>(sizeof(float));
constexpr int kMhcSmem2TotBytes = 2 * 32 * static_cast<int>(sizeof(float));
constexpr int kMhcSmem2Bytes = kMhcSmem2CbufBytes + kMhcSmem2ParamsBytes +
                               kMhcSmem2RedBytes + kMhcSmem2TotBytes;
static_assert(kMhcSmem2CbufBytes == 40960);
static_assert(kMhcSmem2RedBytes == 2048);
static_assert(kMhcSmem2TotBytes == 256);
static_assert(kMhcSmem2Bytes == 43520);
static_assert(kMhcSmem2Bytes <= 49152);
static_assert(2 * kMhcSmem2Bytes <= 98304);
static_assert((kMhcSmem2Bytes % 256) == 0);

// Primary 4-token/CTA vectorized LDG.128/STG.128 Exact-FP32 SMEM-collapse
// mHC transition (H=5120, M>=128).
template <bool BlockOutFp32, bool FullCta>
__global__ __launch_bounds__(512, 1) void v41_mhc_transition_smem4_fp32_h5120_kernel(
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* prev_post_fp32,
    const float* prev_comb_fp32, const float* collapse_pre_fp32,
    const __half* __restrict__ collapse_norm_w_fp16,
    __half* __restrict__ collapse_out_fp16,
    const __half* __restrict__ next_fn_fp16,
    const float* __restrict__ next_scale_fp32,
    const float* __restrict__ next_base_fp32, float* out_pre_fp32,
    float* out_post_fp32, float* out_comb_fp32, int32_t num_tokens,
    float norm_eps, float hc_eps, int32_t sinkhorn_iters) {
  constexpr int32_t kH = 5120;
  constexpr int32_t kH4 = 1280;     // float4 elements per stream
  constexpr int32_t kH8 = 640;      // uint4 (8 halfs) elements per stream
  constexpr int32_t kRowH8 = 2560;  // 4 * kH8 uint4 elements per next_fn channel

  // Zero static SMEM: dynamic layout [s_cbuf (81,920 B) | s_stage[2] (16,384 B)].
  extern __shared__ uint4 s_raw[];
  float4* const s_cbuf_f4 = reinterpret_cast<float4*>(s_raw);
  float4* const s_stage0_a = reinterpret_cast<float4*>(
      reinterpret_cast<char*>(s_raw) + kMhcSmem4CbufBytes);
  float4* const s_stage0_b = s_stage0_a + 256;
  float4* const s_stage1_a = s_stage0_a + 512;
  float4* const s_stage1_b = s_stage1_a + 256;

  const int32_t tok_base = static_cast<int32_t>(blockIdx.x) * 4;
  if constexpr (!FullCta) {
    if (tok_base >= num_tokens) return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;       // 0..15
  const int32_t lane = tid & 31;      // 0..31

  // Expand warp-group geometry: 4 tokens x 128 threads/token.
  const int32_t t_loc = tid >> 7;     // 0..3
  const int32_t ltid128 = tid & 127;  // 0..127
  const int32_t my_tok = tok_base + t_loc;
  const bool my_active = FullCta ? true : (my_tok < num_tokens);

  // Project warp-group geometry: 8 groups x 64 threads/group, 3 channels/group.
  const int32_t wg8 = tid >> 6;       // 0..7
  const int32_t ltid64 = tid & 63;    // 0..63
  const int32_t c_base = wg8 * 3;     // 0, 3, ..., 21

  // Load per-token scalars ONCE at prologue before any epilogue writes to
  // potentially aliased out_pre_fp32 / out_post_fp32 / out_comb_fp32.
  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
  float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
  float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
  float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
  float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
  float cp0 = 0.0f, cp1 = 0.0f, cp2 = 0.0f, cp3 = 0.0f;
  if (my_active) {
    const float* const mp = prev_post_fp32 + static_cast<int64_t>(my_tok) * 4;
    const float* const mc = prev_comb_fp32 + static_cast<int64_t>(my_tok) * 16;
    const float* const mcp =
        collapse_pre_fp32 + static_cast<int64_t>(my_tok) * 4;
    p0 = mp[0]; p1 = mp[1]; p2 = mp[2]; p3 = mp[3];
    c00 = mc[0]; c01 = mc[1]; c02 = mc[2]; c03 = mc[3];
    c10 = mc[4]; c11 = mc[5]; c12 = mc[6]; c13 = mc[7];
    c20 = mc[8]; c21 = mc[9]; c22 = mc[10]; c23 = mc[11];
    c30 = mc[12]; c31 = mc[13]; c32 = mc[14]; c33 = mc[15];
    cp0 = mcp[0]; cp1 = mcp[1]; cp2 = mcp[2]; cp3 = mcp[3];
  }

  float4* const my_base4 = my_active
                               ? reinterpret_cast<float4*>(
                                     hidden_inout_fp32 +
                                     static_cast<int64_t>(my_tok) * 4 * kH)
                               : nullptr;
  const float4* const my_prev_f4 =
      (BlockOutFp32 && my_active)
          ? reinterpret_cast<const float4*>(
                static_cast<const float*>(prev_block_out) +
                static_cast<int64_t>(my_tok) * kH)
          : nullptr;
  const uint2* const my_prev_u2 =
      (!BlockOutFp32 && my_active)
          ? reinterpret_cast<const uint2*>(
                static_cast<const __half*>(prev_block_out) +
                static_cast<int64_t>(my_tok) * kH)
          : nullptr;
  const uint4* const fn_u4 = reinterpret_cast<const uint4*>(next_fn_fp16);

  auto mix4 = [](float pv, float y, float a0, float a1, float a2, float a3,
                 float m0, float m1, float m2, float m3) -> float {
    return fmaf(pv, y, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
  };

  float acc[4][3];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      acc[t][k] = 0.0f;
    }
  }
  float xsq = 0.0f;
  float csq = 0.0f;

  // XOR-4 swizzle on odd float4 half makes BOTH STS.128 and LDS.128 0-conflict.
  const int32_t st_odd = ltid128 & 1;
  const int32_t st_slot = ltid128 >> 1;
  const int32_t dst_off =
      st_odd ? (256 + t_loc * 64 + (st_slot ^ 4)) : (t_loc * 64 + st_slot);
  float4* const dst0 = s_stage0_a + dst_off;
  float4* const dst1 = s_stage1_a + dst_off;
  const int32_t rd_b_slot = ltid64 ^ 4;

  auto proj_buf = [&](const float4* sa, const float4* sb, const uint4& w0,
                      const uint4& w1, const uint4& w2) {
    const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&w0.x));
    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&w0.y));
    const float2 f02 = __half22float2(*reinterpret_cast<const half2*>(&w0.z));
    const float2 f03 = __half22float2(*reinterpret_cast<const half2*>(&w0.w));
    const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&w1.x));
    const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&w1.y));
    const float2 f12 = __half22float2(*reinterpret_cast<const half2*>(&w1.z));
    const float2 f13 = __half22float2(*reinterpret_cast<const half2*>(&w1.w));
    const float2 f20 = __half22float2(*reinterpret_cast<const half2*>(&w2.x));
    const float2 f21 = __half22float2(*reinterpret_cast<const half2*>(&w2.y));
    const float2 f22 = __half22float2(*reinterpret_cast<const half2*>(&w2.z));
    const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&w2.w));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float4 xa = sa[t * 64 + ltid64];
      const float4 xb = sb[t * 64 + rd_b_slot];
      acc[t][0] = fmaf(
          f03.y, xb.w,
          fmaf(f03.x, xb.z,
               fmaf(f02.y, xb.y,
                    fmaf(f02.x, xb.x,
                         fmaf(f01.y, xa.w,
                              fmaf(f01.x, xa.z,
                                   fmaf(f00.y, xa.y,
                                        fmaf(f00.x, xa.x, acc[t][0]))))))));
      acc[t][1] = fmaf(
          f13.y, xb.w,
          fmaf(f13.x, xb.z,
               fmaf(f12.y, xb.y,
                    fmaf(f12.x, xb.x,
                         fmaf(f11.y, xa.w,
                              fmaf(f11.x, xa.z,
                                   fmaf(f10.y, xa.y,
                                        fmaf(f10.x, xa.x, acc[t][1]))))))));
      acc[t][2] = fmaf(
          f23.y, xb.w,
          fmaf(f23.x, xb.z,
               fmaf(f22.y, xb.y,
                    fmaf(f22.x, xb.x,
                         fmaf(f21.y, xa.w,
                              fmaf(f21.x, xa.z,
                                   fmaf(f20.y, xa.y,
                                        fmaf(f20.x, xa.x, acc[t][2]))))))));
    }
  };

  // Prefetch it=0 HBM2 loads and (it=0, s=0) next_fn weights before main loop.
  float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 r2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 r3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 yv_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  uint2 yv_u2 = make_uint2(0u, 0u);
  if (my_active) {
    r0 = __ldcs(my_base4 + ltid128);
    r1 = __ldcs(my_base4 + kH4 + ltid128);
    r2 = __ldcs(my_base4 + 2 * kH4 + ltid128);
    r3 = __ldcs(my_base4 + 3 * kH4 + ltid128);
    if constexpr (BlockOutFp32) {
      yv_f4 = __ldcs(my_prev_f4 + ltid128);
    } else {
      yv_u2 = __ldcs(my_prev_u2 + ltid128);
    }
  }
  uint4 w0 = __ldg(fn_u4 + ltid64 + (c_base + 0) * kRowH8);
  uint4 w1 = __ldg(fn_u4 + ltid64 + (c_base + 1) * kRowH8);
  uint4 w2 = __ldg(fn_u4 + ltid64 + (c_base + 2) * kRowH8);

  // Main loop: 10 iterations x 512 cols (= 5120), 4 double-buffered barriers/it.
#pragma unroll 1
  for (int32_t it = 0; it < 10; ++it) {
    const int32_t idx4 = it * 128 + ltid128;
    const int32_t idx8 = it * 64 + ltid64;
    const uint4* const w_base = fn_u4 + idx8;
    const bool has_next = (it + 1 < 10);

    float4 nx0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nx1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nx2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nx3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (my_active) {
      float4 yv;
      if constexpr (BlockOutFp32) {
        yv = yv_f4;
      } else {
        const float2 ya = __half22float2(*reinterpret_cast<const half2*>(&yv_u2.x));
        const float2 yb = __half22float2(*reinterpret_cast<const half2*>(&yv_u2.y));
        yv = make_float4(ya.x, ya.y, yb.x, yb.y);
      }
      nx0 = make_float4(
          mix4(p0, yv.x, r0.x, r1.x, r2.x, r3.x, c00, c10, c20, c30),
          mix4(p0, yv.y, r0.y, r1.y, r2.y, r3.y, c00, c10, c20, c30),
          mix4(p0, yv.z, r0.z, r1.z, r2.z, r3.z, c00, c10, c20, c30),
          mix4(p0, yv.w, r0.w, r1.w, r2.w, r3.w, c00, c10, c20, c30));
      nx1 = make_float4(
          mix4(p1, yv.x, r0.x, r1.x, r2.x, r3.x, c01, c11, c21, c31),
          mix4(p1, yv.y, r0.y, r1.y, r2.y, r3.y, c01, c11, c21, c31),
          mix4(p1, yv.z, r0.z, r1.z, r2.z, r3.z, c01, c11, c21, c31),
          mix4(p1, yv.w, r0.w, r1.w, r2.w, r3.w, c01, c11, c21, c31));
      nx2 = make_float4(
          mix4(p2, yv.x, r0.x, r1.x, r2.x, r3.x, c02, c12, c22, c32),
          mix4(p2, yv.y, r0.y, r1.y, r2.y, r3.y, c02, c12, c22, c32),
          mix4(p2, yv.z, r0.z, r1.z, r2.z, r3.z, c02, c12, c22, c32),
          mix4(p2, yv.w, r0.w, r1.w, r2.w, r3.w, c02, c12, c22, c32));
      nx3 = make_float4(
          mix4(p3, yv.x, r0.x, r1.x, r2.x, r3.x, c03, c13, c23, c33),
          mix4(p3, yv.y, r0.y, r1.y, r2.y, r3.y, c03, c13, c23, c33),
          mix4(p3, yv.z, r0.z, r1.z, r2.z, r3.z, c03, c13, c23, c33),
          mix4(p3, yv.w, r0.w, r1.w, r2.w, r3.w, c03, c13, c23, c33));
      const float4 cv = make_float4(
          fmaf(cp3, nx3.x, fmaf(cp2, nx2.x, fmaf(cp1, nx1.x, cp0 * nx0.x))),
          fmaf(cp3, nx3.y, fmaf(cp2, nx2.y, fmaf(cp1, nx1.y, cp0 * nx0.y))),
          fmaf(cp3, nx3.z, fmaf(cp2, nx2.z, fmaf(cp1, nx1.z, cp0 * nx0.z))),
          fmaf(cp3, nx3.w, fmaf(cp2, nx2.w, fmaf(cp1, nx1.w, cp0 * nx0.w))));
      s_cbuf_f4[t_loc * kH4 + idx4] = cv;
      csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, csq))));
      xsq = fmaf(nx0.x, nx0.x, fmaf(nx0.y, nx0.y, fmaf(nx0.z, nx0.z, fmaf(nx0.w, nx0.w, xsq))));
      xsq = fmaf(nx1.x, nx1.x, fmaf(nx1.y, nx1.y, fmaf(nx1.z, nx1.z, fmaf(nx1.w, nx1.w, xsq))));
      xsq = fmaf(nx2.x, nx2.x, fmaf(nx2.y, nx2.y, fmaf(nx2.z, nx2.z, fmaf(nx2.w, nx2.w, xsq))));
      xsq = fmaf(nx3.x, nx3.x, fmaf(nx3.y, nx3.y, fmaf(nx3.z, nx3.z, fmaf(nx3.w, nx3.w, xsq))));
    }

    // Stream 0: stage nx0 -> store nx0 -> prefetch all 5 HBM2 vectors for it+1.
    *dst0 = nx0;
    if (my_active) st_global_cs_f4(my_base4 + idx4, nx0);
    if (has_next && my_active) {
      const int32_t nidx4 = idx4 + 128;
      r0 = __ldcs(my_base4 + nidx4);
      r1 = __ldcs(my_base4 + kH4 + nidx4);
      r2 = __ldcs(my_base4 + 2 * kH4 + nidx4);
      r3 = __ldcs(my_base4 + 3 * kH4 + nidx4);
      if constexpr (BlockOutFp32) {
        yv_f4 = __ldcs(my_prev_f4 + nidx4);
      } else {
        yv_u2 = __ldcs(my_prev_u2 + nidx4);
      }
    }
    __syncthreads();

    // Stream 1: stage & store nx1, prefetch s=1 weights, project s=0.
    *dst1 = nx1;
    if (my_active) st_global_cs_f4(my_base4 + kH4 + idx4, nx1);
    uint4 nw0 = __ldg(w_base + (c_base + 0) * kRowH8 + 1 * kH8);
    uint4 nw1 = __ldg(w_base + (c_base + 1) * kRowH8 + 1 * kH8);
    uint4 nw2 = __ldg(w_base + (c_base + 2) * kRowH8 + 1 * kH8);
    proj_buf(s_stage0_a, s_stage0_b, w0, w1, w2);
    __syncthreads();

    // Stream 2: stage & store nx2, prefetch s=2 weights, project s=1.
    *dst0 = nx2;
    if (my_active) st_global_cs_f4(my_base4 + 2 * kH4 + idx4, nx2);
    w0 = __ldg(w_base + (c_base + 0) * kRowH8 + 2 * kH8);
    w1 = __ldg(w_base + (c_base + 1) * kRowH8 + 2 * kH8);
    w2 = __ldg(w_base + (c_base + 2) * kRowH8 + 2 * kH8);
    proj_buf(s_stage1_a, s_stage1_b, nw0, nw1, nw2);
    __syncthreads();

    // Stream 3: stage & store nx3, prefetch s=3 weights, project s=2.
    *dst1 = nx3;
    if (my_active) st_global_cs_f4(my_base4 + 3 * kH4 + idx4, nx3);
    nw0 = __ldg(w_base + (c_base + 0) * kRowH8 + 3 * kH8);
    nw1 = __ldg(w_base + (c_base + 1) * kRowH8 + 3 * kH8);
    nw2 = __ldg(w_base + (c_base + 2) * kRowH8 + 3 * kH8);
    proj_buf(s_stage0_a, s_stage0_b, w0, w1, w2);
    __syncthreads();

    // Prefetch (it+1, s=0) weights before projecting s=3.
    if (has_next) {
      const uint4* const nw_base = w_base + 64;
      w0 = __ldg(nw_base + (c_base + 0) * kRowH8);
      w1 = __ldg(nw_base + (c_base + 1) * kRowH8);
      w2 = __ldg(nw_base + (c_base + 2) * kRowH8);
    }
    proj_buf(s_stage1_a, s_stage1_b, nw0, nw1, nw2);
  }

  // Epilogue step 1: reuse s_stage0 (free after Barrier #4 of it=9).
  //   s_red_acc[4][2][32] = 256 floats (1,024 B)
  //   s_red_sq[4][8]      =  32 floats (  128 B)
  //   s_tot[4][32]        = 128 floats (  512 B)
  float* const s_epi = reinterpret_cast<float*>(s_stage0_a);
  float* const s_red_acc = s_epi;
  float* const s_red_sq = s_epi + 256;
  float* const s_tot = s_epi + 320;

  const int32_t subw2 = (tid >> 5) & 1;
  const int32_t subw4 = (tid >> 5) & 3;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float v = warp_reduce_sum(acc[t][k]);
      if (lane == 0) {
        s_red_acc[(t * 2 + subw2) * 32 + (c_base + k)] = v;
      }
    }
  }
  {
    const float rx = warp_reduce_sum(xsq);
    const float rc = warp_reduce_sum(csq);
    if (lane == 0) {
      s_red_sq[t_loc * 8 + subw4] = rx;
      s_red_sq[t_loc * 8 + 4 + subw4] = rc;
    }
  }
  __syncthreads();

  // Epilogue step 2: Warps 0..3 reduce tokens 0..3 in parallel -> s_tot[4][32].
  if (wid < 4 && (FullCta || (tok_base + wid) < num_tokens)) {
    if (lane < 24) {
      s_tot[wid * 32 + lane] = s_red_acc[(wid * 2 + 0) * 32 + lane] +
                               s_red_acc[(wid * 2 + 1) * 32 + lane];
    } else if (lane == 24) {
      const float tot_x =
          (s_red_sq[wid * 8 + 0] + s_red_sq[wid * 8 + 1]) +
          (s_red_sq[wid * 8 + 2] + s_red_sq[wid * 8 + 3]);
      s_tot[wid * 32 + 24] =
          rsqrtf(tot_x / static_cast<float>(4 * kH) + norm_eps);
    } else if (lane == 25) {
      const float tot_c =
          (s_red_sq[wid * 8 + 4] + s_red_sq[wid * 8 + 5]) +
          (s_red_sq[wid * 8 + 6] + s_red_sq[wid * 8 + 7]);
      s_tot[wid * 32 + 25] = rsqrtf(tot_c / static_cast<float>(kH) + norm_eps);
    }
  }
  __syncthreads();

  // Parallel Epilogue:
  //   - Warps 0..3:  20-iter Sinkhorn for tokens 0..3.
  //   - Warps 4..15: Exact FP32 RMSNorm scale (s_cbuf -> collapse_out_fp16 STG.128).
  if (wid < 4) {
    if (FullCta || (tok_base + wid) < num_tokens) {
      const int32_t tok = tok_base + wid;
      const float* const mrow = s_tot + wid * 32;
      const float inv_rms = mrow[24];
      if (lane < 4) {
        const float p = (mrow[lane] * inv_rms) * __ldg(next_scale_fp32 + 0) +
                        __ldg(next_base_fp32 + lane);
        const float q = (mrow[4 + lane] * inv_rms) * __ldg(next_scale_fp32 + 1) +
                        __ldg(next_base_fp32 + 4 + lane);
        out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] =
            v41_sigmoid_f32(p) + hc_eps;
        out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] =
            2.0f * v41_sigmoid_f32(q);
      }

      float v = 0.0f;
      if (lane < 16) {
        v = (mrow[8 + lane] * inv_rms) * __ldg(next_scale_fp32 + 2) +
            __ldg(next_base_fp32 + 8 + lane);
      }
      float rmax = v;
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
      v = (lane < 16) ? expf(v - rmax) : 0.0f;

      float rsum = v;
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
      v = (lane < 16) ? (__fdividef(v, rsum) + hc_eps) : 0.0f;

      float csum = v;
      csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
      csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
      v = (lane < 16) ? __fdividef(v, csum + hc_eps) : 0.0f;

      for (int32_t sit = 1; sit < sinkhorn_iters; ++sit) {
        float rs = v;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        v = (lane < 16) ? __fdividef(v, rs + hc_eps) : 0.0f;

        float cs = v;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        v = (lane < 16) ? __fdividef(v, cs + hc_eps) : 0.0f;
      }
      if (lane < 16) {
        out_comb_fp32[static_cast<int64_t>(tok) * 16 + lane] = v;
      }
    }
  } else {
    const int32_t w_ep = wid - 4;  // 0..11 (3 warps = 96 threads per token)
    const int32_t t_ep =
        (w_ep >= 6) ? ((w_ep >= 9) ? 3 : 2) : ((w_ep >= 3) ? 1 : 0);
    const int32_t lt96 = (w_ep - t_ep * 3) * 32 + lane;
    const int32_t gtok = tok_base + t_ep;
    if (FullCta || gtok < num_tokens) {
      const float inv_c = s_tot[t_ep * 32 + 25];
      const uint4* const nw4 =
          reinterpret_cast<const uint4*>(collapse_norm_w_fp16);
      uint4* const out4 = reinterpret_cast<uint4*>(
          collapse_out_fp16 + static_cast<int64_t>(gtok) * kH);
      const float4* const my_cbuf = s_cbuf_f4 + t_ep * kH4;
      for (int32_t idx8 = lt96; idx8 < kH8; idx8 += 96) {
        const uint4 wu = __ldg(nw4 + idx8);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wu.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wu.w));
        const float4 ca = my_cbuf[idx8 * 2 + 0];
        const float4 cb = my_cbuf[idx8 * 2 + 1];
        const half2 o0 =
            __floats2half2_rn(ca.x * inv_c * w0.x, ca.y * inv_c * w0.y);
        const half2 o1 =
            __floats2half2_rn(ca.z * inv_c * w1.x, ca.w * inv_c * w1.y);
        const half2 o2 =
            __floats2half2_rn(cb.x * inv_c * w2.x, cb.y * inv_c * w2.y);
        const half2 o3 =
            __floats2half2_rn(cb.z * inv_c * w3.x, cb.w * inv_c * w3.y);
        st_global_cs_u4(out4 + idx8,
                        make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                                   *reinterpret_cast<const uint32_t*>(&o1),
                                   *reinterpret_cast<const uint32_t*>(&o2),
                                   *reinterpret_cast<const uint32_t*>(&o3)));
      }
    }
  }
}

// Fallback 2-token/CTA Exact-FP32 SMEM-collapse mHC transition for 64 KiB SMEM GPUs.
template <bool BlockOutFp32>
__global__ __launch_bounds__(256, 2) void v41_mhc_transition_smem2_fp32_h5120_kernel(
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* prev_post_fp32,
    const float* prev_comb_fp32, const float* collapse_pre_fp32,
    const __half* __restrict__ collapse_norm_w_fp16,
    __half* __restrict__ collapse_out_fp16,
    const __half* __restrict__ next_fn_fp16,
    const float* __restrict__ next_scale_fp32,
    const float* __restrict__ next_base_fp32, float* out_pre_fp32,
    float* out_post_fp32, float* out_comb_fp32, int32_t num_tokens,
    float norm_eps, float hc_eps, int32_t sinkhorn_iters) {
  constexpr int32_t kH = 5120;
  constexpr int32_t kH2 = 2560;
  constexpr int32_t kH4 = 1280;
  constexpr int32_t kRowH2 = 10240;

  extern __shared__ uint4 s_raw[];
  float2* const s_cbuf_f2 = reinterpret_cast<float2*>(s_raw);
  float4* const s_cbuf_f4 = reinterpret_cast<float4*>(s_raw);
  float* const s_params =
      reinterpret_cast<float*>(reinterpret_cast<char*>(s_raw) + kMhcSmem2CbufBytes);
  float* const s_red = reinterpret_cast<float*>(
      reinterpret_cast<char*>(s_raw) + kMhcSmem2CbufBytes + kMhcSmem2ParamsBytes);
  float* const s_tot = reinterpret_cast<float*>(
      reinterpret_cast<char*>(s_raw) + kMhcSmem2CbufBytes + kMhcSmem2ParamsBytes +
      kMhcSmem2RedBytes);

  const int32_t tok0 = static_cast<int32_t>(blockIdx.x) * 2;
  if (tok0 >= num_tokens) return;
  const int32_t tok1 = tok0 + 1;
  const bool active1 = (tok1 < num_tokens);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  if (tid < 48) {
    const int32_t tl = (tid >= 24) ? 1 : 0;
    const int32_t k = tid - tl * 24;
    const int32_t gt = tok0 + tl;
    float val = 0.0f;
    if (gt < num_tokens) {
      if (k < 4) {
        val = prev_post_fp32[static_cast<int64_t>(gt) * 4 + k];
      } else if (k < 20) {
        val = prev_comb_fp32[static_cast<int64_t>(gt) * 16 + (k - 4)];
      } else {
        val = collapse_pre_fp32[static_cast<int64_t>(gt) * 4 + (k - 20)];
      }
    }
    s_params[tl * 24 + k] = val;
  }

  float2* const base2_0 = reinterpret_cast<float2*>(
      hidden_inout_fp32 + static_cast<int64_t>(tok0) * 4 * kH);
  const float2* const prev_f2_0 =
      BlockOutFp32 ? reinterpret_cast<const float2*>(
                         static_cast<const float*>(prev_block_out) +
                         static_cast<int64_t>(tok0) * kH)
                   : nullptr;
  const uint32_t* const prev_u1_0 =
      !BlockOutFp32 ? reinterpret_cast<const uint32_t*>(
                          static_cast<const __half*>(prev_block_out) +
                          static_cast<int64_t>(tok0) * kH)
                    : nullptr;
  const uint32_t* const fn_u1 = reinterpret_cast<const uint32_t*>(next_fn_fp16);

  auto load_tok = [&](const float2* b2, const float2* pf2, const uint32_t* pu1,
                      int32_t idx2, float2& r0, float2& r1, float2& r2,
                      float2& r3, float2& yf, uint32_t& yu) {
    r0 = __ldcs(b2 + idx2);
    r1 = __ldcs(b2 + kH2 + idx2);
    r2 = __ldcs(b2 + 2 * kH2 + idx2);
    r3 = __ldcs(b2 + 3 * kH2 + idx2);
    if constexpr (BlockOutFp32) {
      yf = __ldcs(pf2 + idx2);
    } else {
      yu = __ldcs(pu1 + idx2);
    }
  };

  auto mix4 = [](float pv, float y, float a0, float a1, float a2, float a3,
                 float m0, float m1, float m2, float m3) -> float {
    return fmaf(pv, y, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
  };

  auto expand_tok = [&](int32_t tl, int32_t idx2, float2* b2, const float2& r0,
                        const float2& r1, const float2& r2, const float2& r3,
                        const float2& yf, uint32_t yu, float2& nx0, float2& nx1,
                        float2& nx2, float2& nx3, float& xsq, float& csq) {
    float2 yv;
    if constexpr (BlockOutFp32) {
      yv = yf;
    } else {
      yv = __half22float2(*reinterpret_cast<const half2*>(&yu));
    }
    const float* const sp = s_params + tl * 24;
    float2 cv;
    {
      const float pv = sp[0], m0 = sp[4], m1 = sp[8], m2 = sp[12], m3 = sp[16], cp = sp[20];
      nx0 = make_float2(mix4(pv, yv.x, r0.x, r1.x, r2.x, r3.x, m0, m1, m2, m3),
                        mix4(pv, yv.y, r0.y, r1.y, r2.y, r3.y, m0, m1, m2, m3));
      st_global_cs_f2(b2 + idx2, nx0);
      xsq = fmaf(nx0.x, nx0.x, fmaf(nx0.y, nx0.y, xsq));
      cv = make_float2(cp * nx0.x, cp * nx0.y);
    }
    {
      const float pv = sp[1], m0 = sp[5], m1 = sp[9], m2 = sp[13], m3 = sp[17], cp = sp[21];
      nx1 = make_float2(mix4(pv, yv.x, r0.x, r1.x, r2.x, r3.x, m0, m1, m2, m3),
                        mix4(pv, yv.y, r0.y, r1.y, r2.y, r3.y, m0, m1, m2, m3));
      st_global_cs_f2(b2 + kH2 + idx2, nx1);
      xsq = fmaf(nx1.x, nx1.x, fmaf(nx1.y, nx1.y, xsq));
      cv.x = fmaf(cp, nx1.x, cv.x);
      cv.y = fmaf(cp, nx1.y, cv.y);
    }
    {
      const float pv = sp[2], m0 = sp[6], m1 = sp[10], m2 = sp[14], m3 = sp[18], cp = sp[22];
      nx2 = make_float2(mix4(pv, yv.x, r0.x, r1.x, r2.x, r3.x, m0, m1, m2, m3),
                        mix4(pv, yv.y, r0.y, r1.y, r2.y, r3.y, m0, m1, m2, m3));
      st_global_cs_f2(b2 + 2 * kH2 + idx2, nx2);
      xsq = fmaf(nx2.x, nx2.x, fmaf(nx2.y, nx2.y, xsq));
      cv.x = fmaf(cp, nx2.x, cv.x);
      cv.y = fmaf(cp, nx2.y, cv.y);
    }
    {
      const float pv = sp[3], m0 = sp[7], m1 = sp[11], m2 = sp[15], m3 = sp[19], cp = sp[23];
      nx3 = make_float2(mix4(pv, yv.x, r0.x, r1.x, r2.x, r3.x, m0, m1, m2, m3),
                        mix4(pv, yv.y, r0.y, r1.y, r2.y, r3.y, m0, m1, m2, m3));
      st_global_cs_f2(b2 + 3 * kH2 + idx2, nx3);
      xsq = fmaf(nx3.x, nx3.x, fmaf(nx3.y, nx3.y, xsq));
      cv.x = fmaf(cp, nx3.x, cv.x);
      cv.y = fmaf(cp, nx3.y, cv.y);
    }
    csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, csq));
    s_cbuf_f2[tl * kH2 + idx2] = cv;
  };

  float acc0[24];
  float acc1[24];
#pragma unroll
  for (int c = 0; c < 24; ++c) {
    acc0[c] = 0.0f;
    acc1[c] = 0.0f;
  }
  float xsq0 = 0.0f, csq0 = 0.0f;
  float xsq1 = 0.0f, csq1 = 0.0f;

  auto proj_stream = [&](const uint32_t* w_s, const float2& x0,
                         const float2& x1) {
#pragma unroll
    for (int g = 0; g < 6; ++g) {
      const int c0 = g * 4;
      const uint32_t wu0 = __ldg(w_s + (c0 + 0) * kRowH2);
      const uint32_t wu1 = __ldg(w_s + (c0 + 1) * kRowH2);
      const uint32_t wu2 = __ldg(w_s + (c0 + 2) * kRowH2);
      const uint32_t wu3 = __ldg(w_s + (c0 + 3) * kRowH2);

      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wu0));
      acc0[c0 + 0] = fmaf(f0.y, x0.y, fmaf(f0.x, x0.x, acc0[c0 + 0]));
      acc1[c0 + 0] = fmaf(f0.y, x1.y, fmaf(f0.x, x1.x, acc1[c0 + 0]));

      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wu1));
      acc0[c0 + 1] = fmaf(f1.y, x0.y, fmaf(f1.x, x0.x, acc0[c0 + 1]));
      acc1[c0 + 1] = fmaf(f1.y, x1.y, fmaf(f1.x, x1.x, acc1[c0 + 1]));

      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wu2));
      acc0[c0 + 2] = fmaf(f2.y, x0.y, fmaf(f2.x, x0.x, acc0[c0 + 2]));
      acc1[c0 + 2] = fmaf(f2.y, x1.y, fmaf(f2.x, x1.x, acc1[c0 + 2]));

      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wu3));
      acc0[c0 + 3] = fmaf(f3.y, x0.y, fmaf(f3.x, x0.x, acc0[c0 + 3]));
      acc1[c0 + 3] = fmaf(f3.y, x1.y, fmaf(f3.x, x1.x, acc1[c0 + 3]));
    }
  };

  __syncthreads();
#pragma unroll 1
  for (int32_t it = 0; it < 10; ++it) {
    const int32_t idx2 = it * 256 + tid;
    const uint32_t* const w_it = fn_u1 + idx2;

    float2 nx0_0{}, nx0_1{}, nx0_2{}, nx0_3{};
    {
      float2 r0{}, r1{}, r2{}, r3{}, yf{};
      uint32_t yu = 0u;
      load_tok(base2_0, prev_f2_0, prev_u1_0, idx2, r0, r1, r2, r3, yf, yu);
      expand_tok(0, idx2, base2_0, r0, r1, r2, r3, yf, yu, nx0_0, nx0_1, nx0_2,
                 nx0_3, xsq0, csq0);
    }

    float2 nx1_0 = make_float2(0.0f, 0.0f);
    float2 nx1_1 = make_float2(0.0f, 0.0f);
    float2 nx1_2 = make_float2(0.0f, 0.0f);
    float2 nx1_3 = make_float2(0.0f, 0.0f);
    if (active1) {
      float2 r0{}, r1{}, r2{}, r3{}, yf{};
      uint32_t yu = 0u;
      load_tok(base2_0 + 4 * kH2, BlockOutFp32 ? (prev_f2_0 + kH2) : nullptr,
               !BlockOutFp32 ? (prev_u1_0 + kH2) : nullptr, idx2, r0, r1, r2,
               r3, yf, yu);
      expand_tok(1, idx2, base2_0 + 4 * kH2, r0, r1, r2, r3, yf, yu, nx1_0,
                 nx1_1, nx1_2, nx1_3, xsq1, csq1);
    }

    proj_stream(w_it + 0 * kH2, nx0_0, nx1_0);
    proj_stream(w_it + 1 * kH2, nx0_1, nx1_1);
    proj_stream(w_it + 2 * kH2, nx0_2, nx1_2);
    proj_stream(w_it + 3 * kH2, nx0_3, nx1_3);
  }

#pragma unroll
  for (int c = 0; c < 24; ++c) {
    const float v0 = warp_reduce_sum(acc0[c]);
    if (lane == 0) s_red[wid * 32 + c] = v0;
  }
  {
    const float rx0 = warp_reduce_sum(xsq0);
    const float rc0 = warp_reduce_sum(csq0);
    if (lane == 0) {
      s_red[wid * 32 + 24] = rx0;
      s_red[wid * 32 + 25] = rc0;
    }
  }
  if (active1) {
#pragma unroll
    for (int c = 0; c < 24; ++c) {
      const float v1 = warp_reduce_sum(acc1[c]);
      if (lane == 0) s_red[(8 + wid) * 32 + c] = v1;
    }
    const float rx1 = warp_reduce_sum(xsq1);
    const float rc1 = warp_reduce_sum(csq1);
    if (lane == 0) {
      s_red[(8 + wid) * 32 + 24] = rx1;
      s_red[(8 + wid) * 32 + 25] = rc1;
    }
  }
  __syncthreads();

  if (wid == 0 || (wid == 1 && active1)) {
    if (lane < 26) {
      const int32_t base_r = wid * 256 + lane;
      float tot = ((s_red[base_r + 0 * 32] + s_red[base_r + 1 * 32]) +
                   (s_red[base_r + 2 * 32] + s_red[base_r + 3 * 32])) +
                  ((s_red[base_r + 4 * 32] + s_red[base_r + 5 * 32]) +
                   (s_red[base_r + 6 * 32] + s_red[base_r + 7 * 32]));
      if (lane == 24) {
        tot = rsqrtf(tot / static_cast<float>(4 * kH) + norm_eps);
      } else if (lane == 25) {
        tot = rsqrtf(tot / static_cast<float>(kH) + norm_eps);
      }
      s_tot[wid * 32 + lane] = tot;
    }
  }
  __syncthreads();

  {
    const float inv_c0 = s_tot[25];
    const float inv_c1 = active1 ? s_tot[32 + 25] : 0.0f;
    const uint2* const nw2 =
        reinterpret_cast<const uint2*>(collapse_norm_w_fp16);
    uint2* const out2_0 = reinterpret_cast<uint2*>(
        collapse_out_fp16 + static_cast<int64_t>(tok0) * kH);
    uint2* const out2_1 =
        active1 ? reinterpret_cast<uint2*>(
                      collapse_out_fp16 + static_cast<int64_t>(tok1) * kH)
                : nullptr;
#pragma unroll 1
    for (int32_t it = 0; it < 5; ++it) {
      const int32_t idx4 = it * 256 + tid;
      const uint2 wu = __ldg(nw2 + idx4);
      const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
      const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));

      const float4 cv0 = s_cbuf_f4[idx4];
      const half2 o00 =
          __floats2half2_rn(cv0.x * inv_c0 * wa.x, cv0.y * inv_c0 * wa.y);
      const half2 o01 =
          __floats2half2_rn(cv0.z * inv_c0 * wb.x, cv0.w * inv_c0 * wb.y);
      st_global_cs_u2(out2_0 + idx4,
                      make_uint2(*reinterpret_cast<const uint32_t*>(&o00),
                                 *reinterpret_cast<const uint32_t*>(&o01)));

      if (active1) {
        const float4 cv1 = s_cbuf_f4[kH4 + idx4];
        const half2 o10 =
            __floats2half2_rn(cv1.x * inv_c1 * wa.x, cv1.y * inv_c1 * wa.y);
        const half2 o11 =
            __floats2half2_rn(cv1.z * inv_c1 * wb.x, cv1.w * inv_c1 * wb.y);
        st_global_cs_u2(out2_1 + idx4,
                        make_uint2(*reinterpret_cast<const uint32_t*>(&o10),
                                   *reinterpret_cast<const uint32_t*>(&o11)));
      }
    }
  }

  if (wid == 0 || (wid == 1 && active1)) {
    const int32_t tok = tok0 + wid;
    const float* const mrow = s_tot + wid * 32;
    const float inv_rms = mrow[24];
    if (lane < 4) {
      const float p = (mrow[lane] * inv_rms) * __ldg(next_scale_fp32 + 0) +
                      __ldg(next_base_fp32 + lane);
      const float q = (mrow[4 + lane] * inv_rms) * __ldg(next_scale_fp32 + 1) +
                      __ldg(next_base_fp32 + 4 + lane);
      out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] =
          v41_sigmoid_f32(p) + hc_eps;
      out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] =
          2.0f * v41_sigmoid_f32(q);
    }

    float v = 0.0f;
    if (lane < 16) {
      v = (mrow[8 + lane] * inv_rms) * __ldg(next_scale_fp32 + 2) +
          __ldg(next_base_fp32 + 8 + lane);
    }
    float rmax = v;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    v = (lane < 16) ? expf(v - rmax) : 0.0f;

    float rsum = v;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    v = (lane < 16) ? (v / rsum + hc_eps) : 0.0f;

    float csum = v;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    v = (lane < 16) ? (v / (csum + hc_eps)) : 0.0f;

    for (int32_t sit = 1; sit < sinkhorn_iters; ++sit) {
      float rs = v;
      rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
      rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
      v = (lane < 16) ? (v / (rs + hc_eps)) : 0.0f;

      float cs = v;
      cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
      cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
      v = (lane < 16) ? (v / (cs + hc_eps)) : 0.0f;
    }
    if (lane < 16) {
      out_comb_fp32[static_cast<int64_t>(tok) * 16 + lane] = v;
    }
  }
}

// Streaming boundary prefill expand (H=5120, M>=128): 1 CTA/token (5x fewer
// CTAs), caches token-uniform post[4] & comb[16] ONCE in 80 B SMEM (~38 regs
// -> __launch_bounds__(256, 4) with 0B spill, >= 4 CTAs/SM = 32+ warps/SM),
// uses __ldcs + st.global.cs.v4.f32.
template <bool BlockOutFp32>
__global__ __launch_bounds__(256, 4) void v41_mhc_expand_prefill_h5120_kernel(
    const void* __restrict__ block_out, float* __restrict__ hidden_inout_fp32,
    const float* __restrict__ post_fp32, const float* __restrict__ comb_fp32,
    int32_t num_tokens) {
  constexpr int32_t kH = 5120;
  constexpr int32_t kH4 = 1280;
  __shared__ float s_pc[20];  // [0..3]=post, [4..19]=comb (80 B)

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  if (tid < 20) {
    s_pc[tid] = (tid < 4)
                    ? __ldg(post_fp32 + static_cast<int64_t>(tok) * 4 + tid)
                    : __ldg(comb_fp32 + static_cast<int64_t>(tok) * 16 +
                            (tid - 4));
  }
  __syncthreads();

  float4* const base4 = reinterpret_cast<float4*>(
      hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * kH);
  const float4* const prev_f4 =
      BlockOutFp32 ? reinterpret_cast<const float4*>(
                         static_cast<const float*>(block_out) +
                         static_cast<int64_t>(tok) * kH)
                   : nullptr;
  const uint2* const prev_u2 =
      !BlockOutFp32 ? reinterpret_cast<const uint2*>(
                          static_cast<const __half*>(block_out) +
                          static_cast<int64_t>(tok) * kH)
                    : nullptr;

  auto mix4 = [](float pv, float x, float a0, float a1, float a2, float a3,
                 float m0, float m1, float m2, float m3) -> float {
    return fmaf(pv, x, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
  };

#pragma unroll 1
  for (int32_t it = 0; it < 5; ++it) {
    const int32_t idx4 = it * 256 + tid;
    const float4 r0 = __ldcs(base4 + idx4);
    const float4 r1 = __ldcs(base4 + kH4 + idx4);
    const float4 r2 = __ldcs(base4 + 2 * kH4 + idx4);
    const float4 r3 = __ldcs(base4 + 3 * kH4 + idx4);
    float4 xv;
    if constexpr (BlockOutFp32) {
      xv = __ldcs(prev_f4 + idx4);
    } else {
      const uint2 xu = __ldcs(prev_u2 + idx4);
      const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
      const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
      xv = make_float4(xa.x, xa.y, xb.x, xb.y);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float pv = s_pc[s];
      const float m0 = s_pc[4 + s];
      const float m1 = s_pc[8 + s];
      const float m2 = s_pc[12 + s];
      const float m3 = s_pc[16 + s];
      st_global_cs_f4(
          base4 + s * kH4 + idx4,
          make_float4(mix4(pv, xv.x, r0.x, r1.x, r2.x, r3.x, m0, m1, m2, m3),
                      mix4(pv, xv.y, r0.y, r1.y, r2.y, r3.y, m0, m1, m2, m3),
                      mix4(pv, xv.z, r0.z, r1.z, r2.z, r3.z, m0, m1, m2, m3),
                      mix4(pv, xv.w, r0.w, r1.w, r2.w, r3.w, m0, m1, m2, m3)));
    }
  }
}

// Streaming boundary prefill collapse + RMSNorm (H=5120, M>=128):
// Bit-identical reduction order to v41_mhc_collapse_norm_fp16_kernel,
// uses __ldcs on hidden_fp32 + st.global.cs.v2.u32 on out_fp16 + 2 barriers +
// MaxShared carveout + __launch_bounds__(256, 4) (~36 regs, 0B spill,
// 4 CTAs/SM = 32 warps/SM on V100).
__global__ __launch_bounds__(256, 4) void v41_mhc_collapse_norm_prefill_h5120_kernel(
    const float* __restrict__ hidden_fp32, const float* __restrict__ pre_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ out_fp16,
    int32_t num_tokens, float eps) {
  constexpr int32_t kH = 5120;
  constexpr int32_t kH4 = 1280;
  __shared__ float4 s_cbuf[kH4];  // 20,480 B (<= 64 KiB on SM75 too!)
  __shared__ float s_red[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  const float* const pr = pre_fp32 + static_cast<int64_t>(tok) * 4;
  const float p0 = __ldg(pr + 0), p1 = __ldg(pr + 1), p2 = __ldg(pr + 2), p3 = __ldg(pr + 3);
  const float4* const b0 = reinterpret_cast<const float4*>(
      hidden_fp32 + static_cast<int64_t>(tok) * 4 * kH);

  float sq = 0.0f;
#pragma unroll 1
  for (int32_t it = 0; it < 5; ++it) {
    const int32_t idx4 = it * 256 + tid;
    const float4 x0 = __ldcs(b0 + idx4);
    const float4 x1 = __ldcs(b0 + kH4 + idx4);
    const float4 x2 = __ldcs(b0 + 2 * kH4 + idx4);
    const float4 x3 = __ldcs(b0 + 3 * kH4 + idx4);
    const float4 v = make_float4(
        fmaf(p3, x3.x, fmaf(p2, x2.x, fmaf(p1, x1.x, p0 * x0.x))),
        fmaf(p3, x3.y, fmaf(p2, x2.y, fmaf(p1, x1.y, p0 * x0.y))),
        fmaf(p3, x3.z, fmaf(p2, x2.z, fmaf(p1, x1.z, p0 * x0.z))),
        fmaf(p3, x3.w, fmaf(p2, x2.w, fmaf(p1, x1.w, p0 * x0.w))));
    s_cbuf[idx4] = v;
    sq = fmaf(v.x, v.x, sq);
    sq = fmaf(v.y, v.y, sq);
    sq = fmaf(v.z, v.z, sq);
    sq = fmaf(v.w, v.w, sq);
  }

  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    const float tot = warp_reduce_sum(lane < 8 ? s_red[lane] : 0.0f);
    if (lane == 0) {
      s_red[0] = rsqrtf(tot / static_cast<float>(kH) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_red[0];

  const uint2* const w2 = reinterpret_cast<const uint2*>(norm_w_fp16);
  uint2* const o2 = reinterpret_cast<uint2*>(
      out_fp16 + static_cast<int64_t>(tok) * kH);
#pragma unroll 1
  for (int32_t it = 0; it < 5; ++it) {
    const int32_t idx4 = it * 256 + tid;
    const float4 v = s_cbuf[idx4];
    const uint2 wu = __ldg(w2 + idx4);
    const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
    const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
    const half2 h0 = __floats2half2_rn(v.x * inv_rms * wa.x, v.y * inv_rms * wa.y);
    const half2 h1 = __floats2half2_rn(v.z * inv_rms * wb.x, v.w * inv_rms * wb.y);
    st_global_cs_u2(o2 + idx4,
                    make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                               *reinterpret_cast<const uint32_t*>(&h1)));
  }
}

inline bool ensure_smem4_ready(int dev_id) {
  if (dev_id < 0) {
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0) {
      (void)cudaGetLastError();
      return false;
    }
  }
  static std::atomic<int8_t> state[kV41DeviceCapsSlots]{};
  const bool has_slot = (dev_id >= 0 && dev_id < kV41DeviceCapsSlots);
  if (has_slot) {
    const int8_t cur = state[dev_id].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
  }
  int max_optin = 0;
  if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             dev_id) != cudaSuccess) {
    (void)cudaGetLastError();
    if (has_slot) state[dev_id].store(-1, std::memory_order_release);
    return false;
  }
  const void* const fns[3] = {
      reinterpret_cast<const void*>(
          v41_mhc_transition_smem4_fp32_h5120_kernel<true, false>),
      reinterpret_cast<const void*>(
          v41_mhc_transition_smem4_fp32_h5120_kernel<false, true>),
      reinterpret_cast<const void*>(
          v41_mhc_transition_smem4_fp32_h5120_kernel<false, false>),
  };
  bool ok = true;
  size_t max_static = 0u;
  for (int i = 0; i < 3; ++i) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fns[i]) != cudaSuccess) {
      ok = false;
      break;
    }
    max_static = std::max(max_static, attr.sharedSizeBytes);
  }
  ok = ok && (static_cast<size_t>(max_optin) >=
              static_cast<size_t>(kMhcSmem4Bytes) + max_static);
  if (ok) {
    for (int i = 0; i < 3; ++i) {
      const cudaError_t e1 = cudaFuncSetAttribute(
          fns[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kMhcSmem4Bytes);
      const cudaError_t e2 = cudaFuncSetAttribute(
          fns[i], cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      if (e1 != cudaSuccess || e2 != cudaSuccess) {
        ok = false;
        break;
      }
    }
  }
  if (!ok) (void)cudaGetLastError();
  if (has_slot) state[dev_id].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

inline bool ensure_smem2_ready(int dev_id) {
  if (dev_id < 0) {
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0) {
      (void)cudaGetLastError();
      return false;
    }
  }
  static std::atomic<int8_t> state[kV41DeviceCapsSlots]{};
  const bool has_slot = (dev_id >= 0 && dev_id < kV41DeviceCapsSlots);
  if (has_slot) {
    const int8_t cur = state[dev_id].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
  }
  int max_optin = 0;
  if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             dev_id) != cudaSuccess) {
    (void)cudaGetLastError();
    if (has_slot) state[dev_id].store(-1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes a_f32{}, a_f16{};
  const bool got_attr =
      (cudaFuncGetAttributes(
           &a_f32, v41_mhc_transition_smem2_fp32_h5120_kernel<true>) ==
       cudaSuccess) &&
      (cudaFuncGetAttributes(
           &a_f16, v41_mhc_transition_smem2_fp32_h5120_kernel<false>) ==
       cudaSuccess);
  const size_t max_static =
      got_attr ? std::max(a_f32.sharedSizeBytes, a_f16.sharedSizeBytes) : 1024u;
  bool ok = got_attr && (static_cast<size_t>(max_optin) >=
                         static_cast<size_t>(kMhcSmem2Bytes) + max_static);
  if (ok) {
    auto cfg = [](const void* fn) -> bool {
      const cudaError_t e1 = cudaFuncSetAttribute(
          fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kMhcSmem2Bytes);
      const cudaError_t e2 = cudaFuncSetAttribute(
          fn, cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      return e1 == cudaSuccess && e2 == cudaSuccess;
    };
    ok = cfg(reinterpret_cast<const void*>(
             v41_mhc_transition_smem2_fp32_h5120_kernel<true>)) &&
         cfg(reinterpret_cast<const void*>(
             v41_mhc_transition_smem2_fp32_h5120_kernel<false>));
  }
  if (!ok) (void)cudaGetLastError();
  if (has_slot) state[dev_id].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

inline void ensure_collapse_prefill_carveout(int dev_id) {
  if (dev_id < 0 && cudaGetDevice(&dev_id) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  static std::atomic<uint32_t> mask{0u};
  const uint32_t bit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
  if (bit == 0u || (mask.load(std::memory_order_acquire) & bit) == 0u) {
    (void)cudaFuncSetAttribute(v41_mhc_collapse_norm_prefill_h5120_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
    if (bit != 0u) {
      mask.fetch_or(bit, std::memory_order_release);
    }
  }
}

template <bool BlockOutFp32, bool FullCta>
inline void launch_smem4_kernel(const OnecatHcTransitionDesc* desc,
                                unsigned grid, cudaStream_t cu_stream) {
  v41_mhc_transition_smem4_fp32_h5120_kernel<BlockOutFp32, FullCta>
      <<<grid, 512, kMhcSmem4Bytes, cu_stream>>>(
          desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
          desc->prev_comb_fp32, desc->collapse_pre_fp32,
          static_cast<const __half*>(desc->collapse_norm_w_fp16),
          static_cast<__half*>(desc->collapse_out_fp16),
          static_cast<const __half*>(desc->next_fn_weight_fp16),
          desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
          desc->out_post_fp32, desc->out_comb_fp32, desc->num_tokens,
          desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
}

}  // namespace prefill_smem_detail

OnecatStatus try_launch_v41_mhc_transition_smem4(
    const OnecatHcTransitionDesc* desc, int dev_id, cudaStream_t cu_stream) {
  if (desc->num_tokens < 128 || desc->hidden_size != 5120 ||
      !desc->prev_block_out || !desc->prev_post_fp32 || !desc->prev_comb_fp32 ||
      !desc->collapse_pre_fp32 || !desc->collapse_norm_w_fp16 ||
      !desc->collapse_out_fp16) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  // Primary path: 4-token/CTA LDG.128/STG.128 smem4_fp32 (96+ KiB SMEM GPUs).
  const uintptr_t prev_align4 = desc->prev_block_out_fp32 ? 15u : 7u;
  const bool smem4_aligned =
      ((reinterpret_cast<uintptr_t>(desc->hidden_inout_fp32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->prev_block_out) & prev_align4) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->collapse_norm_w_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->collapse_out_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->next_fn_weight_fp16) & 15u) == 0u);
  if (smem4_aligned && prefill_smem_detail::ensure_smem4_ready(dev_id)) {
    const unsigned grid = static_cast<unsigned>((desc->num_tokens + 3) / 4);
    if (desc->prev_block_out_fp32) {
      prefill_smem_detail::launch_smem4_kernel<true, false>(desc, grid,
                                                            cu_stream);
    } else if ((desc->num_tokens & 3) == 0) {
      prefill_smem_detail::launch_smem4_kernel<false, true>(desc, grid,
                                                            cu_stream);
    } else {
      prefill_smem_detail::launch_smem4_kernel<false, false>(desc, grid,
                                                             cu_stream);
    }
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_transition_fp32(smem4_fp32)");
  }

  // Fallback path: 2-token/CTA smem2_fp32 (42.5 KiB <= 64 KiB SMEM GPUs).
  const uintptr_t prev_align2 = desc->prev_block_out_fp32 ? 7u : 3u;
  if (((reinterpret_cast<uintptr_t>(desc->hidden_inout_fp32) & 7u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->prev_block_out) & prev_align2) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->collapse_norm_w_fp16) & 7u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->collapse_out_fp16) & 7u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->next_fn_weight_fp16) & 3u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!prefill_smem_detail::ensure_smem2_ready(dev_id)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const unsigned grid = static_cast<unsigned>((desc->num_tokens + 1) / 2);
  if (desc->prev_block_out_fp32) {
    prefill_smem_detail::v41_mhc_transition_smem2_fp32_h5120_kernel<true>
        <<<grid, 256, prefill_smem_detail::kMhcSmem2Bytes, cu_stream>>>(
            desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
            desc->prev_comb_fp32, desc->collapse_pre_fp32,
            static_cast<const __half*>(desc->collapse_norm_w_fp16),
            static_cast<__half*>(desc->collapse_out_fp16),
            static_cast<const __half*>(desc->next_fn_weight_fp16),
            desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
            desc->out_post_fp32, desc->out_comb_fp32, desc->num_tokens,
            desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
  } else {
    prefill_smem_detail::v41_mhc_transition_smem2_fp32_h5120_kernel<false>
        <<<grid, 256, prefill_smem_detail::kMhcSmem2Bytes, cu_stream>>>(
            desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
            desc->prev_comb_fp32, desc->collapse_pre_fp32,
            static_cast<const __half*>(desc->collapse_norm_w_fp16),
            static_cast<__half*>(desc->collapse_out_fp16),
            static_cast<const __half*>(desc->next_fn_weight_fp16),
            desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
            desc->out_post_fp32, desc->out_comb_fp32, desc->num_tokens,
            desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_transition_fp32(smem2_fp32)");
}

OnecatStatus try_launch_v41_mhc_expand_prefill_h5120(
    const OnecatHcCollapseExpandDesc* desc, cudaStream_t cu_stream) {
  if (desc->num_tokens < 128 || desc->hidden_size != 5120) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t blk_align = desc->block_out_fp32 ? 15u : 7u;
  if (((reinterpret_cast<uintptr_t>(desc->hidden_inout_fp32) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->block_out) & blk_align) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const unsigned grid = static_cast<unsigned>(desc->num_tokens);
  if (desc->block_out_fp32) {
    prefill_smem_detail::v41_mhc_expand_prefill_h5120_kernel<true>
        <<<grid, 256, 0, cu_stream>>>(desc->block_out, desc->hidden_inout_fp32,
                                      desc->post_fp32, desc->comb_fp32,
                                      desc->num_tokens);
  } else {
    prefill_smem_detail::v41_mhc_expand_prefill_h5120_kernel<false>
        <<<grid, 256, 0, cu_stream>>>(desc->block_out, desc->hidden_inout_fp32,
                                      desc->post_fp32, desc->comb_fp32,
                                      desc->num_tokens);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_expand_fp32(prefill_h5120)");
}

OnecatStatus try_launch_v41_mhc_collapse_norm_prefill_h5120(
    const OnecatHcCollapseExpandDesc* desc, int dev_id, cudaStream_t cu_stream) {
  if (desc->num_tokens < 128 || desc->hidden_size != 5120) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (((reinterpret_cast<uintptr_t>(desc->hidden_fp32) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->norm_w_fp16) & 7u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->out_fp16) & 7u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  prefill_smem_detail::ensure_collapse_prefill_carveout(dev_id);
  prefill_smem_detail::v41_mhc_collapse_norm_prefill_h5120_kernel
      <<<static_cast<unsigned>(desc->num_tokens), 256, 0, cu_stream>>>(
          desc->hidden_fp32, desc->pre_fp32,
          static_cast<const __half*>(desc->norm_w_fp16),
          static_cast<__half*>(desc->out_fp16), desc->num_tokens, desc->eps);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_collapse_norm_fp16(prefill_h5120)");
}

}  // namespace onecat::mla_detail

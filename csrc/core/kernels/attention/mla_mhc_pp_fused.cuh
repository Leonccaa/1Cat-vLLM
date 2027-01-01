// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: Lossless Fused PP Stage-Entry & Stage-Exit
// 4-Stream FP32 mHC Kernels (H=5120 primary + generic fallback).
//
// 1. Stage-Entry (`onecat_hc_unpack_mixes_collapse_norm_fp16`):
//    Fuses `tensor_unpack_fp16_scaled_to_fp32` + `hc_mixes_fp32` (exact FP32
//    projection + Sinkhorn) + `hc_collapse_norm_fp16` into ONE 4-token/CTA
//    exact-FP32 SMEM-collapse kernel (512T, 96 KiB opt-in dynamic SMEM, 0B
//    static SMEM for SM75 audit safety), cutting HBM2 traffic from 1,222 MB
//    to 547 MB at M=4096 while keeping `hidden_inout_fp32` bit-identical to
//    standalone unpack and mHC mixes exact to < 1e-6 vs FP64.
//
// 2. Stage-Exit (`onecat_hc_expand_pack_fp16_scaled`):
//    Fuses `hc_expand_fp32` + `tensor_pack_fp32_to_fp16_scaled` into ONE
//    pure-register 512T/CTA (2 CTAs/SM = 32 warps/SM, 64 regs, 352 B SMEM)
//    kernel that streams directly to `dst_fp16` + `dst_scales` without writing
//    back `hidden_fp32`, cutting HBM2 traffic from 1,259 MB to 588 MB at
//    M=4096 with 0 bit mismatches on both `dst_fp16` and `dst_scales`.
//
// STRICT HYGIENE: Zero Torch / Python / getenv, arch-neutral csrc/core/,
// <= 128 regs & STACK == 0 & LOCAL == 0 on SM70/SM75/SM80/SM86.
#pragma once

#include "mla_common.cuh"

namespace onecat::mla_detail {

namespace pp_fused_detail {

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

static __device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

static __device__ __forceinline__ float f4_amax(float4 v) {
  return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

static __device__ __forceinline__ float f2_amax(float2 v) {
  return fmaxf(fabsf(v.x), fabsf(v.y));
}

static __device__ __forceinline__ uint2 pp_f4_to_h4(float4 v, float inv_s) {
  const half2 lo = __floats2half2_rn(v.x * inv_s, v.y * inv_s);
  const half2 hi = __floats2half2_rn(v.z * inv_s, v.w * inv_s);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi));
}

constexpr int kMhcPpSmem4CbufBytes = 4 * 5120 * static_cast<int>(sizeof(float));
constexpr int kMhcPpSmem4StageBytes = 2 * 4 * 512 * static_cast<int>(sizeof(float));
constexpr int kMhcPpSmem4Bytes = kMhcPpSmem4CbufBytes + kMhcPpSmem4StageBytes;
static_assert(kMhcPpSmem4Bytes == 98304);

// ============================================================================
// 1. Stage-Entry Fused Kernel: Unpack FP16-Scaled -> FP32 Hidden + Mixes + Collapse-RMSNorm
// ============================================================================
template <bool FullCta>
__global__ __launch_bounds__(512, 1) void v41_mhc_unpack_mixes_collapse_smem4_h5120_kernel(
    const __half* __restrict__ src_fp16, const float* __restrict__ src_scales,
    float* __restrict__ hidden_out_fp32, const float* collapse_pre_fp32,
    const __half* __restrict__ collapse_norm_w_fp16, __half* __restrict__ collapse_out_fp16,
    const __half* __restrict__ next_fn_fp16, const float* __restrict__ next_scale_fp32,
    const float* __restrict__ next_base_fp32, float* out_pre_fp32, float* out_post_fp32,
    float* out_comb_fp32, int32_t num_tokens, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters) {
  constexpr int32_t kH = 5120;
  constexpr int32_t kH4 = 1280;
  constexpr int32_t kH8 = 640;
  constexpr int32_t kRowH8 = 2560;

  // Zero static SMEM: dynamic layout [s_cbuf (81,920 B) | s_stage[2] (16,384 B)].
  extern __shared__ uint4 s_raw[];
  float4* const s_cbuf_f4 = reinterpret_cast<float4*>(s_raw);
  float4* const s_stage0_a =
      reinterpret_cast<float4*>(reinterpret_cast<char*>(s_raw) + kMhcPpSmem4CbufBytes);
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
  const int32_t t_loc = tid >> 7;     // 0..3
  const int32_t ltid128 = tid & 127;  // 0..127
  const int32_t my_tok = tok_base + t_loc;
  const bool my_active = FullCta ? true : (my_tok < num_tokens);

  const int32_t wg8 = tid >> 6;       // 0..7
  const int32_t ltid64 = tid & 63;    // 0..63
  const int32_t c_base = wg8 * 3;     // 0, 3, ..., 21

  // Load per-token scales and collapse_pre ONCE before epilogue can alias out_pre.
  float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
  float cp0 = 0.0f, cp1 = 0.0f, cp2 = 0.0f, cp3 = 0.0f;
  if (my_active) {
    const float* const msc = src_scales + static_cast<int64_t>(my_tok) * 4;
    const float* const mcp = collapse_pre_fp32 + static_cast<int64_t>(my_tok) * 4;
    sc0 = msc[0]; sc1 = msc[1]; sc2 = msc[2]; sc3 = msc[3];
    cp0 = mcp[0]; cp1 = mcp[1]; cp2 = mcp[2]; cp3 = mcp[3];
  }

  const uint2* const my_src_u2 =
      my_active ? reinterpret_cast<const uint2*>(src_fp16 + static_cast<int64_t>(my_tok) * 4 * kH)
                : nullptr;
  float4* const my_dst_f4 =
      my_active ? reinterpret_cast<float4*>(hidden_out_fp32 + static_cast<int64_t>(my_tok) * 4 * kH)
                : nullptr;
  const uint4* const fn_u4 = reinterpret_cast<const uint4*>(next_fn_fp16);

  auto unpack4 = [](uint2 h, float sc) -> float4 {
    const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&h.x));
    const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&h.y));
    return make_float4(lo.x * sc, lo.y * sc, hi.x * sc, hi.y * sc);
  };

  float acc[4][3];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
#pragma unroll
    for (int k = 0; k < 3; ++k) acc[t][k] = 0.0f;
  }
  float xsq = 0.0f;
  float csq = 0.0f;

  // XOR-4 swizzle on odd float4 half makes BOTH STS.128 and LDS.128 bank-conflict-free.
  const int32_t st_odd = ltid128 & 1;
  const int32_t st_slot = ltid128 >> 1;
  const int32_t dst_off =
      st_odd ? (256 + t_loc * 64 + (st_slot ^ 4)) : (t_loc * 64 + st_slot);
  float4* const dst0 = s_stage0_a + dst_off;
  float4* const dst1 = s_stage1_a + dst_off;
  const int32_t rd_b_slot = ltid64 ^ 4;

  auto proj_buf = [&](const float4* sa, const float4* sb, const uint4& w0, const uint4& w1,
                      const uint4& w2) {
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
                                   fmaf(f00.y, xa.y, fmaf(f00.x, xa.x, acc[t][0]))))))));
      acc[t][1] = fmaf(
          f13.y, xb.w,
          fmaf(f13.x, xb.z,
               fmaf(f12.y, xb.y,
                    fmaf(f12.x, xb.x,
                         fmaf(f11.y, xa.w,
                              fmaf(f11.x, xa.z,
                                   fmaf(f10.y, xa.y, fmaf(f10.x, xa.x, acc[t][1]))))))));
      acc[t][2] = fmaf(
          f23.y, xb.w,
          fmaf(f23.x, xb.z,
               fmaf(f22.y, xb.y,
                    fmaf(f22.x, xb.x,
                         fmaf(f21.y, xa.w,
                              fmaf(f21.x, xa.z,
                                   fmaf(f20.y, xa.y, fmaf(f20.x, xa.x, acc[t][2]))))))));
    }
  };

  uint2 h0 = make_uint2(0u, 0u), h1 = make_uint2(0u, 0u);
  uint2 h2 = make_uint2(0u, 0u), h3 = make_uint2(0u, 0u);
  if (my_active) {
    h0 = __ldcs(my_src_u2 + ltid128);
    h1 = __ldcs(my_src_u2 + kH4 + ltid128);
    h2 = __ldcs(my_src_u2 + 2 * kH4 + ltid128);
    h3 = __ldcs(my_src_u2 + 3 * kH4 + ltid128);
  }
  uint4 w0 = __ldg(fn_u4 + ltid64 + (c_base + 0) * kRowH8);
  uint4 w1 = __ldg(fn_u4 + ltid64 + (c_base + 1) * kRowH8);
  uint4 w2 = __ldg(fn_u4 + ltid64 + (c_base + 2) * kRowH8);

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
      nx0 = unpack4(h0, sc0);
      nx1 = unpack4(h1, sc1);
      nx2 = unpack4(h2, sc2);
      nx3 = unpack4(h3, sc3);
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

    *dst0 = nx0;
    if (my_active) st_global_cs_f4(my_dst_f4 + idx4, nx0);
    if (has_next && my_active) {
      const int32_t nidx4 = idx4 + 128;
      h0 = __ldcs(my_src_u2 + nidx4);
      h1 = __ldcs(my_src_u2 + kH4 + nidx4);
      h2 = __ldcs(my_src_u2 + 2 * kH4 + nidx4);
      h3 = __ldcs(my_src_u2 + 3 * kH4 + nidx4);
    }
    __syncthreads();

    *dst1 = nx1;
    if (my_active) st_global_cs_f4(my_dst_f4 + kH4 + idx4, nx1);
    uint4 nw0 = __ldg(w_base + (c_base + 0) * kRowH8 + 1 * kH8);
    uint4 nw1 = __ldg(w_base + (c_base + 1) * kRowH8 + 1 * kH8);
    uint4 nw2 = __ldg(w_base + (c_base + 2) * kRowH8 + 1 * kH8);
    proj_buf(s_stage0_a, s_stage0_b, w0, w1, w2);
    __syncthreads();

    *dst0 = nx2;
    if (my_active) st_global_cs_f4(my_dst_f4 + 2 * kH4 + idx4, nx2);
    w0 = __ldg(w_base + (c_base + 0) * kRowH8 + 2 * kH8);
    w1 = __ldg(w_base + (c_base + 1) * kRowH8 + 2 * kH8);
    w2 = __ldg(w_base + (c_base + 2) * kRowH8 + 2 * kH8);
    proj_buf(s_stage1_a, s_stage1_b, nw0, nw1, nw2);
    __syncthreads();

    *dst1 = nx3;
    if (my_active) st_global_cs_f4(my_dst_f4 + 3 * kH4 + idx4, nx3);
    nw0 = __ldg(w_base + (c_base + 0) * kRowH8 + 3 * kH8);
    nw1 = __ldg(w_base + (c_base + 1) * kRowH8 + 3 * kH8);
    nw2 = __ldg(w_base + (c_base + 2) * kRowH8 + 3 * kH8);
    proj_buf(s_stage0_a, s_stage0_b, w0, w1, w2);
    __syncthreads();

    if (has_next) {
      const uint4* const nw_base = w_base + 64;
      w0 = __ldg(nw_base + (c_base + 0) * kRowH8);
      w1 = __ldg(nw_base + (c_base + 1) * kRowH8);
      w2 = __ldg(nw_base + (c_base + 2) * kRowH8);
    }
    proj_buf(s_stage1_a, s_stage1_b, nw0, nw1, nw2);
  }

  // Epilogue step 1: reduce partial dots & sq norms in s_stage0 (free after it=9 Barrier #4).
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
      if (lane == 0) s_red_acc[(t * 2 + subw2) * 32 + (c_base + k)] = v;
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

  // Epilogue step 2: Warps 0..3 finalize mixes[0..23] and inv_rms for tokens 0..3.
  if (wid < 4 && (FullCta || (tok_base + wid) < num_tokens)) {
    if (lane < 24) {
      s_tot[wid * 32 + lane] =
          s_red_acc[(wid * 2 + 0) * 32 + lane] + s_red_acc[(wid * 2 + 1) * 32 + lane];
    } else if (lane == 24) {
      const float tot_x = (s_red_sq[wid * 8 + 0] + s_red_sq[wid * 8 + 1]) +
                          (s_red_sq[wid * 8 + 2] + s_red_sq[wid * 8 + 3]);
      s_tot[wid * 32 + 24] = rsqrtf(tot_x / static_cast<float>(4 * kH) + norm_eps);
    } else if (lane == 25) {
      const float tot_c = (s_red_sq[wid * 8 + 4] + s_red_sq[wid * 8 + 5]) +
                          (s_red_sq[wid * 8 + 6] + s_red_sq[wid * 8 + 7]);
      s_tot[wid * 32 + 25] = rsqrtf(tot_c / static_cast<float>(kH) + norm_eps);
    }
  }
  __syncthreads();

  // Parallel Epilogue:
  //   - Warps 0..3:  exact IEEE FP32 Sinkhorn for tokens 0..3.
  //   - Warps 4..15: exact FP32 RMSNorm scale (s_cbuf -> collapse_out_fp16 STG.128).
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
        out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] = v41_sigmoid_f32(p) + hc_eps;
        out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] = 2.0f * v41_sigmoid_f32(q);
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
  } else {
    const int32_t w_ep = wid - 4;  // 0..11 (3 warps = 96 threads per token)
    const int32_t t_ep = (w_ep >= 6) ? ((w_ep >= 9) ? 3 : 2) : ((w_ep >= 3) ? 1 : 0);
    const int32_t lt96 = (w_ep - t_ep * 3) * 32 + lane;
    const int32_t gtok = tok_base + t_ep;
    if (FullCta || gtok < num_tokens) {
      const float inv_c = s_tot[t_ep * 32 + 25];
      const uint4* const nw4 = reinterpret_cast<const uint4*>(collapse_norm_w_fp16);
      uint4* const out4 =
          reinterpret_cast<uint4*>(collapse_out_fp16 + static_cast<int64_t>(gtok) * kH);
      const float4* const my_cbuf = s_cbuf_f4 + t_ep * kH4;
      for (int32_t idx8 = lt96; idx8 < kH8; idx8 += 96) {
        const uint4 wu = __ldg(nw4 + idx8);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wu.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wu.w));
        const float4 ca = my_cbuf[idx8 * 2 + 0];
        const float4 cb = my_cbuf[idx8 * 2 + 1];
        const half2 o0 = __floats2half2_rn(ca.x * inv_c * w0.x, ca.y * inv_c * w0.y);
        const half2 o1 = __floats2half2_rn(ca.z * inv_c * w1.x, ca.w * inv_c * w1.y);
        const half2 o2 = __floats2half2_rn(cb.x * inv_c * w2.x, cb.y * inv_c * w2.y);
        const half2 o3 = __floats2half2_rn(cb.z * inv_c * w3.x, cb.w * inv_c * w3.y);
        st_global_cs_u4(out4 + idx8,
                        make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                                   *reinterpret_cast<const uint32_t*>(&o1),
                                   *reinterpret_cast<const uint32_t*>(&o2),
                                   *reinterpret_cast<const uint32_t*>(&o3)));
      }
    }
  }
}

inline bool ensure_unpack_smem4_ready(int dev_id) {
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
  if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    if (has_slot) state[dev_id].store(-1, std::memory_order_release);
    return false;
  }
  const void* const fns[2] = {
      reinterpret_cast<const void*>(v41_mhc_unpack_mixes_collapse_smem4_h5120_kernel<true>),
      reinterpret_cast<const void*>(v41_mhc_unpack_mixes_collapse_smem4_h5120_kernel<false>),
  };
  bool ok = true;
  size_t max_static = 0u;
  for (int i = 0; i < 2; ++i) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fns[i]) != cudaSuccess) {
      ok = false;
      break;
    }
    max_static = std::max(max_static, attr.sharedSizeBytes);
  }
  ok = ok && (static_cast<size_t>(max_optin) >=
              static_cast<size_t>(kMhcPpSmem4Bytes) + max_static);
  if (ok) {
    for (int i = 0; i < 2; ++i) {
      const cudaError_t e1 = cudaFuncSetAttribute(
          fns[i], cudaFuncAttributeMaxDynamicSharedMemorySize, kMhcPpSmem4Bytes);
      const cudaError_t e2 = cudaFuncSetAttribute(
          fns[i], cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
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

// ============================================================================
// 2. Stage-Exit Fused Kernel: Expand FP32 -> Per-Row Scaled FP16 Pack (No Hidden Writeback!)
//    Primary H=5120: 512T/CTA (2 CTAs/SM = 32 warps/SM, 64 regs, 352 B SMEM, 0B spill).
//    Generic fallback: 256T/CTA 2-pass for any hidden_size % 4 == 0.
// ============================================================================
template <bool BlockOutFp32>
__global__ __launch_bounds__(512, 2) void v41_mhc_expand_pack_fp16_scaled_h5120_kernel(
    const void* __restrict__ block_out, const float* __restrict__ hidden_fp32,
    const float* __restrict__ post_fp32, const float* __restrict__ comb_fp32,
    __half* __restrict__ dst_fp16, float* __restrict__ dst_scales, int32_t num_tokens) {
  constexpr int32_t kH = 5120;
  constexpr int32_t kH2 = 2560;
  __shared__ float s_pc[20];
  __shared__ float s_wmax[4][16];
  __shared__ float s_invs[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  if (tid < 20) {
    s_pc[tid] = (tid < 4) ? __ldg(post_fp32 + static_cast<int64_t>(tok) * 4 + tid)
                          : __ldg(comb_fp32 + static_cast<int64_t>(tok) * 16 + (tid - 4));
  }
  __syncthreads();

  const float2* const base2 =
      reinterpret_cast<const float2*>(hidden_fp32 + static_cast<int64_t>(tok) * 4 * kH);
  const float2* const prev_f2 =
      BlockOutFp32 ? reinterpret_cast<const float2*>(static_cast<const float*>(block_out) +
                                                     static_cast<int64_t>(tok) * kH)
                   : nullptr;
  const uint32_t* const prev_u1 =
      !BlockOutFp32 ? reinterpret_cast<const uint32_t*>(static_cast<const __half*>(block_out) +
                                                        static_cast<int64_t>(tok) * kH)
                    : nullptr;
  uint32_t* const out1 =
      reinterpret_cast<uint32_t*>(dst_fp16 + static_cast<int64_t>(tok) * 4 * kH);

  auto mix4 = [](float pv, float x, float a0, float a1, float a2, float a3, float m0, float m1,
                 float m2, float m3) -> float {
    return fmaf(pv, x, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
  };

  float2 nx0[5], nx1[5], nx2[5], nx3[5];
  float amax0 = 0.0f, amax1 = 0.0f, amax2 = 0.0f, amax3 = 0.0f;

#pragma unroll
  for (int32_t it = 0; it < 5; ++it) {
    const int32_t idx2 = it * 512 + tid;
    const float2 r0 = __ldg(base2 + idx2);
    const float2 r1 = __ldg(base2 + kH2 + idx2);
    const float2 r2 = __ldg(base2 + 2 * kH2 + idx2);
    const float2 r3 = __ldg(base2 + 3 * kH2 + idx2);
    float2 xv;
    if constexpr (BlockOutFp32) {
      xv = __ldg(prev_f2 + idx2);
    } else {
      const uint32_t xu = __ldg(prev_u1 + idx2);
      xv = __half22float2(*reinterpret_cast<const half2*>(&xu));
    }

    nx0[it] = make_float2(
        mix4(s_pc[0], xv.x, r0.x, r1.x, r2.x, r3.x, s_pc[4], s_pc[8], s_pc[12], s_pc[16]),
        mix4(s_pc[0], xv.y, r0.y, r1.y, r2.y, r3.y, s_pc[4], s_pc[8], s_pc[12], s_pc[16]));
    amax0 = fmaxf(amax0, f2_amax(nx0[it]));

    nx1[it] = make_float2(
        mix4(s_pc[1], xv.x, r0.x, r1.x, r2.x, r3.x, s_pc[5], s_pc[9], s_pc[13], s_pc[17]),
        mix4(s_pc[1], xv.y, r0.y, r1.y, r2.y, r3.y, s_pc[5], s_pc[9], s_pc[13], s_pc[17]));
    amax1 = fmaxf(amax1, f2_amax(nx1[it]));

    nx2[it] = make_float2(
        mix4(s_pc[2], xv.x, r0.x, r1.x, r2.x, r3.x, s_pc[6], s_pc[10], s_pc[14], s_pc[18]),
        mix4(s_pc[2], xv.y, r0.y, r1.y, r2.y, r3.y, s_pc[6], s_pc[10], s_pc[14], s_pc[18]));
    amax2 = fmaxf(amax2, f2_amax(nx2[it]));

    nx3[it] = make_float2(
        mix4(s_pc[3], xv.x, r0.x, r1.x, r2.x, r3.x, s_pc[7], s_pc[11], s_pc[15], s_pc[19]),
        mix4(s_pc[3], xv.y, r0.y, r1.y, r2.y, r3.y, s_pc[7], s_pc[11], s_pc[15], s_pc[19]));
    amax3 = fmaxf(amax3, f2_amax(nx3[it]));
  }

  amax0 = warp_reduce_max(amax0);
  amax1 = warp_reduce_max(amax1);
  amax2 = warp_reduce_max(amax2);
  amax3 = warp_reduce_max(amax3);
  if (lane == 0) {
    s_wmax[0][wid] = amax0;
    s_wmax[1][wid] = amax1;
    s_wmax[2][wid] = amax2;
    s_wmax[3][wid] = amax3;
  }
  __syncthreads();

  if (wid < 4) {
    float g = (lane < 16) ? s_wmax[wid][lane] : 0.0f;
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
      g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, mask));
    }
    if (lane == 0) {
      const float scale = (g >= 1e-30f && isfinite(g)) ? (g * (1.0f / 32768.0f)) : 0.0f;
      const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
      dst_scales[static_cast<int64_t>(tok) * 4 + wid] = scale;
      s_invs[wid] = inv_s;
    }
  }
  __syncthreads();

  const float i0 = s_invs[0], i1 = s_invs[1], i2 = s_invs[2], i3 = s_invs[3];
#pragma unroll
  for (int32_t it = 0; it < 5; ++it) {
    const half2 h0 = __floats2half2_rn(nx0[it].x * i0, nx0[it].y * i0);
    out1[0 * kH2 + it * 512 + tid] = *reinterpret_cast<const uint32_t*>(&h0);
  }
#pragma unroll
  for (int32_t it = 0; it < 5; ++it) {
    const half2 h1 = __floats2half2_rn(nx1[it].x * i1, nx1[it].y * i1);
    out1[1 * kH2 + it * 512 + tid] = *reinterpret_cast<const uint32_t*>(&h1);
  }
#pragma unroll
  for (int32_t it = 0; it < 5; ++it) {
    const half2 h2 = __floats2half2_rn(nx2[it].x * i2, nx2[it].y * i2);
    out1[2 * kH2 + it * 512 + tid] = *reinterpret_cast<const uint32_t*>(&h2);
  }
#pragma unroll
  for (int32_t it = 0; it < 5; ++it) {
    const half2 h3 = __floats2half2_rn(nx3[it].x * i3, nx3[it].y * i3);
    out1[3 * kH2 + it * 512 + tid] = *reinterpret_cast<const uint32_t*>(&h3);
  }
}

template <bool BlockOutFp32>
__global__ __launch_bounds__(256, 2) void v41_mhc_expand_pack_fp16_scaled_gen_kernel(
    const void* __restrict__ block_out, const float* __restrict__ hidden_fp32,
    const float* __restrict__ post_fp32, const float* __restrict__ comb_fp32,
    __half* __restrict__ dst_fp16, float* __restrict__ dst_scales, int32_t num_tokens,
    int32_t hidden_size) {
  __shared__ float s_pc[20];
  __shared__ float s_wmax[4][8];
  __shared__ float s_invs[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  if (tid < 20) {
    s_pc[tid] = (tid < 4) ? __ldg(post_fp32 + static_cast<int64_t>(tok) * 4 + tid)
                          : __ldg(comb_fp32 + static_cast<int64_t>(tok) * 16 + (tid - 4));
  }
  __syncthreads();

  const int32_t h4 = hidden_size >> 2;
  const float4* const base4 =
      reinterpret_cast<const float4*>(hidden_fp32 + static_cast<int64_t>(tok) * 4 * hidden_size);
  const float4* const prev_f4 =
      BlockOutFp32 ? reinterpret_cast<const float4*>(static_cast<const float*>(block_out) +
                                                     static_cast<int64_t>(tok) * hidden_size)
                   : nullptr;
  const uint2* const prev_u2 =
      !BlockOutFp32 ? reinterpret_cast<const uint2*>(static_cast<const __half*>(block_out) +
                                                     static_cast<int64_t>(tok) * hidden_size)
                    : nullptr;
  uint2* const out2 =
      reinterpret_cast<uint2*>(dst_fp16 + static_cast<int64_t>(tok) * 4 * hidden_size);

  auto mix4 = [](float pv, float x, float a0, float a1, float a2, float a3, float m0, float m1,
                 float m2, float m3) -> float {
    return fmaf(pv, x, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
  };
  auto load_xv = [&](int32_t i) -> float4 {
    if constexpr (BlockOutFp32) {
      return __ldg(prev_f4 + i);
    } else {
      const uint2 xu = __ldg(prev_u2 + i);
      const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
      const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
      return make_float4(xa.x, xa.y, xb.x, xb.y);
    }
  };

  float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t i = tid; i < h4; i += 256) {
    const float4 r0 = __ldg(base4 + i);
    const float4 r1 = __ldg(base4 + h4 + i);
    const float4 r2 = __ldg(base4 + 2 * h4 + i);
    const float4 r3 = __ldg(base4 + 3 * h4 + i);
    const float4 xv = load_xv(i);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float pv = s_pc[s];
      const float m0 = s_pc[4 + s], m1 = s_pc[8 + s], m2 = s_pc[12 + s], m3 = s_pc[16 + s];
      const float4 nv = make_float4(
          mix4(pv, xv.x, r0.x, r1.x, r2.x, r3.x, m0, m1, m2, m3),
          mix4(pv, xv.y, r0.y, r1.y, r2.y, r3.y, m0, m1, m2, m3),
          mix4(pv, xv.z, r0.z, r1.z, r2.z, r3.z, m0, m1, m2, m3),
          mix4(pv, xv.w, r0.w, r1.w, r2.w, r3.w, m0, m1, m2, m3));
      amax[s] = fmaxf(amax[s], f4_amax(nv));
    }
  }

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float wm = warp_reduce_max(amax[s]);
    if (lane == 0) s_wmax[s][wid] = wm;
  }
  __syncthreads();

  if (wid < 4) {
    float g = (lane < 8) ? s_wmax[wid][lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, mask));
    }
    if (lane == 0) {
      const float scale = (g >= 1e-30f && isfinite(g)) ? (g * (1.0f / 32768.0f)) : 0.0f;
      const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
      dst_scales[static_cast<int64_t>(tok) * 4 + wid] = scale;
      s_invs[wid] = inv_s;
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < h4; i += 256) {
    const float4 r0 = __ldg(base4 + i);
    const float4 r1 = __ldg(base4 + h4 + i);
    const float4 r2 = __ldg(base4 + 2 * h4 + i);
    const float4 r3 = __ldg(base4 + 3 * h4 + i);
    const float4 xv = load_xv(i);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float pv = s_pc[s];
      const float m0 = s_pc[4 + s], m1 = s_pc[8 + s], m2 = s_pc[12 + s], m3 = s_pc[16 + s];
      const float4 nv = make_float4(
          mix4(pv, xv.x, r0.x, r1.x, r2.x, r3.x, m0, m1, m2, m3),
          mix4(pv, xv.y, r0.y, r1.y, r2.y, r3.y, m0, m1, m2, m3),
          mix4(pv, xv.z, r0.z, r1.z, r2.z, r3.z, m0, m1, m2, m3),
          mix4(pv, xv.w, r0.w, r1.w, r2.w, r3.w, m0, m1, m2, m3));
      out2[s * h4 + i] = pp_f4_to_h4(nv, s_invs[s]);
    }
  }
}

}  // namespace pp_fused_detail

inline OnecatStatus launch_hc_unpack_mixes_collapse_norm_fp16(
    const void* src_fp16, const float* src_scales, const OnecatHcTransitionDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_unpack_mixes_collapse_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  if (num_tokens <= 0) return ONECAT_OK;
  if (!src_fp16 || !src_scales || !desc->hidden_inout_fp32 || !desc->collapse_pre_fp32 ||
      !desc->collapse_norm_w_fp16 || !desc->collapse_out_fp16 || !desc->next_fn_weight_fp16 ||
      !desc->next_scale_fp32 || !desc->next_base_fp32 || !desc->out_pre_fp32 ||
      !desc->out_post_fp32 || !desc->out_comb_fp32 || !desc->ws_mixes_fp32 || hidden_size <= 0 ||
      (hidden_size & 3) != 0 || desc->sinkhorn_iters <= 0) {
    onecat::detail::set_last_error("onecat_hc_unpack_mixes_collapse_norm_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_unpack_mixes_collapse_norm_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool smem4_aligned =
      ((reinterpret_cast<uintptr_t>(src_fp16) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->hidden_inout_fp32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->collapse_norm_w_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->collapse_out_fp16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->next_fn_weight_fp16) & 15u) == 0u);
  if (num_tokens >= 64 && hidden_size == 5120 && smem4_aligned &&
      pp_fused_detail::ensure_unpack_smem4_ready(dev)) {
    const unsigned grid = static_cast<unsigned>((num_tokens + 3) / 4);
    if ((num_tokens & 3) == 0) {
      pp_fused_detail::v41_mhc_unpack_mixes_collapse_smem4_h5120_kernel<true>
          <<<grid, 512, pp_fused_detail::kMhcPpSmem4Bytes, cu_stream>>>(
              static_cast<const __half*>(src_fp16), src_scales, desc->hidden_inout_fp32,
              desc->collapse_pre_fp32, static_cast<const __half*>(desc->collapse_norm_w_fp16),
              static_cast<__half*>(desc->collapse_out_fp16),
              static_cast<const __half*>(desc->next_fn_weight_fp16), desc->next_scale_fp32,
              desc->next_base_fp32, desc->out_pre_fp32, desc->out_post_fp32, desc->out_comb_fp32,
              num_tokens, desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
    } else {
      pp_fused_detail::v41_mhc_unpack_mixes_collapse_smem4_h5120_kernel<false>
          <<<grid, 512, pp_fused_detail::kMhcPpSmem4Bytes, cu_stream>>>(
              static_cast<const __half*>(src_fp16), src_scales, desc->hidden_inout_fp32,
              desc->collapse_pre_fp32, static_cast<const __half*>(desc->collapse_norm_w_fp16),
              static_cast<__half*>(desc->collapse_out_fp16),
              static_cast<const __half*>(desc->next_fn_weight_fp16), desc->next_scale_fp32,
              desc->next_base_fp32, desc->out_pre_fp32, desc->out_post_fp32, desc->out_comb_fp32,
              num_tokens, desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
    }
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_unpack_mixes_collapse_norm_fp16(smem4)");
  }

  // Exact unfused fallback (M < 64, H != 5120, or 64 KiB SMEM GPU).
  // Collapse runs before mixes so in-place aliasing of out_pre == collapse_pre stays safe.
  OnecatStatus st = onecat_tensor_unpack_fp16_scaled_to_fp32(
      src_fp16, src_scales, desc->hidden_inout_fp32, num_tokens * 4, hidden_size, stream);
  if (st != ONECAT_OK) return st;

  OnecatHcCollapseExpandDesc col{};
  col.hidden_fp32 = desc->hidden_inout_fp32;
  col.pre_fp32 = desc->collapse_pre_fp32;
  col.norm_w_fp16 = desc->collapse_norm_w_fp16;
  col.out_fp16 = desc->collapse_out_fp16;
  col.num_tokens = num_tokens;
  col.hidden_size = hidden_size;
  col.eps = desc->norm_eps;
  st = onecat_hc_collapse_norm_fp16(&col, stream);
  if (st != ONECAT_OK) return st;

  OnecatHcMixesDesc mix{};
  mix.hidden_fp32 = desc->hidden_inout_fp32;
  mix.fn_weight_fp16 = desc->next_fn_weight_fp16;
  mix.scale_fp32 = desc->next_scale_fp32;
  mix.base_fp32 = desc->next_base_fp32;
  mix.out_pre_fp32 = desc->out_pre_fp32;
  mix.out_post_fp32 = desc->out_post_fp32;
  mix.out_comb_fp32 = desc->out_comb_fp32;
  mix.ws_mixes_fp32 = desc->ws_mixes_fp32;
  mix.num_tokens = num_tokens;
  mix.hidden_size = hidden_size;
  mix.norm_eps = desc->norm_eps;
  mix.hc_eps = desc->hc_eps;
  mix.sinkhorn_iters = desc->sinkhorn_iters;
  return onecat_hc_mixes_fp32(&mix, stream);
}

inline OnecatStatus launch_hc_expand_pack_fp16_scaled(const OnecatHcCollapseExpandDesc* desc,
                                                      void* dst_fp16, float* dst_scales,
                                                      OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_expand_pack_fp16_scaled: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  if (num_tokens <= 0) return ONECAT_OK;
  const float* const hidden_in =
      desc->hidden_fp32 ? desc->hidden_fp32 : desc->hidden_inout_fp32;
  if (!desc->block_out || !hidden_in || !desc->post_fp32 || !desc->comb_fp32 || !dst_fp16 ||
      !dst_scales || hidden_size <= 0 || (hidden_size & 3) != 0) {
    onecat::detail::set_last_error("onecat_hc_expand_pack_fp16_scaled: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_expand_pack_fp16_scaled");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const uintptr_t blk_align2 = desc->block_out_fp32 ? 7u : 3u;
  const bool h5120_aligned =
      ((reinterpret_cast<uintptr_t>(hidden_in) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->block_out) & blk_align2) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst_fp16) & 3u) == 0u);
  if (hidden_size == 5120 && h5120_aligned) {
    const unsigned grid = static_cast<unsigned>(num_tokens);
    if (desc->block_out_fp32) {
      pp_fused_detail::v41_mhc_expand_pack_fp16_scaled_h5120_kernel<true>
          <<<grid, 512, 0, cu_stream>>>(desc->block_out, hidden_in, desc->post_fp32,
                                        desc->comb_fp32, static_cast<__half*>(dst_fp16),
                                        dst_scales, num_tokens);
    } else {
      pp_fused_detail::v41_mhc_expand_pack_fp16_scaled_h5120_kernel<false>
          <<<grid, 512, 0, cu_stream>>>(desc->block_out, hidden_in, desc->post_fp32,
                                        desc->comb_fp32, static_cast<__half*>(dst_fp16),
                                        dst_scales, num_tokens);
    }
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_expand_pack_fp16_scaled(h5120)");
  }
  const unsigned grid = static_cast<unsigned>(num_tokens);
  if (desc->block_out_fp32) {
    pp_fused_detail::v41_mhc_expand_pack_fp16_scaled_gen_kernel<true>
        <<<grid, 256, 0, cu_stream>>>(desc->block_out, hidden_in, desc->post_fp32, desc->comb_fp32,
                                      static_cast<__half*>(dst_fp16), dst_scales, num_tokens,
                                      hidden_size);
  } else {
    pp_fused_detail::v41_mhc_expand_pack_fp16_scaled_gen_kernel<false>
        <<<grid, 256, 0, cu_stream>>>(desc->block_out, hidden_in, desc->post_fp32, desc->comb_fp32,
                                      static_cast<__half*>(dst_fp16), dst_scales, num_tokens,
                                      hidden_size);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_expand_pack_fp16_scaled(gen)");
}

}  // namespace onecat::mla_detail

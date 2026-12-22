// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Volta SM70 mHC m8n8k4 helpers layered over hc_core.cuh.
#pragma once

#include "kernels/norm_quant/hc_core.cuh"
#include "../common/sm70_common.cuh"

#define HC_MMA_8N8K4(C, A0, A1, B0, B1)                             \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace onecat::sm70::hc_detail {

static __device__ __forceinline__ void hcx_mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}


static __device__ __forceinline__ void h2560_mma_oproj_step(float (&acc)[8],
                                                            uint4 pcur,
                                                            uint4 a01,
                                                            uint4 a23) {
  half2 bw[8];
  hcx_int8x8_to_half2x4(make_uint2(pcur.x, pcur.y), bw + 0);
  hcx_int8x8_to_half2x4(make_uint2(pcur.z, pcur.w), bw + 4);
  const uint32_t* const B = reinterpret_cast<const uint32_t*>(bw);
  hcx_mma(acc, a01.x, a01.y, B[0], B[1]);
  hcx_mma(acc, a01.z, a01.w, B[2], B[3]);
  hcx_mma(acc, a23.x, a23.y, B[4], B[5]);
  hcx_mma(acc, a23.z, a23.w, B[6], B[7]);
}

static __device__ __forceinline__ void h2560_oproj_4grp(float (&acc)[8],
                                                        const uint4* code_ptr,
                                                        const half* ox_row,
                                                        int gb) {
  const uint4 pc0 = __ldcs(code_ptr + static_cast<size_t>(gb + 0) * 32);
  const uint4 pc1 = __ldcs(code_ptr + static_cast<size_t>(gb + 1) * 32);
  const uint4 pc2 = __ldcs(code_ptr + static_cast<size_t>(gb + 2) * 32);
  const uint4 pc3 = __ldcs(code_ptr + static_cast<size_t>(gb + 3) * 32);
  const uint4 a01_0 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 0) * 16));
  const uint4 a23_0 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 0) * 16 + 8));
  const uint4 a01_1 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 1) * 16));
  const uint4 a23_1 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 1) * 16 + 8));
  const uint4 a01_2 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 2) * 16));
  const uint4 a23_2 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 2) * 16 + 8));
  h2560_mma_oproj_step(acc, pc0, a01_0, a23_0);
  const uint4 a01_3 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 3) * 16));
  const uint4 a23_3 =
      __ldg(reinterpret_cast<const uint4*>(ox_row + (gb + 3) * 16 + 8));
  h2560_mma_oproj_step(acc, pc1, a01_1, a23_1);
  h2560_mma_oproj_step(acc, pc2, a01_2, a23_2);
  h2560_mma_oproj_step(acc, pc3, a01_3, a23_3);
}

template <int STEPS>
static __device__ __forceinline__ void h2560_oproj_batch_rg(
    const uint4 (&o_code)[STEPS], const half* p0, int g_base, int rg, int M,
    int r8, float (&acc)[8]) {
  const int r_glob = rg * 8 + r8;
  const half* const ox_row =
      (r_glob < M) ? (p0 + static_cast<size_t>(r_glob) * 1536) : nullptr;
#pragma unroll
  for (int step = 0; step < STEPS; ++step) {
    uint4 a01 = make_uint4(0u, 0u, 0u, 0u), a23 = a01;
    if (ox_row) {
      a01 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + step) * 16));
      a23 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + step) * 16 + 8));
    }
    h2560_mma_oproj_step(acc, o_code[step], a01, a23);
  }
}

static __device__ __forceinline__ void h2560_wd_mma_2step(
    float (&acc)[8], const half* x_row, int b_out, const uint4 (&wreg)[4]) {
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int k = (b_out * 2 + s) * 16;
    const uint4 x0 = *reinterpret_cast<const uint4*>(x_row + k);
    const uint4 x1 = *reinterpret_cast<const uint4*>(x_row + k + 8);
    const uint4 w0 = wreg[s * 2 + 0];
    const uint4 w1 = wreg[s * 2 + 1];
    hcx_mma(acc, x0.x, x0.y, w0.x, w0.y);
    hcx_mma(acc, x0.z, x0.w, w0.z, w0.w);
    hcx_mma(acc, x1.x, x1.y, w1.x, w1.y);
    hcx_mma(acc, x1.z, x1.w, w1.z, w1.w);
  }
}

static __device__ __forceinline__ void h2560_wu_mma_5step(
    float (&acc)[8], const half* l_row, int k_base, const uint4 (&wreg_u)[5]) {
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const uint4 xv = *reinterpret_cast<const uint4*>(l_row + k_base + s * 8);
    const uint4 wv = wreg_u[s];
    hcx_mma(acc, xv.x, xv.y, wv.x, wv.y);
    hcx_mma(acc, xv.z, xv.w, wv.z, wv.w);
  }
}

static __device__ __forceinline__ void h2560_decode_inj_g(uint2 inj_raw,
                                                          int lane,
                                                          float (&g)[4]) {
  float g_lane = 0.0f;
  if (lane < 4) {
    const uint32_t iw = (lane & 2) ? inj_raw.y : inj_raw.x;
    const uint16_t ih =
        static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
    g_lane = 2.0f * hcx_sigm(__half2float(__ushort_as_half(ih)) * 0.25f);
  }
  g[0] = __shfl_sync(0xffffffffu, g_lane, 0);
  g[1] = __shfl_sync(0xffffffffu, g_lane, 1);
  g[2] = __shfl_sync(0xffffffffu, g_lane, 2);
  g[3] = __shfl_sync(0xffffffffu, g_lane, 3);
}

static __device__ __forceinline__ float h2560_rank4_sum(int rk, float v_own,
                                                        uint16_t u1,
                                                        uint16_t u2,
                                                        uint16_t u3) {
  const float x1 = __half2float(__ushort_as_half(u1));
  const float x2 = __half2float(__ushort_as_half(u2));
  const float x3 = __half2float(__ushort_as_half(u3));
  const float near = (rk & 1) ? x1 + v_own : v_own + x1;
  const float far = (rk & 1) ? x3 + x2 : x2 + x3;
  const float v = (rk & 2) ? far + near : near + far;
  return __half2float(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f)));
}

static __device__ __forceinline__ void h2560_reduce_sq4_80(
    const float4* sq4_row, int lane, float& s0, float& s1, float& s2,
    float& s3) {
  const float4 q0 = __ldcg(sq4_row + lane);
  const float4 q1 = __ldcg(sq4_row + 32 + lane);
  const float4 q2 = (lane < 16) ? __ldcg(sq4_row + 64 + lane)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  s0 = (q0.x + q1.x) + q2.x;
  s1 = (q0.y + q1.y) + q2.y;
  s2 = (q0.z + q1.z) + q2.z;
  s3 = (q0.w + q1.w) + q2.w;
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, s);
    s1 += __shfl_xor_sync(0xffffffffu, s1, s);
    s2 += __shfl_xor_sync(0xffffffffu, s2, s);
    s3 += __shfl_xor_sync(0xffffffffu, s3, s);
  }
}

static __device__ __forceinline__ void h2560_clear_lora_m8(uint4* lora_rk,
                                                           uint32_t clr_page4,
                                                           int i, int lane,
                                                           uint4 sent) {
  uint4* const lora_clr =
      lora_rk + static_cast<size_t>(clr_page4) * kH2560LoraM8PageU4;
  const int rw_c = i / 10;
  const int k10_c = i - rw_c * 10;
  if (lane < 4) {
    hcx_st_vol4(lora_clr + hcx_h2560_lora_off_u4(rw_c, lane, k10_c), sent);
  }
  if (i < 4 && lane == 4) {
    hcx_st_vol4(lora_clr + hcx_h2560_m8_inj_off_u4(i), sent);
  }
}

static __device__ __forceinline__ void h2560_clear_lora_m64(uint4* lora_rk,
                                                            uint32_t clr_page4,
                                                            int i, int lane,
                                                            uint4 sent) {
  uint4* const lora_clr =
      lora_rk + kH2560LoraM8TotalU4 +
      static_cast<size_t>(clr_page4) * kH2560LoraM64PageU4;
  const int g5 = i / 5;
  const int k5 = i - g5 * 5;
  hcx_st_vol4(lora_clr + hcx_h2560_lora_off_u4(g5 * 4 + (lane >> 3),
                                               (lane >> 1) & 3,
                                               k5 * 2 + (lane & 1)),
              sent);
  if (i < 4 && lane < 8) {
    hcx_st_vol4(lora_clr + hcx_h2560_m64_inj_off_u4(i, lane), sent);
  }
}

static __device__ __forceinline__ float4 h2560_sum4_f4(const float4& v0,
                                                       const float4& v1,
                                                       const float4& v2,
                                                       const float4& v3) {
  return make_float4(
      (v0.x + v1.x) + (v2.x + v3.x), (v0.y + v1.y) + (v2.y + v3.y),
      (v0.z + v1.z) + (v2.z + v3.z), (v0.w + v1.w) + (v2.w + v3.w));
}

static __device__ __forceinline__ void h2560_ar_m8_push(
    uint4* const (&ar)[4], const uint16_t (&s_ar)[8][32], uint32_t page4,
    int rk, int p1, int p2, int p3, int i, int warp, int lane, int n_ar4) {
  if (warp < 3 && lane < n_ar4) {
    const size_t ar_poff0 = static_cast<size_t>(page4) * kH2560ArM8PageU4;
    const int dst_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    hcx_st_vol4(h2560_ptr4(ar, dst_p) + ar_poff0 +
                    (static_cast<size_t>(rk) * kH2560Nc + i) * 32u + lane,
                reinterpret_cast<const uint4*>(&s_ar[0][0])[lane]);
  }
}

static __device__ __forceinline__ void h2560_last_cta_commit_seq(
    uint32_t* bar_slot, uint32_t* seq_slot, uint32_t tag, int t) {
  __threadfence();
  __syncthreads();
  if (t == 0) {
    if (atomicAdd(bar_slot, 1u) == static_cast<uint32_t>(gridDim.x) - 1u) {
      atomicExch(bar_slot, 0u);
      asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(seq_slot),
                   "r"(tag)
                   : "memory");
    }
  }
}

// Internal cross-TU host launchers for M > 8, H=2560, and generic-dim 1-hop TP4 HCX.
OnecatStatus launch_hcx_1hop_mbatch(const Hcx1HopArgs& args,
                                    int32_t num_tokens, int32_t qpn8_mode,
                                    cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_h2560(const OnecatHc1HopDesc* desc,
                                   const HcxTp4LlBufs& bufs,
                                   cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_ar_combine_h2560(const OnecatHc1HopDesc* desc,
                                              const HcxTp4LlBufs& bufs,
                                              cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_generic(const OnecatHc1HopDesc* desc,
                                     const HcxTp4LlBufs& bufs,
                                     int32_t hidden_size, int32_t lora_dim,
                                     int32_t hc_count, cudaStream_t cu_stream);

OnecatStatus launch_hcx_1hop_ar_combine_generic(
    const OnecatHc1HopDesc* desc, const HcxTp4LlBufs& bufs, int32_t hidden_size,
    int32_t hc_count, cudaStream_t cu_stream);

}  // namespace onecat::sm70::hc_detail

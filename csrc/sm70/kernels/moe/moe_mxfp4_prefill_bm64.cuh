// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Zero-Branch BM=64 BK=64 MXFP4 QPN Prefill MoE Kernels
// (SM70 Volta).
//   1. qpn_pf_w13_8w_body / moe_qpn_pf_zb_bm64_w13_8w_swiglu_kernel:
//      256T (8 warps/CTA = 4 Gate + 4 Up, 2 CTAs/SM = 16 warps/SM, 64 KiB L1)
//      fused QPN W13 + FP16-rounded clipped SwiGLU*prob covering full 128-col
//      N-blocks, with c0[4][8] full k=64 ping-pong weight prefetch on rows<=32
//      and paired uint4 LDS.128 HMMA. Shared with
//      moe_qpn_pf_zb_bm64_w13_8w_sk2_fused_kernel (in bm128.cuh) for
//      (I/32) % 4 == 2 shapes (e.g. DeepSeek-V4.1-Flash I=576).
//   2. moe_qpn_pf_zb_bm64_w13_swiglu_kernel<W_HALF>:
//      Fallback fused QPN W13 + SwiGLU*prob for odd (I/32):
//      - W_HALF=3 (192T, 2 CTAs/SM = 12 warps/SM) when (I/32) % 3 == 0.
//      - W_HALF=4 (256T, 2 CTAs/SM = 16 warps/SM) for general I.
//   3. moe_qpn_pf_zb_bm64_bn256_w2_kernel<ExactK64N256>:
//      Zero-branch WN=8 (256T, BN=256, BK=64, 2 CTAs/SM = 16 warps/SM, 64 KiB
//      L1) N-sliceable W2 GEMM with c0[4][8] deep k=64 ping-pong weight
//      prefetch on rows<=32, paired uint4 LDS.128 HMMA, pre-barrier weight
//      prefetch, and st.global.cs.v4.u32 streaming epilogue.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include <type_traits>

#include "moe_fused_common.cuh"

namespace onecat::sm70::moe_detail {

static __device__ __forceinline__ int qpn_pf_fast_div_topk(int slot, int topk) {
  if (topk == 6) return static_cast<int>(static_cast<uint32_t>(slot) / 6u);
  if (topk == 8) return slot >> 3;
  if (topk == 4) return slot >> 2;
  if (topk == 3) return static_cast<int>(static_cast<uint32_t>(slot) / 3u);
  if (topk == 2) return slot >> 1;
  if (topk == 1) return slot;
  if (topk == 16) return slot >> 4;
  return slot / topk;
}

static __device__ __forceinline__ void qpn_st_global_cs_u4(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

static __device__ __forceinline__ uint32_t qpn_swiglu_prob_h2(
    uint32_t g_bits, uint32_t u_bits, float p, float swiglu_limit) {
  const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&g_bits));
  const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&u_bits));
  float g0 = gf.x;
  float g1 = gf.y;
  float u0 = uf.x;
  float u1 = uf.y;
  if (swiglu_limit > 0.0f) {
    g0 = fminf(g0, swiglu_limit);
    g1 = fminf(g1, swiglu_limit);
    u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
    u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
  }
  const half2 out2 = __floats2half2_rn((g0 / (1.0f + __expf(-g0))) * u0 * p,
                                       (g1 / (1.0f + __expf(-g1))) * u1 * p);
  return *reinterpret_cast<const uint32_t*>(&out2);
}

// Non-volatile Volta SM70 m8n8k4 MMA macro: preserves exact per-accumulator
// K-order via "+f" dataflow dependency while allowing ptxas to interleave
// LDS.128 / dequant / LDG across independent m-blocks.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#define ONECAT_QPN_MMA_8N8K4_PIPE(C, A0, A1, B0, B1)                 \
  asm(                                                               \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "              \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                 \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),  \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#else
#define ONECAT_QPN_MMA_8N8K4_PIPE(C, A0, A1, B0, B1) \
  ONECAT_QPN_MMA_8N8K4(C, A0, A1, B0, B1)
#endif

// Paired uint4 (LDS.128) dequant + HMMA884 k=8 update:
//   - Pre-loads initial uint4 pair (av0, av1) BEFORE qpn_dequant8_tm to hide
//     SMEM latency behind the 16 dequant instructions.
//   - Processes m-blocks in pairs (mb0, mb1), halving LDS instructions vs
//     uint2 (LDS.64) with 0 bank conflicts (AS_STRIDE=72 -> 8 rows x 4 banks),
//     separating each accumulator's .xy/.zw updates by 4 independent steps,
//     and keeping peak A-regs to 8 (0B spill!) with 0-ULP bit-exact K order.
template <int AMB, int AS_STRIDE, int N_M>
static __device__ __forceinline__ void qpn_pf_dequant_mma_k8_paired(
    float (&c0)[N_M][8], const half* as_p, uint32_t qword, half2 sca) {
  static_assert(AMB >= 1 && AMB <= N_M, "AMB out of accumulator range");
  uint4 av0 = *reinterpret_cast<const uint4*>(as_p);
  uint4 av1{};
  if constexpr (AMB >= 2) {
    av1 = *reinterpret_cast<const uint4*>(as_p + 8 * AS_STRIDE);
  }
  half2 b0, b1, b2, b3;
  qpn_dequant8_tm(qword, sca, b0, b1, b2, b3);
  const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
  const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
  const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
  const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&b3);

  if constexpr (AMB == 1) {
    ONECAT_QPN_MMA_8N8K4_PIPE(c0[0], av0.x, av0.y, u0, u1);
    ONECAT_QPN_MMA_8N8K4_PIPE(c0[0], av0.z, av0.w, u2, u3);
  } else {
    ONECAT_QPN_MMA_8N8K4_PIPE(c0[0], av0.x, av0.y, u0, u1);
    ONECAT_QPN_MMA_8N8K4_PIPE(c0[1], av1.x, av1.y, u0, u1);
    ONECAT_QPN_MMA_8N8K4_PIPE(c0[0], av0.z, av0.w, u2, u3);
    ONECAT_QPN_MMA_8N8K4_PIPE(c0[1], av1.z, av1.w, u2, u3);
    constexpr int PAIRS = AMB / 2;
#pragma unroll
    for (int p = 1; p < PAIRS; ++p) {
      const int mb0 = p * 2;
      const int mb1 = mb0 + 1;
      av0 = *reinterpret_cast<const uint4*>(as_p + mb0 * 8 * AS_STRIDE);
      av1 = *reinterpret_cast<const uint4*>(as_p + mb1 * 8 * AS_STRIDE);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb0], av0.x, av0.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb1], av1.x, av1.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb0], av0.z, av0.w, u2, u3);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb1], av1.z, av1.w, u2, u3);
    }
    if constexpr ((AMB & 1) != 0) {
      constexpr int mb = AMB - 1;
      av0 = *reinterpret_cast<const uint4*>(as_p + mb * 8 * AS_STRIDE);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb], av0.x, av0.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb], av0.z, av0.w, u2, u3);
    }
  }
}

// Device body for 256-thread (8 warps/CTA = 4 Gate + 4 Up, 16 warps/SM,
// 64 KiB L1) fused QPN W13 + FP16-rounded clipped SwiGLU*prob on full 128-col
// N-blocks (shared with the fused split-K=2 single-launch kernel so zero live
// registers cross the CTA-uniform branch).
static __device__ __forceinline__ void qpn_pf_w13_8w_body(
    half (&As)[2][64][72], const half* (&xrows)[64], float (&s_prob)[64],
    int32_t (&s_meta)[3], const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales, const float* __restrict__ gscales,
    const half* __restrict__ src_act, const float* __restrict__ probs,
    half* __restrict__ act_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int I, int K, int topk,
    float swiglu_limit) {
  constexpr int BM = 64;
  constexpr int THREADS = 256;
  constexpr int AS_STRIDE = 72;
  constexpr int BUF_HALFS = BM * AS_STRIDE;
  constexpr int EP_STRIDE = 136;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= __ldg(tile_cnt)) return;
  const int grp = __ldg(tile_grp + t_idx);
  const int base = __ldg(tile_base + t_idx);
  const int beg = __ldg(goff + grp);
  const int rows = min(BM, __ldg(goff + grp + 1) - beg - base);
  if (rows <= 0) return;
  const int e = __ldg(gids + grp);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int inter_tiles = I >> 5;
  const bool is_up = (wn >= 4);
  const int tn = (is_up ? inter_tiles : 0) +
                 static_cast<int>(blockIdx.x) * 4 + (wn & 3);

  static_assert(sizeof(As) >= static_cast<size_t>(2) * 32 * EP_STRIDE *
                                  sizeof(half),
                "As SMEM too small for W13-8W Gate+Up SwiGLU epilogue");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    const int cr = (tid < rows) ? tid : 0;
    const int slot = __ldg(perm + beg + base + cr);
    xrows[tid] =
        src_act + static_cast<size_t>(qpn_pf_fast_div_topk(slot, topk)) * K;
    s_prob[tid] = (tid < rows) ? __ldg(probs + slot) : 0.0f;
  }

  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(inter_tiles << 1) +
      static_cast<size_t>(tn);
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales + w_row * static_cast<size_t>(K >> 5) * 32u + lane;
  uint2 qa0_init = __ldg(cb);
  uint2 qa1_init = __ldg(cb + 32);
  uint8_t sa_init = __ldg(sb);
  __syncthreads();

  const int ac_ld = (tid & 7) << 3;
  const int ar0_ld = tid >> 3;
  const int as_wr0_off = ar0_ld * AS_STRIDE + ac_ld;
  *reinterpret_cast<uint4*>(&As[0][ar0_ld][ac_ld]) =
      __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + ac_ld));
  if (rows > 32) {
    *reinterpret_cast<uint4*>(&As[0][ar0_ld + 32][ac_ld]) =
        __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + ac_ld));
  }
  const int r_off = ((lane & 3) + ((lane & 16) ? 4 : 0)) * AS_STRIDE;

  if (rows <= 32) {
    uint2 qa0 = qa0_init;
    uint2 qa1 = qa1_init;
    uint2 qa2 = __ldg(cb + 64);
    uint2 qa3 = __ldg(cb + 96);
    uint8_t sa0 = sa_init;
    uint8_t sa1 = __ldg(sb + 32);
    __syncthreads();

    float c0[4][8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
    }

    auto run_deep = [&](auto mb_tag) {
      constexpr int AMB = decltype(mb_tag)::value;
      half* const as_flat = &As[0][0][0];
      uint2 qb0, qb1, qb2, qb3;
      uint8_t sb0, sb1;
      int cur_off = 0;
#pragma unroll 1
      for (int k_ld = 64 + ac_ld;;) {
        {
          const bool has_nxt = (k_ld < K);
          const int nxt_off = BUF_HALFS - cur_off;
          uint4 pf;
          if (has_nxt) {
            pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + k_ld));
            qb0 = __ldg(cb + 128);
            qb1 = __ldg(cb + 160);
            qb2 = __ldg(cb + 192);
            qb3 = __ldg(cb + 224);
            sb0 = __ldg(sb + 64);
            sb1 = __ldg(sb + 96);
          }
          const half* const as0 = as_flat + cur_off + r_off;
          half2 sca = qpn_e8m0_to_half2(sa0);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qa0.x, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qa0.y, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qa1.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qa1.y,
                                                       sca);
          sca = qpn_e8m0_to_half2(sa1);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 32, qa2.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 40, qa2.y,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 48, qa3.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 56, qa3.y,
                                                       sca);
          if (!has_nxt) break;
          *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
          cb += 128;
          sb += 64;
          k_ld += 64;
          __syncthreads();
          cur_off = nxt_off;
        }
        {
          const bool has_nxt = (k_ld < K);
          const int nxt_off = BUF_HALFS - cur_off;
          uint4 pf;
          if (has_nxt) {
            pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + k_ld));
            qa0 = __ldg(cb + 128);
            qa1 = __ldg(cb + 160);
            qa2 = __ldg(cb + 192);
            qa3 = __ldg(cb + 224);
            sa0 = __ldg(sb + 64);
            sa1 = __ldg(sb + 96);
          }
          const half* const as0 = as_flat + cur_off + r_off;
          half2 sca = qpn_e8m0_to_half2(sb0);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qb0.x, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qb0.y, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qb1.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qb1.y,
                                                       sca);
          sca = qpn_e8m0_to_half2(sb1);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 32, qb2.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 40, qb2.y,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 48, qb3.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 56, qb3.y,
                                                       sca);
          if (!has_nxt) break;
          *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
          cb += 128;
          sb += 64;
          k_ld += 64;
          __syncthreads();
          cur_off = nxt_off;
        }
      }
    };

    if (rows > 24) {
      run_deep(std::integral_constant<int, 4>{});
    } else if (rows > 16) {
      run_deep(std::integral_constant<int, 3>{});
    } else if (rows > 8) {
      run_deep(std::integral_constant<int, 2>{});
    } else {
      run_deep(std::integral_constant<int, 1>{});
    }

    const int beg_base_ep = s_meta[0];
    const int rows_ep = s_meta[1];
    const int e_ep = s_meta[2];
    const int tid_ep = static_cast<int>(threadIdx.x);
    const int lane_ep = tid_ep & 31;
    const int wn_ep = tid_ep >> 5;
    const bool is_up_ep = (wn_ep >= 4);
    const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
    const int col_a = (lane_ep & 2);
    const int c_loc = (wn_ep & 3) * 32 + ((lane_ep >> 2) & 3) * 8;
    const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
    half* const s_g = &As[0][0][0];
    half* const s_u = s_g + 32 * EP_STRIDE;
    half* const my_s = is_up_ep ? s_u : s_g;
    const int col_base = static_cast<int>(blockIdx.x) * 128;
    __syncthreads();
#pragma unroll
    for (int mbl = 0; mbl < 4; ++mbl) {
      const int r0 = mbl * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows_ep) {
        half* dst = my_s + r0 * EP_STRIDE + c_loc;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mbl][0] * ep_sc, c0[mbl][1] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mbl][4] * ep_sc, c0[mbl][5] * ep_sc);
      }
      if (r2 < rows_ep) {
        half* dst = my_s + r2 * EP_STRIDE + c_loc;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mbl][2] * ep_sc, c0[mbl][3] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mbl][6] * ep_sc, c0[mbl][7] * ep_sc);
      }
    }
    __syncthreads();
    const int n_vecs = rows_ep * 16;
    for (int idx = tid_ep; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) << 3;
      const uint4 gv =
          *reinterpret_cast<const uint4*>(s_g + ar * EP_STRIDE + ac);
      const uint4 uv =
          *reinterpret_cast<const uint4*>(s_u + ar * EP_STRIDE + ac);
      const float p = s_prob[ar];
      *reinterpret_cast<uint4*>(
          act_out + static_cast<size_t>(beg_base_ep + ar) * I + col_base + ac) =
          make_uint4(qpn_swiglu_prob_h2(gv.x, uv.x, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.y, uv.y, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.z, uv.z, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.w, uv.w, p, swiglu_limit));
    }
    return;
  }

  __syncthreads();
  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  auto run_kloop_full = [&](auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half* const as_flat = &As[0][0][0];
    int cur_off = 0;
    uint2 qa0 = qa0_init;
    uint2 qa1 = qa1_init;
    uint8_t sa = sa_init;
#pragma unroll 1
    for (int k_ld = 64 + ac_ld;; k_ld += 64) {
      const bool has_nxt = (k_ld < K);
      const int nxt_off = BUF_HALFS - cur_off;

      uint4 pf;
      if (has_nxt) {
        pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + k_ld));
      }

      const half* const as0 = as_flat + cur_off + r_off;
      half2 sca = qpn_e8m0_to_half2(sa);
      sa = __ldg(sb + 32);
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qa0.x, sca);
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qa0.y, sca);
      qa0 = __ldg(cb + 64);

      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qa1.x, sca);
      if (has_nxt) {
        *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
        pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + k_ld));
      }
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qa1.y, sca);
      qa1 = __ldg(cb + 96);

      sca = qpn_e8m0_to_half2(sa);
      if (has_nxt) {
        sa = __ldg(sb + 64);
      }
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 32, qa0.x, sca);
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 40, qa0.y, sca);
      if (has_nxt) {
        qa0 = __ldg(cb + 128);
      }

      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 48, qa1.x, sca);
      if (has_nxt) {
        *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off +
                                  32 * AS_STRIDE) = pf;
      }
      qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 56, qa1.y, sca);

      if (!has_nxt) break;
      qa1 = __ldg(cb + 160);
      cb += 128;
      sb += 64;
      __syncthreads();
      cur_off = nxt_off;
    }
  };

  if (rows > 56) {
    run_kloop_full(std::integral_constant<int, 8>{});
  } else if (rows > 48) {
    run_kloop_full(std::integral_constant<int, 7>{});
  } else if (rows > 40) {
    run_kloop_full(std::integral_constant<int, 6>{});
  } else {
    run_kloop_full(std::integral_constant<int, 5>{});
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int tid_ep = static_cast<int>(threadIdx.x);
  const int lane_ep = tid_ep & 31;
  const int wn_ep = tid_ep >> 5;
  const bool is_up_ep = (wn_ep >= 4);
  const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
  const int col_a = (lane_ep & 2);
  const int c_loc = (wn_ep & 3) * 32 + ((lane_ep >> 2) & 3) * 8;
  const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
  half* const s_g = &As[0][0][0];
  half* const s_u = s_g + 32 * EP_STRIDE;
  half* const my_s = is_up_ep ? s_u : s_g;
  const int col_base = static_cast<int>(blockIdx.x) * 128;

  auto flush_w13_8w_pass = [&](auto mb_base_tag, int half_off) {
    constexpr int MB_BASE = decltype(mb_base_tag)::value;
    const int pass_rows = max(0, min(32, rows_ep - half_off));
    __syncthreads();
#pragma unroll
    for (int mbl = 0; mbl < 4; ++mbl) {
      const int mb = MB_BASE + mbl;
      const int r0 = mbl * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < pass_rows) {
        half* dst = my_s + r0 * EP_STRIDE + c_loc;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
      }
      if (r2 < pass_rows) {
        half* dst = my_s + r2 * EP_STRIDE + c_loc;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
      }
    }
    __syncthreads();
    const int n_vecs = pass_rows * 16;
    for (int idx = tid_ep; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) << 3;
      const uint4 gv =
          *reinterpret_cast<const uint4*>(s_g + ar * EP_STRIDE + ac);
      const uint4 uv =
          *reinterpret_cast<const uint4*>(s_u + ar * EP_STRIDE + ac);
      const float p = s_prob[half_off + ar];
      *reinterpret_cast<uint4*>(
          act_out + static_cast<size_t>(beg_base_ep + half_off + ar) * I +
          col_base + ac) =
          make_uint4(qpn_swiglu_prob_h2(gv.x, uv.x, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.y, uv.y, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.z, uv.z, p, swiglu_limit),
                     qpn_swiglu_prob_h2(gv.w, uv.w, p, swiglu_limit));
    }
  };

  flush_w13_8w_pass(std::integral_constant<int, 0>{}, 0);
  flush_w13_8w_pass(std::integral_constant<int, 4>{}, 32);
}

__global__ __launch_bounds__(256, 2) void
moe_qpn_pf_zb_bm64_w13_8w_swiglu_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    const float* __restrict__ probs, half* __restrict__ act_out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const int32_t* __restrict__ tile_grp,
    const int32_t* __restrict__ tile_base, const int32_t* __restrict__ tile_cnt,
    int I, int K, int topk, float swiglu_limit) {
  __shared__ __align__(16) half As[2][64][72];
  __shared__ const half* xrows[64];
  __shared__ float s_prob[64];
  __shared__ int32_t s_meta[3];
  qpn_pf_w13_8w_body(As, xrows, s_prob, s_meta, qcodes, qscales, gscales,
                     src_act, probs, act_out, perm, gids, goff, tile_grp,
                     tile_base, tile_cnt, I, K, topk, swiglu_limit);
}

// Fused non-interleaved QPN W13 + clipped SwiGLU*prob:
//   - W_HALF=3: 192T (3 Gate + 3 Up), 2 CTAs/SM = 12 warps/SM (64 KiB L1),
//     exact 6 CTAs for I=576 (0% wasted warps, compile-time valid_tile=true).
//   - W_HALF=4: 256T (4 Gate + 4 Up), 2 CTAs/SM = 16 warps/SM (general I).
template <int W_HALF>
__global__ __launch_bounds__(256, 2) void
moe_qpn_pf_zb_bm64_w13_swiglu_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    const float* __restrict__ probs, half* __restrict__ act_out,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const int32_t* __restrict__ tile_grp,
    const int32_t* __restrict__ tile_base, const int32_t* __restrict__ tile_cnt,
    int I, int K, int topk, float swiglu_limit) {
  static_assert(W_HALF == 3 || W_HALF == 4, "W_HALF must be 3 or 4");
  constexpr int BM = 64;
  constexpr int THREADS = W_HALF * 64;
  constexpr int AS_STRIDE = 72;
  constexpr int BUF_HALFS = BM * AS_STRIDE;
  constexpr int EP_STRIDE = W_HALF * 32 + 8;  // 104 (WN=3) or 136 (WN=4)
  constexpr bool kExactTiles = (W_HALF == 3);

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= __ldg(tile_cnt)) return;
  const int grp = __ldg(tile_grp + t_idx);
  const int base = __ldg(tile_base + t_idx);
  const int beg = __ldg(goff + grp);
  const int rows = min(BM, __ldg(goff + grp + 1) - beg - base);
  if (rows <= 0) return;
  const int e = __ldg(gids + grp);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int inter_tiles = I >> 5;
  const int n_tiles_total = inter_tiles << 1;
  const bool is_up = (wn >= W_HALF);
  const int local_wn = is_up ? (wn - W_HALF) : wn;
  const int local_tile = static_cast<int>(blockIdx.x) * W_HALF + local_wn;
  const bool valid_tile = kExactTiles ? true : (local_tile < inter_tiles);
  const int tn = is_up ? (inter_tiles + local_tile) : local_tile;
  const int safe_tn = valid_tile ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* xrows[BM];
  __shared__ float s_prob[BM];
  __shared__ int32_t s_meta[3];

  static_assert(sizeof(As) >= static_cast<size_t>(2) * 32 * EP_STRIDE *
                                  sizeof(half),
                "As SMEM too small for Gate+Up SwiGLU epilogue");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    const int cr = (tid < rows) ? tid : 0;
    const int pos = beg + base + cr;
    const int slot = __ldg(perm + pos);
    xrows[tid] =
        src_act + static_cast<size_t>(qpn_pf_fast_div_topk(slot, topk)) * K;
    s_prob[tid] = (tid < rows) ? __ldg(probs + slot) : 0.0f;
  }

  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(n_tiles_total) +
      static_cast<size_t>(safe_tn);
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales + w_row * static_cast<size_t>(K >> 5) * 32u + lane;
  // Pre-issue initial weight/scale loads BEFORE barriers so HBM2 weight fetch
  // overlaps completely with perm/xrows gather + As[0] activation load!
  uint2 qa0_init = valid_tile ? __ldg(cb) : make_uint2(0u, 0u);
  uint8_t sa_init = valid_tile ? __ldg(sb) : 0u;
  __syncthreads();

  const int ac_ld = (tid & 7) << 3;
  const int ar0_ld = tid >> 3;
  const int as_wr0_off = ar0_ld * AS_STRIDE + ac_ld;
  *reinterpret_cast<uint4*>(&As[0][ar0_ld][ac_ld]) =
      __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + ac_ld));
  if constexpr (W_HALF == 3) {
    if (rows > 24) {
      *reinterpret_cast<uint4*>(&As[0][ar0_ld + 24][ac_ld]) =
          __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 24] + ac_ld));
    }
    if (rows > 48 && ar0_ld < 16) {
      *reinterpret_cast<uint4*>(&As[0][ar0_ld + 48][ac_ld]) =
          __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 48] + ac_ld));
    }
  } else {
    if (rows > 32) {
      *reinterpret_cast<uint4*>(&As[0][ar0_ld + 32][ac_ld]) =
          __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + ac_ld));
    }
  }

  const int r_off = ((lane & 3) + ((lane & 16) ? 4 : 0)) * AS_STRIDE;
  __syncthreads();

  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  auto run_kloop = [&](auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half* const as_flat = &As[0][0][0];
    int cur_off = 0;
    uint2 qa0 = qa0_init;
    uint8_t sa = sa_init;
#pragma unroll 1
    for (int k_ld = 64 + ac_ld;; k_ld += 64) {
      const bool has_nxt = (k_ld < K);
      const int nxt_off = BUF_HALFS - cur_off;

      uint4 pf = make_uint4(0u, 0u, 0u, 0u);
      if (has_nxt) {
        pf = __ldg(reinterpret_cast<const uint4*>(xrows[ar0_ld] + k_ld));
      }

      const half* const as0 = as_flat + cur_off + r_off;
      half2 sca{};
      uint2 qa1 = make_uint2(0u, 0u);
      if (valid_tile) {
        sca = qpn_e8m0_to_half2(sa);
        qa1 = __ldg(cb + 32);
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qa0.x, sca);
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qa0.y, sca);
      }

      if (has_nxt) {
        *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
        if constexpr (W_HALF == 3) {
          if constexpr (AMB > 3) {
            pf = __ldg(
                reinterpret_cast<const uint4*>(xrows[ar0_ld + 24] + k_ld));
          }
        } else {
          if constexpr (AMB > 4) {
            pf = __ldg(
                reinterpret_cast<const uint4*>(xrows[ar0_ld + 32] + k_ld));
          }
        }
      }

      if (valid_tile) {
        qa0 = __ldg(cb + 64);
        sa = __ldg(sb + 32);
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qa1.x, sca);
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qa1.y, sca);
      }

      if constexpr (W_HALF == 3) {
        if (has_nxt) {
          if constexpr (AMB > 3) {
            *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off +
                                      24 * AS_STRIDE) = pf;
          }
          if constexpr (AMB > 6) {
            if (ar0_ld < 16) {
              pf = __ldg(
                  reinterpret_cast<const uint4*>(xrows[ar0_ld + 48] + k_ld));
            }
          }
        }
      }

      if (valid_tile) {
        sca = qpn_e8m0_to_half2(sa);
        qa1 = __ldg(cb + 96);
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 32, qa0.x, sca);
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 40, qa0.y, sca);
      }

      if (has_nxt) {
        if constexpr (W_HALF == 3) {
          if constexpr (AMB > 6) {
            if (ar0_ld < 16) {
              *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off +
                                        48 * AS_STRIDE) = pf;
            }
          }
        } else {
          if constexpr (AMB > 4) {
            *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off +
                                      32 * AS_STRIDE) = pf;
          }
        }
        if (valid_tile) {
          qa0 = __ldg(cb + 128);
          sa = __ldg(sb + 64);
        }
      }

      if (valid_tile) {
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 48, qa1.x, sca);
        qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 56, qa1.y, sca);
      }

      if (!has_nxt) break;
      cb += 128;
      sb += 64;
      __syncthreads();
      cur_off = nxt_off;
    }
  };

  if (rows > 56) {
    run_kloop(std::integral_constant<int, 8>{});
  } else if (rows > 48) {
    run_kloop(std::integral_constant<int, 7>{});
  } else if (rows > 40) {
    run_kloop(std::integral_constant<int, 6>{});
  } else if (rows > 32) {
    run_kloop(std::integral_constant<int, 5>{});
  } else if (rows > 24) {
    run_kloop(std::integral_constant<int, 4>{});
  } else if (rows > 16) {
    run_kloop(std::integral_constant<int, 3>{});
  } else if (rows > 8) {
    run_kloop(std::integral_constant<int, 2>{});
  } else {
    run_kloop(std::integral_constant<int, 1>{});
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int tid_ep = static_cast<int>(threadIdx.x);
  const int lane_ep = tid_ep & 31;
  const int wn_ep = tid_ep >> 5;
  const bool is_up_ep = (wn_ep >= W_HALF);
  const int local_wn_ep = is_up_ep ? (wn_ep - W_HALF) : wn_ep;
  const int bx_ep = static_cast<int>(blockIdx.x);
  const bool valid_ep =
      kExactTiles ? true : (bx_ep * W_HALF + local_wn_ep < (I >> 5));
  const int qp_ep = (lane_ep >> 2) & 3;
  const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
  const int col_a = (lane_ep & 2);
  const int c_loc = local_wn_ep * 32 + qp_ep * 8;
  const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
  half* const s_g = &As[0][0][0];
  half* const s_u = s_g + 32 * EP_STRIDE;
  half* const my_s = is_up_ep ? s_u : s_g;
  const int col_base = bx_ep * (W_HALF * 32);

  auto flush_w13_pass = [&](auto mb_base_tag, int half_off) {
    constexpr int MB_BASE = decltype(mb_base_tag)::value;
    const int pass_rows = max(0, min(32, rows_ep - half_off));
    __syncthreads();
    if (valid_ep && pass_rows > 0) {
#pragma unroll
      for (int mbl = 0; mbl < 4; ++mbl) {
        const int mb = MB_BASE + mbl;
        const int r0 = mbl * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < pass_rows) {
          half* dst = my_s + r0 * EP_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
        }
        if (r2 < pass_rows) {
          half* dst = my_s + r2 * EP_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
        }
      }
    }
    __syncthreads();
    if constexpr (W_HALF == 3) {
      const int r_init = (tid_ep * 2731) >> 15;
      const int ac = (tid_ep - r_init * 12) << 3;
      for (int ar = r_init; ar < pass_rows; ar += 16) {
        const uint4 gv =
            *reinterpret_cast<const uint4*>(s_g + ar * EP_STRIDE + ac);
        const uint4 uv =
            *reinterpret_cast<const uint4*>(s_u + ar * EP_STRIDE + ac);
        const float p = s_prob[half_off + ar];
        *reinterpret_cast<uint4*>(
            act_out + static_cast<size_t>(beg_base_ep + half_off + ar) * I +
            col_base + ac) =
            make_uint4(qpn_swiglu_prob_h2(gv.x, uv.x, p, swiglu_limit),
                       qpn_swiglu_prob_h2(gv.y, uv.y, p, swiglu_limit),
                       qpn_swiglu_prob_h2(gv.z, uv.z, p, swiglu_limit),
                       qpn_swiglu_prob_h2(gv.w, uv.w, p, swiglu_limit));
      }
    } else {
      const int n_vecs = pass_rows * 16;
      for (int idx = tid_ep; idx < n_vecs; idx += THREADS) {
        const int ar = idx >> 4;
        const int ac = (idx & 15) << 3;
        if (col_base + ac < I) {
          const uint4 gv =
              *reinterpret_cast<const uint4*>(s_g + ar * EP_STRIDE + ac);
          const uint4 uv =
              *reinterpret_cast<const uint4*>(s_u + ar * EP_STRIDE + ac);
          const float p = s_prob[half_off + ar];
          *reinterpret_cast<uint4*>(
              act_out + static_cast<size_t>(beg_base_ep + half_off + ar) * I +
              col_base + ac) =
              make_uint4(qpn_swiglu_prob_h2(gv.x, uv.x, p, swiglu_limit),
                         qpn_swiglu_prob_h2(gv.y, uv.y, p, swiglu_limit),
                         qpn_swiglu_prob_h2(gv.z, uv.z, p, swiglu_limit),
                         qpn_swiglu_prob_h2(gv.w, uv.w, p, swiglu_limit));
        }
      }
    }
  };

  flush_w13_pass(std::integral_constant<int, 0>{}, 0);
  if (rows_ep > 32) {
    flush_w13_pass(std::integral_constant<int, 4>{}, 32);
  }
}

// Zero-branch Volta HMMA884 grouped MXFP4 W2 GEMM (BM=64, BN=256, BK=64):
//   - WN=8 warps x 32 cols = 256 threads, 2 CTAs/SM (16 warps/SM, <=128 regs,
//     0B spill, 64 KiB L1 cache active); 20 exact CTAs for H=5120.
//   - ExactK64N256=true: compile-time valid_tile=true & zero K%64==32 tail
//     (eliminates tail cubin/registers so paired uint4 LDS.128 compiles at
//     REG<=126, STACK==0 with pre-barrier weight prefetch!).
//   - ExactK64N256=false: general path supporting arbitrary N-slice & K%64==32.
template <bool ExactK64N256 = false>
__global__ __launch_bounds__(256, 2) void moe_qpn_pf_zb_bm64_bn256_w2_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    half* __restrict__ dst_out, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const int32_t* __restrict__ tile_grp,
    const int32_t* __restrict__ tile_base, const int32_t* __restrict__ tile_cnt,
    int N_total, int K, int n_off, int n_slice) {
  constexpr int BM = 64;
  constexpr int WN = 8;
  constexpr int THREADS = 256;
  constexpr int AS_STRIDE = 72;
  constexpr int BUF_HALFS = BM * AS_STRIDE;
  constexpr int CS_W2_STRIDE = 264;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= __ldg(tile_cnt)) return;
  const int grp = __ldg(tile_grp + t_idx);
  const int base = __ldg(tile_base + t_idx);
  const int beg = __ldg(goff + grp);
  const int rows = min(BM, __ldg(goff + grp + 1) - beg - base);
  if (rows <= 0) return;
  const int e = __ldg(gids + grp);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int n_tiles_total = N_total >> 5;
  const int n_tile_off = n_off >> 5;
  const int bx_n = static_cast<int>(blockIdx.x);
  const int tn = n_tile_off + bx_n * WN + wn;
  const bool valid_tile =
      ExactK64N256 ? true
                   : (tn < min(n_tiles_total, (n_off + n_slice) >> 5));
  const int safe_tn = valid_tile ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* s_r[BM];
  __shared__ int32_t s_meta[3];

  static_assert(sizeof(As) >= static_cast<size_t>(32) * CS_W2_STRIDE *
                                  sizeof(half),
                "As SMEM too small for W2 epilogue staging");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    s_r[tid] = src_act + static_cast<size_t>(beg + base + min(tid, rows - 1)) * K;
  }

  const int n_ksteps = ExactK64N256 ? 1 : (K >> 6);
  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(n_tiles_total) +
      static_cast<size_t>(safe_tn);
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales + w_row * static_cast<size_t>(K >> 5) * 32u + lane;

  // Pre-issue initial W2 weight/scale loads BEFORE barriers so the cold ks=0
  // HBM2 weight fetch overlaps with s_r setup + As[0] activation load!
  uint2 qa0_init =
      (ExactK64N256 || (n_ksteps > 0 && valid_tile)) ? __ldg(cb)
                                                     : make_uint2(0u, 0u);
  uint2 qa1_init =
      ExactK64N256 ? __ldg(cb + 32) : make_uint2(0u, 0u);
  uint8_t sa_init =
      (ExactK64N256 || (n_ksteps > 0 && valid_tile)) ? __ldg(sb) : 0u;
  __syncthreads();

  const int ac_ld = (tid & 7) << 3;
  const int ar0_ld = tid >> 3;
  const int as_wr0_off = ar0_ld * AS_STRIDE + ac_ld;
  if (ExactK64N256 || n_ksteps > 0) {
    *reinterpret_cast<uint4*>(&As[0][ar0_ld][ac_ld]) =
        __ldg(reinterpret_cast<const uint4*>(s_r[ar0_ld] + ac_ld));
    if (rows > 32) {
      *reinterpret_cast<uint4*>(&As[0][ar0_ld + 32][ac_ld]) =
          __ldg(reinterpret_cast<const uint4*>(s_r[ar0_ld + 32] + ac_ld));
    }
  }
  const int r_off = ((lane & 3) + ((lane & 16) ? 4 : 0)) * AS_STRIDE;

  if constexpr (ExactK64N256) {
    if (rows <= 32) {
      uint2 qa0 = qa0_init;
      uint2 qa1 = qa1_init;
      uint2 qa2 = __ldg(cb + 64);
      uint2 qa3 = __ldg(cb + 96);
      uint8_t sa0 = sa_init;
      uint8_t sa1 = __ldg(sb + 32);
      __syncthreads();

      float c0[4][8];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
      }

      auto run_deep = [&](auto mb_tag) {
        constexpr int AMB = decltype(mb_tag)::value;
        half* const as_flat = &As[0][0][0];
        uint2 qb0, qb1, qb2, qb3;
        uint8_t sb0, sb1;
        int cur_off = 0;
#pragma unroll 1
        for (int k_ld = 64 + ac_ld;;) {
          {
            const bool has_nxt = (k_ld < K);
            const int nxt_off = BUF_HALFS - cur_off;
            uint4 pf;
            if (has_nxt) {
              pf = __ldg(reinterpret_cast<const uint4*>(s_r[ar0_ld] + k_ld));
              qb0 = __ldg(cb + 128);
              qb1 = __ldg(cb + 160);
              qb2 = __ldg(cb + 192);
              qb3 = __ldg(cb + 224);
              sb0 = __ldg(sb + 64);
              sb1 = __ldg(sb + 96);
            }
            const half* const as0 = as_flat + cur_off + r_off;
            half2 sca = qpn_e8m0_to_half2(sa0);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qa0.x, sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qa0.y,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qa1.x,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qa1.y,
                                                         sca);
            sca = qpn_e8m0_to_half2(sa1);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 32, qa2.x,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 40, qa2.y,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 48, qa3.x,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 56, qa3.y,
                                                         sca);
            if (!has_nxt) break;
            *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
            cb += 128;
            sb += 64;
            k_ld += 64;
            __syncthreads();
            cur_off = nxt_off;
          }
          {
            const bool has_nxt = (k_ld < K);
            const int nxt_off = BUF_HALFS - cur_off;
            uint4 pf;
            if (has_nxt) {
              pf = __ldg(reinterpret_cast<const uint4*>(s_r[ar0_ld] + k_ld));
              qa0 = __ldg(cb + 128);
              qa1 = __ldg(cb + 160);
              qa2 = __ldg(cb + 192);
              qa3 = __ldg(cb + 224);
              sa0 = __ldg(sb + 64);
              sa1 = __ldg(sb + 96);
            }
            const half* const as0 = as_flat + cur_off + r_off;
            half2 sca = qpn_e8m0_to_half2(sb0);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qb0.x, sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qb0.y,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qb1.x,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qb1.y,
                                                         sca);
            sca = qpn_e8m0_to_half2(sb1);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 32, qb2.x,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 40, qb2.y,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 48, qb3.x,
                                                         sca);
            qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 56, qb3.y,
                                                         sca);
            if (!has_nxt) break;
            *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
            cb += 128;
            sb += 64;
            k_ld += 64;
            __syncthreads();
            cur_off = nxt_off;
          }
        }
      };

      if (rows > 24) {
        run_deep(std::integral_constant<int, 4>{});
      } else if (rows > 16) {
        run_deep(std::integral_constant<int, 3>{});
      } else if (rows > 8) {
        run_deep(std::integral_constant<int, 2>{});
      } else {
        run_deep(std::integral_constant<int, 1>{});
      }

      const int beg_base_ep = s_meta[0];
      const int rows_ep = s_meta[1];
      const int e_ep = s_meta[2];
      const int tid_ep = static_cast<int>(threadIdx.x);
      const int lane_ep = tid_ep & 31;
      const int wn_ep = tid_ep >> 5;
      const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
      const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
      const int col_a = (lane_ep & 2);
      const int c_loc = wn_ep * 32 + ((lane_ep >> 2) & 3) * 8;
      const int slice_col_base = static_cast<int>(blockIdx.x) * 256;
      half* const cs = &As[0][0][0];
      __syncthreads();
#pragma unroll
      for (int mbl = 0; mbl < 4; ++mbl) {
        const int r0 = mbl * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < rows_ep) {
          half* dst = cs + r0 * CS_W2_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mbl][0] * ep_sc, c0[mbl][1] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mbl][4] * ep_sc, c0[mbl][5] * ep_sc);
        }
        if (r2 < rows_ep) {
          half* dst = cs + r2 * CS_W2_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mbl][2] * ep_sc, c0[mbl][3] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mbl][6] * ep_sc, c0[mbl][7] * ep_sc);
        }
      }
      __syncthreads();
      const int n_vecs = rows_ep * 32;
      for (int idx = tid_ep; idx < n_vecs; idx += THREADS) {
        const int ar = idx >> 5;
        const int ac = (idx & 31) << 3;
        qpn_st_global_cs_u4(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * n_slice +
                slice_col_base + ac,
            *reinterpret_cast<const uint4*>(cs + ar * CS_W2_STRIDE + ac));
      }
      return;
    }
  }
  __syncthreads();

  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  auto run_sub_fallback = [&](const half* as_p, uint32_t qword, half2 sca,
                              auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half2 b0, b1, b2, b3;
    qpn_dequant8_tm(qword, sca, b0, b1, b2, b3);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
    const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&b3);
    if constexpr (AMB == 1) {
      const uint4 av = *reinterpret_cast<const uint4*>(as_p);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[0], av.x, av.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4_PIPE(c0[0], av.z, av.w, u2, u3);
    } else {
#pragma unroll
      for (int mb = 0; mb < AMB; ++mb) {
        const uint2 lo =
            *reinterpret_cast<const uint2*>(as_p + mb * 8 * AS_STRIDE);
        ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb], lo.x, lo.y, u0, u1);
      }
#pragma unroll
      for (int mb = 0; mb < AMB; ++mb) {
        const uint2 hi =
            *reinterpret_cast<const uint2*>(as_p + mb * 8 * AS_STRIDE + 4);
        ONECAT_QPN_MMA_8N8K4_PIPE(c0[mb], hi.x, hi.y, u2, u3);
      }
    }
  };

  auto run_kloop = [&](auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half* const as_flat = &As[0][0][0];
    int cur_off = 0;
    uint2 qa0 = qa0_init;
    uint2 qa1 = ExactK64N256 ? qa1_init : make_uint2(0u, 0u);
    uint8_t sa = sa_init;
#pragma unroll 1
    for (int k_ld = 64 + ac_ld;; k_ld += 64) {
      if constexpr (!ExactK64N256) {
        if (k_ld - 64 >= K - (K & 32)) break;
      }
      const bool has_nxt = ExactK64N256 ? (k_ld < K) : (k_ld < (K & ~63));
      const int nxt_off = BUF_HALFS - cur_off;

      uint4 pf;
      if (has_nxt) {
        pf = __ldg(reinterpret_cast<const uint4*>(s_r[ar0_ld] + k_ld));
      }

      const half* const as0 = as_flat + cur_off + r_off;
      half2 sca{};
      if (valid_tile) {
        sca = qpn_e8m0_to_half2(sa);
        sa = __ldg(sb + 32);
        if constexpr (!ExactK64N256) {
          qa1 = __ldg(cb + 32);
        }
        if constexpr (ExactK64N256) {
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0, qa0.x, sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 8, qa0.y, sca);
        } else {
          run_sub_fallback(as0, qa0.x, sca, mb_tag);
          run_sub_fallback(as0 + 8, qa0.y, sca, mb_tag);
        }
        qa0 = __ldg(cb + 64);
      }

      if (valid_tile) {
        if constexpr (ExactK64N256) {
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 16, qa1.x,
                                                       sca);
        } else {
          run_sub_fallback(as0 + 16, qa1.x, sca, mb_tag);
        }
      }
      if (has_nxt) {
        *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off) = pf;
        if constexpr (AMB > 4) {
          pf = __ldg(reinterpret_cast<const uint4*>(s_r[ar0_ld + 32] + k_ld));
        }
      }
      if (valid_tile) {
        if constexpr (ExactK64N256) {
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 24, qa1.y,
                                                       sca);
        } else {
          run_sub_fallback(as0 + 24, qa1.y, sca, mb_tag);
        }
        qa1 = __ldg(cb + 96);
        sca = qpn_e8m0_to_half2(sa);
        if (has_nxt) {
          sa = __ldg(sb + 64);
        }
        if constexpr (ExactK64N256) {
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 32, qa0.x,
                                                       sca);
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 40, qa0.y,
                                                       sca);
        } else {
          run_sub_fallback(as0 + 32, qa0.x, sca, mb_tag);
          run_sub_fallback(as0 + 40, qa0.y, sca, mb_tag);
        }
        if (has_nxt) {
          qa0 = __ldg(cb + 128);
        }
      }

      if (valid_tile) {
        if constexpr (ExactK64N256) {
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 48, qa1.x,
                                                       sca);
        } else {
          run_sub_fallback(as0 + 48, qa1.x, sca, mb_tag);
        }
      }
      if (has_nxt) {
        if constexpr (AMB > 4) {
          *reinterpret_cast<uint4*>(as_flat + nxt_off + as_wr0_off +
                                    32 * AS_STRIDE) = pf;
        }
      }
      if (valid_tile) {
        if constexpr (ExactK64N256) {
          qpn_pf_dequant_mma_k8_paired<AMB, AS_STRIDE>(c0, as0 + 56, qa1.y,
                                                       sca);
        } else {
          run_sub_fallback(as0 + 56, qa1.y, sca, mb_tag);
        }
      }

      cb += 128;
      sb += 64;
      if (!has_nxt) break;
      if constexpr (ExactK64N256) {
        qa1 = __ldg(cb + 32);
      }
      __syncthreads();
      cur_off = nxt_off;
    }
    if constexpr (!ExactK64N256) {
      if ((K & 32) != 0) {
        const int nxt_off = BUF_HALFS - cur_off;
        const int ac = (tid & 3) << 3;
        const int ar0 = tid >> 2;
        const int nk = n_ksteps << 6;
        *reinterpret_cast<uint4*>(as_flat + nxt_off + ar0 * AS_STRIDE + ac) =
            __ldg(reinterpret_cast<const uint4*>(s_r[ar0] + nk + ac));
        __syncthreads();
        if (valid_tile) {
          const uint2 qt0 = __ldg(cb);
          const uint8_t st0 = __ldg(sb);
          const uint2 qt1 = __ldg(cb + 32);
          const half2 sca = qpn_e8m0_to_half2(st0);
          const half* const as0 = as_flat + nxt_off + r_off;
          run_sub_fallback(as0, qt0.x, sca, mb_tag);
          run_sub_fallback(as0 + 8, qt0.y, sca, mb_tag);
          run_sub_fallback(as0 + 16, qt1.x, sca, mb_tag);
          run_sub_fallback(as0 + 24, qt1.y, sca, mb_tag);
        }
      }
    }
  };

  if (rows > 56) {
    run_kloop(std::integral_constant<int, 8>{});
  } else if (rows > 48) {
    run_kloop(std::integral_constant<int, 7>{});
  } else if (rows > 40) {
    run_kloop(std::integral_constant<int, 6>{});
  } else if (rows > 32) {
    run_kloop(std::integral_constant<int, 5>{});
  } else if constexpr (!ExactK64N256) {
    if (rows > 24) {
      run_kloop(std::integral_constant<int, 4>{});
    } else if (rows > 16) {
      run_kloop(std::integral_constant<int, 3>{});
    } else if (rows > 8) {
      run_kloop(std::integral_constant<int, 2>{});
    } else {
      run_kloop(std::integral_constant<int, 1>{});
    }
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int tid_ep = static_cast<int>(threadIdx.x);
  const int lane_ep = tid_ep & 31;
  const int wn_ep = tid_ep >> 5;
  const int bx_n_ep = static_cast<int>(blockIdx.x);
  const bool valid_ep =
      ExactK64N256 ? true
                   : (((n_off >> 5) + bx_n_ep * WN + wn_ep) <
                      min(N_total >> 5, (n_off + n_slice) >> 5));
  const int qp_ep = (lane_ep >> 2) & 3;
  const float ep_sc = __ldg(gscales + e_ep) * 16384.0f;
  const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
  const int col_a = (lane_ep & 2);
  const int c_loc = wn_ep * 32 + qp_ep * 8;
  const int slice_col_base = bx_n_ep * 256;
  const int valid_slice_cols =
      ExactK64N256 ? n_slice : min(n_slice, N_total - n_off);
  half* const cs = &As[0][0][0];

  auto flush_w2_pass = [&](auto mb_base_tag, int half_off) {
    constexpr int MB_BASE = decltype(mb_base_tag)::value;
    const int pass_rows = max(0, min(32, rows_ep - half_off));
    __syncthreads();
    if (valid_ep && pass_rows > 0) {
#pragma unroll
      for (int mbl = 0; mbl < 4; ++mbl) {
        const int mb = MB_BASE + mbl;
        const int r0 = mbl * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < pass_rows) {
          half* dst = cs + r0 * CS_W2_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
        }
        if (r2 < pass_rows) {
          half* dst = cs + r2 * CS_W2_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
        }
      }
    }
    __syncthreads();
    const int n_vecs = pass_rows * 32;
    for (int idx = tid_ep; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 5;
      const int ac = (idx & 31) << 3;
      if (ExactK64N256 || (slice_col_base + ac < valid_slice_cols)) {
        qpn_st_global_cs_u4(
            dst_out +
                static_cast<size_t>(beg_base_ep + half_off + ar) * n_slice +
                slice_col_base + ac,
            *reinterpret_cast<const uint4*>(cs + ar * CS_W2_STRIDE + ac));
      }
    }
  };

  flush_w2_pass(std::integral_constant<int, 0>{}, 0);
  if (rows_ep > 32) {
    flush_w2_pass(std::integral_constant<int, 4>{}, 32);
  }
}

}  // namespace onecat::sm70::moe_detail

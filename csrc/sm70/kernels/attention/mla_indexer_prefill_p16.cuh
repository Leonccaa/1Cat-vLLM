// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — SM70 High-Throughput Q-Resident Double-Buffered-K Prefill
// H=32 P16 MLA INT8 Indexer Scorer (512t, 96 KiB dynamic SMEM, 0B spill,
// bit-exact with mla_indexer_v4_p16.cuh).
// Included inside anonymous namespace of `mla_indexer_v4.cu` after `mla_indexer_v4_p16.cuh`.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#pragma once

#define IDX_PF16_MMA(C, A0, A1, B0, B1)                             \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ void idx_pf16_stcs_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint2 idx_pf16_dq4_slow(uint32_t v, float scale) {
  const half2 h01 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>(v & 0xFFu)) * scale,
      static_cast<float>(static_cast<int8_t>((v >> 8) & 0xFFu)) * scale);
  const half2 h23 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>((v >> 16) & 0xFFu)) * scale,
      static_cast<float>(static_cast<int8_t>((v >> 24) & 0xFFu)) * scale);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23));
}

// Branchless single-16B INT8 -> 2x uint4 FP16 PRMT dequantizer + 0-BC SMEM store.
// Uses a 3-SELP exponent-shift trick for tiny scales (0 < |scale| < 1e-4) so
// both normal and subnormal scales stay exact with ZERO divergent fallback code
// and minimal register pressure (0B spill even while 64 HMMA accumulators live).
__device__ __forceinline__ void idx_pf16_dq_store_half(
    int tid, uint4* __restrict__ s_ks, uint4 raw16, float scale) {
  const float asc = fabsf(scale);
  const bool tiny = (asc > 0.0f && asc < 1e-4f);
  const uint32_t exp_w = tiny ? 0x3C003C00u : 0x64006400u;
  const half2 bias = __half2half2(__ushort_as_half(tiny ? 0xBC80u : 0xE480u));
  const half2 sc2 = __float2half2_rn(tiny ? (scale * 1024.0f) : scale);
  auto dq8 = [&](uint32_t rx, uint32_t ry) -> uint4 {
    const uint32_t u0 = rx ^ 0x80808080u;
    const uint32_t u1 = ry ^ 0x80808080u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp_w));
    const half2 h0 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
    const half2 h1 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
    const half2 h2 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
    const half2 h3 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
  };
  const int j_ld = tid >> 2;
  const int bc = (tid & 3) << 1;
  const int swz = (j_ld & 3) | ((j_ld & 8) >> 1);
  s_ks[(j_ld << 3) | (bc ^ swz)] = dq8(raw16.x, raw16.y);
  s_ks[(j_ld << 3) | ((bc | 1) ^ swz)] = dq8(raw16.z, raw16.w);
}

// One 64-dim half-step of 4x2 Volta HMMA (512 SASS HMMA STEPs/warp).
__device__ __forceinline__ void idx_pf16_hmma_half64(
    const uint4* __restrict__ q_p, const uint4* __restrict__ ks_p, int b_swz,
    int r, int q_k_off, float c00[8], float c01[8], float c10[8], float c11[8],
    float c20[8], float c21[8], float c30[8], float c31[8]) {
#pragma unroll 2
  for (int k8 = 0; k8 < 8; ++k8) {
    const int k_swz = k8 ^ b_swz;
    const int qk = (k8 + q_k_off) ^ r;
    const uint4 b0 = ks_p[k_swz];
    const uint4 b1 = ks_p[64 * 8 + k_swz];
    {
      const uint4 a0 = q_p[qk];
      const uint4 a1 = q_p[8 * 16 + qk];
      IDX_PF16_MMA(c00, a0.x, a0.y, b0.x, b0.y);
      IDX_PF16_MMA(c01, a0.x, a0.y, b1.x, b1.y);
      IDX_PF16_MMA(c10, a1.x, a1.y, b0.x, b0.y);
      IDX_PF16_MMA(c11, a1.x, a1.y, b1.x, b1.y);
      IDX_PF16_MMA(c00, a0.z, a0.w, b0.z, b0.w);
      IDX_PF16_MMA(c01, a0.z, a0.w, b1.z, b1.w);
      IDX_PF16_MMA(c10, a1.z, a1.w, b0.z, b0.w);
      IDX_PF16_MMA(c11, a1.z, a1.w, b1.z, b1.w);
    }
    {
      const uint4 a2 = q_p[16 * 16 + qk];
      const uint4 a3 = q_p[24 * 16 + qk];
      IDX_PF16_MMA(c20, a2.x, a2.y, b0.x, b0.y);
      IDX_PF16_MMA(c21, a2.x, a2.y, b1.x, b1.y);
      IDX_PF16_MMA(c30, a3.x, a3.y, b0.x, b0.y);
      IDX_PF16_MMA(c31, a3.x, a3.y, b1.x, b1.y);
      IDX_PF16_MMA(c20, a2.z, a2.w, b0.z, b0.w);
      IDX_PF16_MMA(c21, a2.z, a2.w, b1.z, b1.w);
      IDX_PF16_MMA(c30, a3.z, a3.w, b0.z, b0.w);
      IDX_PF16_MMA(c31, a3.z, a3.w, b1.z, b1.w);
    }
  }
}

// Fused bit-exact 32-head ReLU-weighted reduction across BOTH 64-key halves.
__device__ __forceinline__ void idx_pf16_reduce_both_bitexact(
    const float4* __restrict__ wp4, bool w_odd, const float c00[8],
    const float c01[8], const float c10[8], const float c11[8],
    const float c20[8], const float c21[8], const float c30[8],
    const float c31[8], float& a0, float& a1, float& a4, float& a5, float& b0,
    float& b1, float& b4, float& b5) {
  auto do_hg = [&](int wi, const float hl[8], const float hr[8], float& ol0,
                   float& ol1, float& ol4, float& ol5, float& or0, float& or1,
                   float& or4, float& or5) {
    const float4 g = __ldg(wp4 + wi);
    const float w0 = w_odd ? g.y : g.x;
    const float w2 = w_odd ? g.w : g.z;
    ol0 = fmaxf(hl[0], 0.0f) * w0 + fmaxf(hl[2], 0.0f) * w2;
    ol1 = fmaxf(hl[1], 0.0f) * w0 + fmaxf(hl[3], 0.0f) * w2;
    ol4 = fmaxf(hl[4], 0.0f) * w0 + fmaxf(hl[6], 0.0f) * w2;
    ol5 = fmaxf(hl[5], 0.0f) * w0 + fmaxf(hl[7], 0.0f) * w2;
    or0 = fmaxf(hr[0], 0.0f) * w0 + fmaxf(hr[2], 0.0f) * w2;
    or1 = fmaxf(hr[1], 0.0f) * w0 + fmaxf(hr[3], 0.0f) * w2;
    or4 = fmaxf(hr[4], 0.0f) * w0 + fmaxf(hr[6], 0.0f) * w2;
    or5 = fmaxf(hr[5], 0.0f) * w0 + fmaxf(hr[7], 0.0f) * w2;
    ol0 += __shfl_xor_sync(0xFFFFFFFFu, ol0, 1);
    ol1 += __shfl_xor_sync(0xFFFFFFFFu, ol1, 1);
    ol4 += __shfl_xor_sync(0xFFFFFFFFu, ol4, 1);
    ol5 += __shfl_xor_sync(0xFFFFFFFFu, ol5, 1);
    or0 += __shfl_xor_sync(0xFFFFFFFFu, or0, 1);
    or1 += __shfl_xor_sync(0xFFFFFFFFu, or1, 1);
    or4 += __shfl_xor_sync(0xFFFFFFFFu, or4, 1);
    or5 += __shfl_xor_sync(0xFFFFFFFFu, or5, 1);
    ol0 += __shfl_xor_sync(0xFFFFFFFFu, ol0, 16);
    ol1 += __shfl_xor_sync(0xFFFFFFFFu, ol1, 16);
    ol4 += __shfl_xor_sync(0xFFFFFFFFu, ol4, 16);
    ol5 += __shfl_xor_sync(0xFFFFFFFFu, ol5, 16);
    or0 += __shfl_xor_sync(0xFFFFFFFFu, or0, 16);
    or1 += __shfl_xor_sync(0xFFFFFFFFu, or1, 16);
    or4 += __shfl_xor_sync(0xFFFFFFFFu, or4, 16);
    or5 += __shfl_xor_sync(0xFFFFFFFFu, or5, 16);
  };
  float p0, p1, p4, p5, q0, q1, q4, q5, u0, u1, u4, u5, v0, v1, v4, v5;
  do_hg(0, c00, c01, a0, a1, a4, a5, b0, b1, b4, b5);
  do_hg(2, c10, c11, p0, p1, p4, p5, q0, q1, q4, q5);
  do_hg(4, c20, c21, u0, u1, u4, u5, v0, v1, v4, v5);
  p0 += u0; p1 += u1; p4 += u4; p5 += u5;
  q0 += v0; q1 += v1; q4 += v4; q5 += v5;
  do_hg(6, c30, c31, u0, u1, u4, u5, v0, v1, v4, v5);
  a0 += p0 + u0; a1 += p1 + u1; a4 += p4 + u4; a5 += p5 + u5;
  b0 += q0 + v0; b1 += q1 + v1; b4 += q4 + v4; b5 += q5 + v5;
}

// ============================================================================
// Kernel A: Ultra-Lean Single-Sequence Contiguous Prefill Scorer (0B spill!)
//   (num_seqs == 1, ratio == 1, 16B-aligned out_scores, score_stride % 8 == 0)
//   - 96 KiB SMEM = s_q[8t x 32H x 128D] (64 KiB) + s_ks[2][128K x 64D] (32 KiB)
//   - Double-buffered 64D K: ONLY 1 uint4 + 1 scale per thread per half!
//   - ZERO pre-STS barrier, ZERO CALL.REL, fused W loads, STG.CS output,
//     causal upper-triangle early exit, 0B stack/spill, <= 128 regs, bit-exact!
// ============================================================================
__global__ __launch_bounds__(512, 1) void idx_p16_prefill_h32_seq1_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    __half* __restrict__ out_scores,
    int32_t num_rows, int32_t score_stride, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  constexpr int kH = 32, kD = 128, kKTile = 128;
  extern __shared__ uint4 s_raw[];
  uint4* s_q_u4 = s_raw;         // 65,536 B (4096 uint4)
  uint4* s_ks0 = s_raw + 4096;   // 16,384 B (1024 uint4: 128 keys x 64 D)
  uint4* s_ks1 = s_raw + 5120;   // 16,384 B (1024 uint4: 128 keys x 64 D)

  if ((static_cast<int32_t>(blockIdx.x) << 3) >= num_rows) return;
  const int32_t ocnt = __ldg(owned_counts);
  const int32_t tot_loc = min(ocnt << 4, score_stride);
  const int32_t n_tot_tiles = (tot_loc > 0) ? ((tot_loc + 127) >> 7) : 0;
  const int32_t tile_beg =
      (static_cast<int32_t>(blockIdx.y) * n_tot_tiles) /
      static_cast<int32_t>(gridDim.y);
  const int32_t tile_end =
      ((static_cast<int32_t>(blockIdx.y) + 1) * n_tot_tiles) /
      static_cast<int32_t>(gridDim.y);
  if (tile_beg >= tile_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wt = tid >> 6;

  // Binary-search exact active causal end (`act_end`) and guaranteed-full-vis
  // end (`full_end`) ONCE in the prologue so `max_vis`, `my_vis`, and `cur_lb8`
  // are completely dead before the HMMA loop (0B spill + zero hot-loop branches!).
  int32_t act_end = tile_beg;
  int32_t full_end = tile_beg;
  {
    const int32_t t_beg = static_cast<int32_t>(blockIdx.x) << 3;
    const int32_t run_len = min(8, num_rows - t_beg);
    int32_t lv_max = 0;
    int32_t lv_min = 0x7FFFFFFF;
    if (lane < run_len) {
      const int32_t s = __ldg(token_to_seq + t_beg + lane);
      const int32_t p = __ldg(positions + t_beg + lane);
      const int32_t v = (s >= 0 && p >= 0) ? (p + 1) : 0;
      lv_max = v;
      lv_min = v;
    }
    lv_max = max(lv_max, __shfl_xor_sync(0xFFFFFFFFu, lv_max, 1));
    lv_max = max(lv_max, __shfl_xor_sync(0xFFFFFFFFu, lv_max, 2));
    lv_max = max(lv_max, __shfl_xor_sync(0xFFFFFFFFu, lv_max, 4));
    const int32_t max_vis = __shfl_sync(0xFFFFFFFFu, lv_max, 0);
    lv_min = min(lv_min, __shfl_xor_sync(0xFFFFFFFFu, lv_min, 1));
    lv_min = min(lv_min, __shfl_xor_sync(0xFFFFFFFFu, lv_min, 2));
    lv_min = min(lv_min, __shfl_xor_sync(0xFFFFFFFFu, lv_min, 4));
    const int32_t min_vis = __shfl_sync(0xFFFFFFFFu, lv_min, 0);

    int32_t lo = tile_beg, hi = tile_end;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      const int32_t fb = mid << 3;
      const int32_t lb0 = (fb < ocnt) ? __ldg(owned_lb + fb) : -1;
      if (lb0 >= 0 && (lb0 << 4) < max_vis) lo = mid + 1;
      else hi = mid;
    }
    act_end = lo;

    int32_t flo = tile_beg, fhi = act_end;
    while (flo < fhi) {
      const int32_t mid = (flo + fhi) >> 1;
      const int32_t b7 = (mid << 3) + 7;
      const int32_t lb7 = (b7 < ocnt) ? __ldg(owned_lb + b7) : -1;
      if (((mid + 1) << 7) <= tot_loc && lb7 >= 0 &&
          ((lb7 << 4) + 15) < min_vis) {
        flo = mid + 1;
      } else {
        fhi = mid;
      }
    }
    full_end = flo;
  }

  auto fill_neg_inf_tail = [&](int32_t t0, int32_t t1) {
    const int32_t t_beg = static_cast<int32_t>(blockIdx.x) << 3;
    const int32_t run_len = min(8, num_rows - t_beg);
    const uint4 neg_inf_u4 =
        make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
    const int r_slot = tid >> 4;
    const int c_u4 = tid & 15;
    if (r_slot < run_len) {
      __half* rp =
          out_scores + static_cast<int64_t>(t_beg + r_slot) * score_stride;
      for (int32_t rt = t0; rt < t1; ++rt) {
        const int32_t c0 = (rt << 7) + (c_u4 << 3);
        if (c0 + 8 <= score_stride) {
          idx_pf16_stcs_u4(reinterpret_cast<uint4*>(rp + c0), neg_inf_u4);
        }
      }
    }
  };

  // Fill any causal tail tiles BEFORE the HMMA loop so `tile_end` dies before
  // the loop starts (frees live registers -> 0B stack/spill!).
  if (act_end < tile_end) {
    fill_neg_inf_tail(act_end, tile_end);
  }
  if (act_end <= tile_beg) return;

  // Load Q[8][32][128] ONCE into s_q_u4 (64 KiB) with 0-BC swizzle.
  {
    const int32_t t_beg = static_cast<int32_t>(blockIdx.x) << 3;
    const int32_t last_tok = min(num_rows, t_beg + 8) - 1;
    const int ql_h = tid >> 4;
    const int ql_k8 = tid & 15;
    const int ql_swz = ql_k8 ^ (ql_h & 7);
    const __half* q_ld =
        q_idx_fp16 + static_cast<int64_t>(ql_h) * kD + (ql_k8 << 3);
#pragma unroll 1
    for (int t_i = 0; t_i < 8; ++t_i) {
      const int32_t tok = min(t_beg + t_i, last_tok);
      s_q_u4[(t_i * 32 + ql_h) * 16 + ql_swz] = __ldg(
          reinterpret_cast<const uint4*>(
              q_ld + static_cast<int64_t>(tok) * (kH * kD)));
    }
  }

  auto resolve_tile_pb = [&](int32_t tile) -> int32_t {
    const int32_t ocnt_l = __ldg(owned_counts);
    const int32_t blk0 = tile << 3;
    const int32_t lb = (lane < 8 && (blk0 + lane) < ocnt_l)
                           ? __ldg(owned_lb + blk0 + lane)
                           : -1;
    return (lane < 8 && lb >= 0)
               ? idx_dcp_filter_block(__ldg(block_table + lb), dcp_mask,
                                      dcp_shift, dcp_rank, virtual_dummy_block,
                                      phys_dummy_block)
               : -1;
  };
  auto load_half = [&](int32_t tile, int32_t pb8, int hk, uint4& r0,
                       float& sc) {
    const int j_ld = tid >> 2;
    const int32_t tot_l = min(__ldg(owned_counts) << 4, score_stride);
    const int32_t nv = max(0, min(kKTile, tot_l - (tile << 7)));
    const int32_t pb = __shfl_sync(0xFFFFFFFFu, pb8, j_ld >> 4);
    if (j_ld < nv && pb >= 0) {
      const int64_t ri = (static_cast<int64_t>(pb) << 4) | (j_ld & 15);
      r0 = __ldg(reinterpret_cast<const uint4*>(
          k_idx_cache_i8 + (ri << 7) + (hk << 6) + ((tid & 3) << 4)));
      sc = __ldg(k_idx_scales_fp32 + (ri << 1) + hk);
    } else {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      sc = 0.0f;
    }
  };

  int32_t cur_pb8 = resolve_tile_pb(tile_beg);
  {
    uint4 r0;
    float sc;
    load_half(tile_beg, cur_pb8, 0, r0, sc);
    idx_pf16_dq_store_half(tid, s_ks0, r0, sc);
  }
  __syncthreads();

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = ((tid >> 5) & 1) * 32 + ((lane >> 2) & 3) * 8 + r;
  const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
  const uint4* ks_p0 = s_ks0 + b_row * 8;
  const uint4* q_p = s_q_u4 + (wt * 32 + r) * 16;

  for (int32_t tile = tile_beg; tile < act_end; ++tile) {
    uint4 rk;
    float sk;
    load_half(tile, cur_pb8, 1, rk, sk);

    float c00[8] = {}, c01[8] = {};
    float c10[8] = {}, c11[8] = {};
    float c20[8] = {}, c21[8] = {};
    float c30[8] = {}, c31[8] = {};
    idx_pf16_hmma_half64(q_p, ks_p0, b_swz, r, 0, c00, c01, c10, c11, c20, c21,
                         c30, c31);

    idx_pf16_dq_store_half(tid, s_ks1, rk, sk);
    const bool has_next = (tile + 1 < act_end);
    cur_pb8 = has_next ? resolve_tile_pb(tile + 1) : -1;
    __syncthreads();

    load_half(has_next ? (tile + 1) : tile, cur_pb8, 0, rk, sk);
    idx_pf16_hmma_half64(q_p, ks_p0 + 1024, b_swz, r, 8, c00, c01, c10, c11,
                         c20, c21, c30, c31);
    if (has_next) {
      idx_pf16_dq_store_half(tid, s_ks0, rk, sk);
    }

    {
      const int32_t t_beg = static_cast<int32_t>(blockIdx.x) << 3;
      const int32_t run_len = min(8, num_rows - t_beg);
      const int32_t my_tok = min(t_beg + wt, t_beg + run_len - 1);
      const int32_t col0 = tile << 7;
      const float4* wp4 = reinterpret_cast<const float4*>(
          q_weights_fp32 + static_cast<int64_t>(my_tok) * kH +
          ((lane & 16) ? 4 : 0));
      float a0, a1, a4, a5, b0, b1, b4, b5;
      idx_pf16_reduce_both_bitexact(wp4, (lane & 1) != 0, c00, c01, c10, c11,
                                    c20, c21, c30, c31, a0, a1, a4, a5, b0, b1,
                                    b4, b5);
      __half* out_row =
          out_scores + static_cast<int64_t>(my_tok) * score_stride;
      const int j_base0 = ((tid >> 5) & 1) * 32 + ((lane >> 2) & 3) * 8;
      const bool tok_ok = (wt < run_len);
      const bool full_vis = (tile < full_end);
      auto store_half = [&](int k_off, float s0, float s1, float s4, float s5) {
        const int j_base = k_off + j_base0;
        half2 p01 = __floats2half2_rn(s0, s1);
        half2 p45 = __floats2half2_rn(s4, s5);
        if (__builtin_expect(!full_vis, 0)) {
          const __half neg_inf = idx_neg_inf_half();
          const int32_t ocnt_l = __ldg(owned_counts);
          const int32_t tot_l = min(ocnt_l << 4, score_stride);
          const int32_t cur_nv = max(0, min(kKTile, tot_l - col0));
          const int32_t s_tok = __ldg(token_to_seq + my_tok);
          const int32_t p_tok = __ldg(positions + my_tok);
          const int32_t my_vis = (s_tok >= 0 && p_tok >= 0) ? (p_tok + 1) : 0;
          const int32_t blk_j = (tile << 3) + (j_base >> 4);
          const int32_t lb_j = (blk_j < ocnt_l) ? __ldg(owned_lb + blk_j) : -1;
          const int32_t gcol_b =
              (lb_j >= 0) ? ((lb_j << 4) | (j_base & 15)) : -1;
          const int32_t n_ok =
              (gcol_b >= 0)
                  ? max(0, min(min(8, cur_nv - j_base), my_vis - gcol_b))
                  : 0;
          const int col_a = lane & 2;
          p01 = __halves2half2((col_a + 0 < n_ok) ? __low2half(p01) : neg_inf,
                               (col_a + 1 < n_ok) ? __high2half(p01) : neg_inf);
          p45 = __halves2half2((col_a + 4 < n_ok) ? __low2half(p45) : neg_inf,
                               (col_a + 5 < n_ok) ? __high2half(p45) : neg_inf);
        }
        const uint32_t u01 = *reinterpret_cast<const uint32_t*>(&p01);
        const uint32_t u45 = *reinterpret_cast<const uint32_t*>(&p45);
        const uint32_t u23 = __shfl_xor_sync(0xFFFFFFFFu, u01, 2);
        const uint32_t u67 = __shfl_xor_sync(0xFFFFFFFFu, u45, 2);
        if (tok_ok && (lane & 19) == 0 && (col0 + j_base + 8 <= score_stride)) {
          idx_pf16_stcs_u4(
              reinterpret_cast<uint4*>(out_row + col0 + j_base),
              make_uint4(u01, u23, u45, u67));
        }
      };
      store_half(0, a0, a1, a4, a5);
      store_half(64, b0, b1, b4, b5);
    }

    if (has_next) {
      __syncthreads();
    }
  }
}

// ============================================================================
// Kernel B: General Multi-Seq / Ratio-2 / Unaligned Prefill Scorer (0B spill!)
//   Single-buffered 32 KiB s_ks[128*16] keeps live regs <= 127 (0B stack/spill)
//   even with the outer multi-sequence run loop.
// ============================================================================
__global__ __launch_bounds__(512, 1) void idx_p16_prefill_h32_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    __half* __restrict__ out_scores,
    int32_t num_rows, int32_t max_blocks_per_seq, int32_t max_owned_blocks,
    int32_t ratio, int32_t score_stride, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  constexpr int kH = 32, kD = 128, kKTile = 128;
  extern __shared__ uint4 s_raw[];
  uint4* s_q_u4 = s_raw;
  uint4* s_ks_u4 = s_raw + 4096;

  const int32_t t_beg = static_cast<int32_t>(blockIdx.x) << 3;
  if (t_beg >= num_rows) return;
  const int32_t t_end = min(num_rows, t_beg + 8);
  const int32_t ks = static_cast<int32_t>(blockIdx.y);
  const int32_t k_splits = static_cast<int32_t>(gridDim.y);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wt = tid >> 6;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = ((tid >> 5) & 1) * 32 + ((lane >> 2) & 3) * 8 + r;
  const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
  const uint4* ks_p0 = s_ks_u4 + b_row * 16;
  const uint4* q_p = s_q_u4 + (wt * 32 + r) * 16;

  auto dq_store_full = [&](uint4 r0, float s0, uint4 r1, float s1) {
    auto dq16 = [&](uint4 raw16, float sc, uint4& lo, uint4& hi) {
      const float asc = fabsf(sc);
      if (__builtin_expect(asc == 0.0f || (asc >= 1e-4f && asc <= 511.75f),
                           1)) {
        const uint32_t exp1024 = 0x64006400u;
        const half2 bias = __half2half2(__ushort_as_half(0xE480u));
        const half2 sc2 = __float2half2_rn(sc);
        auto dq8 = [&](uint32_t rx, uint32_t ry) -> uint4 {
          const uint32_t u0 = rx ^ 0x80808080u;
          const uint32_t u1 = ry ^ 0x80808080u;
          uint32_t p0, p1, p2, p3;
          asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
          asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
          asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
          asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
          const half2 h0 = __hmul2(
              __hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
          const half2 h1 = __hmul2(
              __hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
          const half2 h2 = __hmul2(
              __hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
          const half2 h3 = __hmul2(
              __hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
          return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3));
        };
        lo = dq8(raw16.x, raw16.y);
        hi = dq8(raw16.z, raw16.w);
      } else {
        const uint2 a = idx_pf16_dq4_slow(raw16.x, sc);
        const uint2 b = idx_pf16_dq4_slow(raw16.y, sc);
        const uint2 c = idx_pf16_dq4_slow(raw16.z, sc);
        const uint2 d = idx_pf16_dq4_slow(raw16.w, sc);
        lo = make_uint4(a.x, a.y, b.x, b.y);
        hi = make_uint4(c.x, c.y, d.x, d.y);
      }
    };
    const int c_u4 = (tid & 7) << 1;
    const int flip = (tid >> 2) & 1;
    const int j0 = tid >> 3;
    const int swz = (j0 & 3) | ((j0 & 8) >> 1);
    uint4 lo, hi;
    dq16(r0, s0, lo, hi);
    s_ks_u4[(j0 << 4) | ((c_u4 | flip) ^ swz)] = flip ? hi : lo;
    s_ks_u4[(j0 << 4) | ((c_u4 | (flip ^ 1)) ^ swz)] = flip ? lo : hi;
    dq16(r1, s1, lo, hi);
    const int j1 = j0 + 64;
    s_ks_u4[(j1 << 4) | ((c_u4 | flip) ^ swz)] = flip ? hi : lo;
    s_ks_u4[(j1 << 4) | ((c_u4 | (flip ^ 1)) ^ swz)] = flip ? lo : hi;
  };

  for (int32_t run_beg = t_beg; run_beg < t_end;) {
    const int32_t cur_seq = __ldg(token_to_seq + run_beg);
    int32_t run_end = run_beg + 1;
    while (run_end < t_end && __ldg(token_to_seq + run_end) == cur_seq) {
      ++run_end;
    }
    const int32_t run_len = run_end - run_beg;
    const int32_t ocnt = (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
    const int32_t tot_loc = min(ocnt << 4, score_stride);
    const int32_t n_tot_tiles = (tot_loc > 0) ? ((tot_loc + 127) >> 7) : 0;
    const int32_t tile_beg = (ks * n_tot_tiles) / k_splits;
    const int32_t tile_end = ((ks + 1) * n_tot_tiles) / k_splits;
    if (tile_beg >= tile_end) {
      run_beg = run_end;
      continue;
    }

    const int32_t* seq_olb =
        owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks;
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;

    int32_t lane_vis = 0;
    if (lane < run_len) {
      const int32_t p = __ldg(positions + run_beg + lane);
      lane_vis = (p >= 0) ? ((p + 1) / ratio) : 0;
    }
    int32_t max_vis = lane_vis;
    max_vis = max(max_vis, __shfl_xor_sync(0xFFFFFFFFu, max_vis, 1));
    max_vis = max(max_vis, __shfl_xor_sync(0xFFFFFFFFu, max_vis, 2));
    max_vis = max(max_vis, __shfl_xor_sync(0xFFFFFFFFu, max_vis, 4));
    max_vis = __shfl_sync(0xFFFFFFFFu, max_vis, 0);
    const int32_t my_vis = __shfl_sync(0xFFFFFFFFu, lane_vis, wt);

    auto fill_neg_inf_range = [&](int32_t t0, int32_t t1) {
      const __half neg_inf = idx_neg_inf_half();
      const uint4 neg_inf_u4 =
          make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
      const bool out_a16 =
          ((reinterpret_cast<uintptr_t>(out_scores) & 15u) == 0u) &&
          ((score_stride & 7) == 0);
      for (int32_t rt = t0; rt < t1; ++rt) {
        const int32_t c0 = rt << 7;
        if (out_a16 && (c0 + kKTile <= score_stride)) {
          const int r_slot = tid >> 4;
          const int c_u4 = tid & 15;
          if (r_slot < run_len) {
            __half* rp = out_scores +
                         static_cast<int64_t>(run_beg + r_slot) * score_stride;
            idx_pf16_stcs_u4(reinterpret_cast<uint4*>(rp + c0 + (c_u4 << 3)),
                             neg_inf_u4);
          }
        } else {
          const int r_slot = tid >> 7;
          const int j = tid & 127;
          for (int32_t r0 = r_slot; r0 < run_len; r0 += 4) {
            if ((c0 + j) < score_stride) {
              out_scores[static_cast<int64_t>(run_beg + r0) * score_stride +
                         c0 + j] = neg_inf;
            }
          }
        }
      }
    };

    {
      const int32_t fb0 = tile_beg << 3;
      const int32_t flb = (fb0 < ocnt) ? __ldg(seq_olb + fb0) : -1;
      if (flb < 0 || (flb << 4) >= max_vis) {
        fill_neg_inf_range(tile_beg, tile_end);
        run_beg = run_end;
        continue;
      }
    }

    {
      const int32_t last_tok = run_end - 1;
      const int ql_h = tid >> 4;
      const int ql_k8 = tid & 15;
      const int ql_swz = ql_k8 ^ (ql_h & 7);
      const __half* q_ld =
          q_idx_fp16 + static_cast<int64_t>(ql_h) * kD + (ql_k8 << 3);
#pragma unroll 1
      for (int t_i = 0; t_i < 8; ++t_i) {
        const int32_t tok = min(run_beg + t_i, last_tok);
        s_q_u4[(t_i * 32 + ql_h) * 16 + ql_swz] = __ldg(
            reinterpret_cast<const uint4*>(
                q_ld + static_cast<int64_t>(tok) * (kH * kD)));
      }
    }

    auto prefetch_k = [&](int32_t tile, bool valid_tile, int32_t& lb8_out,
                          uint4& r0, uint4& r1, float& s0, float& s1) {
      const int32_t nv =
          valid_tile ? max(0, min(kKTile, tot_loc - (tile << 7))) : 0;
      const int32_t blk0 = tile << 3;
      lb8_out = (valid_tile && lane < 8 && (blk0 + lane) < ocnt)
                    ? __ldg(seq_olb + blk0 + lane)
                    : -1;
      int32_t pb8 = -1;
      if (lane < 8 && lb8_out >= 0) {
        pb8 = idx_dcp_filter_block(__ldg(seq_bt + lb8_out), dcp_mask, dcp_shift,
                                   dcp_rank, virtual_dummy_block,
                                   phys_dummy_block);
      }
      const int off16 = (tid >> 3) & 15;
      const int c_k = (tid & 7) << 4;
      const int c_sc = c_k >> 6;
      const int blk_lo = tid >> 7;
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      s0 = 0.0f;
      s1 = 0.0f;
      const int32_t pb0 = __shfl_sync(0xFFFFFFFFu, pb8, blk_lo);
      if ((tid >> 3) < nv && pb0 >= 0) {
        const int64_t ridx = (static_cast<int64_t>(pb0) << 4) | off16;
        r0 = __ldg(
            reinterpret_cast<const uint4*>(k_idx_cache_i8 + (ridx << 7) + c_k));
        s0 = __ldg(k_idx_scales_fp32 + (ridx << 1) + c_sc);
      }
      const int32_t pb1 = __shfl_sync(0xFFFFFFFFu, pb8, blk_lo + 4);
      if (((tid + 512) >> 3) < nv && pb1 >= 0) {
        const int64_t ridx = (static_cast<int64_t>(pb1) << 4) | off16;
        r1 = __ldg(
            reinterpret_cast<const uint4*>(k_idx_cache_i8 + (ridx << 7) + c_k));
        s1 = __ldg(k_idx_scales_fp32 + (ridx << 1) + c_sc);
      }
    };

    int32_t cur_lb8 = -1;
    {
      uint4 rk0, rk1;
      float sk0, sk1;
      prefetch_k(tile_beg, true, cur_lb8, rk0, rk1, sk0, sk1);
      dq_store_full(rk0, sk0, rk1, sk1);
    }
    __syncthreads();

    for (int32_t tile = tile_beg; tile < tile_end; ++tile) {
      const int32_t col0 = tile << 7;
      const int32_t lb0_cur = __shfl_sync(0xFFFFFFFFu, cur_lb8, 0);
      if (lb0_cur < 0 || (lb0_cur << 4) >= max_vis) {
        fill_neg_inf_range(tile, tile_end);
        break;
      }

      float c00[8] = {}, c01[8] = {};
      float c10[8] = {}, c11[8] = {};
      float c20[8] = {}, c21[8] = {};
      float c30[8] = {}, c31[8] = {};
#pragma unroll 2
      for (int k8 = 0; k8 < 16; ++k8) {
        const int k_swz = k8 ^ b_swz;
        const int qk = k8 ^ r;
        const uint4 b0 = ks_p0[k_swz];
        const uint4 b1 = ks_p0[64 * 16 + k_swz];
        {
          const uint4 a0 = q_p[qk];
          const uint4 a1 = q_p[8 * 16 + qk];
          IDX_PF16_MMA(c00, a0.x, a0.y, b0.x, b0.y);
          IDX_PF16_MMA(c01, a0.x, a0.y, b1.x, b1.y);
          IDX_PF16_MMA(c10, a1.x, a1.y, b0.x, b0.y);
          IDX_PF16_MMA(c11, a1.x, a1.y, b1.x, b1.y);
          IDX_PF16_MMA(c00, a0.z, a0.w, b0.z, b0.w);
          IDX_PF16_MMA(c01, a0.z, a0.w, b1.z, b1.w);
          IDX_PF16_MMA(c10, a1.z, a1.w, b0.z, b0.w);
          IDX_PF16_MMA(c11, a1.z, a1.w, b1.z, b1.w);
        }
        {
          const uint4 a2 = q_p[16 * 16 + qk];
          const uint4 a3 = q_p[24 * 16 + qk];
          IDX_PF16_MMA(c20, a2.x, a2.y, b0.x, b0.y);
          IDX_PF16_MMA(c21, a2.x, a2.y, b1.x, b1.y);
          IDX_PF16_MMA(c30, a3.x, a3.y, b0.x, b0.y);
          IDX_PF16_MMA(c31, a3.x, a3.y, b1.x, b1.y);
          IDX_PF16_MMA(c20, a2.z, a2.w, b0.z, b0.w);
          IDX_PF16_MMA(c21, a2.z, a2.w, b1.z, b1.w);
          IDX_PF16_MMA(c30, a3.z, a3.w, b0.z, b0.w);
          IDX_PF16_MMA(c31, a3.z, a3.w, b1.z, b1.w);
        }
      }

      const int32_t cur_nv = max(0, min(kKTile, tot_loc - col0));
      const int32_t my_tok = min(run_beg + wt, run_end - 1);
      const int j_base0 = ((tid >> 5) & 1) * 32 + ((lane >> 2) & 3) * 8;
      const int32_t lb_j0 = __shfl_sync(0xFFFFFFFFu, cur_lb8, j_base0 >> 4);
      const int32_t lb_j1 =
          __shfl_sync(0xFFFFFFFFu, cur_lb8, (64 + j_base0) >> 4);
      const bool tok_ok = (wt < run_len);
      const bool out_a16 =
          ((reinterpret_cast<uintptr_t>(out_scores) & 15u) == 0u) &&
          ((score_stride & 7) == 0);
      auto emit_half = [&](int k_off, int32_t lb_j, const float h0[8],
                           const float h1[8], const float h2[8],
                           const float h3[8]) {
        const float4* wp4 = reinterpret_cast<const float4*>(
            q_weights_fp32 + static_cast<int64_t>(my_tok) * kH +
            ((lane & 16) ? 4 : 0));
        const bool w_odd = ((lane & 1) != 0);
        auto red8 = [&](const float h[8], int w4_idx, float& o0, float& o1,
                        float& o4, float& o5) {
          const float4 wg = __ldg(wp4 + w4_idx);
          const float w0 = w_odd ? wg.y : wg.x;
          const float w2 = w_odd ? wg.w : wg.z;
          o0 = fmaxf(h[0], 0.0f) * w0 + fmaxf(h[2], 0.0f) * w2;
          o1 = fmaxf(h[1], 0.0f) * w0 + fmaxf(h[3], 0.0f) * w2;
          o4 = fmaxf(h[4], 0.0f) * w0 + fmaxf(h[6], 0.0f) * w2;
          o5 = fmaxf(h[5], 0.0f) * w0 + fmaxf(h[7], 0.0f) * w2;
          o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, 1);
          o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, 1);
          o4 += __shfl_xor_sync(0xFFFFFFFFu, o4, 1);
          o5 += __shfl_xor_sync(0xFFFFFFFFu, o5, 1);
          o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, 16);
          o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, 16);
          o4 += __shfl_xor_sync(0xFFFFFFFFu, o4, 16);
          o5 += __shfl_xor_sync(0xFFFFFFFFu, o5, 16);
        };
        float s0, s1, s4, s5, t0, t1, t4, t5, u0, u1, u4, u5;
        red8(h0, 0, s0, s1, s4, s5);
        red8(h1, 2, t0, t1, t4, t5);
        red8(h2, 4, u0, u1, u4, u5);
        t0 += u0; t1 += u1; t4 += u4; t5 += u5;
        red8(h3, 6, u0, u1, u4, u5);
        s0 += t0 + u0; s1 += t1 + u1; s4 += t4 + u4; s5 += t5 + u5;

        const int j_base = k_off + j_base0;
        const int col_a = lane & 2;
        const int32_t gcol_b =
            (lb_j >= 0) ? ((lb_j << 4) | (j_base & 15)) : -1;
        const int32_t n_ok =
            (gcol_b >= 0)
                ? max(0, min(min(8, cur_nv - j_base), my_vis - gcol_b))
                : 0;
        const __half neg_inf = idx_neg_inf_half();
        const half2 p01 = __halves2half2(
            (col_a + 0 < n_ok) ? __float2half_rn(s0) : neg_inf,
            (col_a + 1 < n_ok) ? __float2half_rn(s1) : neg_inf);
        const half2 p45 = __halves2half2(
            (col_a + 4 < n_ok) ? __float2half_rn(s4) : neg_inf,
            (col_a + 5 < n_ok) ? __float2half_rn(s5) : neg_inf);
        const uint32_t u01 = *reinterpret_cast<const uint32_t*>(&p01);
        const uint32_t u45 = *reinterpret_cast<const uint32_t*>(&p45);
        const uint32_t u23 = __shfl_xor_sync(0xFFFFFFFFu, u01, 2);
        const uint32_t u67 = __shfl_xor_sync(0xFFFFFFFFu, u45, 2);
        if (tok_ok && (lane & 19) == 0) {
          __half* out_row =
              out_scores + static_cast<int64_t>(my_tok) * score_stride;
          if (out_a16 && (col0 + j_base + 8 <= score_stride)) {
            idx_pf16_stcs_u4(
                reinterpret_cast<uint4*>(out_row + col0 + j_base),
                make_uint4(u01, u23, u45, u67));
          } else {
            const int32_t c0 = col0 + j_base;
            if (c0 + 0 < score_stride) out_row[c0 + 0] = __ushort_as_half(u01 & 0xFFFFu);
            if (c0 + 1 < score_stride) out_row[c0 + 1] = __ushort_as_half(u01 >> 16);
            if (c0 + 2 < score_stride) out_row[c0 + 2] = __ushort_as_half(u23 & 0xFFFFu);
            if (c0 + 3 < score_stride) out_row[c0 + 3] = __ushort_as_half(u23 >> 16);
            if (c0 + 4 < score_stride) out_row[c0 + 4] = __ushort_as_half(u45 & 0xFFFFu);
            if (c0 + 5 < score_stride) out_row[c0 + 5] = __ushort_as_half(u45 >> 16);
            if (c0 + 6 < score_stride) out_row[c0 + 6] = __ushort_as_half(u67 & 0xFFFFu);
            if (c0 + 7 < score_stride) out_row[c0 + 7] = __ushort_as_half(u67 >> 16);
          }
        }
      };

      emit_half(0, lb_j0, c00, c10, c20, c30);
      const bool has_next = (tile + 1 < tile_end);
      int32_t nxt_lb8 = -1;
      uint4 rk0, rk1;
      float sk0, sk1;
      prefetch_k(tile + 1, has_next, nxt_lb8, rk0, rk1, sk0, sk1);
      emit_half(64, lb_j1, c01, c11, c21, c31);

      if (has_next) {
        __syncthreads();
        dq_store_full(rk0, sk0, rk1, sk1);
        cur_lb8 = nxt_lb8;
        __syncthreads();
      }
    }

    run_beg = run_end;
    if (run_beg < t_end) __syncthreads();
  }
}

static inline void carve_mla_index_prefill_p16_h32() {
  (void)cudaFuncSetAttribute(idx_p16_prefill_h32_seq1_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             98304);
  (void)cudaFuncSetAttribute(idx_p16_prefill_h32_seq1_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(idx_p16_prefill_h32_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             98304);
  (void)cudaFuncSetAttribute(idx_p16_prefill_h32_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
}

static inline void launch_mla_index_prefill_p16_h32(
    const OnecatMlaIndexInt8Desc* desc, int32_t est_owned_tiles,
    int32_t dcp_mask, int32_t dcp_shift, cudaStream_t cu_stream) {
  const int32_t gx = std::max<int32_t>(
      1, std::min<int32_t>((desc->num_rows + 7) / 8, 65535));
  const int32_t eff_tiles = std::max<int32_t>(1, est_owned_tiles);
  int32_t k_splits = (160 + gx - 1) / gx;
  if (gx <= 32 && eff_tiles >= 64) {
    k_splits = (gx == 32) ? 5 : ((gx == 16) ? 10 : ((gx == 8) ? 20 : k_splits));
  }
  k_splits = std::max<int32_t>(1, std::min<int32_t>(k_splits, eff_tiles));
  const dim3 grid(static_cast<unsigned int>(gx),
                  static_cast<unsigned int>(k_splits));
  const bool out_a16 =
      ((reinterpret_cast<uintptr_t>(desc->out_scores_fp16) & 15u) == 0u) &&
      ((desc->score_stride & 7) == 0);
  if (desc->num_seqs == 1 && desc->ratio == 1 && out_a16) {
    idx_p16_prefill_h32_seq1_kernel<<<grid, 512u, 98304u, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const int8_t*>(desc->k_idx_cache_i8),
        desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
        desc->token_to_seq, desc->positions, desc->out_owned_lb,
        desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
        desc->num_rows, desc->score_stride, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block);
  } else {
    idx_p16_prefill_h32_kernel<<<grid, 512u, 98304u, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const int8_t*>(desc->k_idx_cache_i8),
        desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
        desc->token_to_seq, desc->positions, desc->out_owned_lb,
        desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
        desc->num_rows, desc->max_blocks_per_seq, desc->max_owned_blocks,
        desc->ratio, desc->score_stride, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block);
  }
}

#undef IDX_PF16_MMA

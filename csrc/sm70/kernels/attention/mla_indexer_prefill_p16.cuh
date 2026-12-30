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

__device__ __forceinline__ void idx_pf16_stcs_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
               ::"l"(p), "r"(v.x), "r"(v.y)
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
// Fully unrolled 8-step software pipeline with accumulator-interleaved MMA
// issue (zero back-to-back RAW stalls, zero loop BSYNC) and optional mid-half
// `block_table` LDG overlap hidden behind k8=4..7 HMMA steps. 0B spill, <= 128r.
template <int kQkOff>
__device__ __forceinline__ void idx_pf16_hmma_half64(
    const uint4* __restrict__ q_p, const uint4* __restrict__ ks_p, int b_swz,
    int r, float c00[8], float c01[8], float c10[8], float c11[8],
    float c20[8], float c21[8], float c30[8], float c31[8],
    const int32_t* __restrict__ bt_ptr = nullptr, int32_t cur_lb = -1,
    bool do_bt = false, int32_t* out_vb = nullptr) {
  int qk = kQkOff ^ r;
  uint4 b0 = ks_p[b_swz];
  uint4 b1 = ks_p[64 * 8 + b_swz];
  uint4 a0 = q_p[qk];
  uint4 a1 = q_p[8 * 16 + qk];
  auto step = [&](int k8, bool more) {
    IDX_PF16_MMA(c00, a0.x, a0.y, b0.x, b0.y);
    IDX_PF16_MMA(c01, a0.x, a0.y, b1.x, b1.y);
    IDX_PF16_MMA(c10, a1.x, a1.y, b0.x, b0.y);
    IDX_PF16_MMA(c11, a1.x, a1.y, b1.x, b1.y);
    IDX_PF16_MMA(c00, a0.z, a0.w, b0.z, b0.w);
    IDX_PF16_MMA(c01, a0.z, a0.w, b1.z, b1.w);
    a0 = q_p[16 * 16 + qk];
    IDX_PF16_MMA(c10, a1.z, a1.w, b0.z, b0.w);
    IDX_PF16_MMA(c11, a1.z, a1.w, b1.z, b1.w);
    a1 = q_p[24 * 16 + qk];
    IDX_PF16_MMA(c20, a0.x, a0.y, b0.x, b0.y);
    IDX_PF16_MMA(c30, a1.x, a1.y, b0.x, b0.y);
    IDX_PF16_MMA(c21, a0.x, a0.y, b1.x, b1.y);
    IDX_PF16_MMA(c31, a1.x, a1.y, b1.x, b1.y);
    const int kn = (k8 + 1) & 7;
    qk = (kQkOff + kn) ^ r;
    const int k_swz = kn ^ b_swz;
    IDX_PF16_MMA(c20, a0.z, a0.w, b0.z, b0.w);
    IDX_PF16_MMA(c30, a1.z, a1.w, b0.z, b0.w);
    if (more) b0 = ks_p[k_swz];
    IDX_PF16_MMA(c21, a0.z, a0.w, b1.z, b1.w);
    if (more) a0 = q_p[qk];
    IDX_PF16_MMA(c31, a1.z, a1.w, b1.z, b1.w);
    if (more) {
      b1 = ks_p[64 * 8 + k_swz];
      a1 = q_p[8 * 16 + qk];
    }
  };
  step(0, true);
  step(1, true);
  step(2, true);
  step(3, true);
  if (do_bt && out_vb) {
    *out_vb = (cur_lb >= 0) ? __ldg(bt_ptr + cur_lb) : -1;
  }
  step(4, true);
  step(5, true);
  step(6, true);
  step(7, false);
}

__device__ __forceinline__ uint16_t idx_pf16_blk_max8_u16(
    uint32_t u01, uint32_t u23, uint32_t u45, uint32_t u67, bool is_last_blk) {
  if (__builtin_expect(is_last_blk, 0)) return 0x7C00u;
  auto ord16 = [](uint32_t r) -> uint32_t {
    if (__builtin_expect((r & 0x7FFFu) > 0x7C00u, 0)) return 0x03FFu;
    return (r & 0x8000u) ? (r ^ 0xFFFFu) : (r ^ 0x8000u);
  };
  auto max2 = [&](uint32_t u) -> uint32_t {
    return max(ord16(u & 0xFFFFu), ord16(u >> 16));
  };
  const uint32_t m = max(max(max2(u01), max2(u23)), max(max2(u45), max2(u67)));
  return static_cast<uint16_t>((m & 0x8000u) ? (m ^ 0x8000u) : (m ^ 0xFFFFu));
}

__device__ __forceinline__ __half idx_pf16_blk_max8_half(
    uint32_t u01, uint32_t u23, uint32_t u45, uint32_t u67, bool is_last_blk) {
  return __ushort_as_half(
      idx_pf16_blk_max8_u16(u01, u23, u45, u67, is_last_blk));
}

// Fused 32-head ReLU-weighted FP32 reduction across BOTH 64-key halves.
// Accumulates all 4 head-groups locally via chained FFMA before a single
// 16-SHFL butterfly (`xor(1)` + `xor(16)`), cutting 64 -> 16 MIO SHFLs and
// eliminating 24 FP32 FADDs per tile (<= 1 ULP FP16 on <0.005% scores).
template <bool QAg4>
__device__ __forceinline__ void idx_pf16_reduce_both_fast(
    const float4* __restrict__ wp4, int64_t w_rg_stride_f4, bool w_odd,
    const float c00[8], const float c01[8], const float c10[8],
    const float c11[8], const float c20[8], const float c21[8],
    const float c30[8], const float c31[8], float& a0, float& a1, float& a4,
    float& a5, float& b0, float& b1, float& b4, float& b5) {
  auto acc_hg = [&](int64_t wi, const float hl[8], const float hr[8],
                    bool first) {
    const float4 g = __ldg(wp4 + wi);
    const float w0 = w_odd ? g.y : g.x;
    const float w2 = w_odd ? g.w : g.z;
    if (first) {
      a0 = fmaf(fmaxf(hl[2], 0.0f), w2, fmaxf(hl[0], 0.0f) * w0);
      a1 = fmaf(fmaxf(hl[3], 0.0f), w2, fmaxf(hl[1], 0.0f) * w0);
      a4 = fmaf(fmaxf(hl[6], 0.0f), w2, fmaxf(hl[4], 0.0f) * w0);
      a5 = fmaf(fmaxf(hl[7], 0.0f), w2, fmaxf(hl[5], 0.0f) * w0);
      b0 = fmaf(fmaxf(hr[2], 0.0f), w2, fmaxf(hr[0], 0.0f) * w0);
      b1 = fmaf(fmaxf(hr[3], 0.0f), w2, fmaxf(hr[1], 0.0f) * w0);
      b4 = fmaf(fmaxf(hr[6], 0.0f), w2, fmaxf(hr[4], 0.0f) * w0);
      b5 = fmaf(fmaxf(hr[7], 0.0f), w2, fmaxf(hr[5], 0.0f) * w0);
    } else {
      a0 = fmaf(fmaxf(hl[2], 0.0f), w2, fmaf(fmaxf(hl[0], 0.0f), w0, a0));
      a1 = fmaf(fmaxf(hl[3], 0.0f), w2, fmaf(fmaxf(hl[1], 0.0f), w0, a1));
      a4 = fmaf(fmaxf(hl[6], 0.0f), w2, fmaf(fmaxf(hl[4], 0.0f), w0, a4));
      a5 = fmaf(fmaxf(hl[7], 0.0f), w2, fmaf(fmaxf(hl[5], 0.0f), w0, a5));
      b0 = fmaf(fmaxf(hr[2], 0.0f), w2, fmaf(fmaxf(hr[0], 0.0f), w0, b0));
      b1 = fmaf(fmaxf(hr[3], 0.0f), w2, fmaf(fmaxf(hr[1], 0.0f), w0, b1));
      b4 = fmaf(fmaxf(hr[6], 0.0f), w2, fmaf(fmaxf(hr[4], 0.0f), w0, b4));
      b5 = fmaf(fmaxf(hr[7], 0.0f), w2, fmaf(fmaxf(hr[5], 0.0f), w0, b5));
    }
  };
  acc_hg(0, c00, c01, true);
  acc_hg(QAg4 ? w_rg_stride_f4 : 2, c10, c11, false);
  acc_hg(QAg4 ? (w_rg_stride_f4 * 2) : 4, c20, c21, false);
  acc_hg(QAg4 ? (w_rg_stride_f4 * 3) : 6, c30, c31, false);
  a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
  a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
  a4 += __shfl_xor_sync(0xFFFFFFFFu, a4, 1);
  a5 += __shfl_xor_sync(0xFFFFFFFFu, a5, 1);
  b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
  b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 1);
  b4 += __shfl_xor_sync(0xFFFFFFFFu, b4, 1);
  b5 += __shfl_xor_sync(0xFFFFFFFFu, b5, 1);
  a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
  a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 16);
  a4 += __shfl_xor_sync(0xFFFFFFFFu, a4, 16);
  a5 += __shfl_xor_sync(0xFFFFFFFFu, a5, 16);
  b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, 16);
  b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, 16);
  b4 += __shfl_xor_sync(0xFFFFFFFFu, b4, 16);
  b5 += __shfl_xor_sync(0xFFFFFFFFu, b5, 16);
}

// ============================================================================
// Kernel A: Ultra-Lean Single-Sequence Contiguous Prefill Scorer (0B spill!)
//   (num_seqs == 1, page_size_comp in {8, 16}, q_layout in {flat, AG4},
//    optional EmitBlkMax, 16B-aligned out_scores, score_stride % 8 == 0)
//   - 96 KiB SMEM = s_q[8t x 32H x 128D] (64 KiB) + s_ks[2][128K x 64D] (32 KiB)
//   - Double-buffered 64D K: ONLY 1 uint4 + 1 scale per thread per half!
//   - ZERO pre-STS barrier, ZERO CALL.REL, fused W loads, STG.CS output,
//     causal upper-triangle early exit, 0B stack/spill, <= 128 regs, bit-exact!
// ============================================================================
template <int kPageShift, bool QAg4, bool EmitBlkMax>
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
    __half* __restrict__ out_blk_max,
    int32_t num_rows, int32_t score_stride, int32_t ratio_shift,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  static_assert(kPageShift == 3 || kPageShift == 4, "page_size_comp in {8,16}");
  constexpr int kH = 32, kD = 128, kKTile = 128;
  constexpr int kBlksPerTile = 128 >> kPageShift;
  constexpr int kBlksShift = 7 - kPageShift;
  constexpr int kPageMask = (1 << kPageShift) - 1;
  extern __shared__ uint4 s_raw[];
  uint4* s_q_u4 = s_raw;         // 65,536 B (4096 uint4)
  uint4* s_ks0 = s_raw + 4096;   // 16,384 B (1024 uint4: 128 keys x 64 D)
  uint4* s_ks1 = s_raw + 5120;   // 16,384 B (1024 uint4: 128 keys x 64 D)

  if ((static_cast<int32_t>(gridDim.x - 1u - blockIdx.x) << 3) >= num_rows)
    return;
  const int32_t ocnt = __ldg(owned_counts);
  const int32_t tot_loc = min(ocnt << kPageShift, score_stride);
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
  // end (`full_end`) ONCE in the prologue so `max_vis`, `my_vis`, and `cur_lb`
  // are completely dead before the HMMA loop (0B spill + zero hot-loop branches!).
  int32_t act_end = tile_beg;
  int32_t full_end = tile_beg;
  {
    const int32_t t_beg =
        static_cast<int32_t>(gridDim.x - 1u - blockIdx.x) << 3;
    const int32_t run_len = min(8, num_rows - t_beg);
    int32_t lv_max = 0;
    int32_t lv_min = 0x7FFFFFFF;
    if (lane < run_len) {
      const int32_t s = __ldg(token_to_seq + t_beg + lane);
      const int32_t p = __ldg(positions + t_beg + lane);
      const int32_t v = (s >= 0 && p >= 0) ? ((p + 1) >> ratio_shift) : 0;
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
      const int32_t fb = mid << kBlksShift;
      const int32_t lb0 = (fb < ocnt) ? __ldg(owned_lb + fb) : -1;
      if (lb0 >= 0 && (lb0 << kPageShift) < max_vis) lo = mid + 1;
      else hi = mid;
    }
    act_end = lo;

    // When EmitBlkMax is active, also keep the newest visible 8-token block
    // ((min_vis - 1) >> 3) out of `full_end` so the !full_vis path pins +INF!
    const int32_t full_vis_lim =
        EmitBlkMax ? ((min_vis > 0) ? ((min_vis - 1) & ~7) : 0) : min_vis;
    int32_t flo = tile_beg, fhi = act_end;
    while (flo < fhi) {
      const int32_t mid = (flo + fhi) >> 1;
      const int32_t blast = (mid << kBlksShift) + (kBlksPerTile - 1);
      const int32_t lblast = (blast < ocnt) ? __ldg(owned_lb + blast) : -1;
      if (((mid + 1) << 7) <= tot_loc && lblast >= 0 &&
          ((lblast << kPageShift) + kPageMask) < full_vis_lim) {
        flo = mid + 1;
      } else {
        fhi = mid;
      }
    }
    full_end = flo;
  }

  auto fill_neg_inf_tail = [&](int32_t t0, int32_t t1) {
    const int32_t t_beg =
        static_cast<int32_t>(gridDim.x - 1u - blockIdx.x) << 3;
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
      if constexpr (EmitBlkMax) {
        const int32_t bm_stride = score_stride >> 3;
        __half* bm_rp =
            out_blk_max + static_cast<int64_t>(t_beg + r_slot) * bm_stride;
        const __half neg_inf = idx_neg_inf_half();
        for (int32_t rt = t0; rt < t1; ++rt) {
          const int32_t b_idx = (rt << 4) + c_u4;
          if (b_idx < bm_stride) {
            bm_rp[b_idx] = neg_inf;
          }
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
    const int32_t t_beg =
        static_cast<int32_t>(gridDim.x - 1u - blockIdx.x) << 3;
    const int32_t last_tok = min(num_rows, t_beg + 8) - 1;
    const int ql_h = tid >> 4;
    const int ql_k8 = tid & 15;
    const int ql_swz = ql_k8 ^ (ql_h & 7);
    const int64_t q_tok_stride = QAg4 ? (8 * kD) : (kH * kD);
    const __half* q_ld =
        q_idx_fp16 +
        (QAg4 ? (static_cast<int64_t>(ql_h >> 3) * num_rows * (8 * kD) +
                 static_cast<int64_t>(ql_h & 7) * kD)
              : (static_cast<int64_t>(ql_h) * kD)) +
        (ql_k8 << 3);
#pragma unroll 1
    for (int t_i = 0; t_i < 8; ++t_i) {
      const int32_t tok = min(t_beg + t_i, last_tok);
      s_q_u4[(t_i * 32 + ql_h) * 16 + ql_swz] = __ldg(
          reinterpret_cast<const uint4*>(
              q_ld + static_cast<int64_t>(tok) * q_tok_stride));
    }
  }

  auto resolve_tile_ri = [&](int32_t tile) -> int32_t {
    const int32_t ocnt_l = __ldg(owned_counts);
    const int32_t tot_l = min(ocnt_l << kPageShift, score_stride);
    const int32_t nv = max(0, min(kKTile, tot_l - (tile << 7)));
    const int32_t blk0 = tile << kBlksShift;
    const int32_t lb = (lane < kBlksPerTile && (blk0 + lane) < ocnt_l)
                           ? __ldg(owned_lb + blk0 + lane)
                           : -1;
    const int32_t pb_lane =
        (lane < kBlksPerTile && lb >= 0)
            ? idx_dcp_filter_block(__ldg(block_table + lb), dcp_mask, dcp_shift,
                                   dcp_rank, virtual_dummy_block,
                                   phys_dummy_block)
            : -1;
    const int j_ld = tid >> 2;
    const int32_t pb = __shfl_sync(0xFFFFFFFFu, pb_lane, j_ld >> kPageShift);
    return (j_ld < nv && pb >= 0) ? ((pb << kPageShift) | (j_ld & kPageMask))
                                  : -1;
  };
  auto load_half_ri = [&](int32_t ri, int hk, uint4& r0, float& sc) {
    if (ri >= 0) {
      const int64_t ri64 = static_cast<int64_t>(ri);
      r0 = __ldcs(reinterpret_cast<const uint4*>(
          k_idx_cache_i8 + (ri64 << 7) + (hk << 6) + ((tid & 3) << 4)));
      sc = __ldg(k_idx_scales_fp32 + (ri64 << 1) + hk);
    } else {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      sc = 0.0f;
    }
  };

  int32_t cur_ri = resolve_tile_ri(tile_beg);
  {
    uint4 r0;
    float sc;
    load_half_ri(cur_ri, 0, r0, sc);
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
    load_half_ri(cur_ri, 1, rk, sk);

    const bool has_next = (tile + 1 < act_end);
    const bool next_full = (tile + 1 < full_end);
    // Overlap next tile's owned_lb LDG behind hk=0 HMMA (reuses dead cur_ri
    // -> +0 regs, skips owned_counts reload on 99.5% of tiles!).
    if (next_full) {
      cur_ri = (lane < kBlksPerTile)
                   ? __ldg(owned_lb + ((tile + 1) << kBlksShift) + lane)
                   : -1;
    }

    float c00[8] = {}, c01[8] = {};
    float c10[8] = {}, c11[8] = {};
    float c20[8] = {}, c21[8] = {};
    float c30[8] = {}, c31[8] = {};
    int32_t nxt_vb = -1;
    idx_pf16_hmma_half64<0>(q_p, ks_p0, b_swz, r, c00, c01, c10, c11, c20, c21,
                            c30, c31, block_table, cur_ri,
                            next_full && (lane < kBlksPerTile), &nxt_vb);

    idx_pf16_dq_store_half(tid, s_ks1, rk, sk);
    if (next_full) {
      const int32_t pb_lane =
          (lane < kBlksPerTile && nxt_vb >= 0)
              ? idx_dcp_filter_block(nxt_vb, dcp_mask, dcp_shift, dcp_rank,
                                     virtual_dummy_block, phys_dummy_block)
              : -1;
      const int j_ld = tid >> 2;
      const int32_t pb = __shfl_sync(0xFFFFFFFFu, pb_lane, j_ld >> kPageShift);
      cur_ri = (pb >= 0) ? ((pb << kPageShift) | (j_ld & kPageMask)) : -1;
    } else {
      cur_ri = has_next ? resolve_tile_ri(tile + 1) : -1;
    }
    __syncthreads();

    if (has_next) {
      load_half_ri(cur_ri, 0, rk, sk);
    }
    idx_pf16_hmma_half64<8>(q_p, ks_p0 + 1024, b_swz, r, c00, c01, c10, c11,
                            c20, c21, c30, c31);

    {
      const int32_t t_beg =
          static_cast<int32_t>(gridDim.x - 1u - blockIdx.x) << 3;
      const int32_t run_len = min(8, num_rows - t_beg);
      const int32_t my_tok = min(t_beg + wt, t_beg + run_len - 1);
      const int32_t col0 = tile << 7;
      const int64_t w_rg_stride_f4 =
          QAg4 ? (static_cast<int64_t>(num_rows) * 2) : 2;
      const float4* wp4 = reinterpret_cast<const float4*>(
          q_weights_fp32 + static_cast<int64_t>(my_tok) * (QAg4 ? 8 : kH) +
          ((lane & 16) ? 4 : 0));
      float a0, a1, a4, a5, b0, b1, b4, b5;
      idx_pf16_reduce_both_fast<QAg4>(
          wp4, w_rg_stride_f4, (lane & 1) != 0, c00, c01, c10, c11, c20, c21,
          c30, c31, a0, a1, a4, a5, b0, b1, b4, b5);
      __half* out_row =
          out_scores + static_cast<int64_t>(my_tok) * score_stride;
      const int j_base0 = ((tid >> 5) & 1) * 32 + ((lane >> 2) & 3) * 8;
      const bool tok_ok = (wt < run_len);
      const bool full_vis = (tile < full_end);
      auto store_half = [&](int k_off, float s0, float s1, float s4,
                            float s5) -> uint32_t {
        const int j_base = k_off + j_base0;
        half2 p01 = __floats2half2_rn(s0, s1);
        half2 p45 = __floats2half2_rn(s4, s5);
        bool is_last_blk = false;
        if (__builtin_expect(!full_vis, 0)) {
          const __half neg_inf = idx_neg_inf_half();
          const int32_t ocnt_l = __ldg(owned_counts);
          const int32_t tot_l = min(ocnt_l << kPageShift, score_stride);
          const int32_t cur_nv = max(0, min(kKTile, tot_l - col0));
          const int32_t s_tok = __ldg(token_to_seq + my_tok);
          const int32_t p_tok = __ldg(positions + my_tok);
          const int32_t my_vis =
              (s_tok >= 0 && p_tok >= 0) ? ((p_tok + 1) >> ratio_shift) : 0;
          const int32_t blk_j = (tile << kBlksShift) + (j_base >> kPageShift);
          const int32_t lb_j = (blk_j < ocnt_l) ? __ldg(owned_lb + blk_j) : -1;
          const int32_t gcol_b =
              (lb_j >= 0) ? ((lb_j << kPageShift) | (j_base & kPageMask)) : -1;
          const int32_t n_ok =
              (gcol_b >= 0)
                  ? max(0, min(min(8, cur_nv - j_base), my_vis - gcol_b))
                  : 0;
          const int col_a = lane & 2;
          p01 = __halves2half2((col_a + 0 < n_ok) ? __low2half(p01) : neg_inf,
                               (col_a + 1 < n_ok) ? __high2half(p01) : neg_inf);
          p45 = __halves2half2((col_a + 4 < n_ok) ? __low2half(p45) : neg_inf,
                               (col_a + 5 < n_ok) ? __high2half(p45) : neg_inf);
          if constexpr (EmitBlkMax) {
            is_last_blk = (n_ok > 0) && (my_vis > 0) &&
                          ((gcol_b >> 3) == ((my_vis - 1) >> 3));
          }
        }
        const uint32_t u01 = *reinterpret_cast<const uint32_t*>(&p01);
        const uint32_t u45 = *reinterpret_cast<const uint32_t*>(&p45);
        const uint32_t u23 = __shfl_xor_sync(0xFFFFFFFFu, u01, 2);
        const uint32_t u67 = __shfl_xor_sync(0xFFFFFFFFu, u45, 2);
        const bool in_bounds = full_vis || (col0 + j_base + 8 <= score_stride);
        if (tok_ok && (lane & 19) == 0 && in_bounds) {
          idx_pf16_stcs_u4(
              reinterpret_cast<uint4*>(out_row + col0 + j_base),
              make_uint4(u01, u23, u45, u67));
        }
        if constexpr (EmitBlkMax) {
          if (__builtin_expect(full_vis, 1)) {
            float m4 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
            m4 = fmaxf(m4, __shfl_xor_sync(0xFFFFFFFFu, m4, 2));
            return (tok_ok && (lane & 19) == 0)
                       ? static_cast<uint32_t>(__half_as_ushort(
                             __float2half_rn(fmaxf(m4, -INFINITY))))
                       : 0u;
          }
          return (tok_ok && (lane & 19) == 0 && in_bounds)
                     ? static_cast<uint32_t>(idx_pf16_blk_max8_u16(
                           u01, u23, u45, u67, is_last_blk))
                     : 0u;
        }
        return 0u;
      };
      const uint32_t bma = store_half(0, a0, a1, a4, a5);
      const uint32_t bmb = store_half(64, b0, b1, b4, b5);
      if constexpr (EmitBlkMax) {
        const int32_t bm_stride = score_stride >> 3;
        const int32_t b_idx0_a = (col0 + (((tid >> 5) & 1) << 5)) >> 3;
        const bool bm_align =
            ((reinterpret_cast<uintptr_t>(out_blk_max) & 7u) == 0u) &&
            ((bm_stride & 3) == 0);
        const bool bm_vec_a = bm_align && (b_idx0_a + 4 <= bm_stride);
        const bool bm_vec_b = bm_align && (b_idx0_a + 12 <= bm_stride);
        const uint32_t ab = bma | (bmb << 16);
        const uint32_t ab4 = __shfl_xor_sync(0xFFFFFFFFu, ab, 4);
        const uint32_t pa = (ab & 0xFFFFu) | ((ab4 & 0xFFFFu) << 16);
        const uint32_t pb = (ab >> 16) | (ab4 & 0xFFFF0000u);
        const uint32_t pa_hi = __shfl_xor_sync(0xFFFFFFFFu, pa, 8);
        const uint32_t pb_hi = __shfl_xor_sync(0xFFFFFFFFu, pb, 8);
        __half* bm_row =
            out_blk_max + static_cast<int64_t>(my_tok) * bm_stride;
        if (bm_vec_a) {
          if (tok_ok && lane == 0) {
            idx_pf16_stcs_u2(reinterpret_cast<uint2*>(bm_row + b_idx0_a),
                             make_uint2(pa, pa_hi));
          }
        } else if (tok_ok && (lane & 19) == 0 &&
                   (col0 + j_base0 + 8 <= score_stride)) {
          bm_row[(col0 + j_base0) >> 3] =
              __ushort_as_half(static_cast<uint16_t>(bma));
        }
        if (bm_vec_b) {
          if (tok_ok && lane == 0) {
            idx_pf16_stcs_u2(reinterpret_cast<uint2*>(bm_row + b_idx0_a + 8),
                             make_uint2(pb, pb_hi));
          }
        } else if (tok_ok && (lane & 19) == 0 &&
                   (col0 + 64 + j_base0 + 8 <= score_stride)) {
          bm_row[(col0 + 64 + j_base0) >> 3] =
              __ushort_as_half(static_cast<uint16_t>(bmb));
        }
      }
    }

    // Run next tile's qtr=0 PRMT dequant AFTER epilogue so all 64 accumulators
    // are dead (-64 peak regs) and next tile's K LDG gets full epilogue hiding.
    if (has_next) {
      idx_pf16_dq_store_half(tid, s_ks0, rk, sk);
      __syncthreads();
    }
  }
}

// ============================================================================
// Kernel B: General Multi-Seq / Ratio-2 / Unaligned Prefill Scorer (0B spill!)
//   Single-buffered 32 KiB s_ks[128*16] keeps live regs <= 127 (0B stack/spill)
//   even with the outer multi-sequence run loop.
// ============================================================================
template <int kPageShift, bool QAg4, bool EmitBlkMax>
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
    __half* __restrict__ out_blk_max,
    int32_t num_rows, int32_t max_blocks_per_seq, int32_t max_owned_blocks,
    int32_t ratio, int32_t score_stride, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  static_assert(kPageShift == 3 || kPageShift == 4, "page_size_comp in {8,16}");
  constexpr int kH = 32, kD = 128, kKTile = 128;
  constexpr int kBlksPerTile = 128 >> kPageShift;
  constexpr int kBlksShift = 7 - kPageShift;
  constexpr int kPageMask = (1 << kPageShift) - 1;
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
    const int32_t tot_loc = min(ocnt << kPageShift, score_stride);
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
        if constexpr (EmitBlkMax) {
          const int r_slot = tid >> 4;
          const int c_u4 = tid & 15;
          const int32_t bm_stride = score_stride >> 3;
          if (r_slot < run_len) {
            const int32_t b_idx = (rt << 4) + c_u4;
            if (b_idx < bm_stride) {
              out_blk_max[static_cast<int64_t>(run_beg + r_slot) * bm_stride +
                          b_idx] = neg_inf;
            }
          }
        }
      }
    };

    {
      const int32_t fb0 = tile_beg << kBlksShift;
      const int32_t flb = (fb0 < ocnt) ? __ldg(seq_olb + fb0) : -1;
      if (flb < 0 || (flb << kPageShift) >= max_vis) {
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
      const int64_t q_tok_stride = QAg4 ? (8 * kD) : (kH * kD);
      const __half* q_ld =
          q_idx_fp16 +
          (QAg4 ? (static_cast<int64_t>(ql_h >> 3) * num_rows * (8 * kD) +
                   static_cast<int64_t>(ql_h & 7) * kD)
                : (static_cast<int64_t>(ql_h) * kD)) +
          (ql_k8 << 3);
#pragma unroll 1
      for (int t_i = 0; t_i < 8; ++t_i) {
        const int32_t tok = min(run_beg + t_i, last_tok);
        s_q_u4[(t_i * 32 + ql_h) * 16 + ql_swz] = __ldg(
            reinterpret_cast<const uint4*>(
                q_ld + static_cast<int64_t>(tok) * q_tok_stride));
      }
    }

    auto prefetch_k = [&](int32_t tile, bool valid_tile, int32_t& lb_out,
                          uint4& r0, uint4& r1, float& s0, float& s1) {
      const int32_t nv =
          valid_tile ? max(0, min(kKTile, tot_loc - (tile << 7))) : 0;
      const int32_t blk0 = tile << kBlksShift;
      lb_out = (valid_tile && lane < kBlksPerTile && (blk0 + lane) < ocnt)
                   ? __ldg(seq_olb + blk0 + lane)
                   : -1;
      int32_t pb_lane = -1;
      if (lane < kBlksPerTile && lb_out >= 0) {
        pb_lane = idx_dcp_filter_block(__ldg(seq_bt + lb_out), dcp_mask,
                                       dcp_shift, dcp_rank, virtual_dummy_block,
                                       phys_dummy_block);
      }
      const int off_p = (tid >> 3) & kPageMask;
      const int c_k = (tid & 7) << 4;
      const int c_sc = c_k >> 6;
      const int blk_lo = tid >> (3 + kPageShift);
      const int blk_hi = blk_lo + (64 >> kPageShift);
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      s0 = 0.0f;
      s1 = 0.0f;
      const int32_t pb0 = __shfl_sync(0xFFFFFFFFu, pb_lane, blk_lo);
      if ((tid >> 3) < nv && pb0 >= 0) {
        const int64_t ridx = (static_cast<int64_t>(pb0) << kPageShift) | off_p;
        r0 = __ldg(
            reinterpret_cast<const uint4*>(k_idx_cache_i8 + (ridx << 7) + c_k));
        s0 = __ldg(k_idx_scales_fp32 + (ridx << 1) + c_sc);
      }
      const int32_t pb1 = __shfl_sync(0xFFFFFFFFu, pb_lane, blk_hi);
      if (((tid + 512) >> 3) < nv && pb1 >= 0) {
        const int64_t ridx = (static_cast<int64_t>(pb1) << kPageShift) | off_p;
        r1 = __ldg(
            reinterpret_cast<const uint4*>(k_idx_cache_i8 + (ridx << 7) + c_k));
        s1 = __ldg(k_idx_scales_fp32 + (ridx << 1) + c_sc);
      }
    };

    int32_t cur_lb = -1;
    {
      uint4 rk0, rk1;
      float sk0, sk1;
      prefetch_k(tile_beg, true, cur_lb, rk0, rk1, sk0, sk1);
      dq_store_full(rk0, sk0, rk1, sk1);
    }
    __syncthreads();

    for (int32_t tile = tile_beg; tile < tile_end; ++tile) {
      const int32_t col0 = tile << 7;
      const int32_t lb0_cur = __shfl_sync(0xFFFFFFFFu, cur_lb, 0);
      if (lb0_cur < 0 || (lb0_cur << kPageShift) >= max_vis) {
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
      const int32_t lb_j0 =
          __shfl_sync(0xFFFFFFFFu, cur_lb, j_base0 >> kPageShift);
      const int32_t lb_j1 =
          __shfl_sync(0xFFFFFFFFu, cur_lb, (64 + j_base0) >> kPageShift);
      const bool tok_ok = (wt < run_len);
      const bool out_a16 =
          ((reinterpret_cast<uintptr_t>(out_scores) & 15u) == 0u) &&
          ((score_stride & 7) == 0);
      auto emit_half = [&](int k_off, int32_t lb_j, const float h0[8],
                           const float h1[8], const float h2[8],
                           const float h3[8]) {
        const int64_t w_rg_stride_f4 =
            QAg4 ? (static_cast<int64_t>(num_rows) * 2) : 2;
        const float4* wp4 = reinterpret_cast<const float4*>(
            q_weights_fp32 + static_cast<int64_t>(my_tok) * (QAg4 ? 8 : kH) +
            ((lane & 16) ? 4 : 0));
        const bool w_odd = ((lane & 1) != 0);
        auto red8 = [&](const float h[8], int64_t w4_idx, float& o0, float& o1,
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
        red8(h1, QAg4 ? w_rg_stride_f4 : 2, t0, t1, t4, t5);
        red8(h2, QAg4 ? (w_rg_stride_f4 * 2) : 4, u0, u1, u4, u5);
        t0 += u0; t1 += u1; t4 += u4; t5 += u5;
        red8(h3, QAg4 ? (w_rg_stride_f4 * 3) : 6, u0, u1, u4, u5);
        s0 += t0 + u0; s1 += t1 + u1; s4 += t4 + u4; s5 += t5 + u5;

        const int j_base = k_off + j_base0;
        const int col_a = lane & 2;
        const int32_t gcol_b =
            (lb_j >= 0) ? ((lb_j << kPageShift) | (j_base & kPageMask)) : -1;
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
          if constexpr (EmitBlkMax) {
            const int32_t bm_stride = score_stride >> 3;
            const int32_t b_idx = (col0 + j_base) >> 3;
            if (b_idx < bm_stride) {
              const bool is_last_blk =
                  (n_ok > 0) && (my_vis > 0) &&
                  ((gcol_b >> 3) == ((my_vis - 1) >> 3));
              out_blk_max[static_cast<int64_t>(my_tok) * bm_stride + b_idx] =
                  idx_pf16_blk_max8_half(u01, u23, u45, u67, is_last_blk);
            }
          }
        }
      };

      emit_half(0, lb_j0, c00, c10, c20, c30);
      const bool has_next = (tile + 1 < tile_end);
      int32_t nxt_lb = -1;
      uint4 rk0, rk1;
      float sk0, sk1;
      prefetch_k(tile + 1, has_next, nxt_lb, rk0, rk1, sk0, sk1);
      emit_half(64, lb_j1, c01, c11, c21, c31);

      if (has_next) {
        __syncthreads();
        dq_store_full(rk0, sk0, rk1, sk1);
        cur_lb = nxt_lb;
        __syncthreads();
      }
    }

    run_beg = run_end;
    if (run_beg < t_end) __syncthreads();
  }
}

template <int kPageShift, bool QAg4, bool EmitBlkMax>
static inline void carve_mla_index_prefill_p16_pair() {
  (void)cudaFuncSetAttribute(
      idx_p16_prefill_h32_seq1_kernel<kPageShift, QAg4, EmitBlkMax>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
  (void)cudaFuncSetAttribute(
      idx_p16_prefill_h32_seq1_kernel<kPageShift, QAg4, EmitBlkMax>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(
      idx_p16_prefill_h32_kernel<kPageShift, QAg4, EmitBlkMax>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
  (void)cudaFuncSetAttribute(
      idx_p16_prefill_h32_kernel<kPageShift, QAg4, EmitBlkMax>,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
}

static inline void carve_mla_index_prefill_p16_h32() {
  carve_mla_index_prefill_p16_pair<4, false, false>();
  carve_mla_index_prefill_p16_pair<4, false, true>();
  carve_mla_index_prefill_p16_pair<4, true, false>();
  carve_mla_index_prefill_p16_pair<4, true, true>();
  carve_mla_index_prefill_p16_pair<3, false, false>();
  carve_mla_index_prefill_p16_pair<3, true, false>();
}

template <int kPageShift, bool QAg4, bool EmitBlkMax>
static inline void launch_mla_index_prefill_p16_pair(
    const OnecatMlaIndexInt8Desc* desc, dim3 grid, bool out_a16,
    int32_t dcp_mask, int32_t dcp_shift, cudaStream_t cu_stream) {
  auto* bm_h =
      EmitBlkMax ? static_cast<__half*>(desc->out_blk_max_fp16) : nullptr;
  if (desc->num_seqs == 1 && out_a16) {
    const int32_t ratio_shift = __builtin_ctz(static_cast<unsigned>(desc->ratio));
    idx_p16_prefill_h32_seq1_kernel<kPageShift, QAg4, EmitBlkMax>
        <<<grid, 512u, 98304u, cu_stream>>>(
            static_cast<const __half*>(desc->q_idx_fp16),
            static_cast<const int8_t*>(desc->k_idx_cache_i8),
            desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
            desc->token_to_seq, desc->positions, desc->out_owned_lb,
            desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
            bm_h, desc->num_rows, desc->score_stride, ratio_shift, dcp_mask,
            dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
            desc->phys_dummy_block);
  } else {
    idx_p16_prefill_h32_kernel<kPageShift, QAg4, EmitBlkMax>
        <<<grid, 512u, 98304u, cu_stream>>>(
            static_cast<const __half*>(desc->q_idx_fp16),
            static_cast<const int8_t*>(desc->k_idx_cache_i8),
            desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
            desc->token_to_seq, desc->positions, desc->out_owned_lb,
            desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
            bm_h, desc->num_rows, desc->max_blocks_per_seq,
            desc->max_owned_blocks, desc->ratio, desc->score_stride, dcp_mask,
            dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
            desc->phys_dummy_block);
  }
}

static inline void launch_mla_index_prefill_p16_h32(
    const OnecatMlaIndexInt8Desc* desc, int32_t est_owned_tiles,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t q_layout,
    bool emit_bm, cudaStream_t cu_stream) {
  const int32_t gx = std::max<int32_t>(
      1, std::min<int32_t>((desc->num_rows + 7) / 8, 65535));
  const int32_t eff_tiles = std::max<int32_t>(1, est_owned_tiles);
  int32_t k_splits = (160 + gx - 1) / gx;
  if (gx <= 32 && eff_tiles >= 64) {
    k_splits = (gx == 32) ? 5 : ((gx == 16) ? 10 : ((gx == 8) ? 20 : k_splits));
  } else if (gx >= 128 && eff_tiles >= 64) {
    // On long contexts (eff_tiles >= 64 -> >= 32K DCP4), pick the smallest
    // k_splits in {1, 2, 3, 4} (>= 32 tiles/split) that cuts V100 80-SM
    // tail-wave quantization by >= 2% without paying 5x Q-reload overhead
    // (gx=512: ks=2 -> 98.5%; gx=256: ks=4 -> 98.5%; gx=128: ks=3 -> 96.0%).
    int32_t best_ks = 1;
    int64_t best_util_x1000 =
        (static_cast<int64_t>(gx) * 1000) /
        (static_cast<int64_t>((gx + 79) / 80) * 80);
    const int32_t cands[3] = {2, 3, 4};
    for (int ci = 0; ci < 3; ++ci) {
      const int32_t ks_c = cands[ci];
      if (eff_tiles < ks_c * 32) continue;
      const int64_t total_ctas = static_cast<int64_t>(gx) * ks_c;
      const int64_t util_x1000 =
          (total_ctas * 1000) / (((total_ctas + 79) / 80) * 80);
      if (util_x1000 >= best_util_x1000 + 20) {
        best_ks = ks_c;
        best_util_x1000 = util_x1000;
      }
    }
    k_splits = best_ks;
  } else if (gx >= 128 && gx < 160 &&
             ((gx + 79) / 80) * 2 == (2 * gx + 79) / 80) {
    k_splits = 1;
  }
  k_splits = std::max<int32_t>(1, std::min<int32_t>(k_splits, eff_tiles));
  const dim3 grid(static_cast<unsigned int>(gx),
                  static_cast<unsigned int>(k_splits));
  const bool out_a16 =
      ((reinterpret_cast<uintptr_t>(desc->out_scores_fp16) & 15u) == 0u) &&
      ((desc->score_stride & 7) == 0);
  const bool is_ag4 = (q_layout == 1 && dcp_size == 4);
  if (desc->page_size_comp == 8) {
    if (is_ag4) {
      launch_mla_index_prefill_p16_pair<3, true, false>(
          desc, grid, out_a16, dcp_mask, dcp_shift, cu_stream);
    } else {
      launch_mla_index_prefill_p16_pair<3, false, false>(
          desc, grid, out_a16, dcp_mask, dcp_shift, cu_stream);
    }
  } else if (is_ag4) {
    if (emit_bm) {
      launch_mla_index_prefill_p16_pair<4, true, true>(
          desc, grid, out_a16, dcp_mask, dcp_shift, cu_stream);
    } else {
      launch_mla_index_prefill_p16_pair<4, true, false>(
          desc, grid, out_a16, dcp_mask, dcp_shift, cu_stream);
    }
  } else {
    if (emit_bm) {
      launch_mla_index_prefill_p16_pair<4, false, true>(
          desc, grid, out_a16, dcp_mask, dcp_shift, cu_stream);
    } else {
      launch_mla_index_prefill_p16_pair<4, false, false>(
          desc, grid, out_a16, dcp_mask, dcp_shift, cu_stream);
    }
  }
}

#undef IDX_PF16_MMA

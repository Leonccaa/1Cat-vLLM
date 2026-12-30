// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Marlin-Grade Small-M NVFP4 QPN2 MoE (M = 1..64)
//   - Single-dequant 11-op lop3+PRMT + bank-free warp-private s_B (ldmatrix.x4)
//   - 2-deep __ldcs software prefetch + 16-row (p0 += 16) TensorCore weight reuse
//   - W2: 4-warp independent 128-col/CTA (ZERO __syncthreads, ZERO SMEM reduce!)
//         for M >= 3, and 4-warp Split-K 32-col/CTA for M <= 2.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

static __device__ __forceinline__ float d16_u4_a(uint4 w_lo, uint4 w_hi,
                                                 uint4 a01, uint4 a23) {
  half2 p = __hmul2(*reinterpret_cast<const half2*>(&w_lo.x),
                    *reinterpret_cast<const half2*>(&a01.x));
  p = __hfma2(*reinterpret_cast<const half2*>(&w_lo.y),
              *reinterpret_cast<const half2*>(&a01.y), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_lo.z),
              *reinterpret_cast<const half2*>(&a01.z), p);
  p = __hfma2(*reinterpret_cast<const half2*>(&w_lo.w),
              *reinterpret_cast<const half2*>(&a01.w), p);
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

// ============================================================================
// 1a. Skinny NVFP4 W13+SwiGLU/GeGLU for M == 1 (256T = 8-warp Split-K, PRMT)
//     At M=1 only top_k=8 experts are active (~128-176 CTAs), so 8 warps/CTA
//     doubles active warps/SM vs 128T!
// ============================================================================
__global__ __launch_bounds__(256, 4) void skinny_nvfp4_w13_m1_sm80_kernel(
    const half* __restrict__ x, const uint2* __restrict__ w13_qcodes,
    const uint8_t* __restrict__ w13_qscales,
    const float* __restrict__ w13_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ inter_slots,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t max_groups,
    float swiglu_limit, OnecatMoeActivation act) {
  constexpr int kWarps = 8;
  __shared__ float s_g[kWarps][32];
  __shared__ float s_u[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t e = __ldg(gids + grp);
  const float gs =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + e) : gscale_host;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t n_tiles_inter = inter_size >> 5;
  const size_t exp_stride =
      static_cast<size_t>(2 * n_tiles_inter) * g16_cnt * 32u;
  const uint2* ec_g = w13_qcodes + static_cast<size_t>(e) * exp_stride +
                      static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint2* ec_u = ec_g + static_cast<size_t>(n_tiles_inter) * g16_cnt * 32u;
  const uint8_t* es_g = w13_qscales + static_cast<size_t>(e) * exp_stride +
                        static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint8_t* es_u = es_g + static_cast<size_t>(n_tiles_inter) * g16_cnt * 32u;

  const int32_t slot = __ldg(perm + p_beg);
  const int32_t tok = slot / top_k;
  const uint4* a_row = reinterpret_cast<const uint4*>(
      x + static_cast<size_t>(tok) * hidden_size);

  float ag = 0.0f, au = 0.0f;
  uint2 qg_c = (warp < g16_cnt) ? __ldcs(ec_g + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint2 qu_c = (warp < g16_cnt) ? __ldcs(ec_u + static_cast<size_t>(warp) * 32u)
                                : make_uint2(0u, 0u);
  uint8_t sg_c = (warp < g16_cnt) ? __ldcs(es_g + static_cast<size_t>(warp) * 32u) : 0u;
  uint8_t su_c = (warp < g16_cnt) ? __ldcs(es_u + static_cast<size_t>(warp) * 32u) : 0u;

  for (int32_t g = warp; g < g16_cnt; g += kWarps) {
    const int32_t gn = g + kWarps;
    uint2 qg_n = make_uint2(0u, 0u), qu_n = make_uint2(0u, 0u);
    uint8_t sg_n = 0u, su_n = 0u;
    if (gn < g16_cnt) {
      const size_t noff = static_cast<size_t>(gn) * 32u;
      qg_n = __ldcs(ec_g + noff);
      qu_n = __ldcs(ec_u + noff);
      sg_n = __ldcs(es_g + noff);
      su_n = __ldcs(es_u + noff);
    }
    const uint4 a01 = __ldg(a_row + g * 2);
    const uint4 a23 = __ldg(a_row + g * 2 + 1);
    const uint32_t scg_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(sg_c);
    const half2 scg = *reinterpret_cast<const half2*>(&scg_u);
    ag += d16_u4_a(onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qg_c.x, scg),
                   onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qg_c.y, scg), a01,
                   a23);
    const uint32_t scu_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(su_c);
    const half2 scu = *reinterpret_cast<const half2*>(&scu_u);
    au += d16_u4_a(onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qu_c.x, scu),
                   onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qu_c.y, scu), a01,
                   a23);
    qg_c = qg_n; sg_c = sg_n; qu_c = qu_n; su_c = su_n;
  }

  s_g[warp][lane] = ag;
  s_u[warp][lane] = au;
  __syncthreads();
  if (warp == 0) {
    const float mult = gs * 128.0f;
    const float gv = (((s_g[0][lane] + s_g[1][lane]) +
                       (s_g[2][lane] + s_g[3][lane])) +
                      ((s_g[4][lane] + s_g[5][lane]) +
                       (s_g[6][lane] + s_g[7][lane]))) *
                     mult;
    const float uv = (((s_u[0][lane] + s_u[1][lane]) +
                       (s_u[2][lane] + s_u[3][lane])) +
                      ((s_u[4][lane] + s_u[5][lane]) +
                       (s_u[6][lane] + s_u[7][lane]))) *
                     mult;
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half(apply_gated_act(gv, uv, swiglu_limit, act));
  }
}

// ============================================================================
// 1b. Skinny NVFP4 W13+SwiGLU/GeGLU for M = 2..64
//     - cnt == 1: 2-deep __ldcs + 11-op PRMT HFMA2
//     - cnt >= 2: 16-row TensorCore (p0 += 16) + single-dequant PRMT into
//       bank-free warp-private s_B (ldmatrix.x4, ZERO __shfl_sync!) + prefetch
// ============================================================================
__global__ __launch_bounds__(128, 6) void skinny_nvfp4_w13_tc_m8_sm80_kernel(
    const half* __restrict__ x, const uint2* __restrict__ w13_qcodes,
    const uint8_t* __restrict__ w13_qscales,
    const float* __restrict__ w13_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ inter_slots,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t max_groups,
    float swiglu_limit, OnecatMoeActivation act) {
  constexpr int kWarps = 4;
  union SmemW13 {
    uint4 b_warp[kWarps][64];  // 4 warps * 32 cols * 2 uint4s = 4,096 B
    float red[kWarps][8][32];  // 4 warps * 8 rows * 32 cols = 4,096 B
  };
  __shared__ __align__(16) SmemW13 smem;

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t e = __ldg(gids + grp);
  const float gs =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + e) : gscale_host;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t n_tiles_inter = inter_size >> 5;
  const size_t exp_stride =
      static_cast<size_t>(2 * n_tiles_inter) * g16_cnt * 32u;
  const uint2* ec_g = w13_qcodes + static_cast<size_t>(e) * exp_stride +
                      static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint2* ec_u = ec_g + static_cast<size_t>(n_tiles_inter) * g16_cnt * 32u;
  const uint8_t* es_g = w13_qscales + static_cast<size_t>(e) * exp_stride +
                        static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint8_t* es_u = es_g + static_cast<size_t>(n_tiles_inter) * g16_cnt * 32u;

  // Fast single-token 2-deep PRMT HFMA2 path when this expert got 1 token
  if (p_end - p_beg == 1) {
    const int32_t slot = __ldg(perm + p_beg);
    const int32_t tok = slot / top_k;
    const uint4* a_row = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(tok) * hidden_size);
    float ag = 0.0f, au = 0.0f;
    uint2 qg_c = (warp < g16_cnt) ? __ldcs(ec_g + static_cast<size_t>(warp) * 32u)
                                  : make_uint2(0u, 0u);
    uint2 qu_c = (warp < g16_cnt) ? __ldcs(ec_u + static_cast<size_t>(warp) * 32u)
                                  : make_uint2(0u, 0u);
    uint8_t sg_c = (warp < g16_cnt) ? __ldcs(es_g + static_cast<size_t>(warp) * 32u) : 0u;
    uint8_t su_c = (warp < g16_cnt) ? __ldcs(es_u + static_cast<size_t>(warp) * 32u) : 0u;
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 qg_n = make_uint2(0u, 0u), qu_n = make_uint2(0u, 0u);
      uint8_t sg_n = 0u, su_n = 0u;
      if (gn < g16_cnt) {
        const size_t no = static_cast<size_t>(gn) * 32u;
        qg_n = __ldcs(ec_g + no);
        qu_n = __ldcs(ec_u + no);
        sg_n = __ldcs(es_g + no);
        su_n = __ldcs(es_u + no);
      }
      const uint4 a01 = __ldg(a_row + g * 2);
      const uint4 a23 = __ldg(a_row + g * 2 + 1);
      const uint32_t scg_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(sg_c);
      const half2 scg = *reinterpret_cast<const half2*>(&scg_u);
      ag += d16_u4_a(onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qg_c.x, scg),
                     onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qg_c.y, scg),
                     a01, a23);
      const uint32_t scu_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(su_c);
      const half2 scu = *reinterpret_cast<const half2*>(&scu_u);
      au += d16_u4_a(onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qu_c.x, scu),
                     onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qu_c.y, scu),
                     a01, a23);
      qg_c = qg_n; sg_c = sg_n; qu_c = qu_n; su_c = su_n;
    }
    smem.red[warp][0][lane] = ag;
    smem.red[warp][1][lane] = au;
    __syncthreads();
    if (warp == 0) {
      const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
      const float mult = gs * 128.0f;
      const float gv = (smem.red[0][0][lane] + smem.red[1][0][lane] +
                        smem.red[2][0][lane] + smem.red[3][0][lane]) *
                       mult;
      const float uv = (smem.red[0][1][lane] + smem.red[1][1][lane] +
                        smem.red[2][1][lane] + smem.red[3][1][lane]) *
                       mult;
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half(apply_gated_act(gv, uv, swiglu_limit, act));
    }
    return;
  }

  // Multi-token path: 16-row TC (p0 += 16) + single-dequant PRMT + ldmatrix.x4
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t c_loc = qpn2_col_from_lane(lane);
  const int32_t st_lo = c_loc * 2 + ((c_loc >> 2) & 1);
  const int32_t st_hi = st_lo ^ 1;
  const int32_t m_idx = lane >> 3;
  const int32_t r8 = lane & 7;
  const int32_t col_b01 = (m_idx >> 1) * 8 + r8;
  const int32_t kh_b = m_idx & 1;
  const uint32_t b_ld01 = onecat::sm80::smem_u32_addr(
      &smem.b_warp[warp][col_b01 * 2 + (kh_b ^ ((col_b01 >> 2) & 1))]);
  const int32_t col_b23 = 16 + col_b01;
  const uint32_t b_ld23 = onecat::sm80::smem_u32_addr(
      &smem.b_warp[warp][col_b23 * 2 + (kh_b ^ ((col_b23 >> 2) & 1))]);

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 16) {
    const int32_t cnt = min(16, p_end - p0);
    const bool r0_ok = (g_id < cnt);
    const bool r1_ok = (g_id + 8 < cnt);
    const int32_t sl0 = r0_ok ? __ldg(perm + p0 + g_id) : 0;
    const int32_t sl1 = r1_ok ? __ldg(perm + p0 + g_id + 8) : 0;
    const half* a_row0 = x + static_cast<size_t>(sl0 / top_k) * hidden_size;
    const half* a_row1 = x + static_cast<size_t>(sl1 / top_k) * hidden_size;

    float cg[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float cu[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    uint2 qg_c = (warp < g16_cnt) ? __ldcs(ec_g + static_cast<size_t>(warp) * 32u)
                                  : make_uint2(0u, 0u);
    uint2 qu_c = (warp < g16_cnt) ? __ldcs(ec_u + static_cast<size_t>(warp) * 32u)
                                  : make_uint2(0u, 0u);
    uint8_t sg_c = (warp < g16_cnt) ? __ldcs(es_g + static_cast<size_t>(warp) * 32u) : 0u;
    uint8_t su_c = (warp < g16_cnt) ? __ldcs(es_u + static_cast<size_t>(warp) * 32u) : 0u;

    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 qg_n = make_uint2(0u, 0u), qu_n = make_uint2(0u, 0u);
      uint8_t sg_n = 0u, su_n = 0u;
      if (gn < g16_cnt) {
        const size_t no = static_cast<size_t>(gn) * 32u;
        qg_n = __ldcs(ec_g + no);
        qu_n = __ldcs(ec_u + no);
        sg_n = __ldcs(es_g + no);
        su_n = __ldcs(es_u + no);
      }

      const int32_t k_off = g * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row0 + k_off + 2 * t_id)) : 0u;
      const uint32_t a1 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row1 + k_off + 2 * t_id)) : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row0 + k_off + 2 * t_id + 8)) : 0u;
      const uint32_t a3 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row1 + k_off + 2 * t_id + 8)) : 0u;

      // Gate: single-dequant PRMT -> warp-private bank-free s_B -> ldmatrix.x4
      const uint32_t scg_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(sg_c);
      const half2 scg = *reinterpret_cast<const half2*>(&scg_u);
      smem.b_warp[warp][st_lo] =
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qg_c.x, scg);
      smem.b_warp[warp][st_hi] =
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qg_c.y, scg);
      __syncwarp();
      {
        const uint4 qb01 = onecat::sm80::ldmatrix_x4<false>(b_ld01);
        const uint4 qb23 = onecat::sm80::ldmatrix_x4<false>(b_ld23);
        onecat::sm80::mma_m16n8k16_f16(cg[0][0], cg[0][1], cg[0][2], cg[0][3],
                                       a0, a1, a2, a3, qb01.x, qb01.y);
        onecat::sm80::mma_m16n8k16_f16(cg[1][0], cg[1][1], cg[1][2], cg[1][3],
                                       a0, a1, a2, a3, qb01.z, qb01.w);
        onecat::sm80::mma_m16n8k16_f16(cg[2][0], cg[2][1], cg[2][2], cg[2][3],
                                       a0, a1, a2, a3, qb23.x, qb23.y);
        onecat::sm80::mma_m16n8k16_f16(cg[3][0], cg[3][1], cg[3][2], cg[3][3],
                                       a0, a1, a2, a3, qb23.z, qb23.w);
      }
      __syncwarp();

      // Up: single-dequant PRMT -> warp-private bank-free s_B -> ldmatrix.x4
      const uint32_t scu_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(su_c);
      const half2 scu = *reinterpret_cast<const half2*>(&scu_u);
      smem.b_warp[warp][st_lo] =
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qu_c.x, scu);
      smem.b_warp[warp][st_hi] =
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(qu_c.y, scu);
      __syncwarp();
      {
        const uint4 qb01 = onecat::sm80::ldmatrix_x4<false>(b_ld01);
        const uint4 qb23 = onecat::sm80::ldmatrix_x4<false>(b_ld23);
        onecat::sm80::mma_m16n8k16_f16(cu[0][0], cu[0][1], cu[0][2], cu[0][3],
                                       a0, a1, a2, a3, qb01.x, qb01.y);
        onecat::sm80::mma_m16n8k16_f16(cu[1][0], cu[1][1], cu[1][2], cu[1][3],
                                       a0, a1, a2, a3, qb01.z, qb01.w);
        onecat::sm80::mma_m16n8k16_f16(cu[2][0], cu[2][1], cu[2][2], cu[2][3],
                                       a0, a1, a2, a3, qb23.x, qb23.y);
        onecat::sm80::mma_m16n8k16_f16(cu[3][0], cu[3][1], cu[3][2], cu[3][3],
                                       a0, a1, a2, a3, qb23.z, qb23.w);
      }
      __syncwarp();
      qg_c = qg_n; sg_c = sg_n; qu_c = qu_n; su_c = su_n;
    }

    const float mult = gs * 128.0f;
    const int32_t col = tile * 32 + lane;
    auto flush_8 = [&]<int kHalf>() {
      constexpr int b = kHalf * 2;
      const int32_t r_off = kHalf * 8;
      const int32_t r_lim = min(8, cnt - r_off);
      if (r_lim <= 0) return;
      __syncthreads();
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        smem.red[warp][g_id][cb * 8 + 2 * t_id] = cg[cb][b];
        smem.red[warp][g_id][cb * 8 + 2 * t_id + 1] = cg[cb][b + 1];
      }
      __syncthreads();
      float gv0 = 0.0f, gv1 = 0.0f;
      if (warp < r_lim) {
        gv0 = (smem.red[0][warp][lane] + smem.red[1][warp][lane] +
               smem.red[2][warp][lane] + smem.red[3][warp][lane]) *
              mult;
      }
      if (warp + 4 < r_lim) {
        gv1 = (smem.red[0][warp + 4][lane] + smem.red[1][warp + 4][lane] +
               smem.red[2][warp + 4][lane] + smem.red[3][warp + 4][lane]) *
              mult;
      }
      __syncthreads();
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        smem.red[warp][g_id][cb * 8 + 2 * t_id] = cu[cb][b];
        smem.red[warp][g_id][cb * 8 + 2 * t_id + 1] = cu[cb][b + 1];
      }
      __syncthreads();
      if (warp < r_lim) {
        const float uv0 = (smem.red[0][warp][lane] + smem.red[1][warp][lane] +
                           smem.red[2][warp][lane] + smem.red[3][warp][lane]) *
                          mult;
        const int32_t sl_out = __ldg(perm + p0 + r_off + warp);
        inter_slots[static_cast<size_t>(sl_out) * inter_size + col] =
            __float2half(apply_gated_act(gv0, uv0, swiglu_limit, act));
      }
      if (warp + 4 < r_lim) {
        const float uv1 =
            (smem.red[0][warp + 4][lane] + smem.red[1][warp + 4][lane] +
             smem.red[2][warp + 4][lane] + smem.red[3][warp + 4][lane]) *
            mult;
        const int32_t sl_out = __ldg(perm + p0 + r_off + warp + 4);
        inter_slots[static_cast<size_t>(sl_out) * inter_size + col] =
            __float2half(apply_gated_act(gv1, uv1, swiglu_limit, act));
      }
    };
    flush_8.template operator()<0>();
    if (cnt > 8) flush_8.template operator()<1>();
    if (p0 + 16 < p_end) __syncthreads();
  }
}

// ============================================================================
// 2a. Skinny NVFP4 W2 Stage 1 for M <= 2 (4 warps Split-K 32-col/CTA, PRMT)
//     Grid: (H / 32, max_groups), Block: 128
// ============================================================================
__global__ __launch_bounds__(128, 8) void skinny_nvfp4_w2_slots_sm80_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales,
    const float* __restrict__ w2_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ ws_slots,
    int32_t hidden_size, int32_t inter_size, int32_t max_groups) {
  constexpr int kWarps = 4;
  union SmemW2 {
    uint4 b_warp[kWarps][64];
    float acc[kWarps][8][32];
  };
  __shared__ __align__(16) SmemW2 smem;

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t e = __ldg(gids + grp);
  const float gs =
      (w2_gscales != nullptr) ? __ldg(w2_gscales + e) : gscale_host;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g16_cnt = inter_size >> 4;
  const int32_t n_tiles = hidden_size >> 5;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * g16_cnt * 32u;
  const uint2* ec = w2_qcodes + static_cast<size_t>(e) * exp_stride +
                    static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint8_t* es = w2_qscales + static_cast<size_t>(e) * exp_stride +
                      static_cast<size_t>(tile) * g16_cnt * 32u + lane;

  if (p_end - p_beg == 1) {
    const int32_t slot = __ldg(perm + p_beg);
    const uint4* ir = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(slot) * inter_size);
    float acc = 0.0f;
    const int32_t g0 = warp;
    const int32_t g1 = warp + kWarps;
    uint2 q0 = (g0 < g16_cnt) ? __ldcs(ec + static_cast<size_t>(g0) * 32u)
                              : make_uint2(0u, 0u);
    uint8_t s0 = (g0 < g16_cnt) ? __ldcs(es + static_cast<size_t>(g0) * 32u) : 0u;
    uint2 q1 = (g1 < g16_cnt) ? __ldcs(ec + static_cast<size_t>(g1) * 32u)
                              : make_uint2(0u, 0u);
    uint8_t s1 = (g1 < g16_cnt) ? __ldcs(es + static_cast<size_t>(g1) * 32u) : 0u;
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t g2 = g + 2 * kWarps;
      uint2 q2 = make_uint2(0u, 0u);
      uint8_t s2 = 0u;
      if (g2 < g16_cnt) {
        const size_t no = static_cast<size_t>(g2) * 32u;
        q2 = __ldcs(ec + no);
        s2 = __ldcs(es + no);
      }
      const uint32_t sc_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(s0);
      const half2 sc = *reinterpret_cast<const half2*>(&sc_u);
      acc += onecat::sm80::dot16_qpn2_u4_row(
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q0.x, sc),
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q0.y, sc), ir + g * 2);
      q0 = q1; s0 = s1; q1 = q2; s1 = s2;
    }
    smem.acc[warp][0][lane] = acc;
    __syncthreads();
    if (warp == 0) {
      const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
      const float v = (smem.acc[0][0][lane] + smem.acc[1][0][lane] +
                       smem.acc[2][0][lane] + smem.acc[3][0][lane]) *
                      (gs * 128.0f);
      ws_slots[static_cast<size_t>(slot) * hidden_size + col] = __float2half(v);
    }
    return;
  }

  // Multi-token Split-K fallback (only reached for M == 2 with shared expert)
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t c_loc = qpn2_col_from_lane(lane);
  const int32_t st_lo = c_loc * 2 + ((c_loc >> 2) & 1);
  const int32_t st_hi = st_lo ^ 1;
  const int32_t m_idx = lane >> 3;
  const int32_t r8 = lane & 7;
  const int32_t col_b01 = (m_idx >> 1) * 8 + r8;
  const int32_t kh_b = m_idx & 1;
  const uint32_t b_ld01 = onecat::sm80::smem_u32_addr(
      &smem.b_warp[warp][col_b01 * 2 + (kh_b ^ ((col_b01 >> 2) & 1))]);
  const int32_t col_b23 = 16 + col_b01;
  const uint32_t b_ld23 = onecat::sm80::smem_u32_addr(
      &smem.b_warp[warp][col_b23 * 2 + (kh_b ^ ((col_b23 >> 2) & 1))]);

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 8) {
    const int32_t cnt = min(8, p_end - p0);
    const bool r_ok = (g_id < cnt);
    const int32_t sl_r = r_ok ? __ldg(perm + p0 + g_id) : 0;
    const half* ir = inter_slots + static_cast<size_t>(sl_r) * inter_size;

    float c[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    uint2 q_c = (warp < g16_cnt) ? __ldcs(ec + static_cast<size_t>(warp) * 32u)
                                 : make_uint2(0u, 0u);
    uint8_t s_c = (warp < g16_cnt) ? __ldcs(es + static_cast<size_t>(warp) * 32u) : 0u;
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 q_n = (gn < g16_cnt) ? __ldcs(ec + static_cast<size_t>(gn) * 32u)
                                 : make_uint2(0u, 0u);
      uint8_t s_n = (gn < g16_cnt) ? __ldcs(es + static_cast<size_t>(gn) * 32u) : 0u;
      const int32_t k_off = g * 16;
      const uint32_t a0 =
          r_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir + k_off + 2 * t_id)) : 0u;
      const uint32_t a2 =
          r_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir + k_off + 2 * t_id + 8)) : 0u;
      const uint32_t sc_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(s_c);
      const half2 sc = *reinterpret_cast<const half2*>(&sc_u);
      smem.b_warp[warp][st_lo] =
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q_c.x, sc);
      smem.b_warp[warp][st_hi] =
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q_c.y, sc);
      __syncwarp();
      const uint4 qb01 = onecat::sm80::ldmatrix_x4<false>(b_ld01);
      const uint4 qb23 = onecat::sm80::ldmatrix_x4<false>(b_ld23);
      float t2 = 0.f, t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(c[0][0], c[0][1], t2, t3, a0, 0u, a2, 0u, qb01.x, qb01.y);
      t2 = 0.f; t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(c[1][0], c[1][1], t2, t3, a0, 0u, a2, 0u, qb01.z, qb01.w);
      t2 = 0.f; t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(c[2][0], c[2][1], t2, t3, a0, 0u, a2, 0u, qb23.x, qb23.y);
      t2 = 0.f; t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(c[3][0], c[3][1], t2, t3, a0, 0u, a2, 0u, qb23.z, qb23.w);
      __syncwarp();
      q_c = q_n; s_c = s_n;
    }
    __syncthreads();
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      smem.acc[warp][g_id][cb * 8 + 2 * t_id] = c[cb][0];
      smem.acc[warp][g_id][cb * 8 + 2 * t_id + 1] = c[cb][1];
    }
    __syncthreads();
    const float mult = gs * 128.0f;
    const int32_t col = tile * 32 + lane;
    for (int32_t r = warp; r < cnt; r += kWarps) {
      const int32_t sl_out = __ldg(perm + p0 + r);
      const float v = (smem.acc[0][r][lane] + smem.acc[1][r][lane] +
                       smem.acc[2][r][lane] + smem.acc[3][r][lane]) *
                      mult;
      ws_slots[static_cast<size_t>(sl_out) * hidden_size + col] = __float2half(v);
    }
    if (p0 + 8 < p_end) __syncthreads();
  }
}

// ============================================================================
// 2a-fast. Zero-Barrier 4-Warp Independent 128-Col/CTA NVFP4 W2 (M >= 3)
//          Each warp owns 1 full 32-col QPN2 tile (ZERO __syncthreads, ZERO
//          SMEM reduction, 4x fewer CTAs, p0 += 16 TC + PRMT + ldmatrix.x4!).
//          Grid: (ceil_div(H / 32, 4), max_groups), Block: 128
// ============================================================================
__global__ __launch_bounds__(128, 8) void skinny_nvfp4_w2_4w_slots_sm80_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales,
    const float* __restrict__ w2_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ ws_slots,
    int32_t hidden_size, int32_t inter_size, int32_t max_groups) {
  __shared__ __align__(16) uint4 s_b[4][64];  // 4 KiB total, warp-private!

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n_tiles = hidden_size >> 5;
  const int32_t tile = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tile >= n_tiles) return;

  const int32_t e = __ldg(gids + grp);
  const float mult =
      ((w2_gscales != nullptr) ? __ldg(w2_gscales + e) : gscale_host) * 128.0f;
  const int32_t g16_cnt = inter_size >> 4;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * g16_cnt * 32u;
  const uint2* ec = w2_qcodes + static_cast<size_t>(e) * exp_stride +
                    static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint8_t* es = w2_qscales + static_cast<size_t>(e) * exp_stride +
                      static_cast<size_t>(tile) * g16_cnt * 32u + lane;

  if (p_end - p_beg == 1) {
    const int32_t slot = __ldg(perm + p_beg);
    const uint4* ir = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(slot) * inter_size);
    float acc = 0.0f;
    uint2 q0 = (0 < g16_cnt) ? __ldcs(ec) : make_uint2(0u, 0u);
    uint8_t s0 = (0 < g16_cnt) ? __ldcs(es) : 0u;
    uint2 q1 = (1 < g16_cnt) ? __ldcs(ec + 32u) : make_uint2(0u, 0u);
    uint8_t s1 = (1 < g16_cnt) ? __ldcs(es + 32u) : 0u;
    for (int32_t g = 0; g < g16_cnt; ++g) {
      const int32_t g2 = g + 2;
      uint2 q2 = make_uint2(0u, 0u);
      uint8_t s2 = 0u;
      if (g2 < g16_cnt) {
        const size_t no = static_cast<size_t>(g2) * 32u;
        q2 = __ldcs(ec + no);
        s2 = __ldcs(es + no);
      }
      const uint32_t sc_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(s0);
      const half2 sc = *reinterpret_cast<const half2*>(&sc_u);
      acc += onecat::sm80::dot16_qpn2_u4_row(
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q0.x, sc),
          onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q0.y, sc), ir + g * 2);
      q0 = q1; s0 = s1; q1 = q2; s1 = s2;
    }
    const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
    ws_slots[static_cast<size_t>(slot) * hidden_size + col] =
        __float2half(acc * mult);
    return;
  }

  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t c_loc = qpn2_col_from_lane(lane);
  const int32_t st_lo = c_loc * 2 + ((c_loc >> 2) & 1);
  const int32_t st_hi = st_lo ^ 1;
  const int32_t m_idx = lane >> 3;
  const int32_t r8 = lane & 7;
  const int32_t col_b01 = (m_idx >> 1) * 8 + r8;
  const int32_t kh_b = m_idx & 1;
  const uint32_t b_ld01 = onecat::sm80::smem_u32_addr(
      &s_b[warp][col_b01 * 2 + (kh_b ^ ((col_b01 >> 2) & 1))]);
  const int32_t col_b23 = 16 + col_b01;
  const uint32_t b_ld23 = onecat::sm80::smem_u32_addr(
      &s_b[warp][col_b23 * 2 + (kh_b ^ ((col_b23 >> 2) & 1))]);

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 16) {
    const int32_t cnt = min(16, p_end - p0);
    const bool r0_ok = (g_id < cnt);
    const bool r1_ok = (g_id + 8 < cnt);
    const int32_t sl0 = r0_ok ? __ldg(perm + p0 + g_id) : 0;
    const int32_t sl1 = r1_ok ? __ldg(perm + p0 + g_id + 8) : 0;
    const half* ir0 = inter_slots + static_cast<size_t>(sl0) * inter_size;
    const half* ir1 = inter_slots + static_cast<size_t>(sl1) * inter_size;

    float c[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint2 q0 = (0 < g16_cnt) ? __ldcs(ec) : make_uint2(0u, 0u);
    uint8_t s0 = (0 < g16_cnt) ? __ldcs(es) : 0u;
    uint2 q1 = (1 < g16_cnt) ? __ldcs(ec + 32u) : make_uint2(0u, 0u);
    uint8_t s1 = (1 < g16_cnt) ? __ldcs(es + 32u) : 0u;

    for (int32_t g = 0; g < g16_cnt; ++g) {
      const int32_t g2 = g + 2;
      uint2 q2 = make_uint2(0u, 0u);
      uint8_t s2 = 0u;
      if (g2 < g16_cnt) {
        const size_t no = static_cast<size_t>(g2) * 32u;
        q2 = __ldcs(ec + no);
        s2 = __ldcs(es + no);
      }
      const int32_t k_off = g * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir0 + k_off + 2 * t_id)) : 0u;
      const uint32_t a1 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir1 + k_off + 2 * t_id)) : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir0 + k_off + 2 * t_id + 8)) : 0u;
      const uint32_t a3 =
          r1_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir1 + k_off + 2 * t_id + 8)) : 0u;

      const uint32_t sc_u = onecat::sm80::fp8_e4m3_to_h2_pow7_fast(s0);
      const half2 sc = *reinterpret_cast<const half2*>(&sc_u);
      s_b[warp][st_lo] = onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q0.x, sc);
      s_b[warp][st_hi] = onecat::sm80::dequant_e2m1x8_qpn2_prmt_u4(q0.y, sc);
      __syncwarp();
      const uint4 qb01 = onecat::sm80::ldmatrix_x4<false>(b_ld01);
      const uint4 qb23 = onecat::sm80::ldmatrix_x4<false>(b_ld23);
      onecat::sm80::mma_m16n8k16_f16(c[0][0], c[0][1], c[0][2], c[0][3],
                                     a0, a1, a2, a3, qb01.x, qb01.y);
      onecat::sm80::mma_m16n8k16_f16(c[1][0], c[1][1], c[1][2], c[1][3],
                                     a0, a1, a2, a3, qb01.z, qb01.w);
      onecat::sm80::mma_m16n8k16_f16(c[2][0], c[2][1], c[2][2], c[2][3],
                                     a0, a1, a2, a3, qb23.x, qb23.y);
      onecat::sm80::mma_m16n8k16_f16(c[3][0], c[3][1], c[3][2], c[3][3],
                                     a0, a1, a2, a3, qb23.z, qb23.w);
      __syncwarp();
      q0 = q1; s0 = s1; q1 = q2; s1 = s2;
    }

    // Direct coalesced half2 store (ZERO SMEM reduction, ZERO __syncthreads!)
    const int32_t col_base = tile * 32 + 2 * t_id;
    if (r0_ok) {
      half* dst0 = ws_slots + static_cast<size_t>(sl0) * hidden_size + col_base;
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        *reinterpret_cast<half2*>(dst0 + cb * 8) =
            __halves2half2(__float2half(c[cb][0] * mult),
                           __float2half(c[cb][1] * mult));
      }
    }
    if (r1_ok) {
      half* dst1 = ws_slots + static_cast<size_t>(sl1) * hidden_size + col_base;
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        *reinterpret_cast<half2*>(dst1 + cb * 8) =
            __halves2half2(__float2half(c[cb][2] * mult),
                           __float2half(c[cb][3] * mult));
      }
    }
  }
}

// ============================================================================
// 2b. Skinny NVFP4 W2 Stage 2: Coalesced TC Shared-Down + Deterministic Reduce
//     Grid: (H / 8, ceil(M / (kM16?16:8))), Block: 256 (8 warps Split-K).
// ============================================================================
template <bool kM16 = false>
__global__ __launch_bounds__(256, 4) void skinny_nvfp4_w2_reduce_shared_sm80_kernel(
    const half* __restrict__ ws_slots, const float* __restrict__ topk_weights,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t top_k) {
  constexpr int kWarps = 8;
  constexpr int kMRows = kM16 ? 16 : 8;
  __shared__ float s_sh[kWarps][kMRows][8];
  __shared__ float s_sg[kMRows];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * kMRows;
  const int32_t m_rem = min(kMRows, num_tokens - m0);
  const int32_t col_base = nt << 3;
  if (col_base >= hidden_size || m_rem <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const bool has_shared = (shared_act != nullptr && shared_down_w != nullptr);

  if (has_shared) {
    if (hidden_x != nullptr && shared_gate_w != nullptr) {
      const int32_t h_vec = hidden_size >> 3;
      const uint4* gw4 = reinterpret_cast<const uint4*>(shared_gate_w);
      for (int32_t r = warp; r < m_rem; r += kWarps) {
        const uint4* x4 = reinterpret_cast<const uint4*>(
            hidden_x + static_cast<size_t>(m0 + r) * hidden_size);
        float gdot = 0.0f;
        for (int32_t i = lane; i < h_vec; i += 32) {
          const uint4 xv = __ldg(x4 + i), wv = __ldg(gw4 + i);
          const half2* xh = reinterpret_cast<const half2*>(&xv);
          const half2* wh = reinterpret_cast<const half2*>(&wv);
          half2 p = __hmul2(xh[0], wh[0]);
          p = __hfma2(xh[1], wh[1], p);
          p = __hfma2(xh[2], wh[2], p);
          p = __hfma2(xh[3], wh[3], p);
          const float2 pf = __half22float2(p);
          gdot += pf.x + pf.y;
        }
        gdot = warp_reduce_sum(gdot);
        if (lane == 0) s_sg[r] = 1.0f / (1.0f + __expf(-gdot));
      }
    } else if (tid < m_rem) {
      s_sg[tid] = 1.0f;
    }

    const bool tok0_ok = (g < m_rem);
    const bool tok1_ok = kM16 && (g + 8 < m_rem);
    const half* sa_r0 =
        shared_act + static_cast<size_t>(m0 + (tok0_ok ? g : 0)) * inter_size;
    const half* sa_r1 =
        shared_act + static_cast<size_t>(m0 + (tok1_ok ? (g + 8) : 0)) * inter_size;
    const half* sw_row = shared_down_w + static_cast<size_t>(col_base + g) * inter_size;
    float sp0 = 0.0f, sp1 = 0.0f, sp2 = 0.0f, sp3 = 0.0f;
    const int32_t ks0 = warp * 16;
    uint32_t b0_cur =
        (ks0 < inter_size) ? __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks0 + t * 2)) : 0u;
    uint32_t b1_cur =
        (ks0 < inter_size) ? __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks0 + t * 2 + 8)) : 0u;
    for (int32_t ks = ks0; ks < inter_size; ks += kWarps * 16) {
      const int32_t kn = ks + kWarps * 16;
      const uint32_t b0_nxt =
          (kn < inter_size)
              ? __ldcs(reinterpret_cast<const uint32_t*>(sw_row + kn + t * 2))
              : 0u;
      const uint32_t b1_nxt =
          (kn < inter_size)
              ? __ldcs(reinterpret_cast<const uint32_t*>(sw_row + kn + t * 2 + 8))
              : 0u;
      const uint32_t a0 =
          tok0_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_r0 + ks + t * 2)) : 0u;
      const uint32_t a2 =
          tok0_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_r0 + ks + t * 2 + 8)) : 0u;
      if constexpr (kM16) {
        const uint32_t a1 =
            tok1_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_r1 + ks + t * 2)) : 0u;
        const uint32_t a3 =
            tok1_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_r1 + ks + t * 2 + 8)) : 0u;
        onecat::sm80::mma_m16n8k16_f16(sp0, sp1, sp2, sp3, a0, a1, a2, a3, b0_cur, b1_cur);
      } else {
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(sp0, sp1, t2, t3, a0, 0u, a2, 0u, b0_cur, b1_cur);
      }
      b0_cur = b0_nxt;
      b1_cur = b1_nxt;
    }
    s_sh[warp][g][2 * t] = sp0;
    s_sh[warp][g][2 * t + 1] = sp1;
    if constexpr (kM16) {
      s_sh[warp][g + 8][2 * t] = sp2;
      s_sh[warp][g + 8][2 * t + 1] = sp3;
    }
    __syncthreads();
  }

  const int32_t r_loc = warp * 8 + g;
  if (warp < (kM16 ? 2 : 1) && r_loc < m_rem) {
    const int32_t tok = m0 + r_loc;
    const int32_t col = col_base + 2 * t;
    float v0 = 0.0f, v1 = 0.0f;
    const int32_t slot0 = tok * top_k;
    for (int32_t ki = 0; ki < top_k; ++ki) {
      const float wt = __ldg(topk_weights + slot0 + ki);
      const half2 sv = *reinterpret_cast<const half2*>(
          ws_slots + static_cast<size_t>(slot0 + ki) * hidden_size + col);
      const float2 sf = __half22float2(sv);
      v0 = fmaf(sf.x, wt, v0);
      v1 = fmaf(sf.y, wt, v1);
    }
    if (has_shared) {
      const float sg = s_sg[r_loc];
      const float sh0 = ((s_sh[0][r_loc][2 * t] + s_sh[1][r_loc][2 * t]) +
                         (s_sh[2][r_loc][2 * t] + s_sh[3][r_loc][2 * t])) +
                        ((s_sh[4][r_loc][2 * t] + s_sh[5][r_loc][2 * t]) +
                         (s_sh[6][r_loc][2 * t] + s_sh[7][r_loc][2 * t]));
      const float sh1 = ((s_sh[0][r_loc][2 * t + 1] + s_sh[1][r_loc][2 * t + 1]) +
                         (s_sh[2][r_loc][2 * t + 1] + s_sh[3][r_loc][2 * t + 1])) +
                        ((s_sh[4][r_loc][2 * t + 1] + s_sh[5][r_loc][2 * t + 1]) +
                         (s_sh[6][r_loc][2 * t + 1] + s_sh[7][r_loc][2 * t + 1]));
      v0 = fmaf(sh0, sg, v0);
      v1 = fmaf(sh1, sg, v1);
    }
    *reinterpret_cast<half2*>(
        output + static_cast<size_t>(tok) * hidden_size + col) =
        __halves2half2(__float2half(v0), __float2half(v1));
  }
}

// ============================================================================
// 2c. Coalesced L2-Resident Weighted Reduce with per_expert_scale + shared_out
//     Grid: (ceil_div(H, 256), M), Block: 128 (each thread handles half2)
// ============================================================================
__global__ __launch_bounds__(128, 8) void moe_nvfp4_w2_reduce_pes_sm80_kernel(
    const half* __restrict__ ws_slots, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, half* __restrict__ output,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col = (static_cast<int32_t>(blockIdx.x) * 128 + threadIdx.x) * 2;
  if (tok >= num_tokens || col >= hidden_size) return;

  float a0 = 0.0f, a1 = 0.0f;
  const int32_t slot0 = tok * top_k;
  for (int32_t ki = 0; ki < top_k; ++ki) {
    float wt = __ldg(topk_weights + slot0 + ki);
    if (per_expert_scale != nullptr && expert_ids != nullptr) {
      wt *= __ldg(per_expert_scale + __ldg(expert_ids + slot0 + ki));
    }
    const half2 v = *reinterpret_cast<const half2*>(
        ws_slots + static_cast<size_t>(slot0 + ki) * hidden_size + col);
    const float2 vf = __half22float2(v);
    a0 = fmaf(vf.x, wt, a0);
    a1 = fmaf(vf.y, wt, a1);
  }
  if (shared_out != nullptr) {
    float sg = 1.0f;
    if (shared_gate_logits != nullptr) {
      const float gl = __half2float(__ldg(shared_gate_logits + tok));
      sg = 1.0f / (1.0f + __expf(-gl));
    }
    const half2 sv = *reinterpret_cast<const half2*>(
        shared_out + static_cast<size_t>(tok) * hidden_size + col);
    const float2 sf = __half22float2(sv);
    a0 = fmaf(sf.x, sg, a0);
    a1 = fmaf(sf.y, sg, a1);
  }
  *reinterpret_cast<half2*>(
      output + static_cast<size_t>(tok) * hidden_size + col) =
      __halves2half2(__float2half(a0), __float2half(a1));
}

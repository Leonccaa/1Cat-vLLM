// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 High-Bandwidth Skinny NVFP4 QPN2 MoE (M = 1..8)
//   - W13: 8-warp 2-deep HFMA2 (M=1) + 4-warp mma.m16n8k16 weight-reuse (M=2..8)
//   - W2 : 512-CTA parallel QPN2 slot compute (HFMA2 M=1 / mma.m16n8k16 M=2..8)
//        + 256-CTA coalesced mma.m16n8k16 shared-down & deterministic FP32 reduce
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

static __device__ __forceinline__ void dequant_qpn2_pair_u32_sk(
    uint32_t qx, uint32_t qy, half2 sc, uint32_t sh, uint32_t& b0,
    uint32_t& b1) {
  const uint32_t vx = qx << sh;
  const uint32_t vy = qy << sh;
  const uint32_t hx = (vx & 0x80008000u) | ((vx >> 3) & 0x0E000E00u);
  const uint32_t hy = (vy & 0x80008000u) | ((vy >> 3) & 0x0E000E00u);
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&hx), sc);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&hy), sc);
  b0 = *reinterpret_cast<const uint32_t*>(&h0);
  b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

// ============================================================================
// 1a. Skinny NVFP4 W13+SwiGLU for M == 1 (8 warps = 256 threads Split-K, 2-deep)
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
  const uint2* ec_u = w13_qcodes + static_cast<size_t>(e) * exp_stride +
                      static_cast<size_t>(tile + n_tiles_inter) * g16_cnt * 32u +
                      lane;
  const uint8_t* es_g = w13_qscales + static_cast<size_t>(e) * exp_stride +
                        static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint8_t* es_u = w13_qscales + static_cast<size_t>(e) * exp_stride +
                        static_cast<size_t>(tile + n_tiles_inter) * g16_cnt * 32u +
                        lane;

  const int32_t slot = __ldg(perm + p_beg);
  const int32_t tok = slot / top_k;
  const uint4* a_row = reinterpret_cast<const uint4*>(
      x + static_cast<size_t>(tok) * hidden_size);

  float ag = 0.0f, au = 0.0f;
  uint2 qg_cur = (warp < g16_cnt) ? __ldcs(ec_g + static_cast<size_t>(warp) * 32u)
                                  : make_uint2(0u, 0u);
  uint2 qu_cur = (warp < g16_cnt) ? __ldcs(ec_u + static_cast<size_t>(warp) * 32u)
                                  : make_uint2(0u, 0u);
  uint8_t sg_cur = (warp < g16_cnt) ? __ldg(es_g + static_cast<size_t>(warp) * 32u) : 0u;
  uint8_t su_cur = (warp < g16_cnt) ? __ldg(es_u + static_cast<size_t>(warp) * 32u) : 0u;

  for (int32_t g = warp; g < g16_cnt; g += kWarps) {
    const int32_t gn = g + kWarps;
    uint2 qg_nxt = (gn < g16_cnt) ? __ldcs(ec_g + static_cast<size_t>(gn) * 32u)
                                  : make_uint2(0u, 0u);
    uint2 qu_nxt = (gn < g16_cnt) ? __ldcs(ec_u + static_cast<size_t>(gn) * 32u)
                                  : make_uint2(0u, 0u);
    uint8_t sg_nxt = (gn < g16_cnt) ? __ldg(es_g + static_cast<size_t>(gn) * 32u) : 0u;
    uint8_t su_nxt = (gn < g16_cnt) ? __ldg(es_u + static_cast<size_t>(gn) * 32u) : 0u;

    ag += dot16_qpn2_nvfp4(qg_cur, sg_cur, a_row + g * 2);
    au += dot16_qpn2_nvfp4(qu_cur, su_cur, a_row + g * 2);
    qg_cur = qg_nxt;
    qu_cur = qu_nxt;
    sg_cur = sg_nxt;
    su_cur = su_nxt;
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
// 1b. Skinny NVFP4 W13+SwiGLU/GeGLU for M = 2..32 (TensorCore weight reuse)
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
  __shared__ float s_g[kWarps][8][32];
  __shared__ float s_u[kWarps][8][32];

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
  const uint2* ec_u = w13_qcodes + static_cast<size_t>(e) * exp_stride +
                      static_cast<size_t>(tile + n_tiles_inter) * g16_cnt * 32u +
                      lane;
  const uint8_t* es_g = w13_qscales + static_cast<size_t>(e) * exp_stride +
                        static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint8_t* es_u = w13_qscales + static_cast<size_t>(e) * exp_stride +
                        static_cast<size_t>(tile + n_tiles_inter) * g16_cnt * 32u +
                        lane;

  // Fast single-token HFMA2 path when this expert only received 1 token
  if (p_end - p_beg == 1) {
    const int32_t slot = __ldg(perm + p_beg);
    const int32_t tok = slot / top_k;
    const uint4* a_row = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(tok) * hidden_size);
    float ag = 0.0f, au = 0.0f;
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const size_t go = static_cast<size_t>(g) * 32u;
      ag += dot16_qpn2_nvfp4(__ldcs(ec_g + go), __ldg(es_g + go), a_row + g * 2);
      au += dot16_qpn2_nvfp4(__ldcs(ec_u + go), __ldg(es_u + go), a_row + g * 2);
    }
    s_g[warp][0][lane] = ag;
    s_u[warp][0][lane] = au;
    __syncthreads();
    if (warp == 0) {
      const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
      const float mult = gs * 128.0f;
      const float gv =
          (s_g[0][0][lane] + s_g[1][0][lane] + s_g[2][0][lane] + s_g[3][0][lane]) *
          mult;
      const float uv =
          (s_u[0][0][lane] + s_u[1][0][lane] + s_u[2][0][lane] + s_u[3][0][lane]) *
          mult;
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half(apply_gated_act(gv, uv, swiglu_limit, act));
    }
    return;
  }

  // Multi-token path: TensorCore mma.m16n8k16 reuses W13 weights across <= 8 tokens!
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 8) {
    const int32_t cnt = min(8, p_end - p0);
    const bool r_ok = (g_id < cnt);
    const int32_t sl_r = r_ok ? __ldg(perm + p0 + g_id) : 0;
    const half* a_row = x + static_cast<size_t>(sl_r / top_k) * hidden_size;

    float cg[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    float cu[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const size_t go = static_cast<size_t>(g) * 32u;
      const uint2 qg = __ldcs(ec_g + go);
      const uint2 qu = __ldcs(ec_u + go);
      const half2 sg_h = fp8_e4m3_to_half2_pow7_dup(__ldg(es_g + go));
      const half2 su_h = fp8_e4m3_to_half2_pow7_dup(__ldg(es_u + go));
      const uint32_t sg_u = *reinterpret_cast<const uint32_t*>(&sg_h);
      const uint32_t su_u = *reinterpret_cast<const uint32_t*>(&su_h);

      const int32_t k_off = g * 16;
      const uint32_t a0 =
          r_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + k_off + 2 * t_id)) : 0u;
      const uint32_t a2 =
          r_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + k_off + 2 * t_id + 8)) : 0u;

#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int sl = onecat::sm70::qpn2_lane_from_col(cb * 8 + g_id);
        const uint32_t qgx = __shfl_sync(0xffffffffu, qg.x, sl);
        const uint32_t qgy = __shfl_sync(0xffffffffu, qg.y, sl);
        const uint32_t sgu = __shfl_sync(0xffffffffu, sg_u, sl);
        uint32_t b0, b1;
        dequant_qpn2_pair_u32_sk(qgx, qgy, *reinterpret_cast<const half2*>(&sgu),
                                 sh, b0, b1);
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(cg[cb][0], cg[cb][1], t2, t3,
                                       a0, 0u, a2, 0u, b0, b1);

        const uint32_t qux = __shfl_sync(0xffffffffu, qu.x, sl);
        const uint32_t quy = __shfl_sync(0xffffffffu, qu.y, sl);
        const uint32_t suu = __shfl_sync(0xffffffffu, su_u, sl);
        dequant_qpn2_pair_u32_sk(qux, quy, *reinterpret_cast<const half2*>(&suu),
                                 sh, b0, b1);
        t2 = 0.f; t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(cu[cb][0], cu[cb][1], t2, t3,
                                       a0, 0u, a2, 0u, b0, b1);
      }
    }

#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      s_g[warp][g_id][cb * 8 + 2 * t_id] = cg[cb][0];
      s_g[warp][g_id][cb * 8 + 2 * t_id + 1] = cg[cb][1];
      s_u[warp][g_id][cb * 8 + 2 * t_id] = cu[cb][0];
      s_u[warp][g_id][cb * 8 + 2 * t_id + 1] = cu[cb][1];
    }
    __syncthreads();

    const float mult = gs * 128.0f;
    const int32_t col = tile * 32 + lane;
    for (int32_t r = warp; r < cnt; r += kWarps) {
      const int32_t sl_out = __ldg(perm + p0 + r);
      const float gv =
          (s_g[0][r][lane] + s_g[1][r][lane] + s_g[2][r][lane] + s_g[3][r][lane]) *
          mult;
      const float uv =
          (s_u[0][r][lane] + s_u[1][r][lane] + s_u[2][r][lane] + s_u[3][r][lane]) *
          mult;
      inter_slots[static_cast<size_t>(sl_out) * inter_size + col] =
          __float2half(apply_gated_act(gv, uv, swiglu_limit, act));
    }
    if (p0 + 8 < p_end) __syncthreads();
  }
}

// ============================================================================
// 2a. Skinny NVFP4 W2 Stage 1 (Parallel 512-CTA Expert Slot Compute -> L2 ws)
//     Grid: (H / 32, max_groups), Block: 128 (4 warps Split-K)
// ============================================================================
__global__ __launch_bounds__(128, 6) void skinny_nvfp4_w2_slots_sm80_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales,
    const float* __restrict__ w2_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ ws_slots,
    int32_t hidden_size, int32_t inter_size, int32_t max_groups) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][8][32];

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
    uint2 q_cur = (warp < g16_cnt) ? __ldcs(ec + static_cast<size_t>(warp) * 32u)
                                   : make_uint2(0u, 0u);
    uint8_t s_cur = (warp < g16_cnt) ? __ldg(es + static_cast<size_t>(warp) * 32u) : 0u;
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 q_nxt = (gn < g16_cnt) ? __ldcs(ec + static_cast<size_t>(gn) * 32u)
                                   : make_uint2(0u, 0u);
      uint8_t s_nxt = (gn < g16_cnt) ? __ldg(es + static_cast<size_t>(gn) * 32u) : 0u;
      acc += dot16_qpn2_nvfp4(q_cur, s_cur, ir + g * 2);
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
    s_acc[warp][0][lane] = acc;
    __syncthreads();
    if (warp == 0) {
      const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
      const float v = (s_acc[0][0][lane] + s_acc[1][0][lane] +
                       s_acc[2][0][lane] + s_acc[3][0][lane]) *
                      (gs * 128.0f);
      ws_slots[static_cast<size_t>(slot) * hidden_size + col] = __float2half(v);
    }
    return;
  }

  // Multi-token TensorCore mma.m16n8k16 path (weight loaded ONCE for <= 8 tokens)
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 8) {
    const int32_t cnt = min(8, p_end - p0);
    const bool r_ok = (g_id < cnt);
    const int32_t sl_r = r_ok ? __ldg(perm + p0 + g_id) : 0;
    const half* ir = inter_slots + static_cast<size_t>(sl_r) * inter_size;

    float c[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const size_t go = static_cast<size_t>(g) * 32u;
      const uint2 q = __ldcs(ec + go);
      const half2 sc_h = fp8_e4m3_to_half2_pow7_dup(__ldg(es + go));
      const uint32_t sc_u = *reinterpret_cast<const uint32_t*>(&sc_h);

      const int32_t k_off = g * 16;
      const uint32_t a0 =
          r_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir + k_off + 2 * t_id)) : 0u;
      const uint32_t a2 =
          r_ok ? __ldg(reinterpret_cast<const uint32_t*>(ir + k_off + 2 * t_id + 8)) : 0u;

#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        const int sl = onecat::sm70::qpn2_lane_from_col(cb * 8 + g_id);
        const uint32_t qx = __shfl_sync(0xffffffffu, q.x, sl);
        const uint32_t qy = __shfl_sync(0xffffffffu, q.y, sl);
        const uint32_t su = __shfl_sync(0xffffffffu, sc_u, sl);
        uint32_t b0, b1;
        dequant_qpn2_pair_u32_sk(qx, qy, *reinterpret_cast<const half2*>(&su),
                                 sh, b0, b1);
        float t2 = 0.f, t3 = 0.f;
        onecat::sm80::mma_m16n8k16_f16(c[cb][0], c[cb][1], t2, t3,
                                       a0, 0u, a2, 0u, b0, b1);
      }
    }

#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
      s_acc[warp][g_id][cb * 8 + 2 * t_id] = c[cb][0];
      s_acc[warp][g_id][cb * 8 + 2 * t_id + 1] = c[cb][1];
    }
    __syncthreads();

    const float mult = gs * 128.0f;
    const int32_t col = tile * 32 + lane;
    for (int32_t r = warp; r < cnt; r += kWarps) {
      const int32_t sl_out = __ldg(perm + p0 + r);
      const float v =
          (s_acc[0][r][lane] + s_acc[1][r][lane] + s_acc[2][r][lane] + s_acc[3][r][lane]) *
          mult;
      ws_slots[static_cast<size_t>(sl_out) * hidden_size + col] = __float2half(v);
    }
    if (p0 + 8 < p_end) __syncthreads();
  }
}

// ============================================================================
// 2b. Skinny NVFP4 W2 Stage 2: Coalesced TC Shared-Down + Deterministic Reduce
//     Grid: (H / 8, ceil(M / 8)), Block: 128 (4 warps Split-K) -> M = 1..512!
// ============================================================================
__global__ __launch_bounds__(128, 8) void skinny_nvfp4_w2_reduce_shared_sm80_kernel(
    const half* __restrict__ ws_slots, const float* __restrict__ topk_weights,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t top_k) {
  __shared__ float s_sh[4][8][8];
  __shared__ float s_sg[8];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t m_rem = min(8, num_tokens - m0);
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
      for (int32_t r = warp; r < m_rem; r += 4) {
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

    const bool tok_ok = (g < m_rem);
    const half* sa_row =
        shared_act + static_cast<size_t>(m0 + (tok_ok ? g : 0)) * inter_size;
    const half* sw_row = shared_down_w + static_cast<size_t>(col_base + g) * inter_size;
    float sp0 = 0.0f, sp1 = 0.0f;
    for (int32_t ks = warp * 16; ks < inter_size; ks += 64) {
      const uint32_t a0 =
          tok_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + ks + t * 2)) : 0u;
      const uint32_t a2 =
          tok_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + ks + t * 2 + 8)) : 0u;
      const uint32_t b0 = __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2));
      const uint32_t b1 = __ldcs(reinterpret_cast<const uint32_t*>(sw_row + ks + t * 2 + 8));
      float t2 = 0.f, t3 = 0.f;
      onecat::sm80::mma_m16n8k16_f16(sp0, sp1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    }
    s_sh[warp][g][2 * t] = sp0;
    s_sh[warp][g][2 * t + 1] = sp1;
    __syncthreads();
  }

  if (warp == 0 && g < m_rem) {
    const int32_t tok = m0 + g;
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
      const float sg = s_sg[g];
      const float sh0 = s_sh[0][g][2 * t] + s_sh[1][g][2 * t] +
                        s_sh[2][g][2 * t] + s_sh[3][g][2 * t];
      const float sh1 = s_sh[0][g][2 * t + 1] + s_sh[1][g][2 * t + 1] +
                        s_sh[2][g][2 * t + 1] + s_sh[3][g][2 * t + 1];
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

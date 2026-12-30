// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Skinny NVFP4 CSR-Planned MoE Kernels
// (M=1 Streaming GDDR6 GEMV + M=2..512 Multi-Slot Transposed m16n8k8 TC W13/W2
//  + Fused Shared-Expert TC Reduction).
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.
#pragma once

// Included inside anonymous namespace of moe_fp4_sm75.cu.

// ============================================================================
// 4a. Transposed m16n8k8 TC Helper: C^T[32, 8] += W_qpn2[32, 16] @ A[8, 16]^T
//     Reads each expert QPN2 weight tile ONCE for up to 8 slots in registers!
// ============================================================================

static __device__ __forceinline__ void skinny_nvfp4_tc8_step16(
    uint2 qv, uint8_t sbv, uint32_t a0, uint32_t a2, uint32_t sh, int sl0,
    int sl1, int sl2, int sl3, float& r00, float& r01, float& r10, float& r11,
    float& r20, float& r21, float& r30, float& r31) {
  auto dec = [&](uint32_t qx, uint32_t qy, uint32_t& b0, uint32_t& b1) {
    const uint32_t vx = qx << sh;
    const uint32_t vy = qy << sh;
    b0 = (vx & 0x80008000u) | ((vx >> 3) & 0x0E000E00u);
    b1 = (vy & 0x80008000u) | ((vy >> 3) & 0x0E000E00u);
  };
  const float sc_f = __half2float(__low2half(fp8_e4m3_to_half2_pow7_dup(sbv)));
  uint32_t w0_k0, w0_k8, w1_k0, w1_k8;

  dec(__shfl_sync(0xffffffffu, qv.x, sl0), __shfl_sync(0xffffffffu, qv.y, sl0),
      w0_k0, w0_k8);
  dec(__shfl_sync(0xffffffffu, qv.x, sl1), __shfl_sync(0xffffffffu, qv.y, sl1),
      w1_k0, w1_k8);
  const float s0 = __shfl_sync(0xffffffffu, sc_f, sl0);
  const float s1 = __shfl_sync(0xffffffffu, sc_f, sl1);
  float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
  onecat::sm75::mma_m16n8k8_pair_f16_f32(t0, t1, t2, t3, w0_k0, w1_k0, w0_k8,
                                         w1_k8, a0, a2);
  r00 = fmaf(t0, s0, r00);
  r01 = fmaf(t1, s0, r01);
  r10 = fmaf(t2, s1, r10);
  r11 = fmaf(t3, s1, r11);

  dec(__shfl_sync(0xffffffffu, qv.x, sl2), __shfl_sync(0xffffffffu, qv.y, sl2),
      w0_k0, w0_k8);
  dec(__shfl_sync(0xffffffffu, qv.x, sl3), __shfl_sync(0xffffffffu, qv.y, sl3),
      w1_k0, w1_k8);
  const float s2 = __shfl_sync(0xffffffffu, sc_f, sl2);
  const float s3 = __shfl_sync(0xffffffffu, sc_f, sl3);
  t0 = 0.f; t1 = 0.f; t2 = 0.f; t3 = 0.f;
  onecat::sm75::mma_m16n8k8_pair_f16_f32(t0, t1, t2, t3, w0_k0, w1_k0, w0_k8,
                                         w1_k8, a0, a2);
  r20 = fmaf(t0, s2, r20);
  r21 = fmaf(t1, s2, r21);
  r30 = fmaf(t2, s3, r30);
  r31 = fmaf(t3, s3, r31);
}

// ============================================================================
// 4b. Skinny NVFP4 CSR-Planned W13 + SwiGLU (8 Warps / 256 Threads)
//     - Single-slot group (cnt == 1, e.g. M=1): 8-warp 256B/warp __ldcs GEMV.
//     - Multi-slot group (cnt >= 2, M=8..512): 8-slot-at-once Transposed
//       m16n8k8 TC -> reads W13 weights ONCE per 8 slots instead of per slot!
// ============================================================================

__global__ __launch_bounds__(256, 2) void skinny_nvfp4_w13_sm75_kernel(
    const half* __restrict__ x, const uint2* __restrict__ w13_qcodes,
    const uint8_t* __restrict__ w13_qscales,
    const float* __restrict__ w13_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ inter_slots,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t max_groups,
    float swiglu_limit) {
  constexpr int kWarps = 8;
  __shared__ float s_red[kWarps][8][33];
  __shared__ int32_t s_slots[8];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t e = __ldg(gids + grp);
  const float gs =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + e) : gscale_host;
  const float mult = gs * 128.0f;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t n_tiles_inter = inter_size >> 5;
  const size_t exp_stride =
      static_cast<size_t>(2 * n_tiles_inter) * g16_cnt * 32u;
  const uint2* ec = w13_qcodes + static_cast<size_t>(e) * exp_stride;
  const uint8_t* es = w13_qscales + static_cast<size_t>(e) * exp_stride;
  const size_t tg = static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const size_t tu =
      static_cast<size_t>(tile + n_tiles_inter) * g16_cnt * 32u + lane;

  if (p_end - p_beg == 1) {
    // Fast 1-slot streaming GDDR6 path (M=1 decode & singleton groups).
    const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
    const int32_t slot = __ldg(perm + p_beg);
    const int32_t tok = slot / top_k;
    const uint4* a_row = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(tok) * hidden_size);
    float ag = 0.0f, au = 0.0f;
    if (warp < g16_cnt) {
      uint2 qg_cur = __ldcs(ec + tg + static_cast<size_t>(warp) * 32u);
      uint2 qu_cur = __ldcs(ec + tu + static_cast<size_t>(warp) * 32u);
      uint8_t sg_cur = __ldg(es + tg + static_cast<size_t>(warp) * 32u);
      uint8_t su_cur = __ldg(es + tu + static_cast<size_t>(warp) * 32u);
      for (int32_t g = warp; g < g16_cnt; g += kWarps) {
        const int32_t gn = g + kWarps;
        const size_t nxt_off = static_cast<size_t>(gn) * 32u;
        uint2 qg_nxt =
            (gn < g16_cnt) ? __ldcs(ec + tg + nxt_off) : make_uint2(0u, 0u);
        uint2 qu_nxt =
            (gn < g16_cnt) ? __ldcs(ec + tu + nxt_off) : make_uint2(0u, 0u);
        uint8_t sg_nxt = (gn < g16_cnt) ? __ldg(es + tg + nxt_off) : 0u;
        uint8_t su_nxt = (gn < g16_cnt) ? __ldg(es + tu + nxt_off) : 0u;
        ag += dot16_qpn2_nvfp4(qg_cur, sg_cur, a_row + g * 2);
        au += dot16_qpn2_nvfp4(qu_cur, su_cur, a_row + g * 2);
        qg_cur = qg_nxt;
        qu_cur = qu_nxt;
        sg_cur = sg_nxt;
        su_cur = su_nxt;
      }
    }
    s_red[warp][0][lane] = ag;
    s_red[warp][1][lane] = au;
    __syncthreads();
    if (warp == 0) {
      const float gv =
          (((s_red[0][0][lane] + s_red[1][0][lane]) +
            (s_red[2][0][lane] + s_red[3][0][lane])) +
           ((s_red[4][0][lane] + s_red[5][0][lane]) +
            (s_red[6][0][lane] + s_red[7][0][lane]))) *
          mult;
      const float uv =
          (((s_red[0][1][lane] + s_red[1][1][lane]) +
            (s_red[2][1][lane] + s_red[3][1][lane])) +
           ((s_red[4][1][lane] + s_red[5][1][lane]) +
            (s_red[6][1][lane] + s_red[7][1][lane]))) *
          mult;
      inter_slots[static_cast<size_t>(slot) * inter_size + col] = __float2half(
          apply_gated_act(gv, uv, swiglu_limit, ONECAT_MOE_ACT_SWIGLU));
    }
    return;
  }

  // Multi-slot path (cnt >= 2): process up to 8 slots per weight read via TC!
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int sl0 = qpn2_lane_from_col(g_id);
  const int sl1 = qpn2_lane_from_col(8 + g_id);
  const int sl2 = qpn2_lane_from_col(16 + g_id);
  const int sl3 = qpn2_lane_from_col(24 + g_id);
  const int32_t col_lin = tile * 32 + lane;

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 8) {
    const int32_t cnt = min(8, p_end - p0);
    if (tid < 8) {
      s_slots[tid] = (tid < cnt) ? __ldg(perm + p0 + tid) : -1;
    }
    __syncthreads();

    const bool r0_ok = (g_id < cnt);
    const int32_t sl_g = r0_ok ? s_slots[g_id] : 0;
    const half* a_r0 =
        x + static_cast<size_t>(r0_ok ? (sl_g / top_k) : 0) * hidden_size;

    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;
    float u00 = 0.f, u01 = 0.f, u10 = 0.f, u11 = 0.f;
    float u20 = 0.f, u21 = 0.f, u30 = 0.f, u31 = 0.f;

    uint2 qg_cur = (warp < g16_cnt)
                       ? __ldcs(ec + tg + static_cast<size_t>(warp) * 32u)
                       : make_uint2(0u, 0u);
    uint8_t sg_cur =
        (warp < g16_cnt) ? __ldg(es + tg + static_cast<size_t>(warp) * 32u) : 0u;

    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t k_off = g * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id))
                : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8))
                : 0u;
      const size_t goff_u = static_cast<size_t>(g) * 32u;
      const uint2 qu = __ldcs(ec + tu + goff_u);
      const uint8_t su = __ldg(es + tu + goff_u);

      skinny_nvfp4_tc8_step16(qg_cur, sg_cur, a0, a2, sh, sl0, sl1, sl2, sl3,
                              c00, c01, c10, c11, c20, c21, c30, c31);
      const int32_t gn = g + kWarps;
      if (gn < g16_cnt) {
        const size_t noff = static_cast<size_t>(gn) * 32u;
        qg_cur = __ldcs(ec + tg + noff);
        sg_cur = __ldg(es + tg + noff);
      }
      skinny_nvfp4_tc8_step16(qu, su, a0, a2, sh, sl0, sl1, sl2, sl3, u00, u01,
                              u10, u11, u20, u21, u30, u31);
    }

    auto scatter8 = [&](float r00, float r01, float r10, float r11, float r20,
                        float r21, float r30, float r31) {
      s_red[warp][2 * t_id][g_id] = r00;
      s_red[warp][2 * t_id + 1][g_id] = r01;
      s_red[warp][2 * t_id][8 + g_id] = r10;
      s_red[warp][2 * t_id + 1][8 + g_id] = r11;
      s_red[warp][2 * t_id][16 + g_id] = r20;
      s_red[warp][2 * t_id + 1][16 + g_id] = r21;
      s_red[warp][2 * t_id][24 + g_id] = r30;
      s_red[warp][2 * t_id + 1][24 + g_id] = r31;
    };

    scatter8(c00, c01, c10, c11, c20, c21, c30, c31);
    __syncthreads();
    float gsum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) gsum += s_red[w][warp][lane];
    __syncthreads();

    scatter8(u00, u01, u10, u11, u20, u21, u30, u31);
    __syncthreads();
    float usum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) usum += s_red[w][warp][lane];

    if (warp < cnt) {
      const int32_t out_sl = s_slots[warp];
      inter_slots[static_cast<size_t>(out_sl) * inter_size + col_lin] =
          __float2half(apply_gated_act(gsum * mult, usum * mult, swiglu_limit,
                                       ONECAT_MOE_ACT_SWIGLU));
    }
    if (p0 + 8 < p_end) __syncthreads();
  }
}

// ============================================================================
// 4c. Skinny NVFP4 CSR-Planned Grouped W2 (4 Warps / 128 Threads)
//     Grid: (H/32, max_groups). Reads each active expert's W2 ONCE per 8 slots
//     (zero redundant weight reads, zero O(S) scan!) -> writes out_slots [S, H].
// ============================================================================

__global__ __launch_bounds__(128, 4) void skinny_nvfp4_w2_grouped_sm75_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales,
    const float* __restrict__ w2_gscales, float gscale_host,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, half* __restrict__ out_slots,
    int32_t hidden_size, int32_t inter_size, int32_t max_groups) {
  constexpr int kWarps = 4;
  __shared__ float s_red[kWarps][8][33];
  __shared__ int32_t s_slots[8];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= max_groups) return;
  const int32_t p_beg = __ldg(goff + grp);
  const int32_t p_end = __ldg(goff + grp + 1);
  if (p_beg >= p_end) return;

  const int32_t e = __ldg(gids + grp);
  const float gs =
      (w2_gscales != nullptr) ? __ldg(w2_gscales + e) : gscale_host;
  const float mult = gs * 128.0f;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g16_cnt = inter_size >> 4;
  const int32_t n_tiles = hidden_size >> 5;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * g16_cnt * 32u;
  const uint2* ec = w2_qcodes + static_cast<size_t>(e) * exp_stride +
                    static_cast<size_t>(tile) * g16_cnt * 32u + lane;
  const uint8_t* es = w2_qscales + static_cast<size_t>(e) * exp_stride +
                      static_cast<size_t>(tile) * g16_cnt * 32u + lane;

  if (p_end - p_beg == 1) {
    const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
    const int32_t slot = __ldg(perm + p_beg);
    const uint4* ir = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(slot) * inter_size);
    float acc = 0.0f;
    if (warp < g16_cnt) {
      uint2 q_cur = __ldcs(ec + static_cast<size_t>(warp) * 32u);
      uint8_t s_cur = __ldg(es + static_cast<size_t>(warp) * 32u);
      for (int32_t g = warp; g < g16_cnt; g += kWarps) {
        const int32_t gn = g + kWarps;
        const size_t noff = static_cast<size_t>(gn) * 32u;
        uint2 q_nxt =
            (gn < g16_cnt) ? __ldcs(ec + noff) : make_uint2(0u, 0u);
        uint8_t s_nxt = (gn < g16_cnt) ? __ldg(es + noff) : 0u;
        acc += dot16_qpn2_nvfp4(q_cur, s_cur, ir + g * 2);
        q_cur = q_nxt;
        s_cur = s_nxt;
      }
    }
    s_red[warp][0][lane] = acc;
    __syncthreads();
    if (warp == 0) {
      const float v = (s_red[0][0][lane] + s_red[1][0][lane] +
                       s_red[2][0][lane] + s_red[3][0][lane]) *
                      mult;
      out_slots[static_cast<size_t>(slot) * hidden_size + col] =
          __float2half(v);
    }
    return;
  }

  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t_id) << 2);
  const int sl0 = qpn2_lane_from_col(g_id);
  const int sl1 = qpn2_lane_from_col(8 + g_id);
  const int sl2 = qpn2_lane_from_col(16 + g_id);
  const int sl3 = qpn2_lane_from_col(24 + g_id);
  const int32_t col_lin = tile * 32 + lane;

  for (int32_t p0 = p_beg; p0 < p_end; p0 += 8) {
    const int32_t cnt = min(8, p_end - p0);
    if (tid < 8) {
      s_slots[tid] = (tid < cnt) ? __ldg(perm + p0 + tid) : -1;
    }
    __syncthreads();

    const bool r0_ok = (g_id < cnt);
    const half* a_r0 =
        inter_slots +
        static_cast<size_t>(r0_ok ? s_slots[g_id] : 0) * inter_size;

    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;

    uint2 q_cur = (warp < g16_cnt)
                      ? __ldcs(ec + static_cast<size_t>(warp) * 32u)
                      : make_uint2(0u, 0u);
    uint8_t s_cur =
        (warp < g16_cnt) ? __ldg(es + static_cast<size_t>(warp) * 32u) : 0u;

    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t k_off = g * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id))
                : 0u;
      const uint32_t a2 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8))
                : 0u;
      const int32_t gn = g + kWarps;
      uint2 q_nxt = make_uint2(0u, 0u);
      uint8_t s_nxt = 0u;
      if (gn < g16_cnt) {
        const size_t noff = static_cast<size_t>(gn) * 32u;
        q_nxt = __ldcs(ec + noff);
        s_nxt = __ldg(es + noff);
      }
      skinny_nvfp4_tc8_step16(q_cur, s_cur, a0, a2, sh, sl0, sl1, sl2, sl3, c00,
                              c01, c10, c11, c20, c21, c30, c31);
      q_cur = q_nxt;
      s_cur = s_nxt;
    }

    s_red[warp][2 * t_id][g_id] = c00;
    s_red[warp][2 * t_id + 1][g_id] = c01;
    s_red[warp][2 * t_id][8 + g_id] = c10;
    s_red[warp][2 * t_id + 1][8 + g_id] = c11;
    s_red[warp][2 * t_id][16 + g_id] = c20;
    s_red[warp][2 * t_id + 1][16 + g_id] = c21;
    s_red[warp][2 * t_id][24 + g_id] = c30;
    s_red[warp][2 * t_id + 1][24 + g_id] = c31;
    __syncthreads();

    for (int32_t r = warp; r < cnt; r += kWarps) {
      const float v = (s_red[0][r][lane] + s_red[1][r][lane] +
                       s_red[2][r][lane] + s_red[3][r][lane]) *
                      mult;
      const int32_t out_sl = s_slots[r];
      out_slots[static_cast<size_t>(out_sl) * hidden_size + col_lin] =
          __float2half(v);
    }
    if (p0 + 8 < p_end) __syncthreads();
  }
}

// ============================================================================
// 4d. Deterministic W2 Slot Reduce + Fused Shared-Expert TC (BM = 8 tokens/CTA)
//     Reads shared_down_w ONCE per 8 tokens via Transposed m16n8k8 TC!
// ============================================================================

__global__ __launch_bounds__(128, 4)
void skinny_nvfp4_w2_reduce_shared_sm75_kernel(
    const half* __restrict__ out_slots, const float* __restrict__ topk_weights,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t top_k) {
  constexpr int kWarps = 4;
  __shared__ float s_red[kWarps][8][33];
  __shared__ float s_sg[8];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t cnt = min(8, num_tokens - m0);
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_id = lane >> 2;
  const int32_t t_id = lane & 3;
  const int32_t col_base = tile * 32;
  const int32_t col = col_base + lane;

  const bool has_shared = (shared_act != nullptr && shared_down_w != nullptr);
  if (has_shared) {
    if (hidden_x != nullptr && shared_gate_w != nullptr) {
      const bool vec8 = ((hidden_size & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(hidden_x) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(shared_gate_w) & 15u) == 0u);
      const int32_t h_vec = hidden_size >> 3;
      const uint4* gw4 = reinterpret_cast<const uint4*>(shared_gate_w);
      for (int32_t r = warp; r < cnt; r += kWarps) {
        const half* xr =
            hidden_x + static_cast<size_t>(m0 + r) * hidden_size;
        float gd = 0.0f;
        if (vec8) {
          const uint4* x4 = reinterpret_cast<const uint4*>(xr);
          for (int32_t i = lane; i < h_vec; i += 32) {
            const uint4 xv = __ldg(x4 + i);
            const uint4 wv = __ldg(gw4 + i);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            const float2 p0 = __half22float2(__hmul2(xh[0], wh[0]));
            const float2 p1 = __half22float2(__hmul2(xh[1], wh[1]));
            const float2 p2 = __half22float2(__hmul2(xh[2], wh[2]));
            const float2 p3 = __half22float2(__hmul2(xh[3], wh[3]));
            gd += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
          }
        } else {
          for (int32_t i = lane; i < hidden_size; i += 32) {
            gd = fmaf(__half2float(__ldg(xr + i)),
                      __half2float(__ldg(shared_gate_w + i)), gd);
          }
        }
        gd = warp_reduce_sum(gd);
        if (lane == 0) s_sg[r] = 1.0f / (1.0f + __expf(-gd));
      }
    } else if (tid < cnt) {
      s_sg[tid] = 1.0f;
    }

    const bool tc_ok =
        (cnt >= 2) && ((inter_size & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(shared_act) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(shared_down_w) & 3u) == 0u);
    if (tc_ok) {
      const bool r0_ok = (g_id < cnt);
      const half* sa_r0 =
          shared_act + static_cast<size_t>(m0 + (r0_ok ? g_id : 0)) * inter_size;
      const half* sw0 =
          shared_down_w + static_cast<size_t>(col_base + g_id) * inter_size;
      const half* sw1 =
          shared_down_w + static_cast<size_t>(col_base + 8 + g_id) * inter_size;
      const half* sw2 =
          shared_down_w + static_cast<size_t>(col_base + 16 + g_id) * inter_size;
      const half* sw3 =
          shared_down_w + static_cast<size_t>(col_base + 24 + g_id) * inter_size;

      float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
      float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;
      for (int32_t ks = warp * 8; ks < inter_size; ks += 32) {
        const int32_t ko = ks + 2 * t_id;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(sa_r0 + ko)) : 0u;
        const uint32_t w0 =
            __ldcs(reinterpret_cast<const uint32_t*>(sw0 + ko));
        const uint32_t w1 =
            __ldcs(reinterpret_cast<const uint32_t*>(sw1 + ko));
        const uint32_t w2 =
            __ldcs(reinterpret_cast<const uint32_t*>(sw2 + ko));
        const uint32_t w3 =
            __ldcs(reinterpret_cast<const uint32_t*>(sw3 + ko));
        onecat::sm75::mma_m16n8k8_f16_f32(c00, c01, c10, c11, w0, w1, a0);
        onecat::sm75::mma_m16n8k8_f16_f32(c20, c21, c30, c31, w2, w3, a0);
      }
      s_red[warp][2 * t_id][g_id] = c00;
      s_red[warp][2 * t_id + 1][g_id] = c01;
      s_red[warp][2 * t_id][8 + g_id] = c10;
      s_red[warp][2 * t_id + 1][8 + g_id] = c11;
      s_red[warp][2 * t_id][16 + g_id] = c20;
      s_red[warp][2 * t_id + 1][16 + g_id] = c21;
      s_red[warp][2 * t_id][24 + g_id] = c30;
      s_red[warp][2 * t_id + 1][24 + g_id] = c31;
    } else {
      const half* sdw = shared_down_w + static_cast<size_t>(col) * inter_size;
      const bool vec8 =
          ((inter_size & 7) == 0) &&
          ((reinterpret_cast<uintptr_t>(shared_act) & 15u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(sdw) & 15u) == 0u);
      const int32_t kv = inter_size >> 3;
      const uint4* w4 = reinterpret_cast<const uint4*>(sdw);
      for (int32_t r = 0; r < cnt; ++r) {
        const half* sa =
            shared_act + static_cast<size_t>(m0 + r) * inter_size;
        float sd = 0.0f;
        if (vec8) {
          const uint4* a4 = reinterpret_cast<const uint4*>(sa);
          for (int32_t i = warp; i < kv; i += kWarps) {
            const uint4 av = __ldg(a4 + i);
            const uint4 wv = ld_global_cs_u4(w4 + i);
            const half2* ah = reinterpret_cast<const half2*>(&av);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            const float2 p0 = __half22float2(__hmul2(ah[0], wh[0]));
            const float2 p1 = __half22float2(__hmul2(ah[1], wh[1]));
            const float2 p2 = __half22float2(__hmul2(ah[2], wh[2]));
            const float2 p3 = __half22float2(__hmul2(ah[3], wh[3]));
            sd += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
          }
        } else {
          for (int32_t i = warp; i < inter_size; i += kWarps) {
            sd = fmaf(__half2float(__ldg(sa + i)), __half2float(__ldg(sdw + i)),
                      sd);
          }
        }
        s_red[warp][r][lane] = sd;
      }
    }
    __syncthreads();
  }

  for (int32_t r = warp; r < cnt; r += kWarps) {
    float val = 0.0f;
    if (has_shared) {
      const float sd = s_red[0][r][lane] + s_red[1][r][lane] +
                       s_red[2][r][lane] + s_red[3][r][lane];
      val = sd * s_sg[r];
    }
    const int32_t tok = m0 + r;
    const int32_t slot0 = tok * top_k;
    for (int32_t ki = 0; ki < top_k; ++ki) {
      const int32_t sl = slot0 + ki;
      const float wt = __ldg(topk_weights + sl);
      const float ov = __half2float(
          __ldg(out_slots + static_cast<size_t>(sl) * hidden_size + col));
      val = fmaf(ov, wt, val);
    }
    output[static_cast<size_t>(tok) * hidden_size + col] = __float2half(val);
  }
}

// Zero-workspace fallback when caller passes workspace == nullptr.
__global__ __launch_bounds__(128, 4) void skinny_nvfp4_w2_sm75_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales,
    const float* __restrict__ w2_gscales, float gscale_host,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size, int32_t top_k,
    int32_t max_groups) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens) return;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const bool col_ok = (col < hidden_size);

  const int32_t g16_cnt = inter_size >> 4;
  const int32_t n_tiles = hidden_size >> 5;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * g16_cnt * 32u;
  const int32_t slot_beg = tok * top_k;
  const int32_t slot_end = slot_beg + top_k;

  float total = 0.0f;
  for (int32_t grp = 0; grp < max_groups; ++grp) {
    const int32_t p_beg = __ldg(goff + grp);
    const int32_t p_end = __ldg(goff + grp + 1);
    if (p_beg >= p_end) continue;
    for (int32_t p = p_beg; p < p_end; ++p) {
      const int32_t slot = __ldg(perm + p);
      if (slot >= slot_beg && slot < slot_end) {
        const int32_t e = __ldg(gids + grp);
        const float wt = __ldg(topk_weights + slot);
        const float gs =
            (w2_gscales != nullptr) ? __ldg(w2_gscales + e) : gscale_host;
        const uint4* ir = reinterpret_cast<const uint4*>(
            inter_slots + static_cast<size_t>(slot) * inter_size);
        const uint2* ec = w2_qcodes + static_cast<size_t>(e) * exp_stride +
                          static_cast<size_t>(tile) * g16_cnt * 32u + lane;
        const uint8_t* es = w2_qscales + static_cast<size_t>(e) * exp_stride +
                            static_cast<size_t>(tile) * g16_cnt * 32u + lane;
        float acc = 0.0f;
        for (int32_t g = warp; col_ok && g < g16_cnt; g += kWarps) {
          acc += dot16_qpn2_nvfp4(__ldcs(ec + static_cast<size_t>(g) * 32u),
                                  __ldg(es + static_cast<size_t>(g) * 32u),
                                  ir + g * 2);
        }
        total = fmaf(acc * (gs * 128.0f), wt, total);
      }
    }
  }

  s_acc[warp][lane] = total;
  __syncthreads();
  if (warp == 0 && col_ok) {
    float val =
        s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane];
    if (shared_act != nullptr && shared_down_w != nullptr) {
      float sg = 1.0f;
      if (hidden_x != nullptr && shared_gate_w != nullptr) {
        const half* xr = hidden_x + static_cast<size_t>(tok) * hidden_size;
        float gd = 0.0f;
        for (int i = lane; i < hidden_size; i += 32) {
          gd = fmaf(__half2float(__ldg(xr + i)),
                    __half2float(__ldg(shared_gate_w + i)), gd);
        }
        sg = 1.0f / (1.0f + __expf(-warp_reduce_sum(gd)));
      }
      const half* sa = shared_act + static_cast<size_t>(tok) * inter_size;
      const half* sdw = shared_down_w + static_cast<size_t>(col) * inter_size;
      float sd = 0.0f;
      for (int i = 0; i < inter_size; ++i) {
        sd = fmaf(__half2float(__ldg(sa + i)), __half2float(__ldg(sdw + i)), sd);
      }
      val = fmaf(sd, sg, val);
    }
    output[static_cast<size_t>(tok) * hidden_size + col] = __float2half(val);
  }
}

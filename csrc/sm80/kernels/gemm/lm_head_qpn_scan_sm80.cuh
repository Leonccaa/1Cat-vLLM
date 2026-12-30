// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 QPN8/QPN4 LM-Head 1-Pass M-Reusing TC Scan & Parallel Reduce.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

constexpr int kLmCtas = 432;  // 4 full waves on 108 A100 SMs (100% occupancy, fits 512T reduce)

// Bitwise int4/int8 -> half2 helpers are defined in lm_head_qpn_sm80.cu above.

template <bool IS_INT4>
__global__ __launch_bounds__(256, IS_INT4 ? 4 : 3) void lm_head_qpn_scan_sm80_kernel(
    const half* __restrict__ input, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_ids, int m, int n, int valid_n, int k, int cand_k) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  __shared__ float s_acc[kWarps][32];
  __shared__ float s_best_v[kMaxTopKCert];
  __shared__ int32_t s_best_i[kMaxTopKCert];

  const int cta = static_cast<int>(blockIdx.x);
  const int mi = static_cast<int>(blockIdx.y);
  if (mi >= m) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_tiles = n >> 5;
  const int groups16 = k >> 4;
  const int groups_sc = IS_INT4 ? (k >> 6) : (k >> 7);
  const uint4* a_row =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(mi) * k);

  if (threadIdx.x < cand_k) {
    s_best_v[threadIdx.x] = -1e30f;
    s_best_i[threadIdx.x] = 0x7fffffff;
  }
  __syncthreads();

  for (int tile = cta; tile < n_tiles; tile += kLmCtas) {
    const int col = tile * 32 + lane;
    const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;
    float acc = 0.0f;
    for (int gb = warp; gb < groups_sc; gb += kWarps) {
      const half2 sc2 = __half2half2(
          __ldg(scales_f16 + static_cast<size_t>(gb) * n + col));
      const int g0 = gb * kSubG;
      if constexpr (IS_INT4) {
        const uint2* cp = static_cast<const uint2*>(codes) + tile_base +
                          static_cast<size_t>(g0) * 32u;
        uint2 q_cur = __ldcs(cp);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint2 q_nxt = (s < 3) ? __ldcs(cp + (s + 1) * 32u) : make_uint2(0u, 0u);
          acc += lm_dot16_i4_scaled_h2(q_cur, sc2, a_row + (g0 + s) * 2);
          q_cur = q_nxt;
        }
      } else {
        const uint4* cp = static_cast<const uint4*>(codes) + tile_base +
                          static_cast<size_t>(g0) * 32u;
        // With the loop fully unrolled ptxas needs more than the 80 registers
        // __launch_bounds__(256, 3) allows and spills 8 B (audit-ptx rejects
        // it). Two groups per step; the summation order is unchanged.
#pragma unroll 2
        for (int s = 0; s < 8; ++s) {
          acc += lm_dot16_i8_scaled_h2(__ldcs(cp + s * 32u), sc2,
                                       a_row + (g0 + s) * 2);
        }
      }
    }
    s_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
      const bool col_ok = col < valid_n;
      float v = col_ok
          ? (((s_acc[0][lane] + s_acc[1][lane]) +
              (s_acc[2][lane] + s_acc[3][lane])) +
             ((s_acc[4][lane] + s_acc[5][lane]) +
              (s_acc[6][lane] + s_acc[7][lane])))
          : -1e30f;
      int32_t id = col_ok ? col : 0x7fffffff;
      const float thresh = s_best_v[cand_k - 1];
      if (__any_sync(0xffffffffu, v > thresh)) {
        const int take = (cand_k < 4) ? cand_k : 4;
        for (int t = 0; t < take; ++t) {
          float bv = v;
          int32_t bi = id;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
              bv = ov;
              bi = oi;
            }
          }
          if (bv <= s_best_v[cand_k - 1]) break;
          if (lane == 0) {
            int pos = cand_k - 1;
            while (pos > 0 && (bv > s_best_v[pos - 1] ||
                               (bv == s_best_v[pos - 1] && bi < s_best_i[pos - 1]))) {
              s_best_v[pos] = s_best_v[pos - 1];
              s_best_i[pos] = s_best_i[pos - 1];
              --pos;
            }
            s_best_v[pos] = bv;
            s_best_i[pos] = bi;
          }
          if (id == bi) v = -1e30f;
        }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x < cand_k) {
    const size_t base =
        (static_cast<size_t>(mi) * kLmCtas + cta) * cand_k + threadIdx.x;
    cta_vals[base] = s_best_v[threadIdx.x];
    cta_ids[base] = s_best_i[threadIdx.x];
  }
}

template <bool IS_INT4>
__global__ __launch_bounds__(256, 4) void lm_head_qpn_scan_tc8_sm80_kernel(
    const half* __restrict__ input, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_ids, int m_chunk, int m_off, int n, int valid_n,
    int k, int cand_k) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  union __align__(16) SmemLmTc8 {
    half s_B[kWarps][32][24];   // 12 KiB -> 4 CTAs/SM, bank-free ldmatrix.x4!
    float s_red[kWarps][8][32]; // 8 KiB
  };
  __shared__ SmemLmTc8 sm;
  __shared__ float s_best_v[8][kMaxTopKCert];
  __shared__ int32_t s_best_i[8][kMaxTopKCert];

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int n_tiles = n >> 5;
  const int groups16 = k >> 4;
  const int groups_sc = IS_INT4 ? (k >> 6) : (k >> 7);
  const bool r0_ok = (g_id < m_chunk);
  const half* a_r0 = input + static_cast<size_t>(m_off + (r0_ok ? g_id : 0)) * k;

  const int b_r_loc = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_loc = ((lane >> 3) & 1) << 3;
  const uint32_t b_ld0 =
      onecat::sm80::smem_u32_addr(&sm.s_B[warp][b_r_loc][b_c_loc]);
  const uint32_t b_ld1 =
      onecat::sm80::smem_u32_addr(&sm.s_B[warp][16 + b_r_loc][b_c_loc]);

  if (warp < m_chunk) {
    for (int j = lane; j < cand_k; j += 32) {
      s_best_v[warp][j] = -1e30f;
      s_best_i[warp][j] = 0x7fffffff;
    }
  }
  __syncthreads();

  for (int tile = cta; tile < n_tiles; tile += kLmCtas) {
    const int col_w = tile * 32 + lane;
    const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;
    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;

    auto load_q8 = [&](int g_idx) -> uint4 {
      return __ldcs(static_cast<const uint4*>(codes) + tile_base +
                    static_cast<size_t>(g_idx) * 32u);
    };
    auto load_q4 = [&](int g_idx) -> uint2 {
      return __ldcs(static_cast<const uint2*>(codes) + tile_base +
                    static_cast<size_t>(g_idx) * 32u);
    };

    if (warp < groups_sc) {
      half2 sc_cur = __half2half2(
          __ldg(scales_f16 + static_cast<size_t>(warp) * n + col_w));
      uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(warp * kSubG);
      uint2 q4_cur = IS_INT4 ? load_q4(warp * kSubG) : make_uint2(0u, 0u);

      for (int gb = warp; gb < groups_sc; gb += kWarps) {
        const int g0 = gb * kSubG;
        const int gb_nxt = gb + kWarps;
        const bool has_nxt_gb = (gb_nxt < groups_sc);
        half2 sc_nxt = has_nxt_gb
            ? __half2half2(__ldg(scales_f16 + static_cast<size_t>(gb_nxt) * n + col_w))
            : sc_cur;

#pragma unroll 1
        for (int s = 0; s < kSubG; ++s) {
          const bool is_last_s = (s + 1 >= kSubG);
          const int g_nxt = is_last_s ? (gb_nxt * kSubG) : (g0 + s + 1);
          const bool do_pf = !is_last_s || has_nxt_gb;
          uint4 q8_nxt = (IS_INT4 || !do_pf) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(g_nxt);
          uint2 q4_nxt = (!IS_INT4 || !do_pf) ? make_uint2(0u, 0u) : load_q4(g_nxt);
          const int k_off = (g0 + s) * 16;
          const uint32_t a0 =
              r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
          const uint32_t a2 =
              r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;

          half* dst = &sm.s_B[warp][lane][0];
          if constexpr (IS_INT4) {
            *reinterpret_cast<uint4*>(dst) = lm_decode_i4_oct_scaled_u4(q4_cur.x, sc_cur);
            *reinterpret_cast<uint4*>(dst + 8) = lm_decode_i4_oct_scaled_u4(q4_cur.y, sc_cur);
          } else {
            uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
            lm_decode_i8_quad_scaled_u32(q8_cur.x, sc_cur, d0, d1);
            lm_decode_i8_quad_scaled_u32(q8_cur.y, sc_cur, d2, d3);
            lm_decode_i8_quad_scaled_u32(q8_cur.z, sc_cur, d4, d5);
            lm_decode_i8_quad_scaled_u32(q8_cur.w, sc_cur, d6, d7);
            *reinterpret_cast<uint4*>(dst) = make_uint4(d0, d1, d2, d3);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(d4, d5, d6, d7);
          }
          __syncwarp();
          const uint4 bv01 = onecat::sm80::ldmatrix_x4<false>(b_ld0);
          const uint4 bv23 = onecat::sm80::ldmatrix_x4<false>(b_ld1);
          float t2 = 0.f, t3 = 0.f;
          onecat::sm80::mma_m16n8k16_f16(c00, c01, t2, t3, a0, 0u, a2, 0u, bv01.x, bv01.y);
          t2 = 0.f; t3 = 0.f;
          onecat::sm80::mma_m16n8k16_f16(c10, c11, t2, t3, a0, 0u, a2, 0u, bv01.z, bv01.w);
          t2 = 0.f; t3 = 0.f;
          onecat::sm80::mma_m16n8k16_f16(c20, c21, t2, t3, a0, 0u, a2, 0u, bv23.x, bv23.y);
          t2 = 0.f; t3 = 0.f;
          onecat::sm80::mma_m16n8k16_f16(c30, c31, t2, t3, a0, 0u, a2, 0u, bv23.z, bv23.w);
          __syncwarp();
          q8_cur = q8_nxt;
          q4_cur = q4_nxt;
        }
        sc_cur = sc_nxt;
      }
    }

    __syncthreads();
    sm.s_red[warp][g_id][2 * t_id] = c00;
    sm.s_red[warp][g_id][2 * t_id + 1] = c01;
    sm.s_red[warp][g_id][8 + 2 * t_id] = c10;
    sm.s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
    sm.s_red[warp][g_id][16 + 2 * t_id] = c20;
    sm.s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
    sm.s_red[warp][g_id][24 + 2 * t_id] = c30;
    sm.s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
    __syncthreads();

    if (warp < m_chunk) {
      const int col_idx = tile * 32 + lane;
      const bool col_ok = col_idx < valid_n;
      float v = col_ok
          ? (((sm.s_red[0][warp][lane] + sm.s_red[1][warp][lane]) +
              (sm.s_red[2][warp][lane] + sm.s_red[3][warp][lane])) +
             ((sm.s_red[4][warp][lane] + sm.s_red[5][warp][lane]) +
              (sm.s_red[6][warp][lane] + sm.s_red[7][warp][lane])))
          : -1e30f;
      int32_t id = col_ok ? col_idx : 0x7fffffff;
      const float thresh = s_best_v[warp][cand_k - 1];
      if (__any_sync(0xffffffffu, v > thresh)) {
        const int take = (cand_k < 4) ? cand_k : 4;
        for (int tt = 0; tt < take; ++tt) {
          float bv = v;
          int32_t bi = id;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
          }
          if (bv <= s_best_v[warp][cand_k - 1]) break;
          if (lane == 0) {
            int pos = cand_k - 1;
            while (pos > 0 && (bv > s_best_v[warp][pos - 1] ||
                               (bv == s_best_v[warp][pos - 1] && bi < s_best_i[warp][pos - 1]))) {
              s_best_v[warp][pos] = s_best_v[warp][pos - 1];
              s_best_i[warp][pos] = s_best_i[warp][pos - 1];
              --pos;
            }
            s_best_v[warp][pos] = bv;
            s_best_i[warp][pos] = bi;
          }
          if (id == bi) v = -1e30f;
        }
      }
    }
    __syncthreads();
  }

  if (warp < m_chunk) {
    for (int j = lane; j < cand_k; j += 32) {
      const size_t base =
          (static_cast<size_t>(m_off + warp) * kLmCtas + cta) * cand_k + j;
      cta_vals[base] = s_best_v[warp][j];
      cta_ids[base] = s_best_i[warp][j];
    }
  }
}

// Cooperative 4-warp (128T) BM=32, BN=32, BK=64 SM80 QPN8/QPN4 LM-head scan
// for M=5..32: eliminates 64-sector L1TEX A-gather stalls via cp.async.cg into
// XOR-swizzled s_A + parallel 4-warp s_B decode + 8x mma.m16n8k16 (ONLY 8 FP32
// accumulators/thread -> 4 CTAs/SM = 432 CTAs in 1.0 FULL WAVE, ~220 us!).
template <bool IS_INT4>
__global__ __launch_bounds__(128, 4) void lm_head_qpn_scan_m32n32_sm80_kernel(
    const half* __restrict__ input, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_ids, int m_chunk, int m_off, int n, int valid_n,
    int k, int cand_k) {
  union __align__(16) SmemLm32 {
    struct {
      uint4 s_A[2][32][8];  // 8 KiB
      uint4 s_B[2][32][8];  // 8 KiB
    } main;
    float s_out[32][32];    // 4 KiB
  };
  __shared__ SmemLm32 sm;
  __shared__ float s_best_v[32][kMaxTopKCert];
  __shared__ int32_t s_best_i[32][kMaxTopKCert];

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int n_tiles = n >> 5;
  const int groups16 = k >> 4;
  const int groups64 = k >> 6;
  const half* a_base = input + static_cast<size_t>(m_off) * k;

  for (int r = warp; r < m_chunk; r += 4) {
    for (int j = lane; j < cand_k; j += 32) {
      s_best_v[r][j] = -1e30f;
      s_best_i[r][j] = 0x7fffffff;
    }
  }
  __syncthreads();

  auto issue_a = [&](int ks, int st) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int v = tid + it * 128;
      const int r_a = v >> 3;
      const int k8_a = v & 7;
      const bool ok = (r_a < m_chunk);
      const half* ap = ok ? (a_base + static_cast<size_t>(r_a) * k + ks * 64 + k8_a * 8) : a_base;
      onecat::sm80::cp_async16_cg_zfill(&sm.main.s_A[st][r_a][k8_a ^ (r_a & 7)], ap, ok);
    }
    onecat::sm80::cp_async_commit();
  };

  for (int tile = cta; tile < n_tiles; tile += kLmCtas) {
    const int col_w = tile * 32 + lane;
    const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;

    auto load_q8 = [&](int ks) -> uint4 {
      return __ldcs(static_cast<const uint4*>(codes) + tile_base +
                    static_cast<size_t>(ks * 4 + warp) * 32u);
    };
    auto load_q4 = [&](int ks) -> uint2 {
      return __ldcs(static_cast<const uint2*>(codes) + tile_base +
                    static_cast<size_t>(ks * 4 + warp) * 32u);
    };
    auto load_sc = [&](int ks) -> half2 {
      const int gb = IS_INT4 ? ks : (ks >> 1);
      return __half2half2(__ldg(scales_f16 + static_cast<size_t>(gb) * n + col_w));
    };
    auto store_b = [&](uint4 q8, uint2 q4, half2 sc, int st) {
      const int k8_0 = warp * 2;
      const int k8_1 = k8_0 + 1;
      if constexpr (IS_INT4) {
        sm.main.s_B[st][lane][k8_0 ^ (lane & 7)] = lm_decode_i4_oct_scaled_u4(q4.x, sc);
        sm.main.s_B[st][lane][k8_1 ^ (lane & 7)] = lm_decode_i4_oct_scaled_u4(q4.y, sc);
      } else {
        uint32_t d0, d1, d2, d3;
        lm_decode_i8_quad_scaled_u32(q8.x, sc, d0, d1);
        lm_decode_i8_quad_scaled_u32(q8.y, sc, d2, d3);
        sm.main.s_B[st][lane][k8_0 ^ (lane & 7)] = make_uint4(d0, d1, d2, d3);
        lm_decode_i8_quad_scaled_u32(q8.z, sc, d0, d1);
        lm_decode_i8_quad_scaled_u32(q8.w, sc, d2, d3);
        sm.main.s_B[st][lane][k8_1 ^ (lane & 7)] = make_uint4(d0, d1, d2, d3);
      }
    };

    float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
    float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;

    issue_a(0, 0);
    uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(0);
    uint2 q4_cur = IS_INT4 ? load_q4(0) : make_uint2(0u, 0u);
    half2 sc_cur = load_sc(0);
    store_b(q8_cur, q4_cur, sc_cur, 0);
    onecat::sm80::cp_async_wait<0>();
    __syncthreads();

    int st = 0;
    for (int ks = 0; ks < groups64; ++ks) {
      const bool has_nxt = (ks + 1 < groups64);
      uint4 q8_nxt = make_uint4(0u, 0u, 0u, 0u);
      uint2 q4_nxt = make_uint2(0u, 0u);
      half2 sc_nxt = sc_cur;
      if (has_nxt) {
        issue_a(ks + 1, st ^ 1);
        if constexpr (IS_INT4) {
          q4_nxt = load_q4(ks + 1);
          sc_nxt = load_sc(ks + 1);
        } else {
          q8_nxt = load_q8(ks + 1);
          if (((ks + 1) & 1) == 0) sc_nxt = load_sc(ks + 1);
        }
      }

#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int a_r = warp_m * 16 + (lane & 15);
        const int a_k8 = kk * 2 + (lane >> 4);
        const uint4 af = onecat::sm80::ldmatrix_x4<false>(
            onecat::sm80::smem_u32_addr(&sm.main.s_A[st][a_r][a_k8 ^ (a_r & 7)]));
        const int b_r = warp_n * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int b_k8 = kk * 2 + ((lane >> 3) & 1);
        const uint4 bf = onecat::sm80::ldmatrix_x4<false>(
            onecat::sm80::smem_u32_addr(&sm.main.s_B[st][b_r][b_k8 ^ (b_r & 7)]));
        onecat::sm80::mma_m16n8k16_f16(c00, c01, c02, c03, af.x, af.y, af.z, af.w, bf.x, bf.y);
        onecat::sm80::mma_m16n8k16_f16(c10, c11, c12, c13, af.x, af.y, af.z, af.w, bf.z, bf.w);
      }

      if (has_nxt) {
        store_b(q8_nxt, q4_nxt, sc_nxt, st ^ 1);
        onecat::sm80::cp_async_wait<0>();
        __syncthreads();
        sc_cur = sc_nxt;
        st ^= 1;
      }
    }

    __syncthreads();
    const int r0 = warp_m * 16 + g_id;
    const int c0 = warp_n * 16 + 2 * t_id;
    sm.s_out[r0][c0] = c00;
    sm.s_out[r0][c0 + 1] = c01;
    sm.s_out[r0][c0 + 8] = c10;
    sm.s_out[r0][c0 + 9] = c11;
    sm.s_out[r0 + 8][c0] = c02;
    sm.s_out[r0 + 8][c0 + 1] = c03;
    sm.s_out[r0 + 8][c0 + 8] = c12;
    sm.s_out[r0 + 8][c0 + 9] = c13;
    __syncthreads();

    const bool col_ok = (col_w < valid_n);
    for (int r = warp; r < m_chunk; r += 4) {
      float v = col_ok ? sm.s_out[r][lane] : -1e30f;
      int32_t id = col_ok ? col_w : 0x7fffffff;
      const float thresh = s_best_v[r][cand_k - 1];
      if (__any_sync(0xffffffffu, v > thresh)) {
        const int take = (cand_k < 4) ? cand_k : 4;
        for (int tt = 0; tt < take; ++tt) {
          float bv = v;
          int32_t bi = id;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
          }
          if (bv <= s_best_v[r][cand_k - 1]) break;
          if (lane == 0) {
            int pos = cand_k - 1;
            while (pos > 0 && (bv > s_best_v[r][pos - 1] ||
                               (bv == s_best_v[r][pos - 1] && bi < s_best_i[r][pos - 1]))) {
              s_best_v[r][pos] = s_best_v[r][pos - 1];
              s_best_i[r][pos] = s_best_i[r][pos - 1];
              --pos;
            }
            s_best_v[r][pos] = bv;
            s_best_i[r][pos] = bi;
          }
          if (id == bi) v = -1e30f;
        }
      }
    }
    __syncthreads();
  }

  for (int r = warp; r < m_chunk; r += 4) {
    for (int j = lane; j < cand_k; j += 32) {
      const size_t base =
          (static_cast<size_t>(m_off + r) * kLmCtas + cta) * cand_k + j;
      cta_vals[base] = s_best_v[r][j];
      cta_ids[base] = s_best_i[r][j];
    }
  }
}

__global__ __launch_bounds__(512, 2) void lm_head_reduce_certify_sm80_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    const int32_t* __restrict__ hot_ids, const float* __restrict__ cta_vals,
    const int32_t* __restrict__ cta_ids, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int k, int vocab_offset, int cand_k,
    int top_k, bool certify_fp16) {
  __shared__ float s_v[kMaxTopKCert], s_cert_v[kMaxTopKCert], s_wv[16];
  __shared__ int32_t s_i[kMaxTopKCert], s_wi[16], s_wt[16], s_win_cta;

  const int mi = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row_off = static_cast<size_t>(mi) * kLmCtas * cand_k;

  // 324-way sorted k-merge in 2 registers/thread (reads only 324 + cand_k items!).
  int pos = 0;
  float cur_v = -1e30f;
  int32_t cur_i = 0x7fffffff;
  if (tid < kLmCtas) {
    const size_t idx = row_off + static_cast<size_t>(tid) * cand_k;
    cur_v = __ldg(cta_vals + idx);
    cur_i = __ldg(cta_ids + idx);
  }

  for (int k_out = 0; k_out < cand_k; ++k_out) {
    float bv = cur_v;
    int32_t bi = cur_i;
    int32_t bt = tid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      const int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bt = ot;
      }
    }
    if (lane == 0) {
      s_wv[warp] = bv;
      s_wi[warp] = bi;
      s_wt[warp] = bt;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = -1e30f;
      int32_t gi = 0x7fffffff;
      int32_t gt = -1;
      for (int w = 0; w < 16; ++w) {
        if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) {
          gv = s_wv[w];
          gi = s_wi[w];
          gt = s_wt[w];
        }
      }
      s_v[k_out] = gv;
      s_i[k_out] = gi;
      s_win_cta = gt;
    }
    __syncthreads();
    if (tid == s_win_cta) {
      ++pos;
      if (pos < cand_k) {
        const size_t idx = row_off + static_cast<size_t>(tid) * cand_k + pos;
        cur_v = __ldg(cta_vals + idx);
        cur_i = __ldg(cta_ids + idx);
      } else {
        cur_v = -1e30f;
        cur_i = 0x7fffffff;
      }
    }
  }

  if (certify_fp16 && fp16_weight != nullptr) {
    const uint4* x4 =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(mi) * k);
    const int k_vec = k >> 3;
    for (int c = warp; c < cand_k; c += 16) {
      const int32_t row_id = s_i[c];
      float exact = -1e30f;
      if (row_id != 0x7fffffff) {
        const uint4* w4 = reinterpret_cast<const uint4*>(
            fp16_weight + static_cast<size_t>(row_id) * k);
        float acc = 0.0f;
        for (int j = lane; j < k_vec; j += 32) {
          const uint4 xv = __ldg(x4 + j);
          const uint4 wv = __ldg(w4 + j);
          const half2* xh = reinterpret_cast<const half2*>(&xv);
          const half2* wh = reinterpret_cast<const half2*>(&wv);
          const float2 p0 = __half22float2(__hmul2(xh[0], wh[0]));
          const float2 p1 = __half22float2(__hmul2(xh[1], wh[1]));
          const float2 p2 = __half22float2(__hmul2(xh[2], wh[2]));
          const float2 p3 = __half22float2(__hmul2(xh[3], wh[3]));
          acc += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        }
        exact = warp_reduce_sum(acc);
      }
      if (lane == 0) s_cert_v[c] = exact;
    }
    __syncthreads();
    if (tid == 0) {
      for (int c = 0; c < cand_k; ++c) s_v[c] = s_cert_v[c];
      for (int a = 1; a < cand_k; ++a) {
        const float kv = s_v[a];
        const int32_t ki = s_i[a];
        int b = a - 1;
        while (b >= 0 && (kv > s_v[b] || (kv == s_v[b] && ki < s_i[b]))) {
          s_v[b + 1] = s_v[b];
          s_i[b + 1] = s_i[b];
          --b;
        }
        s_v[b + 1] = kv;
        s_i[b + 1] = ki;
      }
    }
    __syncthreads();
  }

  if (tid < top_k) {
    const int32_t local_id = s_i[tid];
    const int32_t out_id =
        (hot_ids != nullptr)
            ? ((local_id != 0x7fffffff) ? hot_ids[local_id] : 0)
            : (vocab_offset + local_id);
    out_vals[static_cast<size_t>(mi) * top_k + tid] = s_v[tid];
    out_ids[static_cast<size_t>(mi) * top_k + tid] = out_id;
  }
}

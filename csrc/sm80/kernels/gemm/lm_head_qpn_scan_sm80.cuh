// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 QPN8/QPN4 LM-Head 1-Pass M-Reusing TC Scan & Parallel Reduce.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

constexpr int kLmCtas = 324;  // 3 full waves on 108 A100 SMs (zero tail wave)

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
  __shared__ float s_red[kWarps][8][32];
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

    for (int gb = warp; gb < groups_sc; gb += kWarps) {
      const half2 sc_lane = __half2half2(
          __ldg(scales_f16 + static_cast<size_t>(gb) * n + col_w));
      const uint32_t sc_u_lane = *reinterpret_cast<const uint32_t*>(&sc_lane);
      const uint32_t sc_u0 = __shfl_sync(0xffffffffu, sc_u_lane, 0 * 8 + g_id);
      const uint32_t sc_u1 = __shfl_sync(0xffffffffu, sc_u_lane, 1 * 8 + g_id);
      const uint32_t sc_u2 = __shfl_sync(0xffffffffu, sc_u_lane, 2 * 8 + g_id);
      const uint32_t sc_u3 = __shfl_sync(0xffffffffu, sc_u_lane, 3 * 8 + g_id);
      const half2 sc0 = *reinterpret_cast<const half2*>(&sc_u0);
      const half2 sc1 = *reinterpret_cast<const half2*>(&sc_u1);
      const half2 sc2 = *reinterpret_cast<const half2*>(&sc_u2);
      const half2 sc3 = *reinterpret_cast<const half2*>(&sc_u3);

      const int g0 = gb * kSubG;
      auto load_q8 = [&](int s) -> uint4 {
        return __ldcs(static_cast<const uint4*>(codes) + tile_base +
                      static_cast<size_t>(g0 + s) * 32u);
      };
      auto load_q4 = [&](int s) -> uint2 {
        return __ldcs(static_cast<const uint2*>(codes) + tile_base +
                      static_cast<size_t>(g0 + s) * 32u);
      };

      uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(0);
      uint2 q4_cur = IS_INT4 ? load_q4(0) : make_uint2(0u, 0u);

#pragma unroll
      for (int s = 0; s < kSubG; ++s) {
        uint4 q8_nxt = (IS_INT4 || s + 1 >= kSubG) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(s + 1);
        uint2 q4_nxt = (!IS_INT4 || s + 1 >= kSubG) ? make_uint2(0u, 0u) : load_q4(s + 1);
        const int k_off = (g0 + s) * 16;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id)) : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8)) : 0u;

        auto step_cb = [&](int cb, half2 sc_cb, float& r0, float& r1) {
          const int src = cb * 8 + g_id;
          half2 b0h, b1h;
          if constexpr (IS_INT4) {
            const uint32_t wl = __shfl_sync(0xffffffffu, q4_cur.x, src) >> (t_id * 8);
            const uint32_t wh = __shfl_sync(0xffffffffu, q4_cur.y, src) >> (t_id * 8);
            b0h = __hmul2(lm_decode_i4_byte_h2(wl), sc_cb);
            b1h = __hmul2(lm_decode_i4_byte_h2(wh), sc_cb);
          } else {
            const uint32_t qx = __shfl_sync(0xffffffffu, q8_cur.x, src);
            const uint32_t qy = __shfl_sync(0xffffffffu, q8_cur.y, src);
            const uint32_t qz = __shfl_sync(0xffffffffu, q8_cur.z, src);
            const uint32_t qw = __shfl_sync(0xffffffffu, q8_cur.w, src);
            const uint32_t wl = ((t_id < 2) ? qx : qy) >> ((t_id & 1) * 16);
            const uint32_t wh = ((t_id < 2) ? qz : qw) >> ((t_id & 1) * 16);
            b0h = __hmul2(lm_decode_i8_pair_h2(wl), sc_cb);
            b1h = __hmul2(lm_decode_i8_pair_h2(wh), sc_cb);
          }
          float t2 = 0.f, t3 = 0.f;
          onecat::sm80::mma_m16n8k16_f16(r0, r1, t2, t3, a0, 0u, a2, 0u,
                                         *reinterpret_cast<const uint32_t*>(&b0h),
                                         *reinterpret_cast<const uint32_t*>(&b1h));
        };
        step_cb(0, sc0, c00, c01);
        step_cb(1, sc1, c10, c11);
        step_cb(2, sc2, c20, c21);
        step_cb(3, sc3, c30, c31);
        q8_cur = q8_nxt;
        q4_cur = q4_nxt;
      }
    }

    s_red[warp][g_id][2 * t_id] = c00;
    s_red[warp][g_id][2 * t_id + 1] = c01;
    s_red[warp][g_id][8 + 2 * t_id] = c10;
    s_red[warp][g_id][8 + 2 * t_id + 1] = c11;
    s_red[warp][g_id][16 + 2 * t_id] = c20;
    s_red[warp][g_id][16 + 2 * t_id + 1] = c21;
    s_red[warp][g_id][24 + 2 * t_id] = c30;
    s_red[warp][g_id][24 + 2 * t_id + 1] = c31;
    __syncthreads();

    if (warp < m_chunk) {
      const int col_idx = tile * 32 + lane;
      const bool col_ok = col_idx < valid_n;
      float v = col_ok
          ? (((s_red[0][warp][lane] + s_red[1][warp][lane]) +
              (s_red[2][warp][lane] + s_red[3][warp][lane])) +
             ((s_red[4][warp][lane] + s_red[5][warp][lane]) +
              (s_red[6][warp][lane] + s_red[7][warp][lane])))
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
            if (ov > bv || (ov == bv && oi < bi)) {
              bv = ov;
              bi = oi;
            }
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

// Multi-M-tile (16 or 32 rows in ONE single pass over the 254 MB QPN8/QPN4 vocab!)
// Uses full m=16 mma.m16n8k16 (a0,a1,a2,a3); reuses 16 KiB s_red across mt tiles
// so total SMEM is only 24 KiB (4 CTAs/SM -> 3x-4x faster lm_head at C=4/8 MTP/DFlash2!).
template <bool IS_INT4, int kMt>
__global__ __launch_bounds__(256, 3) void lm_head_qpn_scan_tcmt_sm80_kernel(
    const half* __restrict__ input, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_ids, int m_chunk, int m_off, int n, int valid_n,
    int k, int cand_k) {
  constexpr int kWarps = 8;
  constexpr int kSubG = IS_INT4 ? 4 : 8;
  constexpr int kMaxRows = kMt * 16;
  __shared__ float s_red[kWarps][16][32];
  __shared__ float s_best_v[kMaxRows][kMaxTopKCert];
  __shared__ int32_t s_best_i[kMaxRows][kMaxTopKCert];

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int n_tiles = n >> 5;
  const int groups16 = k >> 4;
  const int groups_sc = IS_INT4 ? (k >> 6) : (k >> 7);

  bool r0_ok[kMt], r1_ok[kMt];
  const half* a_r0[kMt];
  const half* a_r1[kMt];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int row0 = mt * 16 + g_id;
    const int row1 = row0 + 8;
    r0_ok[mt] = (row0 < m_chunk);
    r1_ok[mt] = (row1 < m_chunk);
    a_r0[mt] = input + static_cast<size_t>(m_off + (r0_ok[mt] ? row0 : 0)) * k;
    a_r1[mt] = input + static_cast<size_t>(m_off + (r1_ok[mt] ? row1 : 0)) * k;
  }

  for (int r = warp; r < m_chunk; r += kWarps) {
    for (int j = lane; j < cand_k; j += 32) {
      s_best_v[r][j] = -1e30f;
      s_best_i[r][j] = 0x7fffffff;
    }
  }
  __syncthreads();

  for (int tile = cta; tile < n_tiles; tile += kLmCtas) {
    const int col_w = tile * 32 + lane;
    const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;

    float c[kMt][4][4];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        c[mt][cb][0] = 0.f; c[mt][cb][1] = 0.f;
        c[mt][cb][2] = 0.f; c[mt][cb][3] = 0.f;
      }
    }

    for (int gb = warp; gb < groups_sc; gb += kWarps) {
      const half2 sc_lane = __half2half2(
          __ldg(scales_f16 + static_cast<size_t>(gb) * n + col_w));
      const uint32_t sc_u_lane = *reinterpret_cast<const uint32_t*>(&sc_lane);
      const uint32_t sc_u0 = __shfl_sync(0xffffffffu, sc_u_lane, 0 * 8 + g_id);
      const uint32_t sc_u1 = __shfl_sync(0xffffffffu, sc_u_lane, 1 * 8 + g_id);
      const uint32_t sc_u2 = __shfl_sync(0xffffffffu, sc_u_lane, 2 * 8 + g_id);
      const uint32_t sc_u3 = __shfl_sync(0xffffffffu, sc_u_lane, 3 * 8 + g_id);
      const half2 sc_cb_arr[4] = {
          *reinterpret_cast<const half2*>(&sc_u0),
          *reinterpret_cast<const half2*>(&sc_u1),
          *reinterpret_cast<const half2*>(&sc_u2),
          *reinterpret_cast<const half2*>(&sc_u3),
      };

      const int g0 = gb * kSubG;
      auto load_q8 = [&](int s) -> uint4 {
        return __ldcs(static_cast<const uint4*>(codes) + tile_base +
                      static_cast<size_t>(g0 + s) * 32u);
      };
      auto load_q4 = [&](int s) -> uint2 {
        return __ldcs(static_cast<const uint2*>(codes) + tile_base +
                      static_cast<size_t>(g0 + s) * 32u);
      };

      uint4 q8_cur = IS_INT4 ? make_uint4(0u, 0u, 0u, 0u) : load_q8(0);
      uint2 q4_cur = IS_INT4 ? load_q4(0) : make_uint2(0u, 0u);

#pragma unroll 1
      for (int s = 0; s < kSubG; ++s) {
        uint4 q8_nxt = (IS_INT4 || s + 1 >= kSubG) ? make_uint4(0u, 0u, 0u, 0u) : load_q8(s + 1);
        uint2 q4_nxt = (!IS_INT4 || s + 1 >= kSubG) ? make_uint2(0u, 0u) : load_q4(s + 1);
        const int k_off = (g0 + s) * 16;

        uint32_t a0[kMt], a1[kMt], a2[kMt], a3[kMt];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          a0[mt] = r0_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r0[mt] + k_off + 2 * t_id)) : 0u;
          a1[mt] = r1_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r1[mt] + k_off + 2 * t_id)) : 0u;
          a2[mt] = r0_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r0[mt] + k_off + 2 * t_id + 8)) : 0u;
          a3[mt] = r1_ok[mt] ? __ldg(reinterpret_cast<const uint32_t*>(a_r1[mt] + k_off + 2 * t_id + 8)) : 0u;
        }

#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
          const int src = cb * 8 + g_id;
          half2 b0h, b1h;
          if constexpr (IS_INT4) {
            const uint32_t wl = __shfl_sync(0xffffffffu, q4_cur.x, src) >> (t_id * 8);
            const uint32_t wh = __shfl_sync(0xffffffffu, q4_cur.y, src) >> (t_id * 8);
            b0h = __hmul2(lm_decode_i4_byte_h2(wl), sc_cb_arr[cb]);
            b1h = __hmul2(lm_decode_i4_byte_h2(wh), sc_cb_arr[cb]);
          } else {
            const uint32_t qx = __shfl_sync(0xffffffffu, q8_cur.x, src);
            const uint32_t qy = __shfl_sync(0xffffffffu, q8_cur.y, src);
            const uint32_t qz = __shfl_sync(0xffffffffu, q8_cur.z, src);
            const uint32_t qw = __shfl_sync(0xffffffffu, q8_cur.w, src);
            const uint32_t wl = ((t_id < 2) ? qx : qy) >> ((t_id & 1) * 16);
            const uint32_t wh = ((t_id < 2) ? qz : qw) >> ((t_id & 1) * 16);
            b0h = __hmul2(lm_decode_i8_pair_h2(wl), sc_cb_arr[cb]);
            b1h = __hmul2(lm_decode_i8_pair_h2(wh), sc_cb_arr[cb]);
          }
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b0h);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b1h);
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            onecat::sm80::mma_m16n8k16_f16(
                c[mt][cb][0], c[mt][cb][1], c[mt][cb][2], c[mt][cb][3],
                a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
          }
        }
        q8_cur = q8_nxt;
        q4_cur = q4_nxt;
      }
    }

    const int col_idx = tile * 32 + lane;
    const bool col_ok = col_idx < valid_n;
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      if (mt * 16 >= m_chunk) break;
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        s_red[warp][g_id][cb * 8 + 2 * t_id] = c[mt][cb][0];
        s_red[warp][g_id][cb * 8 + 2 * t_id + 1] = c[mt][cb][1];
        s_red[warp][g_id + 8][cb * 8 + 2 * t_id] = c[mt][cb][2];
        s_red[warp][g_id + 8][cb * 8 + 2 * t_id + 1] = c[mt][cb][3];
      }
      __syncthreads();

#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int r_loc = warp + pass * 8;
        const int r_row = mt * 16 + r_loc;
        if (r_row < m_chunk) {
          float v = col_ok
              ? (((s_red[0][r_loc][lane] + s_red[1][r_loc][lane]) +
                  (s_red[2][r_loc][lane] + s_red[3][r_loc][lane])) +
                 ((s_red[4][r_loc][lane] + s_red[5][r_loc][lane]) +
                  (s_red[6][r_loc][lane] + s_red[7][r_loc][lane])))
              : -1e30f;
          int32_t id = col_ok ? col_idx : 0x7fffffff;
          const float thresh = s_best_v[r_row][cand_k - 1];
          if (__any_sync(0xffffffffu, v > thresh)) {
            const int take = (cand_k < 4) ? cand_k : 4;
            for (int tt = 0; tt < take; ++tt) {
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
              if (bv <= s_best_v[r_row][cand_k - 1]) break;
              if (lane == 0) {
                int pos = cand_k - 1;
                while (pos > 0 && (bv > s_best_v[r_row][pos - 1] ||
                                   (bv == s_best_v[r_row][pos - 1] && bi < s_best_i[r_row][pos - 1]))) {
                  s_best_v[r_row][pos] = s_best_v[r_row][pos - 1];
                  s_best_i[r_row][pos] = s_best_i[r_row][pos - 1];
                  --pos;
                }
                s_best_v[r_row][pos] = bv;
                s_best_i[r_row][pos] = bi;
              }
              if (id == bi) v = -1e30f;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  for (int r = warp; r < m_chunk; r += kWarps) {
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

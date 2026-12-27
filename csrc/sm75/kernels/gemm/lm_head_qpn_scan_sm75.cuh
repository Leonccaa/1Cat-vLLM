// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 QPN8/QPN4 LM-Head 1-Pass M-Reusing TC Scan & Parallel Reduce.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.
#pragma once

// 204 = 3 * 68 SMs (exact 3-wave fill on RTX 2080 Ti; < 256 for 1-pass k-merge).
constexpr int kLmCtasSm75 = 204;

static __device__ __forceinline__ half2 lm_decode_i4_byte_h2(uint32_t b8) {
  const uint32_t u = (b8 & 0x0Fu) | ((b8 & 0xF0u) << 12) | 0x64006400u;
  const uint32_t c = 0x64086408u;  // half2(1032.0, 1032.0) -> exact (nib - 8)
  return __hsub2(*reinterpret_cast<const half2*>(&u),
                 *reinterpret_cast<const half2*>(&c));
}

static __device__ __forceinline__ half2 lm_decode_i8_pair_h2(uint32_t b16) {
  const uint32_t x = b16 ^ 0x8080u;  // signed int8 -> unsigned [0..255]
  const uint32_t u = (x & 0xFFu) | ((x & 0xFF00u) << 8) | 0x64006400u;
  const uint32_t c = 0x64806480u;  // half2(1152.0, 1152.0) -> exact [-128..127]
  return __hsub2(*reinterpret_cast<const half2*>(&u),
                 *reinterpret_cast<const half2*>(&c));
}

static __device__ __forceinline__ float lm_dot16_i4_scaled_h2(
    uint2 q, half2 sc2, const uint4* __restrict__ ap) {
  const uint4 a01 = __ldg(ap);
  const uint4 a23 = __ldg(ap + 1);
  half2 p0 = __hmul2(__hmul2(lm_decode_i4_byte_h2(q.x), sc2),
                     *reinterpret_cast<const half2*>(&a01.x));
  p0 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.x >> 8), sc2),
               *reinterpret_cast<const half2*>(&a01.y), p0);
  p0 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.x >> 16), sc2),
               *reinterpret_cast<const half2*>(&a01.z), p0);
  p0 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.x >> 24), sc2),
               *reinterpret_cast<const half2*>(&a01.w), p0);
  half2 p1 = __hmul2(__hmul2(lm_decode_i4_byte_h2(q.y), sc2),
                     *reinterpret_cast<const half2*>(&a23.x));
  p1 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.y >> 8), sc2),
               *reinterpret_cast<const half2*>(&a23.y), p1);
  p1 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.y >> 16), sc2),
               *reinterpret_cast<const half2*>(&a23.z), p1);
  p1 = __hfma2(__hmul2(lm_decode_i4_byte_h2(q.y >> 24), sc2),
               *reinterpret_cast<const half2*>(&a23.w), p1);
  const float2 f0 = __half22float2(p0);
  const float2 f1 = __half22float2(p1);
  return (f0.x + f0.y) + (f1.x + f1.y);
}

static __device__ __forceinline__ float lm_dot16_i8_scaled_h2(
    uint4 q, half2 sc2, const uint4* __restrict__ ap) {
  float sum = 0.0f;
  {
    const uint4 a01 = __ldg(ap);
    half2 p0 = __hmul2(__hmul2(lm_decode_i8_pair_h2(q.x), sc2),
                       *reinterpret_cast<const half2*>(&a01.x));
    p0 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.x >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a01.y), p0);
    p0 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.y), sc2),
                 *reinterpret_cast<const half2*>(&a01.z), p0);
    p0 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.y >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a01.w), p0);
    const float2 f0 = __half22float2(p0);
    sum += f0.x + f0.y;
  }
  {
    const uint4 a23 = __ldg(ap + 1);
    half2 p1 = __hmul2(__hmul2(lm_decode_i8_pair_h2(q.z), sc2),
                       *reinterpret_cast<const half2*>(&a23.x));
    p1 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.z >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a23.y), p1);
    p1 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.w), sc2),
                 *reinterpret_cast<const half2*>(&a23.z), p1);
    p1 = __hfma2(__hmul2(lm_decode_i8_pair_h2(q.w >> 16), sc2),
                 *reinterpret_cast<const half2*>(&a23.w), p1);
    const float2 f1 = __half22float2(p1);
    sum += f1.x + f1.y;
  }
  return sum;
}

template <bool IS_INT4>
__global__ __launch_bounds__(256, IS_INT4 ? 3 : 2)
void lm_head_qpn_scan_sm75_kernel(
    const half* __restrict__ input, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_ids, int m, int n, int valid_n, int k,
    int cand_k) {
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

  for (int tile = cta; tile < n_tiles; tile += kLmCtasSm75) {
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
          const uint2 q_nxt =
              (s < 3) ? __ldcs(cp + (s + 1) * 32u) : make_uint2(0u, 0u);
          acc += lm_dot16_i4_scaled_h2(q_cur, sc2, a_row + (g0 + s) * 2);
          q_cur = q_nxt;
        }
      } else {
        const uint4* cp = static_cast<const uint4*>(codes) + tile_base +
                          static_cast<size_t>(g0) * 32u;
        // Two groups in flight avoids holding live uint4 prefetch registers so
        // ptxas keeps registers low with strictly zero stack spill (lmem == 0B).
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
      float v = col_ok ? (((s_acc[0][lane] + s_acc[1][lane]) +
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
            while (pos > 0 &&
                   (bv > s_best_v[pos - 1] ||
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
        (static_cast<size_t>(mi) * kLmCtasSm75 + cta) * cand_k + threadIdx.x;
    cta_vals[base] = s_best_v[threadIdx.x];
    cta_ids[base] = s_best_i[threadIdx.x];
  }
}

template <bool IS_INT4>
__global__ __launch_bounds__(256, 2) void lm_head_qpn_scan_tc8_sm75_kernel(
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
  const half* a_r0 =
      input + static_cast<size_t>(m_off + (r0_ok ? g_id : 0)) * k;

  if (warp < m_chunk) {
    for (int j = lane; j < cand_k; j += 32) {
      s_best_v[warp][j] = -1e30f;
      s_best_i[warp][j] = 0x7fffffff;
    }
  }
  __syncthreads();

  for (int tile = cta; tile < n_tiles; tile += kLmCtasSm75) {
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
#pragma unroll 2
      for (int s = 0; s < kSubG; ++s) {
        const size_t goff = tile_base + static_cast<size_t>(g0 + s) * 32u;
        uint4 q8_cur = make_uint4(0u, 0u, 0u, 0u);
        uint2 q4_cur = make_uint2(0u, 0u);
        if constexpr (IS_INT4) {
          q4_cur = __ldcs(static_cast<const uint2*>(codes) + goff);
        } else {
          q8_cur = __ldcs(static_cast<const uint4*>(codes) + goff);
        }
        const int k_off = (g0 + s) * 16;
        const uint32_t a0 =
            r0_ok
                ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id))
                : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off +
                                                            2 * t_id + 8))
                  : 0u;

        auto step_cb = [&](int cb, half2 sc_cb, float& r0, float& r1) {
          const int src = cb * 8 + g_id;
          half2 b0h, b1h;
          if constexpr (IS_INT4) {
            const uint32_t wl =
                __shfl_sync(0xffffffffu, q4_cur.x, src) >> (t_id * 8);
            const uint32_t wh =
                __shfl_sync(0xffffffffu, q4_cur.y, src) >> (t_id * 8);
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
          onecat::sm75::mma_m16n8k8_pair_f16_f32(
              r0, r1, t2, t3, a0, 0u, a2, 0u,
              *reinterpret_cast<const uint32_t*>(&b0h),
              *reinterpret_cast<const uint32_t*>(&b1h));
        };
        step_cb(0, sc0, c00, c01);
        step_cb(1, sc1, c10, c11);
        step_cb(2, sc2, c20, c21);
        step_cb(3, sc3, c30, c31);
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
      float v = col_ok ? (((s_red[0][warp][lane] + s_red[1][warp][lane]) +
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
            while (pos > 0 &&
                   (bv > s_best_v[warp][pos - 1] ||
                    (bv == s_best_v[warp][pos - 1] &&
                     bi < s_best_i[warp][pos - 1]))) {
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
          (static_cast<size_t>(m_off + warp) * kLmCtasSm75 + cta) * cand_k + j;
      cta_vals[base] = s_best_v[warp][j];
      cta_ids[base] = s_best_i[warp][j];
    }
  }
}

__global__ __launch_bounds__(256, 3) void lm_head_reduce_certify_sm75_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    const int32_t* __restrict__ hot_ids, const float* __restrict__ cta_vals,
    const int32_t* __restrict__ cta_ids, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int k, int vocab_offset, int cand_k,
    int top_k, bool certify_fp16) {
  __shared__ float s_v[kMaxTopKCert], s_cert_v[kMaxTopKCert], s_wv[8];
  __shared__ int32_t s_i[kMaxTopKCert], s_wi[8], s_wt[8], s_win_cta;

  const int mi = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row_off = static_cast<size_t>(mi) * kLmCtasSm75 * cand_k;

  // 204-way sorted k-merge in 2 registers/thread (reads 204 + cand_k items).
  int pos = 0;
  float cur_v = -1e30f;
  int32_t cur_i = 0x7fffffff;
  if (tid < kLmCtasSm75) {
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
      for (int w = 0; w < 8; ++w) {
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
    for (int c = warp; c < cand_k; c += 8) {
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

// ============================================================================
// Coalesced BN=32 Turing QPN8/QPN4 Linear GEMM Kernels (M=1, M=2..8, M>=9)
// ============================================================================

struct MultiOutPod {
  half *o0, *o1, *o2, *o3, *o4;
  int e0, e1, e2, e3, e4;
  int w0, w1, w2, w3, w4;
  int num_outs;
};

static __device__ __forceinline__ void qpn_store_multi_out(
    const MultiOutPod& pod, int row_out, int col, int n, half vh) {
  if (col >= n) return;
  if (col < pod.e0) {
    if (pod.o0) pod.o0[static_cast<size_t>(row_out) * pod.w0 + col] = vh;
  } else if (col < pod.e1) {
    if (pod.o1)
      pod.o1[static_cast<size_t>(row_out) * pod.w1 + (col - pod.e0)] = vh;
  } else if (col < pod.e2) {
    if (pod.o2)
      pod.o2[static_cast<size_t>(row_out) * pod.w2 + (col - pod.e1)] = vh;
  } else if (col < pod.e3) {
    if (pod.o3)
      pod.o3[static_cast<size_t>(row_out) * pod.w3 + (col - pod.e2)] = vh;
  } else {
    if (pod.o4)
      pod.o4[static_cast<size_t>(row_out) * pod.w4 + (col - pod.e3)] = vh;
  }
}

static __device__ __forceinline__ void qpn_dequant16_i8_to_smem(
    uint4 q8, half2 sc_h2, half* __restrict__ dst) {
  uint32_t h0, h1, h2, h3;
  int8x4_to_h2x2(q8.x, h0, h1);
  int8x4_to_h2x2(q8.y, h2, h3);
  const half2 t0 = __hmul2(*reinterpret_cast<const half2*>(&h0), sc_h2);
  const half2 t1 = __hmul2(*reinterpret_cast<const half2*>(&h1), sc_h2);
  const half2 t2 = __hmul2(*reinterpret_cast<const half2*>(&h2), sc_h2);
  const half2 t3 = __hmul2(*reinterpret_cast<const half2*>(&h3), sc_h2);
  *reinterpret_cast<uint4*>(dst) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&t0),
      *reinterpret_cast<const uint32_t*>(&t1),
      *reinterpret_cast<const uint32_t*>(&t2),
      *reinterpret_cast<const uint32_t*>(&t3));
  int8x4_to_h2x2(q8.z, h0, h1);
  int8x4_to_h2x2(q8.w, h2, h3);
  const half2 t4 = __hmul2(*reinterpret_cast<const half2*>(&h0), sc_h2);
  const half2 t5 = __hmul2(*reinterpret_cast<const half2*>(&h1), sc_h2);
  const half2 t6 = __hmul2(*reinterpret_cast<const half2*>(&h2), sc_h2);
  const half2 t7 = __hmul2(*reinterpret_cast<const half2*>(&h3), sc_h2);
  *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&t4),
      *reinterpret_cast<const uint32_t*>(&t5),
      *reinterpret_cast<const uint32_t*>(&t6),
      *reinterpret_cast<const uint32_t*>(&t7));
}

static __device__ __forceinline__ void qpn_dequant16_i4_to_smem(
    uint2 q4, half2 sc_h2, half* __restrict__ dst) {
  uint32_t h0, h1, h2, h3;
  int4x4_to_h2x2(q4.x, h0, h1);
  int4x4_to_h2x2(q4.x >> 16, h2, h3);
  const half2 t0 = __hmul2(*reinterpret_cast<const half2*>(&h0), sc_h2);
  const half2 t1 = __hmul2(*reinterpret_cast<const half2*>(&h1), sc_h2);
  const half2 t2 = __hmul2(*reinterpret_cast<const half2*>(&h2), sc_h2);
  const half2 t3 = __hmul2(*reinterpret_cast<const half2*>(&h3), sc_h2);
  *reinterpret_cast<uint4*>(dst) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&t0),
      *reinterpret_cast<const uint32_t*>(&t1),
      *reinterpret_cast<const uint32_t*>(&t2),
      *reinterpret_cast<const uint32_t*>(&t3));
  int4x4_to_h2x2(q4.y, h0, h1);
  int4x4_to_h2x2(q4.y >> 16, h2, h3);
  const half2 t4 = __hmul2(*reinterpret_cast<const half2*>(&h0), sc_h2);
  const half2 t5 = __hmul2(*reinterpret_cast<const half2*>(&h1), sc_h2);
  const half2 t6 = __hmul2(*reinterpret_cast<const half2*>(&h2), sc_h2);
  const half2 t7 = __hmul2(*reinterpret_cast<const half2*>(&h3), sc_h2);
  *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&t4),
      *reinterpret_cast<const uint32_t*>(&t5),
      *reinterpret_cast<const uint32_t*>(&t6),
      *reinterpret_cast<const uint32_t*>(&t7));
}

template <bool IS_INT4>
__global__ __launch_bounds__(128, 6) void gemm_qpn_m1_sm75_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int n, int k,
    float alpha) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kWarps][32];
  const int tile = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = tile * 32 + lane;
  const bool col_ok = (col < n);
  const int groups16 = k >> 4, g_shift = IS_INT4 ? 2 : 3;
  const uint4* a_base = reinterpret_cast<const uint4*>(a);
  float acc = 0.0f;

  if (col_ok) {
    for (int g = warp; g < groups16; g += kWarps) {
      const half2 sc2 = __half2half2(
          __ldg(scales_f16 + static_cast<size_t>(g >> g_shift) * n + col));
      const size_t idx = (static_cast<size_t>(tile) * groups16 + g) * 32u + lane;
      if constexpr (IS_INT4) {
        acc += lm_dot16_i4_scaled_h2(
            __ldcs(static_cast<const uint2*>(codes) + idx), sc2,
            a_base + g * 2);
      } else {
        acc += lm_dot16_i8_scaled_h2(
            __ldcs(static_cast<const uint4*>(codes) + idx), sc2,
            a_base + g * 2);
      }
    }
  }
  s_acc[warp][lane] = acc;
  __syncthreads();
  if (warp == 0 && col_ok) {
    const half vh = __float2half(
        ((s_acc[0][lane] + s_acc[1][lane]) +
         (s_acc[2][lane] + s_acc[3][lane])) *
        alpha);
    qpn_store_multi_out(pod, 0, col, n, vh);
  }
}

// 8-Warp Coalesced BN=32 Turing Transposed m16n8k8 TC Kernel (1 <= M <= 8):
// Zero __syncthreads() in K-loop; every lane loads its own coalesced uint4/uint2
// into per-warp bank-free SMEM w[warp][32][24] -> ldmatrix_x4 -> 2 full 16x8 pairs.
template <bool IS_INT4>
__global__ __launch_bounds__(256, 3) void gemm_qpn_tc8_w8_sm75_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int m_actual,
    int m_off, int n, int k, float alpha) {
  constexpr int kWarps = 8;
  constexpr int kWStride = 24;  // 16 + 8 pad (16B aligned, 0 bank conflicts)
  union SmemBuf {
    half w[kWarps][32 * kWStride];  // 12,288 B (12 KiB)
    float red[kWarps][8][33];       //  8,448 B
  };
  __shared__ __align__(16) SmemBuf smem;

  const int tile = static_cast<int>(blockIdx.x);
  const int m_rem = min(8, m_actual - m_off);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int col_w = tile * 32 + lane;
  const bool col_w_ok = (col_w < n);
  const int groups16 = k >> 4;
  const int g_shift = IS_INT4 ? 2 : 3;
  const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;

  const bool r0_ok = (g_id < m_rem);
  const half* a_r0 = a + static_cast<size_t>(m_off + (r0_ok ? g_id : 0)) * k;

  float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
  float c20 = 0.f, c21 = 0.f, c30 = 0.f, c31 = 0.f;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint2 z2 = make_uint2(0u, 0u);
  auto load_sc = [&](int g) -> half {
    return (col_w_ok && g < groups16)
               ? __ldg(scales_f16 + static_cast<size_t>(g >> g_shift) * n +
                       col_w)
               : __float2half(0.0f);
  };
  uint4 q8_cur = z4;
  uint2 q4_cur = z2;
  if (col_w_ok && warp < groups16) {
    const size_t off0 = tile_base + static_cast<size_t>(warp) * 32u;
    if constexpr (IS_INT4) {
      q4_cur = __ldcs(static_cast<const uint2*>(codes) + off0);
    } else {
      q8_cur = __ldcs(static_cast<const uint4*>(codes) + off0);
    }
  }
  half sc_cur = load_sc(warp);

  half* sw = smem.w[warp];
  const int ld_r = lane & 15;
  const int ld_c = (lane >> 4) << 3;

  for (int g = warp; g < groups16; g += kWarps) {
    const int g_nxt = g + kWarps;
    uint4 q8_nxt = z4;
    uint2 q4_nxt = z2;
    half sc_nxt = __float2half(0.0f);
    if (g_nxt < groups16 && col_w_ok) {
      const size_t noff = tile_base + static_cast<size_t>(g_nxt) * 32u;
      if constexpr (IS_INT4) {
        q4_nxt = __ldcs(static_cast<const uint2*>(codes) + noff);
      } else {
        q8_nxt = __ldcs(static_cast<const uint4*>(codes) + noff);
      }
      sc_nxt = __ldg(scales_f16 + static_cast<size_t>(g_nxt >> g_shift) * n +
                     col_w);
    }

    half* w_dst = sw + lane * kWStride;
    if (col_w_ok) {
      const half2 sc_h2 = __half2half2(sc_cur);
      if constexpr (IS_INT4) {
        qpn_dequant16_i4_to_smem(q4_cur, sc_h2, w_dst);
      } else {
        qpn_dequant16_i8_to_smem(q8_cur, sc_h2, w_dst);
      }
    } else {
      *reinterpret_cast<uint4*>(w_dst) = z4;
      *reinterpret_cast<uint4*>(w_dst + 8) = z4;
    }
    __syncwarp();

    const int k_off = g << 4;
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id))
              : 0u;
    const uint32_t a2 =
        r0_ok
            ? __ldg(reinterpret_cast<const uint32_t*>(a_r0 + k_off + 2 * t_id + 8))
            : 0u;
    const uint4 wf0 =
        ldmatrix_x4<false>(smem_u32_addr(sw + ld_r * kWStride + ld_c));
    mma_m16n8k8_pair_f16_f32(c00, c01, c10, c11, wf0.x, wf0.y, wf0.z, wf0.w, a0,
                             a2);
    const uint4 wf1 =
        ldmatrix_x4<false>(smem_u32_addr(sw + (16 + ld_r) * kWStride + ld_c));
    mma_m16n8k8_pair_f16_f32(c20, c21, c30, c31, wf1.x, wf1.y, wf1.z, wf1.w, a0,
                             a2);
    __syncwarp();

    q8_cur = q8_nxt;
    q4_cur = q4_nxt;
    sc_cur = sc_nxt;
  }

  __syncthreads();
  smem.red[warp][2 * t_id][g_id] = c00;
  smem.red[warp][2 * t_id + 1][g_id] = c01;
  smem.red[warp][2 * t_id][8 + g_id] = c10;
  smem.red[warp][2 * t_id + 1][8 + g_id] = c11;
  smem.red[warp][2 * t_id][16 + g_id] = c20;
  smem.red[warp][2 * t_id + 1][16 + g_id] = c21;
  smem.red[warp][2 * t_id][24 + g_id] = c30;
  smem.red[warp][2 * t_id + 1][24 + g_id] = c31;
  __syncthreads();

  if (warp < m_rem && col_w_ok) {
    const float sum = ((smem.red[0][warp][lane] + smem.red[1][warp][lane]) +
                       (smem.red[2][warp][lane] + smem.red[3][warp][lane])) +
                      ((smem.red[4][warp][lane] + smem.red[5][warp][lane]) +
                       (smem.red[6][warp][lane] + smem.red[7][warp][lane]));
    qpn_store_multi_out(pod, m_off + warp, col_w, n, __float2half(sum * alpha));
  }
}

// 4-Warp Coalesced BN=32, BK=64 Turing m16n8k8 + ldmatrix TC Kernel (M >= 9):
// Stages s_w[32][72] (4.6 KiB) + s_a[kBM][72] (kBM=16/32/64 -> 6.9/9.2/13.8 KiB)
// so weights are read ONCE for up to 64 rows at 4-6 CTAs/SM occupancy!
template <bool IS_INT4, int kBM>
__global__ __launch_bounds__(128, (kBM == 64) ? 4 : 6)
void gemm_qpn_tc_sm75_kernel(
    const half* __restrict__ a, const void* __restrict__ codes,
    const half* __restrict__ scales_f16, MultiOutPod pod, int m_actual, int n,
    int k, float alpha) {
  constexpr int kStride = 72;  // 64 + 8 pad (16B aligned, 0 bank conflicts)
  constexpr int kMw = kBM / 16;
  constexpr int kNw = 4 / kMw;
  constexpr int kNTiles = 4 / kNw;
  constexpr int kAIters = (kBM * 8) / 128;

  __shared__ __align__(16) half s_a[kBM * kStride];
  __shared__ __align__(16) half s_w[32 * kStride];

  const int tile = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * kBM;
  if (m0 >= m_actual) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int mw = warp / kNw;
  const int nw = warp % kNw;

  const int col_w = tile * 32 + lane;
  const bool col_w_ok = (col_w < n);
  const int groups16 = k >> 4;
  const int g_shift = IS_INT4 ? 2 : 3;
  const int k_tiles = ceil_div(groups16, 4);
  const size_t tile_base = static_cast<size_t>(tile) * groups16 * 32u + lane;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint2 z2 = make_uint2(0u, 0u);

  auto load_a_tile = [&](int kt) {
    const int k_base = kt << 6;
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int v = tid + it * 128;
      const int ar = v >> 3;
      const int ac8 = (v & 7) << 3;
      const int gr = m0 + ar;
      const int gk = k_base + ac8;
      *reinterpret_cast<uint4*>(s_a + ar * kStride + ac8) =
          (gr < m_actual && gk < k)
              ? __ldg(reinterpret_cast<const uint4*>(
                    a + static_cast<size_t>(gr) * k + gk))
              : z4;
    }
  };
  auto store_w_tile = [&](int g16, uint4 q8, uint2 q4, half sc) {
    half* w_dst = s_w + lane * kStride + (warp << 4);
    if (col_w_ok && g16 < groups16) {
      const half2 sc_h2 = __half2half2(sc);
      if constexpr (IS_INT4) {
        qpn_dequant16_i4_to_smem(q4, sc_h2, w_dst);
      } else {
        qpn_dequant16_i8_to_smem(q8, sc_h2, w_dst);
      }
    } else {
      *reinterpret_cast<uint4*>(w_dst) = z4;
      *reinterpret_cast<uint4*>(w_dst + 8) = z4;
    }
  };

  {
    const int g0 = warp;
    uint4 q8 = z4;
    uint2 q4 = z2;
    half sc = __float2half(0.0f);
    if (col_w_ok && g0 < groups16) {
      const size_t off = tile_base + static_cast<size_t>(g0) * 32u;
      if constexpr (IS_INT4) {
        q4 = __ldcs(static_cast<const uint2*>(codes) + off);
      } else {
        q8 = __ldcs(static_cast<const uint4*>(codes) + off);
      }
      sc = __ldg(scales_f16 + static_cast<size_t>(g0 >> g_shift) * n + col_w);
    }
    store_w_tile(g0, q8, q4, sc);
    load_a_tile(0);
  }
  __syncthreads();

  float c[kNTiles][4];
#pragma unroll
  for (int ni = 0; ni < kNTiles; ++ni) {
    c[ni][0] = 0.f;
    c[ni][1] = 0.f;
    c[ni][2] = 0.f;
    c[ni][3] = 0.f;
  }

  const int a_r_ld = mw * 16 + (lane & 15);
  const int a_c_ld = (lane >> 4) << 3;

  for (int kt = 0; kt < k_tiles; ++kt) {
    uint4 q8_nxt = z4;
    uint2 q4_nxt = z2;
    half sc_nxt = __float2half(0.0f);
    const int g_nxt = ((kt + 1) << 2) + warp;
    if (kt + 1 < k_tiles && col_w_ok && g_nxt < groups16) {
      const size_t off = tile_base + static_cast<size_t>(g_nxt) * 32u;
      if constexpr (IS_INT4) {
        q4_nxt = __ldcs(static_cast<const uint2*>(codes) + off);
      } else {
        q8_nxt = __ldcs(static_cast<const uint4*>(codes) + off);
      }
      sc_nxt =
          __ldg(scales_f16 + static_cast<size_t>(g_nxt >> g_shift) * n + col_w);
    }

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int k_off = kk << 4;
      const uint4 af = ldmatrix_x4<false>(
          smem_u32_addr(s_a + a_r_ld * kStride + k_off + a_c_ld));
      if constexpr (kNTiles == 1) {
        const int b_r_ld = nw * 8 + (lane & 7);
        const int b_c_ld = k_off + (((lane >> 3) & 1) << 3);
        const uint2 bf =
            ldmatrix_x2<false>(smem_u32_addr(s_w + b_r_ld * kStride + b_c_ld));
        mma_m16n8k8_pair_f16_f32(c[0][0], c[0][1], c[0][2], c[0][3], af.x, af.y,
                                 af.z, af.w, bf.x, bf.y);
      } else {
#pragma unroll
        for (int ni = 0; ni < kNTiles; ni += 2) {
          const int b_r_ld =
              nw * (kNTiles * 8) + ni * 8 + ((lane >> 4) << 3) + (lane & 7);
          const int b_c_ld = k_off + (((lane >> 3) & 1) << 3);
          const uint4 bf = ldmatrix_x4<false>(
              smem_u32_addr(s_w + b_r_ld * kStride + b_c_ld));
          mma_m16n8k8_pair_f16_f32(c[ni][0], c[ni][1], c[ni][2], c[ni][3], af.x,
                                   af.y, af.z, af.w, bf.x, bf.y);
          mma_m16n8k8_pair_f16_f32(c[ni + 1][0], c[ni + 1][1], c[ni + 1][2],
                                   c[ni + 1][3], af.x, af.y, af.z, af.w, bf.z,
                                   bf.w);
        }
      }
    }

    if (kt + 1 < k_tiles) {
      __syncthreads();
      store_w_tile(g_nxt, q8_nxt, q4_nxt, sc_nxt);
      load_a_tile(kt + 1);
      __syncthreads();
    }
  }

  const int r0 = m0 + mw * 16 + g_id;
  const int r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < kNTiles; ++ni) {
    const int col0 = tile * 32 + nw * (kNTiles * 8) + ni * 8 + 2 * t_id;
    if (r0 < m_actual) {
      qpn_store_multi_out(pod, r0, col0, n, __float2half(c[ni][0] * alpha));
      qpn_store_multi_out(pod, r0, col0 + 1, n, __float2half(c[ni][1] * alpha));
    }
    if (r1 < m_actual) {
      qpn_store_multi_out(pod, r1, col0, n, __float2half(c[ni][2] * alpha));
      qpn_store_multi_out(pod, r1, col0 + 1, n, __float2half(c[ni][3] * alpha));
    }
  }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 Hyper-Connections Prefill (BM=64/BN=64 ldmatrix_x4 & 4-tok InjProj) Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#pragma once

__global__ __launch_bounds__(256, 2) void hc_inj_proj_hc4_prefill_sm75_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_inj,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t hidden_size) {
  __shared__ float s_w[4][4][8];
  const int32_t tok0 = static_cast<int32_t>(blockIdx.x) * 4;
  if (tok0 >= num_tokens) return;
  const int32_t m_cnt = min(4, num_tokens - tok0);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total_k = 4 * hidden_size;
  const int32_t k_vec = total_k >> 3;
  const uint4* xv0 = reinterpret_cast<const uint4*>(
      x_normed + static_cast<size_t>(tok0) * total_k);
  const uint4* w0 = reinterpret_cast<const uint4*>(w_inj);
  const uint4* w1 = reinterpret_cast<const uint4*>(w_inj + total_k);
  const uint4* w2 = reinterpret_cast<const uint4*>(w_inj + 2 * total_k);
  const uint4* w3 = reinterpret_cast<const uint4*>(w_inj + 3 * total_k);

  float a[4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    a[mi][0] = 0.0f;
    a[mi][1] = 0.0f;
    a[mi][2] = 0.0f;
    a[mi][3] = 0.0f;
  }

  for (int i = tid; i < k_vec; i += 256) {
    const uint4 wv0 = __ldg(w0 + i);
    const uint4 wv1 = __ldg(w1 + i);
    const uint4 wv2 = __ldg(w2 + i);
    const uint4 wv3 = __ldg(w3 + i);
    const half2* wh0 = reinterpret_cast<const half2*>(&wv0);
    const half2* wh1 = reinterpret_cast<const half2*>(&wv1);
    const half2* wh2 = reinterpret_cast<const half2*>(&wv2);
    const half2* wh3 = reinterpret_cast<const half2*>(&wv3);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < m_cnt) {
        const uint4 x =
            ld_global_cs_u4(xv0 + static_cast<size_t>(mi) * k_vec + i);
        const half2* xh = reinterpret_cast<const half2*>(&x);
        const float2 p0 = __half22float2(xh[0]);
        const float2 p1 = __half22float2(xh[1]);
        const float2 p2 = __half22float2(xh[2]);
        const float2 p3 = __half22float2(xh[3]);
        auto acc_w = [&](const half2* wh, float& acc) {
          const float2 q0 = __half22float2(wh[0]);
          const float2 q1 = __half22float2(wh[1]);
          const float2 q2 = __half22float2(wh[2]);
          const float2 q3 = __half22float2(wh[3]);
          acc = fmaf(
              p0.x, q0.x,
              fmaf(p0.y, q0.y,
                   fmaf(p1.x, q1.x,
                        fmaf(p1.y, q1.y,
                             fmaf(p2.x, q2.x,
                                  fmaf(p2.y, q2.y,
                                       fmaf(p3.x, q3.x,
                                            fmaf(p3.y, q3.y, acc))))))));
        };
        acc_w(wh0, a[mi][0]);
        acc_w(wh1, a[mi][1]);
        acc_w(wh2, a[mi][2]);
        acc_w(wh3, a[mi][3]);
      }
    }
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi < m_cnt) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float ws = warp_reduce_sum(a[mi][c]);
        if (lane == 0) s_w[mi][c][warp] = ws;
      }
    }
  }
  __syncthreads();
  if (tid < 16) {
    const int mi = tid >> 2;
    const int c = tid & 3;
    if (mi < m_cnt) {
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += s_w[mi][c][w];
      out_inj[static_cast<size_t>(tok0 + mi) * 4 + c] = __float2half(s);
    }
  }
}

__global__ __launch_bounds__(256, 2) void hc_up_mix_prefill_sm75_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x_normed, half* __restrict__ out_hidden,
    int32_t num_tokens, int32_t hidden_size, int32_t lora_dim) {
  union __align__(16) SmemHcUp {
    struct {
      uint4 s_lora[2][64][4];   // 8,192 B (64 rows x 32 halfs x 2 stages)
      uint4 s_w[2][4][32][4];   // 16,384 B (4 branches x 32 cols x 32 halfs x 2)
    } main;
    float s_ep[2][4][16][33];   // 16,896 B (stride 33 eliminates bank conflicts)
  };
  __shared__ SmemHcUp sm;

  const int32_t n_tiles = static_cast<int32_t>(gridDim.x);
  const int32_t m_tiles = static_cast<int32_t>(gridDim.y);
  const int32_t lin_cta =
      static_cast<int32_t>(blockIdx.y) * n_tiles +
      static_cast<int32_t>(blockIdx.x);
  constexpr int32_t kGroupM = 8;
  const int32_t group_size = kGroupM * n_tiles;
  const int32_t g_id_m = lin_cta / group_size;
  const int32_t rem = lin_cta - g_id_m * group_size;
  const int32_t m_start = g_id_m * kGroupM;
  const int32_t m_span = min(kGroupM, m_tiles - m_start);
  const int32_t n_tile = rem / m_span;
  const int32_t m_tile = m_start + (rem - n_tile * m_span);
  const int32_t n_base = n_tile * 32;
  const int32_t m_base = m_tile * 64;
  if (m_base >= num_tokens || n_base >= hidden_size) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mg = warp >> 2;
  const int32_t br = warp & 3;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  float c[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      c[mt][nb][0] = 0.0f;
      c[mt][nb][1] = 0.0f;
      c[mt][nb][2] = 0.0f;
      c[mt][nb][3] = 0.0f;
    }
  }

  const int lr_r = tid >> 2;
  const int lr_k8 = tid & 3;
  const int lr_sw = lr_k8 ^ (lr_r & 3);
  const bool lr_ok = (m_base + lr_r < num_tokens);

  const int v0 = tid;
  const int w0_br = v0 >> 7;
  const int w0_n = (v0 >> 2) & 31;
  const int w0_k8 = v0 & 3;
  const int w0_sw = w0_k8 ^ (w0_n & 3);
  const bool w0_ok = (n_base + w0_n < hidden_size);

  const int v1 = tid + 256;
  const int w1_br = v1 >> 7;
  const int w1_n = (v1 >> 2) & 31;
  const int w1_k8 = v1 & 3;
  const int w1_sw = w1_k8 ^ (w1_n & 3);
  const bool w1_ok = (n_base + w1_n < hidden_size);

  // Use __ldg on 2 MB w_up so it stays L2-resident across all 64 M-tiles!
  auto prefetch_regs = [&](int32_t ks, uint4& rl, uint4& rw0, uint4& rw1) {
    rl = lr_ok ? __ldg(reinterpret_cast<const uint4*>(
                     lora + static_cast<size_t>(m_base + lr_r) * lora_dim + ks +
                     lr_k8 * 8))
               : make_uint4(0u, 0u, 0u, 0u);
    rw0 = w0_ok ? __ldg(reinterpret_cast<const uint4*>(
                      w_up +
                      (static_cast<size_t>(w0_br) * hidden_size +
                       (n_base + w0_n)) *
                          lora_dim +
                      ks + w0_k8 * 8))
                : make_uint4(0u, 0u, 0u, 0u);
    rw1 = w1_ok ? __ldg(reinterpret_cast<const uint4*>(
                      w_up +
                      (static_cast<size_t>(w1_br) * hidden_size +
                       (n_base + w1_n)) *
                          lora_dim +
                      ks + w1_k8 * 8))
                : make_uint4(0u, 0u, 0u, 0u);
  };

  auto store_regs = [&](int st, uint4 rl, uint4 rw0, uint4 rw1) {
    sm.main.s_lora[st][lr_r][lr_sw] = rl;
    sm.main.s_w[st][w0_br][w0_n][w0_sw] = rw0;
    sm.main.s_w[st][w1_br][w1_n][w1_sw] = rw1;
  };

  {
    uint4 rl0, rw00, rw01;
    prefetch_regs(0, rl0, rw00, rw01);
    store_regs(0, rl0, rw00, rw01);
  }
  __syncthreads();

  int st = 0;
  for (int32_t ks = 0; ks < lora_dim; ks += 32) {
    uint4 rl_n{}, rw0_n{}, rw1_n{};
    if (ks + 32 < lora_dim) {
      prefetch_regs(ks + 32, rl_n, rw0_n, rw1_n);
    }

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint4 a_frag[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r = mg * 32 + mt * 16 + (lane & 15);
        const int k8 = kk * 2 + (lane >> 4);
        a_frag[mt] = ldmatrix_x4<false>(
            smem_u32_addr(&sm.main.s_lora[st][r][k8 ^ (r & 3)]));
      }
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const int n_row = nb * 8 + ((lane >> 4) * 8) + (lane & 7);
        const int k8 = kk * 2 + ((lane >> 3) & 1);
        const uint4 b_frag = ldmatrix_x4<false>(
            smem_u32_addr(&sm.main.s_w[st][br][n_row][k8 ^ (n_row & 3)]));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma_m16n8k8_pair_f16_f32(c[mt][nb][0], c[mt][nb][1], c[mt][nb][2],
                                   c[mt][nb][3], a_frag[mt].x, a_frag[mt].y,
                                   a_frag[mt].z, a_frag[mt].w, b_frag.x,
                                   b_frag.y);
          mma_m16n8k8_pair_f16_f32(c[mt][nb + 1][0], c[mt][nb + 1][1],
                                   c[mt][nb + 1][2], c[mt][nb + 1][3],
                                   a_frag[mt].x, a_frag[mt].y, a_frag[mt].z,
                                   a_frag[mt].w, b_frag.z, b_frag.w);
        }
      }
    }

    if (ks + 32 < lora_dim) {
      store_regs(st ^ 1, rl_n, rw0_n, rw1_n);
      __syncthreads();
    }
    st ^= 1;
  }

  // Barrier required before aliasing union sm.main -> sm.s_ep!
  __syncthreads();

  const int32_t tid_mg = tid & 127;
  const int32_t ep_row = tid_mg >> 2;      // 0..15 for tid_mg < 64
  const int32_t ep_c8 = tid_mg & 3;        // 0..3 -> col_c = 0, 8, 16, 24
  const int32_t ep_col_c = ep_c8 * 8;
  const int32_t ep_col_g = n_base + ep_col_c;

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t m_tile_base = m_base + mg * 32 + mt * 16;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t col_loc = nb * 8 + 2 * t;
      sm.s_ep[mg][br][g][col_loc] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][0])));
      sm.s_ep[mg][br][g][col_loc + 1] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][1])));
      sm.s_ep[mg][br][g + 8][col_loc] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][2])));
      sm.s_ep[mg][br][g + 8][col_loc + 1] =
          sigmoid_f32(__half2float(__float2half_rn(c[mt][nb][3])));
    }
    __syncthreads();

    // 16-byte vectorized uint4 streaming loads on x_normed + uint4 store!
    if (tid_mg < 64) {
      const int32_t tok = m_tile_base + ep_row;
      if (tok < num_tokens && ep_col_g < hidden_size) {
        const size_t x_tok_base =
            (static_cast<size_t>(tok) * 4u) * hidden_size + ep_col_g;
        const uint4 x0_u = ld_global_cs_u4(x_normed + x_tok_base + 0u * hidden_size);
        const uint4 x1_u = ld_global_cs_u4(x_normed + x_tok_base + 1u * hidden_size);
        const uint4 x2_u = ld_global_cs_u4(x_normed + x_tok_base + 2u * hidden_size);
        const uint4 x3_u = ld_global_cs_u4(x_normed + x_tok_base + 3u * hidden_size);
        const half2* h0 = reinterpret_cast<const half2*>(&x0_u);
        const half2* h1 = reinterpret_cast<const half2*>(&x1_u);
        const half2* h2 = reinterpret_cast<const half2*>(&x2_u);
        const half2* h3 = reinterpret_cast<const half2*>(&x3_u);
        half2 out_h[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 f0 = __half22float2(h0[p]);
          const float2 f1 = __half22float2(h1[p]);
          const float2 f2 = __half22float2(h2[p]);
          const float2 f3 = __half22float2(h3[p]);
          const int cc = ep_col_c + p * 2;
          const float s0 = (sm.s_ep[mg][0][ep_row][cc] * f0.x +
                            sm.s_ep[mg][1][ep_row][cc] * f1.x +
                            sm.s_ep[mg][2][ep_row][cc] * f2.x +
                            sm.s_ep[mg][3][ep_row][cc] * f3.x) *
                           0.25f;
          const float s1 = (sm.s_ep[mg][0][ep_row][cc + 1] * f0.y +
                            sm.s_ep[mg][1][ep_row][cc + 1] * f1.y +
                            sm.s_ep[mg][2][ep_row][cc + 1] * f2.y +
                            sm.s_ep[mg][3][ep_row][cc + 1] * f3.y) *
                           0.25f;
          out_h[p] = __halves2half2(__float2half_rn(s0), __float2half_rn(s1));
        }
        *reinterpret_cast<uint4*>(
            out_hidden + static_cast<size_t>(tok) * hidden_size + ep_col_g) =
            *reinterpret_cast<const uint4*>(out_h);
      }
    }
    if (mt == 0) __syncthreads();
  }
}

// BM=64, BN=64, BK=32, 128 threads (2 M-warps x 2 N-warps), 16 KiB SMEM -> 3 CTAs/SM.
// Cuts DRAM reads of 64 MB x_normed by 6.6x (5 N-tiles vs 33) and keeps 4 MB w_down in L2!
__global__ __launch_bounds__(128, 3) void hc_down_silu_inj_prefill_sm75_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_down,
    const half* __restrict__ w_inj, half* __restrict__ out_lora,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t total_cols,
    int32_t lora_dim, int32_t hc_count, bool has_inj) {
  __shared__ __align__(16) uint4 s_a[2][64][4];  // 8,192 B (XOR-swizzled)
  __shared__ __align__(16) uint4 s_w[2][64][4];  // 8,192 B (XOR-swizzled)
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  if (m_base >= num_tokens) return;
  const int32_t total_n = lora_dim + (has_inj ? hc_count : 0);
  if (n0 >= total_n) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 1;  // 0..1 (32 rows/M-warp = 2 m16)
  const int32_t nw = warp & 1;   // 0..1 (32 cols/N-warp = 4 n8)
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  auto prefetch_regs = [&](int32_t ks, uint4 ra[2], uint4 rw[2]) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int v = tid + it * 128;
      const int r = v >> 2;
      const int k8 = v & 3;
      const int tok = m_base + r;
      ra[it] = (tok < num_tokens)
                   ? ld_global_cs_u4(x_normed +
                                     static_cast<size_t>(tok) * total_cols +
                                     ks + k8 * 8)
                   : make_uint4(0u, 0u, 0u, 0u);
      const int row_g = n0 + r;
      if (row_g < lora_dim) {
        rw[it] = __ldg(reinterpret_cast<const uint4*>(
            w_down + static_cast<size_t>(row_g) * total_cols + ks + k8 * 8));
      } else if (has_inj && (row_g - lora_dim) < hc_count) {
        rw[it] = __ldg(reinterpret_cast<const uint4*>(
            w_inj + static_cast<size_t>(row_g - lora_dim) * total_cols + ks +
            k8 * 8));
      } else {
        rw[it] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_regs = [&](int st, const uint4 ra[2], const uint4 rw[2]) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int v = tid + it * 128;
      const int r = v >> 2;
      const int k8 = v & 3;
      const int sw = k8 ^ (r & 3);
      s_a[st][r][sw] = ra[it];
      s_w[st][r][sw] = rw[it];
    }
  };

  {
    uint4 ra0[2], rw0[2];
    prefetch_regs(0, ra0, rw0);
    store_regs(0, ra0, rw0);
  }
  __syncthreads();

  float c[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      c[mt][nb][0] = 0.0f;
      c[mt][nb][1] = 0.0f;
      c[mt][nb][2] = 0.0f;
      c[mt][nb][3] = 0.0f;
    }
  }

  int st = 0;
  for (int32_t ks = 0; ks < total_cols; ks += 32) {
    uint4 ra_n[2]{}, rw_n[2]{};
    if (ks + 32 < total_cols) {
      prefetch_regs(ks + 32, ra_n, rw_n);
    }

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint4 af[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r = mw * 32 + mt * 16 + (lane & 15);
        const int k8 = kk * 2 + (lane >> 4);
        af[mt] = ldmatrix_x4<false>(smem_u32_addr(&s_a[st][r][k8 ^ (r & 3)]));
      }
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const int n_row = nw * 32 + nb * 8 + ((lane >> 4) * 8) + (lane & 7);
        const int k8 = kk * 2 + ((lane >> 3) & 1);
        const uint4 bf = ldmatrix_x4<false>(
            smem_u32_addr(&s_w[st][n_row][k8 ^ (n_row & 3)]));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma_m16n8k8_pair_f16_f32(c[mt][nb][0], c[mt][nb][1], c[mt][nb][2],
                                   c[mt][nb][3], af[mt].x, af[mt].y, af[mt].z,
                                   af[mt].w, bf.x, bf.y);
          mma_m16n8k8_pair_f16_f32(c[mt][nb + 1][0], c[mt][nb + 1][1],
                                   c[mt][nb + 1][2], c[mt][nb + 1][3], af[mt].x,
                                   af[mt].y, af[mt].z, af[mt].w, bf.z, bf.w);
        }
      }
    }

    if (ks + 32 < total_cols) {
      store_regs(st ^ 1, ra_n, rw_n);
      __syncthreads();
    }
    st ^= 1;
  }

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  auto store_elem = [&](int32_t tok, int32_t col, float val) {
    if (tok >= num_tokens || col >= total_n) return;
    if (col < lora_dim) {
      const float sc = __half2float(__float2half_rn(val)) * inv_hc;
      out_lora[static_cast<size_t>(tok) * lora_dim + col] =
          __float2half_rn(silu_f32(sc));
    } else {
      out_inj[static_cast<size_t>(tok) * hc_count + (col - lora_dim)] =
          __float2half_rn(val);
    }
  };
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t r0 = m_base + mw * 32 + mt * 16 + g;
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int32_t col0 = n0 + nw * 32 + nb * 8 + 2 * t;
      store_elem(r0, col0 + 0, c[mt][nb][0]);
      store_elem(r0, col0 + 1, c[mt][nb][1]);
      store_elem(r1, col0 + 0, c[mt][nb][2]);
      store_elem(r1, col0 + 1, c[mt][nb][3]);
    }
  }
}


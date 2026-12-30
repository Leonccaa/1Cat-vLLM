// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 Native m16n8k8 FP8 E4M3 Device Kernels (Prepack,
// Zero-SMEM-K BN=8 Decode/SiLU/DirectPush/Split4, ldmatrix TC Decode, Dequant).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0, shared <= 64 KiB on SM75.
#pragma once

// ============================================================================
// Turing SM75 FP8 Coalesced Layout: [E, N/8, K/64, 32_lanes, 16B (uint4)]
// Exact same byte size as row-major [E, N, K].
// Each lane (g = lane>>2 in 0..7 col, t = lane&3 in 0..3 K-pair) holds 4 K16
// steps = 16 bytes -> 1 single 128-bit __ldcs feeds 4 mma_m16n8k8_pair_f16_f32!
// ============================================================================

__global__ __launch_bounds__(256, 4) void fp8_prepack_turing_sm75_kernel(
    const uint8_t* __restrict__ src, uint4* __restrict__ dst,
    int32_t num_experts, int32_t n, int32_t k) {
  const int32_t n_tiles = n >> 3;
  const int32_t k_tiles = k >> 6;
  const int64_t total_lanes =
      static_cast<int64_t>(num_experts) * n_tiles * k_tiles * 32;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_lanes) return;

  const int32_t lane = static_cast<int32_t>(idx & 31);
  const int64_t tile_idx = idx >> 5;
  const int32_t kt = static_cast<int32_t>(tile_idx % k_tiles);
  const int64_t rem = tile_idx / k_tiles;
  const int32_t nt = static_cast<int32_t>(rem % n_tiles);
  const int32_t e = static_cast<int32_t>(rem / n_tiles);

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col = (nt << 3) + g;
  const int32_t k_base = kt << 6;
  const uint8_t* row = src + (static_cast<int64_t>(e) * n + col) * k + k_base;

  uint32_t w[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int32_t ko = s * 16 + t * 2;
    const uint32_t b0 = row[ko + 0];
    const uint32_t b1 = row[ko + 1];
    const uint32_t b2 = row[ko + 8];
    const uint32_t b3 = row[ko + 9];
    w[s] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  dst[idx] = make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ __launch_bounds__(256, 4) void fp8_copy_raw_sm75_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int64_t nbytes) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < nbytes) dst[idx] = src[idx];
}

__global__ __launch_bounds__(256, 4) void fp8_prescale_f32_to_f16_sm75_kernel(
    const float* __restrict__ src, half* __restrict__ dst, int32_t count) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < count) dst[idx] = __float2half_rn(__ldg(src + idx) * 256.0f);
}

// ============================================================================
// Turing SM75 Zero-SMEM-K BN=8 4-Warp K-Split FP8 Decode Kernel (1 <= M <= 8)
// ============================================================================

struct Fp8Split4Pod {
  half *o0, *o1, *o2, *o3;
  int32_t e0, e1, e2, e3;
  int32_t w0, w1, w2, w3;
};

static __device__ __forceinline__ void fp8_k64_mma_m8_step_sm75(
    uint4 wq, const half* __restrict__ a_row, bool r0_ok, int32_t kt, int32_t t,
    const float* __restrict__ s_row, int32_t block_k, float& acc0,
    float& acc1) {
  const uint32_t ws[4] = {wq.x, wq.y, wq.z, wq.w};
  const int32_t k_base = kt << 6;
  if (block_k >= 64) {
    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int32_t ks = k_base + u * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
                : 0u;
      const uint32_t a2 =
          r0_ok
              ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8))
              : 0u;
      uint32_t b0, b1;
      fp8x4_to_h2x2_unscaled(ws[u], b0, b1);
      float t2 = 0.0f, t3 = 0.0f;
      mma_m16n8k8_pair_f16_f32(p0, p1, t2, t3, a0, 0u, a2, 0u, b0, b1);
    }
    const float sc = __ldg(s_row + (k_base / block_k)) * 256.0f;
    acc0 = fmaf(p0, sc, acc0);
    acc1 = fmaf(p1, sc, acc1);
  } else if (block_k >= 32) {
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int32_t ks = k_base + (sub * 2 + u) * 16;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
                  : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 +
                                                            8))
                  : 0u;
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(ws[sub * 2 + u], b0, b1);
        float t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k8_pair_f16_f32(p0, p1, t2, t3, a0, 0u, a2, 0u, b0, b1);
      }
      const float sc = __ldg(s_row + ((k_base + sub * 32) / block_k)) * 256.0f;
      acc0 = fmaf(p0, sc, acc0);
      acc1 = fmaf(p1, sc, acc1);
    }
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      float p0 = 0.0f, p1 = 0.0f;
      const int32_t ks = k_base + u * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
                : 0u;
      const uint32_t a2 =
          r0_ok
              ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8))
              : 0u;
      uint32_t b0, b1;
      fp8x4_to_h2x2_unscaled(ws[u], b0, b1);
      float t2 = 0.0f, t3 = 0.0f;
      mma_m16n8k8_pair_f16_f32(p0, p1, t2, t3, a0, 0u, a2, 0u, b0, b1);
      const float sc = __ldg(s_row + (ks / block_k)) * 256.0f;
      acc0 = fmaf(p0, sc, acc0);
      acc1 = fmaf(p1, sc, acc1);
    }
  }
}

// Transposed C^T[16, 8] = W[16, K] @ A[8, K]^T step for 2 <= M <= 8:
// Processes two adjacent BN=8 QPN8 tiles per CTA -> 2x fewer m16n8k8 MMAs
// (zero wasted rows) and 2x fewer activation A loads from L2.
static __device__ __forceinline__ void fp8_k64_mma_n16_m8_step_sm75(
    uint4 wq0, uint4 wq1, const half* __restrict__ a_row, bool r0_ok,
    int32_t kt, int32_t t, const float* __restrict__ s_row0,
    const float* __restrict__ s_row1, int32_t block_k, float& acc0, float& acc1,
    float& acc2, float& acc3) {
  const uint32_t ws0[4] = {wq0.x, wq0.y, wq0.z, wq0.w};
  const uint32_t ws1[4] = {wq1.x, wq1.y, wq1.z, wq1.w};
  const int32_t k_base = kt << 6;
  if (block_k >= 64) {
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int32_t ks = k_base + u * 16;
      const uint32_t a0 =
          r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
                : 0u;
      const uint32_t a2 =
          r0_ok
              ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8))
              : 0u;
      uint32_t w0_k0, w0_k8, w1_k0, w1_k8;
      fp8x4_to_h2x2_unscaled(ws0[u], w0_k0, w0_k8);
      fp8x4_to_h2x2_unscaled(ws1[u], w1_k0, w1_k8);
      mma_m16n8k8_pair_f16_f32(p0, p1, p2, p3, w0_k0, w1_k0, w0_k8, w1_k8, a0,
                               a2);
    }
    const int32_t kb = k_base / block_k;
    const float sc0 = __ldg(s_row0 + kb) * 256.0f;
    const float sc1 = (s_row1 == s_row0) ? sc0 : (__ldg(s_row1 + kb) * 256.0f);
    acc0 = fmaf(p0, sc0, acc0);
    acc1 = fmaf(p1, sc0, acc1);
    acc2 = fmaf(p2, sc1, acc2);
    acc3 = fmaf(p3, sc1, acc3);
  } else {
    const int32_t sub_cnt = (block_k >= 32) ? 2 : 4;
    const int32_t u_per = 4 / sub_cnt;
    for (int sub = 0; sub < sub_cnt; ++sub) {
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
      for (int uu = 0; uu < u_per; ++uu) {
        const int u = sub * u_per + uu;
        const int32_t ks = k_base + u * 16;
        const uint32_t a0 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
                  : 0u;
        const uint32_t a2 =
            r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 +
                                                            8))
                  : 0u;
        uint32_t w0_k0, w0_k8, w1_k0, w1_k8;
        fp8x4_to_h2x2_unscaled(ws0[u], w0_k0, w0_k8);
        fp8x4_to_h2x2_unscaled(ws1[u], w1_k0, w1_k8);
        mma_m16n8k8_pair_f16_f32(p0, p1, p2, p3, w0_k0, w1_k0, w0_k8, w1_k8, a0,
                                 a2);
      }
      const int32_t kb = (k_base + sub * u_per * 16) / block_k;
      const float sc0 = __ldg(s_row0 + kb) * 256.0f;
      const float sc1 =
          (s_row1 == s_row0) ? sc0 : (__ldg(s_row1 + kb) * 256.0f);
      acc0 = fmaf(p0, sc0, acc0);
      acc1 = fmaf(p1, sc0, acc1);
      acc2 = fmaf(p2, sc1, acc2);
      acc3 = fmaf(p3, sc1, acc3);
    }
  }
}

template <bool FUSE_SILU, bool DIRECT_PUSH = false>
__global__ __launch_bounds__(128, FUSE_SILU ? 4 : 6)
void fp8_turing_k4_n16_m8_sm75_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_pre,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m, int32_t n_out, int32_t k,
    int32_t block_n, int32_t block_k,
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb, int32_t push_world) {
  __shared__ float s_red[4][8][17];
  const int32_t nt0 = static_cast<int32_t>(blockIdx.x) << 1;
  const int32_t nt1 = nt0 + 1;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t g = lane >> 2, t = lane & 3;
  const int32_t k_tiles = k >> 6;
  const int32_t k_blocks = ceil_div(k, block_k);
  const int32_t n_out_tiles = n_out >> 3;

  const uint4* w_base0 = w_pre + static_cast<size_t>(nt0) * k_tiles * 32 + lane;
  const uint4* w_base1 = w_pre + static_cast<size_t>(nt1) * k_tiles * 32 + lane;
  const float* s_row0 =
      scales + static_cast<size_t>((nt0 << 3) / block_n) * k_blocks;
  const float* s_row1 =
      scales + static_cast<size_t>((nt1 << 3) / block_n) * k_blocks;
  const size_t up_off =
      FUSE_SILU ? (static_cast<size_t>(n_out_tiles) * k_tiles * 32) : 0u;
  const float* s_row0_u =
      FUSE_SILU
          ? (scales +
             static_cast<size_t>(((nt0 + n_out_tiles) << 3) / block_n) *
                 k_blocks)
          : s_row0;
  const float* s_row1_u =
      FUSE_SILU
          ? (scales +
             static_cast<size_t>(((nt1 + n_out_tiles) << 3) / block_n) *
                 k_blocks)
          : s_row1;

  const bool r0_ok = (g < m);
  const half* a_row = a + static_cast<size_t>(r0_ok ? g : 0) * k;

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  float uacc0 = 0.f, uacc1 = 0.f, uacc2 = 0.f, uacc3 = 0.f;

  uint4 w0_cur =
      (warp < k_tiles) ? __ldcs(w_base0 + static_cast<size_t>(warp) * 32)
                       : make_uint4(0u, 0u, 0u, 0u);
  uint4 w1_cur =
      (warp < k_tiles) ? __ldcs(w_base1 + static_cast<size_t>(warp) * 32)
                       : make_uint4(0u, 0u, 0u, 0u);

  for (int32_t kt = warp; kt < k_tiles; kt += 4) {
    if constexpr (FUSE_SILU) {
      const uint4 wu0 = __ldcs(w_base0 + up_off + static_cast<size_t>(kt) * 32);
      const uint4 wu1 = __ldcs(w_base1 + up_off + static_cast<size_t>(kt) * 32);
      fp8_k64_mma_n16_m8_step_sm75(w0_cur, w1_cur, a_row, r0_ok, kt, t, s_row0,
                                   s_row1, block_k, acc0, acc1, acc2, acc3);
      const int32_t kt_nxt = kt + 4;
      if (kt_nxt < k_tiles) {
        w0_cur = __ldcs(w_base0 + static_cast<size_t>(kt_nxt) * 32);
        w1_cur = __ldcs(w_base1 + static_cast<size_t>(kt_nxt) * 32);
      }
      fp8_k64_mma_n16_m8_step_sm75(wu0, wu1, a_row, r0_ok, kt, t, s_row0_u,
                                   s_row1_u, block_k, uacc0, uacc1, uacc2,
                                   uacc3);
    } else {
      const int32_t kt_nxt = kt + 4;
      const uint4 w0_nxt =
          (kt_nxt < k_tiles)
              ? __ldcs(w_base0 + static_cast<size_t>(kt_nxt) * 32)
              : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w1_nxt =
          (kt_nxt < k_tiles)
              ? __ldcs(w_base1 + static_cast<size_t>(kt_nxt) * 32)
              : make_uint4(0u, 0u, 0u, 0u);
      fp8_k64_mma_n16_m8_step_sm75(w0_cur, w1_cur, a_row, r0_ok, kt, t, s_row0,
                                   s_row1, block_k, acc0, acc1, acc2, acc3);
      w0_cur = w0_nxt;
      w1_cur = w1_nxt;
    }
  }

  auto scatter_n16 = [&](float r0, float r1, float r2, float r3) {
    s_red[warp][2 * t][g] = r0;
    s_red[warp][2 * t + 1][g] = r1;
    s_red[warp][2 * t][8 + g] = r2;
    s_red[warp][2 * t + 1][8 + g] = r3;
  };
  scatter_n16(acc0, acc1, acc2, acc3);
  __syncthreads();

  if constexpr (FUSE_SILU) {
    float g_vals[4];
    const int32_t col = lane & 15;
    const int32_t m_half = lane >> 4;
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t row = m_half + i * 2;
        g_vals[i] = (row < m) ? (s_red[0][row][col] + s_red[1][row][col] +
                                 s_red[2][row][col] + s_red[3][row][col])
                              : 0.0f;
      }
    }
    __syncthreads();
    scatter_n16(uacc0, uacc1, uacc2, uacc3);
    __syncthreads();
    if (warp == 0) {
      const int32_t gcol = (nt0 << 3) + col;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t row = m_half + i * 2;
        if (row < m) {
          const float uv = s_red[0][row][col] + s_red[1][row][col] +
                           s_red[2][row][col] + s_red[3][row][col];
          out[static_cast<size_t>(row) * n_out + gcol] =
              __float2half_rn(silu_f32(g_vals[i]) * uv);
        }
      }
    }
  } else {
    if (warp != 0) return;
    const int32_t col = lane & 15;
    const int32_t m_half = lane >> 4;
    const int32_t gcol = (nt0 << 3) + col;
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + gcol)) : 0.0f;
    uint32_t dp_slot = 0u;
    if constexpr (DIRECT_PUSH) {
      dp_slot =
          (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t row = m_half + i * 2;
      half vh = __float2half_rn(0.0f);
      if (row < m) {
        const float val = s_red[0][row][col] + s_red[1][row][col] +
                          s_red[2][row][col] + s_red[3][row][col] + bval;
        vh = __float2half_rn(val);
        out[static_cast<size_t>(row) * n_out + gcol] = vh;
      }
      if constexpr (DIRECT_PUSH) {
        using onecat::sm70::nvfp4_detail::dp_escape_u16;
        const uint16_t e0 = dp_escape_u16(__half_as_ushort(vh));
        const uint16_t e1 = __shfl_down_sync(0xffffffffu, e0, 1);
        const uint32_t w0 =
            static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
        const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 2);
        const uint32_t w2 = __shfl_down_sync(0xffffffffu, w0, 4);
        const uint32_t w3 = __shfl_down_sync(0xffffffffu, w0, 6);
        if ((lane & 7) == 0 && row < m) {
          const int32_t nt = nt0 + ((lane >> 3) & 1);
          const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
          const size_t pack =
              static_cast<size_t>(row) * (n_out >> 3) + static_cast<size_t>(nt);
          uint4* const tx0 = (dp_slot == 0u) ? mb.slot0[0] : mb.slot1[0];
          if (push_world == 4) {
            uint4* const tx1 = (dp_slot == 0u) ? mb.slot0[1] : mb.slot1[1];
            uint4* const tx2 = (dp_slot == 0u) ? mb.slot0[2] : mb.slot1[2];
            const int p0 = ((nt >> 2) + row) % 3;
            uint4* const d0 = (p0 == 0) ? tx0 : ((p0 == 1) ? tx1 : tx2);
            uint4* const d1 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx0);
            uint4* const d2 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx0 : tx1);
            onecat::sm70::nvfp4_detail::dp_st_vol_v4(d0 + pack, pack_v4);
            onecat::sm70::nvfp4_detail::dp_st_vol_v4(d1 + pack, pack_v4);
            onecat::sm70::nvfp4_detail::dp_st_vol_v4(d2 + pack, pack_v4);
          } else {
            onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + pack, pack_v4);
          }
        }
      }
    }
  }
}

template <bool FUSE_SILU, bool DIRECT_PUSH>
__global__ __launch_bounds__(128, FUSE_SILU ? 4 : 6)
void fp8_turing_k4_n8_sm75_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_pre,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m, int32_t n_out, int32_t k,
    int32_t block_n, int32_t block_k,
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb, int32_t push_world) {
  __shared__ float s_red[4][32][FUSE_SILU ? 4 : 2];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t k_tiles = k >> 6;
  const int32_t k_blocks = ceil_div(k, block_k);
  const int32_t n_out_tiles = n_out >> 3;

  const uint4* w_base =
      w_pre + static_cast<size_t>(nt) * k_tiles * 32 + lane;
  const float* s_row =
      scales + static_cast<size_t>((nt << 3) / block_n) * k_blocks;
  const size_t up_w_off =
      FUSE_SILU ? (static_cast<size_t>(n_out_tiles) * k_tiles * 32) : 0u;
  const float* s_row_u =
      FUSE_SILU
          ? (scales +
             static_cast<size_t>(((nt + n_out_tiles) << 3) / block_n) * k_blocks)
          : s_row;

  const bool r0_ok = (g < m);
  const half* a_row = a + static_cast<size_t>(r0_ok ? g : 0) * k;

  float acc0 = 0.0f, acc1 = 0.0f;
  float uacc0 = 0.0f, uacc1 = 0.0f;

  uint4 w_cur = (warp < k_tiles) ? __ldcs(w_base + static_cast<size_t>(warp) * 32)
                                 : make_uint4(0u, 0u, 0u, 0u);

  for (int32_t kt = warp; kt < k_tiles; kt += 4) {
    if constexpr (FUSE_SILU) {
      const uint4 wu = __ldcs(w_base + up_w_off + static_cast<size_t>(kt) * 32);
      fp8_k64_mma_m8_step_sm75(w_cur, a_row, r0_ok, kt, t, s_row, block_k, acc0,
                               acc1);
      const int32_t kt_nxt = kt + 4;
      if (kt_nxt < k_tiles) {
        w_cur = __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32);
      }
      fp8_k64_mma_m8_step_sm75(wu, a_row, r0_ok, kt, t, s_row_u, block_k, uacc0,
                               uacc1);
    } else {
      const int32_t kt_nxt = kt + 4;
      const uint4 w_nxt =
          (kt_nxt < k_tiles) ? __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32)
                             : make_uint4(0u, 0u, 0u, 0u);
      fp8_k64_mma_m8_step_sm75(w_cur, a_row, r0_ok, kt, t, s_row, block_k, acc0,
                               acc1);
      w_cur = w_nxt;
    }
  }

  s_red[warp][lane][0] = acc0;
  s_red[warp][lane][1] = acc1;
  if constexpr (FUSE_SILU) {
    s_red[warp][lane][2] = uacc0;
    s_red[warp][lane][3] = uacc1;
  }
  __syncthreads();
  if (warp != 0) return;

  float v0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] +
             s_red[3][lane][0];
  float v1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] +
             s_red[3][lane][1];
  const int32_t col0 = (nt << 3) + 2 * t;
  if constexpr (FUSE_SILU) {
    const float u0 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] +
                     s_red[3][lane][2];
    const float u1 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] +
                     s_red[3][lane][3];
    v0 = silu_f32(v0) * u0;
    v1 = silu_f32(v1) * u1;
  } else if (bias != nullptr) {
    v0 += __half2float(__ldg(bias + col0));
    v1 += __half2float(__ldg(bias + col0 + 1));
  }

  const half h0 = __float2half_rn(v0);
  const half h1 = __float2half_rn(v1);
  if (r0_ok) {
    *reinterpret_cast<half2*>(out + static_cast<size_t>(g) * n_out + col0) =
        __halves2half2(h0, h1);
  }
  if constexpr (DIRECT_PUSH) {
    using onecat::sm70::nvfp4_detail::dp_escape_u16;
    const uint32_t w0 =
        static_cast<uint32_t>(dp_escape_u16(__half_as_ushort(h0))) |
        (static_cast<uint32_t>(dp_escape_u16(__half_as_ushort(h1))) << 16);
    const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 1);
    const uint32_t w2 = __shfl_down_sync(0xffffffffu, w0, 2);
    const uint32_t w3 = __shfl_down_sync(0xffffffffu, w0, 3);
    if (t == 0 && r0_ok) {
      const uint32_t gen =
          onecat::sm70::nvfp4_detail::dp_ld_cv_u32(mb.push_gen) + 1u;
      const uint32_t slot = gen & 1u;
      const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
      const size_t pack =
          static_cast<size_t>(g) * (n_out >> 3) + static_cast<size_t>(nt);
      uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
      if (push_world == 4) {
        uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
        uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
        const int p0 = ((nt >> 2) + g) % 3;
        uint4* const d0 = (p0 == 0) ? tx0 : ((p0 == 1) ? tx1 : tx2);
        uint4* const d1 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx0);
        uint4* const d2 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx0 : tx1);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d0 + pack, pack_v4);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d1 + pack, pack_v4);
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(d2 + pack, pack_v4);
      } else {
        onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + pack, pack_v4);
      }
    }
  }
}

__global__ __launch_bounds__(128, 6)
void fp8_turing_k4_n8_split4_sm75_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_pre,
    const float* __restrict__ scales, Fp8Split4Pod pod, int32_t m, int32_t k,
    int32_t block_n, int32_t block_k) {
  __shared__ float s_red[4][32][2];

  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t g = lane >> 2, t = lane & 3;
  const int32_t k_tiles = k >> 6;
  const int32_t k_blocks = ceil_div(k, block_k);

  const uint4* w_base = w_pre + static_cast<size_t>(nt) * k_tiles * 32 + lane;
  const float* s_row =
      scales + static_cast<size_t>((nt << 3) / block_n) * k_blocks;
  const bool r0_ok = (g < m);
  const half* a_row = a + static_cast<size_t>(r0_ok ? g : 0) * k;

  float acc0 = 0.0f, acc1 = 0.0f;
  uint4 w_cur = (warp < k_tiles) ? __ldcs(w_base + static_cast<size_t>(warp) * 32)
                                 : make_uint4(0u, 0u, 0u, 0u);
  for (int32_t kt = warp; kt < k_tiles; kt += 4) {
    const int32_t kt_nxt = kt + 4;
    const uint4 w_nxt =
        (kt_nxt < k_tiles) ? __ldcs(w_base + static_cast<size_t>(kt_nxt) * 32)
                           : make_uint4(0u, 0u, 0u, 0u);
    fp8_k64_mma_m8_step_sm75(w_cur, a_row, r0_ok, kt, t, s_row, block_k, acc0,
                             acc1);
    w_cur = w_nxt;
  }

  s_red[warp][lane][0] = acc0;
  s_red[warp][lane][1] = acc1;
  __syncthreads();
  if (warp != 0 || !r0_ok) return;

  const int32_t col0 = (nt << 3) + 2 * t;
  const half h0 = __float2half_rn(
      s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] +
      s_red[3][lane][0]);
  const half h1 = __float2half_rn(
      s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] +
      s_red[3][lane][1]);
  auto store_col = [&](int32_t col, half vh) {
    if (col < pod.e0) {
      if (pod.o0) pod.o0[static_cast<size_t>(g) * pod.w0 + col] = vh;
    } else if (col < pod.e1) {
      if (pod.o1) pod.o1[static_cast<size_t>(g) * pod.w1 + (col - pod.e0)] = vh;
    } else if (col < pod.e2) {
      if (pod.o2) pod.o2[static_cast<size_t>(g) * pod.w2 + (col - pod.e1)] = vh;
    } else {
      if (pod.o3) pod.o3[static_cast<size_t>(g) * pod.w3 + (col - pod.e2)] = vh;
    }
  };
  store_col(col0, h0);
  store_col(col0 + 1, h1);
}

// ============================================================================
// Turing m16n8k8 + ldmatrix FP8 Decode Kernel (M <= 32 via m_off tiling)
// ============================================================================
template <bool SplitK>
__global__ __launch_bounds__(128, 4) void fp8_turing_tc_decode_sm75_kernel(
    const half* __restrict__ a, const uint4* __restrict__ w_packed,
    const float* __restrict__ scales, const half* __restrict__ bias,
    void* __restrict__ out, int32_t m_chunk, int32_t m_off, int32_t n,
    int32_t k, int32_t block_n, int32_t block_k, int32_t num_splits) {
  constexpr int kBk = 64;
  constexpr int kStride = kBk + 8;  // 72 halfs = 144B (16B-aligned, 0 bank conflicts)
  __shared__ __align__(16) half s_a[16 * kStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n_tile_base = static_cast<int>(blockIdx.x) * 4 + warp;
  const int n_col_base = n_tile_base << 3;
  const bool warp_active = (n_col_base < n);

  const int k_tiles_total = k >> 6;
  const int split_id = SplitK ? static_cast<int>(blockIdx.y) : 0;
  const int kt_per_split = ceil_div(k_tiles_total, num_splits);
  const int kt_begin = split_id * kt_per_split;
  const int kt_end = min(k_tiles_total, kt_begin + kt_per_split);
  if (kt_begin >= kt_end) return;

  const int k_blocks_total = ceil_div(k, block_k);
  const int safe_n_col = warp_active ? n_col_base : 0;
  const int scale_n_idx = safe_n_col / block_n;
  const float* s_row =
      scales + static_cast<size_t>(scale_n_idx) * k_blocks_total;
  const uint4* w_tile_base =
      w_packed +
      static_cast<size_t>(warp_active ? n_tile_base : 0) * k_tiles_total * 32;

  const int a_row = tid >> 3;
  const int a_col8 = (tid & 7) << 3;
  const bool a_ok = (a_row < m_chunk);
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  auto load_a = [&](int kt) -> uint4 {
    return a_ok ? __ldg(reinterpret_cast<const uint4*>(
                      a + static_cast<size_t>(m_off + a_row) * k + (kt << 6) +
                      a_col8))
                : zero4;
  };

  uint4 ra_cur = load_a(kt_begin);
  *reinterpret_cast<uint4*>(&s_a[a_row * kStride + a_col8]) = ra_cur;
  __syncthreads();

  const int a_ld_r = lane & 15;
  const int a_ld_c = (lane >> 4) << 3;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int kt = kt_begin; kt < kt_end; ++kt) {
    uint4 ra_nxt = zero4;
    if (kt + 1 < kt_end) {
      ra_nxt = load_a(kt + 1);
    }
    const uint4 wv = __ldcs(w_tile_base + static_cast<size_t>(kt) * 32 + lane);
    const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};

    if (block_k >= 64) {
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint4 af = ldmatrix_x4<false>(
            smem_u32_addr(&s_a[a_ld_r * kStride + s * 16 + a_ld_c]));
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(wq[s], b0, b1);
        mma_m16n8k8_pair_f16_f32(p0, p1, p2, p3, af.x, af.y, af.z, af.w, b0,
                                 b1);
      }
      const float sc = __ldg(s_row + ((kt << 6) / block_k)) * 256.0f;
      acc0 = fmaf(p0, sc, acc0);
      acc1 = fmaf(p1, sc, acc1);
      acc2 = fmaf(p2, sc, acc2);
      acc3 = fmaf(p3, sc, acc3);
    } else if (block_k >= 32) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int s = sub * 2 + u;
          const uint4 af = ldmatrix_x4<false>(
              smem_u32_addr(&s_a[a_ld_r * kStride + s * 16 + a_ld_c]));
          uint32_t b0, b1;
          fp8x4_to_h2x2_unscaled(wq[s], b0, b1);
          mma_m16n8k8_pair_f16_f32(p0, p1, p2, p3, af.x, af.y, af.z, af.w, b0,
                                   b1);
        }
        const float sc =
            __ldg(s_row + (((kt << 6) + sub * 32) / block_k)) * 256.0f;
        acc0 = fmaf(p0, sc, acc0);
        acc1 = fmaf(p1, sc, acc1);
        acc2 = fmaf(p2, sc, acc2);
        acc3 = fmaf(p3, sc, acc3);
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        const uint4 af = ldmatrix_x4<false>(
            smem_u32_addr(&s_a[a_ld_r * kStride + s * 16 + a_ld_c]));
        uint32_t b0, b1;
        fp8x4_to_h2x2_unscaled(wq[s], b0, b1);
        mma_m16n8k8_pair_f16_f32(p0, p1, p2, p3, af.x, af.y, af.z, af.w, b0,
                                 b1);
        const float sc =
            __ldg(s_row + (((kt << 6) + s * 16) / block_k)) * 256.0f;
        acc0 = fmaf(p0, sc, acc0);
        acc1 = fmaf(p1, sc, acc1);
        acc2 = fmaf(p2, sc, acc2);
        acc3 = fmaf(p3, sc, acc3);
      }
    }
    if (kt + 1 < kt_end) {
      __syncthreads();
      *reinterpret_cast<uint4*>(&s_a[a_row * kStride + a_col8]) = ra_nxt;
      __syncthreads();
    }
  }

  if (!warp_active) return;
  const int c0 = n_col_base + 2 * t;
  const int c1 = c0 + 1;
  if constexpr (SplitK) {
    float* dst = static_cast<float*>(out) +
                 static_cast<size_t>(split_id) * m_chunk * n;
    if (g < m_chunk) {
      dst[static_cast<size_t>(g) * n + c0] = acc0;
      dst[static_cast<size_t>(g) * n + c1] = acc1;
    }
    if (g + 8 < m_chunk) {
      dst[static_cast<size_t>(g + 8) * n + c0] = acc2;
      dst[static_cast<size_t>(g + 8) * n + c1] = acc3;
    }
  } else {
    half* dst = static_cast<half*>(out) + static_cast<size_t>(m_off) * n;
    const float b0 = bias ? __half2float(__ldg(bias + c0)) : 0.0f;
    const float b1 = bias ? __half2float(__ldg(bias + c1)) : 0.0f;
    if (g < m_chunk) {
      dst[static_cast<size_t>(g) * n + c0] = __float2half_rn(acc0 + b0);
      dst[static_cast<size_t>(g) * n + c1] = __float2half_rn(acc1 + b1);
    }
    if (g + 8 < m_chunk) {
      dst[static_cast<size_t>(g + 8) * n + c0] = __float2half_rn(acc2 + b0);
      dst[static_cast<size_t>(g + 8) * n + c1] = __float2half_rn(acc3 + b1);
    }
  }
}

__global__ __launch_bounds__(256, 4) void fp8_splitk_reduce_fp16_sm75_kernel(
    const float* __restrict__ partials, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m_chunk, int32_t m_off, int32_t n,
    int32_t num_splits) {
  const size_t total = static_cast<size_t>(m_chunk) * n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  float sum = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    sum += partials[static_cast<size_t>(s) * total + idx];
  }
  if (bias) {
    const int32_t col = static_cast<int32_t>(idx % static_cast<size_t>(n));
    sum += __half2float(__ldg(bias + col));
  }
  out[static_cast<size_t>(m_off) * n + idx] = __float2half_rn(sum);
}

// ============================================================================
// High-Bandwidth Raw FP8_BLOCK128 Decode:
//   1. M == 1: 128-bit streaming uint4 __ldcs + half2 __hfma2 (560+ GB/s)
//   2. 2 <= M <= 16: Native Turing mma.m16n8k8 + ldmatrix_x4 BN=16, BK=64 TC
// ============================================================================

static __device__ __forceinline__ float fp8_dot16_raw_u4_h2(uint4 wq, uint4 a01,
                                                            uint4 a23) {
  uint32_t h0, h1, h2, h3;
  fp8x4_to_h2x2_unscaled(wq.x, h0, h1);
  fp8x4_to_h2x2_unscaled(wq.y, h2, h3);
  half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&h0),
                     *reinterpret_cast<const half2*>(&a01.x));
  p0 = __hfma2(*reinterpret_cast<const half2*>(&h1),
               *reinterpret_cast<const half2*>(&a01.y), p0);
  p0 = __hfma2(*reinterpret_cast<const half2*>(&h2),
               *reinterpret_cast<const half2*>(&a01.z), p0);
  p0 = __hfma2(*reinterpret_cast<const half2*>(&h3),
               *reinterpret_cast<const half2*>(&a01.w), p0);
  fp8x4_to_h2x2_unscaled(wq.z, h0, h1);
  fp8x4_to_h2x2_unscaled(wq.w, h2, h3);
  half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&h0),
                     *reinterpret_cast<const half2*>(&a23.x));
  p1 = __hfma2(*reinterpret_cast<const half2*>(&h1),
               *reinterpret_cast<const half2*>(&a23.y), p1);
  p1 = __hfma2(*reinterpret_cast<const half2*>(&h2),
               *reinterpret_cast<const half2*>(&a23.z), p1);
  p1 = __hfma2(*reinterpret_cast<const half2*>(&h3),
               *reinterpret_cast<const half2*>(&a23.w), p1);
  const float2 f0 = __half22float2(p0);
  const float2 f1 = __half22float2(p1);
  return (f0.x + f0.y) + (f1.x + f1.y);
}

template <bool FUSE_SILU>
__global__ __launch_bounds__(128, 6) void fp8_raw_gemv_m1_v16_sm75_kernel(
    const half* __restrict__ a, const uint8_t* __restrict__ w,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t n_out, int32_t k, int32_t block_n,
    int32_t block_k) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (col >= n_out) return;

  const int32_t k_u4 = k >> 4;
  const int32_t k_blocks = ceil_div(k, block_k);
  const float* s_row_g =
      scales + static_cast<size_t>(col / block_n) * k_blocks;
  const float* s_row_u =
      FUSE_SILU
          ? (scales + static_cast<size_t>((col + n_out) / block_n) * k_blocks)
          : s_row_g;
  const uint4* wg_u4 =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * k);
  const uint4* wu_u4 =
      FUSE_SILU
          ? reinterpret_cast<const uint4*>(
                w + static_cast<size_t>(col + n_out) * k)
          : wg_u4;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a);

  float acc = 0.0f;
  float uacc = 0.0f;

  if constexpr (FUSE_SILU) {
    for (int32_t iv = lane; iv < k_u4; iv += 32) {
      const uint4 wqg = __ldcs(wg_u4 + iv);
      const uint4 wqu = __ldcs(wu_u4 + iv);
      const uint4 a01 = __ldg(a_u4 + iv * 2);
      const uint4 a23 = __ldg(a_u4 + iv * 2 + 1);
      const int32_t kb = (block_k == 128)
                             ? (iv >> 3)
                             : ((block_k == 64)
                                    ? (iv >> 2)
                                    : ((block_k == 32)
                                           ? (iv >> 1)
                                           : ((iv << 4) / block_k)));
      const float scg = __ldg(s_row_g + kb) * 256.0f;
      const float scu = __ldg(s_row_u + kb) * 256.0f;
      acc = fmaf(fp8_dot16_raw_u4_h2(wqg, a01, a23), scg, acc);
      uacc = fmaf(fp8_dot16_raw_u4_h2(wqu, a01, a23), scu, uacc);
    }
    acc = warp_reduce_sum(acc);
    uacc = warp_reduce_sum(uacc);
    if (lane == 0) {
      out[col] = __float2half_rn(silu_f32(acc) * uacc);
    }
  } else {
    uint4 wq_cur =
        (lane < k_u4) ? __ldcs(wg_u4 + lane) : make_uint4(0u, 0u, 0u, 0u);
    for (int32_t iv = lane; iv < k_u4; iv += 32) {
      const int32_t iv_nxt = iv + 32;
      const uint4 wq_nxt = (iv_nxt < k_u4) ? __ldcs(wg_u4 + iv_nxt)
                                           : make_uint4(0u, 0u, 0u, 0u);
      const uint4 a01 = __ldg(a_u4 + iv * 2);
      const uint4 a23 = __ldg(a_u4 + iv * 2 + 1);
      const int32_t kb = (block_k == 128)
                             ? (iv >> 3)
                             : ((block_k == 64)
                                    ? (iv >> 2)
                                    : ((block_k == 32)
                                           ? (iv >> 1)
                                           : ((iv << 4) / block_k)));
      const float sc = __ldg(s_row_g + kb) * 256.0f;
      acc = fmaf(fp8_dot16_raw_u4_h2(wq_cur, a01, a23), sc, acc);
      wq_cur = wq_nxt;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      const float bval = bias ? __half2float(__ldg(bias + col)) : 0.0f;
      out[col] = __float2half_rn(acc + bval);
    }
  }
}

template <bool M_LE8, bool FUSE_SILU>
__global__ __launch_bounds__(128, FUSE_SILU ? 2 : 4)
void fp8_raw_tc_n16_sm75_kernel(
    const half* __restrict__ a, const uint8_t* __restrict__ w,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m, int32_t n_out, int32_t k,
    int32_t block_n, int32_t block_k) {
  constexpr int kMMax = M_LE8 ? 8 : 16;
  constexpr int kWRows = FUSE_SILU ? 32 : 16;
  constexpr int kRowsPerWarp = kWRows / 4;
  constexpr int kStride = 136;  // 128 + 8 pad (16B aligned, 0 bank conflicts)
  union SmemBuf {
    struct {
      half a[2][kMMax * kStride];
      half w[2][kWRows * kStride];
    } stage;
    float red[4][kMMax][17];
  };
  __shared__ __align__(16) SmemBuf smem;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) << 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t k_tiles = k >> 7;  // BK = 128 (full 128B warp-coalesced line!)
  const int32_t k_blocks = ceil_div(k, block_k);

  const float* s_row_g =
      scales + static_cast<size_t>(n_base / block_n) * k_blocks;
  const float* s_row_u =
      FUSE_SILU
          ? (scales + static_cast<size_t>((n_out + n_base) / block_n) * k_blocks)
          : s_row_g;

  // A[kMMax, 128] FP16: 16 threads/row x 16B = 256B contiguous/row (coalesced).
  const int32_t a_row0 = tid >> 4;
  const int32_t a_col8 = (tid & 15) << 3;
  const bool a0_valid = (a_row0 < m);
  const bool a1_valid = (!M_LE8) && ((a_row0 + 8) < m);

  // W[kWRows, 128] FP8: 32 lanes/row x 4B = 128B = 1 exact cacheline per warp!
  const uint8_t* w_base_ptrs[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const int32_t wl = warp * kRowsPerWarp + r;
    const int32_t wg =
        (FUSE_SILU && wl >= 16) ? (n_out + n_base + wl - 16) : (n_base + wl);
    w_base_ptrs[r] = w + static_cast<size_t>(wg) * k + (lane << 2);
  }

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  auto load_a = [&](int32_t kt, uint4& ra0, uint4& ra1) {
    const int32_t kb = (kt << 7) + a_col8;
    ra0 = a0_valid ? __ldg(reinterpret_cast<const uint4*>(
                         a + static_cast<size_t>(a_row0) * k + kb))
                   : z4;
    if constexpr (!M_LE8) {
      ra1 = a1_valid ? __ldg(reinterpret_cast<const uint4*>(
                           a + static_cast<size_t>(a_row0 + 8) * k + kb))
                     : z4;
    } else {
      ra1 = z4;
    }
  };
  auto load_w = [&](int32_t kt, uint32_t (&rw)[kRowsPerWarp]) {
    const size_t koff = static_cast<size_t>(kt) << 7;
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      rw[r] = __ldcs(reinterpret_cast<const uint32_t*>(w_base_ptrs[r] + koff));
    }
  };
  auto store_stage = [&](int32_t st, uint4 ra0, uint4 ra1,
                         const uint32_t (&rw)[kRowsPerWarp]) {
    *reinterpret_cast<uint4*>(smem.stage.a[st] + a_row0 * kStride + a_col8) =
        ra0;
    if constexpr (!M_LE8) {
      *reinterpret_cast<uint4*>(smem.stage.a[st] + (a_row0 + 8) * kStride +
                                a_col8) = ra1;
    }
    half* w_dst = smem.stage.w[st] + (warp * kRowsPerWarp) * kStride +
                  (lane << 2);
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      uint2 h01;
      fp8x4_to_h2x2_unscaled(rw[r], h01.x, h01.y);
      *reinterpret_cast<uint2*>(w_dst + r * kStride) = h01;
    }
  };

  uint4 ra0_cur = z4, ra1_cur = z4;
  uint32_t rw_cur[kRowsPerWarp];
  load_a(0, ra0_cur, ra1_cur);
  load_w(0, rw_cur);
  store_stage(0, ra0_cur, ra1_cur, rw_cur);
  __syncthreads();

  float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
  float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
  float uacc00 = 0.f, uacc01 = 0.f, uacc02 = 0.f, uacc03 = 0.f;
  float uacc10 = 0.f, uacc11 = 0.f, uacc12 = 0.f, uacc13 = 0.f;

  // Each warp reduces 32 K-elements (2 x k16) per BK=128 tile.
  const int32_t k_slice = warp << 5;
  const int32_t ld_r16 = lane & 15;
  const int32_t ld_c16_off = (lane >> 4) << 3;
  const int32_t ld_br8 = (lane & 7);
  const int32_t ld_bc8_off = ((lane >> 3) & 1) << 3;
  const int32_t ld_br16 = ((lane >> 4) << 3) + (lane & 7);

  for (int32_t kt = 0; kt < k_tiles; ++kt) {
    const int32_t st = kt & 1;
    uint4 ra0_nxt = z4, ra1_nxt = z4;
    uint32_t rw_nxt[kRowsPerWarp];
    if (kt + 1 < k_tiles) {
      load_a(kt + 1, ra0_nxt, ra1_nxt);
      load_w(kt + 1, rw_nxt);
    }

    const int32_t kb = (block_k == 128) ? kt : ((kt << 7) / block_k);
    const float sc_g = __ldg(s_row_g + kb) * 256.0f;
    const float sc_u = FUSE_SILU ? (__ldg(s_row_u + kb) * 256.0f) : 0.0f;
    const half* sa = smem.stage.a[st];
    const half* sw = smem.stage.w[st];

    if constexpr (M_LE8) {
      float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
      float up0 = 0.f, up1 = 0.f, up2 = 0.f, up3 = 0.f;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int32_t ks = k_slice + (sub << 4);
        const uint2 af = ldmatrix_x2<false>(
            smem_u32_addr(sa + ld_br8 * kStride + ks + ld_bc8_off));
        const uint4 wf = ldmatrix_x4<false>(
            smem_u32_addr(sw + ld_r16 * kStride + ks + ld_c16_off));
        mma_m16n8k8_pair_f16_f32(p0, p1, p2, p3, wf.x, wf.y, wf.z, wf.w, af.x,
                                 af.y);
        if constexpr (FUSE_SILU) {
          const uint4 wu = ldmatrix_x4<false>(
              smem_u32_addr(sw + (16 + ld_r16) * kStride + ks + ld_c16_off));
          mma_m16n8k8_pair_f16_f32(up0, up1, up2, up3, wu.x, wu.y, wu.z, wu.w,
                                   af.x, af.y);
        }
      }
      acc00 = fmaf(p0, sc_g, acc00);
      acc01 = fmaf(p1, sc_g, acc01);
      acc02 = fmaf(p2, sc_g, acc02);
      acc03 = fmaf(p3, sc_g, acc03);
      if constexpr (FUSE_SILU) {
        uacc00 = fmaf(up0, sc_u, uacc00);
        uacc01 = fmaf(up1, sc_u, uacc01);
        uacc02 = fmaf(up2, sc_u, uacc02);
        uacc03 = fmaf(up3, sc_u, uacc03);
      }
    } else {
      float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
      float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
      float up0 = 0.f, up1 = 0.f, up2 = 0.f, up3 = 0.f;
      float uq0 = 0.f, uq1 = 0.f, uq2 = 0.f, uq3 = 0.f;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int32_t ks = k_slice + (sub << 4);
        const uint4 af = ldmatrix_x4<false>(
            smem_u32_addr(sa + ld_r16 * kStride + ks + ld_c16_off));
        const uint4 wf = ldmatrix_x4<false>(
            smem_u32_addr(sw + ld_br16 * kStride + ks + ld_bc8_off));
        mma_m16n8k8_pair_f16_f32(p0, p1, p2, p3, af.x, af.y, af.z, af.w, wf.x,
                                 wf.y);
        mma_m16n8k8_pair_f16_f32(q0, q1, q2, q3, af.x, af.y, af.z, af.w, wf.z,
                                 wf.w);
        if constexpr (FUSE_SILU) {
          const uint4 wu = ldmatrix_x4<false>(
              smem_u32_addr(sw + (16 + ld_br16) * kStride + ks + ld_bc8_off));
          mma_m16n8k8_pair_f16_f32(up0, up1, up2, up3, af.x, af.y, af.z, af.w,
                                   wu.x, wu.y);
          mma_m16n8k8_pair_f16_f32(uq0, uq1, uq2, uq3, af.x, af.y, af.z, af.w,
                                   wu.z, wu.w);
        }
      }
      acc00 = fmaf(p0, sc_g, acc00);
      acc01 = fmaf(p1, sc_g, acc01);
      acc02 = fmaf(p2, sc_g, acc02);
      acc03 = fmaf(p3, sc_g, acc03);
      acc10 = fmaf(q0, sc_g, acc10);
      acc11 = fmaf(q1, sc_g, acc11);
      acc12 = fmaf(q2, sc_g, acc12);
      acc13 = fmaf(q3, sc_g, acc13);
      if constexpr (FUSE_SILU) {
        uacc00 = fmaf(up0, sc_u, uacc00);
        uacc01 = fmaf(up1, sc_u, uacc01);
        uacc02 = fmaf(up2, sc_u, uacc02);
        uacc03 = fmaf(up3, sc_u, uacc03);
        uacc10 = fmaf(uq0, sc_u, uacc10);
        uacc11 = fmaf(uq1, sc_u, uacc11);
        uacc12 = fmaf(uq2, sc_u, uacc12);
        uacc13 = fmaf(uq3, sc_u, uacc13);
      }
    }

    if (kt + 1 < k_tiles) {
      store_stage(st ^ 1, ra0_nxt, ra1_nxt, rw_nxt);
      __syncthreads();
    }
  }

  __syncthreads();
  const int32_t out_r = tid >> 4;
  const int32_t out_c = tid & 15;
  const int32_t gcol = n_base + out_c;

  if constexpr (M_LE8) {
    auto scatter_m8 = [&](float r0, float r1, float r2, float r3) {
      smem.red[warp][2 * t][g] = r0;
      smem.red[warp][2 * t + 1][g] = r1;
      smem.red[warp][2 * t][8 + g] = r2;
      smem.red[warp][2 * t + 1][8 + g] = r3;
    };
    scatter_m8(acc00, acc01, acc02, acc03);
    __syncthreads();
    float gv = (smem.red[0][out_r][out_c] + smem.red[1][out_r][out_c]) +
               (smem.red[2][out_r][out_c] + smem.red[3][out_r][out_c]);
    if constexpr (FUSE_SILU) {
      __syncthreads();
      scatter_m8(uacc00, uacc01, uacc02, uacc03);
      __syncthreads();
      const float uv = (smem.red[0][out_r][out_c] + smem.red[1][out_r][out_c]) +
                       (smem.red[2][out_r][out_c] + smem.red[3][out_r][out_c]);
      if (out_r < m) {
        out[static_cast<size_t>(out_r) * n_out + gcol] =
            __float2half_rn(silu_f32(gv) * uv);
      }
    } else if (out_r < m) {
      if (bias) gv += __half2float(__ldg(bias + gcol));
      out[static_cast<size_t>(out_r) * n_out + gcol] = __float2half_rn(gv);
    }
  } else {
    auto scatter_m16 = [&](float r00, float r01, float r02, float r03,
                           float r10, float r11, float r12, float r13) {
      smem.red[warp][g][2 * t] = r00;
      smem.red[warp][g][2 * t + 1] = r01;
      smem.red[warp][g + 8][2 * t] = r02;
      smem.red[warp][g + 8][2 * t + 1] = r03;
      smem.red[warp][g][8 + 2 * t] = r10;
      smem.red[warp][g][8 + 2 * t + 1] = r11;
      smem.red[warp][g + 8][8 + 2 * t] = r12;
      smem.red[warp][g + 8][8 + 2 * t + 1] = r13;
    };
    scatter_m16(acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13);
    __syncthreads();
    const int32_t r1 = out_r + 8;
    float gv0 = (smem.red[0][out_r][out_c] + smem.red[1][out_r][out_c]) +
                (smem.red[2][out_r][out_c] + smem.red[3][out_r][out_c]);
    float gv1 = (smem.red[0][r1][out_c] + smem.red[1][r1][out_c]) +
                (smem.red[2][r1][out_c] + smem.red[3][r1][out_c]);
    if constexpr (FUSE_SILU) {
      __syncthreads();
      scatter_m16(uacc00, uacc01, uacc02, uacc03, uacc10, uacc11, uacc12,
                  uacc13);
      __syncthreads();
      const float uv0 =
          (smem.red[0][out_r][out_c] + smem.red[1][out_r][out_c]) +
          (smem.red[2][out_r][out_c] + smem.red[3][out_r][out_c]);
      const float uv1 = (smem.red[0][r1][out_c] + smem.red[1][r1][out_c]) +
                        (smem.red[2][r1][out_c] + smem.red[3][r1][out_c]);
      if (out_r < m) {
        out[static_cast<size_t>(out_r) * n_out + gcol] =
            __float2half_rn(silu_f32(gv0) * uv0);
      }
      if (r1 < m) {
        out[static_cast<size_t>(r1) * n_out + gcol] =
            __float2half_rn(silu_f32(gv1) * uv1);
      }
    } else {
      const float bval = bias ? __half2float(__ldg(bias + gcol)) : 0.0f;
      if (out_r < m) {
        out[static_cast<size_t>(out_r) * n_out + gcol] =
            __float2half_rn(gv0 + bval);
      }
      if (r1 < m) {
        out[static_cast<size_t>(r1) * n_out + gcol] =
            __float2half_rn(gv1 + bval);
      }
    }
  }
}

// Coalesced raw row-major FP8 E4M3 GEMV (M=1..8 or tiled fallback for any M).
template <int M_MAX>
__global__ __launch_bounds__(128, (M_MAX <= 4) ? 6 : 4)
void fp8_raw_gemv_sm75_kernel(
    const half* __restrict__ a, const uint8_t* __restrict__ w,
    const float* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ out, int32_t m_chunk, int32_t m_off, int32_t n,
    int32_t k, int32_t block_n, int32_t block_k) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= n) return;

  const int k_blocks = ceil_div(k, block_k);
  const float* s_row = scales + static_cast<size_t>(col / block_n) * k_blocks;
  const uint8_t* w_row = w + static_cast<size_t>(col) * k;

  float acc[M_MAX];
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) acc[r] = 0.0f;

  for (int kb = 0; kb < k_blocks; ++kb) {
    const int k0 = kb * block_k;
    const int k1 = min(k, k0 + block_k);
    const float sc = __ldg(s_row + kb) * 256.0f;
    float sub[M_MAX];
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) sub[r] = 0.0f;
    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(w_row + k0) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a) & 7u) == 0u) && ((k & 3) == 0) &&
        ((k0 & 3) == 0);
    for (int i = k0 + lane * 4; i < k1; i += 128) {
      if (aligned4 && i + 4 <= k1) {
        const uint32_t q4 = __ldcs(reinterpret_cast<const uint32_t*>(w_row + i));
        uint32_t h0, h1;
        fp8x4_to_h2x2_unscaled(q4, h0, h1);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
#pragma unroll
        for (int r = 0; r < M_MAX; ++r) {
          if (r < m_chunk) {
            const uint2 av = __ldg(reinterpret_cast<const uint2*>(
                a + static_cast<size_t>(m_off + r) * k + i));
            const float2 a0 =
                __half22float2(*reinterpret_cast<const half2*>(&av.x));
            const float2 a1 =
                __half22float2(*reinterpret_cast<const half2*>(&av.y));
            sub[r] = fmaf(a0.x, w0.x,
                          fmaf(a0.y, w0.y,
                               fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sub[r]))));
          }
        }
      } else {
        const int jend = min(i + 4, k1);
        for (int j = i; j < jend; ++j) {
          const float wv =
              onecat::sm70::fp8_e4m3_to_f32(w_row[j]) * (1.0f / 256.0f);
#pragma unroll
          for (int r = 0; r < M_MAX; ++r) {
            if (r < m_chunk) {
              sub[r] = fmaf(
                  __half2float(__ldg(a + static_cast<size_t>(m_off + r) * k + j)),
                  wv, sub[r]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < M_MAX; ++r) {
      if (r < m_chunk) acc[r] = fmaf(sub[r], sc, acc[r]);
    }
  }

  const float bval = bias ? __half2float(__ldg(bias + col)) : 0.0f;
#pragma unroll
  for (int r = 0; r < M_MAX; ++r) {
    if (r < m_chunk) {
      float s = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
      }
      if (lane == 0) {
        out[static_cast<size_t>(m_off + r) * n + col] =
            __float2half_rn(s + bval);
      }
    }
  }
}

// Dequantize Turing-prepacked FP8 slice [n_off .. n_off+n_slice, K] -> FP16.
__global__ __launch_bounds__(256, 4) void fp8_prepacked_dequant_slice_sm75_kernel(
    const uint4* __restrict__ w_packed, const float* __restrict__ scales,
    half* __restrict__ dst_fp16, int32_t n_off, int32_t n_slice, int32_t k,
    int32_t block_n, int32_t block_k) {
  const int32_t k_tiles = k >> 6;
  const int32_t n_tiles_slice = n_slice >> 3;
  const int32_t n_tile_off = n_off >> 3;
  const int64_t total_lanes =
      static_cast<int64_t>(n_tiles_slice) * k_tiles * 32;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_lanes) return;

  const int32_t lane = static_cast<int32_t>(idx & 31);
  const int64_t tile_idx = idx >> 5;
  const int32_t kt = static_cast<int32_t>(tile_idx % k_tiles);
  const int32_t nt_local = static_cast<int32_t>(tile_idx / k_tiles);
  const int32_t nt = n_tile_off + nt_local;

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t col_local = (nt_local << 3) + g;
  const int32_t col_global = n_off + col_local;
  const int32_t k_base = kt << 6;

  const uint4 wv = __ldcs(
      w_packed + (static_cast<size_t>(nt) * k_tiles + kt) * 32 + lane);
  const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};
  const int32_t k_blocks = ceil_div(k, block_k);
  const float* s_row =
      scales + static_cast<size_t>(col_global / block_n) * k_blocks;
  half* out_row = dst_fp16 + static_cast<size_t>(col_local) * k + k_base;

  const float sc_tile =
      (block_k >= 64) ? (__ldg(s_row + (k_base / block_k)) * 256.0f) : 0.0f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int32_t ko = s * 16 + t * 2;
    const float sc =
        (block_k >= 64)
            ? sc_tile
            : (__ldg(s_row + (k_base + s * 16) / block_k) * 256.0f);
    uint32_t h0, h1;
    fp8x4_to_h2x2_unscaled(wq[s], h0, h1);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
    *reinterpret_cast<half2*>(out_row + ko) =
        __floats2half2_rn(f0.x * sc, f0.y * sc);
    *reinterpret_cast<half2*>(out_row + ko + 8) =
        __floats2half2_rn(f1.x * sc, f1.y * sc);
  }
}

// Vectorized 8-elem/thread dequant for aligned raw FP8 block weights.
__global__ __launch_bounds__(256, 4) void fp8_raw_dequant_vec8_slice_sm75_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    half* __restrict__ dst_fp16, int32_t n_off, int32_t n_slice, int32_t k,
    int32_t block_n, int32_t block_k) {
  const int32_t k_vec = k >> 3;
  const int32_t k_blocks = ceil_div(k, block_k);
  const int32_t kv = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (kv >= k_vec) return;
  const int32_t col_k = kv << 3;
  const int32_t kb = col_k / block_k;

  for (int32_t rl = static_cast<int32_t>(blockIdx.y); rl < n_slice;
       rl += static_cast<int32_t>(gridDim.y)) {
    const int32_t rg = n_off + rl;
    const float sc =
        __ldg(scales + static_cast<size_t>(rg / block_n) * k_blocks + kb) *
        256.0f;
    const uint2 q8 = __ldcs(
        reinterpret_cast<const uint2*>(w + static_cast<size_t>(rg) * k + col_k));
    uint32_t h0, h1, h2, h3;
    fp8x4_to_h2x2_unscaled(q8.x, h0, h1);
    fp8x4_to_h2x2_unscaled(q8.y, h2, h3);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h3));
    const half2 r0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    const half2 r1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    const half2 r2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    const half2 r3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&r0);
    out4.y = *reinterpret_cast<const uint32_t*>(&r1);
    out4.z = *reinterpret_cast<const uint32_t*>(&r2);
    out4.w = *reinterpret_cast<const uint32_t*>(&r3);
    *reinterpret_cast<uint4*>(dst_fp16 + static_cast<size_t>(rl) * k + col_k) =
        out4;
  }
}

// Scalar dequantize for arbitrary ragged raw FP8 shapes (e.g. 2044x4100, 6x48).
__global__ __launch_bounds__(256, 4) void fp8_raw_dequant_slice_sm75_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    half* __restrict__ dst_fp16, int32_t n_off, int32_t n_slice, int32_t k,
    int32_t block_n, int32_t block_k) {
  const int64_t total = static_cast<int64_t>(n_slice) * k;
  const int32_t k_blocks = ceil_div(k, block_k);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t row_local = static_cast<int32_t>(idx / k);
    const int32_t col_k =
        static_cast<int32_t>(idx - static_cast<int64_t>(row_local) * k);
    const int32_t row_global = n_off + row_local;
    const float sc =
        __ldg(scales + static_cast<size_t>(row_global / block_n) * k_blocks +
              (col_k / block_k));
    const uint8_t b = w[static_cast<size_t>(row_global) * k + col_k];
    dst_fp16[idx] = __float2half_rn(onecat::sm70::fp8_e4m3_to_f32(b) * sc);
  }
}

__global__ __launch_bounds__(256, 4) void add_bias_fp16_sm75_kernel(
    half* __restrict__ out, const half* __restrict__ bias, int32_t m,
    int32_t n) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % static_cast<size_t>(n));
  out[idx] =
      __float2half_rn(__half2float(out[idx]) + __half2float(__ldg(bias + col)));
}

__global__ __launch_bounds__(256, 4) void copy_subcols_fp16_sm75_kernel(
    const half* __restrict__ src, int32_t src_ld, half* __restrict__ dst,
    int32_t dst_ld, int32_t m, int32_t cols) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (r < m && c < cols) {
    dst[static_cast<size_t>(r) * dst_ld + c] =
        __ldg(src + static_cast<size_t>(r) * src_ld + c);
  }
}

__global__ __launch_bounds__(256, 4) void fp8_direct_push_copy_sm75_kernel(
    const half* __restrict__ src, int32_t m, int32_t n_out,
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb, int32_t push_world) {
  const size_t total = static_cast<size_t>(m) * (n_out >> 3);
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  const uint32_t gen =
      onecat::sm70::nvfp4_detail::dp_ld_cv_u32(mb.push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src) + idx * 8u;
  using onecat::sm70::nvfp4_detail::dp_escape_u16;
  const uint32_t w0 = static_cast<uint32_t>(dp_escape_u16(u16[0])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[1])) << 16);
  const uint32_t w1 = static_cast<uint32_t>(dp_escape_u16(u16[2])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[3])) << 16);
  const uint32_t w2 = static_cast<uint32_t>(dp_escape_u16(u16[4])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[5])) << 16);
  const uint32_t w3 = static_cast<uint32_t>(dp_escape_u16(u16[6])) |
                      (static_cast<uint32_t>(dp_escape_u16(u16[7])) << 16);
  const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
  uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
  if (push_world == 4) {
    uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
    uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx, pack_v4);
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx, pack_v4);
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx, pack_v4);
  } else {
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx, pack_v4);
  }
}

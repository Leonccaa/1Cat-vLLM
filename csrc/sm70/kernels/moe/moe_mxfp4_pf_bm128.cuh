// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 SM70 prompt kernel of the MXFP4/NVFP4 LatentMoE: up to
// 128 tokens of one expert a tile, Volta HMMA884 on QPN weights (256 threads,
// 2 CTAs/SM, 32 KiB SMEM, regs <= 128, lmem == 0B).
//   - A tile of more than 64 tokens takes blocks of 2 x 64 tokens by 4 x 32
//     columns. A smaller one takes blocks of 8 x 32 columns, so its
//     activations are staged once for twice as many columns; every second
//     block of its row has nothing to do.
//   - The activations, codes and scales of the next step (32 k), and of the one
//     after it where registers allow, are on their way while a step is
//     computed. A warp then waits for neither memory nor shared-memory loads
//     inside the multiplies.
//   - The step stays a loop. A scheduler's first instruction cache holds about
//     768 instructions, and a body unrolled past that waits for fetches. W1's
//     clamped ReLU^2 runs as the outputs are copied out for the same reason.
//   - Registers are tight beside the sums of eight groups. What the outputs
//     need waits in shared memory, and places in the inputs are 32 bits wide.
//   - K order, FP32 accumulation and rounding are the same for every tile, so
//     a token's bits do not depend on the other tokens of its prompt.
#pragma once

#include "moe_mxfp4_decode_bm16.cuh"

#include <type_traits>

namespace onecat::sm70::moe_detail {

template <bool IsW1, bool IsNvfp4>
__global__ __launch_bounds__(256, 2) void moe_latent_pf_bm128_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    half* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int N, int K, int topk,
    float clamp_limit) {
  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int pos0 = goff[grp] + tile_base[t_idx];
  const int rows = min(128, goff[grp + 1] - pos0);
  if (rows <= 0 || (rows <= 64 && (blockIdx.x & 1))) return;
  const int e = gids[grp];

  // Two steps of activations, [step & 1][8 rows][8 k][row]; the outputs after
  // the last step, [8 rows][32 columns][row][8 columns].
  constexpr int kStage = 512;
  __shared__ __align__(16) uint4 sm[4 * kStage];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_tiles = N >> 5;
  const int tn0 = static_cast<int>(blockIdx.x) * 4;

  // This warp's share of a tile: a piece of 32 columns, and in groups of 8 rows
  // all of a wide tile or the first or second half of a tall one. Both halves
  // take as many groups: each number has a loop of its own with the block's
  // barriers in it, and all warps have to reach the same ones. With an odd
  // number the second half's last group lies past the tile, like a group's
  // unset rows, and is never written out.
  struct Share {
    int tn, g0, groups;
    bool wide, valid;
  };
  auto share_of = [&](int tile_rows) {
    Share v;
    v.wide = tile_rows <= 64;
    v.tn = v.wide ? wid : wid & 3;
    v.valid = tn0 + v.tn < n_tiles;
    const int groups = (tile_rows + 7) >> 3, half_up = (groups + 1) >> 1;
    const bool second = !v.wide && wid >= 4;
    v.g0 = second ? half_up : 0;
    v.groups = v.wide ? groups : half_up;
    return v;
  };
  const Share mine = share_of(rows);

  // Every thread brings 8 k of two rows. Rows past the tile stay unset: they
  // are multiplied with the rest of their group and never written out.
  // Places count what is read there (uint4, uint2, scales). They are unsigned:
  // the compiler may split a signed sum, and then keeps a 64-bit pointer.
  constexpr uint32_t kNone = ~0u;
  const uint4* const acts = reinterpret_cast<const uint4*>(src_act);
  auto act_row = [&](int row) -> uint32_t {
    if (row >= rows) return kNone;
    const int pos = pos0 + row;
    const int src = IsW1 ? bm16_fast_div_topk(perm[pos], topk) : pos;
    return src * (K >> 3) + (lane >> 3);
  };
  const uint32_t act0 = act_row(wid * 8 + (lane & 7));
  const uint32_t act1 = act_row(wid * 8 + (lane & 7) + 64);

  const int w_tile = e * n_tiles + (mine.valid ? tn0 + mine.tn : 0);
  const uint32_t code0 = w_tile * (K >> 4) * 32 + lane;
  const uint32_t scale0 = IsNvfp4 ? code0 : w_tile * (K >> 5) * 32 + lane;
  const int n_steps = K >> 5;

  // What the outputs need, in the half of the shared memory that the steps do
  // not use.
  int4* const kept = reinterpret_cast<int4*>(sm + 2 * kStage);
  if (tid == 0) {
    *kept = make_int4(
        pos0, rows, __float_as_int(bm16_ep_scale<IsNvfp4>(gscales, e)), 0);
  }
  int4 end;

  // The codes and scales of 32 k; NVFP4 has a scale for each half of them.
  struct Weights {
    uint2 codes[2];
    uint32_t scales;
  };
  struct Step {
    uint4 a0, a1;
    uint2 codes[2];
    uint32_t scales[2];
    __device__ __forceinline__ Weights weights() const {
      return {{codes[0], codes[1]},
              IsNvfp4 ? scales[0] | (scales[1] << 8) : scales[0]};
    }
  };
  auto load = [&](Step& v, uint32_t s) {
    if (act0 != kNone) v.a0 = __ldg(acts + (act0 + s * 4));
    if (act1 != kNone) v.a1 = __ldg(acts + (act1 + s * 4));
    const uint2* const codes =
        reinterpret_cast<const uint2*>(qcodes) + (code0 + s * 64);
    v.codes[0] = __ldcs(codes);
    v.codes[1] = __ldcs(codes + 32);
    const uint8_t* const scales = qscales + (scale0 + s * (IsNvfp4 ? 64 : 32));
    v.scales[0] = __ldg(scales);
    if constexpr (IsNvfp4) v.scales[1] = __ldg(scales + 32);
  };
  auto stage = [&](const Step& v, int s) {
    uint4* const dst = sm + (s & 1) * kStage + wid * 32 + lane;
    if (act0 != kNone) dst[0] = v.a0;
    if (act1 != kNone) dst[kStage / 2] = v.a1;
  };

  auto compute = [&](auto groups_tag, auto ahead_tag) {
    constexpr int G = decltype(groups_tag)::value;
    constexpr int kAhead = decltype(ahead_tag)::value;
    float acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    const int frag_row = mine.g0 * 32 + (lane & 3) + ((lane & 16) ? 4 : 0);
    auto multiply = [&](const Weights& w, int s) {
      const uint4* const a = sm + (s & 1) * kStage + frag_row;
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const uint2 codes = w.codes[k8 >> 1];
        const uint8_t scale = static_cast<uint8_t>(
            IsNvfp4 ? w.scales >> ((k8 >> 1) * 8) : w.scales);
        const half2 sca = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(scale)
                                  : qpn_e8m0_to_half2(scale);
        half2 b[4];
        qpn_dequant8_tm((k8 & 1) ? codes.y : codes.x, sca, b[0], b[1], b[2],
                        b[3]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&b[0]);
        const uint32_t b23 = *reinterpret_cast<const uint32_t*>(&b[1]);
        const uint32_t b45 = *reinterpret_cast<const uint32_t*>(&b[2]);
        const uint32_t b67 = *reinterpret_cast<const uint32_t*>(&b[3]);
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const uint4 av = a[g * 32 + k8 * 8];
          ONECAT_QPN_MMA_8N8K4(acc[g], av.x, av.y, b01, b23);
          ONECAT_QPN_MMA_8N8K4(acc[g], av.z, av.w, b45, b67);
        }
      }
    };

    Weights cur;
    Step next0, next1;
    {
      Step step0;
      load(step0, 0);
      if (1 < n_steps) load(next0, 1);
      if (kAhead == 2 && 2 < n_steps) load(next1, 2);
      stage(step0, 0);
      cur = step0.weights();
    }
    __syncthreads();
#pragma unroll 1
    for (int s = 0;;) {
      multiply(cur, s);
      if (++s == n_steps) break;
      stage(next0, s);
      cur = next0.weights();
      if (s + kAhead < n_steps) load(next0, s + kAhead);
      __syncthreads();
      if constexpr (kAhead == 2) {
        multiply(cur, s);
        if (++s == n_steps) break;
        stage(next1, s);
        cur = next1.weights();
        if (s + 2 < n_steps) load(next1, s + 2);
        __syncthreads();
      }
    }
    end = *kept;
    __syncthreads();
    const Share part = share_of(end.y);
    if (!part.valid) return;

    // Rows 4..7 of a group swap the halves of every 8 columns: no two of a
    // warp's writes then meet in one shared-memory bank.
    const float ep_sc = __int_as_float(end.z);
    const int r0 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c0 = ((lane >> 2) & 3) * 4 + ((lane & 2) >> 1);
    const int swap = (lane & 16) ? 2 : 0;
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int r = r0 + 2 * v;
        if ((part.g0 + g) * 8 + r >= end.y) continue;
        const float* const c = acc[g] + 2 * v;
        half2* const dst = reinterpret_cast<half2*>(sm) +
                           ((part.g0 + g) * (part.wide ? 8 : 4) + part.tn) *
                               128 +
                           r * 16;
        dst[c0 ^ swap] = __floats2half2_rn(c[0] * ep_sc, c[1] * ep_sc);
        dst[(c0 + 2) ^ swap] = __floats2half2_rn(c[4] * ep_sc, c[5] * ep_sc);
      }
    }
  };

  // Two steps of look-ahead fit beside the sums of up to four groups. MXFP4
  // reads half the scales and gains nothing from the second.
  using One = std::integral_constant<int, 1>;
  using Ahead = std::integral_constant<int, IsNvfp4 ? 2 : 1>;
  switch (mine.groups) {
    case 1: compute(std::integral_constant<int, 1>{}, Ahead{}); break;
    case 2: compute(std::integral_constant<int, 2>{}, Ahead{}); break;
    case 3: compute(std::integral_constant<int, 3>{}, Ahead{}); break;
    case 4: compute(std::integral_constant<int, 4>{}, Ahead{}); break;
    case 5: compute(std::integral_constant<int, 5>{}, One{}); break;
    case 6: compute(std::integral_constant<int, 6>{}, One{}); break;
    case 7: compute(std::integral_constant<int, 7>{}, One{}); break;
    default: compute(std::integral_constant<int, 8>{}, One{}); break;
  }
  __syncthreads();

  const int col8_bits = end.y <= 64 ? 5 : 4;
#pragma unroll 1
  for (int i = tid; i < end.y << col8_bits; i += 256) {
    const int row = i >> col8_bits;
    const int col8 = i & ((1 << col8_bits) - 1);
    const int col = tn0 * 32 + col8 * 8;
    if (col >= N) continue;
    uint4 v = sm[(((row >> 3) << (col8_bits - 2)) + (col8 >> 2)) * 32 +
                 (row & 7) * 4 + (col8 & 3)];
    if (row & 4) v = make_uint4(v.z, v.w, v.x, v.y);
    if constexpr (IsW1) {
      half2* const h = reinterpret_cast<half2*>(&v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        h[p] = __floats2half2_rn(
            bm16_clamped_relu2_of_half(__low2float(h[p]), clamp_limit),
            bm16_clamped_relu2_of_half(__high2float(h[p]), clamp_limit));
      }
    }
    *reinterpret_cast<uint4*>(dst_out + static_cast<size_t>(end.x + row) * N +
                              col) = v;
  }
}

}  // namespace onecat::sm70::moe_detail

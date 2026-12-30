// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1CatRT V2 — Turing SM75 fused MoE router for more than 8 rows: router + shared gate/up GEMM for
// shared_inter 128, multi-CTA top 8 and the route plan from the expert ids. Included inside the
// anonymous namespace of moe_router_fused_sm75.cu.
#pragma once

// Zero-atomic router + shared gate/up GEMM for shared_inter 128 above 16 rows. Each CTA loops over its
// 16-row chunks with __ldg, so the 2 MB of router and shared weights stay in the caches.
template <int Groups>
__global__ __launch_bounds__(256, 2)
void skinny_moe_router_shared_up_gemm_m512_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, int m) {
  constexpr int K = 2048;
  constexpr int ROUTER_N = 256;
  constexpr int kInter = 128;
  constexpr int HALF_TILES = kInter / 32;
  constexpr int kGroups = K / 16;
  constexpr int kSplitGroups = kGroups / 8;
  constexpr int kRQuadGroups = kGroups / 4;
  constexpr int kRWarpGroups = kRQuadGroups / 8;
  constexpr int kRowTile = Groups * 8;

  __shared__ struct {
    float g[8][8][8];
    float u[8][8][8];
  } sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_stride = static_cast<int>(gridDim.y) * kRowTile;

  if (blockIdx.x < 32) {
    const int col_tile = static_cast<int>(blockIdx.x);
    const int g_begin = warp * kRWarpGroups;
    for (int row_base = static_cast<int>(blockIdx.y) * kRowTile; row_base < m;
         row_base += row_stride) {
      static_assert(Groups == 2, "one instruction covers two blocks of 8 rows");
      const int g = lane >> 2, t = lane & 3;
      float c[4] = {};
      rsp_sm75_router_rows<kRWarpGroups, false>(c, x, rw, col_tile, g_begin, row_base, m, g, t);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int gm = min(8, m - (row_base + p * 8));
        if (gm <= 0) break;
        rsp_sm75_put_cols(&sm.g[warp][0][0], c[2 * p], c[2 * p + 1], g, t);
        __syncthreads();
        if (tid < 64) {
          const int rr = tid >> 3, cc = tid & 7;
          if (rr < gm) {
            float sum = sm.g[0][rr][cc];
#pragma unroll
            for (int k = 1; k < 8; ++k) sum = __fadd_rn(sum, sm.g[k][rr][cc]);
            router_out[static_cast<size_t>(row_base + p * 8 + rr) * ROUTER_N +
                       col_tile * 8 + cc] = __float2half_rn(sum);
          }
        }
        __syncthreads();
      }
    }
  } else {
    const int su_idx = static_cast<int>(blockIdx.x) - 32;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    for (int row_base = static_cast<int>(blockIdx.y) * kRowTile; row_base < m;
         row_base += row_stride) {
      const int g = lane >> 2, t = lane & 3;
      const int g_first = warp * kSplitGroups;
      const uint4* sw4 = reinterpret_cast<const uint4*>(sw) + target_quad * 8 + g;
      float c[Groups][4] = {};
      rsp_sm75_shared_rows<Groups, false>(
          c, x, sw4 + (static_cast<size_t>(tile) * kGroups + g_first) * 64,
          sw4 + (static_cast<size_t>(tile + HALF_TILES) * kGroups + g_first) * 64, g_first,
          row_base, m, g, t);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int gm = min(8, m - (row_base + p * 8));
        if (gm <= 0) break;
        rsp_sm75_put_rows(&sm.g[warp][0][0], c[p][0], c[p][1], g, t);
        rsp_sm75_put_rows(&sm.u[warp][0][0], c[p][2], c[p][3], g, t);
        __syncthreads();
        if (tid < 64) {
          const int rr_t = tid >> 3, cc_t = tid & 7;
          if (rr_t < gm) {
            float gate = sm.g[0][rr_t][cc_t];
            float up = sm.u[0][rr_t][cc_t];
#pragma unroll
            for (int s = 1; s < 8; ++s) {
              gate = __fadd_rn(gate, sm.g[s][rr_t][cc_t]);
              up = __fadd_rn(up, sm.u[s][rr_t][cc_t]);
            }
            const half gate_h = __float2half_rn(gate);
            const half up_h = __float2half_rn(up);
            const float value = __half2float(gate_h);
            const half activated =
                __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
            shared_out[static_cast<size_t>(row_base + p * 8 + rr_t) * kInter +
                       tile * 32 + target_quad * 8 + cc_t] =
                __hmul(activated, up_h);
          }
        }
        __syncthreads();
      }
    }
  }
}

// Stage 1: Multi-CTA parallel Top-K Softmax (1 warp per token across all SMs).
// Writes normalized routing weights to `weights[row*K + k]` and raw expert IDs
// temporarily into `perm[row*K + k]` (zero extra workspace, lmem == 0B!).
__global__ __launch_bounds__(256, 4)
void skinny_moe_router_topk_multi_cta_kernel(
    const half* __restrict__ router_out, float* __restrict__ weights,
    int32_t* __restrict__ perm_ids, int m) {
  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp_in_blk;
  if (row >= m) return;

  const int base_id = lane * 8;
  const uint4 raw8 = __ldg(reinterpret_cast<const uint4*>(
      router_out + static_cast<size_t>(row) * 256 + base_id));
  const half* h8 = reinterpret_cast<const half*>(&raw8);
  unsigned ka0 = rsp_key(h8[0], base_id + 0);
  unsigned ka1 = rsp_key(h8[1], base_id + 1);
  unsigned ka2 = rsp_key(h8[2], base_id + 2);
  unsigned ka3 = rsp_key(h8[3], base_id + 3);
  unsigned kb0 = rsp_key(h8[4], base_id + 4);
  unsigned kb1 = rsp_key(h8[5], base_id + 5);
  unsigned kb2 = rsp_key(h8[6], base_id + 6);
  unsigned kb3 = rsp_key(h8[7], base_id + 7);
  bool invalid = false, finite_max = false;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned bb = __half_as_ushort(h8[i]);
    invalid |= ((bb & 0x7fffu) > 0x7c00u) || (bb == 0x7c00u);
    finite_max |= (bb != 0xfc00u);
  }
  const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                           !__any_sync(0xffffffffu, finite_max);
  if (__builtin_expect(row_invalid, 0)) {
    if (lane < 8) {
      weights[row * 8 + lane] = 0.0f;
      perm_ids[row * 8 + lane] = lane;
    }
    return;
  }
  rsp_cswap_desc(ka0, ka1);
  rsp_cswap_desc(ka2, ka3);
  rsp_cswap_desc(ka0, ka2);
  rsp_cswap_desc(ka1, ka3);
  rsp_cswap_desc(ka1, ka2);
  rsp_cswap_desc(kb0, kb1);
  rsp_cswap_desc(kb2, kb3);
  rsp_cswap_desc(kb0, kb2);
  rsp_cswap_desc(kb1, kb3);
  rsp_cswap_desc(kb1, kb2);

  unsigned own_winner = 0u;
  float largest = 0.0f;
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    const unsigned head = (ka0 >= kb0) ? ka0 : kb0;
    const unsigned winner = rsp_warp_max(head);
    if (rank == 0) largest = rsp_unpack(winner);
    if (lane == rank) own_winner = winner;
    if (ka0 == winner) {
      ka0 = ka1;
      ka1 = ka2;
      ka2 = ka3;
      ka3 = 0u;
    } else if (kb0 == winner) {
      kb0 = kb1;
      kb1 = kb2;
      kb2 = kb3;
      kb3 = 0u;
    }
  }
  float exponential = 0.0f;
  if (lane < 8) {
    const float scaled =
        (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
  }
  float den = exponential;
  den += __shfl_xor_sync(0xffffffffu, den, 1);
  den += __shfl_xor_sync(0xffffffffu, den, 2);
  den += __shfl_xor_sync(0xffffffffu, den, 4);
  if (lane < 8) {
    float norm_w;
    asm("div.full.f32 %0, %1, %2;"
        : "=f"(norm_w)
        : "f"(exponential), "f"(den));
    weights[row * 8 + lane] = norm_w;
    perm_ids[row * 8 + lane] = 511 - static_cast<int>(own_winner & 511u);
  }
}

// Stage 2: Single-CTA 512-thread CSR Route Planner from precomputed expert IDs
// stored in `perm[0..S)`. Reads `perm[0..S)` into SMEM `s_ids[5120]`, builds
// histogram + prefix sum, emits `gids`/`goff`, and scatters CSR `perm[pos]=s`.
// Zero extra workspace, lmem == 0B.
__global__ __launch_bounds__(512, 1)
void skinny_moe_router_csr_from_ids_kernel(int32_t* __restrict__ perm,
                                           int32_t* __restrict__ gids,
                                           int32_t* __restrict__ goff,
                                           int num_slots) {
  __shared__ uint16_t s_ids[5120];
  __shared__ int s_counts[512];
  __shared__ int s_offsets[512];
  __shared__ int s_warp_cnt[16];
  __shared__ int s_warp_grp[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int E = 256;

  s_counts[tid] = 0;
  __syncthreads();

  for (int s = tid; s < num_slots; s += 512) {
    const int e = perm[s];
    const int ec = (e >= 0 && e < E) ? e : 0;
    s_ids[s] = static_cast<uint16_t>(ec);
    atomicAdd(&s_counts[ec], 1);
  }
  __syncthreads();

  const int cnt = (tid < E) ? s_counts[tid] : 0;
  const int act = (cnt > 0) ? 1 : 0;
  int w_cnt = cnt, w_grp = act;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int nc = __shfl_up_sync(0xffffffffu, w_cnt, off);
    const int ng = __shfl_up_sync(0xffffffffu, w_grp, off);
    if (lane >= off) {
      w_cnt += nc;
      w_grp += ng;
    }
  }
  if (lane == 31) {
    s_warp_cnt[warp] = w_cnt;
    s_warp_grp[warp] = w_grp;
  }
  const int max_groups = (E < num_slots) ? E : num_slots;
  for (int s = tid; s < max_groups; s += 512) {
    gids[s] = 0;
    goff[s] = num_slots;
  }
  if (tid == 0) goff[max_groups] = num_slots;
  __syncthreads();

  if (warp == 0) {
    int bc = (lane < 16) ? s_warp_cnt[lane] : 0;
    int bg = (lane < 16) ? s_warp_grp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, bc, off);
      const int ng = __shfl_up_sync(0xffffffffu, bg, off);
      if (lane >= off) {
        bc += nc;
        bg += ng;
      }
    }
    if (lane < 16) {
      s_warp_cnt[lane] = bc;
      s_warp_grp[lane] = bg;
    }
  }
  __syncthreads();

  const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
  const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
  if (tid < E) {
    s_offsets[tid] = base_cnt;
    if (cnt > 0 && base_grp < max_groups) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
  }
  __syncthreads();

  for (int s = tid; s < num_slots; s += 512) {
    const int e = static_cast<int>(s_ids[s]);
    const int pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = s;
  }
}

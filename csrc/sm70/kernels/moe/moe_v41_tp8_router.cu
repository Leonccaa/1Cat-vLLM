// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Wave-10c TP8-Sharded Router + 32-Col Coalesced Shared_GU
// + 2-Hop Dual-Island NVLink P2P-LL Top-K Merge & RoutePlan (M <= 8, H = 5120).
//
// Phase 1 (204 CTAs for E=384 -> E_LOC=48, or 164 CTAs for E=128 -> E_LOC=16):
//   - 100%-coalesced 32-col Shared_GU (18 tiles x SK=8 = 144 CTAs, 59 regs)
//   - TP8-sharded Router (E_LOC/8 tiles x SK=10 = 60 or 20 CTAs, 8x less HBM!)
// Phase 2 (10 CTAs):
//   - CTAs 1..9: reduce SK=8 Shared_GU + SwiGLU -> shared_mid_fp16
//   - CTA 0: local Top-K over E_LOC -> 2-hop NVLink P2P-LL Top-K merge (exact
//     deterministic tie-breaking!) -> normalize weights + parallel RoutePlan!
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "comm/nvlink_sharded_ll.cuh"
#include "../common/sm70_weight_loaders.cuh"
#include "moe_fused_common.cuh"

namespace {

using onecat::comm::ShLlPeers;
using onecat::comm::sh_ll_extract_peers;
using onecat::comm::sh_ll_ld_vol_u32;
using onecat::comm::sh_ll_pack_u2;
using onecat::comm::sh_ll_poll_u2;
using onecat::comm::sh_ll_st_vol_u32;
using onecat::comm::sh_ll_st_vol_u4;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
using onecat::sm70::silu_f32;
namespace wload = onecat::sm70::wload;

__device__ __forceinline__ uint32_t tr_pack_h2(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void tr_acc_fma_scale(MmaAcc8& dst,
                                                 const MmaAcc8& src, float sc) {
  dst.v0 = fmaf(src.v0, sc, dst.v0);
  dst.v1 = fmaf(src.v1, sc, dst.v1);
  dst.v2 = fmaf(src.v2, sc, dst.v2);
  dst.v3 = fmaf(src.v3, sc, dst.v3);
  dst.v4 = fmaf(src.v4, sc, dst.v4);
  dst.v5 = fmaf(src.v5, sc, dst.v5);
  dst.v6 = fmaf(src.v6, sc, dst.v6);
  dst.v7 = fmaf(src.v7, sc, dst.v7);
}

__device__ __forceinline__ MmaAcc8 tr_fp8_qpn8_32col(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a_ptr, int g_begin, int g_end, int groups_per_kb) {
  MmaAcc8 total;
  total.zero();
  MmaAcc8 blk;
  blk.zero();
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;

  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;

#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) {
      next_q = __ldcs(code_ptr);
      code_ptr += 32;
    }
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a_ptr + 8));
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    blk.mma(a01.x, a01.y, tr_pack_h2(w0), tr_pack_h2(w1));
    blk.mma(a01.z, a01.w, tr_pack_h2(w2), tr_pack_h2(w3));
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    blk.mma(a23.x, a23.y, tr_pack_h2(w0), tr_pack_h2(w1));
    blk.mma(a23.z, a23.w, tr_pack_h2(w2), tr_pack_h2(w3));
    a_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;
    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      tr_acc_fma_scale(total, blk, sc);
      blk.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }
  return total;
}

__device__ __forceinline__ void tr_fp8_qpn8_32col_m16(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a0_ptr, const half* __restrict__ a1_ptr,
    int g_begin, int g_end, int groups_per_kb, MmaAcc8& t0, MmaAcc8& t1) {
  t0.zero(); t1.zero();
  MmaAcc8 b0, b1; b0.zero(); b1.zero();
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;
  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;
#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) { next_q = __ldcs(code_ptr); code_ptr += 32; }
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    const uint32_t u0 = tr_pack_h2(w0), u1 = tr_pack_h2(w1),
                   u2 = tr_pack_h2(w2), u3 = tr_pack_h2(w3);
    const uint4 a00 = __ldg(reinterpret_cast<const uint4*>(a0_ptr));
    const uint4 a10 = __ldg(reinterpret_cast<const uint4*>(a1_ptr));
    b0.mma(a00.x, a00.y, u0, u1); b0.mma(a00.z, a00.w, u2, u3);
    b1.mma(a10.x, a10.y, u0, u1); b1.mma(a10.z, a10.w, u2, u3);
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    const uint32_t v0 = tr_pack_h2(w0), v1 = tr_pack_h2(w1),
                   v2 = tr_pack_h2(w2), v3 = tr_pack_h2(w3);
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a0_ptr + 8));
    const uint4 a11 = __ldg(reinterpret_cast<const uint4*>(a1_ptr + 8));
    b0.mma(a01.x, a01.y, v0, v1); b0.mma(a01.z, a01.w, v2, v3);
    b1.mma(a11.x, a11.y, v0, v1); b1.mma(a11.z, a11.w, v2, v3);
    a0_ptr += 16; a1_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;
    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      tr_acc_fma_scale(t0, b0, sc); tr_acc_fma_scale(t1, b1, sc);
      b0.zero(); b1.zero(); ++cur_kb; next_kb_g += groups_per_kb;
    }
  }
}

template <int E_LOC, int SH_SK>
__global__ __launch_bounds__(256, 3) void v41_tp8_shgu_router_p1_m8_kernel(
    const half* __restrict__ x_fp16, const void* __restrict__ sh_gu_codes,
    const float* __restrict__ sh_gu_scales, float* __restrict__ ws_sh_part_fp32,
    const half* __restrict__ router_w_fp16, float* __restrict__ ws_rt_part_fp32,
    int32_t rank, int32_t num_tokens, int32_t shared_inter, int32_t block_n,
    int32_t block_k) {
  static_assert(E_LOC == 48 || E_LOC == 16 || E_LOC == 96 || E_LOC == 32);
  static_assert(SH_SK == 4 || SH_SK == 8);
  constexpr int H = 5120;
  constexpr int kShSk = SH_SK;
  constexpr int kGrpsPerSk = 320 / kShSk;  // 40 (SK=8) or 80 (SK=4)
  constexpr int kGrpsPerW = kGrpsPerSk / 8;  // 5 (SK=8) or 10 (SK=4)
  constexpr int kSkR = 10;
  constexpr int kRouterSteps = 20 / kSkR;  // 2
  constexpr int kRouterCtas = (E_LOC / 8) * kSkR;  // 60/20 (TP8) or 120/40 (TP4)

  __shared__ union {
    float p[8][256];
    struct {
      __align__(16) half w[2][8][264];
    } rt_w;
    float rt_red[8][8][9];
  } s_mem;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles = (2 * shared_inter) >> 5;  // 18 (TP8) or 36 (TP4)
  const int n_gu_ctas = n_tiles * kShSk;        // 144

  if (cta < n_gu_ctas) {
    const int tile = cta % n_tiles;
    const int ssk = cta / n_tiles;
    const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int g_begin = ssk * kGrpsPerSk + warp * kGrpsPerW;
    const int groups_per_kb = block_k >> 4;
    const int num_kb = ceil_div(H, block_k);
    const int nb = (block_n == 32) ? tile : ((tile * 32) / block_n);

    const uint4* const cp =
        reinterpret_cast<const uint4*>(sh_gu_codes) +
        (static_cast<size_t>(tile) * 320 + g_begin) * 32u + lane;
    const float* const sr = sh_gu_scales + static_cast<size_t>(nb) * num_kb;
    const int row = tid >> 5;

    if (num_tokens <= 8) {
      const int safe_row = (local_row < num_tokens) ? local_row : 0;
      const half* const ap = x_fp16 + static_cast<size_t>(safe_row) * H +
                             static_cast<size_t>(g_begin) * 16;
      MmaAcc8 total = tr_fp8_qpn8_32col(cp, sr, ap, g_begin,
                                        g_begin + kGrpsPerW, groups_per_kb);
      total.store_smem_tile<32>(s_mem.p[warp], 0, lane);
      __syncthreads();
      if (row < num_tokens) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_mem.p[w][tid];
        ws_sh_part_fp32[((static_cast<size_t>(ssk) * num_tokens + row) * 2) *
                            shared_inter +
                        tile * 32 + (tid & 31)] = sum;
      }
    } else {
      const int sr0 = (local_row < 8) ? local_row : 0;
      const int sr1 = (local_row < num_tokens - 8) ? (8 + local_row) : 0;
      MmaAcc8 t0, t1;
      tr_fp8_qpn8_32col_m16(
          cp, sr,
          x_fp16 + static_cast<size_t>(sr0) * H + static_cast<size_t>(g_begin) * 16,
          x_fp16 + static_cast<size_t>(sr1) * H + static_cast<size_t>(g_begin) * 16,
          g_begin, g_begin + kGrpsPerW, groups_per_kb, t0, t1);
      t0.store_smem_tile<32>(s_mem.p[warp], 0, lane);
      __syncthreads();
      {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_mem.p[w][tid];
        ws_sh_part_fp32[((static_cast<size_t>(ssk) * num_tokens + row) * 2) *
                            shared_inter +
                        tile * 32 + (tid & 31)] = sum;
      }
      __syncthreads();
      t1.store_smem_tile<32>(s_mem.p[warp], 0, lane);
      __syncthreads();
      if (row < num_tokens - 8) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_mem.p[w][tid];
        ws_sh_part_fp32[((static_cast<size_t>(ssk) * num_tokens + 8 + row) * 2) *
                            shared_inter +
                        tile * 32 + (tid & 31)] = sum;
      }
    }
  } else if (cta < n_gu_ctas + kRouterCtas) {
    const int r_cta = cta - n_gu_ctas;
    const int e_blk = r_cta % (E_LOC / 8);
    const int sk = r_cta / (E_LOC / 8);
    const int e_loc0 = e_blk * 8;
    const int e_glob0 = rank * E_LOC + e_loc0;
    const int k_start = sk * (kRouterSteps * 256);

    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int w_ld_row = tid >> 5;
    const int w_ld_c8 = (tid & 31) * 8;
    const int k_sub = warp * 32 + qp * 8;
    const half* const w_row =
        router_w_fp16 + static_cast<size_t>(e_glob0 + w_ld_row) * H + w_ld_c8;
    const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int out_col = (((lane >> 1) & 1) << 1);

    const int st0 = (r < num_tokens) ? r : 0;
    const int st1 = (num_tokens > 8 && r < num_tokens - 8) ? (8 + r) : 0;
    const half* const x_row0 = x_fp16 + static_cast<size_t>(st0) * H;
    const half* const x_row1 = x_fp16 + static_cast<size_t>(st1) * H;

    float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float c1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    *reinterpret_cast<uint4*>(&s_mem.rt_w.w[0][w_ld_row][w_ld_c8]) =
        __ldcs(reinterpret_cast<const uint4*>(w_row + k_start));
    __syncthreads();
    int buf = 0;

#pragma unroll 1
    for (int step = 0; step < kRouterSteps; ++step) {
      const int k_base = k_start + step * 256;
      uint4 next_w{};
      if (step + 1 < kRouterSteps) {
        next_w = __ldcs(reinterpret_cast<const uint4*>(w_row + k_base + 256));
      }
      const uint4 b01 =
          *reinterpret_cast<const uint4*>(&s_mem.rt_w.w[buf][r][k_sub]);
      const uint4 a0 =
          __ldg(reinterpret_cast<const uint4*>(x_row0 + k_base + k_sub));
      ONECAT_QPN_MMA_8N8K4(c0, a0.x, a0.y, b01.x, b01.y);
      ONECAT_QPN_MMA_8N8K4(c0, a0.z, a0.w, b01.z, b01.w);
      if (num_tokens > 8) {
        const uint4 a1 =
            __ldg(reinterpret_cast<const uint4*>(x_row1 + k_base + k_sub));
        ONECAT_QPN_MMA_8N8K4(c1, a1.x, a1.y, b01.x, b01.y);
        ONECAT_QPN_MMA_8N8K4(c1, a1.z, a1.w, b01.z, b01.w);
      }
      if (step + 1 < kRouterSteps) {
        *reinterpret_cast<uint4*>(&s_mem.rt_w.w[buf ^ 1][w_ld_row][w_ld_c8]) =
            next_w;
        __syncthreads();
        buf ^= 1;
      }
    }
    auto flush_rt = [&](float cv[8], int m0, int m_rem) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v = cv[i];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        if (qp == 0) {
          s_mem.rt_red[warp][out_row | (i & 2)]
                      [out_col | (i & 1) | ((i >> 2) << 2)] = v;
        }
      }
      __syncthreads();
      if (tid < 64) {
        const int rl = tid >> 3;
        const int cl = tid & 7;
        if (rl < m_rem) {
          const float sum =
              ((s_mem.rt_red[0][rl][cl] + s_mem.rt_red[1][rl][cl]) +
               (s_mem.rt_red[2][rl][cl] + s_mem.rt_red[3][rl][cl])) +
              ((s_mem.rt_red[4][rl][cl] + s_mem.rt_red[5][rl][cl]) +
               (s_mem.rt_red[6][rl][cl] + s_mem.rt_red[7][rl][cl]));
          ws_rt_part_fp32[(static_cast<size_t>(m0 + rl) * kSkR + sk) * E_LOC +
                          e_loc0 + cl] = sum;
        }
      }
    };
    flush_rt(c0, 0, min(8, num_tokens));
    if (num_tokens > 8) flush_rt(c1, 8, num_tokens - 8);
  }
}

template <int E_LOC, int K, int WS, int SH_SK>
__global__ __launch_bounds__(256, 2) void v41_tp8_topk_plan_sh_swiglu_m8_kernel(
    ShLlPeers peers, const float* __restrict__ ws_rt_part,
    const float* __restrict__ bias_fp32, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t* __restrict__ out_perm,
    int32_t* __restrict__ out_gids, int32_t* __restrict__ out_goff,
    const float* __restrict__ ws_sh_part, half* __restrict__ sh_mid_fp16,
    int32_t num_tokens, int32_t shared_inter, float swiglu_limit,
    float routed_scaling_factor, bool norm_topk_prob) {
  static_assert((WS == 8 && ((E_LOC == 48 && K == 6) || (E_LOC == 16 && K == 3))) ||
                (WS == 4 && ((E_LOC == 96 && K == 6) || (E_LOC == 32 && K == 3))));
  static_assert(SH_SK == 4 || SH_SK == 8);
  constexpr int kSkR = 10;
  constexpr int kShSk = SH_SK;
  constexpr int kFullE = E_LOC * WS;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // CTAs 1..N: Reduce Shared_GU + SwiGLU -> shared_mid_fp16 (overlapped!)
  if (cta > 0) {
    const int tile = cta - 1;
    const int col = tile * 32 + lane;
    if (col >= shared_inter) return;
    const size_t step = static_cast<size_t>(num_tokens) * 2 * shared_inter;
    for (int row = warp; row < num_tokens; row += 8) {
      const size_t off_g = static_cast<size_t>(row) * 2 * shared_inter + col;
      const size_t off_u = off_g + shared_inter;
      float sg = 0.0f;
      float su = 0.0f;
#pragma unroll
      for (int s = 0; s < kShSk; ++s) {
        sg += __ldg(ws_sh_part + off_g + static_cast<size_t>(s) * step);
        su += __ldg(ws_sh_part + off_u + static_cast<size_t>(s) * step);
      }
      float gate = __half2float(__float2half_rn(sg));
      float up = __half2float(__float2half_rn(su));
      apply_swiglu_limit(gate, up, swiglu_limit);
      sh_mid_fp16[static_cast<size_t>(row) * shared_inter + col] =
          __float2half_rn(silu_f32(gate) * up);
    }
    return;
  }

  // CTA 0: Local Top-K over E_LOC -> 1-hop (TP4) or 2-hop (TP8) NVLink P2P-LL
  // Top-K Merge -> deterministic 3-warp first-occurrence RoutePlan (S <= 96).
  __shared__ float s_raw[8][E_LOC];
  __shared__ float s_sel[8][E_LOC];
  __shared__ float s_cand_sel[8][4 * K];
  __shared__ float s_cand_raw[8][4 * K];
  __shared__ int32_t s_cand_gid[8][4 * K];
  __shared__ float s_pair_sel[8][K];
  __shared__ float s_pair_raw[8][K];
  __shared__ int32_t s_pair_gid[8][K];
  __shared__ float s_top_w[8][K];
  __shared__ int32_t s_top_id[8][K];
  __shared__ int32_t s_ids[96];
  __shared__ int32_t s_gid_idx[96];
  __shared__ int32_t s_goff_head[96];
  __shared__ int32_t s_w_heads[3];
  __shared__ int32_t s_w_cnt[3];
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  const size_t slot_off =
      static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
  constexpr size_t kBlkU4 = 96u;
  const int e_base = peers.rank * E_LOC;
  const int m_tiles = (WS == 4) ? ((num_tokens + 7) >> 3) : 1;

  // Step 1: On TP4 (WS==4), compute local Top-K & PUSH all m_tiles BEFORE
  // polling so M=9..16 pays only 1 NVLink RTT instead of 2 serial RTTs!
  if constexpr (WS == 4) {
    __shared__ float s_loc_sel[16][K];
    __shared__ float s_loc_raw[16][K];
    __shared__ int32_t s_loc_gid[16][K];
    for (int mb = 0; mb < m_tiles; ++mb) {
      const int row = mb * 8 + warp;
      if (row < num_tokens) {
        const float* const tp =
            ws_rt_part + static_cast<size_t>(row) * kSkR * E_LOC;
        for (int e = lane; e < E_LOC; e += 32) {
          float x = 0.0f;
#pragma unroll
          for (int s = 0; s < kSkR; ++s) {
            x += __ldg(tp + static_cast<size_t>(s) * E_LOC + e);
          }
          const float sp =
              (x > 20.0f) ? x
                          : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
          const float sv = sqrtf(fmaxf(sp, 0.0f));
          const float b =
              (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e_base + e) : 0.0f;
          s_raw[warp][e] = sv;
          s_sel[warp][e] = sv + b;
        }
        __syncwarp();
        for (int kk = 0; kk < K; ++kk) {
          float bv = -INFINITY;
          int32_t bi = E_LOC;
          for (int e = lane; e < E_LOC; e += 32) {
            const float v = s_sel[warp][e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
          }
          if (lane == 0) {
            s_loc_sel[row][kk] = bv;
            s_loc_raw[row][kk] = s_raw[warp][bi];
            s_loc_gid[row][kk] = e_base + bi;
            s_sel[warp][bi] = -INFINITY;
          }
          __syncwarp();
        }
        if (lane < K) {
          const size_t mb_off = slot_off + static_cast<size_t>(mb) * 3u * kBlkU4;
          const size_t idx2 = (static_cast<size_t>(warp) * K + lane) * 2u;
          const uint4 p0 = sh_ll_pack_u2(
              make_uint2(__float_as_uint(s_loc_sel[row][lane]),
                         static_cast<uint32_t>(s_loc_gid[row][lane])),
              tag);
          const uint4 p1 = sh_ll_pack_u2(
              make_uint2(__float_as_uint(s_loc_raw[row][lane]), 0u), tag);
          const size_t s0 = mb_off + static_cast<size_t>(peers.p0_slot) * kBlkU4;
          const size_t s1 = mb_off + static_cast<size_t>(peers.p1_slot) * kBlkU4;
          const size_t s2 = mb_off + static_cast<size_t>(peers.p2_slot) * kBlkU4;
          sh_ll_st_vol_u4(peers.buf_p0 + s0 + idx2, p0);
          sh_ll_st_vol_u4(peers.buf_p0 + s0 + idx2 + 1u, p1);
          sh_ll_st_vol_u4(peers.buf_p1 + s1 + idx2, p0);
          sh_ll_st_vol_u4(peers.buf_p1 + s1 + idx2 + 1u, p1);
          sh_ll_st_vol_u4(peers.buf_p2 + s2 + idx2, p0);
          sh_ll_st_vol_u4(peers.buf_p2 + s2 + idx2 + 1u, p1);
        }
      }
    }
    for (int mb = 0; mb < m_tiles; ++mb) {
      const int row = mb * 8 + warp;
      if (row < num_tokens) {
        if (lane < K) {
          s_cand_sel[warp][lane] = s_loc_sel[row][lane];
          s_cand_gid[warp][lane] = s_loc_gid[row][lane];
          s_cand_raw[warp][lane] = s_loc_raw[row][lane];
          const size_t mb_off = slot_off + static_cast<size_t>(mb) * 3u * kBlkU4;
          const size_t idx2 = (static_cast<size_t>(warp) * K + lane) * 2u;
          const uint4* const my_in = peers.buf_self + mb_off;
          for (int p = 0; p < 3; ++p) {
            const uint2 r0 = sh_ll_poll_u2(
                my_in + static_cast<size_t>(p) * kBlkU4 + idx2, tag);
            const uint2 r1 = sh_ll_poll_u2(
                my_in + static_cast<size_t>(p) * kBlkU4 + idx2 + 1u, tag);
            const int dst_k = (p + 1) * K + lane;
            s_cand_sel[warp][dst_k] = __uint_as_float(r0.x);
            s_cand_gid[warp][dst_k] = static_cast<int32_t>(r0.y);
            s_cand_raw[warp][dst_k] = __uint_as_float(r1.x);
          }
        }
        __syncwarp();
        float sum_w = 0.0f;
        for (int kk = 0; kk < K; ++kk) {
          float bv = (lane < 4 * K) ? s_cand_sel[warp][lane] : -INFINITY;
          int32_t bi = (lane < 4 * K) ? s_cand_gid[warp][lane] : kFullE;
          int32_t bpos = (lane < 4 * K) ? lane : 31;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
          }
          const float rw = s_cand_raw[warp][bpos];
          sum_w += rw;
          if (lane == 0) {
            s_top_id[warp][kk] = bi;
            s_top_w[warp][kk] = rw;
            s_cand_sel[warp][bpos] = -INFINITY;
          }
          __syncwarp();
        }
        if (lane < K) {
          const float scale =
              norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f))
                             : routed_scaling_factor;
          const int slot = row * K + lane;
          const int32_t gid = s_top_id[warp][lane];
          out_ids[slot] = gid;
          out_weights[slot] = s_top_w[warp][lane] * scale;
          s_ids[slot] = gid;
        }
      }
    }
  } else {
    // TP8 (WS == 8, M <= 8): 2-hop dual-island NVLink P2P-LL merge.
    const int row = warp;
    if (row < num_tokens) {
      const float* const tp =
          ws_rt_part + static_cast<size_t>(row) * kSkR * E_LOC;
      for (int e = lane; e < E_LOC; e += 32) {
        float x = 0.0f;
#pragma unroll
        for (int s = 0; s < kSkR; ++s) {
          x += __ldg(tp + static_cast<size_t>(s) * E_LOC + e);
        }
        const float sp =
            (x > 20.0f) ? x
                        : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
        const float sv = sqrtf(fmaxf(sp, 0.0f));
        const float b =
            (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e_base + e) : 0.0f;
        s_raw[warp][e] = sv;
        s_sel[warp][e] = sv + b;
      }
      __syncwarp();

      for (int kk = 0; kk < K; ++kk) {
        float bv = -INFINITY;
        int32_t bi = E_LOC;
        for (int e = lane; e < E_LOC; e += 32) {
          const float v = s_sel[warp][e];
          if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
          s_cand_sel[warp][kk] = bv;
          s_cand_raw[warp][kk] = s_raw[warp][bi];
          s_cand_gid[warp][kk] = e_base + bi;
          s_sel[warp][bi] = -INFINITY;
        }
        __syncwarp();
      }
      if (lane < K) {
        const size_t idx2 = (static_cast<size_t>(warp) * K + lane) * 2u;
        const uint4 p0 = sh_ll_pack_u2(
            make_uint2(__float_as_uint(s_cand_sel[warp][lane]),
                       static_cast<uint32_t>(s_cand_gid[warp][lane])),
            tag);
        const uint4 p1 = sh_ll_pack_u2(
            make_uint2(__float_as_uint(s_cand_raw[warp][lane]), 0u), tag);
        sh_ll_st_vol_u4(peers.buf_br + slot_off + idx2, p0);
        sh_ll_st_vol_u4(peers.buf_br + slot_off + idx2 + 1u, p1);
        const uint2 r0 = sh_ll_poll_u2(peers.buf_self + slot_off + idx2, tag);
        const uint2 r1 =
            sh_ll_poll_u2(peers.buf_self + slot_off + idx2 + 1u, tag);
        s_cand_sel[warp][K + lane] = __uint_as_float(r0.x);
        s_cand_gid[warp][K + lane] = static_cast<int32_t>(r0.y);
        s_cand_raw[warp][K + lane] = __uint_as_float(r1.x);
      }
      __syncwarp();
      for (int kk = 0; kk < K; ++kk) {
        float bv = (lane < 2 * K) ? s_cand_sel[warp][lane] : -INFINITY;
        int32_t bi = (lane < 2 * K) ? s_cand_gid[warp][lane] : kFullE;
        int32_t bpos = (lane < 2 * K) ? lane : 31;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, off);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
        }
        if (lane == 0) {
          s_pair_sel[warp][kk] = bv;
          s_pair_gid[warp][kk] = bi;
          s_pair_raw[warp][kk] = s_cand_raw[warp][bpos];
          s_cand_sel[warp][bpos] = -INFINITY;
        }
        __syncwarp();
      }
      if (lane < K) {
        const float psel = s_pair_sel[warp][lane];
        const int32_t pgid = s_pair_gid[warp][lane];
        const float praw = s_pair_raw[warp][lane];
        s_cand_sel[warp][lane] = psel;
        s_cand_gid[warp][lane] = pgid;
        s_cand_raw[warp][lane] = praw;
        const size_t idx2 = (static_cast<size_t>(warp) * K + lane) * 2u;
        const uint4 p0 = sh_ll_pack_u2(
            make_uint2(__float_as_uint(psel), static_cast<uint32_t>(pgid)),
            tag);
        const uint4 p1 =
            sh_ll_pack_u2(make_uint2(__float_as_uint(praw), 0u), tag);
        const size_t s0 =
            slot_off + kBlkU4 + static_cast<size_t>(peers.p0_slot) * kBlkU4;
        const size_t s1 =
            slot_off + kBlkU4 + static_cast<size_t>(peers.p1_slot) * kBlkU4;
        const size_t s2 =
            slot_off + kBlkU4 + static_cast<size_t>(peers.p2_slot) * kBlkU4;
        sh_ll_st_vol_u4(peers.buf_p0 + s0 + idx2, p0);
        sh_ll_st_vol_u4(peers.buf_p0 + s0 + idx2 + 1u, p1);
        sh_ll_st_vol_u4(peers.buf_p1 + s1 + idx2, p0);
        sh_ll_st_vol_u4(peers.buf_p1 + s1 + idx2 + 1u, p1);
        sh_ll_st_vol_u4(peers.buf_p2 + s2 + idx2, p0);
        sh_ll_st_vol_u4(peers.buf_p2 + s2 + idx2 + 1u, p1);
        const uint4* const my_h2 = peers.buf_self + slot_off + kBlkU4;
        for (int p = 0; p < 3; ++p) {
          const uint2 r0 = sh_ll_poll_u2(
              my_h2 + static_cast<size_t>(p) * kBlkU4 + idx2, tag);
          const uint2 r1 = sh_ll_poll_u2(
              my_h2 + static_cast<size_t>(p) * kBlkU4 + idx2 + 1u, tag);
          const int dst_k = (p + 1) * K + lane;
          s_cand_sel[warp][dst_k] = __uint_as_float(r0.x);
          s_cand_gid[warp][dst_k] = static_cast<int32_t>(r0.y);
          s_cand_raw[warp][dst_k] = __uint_as_float(r1.x);
        }
      }
      __syncwarp();
      float sum_w = 0.0f;
      for (int kk = 0; kk < K; ++kk) {
        float bv = (lane < 4 * K) ? s_cand_sel[warp][lane] : -INFINITY;
        int32_t bi = (lane < 4 * K) ? s_cand_gid[warp][lane] : kFullE;
        int32_t bpos = (lane < 4 * K) ? lane : 31;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, off);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
        }
        const float rw = s_cand_raw[warp][bpos];
        sum_w += rw;
        if (lane == 0) {
          s_top_id[warp][kk] = bi;
          s_top_w[warp][kk] = rw;
          s_cand_sel[warp][bpos] = -INFINITY;
        }
        __syncwarp();
      }
      if (lane < K) {
        const float scale =
            norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f))
                           : routed_scaling_factor;
        const int slot = row * K + lane;
        const int32_t gid = s_top_id[warp][lane];
        out_ids[slot] = gid;
        out_weights[slot] = s_top_w[warp][lane] * scale;
        s_ids[slot] = gid;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    sh_ll_st_vol_u32(peers.seq_ptr, tag);
  }

  // Parallel 3-warp first-occurrence RoutePlan (supports S <= 96, M <= 16).
  const int S = num_tokens * K;
  if (tid < 96 && tid >= S) s_ids[tid] = -1;
  __syncthreads();

  if (tid < 96) {
    const int32_t my_e = s_ids[tid];
    int first_idx = tid;
    int rank_in_grp = 0;
    int grp_cnt = 0;
    if (my_e >= 0) {
      for (int j = 0; j < S; ++j) {
        if (s_ids[j] == my_e) {
          if (j < first_idx) first_idx = j;
          if (j < tid) ++rank_in_grp;
          ++grp_cnt;
        }
      }
    }
    const bool is_head = (my_e >= 0) && (first_idx == tid);
    const int head_val = is_head ? 1 : 0;
    const int cnt_val = is_head ? grp_cnt : 0;
    int h_inc = head_val;
    int c_inc = cnt_val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nh = __shfl_up_sync(0xFFFFFFFFu, h_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
      if (lane >= off) {
        h_inc += nh;
        c_inc += nc;
      }
    }
    if (lane == 31) {
      s_w_heads[warp] = h_inc;
      s_w_cnt[warp] = c_inc;
    }
    __syncthreads();
    const int h_base = ((warp >= 1) ? s_w_heads[0] : 0) +
                       ((warp >= 2) ? s_w_heads[1] : 0);
    const int c_base = ((warp >= 1) ? s_w_cnt[0] : 0) +
                       ((warp >= 2) ? s_w_cnt[1] : 0);
    s_gid_idx[tid] = h_base + h_inc - head_val;
    s_goff_head[tid] = c_base + c_inc - cnt_val;
    if (warp == 2 && lane == 31) {
      s_tot_ng = h_base + h_inc;
      s_tot_pos = c_base + c_inc;
    }
    __syncthreads();
    if (out_perm != nullptr && out_gids != nullptr && out_goff != nullptr) {
      if (my_e >= 0) {
        const int base = s_goff_head[first_idx];
        out_perm[base + rank_in_grp] = tid;
        if (is_head) {
          const int g = s_gid_idx[tid];
          out_gids[g] = my_e;
          out_goff[g] = base;
        }
      }
      const int tot_ng = s_tot_ng;
      const int tot_pos = s_tot_pos;
      for (int g = tot_ng + tid; g <= S; g += 96) {
        out_goff[g] = tot_pos;
        if (g < S) out_gids[g] = 0;
      }
    }
  } else {
    __syncthreads();
    __syncthreads();
  }
}

}  // namespace

extern "C" OnecatStatus onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8(
    OnecatSession sess, OnecatComm comm,
    const OnecatMoeRouterSqrtSpDesc* router_desc, const void* shared_gu_codes,
    const float* shared_gu_scales, void* shared_mid_fp16,
    float* ws_sh_part_fp32, size_t ws_sh_bytes, int32_t shared_inter,
    int32_t block_n, int32_t block_k, float swiglu_limit, int32_t* out_perm,
    int32_t* out_gids, int32_t* out_goff, OnecatStream stream) {
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8");
  }
  if (router_desc != nullptr && router_desc->num_tokens == 0) {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<48, 8>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<16, 8>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<96, 4>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<32, 4>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<48, 6, 8, 8>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<16, 3, 8, 8>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<96, 6, 4, 4>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<32, 3, 4, 4>);
    (void)cudaGetLastError();
    return ONECAT_OK;
  }
  if (router_desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8: null router_desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (router_desc->num_tokens < 0) return ONECAT_OK;
  ShLlPeers peers{};
  if (!sh_ll_extract_peers(comm, &peers)) {
    onecat::detail::set_last_error(
        "onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8: requires TP4/TP8 "
        "NVLink P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!router_desc->x_fp16 || !router_desc->w_fp16 ||
      !router_desc->ws_scores_fp32 || !router_desc->out_ids ||
      !router_desc->out_weights || !shared_gu_codes || !shared_gu_scales ||
      !shared_mid_fp16 || !ws_sh_part_fp32) {
    onecat::detail::set_last_error(
        "onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t m = router_desc->num_tokens;
  const int32_t e = router_desc->num_experts;
  const int32_t k = router_desc->top_k;
  const bool valid_router = (e == 384 && k == 6) || (e == 128 && k == 3);
  const bool is_tp4 = (peers.world_size == 4);
  const int32_t max_m = is_tp4 ? 16 : 8;
  const uint32_t sh_sk = is_tp4 ? 4u : 8u;
  const int32_t grps_per_sk = is_tp4 ? 80 : 40;
  const size_t need_ws = static_cast<size_t>(sh_sk) * static_cast<size_t>(m) *
                         2u * static_cast<size_t>(shared_inter) * sizeof(float);
  if (m > max_m || router_desc->hidden_size != 5120 || !valid_router ||
      shared_inter <= 0 || (shared_inter & 31) != 0 || shared_inter > 1024 ||
      block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
      (block_k & 15) != 0 || (grps_per_sk % (block_k >> 4)) != 0 ||
      ws_sh_bytes < need_ws) {
    onecat::detail::set_last_error(
        "onecat_moe_shared_gu_router_plan_sqrtsp_sharded_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const uint32_t n_gu_ctas =
      static_cast<uint32_t>((2 * shared_inter) >> 5) * sh_sk;
  const uint32_t n_rt_ctas =
      is_tp4 ? ((e == 384) ? 120u : 40u) : ((e == 384) ? 60u : 20u);
  const uint32_t grid1 = n_gu_ctas + n_rt_ctas;
  const uint32_t grid2 = 1u + static_cast<uint32_t>(shared_inter >> 5);

  auto launch = [&]<int ELoc, int Kv, int Ws, int ShSk>() -> OnecatStatus {
    v41_tp8_shgu_router_p1_m8_kernel<ELoc, ShSk><<<grid1, 256, 0, cu_stream>>>(
        static_cast<const half*>(router_desc->x_fp16), shared_gu_codes,
        shared_gu_scales, ws_sh_part_fp32,
        static_cast<const half*>(router_desc->w_fp16),
        router_desc->ws_scores_fp32, peers.rank, m, shared_inter, block_n,
        block_k);
    OnecatStatus st = check_kernel_launch("v41_tp8_shgu_router_p1_m8_kernel");
    if (st != ONECAT_OK) return st;
    v41_tp8_topk_plan_sh_swiglu_m8_kernel<ELoc, Kv, Ws, ShSk>
        <<<grid2, 256, 0, cu_stream>>>(
            peers, router_desc->ws_scores_fp32, router_desc->bias_fp32,
            router_desc->out_ids, router_desc->out_weights, out_perm, out_gids,
            out_goff, ws_sh_part_fp32, static_cast<half*>(shared_mid_fp16), m,
            shared_inter, swiglu_limit, router_desc->routed_scaling_factor,
            router_desc->norm_topk_prob);
    return check_kernel_launch("v41_tp8_topk_plan_sh_swiglu_m8_kernel");
  };
  if (is_tp4) {
    return (e == 384) ? launch.template operator()<96, 6, 4, 4>()
                      : launch.template operator()<32, 3, 4, 4>();
  }
  return (e == 384) ? launch.template operator()<48, 6, 8, 8>()
                    : launch.template operator()<16, 3, 8, 8>();
}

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

// ============================================================================
// Phase 1: Balanced 32-Col Coalesced Shared_GU + Sharded Router HMMA
//   - TP4 (SK_R=5, SH_SK=4): 144 + 60 = 204 CTAs <= 240 (1.0 wave, 0 spill!).
//   - TP8 (SK_R=10, SH_SK=8): 144 + 60 = 204 CTAs <= 240 (1.0 wave!).
// ============================================================================
template <int E_LOC, int SH_SK, int SK_R, bool M16>
__global__ __launch_bounds__(256, M16 ? 3 : 4) void v41_tp8_shgu_router_p1_m8_kernel(
    const half* __restrict__ x_fp16, const void* __restrict__ sh_gu_codes,
    const float* __restrict__ sh_gu_scales, float* __restrict__ ws_sh_part_fp32,
    const half* __restrict__ router_w_fp16, float* __restrict__ ws_rt_part_fp32,
    int32_t rank, int32_t num_tokens, int32_t m_stride, int32_t shared_inter,
    int32_t block_n, int32_t block_k) {
  static_assert(E_LOC == 48 || E_LOC == 16 || E_LOC == 96 || E_LOC == 32);
  static_assert(SH_SK == 4 || SH_SK == 8);
  static_assert(SK_R == 5 || SK_R == 10);
  constexpr int H = 5120;
  constexpr int kShSk = SH_SK;
  constexpr int kGrpsPerSk = 320 / kShSk;  // 40 (SK=8) or 80 (SK=4)
  constexpr int kGrpsPerW = kGrpsPerSk / 8;  // 5 (SK=8) or 10 (SK=4)
  constexpr int kSkR = SK_R;
  constexpr int kRouterSteps = 20 / kSkR;  // 4 (SK_R=5) or 2 (SK_R=10)
  constexpr int kRouterCtas = (E_LOC / 8) * kSkR;  // 60/20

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

    if constexpr (!M16) {
      const int safe_row = (local_row < num_tokens) ? local_row : 0;
      const half* const ap = x_fp16 + static_cast<size_t>(safe_row) * H +
                             static_cast<size_t>(g_begin) * 16;
      MmaAcc8 total = wload::fp8_qpn8_m8_kslice_v2<false, false, true>(
          cp, sr, ap, g_begin, g_begin + kGrpsPerW, groups_per_kb);
      total.store_smem_tile<32>(s_mem.p[warp], 0, lane);
      __syncthreads();
      if (row < num_tokens) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_mem.p[w][tid];
        ws_sh_part_fp32[((static_cast<size_t>(ssk) * m_stride + row) * 2) *
                            shared_inter +
                        tile * 32 + (tid & 31)] = sum;
      }
    } else {
      const int sr0 = (local_row < 8) ? local_row : 0;
      const int sr1 = (local_row < num_tokens - 8) ? (8 + local_row) : 0;
      MmaAcc8 t0, t1;
      wload::fp8_qpn8_m16_kslice_v2<false>(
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
        ws_sh_part_fp32[((static_cast<size_t>(ssk) * m_stride + row) * 2) *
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
        ws_sh_part_fp32[((static_cast<size_t>(ssk) * m_stride + 8 + row) * 2) *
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
    const half* const x_row0 = x_fp16 + static_cast<size_t>(st0) * H;

    float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float c1[M16 ? 8 : 1] = {0.0f};
    const half* x_row1 = x_row0;
    if constexpr (M16) {
      const int st1 = (r < num_tokens - 8) ? (8 + r) : 0;
      x_row1 = x_fp16 + static_cast<size_t>(st1) * H;
#pragma unroll
      for (int i = 0; i < 8; ++i) c1[i] = 0.0f;
    }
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
      if constexpr (M16) {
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
    if constexpr (M16) flush_rt(c1, 8, num_tokens - 8);
  }
}

template <int E_LOC, int K, int WS, int SH_SK, int SK_R, int NT>
__global__ __launch_bounds__(NT, (NT == 512) ? 2 : 4)
void v41_tp8_topk_plan_sh_swiglu_m8_kernel(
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
  static_assert(SK_R == 5 || SK_R == 10);
  static_assert(NT == 256 || NT == 512);
  constexpr int kSkR = SK_R;
  constexpr int kShSk = SH_SK;
  constexpr int kFullE = E_LOC * WS;
  constexpr int kWarps = NT >> 5;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // CTAs 1..N: Reduce Shared_GU + SwiGLU -> shared_mid_fp16 (1-pass at NT=512!)
  if (cta > 0) {
    const int tile = cta - 1;
    const int col = tile * 32 + lane;
    if (col >= shared_inter) return;
    const size_t step = static_cast<size_t>(num_tokens) * 2 * shared_inter;
    for (int row = warp; row < num_tokens; row += kWarps) {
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

  __shared__ int32_t s_ids[96];
  __shared__ int32_t s_gid_idx[96];
  __shared__ int32_t s_goff_head[96];
  __shared__ int32_t s_w_heads[3];
  __shared__ int32_t s_w_cnt[3];
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  if (tag == 0u) tag = 4u;
  const size_t slot_off =
      static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
  constexpr size_t kBlkU4 = 96u;
  const int e_base = peers.rank * E_LOC;

  // TP4 (WS == 4): 100% Register-Only Local Top-K + 3x-Parallel 18-Lane Peer
  // Poll + 100% Register Global Top-K (zero score SMEM, zero __syncwarp, single
  // parallel pass across all M <= 16 tokens when NT == 512!).
  if constexpr (WS == 4) {
    constexpr int kElems = E_LOC / 32;  // 3 (E=384) or 1 (E=128)
    for (int row = warp; row < num_tokens; row += kWarps) {
      float r_raw[kElems];
      float r_sel[kElems];
      const float* const tp =
          ws_rt_part + static_cast<size_t>(row) * kSkR * E_LOC;
#pragma unroll
      for (int j = 0; j < kElems; ++j) {
        const int e = j * 32 + lane;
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
        r_raw[j] = sv;
        r_sel[j] = sv + b;
      }

      float c_sel = -INFINITY;
      float c_raw = 0.0f;
      int32_t c_gid = kFullE;
      for (int kk = 0; kk < K; ++kk) {
        float bv = -INFINITY;
        float br = 0.0f;
        int32_t bi = E_LOC;
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
          const int32_t e = j * 32 + lane;
          const float v = r_sel[j];
          if (v > bv || (v == bv && e < bi)) {
            bv = v;
            bi = e;
            br = r_raw[j];
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const float orw = __shfl_xor_sync(0xFFFFFFFFu, br, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
            br = orw;
          }
        }
        const int32_t safe_loc = (bi >= 0 && bi < E_LOC) ? bi : 0;
        const float safe_raw =
            (bi >= 0 && bi < E_LOC) ? br : __shfl_sync(0xFFFFFFFFu, r_raw[0], 0);
        if (lane == kk) {
          c_sel = bv;
          c_raw = safe_raw;
          c_gid = e_base + safe_loc;
        }
        if ((safe_loc & 31) == lane) {
#pragma unroll
          for (int j = 0; j < kElems; ++j) {
            if (j * 32 + lane == safe_loc) r_sel[j] = -INFINITY;
          }
        }
      }

      // 3x-parallel 18-lane NVLink peer push (2 stores/lane, zero divergence)
      // followed by 3x-parallel 18-lane peer poll in 1 coalesced warp burst!
      const int mb = row >> 3;
      const int w_loc = row & 7;
      const size_t mb_off = slot_off + static_cast<size_t>(mb) * 3u * kBlkU4;
      const int p_tx = (lane < 3 * K) ? (lane / K) : 0;
      const int k_tx = (lane < 3 * K) ? (lane - p_tx * K) : 0;
      const float tx_sel = __shfl_sync(0xFFFFFFFFu, c_sel, k_tx);
      const float tx_raw = __shfl_sync(0xFFFFFFFFu, c_raw, k_tx);
      const int32_t tx_gid = __shfl_sync(0xFFFFFFFFu, c_gid, k_tx);
      if (lane < 3 * K) {
        const size_t idx2 = (static_cast<size_t>(w_loc) * K + k_tx) * 2u;
        const uint4 p0 = sh_ll_pack_u2(
            make_uint2(__float_as_uint(tx_sel), static_cast<uint32_t>(tx_gid)),
            tag);
        const uint4 p1 =
            sh_ll_pack_u2(make_uint2(__float_as_uint(tx_raw), 0u), tag);
        uint4* const dst_buf =
            (p_tx == 0) ? peers.buf_p0
                        : ((p_tx == 1) ? peers.buf_p1 : peers.buf_p2);
        const int dst_slot =
            (p_tx == 0) ? peers.p0_slot
                        : ((p_tx == 1) ? peers.p1_slot : peers.p2_slot);
        const size_t s_off =
            mb_off + static_cast<size_t>(dst_slot) * kBlkU4 + idx2;
        sh_ll_st_vol_u4(dst_buf + s_off, p0);
        sh_ll_st_vol_u4(dst_buf + s_off + 1u, p1);
      }
      __syncwarp();
      if (lane >= K && lane < 4 * K) {
        const int p = (lane / K) - 1;
        const int pk = lane - (p + 1) * K;
        const size_t idx2 = (static_cast<size_t>(w_loc) * K + pk) * 2u;
        const uint4* const pin =
            peers.buf_self + mb_off + static_cast<size_t>(p) * kBlkU4 + idx2;
        const uint2 r0 = sh_ll_poll_u2(pin, tag);
        const uint2 r1 = sh_ll_poll_u2(pin + 1u, tag);
        c_sel = __uint_as_float(r0.x);
        c_gid = static_cast<int32_t>(r0.y);
        c_raw = __uint_as_float(r1.x);
      }

      float top_w = 0.0f;
      int32_t top_id = 0;
      float sum_w = 0.0f;
      for (int kk = 0; kk < K; ++kk) {
        float bv = c_sel;
        float br = c_raw;
        int32_t bi = c_gid;
        int32_t bpos = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const float orw = __shfl_xor_sync(0xFFFFFFFFu, br, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            br = orw;
            bi = oi;
            bpos = op;
          }
        }
        sum_w += br;
        if (lane == kk) {
          top_id = bi;
          top_w = br;
        }
        if (lane == bpos) c_sel = -INFINITY;
      }
      if (lane < K) {
        const float scale =
            norm_topk_prob ? (routed_scaling_factor / (sum_w + 1e-20f))
                           : routed_scaling_factor;
        const int slot = row * K + lane;
        out_ids[slot] = top_id;
        out_weights[slot] = top_w * scale;
        s_ids[slot] = top_id;
      }
    }
  } else {
    // TP8 (WS == 8, M <= 8): 2-hop dual-island NVLink P2P-LL merge.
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
#pragma unroll 4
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
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<48, 8, 10, false>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<16, 8, 10, false>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<96, 4, 5, false>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<96, 4, 5, true>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<32, 4, 5, false>);
    (void)cudaFuncGetAttributes(&attr, v41_tp8_shgu_router_p1_m8_kernel<32, 4, 5, true>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<48, 6, 8, 8, 10, 256>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<16, 3, 8, 8, 10, 256>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<96, 6, 4, 4, 5, 256>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<96, 6, 4, 4, 5, 512>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<32, 3, 4, 4, 5, 256>);
    (void)cudaFuncGetAttributes(
        &attr, v41_tp8_topk_plan_sh_swiglu_m8_kernel<32, 3, 4, 4, 5, 512>);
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
  const int32_t max_m = is_tp4 ? ((m * k <= 96) ? 24 : 16) : 8;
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
  const uint32_t n_rt_ctas = (e == 384) ? 60u : 20u;
  const uint32_t grid1 = n_gu_ctas + n_rt_ctas;
  const uint32_t grid2 = 1u + static_cast<uint32_t>(shared_inter >> 5);

  auto launch = [&]<int ELoc, int Kv, int Ws, int ShSk, int SkR>() -> OnecatStatus {
    const auto* x_base = static_cast<const half*>(router_desc->x_fp16);
    if constexpr (Ws == 4) {
      if (m <= 8) {
        v41_tp8_shgu_router_p1_m8_kernel<ELoc, ShSk, SkR, false>
            <<<grid1, 256, 0, cu_stream>>>(
                x_base, shared_gu_codes, shared_gu_scales, ws_sh_part_fp32,
                static_cast<const half*>(router_desc->w_fp16),
                router_desc->ws_scores_fp32, peers.rank, m, m, shared_inter,
                block_n, block_k);
        OnecatStatus st = check_kernel_launch("v41_tp8_shgu_router_p1_m8_kernel");
        if (st != ONECAT_OK) return st;
        v41_tp8_topk_plan_sh_swiglu_m8_kernel<ELoc, Kv, Ws, ShSk, SkR, 256>
            <<<grid2, 256, 0, cu_stream>>>(
                peers, router_desc->ws_scores_fp32, router_desc->bias_fp32,
                router_desc->out_ids, router_desc->out_weights, out_perm,
                out_gids, out_goff, ws_sh_part_fp32,
                static_cast<half*>(shared_mid_fp16), m, shared_inter,
                swiglu_limit, router_desc->routed_scaling_factor,
                router_desc->norm_topk_prob);
        return check_kernel_launch("v41_tp8_topk_plan_sh_swiglu_m8_kernel");
      }
      for (int32_t m0 = 0; m0 < m; m0 += 16) {
        const int32_t mc = (m - m0 > 16) ? 16 : (m - m0);
        float* const ws_sh_cur =
            ws_sh_part_fp32 + static_cast<size_t>(m0) * 2u * shared_inter;
        float* const ws_rt_cur =
            router_desc->ws_scores_fp32 +
            static_cast<size_t>(m0) * SkR * ELoc;
        if (mc <= 8) {
          v41_tp8_shgu_router_p1_m8_kernel<ELoc, ShSk, SkR, false>
              <<<grid1, 256, 0, cu_stream>>>(
                  x_base + static_cast<size_t>(m0) * 5120, shared_gu_codes,
                  shared_gu_scales, ws_sh_cur,
                  static_cast<const half*>(router_desc->w_fp16), ws_rt_cur,
                  peers.rank, mc, m, shared_inter, block_n, block_k);
        } else {
          v41_tp8_shgu_router_p1_m8_kernel<ELoc, ShSk, SkR, true>
              <<<grid1, 256, 0, cu_stream>>>(
                  x_base + static_cast<size_t>(m0) * 5120, shared_gu_codes,
                  shared_gu_scales, ws_sh_cur,
                  static_cast<const half*>(router_desc->w_fp16), ws_rt_cur,
                  peers.rank, mc, m, shared_inter, block_n, block_k);
        }
        OnecatStatus st = check_kernel_launch("v41_tp8_shgu_router_p1_m8_kernel");
        if (st != ONECAT_OK) return st;
      }
      v41_tp8_topk_plan_sh_swiglu_m8_kernel<ELoc, Kv, Ws, ShSk, SkR, 512>
          <<<grid2, 512, 0, cu_stream>>>(
              peers, router_desc->ws_scores_fp32, router_desc->bias_fp32,
              router_desc->out_ids, router_desc->out_weights, out_perm,
              out_gids, out_goff, ws_sh_part_fp32,
              static_cast<half*>(shared_mid_fp16), m, shared_inter,
              swiglu_limit, router_desc->routed_scaling_factor,
              router_desc->norm_topk_prob);
      return check_kernel_launch("v41_tp8_topk_plan_sh_swiglu_m8_kernel");
    } else {
      v41_tp8_shgu_router_p1_m8_kernel<ELoc, ShSk, SkR, false>
          <<<grid1, 256, 0, cu_stream>>>(
              x_base, shared_gu_codes, shared_gu_scales, ws_sh_part_fp32,
              static_cast<const half*>(router_desc->w_fp16),
              router_desc->ws_scores_fp32, peers.rank, m, m, shared_inter,
              block_n, block_k);
      OnecatStatus st = check_kernel_launch("v41_tp8_shgu_router_p1_m8_kernel");
      if (st != ONECAT_OK) return st;
      v41_tp8_topk_plan_sh_swiglu_m8_kernel<ELoc, Kv, Ws, ShSk, SkR, 256>
          <<<grid2, 256, 0, cu_stream>>>(
              peers, router_desc->ws_scores_fp32, router_desc->bias_fp32,
              router_desc->out_ids, router_desc->out_weights, out_perm,
              out_gids, out_goff, ws_sh_part_fp32,
              static_cast<half*>(shared_mid_fp16), m, shared_inter,
              swiglu_limit, router_desc->routed_scaling_factor,
              router_desc->norm_topk_prob);
      return check_kernel_launch("v41_tp8_topk_plan_sh_swiglu_m8_kernel");
    }
  };
  if (is_tp4) {
    return (e == 384) ? launch.template operator()<96, 6, 4, 4, 5>()
                      : launch.template operator()<32, 3, 4, 4, 5>();
  }
  return (e == 384) ? launch.template operator()<48, 6, 8, 8, 10>()
                    : launch.template operator()<16, 3, 8, 8, 10>();
}

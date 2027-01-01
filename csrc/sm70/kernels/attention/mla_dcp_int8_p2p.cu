// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: Graph-Capturable Direct-P2P & Adaptive
// Split-K 64-Head SM70 HMMA884 Flash-MLA Attention (TP4/DCP4 NVLink).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_dcp_int8_common.cuh"
#include "mla_dcp_p2p_ll_fused.cuh"
#include "mla_dcp_prefill_h64.cuh"

namespace {

using namespace onecat::mla_detail;

constexpr int kDynSmem64 = static_cast<int>(
    sizeof(half) * ((64 + 16) * 512) + sizeof(float) * (64 * 20) +
    sizeof(half) * (64 * 24));
constexpr int kDynSmem32 = static_cast<int>(
    sizeof(half) * ((32 + 32) * 512) + sizeof(float) * (32 * 20) +
    sizeof(half) * (32 * 24));
constexpr int kDynSmemH8 = static_cast<int>(
    sizeof(half) * ((8 + 16) * 512) + sizeof(float) * (8 * 8 * 16) +
    sizeof(half) * (8 * 24));

// Native 1-Head-Group (H=8) High-Occupancy Split-K SM70 HMMA884 Flash-MLA:
//   - grid=(M, 4, num_splits), 256 thr, 29.1 KiB SMEM -> exact 3 CTAs/SM!
//   - All 8 warps split D=512 (8-way QK^T & 8-way P@V) on 1 group of 8 heads
//     -> only 16 O-accumulators/thread (<= 80 regs, ZERO spill, ZERO 50% waste).
__global__ __launch_bounds__(256, 3) void mla_h8_1grp_sota_kernel(
    const __half* __restrict__ q_ag_fp16,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const MlaH8PreCompact* __restrict__ pre_arr, __half* __restrict__ split_o,
    float* __restrict__ split_lse, int32_t num_tokens, int32_t win_ring_len,
    int32_t dcp_rank, float softmax_scale, int32_t num_splits) {
  constexpr int D = 512, KC = 16;
  extern __shared__ unsigned char dsm[];
  __half* qs = reinterpret_cast<__half*>(dsm);                          //  8,192 B
  __half* ks = reinterpret_cast<__half*>(dsm + sizeof(__half) * 8 * D); // 16,384 B
  float* s_qk = reinterpret_cast<float*>(
      dsm + sizeof(__half) * (8 + KC) * D);                             //  4,096 B
  __half* ps = reinterpret_cast<__half*>(
      dsm + sizeof(__half) * (8 + KC) * D + sizeof(float) * (8 * 8 * 16));  // 384 B
  __shared__ float run_m[8], run_l[8], alpha_sh[8];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  const int32_t sid = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5,
            lane = tid & 31;

  const MlaH8PreCompact* const pre = pre_arr + tok;
  const int32_t win_start = __ldg(&pre->win_start);
  const int32_t lwin = __ldg(&pre->lwin);
  const int32_t lcomp = __ldg(&pre->lcomp);
  const int32_t tot_k = lwin + lcomp;
  const int32_t total_tiles = (tot_k + KC - 1) / KC;
  const int32_t tps = (total_tiles + num_splits - 1) / num_splits;
  const int32_t kb_start = min(tot_k, sid * tps * KC);
  const int32_t kb_end = min(tot_k, (sid + 1) * tps * KC);
  const size_t s_slot =
      static_cast<size_t>(tok) * num_splits + static_cast<size_t>(sid);

  if (kb_start >= kb_end) {
    if (tid < 8) {
      split_lse[s_slot * 32 + grp * 8 + tid] = -1e30f;
    }
    return;
  }

  const int32_t q_start = __ldg(&pre->q_start);
  const int32_t first_pos = __ldg(&pre->first_pos);
  const int32_t slot = __ldg(&pre->slot);
  const __half* const slot_ring =
      (slot >= 0) ? (win_ring_fp16 + static_cast<int64_t>(slot) * win_ring_len * D)
                  : nullptr;

  const __half* const q_src =
      q_ag_fp16 + ((static_cast<size_t>(grp) * num_tokens + tok) * 8) * D;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = tid + u * 256, h = i >> 6, c = (i & 63) << 3;
    *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
        __ldg(reinterpret_cast<const uint4*>(q_src + h * D + c));
  }
  if (tid < 8) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }

  auto load_kv_tile = [&](int32_t kb_cur, int32_t cnt_cur, uint4 dst[4]) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 6, c = (i & 63) << 3;
      if (j < cnt_cur) {
        const int32_t ki = kb_cur + j;
        if (ki < lwin) {
          const int32_t wp =
              win_start + ((ki & ~15) << 2) + (dcp_rank << 4) + (ki & 15);
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= first_pos)
                  ? (kv_normed_fp16 +
                     static_cast<int64_t>(q_start + (wp - first_pos)) * D + c)
                  : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * D +
                     c);
          dst[u] = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = __ldg(pre->comp_rows + (ki - lwin));
          const uint2 raw8 = __ldcs(reinterpret_cast<const uint2*>(
              comp_cache_i8 + static_cast<int64_t>(row) * D + c));
          const float sc =
              __ldg(comp_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
          dst[u] = dequant_i8x8_to_h2x4(raw8, sc);
        }
      } else {
        dst[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  uint4 kv[4];
  load_kv_tile(kb_start, min(KC, kb_end - kb_start), kv);

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1), r_odd = r_even + 2;
  const int q_swz = (in_quad & 7) << 3;
  const int k_r = (quad & 1) * 8 + in_quad, k_swz = (k_r & 7) << 3;
  const int d_base_qk = warp * 64 + (quad >> 1) * 32;
  const int c_col16 = (quad & 1) * 8 + (lane & 2);
  const int d_warp = warp * 64;
  const int v_k_sub = lane & 3, v_col_sub = quad * 8 + ((lane & 16) >> 2);

  float o[2][8] = {};

  for (int32_t kb = kb_start; kb < kb_end; kb += KC) {
    const int32_t count = min(KC, kb_end - kb);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(ks + j * D + (c ^ ((j & 7) << 3))) = kv[u];
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();
    if (kb + KC < kb_end) {
      load_kv_tile(kb + KC, min(KC, kb_end - (kb + KC)), kv);
    }

    float s[8] = {};
    const __half* const q_row = qs + in_quad * D;
    const __half* const k_row = ks + k_r * D;
#pragma unroll
    for (int d = 0; d < 32; d += 8) {
      const int c0 = d_base_qk + d;
      const uint4 q01 = *reinterpret_cast<const uint4*>(q_row + (c0 ^ q_swz));
      const uint4 k01 = *reinterpret_cast<const uint4*>(k_row + (c0 ^ k_swz));
      mla_mma_m8n8k4_rc(s, q01.x, q01.y, k01.x, k01.y);
      mla_mma_m8n8k4_rc(s, q01.z, q01.w, k01.z, k01.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] += __shfl_xor_sync(0xFFFFFFFFu, s[i], 8);
    if (quad < 2) {
      float* const de = s_qk + (warp * 8 + r_even) * 16 + c_col16;
      float* const do_ = s_qk + (warp * 8 + r_odd) * 16 + c_col16;
      de[0] = s[0];
      de[1] = s[1];
      de[4] = s[4];
      de[5] = s[5];
      do_[0] = s[2];
      do_[1] = s[3];
      do_[4] = s[6];
      do_[5] = s[7];
    }
    __syncthreads();

    // All 8 warps compute softmax in parallel (1 warp per head h = 0..7).
    {
      const int h = warp, j = lane;
      float sv = -INFINITY;
      if (j < count) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_qk[(w * 8 + h) * 16 + j];
        sv = acc * softmax_scale;
      }
      float mx = sv;
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
      const float m_old = run_m[h], l_old = run_l[h];
      const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
      const float e = (j < count) ? __expf(sv - m_new) : 0.0f;
      float ls = e;
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 1);
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 2);
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 4);
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 8);
      if (j < 16) ps[h * 24 + j] = __float2half_rn(e);
      if (lane == 0) {
        const bool chg = (l_old > 0.0f) && (m_new > m_old);
        const float a = chg ? __expf(m_old - m_new) : 1.0f;
        if (chg) any_rescale = 1u;
        alpha_sh[h] = a;
        run_l[h] = l_old * a + ls;
        run_m[h] = m_new;
      }
    }
    __syncthreads();

    if (any_rescale) {
      const float ae = alpha_sh[r_even], ao = alpha_sh[r_odd];
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        o[dn][0] *= ae;
        o[dn][1] *= ae;
        o[dn][4] *= ae;
        o[dn][5] *= ae;
        o[dn][2] *= ao;
        o[dn][3] *= ao;
        o[dn][6] *= ao;
        o[dn][7] *= ao;
      }
    }
    const int k_lim = (count + 3) & ~3;
    for (int ks_sub = 0; ks_sub < k_lim; ks_sub += 4) {
      const int vr = ks_sub + v_k_sub, v_swz = (vr & 7) << 3;
      const uint2 vv0 = *reinterpret_cast<const uint2*>(
          ks + vr * D + ((d_warp + v_col_sub) ^ v_swz));
      const uint2 vv1 = *reinterpret_cast<const uint2*>(
          ks + vr * D + ((d_warp + 32 + v_col_sub) ^ v_swz));
      const uint2 pa =
          *reinterpret_cast<const uint2*>(ps + in_quad * 24 + ks_sub);
      mla_mma_m8n8k4_rr(o[0], pa.x, pa.y, vv0.x, vv0.y);
      mla_mma_m8n8k4_rr(o[1], pa.x, pa.y, vv1.x, vv1.y);
    }
    __syncthreads();
  }

  if (tid < 8) {
    const float lv = run_l[tid];
    split_lse[s_slot * 32 + grp * 8 + tid] =
        (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
  }
  __half* const s_o_base = split_o + (s_slot * 32 + grp * 8) * D;
  const int c_col32 = quad * 8 + (lane & 2);
  const float inv0 = (run_l[r_even] > 0.0f) ? (1.0f / run_l[r_even]) : 0.0f;
  const float inv2 = (run_l[r_odd] > 0.0f) ? (1.0f / run_l[r_odd]) : 0.0f;
  __half* const dst0 = s_o_base + r_even * D + d_warp + c_col32;
  __half* const dst2 = s_o_base + r_odd * D + d_warp + c_col32;
#pragma unroll
  for (int dn = 0; dn < 2; ++dn) {
    const int doff = dn * 32;
    *reinterpret_cast<half2*>(dst0 + doff + 0) =
        __floats2half2_rn(o[dn][0] * inv0, o[dn][1] * inv0);
    *reinterpret_cast<half2*>(dst0 + doff + 4) =
        __floats2half2_rn(o[dn][4] * inv0, o[dn][5] * inv0);
    *reinterpret_cast<half2*>(dst2 + doff + 0) =
        __floats2half2_rn(o[dn][2] * inv2, o[dn][3] * inv2);
    *reinterpret_cast<half2*>(dst2 + doff + 4) =
        __floats2half2_rn(o[dn][6] * inv2, o[dn][7] * inv2);
  }
}

// High-throughput DCP=4 SM70 HMMA884 Flash-MLA Kernel (LocalH in {16, 8}):
// processes ALL 4 DCP head-groups (H4 = 4*LocalH in {64, 32} heads) in 1 CTA:
//   - Q[H4,512] resident ONCE in XOR-swizzled SMEM (ZERO Q reloads!)
//   - DirectP2p=true reads Q directly over NVLink (zero AG Q!) and pushes
//     coalesced 128B O+LSE straight to peer buffers (zero A2A O+LSE!)
//   - SplitK=true partitions total_keys across splits so M=1..40 saturates SMs
//     while reading each KV row ONCE across all H4 heads!
//   - LocalH=16: 512T (16 warps), 93.4 KiB SMEM; LocalH=8: 256T (8 warps),
//     56.1 KiB SMEM. <=128 regs, lmem == 0B!
template <bool DirectP2p, bool SplitK, int LocalH>
__global__ __launch_bounds__((LocalH == 16) ? 512 : 256,
                             (LocalH == 16) ? 1 : 2) void
mla_dcp_int8_fused64_hmma_kernel(
    const __half* __restrict__ q_fp16, MlaP2pPeers4 peers,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_size, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, float softmax_scale, int32_t num_splits) {
  static_assert(LocalH == 16 || LocalH == 8);
  constexpr int H = LocalH, H_SHIFT = (LocalH == 16) ? 4 : 3, H_MASK = H - 1;
  constexpr int H4 = 4 * H, D = 512, KC = 16;
  constexpr int KS_BUFS = (LocalH == 8) ? 2 : 1;
  constexpr int NT = (LocalH == 16) ? 512 : 256;
  constexpr int KV_U = (KC * (D / 8)) / NT;
  constexpr int G_U4_SHIFT = (LocalH == 16) ? 10 : 9;
  constexpr int G_U4_MASK = (1 << G_U4_SHIFT) - 1;
  constexpr int QKLD = 20, PLD = 24;
  extern __shared__ unsigned char dsm[];
  __half* qs = reinterpret_cast<__half*>(dsm);                                        // 65,536 or 32,768 B
  __half* ks = reinterpret_cast<__half*>(dsm + sizeof(__half) * H4 * D);              // 16,384 or 32,768 B
  float* s_qk = reinterpret_cast<float*>(
      dsm + sizeof(__half) * (H4 + KS_BUFS * KC) * D);                                //  5,120 or  2,560 B
  __half* ps = reinterpret_cast<__half*>(
      dsm + sizeof(__half) * (H4 + KS_BUFS * KC) * D + sizeof(float) * H4 * QKLD);    //  3,072 or  1,536 B
  __shared__ int32_t s_win_pos[128], s_comp_rows[512];
  __shared__ int32_t s_local_win_n, s_local_comp_n, s_kb_start, s_kb_end;
  __shared__ int32_t s_q_start, s_first_pos;
  __shared__ const __half* s_slot_ring;
  __shared__ float run_m[H4], run_l[H4], alpha_sh[H4];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens || dcp_size != 4) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  if (warp == 0) {
    const int32_t global_tok = token_offset + tok;
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t pos = __ldg(positions + global_tok);
    const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
    mla_dcp_compact_keys(lane, seq, pos, slot, tok, window_size, ratio,
                         block_size, max_blocks_per_seq, topk, dcp_mask,
                         dcp_shift, dcp_rank, virtual_dummy_block,
                         phys_dummy_block, comp_cache_i8, comp_scales_fp32,
                         block_table, topk_indices, s_win_pos, s_comp_rows,
                         s_local_win_n, s_local_comp_n);
    if (lane == 0) {
      const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
      s_q_start = q_start;
      s_first_pos = (seq >= 0 && kv_normed_fp16 != nullptr)
                        ? __ldg(positions + q_start)
                        : INT_MAX;
      s_slot_ring = (slot >= 0)
                        ? (win_ring_fp16 +
                           static_cast<int64_t>(slot) * win_ring_len * D)
                        : nullptr;
      const int32_t tot_k = s_local_win_n + s_local_comp_n;
      if constexpr (SplitK) {
        const int32_t sid = static_cast<int32_t>(blockIdx.y);
        const int32_t total_tiles = (tot_k + KC - 1) / KC;
        const int32_t tps = (total_tiles + num_splits - 1) / num_splits;
        s_kb_start = min(tot_k, sid * tps * KC);
        s_kb_end = min(tot_k, (sid + 1) * tps * KC);
      } else {
        s_kb_start = 0;
        s_kb_end = tot_k;
      }
    }
  }
  // Load ALL H4 Q heads ONCE into XOR-swizzled SMEM (warp-striped across all 3 NVLink peers + local HBM!).
  if constexpr (DirectP2p) {
    const int pair = tid >> 6, c = (tid & 63) << 3;
    const int g = ((pair & 3) + dcp_rank) & 3;
    const __half* qp =
        mla_pick4(g, peers.q) + static_cast<size_t>(tok) * H * D + c;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int hl = (LocalH == 16) ? ((u << 1) | (pair >> 2)) : u;
      const int h = (g << H_SHIFT) | hl;
      const auto* sp = reinterpret_cast<const uint4*>(qp + hl * D);
      *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
          (g == dcp_rank) ? __ldg(sp) : mla_ld_cg_v4(sp);
    }
  } else {
    for (int i = tid; i < H4 * (D / 8); i += NT) {
      const int h = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
          __ldg(reinterpret_cast<const uint4*>(
              q_fp16 + ((static_cast<size_t>(h >> H_SHIFT) * num_tokens + tok) * H +
                        (h & H_MASK)) * D + c));
    }
  }
  if (tid < H4) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }
  __syncthreads();

  const int32_t kb_start = s_kb_start;
  if (kb_start >= s_kb_end) {
    if constexpr (SplitK) {
      if (tid < H4) {
        const size_t s_slot =
            static_cast<size_t>(tok) * num_splits + static_cast<size_t>(blockIdx.y);
        lse_local_fp32[s_slot * H4 + tid] = -1e30f;
      }
      return;
    } else {
      if (tid < H4) {
        const int g = tid >> H_SHIFT, hl = tid & H_MASK;
        float* ls = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(DirectP2p ? mla_pick4(g, peers.lse)
                                                 : lse_local_fp32) +
            static_cast<int64_t>(DirectP2p ? dcp_rank : g) * peer_stride_bytes) +
            static_cast<size_t>(tok) * H + hl;
        if (DirectP2p && g != dcp_rank) mla_st_cg_f32(ls, -1e30f);
        else *ls = -1e30f;
      }
      for (int i = tid; i < H4 * (D / 8); i += NT) {
        const int g = DirectP2p ? (((i >> G_U4_SHIFT) + dcp_rank) & 3)
                                : (i >> G_U4_SHIFT),
                  o_idx = i & G_U4_MASK;
        auto* os = reinterpret_cast<uint4*>(
            reinterpret_cast<__half*>(
                static_cast<uint8_t*>(DirectP2p ? mla_pick4(g, peers.out)
                                                : out_local_fp16) +
                static_cast<int64_t>(DirectP2p ? dcp_rank : g) *
                    peer_stride_bytes) +
            static_cast<size_t>(tok) * H * D) + o_idx;
        if (DirectP2p && g != dcp_rank)
          mla_st_cg_v4(os, make_uint4(0u, 0u, 0u, 0u));
        else
          *os = make_uint4(0u, 0u, 0u, 0u);
      }
      return;
    }
  }

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1), r_odd = r_even + 2;

  float o[4][2][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int dn = 0; dn < 2; ++dn)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[hm][dn][i] = 0.0f;

  auto load_kv_tile = [&](int32_t kb_cur, int32_t cnt_cur, uint4* dst) {
    const int32_t lwin = s_local_win_n;
    const int32_t fpos = s_first_pos;
    const int32_t qst = s_q_start;
    const __half* const sring = s_slot_ring;
#pragma unroll
    for (int u = 0; u < KV_U; ++u) {
      const int i = tid + u * NT, j = i >> 6, c = (i & 63) << 3;
      if (j < cnt_cur) {
        const int32_t ki = kb_cur + j;
        if (ki < lwin) {
          const int32_t wp = s_win_pos[ki];
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= fpos)
                  ? (kv_normed_fp16 +
                     static_cast<int64_t>(qst + (wp - fpos)) * D + c)
                  : (sring + static_cast<int64_t>(wp % win_ring_len) * D + c);
          dst[u] = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = s_comp_rows[ki - lwin];
          const uint2 raw8 = __ldcs(reinterpret_cast<const uint2*>(
              comp_cache_i8 + static_cast<int64_t>(row) * D + c));
          const float sc =
              __ldg(comp_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
          dst[u] = dequant_i8x8_to_h2x4(raw8, sc);
        }
      } else {
        dst[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto load_kv_to_smem = [&](int32_t kb_cur, int32_t cnt_cur, __half* dst_ks) {
    const int32_t lwin = s_local_win_n;
    const int32_t fpos = s_first_pos;
    const int32_t qst = s_q_start;
    const __half* const sring = s_slot_ring;
#pragma unroll
    for (int u = 0; u < KV_U; ++u) {
      const int i = tid + u * NT, j = i >> 6, c = (i & 63) << 3;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (j < cnt_cur) {
        const int32_t ki = kb_cur + j;
        if (ki < lwin) {
          const int32_t wp = s_win_pos[ki];
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= fpos)
                  ? (kv_normed_fp16 +
                     static_cast<int64_t>(qst + (wp - fpos)) * D + c)
                  : (sring + static_cast<int64_t>(wp % win_ring_len) * D + c);
          val = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = s_comp_rows[ki - lwin];
          const uint2 raw8 = __ldcs(reinterpret_cast<const uint2*>(
              comp_cache_i8 + static_cast<int64_t>(row) * D + c));
          const float sc =
              __ldg(comp_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
          val = dequant_i8x8_to_h2x4(raw8, sc);
        }
      }
      *reinterpret_cast<uint4*>(dst_ks + j * D + (c ^ ((j & 7) << 3))) = val;
    }
  };

  uint4 kv[KS_BUFS == 1 ? KV_U : 1];
  int cur_buf = 0;
  if constexpr (KS_BUFS == 2) {
    load_kv_to_smem(kb_start, min(KC, s_kb_end - kb_start), ks);
    __syncthreads();
  } else {
    load_kv_tile(kb_start, min(KC, s_kb_end - kb_start), kv);
  }

  for (int32_t kb = kb_start; kb < s_kb_end; kb += KC) {
    const int32_t count = min(KC, s_kb_end - kb);
    __half* const ks_cur = (KS_BUFS == 2) ? (ks + cur_buf * (KC * D)) : ks;
    if constexpr (KS_BUFS == 2) {
      if (tid == 0) any_rescale = 0u;
      if (kb + KC < s_kb_end) {
        load_kv_to_smem(kb + KC, min(KC, s_kb_end - (kb + KC)),
                        ks + (cur_buf ^ 1) * (KC * D));
      }
    } else {
#pragma unroll
      for (int u = 0; u < KV_U; ++u) {
        const int i = tid + u * NT, j = i >> 6, c = (i & 63) << 3;
        *reinterpret_cast<uint4*>(ks + j * D + (c ^ ((j & 7) << 3))) = kv[u];
      }
      if (tid == 0) any_rescale = 0u;
      __syncthreads();
      if (kb + KC < s_kb_end) {
        load_kv_tile(kb + KC, min(KC, s_kb_end - (kb + KC)), kv);
      }
    }

    // Q[H4,512] @ K[16,512]^T
    {
      const int wm = warp >> 1, wk = warp & 1;
      const int q_h = wm * 8 + in_quad, q_swz = (q_h & 7) << 3;
      const int k_r = (quad & 1) * 8 + in_quad, k_swz = (k_r & 7) << 3;
      const int d_base = wk * 256 + (quad >> 1) * 128;
      const int c_col16 = (quad & 1) * 8 + (lane & 2);
      float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const __half* q_row = qs + q_h * D;
      const __half* k_row = ks_cur + k_r * D;
#pragma unroll 2
      for (int d = 0; d < 128; d += 8) {
        const int c0 = d_base + d;
        const uint4 q01 = *reinterpret_cast<const uint4*>(q_row + (c0 ^ q_swz));
        const uint4 k01 = *reinterpret_cast<const uint4*>(k_row + (c0 ^ k_swz));
        mla_mma_m8n8k4_rc(s, q01.x, q01.y, k01.x, k01.y);
        mla_mma_m8n8k4_rc(s, q01.z, q01.w, k01.z, k01.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
        s[i] += __shfl_xor_sync(0xFFFFFFFFu, s[i], 8);
      const int he = wm * 8 + r_even, ho = wm * 8 + r_odd;
      if (wk == 1 && quad < 2) {
        s_qk[he * QKLD + c_col16 + 0] = s[0];
        s_qk[he * QKLD + c_col16 + 1] = s[1];
        s_qk[he * QKLD + c_col16 + 4] = s[4];
        s_qk[he * QKLD + c_col16 + 5] = s[5];
        s_qk[ho * QKLD + c_col16 + 0] = s[2];
        s_qk[ho * QKLD + c_col16 + 1] = s[3];
        s_qk[ho * QKLD + c_col16 + 4] = s[6];
        s_qk[ho * QKLD + c_col16 + 5] = s[7];
      }
      __syncthreads();

      if (wk == 0) {
        auto finish_row = [&](int h, float v0, float v1, float v2, float v3) {
          const float sv0 =
              (c_col16 + 0 < count)
                  ? ((v0 + s_qk[h * QKLD + c_col16 + 0]) * softmax_scale)
                  : -INFINITY;
          const float sv1 =
              (c_col16 + 1 < count)
                  ? ((v1 + s_qk[h * QKLD + c_col16 + 1]) * softmax_scale)
                  : -INFINITY;
          const float sv2 =
              (c_col16 + 4 < count)
                  ? ((v2 + s_qk[h * QKLD + c_col16 + 4]) * softmax_scale)
                  : -INFINITY;
          const float sv3 =
              (c_col16 + 5 < count)
                  ? ((v3 + s_qk[h * QKLD + c_col16 + 5]) * softmax_scale)
                  : -INFINITY;
          float mx = fmaxf(fmaxf(sv0, sv1), fmaxf(sv2, sv3));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
          const float m_old = run_m[h], l_old = run_l[h];
          const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
          const float e0 = (c_col16 + 0 < count) ? __expf(sv0 - m_new) : 0.0f;
          const float e1 = (c_col16 + 1 < count) ? __expf(sv1 - m_new) : 0.0f;
          const float e2 = (c_col16 + 4 < count) ? __expf(sv2 - m_new) : 0.0f;
          const float e3 = (c_col16 + 5 < count) ? __expf(sv3 - m_new) : 0.0f;
          float ls = (e0 + e1) + (e2 + e3);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 2);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 4);
          if (quad < 2) {
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 0) =
                __floats2half2_rn(e0, e1);
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 4) =
                __floats2half2_rn(e2, e3);
          }
          if (quad == 0 && (lane & 2) == 0) {
            const bool chg = (l_old > 0.0f) && (m_new > m_old);
            const float a = chg ? __expf(m_old - m_new) : 1.0f;
            if (chg) any_rescale = 1u;
            alpha_sh[h] = a;
            run_l[h] = l_old * a + ls;
            run_m[h] = m_new;
          }
        };
        finish_row(he, s[0], s[1], s[4], s[5]);
        finish_row(ho, s[2], s[3], s[6], s[7]);
      }
      __syncthreads();
    }

    // Conditional rescale + P[64,16] @ V[16,512]
    {
      const int wh = warp >> 3, d_warp = (warp & 7) * 64;
      const int v_k_sub = lane & 3, v_col_sub = quad * 8 + ((lane & 16) >> 2);
      if (any_rescale) {
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const float ae = alpha_sh[wh * 32 + hm * 8 + r_even];
          const float ao = alpha_sh[wh * 32 + hm * 8 + r_odd];
#pragma unroll
          for (int dn = 0; dn < 2; ++dn) {
            o[hm][dn][0] *= ae;
            o[hm][dn][1] *= ae;
            o[hm][dn][4] *= ae;
            o[hm][dn][5] *= ae;
            o[hm][dn][2] *= ao;
            o[hm][dn][3] *= ao;
            o[hm][dn][6] *= ao;
            o[hm][dn][7] *= ao;
          }
        }
      }
      const int k_lim = (count + 3) & ~3;
      for (int ks_sub = 0; ks_sub < k_lim; ks_sub += 4) {
        const int vr = ks_sub + v_k_sub, v_swz = (vr & 7) << 3;
        const uint2 vv0 = *reinterpret_cast<const uint2*>(
            ks_cur + vr * D + ((d_warp + v_col_sub) ^ v_swz));
        const uint2 vv1 = *reinterpret_cast<const uint2*>(
            ks_cur + vr * D + ((d_warp + 32 + v_col_sub) ^ v_swz));
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const uint2 pa = *reinterpret_cast<const uint2*>(
              ps + (wh * 32 + hm * 8 + in_quad) * PLD + ks_sub);
          mla_mma_m8n8k4_rr(o[hm][0], pa.x, pa.y, vv0.x, vv0.y);
          mla_mma_m8n8k4_rr(o[hm][1], pa.x, pa.y, vv1.x, vv1.y);
        }
      }
      __syncthreads();
      if constexpr (KS_BUFS == 2) cur_buf ^= 1;
    }
  }

  // Epilogue
  const int wh = warp >> 3, d_warp = (warp & 7) * 64,
            c_col32 = quad * 8 + (lane & 2);
  if constexpr (SplitK) {
    const size_t s_slot =
        static_cast<size_t>(tok) * num_splits + static_cast<size_t>(blockIdx.y);
    if (tid < H4) {
      const float lv = run_l[tid];
      lse_local_fp32[s_slot * H4 + tid] =
          (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    }
    __half* const s_o_base =
        static_cast<__half*>(out_local_fp16) + s_slot * H4 * D;
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* dst0 = s_o_base + h0 * D + d_warp + c_col32;
      __half* dst2 = s_o_base + h2 * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(dst0 + doff + 0) =
            __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(dst0 + doff + 4) =
            __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(dst2 + doff + 0) =
            __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(dst2 + doff + 4) =
            __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
    return;
  }

  if (tid < H4) {
    const int g = tid >> H_SHIFT, hl = tid & H_MASK;
    const float lv = run_l[tid],
                lse_v = (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    float* lb = DirectP2p ? mla_pick4(g, peers.lse) : lse_local_fp32;
    float* ls = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(lb) +
        static_cast<int64_t>(DirectP2p ? dcp_rank : g) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H + hl;
    if (DirectP2p && g != dcp_rank) mla_st_cg_f32(ls, lse_v);
    else *ls = lse_v;
  }
  if constexpr (DirectP2p) {
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* s0 = qs + h0 * D + d_warp + c_col32;
      __half* s2 = qs + h2 * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(s0 + doff + 0) =
            __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(s0 + doff + 4) =
            __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(s2 + doff + 0) =
            __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(s2 + doff + 4) =
            __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
    __syncthreads();
    const int pair = tid >> 6, c = (tid & 63) << 3;
    const int g = ((pair & 3) + dcp_rank) & 3;
    __half* dst_b = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(mla_pick4(g, peers.out)) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H * D + c;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int hl = (LocalH == 16) ? ((u << 1) | (pair >> 2)) : u;
      const int h = (g << H_SHIFT) | hl;
      const uint4 v = *reinterpret_cast<const uint4*>(qs + h * D + c);
      auto* dp = reinterpret_cast<uint4*>(dst_b + hl * D);
      if (g == dcp_rank) *dp = v;
      else mla_st_cg_v4(dp, v);
    }
  } else {
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int g_hm = (LocalH == 16) ? (wh * 2 + (hm >> 1)) : hm;
      __half* o_dst_hm = reinterpret_cast<__half*>(
          static_cast<uint8_t*>(out_local_fp16) +
          static_cast<int64_t>(g_hm) * peer_stride_bytes) +
          static_cast<size_t>(tok) * H * D;
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* dst0 = o_dst_hm + (h0 & H_MASK) * D + d_warp + c_col32;
      __half* dst2 = o_dst_hm + (h2 & H_MASK) * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(dst0 + doff + 0) =
            __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(dst0 + doff + 4) =
            __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(dst2 + doff + 0) =
            __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(dst2 + doff + 4) =
            __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
  }
}

// Ring-rotated Split-K LSE Reduce + Coalesced 128-bit Direct NVLink O+LSE Push.
template <int LocalH>
__global__ __launch_bounds__(64, 8) void mla_dcp_splitk_reduce_p2p_kernel(
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32, MlaP2pPeers4 peers,
    int64_t peer_stride_bytes, int32_t num_tokens, int32_t dcp_rank,
    int32_t num_splits) {
  static_assert(LocalH == 16 || LocalH == 8);
  constexpr int H = LocalH, H_SHIFT = (LocalH == 16) ? 4 : 3, H_MASK = H - 1;
  constexpr int H4 = 4 * H, D = 512;
  __shared__ float s_w[16];
  __shared__ float s_inv_z;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t by = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tok >= num_tokens || by >= H4) return;

  const int g = ((by >> H_SHIFT) + dcp_rank) & 3;
  const int hl = by & H_MASK;
  const int h = (g << H_SHIFT) | hl;
  const size_t base_s = static_cast<size_t>(tok) * num_splits;

  if (tid == 0) {
    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H4 + h];
      if (lv > -1e20f) g_max = fmaxf(g_max, lv);
    }
    float z = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H4 + h];
      const float w = (lv > -1e20f) ? expf(lv - g_max) : 0.0f;
      s_w[s] = w;
      z += w;
    }
    const float lse_v = (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
    float* ls = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(mla_pick4(g, peers.lse)) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H + hl;
    if (g != dcp_rank) mla_st_cg_f32(ls, lse_v);
    else *ls = lse_v;
    s_inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
  }
  __syncthreads();

  const int d = tid * 8;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(
        split_o_fp16 + ((base_s + s) * H4 + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    a0 = fmaf(w, f0.x, a0);
    a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2);
    a3 = fmaf(w, f1.y, a3);
    a4 = fmaf(w, f2.x, a4);
    a5 = fmaf(w, f2.y, a5);
    a6 = fmaf(w, f3.x, a6);
    a7 = fmaf(w, f3.y, a7);
  }
  const float inv = s_inv_z;
  const half2 h0 = __floats2half2_rn(a0 * inv, a1 * inv);
  const half2 h1 = __floats2half2_rn(a2 * inv, a3 * inv);
  const half2 h2 = __floats2half2_rn(a4 * inv, a5 * inv);
  const half2 h3 = __floats2half2_rn(a6 * inv, a7 * inv);
  const uint4 out_v = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
  auto* dst = reinterpret_cast<uint4*>(
      reinterpret_cast<__half*>(
          static_cast<uint8_t*>(mla_pick4(g, peers.out)) +
          static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
      (static_cast<size_t>(tok) * H + hl) * D + d);
  if (g == dcp_rank) *dst = out_v;
  else mla_st_cg_v4(dst, out_v);
}

}  // namespace

namespace onecat::mla_detail {

OnecatStatus launch_mla_dcp_fused64_local(
    const OnecatMlaDcpInt8AttnDesc* desc, int target_dev, int32_t dcp_size,
    int32_t dcp_mask, int32_t dcp_shift, cudaStream_t cu_stream) {
  static std::atomic<uint32_t> smem_mask_f64{0u};
  static std::atomic<uint32_t> smem_mask_f32{0u};
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  const MlaP2pPeers4 empty_peers{};
  if (desc->local_q_heads == 8) {
    if (dcp_size == 4 && desc->head_dim == 512 && desc->num_tokens >= 64) {
      return launch_mla_dcp_prefill_h32_2cta<false, 8>(desc, empty_peers,
                                                       dev_bit, cu_stream);
    }
    mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<false, false, 8>,
                        smem_mask_f32, dev_bit, kDynSmem32);
    mla_dcp_int8_fused64_hmma_kernel<false, false, 8>
        <<<static_cast<unsigned int>(desc->num_tokens), 256, kDynSmem32,
           cu_stream>>>(
            static_cast<const __half*>(desc->q_fp16), empty_peers,
            static_cast<const __half*>(desc->win_ring_fp16),
            static_cast<const __half*>(desc->kv_normed_fp16),
            static_cast<const int8_t*>(desc->comp_cache_i8),
            desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
            desc->query_start_loc, desc->state_slots, desc->positions,
            desc->topk_indices, desc->out_local_fp16, desc->lse_local_fp32,
            desc->peer_stride_bytes, desc->num_tokens,
            desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
            desc->ratio, desc->window_size, desc->win_ring_len, desc->topk,
            dcp_size, dcp_mask, dcp_shift, desc->dcp_rank,
            desc->virtual_dummy_block, desc->phys_dummy_block,
            desc->softmax_scale, 1);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_dcp_int8(fused32)");
  }
  if (desc->local_q_heads == 16 && dcp_size == 4 && desc->head_dim == 512 &&
      desc->num_tokens >= 64) {
    return launch_mla_dcp_prefill_h32_2cta<false, 16>(desc, empty_peers,
                                                      dev_bit, cu_stream);
  }
  mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<false, false, 16>,
                      smem_mask_f64, dev_bit, kDynSmem64);
  mla_dcp_int8_fused64_hmma_kernel<false, false, 16>
      <<<static_cast<unsigned int>(desc->num_tokens), 512, kDynSmem64,
         cu_stream>>>(
          static_cast<const __half*>(desc->q_fp16), empty_peers,
          static_cast<const __half*>(desc->win_ring_fp16),
          static_cast<const __half*>(desc->kv_normed_fp16),
          static_cast<const int8_t*>(desc->comp_cache_i8),
          desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
          desc->query_start_loc, desc->state_slots, desc->positions,
          desc->topk_indices, desc->out_local_fp16, desc->lse_local_fp32,
          desc->peer_stride_bytes, desc->num_tokens,
          desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
          desc->ratio, desc->window_size, desc->win_ring_len, desc->topk,
          dcp_size, dcp_mask, dcp_shift, desc->dcp_rank,
          desc->virtual_dummy_block, desc->phys_dummy_block,
          desc->softmax_scale, 1);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8(fused64)");
}

}  // namespace onecat::mla_detail

extern "C" {

OnecatStatus onecat_attn_mla_dcp_int8_p2p(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_p2p: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_dcp_int8_p2p");
  }
  static std::atomic<uint32_t> smem_mask_p2p{0u};
  static std::atomic<uint32_t> smem_mask_p2p_sk{0u};
  static std::atomic<uint32_t> smem_mask_p2p_h8{0u};
  static std::atomic<uint32_t> smem_mask_p2p_sk_h8{0u};
  static std::atomic<uint32_t> smem_mask_h8_sota{0u};
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;

  // num_tokens == 0 with (comm, q_fp16, out_local_fp16): pre-register & pin
  // peer pointers + preload SMEM attrs so CUDA Graph capture has ZERO CPU sync!
  if (desc->num_tokens <= 0) {
    if (comm != nullptr && desc->q_fp16 != nullptr &&
        desc->out_local_fp16 != nullptr) {
      mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, false, 16>,
                          smem_mask_p2p, dev_bit, kDynSmem64);
      mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, true, 16>,
                          smem_mask_p2p_sk, dev_bit, kDynSmem64);
      mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, false, 8>,
                          smem_mask_p2p_h8, dev_bit, kDynSmem32);
      mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, true, 8>,
                          smem_mask_p2p_sk_h8, dev_bit, kDynSmem32);
      mla_ensure_max_smem(mla_h8_1grp_sota_kernel, smem_mask_h8_sota, dev_bit,
                          kDynSmemH8);
      onecat::mla_detail::preload_mla_dcp_prefill_h32_2cta_smem(dev_bit);
      onecat::mla_detail::preload_mla_dcp_hmma_p2p_smem(target_dev);
      onecat::mla_detail::preload_mla_dcp_ll_fused();
      const void* q_arr[onecat::comm::kMaxP2PRanks] = {};
      void* o_arr[onecat::comm::kMaxP2PRanks] = {};
      void* l_arr[onecat::comm::kMaxP2PRanks] = {};
      if (!onecat::comm::p2p_exchange_3ptrs_cached(
              comm, desc->q_fp16, desc->out_local_fp16, nullptr,
              /*allow_barrier=*/true, q_arr, o_arr, l_arr)) {
        onecat::detail::set_last_error(
            "onecat_attn_mla_dcp_int8_p2p: pre-register requires 4-GPU local "
            "full-mesh NVLink P2P");
        return ONECAT_ERR_UNSUPPORTED;
      }
    }
    return ONECAT_OK;
  }

  if (!comm || !desc->q_fp16 || !desc->win_ring_fp16 || !desc->token_to_seq ||
      !desc->query_start_loc || !desc->state_slots || !desc->positions ||
      !desc->out_local_fp16 || !desc->lse_local_fp32 ||
      (desc->local_q_heads != 16 && desc->local_q_heads != 8) ||
      desc->head_dim != 512 ||
      desc->dcp_size != 4 || desc->dcp_rank < 0 || desc->dcp_rank >= 4 ||
      desc->block_size <= 0 || desc->window_size <= 0 ||
      desc->win_ring_len <= 0 ||
      (desc->ratio != 0 && desc->ratio != 1 && desc->ratio != 2) ||
      (desc->ratio > 0 &&
       (!desc->block_table || desc->max_blocks_per_seq <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_int8_p2p: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool is_capturing =
      (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
       cap_st != cudaStreamCaptureStatusNone);

  // Set SMEM attributes BEFORE any cross-GPU barrier (no-op if pre-registered).
  const bool is_h8 = (desc->local_q_heads == 8);
  if (is_h8) {
    mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, false, 8>,
                        smem_mask_p2p_h8, dev_bit, kDynSmem32);
    mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, true, 8>,
                        smem_mask_p2p_sk_h8, dev_bit, kDynSmem32);
    mla_ensure_max_smem(mla_h8_1grp_sota_kernel, smem_mask_h8_sota, dev_bit,
                        kDynSmemH8);
  } else {
    mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, false, 16>,
                        smem_mask_p2p, dev_bit, kDynSmem64);
    mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, true, 16>,
                        smem_mask_p2p_sk, dev_bit, kDynSmem64);
  }
  if (desc->num_tokens >= 64) {
    onecat::mla_detail::preload_mla_dcp_prefill_h32_2cta_smem(dev_bit);
  }

  const void* q_arr[onecat::comm::kMaxP2PRanks] = {};
  void* o_arr[onecat::comm::kMaxP2PRanks] = {};
  void* l_arr[onecat::comm::kMaxP2PRanks] = {};
  const bool xchg_ok =
      is_capturing
          ? onecat::comm::p2p_exchange_3ptrs_cached(
                comm, desc->q_fp16, desc->out_local_fp16, desc->lse_local_fp32,
                /*allow_barrier=*/false, q_arr, o_arr, l_arr)
          : onecat::comm::p2p_exchange_3ptrs(
                comm, desc->q_fp16, desc->out_local_fp16, desc->lse_local_fp32,
                q_arr, o_arr, l_arr);
  if (!xchg_ok) {
    onecat::detail::set_last_error(
        is_capturing
            ? "onecat_attn_mla_dcp_int8_p2p: peer pointers not pre-registered "
              "before CUDA graph capture"
            : "onecat_attn_mla_dcp_int8_p2p: requires 4-GPU local full-mesh "
              "NVLink P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  MlaP2pPeers4 peers{};
  for (int r = 0; r < 4; ++r) {
    peers.q[r] = static_cast<const __half*>(q_arr[r]);
    peers.out[r] = o_arr[r];
    peers.lse[r] = static_cast<float*>(l_arr[r]);
  }

  // Native LocalH=8 SOTA Split-K fast path (M <= 16, TP8/DCP4 decode/verify):
  //   1) 1-RTT LL AllGather Q (replaces pre-barrier, zero NVLink Q multiplication)
  //   2) 8-warp pre-compaction of topk_indices (O(1) window pos formula)
  //   3) 1-head-group 3-CTA/SM HMMA884 Flash-MLA (SK=10 -> 240 CTAs = 1 wave!)
  //   4) Ring-rotated direct NVLink O+LSE push + single post-barrier!
  if (is_h8 && desc->ratio > 0 && desc->num_tokens <= 16 &&
      desc->workspace != nullptr) {
    const int32_t m = desc->num_tokens;
    const int32_t sk = (m <= 6) ? 10 : ((m <= 10) ? 6 : 4);
    const size_t q_ag_bytes =
        ((4u * static_cast<size_t>(m) * 8u * 512u * sizeof(__half)) + 255u) &
        ~size_t(255u);
    const size_t pre_bytes =
        (static_cast<size_t>(m) * sizeof(MlaH8PreCompact) + 255u) &
        ~size_t(255u);
    const size_t slots = static_cast<size_t>(m) * static_cast<size_t>(sk);
    const size_t lse_bytes =
        (slots * 32u * sizeof(float) + 255u) & ~size_t(255u);
    const size_t o_bytes = slots * 32u * 512u * sizeof(__half);
    if (q_ag_bytes + pre_bytes + lse_bytes + o_bytes <= desc->workspace_bytes) {
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      auto* ws_q_ag = reinterpret_cast<__half*>(ws);
      auto* ws_pre = reinterpret_cast<MlaH8PreCompact*>(ws + q_ag_bytes);
      auto* split_lse = reinterpret_cast<float*>(ws + q_ag_bytes + pre_bytes);
      auto* split_o = reinterpret_cast<__half*>(
          ws + q_ag_bytes + pre_bytes + lse_bytes);
      OnecatStatus st = onecat::comm::p2p_all_gather(
          comm, desc->q_fp16, ws_q_ag,
          static_cast<size_t>(m) * 8u * 512u, ONECAT_DTYPE_FP16, stream);
      if (st != ONECAT_OK) return st;
      mla_precompact_256t_kernel<<<static_cast<unsigned int>(m), 256, 0,
                                   cu_stream>>>(
          static_cast<const __half*>(desc->kv_normed_fp16),
          static_cast<const int8_t*>(desc->comp_cache_i8),
          desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
          desc->query_start_loc, desc->state_slots, desc->positions,
          desc->topk_indices, ws_pre, m, desc->token_offset,
          desc->max_blocks_per_seq, desc->block_size, desc->ratio,
          desc->window_size, desc->topk, desc->dcp_rank,
          desc->virtual_dummy_block, desc->phys_dummy_block);
      st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_mla_dcp_int8_p2p(h8_precompact)");
      if (st != ONECAT_OK) return st;
      mla_h8_1grp_sota_kernel<<<dim3(static_cast<unsigned int>(m), 4u,
                                     static_cast<unsigned int>(sk)),
                                256, kDynSmemH8, cu_stream>>>(
          ws_q_ag, static_cast<const __half*>(desc->win_ring_fp16),
          static_cast<const __half*>(desc->kv_normed_fp16),
          static_cast<const int8_t*>(desc->comp_cache_i8),
          desc->comp_scales_fp32, ws_pre, split_o, split_lse, m,
          desc->win_ring_len, desc->dcp_rank, desc->softmax_scale, sk);
      st = onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_dcp_int8_p2p(h8_sota)");
      if (st != ONECAT_OK) return st;
      mla_dcp_splitk_reduce_p2p_kernel<8>
          <<<dim3(static_cast<unsigned int>(m), 32u), 64, 0, cu_stream>>>(
              split_o, split_lse, peers, desc->peer_stride_bytes, m,
              desc->dcp_rank, sk);
      st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_mla_dcp_int8_p2p(h8_reduce)");
      if (st != ONECAT_OK) return st;
      return onecat::comm::p2p_barrier(comm, stream);
    }
  }

  // Hybrid zero-A2A fast path for TP4 (LocalH=16) small/mid batches (M <= 32):
  if (!is_h8 && desc->ratio > 0 && desc->num_tokens <= 32 &&
      desc->workspace != nullptr) {
    const size_t q_elems =
        static_cast<size_t>(desc->num_tokens) * 16u * 512u;
    const size_t q_ag_bytes =
        (4u * q_elems * sizeof(__half) + 255u) & ~size_t(255u);
    if (q_ag_bytes < desc->workspace_bytes) {
      OnecatStatus st = onecat::comm::p2p_all_gather(
          comm, desc->q_fp16, desc->workspace, q_elems, ONECAT_DTYPE_FP16,
          stream);
      if (st != ONECAT_OK) return st;
      st = onecat::mla_detail::launch_mla_dcp_hmma_p2p_out(
          desc, static_cast<const __half*>(desc->workspace), peers,
          static_cast<uint8_t*>(desc->workspace) + q_ag_bytes,
          desc->workspace_bytes - q_ag_bytes, target_dev, cu_stream);
      if (st != ONECAT_OK) return st;
      return onecat::comm::p2p_barrier(comm, stream);
    }
  }

  // Split-K for M <= 28 (fills more SMs while keeping NVLink Q pulls small);
  // M >= 29 runs num_splits = 1 (single NVLink Q pull, zero reduce kernel).
  const size_t h4 = is_h8 ? 32u : 64u;
  int32_t num_splits = 1;
  if (desc->ratio > 0 && desc->num_tokens <= 28 && desc->workspace != nullptr) {
    const int32_t desired =
        is_h8 ? ((desc->num_tokens <= 10) ? 4 : 2)
              : ((desc->num_tokens <= 8) ? 8 : ((desc->num_tokens <= 16) ? 4 : 2));
    const size_t total_slots =
        static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(desired);
    const size_t lse_bytes =
        (total_slots * h4 * sizeof(float) + 255u) & ~size_t(255u);
    if (lse_bytes + total_slots * h4 * 512u * sizeof(__half) <=
        desc->workspace_bytes) {
      num_splits = desired;
    }
  }

  // Single-kernel persistent Push-Ring prefill fast path (LocalH=16/8, M>=256):
  // fuses pre/post 4-GPU barriers and eliminates NVLink PULL+PUSH contention.
  if (num_splits == 1 &&
      desc->num_tokens >= onecat::mla_detail::kPrefillH32PushRingMinTokens) {
    bool ring_launched = false;
    OnecatStatus ring_st =
        is_h8
            ? onecat::mla_detail::try_launch_mla_dcp_prefill_h32_push_ring<8>(
                  comm, desc, peers, target_dev, dev_bit, cu_stream,
                  &ring_launched)
            : onecat::mla_detail::try_launch_mla_dcp_prefill_h32_push_ring<16>(
                  comm, desc, peers, target_dev, dev_bit, cu_stream,
                  &ring_launched);
    if (ring_launched) return ring_st;
  }

  OnecatStatus st = onecat::comm::p2p_barrier(comm, stream);
  if (st != ONECAT_OK) return st;

  if (num_splits > 1) {
    const size_t total_slots =
        static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(num_splits);
    const size_t lse_bytes =
        (total_slots * h4 * sizeof(float) + 255u) & ~size_t(255u);
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    auto* split_lse = reinterpret_cast<float*>(ws);
    auto* split_o = reinterpret_cast<__half*>(ws + lse_bytes);
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(num_splits));
    if (is_h8) {
      mla_dcp_int8_fused64_hmma_kernel<true, true, 8>
          <<<grid, 256, kDynSmem32, cu_stream>>>(
              nullptr, peers, static_cast<const __half*>(desc->win_ring_fp16),
              static_cast<const __half*>(desc->kv_normed_fp16),
              static_cast<const int8_t*>(desc->comp_cache_i8),
              desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
              desc->query_start_loc, desc->state_slots, desc->positions,
              desc->topk_indices, split_o, split_lse,
              desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
              desc->max_blocks_per_seq, desc->block_size, desc->ratio,
              desc->window_size, desc->win_ring_len, desc->topk, 4, 3, 2,
              desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale, num_splits);
    } else {
      mla_dcp_int8_fused64_hmma_kernel<true, true, 16>
          <<<grid, 512, kDynSmem64, cu_stream>>>(
              nullptr, peers, static_cast<const __half*>(desc->win_ring_fp16),
              static_cast<const __half*>(desc->kv_normed_fp16),
              static_cast<const int8_t*>(desc->comp_cache_i8),
              desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
              desc->query_start_loc, desc->state_slots, desc->positions,
              desc->topk_indices, split_o, split_lse,
              desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
              desc->max_blocks_per_seq, desc->block_size, desc->ratio,
              desc->window_size, desc->win_ring_len, desc->topk, 4, 3, 2,
              desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale, num_splits);
    }
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8_p2p(splitk)");
    if (st != ONECAT_OK) return st;
    if (is_h8) {
      mla_dcp_splitk_reduce_p2p_kernel<8>
          <<<dim3(static_cast<unsigned int>(desc->num_tokens), 32u), 64, 0,
             cu_stream>>>(split_o, split_lse, peers, desc->peer_stride_bytes,
                          desc->num_tokens, desc->dcp_rank, num_splits);
    } else {
      mla_dcp_splitk_reduce_p2p_kernel<16>
          <<<dim3(static_cast<unsigned int>(desc->num_tokens), 64u), 64, 0,
             cu_stream>>>(split_o, split_lse, peers, desc->peer_stride_bytes,
                          desc->num_tokens, desc->dcp_rank, num_splits);
    }
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8_p2p(reduce)");
    if (st != ONECAT_OK) return st;
  } else {
    if (is_h8 && desc->num_tokens >= 64) {
      st = onecat::mla_detail::launch_mla_dcp_prefill_h32_2cta<true, 8>(
          desc, peers, dev_bit, cu_stream);
      if (st != ONECAT_OK) return st;
    } else if (is_h8) {
      mla_dcp_int8_fused64_hmma_kernel<true, false, 8>
          <<<static_cast<unsigned int>(desc->num_tokens), 256, kDynSmem32,
             cu_stream>>>(
              nullptr, peers, static_cast<const __half*>(desc->win_ring_fp16),
              static_cast<const __half*>(desc->kv_normed_fp16),
              static_cast<const int8_t*>(desc->comp_cache_i8),
              desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
              desc->query_start_loc, desc->state_slots, desc->positions,
              desc->topk_indices, nullptr, nullptr,
              desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
              desc->max_blocks_per_seq, desc->block_size, desc->ratio,
              desc->window_size, desc->win_ring_len, desc->topk, 4, 3, 2,
              desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale, 1);
      st = onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_dcp_int8_p2p");
      if (st != ONECAT_OK) return st;
    } else if (desc->num_tokens >= 64) {
      st = onecat::mla_detail::launch_mla_dcp_prefill_h32_2cta<true>(
          desc, peers, dev_bit, cu_stream);
      if (st != ONECAT_OK) return st;
    } else {
      mla_dcp_int8_fused64_hmma_kernel<true, false, 16>
          <<<static_cast<unsigned int>(desc->num_tokens), 512, kDynSmem64,
             cu_stream>>>(
              nullptr, peers, static_cast<const __half*>(desc->win_ring_fp16),
              static_cast<const __half*>(desc->kv_normed_fp16),
              static_cast<const int8_t*>(desc->comp_cache_i8),
              desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
              desc->query_start_loc, desc->state_slots, desc->positions,
              desc->topk_indices, nullptr, nullptr,
              desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
              desc->max_blocks_per_seq, desc->block_size, desc->ratio,
              desc->window_size, desc->win_ring_len, desc->topk, 4, 3, 2,
              desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale, 1);
      st = onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_dcp_int8_p2p");
      if (st != ONECAT_OK) return st;
    }
  }
  return onecat::comm::p2p_barrier(comm, stream);
}

OnecatStatus onecat_attn_mla_ring_prep_dcp_ag_fp16(
    OnecatComm comm, const OnecatMlaRingPrepDesc* desc, void* q_ag_out_fp16,
    OnecatStream stream) {
  return onecat::mla_detail::launch_mla_ring_prep_dcp_ag_fp16_impl(
      comm, desc, q_ag_out_fp16, stream);
}

OnecatStatus onecat_attn_mla_dcp_int8_ll_fused(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* attn_desc,
    const OnecatMlaDcpCombineDesc* combine_desc, void* precompact_cache_buf,
    int32_t reuse_precompact, OnecatStream stream) {
  if (!attn_desc || !combine_desc) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_int8_ll_fused: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_dcp_int8_ll_fused");
  }
  static std::atomic<uint32_t> smem_mask_ll_sota{0u};
  static std::atomic<uint32_t> smem_mask_ll_4grp{0u};
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  mla_ensure_max_smem(mla_h8_1grp_sota_kernel, smem_mask_ll_sota, dev_bit,
                      kDynSmemH8);
  mla_ensure_max_smem(onecat::mla_detail::mla_h8_4grp_sota_kernel,
                      smem_mask_ll_4grp, dev_bit,
                      onecat::mla_detail::kDynSmemH8_4Grp);
  if (attn_desc->num_tokens <= 0) {
    onecat::mla_detail::preload_mla_dcp_ll_fused();
    (void)cudaGetLastError();
    return ONECAT_OK;
  }
  if (!comm || !attn_desc->q_fp16 || !attn_desc->win_ring_fp16 ||
      !attn_desc->token_to_seq || !attn_desc->query_start_loc ||
      !attn_desc->state_slots || !attn_desc->positions ||
      !attn_desc->workspace || !combine_desc->out_fp16 ||
      !precompact_cache_buf ||
      (combine_desc->cos_sin_cache &&
       (!combine_desc->positions || combine_desc->max_position <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_int8_ll_fused: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t m = attn_desc->num_tokens;
  const int32_t lh = attn_desc->local_q_heads;
  const bool is_h16 = (lh == 16);
  const int32_t max_m = is_h16 ? 32 : 64;
  if (comm->world_size != 4 || comm->p2p_group == nullptr ||
      !comm->has_nvlink_p2p || (lh != 8 && lh != 16) ||
      attn_desc->head_dim != 512 || attn_desc->dcp_size != 4 ||
      attn_desc->dcp_rank != comm->rank || attn_desc->ratio < 0 || m > max_m ||
      combine_desc->num_tokens != m || combine_desc->num_q_heads != lh ||
      combine_desc->head_dim != 512 || combine_desc->num_shards != 4 ||
      (!is_h16 && combine_desc->group2_layout != 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_int8_ll_fused: unsupported config");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t num_hg = lh >> 3;
  const bool use_4grp = is_h16 || (m >= 5);
  const int32_t sk =
      (attn_desc->ratio == 0)
          ? ((m <= 20) ? 2 : 1)
          : (is_h16 ? ((m <= 4) ? 10 : ((m <= 6) ? 6 : ((m <= 8) ? 5 : ((m <= 10) ? 4 : ((m <= 12) ? 3 : ((m <= 20) ? 2 : 1))))))
                    : (use_4grp ? ((m <= 8) ? 10 : ((m <= 12) ? 6 : ((m <= 16) ? 5 : ((m <= 24) ? 3 : ((m <= 40) ? 2 : 1)))))
                                : 10));
  const size_t slots =
      static_cast<size_t>(m) * static_cast<size_t>(num_hg) *
      static_cast<size_t>(sk);
  const size_t lse_bytes =
      (slots * 32u * sizeof(float) + 255u) & ~size_t(255u);
  const size_t o_bytes = slots * 32u * 512u * sizeof(__half);
  if (lse_bytes + o_bytes > attn_desc->workspace_bytes) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_int8_ll_fused: workspace too small");
    return ONECAT_ERR_OOM;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* pre_buf = static_cast<MlaH8PreCompact*>(precompact_cache_buf);
  if (reuse_precompact == 0) {
    mla_precompact_256t_kernel<<<static_cast<unsigned int>(m), 256, 0,
                                 cu_stream>>>(
        static_cast<const __half*>(attn_desc->kv_normed_fp16),
        static_cast<const int8_t*>(attn_desc->comp_cache_i8),
        attn_desc->comp_scales_fp32, attn_desc->block_table,
        attn_desc->token_to_seq, attn_desc->query_start_loc,
        attn_desc->state_slots, attn_desc->positions, attn_desc->topk_indices,
        pre_buf, m, attn_desc->token_offset, attn_desc->max_blocks_per_seq,
        attn_desc->block_size, attn_desc->ratio, attn_desc->window_size,
        attn_desc->topk, attn_desc->dcp_rank, attn_desc->virtual_dummy_block,
        attn_desc->phys_dummy_block);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_dcp_int8_ll_fused(precompact)");
    if (st != ONECAT_OK) return st;
  }
  auto* ws = static_cast<uint8_t*>(attn_desc->workspace);
  auto* split_lse = reinterpret_cast<float*>(ws);
  auto* split_o = reinterpret_cast<__half*>(ws + lse_bytes);
  if (use_4grp) {
    onecat::mla_detail::mla_h8_4grp_sota_kernel<<<
        dim3(static_cast<unsigned int>(m), static_cast<unsigned int>(sk),
             static_cast<unsigned int>(num_hg)),
        512, onecat::mla_detail::kDynSmemH8_4Grp, cu_stream>>>(
        static_cast<const __half*>(attn_desc->q_fp16),
        static_cast<const __half*>(attn_desc->win_ring_fp16),
        static_cast<const __half*>(attn_desc->kv_normed_fp16),
        static_cast<const int8_t*>(attn_desc->comp_cache_i8),
        attn_desc->comp_scales_fp32, pre_buf, split_o, split_lse, m,
        attn_desc->win_ring_len, attn_desc->dcp_rank, attn_desc->softmax_scale,
        sk, lh);
  } else {
    mla_h8_1grp_sota_kernel<<<dim3(static_cast<unsigned int>(m), 4u,
                                   static_cast<unsigned int>(sk)),
                              256, kDynSmemH8, cu_stream>>>(
        static_cast<const __half*>(attn_desc->q_fp16),
        static_cast<const __half*>(attn_desc->win_ring_fp16),
        static_cast<const __half*>(attn_desc->kv_normed_fp16),
        static_cast<const int8_t*>(attn_desc->comp_cache_i8),
        attn_desc->comp_scales_fp32, pre_buf, split_o, split_lse, m,
        attn_desc->win_ring_len, attn_desc->dcp_rank, attn_desc->softmax_scale,
        sk);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_dcp_int8_ll_fused(h8_sota)");
  if (st != ONECAT_OK) return st;

  const onecat::comm::P2PDevTable* tbl =
      comm->p2p_group->dev_tables[comm->rank];
  auto launch_comb = [&]<int Kpc, int Hq>(unsigned int gy) -> OnecatStatus {
    onecat::mla_detail::mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<
        Kpc, Hq><<<dim3(static_cast<unsigned int>(m), gy), 256, 0, cu_stream>>>(
        tbl, comm->rank, split_o, split_lse, combine_desc->attn_sink_fp32,
        combine_desc->cos_sin_cache, combine_desc->positions,
        static_cast<__half*>(combine_desc->out_fp16), m, sk,
        combine_desc->max_position, combine_desc->out_token_offset,
        combine_desc->group2_layout, combine_desc->out_group_stride_tokens);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_dcp_int8_ll_fused(ll_combine)");
  };
  if (is_h16) {
    if (m <= 10) return launch_comb.template operator()<2, 16>(8u);
    if (m <= 20) return launch_comb.template operator()<4, 16>(4u);
    return launch_comb.template operator()<8, 16>(2u);
  }
  if (m <= 10) return launch_comb.template operator()<1, 8>(8u);
  if (m <= 20) return launch_comb.template operator()<2, 8>(4u);
  if (m <= 32) return launch_comb.template operator()<4, 8>(2u);
  return launch_comb.template operator()<8, 8>(1u);
}

OnecatStatus onecat_attn_mla_idx_rope_qw_dcp_ag(
    OnecatComm comm, const void* q_in_fp16, const void* x_hidden_fp16,
    const void* weights_proj_fp16, const float* cos_sin_cache,
    const int32_t* positions, void* q_ag_out_fp16, float* w_ag_out_fp32,
    int32_t num_tokens, int32_t max_position, float weight_scale,
    OnecatStream stream) {
  return onecat::mla_detail::launch_mla_idx_rope_qw_dcp_ag_impl(
      comm, q_in_fp16, x_hidden_fp16, weights_proj_fp16, cos_sin_cache,
      positions, q_ag_out_fp16, w_ag_out_fp32, num_tokens, max_position,
      weight_scale, stream);
}

OnecatStatus onecat_attn_mla_dcp_ll_all_gather_u64(
    OnecatComm comm, const uint64_t* src_u64, uint64_t* dst_u64,
    int32_t count_u64, OnecatStream stream) {
  return onecat::mla_detail::launch_mla_dcp_ll_all_gather_u64_impl(
      comm, src_u64, dst_u64, count_u64, stream);
}

}  // extern "C"

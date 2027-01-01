// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM V2 — SM70 Phase 3 Absorbed 576-Dim MLA DCP4 1-RTT LL NVLink P2P Fused
//
// Exports onecat_attn_mla_dcp_latent576_p2p and onecat_attn_mla_dcp_latent576_ll_fused.
// Zero Torch / Python / getenv. Strict SM70 zero-spill (lmem == 0B, regs <= 128).
//
// Three-stage zero-barrier pipeline (onecat_attn_mla_dcp_latent576_ll_fused):
//   Stage 1: All-256-thread 1-pass concurrent 3-peer 1-RTT LL NVLink P2P Q AllGather
//            overlapped with vectorized int4 8x-MLP TopK PreCompact (62 regs, 128B SMEM).
//   Stage 2: ArchY_Sep<HasWin, HasCur> (H_cta=32, KC=32, 512 thr, 75 KiB SMEM, 0B spill, 128 regs):
//            - Q_nope[32,512] + Q_rope[32,64] 100% in registers (36 regs, 0 qs SMEM)
//            - Separate ps[32,40] (2.5 KiB) enables k_rope prefetch into kr during Softmax
//            - Tile-0 s_nrows overlapped with Q load; next-tile s_nrows overlapped with Q@K^T
//            - Hoisted single-branch INT8x16 dequant + flipped 1-way STS.128
//            - Async LDG.128 KV prefetch over P@V + compile-time <HasWin, HasCur> specialization
//            - ZERO-SHFL Q@K^T + Half-warp 8-SHFL LDS.64 Softmax + 1-way swizzled Epilogue
//   Stage 3: 80-CTA strided SplitK-Reduce + 1-RTT LL NVLink Exchange + Fused Combine
//            - 8-lane parallel warp-shfl Split-K LSE reduction + early LSE push
//            - Concurrent 3-peer LDG.128.STRONG.SYS burst O poll overlapped with s_own
//            - Immediate per-peer kEmpty clear + single-round barrier elision (ll_ar_buf 100% 0xFFFFFFFF)


#include "kernels/attention/dcp_hmma_common.cuh"
#include "kernels/attention/mla_dcp_latent576_detail.cuh"
#define ONECAT_MLA576_PREFILL_P2P 1
#include "kernels/attention/mla_dcp_latent576_prefill.cuh"
#include "onecat/ops_attention_mla.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>

namespace {

using namespace onecat::mla_detail;
using namespace onecat::mla576_detail;
using namespace onecat::comm;

// ============================================================================
// STAGE 2: ArchY_Sep<HasWin> — H_cta=32, KC=32, 512 thr, 75 KiB SMEM, 0B spill, 128 regs
// ============================================================================
constexpr int kSmemArchY = static_cast<int>(
    sizeof(__half) * 32 * 512 +
    sizeof(__half) * 32 * 64 +
    sizeof(float) * 8 * (32 * 36 + 16) +
    sizeof(__half) * 32 * 40);

// +128-half padding breaks exact 64 KiB L2 cache set aliasing in Stage 3.
constexpr size_t kSplitSlotStrideH = 64u * 512u + 128u;

template <bool HasWin, bool HasCur>
__global__ __launch_bounds__(512, 1) void mla576_archy_hmma_kernel(
    const __half* __restrict__ q_ag_fp16,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_cur_fp16,
    const int8_t* __restrict__ c_kv_cache_i8,
    const float* __restrict__ c_kv_scales_fp32,
    const __half* __restrict__ k_rope_cache_fp16,
    const Mla576PreCompact* __restrict__ pre_arr,
    __half* __restrict__ split_o_fp16,
    float* __restrict__ split_lse_fp32,
    int32_t num_tokens, int32_t win_ring_len, int32_t dcp_rank,
    float softmax_scale, int32_t num_splits) {
  constexpr int H = 16, H2 = 32, H4 = 64, D = 512, R = 64, QDIM = 576, KC = 32;
  constexpr int NT = 512, QKLD = 36, PLD = 40, QK_STRIDE = H2 * QKLD + 16;

  extern __shared__ __align__(128) unsigned char dsm[];
  __half* ks = reinterpret_cast<__half*>(dsm);
  __half* kr = ks + KC * D;
  float* s_qk = reinterpret_cast<float*>(kr + KC * R);
  __half* ps = reinterpret_cast<__half*>(s_qk + 8 * QK_STRIDE);

  __shared__ float run_m[H2], run_l[H2], alpha_sh[H2];
  __shared__ int32_t s_nrows[KC];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t hg = static_cast<int32_t>(blockIdx.y);
  const int32_t sid = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const Mla576PreCompact* const pre = pre_arr + tok;
  const int32_t lwin = HasWin ? __ldg(&pre->lwin) : 0;
  const int32_t lcomp = __ldg(&pre->lcomp);
  const int32_t tot_k = lwin + lcomp;
  const int32_t total_u16 = (tot_k + 15) >> 4;
  const int32_t base_u16 = total_u16 / num_splits;
  const int32_t rem_u16 = total_u16 - base_u16 * num_splits;
  const int32_t u16_beg = sid * base_u16 + min(sid, rem_u16);
  const int32_t u16_end = u16_beg + base_u16 + (sid < rem_u16 ? 1 : 0);
  const int32_t kb_start = min(tot_k, u16_beg << 4);
  const int32_t kb_end = min(tot_k, u16_end << 4);
  const size_t s_slot = static_cast<size_t>(tok) * num_splits + sid;
  const int32_t h_base = hg * H2;

  if (kb_start >= kb_end) {
    if (tid < H2) split_lse_fp32[s_slot * H4 + h_base + tid] = -1e30f;
    return;
  }

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int wm = warp >> 2;
  const int wk = warp & 3;
  const int d_slice = wk * 2 + (quad >> 1);
  const int d_base = d_slice * 64;
  const int r_base = d_slice * 8;

  // Overlap tile-0 sparse row indices with Q register load.
  if (kb_start >= lwin && tid < KC) {
    const int32_t cnt0 = min(KC, kb_end - kb_start);
    s_nrows[tid] =
        (tid < cnt0) ? __ldg(pre->comp_rows + (kb_start - lwin) + tid) : -1;
  }

  uint4 q_reg[8];
  uint4 qr_reg;
  {
    const int gh = h_base + wm * 8 + in_quad;
    const __half* qp =
        q_ag_fp16 +
        (((size_t)(gh >> 4) * num_tokens + tok) * H + (gh & 15)) * QDIM;
#pragma unroll
    for (int di = 0; di < 8; ++di) {
      q_reg[di] = __ldg(reinterpret_cast<const uint4*>(qp + d_base + di * 8));
    }
    qr_reg = __ldg(reinterpret_cast<const uint4*>(qp + D + r_base));
  }
  if (tid < H2) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }

  float o[4][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int i = 0; i < 8; ++i) o[hm][i] = 0.0f;

  uint4 pf_raw0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_raw1 = make_uint4(0u, 0u, 0u, 0u);
  float pf_sc0 = 0.0f, pf_sc1 = 0.0f;

  // Pre-issue tile-0 sparse KV + k_rope loads before entering the main loop.
  // Because lwin <= 32 == KC on DCP4, every subsequent sparse tile is prefetched.
  if (kb_start >= lwin) {
    __syncthreads();
    const int c16 = lane << 4, sc_grp = lane >> 2;
    const int32_t r0 = s_nrows[warp];
    const int32_t r1 = s_nrows[warp + 16];
    if (r0 >= 0) {
      pf_raw0 = __ldg(reinterpret_cast<const uint4*>(
          c_kv_cache_i8 + static_cast<int64_t>(r0) * D + c16));
      pf_sc0 = __ldg(c_kv_scales_fp32 + static_cast<int64_t>(r0) * 8 + sc_grp);
    }
    if (r1 >= 0) {
      pf_raw1 = __ldg(reinterpret_cast<const uint4*>(
          c_kv_cache_i8 + static_cast<int64_t>(r1) * D + c16));
      pf_sc1 = __ldg(c_kv_scales_fp32 + static_cast<int64_t>(r1) * 8 + sc_grp);
    }
    if (tid < 256) {
      const int rj = tid >> 3, rc = (tid & 7) << 3;
      const int32_t rrow = s_nrows[rj];
      const uint4 rv = (rrow >= 0)
          ? __ldg(reinterpret_cast<const uint4*>(
                k_rope_cache_fp16 + static_cast<int64_t>(rrow) * R + rc))
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(kr + rj * R + (rc ^ swz64_v3(rj))) = rv;
    }
  }

  for (int32_t kb = kb_start; kb < kb_end;) {
    const bool is_win = HasWin && (kb < lwin);
    const int32_t seg_end = is_win ? min(kb_end, lwin) : kb_end;
    const int32_t count = min(KC, seg_end - kb);

    if constexpr (HasWin) {
      if (is_win) {
        const int32_t win_start = __ldg(&pre->win_start);
        const int32_t q_start = HasCur ? __ldg(&pre->q_start) : 0;
        const int32_t first_pos = HasCur ? __ldg(&pre->first_pos) : INT_MAX;
        const int32_t slot = __ldg(&pre->slot);
        const __half* const slot_ring =
            (slot >= 0 && win_ring_fp16 != nullptr)
                ? (win_ring_fp16 +
                   static_cast<int64_t>(slot) * win_ring_len * QDIM)
                : nullptr;
        for (int half = 0; half < 2; ++half) {
          if (half == 1 && count <= 16) break;
          uint4 v[2];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int i = tid + (half * 2 + u) * NT;
            const int j = i >> 6;
            const int c = (i & 63) << 3;
            v[u] = make_uint4(0u, 0u, 0u, 0u);
            if (j < count) {
              const int32_t wp = win_pos_at_dcp4(kb + j, win_start, dcp_rank);
              const __half* src =
                  slot_ring + static_cast<int64_t>(fast_mod_ring(wp, win_ring_len)) * QDIM + c;
              if constexpr (HasCur) {
                if (wp >= first_pos) {
                  src = kv_cur_fp16 + static_cast<int64_t>(q_start + (wp - first_pos)) * QDIM + c;
                }
              }
              v[u] = __ldg(reinterpret_cast<const uint4*>(src));
            }
          }
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int i = tid + (half * 2 + u) * NT;
            const int j = i >> 6;
            const int c = (i & 63) << 3;
            *reinterpret_cast<uint4*>(ks + j * D + (c ^ swz512_v3(j))) = v[u];
          }
        }
        if (tid < 256 && (count > 16 || tid < 128)) {
          const int rj = tid >> 3, rc = (tid & 7) << 3;
          uint4 rv = make_uint4(0u, 0u, 0u, 0u);
          if (rj < count) {
            const int32_t wp = win_pos_at_dcp4(kb + rj, win_start, dcp_rank);
            const __half* src =
                slot_ring + static_cast<int64_t>(fast_mod_ring(wp, win_ring_len)) * QDIM + D + rc;
            if constexpr (HasCur) {
              if (wp >= first_pos) {
                src = kv_cur_fp16 + static_cast<int64_t>(q_start + (wp - first_pos)) * QDIM + D + rc;
              }
            }
            rv = __ldg(reinterpret_cast<const uint4*>(src));
          }
          *reinterpret_cast<uint4*>(kr + rj * R + (rc ^ swz64_v3(rj))) = rv;
        }
      }
    }
    if (!is_win) {
      const int c16 = lane << 4, flip = (lane & 4) ? 8 : 0;
      const int w_swz0 = swz512_v3(warp), w_swz1 = swz512_v3(warp + 16);
      if (__builtin_expect(warp < count, 1)) {
        dequant_i8x16_store_v3(pf_raw0, pf_sc0, ks + warp * D, c16, w_swz0, flip);
      } else {
        *reinterpret_cast<uint4*>(ks + warp * D + ((c16 + flip) ^ w_swz0)) =
            make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(ks + warp * D + ((c16 + 8 - flip) ^ w_swz0)) =
            make_uint4(0u, 0u, 0u, 0u);
      }
      if (__builtin_expect(count > 16, 1)) {
        if (__builtin_expect(warp + 16 < count, 1)) {
          dequant_i8x16_store_v3(pf_raw1, pf_sc1, ks + (warp + 16) * D, c16,
                                 w_swz1, flip);
        } else {
          *reinterpret_cast<uint4*>(ks + (warp + 16) * D +
                                    ((c16 + flip) ^ w_swz1)) =
              make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(ks + (warp + 16) * D +
                                    ((c16 + 8 - flip) ^ w_swz1)) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();

    // Pre-load next tile row indices EARLY (overlapped with all 36 Q@K^T HMMAs).
    const int32_t next_kb = kb + count;
    if (tid < KC && next_kb < kb_end && next_kb >= lwin) {
      const int32_t next_cnt = min(KC, kb_end - next_kb);
      s_nrows[tid] =
          (tid < next_cnt) ? __ldg(pre->comp_rows + (next_kb - lwin) + tid) : -1;
    }

    // ZERO-SHFL Q@K^T (1-way swz512_v3 LDS.128 + 1-way QK_STRIDE STS.64)
    const int k_sub0 = (quad & 1) * 8 + in_quad;
    const int k_sub1 = 16 + k_sub0;
    const int k_swz0 = swz512_v3(k_sub0);
    const int k_swz1 = swz512_v3(k_sub1);
    const __half* const kp0 = ks + k_sub0 * D;
    const __half* const kp1 = ks + k_sub1 * D;
    float s0[8] = {}, s1[8] = {};
    if (count > 16) {
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const int dc = d_base + di * 8;
        const uint4 kv0 = *reinterpret_cast<const uint4*>(kp0 + (dc ^ k_swz0));
        const uint4 kv1 = *reinterpret_cast<const uint4*>(kp1 + (dc ^ k_swz1));
        mla_mma_m8n8k4_rc(s0, q_reg[di].x, q_reg[di].y, kv0.x, kv0.y);
        mla_mma_m8n8k4_rc(s1, q_reg[di].x, q_reg[di].y, kv1.x, kv1.y);
        mla_mma_m8n8k4_rc(s0, q_reg[di].z, q_reg[di].w, kv0.z, kv0.w);
        mla_mma_m8n8k4_rc(s1, q_reg[di].z, q_reg[di].w, kv1.z, kv1.w);
      }
      {
        const uint4 krv0 = *reinterpret_cast<const uint4*>(
            kr + k_sub0 * R + (r_base ^ swz64_v3(k_sub0)));
        const uint4 krv1 = *reinterpret_cast<const uint4*>(
            kr + k_sub1 * R + (r_base ^ swz64_v3(k_sub1)));
        mla_mma_m8n8k4_rc(s0, qr_reg.x, qr_reg.y, krv0.x, krv0.y);
        mla_mma_m8n8k4_rc(s1, qr_reg.x, qr_reg.y, krv1.x, krv1.y);
        mla_mma_m8n8k4_rc(s0, qr_reg.z, qr_reg.w, krv0.z, krv0.w);
        mla_mma_m8n8k4_rc(s1, qr_reg.z, qr_reg.w, krv1.z, krv1.w);
      }
    } else {
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const uint4 kv0 =
            *reinterpret_cast<const uint4*>(kp0 + ((d_base + di * 8) ^ k_swz0));
        mla_mma_m8n8k4_rc(s0, q_reg[di].x, q_reg[di].y, kv0.x, kv0.y);
        mla_mma_m8n8k4_rc(s0, q_reg[di].z, q_reg[di].w, kv0.z, kv0.w);
      }
      {
        const uint4 krv0 = *reinterpret_cast<const uint4*>(
            kr + k_sub0 * R + (r_base ^ swz64_v3(k_sub0)));
        mla_mma_m8n8k4_rc(s0, qr_reg.x, qr_reg.y, krv0.x, krv0.y);
        mla_mma_m8n8k4_rc(s0, qr_reg.z, qr_reg.w, krv0.z, krv0.w);
      }
    }
    const int r_even = ((lane & 16) >> 2) + (lane & 1);
    const int r_odd = r_even + 2;
    const int c_col16 = (quad & 1) * 8 + (lane & 2);
    float* const my_sqk = s_qk + d_slice * QK_STRIDE;
    const int he = wm * 8 + r_even, ho = wm * 8 + r_odd;
    *reinterpret_cast<float2*>(my_sqk + he * QKLD + c_col16 + 0) =
        make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(my_sqk + he * QKLD + c_col16 + 4) =
        make_float2(s0[4], s0[5]);
    *reinterpret_cast<float2*>(my_sqk + ho * QKLD + c_col16 + 0) =
        make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(my_sqk + ho * QKLD + c_col16 + 4) =
        make_float2(s0[6], s0[7]);
    if (count > 16) {
      *reinterpret_cast<float2*>(my_sqk + he * QKLD + 16 + c_col16 + 0) =
          make_float2(s1[0], s1[1]);
      *reinterpret_cast<float2*>(my_sqk + he * QKLD + 16 + c_col16 + 4) =
          make_float2(s1[4], s1[5]);
      *reinterpret_cast<float2*>(my_sqk + ho * QKLD + 16 + c_col16 + 0) =
          make_float2(s1[2], s1[3]);
      *reinterpret_cast<float2*>(my_sqk + ho * QKLD + 16 + c_col16 + 4) =
          make_float2(s1[6], s1[7]);
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();

    // Prefetch next tile k_rope into kr during Softmax (ps is separate).
    const bool do_kr_pf = (next_kb < kb_end && next_kb >= lwin && tid < 256);
    uint4 next_kr = make_uint4(0u, 0u, 0u, 0u);
    if (do_kr_pf) {
      const int rj = tid >> 3, rc = (tid & 7) << 3;
      const int32_t rrow = s_nrows[rj];
      if (rrow >= 0) {
        next_kr = __ldg(reinterpret_cast<const uint4*>(
            k_rope_cache_fp16 + static_cast<int64_t>(rrow) * R + rc));
      }
      if constexpr (!HasWin) {
        *reinterpret_cast<uint4*>(kr + rj * R + (rc ^ swz64_v3(rj))) = next_kr;
      }
    }

    // Half-Warp 8-SHFL LDS.64 Softmax
    const int hw = lane >> 4, k_pair = lane & 15, k2 = k_pair << 1;
    const int h = warp * 2 + hw;
    const bool live0 = (k2 < count), live1 = (k2 + 1 < count);
    float sv0 = -INFINITY, sv1 = -INFINITY;
    if (live0) {
      const int off = h * QKLD + k2;
      const float2 p0 = *reinterpret_cast<const float2*>(s_qk + off);
      const float2 p1 =
          *reinterpret_cast<const float2*>(s_qk + QK_STRIDE + off);
      const float2 p2 =
          *reinterpret_cast<const float2*>(s_qk + 2 * QK_STRIDE + off);
      const float2 p3 =
          *reinterpret_cast<const float2*>(s_qk + 3 * QK_STRIDE + off);
      const float2 p4 =
          *reinterpret_cast<const float2*>(s_qk + 4 * QK_STRIDE + off);
      const float2 p5 =
          *reinterpret_cast<const float2*>(s_qk + 5 * QK_STRIDE + off);
      const float2 p6 =
          *reinterpret_cast<const float2*>(s_qk + 6 * QK_STRIDE + off);
      const float2 p7 =
          *reinterpret_cast<const float2*>(s_qk + 7 * QK_STRIDE + off);
      sv0 = (((p0.x + p1.x) + (p2.x + p3.x)) +
             ((p4.x + p5.x) + (p6.x + p7.x))) *
            softmax_scale;
      if (live1) {
        sv1 = (((p0.y + p1.y) + (p2.y + p3.y)) +
               ((p4.y + p5.y) + (p6.y + p7.y))) *
              softmax_scale;
      }
    }
    float mx = fmaxf(sv0, sv1);
#pragma unroll
    for (int sh = 8; sh > 0; sh >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, sh));
    }
    const float m_old = run_m[h], l_old = run_l[h];
    const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
    const float e0 = live0 ? __expf(sv0 - m_new) : 0.0f;
    const float e1 = live1 ? __expf(sv1 - m_new) : 0.0f;
    *reinterpret_cast<half2*>(ps + h * PLD + k2) = __floats2half2_rn(e0, e1);
    float ls = e0 + e1;
#pragma unroll
    for (int sh = 8; sh > 0; sh >>= 1) {
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, sh);
    }
    if (k_pair == 0) {
      const bool chg = (l_old > 0.0f) && (m_new > m_old);
      const float a = chg ? __expf(m_old - m_new) : 1.0f;
      if (chg) any_rescale = 1u;
      alpha_sh[h] = a;
      run_l[h] = l_old * a + ls;
      run_m[h] = m_new;
    }
    if constexpr (HasWin) {
      if (do_kr_pf) {
        const int rj = tid >> 3, rc = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(kr + rj * R + (rc ^ swz64_v3(rj))) = next_kr;
      }
    }
    __syncthreads();

    // Zero-spill asynchronous LDG.128 prefetch of next sparse tile over P@V
    if (next_kb < kb_end && next_kb >= lwin) {
      const int c16 = lane << 4, sc_grp = lane >> 2;
      const int32_t r0 = s_nrows[warp];
      const int32_t r1 = s_nrows[warp + 16];
      if (r0 >= 0) {
        pf_raw0 = __ldg(reinterpret_cast<const uint4*>(
            c_kv_cache_i8 + static_cast<int64_t>(r0) * D + c16));
        pf_sc0 =
            __ldg(c_kv_scales_fp32 + static_cast<int64_t>(r0) * 8 + sc_grp);
      }
      if (r1 >= 0) {
        pf_raw1 = __ldg(reinterpret_cast<const uint4*>(
            c_kv_cache_i8 + static_cast<int64_t>(r1) * D + c16));
        pf_sc1 =
            __ldg(c_kv_scales_fp32 + static_cast<int64_t>(r1) * 8 + sc_grp);
      }
    }

    if (any_rescale) {
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const float ae = alpha_sh[hm * 8 + r_even];
        const float ao = alpha_sh[hm * 8 + r_odd];
        o[hm][0] *= ae; o[hm][1] *= ae; o[hm][4] *= ae; o[hm][5] *= ae;
        o[hm][2] *= ao; o[hm][3] *= ao; o[hm][6] *= ao; o[hm][7] *= ao;
      }
    }

    // Constant-folded zero-address-arith P@V
    const int d_warp = warp * 32;
    const int v_k_sub = lane & 3;
    const int v_col_sub = quad * 8 + ((lane & 16) >> 2);
    const int col0 = (d_warp + v_col_sub) ^ swz512_v3(v_k_sub);
    const int col1 = col0 ^ 16;
    const __half* const kb0 = ks + v_k_sub * D + col0;
    const __half* const kb1 = ks + v_k_sub * D + col1;
    const __half* const ps_b = ps + in_quad * PLD;
    auto pv_step = [&](const __half* vp, int ks_sub) {
      const uint2 vv = *reinterpret_cast<const uint2*>(vp);
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(ps_b + (hm * 8) * PLD + ks_sub);
        mla_mma_m8n8k4_rr(o[hm], pa.x, pa.y, vv.x, vv.y);
      }
    };
    pv_step(kb0 + 0 * D, 0);
    pv_step(kb1 + 4 * D, 4);
    pv_step(kb1 + 8 * D, 8);
    pv_step(kb0 + 12 * D, 12);
    if (count > 16) {
      pv_step(kb0 + 16 * D, 16);
      pv_step(kb1 + 20 * D, 20);
      pv_step(kb1 + 24 * D, 24);
      pv_step(kb0 + 28 * D, 28);
    }
    __syncthreads();
    kb = next_kb;
  }

  // Fast 1-way swizzled coalesced Epilogue into L2-padded split_o
  if (tid < H2) {
    const float lv = run_l[tid];
    split_lse_fp32[s_slot * H4 + h_base + tid] =
        (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    alpha_sh[tid] = (lv > 0.0f) ? __frcp_rn(lv) : 0.0f;
  }
  __syncthreads();
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int r_odd = r_even + 2;
  const int d_warp = warp * 32;
  const int c_col32 = quad * 8 + (lane & 2);
#pragma unroll
  for (int hm = 0; hm < 4; ++hm) {
    const int h0 = hm * 8 + r_even, h2 = hm * 8 + r_odd;
    const float inv0 = alpha_sh[h0], inv2 = alpha_sh[h2];
    const int sw0 = (h0 & 7) << 3, sw2 = (h2 & 7) << 3;
    __half* s0 = ks + h0 * D;
    __half* s2 = ks + h2 * D;
    *reinterpret_cast<half2*>(s0 + ((d_warp + c_col32 + 0) ^ sw0)) =
        __floats2half2_rn(o[hm][0] * inv0, o[hm][1] * inv0);
    *reinterpret_cast<half2*>(s0 + ((d_warp + c_col32 + 4) ^ sw0)) =
        __floats2half2_rn(o[hm][4] * inv0, o[hm][5] * inv0);
    *reinterpret_cast<half2*>(s2 + ((d_warp + c_col32 + 0) ^ sw2)) =
        __floats2half2_rn(o[hm][2] * inv2, o[hm][3] * inv2);
    *reinterpret_cast<half2*>(s2 + ((d_warp + c_col32 + 4) ^ sw2)) =
        __floats2half2_rn(o[hm][6] * inv2, o[hm][7] * inv2);
  }
  __syncthreads();
  uint4* const dst_u4 = reinterpret_cast<uint4*>(
      split_o_fp16 + s_slot * kSplitSlotStrideH + h_base * D);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int idx = tid + u * NT;
    const int r = idx >> 6, c8 = (idx & 63) << 3;
    dst_u4[idx] =
        *reinterpret_cast<const uint4*>(ks + r * D + (c8 ^ ((r & 7) << 3)));
  }
}

// ============================================================================
// STAGE 3: 80-CTA Strided SplitK-Reduce (4x MLP) + Concurrent 3-Peer LL Combine
//   - 0 bytes stack frame, 0 bytes spill, <= 64 regs
// ============================================================================
template <int kMaxHeadsPerRound>
__global__ __launch_bounds__(256, 3) void mla576_splitk_reduce_ll_combine_kernel(
    const P2PDevTable* __restrict__ tbl, int self,
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_splits, int32_t max_position,
    int32_t group2_layout, int32_t out_group_stride_tokens,
    int32_t out_token_offset) {
  static_assert(kMaxHeadsPerRound >= 1 && kMaxHeadsPerRound <= 4);
  constexpr int H = 16, H4 = 64, D = 512;
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr size_t kHeadStrideU4 = kLlArBlockStrideU4;

  __shared__ float s_w[kMaxHeadsPerRound][4][16];
  __shared__ float s_inv_z[kMaxHeadsPerRound][4];
  __shared__ float s_own_lse[kMaxHeadsPerRound];
  __shared__ uint4 s_own[kMaxHeadsPerRound][64];
  __shared__ float s_peer_w[kMaxHeadsPerRound][4];
  __shared__ float s_peer_inv_z[kMaxHeadsPerRound];

  const int32_t q_id = static_cast<int32_t>(blockIdx.x);
  const int32_t n_ctas = static_cast<int32_t>(gridDim.x);
  const int32_t total_th = num_tokens * H;
  if (q_id >= total_th) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int g = tid >> 6;    // 0..3
  const int sub = tid & 63;  // 0..63
  const int d = sub * 8;
  const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;

  uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + q_id) & 1u;
  const size_t base_loc = static_cast<size_t>(q_id) * kHeadStrideU4;
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int32_t total_heads_cta = (total_th - q_id + n_ctas - 1) / n_ctas;
  for (int32_t kh_base = 0; kh_base < total_heads_cta;
       kh_base += kMaxHeadsPerRound) {
    uint4* const mine = tbl->ll_ar_buf[parity][self];

    // 0. 8-lane parallel warp-shfl S0_LSE + early LSE push
    if (sub < 32) {
      const int kh = sub >> 3;
      const int sl = sub & 7;
      const int32_t th = q_id + (kh_base + kh) * n_ctas;
      const bool active = (kh < kMaxHeadsPerRound && th < total_th);
      const int32_t tok = active ? (th >> 4) : 0;
      const int32_t hl = active ? (th & 15) : 0;
      const int h = (g << 4) | hl;
      const size_t base_s = static_cast<size_t>(tok) * num_splits;

      float lv0 = -1e30f, lv1 = -1e30f;
      if (active && sl < num_splits) {
        const float v = __ldg(split_lse_fp32 + (base_s + sl) * H4 + h);
        if (v > -1e20f) lv0 = v;
      }
      if (active && sl + 8 < num_splits) {
        const float v = __ldg(split_lse_fp32 + (base_s + sl + 8) * H4 + h);
        if (v > -1e20f) lv1 = v;
      }
      float gm = fmaxf(lv0, lv1);
#pragma unroll
      for (int sh = 4; sh > 0; sh >>= 1) {
        gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, sh));
      }
      const float w0 = (lv0 > -1e20f) ? __expf(lv0 - gm) : 0.0f;
      const float w1 = (lv1 > -1e20f) ? __expf(lv1 - gm) : 0.0f;
      if (active) {
        if (sl < num_splits) s_w[kh][g][sl] = w0;
        if (sl + 8 < num_splits) s_w[kh][g][sl + 8] = w1;
      }
      float z = w0 + w1;
#pragma unroll
      for (int sh = 4; sh > 0; sh >>= 1) {
        z += __shfl_xor_sync(0xFFFFFFFFu, z, sh);
      }
      if (active && sl == 0) {
        const float lse_val = (z > 0.0f) ? (gm + logf(z)) : -1e30f;
        s_inv_z[kh][g] = (z > 0.0f) ? __frcp_rn(z) : 0.0f;
        if (g != self) {
          uint4* const peer_dst =
              tbl->ll_ar_buf[parity][g] + static_cast<size_t>(self) * kChanU4 +
              base_loc + static_cast<size_t>(kh) * 65u;
          st_volatile_v4_u32(
              peer_dst + 64u,
              make_uint4(ll_ar_escape<false>(__float_as_uint(lse_val)), 0u, 0u,
                         0u));
        } else {
          s_own_lse[kh] = lse_val;
        }
      }
    }
    __syncthreads();

    // 1. Reduce split_o (4x-unrolled MLP) & push peer O immediately
#pragma unroll
    for (int kh = 0; kh < kMaxHeadsPerRound; ++kh) {
      const int32_t th = q_id + (kh_base + kh) * n_ctas;
      if (th >= total_th) continue;
      const int32_t tok = th >> 4;
      const int32_t hl = th & 15;
      const int h = (g << 4) | hl;
      const size_t base_s = static_cast<size_t>(tok) * num_splits;
      const __half* o_base =
          split_o_fp16 + base_s * kSplitSlotStrideH + h * D + d;

      uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
      const float inv = s_inv_z[kh][g];
      if (inv > 0.0f) {
        if (num_splits == 1) {
          out_v = __ldg(reinterpret_cast<const uint4*>(o_base));
        } else {
          float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
          float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
          for (int s = 0; s < num_splits; ++s) {
            const float w = s_w[kh][g][s];
            if (w == 0.0f) continue;
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                o_base + static_cast<size_t>(s) * kSplitSlotStrideH));
            const float2 f0 =
                __half22float2(*reinterpret_cast<const half2*>(&v.x));
            const float2 f1 =
                __half22float2(*reinterpret_cast<const half2*>(&v.y));
            const float2 f2 =
                __half22float2(*reinterpret_cast<const half2*>(&v.z));
            const float2 f3 =
                __half22float2(*reinterpret_cast<const half2*>(&v.w));
            a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
            a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
            a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
            a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
          }
          const half2 oh0 = __floats2half2_rn(a0 * inv, a1 * inv);
          const half2 oh1 = __floats2half2_rn(a2 * inv, a3 * inv);
          const half2 oh2 = __floats2half2_rn(a4 * inv, a5 * inv);
          const half2 oh3 = __floats2half2_rn(a6 * inv, a7 * inv);
          out_v = make_uint4(*reinterpret_cast<const uint32_t*>(&oh0),
                             *reinterpret_cast<const uint32_t*>(&oh1),
                             *reinterpret_cast<const uint32_t*>(&oh2),
                             *reinterpret_cast<const uint32_t*>(&oh3));
        }
      }
      if (g != self) {
        uint4* const peer_dst =
            tbl->ll_ar_buf[parity][g] + static_cast<size_t>(self) * kChanU4 +
            base_loc + static_cast<size_t>(kh) * 65u;
        st_volatile_v4_u32(peer_dst + sub, ll_ar_escape_u4<true>(out_v));
      } else {
        s_own[kh][sub] = out_v;
      }
    }

    // 2. Concurrent LSE poll + warp-shfl softmax weights (1 barrier total)
    if (g < kMaxHeadsPerRound && (q_id + (kh_base + g) * n_ctas) < total_th &&
        sub < 32) {
      const int kh = g;
      float my_lse = -1e30f;
      if (sub < 4) {
        if (sub == self) {
          my_lse = s_own_lse[kh];
        } else {
          const size_t lloc = static_cast<size_t>(sub) * kChanU4 + base_loc +
                              static_cast<size_t>(kh) * 65u + 64u;
          const uint4 lp = ll_ar_poll_peer<false>(tbl, mine + lloc);
          st_volatile_v4_u32(mine + lloc, kEmpty);
          my_lse = __uint_as_float(lp.x);
        }
      }
      const float l0 = __shfl_sync(0xFFFFFFFFu, my_lse, 0);
      const float l1 = __shfl_sync(0xFFFFFFFFu, my_lse, 1);
      const float l2 = __shfl_sync(0xFFFFFFFFu, my_lse, 2);
      const float l3 = __shfl_sync(0xFFFFFFFFu, my_lse, 3);
      if (sub == 0) {
        const int32_t hl = (q_id + (kh_base + kh) * n_ctas) & 15;
        const float sink =
            (attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + hl) : -1e30f;
        float g_max = sink;
        if (l0 > -1e20f) g_max = fmaxf(g_max, l0);
        if (l1 > -1e20f) g_max = fmaxf(g_max, l1);
        if (l2 > -1e20f) g_max = fmaxf(g_max, l2);
        if (l3 > -1e20f) g_max = fmaxf(g_max, l3);
        const float w0 = (l0 > -1e20f) ? __expf(l0 - g_max) : 0.0f;
        const float w1 = (l1 > -1e20f) ? __expf(l1 - g_max) : 0.0f;
        const float w2 = (l2 > -1e20f) ? __expf(l2 - g_max) : 0.0f;
        const float w3 = (l3 > -1e20f) ? __expf(l3 - g_max) : 0.0f;
        const float ws = (sink > -1e20f) ? __expf(sink - g_max) : 0.0f;
        const float z = ws + w0 + w1 + w2 + w3;
        s_peer_w[kh][0] = w0; s_peer_w[kh][1] = w1;
        s_peer_w[kh][2] = w2; s_peer_w[kh][3] = w3;
        s_peer_inv_z[kh] = (z > 0.0f) ? __frcp_rn(z) : 0.0f;
      }
    }
    __syncthreads();

    // 3. Concurrent 3-peer LDG.128.STRONG.SYS burst O poll + FP32 combine
    if (g < kMaxHeadsPerRound && (q_id + (kh_base + g) * n_ctas) < total_th) {
      const int kh = g;
      const int32_t th = q_id + (kh_base + kh) * n_ctas;
      uint4* const mine_h = mine + base_loc + static_cast<size_t>(kh) * 65u + sub;
      uint4* const ptr1 = mine_h + static_cast<size_t>(p1) * kChanU4;
      uint4* const ptr2 = mine_h + static_cast<size_t>(p2) * kChanU4;
      uint4* const ptr3 = mine_h + static_cast<size_t>(p3) * kChanU4;

      // Issue all 3 peer loads before s_own accumulation to overlap NVLink latency.
      uint4 pv1 = ld_global_cv_v4_u32(ptr1);
      uint4 pv2 = ld_global_cv_v4_u32(ptr2);
      uint4 pv3 = ld_global_cv_v4_u32(ptr3);

      float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
      float c4 = 0.f, c5 = 0.f, c6 = 0.f, c7 = 0.f;
      auto acc_shard = [&](uint4 v, float w) {
        if (w == 0.0f) return;
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        c0 = fmaf(w, f0.x, c0); c1 = fmaf(w, f0.y, c1);
        c2 = fmaf(w, f1.x, c2); c3 = fmaf(w, f1.y, c3);
        c4 = fmaf(w, f2.x, c4); c5 = fmaf(w, f2.y, c5);
        c6 = fmaf(w, f3.x, c6); c7 = fmaf(w, f3.y, c7);
      };

      acc_shard(s_own[kh][sub], s_peer_w[kh][self]);
      uint32_t misses = 0u;
      while (!ll_ar_ready_u4<true>(pv1)) {
        spin_miss(tbl, misses);
        pv1 = ld_global_cv_v4_u32(ptr1);
      }
      st_volatile_v4_u32(ptr1, kEmpty);
      acc_shard(pv1, s_peer_w[kh][p1]);
      while (!ll_ar_ready_u4<true>(pv2)) {
        spin_miss(tbl, misses);
        pv2 = ld_global_cv_v4_u32(ptr2);
      }
      st_volatile_v4_u32(ptr2, kEmpty);
      acc_shard(pv2, s_peer_w[kh][p2]);
      while (!ll_ar_ready_u4<true>(pv3)) {
        spin_miss(tbl, misses);
        pv3 = ld_global_cv_v4_u32(ptr3);
      }
      st_volatile_v4_u32(ptr3, kEmpty);
      acc_shard(pv3, s_peer_w[kh][p3]);

      const float pinv = s_peer_inv_z[kh];
      c0 *= pinv; c1 *= pinv; c2 *= pinv; c3 *= pinv;
      c4 *= pinv; c5 *= pinv; c6 *= pinv; c7 *= pinv;

      const int32_t tok = th >> 4;
      const int32_t hl = th & 15;
      if (__builtin_expect(cos_sin_cache != nullptr && positions != nullptr &&
                               d >= D - 64,
                           0)) {
        int32_t rp = __ldg(positions + tok);
        if (rp < 0) rp = 0;
        if (rp >= max_position) rp = max_position - 1;
        const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
        const int p0 = (d - (D - 64)) >> 1;
        auto rot_pair = [&](float& x, float& y, int pi) {
          x = __half2float(__float2half_rn(x));
          y = __half2float(__float2half_rn(y));
          const float cv = __ldg(cs + pi), sv = -__ldg(cs + 32 + pi);
          const float rx = x * cv - y * sv, ry = x * sv + y * cv;
          x = rx; y = ry;
        };
        rot_pair(c0, c1, p0 + 0);
        rot_pair(c2, c3, p0 + 1);
        rot_pair(c4, c5, p0 + 2);
        rot_pair(c6, c7, p0 + 3);
      }

      const half2 r0 = __floats2half2_rn(c0, c1);
      const half2 r1 = __floats2half2_rn(c2, c3);
      const half2 r2 = __floats2half2_rn(c4, c5);
      const half2 r3 = __floats2half2_rn(c6, c7);
      const size_t out_off =
          (group2_layout != 0)
              ? ((static_cast<size_t>(hl >> 3) * out_group_stride_tokens +
                  (out_token_offset + tok)) *
                     8 +
                 (hl & 7)) *
                        D +
                    d
              : (static_cast<size_t>(out_token_offset + tok) * H + hl) * D + d;
      *reinterpret_cast<uint4*>(out_fp16 + out_off) =
          make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                     *reinterpret_cast<const uint32_t*>(&r1),
                     *reinterpret_cast<const uint32_t*>(&r2),
                     *reinterpret_cast<const uint32_t*>(&r3));
    }

    parity ^= 1u;
    if (kh_base + kMaxHeadsPerRound < total_heads_cta) __syncthreads();
  }

  if (tid == 0) tbl->ll_ar_counter[q_id] = parity;
}

// Legacy P2P-write SplitK reduce (for callers using separate _p2p + combine_invrope)
__global__ __launch_bounds__(256, 4) void m576_splitk_reduce_p2p_v5_kernel(
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32, MlaP2pPeers4 peers,
    int64_t peer_stride_bytes, int32_t num_tokens, int32_t dcp_rank,
    int32_t num_splits) {
  constexpr int H = 16, H4 = 64, D = 512;
  __shared__ float s_w[4][16];
  __shared__ float s_inv_z[4];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t hl = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || hl >= H) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int peer = tid >> 6;
  const int sub = tid & 63;
  const int h = (peer << 4) | hl;
  const size_t base_s = static_cast<size_t>(tok) * num_splits;

  if (sub == 0) {
    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = __ldg(split_lse_fp32 + (base_s + s) * H4 + h);
      if (lv > -1e20f) g_max = fmaxf(g_max, lv);
    }
    float z = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = __ldg(split_lse_fp32 + (base_s + s) * H4 + h);
      const float w = (lv > -1e20f) ? __expf(lv - g_max) : 0.0f;
      s_w[peer][s] = w;
      z += w;
    }
    s_inv_z[peer] = (z > 0.0f) ? __frcp_rn(z) : 0.0f;
    float* peer_lse = (peer == 0) ? peers.lse[0] : (peer == 1) ? peers.lse[1] : (peer == 2) ? peers.lse[2] : peers.lse[3];
    float* dst_lse = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(peer_lse) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes);
    dst_lse[static_cast<size_t>(tok) * H + hl] =
        (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
  }
  __syncthreads();

  const int d = sub * 8;
  const __half* o_base = split_o_fp16 + base_s * kSplitSlotStrideH + h * D + d;
  const float inv = s_inv_z[peer];
  uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
  if (inv > 0.0f) {
    if (num_splits == 1) {
      out_v = __ldg(reinterpret_cast<const uint4*>(o_base));
    } else {
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
      for (int s = 0; s < num_splits; ++s) {
        const float w = s_w[peer][s];
        if (w == 0.0f) continue;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
            o_base + static_cast<size_t>(s) * kSplitSlotStrideH));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
        a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
        a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
        a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
      }
      const half2 r0 = __floats2half2_rn(a0 * inv, a1 * inv);
      const half2 r1 = __floats2half2_rn(a2 * inv, a3 * inv);
      const half2 r2 = __floats2half2_rn(a4 * inv, a5 * inv);
      const half2 r3 = __floats2half2_rn(a6 * inv, a7 * inv);
      out_v = make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                         *reinterpret_cast<const uint32_t*>(&r1),
                         *reinterpret_cast<const uint32_t*>(&r2),
                         *reinterpret_cast<const uint32_t*>(&r3));
    }
  }
  void* peer_out = (peer == 0) ? peers.out[0] : (peer == 1) ? peers.out[1] : (peer == 2) ? peers.out[2] : peers.out[3];
  __half* dst_o = reinterpret_cast<__half*>(
      static_cast<uint8_t*>(peer_out) +
      static_cast<int64_t>(dcp_rank) * peer_stride_bytes);
  *reinterpret_cast<uint4*>(dst_o + (static_cast<size_t>(tok) * H + hl) * D +
                            d) = out_v;
}

std::atomic<uint32_t> g_m576_smem_mask{0u};

inline OnecatStatus ensure_archy_smem(int dev_id) {
  if (dev_id < 0 || dev_id >= 32) return ONECAT_ERR_INVALID_ARG;
  const uint32_t bit = 1u << dev_id;
  if ((g_m576_smem_mask.load(std::memory_order_acquire) & bit) != 0u) {
    return ONECAT_OK;
  }
  auto cfg = [](auto fn, const char* tag) -> OnecatStatus {
    OnecatStatus st = onecat::detail::check_cuda(
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kSmemArchY),
        tag);
    if (st != ONECAT_OK) return st;
    return onecat::detail::check_cuda(
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared),
        tag);
  };
  OnecatStatus st = cfg(mla576_archy_hmma_kernel<false, false>,
                        "mla576_archy_hmma_kernel<0,0>(smem)");
  if (st != ONECAT_OK) return st;
  st = cfg(mla576_archy_hmma_kernel<true, false>,
           "mla576_archy_hmma_kernel<1,0>(smem)");
  if (st != ONECAT_OK) return st;
  st = cfg(mla576_archy_hmma_kernel<true, true>,
           "mla576_archy_hmma_kernel<1,1>(smem)");
  if (st != ONECAT_OK) return st;
  g_m576_smem_mask.fetch_or(bit, std::memory_order_release);
  return ONECAT_OK;
}

inline int32_t choose_num_splits(int32_t num_tokens, size_t rem_ws_bytes) {
  if (rem_ws_bytes == 0 || num_tokens <= 0) return 1;
  int32_t desired = std::max(1, std::min(16, 80 / (2 * num_tokens)));
  while (desired > 1) {
    const size_t total_slots = static_cast<size_t>(num_tokens) * desired;
    const size_t lse_bytes =
        ((total_slots * 64u * sizeof(float) + 255u) & ~size_t(255u));
    const size_t o_bytes = total_slots * kSplitSlotStrideH * sizeof(__half);
    if (lse_bytes + o_bytes <= rem_ws_bytes) break;
    --desired;
  }
  return desired;
}

inline OnecatStatus launch_m576_s1_s2(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpLatent576AttnDesc* desc, OnecatStream stream,
    int32_t& out_num_splits, float*& out_split_lse, __half*& out_split_o) {
  const int32_t M = desc->num_tokens;
  const int32_t has_sparse = (desc->topk > 0 && desc->topk_indices != nullptr) ? 1 : 0;
  const int32_t has_win = (desc->window_size > 0 && desc->win_ring_fp16 != nullptr) ? 1 : 0;
  if ((has_sparse && (desc->block_size <= 0 || desc->block_table == nullptr ||
                      desc->c_kv_cache_i8 == nullptr ||
                      desc->c_kv_scales_fp32 == nullptr ||
                      desc->k_rope_cache_fp16 == nullptr)) ||
      (has_win && (desc->win_ring_len <= 0 ||
                   (desc->kv_cur_fp16 != nullptr &&
                    desc->query_start_loc == nullptr)))) {
    onecat::detail::set_last_error("mla_dcp_latent576_p2p: invalid KV/window args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n_u4 = M * 16 * 576 / 8;
  const size_t q_ag_bytes =
      ((static_cast<size_t>(4) * M * 16u * 576u * sizeof(__half) + 255u) & ~size_t(255u));
  const size_t pre_bytes =
      ((static_cast<size_t>(M) * sizeof(Mla576PreCompact) + 255u) & ~size_t(255u));
  if (desc->workspace == nullptr || q_ag_bytes + pre_bytes >= desc->workspace_bytes) {
    onecat::detail::set_last_error("mla_dcp_latent576_p2p: workspace too small");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatStatus st = ensure_archy_smem(onecat::detail::unwrap_device(sess));
  if (st != ONECAT_OK) return st;

  const size_t rem_ws = desc->workspace_bytes - q_ag_bytes - pre_bytes;
  const int32_t num_splits = choose_num_splits(M, rem_ws);
  const size_t total_slots = static_cast<size_t>(M) * num_splits;
  const size_t lse_bytes = ((total_slots * 64u * sizeof(float) + 255u) & ~size_t(255u));
  const size_t o_bytes = total_slots * kSplitSlotStrideH * sizeof(__half);
  if (lse_bytes + o_bytes > rem_ws) {
    onecat::detail::set_last_error("mla_dcp_latent576_p2p: workspace too small for split_o");
    return ONECAT_ERR_INVALID_ARG;
  }

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* q_ag = reinterpret_cast<__half*>(ws);
  auto* pre_buf = reinterpret_cast<Mla576PreCompact*>(ws + q_ag_bytes);
  auto* split_lse = reinterpret_cast<float*>(ws + q_ag_bytes + pre_bytes);
  auto* split_o = reinterpret_cast<__half*>(ws + q_ag_bytes + pre_bytes + lse_bytes);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const P2PDevTable* tbl = comm->p2p_group->dev_tables[desc->dcp_rank];

  const int32_t max_gq = std::max(1, 80 - M);
  const int32_t g_q = std::min(max_gq, (n_u4 + 63) / 64);
  const int32_t q_chunk = (n_u4 + g_q - 1) / g_q;
  const bool can_ll_q =
      (tbl != nullptr) &&
      (static_cast<size_t>(n_u4) * 16u <= kLlArMaxBytes) &&
      (q_chunk <= static_cast<int32_t>(kLlArBlockStrideU4)) && (g_q + M <= 80);

  if (can_ll_q) {
    mla576_q_ag_precompact_kernel<<<g_q + M, 256, 0, cu_stream>>>(
        tbl, desc->dcp_rank, static_cast<const uint4*>(desc->q_fp16),
        reinterpret_cast<uint4*>(q_ag), n_u4, g_q,
        static_cast<const __half*>(desc->kv_cur_fp16), desc->block_table,
        desc->token_to_seq, desc->query_start_loc, desc->state_slots,
        desc->positions, desc->topk_indices, pre_buf, M, desc->token_offset,
        desc->max_blocks_per_seq, desc->block_size, desc->window_size,
        desc->topk, desc->virtual_dummy_block, desc->phys_dummy_block,
        has_sparse, has_win);
  } else {
    st = p2p_all_gather(comm, desc->q_fp16, q_ag,
                        static_cast<size_t>(M) * 16u * 576u, ONECAT_DTYPE_FP16, stream);
    if (st != ONECAT_OK) return st;
    mla576_q_ag_precompact_kernel<<<M, 256, 0, cu_stream>>>(
        tbl, desc->dcp_rank, nullptr, nullptr, 0, 0,
        static_cast<const __half*>(desc->kv_cur_fp16), desc->block_table,
        desc->token_to_seq, desc->query_start_loc, desc->state_slots,
        desc->positions, desc->topk_indices, pre_buf, M, desc->token_offset,
        desc->max_blocks_per_seq, desc->block_size, desc->window_size,
        desc->topk, desc->virtual_dummy_block, desc->phys_dummy_block,
        has_sparse, has_win);
  }
  st = onecat::detail::check_cuda(cudaGetLastError(), "mla576_stage1");
  if (st != ONECAT_OK) return st;

  const dim3 grid2(static_cast<unsigned int>(M), 2u, static_cast<unsigned int>(num_splits));
  if (has_win) {
    if (desc->kv_cur_fp16 != nullptr) {
      mla576_archy_hmma_kernel<true, true><<<grid2, 512, kSmemArchY, cu_stream>>>(
          q_ag, static_cast<const __half*>(desc->win_ring_fp16),
          static_cast<const __half*>(desc->kv_cur_fp16),
          static_cast<const int8_t*>(desc->c_kv_cache_i8), desc->c_kv_scales_fp32,
          static_cast<const __half*>(desc->k_rope_cache_fp16), pre_buf, split_o,
          split_lse, M, desc->win_ring_len, desc->dcp_rank, desc->softmax_scale, num_splits);
    } else {
      mla576_archy_hmma_kernel<true, false><<<grid2, 512, kSmemArchY, cu_stream>>>(
          q_ag, static_cast<const __half*>(desc->win_ring_fp16), nullptr,
          static_cast<const int8_t*>(desc->c_kv_cache_i8), desc->c_kv_scales_fp32,
          static_cast<const __half*>(desc->k_rope_cache_fp16), pre_buf, split_o,
          split_lse, M, desc->win_ring_len, desc->dcp_rank, desc->softmax_scale, num_splits);
    }
  } else {
    mla576_archy_hmma_kernel<false, false><<<grid2, 512, kSmemArchY, cu_stream>>>(
        q_ag, nullptr, nullptr,
        static_cast<const int8_t*>(desc->c_kv_cache_i8), desc->c_kv_scales_fp32,
        static_cast<const __half*>(desc->k_rope_cache_fp16), pre_buf, split_o,
        split_lse, M, desc->win_ring_len, desc->dcp_rank, desc->softmax_scale, num_splits);
  }
  st = onecat::detail::check_cuda(cudaGetLastError(), "mla576_stage2");
  if (st != ONECAT_OK) return st;

  out_num_splits = num_splits;
  out_split_lse = split_lse;
  out_split_o = split_o;
  return ONECAT_OK;
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_mla_dcp_latent576_ll_fused(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpLatent576AttnDesc* desc,
    const OnecatMlaDcpCombineDesc* combine_desc, OnecatStream stream) {
  if (desc == nullptr || combine_desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_latent576_ll_fused: null arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_dcp_latent576_ll_fused(dev)");
  }
  if (desc->num_tokens == 0) {
    return ensure_archy_smem(target_dev);
  }
  if (desc->num_tokens < 0 || sess == nullptr || comm == nullptr ||
      desc->q_fp16 == nullptr || desc->token_to_seq == nullptr ||
      desc->positions == nullptr || combine_desc->out_fp16 == nullptr ||
      (combine_desc->cos_sin_cache != nullptr &&
       (combine_desc->positions == nullptr || combine_desc->max_position <= 0))) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_latent576_ll_fused: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens > 20 || desc->dcp_size != 4 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= 4 || desc->dcp_rank != comm->rank ||
      desc->local_q_heads != 16 || combine_desc->num_q_heads != 16 ||
      combine_desc->head_dim != 512 || combine_desc->num_shards != 4 ||
      combine_desc->num_tokens != desc->num_tokens ||
      comm->p2p_group == nullptr || !comm->has_nvlink_p2p ||
      comm->p2p_group->world_size != 4 ||
      comm->p2p_group->dev_tables[desc->dcp_rank] == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_latent576_ll_fused: requires DCP4 LL P2P, M<=20, H=16, D=512");
    return ONECAT_ERR_UNSUPPORTED;
  }

  int32_t num_splits = 1;
  float* split_lse = nullptr;
  __half* split_o = nullptr;
  OnecatStatus st = launch_m576_s1_s2(sess, comm, desc, stream, num_splits, split_lse, split_o);
  if (st != ONECAT_OK) return st;

  const int32_t M = desc->num_tokens;
  const int32_t total_th = M * 16;
  const int32_t n_ctas = std::min(80, total_th);
  const int32_t max_h_cta = (total_th + n_ctas - 1) / n_ctas;
  const int32_t grp_stride =
      (combine_desc->out_group_stride_tokens > 0) ? combine_desc->out_group_stride_tokens : M;
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const P2PDevTable* tbl = comm->p2p_group->dev_tables[desc->dcp_rank];
  auto* out_fp16 = static_cast<__half*>(combine_desc->out_fp16);

  #define LAUNCH_S3(K) mla576_splitk_reduce_ll_combine_kernel<K><<<n_ctas, 256, 0, cu_stream>>>(tbl, desc->dcp_rank, split_o, split_lse, combine_desc->attn_sink_fp32, combine_desc->cos_sin_cache, combine_desc->positions, out_fp16, M, num_splits, combine_desc->max_position, combine_desc->group2_layout, grp_stride, combine_desc->out_token_offset)
  if (max_h_cta == 1) { LAUNCH_S3(1); }
  else if (max_h_cta == 2) { LAUNCH_S3(2); }
  else if (max_h_cta == 3) { LAUNCH_S3(3); }
  else { LAUNCH_S3(4); }
  #undef LAUNCH_S3
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_dcp_latent576_ll_fused(stage3)");
}

OnecatStatus onecat_attn_mla_dcp_latent576_p2p(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpLatent576AttnDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_latent576_p2p: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_dcp_latent576_p2p(dev)");
  }
  if (desc->num_tokens == 0) {
    OnecatStatus sm_st = ensure_archy_smem(target_dev);
    if (sm_st != ONECAT_OK) return sm_st;
    sm_st = onecat::mla576_prefill::ensure_m576_prefill_h64_p2p_smem(target_dev);
    if (sm_st != ONECAT_OK) return sm_st;
    if (comm != nullptr && desc->q_fp16 != nullptr &&
        desc->out_local_fp16 != nullptr) {
      const void* q_arr[kMaxP2PRanks] = {};
      void* o_arr[kMaxP2PRanks] = {};
      void* l_arr[kMaxP2PRanks] = {};
      if (!onecat::comm::p2p_exchange_3ptrs_cached(
              comm, desc->q_fp16, desc->out_local_fp16, nullptr,
              /*allow_barrier=*/true, q_arr, o_arr, l_arr)) {
        onecat::detail::set_last_error(
            "onecat_attn_mla_dcp_latent576_p2p: pre-register requires 4-GPU NVLink P2P");
        return ONECAT_ERR_UNSUPPORTED;
      }
    }
    return ONECAT_OK;
  }
  if (desc->num_tokens < 0 || sess == nullptr || comm == nullptr ||
      desc->q_fp16 == nullptr || desc->token_to_seq == nullptr ||
      desc->positions == nullptr || desc->out_local_fp16 == nullptr ||
      desc->lse_local_fp32 == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_latent576_p2p: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->dcp_size != 4 || desc->dcp_rank < 0 || desc->dcp_rank >= 4 ||
      desc->dcp_rank != comm->rank || desc->local_q_heads != 16 ||
      comm->p2p_group == nullptr || !comm->has_nvlink_p2p ||
      comm->p2p_group->world_size != 4) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_latent576_p2p: requires 4-GPU NVLink P2P, H=16");
    return ONECAT_ERR_UNSUPPORTED;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool is_capturing =
      (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
       cap_status != cudaStreamCaptureStatusNone);
  const void* q_arr[kMaxP2PRanks] = {};
  void* o_arr[kMaxP2PRanks] = {};
  void* l_arr[kMaxP2PRanks] = {};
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
            ? "onecat_attn_mla_dcp_latent576_p2p: peer pointers not pre-registered"
            : "onecat_attn_mla_dcp_latent576_p2p: requires 4-GPU NVLink P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  MlaP2pPeers4 peers{};
  for (int r = 0; r < 4; ++r) {
    peers.q[r] = static_cast<const __half*>(q_arr[r]);
    peers.out[r] = o_arr[r];
    peers.lse[r] = static_cast<float*>(l_arr[r]);
  }
  if (desc->num_tokens >= 40 && desc->topk <= 2048) {
    const bool has_sp = (desc->topk > 0 && desc->topk_indices != nullptr);
    const bool has_win =
        (desc->window_size > 0 && desc->win_ring_fp16 != nullptr);
    if ((has_sp && (desc->block_size <= 0 || desc->block_table == nullptr ||
                    desc->c_kv_cache_i8 == nullptr ||
                    desc->c_kv_scales_fp32 == nullptr ||
                    desc->k_rope_cache_fp16 == nullptr ||
                    desc->max_blocks_per_seq <= 0)) ||
        (has_win && (desc->win_ring_len <= 0 || desc->state_slots == nullptr ||
                     (desc->kv_cur_fp16 != nullptr &&
                      desc->query_start_loc == nullptr)))) {
      onecat::detail::set_last_error(
          "onecat_attn_mla_dcp_latent576_p2p: invalid KV/window args");
      return ONECAT_ERR_INVALID_ARG;
    }
    OnecatStatus st = p2p_barrier(comm, stream);
    if (st != ONECAT_OK) return st;
    st = onecat::mla576_prefill::launch_mla_dcp_latent576_prefill_h64_p2p(
        desc, peers, target_dev, cu_stream);
    if (st != ONECAT_OK) return st;
    return p2p_barrier(comm, stream);
  }
  int32_t num_splits = 1;
  float* split_lse = nullptr;
  __half* split_o = nullptr;
  OnecatStatus st = launch_m576_s1_s2(sess, comm, desc, stream, num_splits, split_lse, split_o);
  if (st != ONECAT_OK) return st;

  m576_splitk_reduce_p2p_v5_kernel<<<dim3(static_cast<unsigned int>(desc->num_tokens), 16u),
                                     256, 0, cu_stream>>>(
      split_o, split_lse, peers, desc->peer_stride_bytes, desc->num_tokens,
      desc->dcp_rank, num_splits);
  st = onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_latent576_p2p(stage3)");
  if (st != ONECAT_OK) return st;
  return p2p_barrier(comm, stream);
}

}  // extern "C"

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 Attention: Volta SM70 HMMA884 576-Dim Absorbed MLA
// (512 INT8 Per-64-Group c_kv + 64 FP16 k_rope) Two-Bank Sparse + SWA-128
// DCP-Sharded Attention with Split-K (<= 48 KiB SMEM -> 2 CTAs/SM, lmem == 0B).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B on SM70.

#include "mla_dcp_int8_common.cuh"
#include "mla_dcp_latent576_prefill.cuh"

#include <atomic>
#include <climits>

namespace {

using namespace onecat::mla_detail;

constexpr int kM576DynSmem = static_cast<int>(
    sizeof(half) * (32 * 520) +      // ks[32][520]     = 33,280 B (bank-conflict free!)
    sizeof(half) * (32 * 64) +       // kr[32][64] / ps =  4,096 B
    sizeof(float) * (8 * 16 * 16) +  // sc8[8][16][16]  =  8,192 B
    sizeof(float) * (16 * 16) +      // sc_h0[16][16]   =  1,024 B
    sizeof(half) * (16 * 64));       // s_qr[16][64]    =  2,048 B -> 48,640 B (+512B static = 48 KiB!)

__device__ __forceinline__ void m576_load_window_tile(
    int tid, int32_t kb, int32_t count, int32_t win_start, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t q_start, int32_t first_pos,
    int32_t win_ring_len, const __half* kv_cur_fp16, const __half* slot_ring,
    __half* ks, __half* kr) {
  constexpr int KLD = 520, RLD = 64, NT = 256;
  auto win_pos_at = [&](int32_t idx) -> int32_t {
    const int32_t ki =
        (dcp_mask == 0)
            ? idx
            : ((((idx >> 4) << dcp_shift) + dcp_rank) * 16 + (idx & 15));
    return win_start + ki;
  };
  for (int half_k = 0; half_k < 2; ++half_k) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * NT;
      const int j = half_k * 16 + (i >> 6);
      const int c = (i & 63) * 8;
      if (j < count) {
        const int32_t wp = win_pos_at(kb + j);
        const __half* src =
            (kv_cur_fp16 != nullptr && wp >= first_pos)
                ? (kv_cur_fp16 +
                   static_cast<int64_t>(q_start + (wp - first_pos)) * 576 + c)
                : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * 576 +
                   c);
        v[u] = __ldg(reinterpret_cast<const uint4*>(src));
      } else {
        v[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * NT;
      const int j = half_k * 16 + (i >> 6);
      const int c = (i & 63) * 8;
      *reinterpret_cast<uint4*>(ks + j * KLD + c) = v[u];
    }
  }
  const int rj = tid >> 3;
  const int rc = (tid & 7) * 8;
  uint4 rv = make_uint4(0u, 0u, 0u, 0u);
  if (rj < count) {
    const int32_t wp = win_pos_at(kb + rj);
    const __half* src =
        (kv_cur_fp16 != nullptr && wp >= first_pos)
            ? (kv_cur_fp16 +
               static_cast<int64_t>(q_start + (wp - first_pos)) * 576 + 512 +
               rc)
            : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * 576 + 512 +
               rc);
    rv = __ldg(reinterpret_cast<const uint4*>(src));
  }
  *reinterpret_cast<uint4*>(kr + rj * RLD + rc) = rv;
}

__device__ __forceinline__ void m576_load_paged_tile(
    int tid, int32_t kb, int32_t count, const int8_t* c_kv_cache_i8,
    const float* c_kv_scales_fp32, const __half* k_rope_cache_fp16,
    const int32_t* s_comp_rows, __half* ks, __half* kr) {
  constexpr int D = 512, KLD = 520, RLD = 64, NT = 256;
  // Issue 4 back-to-back HBM2 loads per half-tile (4x MLP, zero stack spill!).
  for (int half_k = 0; half_k < 2; ++half_k) {
    uint2 raw[4];
    float sc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * NT;
      const int j = half_k * 16 + (i >> 6);
      const int c = (i & 63) * 8;
      if (j < count) {
        const int32_t row = s_comp_rows[kb + j];
        raw[u] = __ldg(reinterpret_cast<const uint2*>(
            c_kv_cache_i8 + static_cast<int64_t>(row) * D + c));
        sc[u] =
            __ldg(c_kv_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
      } else {
        raw[u] = make_uint2(0u, 0u);
        sc[u] = 0.0f;
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * NT;
      const int j = half_k * 16 + (i >> 6);
      const int c = (i & 63) * 8;
      *reinterpret_cast<uint4*>(ks + j * KLD + c) =
          dequant_i8x8_to_h2x4(raw[u], sc[u]);
    }
  }
  const int rj = tid >> 3;
  const int rc = (tid & 7) * 8;
  uint4 rv = make_uint4(0u, 0u, 0u, 0u);
  if (rj < count) {
    const int32_t row = s_comp_rows[kb + rj];
    rv = __ldg(reinterpret_cast<const uint4*>(
        k_rope_cache_fp16 + static_cast<int64_t>(row) * 64 + rc));
  }
  *reinterpret_cast<uint4*>(kr + rj * RLD + rc) = rv;
}

template <bool UseSplitK, int LocalH = 16>
__global__ __launch_bounds__(256, 2) void mla_dcp_latent576_hmma_kernel(
    const __half* __restrict__ q_fp16, const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_cur_fp16,
    const int8_t* __restrict__ c_kv_cache_i8,
    const float* __restrict__ c_kv_scales_fp32,
    const __half* __restrict__ k_rope_cache_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, __half* __restrict__ split_o_fp16,
    float* __restrict__ split_lse_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t window_size, int32_t win_ring_len, int32_t topk,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, float softmax_scale,
    int32_t num_splits) {
  static_assert(LocalH == 16 || LocalH == 8);
  using namespace nvcuda;
  constexpr int H = 16, OUT_H = LocalH, D = 512, KLD = 520, RLD = 64;
  constexpr int KC = 32, SLD = 16, PLD = KC + 8, NT = 256, TKW = 8;

  extern __shared__ __align__(128) unsigned char dsm[];
  half* ks = reinterpret_cast<half*>(dsm);                 // 33,280 B
  half* kr = ks + KC * KLD;                                //  4,096 B (aliases ps!)
  float* sc8 = reinterpret_cast<float*>(kr + KC * RLD);    //  8,192 B
  float* sc_h0 = sc8 + 8 * H * SLD;                        //  1,024 B
  half* s_qr = reinterpret_cast<half*>(sc_h0 + H * SLD);   //  2,048 B (Q_rope[16][64])
  half* ps = kr;                                           //  1,280 B inside kr

  // Compact sparse row buffer (64 ints = 256B; static SMEM <= 512B -> total 48.0 KiB!).
  __shared__ int32_t s_idx_buf[64];                        //    256 B
  __shared__ int32_t s_chunk_n;
  __shared__ int32_t s_cursor;
  __shared__ int32_t s_tk_end;
  __shared__ int32_t s_win_start;
  __shared__ int32_t s_win_end;
  __shared__ int32_t s_phase;
  __shared__ int32_t s_seq;
  __shared__ int32_t s_pos;
  __shared__ int32_t s_slot;
  __shared__ int32_t s_q_start;
  __shared__ int32_t s_first_pos;
  __shared__ float run_m[H];
  __shared__ float run_l[H];
  __shared__ float alpha_sh[H];
  __shared__ unsigned any_rescale;

  if (static_cast<int32_t>(blockIdx.x) >= num_tokens ||
      static_cast<int32_t>(blockIdx.y) >= dcp_size) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Thread 0 resolves CTA-uniform metadata & closed-form SWA window slice.
  if (tid == 0) {
    const int32_t tok0 = static_cast<int32_t>(blockIdx.x);
    const int32_t split0 = UseSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
    const int32_t seq0 = __ldg(token_to_seq + tok0);
    const int32_t pos0 = __ldg(positions + token_offset + tok0);
    const int32_t slot0 =
        (seq0 >= 0 && state_slots != nullptr) ? __ldg(state_slots + seq0) : -1;
    const int32_t qs0 = (seq0 >= 0) ? __ldg(query_start_loc + seq0) : 0;
    const int32_t fp0 = (seq0 >= 0 && kv_cur_fp16 != nullptr)
                            ? __ldg(positions + qs0)
                            : INT_MAX;
    int32_t wn = 0;
    int32_t wstart = 0;
    if (window_size > 0 && seq0 >= 0 && pos0 >= 0 && slot0 >= 0 &&
        win_ring_fp16 != nullptr) {
      wstart = (pos0 >= window_size) ? (pos0 - window_size + 1) : 0;
      const int32_t wcap = min(pos0 - wstart + 1, 128);
      if (dcp_mask == 0) {
        wn = wcap;
      } else {
        const int32_t full_cycles = wcap >> (4 + dcp_shift);
        const int32_t rem = wcap - (full_cycles << (4 + dcp_shift));
        const int32_t r_off = dcp_rank << 4;
        const int32_t tail = max(0, min(16, rem - r_off));
        wn = (full_cycles << 4) + tail;
      }
    }
    s_seq = seq0;
    s_pos = pos0;
    s_slot = slot0;
    s_q_start = qs0;
    s_first_pos = fp0;
    s_win_start = wstart;
    const int32_t wbeg = UseSplitK ? ((wn * split0) / num_splits) : 0;
    const int32_t wend = UseSplitK ? ((wn * (split0 + 1)) / num_splits) : wn;
    s_cursor = wbeg;
    s_win_end = wend;
    s_phase = (wbeg < wend) ? 0 : 1;
    const int32_t kv_lim = (seq0 >= 0 && pos0 >= 0) ? (pos0 + 1) : 0;
    const bool has_sp =
        (topk > 0 && kv_lim > 0 && c_kv_cache_i8 != nullptr &&
         c_kv_scales_fp32 != nullptr && k_rope_cache_fp16 != nullptr &&
         topk_indices != nullptr && block_table != nullptr);
    s_tk_end = has_sp
                   ? (UseSplitK ? ((topk * (split0 + 1)) / num_splits) : topk)
                   : 0;
    if (s_phase == 1) {
      s_cursor = has_sp ? (UseSplitK ? ((topk * split0) / num_splits) : 0) : 0;
    }
  }

  // 2. Stage Q[OUT_H, 576] -> Q_nope in ks[16][512], Q_rope in s_qr[16][64].
  const half* qt =
      q_fp16 + (static_cast<size_t>(blockIdx.y) * num_tokens + blockIdx.x) *
                   OUT_H * 576;
  for (int i = tid; i < H * (D / 8); i += NT) {
    const int h = i / (D / 8);
    const int c = (i % (D / 8)) * 8;
    *reinterpret_cast<uint4*>(ks + h * KLD + c) =
        (h < OUT_H) ? __ldg(reinterpret_cast<const uint4*>(qt + h * 576 + c))
                    : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < H * 8) {  // 16 heads * 8 uint4s = 128 threads
    const int h = tid >> 3;
    const int c = (tid & 7) * 8;
    *reinterpret_cast<uint4*>(s_qr + h * RLD + c) =
        (h < OUT_H)
            ? __ldg(reinterpret_cast<const uint4*>(qt + h * 576 + 512 + c))
            : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < H) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }
  if (tid < 256) sc_h0[tid] = static_cast<float>(tid >> 4);
  __syncthreads();

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wmma::load_matrix_sync(qa[j], ks + warp * 64 + j * 16, KLD);
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> rid_frag;
  wmma::load_matrix_sync(rid_frag, sc_h0, 16, wmma::mem_row_major);
  uint32_t frag_row_packed = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    frag_row_packed |=
        (static_cast<uint32_t>(static_cast<int>(rid_frag.x[i])) & 15u)
        << (i * 4);
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4];
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) wmma::fill_fragment(oacc[ti], 0.0f);
  __syncthreads();

  // 3. Unified Two-Bank Loop: Phase 0 = SWA window, Phase 1 = Sparse Top-K.
  // Single HMMA body -> zero duplicate inlining, zero outer-loop reg pressure!
  while (true) {
    const int32_t phase = s_phase;
    int32_t kb_beg = 0;
    int32_t kb_end = 0;
    if (phase == 0) {
      kb_beg = s_cursor;
      kb_end = s_win_end;
    } else {
      if (s_cursor >= s_tk_end) break;
      if (warp == 0) {
        int32_t cur = s_cursor;
        const int32_t tend = s_tk_end;
        const int32_t kv_lim = s_pos + 1;
        const int32_t* seq_bt =
            block_table + static_cast<int64_t>(s_seq) * max_blocks_per_seq;
        const int32_t* tok_topk =
            topk_indices + static_cast<int64_t>(blockIdx.x) * topk;
        int32_t cn = 0;
        while (cur < tend && cn <= 32) {
          const int32_t i = cur + lane;
          int32_t row_idx = -1;
          if (i < tend) {
            const int32_t tk = __ldg(tok_topk + i);
            if (tk >= 0 && tk < kv_lim) {
              const int32_t lb =
                  (block_size == 16) ? (tk >> 4) : (tk / block_size);
              const int32_t off =
                  (block_size == 16) ? (tk & 15) : (tk - lb * block_size);
              if (lb >= 0 && lb < max_blocks_per_seq) {
                const int32_t pb = mla_dcp_filter_block(
                    __ldg(seq_bt + lb), dcp_mask, dcp_shift, dcp_rank,
                    virtual_dummy_block, phys_dummy_block);
                if (pb >= 0) row_idx = pb * block_size + off;
              }
            }
          }
          const bool take = (row_idx >= 0);
          const unsigned mask = __ballot_sync(0xFFFFFFFFu, take);
          if (take) {
            s_idx_buf[cn + __popc(mask & ((1u << lane) - 1u))] = row_idx;
          }
          cn += __popc(mask);
          cur += 32;
        }
        if (lane == 0) {
          s_chunk_n = cn;
          s_cursor = cur;
        }
      }
      __syncthreads();
      kb_beg = 0;
      kb_end = s_chunk_n;
    }

    for (int32_t kb = kb_beg; kb < kb_end; kb += KC) {
      const int32_t count = min(KC, kb_end - kb);
      if (phase == 0) {
        const __half* slot_ring =
            win_ring_fp16 + static_cast<int64_t>(s_slot) * win_ring_len * 576;
        m576_load_window_tile(tid, kb, count, s_win_start, dcp_mask, dcp_shift,
                              dcp_rank, s_q_start, s_first_pos, win_ring_len,
                              kv_cur_fp16, slot_ring, ks, kr);
      } else {
        m576_load_paged_tile(tid, kb, count, c_kv_cache_i8, c_kv_scales_fp32,
                             k_rope_cache_fp16, s_idx_buf, ks, kr);
      }
      __syncthreads();

      const unsigned lm = (count >= 32) ? 0xFFFFFFFFu : ((1u << count) - 1u);
      {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int d = warp * 64 + j * 16;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
          wmma::load_matrix_sync(b, ks + d, KLD);
          wmma::mma_sync(acc, qa[j], b, acc);
        }
        if (warp < 4) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>
              qa_r;
          wmma::load_matrix_sync(qa_r, s_qr + warp * 16, RLD);
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> br;
          wmma::load_matrix_sync(br, kr + warp * 16, RLD);
          wmma::mma_sync(acc, qa_r, br, acc);
        }
        wmma::store_matrix_sync(sc8 + warp * H * SLD, acc, SLD,
                                wmma::mem_row_major);
        __syncthreads();
        {
          const int h = tid >> 4;
          const int k = tid & 15;
          const int o = h * SLD + k;
          float s = 0.0f;
#pragma unroll
          for (int p = 0; p < 8; ++p) s += sc8[p * H * SLD + o];
          sc_h0[tid] = s;
        }
        __syncthreads();

        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int d = warp * 64 + j * 16;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
          wmma::load_matrix_sync(b, ks + 16 * KLD + d, KLD);
          wmma::mma_sync(acc, qa[j], b, acc);
        }
        if (warp < 4) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>
              qa_r;
          wmma::load_matrix_sync(qa_r, s_qr + warp * 16, RLD);
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> br;
          wmma::load_matrix_sync(br, kr + 16 * RLD + warp * 16, RLD);
          wmma::mma_sync(acc, qa_r, br, acc);
        }
        wmma::store_matrix_sync(sc8 + warp * H * SLD, acc, SLD,
                                wmma::mem_row_major);
        if (tid == 0) any_rescale = 0u;
        __syncthreads();
      }

      // Online softmax (kr is dead; ps aliases kr safely!).
      {
        const bool live = ((lm >> lane) & 1u) != 0u;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int h = warp + pass * 8;
          float raw;
          if (lane < 16) {
            raw = sc_h0[h * 16 + lane];
          } else {
            const int o = h * SLD + (lane - 16);
            raw = 0.0f;
#pragma unroll
            for (int p = 0; p < 8; ++p) raw += sc8[p * H * SLD + o];
          }
          const float sv = live ? (raw * softmax_scale) : -INFINITY;
          float m = sv;
#pragma unroll
          for (int x = 16; x > 0; x >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, x));
          }
          const float m_old = run_m[h];
          const float l_old = run_l[h];
          const float m_new = (l_old > 0.0f) ? fmaxf(m_old, m) : m;
          const float e = live ? __expf(sv - m_new) : 0.0f;
          float l = e;
#pragma unroll
          for (int x = 16; x > 0; x >>= 1) {
            l += __shfl_xor_sync(0xFFFFFFFFu, l, x);
          }
          ps[h * PLD + lane] = __float2half(e);
          if (lane == 0) {
            const bool changed = (l_old > 0.0f) && (m_new > m_old);
            const float a = changed ? __expf(m_old - m_new) : 1.0f;
            if (changed) any_rescale = 1u;
            alpha_sh[h] = a;
            run_l[h] = l_old * a + l;
            run_m[h] = m_new;
          }
        }
      }
      __syncthreads();

      if (any_rescale) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            oacc[ti].x[i] *= alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
          }
        }
      }
      {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, ps, PLD);
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
          const int tile = warp + ti * TKW;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
          wmma::load_matrix_sync(b, ks + tile * 16, KLD);
          wmma::mma_sync(oacc[ti], pa, b, oacc[ti]);
        }
        if (count > 16) {
          wmma::load_matrix_sync(pa, ps + 16, PLD);
#pragma unroll
          for (int ti = 0; ti < 4; ++ti) {
            const int tile = warp + ti * TKW;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
            wmma::load_matrix_sync(b, ks + 16 * KLD + tile * 16, KLD);
            wmma::mma_sync(oacc[ti], pa, b, oacc[ti]);
          }
        }
      }
      __syncthreads();
    }

    if (phase == 0) {
      if (tid == 0) {
        s_phase = 1;
        const int32_t sp = UseSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
        s_cursor = (s_tk_end > 0)
                       ? (UseSplitK ? ((topk * sp) / num_splits) : 0)
                       : 0;
      }
      __syncthreads();
    }
  }

  // 5. Normalize & emit (O_local [OUT_H, 512], LSE_local [OUT_H]).
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = UseSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
  __half* o_dst = nullptr;
  float* lse_dst = nullptr;
  if constexpr (UseSplitK) {
    const size_t sidx =
        (static_cast<size_t>(grp) * num_tokens + tok) * num_splits + split_id;
    o_dst = split_o_fp16 + sidx * OUT_H * D;
    lse_dst = split_lse_fp32 + sidx * OUT_H;
  } else {
    auto* out_slot = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(out_local_fp16) +
        static_cast<int64_t>(grp) * peer_stride_bytes);
    auto* lse_slot = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(lse_local_fp32) +
        static_cast<int64_t>(grp) * peer_stride_bytes);
    o_dst = out_slot + static_cast<size_t>(tok) * OUT_H * D;
    lse_dst = lse_slot + static_cast<size_t>(tok) * OUT_H;
  }

  if (tid < H) {
    const float lv = run_l[tid];
    alpha_sh[tid] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    if (tid < OUT_H) {
      lse_dst[tid] = (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    }
  }
  __syncthreads();
  if (run_l[0] == 0.0f && run_l[OUT_H - 1] == 0.0f) {
    bool any_live = false;
#pragma unroll
    for (int h = 0; h < OUT_H; ++h) {
      if (run_l[h] > 0.0f) any_live = true;
    }
    if (!any_live) {
      for (int i = tid; i < OUT_H * (D / 8); i += NT) {
        reinterpret_cast<uint4*>(o_dst)[i] = make_uint4(0u, 0u, 0u, 0u);
      }
      return;
    }
  }

  float* stg = reinterpret_cast<float*>(dsm) + warp * 256;
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    const int tile = warp + ti * TKW;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oacc[ti].x[i] *= alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
    }
    wmma::store_matrix_sync(stg, oacc[ti], 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < OUT_H * 8; i += 32) {
      const int r = i >> 3;
      const int c2 = (i & 7) * 2;
      *reinterpret_cast<half2*>(o_dst + r * D + tile * 16 + c2) =
          __floats2half2_rn(stg[r * 16 + c2], stg[r * 16 + c2 + 1]);
    }
    __syncwarp();
  }
}

template <int LocalH = 16>
__global__ __launch_bounds__(64, 8) void m576_splitk_reduce_kernel(
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t dcp_size, int32_t num_splits) {
  static_assert(LocalH == 16 || LocalH == 8);
  constexpr int H = LocalH, D = 512;
  __shared__ float s_w[16];
  __shared__ float s_inv_z;

  const int32_t tg = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tg >= num_tokens * dcp_size || h >= H) return;

  const int32_t grp = tg / num_tokens;
  const int32_t tok = tg - grp * num_tokens;
  const size_t base_s =
      (static_cast<size_t>(grp) * num_tokens + tok) * num_splits;

  if (tid == 0) {
    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H + h];
      if (lv > -1e20f) g_max = fmaxf(g_max, lv);
    }
    float z = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H + h];
      const float w = (lv > -1e20f) ? expf(lv - g_max) : 0.0f;
      s_w[s] = w;
      z += w;
    }
    auto* lse_slot = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(lse_local_fp32) +
        static_cast<int64_t>(grp) * peer_stride_bytes);
    lse_slot[static_cast<size_t>(tok) * H + h] =
        (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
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
        split_o_fp16 + ((base_s + s) * H + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
    a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
    a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
  }
  const float inv = s_inv_z;
  const half2 h0 = __floats2half2_rn(a0 * inv, a1 * inv);
  const half2 h1 = __floats2half2_rn(a2 * inv, a3 * inv);
  const half2 h2 = __floats2half2_rn(a4 * inv, a5 * inv);
  const half2 h3 = __floats2half2_rn(a6 * inv, a7 * inv);
  auto* out_slot = reinterpret_cast<__half*>(
      static_cast<uint8_t*>(out_local_fp16) +
      static_cast<int64_t>(grp) * peer_stride_bytes);
  *reinterpret_cast<uint4*>(
      out_slot + (static_cast<size_t>(tok) * H + h) * D + d) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
}

std::atomic<uint32_t> g_m576_smem0{0u};
std::atomic<uint32_t> g_m576_smem1{0u};
std::atomic<uint32_t> g_m576_smem0_h8{0u};
std::atomic<uint32_t> g_m576_smem1_h8{0u};

}  // namespace

extern "C" OnecatStatus onecat_attn_mla_dcp_latent576(
    OnecatSession sess, const OnecatMlaDcpLatent576AttnDesc* desc,
    OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_latent576: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  if (!desc->q_fp16 || !desc->token_to_seq || !desc->query_start_loc ||
      !desc->positions || !desc->out_local_fp16 || !desc->lse_local_fp32 ||
      (desc->local_q_heads != 16 && desc->local_q_heads != 8) ||
      desc->block_size <= 0 ||
      (desc->topk > 0 &&
       (!desc->c_kv_cache_i8 || !desc->c_kv_scales_fp32 ||
        !desc->k_rope_cache_fp16 || !desc->block_table ||
        !desc->topk_indices || desc->max_blocks_per_seq <= 0)) ||
      (desc->window_size > 0 &&
       (!desc->win_ring_fp16 || !desc->state_slots ||
        desc->win_ring_len <= 0)) ||
      (dcp_size & (dcp_size - 1)) != 0 || dcp_size > 8 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_latent576: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_dcp_latent576");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = mla_dcp_pow2_shift(dcp_size);
  const size_t local_h = static_cast<size_t>(desc->local_q_heads);
  const int32_t base_ctas = desc->num_tokens * dcp_size;
  int32_t num_splits = 1;
  if (desc->topk > 0 && base_ctas < 80 && desc->workspace != nullptr) {
    const int32_t desired = (base_ctas <= 16)
                                ? 8
                                : ((base_ctas <= 32)
                                       ? 6
                                       : ((base_ctas <= 48) ? 4 : 2));
    const size_t total_slots = static_cast<size_t>(base_ctas) * desired;
    const size_t lse_bytes =
        ((total_slots * local_h * sizeof(float) + 255u) & ~size_t(255u));
    if (lse_bytes + total_slots * local_h * 512u * sizeof(__half) <=
        desc->workspace_bytes) {
      num_splits = desired;
    }
  }
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;

  if (desc->num_tokens >= 32 && desc->local_q_heads == 16 && dcp_size == 4 &&
      desc->topk <= 2048) {
    return onecat::mla576_prefill::launch_mla_dcp_latent576_prefill_h64(
        desc, dev_bit, cu_stream);
  }

  auto launch = [&]<int LocalH>() -> OnecatStatus {
    auto& mask_sk = (LocalH == 8) ? g_m576_smem1_h8 : g_m576_smem1;
    auto& mask_no = (LocalH == 8) ? g_m576_smem0_h8 : g_m576_smem0;
    if (num_splits > 1) {
      mla_ensure_max_smem(mla_dcp_latent576_hmma_kernel<true, LocalH>, mask_sk,
                          dev_bit, kM576DynSmem);
      const size_t total_slots = static_cast<size_t>(base_ctas) * num_splits;
      const size_t lse_bytes =
          ((total_slots * static_cast<size_t>(LocalH) * sizeof(float) + 255u) &
           ~size_t(255u));
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      auto* split_lse = reinterpret_cast<float*>(ws);
      auto* split_o = reinterpret_cast<__half*>(ws + lse_bytes);
      const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                      static_cast<unsigned int>(dcp_size),
                      static_cast<unsigned int>(num_splits));
      mla_dcp_latent576_hmma_kernel<true, LocalH>
          <<<grid, 256, kM576DynSmem, cu_stream>>>(
              static_cast<const __half*>(desc->q_fp16),
              static_cast<const __half*>(desc->win_ring_fp16),
              static_cast<const __half*>(desc->kv_cur_fp16),
              static_cast<const int8_t*>(desc->c_kv_cache_i8),
              desc->c_kv_scales_fp32,
              static_cast<const __half*>(desc->k_rope_cache_fp16),
              desc->block_table, desc->token_to_seq, desc->query_start_loc,
              desc->state_slots, desc->positions, desc->topk_indices,
              desc->out_local_fp16, desc->lse_local_fp32, split_o, split_lse,
              desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
              desc->max_blocks_per_seq, desc->block_size, desc->window_size,
              desc->win_ring_len, desc->topk, dcp_size, dcp_mask, dcp_shift,
              desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale, num_splits);
      OnecatStatus st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_mla_dcp_latent576(splitk)");
      if (st != ONECAT_OK) return st;
      m576_splitk_reduce_kernel<LocalH>
          <<<dim3(static_cast<unsigned int>(base_ctas),
                  static_cast<unsigned int>(LocalH)),
             64, 0, cu_stream>>>(split_o, split_lse, desc->out_local_fp16,
                                 desc->lse_local_fp32, desc->peer_stride_bytes,
                                 desc->num_tokens, dcp_size, num_splits);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_mla_dcp_latent576(reduce)");
    }
    mla_ensure_max_smem(mla_dcp_latent576_hmma_kernel<false, LocalH>, mask_no,
                        dev_bit, kM576DynSmem);
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(dcp_size));
    mla_dcp_latent576_hmma_kernel<false, LocalH>
        <<<grid, 256, kM576DynSmem, cu_stream>>>(
            static_cast<const __half*>(desc->q_fp16),
            static_cast<const __half*>(desc->win_ring_fp16),
            static_cast<const __half*>(desc->kv_cur_fp16),
            static_cast<const int8_t*>(desc->c_kv_cache_i8),
            desc->c_kv_scales_fp32,
            static_cast<const __half*>(desc->k_rope_cache_fp16),
            desc->block_table, desc->token_to_seq, desc->query_start_loc,
            desc->state_slots, desc->positions, desc->topk_indices,
            desc->out_local_fp16, desc->lse_local_fp32, nullptr, nullptr,
            desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
            desc->max_blocks_per_seq, desc->block_size, desc->window_size,
            desc->win_ring_len, desc->topk, dcp_size, dcp_mask, dcp_shift,
            desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
            desc->softmax_scale, 1);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_dcp_latent576");
  };
  return (desc->local_q_heads == 8) ? launch.template operator()<8>()
                                    : launch.template operator()<16>();
}

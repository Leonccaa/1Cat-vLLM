// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) DFlash2 paged GQA M=8 attention (8 query rows per sequence,
// head_dim 128, one or two sequences, query heads per KV head a multiple of
// four): one query head per CTA, four warps walking their own tiles, split-K
// with the merge in the last CTA of a head. Every tensor-core op is a native
// mma.m16n8k8 fed by ldmatrix:
//   S^T (16 keys x 8 queries) = K (16 x 128) * Q^T      A = K  (ldmatrix),
//                                                       B = Q  (ldmatrix)
//   O^T (16 d x 8 queries)   += V^T (16 d x 16 keys) * P^T
//                                                       A = V (ldmatrix.trans),
//                                                       B = P  (staged half)
// A lane (g = lane >> 2, t = lane & 3) owns keys g and g + 8 and queries 2t and
// 2t + 1 of the score tile, so the per-query softmax statistics are reduced
// over g with xor shuffles 4, 8, 16. lmem == 0.

#include "onecat/ops_attention.h"

#include "kernels/attention/qsa_core.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <cstdint>

namespace {

using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_f16_f32;

constexpr int32_t kDfGqaDim = 128;
constexpr int32_t kDfGqaTileK = 16;
constexpr int32_t kDfGqaSmemLd = 136;
constexpr int32_t kDfGqaMaxSplits = 64;

// Split-K CTAs per head group: the head groups of a launch share a wave of three
// CTAs on every SM of the card.
constexpr int32_t df_gqa_splits(int32_t sm_count, int32_t head_groups) {
  const int32_t splits = 3 * sm_count / head_groups;
  if (splits < 1) return 1;
  return splits > kDfGqaMaxSplits ? kDfGqaMaxSplits : splits;
}

// Four 8x8 b16 fragments of a shared-memory tile.
template <bool Transpose = false>
__device__ __forceinline__ void load_frags(uint32_t (&r)[4], const void* row) {
  const uint4 v = ldmatrix_x4<Transpose>(onecat::sm75::smem_u32_addr(row));
  r[0] = v.x;
  r[1] = v.y;
  r[2] = v.z;
  r[3] = v.w;
}

__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1,
                                    uint32_t b0) {
  mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], a0, a1, b0);
}

static __device__ __forceinline__ void df_stcg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

static __device__ __forceinline__ uint2 df_ldcg_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

static __device__ __forceinline__ unsigned df_atomic_add_acq_rel_gpu(
    unsigned* addr, unsigned val) {
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

struct DfPagedGqaM8Args {
  const __half* q;
  const __half* kc;
  const __half* vc;
  const int32_t* block_table;
  const int32_t* seq_lens;
  __half* out;
  __half* ws_o;
  float2* ws_ml;
  unsigned* done;  // split-K arrival counters of the caller (zero on entry,
                   // zero again on exit)
  int64_t sq_tok, sq_head, so_tok, so_head;
  int64_t sk_block, sk_tok, sk_head, sv_block, sv_tok, sv_head;
  int32_t bt_stride, bt_cols;
  int32_t page_shift, page_mask;
  int32_t Hq, G, S;
  int32_t window_left;
  bool is_causal;
  float scale;
};

static __device__ __forceinline__ void df_merge_splits_row(
    const DfPagedGqaM8Args& a, int32_t req, int32_t qh, int32_t group_idx,
    int32_t row, int32_t active_splits, int32_t lane) {
  constexpr int32_t D = kDfGqaDim;
  const int32_t c4 = lane << 2;
  const float2* bml =
      a.ws_ml + (static_cast<int64_t>(group_idx) * 8 + row) * a.S;
  const __half* base_ho =
      a.ws_o + (static_cast<int64_t>(group_idx) * 8 + row) * a.S * D + c4;

  const float2 ml0 = (lane < active_splits) ? qd_ldcg_f2(bml + lane)
                                            : make_float2(-1.0e30f, 0.0f);
  float2 ml1 = make_float2(-1.0e30f, 0.0f);
  if (active_splits > 32 && 32 + lane < active_splits) {
    ml1 = qd_ldcg_f2(bml + 32 + lane);
  }

  float M = (ml0.y > 0.0f) ? ml0.x : -1.0e30f;
  if (ml1.y > 0.0f) M = fmaxf(M, ml1.x);
#pragma unroll
  for (int32_t mo = 16; mo > 0; mo >>= 1) {
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, mo));
  }

  float w0 = (ml0.y > 0.0f) ? (qsa_fast_exp2(ml0.x - M) * ml0.y) : 0.0f;
  float w1 = (ml1.y > 0.0f) ? (qsa_fast_exp2(ml1.x - M) * ml1.y) : 0.0f;
  float den = w0 + w1;
#pragma unroll
  for (int32_t mo = 16; mo > 0; mo >>= 1) {
    den += __shfl_xor_sync(0xffffffffu, den, mo);
  }
  const float inv_den = (den > 0.0f) ? (1.0f / fmaxf(den, 1.0e-24f)) : 0.0f;
  w0 *= inv_den;
  w1 *= inv_den;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto accum_u2 = [&](uint2 u, float w) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    acc.x = fmaf(w, f0.x, acc.x);
    acc.y = fmaf(w, f0.y, acc.y);
    acc.z = fmaf(w, f1.x, acc.z);
    acc.w = fmaf(w, f1.y, acc.w);
  };
  auto accum_chunk32 = [&](int32_t s_base, int32_t chunk_len, float my_w) {
    int32_t s = 0;
    for (; s + 3 < chunk_len; s += 4) {
      const int32_t sb = s_base + s;
      const uint2 u0 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 0) * D));
      const uint2 u1 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 1) * D));
      const uint2 u2 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 2) * D));
      const uint2 u3 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 3) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s + 0));
      accum_u2(u1, __shfl_sync(0xffffffffu, my_w, s + 1));
      accum_u2(u2, __shfl_sync(0xffffffffu, my_w, s + 2));
      accum_u2(u3, __shfl_sync(0xffffffffu, my_w, s + 3));
    }
    for (; s < chunk_len; ++s) {
      const uint2 u0 = df_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (s_base + s) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s));
    }
  };

  accum_chunk32(0, min(active_splits, 32), w0);
  if (active_splits > 32) {
    accum_chunk32(32, active_splits - 32, w1);
  }

  const half2 h01 = __floats2half2_rn(acc.x, acc.y);
  const half2 h23 = __floats2half2_rn(acc.z, acc.w);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&h01);
  u.y = *reinterpret_cast<const uint32_t*>(&h23);
  *reinterpret_cast<uint2*>(a.out +
                            static_cast<int64_t>(req * 8 + row) * a.so_tok +
                            static_cast<int64_t>(qh) * a.so_head + c4) = u;
}

constexpr int32_t kD = kDfGqaDim;
constexpr int32_t kKT = kDfGqaTileK;
constexpr int32_t kSLD = kDfGqaSmemLd;
constexpr int32_t kDBlocks = kD / 16;
constexpr int32_t kPsRow = 16;           // halves per P row (keys)
constexpr int32_t kPsHead = 8 * kPsRow;  // halves per head

// Copies one K or V tile (16 keys x 128) into shared memory, kRows rows per
// iteration; `tid_in_group` runs over 16 * kRows threads. Keys outside the tile
// range or without a block are zero-filled. The score mask drops the former;
// unmapped keys inside the window enter with score 0 and a zero value.
template <int32_t kRows>
__device__ __forceinline__ void df_load_kv_tile(
    const DfPagedGqaM8Args& a, const int32_t* bt, const __half* cache_h,
    int64_t s_blk, int64_t s_tok, int32_t kb, int32_t k_tile_end,
    int32_t page_fast, int32_t off_fast, int32_t tid_in_group,
    __half (*dst)[kSLD]) {
  const int32_t r0 = tid_in_group >> 4;
  const int32_t c8 = (tid_in_group & 15) << 3;
  if (a.page_shift >= 4) {
    // Whole tile inside one page (page size >= 16 and kb is 16-aligned).
    const __half* base =
        (page_fast >= 0) ? (cache_h + static_cast<int64_t>(page_fast) * s_blk +
                            static_cast<int64_t>(off_fast + r0) * s_tok + c8)
                         : nullptr;
#pragma unroll
    for (int32_t i = 0; i < kKT / kRows; ++i) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (base != nullptr && kb + i * kRows + r0 < k_tile_end) {
        v = __ldg(reinterpret_cast<const uint4*>(base + (i * kRows) * s_tok));
      }
      *reinterpret_cast<uint4*>(&dst[i * kRows + r0][c8]) = v;
    }
  } else {
#pragma unroll
    for (int32_t i = 0; i < kKT / kRows; ++i) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      const int32_t key = kb + i * kRows + r0;
      if (key < k_tile_end) {
        const int32_t blk = key >> a.page_shift;
        const int32_t off = key & a.page_mask;
        if (blk >= 0 && blk < a.bt_cols) {
          const int32_t p = __ldg(bt + blk);
          if (p >= 0) {
            v = __ldg(reinterpret_cast<const uint4*>(
                cache_h + static_cast<int64_t>(p) * s_blk + off * s_tok + c8));
          }
        }
      }
      *reinterpret_cast<uint4*>(&dst[i * kRows + r0][c8]) = v;
    }
  }
}

// Online-softmax state of one query head: statistics of queries 2t and 2t + 1
// (identical on the four lanes sharing t) and the O^T accumulator.
struct HeadState {
  float m[2];
  float l[2];
  float o[kDBlocks][4];
};

__device__ __forceinline__ void init_state(HeadState& st) {
  st.m[0] = st.m[1] = -1.0e30f;
  st.l[0] = st.l[1] = 0.0f;
#pragma unroll
  for (int32_t db = 0; db < kDBlocks; ++db) {
    st.o[db][0] = st.o[db][1] = st.o[db][2] = st.o[db][3] = 0.0f;
  }
}

__device__ __forceinline__ float max_over_g(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
}

__device__ __forceinline__ float sum_over_g(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  return v + __shfl_xor_sync(0xffffffffu, v, 16);
}

// Bit i set: score element i of this lane is a valid (key, query) pair.
// Elements: 0 = (key g, q 2t), 1 = (key g, q 2t+1), 2 = (key g+8, q 2t),
// 3 = (key g+8, q 2t+1).
__device__ __forceinline__ uint32_t score_mask(const DfPagedGqaM8Args& a,
                                               int32_t actual_n,
                                               int32_t causal_q_offset,
                                               int32_t kb, int32_t lane) {
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  uint32_t ok = 0u;
#pragma unroll
  for (int32_t qi = 0; qi < 2; ++qi) {
    const int32_t qp = causal_q_offset + 2 * t + qi;
    const int32_t lo = (a.window_left >= 0) ? max(0, qp - a.window_left) : 0;
    const int32_t hi = a.is_causal ? min(actual_n - 1, qp) : (actual_n - 1);
#pragma unroll
    for (int32_t ki = 0; ki < 2; ++ki) {
      const int32_t key = kb + g + ki * 8;
      if (key >= lo && key <= hi) ok |= 1u << (ki * 2 + qi);
    }
  }
  return ok;
}

// One head, one 16-key tile: scores, online softmax, P staged to `ps`
// ([8 queries][16 keys] halves), O^T rescale.
__device__ __forceinline__ void head_scores_softmax(
    HeadState& st, const __half (*ktile)[kSLD], const __half (*qs)[kSLD],
    __half* ps, uint32_t ok, float scale_log2e, int32_t lane) {
  const int32_t lm = lane & 7;
  const int32_t lmi = lane >> 3;
  float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t kk = 0; kk < kD / 32; ++kk) {
    uint32_t qb[4];
    load_frags(qb, &qs[lm][kk * 32 + lmi * 8]);
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
      uint32_t ka[4];
      load_frags(
          ka, &ktile[lm + (lmi & 1) * 8][kk * 32 + h * 16 + (lmi >> 1) * 8]);
      mma(s, ka[0], ka[1], qb[2 * h]);
      mma(s, ka[2], ka[3], qb[2 * h + 1]);
    }
  }

  float sc[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    sc[i] = ((ok >> i) & 1u) ? (s[i] * scale_log2e) : -1.0e30f;
  }
  float p[4];
  float alpha[2];
#pragma unroll
  for (int32_t qi = 0; qi < 2; ++qi) {
    float mx = max_over_g(fmaxf(sc[qi], sc[qi + 2]));
    const float m_old = st.m[qi];
    mx = fmaxf(m_old, mx);
    p[qi] = ((ok >> qi) & 1u) ? qsa_fast_exp2(sc[qi] - mx) : 0.0f;
    p[qi + 2] = ((ok >> (qi + 2)) & 1u) ? qsa_fast_exp2(sc[qi + 2] - mx) : 0.0f;
    const float sp = sum_over_g(p[qi] + p[qi + 2]);
    alpha[qi] = (m_old <= -1.0e29f) ? 0.0f : qsa_fast_exp2(m_old - mx);
    st.l[qi] = st.l[qi] * alpha[qi] + sp;
    st.m[qi] = mx;
  }

  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    ps[(2 * t + (i & 1)) * kPsRow + g + (i >> 1) * 8] = __float2half_rn(p[i]);
  }
#pragma unroll
  for (int32_t db = 0; db < kDBlocks; ++db) {
    st.o[db][0] *= alpha[0];
    st.o[db][2] *= alpha[0];
    st.o[db][1] *= alpha[1];
    st.o[db][3] *= alpha[1];
  }
}

// O^T += V^T P^T; `ps` is the [8][16] P block of the head.
__device__ __forceinline__ void accumulate_pv(HeadState& st,
                                              const __half (*vtile)[kSLD],
                                              const __half* ps, int32_t lane) {
  const int32_t lm = lane & 7;
  const int32_t lmi = lane >> 3;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  uint32_t pb[2];
#pragma unroll
  for (int32_t ks = 0; ks < 2; ++ks) {
    pb[ks] = *reinterpret_cast<const uint32_t*>(ps + g * kPsRow + ks * 8 + 2 * t);
  }
#pragma unroll
  for (int32_t db = 0; db < kDBlocks; ++db) {
    uint32_t va[4];
    load_frags<true>(va, &vtile[lm + (lmi >> 1) * 8][db * 16 + (lmi & 1) * 8]);
    mma(st.o[db], va[0], va[1], pb[0]);
    mma(st.o[db], va[2], va[3], pb[1]);
  }
}

// Writes the normalised O of one head as halves into oh[8 queries][SLD].
__device__ __forceinline__ void store_normalised(const HeadState& st,
                                                 __half (*oh)[kSLD],
                                                 int32_t lane) {
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const float inv0 =
      (st.l[0] > 0.0f) ? (1.0f / fmaxf(st.l[0], 1.0e-24f)) : 0.0f;
  const float inv1 =
      (st.l[1] > 0.0f) ? (1.0f / fmaxf(st.l[1], 1.0e-24f)) : 0.0f;
#pragma unroll
  for (int32_t db = 0; db < kDBlocks; ++db) {
    const int32_t d = db * 16 + g;
    oh[2 * t][d] = __float2half_rn(st.o[db][0] * inv0);
    oh[2 * t + 1][d] = __float2half_rn(st.o[db][1] * inv1);
    oh[2 * t][d + 8] = __float2half_rn(st.o[db][2] * inv0);
    oh[2 * t + 1][d + 8] = __float2half_rn(st.o[db][3] * inv1);
  }
}

// ----------------------------------------------------------------------------
// One query head per CTA, 4 warps each walking their own 16-key tiles.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void dflash2_ctx_attn_m8_h1_sm75_kernel(
    DfPagedGqaM8Args a) {
  constexpr int32_t kWarps = 4;

  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t req = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t actual_n = __ldg(a.seq_lens + req);
  const int32_t causal_q_offset = max(actual_n - 8, 0);
  const int32_t win_lo =
      (a.window_left >= 0) ? max(0, causal_q_offset - a.window_left) : 0;
  int32_t hi7 = actual_n - 1;
  if (a.is_causal) hi7 = min(hi7, causal_q_offset + 7);
  const int32_t win_hi_excl = (actual_n > 0) ? (hi7 + 1) : 0;

  if (win_hi_excl <= win_lo) {
    if (split == 0) {
      const int32_t qr = tid >> 4;
      const int32_t qc = (tid & 15) << 3;
      *reinterpret_cast<uint4*>(a.out +
                                static_cast<int64_t>(req * 8 + qr) * a.so_tok +
                                static_cast<int64_t>(qh) * a.so_head + qc) =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const bool fast_p16plus = (a.page_shift >= 4);
  const int32_t k_start = fast_p16plus ? (win_lo & ~15) : win_lo;
  const int32_t n_tiles = ((win_hi_excl - k_start) + kKT - 1) >> 4;
  const int32_t active_splits =
      min(a.S, max(1, (n_tiles + kWarps - 1) / kWarps));
  if (split >= active_splits) return;

  const int32_t cta_t0 = (split * n_tiles) / active_splits;
  const int32_t cta_t1 = ((split + 1) * n_tiles) / active_splits;
  const int32_t cta_nt = cta_t1 - cta_t0;

  __shared__ __align__(16) union {
    struct {
      __half qs[8][kSLD];
      __half kvs[kWarps][kKT][kSLD];
      __half ps[kWarps][kPsHead];
    } loop;
    __half s_oh[kWarps][8][kSLD];
  } smem;
  __shared__ __align__(16) float2 s_ml[kWarps][8];
  __shared__ bool s_is_last;

  {
    const int32_t qr = tid >> 4;
    const int32_t qc = (tid & 15) << 3;
    *reinterpret_cast<uint4*>(&smem.loop.qs[qr][qc]) =
        __ldg(reinterpret_cast<const uint4*>(
            a.q + static_cast<int64_t>(req * 8 + qr) * a.sq_tok +
            static_cast<int64_t>(qh) * a.sq_head + qc));
  }
  __syncthreads();

  const int32_t kvh = qh / a.G;
  const int32_t* bt = a.block_table + static_cast<int64_t>(req) * a.bt_stride;
  const __half* kc_h = a.kc + static_cast<int64_t>(kvh) * a.sk_head;
  const __half* vc_h = a.vc + static_cast<int64_t>(kvh) * a.sv_head;
  const float scale_log2e = a.scale * 1.4426950408889634074f;

  HeadState st[1];
  init_state(st[0]);

  for (int32_t wt = warp; wt < cta_nt; wt += kWarps) {
    const int32_t kb = k_start + ((cta_t0 + wt) << 4);
    const int32_t k_tile_end = min(win_hi_excl, kb + kKT);
    int32_t page_fast = -1, off_fast = 0;
    if (fast_p16plus) {
      const int32_t blk = kb >> a.page_shift;
      if (blk >= 0 && blk < a.bt_cols) {
        const int32_t p = __ldg(bt + blk);
        if (p >= 0) {
          page_fast = p;
          off_fast = kb & a.page_mask;
        }
      }
    }

    df_load_kv_tile<2>(a, bt, kc_h, a.sk_block, a.sk_tok, kb, k_tile_end,
                       page_fast, off_fast, lane, smem.loop.kvs[warp]);
    __syncwarp();
    head_scores_softmax(
        st[0], smem.loop.kvs[warp], smem.loop.qs, smem.loop.ps[warp],
        score_mask(a, actual_n, causal_q_offset, kb, lane), scale_log2e, lane);
    __syncwarp();
    df_load_kv_tile<2>(a, bt, vc_h, a.sv_block, a.sv_tok, kb, k_tile_end,
                       page_fast, off_fast, lane, smem.loop.kvs[warp]);
    __syncwarp();
    accumulate_pv(st[0], smem.loop.kvs[warp], smem.loop.ps[warp], lane);
    __syncwarp();
  }
  __syncthreads();

  if (lane < 4) {
    s_ml[warp][2 * lane] = make_float2(st[0].m[0], st[0].l[0]);
    s_ml[warp][2 * lane + 1] = make_float2(st[0].m[1], st[0].l[1]);
  }
  store_normalised(st[0], smem.s_oh[warp], lane);
  __syncthreads();

  const int32_t active_wps = min(kWarps, cta_nt);
  const int32_t group_idx = req * a.Hq + qh;
  const int32_t c4 = lane << 2;

#pragma unroll
  for (int32_t sub = 0; sub < 2; ++sub) {
    const int32_t row = warp * 2 + sub;
    const float2 wml =
        (lane < active_wps) ? s_ml[lane][row] : make_float2(-1.0e30f, 0.0f);
    float M_cta = (wml.y > 0.0f) ? wml.x : -1.0e30f;
#pragma unroll
    for (int32_t mo = 2; mo > 0; mo >>= 1) {
      M_cta = fmaxf(M_cta, __shfl_xor_sync(0xffffffffu, M_cta, mo));
    }
    const float wl =
        (wml.y > 0.0f) ? (qsa_fast_exp2(wml.x - M_cta) * wml.y) : 0.0f;
    float L_cta = wl;
#pragma unroll
    for (int32_t mo = 2; mo > 0; mo >>= 1) {
      L_cta += __shfl_xor_sync(0xffffffffu, L_cta, mo);
    }
    M_cta = __shfl_sync(0xffffffffu, M_cta, 0);
    L_cta = __shfl_sync(0xffffffffu, L_cta, 0);
    const float w_sc_lane =
        wl * ((L_cta > 0.0f) ? (1.0f / fmaxf(L_cta, 1.0e-24f)) : 0.0f);

    float4 cta_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t w = 0; w < active_wps; ++w) {
      const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
      const uint2 u2 = *reinterpret_cast<const uint2*>(&smem.s_oh[w][row][c4]);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
      cta_v.x = fmaf(sc, f0.x, cta_v.x);
      cta_v.y = fmaf(sc, f0.y, cta_v.y);
      cta_v.z = fmaf(sc, f1.x, cta_v.z);
      cta_v.w = fmaf(sc, f1.y, cta_v.w);
    }

    const half2 mh0 = __floats2half2_rn(cta_v.x, cta_v.y);
    const half2 mh1 = __floats2half2_rn(cta_v.z, cta_v.w);
    uint2 my_u2;
    my_u2.x = *reinterpret_cast<const uint32_t*>(&mh0);
    my_u2.y = *reinterpret_cast<const uint32_t*>(&mh1);
    if (active_splits == 1) {
      *reinterpret_cast<uint2*>(
          a.out + static_cast<int64_t>(req * 8 + row) * a.so_tok +
          static_cast<int64_t>(qh) * a.so_head + c4) = my_u2;
    } else {
      __half* wo_h =
          a.ws_o +
          ((static_cast<int64_t>(group_idx) * 8 + row) * a.S + split) * kD;
      df_stcg_u2(reinterpret_cast<uint2*>(wo_h + c4), my_u2);
      if (lane == 0) {
        qd_stcg_f2(
            a.ws_ml + (static_cast<int64_t>(group_idx) * 8 + row) * a.S + split,
            make_float2(M_cta, L_cta));
      }
    }
  }

  if (active_splits == 1) return;
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const unsigned prev = df_atomic_add_acq_rel_gpu(&a.done[group_idx], 1u);
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    s_is_last = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&a.done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  df_merge_splits_row(a, req, qh, group_idx, warp * 2 + 0, active_splits, lane);
  df_merge_splits_row(a, req, qh, group_idx, warp * 2 + 1, active_splits, lane);
}

}  // namespace

namespace onecat::sm75::attn_detail {

// The calls this kernel takes: one or two sequences, four query heads of one KV
// head per step, a KV span of at most 2048 keys and a page size that is a power
// of two. The others stay with the four-head-group kernel of
// dflash2_qsa_sm75.cu, which was faster on an RTX 8000 for some longer spans
// (32 query heads, one sequence, 8192 to 16384 keys) and, from three sequences
// on, for calls of a few keys.
bool dflash2_ctx_attn_serves_sm75(const OnecatSpecPagedGqaDesc* desc) {
  const int32_t q_heads = desc->num_q_heads;
  if (desc->num_seqs > 2 || (q_heads & 3) != 0 ||
      ((q_heads / desc->num_kv_heads) & 3) != 0 ||
      (desc->block_size & (desc->block_size - 1)) != 0) {
    return false;
  }
  const int64_t capacity =
      static_cast<int64_t>(desc->max_blocks_per_seq) * desc->block_size;
  const int64_t span =
      (desc->sliding_window > 0 && desc->sliding_window < capacity)
          ? desc->sliding_window
          : capacity;
  return span <= 2048;
}

OnecatStatus launch_dflash2_ctx_attn_sm75(const OnecatSpecPagedGqaDesc* desc,
                                          int dev, cudaStream_t cu_stream) {
  const int32_t num_seqs = desc->num_seqs;
  const int32_t max_blocks_per_seq = desc->max_blocks_per_seq;
  const int32_t num_q_heads = desc->num_q_heads;
  const int32_t num_kv_heads = desc->num_kv_heads;
  const int32_t block_size = desc->block_size;
  if (desc->workspace == nullptr || desc->split_counters == nullptr ||
      static_cast<int64_t>(desc->split_counter_slots) <
          static_cast<int64_t>(num_seqs) * num_q_heads) {
    onecat::detail::set_last_error(
        "onecat_spec_paged_gqa_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }

  int32_t eff_splits =
      df_gqa_splits(device_sm_count_cached(dev), num_seqs * num_q_heads);

  const size_t total_head_groups = static_cast<size_t>(num_seqs) * num_q_heads;
  const size_t per_split_bytes =
      total_head_groups * 8u * (kDfGqaDim * sizeof(__half) + sizeof(float2));
  while (eff_splits > 1 &&
         static_cast<size_t>(eff_splits) * per_split_bytes + 512u >
             desc->workspace_bytes) {
    eff_splits >>= 1;
  }
  if (static_cast<size_t>(eff_splits) * per_split_bytes + 512u >
      desc->workspace_bytes) {
    onecat::detail::set_last_error(
        "onecat_spec_paged_gqa_fp16: workspace too small");
    return ONECAT_ERR_INVALID_ARG;
  }

  auto* ws_base = static_cast<uint8_t*>(desc->workspace);
  const size_t ws_o_bytes =
      ((total_head_groups * 8u * eff_splits * kDfGqaDim * sizeof(__half) +
        255u) &
       ~size_t(255));

  int32_t page_shift = 0;
  while ((1 << page_shift) < block_size) ++page_shift;

  DfPagedGqaM8Args a{};
  a.q = static_cast<const __half*>(desc->q);
  a.kc = static_cast<const __half*>(desc->k_cache);
  a.vc = static_cast<const __half*>(desc->v_cache);
  a.block_table = desc->block_table;
  a.seq_lens = desc->seq_lens;
  a.out = static_cast<__half*>(desc->output);
  a.ws_o = reinterpret_cast<__half*>(ws_base);
  a.ws_ml = reinterpret_cast<float2*>(ws_base + ws_o_bytes);
  a.done = desc->split_counters;
  a.sq_head = kDfGqaDim;
  a.sq_tok = static_cast<int64_t>(num_q_heads) * kDfGqaDim;
  a.so_head = kDfGqaDim;
  a.so_tok = a.sq_tok;
  a.sk_head = kDfGqaDim;
  a.sk_tok = static_cast<int64_t>(num_kv_heads) * kDfGqaDim;
  a.sk_block = static_cast<int64_t>(block_size) * a.sk_tok;
  a.sv_head = kDfGqaDim;
  a.sv_tok = a.sk_tok;
  a.sv_block = a.sk_block;
  a.bt_stride = max_blocks_per_seq;
  a.bt_cols = max_blocks_per_seq;
  a.page_shift = page_shift;
  a.page_mask = block_size - 1;
  a.Hq = num_q_heads;
  a.G = num_q_heads / num_kv_heads;
  a.S = eff_splits;
  // Exact match to paged_attention.cu: kv_lo = max(0, q_pos - sliding_window + 1)
  a.window_left =
      (desc->sliding_window > 0) ? (desc->sliding_window - 1) : -1;
  a.is_causal = desc->is_causal;
  a.scale = desc->softmax_scale;

  const dim3 grid(static_cast<unsigned>(num_q_heads),
                  static_cast<unsigned>(eff_splits),
                  static_cast<unsigned>(num_seqs));
  dflash2_ctx_attn_m8_h1_sm75_kernel<<<grid, 128, 0, cu_stream>>>(a);
  return check_kernel_launch("dflash2_ctx_attn_m8_h1_sm75");
}

}  // namespace onecat::sm75::attn_detail

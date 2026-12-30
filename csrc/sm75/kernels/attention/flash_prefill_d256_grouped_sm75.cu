// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) head_dim 256 paged prefill on 128 grouped query rows per CTA: the KV heads'
// queries are regrouped, every split of the KV cache writes its partial (O, m, l), and a combine
// pass merges them. One sequence, causal; only the shapes it serves faster than the general
// prefill are taken.
// Tile, phases, barriers and shared-memory map follow the Volta (sm_70) v37 kernel.
//
// The tensor-core step: mma.m16n8k8 on ldmatrix fragments, and with it the swizzle of the V buffer,
// whose rows ldmatrix reads 16 bytes at a time. Per warp and 8 elements of k, QK^T takes 16
// instructions (32 rows x 64 keys) and PV 32 (32 rows x 128 columns).
// Fragments (g = lane / 4, t = lane % 4): s[i][j] and o[i][j] hold rows 16i + g and
// 16i + g + 8, columns 8j + 2t and 8j + 2t + 1 of the warp's block.

#include "comm/nvlink_comm_common.cuh"

#include <cfloat>

#include "../common/sm75_mma.cuh"
#include "flash_prefill_d256_grouped_sm75_common.cuh"
#include "kernels/attention/prefill_d256_splits.h"
#include "kernels/attention/tq4_nc_common.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>

namespace {

// The call shapes of the two inline helpers as the kernel writes them.
__device__ __forceinline__ void load_x4(uint32_t (&r)[4], const void* smem_row_ptr) {
  const uint4 v = onecat::sm75::ldmatrix_x4<false>(onecat::sm75::smem_u32_addr(smem_row_ptr));
  r[0] = v.x;
  r[1] = v.y;
  r[2] = v.z;
  r[3] = v.w;
}

__device__ __forceinline__ void load_x4_trans(uint32_t (&r)[4], const void* smem_row_ptr) {
  const uint4 v = onecat::sm75::ldmatrix_x4<true>(onecat::sm75::smem_u32_addr(smem_row_ptr));
  r[0] = v.x;
  r[1] = v.y;
  r[2] = v.z;
  r[3] = v.w;
}

__device__ __forceinline__ void mma_tile(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  onecat::sm75::mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], a0, a1, b0);
}

// One KV head of a call: m_tiles x split_k CTAs of 128 grouped query rows.
struct PrefillStage {
  const __half* q;    // [m_tiles * 128, 256], 16-byte aligned
  float* o_partial;   // [split_k, m_rows, 256]
  float* m_partial;   // [split_k, m_rows] running row maximum (log2)
  float* l_partial;   // [split_k, m_rows] sum of the row's weights
  int32_t m_rows;     // query tokens * query heads per KV head
  int32_t m_tiles;
  int32_t split_k;
  int32_t kv_head;
};

// Per-device one-time setting of a kernel attribute.
struct FuncAttrOnce {
  std::atomic<uint32_t> done{0u};
  OnecatStatus ensure(const void* kernel, int device, cudaFuncAttribute attr, int value,
                      const char* op) {
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (done.load(std::memory_order_acquire) & bit) != 0u) return ONECAT_OK;
    const OnecatStatus st =
        onecat::detail::check_cuda(cudaFuncSetAttribute(kernel, attr, value), op);
    if (st == ONECAT_OK && bit != 0u) done.fetch_or(bit, std::memory_order_release);
    return st;
  }
};

static __device__ __forceinline__ uint4 v37_load_half8_u4(const __half* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  }
  const half2 h01 = __halves2half2(__ldg(p + 0), __ldg(p + 1));
  const half2 h23 = __halves2half2(__ldg(p + 2), __ldg(p + 3));
  const half2 h45 = __halves2half2(__ldg(p + 4), __ldg(p + 5));
  const half2 h67 = __halves2half2(__ldg(p + 6), __ldg(p + 7));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

static __device__ __forceinline__ void v37_store_half8_u4(__half* p, uint4 v) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(p) = v;
  } else {
    const __half* s = reinterpret_cast<const __half*>(&v);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) p[j] = s[j];
  }
}

template <bool kRotateH8 = false>
__global__ __launch_bounds__(256, 4) void sm75_d256_extract_q_head_kernel(
    const __half* __restrict__ q_all, __half* __restrict__ q_out, int32_t q_len,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_q_heads,
    int32_t m_rows_padded) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= m_rows_padded) return;

  const int32_t m_rows = q_len * gqa_ratio;
  const int64_t dst_off = (static_cast<int64_t>(row) << 8) + (lane << 3);
  if (row >= m_rows) {
    *reinterpret_cast<uint4*>(q_out + dst_off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int32_t tok = row / gqa_ratio;
  const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
  const int64_t src_off =
      (static_cast<int64_t>(tok) * num_q_heads + qh) * 256 + (lane << 3);
  uint4 raw = v37_load_half8_u4(q_all + src_off);
  if constexpr (kRotateH8) {
    const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
    const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
    float v0 = __low2float(h01), v1 = __high2float(h01);
    float v2 = __low2float(h23), v3 = __high2float(h23);
    float v4 = __low2float(h45), v5 = __high2float(h45);
    float v6 = __low2float(h67), v7 = __high2float(h67);
    onecat::tq4::h8_reg_norm(v0, v1, v2, v3, v4, v5, v6, v7);
    const half2 r01 = __floats2half2_rn(v0, v1);
    const half2 r23 = __floats2half2_rn(v2, v3);
    const half2 r45 = __floats2half2_rn(v4, v5);
    const half2 r67 = __floats2half2_rn(v6, v7);
    raw = make_uint4(*reinterpret_cast<const uint32_t*>(&r01),
                     *reinterpret_cast<const uint32_t*>(&r23),
                     *reinterpret_cast<const uint32_t*>(&r45),
                     *reinterpret_cast<const uint32_t*>(&r67));
  }
  *reinterpret_cast<uint4*>(q_out + dst_off) = raw;
}

template <bool kUnrotateH8 = false>
__global__ __launch_bounds__(256, 4) void sm75_d256_splitk_combine_kernel(
    const float* __restrict__ o_partial, const float* __restrict__ m_partial,
    const float* __restrict__ l_partial, __half* __restrict__ output,
    int32_t m_rows, int32_t split_k, int32_t gqa_ratio, int32_t kv_head,
    int32_t num_q_heads, int32_t num_kv_heads) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= m_rows) return;

  float m_max = -FLT_MAX;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * m_rows + row;
    if (__ldg(l_partial + idx) > 0.0f) {
      m_max = fmaxf(m_max, __ldg(m_partial + idx));
    }
  }

  float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float l_sum = 0.0f;

  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * m_rows + row;
    const float l_s = __ldg(l_partial + idx);
    if (l_s > 0.0f) {
      const float m_s = __ldg(m_partial + idx);
      const float w = (m_s == m_max) ? 1.0f : fast_exp2(m_s - m_max);
      l_sum = fmaf(l_s, w, l_sum);
      const int64_t off = (idx << 8) + (lane << 3);
      const float4 o0 =
          __ldcs(reinterpret_cast<const float4*>(o_partial + off + 0));
      const float4 o1 =
          __ldcs(reinterpret_cast<const float4*>(o_partial + off + 4));
      acc0.x = fmaf(o0.x, w, acc0.x);
      acc0.y = fmaf(o0.y, w, acc0.y);
      acc0.z = fmaf(o0.z, w, acc0.z);
      acc0.w = fmaf(o0.w, w, acc0.w);
      acc1.x = fmaf(o1.x, w, acc1.x);
      acc1.y = fmaf(o1.y, w, acc1.y);
      acc1.z = fmaf(o1.z, w, acc1.z);
      acc1.w = fmaf(o1.w, w, acc1.w);
    }
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  if constexpr (kUnrotateH8) {
    onecat::tq4::h8_reg_norm(acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y,
                             acc1.z, acc1.w);
  }
  int64_t dst_row = static_cast<int64_t>(row);
  if (num_kv_heads > 1) {
    const int32_t tok = row / gqa_ratio;
    const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
    dst_row = static_cast<int64_t>(tok) * num_q_heads + qh;
  }

  const half2 h01 = __floats2half2_rn(acc0.x * inv_l, acc0.y * inv_l);
  const half2 h23 = __floats2half2_rn(acc0.z * inv_l, acc0.w * inv_l);
  const half2 h45 = __floats2half2_rn(acc1.x * inv_l, acc1.y * inv_l);
  const half2 h67 = __floats2half2_rn(acc1.z * inv_l, acc1.w * inv_l);
  v37_store_half8_u4(output + (dst_row << 8) + (lane << 3),
                     make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                                *reinterpret_cast<const uint32_t*>(&h23),
                                *reinterpret_cast<const uint32_t*>(&h45),
                                *reinterpret_cast<const uint32_t*>(&h67)));
}

// O tiles of row block 1 that wait in shared memory while S is live: 12..15 always, FP16 (whose
// K/V fragments are twice as wide) also 9..11.
constexpr int kStashO32 = 12;
constexpr int kStashO33 = 14;
constexpr int kStashO31 = 10;
constexpr int kStashTail = 9;

__device__ __forceinline__ void v37_stash_pair(float dst[8][256], const float (&a)[4],
                                               const float (&b)[4], int32_t tid) {
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    dst[e][tid] = a[e];
    dst[e + 4][tid] = b[e];
  }
}

__device__ __forceinline__ void v37_unstash_pair(const float src[8][256], float (&a)[4],
                                                 float (&b)[4], int32_t tid) {
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    a[e] = src[e][tid];
    b[e] = src[e + 4][tid];
  }
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 1) void sm75_d256_prefill_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, float* __restrict__ o_partial,
    float* __restrict__ m_partial, float* __restrict__ l_partial, int32_t m_rows,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_kv_heads,
    int32_t max_blocks_per_seq, int32_t block_size_shift, int32_t split_k,
    float scale_log2, bool is_causal) {
  using Kv = V37Kv<kCodec>;
  using KvStorage = typename Kv::Storage;
  using KvRaw = typename Kv::Raw;
  constexpr bool kFp16 = Kv::kFp16;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<V37Fa2D256Smem*>(raw_smem);

  // The highest m_tile first: the longest causal CTAs start in wave 1.
  const int32_t m_tile =
      static_cast<int32_t>(gridDim.x) - 1 - static_cast<int32_t>(blockIdx.x);
  const int32_t m_base_init = m_tile << 7;
  if (m_base_init >= m_rows) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = wid >> 1;
  const int32_t nw = wid & 1;

  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int32_t akv = __ldg(seq_lens + 0);
  const int32_t q_len = __ldg(query_start_loc + 1) - __ldg(query_start_loc + 0);
  v37_init_cta(sm, tid, m_base_init, akv, max(0, akv - q_len), block_table, m_rows,
               gqa_ratio, kv_head, num_kv_heads, max_blocks_per_seq, block_size_shift,
               is_causal);
  __syncthreads();

  // Same split boundaries in every m_tile: the CTAs of a wave read the same KV tile at the
  // same time and share it in L2.
  if (tid == 0) sm.meta[1] = sm.row_kv_hi[0];
  const int32_t active_tiles =
      (sm.row_kv_hi[min(127, m_rows - 1 - m_base_init)] + 127) >> 7;
  const int32_t tiles_per_split = (((akv + 127) >> 7) + split_k - 1) / split_k;
  const int32_t t_beg = split_id * tiles_per_split;
  const int32_t t_end = min(active_tiles, t_beg + tiles_per_split);
  const int64_t partial_row = static_cast<int64_t>(split_id) * m_rows + m_base_init + tid;
  if (t_beg >= t_end) {
    if (tid < 128 && m_base_init + tid < m_rows) {
      m_partial[partial_row] = -FLT_MAX;
      l_partial[partial_row] = 0.0f;
    }
    return;
  }

  v37_resolve_kv_tile<kCodec>(sm, tid, t_beg, block_table, k_scales, v_scales,
                              scale_log2);

  float o[2][16][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;

  auto stash_o = [&]() {
    if constexpr (kFp16) {
#pragma unroll
      for (int e = 0; e < 4; ++e) sm.extra.o30_tail[e][tid] = o[1][kStashTail][e];
      v37_stash_pair(sm.v_u.s.o31, o[1][kStashO31], o[1][kStashO31 + 1], tid);
    }
    v37_stash_pair(sm.o32, o[1][kStashO32], o[1][kStashO32 + 1], tid);
    v37_stash_pair(sm.v_u.s.o33, o[1][kStashO33], o[1][kStashO33 + 1], tid);
  };
  stash_o();

  // Global loads: thread tid fetches 16 B of rows r_ld and r_ld + 64.
  const int32_t r_ld = tid >> 2;
  const int32_t c8_ld = tid & 3;
  const int32_t s_wr_off = (r_ld << 5) | (v37_swizzle_p8_32(r_ld, c8_ld) << 3);
  const __half* gq_base =
      q + (static_cast<int64_t>(m_base_init + r_ld) << 8) + (c8_ld << 3);
  // ldmatrix rows: lane i addresses row i of the warp's 32 query rows / 2 x 32 key rows.
  const int32_t r_a = (mw << 5) + lane;
  const int32_t r_b = (nw << 6) + lane;
  const int32_t m_a = v37_swizzle_p8_32(r_a, 0);
  const int32_t m_b = v37_swizzle_p8_32(r_b, 0);
  // Accumulator fragments: rows r_s + 16i (+8), key columns c_s + 8j (+1).
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r_s = (mw << 5) + g;
  const int32_t c_s = (nw << 6) + (t << 1);
  const uint32_t tq4_lut = Kv::lut(lane);

  __syncthreads();

#pragma unroll 1
  for (int32_t kv_t = t_beg; kv_t < t_end; ++kv_t) {
    // ---- PHASE 1: QK^T (128x128x256, paged K via __ldcg) ----
    const __half* gq = gq_base;
    const KvStorage* gk0 = static_cast<const KvStorage*>(k_cache) +
                           (static_cast<int64_t>(sm.kv_sh[r_ld]) << Kv::kRowShift) +
                           (c8_ld << Kv::kColShift);
    const KvStorage* gk1 = static_cast<const KvStorage*>(k_cache) +
                           (static_cast<int64_t>(sm.kv_sh[r_ld + 64]) << Kv::kRowShift) +
                           (c8_ld << Kv::kColShift);
    auto store_q = [&](int32_t buf, uint4 lo, uint4 hi) {
      *reinterpret_cast<uint4*>(&sm.u.qk.q[buf][0][0] + s_wr_off) = lo;
      *reinterpret_cast<uint4*>(&sm.u.qk.q[buf][0][0] + s_wr_off + 2048) = hi;
    };
    auto store_k = [&](int32_t buf, KvRaw lo, KvRaw hi) {
      *reinterpret_cast<uint4*>(&sm.u.qk.k[buf][0][0] + s_wr_off) =
          Kv::unpack(lo, tq4_lut);
      *reinterpret_cast<uint4*>(&sm.u.qk.k[buf][0][0] + s_wr_off + 2048) =
          Kv::unpack(hi, tq4_lut);
    };
    auto load_a = [&](uint32_t (&a)[4], int32_t buf, int32_t c8) {
      load_x4(a, &sm.u.qk.q[buf][r_a][(c8 ^ m_a) << 3]);
    };
    auto load_b = [&](uint32_t (&b)[2][4], int32_t buf, int32_t c8) {
      load_x4(b[0], &sm.u.qk.k[buf][r_b][(c8 ^ m_b) << 3]);
      load_x4(b[1], &sm.u.qk.k[buf][r_b + 32][(c8 ^ m_b) << 3]);
    };

    store_q(0, __ldg(reinterpret_cast<const uint4*>(gq)),
            __ldg(reinterpret_cast<const uint4*>(gq + 16384)));
    store_k(0, Kv::load(gk0), Kv::load(gk1));
    __syncthreads();

    float s[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) s[i][j][e] = 0.0f;

    uint32_t a[4], b[2][4];
    load_a(a, 0, 0);
    load_b(b, 0, 0);

#pragma unroll 1
    for (int32_t k_step = 0; k_step < 8; ++k_step) {
      const int32_t cur = k_step & 1;
      const int32_t nxt = cur ^ 1;
      uint4 pq0, pq1;
      KvRaw pk0, pk1;
      if (k_step < 7) {
        gk0 += Kv::kStepInc;
        gk1 += Kv::kStepInc;
        pk0 = Kv::load(gk0);
        pk1 = Kv::load(gk1);
      }
#pragma unroll
      for (int32_t c8 = 0; c8 < 4; ++c8) {
        // Q follows at c8 == 3 for every codec, once FP16 K has left its registers.
        if (c8 == 3 && k_step < 7) {
          if constexpr (kFp16) store_k(nxt, pk0, pk1);
          gq += 32;
          pq0 = __ldg(reinterpret_cast<const uint4*>(gq));
          pq1 = __ldg(reinterpret_cast<const uint4*>(gq + 16384));
        }
        uint32_t a_next[4];
        if (c8 < 3) load_a(a_next, cur, c8 + 1);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 8; ++j)
            mma_tile(s[i][j], a[2 * i], a[2 * i + 1], b[j >> 2][j & 3]);
        if (c8 < 3) {
#pragma unroll
          for (int e = 0; e < 4; ++e) a[e] = a_next[e];
          load_b(b, cur, c8 + 1);
        }
      }
      if (k_step < 7) {
        store_q(nxt, pq0, pq1);
        if constexpr (!kFp16) store_k(nxt, pk0, pk1);
        __syncthreads();
        load_a(a, nxt, 0);
        load_b(b, nxt, 0);
      }
    }

    // ---- PHASE 2: Online softmax + causal mask + V[0] preload ----
    // 16 B column c8 of V row k sits at c8 ^ (k & 7): the eight rows of an 8x8 ldmatrix
    // then come from eight different 16-byte bank groups.
    const int32_t sv_wr_off = (wid << 8) | ((lane ^ wid) << 3);
    const KvStorage* v_base =
        static_cast<const KvStorage*>(v_cache) + (lane << Kv::kColShift);
    auto load_v = [&](int32_t slot_head) {
      return Kv::load(v_base + (static_cast<int64_t>(slot_head) << Kv::kRowShift));
    };
    auto store_v = [&](int32_t buf, KvRaw lo, KvRaw hi) {
      *reinterpret_cast<uint4*>(&sm.v_u.v[buf][0][0] + sv_wr_off) =
          Kv::unpack(lo, tq4_lut);
      *reinterpret_cast<uint4*>(&sm.v_u.v[buf][0][0] + sv_wr_off + 2048) =
          Kv::unpack(hi, tq4_lut);
    };

    // V[0] global load now, so that it overlaps with scale, mask and max.
    KvRaw pv0 = load_v(sm.kv_sh[wid]);
    KvRaw pv1 = load_v(sm.kv_sh[wid + 8]);

    // INT8/FP8/TQ4: per-key (k_scale * codec factor * scale_log2) in FP32.
    if constexpr (!kFp16) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 sc =
            *reinterpret_cast<const float2*>(&sm.extra.sc.k_sc[c_s + 8 * j]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          s[i][j][0] *= sc.x;
          s[i][j][1] *= sc.y;
          s[i][j][2] *= sc.x;
          s[i][j][3] *= sc.y;
        }
      }
    }

    // Causal and length mask, only on boundary/diagonal tiles.
    const int32_t kv_base = kv_t << 7;
    if (kv_base + 128 > sm.meta[1]) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t hi0 = sm.row_kv_hi[r_s + 16 * i];
        const int32_t hi1 = sm.row_kv_hi[r_s + 16 * i + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int32_t key = kv_base + c_s + 8 * j;
          if (key >= hi0) s[i][j][0] = -1e30f;
          if (key + 1 >= hi0) s[i][j][1] = -1e30f;
          if (key >= hi1) s[i][j][2] = -1e30f;
          if (key + 1 >= hi1) s[i][j][3] = -1e30f;
        }
      }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m = fmaxf(s[i][0][2 * h], s[i][0][2 * h + 1]);
#pragma unroll
        for (int j = 1; j < 8; ++j)
          m = fmaxf(m, fmaxf(s[i][j][2 * h], s[i][j][2 * h + 1]));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        if (t == 0) {
          sm.ml.m_tile[r_s + 16 * i + 8 * h][nw] = kFp16 ? m * scale_log2 : m;
        }
      }

    if constexpr (kFp16) {
      v37_unstash_pair(sm.v_u.s.o31, o[1][kStashO31], o[1][kStashO31 + 1], tid);
      __syncthreads();
      store_v(0, pv0, pv1);
    } else {
      __syncthreads();
    }

    if (tid < 128) {
      const float2 mv = *reinterpret_cast<const float2*>(&sm.ml.m_tile[tid][0]);
      const float tile_max = fmaxf(mv.x, mv.y);
      const float old_max = sm.m_cur[tid];
      const bool has_prev = sm.l_cur[tid] > 0.0f;
      float alpha = 1.0f;
      if (tile_max > -1e25f) {
        const float new_max = has_prev ? fmaxf(old_max, tile_max) : tile_max;
        sm.m_cur[tid] = new_max;
        if (has_prev && new_max > old_max) alpha = fast_exp2(old_max - new_max);
      }
      sm.alpha[tid] = alpha;
    }
    __syncthreads();

    auto exp_logit = [&](float x, float neg_max) -> float {
      return fast_exp2(kFp16 ? fmaf(x, scale_log2, neg_max) : x + neg_max);
    };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (i == 1) {
        if constexpr (kFp16) {
#pragma unroll
          for (int e = 0; e < 4; ++e) o[1][kStashTail][e] = sm.extra.o30_tail[e][tid];
        }
        v37_unstash_pair(sm.o32, o[1][kStashO32], o[1][kStashO32 + 1], tid);
        v37_unstash_pair(sm.v_u.s.o33, o[1][kStashO33], o[1][kStashO33 + 1], tid);
      }
      const int32_t r0 = r_s + 16 * i;
      const int32_t r1 = r0 + 8;
      const float al0 = sm.alpha[r0], al1 = sm.alpha[r1];
      if (al0 != 1.0f || al1 != 1.0f) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[i][j][0] *= al0;
          o[i][j][1] *= al0;
          o[i][j][2] *= al1;
          o[i][j][3] *= al1;
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int32_t r = r0 + 8 * h;
        const float neg_max = -sm.m_cur[r];
        const int32_t sw = v37_swizzle_p128_mask(r) << 3;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float e0 = exp_logit(s[i][j][2 * h], neg_max);
          float e1 = exp_logit(s[i][j][2 * h + 1], neg_max);
          sum += e0 + e1;
          if constexpr (!kFp16) {
            // The per-key V scale goes into P, so V unpacks without a multiplication.
            const float2 vs =
                *reinterpret_cast<const float2*>(&sm.extra.sc.v_sc[c_s + 8 * j]);
            e0 *= vs.x;
            e1 *= vs.y;
          }
          *reinterpret_cast<half2*>(&sm.u.p[r][(c_s + 8 * j) ^ sw]) =
              __floats2half2_rn(e0, e1);
        }
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
        if (t == 0) sm.ml.l_tile[r][nw] = sum;
      }
    }
    if constexpr (!kFp16) store_v(0, pv0, pv1);
    __syncthreads();

    if (tid < 128) {
      const float2 lv = *reinterpret_cast<const float2*>(&sm.ml.l_tile[tid][0]);
      sm.l_cur[tid] = fmaf(sm.l_cur[tid], sm.alpha[tid], lv.x + lv.y);
    }

    // ---- PHASE 3: PV (128x256x128, 16 keys per buffer) ----
    const int32_t m_p = v37_swizzle_p128_mask(r_a);
    auto load_p = [&](uint32_t (&p)[4], int32_t c8) {
      load_x4(p, &sm.u.p[r_a][(c8 ^ m_p) << 3]);
    };
    // Four of the warp's 16 V column tiles (from 4 * grp), keys 8 * half .. + 7 of a buffer.
    const int32_t v_row = lane & 7;
    const int32_t v_col = (nw << 4) + (lane >> 3);
    auto load_v_frag = [&](uint32_t (&v)[4], int32_t buf, int32_t half, int32_t grp) {
      load_x4_trans(
          v, &sm.v_u.v[buf][(half << 3) + v_row][((v_col + 4 * grp) ^ v_row) << 3]);
    };

    uint32_t p[4], v[4][4];
    load_p(p, 0);
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) load_v_frag(v[grp], 0, 0, grp);

    // Slot heads one buffer ahead, so that the V load starts at the loop top.
    int32_t nsh0 = sm.kv_sh[16 + wid];
    int32_t nsh1 = sm.kv_sh[24 + wid];

#pragma unroll 1
    for (int32_t kb = 0; kb < 8; ++kb) {
      const int32_t cur = kb & 1;
      const int32_t nxt = cur ^ 1;
      if (kb < 7) {
        pv0 = load_v(nsh0);
        pv1 = load_v(nsh1);
        if (kb < 6) {
          nsh0 = sm.kv_sh[((kb + 2) << 4) + wid];
          nsh1 = sm.kv_sh[((kb + 2) << 4) + wid + 8];
        } else {
          // Every warp read its last kv_sh entries before the barrier of kb == 5, so the next
          // tile's slot heads can replace them here.
          if (kv_t + 1 < t_end) {
            v37_resolve_kv_tile<kCodec>(sm, tid, kv_t + 1, block_table, k_scales,
                                        v_scales, scale_log2);
          }
        }
      }
#pragma unroll
      for (int32_t half = 0; half < 2; ++half) {
        uint32_t p_next[4];
        if (half == 0 || kb < 7) load_p(p_next, 2 * kb + half + 1);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            mma_tile(o[0][4 * grp + j], p[0], p[1], v[grp][j]);
            mma_tile(o[1][4 * grp + j], p[2], p[3], v[grp][j]);
          }
          if (half == 0) load_v_frag(v[grp], cur, 1, grp);
        }
        if (half == 0 || kb < 7) {
#pragma unroll
          for (int e = 0; e < 4; ++e) p[e] = p_next[e];
        }
        if (half == 1 && kb < 7) {
          store_v(nxt, pv0, pv1);
          __syncthreads();
#pragma unroll
          for (int grp = 0; grp < 4; ++grp) load_v_frag(v[grp], nxt, 0, grp);
        }
      }
    }
    __syncthreads();
    stash_o();
  }

  // ---- Epilogue: partial FP32 (O, m, l), once per CTA ----
  if (tid < 128 && m_base_init + tid < m_rows) {
    m_partial[partial_row] = sm.m_cur[tid];
    l_partial[partial_row] = sm.l_cur[tid];
  }
  if constexpr (kFp16) {
#pragma unroll
    for (int e = 0; e < 4; ++e) o[1][kStashTail][e] = sm.extra.o30_tail[e][tid];
    v37_unstash_pair(sm.v_u.s.o31, o[1][kStashO31], o[1][kStashO31 + 1], tid);
  }
  v37_unstash_pair(sm.o32, o[1][kStashO32], o[1][kStashO32 + 1], tid);
  v37_unstash_pair(sm.v_u.s.o33, o[1][kStashO33], o[1][kStashO33 + 1], tid);
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    if (pass > 0) __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float(&f)[4] = o[pass >> 1][j];
      const int h = 2 * (pass & 1);
      *reinterpret_cast<float2*>(
          &sm.u.o[(mw << 3) + g][(nw << 7) + 8 * j + 2 * t]) = make_float2(f[h], f[h + 1]);
    }
    __syncthreads();
    v37_flush_o(sm, tid, 8 * pass, m_base_init, m_rows, split_id, o_partial);
  }
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_stage(const OnecatPagedAttnDesc& desc,
                          const PrefillStage& stage,
                          cudaStream_t stream) {
  static FuncAttrOnce smem_attr;
  static FuncAttrOnce carveout_attr;
  constexpr const char* kOp = "onecat_paged_attention(prefill_d256_grouped_sm75)";
  constexpr int kSmemBytes = static_cast<int>(sizeof(V37Fa2D256Smem));
  const void* kernel =
      reinterpret_cast<const void*>(sm75_d256_prefill_kernel<kCodec>);
  int device = 0;
  OnecatStatus st = onecat::detail::check_cuda(cudaGetDevice(&device), kOp);
  if (st != ONECAT_OK) return st;
  st = smem_attr.ensure(kernel, device, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes,
                        kOp);
  if (st != ONECAT_OK) return st;
  st = carveout_attr.ensure(kernel, device, cudaFuncAttributePreferredSharedMemoryCarveout, 50,
                            kOp);
  if (st != ONECAT_OK) return st;

  constexpr float kLog2E = 1.44269504088896340736f;
  const dim3 grid(static_cast<unsigned int>(stage.m_tiles),
                  static_cast<unsigned int>(stage.split_k));
  sm75_d256_prefill_kernel<kCodec><<<grid, 256, kSmemBytes, stream>>>(
      stage.q, desc.k_cache, desc.v_cache, static_cast<const float*>(desc.k_scales),
      static_cast<const float*>(desc.v_scales), desc.block_table, desc.seq_lens,
      desc.query_start_loc, stage.o_partial, stage.m_partial, stage.l_partial,
      stage.m_rows, desc.num_q_heads / desc.num_kv_heads, stage.kv_head,
      desc.num_kv_heads, desc.max_blocks_per_seq, compute_pow2_shift(desc.block_size),
      stage.split_k, desc.softmax_scale * kLog2E, desc.is_causal);
  return onecat::detail::check_cuda(cudaGetLastError(), kOp);
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_grouped_impl(const OnecatPagedAttnDesc* desc, cudaStream_t cu_stream,
                                 bool& ran) {
  ran = false;
  // The shape was checked by grouped_d256_serves; a workspace too small for the call ends below.
  if (desc->workspace == nullptr) return ONECAT_OK;

  const int32_t q_len = desc->num_tokens;
  const int32_t kv_len = desc->max_kv_len;
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t m_rows = q_len * gqa_ratio;

  const auto align256 = [](size_t n) -> size_t {
    return (n + 255u) & ~static_cast<size_t>(255u);
  };
  const int32_t m_rows_padded = (m_rows + 127) & ~127;
  const bool need_extract_q =
      (desc->num_kv_heads > 1) || ((m_rows & 127) != 0) ||
      (kCodec == ONECAT_KV_TQ4_NC) ||
      ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u);
  const size_t q_h_bytes =
      need_extract_q
          ? align256(static_cast<size_t>(m_rows_padded) * 256u * 2u)
          : 0u;
  if (q_h_bytes >= desc->workspace_bytes) return ONECAT_OK;

  const size_t rem_ws = desc->workspace_bytes - q_h_bytes;
  const size_t per_split_o =
      align256(static_cast<size_t>(m_rows) * 256u * sizeof(float));
  const size_t per_split_vec =
      align256(static_cast<size_t>(m_rows) * sizeof(float));
  const size_t per_split_bytes = per_split_o + 2u * per_split_vec;
  const int32_t max_ws_splits = static_cast<int32_t>(rem_ws / per_split_bytes);
  if (max_ws_splits < 1) return ONECAT_OK;

  // Choose split_k by the time the grid takes on the SMs of this stream (a
  // prefill lane runs on a part of the device), keeping >= 8 KV tiles per split.
  const int32_t m_tiles = m_rows_padded >> 7;
  const int32_t kv_tiles = (kv_len + 127) >> 7;
  const int32_t max_kv_splits = std::max<int32_t>(1, kv_tiles / 8);
  const int32_t max_sk = std::min<int32_t>({max_ws_splits, max_kv_splits, 8});

  OnecatStatus st = ONECAT_OK;
  int32_t split_k = 1;
  if (max_sk > 1) {
    int device = 0;
    st = onecat::detail::check_cuda(cudaGetDevice(&device),
                                    "onecat_paged_attention(prefill_d256_grouped_sm75)");
    if (st != ONECAT_OK) return st;
    int32_t sms = 0;
    st = onecat::comm::query_stream_sm_count(device, cu_stream, &sms);
    if (st != ONECAT_OK) return st;
    split_k = onecat::paged_attn_detail::v37_prefill_splits_of_launch(
        q_len, kv_len, gqa_ratio, desc->is_causal, max_sk, sms);
  }

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  size_t off = 0u;
  auto alloc_ws = [&](size_t bytes) -> uint8_t* {
    uint8_t* p = ws + off;
    off += bytes;
    return p;
  };

  __half* q_h_buf = (q_h_bytes > 0u)
                        ? reinterpret_cast<__half*>(alloc_ws(q_h_bytes))
                        : nullptr;
  const size_t total_o_bytes = align256(static_cast<size_t>(split_k) *
                                        static_cast<size_t>(m_rows) * 256u *
                                        sizeof(float));
  const size_t total_vec_bytes = align256(static_cast<size_t>(split_k) *
                                          static_cast<size_t>(m_rows) *
                                          sizeof(float));
  float* o_partial = reinterpret_cast<float*>(alloc_ws(total_o_bytes));
  float* m_partial = reinterpret_cast<float*>(alloc_ws(total_vec_bytes));
  float* l_partial = reinterpret_cast<float*>(alloc_ws(total_vec_bytes));

  const unsigned int extract_grid =
      static_cast<unsigned int>((m_rows_padded + 7) / 8);
  const unsigned int comb_grid = static_cast<unsigned int>((m_rows + 7) / 8);

  for (int32_t kv_head = 0; kv_head < desc->num_kv_heads; ++kv_head) {
    const __half* q_ptr = static_cast<const __half*>(desc->q);
    if (need_extract_q) {
      sm75_d256_extract_q_head_kernel<kCodec == ONECAT_KV_TQ4_NC>
          <<<extract_grid, 256, 0, cu_stream>>>(
              static_cast<const __half*>(desc->q), q_h_buf, q_len, gqa_ratio,
              kv_head, desc->num_q_heads, m_rows_padded);
      q_ptr = q_h_buf;
    }

    st = launch_stage<kCodec>(
        *desc, {q_ptr, o_partial, m_partial, l_partial, m_rows, m_tiles, split_k, kv_head},
        cu_stream);
    if (st != ONECAT_OK) return st;

    sm75_d256_splitk_combine_kernel<kCodec == ONECAT_KV_TQ4_NC>
        <<<comb_grid, 256, 0, cu_stream>>>(
            o_partial, m_partial, l_partial, static_cast<__half*>(desc->output),
            m_rows, split_k, gqa_ratio, kv_head, desc->num_q_heads,
            desc->num_kv_heads);
  }

  st = onecat::detail::check_cuda(cudaGetLastError(),
                                  "onecat_paged_attention(prefill_d256_grouped_sm75)");
  if (st != ONECAT_OK) return st;
  ran = true;
  return ONECAT_OK;
}

// The shapes on which this path is measured faster than the general prefill (RTX 8000).
bool grouped_d256_serves(const OnecatPagedAttnDesc& d) {
  if (d.head_dim != 256 || d.block_size != 16 || d.num_seqs != 1 ||
      d.sliding_window > 0 || !d.is_causal || d.num_kv_heads <= 0 ||
      d.num_q_heads % d.num_kv_heads != 0) {
    return false;
  }
  const int32_t gqa_ratio = d.num_q_heads / d.num_kv_heads;
  const int32_t q = d.max_q_len;
  const int32_t kv = d.max_kv_len;
  return (gqa_ratio == 6 || gqa_ratio == 8) && d.num_tokens == q && kv >= q &&
         ((q >= 256 && kv >= 4096) || (q >= 512 && kv >= 2048));
}

}  // namespace

namespace onecat::sm75::attn_detail {

OnecatStatus launch_flash_prefill_d256_grouped_sm75(const OnecatPagedAttnDesc* desc,
                                                    cudaStream_t cu_stream, bool& ran) {
  ran = false;
  if (!grouped_d256_serves(*desc)) return ONECAT_OK;
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_grouped_impl<ONECAT_KV_FP16>(desc, cu_stream, ran);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_grouped_impl<ONECAT_KV_INT8_PER_TOKEN_HEAD>(desc, cu_stream, ran);
    case ONECAT_KV_FP8_E4M3:
      return launch_grouped_impl<ONECAT_KV_FP8_E4M3>(desc, cu_stream, ran);
    case ONECAT_KV_TQ4_NC:
      return launch_grouped_impl<ONECAT_KV_TQ4_NC>(desc, cu_stream, ran);
    default:
      return ONECAT_OK;
  }
}

}  // namespace onecat::sm75::attn_detail

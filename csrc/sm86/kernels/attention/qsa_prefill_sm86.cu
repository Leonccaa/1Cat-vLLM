// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM86 QSA Sparse Prefill Union (D=256, Page-16):
//   - Groups 16 query tokens x 4 GQA heads = 64 Q rows per CTA (up to 64x less KV)
//   - Page-16 hash union plan -> BN=64 (4 pages) tiles
//   - 16 warps (4 M-warps x 4 D-warps, O=32 regs/warp), XOR-swizzled SMEM,
//     cp.async.cg + ldmatrix.x4 / ldmatrix.x4.trans + mma.m16n8k16
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_attention.h"

#include "kernels/common/sm86_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm86::qsa_detail {

namespace {

using onecat::sm86::ceil_div;
using onecat::sm86::check_kernel_launch;
using onecat::sm86::cp_async16_cg_zfill;
using onecat::sm86::cp_async_commit;
using onecat::sm86::cp_async_wait;
using onecat::sm86::ldmatrix_x4;
using onecat::sm86::mma_m16n8k16_f16;
using onecat::sm86::smem_u32_addr;

static constexpr int32_t kQsaUnionHashCap = 4096;
static constexpr int32_t kQsaUnionHashMask = kQsaUnionHashCap - 1;
static constexpr float kNegInf = -1e38f;
static constexpr float kLog2E = 1.4426950408889634074f;

template <int kVecs>
static __device__ __forceinline__ int swiz8(int row, int c8) {
  return row * kVecs + (c8 ^ (row & 7));
}

static __device__ __forceinline__ half apply_qsa_gate(float val, half g_raw) {
  const float g = __half2float(g_raw);
  const float v_h = __half2float(__float2half_rn(val));
  return __float2half_rn(v_h / (1.0f + __expf(-g)));
}

__global__ __launch_bounds__(256, 2) void qsa_page16_union_plan_sm86_kernel(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    int32_t* __restrict__ group_phys, int32_t* __restrict__ group_lp,
    uint16_t* __restrict__ group_qmask, int32_t* __restrict__ group_num_pages,
    int32_t num_seqs, int32_t num_tokens, int32_t topk_num_pages,
    int32_t max_blocks_per_seq, int32_t max_union_pages) {
  constexpr unsigned long long kEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
  __shared__ unsigned long long s_keys[kQsaUnionHashCap];
  __shared__ uint32_t s_masks[kQsaUnionHashCap / 2];
  __shared__ uint32_t s_count;

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t q_tok_base = group_idx * 16;
  const int32_t q_cnt = min(16, num_tokens - q_tok_base);
  if (q_cnt <= 0) {
    if (tid == 0) group_num_pages[group_idx] = 0;
    return;
  }

#pragma unroll 4
  for (int32_t i = tid; i < kQsaUnionHashCap; i += 256) s_keys[i] = kEmptyKey;
#pragma unroll 4
  for (int32_t i = tid; i < kQsaUnionHashCap / 2; i += 256) s_masks[i] = 0u;
  if (tid == 0) s_count = 0u;
  __syncthreads();

  const int32_t total_pairs = q_cnt * topk_num_pages;
  for (int32_t idx = tid; idx < total_pairs; idx += 256) {
    const int32_t ql = idx / topk_num_pages;
    const int32_t p = idx - ql * topk_num_pages;
    const int32_t tok = q_tok_base + ql;
    const int32_t seq = __ldg(token_to_seq + tok);
    if (seq < 0 || seq >= num_seqs) continue;
    const int32_t seq_len = __ldg(seq_lens + seq);
    const int32_t q_pos = (query_positions != nullptr)
                              ? __ldg(query_positions + tok)
                              : (seq_len - 1);
    const int32_t max_valid = (q_pos + 1 < seq_len) ? (q_pos + 1) : seq_len;
    if (max_valid <= 0) continue;
    const int32_t logical_page =
        __ldg(topk_pages + static_cast<int64_t>(tok) * topk_num_pages + p);
    if (logical_page < 0 || logical_page >= max_blocks_per_seq ||
        (logical_page << 4) >= max_valid) {
      continue;
    }
    const int32_t phys_block = __ldg(
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq +
        logical_page);
    if (phys_block < 0) continue;

    const unsigned long long key =
        (static_cast<unsigned long long>(static_cast<uint32_t>(phys_block))
         << 32) |
        static_cast<unsigned long long>(static_cast<uint32_t>(logical_page));
    uint32_t slot =
        (static_cast<uint32_t>(phys_block) * 2654435761u ^
         static_cast<uint32_t>(logical_page) * 2246822519u) &
        static_cast<uint32_t>(kQsaUnionHashMask);
    for (int32_t probe = 0; probe < kQsaUnionHashCap; ++probe) {
      const unsigned long long cur = s_keys[slot];
      if (cur == key) {
        atomicOr(&s_masks[slot >> 1],
                 (1u << static_cast<uint32_t>(ql)) << ((slot & 1u) << 4));
        break;
      }
      if (cur == kEmptyKey) {
        const unsigned long long prev = atomicCAS(&s_keys[slot], kEmptyKey, key);
        if (prev == kEmptyKey || prev == key) {
          atomicOr(&s_masks[slot >> 1],
                   (1u << static_cast<uint32_t>(ql)) << ((slot & 1u) << 4));
          break;
        }
      }
      slot = (slot + 1u) & static_cast<uint32_t>(kQsaUnionHashMask);
    }
  }
  __syncthreads();

  int32_t* out_phys =
      group_phys + static_cast<int64_t>(group_idx) * max_union_pages;
  int32_t* out_lp =
      group_lp + static_cast<int64_t>(group_idx) * max_union_pages;
  uint16_t* out_qmask =
      group_qmask + static_cast<int64_t>(group_idx) * max_union_pages;

  for (int32_t i = tid; i < kQsaUnionHashCap; i += 256) {
    const unsigned long long k = s_keys[i];
    const bool active = (k != kEmptyKey);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, active);
    if (ballot != 0u) {
      uint32_t base = 0u;
      if (lane == 0) {
        base = atomicAdd(&s_count, static_cast<uint32_t>(__popc(ballot)));
      }
      base = __shfl_sync(0xFFFFFFFFu, base, 0);
      if (active) {
        const uint32_t dst =
            base + static_cast<uint32_t>(__popc(
                       ballot & ((1u << static_cast<uint32_t>(lane)) - 1u)));
        if (static_cast<int32_t>(dst) < max_union_pages) {
          out_phys[dst] = static_cast<int32_t>(k >> 32);
          out_lp[dst] = static_cast<int32_t>(k & 0xFFFFFFFFULL);
          out_qmask[dst] = static_cast<uint16_t>(
              (s_masks[i >> 1] >> ((i & 1) << 4)) & 0xFFFFu);
        }
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int32_t cnt = static_cast<int32_t>(s_count);
    group_num_pages[group_idx] = (cnt < max_union_pages) ? cnt : max_union_pages;
  }
}

struct __align__(16) SmemQsaBn64Sm86 {
  uint4 s_q[64 * 32];     // 32,768 B (64 Q rows x 256 halfs, XOR-swizzled)
  union {
    uint4 s_kv[64 * 32];  // 32,768 B (64 KV rows x 256 halfs, XOR-swizzled)
    struct {
      float s_part2[64 * 64];  // 16,384 B (dw=2 partial S)
      float s_part3[64 * 64];  // 16,384 B (dw=3 partial S)
    } s_hi;
  };
  float s_part1[64 * 64]; // 16,384 B (dw=1 partial S)
  uint4 s_p[64 * 8];      //  8,192 B (64 x 64 FP16 P, XOR-swizzled)
  float s_so[64];         //    256 B
  float s_invl[64];       //    256 B
  int32_t s_qlim[16];     //     64 B
  int32_t s_pb[4];        //     16 B
  int32_t s_lp[4];        //     16 B
  uint16_t s_qmask[4];    //      8 B
};  // ~90,960 B <= 100 KiB SM86 dynamic SMEM

__global__ __launch_bounds__(512, 1) void qsa_page16_union_bn64_d256_sm86_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const half* __restrict__ q_gate,
    half* __restrict__ output, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ group_phys,
    const int32_t* __restrict__ group_lp,
    const uint16_t* __restrict__ group_qmask,
    const int32_t* __restrict__ group_num_pages, int32_t num_seqs,
    int32_t num_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t max_union_pages, float log2_scale) {
  constexpr int kThreads = 512;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<SmemQsaBn64Sm86*>(smem_raw);

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t group_linear = static_cast<int32_t>(blockIdx.y);
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> 2;
  const int32_t kvh = group_linear / groups_per_kv;
  const int32_t sub_group = group_linear - kvh * groups_per_kv;
  const int32_t q_head_base = kvh * gqa_ratio + sub_group * 4;
  const int32_t q_tok_base = group_idx * 16;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;   // 0..15
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 2;    // 0..3 (16 Q rows = 4 tok x 4 heads)
  const int32_t dw = warp & 3;     // 0..3 (64 D cols each)
  const int32_t d_slice0 = dw * 64;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  if (tid < 16) {
    const int32_t tok = q_tok_base + tid;
    int32_t lim = 0;
    if (tok < num_tokens) {
      const int32_t seq = __ldg(token_to_seq + tok);
      const int32_t slen = (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
      const int32_t qpos = (query_positions != nullptr)
                               ? __ldg(query_positions + tok)
                               : (slen - 1);
      lim = (qpos + 1 < slen) ? (qpos + 1) : slen;
      if (lim < 0) lim = 0;
    }
    sm.s_qlim[tid] = lim;
  }

  // Load Q[64 x 256] (2048 uint4s / 512 threads = 4 uint4s/thread)
#pragma unroll 1
  for (int v = tid; v < 64 * 32; v += kThreads) {
    const int qr = v >> 5;
    const int c8 = v & 31;
    const int tok = q_tok_base + (qr >> 2);
    const int h_loc = qr & 3;
    const bool ok = (tok < num_tokens);
    const half* gptr =
        ok ? (q + (static_cast<size_t>(tok) * num_q_heads +
                   (q_head_base + h_loc)) *
                      256u +
                  c8 * 8)
           : q;
    cp_async16_cg_zfill(&sm.s_q[swiz8<32>(qr, c8)], gptr, ok);
  }
  cp_async_commit();

  float o[8][4];
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;

  const int32_t num_pages = __ldg(group_num_pages + group_idx);
  const int32_t* g_phys =
      group_phys + static_cast<int64_t>(group_idx) * max_union_pages;
  const int32_t* g_lp =
      group_lp + static_cast<int64_t>(group_idx) * max_union_pages;
  const uint16_t* g_qmask =
      group_qmask + static_cast<int64_t>(group_idx) * max_union_pages;

  cp_async_wait<0>();
  __syncthreads();

  for (int32_t p0 = 0; p0 < num_pages; p0 += 4) {
    if (tid < 4) {
      const int32_t pi = p0 + tid;
      if (pi < num_pages) {
        sm.s_pb[tid] = __ldg(g_phys + pi);
        sm.s_lp[tid] = __ldg(g_lp + pi);
        sm.s_qmask[tid] = __ldg(g_qmask + pi);
      } else {
        sm.s_pb[tid] = -1;
        sm.s_lp[tid] = 0;
        sm.s_qmask[tid] = 0u;
      }
    }
    __syncthreads();

    // Load 4 pages = 64 K rows into s_kv (XOR-swizzled)
#pragma unroll 1
    for (int v = tid; v < 64 * 32; v += kThreads) {
      const int row = v >> 5;
      const int c8 = v & 31;
      const int p_loc = row >> 4;
      const int boff = row & 15;
      const int pb = sm.s_pb[p_loc];
      const bool ok = (pb >= 0);
      const half* gptr = k_cache;
      if (ok) {
        const size_t th_idx =
            (static_cast<size_t>(pb) * 16u + boff) * num_kv_heads + kvh;
        gptr = k_cache + th_idx * 256u + c8 * 8;
      }
      cp_async16_cg_zfill(&sm.s_kv[swiz8<32>(row, c8)], gptr, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // 1. Q @ K^T: 16x64 partial per warp over 64 D cols (4 dk=16 steps)
    float s[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
    }
#pragma unroll 1
    for (int dk = 0; dk < 64; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = ldmatrix_x4<false>(
          smem_u32_addr(&sm.s_q[swiz8<32>(mw * 16 + (lane & 15),
                                          c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < 8; nb += 2) {
        const uint4 kb = ldmatrix_x4<false>(
            smem_u32_addr(&sm.s_kv[swiz8<32>(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                                             c8_base + ((lane >> 3) & 1))]));
        mma_m16n8k16_f16(s[nb][0], s[nb][1], s[nb][2], s[nb][3],
                         qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
        mma_m16n8k16_f16(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2], s[nb + 1][3],
                         qa.x, qa.y, qa.z, qa.w, kb.z, kb.w);
      }
    }
    __syncthreads();  // Done reading K from s_kv; alias s_hi for dw=2,3!

    // 2. Reduce 4 D-warps -> dw=0
    const int r0 = mw * 16 + g;
    const int r1 = r0 + 8;
    if (dw != 0) {
      float* dst = (dw == 1) ? sm.s_part1
                             : ((dw == 2) ? sm.s_hi.s_part2 : sm.s_hi.s_part3);
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        dst[r0 * 64 + c0 + 0] = s[nb][0];
        dst[r0 * 64 + c0 + 1] = s[nb][1];
        dst[r1 * 64 + c0 + 0] = s[nb][2];
        dst[r1 * 64 + c0 + 1] = s[nb][3];
      }
    }
    __syncthreads();

    if (dw == 0) {
      const int ql0 = r0 >> 2;
      const int ql1 = r1 >> 2;
      const int lim0 = sm.s_qlim[ql0];
      const int lim1 = sm.s_qlim[ql1];
      const uint16_t bit0 = static_cast<uint16_t>(1u << ql0);
      const uint16_t bit1 = static_cast<uint16_t>(1u << ql1);

      float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        const int c1 = c0 + 1;
        const int p_loc = nb >> 1;
        const int lp_base = sm.s_lp[p_loc] << 4;
        const uint16_t qm = sm.s_qmask[p_loc];
        const bool p_ok0 = (qm & bit0) != 0u;
        const bool p_ok1 = (qm & bit1) != 0u;
        const int off0 = c0 & 15;
        const int off1 = c1 & 15;
        const bool v00 = p_ok0 && (lp_base + off0 < lim0);
        const bool v01 = p_ok0 && (lp_base + off1 < lim0);
        const bool v10 = p_ok1 && (lp_base + off0 < lim1);
        const bool v11 = p_ok1 && (lp_base + off1 < lim1);

        const float x00 = s[nb][0] + sm.s_part1[r0 * 64 + c0] +
                          sm.s_hi.s_part2[r0 * 64 + c0] +
                          sm.s_hi.s_part3[r0 * 64 + c0];
        const float x01 = s[nb][1] + sm.s_part1[r0 * 64 + c1] +
                          sm.s_hi.s_part2[r0 * 64 + c1] +
                          sm.s_hi.s_part3[r0 * 64 + c1];
        const float x10 = s[nb][2] + sm.s_part1[r1 * 64 + c0] +
                          sm.s_hi.s_part2[r1 * 64 + c0] +
                          sm.s_hi.s_part3[r1 * 64 + c0];
        const float x11 = s[nb][3] + sm.s_part1[r1 * 64 + c1] +
                          sm.s_hi.s_part2[r1 * 64 + c1] +
                          sm.s_hi.s_part3[r1 * 64 + c1];

        s[nb][0] = v00 ? (x00 * log2_scale) : kNegInf;
        s[nb][1] = v01 ? (x01 * log2_scale) : kNegInf;
        s[nb][2] = v10 ? (x10 * log2_scale) : kNegInf;
        s[nb][3] = v11 ? (x11 * log2_scale) : kNegInf;
        rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
        rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float nm0 = fmaxf(m0, rm0);
      const float nm1 = fmaxf(m1, rm1);
      const float so0 = (m0 > -1e30f && nm0 > -1e30f) ? exp2f(m0 - nm0) : 0.0f;
      const float so1 = (m1 > -1e30f && nm1 > -1e30f) ? exp2f(m1 - nm1) : 0.0f;
      l0 *= so0;
      l1 *= so1;

      float pl0 = 0.0f, pl1 = 0.0f;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const float e00 = (s[nb][0] > -1e30f) ? exp2f(s[nb][0] - nm0) : 0.0f;
        const float e01 = (s[nb][1] > -1e30f) ? exp2f(s[nb][1] - nm0) : 0.0f;
        const float e10 = (s[nb][2] > -1e30f) ? exp2f(s[nb][2] - nm1) : 0.0f;
        const float e11 = (s[nb][3] > -1e30f) ? exp2f(s[nb][3] - nm1) : 0.0f;
        pl0 += e00 + e01;
        pl1 += e10 + e11;
        // Write XOR-swizzled P[64 x 64] FP16 into sm.s_p (8 uint4s/row)
        half* p_row0 = reinterpret_cast<half*>(&sm.s_p[swiz8<8>(r0, nb)]);
        half* p_row1 = reinterpret_cast<half*>(&sm.s_p[swiz8<8>(r1, nb)]);
        *reinterpret_cast<half2*>(p_row0 + 2 * t) = __floats2half2_rn(e00, e01);
        *reinterpret_cast<half2*>(p_row1 + 2 * t) = __floats2half2_rn(e10, e11);
      }
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
      pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
      pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
      l0 += pl0;
      l1 += pl1;
      m0 = nm0;
      m1 = nm1;
      if (t == 0) {
        sm.s_so[r0] = so0;
        sm.s_so[r1] = so1;
      }
    }
    __syncthreads();  // Done reading s_hi; now load V into s_kv!

    // Load 4 pages = 64 V rows into s_kv (XOR-swizzled)
#pragma unroll 1
    for (int v = tid; v < 64 * 32; v += kThreads) {
      const int row = v >> 5;
      const int c8 = v & 31;
      const int p_loc = row >> 4;
      const int boff = row & 15;
      const int pb = sm.s_pb[p_loc];
      const bool ok = (pb >= 0);
      const half* gptr = v_cache;
      if (ok) {
        const size_t th_idx =
            (static_cast<size_t>(pb) * 16u + boff) * num_kv_heads + kvh;
        gptr = v_cache + th_idx * 256u + c8 * 8;
      }
      cp_async16_cg_zfill(&sm.s_kv[swiz8<32>(row, c8)], gptr, ok);
    }
    cp_async_commit();

    const float so0 = sm.s_so[r0];
    const float so1 = sm.s_so[r1];
#pragma unroll
    for (int db = 0; db < 8; ++db) {
      o[db][0] *= so0; o[db][1] *= so0;
      o[db][2] *= so1; o[db][3] *= so1;
    }

    cp_async_wait<0>();
    __syncthreads();

    // 3. P @ V via hardware ldmatrix.x4 (P) + ldmatrix.x4.trans (V)
#pragma unroll 1
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 pa = ldmatrix_x4<false>(
          smem_u32_addr(&sm.s_p[swiz8<8>(mw * 16 + (lane & 15),
                                         kb * 2 + (lane >> 4))]));
      const int kv_k = kb * 16;
#pragma unroll
      for (int db = 0; db < 8; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = ldmatrix_x4<true>(
            smem_u32_addr(&sm.s_kv[swiz8<32>(kv_k + (lane & 15),
                                             c8_base + (lane >> 4))]));
        mma_m16n8k16_f16(o[db][0], o[db][1], o[db][2], o[db][3],
                         pa.x, pa.y, pa.z, pa.w, vb.x, vb.y);
        mma_m16n8k16_f16(o[db + 1][0], o[db + 1][1], o[db + 1][2], o[db + 1][3],
                         pa.x, pa.y, pa.z, pa.w, vb.z, vb.w);
      }
    }
    __syncthreads();
  }

  // Final normalize & store with optional sigmoid q_gate
  const int r0 = mw * 16 + g;
  const int r1 = r0 + 8;
  if (dw == 0 && t == 0) {
    sm.s_invl[r0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    sm.s_invl[r1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  }
  __syncthreads();
  const float inv0 = sm.s_invl[r0];
  const float inv1 = sm.s_invl[r1];

  const int tok0 = q_tok_base + (r0 >> 2);
  const int h0 = q_head_base + (r0 & 3);
  const int tok1 = q_tok_base + (r1 >> 2);
  const int h1 = q_head_base + (r1 & 3);
  const bool ok0 = (tok0 < num_tokens);
  const bool ok1 = (tok1 < num_tokens);
  const size_t base0 = ok0 ? (static_cast<size_t>(tok0) * num_q_heads + h0) * 256u : 0u;
  const size_t base1 = ok1 ? (static_cast<size_t>(tok1) * num_q_heads + h1) * 256u : 0u;

#pragma unroll
  for (int db = 0; db < 8; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    if (ok0) {
      const float v0 = o[db][0] * inv0;
      const float v1 = o[db][1] * inv0;
      if (q_gate != nullptr) {
        const half2 gh = __ldg(reinterpret_cast<const half2*>(q_gate + base0 + d0));
        *reinterpret_cast<half2*>(output + base0 + d0) =
            __halves2half2(apply_qsa_gate(v0, gh.x), apply_qsa_gate(v1, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base0 + d0) = __floats2half2_rn(v0, v1);
      }
    }
    if (ok1) {
      const float v2 = o[db][2] * inv1;
      const float v3 = o[db][3] * inv1;
      if (q_gate != nullptr) {
        const half2 gh = __ldg(reinterpret_cast<const half2*>(q_gate + base1 + d0));
        *reinterpret_cast<half2*>(output + base1 + d0) =
            __halves2half2(apply_qsa_gate(v2, gh.x), apply_qsa_gate(v3, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base1 + d0) = __floats2half2_rn(v2, v3);
      }
    }
  }
}

// Native Ampere SM86 TC16 Prefill QSA Indexer Scorer (BM=64, BN=32, idx_dim=128).
// Loads K_idx[32][128] once per CTA via cp.async.cg, double-buffers Q_idx[64][128]
// across idx_heads, and accumulates sum_h ReLU(Q_h @ K^T) using mma.m16n8k16.
__global__ __launch_bounds__(128, 2) void qsa_index_score_prefill_tc16_sm86_kernel(
    const half* __restrict__ q_idx, const half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t idx_heads, int32_t page_size, int32_t max_pages,
    int32_t min_sparse_cblocks, int32_t shard_rank, int32_t shard_count) {
  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t l_tile = static_cast<int32_t>(blockIdx.x);
  if (row0 >= num_rows) return;

  const int32_t total_cols = max_pages * page_size;
  const int32_t global_tiles = (total_cols + 31) >> 5;
  const int32_t local_tiles =
      (shard_count > 1) ? ((global_tiles + shard_count - 1) / shard_count)
                        : global_tiles;
  if (l_tile >= local_tiles) return;

  const int32_t out_stride = (shard_count > 1) ? (local_tiles * 32) : total_cols;
  const int32_t g_tile =
      (shard_count > 1) ? (l_tile * shard_count + shard_rank) : l_tile;
  const int32_t g_col0 = g_tile * 32;
  const int32_t l_col0 = l_tile * 32;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;  // 0..3 (16 rows x 32 cols each)
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t row_cnt = min(64, num_rows - row0);

  alignas(16) __shared__ half s_k[32][128];
  alignas(16) __shared__ half s_q[2][64][128];
  __shared__ int32_t s_row_seq[64];
  __shared__ int32_t s_row_vis[64];

  if (tid < 64) {
    if (tid < row_cnt) {
      const int32_t seq = __ldg(token_to_seq + row0 + tid);
      const int32_t raw_vis = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
      s_row_seq[tid] = seq;
      s_row_vis[tid] = max(0, min(raw_vis, total_cols));
    } else {
      s_row_seq[tid] = -1;
      s_row_vis[tid] = 0;
    }
  }
  __syncthreads();

  uint64_t pending =
      (row_cnt >= 64) ? ~0ULL : ((1ULL << static_cast<unsigned>(row_cnt)) - 1ULL);
  while (pending != 0ULL) {
    const int first_r = __ffsll(static_cast<long long>(pending)) - 1;
    const int32_t cur_seq = s_row_seq[first_r];
    const int32_t vis = s_row_vis[first_r];
    uint64_t cur_mask = 0ULL;
#pragma unroll 1
    for (int i = 0; i < row_cnt; ++i) {
      if (((pending >> i) & 1ULL) != 0ULL && s_row_seq[i] == cur_seq) {
        cur_mask |= (1ULL << i);
      }
    }
    pending &= ~cur_mask;

    if (min_sparse_cblocks > 0 && (vis <= min_sparse_cblocks || g_col0 >= vis)) {
      continue;
    }
    if (g_col0 >= vis || cur_seq < 0) {
      const int32_t col_cnt = min(32, total_cols - g_col0);
      if (col_cnt > 0) {
        const int32_t total_elems = row_cnt * col_cnt;
#pragma unroll 1
        for (int idx = tid; idx < total_elems; idx += 128) {
          const int32_t rr = idx / col_cnt;
          if (((cur_mask >> rr) & 1ULL) != 0ULL) {
            const int32_t cc = idx - rr * col_cnt;
            out_scores[static_cast<size_t>(row0 + rr) * out_stride +
                       (l_col0 + cc)] = -INFINITY;
          }
        }
      }
      continue;
    }

    const int32_t* bt =
        block_table + static_cast<size_t>(cur_seq) * max_pages;
#pragma unroll 1
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int kr = idx >> 4;
      const int c8 = idx & 15;
      const int32_t g_col = g_col0 + kr;
      bool valid = (g_col < total_cols) && (g_col < vis);
      const half* src = k_idx_cache;
      if (valid) {
        const int32_t page = g_col / page_size;
        const int32_t poff = g_col - page * page_size;
        const int32_t blk = __ldg(bt + page);
        if (blk >= 0) {
          src = k_idx_cache +
                (static_cast<size_t>(blk) * page_size + poff) * 128u +
                static_cast<size_t>(c8) * 8u;
        } else {
          valid = false;
        }
      }
      cp_async16_cg_zfill(&s_k[kr][(c8 ^ (kr & 7)) * 8], src, valid);
    }
    cp_async_commit();

    auto issue_q_head = [&](int buf, int h) {
#pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int qr = idx >> 4;
        const int c8 = idx & 15;
        const bool valid = ((cur_mask >> qr) & 1ULL) != 0ULL;
        const int32_t safe_r = valid ? (row0 + qr) : row0;
        const half* src =
            q_idx + (static_cast<size_t>(safe_r) * idx_heads + h) * 128u +
            static_cast<size_t>(c8) * 8u;
        cp_async16_cg_zfill(&s_q[buf][qr][(c8 ^ (qr & 7)) * 8], src, valid);
      }
      cp_async_commit();
    };

    issue_q_head(0, 0);

    float tot[4][4] = {{0.0f}};
    for (int h = 0; h < idx_heads; ++h) {
      const int buf = h & 1;
      if (h + 1 < idx_heads) {
        issue_q_head(buf ^ 1, h + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      float dot[4][4] = {{0.0f}};
#pragma unroll 1
      for (int ki = 0; ki < 8; ++ki) {
        const int k_c8 = ki * 2;
        const int a_r = warp * 16 + (lane & 15);
        const int a_c8 = k_c8 + (lane >> 4);
        const uint4 qa = ldmatrix_x4<false>(
            smem_u32_addr(&s_q[buf][a_r][(a_c8 ^ (a_r & 7)) * 8]));
#pragma unroll
        for (int nb = 0; nb < 4; nb += 2) {
          const int b_r = nb * 8 + ((lane >> 4) * 8) + (lane & 7);
          const int b_c8 = k_c8 + ((lane >> 3) & 1);
          const uint4 kb = ldmatrix_x4<false>(
              smem_u32_addr(&s_k[b_r][(b_c8 ^ (b_r & 7)) * 8]));
          mma_m16n8k16_f16(dot[nb][0], dot[nb][1], dot[nb][2], dot[nb][3], qa.x,
                           qa.y, qa.z, qa.w, kb.x, kb.y);
          mma_m16n8k16_f16(dot[nb + 1][0], dot[nb + 1][1], dot[nb + 1][2],
                           dot[nb + 1][3], qa.x, qa.y, qa.z, qa.w, kb.z, kb.w);
        }
      }
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        tot[nb][0] += fmaxf(dot[nb][0], 0.0f);
        tot[nb][1] += fmaxf(dot[nb][1], 0.0f);
        tot[nb][2] += fmaxf(dot[nb][2], 0.0f);
        tot[nb][3] += fmaxf(dot[nb][3], 0.0f);
      }
      __syncthreads();
    }

    auto store_row = [&](int r_local, int sub_off) {
      if (((cur_mask >> r_local) & 1ULL) == 0ULL) return;
      const int32_t r_global = row0 + r_local;
      float* out_row =
          out_scores + static_cast<size_t>(r_global) * out_stride;
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int c_off = nb * 8 + 2 * t + e;
          const int32_t g_col = g_col0 + c_off;
          if (g_col < total_cols) {
            out_row[l_col0 + c_off] =
                (g_col < vis) ? tot[nb][sub_off + e] : -INFINITY;
          }
        }
      }
    };
    store_row(warp * 16 + g, 0);
    store_row(warp * 16 + g + 8, 2);
    __syncthreads();
  }
}

}  // namespace

OnecatStatus launch_qsa_sparse_prefill_union_d256_sm86(
    const OnecatQsaSparseAttnDesc* d, const void* q_gate, int target_dev,
    cudaStream_t stream) {
  if (!d || d->num_seqs <= 0 || d->num_tokens <= 0) return ONECAT_OK;
  if (d->head_dim != 256 || d->block_size != 16 ||
      d->kv_codec != ONECAT_KV_FP16 || d->num_kv_heads <= 0 ||
      (d->num_q_heads % (d->num_kv_heads * 4)) != 0 ||
      d->topk_num_pages <= 0 || d->topk_num_pages > 192) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t gqa_ratio = d->num_q_heads / d->num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> 2;
  const int32_t num_groups = ceil_div(d->num_tokens, 16);
  int32_t max_union_pages = 16 * d->topk_num_pages;
  if (max_union_pages > kQsaUnionHashCap) max_union_pages = kQsaUnionHashCap;

  const size_t phys_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(int32_t) +
        255u) &
       ~size_t(255));
  const size_t lp_bytes = phys_bytes;
  const size_t mask_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(uint16_t) +
        255u) &
       ~size_t(255));
  const size_t cnt_bytes =
      ((static_cast<size_t>(num_groups) * sizeof(int32_t) + 255u) &
       ~size_t(255));
  const size_t need_bytes = phys_bytes + lp_bytes + mask_bytes + cnt_bytes;
  if (d->workspace == nullptr || d->workspace_bytes < need_bytes) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto* base = static_cast<uint8_t*>(d->workspace);
  int32_t* group_phys = reinterpret_cast<int32_t*>(base);
  int32_t* group_lp = reinterpret_cast<int32_t*>(base + phys_bytes);
  uint16_t* group_qmask =
      reinterpret_cast<uint16_t*>(base + phys_bytes + lp_bytes);
  int32_t* group_num_pages =
      reinterpret_cast<int32_t*>(base + phys_bytes + lp_bytes + mask_bytes);

  qsa_page16_union_plan_sm86_kernel<<<static_cast<unsigned>(num_groups), 256, 0,
                                      stream>>>(
      d->block_table, d->topk_pages, d->token_to_seq, d->seq_lens,
      d->query_positions, group_phys, group_lp, group_qmask, group_num_pages,
      d->num_seqs, d->num_tokens, d->topk_num_pages, d->max_blocks_per_seq,
      max_union_pages);
  OnecatStatus st = check_kernel_launch("qsa_page16_union_plan_sm86");
  if (st != ONECAT_OK) return st;

  static std::atomic<uint32_t> s_attr_mask{0u};
  if (target_dev >= 0 && target_dev < 16) {
    const uint32_t bit = 1u << static_cast<unsigned>(target_dev);
    if ((s_attr_mask.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(qsa_page16_union_bn64_d256_sm86_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(sizeof(SmemQsaBn64Sm86)));
      cudaFuncSetAttribute(qsa_page16_union_bn64_d256_sm86_kernel,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_attr_mask.fetch_or(bit, std::memory_order_release);
    }
  }

  const dim3 fwd_grid(static_cast<unsigned>(num_groups),
                      static_cast<unsigned>(d->num_kv_heads * groups_per_kv));
  const float log2_scale = d->softmax_scale * kLog2E;
  qsa_page16_union_bn64_d256_sm86_kernel<<<fwd_grid, 512,
                                           sizeof(SmemQsaBn64Sm86), stream>>>(
      static_cast<const half*>(d->q), static_cast<const half*>(d->k_cache),
      static_cast<const half*>(d->v_cache), static_cast<const half*>(q_gate),
      static_cast<half*>(d->output), d->token_to_seq, d->seq_lens,
      d->query_positions, group_phys, group_lp, group_qmask, group_num_pages,
      d->num_seqs, d->num_tokens, d->num_q_heads, d->num_kv_heads,
      max_union_pages, log2_scale);
  return check_kernel_launch("qsa_page16_union_bn64_d256_sm86");
}


OnecatStatus try_launch_qsa_index_score_prefill_tc16_sm86(
    const OnecatQsaScorerDesc* desc, int32_t min_sparse_cblocks,
    int32_t shard_rank, int32_t shard_count, cudaStream_t stream,
    bool* launched) {
  *launched = false;
  if (desc->num_rows < 16 || desc->idx_dim != 128 || desc->idx_heads <= 0 ||
      ((reinterpret_cast<uintptr_t>(desc->q_idx) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->k_idx_cache) & 15u) != 0u)) {
    return ONECAT_OK;
  }
  const int32_t total_cols = desc->max_pages * desc->page_size;
  const int32_t global_tiles = ceil_div(total_cols, 32);
  const int32_t local_tiles =
      (shard_count > 1) ? ceil_div(global_tiles, shard_count) : global_tiles;
  if (local_tiles <= 0) {
    *launched = true;
    return ONECAT_OK;
  }
  *launched = true;
  const dim3 grid(static_cast<unsigned>(local_tiles),
                  static_cast<unsigned>(ceil_div(desc->num_rows, 64)));
  qsa_index_score_prefill_tc16_sm86_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const half*>(desc->q_idx),
      static_cast<const half*>(desc->k_idx_cache), desc->block_table,
      desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
      desc->idx_heads, desc->page_size, desc->max_pages, min_sparse_cblocks,
      shard_rank, shard_count);
  return check_kernel_launch("qsa_index_score_prefill_tc16_sm86");
}

}  // namespace onecat::sm86::qsa_detail


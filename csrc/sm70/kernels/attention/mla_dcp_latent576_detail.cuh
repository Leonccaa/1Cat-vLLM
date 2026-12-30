// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM V2 — SM70 Phase 3 Absorbed 576-Dim MLA DCP4 Detail Helpers & Stage 1
//
// Device helpers (swizzle, fast ring modulo, concurrent 3-peer LL poll, hoisted
// INT8x16 dequant) and Stage 1 (all-256-thread 1-pass concurrent 3-peer LL Q
// AllGather overlapped with 8x-MLP TopK PreCompact).
// Zero Torch / Python / getenv. Strict SM70 zero-spill (lmem == 0B, regs <= 128).
#pragma once

#include "comm/nvlink_comm_common.cuh"
#include "kernels/attention/mla_dcp_int8_common.cuh"

#include <climits>
#include <cstdint>

namespace onecat::mla576_detail {

using namespace onecat::mla_detail;
using namespace onecat::comm;

struct alignas(16) Mla576PreCompact {
  int32_t win_start;
  int32_t lwin;
  int32_t lcomp;
  int32_t q_start;
  int32_t first_pos;
  int32_t slot;
  int32_t pad[2];
  int32_t comp_rows[2048];
};

static __device__ __forceinline__ int32_t win_pos_at_dcp4(
    int32_t idx, int32_t win_start, int32_t dcp_rank) {
  return win_start + ((idx & ~15) << 2) + (dcp_rank << 4) + (idx & 15);
}

// Bijective 512-half / 64-half SMEM swizzle:
//   - Q@K^T LDS.128: 1-way (0 bank conflicts across all 4 quarters)
//   - KV STS.128 (with lane&4 flip): 1-way (0 bank conflicts)
static __device__ __forceinline__ int swz512_v3(int j) {
  return ((((j & 1) << 2) | ((j >> 1) & 3)) << 3) ^ ((j & 8) << 1);
}

static __device__ __forceinline__ int swz64_v3(int j) {
  return swz512_v3(j);
}

// Fast unsigned magic-multiplier modulo for ring_len == 144 (avoids 30-insn signed idiv).
static __device__ __forceinline__ int32_t fast_mod_ring(int32_t wp, int32_t ring_len) {
  if (__builtin_expect(ring_len == 144, 1)) {
    const uint32_t q16 = static_cast<uint32_t>(wp) >> 4;
    const uint32_t q = __umulhi(q16, 0x38E38E39u) >> 1;
    const int32_t r = wp - static_cast<int32_t>(q) * 144;
    return (r >= 144) ? (r - 144) : r;
  }
  return wp % ring_len;
}

// Concurrent 3-peer system-coherent poll (issues 3x LDG.E.128.STRONG.SYS in parallel).
template <bool HALF>
static __device__ __forceinline__ void ll_ar_poll_3peers(
    const P2PDevTable* tbl,
    const uint4* ptr1, const uint4* ptr2, const uint4* ptr3,
    uint4& out1, uint4& out2, uint4& out3) {
  uint4 r1 = ld_global_cv_v4_u32(ptr1);
  uint4 r2 = ld_global_cv_v4_u32(ptr2);
  uint4 r3 = ld_global_cv_v4_u32(ptr3);
  uint32_t misses = 0u;
  while (!ll_ar_ready_u4<HALF>(r1)) {
    spin_miss(tbl, misses);
    r1 = ld_global_cv_v4_u32(ptr1);
  }
  while (!ll_ar_ready_u4<HALF>(r2)) {
    spin_miss(tbl, misses);
    r2 = ld_global_cv_v4_u32(ptr2);
  }
  while (!ll_ar_ready_u4<HALF>(r3)) {
    spin_miss(tbl, misses);
    r3 = ld_global_cv_v4_u32(ptr3);
  }
  out1 = r1;
  out2 = r2;
  out3 = r3;
}

// Hoisted single-branch INT8x16 -> FP16x16 dequant + 1-way bank-free STS.128.
static __device__ __forceinline__ void dequant_i8x16_store_v3(
    uint4 raw16, float sc, __half* dst_row, int c16, int row_swz, int flip) {
  const float asc = fabsf(sc);
  const bool fast = (asc >= 1e-4f && asc <= 32768.0f);
  const half2 bias = __half2half2(__ushort_as_half(0xE480u));
  const half2 sc2 = __float2half2_rn(sc);
  const uint32_t exp1024 = 0x64006400u;

  auto unpack4 = [&](uint32_t w0, uint32_t w1,
                     half2& d0, half2& d1, half2& d2, half2& d3) {
    const uint32_t u0 = w0 ^ 0x80808080u;
    const uint32_t u1 = w1 ^ 0x80808080u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
    d0 = __hadd2(*reinterpret_cast<const half2*>(&p0), bias);
    d1 = __hadd2(*reinterpret_cast<const half2*>(&p1), bias);
    d2 = __hadd2(*reinterpret_cast<const half2*>(&p2), bias);
    d3 = __hadd2(*reinterpret_cast<const half2*>(&p3), bias);
  };
  half2 a0, a1, a2, a3, b0, b1, b2, b3;
  unpack4(raw16.x, raw16.y, a0, a1, a2, a3);
  unpack4(raw16.z, raw16.w, b0, b1, b2, b3);
  uint4 lo, hi;
  if (__builtin_expect(fast, 1)) {
    const half2 h0 = __hmul2(a0, sc2), h1 = __hmul2(a1, sc2);
    const half2 h2 = __hmul2(a2, sc2), h3 = __hmul2(a3, sc2);
    const half2 h4 = __hmul2(b0, sc2), h5 = __hmul2(b1, sc2);
    const half2 h6 = __hmul2(b2, sc2), h7 = __hmul2(b3, sc2);
    lo = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
    hi = make_uint4(*reinterpret_cast<const uint32_t*>(&h4),
                    *reinterpret_cast<const uint32_t*>(&h5),
                    *reinterpret_cast<const uint32_t*>(&h6),
                    *reinterpret_cast<const uint32_t*>(&h7));
  } else {
    auto scl = [&](half2 d) -> uint32_t {
      const float2 f = __half22float2(d);
      const half2 h = __floats2half2_rn(f.x * sc, f.y * sc);
      return *reinterpret_cast<const uint32_t*>(&h);
    };
    lo = make_uint4(scl(a0), scl(a1), scl(a2), scl(a3));
    hi = make_uint4(scl(b0), scl(b1), scl(b2), scl(b3));
  }
  const int off0 = (c16 + flip) ^ row_swz;
  const int off1 = (c16 + (8 - flip)) ^ row_swz;
  *reinterpret_cast<uint4*>(dst_row + off0) = flip ? hi : lo;
  *reinterpret_cast<uint4*>(dst_row + off1) = flip ? lo : hi;
}

// ============================================================================
// STAGE 1: All-256-Thread 1-Pass Concurrent 3-Peer LL Q AllGather + 8x-MLP PreCompact
//   - If g_q == 0: PreCompact-only mode (fallback large-M callers after p2p_all_gather)
//   - 0 bytes stack frame, 0 bytes spill, <= 64 regs, 128B SMEM
// ============================================================================
__global__ __launch_bounds__(256, 3) void mla576_q_ag_precompact_kernel(
    const P2PDevTable* __restrict__ tbl, int self,
    const uint4* __restrict__ q_in_u4, uint4* __restrict__ q_ag_u4,
    int32_t n_u4, int32_t g_q,
    const __half* __restrict__ kv_cur_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    Mla576PreCompact* __restrict__ pre_out,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t window_size, int32_t topk,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t has_sparse, int32_t has_win) {
  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);

  if (bid < g_q) {
    constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
    const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + bid) & 1u;
    const size_t base_loc = static_cast<size_t>(bid) * kLlArBlockStrideU4;
    uint4* const mine = tbl->ll_ar_buf[parity][self];
    const uint4 kEmpty =
        make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    const int32_t chunk = (n_u4 + g_q - 1) / g_q;
    const int32_t beg = bid * chunk;
    const int32_t len = max(0, min(n_u4, beg + chunk) - beg);
    const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
    const size_t self_off = static_cast<size_t>(self) * kChanU4 + base_loc;
    {
      uint4* const dst1 = tbl->ll_ar_buf[parity][p1] + self_off;
      uint4* const dst2 = tbl->ll_ar_buf[parity][p2] + self_off;
      uint4* const dst3 = tbl->ll_ar_buf[parity][p3] + self_off;
      for (int32_t off = tid; off < len; off += 256) {
        const uint4 v = __ldg(q_in_u4 + beg + off);
        const uint4 ev = ll_ar_escape_u4<true>(v);
        st_volatile_v4_u32(dst1 + off, ev);
        st_volatile_v4_u32(dst2 + off, ev);
        st_volatile_v4_u32(dst3 + off, ev);
        q_ag_u4[static_cast<size_t>(self) * n_u4 + beg + off] = v;
      }
    }
    {
      uint4* const src1 = mine + static_cast<size_t>(p1) * kChanU4 + base_loc;
      uint4* const src2 = mine + static_cast<size_t>(p2) * kChanU4 + base_loc;
      uint4* const src3 = mine + static_cast<size_t>(p3) * kChanU4 + base_loc;
      for (int32_t off = tid; off < len; off += 256) {
        uint4 v1, v2, v3;
        ll_ar_poll_3peers<true>(tbl, src1 + off, src2 + off, src3 + off, v1, v2, v3);
        q_ag_u4[static_cast<size_t>(p1) * n_u4 + beg + off] = v1;
        q_ag_u4[static_cast<size_t>(p2) * n_u4 + beg + off] = v2;
        q_ag_u4[static_cast<size_t>(p3) * n_u4 + beg + off] = v3;
        st_volatile_v4_u32(src1 + off, kEmpty);
        st_volatile_v4_u32(src2 + off, kEmpty);
        st_volatile_v4_u32(src3 + off, kEmpty);
      }
    }
    if (tid == 0) tbl->ll_ar_counter[bid] = parity ^ 1u;
    return;
  }

  const int32_t tok = bid - g_q;
  if (tok >= num_tokens) return;

  __shared__ int32_t s_wcnt[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + token_offset + tok);
  const int32_t slot =
      (seq >= 0 && state_slots != nullptr) ? __ldg(state_slots + seq) : -1;
  const int32_t kv_lim = (seq >= 0 && pos >= 0) ? (pos + 1) : 0;
  const int32_t tk_cap = (has_sparse && kv_lim > 0) ? min(topk, 2048) : 0;
  const int32_t* seq_bt =
      (seq >= 0 && block_table != nullptr)
          ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
          : nullptr;
  const int32_t* tok_topk =
      (tk_cap > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk) : nullptr;
  Mla576PreCompact* const dst = pre_out + tok;

  int32_t tks[8];
  const bool vec_ok =
      (tok_topk != nullptr && seq_bt != nullptr && tk_cap == 2048 &&
       ((reinterpret_cast<uintptr_t>(tok_topk) & 15u) == 0u));
  if (__builtin_expect(vec_ok, 1)) {
    const int4 v0 = __ldg(reinterpret_cast<const int4*>(tok_topk + tid * 8));
    const int4 v1 =
        __ldg(reinterpret_cast<const int4*>(tok_topk + tid * 8 + 4));
    tks[0] = v0.x; tks[1] = v0.y; tks[2] = v0.z; tks[3] = v0.w;
    tks[4] = v1.x; tks[5] = v1.y; tks[6] = v1.z; tks[7] = v1.w;
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int32_t i = tid * 8 + k;
      tks[k] = (i < tk_cap && seq_bt != nullptr) ? __ldg(tok_topk + i) : -1;
    }
  }

  // Keep block_table loads separate from filtering for 8x memory-level parallelism.
  int32_t bts[8];
  int32_t offs[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int32_t tk = tks[k];
    int32_t vb = -1, off = 0;
    if (tk >= 0 && tk < kv_lim && seq_bt != nullptr) {
      const int32_t lb = (block_size == 16) ? (tk >> 4) : (tk / block_size);
      off = (block_size == 16) ? (tk & 15) : (tk - lb * block_size);
      if (lb >= 0 && lb < max_blocks_per_seq) vb = __ldg(seq_bt + lb);
    }
    bts[k] = vb;
    offs[k] = off;
  }

  int32_t rows[8];
  int32_t my_cnt = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int32_t r = -1;
    if (bts[k] >= 0) {
      const int32_t pb = mla_dcp_filter_block(
          bts[k], 3, 2, self, virtual_dummy_block, phys_dummy_block);
      if (pb >= 0) {
        r = pb * block_size + offs[k];
        ++my_cnt;
      }
    }
    rows[k] = r;
  }

  int32_t w_inc = my_cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
    if (lane >= d) w_inc += n;
  }
  const int32_t lane_off = w_inc - my_cnt;
  if (lane == 31) s_wcnt[warp] = w_inc;
  __syncthreads();

  if (warp == 0) {
    const int32_t c = (lane < 8) ? s_wcnt[lane] : 0;
    int32_t b_inc = c;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int32_t n = __shfl_up_sync(0xFFFFFFFFu, b_inc, d);
      if (lane >= d) b_inc += n;
    }
    if (lane < 8) s_wcnt[lane] = b_inc - c;
    if (lane == 7) dst->lcomp = b_inc;
  }
  __syncthreads();

  int32_t out_pos = s_wcnt[warp] + lane_off;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (rows[k] >= 0) dst->comp_rows[out_pos++] = rows[k];
  }

  if (tid == 0) {
    int32_t wn = 0, wstart = 0;
    if (has_win && window_size > 0 && seq >= 0 && pos >= 0 && slot >= 0) {
      wstart = (pos >= window_size) ? (pos - window_size + 1) : 0;
      const int32_t wcap = min(pos - wstart + 1, 128);
      const int32_t full_cycles = wcap >> 6;
      const int32_t rem = wcap - (full_cycles << 6);
      const int32_t tail = max(0, min(16, rem - (self << 4)));
      wn = (full_cycles << 4) + tail;
    }
    const int32_t qs0 =
        (seq >= 0 && query_start_loc != nullptr) ? __ldg(query_start_loc + seq) : 0;
    dst->win_start = wstart;
    dst->lwin = wn;
    dst->q_start = qs0;
    dst->first_pos =
        (seq >= 0 && kv_cur_fp16 != nullptr && query_start_loc != nullptr)
            ? __ldg(positions + qs0)
            : INT_MAX;
    dst->slot = slot;
  }
}

}  // namespace onecat::mla576_detail

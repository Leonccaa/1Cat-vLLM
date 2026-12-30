// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 Attention: Volta SM70 HMMA884 64-Head Prefill
// 576-Dim Absorbed MLA (512 INT8 Per-64-Group c_kv + 64 FP16 k_rope)
// Two-Bank Sparse + SWA-128 DCP-4 Kernel (1 CTA = 1 token x all 64 heads).
// Eliminates 4x redundant KV HBM reads, INT8 dequantization, and top-K
// compaction across the 4 DCP head groups on SM70 (lmem == 0B, stack == 0B).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B on SM70.

#pragma once

#include "mla_dcp_int8_common.cuh"

#include <atomic>
#include <climits>
#include <cstdint>

namespace onecat::mla576_prefill {

using namespace onecat::mla_detail;

// Dynamic SMEM layout (94,720 B + 896 B static = 95,616 B <= 96 KiB SM70 max):
//   ks[32][512] fp16   = 32,768 B (swizzled, bank-conflict-free)
//   kr/ps[64][36] fp16 =  4,608 B (kr[32][64] aliases ps[64][36])
//   s_qk[4][64][32] f32= 32,768 B (1-way XOR swizzled partial Q@K^T sums)
//   s_comp_rows[2048]  =  8,192 B (one-shot 16-warp compacted sparse rows)
//   s_qhi[2][512] u4   = 16,384 B (upper 2 Q_nope uint4 slices per thread)
constexpr int kM576PrefillH64Smem =
    32 * 512 * static_cast<int>(sizeof(__half)) +
    64 * 36 * static_cast<int>(sizeof(__half)) +
    4 * 64 * 32 * static_cast<int>(sizeof(float)) +
    2048 * static_cast<int>(sizeof(int32_t)) +
    2 * 512 * static_cast<int>(sizeof(uint4));

static __device__ __forceinline__ int m576_pf_swz(int j) {
  return ((((j & 1) << 2) | ((j >> 1) & 3)) << 3) ^ ((j & 8) << 1);
}

static __device__ __forceinline__ int m576_pf_qk_swz(int h) {
  return (((h >> 3) & 3) << 3) ^ ((h & 1) << 2);
}

static __device__ __forceinline__ int32_t m576_pf_fast_mod_ring(
    int32_t wp, int32_t ring_len) {
  if (__builtin_expect(ring_len == 144, 1)) {
    const uint32_t q16 = static_cast<uint32_t>(wp) >> 4;
    const uint32_t q = __umulhi(q16, 0x38E38E39u) >> 1;
    const int32_t r = wp - static_cast<int32_t>(q) * 144;
    return (r >= 144) ? (r - 144) : r;
  }
  return wp % ring_len;
}

static __device__ __forceinline__ int32_t m576_pf_win_pos_dcp4(
    int32_t idx, int32_t win_start, int32_t dcp_rank) {
  return win_start + ((idx & ~15) << 2) + (dcp_rank << 4) + (idx & 15);
}

static __device__ __forceinline__ uint4 m576_pf_lds_v4(const void* ptr) {
  uint4 v;
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(saddr));
  return v;
}

static __device__ __forceinline__ uint2 m576_pf_lds_v2(const void* ptr) {
  uint2 v;
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y)
               : "r"(saddr));
  return v;
}

static __device__ __forceinline__ float m576_pf_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

static __device__ __forceinline__ void m576_pf_dequant_i8x16_store(
    uint4 raw16, float sc, __half* dst_row, int c16, int row_swz, int flip) {
  const float asc = fabsf(sc);
  const bool fast = (asc >= 1e-4f && asc <= 32768.0f);
  const half2 bias = __half2half2(__ushort_as_half(0xE480u));
  const half2 sc2 = __float2half2_rn(sc);
  const uint32_t exp1024 = 0x64006400u;

  auto cvt8 = [&](uint32_t w0, uint32_t w1) -> uint4 {
    const uint32_t u0 = w0 ^ 0x80808080u;
    const uint32_t u1 = w1 ^ 0x80808080u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
    const half2 d0 = __hadd2(*reinterpret_cast<const half2*>(&p0), bias);
    const half2 d1 = __hadd2(*reinterpret_cast<const half2*>(&p1), bias);
    const half2 d2 = __hadd2(*reinterpret_cast<const half2*>(&p2), bias);
    const half2 d3 = __hadd2(*reinterpret_cast<const half2*>(&p3), bias);
    if (__builtin_expect(fast, 1)) {
      const half2 h0 = __hmul2(d0, sc2);
      const half2 h1 = __hmul2(d1, sc2);
      const half2 h2 = __hmul2(d2, sc2);
      const half2 h3 = __hmul2(d3, sc2);
      return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2),
                        *reinterpret_cast<const uint32_t*>(&h3));
    }
    auto scl = [&](half2 d) -> uint32_t {
      const float2 f = __half22float2(d);
      const half2 h = __floats2half2_rn(f.x * sc, f.y * sc);
      return *reinterpret_cast<const uint32_t*>(&h);
    };
    return make_uint4(scl(d0), scl(d1), scl(d2), scl(d3));
  };

  const uint32_t a0 = flip ? raw16.z : raw16.x;
  const uint32_t a1 = flip ? raw16.w : raw16.y;
  *reinterpret_cast<uint4*>(dst_row + ((c16 + flip) ^ row_swz)) = cvt8(a0, a1);
  const uint32_t b0 = flip ? raw16.x : raw16.z;
  const uint32_t b1 = flip ? raw16.y : raw16.w;
  *reinterpret_cast<uint4*>(dst_row + ((c16 + (8 - flip)) ^ row_swz)) =
      cvt8(b0, b1);
}

static __device__ __forceinline__ void m576_pf_compact_topk_2048(
    int tid, int warp, int lane, int32_t tok, int32_t seq, int32_t kv_lim,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t topk,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_indices, int32_t* s_wcnt,
    int32_t* s_comp_rows, int32_t& s_lcomp) {
  const int32_t* seq_bt =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t* tok_topk =
      topk_indices + static_cast<int64_t>(tok) * topk;
  int32_t tks[4];
  const bool vec_ok =
      (topk == 2048 && ((reinterpret_cast<uintptr_t>(tok_topk) & 15u) == 0u));
  if (__builtin_expect(vec_ok, 1)) {
    const int4 v = __ldg(reinterpret_cast<const int4*>(tok_topk + tid * 4));
    tks[0] = v.x;
    tks[1] = v.y;
    tks[2] = v.z;
    tks[3] = v.w;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int32_t i = tid * 4 + k;
      tks[k] = (i < topk) ? __ldg(tok_topk + i) : -1;
    }
  }
  int32_t bts[4];
  int32_t offs[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t tk = tks[k];
    int32_t vb = -1;
    int32_t off = 0;
    if (tk >= 0 && tk < kv_lim) {
      const int32_t lb = (block_size == 16) ? (tk >> 4) : (tk / block_size);
      off = (block_size == 16) ? (tk & 15) : (tk - lb * block_size);
      if (lb >= 0 && lb < max_blocks_per_seq) vb = __ldg(seq_bt + lb);
    }
    bts[k] = vb;
    offs[k] = off;
  }
  int32_t rows[4];
  int32_t my_cnt = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int32_t r = -1;
    if (bts[k] >= 0) {
      const int32_t pb = mla_dcp_filter_block(
          bts[k], 3, 2, dcp_rank, virtual_dummy_block, phys_dummy_block);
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
    const int32_t c = (lane < 16) ? s_wcnt[lane] : 0;
    int32_t b_inc = c;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int32_t n = __shfl_up_sync(0xFFFFFFFFu, b_inc, d);
      if (lane >= d) b_inc += n;
    }
    if (lane < 16) s_wcnt[lane] = b_inc - c;
    if (lane == 15) s_lcomp = b_inc;
  }
  __syncthreads();
  int32_t out_pos = s_wcnt[warp] + lane_off;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (rows[k] >= 0) s_comp_rows[out_pos++] = rows[k];
  }
}

template <bool HasWin, bool HasCur, bool UseP2p = false>
__global__ __launch_bounds__(512, 1) void mla_dcp_latent576_prefill_h64_kernel(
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
    float* __restrict__ lse_local_fp32, MlaP2pPeers4 peers,
    int64_t peer_stride_bytes, int32_t num_tokens, int32_t token_offset,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    float softmax_scale) {
  constexpr int H = 16;
  constexpr int H4 = 64;
  constexpr int D = 512;
  constexpr int R = 64;
  constexpr int QDIM = 576;
  constexpr int KC = 32;
  constexpr int NT = 512;
  constexpr int QKLD = 32;
  constexpr int QK_STRIDE = H4 * QKLD;
  constexpr int PLD = 36;
  constexpr int kQReg = 6;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;

  extern __shared__ __align__(128) unsigned char dsm[];
  __half* ks = reinterpret_cast<__half*>(dsm);
  __half* kr = ks + KC * D;
  __half* ps = kr;
  float* s_qk = reinterpret_cast<float*>(ps + H4 * PLD);
  int32_t* s_comp_rows = reinterpret_cast<int32_t*>(s_qk + 4 * QK_STRIDE);
  uint4* s_qhi = reinterpret_cast<uint4*>(s_comp_rows + 2048);

  __shared__ float run_m[H4];
  __shared__ float run_l[H4];
  __shared__ float alpha_sh[H4];
  __shared__ int32_t s_wcnt[16];
  __shared__ int32_t s_lwin;
  __shared__ int32_t s_lcomp;
  __shared__ int32_t s_win_start;
  __shared__ int32_t s_q_start;
  __shared__ int32_t s_first_pos;
  __shared__ int32_t s_slot;
  __shared__ unsigned any_rescale;
  __shared__ MlaP2pPeers4 s_peers;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Metadata resolution + one-shot 16-warp Top-K compaction.
  {
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t pos = __ldg(positions + token_offset + tok);
    const int32_t kv_lim = (seq >= 0 && pos >= 0) ? (pos + 1) : 0;
    const bool has_sp =
        (topk > 0 && kv_lim > 0 && c_kv_cache_i8 != nullptr &&
         c_kv_scales_fp32 != nullptr && k_rope_cache_fp16 != nullptr &&
         topk_indices != nullptr && block_table != nullptr);
    if (tid == 0) {
      int32_t wn = 0;
      int32_t wstart = 0;
      int32_t slot = -1;
      int32_t qs0 = 0;
      int32_t fp0 = INT_MAX;
      if constexpr (HasWin) {
        slot = (seq >= 0 && state_slots != nullptr) ? __ldg(state_slots + seq)
                                                    : -1;
        if constexpr (HasCur) {
          qs0 = (seq >= 0 && query_start_loc != nullptr)
                    ? __ldg(query_start_loc + seq)
                    : 0;
          fp0 = (seq >= 0 && kv_cur_fp16 != nullptr) ? __ldg(positions + qs0)
                                                     : INT_MAX;
        }
        if (window_size > 0 && seq >= 0 && pos >= 0 && slot >= 0 &&
            win_ring_fp16 != nullptr) {
          wstart = (pos >= window_size) ? (pos - window_size + 1) : 0;
          const int32_t wcap = min(pos - wstart + 1, 128);
          const int32_t full_cycles = wcap >> 6;
          const int32_t rem = wcap - (full_cycles << 6);
          const int32_t tail = max(0, min(16, rem - (dcp_rank << 4)));
          wn = (full_cycles << 4) + tail;
        }
      }
      s_lwin = wn;
      s_win_start = wstart;
      s_q_start = qs0;
      s_first_pos = fp0;
      s_slot = slot;
      if (!has_sp) s_lcomp = 0;
      if constexpr (UseP2p) {
        s_peers = peers;
      }
    }
    if (has_sp) {
      m576_pf_compact_topk_2048(tid, warp, lane, tok, seq, kv_lim,
                                max_blocks_per_seq, block_size, topk, dcp_rank,
                                virtual_dummy_block, phys_dummy_block,
                                block_table, topk_indices, s_wcnt, s_comp_rows,
                                s_lcomp);
    }
  }
  __syncthreads();

  const int32_t lwin = HasWin ? s_lwin : 0;
  const int32_t lcomp = s_lcomp;
  const int32_t tot_k = lwin + lcomp;
  if (tot_k == 0) {
    if (tid < H4) {
      const int g = tid >> 4;
      const int hl = tid & 15;
      if constexpr (UseP2p) {
        float* lse_dst = reinterpret_cast<float*>(
                             reinterpret_cast<uint8_t*>(s_peers.lse[g]) +
                             static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
                         static_cast<size_t>(tok) * H + hl;
        if (g != dcp_rank) mla_st_cg_f32(lse_dst, -1e30f);
        else *lse_dst = -1e30f;
      } else {
        float* lse_dst = reinterpret_cast<float*>(
                             reinterpret_cast<uint8_t*>(lse_local_fp32) +
                             static_cast<int64_t>(g) * peer_stride_bytes) +
                         static_cast<size_t>(tok) * H + hl;
        *lse_dst = -1e30f;
      }
    }
    for (int i = tid; i < H4 * (D / 8); i += NT) {
      const int g = UseP2p ? (((i >> 10) + dcp_rank) & 3) : (i >> 10);
      const int o_idx = i & 1023;
      if constexpr (UseP2p) {
        uint4* out_dst =
            reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(
                    static_cast<uint8_t*>(s_peers.out[g]) +
                    static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
                static_cast<size_t>(tok) * H * D) +
            o_idx;
        if (g != dcp_rank) mla_st_cg_v4(out_dst, make_uint4(0u, 0u, 0u, 0u));
        else *out_dst = make_uint4(0u, 0u, 0u, 0u);
      } else {
        uint4* out_dst = reinterpret_cast<uint4*>(
                             reinterpret_cast<__half*>(
                                 static_cast<uint8_t*>(out_local_fp16) +
                                 static_cast<int64_t>(g) * peer_stride_bytes) +
                             static_cast<size_t>(tok) * H * D) +
                         o_idx;
        *out_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int r_odd = r_even + 2;
  const int wm = warp >> 3;
  const int wk = warp & 7;
  const int d0 = wk * 64;
  const int r0 = wk * 8;
  const float scale_l2 = softmax_scale * kLog2E;

  // 2. Coalesced Q_nope + Q_rope load via ks + kr into zero-duplication layout.
  uint4 q_reg[kQReg];
  uint4 qr_reg;
#pragma unroll
  for (int hp = 0; hp < 2; ++hp) {
    if constexpr (UseP2p) {
      const size_t q_tok_off =
          static_cast<size_t>(token_offset + tok) * H * QDIM;
      const int u_xor = (dcp_rank & 1) << 1;
      uint4 qv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int u_eff = u ^ u_xor;
        const int idx = tid + u_eff * NT;
        const int r = idx >> 6;
        const int c8 = (idx & 63) << 3;
        const int g = hp * 2 + (r >> 4);
        const int hl = r & 15;
        const auto* sp = reinterpret_cast<const uint4*>(
            s_peers.q[g] + q_tok_off + static_cast<size_t>(hl) * QDIM + c8);
        qv[u] = (g == dcp_rank) ? __ldg(sp) : mla_ld_cg_v4(sp);
      }
      uint4 qrv = make_uint4(0u, 0u, 0u, 0u);
      if (tid < 256) {
        const int r = tid >> 3;
        const int rc = (tid & 7) << 3;
        const int g = hp * 2 + (r >> 4);
        const int hl = r & 15;
        const auto* sp = reinterpret_cast<const uint4*>(
            s_peers.q[g] + q_tok_off + static_cast<size_t>(hl) * QDIM + D + rc);
        qrv = (g == dcp_rank) ? __ldg(sp) : mla_ld_cg_v4(sp);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int u_eff = u ^ u_xor;
        const int idx = tid + u_eff * NT;
        const int r = idx >> 6;
        const int c8 = (idx & 63) << 3;
        *reinterpret_cast<uint4*>(ks + r * D + (c8 ^ m576_pf_swz(r))) = qv[u];
      }
      if (tid < 256) {
        const int r = tid >> 3;
        const int rc = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(kr + r * R + (rc ^ m576_pf_swz(r))) = qrv;
      }
    } else {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx = tid + u * NT;
        const int r = idx >> 6;
        const int c8 = (idx & 63) << 3;
        const int g = hp * 2 + (r >> 4);
        const int hl = r & 15;
        const __half* src =
            q_fp16 +
            ((static_cast<size_t>(g) * num_tokens + tok) * H + hl) * QDIM + c8;
        *reinterpret_cast<uint4*>(ks + r * D + (c8 ^ m576_pf_swz(r))) =
            __ldg(reinterpret_cast<const uint4*>(src));
      }
      if (tid < 256) {
        const int r = tid >> 3;
        const int rc = (tid & 7) << 3;
        const int g = hp * 2 + (r >> 4);
        const int hl = r & 15;
        const __half* src =
            q_fp16 +
            ((static_cast<size_t>(g) * num_tokens + tok) * H + hl) * QDIM + D +
            rc;
        *reinterpret_cast<uint4*>(kr + r * R + (rc ^ m576_pf_swz(r))) =
            __ldg(reinterpret_cast<const uint4*>(src));
      }
    }
    __syncthreads();
    if (wm == hp) {
      const int qr_loc = quad * 8 + in_quad;
      const int qsw = m576_pf_swz(qr_loc);
#pragma unroll
      for (int di = 0; di < kQReg; ++di) {
        q_reg[di] = *reinterpret_cast<const uint4*>(
            ks + qr_loc * D + ((d0 + di * 8) ^ qsw));
      }
#pragma unroll
      for (int di = kQReg; di < 8; ++di) {
        s_qhi[(di - kQReg) * NT + tid] = *reinterpret_cast<const uint4*>(
            ks + qr_loc * D + ((d0 + di * 8) ^ qsw));
      }
      qr_reg = *reinterpret_cast<const uint4*>(kr + qr_loc * R + (r0 ^ qsw));
    }
    __syncthreads();
  }
  if (tid < H4) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }

  float o[4][2][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int dn = 0; dn < 2; ++dn)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[hm][dn][i] = 0.0f;

  // Initial prefetch of sparse tile 0 when no SWA window precedes it.
  uint4 pf_raw0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_raw1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_kr = make_uint4(0u, 0u, 0u, 0u);
  float pf_sc0 = 0.0f;
  float pf_sc1 = 0.0f;
  if (lwin == 0) {
    const int32_t cnt0 = min(KC, lcomp);
    const int c16 = lane << 4;
    const int sc_grp = lane >> 2;
    if (warp < cnt0) {
      const int32_t row0 = s_comp_rows[warp];
      pf_raw0 = __ldg(reinterpret_cast<const uint4*>(
          c_kv_cache_i8 + static_cast<int64_t>(row0) * D + c16));
      pf_sc0 =
          __ldg(c_kv_scales_fp32 + static_cast<int64_t>(row0) * 8 + sc_grp);
    }
    if (warp + 16 < cnt0) {
      const int32_t row1 = s_comp_rows[warp + 16];
      pf_raw1 = __ldg(reinterpret_cast<const uint4*>(
          c_kv_cache_i8 + static_cast<int64_t>(row1) * D + c16));
      pf_sc1 =
          __ldg(c_kv_scales_fp32 + static_cast<int64_t>(row1) * 8 + sc_grp);
    }
    if (tid < 256) {
      const int rj = tid >> 3;
      const int rc = (tid & 7) << 3;
      if (rj < cnt0) {
        pf_kr = __ldg(reinterpret_cast<const uint4*>(
            k_rope_cache_fp16 + static_cast<int64_t>(s_comp_rows[rj]) * R +
            rc));
      }
    }
  }

  for (int32_t kb = 0; kb < tot_k;) {
    const bool is_win = HasWin && (kb < lwin);
    const int32_t seg_end = is_win ? lwin : tot_k;
    const int32_t count = min(KC, seg_end - kb);
    const int32_t next_kb = kb + count;

    if constexpr (HasWin) {
      if (is_win) {
        const int32_t win_start = s_win_start;
        const int32_t q_start = HasCur ? s_q_start : 0;
        const int32_t first_pos = HasCur ? s_first_pos : INT_MAX;
        const __half* const slot_ring =
            win_ring_fp16 + static_cast<int64_t>(s_slot) * win_ring_len * QDIM;
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
          if (half_idx == 1 && count <= 16) break;
          uint4 v[2];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int i = tid + (half_idx * 2 + u) * NT;
            const int j = i >> 6;
            const int c = (i & 63) << 3;
            v[u] = make_uint4(0u, 0u, 0u, 0u);
            if (j < count) {
              const int32_t wp =
                  m576_pf_win_pos_dcp4(kb + j, win_start, dcp_rank);
              const __half* src =
                  slot_ring +
                  static_cast<int64_t>(m576_pf_fast_mod_ring(wp, win_ring_len)) *
                      QDIM +
                  c;
              if constexpr (HasCur) {
                if (wp >= first_pos) {
                  src = kv_cur_fp16 +
                        static_cast<int64_t>(q_start + (wp - first_pos)) *
                            QDIM +
                        c;
                }
              }
              v[u] = __ldg(reinterpret_cast<const uint4*>(src));
            }
          }
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int i = tid + (half_idx * 2 + u) * NT;
            const int j = i >> 6;
            const int c = (i & 63) << 3;
            *reinterpret_cast<uint4*>(ks + j * D + (c ^ m576_pf_swz(j))) = v[u];
          }
        }
        if (tid < 256 && (count > 16 || tid < 128)) {
          const int rj = tid >> 3;
          const int rc = (tid & 7) << 3;
          uint4 rv = make_uint4(0u, 0u, 0u, 0u);
          if (rj < count) {
            const int32_t wp =
                m576_pf_win_pos_dcp4(kb + rj, win_start, dcp_rank);
            const __half* src =
                slot_ring +
                static_cast<int64_t>(m576_pf_fast_mod_ring(wp, win_ring_len)) *
                    QDIM +
                D + rc;
            if constexpr (HasCur) {
              if (wp >= first_pos) {
                src = kv_cur_fp16 +
                      static_cast<int64_t>(q_start + (wp - first_pos)) * QDIM +
                      D + rc;
              }
            }
            rv = __ldg(reinterpret_cast<const uint4*>(src));
          }
          *reinterpret_cast<uint4*>(kr + rj * R + (rc ^ m576_pf_swz(rj))) = rv;
        }
      }
    }
    if (!is_win) {
      const int c16 = lane << 4;
      const int flip = (lane & 4) ? 8 : 0;
      const int w_swz0 = m576_pf_swz(warp);
      const int w_swz1 = m576_pf_swz(warp + 16);
      if (__builtin_expect(warp < count, 1)) {
        m576_pf_dequant_i8x16_store(pf_raw0, pf_sc0, ks + warp * D, c16, w_swz0,
                                    flip);
      } else {
        *reinterpret_cast<uint4*>(ks + warp * D + ((c16 + flip) ^ w_swz0)) =
            make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(ks + warp * D +
                                  ((c16 + 8 - flip) ^ w_swz0)) =
            make_uint4(0u, 0u, 0u, 0u);
      }
      if (__builtin_expect(count > 16, 1)) {
        if (__builtin_expect(warp + 16 < count, 1)) {
          m576_pf_dequant_i8x16_store(pf_raw1, pf_sc1, ks + (warp + 16) * D,
                                      c16, w_swz1, flip);
        } else {
          *reinterpret_cast<uint4*>(ks + (warp + 16) * D +
                                    ((c16 + flip) ^ w_swz1)) =
              make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(ks + (warp + 16) * D +
                                    ((c16 + 8 - flip) ^ w_swz1)) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < 256) {
        const int rj = tid >> 3;
        const int rc = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(kr + rj * R + (rc ^ m576_pf_swz(rj))) = pf_kr;
      }
    }
    __syncthreads();

    // 3. Zero-SHFL, ping-pong K HMMA884 Q[64,576] @ K[count,576]^T.
    {
      float* const my_sqk = s_qk + (wk & 3) * QK_STRIDE;
      const int he = wm * 32 + quad * 8 + r_even;
      const int ho = wm * 32 + quad * 8 + r_odd;
      const int sw_he = m576_pf_qk_swz(he);
      const int sw_ho = m576_pf_qk_swz(ho);
      const int c_l2 = lane & 2;

#pragma unroll 1
      for (int k_blk = 0; k_blk < 4; ++k_blk) {
        const int kb0 = k_blk * 8;
        if (kb0 >= count) break;
        const int kr0 = kb0 + in_quad;
        const int sw0 = m576_pf_swz(kr0);
        const __half* const kp0 = ks + kr0 * D;
        float s0[8] = {};

        uint4 ka = m576_pf_lds_v4(kp0 + ((d0 + 0) ^ sw0));
        uint4 kb_v = m576_pf_lds_v4(kp0 + ((d0 + 8) ^ sw0));
        mla_mma_m8n8k4_rc(s0, q_reg[0].x, q_reg[0].y, ka.x, ka.y);
        mla_mma_m8n8k4_rc(s0, q_reg[0].z, q_reg[0].w, ka.z, ka.w);

        ka = m576_pf_lds_v4(kp0 + ((d0 + 16) ^ sw0));
        mla_mma_m8n8k4_rc(s0, q_reg[1].x, q_reg[1].y, kb_v.x, kb_v.y);
        mla_mma_m8n8k4_rc(s0, q_reg[1].z, q_reg[1].w, kb_v.z, kb_v.w);

        kb_v = m576_pf_lds_v4(kp0 + ((d0 + 24) ^ sw0));
        mla_mma_m8n8k4_rc(s0, q_reg[2].x, q_reg[2].y, ka.x, ka.y);
        mla_mma_m8n8k4_rc(s0, q_reg[2].z, q_reg[2].w, ka.z, ka.w);

        ka = m576_pf_lds_v4(kp0 + ((d0 + 32) ^ sw0));
        mla_mma_m8n8k4_rc(s0, q_reg[3].x, q_reg[3].y, kb_v.x, kb_v.y);
        mla_mma_m8n8k4_rc(s0, q_reg[3].z, q_reg[3].w, kb_v.z, kb_v.w);

        kb_v = m576_pf_lds_v4(kp0 + ((d0 + 40) ^ sw0));
        mla_mma_m8n8k4_rc(s0, q_reg[4].x, q_reg[4].y, ka.x, ka.y);
        mla_mma_m8n8k4_rc(s0, q_reg[4].z, q_reg[4].w, ka.z, ka.w);

        ka = m576_pf_lds_v4(kp0 + ((d0 + 48) ^ sw0));
        const uint4 q6 = m576_pf_lds_v4(s_qhi + 0 * NT + tid);
        mla_mma_m8n8k4_rc(s0, q_reg[5].x, q_reg[5].y, kb_v.x, kb_v.y);
        mla_mma_m8n8k4_rc(s0, q_reg[5].z, q_reg[5].w, kb_v.z, kb_v.w);

        kb_v = m576_pf_lds_v4(kp0 + ((d0 + 56) ^ sw0));
        const uint4 q7 = m576_pf_lds_v4(s_qhi + 1 * NT + tid);
        mla_mma_m8n8k4_rc(s0, q6.x, q6.y, ka.x, ka.y);
        mla_mma_m8n8k4_rc(s0, q6.z, q6.w, ka.z, ka.w);

        ka = m576_pf_lds_v4(kr + kr0 * R + (r0 ^ sw0));
        mla_mma_m8n8k4_rc(s0, q7.x, q7.y, kb_v.x, kb_v.y);
        mla_mma_m8n8k4_rc(s0, q7.z, q7.w, kb_v.z, kb_v.w);

        mla_mma_m8n8k4_rc(s0, qr_reg.x, qr_reg.y, ka.x, ka.y);
        mla_mma_m8n8k4_rc(s0, qr_reg.z, qr_reg.w, ka.z, ka.w);

        const int c0 = kb0 + c_l2;
        float2* p0 =
            reinterpret_cast<float2*>(my_sqk + he * QKLD + ((c0 + 0) ^ sw_he));
        float2* p1 =
            reinterpret_cast<float2*>(my_sqk + ho * QKLD + ((c0 + 0) ^ sw_ho));
        float2* p2 =
            reinterpret_cast<float2*>(my_sqk + he * QKLD + ((c0 + 4) ^ sw_he));
        float2* p3 =
            reinterpret_cast<float2*>(my_sqk + ho * QKLD + ((c0 + 4) ^ sw_ho));
        if (wk < 4) {
          *p0 = make_float2(s0[0], s0[1]);
          *p1 = make_float2(s0[2], s0[3]);
          *p2 = make_float2(s0[4], s0[5]);
          *p3 = make_float2(s0[6], s0[7]);
        }
        __syncthreads();
        if (wk >= 4) {
          const float2 v0 = *p0;
          const float2 v1 = *p1;
          const float2 v2 = *p2;
          const float2 v3 = *p3;
          *p0 = make_float2(v0.x + s0[0], v0.y + s0[1]);
          *p1 = make_float2(v1.x + s0[2], v1.y + s0[3]);
          *p2 = make_float2(v2.x + s0[4], v2.y + s0[5]);
          *p3 = make_float2(v3.x + s0[6], v3.y + s0[7]);
        }
      }
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();

    // 4. Online ex2 Softmax across all 64 heads.
    const int hw = lane >> 4;
    const int k_pair = lane & 15;
    const int k2 = k_pair << 1;
    const bool live0 = (k2 < count);
    const bool live1 = (k2 + 1 < count);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int h = warp * 4 + pass * 2 + hw;
      float sv0 = -INFINITY;
      float sv1 = -INFINITY;
      if (live0) {
        const int off = h * QKLD + (k2 ^ m576_pf_qk_swz(h));
        const float2 p0 =
            *reinterpret_cast<const float2*>(s_qk + 0 * QK_STRIDE + off);
        const float2 p1 =
            *reinterpret_cast<const float2*>(s_qk + 1 * QK_STRIDE + off);
        const float2 p2 =
            *reinterpret_cast<const float2*>(s_qk + 2 * QK_STRIDE + off);
        const float2 p3 =
            *reinterpret_cast<const float2*>(s_qk + 3 * QK_STRIDE + off);
        sv0 = ((p0.x + p1.x) + (p2.x + p3.x)) * scale_l2;
        if (live1) sv1 = ((p0.y + p1.y) + (p2.y + p3.y)) * scale_l2;
      }
      float mx = fmaxf(sv0, sv1);
#pragma unroll
      for (int sh = 8; sh > 0; sh >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, sh));
      }
      const float m_old = run_m[h];
      const float l_old = run_l[h];
      const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
      const float e0 = live0 ? m576_pf_ex2(sv0 - m_new) : 0.0f;
      const float e1 = live1 ? m576_pf_ex2(sv1 - m_new) : 0.0f;
      *reinterpret_cast<half2*>(ps + h * PLD + k2) = __floats2half2_rn(e0, e1);
      float ls = e0 + e1;
#pragma unroll
      for (int sh = 8; sh > 0; sh >>= 1) {
        ls += __shfl_xor_sync(0xFFFFFFFFu, ls, sh);
      }
      if (k_pair == 0) {
        const bool chg = (l_old > 0.0f) && (m_new > m_old);
        const float a = chg ? m576_pf_ex2(m_old - m_new) : 1.0f;
        if (chg) any_rescale = 1u;
        alpha_sh[h] = a;
        run_l[h] = l_old * a + ls;
        run_m[h] = m_new;
      }
    }
    __syncthreads();

    // 5. Dead-liveness async KV+KR prefetch overlapped with Rescale + P@V.
    // Unconditional overwrite keeps pf_* dead across Q@K^T + Softmax (0B spill).
    pf_raw0 = make_uint4(0u, 0u, 0u, 0u);
    pf_raw1 = make_uint4(0u, 0u, 0u, 0u);
    pf_kr = make_uint4(0u, 0u, 0u, 0u);
    pf_sc0 = 0.0f;
    pf_sc1 = 0.0f;
    if (next_kb < tot_k && next_kb >= lwin) {
      const int32_t sp_next = next_kb - lwin;
      const int32_t next_cnt = min(KC, tot_k - next_kb);
      const int c16 = lane << 4;
      const int sc_grp = lane >> 2;
      if (warp < next_cnt) {
        const int32_t row0 = s_comp_rows[sp_next + warp];
        pf_raw0 = __ldg(reinterpret_cast<const uint4*>(
            c_kv_cache_i8 + static_cast<int64_t>(row0) * D + c16));
        pf_sc0 =
            __ldg(c_kv_scales_fp32 + static_cast<int64_t>(row0) * 8 + sc_grp);
      }
      if (warp + 16 < next_cnt) {
        const int32_t row1 = s_comp_rows[sp_next + warp + 16];
        pf_raw1 = __ldg(reinterpret_cast<const uint4*>(
            c_kv_cache_i8 + static_cast<int64_t>(row1) * D + c16));
        pf_sc1 =
            __ldg(c_kv_scales_fp32 + static_cast<int64_t>(row1) * 8 + sc_grp);
      }
      if (tid < 256) {
        const int rj = tid >> 3;
        const int rc = (tid & 7) << 3;
        if (rj < next_cnt) {
          pf_kr = __ldg(reinterpret_cast<const uint4*>(
              k_rope_cache_fp16 +
              static_cast<int64_t>(s_comp_rows[sp_next + rj]) * R + rc));
        }
      }
    }

    const int wh = warp >> 3;
    const int d_warp = (warp & 7) * 64;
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

    // 6. Software-pipelined HMMA884 P[64,count] @ V[count,512].
    const int v_k_sub = lane & 3;
    const int v_col_sub = quad * 8 + ((lane & 16) >> 2);
    const int col0_a = (d_warp + v_col_sub) ^ m576_pf_swz(v_k_sub);
    const int col0_b = col0_a ^ 32;
    const int col1_a = col0_a ^ 16;
    const int col1_b = col0_b ^ 16;
    const __half* const ps_b = ps + (wh * 32 + in_quad) * PLD;

    uint2 vv0 = m576_pf_lds_v2(ks + v_k_sub * D + col0_a);
    uint2 vv1 = m576_pf_lds_v2(ks + v_k_sub * D + col0_b);
    auto pv_pipe = [&](int ks_sub, bool has_nxt, int nks, int nca, int ncb) {
      uint2 pa_cur = m576_pf_lds_v2(ps_b + 0 * PLD + ks_sub);
      uint2 pa_nxt = m576_pf_lds_v2(ps_b + 8 * PLD + ks_sub);
      mla_mma_m8n8k4_rr(o[0][0], pa_cur.x, pa_cur.y, vv0.x, vv0.y);
      mla_mma_m8n8k4_rr(o[0][1], pa_cur.x, pa_cur.y, vv1.x, vv1.y);
      pa_cur = m576_pf_lds_v2(ps_b + 16 * PLD + ks_sub);
      mla_mma_m8n8k4_rr(o[1][0], pa_nxt.x, pa_nxt.y, vv0.x, vv0.y);
      mla_mma_m8n8k4_rr(o[1][1], pa_nxt.x, pa_nxt.y, vv1.x, vv1.y);
      pa_nxt = m576_pf_lds_v2(ps_b + 24 * PLD + ks_sub);
      uint2 nv0 = vv0;
      uint2 nv1 = vv1;
      if (has_nxt) {
        const __half* const nvp = ks + (nks + v_k_sub) * D;
        nv0 = m576_pf_lds_v2(nvp + nca);
        nv1 = m576_pf_lds_v2(nvp + ncb);
      }
      mla_mma_m8n8k4_rr(o[2][0], pa_cur.x, pa_cur.y, vv0.x, vv0.y);
      mla_mma_m8n8k4_rr(o[2][1], pa_cur.x, pa_cur.y, vv1.x, vv1.y);
      mla_mma_m8n8k4_rr(o[3][0], pa_nxt.x, pa_nxt.y, vv0.x, vv0.y);
      mla_mma_m8n8k4_rr(o[3][1], pa_nxt.x, pa_nxt.y, vv1.x, vv1.y);
      vv0 = nv0;
      vv1 = nv1;
    };
    if (__builtin_expect(count == 32, 1)) {
      pv_pipe(0, true, 4, col1_a, col1_b);
      pv_pipe(4, true, 8, col1_a, col1_b);
      pv_pipe(8, true, 12, col0_a, col0_b);
      pv_pipe(12, true, 16, col0_a, col0_b);
      pv_pipe(16, true, 20, col1_a, col1_b);
      pv_pipe(20, true, 24, col1_a, col1_b);
      pv_pipe(24, true, 28, col0_a, col0_b);
      pv_pipe(28, false, 0, 0, 0);
    } else {
      pv_pipe(0, count > 4, 4, col1_a, col1_b);
      if (count > 4) pv_pipe(4, count > 8, 8, col1_a, col1_b);
      if (count > 8) pv_pipe(8, count > 12, 12, col0_a, col0_b);
      if (count > 12) pv_pipe(12, count > 16, 16, col0_a, col0_b);
      if (count > 16) {
        pv_pipe(16, count > 20, 20, col1_a, col1_b);
        if (count > 20) pv_pipe(20, count > 24, 24, col1_a, col1_b);
        if (count > 24) pv_pipe(24, count > 28, 28, col0_a, col0_b);
        if (count > 28) pv_pipe(28, false, 0, 0, 0);
      }
    }
    __syncthreads();
    kb = next_kb;
  }

  // 7. Epilogue: normalize O and emit all 4 peer slices [4, M, 16, 512] + LSE.
  if (tid < H4) {
    const float lv = run_l[tid];
    alpha_sh[tid] = (lv > 0.0f) ? __frcp_rn(lv) : 0.0f;
    const float lse_v = (lv > 0.0f) ? (run_m[tid] * kLn2 + logf(lv)) : -1e30f;
    const int g = tid >> 4;
    const int hl = tid & 15;
    if constexpr (UseP2p) {
      float* lse_dst = reinterpret_cast<float*>(
                           reinterpret_cast<uint8_t*>(s_peers.lse[g]) +
                           static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
                       static_cast<size_t>(tok) * H + hl;
      if (g != dcp_rank) mla_st_cg_f32(lse_dst, lse_v);
      else *lse_dst = lse_v;
    } else {
      float* lse_dst = reinterpret_cast<float*>(
                           reinterpret_cast<uint8_t*>(lse_local_fp32) +
                           static_cast<int64_t>(g) * peer_stride_bytes) +
                       static_cast<size_t>(tok) * H + hl;
      *lse_dst = lse_v;
    }
  }
  __syncthreads();

  const int wh = warp >> 3;
  const int d_warp = (warp & 7) * 64;
  const int c_col32 = quad * 8 + (lane & 2);
#pragma unroll
  for (int hp = 0; hp < 2; ++hp) {
    if (wh == hp) {
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const int h0 = hm * 8 + r_even;
        const int h2 = hm * 8 + r_odd;
        const float inv0 = alpha_sh[hp * 32 + h0];
        const float inv2 = alpha_sh[hp * 32 + h2];
        const int sw0 = (h0 & 7) << 3;
        const int sw2 = (h2 & 7) << 3;
        __half* s0 = ks + h0 * D;
        __half* s2 = ks + h2 * D;
#pragma unroll
        for (int dn = 0; dn < 2; ++dn) {
          const int doff = d_warp + dn * 32 + c_col32;
          *reinterpret_cast<half2*>(s0 + ((doff + 0) ^ sw0)) =
              __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
          *reinterpret_cast<half2*>(s0 + ((doff + 4) ^ sw0)) =
              __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
          *reinterpret_cast<half2*>(s2 + ((doff + 0) ^ sw2)) =
              __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
          *reinterpret_cast<half2*>(s2 + ((doff + 4) ^ sw2)) =
              __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
        }
      }
    }
    __syncthreads();
    if constexpr (UseP2p) {
      const int u_xor = (dcp_rank & 1) << 1;
      uint4 ov[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int u_eff = u ^ u_xor;
        const int idx = tid + u_eff * NT;
        const int r = idx >> 6;
        const int c8 = (idx & 63) << 3;
        ov[u] =
            *reinterpret_cast<const uint4*>(ks + r * D + (c8 ^ ((r & 7) << 3)));
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int u_eff = u ^ u_xor;
        const int idx = tid + u_eff * NT;
        const int r = idx >> 6;
        const int c8 = (idx & 63) << 3;
        const int g = hp * 2 + (r >> 4);
        const int hl = r & 15;
        uint4* dst = reinterpret_cast<uint4*>(
            reinterpret_cast<__half*>(
                static_cast<uint8_t*>(s_peers.out[g]) +
                static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
            (static_cast<size_t>(tok) * H + hl) * D + c8);
        if (g != dcp_rank) mla_st_cg_v4(dst, ov[u]);
        else *dst = ov[u];
      }
    } else {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx = tid + u * NT;
        const int r = idx >> 6;
        const int c8 = (idx & 63) << 3;
        const int g = hp * 2 + (r >> 4);
        const int hl = r & 15;
        uint4* dst = reinterpret_cast<uint4*>(
            reinterpret_cast<__half*>(
                static_cast<uint8_t*>(out_local_fp16) +
                static_cast<int64_t>(g) * peer_stride_bytes) +
            (static_cast<size_t>(tok) * H + hl) * D + c8);
        *dst = *reinterpret_cast<const uint4*>(ks + r * D +
                                               (c8 ^ ((r & 7) << 3)));
      }
    }
    if (hp == 0) __syncthreads();
  }
}

#ifndef ONECAT_MLA576_PREFILL_P2P
inline OnecatStatus launch_mla_dcp_latent576_prefill_h64(
    const OnecatMlaDcpLatent576AttnDesc* desc, uint32_t dev_bit,
    cudaStream_t cu_stream) {
  static std::atomic<uint32_t> g_pf_smem_00{0u};
  static std::atomic<uint32_t> g_pf_smem_10{0u};
  static std::atomic<uint32_t> g_pf_smem_11{0u};

  const MlaP2pPeers4 empty_peers{};
  const unsigned int grid_x = static_cast<unsigned int>(desc->num_tokens);
  if (desc->window_size > 0 && desc->win_ring_fp16 != nullptr) {
    if (desc->kv_cur_fp16 != nullptr) {
      mla_ensure_max_smem(
          mla_dcp_latent576_prefill_h64_kernel<true, true, false>,
          g_pf_smem_11, dev_bit, kM576PrefillH64Smem);
      mla_dcp_latent576_prefill_h64_kernel<true, true, false>
          <<<grid_x, 512, kM576PrefillH64Smem, cu_stream>>>(
              static_cast<const __half*>(desc->q_fp16),
              static_cast<const __half*>(desc->win_ring_fp16),
              static_cast<const __half*>(desc->kv_cur_fp16),
              static_cast<const int8_t*>(desc->c_kv_cache_i8),
              desc->c_kv_scales_fp32,
              static_cast<const __half*>(desc->k_rope_cache_fp16),
              desc->block_table, desc->token_to_seq, desc->query_start_loc,
              desc->state_slots, desc->positions, desc->topk_indices,
              desc->out_local_fp16, desc->lse_local_fp32, empty_peers,
              desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
              desc->max_blocks_per_seq, desc->block_size, desc->window_size,
              desc->win_ring_len, desc->topk, desc->dcp_rank,
              desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale);
    } else {
      mla_ensure_max_smem(
          mla_dcp_latent576_prefill_h64_kernel<true, false, false>,
          g_pf_smem_10, dev_bit, kM576PrefillH64Smem);
      mla_dcp_latent576_prefill_h64_kernel<true, false, false>
          <<<grid_x, 512, kM576PrefillH64Smem, cu_stream>>>(
              static_cast<const __half*>(desc->q_fp16),
              static_cast<const __half*>(desc->win_ring_fp16), nullptr,
              static_cast<const int8_t*>(desc->c_kv_cache_i8),
              desc->c_kv_scales_fp32,
              static_cast<const __half*>(desc->k_rope_cache_fp16),
              desc->block_table, desc->token_to_seq, desc->query_start_loc,
              desc->state_slots, desc->positions, desc->topk_indices,
              desc->out_local_fp16, desc->lse_local_fp32, empty_peers,
              desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
              desc->max_blocks_per_seq, desc->block_size, desc->window_size,
              desc->win_ring_len, desc->topk, desc->dcp_rank,
              desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale);
    }
  } else {
    mla_ensure_max_smem(
        mla_dcp_latent576_prefill_h64_kernel<false, false, false>,
        g_pf_smem_00, dev_bit, kM576PrefillH64Smem);
    mla_dcp_latent576_prefill_h64_kernel<false, false, false>
        <<<grid_x, 512, kM576PrefillH64Smem, cu_stream>>>(
            static_cast<const __half*>(desc->q_fp16), nullptr, nullptr,
            static_cast<const int8_t*>(desc->c_kv_cache_i8),
            desc->c_kv_scales_fp32,
            static_cast<const __half*>(desc->k_rope_cache_fp16),
            desc->block_table, desc->token_to_seq, desc->query_start_loc,
            desc->state_slots, desc->positions, desc->topk_indices,
            desc->out_local_fp16, desc->lse_local_fp32, empty_peers,
            desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
            desc->max_blocks_per_seq, desc->block_size, 0, desc->win_ring_len,
            desc->topk, desc->dcp_rank, desc->virtual_dummy_block,
            desc->phys_dummy_block, desc->softmax_scale);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_dcp_latent576(prefill_h64)");
}
#else
inline OnecatStatus ensure_m576_prefill_h64_p2p_smem(int dev_id) {
  if (dev_id < 0 || dev_id >= 32) return ONECAT_ERR_INVALID_ARG;
  const uint32_t bit = 1u << dev_id;
  static std::atomic<uint32_t> g_pf_p2p_smem_mask{0u};
  if ((g_pf_p2p_smem_mask.load(std::memory_order_acquire) & bit) != 0u) {
    return ONECAT_OK;
  }
  auto cfg = [](auto fn, const char* tag) -> OnecatStatus {
    OnecatStatus st = onecat::detail::check_cuda(
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kM576PrefillH64Smem),
        tag);
    if (st != ONECAT_OK) return st;
    return onecat::detail::check_cuda(
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared),
        tag);
  };
  OnecatStatus st = cfg(mla_dcp_latent576_prefill_h64_kernel<false, false, true>,
                        "mla_dcp_latent576_prefill_h64_p2p<0,0>(smem)");
  if (st != ONECAT_OK) return st;
  st = cfg(mla_dcp_latent576_prefill_h64_kernel<true, false, true>,
           "mla_dcp_latent576_prefill_h64_p2p<1,0>(smem)");
  if (st != ONECAT_OK) return st;
  st = cfg(mla_dcp_latent576_prefill_h64_kernel<true, true, true>,
           "mla_dcp_latent576_prefill_h64_p2p<1,1>(smem)");
  if (st != ONECAT_OK) return st;
  g_pf_p2p_smem_mask.fetch_or(bit, std::memory_order_release);
  return ONECAT_OK;
}

inline OnecatStatus launch_mla_dcp_latent576_prefill_h64_p2p(
    const OnecatMlaDcpLatent576AttnDesc* desc, const MlaP2pPeers4& peers,
    int target_dev, cudaStream_t cu_stream) {
  OnecatStatus sm_st = ensure_m576_prefill_h64_p2p_smem(target_dev);
  if (sm_st != ONECAT_OK) return sm_st;
  const unsigned int grid_x = static_cast<unsigned int>(desc->num_tokens);
  if (desc->window_size > 0 && desc->win_ring_fp16 != nullptr) {
    if (desc->kv_cur_fp16 != nullptr) {
      mla_dcp_latent576_prefill_h64_kernel<true, true, true>
          <<<grid_x, 512, kM576PrefillH64Smem, cu_stream>>>(
              nullptr, static_cast<const __half*>(desc->win_ring_fp16),
              static_cast<const __half*>(desc->kv_cur_fp16),
              static_cast<const int8_t*>(desc->c_kv_cache_i8),
              desc->c_kv_scales_fp32,
              static_cast<const __half*>(desc->k_rope_cache_fp16),
              desc->block_table, desc->token_to_seq, desc->query_start_loc,
              desc->state_slots, desc->positions, desc->topk_indices, nullptr,
              nullptr, peers, desc->peer_stride_bytes, desc->num_tokens,
              desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
              desc->window_size, desc->win_ring_len, desc->topk, desc->dcp_rank,
              desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale);
    } else {
      mla_dcp_latent576_prefill_h64_kernel<true, false, true>
          <<<grid_x, 512, kM576PrefillH64Smem, cu_stream>>>(
              nullptr, static_cast<const __half*>(desc->win_ring_fp16), nullptr,
              static_cast<const int8_t*>(desc->c_kv_cache_i8),
              desc->c_kv_scales_fp32,
              static_cast<const __half*>(desc->k_rope_cache_fp16),
              desc->block_table, desc->token_to_seq, desc->query_start_loc,
              desc->state_slots, desc->positions, desc->topk_indices, nullptr,
              nullptr, peers, desc->peer_stride_bytes, desc->num_tokens,
              desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
              desc->window_size, desc->win_ring_len, desc->topk, desc->dcp_rank,
              desc->virtual_dummy_block, desc->phys_dummy_block,
              desc->softmax_scale);
    }
  } else {
    mla_dcp_latent576_prefill_h64_kernel<false, false, true>
        <<<grid_x, 512, kM576PrefillH64Smem, cu_stream>>>(
            nullptr, nullptr, nullptr,
            static_cast<const int8_t*>(desc->c_kv_cache_i8),
            desc->c_kv_scales_fp32,
            static_cast<const __half*>(desc->k_rope_cache_fp16),
            desc->block_table, desc->token_to_seq, desc->query_start_loc,
            desc->state_slots, desc->positions, desc->topk_indices, nullptr,
            nullptr, peers, desc->peer_stride_bytes, desc->num_tokens,
            desc->token_offset, desc->max_blocks_per_seq, desc->block_size, 0,
            desc->win_ring_len, desc->topk, desc->dcp_rank,
            desc->virtual_dummy_block, desc->phys_dummy_block,
            desc->softmax_scale);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_dcp_latent576_p2p(prefill_h64)");
}
#endif

}  // namespace onecat::mla576_prefill

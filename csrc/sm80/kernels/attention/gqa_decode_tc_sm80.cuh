// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 TensorCore (mma.m16n8k16) GQA FlashDecoding.
// Packs all G = Hq/Hkv query heads (2 <= G <= 16) into the M=16 MMA dimension
// with K/V ping-pong cp.async.cg (36.5 KiB -> 4 CTAs/SM on D=128; 44 KiB ->
// 3 CTAs/SM on D=256) and <= 128 regs/thread (lmem == 0B) to saturate A100 HBM2e.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

#include "kernels/common/sm80_mma.cuh"

#include <cstdint>
#include <math.h>

namespace onecat::sm80::gqa_tc_detail {

using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::smem_u32_addr;

static constexpr float kTcNegInf = -1e30f;
static constexpr float kTcLog2E = 1.4426950408889634074f;

static __device__ __forceinline__ float tc_fast_exp2f(float x) {
  float r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
#else
  r = exp2f(x);
#endif
  return r;
}

template <bool Trans>
static __device__ __forceinline__ uint4 tc_ldmatrix_x4(uint32_t addr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (Trans) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(addr)
        : "memory");
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(addr)
        : "memory");
  }
#else
  v = make_uint4(0u, 0u, 0u, 0u);
  (void)addr;
#endif
  return v;
}

static __device__ __forceinline__ void tc_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ uint32_t tc_pack_f2h2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int kVecsD>
static __device__ __forceinline__ int tc_swiz8(int row, int c8) {
  return row * kVecsD + (c8 ^ (row & 7));
}

// Compact K/V ping-pong SMEM (kSmallG=true for gqa_ratio<=8 halves s_q/s_sred/s_wo):
// - D=128: 34.5-36.5 KiB -> 4 CTAs/SM
// - D=256: 38.0 KiB (kSmallG -> 4 CTAs/SM!) / 44.0 KiB (G>8 -> 3 CTAs/SM)
// - D=512: 42.0-52.0 KiB (dynamic) -> 3 CTAs/SM!
template <int kDim, bool kSmallG = false>
struct __align__(16) GqaTcSmem {
  static constexpr int kVecsD = kDim / 8;
  static constexpr int kDw = (kDim == 512) ? 4 : ((kDim == 256) ? 2 : 1);
  static constexpr int kKw = 4 / kDw;     // 4 (D=128), 2 (D=256), 1 (D=512)
  static constexpr int kTile = kKw * 16;  // 64 (D=128), 32 (D=256), 16 (D=512)
  static constexpr int kMaxG = kSmallG ? 8 : 16;
  uint4 s_q[kMaxG * kVecsD];
  union {
    struct {
      uint4 s_k[kTile * kVecsD];
      uint4 s_v[kTile * kVecsD];
      float s_sred[kKw][kDw][kMaxG][16];
    } kv;
    struct {
      float s_wo[kKw][kMaxG][kDim];
      float s_wm[kKw][kMaxG];
      float s_wl[kKw][kMaxG];
    } merge;
  };
};

static __device__ __forceinline__ int32_t tc_active_splits(int32_t kv_span,
                                                           int32_t max_sp) {
  if (kv_span <= 0) return 0;
  if (kv_span <= 64 || max_sp <= 1) return 1;
  const int32_t want = (kv_span + 31) >> 5;
  return (want < max_sp) ? want : max_sp;
}

template <bool kIsQsaMode>
static __device__ __forceinline__ bool tc_resolve_kv_window(
    int32_t tok, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tok_to_seq_or_qstart,
    const int32_t* __restrict__ query_positions, int32_t num_seqs,
    int32_t sliding_window, int32_t max_dense_kv_len, bool is_causal,
    int32_t& seq_idx, int32_t& kv_start, int32_t& kv_end) {
  if constexpr (kIsQsaMode) {
    seq_idx = __ldg(tok_to_seq_or_qstart + tok);
    const int32_t seq_len = __ldg(seq_lens + seq_idx);
    if (max_dense_kv_len > 0 && seq_len > max_dense_kv_len) return false;
    const int32_t q_pos = (query_positions != nullptr)
                              ? __ldg(query_positions + tok)
                              : (seq_len - 1);
    kv_end = min(seq_len, q_pos + 1);
    kv_start = 0;
    return true;
  } else {
    if (tok < num_seqs && __ldg(tok_to_seq_or_qstart + tok) == tok &&
        __ldg(tok_to_seq_or_qstart + tok + 1) == tok + 1) {
      seq_idx = tok;
    } else {
      int32_t lo = 0, hi = num_seqs - 1;
      while (lo < hi) {
        const int32_t mid = lo + ((hi - lo + 1) >> 1);
        if (__ldg(tok_to_seq_or_qstart + mid) <= tok) lo = mid;
        else hi = mid - 1;
      }
      seq_idx = lo;
    }
    const int32_t q_start = __ldg(tok_to_seq_or_qstart + seq_idx);
    const int32_t q_end = __ldg(tok_to_seq_or_qstart + seq_idx + 1);
    const int32_t q_len = q_end - q_start;
    const int32_t q_off = tok - q_start;
    const int32_t seq_len = __ldg(seq_lens + seq_idx);
    kv_end = is_causal ? (seq_len - q_len + q_off + 1) : seq_len;
    kv_start = (sliding_window > 0 && kv_end > sliding_window)
                   ? (kv_end - sliding_window)
                   : 0;
    return true;
  }
}

static __device__ __forceinline__ half tc_apply_gate_f32(float val, half g) {
  const float gf = __half2float(g);
  const float sig = 1.0f / (1.0f + __expf(-gf));
  return __float2half(val * sig);
}

// __launch_bounds__(128, 4) enforces <= 128 regs/thread on SM80 (4 CTAs/SM for D=128 & D=256 kSmallG, 3 CTAs/SM for D=512)!
template <int kDim, bool kIsQsaMode, bool kEqV = false, bool kSmallG = false>
__global__ __launch_bounds__(128, 4)
void gqa_decode_tc_splitk_fp16_sm80_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tok_to_seq_or_qstart,
    const int32_t* __restrict__ query_positions, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t sliding_window, int32_t max_dense_kv_len,
    float softmax_scale, bool is_causal, int32_t max_splits) {
  constexpr int kVecsD = kDim / 8;
  constexpr int kDw = (kDim == 512) ? 4 : ((kDim == 256) ? 2 : 1);
  constexpr int kKw = 4 / kDw;     // 4 (D=128), 2 (D=256), 1 (D=512)
  constexpr int kTile = kKw * 16;  // 64 (D=128), 32 (D=256), 16 (D=512)
  constexpr int kMaxG = kSmallG ? 8 : 16;
  constexpr int kOBlocks = 16;     // 128 dims/warp -> 32 regs (kSmallG) or 64 regs!
  constexpr int kC8Shift = (kDim == 512) ? 6 : ((kDim == 256) ? 5 : 4);
  constexpr int kC8Mask = kVecsD - 1;

  extern __shared__ __align__(16) uint8_t sm_raw[];
  auto& sm = *reinterpret_cast<GqaTcSmem<kDim, kSmallG>*>(sm_raw);

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || kvh >= num_kv_heads) return;

  int32_t seq_idx = 0, kv_start = 0, kv_end = 0;
  if (!tc_resolve_kv_window<kIsQsaMode>(tok, seq_lens, tok_to_seq_or_qstart,
                                        query_positions, num_seqs,
                                        sliding_window, max_dense_kv_len,
                                        is_causal, seq_idx, kv_start, kv_end)) {
    return;
  }

  const int32_t kv_span = max(0, kv_end - kv_start);
  const int32_t live_splits = tc_active_splits(kv_span, max_splits);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;

  if (kv_span == 0) {
    if (sp == 0) {
      for (int32_t h = 0; h < gqa_ratio; ++h) {
        const size_t qh =
            static_cast<size_t>(tok) * num_q_heads + kvh * gqa_ratio + h;
        for (int32_t d = tid; d < kDim; d += 128) {
          output[qh * kDim + d] = __float2half(0.0f);
        }
      }
    }
    return;
  }

  if (sp >= live_splits) return;

  const size_t q_base_head =
      static_cast<size_t>(tok) * num_q_heads + static_cast<size_t>(kvh) * gqa_ratio;

  int32_t pos_beg = kv_start;
  int32_t pos_end = kv_end;
  if (live_splits > 1) {
    const int32_t raw_per = (kv_span + live_splits - 1) / live_splits;
    const int32_t per_split = (raw_per + 15) & ~15;
    pos_beg = kv_start + sp * per_split;
    pos_end = min(kv_end, pos_beg + per_split);
    if (pos_beg >= kv_end) {
      if (tid < gqa_ratio) {
        const size_t qh = q_base_head + static_cast<size_t>(tid);
        part_lse[qh * max_splits + sp] = kTcNegInf;
      }
      return;
    }
  }

  // Stage Q[gqa_ratio, kDim] into XOR-swizzled SMEM; zero-store padded rows
  // directly in SMEM to avoid clogging the cp.async queue with dummy ops.
#pragma unroll 1
  for (int v = tid; v < kMaxG * kVecsD; v += 128) {
    const int r = v >> kC8Shift;
    const int c8 = v & kC8Mask;
    uint4* dst_q = &sm.s_q[tc_swiz8<kVecsD>(r, c8)];
    if (r < gqa_ratio) {
      cp_async16_cg_zfill(dst_q, q + (q_base_head + r) * kDim + c8 * 8, true);
    } else {
      *dst_q = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cp_async_commit();

  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int32_t bs_shift = bs_pow2 ? (__ffs(block_size) - 1) : 0;
  const int32_t bs_mask = block_size - 1;
  const size_t tok_stride = static_cast<size_t>(num_kv_heads) * kDim;
  const int32_t my_r0 = tid >> kC8Shift;
  const int32_t my_c8 = tid & kC8Mask;
  const size_t col_off =
      static_cast<size_t>(kvh) * kDim + static_cast<size_t>(my_c8) * 8u;
  constexpr int kRowsPerStep = 128 / kVecsD;        // 8 for D=128, 4 for D=256
  constexpr int kLoadIters = kTile / kRowsPerStep;  // 8 for both D=128 & D=256!

  auto issue_buf = [&](int32_t tile_beg, uint4* dst, const half* cache) {
#pragma unroll 2
    for (int it = 0; it < kLoadIters; ++it) {
      const int c = my_r0 + it * kRowsPerStep;
      const int32_t pos = tile_beg + c;
      const bool ok = (pos < pos_end);
      const half* gp = cache;
      if (ok) {
        const int32_t bidx = bs_pow2 ? (pos >> bs_shift) : (pos / block_size);
        const int32_t boff = bs_pow2 ? (pos & bs_mask) : (pos % block_size);
        const int32_t blk = __ldg(bt + bidx);
        gp = cache +
             (static_cast<size_t>(blk) * block_size + boff) * tok_stride +
             col_off;
      }
      cp_async16_cg_zfill(&dst[tc_swiz8<kVecsD>(c, my_c8)], gp, ok);
    }
    cp_async_commit();
  };

  const int32_t tok_cnt = pos_end - pos_beg;
  const int32_t n_tiles = (tok_cnt + kTile - 1) / kTile;
  issue_buf(pos_beg, sm.kv.s_k, k_cache);
  if constexpr (!kEqV) {
    // Overlap V[0] with Q + K[0] right from cycle 0!
    issue_buf(pos_beg, sm.kv.s_v, v_cache);
  } else if (n_tiles > 1) {
    issue_buf(pos_beg + kTile, sm.kv.s_v, k_cache);
  }

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t kw = (kDw == 4) ? 0 : ((kDw == 2) ? (warp >> 1) : warp);
  const int32_t dw = (kDw == 4) ? warp : ((kDw == 2) ? (warp & 1) : 0);
  const int32_t kv_off = kw * 16;
  const int32_t d_c8_base = dw * 16;

  const int32_t q_r = kSmallG ? (lane & 7) : (lane & 15);
  const int32_t q_c4 = lane >> 3;
  const int32_t l_hi = lane >> 4;
  const int32_t kb_r = kv_off + ((lane >> 4) * 8) + (lane & 7);
  const int32_t kb_c = (lane >> 3) & 1;
  const int32_t v_r = kv_off + (lane & 15);
  const float l2s = softmax_scale * kTcLog2E;

  float o[kOBlocks][kSmallG ? 2 : 4];
#pragma unroll
  for (int db = 0; db < kOBlocks; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f;
    if constexpr (!kSmallG) {
      o[db][2] = 0.0f; o[db][3] = 0.0f;
    }
  }
  float m0 = kTcNegInf, m1 = kTcNegInf;
  float l0 = 0.0f, l1 = 0.0f;

  // Wait for Q + K[0] to land while V[0] (or K[1] for kEqV) streams in!
  if constexpr (!kEqV) {
    cp_async_wait<1>();
  } else if (n_tiles > 1) {
    cp_async_wait<1>();
  } else {
    cp_async_wait<0>();
  }
  __syncthreads();

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    const int32_t tile_beg = pos_beg + ti * kTile;
    const bool has_nxt = (ti + 1 < n_tiles);
    uint4* const k_cur = kEqV ? ((ti & 1) ? sm.kv.s_v : sm.kv.s_k) : sm.kv.s_k;
    uint4* const v_cur = kEqV ? k_cur : sm.kv.s_v;

    if constexpr (kEqV) {
      if (ti > 0 && has_nxt) {
        uint4* const k_nxt = (ti & 1) ? sm.kv.s_k : sm.kv.s_v;
        issue_buf(tile_beg + kTile, k_nxt, k_cache);
      }
    }

    // 1. Q[kMaxG, 128] @ K_warp[16, 128]^T -> s[2][2 or 4]
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    if constexpr (kSmallG) {
#pragma unroll 1
      for (int ks = 0; ks < 8; ks += 2) {
        const int c8 = d_c8_base + ks * 2;
        const uint4 qa = tc_ldmatrix_x4<false>(
            smem_u32_addr(&sm.s_q[tc_swiz8<kVecsD>(q_r, c8 + q_c4)]));
        const uint4 kb0 = tc_ldmatrix_x4<false>(
            smem_u32_addr(&k_cur[tc_swiz8<kVecsD>(kb_r, c8 + kb_c)]));
        const uint4 kb1 = tc_ldmatrix_x4<false>(
            smem_u32_addr(&k_cur[tc_swiz8<kVecsD>(kb_r, c8 + 2 + kb_c)]));
        float t2 = 0.f, t3 = 0.f;
        tc_mma_m16n8k16_f16(s00, s01, t2, t3, qa.x, 0u, qa.y, 0u, kb0.x, kb0.y);
        t2 = 0.f; t3 = 0.f;
        tc_mma_m16n8k16_f16(s10, s11, t2, t3, qa.x, 0u, qa.y, 0u, kb0.z, kb0.w);
        t2 = 0.f; t3 = 0.f;
        tc_mma_m16n8k16_f16(s00, s01, t2, t3, qa.z, 0u, qa.w, 0u, kb1.x, kb1.y);
        t2 = 0.f; t3 = 0.f;
        tc_mma_m16n8k16_f16(s10, s11, t2, t3, qa.z, 0u, qa.w, 0u, kb1.z, kb1.w);
      }
    } else {
#pragma unroll 1
      for (int ks = 0; ks < 8; ++ks) {
        const int c8 = d_c8_base + ks * 2;
        const uint4 qa = tc_ldmatrix_x4<false>(
            smem_u32_addr(&sm.s_q[tc_swiz8<kVecsD>(q_r, c8 + l_hi)]));
        const uint4 kb = tc_ldmatrix_x4<false>(
            smem_u32_addr(&k_cur[tc_swiz8<kVecsD>(kb_r, c8 + kb_c)]));
        tc_mma_m16n8k16_f16(s00, s01, s02, s03, qa.x, qa.y, qa.z, qa.w, kb.x,
                            kb.y);
        tc_mma_m16n8k16_f16(s10, s11, s12, s13, qa.x, qa.y, qa.z, qa.w, kb.z,
                            kb.w);
      }
    }

    if constexpr (kDw > 1) {
      sm.kv.s_sred[kw][dw][g][2 * t + 0] = s00;
      sm.kv.s_sred[kw][dw][g][2 * t + 1] = s01;
      sm.kv.s_sred[kw][dw][g][8 + 2 * t + 0] = s10;
      sm.kv.s_sred[kw][dw][g][8 + 2 * t + 1] = s11;
      if constexpr (!kSmallG) {
        sm.kv.s_sred[kw][dw][g + 8][2 * t + 0] = s02;
        sm.kv.s_sred[kw][dw][g + 8][2 * t + 1] = s03;
        sm.kv.s_sred[kw][dw][g + 8][8 + 2 * t + 0] = s12;
        sm.kv.s_sred[kw][dw][g + 8][8 + 2 * t + 1] = s13;
      }
    }

    if constexpr (!kEqV) {
      // Wait for V[ti] AND synchronize s_k consumption (+ s_sred for D=256/512) in 1 barrier!
      cp_async_wait<0>();
      __syncthreads();
      // Overlap K[ti+1] cp.async.cg with Softmax + P @ V[ti]!
      if (has_nxt) {
        issue_buf(tile_beg + kTile, sm.kv.s_k, k_cache);
      }
    } else if constexpr (kDw > 1) {
      __syncthreads();
    }

    if constexpr (kDw == 2) {
      const int other = dw ^ 1;
      s00 += sm.kv.s_sred[kw][other][g][2 * t + 0];
      s01 += sm.kv.s_sred[kw][other][g][2 * t + 1];
      s10 += sm.kv.s_sred[kw][other][g][8 + 2 * t + 0];
      s11 += sm.kv.s_sred[kw][other][g][8 + 2 * t + 1];
      if constexpr (!kSmallG) {
        s02 += sm.kv.s_sred[kw][other][g + 8][2 * t + 0];
        s03 += sm.kv.s_sred[kw][other][g + 8][2 * t + 1];
        s12 += sm.kv.s_sred[kw][other][g + 8][8 + 2 * t + 0];
        s13 += sm.kv.s_sred[kw][other][g + 8][8 + 2 * t + 1];
      }
    } else if constexpr (kDw == 4) {
      s00 = (sm.kv.s_sred[0][0][g][2 * t + 0] + sm.kv.s_sred[0][1][g][2 * t + 0]) +
            (sm.kv.s_sred[0][2][g][2 * t + 0] + sm.kv.s_sred[0][3][g][2 * t + 0]);
      s01 = (sm.kv.s_sred[0][0][g][2 * t + 1] + sm.kv.s_sred[0][1][g][2 * t + 1]) +
            (sm.kv.s_sred[0][2][g][2 * t + 1] + sm.kv.s_sred[0][3][g][2 * t + 1]);
      s10 = (sm.kv.s_sred[0][0][g][8 + 2 * t + 0] + sm.kv.s_sred[0][1][g][8 + 2 * t + 0]) +
            (sm.kv.s_sred[0][2][g][8 + 2 * t + 0] + sm.kv.s_sred[0][3][g][8 + 2 * t + 0]);
      s11 = (sm.kv.s_sred[0][0][g][8 + 2 * t + 1] + sm.kv.s_sred[0][1][g][8 + 2 * t + 1]) +
            (sm.kv.s_sred[0][2][g][8 + 2 * t + 1] + sm.kv.s_sred[0][3][g][8 + 2 * t + 1]);
      if constexpr (!kSmallG) {
        s02 = (sm.kv.s_sred[0][0][g + 8][2 * t + 0] + sm.kv.s_sred[0][1][g + 8][2 * t + 0]) +
              (sm.kv.s_sred[0][2][g + 8][2 * t + 0] + sm.kv.s_sred[0][3][g + 8][2 * t + 0]);
        s03 = (sm.kv.s_sred[0][0][g + 8][2 * t + 1] + sm.kv.s_sred[0][1][g + 8][2 * t + 1]) +
              (sm.kv.s_sred[0][2][g + 8][2 * t + 1] + sm.kv.s_sred[0][3][g + 8][2 * t + 1]);
        s12 = (sm.kv.s_sred[0][0][g + 8][8 + 2 * t + 0] + sm.kv.s_sred[0][1][g + 8][8 + 2 * t + 0]) +
              (sm.kv.s_sred[0][2][g + 8][8 + 2 * t + 0] + sm.kv.s_sred[0][3][g + 8][8 + 2 * t + 0]);
        s13 = (sm.kv.s_sred[0][0][g + 8][8 + 2 * t + 1] + sm.kv.s_sred[0][1][g + 8][8 + 2 * t + 1]) +
              (sm.kv.s_sred[0][2][g + 8][8 + 2 * t + 1] + sm.kv.s_sred[0][3][g + 8][8 + 2 * t + 1]);
      }
    }

    // 2. Mask out-of-bounds KV positions in this warp's 16-token slice
    const int32_t warp_lim = pos_end - (tile_beg + kv_off);
    if (warp_lim > 0) {
      if (warp_lim < 16) {
        const int c0 = 2 * t;
        const int c1 = c0 + 1;
        const int c2 = 8 + c0;
        const int c3 = c2 + 1;
        if (c0 >= warp_lim) { s00 = kTcNegInf; s02 = kTcNegInf; }
        if (c1 >= warp_lim) { s01 = kTcNegInf; s03 = kTcNegInf; }
        if (c2 >= warp_lim) { s10 = kTcNegInf; s12 = kTcNegInf; }
        if (c3 >= warp_lim) { s11 = kTcNegInf; s13 = kTcNegInf; }
      }

      float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      const float nm0 = fmaxf(m0, rm0);
      const float nm0_sc = (nm0 > -1e25f) ? (nm0 * l2s) : 0.0f;

      if constexpr (kSmallG) {
        if (__any_sync(0xffffffffu, nm0 != m0)) {
          const float so0 =
              (nm0 == m0)
                  ? 1.0f
                  : ((m0 > -1e25f) ? tc_fast_exp2f(fmaf(m0, l2s, -nm0_sc))
                                   : 0.0f);
          l0 *= so0;
#pragma unroll
          for (int db = 0; db < kOBlocks; ++db) {
            o[db][0] *= so0;
            o[db][1] *= so0;
          }
        }
        const float e00 = (s00 > -1e25f) ? tc_fast_exp2f(fmaf(s00, l2s, -nm0_sc)) : 0.0f;
        const float e01 = (s01 > -1e25f) ? tc_fast_exp2f(fmaf(s01, l2s, -nm0_sc)) : 0.0f;
        const float e10 = (s10 > -1e25f) ? tc_fast_exp2f(fmaf(s10, l2s, -nm0_sc)) : 0.0f;
        const float e11 = (s11 > -1e25f) ? tc_fast_exp2f(fmaf(s11, l2s, -nm0_sc)) : 0.0f;
        float pl0 = (e00 + e01) + (e10 + e11);
        pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
        pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
        l0 += pl0;
        m0 = nm0;
        const uint32_t pa0 = tc_pack_f2h2(e00, e01);
        const uint32_t pa2 = tc_pack_f2h2(e10, e11);
#pragma unroll
        for (int db = 0; db < kOBlocks; db += 2) {
          const uint4 vb = tc_ldmatrix_x4<true>(
              smem_u32_addr(&v_cur[tc_swiz8<kVecsD>(v_r, d_c8_base + db + l_hi)]));
          float t2 = 0.f, t3 = 0.f;
          tc_mma_m16n8k16_f16(o[db + 0][0], o[db + 0][1], t2, t3, pa0, 0u, pa2,
                              0u, vb.x, vb.y);
          t2 = 0.f; t3 = 0.f;
          tc_mma_m16n8k16_f16(o[db + 1][0], o[db + 1][1], t2, t3, pa0, 0u, pa2,
                              0u, vb.z, vb.w);
        }
      } else {
        float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        const float nm1 = fmaxf(m1, rm1);
        const float nm1_sc = (nm1 > -1e25f) ? (nm1 * l2s) : 0.0f;
        if (__any_sync(0xffffffffu, (nm0 != m0) || (nm1 != m1))) {
          const float so0 =
              (nm0 == m0)
                  ? 1.0f
                  : ((m0 > -1e25f) ? tc_fast_exp2f(fmaf(m0, l2s, -nm0_sc))
                                   : 0.0f);
          const float so1 =
              (nm1 == m1)
                  ? 1.0f
                  : ((m1 > -1e25f) ? tc_fast_exp2f(fmaf(m1, l2s, -nm1_sc))
                                   : 0.0f);
          l0 *= so0;
          l1 *= so1;
#pragma unroll
          for (int db = 0; db < kOBlocks; ++db) {
            o[db][0] *= so0; o[db][1] *= so0;
            o[db][2] *= so1; o[db][3] *= so1;
          }
        }
        const float e00 = (s00 > -1e25f) ? tc_fast_exp2f(fmaf(s00, l2s, -nm0_sc)) : 0.0f;
        const float e01 = (s01 > -1e25f) ? tc_fast_exp2f(fmaf(s01, l2s, -nm0_sc)) : 0.0f;
        const float e02 = (s02 > -1e25f) ? tc_fast_exp2f(fmaf(s02, l2s, -nm1_sc)) : 0.0f;
        const float e03 = (s03 > -1e25f) ? tc_fast_exp2f(fmaf(s03, l2s, -nm1_sc)) : 0.0f;
        const float e10 = (s10 > -1e25f) ? tc_fast_exp2f(fmaf(s10, l2s, -nm0_sc)) : 0.0f;
        const float e11 = (s11 > -1e25f) ? tc_fast_exp2f(fmaf(s11, l2s, -nm0_sc)) : 0.0f;
        const float e12 = (s12 > -1e25f) ? tc_fast_exp2f(fmaf(s12, l2s, -nm1_sc)) : 0.0f;
        const float e13 = (s13 > -1e25f) ? tc_fast_exp2f(fmaf(s13, l2s, -nm1_sc)) : 0.0f;

        float pl0 = (e00 + e01) + (e10 + e11);
        float pl1 = (e02 + e03) + (e12 + e13);
        pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
        pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
        pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
        pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
        l0 += pl0;
        l1 += pl1;
        m0 = nm0;
        m1 = nm1;

        const uint32_t pa0 = tc_pack_f2h2(e00, e01);
        const uint32_t pa1 = tc_pack_f2h2(e02, e03);
        const uint32_t pa2 = tc_pack_f2h2(e10, e11);
        const uint32_t pa3 = tc_pack_f2h2(e12, e13);

        // 3. P[16, 16] @ V_warp[16, 128] -> o[16][4] (sequential db keeps regs <= 128!)
#pragma unroll
        for (int db = 0; db < kOBlocks; db += 2) {
          const uint4 vb = tc_ldmatrix_x4<true>(
              smem_u32_addr(&v_cur[tc_swiz8<kVecsD>(v_r, d_c8_base + db + l_hi)]));
          tc_mma_m16n8k16_f16(o[db + 0][0], o[db + 0][1], o[db + 0][2],
                              o[db + 0][3], pa0, pa1, pa2, pa3, vb.x, vb.y);
          tc_mma_m16n8k16_f16(o[db + 1][0], o[db + 1][1], o[db + 1][2],
                              o[db + 1][3], pa0, pa1, pa2, pa3, vb.z, vb.w);
        }
      }
    }

    if (has_nxt) {
      cp_async_wait<0>();
      __syncthreads();
      if constexpr (!kEqV) {
        issue_buf(tile_beg + kTile, sm.kv.s_v, v_cache);
      }
    }
  }

  // Final epilogue: D=512 (kKw==1) owns disjoint 128-dim slices per warp so it
  // writes directly from registers (0 extra barriers, 0 SMEM merge traffic);
  // D=128/256 (kKw>1) merge partial K-warps inside reused SMEM.
  const int32_t d_off = dw * 128;
  if constexpr (kKw == 1) {
    auto emit_row = [&]<int kHalf>(int32_t h, float m_val, float l_val) {
      if (h >= gqa_ratio) return;
      const size_t q_head_idx = q_base_head + static_cast<size_t>(h);
      const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      if (live_splits == 1) {
        const half* g_row =
            (gate != nullptr) ? (gate + q_head_idx * kDim) : nullptr;
        half* o_row = output + q_head_idx * kDim;
#pragma unroll
        for (int db = 0; db < kOBlocks; ++db) {
          const int32_t d0 = d_off + db * 8 + 2 * t;
          const float v0 = o[db][kHalf * 2 + 0] * inv_l;
          const float v1 = o[db][kHalf * 2 + 1] * inv_l;
          o_row[d0 + 0] = (g_row != nullptr)
                              ? tc_apply_gate_f32(v0, __ldg(g_row + d0 + 0))
                              : __float2half(v0);
          o_row[d0 + 1] = (g_row != nullptr)
                              ? tc_apply_gate_f32(v1, __ldg(g_row + d0 + 1))
                              : __float2half(v1);
        }
      } else {
        const size_t slot = q_head_idx * max_splits + sp;
        if (dw == 0 && t == 0) {
          part_lse[slot] =
              (l_val > 0.0f) ? (m_val * softmax_scale + __logf(l_val))
                             : kTcNegInf;
        }
        float* po_row = part_o + slot * kDim;
#pragma unroll
        for (int db = 0; db < kOBlocks; ++db) {
          const int32_t d0 = d_off + db * 8 + 2 * t;
          *reinterpret_cast<float2*>(po_row + d0) =
              make_float2(o[db][kHalf * 2 + 0] * inv_l,
                          o[db][kHalf * 2 + 1] * inv_l);
        }
      }
    };
    emit_row.template operator()<0>(g, m0, l0);
    if constexpr (!kSmallG) {
      emit_row.template operator()<1>(g + 8, m1, l1);
    }
    return;
  }

  __syncthreads();
  if (dw == 0 && t == 0) {
    if (g < gqa_ratio) {
      sm.merge.s_wm[kw][g] = (l0 > 0.0f) ? (m0 * softmax_scale) : kTcNegInf;
      sm.merge.s_wl[kw][g] = l0;
    }
    if constexpr (!kSmallG) {
      if (g + 8 < gqa_ratio) {
        sm.merge.s_wm[kw][g + 8] = (l1 > 0.0f) ? (m1 * softmax_scale) : kTcNegInf;
        sm.merge.s_wl[kw][g + 8] = l1;
      }
    }
  }
  if (g < gqa_ratio) {
#pragma unroll
    for (int db = 0; db < kOBlocks; ++db) {
      const int32_t d0 = d_off + db * 8 + 2 * t;
      *reinterpret_cast<float2*>(&sm.merge.s_wo[kw][g][d0]) =
          make_float2(o[db][0], o[db][1]);
    }
  }
  if constexpr (!kSmallG) {
    if (g + 8 < gqa_ratio) {
#pragma unroll
      for (int db = 0; db < kOBlocks; ++db) {
        const int32_t d0 = d_off + db * 8 + 2 * t;
        *reinterpret_cast<float2*>(&sm.merge.s_wo[kw][g + 8][d0]) =
            make_float2(o[db][2], o[db][3]);
      }
    }
  }
  __syncthreads();

  for (int32_t h = 0; h < gqa_ratio; ++h) {
    float m_max = kTcNegInf;
#pragma unroll
    for (int w = 0; w < kKw; ++w) m_max = fmaxf(m_max, sm.merge.s_wm[w][h]);

    float w_sc[kKw];
    float l_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kKw; ++w) {
      const float lw = sm.merge.s_wl[w][h];
      const float mw = sm.merge.s_wm[w][h];
      const float e = (lw > 0.0f && m_max > -1e25f) ? __expf(mw - m_max) : 0.0f;
      w_sc[w] = e;
      l_sum += lw * e;
    }

    const size_t q_head_idx = q_base_head + static_cast<size_t>(h);
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    if (live_splits == 1) {
      const half* g_row = (gate != nullptr) ? (gate + q_head_idx * kDim) : nullptr;
      half* o_row = output + q_head_idx * kDim;
      for (int32_t d = tid; d < kDim; d += 128) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < kKw; ++w) {
          if (w_sc[w] > 0.0f) acc = fmaf(w_sc[w], sm.merge.s_wo[w][h][d], acc);
        }
        const float val = acc * inv_l;
        o_row[d] = (g_row != nullptr) ? tc_apply_gate_f32(val, __ldg(g_row + d))
                                      : __float2half(val);
      }
    } else {
      const size_t slot = q_head_idx * max_splits + sp;
      if (tid == 0) {
        part_lse[slot] = (l_sum > 0.0f) ? (m_max + __logf(l_sum)) : kTcNegInf;
      }
      float* po_row = part_o + slot * kDim;
      for (int32_t d = tid * 2; d < kDim; d += 256) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int w = 0; w < kKw; ++w) {
          if (w_sc[w] > 0.0f) {
            const float2 fv =
                *reinterpret_cast<const float2*>(&sm.merge.s_wo[w][h][d]);
            a0 = fmaf(w_sc[w], fv.x, a0);
            a1 = fmaf(w_sc[w], fv.y, a1);
          }
        }
        *reinterpret_cast<float2*>(po_row + d) =
            make_float2(a0 * inv_l, a1 * inv_l);
      }
    }
  }
}

}  // namespace onecat::sm80::gqa_tc_detail

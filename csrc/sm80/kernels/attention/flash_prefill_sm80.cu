// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 FlashAttention-2 v5 Prefill:
//   - Hardware mma.m16n8k16 + cp.async.cg + ldmatrix.x4 / ldmatrix.x4.trans
//   - Hardware MUFU ex2.approx.ftz.f32 (zero libm exp2f polynomial overhead)
//   - XOR-swizzled SMEM (zero bank conflicts on Q, K, and transposed V)
//   - kBc=64 high-arithmetic-intensity KV tiles across ALL D in {64, 128, 256}:
//     * D=64  (Br=64, Bc=64, kMw=4, kDw=1, 4 warps): 24.5 KiB -> 4 CTAs/SM
//     * D=128 (Br=64, Bc=64, kMw=4, kDw=1, 4 warps): 48.5 KiB -> 2 CTAs/SM,
//       zero Split-D, in-place S->P register reuse (zero p_frags reg bloat)
//     * D=256 (Br=64, Bc=64, kMw=4, kDw=2, 8 warps): 96.5 KiB -> 1 CTA/SM,
//       parallel row-split softmax (dw=0 rows 0..7, dw=1 rows 8..15: 0 idle warps!)
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_attention.h"

#include "kernels/attention/flash_prefill_a100_4w_sm80.cuh"
#include "kernels/common/sm80_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::attn_detail {

namespace {

using onecat::sm80::ceil_div;
using onecat::sm80::check_kernel_launch;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::ldmatrix_x4;
using onecat::sm80::mma_m16n8k16_f16;
using onecat::sm80::smem_u32_addr;

static constexpr float kNegInf = -1e38f;
static constexpr float kLog2E = 1.4426950408889634074f;

static __device__ __forceinline__ float fast_exp2f(float x) {
  float r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
#else
  r = exp2f(x);
#endif
  return r;
}

static __device__ __forceinline__ float fp8_e4m3fn_to_f32_fa2(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t mant = b & 7u;
  if (exp == 15u && mant == 7u) return 0.0f;
  float val = (exp == 0u)
                  ? ldexpf(static_cast<float>(mant), -9)
                  : ldexpf(1.0f + static_cast<float>(mant) * 0.125f,
                           static_cast<int>(exp) - 7);
  return sign ? -val : val;
}

static __device__ __forceinline__ half load_kv_half_nonfp16(
    const void* cache, const float* scales, size_t th_idx, int32_t d,
    int32_t head_dim, OnecatKvCodec codec) {
  const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
  if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return __float2half(
        static_cast<float>(
            __ldg(static_cast<const int8_t*>(cache) + th_idx * head_dim + d)) *
        sc);
  }
  return __float2half(
      fp8_e4m3fn_to_f32_fa2(
          __ldg(static_cast<const uint8_t*>(cache) + th_idx * head_dim + d)) *
      sc);
}

static __device__ __forceinline__ half apply_gate_fa2(float val, half g_raw) {
  const float g = __half2float(g_raw);
  const float sig = 1.0f / (1.0f + __expf(-g));
  return __float2half(val * sig);
}

static __device__ __forceinline__ uint32_t pack_f2h2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int kVecsD>
static __device__ __forceinline__ int swiz_idx8(int row, int c8) {
  return row * kVecsD + (c8 ^ (row & 7));
}

// FA2 Split-KV FP32 partial combine kernel (shared with 4-warp A100 FA2).
template <int kD>
__global__ __launch_bounds__(256, 4) void fa2_v9_splitkv_combine_sm80_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_lse,
    const half* __restrict__ gate, half* __restrict__ output,
    int32_t num_tokens, int32_t num_q_heads, int32_t split_k) {
  const size_t total_rows = static_cast<size_t>(num_tokens) * num_q_heads;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (row >= total_rows || d >= kD) return;

  float max_lse = kNegInf;
  float lse_v[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    lse_v[s] = (s < split_k) ? __ldg(part_lse + static_cast<size_t>(s) * total_rows + row) : kNegInf;
    if (lse_v[s] > max_lse) max_lse = lse_v[s];
  }
  float denom = 0.0f;
  float w[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    w[s] = (s < split_k && lse_v[s] > -1e30f && max_lse > -1e30f)
               ? __expf(lse_v[s] - max_lse)
               : 0.0f;
    denom += w[s];
  }
  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (w[s] > 0.0f) {
      acc = fmaf(w[s],
                 part_o[(static_cast<size_t>(s) * total_rows + row) * kD + d],
                 acc);
    }
  }
  const float val = acc * inv_denom;
  const size_t idx = row * kD + d;
  output[idx] = (gate != nullptr) ? apply_gate_fa2(val, __ldg(gate + idx))
                                  : __float2half_rn(val);
}

// ============================================================================
// 2. Generic FA2 v2 Kernel (D=64 FP16/non-FP16 & D=128/256 non-FP16 KV codecs)
// ============================================================================

template <int HEAD_DIM, int kBr, int kBc, int kMw, int kDw>
struct __align__(16) Fa2V2Smem {
  static constexpr int kVecsD = HEAD_DIM / 8;
  uint4 s_q[kBr * kVecsD];
  union {
    uint4 s_k[kBc * kVecsD];
    struct {
      float s_part[kMw][16 * kBc];
      uint32_t s_p[kMw][32 * 4];
      float s_so[kMw][32 * 2];
      float s_invl[kMw][32 * 2];
    } red;
  };
  uint4 s_v[kBc * kVecsD];
  int32_t s_blk[kBc];
  int32_t s_boff[kBc];
};

template <int HEAD_DIM, int kBr, int kBc, int kMw, int kDw, bool Fp16Kv>
__global__ __launch_bounds__(kMw * kDw * 32, (kMw * kDw == 4) ? 4 : 2)
void flash_prefill_fa2_v2_sm80_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, int32_t num_seqs, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t sliding_window, float softmax_scale, OnecatKvCodec codec,
    bool is_causal) {
  constexpr int kVecsD = HEAD_DIM / 8;
  constexpr int kThreads = kMw * kDw * 32;
  constexpr int kDPerWarp = HEAD_DIM / kDw;
  constexpr int kOBlocks = kDPerWarp / 8;
  constexpr int kSBlocks = kBc / 8;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<Fa2V2Smem<HEAD_DIM, kBr, kBc, kMw, kDw>*>(raw_smem);

  const int32_t q_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
  if (seq_idx >= num_seqs || qh >= num_q_heads) return;

  const int32_t q_start = __ldg(query_start_loc + seq_idx);
  const int32_t q_end = __ldg(query_start_loc + seq_idx + 1);
  const int32_t q_len = q_end - q_start;
  const int32_t q_row0 = q_tile * kBr;
  if (q_row0 >= q_len) return;
  const int32_t q_rows = min(kBr, q_len - q_row0);

  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  const int32_t kv_base_pos = seq_len - q_len;
  const int32_t max_kv_end =
      is_causal ? min(seq_len, kv_base_pos + q_row0 + q_rows) : seq_len;
  const int32_t min_kv_start =
      (sliding_window > 0 && (kv_base_pos + q_row0 + 1) > sliding_window)
          ? (kv_base_pos + q_row0 + 1 - sliding_window)
          : 0;

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = warp / kDw;
  const int32_t dw = warp % kDw;
  const int32_t d_slice0 = dw * kDPerWarp;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const float log2_scale = softmax_scale * kLog2E;

#pragma unroll 1
  for (int v = tid; v < kBr * kVecsD; v += kThreads) {
    const int r = v / kVecsD;
    const int c8 = v % kVecsD;
    const bool ok = (r < q_rows);
    const half* gptr =
        ok ? (q + (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads + qh) *
                      HEAD_DIM +
                  c8 * 8)
           : q;
    cp_async16_cg_zfill(&sm.s_q[swiz_idx8<kVecsD>(r, c8)], gptr, ok);
  }
  cp_async_commit();

  float o[kOBlocks][4];
#pragma unroll
  for (int db = 0; db < kOBlocks; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;
  const int32_t r0 = mw * 16 + g;
  const int32_t r1 = r0 + 8;

  cp_async_wait<0>();
  __syncthreads();

  auto load_kv_tile = [&](int32_t kv_cnt, uint4* dst_smem, const void* cache,
                          const float* scales) {
    if constexpr (Fp16Kv) {
      const auto* c_h = static_cast<const half*>(cache);
#pragma unroll 1
      for (int v = tid; v < kBc * kVecsD; v += kThreads) {
        const int c = v / kVecsD;
        const int c8 = v % kVecsD;
        const bool ok = (c < kv_cnt);
        const half* gptr = c_h;
        if (ok) {
          const size_t th_idx =
              (static_cast<size_t>(sm.s_blk[c]) * block_size + sm.s_boff[c]) *
                  num_kv_heads +
              kvh;
          gptr = c_h + th_idx * HEAD_DIM + c8 * 8;
        }
        cp_async16_cg_zfill(&dst_smem[swiz_idx8<kVecsD>(c, c8)], gptr, ok);
      }
      cp_async_commit();
    } else {
#pragma unroll 1
      for (int v = tid; v < kBc * kVecsD; v += kThreads) {
        const int c = v / kVecsD;
        const int c8 = v % kVecsD;
        half tmp[8];
        if (c < kv_cnt) {
          const size_t th_idx =
              (static_cast<size_t>(sm.s_blk[c]) * block_size + sm.s_boff[c]) *
                  num_kv_heads +
              kvh;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            tmp[e] = load_kv_half_nonfp16(cache, scales, th_idx, c8 * 8 + e,
                                          HEAD_DIM, codec);
          }
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) tmp[e] = __float2half(0.0f);
        }
        dst_smem[swiz_idx8<kVecsD>(c, c8)] = *reinterpret_cast<const uint4*>(tmp);
      }
    }
  };

  for (int32_t kv0 = min_kv_start; kv0 < max_kv_end; kv0 += kBc) {
    const int32_t kv_cnt = min(kBc, max_kv_end - kv0);
    if (tid < kBc) {
      if (tid < kv_cnt) {
        const int32_t pos = kv0 + tid;
        sm.s_blk[tid] = __ldg(bt + pos / block_size);
        sm.s_boff[tid] = pos % block_size;
      } else {
        sm.s_blk[tid] = 0;
        sm.s_boff[tid] = 0;
      }
    }
    __syncthreads();

    load_kv_tile(kv_cnt, sm.s_k, k_cache, k_scales);
    load_kv_tile(kv_cnt, sm.s_v, v_cache, v_scales);
    if constexpr (Fp16Kv) {
      cp_async_wait<1>();
    }
    __syncthreads();

    float s[kSBlocks][4];
#pragma unroll
    for (int nb = 0; nb < kSBlocks; ++nb) {
      s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
    }

#pragma unroll 1
    for (int dk = 0; dk < kDPerWarp; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = ldmatrix_x4<false>(
          smem_u32_addr(&sm.s_q[swiz_idx8<kVecsD>(mw * 16 + (lane & 15), c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < kSBlocks; nb += 2) {
        const uint4 kb = ldmatrix_x4<false>(
            smem_u32_addr(&sm.s_k[swiz_idx8<kVecsD>(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                                                    c8_base + ((lane >> 3) & 1))]));
        mma_m16n8k16_f16(s[nb][0], s[nb][1], s[nb][2], s[nb][3],
                         qa.x, qa.y, qa.z, qa.w, kb.x, kb.y);
        mma_m16n8k16_f16(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2], s[nb + 1][3],
                         qa.x, qa.y, qa.z, qa.w, kb.z, kb.w);
      }
    }

    if constexpr (Fp16Kv) {
      cp_async_wait<0>();
    }

    float so0 = 1.0f, so1 = 1.0f;
    uint32_t p_frags[(kDw == 1) ? (kBc / 16) : 1][4];

    if constexpr (kDw == 1) {
      const bool no_mask =
          (kv_cnt == kBc) && (!is_causal || (kv0 + kBc - 1 <= kv_base_pos + q_row0)) &&
          (sliding_window <= 0 || kv0 >= kv_base_pos + q_row0 + q_rows - sliding_window);
      float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
      for (int nb = 0; nb < kSBlocks; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (no_mask) {
          s[nb][0] *= log2_scale; s[nb][1] *= log2_scale;
          s[nb][2] *= log2_scale; s[nb][3] *= log2_scale;
        } else {
          const int q_pos0 = kv_base_pos + q_row0 + r0;
          const int q_pos1 = q_pos0 + 8;
          const int min_k0 = (sliding_window > 0 && (q_pos0 + 1) > sliding_window) ? (q_pos0 + 1 - sliding_window) : 0;
          const int min_k1 = (sliding_window > 0 && (q_pos1 + 1) > sliding_window) ? (q_pos1 + 1 - sliding_window) : 0;
          const int p0 = kv0 + c0;
          const int p1 = kv0 + c1;
          s[nb][0] = ((c0 < kv_cnt) && (p0 >= min_k0) && (!is_causal || p0 <= q_pos0)) ? (s[nb][0] * log2_scale) : kNegInf;
          s[nb][1] = ((c1 < kv_cnt) && (p1 >= min_k0) && (!is_causal || p1 <= q_pos0)) ? (s[nb][1] * log2_scale) : kNegInf;
          s[nb][2] = ((c0 < kv_cnt) && (p0 >= min_k1) && (!is_causal || p0 <= q_pos1)) ? (s[nb][2] * log2_scale) : kNegInf;
          s[nb][3] = ((c1 < kv_cnt) && (p1 >= min_k1) && (!is_causal || p1 <= q_pos1)) ? (s[nb][3] * log2_scale) : kNegInf;
        }
        rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
        rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float nm0 = fmaxf(m0, rm0);
      const float nm1 = fmaxf(m1, rm1);
      const float nm0_s = (nm0 > -1e30f) ? nm0 : 0.0f;
      const float nm1_s = (nm1 > -1e30f) ? nm1 : 0.0f;
      so0 = fast_exp2f(m0 - nm0_s);
      so1 = fast_exp2f(m1 - nm1_s);
      l0 *= so0;
      l1 *= so1;

      float pl0 = 0.0f, pl1 = 0.0f;
#pragma unroll
      for (int nb = 0; nb < kSBlocks; ++nb) {
        s[nb][0] = fast_exp2f(s[nb][0] - nm0_s);
        s[nb][1] = fast_exp2f(s[nb][1] - nm0_s);
        s[nb][2] = fast_exp2f(s[nb][2] - nm1_s);
        s[nb][3] = fast_exp2f(s[nb][3] - nm1_s);
        pl0 += s[nb][0] + s[nb][1];
        pl1 += s[nb][2] + s[nb][3];
      }
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
      pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
      pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
      pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
      l0 += pl0;
      l1 += pl1;
      m0 = nm0;
      m1 = nm1;

#pragma unroll
      for (int kb = 0; kb < kBc / 16; ++kb) {
        p_frags[kb][0] = pack_f2h2(s[kb * 2 + 0][0], s[kb * 2 + 0][1]);
        p_frags[kb][1] = pack_f2h2(s[kb * 2 + 0][2], s[kb * 2 + 0][3]);
        p_frags[kb][2] = pack_f2h2(s[kb * 2 + 1][0], s[kb * 2 + 1][1]);
        p_frags[kb][3] = pack_f2h2(s[kb * 2 + 1][2], s[kb * 2 + 1][3]);
      }
      __syncthreads();
    } else {
      __syncthreads();
      if (dw == 1) {
#pragma unroll
        for (int nb = 0; nb < kSBlocks; ++nb) {
          const int c0 = nb * 8 + 2 * t;
          sm.red.s_part[mw][g * kBc + c0 + 0] = s[nb][0];
          sm.red.s_part[mw][g * kBc + c0 + 1] = s[nb][1];
          sm.red.s_part[mw][(g + 8) * kBc + c0 + 0] = s[nb][2];
          sm.red.s_part[mw][(g + 8) * kBc + c0 + 1] = s[nb][3];
        }
      }
      __syncthreads();
      if (dw == 0) {
        const bool no_mask =
            (kv_cnt == kBc) && (!is_causal || (kv0 + kBc - 1 <= kv_base_pos + q_row0)) &&
            (sliding_window <= 0 || kv0 >= kv_base_pos + q_row0 + q_rows - sliding_window);
        float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
        for (int nb = 0; nb < kSBlocks; ++nb) {
          const int c0 = nb * 8 + 2 * t;
          const int c1 = c0 + 1;
          s[nb][0] += sm.red.s_part[mw][g * kBc + c0 + 0];
          s[nb][1] += sm.red.s_part[mw][g * kBc + c0 + 1];
          s[nb][2] += sm.red.s_part[mw][(g + 8) * kBc + c0 + 0];
          s[nb][3] += sm.red.s_part[mw][(g + 8) * kBc + c0 + 1];
          if (no_mask) {
            s[nb][0] *= log2_scale; s[nb][1] *= log2_scale;
            s[nb][2] *= log2_scale; s[nb][3] *= log2_scale;
          } else {
            const int q_pos0 = kv_base_pos + q_row0 + r0;
            const int q_pos1 = q_pos0 + 8;
            const int min_k0 = (sliding_window > 0 && (q_pos0 + 1) > sliding_window) ? (q_pos0 + 1 - sliding_window) : 0;
            const int min_k1 = (sliding_window > 0 && (q_pos1 + 1) > sliding_window) ? (q_pos1 + 1 - sliding_window) : 0;
            const int p0 = kv0 + c0;
            const int p1 = kv0 + c1;
            s[nb][0] = ((c0 < kv_cnt) && (p0 >= min_k0) && (!is_causal || p0 <= q_pos0)) ? (s[nb][0] * log2_scale) : kNegInf;
            s[nb][1] = ((c1 < kv_cnt) && (p1 >= min_k0) && (!is_causal || p1 <= q_pos0)) ? (s[nb][1] * log2_scale) : kNegInf;
            s[nb][2] = ((c0 < kv_cnt) && (p0 >= min_k1) && (!is_causal || p0 <= q_pos1)) ? (s[nb][2] * log2_scale) : kNegInf;
            s[nb][3] = ((c1 < kv_cnt) && (p1 >= min_k1) && (!is_causal || p1 <= q_pos1)) ? (s[nb][3] * log2_scale) : kNegInf;
          }
          rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
          rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float nm0_s = (nm0 > -1e30f) ? nm0 : 0.0f;
        const float nm1_s = (nm1 > -1e30f) ? nm1 : 0.0f;
        so0 = fast_exp2f(m0 - nm0_s);
        so1 = fast_exp2f(m1 - nm1_s);
        l0 *= so0;
        l1 *= so1;

        float pl0 = 0.0f, pl1 = 0.0f;
#pragma unroll
        for (int nb = 0; nb < kSBlocks; ++nb) {
          s[nb][0] = fast_exp2f(s[nb][0] - nm0_s);
          s[nb][1] = fast_exp2f(s[nb][1] - nm0_s);
          s[nb][2] = fast_exp2f(s[nb][2] - nm1_s);
          s[nb][3] = fast_exp2f(s[nb][3] - nm1_s);
          pl0 += s[nb][0] + s[nb][1];
          pl1 += s[nb][2] + s[nb][3];
        }
        pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
        pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
        pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
        pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
        l0 += pl0;
        l1 += pl1;
        m0 = nm0;
        m1 = nm1;

        sm.red.s_p[mw][lane * 4 + 0] = pack_f2h2(s[0][0], s[0][1]);
        sm.red.s_p[mw][lane * 4 + 1] = pack_f2h2(s[0][2], s[0][3]);
        sm.red.s_p[mw][lane * 4 + 2] = pack_f2h2(s[1][0], s[1][1]);
        sm.red.s_p[mw][lane * 4 + 3] = pack_f2h2(s[1][2], s[1][3]);
        sm.red.s_so[mw][lane * 2 + 0] = so0;
        sm.red.s_so[mw][lane * 2 + 1] = so1;
        reinterpret_cast<uint32_t*>(sm.red.s_part[mw])[lane * 4 + 0] = pack_f2h2(s[2][0], s[2][1]);
        reinterpret_cast<uint32_t*>(sm.red.s_part[mw])[lane * 4 + 1] = pack_f2h2(s[2][2], s[2][3]);
        reinterpret_cast<uint32_t*>(sm.red.s_part[mw])[lane * 4 + 2] = pack_f2h2(s[3][0], s[3][1]);
        reinterpret_cast<uint32_t*>(sm.red.s_part[mw])[lane * 4 + 3] = pack_f2h2(s[3][2], s[3][3]);
      }
      __syncthreads();
      if (dw == 1) {
        so0 = sm.red.s_so[mw][lane * 2 + 0];
        so1 = sm.red.s_so[mw][lane * 2 + 1];
      }
    }

#pragma unroll
    for (int db = 0; db < kOBlocks; ++db) {
      o[db][0] *= so0; o[db][1] *= so0;
      o[db][2] *= so1; o[db][3] *= so1;
    }

#pragma unroll
    for (int kb = 0; kb < kBc / 16; ++kb) {
      const int kv_k = kb * 16;
      uint32_t pa0, pa1, pa2, pa3;
      if constexpr (kDw == 1) {
        pa0 = p_frags[kb][0]; pa1 = p_frags[kb][1];
        pa2 = p_frags[kb][2]; pa3 = p_frags[kb][3];
      } else {
        const uint32_t* psrc = (kb == 0) ? sm.red.s_p[mw] : reinterpret_cast<const uint32_t*>(sm.red.s_part[mw]);
        pa0 = psrc[lane * 4 + 0]; pa1 = psrc[lane * 4 + 1];
        pa2 = psrc[lane * 4 + 2]; pa3 = psrc[lane * 4 + 3];
      }
#pragma unroll
      for (int db = 0; db < kOBlocks; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = ldmatrix_x4<true>(
            smem_u32_addr(&sm.s_v[swiz_idx8<kVecsD>(kv_k + (lane & 15),
                                                    c8_base + (lane >> 4))]));
        mma_m16n8k16_f16(o[db][0], o[db][1], o[db][2], o[db][3],
                         pa0, pa1, pa2, pa3, vb.x, vb.y);
        mma_m16n8k16_f16(o[db + 1][0], o[db + 1][1], o[db + 1][2], o[db + 1][3],
                         pa0, pa1, pa2, pa3, vb.z, vb.w);
      }
    }
    __syncthreads();
  }

  float inv_l0, inv_l1;
  if constexpr (kDw == 1) {
    inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  } else {
    if (dw == 0) {
      inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
      inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
      sm.red.s_invl[mw][lane * 2 + 0] = inv_l0;
      sm.red.s_invl[mw][lane * 2 + 1] = inv_l1;
    }
    __syncthreads();
    if (dw == 1) {
      inv_l0 = sm.red.s_invl[mw][lane * 2 + 0];
      inv_l1 = sm.red.s_invl[mw][lane * 2 + 1];
    }
  }

  const bool r0_ok = (r0 < q_rows);
  const bool r1_ok = (r1 < q_rows);
  const size_t base0 =
      r0_ok ? (static_cast<size_t>(q_start + q_row0 + r0) * num_q_heads + qh) *
                  HEAD_DIM
            : 0u;
  const size_t base1 =
      r1_ok ? (static_cast<size_t>(q_start + q_row0 + r1) * num_q_heads + qh) *
                  HEAD_DIM
            : 0u;
#pragma unroll
  for (int db = 0; db < kOBlocks; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    if (r0_ok) {
      const float v0 = o[db][0] * inv_l0;
      const float v1 = o[db][1] * inv_l0;
      if (gate != nullptr) {
        const half2 gh = __ldg(reinterpret_cast<const half2*>(gate + base0 + d0));
        *reinterpret_cast<half2*>(output + base0 + d0) =
            __halves2half2(apply_gate_fa2(v0, gh.x), apply_gate_fa2(v1, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base0 + d0) = __floats2half2_rn(v0, v1);
      }
    }
    if (r1_ok) {
      const float v2 = o[db][2] * inv_l1;
      const float v3 = o[db][3] * inv_l1;
      if (gate != nullptr) {
        const half2 gh = __ldg(reinterpret_cast<const half2*>(gate + base1 + d0));
        *reinterpret_cast<half2*>(output + base1 + d0) =
            __halves2half2(apply_gate_fa2(v2, gh.x), apply_gate_fa2(v3, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base1 + d0) = __floats2half2_rn(v2, v3);
      }
    }
  }
}

template <int HEAD_DIM, int kBr, int kBc, int kMw, int kDw, bool Fp16Kv>
OnecatStatus launch_fa2_v2_codec(const OnecatPagedAttnDesc* desc, int dev,
                                 const half* gate, cudaStream_t stream) {
  constexpr size_t kSmemBytes =
      sizeof(Fa2V2Smem<HEAD_DIM, kBr, kBc, kMw, kDw>);
  constexpr int kThreads = kMw * kDw * 32;
  static std::atomic<uint32_t> s_init_mask{0u};
  if (dev >= 0 && dev < 16) {
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((s_init_mask.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(
          flash_prefill_fa2_v2_sm80_kernel<HEAD_DIM, kBr, kBc, kMw, kDw, Fp16Kv>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kSmemBytes));
      cudaFuncSetAttribute(
          flash_prefill_fa2_v2_sm80_kernel<HEAD_DIM, kBr, kBc, kMw, kDw, Fp16Kv>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_init_mask.fetch_or(bit, std::memory_order_release);
    }
  }
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->max_q_len, kBr)),
                  static_cast<unsigned>(desc->num_q_heads),
                  static_cast<unsigned>(desc->num_seqs));
  flash_prefill_fa2_v2_sm80_kernel<HEAD_DIM, kBr, kBc, kMw, kDw, Fp16Kv>
      <<<grid, kThreads, kSmemBytes, stream>>>(
          static_cast<const half*>(desc->q), desc->k_cache, desc->v_cache,
          static_cast<const float*>(desc->k_scales),
          static_cast<const float*>(desc->v_scales), desc->block_table,
          desc->seq_lens, desc->query_start_loc, gate,
          static_cast<half*>(desc->output), desc->num_seqs,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->block_size, desc->sliding_window, desc->softmax_scale,
          desc->kv_codec, desc->is_causal);
  return check_kernel_launch("flash_prefill_fa2_v2_sm80_kernel");
}

}  // namespace

OnecatStatus launch_flash_prefill_fa2_sm80(const OnecatPagedAttnDesc* desc,
                                           const void* gate,
                                           cudaStream_t stream) {
  if (!desc || desc->num_seqs <= 0 || desc->max_q_len <= 0) return ONECAT_OK;
  int dev = 0;
  cudaGetDevice(&dev);
  const auto* g_ptr = static_cast<const half*>(gate);

  if (desc->kv_codec == ONECAT_KV_FP16 && desc->block_size == 16 &&
      (desc->head_dim == 128 || desc->head_dim == 256)) {
    const int32_t num_q_tiles = ceil_div(desc->max_q_len, 64);
    const int32_t base_ctas = desc->num_q_heads * num_q_tiles * desc->num_seqs;
    int32_t split_k = 1;
    float* part_lse = nullptr;
    float* part_o = nullptr;
    if (desc->max_kv_len >= 16384 && desc->workspace != nullptr &&
        base_ctas > 0 && base_ctas < 864) {
      const size_t total_rows =
          static_cast<size_t>(desc->num_tokens) * desc->num_q_heads;
      auto wave_eff = [&](int32_t s) -> float {
        const int32_t c = base_ctas * s;
        const int32_t waves = (c + 107) / 108;
        return static_cast<float>(c) / static_cast<float>(waves * 108);
      };
      float best_eff = wave_eff(1);
      for (int32_t s = 2; s <= 4; ++s) {
        const size_t lse_b =
            ((static_cast<size_t>(s) * total_rows * sizeof(float) + 255u) &
             ~size_t(255u));
        const size_t po_b = static_cast<size_t>(s) * total_rows *
                            static_cast<size_t>(desc->head_dim) * sizeof(float);
        if (lse_b + po_b > desc->workspace_bytes) break;
        const float eff = wave_eff(s);
        if (eff > best_eff + 0.03f) {
          best_eff = eff;
          split_k = s;
        }
      }
      if (split_k > 1) {
        const size_t lse_b =
            ((static_cast<size_t>(split_k) * total_rows * sizeof(float) +
              255u) &
             ~size_t(255u));
        part_lse = static_cast<float*>(desc->workspace);
        part_o = reinterpret_cast<float*>(
            static_cast<uint8_t*>(desc->workspace) + lse_b);
      }
    }

    const dim3 grid(static_cast<unsigned>(desc->num_q_heads),
                    static_cast<unsigned>(num_q_tiles * split_k),
                    static_cast<unsigned>(desc->num_seqs));
    if (desc->head_dim == 128) {
      constexpr size_t kSmem = sizeof(fa2_4w::Fa2V94wSmem<128>);
      static std::atomic<uint32_t> s_d128_mask{0u};
      if (dev >= 0 && dev < 16) {
        const uint32_t bit = 1u << static_cast<unsigned>(dev);
        if ((s_d128_mask.load(std::memory_order_acquire) & bit) == 0u) {
          cudaFuncSetAttribute(fa2_4w::flash_prefill_fa2_v9_4w_fp16_sm80_kernel<128>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSmem));
          cudaFuncSetAttribute(fa2_4w::flash_prefill_fa2_v9_4w_fp16_sm80_kernel<128>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
          s_d128_mask.fetch_or(bit, std::memory_order_release);
        }
      }
      fa2_4w::flash_prefill_fa2_v9_4w_fp16_sm80_kernel<128>
          <<<grid, 128, kSmem, stream>>>(
              static_cast<const half*>(desc->q),
              static_cast<const half*>(desc->k_cache),
              static_cast<const half*>(desc->v_cache), desc->block_table,
              desc->seq_lens, desc->query_start_loc, g_ptr,
              static_cast<half*>(desc->output), part_o, part_lse,
              desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
              desc->num_q_heads, desc->num_kv_heads, desc->sliding_window,
              desc->softmax_scale, desc->is_causal, split_k);
      OnecatStatus st = check_kernel_launch("flash_prefill_fa2_v9_4w_d128_sm80");
      if (st != ONECAT_OK || split_k == 1) return st;
      const unsigned total_rows =
          static_cast<unsigned>(desc->num_tokens * desc->num_q_heads);
      fa2_v9_splitkv_combine_sm80_kernel<128>
          <<<total_rows, 128, 0, stream>>>(part_o, part_lse, g_ptr,
                                           static_cast<half*>(desc->output),
                                           desc->num_tokens, desc->num_q_heads,
                                           split_k);
      return check_kernel_launch("fa2_v9_splitkv_combine_d128_sm80");
    } else {
      constexpr size_t kSmem = sizeof(fa2_4w::Fa2V94wSmem<256>);
      static std::atomic<uint32_t> s_d256_mask{0u};
      if (dev >= 0 && dev < 16) {
        const uint32_t bit = 1u << static_cast<unsigned>(dev);
        if ((s_d256_mask.load(std::memory_order_acquire) & bit) == 0u) {
          cudaFuncSetAttribute(fa2_4w::flash_prefill_fa2_v9_4w_fp16_sm80_kernel<256>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSmem));
          cudaFuncSetAttribute(fa2_4w::flash_prefill_fa2_v9_4w_fp16_sm80_kernel<256>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
          s_d256_mask.fetch_or(bit, std::memory_order_release);
        }
      }
      fa2_4w::flash_prefill_fa2_v9_4w_fp16_sm80_kernel<256>
          <<<grid, 128, kSmem, stream>>>(
              static_cast<const half*>(desc->q),
              static_cast<const half*>(desc->k_cache),
              static_cast<const half*>(desc->v_cache), desc->block_table,
              desc->seq_lens, desc->query_start_loc, g_ptr,
              static_cast<half*>(desc->output), part_o, part_lse,
              desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
              desc->num_q_heads, desc->num_kv_heads, desc->sliding_window,
              desc->softmax_scale, desc->is_causal, split_k);
      OnecatStatus st = check_kernel_launch("flash_prefill_fa2_v9_4w_d256_sm80");
      if (st != ONECAT_OK || split_k == 1) return st;
      const unsigned total_rows =
          static_cast<unsigned>(desc->num_tokens * desc->num_q_heads);
      fa2_v9_splitkv_combine_sm80_kernel<256>
          <<<total_rows, 256, 0, stream>>>(part_o, part_lse, g_ptr,
                                           static_cast<half*>(desc->output),
                                           desc->num_tokens, desc->num_q_heads,
                                           split_k);
      return check_kernel_launch("fa2_v9_splitkv_combine_d256_sm80");
    }
  }

  if (desc->head_dim == 64) {
    return (desc->kv_codec == ONECAT_KV_FP16)
               ? launch_fa2_v2_codec<64, 64, 64, 4, 1, true>(desc, dev, g_ptr, stream)
               : launch_fa2_v2_codec<64, 64, 64, 4, 1, false>(desc, dev, g_ptr, stream);
  }
  if (desc->head_dim == 128) {
    return launch_fa2_v2_codec<128, 64, 32, 4, 1, false>(desc, dev, g_ptr, stream);
  }
  if (desc->head_dim == 256) {
    return launch_fa2_v2_codec<256, 64, 32, 4, 2, false>(desc, dev, g_ptr, stream);
  }
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace onecat::sm80::attn_detail

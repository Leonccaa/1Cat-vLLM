// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — A100 (SM80) High-Occupancy 4-Warp Multi-CTA FlashAttention-2 Prefill:
//   - D=128: kBr=64, kBc=64, 4 warps (128 threads), 48.03 KiB SMEM -> 3 CTAs/SM
//            (144 KiB <= 164 KiB, 12 warps/SM = 3 warps/SMSP, <= 128 regs, lmem=0B!)
//   - D=256: kBr=64, kBc=48 (3 pages), 4 warps (128 threads), 80.03 KiB SMEM ->
//            2 CTAs/SM (160 KiB <= 164 KiB, 8 warps/SM = 2 warps/SMSP, lmem=0B!)
// Multi-CTA overlap keeps all 4 Tensor Cores saturated even during MUFU ex2 softmax
// and cp.async.cg barriers, pushing A100 FA2 prefill toward the 312 TF roofline.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.
#pragma once

#include "kernels/common/sm80_mma.cuh"

#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm80::attn_detail {

namespace fa2_4w {

using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::smem_u32_addr;

static constexpr float kNegInf4w = -1e38f;
static constexpr float kLog2E4w = 1.4426950408889634074f;

static __device__ __forceinline__ float fast_exp2f_4w(float x) {
  float r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
#else
  r = exp2f(x);
#endif
  return r;
}

template <bool Trans>
static __device__ __forceinline__ uint4 ldmatrix_x4_4w(uint32_t addr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (Trans) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(addr));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(addr));
  }
#else
  v = make_uint4(0u, 0u, 0u, 0u);
  (void)addr;
#endif
  return v;
}

static __device__ __forceinline__ void mma_m16n8k16_4w(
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

static __device__ __forceinline__ uint32_t pack_f2h2_4w(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ half apply_gate_4w(float val, half g_raw) {
  const float g = __half2float(g_raw);
  const float sig = 1.0f / (1.0f + __expf(-g));
  return __float2half(val * sig);
}

template <int kVecsD>
static __device__ __forceinline__ int swiz8_4w(int row, int c8) {
  return row * kVecsD + (c8 ^ (row & 7));
}

template <int kD>
struct __align__(16) Fa2V94wSmem {
  static constexpr int kVecsD = kD / 8;
  static constexpr int kBr = 64;
  static constexpr int kBc = (kD == 256) ? 48 : 64;
  static constexpr int kPages = kBc / 16;  // 4 for D=128, 3 for D=256
  uint4 s_q[kBr * kVecsD];
  uint4 s_k[kBc * kVecsD];
  uint4 s_v[kBc * kVecsD];
  int32_t s_pg[2][kPages];
};  // D=128: 49,184 B (48.03 KiB -> 3 CTAs/SM); D=256: 81,944 B (80.02 KiB -> 2 CTAs/SM)

template <int kD>
__global__ __launch_bounds__(128, (kD == 128) ? 3 : 2)
void flash_prefill_fa2_v9_4w_fp16_sm80_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t sliding_window, float softmax_scale, bool is_causal,
    int32_t split_k) {
  constexpr int kVecsD = kD / 8;
  constexpr int kBr = 64;
  constexpr int kBc = (kD == 256) ? 48 : 64;
  constexpr int kPages = kBc / 16;        // 4 or 3
  constexpr int kNBlocks = kBc / 8;       // 8 or 6
  constexpr int kKbSteps = kBc / 16;      // 4 or 3
  constexpr int kThreads = 128;
  constexpr int kOBlocks = kD / 8;        // 16 or 32
  constexpr int kGrps = kD / 64;          // 2 or 4
  constexpr int kC8Shift = (kD == 256) ? 5 : 4;
  constexpr int kC8Mask = kVecsD - 1;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kD * 2);

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<Fa2V94wSmem<kD>*>(raw_smem);

  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t num_q_tiles = static_cast<int32_t>(gridDim.y) / split_k;
  const int32_t sp = static_cast<int32_t>(blockIdx.y) / num_q_tiles;
  const int32_t raw_qt = static_cast<int32_t>(blockIdx.y) - sp * num_q_tiles;
  const int32_t q_tile = is_causal ? (num_q_tiles - 1 - raw_qt) : raw_qt;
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
  const int32_t full_kv_end =
      is_causal ? min(seq_len, kv_base_pos + q_row0 + q_rows) : seq_len;
  const int32_t raw_kv_start =
      (sliding_window > 0 && (kv_base_pos + q_row0 + 1) > sliding_window)
          ? (kv_base_pos + q_row0 + 1 - sliding_window)
          : 0;
  const int32_t full_kv_start = raw_kv_start & ~15;

  int32_t my_kv_start = full_kv_start;
  int32_t my_kv_end = full_kv_end;
  if (split_k > 1) {
    const int32_t total_tiles =
        (max(0, full_kv_end - full_kv_start) + kBc - 1) / kBc;
    const int32_t tiles_per_sp = (total_tiles + split_k - 1) / split_k;
    my_kv_start = full_kv_start + sp * tiles_per_sp * kBc;
    my_kv_end = min(full_kv_end, my_kv_start + tiles_per_sp * kBc);
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r0 = warp * 16 + g;
  const int32_t r1 = r0 + 8;

  if (split_k > 1 && my_kv_start >= my_kv_end) {
    if (t == 0) {
      const size_t total_rows = static_cast<size_t>(num_tokens) * num_q_heads;
      if (r0 < q_rows) {
        const size_t row =
            static_cast<size_t>(q_start + q_row0 + r0) * num_q_heads + qh;
        part_lse[static_cast<size_t>(sp) * total_rows + row] = kNegInf4w;
      }
      if (r1 < q_rows) {
        const size_t row =
            static_cast<size_t>(q_start + q_row0 + r1) * num_q_heads + qh;
        part_lse[static_cast<size_t>(sp) * total_rows + row] = kNegInf4w;
      }
    }
    return;
  }

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const float l2s = softmax_scale * kLog2E4w;
  const size_t tok_stride = static_cast<size_t>(num_kv_heads) * kD;
  const int32_t my_c8 = tid & kC8Mask;
  const int32_t my_r0 = tid >> kC8Shift;  // 0..7 (D=128) or 0..3 (D=256)
  const size_t col_off =
      static_cast<size_t>(kvh) * kD + static_cast<size_t>(my_c8) * 8u;

#pragma unroll 1
  for (int v = tid; v < kBr * kVecsD; v += kThreads) {
    const int r = v >> kC8Shift;
    const int c8 = v & kC8Mask;
    const bool ok = (r < q_rows);
    const half* gptr =
        ok ? (q + (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads +
                   qh) * kD +
              c8 * 8)
           : q;
    cp_async16_cg_zfill(&sm.s_q[swiz8_4w<kVecsD>(r, c8)], gptr, ok);
  }
  cp_async_commit();

  const int q_r = warp * 16 + (lane & 15);
  const int l_hi = lane >> 4;
  const int kb_r = ((lane >> 4) * 8) + (lane & 7);
  const int kb_c = (lane >> 3) & 1;
  const int v_r = lane & 15;

  const uint32_t q_base[4] = {
      smem_u32_addr(&sm.s_q[swiz8_4w<kVecsD>(q_r, 0 + l_hi)]),
      smem_u32_addr(&sm.s_q[swiz8_4w<kVecsD>(q_r, 2 + l_hi)]),
      smem_u32_addr(&sm.s_q[swiz8_4w<kVecsD>(q_r, 4 + l_hi)]),
      smem_u32_addr(&sm.s_q[swiz8_4w<kVecsD>(q_r, 6 + l_hi)]),
  };
  const uint32_t k_base[4] = {
      smem_u32_addr(&sm.s_k[swiz8_4w<kVecsD>(kb_r, 0 + kb_c)]),
      smem_u32_addr(&sm.s_k[swiz8_4w<kVecsD>(kb_r, 2 + kb_c)]),
      smem_u32_addr(&sm.s_k[swiz8_4w<kVecsD>(kb_r, 4 + kb_c)]),
      smem_u32_addr(&sm.s_k[swiz8_4w<kVecsD>(kb_r, 6 + kb_c)]),
  };
  const uint32_t v_base[4] = {
      smem_u32_addr(&sm.s_v[swiz8_4w<kVecsD>(v_r, 0 + l_hi)]),
      smem_u32_addr(&sm.s_v[swiz8_4w<kVecsD>(v_r, 2 + l_hi)]),
      smem_u32_addr(&sm.s_v[swiz8_4w<kVecsD>(v_r, 4 + l_hi)]),
      smem_u32_addr(&sm.s_v[swiz8_4w<kVecsD>(v_r, 6 + l_hi)]),
  };

  auto load_pages = [&](int32_t kv0, int32_t cnt, int slot) {
    if (tid < kPages) {
      const int p_off = tid * 16;
      sm.s_pg[slot][tid] =
          (p_off < cnt) ? __ldg(bt + ((kv0 + p_off) >> 4)) : 0;
    }
  };

  auto issue_kv = [&](int32_t cnt, int slot, uint4* dst, const half* ch) {
    if constexpr (kD == 256) {
      // 128 threads = 4 rows * 32 vecs/row -> 4 iters per 16-row page, 3 pages (48 rows)
#pragma unroll
      for (int p = 0; p < 3; ++p) {
        const half* pg =
            ch + static_cast<size_t>(sm.s_pg[slot][p]) * (16u * tok_stride) +
            col_off;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int boff = my_r0 + s * 4;
          const int c = p * 16 + boff;
          const bool ok = (c < cnt);
          cp_async16_cg_zfill(&dst[swiz8_4w<kVecsD>(c, my_c8)],
                              ok ? (pg + boff * tok_stride) : ch, ok);
        }
      }
    } else {
      // 128 threads = 8 rows * 16 vecs/row -> 2 iters per 16-row page, 4 pages (64 rows)
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const half* pg =
            ch + static_cast<size_t>(sm.s_pg[slot][p]) * (16u * tok_stride) +
            col_off;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int boff = my_r0 + s * 8;
          const int c = p * 16 + boff;
          const bool ok = (c < cnt);
          cp_async16_cg_zfill(&dst[swiz8_4w<kVecsD>(c, my_c8)],
                              ok ? (pg + boff * tok_stride) : ch, ok);
        }
      }
    }
    cp_async_commit();
  };

  float o[kOBlocks][4];
#pragma unroll
  for (int db = 0; db < kOBlocks; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf4w, m1 = kNegInf4w;
  float l0 = 0.0f, l1 = 0.0f;

  if (my_kv_start < my_kv_end) {
    const int32_t cnt0 = min(kBc, my_kv_end - my_kv_start);
    load_pages(my_kv_start, cnt0, 0);
    __syncthreads();
    issue_kv(cnt0, 0, sm.s_k, k_cache);
  }
  cp_async_wait<0>();
  __syncthreads();

  int cur = 0;
  for (int32_t kv0 = my_kv_start; kv0 < my_kv_end; kv0 += kBc) {
    const int32_t cnt = min(kBc, my_kv_end - kv0);
    const bool has_nxt = (kv0 + kBc < my_kv_end);
    const int nxt = cur ^ 1;

    issue_kv(cnt, cur, sm.s_v, v_cache);

    union {
      float f[kNBlocks][4];
      uint32_t u[kKbSteps][4];
    } sp_reg;
#pragma unroll
    for (int nb = 0; nb < kNBlocks; ++nb) {
      sp_reg.f[nb][0] = 0.0f; sp_reg.f[nb][1] = 0.0f;
      sp_reg.f[nb][2] = 0.0f; sp_reg.f[nb][3] = 0.0f;
    }

    // 1. Q @ K^T (2-deep kb ping-pong -> low regs, zero spill)
#pragma unroll 1
    for (int grp = 0; grp < kGrps; ++grp) {
      const uint32_t off = static_cast<uint32_t>(grp * 128u);
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const uint4 qa = ldmatrix_x4_4w<false>(q_base[s4] + off);
        const uint32_t kb_a = k_base[s4] + off;
        uint4 kb0 = ldmatrix_x4_4w<false>(kb_a);
        uint4 kb1 = ldmatrix_x4_4w<false>(kb_a + 16u * kRowBytes);
        mma_m16n8k16_4w(sp_reg.f[0][0], sp_reg.f[0][1], sp_reg.f[0][2],
                        sp_reg.f[0][3], qa.x, qa.y, qa.z, qa.w, kb0.x, kb0.y);
        mma_m16n8k16_4w(sp_reg.f[1][0], sp_reg.f[1][1], sp_reg.f[1][2],
                        sp_reg.f[1][3], qa.x, qa.y, qa.z, qa.w, kb0.z, kb0.w);
        kb0 = ldmatrix_x4_4w<false>(kb_a + 32u * kRowBytes);
        mma_m16n8k16_4w(sp_reg.f[2][0], sp_reg.f[2][1], sp_reg.f[2][2],
                        sp_reg.f[2][3], qa.x, qa.y, qa.z, qa.w, kb1.x, kb1.y);
        mma_m16n8k16_4w(sp_reg.f[3][0], sp_reg.f[3][1], sp_reg.f[3][2],
                        sp_reg.f[3][3], qa.x, qa.y, qa.z, qa.w, kb1.z, kb1.w);
        if constexpr (kKbSteps == 4) {
          kb1 = ldmatrix_x4_4w<false>(kb_a + 48u * kRowBytes);
        }
        mma_m16n8k16_4w(sp_reg.f[4][0], sp_reg.f[4][1], sp_reg.f[4][2],
                        sp_reg.f[4][3], qa.x, qa.y, qa.z, qa.w, kb0.x, kb0.y);
        mma_m16n8k16_4w(sp_reg.f[5][0], sp_reg.f[5][1], sp_reg.f[5][2],
                        sp_reg.f[5][3], qa.x, qa.y, qa.z, qa.w, kb0.z, kb0.w);
        if constexpr (kKbSteps == 4) {
          mma_m16n8k16_4w(sp_reg.f[6][0], sp_reg.f[6][1], sp_reg.f[6][2],
                          sp_reg.f[6][3], qa.x, qa.y, qa.z, qa.w, kb1.x, kb1.y);
          mma_m16n8k16_4w(sp_reg.f[7][0], sp_reg.f[7][1], sp_reg.f[7][2],
                          sp_reg.f[7][3], qa.x, qa.y, qa.z, qa.w, kb1.z, kb1.w);
        }
      }
    }

    if (has_nxt) {
      load_pages(kv0 + kBc, min(kBc, my_kv_end - (kv0 + kBc)), nxt);
    }
    cp_async_wait<0>();
    __syncthreads();
    if (has_nxt) {
      issue_kv(min(kBc, my_kv_end - (kv0 + kBc)), nxt, sm.s_k, k_cache);
    }

    // 2. Warp-local deferred-scale FMA softmax + skip-rescale
    const bool no_mask =
        (cnt == kBc) &&
        (!is_causal || (kv0 + kBc - 1 <= kv_base_pos + q_row0)) &&
        (sliding_window <= 0 ||
         kv0 >= kv_base_pos + q_row0 + q_rows - sliding_window);
    float rm0 = kNegInf4w, rm1 = kNegInf4w;
    if (no_mask) {
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        rm0 = fmaxf(rm0, fmaxf(sp_reg.f[nb][0], sp_reg.f[nb][1]));
        rm1 = fmaxf(rm1, fmaxf(sp_reg.f[nb][2], sp_reg.f[nb][3]));
      }
    } else {
      const int qp0 = kv_base_pos + q_row0 + r0;
      const int qp1 = qp0 + 8;
      const int mk0 = (sliding_window > 0 && (qp0 + 1) > sliding_window)
                          ? (qp0 + 1 - sliding_window)
                          : 0;
      const int mk1 = (sliding_window > 0 && (qp1 + 1) > sliding_window)
                          ? (qp1 + 1 - sliding_window)
                          : 0;
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        const int c1 = c0 + 1;
        const int p0 = kv0 + c0;
        const int p1 = kv0 + c1;
        if (!((c0 < cnt) && (p0 >= mk0) && (!is_causal || p0 <= qp0)))
          sp_reg.f[nb][0] = kNegInf4w;
        if (!((c1 < cnt) && (p1 >= mk0) && (!is_causal || p1 <= qp0)))
          sp_reg.f[nb][1] = kNegInf4w;
        if (!((c0 < cnt) && (p0 >= mk1) && (!is_causal || p0 <= qp1)))
          sp_reg.f[nb][2] = kNegInf4w;
        if (!((c1 < cnt) && (p1 >= mk1) && (!is_causal || p1 <= qp1)))
          sp_reg.f[nb][3] = kNegInf4w;
        rm0 = fmaxf(rm0, fmaxf(sp_reg.f[nb][0], sp_reg.f[nb][1]));
        rm1 = fmaxf(rm1, fmaxf(sp_reg.f[nb][2], sp_reg.f[nb][3]));
      }
    }
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float nm0 = fmaxf(m0, rm0);
    const float nm1 = fmaxf(m1, rm1);
    const float nm0_sc = (nm0 > -1e30f) ? (nm0 * l2s) : 0.0f;
    const float nm1_sc = (nm1 > -1e30f) ? (nm1 * l2s) : 0.0f;
    if (__any_sync(0xffffffffu, (nm0 != m0) || (nm1 != m1))) {
      const float so0 =
          (nm0 == m0)
              ? 1.0f
              : ((m0 > -1e30f) ? fast_exp2f_4w(fmaf(m0, l2s, -nm0_sc)) : 0.0f);
      const float so1 =
          (nm1 == m1)
              ? 1.0f
              : ((m1 > -1e30f) ? fast_exp2f_4w(fmaf(m1, l2s, -nm1_sc)) : 0.0f);
      l0 *= so0;
      l1 *= so1;
#pragma unroll
      for (int db = 0; db < kOBlocks; ++db) {
        o[db][0] *= so0; o[db][1] *= so0;
        o[db][2] *= so1; o[db][3] *= so1;
      }
    }

    float pl0 = 0.0f, pl1 = 0.0f;
#pragma unroll
    for (int kb_i = 0; kb_i < kKbSteps; ++kb_i) {
      const float e00 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 0][0], l2s, -nm0_sc));
      const float e01 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 0][1], l2s, -nm0_sc));
      const float e02 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 0][2], l2s, -nm1_sc));
      const float e03 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 0][3], l2s, -nm1_sc));
      const float e10 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 1][0], l2s, -nm0_sc));
      const float e11 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 1][1], l2s, -nm0_sc));
      const float e12 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 1][2], l2s, -nm1_sc));
      const float e13 = fast_exp2f_4w(fmaf(sp_reg.f[kb_i * 2 + 1][3], l2s, -nm1_sc));
      pl0 += (e00 + e01) + (e10 + e11);
      pl1 += (e02 + e03) + (e12 + e13);
      sp_reg.u[kb_i][0] = pack_f2h2_4w(e00, e01);
      sp_reg.u[kb_i][1] = pack_f2h2_4w(e02, e03);
      sp_reg.u[kb_i][2] = pack_f2h2_4w(e10, e11);
      sp_reg.u[kb_i][3] = pack_f2h2_4w(e12, e13);
    }
    pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
    pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
    pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
    pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
    l0 += pl0;
    l1 += pl1;
    m0 = nm0;
    m1 = nm1;

    // 3. P @ V (2-deep vb ping-pong -> keeps D=128 <= 128 regs for 3 CTAs/SM!)
#pragma unroll
    for (int kb_i = 0; kb_i < kKbSteps; ++kb_i) {
      const uint32_t row_off = static_cast<uint32_t>(kb_i * 16u * kRowBytes);
      const uint32_t pa0 = sp_reg.u[kb_i][0];
      const uint32_t pa1 = sp_reg.u[kb_i][1];
      const uint32_t pa2 = sp_reg.u[kb_i][2];
      const uint32_t pa3 = sp_reg.u[kb_i][3];
#pragma unroll
      for (int grp = 0; grp < kGrps; ++grp) {
        const uint32_t off = row_off + static_cast<uint32_t>(grp * 128u);
        const int db0 = grp * 8;
        uint4 vb0 = ldmatrix_x4_4w<true>(v_base[0] + off);
        uint4 vb1 = ldmatrix_x4_4w<true>(v_base[1] + off);
        mma_m16n8k16_4w(o[db0 + 0][0], o[db0 + 0][1], o[db0 + 0][2],
                        o[db0 + 0][3], pa0, pa1, pa2, pa3, vb0.x, vb0.y);
        mma_m16n8k16_4w(o[db0 + 1][0], o[db0 + 1][1], o[db0 + 1][2],
                        o[db0 + 1][3], pa0, pa1, pa2, pa3, vb0.z, vb0.w);
        vb0 = ldmatrix_x4_4w<true>(v_base[2] + off);
        mma_m16n8k16_4w(o[db0 + 2][0], o[db0 + 2][1], o[db0 + 2][2],
                        o[db0 + 2][3], pa0, pa1, pa2, pa3, vb1.x, vb1.y);
        mma_m16n8k16_4w(o[db0 + 3][0], o[db0 + 3][1], o[db0 + 3][2],
                        o[db0 + 3][3], pa0, pa1, pa2, pa3, vb1.z, vb1.w);
        vb1 = ldmatrix_x4_4w<true>(v_base[3] + off);
        mma_m16n8k16_4w(o[db0 + 4][0], o[db0 + 4][1], o[db0 + 4][2],
                        o[db0 + 4][3], pa0, pa1, pa2, pa3, vb0.x, vb0.y);
        mma_m16n8k16_4w(o[db0 + 5][0], o[db0 + 5][1], o[db0 + 5][2],
                        o[db0 + 5][3], pa0, pa1, pa2, pa3, vb0.z, vb0.w);
        mma_m16n8k16_4w(o[db0 + 6][0], o[db0 + 6][1], o[db0 + 6][2],
                        o[db0 + 6][3], pa0, pa1, pa2, pa3, vb1.x, vb1.y);
        mma_m16n8k16_4w(o[db0 + 7][0], o[db0 + 7][1], o[db0 + 7][2],
                        o[db0 + 7][3], pa0, pa1, pa2, pa3, vb1.z, vb1.w);
      }
    }

    if (has_nxt) cp_async_wait<0>();
    __syncthreads();
    cur = nxt;
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const bool r0_ok = (r0 < q_rows);
  const bool r1_ok = (r1 < q_rows);
  const size_t row0_g =
      r0_ok ? (static_cast<size_t>(q_start + q_row0 + r0) * num_q_heads + qh)
            : 0u;
  const size_t row1_g =
      r1_ok ? (static_cast<size_t>(q_start + q_row0 + r1) * num_q_heads + qh)
            : 0u;

  if (split_k == 1) {
    const size_t base0 = row0_g * kD;
    const size_t base1 = row1_g * kD;
#pragma unroll
    for (int db = 0; db < kOBlocks; ++db) {
      const int d0 = db * 8 + 2 * t;
      if (r0_ok) {
        const float v0 = o[db][0] * inv_l0;
        const float v1 = o[db][1] * inv_l0;
        if (gate != nullptr) {
          const half2 gh =
              __ldg(reinterpret_cast<const half2*>(gate + base0 + d0));
          *reinterpret_cast<half2*>(output + base0 + d0) = __halves2half2(
              apply_gate_4w(v0, gh.x), apply_gate_4w(v1, gh.y));
        } else {
          *reinterpret_cast<half2*>(output + base0 + d0) =
              __floats2half2_rn(v0, v1);
        }
      }
      if (r1_ok) {
        const float v2 = o[db][2] * inv_l1;
        const float v3 = o[db][3] * inv_l1;
        if (gate != nullptr) {
          const half2 gh =
              __ldg(reinterpret_cast<const half2*>(gate + base1 + d0));
          *reinterpret_cast<half2*>(output + base1 + d0) = __halves2half2(
              apply_gate_4w(v2, gh.x), apply_gate_4w(v3, gh.y));
        } else {
          *reinterpret_cast<half2*>(output + base1 + d0) =
              __floats2half2_rn(v2, v3);
        }
      }
    }
  } else {
    const size_t total_rows = static_cast<size_t>(num_tokens) * num_q_heads;
    const size_t sp_row0 = static_cast<size_t>(sp) * total_rows + row0_g;
    const size_t sp_row1 = static_cast<size_t>(sp) * total_rows + row1_g;
    if (t == 0) {
      if (r0_ok) {
        part_lse[sp_row0] =
            (l0 > 0.0f) ? (m0 * softmax_scale + logf(l0)) : kNegInf4w;
      }
      if (r1_ok) {
        part_lse[sp_row1] =
            (l1 > 0.0f) ? (m1 * softmax_scale + logf(l1)) : kNegInf4w;
      }
    }
    const size_t pbase0 = sp_row0 * kD;
    const size_t pbase1 = sp_row1 * kD;
#pragma unroll
    for (int db = 0; db < kOBlocks; ++db) {
      const int d0 = db * 8 + 2 * t;
      if (r0_ok) {
        *reinterpret_cast<float2*>(part_o + pbase0 + d0) =
            make_float2(o[db][0] * inv_l0, o[db][1] * inv_l0);
      }
      if (r1_ok) {
        *reinterpret_cast<float2*>(part_o + pbase1 + d0) =
            make_float2(o[db][2] * inv_l1, o[db][3] * inv_l1);
      }
    }
  }
}

}  // namespace fa2_4w

}  // namespace onecat::sm80::attn_detail

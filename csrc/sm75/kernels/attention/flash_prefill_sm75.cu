// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 FlashAttention-2 Prefill:
//   - Hardware mma.m16n8k8 + ldmatrix.x4 / ldmatrix.x4.trans + ex2.approx.ftz
//   - Coalesced streaming uint4 (__ldcs) GMEM->SMEM loads, XOR-swizzled SMEM
//   - Strictly <= 64 KiB SMEM/CTA on ALL template instantiations (0B lmem):
//     * D=64  (Br=64, Bc=64, kMw=4, kDw=1, 4 warps): 16.5 KiB -> 3-4 CTAs/SM
//     * D=128 (Br=64, Bc=64, kMw=4, kDw=1, 4 warps): 32.0 KiB -> 2 CTAs/SM
//     * D=256 (Br=64, Bc=32, kMw=4, kDw=2, 8 warps): 52.5 KiB -> 1 CTA/SM,
//       parallel row-split softmax (dw=0 rows 0..7, dw=1 rows 8..15)
//   - Full FP16 / FP8 / INT8 / TQ4-NC KV support + causal & sliding-window SWA
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.

#include "onecat/ops_attention.h"

#include "kernels/attention/fa2_split_plan_sm75.h"
#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/attention/tq4_nc_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm75::attn_detail {

namespace {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::device_sm_count_cached;
using onecat::sm75::fast_exp2_f32;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u2;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

static constexpr float kNegInf = -1e38f;
static constexpr float kLog2E = 1.4426950408889634074f;
static constexpr float kLn2 = 0.6931471805599453094f;

// Delegate directly to single-source `asm volatile` PTX helpers in sm75_mma.cuh
// (non-volatile asm on ldmatrix allows NVCC to hoist/CSE SMEM loads across
//  __syncthreads() or dead-store-eliminate SMEM writes!).
template <bool Trans>
static __device__ __forceinline__ uint4 ldmatrix_x4_nv(uint32_t addr) {
  return ldmatrix_x4<Trans>(addr);
}

static __device__ __forceinline__ void mma_m16n8k8_pair_nv(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  mma_m16n8k8_pair_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

static __device__ __forceinline__ float fp8_e4m3fn_to_f32_fa2(uint8_t b) {
  return onecat::sm70::fp8_e4m3fn_to_f32_zero_nan(b);
}

static __device__ __forceinline__ half apply_gate_fa2(float val, half g_raw) {
  const float g = __half2float(g_raw);
  const float sig = 1.0f / (1.0f + __expf(-g));
  return __float2half_rn(val * sig);
}

static __device__ __forceinline__ uint32_t pack_f2h2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int kVecsD>
static __device__ __forceinline__ int swiz_idx8(int row, int c8) {
  return row * kVecsD + (c8 ^ (row & 7));
}

static __device__ __forceinline__ int swiz4(int row, int c8) {
  return row * 4 + (c8 ^ (row & 3));
}

static __device__ __forceinline__ uint4 load_kv_vec8_nonfp16(
    const void* cache, const float* scales, size_t th_idx, int c8,
    int head_dim, OnecatKvCodec codec) {
  const float sc = (scales != nullptr) ? __ldg(scales + th_idx) : 1.0f;
  const size_t elem_off = th_idx * static_cast<size_t>(head_dim) + c8 * 8;
  if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    const uint2 q8 =
        ld_global_cs_u2(static_cast<const int8_t*>(cache) + elem_off);
    auto cvt4 = [sc](uint32_t w, uint32_t& o0, uint32_t& o1) {
      const float f0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * sc;
      const float f1 =
          static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * sc;
      const float f2 =
          static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * sc;
      const float f3 =
          static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * sc;
      o0 = pack_f2h2(f0, f1);
      o1 = pack_f2h2(f2, f3);
    };
    uint4 out;
    cvt4(q8.x, out.x, out.y);
    cvt4(q8.y, out.z, out.w);
    return out;
  }
  if (codec == ONECAT_KV_FP8_E4M3) {
    const uint2 q8 =
        ld_global_cs_u2(static_cast<const uint8_t*>(cache) + elem_off);
    auto cvt4 = [sc](uint32_t w, uint32_t& o0, uint32_t& o1) {
      const float f0 = fp8_e4m3fn_to_f32_fa2(static_cast<uint8_t>(w)) * sc;
      const float f1 =
          fp8_e4m3fn_to_f32_fa2(static_cast<uint8_t>(w >> 8)) * sc;
      const float f2 =
          fp8_e4m3fn_to_f32_fa2(static_cast<uint8_t>(w >> 16)) * sc;
      const float f3 =
          fp8_e4m3fn_to_f32_fa2(static_cast<uint8_t>(w >> 24)) * sc;
      o0 = pack_f2h2(f0, f1);
      o1 = pack_f2h2(f2, f3);
    };
    uint4 out;
    cvt4(q8.x, out.x, out.y);
    cvt4(q8.y, out.z, out.w);
    return out;
  }
  if (codec == ONECAT_KV_TQ4_NC) {
    const uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(cache) + (elem_off >> 1)));
    uint2 lo, hi;
    onecat::tq4::decode8_h8_unit_half2(packed, lo, hi);
    auto sc_u32 = [sc](uint32_t u) -> uint32_t {
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
      return pack_f2h2(f.x * sc, f.y * sc);
    };
    return make_uint4(sc_u32(lo.x), sc_u32(lo.y), sc_u32(hi.x), sc_u32(hi.y));
  }
  // ONECAT_KV_NVFP4_PLANAR fallback
  const uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(
      static_cast<const uint8_t*>(cache) + (elem_off >> 1)));
  auto nib2 = [sc, packed](int sh) -> uint32_t {
    const float a = static_cast<float>(static_cast<int>((packed >> sh) & 0xFu) - 8) * sc;
    const float b =
        static_cast<float>(static_cast<int>((packed >> (sh + 4)) & 0xFu) - 8) * sc;
    return pack_f2h2(a, b);
  };
  return make_uint4(nib2(0), nib2(8), nib2(16), nib2(24));
}

// ============================================================================
// 1. Fast FP16 FA2 Prefill D=128 (Br=64, Bc=64, 4 warps = 128T, 32 KiB SMEM)
//    2 CTAs/SM on RTX 2080 Ti (64 KiB SMEM = 2 * 32 KiB), zero cross-warp
//    softmax, optional Split-KV for full 68-SM waves!
// ============================================================================

struct __align__(16) Fa2Fp16D128Smem {
  uint4 s_q[64 * 16];   // 16,384 B
  uint4 s_kv[64 * 16];  // 16,384 B (shared K then V sequentially)
};
static_assert(sizeof(Fa2Fp16D128Smem) == 32768u &&
                  sizeof(Fa2Fp16D128Smem) <= kSm75MaxSharedBytes,
              "D=128 FA2 SMEM must fit <= 64 KiB on SM75");

__global__ __launch_bounds__(128, 2) void flash_prefill_fa2_fp16_d128_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t sliding_window, float softmax_scale, bool is_causal,
    int32_t split_k) {
  constexpr int kD = 128;
  constexpr int kVecsD = 16;
  constexpr int kBr = 64;
  constexpr int kBc = 64;
  constexpr int kOBlocks = 16;
  constexpr uint32_t kRowBytes = 256u;

  __shared__ Fa2Fp16D128Smem sm;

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
        part_lse[static_cast<size_t>(sp) * total_rows + row] = kNegInf;
      }
      if (r1 < q_rows) {
        const size_t row =
            static_cast<size_t>(q_start + q_row0 + r1) * num_q_heads + qh;
        part_lse[static_cast<size_t>(sp) * total_rows + row] = kNegInf;
      }
    }
    return;
  }

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const float l2s = softmax_scale * kLog2E;
  const size_t tok_stride = static_cast<size_t>(num_kv_heads) * kD;
  const int32_t my_c8 = tid & 15;
  const int32_t my_r0 = tid >> 4;  // 0..7
  const size_t col_off =
      static_cast<size_t>(kvh) * kD + static_cast<size_t>(my_c8) * 8u;

  // Stage Q[64 x 128] into XOR-swizzled SMEM
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = it * 8 + my_r0;
    const uint4 qv =
        (r < q_rows)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q + (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads +
                       qh) *
                          kD +
                  my_c8 * 8))
            : make_uint4(0u, 0u, 0u, 0u);
    sm.s_q[swiz_idx8<kVecsD>(r, my_c8)] = qv;
  }
  __syncthreads();

  const int q_r = warp * 16 + (lane & 15);
  const int l_hi = lane >> 4;
  const int kb_r = ((lane >> 4) * 8) + (lane & 7);
  const int kb_c = (lane >> 3) & 1;
  const int v_r = lane & 15;

  const uint32_t q_base[4] = {
      smem_u32_addr(&sm.s_q[swiz_idx8<kVecsD>(q_r, 0 + l_hi)]),
      smem_u32_addr(&sm.s_q[swiz_idx8<kVecsD>(q_r, 2 + l_hi)]),
      smem_u32_addr(&sm.s_q[swiz_idx8<kVecsD>(q_r, 4 + l_hi)]),
      smem_u32_addr(&sm.s_q[swiz_idx8<kVecsD>(q_r, 6 + l_hi)]),
  };
  const uint32_t k_base[4] = {
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(kb_r, 0 + kb_c)]),
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(kb_r, 2 + kb_c)]),
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(kb_r, 4 + kb_c)]),
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(kb_r, 6 + kb_c)]),
  };
  const uint32_t v_base[4] = {
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(v_r, 0 + l_hi)]),
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(v_r, 2 + l_hi)]),
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(v_r, 4 + l_hi)]),
      smem_u32_addr(&sm.s_kv[swiz_idx8<kVecsD>(v_r, 6 + l_hi)]),
  };

  float o[kOBlocks][4];
#pragma unroll
  for (int db = 0; db < kOBlocks; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m0 = kNegInf, m1 = kNegInf;
  float l0 = 0.0f, l1 = 0.0f;

  auto load_kv64 = [&](const half* ch, const int32_t pg[4], int32_t cnt) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const half* pbase =
          ch + static_cast<size_t>(pg[p]) * (16u * tok_stride) + col_off;
      const int c0 = p * 16 + my_r0;
      const int c1 = c0 + 8;
      sm.s_kv[swiz_idx8<kVecsD>(c0, my_c8)] =
          (c0 < cnt) ? ld_global_cs_u4(pbase + my_r0 * tok_stride) : z4;
      sm.s_kv[swiz_idx8<kVecsD>(c1, my_c8)] =
          (c1 < cnt) ? ld_global_cs_u4(pbase + (my_r0 + 8) * tok_stride) : z4;
    }
  };

  for (int32_t kv0 = my_kv_start; kv0 < my_kv_end; kv0 += kBc) {
    const int32_t cnt = min(kBc, my_kv_end - kv0);
    int32_t pg[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      pg[p] = (p * 16 < cnt) ? __ldg(bt + ((kv0 + p * 16) >> 4)) : 0;
    }

    load_kv64(k_cache, pg, cnt);
    __syncthreads();

    union {
      float f[8][4];
      uint32_t u[4][4];
    } sp_reg;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      sp_reg.f[nb][0] = 0.0f; sp_reg.f[nb][1] = 0.0f;
      sp_reg.f[nb][2] = 0.0f; sp_reg.f[nb][3] = 0.0f;
    }

    // 1. Q @ K^T via native Turing m16n8k8 pairs + ldmatrix.x4
#pragma unroll 1
    for (int grp = 0; grp < 2; ++grp) {
      const uint32_t off = static_cast<uint32_t>(grp * 128u);
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const uint4 qa = ldmatrix_x4_nv<false>(q_base[s4] + off);
        const uint32_t kb_a = k_base[s4] + off;
        const uint4 kb0 = ldmatrix_x4_nv<false>(kb_a);
        const uint4 kb1 = ldmatrix_x4_nv<false>(kb_a + 16u * kRowBytes);
        mma_m16n8k8_pair_nv(sp_reg.f[0][0], sp_reg.f[0][1], sp_reg.f[0][2],
                            sp_reg.f[0][3], qa.x, qa.y, qa.z, qa.w, kb0.x,
                            kb0.y);
        mma_m16n8k8_pair_nv(sp_reg.f[1][0], sp_reg.f[1][1], sp_reg.f[1][2],
                            sp_reg.f[1][3], qa.x, qa.y, qa.z, qa.w, kb0.z,
                            kb0.w);
        const uint4 kb2 = ldmatrix_x4_nv<false>(kb_a + 32u * kRowBytes);
        mma_m16n8k8_pair_nv(sp_reg.f[2][0], sp_reg.f[2][1], sp_reg.f[2][2],
                            sp_reg.f[2][3], qa.x, qa.y, qa.z, qa.w, kb1.x,
                            kb1.y);
        mma_m16n8k8_pair_nv(sp_reg.f[3][0], sp_reg.f[3][1], sp_reg.f[3][2],
                            sp_reg.f[3][3], qa.x, qa.y, qa.z, qa.w, kb1.z,
                            kb1.w);
        const uint4 kb3 = ldmatrix_x4_nv<false>(kb_a + 48u * kRowBytes);
        mma_m16n8k8_pair_nv(sp_reg.f[4][0], sp_reg.f[4][1], sp_reg.f[4][2],
                            sp_reg.f[4][3], qa.x, qa.y, qa.z, qa.w, kb2.x,
                            kb2.y);
        mma_m16n8k8_pair_nv(sp_reg.f[5][0], sp_reg.f[5][1], sp_reg.f[5][2],
                            sp_reg.f[5][3], qa.x, qa.y, qa.z, qa.w, kb2.z,
                            kb2.w);
        mma_m16n8k8_pair_nv(sp_reg.f[6][0], sp_reg.f[6][1], sp_reg.f[6][2],
                            sp_reg.f[6][3], qa.x, qa.y, qa.z, qa.w, kb3.x,
                            kb3.y);
        mma_m16n8k8_pair_nv(sp_reg.f[7][0], sp_reg.f[7][1], sp_reg.f[7][2],
                            sp_reg.f[7][3], qa.x, qa.y, qa.z, qa.w, kb3.z,
                            kb3.w);
      }
    }

    // 2. Warp-local deferred-scale FMA online softmax + skip-rescale
    const bool no_mask =
        (cnt == kBc) &&
        (!is_causal || (kv0 + kBc - 1 <= kv_base_pos + q_row0)) &&
        (sliding_window <= 0 ||
         kv0 >= kv_base_pos + q_row0 + q_rows - sliding_window);
    float rm0 = kNegInf, rm1 = kNegInf;
    if (no_mask) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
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
      for (int nb = 0; nb < 8; ++nb) {
        const int c0 = nb * 8 + 2 * t;
        const int c1 = c0 + 1;
        const int p0 = kv0 + c0;
        const int p1 = kv0 + c1;
        if (!((c0 < cnt) && (p0 >= mk0) && (!is_causal || p0 <= qp0)))
          sp_reg.f[nb][0] = kNegInf;
        if (!((c1 < cnt) && (p1 >= mk0) && (!is_causal || p1 <= qp0)))
          sp_reg.f[nb][1] = kNegInf;
        if (!((c0 < cnt) && (p0 >= mk1) && (!is_causal || p0 <= qp1)))
          sp_reg.f[nb][2] = kNegInf;
        if (!((c1 < cnt) && (p1 >= mk1) && (!is_causal || p1 <= qp1)))
          sp_reg.f[nb][3] = kNegInf;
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
              : ((m0 > -1e30f) ? fast_exp2_f32(fmaf(m0, l2s, -nm0_sc)) : 0.0f);
      const float so1 =
          (nm1 == m1)
              ? 1.0f
              : ((m1 > -1e30f) ? fast_exp2_f32(fmaf(m1, l2s, -nm1_sc)) : 0.0f);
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
    for (int kb_i = 0; kb_i < 4; ++kb_i) {
      const float e00 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 0][0], l2s, -nm0_sc));
      const float e01 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 0][1], l2s, -nm0_sc));
      const float e02 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 0][2], l2s, -nm1_sc));
      const float e03 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 0][3], l2s, -nm1_sc));
      const float e10 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 1][0], l2s, -nm0_sc));
      const float e11 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 1][1], l2s, -nm0_sc));
      const float e12 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 1][2], l2s, -nm1_sc));
      const float e13 = fast_exp2_f32(fmaf(sp_reg.f[kb_i * 2 + 1][3], l2s, -nm1_sc));
      pl0 += (e00 + e01) + (e10 + e11);
      pl1 += (e02 + e03) + (e12 + e13);
      sp_reg.u[kb_i][0] = pack_f2h2(e00, e01);
      sp_reg.u[kb_i][1] = pack_f2h2(e02, e03);
      sp_reg.u[kb_i][2] = pack_f2h2(e10, e11);
      sp_reg.u[kb_i][3] = pack_f2h2(e12, e13);
    }
    pl0 += __shfl_xor_sync(0xffffffffu, pl0, 1);
    pl0 += __shfl_xor_sync(0xffffffffu, pl0, 2);
    pl1 += __shfl_xor_sync(0xffffffffu, pl1, 1);
    pl1 += __shfl_xor_sync(0xffffffffu, pl1, 2);
    l0 += pl0;
    l1 += pl1;
    m0 = nm0;
    m1 = nm1;

    // 3. Load V[64 x 128] into shared s_kv, then P @ V
    __syncthreads();
    load_kv64(v_cache, pg, cnt);
    __syncthreads();

#pragma unroll
    for (int kb_i = 0; kb_i < 4; ++kb_i) {
      const uint32_t row_off = static_cast<uint32_t>(kb_i * 16u * kRowBytes);
      const uint32_t pa0 = sp_reg.u[kb_i][0];
      const uint32_t pa1 = sp_reg.u[kb_i][1];
      const uint32_t pa2 = sp_reg.u[kb_i][2];
      const uint32_t pa3 = sp_reg.u[kb_i][3];
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        const uint32_t off = row_off + static_cast<uint32_t>(grp * 128u);
        const int db0 = grp * 8;
        const uint4 vb0 = ldmatrix_x4_nv<true>(v_base[0] + off);
        const uint4 vb1 = ldmatrix_x4_nv<true>(v_base[1] + off);
        mma_m16n8k8_pair_nv(o[db0 + 0][0], o[db0 + 0][1], o[db0 + 0][2],
                            o[db0 + 0][3], pa0, pa1, pa2, pa3, vb0.x, vb0.y);
        mma_m16n8k8_pair_nv(o[db0 + 1][0], o[db0 + 1][1], o[db0 + 1][2],
                            o[db0 + 1][3], pa0, pa1, pa2, pa3, vb0.z, vb0.w);
        const uint4 vb2 = ldmatrix_x4_nv<true>(v_base[2] + off);
        mma_m16n8k8_pair_nv(o[db0 + 2][0], o[db0 + 2][1], o[db0 + 2][2],
                            o[db0 + 2][3], pa0, pa1, pa2, pa3, vb1.x, vb1.y);
        mma_m16n8k8_pair_nv(o[db0 + 3][0], o[db0 + 3][1], o[db0 + 3][2],
                            o[db0 + 3][3], pa0, pa1, pa2, pa3, vb1.z, vb1.w);
        const uint4 vb3 = ldmatrix_x4_nv<true>(v_base[3] + off);
        mma_m16n8k8_pair_nv(o[db0 + 4][0], o[db0 + 4][1], o[db0 + 4][2],
                            o[db0 + 4][3], pa0, pa1, pa2, pa3, vb2.x, vb2.y);
        mma_m16n8k8_pair_nv(o[db0 + 5][0], o[db0 + 5][1], o[db0 + 5][2],
                            o[db0 + 5][3], pa0, pa1, pa2, pa3, vb2.z, vb2.w);
        mma_m16n8k8_pair_nv(o[db0 + 6][0], o[db0 + 6][1], o[db0 + 6][2],
                            o[db0 + 6][3], pa0, pa1, pa2, pa3, vb3.x, vb3.y);
        mma_m16n8k8_pair_nv(o[db0 + 7][0], o[db0 + 7][1], o[db0 + 7][2],
                            o[db0 + 7][3], pa0, pa1, pa2, pa3, vb3.z, vb3.w);
      }
    }
    __syncthreads();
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
              apply_gate_fa2(v0, gh.x), apply_gate_fa2(v1, gh.y));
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
              apply_gate_fa2(v2, gh.x), apply_gate_fa2(v3, gh.y));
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
            (l0 > 0.0f) ? (m0 * softmax_scale + logf(l0)) : kNegInf;
      }
      if (r1_ok) {
        part_lse[sp_row1] =
            (l1 > 0.0f) ? (m1 * softmax_scale + logf(l1)) : kNegInf;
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

// ============================================================================
// 2. Fast FP16 FA2 Prefill D=256 (Br=64, Bc=32, 8 warps = 256T, 52.5 KiB SMEM)
//    4 M-warps x 2 D-warps (128 D/warp -> 64 O regs, 0B spill), parallel
//    row-split softmax (dw=0 -> r0, dw=1 -> r1), optional Split-KV!
// ============================================================================

struct __align__(16) Fa2Fp16D256Smem {
  uint4 s_q[64 * 32];     // 32,768 B
  union {
    uint4 s_kv[32 * 32];  // 16,384 B (shared K, s_part, V sequentially)
    float s_part[64 * 32];//  8,192 B
  };
  uint4 s_p[64 * 4];      //  4,096 B (64 x 32 FP16 P, swiz4)
  float s_so[64];         //    256 B
  float s_invl[64];       //    256 B
};
static_assert(sizeof(Fa2Fp16D256Smem) == 53760u &&
                  sizeof(Fa2Fp16D256Smem) <= kSm75MaxSharedBytes,
              "D=256 FA2 SMEM must fit <= 64 KiB on SM75");

__global__ __launch_bounds__(256, 1) void flash_prefill_fa2_fp16_d256_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache,
    const half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    half* __restrict__ output, float* __restrict__ part_o,
    float* __restrict__ part_lse, int32_t num_seqs, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t sliding_window, float softmax_scale, bool is_causal,
    int32_t split_k) {
  constexpr int kD = 256;
  constexpr int kVecsD = 32;
  constexpr int kBr = 64;
  constexpr int kBc = 32;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<Fa2Fp16D256Smem*>(raw_smem);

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
  const int32_t warp = tid >> 5;   // 0..7
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 1;    // 0..3
  const int32_t dw = warp & 1;     // 0..1
  const int32_t d_slice0 = dw * 128;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r0 = mw * 16 + g;
  const int32_t r1 = r0 + 8;
  const int32_t my_r = (dw == 0) ? r0 : r1;
  const int32_t peer_r = (dw == 0) ? r1 : r0;

  if (split_k > 1 && my_kv_start >= my_kv_end) {
    if (t == 0 && my_r < q_rows) {
      const size_t total_rows = static_cast<size_t>(num_tokens) * num_q_heads;
      const size_t row =
          static_cast<size_t>(q_start + q_row0 + my_r) * num_q_heads + qh;
      part_lse[static_cast<size_t>(sp) * total_rows + row] = kNegInf;
    }
    return;
  }

  const int32_t kvh = qh / (num_q_heads / num_kv_heads);
  const int32_t* bt =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
  const float log2_scale = softmax_scale * kLog2E;
  const size_t tok_stride = static_cast<size_t>(num_kv_heads) * kD;
  const int32_t my_c8 = tid & 31;
  const int32_t my_r0 = tid >> 5;  // 0..7
  const size_t col_off =
      static_cast<size_t>(kvh) * kD + static_cast<size_t>(my_c8) * 8u;

  // Stage Q[64 x 256] into XOR-swizzled SMEM (8 uint4s/thread)
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = it * 8 + my_r0;
    const uint4 qv =
        (r < q_rows)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q + (static_cast<size_t>(q_start + q_row0 + r) * num_q_heads +
                       qh) *
                          kD +
                  my_c8 * 8))
            : make_uint4(0u, 0u, 0u, 0u);
    sm.s_q[swiz_idx8<kVecsD>(r, my_c8)] = qv;
  }
  __syncthreads();

  float o[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m_my = kNegInf;
  float l_my = 0.0f;

  auto load_kv32 = [&](const half* ch, int32_t pg0, int32_t pg1, int32_t cnt) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const half* p0 = ch + static_cast<size_t>(pg0) * (16u * tok_stride) + col_off;
    const half* p1 = ch + static_cast<size_t>(pg1) * (16u * tok_stride) + col_off;
    const int c0 = my_r0;
    const int c1 = my_r0 + 8;
    const int c2 = my_r0 + 16;
    const int c3 = my_r0 + 24;
    sm.s_kv[swiz_idx8<kVecsD>(c0, my_c8)] =
        (c0 < cnt) ? ld_global_cs_u4(p0 + my_r0 * tok_stride) : z4;
    sm.s_kv[swiz_idx8<kVecsD>(c1, my_c8)] =
        (c1 < cnt) ? ld_global_cs_u4(p0 + (my_r0 + 8) * tok_stride) : z4;
    sm.s_kv[swiz_idx8<kVecsD>(c2, my_c8)] =
        (c2 < cnt) ? ld_global_cs_u4(p1 + my_r0 * tok_stride) : z4;
    sm.s_kv[swiz_idx8<kVecsD>(c3, my_c8)] =
        (c3 < cnt) ? ld_global_cs_u4(p1 + (my_r0 + 8) * tok_stride) : z4;
  };

  for (int32_t kv0 = my_kv_start; kv0 < my_kv_end; kv0 += kBc) {
    const int32_t cnt = min(kBc, my_kv_end - kv0);
    const int32_t pg0 = __ldg(bt + (kv0 >> 4));
    const int32_t pg1 = (cnt > 16) ? __ldg(bt + ((kv0 + 16) >> 4)) : 0;

    load_kv32(k_cache, pg0, pg1, cnt);
    __syncthreads();

    // 1. Q[16 x 128] @ K[32 x 128]^T per D-warp
    float s[4][4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
    }
#pragma unroll 1
    for (int dk = 0; dk < 128; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = ldmatrix_x4_nv<false>(smem_u32_addr(
          &sm.s_q[swiz_idx8<kVecsD>(mw * 16 + (lane & 15),
                                    c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const uint4 kb = ldmatrix_x4_nv<false>(smem_u32_addr(
            &sm.s_kv[swiz_idx8<kVecsD>(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                                       c8_base + ((lane >> 3) & 1))]));
        mma_m16n8k8_pair_nv(s[nb][0], s[nb][1], s[nb][2], s[nb][3], qa.x, qa.y,
                            qa.z, qa.w, kb.x, kb.y);
        mma_m16n8k8_pair_nv(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2],
                            s[nb + 1][3], qa.x, qa.y, qa.z, qa.w, kb.z, kb.w);
      }
    }
    __syncthreads();  // Done reading s_kv; alias s_part inside s_kv

    // 2. Exchange disjoint row halves via s_part
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      sm.s_part[peer_r * 32 + c0 + 0] = (dw == 0) ? s[nb][2] : s[nb][0];
      sm.s_part[peer_r * 32 + c0 + 1] = (dw == 0) ? s[nb][3] : s[nb][1];
    }
    __syncthreads();

    // 3. Parallel row-split online softmax (dw=0 -> r0, dw=1 -> r1)
    const bool no_mask =
        (cnt == kBc) &&
        (!is_causal || (kv0 + kBc - 1 <= kv_base_pos + q_row0)) &&
        (sliding_window <= 0 ||
         kv0 >= kv_base_pos + q_row0 + q_rows - sliding_window);
    const int qp = kv_base_pos + q_row0 + my_r;
    const int mk = (sliding_window > 0 && (qp + 1) > sliding_window)
                       ? (qp + 1 - sliding_window)
                       : 0;
    float rm = kNegInf;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const float x0 =
          ((dw == 0) ? s[nb][0] : s[nb][2]) + sm.s_part[my_r * 32 + c0];
      const float x1 =
          ((dw == 0) ? s[nb][1] : s[nb][3]) + sm.s_part[my_r * 32 + c1];
      if (no_mask) {
        s[nb][0] = x0 * log2_scale;
        s[nb][1] = x1 * log2_scale;
      } else {
        const int p0 = kv0 + c0;
        const int p1 = kv0 + c1;
        s[nb][0] = ((c0 < cnt) && (p0 >= mk) && (!is_causal || p0 <= qp))
                       ? (x0 * log2_scale)
                       : kNegInf;
        s[nb][1] = ((c1 < cnt) && (p1 >= mk) && (!is_causal || p1 <= qp))
                       ? (x1 * log2_scale)
                       : kNegInf;
      }
      rm = fmaxf(rm, fmaxf(s[nb][0], s[nb][1]));
    }
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));

    const float nm = fmaxf(m_my, rm);
    const float so =
        (m_my > -1e30f && nm > -1e30f) ? fast_exp2_f32(m_my - nm) : 0.0f;
    l_my *= so;

    float pl = 0.0f;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const float e0 =
          (s[nb][0] > -1e30f) ? fast_exp2_f32(s[nb][0] - nm) : 0.0f;
      const float e1 =
          (s[nb][1] > -1e30f) ? fast_exp2_f32(s[nb][1] - nm) : 0.0f;
      pl += e0 + e1;
      half* p_row = reinterpret_cast<half*>(&sm.s_p[swiz4(my_r, nb)]);
      *reinterpret_cast<half2*>(p_row + 2 * t) = __floats2half2_rn(e0, e1);
    }
    pl += __shfl_xor_sync(0xffffffffu, pl, 1);
    pl += __shfl_xor_sync(0xffffffffu, pl, 2);
    l_my += pl;
    m_my = nm;
    if (t == 0) sm.s_so[my_r] = so;
    __syncthreads();  // Done reading s_part; load V into s_kv

    // 4. Load V[32 x 256] into s_kv, rescale O, compute P @ V
    load_kv32(v_cache, pg0, pg1, cnt);
    __syncthreads();

    const float so0 = sm.s_so[r0];
    const float so1 = sm.s_so[r1];
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      o[db][0] *= so0; o[db][1] *= so0;
      o[db][2] *= so1; o[db][3] *= so1;
    }

#pragma unroll 1
    for (int kb = 0; kb < 2; ++kb) {
      const uint4 pa = ldmatrix_x4_nv<false>(smem_u32_addr(
          &sm.s_p[swiz4(mw * 16 + (lane & 15), kb * 2 + (lane >> 4))]));
      const int kv_k = kb * 16;
#pragma unroll
      for (int db = 0; db < 16; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = ldmatrix_x4_nv<true>(smem_u32_addr(
            &sm.s_kv[swiz_idx8<kVecsD>(kv_k + (lane & 15),
                                       c8_base + (lane >> 4))]));
        mma_m16n8k8_pair_nv(o[db][0], o[db][1], o[db][2], o[db][3], pa.x, pa.y,
                            pa.z, pa.w, vb.x, vb.y);
        mma_m16n8k8_pair_nv(o[db + 1][0], o[db + 1][1], o[db + 1][2],
                            o[db + 1][3], pa.x, pa.y, pa.z, pa.w, vb.z, vb.w);
      }
    }
    __syncthreads();
  }

  if (t == 0) {
    sm.s_invl[my_r] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
  }
  __syncthreads();
  const float inv_l0 = sm.s_invl[r0];
  const float inv_l1 = sm.s_invl[r1];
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
    for (int db = 0; db < 16; ++db) {
      const int d0 = d_slice0 + db * 8 + 2 * t;
      if (r0_ok) {
        const float v0 = o[db][0] * inv_l0;
        const float v1 = o[db][1] * inv_l0;
        if (gate != nullptr) {
          const half2 gh =
              __ldg(reinterpret_cast<const half2*>(gate + base0 + d0));
          *reinterpret_cast<half2*>(output + base0 + d0) = __halves2half2(
              apply_gate_fa2(v0, gh.x), apply_gate_fa2(v1, gh.y));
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
              apply_gate_fa2(v2, gh.x), apply_gate_fa2(v3, gh.y));
        } else {
          *reinterpret_cast<half2*>(output + base1 + d0) =
              __floats2half2_rn(v2, v3);
        }
      }
    }
  } else {
    const size_t total_rows = static_cast<size_t>(num_tokens) * num_q_heads;
    if (t == 0 && my_r < q_rows) {
      const size_t my_row_g =
          static_cast<size_t>(q_start + q_row0 + my_r) * num_q_heads + qh;
      part_lse[static_cast<size_t>(sp) * total_rows + my_row_g] =
          (l_my > 0.0f) ? (m_my * kLn2 + logf(l_my)) : kNegInf;
    }
    const size_t pbase0 =
        (static_cast<size_t>(sp) * total_rows + row0_g) * kD;
    const size_t pbase1 =
        (static_cast<size_t>(sp) * total_rows + row1_g) * kD;
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      const int d0 = d_slice0 + db * 8 + 2 * t;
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

// kParts: the widest split count the instance takes; the loops over it are unrolled.
template <int kD, int kParts>
__global__ __launch_bounds__(kD, 2) void fa2_splitkv_combine_sm75_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_lse,
    const half* __restrict__ gate, half* __restrict__ output,
    int32_t num_tokens, int32_t num_q_heads, int32_t split_k) {
  const size_t total_rows = static_cast<size_t>(num_tokens) * num_q_heads;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (row >= total_rows || d >= kD) return;

  float max_lse = kNegInf;
  float lse_v[kParts];
#pragma unroll
  for (int s = 0; s < kParts; ++s) {
    lse_v[s] = (s < split_k)
                   ? __ldg(part_lse + static_cast<size_t>(s) * total_rows + row)
                   : kNegInf;
    if (lse_v[s] > max_lse) max_lse = lse_v[s];
  }
  float denom = 0.0f;
  float w[kParts];
#pragma unroll
  for (int s = 0; s < kParts; ++s) {
    w[s] = (s < split_k && lse_v[s] > -1e30f && max_lse > -1e30f)
               ? __expf(lse_v[s] - max_lse)
               : 0.0f;
    denom += w[s];
  }
  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < kParts; ++s) {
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

#include "kernels/attention/flash_prefill_gen_sm75.cuh"
#include "kernels/attention/flash_prefill_d512_sm75.cuh"

}  // namespace

OnecatStatus launch_flash_prefill_d256_grouped_sm75(const OnecatPagedAttnDesc* desc,
                                                    cudaStream_t stream, bool& ran);

template <int kD>
static OnecatStatus launch_fa2_splitkv_combine(const float* part_o, const float* part_lse,
                                               const half* gate, half* output,
                                               int32_t num_tokens, int32_t num_q_heads,
                                               int32_t split_k, cudaStream_t stream) {
  const unsigned total_rows = static_cast<unsigned>(num_tokens * num_q_heads);
  if (split_k <= 4) {
    fa2_splitkv_combine_sm75_kernel<kD, 4><<<total_rows, kD, 0, stream>>>(
        part_o, part_lse, gate, output, num_tokens, num_q_heads, split_k);
  } else {
    fa2_splitkv_combine_sm75_kernel<kD, kFa2MaxSplits><<<total_rows, kD, 0, stream>>>(
        part_o, part_lse, gate, output, num_tokens, num_q_heads, split_k);
  }
  return check_kernel_launch("fa2_splitkv_combine_sm75");
}

OnecatStatus launch_flash_prefill_fa2_sm75(const OnecatPagedAttnDesc* desc,
                                           const void* gate,
                                           cudaStream_t stream, int32_t sms) {
  if (!desc || desc->num_seqs <= 0 || desc->max_q_len <= 0) return ONECAT_OK;
  if (((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->output) & 3u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->kv_codec == ONECAT_KV_FP16 &&
      (((reinterpret_cast<uintptr_t>(desc->k_cache) & 15u) != 0u) ||
       ((reinterpret_cast<uintptr_t>(desc->v_cache) & 15u) != 0u))) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((desc->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
       desc->kv_codec == ONECAT_KV_FP8_E4M3) &&
      (((reinterpret_cast<uintptr_t>(desc->k_cache) & 7u) != 0u) ||
       ((reinterpret_cast<uintptr_t>(desc->v_cache) & 7u) != 0u))) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((desc->kv_codec == ONECAT_KV_TQ4_NC ||
       desc->kv_codec == ONECAT_KV_NVFP4_PLANAR) &&
      (((reinterpret_cast<uintptr_t>(desc->k_cache) & 3u) != 0u) ||
       ((reinterpret_cast<uintptr_t>(desc->v_cache) & 3u) != 0u))) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  int dev = 0;
  cudaGetDevice(&dev);
  const auto* g_ptr = static_cast<const half*>(gate);

  // head_dim 256: the grouped-query kernel takes the shapes it is faster on.
  if (gate == nullptr) {
    bool ran = false;
    const OnecatStatus st = launch_flash_prefill_d256_grouped_sm75(desc, stream, ran);
    if (st != ONECAT_OK || ran) return st;
  }

  if (desc->kv_codec == ONECAT_KV_FP16 && desc->block_size == 16 &&
      (desc->head_dim == 128 || desc->head_dim == 256) &&
      !needs_bound_ahead(desc->is_causal, desc->sliding_window, desc->max_q_len)) {
    const int32_t num_q_tiles = ceil_div(desc->max_q_len, 64);
    int32_t split_k = 1;
    float* part_lse = nullptr;
    float* part_o = nullptr;
    if (desc->workspace != nullptr) {
      const size_t rows = static_cast<size_t>(desc->num_tokens) * desc->num_q_heads;
      auto lse_bytes = [&](int32_t s) {
        return (static_cast<size_t>(s) * rows * sizeof(float) + 255u) & ~size_t(255u);
      };
      auto part_bytes = [&](int32_t s) {
        return lse_bytes(s) + static_cast<size_t>(s) * rows *
                                  static_cast<size_t>(desc->head_dim) * sizeof(float);
      };
      int32_t max_splits = kFa2MaxSplits;
      while (max_splits > 1 && part_bytes(max_splits) > desc->workspace_bytes) --max_splits;
      if (max_splits > 1) {
        // CTAs resident per SM: the d128 kernel takes 32 KiB of shared memory, the d256 one more
        // than half of the 64 KiB.
        const bool is_d128 = desc->head_dim == 128;
        const Fa2SplitGrid grid{desc->max_q_len,
                                desc->max_kv_len,
                                desc->num_q_heads,
                                desc->num_kv_heads,
                                desc->num_seqs,
                                is_d128 ? 64 : 32,
                                sms * (is_d128 ? 2 : 1),
                                sms,
                                device_sm_count_cached(dev),
                                desc->sliding_window,
                                desc->is_causal};
        split_k = fa2_prefill_splits(grid, max_splits);
      }
      if (split_k > 1) {
        part_lse = static_cast<float*>(desc->workspace);
        part_o = reinterpret_cast<float*>(static_cast<uint8_t*>(desc->workspace) +
                                          lse_bytes(split_k));
      }
    }

    const dim3 grid(static_cast<unsigned>(desc->num_q_heads),
                    static_cast<unsigned>(num_q_tiles * split_k),
                    static_cast<unsigned>(desc->num_seqs));
    if (desc->head_dim == 128) {
      static std::atomic<uint32_t> s_d128_mask{0u};
      if (dev >= 0 && dev < 16) {
        const uint32_t bit = 1u << static_cast<unsigned>(dev);
        if ((s_d128_mask.load(std::memory_order_acquire) & bit) == 0u) {
          cudaFuncSetAttribute(flash_prefill_fa2_fp16_d128_sm75_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
          s_d128_mask.fetch_or(bit, std::memory_order_release);
        }
      }
      flash_prefill_fa2_fp16_d128_sm75_kernel<<<grid, 128, 0, stream>>>(
          static_cast<const half*>(desc->q),
          static_cast<const half*>(desc->k_cache),
          static_cast<const half*>(desc->v_cache), desc->block_table,
          desc->seq_lens, desc->query_start_loc, g_ptr,
          static_cast<half*>(desc->output), part_o, part_lse, desc->num_seqs,
          desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->sliding_window, desc->softmax_scale,
          desc->is_causal, split_k);
      OnecatStatus st = check_kernel_launch("flash_prefill_fa2_fp16_d128_sm75");
      if (st != ONECAT_OK || split_k == 1) return st;
      return launch_fa2_splitkv_combine<128>(part_o, part_lse, g_ptr,
                                             static_cast<half*>(desc->output), desc->num_tokens,
                                             desc->num_q_heads, split_k, stream);
    } else {
      constexpr size_t kSmem = sizeof(Fa2Fp16D256Smem);
      static std::atomic<uint32_t> s_d256_mask{0u};
      if (dev >= 0 && dev < 16) {
        const uint32_t bit = 1u << static_cast<unsigned>(dev);
        if ((s_d256_mask.load(std::memory_order_acquire) & bit) == 0u) {
          cudaFuncSetAttribute(flash_prefill_fa2_fp16_d256_sm75_kernel,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSmem));
          cudaFuncSetAttribute(flash_prefill_fa2_fp16_d256_sm75_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
          s_d256_mask.fetch_or(bit, std::memory_order_release);
        }
      }
      flash_prefill_fa2_fp16_d256_sm75_kernel<<<grid, 256, kSmem, stream>>>(
          static_cast<const half*>(desc->q),
          static_cast<const half*>(desc->k_cache),
          static_cast<const half*>(desc->v_cache), desc->block_table,
          desc->seq_lens, desc->query_start_loc, g_ptr,
          static_cast<half*>(desc->output), part_o, part_lse, desc->num_seqs,
          desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
          desc->num_kv_heads, desc->sliding_window, desc->softmax_scale,
          desc->is_causal, split_k);
      OnecatStatus st = check_kernel_launch("flash_prefill_fa2_fp16_d256_sm75");
      if (st != ONECAT_OK || split_k == 1) return st;
      return launch_fa2_splitkv_combine<256>(part_o, part_lse, g_ptr,
                                             static_cast<half*>(desc->output), desc->num_tokens,
                                             desc->num_q_heads, split_k, stream);
    }
  }

  if (desc->head_dim == 64) {
    return (desc->kv_codec == ONECAT_KV_FP16)
               ? launch_fa2_gen_codec<64, 64, 64, 4, 1, true>(desc, dev, g_ptr,
                                                              stream)
               : launch_fa2_gen_codec<64, 64, 64, 4, 1, false>(desc, dev, g_ptr,
                                                               stream);
  }
  if (desc->head_dim == 128) {
    return (desc->kv_codec == ONECAT_KV_FP16)
               ? launch_fa2_gen_codec<128, 64, 32, 4, 1, true>(desc, dev, g_ptr,
                                                               stream)
               : launch_fa2_gen_codec<128, 64, 32, 4, 1, false>(
                     desc, dev, g_ptr, stream);
  }
  if (desc->head_dim == 256) {
    return (desc->kv_codec == ONECAT_KV_FP16)
               ? launch_fa2_gen_codec<256, 64, 32, 4, 2, true>(desc, dev, g_ptr,
                                                               stream)
               : launch_fa2_gen_codec<256, 64, 32, 4, 2, false>(
                     desc, dev, g_ptr, stream);
  }
  if (desc->head_dim == 512) {
    return launch_fa2_d512_sm75(desc, dev, g_ptr, stream);
  }
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace onecat::sm75::attn_detail

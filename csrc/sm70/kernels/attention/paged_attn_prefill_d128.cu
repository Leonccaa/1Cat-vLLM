// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: SM70 fused prefill attention for head_dim = 128
// (128x128 tiles, 4x2 warps, 1 CTA/SM, direct paged KV, split KV).
//
// All query heads that share a KV head are rows of one tile, so K and V are read once for
// the group. A short query over a long cache is split along the KV axis until the 80 SMs
// are busy. Q (32 KiB) stays in SMEM for the whole CTA; K and V stream past L1.
// Causal sliding windows are handled too. With one split the CTA writes the FP16 output itself and needs no workspace.

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <type_traits>

#include "paged_attn_common.cuh"

namespace {

constexpr int32_t kD = 128;

struct __align__(16) Fa2D128Smem {
  union {
    struct {
      __half q[128][kD];  // 32,768 B, resident until the epilogue
      union {
        __half k[2][128][32];  // 16,384 B, double-buffered K columns
        __half p[128][128];    // 32,768 B
      } u;
    } t;
    float o[128][kD];  // 65,536 B, epilogue
  } a;
  __half v[2][32][kD];  // 16,384 B, double-buffered V rows
  float m_cur[128];
  float l_cur[128];
  float alpha[128];
  float red[128][2];  // per-warp max, then per-warp sum
  float k_sc[128];
  float v_sc[128];
  int32_t kv_sh[128];
  int32_t row_kv_lo[128];
  int32_t row_kv_hi[128];
};
static_assert(sizeof(Fa2D128Smem) <= 98304u, "SM70 allows 96 KiB of SMEM");

__device__ __forceinline__ uint4 load_half8(const __half* p) {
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

__device__ __forceinline__ void store_float8_as_half(__half* p, float4 lo,
                                                     float4 hi, float s) {
  const half2 h01 = __floats2half2_rn(lo.x * s, lo.y * s);
  const half2 h23 = __floats2half2_rn(lo.z * s, lo.w * s);
  const half2 h45 = __floats2half2_rn(hi.x * s, hi.y * s);
  const half2 h67 = __floats2half2_rn(hi.z * s, hi.w * s);
  const uint4 v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                             *reinterpret_cast<const uint32_t*>(&h23),
                             *reinterpret_cast<const uint32_t*>(&h45),
                             *reinterpret_cast<const uint32_t*>(&h67));
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(p) = v;
  } else {
    const __half* src = reinterpret_cast<const __half*>(&v);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) p[j] = src[j];
  }
}

// XOR of the 16-byte column index: eight neighbouring rows never share a bank.
__device__ __forceinline__ int32_t swz_row128(int32_t row) {
  return ((row & 1) << 2) | ((row >> 1) & 3);
}
__device__ __forceinline__ int32_t swz_row32(int32_t row) {
  return ((row >> 1) & 3) ^ ((row >> 2) & 2);
}

// INT8 -> FP16 / 64 without a conversion: 0x4C00 | (i8 ^ 0x80) is 18 + i8 / 64 exactly.
__device__ __forceinline__ uint4 unpack_int8x8_div64(uint2 r) {
  const uint32_t wx = r.x ^ 0x80808080u;
  const uint32_t wy = r.y ^ 0x80808080u;
  const uint32_t c = 0x4C804C80u;
  const half2 hc = *reinterpret_cast<const half2*>(&c);
  const uint32_t b0 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b1 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4342u);
  const uint32_t b2 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b3 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4342u);
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&b0), hc);
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&b1), hc);
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&b2), hc);
  const half2 h3 = __hsub2(*reinterpret_cast<const half2*>(&b3), hc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 1) void fa2_prefill_d128_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, float* __restrict__ o_partial,
    float* __restrict__ m_partial, float* __restrict__ l_partial,
    __half* __restrict__ output, int32_t m_rows, int32_t gqa_ratio,
    int32_t kv_head, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t max_blocks_per_seq, int32_t bsh, int32_t window, int32_t split_k,
    float scale_log2,
    bool is_causal) {
  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<Fa2D128Smem*>(raw_smem);

  constexpr bool kFp16 = (kCodec == ONECAT_KV_FP16);
  constexpr float kScMul = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 64.0f : 256.0f;
  using KVStorageT = typename std::conditional<kFp16, __half, uint8_t>::type;
  using KVLoadT = typename std::conditional<kFp16, uint4, uint2>::type;

  // The last tile reads the most KV: start it first.
  const int32_t m_base =
      (static_cast<int32_t>(gridDim.x) - 1 - static_cast<int32_t>(blockIdx.x)) << 7;
  if (m_base >= m_rows) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = wid >> 1;
  const int32_t nw = wid & 1;
  const int32_t quad = (lane >> 2) & 3;

  const int32_t kv_len = __ldg(seq_lens);
  const int32_t q_len = __ldg(query_start_loc + 1) - __ldg(query_start_loc);
  const int32_t prefix_len = max(0, kv_len - q_len);
  auto row_hi = [&](int32_t row) -> int32_t {
    if (row >= m_rows) return 0;
    return is_causal ? min(kv_len, prefix_len + row / gqa_ratio + 1) : kv_len;
  };
  auto row_lo = [&](int32_t row) -> int32_t {
    return window > 0 ? max(0, prefix_len + row / gqa_ratio - window + 1) : 0;
  };
  const int32_t last_row = min(m_base + 127, m_rows - 1);
  const int32_t first_hi = row_hi(m_base);
  const int32_t last_lo = row_lo(last_row);
  const int32_t active_tiles = (row_hi(last_row) + 127) >> 7;
  // The same split borders for every query tile, so a wave reads the same KV from L2.
  const int32_t per_split = (((kv_len + 127) >> 7) + split_k - 1) / split_k;
  // A window is short, so it is never split.
  const int32_t t_beg = window > 0 ? row_lo(m_base) >> 7
                                   : static_cast<int32_t>(blockIdx.y) * per_split;
  const int32_t t_end = window > 0 ? active_tiles : min(active_tiles, t_beg + per_split);

  if (t_beg >= t_end) {
    if (split_k > 1 && tid < 128 && m_base + tid < m_rows) {
      const int64_t at = static_cast<int64_t>(blockIdx.y) * m_rows + m_base + tid;
      m_partial[at] = -FLT_MAX;
      l_partial[at] = 0.0f;
    }
    return;
  }

  auto resolve_kv_tile = [&](int32_t kv_t) {
    if (tid >= 128) return;
    const int32_t kv_pos = (kv_t << 7) + tid;
    int32_t sh = kv_head;
    bool valid = false;
    if (kv_pos < kv_len) {
      const int32_t lblk = kv_pos >> bsh;
      const int32_t pblk = (lblk < max_blocks_per_seq) ? __ldcg(block_table + lblk) : -1;
      if (pblk >= 0) {
        sh = ((pblk << bsh) + (kv_pos & ((1 << bsh) - 1))) * num_kv_heads + kv_head;
        valid = true;
      }
    }
    sm.kv_sh[tid] = sh;
    if constexpr (!kFp16) {
      sm.k_sc[tid] = valid ? (__ldcg(k_scales + sh) * kScMul * scale_log2) : 0.0f;
      sm.v_sc[tid] = valid ? (__ldcg(v_scales + sh) * kScMul) : 0.0f;
    }
  };
  auto ld_kv = [](const KVStorageT* p) -> KVLoadT {
    return __ldcg(reinterpret_cast<const KVLoadT*>(p));
  };
  auto to_half8 = [](KVLoadT raw) -> uint4 {
    if constexpr (kFp16) {
      return raw;
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return unpack_int8x8_div64(raw);
    } else {
      return make_uint4(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                        e4m3x2_to_half2_div256(raw.x, 0x4342u),
                        e4m3x2_to_half2_div256(raw.y, 0x4140u),
                        e4m3x2_to_half2_div256(raw.y, 0x4342u));
    }
  };

  if (tid < 128) {
    sm.m_cur[tid] = -1e20f;
    sm.l_cur[tid] = 0.0f;
    sm.row_kv_lo[tid] = row_lo(m_base + tid);
    sm.row_kv_hi[tid] = row_hi(m_base + tid);
  }
  resolve_kv_tile(t_beg);
#pragma unroll 1
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t g = tid + (i << 8);
    const int32_t r = g >> 4;
    const int32_t c8 = g & 15;
    const int32_t row = m_base + r;
    uint4 u = make_uint4(0u, 0u, 0u, 0u);
    if (row < m_rows) {
      const int32_t tok = row / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
      u = load_half8(q + (static_cast<int64_t>(tok) * num_q_heads + qh) * kD + (c8 << 3));
    }
    *reinterpret_cast<uint4*>(&sm.a.t.q[r][(c8 ^ swz_row128(r)) << 3]) = u;
  }

  MmaTile8x32 o00, o01, o10, o11, o20, o21, o30, o31;
  o00.zero(); o01.zero(); o10.zero(); o11.zero();
  o20.zero(); o21.zero(); o30.zero(); o31.zero();

  // K staging: 256 threads write rows 0..63 and 64..127 of 32 columns.
  const int32_t k_row = tid >> 2;
  const int32_t k_c8 = tid & 3;
  const int32_t k_wr = (k_row << 5) | ((k_c8 ^ swz_row32(k_row)) << 3);
  // V staging: 256 threads write rows 0..15 and 16..31 of 128 columns.
  const int32_t v_row = (wid << 1) + (lane >> 4);
  const int32_t v_c8 = lane & 15;
  const int32_t v_wr = (v_row << 7) | ((v_c8 ^ ((v_row & 2) << 1)) << 3);
  const bool v_swap = (v_row & 1) != 0;
  auto to_v = [&](KVLoadT raw) -> uint4 {
    const uint4 u = to_half8(raw);
    return v_swap ? make_uint4(u.z, u.w, u.x, u.y) : u;
  };
  const KVStorageT* k_base = static_cast<const KVStorageT*>(k_cache) + (k_c8 << 3);
  const KVStorageT* v_base = static_cast<const KVStorageT*>(v_cache) + (v_c8 << 3);

  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t r_a = (mw << 5) + in_quad;
  const int32_t m_a = swz_row128(r_a);
  const int32_t r_b = (nw << 6) + (quad << 3) + in_quad;
  const int32_t m_b = swz_row32(r_b);
  const int32_t r_e0 = (mw << 5) + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c_n0 = (nw << 6) + (quad << 3) + (lane & 2);
  const bool is_rep = ((lane & 14) == 0);
  const int32_t v_k = lane & 3;
  const int32_t p4_0 = ((nw << 4) + (quad << 1) + ((lane & 16) >> 4)) ^
                       ((lane & 1) | ((lane & 2) << 2));
  const int32_t p4_1 = p4_0 ^ 8;

  auto ld_q = [&](int32_t sub, int32_t col) -> uint4 {
    return *reinterpret_cast<const uint4*>(&sm.a.t.q[r_a + sub][(col ^ m_a) << 3]);
  };
  auto ld_p = [&](int32_t sub, int32_t col) -> uint4 {
    return *reinterpret_cast<const uint4*>(&sm.a.t.u.p[r_a + sub][(col ^ m_a) << 3]);
  };
  auto ld_k = [&](int32_t buf, int32_t sub, int32_t c8) -> uint4 {
    return *reinterpret_cast<const uint4*>(&sm.a.t.u.k[buf][r_b + sub][(c8 ^ m_b) << 3]);
  };
  auto ld_v = [&](int32_t buf, int32_t row, int32_t p4) -> uint2 {
    return *reinterpret_cast<const uint2*>(&sm.v[buf][row][p4 << 2]);
  };
  __syncthreads();

#pragma unroll 1
  for (int32_t kv_t = t_beg; kv_t < t_end; ++kv_t) {
    // ---- 1. S = Q K^T ----
    const KVStorageT* gk0 = k_base + (static_cast<int64_t>(sm.kv_sh[k_row]) << 7);
    const KVStorageT* gk1 = k_base + (static_cast<int64_t>(sm.kv_sh[k_row + 64]) << 7);
    KVLoadT rk0 = ld_kv(gk0);
    KVLoadT rk1 = ld_kv(gk1);
    KVLoadT rv0 = ld_kv(v_base + (static_cast<int64_t>(sm.kv_sh[v_row]) << 7));
    KVLoadT rv1 = ld_kv(v_base + (static_cast<int64_t>(sm.kv_sh[v_row + 16]) << 7));
    *reinterpret_cast<uint4*>(&sm.a.t.u.k[0][0][0] + k_wr) = to_half8(rk0);
    *reinterpret_cast<uint4*>(&sm.a.t.u.k[0][0][0] + k_wr + 2048) = to_half8(rk1);

    MmaTile8x32 s00, s01, s10, s11, s20, s21, s30, s31;
    s00.zero(); s01.zero(); s10.zero(); s11.zero();
    s20.zero(); s21.zero(); s30.zero(); s31.zero();
    uint4 a0 = ld_q(0, 0), a1 = ld_q(8, 0), a2 = ld_q(16, 0), a3 = ld_q(24, 0);
    __syncthreads();
    uint4 b0 = ld_k(0, 0, 0), b1 = ld_k(0, 32, 0);

#pragma unroll 1
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t cur = ks & 1;
      if (ks < 3) {
        gk0 += 32;
        gk1 += 32;
        rk0 = ld_kv(gk0);
        rk1 = ld_kv(gk1);
      }
#pragma unroll
      for (int32_t c8 = 0; c8 < 4; ++c8) {
        uint4 na0 = a0, na1 = a1, na2 = a2, na3 = a3, nb0 = b0, nb1 = b1;
        if (c8 < 3 || ks < 3) {
          const int32_t col = (ks << 2) + c8 + 1;
          na0 = ld_q(0, col);
          na1 = ld_q(8, col);
          na2 = ld_q(16, col);
          na3 = ld_q(24, col);
        }
        if (c8 < 3) {
          nb0 = ld_k(cur, 0, c8 + 1);
          nb1 = ld_k(cur, 32, c8 + 1);
        }
        s00.mma_rc(a0.x, a0.y, b0.x, b0.y);
        s01.mma_rc(a0.x, a0.y, b1.x, b1.y);
        s10.mma_rc(a1.x, a1.y, b0.x, b0.y);
        s11.mma_rc(a1.x, a1.y, b1.x, b1.y);
        s20.mma_rc(a2.x, a2.y, b0.x, b0.y);
        s21.mma_rc(a2.x, a2.y, b1.x, b1.y);
        s30.mma_rc(a3.x, a3.y, b0.x, b0.y);
        s31.mma_rc(a3.x, a3.y, b1.x, b1.y);
        s00.mma_rc(a0.z, a0.w, b0.z, b0.w);
        s01.mma_rc(a0.z, a0.w, b1.z, b1.w);
        s10.mma_rc(a1.z, a1.w, b0.z, b0.w);
        s11.mma_rc(a1.z, a1.w, b1.z, b1.w);
        s20.mma_rc(a2.z, a2.w, b0.z, b0.w);
        s21.mma_rc(a2.z, a2.w, b1.z, b1.w);
        s30.mma_rc(a3.z, a3.w, b0.z, b0.w);
        s31.mma_rc(a3.z, a3.w, b1.z, b1.w);
        a0 = na0; a1 = na1; a2 = na2; a3 = na3;
        b0 = nb0; b1 = nb1;
      }
      if (ks < 3) {
        __half* dst = &sm.a.t.u.k[cur ^ 1][0][0] + k_wr;
        *reinterpret_cast<uint4*>(dst) = to_half8(rk0);
        *reinterpret_cast<uint4*>(dst + 2048) = to_half8(rk1);
        __syncthreads();
        b0 = ld_k(cur ^ 1, 0, 0);
        b1 = ld_k(cur ^ 1, 32, 0);
      }
    }
    // V[0] was last read before the previous tile's closing barrier.
    *reinterpret_cast<uint4*>(&sm.v[0][0][0] + v_wr) = to_v(rv0);
    *reinterpret_cast<uint4*>(&sm.v[0][0][0] + v_wr + 2048) = to_v(rv1);

    // ---- 2. Online softmax ----
    if constexpr (!kFp16) {
      const float c0 = sm.k_sc[c_n0 + 0], c1 = sm.k_sc[c_n0 + 1];
      const float c4 = sm.k_sc[c_n0 + 4], c5 = sm.k_sc[c_n0 + 5];
      const float d0 = sm.k_sc[c_n0 + 32], d1 = sm.k_sc[c_n0 + 33];
      const float d4 = sm.k_sc[c_n0 + 36], d5 = sm.k_sc[c_n0 + 37];
      auto scale_pair = [&](MmaTile8x32& t0, MmaTile8x32& t1) {
        t0.v0 *= c0; t0.v2 *= c0; t0.v1 *= c1; t0.v3 *= c1;
        t0.v4 *= c4; t0.v6 *= c4; t0.v5 *= c5; t0.v7 *= c5;
        t1.v0 *= d0; t1.v2 *= d0; t1.v1 *= d1; t1.v3 *= d1;
        t1.v4 *= d4; t1.v6 *= d4; t1.v5 *= d5; t1.v7 *= d5;
      };
      scale_pair(s00, s01);
      scale_pair(s10, s11);
      scale_pair(s20, s21);
      scale_pair(s30, s31);
    }
    const int32_t kv_base = kv_t << 7;
    if (kv_base + 128 > first_hi || kv_base < last_lo) {
      const int32_t k0 = kv_base + c_n0;
      auto mask_row = [&](float& w0, float& w1, float& w4, float& w5, int32_t k,
                          int32_t lo, int32_t hi) {
        if (k + 0 >= hi || k + 0 < lo) w0 = -1e30f;
        if (k + 1 >= hi || k + 1 < lo) w1 = -1e30f;
        if (k + 4 >= hi || k + 4 < lo) w4 = -1e30f;
        if (k + 5 >= hi || k + 5 < lo) w5 = -1e30f;
      };
      auto mask_pair = [&](MmaTile8x32& t0, MmaTile8x32& t1, int32_t re) {
        const int32_t loe = sm.row_kv_lo[re], loo = sm.row_kv_lo[re + 2];
        const int32_t hie = sm.row_kv_hi[re], hio = sm.row_kv_hi[re + 2];
        mask_row(t0.v0, t0.v1, t0.v4, t0.v5, k0, loe, hie);
        mask_row(t1.v0, t1.v1, t1.v4, t1.v5, k0 + 32, loe, hie);
        mask_row(t0.v2, t0.v3, t0.v6, t0.v7, k0, loo, hio);
        mask_row(t1.v2, t1.v3, t1.v6, t1.v7, k0 + 32, loo, hio);
      };
      mask_pair(s00, s01, r_e0 + 0);
      mask_pair(s10, s11, r_e0 + 8);
      mask_pair(s20, s21, r_e0 + 16);
      mask_pair(s30, s31, r_e0 + 24);
    }
    auto do_max = [&](const MmaTile8x32& t0, const MmaTile8x32& t1, int32_t re) {
      float me = fmaxf(fmaxf(fmaxf(t0.v0, t0.v1), fmaxf(t0.v4, t0.v5)),
                       fmaxf(fmaxf(t1.v0, t1.v1), fmaxf(t1.v4, t1.v5)));
      float mo = fmaxf(fmaxf(fmaxf(t0.v2, t0.v3), fmaxf(t0.v6, t0.v7)),
                       fmaxf(fmaxf(t1.v2, t1.v3), fmaxf(t1.v6, t1.v7)));
#pragma unroll
      for (int32_t s = 2; s <= 8; s <<= 1) {
        me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, s));
        mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, s));
      }
      if (is_rep) {
        sm.red[re][nw] = kFp16 ? me * scale_log2 : me;
        sm.red[re + 2][nw] = kFp16 ? mo * scale_log2 : mo;
      }
    };
    do_max(s00, s01, r_e0 + 0);
    do_max(s10, s11, r_e0 + 8);
    do_max(s20, s21, r_e0 + 16);
    do_max(s30, s31, r_e0 + 24);
    __syncthreads();
    if (tid < 128) {
      const float mt = fmaxf(sm.red[tid][0], sm.red[tid][1]);
      const float mo = sm.m_cur[tid];
      const bool has_prev = sm.l_cur[tid] > 0.0f;
      float al = 1.0f;
      if (mt > -1e25f) {
        const float mn = has_prev ? fmaxf(mo, mt) : mt;
        sm.m_cur[tid] = mn;
        if (has_prev && mn > mo) al = fast_exp2(mo - mn);
      }
      sm.alpha[tid] = al;
    }
    __syncthreads();

    float vs0 = 1.0f, vs1 = 1.0f, vs4 = 1.0f, vs5 = 1.0f;
    float ws0 = 1.0f, ws1 = 1.0f, ws4 = 1.0f, ws5 = 1.0f;
    if constexpr (!kFp16) {
      vs0 = sm.v_sc[c_n0 + 0]; vs1 = sm.v_sc[c_n0 + 1];
      vs4 = sm.v_sc[c_n0 + 4]; vs5 = sm.v_sc[c_n0 + 5];
      ws0 = sm.v_sc[c_n0 + 32]; ws1 = sm.v_sc[c_n0 + 33];
      ws4 = sm.v_sc[c_n0 + 36]; ws5 = sm.v_sc[c_n0 + 37];
    }
    auto ex = [&](float s, float nm) -> float {
      return kFp16 ? fast_exp2(fmaf(s, scale_log2, nm)) : fast_exp2(s + nm);
    };
    auto put_p = [&](int32_t row, int32_t col, float x, float y) {
      *reinterpret_cast<half2*>(&sm.a.t.u.p[row][col ^ (swz_row128(row) << 3)]) =
          __floats2half2_rn(x, y);
    };
    auto do_exp = [&](const MmaTile8x32& t0, const MmaTile8x32& t1,
                      MmaTile8x32& oa, MmaTile8x32& ob, int32_t re) {
      const int32_t ro = re + 2;
      const float ae = sm.alpha[re], ao = sm.alpha[ro];
      if (ae != 1.0f || ao != 1.0f) {
        oa.scale_rows(ae, ao);
        ob.scale_rows(ae, ao);
      }
      const float ne = -sm.m_cur[re], no = -sm.m_cur[ro];
      const float e0 = ex(t0.v0, ne), e1 = ex(t0.v1, ne);
      const float e4 = ex(t0.v4, ne), e5 = ex(t0.v5, ne);
      const float f0 = ex(t1.v0, ne), f1 = ex(t1.v1, ne);
      const float f4 = ex(t1.v4, ne), f5 = ex(t1.v5, ne);
      const float g0 = ex(t0.v2, no), g1 = ex(t0.v3, no);
      const float g4 = ex(t0.v6, no), g5 = ex(t0.v7, no);
      const float h0 = ex(t1.v2, no), h1 = ex(t1.v3, no);
      const float h4 = ex(t1.v6, no), h5 = ex(t1.v7, no);
      float se = ((e0 + e1) + (e4 + e5)) + ((f0 + f1) + (f4 + f5));
      float so = ((g0 + g1) + (g4 + g5)) + ((h0 + h1) + (h4 + h5));
#pragma unroll
      for (int32_t s = 2; s <= 8; s <<= 1) {
        se += __shfl_xor_sync(0xFFFFFFFFu, se, s);
        so += __shfl_xor_sync(0xFFFFFFFFu, so, s);
      }
      if (is_rep) {
        sm.red[re][nw] = se;
        sm.red[ro][nw] = so;
      }
      put_p(re, c_n0 + 0, e0 * vs0, e1 * vs1);
      put_p(re, c_n0 + 4, e4 * vs4, e5 * vs5);
      put_p(re, c_n0 + 32, f0 * ws0, f1 * ws1);
      put_p(re, c_n0 + 36, f4 * ws4, f5 * ws5);
      put_p(ro, c_n0 + 0, g0 * vs0, g1 * vs1);
      put_p(ro, c_n0 + 4, g4 * vs4, g5 * vs5);
      put_p(ro, c_n0 + 32, h0 * ws0, h1 * ws1);
      put_p(ro, c_n0 + 36, h4 * ws4, h5 * ws5);
    };
    do_exp(s00, s01, o00, o01, r_e0 + 0);
    do_exp(s10, s11, o10, o11, r_e0 + 8);
    do_exp(s20, s21, o20, o21, r_e0 + 16);
    do_exp(s30, s31, o30, o31, r_e0 + 24);
    __syncthreads();
    if (tid < 128) {
      sm.l_cur[tid] =
          fmaf(sm.l_cur[tid], sm.alpha[tid], sm.red[tid][0] + sm.red[tid][1]);
    }

    // ---- 3. O += P V ----
    uint4 p0 = ld_p(0, 0), p1 = ld_p(8, 0), p2 = ld_p(16, 0), p3 = ld_p(24, 0);
    uint2 l0 = ld_v(0, v_k, p4_0), l1 = ld_v(0, v_k, p4_1);
    int32_t nsh0 = sm.kv_sh[32 + v_row];
    int32_t nsh1 = sm.kv_sh[48 + v_row];
#pragma unroll 1
    for (int32_t kb = 0; kb < 4; ++kb) {
      const int32_t cur = kb & 1;
      if (kb < 3) {
        rv0 = ld_kv(v_base + (static_cast<int64_t>(nsh0) << 7));
        rv1 = ld_kv(v_base + (static_cast<int64_t>(nsh1) << 7));
        if (kb < 2) {
          nsh0 = sm.kv_sh[((kb + 2) << 5) + v_row];
          nsh1 = sm.kv_sh[((kb + 2) << 5) + v_row + 16];
        } else if (kv_t + 1 < t_end) {
          // Every warp read its last kv_sh before the barrier that ended kb == 1.
          resolve_kv_tile(kv_t + 1);
        }
      }
#pragma unroll
      for (int32_t sc = 0; sc < 4; ++sc) {
        const uint2 h0 = ld_v(cur, (sc << 3) + 4 + v_k, p4_0);
        const uint2 h1 = ld_v(cur, (sc << 3) + 4 + v_k, p4_1);
        uint4 n0 = p0, n1 = p1, n2 = p2, n3 = p3;
        uint2 nl0 = l0, nl1 = l1;
        if (sc < 3 || kb < 3) {
          const int32_t col = (kb << 2) + sc + 1;
          n0 = ld_p(0, col);
          n1 = ld_p(8, col);
          n2 = ld_p(16, col);
          n3 = ld_p(24, col);
        }
        if (sc < 3) {
          nl0 = ld_v(cur, (sc << 3) + 8 + v_k, p4_0);
          nl1 = ld_v(cur, (sc << 3) + 8 + v_k, p4_1);
        }
        o00.mma_rr(p0.x, p0.y, l0.x, l0.y);
        o01.mma_rr(p0.x, p0.y, l1.x, l1.y);
        o10.mma_rr(p1.x, p1.y, l0.x, l0.y);
        o11.mma_rr(p1.x, p1.y, l1.x, l1.y);
        o20.mma_rr(p2.x, p2.y, l0.x, l0.y);
        o21.mma_rr(p2.x, p2.y, l1.x, l1.y);
        o30.mma_rr(p3.x, p3.y, l0.x, l0.y);
        o31.mma_rr(p3.x, p3.y, l1.x, l1.y);
        o00.mma_rr(p0.z, p0.w, h0.x, h0.y);
        o01.mma_rr(p0.z, p0.w, h1.x, h1.y);
        o10.mma_rr(p1.z, p1.w, h0.x, h0.y);
        o11.mma_rr(p1.z, p1.w, h1.x, h1.y);
        o20.mma_rr(p2.z, p2.w, h0.x, h0.y);
        o21.mma_rr(p2.z, p2.w, h1.x, h1.y);
        o30.mma_rr(p3.z, p3.w, h0.x, h0.y);
        o31.mma_rr(p3.z, p3.w, h1.x, h1.y);
        p0 = n0; p1 = n1; p2 = n2; p3 = n3;
        l0 = nl0; l1 = nl1;
      }
      if (kb < 3) {
        __half* dst = &sm.v[cur ^ 1][0][0] + v_wr;
        *reinterpret_cast<uint4*>(dst) = to_v(rv0);
        *reinterpret_cast<uint4*>(dst + 2048) = to_v(rv1);
        __syncthreads();
        l0 = ld_v(cur ^ 1, v_k, p4_0);
        l1 = ld_v(cur ^ 1, v_k, p4_1);
      }
    }
    __syncthreads();
  }

  // ---- Epilogue: O through SMEM (Q and P are dead) ----
  auto st_o = [&](int32_t re, int32_t cb, const MmaTile8x32& t) {
    *reinterpret_cast<float2*>(&sm.a.o[re][cb + 0]) = make_float2(t.v0, t.v1);
    *reinterpret_cast<float2*>(&sm.a.o[re][cb + 4]) = make_float2(t.v4, t.v5);
    *reinterpret_cast<float2*>(&sm.a.o[re + 2][cb + 0]) = make_float2(t.v2, t.v3);
    *reinterpret_cast<float2*>(&sm.a.o[re + 2][cb + 4]) = make_float2(t.v6, t.v7);
  };
  st_o(r_e0 + 0, c_n0, o00);
  st_o(r_e0 + 0, c_n0 + 32, o01);
  st_o(r_e0 + 8, c_n0, o10);
  st_o(r_e0 + 8, c_n0 + 32, o11);
  st_o(r_e0 + 16, c_n0, o20);
  st_o(r_e0 + 16, c_n0 + 32, o21);
  st_o(r_e0 + 24, c_n0, o30);
  st_o(r_e0 + 24, c_n0 + 32, o31);
  __syncthreads();

  const int64_t part = static_cast<int64_t>(blockIdx.y) * m_rows + m_base;
  if (split_k > 1 && tid < 128 && m_base + tid < m_rows) {
    m_partial[part + tid] = sm.m_cur[tid];
    l_partial[part + tid] = sm.l_cur[tid];
  }
#pragma unroll 1
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t g = tid + (i << 8);
    const int32_t r = g >> 4;
    const int32_t c8 = (g & 15) << 3;
    const int32_t row = m_base + r;
    if (row >= m_rows) break;
    const float4 lo = *reinterpret_cast<const float4*>(&sm.a.o[r][c8]);
    const float4 hi = *reinterpret_cast<const float4*>(&sm.a.o[r][c8 + 4]);
    if (split_k > 1) {
      float* dst = o_partial + (part + r) * kD + c8;
      __stcs(reinterpret_cast<float4*>(dst), lo);
      __stcs(reinterpret_cast<float4*>(dst + 4), hi);
    } else {
      const float l = sm.l_cur[r];
      const int32_t tok = row / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
      store_float8_as_half(
          output + (static_cast<int64_t>(tok) * num_q_heads + qh) * kD + c8, lo, hi,
          (l > 0.0f) ? 1.0f / l : 0.0f);
    }
  }
}

__global__ __launch_bounds__(256, 4) void fa2_prefill_d128_combine_kernel(
    const float* __restrict__ o_partial, const float* __restrict__ m_partial,
    const float* __restrict__ l_partial, __half* __restrict__ output,
    int32_t m_rows, int32_t split_k, int32_t gqa_ratio, int32_t kv_head,
    int32_t num_q_heads) {
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 16 +
                      (static_cast<int32_t>(threadIdx.x) >> 4);
  const int32_t c8 = (static_cast<int32_t>(threadIdx.x) & 15) << 3;
  if (row >= m_rows) return;

  float m_max = -FLT_MAX;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t at = static_cast<int64_t>(s) * m_rows + row;
    if (__ldg(l_partial + at) > 0.0f) m_max = fmaxf(m_max, __ldg(m_partial + at));
  }
  float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 hi = lo;
  float l_sum = 0.0f;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t at = static_cast<int64_t>(s) * m_rows + row;
    const float l = __ldg(l_partial + at);
    if (l <= 0.0f) continue;
    const float m = __ldg(m_partial + at);
    const float w = (m == m_max) ? 1.0f : fast_exp2(m - m_max);
    l_sum = fmaf(l, w, l_sum);
    const float4 x = __ldcs(reinterpret_cast<const float4*>(o_partial + at * kD + c8));
    const float4 y = __ldcs(reinterpret_cast<const float4*>(o_partial + at * kD + c8 + 4));
    lo.x = fmaf(x.x, w, lo.x); lo.y = fmaf(x.y, w, lo.y);
    lo.z = fmaf(x.z, w, lo.z); lo.w = fmaf(x.w, w, lo.w);
    hi.x = fmaf(y.x, w, hi.x); hi.y = fmaf(y.y, w, hi.y);
    hi.z = fmaf(y.z, w, hi.z); hi.w = fmaf(y.w, w, hi.w);
  }
  const int32_t tok = row / gqa_ratio;
  const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
  store_float8_as_half(output + (static_cast<int64_t>(tok) * num_q_heads + qh) * kD + c8,
                       lo, hi, (l_sum > 0.0f) ? 1.0f / l_sum : 0.0f);
}

template <OnecatKvCodec kCodec>
OnecatStatus ensure_smem_attr(int dev) {
  static std::atomic<uint32_t> configured{0u};
  const uint32_t bit = 1u << (dev & 31);
  if ((configured.load(std::memory_order_acquire) & bit) != 0u) return ONECAT_OK;
  OnecatStatus st = onecat::detail::check_cuda(
      cudaFuncSetAttribute(fa2_prefill_d128_kernel<kCodec>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(sizeof(Fa2D128Smem))),
      "prefill_d128 MaxDynamicSharedMemorySize");
  if (st != ONECAT_OK) return st;
  st = onecat::detail::check_cuda(
      cudaFuncSetAttribute(fa2_prefill_d128_kernel<kCodec>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100),
      "prefill_d128 PreferredSharedMemoryCarveout");
  if (st == ONECAT_OK) configured.fetch_or(bit, std::memory_order_release);
  return st;
}

template <OnecatKvCodec kCodec>
OnecatStatus try_launch(const OnecatPagedAttnDesc* desc, int cur_dev,
                        cudaStream_t cu_stream, bool& handled) {
  const int32_t bsh = compute_pow2_shift(desc->block_size);
  const int32_t gqa = desc->num_q_heads / desc->num_kv_heads;
  const int32_t m_rows = desc->max_q_len * gqa;
  if (desc->num_seqs != 1 || (desc->sliding_window > 0 && !desc->is_causal) || bsh < 0 ||
      desc->num_tokens != desc->max_q_len || desc->max_q_len <= 8 ||
      desc->max_kv_len < desc->max_q_len) {
    return ONECAT_OK;
  }

  const int32_t m_tiles = (m_rows + 127) >> 7;
  const int32_t kv_tiles = (desc->max_kv_len + 127) >> 7;
  const size_t row_bytes = (static_cast<size_t>(kD) + 2u) * sizeof(float);
  const size_t split_bytes = static_cast<size_t>(m_rows) * row_bytes;
  int32_t max_sk = std::min(kv_tiles, 40);
  if (desc->workspace == nullptr || desc->sliding_window > 0) {
    max_sk = 1;
  } else {
    max_sk = std::min<int32_t>(
        max_sk, static_cast<int32_t>(std::min<size_t>(desc->workspace_bytes / split_bytes, 40u)));
    max_sk = std::max(max_sk, 1);
  }
  // Cost in KV tiles: waves of CTAs, each with a fixed start and end, plus the merge.
  const double q_tiles = static_cast<double>(desc->max_q_len) / 128.0;
  const double tiles = desc->is_causal ? std::max(1.0, kv_tiles - 0.5 * q_tiles) : kv_tiles;
  const double merge = 0.05 + m_rows / 32768.0;
  int32_t split_k = 1;
  double best = 1e300;
  for (int32_t sk = 1; sk <= max_sk; ++sk) {
    const double waves = static_cast<double>((m_tiles * sk + 79) / 80);
    const double cost = waves * (tiles / sk + 2.5) + (sk > 1 ? merge * sk : 0.0);
    if (cost < best) {
      best = cost;
      split_k = sk;
    }
  }

  OnecatStatus st = ensure_smem_attr<kCodec>(cur_dev);
  if (st != ONECAT_OK) return st;
  float* o_partial = static_cast<float*>(desc->workspace);
  const size_t rows = static_cast<size_t>(split_k) * m_rows;
  float* m_partial = (split_k > 1) ? o_partial + rows * kD : nullptr;
  float* l_partial = (split_k > 1) ? m_partial + rows : nullptr;
  const dim3 grid(static_cast<unsigned int>(m_tiles), static_cast<unsigned int>(split_k));
  constexpr float kLog2E = 1.44269504088896340736f;
  for (int32_t kvh = 0; kvh < desc->num_kv_heads; ++kvh) {
    fa2_prefill_d128_kernel<kCodec><<<grid, 256, sizeof(Fa2D128Smem), cu_stream>>>(
        static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
        static_cast<const float*>(desc->k_scales),
        static_cast<const float*>(desc->v_scales), desc->block_table,
        desc->seq_lens, desc->query_start_loc, o_partial, m_partial, l_partial,
        static_cast<__half*>(desc->output), m_rows, gqa, kvh, desc->num_q_heads,
        desc->num_kv_heads, desc->max_blocks_per_seq, bsh, desc->sliding_window, split_k,
        desc->softmax_scale * kLog2E, desc->is_causal);
    if (split_k > 1) {
      fa2_prefill_d128_combine_kernel<<<(m_rows + 15) / 16, 256, 0, cu_stream>>>(
          o_partial, m_partial, l_partial, static_cast<__half*>(desc->output),
          m_rows, split_k, gqa, kvh, desc->num_q_heads);
    }
  }
  handled = true;
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_paged_attention(prefill_d128)");
}

}  // namespace

namespace onecat::paged_attn_detail {

OnecatStatus try_launch_paged_prefill_d128(const OnecatPagedAttnDesc* desc, int cur_dev,
                                           cudaStream_t cu_stream, bool& handled) {
  handled = false;
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return try_launch<ONECAT_KV_FP16>(desc, cur_dev, cu_stream, handled);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return try_launch<ONECAT_KV_INT8_PER_TOKEN_HEAD>(desc, cur_dev, cu_stream, handled);
    case ONECAT_KV_FP8_E4M3:
      return try_launch<ONECAT_KV_FP8_E4M3>(desc, cur_dev, cu_stream, handled);
    default:
      return ONECAT_OK;
  }
}

}  // namespace onecat::paged_attn_detail

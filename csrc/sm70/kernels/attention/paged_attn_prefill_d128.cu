// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: SM70 fused prefill attention for head_dim = 128
// (128 query rows x 96 keys, 8 warps, 1 CTA/SM, direct paged KV, split KV).
//
// All query heads that share a KV head are rows of one tile, so K and V are read once for
// the group. A warp owns 16 rows over every key, as in paged_attn_prefill_d128_v5.cuh: each K and
// V fragment feeds two MMAs, and P needs no barrier across the CTA. Queries that do not fill whole
// waves of SMs are split along the KV axis, all of them or only their last rows, with a causal
// sliding window as well: 55 tokens are 4 tiles, and 4 SMs took 190 us to read 2,048 keys. Unsplit
// tiles write the FP16 output themselves and need no workspace.

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <type_traits>

#include "paged_attn_common.cuh"
#include "prefill_d128_plan.hpp"
#include "comm/nvlink_comm_common.cuh"

namespace {

constexpr int32_t kD = 128;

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

constexpr int32_t kRows = 128;  // query rows of a CTA; each of its 8 warps owns two groups of 8
constexpr int32_t kKeys = 96;   // KV rows held in SMEM at a time
constexpr size_t kSmemBytes = (kRows * (kD + 8) + 2 * kKeys * kD + kRows * 40) * sizeof(__half) +
                              2 * kKeys + 16 + 2 * kKeys * sizeof(float);
static_assert(kSmemBytes <= 98304u, "SM70 allows 96 KiB of SMEM");

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 1) void fa2_prefill_d128_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, float* __restrict__ o_partial,
    float* __restrict__ m_partial, float* __restrict__ l_partial,
    __half* __restrict__ output, int32_t m_rows, int32_t gqa_ratio,
    int32_t kv_head, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t max_blocks_per_seq, int32_t bsh, int32_t window, int32_t split_k,
    int32_t row0, int32_t part_rows, float scale_log2,
    bool is_causal) {
  constexpr bool kFp16 = (kCodec == ONECAT_KV_FP16);
  constexpr bool kK8v4 = (kCodec == ONECAT_KV_K8V4);
  constexpr bool kPreScaled = (kFp16 || kK8v4);
  constexpr float kScMul = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 64.0f : 256.0f;
  using KStorageT = typename std::conditional<
      kFp16, __half,
      typename std::conditional<kK8v4, int8_t, uint8_t>::type>::type;
  using VStorageT = typename std::conditional<kFp16, __half, uint8_t>::type;
  using KLoadT = typename std::conditional<kFp16, uint4, uint2>::type;
  using VLoadT = typename std::conditional<
      kFp16, uint4,
      typename std::conditional<kK8v4, uint32_t, uint2>::type>::type;
  constexpr int32_t kNB = kKeys / 32, kPS = 40, kQS = kD + 8, kGroupRows = 64, kLdRows = 6;

  extern __shared__ __align__(16) unsigned char raw_smem[];
  __half* s_q = reinterpret_cast<__half*>(raw_smem);
  __half* s_k = s_q + kRows * kQS;
  __half* s_v = s_k + kKeys * kD;
  __half* s_p = s_v + kKeys * kD;
  uint8_t* s_valid = reinterpret_cast<uint8_t*>(s_p + kRows * kPS);
  int32_t* s_any_inv = reinterpret_cast<int32_t*>(s_valid + 2 * kKeys);
  float* s_ksc = reinterpret_cast<float*>(s_any_inv + 4);
  float* s_vsc = s_ksc + kKeys;

  // The last tile reads the most KV: start it first.
  const int32_t m_base = row0 +
      ((static_cast<int32_t>(gridDim.x) - 1 - static_cast<int32_t>(blockIdx.x)) << 7);
  if (m_base >= m_rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t kv_len = __ldg(seq_lens);
  const int32_t q_len = __ldg(query_start_loc + 1) - __ldg(query_start_loc);
  const int32_t prefix_len = max(0, kv_len - q_len);
  auto row_hi_of = [&](int32_t row) -> int32_t {
    if (row >= m_rows) return 0;
    return is_causal ? min(kv_len, prefix_len + row / gqa_ratio + 1) : kv_len;
  };
  auto row_lo_of = [&](int32_t row) -> int32_t {
    return window > 0 ? max(0, prefix_len + row / gqa_ratio - window + 1) : 0;
  };
  const int32_t last_row = min(m_base + kRows - 1, m_rows - 1);
  // The same split borders for every query tile, so a wave reads the same KV
  // from L2. They begin with the window of this launch's first row, and a tile
  // leaves out what is before its own.
  const int32_t kv_from = (row_lo_of(row0) / kKeys) * kKeys;
  const int32_t kv_tiles = (kv_len - kv_from + kKeys - 1) / kKeys;
  const int32_t per_split = ((kv_tiles + split_k - 1) / split_k) * kKeys;
  const int32_t border = kv_from + static_cast<int32_t>(blockIdx.y) * per_split;
  const int32_t kv_lo = max(border, (row_lo_of(m_base) / kKeys) * kKeys);
  const int32_t kv_hi = min(row_hi_of(last_row), border + per_split);
  const int64_t part = static_cast<int64_t>(blockIdx.y) * part_rows + m_base - row0;
  if (kv_lo >= kv_hi) {
    if (split_k > 1 && tid < kRows && m_base + tid < m_rows) {
      m_partial[part + tid] = -FLT_MAX;
      l_partial[part + tid] = 0.0f;
    }
    return;
  }

#pragma unroll 1
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t g = tid + (i << 8);
    const int32_t r = g >> 4;
    const int32_t c8 = g & 15;
    const int32_t row = m_base + r;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (row < m_rows) {
      const int32_t tok = row / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
      raw = load_half8(q + (static_cast<int64_t>(tok) * num_q_heads + qh) * kD + c8 * 8);
    }
    *reinterpret_cast<uint4*>(&s_q[r * kQS + c8 * 8]) = raw;
  }

  // ---- per-lane MMA coordinates ----
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row0 = warp * 8 + in_quad;
  const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t r_e0 = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t km = swizzle_c4(k_row, 0);
  int32_t koff[16];
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) koff[i] = (i ^ km) * 4;

  int32_t row_lo[4], row_hi[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t row = m_base + r_e0 + (i >> 1) * kGroupRows + (i & 1) * 2;
    // Rows past the query are never written out: they must not cost the tile its mask-free path.
    row_lo[i] = row < m_rows ? row_lo_of(row) : 0;
    row_hi[i] = row < m_rows ? row_hi_of(row) : 0x7fffffff;
  }
  int32_t w_lo = max(max(row_lo[0], row_lo[1]), max(row_lo[2], row_lo[3]));
  int32_t w_hi = min(min(row_hi[0], row_hi[1]), min(row_hi[2], row_hi[3]));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    w_lo = max(w_lo, __shfl_xor_sync(0xFFFFFFFFu, w_lo, off));
    w_hi = min(w_hi, __shfl_xor_sync(0xFFFFFFFFu, w_hi, off));
  }
  // Per-token scaled codecs carry softmax scale in K scale; FP16/K8V4 are pre-scaled in SMEM.
  const float sl = kPreScaled ? scale_log2 : 1.0f;

  FlashOAccum<128> o_acc0, o_acc1;
  o_acc0.zero();
  o_acc1.zero();
  float m_run[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const int32_t lc8 = tid & 15;
  const int32_t lrow0 = tid >> 4;
  // swizzle_c4(lrow0 + 16 * j, 0) flips only bit 2 when j is odd; bit 0 stays.
  const int32_t m0 = swizzle_c4(lrow0, 0);
  const int32_t st_col0 = (lc8 ^ (m0 >> 1)) * 8;
  const int32_t st_col1 = (lc8 ^ ((m0 >> 1) ^ 2)) * 8;
  const bool st_swap0 = (m0 & 1) != 0;
  const int32_t bmask = (1 << bsh) - 1;

  KLoadT k_reg[kLdRows];
  VLoadT v_reg[kLdRows];
  __half ks_k8v4[kK8v4 ? kLdRows : 1];
  uint8_t vs_k8v4[kK8v4 ? kLdRows : 1];
  float ks_reg = 0.0f, vs_reg = 0.0f;
  auto slot_of = [&](int32_t kv_pos) -> int32_t {
    const int32_t lb = kv_pos >> bsh;
    const int32_t pb = lb < max_blocks_per_seq ? __ldg(block_table + lb) : -1;
    return pb < 0 ? -1 : ((pb << bsh) + (kv_pos & bmask)) * num_kv_heads + kv_head;
  };
  auto ld_k = [&](int32_t slot) -> KLoadT {
    return __ldcg(reinterpret_cast<const KLoadT*>(
        static_cast<const KStorageT*>(k_cache) +
        static_cast<int64_t>(slot) * kD + lc8 * 8));
  };
  auto ld_v = [&](int32_t slot) -> VLoadT {
    if constexpr (kK8v4) {
      return __ldcg(reinterpret_cast<const uint32_t*>(
          static_cast<const uint8_t*>(v_cache) +
          static_cast<int64_t>(slot) * (kD >> 1) + lc8 * 4));
    } else {
      return __ldcg(reinterpret_cast<const VLoadT*>(
          static_cast<const VStorageT*>(v_cache) +
          static_cast<int64_t>(slot) * kD + lc8 * 8));
    }
  };
  auto prefetch = [&](int32_t kv_tile, int32_t buf) {
    if constexpr (!kPreScaled) {
      if (tid < kKeys) {
        const int32_t sh = kv_tile + tid < kv_hi ? slot_of(kv_tile + tid) : -1;
        ks_reg = sh >= 0
                     ? __ldcg(static_cast<const float*>(k_scales) + sh) * kScMul * scale_log2
                     : 0.0f;
        vs_reg = sh >= 0
                     ? __ldcg(static_cast<const float*>(v_scales) + sh) * kScMul
                     : 0.0f;
      }
    }
    if (bsh >= 4 && kv_tile + kKeys <= kv_hi) {
      int32_t slot[kLdRows];
      int32_t low = 0x7fffffff;
#pragma unroll
      for (int32_t j = 0; j < kLdRows; ++j) {
        slot[j] = slot_of(kv_tile + 16 * j);
        low = min(low, slot[j]);
      }
      if (low >= 0) {
#pragma unroll
        for (int32_t j = 0; j < kLdRows; ++j) {
          const int32_t s_row = slot[j] + lrow0 * num_kv_heads;
          k_reg[j] = ld_k(s_row);
          v_reg[j] = ld_v(s_row);
          if constexpr (kK8v4) {
            ks_k8v4[j] = __ldg(static_cast<const __half*>(k_scales) +
                               static_cast<int64_t>(s_row) * (kD >> 6) + (lc8 >> 3));
            vs_k8v4[j] = __ldg(static_cast<const uint8_t*>(v_scales) +
                               static_cast<int64_t>(s_row) * (kD >> 4) + (lc8 >> 1));
          }
        }
        return;
      }
    }
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t r = lrow0 + 16 * j;
      const int32_t slot = kv_tile + r < kv_hi ? slot_of(kv_tile + r) : -1;
      if (slot >= 0) {
        k_reg[j] = ld_k(slot);
        v_reg[j] = ld_v(slot);
        if constexpr (kK8v4) {
          ks_k8v4[j] = __ldg(static_cast<const __half*>(k_scales) +
                             static_cast<int64_t>(slot) * (kD >> 6) + (lc8 >> 3));
          vs_k8v4[j] = __ldg(static_cast<const uint8_t*>(v_scales) +
                             static_cast<int64_t>(slot) * (kD >> 4) + (lc8 >> 1));
        }
      } else {
        k_reg[j] = KLoadT{};
        v_reg[j] = VLoadT{};
        if constexpr (kK8v4) {
          ks_k8v4[j] = __ushort_as_half(0u);
          vs_k8v4[j] = 0u;
        }
      }
      if (lc8 == 0) {
        s_valid[buf * kKeys + r] = slot >= 0 ? 1u : 0u;
        if (slot < 0) s_any_inv[buf] = 1;
      }
    }
  };
  auto decode_k = [](KLoadT raw, __half ks) -> uint4 {
    if constexpr (kFp16) {
      return raw;
    } else if constexpr (kK8v4) {
      uint4 out;
      const __half2 sc2 = __half2half2(ks);
      onecat::k8v4::k8v4_decode_i8x4_h2(raw.x, sc2, out.x, out.y);
      onecat::k8v4::k8v4_decode_i8x4_h2(raw.y, sc2, out.z, out.w);
      return out;
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return unpack_int8x8_div64(raw);
    } else {
      return make_uint4(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                        e4m3x2_to_half2_div256(raw.x, 0x4342u),
                        e4m3x2_to_half2_div256(raw.y, 0x4140u),
                        e4m3x2_to_half2_div256(raw.y, 0x4342u));
    }
  };
  auto decode_v = [](VLoadT raw, uint8_t vs) -> uint4 {
    if constexpr (kFp16) {
      return raw;
    } else if constexpr (kK8v4) {
      uint2 lo, hi;
      const __half2 sc2 =
          __half2half2(onecat::k8v4::k8v4_fp8_e4m3fn_to_half(vs));
      onecat::k8v4::k8v4_decode_e2m1x8_h2(raw, sc2, lo, hi);
      return make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return unpack_int8x8_div64(raw);
    } else {
      return make_uint4(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                        e4m3x2_to_half2_div256(raw.x, 0x4342u),
                        e4m3x2_to_half2_div256(raw.y, 0x4140u),
                        e4m3x2_to_half2_div256(raw.y, 0x4342u));
    }
  };

  if (tid == 0) s_any_inv[0] = 0;
  __syncthreads();
  prefetch(kv_lo, 0);
  int32_t cur_buf = 0;

  const int32_t v_k_sub = lane & 3;
  const int32_t pv_e = (((lane >> 2) & 3) * 2 + ((lane & 16) >> 4)) ^ (v_k_sub & 1);
  const int32_t pv_f = v_k_sub >> 1;
  const __half* q_ptr0 = s_q + q_row0 * kQS;
  const __half* q_ptr1 = s_q + (q_row0 + kGroupRows) * kQS;
  const __half* k_ptr = s_k + k_row * kD;
  const __half* v_ptr = s_v + v_k_sub * kD;
  const __half* p_ptr0 = s_p + q_row0 * kPS;
  const __half* p_ptr1 = s_p + (q_row0 + kGroupRows) * kPS;
  __half* p_row_w0 = s_p + r_e0 * kPS;

  for (int32_t kv_tile = kv_lo; kv_tile < kv_hi; kv_tile += kKeys) {
    __syncthreads();
#pragma unroll
    for (int32_t j = 0; j < kLdRows; ++j) {
      const int32_t so = (lrow0 + 16 * j) * kD + ((j & 1) ? st_col1 : st_col0);
      uint4 kv = decode_k(k_reg[j], ks_k8v4[kK8v4 ? j : 0]);
      uint4 vv = decode_v(v_reg[j], vs_k8v4[kK8v4 ? j : 0]);
      if (st_swap0) {
        kv = make_uint4(kv.z, kv.w, kv.x, kv.y);
        vv = make_uint4(vv.z, vv.w, vv.x, vv.y);
      }
      *reinterpret_cast<uint4*>(s_k + so) = kv;
      *reinterpret_cast<uint4*>(s_v + so) = vv;
    }
    if constexpr (!kPreScaled) {
      if (tid < kKeys) {
        s_ksc[tid] = ks_reg;
        s_vsc[tid] = vs_reg;
      }
    }
    if (tid == 0) s_any_inv[cur_buf ^ 1] = 0;
    __syncthreads();
    const bool tile_all_valid = (s_any_inv[cur_buf] == 0);
    if (kv_tile + kKeys < kv_hi) prefetch(kv_tile + kKeys, cur_buf ^ 1);

    // ---- S = Q K^T ----
    MmaTile8x32 s[2][kNB];
#pragma unroll
    for (int32_t b = 0; b < kNB; ++b) {
      s[0][b].zero();
      s[1][b].zero();
    }
#pragma unroll
    for (int32_t p = 0; p < kD / 4; ++p) {
      const uint2 qa0 = *reinterpret_cast<const uint2*>(q_ptr0 + p * 4);
      const uint2 qa1 = *reinterpret_cast<const uint2*>(q_ptr1 + p * 4);
      const int32_t ko = koff[p & 15] + (p & 16) * 4;
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
        const uint2 kb = *reinterpret_cast<const uint2*>(k_ptr + b * 32 * kD + ko);
        s[0][b].mma_rc(qa0.x, qa0.y, kb.x, kb.y);
        s[1][b].mma_rc(qa1.x, qa1.y, kb.x, kb.y);
      }
    }
    if constexpr (!kPreScaled) {
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
        const float2 a = *reinterpret_cast<const float2*>(s_ksc + b * 32 + c0);
        const float2 c = *reinterpret_cast<const float2*>(s_ksc + b * 32 + c0 + 4);
#pragma unroll
        for (int32_t g = 0; g < 2; ++g) {
          s[g][b].v0 *= a.x; s[g][b].v2 *= a.x;
          s[g][b].v1 *= a.y; s[g][b].v3 *= a.y;
          s[g][b].v4 *= c.x; s[g][b].v6 *= c.x;
          s[g][b].v5 *= c.y; s[g][b].v7 *= c.y;
        }
      }
    }

    // ---- online softmax, then P streamed through 32 columns that only this warp reads ----
    const bool visible = tile_all_valid && (kv_tile >= w_lo) && (kv_tile + kKeys <= w_hi);
    auto step = [&](auto all_visible) {
      constexpr bool kAll = decltype(all_visible)::value;
      auto ok = [&](int32_t ri, int32_t col) {
        const int32_t kv = kv_tile + col;
        return (tile_all_valid || s_valid[cur_buf * kKeys + col] != 0u) && kv >= row_lo[ri] &&
               kv < row_hi[ri];
      };
      auto local_max = [&](int32_t ri) {
        float t = -FLT_MAX;
#pragma unroll
        for (int32_t b = 0; b < kNB; ++b) {
          const MmaTile8x32& x = s[ri >> 1][b];
          const float v[4] = {(ri & 1) ? x.v2 : x.v0, (ri & 1) ? x.v3 : x.v1,
                              (ri & 1) ? x.v6 : x.v4, (ri & 1) ? x.v7 : x.v5};
          if constexpr (kAll) {
            t = fmaxf(t, fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])));
          } else {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
              if (ok(ri, b * 32 + c0 + ((j < 2) ? j : j + 2))) t = fmaxf(t, v[j]);
            }
          }
        }
        return t;
      };
      float m_now[4];
      constexpr bool kVote = kAll && kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD;
      bool update = true;
      if constexpr (kVote) {
        // INT8 scores already include sl. One uniform decision guards all row shuffles.
        bool increased = false;
#pragma unroll
        for (int32_t ri = 0; ri < 4; ++ri) {
          m_now[ri] = local_max(ri);
          increased |= m_now[ri] > m_run[ri];
        }
        update = __any_sync(0xFFFFFFFFu, increased);
      }
      float alpha[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      if (update) {
#pragma unroll
        for (int32_t ri = 0; ri < 4; ++ri) {
          const float t = row_reduce_max_8(kVote ? m_now[ri] : local_max(ri));
          const bool has = kAll || t > -1e30f;
          m_now[ri] = has ? fmaxf(m_run[ri], t * sl) : m_run[ri];
          alpha[ri] = has ? fast_exp2(m_run[ri] - m_now[ri]) : 1.0f;
          m_run[ri] = m_now[ri];
        }
        const bool moved = (alpha[0] != 1.0f) || (alpha[1] != 1.0f) || (alpha[2] != 1.0f) ||
                           (alpha[3] != 1.0f);
        if (__any_sync(0xFFFFFFFFu, moved)) {
          o_acc0.scale_rows(alpha[0], alpha[1]);
          o_acc1.scale_rows(alpha[2], alpha[3]);
        }
      } else {
#pragma unroll
        for (int32_t ri = 0; ri < 4; ++ri) m_now[ri] = m_run[ri];
      }
#pragma unroll
      for (int32_t ri = 0; ri < 4; ++ri) l_run[ri] *= alpha[ri];
#pragma unroll
      for (int32_t b = 0; b < kNB; ++b) {
        float2 va = make_float2(1.0f, 1.0f), vc = va;
        if constexpr (!kPreScaled) {
          va = *reinterpret_cast<const float2*>(s_vsc + b * 32 + c0);
          vc = *reinterpret_cast<const float2*>(s_vsc + b * 32 + c0 + 4);
        }
#pragma unroll
        for (int32_t ri = 0; ri < 4; ++ri) {
          __half* p_row = p_row_w0 + (ri >> 1) * kGroupRows * kPS + (ri & 1) * 2 * kPS;
          const MmaTile8x32& x = s[ri >> 1][b];
          const float v[4] = {(ri & 1) ? x.v2 : x.v0, (ri & 1) ? x.v3 : x.v1,
                              (ri & 1) ? x.v6 : x.v4, (ri & 1) ? x.v7 : x.v5};
          float p[4];
#pragma unroll
          for (int32_t j = 0; j < 4; ++j) {
            const bool on = kAll || ok(ri, b * 32 + c0 + ((j < 2) ? j : j + 2));
            p[j] = on ? fast_exp2(fmaf(v[j], sl, -m_now[ri])) : 0.0f;
          }
          l_run[ri] += (p[0] + p[1]) + (p[2] + p[3]);
          if constexpr (kPreScaled) {
            *reinterpret_cast<half2*>(p_row + c0) = __floats2half2_rn(p[0], p[1]);
            *reinterpret_cast<half2*>(p_row + c0 + 4) = __floats2half2_rn(p[2], p[3]);
          } else {
            *reinterpret_cast<half2*>(p_row + c0) = __floats2half2_rn(p[0] * va.x, p[1] * va.y);
            *reinterpret_cast<half2*>(p_row + c0 + 4) = __floats2half2_rn(p[2] * vc.x, p[3] * vc.y);
          }
        }
        __syncwarp();
#pragma unroll
        for (int32_t kt = 0; kt < 32; kt += 4) {
          const uint2 pa0 = *reinterpret_cast<const uint2*>(p_ptr0 + kt);
          const uint2 pa1 = *reinterpret_cast<const uint2*>(p_ptr1 + kt);
          const __half* vrow = v_ptr + (b * 32 + kt) * kD;
          const int32_t ce = pv_e ^ (((kt & 8) >> 2) | ((kt & 16) >> 2));
          const uint2 vb0 = *reinterpret_cast<const uint2*>(vrow + (ce | (pv_f << 3)) * 4);
          const uint2 vb1 = *reinterpret_cast<const uint2*>(vrow + (ce | ((1 ^ pv_f) << 3)) * 4);
          const uint2 vb2 = *reinterpret_cast<const uint2*>(vrow + (ce | (pv_f << 3) | 16) * 4);
          const uint2 vb3 = *reinterpret_cast<const uint2*>(vrow + (ce | ((1 ^ pv_f) << 3) | 16) * 4);
          o_acc0.t0.mma_rr(pa0.x, pa0.y, vb0.x, vb0.y);
          o_acc1.t0.mma_rr(pa1.x, pa1.y, vb0.x, vb0.y);
          o_acc0.t1.mma_rr(pa0.x, pa0.y, vb1.x, vb1.y);
          o_acc1.t1.mma_rr(pa1.x, pa1.y, vb1.x, vb1.y);
          o_acc0.t2.mma_rr(pa0.x, pa0.y, vb2.x, vb2.y);
          o_acc1.t2.mma_rr(pa1.x, pa1.y, vb2.x, vb2.y);
          o_acc0.t3.mma_rr(pa0.x, pa0.y, vb3.x, vb3.y);
          o_acc1.t3.mma_rr(pa1.x, pa1.y, vb3.x, vb3.y);
        }
        __syncwarp();
      }
    };
    if (visible) {
      step(std::true_type{});
    } else {
      step(std::false_type{});
    }
    cur_buf ^= 1;
  }

  // ---- epilogue ----
  float l_tot[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) l_tot[i] = row_reduce_sum_8(l_run[i]);
  if (split_k > 1) {
#pragma unroll
    for (int32_t g = 0; g < 2; ++g) {
      const int32_t re = r_e0 + g * kGroupRows;
      const bool on_e = m_base + re < m_rows, on_o = m_base + re + 2 < m_rows;
      float* o = o_partial + (part + re) * kD;
      (g == 0 ? o_acc0 : o_acc1).store_fp32_global(o, o + 2 * kD, on_e, on_o, c0, 1.0f, 1.0f);
      if (c0 == 0) {
        if (on_e) {
          m_partial[part + re] = m_run[g * 2];
          l_partial[part + re] = l_tot[g * 2];
        }
        if (on_o) {
          m_partial[part + re + 2] = m_run[g * 2 + 1];
          l_partial[part + re + 2] = l_tot[g * 2 + 1];
        }
      }
    }
    return;
  }
  float inv[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) inv[i] = (l_tot[i] > 0.0f) ? (1.0f / l_tot[i]) : 0.0f;
  __syncwarp();
#pragma unroll
  for (int32_t g = 0; g < 2; ++g) {
    const FlashOAccum<128>& o = g == 0 ? o_acc0 : o_acc1;
    const int32_t re = r_e0 + g * kGroupRows;
    o.t0.store_half_smem(s_q, kQS, re, re + 2, c0, inv[g * 2], inv[g * 2 + 1]);
    o.t1.store_half_smem(s_q, kQS, re, re + 2, 32 + c0, inv[g * 2], inv[g * 2 + 1]);
    o.t2.store_half_smem(s_q, kQS, re, re + 2, 64 + c0, inv[g * 2], inv[g * 2 + 1]);
    o.t3.store_half_smem(s_q, kQS, re, re + 2, 96 + c0, inv[g * 2], inv[g * 2 + 1]);
  }
  __syncwarp();
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t idx = lane + 32 * i;
    const int32_t r = idx >> 4;
    const int32_t at = warp * 8 + (r & 7) + (r >> 3) * kGroupRows;
    const int32_t c8 = idx & 15;
    const int32_t row = m_base + at;
    if (row < m_rows) {
      const int32_t tok = row / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
      __half* out = output + (static_cast<int64_t>(tok) * num_q_heads + qh) * kD + c8 * 8;
      const uint4 val = *reinterpret_cast<const uint4*>(&s_q[at * kQS + c8 * 8]);
      if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(out) = val;
      } else {
        const __half* src = reinterpret_cast<const __half*>(&val);
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) out[j] = src[j];
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void fa2_prefill_d128_combine_kernel(
    const float* __restrict__ o_partial, const float* __restrict__ m_partial,
    const float* __restrict__ l_partial, __half* __restrict__ output,
    int32_t row0, int32_t part_rows, int32_t split_k, int32_t gqa_ratio, int32_t kv_head,
    int32_t num_q_heads) {
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 16 +
                      (static_cast<int32_t>(threadIdx.x) >> 4);
  const int32_t c8 = (static_cast<int32_t>(threadIdx.x) & 15) << 3;
  if (row >= part_rows) return;

  float m_max = -FLT_MAX;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t at = static_cast<int64_t>(s) * part_rows + row;
    if (__ldg(l_partial + at) > 0.0f) m_max = fmaxf(m_max, __ldg(m_partial + at));
  }
  float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 hi = lo;
  float l_sum = 0.0f;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t at = static_cast<int64_t>(s) * part_rows + row;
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
  const int32_t at_row = row0 + row;
  const int32_t tok = at_row / gqa_ratio;
  const int32_t qh = kv_head * gqa_ratio + (at_row - tok * gqa_ratio);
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
                           static_cast<int>(kSmemBytes)),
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
  const int32_t window = std::max(desc->sliding_window, 0);
  // Tiles of the keys that the last `rows` query rows see; a window begins
  // anywhere in its first one.
  auto kv_tiles_of = [&](int32_t rows) {
    const int32_t seen =
        window > 0 ? std::min(desc->max_kv_len, window - 1 + rows / gqa)
                   : desc->max_kv_len;
    return (seen + kKeys - 1) / kKeys + (window > 0 ? 1 : 0);
  };
  const int32_t kv_tiles = kv_tiles_of(kRows);
  const size_t row_bytes = (static_cast<size_t>(kD) + 2u) * sizeof(float);
  const bool can_split = desc->workspace != nullptr;
  // Costs are in KV tiles. Query tile t of m_tiles reads about reads(t) of them, and a CTA adds a
  // fixed start and end.
  int32_t sms = 0;
  const auto status = onecat::comm::query_stream_sm_count(cur_dev, cu_stream, &sms);
  if (status != ONECAT_OK) return status;
  constexpr double kFixed = 2.5;
  const double q_tiles = static_cast<double>(desc->max_q_len) / kKeys;
  auto reads = [&](double t) {
    if (window > 0 || !desc->is_causal) return kv_tiles * 1.0;
    return std::max(1.0, kv_tiles - q_tiles * (1.0 - t / m_tiles));
  };
  // The first n query tiles unsplit, longest first: full waves even out, then a short one follows.
  auto unsplit = [&](int32_t n) {
    const int32_t rest = n % sms;
    const double even = (n - rest) * reads(0.5 * (n + rest)) / sms;
    return std::max(reads(n), even + (rest > 0 ? reads(rest) : 0.0)) + kFixed * ((n + sms - 1) / sms);
  };
  // A long query is too big to split in the workspace and leaves its last wave short, so its first
  // rows may run unsplit in full waves and only the rest is split.
  int32_t whole = 0;
  int32_t split_k = 1;
  double best = unsplit(m_tiles);
  for (int32_t head = 0; can_split && head < m_tiles; head += sms) {
    const int32_t rest = m_tiles - head;
    const int32_t rest_rows = m_rows - (head << 7);
    const int32_t rest_kv = kv_tiles_of(rest_rows);
    const size_t fit = desc->workspace_bytes / (static_cast<size_t>(rest_rows) * row_bytes);
    const int32_t max_sk =
        std::min(std::min(rest_kv, 40),
                 static_cast<int32_t>(std::min<size_t>(fit, 40u)));
    const double first = head > 0 ? unsplit(head) + 2.0 : 0.0;
    auto split_cost = [&](int32_t sk) {
      const double waves = (int64_t{rest} * sk + sms - 1) / sms;
      return first + waves * ((rest_kv + sk - 1) / sk + kFixed) +
             (0.05 + rest_rows / 32768.0) * sk;
    };
    // Prefer a single dense grid for prefix-dominated work only when CTA
    // setup and the partial reduction still fit below the unsplit cost.
    if (head == 0 && kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD && desc->is_causal &&
        window == 0 && desc->block_size == 16 && m_rows % kRows == 0 &&
        desc->max_q_len <= desc->max_kv_len / 16) {
      const int32_t dense = onecat::paged_attn_detail::dense_splits(
          m_tiles, sms, desc->max_kv_len, max_sk);
      if (dense > 1 && split_cost(dense) < best) {
        split_k = dense;
        break;
      }
    }
    for (int32_t sk = 2; sk <= max_sk; ++sk) {
      const double cost = split_cost(sk);
      if (cost < best) {
        best = cost;
        whole = head;
        split_k = sk;
      }
    }
  }

  OnecatStatus st = ensure_smem_attr<kCodec>(cur_dev);
  if (st != ONECAT_OK) return st;
  constexpr float kLog2E = 1.44269504088896340736f;
  for (int32_t kvh = 0; kvh < desc->num_kv_heads; ++kvh) {
    auto launch = [&](int32_t from, int32_t tiles, int32_t sk) {
      const int32_t row0 = from << 7;
      const int32_t rows = std::min(tiles << 7, m_rows - row0);
      float* o = static_cast<float*>(desc->workspace);
      float* m = (sk > 1) ? o + static_cast<size_t>(sk) * rows * kD : nullptr;
      float* l = (sk > 1) ? m + static_cast<size_t>(sk) * rows : nullptr;
      const dim3 grid(static_cast<unsigned int>(tiles), static_cast<unsigned int>(sk));
      fa2_prefill_d128_kernel<kCodec><<<grid, 256, kSmemBytes, cu_stream>>>(
          static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
          desc->k_scales, desc->v_scales, desc->block_table,
          desc->seq_lens, desc->query_start_loc, o, m, l,
          static_cast<__half*>(desc->output), m_rows, gqa, kvh, desc->num_q_heads,
          desc->num_kv_heads, desc->max_blocks_per_seq, bsh, desc->sliding_window, sk,
          row0, rows, desc->softmax_scale * kLog2E, desc->is_causal);
      if (sk > 1) {
        fa2_prefill_d128_combine_kernel<<<(rows + 15) / 16, 256, 0, cu_stream>>>(
            o, m, l, static_cast<__half*>(desc->output), row0, rows, sk, gqa, kvh,
            desc->num_q_heads);
      }
    };
    if (whole > 0) launch(0, whole, 1);
    launch(whole, m_tiles - whole, split_k);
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
    case ONECAT_KV_K8V4:
      return try_launch<ONECAT_KV_K8V4>(desc, cur_dev, cu_stream, handled);
    default:
      return ONECAT_OK;
  }
}

}  // namespace onecat::paged_attn_detail

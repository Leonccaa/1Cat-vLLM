// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing head_dim 256 grouped-query paged prefill: the shared-memory
// map, the swizzles, the K/V codecs, block-table resolution, per-CTA setup and the output flush.
#pragma once

#include <type_traits>

#include "kernels/attention/paged_attn_core.cuh"

namespace {

// 16 B (8-half) XOR swizzle of the [128][32] half SMEM tiles of Q and K (c8 in 0..3), the one
// of the sm_70 v37 kernel.
static __device__ __forceinline__ int32_t v37_swizzle_p8_32(int32_t row,
                                                            int32_t c8) {
  return c8 ^ (((row >> 1) & 3) ^ ((row >> 2) & 2));
}

// Bijective 3-bit XOR mask of the 16 B columns of a row of the [128][128] half P tile (c8 in
// 0..15). It repeats every 8 rows, so one mask serves all M tiles of a warp.
static __device__ __forceinline__ int32_t v37_swizzle_p128_mask(int32_t row) {
  return ((row & 1) << 2) | ((row >> 1) & 3);
}

// Exact branchless INT8x8 -> FP16x8 / 64.0 in [-2, 127/64].
// FP16 exponent 0x4C00 = 16.0 has ULP = 2^-6 = 1/64, so (0x4C00 | (i8^0x80))
// equals 18.0 + i8/64 bit-exact; subtracting 18.0 (0x4C80) yields i8/64 with
// zero HMUL2 and zero F2F conversions. v_scale*64 <= 33,010 never overflows
// FP16 when folded into P before PV.
static __device__ __forceinline__ uint4 v37_unpack_int8x8_div64(uint2 r) {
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
static __device__ __forceinline__ uint4 v37_unpack_kv_div(uint2 raw) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return v37_unpack_int8x8_div64(raw);
  } else {
    return make_uint4(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                      e4m3x2_to_half2_div256(raw.x, 0x4342u),
                      e4m3x2_to_half2_div256(raw.y, 0x4140u),
                      e4m3x2_to_half2_div256(raw.y, 0x4342u));
  }
}

// Shared memory of one CTA, at most 64 KiB of dynamic SMEM. K and V are loaded with __ldcg, which
// leaves L1 to Q. FP16 prefetches Q at c8 == 3, after the K store has freed its registers. During
// QK^T and the softmax the O tiles of row block 1 wait here (kStash*), which keeps the kernel free
// of local memory.

struct __align__(16) V37Fa2D256Smem {
  union {
    struct {
      __half q[2][128][32];  // 16,384 B
      __half k[2][128][32];  // 16,384 B
    } qk;
    __half p[128][128];      // 32,768 B
    float o[32][256];        // 32,768 B (4-pass FP32 epilogue)
  } u;
  union {
    __half v[2][16][256];    // 16,384 B (BK=16 double-buffered V)
    struct {
      float o31[8][256];     //  8,192 B (O tiles 10, 11 during QK, FP16)
      float o33[8][256];     //  8,192 B (O tiles 14, 15 during QK + softmax)
    } s;
  } v_u;
  float o32[8][256];         //  8,192 B (O tiles 12, 13 during QK + softmax)
  float m_cur[128];          //    512 B
  float l_cur[128];          //    512 B
  float alpha[128];          //    512 B
  union {
    float m_tile[128][2];    //  1,024 B (Phase 2 max reduction)
    float l_tile[128][2];    //  1,024 B (Phase 2 exp-sum reduction)
  } ml;
  int32_t kv_sh[128];        //    512 B (branchless paged KV slot-head indices)
  union {
    struct {
      float k_sc[128];       //    512 B (INT8/FP8 K scale * kDiv * scale_log2)
      float v_sc[128];       //    512 B (INT8/FP8 V scale * kDiv, folded in P)
    } sc;
    float o30_tail[4][256];  //  4,096 B (O tile 9 during QK + softmax, FP16)
  } extra;
  int32_t row_kv_hi[128];    //    512 B (per-row causal/seq KV upper bound)
  int32_t meta[12];          //     48 B (CTA-wide scalar metadata)
};
static_assert(sizeof(V37Fa2D256Smem) <= 65536u,
              "V37Fa2D256Smem must fit in 64 KiB of dynamic SMEM");

// Storage of one codec's K/V rows: element type, 16-byte-per-thread load unit after unpacking,
// and the shifts from a slot head / 8-element column to storage elements.
template <OnecatKvCodec kCodec>
struct V37Kv {
  static constexpr bool kFp16 = (kCodec == ONECAT_KV_FP16);
  static constexpr bool kTq4 = (kCodec == ONECAT_KV_TQ4_NC);
  static constexpr int kRowShift = kTq4 ? 7 : 8;
  static constexpr int kColShift = kTq4 ? 2 : 3;
  static constexpr int kStepInc = kTq4 ? 16 : 32;
  using Storage = typename std::conditional<kFp16, __half, uint8_t>::type;
  using Raw = typename std::conditional<
      kFp16, uint4,
      typename std::conditional<kTq4, uint32_t, uint2>::type>::type;

  static __device__ __forceinline__ Raw load(const Storage* p) {
    return __ldcg(reinterpret_cast<const Raw*>(p));
  }

  // Lane-resident centroid table of the TQ4 codec (0 for the others).
  static __device__ __forceinline__ uint32_t lut(int32_t lane) {
    return kTq4 ? static_cast<uint32_t>(onecat::tq4::kCentroidsH16[lane & 15])
                : 0u;
  }

  static __device__ __forceinline__ uint4 unpack(Raw raw, uint32_t tq4_lut) {
    if constexpr (kFp16) {
      return raw;
    } else if constexpr (kTq4) {
      auto pair_u32 = [tq4_lut](uint32_t lo_nib, uint32_t hi_nib) -> uint32_t {
        uint32_t lo = __shfl_sync(0xffffffffu, tq4_lut, lo_nib & 15u);
        uint32_t hi = __shfl_sync(0xffffffffu, tq4_lut, hi_nib & 15u);
        return lo | (hi << 16);
      };
      return make_uint4(pair_u32(raw >> 0, raw >> 4),
                        pair_u32(raw >> 8, raw >> 12),
                        pair_u32(raw >> 16, raw >> 20),
                        pair_u32(raw >> 24, raw >> 28));
    } else {
      return v37_unpack_kv_div<kCodec>(raw);
    }
  }
};

// Resolves the 128 slot heads (and K/V scales) of KV tile kv_t_idx through the block table.
template <OnecatKvCodec kCodec>
static __device__ __forceinline__ void v37_resolve_kv_tile(
    V37Fa2D256Smem& sm, int32_t tid, int32_t kv_t_idx,
    const int32_t* __restrict__ block_table, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, float scale_log2) {
  if (tid < 128) {
    const int32_t kv_pos = (kv_t_idx << 7) + tid;
    const int32_t akv = sm.meta[0];
    const int32_t bsh = sm.meta[4];
    const int32_t bmk = sm.meta[5];
    const int32_t nhkv = sm.meta[6];
    const int32_t kvh = sm.meta[7];
    const int32_t maxb = sm.meta[8];
    int32_t sh = sm.meta[2];
    bool valid = false;
    if (kv_pos < akv) {
      const int32_t lblk = kv_pos >> bsh;
      const int32_t boff = kv_pos & bmk;
      const int32_t pblk = (lblk < maxb) ? __ldcg(block_table + lblk) : -1;
      if (pblk >= 0) {
        sh = ((pblk << bsh) + boff) * nhkv + kvh;
        valid = true;
      }
    }
    sm.kv_sh[tid] = sh;
    if constexpr (kCodec != ONECAT_KV_FP16) {
      constexpr float kScMul =
          (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
              ? 64.0f
              : ((kCodec == ONECAT_KV_TQ4_NC) ? 1.0f : 256.0f);
      sm.extra.sc.k_sc[tid] =
          valid ? (__ldcg(k_scales + sh) * kScMul * scale_log2) : 0.0f;
      sm.extra.sc.v_sc[tid] = valid ? (__ldcg(v_scales + sh) * kScMul) : 0.0f;
    }
  }
}

// Fills the per-row state (128 rows) and the CTA-wide metadata; the caller synchronizes.
static __device__ __forceinline__ void v37_init_cta(
    V37Fa2D256Smem& sm, int32_t tid, int32_t m_base_init, int32_t akv_init,
    int32_t prefix_len, const int32_t* __restrict__ block_table, int32_t m_rows,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_kv_heads,
    int32_t max_blocks_per_seq, int32_t block_size_shift, bool is_causal) {
  if (tid < 128) {
    sm.m_cur[tid] = -1e20f;
    sm.l_cur[tid] = 0.0f;
    const int32_t g_row = m_base_init + tid;
    int32_t hi = 0;
    if (g_row < m_rows) {
      hi = is_causal ? min(akv_init, prefix_len + (g_row / gqa_ratio) + 1)
                     : akv_init;
    }
    sm.row_kv_hi[tid] = hi;
  }
  if (tid == 0) {
    const int32_t pblk0 =
        (max_blocks_per_seq > 0) ? max(0, __ldg(block_table + 0)) : 0;
    sm.meta[0] = akv_init;
    sm.meta[2] = (pblk0 << block_size_shift) * num_kv_heads + kv_head;
    sm.meta[3] = m_base_init;
    sm.meta[4] = block_size_shift;
    sm.meta[5] = (1 << block_size_shift) - 1;
    sm.meta[6] = num_kv_heads;
    sm.meta[7] = kv_head;
    sm.meta[8] = max_blocks_per_seq;
  }
}

// Epilogue: streams the 32 rows staged in sm.u.o (8 of each of the 4 row warps, from tile row
// mi_off) to the CTA's FP32 partial output.
static __device__ __forceinline__ void v37_flush_o(const V37Fa2D256Smem& sm,
                                                   int32_t tid, int32_t mi_off,
                                                   int32_t m_base, int32_t m_rows,
                                                   int32_t split_id,
                                                   float* __restrict__ o_partial) {
  const int32_t r_sub = tid >> 6;
  const int32_t col4 = tid & 63;
#pragma unroll
  for (int32_t p = 0; p < 8; ++p) {
    const int32_t sr = (p << 2) + r_sub;
    const int32_t cta_r = ((sr >> 3) << 5) + mi_off + (sr & 7);
    const int32_t g_row = m_base + cta_r;
    if (g_row < m_rows) {
      __stcs(reinterpret_cast<float4*>(
                 o_partial +
                 (static_cast<int64_t>(split_id) * m_rows + g_row) * 256 +
                 (col4 << 2)),
             *reinterpret_cast<const float4*>(&sm.u.o[sr][col4 << 2]));
    }
  }
}

}  // namespace

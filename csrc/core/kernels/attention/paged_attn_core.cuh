// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — L2 Attention: Common Flash-V100 Paged Attention Helpers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include "kernels/common/core_common.cuh"
#include "k8v4_codec.cuh"
#include "tq4_nc_common.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>

// ============================================================================
// Canonical SM70 Primitives Imported from sm70_common.cuh (lmem == 0)
// ============================================================================

using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

static __device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
  return onecat::sm70::fp8_e4m3fn_to_f32_zero_nan(b);
}

// Binary search seq index s such that query_start_loc[s] <= tok <
// query_start_loc[s+1].
static __device__ __forceinline__ int32_t
find_seq_for_token(int32_t tok, const int32_t* __restrict__ query_start_loc,
                   int32_t num_seqs) {
  if (tok < num_seqs && query_start_loc[tok] == tok &&
      query_start_loc[tok + 1] == tok + 1) {
    return tok;
  }
  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (query_start_loc[mid] <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}


// Keys [kv_start, kv_end) the query at position `q_pos` sees: up to itself when causal, else the
// whole sequence; with a sliding window only keys less than `sliding_window` away from it.
static __device__ __forceinline__ void visible_kv_range(
    int32_t q_pos, int32_t seq_len, int32_t sliding_window, bool is_causal,
    int32_t& kv_start, int32_t& kv_end) {
  kv_start = (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
  kv_end = is_causal            ? q_pos + 1
           : sliding_window > 0 ? min(seq_len, q_pos + sliding_window)
                                : seq_len;
}

// The decode kernels take the window from the last key a query sees, which is each row's own window
// in causal calls. Non-causal calls with a window run the instances built with kRowWindow instead.
static inline bool needs_row_window(bool is_causal, int32_t sliding_window) {
  return !is_causal && sliding_window > 0;
}

// A non-causal call with more query rows than its sliding window has rows that must not see the
// last keys. Prompt kernels check that only in the instances built with kBoundAhead, which leaves
// the code of every other call as it is.
static inline bool needs_bound_ahead(bool is_causal, int32_t sliding_window,
                                     int32_t query_rows) {
  return !is_causal && sliding_window > 0 && sliding_window < query_rows;
}

static __device__ __forceinline__ int32_t
flash_v100_2cta_active_splits(int32_t total_kv, int32_t max_splits) {
  if (total_kv <= 0) {
    return 0;
  }
  if (total_kv <= 256) {
    return 1;
  }
  // Empirically optimal V100 SM70 Split-K schedule:
  //   - <= 2.5K (e.g. 1K): 32 tok/split -> 32 splits (1 tile/CTA, 32 SMs).
  //   - 4K..20K (e.g. 4K, 8K, 16K): cap at 64 splits (1 CTA/SM -> zero 2-CTA
  //     SMEM/L1 contention + 2x faster splitk_combine, -81..-108 us/rd!).
  //   - > 20K (64K, 128K): up to max_splits (160 splits = 2 CTAs/SM keeps
  //     INT8 KV dequant+HMMA compute-saturated at 84.7 us/layer @ 64K!).
  int32_t want;
  if (total_kv <= 2560) {
    want = (total_kv + 31) / 32;
  } else if (total_kv <= 20480) {
    want = (total_kv + 63) / 64;
    if (want > 64) {
      want = 64;
    }
  } else {
    want = (total_kv + 63) / 64;
  }
  return (want < max_splits) ? want : max_splits;
}

static __device__ __forceinline__ float paged_attn_sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ __half paged_attn_apply_gate_f32(float val,
                                                            __half g_h) {
  const float xf = __half2float(__float2half_rn(val));
  const float gf = __half2float(g_h);
  return __float2half_rn(xf * paged_attn_sigmoid_f32(gf));
}

static __device__ __forceinline__ uint32_t paged_attn_gate_pair_u32(uint32_t xb,
                                                             uint32_t gb) {
  const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
  const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gb));
  const half2 o = __floats2half2_rn(xf.x * paged_attn_sigmoid_f32(gf.x),
                                    xf.y * paged_attn_sigmoid_f32(gf.y));
  return *reinterpret_cast<const uint32_t*>(&o);
}


static __device__ __forceinline__ float fast_exp2(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

// Proven SOTA SM70 branchless INT8x2 -> FP16x2 * 2^-7 (bit-exact in [-1, 1],
// absorbed from flashnext_prefill_sm70.cu). Caller folds * 128.0f into scale.
static __device__ __forceinline__ uint32_t int8x2_to_half2_div128(uint32_t word,
                                                           uint32_t sel) {
  const uint32_t biased = __byte_perm(word, 0x64646464u, sel) ^ 0x00800080u;
  const uint32_t bias_bits = 0x64806480u;
  const uint32_t scale_bits = 0x20002000u;  // exact FP16 2^-7 = 1/128
  const half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&biased),
                                   *reinterpret_cast<const half2*>(&bias_bits)),
                           *reinterpret_cast<const half2*>(&scale_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// Exact 3-instruction SM70 branchless INT8x2 -> FP16x2 in [-128, 127].
// Eliminates the /128 HMUL2 from inner KV unpack loops; K applies k_scale
// directly in FP32 and V scales P by v_scale*128 with /128 in the epilogue.
static __device__ __forceinline__ uint32_t int8x2_to_half2_exact(uint32_t word,
                                                          uint32_t sel) {
  const uint32_t biased = __byte_perm(word, 0x64646464u, sel) ^ 0x00800080u;
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

static __device__ __forceinline__ void kv_pos_to_block_off(
    int32_t kv_pos, int32_t block_size, int32_t block_size_shift,
    int32_t& logical_block, int32_t& block_off) {
  if (block_size_shift >= 0) {
    logical_block = kv_pos >> block_size_shift;
    block_off = kv_pos & (block_size - 1);
  } else {
    logical_block = kv_pos / block_size;
    block_off = kv_pos - logical_block * block_size;
  }
}

static __host__ __forceinline__ int32_t compute_pow2_shift(int32_t val) {
  if (val <= 0 || (val & (val - 1)) != 0) {
    return -1;
  }
  int32_t s = 0;
  while ((val >> s) > 1) {
    ++s;
  }
  return s;
}

// Proven SOTA SM70 branchless E4M3FNx2 -> FP16x2 / 256.0 (NaN-safe, absorbed
// from flashnext_prefill_sm70.cu). Caller folds * 256.0f into scale.
static __device__ __forceinline__ uint32_t e4m3x2_to_half2_div256(uint32_t word,
                                                           uint32_t sel) {
  uint32_t x = __byte_perm(word, 0u, sel);
  if ((x & 0x0000007Fu) == 0x0000007Fu) x &= 0xFFFF0000u;
  if ((x & 0x007F0000u) == 0x007F0000u) x &= 0x0000FFFFu;
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3F803F80u);
}

// 4-half (8-byte) XOR swizzle: zero bank conflicts for uint2/uint4 writes,
// QK row.col K reads, and PV row.row V reads across D_chunk in {64, 128, 256}.
static __device__ __forceinline__ int32_t swizzle_c4(int32_t row, int32_t c4) {
  const int32_t m =
      (row & 1) | ((row & 2) << 2) | ((row & 8) >> 2) | ((row & 16) >> 2);
  return c4 ^ m;
}

static __device__ __forceinline__ float row_reduce_max_8(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
  return val;
}

static __device__ __forceinline__ float row_reduce_sum_8(float val) {
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
  return val;
}

template <int kHeadDim, int kDChunk, OnecatKvCodec kCodec, int kThreads = 256,
          bool kBurst4 = true, bool kIsV = false>
static __device__ __forceinline__ void load_kv_chunk_to_smem(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t d_base, int32_t tid,
    const void* __restrict__ scales = nullptr) {
  constexpr int32_t kCols8 = kDChunk / 8;
  constexpr int32_t kTotal8 = 32 * kCols8;  // 256 (D=64) or 512 (D>=128)

  // Fast 4-way burst MLP path (kThreads=128, kDChunk=128):
  // One burst of 4 rows for decode (after a zero-reg L2 prefetch) and 2x2 for
  // D=256 BM=32 prefill (keeps prefill <=168 regs, stack=0B). __ldcs: KV is read
  // once a pass and must not push the round's machine code out of the L2.
  if constexpr (kThreads == 128 && kDChunk == 128) {
    const int32_t r0 = tid >> 4;  // 0..7
    const int32_t r1 = r0 + 8;    // 8..15
    const int32_t r2 = r0 + 16;   // 16..23
    const int32_t r3 = r0 + 24;   // 24..31
    const int32_t c8 = tid & 15;  // 0..15 (same column across all 4 rows)
    const int32_t col_off = d_base + c8 * 8;

    if constexpr (kCodec == ONECAT_KV_FP16) {
      const __half* base_h = static_cast<const __half*>(cache);
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kBurst4) {
        const bool v0 = (s_valid[r0] != 0u);
        const bool v1 = (s_valid[r1] != 0u);
        const bool v2 = (s_valid[r2] != 0u);
        const bool v3 = (s_valid[r3] != 0u);
        const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
        const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
        const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
        const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
        const uint4 raw0 =
            v0 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o0)) : z4;
        const uint4 raw1 =
            v1 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o1)) : z4;
        const uint4 raw2 =
            v2 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o2)) : z4;
        const uint4 raw3 =
            v3 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o3)) : z4;
        __half* d0 = s_kv + r0 * 128;
        __half* d1 = s_kv + r1 * 128;
        __half* d2 = s_kv + r2 * 128;
        __half* d3 = s_kv + r3 * 128;
        *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
            make_uint2(raw0.x, raw0.y);
        *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
            make_uint2(raw0.z, raw0.w);
        *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
            make_uint2(raw1.x, raw1.y);
        *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
            make_uint2(raw1.z, raw1.w);
        *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
            make_uint2(raw2.x, raw2.y);
        *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
            make_uint2(raw2.z, raw2.w);
        *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
            make_uint2(raw3.x, raw3.y);
        *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
            make_uint2(raw3.z, raw3.w);
      } else {
        {
          const bool v0 = (s_valid[r0] != 0u);
          const bool v1 = (s_valid[r1] != 0u);
          const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
          const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
          const uint4 raw0 =
              v0 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o0)) : z4;
          const uint4 raw1 =
              v1 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o1)) : z4;
          __half* d0 = s_kv + r0 * 128;
          __half* d1 = s_kv + r1 * 128;
          *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
              make_uint2(raw0.x, raw0.y);
          *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
              make_uint2(raw0.z, raw0.w);
          *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
              make_uint2(raw1.x, raw1.y);
          *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
              make_uint2(raw1.z, raw1.w);
        }
        {
          const bool v2 = (s_valid[r2] != 0u);
          const bool v3 = (s_valid[r3] != 0u);
          const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
          const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
          const uint4 raw2 =
              v2 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o2)) : z4;
          const uint4 raw3 =
              v3 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o3)) : z4;
          __half* d2 = s_kv + r2 * 128;
          __half* d3 = s_kv + r3 * 128;
          *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
              make_uint2(raw2.x, raw2.y);
          *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
              make_uint2(raw2.z, raw2.w);
          *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
              make_uint2(raw3.x, raw3.y);
          *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
              make_uint2(raw3.z, raw3.w);
        }
      }
      return;
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
      const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
      const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
      const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
      const int8_t* base_i8 = static_cast<const int8_t*>(cache);
      const uint2 z2 = make_uint2(0u, 0u);
      const uint2 raw0 =
          v0 ? __ldcs(reinterpret_cast<const uint2*>(base_i8 + o0))
             : z2;
      const uint2 raw1 =
          v1 ? __ldcs(reinterpret_cast<const uint2*>(base_i8 + o1))
             : z2;
      const uint2 raw2 =
          v2 ? __ldcs(reinterpret_cast<const uint2*>(base_i8 + o2))
             : z2;
      const uint2 raw3 =
          v3 ? __ldcs(reinterpret_cast<const uint2*>(base_i8 + o3))
             : z2;

      __half* d0 = s_kv + r0 * 128;
      __half* d1 = s_kv + r1 * 128;
      __half* d2 = s_kv + r2 * 128;
      __half* d3 = s_kv + r3 * 128;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
          v0 ? make_uint2(int8x2_to_half2_div128(raw0.x, 0x4140u),
                          int8x2_to_half2_div128(raw0.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
          v0 ? make_uint2(int8x2_to_half2_div128(raw0.y, 0x4140u),
                          int8x2_to_half2_div128(raw0.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
          v1 ? make_uint2(int8x2_to_half2_div128(raw1.x, 0x4140u),
                          int8x2_to_half2_div128(raw1.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
          v1 ? make_uint2(int8x2_to_half2_div128(raw1.y, 0x4140u),
                          int8x2_to_half2_div128(raw1.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
          v2 ? make_uint2(int8x2_to_half2_div128(raw2.x, 0x4140u),
                          int8x2_to_half2_div128(raw2.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
          v2 ? make_uint2(int8x2_to_half2_div128(raw2.y, 0x4140u),
                          int8x2_to_half2_div128(raw2.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
          v3 ? make_uint2(int8x2_to_half2_div128(raw3.x, 0x4140u),
                          int8x2_to_half2_div128(raw3.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
          v3 ? make_uint2(int8x2_to_half2_div128(raw3.y, 0x4140u),
                          int8x2_to_half2_div128(raw3.y, 0x4342u))
             : z2;
      return;
    } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const int64_t o0 = (s_slot_head[r0] * kHeadDim + col_off) >> 1;
      const int64_t o1 = (s_slot_head[r1] * kHeadDim + col_off) >> 1;
      const int64_t o2 = (s_slot_head[r2] * kHeadDim + col_off) >> 1;
      const int64_t o3 = (s_slot_head[r3] * kHeadDim + col_off) >> 1;
      const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
      const uint32_t raw0 =
          v0 ? __ldcs(reinterpret_cast<const uint32_t*>(base_u8 + o0))
             : 0u;
      const uint32_t raw1 =
          v1 ? __ldcs(reinterpret_cast<const uint32_t*>(base_u8 + o1))
             : 0u;
      const uint32_t raw2 =
          v2 ? __ldcs(reinterpret_cast<const uint32_t*>(base_u8 + o2))
             : 0u;
      const uint32_t raw3 =
          v3 ? __ldcs(reinterpret_cast<const uint32_t*>(base_u8 + o3))
             : 0u;
      const uint2 z2 = make_uint2(0u, 0u);
      auto store_row = [&](int32_t r, bool vld, uint32_t raw) {
        __half* d = s_kv + r * 128;
        uint2 lo = z2, hi = z2;
        if (vld) onecat::tq4::decode8_h8_unit_half2(raw, lo, hi);
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 0) * 4) = lo;
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 1) * 4) = hi;
      };
      store_row(r0, v0, raw0);
      store_row(r1, v1, raw1);
      store_row(r2, v2, raw2);
      store_row(r3, v3, raw3);
      return;
    } else if constexpr (kCodec == ONECAT_KV_K8V4) {
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const int64_t sh0 = s_slot_head[r0];
      const int64_t sh1 = s_slot_head[r1];
      const int64_t sh2 = s_slot_head[r2];
      const int64_t sh3 = s_slot_head[r3];
      const uint2 z2 = make_uint2(0u, 0u);
      if constexpr (kIsV) {
        constexpr int32_t kVGroups = kHeadDim >> 4;
        const int32_t vg = col_off >> 4;
        const uint8_t* base_v = static_cast<const uint8_t*>(cache);
        const uint8_t* base_vs = static_cast<const uint8_t*>(scales);
        const uint32_t raw0 =
            v0 ? __ldcs(reinterpret_cast<const uint32_t*>(
                     base_v + ((sh0 * kHeadDim + col_off) >> 1)))
               : 0u;
        const uint32_t raw1 =
            v1 ? __ldcs(reinterpret_cast<const uint32_t*>(
                     base_v + ((sh1 * kHeadDim + col_off) >> 1)))
               : 0u;
        const uint32_t raw2 =
            v2 ? __ldcs(reinterpret_cast<const uint32_t*>(
                     base_v + ((sh2 * kHeadDim + col_off) >> 1)))
               : 0u;
        const uint32_t raw3 =
            v3 ? __ldcs(reinterpret_cast<const uint32_t*>(
                     base_v + ((sh3 * kHeadDim + col_off) >> 1)))
               : 0u;
        const uint8_t sc0 = v0 ? __ldg(base_vs + sh0 * kVGroups + vg) : 0u;
        const uint8_t sc1 = v1 ? __ldg(base_vs + sh1 * kVGroups + vg) : 0u;
        const uint8_t sc2 = v2 ? __ldg(base_vs + sh2 * kVGroups + vg) : 0u;
        const uint8_t sc3 = v3 ? __ldg(base_vs + sh3 * kVGroups + vg) : 0u;
        auto store_v = [&](int32_t r, bool vld, uint32_t raw, uint8_t sb) {
          __half* d = s_kv + r * 128;
          uint2 lo = z2, hi = z2;
          if (vld) {
            const __half sh = onecat::k8v4::k8v4_fp8_e4m3fn_to_half(sb);
            onecat::k8v4::k8v4_decode_e2m1x8_h2(raw, __half2half2(sh), lo, hi);
          }
          *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 0) * 4) = lo;
          *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 1) * 4) = hi;
        };
        store_v(r0, v0, raw0, sc0);
        store_v(r1, v1, raw1, sc1);
        store_v(r2, v2, raw2, sc2);
        store_v(r3, v3, raw3, sc3);
      } else {
        constexpr int32_t kKGroups = kHeadDim >> 6;
        const int32_t kg = col_off >> 6;
        const int8_t* base_k = static_cast<const int8_t*>(cache);
        const __half* base_ks = static_cast<const __half*>(scales);
        const uint2 raw0 =
            v0 ? __ldcs(reinterpret_cast<const uint2*>(
                     base_k + sh0 * kHeadDim + col_off))
               : z2;
        const uint2 raw1 =
            v1 ? __ldcs(reinterpret_cast<const uint2*>(
                     base_k + sh1 * kHeadDim + col_off))
               : z2;
        const uint2 raw2 =
            v2 ? __ldcs(reinterpret_cast<const uint2*>(
                     base_k + sh2 * kHeadDim + col_off))
               : z2;
        const uint2 raw3 =
            v3 ? __ldcs(reinterpret_cast<const uint2*>(
                     base_k + sh3 * kHeadDim + col_off))
               : z2;
        const __half sc0 = v0 ? __ldg(base_ks + sh0 * kKGroups + kg)
                              : __ushort_as_half(0u);
        const __half sc1 = v1 ? __ldg(base_ks + sh1 * kKGroups + kg)
                              : __ushort_as_half(0u);
        const __half sc2 = v2 ? __ldg(base_ks + sh2 * kKGroups + kg)
                              : __ushort_as_half(0u);
        const __half sc3 = v3 ? __ldg(base_ks + sh3 * kKGroups + kg)
                              : __ushort_as_half(0u);
        auto store_k = [&](int32_t r, bool vld, uint2 raw, __half sc) {
          __half* d = s_kv + r * 128;
          uint2 lo = z2, hi = z2;
          if (vld) {
            const __half2 sc2v = __half2half2(sc);
            onecat::k8v4::k8v4_decode_i8x4_h2(raw.x, sc2v, lo.x, lo.y);
            onecat::k8v4::k8v4_decode_i8x4_h2(raw.y, sc2v, hi.x, hi.y);
          }
          *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 0) * 4) = lo;
          *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 1) * 4) = hi;
        };
        store_k(r0, v0, raw0, sc0);
        store_k(r1, v1, raw1, sc1);
        store_k(r2, v2, raw2, sc2);
        store_k(r3, v3, raw3, sc3);
      }
      return;
    } else {
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
      const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
      const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
      const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
      const uint8_t* base_fp8 = static_cast<const uint8_t*>(cache);
      const uint2 z2 = make_uint2(0u, 0u);
      const uint2 raw0 =
          v0 ? __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o0))
             : z2;
      const uint2 raw1 =
          v1 ? __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o1))
             : z2;
      const uint2 raw2 =
          v2 ? __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o2))
             : z2;
      const uint2 raw3 =
          v3 ? __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o3))
             : z2;

      __half* d0 = s_kv + r0 * 128;
      __half* d1 = s_kv + r1 * 128;
      __half* d2 = s_kv + r2 * 128;
      __half* d3 = s_kv + r3 * 128;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
          v0 ? make_uint2(e4m3x2_to_half2_div256(raw0.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw0.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
          v0 ? make_uint2(e4m3x2_to_half2_div256(raw0.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw0.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
          v1 ? make_uint2(e4m3x2_to_half2_div256(raw1.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw1.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
          v1 ? make_uint2(e4m3x2_to_half2_div256(raw1.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw1.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
          v2 ? make_uint2(e4m3x2_to_half2_div256(raw2.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw2.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
          v2 ? make_uint2(e4m3x2_to_half2_div256(raw2.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw2.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
          v3 ? make_uint2(e4m3x2_to_half2_div256(raw3.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw3.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
          v3 ? make_uint2(e4m3x2_to_half2_div256(raw3.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw3.y, 0x4342u))
             : z2;
    }
  } else {
#pragma unroll
    for (int32_t g = tid; g < kTotal8; g += kThreads) {
      const int32_t row = g / kCols8;
      const int32_t c8 = g - row * kCols8;
      uint2 u_lo = make_uint2(0u, 0u);
      uint2 u_hi = make_uint2(0u, 0u);
      if (s_valid[row] != 0u) {
        const int64_t elem_off = s_slot_head[row] * kHeadDim + d_base + c8 * 8;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          const __half* ptr = static_cast<const __half*>(cache) + elem_off;
          if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(ptr));
            u_lo = make_uint2(raw.x, raw.y);
            u_hi = make_uint2(raw.z, raw.w);
          } else {
            const half2 h01 = __halves2half2(__ldg(ptr + 0), __ldg(ptr + 1));
            const half2 h23 = __halves2half2(__ldg(ptr + 2), __ldg(ptr + 3));
            const half2 h45 = __halves2half2(__ldg(ptr + 4), __ldg(ptr + 5));
            const half2 h67 = __halves2half2(__ldg(ptr + 6), __ldg(ptr + 7));
            u_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                              *reinterpret_cast<const uint32_t*>(&h23));
            u_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                              *reinterpret_cast<const uint32_t*>(&h67));
          }
        } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
          const int8_t* ptr = static_cast<const int8_t*>(cache) + elem_off;
          const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(ptr));
          u_lo = make_uint2(int8x2_to_half2_div128(raw.x, 0x4140u),
                            int8x2_to_half2_div128(raw.x, 0x4342u));
          u_hi = make_uint2(int8x2_to_half2_div128(raw.y, 0x4140u),
                            int8x2_to_half2_div128(raw.y, 0x4342u));
        } else if constexpr (kCodec == ONECAT_KV_K8V4) {
          const int32_t d0 = d_base + c8 * 8;
          const int64_t shi = s_slot_head[row];
          if constexpr (kIsV) {
            constexpr int32_t kVGroups = (kHeadDim + 15) >> 4;
            const uint8_t* base_v = static_cast<const uint8_t*>(cache);
            const uint8_t* base_vs = static_cast<const uint8_t*>(scales);
            const uint32_t raw = __ldcs(reinterpret_cast<const uint32_t*>(
                base_v + shi * (kHeadDim >> 1) + (d0 >> 1)));
            const __half2 sc2 = __half2half2(
                onecat::k8v4::k8v4_fp8_e4m3fn_to_half(
                    __ldg(base_vs + shi * kVGroups + (d0 >> 4))));
            onecat::k8v4::k8v4_decode_e2m1x8_h2(raw, sc2, u_lo, u_hi);
          } else {
            constexpr int32_t kKGroups = (kHeadDim + 63) >> 6;
            const int8_t* base_k = static_cast<const int8_t*>(cache);
            const __half* base_ks = static_cast<const __half*>(scales);
            const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(
                base_k + shi * kHeadDim + d0));
            const __half2 sc2 = __half2half2(
                __ldg(base_ks + shi * kKGroups + (d0 >> 6)));
            onecat::k8v4::k8v4_decode_i8x4_h2(raw.x, sc2, u_lo.x, u_lo.y);
            onecat::k8v4::k8v4_decode_i8x4_h2(raw.y, sc2, u_hi.x, u_hi.y);
          }
        } else {
          const uint8_t* ptr = static_cast<const uint8_t*>(cache) + elem_off;
          const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(ptr));
          u_lo = make_uint2(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                            e4m3x2_to_half2_div256(raw.x, 0x4342u));
          u_hi = make_uint2(e4m3x2_to_half2_div256(raw.y, 0x4140u),
                            e4m3x2_to_half2_div256(raw.y, 0x4342u));
        }
      }
      __half* row_dst = s_kv + row * kDChunk;
      *reinterpret_cast<uint2*>(row_dst + swizzle_c4(row, c8 * 2 + 0) * 4) =
          u_lo;
      *reinterpret_cast<uint2*>(row_dst + swizzle_c4(row, c8 * 2 + 1) * 4) =
          u_hi;
    }
  }
}

static __device__ __forceinline__ void attn_prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__)
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
#else
  (void)ptr;
#endif
}

namespace onecat::paged_attn_detail {

OnecatStatus launch_splitk_combine_fp16(
    const __half* partial_o, const float* partial_lse, __half* output,
    const __half* gate, int32_t num_tokens, int32_t num_q_heads,
    int32_t head_dim, int32_t num_splits, const int32_t* seq_lens,
    const int32_t* query_start_loc, int32_t num_seqs, int32_t num_kv_heads,
    int32_t sliding_window, bool is_causal, int32_t gqa_bm, unsigned int grid_z,
    cudaStream_t cu_stream);

OnecatStatus launch_paged_gqa_decode_2cta(const OnecatPagedAttnDesc* desc,
                                          const __half* gate,
                                          bool& gate_applied,
                                          cudaStream_t cu_stream);

OnecatStatus launch_paged_gqa_decode(const OnecatPagedAttnDesc* desc,
                                     const __half* gate, bool& gate_applied,
                                     cudaStream_t cu_stream,
                                     const uint32_t* row_sees = nullptr);

OnecatStatus try_launch_paged_prefill_d256(OnecatSession sess,
                                           const OnecatPagedAttnDesc* desc,
                                           int cur_dev, cudaStream_t cu_stream,
                                           bool& handled);

OnecatStatus launch_paged_prefill(const OnecatPagedAttnDesc* desc, int cur_dev,
                                  cudaStream_t cu_stream);

}  // namespace onecat::paged_attn_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: row format of the QSA page index, shared by
// its writers (qsa_prep.cu) and the sharded scorer (qsa_index_shard.cu).
// Zero getenv, LOCAL == 0 on SM70.
//
// One row is one compressed 4-token group of 128 dimensions. Format and
// placement are independent:
//   codec 0  FP16  128 halves (256 B)
//   codec 1  INT8  128 signed codes, then one FP32 scale (132 B)
//   shards   group g of a page is on rank g % count, row
//            block * (page_size_idx / count) + g / count
// One shard holds every group; with codec 0 that is the replicated index.
// INT8 encoding: s = max|x| / 127 in FP32 (1 for an all-zero row), codes are
// round-half-even(x / s) within [-127, 127]. Decoding is FP16(code * s).

#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::qsa_index {

inline constexpr int32_t kRowDim = 128;
inline constexpr int32_t kFp16RowBytes = kRowDim * 2;
inline constexpr int32_t kInt8RowBytes = kRowDim + 4;

enum : int32_t { kCodecFp16 = 0, kCodecInt8 = 1 };

constexpr __host__ __device__ int32_t row_bytes(int32_t codec) {
  return codec == kCodecInt8 ? kInt8RowBytes : kFp16RowBytes;
}

struct Codec {
  int32_t codec;
  int32_t shard_rank;
  int32_t shard_count;
};

// Reads the three descriptor fields; a count of 0 means one shard.
inline bool resolve_codec(int32_t codec, int32_t rank, int32_t count,
                          int32_t page_size_idx, Codec& out) {
  if (count == 0) count = 1;
  out = Codec{codec, rank, count};
  return (codec == kCodecFp16 || codec == kCodecInt8) && count > 0 &&
         rank >= 0 && rank < count && page_size_idx > 0 &&
         page_size_idx % count == 0;
}

// Warp-wide store of one row. Lane l holds dims [4l, 4l + 4). Must be called
// by all 32 lanes of a warp with warp-uniform arguments.
static __device__ __forceinline__ void store_row(
    void* __restrict__ cache, int32_t phys_block, int32_t group,
    int32_t page_size_idx, half2 o01, half2 o23, int32_t lane, Codec c) {
  if (group % c.shard_count != c.shard_rank) return;
  const int64_t row =
      static_cast<int64_t>(phys_block) * (page_size_idx / c.shard_count) +
      group / c.shard_count;
  uint8_t* base = static_cast<uint8_t*>(cache) + row * row_bytes(c.codec);
  if (c.codec == kCodecFp16) {
    uint2 v;
    v.x = *reinterpret_cast<const unsigned int*>(&o01);
    v.y = *reinterpret_cast<const unsigned int*>(&o23);
    *reinterpret_cast<uint2*>(base + lane * 8) = v;
    return;
  }
  const float x0 = __low2float(o01), x1 = __high2float(o01);
  const float x2 = __low2float(o23), x3 = __high2float(o23);
  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  float s = __fdiv_rn(amax, 127.0f);
  if (s == 0.0f) s = 1.0f;
  auto enc = [s](float x) -> uint32_t {
    int32_t q = __float2int_rn(__fdiv_rn(x, s));
    q = (q > 127) ? 127 : ((q < -127) ? -127 : q);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
  };
  *reinterpret_cast<uint32_t*>(base + lane * 4) =
      enc(x0) | (enc(x1) << 8) | (enc(x2) << 16) | (enc(x3) << 24);
  if (lane == 0) *reinterpret_cast<float*>(base + kRowDim) = s;
}

// Row scale of an INT8 row, 1 for FP16 rows.
template <int32_t kCodec>
static __device__ __forceinline__ float load_scale(
    const uint8_t* __restrict__ row) {
  if constexpr (kCodec == kCodecInt8) {
    return __ldg(reinterpret_cast<const float*>(row + kRowDim));
  } else {
    return 1.0f;
  }
}

// FP16 dims [d, d + 8) of a row (d % 8 == 0).
template <int32_t kCodec>
static __device__ __forceinline__ uint4
load_row8(const uint8_t* __restrict__ row, int32_t d, float s) {
  if constexpr (kCodec == kCodecFp16) {
    return __ldg(reinterpret_cast<const uint4*>(row + d * 2));
  } else {
    auto dec = [s](uint32_t packed) -> uint2 {
      auto one = [s, packed](int shift) -> __half {
        const float f =
            static_cast<float>(static_cast<int8_t>((packed >> shift) & 0xffu));
        return __float2half_rn(__fmul_rn(f, s));
      };
      const half2 lo = __halves2half2(one(0), one(8));
      const half2 hi = __halves2half2(one(16), one(24));
      return make_uint2(*reinterpret_cast<const unsigned int*>(&lo),
                        *reinterpret_cast<const unsigned int*>(&hi));
    };
    const uint2 a = dec(__ldg(reinterpret_cast<const uint32_t*>(row + d)));
    const uint2 b = dec(__ldg(reinterpret_cast<const uint32_t*>(row + d + 4)));
    return make_uint4(a.x, a.y, b.x, b.y);
  }
}

}  // namespace onecat::qsa_index

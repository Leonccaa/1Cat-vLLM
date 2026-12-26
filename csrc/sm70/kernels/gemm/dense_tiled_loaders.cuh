// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.2 — Per-QuantTag Tile-B Loaders for Unified SMEM-Staged Volta
// HMMA884 Dense Engine (`dense_tiled_hmma.cuh`).
//
// Warps 0..7 (tid < 256) cooperate to load sB[2][128][32] with zero bank
// conflicts (XOR swizzle) and zero local memory spills (`lmem == 0`).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

namespace onecat::sm70::dense_detail {

// ============================================================================
// Per-QuantTag Tile-B Loaders for BN = 128, BK = 64 (sB[2][128][32], STS.128)
// ============================================================================

template <typename QuantTag>
struct TileBLoader;

template <>
struct TileBLoader<wload::Nvfp4Qpn2Tag> {
  const uint2* c_base;
  const uint8_t* s_base;
  uint2 pf_q0, pf_q1;
  uint8_t pf_s0, pf_s1;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t /*wt*/, int32_t kh_arg,
                                       int32_t lane, int32_t k,
                                       int32_t k64_begin, int32_t /*block_n*/,
                                       int32_t /*block_k*/,
                                       int32_t /*zp_mode*/) {
    if (wt_info.valid) {
      const int32_t groups_k16 = k >> 4;
      const int32_t tile = wt_info.local_row0 >> 5;
      const size_t off =
          (static_cast<size_t>(tile) * groups_k16 + k64_begin * 4 + kh_arg * 2) *
              32u +
          lane;
      c_base = reinterpret_cast<const uint2*>(wt_info.codes) + off;
      s_base = reinterpret_cast<const uint8_t*>(wt_info.scales) + off;
    } else {
      c_base = nullptr;
      s_base = nullptr;
    }
    pf_q0 = make_uint2(0u, 0u);
    pf_q1 = make_uint2(0u, 0u);
    pf_s0 = 0u;
    pf_s1 = 0u;
  }

  static constexpr bool kS1PerWarp = true;
  __device__ __forceinline__ void save_ptrs(const void*& p0,
                                            const void*& p1) const {
    p0 = c_base;
    p1 = s_base;
  }
  __device__ __forceinline__ void restore_ptrs(const void* p0, const void* p1,
                                               int32_t lane,
                                               int32_t /*stride_hint*/) {
    c_base = (p0 != nullptr) ? (reinterpret_cast<const uint2*>(p0) + lane)
                             : nullptr;
    s_base = (p1 != nullptr) ? (reinterpret_cast<const uint8_t*>(p1) + lane)
                             : nullptr;
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*block_k*/) {
    if (c_base != nullptr) {
      const size_t step_off = static_cast<size_t>(ks) * 128u;
      pf_q0 = __ldg(c_base + step_off);
      pf_q1 = __ldg(c_base + step_off + 32u);
      pf_s0 = __ldg(s_base + step_off);
      pf_s1 = __ldg(s_base + step_off + 32u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/, int32_t tid,
                                             int32_t /*block_k*/) const {
    const int32_t w = tid >> 5;
    const int32_t kh = w & 1;
    const int32_t row_smem = (w >> 1) * 32 + qpn8_col_from_lane(tid & 31);
    const int32_t sw = swiz32(row_smem);
    half* dst = &sB[kh][row_smem][0];
    if (c_base != nullptr) {
      half2 h0, h1, h2, h3, h4, h5, h6, h7;
      const half2 sc0 = fp8_e4m3_to_half2_pow7_dup(pf_s0);
      wload::dequant_nvfp4_qpn2_x8(pf_q0.x, sc0, h0, h1, h2, h3);
      wload::dequant_nvfp4_qpn2_x8(pf_q0.y, sc0, h4, h5, h6, h7);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
      const half2 sc1 = fp8_e4m3_to_half2_pow7_dup(pf_s1);
      wload::dequant_nvfp4_qpn2_x8(pf_q1.x, sc1, h0, h1, h2, h3);
      wload::dequant_nvfp4_qpn2_x8(pf_q1.y, sc1, h4, h5, h6, h7);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale * 128.0f;
  }
};

// Zero-K-loop-scale Per-Channel FP8-QPN8 loader: dequantizes exact `w * 2^-8`
// straight into sB (zero scale loads, zero __clz, zero branches, zero __hmul2)
// and defers exact FP32 per-channel scaling (`scale[col] * 256.0f`) to the
// epilogue.
template <>
struct TileBLoader<Fp8PerChanQpn8Tag> {
  const uint4* c_base;
  uint4 pf_q0, pf_q1;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t /*wt*/, int32_t kh_arg,
                                       int32_t lane, int32_t k,
                                       int32_t k64_begin, int32_t /*block_n*/,
                                       int32_t /*block_k_arg*/,
                                       int32_t /*zp_mode*/) {
    if (wt_info.valid) {
      const int32_t groups_k16 = k >> 4;
      const int32_t tile = wt_info.local_row0 >> 5;
      c_base = reinterpret_cast<const uint4*>(wt_info.codes) +
               (static_cast<size_t>(tile) * groups_k16 + k64_begin * 4 +
                kh_arg * 2) *
                   32u +
               lane;
    } else {
      c_base = nullptr;
    }
    pf_q0 = make_uint4(0u, 0u, 0u, 0u);
    pf_q1 = make_uint4(0u, 0u, 0u, 0u);
  }

  static constexpr bool kS1PerWarp = true;
  __device__ __forceinline__ void save_ptrs(const void*& p0,
                                            const void*& p1) const {
    p0 = c_base;
    p1 = nullptr;
  }
  __device__ __forceinline__ void restore_ptrs(const void* p0,
                                               const void* /*p1*/, int32_t lane,
                                               int32_t /*stride_hint*/) {
    c_base = (p0 != nullptr) ? (reinterpret_cast<const uint4*>(p0) + lane)
                             : nullptr;
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/,
                                           int32_t /*block_k_arg*/) {
    if (c_base != nullptr) {
      const size_t step_off = static_cast<size_t>(ks) * 128u;
      pf_q0 = __ldg(c_base + step_off);
      pf_q1 = __ldg(c_base + step_off + 32u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/, int32_t tid,
                                             int32_t /*block_k_arg*/) const {
    const int32_t w = tid >> 5;
    const int32_t kh = w & 1;
    const int32_t row_smem = (w >> 1) * 32 + qpn8_col_from_lane(tid & 31);
    const int32_t sw = swiz32(row_smem);
    half* dst = &sB[kh][row_smem][0];
    if (c_base != nullptr) {
      half2 h0, h1, h2, h3, h4, h5, h6, h7;
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q0.x, pf_q0.y), h0, h1, h2, h3);
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q0.z, pf_q0.w), h4, h5, h6, h7);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q1.x, pf_q1.y), h0, h1, h2, h3);
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q1.z, pf_q1.w), h4, h5, h6, h7);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale * 256.0f;
  }
};

template <>
struct TileBLoader<wload::Fp8Qpn8Tag> {
  const uint4* c_base;
  const float* s_row;
  uint4 pf_q0, pf_q1;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t /*wt*/, int32_t kh_arg,
                                       int32_t lane, int32_t k,
                                       int32_t k64_begin, int32_t block_n,
                                       int32_t block_k_arg,
                                       int32_t /*zp_mode*/) {
    if (wt_info.valid) {
      const int32_t col = qpn8_col_from_lane(lane);
      const int32_t groups_k16 = k >> 4;
      const int32_t tile = wt_info.local_row0 >> 5;
      const int32_t row = wt_info.local_row0 + col;
      const int32_t bn = (block_n > 0) ? block_n : 128;
      const int32_t bk = (block_k_arg > 0) ? block_k_arg : 128;
      const int32_t nb =
          (bn == 1) ? row : ((bn == 128) ? (row >> 7) : (row / bn));
      const int32_t num_kb = ceil_div(k, bk);
      c_base = reinterpret_cast<const uint4*>(wt_info.codes) +
               (static_cast<size_t>(tile) * groups_k16 + k64_begin * 4 +
                kh_arg * 2) *
                   32u +
               lane;
      s_row = reinterpret_cast<const float*>(wt_info.scales) +
              static_cast<size_t>(nb) * num_kb;
    } else {
      c_base = nullptr;
      s_row = nullptr;
    }
    pf_q0 = make_uint4(0u, 0u, 0u, 0u);
    pf_q1 = make_uint4(0u, 0u, 0u, 0u);
  }

  static constexpr bool kS1PerWarp = false;
  __device__ __forceinline__ void save_ptrs(const void*& p0,
                                            const void*& p1) const {
    p0 = c_base;
    p1 = s_row;
  }
  __device__ __forceinline__ void restore_ptrs(const void* p0, const void* p1,
                                               int32_t lane,
                                               int32_t /*stride_hint*/) {
    c_base = (p0 != nullptr) ? (reinterpret_cast<const uint4*>(p0) + lane)
                             : nullptr;
    s_row = reinterpret_cast<const float*>(p1);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/,
                                           int32_t /*block_k_arg*/) {
    if (c_base != nullptr) {
      const size_t step_off = static_cast<size_t>(ks) * 128u;
      pf_q0 = __ldg(c_base + step_off);
      pf_q1 = __ldg(c_base + step_off + 32u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t k64_abs, int32_t tid,
                                             int32_t block_k_arg) const {
    const int32_t w = tid >> 5;
    const int32_t kh = w & 1;
    const int32_t row_smem = (w >> 1) * 32 + qpn8_col_from_lane(tid & 31);
    const int32_t sw = swiz32(row_smem);
    half* dst = &sB[kh][row_smem][0];
    if (c_base != nullptr) {
      const int32_t bk = (block_k_arg > 0) ? block_k_arg : 128;
      const int32_t k_pos = k64_abs * 64 + kh * 32;
      const int32_t kb = (k_pos < bk) ? 0 : (k_pos >> (31 - __clz(bk)));
      const float sc_f = __ldg(s_row + kb) * 256.0f;
      half2 h0, h1, h2, h3, h4, h5, h6, h7;
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q0.x, pf_q0.y), h0, h1, h2, h3);
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q0.z, pf_q0.w), h4, h5, h6, h7);
      fp8_detail::fp8_scale_h2x4_safe(h0, h1, h2, h3, sc_f);
      fp8_detail::fp8_scale_h2x4_safe(h4, h5, h6, h7, sc_f);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
      const float sc1_f =
          (bk < 32)
              ? (__ldg(s_row + ((k_pos + 16) >> (31 - __clz(bk)))) * 256.0f)
              : sc_f;
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q1.x, pf_q1.y), h0, h1, h2, h3);
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q1.z, pf_q1.w), h4, h5, h6, h7);
      fp8_detail::fp8_scale_h2x4_safe(h0, h1, h2, h3, sc1_f);
      fp8_detail::fp8_scale_h2x4_safe(h4, h5, h6, h7, sc1_f);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<wload::Int8Qpn8Tag> {
  const uint4* c_base;
  const half* s_col;
  int32_t s_stride;
  uint4 pf_q0, pf_q1;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t /*wt*/, int32_t kh_arg,
                                       int32_t lane, int32_t k,
                                       int32_t k64_begin, int32_t /*block_n*/,
                                       int32_t /*block_k*/,
                                       int32_t /*zp_mode*/) {
    if (wt_info.valid) {
      const int32_t col = qpn8_col_from_lane(lane);
      const int32_t groups_k16 = k >> 4;
      const int32_t tile = wt_info.local_row0 >> 5;
      const int32_t row = wt_info.local_row0 + col;
      c_base = reinterpret_cast<const uint4*>(wt_info.codes) +
               (static_cast<size_t>(tile) * groups_k16 + k64_begin * 4 +
                kh_arg * 2) *
                   32u +
               lane;
      s_col = reinterpret_cast<const half*>(wt_info.scales) + row;
      s_stride = wt_info.local_n;
    } else {
      c_base = nullptr;
      s_col = nullptr;
      s_stride = 0;
    }
    pf_q0 = make_uint4(0u, 0u, 0u, 0u);
    pf_q1 = make_uint4(0u, 0u, 0u, 0u);
  }

  static constexpr bool kS1PerWarp = false;
  __device__ __forceinline__ void save_ptrs(const void*& p0,
                                            const void*& p1) const {
    p0 = c_base;
    p1 = s_col;
  }
  __device__ __forceinline__ void restore_ptrs(const void* p0, const void* p1,
                                               int32_t lane,
                                               int32_t stride_hint) {
    c_base = (p0 != nullptr) ? (reinterpret_cast<const uint4*>(p0) + lane)
                             : nullptr;
    s_col = reinterpret_cast<const half*>(p1);
    s_stride = stride_hint;
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*block_k*/) {
    if (c_base != nullptr) {
      const size_t step_off = static_cast<size_t>(ks) * 128u;
      pf_q0 = __ldg(c_base + step_off);
      pf_q1 = __ldg(c_base + step_off + 32u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t k64_abs, int32_t tid,
                                             int32_t /*block_k*/) const {
    const int32_t w = tid >> 5;
    const int32_t kh = w & 1;
    const int32_t row_smem = (w >> 1) * 32 + qpn8_col_from_lane(tid & 31);
    const int32_t sw = swiz32(row_smem);
    half* dst = &sB[kh][row_smem][0];
    if (c_base != nullptr) {
      half2 h0, h1, h2, h3, h4, h5, h6, h7;
      const half2 sc2 = __half2half2(
          __ldg(s_col + static_cast<size_t>(k64_abs >> 1) * s_stride));
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q0.x, pf_q0.y), h0, h1, h2, h3);
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q0.z, pf_q0.w), h4, h5, h6, h7);
      h0 = __hmul2(h0, sc2);
      h1 = __hmul2(h1, sc2);
      h2 = __hmul2(h2, sc2);
      h3 = __hmul2(h3, sc2);
      h4 = __hmul2(h4, sc2);
      h5 = __hmul2(h5, sc2);
      h6 = __hmul2(h6, sc2);
      h7 = __hmul2(h7, sc2);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q1.x, pf_q1.y), h0, h1, h2, h3);
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q1.z, pf_q1.w), h4, h5, h6, h7);
      h0 = __hmul2(h0, sc2);
      h1 = __hmul2(h1, sc2);
      h2 = __hmul2(h2, sc2);
      h3 = __hmul2(h3, sc2);
      h4 = __hmul2(h4, sc2);
      h5 = __hmul2(h5, sc2);
      h6 = __hmul2(h6, sc2);
      h7 = __hmul2(h7, sc2);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<wload::W4a16Tag> {
  const uint32_t* qw_base;
  const half* s_col;
  const void* z_base;
  int32_t s_stride;
  int32_t row_local;
  int32_t kh;
  int32_t row_smem;
  int32_t group_size;
  int32_t zp_mode;
  int32_t sw;
  bool active;
  uint32_t pf_q0, pf_q1, pf_q2, pf_q3;
  half2 pf_sc2_0, pf_nz2_0;
  half2 pf_sc2_1, pf_nz2_1;

  __device__ __forceinline__ void load_grp_sc(int32_t grp, half2& sc2,
                                              half2& nz2) const {
    const half sc_h = __ldg(s_col + static_cast<size_t>(grp) * s_stride);
    const float sc_f = __half2float(sc_h);
    float zf = 8.0f;
    if (zp_mode == 2 && z_base != nullptr) {
      zf = __half2float(
          __ldg(reinterpret_cast<const half*>(z_base) +
                static_cast<size_t>(grp) * s_stride + row_local));
    } else if (zp_mode == 1 && z_base != nullptr) {
      const uint8_t zb =
          __ldg(reinterpret_cast<const uint8_t*>(z_base) +
                static_cast<size_t>(grp >> 1) * s_stride + row_local);
      zf = static_cast<float>((grp & 1) ? (zb >> 4) : (zb & 0xFu));
    }
    sc2 = __half2half2(sc_h);
    nz2 = __float2half2_rn(-zf * sc_f);
  }

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t wt, int32_t kh_arg, int32_t lane,
                                       int32_t k, int32_t k64_begin,
                                       int32_t /*block_n*/, int32_t group_sz,
                                       int32_t zp_m) {
    active = wt_info.valid;
    kh = kh_arg;
    const int32_t col = qpn8_col_from_lane(lane);
    row_smem = wt * 32 + col;
    group_size = (group_sz > 0) ? group_sz : k;
    zp_mode = zp_m;
    sw = swiz32(row_smem);
    if (active) {
      const int32_t k_chunks = k >> 3;
      const int32_t tile = wt_info.local_row0 >> 5;
      row_local = wt_info.local_row0 + col;
      qw_base = reinterpret_cast<const uint32_t*>(wt_info.codes) +
                (static_cast<size_t>(tile) * k_chunks + k64_begin * 8 +
                 kh * 4) *
                    32u +
                col;
      s_col = reinterpret_cast<const half*>(wt_info.scales) + row_local;
      z_base = wt_info.zeros;
      s_stride = wt_info.local_n;
    } else {
      qw_base = nullptr;
      s_col = nullptr;
      z_base = nullptr;
      s_stride = 0;
      row_local = 0;
    }
    pf_q0 = pf_q1 = pf_q2 = pf_q3 = 0u;
    pf_sc2_0 = pf_nz2_0 = pf_sc2_1 = pf_nz2_1 = __float2half2_rn(0.0f);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t k64_abs,
                                           int32_t /*kh*/, int32_t /*bk*/) {
    if (active) {
      const size_t off = static_cast<size_t>(ks) * 256u;
      pf_q0 = __ldg(qw_base + off + 0u);
      pf_q1 = __ldg(qw_base + off + 32u);
      pf_q2 = __ldg(qw_base + off + 64u);
      pf_q3 = __ldg(qw_base + off + 96u);
      const int32_t grp0 = (k64_abs * 64 + kh * 32) / group_size;
      const int32_t grp1 = (k64_abs * 64 + kh * 32 + 16) / group_size;
      load_grp_sc(grp0, pf_sc2_0, pf_nz2_0);
      if (grp1 == grp0) {
        pf_sc2_1 = pf_sc2_0;
        pf_nz2_1 = pf_nz2_0;
      } else {
        load_grp_sc(grp1, pf_sc2_1, pf_nz2_1);
      }
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/,
                                             int32_t /*tid*/,
                                             int32_t /*bk*/) const {
    half* dst = &sB[kh][row_smem][0];
    if (active) {
      half2 h0, h1, h2, h3;
      wload::dequant_u4_qpn2_x8(pf_q0, pf_sc2_0, pf_nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      wload::dequant_u4_qpn2_x8(pf_q1, pf_sc2_0, pf_nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      wload::dequant_u4_qpn2_x8(pf_q2, pf_sc2_1, pf_nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      wload::dequant_u4_qpn2_x8(pf_q3, pf_sc2_1, pf_nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<W8a16QpnTag> {
  const uint2* qw_base;
  const half* s_col;
  const void* z_base;
  int32_t s_stride;
  int32_t row_local;
  int32_t kh;
  int32_t row_smem;
  int32_t group_size;
  int32_t zp_mode;
  int32_t sw;
  bool active;
  uint2 pf_q0, pf_q1, pf_q2, pf_q3;

  __device__ __forceinline__ void load_grp_sc(int32_t grp, half2& sc2,
                                              half2& nz2) const {
    const half sc_h = __ldg(s_col + static_cast<size_t>(grp) * s_stride);
    const float sc_f = __half2float(sc_h);
    float zf = 128.0f;
    if (zp_mode == 2 && z_base != nullptr) {
      zf = __half2float(
          __ldg(reinterpret_cast<const half*>(z_base) +
                static_cast<size_t>(grp) * s_stride + row_local));
    } else if (zp_mode == 1 && z_base != nullptr) {
      zf = static_cast<float>(
          __ldg(reinterpret_cast<const uint8_t*>(z_base) +
                static_cast<size_t>(grp) * s_stride + row_local));
    }
    sc2 = __half2half2(sc_h);
    nz2 = __float2half2_rn(-zf * sc_f);
  }

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t wt, int32_t kh_arg, int32_t lane,
                                       int32_t k, int32_t k64_begin,
                                       int32_t /*block_n*/, int32_t group_sz,
                                       int32_t zp_m) {
    active = wt_info.valid;
    kh = kh_arg;
    const int32_t col = qpn8_col_from_lane(lane);
    row_smem = wt * 32 + col;
    group_size = (group_sz > 0) ? group_sz : k;
    zp_mode = zp_m;
    sw = swiz32(row_smem);
    if (active) {
      const int32_t k_chunks = k >> 3;
      const int32_t tile = wt_info.local_row0 >> 5;
      row_local = wt_info.local_row0 + col;
      qw_base = reinterpret_cast<const uint2*>(wt_info.codes) +
                (static_cast<size_t>(tile) * k_chunks + k64_begin * 8 +
                 kh * 4) *
                    32u +
                col;
      s_col = reinterpret_cast<const half*>(wt_info.scales) + row_local;
      z_base = wt_info.zeros;
      s_stride = wt_info.local_n;
    } else {
      qw_base = nullptr;
      s_col = nullptr;
      z_base = nullptr;
      s_stride = 0;
      row_local = 0;
    }
    pf_q0 = pf_q1 = pf_q2 = pf_q3 = make_uint2(0u, 0u);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*bk*/) {
    if (active) {
      const size_t off = static_cast<size_t>(ks) * 256u;
      pf_q0 = __ldg(qw_base + off + 0u);
      pf_q1 = __ldg(qw_base + off + 32u);
      pf_q2 = __ldg(qw_base + off + 64u);
      pf_q3 = __ldg(qw_base + off + 96u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t k64_abs, int32_t /*tid*/,
                                             int32_t /*bk*/) const {
    half* dst = &sB[kh][row_smem][0];
    if (active) {
      const int32_t grp0 = (k64_abs * 64 + kh * 32) / group_size;
      const int32_t grp1 = (k64_abs * 64 + kh * 32 + 16) / group_size;
      half2 sc2_0, nz2_0, sc2_1, nz2_1;
      load_grp_sc(grp0, sc2_0, nz2_0);
      if (grp1 == grp0) {
        sc2_1 = sc2_0;
        nz2_1 = nz2_0;
      } else {
        load_grp_sc(grp1, sc2_1, nz2_1);
      }
      half2 h0, h1, h2, h3;
      dequant_u8_linear_x8(pf_q0, sc2_0, nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      dequant_u8_linear_x8(pf_q1, sc2_0, nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      dequant_u8_linear_x8(pf_q2, sc2_1, nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      dequant_u8_linear_x8(pf_q3, sc2_1, nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

// Row-major 16-bit loader (FP16 or BF16): warps 0..7 load 128 rows x 64 halves
// via 4 passes x 8 rows/warp (4 lanes/row = 32 halves = 4 uint4s).
template <bool IsBf16>
struct TileBRowMajor16Loader {
  const uint4* w_base;
  int32_t k_u4;
  int32_t kh;
  int32_t row0_smem;
  int32_t off_even;
  int32_t off_odd;
  bool active;
  uint4 pf0, pf1, pf2, pf3;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t wt, int32_t kh_arg, int32_t lane,
                                       int32_t k, int32_t k64_begin,
                                       int32_t /*block_n*/,
                                       int32_t /*block_k*/,
                                       int32_t /*zp_mode*/) {
    active = wt_info.valid;
    kh = kh_arg;
    const int32_t r_in_8 = lane >> 2;  // 0..7
    const int32_t c8 = lane & 3;       // 0..3
    row0_smem = wt * 32 + r_in_8;
    const int32_t sw0 = swiz32(row0_smem);
    off_even = (c8 ^ sw0) * 8;
    off_odd = (c8 ^ (sw0 ^ 2)) * 8;
    k_u4 = k >> 3;
    if (active) {
      const int32_t row0 = wt_info.local_row0 + r_in_8;
      w_base = reinterpret_cast<const uint4*>(wt_info.codes) +
               static_cast<size_t>(row0) * k_u4 + k64_begin * 8 + kh * 4 + c8;
    } else {
      w_base = nullptr;
    }
    pf0 = pf1 = pf2 = pf3 = make_uint4(0u, 0u, 0u, 0u);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*bk*/) {
    if (active) {
      const uint4* p = w_base + static_cast<size_t>(ks) * 8u;
      pf0 = __ldg(p);
      pf1 = __ldg(p + static_cast<size_t>(k_u4) * 8u);
      pf2 = __ldg(p + static_cast<size_t>(k_u4) * 16u);
      pf3 = __ldg(p + static_cast<size_t>(k_u4) * 24u);
    }
  }

  __device__ __forceinline__ uint4 cvt16(uint4 v) const {
    if constexpr (IsBf16) {
      half2 h0, h1, h2, h3;
      wload::dequant_bf16_x8(v, h0, h1, h2, h3);
      return make_uint4(pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2),
                        pack_h2_u32(h3));
    } else {
      return v;
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/,
                                             int32_t /*tid*/,
                                             int32_t /*bk*/) const {
    if (active) {
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 0][off_even]) = cvt16(pf0);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 8][off_odd]) = cvt16(pf1);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 16][off_even]) = cvt16(pf2);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 24][off_odd]) = cvt16(pf3);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 0][off_even]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 8][off_odd]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 16][off_even]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 24][off_odd]) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<wload::Fp16Tag> : TileBRowMajor16Loader<false> {};

template <>
struct TileBLoader<wload::Bf16Tag> : TileBRowMajor16Loader<true> {};

}  // namespace onecat::sm70::dense_detail

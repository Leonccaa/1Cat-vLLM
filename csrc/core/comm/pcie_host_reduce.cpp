// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pure C++20 host L3-cache AVX2/F16C reduction for host-mapped PCIe AllReduce.
// Strictly bit-exact to csrc/core/comm/rs_ag_order.cuh (including -0.0 seeding and canonical
// NVIDIA qNaN 0x7FFFFFFF / 0x7FFF outputs across all finite, subnormal, Inf, and NaN patterns).

#include "comm/comm_internal.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace onecat::comm {

namespace {

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 14u;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = (mant == 0u) ? (sign | 0x7F800000u) : 0x7FFFFFFFu;
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

inline uint16_t f32_to_f16_rn(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return (mant != 0u) ? 0x7FFFu : static_cast<uint16_t>(sign | 0x7C00u);
  }
  const int32_t h_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (h_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (h_exp <= 0) {
    if (h_exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t full_m = mant | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - h_exp);
    const uint32_t h_mant = full_m >> shift;
    const uint32_t rem = full_m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t round_up = (rem > half) || (rem == half && (h_mant & 1u));
    return static_cast<uint16_t>(sign | (h_mant + round_up));
  }
  const uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  const uint32_t round_up = (rem > 0x1000u) || (rem == 0x1000u && (h_mant & 1u));
  const uint32_t combined = (static_cast<uint32_t>(h_exp) << 10) + h_mant + round_up;
  if (combined >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | combined);
}

inline float canonicalize_nan_f32(float v) noexcept {
  if (std::isnan(v)) {
    // NVIDIA Volta/Ampere FADD outputs canonical all-ones FP32 qNaN 0x7FFFFFFF.
    const uint32_t qnan = 0x7FFFFFFFu;
    float out = 0.0f;
    std::memcpy(&out, &qnan, 4);
    return out;
  }
  return v;
}

void reduce_scalar_fp16(const uint16_t* const* inputs, uint16_t* const* outputs,
                        int32_t num_outputs, int32_t world_size, size_t begin, size_t end,
                        size_t global_elem_base, size_t rank0_seeded) noexcept {
  for (size_t i = begin; i < end; ++i) {
    float acc = 0.0f;
    int32_t r = 0;
    if (global_elem_base + i < rank0_seeded) {
      acc = f16_to_f32(inputs[0][i]);
      r = 1;
    }
    for (; r < world_size; ++r) {
      acc += f16_to_f32(inputs[r][i]);
    }
    const uint16_t h = f32_to_f16_rn(canonicalize_nan_f32(acc));
    for (int32_t o = 0; o < num_outputs; ++o) outputs[o][i] = h;
  }
}

void reduce_scalar_fp32(const float* const* inputs, float* const* outputs,
                        int32_t num_outputs, int32_t world_size, size_t begin, size_t end,
                        size_t global_elem_base, size_t rank0_seeded) noexcept {
  for (size_t i = begin; i < end; ++i) {
    float acc = 0.0f;
    int32_t r = 0;
    if (global_elem_base + i < rank0_seeded) {
      acc = inputs[0][i];
      r = 1;
    }
    for (; r < world_size; ++r) {
      acc += inputs[r][i];
    }
    const float v = canonicalize_nan_f32(acc);
    for (int32_t o = 0; o < num_outputs; ++o) outputs[o][i] = v;
  }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))

inline bool cpu_has_avx2_f16c() noexcept {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
  }();
  return supported;
}

template <int32_t W, bool SEEDED, int32_t NOUT>
__attribute__((target("avx2,f16c"))) void reduce_avx2_fp16_span(
    const uint16_t* const* inputs, uint16_t* const* outputs, int32_t num_outputs,
    int32_t world_size, size_t begin, size_t end) noexcept {
  // NVIDIA PTX cvt.rn.f16.f32 outputs canonical FP16 qNaN 0x7FFF; converting 0x7FFFFFFF via
  // F16C vcvtps2ph produces 0x7FFF directly with zero extra vector instructions.
  const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 zero = _mm256_setzero_ps();
  const uint16_t* p0 = inputs[0];
  const uint16_t* p1 = (W >= 2 || world_size >= 2) ? inputs[1] : nullptr;
  const uint16_t* p2 = (W >= 4) ? inputs[2] : nullptr;
  const uint16_t* p3 = (W >= 4) ? inputs[3] : nullptr;
  uint16_t* const out0 = outputs[0];
  uint16_t* const out1 = (NOUT >= 2) ? outputs[1] : nullptr;

#define ONECAT_CVT_F16(ptr, idx) \
  _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>((ptr) + (idx))))
#define ONECAT_STORE_F16(acc, idx)                                                     \
  do {                                                                                 \
    const __m256 _nan = _mm256_cmp_ps((acc), (acc), _CMP_UNORD_Q);                     \
    const __m256 _fix = _mm256_blendv_ps((acc), qnan, _nan);                           \
    const __m128i _h8 = _mm256_cvtps_ph(_fix, _MM_FROUND_TO_NEAREST_INT);              \
    if constexpr (NOUT == 1) {                                                         \
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out0 + (idx)), _h8);                 \
    } else if constexpr (NOUT == 2) {                                                  \
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out0 + (idx)), _h8);                 \
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out1 + (idx)), _h8);                 \
    } else {                                                                           \
      for (int32_t _o = 0; _o < num_outputs; ++_o) {                                   \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(outputs[_o] + (idx)), _h8);        \
      }                                                                                \
    }                                                                                  \
  } while (0)

  size_t i = begin;
  for (; i + 16u <= end; i += 16u) {
    __m256 a0 = SEEDED ? ONECAT_CVT_F16(p0, i) : _mm256_add_ps(zero, ONECAT_CVT_F16(p0, i));
    __m256 a1 =
        SEEDED ? ONECAT_CVT_F16(p0, i + 8u) : _mm256_add_ps(zero, ONECAT_CVT_F16(p0, i + 8u));
    if constexpr (W == 2) {
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p1, i));
      a1 = _mm256_add_ps(a1, ONECAT_CVT_F16(p1, i + 8u));
    } else if constexpr (W == 4) {
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p1, i));
      a1 = _mm256_add_ps(a1, ONECAT_CVT_F16(p1, i + 8u));
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p2, i));
      a1 = _mm256_add_ps(a1, ONECAT_CVT_F16(p2, i + 8u));
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p3, i));
      a1 = _mm256_add_ps(a1, ONECAT_CVT_F16(p3, i + 8u));
    } else {
      for (int32_t r = 1; r < world_size; ++r) {
        a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(inputs[r], i));
        a1 = _mm256_add_ps(a1, ONECAT_CVT_F16(inputs[r], i + 8u));
      }
    }
    ONECAT_STORE_F16(a0, i);
    ONECAT_STORE_F16(a1, i + 8u);
  }
  for (; i + 8u <= end; i += 8u) {
    __m256 a0 = SEEDED ? ONECAT_CVT_F16(p0, i) : _mm256_add_ps(zero, ONECAT_CVT_F16(p0, i));
    if constexpr (W == 2) {
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p1, i));
    } else if constexpr (W == 4) {
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p1, i));
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p2, i));
      a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(p3, i));
    } else {
      for (int32_t r = 1; r < world_size; ++r) {
        a0 = _mm256_add_ps(a0, ONECAT_CVT_F16(inputs[r], i));
      }
    }
    ONECAT_STORE_F16(a0, i);
  }
#undef ONECAT_CVT_F16
#undef ONECAT_STORE_F16
}

template <int32_t W, bool SEEDED, int32_t NOUT>
__attribute__((target("avx2"))) void reduce_avx2_fp32_span(
    const float* const* inputs, float* const* outputs, int32_t num_outputs,
    int32_t world_size, size_t begin, size_t end) noexcept {
  // NVIDIA Volta/Ampere FADD outputs canonical all-ones FP32 qNaN 0x7FFFFFFF.
  const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 zero = _mm256_setzero_ps();
  const float* p0 = inputs[0];
  const float* p1 = (W >= 2 || world_size >= 2) ? inputs[1] : nullptr;
  const float* p2 = (W >= 4) ? inputs[2] : nullptr;
  const float* p3 = (W >= 4) ? inputs[3] : nullptr;
  float* const out0 = outputs[0];
  float* const out1 = (NOUT >= 2) ? outputs[1] : nullptr;

#define ONECAT_STORE_F32(acc, idx)                                        \
  do {                                                                    \
    const __m256 _nan = _mm256_cmp_ps((acc), (acc), _CMP_UNORD_Q);        \
    const __m256 _fix = _mm256_blendv_ps((acc), qnan, _nan);              \
    if constexpr (NOUT == 1) {                                            \
      _mm256_storeu_ps(out0 + (idx), _fix);                               \
    } else if constexpr (NOUT == 2) {                                     \
      _mm256_storeu_ps(out0 + (idx), _fix);                               \
      _mm256_storeu_ps(out1 + (idx), _fix);                               \
    } else {                                                              \
      for (int32_t _o = 0; _o < num_outputs; ++_o) {                      \
        _mm256_storeu_ps(outputs[_o] + (idx), _fix);                      \
      }                                                                   \
    }                                                                     \
  } while (0)

  size_t i = begin;
  for (; i + 16u <= end; i += 16u) {
    __m256 a0 = SEEDED ? _mm256_loadu_ps(p0 + i) : _mm256_add_ps(zero, _mm256_loadu_ps(p0 + i));
    __m256 a1 =
        SEEDED ? _mm256_loadu_ps(p0 + i + 8u) : _mm256_add_ps(zero, _mm256_loadu_ps(p0 + i + 8u));
    if constexpr (W == 2) {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p1 + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p1 + i + 8u));
    } else if constexpr (W == 4) {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p1 + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p1 + i + 8u));
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p2 + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p2 + i + 8u));
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p3 + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p3 + i + 8u));
    } else {
      for (int32_t r = 1; r < world_size; ++r) {
        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(inputs[r] + i));
        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(inputs[r] + i + 8u));
      }
    }
    ONECAT_STORE_F32(a0, i);
    ONECAT_STORE_F32(a1, i + 8u);
  }
  for (; i + 8u <= end; i += 8u) {
    __m256 a0 = SEEDED ? _mm256_loadu_ps(p0 + i) : _mm256_add_ps(zero, _mm256_loadu_ps(p0 + i));
    if constexpr (W == 2) {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p1 + i));
    } else if constexpr (W == 4) {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p1 + i));
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p2 + i));
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p3 + i));
    } else {
      for (int32_t r = 1; r < world_size; ++r) {
        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(inputs[r] + i));
      }
    }
    ONECAT_STORE_F32(a0, i);
  }
#undef ONECAT_STORE_F32
}

template <bool SEEDED>
void dispatch_avx2_fp16(const uint16_t* const* inputs, uint16_t* const* outputs,
                        int32_t num_outputs, int32_t world_size, size_t begin,
                        size_t end) noexcept {
  if (num_outputs == 1) {
    if (world_size == 4) reduce_avx2_fp16_span<4, SEEDED, 1>(inputs, outputs, 1, 4, begin, end);
    else if (world_size == 2) reduce_avx2_fp16_span<2, SEEDED, 1>(inputs, outputs, 1, 2, begin, end);
    else reduce_avx2_fp16_span<0, SEEDED, 1>(inputs, outputs, 1, world_size, begin, end);
  } else if (num_outputs == 2) {
    if (world_size == 4) reduce_avx2_fp16_span<4, SEEDED, 2>(inputs, outputs, 2, 4, begin, end);
    else if (world_size == 2) reduce_avx2_fp16_span<2, SEEDED, 2>(inputs, outputs, 2, 2, begin, end);
    else reduce_avx2_fp16_span<0, SEEDED, 2>(inputs, outputs, 2, world_size, begin, end);
  } else {
    reduce_avx2_fp16_span<0, SEEDED, 0>(inputs, outputs, num_outputs, world_size, begin, end);
  }
}

template <bool SEEDED>
void dispatch_avx2_fp32(const float* const* inputs, float* const* outputs,
                        int32_t num_outputs, int32_t world_size, size_t begin,
                        size_t end) noexcept {
  if (num_outputs == 1) {
    if (world_size == 4) reduce_avx2_fp32_span<4, SEEDED, 1>(inputs, outputs, 1, 4, begin, end);
    else if (world_size == 2) reduce_avx2_fp32_span<2, SEEDED, 1>(inputs, outputs, 1, 2, begin, end);
    else reduce_avx2_fp32_span<0, SEEDED, 1>(inputs, outputs, 1, world_size, begin, end);
  } else if (num_outputs == 2) {
    if (world_size == 4) reduce_avx2_fp32_span<4, SEEDED, 2>(inputs, outputs, 2, 4, begin, end);
    else if (world_size == 2) reduce_avx2_fp32_span<2, SEEDED, 2>(inputs, outputs, 2, 2, begin, end);
    else reduce_avx2_fp32_span<0, SEEDED, 2>(inputs, outputs, 2, world_size, begin, end);
  } else {
    reduce_avx2_fp32_span<0, SEEDED, 0>(inputs, outputs, num_outputs, world_size, begin, end);
  }
}

#endif  // x86_64 GCC/Clang

}  // namespace

void host_reduce_chunk_fp16(const uint16_t* const* inputs, uint16_t* const* outputs,
                            int32_t num_outputs, int32_t world_size, size_t stripe_begin,
                            size_t stripe_count, size_t global_elem_base,
                            size_t rank0_seeded) {
  const size_t stripe_end = stripe_begin + stripe_count;
  if (stripe_count == 0 || num_outputs <= 0) return;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (cpu_has_avx2_f16c() && stripe_count >= 8u) {
    size_t split = stripe_begin;
    if (rank0_seeded > global_elem_base + stripe_begin) {
      const size_t rem_seeded = rank0_seeded - (global_elem_base + stripe_begin);
      split = stripe_begin + (rem_seeded < stripe_count ? rem_seeded : stripe_count);
    }
    const size_t seeded_vec_end = stripe_begin + ((split - stripe_begin) & ~size_t{7});
    if (seeded_vec_end > stripe_begin) {
      dispatch_avx2_fp16<true>(inputs, outputs, num_outputs, world_size, stripe_begin,
                               seeded_vec_end);
    }
    if (seeded_vec_end < split) {
      reduce_scalar_fp16(inputs, outputs, num_outputs, world_size, seeded_vec_end, split,
                         global_elem_base, rank0_seeded);
    }
    const size_t unseeded_vec_end = split + ((stripe_end - split) & ~size_t{7});
    if (unseeded_vec_end > split) {
      dispatch_avx2_fp16<false>(inputs, outputs, num_outputs, world_size, split, unseeded_vec_end);
    }
    if (unseeded_vec_end < stripe_end) {
      reduce_scalar_fp16(inputs, outputs, num_outputs, world_size, unseeded_vec_end, stripe_end,
                         global_elem_base, rank0_seeded);
    }
    return;
  }
#endif

  reduce_scalar_fp16(inputs, outputs, num_outputs, world_size, stripe_begin, stripe_end,
                     global_elem_base, rank0_seeded);
}

void host_reduce_chunk_fp32(const float* const* inputs, float* const* outputs,
                            int32_t num_outputs, int32_t world_size, size_t stripe_begin,
                            size_t stripe_count, size_t global_elem_base,
                            size_t rank0_seeded) {
  const size_t stripe_end = stripe_begin + stripe_count;
  if (stripe_count == 0 || num_outputs <= 0) return;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (cpu_has_avx2_f16c() && stripe_count >= 8u) {
    size_t split = stripe_begin;
    if (rank0_seeded > global_elem_base + stripe_begin) {
      const size_t rem_seeded = rank0_seeded - (global_elem_base + stripe_begin);
      split = stripe_begin + (rem_seeded < stripe_count ? rem_seeded : stripe_count);
    }
    const size_t seeded_vec_end = stripe_begin + ((split - stripe_begin) & ~size_t{7});
    if (seeded_vec_end > stripe_begin) {
      dispatch_avx2_fp32<true>(inputs, outputs, num_outputs, world_size, stripe_begin,
                               seeded_vec_end);
    }
    if (seeded_vec_end < split) {
      reduce_scalar_fp32(inputs, outputs, num_outputs, world_size, seeded_vec_end, split,
                         global_elem_base, rank0_seeded);
    }
    const size_t unseeded_vec_end = split + ((stripe_end - split) & ~size_t{7});
    if (unseeded_vec_end > split) {
      dispatch_avx2_fp32<false>(inputs, outputs, num_outputs, world_size, split, unseeded_vec_end);
    }
    if (unseeded_vec_end < stripe_end) {
      reduce_scalar_fp32(inputs, outputs, num_outputs, world_size, unseeded_vec_end, stripe_end,
                         global_elem_base, rank0_seeded);
    }
    return;
  }
#endif

  reduce_scalar_fp32(inputs, outputs, num_outputs, world_size, stripe_begin, stripe_end,
                     global_elem_base, rank0_seeded);
}

}  // namespace onecat::comm

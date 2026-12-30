// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — host reference of the INT8 MLA indexer scorer (`onecat_attn_mla_index_score_int8_dcp`)
// for `test_mla_index_score`.
//
// The reference reads exactly the FP16 key values the kernels build (`dequant_i8x8_fast`: the scale
// is rounded to FP16, the product to FP16; scales outside [1e-4, 511.75] take the exact variant) and
// sums in double, so the only difference to a kernel is the order and precision of its FP32
// accumulation. STRICT HYGIENE: no Torch, no getenv.
#pragma once

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace mla_ref {

constexpr int kDim = 128;

inline float round_half(float x) { return __half2float(__float2half_rn(x)); }

// FP16 value of one INT8 code the scorer kernels use.
inline float dequant(int8_t code, float scale) {
  const float magnitude = std::fabs(scale);
  if (magnitude >= 1e-4f && magnitude <= 511.75f) {
    return round_half(static_cast<float>(code) * round_half(scale));
  }
  return round_half(static_cast<float>(code) * scale);
}

// One pool/key row [128] dequantised from its codes and the two per-64 scales.
inline void dequant_row(const int8_t* codes, const float* scales, float* out) {
  for (int d = 0; d < kDim; ++d) out[d] = dequant(codes[d], scales[d >> 6]);
}

// sum_h w[h] * relu(q[h] . key) over `heads` heads; q is [heads][128], w [heads] (both already
// gathered from whatever layout the kernel reads). `magnitude` receives
// sum_h |w[h]| * sum_d |q[h][d] * key[d]|, the scale an FP32 accumulation error has to be measured
// against (a dot product that cancels is as inexact as its terms are large, not as its sum).
inline double score_key(const float* q, const float* w, int heads, const float* key,
                        double* magnitude) {
  double total = 0.0, mag = 0.0;
  for (int h = 0; h < heads; ++h) {
    double dot = 0.0, abs_dot = 0.0;  // FP16 x FP16 products are exact in FP32; summed in double
    for (int d = 0; d < kDim; ++d) {
      const double product = static_cast<double>(q[h * kDim + d]) * key[d];
      dot += product;
      abs_dot += std::fabs(product);
    }
    total += static_cast<double>(w[h]) * std::max(dot, 0.0);
    mag += std::fabs(static_cast<double>(w[h])) * abs_dot;
  }
  if (magnitude != nullptr) *magnitude = mag;
  return total;
}

// Splits [0, count) over the hardware threads (at most `max_threads`).
template <typename Fn>
void parallel_for(int count, int max_threads, Fn&& fn) {
  const int threads = std::max(1, std::min<int>(max_threads, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (int i = t; i < count; i += threads) fn(i);
    });
  }
  for (auto& th : pool) th.join();
}

}  // namespace mla_ref

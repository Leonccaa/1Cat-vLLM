// SPDX-License-Identifier: Apache-2.0
// Contributed by Peuqui. License header updated by 1CatAI. See NOTICE.
// onecat_spec_silu_mul_sm70: the vec8 fast path (16-byte aligned buffers, n_cols a multiple of 8 and
// at most 2048) and the general path (any other buffer) must produce the same bits and the same row
// scale for every row, including rows with infinite values.

#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);           \
      std::fprintf(stderr, __VA_ARGS__);                                   \
      std::fprintf(stderr, "\n");                                          \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

constexpr int32_t kNCols = 2000;  // multiple of 8, at most 2048: the vec8 shape
constexpr float kInf = std::numeric_limits<float>::infinity();

enum Row { kFinite, kAllNegInf, kGateNegInf, kAllPosInf, kMixedInf, kLargeFinite, kRowCount };

uint16_t half_bits(__half h) {
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

// gate_up row layout: [gate (n_cols) | up (n_cols)]
std::vector<__half> make_input() {
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 2.0f);
  std::vector<__half> data(static_cast<size_t>(kRowCount) * 2 * kNCols);
  for (int row = 0; row < kRowCount; ++row) {
    __half* gate = data.data() + static_cast<size_t>(row) * 2 * kNCols;
    __half* up = gate + kNCols;
    for (int c = 0; c < kNCols; ++c) {
      const float scale = (row == kLargeFinite) ? 60.0f : 1.0f;
      gate[c] = __float2half_rn(dist(rng) * scale);
      up[c] = __float2half_rn(dist(rng) * scale);
    }
    if (row == kAllNegInf) {
      for (int c = 0; c < kNCols; ++c) {
        gate[c] = __float2half_rn(-kInf);
        up[c] = __float2half_rn(-kInf);
      }
    } else if (row == kGateNegInf) {
      for (int c = 0; c < kNCols; ++c) gate[c] = __float2half_rn(-kInf);
    } else if (row == kAllPosInf) {
      for (int c = 0; c < kNCols; ++c) {
        gate[c] = __float2half_rn(2.0f);
        up[c] = __float2half_rn(kInf);
      }
    } else if (row == kMixedInf) {
      gate[3] = __float2half_rn(kInf);
      up[3] = __float2half_rn(1.0f);
      gate[11] = __float2half_rn(-kInf);
      up[11] = __float2half_rn(-kInf);
      up[1500] = __float2half_rn(kInf);
    }
  }
  return data;
}

struct Result {
  std::vector<uint16_t> out;
  std::vector<uint32_t> scale_bits;
};

// Runs the op with the input placed `offset_halves` halves past a 16-byte aligned base; an offset of
// 1 misaligns both buffers and selects the general path.
bool run(OnecatStream stream, const std::vector<__half>& input, int offset_halves, Result* result) {
  const size_t in_halves = input.size();
  const size_t out_halves = static_cast<size_t>(kRowCount) * kNCols;
  __half *d_in = nullptr, *d_out = nullptr;
  float* d_scale = nullptr;
  if (cudaMalloc(&d_in, (in_halves + 8) * sizeof(__half)) != cudaSuccess ||
      cudaMalloc(&d_out, (out_halves + 8) * sizeof(__half)) != cudaSuccess ||
      cudaMalloc(&d_scale, kRowCount * sizeof(float)) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaMalloc\n");
    ++g_failures;
    return false;
  }
  cudaMemcpy(d_in + offset_halves, input.data(), in_halves * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemset(d_out, 0, (out_halves + 8) * sizeof(__half));
  const size_t scratch_bytes = onecat_spec_silu_mul_scratch_bytes(kRowCount, kNCols);
  void* d_scratch = nullptr;
  if (cudaMalloc(&d_scratch, scratch_bytes) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaMalloc scratch\n");
    ++g_failures;
    return false;
  }
  // The upload and the memset above run on the default stream and may still be in flight; the
  // non-blocking session stream does not wait for them.
  CHECK(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize");
  const OnecatStatus status = onecat_spec_silu_mul_sm70(d_in + offset_halves, d_out + offset_halves,
                                                        d_scale, d_scratch, scratch_bytes, kRowCount,
                                                        kNCols, 1.0f, stream);
  const OnecatStatus sync = onecat_stream_sync(stream);
  CHECK(status == ONECAT_OK && sync == ONECAT_OK, "onecat_spec_silu_mul_sm70 failed: %s",
        onecat_last_error());
  std::vector<__half> out(out_halves);
  std::vector<float> scales(kRowCount);
  cudaMemcpy(out.data(), d_out + offset_halves, out_halves * sizeof(__half), cudaMemcpyDeviceToHost);
  cudaMemcpy(scales.data(), d_scale, kRowCount * sizeof(float), cudaMemcpyDeviceToHost);
  for (const __half h : out) result->out.push_back(half_bits(h));
  for (const float s : scales) {
    uint32_t bits = 0;
    std::memcpy(&bits, &s, sizeof(bits));
    result->scale_bits.push_back(bits);
  }
  cudaFree(d_in);
  cudaFree(d_out);
  cudaFree(d_scale);
  cudaFree(d_scratch);
  return status == ONECAT_OK && sync == ONECAT_OK;
}

float bits_to_float(uint32_t bits) {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

const char* row_name(int row) {
  static const char* const names[] = {"finite", "all -inf", "gate -inf", "all +inf", "mixed inf", "large finite"};
  return names[row];
}

}  // namespace

int main() {
  int32_t device_count = 0;
  if (onecat_device_count(&device_count) != ONECAT_OK || device_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_dflash2_silu_rows.\n");
    return 0;
  }
  OnecatSession session = nullptr;
  if (onecat_session_create(0, &session) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(session);
  const std::vector<__half> input = make_input();
  Result fast, general;
  if (run(stream, input, 0, &fast) && run(stream, input, 1, &general)) {
    for (int row = 0; row < kRowCount; ++row) {
      const float fast_scale = bits_to_float(fast.scale_bits[row]);
      const float general_scale = bits_to_float(general.scale_bits[row]);
      CHECK(fast.scale_bits[row] == general.scale_bits[row],
            "row scale of the %s row differs: vec8 %g, general %g", row_name(row), fast_scale,
            general_scale);
      size_t mismatches = 0;
      for (int c = 0; c < kNCols; ++c) {
        const size_t i = static_cast<size_t>(row) * kNCols + c;
        mismatches += fast.out[i] != general.out[i];
      }
      CHECK(mismatches == 0, "%zu of %d outputs of the %s row differ between vec8 and general", mismatches,
            kNCols, row_name(row));
      std::printf("row %-12s scale vec8 %g general %g\n", row_name(row), fast_scale, general_scale);
    }
  }
  onecat_session_destroy(session);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_dflash2_silu_rows: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_dflash2_silu_rows: PASS\n");
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// onecat_spec_silu_mul_sm70 picks one of five variants by rows, columns, alignment and the SM count
// of the device (dflash2_silu_dispatch.hpp). Every variant, the library entry and the one-CTA-per-row
// reference must produce the same output bits and the same row scales, on shapes beside every
// threshold of the choice, on columns that are no multiple of 8, on rows with infinite values and
// NaNs, on zero rows, and with two streams on one device running
// the same wide shape with their own scratch at the same time.

#include "dflash2_silu_reference.cuh"
#include "kernels/norm_quant/dflash2_silu_dispatch.hpp"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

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

using onecat::sm70::SiluMulVariant;
using onecat::sm70::silu_variant_name;

int g_failures = 0;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kGateUpScale = 32.0f;
constexpr SiluMulVariant kAllVariants[] = {
    SiluMulVariant::kVec8, SiluMulVariant::kRowRegisters, SiluMulVariant::kRowSharedVec8,
    SiluMulVariant::kRowReread, SiluMulVariant::kChunked};


// Input rows: every 5th row holds infinite values (all -inf, a +inf up value, a gate of -inf), every
// 5th a NaN up value, the others normal values with a few large ones, so that the row scale is above 1 for some of them.
std::vector<__half> make_input(int rows, int n_cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 2.0f);
  std::vector<__half> data(static_cast<size_t>(rows) * 2 * n_cols);
  for (int row = 0; row < rows; ++row) {
    __half* gate = data.data() + static_cast<size_t>(row) * 2 * n_cols;
    __half* up = gate + n_cols;
    const float magnitude = (row % 3 == 2) ? 60.0f : 1.0f;
    for (int c = 0; c < n_cols; ++c) {
      gate[c] = __float2half_rn(dist(rng) * magnitude);
      up[c] = __float2half_rn(dist(rng) * magnitude);
    }
    switch (row % 5) {
      case 1:
        for (int c = 0; c < n_cols; ++c) up[c] = __float2half_rn(-kInf);
        break;
      case 2:
        up[n_cols - 1] = __float2half_rn(kInf);
        gate[n_cols - 1] = __float2half_rn(2.0f);
        break;
      case 3:
        gate[n_cols / 2] = __float2half_rn(-kInf);
        break;
      case 4:
        up[n_cols / 3] = __float2half_rn(kNan);
        break;
      default:
        break;
    }
  }
  return data;
}

struct Output {
  std::vector<uint16_t> values;
  std::vector<uint32_t> scale_bits;
};

// Device buffers of one stream; `misalign_halves` = 1 moves both buffers off a 16 byte boundary.
struct Slot {
  __half* in_base = nullptr;
  __half* out_base = nullptr;
  float* scales = nullptr;
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
  int rows = 0, n_cols = 0, misalign_halves = 0;
  const __half* in() const { return in_base + misalign_halves; }
  __half* out() const { return out_base + misalign_halves; }
};

Slot make_slot(const std::vector<__half>& input, int rows, int n_cols, int misalign_halves) {
  Slot s;
  s.rows = rows;
  s.n_cols = n_cols;
  s.misalign_halves = misalign_halves;
  s.scratch_bytes = onecat_spec_silu_mul_scratch_bytes(rows, n_cols);
  const size_t out_halves = static_cast<size_t>(rows) * n_cols;
  const bool ok =
      cudaMalloc(&s.in_base, (input.size() + 8) * sizeof(__half)) == cudaSuccess &&
      cudaMalloc(&s.out_base, (out_halves + 8) * sizeof(__half)) == cudaSuccess &&
      cudaMalloc(&s.scales, rows * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&s.scratch, s.scratch_bytes + 4) == cudaSuccess;
  CHECK(ok, "cudaMalloc");
  cudaMemcpy(s.in_base + misalign_halves, input.data(), input.size() * sizeof(__half),
             cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();
  return s;
}

void free_slot(Slot& s) {
  cudaFree(s.in_base);
  cudaFree(s.out_base);
  cudaFree(s.scales);
  cudaFree(s.scratch);
}

Output read_output(const Slot& s) {
  const size_t n = static_cast<size_t>(s.rows) * s.n_cols;
  std::vector<__half> out(n);
  std::vector<float> scales(s.rows);
  cudaMemcpy(out.data(), s.out(), n * sizeof(__half), cudaMemcpyDeviceToHost);
  cudaMemcpy(scales.data(), s.scales, s.rows * sizeof(float), cudaMemcpyDeviceToHost);
  Output result;
  for (const __half h : out) {
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    result.values.push_back(bits);
  }
  for (const float f : scales) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    result.scale_bits.push_back(bits);
  }
  return result;
}

void clear_output(const Slot& s) {
  cudaMemset(s.out_base, 0xAB, (static_cast<size_t>(s.rows) * s.n_cols + 8) * sizeof(__half));
  cudaMemset(s.scales, 0xAB, s.rows * sizeof(float));
  // The library streams do not synchronize with the default stream the memsets run on.
  cudaDeviceSynchronize();
}

size_t count_differences(const Output& a, const Output& b) {
  size_t bad = 0;
  size_t first_value = a.values.size(), first_scale = a.scale_bits.size();
  for (size_t i = 0; i < a.values.size(); ++i) {
    if (a.values[i] != b.values[i] && ++bad && first_value == a.values.size()) first_value = i;
  }
  for (size_t i = 0; i < a.scale_bits.size(); ++i) {
    if (a.scale_bits[i] != b.scale_bits[i] && ++bad && first_scale == a.scale_bits.size()) {
      first_scale = i;
    }
  }
  if (first_value < a.values.size()) {
    std::fprintf(stderr, "  first differing value at %zu: %04x vs %04x\n", first_value,
                 a.values[first_value], b.values[first_value]);
  }
  if (first_scale < a.scale_bits.size()) {
    std::fprintf(stderr, "  first differing row scale at row %zu: %08x vs %08x\n", first_scale,
                 a.scale_bits[first_scale], b.scale_bits[first_scale]);
  }
  return bad;
}

void check_shape(OnecatStream stream, int32_t sm_count, int rows, int n_cols, bool aligned) {
  const std::vector<__half> input = make_input(rows, n_cols, 11u + rows + n_cols);
  Slot s = make_slot(input, rows, n_cols, aligned ? 0 : 1);
  const bool vec8_aligned = onecat::sm70::silu_vec8_aligned(s.in(), s.out(), n_cols);
  CHECK(vec8_aligned == (aligned && n_cols % 8 == 0), "%d x %d: test buffers have the wrong alignment",
        rows, n_cols);

  clear_output(s);
  CHECK(dflash2_silu_reference::launch(s.in(), s.out(), s.scales, rows, n_cols, kGateUpScale,
                                       stream) == ONECAT_OK,
        "reference: %s", onecat_last_error());
  CHECK(onecat_stream_sync(stream) == ONECAT_OK, "sync: %s", onecat_last_error());
  const cudaError_t reference_error = cudaDeviceSynchronize();
  CHECK(reference_error == cudaSuccess, "reference %d x %d: %s", rows, n_cols,
        cudaGetErrorString(reference_error));
  const Output reference = read_output(s);

  clear_output(s);
  CHECK(onecat_spec_silu_mul_sm70(s.in(), s.out(), s.scales, s.scratch, s.scratch_bytes, rows,
                                  n_cols, kGateUpScale, stream) == ONECAT_OK,
        "library entry %d x %d: %s", rows, n_cols, onecat_last_error());
  CHECK(onecat_stream_sync(stream) == ONECAT_OK, "sync: %s", onecat_last_error());
  const size_t bad_entry = count_differences(reference, read_output(s));
  const SiluMulVariant picked =
      onecat::sm70::select_silu_mul_variant(rows, n_cols, sm_count, vec8_aligned);
  CHECK(bad_entry == 0, "%d x %d %s (%s): %zu bits differ from the reference", rows, n_cols,
        aligned ? "aligned" : "unaligned", silu_variant_name(picked), bad_entry);

  for (const SiluMulVariant variant : kAllVariants) {
    if (!onecat::sm70::silu_variant_applies(variant, n_cols, vec8_aligned)) continue;
    clear_output(s);
    CHECK(onecat::sm70::dflash2_silu_mul_launch(variant, s.in(), s.out(), s.scales, s.scratch,
                                                rows, n_cols, kGateUpScale, stream) == ONECAT_OK,
          "%s %d x %d: %s", silu_variant_name(variant), rows, n_cols, onecat_last_error());
    CHECK(onecat_stream_sync(stream) == ONECAT_OK, "sync: %s", onecat_last_error());
    const size_t bad = count_differences(reference, read_output(s));
    CHECK(bad == 0, "%s %d x %d %s: %zu bits differ from the reference", silu_variant_name(variant),
          rows, n_cols, aligned ? "aligned" : "unaligned", bad);
  }
  std::printf("[silu] %5d x %-6d %-9s picks %-15s %zu differing bits\n", rows, n_cols,
              aligned ? "aligned" : "unaligned", silu_variant_name(picked), bad_entry);
  free_slot(s);
}

// The choice of the variant must follow the thresholds by name: both sides of each.
void check_selection(int32_t sm_count) {
  using namespace onecat::sm70;
  CHECK(select_silu_mul_variant(8, 2048, sm_count, true) == SiluMulVariant::kVec8, "2048 aligned");
  CHECK(select_silu_mul_variant(8, 2048, sm_count, false) == SiluMulVariant::kRowRegisters,
        "2048 unaligned");
  CHECK(select_silu_mul_variant(sm_count * 8, kSiluSharedMaxCols, sm_count, true) ==
            SiluMulVariant::kRowSharedVec8,
        "widest row of the shared variant");
  CHECK(select_silu_mul_variant(sm_count * 8, kSiluSharedMaxCols + 8, sm_count, true) ==
            SiluMulVariant::kRowReread,
        "one step wider than shared memory holds");
  CHECK(select_silu_mul_variant(1, 12288, sm_count, true) == SiluMulVariant::kChunked,
        "one wide row fills the GPU only chunked");
  CHECK(select_silu_mul_variant(sm_count * 8, 12288, sm_count, true) ==
            SiluMulVariant::kRowSharedVec8,
        "many wide rows need no chunks");
}

// Two streams of one session on one device run the same wide shape at the same time, each with its
// own scratch: the chunked variant keeps no global state, so both must equal the reference.
void check_concurrent_streams(OnecatSession session, OnecatStream stream, int rows, int n_cols) {
  OnecatStream other = nullptr;
  CHECK(onecat_stream_create(session, 0, &other) == ONECAT_OK, "stream create: %s",
        onecat_last_error());
  const std::vector<__half> in_a = make_input(rows, n_cols, 101u);
  const std::vector<__half> in_b = make_input(rows, n_cols, 202u);
  Slot a = make_slot(in_a, rows, n_cols, 0), b = make_slot(in_b, rows, n_cols, 0);
  Slot ref_a = make_slot(in_a, rows, n_cols, 0), ref_b = make_slot(in_b, rows, n_cols, 0);
  for (Slot* s : {&a, &b, &ref_a, &ref_b}) clear_output(*s);
  CHECK(dflash2_silu_reference::launch(ref_a.in(), ref_a.out(), ref_a.scales, rows, n_cols,
                                       kGateUpScale, stream) == ONECAT_OK, "reference a");
  CHECK(dflash2_silu_reference::launch(ref_b.in(), ref_b.out(), ref_b.scales, rows, n_cols,
                                       kGateUpScale, stream) == ONECAT_OK, "reference b");
  CHECK(onecat_stream_sync(stream) == ONECAT_OK, "sync reference");
  constexpr int kRepeats = 50;
  for (int i = 0; i < kRepeats; ++i) {
    CHECK(onecat_spec_silu_mul_sm70(a.in(), a.out(), a.scales, a.scratch, a.scratch_bytes, rows,
                                    n_cols, kGateUpScale, stream) == ONECAT_OK, "stream a");
    CHECK(onecat_spec_silu_mul_sm70(b.in(), b.out(), b.scales, b.scratch, b.scratch_bytes, rows,
                                    n_cols, kGateUpScale, other) == ONECAT_OK, "stream b");
  }
  CHECK(onecat_stream_sync(stream) == ONECAT_OK && onecat_stream_sync(other) == ONECAT_OK,
        "sync: %s", onecat_last_error());
  const size_t bad_a = count_differences(read_output(ref_a), read_output(a));
  const size_t bad_b = count_differences(read_output(ref_b), read_output(b));
  CHECK(bad_a == 0 && bad_b == 0, "two streams: %zu and %zu differing bits", bad_a, bad_b);
  std::printf("[silu] two streams, %d x %d, %d repeats: %zu and %zu differing bits\n", rows, n_cols,
              kRepeats, bad_a, bad_b);
  for (Slot* s : {&a, &b, &ref_a, &ref_b}) free_slot(*s);
  onecat_stream_destroy(other);
}

void check_argument_errors(OnecatStream stream) {
  const std::vector<__half> input = make_input(4, 12288, 5u);
  Slot s = make_slot(input, 4, 12288, 0);
  CHECK(onecat_spec_silu_mul_sm70(s.in(), s.out(), s.scales, s.scratch, s.scratch_bytes - 4, 4,
                                  12288, kGateUpScale, stream) == ONECAT_ERR_INVALID_ARG,
        "scratch below onecat_spec_silu_mul_scratch_bytes is refused");
  CHECK(onecat_spec_silu_mul_sm70(s.in(), s.out(), s.scales, nullptr, 0, 4, 12288, kGateUpScale,
                                  stream) == ONECAT_ERR_INVALID_ARG,
        "a null scratch is refused");
  CHECK(onecat_spec_silu_mul_scratch_bytes(0, 12288) == 0, "an empty shape needs no scratch");
  CHECK(onecat_spec_silu_mul_sm70(nullptr, nullptr, nullptr, nullptr, 0, 0, 12288, kGateUpScale,
                                  stream) == ONECAT_OK,
        "zero rows is an empty launch (as on main)");
  free_slot(s);
}

}  // namespace

int main() {
  int32_t device_count = 0;
  if (onecat_device_count(&device_count) != ONECAT_OK || device_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_dflash2_silu_variants.\n");
    return 0;
  }
  OnecatSession session = nullptr;
  if (onecat_session_create(0, &session) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(session);
  int32_t sm_count = 0;
  if (onecat::detail::device_sm_count(0, &sm_count) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] device_sm_count: %s\n", onecat_last_error());
    return 1;
  }
  check_selection(sm_count);
  struct Shape {
    int rows, n_cols;
  };
  // Beside every threshold of the choice: the register limit (2048), the shared-memory limit
  // (24544), the chunk size (1024, 8192), and rows below and above one wave of the device.
  const Shape shapes[] = {{1, 512},     {8, 2048},     {7, 2056},    {33, 2056},   {3, 4096},
                          {1, 12288},   {7, 12288},    {24, 12288},  {sm_count, 12288},
                          {sm_count * 4, 12288},       {3, 24544},   {5, 24552},   {2, 40000},
                          {sm_count + 3, 17408},       {64, 8192},   {9, 1000},
                          // Columns that are no multiple of 8: the register, re-read and chunked
                          // kernels on rows the vector kernels cannot take.
                          {3, 2049},    {5, 12290},    {2, 40003},   {9, 1001}};
  for (const Shape& shape : shapes) {
    check_shape(stream, sm_count, shape.rows, shape.n_cols, true);
    check_shape(stream, sm_count, shape.rows, shape.n_cols, false);
  }
  check_concurrent_streams(session, stream, 7, 12288);
  check_concurrent_streams(session, stream, 24, 17408);
  check_argument_errors(stream);
  onecat_session_destroy(session);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_dflash2_silu_variants: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_dflash2_silu_variants: PASS\n");
  return 0;
}

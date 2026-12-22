// SPDX-License-Identifier: Apache-2.0
// Variant choice of the DFlash2 SwiGLU (`onecat_spec_silu_mul_sm70`), the single place that knows
// the thresholds. Plain C++ (no CUDA), so tests and the benchmark use the same selector as the
// library and place their shapes at the thresholds by name instead of by copied numbers.
//
// All variants produce the same bits (value and row scale); they differ only in how the work is
// spread over the GPU. The choice is a pick between equivalent implementations, not a fallback.
#pragma once

#include "onecat/types.h"

#include <cstddef>
#include <cstdint>

namespace onecat::sm70 {

constexpr int kSiluThreads = 256;       // threads per CTA, every variant
constexpr int kSiluChunk = 1024;        // columns per CTA of the chunked variant
constexpr int kSiluRegisterCols = 2048; // widest row the register variant keeps in registers
// Widest row whose y fits the 48 KiB static + dynamic shared memory limit as bf16 bit patterns
// (the kernels keep 64 bytes of static shared memory), a multiple of 8 for the vec8 variant.
constexpr int kSiluSharedMaxCols = (48 * 1024 - 64) / static_cast<int>(sizeof(uint16_t));

constexpr int32_t silu_num_chunks(int32_t n_cols) {
  return (n_cols + kSiluChunk - 1) / kSiluChunk;
}

enum class SiluMulVariant {
  kVec8,          // n_cols <= 2048, multiple of 8, 16 byte aligned buffers: one CTA per row, vector loads
  kRowRegisters,  // n_cols <= 2048: one CTA per row, one launch, row kept in registers
  kRowSharedVec8, // wide aligned row, one CTA per row, one launch, y in shared memory, 16 byte accesses
  kRowReread,     // wider than shared memory: one CTA per row, y recomputed in the second pass
  kChunked,       // row split over CTAs, two launches, chunk maxima in the caller's scratch
};

constexpr const char* silu_variant_name(SiluMulVariant variant) {
  switch (variant) {
    case SiluMulVariant::kVec8: return "vec8";
    case SiluMulVariant::kRowRegisters: return "row-registers";
    case SiluMulVariant::kRowSharedVec8: return "row-shared-vec8";
    case SiluMulVariant::kRowReread: return "row-reread";
    case SiluMulVariant::kChunked: return "chunked";
  }
  return "?";
}

// When the two-launch chunked variant beats one CTA per row. A row variant needs about the same
// time for any number of rows up to the SM count (one CTA per SM, latency bound, growing with
// n_cols) and then grows with the rows; the chunked variant has a floor of two launches
// (6 to 7 us) and grows with rows * n_cols. Chunked wins when
//   n_cols >= min_cols  and  rows * cols_per_sm_row < sm_count * n_cols
//   and  rows < max_rows_per_sm * sm_count.
// The constants are fitted to `bench_dflash2_silu_mul <device> sweep` and `sweep-unaligned` on a
// V100 (80 SMs). The rule is stated per SM, but no other SM count has been measured; run both
// sweeps again when a kernel of this file changes. Their last line reports the slowest shape
// against the previous kernel with one CTA per row.
struct SiluChunkedRule {
  int32_t min_cols;
  int32_t cols_per_sm_row;
  int32_t max_rows_per_sm;
};
// Against kRowSharedVec8 (fast: chunked wins only for few rows of wide rows; 12288
// columns: up to 27 rows on 80 SMs; the rows per SM cap never applies).
constexpr SiluChunkedRule kSiluChunkedVsSharedVec8 = {8192, 36000, 1};
// Against kRowReread (unaligned or very wide rows, as slow as the previous kernel): chunked wins
// up to a few rows per SM; from 5 rows per SM on its second pass over the input costs more than
// the idle SMs it saves.
constexpr SiluChunkedRule kSiluChunkedVsReread = {2560, 5000, 5};

constexpr bool silu_chunked_wins(const SiluChunkedRule& rule, int32_t rows, int32_t n_cols,
                                 int32_t sm_count) {
  return n_cols >= rule.min_cols &&
         static_cast<int64_t>(rows) * rule.cols_per_sm_row <
             static_cast<int64_t>(sm_count) * n_cols &&
         rows < rule.max_rows_per_sm * sm_count;
}

// n_cols is a multiple of 8 and gate_up and out are 16 byte aligned (the vec8 loads and stores).
inline bool silu_vec8_aligned(const void* gate_up, const void* out, int32_t n_cols) {
  return (n_cols & 7) == 0 && (reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u &&
         (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
}

// `vec8_aligned`: see `silu_vec8_aligned`.
// `sm_count`: multiprocessors of the device the launch runs on (not device 0).
constexpr SiluMulVariant select_silu_mul_variant(int32_t rows, int32_t n_cols, int32_t sm_count,
                                                 bool vec8_aligned) {
  if (n_cols <= kSiluRegisterCols) {
    return vec8_aligned ? SiluMulVariant::kVec8 : SiluMulVariant::kRowRegisters;
  }
  const bool shared_vec8 = vec8_aligned && n_cols <= kSiluSharedMaxCols;
  const SiluChunkedRule& rule = shared_vec8 ? kSiluChunkedVsSharedVec8 : kSiluChunkedVsReread;
  if (silu_chunked_wins(rule, rows, n_cols, sm_count)) {
    return SiluMulVariant::kChunked;
  }
  return shared_vec8 ? SiluMulVariant::kRowSharedVec8 : SiluMulVariant::kRowReread;
}

// Launches `variant` on `stream`, the current device being the stream's (valid arguments, scratch
// large enough for the chunked variant: those checks belong to `onecat_spec_silu_mul_sm70`).
// Returns ONECAT_ERR_UNSUPPORTED when the variant cannot run the shape (`silu_variant_applies`).
// The tests and the benchmark call it to run every variant on the same shape.
OnecatStatus dflash2_silu_mul_launch(SiluMulVariant variant, const void* gate_up, void* out,
                                     void* out_row_scales, void* scratch, int32_t num_tokens,
                                     int32_t n_cols, float gate_up_scale,
                                     OnecatStream stream);

// Whether `variant` can run this shape at all (vec8 needs alignment and n_cols % 8, the register
// variant n_cols <= 2048, the shared variant n_cols <= kSiluSharedMaxCols).
constexpr bool silu_variant_applies(SiluMulVariant variant, int32_t n_cols, bool vec8_aligned) {
  switch (variant) {
    case SiluMulVariant::kVec8:
      return n_cols <= kSiluRegisterCols && vec8_aligned;
    case SiluMulVariant::kRowRegisters:
      return n_cols <= kSiluRegisterCols;
    case SiluMulVariant::kRowSharedVec8:
      return n_cols <= kSiluSharedMaxCols && vec8_aligned;
    case SiluMulVariant::kRowReread:
    case SiluMulVariant::kChunked:
      return true;
  }
  return false;
}

}  // namespace onecat::sm70

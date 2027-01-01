// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): FP16 decode GEMM of a few rows, and of up to 96 rows with few output columns (C =
// alpha * A @ W^T, W row-major [N, K]) on the m16n8k8 tensor cores with FP32 accumulation. The
// weight is the MMA operand A (rows = output columns), the activations the operand B (columns =
// tokens), so one warp instruction serves eight tokens at the price of one and the weights are read
// once for all rows. The sum over K is taken in a different order than by the GEMVs of
// fp16_decode_sm75.cu; it depends on N, K and the device only (for more than eight rows on K only).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/fp16_gemm_core.cuh"
#include "kernels/gemm/fp16_tc_sm75.h"
#include "runtime/internal.hpp"

#include <cstdint>

namespace onecat::sm75::fp16_tc {
namespace {

using onecat::sm70::fp16_detail::write_gemv_elem;

// K of a window: four lanes of 16 K each, and the multiple of K a call must have.
inline constexpr int kTcKWindow = 64;
inline constexpr int kTcRowTile = 16;    // weight rows one warp's MMA covers, and one CTA serves
inline constexpr int kTcTokenGroup = 8;  // tokens one MMA column group serves

// minBlocksPerSM of __launch_bounds__ within the 1024 resident threads of a Turing SM.
constexpr int min_blocks_per_sm(int threads, int blocks) {
  return threads * blocks <= 1024 ? blocks : 1024 / threads;
}

struct Fp16TcShape {
  int warps;
  int steps;
};

// A band of the wide calls (FP16 output, N a multiple of 32): more than two and up to four 16-row
// tiles per SM, K from kTcM8BandMinK to kTcM8BandMaxK, and beyond three tiles per SM only a K whose
// K windows are a multiple of four (K % 256 = 0). The wq_b projection of GLM's indexer,
// 4096 x 1536, is in it on 72 SMs. The band has a kernel of its own, with the products of the
// kernels below and an epilogue in which every lane adds the sums of its own MMA fragment, which
// saves the shared-memory transpose; its shapes were fitted on a Quadro RTX 8000. The other calls
// of the region take the unsplit kernel. The band is a bound in N, K and the device
// only, so every row count of a shape takes one kernel.
inline constexpr int kTcM8BandMinK = 1536;
inline constexpr int kTcM8BandMaxK = 4096;
inline constexpr bool tc_m8_band_sm75(int tiles, int k, int sm_count) {
  return k >= kTcM8BandMinK && k <= kTcM8BandMaxK && tiles > 2 * sm_count &&
         tiles <= 4 * sm_count && (tiles <= 3 * sm_count || k % (4 * kTcKWindow) == 0);
}

// Its shape: warps that split K, windows per step of a warp's chain, windows in flight. Where two
// windows per step leave a last round of steps that is not full, the kernel deals its windows out
// one per warp. The order of the sum over K depends on N, K and the device, not on the rows.
// Four warps take every call of the band but those of K = 2048, which two take; up to three tiles
// per SM a K that is no multiple of 512 takes single windows.
struct Fp16TcM8BandShapeSm75 {
  int warps;
  int steps;
  int in_flight;
};
inline constexpr Fp16TcM8BandShapeSm75 select_fp16_tc_m8_band_shape_sm75(int tiles, int k,
                                                                         int sm_count) {
  if (k == 2048) return {2, 1, 2};
  if (k % 512 != 0 && tiles <= 3 * sm_count) return {4, 1, 1};
  return {4, 2, 1};
}

// The CTA shape of the unsplit kernel, the fastest of the three per K (measured for 3 to 72
// tiles): 8 warps with one window for K = 512 and 576 (7 to 16 % ahead at K = 512); 16 warps with
// two windows from K = 640 (up to 5 % ahead of 8 warps below K = 960, 7 to 20 % from K = 1280,
// where 8 warps need a third load step). K of 960 to 1216 on at most half as many tiles as SMs is
// the exception: 4 warps are up to 14 % ahead of both larger shapes there (at 48 tiles the 16-warp
// shape leads by 1 to 2 %).
// A call with more tiles than SMs that fit the device in one wave of 4-warp CTAs (four per SM)
// takes the 4-warp shape: the larger CTAs (two or one per SM) would leave a partly filled second
// wave.
inline constexpr Fp16TcShape select_fp16_tc_shape_sm75(int tiles, int k, int sm_count) {
  const bool one_wave_of_4_warps = tiles > sm_count && tiles <= 4 * sm_count;
  const bool mid_k_few_tiles = k >= 960 && k < 1280 && 2 * tiles <= sm_count;
  if (mid_k_few_tiles || one_wave_of_4_warps) return {4, 1};
  return k < 640 ? Fp16TcShape{8, 1} : Fp16TcShape{16, 2};
}

// Which calls of up to kTcTokenGroup rows the tensor cores take from the GEMVs and the M = 5..8
// kernel of fp16_decode_sm75.cu: the shapes where they were measured not slower on average over
// buffer placements (Quadro RTX 8000, 72 SMs). The bits of a row must not depend on the row count
// in a new way, so M matters only where it already does in that file: between 4 and 5 rows from
// N = 256.
// Every row count 1..8 is taken where one to four rows were not slower on that average either:
//   N from 288 to 512 with K from 512 to 1024,
//   N from 512 to 1024 with K from 1024 to 2048.
// Elsewhere from N = 256, five to eight rows are taken (N up to 8192, K from 512 to 4096).
inline constexpr int kTcRowsAboveMainStep = 5;  // fp16_decode_sm75.cu takes another kernel from here
inline constexpr int kTcMaxN = 8192;
inline constexpr int kTcMinK = 512;
inline constexpr int kTcMaxK = 4096;
inline constexpr bool every_row_count_served(int n, int k) {
  if (n >= 288 && n <= 512 && k >= kTcMinK && k <= 1024) return true;
  return n >= 512 && n <= 1024 && k >= 1024 && k <= 2048;
}
inline constexpr bool served(int m, int n, int k) {
  if (m < 1 || m > kTcTokenGroup || k < kTcMinK || k > kTcMaxK) return false;
  if (every_row_count_served(n, k)) return true;
  return m >= kTcRowsAboveMainStep && n >= kTcMainStepMinN && n <= kTcMaxN;
}
// Both sides of every bound. 4096 x 1536 (wq_b of GLM's indexer) and 288 x 4096 (router) are
// taken from five rows, 128 x 4096 (k and gate) and 32 x 4096 (weights) not at all.
static_assert(!served(8, 128, 512) && !served(8, 200, 512) && !served(8, 255, 4096));
static_assert(!served(1, 128, 4096) && !served(8, 128, 4096) && !served(8, 32, 4096));
static_assert(served(5, 256, 4096) && !served(4, 256, 4096));
static_assert(served(1, 288, 512) && !served(1, 287, 512) && served(5, 287, 512));
static_assert(served(1, 512, 512) && !served(1, 513, 512) && !served(1, 288, 1088));
static_assert(served(1, 1024, 2048) && !served(1, 1025, 2048) && !served(1, 1024, 2112));
static_assert(!served(1, 1024, 960) && served(1, 513, 1088) && served(5, 1024, 960));
static_assert(!served(4, 4096, 1536) && served(5, 4096, 1536) && !served(4, 288, 4096));
static_assert(served(8, 8192, 4096) && !served(8, 8193, 4096) && served(5, 4096, 512));
static_assert(!served(8, 512, 448) && !served(8, 4096, 4160));
static_assert(!served(0, 288, 512) && !served(9, 288, 512) && !served(9, 4096, 1536));

// Calls of more than kTcTokenGroup rows with few output columns, which cuBLASLt serves otherwise.
// One CTA of kTcRowsWarps warps per 16-row weight tile, token group and K slice; the slices write
// their sums to the session's tiny-N split-K scratch and the last CTA of a tile and group adds
// them. Few columns give few tiles, so the split over CTAs is what spreads such a call over the
// device. The order of the sum over K depends on K only: a row has the same bits at any number of
// rows that is taken. The scratch belongs to the session, like cuBLASLt's workspace on the route
// this replaces: one stream of a session at a time.
inline constexpr int kTcRowsWarps = 4;
inline constexpr int kTcRowsSlices = 8;
inline constexpr int kTcRowsMaxM = 96;
inline constexpr int kTcRowsMinN = 8;
inline constexpr int kTcRowsMaxN = 128;
inline constexpr int kTcRowsMinK = 512;
inline constexpr int kTcRowsMaxK = 5120;
// Above this K a slice takes a warp more than two load steps, and the calls are bounded at
// kTcRowsLongKCells rows (rounded up to whole groups) times columns: at 3072 and more some were
// no faster than cuBLASLt.
inline constexpr int kTcRowsShortMaxK = 4096;
inline constexpr int kTcRowsLongKCells = 2816;
inline constexpr int token_groups(int m) { return (m + kTcTokenGroup - 1) / kTcTokenGroup; }
// Sums the scratch holds for a call: every slice of every token group keeps the N columns of its
// eight tokens, which bounds M (rounded up to whole groups) times N. Inside all the bounds the
// kernel was faster than cuBLASLt in every measured cell; past M = 96 wide calls with long K fall
// behind it (Quadro RTX 8000, 72 SMs).
inline constexpr size_t rows_scratch_elems(int m, int n) {
  return static_cast<size_t>(token_groups(m)) * kTcRowsSlices * kTcTokenGroup * n;
}
inline constexpr size_t rows_max_elems(int k) {
  return k <= kTcRowsShortMaxK
             ? onecat::detail::kFp16TinyNPartialElems
             : static_cast<size_t>(kTcRowsLongKCells) * kTcRowsSlices;
}
static_assert(rows_max_elems(kTcRowsMaxK) <= onecat::detail::kFp16TinyNPartialElems);
inline constexpr bool rows_served(int m, int n, int k) {
  return m > kTcTokenGroup && m <= kTcRowsMaxM && n >= kTcRowsMinN && n <= kTcRowsMaxN &&
         k >= kTcRowsMinK && k <= kTcRowsMaxK &&
         rows_scratch_elems(m, n) <= rows_max_elems(k);
}
// Both sides of every bound.
static_assert(!rows_served(8, 32, 4096) && rows_served(9, 32, 4096));
static_assert(rows_served(96, 32, 4096) && !rows_served(97, 32, 4096));
static_assert(rows_served(64, 64, 4096) && !rows_served(65, 64, 4096));
static_assert(rows_served(32, 128, 4096) && !rows_served(33, 128, 4096));
static_assert(!rows_served(9, 7, 4096) && rows_served(9, 8, 4096));
static_assert(rows_served(9, 128, 4096) && !rows_served(9, 129, 4096));
static_assert(!rows_served(9, 32, 448) && rows_served(9, 32, 512));
static_assert(rows_served(9, 32, 5120) && !rows_served(9, 32, 5184));
static_assert(rows_served(64, 64, 4096) && !rows_served(64, 64, 4160));
static_assert(rows_served(88, 32, 4160) && !rows_served(89, 32, 4160));
static_assert(rows_served(40, 64, 5120) && !rows_served(41, 64, 5120));
// Every taken call has a completion counter for each of its tiles and token groups.
inline constexpr bool rows_counters_suffice() {
  for (int n = kTcRowsMinN; n <= kTcRowsMaxN; ++n) {
    for (int m = kTcTokenGroup + 1; m <= kTcRowsMaxM; ++m) {
      const int units = (n + kTcRowTile - 1) / kTcRowTile * token_groups(m);
      if (rows_served(m, n, kTcRowsMinK) &&
          static_cast<size_t>(units) > onecat::detail::kFp16TinyNDoneElems) {
        return false;
      }
    }
  }
  return true;
}
static_assert(rows_counters_suffice());

// acc += A(16 rows x 32 K) * B(32 K x 8 tokens) for the 16 K one lane holds per row: `w_lo` is
// row g, `w_hi` row g + 8, `x` token g; four m16n8k8 steps, each over the s-th half2 of the loads.
__device__ __forceinline__ void mma_k16_sm75(float (&acc)[4], const uint4 w_lo, const uint4 w_hi,
                                             const uint4 x) {
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.x, w_hi.x, x.x);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.y, w_hi.y, x.y);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.z, w_hi.z, x.z);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.w, w_hi.w, x.w);
}

// Windows a warp keeps in flight, or kTcLoadPerStep: it loads the windows of a step, then
// computes them.
inline constexpr int kTcLoadPerStep = 0;

// Walks the K windows of one chain in the order of the load steps (kWindowsPerStep consecutive
// windows from `first`, then from `first + stride`, ... below `end`) with kInFlight of them in
// flight: `load(slot, window)` starts the loads of a window, `multiply(slot)` uses them, and the
// slot takes the next window at once.
template <int kWindowsPerStep, int kInFlight, class Load, class Multiply>
__device__ __forceinline__ void tc_roll_windows_sm75(int first, int end, int stride, Load load,
                                                     Multiply multiply) {
  // The j-th window of the chain.
  const auto window_at = [&](int j) {
    return first + (j / kWindowsPerStep) * stride + j % kWindowsPerStep;
  };
#pragma unroll
  for (int slot = 0; slot < kInFlight; ++slot) {
    if (window_at(slot) < end) load(slot, window_at(slot));
  }
  for (int j0 = 0; window_at(j0) < end; j0 += kInFlight) {
#pragma unroll
    for (int slot = 0; slot < kInFlight; ++slot) {
      if (window_at(j0 + slot) < end) {
        multiply(slot);
        const int next = window_at(j0 + slot + kInFlight);
        if (next < end) load(slot, next);
      }
    }
  }
}

// Adds one warp's products to its accumulators: the 16-row tile from `row0` times the eight tokens
// over the K windows `first`, `first + stride`, ... below `end`, each step kWindowsPerStep
// consecutive windows. With kTcLoadPerStep the windows of a step are the ones a warp loads before
// it computes (the memory-level parallelism of the weight stream), else kInFlight are in flight.
// Both add the windows in the same order: the sums are the same bits.
// Two accumulators (the two 16-byte loads of a window) so consecutive MMAs do not wait for each
// other. Their C fragment: c0, c1 = rows g, tokens 2t, 2t + 1; c2, c3 = the same tokens of row
// g + 8.
template <int kWindowsPerStep, int kInFlight>
__device__ __forceinline__ void tc_warp_accumulate_sm75(
    float (&acc_a)[4], float (&acc_b)[4], const half* __restrict__ weight,
    const half* __restrict__ input, int m, int n, int k, int row0, int lane, int first, int end,
    int stride) {
  const int g = lane >> 2;
  const int t = lane & 3;
  // Own weight rows g and g + 8 (operand A) and own token g (operand B); the 16-K slice of this
  // lane is two 16-byte loads per row.
  const int row_lo = min(row0 + g, n - 1);
  const int row_hi = min(row0 + g + 8, n - 1);
  const uint4* w_lo_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row_lo) * k) + 2 * t;
  const uint4* w_hi_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row_hi) * k) + 2 * t;
  const int token = min(g, m - 1);
  const uint4* x_ptr =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) + 2 * t;

  if constexpr (kInFlight != kTcLoadPerStep) {
    uint4 w_lo[kInFlight][2], w_hi[kInFlight][2], xv[kInFlight][2];
    tc_roll_windows_sm75<kWindowsPerStep, kInFlight>(
        first, end, stride,
        [&](int slot, int window) {
          w_lo[slot][0] = __ldcs(w_lo_ptr + 8 * window);
          w_lo[slot][1] = __ldcs(w_lo_ptr + 8 * window + 1);
          w_hi[slot][0] = __ldcs(w_hi_ptr + 8 * window);
          w_hi[slot][1] = __ldcs(w_hi_ptr + 8 * window + 1);
          xv[slot][0] = __ldg(x_ptr + 8 * window);
          xv[slot][1] = __ldg(x_ptr + 8 * window + 1);
        },
        [&](int slot) {
          mma_k16_sm75(acc_a, w_lo[slot][0], w_hi[slot][0], xv[slot][0]);
          mma_k16_sm75(acc_b, w_lo[slot][1], w_hi[slot][1], xv[slot][1]);
        });
  } else {
    for (int window0 = first; window0 < end; window0 += stride) {
      uint4 w_lo[kWindowsPerStep][2], w_hi[kWindowsPerStep][2], xv[kWindowsPerStep][2];
#pragma unroll
      for (int u = 0; u < kWindowsPerStep; ++u) {
        const int window = window0 + u;
        if (window < end) {
          w_lo[u][0] = __ldcs(w_lo_ptr + 8 * window);
          w_lo[u][1] = __ldcs(w_lo_ptr + 8 * window + 1);
          w_hi[u][0] = __ldcs(w_hi_ptr + 8 * window);
          w_hi[u][1] = __ldcs(w_hi_ptr + 8 * window + 1);
          xv[u][0] = __ldg(x_ptr + 8 * window);
          xv[u][1] = __ldg(x_ptr + 8 * window + 1);
        } else {
          w_lo[u][0] = w_lo[u][1] = w_hi[u][0] = w_hi[u][1] = make_uint4(0, 0, 0, 0);
          xv[u][0] = xv[u][1] = make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int u = 0; u < kWindowsPerStep; ++u) {
        mma_k16_sm75(acc_a, w_lo[u][0], w_hi[u][0], xv[u][0]);
        mma_k16_sm75(acc_b, w_lo[u][1], w_hi[u][1], xv[u][1]);
      }
    }
  }
}

// The partial sums of one warp into the CTA's `partials[warp]` (tc_warp_accumulate_sm75).
template <int kWindowsPerStep>
__device__ __forceinline__ void tc_warp_partials_sm75(
    float (&partials)[kTcTokenGroup][kTcRowTile + 1], const half* __restrict__ weight,
    const half* __restrict__ input, int m, int n, int k, int row0, int lane, int first, int end,
    int stride) {
  const int g = lane >> 2;
  const int t = lane & 3;
  float acc_a[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_b[4] = {0.f, 0.f, 0.f, 0.f};
  tc_warp_accumulate_sm75<kWindowsPerStep, kTcLoadPerStep>(
      acc_a, acc_b, weight, input, m, n, k, row0, lane, first, end, stride);
  partials[2 * t][g] = acc_a[0] + acc_b[0];
  partials[2 * t + 1][g] = acc_a[1] + acc_b[1];
  partials[2 * t][g + 8] = acc_a[2] + acc_b[2];
  partials[2 * t + 1][g + 8] = acc_a[3] + acc_b[3];
}

// Warps: warps splitting K; kWindowsPerStep: 64-K windows per load step; kOutFp32: FP32 output
// (else FP16). One 16-row tile of weights and the eight tokens of one MMA column group per CTA.
template <int Warps, int kWindowsPerStep, bool kOutFp32>
__global__ __launch_bounds__(Warps * 32, min_blocks_per_sm(Warps * 32, 16 / Warps))
    void fp16_tc_kernel_sm75(const half* __restrict__ weight, const half* __restrict__ input,
                             void* __restrict__ output, int m, int n, int k, float alpha) {
  __shared__ float partials[Warps][kTcTokenGroup][kTcRowTile + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  tc_warp_partials_sm75<kWindowsPerStep>(partials[warp], weight, input, m, n, k, row0, tid & 31,
                                         warp * kWindowsPerStep, k / kTcKWindow,
                                         Warps * kWindowsPerStep);
  __syncthreads();
  // Sum the warps.
  for (int e = tid; e < kTcTokenGroup * kTcRowTile; e += Warps * 32) {
    const int out_token = e / kTcRowTile;
    const int row = e % kTcRowTile;
    const int col = row0 + row;
    if (out_token < m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += partials[w][out_token][row];
      if constexpr (kOutFp32) {
        static_cast<float*>(output)[static_cast<size_t>(out_token) * n + col] = alpha * sum;
      } else {
        static_cast<half*>(output)[static_cast<size_t>(out_token) * n + col] =
            __float2half_rn(alpha * sum);
      }
    }
  }
}

// Launches of a call (`desc` as OnecatGemmFp16Desc: a = activations, b = weights).
template <int Warps, int kWindowsPerStep>
OnecatStatus launch_fp16_tc_kernel_sm75(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(ceil_div(desc->n, kTcRowTile));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_kernel_sm75<Warps, kWindowsPerStep, true><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_kernel_sm75<Warps, kWindowsPerStep, false><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  }
  return check_kernel_launch("fp16_tc_kernel_sm75");
}

// Grid: x = 16-row weight tiles, y = K slices, z = token groups. `slice_sums` holds the N columns
// of the eight tokens of a group per slice, `slices_done` one zeroed counter per tile and group.
template <bool kOutFp32>
__global__ __launch_bounds__(kTcRowsWarps * 32,
                             min_blocks_per_sm(kTcRowsWarps * 32, 16 / kTcRowsWarps))
    void fp16_tc_rows_kernel_sm75(const half* __restrict__ weight, const half* __restrict__ input,
                                  void* __restrict__ output, float* __restrict__ slice_sums,
                                  unsigned int* __restrict__ slices_done, int m, int n, int k,
                                  float alpha) {
  constexpr int kTileElems = kTcTokenGroup * kTcRowTile;
  static_assert(kTileElems <= kTcRowsWarps * 32, "one thread per element of a tile");
  __shared__ float partials[kTcRowsWarps][kTcTokenGroup][kTcRowTile + 1];
  __shared__ bool last_of_unit;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  const int slice = static_cast<int>(blockIdx.y);
  const int group = static_cast<int>(blockIdx.z);
  const int token0 = group * kTcTokenGroup;
  const int group_m = m - token0;
  const int windows = k / kTcKWindow;
  const int windows_per_slice = ceil_div(windows, kTcRowsSlices);
  const int begin = slice * windows_per_slice;
  const int end = min(windows, begin + windows_per_slice);
  tc_warp_partials_sm75<1>(partials[warp], weight, input + static_cast<size_t>(token0) * k,
                           group_m, n, k, row0, tid & 31, begin + warp, end, kTcRowsWarps);
  __syncthreads();

  const int out_token = tid / kTcRowTile;
  const int row = tid % kTcRowTile;
  const int col = row0 + row;
  const bool element = tid < kTileElems && col < n;
  const size_t slice_elems = static_cast<size_t>(kTcTokenGroup) * n;
  float* group_sums = slice_sums + static_cast<size_t>(group) * kTcRowsSlices * slice_elems;
  const size_t at = static_cast<size_t>(out_token) * n + col;
  if (element) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kTcRowsWarps; ++w) sum += partials[w][out_token][row];
    group_sums[slice * slice_elems + at] = sum;
  }
  // The sums of this CTA are visible to the other CTAs of its unit before it counts itself.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const int unit = group * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const bool last = atomicAdd(&slices_done[unit], 1u) == kTcRowsSlices - 1u;
    if (last) slices_done[unit] = 0u;
    last_of_unit = last;
  }
  __syncthreads();
  if (!last_of_unit || !element || out_token >= group_m) return;
  float total = 0.0f;
#pragma unroll
  for (int s = 0; s < kTcRowsSlices; ++s) total += __ldcg(&group_sums[s * slice_elems + at]);
  const size_t out_at = static_cast<size_t>(token0 + out_token) * n + col;
  if constexpr (kOutFp32) {
    static_cast<float*>(output)[out_at] = alpha * total;
  } else {
    static_cast<half*>(output)[out_at] = __float2half_rn(alpha * total);
  }
}

OnecatStatus launch_rows(OnecatSession sess, const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  float* slice_sums = nullptr;
  unsigned int* slices_done = nullptr;
  onecat::detail::unwrap_fp16_tiny_n_scratch(sess, &slice_sums, &slices_done);
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->n, kTcRowTile)), kTcRowsSlices,
                  static_cast<unsigned>(token_groups(desc->m)));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_rows_kernel_sm75<true><<<grid, kTcRowsWarps * 32, 0, stream>>>(
        weight, input, desc->c, slice_sums, slices_done, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_rows_kernel_sm75<false><<<grid, kTcRowsWarps * 32, 0, stream>>>(
        weight, input, desc->c, slice_sums, slices_done, desc->m, desc->n, desc->k, desc->alpha);
  }
  return check_kernel_launch("fp16_tc_rows_kernel_sm75");
}

// One tile of kTcRowTile weight rows and the eight tokens of one MMA per CTA, `Warps` warps
// splitting K. The four values of a lane's MMA fragment are added over the warps by the same lane:
// a warp takes 4 / Warps of them. N is a multiple of 32 (launch_few_rows), so every
// row of the tile is a column of the output.
template <int Warps, int kWindowsPerStep, int kInFlight>
__global__ __launch_bounds__(Warps * 32,
                             min_blocks_per_sm(Warps * 32, 16 / Warps))
    void fp16_tc_m8_band_kernel_sm75(const half* __restrict__ weight,
                                     const half* __restrict__ input, half* __restrict__ output,
                                     int m, int n, int k, float alpha) {
  constexpr int kFragment = 4;
  constexpr int kValuesPerWarp = kFragment / Warps;
  __shared__ float sums[Warps][kFragment][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  const int windows = k / kTcKWindow;
  constexpr int kRound = Warps * kWindowsPerStep;
  const int full_rounds = kWindowsPerStep == 1 ? windows : windows / kRound * kRound;

  float acc_a[kFragment] = {0.f, 0.f, 0.f, 0.f};
  float acc_b[kFragment] = {0.f, 0.f, 0.f, 0.f};
  tc_warp_accumulate_sm75<kWindowsPerStep, kInFlight>(acc_a, acc_b, weight, input, m, n, k, row0,
                                                      lane, warp * kWindowsPerStep, full_rounds,
                                                      kRound);
  if constexpr (kWindowsPerStep > 1) {
    tc_warp_accumulate_sm75<1, 1>(acc_a, acc_b, weight, input, m, n, k, row0, lane,
                                  full_rounds + warp, windows, Warps);
  }
#pragma unroll
  for (int i = 0; i < kFragment; ++i) sums[warp][i][lane] = acc_a[i] + acc_b[i];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kValuesPerWarp; ++j) {
    const int i = warp * kValuesPerWarp + j;
    const int token = 2 * (lane & 3) + (i & 1);
    const int col = row0 + (lane >> 2) + 8 * (i >> 1);
    if (token < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += sums[w][i][lane];
      write_gemv_elem<false>(output, static_cast<size_t>(token) * n + col, sum, alpha, 0.0f, 0.0f);
    }
  }
}

template <int Warps, int kWindowsPerStep, int kInFlight>
OnecatStatus launch(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(desc->n / kTcRowTile);
  fp16_tc_m8_band_kernel_sm75<Warps, kWindowsPerStep, kInFlight>
      <<<grid, Warps * 32, 0, stream>>>(
          static_cast<const half*>(desc->b), static_cast<const half*>(desc->a),
          static_cast<half*>(desc->c), desc->m, desc->n, desc->k, desc->alpha);
  return check_kernel_launch("fp16_tc_m8_band_kernel_sm75");
}

// The launch of a call in the band.
OnecatStatus launch_band(const OnecatGemmFp16Desc* desc, int sm_count, cudaStream_t stream) {
  const Fp16TcM8BandShapeSm75 shape =
      select_fp16_tc_m8_band_shape_sm75(desc->n / kTcRowTile, desc->k, sm_count);
  if (shape.warps == 2) return launch<2, 1, 2>(desc, stream);
  if (shape.steps == 1) return launch<4, 1, 1>(desc, stream);
  return launch<4, 2, 1>(desc, stream);
}

// The CTAs of the unsplit kernel.
OnecatStatus launch_tc(const OnecatGemmFp16Desc* desc, int sm_count, cudaStream_t stream) {
  const Fp16TcShape shape =
      select_fp16_tc_shape_sm75(ceil_div(desc->n, kTcRowTile), desc->k, sm_count);
  if (shape.warps == 16) return launch_fp16_tc_kernel_sm75<16, 2>(desc, stream);
  if (shape.warps == 8) return launch_fp16_tc_kernel_sm75<8, 1>(desc, stream);
  return launch_fp16_tc_kernel_sm75<4, 1>(desc, stream);
}

}  // namespace

OnecatStatus try_launch(OnecatSession sess, const OnecatGemmFp16Desc* desc, cudaStream_t stream,
                        bool* handled) {
  *handled = false;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(desc->b) & 15u) == 0u);
  const bool rows = rows_served(desc->m, desc->n, desc->k);
  if (desc->k % kTcKWindow != 0 || !aligned16 || desc->beta != 0.0f ||
      desc->bias != nullptr || (!rows && !served(desc->m, desc->n, desc->k))) {
    return ONECAT_OK;
  }
  if (rows) {
    *handled = true;
    return launch_rows(sess, desc, stream);
  }
  *handled = true;
  return launch_few_rows(desc, stream);
}

OnecatStatus launch_few_rows(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  int dev = 0;
  const cudaError_t queried = cudaGetDevice(&dev);
  if (queried != cudaSuccess) return onecat::detail::check_cuda(queried, "fp16_tc cudaGetDevice");
  const int sm_count = device_sm_count_cached(dev);
  if (!desc->out_fp32 && desc->n % 32 == 0 &&
      tc_m8_band_sm75(desc->n / kTcRowTile, desc->k, sm_count)) {
    return launch_band(desc, sm_count, stream);
  }
  return launch_tc(desc, sm_count, stream);
}

}  // namespace onecat::sm75::fp16_tc

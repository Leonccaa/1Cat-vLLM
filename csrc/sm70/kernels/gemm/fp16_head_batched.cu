// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Volta (sm_70) skinny head-batched FP16 GEMM, see kernels/gemm/fp16_head_batched.cuh.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
//
// mma.m8n8k4 on a quad pair computes an 8x8 tile from A (8 rows x 4 k) and B (4 k x 8 columns);
// a warp holds four independent quad pairs. Here A is x (the <= 8 rows) and B the weights:
//   * lane (quad pair q, c = (lane & 3) + 4 * (lane >> 4)) holds row c of A and column c of B;
//   * every quad pair owns its own 64 output columns, and mma number j of a k8 chunk takes
//     column 8 * c + j of them: a lane therefore reads 8 consecutive columns (one 16-byte load)
//     of 8 weight rows, and the four quad pairs together 512 contiguous bytes of each row (at
//     half the CTA width: 32 columns, 4 columns, one 8-byte load and 256 bytes; at a quarter: 16,
//     2, one 4-byte load and 128 bytes);
//   * the k-pair of a B register is built from two such loads with one byte permute, so the
//     weights go from global memory to the tensor core without shared memory.
// The columns of one mma are interleaved (8 * c + j), which only relabels the output columns.
// CTA = kCols output columns of one head; its kSplit warps take every kSplit-th k8 chunk and meet
// in shared memory (a fixed order, so the result does not depend on scheduling). A call of one row
// takes narrower CTAs with several chunks of loads in flight, which is faster than the full width
// there: a quarter of it up to kQuarterUpToCtas CTAs of the full width (kQuarterDepth), half of it
// above (kOneRowDepth, and kOneRowBandDepth for a CTA count in the band below). It passes only the
// elements of row 0 through shared memory. A warp sums the same chunks in the same order, so the
// bytes are the same.

#include "kernels/gemm/fp16_head_batched.cuh"
#include "kernels/common/sm70_weight_loaders.cuh"

namespace onecat::head_batched {
namespace {

using onecat::sm70::wload::mma_m8n8k4_f32;

constexpr SkinnyRange kRange{8, 256, 8, 4, 128, 128, 1024, 256, 512, 32, int64_t{1} << 25};

// Every k of the range from kAllKCtas CTAs on. Below that only the k at which the kernel was the
// faster one at every row count: kFewMinK to kFewMaxK up to kFewCtas CTAs, to kMidMaxK above.
constexpr int64_t kFewCtas = 40;
constexpr int64_t kAllKCtas = 64;
constexpr int32_t kFewMinK = 160;
constexpr int32_t kFewMaxK = 896;
constexpr int32_t kMidMaxK = 384;

constexpr int kSplit = 4;       // warps per CTA, each on its own k8 chunks
constexpr int kCols = 256;      // output columns per CTA
constexpr int kChunk = 8;       // k rows per loop iteration (two mma k4 steps)
// A one-row call: up to kQuarterUpToCtas full-width CTAs a quarter of the width was the fastest
// on a Tesla V100, above half of it.
constexpr int kQuarterCols = kCols / 4;  // output columns per CTA up to kQuarterUpToCtas
constexpr int kQuarterDepth = 4;         // chunks of loads in flight per warp there
constexpr int64_t kQuarterUpToCtas = 64;
constexpr int kOneRowCols = kCols / 2;  // output columns per CTA above
constexpr int kOneRowDepth = 3;         // chunks of loads in flight per warp there
// Above kOneRowBandAbove and up to kOneRowBandUpTo full-width CTAs kOneRowBandDepth was the
// faster one on a Tesla V100, on both sides of the band kOneRowDepth.
constexpr int kOneRowBandDepth = 2;
constexpr int64_t kOneRowBandAbove = 160;
constexpr int64_t kOneRowBandUpTo = 200;
static_assert(kCols == kRange.n_multiple && kChunk == kRange.k_multiple);
static_assert(kRange.max_rows == 8, "the rows are the 8 rows of A of mma.m8n8k4");

template <int kStep, int kPer, int kRegs>
__device__ __forceinline__ void mma_step(float (&acc)[kPer][8], const uint32_t (&xr)[4],
                                         const uint32_t (&w)[8][kRegs]) {
  for_each_column<kPer>([&](auto column) {
    constexpr int kColumn = decltype(column)::value;
    mma_m8n8k4_f32(acc[kColumn], xr[2 * kStep], xr[2 * kStep + 1],
                   k_pair<kColumn>(w[4 * kStep], w[4 * kStep + 1]),
                   k_pair<kColumn>(w[4 * kStep + 2], w[4 * kStep + 3]));
  });
}

// kWidth: output columns of one CTA. kDepth: chunks of loads a warp has in flight.
template <int kWidth, int kDepth>
__global__ __launch_bounds__(kSplit * 32) void head_batched_skinny_kernel(
    const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ out, int m,
    int heads, int k, int n) {
  constexpr int kPer = kWidth / 32;  // mmas of a quad pair: columns a lane reads of a weight row
  constexpr int kRegs = kPer / 2;
  constexpr int kPerShift = kPer == 8 ? 3 : kPer == 4 ? 2 : 1;  // log2 of kPer
  static_assert(1 << kPerShift == kPer);
  // The narrower widths serve one row (launch_skinny). Row 0 of a mma tile sits in the elements
  // 0, 1, 4 and 5, so only these pass through shared memory there.
  constexpr bool kOneRow = kWidth < kCols;
  constexpr int kElements = kOneRow ? 4 : 8;  // of a mma that a lane stores
  // [warp][mma j * kElements + slot of the element][lane], one padding word per row: the stores of
  // a warp are consecutive, the reads of a row of the result (j changes fastest) hit different
  // banks.
  __shared__ float partial[kSplit][kPer * kElements][33];

  // One CTA per head and tile of kWidth output columns, both in blockIdx.x: the head count is
  // not bound by the grid's y extent.
  const int tiles = n / kWidth;
  const int head = blockIdx.x / tiles;
  const int tile = blockIdx.x - head * tiles;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int c = (lane & 3) + 4 * (lane >> 4);
  const int quad_pair = (lane >> 2) & 3;
  const int column0 = tile * kWidth + (8 * quad_pair + c) * kPer;

  const half* w_lane = w + static_cast<size_t>(head) * k * n + column0;
  const half* x_lane = x + (static_cast<size_t>(c) * heads + head) * k;

  float acc[kPer][8] = {};
  const auto load_chunk = [&](uint32_t (&wv)[8][kRegs], uint32_t (&xr)[4], int k0) {
#pragma unroll
    for (int r = 0; r < 8; ++r) load_row(wv[r], w_lane + static_cast<size_t>(k0 + r) * n);
    xr[0] = xr[1] = xr[2] = xr[3] = 0u;
    if (c < m) {
      *reinterpret_cast<uint4*>(xr) = __ldg(reinterpret_cast<const uint4*>(x_lane + k0));
    }
  };
  const auto mma_chunk = [&](const uint32_t (&wv)[8][kRegs], const uint32_t (&xr)[4]) {
    mma_step<0>(acc, xr, wv);
    mma_step<1>(acc, xr, wv);
  };
  constexpr int kStride = kSplit * kChunk;
  const int first = warp * kChunk;
  if constexpr (kDepth == 1) {
    for (int k0 = first; k0 < k; k0 += kStride) {
      uint32_t wv[8][kRegs];
      uint32_t xr[4];
      load_chunk(wv, xr, k0);
      mma_chunk(wv, xr);
    }
  } else {
    // The loads of the next kDepth chunks of this warp are issued before their values are used.
    uint32_t wv[kDepth][8][kRegs];
    uint32_t xr[kDepth][4];
#pragma unroll
    for (int d = 0; d < kDepth; ++d) {
      if (first + d * kStride < k) load_chunk(wv[d], xr[d], first + d * kStride);
    }
    for (int k0 = first; k0 < k; k0 += kDepth * kStride) {
#pragma unroll
      for (int d = 0; d < kDepth; ++d) {
        const int at = k0 + d * kStride;
        if (at >= k) break;
        mma_chunk(wv[d], xr[d]);
        if (at + kDepth * kStride < k) load_chunk(wv[d], xr[d], at + kDepth * kStride);
      }
    }
  }

  // C of one mma: element i of lane sits at row (lane & 1) + (i & 2) + 4 * (lane >> 4) and
  // column (i & 4) + (lane & 2) + (i & 1) of the quad pair's 8x8 tile.
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
#pragma unroll
    for (int slot = 0; slot < kElements; ++slot) {
      const int i = kOneRow ? (slot & 1) | ((slot & 2) << 1) : slot;
      partial[warp][j * kElements + slot][lane] = acc[j][i];
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < m * kWidth; idx += kSplit * 32) {
    // Inverse of the mapping above for output (row, local column).
    const int row = idx / kWidth;
    const int col = idx % kWidth;
    const int j = col & (kPer - 1);
    const int tile_col = (col >> kPerShift) & 7;
    const int element = (tile_col & 5) | (row & 2);
    const int source =
        (row & 1) | (tile_col & 2) | (((col >> (kPerShift + 3)) & 3) << 2) | ((row >> 2) << 4);
    const int slot = kOneRow ? (element & 1) | ((element & 4) >> 1) : element;
    const int at = j * kElements + slot;
    float sum = partial[0][at][source];
#pragma unroll
    for (int s = 1; s < kSplit; ++s) sum += partial[s][at][source];
    out[(static_cast<size_t>(row) * heads + head) * n + tile * kWidth + col] =
        __float2half_rn(sum);
  }
}

template <int kWidth, int kDepth>
OnecatStatus launch_width(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                          int32_t k, int32_t n, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(n / kWidth) * static_cast<unsigned>(heads);
  head_batched_skinny_kernel<kWidth, kDepth>
      <<<grid, kSplit * 32, 0, stream>>>(x, w, out, m, heads, k, n);
  return onecat::sm70::check_kernel_launch("head_batched_skinny_kernel(sm70)");
}

}  // namespace

const SkinnyRange kSkinny = kRange;

bool serves_ctas(int64_t ctas, int32_t k) {
  return ctas >= kAllKCtas ||
         (k >= kFewMinK && k <= (ctas <= kFewCtas ? kFewMaxK : kMidMaxK));
}

OnecatStatus launch_skinny(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                           int32_t k, int32_t n, cudaStream_t stream) {
  if (m > 1) {
    return launch_width<kCols, 1>(x, w, out, m, heads, k, n, stream);
  }
  const int64_t ctas = int64_t{heads} * (n / kCols);
  if (ctas <= kQuarterUpToCtas) {
    return launch_width<kQuarterCols, kQuarterDepth>(x, w, out, m, heads, k, n, stream);
  }
  if (ctas > kOneRowBandAbove && ctas <= kOneRowBandUpTo) {
    return launch_width<kOneRowCols, kOneRowBandDepth>(x, w, out, m, heads, k, n, stream);
  }
  return launch_width<kOneRowCols, kOneRowDepth>(x, w, out, m, heads, k, n, stream);
}

}  // namespace onecat::head_batched

extern "C" OnecatStatus onecat_gemm_fp16_head_batched(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc,
    OnecatStream stream) {
  return onecat::head_batched::run_head_batched(sess, desc, stream);
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) skinny head-batched FP16 GEMM, see kernels/gemm/fp16_head_batched.cuh.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
//
// mma.m16n8k8: A (16 rows x 8 k) is x, B (8 k x 8 columns) the weights, C (16 x 8) the output.
//   * lane (g = lane >> 2, t = lane & 3) holds rows g and g + 8 of A and column g of B, in both
//     operands the k slots 2t and 2t + 1;
//   * a k32 block assigns slot pair 2t, 2t + 1 of step s to the k rows 8t + 2s and 8t + 2s + 1;
//     the sum over k does not care about the order, and one 16-byte load of x then serves all
//     four steps of the block;
//   * mma number j of a step takes column 8 * g + j of the warp's 64 columns, so a lane reads 8
//     consecutive columns (one 16-byte load) of two weight rows and builds the k-pair of B with
//     one byte permute: no shared memory between the global load and the tensor core. The
//     interleaved columns are undone when the result leaves. At half the CTA width a warp has
//     32 columns: 4 mmas a step, 4 columns and one 8-byte load a lane.
// CTA = kCols output columns of one head; its kSplit warps take every kSplit-th k32 block and
// meet in shared memory (fixed order). A call of one row on a small product (k up to
// kOneRowNarrowMaxK, or at most kOneRowNarrowMaxCtas CTAs of the full width) takes CTAs of half
// the width, which is faster there; a warp sums the same blocks in the same order, so the bytes
// are the same.

#include "kernels/gemm/fp16_head_batched.cuh"
#include "kernels/common/sm75_mma.cuh"

namespace onecat::head_batched {
namespace {

using onecat::sm75::mma_m16n8k8_f16_f32;

constexpr SkinnyRange kRange{16, 64, 32, 4, 128, 160, 1024, 256, 512, 16, int64_t{1} << 24};

constexpr int kSplit = 4;     // warps per CTA, each on its own k32 blocks
constexpr int kCols = 64;     // output columns per CTA
constexpr int kBlock = 32;    // k rows per loop iteration (four mma k8 steps)
constexpr int kOneRowCols = kCols / 2;          // output columns per CTA of a narrow one-row call
constexpr int kOneRowNarrowMaxK = 256;          // largest k that is narrow at any CTA count
constexpr int64_t kOneRowNarrowMaxCtas = 64;    // most full-width CTAs that are narrow at any k
static_assert(kCols == kRange.n_multiple && kBlock == kRange.k_multiple);
static_assert(kRange.max_rows == 16, "the rows are the 16 rows of A of mma.m16n8k8");

template <int kStep, int kPer, int kRegs>
__device__ __forceinline__ void mma_step(float (&acc)[kPer][4], const uint32_t (&x_low)[4],
                                         const uint32_t (&x_high)[4],
                                         const uint32_t (&w)[8][kRegs]) {
  for_each_column<kPer>([&](auto column) {
    constexpr int kColumn = decltype(column)::value;
    mma_m16n8k8_f16_f32(acc[kColumn][0], acc[kColumn][1], acc[kColumn][2], acc[kColumn][3],
                        x_low[kStep], x_high[kStep],
                        k_pair<kColumn>(w[2 * kStep], w[2 * kStep + 1]));
  });
}

// kWidth: output columns of one CTA.
template <int kWidth>
__global__ __launch_bounds__(kSplit * 32) void head_batched_skinny_kernel(
    const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ out, int m,
    int heads, int k, int n) {
  constexpr int kPer = kWidth / 8;  // mmas of a step: columns a lane reads of a weight row
  constexpr int kRegs = kPer / 2;
  constexpr int kPerShift = kPer == 8 ? 3 : 2;  // log2 of kPer
  static_assert(1 << kPerShift == kPer);
  // [warp][mma j * 4 + element i][lane], one padding word per row: stores of a warp are
  // consecutive, reads of a row of the result (j changes fastest) hit different banks.
  __shared__ float partial[kSplit][kPer * 4][33];

  // One CTA per head and tile of kWidth output columns, both in blockIdx.x: the head count is
  // not bound by the grid's y extent.
  const int tiles = n / kWidth;
  const int head = blockIdx.x / tiles;
  const int tile = blockIdx.x - head * tiles;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;

  const half* w_lane = w + static_cast<size_t>(head) * k * n + tile * kWidth + g * kPer +
                       static_cast<size_t>(8 * t) * n;
  const half* x_low = x + (static_cast<size_t>(g) * heads + head) * k + 8 * t;
  const half* x_high = x + (static_cast<size_t>(g + 8) * heads + head) * k + 8 * t;

  float acc[kPer][4] = {};
  for (int k0 = warp * kBlock; k0 < k; k0 += kSplit * kBlock) {
    uint32_t wv[8][kRegs];
#pragma unroll
    for (int r = 0; r < 8; ++r) load_row(wv[r], w_lane + static_cast<size_t>(k0 + r) * n);
    uint32_t xl[4] = {0u, 0u, 0u, 0u};
    uint32_t xh[4] = {0u, 0u, 0u, 0u};
    if (g < m) *reinterpret_cast<uint4*>(xl) = __ldg(reinterpret_cast<const uint4*>(x_low + k0));
    if (g + 8 < m) *reinterpret_cast<uint4*>(xh) = __ldg(reinterpret_cast<const uint4*>(x_high + k0));
    mma_step<0>(acc, xl, xh, wv);
    mma_step<1>(acc, xl, xh, wv);
    mma_step<2>(acc, xl, xh, wv);
    mma_step<3>(acc, xl, xh, wv);
  }

  // c0, c1 = C[g][2t, 2t + 1], c2, c3 = C[g + 8][2t, 2t + 1]; column col of mma j is column
  // kPer * col + j of the CTA's kWidth.
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) partial[warp][j * 4 + i][lane] = acc[j][i];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < m * kWidth; idx += kSplit * 32) {
    // Inverse of the mapping above for output (row, local column).
    const int row = idx / kWidth;
    const int col = idx % kWidth;
    const int j = col & (kPer - 1);
    const int tile_col = col >> kPerShift;
    const int element = ((row >> 3) << 1) | (tile_col & 1);
    const int source = ((row & 7) << 2) | (tile_col >> 1);
    float sum = partial[0][j * 4 + element][source];
#pragma unroll
    for (int s = 1; s < kSplit; ++s) sum += partial[s][j * 4 + element][source];
    out[(static_cast<size_t>(row) * heads + head) * n + tile * kWidth + col] =
        __float2half_rn(sum);
  }
}

template <int kWidth>
OnecatStatus launch_width(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                          int32_t k, int32_t n, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(n / kWidth) * static_cast<unsigned>(heads);
  head_batched_skinny_kernel<kWidth><<<grid, kSplit * 32, 0, stream>>>(x, w, out, m, heads, k, n);
  return onecat::sm70::check_kernel_launch("head_batched_skinny_kernel(sm75)");
}

}  // namespace

const SkinnyRange kSkinny = kRange;

// Every k of the range at every CTA count of it.
bool serves_ctas(int64_t, int32_t) { return true; }

OnecatStatus launch_skinny(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                           int32_t k, int32_t n, cudaStream_t stream) {
  const int64_t ctas = int64_t{heads} * (n / kCols);
  if (m == 1 && (k <= kOneRowNarrowMaxK || ctas <= kOneRowNarrowMaxCtas)) {
    return launch_width<kOneRowCols>(x, w, out, m, heads, k, n, stream);
  }
  return launch_width<kCols>(x, w, out, m, heads, k, n, stream);
}

}  // namespace onecat::head_batched

extern "C" OnecatStatus onecat_gemm_fp16_head_batched(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc,
    OnecatStream stream) {
  return onecat::head_batched::run_head_batched(sess, desc, stream);
}

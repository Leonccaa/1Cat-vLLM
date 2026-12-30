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
//     of 8 weight rows, and the four quad pairs together 512 contiguous bytes of each row;
//   * the k-pair of a B register is built from two such loads with one byte permute, so the
//     weights go from global memory to the tensor core without shared memory.
// The columns of one mma are interleaved (8 * c + j), which only relabels the output columns.
// CTA = 256 output columns of one head; its kSplit warps take every kSplit-th k8 chunk and meet
// in shared memory (a fixed order, so the result does not depend on scheduling).

#include "kernels/gemm/fp16_head_batched.cuh"
#include "kernels/common/sm70_weight_loaders.cuh"

namespace onecat::head_batched {
namespace {

using onecat::sm70::wload::mma_m8n8k4_f32;

constexpr SkinnyRange kRange{8, 256, 8, 2, 4, 128, 128, 1024, 256, 512, 64, int64_t{1} << 25};

constexpr int kSplit = 4;       // warps per CTA, each on its own k8 chunks
constexpr int kCols = 256;      // output columns per CTA
constexpr int kChunk = 8;       // k rows per loop iteration (two mma k4 steps)
static_assert(kCols == kRange.n_multiple && kChunk == kRange.k_multiple);
static_assert(kRange.max_rows == 8, "the rows are the 8 rows of A of mma.m8n8k4");

template <int kStep>
__device__ __forceinline__ void mma_step(float (&acc)[8][8], const uint32_t (&xr)[4],
                                         const uint32_t (&w)[8][4]) {
  for_each_column<8>([&](auto column) {
    constexpr int kColumn = decltype(column)::value;
    mma_m8n8k4_f32(acc[kColumn], xr[2 * kStep], xr[2 * kStep + 1],
                   k_pair<kColumn>(w[4 * kStep], w[4 * kStep + 1]),
                   k_pair<kColumn>(w[4 * kStep + 2], w[4 * kStep + 3]));
  });
}

__global__ __launch_bounds__(kSplit * 32) void head_batched_skinny_kernel(
    const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ out, int m,
    int heads, int k, int n) {
  // [warp][mma j * 8 + element i][lane], one padding word per row: the stores of a warp are
  // consecutive, the reads of a row of the result (j changes fastest) hit different banks.
  __shared__ float partial[kSplit][64][33];

  // One CTA per head and tile of kCols output columns, both in blockIdx.x: the head count is
  // not bound by the grid's y extent.
  const int tiles = n / kCols;
  const int head = blockIdx.x / tiles;
  const int tile = blockIdx.x - head * tiles;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int c = (lane & 3) + 4 * (lane >> 4);
  const int quad_pair = (lane >> 2) & 3;
  const int column0 = tile * kCols + (8 * quad_pair + c) * 8;

  const half* w_lane = w + static_cast<size_t>(head) * k * n + column0;
  const half* x_lane = x + (static_cast<size_t>(c) * heads + head) * k;

  float acc[8][8] = {};
  for (int k0 = warp * kChunk; k0 < k; k0 += kSplit * kChunk) {
    uint32_t wv[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      *reinterpret_cast<uint4*>(wv[r]) =
          __ldcs(reinterpret_cast<const uint4*>(w_lane + static_cast<size_t>(k0 + r) * n));
    }
    uint32_t xr[4] = {0u, 0u, 0u, 0u};
    if (c < m) {
      *reinterpret_cast<uint4*>(xr) = __ldg(reinterpret_cast<const uint4*>(x_lane + k0));
    }
    mma_step<0>(acc, xr, wv);
    mma_step<1>(acc, xr, wv);
  }

  // C of one mma: element i of lane sits at row (lane & 1) + (i & 2) + 4 * (lane >> 4) and
  // column (i & 4) + (lane & 2) + (i & 1) of the quad pair's 8x8 tile.
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int i = 0; i < 8; ++i) partial[warp][j * 8 + i][lane] = acc[j][i];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < m * kCols; idx += kSplit * 32) {
    // Inverse of the mapping above for output (row, local column).
    const int row = idx / kCols;
    const int col = idx % kCols;
    const int j = col & 7;
    const int tile_col = (col >> 3) & 7;
    const int element = (tile_col & 5) | (row & 2);
    const int source = (row & 1) | (tile_col & 2) | (((col >> 6) & 3) << 2) | ((row >> 2) << 4);
    float sum = partial[0][j * 8 + element][source];
#pragma unroll
    for (int s = 1; s < kSplit; ++s) sum += partial[s][j * 8 + element][source];
    out[(static_cast<size_t>(row) * heads + head) * n + tile * kCols + col] =
        __float2half_rn(sum);
  }
}

}  // namespace

const SkinnyRange kSkinny = kRange;

OnecatStatus launch_skinny(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                           int32_t k, int32_t n, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(n / kCols) * static_cast<unsigned>(heads);
  head_batched_skinny_kernel<<<grid, kSplit * 32, 0, stream>>>(x, w, out, m, heads, k, n);
  return onecat::sm70::check_kernel_launch("head_batched_skinny_kernel(sm70)");
}

}  // namespace onecat::head_batched

extern "C" OnecatStatus onecat_gemm_fp16_head_batched(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc,
    OnecatStream stream) {
  return onecat::head_batched::run_head_batched(sess, desc, stream);
}

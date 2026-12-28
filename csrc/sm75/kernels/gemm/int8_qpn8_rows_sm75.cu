// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) signed-INT8 QPN8 GEMM of 17 to 64 rows, row-streamed, on
// mma.sync.m16n8k8. A warp owns one 32-column weight tile and every row of the
// CTA, so the weights are read once for all rows.
//
//   * The weights are the A operand (16 output columns x 8 k), the rows the B
//     operand (8 k x 8 rows): a 32-column tile is two m16 blocks and the rows
//     come in blocks of eight.
//   * Weights go from global memory straight into registers (__ldcs), a fixed
//     number of steps ahead of their products.
//   * The rows take one of two ways, chosen by the column tiles a CTA, K and
//     the row blocks (rows_direct). Direct: from global memory straight into
//     registers, as far ahead as the weights, and the main loop has no shared
//     memory and no barrier; with two tiles every unit reads the rows for
//     itself. Ring: staged in shared memory, in two chunks, one barrier per
//     chunk. With two tiles both chunks of the ring are requested before the
//     first is stored, and nothing past K is stored.
//   * No shuffles. With `p` the index of a 16-byte vector of a row (eight k),
//     lane (g, t) = (lane >> 2, lane & 3) takes the vector first + t of a 32-K
//     step: the weights of column g and the values of row g for the same k.
//     Which lane holds which k does not matter to the sum as long as both
//     operands agree.
//   * FP16 group scales multiply the decoded weights in FP16.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/gemm/int8_qpn8_sm75.h"

#include "comm/nvlink_comm_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <atomic>
#include <limits>

namespace onecat::sm75 {
namespace {

constexpr int kColVecs = 4;  // column vectors of a 32-column tile per lane
constexpr int kColBlocks = 2;  // m16 blocks of a 32-column tile

// Signed INT8 QPN8 weights with one FP16 scale per column and 128-K block: the
// weights of one 32-column tile as one lane reads them. A second weight format
// is another type with the same members.
struct Int8Qpn8Source {
  // The column vectors of one step (8 k of each column) and the columns' FP16
  // scales, one register each: an instruction that packed two of them would
  // wait for both loads where they are issued, ahead of their use.
  struct Raw {
    uint2 codes[kColVecs];
    uint32_t scales[kColVecs];
  };

  const uint4* codes;  // the lane's vector of column g, group 0
  const half* scales;  // the scale of column g, block 0
  size_t n_out;

  __device__ __forceinline__ Int8Qpn8Source(const uint4* all_codes,
                                            const half* all_scales, int tile,
                                            int groups, int n, int lane)
      : codes(all_codes + static_cast<size_t>(tile) * groups * 32 +
              (lane >> 2)),
        scales(all_scales + tile * 32 + (lane >> 2)),
        n_out(static_cast<size_t>(n)) {}

  // `piece` is the first 8-k vector of a row this lane covers in the step.
  __device__ __forceinline__ Raw load(int piece) const {
    Raw raw;
    const uint4* const group = codes + static_cast<size_t>(piece >> 1) * 32;
    const size_t block = static_cast<size_t>(piece >> 4) * n_out;
#pragma unroll
    for (int i = 0; i < kColVecs; ++i) {
      // Vector i holds column g + 8 * i of the tile.
      raw.codes[i] = __ldcs(reinterpret_cast<const uint2*>(group + 8 * i) +
                            (piece & 1));
      raw.scales[i] = __half_as_ushort(
          __ldg(scales + block + 8 * i));
    }
    return raw;
  }

  // The four k pairs of column vector `i`, scaled.
  static __device__ __forceinline__ void pairs(const Raw& raw, int i,
                                               uint32_t (&w)[4]) {
    int8x4_to_h2x2(raw.codes[i].x, w[0], w[1]);
    int8x4_to_h2x2(raw.codes[i].y, w[2], w[3]);
    const half2 scale = __half2half2(
        __ushort_as_half(static_cast<uint16_t>(raw.scales[i])));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const half2 v = __hmul2(*reinterpret_cast<const half2*>(&w[p]), scale);
      w[p] = *reinterpret_cast<const uint32_t*>(&v);
    }
  }
};

// Position of a row's vector `piece` among the eight rows of its block: the
// eight vectors a warp stores, and the eight rows and pieces it loads for the
// products, fall on eight different 16-byte bank groups.
__device__ __forceinline__ int ring_swizzle(int row, int piece) {
  return (row ^ (((piece & 3) << 1) | ((piece >> 2) & 1))) & 7;
}

// The rows of one 32-column tile's CTA as one lane holds them in registers: of
// row block r, row 8 * r + g (the last row stands in for those beyond M), the
// vector first + t of each of the kAhead steps in flight. Rows staged in shared
// memory hold nothing.
template <int kRowBlocks, int kAhead, bool kDirect>
struct DirectRows {
  __device__ __forceinline__ DirectRows(const uint4*, int, int, int) {}
};

template <int kRowBlocks, int kAhead>
struct DirectRows<kRowBlocks, kAhead, true> {
  uint4 held[kAhead][kRowBlocks];
  const uint4* a;
  int offset[kRowBlocks];  // the lane's row, in vectors from `a`, plus t

  __device__ __forceinline__ DirectRows(const uint4* rows, int m, int vecs,
                                        int lane)
      : a(rows) {
#pragma unroll
    for (int r = 0; r < kRowBlocks; ++r) {
      offset[r] = min(r * 8 + (lane >> 2), m - 1) * vecs + (lane & 3);
    }
  }

  // Not the weights' __ldcs: measured, these loads are faster through __ldg,
  // most at long K with few row blocks.
  __device__ __forceinline__ void load(int slot, int r, int first) {
    held[slot][r] = __ldg(a + offset[r] + first);
  }
};

// Whether the rows go straight into registers or through the ring, by the
// column tiles of a CTA. With one tile each row vector has one reader and needs
// no staging. With two it has two readers: reading it twice pays off up to a K
// that is longer with more than four row blocks. With three the ring stays.
constexpr bool rows_direct(int units, int k, int row_blocks) {
  return units == 1 || (units == 2 && k <= (row_blocks <= 4 ? 1024 : 12288));
}

// Shared memory of a CTA of kWarps warps. Direct rows leave it to the epilogue,
// which takes the partial tiles (1 KiB per warp and row block) of as many row
// blocks as fit; otherwise it is the ring of two chunks, which the epilogue
// reuses.
template <int kRowBlocks, int kUnits, int kSplit, bool kDirect,
          int kChunkPieces>
constexpr int rows_smem_bytes() {
  constexpr int kWarps = kUnits * kSplit;
  if (!kDirect) return 2 * kChunkPieces * kRowBlocks * 8 * 16;
  constexpr int kFit =
      static_cast<int>(kSm75MaxSharedBytes) / (kWarps * 1024);
  return (kFit < kRowBlocks ? kFit : kRowBlocks) * kWarps * 1024;
}

// grid = (column tiles / kUnits, 1). A CTA of kUnits * kSplit warps: warp
// (unit, s) multiplies the 32-column tile of its unit with every row, for the
// steps s, s + kSplit, ... of the K axis.
template <int kRowBlocks, int kUnits, int kSplit, bool kDirect,
          int kChunkPieces, int kAhead>
__global__ __launch_bounds__(kUnits * kSplit * 32, 1) void
int8_qpn8_rows_sm75_kernel(const uint4* __restrict__ codes,
                           const half* __restrict__ scales,
                           const uint4* __restrict__ a, const MultiOutPod mo,
                           float alpha, int m, int n_out, int k) {
  constexpr int kWarps = kUnits * kSplit;
  constexpr int kThreads = kWarps * 32;
  constexpr int kRows = kRowBlocks * 8;
  // A step of a warp: 32 K, one 8-k vector of a row per lane.
  constexpr int kStepPieces = 4;
  constexpr int kPasses = kChunkPieces / (kStepPieces * kSplit);
  constexpr int kChunkVecs = kChunkPieces * kRows;
  constexpr int kLoads = (kChunkVecs + kThreads - 1) / kThreads;
  constexpr int kLoadsPass = (kLoads + kPasses - 1) / kPasses;
  constexpr int kGroup = kRowBlocks < 4 ? kRowBlocks : 4;
  // Both make the staging cost registers. Twelve warps (three units) have only
  // 168 a thread: there the early request loses time and 56 rows spill.
  constexpr bool kRoom = kUnits < 3;
  static_assert(kPasses >= 1 &&
                kPasses * kStepPieces * kSplit == kChunkPieces);
  using Source = Int8Qpn8Source;

  extern __shared__ __align__(16) char smem[];
  uint4* const ring = reinterpret_cast<uint4*>(smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int unit = warp / kSplit;
  const int s = warp % kSplit;
  const int tiles = n_out >> 5;
  const int vecs = k >> 3;  // 16-byte vectors of one row
  const int first_tile = static_cast<int>(blockIdx.x) * kUnits;
  // A unit beyond the last tile repeats it and stores nothing.
  const int tile = min(first_tile + unit, tiles - 1);
  const Source source(codes, scales, tile, k >> 4, n_out, lane);

  // The ring: 16-byte vector `piece` of row `row` of chunk buffer `buffer`.
  const auto slot = [](int buffer, int row, int piece) {
    return buffer * kChunkVecs + piece * kRows + (row & ~7) +
           ring_swizzle(row, piece);
  };
  // Vector i of the thread's share of a chunk, or zeros past K.
  const auto load_row = [&](int chunk, int i) {
    const int index = tid + i * kThreads;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (index < kChunkVecs) {
      const int piece = chunk * kChunkPieces + index % kChunkPieces;
      const int row = min(index / kChunkPieces, m - 1);
      if (piece < vecs) v = __ldg(a + static_cast<size_t>(row) * vecs + piece);
    }
    return v;
  };
  // No product reads past K, so with kRoom nothing is stored there.
  const auto store_row = [&](int chunk, int i, const uint4& v) {
    const int index = tid + i * kThreads;
    if (index < kChunkVecs) {
      const int piece = index % kChunkPieces;
      if (!kRoom || chunk * kChunkPieces + piece < vecs) {
        ring[slot(chunk & 1, index / kChunkPieces, piece)] = v;
      }
    }
  };

  typename Source::Raw weights[kAhead];
  uint4 next[kLoadsPass];
  DirectRows<kRowBlocks, kAhead, kDirect> direct(a, m, vecs, lane);
  if constexpr (kDirect) {
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const int first = (i * kSplit + s) * kStepPieces;
      if (first < vecs) {
        weights[i] = source.load(first + t);
#pragma unroll
        for (int r = 0; r < kRowBlocks; ++r) direct.load(i, r, first);
      }
    }
  } else {
    uint4 v[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) v[i] = load_row(0, i);
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const int piece = (i * kSplit + s) * kStepPieces;
      if (piece < vecs) weights[i] = source.load(piece + t);
    }
    // The first store waits for memory: what is to be out early goes before it.
    if constexpr (kRoom) {
#pragma unroll
      for (int i = 0; i < kLoadsPass; ++i) next[i] = load_row(1, i);
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) store_row(0, i, v[i]);
    if constexpr (!kRoom) {
#pragma unroll
      for (int i = 0; i < kLoadsPass; ++i) next[i] = load_row(1, i);
    }
    __syncthreads();
  }

  // c0/c1: column g of the m16 block, rows 2t / 2t + 1 of the 8-row block;
  // c2/c3: column g + 8, same rows.
  float acc[kColBlocks][kRowBlocks][4];
#pragma unroll
  for (int j = 0; j < kColBlocks; ++j) {
#pragma unroll
    for (int r = 0; r < kRowBlocks; ++r) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][r][c] = 0.0f;
    }
  }

  // Products of the step that starts at vector `first` of a row.
  const auto multiply = [&](int first, int chunk, int ahead) {
    const int ahead_first = first + kAhead * kSplit * kStepPieces;
    uint32_t w[kColVecs][4];
#pragma unroll
    for (int i = 0; i < kColVecs; ++i) Source::pairs(weights[ahead], i, w[i]);
    // The raw vectors are decoded: their registers take the next step.
    if (ahead_first < vecs) weights[ahead] = source.load(ahead_first + t);
    const int piece = (first + t) % kChunkPieces;
    const uint4* const x = ring + slot(chunk & 1, g, piece);
#pragma unroll
    for (int r0 = 0; r0 < kRowBlocks; r0 += kGroup) {
      uint4 rows[kGroup];
#pragma unroll
      for (int r = 0; r < kGroup; ++r) {
        if (r0 + r < kRowBlocks) {
          if constexpr (kDirect) {
            rows[r] = direct.held[ahead][r0 + r];
          } else {
            rows[r] = x[(r0 + r) * 8];
          }
        }
      }
      // The held vectors are taken: their registers take the next step.
      if constexpr (kDirect) {
        if (ahead_first < vecs) {
#pragma unroll
          for (int r = 0; r < kGroup; ++r) {
            if (r0 + r < kRowBlocks) direct.load(ahead, r0 + r, ahead_first);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kGroup; ++r) {
#pragma unroll
        for (int j = 0; j < kColBlocks; ++j) {
          if (r0 + r < kRowBlocks) {
            float(&c)[4] = acc[j][r0 + r];
            mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], w[2 * j][0],
                                w[2 * j + 1][0], rows[r].x);
            mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], w[2 * j][1],
                                w[2 * j + 1][1], rows[r].y);
            mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], w[2 * j][2],
                                w[2 * j + 1][2], rows[r].z);
            mma_m16n8k8_f16_f32(c[0], c[1], c[2], c[3], w[2 * j][3],
                                w[2 * j + 1][3], rows[r].w);
          }
        }
      }
    }
  };

  const int all = ceil_div(vecs, kChunkPieces) * kPasses;
#pragma unroll 1
  for (int it0 = 0; it0 < all; it0 += kAhead) {
#pragma unroll
    for (int ahead = 0; ahead < kAhead; ++ahead) {
      const int it = it0 + ahead;
      if (it >= all) break;
      const int chunk = it / kPasses;
      if constexpr (!kDirect) {
        const int store0 = (it % kPasses) * kLoadsPass;
        const int load0 = ((it + 1) % kPasses) * kLoadsPass;
        const int load_chunk = (it + 1) / kPasses + 1;
#pragma unroll
        for (int i = 0; i < kLoadsPass; ++i) {
          if (store0 + i < kLoads) store_row(chunk + 1, store0 + i, next[i]);
        }
#pragma unroll
        for (int i = 0; i < kLoadsPass; ++i) {
          if (load0 + i < kLoads) next[i] = load_row(load_chunk, load0 + i);
        }
      }
      const int first = (it * kSplit + s) * kStepPieces;
      if (first < vecs) multiply(first, chunk, ahead);
      if constexpr (!kDirect) {
        if (it % kPasses == kPasses - 1) __syncthreads();
      }
    }
  }

  // Epilogue: every warp stores its partial tile to shared memory, `kAtOnce`
  // row blocks at a time, and the threads sum the kSplit parts and store four
  // columns each. A warp's tile takes 1 KiB per row block, [row][x / 4][x % 4]
  // with x the column in the tile.
  constexpr int kFit =
      rows_smem_bytes<kRowBlocks, kUnits, kSplit, kDirect, kChunkPieces>() /
      (kWarps * 1024);
  constexpr int kAtOnce = kFit < kRowBlocks ? kFit : kRowBlocks;
  static_assert(kAtOnce >= 1);
  float4* const part = reinterpret_cast<float4*>(smem);
#pragma unroll
  for (int r0 = 0; r0 < kRowBlocks; r0 += kAtOnce) {
    // The ring (or the parts of the previous round) is still being read.
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kAtOnce; ++r) {
      if (r0 + r < kRowBlocks) {
        float* const own = reinterpret_cast<float*>(
            part + ((r * kUnits + unit) * kSplit + s) * 64);
#pragma unroll
        for (int j = 0; j < kColBlocks; ++j) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int x = 16 * j + 8 * hi + g;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              own[(2 * t + e) * 32 + x] = acc[j][r0 + r][2 * hi + e];
            }
          }
        }
      }
    }
    __syncthreads();
    const int rounds = kAtOnce < kRowBlocks - r0 ? kAtOnce : kRowBlocks - r0;
    const int elements = rounds * kUnits * 64;
#pragma unroll 1
    for (int e = tid; e < elements; e += kThreads) {
      const int r_tile = e >> 6;  // row block of the round and unit
      const int in_tile = e & 63;
      const int r = r_tile / kUnits;
      const int out_tile = first_tile + r_tile % kUnits;
      const int row = (r0 + r) * 8 + (in_tile >> 3);
      if (row >= m || out_tile >= tiles) continue;
      const float4* const p = part + r_tile * kSplit * 64 + in_tile;
      float4 f = p[0];
#pragma unroll
      for (int i = 1; i < kSplit; ++i) {
        const float4 z = p[i * 64];
        f.x += z.x;
        f.y += z.y;
        f.z += z.z;
        f.w += z.w;
      }
      half* dst;
      int stride;
      int col0;
      qpn_resolve_tile(mo, out_tile * 32, dst, stride, col0);
      const half2 lo = __floats2half2_rn(f.x * alpha, f.y * alpha);
      const half2 hi = __floats2half2_rn(f.z * alpha, f.w * alpha);
      *reinterpret_cast<uint2*>(dst + static_cast<size_t>(row) * stride +
                                col0 + (in_tile & 7) * 4) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                     *reinterpret_cast<const uint32_t*>(&hi));
    }
  }
}

struct RowsCall {
  const uint4* codes;
  const half* scales;
  const uint4* a;
  MultiOutPod mo;
  float alpha;
  int m, n_out, k, device;
  cudaStream_t stream;
};

template <int kRowBlocks, int kUnits, int kSplit, bool kDirect,
          int kChunkPieces = 32, int kAhead = 2>
OnecatStatus launch_kernel(const RowsCall& call) {
  constexpr int kSmem =
      rows_smem_bytes<kRowBlocks, kUnits, kSplit, kDirect, kChunkPieces>();
  static_assert(kSmem <= kSm75MaxSharedBytes);
  static std::atomic<uint32_t> devices{0u};
  if ((devices.load(std::memory_order_relaxed) >> call.device & 1u) == 0u) {
    const cudaError_t err = cudaFuncSetAttribute(
        int8_qpn8_rows_sm75_kernel<kRowBlocks, kUnits, kSplit, kDirect,
                                   kChunkPieces, kAhead>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (err != cudaSuccess) {
      return onecat::detail::check_cuda(err, "launch_int8_qpn8_rows_sm75");
    }
    devices.fetch_or(1u << call.device, std::memory_order_relaxed);
  }
  const dim3 grid(ceil_div(call.n_out / 32, kUnits), 1);
  int8_qpn8_rows_sm75_kernel<kRowBlocks, kUnits, kSplit, kDirect,
                             kChunkPieces, kAhead>
      <<<grid, kUnits * kSplit * 32, kSmem, call.stream>>>(
          call.codes, call.scales, call.a, call.mo, call.alpha, call.m,
          call.n_out, call.k);
  return check_kernel_launch("int8_qpn8_rows_sm75_kernel");
}

// Column tiles the busiest SM works through with `units` tiles a CTA.
inline int tiles_per_sm(int tiles, int units, int sms) {
  return units * ceil_div(ceil_div(tiles, units), sms);
}

// The kernel of this CTA shape with the rows' way that rows_direct names. No
// ring instance is built for a shape that never takes it.
template <int kRowBlocks, int kUnits, int kSplit>
OnecatStatus launch_rows_way(const RowsCall& call) {
  if constexpr (!rows_direct(kUnits, std::numeric_limits<int>::max(),
                             kRowBlocks)) {
    if (!rows_direct(kUnits, call.k, kRowBlocks)) {
      return launch_kernel<kRowBlocks, kUnits, kSplit, false>(call);
    }
  }
  return launch_kernel<kRowBlocks, kUnits, kSplit, true>(call);
}

// Up to one tile per SM: one tile a CTA and eight warps. Beyond, two or three
// tiles a CTA of four warps each, whichever leaves the busiest SM less to do.
template <int kRowBlocks>
OnecatStatus launch_shape(const RowsCall& call, int sms) {
  const int tiles = call.n_out / 32;
  if (tiles <= sms) return launch_rows_way<kRowBlocks, 1, 8>(call);
  if (tiles_per_sm(tiles, 3, sms) < tiles_per_sm(tiles, 2, sms)) {
    // Twelve warps leave 168 registers a thread. 64 rows fit them without
    // spilling only with the weights one step ahead.
    return launch_kernel<kRowBlocks, 3, 4, false, 32,
                         kRowBlocks == 8 ? 1 : 2>(call);
  }
  return launch_rows_way<kRowBlocks, 2, 4>(call);
}

}  // namespace

bool int8_qpn8_rows_serves(const void* a_fp16, const MultiOutPod& mo,
                           int32_t m, int32_t n, int32_t k) {
  // Below K 1024 the tiled kernels are faster at some N.
  if (m < 17 || m > 64 || n < 1024 || n % 32 != 0 || k < 1024 || k % 128 != 0 ||
      (reinterpret_cast<uintptr_t>(a_fp16) & 15u) != 0u) {
    return false;
  }
  const half* const outs[] = {mo.o0, mo.o1, mo.o2, mo.o3, mo.o4};
  const int widths[] = {mo.w0, mo.w1, mo.w2, mo.w3, mo.w4};
  for (int i = 0; i < mo.num_outs; ++i) {
    if (outs[i] == nullptr || widths[i] % 32 != 0 ||
        (reinterpret_cast<uintptr_t>(outs[i]) & 7u) != 0u) {
      return false;
    }
  }
  return true;
}

OnecatStatus launch_int8_qpn8_rows(const half* a_fp16, const void* codes,
                                   const half* scales_f16,
                                   const MultiOutPod& mo, int32_t m, int32_t n,
                                   int32_t k, float alpha,
                                   OnecatStream stream) {
  RowsCall call{};
  call.codes = static_cast<const uint4*>(codes);
  call.scales = scales_f16;
  call.a = reinterpret_cast<const uint4*>(a_fp16);
  call.mo = mo;
  call.alpha = alpha;
  call.m = m;
  call.n_out = n;
  call.k = k;
  call.device = onecat::detail::unwrap_stream_device(stream);
  call.stream = onecat::detail::unwrap_stream(stream);
  int32_t sms = 0;
  if (const OnecatStatus status = onecat::comm::query_onecat_stream_sm_count(
          call.device, stream, &sms);
      status != ONECAT_OK) {
    return status;
  }
  switch (ceil_div(m, 8)) {
    case 3:
      return launch_shape<3>(call, sms);
    case 4:
      return launch_shape<4>(call, sms);
    case 5:
      return launch_shape<5>(call, sms);
    case 6:
      return launch_shape<6>(call, sms);
    case 7:
      return launch_shape<7>(call, sms);
    case 8:
      return launch_shape<8>(call, sms);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::sm75

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Dense NVFP4 (QPN2) products of 17 to 512 rows, without a gate (SM70).
//
// The same plan as nvfp4_rows_sm70.cu: activations by the chunk in shared
// memory, weights from global memory straight into registers, one long basic
// block. There a warp multiplies all rows of the block by one tile of 32
// columns. Each number it reads of a row then serves two multiplications, and
// shared memory cannot feed the tensor cores. Here a warp takes two to four
// tiles of columns and at most 40 rows, `kGroups` groups of warps share the
// block's rows, and the ten sizes of a block let one or two waves of them do a
// product.
//
// Every group of warps unpacks the weights for itself. With 24 rows and more
// that costs less than to store them for the others.
//
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

// Volta only: a block of Turing has less shared memory than these take.
#if !defined(ONECAT_TARGET_SM75)

#include <atomic>
#include <type_traits>

#include "nvfp4_rows_sm70.cuh"

namespace onecat::sm70::dense_detail {

namespace {

constexpr int kSms = 80;
constexpr int kChunk = 16;           // groups of 16 inputs in a chunk
constexpr int kPieces = 2 * kChunk;  // a row's part of it, 16 bytes each

constexpr int cmin(int a, int b) { return a < b ? a : b; }
constexpr int cmax(int a, int b) { return a > b ? a : b; }

// Row tiles whose sums a group of warps adds up at a time: 1 KB for a tile of
// rows and columns and each of the warps that share it, and at most 96 KB.
constexpr int sum_tiles(int row_tiles, int groups, int s, int columns) {
  return cmin(row_tiles, 96 / (groups * s * columns));
}

struct TilesArgs {
  const uint2* codes;
  const uint8_t* scales;
  const uint4* a;
  MultiOutPod mo;
  float global_scale;
  int m, n_out, k;
};

// A block: kGroups groups of S warps. A group has RT * 8 rows, its warps share
// the inputs, and a warp has Columns tiles of 32 columns. It reads weights
// kAhead steps ahead, and kPass steps are an iteration.
template <int RT, int kGroups, int S, int Columns, int kPass>
__global__ __launch_bounds__(kGroups* S * 32, 1) void nvfp4_tiles_sm70_kernel(
    const TilesArgs d) {
  constexpr int kAhead = kPass;
  constexpr int kWarps = kGroups * S;
  constexpr int kRows = kGroups * RT * 8;
  constexpr int kPasses = kChunk / S / kPass;            // of a chunk
  constexpr int kLoads = (kRows + kWarps - 1) / kWarps;  // rows, a chunk
  constexpr int kLoadsPass = (kLoads + kPasses - 1) / kPasses;
  constexpr int kChunkVecs = kPieces * kRows;
  static_assert(S >= 4 && kPasses * kPass * S == kChunk);

  extern __shared__ char smem[];
  uint4* const ring = reinterpret_cast<uint4*>(smem);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned s = warp % S;
  const unsigned warp_group = warp / S;
  const unsigned tiles = static_cast<unsigned>(d.n_out) >> 5;
  const unsigned groups = static_cast<unsigned>(d.k) >> 4;
  const unsigned vecs = static_cast<unsigned>(d.k) >> 3;
  const unsigned row0 = blockIdx.y * kRows;
  const unsigned last_row = static_cast<unsigned>(d.m) - 1u;

  // A tile past the last one repeats it and is not stored.
  const uint2* code[Columns];
  const uint8_t* scale[Columns];
#pragma unroll
  for (int c = 0; c < Columns; ++c) {
    const size_t tile = min(blockIdx.x * Columns + c, tiles - 1u);
    const size_t at = (tile * groups + s) * 32u + lane;
    code[c] = d.codes + at;
    scale[c] = d.scales + at;
  }

  // As in nvfp4_rows_sm70.cu: rows warp, warp + kWarps, ... of a chunk, the
  // last row for those that are not there, and turned so that no bank is hit
  // twice.
  auto row_of = [&](int load) {
    const unsigned r = warp + static_cast<unsigned>(load) * kWarps;
    return load == kLoads - 1 && r >= kRows ? r - kRows : r;
  };
  auto ring_at = [&](int load) {
    const unsigned r = row_of(load);
    return lane * kRows + (r & ~7u) + ((r ^ lane) & 7u);
  };
  auto input_at = [&](int load) {
    return min(row0 + row_of(load), last_row) * vecs + lane;
  };
  auto load_checked = [&](uint4& v, int load, unsigned piece) {
    v = make_uint4(0u, 0u, 0u, 0u);
    if (piece + lane < vecs) v = __ldg(d.a + (input_at(load) + piece));
  };

  uint2 q[kAhead][Columns];
  uint32_t sc[kAhead][Columns];
  uint4 next[kLoadsPass];
  {
    uint4 v[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) load_checked(v[i], i, 0u);
#pragma unroll
    for (int p = 0; p < kAhead; ++p) {
#pragma unroll
      for (int c = 0; c < Columns; ++c) {
        q[p][c] = __ldcs(code[c] + p * S * 32);
        sc[p][c] = __ldcs(scale[c] + p * S * 32);
      }
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) ring[ring_at(i)] = v[i];
#pragma unroll
    for (int i = 0; i < kLoadsPass; ++i) load_checked(next[i], i, kPieces);
  }
  __syncthreads();

  MmaAcc8 acc[RT][Columns];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
#pragma unroll
    for (int c = 0; c < Columns; ++c) acc[r][c].zero();
  }
  // The first of the group's rows that this lane multiplies, in both halves of
  // the warp's 16 inputs.
  const int j8 = qpn8_col_from_lane(static_cast<int>(lane)) & 7;
  const uint4* const half0 = ring + (2 * s) * kRows + warp_group * RT * 8 +
                             (j8 ^ static_cast<int>((2 * s) & 7u));
  const uint4* const half1 = ring + (2 * s + 1) * kRows + warp_group * RT * 8 +
                             (j8 ^ static_cast<int>((2 * s + 1) & 7u));

  // One iteration. `near_end` is the copy of the loop that asks before every
  // load whether it is still inside the matrix.
  auto iterate = [&](unsigned it,
                     auto near_end) __attribute__((always_inline)) {
    constexpr bool kNearEnd = decltype(near_end)::value;
    const unsigned chunk = it / kPasses;
    const int store0 = static_cast<int>(it % kPasses) * kLoadsPass;
    const int load0 = static_cast<int>((it + 1u) % kPasses) * kLoadsPass;
    const unsigned load_piece = ((it + 1u) / kPasses + 1u) * kPieces;
    const unsigned at =
        (chunk & 1u) * kChunkVecs + (it % kPasses) * (kPass * 2 * S * kRows);
    const unsigned other = ((chunk & 1u) ^ 1u) * kChunkVecs;
#pragma unroll
    for (int i = 0; i < kLoadsPass; ++i) {
      if (store0 + i < kLoads) ring[ring_at(store0 + i) + other] = next[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsPass; ++i) {
      if (load0 + i < kLoads) {
        if (kNearEnd) {
          load_checked(next[i], load0 + i, load_piece);
        } else {
          next[i] = __ldg(d.a + (input_at(load0 + i) + load_piece));
        }
      }
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
      code[c] += kPass * S * 32;
      scale[c] += kPass * S * 32;
    }
#pragma unroll
    for (int p = 0; p < kPass; ++p) {
      const unsigned group = (it * kPass + p) * S + s;
      if (kNearEnd && group >= groups) break;
      half2 sh[Columns];
      uint32_t high[Columns];
#pragma unroll
      for (int c = 0; c < Columns; ++c) {
        sh[c] = fp8_e4m3_to_half2_pow7_dup(static_cast<uint8_t>(sc[p][c]));
        high[c] = q[p][c].y;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[Columns][4];
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
          unpack_e2m1x8(h == 0 ? q[p][c].x : high[c], sh[c], w[c]);
        }
        if (h == 0) {
          // The weights of the next iteration, into the registers just read.
#pragma unroll
          for (int c = 0; c < Columns; ++c) {
            if (!kNearEnd || group + kAhead * S < groups) {
              q[p][c] = __ldcs(code[c] + p * S * 32);
              sc[p][c] = __ldcs(scale[c] + p * S * 32);
            }
          }
        }
        const uint4* const from =
            (h == 0 ? half0 : half1) + at + p * (2 * S * kRows);
        uint4 v[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) v[r] = from[r * 8];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
          for (int c = 0; c < Columns; ++c) {
            acc[r][c].mma(v[r].x, v[r].y, w[c][0], w[c][1]);
          }
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
          for (int c = 0; c < Columns; ++c) {
            acc[r][c].mma(v[r].z, v[r].w, w[c][2], w[c][3]);
          }
        }
      }
    }
    if (it % kPasses == kPasses - 1) __syncthreads();
  };
  const int whole = (static_cast<int>(groups / kChunk) - 1) * kPasses - 1;
  const unsigned all =
      ceil_div(groups, static_cast<unsigned>(kChunk)) * kPasses;
  unsigned it = 0;
#pragma unroll 1
  for (; static_cast<int>(it) < whole; ++it) iterate(it, std::false_type{});
#pragma unroll 1
  for (; it < all; ++it) iterate(it, std::true_type{});

  // The sums over the inputs meet in shared memory, [row tile of the block]
  // [column tile][s] of 1 KB each, and the threads of the block add them up.
  constexpr int kAtOnce = sum_tiles(RT, kGroups, S, Columns);
  float4* const part = reinterpret_cast<float4*>(smem);
  const float gs = d.global_scale * 128.0f;
#pragma unroll
  for (int r0 = 0; r0 < RT; r0 += kAtOnce) {
    if (r0 > 0) __syncthreads();
#pragma unroll
    for (int r = 0; r < kAtOnce; ++r) {
#pragma unroll
      for (int c = 0; c < Columns; ++c) {
        if (r0 + r < RT) {
          acc[r0 + r][c].template store_smem_tile<32>(
              reinterpret_cast<float*>(
                  part +
                  (((warp_group * kAtOnce + r) * Columns + c) * S + s) * 64),
              0, static_cast<int>(lane));
        }
      }
    }
    __syncthreads();
    constexpr int kElements = kGroups * kAtOnce * Columns * 64;
#pragma unroll 1
    for (int e = threadIdx.x; e < kElements; e += kWarps * 32) {
      const int tile = e >> 6, in_tile = e & 63;
      const int row_tile = tile / Columns;
      const int r = r0 + row_tile % kAtOnce;  // of its group of warps
      const int row = static_cast<int>(row0) +
                      (row_tile / kAtOnce * RT + r) * 8 + (in_tile >> 3);
      const int col =
          (static_cast<int>(blockIdx.x) * Columns + tile % Columns) * 32;
      if (r >= RT || row >= d.m || col >= d.n_out) continue;
      const float4* const p = part + tile * S * 64 + in_tile;
      float4 v = p[0];
#pragma unroll
      for (int i = 1; i < S; ++i) {
        const float4 z = p[i * 64];
        v.x += z.x;
        v.y += z.y;
        v.z += z.z;
        v.w += z.w;
      }
      half* dst;
      int stride;
      int col0;
      resolve_out_tile(d.mo, col, dst, stride, col0);
      *reinterpret_cast<uint2*>(dst + static_cast<size_t>(row) * stride + col0 +
                                (in_tile & 7) * 4) =
          make_uint2(pack_h2_u32(__floats2half2_rn(v.x * gs, v.y * gs)),
                     pack_h2_u32(__floats2half2_rn(v.z * gs, v.w * gs)));
    }
  }
}

template <int RT, int kGroups, int S, int Columns, int kPass>
OnecatStatus launch(const TilesArgs& d, cudaStream_t stream) {
  constexpr int kRows = kGroups * RT * 8;
  constexpr int kSmem =
      cmax(2 * kPieces * kRows * 16,
           kGroups * sum_tiles(RT, kGroups, S, Columns) * Columns * S * 1024);
  static_assert(kSmem <= 96 * 1024);
  const auto kernel = nvfp4_tiles_sm70_kernel<RT, kGroups, S, Columns, kPass>;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device > 31) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  // The limit belongs to the kernel on one device: set once on each.
  static std::atomic<uint32_t> devices{0u};
  if ((devices.load(std::memory_order_relaxed) >> device & 1u) == 0u) {
    const cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (err != cudaSuccess) {
      return onecat::detail::check_cuda(err, "launch_nvfp4_tiles");
    }
    devices.fetch_or(1u << device, std::memory_order_relaxed);
  }
  const dim3 grid(ceil_div(d.n_out, Columns * 32), ceil_div(d.m, kRows));
  kernel<<<grid, kGroups * S * 32, kSmem, stream>>>(d);
  return check_kernel_launch("nvfp4_tiles_sm70_kernel");
}

// A block's size, and microseconds on a V100-SXM2 at 1530 MHz: once a launch, a
// wave for a thousand inputs and once a wave. A wave that is not full takes the
// share `least`, and the rest of it in proportion. Fitted to 1,470 products of
// 512 to 7,680 columns, 512 to 8,192 inputs and 17 to 512 rows; off by 3 to 6%.
struct Shape {
  int rows, columns;
  float once, inputs, wave, least;
  OnecatStatus (*launch)(const TilesArgs&, cudaStream_t);
};
constexpr Shape kShapes[] = {
    {24, 64, 4.5f, 4.17f, 2.7f, 0.80f, launch<3, 1, 8, 2, 2>},
    {32, 64, 4.3f, 5.23f, 3.2f, 0.85f, launch<4, 1, 8, 2, 2>},
    {64, 64, 2.8f, 9.88f, 4.4f, 0.90f, launch<4, 2, 4, 2, 2>},
    {24, 96, 4.2f, 5.62f, 3.7f, 0.80f, launch<3, 1, 8, 3, 2>},
    {32, 96, 4.1f, 7.76f, 3.9f, 0.80f, launch<4, 1, 8, 3, 2>},
    {40, 96, 4.2f, 8.65f, 5.1f, 0.80f, launch<5, 1, 8, 3, 2>},
    {48, 96, 3.8f, 11.14f, 4.6f, 0.90f, launch<3, 2, 4, 3, 2>},
    {64, 96, 2.8f, 13.30f, 5.8f, 0.90f, launch<4, 2, 4, 3, 2>},
    {48, 128, 5.5f, 14.95f, 4.3f, 0.85f, launch<3, 2, 4, 4, 2>},
    {64, 128, 2.4f, 18.36f, 6.4f, 0.95f, launch<4, 2, 4, 4, 1>},
};

float estimate(const Shape& s, int m, int n_out, int k) {
  const int blocks = ceil_div(m, s.rows) * ceil_div(n_out, s.columns);
  const int waves = ceil_div(blocks, kSms);
  const float last = static_cast<float>(blocks - (waves - 1) * kSms) / kSms;
  const float in_waves =
      waves == 1 ? 1.0f : waves - 1 + s.least + (1.0f - s.least) * last;
  return s.once + in_waves * (s.inputs * 1e-3f * k + s.wave);
}

}  // namespace

bool nvfp4_tiles_take(int n_out, int m, int k) {
  const int tiles = n_out / 32;
  if (m < 17 || m > 512) return false;
  if (tiles <= 80) return m >= 32;
  // The blocks of a short product have hardly begun when they end.
  if (k <= 1536 && m > 176) return false;
  if (tiles <= 160) return m <= 32 || m > 48;
  return m <= 24 || (m > 56 && m <= 88) || m > 112;
}

OnecatStatus launch_nvfp4_tiles(const uint8_t* codes, const uint8_t* scales,
                                float global_scale, const half* a_fp16,
                                const MultiOutPod& mo, int m, int n_out, int k,
                                cudaStream_t stream) {
  uintptr_t out_bits = 0u;
  for (int i = 0; i < mo.num_outs; ++i) {
    out_bits |= reinterpret_cast<uintptr_t>(mo.outs[i]);
  }
  if (a_fp16 == nullptr || (reinterpret_cast<uintptr_t>(a_fp16) & 15u) != 0u ||
      (out_bits & 7u) != 0u || m < 1 || n_out % 32 != 0 || k % 128 != 0 ||
      k < 256) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const Shape* best = &kShapes[0];
  for (const Shape& s : kShapes) {
    if (estimate(s, m, n_out, k) < estimate(*best, m, n_out, k)) best = &s;
  }
  TilesArgs d{};
  d.codes = reinterpret_cast<const uint2*>(codes);
  d.scales = scales;
  d.a = reinterpret_cast<const uint4*>(a_fp16);
  d.mo = mo;
  d.global_scale = global_scale;
  d.m = m;
  d.n_out = n_out;
  d.k = k;
  return best->launch(d, stream);
}

}  // namespace onecat::sm70::dense_detail

#endif  // !ONECAT_TARGET_SM75

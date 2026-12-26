// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Dense NVFP4 (QPN2) GEMM of 17 to 512 rows (SM70).
//
// One m8n8k4 multiply is four machine instructions of two cycles each on a
// warp scheduler, so the tensor cores need half of all issue slots, and there
// is room for about four other instructions beside each multiply. This kernel
// is built around that:
//   - A warp multiplies all row tiles (up to 8 tiles of 8 rows) by its column
//     tile, or by the two of the gate and of the up projection, so a weight is
//     loaded and unpacked once.
//   - The activations of a chunk (256 inputs of all rows) lie in shared memory
//     before the chunk begins. The next chunk is stored beside the
//     multiplications of this one, and the one after it is on its way in
//     registers. A block waits once a chunk.
//   - Weights go from global memory straight into registers, two steps ahead.
//   - The loop is one basic block and stays below 768 instructions, which is
//     what the first instruction cache holds.
// The warps of a column tile share its K; their sums meet in shared memory, so
// there is no second launch and no workspace. A row's bits depend neither on
// the number of rows nor on its place among them.
//
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <atomic>
#include <type_traits>

#include "nvfp4_rows_sm70.cuh"

namespace onecat::sm70::dense_detail {

namespace {

constexpr int kChunk = 16;           // groups of 16 inputs in a chunk
constexpr int kPieces = 2 * kChunk;  // a row's part of it, 16 bytes each
constexpr int kAhead = 2;            // steps between a weight's load and use
constexpr int kMaxRows = 64;         // rows of a block

constexpr int cmin(int a, int b) { return a < b ? a : b; }
constexpr int cmax(int a, int b) { return a > b ? a : b; }

// Row tiles whose sums are added up at a time. A warp's 8 x 32 sums take 1 KB
// a column tile, and a block has at most 96 KB (keep <= 84 KB dynamic SMEM).
constexpr int sum_tiles(int row_tiles, int warps, bool gated) {
  return cmin(row_tiles, (gated ? 32 : 84) / warps);
}

// Eight E2M1 weights in QPN2 order to four pairs in FP16, times their scale. A
// nibble's sign has to stand four places above its three other bits: the even
// nibbles get it moved up, the odd ones get the rest moved down.
__device__ __forceinline__ void unpack8(uint32_t p, half2 scale,
                                        uint32_t (&w)[4]) {
  constexpr uint32_t kBits = 0x8E008E00u;
  constexpr uint32_t kEvenSign = 0x40404040u;
  constexpr uint32_t kOddSign = 0x80808080u;
  const uint32_t up = p << 3;
  const uint32_t down = p >> 3;
  const uint32_t even = (up & kEvenSign) | (p & ~kEvenSign);
  const uint32_t odd = (p & kOddSign) | (down & ~kOddSign);
  const uint32_t v[4] = {(even << 9) & kBits, (odd << 8) & kBits,
                         (even << 1) & kBits, odd & kBits};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[i] = pack_h2_u32(__hmul2(*reinterpret_cast<const half2*>(&v[i]), scale));
  }
}

// A block has `Units` units of S warps, a unit one output tile of 32 columns:
// one column tile of the weight, or two (gate and up) if Gated. Warp s of a
// unit takes every S-th group of 16 inputs. blockIdx.y counts slices of RT * 8
// rows.
template <int RT, int Units, int S, bool Gated, int PushWorld = 0>
__global__ __launch_bounds__(Units* S * 32, 1) void nvfp4_rows_sm70_kernel(
    const uint2* __restrict__ codes, const uint8_t* __restrict__ scales,
    const uint4* __restrict__ a, const MultiOutPod mo,
    half* __restrict__ out_k16, DirectPushMailbox mb, float global_scale, int m,
    int n_out, int k) {
  static_assert(!(Gated && PushWorld > 0));
  constexpr int C = Gated ? 2 : 1;  // column tiles of a warp
  constexpr int kWarps = Units * S;
  constexpr int kRows = RT * 8;
  constexpr int kSteps = kChunk / S;         // of a warp in a chunk
  constexpr int kPass = Gated ? 2 : kSteps;  // of a warp in an iteration
  constexpr int kPasses = kSteps / kPass;    // iterations of a chunk
  constexpr int kLoads = (kRows + kWarps - 1) / kWarps;  // rows, a chunk
  constexpr int kLoadsPass = (kLoads + kPasses - 1) / kPasses;
  constexpr int kChunkVecs = kPieces * kRows;
  // Row tiles loaded at a time: fewer where the registers would run out.
  constexpr int kGroup = RT == 8 ? 2 : RT == 7 && !Gated ? 4 : RT;
  static_assert(kPass % kAhead == 0);

  extern __shared__ char smem[];
  __shared__ uint32_t s_dp_slot;
  if constexpr (PushWorld > 0) {
    if (threadIdx.x == 0u) {
      s_dp_slot = (dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
    }
  }
  uint4* const ring = reinterpret_cast<uint4*>(smem);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned unit = warp / S;
  const unsigned s = warp % S;
  const unsigned tiles = static_cast<unsigned>(n_out) >> 5;
  const unsigned groups = static_cast<unsigned>(k) >> 4;
  const unsigned vecs = static_cast<unsigned>(k) >> 3;
  const unsigned row0 = blockIdx.y * kRows;
  const unsigned last_row = static_cast<unsigned>(m) - 1u;

  // A unit past the last tile repeats it and writes nothing.
  const uint2* code[C];
  const uint8_t* scale[C];
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const size_t tile = static_cast<size_t>(
        min(blockIdx.x * Units + unit, tiles - 1u) + c * tiles);
    const size_t at = (tile * groups + s) * 32u + lane;
    code[c] = codes + at;
    scale[c] = scales + at;
  }

  // A warp brings in rows warp, warp + kWarps, ... of a chunk, 512 bytes each.
  // The last row stands in for rows that are not there. In shared memory the
  // low bits of row and piece are swizzled, so that neither the store of a row
  // nor the load of a column hits a bank twice.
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
    if (piece + lane < vecs) v = __ldg(a + (input_at(load) + piece));
  };

  uint2 q[kAhead][C];
  uint32_t sc[kAhead][C];
  uint4 next[kLoadsPass];
  {
    uint4 v[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) load_checked(v[i], i, 0u);
#pragma unroll
    for (int p = 0; p < kAhead; ++p) {
#pragma unroll
      for (int c = 0; c < C; ++c) {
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

  MmaAcc8 acc[RT][C];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
#pragma unroll
    for (int c = 0; c < C; ++c) acc[r][c].zero();
  }
  const int j8 = qpn8_col_from_lane(static_cast<int>(lane)) & 7;
  const uint4* const half0 =
      ring + (2 * s) * kRows + (j8 ^ static_cast<int>((2 * s) & 7u));
  const uint4* const half1 =
      ring + (2 * s + 1) * kRows + (j8 ^ static_cast<int>((2 * s + 1) & 7u));

  // One iteration: kPass steps. `near_end` is the copy of the loop that asks
  // before every load whether it is still inside the matrix.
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
          next[i] = __ldg(a + (input_at(load0 + i) + load_piece));
        }
      }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
      code[c] += kPass * S * 32;
      scale[c] += kPass * S * 32;
    }
#pragma unroll
    for (int p = 0; p < kPass; ++p) {
      const unsigned group = (it * kPass + p) * S + s;
      if (kNearEnd && group >= groups) break;
      const int slot = p % kAhead;
      half2 sh[C];
      uint32_t high[C];
#pragma unroll
      for (int c = 0; c < C; ++c) {
        sh[c] = fp8_e4m3_to_half2_pow7_dup(static_cast<uint8_t>(sc[slot][c]));
        high[c] = q[slot][c].y;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[C][4];
#pragma unroll
        for (int c = 0; c < C; ++c) {
          unpack8(h == 0 ? q[slot][c].x : high[c], sh[c], w[c]);
        }
        if (h == 0) {
          // The weights of kAhead steps later, into the registers just read.
          constexpr int kBack = (kAhead - kPass) * S * 32;
#pragma unroll
          for (int c = 0; c < C; ++c) {
            if (!kNearEnd || group + kAhead * S < groups) {
              q[slot][c] = __ldcs(code[c] + (p * S * 32 + kBack));
              sc[slot][c] = __ldcs(scale[c] + (p * S * 32 + kBack));
            }
          }
        }
        const uint4* const from =
            (h == 0 ? half0 : half1) + at + p * (2 * S * kRows);
#pragma unroll
        for (int g = 0; g < RT; g += kGroup) {
          uint4 v[kGroup];
#pragma unroll
          for (int r = 0; r < kGroup; ++r) {
            if (g + r < RT) v[r] = from[(g + r) * 8];
          }
#pragma unroll
          for (int r = 0; r < kGroup; ++r) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
              if (g + r < RT)
                acc[g + r][c].mma(v[r].x, v[r].y, w[c][0], w[c][1]);
            }
          }
#pragma unroll
          for (int r = 0; r < kGroup; ++r) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
              if (g + r < RT)
                acc[g + r][c].mma(v[r].z, v[r].w, w[c][2], w[c][3]);
            }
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

  // The sums over K: every warp puts its tiles into shared memory, and the
  // threads of the block add them up.
  uint4* tx0 = nullptr;
  uint4* tx1 = nullptr;
  uint4* tx2 = nullptr;
  if constexpr (PushWorld > 0) {
    const uint32_t slot_dp = s_dp_slot;
    tx0 = (slot_dp == 0u) ? mb.slot0[0] : mb.slot1[0];
    if constexpr (PushWorld == 4) {
      tx1 = (slot_dp == 0u) ? mb.slot0[1] : mb.slot1[1];
      tx2 = (slot_dp == 0u) ? mb.slot0[2] : mb.slot1[2];
    }
  }
  constexpr int kAtOnce = sum_tiles(RT, kWarps, Gated);
  float4* const part = reinterpret_cast<float4*>(smem);
  const float gs = global_scale * 128.0f;
#pragma unroll
  for (int r0 = 0; r0 < RT; r0 += kAtOnce) {
    if (r0 > 0) __syncthreads();
#pragma unroll
    for (int r = 0; r < kAtOnce; ++r) {
#pragma unroll
      for (int c = 0; c < C; ++c) {
        if (r0 + r < RT) {
          acc[r0 + r][c].template store_smem_tile<32>(
              reinterpret_cast<float*>(
                  part + (((r * Units + unit) * C + c) * S + s) * 64),
              0, static_cast<int>(lane));
        }
      }
    }
    __syncthreads();
    auto sum = [&](int element, int c) {
      const float4* const p =
          part + ((element >> 6) * C + c) * S * 64 + (element & 63);
      float4 v = p[0];
#pragma unroll
      for (int i = 1; i < S; ++i) {
        const float4 z = p[i * 64];
        v.x += z.x;
        v.y += z.y;
        v.z += z.z;
        v.w += z.w;
      }
      return make_float4(v.x * gs, v.y * gs, v.z * gs, v.w * gs);
    };
    if constexpr (PushWorld > 0) {
      constexpr int kRowU4 = Units * 4;
      constexpr int kTileU4 = Units * 32;
      const int elements_u4 = cmin(kAtOnce, RT - r0) * kTileU4;
      const int n_u4 = n_out >> 3;
      uint4* const out_u4 = reinterpret_cast<uint4*>(mo.outs[0]);
      const int rot = static_cast<int>(blockIdx.x) + static_cast<int>(warp);
#pragma unroll 1
      for (int e2 = threadIdx.x; e2 < elements_u4; e2 += kWarps * 32) {
        const int r_tile = e2 / kTileU4;
        const int rem = e2 - r_tile * kTileU4;
        const int row_in_8 = rem / kRowU4;
        const int col_u4 = rem - row_in_8 * kRowU4;
        const int u_idx = col_u4 >> 2;
        const int c8 = col_u4 & 3;
        const int tile = r_tile * Units + u_idx;
        const int row = static_cast<int>(row0) + (r0 + r_tile) * 8 + row_in_8;
        const int col = (static_cast<int>(blockIdx.x) * Units + u_idx) * 32;
        if (row >= m || col >= n_out) continue;
        const int e = (tile << 6) | (row_in_8 << 3) | (c8 << 1);
        const float4 f0 = sum(e, 0);
        const float4 f1 = sum(e + 1, 0);
        const uint4 v =
            make_uint4(pack_h2_u32(__floats2half2_rn(f0.x, f0.y)),
                       pack_h2_u32(__floats2half2_rn(f0.z, f0.w)),
                       pack_h2_u32(__floats2half2_rn(f1.x, f1.y)),
                       pack_h2_u32(__floats2half2_rn(f1.z, f1.w)));
        const int in_tile = c8 * 8;
        const size_t pack =
            static_cast<size_t>(row) * n_u4 + ((col + in_tile) >> 3);
        out_u4[pack] = v;
        dp_push_rotated_v4<PushWorld>(tx0, tx1, tx2, pack, dp_escape_u4(v),
                                      rot);
      }
    } else {
      constexpr int kRowU2 = Units * 8;
      constexpr int kTileU2 = Units * 64;
      const int elements = cmin(kAtOnce, RT - r0) * kTileU2;
#pragma unroll 1
      for (int e_lin = threadIdx.x; e_lin < elements; e_lin += kWarps * 32) {
        const int r_tile = e_lin / kTileU2;
        const int rem = e_lin - r_tile * kTileU2;
        const int row_in_8 = rem / kRowU2;
        const int col_u2 = rem - row_in_8 * kRowU2;
        const int u_idx = col_u2 >> 3;
        const int c4 = col_u2 & 7;
        const int tile = r_tile * Units + u_idx;
        const int row = static_cast<int>(row0) + (r0 + r_tile) * 8 + row_in_8;
        const int col = (static_cast<int>(blockIdx.x) * Units + u_idx) * 32;
        if (row >= m || col >= n_out) continue;
        const int e = (tile << 6) | (row_in_8 << 3) | c4;
        float4 f = sum(e, 0);
        if (Gated) {
          const float4 up = sum(e, C - 1);
          f.x = silu_f32(f.x) * up.x;
          f.y = silu_f32(f.y) * up.y;
          f.z = silu_f32(f.z) * up.z;
          f.w = silu_f32(f.w) * up.w;
        }
        const uint2 bits = make_uint2(pack_h2_u32(__floats2half2_rn(f.x, f.y)),
                                      pack_h2_u32(__floats2half2_rn(f.z, f.w)));
        half* dst;
        int stride;
        int col0;
        resolve_out_tile(mo, col, dst, stride, col0);
        const int in_tile = c4 * 4;
        *reinterpret_cast<uint2*>(dst + static_cast<size_t>(row) * stride +
                                  col0 + in_tile) = bits;
        if (Gated && out_k16 != nullptr) {
          *reinterpret_cast<uint2*>(out_k16 +
                                    k16_half_index(row, col + in_tile, m)) =
              bits;
        }
      }
    }
  }
}

struct RowsCall {
  const uint2* codes;
  const uint8_t* scales;
  const uint4* a;
  MultiOutPod mo;
  half* out_k16;
  DirectPushMailbox mb;
  float global_scale;
  int m, n_out, k, slices, device;
  cudaStream_t stream;
};

template <int RT, int Units, int S, bool Gated, int PushWorld = 0>
OnecatStatus launch(const RowsCall& call) {
  constexpr int kWarps = Units * S;
  constexpr int kSmem =
      cmax(2 * kPieces * RT * 8 * 16,
           sum_tiles(RT, kWarps, Gated) * kWarps * (Gated ? 2 : 1) * 1024);
  static_assert(kSmem <= 88 * 1024);
  // The limit belongs to the kernel on one device: set once on each.
  static std::atomic<uint32_t> devices{0u};
  if ((devices.load(std::memory_order_relaxed) >> call.device & 1u) == 0u) {
    const cudaError_t err = cudaFuncSetAttribute(
        nvfp4_rows_sm70_kernel<RT, Units, S, Gated, PushWorld>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (err != cudaSuccess) {
      return onecat::detail::check_cuda(err, "launch_nvfp4_rows");
    }
    devices.fetch_or(1u << call.device, std::memory_order_relaxed);
  }
  const dim3 grid(ceil_div(call.n_out / 32, Units), call.slices);
  nvfp4_rows_sm70_kernel<RT, Units, S, Gated, PushWorld>
      <<<grid, kWarps * 32, kSmem, call.stream>>>(
          call.codes, call.scales, call.a, call.mo, call.out_k16, call.mb,
          call.global_scale, call.m, call.n_out, call.k);
  return check_kernel_launch("nvfp4_rows_sm70_kernel");
}

// Where this kernel is the fastest (Tesla V100), by output tiles of 32 columns.
// More rows would need more slices, each of which reads all weights again.
bool covers(int tiles, int m, bool gated, int push_world) {
  if (push_world > 0) {
    // At M=65..80, dense_tiled_hmma BM=80 (1.0x weight reads) beats 2-slice rows.
    return !gated && tiles > 80 && tiles <= 160 &&
           ((m >= 41 && m <= 64) || (m >= 81 && m <= 160));
  }
  if (gated) return tiles > 80 && tiles <= 160 && m >= 17 && m <= 512;
  if (tiles > 160) return tiles <= 240 && m >= 17 && m <= 128;
  if (tiles > 80) return m >= 41 && m <= 56;
  return tiles >= 40 && m >= 17 && m <= 48;
}

// One wave of blocks over the 80 SMs.
template <int RT>
OnecatStatus launch_shape(const RowsCall& call, bool gated, int push_world) {
  const int tiles = call.n_out / 32;
  if (push_world == 4) {
    if constexpr (RT >= 5) return launch<RT, 2, 4, false, 4>(call);
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (push_world == 2) {
    if constexpr (RT >= 5) return launch<RT, 2, 4, false, 2>(call);
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (gated) return launch<RT, 2, 4, true, 0>(call);
  if (tiles > 160) return launch<RT, 3, 4, false, 0>(call);
  if constexpr (RT == 6 || RT == 7) {
    if (tiles > 80) return launch<RT, 2, 4, false, 0>(call);
  }
  if constexpr (RT <= 6) {
    if (tiles <= 80) return launch<RT, 1, 8, false, 0>(call);
  }
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace

OnecatStatus launch_nvfp4_rows(const uint8_t* codes, const uint8_t* scales,
                               float global_scale, const half* a_fp16,
                               const MultiOutPod& mo, half* out_k16,
                               DirectPushMailbox mb, int32_t push_world,
                               bool fuse_silu_mul, int m, int n_out, int k,
                               cudaStream_t stream) {
  if (push_world != 0 && push_world != 2 && push_world != 4) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (push_world > 0 && (fuse_silu_mul || mo.num_outs != 1)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t align_mask = (push_world > 0) ? 15u : 7u;
  uintptr_t out_bits = reinterpret_cast<uintptr_t>(out_k16);
  for (int i = 0; i < mo.num_outs; ++i) {
    out_bits |= reinterpret_cast<uintptr_t>(mo.outs[i]);
  }
  if (!covers(n_out / 32, m, fuse_silu_mul, push_world) || a_fp16 == nullptr ||
      (reinterpret_cast<uintptr_t>(a_fp16) & 15u) != 0u ||
      (out_bits & align_mask) != 0u || (n_out % 32) != 0 || (k % 128) != 0 ||
      k < 256) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  RowsCall call{};
  call.codes = reinterpret_cast<const uint2*>(codes);
  call.scales = scales;
  call.a = reinterpret_cast<const uint4*>(a_fp16);
  call.mo = mo;
  call.out_k16 = out_k16;
  call.mb = mb;
  call.global_scale = global_scale;
  call.m = m;
  call.n_out = n_out;
  call.k = k;
  call.slices = ceil_div(m, kMaxRows);
  call.stream = stream;
  if (cudaGetDevice(&call.device) != cudaSuccess || call.device > 31) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  switch (ceil_div(ceil_div(m, call.slices), 8)) {
    case 3:
      return launch_shape<3>(call, fuse_silu_mul, push_world);
    case 4:
      return launch_shape<4>(call, fuse_silu_mul, push_world);
    case 5:
      return launch_shape<5>(call, fuse_silu_mul, push_world);
    case 6:
      return launch_shape<6>(call, fuse_silu_mul, push_world);
    case 7:
      return launch_shape<7>(call, fuse_silu_mul, push_world);
    case 8:
      return launch_shape<8>(call, fuse_silu_mul, push_world);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::sm70::dense_detail

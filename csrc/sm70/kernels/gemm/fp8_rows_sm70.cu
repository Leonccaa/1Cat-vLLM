// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Dense Per-Channel FP8-QPN8 and Signed INT8-QPN8 GEMM of 17 to 256 rows (SM70).
//
// Modeled on `nvfp4_rows_sm70.cu`:
//   - Double-buffered SMEM activation ring (256 K-elements / chunk, 1 barrier
//     per 256 K instead of 2 barriers per 64 K).
//   - QPN8 weights streamed straight from global memory into registers via
//     `__ldcs` two steps ahead (zero SMEM roundtrip for B).
//   - Per-Channel FP8 (`IsInt8 == false`) performs ZERO scale loads and ZERO
//     scale multiplies in the K-loop, applying exact FP32 per-channel scales
//     once in the epilogue (supports Standard, Multi-Out, Gate+Up SiLU-Mul, and
//     TP2/TP4 NVLink DirectPush).
//   - Signed INT8-QPN8 (`IsInt8 == true`) loads K=128 FP16 group scales from L1
//     and supports Standard & Multi-Out with arbitrary `alpha` and zero
//     workspace (100% SM saturation on `dflash2.fc` K=25600 & draft linears).
//
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <atomic>
#include <type_traits>

#include "fp8_rows_sm70.cuh"

namespace onecat::sm70::dense_detail {

namespace {

constexpr int kChunk = 16;           // K16 groups per chunk (256 K-elements)
constexpr int kPieces = 2 * kChunk;  // 16B vectors per row in a chunk
constexpr int kAhead = 2;            // steps between weight load and use
constexpr int kMaxRows = 64;         // rows per CTA slice

constexpr int cmin(int a, int b) { return a < b ? a : b; }
constexpr int cmax(int a, int b) { return a > b ? a : b; }

// Keep dynamic SMEM <= 84 KiB (leaving headroom for static SMEM inside Volta's
// 96 KiB per-CTA ceiling).
constexpr int sum_tiles(int row_tiles, int warps, bool gated) {
  return cmin(row_tiles, (gated ? 32 : 84) / warps);
}

__device__ __forceinline__ void unpack8_fp8(uint2 q8, uint32_t (&w)[4]) {
  half2 h0, h1, h2, h3;
  wload::dequant_fp8_qpn8_x8(q8, h0, h1, h2, h3);
  w[0] = pack_h2_u32(h0);
  w[1] = pack_h2_u32(h1);
  w[2] = pack_h2_u32(h2);
  w[3] = pack_h2_u32(h3);
}

__device__ __forceinline__ void unpack8_int8(uint2 q8, half2 sc2,
                                             uint32_t (&w)[4]) {
  half2 h0, h1, h2, h3;
  wload::dequant_int8_qpn8_x8(q8, h0, h1, h2, h3);
  w[0] = pack_h2_u32(__hmul2(h0, sc2));
  w[1] = pack_h2_u32(__hmul2(h1, sc2));
  w[2] = pack_h2_u32(__hmul2(h2, sc2));
  w[3] = pack_h2_u32(__hmul2(h3, sc2));
}

template <bool IsInt8, int RT, int Units, int S, bool Gated, int PushWorld>
__global__ __launch_bounds__(Units* S * 32, 1) void fp8_rows_sm70_kernel(
    const uint4* __restrict__ codes, const void* __restrict__ scales_ptr,
    const uint4* __restrict__ a, const MultiOutPod mo,
    half* __restrict__ out_k16, DirectPushMailbox mb, float alpha, int m,
    int n_out, int k) {
  static_assert(!(IsInt8 && Gated));
  static_assert(!(Gated && PushWorld > 0));
  static_assert(!(IsInt8 && PushWorld > 0));
  constexpr int C = Gated ? 2 : 1;
  constexpr int kWarps = Units * S;
  constexpr int kRows = RT * 8;
  constexpr int kSteps = kChunk / S;
  constexpr int kPass = (Gated || kSteps < 2) ? 2 : kSteps;
  constexpr int kPasses = kSteps / kPass;
  constexpr int kLoads = (kRows + kWarps - 1) / kWarps;
  constexpr int kLoadsPass = (kLoads + kPasses - 1) / kPasses;
  constexpr int kChunkVecs = kPieces * kRows;
  constexpr int kGroup = (RT == 8 && Units == 3)
                             ? 1
                             : ((RT == 8 || (RT >= 6 && Gated))
                                    ? 2
                                    : (RT == 7 ? 4 : RT));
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
  const int col_in_tile = qpn8_col_from_lane(static_cast<int>(lane));

  const uint4* code[C];
  const half* i8_sc_col[C];
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const size_t tile = static_cast<size_t>(
        min(blockIdx.x * Units + unit, tiles - 1u) + c * tiles);
    code[c] = codes + (tile * groups + s) * 32u + lane;
    if constexpr (IsInt8) {
      i8_sc_col[c] = reinterpret_cast<const half*>(scales_ptr) + tile * 32u +
                     static_cast<size_t>(col_in_tile);
    } else {
      i8_sc_col[c] = nullptr;
    }
  }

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

  uint4 q[kAhead][C];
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
  const int j8 = col_in_tile & 7;
  const uint4* const half0 =
      ring + (2 * s) * kRows + (j8 ^ static_cast<int>((2 * s) & 7u));
  const uint4* const half1 =
      ring + (2 * s + 1) * kRows + (j8 ^ static_cast<int>((2 * s + 1) & 7u));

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
    for (int c = 0; c < C; ++c) code[c] += kPass * S * 32;
#pragma unroll
    for (int p = 0; p < kPass; ++p) {
      const unsigned group = (it * kPass + p) * S + s;
      if (kNearEnd && group >= groups) break;
      const int slot = p % kAhead;
      [[maybe_unused]] half2 sc2[C];
      uint2 high[C];
#pragma unroll
      for (int c = 0; c < C; ++c) {
        if constexpr (IsInt8) {
          const size_t kb = static_cast<size_t>(group >> 3);
          sc2[c] = __half2half2(
              __ldg(i8_sc_col[c] + kb * static_cast<size_t>(n_out)));
        }
        high[c] = make_uint2(q[slot][c].z, q[slot][c].w);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[C][4];
#pragma unroll
        for (int c = 0; c < C; ++c) {
          const uint2 q8 =
              (h == 0) ? make_uint2(q[slot][c].x, q[slot][c].y) : high[c];
          if constexpr (IsInt8) {
            unpack8_int8(q8, sc2[c], w[c]);
          } else {
            unpack8_fp8(q8, w[c]);
          }
        }
        if (h == 0) {
          constexpr int kBack = (kAhead - kPass) * S * 32;
#pragma unroll
          for (int c = 0; c < C; ++c) {
            if (!kNearEnd || group + kAhead * S < groups) {
              q[slot][c] = __ldcs(code[c] + (p * S * 32 + kBack));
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
  const float* const fp8_sc =
      IsInt8 ? nullptr : reinterpret_cast<const float*>(scales_ptr);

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

    auto sum_raw = [&](int element, int c) {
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
      return v;
    };

    auto finalize_f4 = [&](int element, int col, int in_tile) -> uint2 {
      float4 f = sum_raw(element, 0);
      if constexpr (IsInt8) {
        f.x *= alpha;
        f.y *= alpha;
        f.z *= alpha;
        f.w *= alpha;
      } else {
        const float4 sc0 =
            __ldg(reinterpret_cast<const float4*>(fp8_sc + col + in_tile));
        f.x *= sc0.x * 256.0f;
        f.y *= sc0.y * 256.0f;
        f.z *= sc0.z * 256.0f;
        f.w *= sc0.w * 256.0f;
        if constexpr (Gated) {
          float4 up = sum_raw(element, 1);
          const float4 sc1 = __ldg(
              reinterpret_cast<const float4*>(fp8_sc + n_out + col + in_tile));
          up.x *= sc1.x * 256.0f;
          up.y *= sc1.y * 256.0f;
          up.z *= sc1.z * 256.0f;
          up.w *= sc1.w * 256.0f;
          f.x = silu_f32(f.x) * up.x;
          f.y = silu_f32(f.y) * up.y;
          f.z = silu_f32(f.z) * up.z;
          f.w = silu_f32(f.w) * up.w;
        }
      }
      return make_uint2(pack_h2_u32(__floats2half2_rn(f.x, f.y)),
                        pack_h2_u32(__floats2half2_rn(f.z, f.w)));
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
        const int in_tile = c8 * 8;
        const uint2 lo = finalize_f4(e, col, in_tile);
        const uint2 hi = finalize_f4(e + 1, col, in_tile + 4);
        const uint4 v = make_uint4(lo.x, lo.y, hi.x, hi.y);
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
        const int in_tile = c4 * 4;
        const uint2 bits = finalize_f4(e, col, in_tile);
        half* dst;
        int stride;
        int col0;
        resolve_out_tile(mo, col, dst, stride, col0);
        *reinterpret_cast<uint2*>(dst + static_cast<size_t>(row) * stride +
                                  col0 + in_tile) = bits;
        if constexpr (Gated) {
          if (out_k16 != nullptr) {
            *reinterpret_cast<uint2*>(out_k16 +
                                      k16_half_index(row, col + in_tile, m)) =
                bits;
          }
        }
      }
    }
  }
}

struct Fp8RowsCall {
  const uint4* codes;
  const void* scales;
  const uint4* a;
  MultiOutPod mo;
  half* out_k16;
  DirectPushMailbox mb;
  float alpha;
  int m, n_out, k, slices, device;
  cudaStream_t stream;
};

template <bool IsInt8, int RT, int Units, int S, bool Gated, int PushWorld>
OnecatStatus launch_kernel(const Fp8RowsCall& call) {
  constexpr int kWarps = Units * S;
  constexpr int kSmem =
      cmax(2 * kPieces * RT * 8 * 16,
           sum_tiles(RT, kWarps, Gated) * kWarps * (Gated ? 2 : 1) * 1024);
  static_assert(kSmem <= 88 * 1024);
  static std::atomic<uint32_t> devices{0u};
  if ((devices.load(std::memory_order_relaxed) >> call.device & 1u) == 0u) {
    const cudaError_t err = cudaFuncSetAttribute(
        fp8_rows_sm70_kernel<IsInt8, RT, Units, S, Gated, PushWorld>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (err != cudaSuccess) {
      return onecat::detail::check_cuda(err, "launch_fp8_rows");
    }
    devices.fetch_or(1u << call.device, std::memory_order_relaxed);
  }
  const dim3 grid(ceil_div(call.n_out / 32, Units), call.slices);
  fp8_rows_sm70_kernel<IsInt8, RT, Units, S, Gated, PushWorld>
      <<<grid, kWarps * 32, kSmem, call.stream>>>(
          call.codes, call.scales, call.a, call.mo, call.out_k16, call.mb,
          call.alpha, call.m, call.n_out, call.k);
  return check_kernel_launch("fp8_rows_sm70_kernel");
}

template <int RT>
OnecatStatus launch_fp8_shape(const Fp8RowsCall& call, bool gated,
                              int push_world) {
  const int tiles = call.n_out / 32;
  if (gated) {
    if (push_world != 0 || tiles < 32 || tiles > 160) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    return launch_kernel<false, RT, 2, 4, true, 0>(call);
  }
  if (push_world == 4) {
    if (tiles <= 80) return launch_kernel<false, RT, 1, 8, false, 4>(call);
    return launch_kernel<false, RT, 2, 4, false, 4>(call);
  }
  if (push_world == 2) {
    if (tiles <= 80) return launch_kernel<false, RT, 1, 8, false, 2>(call);
    return launch_kernel<false, RT, 2, 4, false, 2>(call);
  }
  if (tiles <= 80) return launch_kernel<false, RT, 1, 8, false, 0>(call);
  if (tiles <= 160) return launch_kernel<false, RT, 2, 4, false, 0>(call);
  return launch_kernel<false, RT, 3, 4, false, 0>(call);
}

template <int RT>
OnecatStatus launch_int8_shape(const Fp8RowsCall& call) {
  const int tiles = call.n_out / 32;
  if (tiles <= 80) return launch_kernel<true, RT, 1, 8, false, 0>(call);
  if (tiles <= 160) return launch_kernel<true, RT, 2, 4, false, 0>(call);
  return launch_kernel<true, RT, 3, 4, false, 0>(call);
}

}  // namespace

OnecatStatus launch_fp8_per_channel_rows(const uint8_t* codes,
                                         const float* scales_f32,
                                         const half* a_fp16,
                                         const MultiOutPod& mo, half* out_k16,
                                         DirectPushMailbox mb,
                                         int32_t push_world, bool fuse_silu_mul,
                                         int m, int n_out, int k,
                                         cudaStream_t stream) {
  if (codes == nullptr || scales_f32 == nullptr || a_fp16 == nullptr ||
      m < 17 || m > 256 || (n_out % 32) != 0 || n_out < 1024 ||
      (k % 128) != 0 || k < 256 ||
      (reinterpret_cast<uintptr_t>(a_fp16) & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (push_world != 0 && push_world != 2 && push_world != 4) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (push_world > 0 && (fuse_silu_mul || mo.num_outs != 1)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int tiles = n_out / 32;
  if (fuse_silu_mul && (tiles < 32 || tiles > 160)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!fuse_silu_mul && tiles > 288) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  // At M=64..80 on deep-K (K >= 3072) ungated weights, dense_tiled_hmma with
  // Fp8PerChanQpn8Tag (BM=64/80, 2 CTAs/SM, 1.0x weight reads) beats fp8_rows.
  if (!fuse_silu_mul && k >= 3072 && m >= 64 && m <= 80) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t align_mask = (push_world > 0) ? 15u : 7u;
  uintptr_t out_bits = reinterpret_cast<uintptr_t>(out_k16);
  for (int i = 0; i < mo.num_outs; ++i) {
    out_bits |= reinterpret_cast<uintptr_t>(mo.outs[i]);
  }
  if ((out_bits & align_mask) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  Fp8RowsCall call{};
  call.codes = reinterpret_cast<const uint4*>(codes);
  call.scales = scales_f32;
  call.a = reinterpret_cast<const uint4*>(a_fp16);
  call.mo = mo;
  call.out_k16 = out_k16;
  call.mb = mb;
  call.alpha = 1.0f;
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
      return launch_fp8_shape<3>(call, fuse_silu_mul, push_world);
    case 4:
      return launch_fp8_shape<4>(call, fuse_silu_mul, push_world);
    case 5:
      return launch_fp8_shape<5>(call, fuse_silu_mul, push_world);
    case 6:
      return launch_fp8_shape<6>(call, fuse_silu_mul, push_world);
    case 7:
      return launch_fp8_shape<7>(call, fuse_silu_mul, push_world);
    case 8:
      return launch_fp8_shape<8>(call, fuse_silu_mul, push_world);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

OnecatStatus launch_int8_qpn8_rows(const uint8_t* codes, const half* scales_f16,
                                   const half* a_fp16, const MultiOutPod& mo,
                                   float alpha, int m, int n_out, int k,
                                   cudaStream_t stream) {
  if (codes == nullptr || scales_f16 == nullptr || a_fp16 == nullptr ||
      m < 17 || m > 128 || (n_out % 32) != 0 || n_out < 1024 ||
      (n_out / 32) > 288 || (k % 128) != 0 || k < 256 ||
      ((n_out / 32) > 160 && m > 64) ||
      (reinterpret_cast<uintptr_t>(a_fp16) & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  uintptr_t out_bits = 0u;
  for (int i = 0; i < mo.num_outs; ++i) {
    out_bits |= reinterpret_cast<uintptr_t>(mo.outs[i]);
  }
  if ((out_bits & 7u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  Fp8RowsCall call{};
  call.codes = reinterpret_cast<const uint4*>(codes);
  call.scales = scales_f16;
  call.a = reinterpret_cast<const uint4*>(a_fp16);
  call.mo = mo;
  call.out_k16 = nullptr;
  call.mb = DirectPushMailbox{};
  call.alpha = alpha;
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
      return launch_int8_shape<3>(call);
    case 4:
      return launch_int8_shape<4>(call);
    case 5:
      return launch_int8_shape<5>(call);
    case 6:
      return launch_int8_shape<6>(call);
    case 7:
      return launch_int8_shape<7>(call);
    case 8:
      return launch_int8_shape<8>(call);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::sm70::dense_detail

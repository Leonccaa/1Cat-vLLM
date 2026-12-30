// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Dense FP8-QPN8 GEMM on mma.sync.m16n8k8 for more than a few tokens (Turing).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
//
// A CTA covers 64 tokens and 128 weight columns over K in 64-K steps. The
// activations of a step are staged once in shared memory and read with
// ldmatrix (operand A). The QPN8 layout of this library keeps in lane
// (g, t) of a warp the bytes of column g that the B operand of m16n8k8 wants
// in that lane, so the weights go from global memory to the MMA without a
// staging buffer. A warp takes 32 tokens and four 8-column groups: 32 columns,
// or 16 gate and 16 up columns of a fused SiLU-Mul. The FP32 sum of a step is
// multiplied by the block scale, which covers at least those 64 K.

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/fp8_qpn8_tile_sm75.h"
#include "runtime/internal.hpp"

namespace onecat::sm75::gemm_detail {
namespace {

constexpr int kThreads = 256;
constexpr int kTokenBlocks = 2;  // 16-token blocks per warp
constexpr int kGroups = 4;       // 8-column groups per warp
constexpr int kColsPerCta = 128;
enum TileEpilogue { kStore, kStoreSilu, kPartials };

// Row swizzle of the 16-byte chunks of a staged row (bank conflicts).
__device__ __forceinline__ int swiz(int row) {
  return ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1);
}

// What the kernel reads of Fp8TileArgs.
struct TileKernelArgs {
  const half* __restrict__ input;
  const uint4* __restrict__ codes;
  const float* __restrict__ scales;
  // Named members: an array indexed by the output would live in local memory.
  half *o0, *o1, *o2, *o3;
  int32_t e0, e1, e2;      // first column behind each of the first three
  int32_t w0, w1, w2, w3;  // row stride of each output
  float* partials;
  int32_t m, n_out, k, block_n, num_kb, kb_shift, split_k;
};

// The address of column `c` of row `token`; a column belongs to one output.
__device__ __forceinline__ half* out_at(const TileKernelArgs& p, int token,
                                        int c) {
  half* ptr = p.o0;
  int begin = 0, width = p.w0;
  if (c >= p.e0) { ptr = p.o1; begin = p.e0; width = p.w1; }
  if (c >= p.e1) { ptr = p.o2; begin = p.e1; width = p.w2; }
  if (c >= p.e2) { ptr = p.o3; begin = p.e2; width = p.w3; }
  return ptr + static_cast<size_t>(token) * width + (c - begin);
}

// kPerColumn: block_n below a group of 8 columns (per-channel scales), so the
// two columns of a lane take a scale each.
template <int kEpi, bool kSilu, bool kPerColumn>
__global__ __launch_bounds__(kThreads, kFp8TileCtasPerSm) void
fp8_qpn8_tile_sm75_kernel(TileKernelArgs p) {
  __shared__ alignas(16) half sA[2][kFp8TileTokens][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wc = warp & 3;
  const int wr = warp >> 2;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int bx = static_cast<int>(blockIdx.x);
  const int m = p.m;

  const int total_k64 = p.k >> 6;
  int k64_begin = 0;
  int num_k64 = total_k64;
  if constexpr (kEpi == kPartials) {
    const int kz = static_cast<int>(blockIdx.z);
    k64_begin = (kz * total_k64) / p.split_k;
    num_k64 = ((kz + 1) * total_k64) / p.split_k - k64_begin;
  }

  // First column of the four groups of this warp; a fused warp holds two gate
  // groups and the two up groups at the same output columns.
  const int n_rows = kSilu ? 2 * p.n_out : p.n_out;
  int col[kGroups];
  if constexpr (kSilu) {
    const int gate = bx * (kColsPerCta / 2) + wc * 16;
    col[0] = gate < p.n_out ? gate : -1;
    col[1] = gate + 8 < p.n_out ? gate + 8 : -1;
    col[2] = col[0] >= 0 ? p.n_out + col[0] : -1;
    col[3] = col[1] >= 0 ? p.n_out + col[1] : -1;
  } else {
#pragma unroll
    for (int j = 0; j < kGroups; ++j) {
      const int c = bx * kColsPerCta + wc * 32 + j * 8;
      col[j] = c < n_rows ? c : -1;
    }
  }
  // Offsets, not pointers, so that they take one register each.
  // With kPerColumn the lane's second column has a scale row of its own.
  int s_row[kGroups], s_row_odd[kGroups];
#pragma unroll
  for (int j = 0; j < kGroups; ++j) {
    if constexpr (kPerColumn) {
      const int c = col[j] < 0 ? 0 : col[j] + 2 * t;
      s_row[j] = c / p.block_n * p.num_kb;
      s_row_odd[j] = (c + 1) / p.block_n * p.num_kb;
    } else {
      s_row[j] = col[j] < 0 ? 0 : col[j] / p.block_n * p.num_kb;
    }
  }
  const uint4* const w_base = p.codes + lane;

  // Activation rows: thread tid stages 16-byte chunk tid % 8 of rows tid / 8
  // and tid / 8 + 32.
  const int k_u4 = p.k >> 3;
  const int m_base = static_cast<int>(blockIdx.y) * kFp8TileTokens;
  const int ar0 = tid >> 3;
  const uint4* ap = reinterpret_cast<const uint4*>(p.input) +
                    static_cast<size_t>(m_base + ar0) * k_u4 + (tid & 7) +
                    static_cast<size_t>(k64_begin) * 8u;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int kh_a = (tid & 7) >> 2;
  const int k8_a = tid & 3;
  constexpr int kARows = kThreads / 8;
  constexpr int kARounds = kFp8TileTokens / kARows;
  auto stage = [&](const uint4(&a)[kARounds]) {
#pragma unroll
    for (int r = 0; r < kARounds; ++r) {
      const int row = ar0 + r * kARows;
      *reinterpret_cast<uint4*>(&sA[kh_a][row][(k8_a ^ swiz(row)) * 8]) = a[r];
    }
  };
  auto load_a = [&](uint4(&a)[kARounds], int step) {
#pragma unroll
    for (int r = 0; r < kARounds; ++r) {
      a[r] = (m_base + ar0 + r * kARows) < m
                 ? __ldg(ap + static_cast<size_t>(r) * kARows * k_u4 +
                         static_cast<size_t>(step) * 8u)
                 : z4;
    }
  };
  auto load_w = [&](uint4(&w)[kGroups], int step) {
#pragma unroll
    for (int j = 0; j < kGroups; ++j) {
      w[j] = col[j] >= 0
                 ? __ldg(w_base + (static_cast<size_t>(col[j] >> 3) *
                                       total_k64 +
                                   k64_begin + step) * 32u)
                 : z4;
    }
  };

  const int tok0 = m_base + wr * 16 * kTokenBlocks;
  const bool mb0 = tok0 < m;
  const bool mb1 = tok0 + 16 < m;
  // ldmatrix row of this lane: 16 tokens, matrix = lane / 8.
  const int a_row = wr * 16 * kTokenBlocks + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_chunk_add = lane >> 4;

  float acc[kTokenBlocks][kGroups][4];
#pragma unroll
  for (int b = 0; b < kTokenBlocks; ++b) {
#pragma unroll
    for (int j = 0; j < kGroups; ++j) {
      acc[b][j][0] = acc[b][j][1] = acc[b][j][2] = acc[b][j][3] = 0.0f;
    }
  }

  uint4 a_next[kARounds];
  load_a(a_next, 0);
  stage(a_next);
  __syncthreads();

#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const bool has_next = ks + 1 < num_k64;
    if (has_next) load_a(a_next, ks + 1);
    if (mb0) {
      // The weights are loaded per step: a second set of them in flight does
      // not fit beside the sums in the 128 registers of a thread.
      uint4 w_cur[kGroups];
      load_w(w_cur, ks);
      const int kb = (k64_begin + ks) >> p.kb_shift;
      // One token block at a time, so that only its partial sums are live.
#pragma unroll
      for (int b = 0; b < kTokenBlocks; ++b) {
        if (b == 1 && !mb1) continue;
        const int row = a_row + 16 * b;
        float part[kGroups][4];
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          part[j][0] = part[j][1] = part[j][2] = part[j][3] = 0.0f;
        }
        // Chunk c (8 K) of the step: half c / 4 of the staged rows.
#pragma unroll 1
        for (int c = 0; c < 8; c += 2) {
          const int h = c >> 2;
          const int chunk = (c & 3) + a_chunk_add;
          const uint4 a = onecat::sm75::ldmatrix_x4(
              onecat::sm75::smem_u32_addr(
                  &sA[h][row][(chunk ^ swiz(row)) * 8]));
#pragma unroll
          for (int j = 0; j < kGroups; ++j) {
            // Word c / 2 of a group holds chunks c and c + 1.
            const uint32_t word = c == 0   ? w_cur[j].x
                                  : c == 2 ? w_cur[j].y
                                  : c == 4 ? w_cur[j].z
                                           : w_cur[j].w;
            uint32_t lo, hi;
            onecat::sm75::fp8x4_to_h2x2_unscaled(word, lo, hi);
            onecat::sm75::mma_m16n8k8_f16_f32(part[j][0], part[j][1],
                                              part[j][2], part[j][3], a.x,
                                              a.y, lo);
            onecat::sm75::mma_m16n8k8_f16_f32(part[j][0], part[j][1],
                                              part[j][2], part[j][3], a.z,
                                              a.w, hi);
          }
        }
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          const float scale =
              col[j] >= 0 ? __ldg(p.scales + s_row[j] + kb) * onecat::sm75::kFp8UnscaledGain
                          : 0.0f;
          if constexpr (kPerColumn) {
            const float scale_odd =
                col[j] >= 0 ? __ldg(p.scales + s_row_odd[j] + kb) *
                                  onecat::sm75::kFp8UnscaledGain
                            : 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              acc[b][j][e] = fmaf(part[j][e], (e & 1) ? scale_odd : scale,
                                  acc[b][j][e]);
            }
          } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              acc[b][j][e] = fmaf(part[j][e], scale, acc[b][j][e]);
            }
          }
        }
      }
    }
    if (has_next) {
      __syncthreads();
      stage(a_next);
      __syncthreads();
    }
  }

  // C fragment of lane (g, t): rows g and g + 8, columns 2t and 2t + 1 of a
  // group.
#pragma unroll
  for (int b = 0; b < kTokenBlocks; ++b) {
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int token = tok0 + b * 16 + g + hi * 8;
      if (token >= m) continue;
      if constexpr (kEpi == kPartials) {
        float* const row =
            p.partials + (static_cast<size_t>(blockIdx.z) * m + token) * n_rows;
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          if (col[j] < 0) continue;
          *reinterpret_cast<float2*>(row + col[j] + 2 * t) =
              make_float2(acc[b][j][2 * hi], acc[b][j][2 * hi + 1]);
        }
      } else if constexpr (kEpi == kStoreSilu) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          if (col[j] < 0) continue;
          const float x = onecat::sm75::silu_f32(acc[b][j][2 * hi]) *
                          acc[b][j + 2][2 * hi];
          const float y = onecat::sm75::silu_f32(acc[b][j][2 * hi + 1]) *
                          acc[b][j + 2][2 * hi + 1];
          *reinterpret_cast<half2*>(
              p.o0 + static_cast<size_t>(token) * p.n_out + col[j] + 2 * t) =
              __floats2half2_rn(x, y);
        }
      } else {
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
          if (col[j] < 0) continue;
          *reinterpret_cast<half2*>(out_at(p, token, col[j] + 2 * t)) =
              __floats2half2_rn(acc[b][j][2 * hi], acc[b][j][2 * hi + 1]);
        }
      }
    }
  }
}

// Sum of the split-K slices, then the epilogue of the unsplit kernel.
template <bool kSilu>
__global__ __launch_bounds__(256, 4) void fp8_qpn8_tile_reduce_sm75_kernel(
    TileKernelArgs p) {
  const size_t n_rows = static_cast<size_t>(p.n_out) * (kSilu ? 2 : 1);
  const size_t total = static_cast<size_t>(p.m) * p.n_out;
  const size_t slice = static_cast<size_t>(p.m) * n_rows;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int token = static_cast<int>(idx / p.n_out);
    const int c = static_cast<int>(idx % p.n_out);
    const float* at = p.partials + static_cast<size_t>(token) * n_rows + c;
    float gate = 0.0f, up = 0.0f;
    for (int s = 0; s < p.split_k; ++s) {
      gate += __ldg(at + s * slice);
      if constexpr (kSilu) up += __ldg(at + s * slice + p.n_out);
    }
    if constexpr (kSilu) {
      p.o0[idx] = __float2half_rn(onecat::sm75::silu_f32(gate) * up);
    } else {
      *out_at(p, token, c) = __float2half_rn(gate);
    }
  }
}

template <bool kSilu, bool kPerColumn>
OnecatStatus launch_tile(const TileKernelArgs& p, const dim3& grid,
                         cudaStream_t stream) {
  if (p.split_k == 1) {
    fp8_qpn8_tile_sm75_kernel<kSilu ? kStoreSilu : kStore, kSilu, kPerColumn>
        <<<grid, kThreads, 0, stream>>>(p);
    return onecat::sm75::check_kernel_launch("fp8_qpn8_tile_sm75_kernel");
  }
  fp8_qpn8_tile_sm75_kernel<kPartials, kSilu, kPerColumn>
      <<<grid, kThreads, 0, stream>>>(p);
  OnecatStatus status =
      onecat::sm75::check_kernel_launch("fp8_qpn8_tile_sm75_kernel(split)");
  if (status != ONECAT_OK) return status;
  const size_t total = static_cast<size_t>(p.m) * p.n_out;
  const unsigned blocks = static_cast<unsigned>(
      std::min<size_t>((total + 255u) / 256u, 65535u));
  fp8_qpn8_tile_reduce_sm75_kernel<kSilu><<<blocks, 256, 0, stream>>>(p);
  return onecat::sm75::check_kernel_launch("fp8_qpn8_tile_reduce_sm75_kernel");
}

}  // namespace

bool fp8_qpn8_tile_takes(const Fp8TileArgs& a, int32_t sms) {
  if (!fp8_qpn8_tile_serves(a.m, a.n_out, a.fuse_silu_mul, a.k, a.block_n)) {
    return false;
  }
  // A scale covers whole groups of 8 columns or divides one; along K it covers
  // a power of two of 64-K steps or the whole row.
  const bool shape_ok =
      (a.k % 64) == 0 && a.block_n > 0 &&
      (a.block_n % 8 == 0 || 8 % a.block_n == 0) && a.block_k >= 64 &&
      ((a.block_k & (a.block_k - 1)) == 0 || a.block_k >= a.k);
  const bool aligned =
      (reinterpret_cast<uintptr_t>(a.input) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(a.codes) & 15u) == 0u;
  if (!shape_ok || !aligned) return false;
  int64_t width_sum = 0;
  for (int32_t i = 0; i < a.num_outs; ++i) {
    // The kernels store two FP16 values at once; main's copy behind several
    // outputs also takes an output that is only 2-byte aligned.
    if (a.outputs[i] == nullptr ||
        (reinterpret_cast<uintptr_t>(a.outputs[i]) & 3u) != 0u ||
        a.widths[i] % 8 != 0) {
      return false;
    }
    width_sum += a.widths[i];
  }
  // main's paths skip a null output and stop at the sum of the widths.
  if (width_sum != a.n_out) return false;
  const int32_t split = fp8_qpn8_tile_split(
      a.m, fp8_qpn8_column_ctas(a.n_out, a.fuse_silu_mul), a.fuse_silu_mul, a.k,
      sms);
  return fp8_qpn8_partials_fit(split, a.m, a.n_out, a.fuse_silu_mul,
                               a.workspace, a.workspace_bytes);
}

OnecatStatus launch_fp8_qpn8_tile_sm75(const Fp8TileArgs& a, int32_t sms,
                                       cudaStream_t stream) {
  TileKernelArgs p{};
  p.input = a.input;
  p.codes = static_cast<const uint4*>(a.codes);
  p.scales = a.scales;
  const auto out = [&](int i) {
    return i < a.num_outs ? a.outputs[i] : nullptr;
  };
  const auto width = [&](int i) { return i < a.num_outs ? a.widths[i] : 0; };
  p.o0 = out(0);
  p.o1 = out(1);
  p.o2 = out(2);
  p.o3 = out(3);
  p.w0 = width(0);
  p.w1 = width(1);
  p.w2 = width(2);
  p.w3 = width(3);
  p.e0 = p.w0;
  p.e1 = p.e0 + p.w1;
  p.e2 = p.e1 + p.w2;
  p.partials = static_cast<float*>(a.workspace);
  p.m = a.m;
  p.n_out = a.n_out;
  p.k = a.k;
  p.block_n = a.block_n;
  // A block_k beyond K is one scale over the whole row.
  const int32_t scale_k = std::min(a.block_k, a.k);
  p.num_kb = onecat::sm75::ceil_div(a.k, scale_k);
  int32_t shift = 0;
  while ((64 << shift) < scale_k) ++shift;
  p.kb_shift = shift;
  const int32_t columns = fp8_qpn8_column_ctas(a.n_out, a.fuse_silu_mul);
  p.split_k =
      fp8_qpn8_tile_split(a.m, columns, a.fuse_silu_mul, a.k, sms);
  const dim3 grid(
      static_cast<unsigned>(columns),
      static_cast<unsigned>(onecat::sm75::ceil_div(a.m, kFp8TileTokens)),
      static_cast<unsigned>(p.split_k));
  if (a.block_n < 8) {
    return a.fuse_silu_mul ? launch_tile<true, true>(p, grid, stream)
                           : launch_tile<false, true>(p, grid, stream);
  }
  return a.fuse_silu_mul ? launch_tile<true, false>(p, grid, stream)
                         : launch_tile<false, false>(p, grid, stream);
}

}  // namespace onecat::sm75::gemm_detail

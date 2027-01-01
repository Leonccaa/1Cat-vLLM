// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_gemm_fp16_rows and onecat_gemm_fp16_stack for the 17 to 256 rows of a
// pass that checks drafts (SM70).
//
// The vendor's library cuts the output into tiles of 64 x 64. At these sizes
// that gives 80 to 96 blocks for 80 SMs, each with few loads on their way, and
// one launch a weight. Here the tiles fit the weights, so that one wave of
// blocks does the work:
//   - A block computes 16 * `pairs` outputs of one of the `tiles` tiles of up
//     to 64 tokens. `parts` warps share the columns of a pair, and their sums
//     meet in shared memory.
//   - A warp multiplies its 16 weight rows by all tokens of the tile, so a
//     weight is loaded once a tile. Weight rows are the multiply's operand A,
//     tokens its operand B.
//   - Weights come a cache line at a time, one line ahead. Activations come
//     through the L1 cache, which all pairs of a block share.
//   - A block has only as many warps as leave registers for all loads of a
//     step (`max_warps`): with more, loads wait for multiplications.
// Every block belongs to one part of the weight's rows: those with the same
// matrix, input and output.
//
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <algorithm>
#include <climits>
#include <cmath>

#include "dense_tc_mma_sm70.cuh"
#include "fp16_gemm_common.cuh"
#include "fp16_rows.cuh"
#include "onecat/ops_gemm.h"
#include "runtime/internal.hpp"

namespace onecat::sm70::fp16_rows {

namespace {

using dense_tc::reduce_quad_pairs;
using fp16_detail::m8_clamped_relu2;

constexpr int kSms = 80;
constexpr int kLeastGroups = 3;  // of 8 tokens in a tile
constexpr int kMostGroups = 8;
constexpr int kMostParts = 5;  // of the weight's rows in a launch

struct Shape {
  int tiles;  // of tokens
  int pairs;  // of groups of 8 weight rows a block has
  int parts;  // warps that share the columns of a pair
};

struct Part {
  const half* w;   // [n, k0]
  const half* w1;  // [n, k1] beside it
  const half* a;   // [m, lda]
  void* c;         // [m, ldc]
  int lda, ldc;
  int n;
  int block;    // its first one
  float limit;  // of the activation, 0 without
  int fp32;
  int wide;  // the output can be stored 8 values at a time
};

struct Call {
  Part part[kMostParts];
  const half* a1;  // input of w1
  int lda1;
  int m;
  int k0, k1;
  Shape shape;
};

// Warps a block may have so that `groups` groups of 8 tokens fit its registers.
constexpr int max_warps(int groups) {
  return groups <= 3 ? 16 : groups <= 5 ? 12 : 8;
}

// Half a cache line of a row in each of two groups of 8 rows.
struct Line {
  uint4 a0, a1, b0, b1;
};

__device__ __forceinline__ Line load_line(const half* w, unsigned below) {
  const auto* pa = reinterpret_cast<const uint4*>(w);
  const auto* pb = reinterpret_cast<const uint4*>(w + below);
  return {__ldcs(pa), __ldcs(pa + 1), __ldcs(pb), __ldcs(pb + 1)};
}

// Adds `lines` windows of columns, `step` elements apart. The second group of
// weight rows is `below` the first, a group of tokens is `down` below the one
// before it, and the last group is `last` below the first.
template <int kGroups>
__device__ __forceinline__ void multiply(MmaAcc8 (&acc)[2][kGroups],
                                         const half* w, unsigned below,
                                         const half* x, unsigned down,
                                         unsigned last, unsigned step,
                                         int lines) {
  const uint4 none = make_uint4(0u, 0u, 0u, 0u);
  Line next = {none, none, none, none};
  if (lines > 0) next = load_line(w, below);
#pragma unroll 1
  for (int i = 0; i < lines; ++i) {
    const Line now = next;
    w += step;
    if (i + 1 < lines) next = load_line(w, below);
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const auto* p = reinterpret_cast<const uint4*>(
          x + (g == kGroups - 1 ? last : g * down));
      const uint4 x0 = __ldg(p), x1 = __ldg(p + 1);
      acc[0][g].mma(now.a0.x, now.a0.y, x0.x, x0.y);
      acc[1][g].mma(now.b0.x, now.b0.y, x0.x, x0.y);
      acc[0][g].mma(now.a0.z, now.a0.w, x0.z, x0.w);
      acc[1][g].mma(now.b0.z, now.b0.w, x0.z, x0.w);
      acc[0][g].mma(now.a1.x, now.a1.y, x1.x, x1.y);
      acc[1][g].mma(now.b1.x, now.b1.y, x1.x, x1.y);
      acc[0][g].mma(now.a1.z, now.a1.w, x1.z, x1.w);
      acc[1][g].mma(now.b1.z, now.b1.w, x1.z, x1.w);
    }
    x += step;
  }
}

template <int kGroups, bool kBeside>
__global__ __launch_bounds__(max_warps(kGroups) * 32,
                             1) void fp16_rows_verify_kernel(const Call d) {
  extern __shared__ float sums[];  // [part][token][weight row]
  Part at = d.part[0];
#pragma unroll
  for (int i = 1; i < kMostParts; ++i) {
    if (static_cast<int>(blockIdx.x) >= d.part[i].block) at = d.part[i];
  }
  const int pairs = d.shape.pairs, parts = d.shape.parts;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;  // which 16 of a window's columns
  const int row8 = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int pair = warp % pairs, part = warp / pairs;
  const int rows = pairs * 16, row0 = (blockIdx.x - at.block) * rows;
  const int first = blockIdx.y * d.m / d.shape.tiles;
  const int tokens = (blockIdx.y + 1) * d.m / d.shape.tiles - first;

  // Rows past the last one repeat it and are not stored: of the weight, and of
  // the last group of tokens.
  const int top = row0 + pair * 16;
  const int row_a = min(top + row8, at.n - 1);
  const int row_b = min(top + 8 + row8, at.n - 1);
  constexpr int kLast = (kGroups - 1) * 8;
  const int last = min(kLast + row8, tokens - 1) - row8;
  const unsigned step = parts * kWindow;

  MmaAcc8 acc[2][kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    acc[0][g].zero();
    acc[1][g].zero();
  }
  const int lines0 = d.k0 / kWindow;
  if (top < at.n) {
    const int skip = part * kWindow + quad * 16;
    multiply(acc, at.w + static_cast<size_t>(row_a) * d.k0 + skip,
             (row_b - row_a) * d.k0,
             at.a + static_cast<size_t>(first + row8) * at.lda + skip,
             8 * at.lda, last * at.lda, step, ceil_div(lines0 - part, parts));
    if constexpr (kBeside) {
      // The windows of the matrix beside go on where the first one's end.
      const int begin = lines0 <= part
                            ? part - lines0
                            : (parts - (lines0 - part) % parts) % parts;
      const int on = begin * kWindow + quad * 16;
      multiply(acc, at.w1 + static_cast<size_t>(row_a) * d.k1 + on,
               (row_b - row_a) * d.k1,
               d.a1 + static_cast<size_t>(first + row8) * d.lda1 + on,
               8 * d.lda1, last * d.lda1, step,
               ceil_div(d.k1 / kWindow - begin, parts));
    }
  }

  const int r = 4 * ((lane >> 4) & 1) + (lane & 1);
  const int token = part * kGroups * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      MmaAcc8& v = acc[h][g];
      reduce_quad_pairs(v);
      if (quad != 0) continue;
      float* s = sums + (token + g * 8) * rows + pair * 16 + h * 8 + r;
      s[0] = v.v0;
      s[rows] = v.v1;
      s[2] = v.v2;
      s[rows + 2] = v.v3;
      s[4 * rows] = v.v4;
      s[5 * rows] = v.v5;
      s[4 * rows + 2] = v.v6;
      s[5 * rows + 2] = v.v7;
    }
  }
  __syncthreads();

  if (at.wide) {
    const int eights = rows >> 3;
    for (int e = threadIdx.x; e < tokens * eights; e += blockDim.x) {
      const int t = e / eights, col = (e - t * eights) * 8;
      if (row0 + col >= at.n) continue;
      float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hi = lo;
      for (int q = 0; q < parts; ++q) {
        const auto* s = reinterpret_cast<const float4*>(
            sums + (q * kGroups * 8 + t) * rows + col);
        const float4 u = s[0], v = s[1];
        lo = make_float4(lo.x + u.x, lo.y + u.y, lo.z + u.z, lo.w + u.w);
        hi = make_float4(hi.x + v.x, hi.y + v.y, hi.z + v.z, hi.w + v.w);
      }
      const half2 o[4] = {
          __floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w),
          __floats2half2_rn(hi.x, hi.y), __floats2half2_rn(hi.z, hi.w)};
      half* to = static_cast<half*>(at.c) +
                 static_cast<size_t>(first + t) * at.ldc + row0 + col;
      *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(o);
    }
    return;
  }
  for (int e = threadIdx.x; e < tokens * rows; e += blockDim.x) {
    const int t = e / rows, col = e - t * rows;
    if (row0 + col >= at.n) continue;
    float value = 0.0f;
    for (int q = 0; q < parts; ++q) {
      value += sums[(q * kGroups * 8 + t) * rows + col];
    }
    const size_t to = static_cast<size_t>(first + t) * at.ldc + row0 + col;
    if (at.fp32) {
      static_cast<float*>(at.c)[to] = value;
    } else {
      if (at.limit != 0.0f) value = m8_clamped_relu2(value, at.limit);
      static_cast<half*>(at.c)[to] = __float2half_rn(value);
    }
  }
}

template <int kGroups>
void launch(const Call& d, int blocks, bool beside, cudaStream_t stream) {
  const Shape& s = d.shape;
  const dim3 grid(blocks, s.tiles);
  const int warps = s.pairs * s.parts;
  const size_t bytes = sizeof(float) * warps * kGroups * 8 * 16;
  if (beside) {
    fp16_rows_verify_kernel<kGroups, true>
        <<<grid, warps * 32, bytes, stream>>>(d);
  } else {
    fp16_rows_verify_kernel<kGroups, false>
        <<<grid, warps * 32, bytes, stream>>>(d);
  }
}

int groups_of(int m, int tiles) { return ceil_div(ceil_div(m, tiles), 8); }

int blocks_of(const Part* part, int count, int pairs) {
  int blocks = 0;
  for (int i = 0; i < count; ++i) blocks += ceil_div(part[i].n, pairs * 16);
  return blocks;
}

// What a block takes in microseconds: the loads from the L2 cache, the wait for
// them in every step and the multiplications go on side by side, the sums come
// after them. Fitted to 6,800 measured shapes of 20 matrices; what it prefers
// is 1.6% slower than the fastest one on average, and 11% at most.
float block_time(int m, int windows, const Shape& s) {
  const int tokens = ceil_div(m, s.tiles), groups = ceil_div(tokens, 8);
  const float loads = 0.0038f * windows * (tokens + 16 * s.pairs);
  const float waits = windows * (0.33f + 0.07f * groups) / s.parts;
  const float tensor = 0.019f * windows * s.pairs * groups;
  return std::sqrt(loads * loads + waits * waits + tensor * tensor) +
         0.032f * s.parts * (s.pairs * (1 + groups) + groups);
}

Shape pick(const Part* part, int count, int m, int windows) {
  // An output head takes many waves: small blocks, of which two fit an SM.
  if (blocks_of(part, count, 1) >= 1024) return {ceil_div(m, 64), 2, 4};
  Shape best{};
  float least = 0.0f;
  for (int tiles = 1; tiles <= 8; ++tiles) {
    const int groups = groups_of(m, tiles);
    if (groups < kLeastGroups || groups > kMostGroups) continue;
    for (int pairs = 1; pairs <= max_warps(groups); ++pairs) {
      const int blocks = blocks_of(part, count, pairs) * tiles;
      for (int parts = 1; parts * pairs <= max_warps(groups); ++parts) {
        const Shape s{tiles, pairs, parts};
        const float time = block_time(m, windows, s) * ceil_div(blocks, kSms);
        if (best.tiles == 0 || time < least) {
          best = s;
          least = time;
        }
      }
      // More rows a block would leave SMs without one.
      if (blocks <= kSms) break;
    }
  }
  return best;
}

bool possible(const Shape& s, int m) {
  if (s.tiles < 1 || s.pairs < 1 || s.parts < 1) return false;
  const int groups = groups_of(m, s.tiles);
  return groups >= kLeastGroups && groups <= kMostGroups &&
         s.pairs * s.parts <= max_warps(groups);
}

OnecatStatus launch_parts(Call& d, int count, int shape, cudaStream_t stream) {
  const int windows = (d.k0 + d.k1) / kWindow;
  d.shape = {shape / 10000, shape / 100 % 100, shape % 100};
  if (shape < 0 || !possible(d.shape, d.m)) {
    d.shape = pick(d.part, count, d.m, windows);
  }
  int blocks = 0;
  for (int i = 0; i < kMostParts; ++i) {
    d.part[i].block = i < count ? blocks : INT_MAX;
    if (i < count) blocks += ceil_div(d.part[i].n, d.shape.pairs * 16);
  }
  const bool beside = d.k1 > 0;
  switch (groups_of(d.m, d.shape.tiles)) {
    case 3:
      launch<3>(d, blocks, beside, stream);
      break;
    case 4:
      launch<4>(d, blocks, beside, stream);
      break;
    case 5:
      launch<5>(d, blocks, beside, stream);
      break;
    case 6:
      launch<6>(d, blocks, beside, stream);
      break;
    case 7:
      launch<7>(d, blocks, beside, stream);
      break;
    default:
      launch<8>(d, blocks, beside, stream);
  }
  return check_kernel_launch("fp16_rows_verify_kernel");
}

}  // namespace

OnecatStatus launch_verify(const RowsPod& d, const fp8_detail::SplitOutPod& out,
                           int shape, cudaStream_t stream) {
  half* const outs[5] = {out.o0, out.o1, out.o2, out.o3, out.o4};
  const int ends[5] = {out.e0, out.e1, out.e2, out.e3, out.e4};
  const int widths[5] = {out.n0, out.n1, out.n2, out.n3, out.n4};
  const bool beside = d.w1 != nullptr;
  Call call{};
  call.a1 = beside ? d.a1 : nullptr;
  call.lda1 = d.lda1;
  call.m = d.m;
  call.k0 = d.k0;
  call.k1 = d.k - d.k0;

  int count = 0;
  for (int row = 0, w = 0, o = 0; row < d.n;) {
    while (row >= d.end[w]) ++w;
    while (row >= ends[o]) ++o;
    const bool late = row >= d.split_a;
    int end = std::min(d.end[w], ends[o]);
    if (!late) end = std::min(end, d.split_a);
    const size_t in_matrix = row - (w > 0 ? d.end[w - 1] : 0);
    const int in_output = row - (o > 0 ? ends[o - 1] : 0);

    Part& p = call.part[count++];
    p.w = d.w[w] + in_matrix * d.k0;
    p.w1 = beside ? d.w1 + in_matrix * call.k1 : nullptr;
    const bool second = late && !beside && d.a1 != nullptr;
    p.a = second ? d.a1 : d.a;
    p.lda = second ? d.lda1 : d.lda;
    p.fp32 = d.out_fp32 >> o & 1;
    p.c =
        p.fp32
            ? static_cast<void*>(reinterpret_cast<float*>(outs[o]) + in_output)
            : outs[o] + in_output;
    p.ldc = widths[o];
    p.n = end - row;
    p.limit = late ? d.clamp : 0.0f;
    p.wide = p.fp32 == 0 && p.limit == 0.0f && p.n % 8 == 0 && p.ldc % 8 == 0 &&
             reinterpret_cast<uintptr_t>(p.c) % 16 == 0;
    row = end;
    if (count == kMostParts || row == d.n) {
      const OnecatStatus status = launch_parts(call, count, shape, stream);
      if (status != ONECAT_OK) return status;
      count = 0;
    }
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::fp16_rows

extern "C" OnecatStatus onecat_gemm_fp16_stack(
    const OnecatGemmFp16StackDesc* desc, OnecatStream stream) {
  using namespace onecat::sm70::fp16_rows;
  if (desc == nullptr || desc->a == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_stack: null input");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int count = desc->num_weights, m = desc->m, k = desc->k;
  if (count < 1 || count > kMostParts || m <= kDecodeRows || m > kVerifyRows ||
      k < kWindow || k % kWindow != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_stack: takes 1 to 5 weights, 17 to 256 rows and "
        "whole windows of 64 columns");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(guard.err, "onecat_gemm_fp16_stack");
  }
  Call d{};
  d.m = m;
  d.k0 = k;
  uintptr_t inputs = reinterpret_cast<uintptr_t>(desc->a);
  for (int i = 0; i < count; ++i) {
    Part& p = d.part[i];
    p.w = static_cast<const half*>(desc->weights[i]);
    p.a = static_cast<const half*>(desc->a);
    p.lda = k;
    p.c = desc->outputs[i];
    p.n = p.ldc = desc->weight_rows[i];
    if (p.w == nullptr || p.c == nullptr || p.n < 1) {
      onecat::detail::set_last_error(
          "onecat_gemm_fp16_stack: a weight without rows, data or an output");
      return ONECAT_ERR_INVALID_ARG;
    }
    inputs |= reinterpret_cast<uintptr_t>(p.w);
    p.wide = p.n % 8 == 0 && reinterpret_cast<uintptr_t>(p.c) % 16 == 0;
  }
  if (inputs % 16 != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_stack: the input and the weights must lie on 16 "
        "bytes");
    return ONECAT_ERR_INVALID_ARG;
  }
  return launch_parts(d, count, desc->shape,
                      onecat::detail::unwrap_stream(stream));
}

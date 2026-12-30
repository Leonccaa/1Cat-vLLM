// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) signed-INT8 QPN8 GEMM of 1 to 8 rows, K % 128 == 0, on
// mma.sync.m16n8k8. Weights are the A operand (16 output columns x 8 k), the
// activations the B operand (8 rows x 8 k).
//
// Fragment mapping without shuffles: lane (g, t) = (lane >> 2, lane & 3) owns
// columns g and g + 8 of the CTA's 16 columns. It loads the 16-byte QPN8 vector
// of those two columns for the k16 groups t and t + 4 of every 128-K block (a
// QPN8 vector holds 16 k of one column), so the k values the A operand of lane
// (g, t) covers are the 16 k of group t (and t + 4). The B operand of the same
// lane is row g's activations for exactly those k, so the sum over k is
// unchanged. Products are exact in FP32. A 128-K block is summed as two 64-K
// halves, each scaled on its own.
//
// Each warp has one 64-K step in flight. More warps per CTA hide the memory
// latency, fewer keep the memory queues short: few_rows_warps picks eight or
// four.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/gemm/int8_qpn8_sm75.h"

#include "comm/nvlink_comm_common.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

namespace onecat::sm75 {
namespace {

// Rows one launch covers (the N extent of m16n8k8).
constexpr int kRows = 8;
// The widest N at which this kernel takes a single row. Beyond it the
// backend's own one-row kernel is as fast or faster.
constexpr int32_t kOneRowColumns = 5760;
// Warps of a CTA (warp w takes the 64-K steps w, w + warps, ...), measured on a
// Quadro RTX 8000 (72 SMs):
// - up to two CTAs per SM: eight, four are too few to hide the latency;
// - beyond that four, which put fewer requests in flight;
// - except for a long K once the grid no longer fits: an SM holds eight CTAs of
//   four warps, and from about five CTAs per SM of the device on its memory is
//   saturated. CTAs that wait for a slot then pay for twice the steps per warp,
//   so eight warps win. A short K has too few steps for that to matter.
constexpr int32_t kLongK = 2048;
constexpr int few_rows_warps(int32_t k, int32_t ctas, int32_t sms,
                             int32_t device_sms) {
  if (ctas <= 2 * sms) return 8;
  if (k < kLongK) return 4;
  return ctas <= 8 * sms && ctas <= 5 * device_sms ? 4 : 8;
}
static_assert(few_rows_warps(1920, 144, 72, 72) == 8, "two CTAs per SM");
static_assert(few_rows_warps(1920, 145, 72, 72) == 4, "above two CTAs per SM");
static_assert(few_rows_warps(1920, 2176, 72, 72) == 4, "short K, wide N");
static_assert(few_rows_warps(2048, 360, 72, 72) == 4, "five CTAs a device SM");
static_assert(few_rows_warps(2048, 361, 72, 72) == 8, "memory saturated");
static_assert(few_rows_warps(2048, 288, 36, 72) == 4, "eight CTAs a stream SM");
static_assert(few_rows_warps(2048, 289, 36, 72) == 8, "partition full");

// k16 groups (one per lane & 3) of a 64-K step.
constexpr int kStepGroups = 4;
// Distance in uint4 of the QPN8 vectors of columns c and c + 8 of a CTA's 16.
constexpr int kColumnPair = 8;

// Eight k pairs (two int8 -> half2 each) of one 16-k group of one column.
struct WeightPairs {
  uint32_t p[8];
};

__device__ __forceinline__ WeightPairs expand_codes(const uint4 packed) {
  WeightPairs w;
  int8x4_to_h2x2(packed.x, w.p[0], w.p[1]);
  int8x4_to_h2x2(packed.y, w.p[2], w.p[3]);
  int8x4_to_h2x2(packed.z, w.p[4], w.p[5]);
  int8x4_to_h2x2(packed.w, w.p[6], w.p[7]);
  return w;
}

// acc += W[16 cols x 16 k] * X^T for one k16 group: eight m16n8k8 steps.
__device__ __forceinline__ void mma_group(float (&acc)[4],
                                          const WeightPairs& lo,
                                          const WeightPairs& hi,
                                          const uint4 x_first,
                                          const uint4 x_second) {
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[0], hi.p[0],
                      x_first.x);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[1], hi.p[1],
                      x_first.y);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[2], hi.p[2],
                      x_first.z);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[3], hi.p[3],
                      x_first.w);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[4], hi.p[4],
                      x_second.x);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[5], hi.p[5],
                      x_second.y);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[6], hi.p[6],
                      x_second.z);
  mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], lo.p[7], hi.p[7],
                      x_second.w);
}

template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, 4) void
int8_qpn8_few_rows_sm75_kernel(const uint4* __restrict__ codes,
                               const half* __restrict__ group_scales,
                               const half* __restrict__ input,
                               const MultiOutPod mo, int n, int k, int m,
                               float alpha) {
  static_assert(kWarps % 2 == 0, "a warp's scale row moves by whole K blocks");
  alignas(16) __shared__ float partials[kWarps][kRows][17];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int groups_k16 = k >> 4;
  const int steps = k >> 6;
  const int col_base = tile32 * 32 + half_out * 16;
  const int col_lo = col_base + g;

  // First words of the lane. The pointers advance by a constant per step, so no
  // address is computed between a step's products and the next loads.
  // 16-byte vector of column col_lo for k16 group `group`; the one of column
  // col_lo + 8 lies kColumnPair further on.
  const int group = warp * kStepGroups + t;
  const uint4* codes_at =
      codes + (static_cast<size_t>(tile32) * groups_k16 + group) * 32 +
      half_out * 16 + g;
  // Token rows beyond M read row M - 1 (never stored).
  const uint4* x_at = reinterpret_cast<const uint4*>(
      input + static_cast<size_t>(g < m ? g : m - 1) * k + group * 16);
  // Column scales of the step's 128-K block, `n` apart per block.
  const half* scales_at =
      group_scales + static_cast<size_t>(warp >> 1) * n + col_lo;
  const size_t scales_stride = static_cast<size_t>(kWarps / 2) * n;

  // c0/c1: column col_lo, tokens 2t / 2t+1; c2/c3: column col_lo + 8.
  // Warp-uniform loop: every lane executes every mma.sync. Not unrolled: the
  // compiler would load two steps at once.
  float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
  for (int step = warp; step < steps; step += kWarps) {
    const uint4 packed_lo = __ldcs(codes_at);
    const uint4 packed_hi = __ldcs(codes_at + kColumnPair);
    const uint4 x_first = __ldg(x_at);
    const uint4 x_second = __ldg(x_at + 1);
    const half half_lo = __ldg(scales_at);
    const half half_hi = __ldg(scales_at + 8);
    codes_at += kWarps * kStepGroups * 32;
    x_at += kWarps * kStepGroups * 2;
    scales_at += scales_stride;

    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_group(sum, expand_codes(packed_lo), expand_codes(packed_hi), x_first,
              x_second);
    const float sc_lo = __half2float(half_lo);
    const float sc_hi = __half2float(half_hi);
    tot[0] = fmaf(sum[0], sc_lo, tot[0]);
    tot[1] = fmaf(sum[1], sc_lo, tot[1]);
    tot[2] = fmaf(sum[2], sc_hi, tot[2]);
    tot[3] = fmaf(sum[3], sc_hi, tot[3]);
  }

  partials[warp][2 * t][g] = tot[0];
  partials[warp][2 * t + 1][g] = tot[1];
  partials[warp][2 * t][g + 8] = tot[2];
  partials[warp][2 * t + 1][g + 8] = tot[3];
  __syncthreads();
  if (tid < kRows * 16) {
    const int row = tid >> 4;
    const int c_loc = tid & 15;
    if (row < m) {
      float val = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val += partials[w][row][c_loc];
      qpn_store_multi_out(mo, row, col_base + c_loc, n,
                          __float2half_rn(val * alpha));
    }
  }
}

}  // namespace

bool int8_qpn8_few_rows_serves(const void* a_fp16, int32_t m, int32_t n,
                               int32_t k) {
  return m >= 1 && m <= kRows && (m > 1 || n <= kOneRowColumns) &&
         n % 32 == 0 && k % 128 == 0 &&
         (reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u;
}

OnecatStatus launch_int8_qpn8_few_rows(const half* a_fp16, const void* codes,
                                       const half* scales_f16,
                                       const MultiOutPod& mo, int32_t m,
                                       int32_t n, int32_t k, float alpha,
                                       OnecatStream stream) {
  const int device = onecat::detail::unwrap_stream_device(stream);
  int32_t sms = 0;
  if (const OnecatStatus status =
          onecat::comm::query_onecat_stream_sm_count(device, stream, &sms);
      status != ONECAT_OK) {
    return status;
  }
  int32_t device_sms = 0;
  if (const OnecatStatus status =
          onecat::detail::device_sm_count(device, &device_sms);
      status != ONECAT_OK) {
    return status;
  }
  const int32_t ctas = n >> 4;
  const uint4* const weights = static_cast<const uint4*>(codes);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (few_rows_warps(k, ctas, sms, device_sms) == 8) {
    int8_qpn8_few_rows_sm75_kernel<8><<<ctas, 8 * 32, 0, cu_stream>>>(
        weights, scales_f16, a_fp16, mo, n, k, m, alpha);
  } else {
    int8_qpn8_few_rows_sm75_kernel<4><<<ctas, 4 * 32, 0, cu_stream>>>(
        weights, scales_f16, a_fp16, mo, n, k, m, alpha);
  }
  return check_kernel_launch("int8_qpn8_few_rows_sm75_kernel");
}

}  // namespace onecat::sm75

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: KDA chunked prefill (WY form, chunk 64): prep kernel and forward.
//
// Included once by each architecture that has the kernel (sm70: kda_chunk_prefill.cu, sm75:
// kda_chunk_prefill_sm75.cu), which defines launch_recurrence with its tensor-core recurrence.
//
// Same maths as kda_recurrent.cu, evaluated per chunk of 64 tokens instead of token by token. The
// stages are: the prep kernel (gate cumsum, beta, L2 normalisation, intra-chunk matrices A and Aqk,
// inversion, A_bar, P and the operand tiles of the recurrence, one block per chunk and head) and the HMMA
// recurrence over the chunks (state in registers), all launched by onecat_kda_chunk_prefill_forward.
//
// The kernel computes the full chunks of every sequence of the call that has at least
// ONECAT_KDA_CHUNK_MIN_CHUNKS of them, counted from the first token of the sequence in the call; the tokens
// behind the last full chunk and every shorter sequence are the recurrent kernel's
// (OnecatKdaRecurrentDesc::chunk_tokens). A continuation (a sequence that already has state) resumes from
// its slot, the state carries the history.
//
// Precision: every operand of the tensor-core products is a pair of FP16 numbers and every sum is FP32
// (kda_chunk_recurrent_common.cuh), the gate cumsum is FP64. The result stays at the FP32 rounding level
// of kda_recurrent.cu; test_kda_chunk measures both kernels against an FP64 model.
//
// Gate floor: the launcher accepts lower_bound in [-5.4, 0] and rejects a lower floor rather than falling
// back to the recurrent kernel. This is the range the kernel is specified and tested for; the prep kernel
// forms no positive exponent, so the bound is a contract of the caller, not a numeric need.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.

#pragma once

#include "kernels/common/core_common.cuh"
#include "kernels/ssm/kda_chunk_layout.cuh"
#include "runtime/internal.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

using namespace onecat::chunk_wy;
using namespace onecat::kda_chunk;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

// Launches the recurrence over one window on the tensor cores of the including library.
OnecatStatus launch_recurrence(const RecurrentArgs& args, dim3 grid, cudaStream_t stream, int device);

bool is_aligned(const void* p, uintptr_t bytes) {
  return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}

constexpr int kLanes = 32;
constexpr int kKeysPerLane = kHeadDim / kLanes;  // 4
constexpr float kL2Eps = 1e-6f;          // as kda_recurrent.cu
constexpr double kRcpLn2 = 1.4426950408889634;
constexpr float kMinLowerBound = -5.4f;
// A pair section of the workspace as the kernels address it.
struct PairOut {
  __half* hi;
  __half* lo;
};

PairOut pair_out(char* ws, const PairSection& s) {
  return PairOut{reinterpret_cast<__half*>(ws + s.hi), reinterpret_cast<__half*>(ws + s.lo)};
}

PairTile pair_tile(const char* ws, const PairSection& s) {
  return PairTile{reinterpret_cast<const __half*>(ws + s.hi), reinterpret_cast<const __half*>(ws + s.lo)};
}

__device__ __forceinline__ void load_half4(const __half* p, float (&out)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = hi.x;
  out[3] = hi.y;
}

__device__ __forceinline__ void store_half4(__half* p, const float (&v)[4]) {
  const __half2 lo = __floats2half2_rn(v[0], v[1]);
  const __half2 hi = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                 *reinterpret_cast<const uint32_t*>(&hi));
}

// Four values as pairs at element `at` of a pair section.
__device__ __forceinline__ void store_pair4(const PairOut& out, int64_t at, const float (&v)[4]) {
  float h[4], l[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    split_pair(v[i], h[i], l[i]);
  }
  store_half4(out.hi + at, h);
  store_half4(out.lo + at, l);
}

// ---- Prep kernel: gate, normalisation, intra-chunk matrices, inversion, A_bar, P and the tiles ----
//
// One block per (chunk, head) of a window (block x is the chunk window_first_chunk + x; the windows cover
// the caller's num_chunks, an upper bound, and blocks that find no chunk leave), 256 threads. It turns the raw gate, beta and the convolved q and k into the operands of the HMMA recurrence
// kernel, in the layouts that kernel reads without a transpose (the GDN recurrence,
// gdn_chunk_recurrent_sm70_kernel, loads the same shapes). C is window_capacity(); chunk x of the window
// owns the 64 token rows from workspace_row() on. Every operand is written as a pair (high and low halves
// in two sections of the same shape):
//   a_bar, p_mat   FP16 [H][C * 64][64]: row-major 64-wide rows, loaded as 8-half vectors with
//                  (row + token) * 64 + c0 (the GDN a_bar / p_mat layout).
//   k_tilde, q_tilde, k_gate   FP16 [H][C * 64][128], head-major: one (head, chunk) is a contiguous 16 KiB
//                  block that the recurrence stages with row = idx >> 4, column = (idx & 15) * 8
//                  (GDN load_qk_slot) into 136-half padded shared-memory rows, fully coalesced.
//   g_cum          FP32 [chunk of the window][H][128]: the G of the last token of every chunk, the one
//                  value of the gate the recurrence still needs (the state decays by 2^G_last).
// Everything else stays in shared memory: nothing the kernel computes between the raw inputs and these
// outputs touches global memory.
//
// Gate: G_i[c] = (sum over s <= i of lower_bound * sigmoid(exp(a_log) (g_raw[s][c] + dt_bias[c]))) / ln 2,
// chunk-local (the chunk restarts at its first token), in log2 units. The gates are all negative, so the
// sum has no cancellation, but it reaches several hundred bits in a chunk, where FP32 keeps 1e-5 of a bit
// and a decay 2^(G_i - G_j) of close rows would inherit that error. Each slice of channels is therefore
// cumulated in FP64 by one warp scan per channel; shared memory keeps the G of the last row of every
// 4-row tile in FP64 (`gn`) and, per row, the small FP32 distance G_row - gn to the end of its own tile, so
// every difference of two G is formed from small numbers. q and k are L2-normalised over all 128 channels
// (q times `scale`) in FP32. K~ = k 2^G, Q~ = q 2^G and Kg = k 2^(G_last - G): the exponents are never
// positive, the products only underflow, and the values never exceed |k| and |q|, so no clamp is needed
// there. They are written while the slices of channels pass through shared memory for the intra-chunk
// matrices.
//
// The intra-chunk matrices A and Aqk are never stored: A goes straight into the inversion tile and Aqk
// straight to p_mat, clamped to the FP16 range like A_bar.
//
// Cutting of the matrices: the strictly lower 64 x 64 triangle is cut into 4 x 4 tiles of one thread
// each (16 outputs per matrix, 120 strictly lower tiles plus 16 diagonal tiles), so no thread works on a
// tile that the causal mask would discard:
//   diagonal tile    the decay 2^(G_i - G_j) is evaluated element by element, the exponent is masked BEFORE
//                    the exp2 (never positive, also in the discarded half)
//   lower tile (ti > tj)  2^(G_i - G_j) = 2^(G_i - gn) * 2^(gn - G_j) with gn = G of the LAST row of the column
//                    tile tj: G only falls, so both exponents are <= 0 and both factors stay <= 1. The column
//                    factor depends on the column tile alone and is formed once per row while staging
//                    (`kh`); the row factor costs four exp2 per channel and thread.
// The exponent of the larger distances reaches 63 rows * 7.2 bit and underflows; the true product is then
// below its other factor, so the underflow only drops terms that are already negligible. Warps 6 and 7 (the
// last kDiagonalThreads threads) hold the 16 diagonal tiles, each split into two row sets and two channel
// halves (one exp2 per product, the SFU is its limit); threads 0..kLowerTiles - 1 (120, warps 0..3) hold the
// lower tiles over all channels of the slice. The sum over the 128 channels runs in slices staged in shared
// memory.
//
// A_bar = (I + A)^-1 diag(beta) reuses the GDN inversion: invert_unit_lower_64 inverts (I - X) for the
// strictly lower X in the tile, so the tile holds X = -A (beta is already part of A) and 1 on the
// diagonal.
constexpr int kWyThreads = 256;
constexpr int kTile = 4;
constexpr int kTilesPerChunk = kChunk / kTile;
constexpr int kLowerTiles = kTilesPerChunk * (kTilesPerChunk - 1) / 2;
constexpr int kSliceChannels = 16;
constexpr int kSliceRowStride = kChunk + 4;  // floats per channel plane; a multiple of 4 for the float4 reads
constexpr int kSliceQuads = kSliceChannels / 4;
// Warps 6 and 7: the 16 diagonal tiles, each cut into two row sets (rows 0 and 3: 5 of the 10 products, rows 1
// and 2: 5) and two channel halves of every slice. One element keeps one chain over the channels of its half,
// so cutting by rows changes no sum.
constexpr int kDiagonalThreads = 64;
constexpr int kDiagonalFirstThread = kWyThreads - kDiagonalThreads;

// The slice is stored channel-major: plane [channel][row]. The intra-chunk tiles read the four consecutive
// rows 4 t .. 4 t + 3 of one channel, which are one 16-byte vector here (a [row][channel] layout needs four
// scalar loads whose addresses sit 4 x stride apart and meet in 2- to 4-way bank conflicts). The staging
// writes and the gate scan walk the rows of a channel, which are consecutive words. In the planes of the
// channels 8..15 the rows are exchanged in groups of 8 (slice_row): the staging threads hold 8 rows of 4
// channel quads, and without the exchange the quads 0 and 2 (and 1 and 3), 8 channels = 544 words apart,
// share their banks.
struct alignas(16) SliceBuffers {
  float g[kSliceChannels][kSliceRowStride];   // gate step, then G_row - gn of the row's own tile (>= 0)
  float q[kSliceChannels][kSliceRowStride];
  float k[kSliceChannels][kSliceRowStride];
  float kh[kSliceChannels][kSliceRowStride];  // k 2^(gn - G) with gn = G of the last row of the tile of the row
  double gn[kSliceChannels][kTilesPerChunk];  // G of the last row of every 4-row tile
};

__device__ __forceinline__ int slice_row(int channel, int row) {
  return row ^ (((channel >> 3) & 1) << 3);
}

// The four rows 4 t .. 4 t + 3 of a channel plane; `row0` is a multiple of 4, which slice_row keeps.
__device__ __forceinline__ void load_rows4(const float (*plane)[kSliceRowStride], int channel, int row0,
                                           float (&out)[4]) {
  const float4 v = *reinterpret_cast<const float4*>(&plane[channel][slice_row(channel, row0)]);
  out[0] = v.x;
  out[1] = v.y;
  out[2] = v.z;
  out[3] = v.w;
}

// The inversion tile alone. Its scratch (32 x kInvStride, the s_tmp of invert_unit_lower_64) lives in the upper
// right 32 x 32 block of the tile itself: the inversion never reads or writes strictly above the diagonal,
// and rows 0..31 x columns 32..63 lie wholly above it. s_tmp[i][j] is tile[i][32 + j] at the same row stride,
// so the bank pattern of the scratch is unchanged. That saves 8320 B of shared memory per block, which is
// what lets three blocks (768 threads) share the 64 KiB of a Turing SM (2 + 1 KiB of reserved memory each).
struct InverseBuffers {
  float tile[kChunk][onecat::chunk_wy::kInvStride];
};

// The slices are dead when the inversion starts, so both share the memory.
union alignas(16) WyBuffers {
  SliceBuffers slice;
  InverseBuffers inverse;
};
// The block also holds s_beta, s_q_scale and s_k_scale (3 x 64 floats). Three blocks per Turing SM need
// 3 x (static + 1 KiB reserved) <= 64 KiB, i.e. at most 20 KiB of static shared memory each.
static_assert(sizeof(WyBuffers) + 3 * kChunk * sizeof(float) <= 20 * 1024, "the prep kernel must fit three blocks per Turing SM");

// Strictly lower tile number idx (0 .. 119) -> tile row ti > tile column tj.
__device__ __forceinline__ void lower_tile_of(int idx, int& ti, int& tj) {
  ti = static_cast<int>((1.0f + sqrtf(1.0f + 8.0f * static_cast<float>(idx))) * 0.5f);
  if (ti * (ti - 1) / 2 > idx) {
    --ti;
  } else if (ti * (ti + 1) / 2 <= idx) {
    ++ti;
  }
  tj = idx - ti * (ti - 1) / 2;
}

struct PrepArgs {
  const __half* qkv;       // [T, 3 * H * 128] q | k | v, row stride qkv_row_stride
  const __half* g_raw;     // [T, H * 128]
  const __half* beta_raw;  // [T, H], row stride beta_row_stride
  const float* a_log;      // [H]
  const float* dt_bias;    // [H * 128]
  const int32_t* state_slots;
  const int32_t* query_start_loc;
  float* g_cum;            // [chunk of the window][H][128]: the G of the last row of every chunk
  PairOut a_bar;
  PairOut p_mat;
  PairOut k_tilde;
  PairOut q_tilde;
  PairOut k_gate;
  WindowSequence* window_sequences;  // [window_rows]: written for the recurrence (list_window_sequences)
  int32_t window_rows;               // rows of the recurrence grid of this window, window_rows()
  int32_t num_seqs;
  int32_t num_heads;
  int32_t window_first_chunk;  // number of the first chunk of the window
  int32_t window_capacity;     // chunks of the workspace per head, window_capacity()
  int64_t qkv_row_stride;
  int64_t beta_row_stride;
  float lower_bound;
  float scale;
};

// 1 / ||x|| per row of q and k (q times `scale`), sigmoid(beta_raw) per row. One warp per row, four
// channels per lane (as kda_recurrent.cu).
__device__ __forceinline__ void prepare_rows(const PrepArgs& a, int64_t t_begin, int head,
                                             float* q_scale, float* k_scale, float* beta) {
  const int warp = threadIdx.x / kLanes, lane = threadIdx.x % kLanes;
  const int64_t hd = static_cast<int64_t>(a.num_heads) * kHeadDim;
  for (int r = warp; r < kChunk; r += kWyThreads / kLanes) {
    const int64_t t = t_begin + r;
    const __half* row = a.qkv + t * a.qkv_row_stride + head * kHeadDim;
    float q[kKeysPerLane], k[kKeysPerLane];
    load_half4(row + lane * kKeysPerLane, q);
    load_half4(row + hd + lane * kKeysPerLane, k);
    float q_sq = 0.0f, k_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) {
      q_sq += q[j] * q[j];
      k_sq += k[j] * k[j];
    }
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    if (lane == 0) {
      beta[r] = sigmoid_f32(__half2float(a.beta_raw[t * a.beta_row_stride + head]));
      q_scale[r] = a.scale / sqrtf(q_sq + kL2Eps);
      k_scale[r] = 1.0f / sqrtf(k_sq + kL2Eps);
    }
  }
}

// Slice, first pass: the gate step of every row and the normalised q and k.
__device__ __forceinline__ void stage_raw(SliceBuffers& sm, const PrepArgs& a, const float* q_scale,
                                          const float* k_scale, float gate_scale, int64_t t_begin, int head,
                                          int slice) {
  const int64_t hd = static_cast<int64_t>(a.num_heads) * kHeadDim;
  for (int e = threadIdx.x; e < kChunk * kSliceQuads; e += kWyThreads) {
    const int r = e / kSliceQuads;
    const int c4 = (e % kSliceQuads) * 4;
    const int64_t t = t_begin + r;
    const int64_t col = head * kHeadDim + slice * kSliceChannels + c4;
    float raw[4], qv[4], kv[4];
    load_half4(a.g_raw + t * hd + col, raw);
    load_half4(a.qkv + t * a.qkv_row_stride + col, qv);
    load_half4(a.qkv + t * a.qkv_row_stride + hd + col, kv);
    const float4 bias = *reinterpret_cast<const float4*>(a.dt_bias + col);
    const float biases[4] = {bias.x, bias.y, bias.z, bias.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c4 + i;
      sm.g[c][slice_row(c, r)] = a.lower_bound * sigmoid_f32(gate_scale * (raw[i] + biases[i]));
      sm.q[c][slice_row(c, r)] = qv[i] * q_scale[r];
      sm.k[c][slice_row(c, r)] = kv[i] * k_scale[r];
    }
  }
}

// Slice, between the passes: the running sum of the gate steps down the 64 rows of every channel in FP64,
// one warp per channel (a row pair per lane, shuffle scan), in log2 units. `g` gets G_row - gn of the
// row's tile and `gn` the G of the last row of every tile.
__device__ __forceinline__ void scan_gate(SliceBuffers& sm) {
  const int warp = threadIdx.x / kLanes, lane = threadIdx.x % kLanes;
  for (int c = warp; c < kSliceChannels; c += kWyThreads / kLanes) {
    double lo = sm.g[c][slice_row(c, lane)], hi = sm.g[c][slice_row(c, lane + kLanes)];
#pragma unroll
    for (int offset = 1; offset < kLanes; offset <<= 1) {
      const double from_lo = __shfl_up_sync(0xffffffffu, lo, offset);
      const double from_hi = __shfl_up_sync(0xffffffffu, hi, offset);
      if (lane >= offset) {
        lo += from_lo;
        hi += from_hi;
      }
    }
    hi += __shfl_sync(0xffffffffu, lo, kLanes - 1);
    lo *= kRcpLn2;
    hi *= kRcpLn2;
    const double end_lo = __shfl_sync(0xffffffffu, lo, lane | (kTile - 1));
    const double end_hi = __shfl_sync(0xffffffffu, hi, lane | (kTile - 1));
    sm.g[c][slice_row(c, lane)] = static_cast<float>(lo - end_lo);
    sm.g[c][slice_row(c, lane + kLanes)] = static_cast<float>(hi - end_hi);
    if ((lane & (kTile - 1)) == kTile - 1) {
      sm.gn[c][lane / kTile] = lo;
      sm.gn[c][(lane + kLanes) / kTile] = hi;
    }
  }
}

// Slice, second pass (after the scan): the column factor kh, the three tiles of the recurrence as pairs
// and, for the last row of the chunk, the G of the slice that the recurrence reads.
__device__ __forceinline__ void stage_tiles(SliceBuffers& sm, const PrepArgs& a, int64_t chunk,
                                            int64_t head_tok, int head, int slice) {
  for (int e = threadIdx.x; e < kChunk * kSliceQuads; e += kWyThreads) {
    const int r = e / kSliceQuads;
    const int c4 = (e % kSliceQuads) * 4;
    float kt[4], qt[4], kg[4], g_last[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c4 + i;
      const float to_tile_end = sm.g[c][slice_row(c, r)];  // G_row - gn >= 0
      const float k = sm.k[c][slice_row(c, r)], q = sm.q[c][slice_row(c, r)];
      const double gn = sm.gn[c][r / kTile], last = sm.gn[c][kTilesPerChunk - 1];
      sm.kh[c][slice_row(c, r)] = k * exp2f(-to_tile_end);
      const float decay = exp2f(static_cast<float>(gn + static_cast<double>(to_tile_end)));
      kt[i] = k * decay;
      qt[i] = q * decay;
      kg[i] = k * exp2f(static_cast<float>(last - gn) - to_tile_end);
      g_last[i] = static_cast<float>(last);
    }
    const int64_t col = slice * kSliceChannels + c4;
    const int64_t out = (head_tok + r) * kHeadDim + col;
    store_pair4(a.k_tilde, out, kt);
    store_pair4(a.q_tilde, out, qt);
    store_pair4(a.k_gate, out, kg);
    if (r == kChunk - 1) {
      *reinterpret_cast<float4*>(a.g_cum + (chunk * a.num_heads + head) * kHeadDim + col) =
          make_float4(g_last[0], g_last[1], g_last[2], g_last[3]);
    }
  }
}

// A_bar = inv[r][c] * beta[c] for r >= c, 0 elsewhere, clamped to the FP16 range, as pairs in row-major
// [token][64] rows starting at token row `tok_base` (the layout of chunk_wy::store_a_bar). 256 threads.
__device__ __forceinline__ void store_a_bar(const float (*s_inv)[onecat::chunk_wy::kInvStride],
                                            const float* s_beta, const PairOut& a_bar, int64_t tok_base,
                                            int32_t tid) {
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    const int32_t idx = tid + i * kWyThreads;
    const int32_t r = idx >> 3;
    const int32_t c0 = (idx & 7) * 8;
#pragma unroll
    for (int32_t q4 = 0; q4 < 8; q4 += 4) {
      float v[4];
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const int32_t c = c0 + q4 + j;
        v[j] = clamp_fp16(r >= c ? s_inv[r][c] * s_beta[c] : 0.0f);
      }
      store_pair4(a_bar, (tok_base + r) * kChunk + c0 + q4, v);
    }
  }
}

// The 8 channels of a slice from c_begin on, for the rows kRowA and kRowB of a diagonal tile (row tile ==
// column tile). The decay is evaluated element by element: the exponent is masked by never forming the
// discarded half. The rows of one tile share their gn, so the tile-local `g` gives their distances.
template <int kRowA, int kRowB>
__device__ __forceinline__ void diagonal_channels(const SliceBuffers& sm, int row0, int c_begin,
                                                  float (&acc_a)[kTile][kTile], float (&acc_q)[kTile][kTile]) {
#pragma unroll 2
  for (int c = c_begin; c < c_begin + kSliceChannels / 2; ++c) {
    float gi[kTile], qi[kTile], ki[kTile];
    load_rows4(sm.g, c, row0, gi);
    load_rows4(sm.q, c, row0, qi);
    load_rows4(sm.k, c, row0, ki);
#pragma unroll
    for (int r : {kRowA, kRowB}) {
#pragma unroll
      for (int s = 0; s <= r; ++s) {
        const float kj_decayed = ki[s] * exp2f(gi[r] - gi[s]);
        acc_a[r][s] = fmaf(ki[r], kj_decayed, acc_a[r][s]);
        acc_q[r][s] = fmaf(qi[r], kj_decayed, acc_q[r][s]);
      }
    }
  }
}

__global__ __launch_bounds__(kWyThreads, 3) void kda_chunk_prep_kernel(const PrepArgs a) {
  __shared__ WyBuffers buf;
  __shared__ float s_beta[kChunk], s_q_scale[kChunk], s_k_scale[kChunk];
  const int head = blockIdx.y;
  const int window_chunk = blockIdx.x;
  // One thread lists the sequences of the window for the recurrence, also when the window has no chunk
  // (the grid is the window: gridDim.x chunks).
  if (window_chunk == 0 && head == 0 && threadIdx.x == 0) {
    list_window_sequences(a.query_start_loc, a.num_seqs, a.window_first_chunk, static_cast<int32_t>(gridDim.x),
                          a.window_rows, a.window_sequences);
  }
  int32_t seq = 0;
  int64_t t_begin = 0;
  if (!find_chunk(a.query_start_loc, a.num_seqs, a.window_first_chunk + window_chunk, seq, t_begin) ||
      a.state_slots[seq] < 0) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int64_t head_tok = workspace_row(head, a.window_capacity, window_chunk);
  const float gate_scale = expf(a.a_log[head]);
  prepare_rows(a, t_begin, head, s_q_scale, s_k_scale, s_beta);

  // The role of a thread is a function of its number alone, so no flag has to live across the slice loop.
  const bool diagonal = tid >= kDiagonalFirstThread;
  const bool inner_rows = tid >= kDiagonalFirstThread + kLanes;
  const bool active = diagonal || tid < kLowerTiles;
  int ti = 0, tj = 0;
  int c_begin = 0;
  if (diagonal) {
    ti = tj = lane & (kTilesPerChunk - 1);
    c_begin = (lane >> 4) * (kSliceChannels / 2);
  } else if (active) {
    lower_tile_of(tid, ti, tj);
  }
  const int row0 = ti * kTile;
  const int col0 = tj * kTile;

  float acc_a[kTile][kTile], acc_q[kTile][kTile];
#pragma unroll
  for (int r = 0; r < kTile; ++r) {
#pragma unroll
    for (int s = 0; s < kTile; ++s) {
      acc_a[r][s] = 0.0f;
      acc_q[r][s] = 0.0f;
    }
  }

  SliceBuffers& sm = buf.slice;
  for (int slice = 0; slice < kHeadDim / kSliceChannels; ++slice) {
    __syncthreads();  // the previous slice is consumed (and, in the first round, the row factors are set)
    stage_raw(sm, a, s_q_scale, s_k_scale, gate_scale, t_begin, head, slice);
    __syncthreads();
    scan_gate(sm);
    __syncthreads();
    stage_tiles(sm, a, window_chunk, head_tok, head, slice);
    __syncthreads();
    if (!active) {
      continue;
    }
    if (diagonal) {
      // The row set is warp-uniform; each set is its own code path so that the accumulators of the rows
      // the warp does not hold are never live.
      if (inner_rows) {
        diagonal_channels<1, 2>(sm, row0, c_begin, acc_a, acc_q);
      } else {
        diagonal_channels<0, 3>(sm, row0, c_begin, acc_a, acc_q);
      }
    } else {
#pragma unroll 2
      for (int c = 0; c < kSliceChannels; ++c) {
        // gi is G - gn of the row tile; the distance of the two tile ends is formed in FP64.
        const float tile_distance = static_cast<float>(sm.gn[c][tj] - sm.gn[c][ti]);
        float gi[kTile], qi[kTile], ki[kTile], qt[kTile], kt[kTile], kh[kTile];
        load_rows4(sm.g, c, row0, gi);
        load_rows4(sm.q, c, row0, qi);
        load_rows4(sm.k, c, row0, ki);
        load_rows4(sm.kh, c, col0, kh);
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
          const float to_ref = exp2f(gi[r] - tile_distance);
          qt[r] = qi[r] * to_ref;
          kt[r] = ki[r] * to_ref;
        }
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
#pragma unroll
          for (int s = 0; s < kTile; ++s) {
            acc_a[r][s] = fmaf(kt[r], kh[s], acc_a[r][s]);
            acc_q[r][s] = fmaf(qt[r], kh[s], acc_q[r][s]);
          }
        }
      }
    }
  }
  __syncthreads();  // the slices give way to the inversion tile

  if (diagonal) {  // the two channel halves of a tile sit 16 lanes apart
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
#pragma unroll
      for (int s = 0; s < kTile; ++s) {
        acc_a[r][s] += __shfl_xor_sync(0xffffffffu, acc_a[r][s], 16);
        acc_q[r][s] += __shfl_xor_sync(0xffffffffu, acc_q[r][s], 16);
      }
    }
  }
  float (*tile)[onecat::chunk_wy::kInvStride] = buf.inverse.tile;
  if (active && !(diagonal && lane >= kTilesPerChunk)) {
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
      if (diagonal && (inner_rows ? (r == 0 || r == 3) : (r == 1 || r == 2))) {  // the rows of the other warp
        continue;
      }
      const int i = row0 + r;
      float p_vals[kTile];
#pragma unroll
      for (int s = 0; s < kTile; ++s) {
        const int j = col0 + s;
        const float a_ij = i > j ? s_beta[i] * acc_a[r][s] : 0.0f;
        tile[i][j] = (i == j) ? 1.0f : -a_ij;
        p_vals[s] = clamp_fp16(i >= j ? acc_q[r][s] : 0.0f);
      }
      store_pair4(a.p_mat, (head_tok + i) * kChunk + col0, p_vals);
    }
  }
  // Tiles above the diagonal: zeros in P. The inversion tile needs no zeros there: the inversion reads only
  // the lower triangle and the diagonal 4 x 4 tiles written above (its scratch lives in the part above).
  for (int e = tid; e < kChunk * kTilesPerChunk; e += kWyThreads) {
    const int i = e / kTilesPerChunk;
    const int tile_col = e % kTilesPerChunk;
    if (tile_col > i / kTile) {
      const int64_t at = (head_tok + i) * kChunk + tile_col * kTile;
      *reinterpret_cast<uint2*>(a.p_mat.hi + at) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(a.p_mat.lo + at) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();
  float (*scratch)[onecat::chunk_wy::kInvStride] =
      reinterpret_cast<float (*)[onecat::chunk_wy::kInvStride]>(&tile[0][kChunk / 2]);
  onecat::chunk_wy::invert_unit_lower_64(tile, scratch, tid);
  store_a_bar(tile, s_beta, a.a_bar, head_tok, tid);
}


}  // namespace

extern "C" {

OnecatStatus onecat_kda_chunk_prefill_forward(const OnecatKdaChunkDesc* desc,
                                              OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_kda_chunk_prefill_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->head_dim != kHeadDim || desc->num_heads <= 0 ||
      desc->num_seqs < 0 || desc->num_tokens < 0 || desc->window_chunks <= 0 ||
      desc->qkv_row_stride < int64_t{3} * desc->num_heads * kHeadDim ||
      desc->beta_row_stride < desc->num_heads || desc->qkv_row_stride % 8 != 0) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: invalid dimensions (head_dim must be 128, qkv_row_stride a multiple of 8, "
        "window_chunks at least 1)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!(desc->lower_bound >= kMinLowerBound && desc->lower_bound <= 0.0f)) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: lower_bound must lie in [-5.4, 0], the range the chunk "
        "kernel is specified for (use the recurrent kernel for a lower floor)");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The caller's counts size the grids. They may lie above what query_start_loc holds, but not outside
  // what a call of these sequences and tokens can hold.
  const int32_t chunks = desc->num_chunks;
  if (desc->num_chunk_seqs < 0 || chunks < 0 || desc->num_chunk_seqs > desc->num_seqs ||
      chunks > chunk_capacity(desc->num_tokens) ||
      static_cast<int64_t>(desc->num_chunk_seqs) * kMinChunks > chunks ||
      (chunks > 0 && desc->num_chunk_seqs == 0)) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: num_chunk_seqs and num_chunks are not the counts of a call of "
        "num_seqs sequences and num_tokens tokens (onecat_kda_chunk_count)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (chunks == 0) {
    return ONECAT_OK;  // no sequence this kernel takes: nothing is launched
  }
  if (desc->qkv == nullptr || desc->g_raw == nullptr ||
      desc->beta_raw == nullptr || desc->a_log == nullptr ||
      desc->dt_bias == nullptr || desc->ssm_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr || desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!is_aligned(desc->qkv, 16) || !is_aligned(desc->workspace, 16)) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: qkv and workspace must be 16-byte aligned (V is read as 16-byte vectors)");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The prep kernel reads dt_bias as float4 and g_raw as 4 halves (uint2).
  if (!is_aligned(desc->dt_bias, 16) || !is_aligned(desc->g_raw, 8)) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: dt_bias must be 16-byte and g_raw 8-byte aligned (read as float4 and "
        "4-half vectors)");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The output is written as float2; the remaining buffers are read and written element by element.
  if (!is_aligned(desc->output, 8) || !is_aligned(desc->ssm_state, 4) || !is_aligned(desc->a_log, 4) ||
      !is_aligned(desc->state_slots, 4) || !is_aligned(desc->query_start_loc, 4) ||
      !is_aligned(desc->beta_raw, 2)) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: output must be 8-byte aligned, ssm_state, a_log, state_slots and "
        "query_start_loc 4-byte aligned, beta_raw 2-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t capacity64 = window_capacity(desc->num_tokens, desc->window_chunks);
  if (static_cast<int64_t>(desc->num_heads) * capacity64 * kChunk > std::numeric_limits<int32_t>::max()) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: num_heads * chunks of a window * 64 token rows exceed the 32-bit row "
        "index of the workspace (use a smaller window_chunks)");
    return ONECAT_ERR_INVALID_ARG;
  }
  const WorkspaceLayout layout = workspace_layout(capacity64, desc->num_heads);
  if (desc->workspace_bytes < layout.total) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: workspace_bytes below "
        "onecat_kda_chunk_workspace_bytes()");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_kda_chunk_prefill_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  char* ws = static_cast<char*>(desc->workspace);
  int device = 0;
  OnecatStatus launched = onecat::detail::check_cuda(cudaGetDevice(&device), "onecat_kda_chunk_prefill_forward");
  if (launched != ONECAT_OK) {
    return launched;
  }
  const int32_t capacity = static_cast<int32_t>(capacity64);
  // One prep and one recurrence launch per window of `capacity` chunks, in order on the stream: the
  // recurrence of a window reads the state its predecessor stored, and the next prep overwrites the
  // workspace only after it.
  for (int32_t first_chunk = 0; first_chunk < chunks; first_chunk += capacity) {
    const int32_t window_chunks = chunks - first_chunk < capacity ? chunks - first_chunk : capacity;
    const int32_t rows = window_rows(desc->num_chunk_seqs, window_chunks);
    const dim3 grid(static_cast<unsigned int>(window_chunks), static_cast<unsigned int>(desc->num_heads));
    const PrepArgs prep{static_cast<const __half*>(desc->qkv),
                        static_cast<const __half*>(desc->g_raw),
                        static_cast<const __half*>(desc->beta_raw),
                        static_cast<const float*>(desc->a_log),
                        static_cast<const float*>(desc->dt_bias),
                        desc->state_slots,
                        desc->query_start_loc,
                        reinterpret_cast<float*>(ws + layout.g_cum),
                        pair_out(ws, layout.a_bar),
                        pair_out(ws, layout.p_mat),
                        pair_out(ws, layout.k_tilde),
                        pair_out(ws, layout.q_tilde),
                        pair_out(ws, layout.k_gate),
                        reinterpret_cast<WindowSequence*>(ws + layout.sequences),
                        rows,
                        desc->num_seqs,
                        desc->num_heads,
                        first_chunk,
                        capacity,
                        desc->qkv_row_stride,
                        desc->beta_row_stride,
                        desc->lower_bound,
                        desc->scale};
    kda_chunk_prep_kernel<<<grid, kWyThreads, 0, cu_stream>>>(prep);
    launched = onecat::detail::check_cuda(cudaGetLastError(), "onecat_kda_chunk_prefill_forward");
    if (launched != ONECAT_OK) {
      return launched;
    }
    const RecurrentArgs recurrent{static_cast<const __half*>(desc->qkv),
                                  pair_tile(ws, layout.a_bar),
                                  pair_tile(ws, layout.p_mat),
                                  pair_tile(ws, layout.k_tilde),
                                  pair_tile(ws, layout.q_tilde),
                                  pair_tile(ws, layout.k_gate),
                                  reinterpret_cast<const float*>(ws + layout.g_cum),
                                  static_cast<float*>(desc->ssm_state),
                                  static_cast<float*>(desc->output),
                                  desc->state_slots,
                                  desc->query_start_loc,
                                  reinterpret_cast<const WindowSequence*>(ws + layout.sequences),
                                  capacity,
                                  desc->num_heads,
                                  desc->qkv_row_stride};
    launched = launch_recurrence(recurrent, recurrent_grid(desc->num_heads, rows), cu_stream, device);
    if (launched != ONECAT_OK) {
      return launched;
    }
  }
  return ONECAT_OK;
}

}  // extern "C"

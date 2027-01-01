// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: KDA chunk recurrence, the part that does not depend on the tensor-core shape.
//
// The recurrence over the 64-token chunks of one (head, V slice) does not depend on the MMA shape
// that evaluates its four products. This header holds that part: constants, the chunks and windows of
// a call, the operand pairs, the kernel arguments, the register prefetch, the staging helpers of the
// operand tiles and the chunk loop with its six barriers. A kernel supplies a policy `P` with exactly the
// parts that touch the shared-memory layout and the MMA fragments (kda_chunk_prefill.cu: the 8x8x4 MMA on
// Volta, kda_chunk_prefill_sm75.cu: mma.m16n8k8 on Turing):
//   P::Smem    shared-memory layout (s_decay, warp_max are written here; the rest belongs to the policy)
//   P::TilePrefetch  registers of one 64 x 128 tile pair, in the order the policy stages it
//   P::stage_chunk_head / stage_output / stage_gate  the operand tiles of the three staging points
//   P::stage_v  stores V of the CTA's 32 columns (token row tid >> 2, 8 halves at (tid & 3) * 8) into s_v
//   P::Lane    per-thread fragment coordinates
//   P::Scales  dynamic FP16 scales of the state, P::State the register state and its transfers,
//   P::u_step / vd_step / vd_store / o_step / update_state the four products, P::emit_output the output.
//              vd_step and o_step also get the registers of the operand a policy stages late (a policy
//              whose shared memory cannot hold all of them at once stages inside the step, between
//              barriers of its own; every such branch is CTA-uniform).
//
// Algebra of one chunk with the state H [K = 128][V slice] (K rows live in registers):
//   u  = V - K~ H_old                (K~ = k 2^G: the decay of every channel up to the token)
//   vd = A_bar u
//   O  = Q~ H_old + P vd             (Q~ = q 2^G, P = Aqk)
//   H  = diag_K(2^G_last) H_old + Kg^T vd      (Kg = k 2^(G_last - G))
// H_old goes to the tensor cores with a dynamic scale per 8 V columns (slice_q_scale).
//
// Operand pairs: the tensor cores multiply FP16 numbers, which alone would leave the result an FP16
// rounding (5e-4 relative) away from the FP32 recurrence of kda_recurrent.cu. Every operand x of the four
// products is therefore a pair hi = fp16(x), lo = fp16((x - hi) * 2^11), x = hi + lo / 2^11 to 22 bits (the
// low part is scaled so that it stays a normal FP16 number wherever the high part is one). A product of two
// pairs is hi*hi + (hi*lo + lo*hi) / 2^11, three tensor-core sums that start at zero and are joined in FP32
// outside the tensor cores; the lo*lo term is below the FP32 rounding of the sum.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.
#pragma once

#include "kernels/common/core_common.cuh"
#include "kernels/ssm/chunk_wy_common.cuh"
#include "onecat/ops_ssm.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace onecat::kda_chunk {

using onecat::chunk_wy::clamp_fp16;

constexpr int kHeadDim = 128;
constexpr int kChunk = ONECAT_KDA_CHUNK_TOKENS;
constexpr int kMinChunks = ONECAT_KDA_CHUNK_MIN_CHUNKS;

// The chunks of a call are the full chunks of its sequences, numbered sequence after sequence and in
// token order inside a sequence (find_chunk): a sequence of `tokens` tokens has tokens / 64 of them, or
// none when those are fewer than kMinChunks, and its remaining tokens are not this kernel's
// (OnecatKdaRecurrentDesc::chunk_tokens). A call is cut into
// windows of `window_chunks` chunks in that order (the caller's choice, OnecatKdaChunkDesc); the prep
// kernel and the recurrence run once per window, and the workspace holds the operands of one window only.
// A sequence that spans windows passes its state through its FP32 state slot, as between two calls, so the
// cut changes no bit of the output or of the state. A window boundary costs a launch pair and that round
// trip of the state.
__host__ __device__ constexpr int32_t sequence_chunks(int32_t tokens) {
  return tokens / kChunk >= kMinChunks ? tokens / kChunk : 0;
}

// Upper bound of the number of chunks of a call over `num_tokens` tokens in all its sequences: those of
// one sequence that holds them all (the chunks of several sequences never add up to more), so none when
// the call is too short for a sequence this kernel takes. The workspace is sized by it; the grids are
// sized by the caller's count (OnecatKdaChunkDesc::num_chunks), which it bounds.
__host__ __device__ constexpr int64_t chunk_capacity(int64_t num_tokens) {
  return num_tokens / kChunk >= kMinChunks ? num_tokens / kChunk : 0;
}

// Chunks the workspace holds per head: a window, or the whole call when that is shorter. A row of the
// workspace is found from the place of its chunk in the window alone.
__host__ __device__ constexpr int64_t window_capacity(int64_t num_tokens, int64_t window_chunks) {
  return chunk_capacity(num_tokens) < window_chunks ? chunk_capacity(num_tokens) : window_chunks;
}

// Chunk `chunk_id` of the call: its sequence and first token. False past the last chunk (the windows
// are launched for the caller's num_chunks, an upper bound). The walk over query_start_loc costs
// num_seqs reads, negligible next to the 64 x 128 work on a chunk.
__device__ __forceinline__ bool find_chunk(const int32_t* query_start_loc, int32_t num_seqs, int32_t chunk_id,
                                           int32_t& seq, int64_t& t_begin) {
  int32_t first_chunk = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    const int32_t begin = query_start_loc[s];
    const int32_t chunks = sequence_chunks(query_start_loc[s + 1] - begin);
    if (chunk_id < first_chunk + chunks) {
      seq = s;
      t_begin = begin + (chunk_id - first_chunk) * kChunk;
      return true;
    }
    first_chunk += chunks;
  }
  return false;
}

// The part of one sequence that lies in a window.
struct WindowSequence {
  int32_t seq;           // kNoSequence: the window holds fewer sequences than the recurrence has rows
  int32_t chunk_begin;   // its chunks [chunk_begin, chunk_end) lie in the window, counted in the sequence
  int32_t chunk_end;
  int32_t window_chunk;  // place of chunk_begin in the window
};
constexpr int32_t kNoSequence = -1;

// Rows of the recurrence grid over a window of `window_chunks` chunks, one per sequence. A window never
// holds more sequences than the call has with chunks (`num_chunk_seqs`, the caller's bound), and all
// its sequences but the first and the last lie in it whole, with at least kMinChunks chunks each.
__host__ __device__ constexpr int32_t window_rows(int32_t num_chunk_seqs, int32_t window_chunks) {
  const int32_t fit = window_chunks < 2 ? window_chunks : (window_chunks - 2) / kMinChunks + 2;
  return num_chunk_seqs < fit ? num_chunk_seqs : fit;
}

// Lists the sequences that have a chunk in the window of `window_chunks` chunks starting at chunk
// `window_first_chunk`, in order, into the `rows` entries of `list` (window_rows); the entries past the
// last one get kNoSequence. One thread of the prep kernel writes the list of its window and a block of the
// recurrence reads its row, so no block of the recurrence walks query_start_loc.
__device__ __forceinline__ void list_window_sequences(const int32_t* query_start_loc, int32_t num_seqs,
                                                      int32_t window_first_chunk, int32_t window_chunks,
                                                      int32_t rows, WindowSequence* list) {
  const int32_t window_end = window_first_chunk + window_chunks;
  int32_t first_chunk = 0;  // number of the first chunk of sequence s
  int32_t row = 0;
  for (int32_t s = 0; s < num_seqs && first_chunk < window_end; ++s) {
    const int32_t chunks = sequence_chunks(query_start_loc[s + 1] - query_start_loc[s]);
    const int32_t chunk_begin = max(window_first_chunk - first_chunk, 0);
    const int32_t chunk_end = min(window_end - first_chunk, chunks);
    if (chunk_begin < chunk_end) {  // not a sequence before the window, and not one without chunks
      list[row].seq = s;
      list[row].chunk_begin = chunk_begin;
      list[row].chunk_end = chunk_end;
      list[row].window_chunk = first_chunk + chunk_begin - window_first_chunk;
      ++row;
    }
    first_chunk += chunks;
  }
  for (; row < rows; ++row) {
    list[row].seq = kNoSequence;
  }
}

// ---- Operand pairs ----
constexpr float kLoScale = 2048.0f;
constexpr float kLoInv = 1.0f / kLoScale;

__device__ __forceinline__ void split_pair(float v, float& hi, float& lo) {
  hi = __half2float(__float2half_rn(v));
  lo = (v - hi) * kLoScale;
}

constexpr int kRecThreads = 256;
constexpr int kRecBv = 32;  // V columns of one CTA
constexpr int kRecCtasPerHead = kHeadDim / kRecBv;

// A tile of the workspace: the high halves of its pairs and, in a section of the same shape, the low ones.
struct PairTile {
  const __half* hi;
  const __half* lo;
};

// Everything the recurrence kernel reads: the operand tiles of the prep kernel in the workspace, V from
// the qkv rows, the state slots and the sequence table.
struct RecurrentArgs {
  const __half* qkv;
  PairTile a_bar;
  PairTile p_mat;
  PairTile k_tilde;
  PairTile q_tilde;
  PairTile k_gate;
  const float* g_cum;  // [chunk of the window][H][128]
  float* ssm_state;
  float* output;
  const int32_t* state_slots;
  const int32_t* query_start_loc;
  const WindowSequence* window_sequences;  // [window_rows]: the sequences of the window (list_window_sequences)
  int32_t window_capacity;  // chunks of the workspace per head, window_capacity()
  int32_t num_heads;
  int64_t qkv_row_stride;
};

// First token row of chunk `window_chunk` of `head` in the per-token sections of the workspace. The row is
// formed in 32 bits and widened once (the launcher rejects a call whose num_heads * window_capacity *
// kChunk rows do not fit): as a 64-bit product the compiler folds it into every address of the prep kernel
// and then writes the 8- and 16-byte vectors of its tiles as 4-byte halves.
__device__ __forceinline__ int64_t workspace_row(int32_t head, int32_t window_capacity, int32_t window_chunk) {
  return static_cast<int64_t>((head * window_capacity + window_chunk) * kChunk);
}

// Grid of the recurrence over a window of `rows` sequences (window_rows): x is (head, 32 V columns), y
// the sequences of the window in order (list_window_sequences).
inline dim3 recurrent_grid(int32_t num_heads, int32_t rows) {
  return dim3(static_cast<unsigned int>(num_heads * kRecCtasPerHead), static_cast<unsigned int>(rows));
}

// Register prefetch of one 64 x 128 tile pair (K~, Q~ or Kg): 4 x 16 bytes per thread and half. Explicit
// members and constant indices only: lmem == 0.
struct TilePrefetch {
  uint4 hi[4], lo[4];

  __device__ __forceinline__ void load(const PairTile& tile, int64_t head_base) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
    for (int32_t slot_i = 0; slot_i < 4; ++slot_i) {
      const int32_t idx = tid + slot_i * kRecThreads;
      const int64_t off = (head_base + (idx >> 4)) * kHeadDim + (idx & 15) * 8;
      hi[slot_i] = __ldg(reinterpret_cast<const uint4*>(tile.hi + off));
      lo[slot_i] = __ldg(reinterpret_cast<const uint4*>(tile.lo + off));
    }
  }
};

// Register prefetch of one 64 x 64 tile pair (A_bar or P): 2 x 16 bytes per thread and half.
struct SquarePrefetch {
  uint4 hi[2], lo[2];

  __device__ __forceinline__ void load(const PairTile& tile, int64_t head_base) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * kRecThreads;
      const int64_t off = (head_base + (idx >> 3)) * kChunk + (idx & 7) * 8;
      hi[i] = __ldg(reinterpret_cast<const uint4*>(tile.hi + off));
      lo[i] = __ldg(reinterpret_cast<const uint4*>(tile.lo + off));
    }
  }
};

// What the first barrier of a chunk stages: K~, A_bar, V of this CTA's 32 columns and the G of the last
// row of the chunk (one channel per thread < 128). `window_chunk` places the chunk inside the window (the
// workspace), `chunk_tok` is its first token in the call (the qkv rows).
template <class Tile>
struct ChunkHead {
  Tile kt;
  SquarePrefetch av;
  uint4 vv;
  float glast;

  __device__ __forceinline__ void load(const RecurrentArgs& a, int32_t head, int32_t col_start,
                                       int32_t window_chunk, int32_t chunk_tok) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t head_base = workspace_row(head, a.window_capacity, window_chunk);
    const int64_t hd = static_cast<int64_t>(a.num_heads) * kHeadDim;
    glast = tid < kHeadDim
                ? __ldg(a.g_cum + (static_cast<int64_t>(window_chunk) * a.num_heads + head) * kHeadDim + tid)
                : 0.0f;
    kt.load(a.k_tilde, head_base);
    av.load(a.a_bar, head_base);
    vv = __ldg(reinterpret_cast<const uint4*>(a.qkv + (chunk_tok + (tid >> 2)) * a.qkv_row_stride + 2 * hd +
                                              head * kHeadDim + col_start + (tid & 3) * 8));
  }
};

// One half of a 64 x 128 tile (136 halves per padded row) from the four vectors per thread.
__device__ __forceinline__ void stage_tile(__half (*dst)[136], const uint4 (&v)[4]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int32_t slot_i = 0; slot_i < 4; ++slot_i) {
    const int32_t idx = tid + slot_i * kRecThreads;
    *reinterpret_cast<uint4*>(&dst[idx >> 4][(idx & 15) * 8]) = v[slot_i];
  }
}

// One half of a 64 x 64 tile (A_bar, then P) from two vectors per thread.
template <int kStride>
__device__ __forceinline__ void stage_square(__half (*dst)[kStride], const uint4 (&v)[2]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  *reinterpret_cast<uint4*>(&dst[tid >> 3][(tid & 7) * 8]) = v[0];
  *reinterpret_cast<uint4*>(&dst[(tid + kRecThreads) >> 3][((tid + kRecThreads) & 7) * 8]) = v[1];
}

// The chunk loop of one CTA (one head, 32 V columns, one sequence). Schedule: 4 CTAs per head, 256
// threads, one CTA per SM. One tile pair `s_a` is shared in time by K~ (u product), Q~ (output product)
// and Kg (state update), `s_ap` by A_bar and P: six barriers per chunk.
template <class P>
__device__ __forceinline__ void run_recurrence(const RecurrentArgs& a, typename P::Smem& sm) {
  const int32_t head = blockIdx.x / kRecCtasPerHead;
  const int32_t col_start = (blockIdx.x % kRecCtasPerHead) * kRecBv;
  // The chunks of this block's sequence that lie in the window: iterations [i_begin, i_end) of its chunk
  // loop. The state of the sequence comes from its slot and goes back there, whether the window starts
  // the sequence or continues it.
  const WindowSequence w = a.window_sequences[blockIdx.y];
  if (w.seq == kNoSequence) {
    return;  // the window holds fewer sequences than the grid has rows, or lies past the last chunk
  }
  const int32_t slot = __ldg(a.state_slots + w.seq);
  if (slot < 0) {
    return;  // a skipped sequence leaves output and state untouched (as kda_recurrent.cu)
  }
  const int32_t bos = __ldg(a.query_start_loc + w.seq);
  const int32_t i_begin = w.chunk_begin, i_end = w.chunk_end;
  // Chunk i_s of the sequence is chunk i_s + to_window of the window.
  const int32_t to_window = w.window_chunk - w.chunk_begin;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const typename P::Lane lane_ids;
  float* st_head = a.ssm_state + (static_cast<int64_t>(slot) * a.num_heads + head) *
                                     (static_cast<int64_t>(kHeadDim) * kHeadDim);
  typename P::State state;
  state.load(st_head, col_start, lane_ids);
  state.publish_max(sm, lane_ids);

  ChunkHead<typename P::TilePrefetch> pre;
  pre.load(a, head, col_start, i_begin + to_window, bos + i_begin * kChunk);
  __syncthreads();  // warp_max of the first chunk is visible

  for (int32_t i_s = i_begin; i_s < i_end; ++i_s) {
    const int32_t left = bos + i_s * kChunk;
    const int64_t head_tok_base = workspace_row(head, a.window_capacity, i_s + to_window);

    typename P::Scales scales;
    scales.compute(sm.warp_max, lane_ids);

    // 1. Stage K~, A_bar, V, 2^G_last and the scaled H_old behind ONE barrier.
    if (tid < kHeadDim) {
      sm.s_decay[tid] = exp2f(pre.glast);
    }
    P::stage_chunk_head(sm, pre.kt, pre.av);
    P::stage_v(sm, tid, pre.vv);
    if (scales.has_h) {
      state.stage(sm, scales, lane_ids);
    }
    __syncthreads();  // barrier 1

    // 2. u = V - K~ H_old, while Q~ and P are fetched.
    typename P::TilePrefetch qt;
    SquarePrefetch pp;
    qt.load(a.q_tilde, head_tok_base);
    pp.load(a.p_mat, head_tok_base);
    if (scales.has_h) {
      P::u_step(sm, scales, lane_ids);
      __syncthreads();  // barrier 2 (CTA-uniform): every warp is done with K~ and u is complete
    }

    // 3. vd = A_bar u, then vd -> its tile, P and Q~ over A_bar and K~ (both dead).
    const typename P::VdAcc vd = P::vd_step(sm, lane_ids, pre.av);
    __syncthreads();  // A_bar and u are consumed before vd and P overwrite them
    P::vd_store(sm, vd, lane_ids);
    P::stage_output(sm, qt, pp);
    __syncthreads();  // barrier 3

    // 4. O -> FP32 output [token][head][128], while Kg is fetched.
    typename P::TilePrefetch kg;
    kg.load(a.k_gate, head_tok_base);
    const typename P::OAcc o = P::o_step(sm, scales, lane_ids, qt);
    P::emit_output(o, a.output, a.num_heads, head, col_start, left, lane_ids);
    __syncthreads();  // barrier 4: Q~ is consumed before Kg overwrites it

    // 5. Kg staged, then H = diag(2^G_last) H_old + Kg^T vd, while the head of chunk i + 1 is fetched.
    P::stage_gate(sm, kg);
    const bool has_next = i_s + 1 < i_end;
    if (has_next) {
      pre.load(a, head, col_start, i_s + 1 + to_window, left + kChunk);
    }
    __syncthreads();  // barrier 5
    state.decay_rows(sm, lane_ids);
    P::update_state(sm, state, lane_ids);
    if (has_next) {
      state.publish_max(sm, lane_ids);
      __syncthreads();  // barrier 6: the next chunk overwrites the tiles
    }
  }

  // The FP32 state goes back to HBM once per window; the next window of the sequence loads it from there.
  state.store(st_head, col_start, lane_ids);
}

}  // namespace onecat::kda_chunk

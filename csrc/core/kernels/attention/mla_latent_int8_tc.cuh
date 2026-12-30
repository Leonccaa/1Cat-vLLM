// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: tensor-core prefill of the latent MLA
// attention over the per-64-group INT8 latent cache. Shared by the Volta
// kernel (csrc/sm70 `mla_latent_int8_tc.cu`, 8x8x4 tensor cores) and the Turing
// kernel (csrc/sm75 `mla_latent_int8_sm75.cu`, mma.m16n8k8 + ldmatrix).
//
// A head group = one token x 16 heads, 8 warps. Warp w of a group owns latent
// columns [64w, 64w + 64), which is exactly INT8 scale group w, for both
// products:
//   S_w = Q[:, slice] K[:, slice]^T   (partial scores, summed over warps in smem)
//   O[:, slice] += P V[:, slice]      (K == V)
// so a warp only needs its own slice of each key. Turing feeds the dequantised
// codes straight into the MMA fragments; Volta dequantises into an FP16 smem
// tile, shared by the warps of the same slice when a CTA holds two groups. Per
// chunk of kTcKeys keys the CTA meets at two CTA barriers (partial scores
// written, probabilities written); Volta with two groups per CTA adds a named
// barrier of the two warps that share a key tile, before the scores. The top-k
// list is compacted per segment (skipped entries cost nothing), in list order.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include "onecat/ops_attention_mla.h"

#include "kernels/attention/mla_common.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::mla_detail {

// Everything one launch reads (the latent entry's descriptor, ratio included).
struct MlaLatentTcArgs {
  const __half* q;                // [tokens, heads, 512]
  const int8_t* cache_i8;         // [rows, 512]
  const float* scales;            // [rows, 8]
  const int32_t* block_table;     // [seqs, max_blocks_per_seq]
  const int32_t* token_to_seq;    // [tokens]
  const int32_t* positions;       // [tokens]
  const int32_t* topk_indices;    // [tokens, topk]
  __half* out;                    // [tokens, heads, 512]
  int32_t num_tokens;
  int32_t num_heads;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;
  int32_t topk;
  float softmax_scale;
};

inline constexpr int kTcDim = 512;
inline constexpr int kTcHeads = 16;       // heads per warp (one m16 tile)
inline constexpr int kTcWarps = 8;        // 64-column slices = warps per head group
inline constexpr int kTcThreads = kTcWarps * 32;    // threads per head group
inline constexpr int kTcSlice = kTcDim / kTcWarps;  // 64 = one scale group
inline constexpr int kTcSeg = 2 * kTcThreads;       // top-k entries per compaction
// Keys per chunk. 16 (against 32) halves the shared memory, so on Turing two CTAs share an SM
// (measured 1.2-1.3x faster; Volta runs one CTA per SM either way). The softmax lane layout
// (`lane & 15`, shuffle width 16), the P tile of `ldmatrix_x4` and the two key blocks of the
// Turing fragments are written for 16 keys.
inline constexpr int kTcKeys = 16;
static_assert(kTcKeys == 16, "the chunk kernels are laid out for 16 keys per chunk");

// Shared-memory layout of one CTA of `kGroups` head groups (16 heads, 8
// warps each), a probability row stride of `kPld` halves and `kTileBufs`
// FP16 key tiles per slice. Partial scores: row (warp * 16 + head), kTcKeys
// floats, unpadded so the softmax reads of two heads (one per half-warp) fill
// all 32 banks.
template <int kPld, int kGroups, int kTileBufs>
struct TcSmem {
  static constexpr size_t kTiles = 0;
  static constexpr size_t kScores =
      kTiles + size_t(kTileBufs) * kTcWarps * kTcKeys * kTcSlice * 2;
  static constexpr size_t kProbs = kScores + size_t(kGroups) * kTcWarps *
                                                 kTcHeads * kTcKeys * sizeof(float);
  static constexpr size_t kRows =
      kProbs + size_t(kGroups) * kTcHeads * kPld * 2;
  static constexpr size_t kBytes = kRows + size_t(kTcSeg) * sizeof(int32_t);
};

// Number of top-k entries a token may read and its sequence's block row.
struct TcToken {
  const int32_t* seq_bt;   // nullptr: the token reads nothing
  const int32_t* topk;     // the token's list
  int32_t comp_limit;      // positions < comp_limit are visible
  int32_t comp_bs;         // latent rows per block
};

static __device__ __forceinline__ TcToken tc_token(const MlaLatentTcArgs& a,
                                                   int32_t tok) {
  const int32_t seq = __ldg(a.token_to_seq + tok);
  const int32_t pos = __ldg(a.positions + tok);
  TcToken t;
  t.comp_limit = (seq >= 0 && pos >= 0) ? ((pos + 1) / a.ratio) : 0;
  t.seq_bt = (t.comp_limit > 0)
                 ? a.block_table + static_cast<int64_t>(seq) * a.max_blocks_per_seq
                 : nullptr;
  t.topk = a.topk_indices + static_cast<int64_t>(tok) * a.topk;
  t.comp_bs = max(1, a.block_size / a.ratio);
  return t;
}

// Cache row of top-k entry `e`, or -1 when the entry is skipped (out of the
// list, -1, a future position, an unmapped block), by `mla_comp_row` like the scalar kernel.
// The compacted list holds 32-bit rows: 2^31 rows of 512 codes are a terabyte of cache.
static __device__ __forceinline__ int32_t tc_resolve(const MlaLatentTcArgs& a,
                                                     const TcToken& t,
                                                     int32_t e) {
  if (t.seq_bt == nullptr || e >= a.topk) return -1;
  int64_t row = 0;
  if (!mla_comp_row(t.seq_bt, __ldg(t.topk + e), t.comp_limit, t.comp_bs,
                    a.max_blocks_per_seq, &row))
    return -1;
  return static_cast<int32_t>(row);
}

// Compacts entries [base, base + kTcSeg) into s_rows (list order kept, so the
// summation order is deterministic) and returns their count. `kThreads` CTA
// threads resolve kTcSeg / kThreads entries each. Starts and ends with a CTA
// barrier; `s_count` holds kTcSeg / 32 ints.
template <int kThreads>
static __device__ __forceinline__ int32_t tc_compact_segment(
    const MlaLatentTcArgs& a, const TcToken& t, int32_t base,
    int32_t* s_rows, int32_t* s_count) {
  constexpr int kWarps = kThreads / 32;
  constexpr int kPer = kTcSeg / kThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  int32_t r[kPer];
  unsigned bits[kPer];
#pragma unroll
  for (int e = 0; e < kPer; ++e) {
    r[e] = tc_resolve(a, t, base + e * kThreads + tid);
    bits[e] = __ballot_sync(0xFFFFFFFFu, r[e] >= 0);
  }
  __syncthreads();  // the previous segment's rows are no longer read
  if (lane == 0) {
#pragma unroll
    for (int e = 0; e < kPer; ++e) s_count[e * kWarps + warp] = __popc(bits[e]);
  }
  __syncthreads();
  const unsigned below = (1u << lane) - 1u;
  int32_t total = 0;
#pragma unroll
  for (int e = 0; e < kPer; ++e) {
    int32_t off = total;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      off += (w < warp) ? s_count[e * kWarps + w] : 0;
      total += s_count[e * kWarps + w];
    }
    if (r[e] >= 0) s_rows[off + __popc(bits[e] & below)] = r[e];
  }
  __syncthreads();
  return total;
}

// `kBlocks` blocks of 8 chunk keys of the warp's slice: lane l holds 16 codes
// of key key0 + (l >> 2) + 8i (columns 16 (l & 3) of the slice, one 16-byte
// load) and that key's scale.
template <int kBlocks>
struct TcSliceRegs {
  uint4 codes[kBlocks];
  float scale[kBlocks];
};

template <int kBlocks>
static __device__ __forceinline__ void tc_load_slice(
    const MlaLatentTcArgs& a, const int32_t* s_rows, int32_t first,
    int32_t count, int slice, int key0, int lane, TcSliceRegs<kBlocks>& r) {
#pragma unroll
  for (int i = 0; i < kBlocks; ++i) {
    const int32_t key = key0 + (lane >> 2) + 8 * i;
    if (key < count) {
      const int64_t row = s_rows[first + key];
      r.codes[i] = __ldg(reinterpret_cast<const uint4*>(
                             a.cache_i8 + row * kTcDim + slice * kTcSlice) +
                         (lane & 3));
      r.scale[i] = __ldg(a.scales + row * (kTcDim / 64) + slice);
    } else {
      // Zero rows: a skipped key gets probability 0, and 0 * 0 stays 0.
      r.codes[i] = make_uint4(0u, 0u, 0u, 0u);
      r.scale[i] = 0.0f;
    }
  }
}

static __device__ __forceinline__ float tc_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Online softmax of one chunk. Warp w owns heads 2w (lanes 0-15) and 2w + 1
// (lanes 16-31), lane = key; the running max `m` and sum `l` of the lane's head
// stay in registers. Sums the eight partial scores of each (head, key) (stored
// at column `col(row, key)`, the architecture's score swizzle), writes the FP16
// probabilities to s_p [heads][kPld] and each head's rescale factor to s_alpha.
template <int kPld, typename ScoreCol>
static __device__ __forceinline__ void tc_softmax_chunk(
    const float* s_scores, __half* s_p, float* s_alpha, int warp, int lane,
    int32_t count, float scale_log2, ScoreCol col, float& m, float& l) {
  const int h = 2 * warp + (lane >> 4);
  const int key = lane & 15;
  float raw = 0.0f;
#pragma unroll
  for (int p = 0; p < kTcWarps; ++p) {
    // Partial of slice p for head h: row of warp (group of h) * 8 + p.
    const int row = ((h / kTcHeads) * kTcWarps + p) * kTcHeads + h % kTcHeads;
    raw += s_scores[row * kTcKeys + col(row, key)];
  }
  const float s = (key < count) ? raw * scale_log2 : -INFINITY;
  float mx = s;
#pragma unroll
  for (int x = 8; x > 0; x >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, x));
  }
  const float m_new = fmaxf(m, mx);
  const float alpha = tc_exp2(m - m_new);
  const float p = tc_exp2(s - m_new);
  float sum = p;
#pragma unroll
  for (int x = 8; x > 0; x >>= 1) {
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, x);
  }
  l = l * alpha + sum;
  m = m_new;
  s_p[h * kPld + key] = __float2half_rn(p);
  if (key == 0) s_alpha[h] = alpha;
}

// Publishes each head's softmax sum to s_l (one lane per head).
static __device__ __forceinline__ void tc_publish_sum(float l, float* s_l,
                                                      int warp, int lane) {
  if ((lane & 15) == 0) s_l[2 * warp + (lane >> 4)] = l;
}

// The arguments of the tensor-core kernels from the latent entry's descriptor (ratio 1: every
// position is a top-k entry).
inline MlaLatentTcArgs make_latent_tc_args(const OnecatMlaLatentInt8Desc& desc) {
  return MlaLatentTcArgs{static_cast<const __half*>(desc.q_fp16),
                         static_cast<const int8_t*>(desc.comp_cache_i8),
                         desc.comp_scales_fp32,
                         desc.block_table,
                         desc.token_to_seq,
                         desc.positions,
                         desc.topk_indices,
                         static_cast<__half*>(desc.out_fp16),
                         desc.num_tokens,
                         desc.num_q_heads,
                         desc.max_blocks_per_seq,
                         desc.block_size,
                         1,
                         desc.topk,
                         desc.softmax_scale};
}

// Host launcher of the kernel of the library's architecture (validated arguments,
// num_tokens > 0) for the device `dev`, which is the current device. On Volta it picks one or
// two head groups per CTA from the grid size.
OnecatStatus mla_latent_int8_tc_launch(const MlaLatentTcArgs& args, int dev,
                                       cudaStream_t stream);

// Volta library only (the launcher above, tests, benchmark): the kernel with `head_groups` (1 or 2) head groups per CTA.
OnecatStatus mla_latent_int8_tc_launch_groups(const MlaLatentTcArgs& args,
                                              int head_groups, int dev,
                                              cudaStream_t stream);

}  // namespace onecat::mla_detail

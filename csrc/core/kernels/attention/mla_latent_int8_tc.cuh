// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: tensor-core kernels of the latent MLA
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
//
// Up to kTcSplitMaxTokens tokens the launch splits every token's key list: a CTA runs the chunks of
// one part for one head group (`tc_part_range`), leaves its softmax state and unnormalised output in
// the workspace and marks its arrival. The CTA of a token and head group that arrives last adds up
// the parts in part order and writes the output (`tc_join_parts`). One kernel launch does it all, and
// no CTA waits for another. The parts depend on the token and on the launch's part count, never on
// the number of tokens, and the sum not on which CTA forms it, so a row has the same bytes whatever
// else the call holds. A list too short for two parts is one part, whose CTA writes the output
// straight away.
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

// Split-K: the largest number of tokens of a launch that is split, the most parts a token is cut
// into, and the fewest chunks a part holds. A part has a fixed cost of its own (q, one softmax
// state, 2 KiB of partial results per head), so a short list gets fewer of them. More parts make
// one and two tokens faster and eight tokens slower (measured on 80 and 72 SMs with 32 to 96
// heads and lists of 100 to 2051 keys; tests/bench_mla_latent_tc.cu).
inline constexpr int kTcSplitMaxTokens = 8;
inline constexpr int kTcMaxParts = 8;
inline constexpr int kTcPartChunks = 8;
// Entries of the table of parts per list (`TcPartsOf`), in steps of kTcPartChunks chunks.
inline constexpr int kTcListSteps = 16;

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

// Table of the parts of a list by its chunks: four bits for every kTcPartChunks chunks up to
// kTcListSteps times as many, the last ones for every longer list too. One word, because an array
// indexed in the kernel would put its arguments on the stack.
struct TcPartsOf {
  unsigned long long packed;

  __host__ __device__ int32_t operator()(int32_t chunks) const {
    const int32_t steps = chunks / kTcPartChunks;
    const int32_t entry = (steps < 1 ? 1 : steps > kTcListSteps ? kTcListSteps : steps) - 1;
    return static_cast<int32_t>((packed >> (4 * entry)) & 15u);
  }
};
static_assert(4 * kTcListSteps <= 64 && kTcMaxParts <= 15);

// The workspace of a split launch and its table of parts. A slot is (token, head group, part).
struct MlaLatentTcPartials {
  float4* o;                      // [slots, 8, kTcThreads] unnormalised output, as the lanes hold it
  float2* ml;                     // [slots, kTcHeads] softmax maximum (log2 units) and sum
  unsigned long long* arrived;    // [tokens, head groups] finished parts (`tc_arrives_last`)
  int32_t parts;                  // slots per token and head group: the most parts of a list
  TcPartsOf parts_of;             // filled by the launch
};

inline constexpr int kTcLaneQuads = kTcHeads * kTcDim / (4 * kTcThreads);  // float4 per lane: 8

inline size_t tc_head_groups(int32_t heads) {
  return static_cast<size_t>((heads + kTcHeads - 1) / kTcHeads);
}

// Bytes of that workspace.
inline size_t tc_partials_bytes(int32_t tokens, int32_t heads, int32_t parts) {
  const size_t groups = static_cast<size_t>(tokens) * tc_head_groups(heads);
  return groups * parts * (kTcLaneQuads * kTcThreads * sizeof(float4) + kTcHeads * sizeof(float2)) +
         groups * sizeof(unsigned long long);
}

inline MlaLatentTcPartials tc_partials(void* workspace, int32_t tokens, int32_t heads,
                                       int32_t parts) {
  const size_t slots = static_cast<size_t>(tokens) * tc_head_groups(heads) * parts;
  float4* o = static_cast<float4*>(workspace);
  float2* ml = reinterpret_cast<float2*>(o + slots * kTcLaneQuads * kTcThreads);
  return MlaLatentTcPartials{
      o, ml, reinterpret_cast<unsigned long long*>(ml + slots * kTcHeads), parts, {}};
}

// Time of a launch of `ctas` CTAs with keys on `sm_count` SMs, in quarters of the time of a launch
// with one CTA per SM. Defined by the library's architecture.
int32_t mla_latent_int8_tc_waves(int32_t ctas, int32_t sm_count);

// The table for launches of `max_parts` parts at most on a device of `sm_count` SMs. A list is cut
// only as far as a launch of kTcSplitMaxTokens tokens, the largest grid, gains by it; a CTA costs as
// much as kCtaChunks chunks besides its own keys (measured on both architectures). The number of
// tokens of the launch itself must not enter.
inline TcPartsOf tc_parts_of(int32_t max_parts, int32_t heads, int32_t sm_count) {
  constexpr int32_t kCtaChunks = 8;
  const int32_t ctas = kTcSplitMaxTokens * static_cast<int32_t>(tc_head_groups(heads));
  const auto cost = [&](int32_t chunks, int32_t parts) {  // times parts
    return mla_latent_int8_tc_waves(ctas * parts, sm_count) * (chunks + parts * kCtaChunks);
  };
  TcPartsOf table{};
  for (int32_t i = 1; i <= kTcListSteps; ++i) {
    const int32_t chunks = i * kTcPartChunks;
    int32_t parts = min(max_parts, i);
    while (parts > 1 && cost(chunks, parts) >= parts * cost(chunks, 1)) --parts;
    table.packed |= static_cast<unsigned long long>(parts) << (4 * (i - 1));
  }
  return table;
}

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

// Cache row of top-k entry `e`, or -1 when the entry is skipped (at or past `end`, which is at most
// the list's length, -1, a future position, an unmapped block), by `mla_comp_row` like the scalar
// kernel.
// The compacted list holds 32-bit rows: 2^31 rows of 512 codes are a terabyte of cache.
static __device__ __forceinline__ int32_t tc_resolve(const MlaLatentTcArgs& a,
                                                     const TcToken& t,
                                                     int32_t e, int32_t end) {
  if (t.seq_bt == nullptr || e >= end) return -1;
  int64_t row = 0;
  if (!mla_comp_row(t.seq_bt, __ldg(t.topk + e), t.comp_limit, t.comp_bs,
                    a.max_blocks_per_seq, &row))
    return -1;
  return static_cast<int32_t>(row);
}

// Chunks of the list of a token with `comp_limit` visible latent rows.
static __device__ __forceinline__ int32_t tc_list_chunks(const MlaLatentTcArgs& a,
                                                         int32_t comp_limit) {
  return (min(a.topk, comp_limit) + kTcKeys - 1) / kTcKeys;
}

// Whether any token of the launch cuts its list into more than `part` parts. Every thread of the
// CTA calls it, with at least as many threads as the launch has tokens; it ends with a CTA barrier.
// A token without a sequence counts by its position alone, which can only say yes too often.
static __device__ __forceinline__ bool tc_launch_has_part(const MlaLatentTcArgs& a,
                                                          const MlaLatentTcPartials& p,
                                                          int32_t part) {
  const int32_t pos =
      __ldg(a.positions + static_cast<int32_t>(threadIdx.x) % a.num_tokens);
  const int32_t comp_limit = pos >= 0 ? (pos + 1) / a.ratio : 0;
  return __syncthreads_or(part < p.parts_of(tc_list_chunks(a, comp_limit)));
}

// Entries [begin, end) of the list that part `part` of the launch reads; false for a part without
// keys. `used` is the number of parts of this token, from the launch's table by the chunks of its
// visible positions (at most the list's length); they are cut as equal as they come. The last part
// reads on to the end of the list if an entry there is visible, so a list with entries further back
// loses none; one look replaces the compaction of a tail without any. Every thread of the CTA calls
// it (`kThreads` of them), which ends with a CTA barrier for the last part.
template <int kThreads>
static __device__ __forceinline__ bool tc_part_range(const MlaLatentTcArgs& a, const TcToken& t,
                                                     const MlaLatentTcPartials& p, int32_t part,
                                                     int32_t& used,
                                                     int32_t& begin, int32_t& end) {
  const int32_t chunks = tc_list_chunks(a, t.comp_limit);
  used = p.parts_of(chunks);
  if (part >= used) return false;
  begin = chunks * part / used * kTcKeys;
  if (part + 1 < used) {
    end = chunks * (part + 1) / used * kTcKeys;
    return true;
  }
  end = min(a.topk, chunks * kTcKeys);
  bool visible = false;
  for (int32_t e = end + static_cast<int32_t>(threadIdx.x); e < a.topk; e += kThreads) {
    const int32_t pos = __ldg(t.topk + e);
    visible = visible || (pos >= 0 && pos < t.comp_limit);
  }
  if (__syncthreads_or(visible)) end = a.topk;
  return true;
}

// Compacts entries [base, base + kTcSeg), up to `end`, into s_rows (list order kept, so the
// summation order is deterministic) and returns their count. `kThreads` CTA
// threads resolve kTcSeg / kThreads entries each. Starts and ends with a CTA
// barrier; `s_count` holds kTcSeg / 32 ints.
template <int kThreads>
static __device__ __forceinline__ int32_t tc_compact_segment(
    const MlaLatentTcArgs& a, const TcToken& t, int32_t base, int32_t end,
    int32_t* s_rows, int32_t* s_count) {
  constexpr int kWarps = kThreads / 32;
  constexpr int kPer = kTcSeg / kThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  int32_t r[kPer];
  unsigned bits[kPer];
#pragma unroll
  for (int e = 0; e < kPer; ++e) {
    r[e] = tc_resolve(a, t, base + e * kThreads + tid, end);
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

// Release and acquire at device scope. `__threadfence()` is the sequentially consistent fence, which
// costs more and is not needed for a pair of CTAs.
static __device__ __forceinline__ void tc_device_fence() {
  asm volatile("fence.acq_rel.gpu;" : : : "memory");
}

// Counts a finished part of the `used` parts of a token and head group; true for the last one, which
// takes the count back. The word needs no initial value, which other operations on the workspace
// would destroy between two launches: a count is valid with the tag in the upper 56 bits, anything
// else counts as none, which is also what every finished launch leaves behind. One thread per CTA
// calls it, between two CTA barriers: its fences then order the stores of its whole CTA before the
// arrival, and the arrivals of the others before the loads of the whole last CTA.
static __device__ __forceinline__ bool tc_arrives_last(unsigned long long* arrived, int32_t used) {
  static_assert(kTcMaxParts <= 0xFF);
  constexpr unsigned long long kTag = 0x9E3779B97F4A7C00ull, kCount = 0xFFull;
  tc_device_fence();
  unsigned long long seen = *arrived;
  for (;;) {
    const unsigned long long next = ((seen & ~kCount) == kTag ? seen : kTag) + 1;
    const bool last = (next & kCount) == static_cast<unsigned long long>(used);
    const unsigned long long found = atomicCAS(arrived, seen, last ? 0ull : next);
    if (found == seen) {
      tc_device_fence();
      return last;
    }
    seen = found;
  }
}

// Joins the calling CTA's part with the others of its token and head group (`cta` = their index);
// true for the one CTA that ends with the whole list in m, l (the first lane of a head) and o.
// `out(i)` is element i (0 .. 4 * kTcLaneQuads - 1) of the lane's output and `row(i)` its head
// within the group. Every thread of the CTA calls it; `s_factor` holds kTcMaxParts * kTcHeads
// floats.
template <typename Out, typename Row>
static __device__ __forceinline__ bool tc_join_parts(const MlaLatentTcPartials& p, int32_t cta,
                                                     int32_t part, int32_t used, int warp,
                                                     int lane, float& m, float& l,
                                                     float* s_factor, Out out, Row row) {
  if (used == 1) return true;
  __shared__ bool s_last;
  const int tid = static_cast<int>(threadIdx.x);
  const int h = 2 * warp + (lane >> 4);
  const bool head_lane = (lane & 15) == 0;
  const int64_t slot0 = static_cast<int64_t>(cta) * p.parts;
  float4* const o0 = p.o + slot0 * (kTcLaneQuads * kTcThreads) + tid;  // the lane's share of part 0
  float2* const ml0 = p.ml + slot0 * kTcHeads + h;
  const auto own_quad = [&](int i) {
    return make_float4(out(4 * i), out(4 * i + 1), out(4 * i + 2), out(4 * i + 3));
  };
#pragma unroll
  for (int i = 0; i < kTcLaneQuads; ++i) {
    o0[(part * kTcLaneQuads + i) * kTcThreads] = own_quad(i);
  }
  if (head_lane) ml0[part * kTcHeads] = make_float2(m, l);
  __syncthreads();
  if (tid == 0) s_last = tc_arrives_last(p.arrived + cta, used);
  __syncthreads();
  if (!s_last) return false;

  // The factor of a part: its softmax maximum against that of the list. A part without a visible key
  // has sum 0 and maximum -infinity.
  if (head_lane) {
    float2 ml[kTcMaxParts];
    m = -INFINITY;
#pragma unroll
    for (int k = 0; k < kTcMaxParts; ++k) {
      ml[k] = k < used ? ml0[k * kTcHeads] : make_float2(-INFINITY, 0.0f);
      m = fmaxf(m, ml[k].x);
    }
    l = 0.0f;
#pragma unroll
    for (int k = 0; k < kTcMaxParts; ++k) {
      const float f = ml[k].y > 0.0f ? tc_exp2(ml[k].x - m) : 0.0f;
      l = fmaf(f, ml[k].y, l);
      s_factor[k * kTcHeads + h] = f;
    }
  }
  __syncthreads();
  float sum[4 * kTcLaneQuads];
#pragma unroll
  for (int i = 0; i < 4 * kTcLaneQuads; ++i) sum[i] = 0.0f;
#pragma unroll
  for (int k = 0; k < kTcMaxParts; ++k) {
    if (k >= used) break;
    float4 v[kTcLaneQuads];
#pragma unroll
    for (int i = 0; i < kTcLaneQuads; ++i) {
      v[i] = k == part ? own_quad(i) : o0[(k * kTcLaneQuads + i) * kTcThreads];
    }
    const float* const f = s_factor + k * kTcHeads;
#pragma unroll
    for (int i = 0; i < kTcLaneQuads; ++i) {
      sum[4 * i] = fmaf(f[row(4 * i)], v[i].x, sum[4 * i]);
      sum[4 * i + 1] = fmaf(f[row(4 * i + 1)], v[i].y, sum[4 * i + 1]);
      sum[4 * i + 2] = fmaf(f[row(4 * i + 2)], v[i].z, sum[4 * i + 2]);
      sum[4 * i + 3] = fmaf(f[row(4 * i + 3)], v[i].w, sum[4 * i + 3]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4 * kTcLaneQuads; ++i) out(i) = sum[i];
  return true;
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

// The most parts the library's split launch cuts a token's list into, for calls of `heads` heads on
// a device of `sm_count` SMs.
int32_t mla_latent_int8_tc_max_parts(int32_t heads, int32_t sm_count);

// The split-K launch of the library's architecture, with `partials` as its workspace. On Volta it
// runs one head group per CTA.
OnecatStatus mla_latent_int8_tc_split_launch(const MlaLatentTcArgs& args,
                                             const MlaLatentTcPartials& partials, int dev,
                                             cudaStream_t stream);

// Volta library only (the launcher above, tests, benchmark): the kernel with `head_groups` (1 or 2) head groups per CTA.
OnecatStatus mla_latent_int8_tc_launch_groups(const MlaLatentTcArgs& args,
                                              int head_groups, int dev,
                                              cudaStream_t stream);

}  // namespace onecat::mla_detail

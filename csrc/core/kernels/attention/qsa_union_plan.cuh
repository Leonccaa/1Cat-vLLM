// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — QSA sparse prefill: the page union of one group of query tokens,
// in a fixed order. Shared by the SM70, SM75, SM80 and SM86 backends.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "onecat/ops_attention.h"

// One entry per (logical page, physical block) that a token of the group
// selects, with the mask of the selecting tokens. Entries are listed sequence
// by sequence, in the order in which the sequences first appear in the group,
// and by ascending logical page within a sequence. A block that several
// sequences hold at the same page is listed once, with the first of them. The
// attention kernel sums pages in entry order, so equal inputs give equal bytes.
//
// A group has at most one entry per selected page, so a row of
// kGroupTok * topk_num_pages entries always holds the union.
namespace onecat::qsa_plan {

// The union is a bitmap over the keys (sequence, page). If the keys of a full
// group need more words than a union has entries, only the words in use are
// kept, and a second bitmap finds them.
struct UnionPlanShape {
  int32_t words;  // bitmap words held in shared memory, a multiple of 4
  int32_t index;  // words of the bitmap over bitmap words, 0: all are held

  __host__ __device__ UnionPlanShape(int32_t max_blocks_per_seq,
                                     int32_t group_tok,
                                     int32_t max_union_pages) {
    const int32_t all = static_cast<int32_t>(
        (static_cast<int64_t>(max_blocks_per_seq) * group_tok + 31) >> 5);
    const bool held = all <= max_union_pages;
    words = ((held ? all : max_union_pages) + 3) & ~3;
    index = held ? 0 : (((all + 31) >> 5) + 3) & ~3;
  }
};

// Dynamic shared memory of union_plan_kernel<group_tok>.
inline size_t union_plan_smem_bytes(int32_t max_blocks_per_seq,
                                    int32_t group_tok,
                                    int32_t max_union_pages) {
  const UnionPlanShape shape(max_blocks_per_seq, group_tok, max_union_pages);
  const size_t words = static_cast<size_t>(shape.words) + shape.index;
  const size_t entries = static_cast<size_t>(max_union_pages);
  return (words + entries) * (sizeof(uint32_t) + sizeof(uint16_t)) +
         sizeof(uint16_t);
}

// The bitmaps below are aligned to 16 bytes and hold a multiple of 4 words.
// All 256 threads of the block call these functions together.
__device__ __forceinline__ void clear_bits(uint32_t* bits, int32_t words) {
  auto* quads = reinterpret_cast<uint4*>(bits);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < (words + 3) >> 2;
       i += 256) {
    quads[i] = make_uint4(0u, 0u, 0u, 0u);
  }
}

// before[w] = set bits in bits[0, w), for all w < words; returns their number.
__device__ __forceinline__ uint32_t bits_before(
    const uint32_t* __restrict__ bits, uint16_t* __restrict__ before,
    int32_t words, uint32_t* __restrict__ s_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const auto* quads = reinterpret_cast<const uint4*>(bits);
  const int32_t num_quads = (words + 3) >> 2;
  const int32_t span = (num_quads + 255) >> 8;
  const int32_t begin = min(tid * span, num_quads);
  const int32_t end = min(begin + span, num_quads);
  uint32_t own = 0u;
#pragma unroll 1
  for (int32_t i = begin; i < end; ++i) {
    const uint4 v = quads[i];
    own += __popc(v.x) + __popc(v.y) + __popc(v.z) + __popc(v.w);
  }
  uint32_t sum = own;
#pragma unroll
  for (int32_t d = 1; d < 32; d <<= 1) {
    const uint32_t left = __shfl_up_sync(0xFFFFFFFFu, sum, d);
    if (lane >= d) sum += left;
  }
  if (lane == 31) s_warp[warp] = sum;
  __syncthreads();
  uint32_t at = sum - own;
  uint32_t total = 0u;
#pragma unroll
  for (int32_t v = 0; v < 8; ++v) {
    const uint32_t n = s_warp[v];
    if (v < warp) at += n;
    total += n;
  }
#pragma unroll 1
  for (int32_t i = begin; i < end; ++i) {
    const uint4 v = quads[i];
    ushort4 b;
    b.x = static_cast<uint16_t>(at);
    b.y = static_cast<uint16_t>(at += __popc(v.x));
    b.z = static_cast<uint16_t>(at += __popc(v.y));
    b.w = static_cast<uint16_t>(at += __popc(v.z));
    at += __popc(v.w);
    reinterpret_cast<ushort4*>(before)[i] = b;
  }
  __syncthreads();
  return total;
}

// Calls fn(number, word, bit) for every set bit; `number` counts them in order.
// Few words are split among the threads.
template <typename Fn>
__device__ __forceinline__ void each_bit(const uint32_t* __restrict__ bits,
                                         const uint16_t* __restrict__ before,
                                         int32_t words, Fn fn) {
  int32_t split = 3;
  while (split > 0 && (words << split) > 256) --split;
  const uint32_t width = 32u >> split;
#pragma unroll 1
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < words << split;
       i += 256) {
    const int32_t w = i >> split;
    const uint32_t shift = static_cast<uint32_t>(i - (w << split)) * width;
    const uint32_t word = bits[w];
    uint32_t part = (word >> shift) & (0xFFFFFFFFu >> (32u - width));
    int32_t number = before[w] + __popc(word & ((1u << shift) - 1u));
#pragma unroll 1
    for (; part != 0u; part &= part - 1u) {
      fn(number++, w, static_cast<int32_t>(shift) + __ffs(part) - 1);
    }
  }
}

template <int kGroupTok>
__global__ __launch_bounds__(256, 2) void union_plan_kernel(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    int32_t* __restrict__ group_phys, int32_t* __restrict__ group_lp,
    uint16_t* __restrict__ group_qmask, int32_t* __restrict__ group_num_pages,
    int32_t num_seqs, int32_t num_tokens, int32_t topk_num_pages,
    int32_t max_blocks_per_seq, int32_t max_union_pages) {
  static_assert(kGroupTok <= 16, "query masks are 16 bits wide");
  extern __shared__ __align__(16) uint32_t s_dyn[];
  __shared__ int32_t s_seq[kGroupTok];    // sequence of a token, -1: none
  __shared__ int32_t s_valid[kGroupTok];  // positions a token may attend to
  __shared__ int32_t s_rank[kGroupTok];   // index of its sequence in s_uniq
  __shared__ int32_t s_uniq[kGroupTok];   // sequences in order of appearance
  __shared__ int32_t s_num_uniq;
  __shared__ int32_t s_num_pages;
  __shared__ uint32_t s_warp[8];

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tok_base = group_idx * kGroupTok;
  const int32_t q_cnt = min(kGroupTok, num_tokens - tok_base);
  if (q_cnt <= 0) {
    if (tid == 0) group_num_pages[group_idx] = 0;
    return;
  }

  const UnionPlanShape shape(max_blocks_per_seq, kGroupTok, max_union_pages);
  uint32_t* s_bits = s_dyn;                  // keys in use
  uint32_t* s_index = s_bits + shape.words;  // bitmap words in use
  uint16_t* s_before =                       // entries before each word
      reinterpret_cast<uint16_t*>(s_index + shape.index);
  uint16_t* s_index_before = s_before + shape.words;
  uint32_t* s_key =                          // key of each selected page
      reinterpret_cast<uint32_t*>(s_index_before + shape.index);
  uint32_t* s_masks = s_key + max_union_pages;  // query masks by entry, 2 each
  constexpr uint32_t kNone = 0xFFFFFFFFu;

  if (tid < kGroupTok) {
    int32_t seq = -1;
    int32_t valid = 0;
    if (tid < q_cnt) {
      const int32_t tok = tok_base + tid;
      seq = __ldg(token_to_seq + tok);
      if (seq >= 0 && seq < num_seqs) {
        const int32_t seq_len = __ldg(seq_lens + seq);
        const int32_t q_pos = (query_positions != nullptr)
                                  ? __ldg(query_positions + tok)
                                  : (seq_len - 1);
        valid = min(q_pos + 1, seq_len);
      }
    }
    s_seq[tid] = (valid > 0) ? seq : -1;
    s_valid[tid] = valid;
  }
  __syncthreads();
  if (tid == 0) {
    int32_t num_uniq = 0;
    int32_t pages = 0;
    for (int32_t t = 0; t < kGroupTok; ++t) {
      const int32_t seq = s_seq[t];
      if (seq < 0) continue;
      int32_t rank = 0;
      while (rank < num_uniq && s_uniq[rank] != seq) ++rank;
      if (rank == num_uniq) s_uniq[num_uniq++] = seq;
      s_rank[t] = rank;
      pages = max(pages, (s_valid[t] + 15) >> 4);
    }
    s_num_uniq = num_uniq;
    s_num_pages = min(pages, max_blocks_per_seq);
  }
  for (int32_t i = tid; i < (max_union_pages + 1) >> 1; i += 256) {
    s_masks[i] = 0u;
  }
  __syncthreads();

  const int32_t num_pages = s_num_pages;
  const int32_t key_words = (num_pages * s_num_uniq + 31) >> 5;
  const bool indexed = key_words > shape.words;
  const int32_t index_words = indexed ? (key_words + 31) >> 5 : 0;
  int32_t words = key_words;
  clear_bits(s_bits, min(key_words, shape.words));
  clear_bits(s_index, index_words);
  __syncthreads();

  const int32_t total_pairs = q_cnt * topk_num_pages;
  for (int32_t idx = tid; idx < total_pairs; idx += 256) {
    s_key[idx] = kNone;
    const int32_t ql = idx / topk_num_pages;
    const int32_t seq = s_seq[ql];
    if (seq < 0) continue;
    const int32_t lp = __ldg(
        topk_pages + static_cast<int64_t>(tok_base) * topk_num_pages + idx);
    if (lp < 0 || lp >= max_blocks_per_seq || (lp << 4) >= s_valid[ql]) {
      continue;
    }
    const int32_t phys = __ldg(
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lp);
    if (phys < 0) continue;
    // Sequences holding the same block at this page share its entry.
    const int32_t rank = s_rank[ql];
    int32_t owner = 0;
    while (owner < rank &&
           __ldg(block_table +
                 static_cast<int64_t>(s_uniq[owner]) * max_blocks_per_seq +
                 lp) != phys) {
      ++owner;
    }
    const uint32_t key = static_cast<uint32_t>(owner * num_pages + lp);
    s_key[idx] = key;
    if (indexed) {
      atomicOr(&s_index[key >> 10], 1u << ((key >> 5) & 31u));
    } else {
      atomicOr(&s_bits[key >> 5], 1u << (key & 31u));
    }
  }
  __syncthreads();

  if (indexed) {
    // Number the words in use and move the keys into them.
    words = static_cast<int32_t>(
        bits_before(s_index, s_index_before, index_words, s_warp));
    for (int32_t idx = tid; idx < total_pairs; idx += 256) {
      const uint32_t key = s_key[idx];
      if (key == kNone) continue;
      const uint32_t w = key >> 5;
      const uint32_t below = s_index[w >> 5] & ((1u << (w & 31u)) - 1u);
      const uint32_t at = s_index_before[w >> 5] + __popc(below);
      s_key[idx] = (at << 5) | (key & 31u);
      atomicOr(&s_bits[at], 1u << (key & 31u));
    }
    __syncthreads();
  }

  const uint32_t total = bits_before(s_bits, s_before, words, s_warp);
  for (int32_t idx = tid; idx < total_pairs; idx += 256) {
    const uint32_t key = s_key[idx];
    if (key == kNone) continue;
    const uint32_t below = s_bits[key >> 5] & ((1u << (key & 31u)) - 1u);
    const uint32_t at = s_before[key >> 5] + __popc(below);
    atomicOr(&s_masks[at >> 1],
             (1u << (idx / topk_num_pages)) << ((at & 1u) << 4));
  }

  const int64_t row = static_cast<int64_t>(group_idx) * max_union_pages;
  auto list_page = [&](int32_t entry, int32_t key) {
    const int32_t owner = key / num_pages;
    const int32_t lp = key - owner * num_pages;
    group_phys[row + entry] = __ldg(
        block_table + static_cast<int64_t>(s_uniq[owner]) * max_blocks_per_seq +
        lp);
    group_lp[row + entry] = lp;
  };
  if (indexed) {
    each_bit(s_index, s_index_before, index_words,
             [&](int32_t w, int32_t index_word, int32_t index_bit) {
               const int32_t number = (index_word << 5) + index_bit;
               int32_t entry = s_before[w];
               for (uint32_t b = s_bits[w]; b != 0u; b &= b - 1u) {
                 list_page(entry++, (number << 5) + __ffs(b) - 1);
               }
             });
  } else {
    each_bit(s_bits, s_before, words, [&](int32_t entry, int32_t w, int32_t b) {
      list_page(entry, (w << 5) + b);
    });
  }
  __syncthreads();

  for (int32_t i = tid; i < static_cast<int32_t>(total); i += 256) {
    group_qmask[row + i] =
        static_cast<uint16_t>((s_masks[i >> 1] >> ((i & 1) << 4)) & 0xFFFFu);
  }
  if (tid == 0) group_num_pages[group_idx] = static_cast<int32_t>(total);
}

// Launches the plan. A block table of about two million tokens with 192 pages a
// token needs more shared memory than CUDA allows a kernel by default.
template <int kGroupTok>
inline cudaError_t launch_union_plan(const OnecatQsaSparseAttnDesc& d,
                                     int32_t num_groups, int32_t* group_phys,
                                     int32_t* group_lp, uint16_t* group_qmask,
                                     int32_t* group_num_pages,
                                     cudaStream_t stream) {
  constexpr size_t kDefaultBytes = 47 * 1024;  // 48 KiB less the fixed arrays
  constexpr int kRaisedBytes = 63 * 1024;
  const int32_t max_union_pages = kGroupTok * d.topk_num_pages;
  const size_t smem =
      union_plan_smem_bytes(d.max_blocks_per_seq, kGroupTok, max_union_pages);
  if (smem > kDefaultBytes) {
    const cudaError_t err = cudaFuncSetAttribute(
        union_plan_kernel<kGroupTok>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kRaisedBytes);
    if (err != cudaSuccess) return err;
  }
  union_plan_kernel<kGroupTok>
      <<<static_cast<unsigned>(num_groups), 256, smem, stream>>>(
          d.block_table, d.topk_pages, d.token_to_seq, d.seq_lens,
          d.query_positions, group_phys, group_lp, group_qmask,
          group_num_pages, d.num_seqs, d.num_tokens, d.topk_num_pages,
          d.max_blocks_per_seq, max_union_pages);
  return cudaGetLastError();
}

}  // namespace onecat::qsa_plan

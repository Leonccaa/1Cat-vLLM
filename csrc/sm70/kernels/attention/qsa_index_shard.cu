// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: page selection on a TP-sharded QSA index.
// Rank r stores group g of every page iff g % TP == r, as FP16 or INT8 rows
// (qsa_index_codec.cuh). It scores those groups, keeps its top-K pages (max
// over their causal groups, tail page excluded), best first, and merges the
// AllGathered lists into the global top-K. The best group of a page is on some
// rank. That rank lists the page unless K others precede it in the global order
// too, so the merge equals scoring the whole index on one rank.
// Zero getenv, LOCAL == 0 on SM70.

#include "qsa_common.cuh"
#include "kernels/attention/qsa_index_codec.cuh"

#include <algorithm>
#include <type_traits>

namespace {

namespace qi = onecat::qsa_index;

// Local columns are page-major: lc = page * rows_per_block + jl, holding group
// j = jl * shard_count + shard_rank. Groups grow with lc, so the visible local
// columns of a row are the prefix [0, local_visible(cb)).
struct ShardGeom {
  int32_t rpb;  // rows (groups) per block on this rank
  int32_t rank;
  int32_t count;

  __device__ __forceinline__ int32_t local_visible(int32_t cb) const {
    const int32_t full = cb >> 2, rem = cb & 3;
    int32_t extra = 0;
    for (int32_t jl = 0; jl < rpb; ++jl) {
      if (jl * count + rank < rem) ++extra;
    }
    return full * rpb + extra;
  }
};

template <int32_t kCodec>
__device__ __forceinline__ const uint8_t* shard_row(const uint8_t* k_shard,
                                                    int32_t phys, int32_t lc,
                                                    const ShardGeom& gm) {
  const int32_t jl = lc % gm.rpb;
  return k_shard +
         (static_cast<int64_t>(phys) * gm.rpb + jl) * qi::row_bytes(kCodec);
}

// HMMA scorer over shard rows (idx_heads == 4, idx_dim == 128). Same tiling
// and head reduction as qsa_score_4h_128d_hmma_kernel. INT8 keys are decoded
// to FP16 first, so equal FP16 values score equally under both codecs.
//
// Every row is scored by the same m8n8k4 path whatever else shares its 8-row
// tile: a mixed tile runs one key pass per distinct sequence and writes only
// that sequence's rows. Each MMA output depends on one key row and one Q
// column only, and the per-element accumulation (dims in order) and head sum
// do not depend on the tile slot, so a row's scores are bitwise invariant to
// batch composition, graph padding rows and chunk offsets.
template <int32_t kCodec>
__global__ __launch_bounds__(128, 3) void qsa_shard_score_hmma_kernel(
    const __half* __restrict__ q_idx, const uint8_t* __restrict__ k_shard,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens_cb, float* __restrict__ out_scores,
    int32_t num_rows, int32_t max_pages, int32_t min_sparse_cblocks,
    ShardGeom gm) {
  constexpr int kDim = 128;
  constexpr int kLd = 136;

  __shared__ __align__(16) __half s_q[32][kLd];
  __shared__ __align__(16) __half s_k[4][8][kLd];
  __shared__ int32_t s_seq[8];
  __shared__ int32_t s_vis[8];
  __shared__ uint32_t s_rows[8];
  __shared__ int32_t s_nseq;

  const int32_t row_base = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t tm = min(8, num_rows - row_base);
  if (tm <= 0) return;

  const int32_t total_groups = max_pages * 4;
  const int32_t local_cols = max_pages * gm.rpb;
  const int32_t out_stride = ((local_cols + 31) >> 5) * 32;
  const int32_t blk_step = static_cast<int32_t>(gridDim.y);
  const int32_t start_blk = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // Distinct sequences of the tile that need scoring, with their row masks.
  if (tid == 0) {
    int32_t n = 0;
    for (int i = 0; i < tm; ++i) {
      const int32_t si = __ldg(token_to_seq + row_base + i);
      const int32_t raw_v = (si >= 0) ? __ldg(seq_lens_cb + si) : 0;
      const int32_t v =
          (raw_v < 0) ? 0 : ((raw_v > total_groups) ? total_groups : raw_v);
      if (v <= min_sparse_cblocks) continue;
      int u = 0;
      while (u < n && s_seq[u] != si) ++u;
      if (u == n) {
        s_seq[n] = si;
        s_vis[n] = v;
        s_rows[n] = 0u;
        ++n;
      }
      s_rows[u] |= 1u << i;
    }
    s_nseq = n;
  }
  __syncthreads();
  const int32_t nseq = s_nseq;
  if (nseq == 0) return;

  // Q is loaded once; a pass's outputs never read Q of rows it does not own.
  const int total_q_u4 = tm * 4 * 16;
  for (int idx = tid; idx < total_q_u4; idx += 128) {
    const int qh_all = idx >> 4;
    const int d8 = (idx & 15) * 8;
    const __half* qp =
        q_idx + static_cast<int64_t>(row_base * 4 + qh_all) * kDim + d8;
    *reinterpret_cast<uint4*>(&s_q[qh_all][d8]) =
        __ldg(reinterpret_cast<const uint4*>(qp));
  }
  __syncthreads();

  const int key_sub = lane >> 2;  // 0..7
  const int vec_sub = lane & 3;   // 0..3
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int qhead = quad * 8 + r;
  const int qrow = qhead >> 2;

  for (int32_t u = 0; u < nseq; ++u) {
    const int32_t seq0 = s_seq[u];
    const uint32_t row_mask = s_rows[u];
    const int32_t lvis = gm.local_visible(s_vis[u]);
    if (start_blk * 32 >= lvis) continue;
    const int32_t vis_tiles = (lvis + 31) >> 5;
    const int32_t* seq_blocks =
        block_table + static_cast<int64_t>(seq0) * max_pages;

    auto load_tile_keys = [&](int32_t blk_x, uint4(&kv_out)[4],
                              int& valid_out) {
      const int32_t lc = blk_x * 32 + warp * 8 + key_sub;
      int ok = 0;
      if (lc < lvis) {
        const int32_t lp = lc / gm.rpb;
        const int32_t phys = (lp < max_pages) ? __ldg(seq_blocks + lp) : -1;
        if (phys >= 0) {
          ok = 1;
          const uint8_t* row = shard_row<kCodec>(k_shard, phys, lc, gm);
          const float s = qi::load_scale<kCodec>(row);
#pragma unroll
          for (int p4 = 0; p4 < 4; ++p4) {
            const int d8 = (p4 * 4 + vec_sub) * 8;
            kv_out[p4] = qi::load_row8<kCodec>(row, d8, s);
          }
        }
      }
      valid_out = ok;
      if (!ok) {
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) kv_out[p4] = make_uint4(0u, 0u, 0u, 0u);
      }
    };

    uint4 kv[4];
    int kv_valid = 0;
    load_tile_keys(start_blk, kv, kv_valid);

    for (int32_t blk_x = start_blk; blk_x < vis_tiles; blk_x += blk_step) {
      const int32_t l_col_base = blk_x * 32;
      const bool key_valid = (__shfl_sync(0xffffffffu, kv_valid, r * 4) != 0);
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) {
        const int d8 = (p4 * 4 + vec_sub) * 8;
        *reinterpret_cast<uint4*>(&s_k[warp][key_sub][d8]) = kv[p4];
      }
      __syncwarp();

      uint4 kv_next[4];
      int kv_valid_next = 0;
      const int32_t next_blk_x = blk_x + blk_step;
      if (next_blk_x < vis_tiles)
        load_tile_keys(next_blk_x, kv_next, kv_valid_next);

      float acc[8] = {};
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const uint4 a = *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16]);
        const uint4 b =
            *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16 + 8]);
        uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = lo;
        if (qrow < tm) {
          lo = *reinterpret_cast<const uint4*>(&s_q[qhead][g * 16]);
          hi = *reinterpret_cast<const uint4*>(&s_q[qhead][g * 16 + 8]);
        }
        qsa_mma_m8n8k4_rc(acc, a.x, a.y, lo.x, lo.y);
        qsa_mma_m8n8k4_rc(acc, a.z, a.w, lo.z, lo.w);
        qsa_mma_m8n8k4_rc(acc, b.x, b.y, hi.x, hi.y);
        qsa_mma_m8n8k4_rc(acc, b.z, b.w, hi.z, hi.w);
      }

#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int i = p * 4 + k * 2;
          const float h0 = fmaxf(acc[i], 0.0f);
          const float h1 = fmaxf(acc[i + 1], 0.0f);
          const float h2 = __shfl_xor_sync(0xffffffffu, h0, 2);
          const float h3 = __shfl_xor_sync(0xffffffffu, h1, 2);
          const float sum = __fadd_rn(__fadd_rn(__fadd_rn(h0, h1), h2), h3);
          const int local = quad * 2 + p;
          const int32_t col_in_tile =
              warp * 8 + k * 2 + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int32_t l_col = l_col_base + col_in_tile;
          const int key_lane = (lane & ~3) | (k * 2 + (lane & 1));
          const bool valid =
              __shfl_sync(0xffffffffu, static_cast<int>(key_valid), key_lane);
          if ((lane & 2) == 0 && local < tm && ((row_mask >> local) & 1u) &&
              l_col < lvis) {
            out_scores[static_cast<int64_t>(row_base + local) * out_stride +
                       l_col] = valid ? sum : -INFINITY;
          }
        }
      }

      if (next_blk_x < vis_tiles) {
        __syncwarp();
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) kv[p4] = kv_next[p4];
        kv_valid = kv_valid_next;
      }
    }
    // The next pass rewrites this warp's s_k slice.
    __syncwarp();
  }
}

// Per-row selection metadata, identical to the replicated top-K selector.
struct RowMeta {
  int32_t num_valid_pages;
  int32_t tail_page;
  int32_t causal_cblocks;
};

__device__ __forceinline__ bool resolve_row(const OnecatQsaShardSelectDesc& d,
                                            int32_t tok, RowMeta& m) {
  const int32_t seq = __ldg(d.token_to_seq + tok);
  const int32_t q_pos = __ldg(d.query_positions + tok);
  const int32_t slen =
      (seq >= 0 && seq < d.num_seqs) ? __ldg(d.seq_lens + seq) : 0;
  if (d.min_sparse_kv_len > 0 && slen <= d.min_sparse_kv_len) return false;
  const int32_t eff_len = (q_pos + 1 < slen) ? (q_pos + 1) : slen;
  const int32_t nvp =
      (eff_len > 0) ? ((eff_len + d.block_size - 1) / d.block_size) : 0;
  m.num_valid_pages = (nvp > d.max_pages) ? d.max_pages : nvp;
  m.tail_page = (q_pos >= 0) ? (q_pos / d.block_size) : -1;
  m.causal_cblocks = (eff_len > 0) ? (eff_len >> 2) : 0;
  return true;
}

constexpr int kSelThreads = 512;
constexpr int kSelWarps = kSelThreads / 32;
constexpr int kMergeCap = 1024;  // >= 4 shards * 256 pages
constexpr int kListCap = kMergeCap / 4;
constexpr int kKeptCap = 1024;  // pairs that the local lists are sorted from

// The upper bits of the `nth` largest (from 1) of a warp's 32 keys, the rest 0.
__device__ __forceinline__ uint32_t warp_nth_largest(uint32_t v, int nth) {
  constexpr int kLowBit = 12;  // sign, exponent and eleven bits of a score
  uint32_t among = 0xffffffffu, bits = 0u;
#pragma unroll 1
  for (int bit = 31; bit >= kLowBit; --bit) {
    const uint32_t ones =
        among & __ballot_sync(0xffffffffu, ((v >> bit) & 1u) != 0u);
    const int n = __popc(ones);
    if (n >= nth) {
      among = ones;
      bits |= 1u << bit;
    } else {
      among &= ~ones;
      nth -= n;
    }
  }
  return bits;
}

// How many of the 32 pairs of a list, largest first, are larger than `v`.
__device__ __forceinline__ int larger_in_list(const uint64_t* list,
                                              uint64_t v) {
  int n = 0;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
    n += list[n + step - 1] > v ? step : 0;
  return n + (list[n] > v ? 1 : 0);
}

// Local top-K: one CTA per row. Writes topk_num_pages packed pairs, largest
// first, 0 = empty. With many pages every thread finds the best of its own;
// what enough of these reach in every warp bounds the K-th best of all from
// below, and few pages are above that. Those are sorted.
__global__ __launch_bounds__(kSelThreads, 1) void qsa_shard_local_topk_kernel(
    OnecatQsaShardSelectDesc d, ShardGeom gm, int32_t score_stride) {
  __shared__ __align__(16) uint64_t s_kept[kKeptCap];
  __shared__ __align__(16) uint64_t s_sorted[kKeptCap];
  __shared__ uint32_t s_bound[kSelWarps];
  __shared__ uint32_t s_count;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31, warp = tid >> 5;
  if (tok >= d.num_rows) return;
  RowMeta m{};
  if (!resolve_row(d, tok, m)) return;
  const int32_t topk = d.topk_num_pages;
  if (m.num_valid_pages <= topk) return;

  const float* score_row = d.scores + static_cast<int64_t>(tok) * score_stride;
  uint64_t* out =
      static_cast<uint64_t*>(d.local_pairs) + static_cast<int64_t>(tok) * topk;
  const int32_t n = m.num_valid_pages;

  // A page's pair: the key above the page's complement, so that of equal keys
  // the lower page is larger. 0 marks an excluded page (tail or no causal local
  // group); real keys are >= float_to_ordered_u32(-INF) > 0.
  auto pair_of = [&](int32_t p) -> uint64_t {
    if (p >= n || p == m.tail_page) return 0ULL;
    float best = 0.0f;
    bool any = false;
    for (int32_t jl = 0; jl < gm.rpb; ++jl) {
      const int32_t g = p * 4 + jl * gm.count + gm.rank;
      if (g < m.causal_cblocks) {
        const float s = __ldg(score_row + p * gm.rpb + jl);
        best = any ? fmaxf(best, s) : s;
        any = true;
      }
    }
    if (!any) return 0ULL;
    return (static_cast<uint64_t>(float_to_ordered_u32(best)) << 32) |
           static_cast<uint64_t>(~static_cast<uint32_t>(p));
  };
  // Neighbouring pages score alike. A warp has others of every 512 pages, so a
  // run of good ones is shared out.
  auto page_of = [&](int32_t from) {
    return from + ((tid + from / kSelThreads * 160) & (kSelThreads - 1));
  };

  uint64_t bound = 0ULL;
  if (tid == 0) s_count = 0u;
  if (n > kKeptCap) {
    uint64_t best = 0ULL;
    for (int32_t from = 0; from < n; from += kSelThreads)
      best = max(best, pair_of(page_of(from)));
    const uint32_t mine = warp_nth_largest(static_cast<uint32_t>(best >> 32),
                                           (topk + kSelWarps - 1) / kSelWarps);
    if (lane == 0) s_bound[warp] = mine;
    __syncthreads();
    uint32_t least = ~0u;
#pragma unroll
    for (int w = 0; w < kSelWarps; ++w) least = min(least, s_bound[w]);
    bound = static_cast<uint64_t>(least) << 32;
  }
  __syncthreads();
  auto keep = [&] {
    for (int32_t from = 0; from < n; from += kSelThreads) {
      const uint64_t v = pair_of(page_of(from));
      if (v != 0ULL && v >= bound) {
        const uint32_t at = atomicAdd(&s_count, 1u);
        if (at < static_cast<uint32_t>(kKeptCap)) s_kept[at] = v;
      }
    }
    __syncthreads();
  };
  keep();
  uint32_t kept = s_count;
  if (kept > static_cast<uint32_t>(kKeptCap)) {
    // Too many for the room: the K-th best itself, bit by bit.
    uint64_t kth = 0ULL;
#pragma unroll 1
    for (int bit = 63; bit >= 0; --bit) {
      const uint64_t tried = kth | (1ULL << bit);
      __syncthreads();
      if (tid == 0) s_count = 0u;
      __syncthreads();
      uint32_t reach = 0u;
      for (int32_t from = 0; from < n; from += kSelThreads)
        reach += pair_of(page_of(from)) >= tried;
      if (reach > 0u) atomicAdd(&s_count, reach);
      __syncthreads();
      if (s_count >= static_cast<uint32_t>(topk)) kth = tried;
    }
    __syncthreads();
    if (tid == 0) s_count = 0u;
    bound = kth;
    __syncthreads();
    keep();
    kept = s_count;
  }

  // Sorted in lists of 32, a warp each; then a pair's place is the number of
  // larger ones in all lists. The fill behind the last pair is distinct too.
  constexpr int kOwn = kKeptCap / kSelThreads;
  uint64_t pair[kOwn];
#pragma unroll
  for (int t = 0; t < kOwn; ++t) {
    const uint32_t i = static_cast<uint32_t>(tid + t * kSelThreads);
    if ((i & ~31u) >= kept) continue;
    pair[t] = i < kept ? s_kept[i] : static_cast<uint64_t>(lane);
    int place = 0;
#pragma unroll
    for (int off = 1; off < 32; ++off)
      place += __shfl_sync(0xffffffffu, pair[t], (lane + off) & 31) > pair[t];
    s_sorted[(i & ~31u) + place] = pair[t];
  }
  __syncthreads();
  const int lists = static_cast<int>((kept + 31u) / 32u);
#pragma unroll
  for (int t = 0; t < kOwn; ++t) {
    if (static_cast<uint32_t>(tid + t * kSelThreads) >= kept) continue;
    int place = 0;
#pragma unroll 4
    for (int l = 0; l < lists; ++l)
      place += larger_in_list(s_sorted + l * 32, pair[t]);
    if (place < topk) out[place] = pair[t];
  }
  // Pad if the row had fewer real candidates than topk.
  for (uint32_t i = kept + static_cast<uint32_t>(tid);
       i < static_cast<uint32_t>(topk); i += kSelThreads) {
    out[i] = 0ULL;
  }
}

constexpr int kListWords = kListCap / 32;
constexpr int kPageSlots = 2048;

// Merge: one CTA (512 threads) per row over the shards' lists, each largest
// first. A page that several shards list stays where its key is largest. A
// pair's place in the result is the number of larger pairs that stay: those
// before it in its own list, and in every other list as many as a binary
// search finds.
__global__ __launch_bounds__(kSelThreads, 1) void qsa_shard_merge_kernel(
    OnecatQsaShardSelectDesc d) {
  __shared__ __align__(16) uint64_t s_pair[4][kListCap];
  // Pairs by page: the last one of a slot, and the one before each.
  __shared__ int32_t s_last[kPageSlots];
  __shared__ int16_t s_prev[kMergeCap];
  // A bit for each pair that stays, and how many do before each word.
  __shared__ uint32_t s_stays[4][kListWords + 1];
  __shared__ int32_t s_before[4][kListWords + 1];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= d.num_rows) return;
  RowMeta m{};
  if (!resolve_row(d, tok, m)) return;
  const int32_t topk = d.topk_num_pages;
  int32_t* out_row = d.out_topk_pages + static_cast<int64_t>(tok) * topk;
  if (m.num_valid_pages <= topk) {
    for (int32_t i = tid; i < topk; i += kSelThreads) {
      out_row[i] = (i < m.num_valid_pages) ? i : -1;
    }
    return;
  }
  const uint64_t* gathered = static_cast<const uint64_t*>(d.gathered_pairs);
  constexpr int kOwn = kMergeCap / kSelThreads;  // pairs of a thread
  uint64_t pair[kOwn];
  bool stays[kOwn];
#pragma unroll
  for (int t = 0; t < kOwn; ++t) {
    const int32_t i = tid + t * kSelThreads, r = i / kListCap, k = i % kListCap;
    pair[t] =
        (r < d.shard_count && k < topk)
            ? __ldg(gathered +
                    (static_cast<int64_t>(r) * d.num_rows + tok) * topk + k)
            : 0ULL;
    s_pair[r][k] = pair[t];
    const int32_t page = static_cast<int32_t>(~static_cast<uint32_t>(pair[t]));
    stays[t] =
        pair[t] != 0ULL && page != m.tail_page && page < m.num_valid_pages;
  }
  for (int32_t i = tid; i < kPageSlots; i += kSelThreads) s_last[i] = -1;
  __syncthreads();
#pragma unroll
  for (int t = 0; t < kOwn; ++t) {
    if (stays[t]) {
      const int32_t i = tid + t * kSelThreads;
      const uint32_t slot = static_cast<uint32_t>(pair[t]) % kPageSlots;
      s_prev[i] = static_cast<int16_t>(atomicExch(&s_last[slot], i));
    }
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < kOwn; ++t) {
    const int32_t i = tid + t * kSelThreads;
    if (stays[t]) {
      int32_t j = s_last[static_cast<uint32_t>(pair[t]) % kPageSlots];
      for (; j >= 0; j = s_prev[j]) {
        const uint64_t other = s_pair[j / kListCap][j % kListCap];
        if (static_cast<uint32_t>(other) == static_cast<uint32_t>(pair[t]) &&
            (other > pair[t] || (other == pair[t] && j < i))) {
          stays[t] = false;
          break;
        }
      }
    }
    const uint32_t word = __ballot_sync(0xffffffffu, stays[t]);
    if ((tid & 31) == 0) s_stays[i / kListCap][i % kListCap / 32] = word;
  }
  if (tid < 4) s_stays[tid][kListWords] = 0u;
  __syncthreads();
  if (tid < 4 * (kListWords + 1)) {
    const int32_t r = tid / (kListWords + 1), w = tid % (kListWords + 1);
    int32_t before = 0;
    for (int32_t i = 0; i < w; ++i) before += __popc(s_stays[r][i]);
    s_before[r][w] = before;
  }
  __syncthreads();
  const int32_t lead =
      (m.tail_page >= 0 && m.tail_page < m.num_valid_pages) ? 1 : 0;
#pragma unroll
  for (int t = 0; t < kOwn; ++t) {
    if (!stays[t]) continue;
    const int32_t i = tid + t * kSelThreads;
    int32_t place = lead;
#pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
      int32_t larger = i % kListCap;
      if (r != i / kListCap) {
        larger = 0;
#pragma unroll
        for (int32_t step = kListCap; step > 0; step >>= 1) {
          if (larger + step <= kListCap &&
              s_pair[r][larger + step - 1] > pair[t])
            larger += step;
        }
      }
      const uint32_t below = (1u << (larger % 32)) - 1u;
      place +=
          s_before[r][larger / 32] + __popc(s_stays[r][larger / 32] & below);
    }
    if (place < topk)
      out_row[place] = static_cast<int32_t>(~static_cast<uint32_t>(pair[t]));
  }
  if (tid == 0 && lead == 1) out_row[0] = m.tail_page;
  int32_t filled = lead;
#pragma unroll
  for (int32_t r = 0; r < 4; ++r) filled += s_before[r][kListWords];
  for (int32_t i = filled + tid; i < topk; i += kSelThreads) out_row[i] = -1;
}

int32_t select_shard_grid_x(int32_t row_groups, int32_t col_tiles) {
  int32_t gx = (row_groups > 0) ? (240 / row_groups) : 1;
  if (gx < 1) gx = 1;
  if (gx > col_tiles) gx = col_tiles;
  return (gx < 1) ? 1 : gx;
}

OnecatStatus check_desc(const OnecatQsaShardSelectDesc* d, const char* what,
                        ShardGeom& gm) {
  if (d == nullptr || d->num_rows < 0 || d->max_pages < 0 || d->num_seqs < 0 ||
      d->block_size != 16 || d->topk_num_pages <= 0 ||
      d->topk_num_pages > kMergeCap / 4 ||
      !(d->shard_count == 1 || d->shard_count == 2 || d->shard_count == 4) ||
      d->shard_rank < 0 || d->shard_rank >= d->shard_count ||
      (d->idx_codec != qi::kCodecFp16 && d->idx_codec != qi::kCodecInt8)) {
    onecat::detail::set_last_error(what);
    return ONECAT_ERR_INVALID_ARG;
  }
  gm = ShardGeom{4 / d->shard_count, d->shard_rank, d->shard_count};
  return ONECAT_OK;
}

}  // namespace

extern "C" {

OnecatStatus onecat_qsa_shard_select_score(OnecatSession sess,
                                           const OnecatQsaShardSelectDesc* desc,
                                           OnecatStream stream) {
  ShardGeom gm{};
  OnecatStatus st =
      check_desc(desc, "onecat_qsa_shard_select_score: invalid args", gm);
  if (st != ONECAT_OK) return st;
  if (desc->num_rows == 0 || desc->max_pages == 0) return ONECAT_OK;
  if (desc->q_idx == nullptr || desc->k_idx_shard == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->seq_lens_cb == nullptr || desc->scores == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_shard_select_score: null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_shard_select_score");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t local_cols = desc->max_pages * gm.rpb;
  const int32_t col_tiles = (local_cols + 31) / 32;
  const int32_t row_groups = (desc->num_rows + 7) / 8;
  const int32_t min_cb = (desc->min_sparse_kv_len > 0)
                             ? std::max(desc->min_sparse_kv_len / 4 - 1, 0)
                             : 0;
  const dim3 grid(
      static_cast<unsigned int>(row_groups),
      static_cast<unsigned int>(select_shard_grid_x(row_groups, col_tiles)));
  auto launch = [&](auto codec) {
    qsa_shard_score_hmma_kernel<decltype(codec)::value>
        <<<grid, 128, 0, cu_stream>>>(
            static_cast<const __half*>(desc->q_idx),
            static_cast<const uint8_t*>(desc->k_idx_shard), desc->block_table,
            desc->token_to_seq, desc->seq_lens_cb, desc->scores, desc->num_rows,
            desc->max_pages, min_cb, gm);
  };
  if (desc->idx_codec == qi::kCodecInt8) {
    launch(std::integral_constant<int32_t, qi::kCodecInt8>{});
  } else {
    launch(std::integral_constant<int32_t, qi::kCodecFp16>{});
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qsa_shard_select_score");
}

OnecatStatus onecat_qsa_shard_select_local(const OnecatQsaShardSelectDesc* desc,
                                           OnecatStream stream) {
  ShardGeom gm{};
  OnecatStatus st =
      check_desc(desc, "onecat_qsa_shard_select_local: invalid args", gm);
  if (st != ONECAT_OK) return st;
  if (desc->num_rows == 0) return ONECAT_OK;
  if (desc->scores == nullptr || desc->local_pairs == nullptr ||
      desc->token_to_seq == nullptr || desc->query_positions == nullptr ||
      desc->seq_lens == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_shard_select_local: null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_shard_select_local");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t score_stride = ((desc->max_pages * gm.rpb + 31) / 32) * 32;
  qsa_shard_local_topk_kernel<<<static_cast<unsigned int>(desc->num_rows),
                                kSelThreads, 0, cu_stream>>>(*desc, gm,
                                                             score_stride);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qsa_shard_select_local");
}

OnecatStatus onecat_qsa_shard_select_merge(const OnecatQsaShardSelectDesc* desc,
                                           OnecatStream stream) {
  ShardGeom gm{};
  OnecatStatus st =
      check_desc(desc, "onecat_qsa_shard_select_merge: invalid args", gm);
  if (st != ONECAT_OK) return st;
  if (desc->num_rows == 0) return ONECAT_OK;
  if (desc->gathered_pairs == nullptr || desc->out_topk_pages == nullptr ||
      desc->token_to_seq == nullptr || desc->query_positions == nullptr ||
      desc->seq_lens == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_shard_select_merge: null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_shard_select_merge");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  qsa_shard_merge_kernel<<<static_cast<unsigned int>(desc->num_rows),
                           kSelThreads, 0, cu_stream>>>(*desc);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qsa_shard_select_merge");
}

}  // extern "C"

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 TP-Sharded QSA Page Index Selection:
//   - mma.m16n8k8 + ldmatrix.x4 / ldmatrix.x2 scorer (FP16 & INT8 rows)
//   - Exact bitwise batch-invariant row scoring across mixed sequence tiles
//   - 3-pass 11+11+10-bit radix local top-K (<= 44.1 KiB SMEM)
//   - 1024-element bitonic cross-rank merge (8 KiB SMEM)
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.

#include "onecat/ops_attention_qsa_index.h"

#include "kernels/attention/qsa_index_codec.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

namespace qi = onecat::qsa_index;
using onecat::sm70::float_to_ordered_u32;
using onecat::sm75::device_sm_count_cached;
using onecat::sm75::ldmatrix_x2;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

struct ShardGeom {
  int32_t rpb;  // rows (groups) per block on this rank
  int32_t rank;
  int32_t count;

  __device__ __forceinline__ int32_t local_visible(int32_t cb) const {
    const int32_t full = cb >> 2;
    const int32_t rem = cb & 3;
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

static __device__ __forceinline__ int swiz16(int row, int c8) {
  return row * 16 + (c8 ^ (row & 7));
}

// Native Turing m16n8k8 shard scorer (8 query rows x 4 heads = 32 Q rows ->
// 2 m16 tiles per warp; 4 warps x 8 key cols = 32 key cols/tile).
// SMEM = 16.5 KiB (3-4 CTAs/SM), lmem == 0B.
template <int32_t kCodec>
__global__ __launch_bounds__(128, 2) void qsa_shard_score_tc_sm75_kernel(
    const __half* __restrict__ q_idx, const uint8_t* __restrict__ k_shard,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens_cb, float* __restrict__ out_scores,
    int32_t num_rows, int32_t max_pages, int32_t min_sparse_cblocks,
    ShardGeom gm) {
  constexpr int kDim = 128;

  __shared__ alignas(16) uint4 s_q[32 * 16];      // 8,192 B
  __shared__ alignas(16) uint4 s_k[4][8 * 16];    // 8,192 B
  __shared__ uint8_t s_kvalid[4][8];              //    32 B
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
  const int32_t g = lane >> 2;  // 0..7
  const int32_t t = lane & 3;   // 0..3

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

  // Load Q[32 x 128] once (zero-padded beyond tm * 4)
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int valid_qh = tm * 4;
  for (int idx = tid; idx < 32 * 16; idx += 128) {
    const int qr = idx >> 4;
    const int c8 = idx & 15;
    const uint4 qv =
        (qr < valid_qh)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q_idx + static_cast<int64_t>(row_base * 4 + qr) * kDim +
                  c8 * 8))
            : z4;
    s_q[swiz16(qr, c8)] = qv;
  }
  __syncthreads();

  const int key_sub = lane >> 2;  // 0..7
  const int vec_sub = lane & 3;   // 0..3

  for (int32_t u = 0; u < nseq; ++u) {
    const int32_t seq0 = s_seq[u];
    const uint32_t row_mask = s_rows[u];
    const int32_t lvis = gm.local_visible(s_vis[u]);
    if (start_blk * 32 >= lvis) continue;
    const int32_t vis_tiles = (lvis + 31) >> 5;
    const int32_t* seq_blocks =
        block_table + static_cast<int64_t>(seq0) * max_pages;

    auto load_tile_keys = [&](int32_t blk_x, uint4 (&kv_out)[4],
                              uint8_t& valid_out) {
      const int32_t lc = blk_x * 32 + warp * 8 + key_sub;
      uint8_t ok = 0u;
      if (lc < lvis) {
        const int32_t lp = lc / gm.rpb;
        const int32_t phys = (lp < max_pages) ? __ldg(seq_blocks + lp) : -1;
        if (phys >= 0) {
          ok = 1u;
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
      if (ok == 0u) {
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) kv_out[p4] = z4;
      }
    };

    uint4 kv[4];
    uint8_t kv_valid = 0u;
    load_tile_keys(start_blk, kv, kv_valid);

    for (int32_t blk_x = start_blk; blk_x < vis_tiles; blk_x += blk_step) {
      const int32_t l_col_base = blk_x * 32 + warp * 8;
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) {
        const int c8 = p4 * 4 + vec_sub;
        s_k[warp][swiz16(key_sub, c8)] = kv[p4];
      }
      if (vec_sub == 0) s_kvalid[warp][key_sub] = kv_valid;
      __syncwarp();

      uint4 kv_next[4];
      uint8_t kv_valid_next = 0u;
      const int32_t next_blk_x = blk_x + blk_step;
      if (next_blk_x < vis_tiles) {
        load_tile_keys(next_blk_x, kv_next, kv_valid_next);
      }

      float acc0[4] = {0.f, 0.f, 0.f, 0.f};
      float acc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ki = 0; ki < 8; ++ki) {
        const int c8_base = ki * 2;
        const uint4 qa0 = ldmatrix_x4<false>(
            smem_u32_addr(&s_q[swiz16(lane & 15, c8_base + (lane >> 4))]));
        const uint4 qa1 = ldmatrix_x4<false>(
            smem_u32_addr(&s_q[swiz16(16 + (lane & 15), c8_base + (lane >> 4))]));
        const uint2 kb = ldmatrix_x2<false>(smem_u32_addr(
            &s_k[warp][swiz16(lane & 7, c8_base + ((lane >> 3) & 1))]));
        mma_m16n8k8_pair_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3], qa0.x,
                                 qa0.y, qa0.z, qa0.w, kb.x, kb.y);
        mma_m16n8k8_pair_f16_f32(acc1[0], acc1[1], acc1[2], acc1[3], qa1.x,
                                 qa1.y, qa1.z, qa1.w, kb.x, kb.y);
      }

      // Reduce 4 ReLU'd heads per query row via XOR shuffle on g[1:0] (lanes ^4, ^8)
      auto sum4h = [](float x) -> float {
        const float r = fmaxf(x, 0.0f);
        const float p = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, 4));
        return __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 8));
      };
      const float r0_c0 = sum4h(acc0[0]);
      const float r0_c1 = sum4h(acc0[1]);
      const float r2_c0 = sum4h(acc0[2]);
      const float r2_c1 = sum4h(acc0[3]);
      const float r4_c0 = sum4h(acc1[0]);
      const float r4_c1 = sum4h(acc1[1]);
      const float r6_c0 = sum4h(acc1[2]);
      const float r6_c1 = sum4h(acc1[3]);

      if ((g & 3) == 0) {
        const int base_q = g >> 2;  // 0 or 1
        const int c_e = 2 * t;
        const int c_o = c_e + 1;
        const bool v_e = (s_kvalid[warp][c_e] != 0u);
        const bool v_o = (s_kvalid[warp][c_o] != 0u);
        const int32_t lc_e = l_col_base + c_e;
        const int32_t lc_o = l_col_base + c_o;
        auto emit = [&](int q_loc, float ve, float vo) {
          if (q_loc < tm && ((row_mask >> q_loc) & 1u) != 0u) {
            float* dst =
                out_scores + static_cast<int64_t>(row_base + q_loc) * out_stride;
            if (lc_e < lvis) dst[lc_e] = v_e ? ve : -INFINITY;
            if (lc_o < lvis) dst[lc_o] = v_o ? vo : -INFINITY;
          }
        };
        emit(base_q + 0, r0_c0, r0_c1);
        emit(base_q + 2, r2_c0, r2_c1);
        emit(base_q + 4, r4_c0, r4_c1);
        emit(base_q + 6, r6_c0, r6_c1);
      }

      if (next_blk_x < vis_tiles) {
        __syncwarp();
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) kv[p4] = kv_next[p4];
        kv_valid = kv_valid_next;
      }
    }
    __syncwarp();
  }
}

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
constexpr int kSelBins = 2048;
constexpr int kSmemKeyCap = 9216;  // 36 KiB cached keys + 8 KiB hist <= 48 KiB

__device__ __forceinline__ void find_bin_from_top(
    const uint32_t* __restrict__ hist, int32_t nbins, uint32_t remaining,
    uint32_t* __restrict__ s_warp, uint32_t* s_bin, uint32_t* s_above,
    int32_t tid) {
  const int32_t per = nbins / kSelThreads;
  uint32_t own = 0;
  for (int32_t i = 0; i < per; ++i) own += hist[nbins - 1 - (tid * per + i)];
  const int32_t lane = tid & 31, warp = tid >> 5;
  uint32_t incl = own;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += v;
  }
  if (lane == 31) s_warp[warp] = incl;
  __syncthreads();
  uint32_t base = 0;
  for (int w = 0; w < warp; ++w) base += s_warp[w];
  const uint32_t excl = base + incl - own;
  if (own > 0u && excl < remaining && excl + own >= remaining) {
    uint32_t acc = excl;
    for (int32_t i = 0; i < per; ++i) {
      const int32_t bin = nbins - 1 - (tid * per + i);
      const uint32_t c = hist[bin];
      if (acc + c >= remaining) {
        *s_bin = static_cast<uint32_t>(bin);
        *s_above = acc;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();
}

__global__ __launch_bounds__(kSelThreads, 1) void qsa_shard_local_topk_sm75_kernel(
    OnecatQsaShardSelectDesc d, ShardGeom gm, int32_t score_stride) {
  extern __shared__ uint32_t s_keys[];
  __shared__ uint32_t s_hist[kSelBins];
  __shared__ uint32_t s_warp[kSelWarps];
  __shared__ uint32_t s_bin, s_above, s_count, s_tie_base;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= d.num_rows) return;
  RowMeta m{};
  if (!resolve_row(d, tok, m)) return;
  const int32_t topk = d.topk_num_pages;
  if (m.num_valid_pages <= topk) return;

  const float* score_row = d.scores + static_cast<int64_t>(tok) * score_stride;
  uint64_t* out =
      static_cast<uint64_t*>(d.local_pairs) + static_cast<int64_t>(tok) * topk;
  const int32_t n = m.num_valid_pages;
  const bool cached = (n <= kSmemKeyCap);

  auto compute_key = [&](int32_t p) -> uint32_t {
    if (p == m.tail_page) return 0u;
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
    return any ? float_to_ordered_u32(best) : 0u;
  };
  if (cached) {
    for (int32_t p = tid; p < n; p += kSelThreads) s_keys[p] = compute_key(p);
    __syncthreads();
  }
  auto key_of = [&](int32_t p) -> uint32_t {
    return cached ? s_keys[p] : compute_key(p);
  };

  uint32_t prefix = 0u, prefix_mask = 0u;
  uint32_t remaining = static_cast<uint32_t>(topk);
#pragma unroll 1
  for (int pass = 0; pass < 3; ++pass) {
    const int32_t shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
    const int32_t nbins = pass == 2 ? 1024 : 2048;
    for (int32_t b = tid; b < kSelBins; b += kSelThreads) s_hist[b] = 0u;
    __syncthreads();
    for (int32_t p = tid; p < n; p += kSelThreads) {
      const uint32_t key = key_of(p);
      if (key != 0u && (key & prefix_mask) == prefix) {
        atomicAdd(&s_hist[(key >> shift) & static_cast<uint32_t>(nbins - 1)],
                  1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      s_bin = 0u;
      s_above = 0u;
    }
    __syncthreads();
    find_bin_from_top(s_hist, nbins, remaining, s_warp, &s_bin, &s_above, tid);
    remaining -= s_above;
    prefix |= s_bin << shift;
    prefix_mask |= static_cast<uint32_t>(nbins - 1) << shift;
    __syncthreads();
  }
  const uint32_t tau = prefix;
  const uint32_t take_ties = remaining;

  if (tid == 0) {
    s_count = 0u;
    s_tie_base = 0u;
  }
  __syncthreads();
  for (int32_t p = tid; p < n; p += kSelThreads) {
    const uint32_t key = key_of(p);
    if (key != 0u && key > tau) {
      const uint32_t pos = atomicAdd(&s_count, 1u);
      if (pos < static_cast<uint32_t>(topk)) {
        out[pos] = (static_cast<uint64_t>(key) << 32) |
                   static_cast<uint64_t>(~static_cast<uint32_t>(p));
      }
    }
  }
  __syncthreads();
  const uint32_t gt = s_count;
  const int32_t lane = tid & 31, warp = tid >> 5;
  for (int32_t base = 0; base < n; base += kSelThreads) {
    const int32_t p = base + tid;
    const bool tie = (p < n) && (key_of(p) == tau) && (tau != 0u);
    const uint32_t ballot = __ballot_sync(0xffffffffu, tie);
    if (lane == 0) s_warp[warp] = static_cast<uint32_t>(__popc(ballot));
    __syncthreads();
    uint32_t before = s_tie_base;
    for (int w = 0; w < warp; ++w) before += s_warp[w];
    before += static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
    if (tie && before < take_ties &&
        gt + before < static_cast<uint32_t>(topk)) {
      out[gt + before] = (static_cast<uint64_t>(tau) << 32) |
                         static_cast<uint64_t>(~static_cast<uint32_t>(p));
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t tot = 0;
      for (int w = 0; w < kSelWarps; ++w) tot += s_warp[w];
      s_tie_base += tot;
    }
    __syncthreads();
    if (s_tie_base >= take_ties) break;
  }
  const uint32_t filled =
      min(gt + min(s_tie_base, take_ties), static_cast<uint32_t>(topk));
  for (uint32_t i = filled + static_cast<uint32_t>(tid);
       i < static_cast<uint32_t>(topk); i += kSelThreads) {
    out[i] = 0ULL;
  }
}

constexpr int kMergeCap = 1024;  // >= 4 shards * 256 pages

__device__ __forceinline__ void bitonic_sort_1024(uint64_t* s, bool descending,
                                                  int32_t tid) {
#pragma unroll 1
  for (int32_t k = 2; k <= kMergeCap; k <<= 1) {
#pragma unroll 1
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      const int32_t i = (tid / j) * (2 * j) + (tid % j);
      const int32_t l = i + j;
      const uint64_t a = s[i], b = s[l];
      const bool up = ((i & k) == 0) != descending;
      if (up ? (a > b) : (a < b)) {
        s[i] = b;
        s[l] = a;
      }
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(kSelThreads, 1) void qsa_shard_merge_sm75_kernel(
    OnecatQsaShardSelectDesc d) {
  __shared__ alignas(16) uint64_t s[kMergeCap];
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
  const int32_t total = d.shard_count * topk;
  for (int32_t i = tid; i < kMergeCap; i += kSelThreads) {
    uint64_t v = ~0ULL;
    if (i < total) {
      const int32_t r = i / topk, k = i - r * topk;
      const uint64_t c = __ldg(
          gathered + (static_cast<int64_t>(r) * d.num_rows + tok) * topk + k);
      if (c != 0ULL) {
        const uint32_t page = ~static_cast<uint32_t>(c);
        const uint32_t key = static_cast<uint32_t>(c >> 32);
        if (static_cast<int32_t>(page) != m.tail_page &&
            static_cast<int32_t>(page) < m.num_valid_pages) {
          v = (static_cast<uint64_t>(page) << 32) | key;
        }
      }
    }
    s[i] = v;
  }
  __syncthreads();
  bitonic_sort_1024(s, false, tid);

  uint64_t keep[2];
  for (int32_t t = 0; t < 2; ++t) {
    const int32_t i = tid + t * kSelThreads;
    const uint64_t v = s[i];
    const bool valid = (v != ~0ULL);
    const bool last = (i == kMergeCap - 1) || ((s[i + 1] >> 32) != (v >> 32));
    keep[t] = (valid && last)
                  ? ((v << 32) |
                     static_cast<uint64_t>(~static_cast<uint32_t>(v >> 32)))
                  : 0ULL;
  }
  __syncthreads();
  s[tid] = keep[0];
  s[tid + kSelThreads] = keep[1];
  __syncthreads();
  bitonic_sort_1024(s, true, tid);

  const bool has_tail = (m.tail_page >= 0 && m.tail_page < m.num_valid_pages);
  const int32_t lead = has_tail ? 1 : 0;
  for (int32_t i = tid; i < topk; i += kSelThreads) {
    if (has_tail && i == 0) {
      out_row[0] = m.tail_page;
    } else {
      const uint64_t v = s[i - lead];
      out_row[i] =
          (v == 0ULL) ? -1 : static_cast<int32_t>(~static_cast<uint32_t>(v));
    }
  }
}

int32_t select_shard_grid_y(int32_t row_groups, int32_t col_tiles, int dev_id) {
  const int32_t target = device_sm_count_cached(dev_id) * 3;
  int32_t gy = (row_groups > 0) ? (target / row_groups) : 1;
  if (gy < 1) gy = 1;
  if (gy > col_tiles) gy = col_tiles;
  return (gy < 1) ? 1 : gy;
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
      static_cast<unsigned int>(
          select_shard_grid_y(row_groups, col_tiles, target_dev)));
  auto launch = [&](auto codec) {
    qsa_shard_score_tc_sm75_kernel<decltype(codec)::value>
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
  const int32_t cap = std::min(desc->max_pages, kSmemKeyCap);
  const size_t smem = static_cast<size_t>(cap) * sizeof(uint32_t);
  qsa_shard_local_topk_sm75_kernel<<<static_cast<unsigned int>(desc->num_rows),
                                     kSelThreads, smem, cu_stream>>>(
      *desc, gm, score_stride);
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
  qsa_shard_merge_sm75_kernel<<<static_cast<unsigned int>(desc->num_rows),
                                kSelThreads, 0, cu_stream>>>(*desc);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qsa_shard_select_merge");
}

}  // extern "C"

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ordering of the QSA top-k lists: the sort by (score, page) that
// merges candidates, the selection among pages with tied coarse scores, and the
// bitmap that lists selected pages in a fixed order for the attention kernels.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::qsa_order {

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), mask);
  const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), mask);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint64_t warp_bitonic_merge_compact(
    uint64_t v, bool desc, int32_t lane, int start_j) {
#pragma unroll 1
  for (int j = start_j; j >= 1; j >>= 1) {
    const uint64_t o = shfl_xor_u64(v, j);
    const bool take_max = ((lane & j) == 0) ? desc : !desc;
    v = take_max ? ((v >= o) ? v : o) : ((v <= o) ? v : o);
  }
  return v;
}

// The `rem` largest of the `nt` distinct values `tv` of threads [0, nt), written
// to out_dst in descending order. Needs 512 entries of s_t64 and 512 threads.
__device__ __forceinline__ void bitonic_sort_u64_512_emit(
    uint64_t* __restrict__ s_t64, uint64_t tv, uint32_t nt, uint32_t rem,
    uint64_t* __restrict__ out_dst, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t n_pow2 = (nt <= 32u) ? 32u : ((nt <= 64u) ? 64u : ((nt <= 128u) ? 128u : ((nt <= 256u) ? 256u : 512u)));
  const bool wdesc = (n_pow2 == 32u) ? true : ((warp & 1) == 0);
  if (static_cast<uint32_t>(tid) < n_pow2) {
#pragma unroll 1
    for (int k = 2; k <= 32; k <<= 1) {
      tv = warp_bitonic_merge_compact(tv, (((lane & k) != 0) != wdesc), lane, k >> 1);
    }
    if (n_pow2 == 32u) { if (static_cast<uint32_t>(tid) < rem) out_dst[tid] = tv; return; }
    s_t64[tid] = tv;
  }
  __syncthreads();
#pragma unroll 1
  for (uint32_t kbit = 64u; kbit <= n_pow2; kbit <<= 1) {
#pragma unroll 1
    for (uint32_t j = kbit >> 1; j >= 32u; j >>= 1) {
      if (static_cast<uint32_t>(tid) < (n_pow2 >> 1)) {
        const uint32_t i = ((static_cast<uint32_t>(tid) & ~(j - 1u)) << 1) | (static_cast<uint32_t>(tid) & (j - 1u));
        const uint32_t ixj = i | j;
        const uint64_t a = s_t64[i], b = s_t64[ixj];
        const bool desc = (kbit == n_pow2) ? true : ((i & kbit) == 0u);
        if (desc ? (b > a) : (a > b)) { s_t64[i] = b; s_t64[ixj] = a; }
      }
      __syncthreads();
    }
    if (static_cast<uint32_t>(tid) < n_pow2) {
      const bool desc = (kbit == n_pow2) ? true : ((static_cast<uint32_t>(tid) & kbit) == 0u);
      const uint64_t mv = warp_bitonic_merge_compact(s_t64[tid], desc, lane, 16);
      if (kbit == n_pow2) { if (static_cast<uint32_t>(tid) < rem) out_dst[tid] = mv; }
      else s_t64[tid] = mv;
    }
    if (kbit < n_pow2) __syncthreads();
  }
}

// The bucket of a 256-bin histogram in which the `*s_remaining` largest entries
// end; clears the histogram.
__device__ __forceinline__ void find_256bin_bucket(
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    volatile uint32_t* s_chosen, volatile uint32_t* s_remaining,
    volatile uint32_t* s_chosen_cnt, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t r_cur = *s_remaining, my_cnt = (tid < 256) ? s_hist[255 - tid] : 0u;
  if (tid < 256) s_hist[255 - tid] = 0u;
  uint32_t w_sum = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, w_sum, off);
    if (lane >= off) w_sum += pv;
  }
  if (tid < 256 && lane == 31) s_warp_tot[warp] = w_sum;
  __syncthreads();
  if (tid < 256) {
    uint32_t warp_base = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) warp_base += s_warp_tot[w];
    const uint32_t cur_inc = warp_base + w_sum, cur_exc = cur_inc - my_cnt;
    if (my_cnt > 0u && cur_exc < r_cur && cur_inc >= r_cur) {
      *s_chosen = static_cast<uint32_t>(255 - tid); *s_remaining = r_cur - cur_exc; *s_chosen_cnt = my_cnt;
    } else if (tid == 255 && cur_inc < r_cur) {
      *s_chosen = 0u; *s_remaining = 0u; *s_chosen_cnt = 0u;
    }
  }
  __syncthreads();
}

// The selection marks its pages in a bitmap, and the list is read off it, so the
// order of a list does not depend on the order in which threads arrive. The
// attention kernels sum pages in list order, and their run time depends on it. A
// list read off a bitmap holds the pages in descending order, behind -1 in the
// entries left over. The selection does this for rows with more pages than the
// list has entries; shorter rows list all their pages in ascending order with -1
// behind. Bitmaps are aligned to 16 bytes and hold a multiple of 4 words.
constexpr int32_t page_words(int32_t pages) { return ((pages + 127) >> 7) << 2; }

__device__ __forceinline__ void mark_page(uint32_t* bits, int32_t page) {
  atomicOr(&bits[page >> 5], 1u << (page & 31));
}

// Most ties for which counting the larger ones beats the radix selection.
constexpr uint32_t kMaxCountedTies = 48u;

// Marks the `rem` largest of `n` <= kMaxCountedTies <= 256 tied pages, by (key,
// then lower page); one thread per tie. s_key and s_page are aligned to 16 bytes.
__device__ __forceinline__ void mark_largest_ties(const uint32_t* __restrict__ s_key,
                                                  const int32_t* __restrict__ s_page,
                                                  uint32_t n, uint32_t rem, uint32_t* bits) {
  const uint32_t tid = threadIdx.x;
  if (tid >= n) return;
  const uint32_t key = s_key[tid];
  const int32_t page = s_page[tid];
  const auto* keys = reinterpret_cast<const uint4*>(s_key);
  const auto* pages = reinterpret_cast<const int4*>(s_page);
  auto above = [&](uint32_t k, int32_t p) -> uint32_t { return (k > key) | ((k == key) & (p < page)); };
  uint32_t count = 0u;
#pragma unroll 1
  for (uint32_t q = 0u; q < (n + 3u) >> 2; ++q) {
    const uint4 k = keys[q];
    const int4 p = pages[q];
    const uint32_t left = n - (q << 2);  // ties from this quad on
    count += above(k.x, p.x) + ((left > 1u) & above(k.y, p.y)) +
             ((left > 2u) & above(k.z, p.z)) + ((left > 3u) & above(k.w, p.w));
  }
  if (count < rem) mark_page(bits, page);
}

// How the list is read off the bitmap depends on its length. Up to
// kScannedWords words every warp counts the pages along its lanes, one, two or
// four words to a lane, without a barrier. Longer bitmaps take a scan over all
// threads.
constexpr int32_t kScannedWords = 128;  // four per lane

// The emitters write the page of ascending rank `at` to out[count - 1 - at].

// Writes the pages of one bitmap word, ranks `at`.. on, and returns the next rank.
__device__ __forceinline__ int32_t emit_word(uint32_t word, int32_t first,
                                             int32_t* __restrict__ out,
                                             int32_t at, int32_t count) {
#pragma unroll 1
  for (uint32_t b = word; b != 0u; b &= b - 1u) {
    out[count - 1 - at++] = first + __ffs(b) - 1;
  }
  return at;
}

// Up to 32 * kHeld words: every warp holds words l, l + 32, .. in lane l and
// scans them; then every thread writes a share of a word.
template <int32_t kHeld>
__device__ __forceinline__ void emit_scanned_bitmap(
    const uint32_t* __restrict__ bits, int32_t words, int32_t* __restrict__ out,
    int32_t count) {
  constexpr int32_t kWidth = 4 * kHeld;       // bits a thread takes
  constexpr int32_t kShare = 32 / kWidth;     // threads to a word
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t index = tid / kShare;         // the thread's word
  const int32_t shift = (tid % kShare) * kWidth;
  uint32_t word = 0u;
  int32_t at = 0;
  int32_t total = 0;  // pages in front of the lane words handled so far
#pragma unroll
  for (int32_t r = 0; r < kHeld; ++r) {
    const int32_t l = lane + 32 * r;
    const uint32_t own = l < words ? bits[l] : 0u;
    const int32_t pages = __popc(own);
    int32_t sum = pages;  // pages in the words of this round up to this one
#pragma unroll
    for (int32_t d = 1; d < 32; d <<= 1) {
      const int32_t left = __shfl_up_sync(0xFFFFFFFFu, sum, d);
      if (lane >= d) sum += left;
    }
    const uint32_t theirs = __shfl_sync(0xFFFFFFFFu, own, index & 31);
    const int32_t front = __shfl_sync(0xFFFFFFFFu, sum - pages, index & 31);
    if (index / 32 == r) {
      word = theirs;
      at = total + front;
    }
    total += __shfl_sync(0xFFFFFFFFu, sum, 31);
  }
  const int32_t first = index << 5;
  at += __popc(word & ((1u << shift) - 1u));
#pragma unroll 1
  for (uint32_t b = word & ((0xFFFFFFFFu >> (32 - kWidth)) << shift); b != 0u; b &= b - 1u) {
    out[count - 1 - at++] = first + __ffs(b) - 1;
  }
#pragma unroll 1
  for (int32_t i = total + tid; i < count; i += 256) out[count - 1 - i] = -1;
}

__device__ __forceinline__ void emit_long_bitmap(
    const uint32_t* __restrict__ bits, int32_t words, int32_t* __restrict__ out,
    int32_t count, uint32_t* __restrict__ s_warp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  // Every thread takes a run of words; a scan places its pages.
  const int32_t span = (words + 255) >> 8;
  const int32_t begin = min(tid * span, words);
  const int32_t end = min(begin + span, words);
  uint32_t own = 0u;
#pragma unroll 1
  for (int32_t i = begin; i < end; ++i) own += __popc(bits[i]);
  uint32_t sum = own;
#pragma unroll
  for (int32_t d = 1; d < 32; d <<= 1) {
    const uint32_t left = __shfl_up_sync(0xFFFFFFFFu, sum, d);
    if (lane >= d) sum += left;
  }
  if (lane == 31) s_warp[warp] = sum;
  __syncthreads();
  int32_t at = static_cast<int32_t>(sum - own);
  int32_t total = 0;
#pragma unroll
  for (int32_t v = 0; v < 8; ++v) {
    const int32_t n = static_cast<int32_t>(s_warp[v]);
    if (v < warp) at += n;
    total += n;
  }
#pragma unroll 1
  for (int32_t i = begin; i < end; ++i) at = emit_word(bits[i], i << 5, out, at, count);
  for (int32_t i = total + tid; i < count; i += 256) out[count - 1 - i] = -1;
}

// Writes the at most `count` marked pages to the `count` entries of `out`, in
// descending order to the last entries, with -1 in the entries in front. The 256
// threads of the block call this together, after a barrier behind the marks.
__device__ __forceinline__ void emit_marked_pages(
    const uint32_t* __restrict__ bits, int32_t words, int32_t* __restrict__ out,
    int32_t count, uint32_t* __restrict__ s_warp) {
  if (words <= 32) {
    emit_scanned_bitmap<1>(bits, words, out, count);
  } else if (words <= 64) {
    emit_scanned_bitmap<2>(bits, words, out, count);
  } else if (words <= kScannedWords) {
    emit_scanned_bitmap<4>(bits, words, out, count);
  } else {
    emit_long_bitmap(bits, words, out, count, s_warp);
  }
}

}  // namespace onecat::qsa_order

// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Bit-Exact blk_max-Pruned Local Per-Rank
// 2-Pass FP16 Radix Top-512 (512-Thread, up to 32,768 blocks = 262,144 local
// scores = 1M context @ DCP=4, <= 32.1 KiB SMEM, lmem == 0 on SM70).
//
// Proof of 100% bit-exactness:
//   Let M_b = max_{j=0..7} score[b*8+j] (with +inf preserved and out-of-range
//   masked to -inf) and T = topk-th largest valid M_b. At least `topk` distinct
//   blocks have M_b >= T, each holding >= 1 token with score >= T, so the true
//   topk-th token score satisfies pivot_tok >= T. Any block with M_b < T has
//   all 8 tokens < T <= pivot_tok and cannot appear in Top-K. Pathological
//   all-ties (> 4,096 surviving blocks) fall back in-kernel to exact streaming.
#pragma once

namespace {

__global__ __launch_bounds__(512, 1) void mla_index_topk_local_pruned_kernel(
    const __half* __restrict__ scores_fp16,
    const __half* __restrict__ blk_max_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t blk_max_stride, int32_t max_owned_blocks, int32_t page_size_comp,
    int32_t ratio, int32_t topk) {
  constexpr int kThreads = 512;
  constexpr int kThreadShift = 9;
  constexpr int kWarps = 16;
  constexpr int kMaxRegIters = 8;   // 8 * 512 * 8 = 32,768 blocks (1M @ DCP=4)
  constexpr int kMaxSurvBlks = 4096;  // 4,096 blocks = 32,768 tokens (8 u4/thr)
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;

  __shared__ uint32_t s_whist[kWarps][256];  // 16,384 B
  __shared__ int32_t s_surv_blk[kMaxSurvBlks];  // 16,384 B
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t pos = __ldg(positions + row);
  const int32_t vis_limit = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;

  const int32_t per_blk = page_size_comp;
  const bool pb_pow2 = ((per_blk & (per_blk - 1)) == 0);
  const int32_t pb_shift = pb_pow2 ? idx_topk_pow2_shift(per_blk) : -1;
  const int32_t pb_mask = per_blk - 1;
  const int32_t n_local =
      (seq >= 0) ? min(__ldg(owned_counts + seq) * per_blk, score_stride) : 0;

  const __half* const s_row =
      scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const __half* const bm_row =
      blk_max_fp16 + static_cast<int64_t>(row) * blk_max_stride;
  const int32_t* const seq_olb =
      (seq >= 0) ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks)
                 : nullptr;
  int32_t* const out_id =
      (out_topk_i32 != nullptr)
          ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
          : nullptr;
  uint64_t* const out_pair =
      (out_pairs_u64 != nullptr)
          ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
          : nullptr;

  if (tid == 0) {
    int32_t nv = 0;
    if (seq >= 0 && vis_limit > 0 && n_local > 0) {
      const int32_t max_blk =
          (pb_shift >= 0) ? ((n_local + pb_mask) >> pb_shift)
                          : ((n_local + per_blk - 1) / per_blk);
      int32_t lo = 0, hi = max_blk;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (__ldg(seq_olb + mid) * per_blk < vis_limit) lo = mid + 1;
        else hi = mid;
      }
      if (lo > 0) {
        const int32_t last = lo - 1;
        const int32_t lb_last = __ldg(seq_olb + last);
        nv = min(n_local,
                 last * per_blk + min(per_blk, vis_limit - lb_last * per_blk));
      }
    }
    s_state[3] = static_cast<uint32_t>(nv);
  }
  __syncthreads();

  const int32_t n_scan = static_cast<int32_t>(s_state[3]);
  const int32_t n_blks = min((n_scan + 7) >> 3, blk_max_stride);
  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);
  const bool bm_vec_ok = ((reinterpret_cast<uintptr_t>(bm_row) & 15u) == 0u);
  const uint4* const s_vec = reinterpret_cast<const uint4*>(s_row);
  const uint4* const bm_vec = reinterpret_cast<const uint4*>(bm_row);

  auto emit_item = [&](uint32_t dst_p, int32_t gid, uint32_t key) {
    if (out_id != nullptr) out_id[dst_p] = gid;
    if (out_pair != nullptr) {
      out_pair[dst_p] = (gid >= 0)
                            ? ((static_cast<uint64_t>(key) << 32) |
                               static_cast<uint32_t>(gid))
                            : 0ull;
    }
  };

  auto radix_reduce_pass = [&](uint32_t rem_in, uint32_t& out_bin,
                               uint32_t& out_rem, uint32_t& out_total) {
    uint32_t b = 0u, val = 0u, inc = 0u;
    if (warp < 8) {
      b = 255u - static_cast<uint32_t>(tid);
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val += s_whist[w][b];
      inc = val;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
      }
      if (lane == 31) s_warp_counts[warp] = inc;
      if (tid == 0) {
        s_state[0] = 0u;
        s_state[1] = rem_in;
        s_state[2] = 0u;
      }
    }
    __syncthreads();
    if (warp == 0) {
      uint32_t wc = (lane < 8) ? s_warp_counts[lane] : 0u;
      uint32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
        if (lane >= off) winc += n;
      }
      if (lane < 8) s_warp_counts[lane] = winc - wc;
      if (lane == 7) s_state[2] = winc;
    }
    __syncthreads();
    out_total = s_state[2];
    if (warp < 8) {
      const uint32_t tot_inc = inc + s_warp_counts[warp];
      const uint32_t tot_exc = tot_inc - val;
      if (tot_exc < rem_in && tot_inc >= rem_in) {
        s_state[0] = b;
        s_state[1] = rem_in - tot_exc;
      }
    }
    __syncthreads();
    out_bin = s_state[0];
    out_rem = s_state[1];
  };

  auto warp_hist_u16 = [&](uint32_t raw, uint32_t prefix, uint32_t prefix_mask,
                           int shift) {
    if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
      const uint32_t key =
          (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
      if (key != 0u && (key & prefix_mask) == prefix) {
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t peers = __match_any_sync(__activemask(), bin);
        if (lane == (__ffs(peers) - 1)) {
          atomicAdd(&s_whist[warp][bin], static_cast<uint32_t>(__popc(peers)));
        }
      }
    }
  };

  auto hist_u4 = [&](uint4 v, uint32_t prefix, uint32_t prefix_mask,
                     int shift) {
    if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                    v.z == kNegInf2 && v.w == kNegInf2)) {
      return;
    }
    warp_hist_u16(v.x & 0xFFFFu, prefix, prefix_mask, shift);
    warp_hist_u16(v.x >> 16, prefix, prefix_mask, shift);
    warp_hist_u16(v.y & 0xFFFFu, prefix, prefix_mask, shift);
    warp_hist_u16(v.y >> 16, prefix, prefix_mask, shift);
    warp_hist_u16(v.z & 0xFFFFu, prefix, prefix_mask, shift);
    warp_hist_u16(v.z >> 16, prefix, prefix_mask, shift);
    warp_hist_u16(v.w & 0xFFFFu, prefix, prefix_mask, shift);
    warp_hist_u16(v.w >> 16, prefix, prefix_mask, shift);
  };

  // Stage 1: Load blk_max_fp16 into reg_v[0..7], find exact topk-th block-max
  // threshold `pivot_blk`, and compact surviving block indices into s_surv_blk.
  uint4 reg_v[kMaxRegIters];
  const int32_t n_bm_u4 = n_blks >> 3;
  const int32_t n_bm_u4_ceil = (n_blks + 7) >> 3;
  const int32_t n_bm_iters = (n_bm_u4_ceil + kThreads - 1) >> kThreadShift;
  const bool bm_fits_reg = (n_bm_iters <= kMaxRegIters);

  // Runtime fast-path: skip Stage 1 blk_max pruning when active local length
  // is small (<= 16,384, i.e. <= 2,048 blocks, <= 4 u4/thr), keeping bit-exact
  // results without reading blk_max or running 2 extra radix passes.
  const bool direct_reg = (n_scan <= 16384 && n_vec_ceil <= kMaxSurvBlks);
  int32_t surv_cnt = kMaxSurvBlks + 1;
  if (direct_reg) {
    surv_cnt = n_vec_ceil;
  } else if (bm_fits_reg && n_blks == n_vec_ceil) {
#pragma unroll
    for (int it = 0; it < kMaxRegIters; ++it) {
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      if (it < n_bm_iters) {
        const int32_t b8 = (it << kThreadShift) + tid;
        if (b8 < n_bm_u4_ceil) {
          const int32_t lim = min(8, n_blks - (b8 << 3));
          if (lim > 0) {
            if (bm_vec_ok && b8 < n_bm_u4) {
              v = idx_mask_tail_u4(__ldg(bm_vec + b8), lim);
            } else {
              v = idx_load_partial_u4(bm_row, b8 << 3, lim);
            }
          }
        }
      }
      reg_v[it] = v;
    }

    uint32_t bm_prefix = 0u;
    uint32_t bm_mask = 0u;
    uint32_t bm_rem = static_cast<uint32_t>(topk);
    bool take_all_blks = (n_blks <= topk);

    for (int shift = 8; !take_all_blks && shift >= 0; shift -= 8) {
#pragma unroll
      for (int i = tid; i < kWarps * 256; i += kThreads) {
        s_whist[i >> 8][i & 255] = 0u;
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        if (it < n_bm_iters) hist_u4(reg_v[it], bm_prefix, bm_mask, shift);
      }
      __syncthreads();

      uint32_t sel_bin = 0u, next_rem = bm_rem, tot_valid = 0u;
      radix_reduce_pass(bm_rem, sel_bin, next_rem, tot_valid);
      if (shift == 8 && tot_valid <= static_cast<uint32_t>(topk)) {
        take_all_blks = true;
        break;
      }
      bm_prefix |= (sel_bin << shift);
      bm_mask |= (0xFFu << shift);
      bm_rem = next_rem;
    }

    const uint32_t pivot_blk = bm_prefix;
    uint64_t surv_mask = 0ull;
    auto check_bm = [&](uint32_t raw, int bit) {
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key =
            (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u && (take_all_blks || key >= pivot_blk)) {
          surv_mask |= (1ull << bit);
        }
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxRegIters; ++it) {
      if (it < n_bm_iters) {
        const uint4 v = reg_v[it];
        const int b0 = it * 8;
        check_bm(v.x & 0xFFFFu, b0 + 0); check_bm(v.x >> 16, b0 + 1);
        check_bm(v.y & 0xFFFFu, b0 + 2); check_bm(v.y >> 16, b0 + 3);
        check_bm(v.z & 0xFFFFu, b0 + 4); check_bm(v.z >> 16, b0 + 5);
        check_bm(v.w & 0xFFFFu, b0 + 6); check_bm(v.w >> 16, b0 + 7);
      }
    }

    if (tid == 0) s_state[2] = 0u;
    __syncthreads();

    const uint32_t my_s = static_cast<uint32_t>(__popcll(surv_mask));
    uint32_t s_inc = my_s;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, s_inc, off);
      if (lane >= off) s_inc += n;
    }
    uint32_t s_wb = 0u;
    if (lane == 31 && s_inc > 0u) s_wb = atomicAdd(&s_state[2], s_inc);
    s_wb = __shfl_sync(0xFFFFFFFFu, s_wb, 31);
    uint32_t s_pos = s_wb + (s_inc - my_s);

    if (surv_mask != 0ull && s_pos < static_cast<uint32_t>(kMaxSurvBlks)) {
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        uint32_t m8 = static_cast<uint32_t>((surv_mask >> (it * 8)) & 0xFFull);
        if (m8 == 0u) continue;
        const int32_t b8 = (it << kThreadShift) + tid;
        while (m8 != 0u && s_pos < static_cast<uint32_t>(kMaxSurvBlks)) {
          const int sub = __ffs(m8) - 1;
          m8 &= (m8 - 1u);
          s_surv_blk[s_pos++] = (b8 << 3) + sub;
        }
      }
    }
    __syncthreads();
    surv_cnt = static_cast<int32_t>(s_state[2]);
  }

  // Stage 2: Exact Top-K on surviving blocks in registers (<= 4,096 blocks =
  // 32,768 tokens), or exact streaming fallback if pathological all-ties.
  const bool pruned_reg = (surv_cnt <= kMaxSurvBlks);
  int32_t reg_blk[kMaxRegIters];
  const int32_t n_s_iters =
      pruned_reg ? ((surv_cnt + kThreads - 1) >> kThreadShift) : 0;
  if (pruned_reg) {
#pragma unroll
    for (int it = 0; it < kMaxRegIters; ++it) {
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      int32_t b = -1;
      if (it < n_s_iters) {
        const int32_t idx = (it << kThreadShift) + tid;
        if (idx < surv_cnt) {
          b = direct_reg ? idx : s_surv_blk[idx];
          const int32_t lim = min(8, n_scan - (b << 3));
          if (lim > 0) {
            if (vec_ok && b < n_vec) {
              v = idx_mask_tail_u4(__ldg(s_vec + b), lim);
            } else {
              v = idx_load_partial_u4(s_row, b << 3, lim);
            }
          }
        }
      }
      reg_v[it] = v;
      reg_blk[it] = b;
    }
  }

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all_valid = (n_scan <= topk);

  for (int shift = 8; !take_all_valid && shift >= 0; shift -= 8) {
#pragma unroll
    for (int i = tid; i < kWarps * 256; i += kThreads) {
      s_whist[i >> 8][i & 255] = 0u;
    }
    __syncthreads();

    if (pruned_reg) {
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        if (it < n_s_iters) hist_u4(reg_v[it], prefix, prefix_mask, shift);
      }
    } else if (vec_ok) {
      for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
        const int32_t vi = base + tid;
        uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
        if (vi < n_vec_ceil) {
          const int32_t lim = min(8, n_scan - (vi << 3));
          if (lim > 0) {
            if (vi < n_vec) v = idx_mask_tail_u4(__ldg(s_vec + vi), lim);
            else v = idx_load_partial_u4(s_row, vi << 3, lim);
          }
        }
        hist_u4(v, prefix, prefix_mask, shift);
      }
    } else {
      for (int32_t base = 0; base < n_scan; base += kThreads) {
        const int32_t col = base + tid;
        const uint32_t raw =
            (col < n_scan)
                ? static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)))
                : 0xFC00u;
        warp_hist_u16(raw, prefix, prefix_mask, shift);
      }
    }
    __syncthreads();

    uint32_t sel_bin = 0u, next_rem = rem, tot_valid = 0u;
    radix_reduce_pass(rem, sel_bin, next_rem, tot_valid);
    if (shift == 8 && tot_valid <= static_cast<uint32_t>(topk)) {
      take_all_valid = true;
      break;
    }
    prefix |= (sel_bin << shift);
    prefix_mask |= (0xFFu << shift);
    rem = next_rem;
  }

  const uint32_t pivot = prefix;
  const uint32_t gt_total = take_all_valid
                                ? static_cast<uint32_t>(topk)
                                : (static_cast<uint32_t>(topk) - rem);
  const uint32_t eq_need = take_all_valid ? 0u : rem;
  if (tid == 0) {
    s_state[2] = 0u;
    s_state[3] = 0u;
  }
  __syncthreads();

  if (pruned_reg) {
    uint64_t gt_m = 0ull, eq_m = 0ull;
    auto check_raw = [&](uint32_t raw, int bit) {
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key =
            (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u) {
          if (take_all_valid || key > pivot) gt_m |= (1ull << bit);
          else if (key == pivot) eq_m |= (1ull << bit);
        }
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxRegIters; ++it) {
      if (it < n_s_iters) {
        const uint4 v = reg_v[it];
        const int b0 = it * 8;
        check_raw(v.x & 0xFFFFu, b0 + 0); check_raw(v.x >> 16, b0 + 1);
        check_raw(v.y & 0xFFFFu, b0 + 2); check_raw(v.y >> 16, b0 + 3);
        check_raw(v.z & 0xFFFFu, b0 + 4); check_raw(v.z >> 16, b0 + 5);
        check_raw(v.w & 0xFFFFu, b0 + 6); check_raw(v.w >> 16, b0 + 7);
      }
    }

    const uint32_t my_gt = static_cast<uint32_t>(__popcll(gt_m));
    uint32_t gt_inc = my_gt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, gt_inc, off);
      if (lane >= off) gt_inc += n;
    }
    uint32_t gt_wb = 0u;
    if (lane == 31 && gt_inc > 0u) gt_wb = atomicAdd(&s_state[2], gt_inc);
    gt_wb = __shfl_sync(0xFFFFFFFFu, gt_wb, 31);
    const uint32_t gt_pos = gt_wb + (gt_inc - my_gt);

    const uint32_t my_eq = static_cast<uint32_t>(__popcll(eq_m));
    uint32_t eq_inc = my_eq;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, eq_inc, off);
      if (lane >= off) eq_inc += n;
    }
    uint32_t eq_wb = 0u;
    if (lane == 31 && eq_inc > 0u) eq_wb = atomicAdd(&s_state[3], eq_inc);
    eq_wb = __shfl_sync(0xFFFFFFFFu, eq_wb, 31);
    const uint32_t eq_pos = eq_wb + (eq_inc - my_eq);

    auto emit_mask = [&](uint64_t mask, uint32_t pos_dst, uint32_t base_dst,
                         uint32_t lim) {
      if (mask == 0ull || pos_dst >= lim) return;
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        uint32_t m8 = static_cast<uint32_t>((mask >> (it * 8)) & 0xFFull);
        if (m8 == 0u) continue;
        const uint4 v = reg_v[it];
        const int32_t b = reg_blk[it];
        while (m8 != 0u && pos_dst < lim) {
          const int sub = __ffs(m8) - 1;
          m8 &= (m8 - 1u);
          const uint32_t word =
              (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
          const uint32_t raw = (sub & 1) ? (word >> 16) : (word & 0xFFFFu);
          const uint32_t key =
              (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
          const int32_t col = (b << 3) + sub;
          const int32_t loc_blk =
              (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
          const int32_t off = (pb_shift >= 0)
                                  ? (col & pb_mask)
                                  : (col - loc_blk * per_blk);
          const int32_t gid = __ldg(seq_olb + loc_blk) * per_blk + off;
          emit_item(base_dst + pos_dst, gid, key);
          ++pos_dst;
        }
      }
    };
    emit_mask(gt_m, gt_pos, 0u, gt_total);
    emit_mask(eq_m, eq_pos, gt_total, eq_need);
  } else {
    auto emit_warp = [&](bool flag, uint32_t& ctr, uint32_t base_dst,
                         uint32_t lim, int32_t gid, uint32_t key) {
      const uint32_t b = __ballot_sync(0xFFFFFFFFu, flag);
      if (b == 0u) return;
      uint32_t bp = 0u;
      if (lane == 0) bp = atomicAdd(&ctr, __popc(b));
      bp = __shfl_sync(0xFFFFFFFFu, bp, 0);
      if (flag) {
        const uint32_t p = bp + __popc(b & ((1u << lane) - 1u));
        if (p < lim) emit_item(base_dst + p, gid, key);
      }
    };
    auto emit_checked = [&](uint32_t raw, int32_t col) {
      bool is_gt = false, is_eq = false;
      uint32_t key = 0u;
      int32_t gid = -1;
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u && (take_all_valid || key >= pivot)) {
          const int32_t loc_blk =
              (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
          const int32_t off = (pb_shift >= 0)
                                  ? (col & pb_mask)
                                  : (col - loc_blk * per_blk);
          gid = __ldg(seq_olb + loc_blk) * per_blk + off;
          if (gid >= 0 && gid < vis_limit) {
            is_gt = (take_all_valid || key > pivot);
            is_eq = !is_gt;
          }
        }
      }
      emit_warp(is_gt, s_state[2], 0u, gt_total, gid, key);
      emit_warp(is_eq, s_state[3], gt_total, eq_need, gid, key);
    };
    for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
      const int32_t vi = base + tid;
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      if (vi < n_vec_ceil) {
        const int32_t lim = min(8, n_scan - (vi << 3));
        if (lim > 0) {
          if (vec_ok && vi < n_vec) v = idx_mask_tail_u4(__ldg(s_vec + vi), lim);
          else v = idx_load_partial_u4(s_row, vi << 3, lim);
        }
      }
      if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                      v.z == kNegInf2 && v.w == kNegInf2)) {
        continue;
      }
      const int32_t c0 = vi << 3;
      emit_checked(v.x & 0xFFFFu, c0 + 0); emit_checked(v.x >> 16, c0 + 1);
      emit_checked(v.y & 0xFFFFu, c0 + 2); emit_checked(v.y >> 16, c0 + 3);
      emit_checked(v.z & 0xFFFFu, c0 + 4); emit_checked(v.z >> 16, c0 + 5);
      emit_checked(v.w & 0xFFFFu, c0 + 6); emit_checked(v.w >> 16, c0 + 7);
    }
  }
  __syncthreads();

  const uint32_t written = min(s_state[2], gt_total) + min(s_state[3], eq_need);
  for (uint32_t p = written + static_cast<uint32_t>(tid);
       p < static_cast<uint32_t>(topk); p += kThreads) {
    emit_item(p, -1, 0u);
  }
}

}  // namespace

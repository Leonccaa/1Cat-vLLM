// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.3.0 — L2 Attention: Prefill Raw-10-Bit + 6-Bit Local & Merge
// Top-K Helpers and Kernels (arch-neutral csrc/core, lmem == 0).
// Included from mla_indexer_topk.cu.

namespace {

// ============================================================================
// 2b. Prefill Raw-10-Bit + 6-Bit Helpers & Kernels (num_rows > 32, 0B spill):
//     Mode A, elem_group_size == 1, topk <= 2048, 16B-aligned stride%8 == 0.
// ============================================================================

template <int kLanes = 32>
__device__ __forceinline__ uint32_t idx_wscan(uint32_t v, int lane) {
#pragma unroll
  for (int o = 1; o < kLanes; o <<= 1) { const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, o); if (lane >= o) v += n; }
  return v;
}

__device__ __forceinline__ void idx_sel64_1w(const uint32_t* __restrict__ h6, uint32_t p10o, uint32_t rem6, int warp, int lane, uint32_t* __restrict__ st) {
  if (warp == 0) {
    const uint32_t bh = 63u - lane, vh = h6[bh], ih = idx_wscan(vh, lane);
    if (ih - vh < rem6 && ih >= rem6) { st[0] = (p10o << 6) | bh; st[1] = rem6 - (ih - vh); }
    const uint32_t acc = __shfl_sync(0xFFFFFFFFu, ih, 31);
    if (acc < rem6) {
      const uint32_t bl = 31u - lane, vl = h6[bl], il = idx_wscan(vl, lane);
      if (acc + il - vl < rem6 && acc + il >= rem6) { st[0] = (p10o << 6) | bl; st[1] = rem6 - (acc + il - vl); }
    }
  }
  __syncthreads();
}

template <int kT>
__device__ __forceinline__ void idx_h10_sel(uint32_t c0, uint32_t c1, uint32_t br0, uint32_t br1, uint32_t tgt, int warp, int lane, uint32_t* sw, uint32_t* st) {
  constexpr int kW = kT >> 5;
  const uint32_t val = (kT == 512) ? (c0 + c1) : c0, inc = idx_wscan(val, lane);
  if (lane == 31) sw[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wc = (lane < kW) ? sw[lane] : 0u, wi = idx_wscan<kW>(wc, lane);
    if (lane < kW) sw[lane] = wi - wc;
    if (lane == kW - 1) st[2] = wi;
  }
  __syncthreads();
  const uint32_t ti = inc + sw[warp], te = ti - val;
  if (st[2] > tgt && te < tgt && ti >= tgt) {
    if (kT == 1024 || te + c0 >= tgt) { st[0] = br0; st[1] = tgt - te; st[3] = c0; }
    else { st[0] = br1; st[1] = tgt - (te + c0); st[3] = c1; }
  }
  __syncthreads();
}

template <int kT>
__device__ __forceinline__ void idx_wtot_pair(uint32_t gc, uint32_t ec, int warp, int lane, uint32_t* swg, uint32_t* swe, uint32_t* stg, uint32_t* ste) {
  constexpr int kW = kT >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { gc += __shfl_xor_sync(0xFFFFFFFFu, gc, o); ec += __shfl_xor_sync(0xFFFFFFFFu, ec, o); }
  if (lane == 0) { swg[warp] = gc; swe[warp] = ec; }
  __syncthreads();
  if (warp == 0) {
    const uint32_t wg = (lane < kW) ? swg[lane] : 0u, we = (lane < kW) ? swe[lane] : 0u;
    const uint32_t ig = idx_wscan<kW>(wg, lane), ie = idx_wscan<kW>(we, lane);
    if (lane < kW) { swg[lane] = ig - wg; swe[lane] = ie - we; }
    if (lane == kW - 1) { *stg = ig; *ste = ie; }
  }
  __syncthreads();
}

__device__ __forceinline__ void idx_emit_u4_m(uint4 v, uint32_t m8, uint32_t p, uint32_t base, uint32_t lim, int32_t col0, const int32_t* solb, int32_t psc, int32_t psh, int32_t pmk, uint64_t* sout) {
  while (m8 && p < lim) {
    const int sub = __ffs(m8) - 1; m8 &= (m8 - 1u);
    const uint32_t w = (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
    const uint32_t r = (sub & 1) ? (w >> 16) : (w & 0xFFFFu), k = (r ^ ((r & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
    sout[base + (p++)] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(idx_resolve_local_gid(col0 + sub, 0, solb, psc, psh, pmk, false));
  }
}

template <int kT>
__device__ __forceinline__ void idx_flush_smem(const uint64_t* __restrict__ sout, int32_t* __restrict__ oi0, uint64_t* __restrict__ op0, int32_t row, uint32_t wr, uint32_t tgt, int tid) {
  __syncthreads();
  const int64_t roff = static_cast<int64_t>(row) * static_cast<int64_t>(tgt);
  if (op0) {
    uint64_t* op = op0 + roff;
    if (((reinterpret_cast<uintptr_t>(op) & 15u) == 0u) && ((tgt & 1u) == 0u)) {
      for (uint32_t p2 = tid; p2 < (tgt >> 1); p2 += kT)
        reinterpret_cast<ulonglong2*>(op)[p2] = make_ulonglong2(((p2 << 1) < wr) ? sout[p2 << 1] : 0ull, (((p2 << 1) + 1u) < wr) ? sout[(p2 << 1) + 1u] : 0ull);
    } else for (uint32_t p = tid; p < tgt; p += kT) op[p] = (p < wr) ? sout[p] : 0ull;
  }
  if (oi0) {
    int32_t* oi = oi0 + roff;
    if (((reinterpret_cast<uintptr_t>(oi) & 15u) == 0u) && ((tgt & 3u) == 0u)) {
      for (uint32_t p4 = tid; p4 < (tgt >> 2); p4 += kT) {
        const uint32_t i0 = p4 << 2;
        reinterpret_cast<int4*>(oi)[p4] = make_int4(
            (i0 + 0u < wr) ? static_cast<int32_t>(sout[i0 + 0u] & 0xFFFFFFFFu) : -1, (i0 + 1u < wr) ? static_cast<int32_t>(sout[i0 + 1u] & 0xFFFFFFFFu) : -1,
            (i0 + 2u < wr) ? static_cast<int32_t>(sout[i0 + 2u] & 0xFFFFFFFFu) : -1, (i0 + 3u < wr) ? static_cast<int32_t>(sout[i0 + 3u] & 0xFFFFFFFFu) : -1);
      }
    } else for (uint32_t p = tid; p < tgt; p += kT) oi[p] = (p < wr) ? static_cast<int32_t>(sout[p] & 0xFFFFFFFFu) : -1;
  }
}

template <int kT, int kMaxReg>
__device__ __forceinline__ void idx_local_raw10_pf_body(
    const __half* __restrict__ scores_fp16, const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb, const int32_t* __restrict__ owned_counts, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride, int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio, int32_t topk) {
  constexpr int kW = kT >> 5;
  constexpr uint32_t kNI2 = 0xFC00FC00u;
  __shared__ union { uint32_t h10[4][1024]; uint64_t out_p[2048]; } s_mem;
  __shared__ uint32_t s_h6[64], s_wgt[kW], s_weq[kW], s_st[4];
  __shared__ int32_t s_meta[6];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    const int32_t seq = __ldg(token_to_seq + row), pos = __ldg(positions + row), vlim = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
    const int32_t psh = ((page_size_comp & (page_size_comp - 1)) == 0) ? idx_topk_pow2_shift(page_size_comp) : -1;
    const int32_t nloc = (seq >= 0) ? min(__ldg(owned_counts + seq) * page_size_comp, score_stride) : 0;
    const int32_t* solb = (seq >= 0) ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks) : nullptr;
    const int32_t ns = idx_compute_n_scan_mode_a(seq, vlim, nloc, solb, page_size_comp, psh, page_size_comp - 1);
    s_meta[0] = ns; s_meta[1] = vlim; s_meta[2] = seq; s_meta[3] = psh; s_meta[4] = page_size_comp - 1; s_meta[5] = (((ns + 7) >> 3) + kW - 1) / kW;
  }
  __syncthreads();
  const uint32_t target = static_cast<uint32_t>(topk);
  const int32_t n_scan = s_meta[0], n_vec = n_scan >> 3, n_vc = (n_scan + 7) >> 3;
  auto load_v = [&](const uint4* sv, int32_t vi, int32_t lim) -> uint4 {
    if (vi >= lim) return make_uint4(kNI2, kNI2, kNI2, kNI2);
    const uint4 v = __ldg(sv + vi);
    return (vi < n_vec) ? v : idx_mask_tail_u4(v, n_scan - (vi << 3));
  };
  if (n_scan <= topk) {  // Zero-histogram fast-path (n_vc <= 256 <= kT): 1 vector load/thread.
    uint4 v = make_uint4(kNI2, kNI2, kNI2, kNI2);
    uint32_t m8 = 0u;
    if (tid < n_vc) {
      v = load_v(reinterpret_cast<const uint4*>(scores_fp16 + static_cast<int64_t>(row) * score_stride), tid, n_vc);
      auto ok = [&](uint32_t r, uint32_t b) { if ((r & 0x7FFFu) <= 0x7C00u && r != 0xFC00u) m8 |= (1u << b); };
      ok(v.x & 0xFFFFu, 0u); ok(v.x >> 16, 1u); ok(v.y & 0xFFFFu, 2u); ok(v.y >> 16, 3u); ok(v.z & 0xFFFFu, 4u); ok(v.z >> 16, 5u); ok(v.w & 0xFFFFu, 6u); ok(v.w >> 16, 7u);
    }
    const uint32_t pos = idx_cta_scan_u32<kT>(__popc(m8), warp, lane, s_wgt, &s_st[2]);
    if (m8) idx_emit_u4_m(v, m8, pos, 0u, target, tid << 3, owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks, page_size_comp, s_meta[3], s_meta[4], s_mem.out_p);
    idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row, min(s_st[2], target), target, tid);
    return;
  }
  auto add_p1_v = [&](uint32_t* mh, uint4 v) {
    auto aw = [&](uint32_t w) {
      const uint32_t r0 = w & 0xFFFFu, r1 = w >> 16;
      if (__builtin_expect(((r0 & 0x7C00u) != 0x7C00u) && ((r1 & 0x7C00u) != 0x7C00u), 1)) { atomicAdd(&mh[r0 >> 6], 1u); atomicAdd(&mh[r1 >> 6], 1u); }
      else { if ((r0 & 0x7FFFu) <= 0x7C00u && r0 != 0xFC00u) atomicAdd(&mh[r0 >> 6], 1u); if ((r1 & 0x7FFFu) <= 0x7C00u && r1 != 0xFC00u) atomicAdd(&mh[r1 >> 6], 1u); }
    };
    aw(v.x); aw(v.y); aw(v.z); aw(v.w);
  };
  auto add_p2_v = [&](uint4 v, uint32_t rp10, bool negp) {
    auto a6 = [&](uint32_t r) { if ((r >> 6) == rp10 && (rp10 != 0x1F0u || r == 0x7C00u)) atomicAdd(&s_h6[negp ? ((~r) & 63u) : (r & 63u)], 1u); };
    a6(v.x & 0xFFFFu); a6(v.x >> 16); a6(v.y & 0xFFFFu); a6(v.y >> 16); a6(v.z & 0xFFFFu); a6(v.z >> 16); a6(v.w & 0xFFFFu); a6(v.w >> 16);
  };
  auto select_r10 = [&]() {
    auto lrb = [&](uint32_t idx, uint32_t& br) -> uint32_t {
      if (idx > 992u) { br = 0x3FFu; return 0u; }
      br = (idx <= 496u) ? (0x1F0u - idx) : (0x200u + (idx - 497u));
      return s_mem.h10[0][br] + s_mem.h10[1][br] + s_mem.h10[2][br] + s_mem.h10[3][br];
    };
    uint32_t br0 = 0u, br1 = 0u;
    const uint32_t c0 = lrb((kT == 512) ? (tid << 1) : tid, br0), c1 = (kT == 512) ? lrb((tid << 1) + 1u, br1) : 0u;
    idx_h10_sel<kT>(c0, c1, br0, br1, target, warp, lane, s_wgt, s_st);
  };
  for (int i = tid; i < 1024; i += kT) reinterpret_cast<uint4*>(s_mem.h10)[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 64) s_h6[tid] = 0u;
  if (tid < 4) s_st[tid] = 0u;
  if (n_vc > kMaxReg * kT) {  // Early-return streaming fallback (> 32K/40K keys).
    __syncthreads();
    const __half* sr = scores_fp16 + static_cast<int64_t>(row) * score_stride;
    const uint4* sv = reinterpret_cast<const uint4*>(sr);
    for (int32_t vi = tid; vi < n_vc; vi += kT) add_p1_v(s_mem.h10[warp & 3], load_v(sv, vi, n_vc));
    __syncthreads(); select_r10();
    const bool ta = (s_st[2] <= target);
    uint32_t piv = 0u, gtot = target, eneed = 0u;
    if (!ta) {
      const uint32_t rp10 = s_st[0], r6 = s_st[1], p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
      for (int32_t vi = tid; vi < n_vc; vi += kT) add_p2_v(load_v(sv, vi, n_vc), rp10, rp10 >= 0x200u);
      __syncthreads(); idx_sel64_1w(s_h6, p10o, r6, warp, lane, s_st);
      piv = s_st[0]; eneed = s_st[1]; gtot = target - eneed;
    }
    int32_t* oi = out_topk_i32 ? (out_topk_i32 + static_cast<int64_t>(row) * topk) : nullptr;
    uint64_t* op = out_pairs_u64 ? (out_pairs_u64 + static_cast<int64_t>(row) * topk) : nullptr;
    const int32_t* solb = (s_meta[2] >= 0) ? (owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks) : nullptr;
    uint32_t gd = 0u, ed = 0u;
    idx_emit_streaming_local<kT>(sr, sv, solb, nullptr, oi, op, s_mem.h10[0], s_st, n_scan, n_vec, n_vc, s_meta[1], page_size_comp, s_meta[3], s_meta[4], false, true, ta, piv, gtot, eneed, tid, warp, lane, gd, ed);
    for (uint32_t p = min(gd, gtot) + min(ed, eneed) + tid; p < target; p += kT) idx_emit_local_item(oi, op, p, -1, 0u);
    return;
  }
  uint4 reg[kMaxReg];  // Register-cached 1-pass HBM path (<= 32,768 @ 512t / <= 40,960 @ 1024t; 0B spill).
  {
    const int32_t wb = min(warp * s_meta[5], n_vc), we = min(wb + s_meta[5], n_vc);
    const uint4* sv = reinterpret_cast<const uint4*>(scores_fp16 + static_cast<int64_t>(row) * score_stride);
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) reg[it] = load_v(sv, wb + it * 32 + lane, we);
  }
  __syncthreads();
  const int32_t w_iters = (min(min(warp * s_meta[5], n_vc) + s_meta[5], n_vc) - min(warp * s_meta[5], n_vc) + 31) >> 5;
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) if (it < w_iters) add_p1_v(s_mem.h10[warp & 3], reg[it]);
  __syncthreads(); select_r10();
  uint32_t pivot = 0u, gt_total = target, eq_need = 0u;
  if (s_st[2] > target) {
    const uint32_t rp10 = s_st[0], rem6 = s_st[1], p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) if (it < w_iters) add_p2_v(reg[it], rp10, rp10 >= 0x200u);
    __syncthreads(); idx_sel64_1w(s_h6, p10o, rem6, warp, lane, s_st);
    pivot = s_st[0]; eq_need = s_st[1]; gt_total = target - eq_need;
  }
  const bool pos_p = (pivot >= 0x8000u);  // pivot == 0u encodes take_all (valid ord_key >= 0x0400).
  const uint32_t pr = pivot - 0x8000u;
  uint64_t gm64 = 0ull, em64 = 0ull;
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) if (it < w_iters) {
    const uint4 v = reg[it]; uint32_t g8 = 0u, e8 = 0u;
    auto chk = [&](uint32_t r, uint32_t b) {
      if (__builtin_expect(pos_p, 1)) { if (r <= 0x7C00u) { if (r > pr) g8 |= (1u << b); else if (r == pr) e8 |= (1u << b); } }
      else { const uint32_t k = idx_fp16_to_ord_key(r); if (k != 0u) { if (k > pivot) g8 |= (1u << b); else if (k == pivot) e8 |= (1u << b); } }
    };
    chk(v.x & 0xFFFFu, 0u); chk(v.x >> 16, 1u); chk(v.y & 0xFFFFu, 2u); chk(v.y >> 16, 3u); chk(v.z & 0xFFFFu, 4u); chk(v.z >> 16, 5u); chk(v.w & 0xFFFFu, 6u); chk(v.w >> 16, 7u);
    gm64 |= (static_cast<uint64_t>(g8) << (it * 8)); em64 |= (static_cast<uint64_t>(e8) << (it * 8));
  }
  idx_wtot_pair<kT>(__popcll(gm64), __popcll(em64), warp, lane, s_wgt, s_weq, &s_st[2], &s_st[3]);
  uint32_t w_gp = s_wgt[warp], w_ep = s_weq[warp];
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) if (w_gp < gt_total || w_ep < eq_need) {
    const uint32_t g8 = (gm64 >> (it * 8)) & 0xFFu, e8 = (em64 >> (it * 8)) & 0xFFu;
    if (!__any_sync(0xFFFFFFFFu, (g8 | e8) != 0u)) continue;
    const uint32_t cg = __popc(g8), ce = __popc(e8), ig = idx_wscan(cg, lane), ie = idx_wscan(ce, lane);
    const uint32_t gp = w_gp + ig - cg, ep = w_ep + ie - ce;
    w_gp += __shfl_sync(0xFFFFFFFFu, ig, 31); w_ep += __shfl_sync(0xFFFFFFFFu, ie, 31);
    if ((g8 && gp < gt_total) || (e8 && ep < eq_need)) {
      const int32_t col0 = (min(warp * s_meta[5], n_vc) + it * 32 + lane) << 3;
      const int32_t* solb = owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks;
      idx_emit_u4_m(reg[it], g8, gp, 0u, gt_total, col0, solb, page_size_comp, s_meta[3], s_meta[4], s_mem.out_p);
      idx_emit_u4_m(reg[it], e8, ep, gt_total, eq_need, col0, solb, page_size_comp, s_meta[3], s_meta[4], s_mem.out_p);
    }
  }
  idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row, min(s_st[2], gt_total) + min(s_st[3], eq_need), target, tid);
}

__global__ __launch_bounds__(512, 2) void mla_index_topk_local_pf512_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s, const int32_t* __restrict__ pos, const int32_t* __restrict__ olb, const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi, uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r, int32_t k) {
  idx_local_raw10_pf_body<512, 8>(s, t2s, pos, olb, ocnt, oi, op, ss, mob, psc, r, k);
}
__global__ __launch_bounds__(1024, 1) void mla_index_topk_local_pf1024_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s, const int32_t* __restrict__ pos, const int32_t* __restrict__ olb, const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi, uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r, int32_t k) {
  idx_local_raw10_pf_body<1024, 5>(s, t2s, pos, olb, ocnt, oi, op, ss, mob, psc, r, k);
}

__global__ __launch_bounds__(512, 2) void mla_index_topk_merge_pf512_unsorted_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64, int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size, int32_t topk) {
  constexpr int kT = 512, kW = 16;
  __shared__ union { uint32_t h10[4][1024]; int32_t out_s[2048]; } s_mem;
  __shared__ uint32_t s_h6[64], s_wgt[kW], s_weq[kW], s_st[4];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  reinterpret_cast<uint4*>(s_mem.h10)[tid] = make_uint4(0u, 0u, 0u, 0u);
  reinterpret_cast<uint4*>(s_mem.h10)[tid + 512] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 64) s_h6[tid] = 0u;
  if (tid < 4) s_st[tid] = 0u;
  const int32_t tp2 = topk >> 1, tot2 = dcp_size * tp2, mk2 = tp2 - 1, sh2 = ((tp2 & (tp2 - 1)) == 0) ? idx_topk_pow2_shift(tp2) : -1;
  const int32_t w_per = (tot2 + kW - 1) / kW, wb = min(warp * w_per, tot2), we = min(wb + w_per, tot2), wi = (we - wb + 31) >> 5;
  const ulonglong2* bv2 = reinterpret_cast<const ulonglong2*>(gathered_pairs_u64);
  ulonglong2 u[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int32_t pi = wb + it * 32 + lane;
    if (pi < we) {
      const int32_t r = (sh2 >= 0) ? (pi >> sh2) : (pi / tp2), j2 = (sh2 >= 0) ? (pi & mk2) : (pi - r * tp2);
      u[it] = __ldg(bv2 + (static_cast<int64_t>(r) * num_rows + row) * tp2 + j2);
    } else u[it] = make_ulonglong2(0ull, 0ull);
  }
  __syncthreads();
  uint32_t* mh = s_mem.h10[warp & 3];
#pragma unroll
  for (int it = 0; it < 8; ++it) if (it < wi) {
    if (u[it].x) atomicAdd(&mh[(static_cast<uint32_t>(u[it].x >> 32) >> 6) & 0x3FFu], 1u);
    if (u[it].y) atomicAdd(&mh[(static_cast<uint32_t>(u[it].y >> 32) >> 6) & 0x3FFu], 1u);
  }
  __syncthreads();
  const uint32_t b1 = 1023u - (tid << 1), b0 = b1 - 1u, tgt = static_cast<uint32_t>(topk);
  idx_h10_sel<kT>(s_mem.h10[0][b1] + s_mem.h10[1][b1] + s_mem.h10[2][b1] + s_mem.h10[3][b1],
                  s_mem.h10[0][b0] + s_mem.h10[1][b0] + s_mem.h10[2][b0] + s_mem.h10[3][b0], b1, b0, tgt, warp, lane, s_wgt, s_st);
  const bool ta = (s_st[2] <= tgt), ex10 = (!ta) && (s_st[1] == s_st[3]);
  const uint32_t p10 = s_st[0], r6 = s_st[1];
  uint32_t piv = ex10 ? (p10 << 6) : 0u, gtot = tgt, eneed = 0u;
  if (!ta && !ex10) {
#pragma unroll
    for (int it = 0; it < 8; ++it) if (it < wi) {
      if (u[it].x && ((static_cast<uint32_t>(u[it].x >> 32) >> 6) == p10)) atomicAdd(&s_h6[static_cast<uint32_t>(u[it].x >> 32) & 63u], 1u);
      if (u[it].y && ((static_cast<uint32_t>(u[it].y >> 32) >> 6) == p10)) atomicAdd(&s_h6[static_cast<uint32_t>(u[it].y >> 32) & 63u], 1u);
    }
    __syncthreads(); idx_sel64_1w(s_h6, p10, r6, warp, lane, s_st);
    piv = s_st[0]; eneed = s_st[1]; gtot = tgt - eneed;
  }
  uint32_t gm = 0u, em = 0u;
#pragma unroll
  for (int it = 0; it < 8; ++it) if (it < wi) {
    auto chk = [&](uint64_t p, int b) { if (p) { const uint32_t k = p >> 32; if (ta || (ex10 ? (k >= piv) : (k > piv))) gm |= (1u << b); else if (!ex10 && k == piv) em |= (1u << b); } };
    chk(u[it].x, it * 2); chk(u[it].y, it * 2 + 1);
  }
  const uint32_t mgt = __popc(gm), meq = __popc(em);
  idx_wtot_pair<kT>(mgt, meq, warp, lane, s_wgt, s_weq, &s_st[2], &s_st[3]);
  uint32_t gp = s_wgt[warp] + idx_wscan(mgt, lane) - mgt;
  if (gm) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      if ((gm & (1u << (it * 2))) && gp < gtot) s_mem.out_s[gp++] = static_cast<int32_t>(u[it].x & 0xFFFFFFFFu);
      if ((gm & (1u << (it * 2 + 1))) && gp < gtot) s_mem.out_s[gp++] = static_cast<int32_t>(u[it].y & 0xFFFFFFFFu);
    }
  }
  if (eneed > 0u) {
    uint32_t wep = s_weq[warp];
#pragma unroll
    for (int it = 0; it < 8; ++it) if (it < wi && wep < eneed) {
      const uint32_t e2 = (em >> (it * 2)) & 3u;
      if (!__any_sync(0xFFFFFFFFu, e2 != 0u)) continue;
      const uint32_t ce = __popc(e2), ie = idx_wscan(ce, lane);
      uint32_t ep = wep + ie - ce; wep += __shfl_sync(0xFFFFFFFFu, ie, 31);
      if ((e2 & 1u) && ep < eneed) s_mem.out_s[gtot + (ep++)] = static_cast<int32_t>(u[it].x & 0xFFFFFFFFu);
      if ((e2 & 2u) && ep < eneed) s_mem.out_s[gtot + (ep++)] = static_cast<int32_t>(u[it].y & 0xFFFFFFFFu);
    }
  }
  __syncthreads();
  const uint32_t wr = min(s_st[2], gtot) + min(s_st[3], eneed);
  int32_t* orow = out_topk_i32 + static_cast<int64_t>(row) * topk;
  if (((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u) && ((topk & 3) == 0)) {
    const uint32_t p4 = static_cast<uint32_t>(tid << 2);
    if (p4 < tgt) reinterpret_cast<int4*>(orow)[tid] = make_int4(
        (p4 + 0u < wr) ? s_mem.out_s[p4 + 0u] : -1, (p4 + 1u < wr) ? s_mem.out_s[p4 + 1u] : -1,
        (p4 + 2u < wr) ? s_mem.out_s[p4 + 2u] : -1, (p4 + 3u < wr) ? s_mem.out_s[p4 + 3u] : -1);
  } else for (uint32_t p = tid; p < tgt; p += kT) orow[p] = (p < wr) ? s_mem.out_s[p] : -1;
}

}  // namespace

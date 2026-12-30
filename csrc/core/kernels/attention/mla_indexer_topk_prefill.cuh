// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.3.1 — L2 Attention: High-Throughput Prefill Raw-10-Bit + 6-Bit
// Local (Mode-A elem_group_size 1 & 8, Mode-B 2-stage flipped-overlap load,
// branchless HSET2.GT/EQ SIMD mask, zero-skip Pass 1/2, 1-scan gt emit) and
// Warp-128 / Warp-64 0-BC Bitonic Merge Top-K Kernels (arch-neutral csrc/core,
// lmem == 0 on SM70/SM75/SM80/SM86).
// Included from mla_indexer_topk.cu.

namespace {

// ============================================================================
// 2b. Prefill Raw-10-Bit + 6-Bit Local & Merge Top-K Helpers and Kernels
//     (num_rows > 32, 0B spill, 100% exact recall & deterministic tie-break).
// ============================================================================

template <int kLanes = 32>
__device__ __forceinline__ uint32_t idx_wscan(uint32_t v, int lane) {
#pragma unroll
  for (int o = 1; o < kLanes; o <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, o);
    if (lane >= o) v += n;
  }
  return v;
}

__device__ __forceinline__ uint32_t idx_wsum(uint32_t v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}

// Branchless FP16x2 HSET2.GT + HSET2.EQ bitmask extraction (0 branches,
// 100% IEEE-754 exact for normal positive pivot >= 0x8400).
__device__ __forceinline__ void idx_hset2_mask(
    uint32_t w, __half2 ph2, uint32_t& g8, uint32_t& e8, int sh) {
  const __half2 hv = *reinterpret_cast<const __half2*>(&w);
  const __half2 cg = __hgt2(hv, ph2);
  const __half2 ce = __heq2(hv, ph2);
  const uint32_t mg = *reinterpret_cast<const uint32_t*>(&cg);
  const uint32_t me = *reinterpret_cast<const uint32_t*>(&ce);
  g8 |= (((mg >> 10) & 1u) | ((mg >> 25) & 2u)) << sh;
  e8 |= (((me >> 10) & 1u) | ((me >> 25) & 2u)) << sh;
}

__device__ __forceinline__ void idx_add_raw10_u4(
    uint4 v, uint32_t* __restrict__ mh, uint32_t& z_cnt) {
  auto ar = [&](uint32_t r) {
    z_cnt += (r == 0u);
    if (r != 0u && (((r & 0x7C00u) != 0x7C00u) || (r == 0x7C00u))) {
      atomicAdd(&mh[r >> 6], 1u);
    }
  };
  ar(v.x & 0xFFFFu); ar(v.x >> 16); ar(v.y & 0xFFFFu); ar(v.y >> 16);
  ar(v.z & 0xFFFFu); ar(v.z >> 16); ar(v.w & 0xFFFFu); ar(v.w >> 16);
}

__device__ __forceinline__ void idx_add_raw6_u4(
    uint4 v, uint32_t rp10, bool negp, uint32_t* __restrict__ h6,
    uint32_t& z2) {
  auto a6 = [&](uint32_t r) {
    const bool hit = ((r >> 6) == rp10) && (rp10 != 0x1F0u || r == 0x7C00u);
    z2 += (hit && (r == 0u));
    if (hit && (r != 0u)) atomicAdd(&h6[negp ? ((~r) & 63u) : (r & 63u)], 1u);
  };
  a6(v.x & 0xFFFFu); a6(v.x >> 16); a6(v.y & 0xFFFFu); a6(v.y >> 16);
  a6(v.z & 0xFFFFu); a6(v.z >> 16); a6(v.w & 0xFFFFu); a6(v.w >> 16);
}

__device__ __forceinline__ void idx_u4_hset2_ge(
    uint4 v, __half2 ph2, uint32_t& g8, uint32_t& e8) {
  g8 = 0u;
  e8 = 0u;
  idx_hset2_mask(v.x, ph2, g8, e8, 0);
  idx_hset2_mask(v.y, ph2, g8, e8, 2);
  idx_hset2_mask(v.z, ph2, g8, e8, 4);
  idx_hset2_mask(v.w, ph2, g8, e8, 6);
}

__device__ __forceinline__ void idx_u4_ord_ge(
    uint4 v, bool ta, uint32_t pivot, uint32_t& g8, uint32_t& e8) {
  g8 = 0u;
  e8 = 0u;
  auto chk = [&](uint32_t r, uint32_t b) {
    const uint32_t k = idx_fp16_to_ord_key(r);
    g8 |= ((k != 0u && (ta || (k > pivot))) ? (1u << b) : 0u);
    e8 |= ((k != 0u && !ta && k == pivot) ? (1u << b) : 0u);
  };
  chk(v.x & 0xFFFFu, 0u); chk(v.x >> 16, 1u);
  chk(v.y & 0xFFFFu, 2u); chk(v.y >> 16, 3u);
  chk(v.z & 0xFFFFu, 4u); chk(v.z >> 16, 5u);
  chk(v.w & 0xFFFFu, 6u); chk(v.w >> 16, 7u);
}

__device__ __forceinline__ uint32_t idx_u4_valid_mask(uint4 v) {
  uint32_t m8 = 0u;
  auto ok = [&](uint32_t r, uint32_t b) {
    if (((r & 0x7C00u) != 0x7C00u) || (r == 0x7C00u)) m8 |= (1u << b);
  };
  ok(v.x & 0xFFFFu, 0u); ok(v.x >> 16, 1u);
  ok(v.y & 0xFFFFu, 2u); ok(v.y >> 16, 3u);
  ok(v.z & 0xFFFFu, 4u); ok(v.z >> 16, 5u);
  ok(v.w & 0xFFFFu, 6u); ok(v.w >> 16, 7u);
  return m8;
}

__device__ __forceinline__ void idx_sel64_1w(
    const uint32_t* __restrict__ h6, uint32_t p10o, uint32_t rem6, int warp,
    int lane, uint32_t* __restrict__ st) {
  if (warp == 0) {
    const uint32_t bh = 63u - lane, vh = h6[bh], ih = idx_wscan(vh, lane);
    if (ih - vh < rem6 && ih >= rem6) {
      st[0] = (p10o << 6) | bh;
      st[1] = rem6 - (ih - vh);
    }
    const uint32_t acc = __shfl_sync(0xFFFFFFFFu, ih, 31);
    if (acc < rem6) {
      const uint32_t bl = 31u - lane, vl = h6[bl], il = idx_wscan(vl, lane);
      if (acc + il - vl < rem6 && acc + il >= rem6) {
        st[0] = (p10o << 6) | bl;
        st[1] = rem6 - (acc + il - vl);
      }
    }
  }
  __syncthreads();
}

template <int kT>
__device__ __forceinline__ void idx_h10_sel_raw(
    const uint32_t (&h10)[4][1024], uint32_t tgt, int tid, int warp, int lane,
    uint32_t* sw, uint32_t* st) {
  constexpr int kW = kT >> 5;
  constexpr int kPer = 1024 / kT;  // 1 for 1024t, 2 for 512t, 4 for 256t
  auto lrb = [&](uint32_t idx, uint32_t& br) -> uint32_t {
    if (idx > 992u) {
      br = 0x3FFu;
      return 0u;
    }
    br = (idx <= 496u) ? (0x1F0u - idx) : (0x200u + (idx - 497u));
    return h10[0][br] + h10[1][br] + h10[2][br] + h10[3][br];
  };
  uint32_t br[kPer], c[kPer], val = 0u;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    c[i] = lrb(static_cast<uint32_t>(tid * kPer + i), br[i]);
    val += c[i];
  }
  const uint32_t inc = idx_wscan(val, lane);
  if (lane == 31) sw[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wc = (lane < kW) ? sw[lane] : 0u;
    const uint32_t wi = idx_wscan<kW>(wc, lane);
    if (lane < kW) sw[lane] = wi - wc;
    if (lane == kW - 1) st[2] = wi;
  }
  __syncthreads();
  const uint32_t ti = inc + sw[warp], te = ti - val;
  if (st[2] > tgt && te < tgt && ti >= tgt) {
    uint32_t acc = te;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      if (acc < tgt && acc + c[i] >= tgt) {
        st[0] = br[i];
        st[1] = tgt - acc;
        st[3] = c[i];
      }
      acc += c[i];
    }
  }
  __syncthreads();
}

template <int kT>
__device__ __forceinline__ void idx_wtot_pair(
    uint32_t gc, uint32_t ec, int warp, int lane, uint32_t* swg, uint32_t* swe,
    uint32_t* stg, uint32_t* ste) {
  constexpr int kW = kT >> 5;
  gc = idx_wsum(gc);
  ec = idx_wsum(ec);
  if (lane == 0) {
    swg[warp] = gc;
    swe[warp] = ec;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t wg = (lane < kW) ? swg[lane] : 0u;
    const uint32_t we = (lane < kW) ? swe[lane] : 0u;
    const uint32_t ig = idx_wscan<kW>(wg, lane);
    const uint32_t ie = idx_wscan<kW>(we, lane);
    if (lane < kW) {
      swg[lane] = ig - wg;
      swe[lane] = ie - we;
    }
    if (lane == kW - 1) {
      *stg = ig;
      *ste = ie;
    }
  }
  __syncthreads();
}

// Lean pow2-stride Mode-A emit (zero integer division in hot prefill path!).
__device__ __forceinline__ void idx_emit_u4_m_pow2(
    uint4 v, uint32_t m8, uint32_t p, uint32_t base, uint32_t lim, int32_t col0,
    const int32_t* solb, int32_t psh, int32_t pmk, uint64_t* sout) {
  while (m8 && p < lim) {
    const int sub = __ffs(m8) - 1;
    m8 &= (m8 - 1u);
    const uint32_t w =
        (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
    const uint32_t r = (sub & 1) ? (w >> 16) : (w & 0xFFFFu);
    const uint32_t k = (r ^ ((r & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
    const int32_t c = col0 + sub;
    const int32_t gid = (__ldg(solb + (c >> psh)) << psh) | (c & pmk);
    sout[base + (p++)] =
        (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(gid);
  }
}

__device__ __forceinline__ void idx_emit_u4_m_mode_b(
    uint4 v, uint32_t m8, uint32_t p, uint32_t base, uint32_t lim, int32_t cb,
    uint64_t* sout) {
  while (m8 && p < lim) {
    const int sub = __ffs(m8) - 1;
    m8 &= (m8 - 1u);
    const uint32_t w =
        (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
    const uint32_t r = (sub & 1) ? (w >> 16) : (w & 0xFFFFu);
    const uint32_t k = (r ^ ((r & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
    sout[base + (p++)] =
        (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(cb * 8 + sub);
  }
}

template <int kT>
__device__ __forceinline__ void idx_flush_smem(
    const uint64_t* __restrict__ sout, int32_t* __restrict__ oi0,
    uint64_t* __restrict__ op0, int32_t row, uint32_t wr, uint32_t tgt,
    int tid) {
  __syncthreads();
  const int64_t roff = static_cast<int64_t>(row) * static_cast<int64_t>(tgt);
  if (op0) {
    uint64_t* op = op0 + roff;
    if (((reinterpret_cast<uintptr_t>(op) & 15u) == 0u) && ((tgt & 1u) == 0u)) {
      for (uint32_t p2 = tid; p2 < (tgt >> 1); p2 += kT) {
        reinterpret_cast<ulonglong2*>(op)[p2] = make_ulonglong2(
            ((p2 << 1) < wr) ? sout[p2 << 1] : 0ull,
            (((p2 << 1) + 1u) < wr) ? sout[(p2 << 1) + 1u] : 0ull);
      }
    } else {
      for (uint32_t p = tid; p < tgt; p += kT) op[p] = (p < wr) ? sout[p] : 0ull;
    }
  }
  if (oi0) {
    int32_t* oi = oi0 + roff;
    if (((reinterpret_cast<uintptr_t>(oi) & 15u) == 0u) && ((tgt & 3u) == 0u)) {
      for (uint32_t p4 = tid; p4 < (tgt >> 2); p4 += kT) {
        const uint32_t i0 = p4 << 2;
        reinterpret_cast<int4*>(oi)[p4] = make_int4(
            (i0 + 0u < wr) ? static_cast<int32_t>(sout[i0 + 0u] & 0xFFFFFFFFu) : -1,
            (i0 + 1u < wr) ? static_cast<int32_t>(sout[i0 + 1u] & 0xFFFFFFFFu) : -1,
            (i0 + 2u < wr) ? static_cast<int32_t>(sout[i0 + 2u] & 0xFFFFFFFFu) : -1,
            (i0 + 3u < wr) ? static_cast<int32_t>(sout[i0 + 3u] & 0xFFFFFFFFu) : -1);
      }
    } else {
      for (uint32_t p = tid; p < tgt; p += kT) {
        oi[p] = (p < wr) ? static_cast<int32_t>(sout[p] & 0xFFFFFFFFu) : -1;
      }
    }
  }
}

// ============================================================================
// Mode-A Prefill Raw-10-Bit + 6-Bit Local Top-K Body (pow2 per_blk):
//   - Supports BOTH elem_group_size == 1 AND elem_group_size == 8 (L20 Cand)!
//   - Register zero-count z_cnt / z2 eliminates HeavyZero atomic contention.
//   - Uniform-branch branchless HSET2.GT/EQ SIMD mask + 1-scan gt emit.
// ============================================================================
template <int kT, int kMaxReg, int kMaxOut>
__device__ __forceinline__ void idx_local_raw10_pf_body(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    int32_t* __restrict__ out_topk_i32, uint64_t* __restrict__ out_pairs_u64,
    int32_t score_stride, int32_t max_owned_blocks, int32_t page_size_comp,
    int32_t ratio, int32_t elem_group_size, int32_t topk) {
  constexpr int kW = kT >> 5;
  constexpr uint32_t kNI2 = 0xFC00FC00u;
  __shared__ union {
    uint32_t h10[4][1024];
    uint64_t out_p[kMaxOut];
  } s_mem;
  __shared__ uint32_t s_h6[64], s_wgt[kW], s_weq[kW], s_st[4];
  __shared__ int32_t s_meta[7];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5,
            lane = tid & 31;
  if (tid == 0) {
    const int32_t seq = __ldg(token_to_seq + row);
    const int32_t pos = __ldg(positions + row);
    const int32_t raw_vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
    const int32_t vlim =
        (elem_group_size == 8) ? ((raw_vis + 7) >> 3) : raw_vis;
    const int32_t per_blk =
        (elem_group_size == 8) ? max(1, page_size_comp >> 3) : page_size_comp;
    const int32_t psh = idx_topk_pow2_shift(per_blk);
    const int32_t nloc =
        (seq >= 0) ? min(__ldg(owned_counts + seq) * per_blk, score_stride) : 0;
    const int32_t* solb =
        (seq >= 0) ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks)
                   : nullptr;
    const int32_t ns = idx_compute_n_scan_mode_a(seq, vlim, nloc, solb, per_blk,
                                                 psh, per_blk - 1);
    s_meta[0] = ns;
    s_meta[1] = vlim;
    s_meta[2] = seq;
    s_meta[3] = per_blk;
    s_meta[4] = psh;
    s_meta[5] = per_blk - 1;
    s_meta[6] = (((ns + 7) >> 3) + kW - 1) / kW;
  }
  __syncthreads();

  const uint32_t target = static_cast<uint32_t>(topk);
  if (s_meta[0] <= topk) {
    const int32_t n_scan = s_meta[0], n_vec = n_scan >> 3,
                  n_vc = (n_scan + 7) >> 3;
    const uint4* sv = reinterpret_cast<const uint4*>(
        scores_fp16 + static_cast<int64_t>(row) * score_stride);
    uint4 v = make_uint4(kNI2, kNI2, kNI2, kNI2);
    uint32_t m8 = 0u;
    if (tid < n_vc) {
      v = __ldg(sv + tid);
      if (tid >= n_vec) v = idx_mask_tail_u4(v, n_scan - (tid << 3));
      m8 = idx_u4_valid_mask(v);
    }
    const uint32_t pos_o =
        idx_cta_scan_u32<kT>(__popc(m8), warp, lane, s_wgt, &s_st[2]);
    if (m8) {
      idx_emit_u4_m_pow2(
          v, m8, pos_o, 0u, target, tid << 3,
          owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks,
          s_meta[4], s_meta[5], s_mem.out_p);
    }
    idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row,
                       min(s_st[2], target), target, tid);
    return;
  }

  for (int i = tid; i < 1024; i += kT) {
    reinterpret_cast<uint4*>(s_mem.h10)[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < 64) s_h6[tid] = 0u;
  if (tid < 4) s_st[tid] = 0u;

  if (((s_meta[0] + 7) >> 3) > kMaxReg * kT) {
    const int32_t n_scan = s_meta[0], n_vec = n_scan >> 3,
                  n_vc = (n_scan + 7) >> 3;
    const __half* sr = scores_fp16 + static_cast<int64_t>(row) * score_stride;
    const uint4* sv = reinterpret_cast<const uint4*>(sr);
    auto load_v = [&](int32_t vi) -> uint4 {
      const uint4 v = __ldg(sv + vi);
      return (vi < n_vec) ? v : idx_mask_tail_u4(v, n_scan - (vi << 3));
    };
    __syncthreads();
    uint32_t z_cnt = 0u;
    uint32_t* mh = s_mem.h10[warp & 3];
    for (int32_t vi = tid; vi < n_vc; vi += kT) {
      idx_add_raw10_u4(load_v(vi), mh, z_cnt);
    }
    z_cnt = idx_wsum(z_cnt);
    if (lane == 0 && z_cnt) atomicAdd(&mh[0], z_cnt);
    __syncthreads();
    idx_h10_sel_raw<kT>(s_mem.h10, target, tid, warp, lane, s_wgt, s_st);
    const bool ta = (s_st[2] <= target);
    const uint32_t rp10 = s_st[0], r6 = s_st[1];
    const uint32_t p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
    uint32_t piv = 0u, gtot = target, eneed = 0u;
    if (!ta) {
      uint32_t z2 = 0u;
      const bool negp = (rp10 >= 0x200u);
      for (int32_t vi = tid; vi < n_vc; vi += kT) {
        idx_add_raw6_u4(load_v(vi), rp10, negp, s_h6, z2);
      }
      z2 = idx_wsum(z2);
      if (lane == 0 && z2) atomicAdd(&s_h6[0], z2);
      __syncthreads();
      idx_sel64_1w(s_h6, p10o, r6, warp, lane, s_st);
      piv = s_st[0];
      eneed = s_st[1];
      gtot = target - eneed;
    }
    int32_t* oi = out_topk_i32 ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
                               : nullptr;
    uint64_t* op = out_pairs_u64
                       ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
                       : nullptr;
    const int32_t* solb =
        (s_meta[2] >= 0)
            ? (owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks)
            : nullptr;
    uint32_t gd = 0u, ed = 0u;
    idx_emit_streaming_local<kT>(sr, sv, solb, nullptr, oi, op, s_mem.h10[0],
                                 s_st, n_scan, n_vec, n_vc, s_meta[1],
                                 s_meta[3], s_meta[4], s_meta[5], false, true,
                                 ta, piv, gtot, eneed, tid, warp, lane, gd, ed);
    for (uint32_t p = min(gd, gtot) + min(ed, eneed) + tid; p < target;
         p += kT) {
      idx_emit_local_item(oi, op, p, -1, 0u);
    }
    return;
  }

  // Register-cached 1-pass HBM path (overlapped with SMEM clear before sync!).
  uint4 reg[kMaxReg];
  int32_t w_iters;
  {
    const int32_t n_scan = s_meta[0], n_vec = n_scan >> 3,
                  n_vc = (n_scan + 7) >> 3, w_per = s_meta[6];
    const int32_t wb = min(warp * w_per, n_vc);
    const int32_t we = min(wb + w_per, n_vc);
    w_iters = (we - wb + 31) >> 5;
    const uint4* sv = reinterpret_cast<const uint4*>(
        scores_fp16 + static_cast<int64_t>(row) * score_stride);
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      const int32_t vi = wb + it * 32 + lane;
      if (vi < we) {
        const uint4 v = __ldg(sv + vi);
        reg[it] = (vi < n_vec) ? v : idx_mask_tail_u4(v, n_scan - (vi << 3));
      } else {
        reg[it] = make_uint4(kNI2, kNI2, kNI2, kNI2);
      }
    }
  }
  __syncthreads();

  {
    uint32_t z_cnt = 0u;
    uint32_t* mh = s_mem.h10[warp & 3];
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) idx_add_raw10_u4(reg[it], mh, z_cnt);
    }
    z_cnt = idx_wsum(z_cnt);
    if (lane == 0 && z_cnt) atomicAdd(&mh[0], z_cnt);
  }
  __syncthreads();

  idx_h10_sel_raw<kT>(s_mem.h10, target, tid, warp, lane, s_wgt, s_st);
  const bool ta = (s_st[2] <= target);
  const uint32_t rp10 = s_st[0], rem6 = s_st[1];
  const uint32_t p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
  uint32_t pivot = 0u, gt_total = target, eq_need = 0u;
  if (!ta) {
    uint32_t z2 = 0u;
    const bool negp = (rp10 >= 0x200u);
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) idx_add_raw6_u4(reg[it], rp10, negp, s_h6, z2);
    }
    z2 = idx_wsum(z2);
    if (lane == 0 && z2) atomicAdd(&s_h6[0], z2);
    __syncthreads();
    idx_sel64_1w(s_h6, p10o, rem6, warp, lane, s_st);
    pivot = s_st[0];
    eq_need = s_st[1];
    gt_total = target - eq_need;
  }

  uint64_t gm64 = 0ull, em64 = 0ull;
  if (__builtin_expect((!ta) && (pivot >= 0x8400u), 1)) {
    const __half2 ph2 =
        __half2half2(__ushort_as_half(static_cast<uint16_t>(pivot - 0x8000u)));
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) {
        uint32_t g8, e8;
        idx_u4_hset2_ge(reg[it], ph2, g8, e8);
        gm64 |= (static_cast<uint64_t>(g8) << (it * 8));
        em64 |= (static_cast<uint64_t>(e8) << (it * 8));
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) {
        uint32_t g8, e8;
        idx_u4_ord_ge(reg[it], ta, pivot, g8, e8);
        gm64 |= (static_cast<uint64_t>(g8) << (it * 8));
        em64 |= (static_cast<uint64_t>(e8) << (it * 8));
      }
    }
  }

  const uint32_t my_gt = __popcll(gm64), my_eq = __popcll(em64);
  idx_wtot_pair<kT>(my_gt, my_eq, warp, lane, s_wgt, s_weq, &s_st[2], &s_st[3]);
  const int32_t wb = min(warp * s_meta[6], (s_meta[0] + 7) >> 3);
  const int32_t psh = s_meta[4], pmk = s_meta[5];
  const int32_t* solb =
      owned_lb + static_cast<int64_t>(s_meta[2]) * max_owned_blocks;
  if (gt_total > 0u) {
    uint32_t w_gp = s_wgt[warp];
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (w_gp < gt_total) {
        const uint32_t g8 = (gm64 >> (it * 8)) & 0xFFu;
        if (!__any_sync(0xFFFFFFFFu, g8 != 0u)) continue;
        const uint32_t cg = __popc(g8), ig = idx_wscan(cg, lane);
        const uint32_t gp = w_gp + ig - cg;
        w_gp += __shfl_sync(0xFFFFFFFFu, ig, 31);
        if (g8 && gp < gt_total) {
          idx_emit_u4_m_pow2(reg[it], g8, gp, 0u, gt_total,
                             (wb + it * 32 + lane) << 3, solb, psh, pmk,
                             s_mem.out_p);
        }
      }
    }
  }
  if (eq_need > 0u) {
    uint32_t w_ep = s_weq[warp];
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (w_ep < eq_need) {
        const uint32_t e8 = (em64 >> (it * 8)) & 0xFFu;
        if (!__any_sync(0xFFFFFFFFu, e8 != 0u)) continue;
        const uint32_t ce = __popc(e8), ie = idx_wscan(ce, lane);
        const uint32_t ep = w_ep + ie - ce;
        w_ep += __shfl_sync(0xFFFFFFFFu, ie, 31);
        if (e8 && ep < eq_need) {
          idx_emit_u4_m_pow2(reg[it], e8, ep, gt_total, eq_need,
                             (wb + it * 32 + lane) << 3, solb, psh, pmk,
                             s_mem.out_p);
        }
      }
    }
  }
  idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row,
                     min(s_st[2], gt_total) + min(s_st[3], eq_need), target,
                     tid);
}

__global__ __launch_bounds__(512, 2) void mla_index_topk_local_pf512_k512_r5_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ olb,
    const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi,
    uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r,
    int32_t eg, int32_t k) {
  idx_local_raw10_pf_body<512, 5, 512>(s, t2s, pos, olb, ocnt, oi, op, ss, mob,
                                       psc, r, eg, k);
}

__global__ __launch_bounds__(512, 2) void mla_index_topk_local_pf512_k512_r8_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ olb,
    const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi,
    uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r,
    int32_t eg, int32_t k) {
  idx_local_raw10_pf_body<512, 8, 512>(s, t2s, pos, olb, ocnt, oi, op, ss, mob,
                                       psc, r, eg, k);
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_local_pf256_k2048_r2_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ olb,
    const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi,
    uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r,
    int32_t eg, int32_t k) {
  idx_local_raw10_pf_body<256, 2, 2048>(s, t2s, pos, olb, ocnt, oi, op, ss, mob,
                                        psc, r, eg, k);
}

__global__ __launch_bounds__(512, 2) void mla_index_topk_local_pf512_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ olb,
    const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi,
    uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r,
    int32_t eg, int32_t k) {
  idx_local_raw10_pf_body<512, 8, 2048>(s, t2s, pos, olb, ocnt, oi, op, ss, mob,
                                        psc, r, eg, k);
}

__global__ __launch_bounds__(1024, 1) void mla_index_topk_local_pf1024_kernel(
    const __half* __restrict__ s, const int32_t* __restrict__ t2s,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ olb,
    const int32_t* __restrict__ ocnt, int32_t* __restrict__ oi,
    uint64_t* __restrict__ op, int32_t ss, int32_t mob, int32_t psc, int32_t r,
    int32_t eg, int32_t k) {
  idx_local_raw10_pf_body<1024, 5, 2048>(s, t2s, pos, olb, ocnt, oi, op, ss,
                                         mob, psc, r, eg, k);
}

// ============================================================================
// Mode-B Prefill Raw-10-Bit + 6-Bit Local Top-K (2-Stage Flipped-Overlap Load,
// Zero-Skip Pass 1/2, Branchless HSET2.GT/EQ SIMD Mask, 1-Scan gt Emit):
//   - Issues all 4 scores_fp16 LDG.128 back-to-back (full 4x MLP), then loads
//     cand_blocks ONLY on 25% non-(-inf) vectors before __syncthreads()!
// ============================================================================
__global__ __launch_bounds__(512, 2) void mla_index_topk_local_pf512_mode_b_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ out_topk_i32, uint64_t* __restrict__ out_pairs_u64,
    int32_t score_stride, int32_t ratio, int32_t num_cand_blocks,
    int32_t topk) {
  constexpr int kT = 512, kW = 16, kMaxReg = 4;
  constexpr uint32_t kNI2 = 0xFC00FC00u;
  __shared__ union {
    uint32_t h10[4][1024];
    uint64_t out_p[2048];
  } s_mem;
  __shared__ uint32_t s_h6[64], s_wgt[kW], s_weq[kW], s_st[4];
  __shared__ int32_t s_meta[3];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5,
            lane = tid & 31;
  if (tid == 0) {
    const int32_t seq = __ldg(token_to_seq + row);
    const int32_t pos = __ldg(positions + row);
    const int32_t vlim = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
    const int32_t ns = min(num_cand_blocks * 8, score_stride);
    s_meta[0] = ns;
    s_meta[1] = vlim;
    s_meta[2] = (((ns + 7) >> 3) + kW - 1) / kW;
  }
  __syncthreads();

  const uint32_t target = static_cast<uint32_t>(topk);
  const int32_t n_scan = s_meta[0], vlim = s_meta[1], w_per = s_meta[2];
  const int32_t n_vec = n_scan >> 3, n_vc = (n_scan + 7) >> 3;
  const __half* sr = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const uint4* sv = reinterpret_cast<const uint4*>(sr);
  const int32_t* rcb =
      cand_blocks + static_cast<int64_t>(row) * num_cand_blocks;

  auto load_vb_slow = [&](int32_t vi, int32_t lim_vi, int32_t& cb_out) -> uint4 {
    cb_out = -1;
    if (vi >= lim_vi) return make_uint4(kNI2, kNI2, kNI2, kNI2);
    const uint4 raw =
        (vi < n_vec)
            ? __ldg(sv + vi)
            : idx_load_partial_u4(sr, vi << 3, min(8, n_scan - (vi << 3)));
    if (raw.x == kNI2 && raw.y == kNI2 && raw.z == kNI2 && raw.w == kNI2)
      return raw;
    const int32_t cb = __ldg(rcb + vi);
    cb_out = cb;
    int32_t lim = min(8, n_scan - (vi << 3));
    lim = (cb >= 0 && cb * 8 < vlim) ? min(lim, vlim - cb * 8) : 0;
    if (lim <= 0) return make_uint4(kNI2, kNI2, kNI2, kNI2);
    return idx_mask_tail_u4(raw, lim);
  };

  if (n_scan <= topk) {
    int32_t cb = -1;
    uint4 v = make_uint4(kNI2, kNI2, kNI2, kNI2);
    uint32_t m8 = 0u;
    if (tid < n_vc) {
      v = load_vb_slow(tid, n_vc, cb);
      if (v.x != kNI2 || v.y != kNI2 || v.z != kNI2 || v.w != kNI2)
        m8 = idx_u4_valid_mask(v);
    }
    const uint32_t pos_o =
        idx_cta_scan_u32<kT>(__popc(m8), warp, lane, s_wgt, &s_st[2]);
    if (m8) idx_emit_u4_m_mode_b(v, m8, pos_o, 0u, target, cb, s_mem.out_p);
    idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row,
                       min(s_st[2], target), target, tid);
    return;
  }

  for (int i = tid; i < 1024; i += kT) {
    reinterpret_cast<uint4*>(s_mem.h10)[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < 64) s_h6[tid] = 0u;
  if (tid < 4) s_st[tid] = 0u;

  if (n_vc > kMaxReg * kT) {
    __syncthreads();
    uint32_t z_cnt = 0u;
    uint32_t* mh = s_mem.h10[warp & 3];
    for (int32_t vi = tid; vi < n_vc; vi += kT) {
      int32_t cbt = -1;
      const uint4 v = load_vb_slow(vi, n_vc, cbt);
      if (v.x != kNI2 || v.y != kNI2 || v.z != kNI2 || v.w != kNI2)
        idx_add_raw10_u4(v, mh, z_cnt);
    }
    z_cnt = idx_wsum(z_cnt);
    if (lane == 0 && z_cnt) atomicAdd(&mh[0], z_cnt);
    __syncthreads();
    idx_h10_sel_raw<kT>(s_mem.h10, target, tid, warp, lane, s_wgt, s_st);
    const bool ta = (s_st[2] <= target);
    const uint32_t rp10 = s_st[0], r6 = s_st[1];
    const uint32_t p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
    uint32_t piv = 0u, gtot = target, eneed = 0u;
    if (!ta) {
      uint32_t z2 = 0u;
      const bool negp = (rp10 >= 0x200u);
      for (int32_t vi = tid; vi < n_vc; vi += kT) {
        int32_t cbt = -1;
        const uint4 v = load_vb_slow(vi, n_vc, cbt);
        if (v.x != kNI2 || v.y != kNI2 || v.z != kNI2 || v.w != kNI2)
          idx_add_raw6_u4(v, rp10, negp, s_h6, z2);
      }
      z2 = idx_wsum(z2);
      if (lane == 0 && z2) atomicAdd(&s_h6[0], z2);
      __syncthreads();
      idx_sel64_1w(s_h6, p10o, r6, warp, lane, s_st);
      piv = s_st[0];
      eneed = s_st[1];
      gtot = target - eneed;
    }
    int32_t* oi = out_topk_i32 ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
                               : nullptr;
    uint64_t* op = out_pairs_u64
                       ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
                       : nullptr;
    uint32_t gd = 0u, ed = 0u;
    idx_emit_streaming_local<kT>(sr, sv, nullptr, rcb, oi, op, s_mem.h10[0],
                                 s_st, n_scan, n_vec, n_vc, vlim, 1, 0, 0, true,
                                 true, ta, piv, gtot, eneed, tid, warp, lane,
                                 gd, ed);
    for (uint32_t p = min(gd, gtot) + min(ed, eneed) + tid; p < target;
         p += kT) {
      idx_emit_local_item(oi, op, p, -1, 0u);
    }
    return;
  }

  // 2-stage flipped-overlap load: issue all 4 scores_fp16 LDG.128 back-to-back,
  // then load cand_blocks ONLY on 25% non-(-inf) vectors before __syncthreads!
  uint4 reg[kMaxReg];
  int32_t reg_cb[kMaxReg];
  const int32_t wb = min(warp * w_per, n_vc);
  const int32_t we = min(wb + w_per, n_vc);
  const int32_t w_iters = (we - wb + 31) >> 5;
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) {
    const int32_t vi = wb + it * 32 + lane;
    reg_cb[it] = -1;
    reg[it] = (vi < we)
                  ? ((vi < n_vec)
                         ? __ldg(sv + vi)
                         : idx_load_partial_u4(sr, vi << 3,
                                               min(8, n_scan - (vi << 3))))
                  : make_uint4(kNI2, kNI2, kNI2, kNI2);
  }
#pragma unroll
  for (int it = 0; it < kMaxReg; ++it) {
    const uint4 v = reg[it];
    if (v.x != kNI2 || v.y != kNI2 || v.z != kNI2 || v.w != kNI2) {
      reg_cb[it] = __ldg(rcb + (wb + it * 32 + lane));
    }
  }
  __syncthreads();

  {
    uint32_t z_cnt = 0u;
    uint32_t* mh = s_mem.h10[warp & 3];
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) {
        uint4 v = reg[it];
        if (v.x == kNI2 && v.y == kNI2 && v.z == kNI2 && v.w == kNI2) continue;
        const int32_t cb = reg_cb[it];
        const int32_t vi = wb + it * 32 + lane;
        int32_t lim =
            (cb >= 0 && cb * 8 < vlim)
                ? min(min(8, n_scan - (vi << 3)), vlim - cb * 8)
                : 0;
        if (lim < 8) {
          v = (lim <= 0) ? make_uint4(kNI2, kNI2, kNI2, kNI2)
                         : idx_mask_tail_u4(v, lim);
          reg[it] = v;
        }
        if (lim > 0) idx_add_raw10_u4(v, mh, z_cnt);
      }
    }
    z_cnt = idx_wsum(z_cnt);
    if (lane == 0 && z_cnt) atomicAdd(&mh[0], z_cnt);
  }
  __syncthreads();

  idx_h10_sel_raw<kT>(s_mem.h10, target, tid, warp, lane, s_wgt, s_st);
  const bool ta = (s_st[2] <= target);
  const uint32_t rp10 = s_st[0], rem6 = s_st[1];
  const uint32_t p10o = (rp10 < 0x200u) ? (rp10 + 0x200u) : (0x3FFu - rp10);
  uint32_t pivot = 0u, gt_total = target, eq_need = 0u;
  if (!ta) {
    uint32_t z2 = 0u;
    const bool negp = (rp10 >= 0x200u);
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) {
        const uint4 v = reg[it];
        if (v.x != kNI2 || v.y != kNI2 || v.z != kNI2 || v.w != kNI2)
          idx_add_raw6_u4(v, rp10, negp, s_h6, z2);
      }
    }
    z2 = idx_wsum(z2);
    if (lane == 0 && z2) atomicAdd(&s_h6[0], z2);
    __syncthreads();
    idx_sel64_1w(s_h6, p10o, rem6, warp, lane, s_st);
    pivot = s_st[0];
    eq_need = s_st[1];
    gt_total = target - eq_need;
  }

  uint32_t gm32 = 0u, em32 = 0u;
  if (__builtin_expect((!ta) && (pivot >= 0x8400u), 1)) {
    const __half2 ph2 =
        __half2half2(__ushort_as_half(static_cast<uint16_t>(pivot - 0x8000u)));
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) {
        uint32_t g8, e8;
        idx_u4_hset2_ge(reg[it], ph2, g8, e8);
        gm32 |= (g8 << (it * 8));
        em32 |= (e8 << (it * 8));
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (it < w_iters) {
        uint32_t g8, e8;
        idx_u4_ord_ge(reg[it], ta, pivot, g8, e8);
        gm32 |= (g8 << (it * 8));
        em32 |= (e8 << (it * 8));
      }
    }
  }

  const uint32_t my_gt = __popc(gm32), my_eq = __popc(em32);
  idx_wtot_pair<kT>(my_gt, my_eq, warp, lane, s_wgt, s_weq, &s_st[2], &s_st[3]);
  if (gt_total > 0u) {
    uint32_t w_gp = s_wgt[warp];
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (w_gp < gt_total) {
        const uint32_t g8 = (gm32 >> (it * 8)) & 0xFFu;
        if (!__any_sync(0xFFFFFFFFu, g8 != 0u)) continue;
        const uint32_t cg = __popc(g8), ig = idx_wscan(cg, lane);
        const uint32_t gp = w_gp + ig - cg;
        w_gp += __shfl_sync(0xFFFFFFFFu, ig, 31);
        if (g8 && gp < gt_total) {
          idx_emit_u4_m_mode_b(reg[it], g8, gp, 0u, gt_total, reg_cb[it],
                               s_mem.out_p);
        }
      }
    }
  }
  if (eq_need > 0u) {
    uint32_t w_ep = s_weq[warp];
#pragma unroll
    for (int it = 0; it < kMaxReg; ++it) {
      if (w_ep < eq_need) {
        const uint32_t e8 = (em32 >> (it * 8)) & 0xFFu;
        if (!__any_sync(0xFFFFFFFFu, e8 != 0u)) continue;
        const uint32_t ce = __popc(e8), ie = idx_wscan(ce, lane);
        const uint32_t ep = w_ep + ie - ce;
        w_ep += __shfl_sync(0xFFFFFFFFu, ie, 31);
        if (e8 && ep < eq_need) {
          idx_emit_u4_m_mode_b(reg[it], e8, ep, gt_total, eq_need, reg_cb[it],
                               s_mem.out_p);
        }
      }
    }
  }
  idx_flush_smem<kT>(s_mem.out_p, out_topk_i32, out_pairs_u64, row,
                     min(s_st[2], gt_total) + min(s_st[3], eq_need), target,
                     tid);
}

// ============================================================================
// Warp-128 & Warp-64 In-Register + 0-BC Padded SMEM Bitonic Sorts
//   - p32(i) = i + (i >> 5) eliminates 32-way bank conflicts on j >= 64.
//   - 100% active pair indexing: i = ((t & ~(j-1)) << 1) | (t & (j-1)).
//   - Skips pad barrier when wr == n_pow2 (99.99% of prefill rows!).
// ============================================================================
__device__ __forceinline__ int32_t idx_p32(int32_t i) { return i + (i >> 5); }

__device__ __forceinline__ void idx_warp_sort32(int32_t& x, bool dir, int lane) {
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool asc = (k == 32) ? dir : ((lane & k) == 0);
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int32_t p = __shfl_xor_sync(0xFFFFFFFFu, x, j);
      x = ((((lane & j) != 0) == asc)) ? max(x, p) : min(x, p);
    }
  }
}

__device__ __forceinline__ void idx_warp_merge64(int32_t& a, int32_t& b,
                                                 bool asc, int lane) {
  const int32_t lo = min(a, b), hi = max(a, b);
  a = asc ? lo : hi;
  b = asc ? hi : lo;
#pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const bool hs = (((lane & j) != 0) == asc);
    const int32_t pa = __shfl_xor_sync(0xFFFFFFFFu, a, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, b, j);
    a = hs ? max(a, pa) : min(a, pa);
    b = hs ? max(b, pb) : min(b, pb);
  }
}

__device__ __forceinline__ void idx_warp_merge128(int32_t& a, int32_t& b,
                                                  int32_t& c, int32_t& d,
                                                  bool asc, int lane) {
  auto cmp = [&](int32_t& x, int32_t& y) {
    const int32_t lo = min(x, y), hi = max(x, y);
    x = asc ? lo : hi;
    y = asc ? hi : lo;
  };
  cmp(a, c); cmp(b, d); cmp(a, b); cmp(c, d);
#pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const bool hs = (((lane & j) != 0) == asc);
    const int32_t pa = __shfl_xor_sync(0xFFFFFFFFu, a, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, b, j);
    const int32_t pc = __shfl_xor_sync(0xFFFFFFFFu, c, j);
    const int32_t pd = __shfl_xor_sync(0xFFFFFFFFu, d, j);
    a = hs ? max(a, pa) : min(a, pa);
    b = hs ? max(b, pb) : min(b, pb);
    c = hs ? max(c, pc) : min(c, pc);
    d = hs ? max(d, pd) : min(d, pd);
  }
}

__device__ __forceinline__ void idx_bitonic_small32(
    const int32_t* s_ids_pad, int32_t* out_row, int32_t n_pow2, int32_t topk,
    int warp, int lane) {
  if (warp == 0) {
    int32_t v = (lane < n_pow2) ? s_ids_pad[idx_p32(lane)] : INT_MAX;
    for (int32_t k = 2; k <= n_pow2; k <<= 1) {
      const bool asc = ((lane & k) == 0);
      for (int32_t j = k >> 1; j > 0; j >>= 1) {
        const int32_t pr = __shfl_xor_sync(0xFFFFFFFFu, v, j);
        v = ((((lane & j) != 0) == asc)) ? max(v, pr) : min(v, pr);
      }
    }
    if (lane < topk) out_row[lane] = (v == INT_MAX) ? -1 : v;
  }
}

// 128-thread (4-warp) Warp-128 Bitonic Sort for topk <= 512 (only 4 SMEM syncs!).
__device__ __forceinline__ void idx_smem_bitonic_sort_w128_padded_out(
    int32_t* s_ids_pad, int32_t* out_row, uint32_t written, int32_t topk,
    int tid, int warp, int lane) {
  int32_t n_pow2 = 1;
  while (n_pow2 < topk) n_pow2 <<= 1;
  if (static_cast<int32_t>(written) < n_pow2) {
    for (int32_t p = static_cast<int32_t>(written) + tid; p < n_pow2; p += 128)
      s_ids_pad[idx_p32(p)] = INT_MAX;
    __syncthreads();
  }
  if (n_pow2 <= 32) {
    idx_bitonic_small32(s_ids_pad, out_row, n_pow2, topk, warp, lane);
    return;
  }
  if (n_pow2 == 64) {
    if (warp == 0) {
      int32_t a = s_ids_pad[idx_p32(lane)], b = s_ids_pad[idx_p32(32 + lane)];
      idx_warp_sort32(a, true, lane);
      idx_warp_sort32(b, false, lane);
      idx_warp_merge64(a, b, true, lane);
      if (lane < topk) out_row[lane] = (a == INT_MAX) ? -1 : a;
      if (32 + lane < topk) out_row[32 + lane] = (b == INT_MAX) ? -1 : b;
    }
    return;
  }
  const int32_t base = warp * 128;
  const bool done128 = (n_pow2 == 128);
  if (base < n_pow2) {
    int32_t a = s_ids_pad[idx_p32(base + lane)];
    int32_t b = s_ids_pad[idx_p32(base + 32 + lane)];
    int32_t c = s_ids_pad[idx_p32(base + 64 + lane)];
    int32_t d = s_ids_pad[idx_p32(base + 96 + lane)];
    idx_warp_sort32(a, true, lane);
    idx_warp_sort32(b, false, lane);
    idx_warp_sort32(c, true, lane);
    idx_warp_sort32(d, false, lane);
    idx_warp_merge64(a, b, true, lane);
    idx_warp_merge64(c, d, false, lane);
    idx_warp_merge128(a, b, c, d, done128 ? true : ((warp & 1) == 0), lane);
    if (done128) {
      if (lane < topk) out_row[lane] = (a == INT_MAX) ? -1 : a;
      if (32 + lane < topk) out_row[32 + lane] = (b == INT_MAX) ? -1 : b;
      if (64 + lane < topk) out_row[64 + lane] = (c == INT_MAX) ? -1 : c;
      if (96 + lane < topk) out_row[96 + lane] = (d == INT_MAX) ? -1 : d;
    } else {
      s_ids_pad[idx_p32(base + lane)] = a;
      s_ids_pad[idx_p32(base + 32 + lane)] = b;
      s_ids_pad[idx_p32(base + 64 + lane)] = c;
      s_ids_pad[idx_p32(base + 96 + lane)] = d;
    }
  }
  if (done128) return;
  __syncthreads();

  const int32_t half_n = n_pow2 >> 1;
  for (int32_t k = 256; k <= n_pow2; k <<= 1) {
    for (int32_t j = k >> 1; j >= 128; j >>= 1) {
      const int32_t jm = j - 1;
      for (int32_t t = tid; t < half_n; t += 128) {
        const int32_t i = ((t & ~jm) << 1) | (t & jm);
        const int32_t pi = idx_p32(i), pj = idx_p32(i + j);
        const int32_t va = s_ids_pad[pi], vb = s_ids_pad[pj];
        if ((((i & k) == 0) && va > vb) || (((i & k) != 0) && va < vb)) {
          s_ids_pad[pi] = vb;
          s_ids_pad[pj] = va;
        }
      }
      __syncthreads();
    }
    const bool final_st = (k == n_pow2);
    if (base < n_pow2) {
      int32_t a = s_ids_pad[idx_p32(base + lane)];
      int32_t b = s_ids_pad[idx_p32(base + 32 + lane)];
      int32_t c = s_ids_pad[idx_p32(base + 64 + lane)];
      int32_t d = s_ids_pad[idx_p32(base + 96 + lane)];
      idx_warp_merge128(a, b, c, d, (base & k) == 0, lane);
      if (final_st) {
        if (base + lane < topk) out_row[base + lane] = (a == INT_MAX) ? -1 : a;
        if (base + 32 + lane < topk)
          out_row[base + 32 + lane] = (b == INT_MAX) ? -1 : b;
        if (base + 64 + lane < topk)
          out_row[base + 64 + lane] = (c == INT_MAX) ? -1 : c;
        if (base + 96 + lane < topk)
          out_row[base + 96 + lane] = (d == INT_MAX) ? -1 : d;
      } else {
        s_ids_pad[idx_p32(base + lane)] = a;
        s_ids_pad[idx_p32(base + 32 + lane)] = b;
        s_ids_pad[idx_p32(base + 64 + lane)] = c;
        s_ids_pad[idx_p32(base + 96 + lane)] = d;
      }
    }
    if (!final_st) __syncthreads();
  }
}

// 512-thread Warp-64 0-BC Bitonic Sort for topk <= 2048.
template <int kT>
__device__ __forceinline__ void idx_smem_bitonic_sort_w64_padded_out(
    int32_t* s_ids_pad, int32_t* out_row, uint32_t written, int32_t topk,
    int tid, int warp, int lane) {
  int32_t n_pow2 = 1;
  while (n_pow2 < topk) n_pow2 <<= 1;
  if (static_cast<int32_t>(written) < n_pow2) {
    for (int32_t p = static_cast<int32_t>(written) + tid; p < n_pow2; p += kT)
      s_ids_pad[idx_p32(p)] = INT_MAX;
    __syncthreads();
  }
  if (n_pow2 <= 32) {
    idx_bitonic_small32(s_ids_pad, out_row, n_pow2, topk, warp, lane);
    return;
  }
  const bool done64 = (n_pow2 == 64);
  for (int32_t base = warp * 64; base < n_pow2; base += kT * 2) {
    int32_t a = s_ids_pad[idx_p32(base + lane)];
    int32_t b = s_ids_pad[idx_p32(base + 32 + lane)];
    idx_warp_sort32(a, true, lane);
    idx_warp_sort32(b, false, lane);
    idx_warp_merge64(a, b, done64 ? true : (((base >> 6) & 1) == 0), lane);
    if (done64) {
      if (base + lane < topk) out_row[base + lane] = (a == INT_MAX) ? -1 : a;
      if (base + 32 + lane < topk)
        out_row[base + 32 + lane] = (b == INT_MAX) ? -1 : b;
    } else {
      s_ids_pad[idx_p32(base + lane)] = a;
      s_ids_pad[idx_p32(base + 32 + lane)] = b;
    }
  }
  if (done64) return;
  __syncthreads();

  const int32_t half_n = n_pow2 >> 1;
  for (int32_t k = 128; k <= n_pow2; k <<= 1) {
    for (int32_t j = k >> 1; j >= 64; j >>= 1) {
      const int32_t jm = j - 1;
      for (int32_t t = tid; t < half_n; t += kT) {
        const int32_t i = ((t & ~jm) << 1) | (t & jm);
        const int32_t pi = idx_p32(i), pj = idx_p32(i + j);
        const int32_t va = s_ids_pad[pi], vb = s_ids_pad[pj];
        if ((((i & k) == 0) && va > vb) || (((i & k) != 0) && va < vb)) {
          s_ids_pad[pi] = vb;
          s_ids_pad[pj] = va;
        }
      }
      __syncthreads();
    }
    const bool final_st = (k == n_pow2);
    for (int32_t base = warp * 64; base < n_pow2; base += kT * 2) {
      int32_t a = s_ids_pad[idx_p32(base + lane)];
      int32_t b = s_ids_pad[idx_p32(base + 32 + lane)];
      idx_warp_merge64(a, b, (base & k) == 0, lane);
      if (final_st) {
        if (base + lane < topk) out_row[base + lane] = (a == INT_MAX) ? -1 : a;
        if (base + 32 + lane < topk)
          out_row[base + 32 + lane] = (b == INT_MAX) ? -1 : b;
      } else {
        s_ids_pad[idx_p32(base + lane)] = a;
        s_ids_pad[idx_p32(base + 32 + lane)] = b;
      }
    }
    if (!final_st) __syncthreads();
  }
}

// Shared Pass-3 merge emit (gt 1-scan + eq tie-break) into s_out.
template <int kT, int kMaxU, bool SortAsc>
__device__ __forceinline__ uint32_t idx_merge_emit_u2(
    const ulonglong2 (&u)[kMaxU], int32_t wi, bool ta, bool ex_hi, uint32_t piv,
    uint32_t gtot, uint32_t eneed, int warp, int lane, uint32_t* s_wgt,
    uint32_t* s_weq, uint32_t* s_st, int32_t* s_out) {
  uint32_t gm = 0u, em = 0u;
#pragma unroll
  for (int it = 0; it < kMaxU; ++it) {
    if (it < wi) {
      auto chk = [&](uint64_t p, int b) {
        if (p) {
          const uint32_t k = static_cast<uint32_t>(p >> 32);
          if (ta || (ex_hi ? (k >= piv) : (k > piv))) gm |= (1u << b);
          else if (!ex_hi && k == piv) em |= (1u << b);
        }
      };
      chk(u[it].x, it * 2);
      chk(u[it].y, it * 2 + 1);
    }
  }
  const uint32_t mgt = __popc(gm), meq = __popc(em);
  idx_wtot_pair<kT>(mgt, meq, warp, lane, s_wgt, s_weq, &s_st[2], &s_st[3]);
  auto store_id = [&](uint32_t pos, int32_t id) {
    if constexpr (SortAsc) s_out[idx_p32(static_cast<int32_t>(pos))] = id;
    else s_out[pos] = id;
  };
  uint32_t gp = s_wgt[warp] + idx_wscan(mgt, lane) - mgt;
  if (gm) {
#pragma unroll
    for (int it = 0; it < kMaxU; ++it) {
      if ((gm & (1u << (it * 2))) && gp < gtot)
        store_id(gp++, static_cast<int32_t>(u[it].x & 0xFFFFFFFFu));
      if ((gm & (1u << (it * 2 + 1))) && gp < gtot)
        store_id(gp++, static_cast<int32_t>(u[it].y & 0xFFFFFFFFu));
    }
  }
  if (eneed > 0u) {
    uint32_t wep = s_weq[warp];
#pragma unroll
    for (int it = 0; it < kMaxU; ++it) {
      if (it < wi && wep < eneed) {
        const uint32_t e2 = (em >> (it * 2)) & 3u;
        if (!__any_sync(0xFFFFFFFFu, e2 != 0u)) continue;
        const uint32_t ce = __popc(e2), ie = idx_wscan(ce, lane);
        uint32_t ep = wep + ie - ce;
        wep += __shfl_sync(0xFFFFFFFFu, ie, 31);
        if ((e2 & 1u) && ep < eneed)
          store_id(gtot + (ep++), static_cast<int32_t>(u[it].x & 0xFFFFFFFFu));
        if ((e2 & 2u) && ep < eneed)
          store_id(gtot + (ep++), static_cast<int32_t>(u[it].y & 0xFFFFFFFFu));
      }
    }
  }
  __syncthreads();
  return min(s_st[2], gtot) + min(s_st[3], eneed);
}

template <int kT>
__device__ __forceinline__ void idx_merge_flush_unsorted(
    const int32_t* s_out, int32_t* orow, uint32_t wr, int32_t topk, int tid) {
  const uint32_t tgt = static_cast<uint32_t>(topk);
  if (((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u) && ((topk & 3) == 0)) {
    for (uint32_t p4 = static_cast<uint32_t>(tid << 2); p4 < tgt;
         p4 += static_cast<uint32_t>(kT << 2)) {
      reinterpret_cast<int4*>(orow)[p4 >> 2] = make_int4(
          (p4 + 0u < wr) ? s_out[p4 + 0u] : -1,
          (p4 + 1u < wr) ? s_out[p4 + 1u] : -1,
          (p4 + 2u < wr) ? s_out[p4 + 2u] : -1,
          (p4 + 3u < wr) ? s_out[p4 + 3u] : -1);
    }
  } else {
    for (uint32_t p = tid; p < tgt; p += kT) orow[p] = (p < wr) ? s_out[p] : -1;
  }
}

// ============================================================================
// Global DCP Merge Prefill Kernels:
//   1. `mla_index_topk_merge_pf128_kernel<SortAsc>`: 128t (4 warps, 1 warp/bank
//      8-bit hist + z_cnt + Warp-128 bitonic sort, 5.2 KiB SMEM, 0B spill) for
//      total_in <= 2048 && topk <= 512 (Stage-2 4x512 -> 512 exact!).
//   2. `mla_index_topk_merge_pf512_kernel<SortAsc>`: 512t (16 warps, 10-bit
//      4-bank + 6-bit + z_cnt + Warp-64 0-BC bitonic sort, 0B spill) for
//      total_in <= 8192 && topk <= 2048 (Stage-2 4x2048 -> 2048 exact!).
// ============================================================================
template <bool SortAsc>
__global__ __launch_bounds__(128, 6) void mla_index_topk_merge_pf128_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64,
    int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size,
    int32_t topk) {
  constexpr int kT = 128, kW = 4;
  __shared__ union {
    uint32_t h8[4][256];
    int32_t out_s[528];
  } s_mem;
  __shared__ uint32_t s_h8_2[256], s_wgt[4], s_weq[4], s_st[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5,
            lane = tid & 31;
#pragma unroll
  for (int i = tid; i < 256; i += kT)
    reinterpret_cast<uint4*>(s_mem.h8)[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 64)
    reinterpret_cast<uint4*>(s_h8_2)[tid] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 4) s_st[tid] = 0u;

  const int32_t tp2 = topk >> 1, tot2 = dcp_size * tp2, mk2 = tp2 - 1;
  const int32_t sh2 = ((tp2 & (tp2 - 1)) == 0) ? idx_topk_pow2_shift(tp2) : -1;
  const int32_t w_per = (tot2 + kW - 1) / kW, wb = min(warp * w_per, tot2),
                we = min(wb + w_per, tot2), wi = (we - wb + 31) >> 5;
  const ulonglong2* bv2 =
      reinterpret_cast<const ulonglong2*>(gathered_pairs_u64);

  ulonglong2 u[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int32_t pi = wb + it * 32 + lane;
    if (pi < we) {
      const int32_t r = (sh2 >= 0) ? (pi >> sh2) : (pi / tp2);
      const int32_t j2 = (sh2 >= 0) ? (pi & mk2) : (pi - r * tp2);
      u[it] = __ldg(bv2 + (static_cast<int64_t>(r) * num_rows + row) * tp2 + j2);
    } else {
      u[it] = make_ulonglong2(0ull, 0ull);
    }
  }
  __syncthreads();

  {
    uint32_t z_cnt = 0u;
    uint32_t* mh = s_mem.h8[warp];  // 1 warp/bank: zero cross-warp contention!
    auto ap1 = [&](uint64_t p) {
      if (p) {
        const uint32_t k = static_cast<uint32_t>(p >> 32);
        if (k == 0x8000u) z_cnt += 1u;
        else atomicAdd(&mh[(k >> 8) & 0xFFu], 1u);
      }
    };
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      if (it < wi) { ap1(u[it].x); ap1(u[it].y); }
    }
    z_cnt = idx_wsum(z_cnt);
    if (lane == 0 && z_cnt) mh[0x80u] += z_cnt;
  }
  __syncthreads();

  const uint32_t tgt = static_cast<uint32_t>(topk);
  const uint32_t b0 = 255u - static_cast<uint32_t>(tid << 1), b1 = b0 - 1u;
  const uint32_t c0 =
      s_mem.h8[0][b0] + s_mem.h8[1][b0] + s_mem.h8[2][b0] + s_mem.h8[3][b0];
  const uint32_t c1 =
      s_mem.h8[0][b1] + s_mem.h8[1][b1] + s_mem.h8[2][b1] + s_mem.h8[3][b1];
  const uint32_t val = c0 + c1, inc = idx_wscan(val, lane);
  if (lane == 31) s_wgt[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wc = (lane < 4) ? s_wgt[lane] : 0u;
    const uint32_t wi4 = idx_wscan<4>(wc, lane);
    if (lane < 4) s_wgt[lane] = wi4 - wc;
    if (lane == 3) s_st[2] = wi4;
  }
  __syncthreads();
  const uint32_t ti = inc + s_wgt[warp], te = ti - val;
  if (s_st[2] > tgt && te < tgt && ti >= tgt) {
    if (te + c0 >= tgt) {
      s_st[0] = b0; s_st[1] = tgt - te; s_st[3] = c0;
    } else {
      s_st[0] = b1; s_st[1] = tgt - (te + c0); s_st[3] = c1;
    }
  }
  __syncthreads();

  const bool ta = (s_st[2] <= tgt), ex8 = (!ta) && (s_st[1] == s_st[3]);
  const uint32_t p8 = s_st[0], r8 = s_st[1];
  uint32_t piv = ex8 ? (p8 << 8) : 0u, gtot = tgt, eneed = 0u;
  if (!ta && !ex8) {
    uint32_t z2 = 0u;
    auto ap2 = [&](uint64_t p) {
      if (p) {
        const uint32_t k = static_cast<uint32_t>(p >> 32);
        if ((k >> 8) == p8) {
          if (k == 0x8000u) z2 += 1u;
          else atomicAdd(&s_h8_2[k & 0xFFu], 1u);
        }
      }
    };
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      if (it < wi) { ap2(u[it].x); ap2(u[it].y); }
    }
    z2 = idx_wsum(z2);
    if (lane == 0 && z2) atomicAdd(&s_h8_2[0], z2);
    __syncthreads();
    const uint32_t s0 = s_h8_2[b0], s1 = s_h8_2[b1], sv2 = s0 + s1;
    const uint32_t inc2 = idx_wscan(sv2, lane);
    if (lane == 31) s_wgt[warp] = inc2;
    __syncthreads();
    if (warp == 0) {
      const uint32_t wc = (lane < 4) ? s_wgt[lane] : 0u;
      const uint32_t wi4 = idx_wscan<4>(wc, lane);
      if (lane < 4) s_wgt[lane] = wi4 - wc;
    }
    __syncthreads();
    const uint32_t ti2 = inc2 + s_wgt[warp], te2 = ti2 - sv2;
    if (te2 < r8 && ti2 >= r8) {
      if (te2 + s0 >= r8) { s_st[0] = (p8 << 8) | b0; s_st[1] = r8 - te2; }
      else { s_st[0] = (p8 << 8) | b1; s_st[1] = r8 - (te2 + s0); }
    }
    __syncthreads();
    piv = s_st[0];
    eneed = s_st[1];
    gtot = tgt - eneed;
  }

  const uint32_t wr = idx_merge_emit_u2<kT, 8, SortAsc>(
      u, wi, ta, ex8, piv, gtot, eneed, warp, lane, s_wgt, s_weq, s_st,
      s_mem.out_s);
  int32_t* orow = out_topk_i32 + static_cast<int64_t>(row) * topk;
  if constexpr (SortAsc) {
    idx_smem_bitonic_sort_w128_padded_out(s_mem.out_s, orow, wr, topk, tid,
                                          warp, lane);
  } else {
    idx_merge_flush_unsorted<kT>(s_mem.out_s, orow, wr, topk, tid);
  }
}

template <bool SortAsc, int kMaxU, int kH10Banks>
__global__ __launch_bounds__(512, 2) void mla_index_topk_merge_pf512_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64,
    int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size,
    int32_t topk) {
  constexpr int kT = 512, kW = 16;
  __shared__ union {
    uint32_t h10[kH10Banks][1024];
    int32_t out_s[2112];  // 2048 + 64 padding for 0-BC Warp-64 sort!
  } s_mem;
  __shared__ uint32_t s_h6[64], s_wgt[kW], s_weq[kW], s_st[4];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5,
            lane = tid & 31;
#pragma unroll
  for (int i = tid; i < kH10Banks * 256; i += kT)
    reinterpret_cast<uint4*>(s_mem.h10)[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 64) s_h6[tid] = 0u;
  if (tid < 4) s_st[tid] = 0u;

  const int32_t tp2 = topk >> 1, tot2 = dcp_size * tp2, mk2 = tp2 - 1;
  const int32_t sh2 = ((tp2 & (tp2 - 1)) == 0) ? idx_topk_pow2_shift(tp2) : -1;
  const int32_t w_per = (tot2 + kW - 1) / kW, wb = min(warp * w_per, tot2),
                we = min(wb + w_per, tot2), wi = (we - wb + 31) >> 5;
  const ulonglong2* bv2 =
      reinterpret_cast<const ulonglong2*>(gathered_pairs_u64);
  ulonglong2 u[kMaxU];
#pragma unroll
  for (int it = 0; it < kMaxU; ++it) {
    const int32_t pi = wb + it * 32 + lane;
    if (pi < we) {
      const int32_t r = (sh2 >= 0) ? (pi >> sh2) : (pi / tp2);
      const int32_t j2 = (sh2 >= 0) ? (pi & mk2) : (pi - r * tp2);
      u[it] = __ldg(bv2 + (static_cast<int64_t>(r) * num_rows + row) * tp2 + j2);
    } else {
      u[it] = make_ulonglong2(0ull, 0ull);
    }
  }
  __syncthreads();

  {
    uint32_t z_cnt = 0u;
    uint32_t* mh = s_mem.h10[warp & (kH10Banks - 1)];
    auto ap1 = [&](uint64_t p) {
      if (p) {
        const uint32_t k = static_cast<uint32_t>(p >> 32);
        if (k == 0x8000u) z_cnt += 1u;
        else atomicAdd(&mh[(k >> 6) & 0x3FFu], 1u);
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxU; ++it) {
      if (it < wi) { ap1(u[it].x); ap1(u[it].y); }
    }
    z_cnt = idx_wsum(z_cnt);
    if (lane == 0 && z_cnt) atomicAdd(&mh[0x200u], z_cnt);
  }
  __syncthreads();

  const uint32_t b1 = 1023u - (tid << 1), b0 = b1 - 1u,
                 tgt = static_cast<uint32_t>(topk);
  uint32_t c1 = 0u, c0 = 0u;
#pragma unroll
  for (int g = 0; g < kH10Banks; ++g) {
    c1 += s_mem.h10[g][b1];
    c0 += s_mem.h10[g][b0];
  }
  const uint32_t val = c1 + c0, inc = idx_wscan(val, lane);
  if (lane == 31) s_wgt[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wc = (lane < kW) ? s_wgt[lane] : 0u;
    const uint32_t wi_w = idx_wscan<kW>(wc, lane);
    if (lane < kW) s_wgt[lane] = wi_w - wc;
    if (lane == kW - 1) s_st[2] = wi_w;
  }
  __syncthreads();
  const uint32_t ti = inc + s_wgt[warp], te = ti - val;
  if (s_st[2] > tgt && te < tgt && ti >= tgt) {
    if (te + c1 >= tgt) {
      s_st[0] = b1; s_st[1] = tgt - te; s_st[3] = c1;
    } else {
      s_st[0] = b0; s_st[1] = tgt - (te + c1); s_st[3] = c0;
    }
  }
  __syncthreads();

  const bool ta = (s_st[2] <= tgt), ex10 = (!ta) && (s_st[1] == s_st[3]);
  const uint32_t p10 = s_st[0], r6 = s_st[1];
  uint32_t piv = ex10 ? (p10 << 6) : 0u, gtot = tgt, eneed = 0u;
  if (!ta && !ex10) {
    uint32_t z2 = 0u;
    auto ap2 = [&](uint64_t p) {
      if (p) {
        const uint32_t k = static_cast<uint32_t>(p >> 32);
        if ((k >> 6) == p10) {
          if (k == 0x8000u) z2 += 1u;
          else atomicAdd(&s_h6[k & 63u], 1u);
        }
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxU; ++it) {
      if (it < wi) { ap2(u[it].x); ap2(u[it].y); }
    }
    z2 = idx_wsum(z2);
    if (lane == 0 && z2) atomicAdd(&s_h6[0], z2);
    __syncthreads();
    idx_sel64_1w(s_h6, p10, r6, warp, lane, s_st);
    piv = s_st[0];
    eneed = s_st[1];
    gtot = tgt - eneed;
  }

  const uint32_t wr = idx_merge_emit_u2<kT, kMaxU, SortAsc>(
      u, wi, ta, ex10, piv, gtot, eneed, warp, lane, s_wgt, s_weq, s_st,
      s_mem.out_s);
  int32_t* orow = out_topk_i32 + static_cast<int64_t>(row) * topk;
  if constexpr (SortAsc) {
    idx_smem_bitonic_sort_w64_padded_out<kT>(s_mem.out_s, orow, wr, topk, tid,
                                             warp, lane);
  } else {
    idx_merge_flush_unsorted<kT>(s_mem.out_s, orow, wr, topk, tid);
  }
}

}  // namespace

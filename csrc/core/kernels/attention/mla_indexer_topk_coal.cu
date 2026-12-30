// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: 4-CTA/tok Coalesced-SMEM DirectPush DCP=4
// MLA Indexer Top-K Local + Global Merge (Zero MATCH.ANY, Zero lmem Spill).
// STRICT HYGIENE: Portable csrc/core/ (zero arch-specific MMA PTX), lmem == 0.

#include "comm/nvlink_comm_common.cuh"
#include "onecat/ops_attention_mla.h"

#include <cstdint>

namespace {

// Per-token double-buffered L2 scratch for 4-CTA/tok TopK (16,768 B/token).
// Zero-initialize once; self-cleaning across infinite CUDA-Graph replays.
struct alignas(128) Mcta4TopkScratch {
  uint32_t hist11[2][2048];
  uint32_t hist5[2][32];
  uint32_t done1[2];
  uint32_t done2[2];
  uint32_t done3[2];
  uint32_t emit_gt[2];
  uint32_t emit_eq[2];
  uint32_t gen;
  uint32_t pad[21];
};

static_assert(sizeof(Mcta4TopkScratch) <= 17408u,
              "Mcta4TopkScratch must fit within 17408 B per-row contract");

static __device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

// Inline-PTX barrier spin loop (immune to PTXAS 12.8 dead-loop elimination).
static __device__ __forceinline__ void spin_wait_ge(uint32_t* p,
                                                    uint32_t target) {
  asm volatile(
      "{\n\t"
      ".reg .pred %%p;\n\t"
      ".reg .u32 %%v;\n\t"
      "L_spin_%=:\n\t"
      "ld.acquire.gpu.global.u32 %%v, [%0];\n\t"
      "setp.lt.u32 %%p, %%v, %1;\n\t"
      "@%%p bra L_spin_%=;\n\t"
      "}"
      :
      : "l"(p), "r"(target)
      : "memory");
}

static __device__ __forceinline__ void st_cg_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.global.cg.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

// Every valid u64 pair has high 32-bit word ord_key <= 0xFFFF (never
// 0x7F7F7F7Fu) and low 32-bit word global token position < 2^30 (never
// 0x7F7F7F7Fu); padded pairs are 0ull (never 0x7F7F7F7Fu).
static __device__ __forceinline__ bool ll_u64_empty_7f(uint4 v) {
  return (v.x == 0x7F7F7F7Fu) || (v.y == 0x7F7F7F7Fu) ||
         (v.z == 0x7F7F7F7Fu) || (v.w == 0x7F7F7F7Fu);
}

static __device__ __forceinline__ uint32_t fp16_to_ord_key(uint32_t raw) {
  if (raw == 0xFC00u || (raw & 0x7FFFu) > 0x7C00u) return 0u;
  return (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
}

template <int kThreads>
static __device__ __forceinline__ void fast_cta_scan_pair(
    uint32_t a, uint32_t b, int warp, int lane,
    uint32_t* s_wa, uint32_t* s_wb, uint32_t* s_ta, uint32_t* s_tb,
    uint32_t& out_a, uint32_t& out_b) {
  constexpr int kWarps = kThreads >> 5;
  uint32_t ia = a;
  uint32_t ib = b;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t na = __shfl_up_sync(0xFFFFFFFFu, ia, off);
    const uint32_t nb = __shfl_up_sync(0xFFFFFFFFu, ib, off);
    if (lane >= off) {
      ia += na;
      ib += nb;
    }
  }
  if (lane == 31) {
    s_wa[warp] = ia;
    s_wb[warp] = ib;
  }
  __syncthreads();
  const uint32_t wa = (lane < kWarps) ? s_wa[lane] : 0u;
  const uint32_t wb = (lane < kWarps) ? s_wb[lane] : 0u;
  uint32_t wia = wa;
  uint32_t wib = wb;
#pragma unroll
  for (int off = 1; off < kWarps; off <<= 1) {
    const uint32_t na = __shfl_up_sync(0xFFFFFFFFu, wia, off);
    const uint32_t nb = __shfl_up_sync(0xFFFFFFFFu, wib, off);
    if (lane >= off) {
      wia += na;
      wib += nb;
    }
  }
  const uint32_t w_exc_a = __shfl_sync(0xFFFFFFFFu, wia - wa, warp);
  const uint32_t w_exc_b = __shfl_sync(0xFFFFFFFFu, wib - wb, warp);
  if (warp == 0 && lane == kWarps - 1) {
    *s_ta = wia;
    *s_tb = wib;
  }
  out_a = w_exc_a + (ia - a);
  out_b = w_exc_b + (ib - b);
}

static __device__ __forceinline__ void fast_select_2048_512t(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t target, int warp, int lane, uint32_t* s_w, uint32_t* s_state) {
  const uint32_t val = (v0 + v1) + (v2 + v3);
  uint32_t inc = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  if (lane == 31) s_w[warp] = inc;
  __syncthreads();
  const uint32_t wc = (lane < 16) ? s_w[lane] : 0u;
  uint32_t winc = wc;
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
    if (lane >= off) winc += n;
  }
  const uint32_t wexc = __shfl_sync(0xFFFFFFFFu, winc - wc, warp);
  const uint32_t base = wexc + (inc - val);
  if (base < target && base + val >= target) {
    uint32_t c = base;
    if (c + v0 >= target) {
      s_state[0] = b0;
      s_state[1] = target - c;
      s_state[2] = (c + v0 == target) ? 1u : 0u;
    } else if ((c += v0, c + v1 >= target)) {
      s_state[0] = b1;
      s_state[1] = target - c;
      s_state[2] = (c + v1 == target) ? 1u : 0u;
    } else if ((c += v1, c + v2 >= target)) {
      s_state[0] = b2;
      s_state[1] = target - c;
      s_state[2] = (c + v2 == target) ? 1u : 0u;
    } else {
      c += v2;
      s_state[0] = b3;
      s_state[1] = target - c;
      s_state[2] = (c + v3 == target) ? 1u : 0u;
    }
  }
  if (warp == 0 && lane == 15) s_state[3] = winc;
}

template <bool DIRECT_PUSH, int kCtasPerTok = 4>
__global__ __launch_bounds__(512, 2)
void mla_index_topk_local_mcta4_coal_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_logical_blocks,
    const int32_t* __restrict__ owned_counts,
    uint64_t* __restrict__ out_pairs,
    const onecat::comm::P2PDevTable* __restrict__ push_tbl,
    Mcta4TopkScratch* __restrict__ scratch_arr,
    int score_stride, int max_owned_blocks, int topk, int rank) {
  constexpr size_t kChanStrideU4 = onecat::comm::kPushMaxElems >> 3;
  const int c = static_cast<int>(blockIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ union {
    uint32_t hist[2048];
    uint64_t pairs[2048];
  } s_mem;
  __shared__ uint32_t s_hist5[32];
  __shared__ uint32_t s_w1[16];
  __shared__ uint32_t s_w2[16];
  __shared__ uint32_t s_state[11];

  Mcta4TopkScratch* sc = scratch_arr + tok;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t* seq_olb =
      (seq >= 0) ? (owned_logical_blocks +
                    static_cast<size_t>(seq) * max_owned_blocks)
                 : nullptr;

  if (tid < 11) s_state[tid] = 0u;
  if (tid == 0) {
    s_state[6] = ld_acq_gpu_u32(&sc->gen);
    if constexpr (DIRECT_PUSH) {
      s_state[9] = ld_acq_gpu_u32(push_tbl->push_gen);
    }
    const int32_t pos = __ldg(positions + tok);
    const int32_t vis_limit = (pos >= 0) ? (pos + 1) : 0;
    const int32_t n_owned_blks =
        (seq >= 0) ? min(__ldg(owned_counts + seq), max_owned_blocks) : 0;
    const int32_t n_local_raw = min(n_owned_blks * 16, score_stride);
    int32_t n_local_calc = 0;
    if (seq >= 0 && vis_limit > 0 && n_local_raw > 0) {
      int32_t lo = 0;
      int32_t hi = (n_local_raw + 15) >> 4;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if ((__ldg(seq_olb + mid) << 4) < vis_limit) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lo > 0) {
        const int32_t last = lo - 1;
        const int32_t lb_last = __ldg(seq_olb + last);
        n_local_calc =
            min(n_local_raw,
                (last << 4) + min(16, vis_limit - (lb_last << 4)));
      }
    }
    s_state[10] = static_cast<uint32_t>(n_local_calc);
  }
  s_mem.hist[tid] = 0u;
  s_mem.hist[tid + 512] = 0u;
  s_mem.hist[tid + 1024] = 0u;
  s_mem.hist[tid + 1536] = 0u;
  if (tid < 32) s_hist5[tid] = 0u;
  __syncthreads();

  const uint32_t g = s_state[6];
  const uint32_t slot = g & 1u;
  const uint32_t next = slot ^ 1u;
  const int n_local = static_cast<int>(s_state[10]);

  onecat::comm::st_cg_u32(&sc->hist11[next][c * 512 + tid], 0u);
  if (c == 0) {
    if (tid < 32) onecat::comm::st_cg_u32(&sc->hist5[next][tid], 0u);
    if (tid == 0) {
      onecat::comm::st_cg_u32(&sc->done1[next], 0u);
      onecat::comm::st_cg_u32(&sc->done2[next], 0u);
      onecat::comm::st_cg_u32(&sc->done3[next], 0u);
      onecat::comm::st_cg_u32(&sc->emit_gt[next], 0u);
      onecat::comm::st_cg_u32(&sc->emit_eq[next], 0u);
    }
  }

  const int total_v4 = (n_local + 7) >> 3;
  const uint4* score_v4 = reinterpret_cast<const uint4*>(
      scores + static_cast<size_t>(tok) * score_stride);

  const int v4_per_cta = (total_v4 + kCtasPerTok - 1) / kCtasPerTok;
  const int v4_beg = c * v4_per_cta;
  const int v4_end = min(total_v4, v4_beg + v4_per_cta);
  const int v4_cnt = (v4_end > v4_beg) ? (v4_end - v4_beg) : 0;

  const bool fast_1v4 = (v4_cnt <= 512);
  uint4 rv0 = make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
  const int my_vi = v4_beg + tid;

  auto mask_tail_v4 = [&](uint4& v, int vi) {
    const int base = vi << 3;
    if (base + 8 > n_local) {
      const int rem = n_local - base;
      uint16_t* h = reinterpret_cast<uint16_t*>(&v);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= rem) h[i] = 0xFC00u;
      }
    }
  };

  if (fast_1v4 && tid < v4_cnt) {
    rv0 = __ldg(score_v4 + my_vi);
    mask_tail_v4(rv0, my_vi);
  }

  auto add11 = [&](uint32_t u) {
    const uint32_t k0 = fp16_to_ord_key(u & 0xFFFFu);
    const uint32_t k1 = fp16_to_ord_key(u >> 16);
    if (k0 != 0u) atomicAdd(&s_mem.hist[k0 >> 5], 1u);
    if (k1 != 0u) atomicAdd(&s_mem.hist[k1 >> 5], 1u);
  };

  if (fast_1v4) {
    if (tid < v4_cnt) {
      add11(rv0.x);
      add11(rv0.y);
      add11(rv0.z);
      add11(rv0.w);
    }
  } else {
    for (int vi = v4_beg + tid; vi < v4_end; vi += 512) {
      uint4 v = __ldg(score_v4 + vi);
      mask_tail_v4(v, vi);
      add11(v.x);
      add11(v.y);
      add11(v.z);
      add11(v.w);
    }
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int b = tid + i * 512;
    const uint32_t cnt = s_mem.hist[b];
    if (cnt != 0u) atomicAdd(&sc->hist11[slot][b], cnt);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    atomicAdd(&sc->done1[slot], 1u);
    spin_wait_ge(&sc->done1[slot], static_cast<uint32_t>(kCtasPerTok));
  }
  __syncthreads();

  const uint32_t b0 = 2047u - static_cast<uint32_t>(tid * 4 + 0);
  const uint32_t b1 = b0 - 1u;
  const uint32_t b2 = b0 - 2u;
  const uint32_t b3 = b0 - 3u;
  fast_select_2048_512t(
      ld_acq_gpu_u32(&sc->hist11[slot][b0]),
      ld_acq_gpu_u32(&sc->hist11[slot][b1]),
      ld_acq_gpu_u32(&sc->hist11[slot][b2]),
      ld_acq_gpu_u32(&sc->hist11[slot][b3]), b0, b1, b2, b3,
      static_cast<uint32_t>(topk), warp, lane, s_w1, s_state);
  __syncthreads();

  const uint32_t total_valid = s_state[3];
  const bool take_all = (total_valid <= static_cast<uint32_t>(topk));
  uint32_t pivot = 0u;
  uint32_t eq_need = 0u;
  uint32_t gt_total = total_valid;
  const uint32_t pivot11 = s_state[0];
  const uint32_t rem5 = s_state[1];
  const bool exact_11 = (!take_all && s_state[2] != 0u);

  if (exact_11) {
    pivot = (pivot11 << 5);
    eq_need = 0u;
    gt_total = static_cast<uint32_t>(topk);
  } else if (!take_all) {
    auto add5 = [&](uint32_t u) {
      const uint32_t k0 = fp16_to_ord_key(u & 0xFFFFu);
      const uint32_t k1 = fp16_to_ord_key(u >> 16);
      if (k0 != 0u && (k0 >> 5) == pivot11) atomicAdd(&s_hist5[k0 & 31u], 1u);
      if (k1 != 0u && (k1 >> 5) == pivot11) atomicAdd(&s_hist5[k1 & 31u], 1u);
    };
    if (fast_1v4) {
      if (tid < v4_cnt) {
        add5(rv0.x);
        add5(rv0.y);
        add5(rv0.z);
        add5(rv0.w);
      }
    } else {
      for (int vi = v4_beg + tid; vi < v4_end; vi += 512) {
        uint4 v = __ldg(score_v4 + vi);
        mask_tail_v4(v, vi);
        add5(v.x);
        add5(v.y);
        add5(v.z);
        add5(v.w);
      }
    }
    __syncthreads();
    if (tid < 32 && s_hist5[tid] != 0u) {
      atomicAdd(&sc->hist5[slot][tid], s_hist5[tid]);
    }
    if (tid < 32) __threadfence();
    __syncthreads();
    if (tid == 0) {
      atomicAdd(&sc->done2[slot], 1u);
      spin_wait_ge(&sc->done2[slot], static_cast<uint32_t>(kCtasPerTok));
    }
    __syncthreads();
    if (warp == 0) {
      const uint32_t b5 = 31u - static_cast<uint32_t>(lane);
      const uint32_t c5 = ld_acq_gpu_u32(&sc->hist5[slot][b5]);
      uint32_t inc5 = c5;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc5, off);
        if (lane >= off) inc5 += n;
      }
      const uint32_t exc5 = inc5 - c5;
      if (exc5 < rem5 && inc5 >= rem5) {
        s_state[0] = (pivot11 << 5) | b5;
        s_state[1] = rem5 - exc5;
      }
    }
    __syncthreads();
    pivot = s_state[0];
    eq_need = s_state[1];
    gt_total = static_cast<uint32_t>(topk) - eq_need;
  }

  uint32_t gm0 = 0u;
  uint32_t em0 = 0u;
  auto chk_u4 = [&](uint4 v, uint32_t& gm, uint32_t& em) {
    auto c1 = [&](uint32_t raw, uint32_t bit) {
      const uint32_t k = fp16_to_ord_key(raw);
      if (k != 0u) {
        if (take_all || (exact_11 ? (k >= pivot) : (k > pivot))) {
          gm |= (1u << bit);
        } else if (!exact_11 && k == pivot) {
          em |= (1u << bit);
        }
      }
    };
    c1(v.x & 0xFFFFu, 0u);
    c1(v.x >> 16, 1u);
    c1(v.y & 0xFFFFu, 2u);
    c1(v.y >> 16, 3u);
    c1(v.z & 0xFFFFu, 4u);
    c1(v.z >> 16, 5u);
    c1(v.w & 0xFFFFu, 6u);
    c1(v.w >> 16, 7u);
  };

  uint32_t my_gt_cnt = 0u;
  uint32_t my_eq_cnt = 0u;
  if (fast_1v4) {
    if (tid < v4_cnt) {
      chk_u4(rv0, gm0, em0);
      my_gt_cnt = static_cast<uint32_t>(__popc(gm0));
      my_eq_cnt = static_cast<uint32_t>(__popc(em0));
    }
  } else {
    for (int vi = v4_beg + tid; vi < v4_end; vi += 512) {
      uint4 v = __ldg(score_v4 + vi);
      mask_tail_v4(v, vi);
      uint32_t gm = 0u;
      uint32_t em = 0u;
      chk_u4(v, gm, em);
      my_gt_cnt += static_cast<uint32_t>(__popc(gm));
      my_eq_cnt += static_cast<uint32_t>(__popc(em));
    }
  }

  uint32_t gt_pos, eq_pos;
  fast_cta_scan_pair<512>(my_gt_cnt, my_eq_cnt, warp, lane, s_w1, s_w2,
                          &s_state[4], &s_state[5], gt_pos, eq_pos);
  __syncthreads();
  if (tid == 0) {
    const uint32_t cta_gt = s_state[4];
    const uint32_t cta_eq = s_state[5];
    s_state[7] = (cta_gt > 0u) ? atomicAdd(&sc->emit_gt[slot], cta_gt) : 0u;
    s_state[8] = (cta_eq > 0u) ? atomicAdd(&sc->emit_eq[slot], cta_eq) : 0u;
  }
  __syncthreads();

  const uint32_t cta_gt = s_state[4];
  const uint32_t gt_base = s_state[7];
  const uint32_t eq_base = s_state[8];
  const uint32_t cta_eq_keep =
      (eq_base < eq_need) ? min(s_state[5], eq_need - eq_base) : 0u;

  uint32_t loc_gt = gt_pos;
  uint32_t loc_eq = eq_pos;
  auto emit_v4_smem = [&](uint4 v, uint32_t gm, uint32_t em, int vi) {
    if ((gm != 0u) || (em != 0u && loc_eq < cta_eq_keep)) {
      const int c0 = vi << 3;
      const int32_t gid_base = __ldg(seq_olb + (c0 >> 4)) * 16 + (c0 & 15);
      auto eb = [&](uint32_t raw, uint32_t bit) {
        if ((gm & (1u << bit)) != 0u) {
          s_mem.pairs[loc_gt++] =
              (static_cast<uint64_t>(fp16_to_ord_key(raw)) << 32) |
              static_cast<uint32_t>(gid_base + static_cast<int>(bit));
        } else if ((em & (1u << bit)) != 0u && loc_eq < cta_eq_keep) {
          s_mem.pairs[cta_gt + (loc_eq++)] =
              (static_cast<uint64_t>(fp16_to_ord_key(raw)) << 32) |
              static_cast<uint32_t>(gid_base + static_cast<int>(bit));
        }
      };
      eb(v.x & 0xFFFFu, 0u);
      eb(v.x >> 16, 1u);
      eb(v.y & 0xFFFFu, 2u);
      eb(v.y >> 16, 3u);
      eb(v.z & 0xFFFFu, 4u);
      eb(v.z >> 16, 5u);
      eb(v.w & 0xFFFFu, 6u);
      eb(v.w >> 16, 7u);
    }
  };

  if (fast_1v4) {
    if (tid < v4_cnt) emit_v4_smem(rv0, gm0, em0, my_vi);
  } else {
    for (int vi = v4_beg + tid; vi < v4_end; vi += 512) {
      uint4 v = __ldg(score_v4 + vi);
      mask_tail_v4(v, vi);
      uint32_t gm = 0u;
      uint32_t em = 0u;
      chk_u4(v, gm, em);
      emit_v4_smem(v, gm, em, vi);
    }
  }
  __syncthreads();

  uint64_t* const p0 = out_pairs + static_cast<size_t>(tok) * topk;
  uint64_t* p1 = nullptr;
  uint64_t* p2 = nullptr;
  uint64_t* p3 = nullptr;
  if constexpr (DIRECT_PUSH) {
    const uint32_t pslot = (s_state[9] + 1u) & 1u;
    const size_t pair_off =
        (static_cast<size_t>(rank) * kChanStrideU4) * 2u +
        static_cast<size_t>(tok) * static_cast<size_t>(topk);
    p1 = static_cast<uint64_t*>(push_tbl->push_buf[pslot][(rank + 1) & 3]) +
         pair_off;
    p2 = static_cast<uint64_t*>(push_tbl->push_buf[pslot][(rank + 2) & 3]) +
         pair_off;
    p3 = static_cast<uint64_t*>(push_tbl->push_buf[pslot][(rank + 3) & 3]) +
         pair_off;
  }
  for (uint32_t i = static_cast<uint32_t>(tid); i < cta_gt; i += 512u) {
    const uint64_t val = s_mem.pairs[i];
    const uint32_t dst_i = gt_base + i;
    p0[dst_i] = val;
    if constexpr (DIRECT_PUSH) {
      st_cg_u64(p1 + dst_i, val);
      st_cg_u64(p2 + dst_i, val);
      st_cg_u64(p3 + dst_i, val);
    }
  }
  for (uint32_t i = static_cast<uint32_t>(tid); i < cta_eq_keep; i += 512u) {
    const uint64_t val = s_mem.pairs[cta_gt + i];
    const uint32_t dst_i = gt_total + eq_base + i;
    p0[dst_i] = val;
    if constexpr (DIRECT_PUSH) {
      st_cg_u64(p1 + dst_i, val);
      st_cg_u64(p2 + dst_i, val);
      st_cg_u64(p3 + dst_i, val);
    }
  }
  if (take_all && c == 0) {
    for (uint32_t i = total_valid + static_cast<uint32_t>(tid);
         i < static_cast<uint32_t>(topk); i += 512u) {
      p0[i] = 0ull;
      if constexpr (DIRECT_PUSH) {
        st_cg_u64(p1 + i, 0ull);
        st_cg_u64(p2 + i, 0ull);
        st_cg_u64(p3 + i, 0ull);
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&sc->done3[slot], 1u) ==
        static_cast<uint32_t>(kCtasPerTok - 1)) {
      onecat::comm::st_cg_u32(&sc->gen, g + 1u);
    }
  }
}

template <bool DIRECT_RECV, int kCtasPerTok = 4>
__global__ __launch_bounds__(512, 2)
void mla_index_topk_merge_mcta4_coal_kernel(
    const onecat::comm::P2PDevTable* __restrict__ push_tbl,
    const uint64_t* __restrict__ ag_pairs,
    int32_t* __restrict__ out_indices,
    Mcta4TopkScratch* __restrict__ scratch_arr,
    int num_tokens, int topk, int rank) {
  constexpr size_t kChanStrideU4 = onecat::comm::kPushMaxElems >> 3;
  const int r = static_cast<int>(blockIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_hist5[32];
  __shared__ uint32_t s_w1[16];
  __shared__ uint32_t s_w2[16];
  __shared__ uint32_t s_state[10];

  Mcta4TopkScratch* sc = scratch_arr + tok;

  if (tid < 10) s_state[tid] = 0u;
  if (tid == 0) {
    s_state[6] = ld_acq_gpu_u32(&sc->gen);
    if constexpr (DIRECT_RECV) {
      s_state[9] = ld_acq_gpu_u32(push_tbl->push_gen) + 1u;
    }
  }
  s_hist[tid] = 0u;
  s_hist[tid + 512] = 0u;
  s_hist[tid + 1024] = 0u;
  s_hist[tid + 1536] = 0u;
  if (tid < 32) s_hist5[tid] = 0u;
  __syncthreads();

  const uint32_t g = s_state[6];
  const uint32_t slot = g & 1u;
  const uint32_t next = slot ^ 1u;

  onecat::comm::st_cg_u32(&sc->hist11[next][r * 512 + tid], 0u);
  if (r == 0) {
    if (tid < 32) onecat::comm::st_cg_u32(&sc->hist5[next][tid], 0u);
    if (tid == 0) {
      onecat::comm::st_cg_u32(&sc->done1[next], 0u);
      onecat::comm::st_cg_u32(&sc->done2[next], 0u);
      onecat::comm::st_cg_u32(&sc->done3[next], 0u);
      onecat::comm::st_cg_u32(&sc->emit_gt[next], 0u);
      onecat::comm::st_cg_u32(&sc->emit_eq[next], 0u);
    }
  }

  uint4 v0, v1;
  if constexpr (DIRECT_RECV) {
    if (r == rank) {
      const uint4* src = reinterpret_cast<const uint4*>(ag_pairs) +
                         static_cast<size_t>(tok) * (topk >> 1);
      v0 = __ldg(src + tid);
      v1 = __ldg(src + tid + 512);
    } else {
      const uint32_t pslot = s_state[9] & 1u;
      const size_t u4_off = static_cast<size_t>(r) * kChanStrideU4 +
                            static_cast<size_t>(tok) * (topk >> 1);
      uint4* const rx =
          static_cast<uint4*>(push_tbl->push_buf[pslot][rank]) + u4_off;
      const uint4 kEmpty =
          make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
      v0 = onecat::comm::ld_volatile_v4_u32(rx + tid);
      v1 = onecat::comm::ld_volatile_v4_u32(rx + tid + 512);
      for (uint32_t misses = 0u; ll_u64_empty_7f(v0);) {
        onecat::comm::spin_miss(push_tbl, misses);
        v0 = onecat::comm::ld_volatile_v4_u32(rx + tid);
      }
      onecat::comm::st_cg_v4_u32(rx + tid, kEmpty);
      for (uint32_t misses = 0u; ll_u64_empty_7f(v1);) {
        onecat::comm::spin_miss(push_tbl, misses);
        v1 = onecat::comm::ld_volatile_v4_u32(rx + tid + 512);
      }
      onecat::comm::st_cg_v4_u32(rx + tid + 512, kEmpty);
    }
  } else {
    const size_t u4_off =
        (static_cast<size_t>(r) * num_tokens + tok) * (topk >> 1);
    const uint4* src = reinterpret_cast<const uint4*>(ag_pairs) + u4_off;
    v0 = __ldg(src + tid);
    v1 = __ldg(src + tid + 512);
  }

  if (v0.y != 0u) atomicAdd(&s_hist[v0.y >> 5], 1u);
  if (v0.w != 0u) atomicAdd(&s_hist[v0.w >> 5], 1u);
  if (v1.y != 0u) atomicAdd(&s_hist[v1.y >> 5], 1u);
  if (v1.w != 0u) atomicAdd(&s_hist[v1.w >> 5], 1u);
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int b = tid + i * 512;
    const uint32_t cnt = s_hist[b];
    if (cnt != 0u) atomicAdd(&sc->hist11[slot][b], cnt);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    atomicAdd(&sc->done1[slot], 1u);
    spin_wait_ge(&sc->done1[slot], static_cast<uint32_t>(kCtasPerTok));
  }
  __syncthreads();

  const uint32_t b0 = 2047u - static_cast<uint32_t>(tid * 4 + 0);
  const uint32_t b1 = b0 - 1u;
  const uint32_t b2 = b0 - 2u;
  const uint32_t b3 = b0 - 3u;
  fast_select_2048_512t(
      ld_acq_gpu_u32(&sc->hist11[slot][b0]),
      ld_acq_gpu_u32(&sc->hist11[slot][b1]),
      ld_acq_gpu_u32(&sc->hist11[slot][b2]),
      ld_acq_gpu_u32(&sc->hist11[slot][b3]), b0, b1, b2, b3,
      static_cast<uint32_t>(topk), warp, lane, s_w1, s_state);
  __syncthreads();

  const uint32_t total_valid = s_state[3];
  const bool take_all = (total_valid <= static_cast<uint32_t>(topk));
  uint32_t pivot = 0u;
  uint32_t eq_need = 0u;
  uint32_t gt_total = total_valid;
  const uint32_t pivot11 = s_state[0];
  const uint32_t rem5 = s_state[1];
  const bool exact_11 = (!take_all && s_state[2] != 0u);

  if (exact_11) {
    pivot = (pivot11 << 5);
    eq_need = 0u;
    gt_total = static_cast<uint32_t>(topk);
  } else if (!take_all) {
    if (v0.y != 0u && (v0.y >> 5) == pivot11) atomicAdd(&s_hist5[v0.y & 31u], 1u);
    if (v0.w != 0u && (v0.w >> 5) == pivot11) atomicAdd(&s_hist5[v0.w & 31u], 1u);
    if (v1.y != 0u && (v1.y >> 5) == pivot11) atomicAdd(&s_hist5[v1.y & 31u], 1u);
    if (v1.w != 0u && (v1.w >> 5) == pivot11) atomicAdd(&s_hist5[v1.w & 31u], 1u);
    __syncthreads();
    if (tid < 32 && s_hist5[tid] != 0u) {
      atomicAdd(&sc->hist5[slot][tid], s_hist5[tid]);
    }
    if (tid < 32) __threadfence();
    __syncthreads();
    if (tid == 0) {
      atomicAdd(&sc->done2[slot], 1u);
      spin_wait_ge(&sc->done2[slot], static_cast<uint32_t>(kCtasPerTok));
    }
    __syncthreads();
    if (warp == 0) {
      const uint32_t b5 = 31u - static_cast<uint32_t>(lane);
      const uint32_t c5 = ld_acq_gpu_u32(&sc->hist5[slot][b5]);
      uint32_t inc5 = c5;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc5, off);
        if (lane >= off) inc5 += n;
      }
      const uint32_t exc5 = inc5 - c5;
      if (exc5 < rem5 && inc5 >= rem5) {
        s_state[0] = (pivot11 << 5) | b5;
        s_state[1] = rem5 - exc5;
      }
    }
    __syncthreads();
    pivot = s_state[0];
    eq_need = s_state[1];
    gt_total = static_cast<uint32_t>(topk) - eq_need;
  }

  uint32_t gm = 0u;
  uint32_t em = 0u;
  auto ck = [&](uint32_t k, uint32_t bit) {
    if (k != 0u) {
      if (take_all || (exact_11 ? (k >= pivot) : (k > pivot))) {
        gm |= (1u << bit);
      } else if (!exact_11 && k == pivot) {
        em |= (1u << bit);
      }
    }
  };
  ck(v0.y, 0u);
  ck(v0.w, 1u);
  ck(v1.y, 2u);
  ck(v1.w, 3u);

  uint32_t gt_pos, eq_pos;
  fast_cta_scan_pair<512>(
      static_cast<uint32_t>(__popc(gm)), static_cast<uint32_t>(__popc(em)),
      warp, lane, s_w1, s_w2, &s_state[4], &s_state[5], gt_pos, eq_pos);
  __syncthreads();
  if (tid == 0) {
    const uint32_t cta_gt = s_state[4];
    const uint32_t cta_eq = s_state[5];
    s_state[7] = (cta_gt > 0u) ? atomicAdd(&sc->emit_gt[slot], cta_gt) : 0u;
    s_state[8] = (cta_eq > 0u) ? atomicAdd(&sc->emit_eq[slot], cta_eq) : 0u;
  }
  __syncthreads();

  int32_t* const dst = out_indices + static_cast<size_t>(tok) * topk;
  uint32_t my_gt = s_state[7] + gt_pos;
  uint32_t my_eq = s_state[8] + eq_pos;
  auto em1 = [&](uint32_t id, uint32_t bit) {
    if ((gm & (1u << bit)) != 0u && my_gt < gt_total) {
      dst[my_gt++] = static_cast<int32_t>(id);
    } else if ((em & (1u << bit)) != 0u && my_eq < eq_need) {
      dst[gt_total + (my_eq++)] = static_cast<int32_t>(id);
    }
  };
  em1(v0.x, 0u);
  em1(v0.z, 1u);
  em1(v1.x, 2u);
  em1(v1.z, 3u);

  if (take_all && r == 0) {
    for (uint32_t i = total_valid + static_cast<uint32_t>(tid);
         i < static_cast<uint32_t>(topk); i += 512u) {
      dst[i] = -1;
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&sc->done3[slot], 1u) ==
        static_cast<uint32_t>(kCtasPerTok - 1)) {
      onecat::comm::st_cg_u32(&sc->gen, g + 1u);
    }
    if constexpr (DIRECT_RECV) {
      const uint32_t total_ctas =
          static_cast<uint32_t>(num_tokens * kCtasPerTok);
      if (atomicAdd(push_tbl->push_done_counter, 1u) == total_ctas - 1u) {
        onecat::comm::st_cg_u32(push_tbl->push_done_counter, 0u);
        onecat::comm::st_cg_u32(push_tbl->push_gen, s_state[9]);
      }
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_attn_mla_index_topk_dcp_coal(
    OnecatComm comm, const OnecatMlaDcpTopkCoalDesc* desc,
    OnecatStream stream) {
  if (!comm || !desc || desc->num_rows < 0 || desc->score_stride <= 0 ||
      desc->max_owned_blocks <= 0 || desc->block_size <= 0 ||
      desc->topk <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_dcp_coal: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) {
    return ONECAT_OK;
  }
  if (!desc->scores_fp16 || !desc->token_to_seq || !desc->positions ||
      !desc->owned_lb || !desc->owned_counts || !desc->local_pairs_u64 ||
      !desc->scratch_buf || !desc->out_topk_i32) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_dcp_coal: null data pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->has_nvlink_p2p || comm->world_size != 4) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t need_scratch =
      static_cast<size_t>(desc->num_rows) * sizeof(Mcta4TopkScratch);
  const size_t need_u4 = static_cast<size_t>(desc->num_rows) *
                         static_cast<size_t>(desc->topk >> 1);
  constexpr size_t kChanStrideU4 = onecat::comm::kPushMaxElems >> 3;
  const uintptr_t aligned16_bits =
      reinterpret_cast<uintptr_t>(desc->scores_fp16) |
      reinterpret_cast<uintptr_t>(desc->local_pairs_u64) |
      reinterpret_cast<uintptr_t>(desc->scratch_buf);
  if (desc->num_rows > 20 || desc->topk != 2048 || desc->block_size != 16 ||
      (desc->score_stride & 7) != 0 || desc->scratch_bytes < need_scratch ||
      need_u4 > kChanStrideU4 || (aligned16_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl =
      comm->p2p_group->dev_tables[comm->rank];
  auto* scratch = static_cast<Mcta4TopkScratch*>(desc->scratch_buf);
  const dim3 grid(4u, static_cast<unsigned>(desc->num_rows));

  mla_index_topk_local_mcta4_coal_kernel<true, 4>
      <<<grid, 512u, 0, cu_stream>>>(
          static_cast<const __half*>(desc->scores_fp16), desc->token_to_seq,
          desc->positions, desc->owned_lb, desc->owned_counts,
          desc->local_pairs_u64, tbl, scratch, desc->score_stride,
          desc->max_owned_blocks, desc->topk, comm->rank);
  mla_index_topk_merge_mcta4_coal_kernel<true, 4>
      <<<grid, 512u, 0, cu_stream>>>(
          tbl, desc->local_pairs_u64, desc->out_topk_i32, scratch,
          desc->num_rows, desc->topk, comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

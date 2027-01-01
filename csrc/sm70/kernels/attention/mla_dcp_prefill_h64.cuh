// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 Attention: High-Occupancy 2-CTA/SM 32-Head-Pair
// Volta SM70 HMMA884 Flash-MLA Prefill Kernels (LocalH=16, D=512, DCP=4).
//   1) `mla_dcp_int8_prefill_h32_2cta_kernel<DirectP2p>`:
//      grid=(2, num_tokens), 256 thr, 48.6 KiB SMEM -> 2 CTAs/SM for local B1
//      and Direct-P2P fallback (M < 256 or restricted SM partitions).
//   2) `mla_dcp_int8_prefill_h32_push_ring_kernel`:
//      Single-kernel persistent 2-CTA/SM Dynamic-Queue Pure-PUSH NVLink Ring
//      for 4-GPU full-mesh prefill (M >= 256). Eliminates NVLink2 PULL+PUSH
//      virtual-channel contention, CTA-exit store-drain bubbles, and both
//      standalone pre/post p2p_barrier launches using the existing 64 MiB
//      P2PDevTable stage_in/stage_out buffers (8 x 6 MiB slots, 128 tok/chunk).
//   - Both kernels share `mla_pf_h32_core_step` (bit-exact FP32 parity across
//     DirectP2p in {false, true} and Push-Ring).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, regs <= 128 on SM70.
#pragma once

#include "comm/nvlink_comm_common.cuh"
#include "mla_dcp_int8_common.cuh"

#include <atomic>
#include <climits>
#include <cstdint>

namespace onecat::mla_detail {

// Dynamic SMEM layout (48,128 B + <=704 B static <= 49,152 B -> 2 CTAs/SM):
//   [    0 .. 16383] ks[16][512] __half       = 16,384 B (swizzled, aliases q/o_stage lo)
//   [16384 .. 36863] s_qhi[5][256] uint4      = 20,480 B (aliases q/o_stage hi + 4 KiB)
//   [36864 .. 45055] s_qk[4][32][16] float    =  8,192 B (swizzled Q@K^T reduction)
//   [45056 .. 46079] ps[32][16] __half        =  1,024 B (0-conflict P staging)
//   [46080 .. 48127] s_comp_rows[512] int32_t =  2,048 B (8-warp compacted sparse rows)
constexpr int kPrefillH32DynSmem =
    16 * 512 * static_cast<int>(sizeof(__half)) +
    5 * 256 * static_cast<int>(sizeof(uint4)) +
    4 * 32 * 16 * static_cast<int>(sizeof(float)) +
    32 * 16 * static_cast<int>(sizeof(__half)) +
    512 * static_cast<int>(sizeof(int32_t));

constexpr int32_t kPrefillH32PushRingMinTokens = 256;

static __device__ __forceinline__ int mla_pf_swz(int j) {
  return ((((j & 1) << 2) | ((j >> 1) & 3)) << 3) ^ ((j & 8) << 1);
}

static __device__ __forceinline__ int mla_pf_qk_swz(int h) {
  return ((h >> 3) & 3) << 2;
}

static __device__ __forceinline__ int32_t mla_pf_fast_mod_ring(
    int32_t wp, int32_t ring_len) {
  if (__builtin_expect(ring_len == 144, 1)) {
    const uint32_t q16 = static_cast<uint32_t>(wp) >> 4;
    const uint32_t q = __umulhi(q16, 0x38E38E39u) >> 1;
    const int32_t r = wp - static_cast<int32_t>(q) * 144;
    return (r >= 144) ? (r - 144) : r;
  }
  return wp % ring_len;
}

static __device__ __forceinline__ uint4 mla_pf_lds_v4_saddr(uint32_t saddr) {
  uint4 v;
  asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(saddr));
  return v;
}

static __device__ __forceinline__ uint2 mla_pf_lds_v2_saddr(uint32_t saddr) {
  uint2 v;
  asm("ld.shared.v2.u32 {%0,%1}, [%2];\n"
      : "=r"(v.x), "=r"(v.y)
      : "r"(saddr));
  return v;
}

static __device__ __forceinline__ float2 mla_pf_lds_f2_saddr(uint32_t saddr) {
  float2 v;
  asm("ld.shared.v2.f32 {%0,%1}, [%2];\n"
      : "=f"(v.x), "=f"(v.y)
      : "r"(saddr));
  return v;
}

static __device__ __forceinline__ void mla_pf_sts_f2_saddr(uint32_t saddr,
                                                           float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n"
               :
               : "r"(saddr), "f"(a), "f"(b)
               : "memory");
}

static __device__ __forceinline__ void mla_pf_st_cs_v4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void mla_pf_st_wt_u32(uint32_t* p,
                                                        uint32_t v) {
  asm volatile("st.global.wt.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void mla_pf_bar_sync_wp64(int wp) {
  switch (wp) {
    case 0:
      asm volatile("bar.sync 1, 64;" ::: "memory");
      break;
    case 1:
      asm volatile("bar.sync 2, 64;" ::: "memory");
      break;
    case 2:
      asm volatile("bar.sync 3, 64;" ::: "memory");
      break;
    default:
      asm volatile("bar.sync 4, 64;" ::: "memory");
      break;
  }
}

// Branchless 3-SELP PRMT INT8x16 -> FP16 dequantizer + 0-BC swizzled SMEM
// store. Handles tiny scales (0 < |sc| < 1e-4) via 2^0 exponent shift so
// subnormal scales stay exact with zero FP32 slow-path register bloat.
static __device__ __forceinline__ void mla_pf_dequant_i8x16_store(
    uint4 raw16, float sc, __half* dst_row, int c16, int row_swz, int flip) {
  const float asc = fabsf(sc);
  const bool tiny = (asc > 0.0f && asc < 1e-4f);
  const uint32_t exp_w = tiny ? 0x3C003C00u : 0x64006400u;
  const uint32_t bias_u = tiny ? 0xBC80BC80u : 0xE480E480u;
  const half2 bias = *reinterpret_cast<const half2*>(&bias_u);
  const half2 sc2 = __float2half2_rn(tiny ? (sc * 1024.0f) : sc);

  auto cvt8 = [&](uint32_t w0, uint32_t w1) -> uint4 {
    const uint32_t u0 = w0 ^ 0x80808080u;
    const uint32_t u1 = w1 ^ 0x80808080u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp_w));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp_w));
    const half2 h0 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
    const half2 h1 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
    const half2 h2 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
    const half2 h3 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
  };

  const int off_a = (c16 | flip) ^ row_swz;
  const uint32_t a0 = flip ? raw16.z : raw16.x;
  const uint32_t a1 = flip ? raw16.w : raw16.y;
  *reinterpret_cast<uint4*>(dst_row + off_a) = cvt8(a0, a1);
  const uint32_t b0 = flip ? raw16.x : raw16.z;
  const uint32_t b1 = flip ? raw16.y : raw16.w;
  *reinterpret_cast<uint4*>(dst_row + (off_a ^ 8)) = cvt8(b0, b1);
}

// Single-source-of-truth 32-head-pair HMMA884 Flash-MLA step shared by both
// `mla_dcp_int8_prefill_h32_2cta_kernel<DirectP2p>` and
// `mla_dcp_int8_prefill_h32_push_ring_kernel` (100% bit-exact parity).
template <bool DirectP2p, bool PushRing, int H_GRP = 16>
static __device__ __forceinline__ void mla_pf_h32_core_step(
    float2* run_ml, float* alpha_sh, int32_t* s_wcnt,
    int32_t& s_lwin, int32_t& s_lcomp, int32_t& s_win_start, int32_t& s_q_start,
    int32_t& s_first_pos, int32_t& s_slot, unsigned& any_rescale,
    const __half* const* s_q_ptrs, void* const* s_out_ptrs,
    float* const* s_lse_ptrs, const int32_t* s_cur_tok_ptr,
    const int32_t* s_cur_half_ptr, const __half* __restrict__ q_fp16,
    const MlaP2pPeers4& peers, const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_rank,
    const int32_t* s_vdummy_ptr, const int32_t* s_pdummy_ptr,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    float softmax_scale) {
  static_assert(H_GRP == 16 || H_GRP == 8);
  constexpr int kHalvesPerTok = (H_GRP == 16) ? 2 : 1;
  constexpr int H_CTA = 32;
  constexpr int D = 512;
  constexpr int KC = 16;
  constexpr int NT = 256;
  constexpr int QKLD = 16;
  constexpr int QK_STRIDE = H_CTA * QKLD;
  constexpr uint32_t QK_STRIDE_B =
      static_cast<uint32_t>(QK_STRIDE * sizeof(float));
  constexpr int PLD = 16;

  extern __shared__ __align__(128) unsigned char dsm[];
  __half* const ks = reinterpret_cast<__half*>(dsm);
  uint4* const s_qhi = reinterpret_cast<uint4*>(ks + KC * D);
  float* const s_qk = reinterpret_cast<float*>(s_qhi + 5 * NT);
  __half* const ps = reinterpret_cast<__half*>(s_qk + 4 * QK_STRIDE);
  int32_t* const s_comp_rows = reinterpret_cast<int32_t*>(ps + H_CTA * PLD);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  auto pick_out = [&](int g) -> void* {
    if constexpr (PushRing) return s_out_ptrs[g];
    else if constexpr (DirectP2p) return mla_pick4(g, peers.out);
    else return out_local_fp16;
  };
  auto pick_lse = [&](int g) -> float* {
    if constexpr (PushRing) return s_lse_ptrs[g];
    else if constexpr (DirectP2p) return mla_pick4(g, peers.lse);
    else return lse_local_fp32;
  };

  // 1+2. Overlapped 8-deep Q load (ring local-L2 cg for PushRing, peer cg for
  //      DirectP2p, ldg for local) + metadata & 8-warp Top-K compaction.
  uint4 q_reg[3];
  {
    const int half_id =
        PushRing ? *s_cur_half_ptr : static_cast<int>(blockIdx.x);
    const int32_t tok =
        PushRing ? *s_cur_tok_ptr : static_cast<int32_t>(blockIdx.y);
    if constexpr (!PushRing) {
      if (tok >= num_tokens || half_id >= kHalvesPerTok) return;
    }

    const int g0 = (dcp_rank + (tok & 3) + half_id * 2) & 3;
    const int g1 = (g0 + 1) & 3;
    const int r_grp = tid >> 6;
    const int c8 = (tid & 63) << 3;
    auto pick_q_ptr = [&](int g) -> const __half* {
      if constexpr (PushRing) {
        return s_q_ptrs[g] + c8;
      } else if constexpr (DirectP2p) {
        return mla_pick4(g, peers.q) + static_cast<size_t>(tok) * H_GRP * D +
               c8;
      } else {
        return q_fp16 +
               (static_cast<size_t>(g) * num_tokens + tok) * H_GRP * D + c8;
      }
    };
    uint4 qv0[4];
    uint4 qv1[4];
    if constexpr (H_GRP == 16) {
      const __half* const qp0 = pick_q_ptr(g0);
      const __half* const qp1 = pick_q_ptr(g1);
      const bool use_cg0 = (DirectP2p || PushRing) && (g0 != dcp_rank);
      const bool use_cg1 = (DirectP2p || PushRing) && (g1 != dcp_rank);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int hl = (u << 2) | r_grp;
        const auto* sp0 = reinterpret_cast<const uint4*>(qp0 + hl * D);
        const auto* sp1 = reinterpret_cast<const uint4*>(qp1 + hl * D);
        qv0[u] = use_cg0 ? mla_ld_cg_v4(sp0) : __ldg(sp0);
        qv1[u] = use_cg1 ? mla_ld_cg_v4(sp1) : __ldg(sp1);
      }
    } else {
      const int g2 = (g0 + 2) & 3;
      const int g3 = (g0 + 3) & 3;
      const __half* const qp0 = pick_q_ptr(g0);
      const __half* const qp1 = pick_q_ptr(g1);
      const __half* const qp2 = pick_q_ptr(g2);
      const __half* const qp3 = pick_q_ptr(g3);
      const bool use_cg0 = (DirectP2p || PushRing) && (g0 != dcp_rank);
      const bool use_cg1 = (DirectP2p || PushRing) && (g1 != dcp_rank);
      const bool use_cg2 = (DirectP2p || PushRing) && (g2 != dcp_rank);
      const bool use_cg3 = (DirectP2p || PushRing) && (g3 != dcp_rank);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int hl = (u << 2) | r_grp;
        const auto* sp0 = reinterpret_cast<const uint4*>(qp0 + hl * D);
        const auto* sp1 = reinterpret_cast<const uint4*>(qp1 + hl * D);
        const auto* sp2 = reinterpret_cast<const uint4*>(qp2 + hl * D);
        const auto* sp3 = reinterpret_cast<const uint4*>(qp3 + hl * D);
        qv0[u] = use_cg0 ? mla_ld_cg_v4(sp0) : __ldg(sp0);
        qv0[u + 2] = use_cg1 ? mla_ld_cg_v4(sp1) : __ldg(sp1);
        qv1[u] = use_cg2 ? mla_ld_cg_v4(sp2) : __ldg(sp2);
        qv1[u + 2] = use_cg3 ? mla_ld_cg_v4(sp3) : __ldg(sp3);
      }
    }

    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t pos = __ldg(positions + token_offset + tok);
    const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
    const int32_t comp_limit =
        (seq >= 0 && pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
    const int32_t comp_bs =
        (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);
    const int32_t tk_cap =
        (ratio > 0 && comp_cache_i8 != nullptr && comp_scales_fp32 != nullptr &&
         topk_indices != nullptr && comp_limit > 0)
            ? min(topk, 512)
            : 0;
    if (tid == 0) {
      const int32_t win_start =
          (pos >= window_size) ? (pos - window_size + 1) : 0;
      const int32_t win_cap =
          min((seq >= 0 && pos >= 0 && slot >= 0) ? (pos - win_start + 1) : 0,
              128);
      const int32_t lwin =
          ((win_cap >> 6) << 4) +
          max(0, min(16, (win_cap & 63) - (dcp_rank << 4)));
      const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
      s_win_start = win_start;
      s_lwin = lwin;
      s_q_start = q_start;
      s_first_pos = (seq >= 0 && kv_normed_fp16 != nullptr)
                        ? __ldg(positions + q_start)
                        : INT_MAX;
      s_slot = slot;
      if (tk_cap == 0) s_lcomp = 0;
    }
    if (tid < H_CTA) {
      run_ml[tid] = make_float2(-1e30f, 0.0f);
    }

    int32_t r0 = -1;
    int32_t r1 = -1;
    int32_t off0 = 0;
    int32_t off1 = 0;
    if (tk_cap > 0) {
      const int32_t* const seq_bt =
          (seq >= 0)
              ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
              : nullptr;
      const int32_t* const tok_topk =
          topk_indices + static_cast<int64_t>(tok) * topk;
      auto eval_row = [&](int32_t i) -> int32_t {
        if (i >= tk_cap || seq_bt == nullptr) return -1;
        const int32_t tk = __ldg(tok_topk + i);
        if (tk < 0 || tk >= comp_limit) return -1;
        const int32_t lb =
            (comp_bs == 8)
                ? (tk >> 3)
                : ((comp_bs == 16) ? (tk >> 4) : (tk / comp_bs));
        const int32_t off =
            (comp_bs == 8)
                ? (tk & 7)
                : ((comp_bs == 16) ? (tk & 15) : (tk - lb * comp_bs));
        if (lb < 0 || lb >= max_blocks_per_seq) return -1;
        const int32_t vdum = PushRing ? *s_vdummy_ptr : virtual_dummy_block;
        const int32_t pdum = PushRing ? *s_pdummy_ptr : phys_dummy_block;
        const int32_t pb = mla_dcp_filter_block(
            __ldg(seq_bt + lb), 3, 2, dcp_rank, vdum, pdum);
        return (pb >= 0) ? (pb * comp_bs + off) : -1;
      };
      r0 = eval_row(tid);
      r1 = eval_row(tid + NT);
      const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, r0 >= 0);
      const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, r1 >= 0);
      off0 = __popc(b0 & ((1u << lane) - 1u));
      off1 = __popc(b1 & ((1u << lane) - 1u));
      if (lane == 0) {
        s_wcnt[warp] = __popc(b0);
        s_wcnt[8 + warp] = __popc(b1);
      }
    }

    __half* const q_stage = ks;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int hl = (u << 2) | r_grp;
      const int sw = mla_pf_swz(hl);
      *reinterpret_cast<uint4*>(q_stage + hl * D + (c8 ^ sw)) = qv0[u];
      *reinterpret_cast<uint4*>(q_stage + (16 + hl) * D + (c8 ^ sw)) = qv1[u];
    }
    __syncthreads();

    if (tk_cap > 0 && warp == 0) {
      const int32_t c = (lane < 16) ? s_wcnt[lane] : 0;
      int32_t inc = c;
#pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        const int32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, d);
        if (lane >= d) inc += n;
      }
      if (lane < 16) s_wcnt[lane] = inc - c;
      if (lane == 15) s_lcomp = inc;
    }

    const int quad_q = (lane >> 2) & 3;
    const int in_quad_q = (lane & 3) | ((lane & 16) >> 2);
    const int d0_q = warp * 64;
    const int qr_loc = quad_q * 8 + in_quad_q;
    const int qsw = mla_pf_swz(qr_loc);
    const __half* const q_src_row = q_stage + qr_loc * D;
#pragma unroll
    for (int di = 0; di < 3; ++di) {
      q_reg[di] = *reinterpret_cast<const uint4*>(
          q_src_row + ((d0_q + di * 8) ^ qsw));
    }
    uint4 q_hi[5];
#pragma unroll
    for (int di = 0; di < 5; ++di) {
      q_hi[di] = *reinterpret_cast<const uint4*>(
          q_src_row + ((d0_q + (di + 3) * 8) ^ qsw));
    }
    __syncthreads();

    if (s_lwin + s_lcomp == 0) {
      if (tid < H_CTA) {
        const int g = (H_GRP == 16) ? ((tid < H_GRP) ? g0 : g1)
                                    : ((g0 + (tid >> 3)) & 3);
        const int hl = tid & (H_GRP - 1);
        float* ls =
            reinterpret_cast<float*>(
                reinterpret_cast<uint8_t*>(pick_lse(g)) +
                static_cast<int64_t>((DirectP2p || PushRing) ? dcp_rank : g) *
                    peer_stride_bytes) +
            static_cast<size_t>(tok) * H_GRP + hl;
        if ((DirectP2p || PushRing) && g != dcp_rank) mla_st_cg_f32(ls, -1e30f);
        else *ls = -1e30f;
      }
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      auto make_dst_b = [&](int g) -> __half* {
        return reinterpret_cast<__half*>(
                   static_cast<uint8_t*>(pick_out(g)) +
                   static_cast<int64_t>((DirectP2p || PushRing) ? dcp_rank : g) *
                       peer_stride_bytes) +
               static_cast<size_t>(tok) * H_GRP * D + c8;
      };
      if constexpr (H_GRP == 16) {
        __half* const dst_b0 = make_dst_b(g0);
        __half* const dst_b1 = make_dst_b(g1);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int hl = (u << 2) | r_grp;
          mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b0 + hl * D), z);
          mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b1 + hl * D), z);
        }
      } else {
        const int g2 = (g0 + 2) & 3;
        const int g3 = (g0 + 3) & 3;
        __half* const dst_b0 = make_dst_b(g0);
        __half* const dst_b1 = make_dst_b(g1);
        __half* const dst_b2 = make_dst_b(g2);
        __half* const dst_b3 = make_dst_b(g3);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int hl = (u << 2) | r_grp;
          mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b0 + hl * D), z);
          mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b1 + hl * D), z);
          mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b2 + hl * D), z);
          mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b3 + hl * D), z);
        }
      }
      if constexpr (PushRing) __syncthreads();
      return;
    }

#pragma unroll
    for (int di = 0; di < 5; ++di) {
      s_qhi[di * NT + tid] = q_hi[di];
    }
    if (r0 >= 0) s_comp_rows[s_wcnt[warp] + off0] = r0;
    if (r1 >= 0) s_comp_rows[s_wcnt[8 + warp] + off1] = r1;
  }

  float o[4][2][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int dn = 0; dn < 2; ++dn)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[hm][dn][i] = 0.0f;

  if constexpr (PushRing) __syncthreads();
  uint4 pf_raw0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_raw1 = make_uint4(0u, 0u, 0u, 0u);
  float pf_sc0 = 0.0f;
  float pf_sc1 = 0.0f;
  if (s_lwin == 0 && s_lcomp > 0) {
    if constexpr (!PushRing) __syncthreads();
    const int32_t cnt0 = min(KC, s_lcomp);
    const int c16 = lane << 4;
    const int sc_grp = lane >> 2;
    if (warp < cnt0) {
      const int32_t row0 = s_comp_rows[warp];
      pf_raw0 = __ldg(reinterpret_cast<const uint4*>(
          comp_cache_i8 + static_cast<int64_t>(row0) * D + c16));
      pf_sc0 =
          __ldg(comp_scales_fp32 + static_cast<int64_t>(row0) * 8 + sc_grp);
    }
    if (warp + 8 < cnt0) {
      const int32_t row1 = s_comp_rows[warp + 8];
      pf_raw1 = __ldg(reinterpret_cast<const uint4*>(
          comp_cache_i8 + static_cast<int64_t>(row1) * D + c16));
      pf_sc1 =
          __ldg(comp_scales_fp32 + static_cast<int64_t>(row1) * 8 + sc_grp);
    }
  }

#pragma unroll 1
  for (int32_t kb = 0; kb < s_lwin + s_lcomp;) {
    int32_t count;
    {
      const int32_t lwin_l = s_lwin;
      const int32_t tot_k_l = lwin_l + s_lcomp;
      const bool is_win = (kb < lwin_l);
      const int32_t seg_end = is_win ? lwin_l : tot_k_l;
      count = min(KC, seg_end - kb);

      if (is_win) {
        const int32_t win_start = s_win_start;
        const int32_t q_start = s_q_start;
        const int32_t first_pos = s_first_pos;
        const __half* const slot_ring =
            win_ring_fp16 + static_cast<int64_t>(s_slot) * win_ring_len * D;
        uint4 wv[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int i = tid + u * NT;
          const int j = i >> 6;
          const int c = (i & 63) << 3;
          if (j < count) {
            const int32_t ki = kb + j;
            const int32_t wp =
                win_start + ((ki & ~15) << 2) + (dcp_rank << 4) + (ki & 15);
            const __half* src =
                (kv_normed_fp16 != nullptr && wp >= first_pos)
                    ? (kv_normed_fp16 +
                       static_cast<int64_t>(q_start + (wp - first_pos)) * D +
                       c)
                    : (slot_ring +
                       static_cast<int64_t>(
                           mla_pf_fast_mod_ring(wp, win_ring_len)) *
                           D +
                       c);
            wv[u] = __ldg(reinterpret_cast<const uint4*>(src));
          } else {
            wv[u] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int i = tid + u * NT;
          const int j = i >> 6;
          const int c = (i & 63) << 3;
          *reinterpret_cast<uint4*>(ks + j * D + (c ^ mla_pf_swz(j))) = wv[u];
        }
      } else {
        const int c16 = lane << 4;
        const int flip = (lane & 4) ? 8 : 0;
        const int w_swz0 = mla_pf_swz(warp);
        const int w_swz1 = w_swz0 ^ 16;
        if (__builtin_expect(warp < count, 1)) {
          mla_pf_dequant_i8x16_store(pf_raw0, pf_sc0, ks + warp * D, c16,
                                     w_swz0, flip);
        } else {
          const int off0 = (c16 | flip) ^ w_swz0;
          *reinterpret_cast<uint4*>(ks + warp * D + off0) =
              make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(ks + warp * D + (off0 ^ 8)) =
              make_uint4(0u, 0u, 0u, 0u);
        }
        if (__builtin_expect(count > 8, 1)) {
          if (__builtin_expect(warp + 8 < count, 1)) {
            mla_pf_dequant_i8x16_store(pf_raw1, pf_sc1, ks + (warp + 8) * D,
                                       c16, w_swz1, flip);
          } else {
            const int off1 = (c16 | flip) ^ w_swz1;
            *reinterpret_cast<uint4*>(ks + (warp + 8) * D + off1) =
                make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(ks + (warp + 8) * D + (off1 ^ 8)) =
                make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    }
    __syncthreads();

    // 3. Software-pipelined dual-accumulator interleaved HMMA884 Q@K^T +
    //    warp-pair bar.sync(1..4, 64) s_qk reduction.
    {
      const int in_quad_k = (lane & 3) | ((lane & 16) >> 2);
      const uint32_t kp_base =
          static_cast<uint32_t>(__cvta_generic_to_shared(
              ks + in_quad_k * D + warp * 64 + mla_pf_swz(in_quad_k)));
      const uint32_t qhi_s =
          static_cast<uint32_t>(__cvta_generic_to_shared(s_qhi + tid));

      float s0[8] = {};
      float s1[8] = {};

      uint2 k0_lo = mla_pf_lds_v2_saddr(kp_base);
      uint2 k1_lo = mla_pf_lds_v2_saddr((kp_base ^ 32u) + 8192u);
      uint2 k0_hi = mla_pf_lds_v2_saddr(kp_base + 8u);
      uint2 k1_hi = mla_pf_lds_v2_saddr((kp_base ^ 32u) + 8200u);
      uint4 qa = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
      for (int di = 0; di < 3; ++di) {
        const uint32_t un = static_cast<uint32_t>(di + 1);
        mla_mma_m8n8k4_rc(s0, q_reg[di].x, q_reg[di].y, k0_lo.x, k0_lo.y);
        mla_mma_m8n8k4_rc(s1, q_reg[di].x, q_reg[di].y, k1_lo.x, k1_lo.y);
        if (di == 2) qa = mla_pf_lds_v4_saddr(qhi_s);
        k0_lo = mla_pf_lds_v2_saddr(kp_base ^ (un << 4));
        mla_mma_m8n8k4_rc(s0, q_reg[di].z, q_reg[di].w, k0_hi.x, k0_hi.y);
        k1_lo = mla_pf_lds_v2_saddr((kp_base ^ ((un ^ 2u) << 4)) + 8192u);
        mla_mma_m8n8k4_rc(s1, q_reg[di].z, q_reg[di].w, k1_hi.x, k1_hi.y);
        k0_hi = mla_pf_lds_v2_saddr(kp_base ^ ((un << 4) | 8u));
        k1_hi = mla_pf_lds_v2_saddr((kp_base ^ ((un ^ 2u) << 4)) + 8200u);
      }

#pragma unroll
      for (int hi = 0; hi < 5; ++hi) {
        mla_mma_m8n8k4_rc(s0, qa.x, qa.y, k0_lo.x, k0_lo.y);
        mla_mma_m8n8k4_rc(s1, qa.x, qa.y, k1_lo.x, k1_lo.y);
        if (hi < 4) {
          const uint32_t un = static_cast<uint32_t>(hi + 4);
          const uint4 qa_nxt = mla_pf_lds_v4_saddr(
              qhi_s + static_cast<uint32_t>(hi + 1) * 4096u);
          k0_lo = mla_pf_lds_v2_saddr(kp_base ^ (un << 4));
          mla_mma_m8n8k4_rc(s0, qa.z, qa.w, k0_hi.x, k0_hi.y);
          k1_lo = mla_pf_lds_v2_saddr((kp_base ^ ((un ^ 2u) << 4)) + 8192u);
          mla_mma_m8n8k4_rc(s1, qa.z, qa.w, k1_hi.x, k1_hi.y);
          k0_hi = mla_pf_lds_v2_saddr(kp_base ^ ((un << 4) | 8u));
          k1_hi = mla_pf_lds_v2_saddr((kp_base ^ ((un ^ 2u) << 4)) + 8200u);
          qa = qa_nxt;
        } else {
          mla_mma_m8n8k4_rc(s0, qa.z, qa.w, k0_hi.x, k0_hi.y);
          mla_mma_m8n8k4_rc(s1, qa.z, qa.w, k1_hi.x, k1_hi.y);
        }
      }

      const int warp_hi = warp >> 2;
      const int wp = warp & 3;
      const uint32_t sqk_slot_s =
          static_cast<uint32_t>(__cvta_generic_to_shared(s_qk)) +
          static_cast<uint32_t>(wp) * QK_STRIDE_B;
      const int quad_k = (lane >> 2) & 3;
      const int r_even_k = ((lane & 16) >> 2) + (lane & 1);
      const int he = quad_k * 8 + r_even_k;
      const int sw_h = quad_k << 2;
      const int c_l2 = lane & 2;

      if (warp_hi != 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float tmp = s0[i];
          s0[i] = s1[i];
          s1[i] = tmp;
        }
      }
      {
        const int c0 = ((warp_hi ? 8 : 0) + c_l2) ^ sw_h;
        const uint32_t he_c0 =
            sqk_slot_s + static_cast<uint32_t>(he * QKLD + c0) * 4u;
        const uint32_t he_c4 = he_c0 ^ 16u;
        mla_pf_sts_f2_saddr(he_c0, s0[0], s0[1]);
        mla_pf_sts_f2_saddr(he_c0 + 128u, s0[2], s0[3]);
        mla_pf_sts_f2_saddr(he_c4, s0[4], s0[5]);
        mla_pf_sts_f2_saddr(he_c4 + 128u, s0[6], s0[7]);
      }
      if (tid == 0) any_rescale = 0u;
      mla_pf_bar_sync_wp64(wp);
      {
        const int c0 = ((warp_hi ? 0 : 8) + c_l2) ^ sw_h;
        const uint32_t he_c0 =
            sqk_slot_s + static_cast<uint32_t>(he * QKLD + c0) * 4u;
        const uint32_t he_c4 = he_c0 ^ 16u;
        const float2 v0 = mla_pf_lds_f2_saddr(he_c0);
        const float2 v1 = mla_pf_lds_f2_saddr(he_c0 + 128u);
        const float2 v2 = mla_pf_lds_f2_saddr(he_c4);
        const float2 v3 = mla_pf_lds_f2_saddr(he_c4 + 128u);
        mla_pf_sts_f2_saddr(he_c0, v0.x + s1[0], v0.y + s1[1]);
        mla_pf_sts_f2_saddr(he_c0 + 128u, v1.x + s1[2], v1.y + s1[3]);
        mla_pf_sts_f2_saddr(he_c4, v2.x + s1[4], v2.y + s1[5]);
        mla_pf_sts_f2_saddr(he_c4 + 128u, v3.x + s1[6], v3.y + s1[7]);
      }
      __syncthreads();
    }

    // 4. All-warp FP32 online softmax (4 heads/warp, 8 lanes/head, 0 conflicts).
    {
      const int hw = lane >> 3;
      const int k_pair = lane & 7;
      const int k2 = k_pair << 1;
      const int h = warp * 4 + hw;
      const bool live0 = (k2 < count);
      const bool live1 = (k2 + 1 < count);
      const float2 ml_old = run_ml[h];
      float sv0 = -INFINITY;
      float sv1 = -INFINITY;
      if (live0) {
        const uint32_t off_b =
            static_cast<uint32_t>(__cvta_generic_to_shared(s_qk)) +
            static_cast<uint32_t>(h * QKLD + (k2 ^ mla_pf_qk_swz(h))) * 4u;
        const float2 p0 = mla_pf_lds_f2_saddr(off_b);
        const float2 p1 = mla_pf_lds_f2_saddr(off_b + QK_STRIDE_B);
        const float2 p2 = mla_pf_lds_f2_saddr(off_b + 2u * QK_STRIDE_B);
        const float2 p3 = mla_pf_lds_f2_saddr(off_b + 3u * QK_STRIDE_B);
        sv0 = ((p0.x + p1.x) + (p2.x + p3.x)) * softmax_scale;
        if (live1) sv1 = ((p0.y + p1.y) + (p2.y + p3.y)) * softmax_scale;
      }
      float mx = fmaxf(sv0, sv1);
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
      const float m_old = ml_old.x;
      const float l_old = ml_old.y;
      const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
      const float e0 = live0 ? __expf(sv0 - m_new) : 0.0f;
      const float e1 = live1 ? __expf(sv1 - m_new) : 0.0f;
      *reinterpret_cast<half2*>(ps + h * PLD + k2) = __floats2half2_rn(e0, e1);
      const bool chg = (l_old > 0.0f) && (m_new > m_old);
      float a = 1.0f;
      if (k_pair == 0 && chg) {
        a = __expf(m_old - m_new);
        any_rescale = 1u;
      }
      float ls = e0 + e1;
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 4);
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 2);
      ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 1);
      if (k_pair == 0) {
        alpha_sh[h] = a;
        run_ml[h] = make_float2(m_new, l_old * a + ls);
      }
    }
    __syncthreads();

    // 5. Full-tile dual-row async INT8 KV + scale prefetch.
    const int32_t next_kb = kb + count;
    {
      const int32_t lwin_n = s_lwin;
      const int32_t tot_k_n = lwin_n + s_lcomp;
      pf_raw0 = make_uint4(0u, 0u, 0u, 0u);
      pf_raw1 = make_uint4(0u, 0u, 0u, 0u);
      pf_sc0 = 0.0f;
      pf_sc1 = 0.0f;
      if (next_kb < tot_k_n && next_kb >= lwin_n) {
        const int32_t sp_next = next_kb - lwin_n;
        const int32_t next_cnt = min(KC, tot_k_n - next_kb);
        const int c16 = lane << 4;
        const int sc_grp = lane >> 2;
        if (__builtin_expect(warp < next_cnt, 1)) {
          const int32_t row0 = s_comp_rows[sp_next + warp];
          pf_raw0 = __ldg(reinterpret_cast<const uint4*>(
              comp_cache_i8 + static_cast<int64_t>(row0) * D + c16));
          pf_sc0 =
              __ldg(comp_scales_fp32 + static_cast<int64_t>(row0) * 8 + sc_grp);
        }
        if (__builtin_expect(warp + 8 < next_cnt, 1)) {
          const int32_t row1 = s_comp_rows[sp_next + warp + 8];
          pf_raw1 = __ldg(reinterpret_cast<const uint4*>(
              comp_cache_i8 + static_cast<int64_t>(row1) * D + c16));
          pf_sc1 =
              __ldg(comp_scales_fp32 + static_cast<int64_t>(row1) * 8 + sc_grp);
        }
      }
    }

    // 6. Software-pipelined Rescale + HMMA884 P[32,count] @ V[count,512].
    {
      const int quad_v = (lane >> 2) & 3;
      const int in_quad_v = (lane & 3) | ((lane & 16) >> 2);
      const int v_k_sub = lane & 3;
      const int col0_a =
          (warp * 64 + quad_v * 8 + ((lane & 16) >> 2)) ^ mla_pf_swz(v_k_sub);
      const uint32_t v_addr0 = static_cast<uint32_t>(
          __cvta_generic_to_shared(ks + v_k_sub * D + col0_a));
      const uint32_t ps_b_s =
          static_cast<uint32_t>(__cvta_generic_to_shared(ps + in_quad_v * PLD));

      uint2 vv0 = mla_pf_lds_v2_saddr(v_addr0);
      uint2 vv1 = mla_pf_lds_v2_saddr(v_addr0 ^ 64u);
      uint2 pa0 = mla_pf_lds_v2_saddr(ps_b_s);
      uint2 pa1 = mla_pf_lds_v2_saddr(ps_b_s + 256u);

      if (any_rescale) {
        const int r_even_r = ((lane & 16) >> 2) + (lane & 1);
        const int r_odd_r = r_even_r + 2;
        float ae0 = alpha_sh[r_even_r];
        float ao0 = alpha_sh[r_odd_r];
        float ae1 = alpha_sh[8 + r_even_r];
        float ao1 = alpha_sh[8 + r_odd_r];
        auto scale_hm = [&](int hm, float ae, float ao) {
#pragma unroll
          for (int dn = 0; dn < 2; ++dn) {
            o[hm][dn][0] *= ae;
            o[hm][dn][1] *= ae;
            o[hm][dn][4] *= ae;
            o[hm][dn][5] *= ae;
            o[hm][dn][2] *= ao;
            o[hm][dn][3] *= ao;
            o[hm][dn][6] *= ao;
            o[hm][dn][7] *= ao;
          }
        };
        scale_hm(0, ae0, ao0);
        ae0 = alpha_sh[16 + r_even_r];
        ao0 = alpha_sh[16 + r_odd_r];
        scale_hm(1, ae1, ao1);
        ae1 = alpha_sh[24 + r_even_r];
        ao1 = alpha_sh[24 + r_odd_r];
        scale_hm(2, ae0, ao0);
        scale_hm(3, ae1, ao1);
      }

      auto pv_body = [&](uint32_t ks_sub_b, bool has_next,
                         uint32_t nxt_ks_sub_b, uint32_t nxt_v_off_b,
                         uint32_t nxt_flip32_b) {
        mla_mma_m8n8k4_rr(o[0][0], pa0.x, pa0.y, vv0.x, vv0.y);
        mla_mma_m8n8k4_rr(o[0][1], pa0.x, pa0.y, vv1.x, vv1.y);
        pa0 = mla_pf_lds_v2_saddr(ps_b_s + 512u + ks_sub_b);
        mla_mma_m8n8k4_rr(o[1][0], pa1.x, pa1.y, vv0.x, vv0.y);
        mla_mma_m8n8k4_rr(o[1][1], pa1.x, pa1.y, vv1.x, vv1.y);
        pa1 = mla_pf_lds_v2_saddr(ps_b_s + 768u + ks_sub_b);
        mla_mma_m8n8k4_rr(o[2][0], pa0.x, pa0.y, vv0.x, vv0.y);
        uint2 nv0 = vv0;
        uint2 nv1 = vv1;
        if (has_next) {
          const uint32_t nva = (v_addr0 ^ nxt_flip32_b) + nxt_v_off_b;
          nv0 = mla_pf_lds_v2_saddr(nva);
          nv1 = mla_pf_lds_v2_saddr(nva ^ 64u);
        }
        mla_mma_m8n8k4_rr(o[2][1], pa0.x, pa0.y, vv1.x, vv1.y);
        if (has_next) pa0 = mla_pf_lds_v2_saddr(ps_b_s + nxt_ks_sub_b);
        mla_mma_m8n8k4_rr(o[3][0], pa1.x, pa1.y, vv0.x, vv0.y);
        mla_mma_m8n8k4_rr(o[3][1], pa1.x, pa1.y, vv1.x, vv1.y);
        if (has_next) pa1 = mla_pf_lds_v2_saddr(ps_b_s + 256u + nxt_ks_sub_b);
        vv0 = nv0;
        vv1 = nv1;
      };
      if (__builtin_expect(count == 16, 1)) {
        pv_body(0u, true, 8u, 4096u, 32u);
        pv_body(8u, true, 16u, 8192u, 32u);
        pv_body(16u, true, 24u, 12288u, 0u);
        pv_body(24u, false, 0u, 0u, 0u);
      } else {
        pv_body(0u, count > 4, 8u, 4096u, 32u);
        if (count > 4) pv_body(8u, count > 8, 16u, 8192u, 32u);
        if (count > 8) pv_body(16u, count > 12, 24u, 12288u, 0u);
        if (count > 12) pv_body(24u, false, 0u, 0u, 0u);
      }
    }
    __syncthreads();
    kb = next_kb;
  }

  // 7. Epilogue: emit LSE + single-pass O staging + streaming O push.
  int ep_tid = 0;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
  const int ep_half =
      PushRing ? *s_cur_half_ptr : static_cast<int>(blockIdx.x);
  const int32_t ep_tok =
      PushRing ? *s_cur_tok_ptr : static_cast<int32_t>(blockIdx.y);
  const int ep_g0 = (dcp_rank + (ep_tok & 3) + ep_half * 2) & 3;
  const int ep_g1 = (ep_g0 + 1) & 3;
  if (ep_tid < H_CTA) {
    const float2 ml = run_ml[ep_tid];
    const float lv = ml.y;
    alpha_sh[ep_tid] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    const float lse_v = (lv > 0.0f) ? (ml.x + logf(lv)) : -1e30f;
    const int g = (H_GRP == 16) ? ((ep_tid < 16) ? ep_g0 : ep_g1) : ((ep_g0 + (ep_tid >> 3)) & 3);
    const int hl = ep_tid & (H_GRP - 1);
    float* ls =
        reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(pick_lse(g)) +
            static_cast<int64_t>((DirectP2p || PushRing) ? dcp_rank : g) *
                peer_stride_bytes) +
        static_cast<size_t>(ep_tok) * H_GRP + hl;
    if ((DirectP2p || PushRing) && g != dcp_rank) mla_st_cg_f32(ls, lse_v);
    else *ls = lse_v;
  }
  __syncthreads();

  __half* const o_stage = ks;
  {
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_d0 = ep_warp * 64;
    const int ep_quad = (ep_lane >> 2) & 3;
    const int ep_r_even = ((ep_lane & 16) >> 2) + (ep_lane & 1);
    const int ep_r_odd = ep_r_even + 2;
    const int c_col32 = ep_quad * 8 + (ep_lane & 2);
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = hm * 8 + ep_r_even;
      const int h2 = hm * 8 + ep_r_odd;
      const float inv0 = alpha_sh[h0];
      const float inv2 = alpha_sh[h2];
      const int sw0 = (h0 & 7) << 3;
      const int sw2 = (h2 & 7) << 3;
      __half* const s0 = o_stage + h0 * D;
      __half* const s2 = o_stage + h2 * D;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = ep_d0 + dn * 32 + c_col32;
        *reinterpret_cast<half2*>(s0 + ((doff + 0) ^ sw0)) =
            __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(s0 + ((doff + 4) ^ sw0)) =
            __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(s2 + ((doff + 0) ^ sw2)) =
            __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(s2 + ((doff + 4) ^ sw2)) =
            __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
  }
  __syncthreads();

  const int r_grp = ep_tid >> 6;
  const int c8 = (ep_tid & 63) << 3;
  auto pick_dst_ptr = [&](int g) -> __half* {
    return reinterpret_cast<__half*>(
               static_cast<uint8_t*>(pick_out(g)) +
               static_cast<int64_t>((DirectP2p || PushRing) ? dcp_rank : g) *
                   peer_stride_bytes) +
           static_cast<size_t>(ep_tok) * H_GRP * D + c8;
  };
  uint4 ov0[4];
  uint4 ov1[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int hl = (u << 2) | r_grp;
    const int sw = (hl & 7) << 3;
    ov0[u] = *reinterpret_cast<const uint4*>(o_stage + hl * D + (c8 ^ sw));
    ov1[u] =
        *reinterpret_cast<const uint4*>(o_stage + (16 + hl) * D + (c8 ^ sw));
  }
  if constexpr (H_GRP == 16) {
    __half* const dst_b0 = pick_dst_ptr(ep_g0);
    __half* const dst_b1 = pick_dst_ptr(ep_g1);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int hl = (u << 2) | r_grp;
      mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b0 + hl * D), ov0[u]);
      mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b1 + hl * D), ov1[u]);
    }
  } else {
    __half* const dst_b0 = pick_dst_ptr(ep_g0);
    __half* const dst_b1 = pick_dst_ptr(ep_g1);
    __half* const dst_b2 = pick_dst_ptr((ep_g0 + 2) & 3);
    __half* const dst_b3 = pick_dst_ptr((ep_g0 + 3) & 3);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int hl = (u << 2) | r_grp;
      mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b0 + hl * D), ov0[u]);
      mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b1 + hl * D), ov0[u + 2]);
      mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b2 + hl * D), ov1[u]);
      mla_pf_st_cs_v4(reinterpret_cast<uint4*>(dst_b3 + hl * D), ov1[u + 2]);
    }
  }
  if constexpr (PushRing) __syncthreads();
}

template <bool DirectP2p, int H_GRP = 16>
__global__ __launch_bounds__(256, 2) void mla_dcp_int8_prefill_h32_2cta_kernel(
    const __half* __restrict__ q_fp16, MlaP2pPeers4 peers,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    float softmax_scale) {
  __shared__ float2 run_ml[32];
  __shared__ float alpha_sh[32];
  __shared__ int32_t s_wcnt[16];
  __shared__ int32_t s_lwin, s_lcomp, s_win_start, s_q_start, s_first_pos,
      s_slot;
  __shared__ unsigned any_rescale;

  mla_pf_h32_core_step<DirectP2p, false, H_GRP>(
      run_ml, alpha_sh, s_wcnt, s_lwin, s_lcomp, s_win_start, s_q_start,
      s_first_pos, s_slot, any_rescale, nullptr, nullptr, nullptr, nullptr,
      nullptr, q_fp16, peers, win_ring_fp16, kv_normed_fp16, comp_cache_i8,
      comp_scales_fp32, block_table, token_to_seq, query_start_loc, state_slots,
      positions, topk_indices, out_local_fp16, lse_local_fp32,
      peer_stride_bytes, num_tokens, token_offset, max_blocks_per_seq,
      block_size, ratio, window_size, win_ring_len, topk, dcp_rank, nullptr,
      nullptr, virtual_dummy_block, phys_dummy_block, softmax_scale);
}

// Persistent 2-CTA/SM Dynamic-Queue Pure-PUSH NVLink Ring (4-GPU Full-Mesh):
//   - Replaces remote NVLink Q-PULL + O-PUSH contention with pure PUSH+PUSH
//     using the 64 MiB P2PDevTable staging ring (`stage_in[0/1]` +
//     `stage_out[0/1]`, 8 slots x 6 MiB = 48 MiB, 128 tokens/chunk).
//   - NProd=12 producer CTAs (1/SM across 12 SMs) broadcast-push local Q chunks
//     to all 3 peers via `st.global.cs.v4`, then fall through into the consumer
//     dynamic work queue (`atomicAdd`).
//   - Per-slot completion counters (`prod_done[8]`, `cons_done[8]`) support
//     arbitrary `num_tokens` using 384 B of ephemeral flags at the tail of
//     `stage_out[1]` (zeroed before the fused `ready_flags` pre-barrier).
//   - Fuses both pre-barrier (`ready_flags[gen&1]`) and post-barrier
//     (`gather_flags[gen&1]` + `done_counter` + `local_gen`) directly into the
//     single kernel -> 100% CUDA-Graph capturable & replayable, abort-safe via
//     `spin_miss`.
template <int H_GRP = 16>
__global__ __launch_bounds__(256, 2) void mla_dcp_int8_prefill_h32_push_ring_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, MlaP2pPeers4 peers,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    float softmax_scale) {
  constexpr int NProd = 12;
  constexpr int ChunkShift = 7;
  constexpr int ChunkRows = 1 << ChunkShift;
  static_assert(H_GRP == 16 || H_GRP == 8);
  constexpr int kHalvesPerTok = (H_GRP == 16) ? 2 : 1;
  constexpr int NumSlots = 8;
  constexpr int D = 512;
  constexpr size_t kPeerChunkBytes =
      static_cast<size_t>(ChunkRows) * H_GRP * D * sizeof(__half);
  constexpr size_t kSlotBytes = 3u * kPeerChunkBytes;
  constexpr size_t kFlagsTailOff = onecat::comm::kStageSlotBytes - 4096u;
  static_assert(2u * kSlotBytes <= kFlagsTailOff);

  // Ephemeral ring flag offsets inside `stage_out[1][r] + kFlagsTailOff`:
  //   [0]      : work_ctr (consumer dynamic queue)
  //   [16..47] : q_ready[slot * 4 + peer]  (8 x 4)
  //   [48..79] : q_free[slot * 4 + peer]   (8 x 4)
  //   [80..87] : prod_done[slot]           (8)
  //   [88..95] : cons_done[slot]           (8)
  constexpr int kOffWorkCtr = 0;
  constexpr int kOffQReady = 16;
  constexpr int kOffQFree = 48;
  constexpr int kOffProdDone = 80;
  constexpr int kOffConsDone = 88;
  constexpr int kNumRingFlags = 96;

  __shared__ float2 run_ml[32];
  __shared__ float alpha_sh[32];
  __shared__ int32_t s_wcnt[16];
  __shared__ int32_t s_lwin, s_lcomp, s_win_start, s_q_start, s_first_pos,
      s_slot;
  __shared__ unsigned any_rescale;
  __shared__ int32_t s_cur_tok, s_cur_half, s_has_work;
  __shared__ int32_t s_vdummy, s_pdummy, s_num_tokens;
  __shared__ uint32_t s_gen;
  __shared__ const onecat::comm::P2PDevTable* s_tbl;
  __shared__ const __half* s_q_self;
  __shared__ const __half* s_q_ptrs[4];
  __shared__ void* s_out_ptrs[4];
  __shared__ float* s_lse_ptrs[4];

  auto get_slot_ptr = [&](const onecat::comm::P2PDevTable* t, int r,
                          int slot) -> __half* {
    const int b = slot >> 1;
    const int sub = slot & 1;
    void* base = (b == 0)   ? t->stage_in[0][r]
                 : (b == 1) ? t->stage_in[1][r]
                 : (b == 2) ? t->stage_out[0][r]
                            : t->stage_out[1][r];
    return reinterpret_cast<__half*>(static_cast<uint8_t*>(base) +
                                     static_cast<size_t>(sub) * kSlotBytes);
  };
  auto get_flags_ptr = [&](const onecat::comm::P2PDevTable* t,
                           int r) -> uint32_t* {
    return reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(t->stage_out[1][r]) + kFlagsTailOff);
  };

  const int tid_init = static_cast<int>(threadIdx.x);
  if (tid_init == 0) {
    s_tbl = tbl;
    s_gen = onecat::comm::ld_global_cv_u32(tbl->local_gen) + 1u;
    s_q_self = mla_pick4(dcp_rank, peers.q);
    s_vdummy = virtual_dummy_block;
    s_pdummy = phys_dummy_block;
    s_num_tokens = num_tokens;
  }
  if (tid_init < 4) {
    s_out_ptrs[tid_init] = mla_pick4(tid_init, peers.out);
    s_lse_ptrs[tid_init] = mla_pick4(tid_init, peers.lse);
  }
  __syncthreads();

  // Fused 4-GPU pre-barrier + ephemeral ring flag zeroing (CUDA-Graph safe).
  {
    const uint32_t gen = s_gen;
    const uint32_t bar_slot = gen & 1u;
    if (blockIdx.x == 0) {
      uint32_t* const mf = get_flags_ptr(tbl, dcp_rank);
      if (tid_init < kNumRingFlags) {
        mla_pf_st_wt_u32(mf + tid_init, 0u);
      }
      __syncthreads();
      if (tid_init == 0) {
        __threadfence_system();
        for (int s = 1; s < 4; ++s) {
          const int p = (dcp_rank + s) & 3;
          onecat::comm::st_release_sys_u32(
              &tbl->ready_flags[bar_slot][p][dcp_rank], gen);
        }
        for (int s = 1; s < 4; ++s) {
          const int p = (dcp_rank + s) & 3;
          const uint32_t* fp = &tbl->ready_flags[bar_slot][dcp_rank][p];
          for (uint32_t misses = 0u;
               static_cast<int32_t>(onecat::comm::ld_acquire_sys_u32(fp) -
                                    gen) < 0;) {
            onecat::comm::spin_miss(tbl, misses);
            __nanosleep(64);
          }
        }
        // Unblock local CTAs 1..gridDim.x-1 via reserved self slot.
        onecat::comm::st_release_sys_u32(
            &tbl->ready_flags[bar_slot][dcp_rank][dcp_rank], gen);
      }
    } else if (tid_init == 0) {
      const uint32_t* go = &tbl->ready_flags[bar_slot][dcp_rank][dcp_rank];
      for (uint32_t misses = 0u;
           static_cast<int32_t>(onecat::comm::ld_acquire_sys_u32(go) - gen) <
           0;) {
        onecat::comm::spin_miss(tbl, misses);
        __nanosleep(64);
      }
    }
  }
  __syncthreads();

  // Producer phase (first NProd CTAs, 1 per SM across 12 SMs): push local Q
  // chunks to all 3 peers, then fall through into the consumer dynamic queue.
  if (static_cast<int>(blockIdx.x) < NProd) {
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t nt = s_num_tokens;
    const int n_chunks = (nt + ChunkRows - 1) >> ChunkShift;
    const onecat::comm::P2PDevTable* const ptbl = s_tbl;
    uint32_t* const my_flags = get_flags_ptr(ptbl, dcp_rank);
    const __half* const q_self = s_q_self;
    const int p1 = (dcp_rank + 1) & 3;
    const int p2 = (dcp_rank + 2) & 3;
    const int p3 = (dcp_rank + 3) & 3;
    const int rot = bid % 3;
    const int t1 = (rot == 0) ? p1 : ((rot == 1) ? p2 : p3);
    const int t2 = (rot == 0) ? p2 : ((rot == 1) ? p3 : p1);
    const int t3 = (rot == 0) ? p3 : ((rot == 1) ? p1 : p2);
    const int idx1 = (dcp_rank > t1) ? (dcp_rank - 1) : dcp_rank;
    const int idx2 = (dcp_rank > t2) ? (dcp_rank - 1) : dcp_rank;
    const int idx3 = (dcp_rank > t3) ? (dcp_rank - 1) : dcp_rank;
    const size_t tid_g =
        static_cast<size_t>(bid) * 256u + static_cast<size_t>(tid);
    const size_t stride_g = static_cast<size_t>(NProd) * 256u;

    for (int c = 0; c < n_chunks; ++c) {
      const int slot = c & (NumSlots - 1);
      if (c >= NumSlots && tid == 0) {
        const uint32_t need = static_cast<uint32_t>(c - NumSlots + 1);
        for (uint32_t misses = 0u;
             onecat::comm::ld_acquire_sys_u32(my_flags + kOffQFree +
                                              slot * 4 + p1) < need ||
             onecat::comm::ld_acquire_sys_u32(my_flags + kOffQFree +
                                              slot * 4 + p2) < need ||
             onecat::comm::ld_acquire_sys_u32(my_flags + kOffQFree +
                                              slot * 4 + p3) < need;) {
          onecat::comm::spin_miss(ptbl, misses);
          __nanosleep(64);
        }
      }
      __syncthreads();

      const int32_t tok_base = c << ChunkShift;
      const int32_t rows = min(ChunkRows, nt - tok_base);
      const size_t chunk_u4 =
          static_cast<size_t>(rows) * H_GRP * D * sizeof(__half) / 16u;
      const uint4* const my_q = reinterpret_cast<const uint4*>(
          q_self + static_cast<size_t>(tok_base) * H_GRP * D);
      uint4* const d1 = reinterpret_cast<uint4*>(
          get_slot_ptr(ptbl, t1, slot) +
          static_cast<size_t>(idx1) * rows * H_GRP * D);
      uint4* const d2 = reinterpret_cast<uint4*>(
          get_slot_ptr(ptbl, t2, slot) +
          static_cast<size_t>(idx2) * rows * H_GRP * D);
      uint4* const d3 = reinterpret_cast<uint4*>(
          get_slot_ptr(ptbl, t3, slot) +
          static_cast<size_t>(idx3) * rows * H_GRP * D);

      size_t i = tid_g;
#pragma unroll 1
      for (; i + stride_g < chunk_u4; i += stride_g * 2u) {
        const uint4 v0 = __ldcs(my_q + i);
        const uint4 v1 = __ldcs(my_q + i + stride_g);
        mla_pf_st_cs_v4(d1 + i, v0);
        mla_pf_st_cs_v4(d2 + i, v0);
        mla_pf_st_cs_v4(d3 + i, v0);
        mla_pf_st_cs_v4(d1 + i + stride_g, v1);
        mla_pf_st_cs_v4(d2 + i + stride_g, v1);
        mla_pf_st_cs_v4(d3 + i + stride_g, v1);
      }
      for (; i < chunk_u4; i += stride_g) {
        const uint4 v = __ldcs(my_q + i);
        mla_pf_st_cs_v4(d1 + i, v);
        mla_pf_st_cs_v4(d2 + i, v);
        mla_pf_st_cs_v4(d3 + i, v);
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived =
            atomicAdd(my_flags + kOffProdDone + slot, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(NProd)) {
          mla_pf_st_wt_u32(my_flags + kOffProdDone + slot, 0u);
          __threadfence();
          const uint32_t mark = static_cast<uint32_t>(c + 1);
          onecat::comm::st_release_sys_u32(
              get_flags_ptr(ptbl, p1) + kOffQReady + slot * 4 + dcp_rank, mark);
          onecat::comm::st_release_sys_u32(
              get_flags_ptr(ptbl, p2) + kOffQReady + slot * 4 + dcp_rank, mark);
          onecat::comm::st_release_sys_u32(
              get_flags_ptr(ptbl, p3) + kOffQReady + slot * 4 + dcp_rank, mark);
        }
      }
    }
  }

  // Consumer dynamic work queue (all resident CTAs including fallen-through
  // producers).
  while (true) {
    if (threadIdx.x == 0) {
      const onecat::comm::P2PDevTable* const ctbl = s_tbl;
      const int32_t nt = s_num_tokens;
      uint32_t* const mf = get_flags_ptr(ctbl, dcp_rank);
      const int32_t t = static_cast<int32_t>(atomicAdd(mf + kOffWorkCtr, 1u));
      if (t >= nt * kHalvesPerTok) {
        s_has_work = 0;
      } else {
        s_has_work = 1;
        const int32_t tok = (H_GRP == 16) ? (t >> 1) : t;
        const int32_t half_id = (H_GRP == 16) ? (t & 1) : 0;
        s_cur_tok = tok;
        s_cur_half = half_id;
        const int32_t c = tok >> ChunkShift;
        const int32_t slot = c & (NumSlots - 1);
        const int32_t tok_base = c << ChunkShift;
        const int32_t rows = min(ChunkRows, nt - tok_base);
        const int32_t off = tok - tok_base;
        const uint32_t need = static_cast<uint32_t>(c + 1);
        const __half* const slot_base = get_slot_ptr(ctbl, dcp_rank, slot);
        const __half* const q_self = s_q_self;
        auto wait_and_set = [&](int g) {
          if (g != dcp_rank) {
            for (uint32_t misses = 0u;
                 onecat::comm::ld_acquire_sys_u32(mf + kOffQReady + slot * 4 +
                                                  g) < need;) {
              onecat::comm::spin_miss(ctbl, misses);
              __nanosleep(64);
            }
            const int ig = (g > dcp_rank) ? (g - 1) : g;
            s_q_ptrs[g] =
                slot_base + (static_cast<size_t>(ig) * rows + off) * H_GRP * D;
          } else {
            s_q_ptrs[g] = q_self + static_cast<size_t>(tok) * H_GRP * D;
          }
        };
        if constexpr (H_GRP == 16) {
          const int g0 = (dcp_rank + (tok & 3) + half_id * 2) & 3;
          wait_and_set(g0);
          wait_and_set((g0 + 1) & 3);
        } else {
          wait_and_set(0);
          wait_and_set(1);
          wait_and_set(2);
          wait_and_set(3);
        }
      }
    }
    __syncthreads();
    if (!s_has_work) break;

    const MlaP2pPeers4 empty_peers{};
    mla_pf_h32_core_step<true, true, H_GRP>(
        run_ml, alpha_sh, s_wcnt, s_lwin, s_lcomp, s_win_start, s_q_start,
        s_first_pos, s_slot, any_rescale, s_q_ptrs, s_out_ptrs, s_lse_ptrs,
        &s_cur_tok, &s_cur_half, nullptr, empty_peers, win_ring_fp16,
        kv_normed_fp16, comp_cache_i8, comp_scales_fp32, block_table,
        token_to_seq, query_start_loc, state_slots, positions, topk_indices,
        nullptr, nullptr, peer_stride_bytes, 0, token_offset,
        max_blocks_per_seq, block_size, ratio, window_size, win_ring_len, topk,
        dcp_rank, &s_vdummy, &s_pdummy, 0, 0, softmax_scale);

    if (threadIdx.x == 0) {
      const onecat::comm::P2PDevTable* const ctbl = s_tbl;
      const int32_t c = s_cur_tok >> ChunkShift;
      const int32_t slot = c & (NumSlots - 1);
      const int32_t tok_base = c << ChunkShift;
      const int32_t rows = min(ChunkRows, s_num_tokens - tok_base);
      uint32_t* const mf = get_flags_ptr(ctbl, dcp_rank);
      const uint32_t done = atomicAdd(mf + kOffConsDone + slot, 1u) + 1u;
      if (done == static_cast<uint32_t>(rows * kHalvesPerTok)) {
        mla_pf_st_wt_u32(mf + kOffConsDone + slot, 0u);
        __threadfence();
        const uint32_t mark = static_cast<uint32_t>(c + 1);
        const int p1 = (dcp_rank + 1) & 3;
        const int p2 = (dcp_rank + 2) & 3;
        const int p3 = (dcp_rank + 3) & 3;
        onecat::comm::st_release_sys_u32(
            get_flags_ptr(ctbl, p1) + kOffQFree + slot * 4 + dcp_rank, mark);
        onecat::comm::st_release_sys_u32(
            get_flags_ptr(ctbl, p2) + kOffQFree + slot * 4 + dcp_rank, mark);
        onecat::comm::st_release_sys_u32(
            get_flags_ptr(ctbl, p3) + kOffQFree + slot * 4 + dcp_rank, mark);
      }
    }
    __syncthreads();
  }

  // Fused 4-GPU post-barrier + local_gen commit (matches nvlink_prefill_sandwich).
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const onecat::comm::P2PDevTable* const etbl = s_tbl;
    if (atomicAdd(etbl->done_counter, 1u) == gridDim.x - 1u) {
      __threadfence_system();
      *etbl->done_counter = 0u;
      const uint32_t gen = s_gen;
      const uint32_t bar_slot = gen & 1u;
      for (int s = 1; s < 4; ++s) {
        const int p = (dcp_rank + s) & 3;
        onecat::comm::st_release_sys_u32(
            &etbl->gather_flags[bar_slot][p][dcp_rank], gen);
      }
      for (int s = 1; s < 4; ++s) {
        const int p = (dcp_rank + s) & 3;
        const uint32_t* fp = &etbl->gather_flags[bar_slot][dcp_rank][p];
        for (uint32_t misses = 0u;
             static_cast<int32_t>(onecat::comm::ld_acquire_sys_u32(fp) - gen) <
             0;) {
          onecat::comm::spin_miss(etbl, misses);
          __nanosleep(64);
        }
      }
      *etbl->local_gen = gen;
      __threadfence();
    }
  }
}

template <bool DirectP2p, int H_GRP = 16>
inline void ensure_mla_dcp_prefill_h32_2cta_smem(uint32_t dev_bit) {
  static std::atomic<uint32_t> smem_mask{0u};
  mla_ensure_max_smem(mla_dcp_int8_prefill_h32_2cta_kernel<DirectP2p, H_GRP>,
                      smem_mask, dev_bit, kPrefillH32DynSmem);
}

template <int H_GRP = 16>
inline bool ensure_mla_dcp_prefill_h32_push_ring_ready(uint32_t dev_bit) {
  static std::atomic<uint32_t> smem_mask{0u};
  static std::atomic<uint32_t> occ_checked{0u};
  static std::atomic<uint32_t> occ_ok{0u};
  mla_ensure_max_smem(mla_dcp_int8_prefill_h32_push_ring_kernel<H_GRP>,
                      smem_mask, dev_bit, kPrefillH32DynSmem);
  if (dev_bit != 0u &&
      (occ_checked.load(std::memory_order_acquire) & dev_bit) != 0u) {
    return (occ_ok.load(std::memory_order_relaxed) & dev_bit) != 0u;
  }
  int active_blocks = 0;
  const bool ok =
      (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
           &active_blocks, mla_dcp_int8_prefill_h32_push_ring_kernel<H_GRP>,
           256, kPrefillH32DynSmem) == cudaSuccess &&
       active_blocks >= 2);
  if (dev_bit != 0u) {
    if (ok) occ_ok.fetch_or(dev_bit, std::memory_order_relaxed);
    occ_checked.fetch_or(dev_bit, std::memory_order_release);
  }
  return ok;
}

inline void preload_mla_dcp_prefill_h32_2cta_smem(uint32_t dev_bit) {
  ensure_mla_dcp_prefill_h32_2cta_smem<false, 16>(dev_bit);
  ensure_mla_dcp_prefill_h32_2cta_smem<true, 16>(dev_bit);
  ensure_mla_dcp_prefill_h32_2cta_smem<false, 8>(dev_bit);
  ensure_mla_dcp_prefill_h32_2cta_smem<true, 8>(dev_bit);
  (void)ensure_mla_dcp_prefill_h32_push_ring_ready<16>(dev_bit);
  (void)ensure_mla_dcp_prefill_h32_push_ring_ready<8>(dev_bit);
}

template <bool DirectP2p, int H_GRP = 16>
inline OnecatStatus launch_mla_dcp_prefill_h32_2cta(
    const OnecatMlaDcpInt8AttnDesc* desc, const MlaP2pPeers4& peers,
    uint32_t dev_bit, cudaStream_t cu_stream) {
  ensure_mla_dcp_prefill_h32_2cta_smem<DirectP2p, H_GRP>(dev_bit);
  const unsigned int halves = (H_GRP == 16) ? 2u : 1u;
  const dim3 grid(halves, static_cast<unsigned int>(desc->num_tokens));
  mla_dcp_int8_prefill_h32_2cta_kernel<DirectP2p, H_GRP>
      <<<grid, 256, kPrefillH32DynSmem, cu_stream>>>(
          DirectP2p ? nullptr : static_cast<const __half*>(desc->q_fp16),
          peers, static_cast<const __half*>(desc->win_ring_fp16),
          static_cast<const __half*>(desc->kv_normed_fp16),
          static_cast<const int8_t*>(desc->comp_cache_i8),
          desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
          desc->query_start_loc, desc->state_slots, desc->positions,
          desc->topk_indices, DirectP2p ? nullptr : desc->out_local_fp16,
          DirectP2p ? nullptr : desc->lse_local_fp32, desc->peer_stride_bytes,
          desc->num_tokens, desc->token_offset, desc->max_blocks_per_seq,
          desc->block_size, desc->ratio, desc->window_size, desc->win_ring_len,
          desc->topk, desc->dcp_rank, desc->virtual_dummy_block,
          desc->phys_dummy_block, desc->softmax_scale);
  return onecat::detail::check_cuda(
      cudaGetLastError(),
      DirectP2p ? "onecat_attn_mla_dcp_int8_p2p(prefill_h32_2cta)"
                : "onecat_attn_mla_dcp_int8(prefill_h32_2cta)");
}

// Launches the fused 4-GPU Push-Ring prefill kernel when all preconditions
// hold; sets `*launched = true` on launch (caller must NOT emit separate
// pre/post p2p_barrier). Returns `*launched = false` to fall back cleanly.
template <int H_GRP = 16>
inline OnecatStatus try_launch_mla_dcp_prefill_h32_push_ring(
    OnecatComm comm, const OnecatMlaDcpInt8AttnDesc* desc,
    const MlaP2pPeers4& peers, int target_dev, uint32_t dev_bit,
    cudaStream_t cu_stream, bool* launched) {
  *launched = false;
  if (!comm || comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      comm->world_size != 4 || !comm->has_nvlink_p2p || !comm->p2p_group ||
      comm->rank != desc->dcp_rank ||
      desc->num_tokens < kPrefillH32PushRingMinTokens) {
    return ONECAT_OK;
  }
  const auto& pg = *comm->p2p_group;
  if (!pg.all_p2p || pg.host_mapped || pg.dev_tables[comm->rank] == nullptr ||
      pg.abort_word == nullptr || pg.local_gen[comm->rank] == nullptr ||
      pg.done_counter[comm->rank] == nullptr) {
    return ONECAT_OK;
  }
  for (int r = 0; r < 4; ++r) {
    if (pg.stage_in[0][r] == nullptr || pg.stage_in[1][r] == nullptr ||
        pg.stage_out[0][r] == nullptr || pg.stage_out[1][r] == nullptr ||
        pg.ready_flags[0][r] == nullptr || pg.ready_flags[1][r] == nullptr ||
        pg.gather_flags[0][r] == nullptr || pg.gather_flags[1][r] == nullptr) {
      return ONECAT_OK;
    }
  }
  int32_t stream_sms = 0;
  if (onecat::comm::query_stream_sm_count(target_dev, cu_stream, &stream_sms) !=
          ONECAT_OK ||
      stream_sms < 32) {
    return ONECAT_OK;
  }
  if (!ensure_mla_dcp_prefill_h32_push_ring_ready<H_GRP>(dev_bit)) {
    return ONECAT_OK;
  }
  // Reserve 2 SMs for concurrent full-duplex PP IB ncclDevKernel_SendRecv
  // (1 recv + 1 send, each 48 KiB SMEM) so all persistent Push-Ring CTAs fit in
  // 1 co-resident wave without 2nd-wave tail stalls or producer starvation.
  const int32_t usable_sms = (stream_sms > 36) ? (stream_sms - 2) : stream_sms;
  const unsigned int grid_ctas = static_cast<unsigned int>(usable_sms * 2);
  mla_dcp_int8_prefill_h32_push_ring_kernel<H_GRP><<<grid_ctas, 256,
                                              kPrefillH32DynSmem, cu_stream>>>(
      pg.dev_tables[comm->rank], peers,
      static_cast<const __half*>(desc->win_ring_fp16),
      static_cast<const __half*>(desc->kv_normed_fp16),
      static_cast<const int8_t*>(desc->comp_cache_i8), desc->comp_scales_fp32,
      desc->block_table, desc->token_to_seq, desc->query_start_loc,
      desc->state_slots, desc->positions, desc->topk_indices,
      desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
      desc->max_blocks_per_seq, desc->block_size, desc->ratio,
      desc->window_size, desc->win_ring_len, desc->topk, desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block, desc->softmax_scale);
  *launched = true;
  return onecat::detail::check_cuda(
      cudaGetLastError(),
      "onecat_attn_mla_dcp_int8_p2p(prefill_h32_push_ring)");
}

}  // namespace onecat::mla_detail

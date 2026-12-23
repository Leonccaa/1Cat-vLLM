// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: Single-Kernel 80-CTA Fused NVLink LL
// AllReduce + Optional W2 Split-Group-4 Reduce & Shared Expert Fold + FP32 mHC
// Expand/Collapse + Split-80 Projection + In-Kernel Grid Barrier + Collapse
// RMSNorm + Sinkhorn (H=5120, M<=16, TP2/TP4 full-mesh or TP8 dual-island).
//
// Eliminates BOTH `v41_mhc_sinkhorn_reduce80_scale_kernel` (86 launches/round)
// AND `moe_qpn_w2_sg_red_kernel` (40 launches/round) PLUS `collapse_cbuf_fp32`
// and `d_block_out_fp32` HBM round-trips!
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.
#pragma once

#include "comm/nvlink_comm_common.cuh"
#include "mla_common.cuh"

namespace onecat::mla_detail {

__device__ __forceinline__ float v41_mhc_ld_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

template <bool HALF>
__device__ __forceinline__ uint4 v41_bridge8_owner_hop1_to_hop2(
    const onecat::comm::P2PDevTable* __restrict__ tbl, uint4* mine,
    uint32_t parity, int local, int br, int p1, int p2, int p3, uint4 own_v,
    size_t loc) {
  using namespace onecat::comm;
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  const uint4 v0 =
      (local == 0) ? own_v : ll_ar_poll_peer<HALF>(tbl, mine + loc);
  const uint4 v1 =
      (local == 1) ? own_v : ll_ar_poll_peer<HALF>(tbl, mine + kChanU4 + loc);
  const uint4 v2 = (local == 2)
                       ? own_v
                       : ll_ar_poll_peer<HALF>(tbl, mine + 2u * kChanU4 + loc);
  const uint4 v3 = (local == 3)
                       ? own_v
                       : ll_ar_poll_peer<HALF>(tbl, mine + 3u * kChanU4 + loc);
  st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
  st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc, kEmpty);
  st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc, kEmpty);
  const uint4 is_esc =
      ll_ar_escape_u4<HALF>(ll_ar_sum4<HALF>(v0, v1, v2, v3));
  st_volatile_v4_u32(tbl->ll_ar_buf[parity][br] + 4u * kChanU4 + loc, is_esc);
  return is_esc;
}

template <bool HALF>
__device__ __forceinline__ uint4 v41_bridge8_finish(
    const onecat::comm::P2PDevTable* __restrict__ tbl, uint4* mine,
    uint32_t parity, int island, int ib0, int p1, int p2, int p3, bool is_owner,
    uint4 is_esc, size_t loc) {
  using namespace onecat::comm;
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  if (!is_owner) {
    const uint4 res = ll_ar_poll_peer<HALF>(tbl, mine + 5u * kChanU4 + loc);
    st_volatile_v4_u32(mine + 5u * kChanU4 + loc, kEmpty);
    return res;
  }
  const uint4 peer_is = ll_ar_poll_peer<HALF>(tbl, mine + 4u * kChanU4 + loc);
  st_volatile_v4_u32(mine + 4u * kChanU4 + loc, kEmpty);
  const uint4 total = (island == 0) ? ll_ar_sum2<HALF>(is_esc, peer_is)
                                    : ll_ar_sum2<HALF>(peer_is, is_esc);
  const uint4 total_esc = ll_ar_escape_u4<HALF>(total);
  st_volatile_v4_u32(tbl->ll_ar_buf[parity][ib0 | p1] + 5u * kChanU4 + loc,
                     total_esc);
  st_volatile_v4_u32(tbl->ll_ar_buf[parity][ib0 | p2] + 5u * kChanU4 + loc,
                     total_esc);
  st_volatile_v4_u32(tbl->ll_ar_buf[parity][ib0 | p3] + 5u * kChanU4 + loc,
                     total_esc);
  return total_esc;
}

template <int WORLD_SIZE, bool BlockOutFp32, bool FuseW2Sg4, int MAX_M,
          bool FinalOnly, bool Owner3Hop = false>
__global__ __launch_bounds__(256, 2) void v41_ll_ar_mhc_fused_h5120_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const void* __restrict__ prev_block_out,
    const float* __restrict__ prev_w2_sg4_fp32,
    const __half* __restrict__ prev_shared_fp16,
    float* __restrict__ hidden_inout_fp32, const float* __restrict__ post_fp32,
    const float* __restrict__ comb_fp32,
    const float* __restrict__ collapse_pre_fp32,
    const __half* __restrict__ collapse_norm_w_fp16,
    __half* __restrict__ collapse_out_fp16,
    const __half* __restrict__ next_fn_fp16,
    const float* __restrict__ next_scale_fp32,
    const float* __restrict__ next_base_fp32, float* __restrict__ out_pre_fp32,
    float* __restrict__ out_post_fp32, float* __restrict__ out_comb_fp32,
    float* __restrict__ partials_fp32, int32_t num_tokens, float norm_eps,
    float hc_eps, int32_t sinkhorn_iters) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4 || WORLD_SIZE == 8);
  static_assert(!FuseW2Sg4 || BlockOutFp32);
  static_assert(!Owner3Hop || WORLD_SIZE == 8);
  static_assert(MAX_M == 8 || MAX_M == 16 || MAX_M == 24);
  using namespace onecat::comm;
  constexpr int kPasses = (MAX_M + 15) / 16;

  __shared__ float4 s_x[FinalOnly ? 1 : MAX_M][FinalOnly ? 1 : 4]
                       [FinalOnly ? 1 : 16];
  __shared__ float4 s_cv[MAX_M][16];
  __shared__ float s_m[FinalOnly ? 1 : 26];
  __shared__ float s_inv_c[MAX_M];

  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr int64_t H = 5120;
  constexpr int64_t H4 = 1280;
  constexpr int64_t H_FP16_U4 = 640;

  const int32_t h_split = static_cast<int32_t>(blockIdx.x);  // 0..79
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t half_w = lane >> 4;  // 0 or 1
  const int32_t sub = lane & 15;     // 0..15
  const int32_t m_loc = (warp << 1) + half_w;
  const int32_t col_base4 = h_split * 16;
  const int32_t idx4 = col_base4 + sub;
  const int32_t col_u4_fp16 = h_split * 8;

  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + h_split) & 1u;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int br = self ^ 4;
  const int owner_local =
      (WORLD_SIZE == 8) ? bridge8_owner_local(h_split) : 0;
  const int owner_rank = ib0 | owner_local;
  const bool is_owner = (local == owner_local);

  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1)
                                   : ((WORLD_SIZE == 4) ? ((self + 1) & 3)
                                                        : ((local + 1) & 3));
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3)
                                   : ((WORLD_SIZE == 8) ? ((local + 2) & 3) : 0);
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3)
                                   : ((WORLD_SIZE == 8) ? ((local + 3) & 3) : 0);
  const size_t blk_off = static_cast<size_t>(h_split) * kLlArBlockStrideU4;
  uint4* const tx1 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p1] +
             static_cast<size_t>(local) * kChanU4)
          : (tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4);
  uint4* const tx2 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p2] +
             static_cast<size_t>(local) * kChanU4)
          : ((WORLD_SIZE == 4) ? (tbl->ll_ar_buf[parity][p2] +
                                  static_cast<size_t>(self) * kChanU4)
                               : nullptr);
  uint4* const tx3 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p3] +
             static_cast<size_t>(local) * kChanU4)
          : ((WORLD_SIZE == 4) ? (tbl->ll_ar_buf[parity][p3] +
                                  static_cast<size_t>(self) * kChanU4)
                               : nullptr);

  // Phase 1: Load/reduce own partial ONCE in registers and push Hop 1 at t = 0:
  //   - TP8: symmetric 1-hop bridge exchange `self <-> self ^ 4` on channel [4]
  //   - TP2/TP4: direct 1-hop full-mesh push to peers
  // Push ALL passes before polling so M=17..24 rides ONE single NVLink RTT!
  uint4 own_v[kPasses];
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    own_v[p] = make_uint4(0u, 0u, 0u, 0u);
    const int32_t tok = m_loc + p * 16;
    const size_t loc =
        blk_off + static_cast<size_t>(tok) * (BlockOutFp32 ? 16u : 8u) + sub;
    if (tok < num_tokens && (BlockOutFp32 || sub < 8)) {
      if constexpr (FuseW2Sg4) {
        const size_t stride4 = static_cast<size_t>(num_tokens) * H4;
        const size_t base4 = static_cast<size_t>(tok) * H4 + idx4;
        const float4* const p4 =
            reinterpret_cast<const float4*>(prev_w2_sg4_fp32);
        float4 acc = __ldg(p4 + base4);
        const float4 v1 = __ldg(p4 + stride4 + base4);
        const float4 v2 = __ldg(p4 + 2u * stride4 + base4);
        const float4 v3 = __ldg(p4 + 3u * stride4 + base4);
        acc.x = ((acc.x + v1.x) + v2.x) + v3.x;
        acc.y = ((acc.y + v1.y) + v2.y) + v3.y;
        acc.z = ((acc.z + v1.z) + v2.z) + v3.z;
        acc.w = ((acc.w + v1.w) + v2.w) + v3.w;
        if (prev_shared_fp16 != nullptr) {
          const uint2 sh =
              __ldg(reinterpret_cast<const uint2*>(prev_shared_fp16) + base4);
          const float2 sa = __half22float2(u32_to_half2(sh.x));
          const float2 sb = __half22float2(u32_to_half2(sh.y));
          acc.x += sa.x;
          acc.y += sa.y;
          acc.z += sb.x;
          acc.w += sb.y;
        }
        const uint4 raw =
            make_uint4(__float_as_uint(acc.x), __float_as_uint(acc.y),
                       __float_as_uint(acc.z), __float_as_uint(acc.w));
        own_v[p] = ll_ar_escape_u4<false>(raw);
      } else if constexpr (BlockOutFp32) {
        const uint4* const in_u4 =
            reinterpret_cast<const uint4*>(prev_block_out);
        own_v[p] = ll_ar_escape_u4<false>(
            in_u4[static_cast<int64_t>(tok) * H4 + idx4]);
      } else {
        const uint4* const in_u4 =
            reinterpret_cast<const uint4*>(prev_block_out);
        own_v[p] = ll_ar_escape_u4<true>(
            in_u4[static_cast<int64_t>(tok) * H_FP16_U4 + col_u4_fp16 + sub]);
      }

      if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
        if (!is_owner) {
          st_volatile_v4_u32(
              tbl->ll_ar_buf[parity][owner_rank] +
                  static_cast<size_t>(local) * kChanU4 + loc,
              own_v[p]);
        }
      } else if constexpr (WORLD_SIZE == 8) {
        st_volatile_v4_u32(tbl->ll_ar_buf[parity][br] + 4u * kChanU4 + loc,
                           own_v[p]);
      } else {
        st_volatile_v4_u32(tx1 + loc, own_v[p]);
        if constexpr (WORLD_SIZE == 4) {
          st_volatile_v4_u32(tx2 + loc, own_v[p]);
          st_volatile_v4_u32(tx3 + loc, own_v[p]);
        }
      }
    }
  }

  // Phase 2a: Overlapped behind Hop 1 NVLink RTT — stream next_fn_fp16 via __ldcs!
  const int32_t s0 = half_w;
  const int32_t s1 = s0 + 2;
  const int32_t c0 = warp * 3;
  uint2 wu0_0{}, wu1_0{}, wu0_1{}, wu1_1{}, wu0_2{}, wu1_2{};
  if constexpr (!FinalOnly) {
    const uint2* const w_row0 = reinterpret_cast<const uint2*>(
        next_fn_fp16 + static_cast<int64_t>(c0) * 20480);
    const uint2* const w_row1 = reinterpret_cast<const uint2*>(
        next_fn_fp16 + static_cast<int64_t>(c0 + 1) * 20480);
    const uint2* const w_row2 = reinterpret_cast<const uint2*>(
        next_fn_fp16 + static_cast<int64_t>(c0 + 2) * 20480);
    const int64_t w_off0 = static_cast<int64_t>(s0) * H4 + idx4;
    const int64_t w_off1 = static_cast<int64_t>(s1) * H4 + idx4;
    wu0_0 = __ldcs(w_row0 + w_off0);
    wu1_0 = __ldcs(w_row0 + w_off1);
    wu0_1 = __ldcs(w_row1 + w_off0);
    wu1_1 = __ldcs(w_row1 + w_off1);
    wu0_2 = __ldcs(w_row2 + w_off0);
    wu1_2 = __ldcs(w_row2 + w_off1);
  }

  // Phase 2b (TP8):
  //   - Owner3Hop=true: owner reduces Hop 1 intra-island -> pushes Hop 2 bridge
  //     (0.75x vs 2.00x bottleneck 1-link traffic -> huge win for >160 KiB!).
  //   - Owner3Hop=false: finish Hop 1 bridge exchange -> push Hop 2 intra-island.
  if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
    if (is_owner) {
#pragma unroll
      for (int p = 0; p < kPasses; ++p) {
        const int32_t tok = m_loc + p * 16;
        const size_t loc =
            blk_off + static_cast<size_t>(tok) * (BlockOutFp32 ? 16u : 8u) + sub;
        if (tok < num_tokens && (BlockOutFp32 || sub < 8)) {
          own_v[p] = v41_bridge8_owner_hop1_to_hop2<!BlockOutFp32>(
              tbl, mine, parity, local, br, p1, p2, p3, own_v[p], loc);
        }
      }
    }
  } else if constexpr (WORLD_SIZE == 8) {
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
      const int32_t tok = m_loc + p * 16;
      const size_t loc =
          blk_off + static_cast<size_t>(tok) * (BlockOutFp32 ? 16u : 8u) + sub;
      if (tok < num_tokens && (BlockOutFp32 || sub < 8)) {
        const uint4 peer_br =
            ll_ar_poll_peer<!BlockOutFp32>(tbl, mine + 4u * kChanU4 + loc);
        st_volatile_v4_u32(mine + 4u * kChanU4 + loc, kEmpty);
        const uint4 pair_sum =
            (island == 0) ? ll_ar_sum2<!BlockOutFp32>(own_v[p], peer_br)
                          : ll_ar_sum2<!BlockOutFp32>(peer_br, own_v[p]);
        own_v[p] = ll_ar_escape_u4<!BlockOutFp32>(pair_sum);
        st_volatile_v4_u32(tx1 + loc, own_v[p]);
        st_volatile_v4_u32(tx2 + loc, own_v[p]);
        st_volatile_v4_u32(tx3 + loc, own_v[p]);
      }
    }
  }

  auto comb_mix = [](float4 a0, float4 a1, float4 a2, float4 a3, float k0,
                     float k1, float k2, float k3) -> float4 {
    return make_float4(
        fmaf(k3, a3.x, fmaf(k2, a2.x, fmaf(k1, a1.x, k0 * a0.x))),
        fmaf(k3, a3.y, fmaf(k2, a2.y, fmaf(k1, a1.y, k0 * a0.y))),
        fmaf(k3, a3.z, fmaf(k2, a2.z, fmaf(k1, a1.z, k0 * a0.z))),
        fmaf(k3, a3.w, fmaf(k2, a2.w, fmaf(k1, a1.w, k0 * a0.w))));
  };

  // Phase 3: Overlapped hidden_inout_fp32 load + comb_mix -> Finish Hop 2 LL AR
  // + mHC Expand + Collapse (in SMEM, zero cbuf HBM!).
  const int my_id = (WORLD_SIZE == 8) ? local : self;
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    if (((warp << 1) + p * 16) < num_tokens) {
      const int32_t tok = m_loc + p * 16;
      const bool tok_ok = (tok < num_tokens);
      const size_t loc =
          blk_off + static_cast<size_t>(tok) * (BlockOutFp32 ? 16u : 8u) + sub;
      float xsq = 0.0f;
      float csq = 0.0f;
      float4* b0 = nullptr;
      float4 m0{}, m1{}, m2{}, m3{};
      if (tok_ok) {
        b0 = reinterpret_cast<float4*>(
            hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * H);
        const float4 r0 = b0[idx4];
        const float4 r1 = b0[H4 + idx4];
        const float4 r2 = b0[2 * H4 + idx4];
        const float4 r3 = b0[3 * H4 + idx4];
        const float* const cm = comb_fp32 + static_cast<int64_t>(tok) * 16;
        m0 = comb_mix(r0, r1, r2, r3, __ldg(cm + 0), __ldg(cm + 4),
                      __ldg(cm + 8), __ldg(cm + 12));
        m1 = comb_mix(r0, r1, r2, r3, __ldg(cm + 1), __ldg(cm + 5),
                      __ldg(cm + 9), __ldg(cm + 13));
        m2 = comb_mix(r0, r1, r2, r3, __ldg(cm + 2), __ldg(cm + 6),
                      __ldg(cm + 10), __ldg(cm + 14));
        m3 = comb_mix(r0, r1, r2, r3, __ldg(cm + 3), __ldg(cm + 7),
                      __ldg(cm + 11), __ldg(cm + 15));
      }

      float4 xv{};
      if constexpr (BlockOutFp32) {
        if (tok_ok) {
          uint4 sum_u4;
          if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
            sum_u4 = v41_bridge8_finish<false>(tbl, mine, parity, island, ib0,
                                               p1, p2, p3, is_owner, own_v[p],
                                               loc);
          } else if constexpr (WORLD_SIZE == 2) {
            const uint4 v0 = (self == 0)
                                 ? own_v[p]
                                 : ll_ar_poll_peer<false>(tbl, mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v[p]
                            : ll_ar_poll_peer<false>(tbl, mine + kChanU4 + loc);
            sum_u4 = ll_ar_sum2<false>(v0, v1);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
          } else {
            const uint4 v0 = (my_id == 0)
                                 ? own_v[p]
                                 : ll_ar_poll_peer<false>(tbl, mine + loc);
            const uint4 v1 = (my_id == 1) ? own_v[p]
                                          : ll_ar_poll_peer<false>(
                                                tbl, mine + kChanU4 + loc);
            const uint4 v2 = (my_id == 2) ? own_v[p]
                                          : ll_ar_poll_peer<false>(
                                                tbl, mine + 2u * kChanU4 + loc);
            const uint4 v3 = (my_id == 3) ? own_v[p]
                                          : ll_ar_poll_peer<false>(
                                                tbl, mine + 3u * kChanU4 + loc);
            sum_u4 = ll_ar_sum4<false>(v0, v1, v2, v3);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                               kEmpty);
          }
          xv = make_float4(__uint_as_float(sum_u4.x), __uint_as_float(sum_u4.y),
                           __uint_as_float(sum_u4.z),
                           __uint_as_float(sum_u4.w));
        }
      } else {
        uint32_t sx0 = 0u, sx1 = 0u, sx2 = 0u, sx3 = 0u;
        if (tok_ok && sub < 8) {
          uint4 sum_u4;
          if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
            sum_u4 = v41_bridge8_finish<true>(tbl, mine, parity, island, ib0,
                                              p1, p2, p3, is_owner, own_v[p],
                                              loc);
          } else if constexpr (WORLD_SIZE == 2) {
            const uint4 v0 =
                (self == 0) ? own_v[p] : ll_ar_poll_peer<true>(tbl, mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v[p]
                            : ll_ar_poll_peer<true>(tbl, mine + kChanU4 + loc);
            sum_u4 = ll_ar_sum2<true>(v0, v1);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
          } else {
            const uint4 v0 = (my_id == 0)
                                 ? own_v[p]
                                 : ll_ar_poll_peer<true>(tbl, mine + loc);
            const uint4 v1 =
                (my_id == 1) ? own_v[p]
                             : ll_ar_poll_peer<true>(tbl, mine + kChanU4 + loc);
            const uint4 v2 = (my_id == 2) ? own_v[p]
                                          : ll_ar_poll_peer<true>(
                                                tbl, mine + 2u * kChanU4 + loc);
            const uint4 v3 = (my_id == 3) ? own_v[p]
                                          : ll_ar_poll_peer<true>(
                                                tbl, mine + 3u * kChanU4 + loc);
            sum_u4 = ll_ar_sum4<true>(v0, v1, v2, v3);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                               kEmpty);
          }
          sx0 = sum_u4.x;
          sx1 = sum_u4.y;
          sx2 = sum_u4.z;
          sx3 = sum_u4.w;
        }
        const int src_l = (half_w << 4) | (sub >> 1);
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, sx0, src_l);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, sx1, src_l);
        const uint32_t b0_u = __shfl_sync(0xFFFFFFFFu, sx2, src_l);
        const uint32_t b1_u = __shfl_sync(0xFFFFFFFFu, sx3, src_l);
        if (tok_ok) {
          const uint32_t h0 = (sub & 1) ? b0_u : a0;
          const uint32_t h1 = (sub & 1) ? b1_u : a1;
          const float2 xa = __half22float2(u32_to_half2(h0));
          const float2 xb = __half22float2(u32_to_half2(h1));
          xv = make_float4(xa.x, xa.y, xb.x, xb.y);
        }
      }

      if (tok_ok) {
        const float* const pv = post_fp32 + static_cast<int64_t>(tok) * 4;
        const float* const cp =
            collapse_pre_fp32 + static_cast<int64_t>(tok) * 4;
        const float p0 = __ldg(pv + 0), p1_w = __ldg(pv + 1),
                    p2_w = __ldg(pv + 2), p3_w = __ldg(pv + 3);
        const float cp0 = __ldg(cp + 0), cp1 = __ldg(cp + 1),
                    cp2 = __ldg(cp + 2), cp3 = __ldg(cp + 3);
        const float4 n0 =
            make_float4(fmaf(p0, xv.x, m0.x), fmaf(p0, xv.y, m0.y),
                        fmaf(p0, xv.z, m0.z), fmaf(p0, xv.w, m0.w));
        const float4 n1 =
            make_float4(fmaf(p1_w, xv.x, m1.x), fmaf(p1_w, xv.y, m1.y),
                        fmaf(p1_w, xv.z, m1.z), fmaf(p1_w, xv.w, m1.w));
        const float4 n2 =
            make_float4(fmaf(p2_w, xv.x, m2.x), fmaf(p2_w, xv.y, m2.y),
                        fmaf(p2_w, xv.z, m2.z), fmaf(p2_w, xv.w, m2.w));
        const float4 n3 =
            make_float4(fmaf(p3_w, xv.x, m3.x), fmaf(p3_w, xv.y, m3.y),
                        fmaf(p3_w, xv.z, m3.z), fmaf(p3_w, xv.w, m3.w));
        b0[idx4] = n0;
        b0[H4 + idx4] = n1;
        b0[2 * H4 + idx4] = n2;
        b0[3 * H4 + idx4] = n3;
        if constexpr (!FinalOnly) {
          s_x[tok][0][sub] = n0;
          s_x[tok][1][sub] = n1;
          s_x[tok][2][sub] = n2;
          s_x[tok][3][sub] = n3;
        }
        const float4 cv = make_float4(
            fmaf(cp3, n3.x, fmaf(cp2, n2.x, fmaf(cp1, n1.x, cp0 * n0.x))),
            fmaf(cp3, n3.y, fmaf(cp2, n2.y, fmaf(cp1, n1.y, cp0 * n0.y))),
            fmaf(cp3, n3.z, fmaf(cp2, n2.z, fmaf(cp1, n1.z, cp0 * n0.z))),
            fmaf(cp3, n3.w, fmaf(cp2, n2.w, fmaf(cp1, n1.w, cp0 * n0.w))));
        s_cv[tok][sub] = cv;
        csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
        if constexpr (!FinalOnly) {
          xsq = fmaf(n0.x, n0.x,
                     fmaf(n0.y, n0.y, fmaf(n0.z, n0.z, n0.w * n0.w)));
          xsq = fmaf(n1.x, n1.x,
                     fmaf(n1.y, n1.y, fmaf(n1.z, n1.z, fmaf(n1.w, n1.w, xsq))));
          xsq = fmaf(n2.x, n2.x,
                     fmaf(n2.y, n2.y, fmaf(n2.z, n2.z, fmaf(n2.w, n2.w, xsq))));
          xsq = fmaf(n3.x, n3.x,
                     fmaf(n3.y, n3.y, fmaf(n3.z, n3.z, fmaf(n3.w, n3.w, xsq))));
        }
      }
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        if constexpr (!FinalOnly) {
          xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
        }
        csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
      }
      if (tok_ok && sub == 0) {
        if constexpr (!FinalOnly) {
          partials_fp32[(static_cast<int64_t>(tok) * 26 + 24) * 80 + h_split] =
              xsq;
        }
        partials_fp32[(static_cast<int64_t>(tok) * 26 + 25) * 80 + h_split] =
            csq;
      }
    }
  }
  __syncthreads();

  if constexpr (!FinalOnly) {
    auto dot_hoisted = [&](int32_t c_idx, uint2 wu0, uint2 wu1) {
      const float2 wa0 = __half22float2(u32_to_half2(wu0.x));
      const float2 wb0 = __half22float2(u32_to_half2(wu0.y));
      const float2 wa1 = __half22float2(u32_to_half2(wu1.x));
      const float2 wb1 = __half22float2(u32_to_half2(wu1.y));
      for (int32_t m = 0; m < num_tokens; ++m) {
        const float4 xv0 = s_x[m][s0][sub];
        const float4 xv1 = s_x[m][s1][sub];
        float d = fmaf(xv0.x, wa0.x,
                       fmaf(xv0.y, wa0.y, fmaf(xv0.z, wb0.x, xv0.w * wb0.y)));
        d = fmaf(xv1.x, wa1.x,
                 fmaf(xv1.y, wa1.y, fmaf(xv1.z, wb1.x, fmaf(xv1.w, wb1.y, d))));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          d += __shfl_xor_sync(0xFFFFFFFFu, d, mask);
        }
        if (lane == 0) {
          partials_fp32[(static_cast<int64_t>(m) * 26 + c_idx) * 80 + h_split] =
              d;
        }
      }
    };
    dot_hoisted(c0, wu0_0, wu1_0);
    dot_hoisted(c0 + 1, wu0_1, wu1_1);
    dot_hoisted(c0 + 2, wu0_2, wu1_2);
  }

  // Phase 4: 80-CTA Grid Arrival Barrier -> Parallel Collapse RMSNorm + Sinkhorn!
  __syncthreads();
  __threadfence();
  const uint32_t mhc_gen =
      ld_global_cv_u32(tbl->ll_ar_counter + 81 + h_split) + 1u;
  const uint32_t target = mhc_gen * static_cast<uint32_t>(kLlArBlocks);
  if (tid == 0) {
    atomicAdd(tbl->ll_ar_counter + 80, 1u);
    const long long t0 = clock64();
    unsigned iter = 0u;
    while (static_cast<int32_t>(
               ld_global_cv_u32(tbl->ll_ar_counter + 80) - target) < 0) {
      if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 4000000000LL)) {
        __trap();
      }
    }
  }
  __syncthreads();

  // For MAX_M == 8, issue CTAs 0..num_tokens-1 rows 0..24 first so Sinkhorn
  // inputs land earlier and warp 7 overlaps Sinkhorn with warps 0..3 collapse.
  auto reduce_mhc_rows = [&]() {
    if constexpr (!FinalOnly) {
      if (h_split < num_tokens) {
        const float* const base_p =
            partials_fp32 + static_cast<int64_t>(h_split) * 26 * 80;
        for (int32_t c = warp; c < 25; c += 8) {
          const float* const row = base_p + c * 80;
          float s = v41_mhc_ld_cg_f32(row + lane) +
                    v41_mhc_ld_cg_f32(row + lane + 32);
          if (lane < 16) s += v41_mhc_ld_cg_f32(row + lane + 64);
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
          }
          if (lane == 0) s_m[c] = s;
        }
      }
    }
  };
  if constexpr (MAX_M == 8) reduce_mhc_rows();

  // All 80 CTAs reduce csq (row 25) for each token via L2-coherent ld.global.cg.f32.
  for (int32_t tok = warp; tok < num_tokens; tok += 8) {
    const float* const row25 =
        partials_fp32 + (static_cast<int64_t>(tok) * 26 + 25) * 80;
    float s = v41_mhc_ld_cg_f32(row25 + lane) +
              v41_mhc_ld_cg_f32(row25 + lane + 32);
    if (lane < 16) s += v41_mhc_ld_cg_f32(row25 + lane + 64);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    }
    if (lane == 0) {
      s_inv_c[tok] = rsqrtf(s / 5120.0f + norm_eps);
    }
  }

  if constexpr (MAX_M != 8) reduce_mhc_rows();
  __syncthreads();

  // All 80 CTAs scale s_cv -> collapse_out_fp16 directly from SMEM (zero cbuf HBM!).
  if (m_loc < num_tokens) {
    const uint2 wu =
        __ldg(reinterpret_cast<const uint2*>(collapse_norm_w_fp16) + idx4);
    const float2 wa = __half22float2(u32_to_half2(wu.x));
    const float2 wb = __half22float2(u32_to_half2(wu.y));
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
      const int32_t tok = m_loc + p * 16;
      if (tok < num_tokens) {
        const float inv_c = s_inv_c[tok];
        const float4 cv = s_cv[tok][sub];
        const half2 h0 =
            __floats2half2_rn(cv.x * inv_c * wa.x, cv.y * inv_c * wa.y);
        const half2 h1 =
            __floats2half2_rn(cv.z * inv_c * wb.x, cv.w * inv_c * wb.y);
        reinterpret_cast<uint2*>(
            collapse_out_fp16 + static_cast<int64_t>(tok) * H)[idx4] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1));
      }
    }
  }

  // CTAs 0..num_tokens-1 finish Sinkhorn (exact match to reduce80_scale).
  // For MAX_M == 8, warps 0..3 write collapse_out while idle warp 7 overlaps Sinkhorn.
  if constexpr (!FinalOnly) {
    constexpr int32_t kSinkWarp = (MAX_M == 8) ? 7 : 0;
    if (h_split < num_tokens && warp == kSinkWarp) {
      const int32_t tok = h_split;
      const float inv_rms = rsqrtf(s_m[24] / 20480.0f + norm_eps);
      if (lane < 4) {
        const float p = (s_m[lane] * inv_rms) * __ldg(next_scale_fp32 + 0) +
                        __ldg(next_base_fp32 + lane);
        const float q = (s_m[4 + lane] * inv_rms) * __ldg(next_scale_fp32 + 1) +
                        __ldg(next_base_fp32 + 4 + lane);
        out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] =
            v41_sigmoid_f32(p) + hc_eps;
        out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] =
            2.0f * v41_sigmoid_f32(q);
      }
      float v = 0.0f;
      if (lane < 16) {
        v = (s_m[8 + lane] * inv_rms) * __ldg(next_scale_fp32 + 2) +
            __ldg(next_base_fp32 + 8 + lane);
      }
      float rmax = v;
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
      v = (lane < 16) ? expf(v - rmax) : 0.0f;

      float rsum = v;
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
      rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
      v = (lane < 16) ? (__fdividef(v, rsum) + hc_eps) : 0.0f;

      float csum = v;
      csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
      csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
      v = (lane < 16) ? __fdividef(v, csum + hc_eps) : 0.0f;

      for (int32_t it = 1; it < sinkhorn_iters; ++it) {
        float rs = v;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        v = (lane < 16) ? __fdividef(v, rs + hc_eps) : 0.0f;

        float cs = v;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        v = (lane < 16) ? __fdividef(v, cs + hc_eps) : 0.0f;
      }
      if (lane < 16) {
        out_comb_fp32[static_cast<int64_t>(tok) * 16 + lane] = v;
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    tbl->ll_ar_counter[h_split] = parity ^ 1u;
    tbl->ll_ar_counter[81 + h_split] = mhc_gen;
  }
}

// Zero-SMEM, zero-grid-barrier 80-CTA fused NVLink LL AllReduce + FP32 mHC
// Expand (H=5120, M<=64, TP2/TP4/TP8): eliminates standalone all_reduce +
// hc_expand_fp32 on Engram boundaries (L0, L13), PP stage egress (L19), and
// high-M final layers (L39 / DSpark5 L2 at M>24).
template <int WORLD_SIZE, bool BlockOutFp32, bool Owner3Hop>
__global__
__launch_bounds__(onecat::comm::kLlArThreads, onecat::comm::kLlMinBlocksPerSm) void v41_ll_ar_mhc_expand_only_h5120_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* __restrict__ post_fp32,
    const float* __restrict__ comb_fp32, int32_t num_tokens) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4 || WORLD_SIZE == 8);
  static_assert(!Owner3Hop || WORLD_SIZE == 8);
  using namespace onecat::comm;

  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr int64_t H = 5120;
  constexpr int64_t H4 = 1280;
  constexpr int64_t H_FP16_U4 = 640;

  const int32_t h_split = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t half_w = lane >> 4;
  const int32_t sub = lane & 15;
  const int32_t m_loc = (warp << 1) + half_w;
  const int32_t idx4 = h_split * 16 + sub;
  const int32_t col_u4_fp16 = h_split * 8;

  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + h_split) & 1u;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int br = self ^ 4;
  const int owner_local =
      (WORLD_SIZE == 8) ? bridge8_owner_local(h_split) : 0;
  const int owner_rank = ib0 | owner_local;
  const bool is_owner = (local == owner_local);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1)
                                   : ((WORLD_SIZE == 4) ? ((self + 1) & 3)
                                                        : ((local + 1) & 3));
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3)
                                   : ((WORLD_SIZE == 8) ? ((local + 2) & 3) : 0);
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3)
                                   : ((WORLD_SIZE == 8) ? ((local + 3) & 3) : 0);
  const size_t blk_off = static_cast<size_t>(h_split) * kLlArBlockStrideU4;
  uint4* const tx1 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p1] +
             static_cast<size_t>(local) * kChanU4)
          : (tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4);
  uint4* const tx2 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p2] +
             static_cast<size_t>(local) * kChanU4)
          : ((WORLD_SIZE == 4) ? (tbl->ll_ar_buf[parity][p2] +
                                  static_cast<size_t>(self) * kChanU4)
                               : nullptr);
  uint4* const tx3 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p3] +
             static_cast<size_t>(local) * kChanU4)
          : ((WORLD_SIZE == 4) ? (tbl->ll_ar_buf[parity][p3] +
                                  static_cast<size_t>(self) * kChanU4)
                               : nullptr);
  const int my_id = (WORLD_SIZE == 8) ? local : self;

  auto comb_mix = [](float4 a0, float4 a1, float4 a2, float4 a3, float k0,
                     float k1, float k2, float k3) -> float4 {
    return make_float4(
        fmaf(k3, a3.x, fmaf(k2, a2.x, fmaf(k1, a1.x, k0 * a0.x))),
        fmaf(k3, a3.y, fmaf(k2, a2.y, fmaf(k1, a1.y, k0 * a0.y))),
        fmaf(k3, a3.z, fmaf(k2, a2.z, fmaf(k1, a1.z, k0 * a0.z))),
        fmaf(k3, a3.w, fmaf(k2, a2.w, fmaf(k1, a1.w, k0 * a0.w))));
  };

  for (int32_t tok_base = 0; tok_base < num_tokens; tok_base += 16) {
    const int32_t tok = tok_base + m_loc;
    const bool tok_ok = (tok < num_tokens);
    const size_t loc =
        blk_off + static_cast<size_t>(tok) * (BlockOutFp32 ? 16u : 8u) + sub;

    uint4 own_v = make_uint4(0u, 0u, 0u, 0u);
    if (tok_ok && (BlockOutFp32 || sub < 8)) {
      const uint4* const in_u4 = reinterpret_cast<const uint4*>(prev_block_out);
      if constexpr (BlockOutFp32) {
        own_v = ll_ar_escape_u4<false>(
            in_u4[static_cast<int64_t>(tok) * H4 + idx4]);
      } else {
        own_v = ll_ar_escape_u4<true>(
            in_u4[static_cast<int64_t>(tok) * H_FP16_U4 + col_u4_fp16 + sub]);
      }
      if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
        if (!is_owner) {
          st_volatile_v4_u32(
              tbl->ll_ar_buf[parity][owner_rank] +
                  static_cast<size_t>(local) * kChanU4 + loc,
              own_v);
        }
      } else if constexpr (WORLD_SIZE == 8) {
        st_volatile_v4_u32(tbl->ll_ar_buf[parity][br] + 4u * kChanU4 + loc,
                           own_v);
      } else {
        st_volatile_v4_u32(tx1 + loc, own_v);
        if constexpr (WORLD_SIZE == 4) {
          st_volatile_v4_u32(tx2 + loc, own_v);
          st_volatile_v4_u32(tx3 + loc, own_v);
        }
      }
    }

    // Overlap hidden_inout_fp32 load + comb_mix behind Hop 1 NVLink RTT!
    float4* b0 = nullptr;
    float4 m0{}, m1{}, m2{}, m3{};
    if (tok_ok) {
      b0 = reinterpret_cast<float4*>(
          hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * H);
      const float4 r0 = b0[idx4];
      const float4 r1 = b0[H4 + idx4];
      const float4 r2 = b0[2 * H4 + idx4];
      const float4 r3 = b0[3 * H4 + idx4];
      const float* const cm = comb_fp32 + static_cast<int64_t>(tok) * 16;
      m0 = comb_mix(r0, r1, r2, r3, __ldg(cm + 0), __ldg(cm + 4),
                    __ldg(cm + 8), __ldg(cm + 12));
      m1 = comb_mix(r0, r1, r2, r3, __ldg(cm + 1), __ldg(cm + 5),
                    __ldg(cm + 9), __ldg(cm + 13));
      m2 = comb_mix(r0, r1, r2, r3, __ldg(cm + 2), __ldg(cm + 6),
                    __ldg(cm + 10), __ldg(cm + 14));
      m3 = comb_mix(r0, r1, r2, r3, __ldg(cm + 3), __ldg(cm + 7),
                    __ldg(cm + 11), __ldg(cm + 15));
    }

    if constexpr (WORLD_SIZE == 8) {
      if (tok_ok && (BlockOutFp32 || sub < 8)) {
        if constexpr (Owner3Hop) {
          if (is_owner) {
            own_v = v41_bridge8_owner_hop1_to_hop2<!BlockOutFp32>(
                tbl, mine, parity, local, br, p1, p2, p3, own_v, loc);
          }
        } else {
          const uint4 peer_br =
              ll_ar_poll_peer<!BlockOutFp32>(tbl, mine + 4u * kChanU4 + loc);
          st_volatile_v4_u32(mine + 4u * kChanU4 + loc, kEmpty);
          const uint4 pair_sum =
              (island == 0) ? ll_ar_sum2<!BlockOutFp32>(own_v, peer_br)
                            : ll_ar_sum2<!BlockOutFp32>(peer_br, own_v);
          own_v = ll_ar_escape_u4<!BlockOutFp32>(pair_sum);
          st_volatile_v4_u32(tx1 + loc, own_v);
          st_volatile_v4_u32(tx2 + loc, own_v);
          st_volatile_v4_u32(tx3 + loc, own_v);
        }
      }
    }

    float4 xv{};
    if constexpr (BlockOutFp32) {
      if (tok_ok) {
        uint4 sum_u4;
        if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
          sum_u4 = v41_bridge8_finish<false>(tbl, mine, parity, island, ib0, p1,
                                             p2, p3, is_owner, own_v, loc);
        } else if constexpr (WORLD_SIZE == 2) {
          const uint4 v0 =
              (self == 0) ? own_v : ll_ar_poll_peer<false>(tbl, mine + loc);
          const uint4 v1 =
              (self == 1) ? own_v
                          : ll_ar_poll_peer<false>(tbl, mine + kChanU4 + loc);
          sum_u4 = ll_ar_sum2<false>(v0, v1);
          st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                             kEmpty);
        } else {
          const uint4 v0 =
              (my_id == 0) ? own_v : ll_ar_poll_peer<false>(tbl, mine + loc);
          const uint4 v1 =
              (my_id == 1) ? own_v
                           : ll_ar_poll_peer<false>(tbl, mine + kChanU4 + loc);
          const uint4 v2 = (my_id == 2) ? own_v
                                        : ll_ar_poll_peer<false>(
                                              tbl, mine + 2u * kChanU4 + loc);
          const uint4 v3 = (my_id == 3) ? own_v
                                        : ll_ar_poll_peer<false>(
                                              tbl, mine + 3u * kChanU4 + loc);
          sum_u4 = ll_ar_sum4<false>(v0, v1, v2, v3);
          st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                             kEmpty);
          st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                             kEmpty);
          st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                             kEmpty);
        }
        xv = make_float4(__uint_as_float(sum_u4.x), __uint_as_float(sum_u4.y),
                         __uint_as_float(sum_u4.z), __uint_as_float(sum_u4.w));
      }
    } else {
      uint32_t sx0 = 0u, sx1 = 0u, sx2 = 0u, sx3 = 0u;
      if (tok_ok && sub < 8) {
        uint4 sum_u4;
        if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
          sum_u4 = v41_bridge8_finish<true>(tbl, mine, parity, island, ib0, p1,
                                            p2, p3, is_owner, own_v, loc);
        } else if constexpr (WORLD_SIZE == 2) {
          const uint4 v0 =
              (self == 0) ? own_v : ll_ar_poll_peer<true>(tbl, mine + loc);
          const uint4 v1 =
              (self == 1) ? own_v
                          : ll_ar_poll_peer<true>(tbl, mine + kChanU4 + loc);
          sum_u4 = ll_ar_sum2<true>(v0, v1);
          st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                             kEmpty);
        } else {
          const uint4 v0 =
              (my_id == 0) ? own_v : ll_ar_poll_peer<true>(tbl, mine + loc);
          const uint4 v1 =
              (my_id == 1) ? own_v
                           : ll_ar_poll_peer<true>(tbl, mine + kChanU4 + loc);
          const uint4 v2 = (my_id == 2) ? own_v
                                        : ll_ar_poll_peer<true>(
                                              tbl, mine + 2u * kChanU4 + loc);
          const uint4 v3 = (my_id == 3) ? own_v
                                        : ll_ar_poll_peer<true>(
                                              tbl, mine + 3u * kChanU4 + loc);
          sum_u4 = ll_ar_sum4<true>(v0, v1, v2, v3);
          st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                             kEmpty);
          st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                             kEmpty);
          st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                             kEmpty);
        }
        sx0 = sum_u4.x;
        sx1 = sum_u4.y;
        sx2 = sum_u4.z;
        sx3 = sum_u4.w;
      }
      const int src_l = (half_w << 4) | (sub >> 1);
      const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, sx0, src_l);
      const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, sx1, src_l);
      const uint32_t b0_u = __shfl_sync(0xFFFFFFFFu, sx2, src_l);
      const uint32_t b1_u = __shfl_sync(0xFFFFFFFFu, sx3, src_l);
      if (tok_ok) {
        const uint32_t h0 = (sub & 1) ? b0_u : a0;
        const uint32_t h1 = (sub & 1) ? b1_u : a1;
        const float2 xa = __half22float2(u32_to_half2(h0));
        const float2 xb = __half22float2(u32_to_half2(h1));
        xv = make_float4(xa.x, xa.y, xb.x, xb.y);
      }
    }

    if (tok_ok) {
      const float* const pv = post_fp32 + static_cast<int64_t>(tok) * 4;
      const float p0 = __ldg(pv + 0), p1_w = __ldg(pv + 1),
                  p2_w = __ldg(pv + 2), p3_w = __ldg(pv + 3);
      b0[idx4] = make_float4(fmaf(p0, xv.x, m0.x), fmaf(p0, xv.y, m0.y),
                             fmaf(p0, xv.z, m0.z), fmaf(p0, xv.w, m0.w));
      b0[H4 + idx4] =
          make_float4(fmaf(p1_w, xv.x, m1.x), fmaf(p1_w, xv.y, m1.y),
                      fmaf(p1_w, xv.z, m1.z), fmaf(p1_w, xv.w, m1.w));
      b0[2 * H4 + idx4] =
          make_float4(fmaf(p2_w, xv.x, m2.x), fmaf(p2_w, xv.y, m2.y),
                      fmaf(p2_w, xv.z, m2.z), fmaf(p2_w, xv.w, m2.w));
      b0[3 * H4 + idx4] =
          make_float4(fmaf(p3_w, xv.x, m3.x), fmaf(p3_w, xv.y, m3.y),
                      fmaf(p3_w, xv.z, m3.z), fmaf(p3_w, xv.w, m3.w));
    }
  }

  __syncthreads();
  if (tid == 0) {
    tbl->ll_ar_counter[h_split] = parity ^ 1u;
  }
}

template <int W>
inline void preload_v41_ll_ar_mhc_fused_world() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, false, 8, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, false, false, 8, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, true, 8, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, false, 8, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, false, false, 8, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, true, 8, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, false, 16, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, false, false, 16, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, true, 16, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, false, 24, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, false, false, 24, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, true, 24, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, false, 16, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, false, false, 16, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, true, 16, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, false, 24, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, false, false, 24, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<W, true, true, 24, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_expand_only_h5120_kernel<W, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_expand_only_h5120_kernel<W, false, false>);
  if constexpr (W == 8) {
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, false, 8, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, false, false, 8, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, true, 8, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, false, 8, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, false, false, 8, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, true, 8, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, false, 16, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, true, 16, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, false, 24, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, false, false, 24, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, true, 24, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, false, 16, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, true, 16, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, false, 24, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, false, false, 24, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_fused_h5120_kernel<8, true, true, 24, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_expand_only_h5120_kernel<8, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_expand_only_h5120_kernel<8, false, true>);
  }
}

inline void preload_v41_ll_ar_mhc_fused() {
  preload_v41_ll_ar_mhc_fused_world<2>();
  preload_v41_ll_ar_mhc_fused_world<4>();
  preload_v41_ll_ar_mhc_fused_world<8>();
}

// The SM count out of the per-device cache (`v41_device_caps_cached`); 0 for a device beyond
// its table or one that cannot be queried.
inline int v41_device_sm_count_cached(int dev_id) {
  V41DeviceCaps caps{};
  if (dev_id < 0 || dev_id >= kV41DeviceCapsSlots ||
      v41_device_caps_cached(dev_id, &caps) != ONECAT_OK) {
    return 0;
  }
  return caps.sm_count;
}

inline OnecatStatus launch_v41_ll_ar_mhc_expand_only(
    const onecat::comm::P2PDevTable* tbl, int self, int world_size,
    const OnecatHcTransitionDesc* desc, cudaStream_t cu_stream) {
  const bool fp32 = desc->prev_block_out_fp32;
  const bool use_3hop = (world_size == 8) && (desc->num_tokens >= 5);
  if (world_size == 8) {
    if (fp32) {
      if (use_3hop) {
        v41_ll_ar_mhc_expand_only_h5120_kernel<8, true, true>
            <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
               cu_stream>>>(tbl, self, desc->prev_block_out,
                            desc->hidden_inout_fp32, desc->prev_post_fp32,
                            desc->prev_comb_fp32, desc->num_tokens);
      } else {
        v41_ll_ar_mhc_expand_only_h5120_kernel<8, true, false>
            <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
               cu_stream>>>(tbl, self, desc->prev_block_out,
                            desc->hidden_inout_fp32, desc->prev_post_fp32,
                            desc->prev_comb_fp32, desc->num_tokens);
      }
    } else if (use_3hop) {
      v41_ll_ar_mhc_expand_only_h5120_kernel<8, false, true>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(tbl, self, desc->prev_block_out,
                          desc->hidden_inout_fp32, desc->prev_post_fp32,
                          desc->prev_comb_fp32, desc->num_tokens);
    } else {
      v41_ll_ar_mhc_expand_only_h5120_kernel<8, false, false>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(tbl, self, desc->prev_block_out,
                          desc->hidden_inout_fp32, desc->prev_post_fp32,
                          desc->prev_comb_fp32, desc->num_tokens);
    }
  } else if (world_size == 4) {
    if (fp32) {
      v41_ll_ar_mhc_expand_only_h5120_kernel<4, true, false>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(tbl, self, desc->prev_block_out,
                          desc->hidden_inout_fp32, desc->prev_post_fp32,
                          desc->prev_comb_fp32, desc->num_tokens);
    } else {
      v41_ll_ar_mhc_expand_only_h5120_kernel<4, false, false>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(tbl, self, desc->prev_block_out,
                          desc->hidden_inout_fp32, desc->prev_post_fp32,
                          desc->prev_comb_fp32, desc->num_tokens);
    }
  } else if (fp32) {
    v41_ll_ar_mhc_expand_only_h5120_kernel<2, true, false>
        <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
           cu_stream>>>(tbl, self, desc->prev_block_out,
                        desc->hidden_inout_fp32, desc->prev_post_fp32,
                        desc->prev_comb_fp32, desc->num_tokens);
  } else {
    v41_ll_ar_mhc_expand_only_h5120_kernel<2, false, false>
        <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
           cu_stream>>>(tbl, self, desc->prev_block_out,
                        desc->hidden_inout_fp32, desc->prev_post_fp32,
                        desc->prev_comb_fp32, desc->num_tokens);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_comm_ll_ar_mhc_transition_fp32(expand_only)");
}

template <bool FuseW2Sg4>
inline OnecatStatus launch_v41_ll_ar_mhc_fused(
    const onecat::comm::P2PDevTable* tbl, int self, int world_size,
    const OnecatHcTransitionDesc* desc, const float* prev_w2_sg4_fp32,
    const void* prev_shared_fp16, cudaStream_t cu_stream) {
  const bool final_only = (desc->next_fn_weight_fp16 == nullptr);
  const bool small_m = (desc->num_tokens <= 8);
  const bool big_m = (desc->num_tokens > 16);
  auto launch_cfg = [&]<int W, bool F32, int MaxM, bool Final, bool O3H>() {
    v41_ll_ar_mhc_fused_h5120_kernel<W, F32, FuseW2Sg4, MaxM, Final, O3H>
        <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
           cu_stream>>>(
            tbl, self, desc->prev_block_out, prev_w2_sg4_fp32,
            static_cast<const __half*>(prev_shared_fp16),
            desc->hidden_inout_fp32, desc->prev_post_fp32, desc->prev_comb_fp32,
            desc->collapse_pre_fp32,
            static_cast<const __half*>(desc->collapse_norm_w_fp16),
            static_cast<__half*>(desc->collapse_out_fp16),
            static_cast<const __half*>(desc->next_fn_weight_fp16),
            desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
            desc->out_post_fp32, desc->out_comb_fp32, desc->ws_mixes_fp32,
            desc->num_tokens, desc->norm_eps, desc->hc_eps,
            desc->sinkhorn_iters);
  };
  auto go_m = [&]<int W, bool F32, bool Final>() {
    if (small_m) {
      if constexpr (W == 8) {
        if (desc->num_tokens >= 5) {
          launch_cfg.template operator()<8, F32, 8, Final, true>();
          return;
        }
      }
      launch_cfg.template operator()<W, F32, 8, Final, false>();
    } else if (big_m) {
      if constexpr (W == 8) {
        launch_cfg.template operator()<8, F32, 24, Final, true>();
      } else {
        launch_cfg.template operator()<W, F32, 24, Final, false>();
      }
    } else {
      if constexpr (W == 8 && F32) {
        launch_cfg.template operator()<8, true, 16, Final, true>();
        return;
      }
      launch_cfg.template operator()<W, F32, 16, Final, false>();
    }
  };
  auto go = [&]<int W, bool F32>() {
    if (final_only) {
      go_m.template operator()<W, F32, true>();
    } else {
      go_m.template operator()<W, F32, false>();
    }
  };
  if constexpr (FuseW2Sg4) {
    if (world_size == 8) {
      go.template operator()<8, true>();
    } else if (world_size == 4) {
      go.template operator()<4, true>();
    } else {
      go.template operator()<2, true>();
    }
  } else {
    if (world_size == 8) {
      if (desc->prev_block_out_fp32) {
        go.template operator()<8, true>();
      } else {
        go.template operator()<8, false>();
      }
    } else if (world_size == 4) {
      if (desc->prev_block_out_fp32) {
        go.template operator()<4, true>();
      } else {
        go.template operator()<4, false>();
      }
    } else {
      if (desc->prev_block_out_fp32) {
        go.template operator()<2, true>();
      } else {
        go.template operator()<2, false>();
      }
    }
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(),
      FuseW2Sg4 ? "onecat_comm_ll_ar_mhc_w2_sg4_transition_fp32(fused)"
                : "onecat_comm_ll_ar_mhc_transition_fp32(fused)");
}

}  // namespace onecat::mla_detail

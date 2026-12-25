// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L1/L2 Reusable 2-Hop Dual-Island 8-GPU NVLink P2P-LL
// Helpers for TP8-Sharded Dense GEMMs & Router Top-K (SM70).
// SILICON HYGIENE: Zero lmem spill, zero escaping, 100% CUDA Graph safe.
#pragma once

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

struct ShLlPeers {
  uint4* buf_self;
  uint4* buf_br;
  uint4* buf_p0;
  uint4* buf_p1;
  uint4* buf_p2;
  uint32_t* seq_ptr;
  int32_t world_size;
  int32_t rank;
  int32_t loc;
  int32_t island;
  int32_t p0_slot;  // my inbox slot [0..2] on peer p0
  int32_t p1_slot;  // my inbox slot [0..2] on peer p1
  int32_t p2_slot;  // my inbox slot [0..2] on peer p2
  int32_t p0_loc;   // src_loc for my inbox slot 0
  int32_t p1_loc;   // src_loc for my inbox slot 1
  int32_t p2_loc;   // src_loc for my inbox slot 2
};

inline bool sh_ll_extract_peers(OnecatComm comm, ShLlPeers* out) {
  if (comm == nullptr || out == nullptr ||
      (comm->world_size != 4 && comm->world_size != 8) ||
      comm->p2p_group == nullptr) {
    return false;
  }
  const P2PGroup* grp = comm->p2p_group.get();
  const int32_t ws = comm->world_size;
  if (ws == 4) {
    if (!grp->all_p2p) return false;
  } else if (!(grp->all_p2p || grp->dual_island_p2p)) {
    return false;
  }
  const int32_t rk = comm->rank;
  if (rk < 0 || rk >= ws || grp->sh_ll_buf[rk] == nullptr ||
      grp->sh_ll_seq[rk] == nullptr) {
    return false;
  }
  const int32_t isl = rk & ~3;
  const int32_t loc = rk & 3;
  const int32_t pl0 = (loc == 0) ? 1 : 0;
  const int32_t pl1 = (loc <= 1) ? 2 : 1;
  const int32_t pl2 = (loc <= 2) ? 3 : 2;
  auto slot_on = [&](int32_t dst_loc) -> int32_t {
    return (loc < dst_loc) ? loc : (loc - 1);
  };
  out->buf_self = grp->sh_ll_buf[rk];
  out->buf_br = (ws == 8) ? grp->sh_ll_buf[rk ^ 4] : nullptr;
  out->buf_p0 = grp->sh_ll_buf[isl | pl0];
  out->buf_p1 = grp->sh_ll_buf[isl | pl1];
  out->buf_p2 = grp->sh_ll_buf[isl | pl2];
  out->seq_ptr = grp->sh_ll_seq[rk];
  out->world_size = ws;
  out->rank = rk;
  out->loc = loc;
  out->island = isl;
  out->p0_slot = slot_on(pl0);
  out->p1_slot = slot_on(pl1);
  out->p2_slot = slot_on(pl2);
  out->p0_loc = pl0;
  out->p1_loc = pl1;
  out->p2_loc = pl2;
  return true;
}

__device__ __forceinline__ uint32_t sh_ll_ld_vol_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void sh_ll_st_vol_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;"
               :
               : "l"(p), "r"(v)
               : "memory");
}

__device__ __forceinline__ void sh_ll_st_vol_u4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 sh_ll_ld_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint4 sh_ll_pack_u2(uint2 d, uint32_t tag) {
  return make_uint4(d.x, tag, d.y, tag);
}

__device__ __forceinline__ uint2 sh_ll_poll_u2(const uint4* ptr, uint32_t tag) {
  uint4 pv;
  const long long t0 = clock64();
  unsigned iter = 0u;
  do {
    pv = sh_ll_ld_vol_u4(ptr);
    if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
      __trap();
    }
  } while (pv.y != tag || pv.w != tag);
  return make_uint2(pv.x, pv.z);
}

// Performs 1-thread-per-uint2 2-hop dual-island AllGather of `n_u2` uint2s
// (8B each, `n_u2 <= 64`) inside a dedicated tile region of size `64 + 3*128 = 448`
// uint4s starting at `tile_off`, invoking `write_fn(src_rank, val_u2)` for all 8 ranks.
template <typename WriteFn>
__device__ __forceinline__ void sh_ll_ag8_u2_tile(
    const ShLlPeers& peers, size_t tile_off, int tid, int n_u2, uint2 own_u2,
    uint32_t tag, WriteFn write_fn) {
  if (tid >= n_u2) return;
  const int32_t br_rk = peers.rank ^ 4;
  const int32_t isl = peers.island;
  const int32_t opp_isl = isl ^ 4;

  // Store own slice locally & send Hop-1 bridge packet (`self -> self ^ 4`).
  write_fn(peers.rank, own_u2);
  const uint4 pkt_own = sh_ll_pack_u2(own_u2, tag);
  sh_ll_st_vol_u4(peers.buf_br + tile_off + tid, pkt_own);

  // Receive Hop-1 bridge slice (`self ^ 4 -> self`).
  const uint2 br_u2 = sh_ll_poll_u2(peers.buf_self + tile_off + tid, tag);
  write_fn(br_rk, br_u2);
  const uint4 pkt_br = sh_ll_pack_u2(br_u2, tag);

  // Hop-2: Push `(own, br)` pair to all 3 intra-island peers in disjoint slots.
  const size_t s0 = tile_off + 64u + static_cast<size_t>(peers.p0_slot) * 128u;
  const size_t s1 = tile_off + 64u + static_cast<size_t>(peers.p1_slot) * 128u;
  const size_t s2 = tile_off + 64u + static_cast<size_t>(peers.p2_slot) * 128u;
  sh_ll_st_vol_u4(peers.buf_p0 + s0 + tid, pkt_own);
  sh_ll_st_vol_u4(peers.buf_p0 + s0 + 64u + tid, pkt_br);
  sh_ll_st_vol_u4(peers.buf_p1 + s1 + tid, pkt_own);
  sh_ll_st_vol_u4(peers.buf_p1 + s1 + 64u + tid, pkt_br);
  sh_ll_st_vol_u4(peers.buf_p2 + s2 + tid, pkt_own);
  sh_ll_st_vol_u4(peers.buf_p2 + s2 + 64u + tid, pkt_br);

  // Receive all 3 intra-island peers' `(same_island, opp_island)` pairs.
  const uint4* const my_h2 = peers.buf_self + tile_off + 64u;
  write_fn(isl | peers.p0_loc, sh_ll_poll_u2(my_h2 + 0u * 128u + tid, tag));
  write_fn(opp_isl | peers.p0_loc,
           sh_ll_poll_u2(my_h2 + 0u * 128u + 64u + tid, tag));
  write_fn(isl | peers.p1_loc, sh_ll_poll_u2(my_h2 + 1u * 128u + tid, tag));
  write_fn(opp_isl | peers.p1_loc,
           sh_ll_poll_u2(my_h2 + 1u * 128u + 64u + tid, tag));
  write_fn(isl | peers.p2_loc, sh_ll_poll_u2(my_h2 + 2u * 128u + tid, tag));
  write_fn(opp_isl | peers.p2_loc,
           sh_ll_poll_u2(my_h2 + 2u * 128u + 64u + tid, tag));
}

// Performs 1-thread-per-uint2 1-hop full-mesh 4-GPU AllGather of `n_u2` uint2s
// (8B each, `n_u2 <= MAX_U2`) inside a dedicated tile region of size
// `3 * MAX_U2` uint4s starting at `tile_off`, invoking `write_fn(src_rank, val_u2)`
// for all 4 ranks (zero bridge hop, ~3 us NVLink latency!).
template <size_t MAX_U2, typename WriteFn>
__device__ __forceinline__ void sh_ll_ag4_u2_tile(
    const ShLlPeers& peers, size_t tile_off, int tid, int n_u2, uint2 own_u2,
    uint32_t tag, WriteFn write_fn) {
  if (tid >= n_u2) return;
  write_fn(peers.rank, own_u2);
  const uint4 pkt = sh_ll_pack_u2(own_u2, tag);
  const size_t s0 = tile_off + static_cast<size_t>(peers.p0_slot) * MAX_U2;
  const size_t s1 = tile_off + static_cast<size_t>(peers.p1_slot) * MAX_U2;
  const size_t s2 = tile_off + static_cast<size_t>(peers.p2_slot) * MAX_U2;
  sh_ll_st_vol_u4(peers.buf_p0 + s0 + tid, pkt);
  sh_ll_st_vol_u4(peers.buf_p1 + s1 + tid, pkt);
  sh_ll_st_vol_u4(peers.buf_p2 + s2 + tid, pkt);

  const uint4* const my_in = peers.buf_self + tile_off;
  write_fn(peers.p0_loc, sh_ll_poll_u2(my_in + 0u * MAX_U2 + tid, tag));
  write_fn(peers.p1_loc, sh_ll_poll_u2(my_in + 1u * MAX_U2 + tid, tag));
  write_fn(peers.p2_loc, sh_ll_poll_u2(my_in + 2u * MAX_U2 + tid, tag));
}

}  // namespace onecat::comm

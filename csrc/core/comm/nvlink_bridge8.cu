// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L1 Dual-Island 8-GPU NVLink Bridge Collectives (SM70).
//
// Topology: two 4-GPU full-mesh NVLink islands {0..3} and {4..7} connected by
// 4 direct cross-island NVLink bridges (0<->4, 1<->5, 2<->6, 3<->7). Zero SYS
// (PCIe/UPI) peer accesses; zero local-memory spill (lmem == 0B); <= 64 regs;
// 100% CUDA Graph safe.
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

// ---- Kernel 1: Dual-Island 8-GPU Zero-Barrier LL AllReduce (<= 1,920 KiB) ----
// Fixed 80-CTA x 256-thread grid sharing `ll_ar_buf[2][8]` (6 channels/rank)
// and `ll_ar_counter[80]` with fused `onecat_comm_ll_ar_mhc_transition_fp32`.
// Channel layout per rank per parity:
//   [0..3] : Phase-1 intra-island inbox indexed by src_local = src & 3
//   [4]    : Phase-2 cross-island bridge inbox written by `self ^ 4`
//   [5]    : Phase-3 intra-island broadcast inbox written by CTA owner_rank
template <bool HALF>
__global__ __launch_bounds__(kLlArThreads, 2) void p2p_bridge8_ll_allreduce_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self) {
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + blockIdx.x) & 1u;
  const int first = static_cast<int>(blockIdx.x) * kLlArThreads +
                    static_cast<int>(threadIdx.x);
  constexpr int stride = kLlArBlocks * kLlArThreads;
  const size_t blk_off = static_cast<size_t>(blockIdx.x) * kLlArBlockStrideU4;

  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int br = self ^ 4;
  const int p1 = (local + 1) & 3;
  const int p2 = (local + 2) & 3;
  const int p3 = (local + 3) & 3;
  const int owner_local = bridge8_owner_local(static_cast<int>(blockIdx.x));
  const int owner_rank = ib0 | owner_local;
  const bool is_owner = (local == owner_local);

  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  auto step_packet = [&](uint4 own_v, size_t loc) -> uint4 {
    if (!is_owner) {
      uint4* const tx_owner = tbl->ll_ar_buf[parity][owner_rank] +
                              static_cast<size_t>(local) * kChanU4;
      st_volatile_v4_u32(tx_owner + loc, own_v);
      const uint4 res = ll_ar_poll_peer<HALF>(tbl, mine + 5u * kChanU4 + loc);
      st_volatile_v4_u32(mine + 5u * kChanU4 + loc, kEmpty);
      return res;
    }
    const uint4 r0 =
        (local == 0) ? own_v : ll_ar_poll_peer<HALF>(tbl, mine + loc);
    const uint4 r1 =
        (local == 1) ? own_v : ll_ar_poll_peer<HALF>(tbl, mine + kChanU4 + loc);
    const uint4 r2 =
        (local == 2) ? own_v
                     : ll_ar_poll_peer<HALF>(tbl, mine + 2u * kChanU4 + loc);
    const uint4 r3 =
        (local == 3) ? own_v
                     : ll_ar_poll_peer<HALF>(tbl, mine + 3u * kChanU4 + loc);
    st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
    st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc, kEmpty);
    st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc, kEmpty);

    const uint4 is_esc = ll_ar_escape_u4<HALF>(ll_ar_sum4<HALF>(r0, r1, r2, r3));
    st_volatile_v4_u32(tbl->ll_ar_buf[parity][br] + 4u * kChanU4 + loc, is_esc);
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
  };

  if (static_cast<int>(blockIdx.x) * kLlArThreads >= npack) {
    if (threadIdx.x == 0) {
      const size_t s_off = blk_off + kLlArSentinelSlot;
      (void)step_packet(make_uint4(0u, 0u, 0u, 0u), s_off);
    }
  } else {
    size_t loc = blk_off + static_cast<size_t>(threadIdx.x);
    for (int p = first; p < npack; p += stride, loc += kLlArThreads) {
      const uint4 own_v = ll_ar_escape_u4<HALF>(in_v[p]);
      out_v[p] = step_packet(own_v, loc);
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    tbl->ll_ar_counter[blockIdx.x] = parity ^ 1u;
  }
}

// ---- Kernel 1b: Dual-Island 8-GPU 2-Hop Symmetric LL AllReduce (<= 256 KiB) ----
// Cuts latency-bound decode/verify AllReduce from 3 hops (owner bottleneck) to
// 2 symmetric hops across all 8 GPUs:
//   Hop 1: Bridge pair exchange `self <-> self ^ 4` on channel [4]
//   Hop 2: 4-GPU intra-island full-mesh exchange on channels [0..3]
// Bit-identical across all 8 GPUs: ((r0+r4)+(r1+r5))+((r2+r6)+(r3+r7)).
template <bool HALF>
__global__ __launch_bounds__(kLlArThreads, 2) void p2p_bridge8_ll_allreduce_2hop_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self) {
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + blockIdx.x) & 1u;
  const int first = static_cast<int>(blockIdx.x) * kLlArThreads +
                    static_cast<int>(threadIdx.x);
  constexpr int stride = kLlArBlocks * kLlArThreads;
  const size_t blk_off = static_cast<size_t>(blockIdx.x) * kLlArBlockStrideU4;

  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int br = self ^ 4;
  const int p1 = (local + 1) & 3;
  const int p2 = (local + 2) & 3;
  const int p3 = (local + 3) & 3;

  uint4* const mine = tbl->ll_ar_buf[parity][self];
  uint4* const tx_br = tbl->ll_ar_buf[parity][br] + 4u * kChanU4;
  uint4* const tx1 =
      tbl->ll_ar_buf[parity][ib0 | p1] + static_cast<size_t>(local) * kChanU4;
  uint4* const tx2 =
      tbl->ll_ar_buf[parity][ib0 | p2] + static_cast<size_t>(local) * kChanU4;
  uint4* const tx3 =
      tbl->ll_ar_buf[parity][ib0 | p3] + static_cast<size_t>(local) * kChanU4;
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  auto step_packet = [&](uint4 own_v, size_t loc) -> uint4 {
    st_volatile_v4_u32(tx_br + loc, own_v);
    const uint4 peer_br = ll_ar_poll_peer<HALF>(tbl, mine + 4u * kChanU4 + loc);
    st_volatile_v4_u32(mine + 4u * kChanU4 + loc, kEmpty);
    const uint4 pair_sum = (island == 0) ? ll_ar_sum2<HALF>(own_v, peer_br)
                                         : ll_ar_sum2<HALF>(peer_br, own_v);
    const uint4 pair_esc = ll_ar_escape_u4<HALF>(pair_sum);

    st_volatile_v4_u32(tx1 + loc, pair_esc);
    st_volatile_v4_u32(tx2 + loc, pair_esc);
    st_volatile_v4_u32(tx3 + loc, pair_esc);

    const uint4 r0 =
        (local == 0) ? pair_esc : ll_ar_poll_peer<HALF>(tbl, mine + loc);
    const uint4 r1 = (local == 1)
                         ? pair_esc
                         : ll_ar_poll_peer<HALF>(tbl, mine + kChanU4 + loc);
    const uint4 r2 =
        (local == 2) ? pair_esc
                     : ll_ar_poll_peer<HALF>(tbl, mine + 2u * kChanU4 + loc);
    const uint4 r3 =
        (local == 3) ? pair_esc
                     : ll_ar_poll_peer<HALF>(tbl, mine + 3u * kChanU4 + loc);
    st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
    st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc, kEmpty);
    st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc, kEmpty);
    return ll_ar_sum4<HALF>(r0, r1, r2, r3);
  };

  if (static_cast<int>(blockIdx.x) * kLlArThreads >= npack) {
    if (threadIdx.x == 0) {
      const size_t s_off = blk_off + kLlArSentinelSlot;
      (void)step_packet(make_uint4(0u, 0u, 0u, 0u), s_off);
    }
  } else {
    size_t loc = blk_off + static_cast<size_t>(threadIdx.x);
    for (int p = first; p < npack; p += stride, loc += kLlArThreads) {
      const uint4 own_v = ll_ar_escape_u4<HALF>(in_v[p]);
      out_v[p] = step_packet(own_v, loc);
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    tbl->ll_ar_counter[blockIdx.x] = parity ^ 1u;
  }
}

// ---- Kernel 2: Dual-Island 8-GPU Multi-Chunk RS + Bridge + AG AllReduce ----
// Uses `slot = cur_gen & 1u` and advances `cur_gen` by +1 per chunk, matching
// all other stage_in/stage_out collectives. Intra-island peer slots (same
// island) and bridge slot (`self ^ 4`) are disjoint in both `ready_flags[slot]`
// and `gather_flags[slot]`.
template <bool HALF>
__global__ __launch_bounds__(256, 2) void p2p_bridge8_rs_ag_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t count, int self) {
  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int br = self ^ 4;
  const int p1_loc = (local + 1) & 3;
  const int p2_loc = (local + 2) & 3;
  const int p3_loc = (local + 3) & 3;
  const int ip1 = ib0 | p1_loc;
  const int ip2 = ib0 | p2_loc;
  const int ip3 = ib0 | p3_loc;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  // Partition each 16 MiB stage_out slot into 5 disjoint 3 MiB regions:
  //   region 0: bridge exchange inbox (written by `br`)
  //   regions 1..4: intra-island AG inbox (written by local 0..3)
  constexpr size_t kSliceMaxBytes = 3u * 1024u * 1024u;
  constexpr size_t kSliceMaxVec = kSliceMaxBytes >> 4;
  constexpr size_t kElemsPerVec = HALF ? 8u : 4u;
  constexpr size_t kChunkMaxVec = 4u * kSliceMaxVec;  // 12 MiB per chunk
  constexpr size_t kChunkMaxElems = kChunkMaxVec * kElemsPerVec;

  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;

  for (size_t offset = 0; offset < count; offset += kChunkMaxElems, ++cur_gen) {
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk = (count - offset < kChunkMaxElems) ? (count - offset)
                                                           : kChunkMaxElems;
    const size_t elem_bytes = HALF ? sizeof(__half) : sizeof(float);
    const size_t vec_count = chunk / kElemsPerVec;
    const size_t tail_base = vec_count * kElemsPerVec;
    const uint4* src_v =
        reinterpret_cast<const uint4*>(send_buf + offset * elem_bytes);
    uint4* dst_v = reinterpret_cast<uint4*>(recv_buf + offset * elem_bytes);

    // Phase 1: Intra-island 4-GPU RS push into peers' stage_in[slot].
    const uint32_t vc = static_cast<uint32_t>(vec_count);
    const uint32_t my_sb = (vc * static_cast<uint32_t>(local)) >> 2;
    const uint32_t my_se = (vc * static_cast<uint32_t>(local + 1)) >> 2;
    const uint32_t my_len = my_se - my_sb;
    const size_t self_off = static_cast<size_t>(local) * kSliceMaxVec;
    const uint32_t sb1 = (vc * static_cast<uint32_t>(p1_loc)) >> 2;
    const uint32_t se1 = (vc * static_cast<uint32_t>(p1_loc + 1)) >> 2;
    const uint32_t sb2 = (vc * static_cast<uint32_t>(p2_loc)) >> 2;
    const uint32_t se2 = (vc * static_cast<uint32_t>(p2_loc + 1)) >> 2;
    const uint32_t sb3 = (vc * static_cast<uint32_t>(p3_loc)) >> 2;
    const uint32_t se3 = (vc * static_cast<uint32_t>(p3_loc + 1)) >> 2;
    uint4* b1 = reinterpret_cast<uint4*>(tbl->stage_in[slot][ip1]) + self_off;
    uint4* b2 = reinterpret_cast<uint4*>(tbl->stage_in[slot][ip2]) + self_off;
    uint4* b3 = reinterpret_cast<uint4*>(tbl->stage_in[slot][ip3]) + self_off;
    const uint32_t lmin = vc >> 2;
    uint32_t last = static_cast<uint32_t>(tid);
    for (; last < lmin; last += static_cast<uint32_t>(stride)) {
      st_cg_v4_u32(b1 + last, src_v[sb1 + last]);
      st_cg_v4_u32(b2 + last, src_v[sb2 + last]);
      st_cg_v4_u32(b3 + last, src_v[sb3 + last]);
    }
    // A slice's odd last vector belongs to the block that sums it on the peer: a
    // block waits for the same block of its peers only.
    if (last == lmin) {
      if (se1 - sb1 > lmin) st_cg_v4_u32(b1 + lmin, src_v[sb1 + lmin]);
      if (se2 - sb2 > lmin) st_cg_v4_u32(b2 + lmin, src_v[sb2 + lmin]);
      if (se3 - sb3 > lmin) st_cg_v4_u32(b3 + lmin, src_v[sb3 + lmin]);
    }
    if (blockIdx.x == 0 && tail_base < chunk) {
      const size_t tlen = chunk - tail_base;
      const uint8_t* tail_src = send_buf + (offset + tail_base) * elem_bytes;
      uint8_t* owner_tail = static_cast<uint8_t*>(tbl->stage_in[slot][ib0]) +
                            (kStageSlotBytes - 256u) +
                            static_cast<size_t>(local) * 64u;
      for (size_t k = threadIdx.x; k < tlen * elem_bytes; k += blockDim.x) {
        owner_tail[k] = tail_src[k];
      }
    }

    p2p_island4_barrier(tbl, tbl->ready_flags[slot], self, cur_gen);

    // Phase 2: Local 4-rank reduce -> push across bridge into br's stage_out[slot][0].
    const uint4* my_in = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
    uint4* br_box = reinterpret_cast<uint4*>(tbl->stage_out[slot][br]);
    uint4* self_save = reinterpret_cast<uint4*>(tbl->stage_out[slot][self]) +
                       static_cast<size_t>(1 + local) * kSliceMaxVec;
    for (uint32_t k = static_cast<uint32_t>(tid); k < my_len;
         k += static_cast<uint32_t>(stride)) {
      const uint4 v0 =
          (local == 0) ? src_v[my_sb + k] : ld_global_cv_v4_u32(my_in + k);
      const uint4 v1 = (local == 1)
                           ? src_v[my_sb + k]
                           : ld_global_cv_v4_u32(my_in + kSliceMaxVec + k);
      const uint4 v2 = (local == 2)
                           ? src_v[my_sb + k]
                           : ld_global_cv_v4_u32(my_in + 2u * kSliceMaxVec + k);
      const uint4 v3 = (local == 3)
                           ? src_v[my_sb + k]
                           : ld_global_cv_v4_u32(my_in + 3u * kSliceMaxVec + k);
      const uint4 is_v = ll_ar_sum4<HALF>(v0, v1, v2, v3);
      self_save[k] = is_v;
      st_cg_v4_u32(br_box + k, is_v);
    }
    if (local == 0 && blockIdx.x == 0 && tail_base < chunk) {
      const size_t tlen = chunk - tail_base;
      const uint8_t* tail_base_ptr =
          static_cast<const uint8_t*>(tbl->stage_in[slot][self]) +
          (kStageSlotBytes - 256u);
      uint8_t* br_tail = static_cast<uint8_t*>(tbl->stage_out[slot][br]) +
                         (kStageSlotBytes - 256u);
      uint8_t* self_tail = static_cast<uint8_t*>(tbl->stage_out[slot][self]) +
                           (kStageSlotBytes - 192u);
      for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < 4; ++r) {
          const uint8_t* rp = tail_base_ptr + static_cast<size_t>(r) * 64u;
          if constexpr (HALF) {
            acc += __half2float(u16_to_half(
                ld_global_cv_u16(reinterpret_cast<const uint16_t*>(rp) + k)));
          } else {
            acc += __uint_as_float(
                ld_global_cv_u32(reinterpret_cast<const uint32_t*>(rp) + k));
          }
        }
        if constexpr (HALF) {
          const __half h = __float2half_rn(acc);
          reinterpret_cast<__half*>(self_tail)[k] = h;
          reinterpret_cast<__half*>(br_tail)[k] = h;
        } else {
          reinterpret_cast<float*>(self_tail)[k] = acc;
          reinterpret_cast<float*>(br_tail)[k] = acc;
        }
      }
    }

    // Disjoint index (`br = self ^ 4`) inside `ready_flags[slot]`.
    p2p_bridge_pair_barrier(tbl, tbl->ready_flags[slot], self, cur_gen);

    // Phase 3: Canonical is0 + is1 sum -> write own dst_v & push to 3 intra-island peers.
    const uint4* my_br_box =
        reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
    const size_t ag_off = static_cast<size_t>(1 + local) * kSliceMaxVec;
    uint4* o1 = reinterpret_cast<uint4*>(tbl->stage_out[slot][ip1]) + ag_off;
    uint4* o2 = reinterpret_cast<uint4*>(tbl->stage_out[slot][ip2]) + ag_off;
    uint4* o3 = reinterpret_cast<uint4*>(tbl->stage_out[slot][ip3]) + ag_off;
    for (uint32_t k = static_cast<uint32_t>(tid); k < my_len;
         k += static_cast<uint32_t>(stride)) {
      const uint4 own_is = self_save[k];
      const uint4 peer_is = ld_global_cv_v4_u32(my_br_box + k);
      const uint4 final_v = (island == 0) ? ll_ar_sum2<HALF>(own_is, peer_is)
                                          : ll_ar_sum2<HALF>(peer_is, own_is);
      dst_v[my_sb + k] = final_v;
      st_cg_v4_u32(o1 + k, final_v);
      st_cg_v4_u32(o2 + k, final_v);
      st_cg_v4_u32(o3 + k, final_v);
    }
    if (local == 0 && blockIdx.x == 0 && tail_base < chunk) {
      const size_t tlen = chunk - tail_base;
      const uint8_t* my_bt =
          static_cast<const uint8_t*>(tbl->stage_out[slot][self]) +
          (kStageSlotBytes - 256u);
      const uint8_t* my_st =
          static_cast<const uint8_t*>(tbl->stage_out[slot][self]) +
          (kStageSlotBytes - 192u);
      uint8_t* dst_t = recv_buf + (offset + tail_base) * elem_bytes;
      for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
        if constexpr (HALF) {
          const float a =
              __half2float(reinterpret_cast<const __half*>(my_st)[k]);
          const float b = __half2float(u16_to_half(
              ld_global_cv_u16(reinterpret_cast<const uint16_t*>(my_bt) + k)));
          const __half res = __float2half_rn((island == 0) ? (a + b) : (b + a));
          reinterpret_cast<__half*>(dst_t)[k] = res;
          for (int p = 1; p < 4; ++p) {
            uint8_t* pt = static_cast<uint8_t*>(tbl->stage_out[slot][ib0 | p]) +
                          (kStageSlotBytes - 128u);
            reinterpret_cast<__half*>(pt)[k] = res;
          }
        } else {
          const float a = reinterpret_cast<const float*>(my_st)[k];
          const float b = __uint_as_float(
              ld_global_cv_u32(reinterpret_cast<const uint32_t*>(my_bt) + k));
          const float res = (island == 0) ? (a + b) : (b + a);
          reinterpret_cast<float*>(dst_t)[k] = res;
          for (int p = 1; p < 4; ++p) {
            uint8_t* pt = static_cast<uint8_t*>(tbl->stage_out[slot][ib0 | p]) +
                          (kStageSlotBytes - 128u);
            reinterpret_cast<float*>(pt)[k] = res;
          }
        }
      }
    }

    p2p_island4_barrier(tbl, tbl->gather_flags[slot], self, cur_gen);

    // Phase 4: Local gather of the other 3 slices from own stage_out[slot].
    const uint4* r1 = my_br_box + static_cast<size_t>(1 + p1_loc) * kSliceMaxVec;
    const uint4* r2 = my_br_box + static_cast<size_t>(1 + p2_loc) * kSliceMaxVec;
    const uint4* r3 = my_br_box + static_cast<size_t>(1 + p3_loc) * kSliceMaxVec;
    for (uint32_t k = static_cast<uint32_t>(tid); k < lmin;
         k += static_cast<uint32_t>(stride)) {
      dst_v[sb1 + k] = ld_global_cv_v4_u32(r1 + k);
      dst_v[sb2 + k] = ld_global_cv_v4_u32(r2 + k);
      dst_v[sb3 + k] = ld_global_cv_v4_u32(r3 + k);
    }
    if (last == lmin) {
      if (se1 - sb1 > lmin) dst_v[sb1 + lmin] = ld_global_cv_v4_u32(r1 + lmin);
      if (se2 - sb2 > lmin) dst_v[sb2 + lmin] = ld_global_cv_v4_u32(r2 + lmin);
      if (se3 - sb3 > lmin) dst_v[sb3 + lmin] = ld_global_cv_v4_u32(r3 + lmin);
    }
    if (local != 0 && blockIdx.x == 0 && tail_base < chunk) {
      const size_t tlen = chunk - tail_base;
      const uint8_t* src_t =
          static_cast<const uint8_t*>(tbl->stage_out[slot][self]) +
          (kStageSlotBytes - 128u);
      uint8_t* dst_t = recv_buf + (offset + tail_base) * elem_bytes;
      for (size_t k = threadIdx.x; k < tlen * elem_bytes; k += blockDim.x) {
        dst_t[k] = ld_global_cv_u8(src_t + k);
      }
    }
    // Bridge-pair ack ensures neither island can overtake slot reuse on next chunk/call.
    p2p_bridge_pair_barrier(tbl, tbl->gather_flags[slot], self, cur_gen);
  }
  p2p_commit_generation(tbl, cur_gen - 1u);
}

// ---- Kernel 3: Dual-Island 8-GPU 2-Hop NVLink Broadcast ----
// Hop 1: `root` pushes to its 3 intra-island peers AND `root ^ 4` concurrently.
// Hop 2: `root ^ 4` forwards to its 3 intra-island peers while root's island
//        already copies locally into `buf`.
__global__ __launch_bounds__(256, 4) void p2p_bridge8_broadcast_kernel(
    const P2PDevTable* __restrict__ tbl, uint8_t* __restrict__ buf,
    size_t nbytes, int self, int root_rank) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int root_island = root_rank >> 2;
  const int bridge_root = root_rank ^ 4;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint32_t fbase =
      static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(kMaxP2PRanks);

  for (size_t off = 0; off < nbytes; off += kStageSlotBytes, ++cur_gen) {
    const size_t chunk = (nbytes - off > kStageSlotBytes) ? kStageSlotBytes
                                                          : (nbytes - off);
    const size_t n16 = chunk >> 4;
    const uint32_t slot = cur_gen & 1u;

    if (island == root_island) {
      if (self == root_rank) {
        const uint4* src_v = reinterpret_cast<const uint4*>(buf + off);
        uint4* d_br = reinterpret_cast<uint4*>(tbl->stage_in[slot][bridge_root]);
        uint4* d1 =
            reinterpret_cast<uint4*>(tbl->stage_in[slot][ib0 | ((local + 1) & 3)]);
        uint4* d2 =
            reinterpret_cast<uint4*>(tbl->stage_in[slot][ib0 | ((local + 2) & 3)]);
        uint4* d3 =
            reinterpret_cast<uint4*>(tbl->stage_in[slot][ib0 | ((local + 3) & 3)]);
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v = src_v[i];
          st_cg_v4_u32(d_br + i, v);
          st_cg_v4_u32(d1 + i, v);
          st_cg_v4_u32(d2 + i, v);
          st_cg_v4_u32(d3 + i, v);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          st_release_sys_u32(
              &tbl->ready_flags[slot][bridge_root][fbase + static_cast<uint32_t>(self)],
              cur_gen);
        }
      }
      p2p_island4_barrier(tbl, tbl->ready_flags[slot], self, cur_gen);
      if (self != root_rank) {
        const uint4* my_box =
            reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        uint4* dst_v = reinterpret_cast<uint4*>(buf + off);
        for (size_t i = tid; i < n16; i += stride) {
          dst_v[i] = ld_global_cv_v4_u32(my_box + i);
        }
      }
      if (self == root_rank) {
        __syncthreads();
        if (threadIdx.x == 0) {
          const uint32_t* ack =
              &tbl->gather_flags[slot][self][fbase + static_cast<uint32_t>(bridge_root)];
          for (uint32_t misses = 0u;
               static_cast<int32_t>(ld_acquire_sys_u32(ack) - cur_gen) < 0;) {
            spin_miss(tbl, misses);
          }
        }
        __syncthreads();
      }
    } else {
      if (self == bridge_root) {
        if (threadIdx.x == 0) {
          const uint32_t* my_flag =
              &tbl->ready_flags[slot][self][fbase + static_cast<uint32_t>(root_rank)];
          for (uint32_t misses = 0u;
               static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - cur_gen) <
               0;) {
            spin_miss(tbl, misses);
          }
        }
        __syncthreads();
        const uint4* my_box =
            reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        uint4* dst_v = reinterpret_cast<uint4*>(buf + off);
        uint4* d1 =
            reinterpret_cast<uint4*>(tbl->stage_in[slot][ib0 | ((local + 1) & 3)]);
        uint4* d2 =
            reinterpret_cast<uint4*>(tbl->stage_in[slot][ib0 | ((local + 2) & 3)]);
        uint4* d3 =
            reinterpret_cast<uint4*>(tbl->stage_in[slot][ib0 | ((local + 3) & 3)]);
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v = ld_global_cv_v4_u32(my_box + i);
          dst_v[i] = v;
          st_cg_v4_u32(d1 + i, v);
          st_cg_v4_u32(d2 + i, v);
          st_cg_v4_u32(d3 + i, v);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          st_release_sys_u32(
              &tbl->gather_flags[slot][root_rank][fbase + static_cast<uint32_t>(self)],
              cur_gen);
        }
      }
      p2p_island4_barrier(tbl, tbl->ready_flags[slot], self, cur_gen);
      if (self != bridge_root) {
        const uint4* my_box =
            reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        uint4* dst_v = reinterpret_cast<uint4*>(buf + off);
        for (size_t i = tid; i < n16; i += stride) {
          dst_v[i] = ld_global_cv_v4_u32(my_box + i);
        }
      }
    }
  }
  p2p_commit_generation(tbl, cur_gen - 1u);
}

// ---- Kernel 4: Dual-Island 8-GPU 2-Hop NVLink AllGather ----
// Hop 1: Each rank pushes its slice concurrently to its 3 intra-island peers
//        (`stage_in[slot]`) AND across its bridge `br` (`stage_out[slot]` slot 0).
// Hop 2: Each rank gathers its island's 3 slices, copies `br`'s slice, and
//        pushes `br`'s slice to its 3 intra-island peers (`stage_out[slot]` slots 1..4).
__global__ __launch_bounds__(256, 2) void p2p_bridge8_allgather_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t slice_bytes, int self) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int br = self ^ 4;
  const int rem_ib0 = (island ^ 1) << 2;
  const int p1_loc = (local + 1) & 3;
  const int p2_loc = (local + 2) & 3;
  const int p3_loc = (local + 3) & 3;
  const int ip1 = ib0 | p1_loc;
  const int ip2 = ib0 | p2_loc;
  const int ip3 = ib0 | p3_loc;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  constexpr size_t kChunkMaxBytes = 3u * 1024u * 1024u;  // 5 x 3 MiB = 15 MiB <= 16 MiB
  constexpr size_t kChunkMaxVec = kChunkMaxBytes >> 4;

  for (size_t off = 0; off < slice_bytes; off += kChunkMaxBytes, ++cur_gen) {
    const size_t chunk = (slice_bytes - off > kChunkMaxBytes) ? kChunkMaxBytes
                                                              : (slice_bytes - off);
    const uint32_t slot = cur_gen & 1u;
    const size_t n16 = chunk >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf + off);
    uint4* self_dst = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(self) * slice_bytes + off);
    const size_t loc_off = static_cast<size_t>(local) * kChunkMaxVec;
    uint4* in1 = reinterpret_cast<uint4*>(tbl->stage_in[slot][ip1]) + loc_off;
    uint4* in2 = reinterpret_cast<uint4*>(tbl->stage_in[slot][ip2]) + loc_off;
    uint4* in3 = reinterpret_cast<uint4*>(tbl->stage_in[slot][ip3]) + loc_off;
    uint4* br_out = reinterpret_cast<uint4*>(tbl->stage_out[slot][br]);
    for (size_t i = tid; i < n16; i += stride) {
      const uint4 v = src_v[i];
      if (self_dst != src_v) self_dst[i] = v;
      st_cg_v4_u32(in1 + i, v);
      st_cg_v4_u32(in2 + i, v);
      st_cg_v4_u32(in3 + i, v);
      st_cg_v4_u32(br_out + i, v);
    }

    // Intra-island & bridge slots are disjoint inside `ready_flags[slot]`.
    p2p_island4_barrier(tbl, tbl->ready_flags[slot], self, cur_gen);
    p2p_bridge_pair_barrier(tbl, tbl->ready_flags[slot], self, cur_gen);

    const uint4* my_in = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
    const uint4* my_out = reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
    uint4* d_ip1 = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(ip1) * slice_bytes + off);
    uint4* d_ip2 = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(ip2) * slice_bytes + off);
    uint4* d_ip3 = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(ip3) * slice_bytes + off);
    uint4* d_br = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(br) * slice_bytes + off);
    const size_t fwd_off = static_cast<size_t>(1 + local) * kChunkMaxVec;
    uint4* f1 = reinterpret_cast<uint4*>(tbl->stage_out[slot][ip1]) + fwd_off;
    uint4* f2 = reinterpret_cast<uint4*>(tbl->stage_out[slot][ip2]) + fwd_off;
    uint4* f3 = reinterpret_cast<uint4*>(tbl->stage_out[slot][ip3]) + fwd_off;
    for (size_t i = tid; i < n16; i += stride) {
      d_ip1[i] =
          ld_global_cv_v4_u32(my_in + static_cast<size_t>(p1_loc) * kChunkMaxVec + i);
      d_ip2[i] =
          ld_global_cv_v4_u32(my_in + static_cast<size_t>(p2_loc) * kChunkMaxVec + i);
      d_ip3[i] =
          ld_global_cv_v4_u32(my_in + static_cast<size_t>(p3_loc) * kChunkMaxVec + i);
      const uint4 bv = ld_global_cv_v4_u32(my_out + i);
      d_br[i] = bv;
      st_cg_v4_u32(f1 + i, bv);
      st_cg_v4_u32(f2 + i, bv);
      st_cg_v4_u32(f3 + i, bv);
    }

    p2p_island4_barrier(tbl, tbl->gather_flags[slot], self, cur_gen);

    uint4* d_r1 = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(rem_ib0 | p1_loc) * slice_bytes + off);
    uint4* d_r2 = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(rem_ib0 | p2_loc) * slice_bytes + off);
    uint4* d_r3 = reinterpret_cast<uint4*>(
        recv_buf + static_cast<size_t>(rem_ib0 | p3_loc) * slice_bytes + off);
    const uint4* rf1 = my_out + static_cast<size_t>(1 + p1_loc) * kChunkMaxVec;
    const uint4* rf2 = my_out + static_cast<size_t>(1 + p2_loc) * kChunkMaxVec;
    const uint4* rf3 = my_out + static_cast<size_t>(1 + p3_loc) * kChunkMaxVec;
    for (size_t i = tid; i < n16; i += stride) {
      d_r1[i] = ld_global_cv_v4_u32(rf1 + i);
      d_r2[i] = ld_global_cv_v4_u32(rf2 + i);
      d_r3[i] = ld_global_cv_v4_u32(rf3 + i);
    }
    p2p_bridge_pair_barrier(tbl, tbl->gather_flags[slot], self, cur_gen);
  }
  p2p_commit_generation(tbl, cur_gen - 1u);
}

// ---- Kernel 5: Dual-Island 8-GPU On-Device Barrier ----
__global__ void p2p_bridge8_barrier_kernel(const P2PDevTable* __restrict__ tbl,
                                           int self) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  p2p_island4_barrier(tbl, tbl->ready_flags[slot], self, gen);
  p2p_bridge_pair_barrier(tbl, tbl->ready_flags[slot], self, gen);
  p2p_island4_barrier(tbl, tbl->gather_flags[slot], self, gen);
  if (threadIdx.x == 0) {
    *tbl->local_gen = gen;
    __threadfence();
  }
}

}  // namespace

void preload_comm_bridge8_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_ll_allreduce_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_ll_allreduce_kernel<false>);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_ll_allreduce_2hop_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_ll_allreduce_2hop_kernel<false>);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_rs_ag_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_rs_ag_kernel<false>);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_broadcast_kernel);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_allgather_kernel);
  (void)cudaFuncGetAttributes(&attr, p2p_bridge8_barrier_kernel);
}

OnecatStatus p2p_bridge8_all_reduce(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t count,
                                    OnecatDtype dtype, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;

  const bool ptrs_vec16 = (((reinterpret_cast<uintptr_t>(send_buf) |
                             reinterpret_cast<uintptr_t>(recv_buf)) &
                            15u) == 0u);
  const size_t total_bytes =
      count * ((dtype == ONECAT_DTYPE_FP16) ? sizeof(__half) : sizeof(float));

  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st =
          query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }
  // Fast 80-CTA zero-barrier dual-island bridge LL AllReduce (<= 1,920 KiB):
  //   - <= 160 KiB (decode/verify M<=8 FP32, M<=16 FP16): 2-hop symmetric
  //     bridge-first + intra-island exchange (~11-15 us, zero owner straggler!).
  //   - > 160 KiB (M>=12 FP32, M>=20 FP16): 3-hop 2:2:1:1 weighted bridge
  //     (0.75x vs 2.00x bottleneck 1-link NVLink traffic -> -9.5 us at 240 KiB!).
  if (ptrs_vec16 && (total_bytes & 15u) == 0u &&
      (total_bytes >> 4) <= kLlArMaxPayloadU4 &&
      stream_sms * 4 >= kLlArBlocks) {
    const int npack = static_cast<int>(total_bytes >> 4);
    const auto* in_v = static_cast<const uint4*>(send_buf);
    auto* out_v = static_cast<uint4*>(recv_buf);
    if (npack <= 10240) {
      if (dtype == ONECAT_DTYPE_FP16) {
        p2p_bridge8_ll_allreduce_2hop_kernel<true>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      } else {
        p2p_bridge8_ll_allreduce_2hop_kernel<false>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      }
    } else if (dtype == ONECAT_DTYPE_FP16) {
      p2p_bridge8_ll_allreduce_kernel<true>
          <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack,
                                                        self);
    } else {
      p2p_bridge8_ll_allreduce_kernel<false>
          <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack,
                                                        self);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  // Large aligned tensors (prefill): single-launch multi-chunk bridge RS+AG.
  if (ptrs_vec16) {
    const size_t max_chunk_elems =
        (12u * 1024u * 1024u) /
        ((dtype == ONECAT_DTYPE_FP16) ? sizeof(__half) : sizeof(float));
    const size_t slice_elems = std::min<size_t>(count, max_chunk_elems) / 4u;
    const int blocks = choose_ar_blocks_for_sms(
        slice_elems, (dtype == ONECAT_DTYPE_FP16) ? 8 : 4, stream_sms);
    if (dtype == ONECAT_DTYPE_FP16) {
      p2p_bridge8_rs_ag_kernel<true><<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
          tbl, static_cast<const uint8_t*>(send_buf),
          static_cast<uint8_t*>(recv_buf), count, self);
    } else {
      p2p_bridge8_rs_ag_kernel<false><<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
          tbl, static_cast<const uint8_t*>(send_buf),
          static_cast<uint8_t*>(recv_buf), count, self);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus p2p_bridge8_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                   int32_t root_rank, OnecatStream stream) {
  if (nbytes < 16u || (nbytes & 15u) != 0u ||
      ((reinterpret_cast<uintptr_t>(buf) & 15u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st =
          query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }
  const int raw_blocks =
      (nbytes <= 4096u) ? 1 : choose_ar_blocks_for_sms(nbytes, 16, stream_sms);
  const int blocks = (raw_blocks > kLlArBlocks) ? kLlArBlocks : raw_blocks;
  const int threads =
      (nbytes <= 128u) ? 32 : ((nbytes <= 4096u) ? 128 : kThreadsPerBlock);
  p2p_bridge8_broadcast_kernel<<<blocks, threads, 0, cu_stream>>>(
      g.dev_tables[comm->rank], static_cast<uint8_t*>(buf), nbytes, comm->rank,
      root_rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus p2p_bridge8_all_gather(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t slice_bytes,
                                    OnecatStream stream) {
  if (slice_bytes < 16u || (slice_bytes & 15u) != 0u ||
      (((reinterpret_cast<uintptr_t>(send_buf) |
         reinterpret_cast<uintptr_t>(recv_buf)) &
        15u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st =
          query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }
  const int raw_blocks =
      (slice_bytes <= 4096u)
          ? 1
          : choose_ar_blocks_for_sms(slice_bytes, 16, stream_sms);
  const int blocks = (raw_blocks > kLlArBlocks) ? kLlArBlocks : raw_blocks;
  const int threads = (slice_bytes <= 128u)
                          ? 32
                          : ((slice_bytes <= 4096u) ? 128 : kThreadsPerBlock);
  p2p_bridge8_allgather_kernel<<<blocks, threads, 0, cu_stream>>>(
      g.dev_tables[comm->rank], static_cast<const uint8_t*>(send_buf),
      static_cast<uint8_t*>(recv_buf), slice_bytes, comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus p2p_bridge8_barrier(OnecatComm comm, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  p2p_bridge8_barrier_kernel<<<1, 32, 0, cu_stream>>>(g.dev_tables[comm->rank],
                                                      comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace onecat::comm

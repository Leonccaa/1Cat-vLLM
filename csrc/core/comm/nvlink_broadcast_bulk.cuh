// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.0.0 — L1 Bulk 2-Step Direct-P2P 4-GPU Full-Mesh NVLink Broadcast.
// Included from nvlink_comm_init.cu (arch-neutral csrc/core).

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

static __device__ __forceinline__ uint4* bcast_mesh4_pick_buf(
    uint4* b0, uint4* b1, uint4* b2, uint4* b3, int rank) {
  return (rank == 0) ? b0 : ((rank == 1) ? b1 : ((rank == 2) ? b2 : b3));
}

// Pipelined 3-Third Star+Triangle Direct-P2P 4-GPU Full-Mesh NVLink Broadcast
// (>= 1 MiB, 64B-multiple, 16B-aligned, zero staging copies, 0 ULP exact copy):
//   - Partitions payload into 3 thirds (len0 = align_down(total_u4/3, 32),
//     len1 = len0, len2 = total_u4 - 2*len0) so every warp load/store is
//     512B-aligned across all 6 NVLink 2.0 edges (no split cache-line txns).
//   - Each CTA owns a disjoint 512B-aligned slice of [0, len0) and pipelines
//     K micro-chunks across the edge-disjoint Root Star (root -> {p1,p2,p3})
//     and Peer Triangle (p1 <-> p2 <-> p3), staggering CTA fence phases across
//     4 groups so NVLink TX never drains during __threadfence_system().
//   - Information-theoretic minimum N/3 bytes per link (1.5x less root TX than
//     4-quarter 2-step), peers stream forward via st_cs_v4_u32 to preserve L2
//     residency for incoming root chunks.
// Zero local-memory spill (lmem == 0), <= 80 regs.
__global__ __launch_bounds__(256, 3) void p2p_broadcast_mesh4_kernel(
    const P2PDevTable* __restrict__ tbl,
    uint4* __restrict__ b0,
    uint4* __restrict__ b1,
    uint4* __restrict__ b2,
    uint4* __restrict__ b3,
    size_t len0,
    size_t len2,
    uint32_t num_chunks,
    int self,
    int root_rank) {
  constexpr uint32_t kStagger = 4u;
  const uint32_t gen1 = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot1 = gen1 & 1u;
  const uint32_t slot2 = slot1 ^ 1u;
  const uint32_t flag_base =
      static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(kMaxP2PRanks);

  // Entry barrier: ensure all peers have entered so dst buffers are safe to write.
  {
    const int p = static_cast<int>(threadIdx.x);
    if (p < 4 && p != self) {
      st_release_sys_u32(&tbl->ready_flags[slot1][p][flag_base + self], gen1);
      const uint32_t* const mf = &tbl->ready_flags[slot1][self][flag_base + p];
      for (uint32_t m = 0u;
           static_cast<int32_t>(ld_acquire_sys_u32(mf) - gen1) < 0;) {
        spin_miss(tbl, m);
      }
    }
    __syncthreads();
  }

  // Exact 512B-aligned (32-uint4) disjoint partition of [0, len0) across CTAs.
  const size_t total_w32 = len0 >> 5;
  const size_t base_w = total_w32 / static_cast<size_t>(gridDim.x);
  const size_t rem_w = total_w32 - base_w * static_cast<size_t>(gridDim.x);
  const size_t bx = static_cast<size_t>(blockIdx.x);
  const size_t cta_beg = (bx * base_w + ((bx < rem_w) ? bx : rem_w)) << 5;
  const uint32_t cta_len32 =
      static_cast<uint32_t>((base_w + ((bx < rem_w) ? 1u : 0u)) << 5);
  const uint32_t raw_step = (cta_len32 + num_chunks - 1u) / num_chunks;
  const uint32_t step = (raw_step + 31u) & ~31u;
  const uint32_t grp = static_cast<uint32_t>(blockIdx.x) & (kStagger - 1u);
  const uint32_t first_step = ((((grp + 1u) * step) / kStagger) + 31u) & ~31u;
  const uint32_t total_c = num_chunks + 1u;

  const int p1 = (root_rank + 1) & 3;
  const int p2 = (root_rank + 2) & 3;
  const int p3 = (root_rank + 3) & 3;
  const size_t off1 = len0;
  const size_t off2 = len0 * 2u;

  if (self == root_rank) {
    const int rot = static_cast<int>(blockIdx.x) % 3;
    const int rp0 = (rot == 0) ? p1 : ((rot == 1) ? p2 : p3);
    const int rp1 = (rot == 0) ? p2 : ((rot == 1) ? p3 : p1);
    const int rp2 = (rot == 0) ? p3 : ((rot == 1) ? p1 : p2);
    const size_t ro0 = (rot == 0) ? 0u : ((rot == 1) ? off1 : off2);
    const size_t ro1 = (rot == 0) ? off1 : ((rot == 1) ? off2 : 0u);
    const size_t ro2 = (rot == 0) ? off2 : ((rot == 1) ? 0u : off1);
    const uint4* const rbuf = bcast_mesh4_pick_buf(b0, b1, b2, b3, root_rank);
    const uint4* s0 = rbuf + ro0 + cta_beg;
    const uint4* s1 = rbuf + ro1 + cta_beg;
    const uint4* s2 = rbuf + ro2 + cta_beg;
    uint4* d0 = bcast_mesh4_pick_buf(b0, b1, b2, b3, rp0) + ro0 + cta_beg;
    uint4* d1 = bcast_mesh4_pick_buf(b0, b1, b2, b3, rp1) + ro1 + cta_beg;
    uint4* d2 = bcast_mesh4_pick_buf(b0, b1, b2, b3, rp2) + ro2 + cta_beg;

    uint32_t done = 0u;
    for (uint32_t c = 0u; c < total_c; ++c) {
      const uint32_t c_step = (c == 0u) ? first_step : step;
      const uint32_t rem = (done < cta_len32) ? (cta_len32 - done) : 0u;
      const uint32_t cur = (rem < c_step) ? rem : c_step;
      uint32_t i = threadIdx.x;
#pragma unroll 1
      for (; i + 256u < cur; i += 512u) {
        const uint32_t i1 = i + 256u;
        const uint4 a0 = __ldcs(s0 + i);
        const uint4 a1 = __ldcs(s1 + i);
        const uint4 a2 = __ldcs(s2 + i);
        const uint4 b0v = __ldcs(s0 + i1);
        const uint4 b1v = __ldcs(s1 + i1);
        const uint4 b2v = __ldcs(s2 + i1);
        st_cg_v4_u32(d0 + i, a0);
        st_cg_v4_u32(d1 + i, a1);
        st_cg_v4_u32(d2 + i, a2);
        st_cg_v4_u32(d0 + i1, b0v);
        st_cg_v4_u32(d1 + i1, b1v);
        st_cg_v4_u32(d2 + i1, b2v);
      }
      for (; i < cur; i += 256u) {
        st_cg_v4_u32(d0 + i, __ldcs(s0 + i));
        st_cg_v4_u32(d1 + i, __ldcs(s1 + i));
        st_cg_v4_u32(d2 + i, __ldcs(s2 + i));
      }
      if (c + 1u == total_c && blockIdx.x + 1u == gridDim.x && len2 > len0) {
        const uint32_t tlen = static_cast<uint32_t>(len2 - len0);
        const uint4* const st2 = rbuf + off2 + len0;
        uint4* const dt2 =
            bcast_mesh4_pick_buf(b0, b1, b2, b3, p3) + off2 + len0;
        for (uint32_t k = threadIdx.x; k < tlen; k += 256u) {
          st_cg_v4_u32(dt2 + k, __ldcs(st2 + k));
        }
      }
      __threadfence_system();
      __syncthreads();
      const int p = static_cast<int>(threadIdx.x);
      if (p < 4 && p != root_rank) {
        st_release_sys_u32(
            &tbl->gather_flags[slot1][p][flag_base + root_rank], gen1 + c);
      }
      s0 += cur;
      s1 += cur;
      s2 += cur;
      d0 += cur;
      d1 += cur;
      d2 += cur;
      done += cur;
    }
  } else {
    const int idx = (self == p1) ? 0 : ((self == p2) ? 1 : 2);
    const size_t my_off = (idx == 0) ? 0u : ((idx == 1) ? off1 : off2);
    const int t0 = (idx == 0) ? p2 : ((idx == 1) ? p3 : p1);
    const int t1 = (idx == 0) ? p3 : ((idx == 1) ? p1 : p2);
    const bool flip = ((blockIdx.x & 1u) != 0u);
    const uint4* my_src =
        bcast_mesh4_pick_buf(b0, b1, b2, b3, self) + my_off + cta_beg;
    uint4* d0 = bcast_mesh4_pick_buf(b0, b1, b2, b3, flip ? t1 : t0) +
                my_off + cta_beg;
    uint4* d1 = bcast_mesh4_pick_buf(b0, b1, b2, b3, flip ? t0 : t1) +
                my_off + cta_beg;
    const uint32_t* const rflag =
        &tbl->gather_flags[slot1][self][flag_base + root_rank];

    uint32_t done = 0u;
    for (uint32_t c = 0u; c < total_c; ++c) {
      const uint32_t need = gen1 + c;
      if (threadIdx.x == 0) {
        for (uint32_t m = 0u;
             static_cast<int32_t>(ld_acquire_sys_u32(rflag) - need) < 0;) {
          spin_miss(tbl, m);
        }
      }
      __syncthreads();
      const uint32_t c_step = (c == 0u) ? first_step : step;
      const uint32_t rem = (done < cta_len32) ? (cta_len32 - done) : 0u;
      const uint32_t cur = (rem < c_step) ? rem : c_step;
      uint32_t i = threadIdx.x;
#pragma unroll 1
      for (; i + 256u < cur; i += 512u) {
        const uint32_t i1 = i + 256u;
        const uint4 v0 = ld_global_cv_v4_u32(my_src + i);
        const uint4 v1 = ld_global_cv_v4_u32(my_src + i1);
        st_cs_v4_u32(d0 + i, v0);
        st_cs_v4_u32(d1 + i, v0);
        st_cs_v4_u32(d0 + i1, v1);
        st_cs_v4_u32(d1 + i1, v1);
      }
      for (; i < cur; i += 256u) {
        const uint4 v = ld_global_cv_v4_u32(my_src + i);
        st_cs_v4_u32(d0 + i, v);
        st_cs_v4_u32(d1 + i, v);
      }
      if (c + 1u == total_c && blockIdx.x + 1u == gridDim.x && idx == 2 &&
          len2 > len0) {
        const uint32_t tlen = static_cast<uint32_t>(len2 - len0);
        const uint4* const st2 =
            bcast_mesh4_pick_buf(b0, b1, b2, b3, self) + off2 + len0;
        uint4* const dt0 =
            bcast_mesh4_pick_buf(b0, b1, b2, b3, flip ? t1 : t0) + off2 + len0;
        uint4* const dt1 =
            bcast_mesh4_pick_buf(b0, b1, b2, b3, flip ? t0 : t1) + off2 + len0;
        for (uint32_t k = threadIdx.x; k < tlen; k += 256u) {
          const uint4 v = ld_global_cv_v4_u32(st2 + k);
          st_cs_v4_u32(dt0 + k, v);
          st_cs_v4_u32(dt1 + k, v);
        }
      }
      my_src += cur;
      d0 += cur;
      d1 += cur;
      done += cur;
    }
  }

  // Exit barrier on slot2 (disjoint from slot1 ready/gather flags).
  const uint32_t gen_end = (((gen1 + total_c) & 1u) == slot2)
                               ? (gen1 + total_c)
                               : (gen1 + total_c + 1u);
  p2p_block_barrier<4>(tbl, tbl->ready_flags[slot2], self, 4, gen_end);
  p2p_commit_generation(tbl, gen_end);
}

inline bool try_launch_p2p_broadcast_mesh4(OnecatComm comm, void* buf,
                                           size_t nbytes, int32_t root_rank,
                                           int32_t stream_sms,
                                           cudaStream_t cu_stream,
                                           OnecatStatus* out_status) {
  auto& g = *comm->p2p_group;
  if (!g.all_p2p || !comm->has_nvlink_p2p || g.world_size != 4 ||
      nbytes < (1024u * 1024u) || (nbytes & 63u) != 0u ||
      ((reinterpret_cast<uintptr_t>(buf) & 15u) != 0u)) {
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const void* p0[kMaxP2PRanks] = {};
  void* p1[kMaxP2PRanks] = {};
  void* p2[kMaxP2PRanks] = {};
  // Distinct odd tag so broadcast cache entries never collide with all_gather
  // (even slice_bytes) or MLA/sandwich (16B-aligned device pointers) and reuse
  // one slot across variable prefill payload sizes for the same buffer.
  constexpr uintptr_t kBcastMesh4Tag = 0xB4CA570000000001ULL;
  if (!p2p_exchange_3ptrs_cached(
          comm, reinterpret_cast<const void*>(kBcastMesh4Tag), buf, buf,
          /*allow_barrier=*/true, p0, p1, p2)) {
    return false;
  }
  const int self = comm->rank;
  const size_t total_u4 = nbytes >> 4;
  const size_t len0 = (total_u4 / 3u) & ~size_t(31u);
  const size_t len2 = total_u4 - 2u * len0;
  // ~1.5 MiB per chunk per third keeps peer-forwarded slices L2-hot on SM70
  // while keeping small (1-4 MiB) payloads at K=2 for minimal fence overhead.
  const uint32_t num_chunks = std::max<uint32_t>(
      2u, std::min<uint32_t>(32u, static_cast<uint32_t>((len0 + 98303u) / 98304u)));
  constexpr int kMaxBcastMesh4Blocks = 64;
  static_assert(kMaxBcastMesh4Blocks <= kMaxBarrierBlocks);
  const int blocks =
      std::max<int>(1, std::min<int>(kMaxBcastMesh4Blocks, stream_sms));
  p2p_broadcast_mesh4_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
      g.dev_tables[self], static_cast<uint4*>(p1[0]),
      static_cast<uint4*>(p1[1]), static_cast<uint4*>(p1[2]),
      static_cast<uint4*>(p1[3]), len0, len2, num_chunks, self, root_rank);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    detail::set_last_error("p2p_broadcast_mesh4_kernel: %s",
                           cudaGetErrorString(err));
    *out_status = ONECAT_ERR_CUDA;
  } else {
    *out_status = ONECAT_OK;
  }
  return true;
}

}  // namespace

}  // namespace onecat::comm

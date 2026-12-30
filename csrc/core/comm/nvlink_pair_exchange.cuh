// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.0.0 — L1 1-RTT Zero-Fence LL + 32-CTA Pipelined 1-Hop NVLink P2P Pair Exchange.
// Included from nvlink_comm_init.cu (arch-neutral csrc/core).

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

// ---- Kernel 5c: 1-RTT Zero-Fence LL + 32-CTA Pipelined 1-Hop NVLink P2P Pair Exchange ----
__device__ __forceinline__ void p2p_pair_barrier(
    const P2PDevTable* __restrict__ tbl, uint32_t slot, int self, int peer, uint32_t gen) {
  __syncthreads();  // the release below covers every thread, see p2p_block_barrier
  if (threadIdx.x == 0) {
    st_release_sys_u32(&tbl->pair_flags[slot][peer][blockIdx.x], gen);
    const uint32_t* my_flag = &tbl->pair_flags[slot][self][blockIdx.x];
    for (uint32_t misses = 0u;
         static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - gen) < 0;) {
      spin_miss(tbl, misses);
    }
  }
  __syncthreads();
}
__device__ __forceinline__ void p2p_pair_push(
    uint8_t* peer_box, const uint8_t* src, uint8_t* dst_s, bool copy_self,
    size_t chunk, size_t tid, size_t stride) {
  const size_t n16 = chunk >> 4, tail_base = n16 << 4;
  if (n16 > 0 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
    uint4* pv = reinterpret_cast<uint4*>(peer_box);
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    uint4* dv = (copy_self && ((reinterpret_cast<uintptr_t>(dst_s) & 15u) == 0u)) ? reinterpret_cast<uint4*>(dst_s) : nullptr;
    const size_t s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
    size_t i = tid;
    for (; i + s3 < n16; i += s4) {
      const uint4 v0 = sv[i], v1 = sv[i + stride], v2 = sv[i + s2], v3 = sv[i + s3];
      st_cg_v4_u32(&pv[i], v0); st_cg_v4_u32(&pv[i + stride], v1); st_cg_v4_u32(&pv[i + s2], v2); st_cg_v4_u32(&pv[i + s3], v3);
      if (dv) { dv[i] = v0; dv[i + stride] = v1; dv[i + s2] = v2; dv[i + s3] = v3; }
    }
    for (; i < n16; i += stride) { const uint4 v = sv[i]; st_cg_v4_u32(&pv[i], v); if (dv) dv[i] = v; }
    if (copy_self && !dv) for (size_t k = tid; k < tail_base; k += stride) dst_s[k] = src[k];
    if (blockIdx.x == 0) for (size_t k = tail_base + threadIdx.x; k < chunk; k += blockDim.x) { const uint8_t v = src[k]; peer_box[k] = v; if (copy_self) dst_s[k] = v; }
  } else {
    for (size_t i = tid; i < chunk; i += stride) { const uint8_t v = src[i]; peer_box[i] = v; if (copy_self) dst_s[i] = v; }
  }
}
__device__ __forceinline__ void p2p_pair_drain(
    uint8_t* dst_r, const uint8_t* my_box, size_t chunk, size_t tid, size_t stride) {
  const size_t n16 = chunk >> 4, tail_base = n16 << 4;
  if (n16 > 0 && ((reinterpret_cast<uintptr_t>(dst_r) & 15u) == 0u)) {
    const uint4* mv = reinterpret_cast<const uint4*>(my_box);
    uint4* rv = reinterpret_cast<uint4*>(dst_r);
    const size_t s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
    size_t i = tid;
    for (; i + s3 < n16; i += s4) {
      const uint4 v0 = ld_global_cv_v4_u32(&mv[i]), v1 = ld_global_cv_v4_u32(&mv[i + stride]);
      const uint4 v2 = ld_global_cv_v4_u32(&mv[i + s2]), v3 = ld_global_cv_v4_u32(&mv[i + s3]);
      rv[i] = v0; rv[i + stride] = v1; rv[i + s2] = v2; rv[i + s3] = v3;
    }
    for (; i < n16; i += stride) rv[i] = ld_global_cv_v4_u32(&mv[i]);
    if (blockIdx.x == 0) for (size_t k = tail_base + threadIdx.x; k < chunk; k += blockDim.x) dst_r[k] = ld_global_cv_u8(&my_box[k]);
  } else {
    for (size_t i = tid; i < chunk; i += stride) dst_r[i] = ld_global_cv_u8(&my_box[i]);
  }
}
__device__ __forceinline__ void p2p_pair_push_drain(
    uint8_t* peer_box, const uint8_t* src, uint8_t* dst_s, bool copy_self, size_t chunk,
    uint8_t* prev_dst_r, const uint8_t* prev_my_box, size_t prev_chunk, size_t tid, size_t stride) {
  const size_t n16 = chunk >> 4, tail_base = n16 << 4, prev_n16 = prev_chunk >> 4;
  const bool fast = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(prev_dst_r) & 15u) == 0u) &&
                    (!copy_self || ((reinterpret_cast<uintptr_t>(dst_s) & 15u) == 0u));
  if (fast) {
    uint4* pv = reinterpret_cast<uint4*>(peer_box);
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    uint4* dv = copy_self ? reinterpret_cast<uint4*>(dst_s) : nullptr;
    const uint4* mv = reinterpret_cast<const uint4*>(prev_my_box);
    uint4* rv = reinterpret_cast<uint4*>(prev_dst_r);
    const size_t s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
    size_t i = tid;
    for (; i + stride < n16; i += s2) {
      const uint4 a0 = sv[i], a1 = sv[i + stride], m0 = ld_global_cv_v4_u32(&mv[i]), m1 = ld_global_cv_v4_u32(&mv[i + stride]);
      st_cg_v4_u32(&pv[i], a0); st_cg_v4_u32(&pv[i + stride], a1); rv[i] = m0; rv[i + stride] = m1;
      if (dv) { dv[i] = a0; dv[i + stride] = a1; }
    }
    for (; i < n16; i += stride) { const uint4 a0 = sv[i], m0 = ld_global_cv_v4_u32(&mv[i]); st_cg_v4_u32(&pv[i], a0); rv[i] = m0; if (dv) dv[i] = a0; }
    for (; i + s3 < prev_n16; i += s4) {
      const uint4 m0 = ld_global_cv_v4_u32(&mv[i]), m1 = ld_global_cv_v4_u32(&mv[i + stride]), m2 = ld_global_cv_v4_u32(&mv[i + s2]), m3 = ld_global_cv_v4_u32(&mv[i + s3]);
      rv[i] = m0; rv[i + stride] = m1; rv[i + s2] = m2; rv[i + s3] = m3;
    }
    for (; i < prev_n16; i += stride) rv[i] = ld_global_cv_v4_u32(&mv[i]);
    if (blockIdx.x == 0) for (size_t k = tail_base + threadIdx.x; k < chunk; k += blockDim.x) { const uint8_t v = src[k]; peer_box[k] = v; if (copy_self) dst_s[k] = v; }
  } else {
    p2p_pair_push(peer_box, src, dst_s, copy_self, chunk, tid, stride);
    p2p_pair_drain(prev_dst_r, prev_my_box, prev_chunk, tid, stride);
  }
}

__global__ __launch_bounds__(256, 2) void p2p_pair_exchange_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, uint8_t* __restrict__ self_dst,
    size_t nbytes, int self, int peer) {
  uint32_t* gen_ptr = &tbl->pair_flags[0][self][64 + blockIdx.x];
  const uint32_t cur_gen = p2p_ll_next_gen(gen_ptr);
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool copy_self = (self_dst != nullptr && self_dst != send_buf);
  const bool src_a8 = ((reinterpret_cast<uintptr_t>(send_buf) & 7u) == 0u);
  const bool recv_a8 = ((reinterpret_cast<uintptr_t>(recv_buf) & 7u) == 0u);
  const bool self_a8 = copy_self && ((reinterpret_cast<uintptr_t>(self_dst) & 7u) == 0u);
  if (cur_gen > 1u) {
    const uint32_t slot = cur_gen & 1u;
    const size_t n8 = nbytes >> 3;
    uint4* peer_ll = reinterpret_cast<uint4*>(static_cast<uint8_t*>(tbl->pair_buf[slot][peer]) + kPairLlOff);
    const uint4* my_ll = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(tbl->pair_buf[slot][self]) + kPairLlOff);
    if (n8 <= stride) {
      if (tid < n8) {
        const uint2 d = p2p_ld_u2(send_buf, tid, src_a8);
        st_volatile_v4_u32(peer_ll + tid, make_uint4(d.x, cur_gen, d.y, cur_gen));
        if (copy_self) p2p_st_u2(self_dst, tid, d, self_a8);
        p2p_st_u2(recv_buf, tid, p2p_ll_poll(tbl, my_ll + tid, cur_gen),
                  recv_a8);
      } else if (static_cast<size_t>(blockIdx.x) * blockDim.x >= n8 && threadIdx.x == 0) {
        const size_t sidx = 13u * 2304u + static_cast<size_t>(blockIdx.x) * 256u;
        st_volatile_v4_u32(peer_ll + sidx, make_uint4(0u, cur_gen, 0u, cur_gen));
        (void)p2p_ll_poll(tbl, my_ll + sidx, cur_gen);
      }
    } else {
      for (size_t i = tid; i < n8; i += stride) {
        const uint2 d = p2p_ld_u2(send_buf, i, src_a8);
        st_volatile_v4_u32(peer_ll + i, make_uint4(d.x, cur_gen, d.y, cur_gen));
        if (copy_self) p2p_st_u2(self_dst, i, d, self_a8);
      }
      for (size_t i = tid; i < n8; i += stride)
        p2p_st_u2(recv_buf, i, p2p_ll_poll(tbl, my_ll + i, cur_gen), recv_a8);
    }
    if (threadIdx.x == 0) *gen_ptr = cur_gen;
    return;
  }
  p2p_zero_ll(tbl->pair_buf[0][self], tbl->pair_buf[1][self], kPairLlOff, kPairLlBytes, tid, stride);
  const uint32_t bgen = ld_global_cv_u32(tbl->pair_gen) + 1u, bslot = bgen & 1u;
  p2p_pair_push(static_cast<uint8_t*>(tbl->pair_buf[bslot][peer]), send_buf, copy_self ? self_dst : nullptr, copy_self, nbytes, tid, stride);
  p2p_pair_barrier(tbl, bslot, self, peer, bgen);
  p2p_pair_drain(recv_buf, static_cast<const uint8_t*>(tbl->pair_buf[bslot][self]), nbytes, tid, stride);
  p2p_commit_counter(tbl->pair_gen, tbl->pair_done_counter, bgen);
  if (threadIdx.x == 0) *gen_ptr = 1u;
}

__global__ __launch_bounds__(256, 2) void p2p_pair_exchange_bulk_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, uint8_t* __restrict__ self_dst,
    size_t nbytes, int self, int peer) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->pair_gen) + 1u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool copy_self = (self_dst != nullptr && self_dst != send_buf);
  size_t prev_off = 0, prev_chunk = (nbytes > kPairChunkBytes) ? kPairChunkBytes : nbytes;
  uint32_t prev_slot = cur_gen & 1u;
  p2p_pair_push(static_cast<uint8_t*>(tbl->pair_buf[prev_slot][peer]), send_buf, copy_self ? self_dst : nullptr, copy_self, prev_chunk, tid, stride);
  p2p_pair_barrier(tbl, prev_slot, self, peer, cur_gen);
  for (size_t off = kPairChunkBytes; off < nbytes; off += kPairChunkBytes) {
    ++cur_gen;
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk = (nbytes - off > kPairChunkBytes) ? kPairChunkBytes : (nbytes - off);
    p2p_pair_push_drain(static_cast<uint8_t*>(tbl->pair_buf[slot][peer]), send_buf + off, copy_self ? (self_dst + off) : nullptr, copy_self, chunk,
                        recv_buf + prev_off, static_cast<const uint8_t*>(tbl->pair_buf[prev_slot][self]), prev_chunk, tid, stride);
    p2p_pair_barrier(tbl, slot, self, peer, cur_gen);
    prev_off = off; prev_chunk = chunk; prev_slot = slot;
  }
  p2p_pair_drain(recv_buf + prev_off, static_cast<const uint8_t*>(tbl->pair_buf[prev_slot][self]), prev_chunk, tid, stride);
  p2p_commit_counter(tbl->pair_gen, tbl->pair_done_counter, cur_gen);
}

}  // namespace

}  // namespace onecat::comm

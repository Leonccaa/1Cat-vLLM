// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L1 Full-Mesh NVLink P2P AllReduce (1-Shot & RS+AG) & AllGather (SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"
#include "comm/rs_ag_order.cuh"
#include "comm/nvlink_allreduce_bulk.cuh"
#include "comm/nvlink_allreduce_bulk_tp8.cuh"

namespace onecat::comm {

namespace {

// ---- Kernel 1b: 1-RTT Zero-Barrier Sentinel-Push LL AllReduce (TP2/TP4) ----
// Direct NVLink volatile push into peer mailbox [parity][src_rank] with
// all-ones NaN sentinel (0xFFFF for FP16, 0xFFFFFFFF for FP32): zero
// __threadfence_system(), zero flag barrier RTT, bit-exact rank 0..W-1 sum,
// CUDA-Graph safe via per-block parity counter, strictly lmem == 0.
// Single-pass push+poll loop avoids double HBM reads and overlaps NVLink flight
// across waves (all kLlArBlocks = 80 CTAs are simultaneously resident on V100).
template <int WORLD_SIZE, bool HALF>
__global__
__launch_bounds__(kLlArThreads, kLlMinBlocksPerSm) void p2p_ll_allreduce_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + blockIdx.x) & 1u;
  const int first = static_cast<int>(blockIdx.x) * kLlArThreads +
                    static_cast<int>(threadIdx.x);
  constexpr int stride = kLlArBlocks * kLlArThreads;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  const size_t blk_off = static_cast<size_t>(blockIdx.x) * kLlArBlockStrideU4;
  uint4* const tx1 =
      tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
  uint4* const tx2 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p2] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;
  uint4* const tx3 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p3] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;

  if (static_cast<int>(blockIdx.x) * kLlArThreads >= npack) {
    if (threadIdx.x == 0) {
      const size_t s_off = blk_off + kLlArSentinelSlot;
      const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
      st_volatile_v4_u32(tx1 + s_off, zero_v);
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(tx2 + s_off, zero_v);
        st_volatile_v4_u32(tx3 + s_off, zero_v);
      }
      (void)ll_ar_poll_peer<HALF>(
          tbl, mine + static_cast<size_t>(p1) * kChanU4 + s_off);
      st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + s_off,
                         kEmpty);
      if constexpr (WORLD_SIZE == 4) {
        (void)ll_ar_poll_peer<HALF>(
            tbl, mine + static_cast<size_t>(p2) * kChanU4 + s_off);
        st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + s_off,
                           kEmpty);
        (void)ll_ar_poll_peer<HALF>(
            tbl, mine + static_cast<size_t>(p3) * kChanU4 + s_off);
        st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + s_off,
                           kEmpty);
      }
    }
  } else {
    size_t loc = blk_off + static_cast<size_t>(threadIdx.x);
    for (int p = first; p < npack; p += stride, loc += kLlArThreads) {
      const uint4 own_v = ll_ar_escape_u4<HALF>(in_v[p]);
      st_volatile_v4_u32(tx1 + loc, own_v);
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(tx2 + loc, own_v);
        st_volatile_v4_u32(tx3 + loc, own_v);
      }
      if constexpr (WORLD_SIZE == 2) {
        const uint4 r0 =
            (self == 0) ? own_v : ll_ar_poll_peer<HALF>(tbl, mine + loc);
        const uint4 r1 = (self == 1)
                             ? own_v
                             : ll_ar_poll_peer<HALF>(tbl, mine + kChanU4 + loc);
        out_v[p] = ll_ar_sum2<HALF>(r0, r1);
        st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                           kEmpty);
      } else {
        const uint4 r0 =
            (self == 0) ? own_v : ll_ar_poll_peer<HALF>(tbl, mine + loc);
        const uint4 r1 = (self == 1)
                             ? own_v
                             : ll_ar_poll_peer<HALF>(tbl, mine + kChanU4 + loc);
        const uint4 r2 =
            (self == 2) ? own_v
                        : ll_ar_poll_peer<HALF>(tbl, mine + 2u * kChanU4 + loc);
        const uint4 r3 =
            (self == 3) ? own_v
                        : ll_ar_poll_peer<HALF>(tbl, mine + 3u * kChanU4 + loc);
        out_v[p] = ll_ar_sum4<HALF>(r0, r1, r2, r3);
        st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                           kEmpty);
        st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                           kEmpty);
        st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                           kEmpty);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    tbl->ll_ar_counter[blockIdx.x] = parity ^ 1u;
  }
}

// ---- Kernel 1c: 1-RTT 80-CTA Sentinel-Push LL AllGather (FP16/FP32, <= 1.92 MiB/rank) ----
// Shares strictly disjoint 80-block sub-channels in `ll_ar_buf[0/1]` & `ll_ar_counter[0..79]`
// with `p2p_ll_allreduce_kernel`: zero 2x LL tag bloat, full 16B payload/packet, 80-SM saturation!
template <int WORLD_SIZE, bool HALF>
__global__
__launch_bounds__(kLlArThreads, kLlMinBlocksPerSm) void p2p_ll_allgather_fp_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + blockIdx.x) & 1u;
  const int first = static_cast<int>(blockIdx.x) * kLlArThreads +
                    static_cast<int>(threadIdx.x);
  constexpr int stride = kLlArBlocks * kLlArThreads;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  const size_t blk_off = static_cast<size_t>(blockIdx.x) * kLlArBlockStrideU4;
  uint4* const tx1 =
      tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
  uint4* const tx2 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p2] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;
  uint4* const tx3 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p3] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;

  if (static_cast<int>(blockIdx.x) * kLlArThreads >= npack) {
    if (threadIdx.x == 0) {
      const size_t s_off = blk_off + kLlArSentinelSlot;
      const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
      st_volatile_v4_u32(tx1 + s_off, zero_v);
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(tx2 + s_off, zero_v);
        st_volatile_v4_u32(tx3 + s_off, zero_v);
      }
      (void)ll_ar_poll_peer<HALF>(
          tbl, mine + static_cast<size_t>(p1) * kChanU4 + s_off);
      st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + s_off, kEmpty);
      if constexpr (WORLD_SIZE == 4) {
        (void)ll_ar_poll_peer<HALF>(
            tbl, mine + static_cast<size_t>(p2) * kChanU4 + s_off);
        st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + s_off, kEmpty);
        (void)ll_ar_poll_peer<HALF>(
            tbl, mine + static_cast<size_t>(p3) * kChanU4 + s_off);
        st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + s_off, kEmpty);
      }
    }
  } else {
    uint4* const self_dst = out_v + static_cast<size_t>(self) * npack;
    size_t loc = blk_off + static_cast<size_t>(threadIdx.x);
    for (int p = first; p < npack; p += stride, loc += kLlArThreads) {
      const uint4 raw_v = __ldg(in_v + p);
      const uint4 own_v = ll_ar_escape_u4<HALF>(raw_v);
      st_volatile_v4_u32(tx1 + loc, own_v);
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(tx2 + loc, own_v);
        st_volatile_v4_u32(tx3 + loc, own_v);
      }
      if (self_dst != in_v) self_dst[p] = raw_v;
    }
    uint4* const d1 = out_v + static_cast<size_t>(p1) * npack;
    uint4* const d2 = (WORLD_SIZE == 4) ? (out_v + static_cast<size_t>(p2) * npack) : nullptr;
    uint4* const d3 = (WORLD_SIZE == 4) ? (out_v + static_cast<size_t>(p3) * npack) : nullptr;
    uint4* const r1 = mine + static_cast<size_t>(p1) * kChanU4;
    uint4* const r2 = (WORLD_SIZE == 4) ? (mine + static_cast<size_t>(p2) * kChanU4) : nullptr;
    uint4* const r3 = (WORLD_SIZE == 4) ? (mine + static_cast<size_t>(p3) * kChanU4) : nullptr;
    loc = blk_off + static_cast<size_t>(threadIdx.x);
    for (int p = first; p < npack; p += stride, loc += kLlArThreads) {
      d1[p] = ll_ar_poll_peer<HALF>(tbl, r1 + loc);
      st_volatile_v4_u32(r1 + loc, kEmpty);
      if constexpr (WORLD_SIZE == 4) {
        d2[p] = ll_ar_poll_peer<HALF>(tbl, r2 + loc);
        st_volatile_v4_u32(r2 + loc, kEmpty);
        d3[p] = ll_ar_poll_peer<HALF>(tbl, r3 + loc);
        st_volatile_v4_u32(r3 + loc, kEmpty);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    tbl->ll_ar_counter[blockIdx.x] = parity ^ 1u;
  }
}

// ---- Kernel 2: 1-Shot NVLink P2P AllReduce FP16 (FP32 accum, zero lmem) ----

template <int WORLD_SIZE, bool VEC16>
__global__ void p2p_allreduce_oneshot_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* send_buf,
    __half* recv_buf, size_t count, int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if constexpr (VEC16) {
    const size_t vec_count = count >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf);
    uint4* self_stage_v = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < vec_count; i += stride) self_stage_v[i] = src_v[i];
    const size_t tail_base = vec_count << 3;
    uint16_t* self_stage_s = reinterpret_cast<uint16_t*>(tbl->stage_in[slot][self]);
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(send_buf);
    for (size_t i = tail_base + tid; i < count; i += stride) self_stage_s[i] = src_s[i];
    p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, world_size, gen);
    uint4* dst_v = reinterpret_cast<uint4*>(recv_buf);
    for (size_t i = tid; i < vec_count; i += stride) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_load_reduce_fp16_v4<WORLD_SIZE>(tbl->stage_in[slot], i, self,
          world_size, src_v[i], a0, a1, a2, a3, a4, a5, a6, a7);
      dst_v[i] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    }
    for (size_t i = tail_base + tid; i < count; i += stride) {
      float acc = 0.0f;
      const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
      for (int p = 0; p < W; ++p) {
        const uint16_t* p_ptr = reinterpret_cast<const uint16_t*>(tbl->stage_in[slot][p]);
        const uint16_t raw = (p == self) ? src_s[i] : ld_global_cv_u16(&p_ptr[i]);
        acc += __half2float(u16_to_half(raw));
      }
      recv_buf[i] = __float2half_rn(acc);
    }
  } else {
    uint16_t* self_stage_s =
        reinterpret_cast<uint16_t*>(tbl->stage_in[slot][self]);
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(send_buf);
    for (size_t i = tid; i < count; i += stride) {
      self_stage_s[i] = src_s[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, world_size,
                                  gen);

    const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
    for (size_t i = tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint16_t* p_ptr =
            reinterpret_cast<const uint16_t*>(tbl->stage_in[slot][p]);
        const uint16_t raw =
            (p == self) ? src_s[i] : ld_global_cv_u16(&p_ptr[i]);
        acc += __half2float(u16_to_half(raw));
      }
      recv_buf[i] = __float2half_rn(acc);
    }
  }

  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 3: 1-Shot NVLink P2P AllReduce FP32 (zero lmem) ----

template <int WORLD_SIZE, bool VEC16>
__global__ void p2p_allreduce_oneshot_fp32_kernel(
    const P2PDevTable* __restrict__ tbl, const float* send_buf, float* recv_buf,
    size_t count, int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if constexpr (VEC16) {
    const size_t vec_count = count >> 2;
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf);
    uint4* self_stage_v = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < vec_count; i += stride) {
      self_stage_v[i] = src_v[i];
    }
    const size_t tail_base = vec_count << 2;
    float* self_stage_s = reinterpret_cast<float*>(tbl->stage_in[slot][self]);
    for (size_t i = tail_base + tid; i < count; i += stride) {
      self_stage_s[i] = send_buf[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, world_size,
                                  gen);

    uint4* dst_v = reinterpret_cast<uint4*>(recv_buf);
    for (size_t i = tid; i < vec_count; i += stride) {
      float a0, a1, a2, a3;
      p2p_load_reduce_fp32_v4<WORLD_SIZE>(tbl->stage_in[slot], i, self,
                                          world_size, src_v[i], a0, a1, a2, a3);
      uint4 out_v;
      out_v.x = __float_as_uint(a0);
      out_v.y = __float_as_uint(a1);
      out_v.z = __float_as_uint(a2);
      out_v.w = __float_as_uint(a3);
      dst_v[i] = out_v;
    }

    const int W_tail = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
    for (size_t i = tail_base + tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W_tail; ++p) {
        const uint32_t* p_ptr =
            reinterpret_cast<const uint32_t*>(tbl->stage_in[slot][p]);
        acc += (p == self) ? send_buf[i]
                           : __uint_as_float(ld_global_cv_u32(&p_ptr[i]));
      }
      recv_buf[i] = acc;
    }
  } else {
    float* self_stage_s = reinterpret_cast<float*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < count; i += stride) {
      self_stage_s[i] = send_buf[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, world_size,
                                  gen);

    const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
    for (size_t i = tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint32_t* p_ptr =
            reinterpret_cast<const uint32_t*>(tbl->stage_in[slot][p]);
        acc += (p == self) ? send_buf[i]
                           : __uint_as_float(ld_global_cv_u32(&p_ptr[i]));
      }
      recv_buf[i] = acc;
    }
  }

  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 5b: Host-Free On-Device NVLink P2P AllGather (1-RTT LL + Push Chunked) ----

template <int W>
__global__ __launch_bounds__(kAgLlThreads, 4) void p2p_allgather_ll_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t slice_bytes, int self) {
  static_assert(W == 2 || W == 4);
  uint32_t* ag_ptr = &tbl->pair_flags[1][self][64 + blockIdx.x];
  const uint32_t gen = p2p_ll_next_gen(ag_ptr);
  const size_t tid =
      static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kAgLlThreads) +
      threadIdx.x;
  constexpr size_t stride =
      static_cast<size_t>(kAgLlBlocks) * static_cast<size_t>(kAgLlThreads);
  const size_t n8 = slice_bytes >> 3;
  const bool src_a8 = ((reinterpret_cast<uintptr_t>(send_buf) & 7u) == 0u);
  const bool recv_a8 = ((reinterpret_cast<uintptr_t>(recv_buf) & 7u) == 0u);
  uint8_t* self_dst = recv_buf + static_cast<size_t>(self) * slice_bytes;
  const uint32_t slot = gen & 1u;
  const uint4* my_ag = reinterpret_cast<const uint4*>(
      static_cast<const uint8_t*>(tbl->pair_buf[slot][self]) + kAgLlOff);
  for (size_t i = tid; i < n8; i += stride) {
    const uint2 d = p2p_ld_u2(send_buf, i, src_a8);
    if (self_dst != send_buf) p2p_st_u2(self_dst, i, d, recv_a8);
    const uint4 pkt = make_uint4(d.x, gen, d.y, gen);
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      uint4* pb = reinterpret_cast<uint4*>(
          static_cast<uint8_t*>(tbl->pair_buf[slot][p]) + kAgLlOff);
      st_volatile_v4_u32(pb + static_cast<size_t>(self) * kAgLlChanU4 + i, pkt);
    }
  }
  if (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kAgLlThreads) >=
          n8 &&
      threadIdx.x == 0) {
    const uint4 spkt = make_uint4(0u, gen, 0u, gen);
    const size_t sb = 4u * kAgLlChanU4 +
                      static_cast<size_t>(blockIdx.x) *
                          static_cast<size_t>(kAgLlThreads);
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      uint4* pa = reinterpret_cast<uint4*>(
          static_cast<uint8_t*>(tbl->pair_buf[slot][p]) + kAgLlOff);
      st_volatile_v4_u32(pa + sb + static_cast<size_t>(self) * stride, spkt);
    }
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      (void)p2p_ll_poll(tbl, my_ag + sb + static_cast<size_t>(p) * stride, gen);
    }
  }
  for (size_t i = tid; i < n8; i += stride) {
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      p2p_st_u2(recv_buf + static_cast<size_t>(p) * slice_bytes, i,
                p2p_ll_poll(
                    tbl, my_ag + static_cast<size_t>(p) * kAgLlChanU4 + i, gen),
                recv_a8);
    }
  }
  if (threadIdx.x == 0) *ag_ptr = gen;
}

static __device__ __forceinline__ uint4 p2p_ld_u4_any(const uint8_t* base,
                                                      size_t idx, bool a16,
                                                      bool a8) {
  if (a16) return reinterpret_cast<const uint4*>(base)[idx];
  const uint2 lo = p2p_ld_u2(base, idx << 1, a8);
  const uint2 hi = p2p_ld_u2(base, (idx << 1) + 1u, a8);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

static __device__ __forceinline__ void p2p_st_u4_any(uint8_t* base, size_t idx,
                                                     uint4 v, bool a16,
                                                     bool a8) {
  if (a16) {
    reinterpret_cast<uint4*>(base)[idx] = v;
    return;
  }
  p2p_st_u2(base, idx << 1, make_uint2(v.x, v.y), a8);
  p2p_st_u2(base, (idx << 1) + 1u, make_uint2(v.z, v.w), a8);
}

template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 4) void p2p_allgather_oneshot_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t slice_bytes, int self, int world_size) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool src_a16 = ((reinterpret_cast<uintptr_t>(send_buf) & 15u) == 0u);
  const bool recv_a16 = ((reinterpret_cast<uintptr_t>(recv_buf) & 15u) == 0u);
  if (slice_bytes >= 16u && (slice_bytes & 15u) == 0u && src_a16 && recv_a16) {
    const size_t max_chunk =
        (kStageSlotBytes / static_cast<size_t>(W)) & ~size_t(15u);
    // The barrier only orders matching CTAs. On slot reuse, packing a
    // shorter tail more tightly could overwrite another CTA's unread data.
    const size_t peer_stride = max_chunk >> 4;
    for (size_t off = 0; off < slice_bytes; off += max_chunk) {
      const size_t chunk = (slice_bytes - off > max_chunk) ? max_chunk
                                                           : (slice_bytes - off);
      const size_t n16 = chunk >> 4;
      const uint32_t slot = cur_gen & 1u;
      const uint4* src_v = reinterpret_cast<const uint4*>(send_buf + off);
      uint4* self_dst = reinterpret_cast<uint4*>(
          recv_buf + static_cast<size_t>(self) * slice_bytes + off);
      if constexpr (WORLD_SIZE == 4) {
        const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
        uint4* b1 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p1]) +
                    static_cast<size_t>(self) * peer_stride;
        uint4* b2 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p2]) +
                    static_cast<size_t>(self) * peer_stride;
        uint4* b3 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p3]) +
                    static_cast<size_t>(self) * peer_stride;
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v = src_v[i];
          st_cg_v4_u32(b1 + i, v);
          st_cg_v4_u32(b2 + i, v);
          st_cg_v4_u32(b3 + i, v);
          if (self_dst != src_v) self_dst[i] = v;
        }
        p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self,
                                      world_size, cur_gen);
        const uint4* my_box = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        const uint4* r1 = my_box + static_cast<size_t>(p1) * peer_stride;
        const uint4* r2 = my_box + static_cast<size_t>(p2) * peer_stride;
        const uint4* r3 = my_box + static_cast<size_t>(p3) * peer_stride;
        uint4* d1 = reinterpret_cast<uint4*>(recv_buf + static_cast<size_t>(p1) * slice_bytes + off);
        uint4* d2 = reinterpret_cast<uint4*>(recv_buf + static_cast<size_t>(p2) * slice_bytes + off);
        uint4* d3 = reinterpret_cast<uint4*>(recv_buf + static_cast<size_t>(p3) * slice_bytes + off);
        for (size_t i = tid; i < n16; i += stride) {
          d1[i] = ld_global_cv_v4_u32(r1 + i);
          d2[i] = ld_global_cv_v4_u32(r2 + i);
          d3[i] = ld_global_cv_v4_u32(r3 + i);
        }
      } else {
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v = src_v[i];
          if (self_dst != src_v) self_dst[i] = v;
          for (int step = 1; step < W; ++step) {
            const int p = (self + step < W) ? (self + step) : (self + step - W);
            st_cg_v4_u32(reinterpret_cast<uint4*>(tbl->stage_in[slot][p]) +
                             static_cast<size_t>(self) * peer_stride + i,
                         v);
          }
        }
        p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self,
                                      world_size, cur_gen);
        const uint4* my_box = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        for (int step = 1; step < W; ++step) {
          const int p = (self + step < W) ? (self + step) : (self + step - W);
          const size_t base_v = static_cast<size_t>(p) * peer_stride;
          uint4* dst_p = reinterpret_cast<uint4*>(
              recv_buf + static_cast<size_t>(p) * slice_bytes + off);
          for (size_t i = tid; i < n16; i += stride)
            dst_p[i] = ld_global_cv_v4_u32(&my_box[base_v + i]);
        }
      }
      ++cur_gen;
    }
    p2p_commit_generation(tbl, cur_gen - 1u);
    return;
  }
  // The barrier only orders matching CTAs, so publishing and reading must
  // assign every byte to the same CTA: 16 B unit i goes to global thread i on
  // both sides whatever the source or destination alignment, and block 0 owns
  // the tail.
  const uint32_t slot = cur_gen & 1u;
  uint8_t* self_stage = static_cast<uint8_t*>(tbl->stage_in[slot][self]);
  uint4* stage_v = reinterpret_cast<uint4*>(self_stage);
  const size_t n16 = slice_bytes >> 4, tail_base = n16 << 4;
  const bool src_a8 = ((reinterpret_cast<uintptr_t>(send_buf) & 7u) == 0u);
  for (size_t i = tid; i < n16; i += stride)
    stage_v[i] = p2p_ld_u4_any(send_buf, i, src_a16, src_a8);
  if (blockIdx.x == 0)
    for (size_t k = tail_base + threadIdx.x; k < slice_bytes; k += blockDim.x)
      self_stage[k] = send_buf[k];
  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, world_size,
                                cur_gen);
  for (int step = 0; step < W; ++step) {
    const int p = (self + step < W) ? (self + step) : (self + step - W);
    uint8_t* dst_b = recv_buf + static_cast<size_t>(p) * slice_bytes;
    const uint8_t* peer_b = static_cast<const uint8_t*>(tbl->stage_in[slot][p]);
    const uint4* peer_v = reinterpret_cast<const uint4*>(peer_b);
    const bool dst_a16 = ((reinterpret_cast<uintptr_t>(dst_b) & 15u) == 0u);
    const bool dst_a8 = ((reinterpret_cast<uintptr_t>(dst_b) & 7u) == 0u);
    for (size_t i = tid; i < n16; i += stride)
      p2p_st_u4_any(dst_b, i,
                    (p == self) ? peer_v[i] : ld_global_cv_v4_u32(&peer_v[i]),
                    dst_a16, dst_a8);
    if (blockIdx.x == 0)
      for (size_t k = tail_base + threadIdx.x; k < slice_bytes; k += blockDim.x)
        dst_b[k] = (p == self) ? peer_b[k] : ld_global_cv_u8(&peer_b[k]);
  }
  p2p_commit_generation(tbl, cur_gen);
}

// Zero-stage direct 4-GPU NVLink P2P AllGather (bypasses stage_in completely).
// Pre-barrier guarantees all peers' recv_buf are safe to overwrite; post-barrier
// flushes remote writes globally before exit. Zero lmem, <= 48 regs.
__global__ __launch_bounds__(256, 4) void p2p_allgather_direct4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ src_v,
    uint4* __restrict__ self_dst, uint4* __restrict__ d1,
    uint4* __restrict__ d2, uint4* __restrict__ d3, size_t n16, int self) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u, slot = gen & 1u;
  const int p = static_cast<int>(threadIdx.x);
  if (p < 4 && p != self) {
    const uint32_t base =
        static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(kMaxP2PRanks);
    st_release_sys_u32(&tbl->ready_flags[slot][p][base + self], gen);
    const uint32_t* mf = &tbl->ready_flags[slot][self][base + p];
    for (uint32_t m = 0u; static_cast<int32_t>(ld_acquire_sys_u32(mf) - gen) < 0;)
      spin_miss(tbl, m);
  }
  __syncthreads();
  const int rot = static_cast<int>(blockIdx.x) % 3;
  uint4* const b1 = (rot == 0) ? d1 : ((rot == 1) ? d2 : d3);
  uint4* const b2 = (rot == 0) ? d2 : ((rot == 1) ? d3 : d1);
  uint4* const b3 = (rot == 0) ? d3 : ((rot == 1) ? d1 : d2);
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool copy_self = (self_dst != src_v);
  size_t i = tid;
  for (; i + stride < n16; i += stride * 2u) {
    const uint4 v0 = __ldcs(src_v + i), v1 = __ldcs(src_v + i + stride);
    st_cg_v4_u32(b1 + i, v0);
    st_cg_v4_u32(b2 + i, v0);
    st_cg_v4_u32(b3 + i, v0);
    st_cg_v4_u32(b1 + i + stride, v1);
    st_cg_v4_u32(b2 + i + stride, v1);
    st_cg_v4_u32(b3 + i + stride, v1);
    if (copy_self) {
      st_cs_v4_u32(self_dst + i, v0);
      st_cs_v4_u32(self_dst + i + stride, v1);
    }
  }
  for (; i < n16; i += stride) {
    const uint4 v = __ldcs(src_v + i);
    st_cg_v4_u32(b1 + i, v);
    st_cg_v4_u32(b2 + i, v);
    st_cg_v4_u32(b3 + i, v);
    if (copy_self) st_cs_v4_u32(self_dst + i, v);
  }
  p2p_block_barrier<4>(tbl, tbl->gather_flags[slot], self, 4, gen);
  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 8: Non-P2P Fallback Local Reduction Kernels (zero lmem) ----

__global__ void local_reduce_sum_fp16_kernel(const __half* __restrict__ stacked,
                                             __half* __restrict__ dst,
                                             size_t count, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      acc += __half2float(stacked[static_cast<size_t>(r) * count + i]);
    }
    dst[i] = __float2half_rn(acc);
  }
}

__global__ void local_reduce_sum_fp32_kernel(const float* __restrict__ stacked,
                                             float* __restrict__ dst,
                                             size_t count, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      acc += stacked[static_cast<size_t>(r) * count + i];
    }
    dst[i] = acc;
  }
}


#define ONECAT_P2P_DISPATCH_W(KERNEL_PREFIX, VEC16_ARG, B, T, ST, ...)        \
  switch (world_size) {                                                       \
    case 2: KERNEL_PREFIX<2, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, 2); break; \
    case 4: KERNEL_PREFIX<4, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, 4); break; \
    case 8: KERNEL_PREFIX<8, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, 8); break; \
    default: KERNEL_PREFIX<0, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, world_size); break; \
  }

template <bool VEC16>
void dispatch_oneshot_fp16(int world_size, int blocks, cudaStream_t stream, const P2PDevTable* tbl,
                           const __half* send_buf, __half* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_oneshot_fp16_kernel, VEC16, blocks, kThreadsPerBlock, stream, tbl, send_buf, recv_buf, count, self);
}
template <bool VEC16>
void dispatch_oneshot_fp32(int world_size, int blocks, cudaStream_t stream, const P2PDevTable* tbl,
                           const float* send_buf, float* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_oneshot_fp32_kernel, VEC16, blocks, kThreadsPerBlock, stream, tbl, send_buf, recv_buf, count, self);
}
template <bool VEC16>
void dispatch_rs_ag_fp16(int world_size, int blocks, cudaStream_t stream, const P2PDevTable* tbl,
                         const __half* send_buf, __half* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_rs_ag_fp16_kernel, VEC16, blocks, kThreadsPerBlock, stream, tbl, send_buf, recv_buf, count, self);
}
template <bool VEC16>
void dispatch_rs_ag_fp32(int world_size, int blocks, cudaStream_t stream, const P2PDevTable* tbl,
                         const float* send_buf, float* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_rs_ag_fp32_kernel, VEC16, blocks, kThreadsPerBlock, stream, tbl, send_buf, recv_buf, count, self);
}

#undef ONECAT_P2P_DISPATCH_W

void dispatch_allgather_oneshot(int world_size, int blocks, int threads,
                                cudaStream_t stream, const P2PDevTable* tbl,
                                const uint8_t* send_buf, uint8_t* recv_buf,
                                size_t slice_bytes, int self) {
  switch (world_size) {
    case 2: p2p_allgather_oneshot_kernel<2><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, 2); break;
    case 4: p2p_allgather_oneshot_kernel<4><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, 4); break;
    case 8: p2p_allgather_oneshot_kernel<8><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, 8); break;
    default: p2p_allgather_oneshot_kernel<0><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, world_size); break;
  }
}

OnecatStatus p2p_all_reduce_non_p2p_fallback(OnecatComm comm, const void* send_buf,
                                             void* recv_buf, size_t count,
                                             OnecatDtype dtype, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int32_t self = comm->rank, W = g.world_size;
  const size_t total_bytes = count * dtype_element_bytes(dtype);
  const size_t stacked_bytes = total_bytes * static_cast<size_t>(W);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  if (g.fallback_stage_bytes[self] < stacked_bytes) {
    if (g.fallback_stage[self] != nullptr) {
      (void)cudaFree(g.fallback_stage[self]);
      g.fallback_stage[self] = nullptr;
      g.fallback_stage_bytes[self] = 0;
    }
    ONECAT_CUDA_CHECK(cudaMalloc(&g.fallback_stage[self], stacked_bytes));
    g.fallback_stage_bytes[self] = stacked_bytes;
  }
  uint64_t gen0 = 0;
  if (!g.fallback_barrier.arrive_and_wait(W, &gen0)) return ONECAT_ERR_COMM;
  const int ev_slot = static_cast<int>(gen0 & 1u);
  g.fallback_src_ptrs[self] = send_buf;
  ONECAT_CUDA_CHECK(cudaEventRecord(g.fallback_ready_ev[ev_slot][self], cu_stream));
  if (!g.fallback_barrier.arrive_and_wait(W)) return ONECAT_ERR_COMM;
  uint8_t* dst_stack = static_cast<uint8_t*>(g.fallback_stage[self]);
  for (int32_t p = 0; p < W; ++p) {
    uint8_t* slot_dst = dst_stack + static_cast<size_t>(p) * total_bytes;
    if (p == self) {
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(slot_dst, send_buf, total_bytes, cudaMemcpyDeviceToDevice, cu_stream));
    } else {
      ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.fallback_ready_ev[ev_slot][p], 0));
      ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(slot_dst, comm->device_id, g.fallback_src_ptrs[p], g.device_ids[p], total_bytes, cu_stream));
    }
  }
  ONECAT_CUDA_CHECK(cudaEventRecord(g.fallback_done_ev[ev_slot][self], cu_stream));
  if (!g.fallback_barrier.arrive_and_wait(W)) return ONECAT_ERR_COMM;
  for (int32_t p = 0; p < W; ++p)
    if (p != self) ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.fallback_done_ev[ev_slot][p], 0));
  const int32_t blocks = choose_ar_blocks(count, 4);
  if (dtype == ONECAT_DTYPE_FP16) {
    local_reduce_sum_fp16_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
        static_cast<const __half*>(g.fallback_stage[self]), static_cast<__half*>(recv_buf), count, W);
  } else {
    local_reduce_sum_fp32_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
        static_cast<const float*>(g.fallback_stage[self]), static_cast<float*>(recv_buf), count, W);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace

OnecatStatus p2p_all_reduce(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t count, OnecatDtype dtype,
                            OnecatStream stream) {
  if (count == 0) {
    return ONECAT_OK;
  }
  if (dtype != ONECAT_DTYPE_FP16 && dtype != ONECAT_DTYPE_FP32) {
    detail::set_last_error(
        "onecat_comm_all_reduce: unsupported dtype %d (only FP16/FP32)",
        static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  if (!g.has_device_comm()) {
    if (g.dual_island_p2p) {
      OnecatStatus bst =
          p2p_bridge8_all_reduce(comm, send_buf, recv_buf, count, dtype, stream);
      if (bst != ONECAT_ERR_UNSUPPORTED) return bst;
    }
    return p2p_all_reduce_non_p2p_fallback(comm, send_buf, recv_buf, count,
                                           dtype, stream);
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  bool copy_path = false;
  const OnecatStatus route =
      p2p_copy_path_route(comm, count * dtype_element_bytes(dtype), stream, &copy_path);
  if (route != ONECAT_OK) return route;
  if (copy_path) {
    return g.host_mapped
               ? p2p_all_reduce_host_copy(comm, send_buf, recv_buf, count, dtype, stream)
               : p2p_all_reduce_peer_dma(comm, send_buf, recv_buf, count, dtype, stream);
  }

  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st =
          query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;
  const int W = g.world_size;

  const bool ptrs_vec16 = rs_ag_vectorised(send_buf, recv_buf);
  const size_t total_bytes =
      count * ((dtype == ONECAT_DTYPE_FP16) ? sizeof(__half) : sizeof(float));

  if (comm->has_nvlink_p2p && g.all_p2p && (W == 2 || W == 4) && ptrs_vec16 &&
      (total_bytes & 15u) == 0u && (total_bytes >> 4) <= kLlArMaxPayloadU4 &&
      stream_sms * kLlMinBlocksPerSm >= kLlArBlocks) {
    const int npack = static_cast<int>(total_bytes >> 4);
    const auto* in_v = static_cast<const uint4*>(send_buf);
    auto* out_v = static_cast<uint4*>(recv_buf);
    if (W == 4 && dtype == ONECAT_DTYPE_FP16) p2p_ll_allreduce_kernel<4, true><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack, self);
    else if (W == 4) p2p_ll_allreduce_kernel<4, false><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack, self);
    else if (dtype == ONECAT_DTYPE_FP16) p2p_ll_allreduce_kernel<2, true><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack, self);
    else p2p_ll_allreduce_kernel<2, false><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack, self);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  if (!rs_ag_serves(count)) {
    if (dtype == ONECAT_DTYPE_FP16) {
      const int blocks = choose_ar_blocks_for_sms(count, ptrs_vec16 ? 8 : 1, stream_sms);
      const auto* s = static_cast<const __half*>(send_buf);
      auto* r = static_cast<__half*>(recv_buf);
      if (ptrs_vec16) dispatch_oneshot_fp16<true>(W, blocks, cu_stream, tbl, s, r, count, self);
      else dispatch_oneshot_fp16<false>(W, blocks, cu_stream, tbl, s, r, count, self);
    } else {
      const int blocks = choose_ar_blocks_for_sms(count, ptrs_vec16 ? 4 : 1, stream_sms);
      const auto* s = static_cast<const float*>(send_buf);
      auto* r = static_cast<float*>(recv_buf);
      if (ptrs_vec16) dispatch_oneshot_fp32<true>(W, blocks, cu_stream, tbl, s, r, count, self);
      else dispatch_oneshot_fp32<false>(W, blocks, cu_stream, tbl, s, r, count, self);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  if (g.all_p2p && comm->has_nvlink_p2p && W == 4 && ptrs_vec16 &&
      ((dtype == ONECAT_DTYPE_FP16 && (count & 31u) == 0u && count >= 1048576u) ||
       (dtype == ONECAT_DTYPE_FP32 && (count & 15u) == 0u && count >= 524288u))) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
         cap_st != cudaStreamCaptureStatusNone);
    bool direct_out = false;
    const void* p0[kMaxP2PRanks] = {};
    void* p1[kMaxP2PRanks] = {};
    void* p2[kMaxP2PRanks] = {};
    // Exchanged at every call, as in the all-gather below.
    if (!is_capturing &&
        p2p_exchange_3ptrs(comm, nullptr, recv_buf, nullptr, p0, p1, p2) &&
        p1[0] != nullptr && p1[1] != nullptr && p1[2] != nullptr &&
        p1[3] != nullptr) {
      direct_out = true;
    }

    constexpr size_t kMaxSliceU4 =
        (((kStageSlotBytes / sizeof(uint4)) - 2u) / 3u) & ~size_t(7u);
    const size_t total_per_rank =
        (dtype == ONECAT_DTYPE_FP16) ? (count >> 5) : (count >> 4);
    size_t num_chunks = (total_per_rank + kMaxSliceU4 - 1u) / kMaxSliceU4;
    if (!direct_out && total_per_rank >= 131072u && num_chunks < 2u) {
      num_chunks = 2u;
    }
    size_t step_u4 = (total_per_rank + num_chunks - 1u) / num_chunks;
    if (num_chunks > 1u) {
      step_u4 = std::min<size_t>(kMaxSliceU4, (step_u4 + 7u) & ~size_t(7u));
    } else {
      step_u4 = std::min<size_t>(kMaxSliceU4, step_u4);
    }
    const int blocks = direct_out
                           ? std::max<int>(1, std::min<int>(64, stream_sms))
                           : std::max<int>(
                                 1, std::min<int>(kMaxBarrierBlocks,
                                                  stream_sms * 3));
    const auto* src_u4 = static_cast<const uint4*>(send_buf);
    auto* dst_u4 = static_cast<uint4*>(recv_buf);
    if (direct_out) {
      auto* pd1 = static_cast<uint4*>(p1[(self + 1) & 3]);
      auto* pd2 = static_cast<uint4*>(p1[(self + 2) & 3]);
      auto* pd3 = static_cast<uint4*>(p1[(self + 3) & 3]);
      if (dtype == ONECAT_DTYPE_FP16) {
        p2p_allreduce_rs_ag_fp16_pipe4_direct_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            tbl, src_u4, dst_u4, pd1, pd2, pd3, total_per_rank, step_u4, self);
      } else {
        p2p_allreduce_rs_ag_fp32_pipe4_direct_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            tbl, src_u4, dst_u4, pd1, pd2, pd3, total_per_rank, step_u4, self);
      }
    } else if (dtype == ONECAT_DTYPE_FP16) {
      p2p_allreduce_rs_ag_fp16_pipe4_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
          tbl, src_u4, dst_u4, total_per_rank, step_u4, self);
    } else {
      p2p_allreduce_rs_ag_fp32_pipe4_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
          tbl, src_u4, dst_u4, total_per_rank, step_u4, self);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  if (g.all_p2p && comm->has_nvlink_p2p && W == 8 && ptrs_vec16 &&
      ((dtype == ONECAT_DTYPE_FP16 && (count & 63u) == 0u && count >= 1048576u) ||
       (dtype == ONECAT_DTYPE_FP32 && (count & 31u) == 0u && count >= 524288u))) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
         cap_st != cudaStreamCaptureStatusNone);
    const void* p0[kMaxP2PRanks] = {};
    void* p1[kMaxP2PRanks] = {};
    void* p2[kMaxP2PRanks] = {};
    bool direct_out = false;
    if (!is_capturing &&
        p2p_exchange_3ptrs(comm, nullptr, recv_buf, nullptr, p0, p1, p2)) {
      direct_out = true;
      for (int r = 0; r < 8; ++r) {
        if (p1[r] == nullptr) {
          direct_out = false;
          break;
        }
      }
    }
    if (direct_out) {
      constexpr size_t kMaxSliceU4_8 =
          (((kStageSlotBytes / sizeof(uint4)) - 2u) / 7u) & ~size_t(7u);
      const size_t total_per_rank =
          (dtype == ONECAT_DTYPE_FP16) ? (count >> 6) : (count >> 5);
      size_t num_chunks = (total_per_rank + kMaxSliceU4_8 - 1u) / kMaxSliceU4_8;
      size_t step_u4 = (total_per_rank + num_chunks - 1u) / num_chunks;
      if (num_chunks > 1u) {
        step_u4 = std::min<size_t>(kMaxSliceU4_8, (step_u4 + 7u) & ~size_t(7u));
      } else {
        step_u4 = std::min<size_t>(kMaxSliceU4_8, step_u4);
      }
      const int blocks = std::max<int>(1, std::min<int>(64, stream_sms));
      PeerDst8 pd{};
      for (int r = 0; r < 8; ++r) pd.p[r] = static_cast<uint4*>(p1[r]);
      const auto* src_u4 = static_cast<const uint4*>(send_buf);
      auto* dst_u4 = static_cast<uint4*>(recv_buf);
      if (dtype == ONECAT_DTYPE_FP16) {
        p2p_allreduce_rs_ag_pipe8_direct_kernel<true>
            <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
                tbl, src_u4, dst_u4, pd, total_per_rank, step_u4, self);
      } else {
        p2p_allreduce_rs_ag_pipe8_direct_kernel<false>
            <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
                tbl, src_u4, dst_u4, pd, total_per_rank, step_u4, self);
      }
      ONECAT_CUDA_CHECK(cudaGetLastError());
      return ONECAT_OK;
    }
  }

  if (dtype == ONECAT_DTYPE_FP16) {
    const size_t slice_elems = std::min<size_t>(count, kStageSlotBytes / sizeof(__half)) / static_cast<size_t>(W);
    const int blocks = choose_ar_blocks_for_sms(slice_elems, ptrs_vec16 ? 8 : 1, stream_sms);
    const auto* s = static_cast<const __half*>(send_buf);
    auto* r = static_cast<__half*>(recv_buf);
    if (ptrs_vec16) dispatch_rs_ag_fp16<true>(W, blocks, cu_stream, tbl, s, r, count, self);
    else dispatch_rs_ag_fp16<false>(W, blocks, cu_stream, tbl, s, r, count, self);
  } else {
    const size_t slice_elems = std::min<size_t>(count, kStageSlotBytes / sizeof(float)) / static_cast<size_t>(W);
    const int blocks = choose_ar_blocks_for_sms(slice_elems, ptrs_vec16 ? 4 : 1, stream_sms);
    const auto* s = static_cast<const float*>(send_buf);
    auto* r = static_cast<float*>(recv_buf);
    if (ptrs_vec16) dispatch_rs_ag_fp32<true>(W, blocks, cu_stream, tbl, s, r, count, self);
    else dispatch_rs_ag_fp32<false>(W, blocks, cu_stream, tbl, s, r, count, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus p2p_all_gather(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t send_count,
                            OnecatDtype dtype, OnecatStream stream) {
  if (send_count == 0) {
    return ONECAT_OK;
  }
  const size_t elem_bytes = dtype_element_bytes(dtype);
  if (elem_bytes == 0) {
    detail::set_last_error("onecat_comm_all_gather: unsupported dtype %d",
                           static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  const int32_t self = comm->rank;
  const size_t slice_bytes = send_count * elem_bytes;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  const bool ptrs_a16 =
      (((reinterpret_cast<uintptr_t>(send_buf) |
         reinterpret_cast<uintptr_t>(recv_buf)) &
        15u) == 0u);
  if (g.has_device_comm() &&
      (slice_bytes <= kStageSlotBytes ||
       ((slice_bytes & 15u) == 0u && ptrs_a16))) {
    int32_t stream_sms = 0;
    if (const OnecatStatus sms_st =
            query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
        sms_st != ONECAT_OK) {
      return sms_st;
    }
    const P2PDevTable* tbl = g.dev_tables[self];
    const auto* sb = static_cast<const uint8_t*>(send_buf);
    auto* rb = static_cast<uint8_t*>(recv_buf);
    if (comm->has_nvlink_p2p && g.all_p2p && (W == 2 || W == 4) &&
        (dtype == ONECAT_DTYPE_FP16 || dtype == ONECAT_DTYPE_FP32) &&
        ptrs_a16 && (slice_bytes & 15u) == 0u &&
        (slice_bytes >> 4) <= kLlArMaxPayloadU4 &&
        stream_sms * kLlMinBlocksPerSm >= kLlArBlocks) {
      const int npack = static_cast<int>(slice_bytes >> 4);
      const auto* iv = static_cast<const uint4*>(send_buf);
      auto* ov = static_cast<uint4*>(recv_buf);
      if (W == 4 && dtype == ONECAT_DTYPE_FP16) p2p_ll_allgather_fp_kernel<4, true><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, iv, ov, npack, self);
      else if (W == 4) p2p_ll_allgather_fp_kernel<4, false><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, iv, ov, npack, self);
      else if (dtype == ONECAT_DTYPE_FP16) p2p_ll_allgather_fp_kernel<2, true><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, iv, ov, npack, self);
      else p2p_ll_allgather_fp_kernel<2, false><<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, iv, ov, npack, self);
      ONECAT_CUDA_CHECK(cudaGetLastError());
      return ONECAT_OK;
    }
    if (comm->has_nvlink_p2p && (W == 2 || W == 4) && slice_bytes >= 8u &&
        (slice_bytes & 7u) == 0u && (slice_bytes >> 3) <= kAgLlChanU4 &&
        stream_sms * 4 >= kAgLlBlocks) {
      if (W == 4) p2p_allgather_ll_kernel<4><<<kAgLlBlocks, kAgLlThreads, 0, cu_stream>>>(tbl, sb, rb, slice_bytes, self);
      else p2p_allgather_ll_kernel<2><<<kAgLlBlocks, kAgLlThreads, 0, cu_stream>>>(tbl, sb, rb, slice_bytes, self);
      ONECAT_CUDA_CHECK(cudaGetLastError());
      return ONECAT_OK;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing = (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
                               cap_st != cudaStreamCaptureStatusNone);
    if (g.all_p2p && comm->has_nvlink_p2p && W == 4 && slice_bytes >= (1024u * 1024u) &&
        (slice_bytes & 15u) == 0u && ptrs_a16 && !is_capturing) {
      const void* p0[kMaxP2PRanks] = {};
      void *p1[kMaxP2PRanks] = {}, *p2[kMaxP2PRanks] = {};
      // Every call exchanges the addresses: a rank cannot know whether a peer's buffer is still the
      // one it had when this rank's was last seen.
      if (p2p_exchange_3ptrs(comm, nullptr, recv_buf, nullptr, p0, p1, p2)) {
        const size_t so = static_cast<size_t>(self) * slice_bytes;
        const int target_blks = (slice_bytes >= (8u * 1024u * 1024u)) ? 32 : 16;
        const int blocks = std::max<int>(1, std::min<int>(target_blks, stream_sms));
        auto* p1b = static_cast<uint8_t*>(p1[(self + 1) & 3]) + so;
        auto* p2b = static_cast<uint8_t*>(p1[(self + 2) & 3]) + so;
        auto* p3b = static_cast<uint8_t*>(p1[(self + 3) & 3]) + so;
        p2p_allgather_direct4_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            tbl, static_cast<const uint4*>(send_buf), reinterpret_cast<uint4*>(rb + so),
            reinterpret_cast<uint4*>(p1b), reinterpret_cast<uint4*>(p2b),
            reinterpret_cast<uint4*>(p3b), slice_bytes >> 4, self);
        ONECAT_CUDA_CHECK(cudaGetLastError());
        return ONECAT_OK;
      }
    }
    int blocks = (slice_bytes <= 4096u)
                     ? 1
                     : choose_ar_blocks_for_sms(slice_bytes, 16, stream_sms);
    int threads = (slice_bytes <= 128u)
                      ? 32
                      : ((slice_bytes <= 4096u) ? 128 : kThreadsPerBlock);
    dispatch_allgather_oneshot(W, blocks, threads, cu_stream, tbl, sb, rb,
                               slice_bytes, self);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }
  if (!g.has_device_comm() && g.dual_island_p2p) {
    OnecatStatus bst =
        p2p_bridge8_all_gather(comm, send_buf, recv_buf, slice_bytes, stream);
    if (bst != ONECAT_ERR_UNSUPPORTED) return bst;
  }
  uint64_t ggen = 0;
  if (!g.gather_barrier.arrive_and_wait(W, &ggen)) return ONECAT_ERR_COMM;
  const int ev_slot = static_cast<int>(ggen & 1u);
  g.gather_send_ptrs[self] = send_buf;
  ONECAT_CUDA_CHECK(cudaEventRecord(g.gather_ready_ev[ev_slot][self], cu_stream));
  if (!g.gather_barrier.arrive_and_wait(W)) return ONECAT_ERR_COMM;
  uint8_t* dst_base = static_cast<uint8_t*>(recv_buf);
  for (int32_t p = 0; p < W; ++p) {
    uint8_t* dst_slice = dst_base + static_cast<size_t>(p) * slice_bytes;
    if (p == self) {
      if (dst_slice != send_buf)
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_slice, send_buf, slice_bytes, cudaMemcpyDeviceToDevice, cu_stream));
    } else {
      ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.gather_ready_ev[ev_slot][p], 0));
      ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(dst_slice, comm->device_id, g.gather_send_ptrs[p],
                                            g.device_ids[p], slice_bytes, cu_stream));
    }
  }
  ONECAT_CUDA_CHECK(cudaEventRecord(g.gather_done_ev[ev_slot][self], cu_stream));
  if (!g.gather_barrier.arrive_and_wait(W)) return ONECAT_ERR_COMM;
  for (int32_t p = 0; p < W; ++p)
    if (p != self) ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.gather_done_ev[ev_slot][p], 0));
  return ONECAT_OK;
}

void preload_comm_allreduce_module(int world_size) {
  cudaFuncAttributes attr{};
  auto touch = [&]<int W>() {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp16_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp16_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp32_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp32_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp16_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp16_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp32_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp32_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allgather_oneshot_kernel<W>);
  };
  if (world_size == 2) {
    touch.template operator()<2>();
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<2, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<2, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allgather_fp_kernel<2, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allgather_fp_kernel<2, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allgather_ll_kernel<2>);
  } else if (world_size == 4) {
    touch.template operator()<4>();
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<4, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<4, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allgather_fp_kernel<4, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allgather_fp_kernel<4, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allgather_ll_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, p2p_allgather_direct4_kernel);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp16_pipe4_kernel);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp32_pipe4_kernel);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp16_pipe4_direct_kernel);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp32_pipe4_direct_kernel);
    (void)cudaFuncGetAttributes(&attr, p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<6, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<0, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<6, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<0, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_moe_route_sum_cta_dual_pipe4_kernel);
  } else if (world_size == 8) {
    touch.template operator()<8>();
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_pipe8_direct_kernel<true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_pipe8_direct_kernel<false>);
    (void)cudaFuncGetAttributes(&attr, p2p_moe_route_sum_rs_ag_fp32_pipe8_direct_kernel<6>);
    (void)cudaFuncGetAttributes(&attr, p2p_moe_route_sum_rs_ag_fp32_pipe8_direct_kernel<0>);
  } else {
    touch.template operator()<0>();
  }
}

OnecatStatus p2p_moe_route_sum_allreduce_fp32(
    OnecatComm comm, const void* down_slots_fp16, const int32_t* inv_perm,
    const void* shared_out_fp16, float* out_fp32, int32_t num_tokens,
    int32_t hidden_size, int32_t top_k, OnecatStream stream) {
  if (!comm || num_tokens < 0 || hidden_size <= 0 || top_k <= 0) {
    detail::set_last_error(
        "onecat_comm_p2p_moe_route_sum_allreduce_fp32: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (!down_slots_fp16 || !out_fp32) {
    detail::set_last_error(
        "onecat_comm_p2p_moe_route_sum_allreduce_fp32: null data pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group ||
      !comm->p2p_group->all_p2p || !comm->has_nvlink_p2p ||
      (comm->p2p_group->world_size != 4 && comm->p2p_group->world_size != 8)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((hidden_size & 3) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t in_bits = reinterpret_cast<uintptr_t>(down_slots_fp16) |
                            reinterpret_cast<uintptr_t>(shared_out_fp16);
  if ((in_bits & 7u) != 0u ||
      (reinterpret_cast<uintptr_t>(inv_perm) & 3u) != 0u ||
      (reinterpret_cast<uintptr_t>(out_fp32) & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t W = comm->p2p_group->world_size;
  const int32_t h4 = hidden_size >> 2;
  const size_t kMaxSliceU4 =
      ((kStageSlotBytes / sizeof(uint4)) - 2u) / static_cast<size_t>(W - 1);
  if (static_cast<size_t>(h4) > kMaxSliceU4) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st =
          query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }

  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool is_capturing =
      (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
       cap_st != cudaStreamCaptureStatusNone);
  bool direct_out = false;
  const void* p0[kMaxP2PRanks] = {};
  void* p1[kMaxP2PRanks] = {};
  void* p2[kMaxP2PRanks] = {};
  // Exchanged at every call, as in the all-gather above.
  if (!is_capturing &&
      p2p_exchange_3ptrs(comm, nullptr, out_fp32, nullptr, p0, p1, p2)) {
    direct_out = true;
    for (int r = 0; r < W; ++r) {
      if (p1[r] == nullptr) {
        direct_out = false;
        break;
      }
    }
  }
  if (W == 8) {
    if (!direct_out) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    const int32_t max_tok_per_rank = (num_tokens + 7) / 8;
    const int32_t max_step_tok = static_cast<int32_t>(std::min<size_t>(
        static_cast<size_t>(max_tok_per_rank),
        kMaxSliceU4 / static_cast<size_t>(h4)));
    const int32_t num_chunks =
        (max_tok_per_rank + max_step_tok - 1) / max_step_tok;
    const int32_t step_tok = std::min<int32_t>(
        max_step_tok, (max_tok_per_rank + num_chunks - 1) / num_chunks);
    const int32_t num_col_tiles =
        (h4 + kMoePipeWarpCols - 1) / kMoePipeWarpCols;
    const size_t chunk_warps =
        static_cast<size_t>(step_tok) * static_cast<size_t>(num_col_tiles);
    const int32_t needed_blocks = static_cast<int32_t>((chunk_warps + 7u) / 8u);
    const int blocks = std::max<int>(
        1, std::min<int>(needed_blocks,
                         std::min<int>(kMaxBarrierBlocks, stream_sms * 2)));
    auto& g = *comm->p2p_group;
    const P2PDevTable* tbl = g.dev_tables[comm->rank];
    const auto* down_u2 = static_cast<const uint2*>(down_slots_fp16);
    const auto* shared_u2 = static_cast<const uint2*>(shared_out_fp16);
    auto* out_v = reinterpret_cast<uint4*>(out_fp32);
    PeerDst8 pd{};
    for (int r = 0; r < 8; ++r) pd.p[r] = static_cast<uint4*>(p1[r]);
    if (top_k == 6) {
      p2p_moe_route_sum_rs_ag_fp32_pipe8_direct_kernel<6>
          <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
              tbl, down_u2, inv_perm, shared_u2, out_v, pd, num_tokens, h4, 6,
              step_tok, num_col_tiles, comm->rank);
    } else {
      p2p_moe_route_sum_rs_ag_fp32_pipe8_direct_kernel<0>
          <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
              tbl, down_u2, inv_perm, shared_u2, out_v, pd, num_tokens, h4,
              top_k, step_tok, num_col_tiles, comm->rank);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  const int32_t max_tok_per_rank = (num_tokens + 3) / 4;
  const int32_t max_step_tok = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(max_tok_per_rank),
      kMaxSliceU4 / static_cast<size_t>(h4)));
  int32_t num_chunks = (max_tok_per_rank + max_step_tok - 1) / max_step_tok;
  if (!direct_out &&
      static_cast<size_t>(max_tok_per_rank) * static_cast<size_t>(h4) >=
          131072u &&
      max_tok_per_rank >= 2 && num_chunks < 2) {
    num_chunks = 2;
  }
  const int32_t step_tok = std::min<int32_t>(
      max_step_tok, (max_tok_per_rank + num_chunks - 1) / num_chunks);
  const int32_t num_col_tiles =
      (h4 + kMoePipeWarpCols - 1) / kMoePipeWarpCols;
  const size_t chunk_warps =
      static_cast<size_t>(step_tok) * static_cast<size_t>(num_col_tiles);
  const int32_t needed_blocks = static_cast<int32_t>((chunk_warps + 7u) / 8u);
  const int blocks = std::max<int>(
      1, std::min<int>(needed_blocks,
                       std::min<int>(kMaxBarrierBlocks, stream_sms * 2)));

  auto& g = *comm->p2p_group;
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const auto* down_u2 = static_cast<const uint2*>(down_slots_fp16);
  const auto* shared_u2 = static_cast<const uint2*>(shared_out_fp16);
  auto* out_v = reinterpret_cast<uint4*>(out_fp32);

  if (direct_out) {
    auto* pd1 = static_cast<uint4*>(p1[(comm->rank + 1) & 3]);
    auto* pd2 = static_cast<uint4*>(p1[(comm->rank + 2) & 3]);
    auto* pd3 = static_cast<uint4*>(p1[(comm->rank + 3) & 3]);
    if (top_k == 6 && max_tok_per_rank >= 128 && h4 >= 256) {
      const int32_t max_dual_step = max_step_tok * 2;
      const int32_t dual_chunks =
          (max_tok_per_rank + max_dual_step - 1) / max_dual_step;
      const int32_t dual_step_tok = std::min<int32_t>(
          max_dual_step, (max_tok_per_rank + dual_chunks - 1) / dual_chunks);
      const int32_t half_step_tok =
          std::min<int32_t>(max_step_tok, (dual_step_tok + 1) / 2);
      // Reserve 2 SMs for concurrent full-duplex PP IB ncclDevKernel_SendRecv.
      const int32_t usable_sms =
          (stream_sms > 36) ? (stream_sms - 2) : stream_sms;
      const int cta_blocks = std::max<int>(
          1, std::min<int>(dual_step_tok,
                           std::min<int>(kMaxBarrierBlocks, usable_sms)));
      p2p_moe_route_sum_cta_dual_pipe4_kernel
          <<<cta_blocks, kThreadsPerBlock, 0, cu_stream>>>(
              tbl, down_u2, inv_perm, shared_u2, out_v, pd1, pd2, pd3,
              num_tokens, h4, half_step_tok, comm->rank);
    } else if (top_k == 6) {
      p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<6, true>
          <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
              tbl, down_u2, inv_perm, shared_u2, out_v, pd1, pd2, pd3,
              num_tokens, h4, 6, step_tok, num_col_tiles, comm->rank);
    } else {
      p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<0, true>
          <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
              tbl, down_u2, inv_perm, shared_u2, out_v, pd1, pd2, pd3,
              num_tokens, h4, top_k, step_tok, num_col_tiles, comm->rank);
    }
  } else if (top_k == 6) {
    p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<6, false>
        <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            tbl, down_u2, inv_perm, shared_u2, out_v, nullptr, nullptr, nullptr,
            num_tokens, h4, 6, step_tok, num_col_tiles, comm->rank);
  } else {
    p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel<0, false>
        <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            tbl, down_u2, inv_perm, shared_u2, out_v, nullptr, nullptr, nullptr,
            num_tokens, h4, top_k, step_tok, num_col_tiles, comm->rank);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_p2p_moe_route_sum_allreduce_fp32(
    OnecatComm comm, const void* down_slots_fp16, const int32_t* inv_perm,
    const void* shared_out_fp16, float* out_fp32, int32_t num_tokens,
    int32_t hidden_size, int32_t top_k, OnecatStream stream) {
  return onecat::comm::p2p_moe_route_sum_allreduce_fp32(
      comm, down_slots_fp16, inv_perm, shared_out_fp16, out_fp32, num_tokens,
      hidden_size, top_k, stream);
}

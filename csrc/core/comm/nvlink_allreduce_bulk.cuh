// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.0.0 — L1 Bulk Multi-Chunk & Pipelined RS+AG NVLink AllReduce Kernels.
// Included from nvlink_allreduce.cu (arch-neutral csrc/core).

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

// ---- Kernel 4: Single-Launch Multi-Chunk RS + AG P2P AllReduce FP16 ----
// Handles arbitrary tensor sizes (up to 100M+ elems) in ONE kernel launch
// via an in-kernel double-buffered 16 MiB chunk loop (zero host launch
// overhead, optimal 2*(W-1)/W NVLink traffic, ring-rotated peer order to avoid
// incast).

template <int WORLD_SIZE>
__device__ __forceinline__ void p2p_rs_ag_push_slices_v4(
    void* const stage_in_slot[kMaxP2PRanks], const uint4* src_v,
    size_t vec_count, size_t kMaxSliceVec, int self, int W, size_t tid,
    size_t stride) {
  if constexpr (WORLD_SIZE == 4) {
    const uint32_t vc = static_cast<uint32_t>(vec_count);
    const uint32_t lmin = vc >> 2;
    const uint32_t self_off = static_cast<uint32_t>(self) * static_cast<uint32_t>(kMaxSliceVec);
    const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
    const uint32_t sb1 = (vc * static_cast<uint32_t>(p1)) >> 2;
    const uint32_t sb2 = (vc * static_cast<uint32_t>(p2)) >> 2;
    const uint32_t sb3 = (vc * static_cast<uint32_t>(p3)) >> 2;
    uint4* b1 = reinterpret_cast<uint4*>(stage_in_slot[p1]) + self_off;
    uint4* b2 = reinterpret_cast<uint4*>(stage_in_slot[p2]) + self_off;
    uint4* b3 = reinterpret_cast<uint4*>(stage_in_slot[p3]) + self_off;
    const uint32_t t32 = static_cast<uint32_t>(tid), s32 = static_cast<uint32_t>(stride);
    uint32_t k = t32;
    for (; k < lmin; k += s32) {
      st_cg_v4_u32(b1 + k, src_v[sb1 + k]);
      st_cg_v4_u32(b2 + k, src_v[sb2 + k]);
      st_cg_v4_u32(b3 + k, src_v[sb3 + k]);
    }
    // Slices can be one vector longer than `lmin`. It has to come from the block
    // that sums it on the peer: a block waits for the same block of its peers only.
    if (k == lmin && (vc & 3u) != 0u) {
      for (int step = 1; step < 4; ++step) {
        const int p = (self + step) & 3;
        const uint32_t sb = (vc * static_cast<uint32_t>(p)) >> 2;
        const uint32_t se = (vc * static_cast<uint32_t>(p + 1)) >> 2;
        if (se - sb > lmin) {
          st_cg_v4_u32(reinterpret_cast<uint4*>(stage_in_slot[p]) + self_off + lmin,
                       src_v[sb + lmin]);
        }
      }
    }
  } else {
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      const size_t sb = (vec_count * static_cast<size_t>(p)) / static_cast<size_t>(W);
      const size_t se = (vec_count * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
      uint4* peer_in = reinterpret_cast<uint4*>(stage_in_slot[p]) +
                       static_cast<size_t>(self) * kMaxSliceVec;
      for (size_t k = tid; k < se - sb; k += stride) st_cg_v4_u32(&peer_in[k], src_v[sb + k]);
    }
  }
}

template <int WORLD_SIZE>
__device__ __forceinline__ void p2p_rs_ag_gather_slices_v4(
    const uint4* my_out_v, uint4* dst_v, size_t vec_count, size_t kMaxSliceVec,
    int self, int W, size_t tid, size_t stride) {
  for (int step = 1; step < W; ++step) {
    const int p = (self + step < W) ? (self + step) : (self + step - W);
    const size_t sb = (vec_count * static_cast<size_t>(p)) / static_cast<size_t>(W);
    const size_t se = (vec_count * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
    const size_t p_base = static_cast<size_t>(p) * kMaxSliceVec;
    for (size_t k = tid; k < se - sb; k += stride) {
      dst_v[sb + k] = ld_global_cv_v4_u32(&my_out_v[p_base + k]);
    }
  }
}

template <int WORLD_SIZE>
__device__ __forceinline__ void p2p_rs_ag_push_out_v4(
    void* const stage_out_slot[kMaxP2PRanks], size_t k, uint4 out_v,
    size_t kMaxSliceVec, int self, int W) {
  if constexpr (WORLD_SIZE == 4) {
    const size_t off = static_cast<size_t>(self) * kMaxSliceVec + k;
    st_cg_v4_u32(reinterpret_cast<uint4*>(stage_out_slot[(self + 1) & 3]) + off, out_v);
    st_cg_v4_u32(reinterpret_cast<uint4*>(stage_out_slot[(self + 2) & 3]) + off, out_v);
    st_cg_v4_u32(reinterpret_cast<uint4*>(stage_out_slot[(self + 3) & 3]) + off, out_v);
  } else {
#pragma unroll 1
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      uint4* peer_out = reinterpret_cast<uint4*>(stage_out_slot[p]) +
                        static_cast<size_t>(self) * kMaxSliceVec;
      st_cg_v4_u32(&peer_out[k], out_v);
    }
  }
}

template <int WORLD_SIZE, bool VEC16>
__global__ __launch_bounds__(256, (WORLD_SIZE == 2 || WORLD_SIZE == 4) ? 4 : 2)
void p2p_allreduce_rs_ag_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* __restrict__ send_buf,
    __half* __restrict__ recv_buf, size_t count, int self, int world_size) {
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  // Reserve last 32 bytes (2 uint4) of each 16 MiB slot for scalar tail
  // (owned exclusively by blockIdx.x == 0). Each slice s occupies a fixed
  // stride kMaxSliceVec in stage_in (and offset 0 in stage_out) so distinct
  // blocks NEVER alias across chunks, even on partial final chunks!
  const size_t kMaxSliceVec =
      ((kStageSlotBytes / sizeof(uint4)) - 2u) / static_cast<size_t>(W);
  const size_t kMaxSliceScalar =
      (kStageSlotBytes / sizeof(__half)) / static_cast<size_t>(W);
  const size_t kMaxChunk = VEC16 ? (kMaxSliceVec * static_cast<size_t>(W) * 8u)
                                 : (kMaxSliceScalar * static_cast<size_t>(W));

  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;

  for (size_t offset = 0; offset < count; offset += kMaxChunk, ++cur_gen) {
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk =
        (count - offset < kMaxChunk) ? (count - offset) : kMaxChunk;
    const __half* c_send = send_buf + offset;
    __half* c_recv = recv_buf + offset;

    if constexpr (VEC16) {
      const size_t vec_count = chunk >> 3;
      const uint4* src_v = reinterpret_cast<const uint4*>(c_send);
      uint4* dst_v = reinterpret_cast<uint4*>(c_recv);

      // Phase 1: Ring-rotated NVLink P2P PUSH directly into peers' stage_in.
      p2p_rs_ag_push_slices_v4<WORLD_SIZE>(tbl->stage_in[slot], src_v,
                                           vec_count, kMaxSliceVec, self, W,
                                           tid, stride);
      const size_t tail_base = vec_count << 3;
      if (blockIdx.x == 0 && tail_base < chunk) {
        uint16_t* self_in_tail = reinterpret_cast<uint16_t*>(
            reinterpret_cast<uint8_t*>(tbl->stage_in[slot][self]) +
            (kStageSlotBytes - 32u));
        const uint16_t* src_s = reinterpret_cast<const uint16_t*>(c_send);
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          self_in_tail[k] = src_s[tail_base + k];
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self,
                                    world_size, cur_gen);

      // Phase 2: Local HBM2 reduce (rank 0..W-1 order) + NVLink P2P PUSH to peers' stage_out.
      const uint4* my_in_v =
          reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const size_t my_sb =
          (vec_count * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se =
          (vec_count * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_slen = my_se - my_sb;
      for (size_t k = tid; k < my_slen; k += stride) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll 1
        for (int p = 0; p < W; ++p) {
          const uint4 v =
              (p == self)
                  ? src_v[my_sb + k]
                  : ld_global_cv_v4_u32(
                        &my_in_v[static_cast<size_t>(p) * kMaxSliceVec + k]);
          if (p == 0) {
            unpack_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
          } else {
            add_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
          }
        }
        const uint4 out_v = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        dst_v[my_sb + k] = out_v;
        p2p_rs_ag_push_out_v4<WORLD_SIZE>(tbl->stage_out[slot], k, out_v,
                                          kMaxSliceVec, self, W);
      }
      if (self == W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        __half* self_out_tail = reinterpret_cast<__half*>(
            reinterpret_cast<uint8_t*>(tbl->stage_out[slot][self]) +
            (kStageSlotBytes - 32u));
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          float acc = 0.0f;
          for (int p = 0; p < W; ++p) {
            const uint16_t* p_tail = reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(tbl->stage_in[slot][p]) +
                (kStageSlotBytes - 32u));
            const uint16_t raw =
                (p == self) ? p_tail[k] : ld_global_cv_u16(&p_tail[k]);
            acc += __half2float(u16_to_half(raw));
          }
          const __half res = __float2half_rn(acc);
          c_recv[tail_base + k] = res;
          self_out_tail[k] = res;
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self,
                                    world_size, cur_gen);

      // Phase 3: Local HBM2 gather from own stage_out (zero remote P2P reads!).
      const uint4* my_out_v =
          reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
      p2p_rs_ag_gather_slices_v4<WORLD_SIZE>(my_out_v, dst_v, vec_count,
                                             kMaxSliceVec, self, W, tid, stride);
      if (self != W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        const uint16_t* last_out_tail = reinterpret_cast<const uint16_t*>(
            reinterpret_cast<const uint8_t*>(tbl->stage_out[slot][W - 1]) +
            (kStageSlotBytes - 32u));
        uint16_t* dst_s = reinterpret_cast<uint16_t*>(c_recv);
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          dst_s[tail_base + k] = ld_global_cv_u16(&last_out_tail[k]);
        }
      }
    } else {
      // Unaligned scalar RS+AG fallback (single-launch, fixed slice offsets).
      uint16_t* self_in_s = reinterpret_cast<uint16_t*>(tbl->stage_in[slot][self]);
      __half* self_out_h = reinterpret_cast<__half*>(tbl->stage_out[slot][self]);
      const uint16_t* src_s = reinterpret_cast<const uint16_t*>(c_send);
      for (int s = 0; s < W; ++s) {
        const size_t sb = (chunk * static_cast<size_t>(s)) / static_cast<size_t>(W);
        const size_t se = (chunk * static_cast<size_t>(s + 1)) / static_cast<size_t>(W);
        const size_t s_base = static_cast<size_t>(s) * kMaxSliceScalar;
        for (size_t k = tid; k < se - sb; k += stride) self_in_s[s_base + k] = src_s[sb + k];
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self,
                                    world_size, cur_gen);
      const size_t my_sb = (chunk * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se = (chunk * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_base = static_cast<size_t>(self) * kMaxSliceScalar;
      for (size_t k = tid; k < my_se - my_sb; k += stride) {
        float acc = 0.0f;
        for (int p = 0; p < W; ++p) {
          const uint16_t* p_ptr = reinterpret_cast<const uint16_t*>(tbl->stage_in[slot][p]);
          const uint16_t raw = (p == self) ? p_ptr[my_base + k] : ld_global_cv_u16(&p_ptr[my_base + k]);
          acc += __half2float(u16_to_half(raw));
        }
        const __half res = __float2half_rn(acc);
        c_recv[my_sb + k] = res;
        self_out_h[k] = res;
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self,
                                    world_size, cur_gen);
      uint16_t* dst_s = reinterpret_cast<uint16_t*>(c_recv);
      for (int step = 1; step < W; ++step) {
        const int p = (self + step < W) ? (self + step) : (self + step - W);
        const size_t sb = (chunk * static_cast<size_t>(p)) / static_cast<size_t>(W);
        const size_t se = (chunk * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
        const uint16_t* peer_out_s = reinterpret_cast<const uint16_t*>(tbl->stage_out[slot][p]);
        for (size_t k = tid; k < se - sb; k += stride) dst_s[sb + k] = ld_global_cv_u16(&peer_out_s[k]);
      }
    }
  }

  p2p_commit_generation(tbl, cur_gen - 1u);
}

// ---- Kernel 5: Single-Launch Multi-Chunk RS + AG P2P AllReduce FP32 ----

template <int WORLD_SIZE, bool VEC16>
__global__ __launch_bounds__(256, (WORLD_SIZE == 2 || WORLD_SIZE == 4) ? 4 : 2)
void p2p_allreduce_rs_ag_fp32_kernel(
    const P2PDevTable* __restrict__ tbl, const float* __restrict__ send_buf,
    float* __restrict__ recv_buf, size_t count, int self, int world_size) {
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  const size_t kMaxSliceVec =
      ((kStageSlotBytes / sizeof(uint4)) - 2u) / static_cast<size_t>(W);
  const size_t kMaxSliceScalar =
      (kStageSlotBytes / sizeof(float)) / static_cast<size_t>(W);
  const size_t kMaxChunk = VEC16 ? (kMaxSliceVec * static_cast<size_t>(W) * 4u)
                                 : (kMaxSliceScalar * static_cast<size_t>(W));

  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;

  for (size_t offset = 0; offset < count; offset += kMaxChunk, ++cur_gen) {
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk =
        (count - offset < kMaxChunk) ? (count - offset) : kMaxChunk;
    const float* c_send = send_buf + offset;
    float* c_recv = recv_buf + offset;

    if constexpr (VEC16) {
      const size_t vec_count = chunk >> 2;
      const uint4* src_v = reinterpret_cast<const uint4*>(c_send);
      uint4* dst_v = reinterpret_cast<uint4*>(c_recv);

      p2p_rs_ag_push_slices_v4<WORLD_SIZE>(tbl->stage_in[slot], src_v,
                                           vec_count, kMaxSliceVec, self, W,
                                           tid, stride);
      const size_t tail_base = vec_count << 2;
      if (blockIdx.x == 0 && tail_base < chunk) {
        float* self_in_tail = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(tbl->stage_in[slot][self]) +
            (kStageSlotBytes - 32u));
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          self_in_tail[k] = c_send[tail_base + k];
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self,
                                    world_size, cur_gen);

      const uint4* my_in_v =
          reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const size_t my_sb =
          (vec_count * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se =
          (vec_count * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_slen = my_se - my_sb;
      for (size_t k = tid; k < my_slen; k += stride) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
        for (int p = 0; p < W; ++p) {
          const uint4 v =
              (p == self)
                  ? src_v[my_sb + k]
                  : ld_global_cv_v4_u32(
                        &my_in_v[static_cast<size_t>(p) * kMaxSliceVec + k]);
          a0 += __uint_as_float(v.x);
          a1 += __uint_as_float(v.y);
          a2 += __uint_as_float(v.z);
          a3 += __uint_as_float(v.w);
        }
        const uint4 out_v =
            make_uint4(__float_as_uint(a0), __float_as_uint(a1),
                       __float_as_uint(a2), __float_as_uint(a3));
        dst_v[my_sb + k] = out_v;
        p2p_rs_ag_push_out_v4<WORLD_SIZE>(tbl->stage_out[slot], k, out_v,
                                          kMaxSliceVec, self, W);
      }
      if (self == W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        float* self_out_tail = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(tbl->stage_out[slot][self]) +
            (kStageSlotBytes - 32u));
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          float acc = 0.0f;
          for (int p = 0; p < W; ++p) {
            const uint32_t* p_tail = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(tbl->stage_in[slot][p]) +
                (kStageSlotBytes - 32u));
            const uint32_t raw =
                (p == self) ? p_tail[k] : ld_global_cv_u32(&p_tail[k]);
            acc += __uint_as_float(raw);
          }
          c_recv[tail_base + k] = acc;
          self_out_tail[k] = acc;
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self,
                                    world_size, cur_gen);

      const uint4* my_out_v =
          reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
      p2p_rs_ag_gather_slices_v4<WORLD_SIZE>(my_out_v, dst_v, vec_count,
                                             kMaxSliceVec, self, W, tid, stride);
      if (self != W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        const uint32_t* last_out_tail = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(tbl->stage_out[slot][W - 1]) +
            (kStageSlotBytes - 32u));
        uint32_t* dst_u = reinterpret_cast<uint32_t*>(c_recv);
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          dst_u[tail_base + k] = ld_global_cv_u32(&last_out_tail[k]);
        }
      }
    } else {
      float* self_in_s = reinterpret_cast<float*>(tbl->stage_in[slot][self]);
      float* self_out_s = reinterpret_cast<float*>(tbl->stage_out[slot][self]);
      for (int s = 0; s < W; ++s) {
        const size_t sb = (chunk * static_cast<size_t>(s)) / static_cast<size_t>(W);
        const size_t se = (chunk * static_cast<size_t>(s + 1)) / static_cast<size_t>(W);
        const size_t s_base = static_cast<size_t>(s) * kMaxSliceScalar;
        for (size_t k = tid; k < se - sb; k += stride) self_in_s[s_base + k] = c_send[sb + k];
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, world_size, cur_gen);
      const size_t my_sb = (chunk * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se = (chunk * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_base = static_cast<size_t>(self) * kMaxSliceScalar;
      for (size_t k = tid; k < my_se - my_sb; k += stride) {
        float acc = 0.0f;
        for (int p = 0; p < W; ++p) {
          const uint32_t* p_ptr = reinterpret_cast<const uint32_t*>(tbl->stage_in[slot][p]);
          const uint32_t raw = (p == self) ? p_ptr[my_base + k] : ld_global_cv_u32(&p_ptr[my_base + k]);
          acc += __uint_as_float(raw);
        }
        c_recv[my_sb + k] = acc;
        self_out_s[k] = acc;
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self, world_size, cur_gen);
      uint32_t* dst_u = reinterpret_cast<uint32_t*>(c_recv);
      for (int step = 1; step < W; ++step) {
        const int p = (self + step < W) ? (self + step) : (self + step - W);
        const size_t sb = (chunk * static_cast<size_t>(p)) / static_cast<size_t>(W);
        const size_t se = (chunk * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
        const uint32_t* peer_out_u = reinterpret_cast<const uint32_t*>(tbl->stage_out[slot][p]);
        for (size_t k = tid; k < se - sb; k += stride) dst_u[sb + k] = ld_global_cv_u32(&peer_out_u[k]);
      }
    }
  }

  p2p_commit_generation(tbl, cur_gen - 1u);
}

// Pipelined 4-GPU NVLink RS+AG (FP16/FP32) for large prefill tensors (>= 2 MiB,
// FP16 count%32==0 or FP32 count%16==0): peer-staggered push, canonical rank
// 0..3 FP32 reduce (`ll_ar_sum4<HALF>`). When `DIRECT_OUT == true`, Phase 2
// pushes reduced shards directly into peers' `recv_buf` (zero `stage_out`
// NVLink write, zero `stage_out -> dst_v` HBM2 copy, zero epilogue pass, and
// only 1 exit `gather_flags` barrier instead of per-chunk barriers). When
// `DIRECT_OUT == false` (CUDA Graph capture fallback), Phase 3(prev) overlaps
// inside Phase 1(cur). Zero lmem, <= 80 regs.
template <bool HALF, bool DIRECT_OUT>
__device__ __forceinline__ void p2p_allreduce_rs_ag_pipe4_body(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ src_v,
    uint4* __restrict__ dst_v, uint4* __restrict__ peer_dst1,
    uint4* __restrict__ peer_dst2, uint4* __restrict__ peer_dst3,
    size_t total_per_rank, size_t step_u4, int self) {
  const uint32_t tid =
      static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
      static_cast<uint32_t>(threadIdx.x);
  const uint32_t stride =
      static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(blockDim.x);
  const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
  const int rot = static_cast<int>(blockIdx.x) % 3;
  const int qp1 = (rot == 0) ? p1 : ((rot == 1) ? p2 : p3);
  const int qp2 = (rot == 0) ? p2 : ((rot == 1) ? p3 : p1);
  const int qp3 = (rot == 0) ? p3 : ((rot == 1) ? p1 : p2);
  auto slot_of = [](int src, int dst) { return (src < dst) ? src : (src - 1); };
  uint32_t gen = ld_global_cv_u32(tbl->local_gen);
  [[maybe_unused]] size_t prev_off = 0;
  [[maybe_unused]] uint32_t prev_len = 0u;

  for (size_t base = 0; base < total_per_rank; base += step_u4) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const uint32_t cur_len = static_cast<uint32_t>(
        (total_per_rank - base < step_u4) ? (total_per_rank - base) : step_u4);
    {
      uint4 *const b1 = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp1]) + static_cast<size_t>(slot_of(self, qp1)) * step_u4,
            *const b2 = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp2]) + static_cast<size_t>(slot_of(self, qp2)) * step_u4,
            *const b3 = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp3]) + static_cast<size_t>(slot_of(self, qp3)) * step_u4;
      const uint4 *const s1 = src_v + static_cast<size_t>(qp1) * total_per_rank + base,
                  *const s2 = src_v + static_cast<size_t>(qp2) * total_per_rank + base,
                  *const s3 = src_v + static_cast<size_t>(qp3) * total_per_rank + base;
      if constexpr (DIRECT_OUT) {
        uint32_t k = tid;
#pragma unroll 1
        for (; k + stride < cur_len; k += stride * 2u) {
          const uint32_t k1 = k + stride;
          const uint4 a1 = __ldcs(s1 + k), a2 = __ldcs(s2 + k), a3 = __ldcs(s3 + k);
          const uint4 c1 = __ldcs(s1 + k1), c2 = __ldcs(s2 + k1), c3 = __ldcs(s3 + k1);
          st_cg_v4_u32(b1 + k, a1); st_cg_v4_u32(b2 + k, a2); st_cg_v4_u32(b3 + k, a3);
          st_cg_v4_u32(b1 + k1, c1); st_cg_v4_u32(b2 + k1, c2); st_cg_v4_u32(b3 + k1, c3);
        }
        for (; k < cur_len; k += stride) {
          const uint4 a1 = __ldcs(s1 + k), a2 = __ldcs(s2 + k), a3 = __ldcs(s3 + k);
          st_cg_v4_u32(b1 + k, a1); st_cg_v4_u32(b2 + k, a2); st_cg_v4_u32(b3 + k, a3);
        }
      } else {
        const uint32_t prev_slot = slot ^ 1u;
        if (prev_len > 0u) {
          const uint4* const lo = reinterpret_cast<const uint4*>(tbl->stage_out[prev_slot][self]);
          const uint4 *const o1 = lo + static_cast<size_t>(slot_of(p1, self)) * step_u4,
                      *const o2 = lo + static_cast<size_t>(slot_of(p2, self)) * step_u4,
                      *const o3 = lo + static_cast<size_t>(slot_of(p3, self)) * step_u4;
          uint4 *const d1 = dst_v + static_cast<size_t>(p1) * total_per_rank + prev_off,
                *const d2 = dst_v + static_cast<size_t>(p2) * total_per_rank + prev_off,
                *const d3 = dst_v + static_cast<size_t>(p3) * total_per_rank + prev_off;
          const uint32_t max_l = (cur_len > prev_len) ? cur_len : prev_len;
#pragma unroll 1
          for (uint32_t k = tid; k < max_l; k += stride) {
            if (k < cur_len) {
              const uint4 a1 = __ldcs(s1 + k), a2 = __ldcs(s2 + k), a3 = __ldcs(s3 + k);
              st_cg_v4_u32(b1 + k, a1); st_cg_v4_u32(b2 + k, a2); st_cg_v4_u32(b3 + k, a3);
            }
            if (k < prev_len) {
              const uint4 u1 = ld_global_cv_v4_u32(o1 + k), u2 = ld_global_cv_v4_u32(o2 + k), u3 = ld_global_cv_v4_u32(o3 + k);
              d1[k] = u1; d2[k] = u2; d3[k] = u3;
            }
          }
        } else {
#pragma unroll 1
          for (uint32_t k = tid; k < cur_len; k += stride) {
            const uint4 a1 = __ldcs(s1 + k), a2 = __ldcs(s2 + k), a3 = __ldcs(s3 + k);
            st_cg_v4_u32(b1 + k, a1); st_cg_v4_u32(b2 + k, a2); st_cg_v4_u32(b3 + k, a3);
          }
        }
      }
    }
    p2p_block_barrier<4>(tbl, tbl->ready_flags[slot], self, 4, gen);
    {
      const size_t my_off = static_cast<size_t>(self) * total_per_rank + base;
      const uint4* const li = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const uint4* const my_s = src_v + my_off;
      const uint4 *const r0 = (self == 0) ? my_s : (li + static_cast<size_t>(slot_of(0, self)) * step_u4),
                  *const r1 = (self == 1) ? my_s : (li + static_cast<size_t>(slot_of(1, self)) * step_u4),
                  *const r2 = (self == 2) ? my_s : (li + static_cast<size_t>(slot_of(2, self)) * step_u4),
                  *const r3 = (self == 3) ? my_s : (li + static_cast<size_t>(slot_of(3, self)) * step_u4);
      uint4* po1;
      uint4* po2;
      uint4* po3;
      if constexpr (DIRECT_OUT) {
        po1 = ((rot == 0) ? peer_dst1 : ((rot == 1) ? peer_dst2 : peer_dst3)) + my_off;
        po2 = ((rot == 0) ? peer_dst2 : ((rot == 1) ? peer_dst3 : peer_dst1)) + my_off;
        po3 = ((rot == 0) ? peer_dst3 : ((rot == 1) ? peer_dst1 : peer_dst2)) + my_off;
      } else {
        po1 = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp1]) + static_cast<size_t>(slot_of(self, qp1)) * step_u4;
        po2 = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp2]) + static_cast<size_t>(slot_of(self, qp2)) * step_u4;
        po3 = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp3]) + static_cast<size_t>(slot_of(self, qp3)) * step_u4;
      }
      uint4* const my_d = dst_v + my_off;
      uint32_t k = tid;
      if constexpr (DIRECT_OUT) {
#pragma unroll 1
        for (; k + stride < cur_len; k += stride * 2u) {
          const uint32_t k1 = k + stride;
          const uint4 v0 = (self == 0) ? __ldcs(r0 + k) : ld_global_cv_v4_u32(r0 + k);
          const uint4 v1 = (self == 1) ? __ldcs(r1 + k) : ld_global_cv_v4_u32(r1 + k);
          const uint4 v2 = (self == 2) ? __ldcs(r2 + k) : ld_global_cv_v4_u32(r2 + k);
          const uint4 v3 = (self == 3) ? __ldcs(r3 + k) : ld_global_cv_v4_u32(r3 + k);
          const uint4 w0 = (self == 0) ? __ldcs(r0 + k1) : ld_global_cv_v4_u32(r0 + k1);
          const uint4 w1 = (self == 1) ? __ldcs(r1 + k1) : ld_global_cv_v4_u32(r1 + k1);
          const uint4 w2 = (self == 2) ? __ldcs(r2 + k1) : ld_global_cv_v4_u32(r2 + k1);
          const uint4 w3 = (self == 3) ? __ldcs(r3 + k1) : ld_global_cv_v4_u32(r3 + k1);
          const uint4 o0 = ll_ar_sum4<HALF>(v0, v1, v2, v3);
          const uint4 o1 = ll_ar_sum4<HALF>(w0, w1, w2, w3);
          st_cg_v4_u32(po1 + k, o0); st_cg_v4_u32(po2 + k, o0); st_cg_v4_u32(po3 + k, o0);
          st_cs_v4_u32(my_d + k, o0);
          st_cg_v4_u32(po1 + k1, o1); st_cg_v4_u32(po2 + k1, o1); st_cg_v4_u32(po3 + k1, o1);
          st_cs_v4_u32(my_d + k1, o1);
        }
      }
#pragma unroll 1
      for (; k < cur_len; k += stride) {
        const uint4 v0 = (self == 0) ? __ldcs(r0 + k) : ld_global_cv_v4_u32(r0 + k);
        const uint4 v1 = (self == 1) ? __ldcs(r1 + k) : ld_global_cv_v4_u32(r1 + k);
        const uint4 v2 = (self == 2) ? __ldcs(r2 + k) : ld_global_cv_v4_u32(r2 + k);
        const uint4 v3 = (self == 3) ? __ldcs(r3 + k) : ld_global_cv_v4_u32(r3 + k);
        const uint4 out_v = ll_ar_sum4<HALF>(v0, v1, v2, v3);
        st_cg_v4_u32(po1 + k, out_v); st_cg_v4_u32(po2 + k, out_v); st_cg_v4_u32(po3 + k, out_v);
        if constexpr (DIRECT_OUT) {
          st_cs_v4_u32(my_d + k, out_v);
        } else {
          my_d[k] = out_v;
        }
      }
    }
    if constexpr (!DIRECT_OUT) {
      p2p_block_barrier<4>(tbl, tbl->gather_flags[slot], self, 4, gen);
      prev_off = base; prev_len = cur_len;
    }
  }
  if constexpr (DIRECT_OUT) {
    // Single exit barrier guarantees all peers' direct NVLink stores into
    // `dst_v` are globally visible before kernel return.
    p2p_block_barrier<4>(tbl, tbl->gather_flags[gen & 1u], self, 4, gen);
  } else if (prev_len > 0u) {
    const uint4* const lo = reinterpret_cast<const uint4*>(tbl->stage_out[gen & 1u][self]);
    const uint4 *const o1 = lo + static_cast<size_t>(slot_of(p1, self)) * step_u4,
                *const o2 = lo + static_cast<size_t>(slot_of(p2, self)) * step_u4,
                *const o3 = lo + static_cast<size_t>(slot_of(p3, self)) * step_u4;
    uint4 *const d1 = dst_v + static_cast<size_t>(p1) * total_per_rank + prev_off,
          *const d2 = dst_v + static_cast<size_t>(p2) * total_per_rank + prev_off,
          *const d3 = dst_v + static_cast<size_t>(p3) * total_per_rank + prev_off;
#pragma unroll 1
    for (uint32_t k = tid; k < prev_len; k += stride) {
      const uint4 u1 = ld_global_cv_v4_u32(o1 + k), u2 = ld_global_cv_v4_u32(o2 + k), u3 = ld_global_cv_v4_u32(o3 + k);
      d1[k] = u1; d2[k] = u2; d3[k] = u3;
    }
  }
  p2p_commit_generation(tbl, gen);
}

__global__ __launch_bounds__(256, 3) void p2p_allreduce_rs_ag_fp16_pipe4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ src_v,
    uint4* __restrict__ dst_v, size_t total_per_rank, size_t step_u4, int self) {
  p2p_allreduce_rs_ag_pipe4_body<true, false>(
      tbl, src_v, dst_v, nullptr, nullptr, nullptr, total_per_rank, step_u4,
      self);
}

__global__ __launch_bounds__(256, 3) void p2p_allreduce_rs_ag_fp32_pipe4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ src_v,
    uint4* __restrict__ dst_v, size_t total_per_rank, size_t step_u4, int self) {
  p2p_allreduce_rs_ag_pipe4_body<false, false>(
      tbl, src_v, dst_v, nullptr, nullptr, nullptr, total_per_rank, step_u4,
      self);
}

__global__ __launch_bounds__(256, 3) void p2p_allreduce_rs_ag_fp16_pipe4_direct_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ src_v,
    uint4* __restrict__ dst_v, uint4* __restrict__ peer_dst1,
    uint4* __restrict__ peer_dst2, uint4* __restrict__ peer_dst3,
    size_t total_per_rank, size_t step_u4, int self) {
  p2p_allreduce_rs_ag_pipe4_body<true, true>(
      tbl, src_v, dst_v, peer_dst1, peer_dst2, peer_dst3, total_per_rank,
      step_u4, self);
}

__global__ __launch_bounds__(256, 3) void p2p_allreduce_rs_ag_fp32_pipe4_direct_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ src_v,
    uint4* __restrict__ dst_v, uint4* __restrict__ peer_dst1,
    uint4* __restrict__ peer_dst2, uint4* __restrict__ peer_dst3,
    size_t total_per_rank, size_t step_u4, int self) {
  p2p_allreduce_rs_ag_pipe4_body<false, true>(
      tbl, src_v, dst_v, peer_dst1, peer_dst2, peer_dst3, total_per_rank,
      step_u4, self);
}

// ---- Fused MoE Route-Sum (FP16 down_slots + optional FP16 shared -> FP32) +
//      TP4 NVLink Pipelined RS-AG FP32 AllReduce ----
// Reuses P2PDevTable's double-buffered stage_in/stage_out, ready_flags/
// gather_flags, and local_gen/done_counter protocol. When `DIRECT_OUT == true`,
// Phase 2 pushes reduced rows directly into peers' `out_fp32` (eliminating
// `stage_out` NVLink writes, Phase 1 `stage_out -> out_fp32` copies, epilogue
// drain, and mid-loop `gather_flags` barriers). Reduces in exact canonical
// rank 0..3 FP32 order (`ll_ar_sum4<false>`). Strictly lmem == 0B, <= 128 regs.

inline constexpr int32_t kMoePipeWarpStrips = 4;
inline constexpr int32_t kMoePipeWarpCols = 32 * kMoePipeWarpStrips;  // 128 float4s = 512 floats

static __device__ __forceinline__ int32_t moe_pipe_rank_tok_beg(int32_t m,
                                                                int r) {
  const int32_t q = m >> 2;
  const int32_t rem = m & 3;
  return r * q + ((r < rem) ? r : rem);
}

static __device__ __forceinline__ int32_t moe_pipe_rank_tok_len(int32_t m,
                                                                int r) {
  return (m >> 2) + ((r < (m & 3)) ? 1 : 0);
}

static __device__ __forceinline__ void moe_pipe_accum_half4(
    uint2 u, float& s0, float& s1, float& s2, float& s3) {
  const float2 a = __half22float2(u32_to_half2(u.x));
  const float2 b = __half22float2(u32_to_half2(u.y));
  s0 += a.x;
  s1 += a.y;
  s2 += b.x;
  s3 += b.y;
}

template <int TOPK>
static __device__ __forceinline__ void moe_pipe_load_inv_perm(
    const int32_t* __restrict__ inv_perm, int32_t tok, int lane, int32_t& r0,
    int32_t& r1, int32_t& r2, int32_t& r3, int32_t& r4, int32_t& r5) {
  if constexpr (TOPK == 6) {
    const size_t base_slot = static_cast<size_t>(tok) * 6u;
    if (inv_perm != nullptr) {
      const int32_t lane_inv =
          (lane < 6) ? __ldg(inv_perm + base_slot + lane) : -1;
      r0 = __shfl_sync(0xFFFFFFFFu, lane_inv, 0);
      r1 = __shfl_sync(0xFFFFFFFFu, lane_inv, 1);
      r2 = __shfl_sync(0xFFFFFFFFu, lane_inv, 2);
      r3 = __shfl_sync(0xFFFFFFFFu, lane_inv, 3);
      r4 = __shfl_sync(0xFFFFFFFFu, lane_inv, 4);
      r5 = __shfl_sync(0xFFFFFFFFu, lane_inv, 5);
    } else {
      const int32_t b = static_cast<int32_t>(base_slot);
      r0 = b;
      r1 = b + 1;
      r2 = b + 2;
      r3 = b + 3;
      r4 = b + 4;
      r5 = b + 5;
    }
  } else {
    r0 = r1 = r2 = r3 = r4 = r5 = 0;
  }
}

// Phase 1 pipelined gather-sum: issues all 7 LDG.E.CS.64 loads (u0..u5, sh)
// in one batch before flushing the previous strip's coalesced NVLink
// `st_cg_v4_u32` push (1 HBM2 round-trip + overlapped NVLink TX, exact
// 0.0f + u0 + u1 + u2 + u3 + u4 + u5 + sh FP32 order).
template <int TOPK>
static __device__ __forceinline__ uint4 moe_pipe_gather_sum_u4_pipe(
    const uint2* __restrict__ down_u2, const int32_t* __restrict__ inv_perm,
    const uint2* __restrict__ shared_u2, int32_t tok, int32_t col4, int32_t h4,
    int32_t top_k, int32_t r0, int32_t r1, int32_t r2, int32_t r3, int32_t r4,
    int32_t r5, uint4* __restrict__ prev_store_ptr, uint4 prev_acc) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  const size_t h4_sz = static_cast<size_t>(h4);
  const size_t c_sz = static_cast<size_t>(col4);
  const uint2* const down_col = down_u2 + c_sz;
  if constexpr (TOPK == 6) {
    const uint2 z = make_uint2(0u, 0u);
    const uint2 u0 =
        (r0 >= 0) ? __ldcs(down_col + static_cast<size_t>(r0) * h4_sz) : z;
    const uint2 u1 =
        (r1 >= 0) ? __ldcs(down_col + static_cast<size_t>(r1) * h4_sz) : z;
    const uint2 u2 =
        (r2 >= 0) ? __ldcs(down_col + static_cast<size_t>(r2) * h4_sz) : z;
    const uint2 u3 =
        (r3 >= 0) ? __ldcs(down_col + static_cast<size_t>(r3) * h4_sz) : z;
    const uint2 u4 =
        (r4 >= 0) ? __ldcs(down_col + static_cast<size_t>(r4) * h4_sz) : z;
    const uint2 u5 =
        (r5 >= 0) ? __ldcs(down_col + static_cast<size_t>(r5) * h4_sz) : z;
    const uint2 sh =
        (shared_u2 != nullptr)
            ? __ldcs(shared_u2 + static_cast<size_t>(tok) * h4_sz + c_sz)
            : z;
    if (prev_store_ptr != nullptr) {
      st_cg_v4_u32(prev_store_ptr, prev_acc);
    }
    moe_pipe_accum_half4(u0, s0, s1, s2, s3);
    moe_pipe_accum_half4(u1, s0, s1, s2, s3);
    moe_pipe_accum_half4(u2, s0, s1, s2, s3);
    moe_pipe_accum_half4(u3, s0, s1, s2, s3);
    moe_pipe_accum_half4(u4, s0, s1, s2, s3);
    moe_pipe_accum_half4(u5, s0, s1, s2, s3);
    if (shared_u2 != nullptr) {
      moe_pipe_accum_half4(sh, s0, s1, s2, s3);
    }
  } else {
    if (prev_store_ptr != nullptr) {
      st_cg_v4_u32(prev_store_ptr, prev_acc);
    }
    const size_t base_slot =
        static_cast<size_t>(tok) * static_cast<size_t>(top_k);
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t row_idx =
          (inv_perm != nullptr) ? __ldg(inv_perm + base_slot + k)
                                : static_cast<int32_t>(base_slot + k);
      if (row_idx < 0) continue;
      const uint2 u = __ldcs(down_col + static_cast<size_t>(row_idx) * h4_sz);
      moe_pipe_accum_half4(u, s0, s1, s2, s3);
    }
    if (shared_u2 != nullptr) {
      const uint2 sh =
          __ldcs(shared_u2 + static_cast<size_t>(tok) * h4_sz + c_sz);
      moe_pipe_accum_half4(sh, s0, s1, s2, s3);
    }
  }
  return make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                    __float_as_uint(s2), __float_as_uint(s3));
}

// Phase 2 pipelined gather-sum + overlapped `stage_in` loads (a, b, c) +
// deferred previous-strip coalesced NVLink (`st_cg_v4_u32`) and local HBM2
// stores: issues all 7 LDG.E.CS.64 gather loads, flushes previous strip's 4
// stores (freeing `prev_red`), and issues all 3 peer `stage_in` LDG.E.CV.128
// fetches in one single HBM2 round-trip while preserving exact FP32 sum order.
template <int TOPK>
static __device__ __forceinline__ uint4 moe_pipe_gather_sum_and_stage_u4(
    const uint2* __restrict__ down_u2, const int32_t* __restrict__ inv_perm,
    const uint2* __restrict__ shared_u2, int32_t tok, int32_t col4, int32_t h4,
    int32_t top_k, int32_t r0, int32_t r1, int32_t r2, int32_t r3, int32_t r4,
    int32_t r5, const uint4* __restrict__ li_off, uint32_t step_u4, uint4& a,
    uint4& b, uint4& c, bool has_prev, uint4* __restrict__ po1_row,
    uint4* __restrict__ po2_row, uint4* __restrict__ po3_row,
    uint4* __restrict__ my_dst, int32_t prev_col4, uint4 prev_red) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  const size_t h4_sz = static_cast<size_t>(h4);
  const size_t c_sz = static_cast<size_t>(col4);
  const uint2* const down_col = down_u2 + c_sz;
  if constexpr (TOPK == 6) {
    const uint2 z = make_uint2(0u, 0u);
    const uint2 u0 =
        (r0 >= 0) ? __ldcs(down_col + static_cast<size_t>(r0) * h4_sz) : z;
    const uint2 u1 =
        (r1 >= 0) ? __ldcs(down_col + static_cast<size_t>(r1) * h4_sz) : z;
    const uint2 u2 =
        (r2 >= 0) ? __ldcs(down_col + static_cast<size_t>(r2) * h4_sz) : z;
    const uint2 u3 =
        (r3 >= 0) ? __ldcs(down_col + static_cast<size_t>(r3) * h4_sz) : z;
    const uint2 u4 =
        (r4 >= 0) ? __ldcs(down_col + static_cast<size_t>(r4) * h4_sz) : z;
    const uint2 u5 =
        (r5 >= 0) ? __ldcs(down_col + static_cast<size_t>(r5) * h4_sz) : z;
    const uint2 sh =
        (shared_u2 != nullptr)
            ? __ldcs(shared_u2 + static_cast<size_t>(tok) * h4_sz + c_sz)
            : z;
    if (has_prev) {
      st_cg_v4_u32(po1_row + prev_col4, prev_red);
      st_cg_v4_u32(po2_row + prev_col4, prev_red);
      st_cg_v4_u32(po3_row + prev_col4, prev_red);
      my_dst[prev_col4] = prev_red;
    }
    a = ld_global_cv_v4_u32(li_off);
    b = ld_global_cv_v4_u32(li_off + step_u4);
    c = ld_global_cv_v4_u32(li_off + 2u * step_u4);
    moe_pipe_accum_half4(u0, s0, s1, s2, s3);
    moe_pipe_accum_half4(u1, s0, s1, s2, s3);
    moe_pipe_accum_half4(u2, s0, s1, s2, s3);
    moe_pipe_accum_half4(u3, s0, s1, s2, s3);
    moe_pipe_accum_half4(u4, s0, s1, s2, s3);
    moe_pipe_accum_half4(u5, s0, s1, s2, s3);
    if (shared_u2 != nullptr) {
      moe_pipe_accum_half4(sh, s0, s1, s2, s3);
    }
  } else {
    if (has_prev) {
      st_cg_v4_u32(po1_row + prev_col4, prev_red);
      st_cg_v4_u32(po2_row + prev_col4, prev_red);
      st_cg_v4_u32(po3_row + prev_col4, prev_red);
      my_dst[prev_col4] = prev_red;
    }
    const size_t base_slot =
        static_cast<size_t>(tok) * static_cast<size_t>(top_k);
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t row_idx =
          (inv_perm != nullptr) ? __ldg(inv_perm + base_slot + k)
                                : static_cast<int32_t>(base_slot + k);
      if (row_idx < 0) continue;
      const uint2 u = __ldcs(down_col + static_cast<size_t>(row_idx) * h4_sz);
      moe_pipe_accum_half4(u, s0, s1, s2, s3);
    }
    if (shared_u2 != nullptr) {
      const uint2 sh =
          __ldcs(shared_u2 + static_cast<size_t>(tok) * h4_sz + c_sz);
      moe_pipe_accum_half4(sh, s0, s1, s2, s3);
    }
    a = ld_global_cv_v4_u32(li_off);
    b = ld_global_cv_v4_u32(li_off + step_u4);
    c = ld_global_cv_v4_u32(li_off + 2u * step_u4);
  }
  return make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                    __float_as_uint(s2), __float_as_uint(s3));
}

template <int TOPK, bool DIRECT_OUT>
__global__ __launch_bounds__(256, 2) void p2p_moe_route_sum_rs_ag_fp32_pipe4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint2* __restrict__ down_u2,
    const int32_t* __restrict__ inv_perm, const uint2* __restrict__ shared_u2,
    uint4* __restrict__ out_v, uint4* __restrict__ peer_out1,
    uint4* __restrict__ peer_out2, uint4* __restrict__ peer_out3,
    int32_t num_tokens, int32_t h4, int32_t top_k, int32_t step_tok,
    int32_t num_col_tiles, int self) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const uint32_t warps_per_cta = static_cast<uint32_t>(blockDim.x >> 5);
  const uint32_t warp_tid =
      static_cast<uint32_t>(blockIdx.x) * warps_per_cta +
      static_cast<uint32_t>(warp_id);
  const uint32_t warp_stride =
      static_cast<uint32_t>(gridDim.x) * warps_per_cta;
  const uint32_t ncol_u = static_cast<uint32_t>(num_col_tiles);

  const int p1 = (self + 1) & 3;
  const int p2 = (self + 2) & 3;
  const int p3 = (self + 3) & 3;
  const int rot = static_cast<int>(blockIdx.x) % 3;
  const int qp1 = (rot == 0) ? p1 : ((rot == 1) ? p2 : p3);
  const int qp2 = (rot == 0) ? p2 : ((rot == 1) ? p3 : p1);
  const int qp3 = (rot == 0) ? p3 : ((rot == 1) ? p1 : p2);
  auto slot_of = [](int src, int dst) { return (src < dst) ? src : (src - 1); };

  const uint32_t h4_u = static_cast<uint32_t>(h4);
  const uint32_t step_u4 = static_cast<uint32_t>(step_tok) * h4_u;
  const int32_t max_tok_per_rank = (num_tokens + 3) >> 2;
  uint32_t gen = ld_global_cv_u32(tbl->local_gen);
  [[maybe_unused]] int32_t prev_base_tok = 0;
  [[maybe_unused]] int32_t prev_max_tok = 0;

  for (int32_t base_tok = 0; base_tok < max_tok_per_rank;
       base_tok += step_tok) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const int32_t rem_tok = max_tok_per_rank - base_tok;
    const int32_t cur_max_tok = (rem_tok < step_tok) ? rem_tok : step_tok;

    // Phase 1: Gather + pipelined NVLink RS push for 3 peer token shards.
    // When `DIRECT_OUT == false`, also interleave previous chunk's local HBM2
    // `stage_out -> out_fp32` copy.
    {
      uint4* const pi1_base =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][qp1]) +
          static_cast<uint32_t>(slot_of(self, qp1)) * step_u4;
      uint4* const pi2_base =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][qp2]) +
          static_cast<uint32_t>(slot_of(self, qp2)) * step_u4;
      uint4* const pi3_base =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][qp3]) +
          static_cast<uint32_t>(slot_of(self, qp3)) * step_u4;
      const int32_t loop_max_tok =
          DIRECT_OUT
              ? cur_max_tok
              : ((cur_max_tok > prev_max_tok) ? cur_max_tok : prev_max_tok);
      const uint32_t phase1_tiles = static_cast<uint32_t>(loop_max_tok) * ncol_u;
      uint4 prev_acc = make_uint4(0u, 0u, 0u, 0u);
      uint4* prev_store_ptr = nullptr;
      for (uint32_t w_idx = warp_tid; w_idx < phase1_tiles;
           w_idx += warp_stride) {
        const int32_t ltok = static_cast<int32_t>(w_idx / ncol_u);
        const int32_t tile_c =
            static_cast<int32_t>(w_idx - static_cast<uint32_t>(ltok) * ncol_u);
        const int32_t col_base = tile_c * kMoePipeWarpCols + lane;
        const uint32_t local_row = static_cast<uint32_t>(ltok) * h4_u;

#pragma unroll 1
        for (int pi = 0; pi < 3; ++pi) {
          const int qp = (pi == 0) ? qp1 : ((pi == 1) ? qp2 : qp3);
          const int32_t qp_beg = moe_pipe_rank_tok_beg(num_tokens, qp);
          const int32_t qp_len = moe_pipe_rank_tok_len(num_tokens, qp);
          const int32_t cur_tok_qp =
              (base_tok < qp_len)
                  ? ((qp_len - base_tok < step_tok) ? (qp_len - base_tok)
                                                    : step_tok)
                  : 0;
          if (ltok < cur_tok_qp) {
            const int32_t cur_tok = qp_beg + base_tok + ltok;
            int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
            moe_pipe_load_inv_perm<TOPK>(inv_perm, cur_tok, lane, r0, r1, r2,
                                         r3, r4, r5);
            uint4* const peer_in =
                ((pi == 0) ? pi1_base : ((pi == 1) ? pi2_base : pi3_base)) +
                local_row;
#pragma unroll 1
            for (int32_t s = 0; s < kMoePipeWarpStrips; ++s) {
              const int32_t col4 = col_base + (s << 5);
              if (col4 < h4) {
                prev_acc = moe_pipe_gather_sum_u4_pipe<TOPK>(
                    down_u2, inv_perm, shared_u2, cur_tok, col4, h4, top_k, r0,
                    r1, r2, r3, r4, r5, prev_store_ptr, prev_acc);
                prev_store_ptr = peer_in + col4;
              }
            }
          }
          if constexpr (!DIRECT_OUT) {
            if (prev_max_tok > 0) {
              const uint32_t prev_slot = slot ^ 1u;
              const int32_t prev_tok_qp =
                  (prev_base_tok < qp_len)
                      ? ((qp_len - prev_base_tok < step_tok)
                             ? (qp_len - prev_base_tok)
                             : step_tok)
                      : 0;
              if (ltok < prev_tok_qp) {
                const int32_t prev_tok = qp_beg + prev_base_tok + ltok;
                const uint4* const prev_src =
                    reinterpret_cast<const uint4*>(
                        tbl->stage_out[prev_slot][self]) +
                    static_cast<uint32_t>(slot_of(qp, self)) * step_u4 +
                    local_row;
                uint4* const prev_dst =
                    out_v +
                    static_cast<size_t>(prev_tok) * static_cast<size_t>(h4);
#pragma unroll 1
                for (int32_t s = 0; s < kMoePipeWarpStrips; ++s) {
                  const int32_t col4 = col_base + (s << 5);
                  if (col4 < h4) {
                    prev_dst[col4] = ld_global_cv_v4_u32(prev_src + col4);
                  }
                }
              }
            }
          }
        }
      }
      if (prev_store_ptr != nullptr) {
        st_cg_v4_u32(prev_store_ptr, prev_acc);
      }
    }

    p2p_block_barrier<4>(tbl, tbl->ready_flags[slot], self, 4, gen);

    // Phase 2: Compute self's token shard on the fly, overlap `stage_in` loads,
    // reduce in canonical rank 0..3 FP32 order, write own `out_fp32`, and push
    // reduced result over NVLink directly into peers' `out_fp32` (`DIRECT_OUT`)
    // or `stage_out` via coalesced `st_cg_v4_u32`.
    {
      const int32_t self_beg = moe_pipe_rank_tok_beg(num_tokens, self);
      const int32_t self_len = moe_pipe_rank_tok_len(num_tokens, self);
      const int32_t cur_tok_self =
          (base_tok < self_len)
              ? ((self_len - base_tok < step_tok) ? (self_len - base_tok)
                                                  : step_tok)
              : 0;
      const uint32_t phase2_tiles =
          static_cast<uint32_t>(cur_tok_self) * ncol_u;
      const uint4* const li =
          reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);

      for (uint32_t w_idx = warp_tid; w_idx < phase2_tiles;
           w_idx += warp_stride) {
        const int32_t ltok = static_cast<int32_t>(w_idx / ncol_u);
        const int32_t tile_c =
            static_cast<int32_t>(w_idx - static_cast<uint32_t>(ltok) * ncol_u);
        const int32_t tok = self_beg + base_tok + ltok;
        int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
        moe_pipe_load_inv_perm<TOPK>(inv_perm, tok, lane, r0, r1, r2, r3, r4,
                                     r5);
        const uint32_t local_row = static_cast<uint32_t>(ltok) * h4_u;
        const size_t tok_row = static_cast<size_t>(tok) * static_cast<size_t>(h4);
        uint4* const my_dst = out_v + tok_row;
        uint4* po1_row;
        uint4* po2_row;
        uint4* po3_row;
        if constexpr (DIRECT_OUT) {
          po1_row =
              ((rot == 0) ? peer_out1 : ((rot == 1) ? peer_out2 : peer_out3)) +
              tok_row;
          po2_row =
              ((rot == 0) ? peer_out2 : ((rot == 1) ? peer_out3 : peer_out1)) +
              tok_row;
          po3_row =
              ((rot == 0) ? peer_out3 : ((rot == 1) ? peer_out1 : peer_out2)) +
              tok_row;
        } else {
          po1_row = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp1]) +
                    static_cast<uint32_t>(slot_of(self, qp1)) * step_u4 +
                    local_row;
          po2_row = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp2]) +
                    static_cast<uint32_t>(slot_of(self, qp2)) * step_u4 +
                    local_row;
          po3_row = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp3]) +
                    static_cast<uint32_t>(slot_of(self, qp3)) * step_u4 +
                    local_row;
        }
        const int32_t col_base = tile_c * kMoePipeWarpCols + lane;
        uint4 prev_red = make_uint4(0u, 0u, 0u, 0u);
        int32_t prev_col4 = -1;

#pragma unroll 1
        for (int32_t s = 0; s < kMoePipeWarpStrips; ++s) {
          const int32_t col4 = col_base + (s << 5);
          if (col4 < h4) {
            const uint32_t off = local_row + static_cast<uint32_t>(col4);
            uint4 a, b, c;
            const uint4 own_v = moe_pipe_gather_sum_and_stage_u4<TOPK>(
                down_u2, inv_perm, shared_u2, tok, col4, h4, top_k, r0, r1, r2,
                r3, r4, r5, li + off, step_u4, a, b, c, prev_col4 >= 0,
                po1_row, po2_row, po3_row, my_dst, prev_col4, prev_red);
            const uint4 v0 = (self == 0) ? own_v : a;
            const uint4 v1 = (self == 1) ? own_v : ((self == 0) ? a : b);
            const uint4 v2 = (self == 2) ? own_v : ((self <= 1) ? b : c);
            const uint4 v3 = (self == 3) ? own_v : c;
            prev_red = ll_ar_sum4<false>(v0, v1, v2, v3);
            prev_col4 = col4;
          }
        }
        if (prev_col4 >= 0) {
          st_cg_v4_u32(po1_row + prev_col4, prev_red);
          st_cg_v4_u32(po2_row + prev_col4, prev_red);
          st_cg_v4_u32(po3_row + prev_col4, prev_red);
          my_dst[prev_col4] = prev_red;
        }
      }
    }

    if constexpr (!DIRECT_OUT) {
      p2p_block_barrier<4>(tbl, tbl->gather_flags[slot], self, 4, gen);
      prev_base_tok = base_tok;
      prev_max_tok = cur_max_tok;
    }
  }

  if constexpr (DIRECT_OUT) {
    // Single exit barrier flushes all direct peer `out_fp32` NVLink pushes
    // globally before kernel return (zero epilogue pass).
    p2p_block_barrier<4>(tbl, tbl->gather_flags[gen & 1u], self, 4, gen);
  } else if (prev_max_tok > 0) {
    // Epilogue: Phase 3 local HBM2 gather for the final chunk.
    const uint4* const lo =
        reinterpret_cast<const uint4*>(tbl->stage_out[gen & 1u][self]);
    const uint32_t epi_tiles = static_cast<uint32_t>(prev_max_tok) * ncol_u;
    for (uint32_t w_idx = warp_tid; w_idx < epi_tiles; w_idx += warp_stride) {
      const int32_t ltok = static_cast<int32_t>(w_idx / ncol_u);
      const int32_t tile_c =
          static_cast<int32_t>(w_idx - static_cast<uint32_t>(ltok) * ncol_u);
      const int32_t col_base = tile_c * kMoePipeWarpCols + lane;
      const uint32_t local_row = static_cast<uint32_t>(ltok) * h4_u;
#pragma unroll 1
      for (int pi = 0; pi < 3; ++pi) {
        const int qp = (pi == 0) ? qp1 : ((pi == 1) ? qp2 : qp3);
        const int32_t qp_len = moe_pipe_rank_tok_len(num_tokens, qp);
        const int32_t prev_tok_qp =
            (prev_base_tok < qp_len)
                ? ((qp_len - prev_base_tok < step_tok)
                       ? (qp_len - prev_base_tok)
                       : step_tok)
                : 0;
        if (ltok >= prev_tok_qp) continue;
        const int32_t prev_tok =
            moe_pipe_rank_tok_beg(num_tokens, qp) + prev_base_tok + ltok;
        const uint4* const prev_src =
            lo + static_cast<uint32_t>(slot_of(qp, self)) * step_u4 + local_row;
        uint4* const prev_dst =
            out_v + static_cast<size_t>(prev_tok) * static_cast<size_t>(h4);
#pragma unroll 1
        for (int32_t s = 0; s < kMoePipeWarpStrips; ++s) {
          const int32_t col4 = col_base + (s << 5);
          if (col4 < h4) {
            prev_dst[col4] = ld_global_cv_v4_u32(prev_src + col4);
          }
        }
      }
    }
  }

  p2p_commit_generation(tbl, gen);
}

// 1-CTA-per-token Dual-Stage (`stage_in` + `stage_out`) Interleaved-Peer MoE
// Route-Sum (top_k=6) + TP4 Direct-Out NVLink FP32 AllReduce for prefill
// (`max_tok_per_rank >= 128`, `h4 >= 256`):
//   - Each CTA streams an entire hidden row contiguously (full 10 KB DRAM
//     row-buffer burst per expert) while sharing 3x6 inv_perm indices in SMEM.
//   - Round-robins peer TX per 256-vec strip (overlapping NVLink st_cs_v4_u32
//     with next peer's 7 LDG.64) and utilizes unused `stage_out[slot]` to halve
//     chunk count & mid-loop barriers (4 -> 2 at M=4096, 1 at M<=2048).
//   - Exact rank 0..3 FP32 sum order, lmem == 0B, <= 128 regs.
__global__ __launch_bounds__(256, 2) void p2p_moe_route_sum_cta_dual_pipe4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint2* __restrict__ down_u2,
    const int32_t* __restrict__ inv_perm, const uint2* __restrict__ shared_u2,
    uint4* __restrict__ out_v, uint4* __restrict__ peer_out1,
    uint4* __restrict__ peer_out2, uint4* __restrict__ peer_out3,
    int32_t num_tokens, int32_t h4, int32_t half_step_tok, int self) {
  __shared__ int32_t s_inv[3][6];
  const int p1 = (self + 1) & 3;
  const int p2 = (self + 2) & 3;
  const int p3 = (self + 3) & 3;
  const int rot = static_cast<int>(blockIdx.x) % 3;
  const int qp0 = (rot == 0) ? p1 : ((rot == 1) ? p2 : p3);
  const int qp1 = (rot == 0) ? p2 : ((rot == 1) ? p3 : p1);
  const int qp2 = (rot == 0) ? p3 : ((rot == 1) ? p1 : p2);
  auto slot_of = [](int src, int dst) { return (src < dst) ? src : (src - 1); };

  const uint32_t h4_u = static_cast<uint32_t>(h4);
  const int32_t step_tok = half_step_tok * 2;
  const uint32_t half_u4 = static_cast<uint32_t>(half_step_tok) * h4_u;
  const int32_t max_tok_per_rank = (num_tokens + 3) >> 2;
  const int32_t beg0 = moe_pipe_rank_tok_beg(num_tokens, qp0);
  const int32_t len0 = moe_pipe_rank_tok_len(num_tokens, qp0);
  const int32_t beg1 = moe_pipe_rank_tok_beg(num_tokens, qp1);
  const int32_t len1 = moe_pipe_rank_tok_len(num_tokens, qp1);
  const int32_t beg2 = moe_pipe_rank_tok_beg(num_tokens, qp2);
  const int32_t len2 = moe_pipe_rank_tok_len(num_tokens, qp2);
  const int32_t self_beg = moe_pipe_rank_tok_beg(num_tokens, self);
  const int32_t self_len = moe_pipe_rank_tok_len(num_tokens, self);
  uint32_t gen = ld_global_cv_u32(tbl->local_gen);

  for (int32_t base_tok = 0; base_tok < max_tok_per_rank;
       base_tok += step_tok) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const int32_t rem_tok = max_tok_per_rank - base_tok;
    const int32_t cur_max_tok = (rem_tok < step_tok) ? rem_tok : step_tok;

    // Phase 1: Interleaved-peer gather-sum + dual-stage NVLink RS push.
    {
      uint4* const pi_in0 =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][qp0]) +
          static_cast<size_t>(slot_of(self, qp0)) * half_u4;
      uint4* const pi_in1 =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][qp1]) +
          static_cast<size_t>(slot_of(self, qp1)) * half_u4;
      uint4* const pi_in2 =
          reinterpret_cast<uint4*>(tbl->stage_in[slot][qp2]) +
          static_cast<size_t>(slot_of(self, qp2)) * half_u4;
      uint4* const pi_out0 =
          reinterpret_cast<uint4*>(tbl->stage_out[slot][qp0]) +
          static_cast<size_t>(slot_of(self, qp0)) * half_u4;
      uint4* const pi_out1 =
          reinterpret_cast<uint4*>(tbl->stage_out[slot][qp1]) +
          static_cast<size_t>(slot_of(self, qp1)) * half_u4;
      uint4* const pi_out2 =
          reinterpret_cast<uint4*>(tbl->stage_out[slot][qp2]) +
          static_cast<size_t>(slot_of(self, qp2)) * half_u4;
      uint4 prev_acc = make_uint4(0u, 0u, 0u, 0u);
      uint4* prev_ptr = nullptr;

      for (int32_t ltok = static_cast<int32_t>(blockIdx.x); ltok < cur_max_tok;
           ltok += static_cast<int32_t>(gridDim.x)) {
        const int32_t gtok = base_tok + ltok;
        if (threadIdx.x < 18u) {
          const int pi = static_cast<int>(threadIdx.x) / 6;
          const int k = static_cast<int>(threadIdx.x) - pi * 6;
          const int32_t qlen = (pi == 0) ? len0 : ((pi == 1) ? len1 : len2);
          if (gtok < qlen) {
            const int32_t qbeg = (pi == 0) ? beg0 : ((pi == 1) ? beg1 : beg2);
            const int32_t tok = qbeg + gtok;
            s_inv[pi][k] =
                (inv_perm != nullptr)
                    ? __ldg(inv_perm + static_cast<size_t>(tok) * 6u + k)
                    : (tok * 6 + k);
          } else {
            s_inv[pi][k] = -1;
          }
        }
        __syncthreads();

        const bool use_hi = (ltok >= half_step_tok);
        const uint32_t loc_row =
            static_cast<uint32_t>(use_hi ? (ltok - half_step_tok) : ltok) *
            h4_u;
        for (int32_t col4 = static_cast<int32_t>(threadIdx.x); col4 < h4;
             col4 += 256) {
          const uint2* const dc = down_u2 + static_cast<size_t>(col4);
#pragma unroll 1
          for (int pi = 0; pi < 3; ++pi) {
            const int32_t qlen = (pi == 0) ? len0 : ((pi == 1) ? len1 : len2);
            if (gtok < qlen) {
              const int32_t qbeg =
                  (pi == 0) ? beg0 : ((pi == 1) ? beg1 : beg2);
              const int32_t tok = qbeg + gtok;
              const int32_t r0 = s_inv[pi][0], r1 = s_inv[pi][1];
              const int32_t r2 = s_inv[pi][2], r3 = s_inv[pi][3];
              const int32_t r4 = s_inv[pi][4], r5 = s_inv[pi][5];
              const uint2 z = make_uint2(0u, 0u);
              const uint2 u0 =
                  (r0 >= 0) ? __ldcs(dc + static_cast<size_t>(r0) * h4_u) : z;
              const uint2 u1 =
                  (r1 >= 0) ? __ldcs(dc + static_cast<size_t>(r1) * h4_u) : z;
              const uint2 u2 =
                  (r2 >= 0) ? __ldcs(dc + static_cast<size_t>(r2) * h4_u) : z;
              const uint2 u3 =
                  (r3 >= 0) ? __ldcs(dc + static_cast<size_t>(r3) * h4_u) : z;
              const uint2 u4 =
                  (r4 >= 0) ? __ldcs(dc + static_cast<size_t>(r4) * h4_u) : z;
              const uint2 u5 =
                  (r5 >= 0) ? __ldcs(dc + static_cast<size_t>(r5) * h4_u) : z;
              const uint2 sh =
                  (shared_u2 != nullptr)
                      ? __ldcs(shared_u2 + static_cast<size_t>(tok) * h4_u +
                               col4)
                      : z;
              if (prev_ptr != nullptr) {
                st_cs_v4_u32(prev_ptr, prev_acc);
              }
              float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
              moe_pipe_accum_half4(u0, s0, s1, s2, s3);
              moe_pipe_accum_half4(u1, s0, s1, s2, s3);
              moe_pipe_accum_half4(u2, s0, s1, s2, s3);
              moe_pipe_accum_half4(u3, s0, s1, s2, s3);
              moe_pipe_accum_half4(u4, s0, s1, s2, s3);
              moe_pipe_accum_half4(u5, s0, s1, s2, s3);
              if (shared_u2 != nullptr) {
                moe_pipe_accum_half4(sh, s0, s1, s2, s3);
              }
              prev_acc = make_uint4(__float_as_uint(s0), __float_as_uint(s1),
                                    __float_as_uint(s2), __float_as_uint(s3));
              uint4* const bp_in =
                  (pi == 0) ? pi_in0 : ((pi == 1) ? pi_in1 : pi_in2);
              uint4* const bp_out =
                  (pi == 0) ? pi_out0 : ((pi == 1) ? pi_out1 : pi_out2);
              prev_ptr = (use_hi ? bp_out : bp_in) + loc_row + col4;
            }
          }
        }
        __syncthreads();
      }
      if (prev_ptr != nullptr) {
        st_cs_v4_u32(prev_ptr, prev_acc);
      }
    }

    p2p_block_barrier<4>(tbl, tbl->ready_flags[slot], self, 4, gen);

    // Phase 2: Self gather-sum + dual-stage reduce + direct-out AG NVLink push.
    {
      const int32_t cur_self =
          (base_tok < self_len)
              ? ((self_len - base_tok < step_tok) ? (self_len - base_tok)
                                                  : step_tok)
              : 0;
      const uint4* const li_in =
          reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const uint4* const li_out =
          reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
      uint4 prev_red = make_uint4(0u, 0u, 0u, 0u);
      uint4* prev_po1 = nullptr;
      uint4* prev_po2 = nullptr;
      uint4* prev_po3 = nullptr;
      uint4* prev_md = nullptr;

      for (int32_t ltok = static_cast<int32_t>(blockIdx.x); ltok < cur_self;
           ltok += static_cast<int32_t>(gridDim.x)) {
        const int32_t tok = self_beg + base_tok + ltok;
        if (threadIdx.x < 6u) {
          s_inv[0][threadIdx.x] =
              (inv_perm != nullptr)
                  ? __ldg(inv_perm + static_cast<size_t>(tok) * 6u +
                          threadIdx.x)
                  : (tok * 6 + static_cast<int32_t>(threadIdx.x));
        }
        __syncthreads();
        const int32_t r0 = s_inv[0][0], r1 = s_inv[0][1];
        const int32_t r2 = s_inv[0][2], r3 = s_inv[0][3];
        const int32_t r4 = s_inv[0][4], r5 = s_inv[0][5];
        const bool use_hi = (ltok >= half_step_tok);
        const uint32_t loc_row =
            static_cast<uint32_t>(use_hi ? (ltok - half_step_tok) : ltok) *
            h4_u;
        const uint4* const li = (use_hi ? li_out : li_in) + loc_row;
        const size_t tok_row =
            static_cast<size_t>(tok) * static_cast<size_t>(h4);
        uint4* const my_dst = out_v + tok_row;
        uint4* const po1 =
            ((rot == 0) ? peer_out1 : ((rot == 1) ? peer_out2 : peer_out3)) +
            tok_row;
        uint4* const po2 =
            ((rot == 0) ? peer_out2 : ((rot == 1) ? peer_out3 : peer_out1)) +
            tok_row;
        uint4* const po3 =
            ((rot == 0) ? peer_out3 : ((rot == 1) ? peer_out1 : peer_out2)) +
            tok_row;
        const uint2* const sh_row =
            (shared_u2 != nullptr) ? (shared_u2 + tok_row) : nullptr;
#pragma unroll 1
        for (int32_t col4 = static_cast<int32_t>(threadIdx.x); col4 < h4;
             col4 += 256) {
          const uint2* const dc = down_u2 + static_cast<size_t>(col4);
          const uint2 z = make_uint2(0u, 0u);
          const uint2 u0 =
              (r0 >= 0) ? __ldcs(dc + static_cast<size_t>(r0) * h4_u) : z;
          const uint2 u1 =
              (r1 >= 0) ? __ldcs(dc + static_cast<size_t>(r1) * h4_u) : z;
          const uint2 u2 =
              (r2 >= 0) ? __ldcs(dc + static_cast<size_t>(r2) * h4_u) : z;
          const uint2 u3 =
              (r3 >= 0) ? __ldcs(dc + static_cast<size_t>(r3) * h4_u) : z;
          const uint2 u4 =
              (r4 >= 0) ? __ldcs(dc + static_cast<size_t>(r4) * h4_u) : z;
          const uint2 u5 =
              (r5 >= 0) ? __ldcs(dc + static_cast<size_t>(r5) * h4_u) : z;
          const uint2 sh = (sh_row != nullptr) ? __ldcs(sh_row + col4) : z;
          if (prev_md != nullptr) {
            st_cg_v4_u32(prev_po1, prev_red);
            st_cg_v4_u32(prev_po2, prev_red);
            st_cg_v4_u32(prev_po3, prev_red);
            st_cs_v4_u32(prev_md, prev_red);
          }
          const uint4 a = ld_global_cv_v4_u32(li + col4);
          const uint4 b = ld_global_cv_v4_u32(li + half_u4 + col4);
          const uint4 c = ld_global_cv_v4_u32(li + 2u * half_u4 + col4);
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          moe_pipe_accum_half4(u0, s0, s1, s2, s3);
          moe_pipe_accum_half4(u1, s0, s1, s2, s3);
          moe_pipe_accum_half4(u2, s0, s1, s2, s3);
          moe_pipe_accum_half4(u3, s0, s1, s2, s3);
          moe_pipe_accum_half4(u4, s0, s1, s2, s3);
          moe_pipe_accum_half4(u5, s0, s1, s2, s3);
          if (sh_row != nullptr) {
            moe_pipe_accum_half4(sh, s0, s1, s2, s3);
          }
          const uint4 own_v = make_uint4(__float_as_uint(s0),
                                         __float_as_uint(s1),
                                         __float_as_uint(s2),
                                         __float_as_uint(s3));
          const uint4 v0 = (self == 0) ? own_v : a;
          const uint4 v1 = (self == 1) ? own_v : ((self == 0) ? a : b);
          const uint4 v2 = (self == 2) ? own_v : ((self <= 1) ? b : c);
          const uint4 v3 = (self == 3) ? own_v : c;
          prev_red = ll_ar_sum4<false>(v0, v1, v2, v3);
          prev_po1 = po1 + col4;
          prev_po2 = po2 + col4;
          prev_po3 = po3 + col4;
          prev_md = my_dst + col4;
        }
        __syncthreads();
      }
      if (prev_md != nullptr) {
        st_cg_v4_u32(prev_po1, prev_red);
        st_cg_v4_u32(prev_po2, prev_red);
        st_cg_v4_u32(prev_po3, prev_red);
        st_cs_v4_u32(prev_md, prev_red);
      }
    }
  }

  p2p_block_barrier<4>(tbl, tbl->gather_flags[gen & 1u], self, 4, gen);
  p2p_commit_generation(tbl, gen);
}

}  // namespace

}  // namespace onecat::comm

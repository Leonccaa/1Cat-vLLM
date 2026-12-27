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

// Pipelined 4-GPU NVLink RS+AG FP16 for large prefill tensors (>= 2 MiB,
// count%32==0): peer-staggered push, unrolled symmetric FP32 reduce, and
// Phase 3(prev) overlapped inside Phase 1(cur). Zero lmem, <= 80 regs.
__global__ __launch_bounds__(256, 3) void p2p_allreduce_rs_ag_fp16_pipe4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* src_v,
    uint4* dst_v, size_t total_per_rank, size_t step_u4, int self) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3, rot = static_cast<int>(blockIdx.x) % 3;
  const int qp1 = (rot == 0) ? p1 : ((rot == 1) ? p2 : p3), qp2 = (rot == 0) ? p2 : ((rot == 1) ? p3 : p1), qp3 = (rot == 0) ? p3 : ((rot == 1) ? p1 : p2);
  auto slot_of = [](int src, int dst) { return (src < dst) ? src : (src - 1); };
  uint32_t gen = ld_global_cv_u32(tbl->local_gen);
  size_t prev_off = 0, prev_len = 0;

  for (size_t base = 0; base < total_per_rank; base += step_u4) {
    ++gen;
    const uint32_t slot = gen & 1u, prev_slot = slot ^ 1u;
    const size_t cur_len = (total_per_rank - base < step_u4) ? (total_per_rank - base) : step_u4;
    {
      uint4 *const b1 = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp1]) + static_cast<size_t>(slot_of(self, qp1)) * step_u4,
            *const b2 = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp2]) + static_cast<size_t>(slot_of(self, qp2)) * step_u4,
            *const b3 = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp3]) + static_cast<size_t>(slot_of(self, qp3)) * step_u4;
      const uint4 *const s1 = src_v + static_cast<size_t>(qp1) * total_per_rank + base,
                  *const s2 = src_v + static_cast<size_t>(qp2) * total_per_rank + base,
                  *const s3 = src_v + static_cast<size_t>(qp3) * total_per_rank + base;
      if (prev_len > 0) {
        const uint4* const lo = reinterpret_cast<const uint4*>(tbl->stage_out[prev_slot][self]);
        const uint4 *const o1 = lo + static_cast<size_t>(slot_of(p1, self)) * step_u4,
                    *const o2 = lo + static_cast<size_t>(slot_of(p2, self)) * step_u4,
                    *const o3 = lo + static_cast<size_t>(slot_of(p3, self)) * step_u4;
        uint4 *const d1 = dst_v + static_cast<size_t>(p1) * total_per_rank + prev_off,
              *const d2 = dst_v + static_cast<size_t>(p2) * total_per_rank + prev_off,
              *const d3 = dst_v + static_cast<size_t>(p3) * total_per_rank + prev_off;
        const size_t max_l = (cur_len > prev_len) ? cur_len : prev_len;
        for (size_t k = tid; k < max_l; k += stride) {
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
        for (size_t k = tid; k < cur_len; k += stride) {
          const uint4 a1 = __ldcs(s1 + k), a2 = __ldcs(s2 + k), a3 = __ldcs(s3 + k);
          st_cg_v4_u32(b1 + k, a1); st_cg_v4_u32(b2 + k, a2); st_cg_v4_u32(b3 + k, a3);
        }
      }
    }
    p2p_block_barrier<4>(tbl, tbl->ready_flags[slot], self, 4, gen);
    {
      const uint4* const li = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const uint4* const my_s = src_v + static_cast<size_t>(self) * total_per_rank + base;
      const uint4 *const r0 = (self == 0) ? my_s : (li + static_cast<size_t>(slot_of(0, self)) * step_u4),
                  *const r1 = (self == 1) ? my_s : (li + static_cast<size_t>(slot_of(1, self)) * step_u4),
                  *const r2 = (self == 2) ? my_s : (li + static_cast<size_t>(slot_of(2, self)) * step_u4),
                  *const r3 = (self == 3) ? my_s : (li + static_cast<size_t>(slot_of(3, self)) * step_u4);
      uint4 *const po1 = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp1]) + static_cast<size_t>(slot_of(self, qp1)) * step_u4,
            *const po2 = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp2]) + static_cast<size_t>(slot_of(self, qp2)) * step_u4,
            *const po3 = reinterpret_cast<uint4*>(tbl->stage_out[slot][qp3]) + static_cast<size_t>(slot_of(self, qp3)) * step_u4;
      uint4* const my_d = dst_v + static_cast<size_t>(self) * total_per_rank + base;
      for (size_t k = tid; k < cur_len; k += stride) {
        const uint4 v0 = (self == 0) ? __ldcs(r0 + k) : ld_global_cv_v4_u32(r0 + k);
        const uint4 v1 = (self == 1) ? __ldcs(r1 + k) : ld_global_cv_v4_u32(r1 + k);
        const uint4 v2 = (self == 2) ? __ldcs(r2 + k) : ld_global_cv_v4_u32(r2 + k);
        const uint4 v3 = (self == 3) ? __ldcs(r3 + k) : ld_global_cv_v4_u32(r3 + k);
        const uint4 out_v = ll_ar_sum4<true>(v0, v1, v2, v3);
        st_cg_v4_u32(po1 + k, out_v); st_cg_v4_u32(po2 + k, out_v); st_cg_v4_u32(po3 + k, out_v);
        my_d[k] = out_v;
      }
    }
    p2p_block_barrier<4>(tbl, tbl->gather_flags[slot], self, 4, gen);
    prev_off = base; prev_len = cur_len;
  }
  if (prev_len > 0) {
    const uint4* const lo = reinterpret_cast<const uint4*>(tbl->stage_out[gen & 1u][self]);
    const uint4 *const o1 = lo + static_cast<size_t>(slot_of(p1, self)) * step_u4,
                *const o2 = lo + static_cast<size_t>(slot_of(p2, self)) * step_u4,
                *const o3 = lo + static_cast<size_t>(slot_of(p3, self)) * step_u4;
    uint4 *const d1 = dst_v + static_cast<size_t>(p1) * total_per_rank + prev_off,
          *const d2 = dst_v + static_cast<size_t>(p2) * total_per_rank + prev_off,
          *const d3 = dst_v + static_cast<size_t>(p3) * total_per_rank + prev_off;
    for (size_t k = tid; k < prev_len; k += stride) {
      const uint4 u1 = ld_global_cv_v4_u32(o1 + k), u2 = ld_global_cv_v4_u32(o2 + k), u3 = ld_global_cv_v4_u32(o3 + k);
      d1[k] = u1; d2[k] = u2; d3[k] = u3;
    }
  }
  p2p_commit_generation(tbl, gen);
}

}  // namespace

}  // namespace onecat::comm

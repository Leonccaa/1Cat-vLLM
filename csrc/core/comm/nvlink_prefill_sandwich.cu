// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM — L1 sequence-parallel all-reduce + sandwich RMSNorm of long
// prompts (SM70).
//
// The step of nvlink_sandwich_norm.cu (sum over the ranks, post norm, residual
// add, next pre norm) for prompts that do not fit its mailboxes. Every rank
// does the work of its own rows only, and nothing is staged:
//   1. it pulls the peers' partial sums of its rows out of their hidden
//      buffers;
//   2. it norms them, adds its rows of the residual and norms again;
//   3. it stores the finished rows into the hidden buffers of all ranks. No
//      one else reads or writes these rows of a peer's buffer: the peer has no
//      use for its partial sums of them.
// So a launch waits twice, whatever its size: for the peers to begin (their
// partial sums are complete then) and for their last rows to arrive.
//
// A single NVLink carries 21 GB/s of loads or of stores a direction, less when
// both are mixed. Each block therefore first pulls and sums all of its rows,
// into the rank's own buffer, and then finishes them.
//
// The bits are those of onecat_comm_all_reduce, onecat_rms_norm_fp16 and
// onecat_fused_add_rms_norm_fp16 one after the other: the ranks are added in
// rank order, the squares in the order of kernels/norm_quant/rmsnorm.cu.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.

#include <algorithm>

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

constexpr int32_t kPrefillSandwichThreads = 256;
constexpr int32_t kPrefillSandwichBlocksPerSm = 2;
constexpr int32_t kPrefillSandwichMaxVecs = 1024;  // hidden_size <= 8192

// Sum of the 8 squares from the first to the last, as rmsnorm.cu adds them.
static __device__ __forceinline__ float sum_sq_in_order_u4(uint4 h) {
  const float2 f0 = __half22float2(u32_to_half2(h.x));
  const float2 f1 = __half22float2(u32_to_half2(h.y));
  const float2 f2 = __half22float2(u32_to_half2(h.z));
  const float2 f3 = __half22float2(u32_to_half2(h.w));
  float s = fmaf(f0.x, f0.x, f0.y * f0.y);
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  return fmaf(f3.y, f3.y, s);
}

static __device__ __forceinline__ void wait_for_peer(const P2PDevTable* tbl,
                                                     const uint32_t* flag,
                                                     uint32_t gen) {
  for (uint32_t misses = 0u;
       static_cast<int32_t>(ld_acquire_sys_u32(flag) - gen) < 0;) {
    spin_miss(tbl, misses);
  }
}

// `h0` .. `h3` are the hidden buffers of ranks 0 .. 3 at this rank's first row
// (h2 and h3 are null on two ranks), `own` the one of this rank.
template <int WORLD_SIZE>
__global__
__launch_bounds__(kPrefillSandwichThreads, kPrefillSandwichBlocksPerSm)
void p2p_prefill_sandwich_norm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, uint4* h0, uint4* h1, uint4* h2,
    uint4* h3, uint4* own, uint4* __restrict__ residual,
    const uint4* __restrict__ post_w, const uint4* __restrict__ next_w,
    int32_t rows, int32_t hidden_size, float post_eps, float next_eps,
    float post_bias, float next_bias, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  __shared__ uint4 s_row[kPrefillSandwichMaxVecs];
  __shared__ float s_sum1[32];
  __shared__ float s_sum2[32];
  constexpr int kT = kPrefillSandwichThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const int vecs = hidden_size >> 3;
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  // A peer that has begun has finished the kernels that wrote its partial sums.
  if (tid < WORLD_SIZE && tid != self) {
    if (blockIdx.x == 0) {
      st_release_sys_u32(&tbl->ready_flags[slot][tid][self], gen);
    }
    wait_for_peer(tbl, &tbl->ready_flags[slot][self][tid], gen);
  }
  __syncthreads();

  const int stride = static_cast<int>(gridDim.x);
  const int first = static_cast<int>(blockIdx.x);
  const int last =
      first < rows ? first + (rows - 1 - first) / stride * stride : -1;

  // All sums of this block. The last one stays in shared memory.
  for (int row = first; row <= last; row += stride) {
    const size_t row_u4 = static_cast<size_t>(row) * static_cast<size_t>(vecs);
    for (int i = tid; i < vecs; i += kT) {
      const uint4 v0 = ld_global_cv_v4_u32(h0 + row_u4 + i);
      const uint4 v1 = ld_global_cv_v4_u32(h1 + row_u4 + i);
      uint4 sum;
      if constexpr (WORLD_SIZE == 2) {
        sum = ll_ar_sum2<true>(v0, v1);
      } else {
        const uint4 v2 = ld_global_cv_v4_u32(h2 + row_u4 + i);
        const uint4 v3 = ld_global_cv_v4_u32(h3 + row_u4 + i);
        sum = ll_ar_sum4<true>(v0, v1, v2, v3);
      }
      if (row == last) {
        s_row[i] = sum;
      } else {
        st_cs_v4_u32(own + row_u4 + i, sum);
      }
    }
  }
  __syncthreads();

  for (int row = last; row >= 0; row -= stride) {
    const size_t row_u4 = static_cast<size_t>(row) * static_cast<size_t>(vecs);
    float sum_sq = 0.0f;
    for (int i = tid; i < vecs; i += kT) {
      if (row != last) s_row[i] = ld_global_cv_v4_u32(own + row_u4 + i);
      sum_sq += sum_sq_in_order_u4(s_row[i]);
    }
    const float post_rms =
        rsqrtf(fast_block_reduce_sum(sum_sq, s_sum1) /
                   static_cast<float>(hidden_size) + post_eps);

    sum_sq = 0.0f;
    for (int i = tid; i < vecs; i += kT) {
      const uint4 update =
          norm_scale_u4(s_row[i], __ldg(post_w + i), post_rms, post_bias);
      const uint4 r = ll_ar_sum2<true>(update, residual[row_u4 + i]);
      residual[row_u4 + i] = r;
      s_row[i] = r;
      sum_sq += sum_sq_in_order_u4(r);
    }
    const float next_rms =
        rsqrtf(fast_block_reduce_sum(sum_sq, s_sum2) /
                   static_cast<float>(hidden_size) + next_eps);

    for (int i = tid; i < vecs; i += kT) {
      const uint4 out =
          norm_scale_u4(s_row[i], __ldg(next_w + i), next_rms, next_bias);
      st_cs_v4_u32(h0 + row_u4 + i, out);
      st_cs_v4_u32(h1 + row_u4 + i, out);
      if constexpr (WORLD_SIZE == 4) {
        st_cs_v4_u32(h2 + row_u4 + i, out);
        st_cs_v4_u32(h3 + row_u4 + i, out);
      }
    }
    __syncthreads();
  }

  // The last block to end tells the peers that all of this rank's rows are in
  // their buffers, and waits until theirs are in its own. One thread's fence
  // covers its block's writes, see p2p_block_barrier.
  __syncthreads();
  if (tid == 0) __threadfence_system();
  if (tid == 0 && atomicAdd(tbl->done_counter, 1u) == gridDim.x - 1u) {
    __threadfence_system();
    *tbl->done_counter = 0u;
    for (int s = 1; s < WORLD_SIZE; ++s) {
      const int p = (self + s) & (WORLD_SIZE - 1);
      st_release_sys_u32(&tbl->gather_flags[slot][p][self], gen);
    }
    for (int s = 1; s < WORLD_SIZE; ++s) {
      const int p = (self + s) & (WORLD_SIZE - 1);
      wait_for_peer(tbl, &tbl->gather_flags[slot][self][p], gen);
    }
    *tbl->local_gen = gen;
    __threadfence();
  }
}

}  // namespace

void preload_comm_prefill_sandwich_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr,
                                p2p_prefill_sandwich_norm_fp16_kernel<2>);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr,
                                p2p_prefill_sandwich_norm_fp16_kernel<4>);
  }
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_prefill_sandwich_norm_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc,
    OnecatStream stream) {
  if (!comm || !desc || !desc->hidden_inout || !desc->residual_inout ||
      !desc->post_norm_weight || !desc->next_norm_weight ||
      desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_sandwich_norm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->has_nvlink_p2p) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_sandwich_norm_fp16: requires full-mesh NVLink "
        "P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(desc->hidden_inout) |
                             reinterpret_cast<uintptr_t>(desc->residual_inout) |
                             reinterpret_cast<uintptr_t>(desc->post_norm_weight) |
                             reinterpret_cast<uintptr_t>(desc->next_norm_weight);
  if ((W != 2 && W != 4) || desc->recv_only || desc->k16_output != nullptr ||
      (desc->hidden_size & 7) != 0 ||
      (desc->hidden_size >> 3) > onecat::comm::kPrefillSandwichMaxVecs ||
      (ptr_bits & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_sandwich_norm_fp16: unsupported shape/alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_sandwich_norm_fp16: unsupported during CUDA "
        "graph capture");
    return ONECAT_ERR_UNSUPPORTED;
  }

  // Exchanged at every call: a rank cannot know whether a peer's buffer is
  // still the one it had when this rank's was last seen.
  const void* unused0[onecat::comm::kMaxP2PRanks] = {};
  void* hidden[onecat::comm::kMaxP2PRanks] = {};
  void* unused2[onecat::comm::kMaxP2PRanks] = {};
  if (!onecat::comm::p2p_exchange_3ptrs(
          comm, desc->hidden_inout, desc->hidden_inout, desc->hidden_inout,
          unused0, hidden, unused2)) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_sandwich_norm_fp16: no peer buffers");
    return ONECAT_ERR_INTERNAL;
  }

  int32_t sms = 0;
  if (const OnecatStatus st = onecat::comm::query_onecat_stream_sm_count(
          comm->device_id, stream, &sms);
      st != ONECAT_OK) {
    return st;
  }
  const int32_t self = comm->rank;
  const int32_t per_rank = (desc->num_tokens + W - 1) / W;
  const int32_t first = std::min(self * per_rank, desc->num_tokens);
  const int32_t rows = std::min(per_rank, desc->num_tokens - first);
  const size_t off = static_cast<size_t>(first) *
                     static_cast<size_t>(desc->hidden_size >> 3);
  uint4* h[4] = {};
  for (int32_t r = 0; r < W; ++r) h[r] = static_cast<uint4*>(hidden[r]) + off;
  const int32_t blocks = std::max<int32_t>(
      1, std::min<int32_t>(
             rows, onecat::comm::kPrefillSandwichBlocksPerSm * std::max(sms, 1)));
#define LAUNCH_PREFILL_SANDWICH(WS)                                            \
  onecat::comm::p2p_prefill_sandwich_norm_fp16_kernel<WS>                      \
      <<<blocks, onecat::comm::kPrefillSandwichThreads, 0, cu_stream>>>(       \
          g.dev_tables[self], h[0], h[1], h[2], h[3], h[self],                 \
          static_cast<uint4*>(desc->residual_inout) + off,                     \
          static_cast<const uint4*>(desc->post_norm_weight),                   \
          static_cast<const uint4*>(desc->next_norm_weight), rows,             \
          desc->hidden_size, desc->post_eps, desc->next_eps,                   \
          desc->post_gemma_style ? 1.0f : 0.0f,                                \
          desc->next_gemma_style ? 1.0f : 0.0f, self)
  if (W == 4) {
    LAUNCH_PREFILL_SANDWICH(4);
  } else {
    LAUNCH_PREFILL_SANDWICH(2);
  }
#undef LAUNCH_PREFILL_SANDWICH
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

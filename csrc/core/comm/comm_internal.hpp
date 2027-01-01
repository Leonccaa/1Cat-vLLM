// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Internal L1 Comm header shared by nvlink_comm.cu &
// nccl_comm.cpp.
#ifndef ONECAT_COMM_INTERNAL_HPP
#define ONECAT_COMM_INTERNAL_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

#include "onecat/comm.h"
#include "runtime/internal.hpp"

namespace onecat::comm {

inline constexpr int32_t kMaxP2PRanks = 8;

enum class CommBackend : int32_t {
  SINGLE_GPU = 0,
  LOCAL_P2P = 1,
  NCCL = 2,
};

struct P2PGroup;
struct AsyncAllReduceState;

inline size_t dtype_element_bytes(OnecatDtype dtype) noexcept {
  switch (dtype) {
    case ONECAT_DTYPE_FP16:
    case ONECAT_DTYPE_BF16:
      return 2;
    case ONECAT_DTYPE_FP32:
    case ONECAT_DTYPE_INT32:
      return 4;
    case ONECAT_DTYPE_FP8_E4M3:
    case ONECAT_DTYPE_FP8_E5M2:
    case ONECAT_DTYPE_INT8:
    case ONECAT_DTYPE_UINT8:
      return 1;
    case ONECAT_DTYPE_INT64:
      return 8;
    default:
      return 0;
  }
}

// Local P2P backend entry points (implemented in nvlink_comm.cu).
OnecatStatus p2p_all_reduce(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t count, OnecatDtype dtype,
                            OnecatStream stream);

// Transport-agnostic async copy-engine AllReduce (comm_async.cu).
OnecatStatus p2p_sandwich_norm_begin(OnecatComm comm,
                                     const OnecatCommSandwichNormDesc* desc,
                                     void* residual_out, OnecatStream stream,
                                     uint64_t* out_token);
OnecatStatus p2p_sandwich_norm_finish(OnecatComm comm, uint64_t token,
                                      OnecatStream stream);
OnecatStatus p2p_all_reduce_begin(OnecatComm comm, const void* send_buf,
                                  void* recv_buf, size_t count,
                                  OnecatDtype dtype, OnecatStream stream,
                                  uint64_t* out_token);
OnecatStatus p2p_all_reduce_end(OnecatComm comm, uint64_t token,
                                OnecatStream stream);
void p2p_async_ar_abort(P2PGroup& g) noexcept;
void p2p_async_ar_destroy(P2PGroup& g) noexcept;
void preload_comm_async_module(int world_size);
void preload_comm_wide_res_module(int world_size);

// Copy path of PCIe local groups (nvlink_copy_allreduce.cu); runs with the rank's device current.
// Sets `*take` when `p2p_all_reduce` hands this call to host-mapped or peer-DMA copy engines.
OnecatStatus p2p_copy_path_route(OnecatComm comm, size_t bytes,
                                 OnecatStream stream, bool* take);
OnecatStatus p2p_all_reduce_host_copy(OnecatComm comm, const void* send_buf,
                                      void* recv_buf, size_t count,
                                      OnecatDtype dtype, OnecatStream stream);
OnecatStatus p2p_all_reduce_peer_dma(OnecatComm comm, const void* send_buf,
                                     void* recv_buf, size_t count,
                                     OnecatDtype dtype, OnecatStream stream);

// Pure-C++ host L3-cache AVX2/F16C reduction (pcie_host_reduce.cpp), bit-exact to rs_ag_order.cuh.
// Writes the reduced stripe to `num_outputs` NUMA-local output buffers (1 on single-socket hosts,
// 2+ on multi-socket NUMA hosts so every GPU pulls H2D 100% locally with zero cross-UPI H2D).
void host_reduce_chunk_fp16(const uint16_t* const* inputs, uint16_t* const* outputs,
                            int32_t num_outputs, int32_t world_size, size_t stripe_begin,
                            size_t stripe_count, size_t global_elem_base,
                            size_t rank0_seeded);
void host_reduce_chunk_fp32(const float* const* inputs, float* const* outputs,
                            int32_t num_outputs, int32_t world_size, size_t stripe_begin,
                            size_t stripe_count, size_t global_elem_base,
                            size_t rank0_seeded);

// CUDA-Graph-safe shared-host-RAM RS+Norm+AG for host-mapped PCIe TP4/TP8 (pcie_fused_norm.cu).
OnecatStatus launch_pcie_host_rs_norm_ag_fp16(
    OnecatComm comm, void* hidden_inout, void* residual_inout,
    const void* norm_weight, float eps, bool gemma_style, int32_t num_tokens,
    int32_t hidden_size, OnecatStream stream);
void preload_comm_pcie_norm_module(int world_size);

OnecatStatus p2p_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                           int32_t root_rank, OnecatStream stream);

OnecatStatus p2p_all_gather(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t send_count,
                            OnecatDtype dtype, OnecatStream stream);

OnecatStatus p2p_all_to_all(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t slice_count,
                            OnecatDtype dtype, OnecatStream stream);

OnecatStatus p2p_pair_exchange(OnecatComm comm, const void* send_buf,
                               void* recv_buf, void* self_dst, size_t nbytes,
                               int32_t peer_rank, OnecatStream stream);

OnecatStatus p2p_send(OnecatComm comm, const void* buf, size_t nbytes,
                      int32_t peer_rank, OnecatStream stream);

OnecatStatus p2p_recv(OnecatComm comm, void* buf, size_t nbytes,
                      int32_t peer_rank, OnecatStream stream);

OnecatStatus p2p_all_reduce_rms_norm_fp16(OnecatComm comm, void* hidden_inout,
                                          void* residual_inout,
                                          const void* norm_weight, float eps,
                                          bool gemma_style, int32_t num_tokens,
                                          int32_t hidden_size,
                                          OnecatStream stream);

OnecatStatus p2p_barrier(OnecatComm comm, OnecatStream stream);
// Sets the abort word of the comm's group: the spin-waits of its ranks trap.
OnecatStatus p2p_abort(OnecatComm comm);
// Empties the rank's part of the cache of `p2p_exchange_3ptrs_cached`.
void p2p_forget_buffers(OnecatComm comm);

// Standalone zero-spill SM70 residual-add + RMSNorm FP16 kernel (used for
// world_size == 1, large-batch fused fallback, and NCCL backend).
OnecatStatus launch_rms_norm_residual_fp16(
    int32_t device_id, void* hidden_inout, void* residual_inout,
    const void* norm_weight, float eps, bool gemma_style, int32_t num_tokens,
    int32_t hidden_size, OnecatStream stream);

// NCCL backend teardown (implemented in nccl_comm.cpp).
void nccl_destroy_handle(void* nccl_comm_ptr, int32_t device_id,
                         void* barrier_buf);

// Internal L1->L2 accessor for P2P-LL top1x mailbox buffers (not part of public C ABI).
OnecatStatus p2p_ll_get_top1_bufs(void* handle, void* out_bufs);

// SM count visible to `stream` on `device_id` (Green Context share or device total).
OnecatStatus query_onecat_stream_sm_count(int32_t device_id,
                                          OnecatStream stream,
                                          int32_t* out_sms);

// Internal L1->L2 helper: exchanges 3 device pointers across all local full-mesh
// NVLink P2P ranks via the group's host barrier.
bool p2p_exchange_3ptrs(OnecatComm comm, const void* p0, void* p1, void* p2,
                        const void* out_p0[kMaxP2PRanks],
                        void* out_p1[kMaxP2PRanks],
                        void* out_p2[kMaxP2PRanks]);

// CUDA-Graph-safe cached variant: looks up `(p0, p1)` in the per-rank P2PGroup
// cache and derives `out_p2[r] = out_p1[r] + (p2 - p1)` with zero host barrier.
// When `allow_barrier` is true and the pair is uncached, exchanges & caches it.
bool p2p_exchange_3ptrs_cached(OnecatComm comm, const void* p0, void* p1,
                               void* p2, bool allow_barrier,
                               const void* out_p0[kMaxP2PRanks],
                               void* out_p1[kMaxP2PRanks],
                               void* out_p2[kMaxP2PRanks]);

}  // namespace onecat::comm

struct OnecatCommImpl {
  onecat::comm::CommBackend backend = onecat::comm::CommBackend::SINGLE_GPU;
  OnecatCommTransport transport = ONECAT_COMM_TRANSPORT_SINGLE_GPU;
  int32_t rank = 0;
  int32_t world_size = 1;
  int32_t device_id = 0;
  bool has_nvlink_p2p = false;

  // Owned for LOCAL_P2P backend (shared across all ranks in the group).
  std::shared_ptr<onecat::comm::P2PGroup> p2p_group;

  // Owned for NCCL backend (opaque ncclComm_t loaded via dlopen).
  void* nccl_comm = nullptr;
  void* nccl_barrier_buf = nullptr;

  ~OnecatCommImpl() {
    if (backend == onecat::comm::CommBackend::NCCL) {
      onecat::comm::nccl_destroy_handle(nccl_comm, device_id, nccl_barrier_buf);
      nccl_comm = nullptr;
      nccl_barrier_buf = nullptr;
    }
  }
};

#endif  // ONECAT_COMM_INTERNAL_HPP

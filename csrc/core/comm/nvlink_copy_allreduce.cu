// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L1 host-mapped PCIe AllReduce on the copy engines (SM70).
#include "comm/nvlink_comm_common.cuh"
#include "comm/rs_ag_order.cuh"

namespace onecat::comm {

namespace {

// Smallest all-reduce the copy path takes. Measured with bench_copy_allreduce (A B B A) on two
// host-mapped PCIe pairs, 2 x Tesla V100 and 2 x Quadro RTX 8000: from 1 MiB on the copy path was
// faster than the kernels on both pairs in FP16 and FP32; below it the V100 pair was even or
// slower, the RTX pair already faster from 512 KiB. One limit for every card, so that no size gets
// slower on either pair. Other links (other PCIe widths, other cards) are unmeasured; groups with
// peer access or NVLink never take the copy path.
constexpr size_t kCopyPathMinBytes = 1u << 20;
// Every call the copy path takes is one that the RS+AG kernels serve, whose summation order it
// follows (rs_ag_order.cuh).
static_assert(rs_ag_serves(kCopyPathMinBytes / sizeof(float)),
              "the copy path takes only calls in the RS+AG range");
// A chunk is ceil16(ceil(total / kChunks)) bytes, at most total / kChunks + 16, so the last chunk
// starts below `total` once total / kChunks > 16 * (kChunks - 1): no chunk is empty.
static_assert(kCopyPathMinBytes / CopyPath::kChunks > 16u * (CopyPath::kChunks - 1u),
              "every chunk of a call the copy path takes is non-empty");

// Sums the stacked copies in rank order in FP32 and rounds once, in the order of the RS+AG kernels
// (rs_ag_order.cuh): the first `rank0_seeded` elements start from rank 0's value, the others from
// +0.0f.
__global__ void copy_path_reduce_fp16_kernel(const __half* __restrict__ stacked,
                                             __half* __restrict__ dst, size_t count,
                                             size_t rank0_seeded, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    int r = 0;
    if (i < rank0_seeded) {
      acc = __half2float(stacked[i]);
      r = 1;
    }
    for (; r < world_size; ++r) acc += __half2float(stacked[static_cast<size_t>(r) * count + i]);
    dst[i] = __float2half_rn(acc);
  }
}

__global__ void copy_path_reduce_fp32_kernel(const float* __restrict__ stacked,
                                             float* __restrict__ dst, size_t count,
                                             size_t rank0_seeded, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    int r = 0;
    if (i < rank0_seeded) {
      acc = stacked[i];
      r = 1;
    }
    for (; r < world_size; ++r) acc += stacked[static_cast<size_t>(r) * count + i];
    dst[i] = acc;
  }
}

// First failure of one rank's call. The copy path goes on to the next rendezvous after a failure
// instead of returning at once, so the status is carried rather than returned.
struct CallStatus {
  OnecatStatus st = ONECAT_OK;

  bool ok() const { return st == ONECAT_OK; }

  bool cuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    (void)cudaGetLastError();
    st = err == cudaErrorMemoryAllocation ? ONECAT_ERR_OOM : ONECAT_ERR_CUDA;
    detail::set_last_error("p2p_all_reduce copy path: %s: %s", what, cudaGetErrorString(err));
    return false;
  }
};

// The slot of `issuing` for rank `self`: the one it owns, else the first free one, else null.
CopyPath::Slot* find_slot(CopyPath& cp, int32_t self, cudaStream_t issuing) {
  for (int32_t st = 0; st < CopyPath::kMaxStreams; ++st) {
    CopyPath::Slot& s = cp.slot[st][self];
    if (s.issuing == issuing || s.issuing == nullptr) {
      s.issuing = issuing;
      return &s;
    }
  }
  return nullptr;
}

// Creates the streams and events of `me` at its first call, all or none: after a failure the slot
// has none, so its next call creates them again. Runs before the first rendezvous, so the peers,
// which read these events only behind it, never see them half made.
bool create_handles(CopyPath::Slot& me, CallStatus& status) {
  if (me.handles.d2h != nullptr) return true;
  CopyPath::Handles made;
  bool ok =
      status.cuda(cudaStreamCreateWithFlags(&made.d2h, cudaStreamNonBlocking), "stream") &&
      status.cuda(cudaStreamCreateWithFlags(&made.h2d, cudaStreamNonBlocking), "stream") &&
      status.cuda(cudaEventCreateWithFlags(&made.in_ev, cudaEventDisableTiming), "event") &&
      status.cuda(cudaEventCreateWithFlags(&made.done_ev, cudaEventDisableTiming), "event");
  for (int32_t c = 0; ok && c < CopyPath::kChunks; ++c) {
    ok = status.cuda(cudaEventCreateWithFlags(&made.chunk_ev[c], cudaEventDisableTiming), "event");
  }
  if (!ok) {
    made.destroy();
    return false;
  }
  me.handles = made;
  return true;
}

// Grows the staging buffers of `me`. Runs behind the first rendezvous: `cudaFree` and
// `cudaFreeHost` wait for the rank's card and hold a driver lock meanwhile that a peer's stream
// wait for an event of this card takes; there every peer has issued all such waits of earlier
// calls (the fourth rendezvous), so the card drains without waiting for any host thread.
bool grow_buffers(CopyPath& cp, CopyPath::Slot& me, int32_t world_size, size_t total_bytes,
                  CallStatus& status) {
  const size_t stage_bytes = total_bytes * static_cast<size_t>(world_size);
  if (me.stage_bytes < stage_bytes) {
    if (me.stage != nullptr && !status.cuda(cudaFree(me.stage), "cudaFree(stage)")) return false;
    me.stage = nullptr;
    me.stage_bytes = 0;
    if (!status.cuda(cudaMalloc(&me.stage, stage_bytes), "cudaMalloc(stage)")) return false;
    me.stage_bytes = stage_bytes;
  }
  if (me.host_bytes < total_bytes) {
    // Peers read the old buffer through the copies of earlier calls; each of those copies sits in
    // front of a done event, so waiting for the last recorded done event of every slot of every
    // rank orders the free behind them (an event never recorded completes at once).
    for (int32_t st = 0; st < CopyPath::kMaxStreams; ++st) {
      for (int32_t p = 0; p < world_size; ++p) {
        const cudaEvent_t ev = cp.slot[st][p].handles.done_ev;
        if (ev != nullptr && !status.cuda(cudaEventSynchronize(ev), "cudaEventSynchronize")) {
          return false;
        }
      }
    }
    if (me.host != nullptr && !status.cuda(cudaFreeHost(me.host), "cudaFreeHost")) return false;
    me.host = nullptr;
    me.host_bytes = 0;
    if (!status.cuda(cudaHostAlloc(&me.host, total_bytes, cudaHostAllocPortable),
                     "cudaHostAlloc")) {
      return false;
    }
    me.host_bytes = total_bytes;
  }
  return true;
}

size_t chunk_bytes_of(size_t total_bytes) {
  return ((total_bytes + CopyPath::kChunks - 1) / CopyPath::kChunks + 15) / 16 * 16;
}

// Sums the stacked copies of `me` into `recv_buf` on `stream`, behind its waits for the peers.
void launch_sum(const CopyPath::Slot& me, const void* send_buf, void* recv_buf, size_t count,
                OnecatDtype dtype, int32_t world_size, cudaStream_t stream, CallStatus& status) {
  const int32_t blocks = choose_ar_blocks(count, 4);
  const size_t seeded = rs_ag_rank0_seeded(dtype, count, rs_ag_vectorised(send_buf, recv_buf));
  if (dtype == ONECAT_DTYPE_FP16) {
    copy_path_reduce_fp16_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        static_cast<const __half*>(me.stage), static_cast<__half*>(recv_buf), count, seeded,
        world_size);
  } else {
    copy_path_reduce_fp32_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        static_cast<const float*>(me.stage), static_cast<float*>(recv_buf), count, seeded,
        world_size);
  }
  (void)status.cuda(cudaGetLastError(), "summing kernel");
}

}  // namespace

OnecatStatus p2p_copy_path_route(OnecatComm comm, size_t bytes, OnecatStream stream, bool* take) {
  *take = false;
  const auto& g = *comm->p2p_group;
  if (!g.copy_path.enabled[comm->rank] || bytes < kCopyPathMinBytes) return ONECAT_OK;
  // A capture keeps the kernels: the copy path allocates and meets the peers on the host.
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  ONECAT_CUDA_CHECK(cudaStreamIsCapturing(detail::unwrap_stream(stream), &capture));
  *take = capture == cudaStreamCaptureStatusNone;
  return ONECAT_OK;
}

// The input goes device -> pinned host in chunks on the slot's d2h stream; the h2d stream copies
// each chunk of every peer to the device as soon as that peer recorded it, so both directions of
// the link run at once and the SMs stay free. Four rendezvous per call; every rank arrives at each
// of them even after a failure of its own, so all ranks return an error together:
//   1. every rank has its slot with streams and events and has issued all waits of its previous
//      call: buffers may grow;
//   2. every rank's chunks are queued and its slot is published;
//   3. every rank has queued the copies of the peers' chunks and recorded its done event;
//   4. every rank has issued its stream waits for the peers' done events and its summing kernel
//      behind them. No rank leaves before that, so no stream wait for an event of a peer's card
//      can meet a peer that went on into a call that holds its card's driver lock while waiting
//      for that card.
OnecatStatus p2p_all_reduce_host_copy(OnecatComm comm, const void* send_buf, void* recv_buf,
                                      size_t count, OnecatDtype dtype, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  CopyPath& cp = g.copy_path;
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const size_t total_bytes = count * dtype_element_bytes(dtype);
  const size_t chunk_bytes = chunk_bytes_of(total_bytes);
  const cudaStream_t cu_stream = detail::unwrap_stream(stream);

  CallStatus status;
  CopyPath::Slot* me = nullptr;
  if (cu_stream == nullptr) {
    // Slots are keyed by their issuing stream, and the default stream's handle marks a free slot.
    // Refused here, before the first rendezvous, so the peers learn of it there.
    status.st = ONECAT_ERR_UNSUPPORTED;
    detail::set_last_error(
        "p2p_all_reduce copy path: needs an explicit stream, not the default stream");
  } else if (cp.failed[self]) {
    status.st = ONECAT_ERR_COMM;
    detail::set_last_error(
        "p2p_all_reduce copy path: an earlier copy-path all-reduce of this group failed; switch "
        "the copy path off to use the kernels");
  } else {
    me = find_slot(cp, self, cu_stream);
    if (me == nullptr) {
      status.st = ONECAT_ERR_UNSUPPORTED;
      detail::set_last_error("p2p_all_reduce copy path: more than %d issuing streams on rank %d",
                             static_cast<int>(CopyPath::kMaxStreams), static_cast<int>(self));
    } else {
      (void)create_handles(*me, status);
    }
  }
  int32_t failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  // Set once peers may have queued copies that read this rank's host buffer. A failure agreed
  // before that leaves only copies on this rank's own streams, which later calls on the same
  // streams follow, so the group stays usable.
  bool peers_may_read = false;

  if (failed_rank < 0) {
    const CopyPath::Handles& own = me->handles;
    bool ok = grow_buffers(cp, *me, W, total_bytes, status) &&
              status.cuda(cudaEventRecord(own.in_ev, cu_stream), "cudaEventRecord(in)") &&
              status.cuda(cudaStreamWaitEvent(own.d2h, own.in_ev, 0), "wait(in)") &&
              status.cuda(cudaStreamWaitEvent(own.h2d, own.in_ev, 0), "wait(in)");
    for (int32_t c = 0; ok && c < CopyPath::kChunks; ++c) {
      const size_t off = static_cast<size_t>(c) * chunk_bytes;
      const size_t len = std::min(chunk_bytes, total_bytes - off);
      ok = status.cuda(cudaMemcpyAsync(static_cast<uint8_t*>(me->host) + off,
                                       static_cast<const uint8_t*>(send_buf) + off, len,
                                       cudaMemcpyDeviceToHost, own.d2h),
                       "cudaMemcpyAsync(d2h)") &&
           status.cuda(cudaEventRecord(own.chunk_ev[c], own.d2h), "cudaEventRecord(chunk)");
    }
    cp.published[self] = me;
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank < 0) {
    peers_may_read = true;
    const CopyPath::Handles& own = me->handles;
    uint8_t* stage = static_cast<uint8_t*>(me->stage);
    bool ok = status.cuda(cudaMemcpyAsync(stage + static_cast<size_t>(self) * total_bytes,
                                          send_buf, total_bytes, cudaMemcpyDeviceToDevice,
                                          own.h2d),
                          "cudaMemcpyAsync(own)");
    for (int32_t c = 0; ok && c < CopyPath::kChunks; ++c) {
      const size_t off = static_cast<size_t>(c) * chunk_bytes;
      const size_t len = std::min(chunk_bytes, total_bytes - off);
      for (int32_t p = 0; ok && p < W; ++p) {
        if (p == self) continue;
        const CopyPath::Slot& peer = *cp.published[p];
        ok = status.cuda(cudaStreamWaitEvent(own.h2d, peer.handles.chunk_ev[c], 0),
                         "wait(chunk)") &&
             status.cuda(cudaMemcpyAsync(stage + static_cast<size_t>(p) * total_bytes + off,
                                         static_cast<const uint8_t*>(peer.host) + off, len,
                                         cudaMemcpyHostToDevice, own.h2d),
                         "cudaMemcpyAsync(h2d)");
      }
    }
    if (ok) (void)status.cuda(cudaEventRecord(own.done_ev, own.h2d), "cudaEventRecord(done)");
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank < 0) {
    // The issuing stream continues once every rank has copied what it needs, so the host buffers
    // of this call are free again for the next call on this slot.
    bool ok = true;
    for (int32_t p = 0; ok && p < W; ++p) {
      ok = status.cuda(cudaStreamWaitEvent(cu_stream, cp.published[p]->handles.done_ev, 0),
                       "wait(done)");
    }
    if (ok) launch_sum(*me, send_buf, recv_buf, count, dtype, W, cu_stream, status);
    failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  }
  if (failed_rank >= 0) {
    // Peers' copies of this call may still read the host buffer that the next call would write.
    if (peers_may_read) cp.failed[self] = true;
    if (status.ok()) {
      detail::set_last_error("p2p_all_reduce copy path: rank %d of the group failed",
                             static_cast<int>(failed_rank));
      return ONECAT_ERR_COMM;
    }
    return status.st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_set_copy_path(OnecatComm comm, bool enabled) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_set_copy_path: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P || !comm->p2p_group->host_mapped) {
    onecat::detail::set_last_error(
        "onecat_comm_set_copy_path: rank %d is not in a host-mapped local group (peer access, "
        "NVLink, NCCL or one GPU), so it has no copy path",
        static_cast<int>(comm->rank));
    return ONECAT_ERR_UNSUPPORTED;
  }
  comm->p2p_group->copy_path.enabled[comm->rank] = enabled;
  return ONECAT_OK;
}

}  // extern "C"

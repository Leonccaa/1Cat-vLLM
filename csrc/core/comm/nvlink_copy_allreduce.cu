// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L1 Unified Copy-Engine AllReduce for PCIe Local Groups (SM70/SM86).
// - PCIE_HOST_MAPPED: 4-slot L3/DDIO ring pipelined D2H -> multi-threaded host AVX2/F16C reduce
//   -> full-duplex H2D (1x D2H + 1x H2D = information-theoretic PCIe minimum, 0 B GPU VRAM).
// - PCIE_DIRECT_P2P: 2-slot pipelined cudaMemcpyPeerAsync RS+AG over existing stage_in (0 B extra VRAM).
// Both paths are bit-exact to rs_ag_order.cuh and preserve 0 B local-memory spill (lmem == 0).
#include "comm/nvlink_comm_common.cuh"
#include "comm/rs_ag_order.cuh"

#include <cctype>
#include <cstdio>

#if defined(__linux__)
#include <sched.h>
#endif

namespace onecat::comm {

namespace {

// Smallest all-reduce routed to the copy engines (1 MiB; well inside the RS+AG range so both
// paths follow rs_ag_order.cuh bit-for-bit).
constexpr size_t kCopyPathMinBytes = 1u << 20;
static_assert(rs_ag_serves(kCopyPathMinBytes / sizeof(float)),
              "copy path takes only calls in the RS+AG range");

// Chooses a 32-byte-aligned chunk size in [256 KiB, 512 KiB] so 1-4 MiB gets low-overhead
// overlap while 8-64+ MiB stays strictly inside the CPU L3/DDIO cache working set.
inline size_t choose_host_chunk_bytes(size_t total_bytes) noexcept {
  return (total_bytes <= (4u << 20)) ? (256u << 10) : CopyPath::kMaxChunkBytes;
}

#if defined(__linux__)
// Queries the OS NUMA node of CUDA device `dev_id` from sysfs (-1 if unavailable).
int32_t query_gpu_numa_node(int32_t dev_id) noexcept {
  char bdf[32] = {};
  if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev_id) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  for (char* p = bdf; *p; ++p) *p = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
  char path[96] = {};
  std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bdf);
  FILE* fp = std::fopen(path, "r");
  if (!fp) return -1;
  int node = -1;
  if (std::fscanf(fp, "%d", &node) != 1) node = -1;
  std::fclose(fp);
  return node >= 0 ? node : -1;
}

// Finds one online, affinity-allowed CPU ID belonging to `numa_node` (-1 if unavailable).
int32_t first_cpu_of_numa_node(int32_t numa_node) noexcept {
  if (numa_node < 0) return -1;
  char path[96] = {};
  std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", numa_node);
  FILE* fp = std::fopen(path, "r");
  if (!fp) return -1;
  char buf[512] = {};
  if (!std::fgets(buf, sizeof(buf), fp)) {
    std::fclose(fp);
    return -1;
  }
  std::fclose(fp);
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool has_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
  const char* p = buf;
  while (*p != '\0') {
    while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') ++p;
    if (*p == '\0') break;
    int a = 0, b = 0, consumed = 0;
    if (std::sscanf(p, "%d-%d%n", &a, &b, &consumed) == 2 && consumed > 0) {
      for (int c = a; c <= b && c < CPU_SETSIZE; ++c) {
        if (c >= 0 && (!has_allowed || CPU_ISSET(c, &allowed))) return c;
      }
      p += consumed;
    } else if (std::sscanf(p, "%d%n", &a, &consumed) == 1 && consumed > 0) {
      if (a >= 0 && a < CPU_SETSIZE && (!has_allowed || CPU_ISSET(a, &allowed))) return a;
      p += consumed;
    } else {
      break;
    }
  }
  return -1;
}

// Allocates a pinned portable host buffer whose physical pages are first-touched on `numa_node`
// so every PCIe D2H/H2D DMA stays 100% local to the GPU's own root complex (zero UPI traffic!).
cudaError_t alloc_pinned_on_numa(void** out, size_t bytes, int32_t dev_id,
                                 int32_t numa_node) noexcept {
  const int32_t cpu = first_cpu_of_numa_node(numa_node);
  if (cpu < 0) {
    const cudaError_t err = cudaHostAlloc(out, bytes, cudaHostAllocPortable);
    if (err == cudaSuccess) std::memset(*out, 0, bytes);
    return err;
  }
  cudaError_t alloc_err = cudaSuccess;
  void* ptr = nullptr;
  std::thread helper([&]() {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
    (void)cudaSetDevice(dev_id);
    alloc_err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable);
    if (alloc_err == cudaSuccess && ptr != nullptr) {
      std::memset(ptr, 0, bytes);
    }
  });
  helper.join();
  if (alloc_err == cudaSuccess) *out = ptr;
  return alloc_err;
}
#else
int32_t query_gpu_numa_node(int32_t) noexcept { return -1; }
cudaError_t alloc_pinned_on_numa(void** out, size_t bytes, int32_t, int32_t) noexcept {
  const cudaError_t err = cudaHostAlloc(out, bytes, cudaHostAllocPortable);
  if (err == cudaSuccess) std::memset(*out, 0, bytes);
  return err;
}
#endif

// Local shard reduction for PCIE_DIRECT_P2P peer-DMA RS+AG: sums own input slice + (W-1) peer
// slices landed in stage_in[slot][self] in exact rs_ag_order.cuh rank 0..W-1 FP32 order.
__global__ void peer_dma_reduce_slice_fp16_kernel(const __half* __restrict__ self_src,
                                                  const __half* __restrict__ peer_stage,
                                                  __half* __restrict__ dst, size_t slice_elems,
                                                  size_t stage_stride_elems, size_t global_base,
                                                  size_t rank0_seeded, int self, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < slice_elems; i += stride) {
    float acc = 0.0f;
    int r = 0;
    if (global_base + i < rank0_seeded) {
      const __half v0 = (self == 0) ? self_src[i] : peer_stage[i];
      acc = __half2float(v0);
      r = 1;
    }
    for (; r < world_size; ++r) {
      const __half vr =
          (r == self) ? self_src[i] : peer_stage[static_cast<size_t>(r) * stage_stride_elems + i];
      acc += __half2float(vr);
    }
    dst[i] = __float2half_rn(acc);
  }
}

__global__ void peer_dma_reduce_slice_fp32_kernel(const float* __restrict__ self_src,
                                                  const float* __restrict__ peer_stage,
                                                  float* __restrict__ dst, size_t slice_elems,
                                                  size_t stage_stride_elems, size_t global_base,
                                                  size_t rank0_seeded, int self, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < slice_elems; i += stride) {
    float acc = 0.0f;
    int r = 0;
    if (global_base + i < rank0_seeded) {
      acc = (self == 0) ? self_src[i] : peer_stage[i];
      r = 1;
    }
    for (; r < world_size; ++r) {
      acc +=
          (r == self) ? self_src[i] : peer_stage[static_cast<size_t>(r) * stage_stride_elems + i];
    }
    dst[i] = acc;
  }
}

struct CallStatus {
  OnecatStatus st = ONECAT_OK;

  bool ok() const noexcept { return st == ONECAT_OK; }

  bool cuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    (void)cudaGetLastError();
    st = (err == cudaErrorMemoryAllocation) ? ONECAT_ERR_OOM : ONECAT_ERR_CUDA;
    detail::set_last_error("p2p_all_reduce copy path: %s: %s", what, cudaGetErrorString(err));
    return false;
  }
};

CopyPath::Slot* find_slot(CopyPath& cp, int32_t self, cudaStream_t issuing) noexcept {
  for (int32_t st = 0; st < CopyPath::kMaxStreams; ++st) {
    CopyPath::Slot& s = cp.slot[st][self];
    if (s.issuing == issuing || s.issuing == nullptr) {
      s.issuing = issuing;
      return &s;
    }
  }
  return nullptr;
}

bool create_handles(CopyPath::Slot& me, CallStatus& status) {
  if (me.handles.d2h != nullptr) return true;
  CopyPath::Handles made;
  bool ok =
      status.cuda(cudaStreamCreateWithFlags(&made.d2h, cudaStreamNonBlocking), "stream") &&
      status.cuda(cudaStreamCreateWithFlags(&made.h2d, cudaStreamNonBlocking), "stream") &&
      status.cuda(cudaEventCreateWithFlags(&made.in_ev, cudaEventDisableTiming), "event") &&
      status.cuda(cudaEventCreateWithFlags(&made.done_ev, cudaEventDisableTiming), "event");
  for (int32_t s = 0; ok && s < CopyPath::kRingSlots; ++s) {
    ok = status.cuda(cudaEventCreateWithFlags(&made.chunk_d2h_ev[s], cudaEventDisableTiming),
                     "event") &&
         status.cuda(cudaEventCreateWithFlags(&made.chunk_h2d_ev[s], cudaEventDisableTiming),
                     "event");
  }
  if (!ok) {
    made.destroy();
    return false;
  }
  me.handles = made;
  return true;
}

bool ensure_host_ring(P2PGroup& g, CopyPath& cp, CopyPath::Slot& me, int32_t self,
                      CallStatus& status) {
  const int32_t dev_id = g.device_ids[self];
  const int32_t my_numa = query_gpu_numa_node(dev_id);
  if (me.host_in == nullptr) {
    if (!status.cuda(alloc_pinned_on_numa(&me.host_in, CopyPath::kRingBytes, dev_id, my_numa),
                     "cudaHostAlloc(host_in)")) {
      return false;
    }
  }
  if (self == 0 && cp.num_numa_slots == 0) {
    int32_t unique_nodes[CopyPath::kMaxNumaNodes] = {-1, -1, -1, -1};
    int32_t unique_devs[CopyPath::kMaxNumaNodes] = {0, 0, 0, 0};
    int32_t n_unique = 0;
    for (int32_t r = 0; r < g.world_size; ++r) {
      const int32_t rn = query_gpu_numa_node(g.device_ids[r]);
      int32_t slot_idx = -1;
      for (int32_t u = 0; u < n_unique; ++u) {
        if (unique_nodes[u] == rn) {
          slot_idx = u;
          break;
        }
      }
      if (slot_idx < 0) {
        if (n_unique < CopyPath::kMaxNumaNodes) {
          slot_idx = n_unique++;
          unique_nodes[slot_idx] = rn;
          unique_devs[slot_idx] = g.device_ids[r];
        } else {
          slot_idx = 0;
        }
      }
      cp.rank_numa_slot[r] = slot_idx;
    }
    for (int32_t u = 0; u < n_unique; ++u) {
      cp.numa_os_node[u] = unique_nodes[u];
      if (cp.host_out[u] == nullptr &&
          !status.cuda(alloc_pinned_on_numa(&cp.host_out[u], CopyPath::kRingBytes, unique_devs[u],
                                            unique_nodes[u]),
                       "cudaHostAlloc(host_out)")) {
        for (int32_t k = 0; k < u; ++k) {
          if (cp.host_out[k] != nullptr) {
            (void)cudaFreeHost(cp.host_out[k]);
            cp.host_out[k] = nullptr;
          }
        }
        return false;
      }
    }
    cp.num_numa_slots = n_unique;
  }
  return true;
}

// Low-latency abort-aware wait on an event owned strictly by the calling rank's own device.
bool wait_own_event(cudaEvent_t ev, const CopyPath& cp, const uint32_t* abort_word,
                    CallStatus& status) {
  uint32_t spins = 0;
  for (;;) {
    const cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess) return true;
    if (q != cudaErrorNotReady) return status.cuda(q, "cudaEventQuery");
    if (cp.barrier.aborted_fast.load(std::memory_order_acquire) ||
        (abort_word != nullptr && __atomic_load_n(abort_word, __ATOMIC_RELAXED) != 0u)) {
      status.st = ONECAT_ERR_COMM;
      detail::set_last_error("p2p_all_reduce copy path: TP group aborted while waiting for DMA");
      return false;
    }
    if (++spins < 2048u) {
#if defined(__x86_64__) || defined(_M_X64)
      asm volatile("pause" ::: "memory");
#endif
    } else {
      std::this_thread::yield();
    }
  }
}

OnecatStatus validate_and_claim_slot(CopyPath& cp, int32_t W, int32_t self, cudaStream_t cu_stream,
                                     CopyPath::Slot*& out_me, CallStatus& status) {
  out_me = nullptr;
  if (cu_stream == nullptr) {
    status.st = ONECAT_ERR_UNSUPPORTED;
    detail::set_last_error(
        "p2p_all_reduce copy path: needs an explicit stream, not the default stream");
  } else if (cp.failed[self]) {
    status.st = ONECAT_ERR_COMM;
    detail::set_last_error(
        "p2p_all_reduce copy path: an earlier copy-path all-reduce of this group failed; switch "
        "the copy path off to use the kernels");
  } else {
    out_me = find_slot(cp, self, cu_stream);
    if (out_me == nullptr) {
      status.st = ONECAT_ERR_UNSUPPORTED;
      detail::set_last_error("p2p_all_reduce copy path: more than %d issuing streams on rank %d",
                             static_cast<int>(CopyPath::kMaxStreams), static_cast<int>(self));
    } else {
      (void)create_handles(*out_me, status);
    }
  }
  const int32_t failed_rank = cp.barrier.arrive_and_agree(W, self, status.ok());
  if (failed_rank >= 0) {
    if (status.ok()) {
      detail::set_last_error("p2p_all_reduce copy path: rank %d of the group failed",
                             static_cast<int>(failed_rank));
      return ONECAT_ERR_COMM;
    }
    return status.st;
  }
  return ONECAT_OK;
}

}  // namespace

OnecatStatus p2p_copy_path_route(OnecatComm comm, size_t bytes, OnecatStream stream, bool* take) {
  *take = false;
  const auto& g = *comm->p2p_group;
  const bool pcie_local = g.host_mapped || (g.all_p2p && !comm->has_nvlink_p2p);
  if (!pcie_local || !g.copy_path.enabled[comm->rank] || bytes < kCopyPathMinBytes) {
    return ONECAT_OK;
  }
  // CUDA Graph capture stays on the GPU kernels (copy path coordinates ranks on the host).
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  ONECAT_CUDA_CHECK(cudaStreamIsCapturing(detail::unwrap_stream(stream), &capture));
  *take = (capture == cudaStreamCaptureStatusNone);
  return ONECAT_OK;
}

// Host-mapped PCIe copy path:
// 4-slot L3/DDIO ring buffer (4 MiB/rank + 4 MiB shared output, 0 B GPU VRAM).
// Each rank sends 1x total_bytes D2H in [128 KiB..1 MiB] chunks; once a chunk lands across all
// ranks, all W rank threads reduce their 1/W element stripe in parallel via AVX2/F16C directly
// inside CPU L3 cache (bit-exact to rs_ag_order.cuh), then each rank pulls 1x total_bytes H2D
// full-duplex concurrently with the next D2H chunks.
OnecatStatus p2p_all_reduce_host_copy(OnecatComm comm, const void* send_buf, void* recv_buf,
                                      size_t count, OnecatDtype dtype, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  CopyPath& cp = g.copy_path;
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const size_t elem_bytes = dtype_element_bytes(dtype);
  const size_t total_bytes = count * elem_bytes;
  const size_t chunk_bytes = choose_host_chunk_bytes(total_bytes);
  const size_t num_chunks = (total_bytes + chunk_bytes - 1u) / chunk_bytes;
  const size_t rank0_seeded = rs_ag_rank0_seeded(dtype, count, rs_ag_vectorised(send_buf, recv_buf));
  const cudaStream_t cu_stream = detail::unwrap_stream(stream);

  CallStatus status;
  CopyPath::Slot* me = nullptr;
  const OnecatStatus claim_st = validate_and_claim_slot(cp, W, self, cu_stream, me, status);
  if (claim_st != ONECAT_OK) return claim_st;

  const CopyPath::Handles& own = me->handles;
  bool setup_ok =
      ensure_host_ring(g, cp, *me, self, status) &&
      status.cuda(cudaEventRecord(own.in_ev, cu_stream), "cudaEventRecord(in)") &&
      status.cuda(cudaStreamWaitEvent(own.d2h, own.in_ev, 0), "wait(in)") &&
      status.cuda(cudaStreamWaitEvent(own.h2d, own.in_ev, 0), "wait(in)");
  cp.published[self] = me;

  // Pre-fill up to kRingSlots initial D2H chunks before entering the steady-state pipeline.
  const size_t prefill = std::min<size_t>(num_chunks, static_cast<size_t>(CopyPath::kRingSlots));
  for (size_t c = 0; setup_ok && c < prefill; ++c) {
    const size_t off = c * chunk_bytes;
    const size_t len = std::min(chunk_bytes, total_bytes - off);
    uint8_t* dst = static_cast<uint8_t*>(me->host_in) + c * CopyPath::kMaxChunkBytes;
    setup_ok =
        status.cuda(cudaMemcpyAsync(dst, static_cast<const uint8_t*>(send_buf) + off, len,
                                    cudaMemcpyDeviceToHost, own.d2h),
                    "cudaMemcpyAsync(d2h)") &&
        status.cuda(cudaEventRecord(own.chunk_d2h_ev[c], own.d2h), "cudaEventRecord(d2h)");
  }
  int32_t failed_rank = cp.chunk_bar.arrive_and_agree(W, self, status.ok(), cp.barrier.aborted_fast);
  if (failed_rank >= 0) {
    if (status.ok()) {
      detail::set_last_error("p2p_all_reduce copy path: rank %d of the group failed",
                             static_cast<int>(failed_rank));
      return ONECAT_ERR_COMM;
    }
    return status.st;
  }

  // Steady-state pipelined chunk loop: zero mutex locks, zero cross-GPU CUDA calls, 100% NUMA-local
  // D2H & H2D DMA across all sockets!
  const bool peers_may_read = true;
  const uint8_t* host_in_bases[kMaxP2PRanks] = {};
  for (int32_t p = 0; p < W; ++p) {
    host_in_bases[p] = static_cast<const uint8_t*>(cp.published[p]->host_in);
  }
  const int32_t num_outs = cp.num_numa_slots;
  uint8_t* host_out_bases[CopyPath::kMaxNumaNodes] = {};
  for (int32_t o = 0; o < num_outs; ++o) {
    host_out_bases[o] = static_cast<uint8_t*>(cp.host_out[o]);
  }
  uint8_t* const my_host_out = host_out_bases[cp.rank_numa_slot[self]];

  bool prev_enq_ok = true;
  for (size_t c = 0; c < num_chunks; ++c) {
    const int32_t rs = static_cast<int32_t>(c % static_cast<size_t>(CopyPath::kRingSlots));
    const size_t ring_off = static_cast<size_t>(rs) * CopyPath::kMaxChunkBytes;
    const size_t off = c * chunk_bytes;
    const size_t len = std::min(chunk_bytes, total_bytes - off);
    const size_t chunk_elems = len / elem_bytes;
    const size_t global_elem_base = off / elem_bytes;

    // Wait for own chunk c D2H + own previous H2D reading host_out[rs].
    bool step_ok = prev_enq_ok && wait_own_event(own.chunk_d2h_ev[rs], cp, g.abort_word, status);
    if (step_ok && cp.last_h2d_live[self][rs]) {
      step_ok = wait_own_event(cp.last_h2d_ev[self][rs], cp, g.abort_word, status);
      cp.last_h2d_live[self][rs] = false;
    }
    failed_rank = cp.chunk_bar.arrive_and_agree(W, self, step_ok, cp.barrier.aborted_fast);
    if (failed_rank >= 0) break;

    // Partition chunk elements into W 8-element-aligned stripes; rank `self` reduces its stripe
    // in CPU L3 cache using AVX2+F16C and mirrors directly to every NUMA socket's host_out.
    const size_t vec8 = chunk_elems / 8u;
    const size_t s_begin = ((vec8 * static_cast<size_t>(self)) / static_cast<size_t>(W)) * 8u;
    const size_t s_end = (self + 1 == W)
                             ? chunk_elems
                             : (((vec8 * static_cast<size_t>(self + 1)) / static_cast<size_t>(W)) *
                                8u);
    if (dtype == ONECAT_DTYPE_FP16) {
      const uint16_t* in_ptrs[kMaxP2PRanks] = {};
      uint16_t* out_ptrs[CopyPath::kMaxNumaNodes] = {};
      for (int32_t p = 0; p < W; ++p) {
        in_ptrs[p] = reinterpret_cast<const uint16_t*>(host_in_bases[p] + ring_off);
      }
      for (int32_t o = 0; o < num_outs; ++o) {
        out_ptrs[o] = reinterpret_cast<uint16_t*>(host_out_bases[o] + ring_off);
      }
      host_reduce_chunk_fp16(in_ptrs, out_ptrs, num_outs, W, s_begin, s_end - s_begin,
                             global_elem_base, rank0_seeded);
    } else {
      const float* in_ptrs[kMaxP2PRanks] = {};
      float* out_ptrs[CopyPath::kMaxNumaNodes] = {};
      for (int32_t p = 0; p < W; ++p) {
        in_ptrs[p] = reinterpret_cast<const float*>(host_in_bases[p] + ring_off);
      }
      for (int32_t o = 0; o < num_outs; ++o) {
        out_ptrs[o] = reinterpret_cast<float*>(host_out_bases[o] + ring_off);
      }
      host_reduce_chunk_fp32(in_ptrs, out_ptrs, num_outs, W, s_begin, s_end - s_begin,
                             global_elem_base, rank0_seeded);
    }

    // Barrier B: all W stripes are written to all NUMA host_out[rs], and all W ranks are done
    // reading host_in[*][rs] (safe to enqueue both local-NUMA H2D and next D2H).
    failed_rank = cp.chunk_bar.arrive_and_agree(W, self, true, cp.barrier.aborted_fast);
    if (failed_rank >= 0) break;

    bool enq_ok =
        status.cuda(cudaMemcpyAsync(static_cast<uint8_t*>(recv_buf) + off,
                                    my_host_out + ring_off, len, cudaMemcpyHostToDevice, own.h2d),
                    "cudaMemcpyAsync(h2d)") &&
        status.cuda(cudaEventRecord(own.chunk_h2d_ev[rs], own.h2d), "cudaEventRecord(h2d)");
    if (enq_ok) {
      cp.last_h2d_ev[self][rs] = own.chunk_h2d_ev[rs];
      cp.last_h2d_live[self][rs] = true;
    }
    const size_t next_c = c + static_cast<size_t>(CopyPath::kRingSlots);
    if (enq_ok && next_c < num_chunks) {
      const size_t next_off = next_c * chunk_bytes;
      const size_t next_len = std::min(chunk_bytes, total_bytes - next_off);
      enq_ok =
          status.cuda(cudaMemcpyAsync(static_cast<uint8_t*>(me->host_in) + ring_off,
                                      static_cast<const uint8_t*>(send_buf) + next_off, next_len,
                                      cudaMemcpyDeviceToHost, own.d2h),
                      "cudaMemcpyAsync(d2h_next)") &&
          status.cuda(cudaEventRecord(own.chunk_d2h_ev[rs], own.d2h), "cudaEventRecord(d2h_next)");
    }
    prev_enq_ok = enq_ok;
  }

  if (failed_rank < 0) {
    const bool fin_ok =
        prev_enq_ok &&
        status.cuda(cudaEventRecord(own.done_ev, own.h2d), "cudaEventRecord(done)") &&
        status.cuda(cudaStreamWaitEvent(cu_stream, own.done_ev, 0), "wait(done)");
    failed_rank = cp.chunk_bar.arrive_and_agree(W, self, fin_ok, cp.barrier.aborted_fast);
  }
  if (failed_rank >= 0) {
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

// Direct PCIe P2P (`PIX`/`PXB`) copy path:
// 2-slot pipelined cudaMemcpyPeerAsync Reduce-Scatter + local GPU shard sum + cudaMemcpyPeerAsync
// All-Gather reusing the group's existing double-buffered stage_in[0..1] (0 B extra VRAM!).
OnecatStatus p2p_all_reduce_peer_dma(OnecatComm comm, const void* send_buf, void* recv_buf,
                                     size_t count, OnecatDtype dtype, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  CopyPath& cp = g.copy_path;
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const size_t elem_bytes = dtype_element_bytes(dtype);
  const size_t rank0_seeded = rs_ag_rank0_seeded(dtype, count, rs_ag_vectorised(send_buf, recv_buf));
  const cudaStream_t cu_stream = detail::unwrap_stream(stream);

  CallStatus status;
  CopyPath::Slot* me = nullptr;
  const OnecatStatus claim_st = validate_and_claim_slot(cp, W, self, cu_stream, me, status);
  if (claim_st != ONECAT_OK) return claim_st;

  // Each double-buffered stage_in[slot][p] holds W slices of up to slice_cap_elems elements.
  const size_t max_chunk_elems = std::min<size_t>(
      kStageSlotBytes / elem_bytes, (4u << 20) / elem_bytes);
  const size_t stage_stride_elems = (kStageSlotBytes / elem_bytes) / static_cast<size_t>(W);
  const size_t num_chunks = (count + max_chunk_elems - 1u) / max_chunk_elems;

  const CopyPath::Handles& own = me->handles;
  bool ok =
      status.cuda(cudaEventRecord(own.in_ev, cu_stream), "cudaEventRecord(in)") &&
      status.cuda(cudaStreamWaitEvent(own.d2h, own.in_ev, 0), "wait(in)") &&
      status.cuda(cudaStreamWaitEvent(own.h2d, own.in_ev, 0), "wait(in)");
  cp.published[self] = me;
  cp.peer_recv_buf[self] = recv_buf;
  int32_t failed_rank = cp.barrier.arrive_and_agree(W, self, ok);
  if (failed_rank >= 0) {
    if (status.ok()) {
      detail::set_last_error("p2p_all_reduce copy path: rank %d of the group failed",
                             static_cast<int>(failed_rank));
      return ONECAT_ERR_COMM;
    }
    return status.st;
  }

  for (size_t c = 0; c < num_chunks; ++c) {
    const int32_t s = static_cast<int32_t>(c & 1u);
    const size_t c_base = c * max_chunk_elems;
    const size_t c_elems = std::min(max_chunk_elems, count - c_base);

    // Prevent overwriting stage_in[s][peer] while either a preceding collective on peer's
    // issuing stream (c < 2) or a prior Peer-DMA chunk/stream (last_peer_red_ev / c - 2)
    // is still reading or writing stage_in[s][peer].
    for (int32_t p = 0; ok && p < W; ++p) {
      if (p == self) continue;
      if (c < 2u) {
        ok = status.cuda(cudaStreamWaitEvent(own.d2h, cp.published[p]->handles.in_ev, 0),
                         "wait(peer_in)");
        if (ok && cp.last_peer_red_live[p][s]) {
          ok = status.cuda(cudaStreamWaitEvent(own.d2h, cp.last_peer_red_ev[p][s], 0),
                           "wait(last_peer_red)");
        }
      } else {
        ok = status.cuda(
            cudaStreamWaitEvent(own.d2h, cp.published[p]->handles.chunk_h2d_ev[s], 0),
            "wait(prev_red)");
      }
    }

    // Phase 1: Push each peer's owned slice via cudaMemcpyPeerAsync on own.d2h.
    for (int32_t step = 1; ok && step < W; ++step) {
      const int32_t p = (self + step) % W;
      const size_t sb = (c_elems * static_cast<size_t>(p)) / static_cast<size_t>(W);
      const size_t se = (c_elems * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
      if (se > sb) {
        const uint8_t* src = static_cast<const uint8_t*>(send_buf) + (c_base + sb) * elem_bytes;
        uint8_t* dst = static_cast<uint8_t*>(g.stage_in[s][p]) +
                       static_cast<size_t>(self) * stage_stride_elems * elem_bytes;
        ok = status.cuda(cudaMemcpyPeerAsync(dst, g.device_ids[p], src, comm->device_id,
                                             (se - sb) * elem_bytes, own.d2h),
                         "cudaMemcpyPeerAsync(rs)");
      }
    }
    if (ok) {
      ok = status.cuda(cudaEventRecord(own.chunk_d2h_ev[s], own.d2h), "cudaEventRecord(rs)");
    }
    failed_rank = cp.barrier.arrive_and_agree(W, self, ok);
    if (failed_rank >= 0) break;

    // Phase 2: Wait for all peers' RS copies into our stage_in[s][self], reduce our own slice
    // into recv_buf, then broadcast our reduced slice directly into every peer's recv_buf!
    for (int32_t p = 0; ok && p < W; ++p) {
      if (p == self) continue;
      ok = status.cuda(cudaStreamWaitEvent(own.h2d, cp.published[p]->handles.chunk_d2h_ev[s], 0),
                       "wait(rs)");
    }
    const size_t my_sb = (c_elems * static_cast<size_t>(self)) / static_cast<size_t>(W);
    const size_t my_se = (c_elems * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
    const size_t my_cnt = my_se - my_sb;
    if (ok && my_cnt > 0u) {
      const int32_t blocks = choose_ar_blocks(my_cnt, 4);
      if (dtype == ONECAT_DTYPE_FP16) {
        peer_dma_reduce_slice_fp16_kernel<<<blocks, kThreadsPerBlock, 0, own.h2d>>>(
            static_cast<const __half*>(send_buf) + c_base + my_sb,
            static_cast<const __half*>(g.stage_in[s][self]),
            static_cast<__half*>(recv_buf) + c_base + my_sb, my_cnt, stage_stride_elems,
            c_base + my_sb, rank0_seeded, self, W);
      } else {
        peer_dma_reduce_slice_fp32_kernel<<<blocks, kThreadsPerBlock, 0, own.h2d>>>(
            static_cast<const float*>(send_buf) + c_base + my_sb,
            static_cast<const float*>(g.stage_in[s][self]),
            static_cast<float*>(recv_buf) + c_base + my_sb, my_cnt, stage_stride_elems,
            c_base + my_sb, rank0_seeded, self, W);
      }
      ok = status.cuda(cudaGetLastError(), "peer_dma_reduce_slice");
    }
    // Record chunk_h2d_ev[s] immediately after the local sum finishes reading stage_in[s][self].
    if (ok) {
      ok = status.cuda(cudaEventRecord(own.chunk_h2d_ev[s], own.h2d), "cudaEventRecord(red)");
      if (ok) {
        cp.last_peer_red_ev[self][s] = own.chunk_h2d_ev[s];
        cp.last_peer_red_live[self][s] = true;
      }
    }
    // Phase 3: Peer-DMA AllGather our reduced slice into every peer's recv_buf (in-place safe:
    // every peer's RS already finished reading my_sb..my_se before chunk_d2h_ev[s] fired!).
    for (int32_t step = 1; ok && step < W && my_cnt > 0u; ++step) {
      const int32_t p = (self + step) % W;
      const uint8_t* src = static_cast<const uint8_t*>(recv_buf) + (c_base + my_sb) * elem_bytes;
      uint8_t* dst =
          static_cast<uint8_t*>(cp.peer_recv_buf[p]) + (c_base + my_sb) * elem_bytes;
      ok = status.cuda(cudaMemcpyPeerAsync(dst, g.device_ids[p], src, comm->device_id,
                                           my_cnt * elem_bytes, own.h2d),
                       "cudaMemcpyPeerAsync(ag)");
    }
    failed_rank = cp.barrier.arrive_and_agree(W, self, ok);
    if (failed_rank >= 0) break;
  }

  if (failed_rank < 0) {
    ok = status.cuda(cudaEventRecord(own.done_ev, own.h2d), "cudaEventRecord(done)");
    failed_rank = cp.barrier.arrive_and_agree(W, self, ok);
  }
  if (failed_rank < 0) {
    for (int32_t p = 0; ok && p < W; ++p) {
      ok = status.cuda(cudaStreamWaitEvent(cu_stream, cp.published[p]->handles.done_ev, 0),
                       "wait(done)");
    }
    failed_rank = cp.barrier.arrive_and_agree(W, self, ok);
  }
  if (failed_rank >= 0) {
    cp.failed[self] = true;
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
  const bool pcie_local =
      comm->backend == onecat::comm::CommBackend::LOCAL_P2P && comm->p2p_group &&
      (comm->p2p_group->host_mapped ||
       (comm->p2p_group->all_p2p && !comm->has_nvlink_p2p));
  if (!pcie_local) {
    onecat::detail::set_last_error(
        "onecat_comm_set_copy_path: rank %d is not in a host-mapped or direct PCIe P2P local "
        "group (NVLink, NCCL, or single GPU)",
        static_cast<int>(comm->rank));
    return ONECAT_ERR_UNSUPPORTED;
  }
  comm->p2p_group->copy_path.enabled[comm->rank] = enabled;
  return ONECAT_OK;
}

}  // extern "C"

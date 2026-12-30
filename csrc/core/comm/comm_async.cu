// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L1 Transport-Agnostic Asynchronous Copy-Engine AllReduce
// (SM70/SM75/SM80/SM86).
//
// Provides `onecat_comm_all_reduce_begin` / `onecat_comm_all_reduce_end` for
// single-stream two-part prefill compute/comm overlap across all local
// transports while preserving 100% rs_ag_order.cuh bit-exactness and 0 B extra
// GPU VRAM:
//   - NVLINK_MESH & PCIE_DIRECT_P2P: zero-SM-polling cudaMemcpyPeerAsync RS+AG
//     over existing P2PGroup::stage_in[0..1] + cudaEvent cross-device waits.
//   - PCIE_HOST_MAPPED: persistent NUMA-pinned per-rank CommWorker threads
//     running 4-slot x 512 KiB L3/DDIO-hot pinned rings D2H -> AVX2/F16C -> H2D
//     with hybrid spin-then-sleep (0% idle CPU, ~150 ns active wakeup).
//
// STRICT HYGIENE: Zero Torch / Python / getenv(). Zero local-memory spill
// (lmem == 0B).
#include "comm/nvlink_comm_common.cuh"
#include "comm/rs_ag_order.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

namespace onecat::comm {

namespace {

constexpr int32_t kAsyncSlots = 2;
constexpr int32_t kHostRingSlots = CopyPath::kRingSlots;
constexpr size_t kHostMaxChunk = CopyPath::kMaxChunkBytes;
constexpr size_t kHostRingBytes = CopyPath::kRingBytes;
constexpr uint32_t kWorkerSpinIters = 200000u;

inline int32_t peer_slot_of(int32_t src, int32_t dst) noexcept {
  return (src < dst) ? src : (src - 1);
}

inline size_t choose_async_host_chunk(size_t total_bytes) noexcept {
  return (total_bytes <= (4u << 20)) ? (256u << 10) : kHostMaxChunk;
}

#if defined(__linux__)
int32_t async_query_gpu_numa(int32_t dev_id) noexcept {
  char bdf[32] = {};
  if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev_id) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  for (char* p = bdf; *p; ++p) {
    *p = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
  }
  char path[96] = {};
  std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bdf);
  FILE* fp = std::fopen(path, "r");
  if (!fp) return -1;
  int node = -1;
  if (std::fscanf(fp, "%d", &node) != 1) node = -1;
  std::fclose(fp);
  return node >= 0 ? node : -1;
}

int parse_numa_allowed_cpus(int32_t numa_node, int* out_cpus,
                            int max_cpus) noexcept {
  if (numa_node < 0 || max_cpus <= 0) return 0;
  char path[96] = {};
  std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist",
                numa_node);
  FILE* fp = std::fopen(path, "r");
  if (!fp) return 0;
  char buf[512] = {};
  if (!std::fgets(buf, sizeof(buf), fp)) {
    std::fclose(fp);
    return 0;
  }
  std::fclose(fp);

  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool has_allowed =
      (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

  int count = 0;
  const char* p = buf;
  while (*p != '\0' && count < max_cpus) {
    while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') ++p;
    if (*p == '\0') break;
    int a = 0, b = 0, consumed = 0;
    if (std::sscanf(p, "%d-%d%n", &a, &b, &consumed) == 2 && consumed > 0) {
      for (int c = a; c <= b && c < CPU_SETSIZE && count < max_cpus; ++c) {
        if (c >= 0 && (!has_allowed || CPU_ISSET(c, &allowed))) {
          out_cpus[count++] = c;
        }
      }
      p += consumed;
    } else if (std::sscanf(p, "%d%n", &a, &consumed) == 1 && consumed > 0) {
      if (a >= 0 && a < CPU_SETSIZE &&
          (!has_allowed || CPU_ISSET(a, &allowed))) {
        out_cpus[count++] = a;
      }
      p += consumed;
    } else {
      break;
    }
  }
  return count;
}

void pin_current_thread_to_numa(int32_t numa_node) noexcept {
  int cpus[256] = {};
  const int n = parse_numa_allowed_cpus(numa_node, cpus, 256);
  if (n <= 0) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int i = 0; i < n; ++i) CPU_SET(cpus[i], &set);
  (void)sched_setaffinity(0, sizeof(set), &set);
}

// Pins a persistent CommWorker thread to a disjoint dedicated physical core on
// `numa_node` (deduplicating SMT/HT siblings and avoiding CPU 0 OS IRQs) so
// spin-barriers across workers never collide on the same core or HT sibling.
void pin_worker_to_numa_core(int32_t numa_node, int32_t local_idx,
                             int32_t local_count) noexcept {
  int cpus[256] = {};
  const int n = parse_numa_allowed_cpus(numa_node, cpus, 256);
  if (n <= 0) return;

  int phys[256] = {};
  int nphys = 0;
  for (int i = 0; i < n; ++i) {
    const int c = cpus[i];
    char spath[96] = {};
    std::snprintf(spath, sizeof(spath),
                  "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                  c);
    int primary = c;
    FILE* sfp = std::fopen(spath, "r");
    if (sfp) {
      int first = c;
      if (std::fscanf(sfp, "%d", &first) == 1 && first >= 0) primary = first;
      std::fclose(sfp);
    }
    if (primary == c) {
      phys[nphys++] = c;
    }
  }
  if (nphys < local_count) {
    pin_current_thread_to_numa(numa_node);
    return;
  }
  const int pick = phys[nphys - 1 - (local_idx % nphys)];
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(pick, &set);
  (void)sched_setaffinity(0, sizeof(set), &set);
}

cudaError_t async_alloc_pinned_numa(void** out, size_t bytes, int32_t dev_id,
                                    int32_t numa_node) noexcept {
  if (numa_node < 0) {
    const cudaError_t err = cudaHostAlloc(out, bytes, cudaHostAllocPortable);
    if (err == cudaSuccess && *out != nullptr) std::memset(*out, 0, bytes);
    return err;
  }
  cudaError_t err = cudaSuccess;
  void* ptr = nullptr;
  std::thread helper([&]() {
    pin_current_thread_to_numa(numa_node);
    (void)cudaSetDevice(dev_id);
    err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable);
    if (err == cudaSuccess && ptr != nullptr) std::memset(ptr, 0, bytes);
  });
  helper.join();
  if (err == cudaSuccess) *out = ptr;
  return err;
}
#else
int32_t async_query_gpu_numa(int32_t) noexcept { return -1; }
void pin_current_thread_to_numa(int32_t) noexcept {}
void pin_worker_to_numa_core(int32_t, int32_t, int32_t) noexcept {}
cudaError_t async_alloc_pinned_numa(void** out, size_t bytes, int32_t,
                                    int32_t) noexcept {
  const cudaError_t err = cudaHostAlloc(out, bytes, cudaHostAllocPortable);
  if (err == cudaSuccess && *out != nullptr) std::memset(*out, 0, bytes);
  return err;
}
#endif

// Vectorized local shard sum for Peer-DMA async RS+AG (exact rank 0..W-1
// order, rank0-seeded matching rs_ag_order.cuh). Zero lmem, <= 28 regs.
template <int W>
__global__ __launch_bounds__(256, 4) void async_peer_sum_fp16_vec_kernel(
    const uint4* __restrict__ r0, const uint4* __restrict__ r1,
    const uint4* __restrict__ r2, const uint4* __restrict__ r3,
    uint4* __restrict__ out, size_t n_u4) {
  static_assert(W == 2 || W == 4);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_u4; i += stride) {
    if constexpr (W == 2) {
      out[i] = ll_ar_sum2<true>(r0[i], r1[i]);
    } else {
      out[i] = ll_ar_sum4<true>(r0[i], r1[i], r2[i], r3[i]);
    }
  }
}

__global__ __launch_bounds__(256, 4) void async_peer_sum_fp16_scalar_kernel(
    const __half* __restrict__ self_src, const __half* __restrict__ peer_stage,
    __half* __restrict__ dst, size_t slice_elems, size_t stage_stride_elems,
    size_t global_base, size_t rank0_seeded, int self, int world_size) {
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
      const __half v =
          (r == self)
              ? self_src[i]
              : peer_stage[static_cast<size_t>(r < self ? r : r - 1) *
                               stage_stride_elems +
                           i];
      acc += __half2float(v);
    }
    dst[i] = __float2half_rn(acc);
  }
}

__global__ __launch_bounds__(256, 4) void async_peer_sum_fp32_kernel(
    const float* __restrict__ self_src, const float* __restrict__ peer_stage,
    float* __restrict__ dst, size_t slice_elems, size_t stage_stride_elems,
    int self, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < slice_elems; i += stride) {
    float acc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      const float v =
          (r == self)
              ? self_src[i]
              : peer_stage[static_cast<size_t>(r < self ? r : r - 1) *
                               stage_stride_elems +
                           i];
      acc += v;
    }
    dst[i] = acc;
  }
}

// Computes rank `r`'s element slice [begin, begin + len) of `count` elements.
// Aligns interior boundaries to 8 elements when `vec_fp16` is true so every
// rank's main slice is 16-byte aligned for vectorized uint4 loads/stores.
inline void async_rank_slice(size_t count, int32_t world_size, int32_t r,
                             bool vec_fp16, size_t* out_begin,
                             size_t* out_len) noexcept {
  if (vec_fp16) {
    const size_t vecs = count >> 3;
    const size_t base = vecs / static_cast<size_t>(world_size);
    const size_t rem = vecs % static_cast<size_t>(world_size);
    const size_t b =
        (static_cast<size_t>(r) * base +
         std::min<size_t>(static_cast<size_t>(r), rem)) <<
        3;
    size_t l = (base + (static_cast<size_t>(r) < rem ? 1u : 0u)) << 3;
    if (r == world_size - 1) l += (count & 7u);
    *out_begin = b;
    *out_len = l;
    return;
  }
  const size_t base = count / static_cast<size_t>(world_size);
  const size_t rem = count % static_cast<size_t>(world_size);
  *out_begin = static_cast<size_t>(r) * base +
               std::min<size_t>(static_cast<size_t>(r), rem);
  *out_len = base + (static_cast<size_t>(r) < rem ? 1u : 0u);
}

constexpr int32_t kOwnRowsThreads = 256;
constexpr int32_t kOwnRowsBlocksPerSm = 2;
constexpr int32_t kOwnRowsMaxVecs = 1024;  // hidden_size <= 8192

// The squares are added as in nvlink_prefill_sandwich.cu and rmsnorm.cu.
__device__ __forceinline__ float sum_sq_in_order(uint4 h) {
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

// The sum of a rank's own rows with the norms behind it, in place of the plain
// sum: steps 1 and 2 of p2p_prefill_sandwich_norm_fp16_kernel, with the same
// bits, on rows that are all in this card's memory. `part[r]` are rank r's
// partial sums of the own rows, `out` is where these lie in the hidden buffer.
template <int WORLD_SIZE>
__global__
__launch_bounds__(kOwnRowsThreads, kOwnRowsBlocksPerSm) void sandwich_norm_own_rows_kernel(
    const uint4* __restrict__ part0, const uint4* __restrict__ part1,
    const uint4* __restrict__ part2, const uint4* __restrict__ part3,
    uint4* out, uint4* __restrict__ residual, const uint4* __restrict__ post_w,
    const uint4* __restrict__ next_w, int32_t rows, int32_t hidden_size,
    float post_eps, float next_eps, float post_bias, float next_bias) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  __shared__ uint4 s_row[kOwnRowsMaxVecs];
  __shared__ float s_sum1[32];
  __shared__ float s_sum2[32];
  constexpr int kT = kOwnRowsThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const int vecs = hidden_size >> 3;
  const float hd = static_cast<float>(hidden_size);
  for (int32_t row = static_cast<int32_t>(blockIdx.x); row < rows;
       row += static_cast<int32_t>(gridDim.x)) {
    const size_t at = static_cast<size_t>(row) * static_cast<size_t>(vecs);
    float sum_sq = 0.0f;
    for (int i = tid; i < vecs; i += kT) {
      const uint4 v0 = ld_global_cv_v4_u32(part0 + at + i);
      const uint4 v1 = ld_global_cv_v4_u32(part1 + at + i);
      uint4 sum;
      if constexpr (WORLD_SIZE == 2) {
        sum = ll_ar_sum2<true>(v0, v1);
      } else {
        const uint4 v2 = ld_global_cv_v4_u32(part2 + at + i);
        const uint4 v3 = ld_global_cv_v4_u32(part3 + at + i);
        sum = ll_ar_sum4<true>(v0, v1, v2, v3);
      }
      s_row[i] = sum;
      sum_sq += sum_sq_in_order(sum);
    }
    const float post_rms =
        rsqrtf(fast_block_reduce_sum(sum_sq, s_sum1) / hd + post_eps);
    sum_sq = 0.0f;
    for (int i = tid; i < vecs; i += kT) {
      const uint4 update =
          norm_scale_u4(s_row[i], __ldg(post_w + i), post_rms, post_bias);
      const uint4 r = ll_ar_sum2<true>(update, residual[at + i]);
      residual[at + i] = r;
      s_row[i] = r;
      sum_sq += sum_sq_in_order(r);
    }
    const float next_rms =
        rsqrtf(fast_block_reduce_sum(sum_sq, s_sum2) / hd + next_eps);
    for (int i = tid; i < vecs; i += kT) {
      st_cs_v4_u32(out + at + i, norm_scale_u4(s_row[i], __ldg(next_w + i),
                                               next_rms, next_bias));
    }
    __syncthreads();
  }
}

}  // namespace

struct AsyncAllReduceState {
  int32_t world_size = 0;
  bool host_mode = false;
  int32_t dev_ids[kMaxP2PRanks] = {};
  std::atomic<bool> aborted{false};
  std::atomic<bool> stop{false};

  // Lazy per-rank initialization rendezvous.
  ChunkSpinBarrier init_bar;
  bool rank_ready[kMaxP2PRanks] = {};

  // ---- Mode A: Peer-DMA (NVLINK_MESH & PCIE_DIRECT_P2P, 0 B extra VRAM) ----
  cudaStream_t reduce_stream[kMaxP2PRanks] = {};
  cudaStream_t copy_stream[kMaxP2PRanks][kMaxP2PRanks] = {};
  cudaEvent_t peer_ready_ev[kAsyncSlots][kMaxP2PRanks] = {};
  cudaEvent_t scatter_ev[kAsyncSlots][kMaxP2PRanks][kMaxP2PRanks] = {};
  cudaEvent_t reduced_ev[kAsyncSlots][kMaxP2PRanks] = {};
  cudaEvent_t gather_ev[kAsyncSlots][kMaxP2PRanks][kMaxP2PRanks] = {};
  void* peer_recv_buf[kAsyncSlots][kMaxP2PRanks] = {};
  // onecat_comm_sandwich_norm_begin: what a rank has to finish of its own rows.
  struct OwnRows {
    OnecatCommSandwichNormDesc desc{};
    void* residual_out = nullptr;
    int32_t sms = 0;
    uint64_t gen = 0;  // 0: nothing
  };
  OwnRows own_rows[kAsyncSlots][kMaxP2PRanks];
  uint64_t peer_seq[kMaxP2PRanks] = {};
  uint64_t peer_ended[kMaxP2PRanks] = {};
  bool peer_slot_live[kAsyncSlots] = {};
  ChunkSpinBarrier peer_bar;

  // ---- Mode B: Host-Mapped PCIe persistent NUMA-pinned CommWorker ----
  struct HostJob {
    const void* send_buf = nullptr;
    void* recv_buf = nullptr;
    size_t count = 0;
    OnecatDtype dtype = ONECAT_DTYPE_FP16;
    uint64_t gen = 0;
  };
  struct HostWorkerRank {
    int32_t numa_node = -1;
    void* host_in = nullptr;
    cudaStream_t d2h = nullptr;
    cudaStream_t h2d = nullptr;
    cudaEvent_t ready_ev[kAsyncSlots] = {};
    cudaEvent_t done_ev[kAsyncSlots] = {};
    cudaEvent_t chunk_d2h_ev[kHostRingSlots] = {};
    cudaEvent_t chunk_h2d_ev[kHostRingSlots] = {};
    bool ring_live[kHostRingSlots] = {};
    HostJob jobs[kAsyncSlots];
    uint64_t submit_local = 0;
    uint64_t ended_local = 0;
    std::atomic<uint64_t> submit_seq{0};
    std::atomic<uint64_t> done_seq{0};
    std::atomic<int32_t> job_status[kAsyncSlots]{};
    std::atomic<bool> sleeping{false};
    std::atomic<bool> waiter_sleeping{false};
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::mutex done_mu;
    std::condition_variable done_cv;
    std::thread thread;
  };
  void* host_out = nullptr;
  HostWorkerRank hw[kMaxP2PRanks];
  ChunkSpinBarrier host_bar;
};

namespace {

// Abort-aware low-latency event wait for CommWorker so teardown/abort never hangs.
bool async_wait_event(cudaEvent_t ev, const std::atomic<bool>& aborted) noexcept {
  uint32_t spins = 0;
  for (;;) {
    const cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess) return true;
    if (q != cudaErrorNotReady) {
      (void)cudaGetLastError();
      return false;
    }
    if (aborted.load(std::memory_order_acquire)) return false;
    if (++spins < 2048u) {
#if defined(__x86_64__) || defined(_M_X64)
      asm volatile("pause" ::: "memory");
#endif
    } else {
      std::this_thread::yield();
    }
  }
}

void host_worker_main(AsyncAllReduceState* st, int32_t self) {
  auto& w = st->hw[self];
  const int32_t W = st->world_size;
  int32_t local_idx = 0;
  int32_t local_count = 0;
  for (int32_t p = 0; p < W; ++p) {
    if (st->hw[p].numa_node == w.numa_node) {
      if (p < self) ++local_idx;
      ++local_count;
    }
  }
  pin_worker_to_numa_core(w.numa_node, local_idx, local_count);
  (void)cudaSetDevice(st->dev_ids[self]);

  uint64_t cur_gen = 0;
  while (true) {
    // Hybrid spin-then-sleep: ~150 ns wakeup across consecutive layers, 0% CPU
    // when idle or during decode.
    uint32_t spins = 0;
    while (w.submit_seq.load(std::memory_order_acquire) <= cur_gen) {
      if (st->stop.load(std::memory_order_acquire)) return;
      if (spins < kWorkerSpinIters) {
        ++spins;
#if defined(__x86_64__) || defined(_M_X64)
        asm volatile("pause" ::: "memory");
#endif
      } else {
        std::unique_lock<std::mutex> lk(w.wake_mu);
        w.sleeping.store(true, std::memory_order_seq_cst);
        w.wake_cv.wait(lk, [&] {
          return w.submit_seq.load(std::memory_order_seq_cst) > cur_gen ||
                 st->stop.load(std::memory_order_acquire);
        });
        w.sleeping.store(false, std::memory_order_release);
        spins = 0;
      }
    }

    ++cur_gen;
    const uint32_t slot = static_cast<uint32_t>(cur_gen & 1u);
    const auto job = w.jobs[slot];
    const size_t elem_bytes = dtype_element_bytes(job.dtype);
    const size_t total_bytes = job.count * elem_bytes;
    const size_t chunk_bytes = choose_async_host_chunk(total_bytes);
    const size_t nchunks = (total_bytes + chunk_bytes - 1u) / chunk_bytes;
    const bool vec16 = rs_ag_vectorised(job.send_buf, job.recv_buf);
    const size_t rank0_seeded = rs_ag_rank0_seeded(job.dtype, job.count, vec16);

    bool ok = !st->aborted.load(std::memory_order_acquire);
    if (ok) {
      ok = (cudaStreamWaitEvent(w.d2h, w.ready_ev[slot], 0) == cudaSuccess);
    }

    auto queue_d2h = [&](size_t c) -> bool {
      const size_t off = c * chunk_bytes;
      const size_t sz = std::min(chunk_bytes, total_bytes - off);
      const int32_t sl = static_cast<int32_t>(c % kHostRingSlots);
      if (w.ring_live[sl]) {
        if (cudaStreamWaitEvent(w.d2h, w.chunk_h2d_ev[sl], 0) != cudaSuccess) {
          return false;
        }
      }
      auto* dst = static_cast<uint8_t*>(w.host_in) +
                  static_cast<size_t>(sl) * kHostMaxChunk;
      const auto* src = static_cast<const uint8_t*>(job.send_buf) + off;
      if (cudaMemcpyAsync(dst, src, sz, cudaMemcpyDeviceToHost, w.d2h) !=
          cudaSuccess) {
        return false;
      }
      return cudaEventRecord(w.chunk_d2h_ev[sl], w.d2h) == cudaSuccess;
    };

    const size_t prefill_c =
        std::min<size_t>(static_cast<size_t>(kHostRingSlots), nchunks);
    for (size_t c = 0; c < prefill_c && ok; ++c) {
      ok = queue_d2h(c);
    }

    OnecatStatus status = ok ? ONECAT_OK : ONECAT_ERR_CUDA;
    bool prev_enq_ok = ok;
    for (size_t c = 0; c < nchunks; ++c) {
      const int32_t sl = static_cast<int32_t>(c % kHostRingSlots);
      const size_t off = c * chunk_bytes;
      const size_t sz = std::min(chunk_bytes, total_bytes - off);
      const size_t chunk_elems = sz / elem_bytes;
      const size_t global_base = off / elem_bytes;

      bool d2h_ok = prev_enq_ok;
      if (d2h_ok) {
        d2h_ok = async_wait_event(w.chunk_d2h_ev[sl], st->aborted);
      }
      const int32_t f1 =
          st->host_bar.arrive_and_agree(W, self, d2h_ok, st->aborted);
      if (f1 >= 0 || st->aborted.load(std::memory_order_acquire)) {
        status = ONECAT_ERR_COMM;
        break;
      }

      const size_t align = (job.dtype == ONECAT_DTYPE_FP16) ? 8u : 4u;
      const size_t sb =
          (chunk_elems * static_cast<size_t>(self) / static_cast<size_t>(W)) &
          ~(align - 1u);
      const size_t se =
          (self == W - 1)
              ? chunk_elems
              : ((chunk_elems * static_cast<size_t>(self + 1) /
                  static_cast<size_t>(W)) &
                 ~(align - 1u));
      if (se > sb) {
        const size_t slot_off = static_cast<size_t>(sl) * kHostMaxChunk;
        if (job.dtype == ONECAT_DTYPE_FP16) {
          const uint16_t* ins[kMaxP2PRanks] = {};
          for (int32_t p = 0; p < W; ++p) {
            ins[p] = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>(st->hw[p].host_in) + slot_off);
          }
          uint16_t* outs[1] = {reinterpret_cast<uint16_t*>(
              static_cast<uint8_t*>(st->host_out) + slot_off)};
          host_reduce_chunk_fp16(ins, outs, 1, W, sb, se - sb, global_base,
                                 rank0_seeded);
        } else {
          const float* ins[kMaxP2PRanks] = {};
          for (int32_t p = 0; p < W; ++p) {
            ins[p] = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(st->hw[p].host_in) + slot_off);
          }
          float* outs[1] = {reinterpret_cast<float*>(
              static_cast<uint8_t*>(st->host_out) + slot_off)};
          host_reduce_chunk_fp32(ins, outs, 1, W, sb, se - sb, global_base,
                                 rank0_seeded);
        }
      }

      const int32_t f2 =
          st->host_bar.arrive_and_agree(W, self, true, st->aborted);
      if (f2 >= 0 || st->aborted.load(std::memory_order_acquire)) {
        status = ONECAT_ERR_COMM;
        break;
      }

      const auto* h_src = static_cast<const uint8_t*>(st->host_out) +
                          static_cast<size_t>(sl) * kHostMaxChunk;
      auto* d_dst = static_cast<uint8_t*>(job.recv_buf) + off;
      bool enq_ok =
          (cudaMemcpyAsync(d_dst, h_src, sz, cudaMemcpyHostToDevice, w.h2d) ==
           cudaSuccess) &&
          (cudaEventRecord(w.chunk_h2d_ev[sl], w.h2d) == cudaSuccess);
      if (enq_ok) {
        w.ring_live[sl] = true;
        if (c + static_cast<size_t>(kHostRingSlots) < nchunks) {
          enq_ok = queue_d2h(c + static_cast<size_t>(kHostRingSlots));
        }
      }
      prev_enq_ok = enq_ok;
      if (!enq_ok && c + 1u == nchunks) {
        status = ONECAT_ERR_CUDA;
      }
    }

    if (status == ONECAT_OK) {
      if (cudaEventRecord(w.done_ev[slot], w.h2d) != cudaSuccess) {
        status = ONECAT_ERR_CUDA;
      }
      const int32_t f_fin = st->host_bar.arrive_and_agree(
          W, self, status == ONECAT_OK, st->aborted);
      if (f_fin >= 0 || st->aborted.load(std::memory_order_acquire)) {
        status = ONECAT_ERR_COMM;
      }
    }
    w.job_status[slot].store(static_cast<int32_t>(status),
                             std::memory_order_relaxed);
    w.done_seq.store(cur_gen, std::memory_order_seq_cst);
    if (w.waiter_sleeping.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lk(w.done_mu);
      w.done_cv.notify_all();
    }
  }
}

OnecatStatus ensure_async_initialized(OnecatComm comm, P2PGroup& g,
                                      AsyncAllReduceState** out_st) {
  AsyncAllReduceState* st = nullptr;
  {
    std::lock_guard<std::mutex> lk(g.async_ar_mu);
    if (!g.async_ar) {
      auto* fresh = new (std::nothrow) AsyncAllReduceState();
      if (!fresh) {
        detail::set_last_error("onecat_comm_all_reduce_begin: host OOM");
        return ONECAT_ERR_OOM;
      }
      fresh->world_size = g.world_size;
      fresh->host_mode = g.host_mapped;
      for (int32_t r = 0; r < g.world_size; ++r) {
        fresh->dev_ids[r] = g.device_ids[r];
      }
      if (g.abort_word &&
          __atomic_load_n(g.abort_word, __ATOMIC_ACQUIRE) != 0u) {
        fresh->aborted.store(true, std::memory_order_release);
      }
      g.async_ar = fresh;
    }
    st = g.async_ar;
  }
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  if (st->rank_ready[self]) {
    *out_st = st;
    return ONECAT_OK;
  }

  bool ok = true;
  if (!st->host_mode) {
    if (!st->reduce_stream[self]) {
      // Match comm_stream priority so the reduction can start mid-GEMM.
      int least_prio = 0;
      int greatest_prio = 0;
      ok = (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) ==
            cudaSuccess) &&
           (cudaStreamCreateWithPriority(&st->reduce_stream[self],
                                         cudaStreamNonBlocking,
                                         greatest_prio) == cudaSuccess);
    }
    for (int32_t p = 0; p < W && ok; ++p) {
      if (p == self || st->copy_stream[self][p]) continue;
      ok = (cudaStreamCreateWithFlags(&st->copy_stream[self][p],
                                      cudaStreamNonBlocking) == cudaSuccess);
    }
    for (int32_t s = 0; s < kAsyncSlots && ok; ++s) {
      if (!st->peer_ready_ev[s][self]) {
        ok = (cudaEventCreateWithFlags(&st->peer_ready_ev[s][self],
                                       cudaEventDisableTiming) == cudaSuccess);
      }
      if (ok && !st->reduced_ev[s][self]) {
        ok = (cudaEventCreateWithFlags(&st->reduced_ev[s][self],
                                       cudaEventDisableTiming) == cudaSuccess);
      }
      for (int32_t p = 0; p < W && ok; ++p) {
        if (p == self) continue;
        if (!st->scatter_ev[s][self][p]) {
          ok = (cudaEventCreateWithFlags(&st->scatter_ev[s][self][p],
                                         cudaEventDisableTiming) == cudaSuccess);
        }
        if (ok && !st->gather_ev[s][self][p]) {
          ok = (cudaEventCreateWithFlags(&st->gather_ev[s][self][p],
                                         cudaEventDisableTiming) == cudaSuccess);
        }
      }
    }
  } else {
    auto& w = st->hw[self];
    w.numa_node = async_query_gpu_numa(comm->device_id);
    if (!w.host_in) {
      ok = (async_alloc_pinned_numa(&w.host_in, kHostRingBytes, comm->device_id,
                                    w.numa_node) == cudaSuccess);
    }
    if (ok && self == 0 && !st->host_out) {
      ok = (async_alloc_pinned_numa(&st->host_out, kHostRingBytes,
                                    comm->device_id, w.numa_node) ==
            cudaSuccess);
    }
    if (ok && !w.d2h) {
      ok = (cudaStreamCreateWithFlags(&w.d2h, cudaStreamNonBlocking) ==
            cudaSuccess);
    }
    if (ok && !w.h2d) {
      ok = (cudaStreamCreateWithFlags(&w.h2d, cudaStreamNonBlocking) ==
            cudaSuccess);
    }
    for (int32_t s = 0; s < kAsyncSlots && ok; ++s) {
      if (!w.ready_ev[s]) {
        ok = (cudaEventCreateWithFlags(&w.ready_ev[s],
                                       cudaEventDisableTiming) == cudaSuccess);
      }
      if (ok && !w.done_ev[s]) {
        ok = (cudaEventCreateWithFlags(&w.done_ev[s],
                                       cudaEventDisableTiming) == cudaSuccess);
      }
    }
    for (int32_t s = 0; s < kHostRingSlots && ok; ++s) {
      if (!w.chunk_d2h_ev[s]) {
        ok = (cudaEventCreateWithFlags(&w.chunk_d2h_ev[s],
                                       cudaEventDisableTiming) == cudaSuccess);
      }
      if (ok && !w.chunk_h2d_ev[s]) {
        ok = (cudaEventCreateWithFlags(&w.chunk_h2d_ev[s],
                                       cudaEventDisableTiming) == cudaSuccess);
      }
    }
  }

  const int32_t failed =
      st->init_bar.arrive_and_agree(W, self, ok, st->aborted);
  if (failed >= 0 || st->aborted.load(std::memory_order_acquire)) {
    detail::set_last_error("onecat_comm_all_reduce_begin: init failed");
    return ONECAT_ERR_COMM;
  }

  if (st->host_mode) {
    st->hw[self].thread = std::thread(host_worker_main, st, self);
  }
  st->rank_ready[self] = true;
  *out_st = st;
  return ONECAT_OK;
}

OnecatStatus peer_dma_begin(OnecatComm comm, P2PGroup& g,
                            AsyncAllReduceState* st, const void* send_buf,
                            void* recv_buf, size_t count, OnecatDtype dtype,
                            cudaStream_t cu_stream, uint64_t* out_token) {
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const size_t elem_bytes = dtype_element_bytes(dtype);
  const bool vec16 = rs_ag_vectorised(send_buf, recv_buf);
  const bool vec_fp16 = (dtype == ONECAT_DTYPE_FP16) && vec16 && (W == 2 || W == 4);
  const size_t rank0_seeded = rs_ag_rank0_seeded(dtype, count, vec16);

  if (st->peer_seq[self] - st->peer_ended[self] >=
      static_cast<uint64_t>(kAsyncSlots)) {
    detail::set_last_error(
        "onecat_comm_all_reduce_begin: at most 2 async AllReduce ops in flight");
    return ONECAT_ERR_INVALID_ARG;
  }
  const uint64_t gen = ++st->peer_seq[self];
  const uint32_t slot = static_cast<uint32_t>(gen & 1u);
  st->peer_recv_buf[slot][self] = recv_buf;

  bool ok = (cudaEventRecord(st->peer_ready_ev[slot][self], cu_stream) ==
             cudaSuccess);
  if (st->peer_bar.arrive_and_agree(W, self, ok, st->aborted) >= 0) {
    return ONECAT_ERR_COMM;
  }

  size_t r_begin[kMaxP2PRanks] = {};
  size_t r_len[kMaxP2PRanks] = {};
  size_t max_r_len = 0;
  for (int32_t r = 0; r < W; ++r) {
    async_rank_slice(count, W, r, vec_fp16, &r_begin[r], &r_len[r]);
    max_r_len = std::max(max_r_len, r_len[r]);
  }
  const size_t max_peer_bytes =
      (kStageSlotBytes / static_cast<size_t>(W - 1)) & ~size_t(15u);
  const size_t max_sub_elems = (max_peer_bytes / elem_bytes) & ~size_t(7u);
  const size_t nchunks =
      std::max<size_t>(1u, (max_r_len + max_sub_elems - 1u) / max_sub_elems);
  const size_t peer_stride_bytes = max_peer_bytes;
  const size_t peer_stride_elems = peer_stride_bytes / elem_bytes;
  const bool prev_live = st->peer_slot_live[slot];

  for (size_t c = 0; c < nchunks; ++c) {
    const size_t sub_off_e = c * max_sub_elems;
    // Phase 1: Scatter own chunks of peers' slices into peers' stage_in[slot].
    for (int32_t p = 0; p < W && ok; ++p) {
      if (p == self) continue;
      cudaStream_t cs = st->copy_stream[self][p];
      if (c == 0) {
        // Wait on both own and peer issuing streams so send_buf is ready and
        // any preceding sync collective on peer's stream has finished with stage_in.
        ok = (cudaStreamWaitEvent(cs, st->peer_ready_ev[slot][self], 0) ==
              cudaSuccess) &&
             (cudaStreamWaitEvent(cs, st->peer_ready_ev[slot][p], 0) ==
              cudaSuccess);
      }
      if (ok && (c > 0 || prev_live)) {
        ok = (cudaStreamWaitEvent(cs, st->reduced_ev[slot][p], 0) ==
              cudaSuccess);
      }
      const size_t p_sub_e =
          (sub_off_e < r_len[p])
              ? std::min(max_sub_elems, r_len[p] - sub_off_e)
              : 0u;
      if (ok && p_sub_e > 0) {
        const size_t dst_off =
            static_cast<size_t>(peer_slot_of(self, p)) * peer_stride_bytes;
        const size_t src_off = (r_begin[p] + sub_off_e) * elem_bytes;
        ok = (cudaMemcpyPeerAsync(
                  static_cast<uint8_t*>(g.stage_in[slot][p]) + dst_off,
                  g.device_ids[p],
                  static_cast<const uint8_t*>(send_buf) + src_off,
                  comm->device_id, p_sub_e * elem_bytes, cs) == cudaSuccess);
      }
      if (ok) {
        ok = (cudaEventRecord(st->scatter_ev[slot][self][p], cs) ==
              cudaSuccess);
      }
    }
    if (st->peer_bar.arrive_and_agree(W, self, ok, st->aborted) >= 0) {
      return ONECAT_ERR_COMM;
    }

    // Phase 2: Local 4-way/2-way reduction of own slice on reduce_stream.
    cudaStream_t rs = st->reduce_stream[self];
    if (c == 0) {
      ok = (cudaStreamWaitEvent(rs, st->peer_ready_ev[slot][self], 0) ==
            cudaSuccess);
    }
    for (int32_t p = 0; p < W && ok; ++p) {
      if (p == self) continue;
      ok = (cudaStreamWaitEvent(rs, st->scatter_ev[slot][p][self], 0) ==
            cudaSuccess);
    }
    const size_t my_sub_e =
        (sub_off_e < r_len[self])
            ? std::min(max_sub_elems, r_len[self] - sub_off_e)
            : 0u;
    if (ok && my_sub_e > 0) {
      const size_t my_global_e = r_begin[self] + sub_off_e;
      const size_t my_off_b = my_global_e * elem_bytes;
      const auto* my_src_b = static_cast<const uint8_t*>(send_buf) + my_off_b;
      auto* my_dst_b = static_cast<uint8_t*>(recv_buf) + my_off_b;
      const auto* stage_b = static_cast<const uint8_t*>(g.stage_in[slot][self]);

      if (vec_fp16 && my_sub_e >= 8u) {
        const size_t n_u4 = my_sub_e >> 3;
        const int blocks = static_cast<int>(
            std::min<size_t>((n_u4 + 255u) / 256u, 160u));
        const uint4* in_u4[4] = {};
        for (int32_t r = 0; r < W; ++r) {
          in_u4[r] =
              (r == self)
                  ? reinterpret_cast<const uint4*>(my_src_b)
                  : reinterpret_cast<const uint4*>(
                        stage_b +
                        static_cast<size_t>(peer_slot_of(r, self)) *
                            peer_stride_bytes);
        }
        if (W == 4) {
          async_peer_sum_fp16_vec_kernel<4><<<blocks, 256, 0, rs>>>(
              in_u4[0], in_u4[1], in_u4[2], in_u4[3],
              reinterpret_cast<uint4*>(my_dst_b), n_u4);
        } else {
          async_peer_sum_fp16_vec_kernel<2><<<blocks, 256, 0, rs>>>(
              in_u4[0], in_u4[1], nullptr, nullptr,
              reinterpret_cast<uint4*>(my_dst_b), n_u4);
        }
        const size_t tail = my_sub_e & 7u;
        if (tail > 0) {
          const size_t done_e = n_u4 << 3;
          async_peer_sum_fp16_scalar_kernel<<<1, 32, 0, rs>>>(
              reinterpret_cast<const __half*>(my_src_b) + done_e,
              reinterpret_cast<const __half*>(stage_b) + done_e,
              reinterpret_cast<__half*>(my_dst_b) + done_e, tail,
              peer_stride_elems, my_global_e + done_e, rank0_seeded, self, W);
        }
      } else if (dtype == ONECAT_DTYPE_FP16) {
        const int blocks = static_cast<int>(
            std::min<size_t>((my_sub_e + 255u) / 256u, 160u));
        async_peer_sum_fp16_scalar_kernel<<<blocks, 256, 0, rs>>>(
            reinterpret_cast<const __half*>(my_src_b),
            reinterpret_cast<const __half*>(stage_b),
            reinterpret_cast<__half*>(my_dst_b), my_sub_e, peer_stride_elems,
            my_global_e, rank0_seeded, self, W);
      } else {
        const int blocks = static_cast<int>(
            std::min<size_t>((my_sub_e + 255u) / 256u, 160u));
        async_peer_sum_fp32_kernel<<<blocks, 256, 0, rs>>>(
            reinterpret_cast<const float*>(my_src_b),
            reinterpret_cast<const float*>(stage_b),
            reinterpret_cast<float*>(my_dst_b), my_sub_e, peer_stride_elems,
            self, W);
      }
      ok = (cudaGetLastError() == cudaSuccess);
    }
    if (ok) {
      ok = (cudaEventRecord(st->reduced_ev[slot][self], rs) == cudaSuccess);
    }

    // Phase 3: Gather reduced own slice directly into peers' recv_buf.
    for (int32_t p = 0; p < W && ok; ++p) {
      if (p == self) continue;
      cudaStream_t cs = st->copy_stream[self][p];
      ok = (cudaStreamWaitEvent(cs, st->reduced_ev[slot][self], 0) ==
            cudaSuccess);
      if (ok && my_sub_e > 0) {
        const size_t my_off_b = (r_begin[self] + sub_off_e) * elem_bytes;
        ok = (cudaMemcpyPeerAsync(
                  static_cast<uint8_t*>(st->peer_recv_buf[slot][p]) + my_off_b,
                  g.device_ids[p],
                  static_cast<const uint8_t*>(recv_buf) + my_off_b,
                  comm->device_id, my_sub_e * elem_bytes, cs) == cudaSuccess);
      }
      if (ok && c + 1u == nchunks) {
        ok = (cudaEventRecord(st->gather_ev[slot][self][p], cs) == cudaSuccess);
      }
    }
    if (st->peer_bar.arrive_and_agree(W, self, ok, st->aborted) >= 0) {
      return ONECAT_ERR_COMM;
    }
  }

  if (self == 0) st->peer_slot_live[slot] = true;
  *out_token = (gen << 2) | static_cast<uint64_t>(slot);
  return ONECAT_OK;
}

// The rows of onecat_comm_sandwich_norm_begin. A rank finishes `share` rows
// from row r * share on; a peer's partial sums of them lie in two pieces, since
// a staging buffer holds `piece` rows of each peer.
struct OwnRowsPlan {
  int32_t share = 0;
  int32_t piece = 0;
  size_t row_bytes = 0;
  size_t peer_stride = 0;

  OwnRowsPlan(const OnecatCommSandwichNormDesc& d, int32_t W)
      : share((d.num_tokens + W - 1) / W),
        row_bytes(static_cast<size_t>(d.hidden_size) * 2u),
        peer_stride((kStageSlotBytes / static_cast<size_t>(W - 1)) &
                    ~size_t(15u)) {
    piece = static_cast<int32_t>(peer_stride / row_bytes);
  }
  bool fits() const { return share <= 2 * piece; }
  int32_t first(int32_t r, int32_t rows) const {
    return std::min(r * share, rows);
  }
  int32_t count(int32_t r, int32_t rows) const {
    return std::min(share, rows - first(r, rows));
  }
};

uint8_t* own_rows_stage(P2PGroup& g, uint32_t slot, int32_t owner, int32_t from,
                        const OwnRowsPlan& plan, int piece) {
  void* const stage =
      piece == 0 ? g.stage_in[slot][owner] : g.stage_out[slot][owner];
  return static_cast<uint8_t*>(stage) +
         static_cast<size_t>(peer_slot_of(from, owner)) * plan.peer_stride;
}

// The partial sums of every row go to the rank that finishes it.
OnecatStatus own_rows_send(OnecatComm comm, P2PGroup& g,
                           AsyncAllReduceState* st,
                           const OnecatCommSandwichNormDesc& desc,
                           void* residual_out, int32_t sms,
                           cudaStream_t cu_stream, uint64_t* out_token) {
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const OwnRowsPlan plan(desc, W);
  if (st->peer_seq[self] - st->peer_ended[self] >=
      static_cast<uint64_t>(kAsyncSlots)) {
    detail::set_last_error(
        "onecat_comm_sandwich_norm_begin: at most 2 ops in flight");
    return ONECAT_ERR_INVALID_ARG;
  }
  const uint64_t gen = ++st->peer_seq[self];
  const uint32_t slot = static_cast<uint32_t>(gen & 1u);
  st->peer_recv_buf[slot][self] = desc.hidden_inout;
  st->own_rows[slot][self] = {desc, residual_out, sms, gen};
  bool ok = (cudaEventRecord(st->peer_ready_ev[slot][self], cu_stream) ==
             cudaSuccess);
  if (st->peer_bar.arrive_and_agree(W, self, ok, st->aborted) >= 0) {
    return ONECAT_ERR_COMM;
  }
  const bool prev_live = st->peer_slot_live[slot];
  for (int32_t p = 0; p < W && ok; ++p) {
    if (p == self) continue;
    cudaStream_t cs = st->copy_stream[self][p];
    // As in peer_dma_begin: the rows are there, and the peer is through with
    // what lay in its staging buffers.
    ok = (cudaStreamWaitEvent(cs, st->peer_ready_ev[slot][self], 0) ==
          cudaSuccess) &&
         (cudaStreamWaitEvent(cs, st->peer_ready_ev[slot][p], 0) ==
          cudaSuccess);
    if (ok && prev_live) {
      ok = (cudaStreamWaitEvent(cs, st->reduced_ev[slot][p], 0) == cudaSuccess);
    }
    const int32_t rows = plan.count(p, desc.num_tokens);
    const auto* src = static_cast<const uint8_t*>(desc.hidden_inout) +
                      static_cast<size_t>(plan.first(p, desc.num_tokens)) *
                          plan.row_bytes;
    for (int piece = 0; piece < 2 && ok; ++piece) {
      const int32_t from = piece * plan.piece;
      const int32_t n = std::min(rows - from, plan.piece);
      if (n <= 0) break;
      ok = (cudaMemcpyPeerAsync(
                own_rows_stage(g, slot, p, self, plan, piece), g.device_ids[p],
                src + static_cast<size_t>(from) * plan.row_bytes,
                comm->device_id, static_cast<size_t>(n) * plan.row_bytes,
                cs) == cudaSuccess);
    }
    ok = ok && (cudaEventRecord(st->scatter_ev[slot][self][p], cs) ==
                cudaSuccess);
  }
  if (st->peer_bar.arrive_and_agree(W, self, ok, st->aborted) >= 0) {
    return ONECAT_ERR_COMM;
  }
  if (self == 0) st->peer_slot_live[slot] = true;
  *out_token = (gen << 2) | static_cast<uint64_t>(slot);
  return ONECAT_OK;
}

// Sums and norms the rank's own rows on `cu_stream` and sends them to all.
OnecatStatus own_rows_finish(OnecatComm comm, P2PGroup& g,
                             AsyncAllReduceState* st, uint32_t slot,
                             cudaStream_t cu_stream) {
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  AsyncAllReduceState::OwnRows& mine = st->own_rows[slot][self];
  const OnecatCommSandwichNormDesc& d = mine.desc;
  const OwnRowsPlan plan(d, W);
  const int32_t rows = plan.count(self, d.num_tokens);
  const size_t at = static_cast<size_t>(plan.first(self, d.num_tokens)) *
                    plan.row_bytes;
  auto* const hidden = static_cast<uint8_t*>(d.hidden_inout) + at;
  auto* const residual = static_cast<uint8_t*>(d.residual_inout) + at;
  bool ok = true;
  for (int32_t p = 0; p < W && ok; ++p) {
    if (p == self) continue;
    ok = (cudaStreamWaitEvent(cu_stream, st->scatter_ev[slot][p][self], 0) ==
          cudaSuccess);
  }
  const auto kernel = W == 4 ? &sandwich_norm_own_rows_kernel<4>
                             : &sandwich_norm_own_rows_kernel<2>;
  for (int piece = 0; piece < 2 && ok; ++piece) {
    const int32_t from = piece * plan.piece;
    const int32_t n = std::min(rows - from, plan.piece);
    if (n <= 0) break;
    const size_t skip = static_cast<size_t>(from) * plan.row_bytes;
    const uint4* part[4] = {};
    for (int32_t r = 0; r < W; ++r) {
      part[r] = reinterpret_cast<const uint4*>(
          r == self ? hidden + skip
                    : own_rows_stage(g, slot, self, r, plan, piece));
    }
    kernel<<<std::min(n, kOwnRowsBlocksPerSm * mine.sms), kOwnRowsThreads, 0,
             cu_stream>>>(
        part[0], part[1], part[2], part[3],
        reinterpret_cast<uint4*>(hidden + skip),
        reinterpret_cast<uint4*>(residual + skip),
        static_cast<const uint4*>(d.post_norm_weight),
        static_cast<const uint4*>(d.next_norm_weight), n, d.hidden_size,
        d.post_eps, d.next_eps, d.post_gemma_style ? 1.0f : 0.0f,
        d.next_gemma_style ? 1.0f : 0.0f);
    ok = (cudaGetLastError() == cudaSuccess);
  }
  const size_t bytes = static_cast<size_t>(std::max(rows, 0)) * plan.row_bytes;
  if (ok && mine.residual_out && bytes > 0) {
    ok = (cudaMemcpyAsync(static_cast<uint8_t*>(mine.residual_out) + at,
                          residual, bytes, cudaMemcpyDeviceToDevice,
                          cu_stream) == cudaSuccess);
  }
  ok = ok &&
       (cudaEventRecord(st->reduced_ev[slot][self], cu_stream) == cudaSuccess);
  for (int32_t p = 0; p < W && ok; ++p) {
    if (p == self) continue;
    cudaStream_t cs = st->copy_stream[self][p];
    const auto send = [&](void* to, const uint8_t* from) {
      return to == nullptr || bytes == 0 ||
             cudaMemcpyPeerAsync(static_cast<uint8_t*>(to) + at,
                                 g.device_ids[p], from, comm->device_id, bytes,
                                 cs) == cudaSuccess;
    };
    ok = (cudaStreamWaitEvent(cs, st->reduced_ev[slot][self], 0) ==
          cudaSuccess) &&
         send(st->peer_recv_buf[slot][p], hidden) &&
         send(st->own_rows[slot][p].residual_out, residual) &&
         (cudaEventRecord(st->gather_ev[slot][self][p], cs) == cudaSuccess);
  }
  mine.gen = 0;
  if (st->peer_bar.arrive_and_agree(W, self, ok, st->aborted) >= 0) {
    return ONECAT_ERR_COMM;
  }
  return ONECAT_OK;
}

}  // namespace

void preload_comm_async_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr, async_peer_sum_fp16_vec_kernel<2>);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, async_peer_sum_fp16_vec_kernel<4>);
  }
  (void)cudaFuncGetAttributes(&attr, async_peer_sum_fp16_scalar_kernel);
  (void)cudaFuncGetAttributes(&attr, world_size == 2
                                         ? &sandwich_norm_own_rows_kernel<2>
                                         : &sandwich_norm_own_rows_kernel<4>);
  (void)cudaFuncGetAttributes(&attr, async_peer_sum_fp32_kernel);
}

void p2p_async_ar_abort(P2PGroup& g) noexcept {
  AsyncAllReduceState* st = nullptr;
  {
    std::lock_guard<std::mutex> lk(g.async_ar_mu);
    st = g.async_ar;
  }
  if (!st) return;
  st->aborted.store(true, std::memory_order_release);
  for (int32_t r = 0; r < st->world_size; ++r) {
    {
      std::lock_guard<std::mutex> lk(st->hw[r].wake_mu);
      st->hw[r].wake_cv.notify_all();
    }
    {
      std::lock_guard<std::mutex> lk(st->hw[r].done_mu);
      st->hw[r].done_cv.notify_all();
    }
  }
}

void p2p_async_ar_destroy(P2PGroup& g) noexcept {
  AsyncAllReduceState* st = nullptr;
  {
    std::lock_guard<std::mutex> lk(g.async_ar_mu);
    st = g.async_ar;
    g.async_ar = nullptr;
  }
  if (!st) return;
  st->aborted.store(true, std::memory_order_release);
  st->stop.store(true, std::memory_order_release);
  for (int32_t r = 0; r < st->world_size; ++r) {
    {
      std::lock_guard<std::mutex> lk(st->hw[r].wake_mu);
      st->hw[r].wake_cv.notify_all();
    }
    if (st->hw[r].thread.joinable()) {
      st->hw[r].thread.join();
    }
  }
  for (int32_t r = 0; r < st->world_size; ++r) {
    detail::ScopedDevice sd(st->dev_ids[r]);
    if (st->reduce_stream[r]) (void)cudaStreamDestroy(st->reduce_stream[r]);
    for (int32_t p = 0; p < st->world_size; ++p) {
      if (st->copy_stream[r][p]) (void)cudaStreamDestroy(st->copy_stream[r][p]);
    }
    for (int32_t s = 0; s < kAsyncSlots; ++s) {
      if (st->peer_ready_ev[s][r]) {
        (void)cudaEventDestroy(st->peer_ready_ev[s][r]);
      }
      if (st->reduced_ev[s][r]) (void)cudaEventDestroy(st->reduced_ev[s][r]);
      for (int32_t p = 0; p < st->world_size; ++p) {
        if (st->scatter_ev[s][r][p]) {
          (void)cudaEventDestroy(st->scatter_ev[s][r][p]);
        }
        if (st->gather_ev[s][r][p]) {
          (void)cudaEventDestroy(st->gather_ev[s][r][p]);
        }
      }
    }
    auto& w = st->hw[r];
    if (w.d2h) (void)cudaStreamDestroy(w.d2h);
    if (w.h2d) (void)cudaStreamDestroy(w.h2d);
    for (int32_t s = 0; s < kAsyncSlots; ++s) {
      if (w.ready_ev[s]) (void)cudaEventDestroy(w.ready_ev[s]);
      if (w.done_ev[s]) (void)cudaEventDestroy(w.done_ev[s]);
    }
    for (int32_t s = 0; s < kHostRingSlots; ++s) {
      if (w.chunk_d2h_ev[s]) (void)cudaEventDestroy(w.chunk_d2h_ev[s]);
      if (w.chunk_h2d_ev[s]) (void)cudaEventDestroy(w.chunk_h2d_ev[s]);
    }
    if (w.host_in) (void)cudaFreeHost(w.host_in);
  }
  if (st->host_out) (void)cudaFreeHost(st->host_out);
  delete st;
}

OnecatStatus p2p_all_reduce_begin(OnecatComm comm, const void* send_buf,
                                  void* recv_buf, size_t count,
                                  OnecatDtype dtype, OnecatStream stream,
                                  uint64_t* out_token) {
  if (dtype != ONECAT_DTYPE_FP16 && dtype != ONECAT_DTYPE_FP32) {
    detail::set_last_error("onecat_comm_all_reduce_begin: unsupported dtype");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  if (!g.has_device_comm() || g.world_size < 2 || g.world_size > kMaxP2PRanks ||
      !rs_ag_serves(count)) {
    detail::set_last_error(
        "onecat_comm_all_reduce_begin: unsupported transport or count");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (comm->transport != ONECAT_COMM_TRANSPORT_NVLINK_MESH &&
      comm->transport != ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P &&
      comm->transport != ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED) {
    detail::set_last_error(
        "onecat_comm_all_reduce_begin: unsupported transport tier");
    return ONECAT_ERR_UNSUPPORTED;
  }
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  if (cu_stream == nullptr) {
    detail::set_last_error(
        "onecat_comm_all_reduce_begin: requires a non-default stream");
    return ONECAT_ERR_UNSUPPORTED;
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess ||
      cap != cudaStreamCaptureStatusNone) {
    detail::set_last_error(
        "onecat_comm_all_reduce_begin: not supported during CUDA Graph "
        "capture");
    return ONECAT_ERR_UNSUPPORTED;
  }

  AsyncAllReduceState* st = nullptr;
  OnecatStatus init_st = ensure_async_initialized(comm, g, &st);
  if (init_st != ONECAT_OK) return init_st;

  if (!st->host_mode) {
    return peer_dma_begin(comm, g, st, send_buf, recv_buf, count, dtype,
                          cu_stream, out_token);
  }

  // Host-mapped PCIe: enqueue into persistent NUMA-pinned CommWorker (< 2 us).
  auto& w = st->hw[comm->rank];
  if (w.submit_local - w.ended_local >= static_cast<uint64_t>(kAsyncSlots)) {
    detail::set_last_error(
        "onecat_comm_all_reduce_begin: at most 2 async AllReduce ops in flight");
    return ONECAT_ERR_INVALID_ARG;
  }
  const uint64_t gen = w.submit_local + 1u;
  const uint32_t slot = static_cast<uint32_t>(gen & 1u);
  ONECAT_CUDA_CHECK(cudaEventRecord(w.ready_ev[slot], cu_stream));
  w.jobs[slot] = {send_buf, recv_buf, count, dtype, gen};
  w.submit_local = gen;
  w.submit_seq.store(gen, std::memory_order_seq_cst);
  if (w.sleeping.load(std::memory_order_seq_cst)) {
    std::lock_guard<std::mutex> lk(w.wake_mu);
    w.wake_cv.notify_one();
  }
  *out_token = (gen << 2) | static_cast<uint64_t>(slot) | 2u;
  return ONECAT_OK;
}

OnecatStatus p2p_sandwich_norm_begin(OnecatComm comm,
                                     const OnecatCommSandwichNormDesc* desc,
                                     void* residual_out, OnecatStream stream,
                                     uint64_t* out_token) {
  static constexpr const char* kCall = "onecat_comm_sandwich_norm_begin";
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  const uintptr_t bits = reinterpret_cast<uintptr_t>(desc->hidden_inout) |
                         reinterpret_cast<uintptr_t>(desc->residual_inout) |
                         reinterpret_cast<uintptr_t>(residual_out) |
                         reinterpret_cast<uintptr_t>(desc->post_norm_weight) |
                         reinterpret_cast<uintptr_t>(desc->next_norm_weight);
  if ((comm->transport != ONECAT_COMM_TRANSPORT_NVLINK_MESH &&
       comm->transport != ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P) ||
      !g.has_device_comm() || g.host_mapped || (W != 2 && W != 4) ||
      desc->recv_only || desc->k16_output != nullptr ||
      (desc->hidden_size & 7) != 0 ||
      (desc->hidden_size >> 3) > kOwnRowsMaxVecs || (bits & 15u) != 0u ||
      !OwnRowsPlan(*desc, W).fits()) {
    detail::set_last_error("%s: unsupported transport, shape or alignment",
                           kCall);
    return ONECAT_ERR_UNSUPPORTED;
  }
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cu_stream == nullptr ||
      cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess ||
      cap != cudaStreamCaptureStatusNone) {
    detail::set_last_error("%s: needs a stream of its own, not a graph", kCall);
    return ONECAT_ERR_UNSUPPORTED;
  }
  AsyncAllReduceState* st = nullptr;
  if (const OnecatStatus init = ensure_async_initialized(comm, g, &st);
      init != ONECAT_OK) {
    return init;
  }
  int32_t sms = 0;
  if (const OnecatStatus q =
          query_onecat_stream_sm_count(comm->device_id, stream, &sms);
      q != ONECAT_OK) {
    return q;
  }
  return own_rows_send(comm, g, st, *desc, residual_out, std::max(sms, 1),
                       cu_stream, out_token);
}

OnecatStatus p2p_sandwich_norm_finish(OnecatComm comm, uint64_t token,
                                      OnecatStream stream) {
  auto& g = *comm->p2p_group;
  AsyncAllReduceState* st = nullptr;
  {
    std::lock_guard<std::mutex> lk(g.async_ar_mu);
    st = g.async_ar;
  }
  const uint32_t slot = static_cast<uint32_t>(token & 1u);
  if (!st || (token & 2u) != 0u || (token >> 2) == 0 ||
      st->own_rows[slot][comm->rank].gen != token >> 2) {
    detail::set_last_error(
        "onecat_comm_sandwich_norm_finish: nothing to finish");
    return ONECAT_ERR_INVALID_ARG;
  }
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  return own_rows_finish(comm, g, st, slot, detail::unwrap_stream(stream));
}

OnecatStatus p2p_all_reduce_end(OnecatComm comm, uint64_t token,
                                OnecatStream stream) {
  auto& g = *comm->p2p_group;
  AsyncAllReduceState* st = nullptr;
  {
    std::lock_guard<std::mutex> lk(g.async_ar_mu);
    st = g.async_ar;
  }
  if (!st) {
    detail::set_last_error("onecat_comm_all_reduce_end: no active async state");
    return ONECAT_ERR_INVALID_ARG;
  }
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const uint32_t slot = static_cast<uint32_t>(token & 1u);
  const bool is_host = ((token & 2u) != 0u);
  const uint64_t gen = token >> 2;
  const int32_t self = comm->rank;
  if (!st->rank_ready[self] || is_host != st->host_mode || gen == 0) {
    detail::set_last_error("onecat_comm_all_reduce_end: invalid async token");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (st->aborted.load(std::memory_order_acquire)) {
    detail::set_last_error("onecat_comm_all_reduce_end: comm group aborted");
    return ONECAT_ERR_COMM;
  }

  if (!is_host) {
    if (st->own_rows[slot][self].gen == gen) {
      const OnecatStatus done = own_rows_finish(comm, g, st, slot, cu_stream);
      if (done != ONECAT_OK) return done;
    }
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, st->reduced_ev[slot][self], 0));
    for (int32_t p = 0; p < st->world_size; ++p) {
      if (p == self) continue;
      // Wait on both inbound gather (peer -> self) and outbound gather
      // (self -> peer) so in-place writes to recv_buf after end() cannot
      // clobber our reduced slice while a peer copy_stream is still reading it.
      ONECAT_CUDA_CHECK(
          cudaStreamWaitEvent(cu_stream, st->gather_ev[slot][p][self], 0));
      ONECAT_CUDA_CHECK(
          cudaStreamWaitEvent(cu_stream, st->gather_ev[slot][self][p], 0));
    }
    if (gen > st->peer_ended[self]) st->peer_ended[self] = gen;
    return ONECAT_OK;
  }

  auto& w = st->hw[self];
  uint32_t spins = 0;
  while (w.done_seq.load(std::memory_order_acquire) < gen) {
    if (st->aborted.load(std::memory_order_acquire)) {
      return ONECAT_ERR_COMM;
    }
    if (spins < 32768u) {
      ++spins;
#if defined(__x86_64__) || defined(_M_X64)
      asm volatile("pause" ::: "memory");
#endif
    } else {
      std::unique_lock<std::mutex> lk(w.done_mu);
      w.waiter_sleeping.store(true, std::memory_order_seq_cst);
      w.done_cv.wait(lk, [&] {
        return w.done_seq.load(std::memory_order_seq_cst) >= gen ||
               st->aborted.load(std::memory_order_acquire);
      });
      w.waiter_sleeping.store(false, std::memory_order_release);
      spins = 0;
    }
  }
  const auto jst = static_cast<OnecatStatus>(
      w.job_status[slot].load(std::memory_order_relaxed));
  if (gen > w.ended_local) w.ended_local = gen;
  if (jst != ONECAT_OK) return jst;
  ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, w.done_ev[slot], 0));
  return ONECAT_OK;
}

}  // namespace onecat::comm

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — Internal shared NVLink P2P structs, PTX helpers & launchers (SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#pragma once

#include "comm/comm_internal.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace onecat::comm {

// AllGather and AllToAll pull one slice from the same byte offset on each peer.
// Only direct PCIe AllToAll requests a collective staging decision.
// A non-OK status always means failure.
OnecatStatus p2p_copy_slices(OnecatComm comm, const void* send_buf, void* recv_buf,
                             size_t slice_bytes, size_t src_offset,
                             OnecatStream stream, bool* use_staging = nullptr);

// SM count visible to `cu_stream` on `device_id` (a Green Context partition's share, else the
// device total). Fails when the device cannot be queried.
OnecatStatus query_stream_sm_count(int32_t device_id, cudaStream_t cu_stream,
                                   int32_t* out_sms);
OnecatStatus query_onecat_stream_sm_count(int32_t device_id,
                                          OnecatStream stream,
                                          int32_t* out_sms);

// 1-shot direct NVLink P2P threshold (131,072 elems = 256 KiB FP16 / 512 KiB
// FP32). Above this, 2-stage RS+AG halves NVLink traffic and runs in a SINGLE
// kernel launch using an in-kernel chunk loop over 16 MiB double-buffered slots
// (zero host loop!).
inline constexpr size_t kOneShotMaxElems = 131072;
inline constexpr size_t kStageSlotBytes = 16u * 1024u * 1024u;  // 16 MiB per slot
// Zero-barrier 1-stage sentinel-push capacity for fused decode/verify AR+RMSNorm
// (256 * 5120 = 512 * 2560 = 1,310,720 FP16 elems = 2.5 MiB per peer channel;
// covers Qwen3.8-27B M<=256 and Qwen4/Flash-Next M<=512 with ~20 MiB/GPU total).
inline constexpr size_t kPushMaxElems = 1310720;
inline constexpr uint16_t kPushSentinel = 0x7F7Fu;
inline constexpr uint16_t kPushEscape = 0x7E00u;
inline constexpr int32_t kMaxBarrierBlocks = 128;
inline constexpr int32_t kThreadsPerBlock = 256;
inline constexpr int32_t kTop1xMaxRows = 512;
// 1-RTT zero-barrier sentinel-push LL AllReduce (TP2/TP4, <= 2 MiB):
// covers ALL decode/verify FP16/FP32 ARs up to M<=102 H=5120 FP32 (e.g.
// C=32 M=48 FP32 = 960 KiB) with 16 MiB/GPU total staging VRAM and zero
// __threadfence_system(). Fixed 80-CTA grid matches Volta's 80 SMs & mHC
// Split-80 so standalone LL AR and fused LL AR+mHC share ll_ar_counter[0..79].
inline constexpr int32_t kLlArBlocks = 80;
inline constexpr int32_t kLlArThreads = 256;
// The abort check of a spin-wait (`spin_miss`) keeps a miss counter live. In
// the LL all-reduce, LL all-gather and fused LL all-reduce + mHC expand kernels
// ptxas then kept an 8-byte stack frame, which the zero-spill audit refuses.
// With a minimum of 3 blocks of 256 threads per SM it keeps none: the expand
// kernel, which sat at its cap of 64 registers under (256, 4), may now use 80;
// the other two had no minimum and stay well below the cap. It costs no
// occupancy: these kernels are launched with kLlArBlocks = 80 blocks, one per
// SM on a V100.
inline constexpr int kLlMinBlocksPerSm = 3;
inline constexpr size_t kLlArMaxBytes = 2048u * 1024u;
// Partition each 2 MiB peer channel (131,072 uint4s) into 80 strictly disjoint
// per-block sub-channels of 1,638 uint4s (80 * 1638 = 131,040 <= 131,072).
// Block `b` ONLY ever touches [b * 1638, (b+1) * 1638), guaranteeing lockstep
// safety across arbitrary mixes of standalone LL AR (<= 1,920 KiB, 6 passes)
// and fused LL AR + mHC Transition (M <= 64, H = 5120 -> <= 1,024 uint4s/blk).
inline constexpr size_t kLlArBlockStrideU4 = 1638u;
inline constexpr size_t kLlArSentinelSlot = 1637u;
inline constexpr size_t kLlArMaxPayloadU4 =
    6u * static_cast<size_t>(kLlArBlocks) * static_cast<size_t>(kLlArThreads);
// Dedicated 1-hop pair-exchange & 1-RTT LL AllGather/AllToAll slot (4 MiB/slot
// = 8 MiB/GPU): [0..1MiB) pair chunked, [1MiB..1.5MiB) pair LL, [1.5MiB..4MiB)
// shared 1-RTT LL AllGather/AllToAll up to 256 KiB per rank!
inline constexpr size_t kPairSlotBytes = 4u * 1024u * 1024u;
inline constexpr size_t kPairChunkBytes = 1024u * 1024u;
inline constexpr size_t kPairLlOff = 1024u * 1024u;
inline constexpr size_t kPairLlBytes = 512u * 1024u;
inline constexpr size_t kPairLlMaxPayload = 13u * 2304u * 8u;
inline constexpr size_t kAgLlOff = 1536u * 1024u;
inline constexpr size_t kAgLlBytes = 2560u * 1024u;
inline constexpr size_t kAgLlChanU4 = 32768u;  // 256 KiB payload per peer rank
inline constexpr int kPairLlBlocks = 9;
inline constexpr int kPairBulkBlocks = 32;
inline constexpr int kAgLlBlocks = 32;
inline constexpr int kAgLlThreads = 256;
// Dedicated 4-slot NVLink P2P-LL ring for TP4/TP8-sharded dense GEMM & Router
// Top-K (QKV P1, Router Top-K, DSpark5 main_proj, Compressor):
// 4 slots x 16,384 uint4s (256 KiB/slot) = 1 MiB/GPU, zero escaping!
inline constexpr size_t kShLlSlotU4 = 16384u;
inline constexpr size_t kShLlTotalBytes = 4u * kShLlSlotU4 * sizeof(uint4);
// Histograms of the one-launch global top-k (kernels/attention/mla_indexer_topk_direct.cuh).
// Peers write the buffer: [2 tags][2 phases][ranks][rows][64 packets]. The state stays on the
// device, in u32: [0] tag, [1] blocks done, then arrivals, sums and per-split counts.
inline constexpr int kTopkDirectRanks = 4;
inline constexpr int kTopkDirectMaxRows = 64;
inline constexpr int kTopkDirectArrivals = 64;
inline constexpr int kTopkDirectSums = 256;
inline constexpr int kTopkDirectCounts = kTopkDirectSums + 2 * kTopkDirectMaxRows * 256;
inline constexpr size_t kTopkDirectBufBytes =
    size_t{2 * 2 * kTopkDirectRanks * kTopkDirectMaxRows * 64} * sizeof(uint4);
inline constexpr size_t kTopkDirectStateBytes =
    size_t{kTopkDirectCounts} * sizeof(uint32_t) + size_t{kTopkDirectMaxRows * 32} * sizeof(uint4);

struct P2PDevTable {
  void* stage_in[2][kMaxP2PRanks];
  void* stage_out[2][kMaxP2PRanks];
  void* push_buf[2][kMaxP2PRanks];
  void* pair_buf[2][kMaxP2PRanks];
  uint4* ll_ar_buf[2][kMaxP2PRanks];
  uint4* top1x_buf[kMaxP2PRanks];
  uint4* sh_ll_buf[kMaxP2PRanks];
  uint32_t* ready_flags[2][kMaxP2PRanks];
  uint32_t* gather_flags[2][kMaxP2PRanks];
  uint32_t* pair_flags[2][kMaxP2PRanks];
  uint32_t* local_gen;
  uint32_t* done_counter;
  uint32_t* push_gen;
  uint32_t* push_done_counter;
  uint32_t* pair_gen;
  uint32_t* pair_done_counter;
  uint32_t* ll_ar_counter;
  uint32_t* top1x_seq;
  uint32_t* sh_ll_seq;
  // Host-mapped word of the group that `p2p_abort` sets when a rank fails: the
  // spin-waits read it (`spin_miss`) and trap, so the peers of a failed rank
  // end instead of waiting for ever. Null in a group that runs its collectives
  // on the host (no kernel of it reads the table).
  const uint32_t* abort_flag;
};

struct CpuBarrier {
  std::mutex mu;
  std::condition_variable cv;
  int32_t arrived = 0;
  uint64_t generation = 0;
  bool aborted = false;

  void abort() {
    std::lock_guard<std::mutex> lk(mu);
    aborted = true;
    cv.notify_all();
  }

  bool arrive_and_wait(int32_t world_size, uint64_t* out_gen = nullptr) {
    std::unique_lock<std::mutex> lk(mu);
    if (aborted) return false;
    const uint64_t my_gen = generation;
    if (++arrived == world_size) {
      arrived = 0;
      ++generation;
      cv.notify_all();
    } else {
      cv.wait(lk, [&]() { return generation != my_gen || aborted; });
    }
    if (aborted) return false;
    if (out_gen) *out_gen = my_gen;
    return true;
  }
};

struct PairMailbox {
  std::mutex mu;
  std::condition_variable cv;
  const void* src_buf = nullptr;
  size_t nbytes = 0;
  bool pending = false;
  bool done_recorded = false;
  bool size_mismatch = false;
  bool aborted = false;
  cudaEvent_t ready_ev = nullptr;
  cudaEvent_t done_ev = nullptr;

  void abort() {
    std::lock_guard<std::mutex> lk(mu);
    aborted = true;
    cv.notify_all();
  }
};

// Host rendezvous of the copy path that also agrees on success: a rank that failed still arrives,
// so every rank learns of the failure at the same rendezvous and none waits for ever.
struct AgreeingBarrier {
  std::mutex mu;
  std::condition_variable cv;
  int32_t arrived = 0;
  uint64_t generation = 0;
  int32_t round_failed_rank = -1;  // lowest failed rank of the open round, -1 if none
  int32_t last_failed_rank = -1;   // the same for the last completed round
  bool aborted = false;
  int32_t abort_rank = -1;
  std::atomic<bool> aborted_fast{false};

  // Wakes any rank waiting at a copy-path rendezvous when the TP group aborts.
  void abort(int32_t rank) {
    aborted_fast.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mu);
    if (!aborted) {
      aborted = true;
      abort_rank = rank;
    }
    cv.notify_all();
  }

  // Returns -1 if every rank arrived with `ok`, else the lowest rank that did not.
  int32_t arrive_and_agree(int32_t world_size, int32_t rank, bool ok) {
    std::unique_lock<std::mutex> lk(mu);
    if (aborted) return (abort_rank >= 0) ? abort_rank : 0;
    const uint64_t my_gen = generation;
    if (!ok && (round_failed_rank < 0 || rank < round_failed_rank)) {
      round_failed_rank = rank;
    }
    if (++arrived == world_size) {
      arrived = 0;
      last_failed_rank = round_failed_rank;
      round_failed_rank = -1;
      ++generation;
      cv.notify_all();
    } else {
      cv.wait(lk, [&]() { return generation != my_gen || aborted; });
    }
    if (aborted) return (abort_rank >= 0) ? abort_rank : 0;
    // The next round cannot complete before this rank arrives at it, so the value is this round's.
    return last_failed_rank;
  }
};

// Lightweight lock-free atomic barrier for the inner chunk pipeline of CopyPath:
// ~150 ns latency across TP2/TP4/TP8 threads, abort-aware with progressive backoff.
struct ChunkSpinBarrier {
  std::atomic<int32_t> arrived{0};
  std::atomic<uint64_t> generation{0};
  std::atomic<int32_t> round_failed{-1};
  std::atomic<int32_t> last_failed{-1};

  int32_t arrive_and_agree(int32_t world_size, int32_t rank, bool ok,
                           const std::atomic<bool>& aborted_fast) noexcept {
    if (aborted_fast.load(std::memory_order_acquire)) return 0;
    const uint64_t my_gen = generation.load(std::memory_order_acquire);
    if (!ok) {
      int32_t cur = round_failed.load(std::memory_order_relaxed);
      while ((cur < 0 || rank < cur) &&
             !round_failed.compare_exchange_weak(cur, rank, std::memory_order_acq_rel)) {
      }
    }
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == world_size) {
      const int32_t failed = round_failed.exchange(-1, std::memory_order_acq_rel);
      last_failed.store(failed, std::memory_order_release);
      arrived.store(0, std::memory_order_release);
      generation.store(my_gen + 1u, std::memory_order_release);
      return failed;
    }
    uint32_t spins = 0;
    while (generation.load(std::memory_order_acquire) == my_gen) {
      if (aborted_fast.load(std::memory_order_acquire)) return 0;
      if (++spins < 4096u) {
#if defined(__x86_64__) || defined(_M_X64)
        asm volatile("pause" ::: "memory");
#endif
      } else {
        std::this_thread::yield();
      }
    }
    return last_failed.load(std::memory_order_acquire);
  }
};

// Unified Copy-Engine path for PCIe local groups (`nvlink_copy_allreduce.cu`):
// - PCIE_HOST_MAPPED: 4-slot L3-resident pinned host ring (4 MiB/rank + 4 MiB shared out, 0 B VRAM)
//   running full-duplex D2H -> multi-threaded AVX2/F16C host reduce -> H2D.
// - PCIE_DIRECT_P2P: 2-slot pipelined cudaMemcpyPeerAsync RS+AG over existing stage_in (0 B VRAM).
struct CopyPath {
  static constexpr int32_t kMaxStreams = 4;
  static constexpr int32_t kRingSlots = 4;
  static constexpr int32_t kMaxNumaNodes = 4;
  // 512 KiB per ring slot (2 MiB/rank total): stays hot inside Xeon L3/DDIO cache even on
  // multi-GPU dual-socket hosts while keeping PCIe DMA bursts near peak efficiency.
  static constexpr size_t kMaxChunkBytes = 512u * 1024u;
  static constexpr size_t kRingBytes = static_cast<size_t>(kRingSlots) * kMaxChunkBytes;
  struct Handles {
    cudaStream_t d2h = nullptr;
    cudaStream_t h2d = nullptr;
    cudaEvent_t in_ev = nullptr;
    cudaEvent_t chunk_d2h_ev[kRingSlots] = {};
    cudaEvent_t chunk_h2d_ev[kRingSlots] = {};
    cudaEvent_t done_ev = nullptr;

    void destroy() {
      if (d2h) (void)cudaStreamDestroy(d2h);
      if (h2d) (void)cudaStreamDestroy(h2d);
      if (in_ev) (void)cudaEventDestroy(in_ev);
      if (done_ev) (void)cudaEventDestroy(done_ev);
      for (cudaEvent_t ev : chunk_d2h_ev) {
        if (ev) (void)cudaEventDestroy(ev);
      }
      for (cudaEvent_t ev : chunk_h2d_ev) {
        if (ev) (void)cudaEventDestroy(ev);
      }
      *this = Handles{};
    }
  };
  struct Slot {
    cudaStream_t issuing = nullptr;
    void* host_in = nullptr;  // NUMA-local pinned 4-slot ring (kRingBytes) for this rank's D2H
    Handles handles;
  };
  Slot slot[kMaxStreams][kMaxP2PRanks];
  // Per-NUMA-socket shared pinned 4-slot output rings so every GPU pulls H2D 100% locally.
  int32_t rank_numa_slot[kMaxP2PRanks] = {};
  int32_t numa_os_node[kMaxNumaNodes] = {-1, -1, -1, -1};
  int32_t num_numa_slots = 0;
  void* host_out[kMaxNumaNodes] = {};
  const Slot* published[kMaxP2PRanks] = {};
  void* peer_recv_buf[kMaxP2PRanks] = {};
  cudaEvent_t last_h2d_ev[kMaxP2PRanks][kRingSlots] = {};
  bool last_h2d_live[kMaxP2PRanks][kRingSlots] = {};
  cudaEvent_t last_peer_red_ev[kMaxP2PRanks][2] = {};
  bool last_peer_red_live[kMaxP2PRanks][2] = {};
  bool enabled[kMaxP2PRanks] = {};
  bool failed[kMaxP2PRanks] = {};
  AgreeingBarrier barrier;
  ChunkSpinBarrier chunk_bar;

  void release_rank(int32_t r) {
    for (int32_t st = 0; st < kMaxStreams; ++st) {
      Slot& s = slot[st][r];
      if (s.host_in) {
        (void)cudaFreeHost(s.host_in);
        s.host_in = nullptr;
      }
      s.handles.destroy();
    }
    if (r == 0) {
      for (int32_t n = 0; n < kMaxNumaNodes; ++n) {
        if (host_out[n]) {
          (void)cudaFreeHost(host_out[n]);
          host_out[n] = nullptr;
        }
      }
      num_numa_slots = 0;
    }
  }
};

struct P2PGroup {
  int32_t world_size = 0;
  bool all_p2p = false;
  bool dual_island_p2p = false;
  bool host_mapped = false;
  int32_t device_ids[kMaxP2PRanks] = {};

  bool has_device_comm() const noexcept { return all_p2p || host_mapped; }

  // Per-rank on-device NVLink P2P buffers & synchronization flags.
  void* stage_in[2][kMaxP2PRanks] = {};
  void* stage_out[2][kMaxP2PRanks] = {};
  void* push_buf[2][kMaxP2PRanks] = {};
  void* pair_buf[2][kMaxP2PRanks] = {};
  uint4* ll_ar_buf[2][kMaxP2PRanks] = {};
  uint4* top1x_buf[kMaxP2PRanks] = {};
  uint4* sh_ll_buf[kMaxP2PRanks] = {};
  uint32_t* ready_flags[2][kMaxP2PRanks] = {};
  uint32_t* gather_flags[2][kMaxP2PRanks] = {};
  uint32_t* pair_flags[2][kMaxP2PRanks] = {};
  uint32_t* local_gen[kMaxP2PRanks] = {};
  uint32_t* done_counter[kMaxP2PRanks] = {};
  uint32_t* push_gen[kMaxP2PRanks] = {};
  uint32_t* push_done_counter[kMaxP2PRanks] = {};
  uint32_t* pair_gen[kMaxP2PRanks] = {};
  uint32_t* pair_done_counter[kMaxP2PRanks] = {};
  uint32_t* ll_ar_counter[kMaxP2PRanks] = {};
  uint32_t* top1x_seq[kMaxP2PRanks] = {};
  uint32_t* sh_ll_seq[kMaxP2PRanks] = {};
  uint4* topk_direct_buf[kTopkDirectRanks] = {};
  uint32_t* topk_direct_state[kTopkDirectRanks] = {};
  P2PDevTable* dev_tables[kMaxP2PRanks] = {};
  // Set by `p2p_abort`, never cleared: an aborted group is dead. Host-pinned
  // and mapped, read by the spin-waits of every rank; none in a group that runs
  // its collectives on the host.
  uint32_t* abort_word = nullptr;

  // Non-P2P fallback staging buffers (allocated lazily only if !all_p2p).
  void* fallback_stage[kMaxP2PRanks] = {};
  size_t fallback_stage_bytes[kMaxP2PRanks] = {};
  const void* fallback_src_ptrs[kMaxP2PRanks] = {};
  cudaEvent_t fallback_ready_ev[2][kMaxP2PRanks] = {};
  cudaEvent_t fallback_done_ev[2][kMaxP2PRanks] = {};
  CpuBarrier fallback_barrier;

  // Broadcast coordination (parallel P2P cudaMemcpyPeerAsync over NVLink).
  CpuBarrier bcast_barrier;
  void* bcast_root_buf = nullptr;
  int32_t bcast_root_dev = -1;
  size_t bcast_nbytes = 0;
  cudaEvent_t bcast_ready_ev[2][kMaxP2PRanks] = {};
  cudaEvent_t bcast_done_ev[2][kMaxP2PRanks] = {};

  // Copy-engine all-reduce of a host-mapped group; empty until a rank switches it on.
  CopyPath copy_path;

  // Lazy transport-agnostic async AllReduce state (owned & managed in comm_async.cu).
  std::mutex async_ar_mu;
  AsyncAllReduceState* async_ar = nullptr;

  // AllGather & Direct-P2P pointer exchange coordination + graph-safe cache.
  struct P2pPtrPairCache {
    const void* self_p0 = nullptr;
    void* self_p1 = nullptr;
    const void* p0[kMaxP2PRanks] = {};
    void* p1[kMaxP2PRanks] = {};
    bool valid = false;
    bool pinned = false;
  };
  static constexpr int kMaxPtrPairCache = 16;
  std::mutex ptr_cache_mu;
  P2pPtrPairCache ptr_cache[kMaxP2PRanks][kMaxPtrPairCache];
  int32_t ptr_cache_next[kMaxP2PRanks] = {};
  CpuBarrier gather_barrier;
  const void* gather_send_ptrs[kMaxP2PRanks] = {};
  const void* xchg_p0[kMaxP2PRanks] = {};
  void* xchg_p1[kMaxP2PRanks] = {};
  void* xchg_p2[kMaxP2PRanks] = {};
  cudaEvent_t gather_ready_ev[2][kMaxP2PRanks] = {};
  cudaEvent_t gather_done_ev[2][kMaxP2PRanks] = {};

  // Point-to-point Send/Recv mailboxes.
  PairMailbox mailboxes[kMaxP2PRanks][kMaxP2PRanks];

  // Rank `r`'s buffers of the one-launch top-k, zeroed, on the current device.
  cudaError_t make_topk_direct(int32_t r) {
    cudaError_t e = cudaMalloc(&topk_direct_buf[r], kTopkDirectBufBytes);
    if (e == cudaSuccess) e = cudaMemset(topk_direct_buf[r], 0, kTopkDirectBufBytes);
    if (e == cudaSuccess) e = cudaMalloc(&topk_direct_state[r], kTopkDirectStateBytes);
    if (e == cudaSuccess) e = cudaMemset(topk_direct_state[r], 0, kTopkDirectStateBytes);
    return e;
  }

  ~P2PGroup() {
    p2p_async_ar_destroy(*this);
    if (abort_word) (void)cudaFreeHost(abort_word);
    auto free_shared = [&](void* p) {
      if (!p) return;
      if (host_mapped) {
        (void)cudaFreeHost(p);
      } else {
        (void)cudaFree(p);
      }
    };
    for (int32_t r = 0; r < world_size; ++r) {
      detail::ScopedDevice sd(device_ids[r]);
      for (int s = 0; s < 2; ++s) {
        free_shared(stage_in[s][r]);
        free_shared(stage_out[s][r]);
        free_shared(push_buf[s][r]);
        free_shared(pair_buf[s][r]);
        free_shared(ll_ar_buf[s][r]);
        free_shared(ready_flags[s][r]);
        free_shared(gather_flags[s][r]);
        free_shared(pair_flags[s][r]);
        if (bcast_ready_ev[s][r]) (void)cudaEventDestroy(bcast_ready_ev[s][r]);
        if (bcast_done_ev[s][r]) (void)cudaEventDestroy(bcast_done_ev[s][r]);
        if (gather_ready_ev[s][r])
          (void)cudaEventDestroy(gather_ready_ev[s][r]);
        if (gather_done_ev[s][r]) (void)cudaEventDestroy(gather_done_ev[s][r]);
        if (fallback_ready_ev[s][r])
          (void)cudaEventDestroy(fallback_ready_ev[s][r]);
        if (fallback_done_ev[s][r])
          (void)cudaEventDestroy(fallback_done_ev[s][r]);
      }
      if (local_gen[r]) (void)cudaFree(local_gen[r]);
      if (done_counter[r]) (void)cudaFree(done_counter[r]);
      if (push_gen[r]) (void)cudaFree(push_gen[r]);
      if (push_done_counter[r]) (void)cudaFree(push_done_counter[r]);
      if (pair_gen[r]) (void)cudaFree(pair_gen[r]);
      if (pair_done_counter[r]) (void)cudaFree(pair_done_counter[r]);
      if (ll_ar_counter[r]) (void)cudaFree(ll_ar_counter[r]);
      free_shared(top1x_buf[r]);
      if (top1x_seq[r]) (void)cudaFree(top1x_seq[r]);
      free_shared(sh_ll_buf[r]);
      if (sh_ll_seq[r]) (void)cudaFree(sh_ll_seq[r]);
      if (r < kTopkDirectRanks) {
        if (topk_direct_buf[r]) (void)cudaFree(topk_direct_buf[r]);
        if (topk_direct_state[r]) (void)cudaFree(topk_direct_state[r]);
      }
      if (dev_tables[r]) (void)cudaFree(dev_tables[r]);
      if (fallback_stage[r]) (void)cudaFree(fallback_stage[r]);
      copy_path.release_rank(r);
      for (int32_t p = 0; p < world_size; ++p) {
        if (mailboxes[r][p].ready_ev) {
          (void)cudaEventDestroy(mailboxes[r][p].ready_ev);
        }
        if (mailboxes[p][r].done_ev) {
          (void)cudaEventDestroy(mailboxes[p][r].done_ev);
        }
      }
    }
  }
};

// Match the AllReduce size gate, per-rank switch and capture policy. Only
// verified direct PCIe groups can use peer DMA for the standalone exchanges.
inline OnecatStatus p2p_slice_copy_route(OnecatComm comm, size_t bytes,
                                         OnecatStream stream, bool* take) {
  *take = false;
  if (comm->transport != ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P ||
      !detail::unwrap_stream(stream)) {
    return ONECAT_OK;
  }
  const auto st = p2p_copy_path_route(comm, bytes, stream, take);
  if (st != ONECAT_OK) comm->p2p_group->gather_barrier.abort();
  return st;
}

// ---- SM70 PTX system-scope atomic/cache-bypass helpers (zero lmem) ----

static __device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr,
                                                   uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               :
               : "l"(ptr), "r"(val)
               : "memory");
}

static __device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

// A spin-wait reads the group's abort word once per this many failed polls (a
// power of two): on a PCIe group the word lives across the bus, and reading it
// on every poll would load the path the data comes over. A waiting kernel still
// sees the abort long before anyone would notice a hang.
inline constexpr uint32_t kSpinAbortCheckEvery = 1024u;

// Every spin-wait of a group's kernels calls this once per failed poll. It
// counts the miss and, every `kSpinAbortCheckEvery`-th one, traps if a rank
// aborted the group (`p2p_abort`), so the stream synchronisation of the waiting
// rank reports an error instead of hanging. No message from the kernel: a
// printf pulls a stack frame and registers into the all-reduce kernels and its
// output of a trapping kernel does not always reach the host; the aborting rank
// says so.
static __device__ __forceinline__ void spin_miss(const P2PDevTable* tbl,
                                                 uint32_t& misses) {
  if ((++misses & (kSpinAbortCheckEvery - 1u)) == 0u &&
      ld_acquire_sys_u32(tbl->abort_flag) != 0u) {
    __trap();
  }
}

static __device__ __forceinline__ uint4 ld_global_cv_v4_u32(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

static __device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

static __device__ __forceinline__ uint16_t ld_global_cv_u16(const uint16_t* ptr) {
  uint16_t v;
  asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
}

static __device__ __forceinline__ uint8_t ld_global_cv_u8(const uint8_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

static __device__ __forceinline__ void st_volatile_v4_u32(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void st_cg_v4_u32(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void st_cs_v4_u32(uint4* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ uint4 ld_volatile_v4_u32(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

static __device__ __forceinline__ uint2 p2p_ld_u2(const uint8_t* base,
                                                  size_t idx, bool a8) {
  if (a8) return reinterpret_cast<const uint2*>(base)[idx];
  const uint8_t* p = base + (idx << 3);
  return make_uint2(uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                        (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24),
                    uint32_t(p[4]) | (uint32_t(p[5]) << 8) |
                        (uint32_t(p[6]) << 16) | (uint32_t(p[7]) << 24));
}

static __device__ __forceinline__ void p2p_st_u2(uint8_t* base, size_t idx,
                                                 uint2 v, bool a8) {
  if (a8) {
    reinterpret_cast<uint2*>(base)[idx] = v;
    return;
  }
  uint8_t* p = base + (idx << 3);
  p[0] = uint8_t(v.x);
  p[1] = uint8_t(v.x >> 8);
  p[2] = uint8_t(v.x >> 16);
  p[3] = uint8_t(v.x >> 24);
  p[4] = uint8_t(v.y);
  p[5] = uint8_t(v.y >> 8);
  p[6] = uint8_t(v.y >> 16);
  p[7] = uint8_t(v.y >> 24);
}

static __device__ __forceinline__ uint2 p2p_ll_poll(const P2PDevTable* tbl,
                                                    const uint4* addr,
                                                    uint32_t gen) {
  uint4 v = ld_volatile_v4_u32(addr);
  for (uint32_t misses = 0u; v.y != gen || v.w != gen;) {
    spin_miss(tbl, misses);
    v = ld_volatile_v4_u32(addr);
  }
  return make_uint2(v.x, v.z);
}

// Next tag of the per-CTA LL exchange counter. Thread 0 loads it
// once and broadcasts it, so every warp of the CTA uses one tag and slot even
// if thread 0 later stores the tag back before slower warps start. On 32-bit
// wrap, 0xFFFFFFFF (slot 1) advances to 2 (slot 0): tag 0 is the zeroed
// buffer and the slot parity must keep alternating.
static __device__ __forceinline__ uint32_t p2p_ll_next_gen(
    const uint32_t* ag_ptr) {
  __shared__ uint32_t s_gen;
  if (threadIdx.x == 0) {
    const uint32_t gen = ld_global_cv_u32(ag_ptr) + 1u;
    s_gen = (gen == 0u) ? 2u : gen;
  }
  __syncthreads();
  return s_gen;
}

static __device__ __forceinline__ void p2p_zero_ll(void* b0, void* b1,
                                                   size_t off, size_t bytes,
                                                   size_t tid, size_t stride) {
  uint4* z0 = reinterpret_cast<uint4*>(static_cast<uint8_t*>(b0) + off);
  uint4* z1 = reinterpret_cast<uint4*>(static_cast<uint8_t*>(b1) + off);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  for (size_t i = tid; i < (bytes >> 4); i += stride) {
    z0[i] = zero;
    z1[i] = zero;
  }
}

static __device__ __forceinline__ bool push_has_sentinel_u4(uint4 b) {
  constexpr uint32_t kSent2 = 0x7F7F7F7Fu;
  return (__vcmpeq2(b.x, kSent2) | __vcmpeq2(b.y, kSent2) |
          __vcmpeq2(b.z, kSent2) | __vcmpeq2(b.w, kSent2)) != 0u;
}

static __device__ __forceinline__ uint32_t push_escape_u32(uint32_t w) {
  if ((w & 0xFFFFu) == kPushSentinel) {
    w = (w & 0xFFFF0000u) | static_cast<uint32_t>(kPushEscape);
  }
  if ((w >> 16) == kPushSentinel) {
    w = (w & 0x0000FFFFu) | (static_cast<uint32_t>(kPushEscape) << 16);
  }
  return w;
}

static __device__ __forceinline__ uint4 push_escape_sentinel_u4(uint4 b) {
  if (__builtin_expect(push_has_sentinel_u4(b), 0)) {
    b.x = push_escape_u32(b.x);
    b.y = push_escape_u32(b.y);
    b.z = push_escape_u32(b.z);
    b.w = push_escape_u32(b.w);
  }
  return b;
}

static __device__ __forceinline__ __half2 u32_to_half2(uint32_t u) {
  __half2 h;
  memcpy(&h, &u, sizeof(h));
  return h;
}

static __device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
  uint32_t u;
  memcpy(&u, &h, sizeof(u));
  return u;
}

static __device__ __forceinline__ __half u16_to_half(uint16_t u) {
  __half h;
  memcpy(&h, &u, sizeof(h));
  return h;
}

static __device__ __forceinline__ void unpack_u4_to_f8(uint4 v, float& a0, float& a1,
                                                float& a2, float& a3, float& a4,
                                                float& a5, float& a6,
                                                float& a7) {
  const float2 f0 = __half22float2(u32_to_half2(v.x));
  const float2 f1 = __half22float2(u32_to_half2(v.y));
  const float2 f2 = __half22float2(u32_to_half2(v.z));
  const float2 f3 = __half22float2(u32_to_half2(v.w));
  a0 = f0.x;
  a1 = f0.y;
  a2 = f1.x;
  a3 = f1.y;
  a4 = f2.x;
  a5 = f2.y;
  a6 = f3.x;
  a7 = f3.y;
}

static __device__ __forceinline__ void add_u4_to_f8(uint4 v, float& a0, float& a1,
                                             float& a2, float& a3, float& a4,
                                             float& a5, float& a6, float& a7) {
  const float2 f0 = __half22float2(u32_to_half2(v.x));
  const float2 f1 = __half22float2(u32_to_half2(v.y));
  const float2 f2 = __half22float2(u32_to_half2(v.z));
  const float2 f3 = __half22float2(u32_to_half2(v.w));
  a0 += f0.x;
  a1 += f0.y;
  a2 += f1.x;
  a3 += f1.y;
  a4 += f2.x;
  a5 += f2.y;
  a6 += f3.x;
  a7 += f3.y;
}

static __device__ __forceinline__ uint4 pack_f8_to_u4(float a0, float a1, float a2,
                                               float a3, float a4, float a5,
                                               float a6, float a7) {
  uint4 out_v;
  out_v.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
  out_v.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
  out_v.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
  out_v.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
  return out_v;
}

// ---- 1-RTT Zero-Barrier Sentinel-Push LL AllReduce helpers (shared by L1 AR & L2 mHC) ----

template <bool HALF>
static __device__ __forceinline__ uint32_t ll_ar_escape(uint32_t w) {
  if constexpr (HALF) {
    if ((w & 0xFFFFu) == 0xFFFFu) w = (w & 0xFFFF0000u) | 0x7E00u;
    if ((w >> 16) == 0xFFFFu) w = (w & 0x0000FFFFu) | 0x7E000000u;
    return w;
  } else {
    return (w == 0xFFFFFFFFu) ? 0x7FC00000u : w;
  }
}

template <bool HALF>
static __device__ __forceinline__ uint4 ll_ar_escape_u4(uint4 v) {
  v.x = ll_ar_escape<HALF>(v.x);
  v.y = ll_ar_escape<HALF>(v.y);
  v.z = ll_ar_escape<HALF>(v.z);
  v.w = ll_ar_escape<HALF>(v.w);
  return v;
}

template <bool HALF>
static __device__ __forceinline__ bool ll_ar_ready_u4(uint4 v) {
  if constexpr (HALF) {
    return (__vcmpeq2(v.x, 0xFFFFFFFFu) | __vcmpeq2(v.y, 0xFFFFFFFFu) |
            __vcmpeq2(v.z, 0xFFFFFFFFu) | __vcmpeq2(v.w, 0xFFFFFFFFu)) == 0u;
  } else {
    return (v.x != 0xFFFFFFFFu) && (v.y != 0xFFFFFFFFu) &&
           (v.z != 0xFFFFFFFFu) && (v.w != 0xFFFFFFFFu);
  }
}

template <bool HALF>
static __device__ __forceinline__ uint4 ll_ar_poll_peer(const P2PDevTable* tbl,
                                                        const uint4* addr) {
  uint4 v = ld_volatile_v4_u32(addr);
  for (uint32_t misses = 0u; !ll_ar_ready_u4<HALF>(v);) {
    spin_miss(tbl, misses);
    v = ld_volatile_v4_u32(addr);
  }
  return v;
}

template <bool HALF>
static __device__ __forceinline__ uint4 ll_ar_sum2(uint4 v0, uint4 v1) {
  if constexpr (HALF) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
    return pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    return make_uint4(
        __float_as_uint(__uint_as_float(v0.x) + __uint_as_float(v1.x)),
        __float_as_uint(__uint_as_float(v0.y) + __uint_as_float(v1.y)),
        __float_as_uint(__uint_as_float(v0.z) + __uint_as_float(v1.z)),
        __float_as_uint(__uint_as_float(v0.w) + __uint_as_float(v1.w)));
  }
}

template <bool HALF>
static __device__ __forceinline__ uint4 ll_ar_sum4(uint4 v0, uint4 v1, uint4 v2,
                                                   uint4 v3) {
  if constexpr (HALF) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v2, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v3, a0, a1, a2, a3, a4, a5, a6, a7);
    return pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    const float x = __uint_as_float(v0.x) + __uint_as_float(v1.x) +
                    __uint_as_float(v2.x) + __uint_as_float(v3.x);
    const float y = __uint_as_float(v0.y) + __uint_as_float(v1.y) +
                    __uint_as_float(v2.y) + __uint_as_float(v3.y);
    const float z = __uint_as_float(v0.z) + __uint_as_float(v1.z) +
                    __uint_as_float(v2.z) + __uint_as_float(v3.z);
    const float w = __uint_as_float(v0.w) + __uint_as_float(v1.w) +
                    __uint_as_float(v2.w) + __uint_as_float(v3.w);
    return make_uint4(__float_as_uint(x), __float_as_uint(y),
                      __float_as_uint(z), __float_as_uint(w));
  }
}

// Pairwise symmetric FP32 reduction of 4 FP16 uint4 vectors:
//   (v0 + v2) + (v1 + v3) where v_k is rank (self + k) & 3.
// Guarantees 100% bit-identical results across all 4 ranks (commutativity of +)
// while allowing ring-rotated NVLink load issue order (zero incast!).
static __device__ __forceinline__ void reduce4_sym_fp16_u4(
    uint4 v0, uint4 v1, uint4 v2, uint4 v3, float& a0, float& a1, float& a2,
    float& a3, float& a4, float& a5, float& a6, float& a7) {
  float b0, b1, b2, b3, b4, b5, b6, b7;
  unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
  add_u4_to_f8(v2, a0, a1, a2, a3, a4, a5, a6, a7);
  unpack_u4_to_f8(v1, b0, b1, b2, b3, b4, b5, b6, b7);
  add_u4_to_f8(v3, b0, b1, b2, b3, b4, b5, b6, b7);
  a0 += b0;
  a1 += b1;
  a2 += b2;
  a3 += b3;
  a4 += b4;
  a5 += b5;
  a6 += b6;
  a7 += b7;
}

// Sums vector `idx` over the group. `own` is this rank's share, which the
// caller takes from its source buffer in VRAM: without NVLink the staging
// buffers are mapped host memory, and reading the own one back would cross
// PCIe.
template <int WORLD_SIZE>
static __device__ __forceinline__ void p2p_load_reduce_fp16_v4(
    void* const* stage_ptrs, size_t idx, int self, int world_size, uint4 own,
    float& a0, float& a1, float& a2, float& a3, float& a4, float& a5, float& a6,
    float& a7) {
  if constexpr (WORLD_SIZE == 2) {
    const uint4* p1 = reinterpret_cast<const uint4*>(stage_ptrs[self ^ 1]);
    const uint4 v0 = own;
    const uint4 v1 = ld_global_cv_v4_u32(&p1[idx]);
    unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
  } else if constexpr (WORLD_SIZE == 4) {
    const uint4* p1 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 1) & 3]);
    const uint4* p2 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 2) & 3]);
    const uint4* p3 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 3) & 3]);
    const uint4 v0 = own;
    const uint4 v1 = ld_global_cv_v4_u32(&p1[idx]);
    const uint4 v2 = ld_global_cv_v4_u32(&p2[idx]);
    const uint4 v3 = ld_global_cv_v4_u32(&p3[idx]);
    reduce4_sym_fp16_u4(v0, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
  } else if constexpr (WORLD_SIZE == 8) {
    const uint4* p4 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 4) & 7]);
    const uint4* p2 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 2) & 7]);
    const uint4* p6 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 6) & 7]);
    const uint4 v0 = own;
    const uint4 v4 = ld_global_cv_v4_u32(&p4[idx]);
    const uint4 v2 = ld_global_cv_v4_u32(&p2[idx]);
    const uint4 v6 = ld_global_cv_v4_u32(&p6[idx]);
    reduce4_sym_fp16_u4(v0, v2, v4, v6, a0, a1, a2, a3, a4, a5, a6, a7);

    const uint4* p1 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 1) & 7]);
    const uint4* p5 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 5) & 7]);
    const uint4* p3 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 3) & 7]);
    const uint4* p7 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 7) & 7]);
    const uint4 v1 = ld_global_cv_v4_u32(&p1[idx]);
    const uint4 v5 = ld_global_cv_v4_u32(&p5[idx]);
    const uint4 v3 = ld_global_cv_v4_u32(&p3[idx]);
    const uint4 v7 = ld_global_cv_v4_u32(&p7[idx]);
    float b0, b1, b2, b3, b4, b5, b6, b7;
    reduce4_sym_fp16_u4(v1, v3, v5, v7, b0, b1, b2, b3, b4, b5, b6, b7);
    a0 += b0;
    a1 += b1;
    a2 += b2;
    a3 += b3;
    a4 += b4;
    a5 += b5;
    a6 += b6;
    a7 += b7;
  } else {
    a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0.0f;
    for (int p = 0; p < world_size; ++p) {
      const uint4 v = (p == self)
                          ? own
                          : ld_global_cv_v4_u32(&reinterpret_cast<const uint4*>(
                                stage_ptrs[p])[idx]);
      add_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
    }
  }
}

template <int WORLD_SIZE>
static __device__ __forceinline__ void p2p_load_reduce_fp32_v4(
    void* const* stage_ptrs, size_t idx, int self, int world_size, uint4 own,
    float& a0, float& a1, float& a2, float& a3) {
  if constexpr (WORLD_SIZE == 2) {
    const uint4* p1 = reinterpret_cast<const uint4*>(stage_ptrs[self ^ 1]);
    const uint4 v0 = own;
    const uint4 v1 = ld_global_cv_v4_u32(&p1[idx]);
    a0 = __uint_as_float(v0.x) + __uint_as_float(v1.x);
    a1 = __uint_as_float(v0.y) + __uint_as_float(v1.y);
    a2 = __uint_as_float(v0.z) + __uint_as_float(v1.z);
    a3 = __uint_as_float(v0.w) + __uint_as_float(v1.w);
  } else if constexpr (WORLD_SIZE == 4) {
    const uint4* p1 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 1) & 3]);
    const uint4* p2 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 2) & 3]);
    const uint4* p3 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 3) & 3]);
    const uint4 v0 = own;
    const uint4 v1 = ld_global_cv_v4_u32(&p1[idx]);
    const uint4 v2 = ld_global_cv_v4_u32(&p2[idx]);
    const uint4 v3 = ld_global_cv_v4_u32(&p3[idx]);
    a0 = (__uint_as_float(v0.x) + __uint_as_float(v2.x)) +
         (__uint_as_float(v1.x) + __uint_as_float(v3.x));
    a1 = (__uint_as_float(v0.y) + __uint_as_float(v2.y)) +
         (__uint_as_float(v1.y) + __uint_as_float(v3.y));
    a2 = (__uint_as_float(v0.z) + __uint_as_float(v2.z)) +
         (__uint_as_float(v1.z) + __uint_as_float(v3.z));
    a3 = (__uint_as_float(v0.w) + __uint_as_float(v2.w)) +
         (__uint_as_float(v1.w) + __uint_as_float(v3.w));
  } else if constexpr (WORLD_SIZE == 8) {
    const uint4* p4 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 4) & 7]);
    const uint4* p2 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 2) & 7]);
    const uint4* p6 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 6) & 7]);
    const uint4 v0 = own;
    const uint4 v4 = ld_global_cv_v4_u32(&p4[idx]);
    const uint4 v2 = ld_global_cv_v4_u32(&p2[idx]);
    const uint4 v6 = ld_global_cv_v4_u32(&p6[idx]);
    const float q0x = (__uint_as_float(v0.x) + __uint_as_float(v4.x)) +
                      (__uint_as_float(v2.x) + __uint_as_float(v6.x));
    const float q0y = (__uint_as_float(v0.y) + __uint_as_float(v4.y)) +
                      (__uint_as_float(v2.y) + __uint_as_float(v6.y));
    const float q0z = (__uint_as_float(v0.z) + __uint_as_float(v4.z)) +
                      (__uint_as_float(v2.z) + __uint_as_float(v6.z));
    const float q0w = (__uint_as_float(v0.w) + __uint_as_float(v4.w)) +
                      (__uint_as_float(v2.w) + __uint_as_float(v6.w));

    const uint4* p1 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 1) & 7]);
    const uint4* p5 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 5) & 7]);
    const uint4* p3 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 3) & 7]);
    const uint4* p7 =
        reinterpret_cast<const uint4*>(stage_ptrs[(self + 7) & 7]);
    const uint4 v1 = ld_global_cv_v4_u32(&p1[idx]);
    const uint4 v5 = ld_global_cv_v4_u32(&p5[idx]);
    const uint4 v3 = ld_global_cv_v4_u32(&p3[idx]);
    const uint4 v7 = ld_global_cv_v4_u32(&p7[idx]);
    a0 = q0x + ((__uint_as_float(v1.x) + __uint_as_float(v5.x)) +
                (__uint_as_float(v3.x) + __uint_as_float(v7.x)));
    a1 = q0y + ((__uint_as_float(v1.y) + __uint_as_float(v5.y)) +
                (__uint_as_float(v3.y) + __uint_as_float(v7.y)));
    a2 = q0z + ((__uint_as_float(v1.z) + __uint_as_float(v5.z)) +
                (__uint_as_float(v3.z) + __uint_as_float(v7.z)));
    a3 = q0w + ((__uint_as_float(v1.w) + __uint_as_float(v5.w)) +
                (__uint_as_float(v3.w) + __uint_as_float(v7.w)));
  } else {
    a0 = a1 = a2 = a3 = 0.0f;
    for (int p = 0; p < world_size; ++p) {
      const uint4 v = (p == self)
                          ? own
                          : ld_global_cv_v4_u32(&reinterpret_cast<const uint4*>(
                                stage_ptrs[p])[idx]);
      a0 += __uint_as_float(v.x);
      a1 += __uint_as_float(v.y);
      a2 += __uint_as_float(v.z);
      a3 += __uint_as_float(v.w);
    }
  }
}

// Parallel Push-Flag + Local-Poll SM70 P2P block barrier (ported from
// exact_row_reduce.cu): W-1 threads push release flags over NVLink in parallel
// and poll LOCAL flags (zero remote NVLink polling traffic, zero 512-thread
// __threadfence_system()). Requires blockDim.x >= world_size (<= 8).
// The release covers what every thread of the block wrote: __syncthreads puts
// those writes before it in causality order, which is transitive (PTX ISA,
// memory consistency model). A fence of each thread costs 4 to 8 us here.
template <int WORLD_SIZE>
static __device__ __forceinline__ void p2p_block_barrier(
    const P2PDevTable* tbl, uint32_t* const* flags_slot, int self,
    int world_size, uint32_t gen) {
  __syncthreads();
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const int p = static_cast<int>(threadIdx.x);
  if (p < W && p != self) {
    const uint32_t base =
        static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(kMaxP2PRanks);
    st_release_sys_u32(&flags_slot[p][base + static_cast<uint32_t>(self)], gen);
    const uint32_t* my_flag =
        &flags_slot[self][base + static_cast<uint32_t>(p)];
    for (uint32_t misses = 0u;
         static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - gen) < 0;) {
      spin_miss(tbl, misses);
    }
  }
  __syncthreads();
}

static __device__ __forceinline__ void p2p_commit_counter(uint32_t* gen_ptr,
                                                   uint32_t* done_counter,
                                                   uint32_t gen) {
  if (gridDim.x == 1u) {
    if (threadIdx.x == 0) {
      *gen_ptr = gen;
    }
    return;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(done_counter, 1u) == gridDim.x - 1u) {
      *done_counter = 0u;
      *gen_ptr = gen;
      __threadfence();
    }
  }
}

static __device__ __forceinline__ void p2p_commit_generation(const P2PDevTable* tbl,
                                                      uint32_t gen) {
  p2p_commit_counter(tbl->local_gen, tbl->done_counter, gen);
}

static __device__ __forceinline__ float block_reduce_sum(float val) {
  __shared__ float warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  if (lane == 0) {
    warp_sums[warp_id] = val;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total += __shfl_down_sync(0xffffffffu, total, offset);
    }
    if (lane == 0) {
      warp_sums[0] = total;
    }
  }
  __syncthreads();
  const float res = warp_sums[0];
  __syncthreads();
  return res;
}

static __device__ __forceinline__ float sum_sq_u4(uint4 h) {
  const float2 f0 = __half22float2(u32_to_half2(h.x));
  const float2 f1 = __half22float2(u32_to_half2(h.y));
  const float2 f2 = __half22float2(u32_to_half2(h.z));
  const float2 f3 = __half22float2(u32_to_half2(h.w));
  return fmaf(
      f0.x, f0.x,
      fmaf(f0.y, f0.y,
           fmaf(f1.x, f1.x,
                fmaf(f1.y, f1.y,
                     fmaf(f2.x, f2.x,
                          fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)))))));
}

static __device__ __forceinline__ uint4 norm_scale_u4(uint4 x_u4, uint4 w_u4,
                                               float inv_rms,
                                               float weight_bias) {
  const float2 x0 = __half22float2(u32_to_half2(x_u4.x));
  const float2 x1 = __half22float2(u32_to_half2(x_u4.y));
  const float2 x2 = __half22float2(u32_to_half2(x_u4.z));
  const float2 x3 = __half22float2(u32_to_half2(x_u4.w));
  const float2 w0 = __half22float2(u32_to_half2(w_u4.x));
  const float2 w1 = __half22float2(u32_to_half2(w_u4.y));
  const float2 w2 = __half22float2(u32_to_half2(w_u4.z));
  const float2 w3 = __half22float2(u32_to_half2(w_u4.w));
  return pack_f8_to_u4(x0.x * inv_rms * (w0.x + weight_bias),
                       x0.y * inv_rms * (w0.y + weight_bias),
                       x1.x * inv_rms * (w1.x + weight_bias),
                       x1.y * inv_rms * (w1.y + weight_bias),
                       x2.x * inv_rms * (w2.x + weight_bias),
                       x2.y * inv_rms * (w2.y + weight_bias),
                       x3.x * inv_rms * (w3.x + weight_bias),
                       x3.y * inv_rms * (w3.y + weight_bias));
}

inline int32_t choose_ar_blocks(size_t count, int elems_per_thread_step) {
  // With __launch_bounds__(256, 4) (<=64 regs, 0B SMEM), Volta SM70 guarantees
  // >=4 resident CTAs/SM -> up to 64 CTAs are simultaneously resident even inside
  // a 16-SM Restricted Green Context while saturating 80-SM V100 NVLink 2.0!
  constexpr size_t kPartitionSafeMaxBlocks = 64;
  const size_t work = (count + static_cast<size_t>(elems_per_thread_step) - 1) /
                      static_cast<size_t>(elems_per_thread_step);
  const size_t blocks = (work + static_cast<size_t>(kThreadsPerBlock) - 1) /
                        static_cast<size_t>(kThreadsPerBlock);
  return static_cast<int32_t>(
      std::max<size_t>(1, std::min<size_t>(blocks, kPartitionSafeMaxBlocks)));
}

// Caps P2P barrier block count to the active stream's SM budget (4 CTAs/SM at
// <=64 regs, 0B SMEM) so even <16-SM Green Context partitions stay 1-wave
// co-resident and deadlock-free; identical to `choose_ar_blocks` for >=16 SMs.
inline int32_t choose_ar_blocks_for_sms(size_t count, int elems_per_thread_step,
                                        int32_t stream_sms) {
  const int32_t base = choose_ar_blocks(count, elems_per_thread_step);
  if (stream_sms <= 0) return base;
  return std::min<int32_t>(base, std::max<int32_t>(1, stream_sms * 4));
}

inline int32_t choose_norm_threads(int32_t hidden_size, bool vec16) {
  if (vec16) {
    const int32_t vec_h = hidden_size >> 3;
    if (vec_h <= 128) return 128;
    if (vec_h <= 256) return 256;
    return 512;
  }
  if (hidden_size >= 2048) return 512;
  if (hidden_size <= 128) return 128;
  return 256;
}

inline int32_t choose_push_norm_threads(int32_t hidden_size) {
  const int32_t vec_h = hidden_size >> 3;
  if (vec_h <= 128) return 128;
  if (vec_h <= 256) return 256;
  if (vec_h <= 512) return 512;
  if (vec_h <= 640) return 640;  // Exact 1 uint4/thread for H=5120!
  if (vec_h <= 768) return 768;
  return 512;
}

// Internal cross-TU host launcher for 1-stage sentinel-push fused AR+RMSNorm.
OnecatStatus launch_p2p_1stage_push_rms_norm_basic(
    int world_size, int32_t num_tokens, int32_t threads, int32_t stream_sms,
    cudaStream_t cu_stream, const P2PDevTable* tbl, __half* hidden_inout,
    __half* residual_inout, const __half* norm_weight, float eps,
    bool gemma_style, int32_t hidden_size, int self);

// Eagerly force-load each split P2P comm CUDA module on the current device
// during group init so CUDA_MODULE_LOADING=LAZY never invokes cuModuleLoadData
// (which holds libcudart's global lock & syncs the device) while another rank's
// P2P kernel is spin-waiting on the GPU.
// Maps 80 CTAs (0..79) to island-local owner ranks {0, 1, 2, 3} with interleaved
// 2:2:1:1 weighting matching dual-island NVLink bridge bandwidth (0<->4 & 1<->5
// NV2 50 GB/s, 2<->6 & 3<->7 NV1 25 GB/s): 27, 27, 13, 13 CTAs.
static __device__ __forceinline__ int bridge8_owner_local(int cta) {
  const int m = cta % 6;
  return (m < 4) ? (m & 1) : (m - 2);
}

// Dual-island 4-GPU intra-island block barrier (syncs only the 4 ranks in
// `self`'s island `{ib0..ib0+3}` — zero cross-island SYS traffic).
static __device__ __forceinline__ void p2p_island4_barrier(
    const P2PDevTable* tbl, uint32_t* const* flags_slot, int self,
    uint32_t gen) {
  __syncthreads();
  const int ib0 = self & ~3;
  const int local = self & 3;
  const int k = static_cast<int>(threadIdx.x);
  if (k < 4 && k != local) {
    const int p = ib0 | k;
    const uint32_t base =
        static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(kMaxP2PRanks);
    st_release_sys_u32(&flags_slot[p][base + static_cast<uint32_t>(self)], gen);
    const uint32_t* my_flag =
        &flags_slot[self][base + static_cast<uint32_t>(p)];
    for (uint32_t misses = 0u;
         static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - gen) < 0;) {
      spin_miss(tbl, misses);
    }
  }
  __syncthreads();
}

// Dual-island 2-GPU cross-island bridge pair barrier (syncs ONLY `self` and
// `self ^ 4` over their direct NVLink bridge).
static __device__ __forceinline__ void p2p_bridge_pair_barrier(
    const P2PDevTable* tbl, uint32_t* const* flags_slot, int self,
    uint32_t gen) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const int br = self ^ 4;
    const uint32_t base =
        static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(kMaxP2PRanks);
    st_release_sys_u32(&flags_slot[br][base + static_cast<uint32_t>(self)], gen);
    const uint32_t* my_flag =
        &flags_slot[self][base + static_cast<uint32_t>(br)];
    for (uint32_t misses = 0u;
         static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - gen) < 0;) {
      spin_miss(tbl, misses);
    }
  }
  __syncthreads();
}

void preload_comm_allreduce_module(int world_size);
void preload_comm_fused_norm_module(int world_size);
void preload_comm_direct_push_module(int world_size);
void preload_comm_sandwich_norm_module(int world_size);
void preload_comm_prefill_sandwich_module(int world_size);
void preload_comm_bridge8_module();

// Dual-island 8-GPU NVLink bridge collectives (implemented in nvlink_bridge8.cu).
OnecatStatus p2p_bridge8_all_reduce(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t count,
                                    OnecatDtype dtype, OnecatStream stream);
OnecatStatus p2p_bridge8_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                   int32_t root_rank, OnecatStream stream);
OnecatStatus p2p_bridge8_all_gather(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t slice_bytes,
                                    OnecatStream stream);
OnecatStatus p2p_bridge8_barrier(OnecatComm comm, OnecatStream stream);

static __device__ __forceinline__ void st_cg_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

static __device__ __forceinline__ uint4 ld_vol_v4_noclob(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

static __device__ __forceinline__ void st_cg_v4_noclob(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// 1-barrier bit-exact block sum reduction (every warp reduces warp_sums in parallel).
static __device__ __forceinline__ float fast_block_reduce_sum(
    float val, float* warp_sums) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = (static_cast<int>(blockDim.x) + 31) >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  if (lane == 0) {
    warp_sums[warp_id] = val;
  }
  __syncthreads();
  float total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  return total;
}

template <int WORLD_SIZE>
static __device__ __forceinline__ void p2p_recv_peers_and_reset_u4(
    const P2PDevTable* tbl, uint4* self_rx, int p1, int p2, int p3,
    size_t row_u4, int col_i, uint4& v1, uint4& v2, uint4& v3) {
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  const uint4 kEmpty =
      make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
  if constexpr (WORLD_SIZE == 2) {
    uint4* rx1 =
        self_rx + static_cast<size_t>(p1) * kChanStrideU4 + row_u4 + col_i;
    v1 = ld_volatile_v4_u32(rx1);
    for (uint32_t misses = 0u; push_has_sentinel_u4(v1);) {
      spin_miss(tbl, misses);
      v1 = ld_volatile_v4_u32(rx1);
    }
    st_cg_v4_u32(rx1, kEmpty);
  } else {
    uint4* rx1 =
        self_rx + static_cast<size_t>(p1) * kChanStrideU4 + row_u4 + col_i;
    uint4* rx2 =
        self_rx + static_cast<size_t>(p2) * kChanStrideU4 + row_u4 + col_i;
    uint4* rx3 =
        self_rx + static_cast<size_t>(p3) * kChanStrideU4 + row_u4 + col_i;
    v1 = ld_vol_v4_noclob(rx1);
    v2 = ld_vol_v4_noclob(rx2);
    v3 = ld_vol_v4_noclob(rx3);
    if (__builtin_expect(push_has_sentinel_u4(v1) | push_has_sentinel_u4(v2) |
                             push_has_sentinel_u4(v3),
                         0)) {
      uint32_t arrived = 0u;
      if (!push_has_sentinel_u4(v1)) {
        arrived |= 1u;
        st_cg_v4_noclob(rx1, kEmpty);
      }
      if (!push_has_sentinel_u4(v2)) {
        arrived |= 2u;
        st_cg_v4_noclob(rx2, kEmpty);
      }
      if (!push_has_sentinel_u4(v3)) {
        arrived |= 4u;
        st_cg_v4_noclob(rx3, kEmpty);
      }
      for (uint32_t misses = 0u; arrived != 7u;) {
        spin_miss(tbl, misses);
        if ((arrived & 1u) == 0u) {
          v1 = ld_volatile_v4_u32(rx1);
          if (!push_has_sentinel_u4(v1)) {
            arrived |= 1u;
            st_cg_v4_u32(rx1, kEmpty);
          }
        }
        if ((arrived & 2u) == 0u) {
          v2 = ld_volatile_v4_u32(rx2);
          if (!push_has_sentinel_u4(v2)) {
            arrived |= 2u;
            st_cg_v4_u32(rx2, kEmpty);
          }
        }
        if ((arrived & 4u) == 0u) {
          v3 = ld_volatile_v4_u32(rx3);
          if (!push_has_sentinel_u4(v3)) {
            arrived |= 4u;
            st_cg_v4_u32(rx3, kEmpty);
          }
        }
      }
    } else {
      st_cg_v4_noclob(rx1, kEmpty);
      st_cg_v4_noclob(rx2, kEmpty);
      st_cg_v4_noclob(rx3, kEmpty);
    }
  }
}

template <int WORLD_SIZE>
static __device__ __forceinline__ void p2p_recv_reduce_and_reset_u4(
    const P2PDevTable* tbl, uint4* self_rx, int p1, int p2, int p3,
    size_t row_u4, int col_i, uint4 own_esc, float& a0, float& a1, float& a2,
    float& a3, float& a4, float& a5, float& a6, float& a7) {
  uint4 v1, v2, v3;
  p2p_recv_peers_and_reset_u4<WORLD_SIZE>(tbl, self_rx, p1, p2, p3, row_u4,
                                          col_i, v1, v2, v3);
  if constexpr (WORLD_SIZE == 2) {
    unpack_u4_to_f8(own_esc, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    reduce4_sym_fp16_u4(own_esc, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
  }
}

static __device__ __forceinline__ void p2p_commit_push_gen_post_barrier(
    const P2PDevTable* tbl, uint32_t gen) {
  if (threadIdx.x == 0u) {
    if (gridDim.x == 1u) {
      st_cg_u32(tbl->push_gen, gen);
    } else if (atomicAdd(tbl->push_done_counter, 1u) == gridDim.x - 1u) {
      st_cg_u32(tbl->push_done_counter, 0u);
      st_cg_u32(tbl->push_gen, gen);
    }
  }
}

inline constexpr size_t kBcastLlMaxU4 = 131072u;  // 1 MiB payload (8B/u4)

// 1-RTT Zero-Barrier NVLink P2P LL Broadcast (TP2/TP4, <= 1 MiB, 8B-aligned).
// Shares `pair_flags[1][self][64 + blockIdx.x]` and double-buffered
// `pair_buf[0/1] + kAgLlOff` with `p2p_allgather_ll_kernel`/`p2p_alltoall_ll_kernel`.
template <int W>
__global__ __launch_bounds__(kAgLlThreads, 4) void p2p_broadcast_ll_kernel(
    const P2PDevTable* __restrict__ tbl, uint8_t* __restrict__ buf,
    size_t nbytes, int self, int root_rank) {
  static_assert(W == 2 || W == 4);
  static_assert(kBcastLlMaxU4 + static_cast<size_t>(W) * kAgLlBlocks <=
                (kAgLlBytes >> 4));
  uint32_t* ag_ptr = &tbl->pair_flags[1][self][64 + blockIdx.x];
  const uint32_t gen = p2p_ll_next_gen(ag_ptr);
  const uint32_t slot = gen & 1u;
  const size_t tid =
      static_cast<size_t>(blockIdx.x) * kAgLlThreads + threadIdx.x;
  constexpr size_t stride = static_cast<size_t>(kAgLlBlocks) * kAgLlThreads;
  const size_t n8 = nbytes >> 3;
  const bool a8 = ((reinterpret_cast<uintptr_t>(buf) & 7u) == 0u);
  const uint4* my_ag = reinterpret_cast<const uint4*>(
      static_cast<const uint8_t*>(tbl->pair_buf[slot][self]) + kAgLlOff);
  if (self == root_rank) {
    for (size_t i = tid; i < n8; i += stride) {
      const uint2 d = p2p_ld_u2(buf, i, a8);
      const uint4 pkt = make_uint4(d.x, gen, d.y, gen);
#pragma unroll
      for (int step = 1; step < W; ++step) {
        const int p = (self + step < W) ? (self + step) : (self + step - W);
        uint4* pb = reinterpret_cast<uint4*>(
            static_cast<uint8_t*>(tbl->pair_buf[slot][p]) + kAgLlOff);
        st_volatile_v4_u32(pb + i, pkt);
      }
    }
  } else {
    for (size_t i = tid; i < n8; i += stride) {
      p2p_st_u2(buf, i, p2p_ll_poll(tbl, my_ag + i, gen), a8);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const uint4 ack = make_uint4(0u, gen, 0u, gen);
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      uint4* peer_ag = reinterpret_cast<uint4*>(
          static_cast<uint8_t*>(tbl->pair_buf[slot][p]) + kAgLlOff);
      st_volatile_v4_u32(
          peer_ag + kBcastLlMaxU4 + static_cast<size_t>(self) * kAgLlBlocks +
              blockIdx.x,
          ack);
    }
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      (void)p2p_ll_poll(
          tbl,
          my_ag + kBcastLlMaxU4 + static_cast<size_t>(p) * kAgLlBlocks +
              blockIdx.x,
          gen);
    }
    *ag_ptr = gen;
  }
}

}  // namespace onecat::comm

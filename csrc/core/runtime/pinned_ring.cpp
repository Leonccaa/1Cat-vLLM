// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L0 Multi-Buffered Pinned Host Ring for Streaming H2D.
#include "runtime/internal.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

struct OnecatPinnedRingImpl {
  struct Slot {
    void* host_ptr = nullptr;
    cudaEvent_t done_event = nullptr;
    bool in_flight = false;
  };

  int32_t device_id = -1;
  uint32_t num_slots = 0;
  size_t slot_bytes = 0;
  uint32_t next_slot = 0;
  std::mutex mu;
  std::vector<Slot> slots;

  ~OnecatPinnedRingImpl() {
    if (device_id < 0) {
      return;
    }
    onecat::detail::ScopedDevice sd(device_id);
    for (auto& s : slots) {
      if (s.in_flight && s.done_event != nullptr) {
        (void)cudaEventSynchronize(s.done_event);
        s.in_flight = false;
      }
      if (s.done_event != nullptr) {
        (void)cudaEventDestroy(s.done_event);
        s.done_event = nullptr;
      }
      if (s.host_ptr != nullptr) {
        (void)cudaFreeHost(s.host_ptr);
        s.host_ptr = nullptr;
      }
    }
  }
};

extern "C" {

OnecatStatus onecat_pinned_ring_create(OnecatSession sess, uint32_t num_slots,
                                       size_t slot_bytes,
                                       OnecatPinnedRing* out_ring) {
  if (!sess || !out_ring || num_slots == 0 || slot_bytes == 0) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_create: invalid arg (sess=%p, num_slots=%u, "
        "slot_bytes=%zu)",
        static_cast<void*>(sess), num_slots, slot_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ring = nullptr;

  const int dev_id = onecat::detail::unwrap_device(sess);
  onecat::detail::ScopedDevice sd(dev_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatPinnedRingImpl> impl(new (std::nothrow)
                                                 OnecatPinnedRingImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_pinned_ring_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = dev_id;
  impl->num_slots = num_slots;
  impl->slot_bytes = slot_bytes;
  impl->slots.resize(num_slots);

  for (uint32_t i = 0; i < num_slots; ++i) {
    const cudaError_t alloc_err = cudaHostAlloc(
        &impl->slots[i].host_ptr, slot_bytes, cudaHostAllocDefault);
    if (alloc_err != cudaSuccess) {
      return onecat::detail::check_cuda_pinned_alloc(
          alloc_err, "onecat_pinned_ring_create",
          slot_bytes * static_cast<size_t>(i + 1u));
    }
    ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&impl->slots[i].done_event,
                                               cudaEventDisableTiming));
    impl->slots[i].in_flight = false;
  }

  *out_ring = impl.release();
  return ONECAT_OK;
}

void onecat_pinned_ring_destroy(OnecatPinnedRing ring) { delete ring; }

OnecatStatus onecat_pinned_ring_acquire(OnecatPinnedRing ring,
                                        uint32_t* out_slot_idx,
                                        void** out_host_ptr) {
  if (!ring || !out_slot_idx || !out_host_ptr) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_acquire: ring, out_slot_idx, or out_host_ptr is "
        "NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const uint32_t idx = ring->next_slot;
  ring->next_slot = (ring->next_slot + 1u) % ring->num_slots;

  auto& slot = ring->slots[idx];
  if (slot.in_flight) {
    ONECAT_CUDA_CHECK(cudaEventSynchronize(slot.done_event));
    slot.in_flight = false;
  }

  *out_slot_idx = idx;
  *out_host_ptr = slot.host_ptr;
  return ONECAT_OK;
}

OnecatStatus onecat_pinned_ring_submit_h2d(OnecatPinnedRing ring,
                                           uint32_t slot_idx, void* dst_dev,
                                           size_t nbytes, OnecatStream stream) {
  if (!ring || slot_idx >= ring->num_slots) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: invalid ring or slot_idx %u", slot_idx);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes > ring->slot_bytes) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: nbytes %zu exceeds slot_bytes %zu",
        nbytes, ring->slot_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!dst_dev) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: dst_dev is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  auto& slot = ring->slots[slot_idx];
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_dev, slot.host_ptr, nbytes,
                                    cudaMemcpyHostToDevice, cu_stream));
  ONECAT_CUDA_CHECK(cudaEventRecord(slot.done_event, cu_stream));
  slot.in_flight = true;
  return ONECAT_OK;
}

OnecatStatus onecat_pinned_ring_sync_all(OnecatPinnedRing ring) {
  if (!ring) {
    onecat::detail::set_last_error("onecat_pinned_ring_sync_all: ring is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  for (auto& slot : ring->slots) {
    if (slot.in_flight) {
      ONECAT_CUDA_CHECK(cudaEventSynchronize(slot.done_event));
      slot.in_flight = false;
    }
  }
  return ONECAT_OK;
}

}  // extern "C"

// ============================================================================
// Big pinned blocks taken while GPUs work
// ============================================================================
// cudaHostAlloc faults, clears and pins the pages under the driver's lock, and kernels on every GPU
// wait: 172 MiB held them for 100 ms on one V100 and for 364 ms when four ranks did it at once.
// Pages that are touched first only have to be registered: about 6 ms.

namespace {
std::mutex g_prefaulted_mu;
std::unordered_map<void*, size_t>& prefaulted_blocks() {
  static auto* blocks = new std::unordered_map<void*, size_t>();
  return *blocks;
}

// One write a page is enough: the kernel hands them out zeroed. A big block (a KV pool in host RAM) is
// shared out, because on a host whose RAM is full of cached files each page has to be taken back from
// the page cache first. New threads keep the caller's NUMA policy.
void touch_pages(char* base, size_t bytes, size_t page) {
  constexpr size_t kShare = size_t{256} << 20;
  constexpr size_t kMaxThreads = 8;
  const auto touch = [base, page](size_t from, size_t to) {
    for (size_t at = from; at < to; at += page) {
      static_cast<volatile char*>(base)[at] = 0;
    }
  };
  const size_t n = std::clamp<size_t>(bytes / kShare, 1, kMaxThreads);
  const size_t share = bytes / n / page * page;
  size_t from = 0;
  std::vector<std::thread> helpers;
  try {
    helpers.reserve(n);
    for (size_t i = 1; i < n; ++i) {
      helpers.emplace_back(touch, from, from + share);
      from += share;
    }
  } catch (const std::exception&) {
    // No more threads to be had: the rest is done here.
  }
  touch(from, bytes);
  for (auto& helper : helpers) {
    helper.join();
  }
}
}  // namespace

namespace {
bool process_in_systemd_user_slice() noexcept {
  const int fd = open("/proc/self/cgroup", O_RDONLY);
  if (fd < 0) {
    return false;
  }
  char buf[1024];
  const ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);
  if (n <= 0) {
    return false;
  }
  buf[n] = '\0';
  return std::strstr(buf, "user.slice") != nullptr ||
         std::strstr(buf, "/user@") != nullptr;
}
}  // namespace

namespace onecat::detail {
OnecatStatus check_cuda_pinned_alloc(cudaError_t err, const char* op,
                                     size_t requested_bytes) {
  if (err == cudaSuccess) {
    return ONECAT_OK;
  }
  struct rlimit rl{};
  if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY &&
      (static_cast<uint64_t>(rl.rlim_cur) <
           static_cast<uint64_t>(requested_bytes) ||
       err == cudaErrorMemoryAllocation || err == cudaErrorOperatingSystem)) {
    const double req_mib = static_cast<double>(requested_bytes) / (1024.0 * 1024.0);
    const double soft_mib = static_cast<double>(rl.rlim_cur) / (1024.0 * 1024.0);
    const char* fix_hint =
        process_in_systemd_user_slice()
            ? "running under a systemd user slice (unit-level LimitMEMLOCK=infinity is silently ignored without CAP_SYS_RESOURCE): raise the session/system limit via /etc/security/limits.d/ or DefaultLimitMEMLOCK=infinity in /etc/systemd/user.conf, restart user manager, and verify with `grep locked /proc/<pid>/limits`"
            : "raise RLIMIT_MEMLOCK via `LimitMEMLOCK=infinity` (systemd system unit), `ulimit -l unlimited` (shell), or `docker run --ulimit memlock=-1` (Docker), and verify with `grep locked /proc/<pid>/limits`";
    set_last_error(
        "%s: pinned host allocation of %.1f MiB failed (%s: %s) because effective RLIMIT_MEMLOCK is %.1f MiB (%llu B); %s",
        op, req_mib, cudaGetErrorName(err), cudaGetErrorString(err), soft_mib,
        static_cast<unsigned long long>(rl.rlim_cur), fix_hint);
    return (err == cudaErrorMemoryAllocation) ? ONECAT_ERR_OOM
                                              : ONECAT_ERR_CUDA;
  }
  return check_cuda(err, op);
}

cudaError_t release_prefaulted(void* ptr, bool* ours) {
  size_t mapped = 0;
  {
    std::lock_guard<std::mutex> lock(g_prefaulted_mu);
    auto it = prefaulted_blocks().find(ptr);
    *ours = it != prefaulted_blocks().end();
    if (!*ours) {
      return cudaSuccess;
    }
    mapped = it->second;
    prefaulted_blocks().erase(it);
  }
  const cudaError_t err = cudaHostUnregister(ptr);
  (void)munmap(ptr, mapped);
  return err;
}
}  // namespace onecat::detail

extern "C" OnecatStatus onecat_pinned_alloc_prefault(int32_t device_id,
                                                     void** out_ptr,
                                                     size_t bytes) {
  if (out_ptr == nullptr) {
    onecat::detail::set_last_error("onecat_pinned_alloc_prefault: null out_ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (bytes == 0) {
    return ONECAT_OK;
  }
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  if (bytes > SIZE_MAX - page) {
    onecat::detail::set_last_error("onecat_pinned_alloc_prefault: size overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t mapped = (bytes + page - 1) / page * page;
  void* p = mmap(nullptr, mapped, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    onecat::detail::set_last_error("onecat_pinned_alloc_prefault: mmap failed");
    return ONECAT_ERR_OOM;
  }
  touch_pages(static_cast<char*>(p), mapped, page);
  cudaError_t err;
  {
    onecat::detail::ScopedDevice sd(device_id);
    err = sd.err != cudaSuccess
              ? sd.err
              : cudaHostRegister(p, mapped,
                                 cudaHostRegisterPortable | cudaHostRegisterMapped);
    void* on_gpu = nullptr;
    if (err == cudaSuccess &&
        (cudaHostGetDevicePointer(&on_gpu, p, 0) != cudaSuccess || on_gpu != p)) {
      // Kernels are given the host pointer, so it has to be the GPUs' pointer too.
      (void)cudaHostUnregister(p);
      err = cudaErrorNotSupported;
    }
  }
  if (err != cudaSuccess) {
    (void)munmap(p, mapped);
    return onecat::detail::check_cuda_pinned_alloc(
        err, "onecat_pinned_alloc_prefault", mapped);
  }
  std::lock_guard<std::mutex> lock(g_prefaulted_mu);
  prefaulted_blocks()[p] = mapped;
  *out_ptr = p;
  return ONECAT_OK;
}

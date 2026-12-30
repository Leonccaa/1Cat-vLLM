// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Internal C++20/CUDA runtime bridge for L0/L1/L2 translation
// units. Not part of the public C ABI (pure C callers only include
// <onecat/*.h>).
#ifndef ONECAT_RUNTIME_INTERNAL_HPP
#define ONECAT_RUNTIME_INTERNAL_HPP

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

struct OnecatStreamImpl {
  cudaStream_t stream = nullptr;
  int32_t device_id = -1;
  int32_t exec_sm_cap = 0;
  // SM count granted by a CUDA 12.5+ Green Context partition created for this
  // stream: 0 = regular full-device stream (no Green Context), > 0 = known
  // Green Context SM count, < 0 = unknown external stream. Cached at creation
  // so collective launchers never call cuStreamGetGreenCtx on capturing
  // streams (which invalidates CUDA Graph capture with error 900/901 on
  // Driver 550, #2232).
  int32_t green_ctx_sms = 0;
  bool owned = true;
  bool mla_topk_preallocated = false;
  uint32_t* mla_topk_part_hist = nullptr;
  uint32_t* mla_topk_meta = nullptr;
  // Fork/join resources of this stream (see alloc_stream_branch): either all
  // three exist or none. Streams that never get them (copy and comm streams,
  // SM partition streams) cannot branch: a plain second stream would leave a
  // partition.
  cudaStream_t branch_stream = nullptr;
  cudaEvent_t branch_fork = nullptr;
  cudaEvent_t branch_join = nullptr;
  // kToHostBytes of page-locked memory that copies to ordinary memory go
  // through, one copy at a time (see onecat_memcpy_d2h_async). Made with the
  // stream: making it later could wait for the GPU inside the driver.
  void* to_host = nullptr;
  std::mutex to_host_mu;
};

namespace onecat::detail {

// 32 MiB pre-allocated workspace per DeviceSession for cuBLAS / cuBLASLt.
inline constexpr size_t kCublasWorkspaceBytes = 32ull * 1024ull * 1024ull;

// Per-session deterministic Split-K scratch for tiny-N FP16 HMMA (128 KiB + 256 B).
// Eliminates process-global __device__ BSS contention across concurrent Mini-PD sessions.
inline constexpr size_t kFp16TinyNPartialElems = 64ull * 8ull * 64ull;
inline constexpr size_t kFp16TinyNDoneElems = 64ull;

// Per-stream Multi-CTA MLA Indexer Top-K scratch (1.25 MiB + 1 KiB).
// Eliminates process-global __device__ BSS contention across concurrent Mini-PD
// streams while staying 100% CUDA-Graph safe (pre-allocated on session compute
// and SM-partition streams).
inline constexpr int32_t kMlaTopkMctaMaxRows = 64;
inline constexpr int32_t kMlaTopkMctaSplits = 20;
inline constexpr size_t kMlaTopkMctaPartHistElems =
    2ull * static_cast<size_t>(kMlaTopkMctaMaxRows) *
    static_cast<size_t>(kMlaTopkMctaSplits) * 256ull;
inline constexpr size_t kMlaTopkMctaMetaElems =
    static_cast<size_t>(kMlaTopkMctaMaxRows) * 8ull;

void set_last_error(const char* fmt, ...);

// Frees memory of onecat_vram_alloc_paged; false when `ptr` is not such memory.
bool free_paged_vram(void* ptr);

// For the libraries whose NVFP4 MoE kernels read the FP8 raster of the block
// scales only: any other scale_format is refused instead of being read as FP8
// bytes.
inline bool nvfp4_scales_are_fp8(int32_t scale_format, const char* entry) {
  if (scale_format == ONECAT_NVFP4_SCALES_FP8) return true;
  set_last_error("%s: this library reads the FP8 scale raster only, got scale_format %d",
                 entry, static_cast<int>(scale_format));
  return false;
}

OnecatStatus check_cuda(cudaError_t err, const char* file, int line = 0);
OnecatStatus check_cublas(cublasStatus_t st, const char* file, int line = 0);

// Number of SMs of `device`, asked of the driver once per device; a device that cannot be queried
// is an error, not a guessed count.
OnecatStatus device_sm_count(int device, int32_t* out_sms);

cudaStream_t unwrap_stream(OnecatStream s);
int unwrap_stream_device(OnecatStream s);
int32_t unwrap_stream_exec_sm_cap(OnecatStream s);
int32_t unwrap_stream_green_ctx_sms(OnecatStream s);
int unwrap_device(OnecatSession s);
cublasHandle_t unwrap_cublas(OnecatSession s);
cublasLtHandle_t unwrap_cublaslt(OnecatSession s);
void* unwrap_cublas_ws(OnecatSession s, size_t* out_bytes);
void unwrap_fp16_tiny_n_scratch(OnecatSession s, float** out_partial,
                                unsigned int** out_done);
OnecatStatus alloc_mla_topk_mcta_scratch(OnecatStreamImpl& s);
void free_mla_topk_mcta_scratch(OnecatStreamImpl& s) noexcept;
void unwrap_mla_topk_mcta_scratch(OnecatStream s, uint32_t** out_hist,
                                  uint32_t** out_meta);

// A second stream plus a fork and a join event for `s`, so one operation can
// run two independent halves concurrently, also inside CUDA graph capture. They
// are created together with the stream (never during a capture); a stream is
// only ever enqueued to by one thread at a time, so they need no lock.
struct StreamBranch {
  cudaStream_t stream;
  cudaEvent_t fork;
  cudaEvent_t join;
};
OnecatStatus alloc_stream_branch(OnecatStreamImpl& s);
void free_stream_branch(OnecatStreamImpl& s) noexcept;
// The resources of `s`; `stream` is nullptr when `s` is the default stream
// (NULL) or has none.
StreamBranch stream_branch(OnecatStream s);

// The page-locked memory of `s` for copies to ordinary memory.
inline constexpr size_t kToHostBytes = size_t{1} << 20;
OnecatStatus alloc_to_host(OnecatStreamImpl& s);
void free_to_host(OnecatStreamImpl& s) noexcept;

// One-time init check for ONECAT_DISABLE_NVLINK=1 (simulates PCIe-only topology
// on NVLink hardware and provides an explicit escape hatch on flaky PCIe/ACS hosts).
bool is_nvlink_disabled_by_env() noexcept;

// True when this process already holds the primary context of `device`
// (driver API; creates no context).
OnecatStatus primary_context_active(int device, bool* out_active);

// RAII device switcher so multi-GPU calls on one host thread never leak device
// state. It restores the previous device only when this process already holds
// that device's primary context: a thread that never chose a device has the
// implicit default device 0 current, and cudaSetDevice(0) creates the primary
// context of card 0 (CUDA 12), so restoring it would put a context and its
// VRAM on card 0 in every process that touches any other card. Such a thread
// stays on the first device it touched.
struct ScopedDevice {
  int prev_device = -1;
  bool switched = false;
  bool restore_prev = false;
  cudaError_t err = cudaSuccess;

  explicit ScopedDevice(int target_device) noexcept {
    if (target_device < 0) {
      return;
    }
    int cur = -1;
    err = cudaGetDevice(&cur);
    if (err != cudaSuccess) {
      // Clear sticky error if no device was bound yet and bind directly.
      (void)cudaGetLastError();
      err = cudaSetDevice(target_device);
      return;
    }
    if (cur != target_device) {
      bool prev_has_context = false;
      if (primary_context_active(cur, &prev_has_context) != ONECAT_OK) {
        err = cudaErrorInitializationError;
        return;
      }
      err = cudaSetDevice(target_device);
      if (err == cudaSuccess) {
        prev_device = cur;
        restore_prev = prev_has_context;
        switched = true;
      }
    }
  }

  ~ScopedDevice() noexcept {
    if (switched && restore_prev && prev_device >= 0) {
      (void)cudaSetDevice(prev_device);
    }
  }

  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;
};

// Unregisters and unmaps memory of onecat_pinned_alloc_prefault; *ours is false for any other pointer.
cudaError_t release_prefaulted(void* ptr, bool* ours);

// Reports a pinned-host CUDA allocation/registration failure, appending an
// actionable RLIMIT_MEMLOCK diagnostic when the effective memlock limit is below
// the requested byte count (system unit vs systemd --user unit vs Docker).
OnecatStatus check_cuda_pinned_alloc(cudaError_t err, const char* op,
                                     size_t requested_bytes);

}  // namespace onecat::detail

#define ONECAT_CUDA_CHECK(expr)                                             \
  do {                                                                      \
    cudaError_t _onecat_err = (expr);                                       \
    if (_onecat_err != cudaSuccess) {                                       \
      return ::onecat::detail::check_cuda(_onecat_err, __FILE__, __LINE__); \
    }                                                                       \
  } while (0)

#define ONECAT_CUBLAS_CHECK(expr)                                            \
  do {                                                                       \
    cublasStatus_t _onecat_st = (expr);                                      \
    if (_onecat_st != CUBLAS_STATUS_SUCCESS) {                               \
      return ::onecat::detail::check_cublas(_onecat_st, __FILE__, __LINE__); \
    }                                                                        \
  } while (0)

#endif  // ONECAT_RUNTIME_INTERNAL_HPP

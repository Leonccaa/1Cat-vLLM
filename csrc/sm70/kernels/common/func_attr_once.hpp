// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
// L0/L2 shared: a per-kernel function attribute, applied once per device.
//
// `cudaFuncSetAttribute` is a per-device setting that is only needed before the first launch of a
// kernel on a device. `FuncAttrOnce` holds the "done" bit of every device for ONE kernel (one
// instance per kernel, usually a function-local static): the attribute is set under a lock, the
// result is checked, and the bit is set only after the attribute was applied, so a failed call is
// reported (and its error cleared from the runtime) and retried instead of being remembered as done.
#pragma once

#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace onecat::sm70 {

class FuncAttrOnce {
 public:
  // Applies the preferred shared memory carveout `carveout_percent` to `kernel` on `device`, once.
  // A failing runtime call is returned as its status with `op_name` in the message. Devices past 31
  // have no done bit and are configured on every call.
  OnecatStatus ensure_carveout(const void* kernel, int device, int carveout_percent,
                               const char* op_name) {
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (done_mask_.load(std::memory_order_acquire) & bit) != 0u) {
      return ONECAT_OK;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (bit != 0u && (done_mask_.load(std::memory_order_relaxed) & bit) != 0u) {
      return ONECAT_OK;
    }
    const OnecatStatus status = onecat::detail::check_cuda(
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             carveout_percent),
        op_name);
    if (status != ONECAT_OK) {
      // The failed call left its error as the runtime's last error; a retry must not hand it to
      // the launch check that follows the successful attempt.
      (void)cudaGetLastError();
      return status;
    }
    done_mask_.fetch_or(bit, std::memory_order_release);
    return ONECAT_OK;
  }

 private:
  std::mutex mutex_;
  std::atomic<uint32_t> done_mask_{0u};
};

}  // namespace onecat::sm70

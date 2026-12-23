// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L0 Runtime ABI version & thread-local error state.
#include "runtime/internal.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace {

constexpr size_t kErrorBufBytes = 1024;
thread_local char g_last_error[kErrorBufBytes] = {};

const char* cublas_status_name(cublasStatus_t st) noexcept {
  switch (st) {
    case CUBLAS_STATUS_SUCCESS:
      return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:
      return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:
      return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:
      return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR:
      return "CUBLAS_STATUS_LICENSE_ERROR";
    default:
      return "CUBLAS_STATUS_UNKNOWN";
  }
}

}  // namespace

namespace onecat::detail {

void set_last_error(const char* fmt, ...) {
  if (!fmt) {
    g_last_error[0] = '\0';
    return;
  }
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_last_error, kErrorBufBytes, fmt, ap);
  va_end(ap);
  g_last_error[kErrorBufBytes - 1] = '\0';
}

OnecatStatus check_cuda(cudaError_t err, const char* file, int line) {
  if (err == cudaSuccess) {
    return ONECAT_OK;
  }
  const char* name = cudaGetErrorName(err);
  const char* desc = cudaGetErrorString(err);
  if (line > 0) {
    set_last_error("CUDA error %d (%s) at %s:%d: %s", static_cast<int>(err),
                   name ? name : "unknown", file ? file : "<unknown>", line,
                   desc ? desc : "");
  } else {
    set_last_error("CUDA error %d (%s) in %s: %s", static_cast<int>(err),
                   name ? name : "unknown", file ? file : "<unknown>",
                   desc ? desc : "");
  }
  switch (err) {
    case cudaErrorMemoryAllocation:
      return ONECAT_ERR_OOM;
    case cudaErrorInvalidValue:
    case cudaErrorInvalidDevice:
    case cudaErrorInvalidDevicePointer:
      return ONECAT_ERR_INVALID_ARG;
    case cudaErrorNotSupported:
      return ONECAT_ERR_UNSUPPORTED;
    default:
      return ONECAT_ERR_CUDA;
  }
}

OnecatStatus check_cublas(cublasStatus_t st, const char* file, int line) {
  if (st == CUBLAS_STATUS_SUCCESS) {
    return ONECAT_OK;
  }
  if (line > 0) {
    set_last_error("cuBLAS error %d (%s) at %s:%d", static_cast<int>(st),
                   cublas_status_name(st), file ? file : "<unknown>", line);
  } else {
    set_last_error("cuBLAS error %d (%s) in %s", static_cast<int>(st),
                   cublas_status_name(st), file ? file : "<unknown>");
  }
  switch (st) {
    case CUBLAS_STATUS_ALLOC_FAILED:
      return ONECAT_ERR_OOM;
    case CUBLAS_STATUS_INVALID_VALUE:
      return ONECAT_ERR_INVALID_ARG;
    case CUBLAS_STATUS_NOT_SUPPORTED:
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return ONECAT_ERR_UNSUPPORTED;
    default:
      return ONECAT_ERR_CUDA;
  }
}

OnecatStatus device_sm_count(int device, int32_t* out_sms) {
  // Launchers shape their grid by it on every call and the count of a device
  // is fixed: the first answer per device is kept.
  constexpr int kRememberedDevices = 64;
  static std::atomic<int32_t> remembered[kRememberedDevices];
  std::atomic<int32_t>* const slot =
      device >= 0 && device < kRememberedDevices ? &remembered[device]
                                                 : nullptr;
  if (slot != nullptr) {
    const int32_t known = slot->load(std::memory_order_relaxed);
    if (known > 0) {
      *out_sms = known;
      return ONECAT_OK;
    }
  }
  int sms = 0;
  const OnecatStatus status = check_cuda(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
      "device_sm_count");
  if (status != ONECAT_OK) {
    // Report the failure through the status only; do not leave it as the runtime's last error.
    (void)cudaGetLastError();
    return status;
  }
  if (sms <= 0) {
    set_last_error("device_sm_count: device %d reports %d multiprocessors",
                   device, sms);
    return ONECAT_ERR_CUDA;
  }
  *out_sms = static_cast<int32_t>(sms);
  if (slot != nullptr) {
    slot->store(*out_sms, std::memory_order_relaxed);
  }
  return ONECAT_OK;
}

}  // namespace onecat::detail

extern "C" {

uint32_t onecat_abi_version(void) { return ONECAT_ABI_VERSION; }


const char* onecat_last_error(void) { return g_last_error; }

void onecat_clear_error(void) { g_last_error[0] = '\0'; }

}  // extern "C"

// SPDX-License-Identifier: Apache-2.0
// Contributed by Peuqui. License header updated by 1CatAI. See NOTICE.
// 1Cat-vLLM 2.0.0 — L1 SM count visible to a stream, shared by the NVLink fused-collective launchers.
#include "comm/nvlink_comm_common.cuh"
#include "runtime/internal.hpp"

#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace onecat::comm {

namespace {

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
constexpr int32_t kMinGreenCtxDriverVersion = 12050;

std::mutex g_raw_stream_sms_mu;
std::unordered_map<uintptr_t, int32_t> g_raw_stream_sms_cache;
#endif

}  // namespace

// Query the exact hardware SM count visible to `cu_stream` (supports CUDA 12.5+
// Green Context SM partitions via dlopen("libcuda.so.1"), zero link-time
// dependency on libcuda.so). Never invokes cuStreamGetGreenCtx on drivers
// older than 12.5 (e.g. Driver 550 / API 12040) or while `cu_stream` is
// actively capturing a CUDA Graph (#2232). The device's full SM count comes
// from the device query; a device that cannot be queried is an error, not a
// guessed count.
OnecatStatus query_stream_sm_count(int32_t device_id, cudaStream_t cu_stream,
                                   int32_t* out_sms) {
  int32_t dev_sms = 0;
  const OnecatStatus status =
      onecat::detail::device_sm_count(device_id, &dev_sms);
  if (status != ONECAT_OK) {
    return status;
  }
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  using DriverGetVersionFn = CUresult (*)(int*);
  using StreamGetGreenCtxFn = CUresult (*)(CUstream, CUgreenCtx*);
  using GreenCtxGetDevResourceFn =
      CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
  struct GreenQueryApi {
    int32_t driver_version = 0;
    StreamGetGreenCtxFn stream_get_green_ctx = nullptr;
    GreenCtxGetDevResourceFn green_ctx_get_dev_resource = nullptr;
  };
  static std::once_flag once;
  static GreenQueryApi api;
  std::call_once(once, []() {
    int drv_ver = 0;
    if (cudaDriverGetVersion(&drv_ver) != cudaSuccess || drv_ver <= 0) {
      (void)cudaGetLastError();
      drv_ver = 0;
    }
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) {
      h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (h != nullptr) {
      if (drv_ver <= 0) {
        auto get_ver = reinterpret_cast<DriverGetVersionFn>(
            dlsym(h, "cuDriverGetVersion"));
        if (get_ver != nullptr && get_ver(&drv_ver) != CUDA_SUCCESS) {
          drv_ver = 0;
        }
      }
      api.driver_version = static_cast<int32_t>(drv_ver);
      if (api.driver_version >= kMinGreenCtxDriverVersion) {
        api.stream_get_green_ctx = reinterpret_cast<StreamGetGreenCtxFn>(
            dlsym(h, "cuStreamGetGreenCtx"));
        api.green_ctx_get_dev_resource =
            reinterpret_cast<GreenCtxGetDevResourceFn>(
                dlsym(h, "cuGreenCtxGetDevResource"));
      }
    } else {
      api.driver_version = static_cast<int32_t>(drv_ver);
    }
  });
  if (cu_stream != nullptr && api.driver_version >= kMinGreenCtxDriverVersion &&
      api.stream_get_green_ctx != nullptr &&
      api.green_ctx_get_dev_resource != nullptr) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(cu_stream);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(cu_stream, &cap_status);
    if (cap_err != cudaSuccess) {
      (void)cudaGetLastError();
      *out_sms = std::min<int32_t>(dev_sms, 16);
      return ONECAT_OK;
    }
    if (cap_status != cudaStreamCaptureStatusNone) {
      std::lock_guard<std::mutex> lk(g_raw_stream_sms_mu);
      const auto it = g_raw_stream_sms_cache.find(key);
      if (it != g_raw_stream_sms_cache.end() && it->second > 0) {
        *out_sms = std::min<int32_t>(dev_sms, it->second);
      } else {
        *out_sms = std::min<int32_t>(dev_sms, 16);
      }
      return ONECAT_OK;
    }
    CUgreenCtx gctx = nullptr;
    int32_t resolved_sms = std::min<int32_t>(dev_sms, 16);
    if (api.stream_get_green_ctx(reinterpret_cast<CUstream>(cu_stream),
                                 &gctx) == CUDA_SUCCESS) {
      if (gctx != nullptr) {
        CUdevResource res{};
        if (api.green_ctx_get_dev_resource(gctx, &res,
                                           CU_DEV_RESOURCE_TYPE_SM) ==
                CUDA_SUCCESS &&
            res.sm.smCount > 0u) {
          resolved_sms = static_cast<int32_t>(res.sm.smCount);
        }
      } else {
        resolved_sms = dev_sms;
      }
    }
    {
      std::lock_guard<std::mutex> lk(g_raw_stream_sms_mu);
      g_raw_stream_sms_cache[key] = resolved_sms;
    }
    *out_sms = resolved_sms;
    return ONECAT_OK;
  }
#else
  (void)cu_stream;
#endif
  *out_sms = dev_sms;
  return ONECAT_OK;
}

OnecatStatus query_onecat_stream_sm_count(int32_t device_id,
                                          OnecatStream stream,
                                          int32_t* out_sms) {
  int32_t dev_sms = 0;
  const OnecatStatus dev_st =
      onecat::detail::device_sm_count(device_id, &dev_sms);
  if (dev_st != ONECAT_OK) return dev_st;

  int32_t sms = dev_sms;
  const int32_t green_sms = onecat::detail::unwrap_stream_green_ctx_sms(stream);
  if (green_sms > 0) {
    if (green_sms < sms) sms = green_sms;
  } else if (green_sms < 0) {
    const OnecatStatus st = query_stream_sm_count(
        device_id, onecat::detail::unwrap_stream(stream), &sms);
    if (st != ONECAT_OK) return st;
  }
  const int32_t cap = onecat::detail::unwrap_stream_exec_sm_cap(stream);
  if (cap > 0 && cap < sms) sms = cap;
  *out_sms = sms;
  return ONECAT_OK;
}

}  // namespace onecat::comm

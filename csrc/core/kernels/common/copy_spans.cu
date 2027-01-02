// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_copy_spans_async: many spans of memory copied in one launch.
//
// The live tail of a window KV cache lies in up to four arrays a layer, in one
// or two runs each. Saving or restoring it span by span takes 176 to 352 copy
// commands for the 39 window layers of Muse Glimmer and the 5 of its drafter,
// each of which costs the launching thread and the copy engine more than its
// bytes do.
#include <cuda_runtime.h>

#include <cstdint>

#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kMaxSpans = 160;  // of a launch: its arguments take 4 KB at most
constexpr int kThreads = 256;
constexpr int kLoads = 8;  // of a thread on their way together
constexpr size_t kWord = sizeof(uint4);
constexpr uint32_t kPiece = kThreads * kLoads;  // words a block copies

struct CopySpansArgs {
  uint4* dst[kMaxSpans];
  const uint4* src[kMaxSpans];
  uint32_t words[kMaxSpans];
  uint32_t end[kMaxSpans];  // pieces of the spans up to this one
  int32_t spans;
};
static_assert(sizeof(CopySpansArgs) <= 4096);

// Block x copies piece x.
__global__ __launch_bounds__(kThreads) void copy_spans_kernel(
    const __grid_constant__ CopySpansArgs a) {
  const uint32_t piece = blockIdx.x;
  int at = 0, last = a.spans - 1;
  while (at < last) {
    const int mid = (at + last) >> 1;
    if (piece < a.end[mid]) {
      last = mid;
    } else {
      at = mid + 1;
    }
  }
  const uint32_t words = a.words[at];
  const uint32_t first =
      (piece - (at > 0 ? a.end[at - 1] : 0u)) * kPiece + threadIdx.x;
  const uint4* const src = a.src[at] + first;
  uint4* const dst = a.dst[at] + first;
  uint4 v[kLoads];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    if (first + i * kThreads < words) v[i] = src[i * kThreads];
  }
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    if (first + i * kThreads < words) dst[i * kThreads] = v[i];
  }
}

}  // namespace

extern "C" OnecatStatus onecat_copy_spans_async(void* const* dst_dev,
                                                const void* const* src_dev,
                                                const size_t* nbytes,
                                                int32_t count,
                                                OnecatStream stream) {
  if (count <= 0) return ONECAT_OK;
  if (!dst_dev || !src_dev || !nbytes) {
    onecat::detail::set_last_error("onecat_copy_spans_async: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  for (int i = 0; i < count; ++i) {
    if (nbytes[i] > 0 && (!dst_dev[i] || !src_dev[i])) {
      onecat::detail::set_last_error("onecat_copy_spans_async: null span");
      return ONECAT_ERR_INVALID_ARG;
    }
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);

  CopySpansArgs a{};
  const auto launch = [&]() -> OnecatStatus {
    if (a.spans > 0) {
      copy_spans_kernel<<<a.end[a.spans - 1], kThreads, 0, cs>>>(a);
      ONECAT_CUDA_CHECK(cudaGetLastError());
    }
    a.spans = 0;
    return ONECAT_OK;
  };
  for (int i = 0; i < count; ++i) {
    const size_t bytes = nbytes[i];
    if (bytes == 0) continue;
    if ((reinterpret_cast<uintptr_t>(dst_dev[i]) |
         reinterpret_cast<uintptr_t>(src_dev[i]) | bytes) %
                kWord !=
            0 ||
        bytes / kWord > UINT32_MAX) {
      // Not in whole words: by itself.
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_dev[i], src_dev[i], bytes,
                                        cudaMemcpyDeviceToDevice, cs));
      continue;
    }
    const uint32_t words = static_cast<uint32_t>(bytes / kWord);
    const uint32_t before = a.spans > 0 ? a.end[a.spans - 1] : 0u;
    a.dst[a.spans] = static_cast<uint4*>(dst_dev[i]);
    a.src[a.spans] = static_cast<const uint4*>(src_dev[i]);
    a.words[a.spans] = words;
    a.end[a.spans] = before + (words + kPiece - 1) / kPiece;
    if (++a.spans == kMaxSpans) {
      const OnecatStatus st = launch();
      if (st != ONECAT_OK) return st;
    }
  }
  return launch();
}

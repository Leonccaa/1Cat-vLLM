// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: the kernel switch of the latent MLA attention entry, for the
// libraries with a tensor-core kernel: that kernel for batches, the scalar
// kernel while its split-K launch is the faster one (`scalar_is_faster`).

#pragma once

#include "kernels/attention/mla_latent_int8_entry.cuh"
#include "kernels/attention/mla_latent_int8_tc.cuh"

namespace onecat::mla_detail {

// Vector width of the tensor-core kernels' loads of the cache rows and (Turing) of q; the scalar
// kernel loads 8 and 4 bytes. A call with one of the two pointers off that grid stays on it.
constexpr uintptr_t kTcLoadBytes = 16;

inline bool tc_aligned(const OnecatMlaLatentInt8Desc& desc) {
  return ((reinterpret_cast<uintptr_t>(desc.q_fp16) |
           reinterpret_cast<uintptr_t>(desc.comp_cache_i8)) % kTcLoadBytes) == 0;
}

// CTAs per SM of the scalar split-K launch up to which the scalar kernel is the faster one. The
// launch cuts every token's key list into parts for one CTA of 8 heads each: with kScalarSplits
// parts (3 to 8 tokens) it is faster up to one CTA per SM, with the finer split of one and two
// tokens (half as long a part) up to three; the next CTA costs it more than the tensor-core
// kernel takes. Measured in tests/bench_mla_latent_tc.cu, tables "the entry's switch" (8 to 96
// heads, 1 to 8 tokens) and "one and two tokens at the edge", on 80 and 72 SMs.
constexpr int64_t kScalarFasterCtasPerSm = 1;
constexpr int64_t kScalarFasterCtasPerSmFine = 3;

// Where the scalar launch does not split (more than kScalarSplitMaxTokens tokens, no workspace)
// the tensor-core kernel is the faster one throughout (table "the scalar kernel without split-K").
inline bool scalar_is_faster(const ScalarAttnLaunch& launch, int32_t sm_count) {
  const int32_t splits = v41_mla_scalar_splits(launch);
  if (splits == 1) {
    return false;
  }
  const int64_t head_groups = (launch.num_q_heads + kScalarCtaHeads - 1) / kScalarCtaHeads;
  const int64_t ctas_per_sm =
      splits > kScalarSplits ? kScalarFasterCtasPerSmFine : kScalarFasterCtasPerSm;
  return launch.num_tokens * head_groups * splits <= ctas_per_sm * sm_count;
}

inline OnecatStatus v41_mla_latent_int8_switched(const OnecatMlaLatentInt8Desc& desc,
                                                 const ScalarAttnLaunch& launch,
                                                 cudaStream_t cu_stream) {
  // The entry made the launch device current.
  int dev = 0;
  OnecatStatus st = onecat::detail::check_cuda(cudaGetDevice(&dev),
                                               "onecat_attn_mla_latent_int8");
  if (st != ONECAT_OK) return st;
  int32_t sm_count = 0;
  st = onecat::detail::device_sm_count(dev, &sm_count);
  if (st != ONECAT_OK) return st;
  if (tc_aligned(desc) && !scalar_is_faster(launch, sm_count)) {
    return mla_latent_int8_tc_launch(
        make_latent_tc_args(desc), dev, cu_stream);
  }
  return v41_mla_latent_int8_scalar(desc, launch, cu_stream);
}

}  // namespace onecat::mla_detail

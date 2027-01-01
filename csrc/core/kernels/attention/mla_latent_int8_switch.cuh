// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: the kernel switch of the latent MLA attention entry, for the
// libraries with a tensor-core kernel: that kernel for every call, split over
// the key list for up to kTcSplitMaxTokens tokens (`tc_split_parts`); the scalar
// kernel only for q or cache rows off its load grid.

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

// Parts the tensor-core kernel cuts every token's key list into (`mla_latent_int8_tc.cuh`). A
// row's bytes follow from this count, so it comes from the heads, the device and the workspace,
// never from the number of tokens: row i of a 1-token call and of an 8-token call are the same
// bytes. The workspace has to hold the partial results of kTcSplitMaxTokens tokens; where it does
// not, the count shrinks. 1 (no split) for more tokens, without room for two parts, for a workspace
// off the kernels' 16-byte grid and where not even the longest list would be cut.
inline int32_t tc_split_parts(const OnecatMlaLatentInt8Desc& desc, int32_t sm_count) {
  if (desc.num_tokens > kTcSplitMaxTokens || desc.workspace == nullptr ||
      reinterpret_cast<uintptr_t>(desc.workspace) % kTcLoadBytes != 0) {
    return 1;
  }
  int32_t parts = mla_latent_int8_tc_max_parts(desc.num_q_heads, sm_count);
  while (parts > 1 && tc_partials_bytes(kTcSplitMaxTokens, desc.num_q_heads, parts) >
                          desc.workspace_bytes) {
    --parts;
  }
  const TcPartsOf table = tc_parts_of(parts, desc.num_q_heads, sm_count);
  return table(kTcListSteps * kTcPartChunks) > 1 ? parts : 1;
}

inline OnecatStatus v41_mla_latent_int8_tc(const OnecatMlaLatentInt8Desc& desc, int32_t parts,
                                           int dev, cudaStream_t cu_stream) {
  const MlaLatentTcArgs args = make_latent_tc_args(desc);
  if (parts == 1) {
    return mla_latent_int8_tc_launch(args, dev, cu_stream);
  }
  return mla_latent_int8_tc_split_launch(
      args, tc_partials(desc.workspace, desc.num_tokens, desc.num_q_heads, parts), dev, cu_stream);
}

inline OnecatStatus v41_mla_latent_int8_switched(const OnecatMlaLatentInt8Desc& desc,
                                                 const ScalarAttnLaunch& launch,
                                                 cudaStream_t cu_stream) {
  if (!tc_aligned(desc)) {
    return v41_mla_latent_int8_scalar(desc, launch, cu_stream);
  }
  // The entry made the launch device current.
  int dev = 0;
  OnecatStatus st = onecat::detail::check_cuda(cudaGetDevice(&dev),
                                               "onecat_attn_mla_latent_int8");
  if (st != ONECAT_OK) return st;
  int32_t sm_count = 0;
  st = onecat::detail::device_sm_count(dev, &sm_count);
  if (st != ONECAT_OK) return st;
  return v41_mla_latent_int8_tc(desc, tc_split_parts(desc, sm_count), dev, cu_stream);
}

}  // namespace onecat::mla_detail

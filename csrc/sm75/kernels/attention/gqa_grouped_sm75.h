// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) grouped-GQA split-K decode/verify for head_dim 256 with one
// CTA for a block of grouped query rows: the query tokens of a step share its
// K/V loads.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "onecat/ops_attention.h"
#include "onecat/types.h"

namespace onecat::sm75::attn_detail {

// The most sequences a call of the grouped kernels has.
inline constexpr int32_t kGqaGroupedMaxSeqs = 8;

// The load of the K and V of one 32-key tile, in the grouped query rows a CTA
// works through in the same time. A sequence takes blocks of eight rows where
// (key tiles of a CTA) x (this + rows) x waves is smaller for them than for
// blocks of up to 48 rows.
inline constexpr int32_t kGqaKvLoadRows = 20;

// The smallest sliding window the grouped kernels take: with 384 and 512 keys
// some verify steps are slower than on the other kernel.
inline constexpr int32_t kGqaGroupedMinWindow = 1024;

// Whether a paged decode call of `num_seqs` sequences with `group` query heads
// per KV head takes the grouped kernel: at most kGqaGroupedMaxSeqs sequences of
// head_dim 256 with 6 to 8 query heads per KV head (fewer rows fill too little
// of a CTA in a decode step), on FP16 KV or on INT8 / FP8 KV with its scales; a
// call with a sliding window only if it is causal and the window holds at least
// kGqaGroupedMinWindow keys. It reads neither the token
// count nor a KV length, so a decode step and a verify step of the same
// sequences take the same kernel.
constexpr bool gqa_grouped_serves(int32_t num_seqs, int32_t head_dim,
                                  int32_t group, OnecatKvCodec codec,
                                  bool has_scales, bool is_causal,
                                  int32_t sliding_window) {
  if (num_seqs > kGqaGroupedMaxSeqs) return false;
  if (sliding_window > 0 &&
      (!is_causal || sliding_window < kGqaGroupedMinWindow)) {
    return false;
  }
  if (head_dim != 256 || group < 6 || group > 8) return false;
  if (codec == ONECAT_KV_FP16) return true;
  return (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
          codec == ONECAT_KV_FP8_E4M3) &&
         has_scales;
}

// Runs the calls gqa_grouped_serves() takes. ONECAT_ERR_UNSUPPORTED for every
// other call, which then keeps its kernel. The caller has checked the pointers,
// the head counts and the alignment of Q, K and V.
OnecatStatus launch_gqa_grouped_sm75(const OnecatPagedAttnDesc* desc,
                                     const void* gate, cudaStream_t cu_stream);

}  // namespace onecat::sm75::attn_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Helpers shared by the vision kernels of every architecture (vit_ops.cu, vision_attn_tc.cu,
// vision_attn_tc_sm75.cu, vision_attn_tc64_sm75.cu): the packed multi-image token layout described by `cu_seqlens`.
#pragma once

#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::vision_detail {

// HMMA FlashAttention-2 of the architecture backend. ONECAT_ERR_UNSUPPORTED,
// with nothing launched, when it has no kernel for this head_dim.
OnecatStatus launch_varlen_flash_sdpa(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t total_tokens,
    int32_t num_images, int32_t num_heads, int32_t head_dim,
    float softmax_scale, int32_t cur_dev, cudaStream_t cu);

// The same for the rows [first_row, first_row + num_rows) of the output only.
OnecatStatus launch_varlen_flash_sdpa_rows(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t first_row,
    int32_t num_rows, int32_t num_images, int32_t num_heads, int32_t head_dim,
    float softmax_scale, int32_t cur_dev, cudaStream_t cu);

}  // namespace onecat::vision_detail

namespace onecat::vision {

// Index of the first image in [lo, hi] whose end lies behind `tok`, i.e. the image that holds token
// `tok` (empty images are skipped); `hi` when no earlier image does.
__device__ __forceinline__ int32_t find_first_image_in_range(
    int32_t tok, const int32_t* __restrict__ cu_seqlens, int32_t lo, int32_t hi) {
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (__ldg(cu_seqlens + mid + 1) <= tok) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// The same over all images. For a token behind the last image it returns `num_images - 1`; callers
// that can see such tokens compare against `cu_seqlens[num_images]` first.
__device__ __forceinline__ int32_t find_first_image_for_token(
    int32_t tok, const int32_t* __restrict__ cu_seqlens, int32_t num_images) {
  return find_first_image_in_range(tok, cu_seqlens, 0, num_images - 1);
}

// [begin, end) token range of the image that holds `tok`; an empty range for a token that no
// image holds (`tok >= valid_end`, `valid_end` = min(total_tokens, cu_seqlens[num_images])).
struct ImageSpan {
  int32_t begin;
  int32_t end;
};

__device__ __forceinline__ ImageSpan image_span_of_token(
    int32_t tok, int32_t valid_end, const int32_t* __restrict__ cu_seqlens,
    int32_t num_images) {
  if (tok >= valid_end) {
    return ImageSpan{0, 0};
  }
  const int32_t img = find_first_image_for_token(tok, cu_seqlens, num_images);
  return ImageSpan{__ldg(cu_seqlens + img), __ldg(cu_seqlens + img + 1)};
}

// End of the valid token range: tokens behind the last image are neither attended nor written.
__device__ __forceinline__ int32_t valid_token_end(
    int32_t total_tokens, const int32_t* __restrict__ cu_seqlens,
    int32_t num_images) {
  return min(total_tokens, __ldg(cu_seqlens + num_images));
}

// Key range [begin, end) that covers the images of the first and the last valid token of the
// query tile `[tile_base, tile_base + tile_rows)`; requires `tile_base < valid_end`.
__device__ __forceinline__ ImageSpan key_span_of_tile(
    int32_t tile_base, int32_t tile_rows, int32_t valid_end,
    const int32_t* __restrict__ cu_seqlens, int32_t num_images) {
  const int32_t last_tok = min(tile_base + tile_rows, valid_end) - 1;
  return ImageSpan{
      image_span_of_token(tile_base, valid_end, cu_seqlens, num_images).begin,
      image_span_of_token(last_tok, valid_end, cu_seqlens, num_images).end};
}

}  // namespace onecat::vision

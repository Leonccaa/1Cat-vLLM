// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tensor-core varlen vision self-attention, Volta kernel (mma.sync.m8n8k4) and public entry
// `onecat_vision_varlen_sdpa_tc_fp16` (see vision_attn_tc.h). The Turing kernels are in
// vision_attn_tc64_sm75.cu (D = 64, buffers aligned to 128 bytes) and vision_attn_tc_sm75.cu (the rest).
//
// The Volta kernel is the D = 64, FP16 flash prefill of the paged attention without the page table:
// the same fragment layouts, swizzled shared tiles, QK^T and PV loops (paged_attn_common.cuh, one
// source for the HMMA.884 index arithmetic). What differs from the paged kernel:
//   * tokens are packed `[total_tokens, num_heads, 64]`, so the key slot of token t is
//     `t * num_heads + head` and the shared K/V loader of the paged kernel reads them directly;
//   * attention is bidirectional and bounded per query row to the image of that row (`s_q_lo`,
//     `s_q_hi` are the begin and end of that image), so a 64-row query tile may straddle images;
//     the key loop covers the images of the first to the last row of the tile.
// Zero getenv, lmem == 0.

#include "kernels/vision/vision_attn_tc.h"

#include "kernels/attention/paged_attn_common.cuh"
#include "kernels/vision/vision_common.cuh"

namespace {

using onecat::vision::kVarlenSdpaTcHeadDim;
using onecat::vision::VarlenSdpaTcArgs;

bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

using onecat::vision::image_span_of_token;

constexpr int32_t kHeadDim = kVarlenSdpaTcHeadDim;
constexpr int32_t kBM = 64;       // query rows per CTA
constexpr int32_t kBN = 32;       // keys per iteration
constexpr int32_t kThreads = 256;
constexpr int32_t kPStride = 40;  // 80 B = 20 banks: conflict-free P reads (as the paged kernel)
constexpr int32_t kTileCtasPerSm = 2;

// Online-softmax step of one accumulator row of the 8x32 tile (MmaTile8x32): this lane holds the
// scores x0, x1, x4, x5 of the row; `ok*` marks the visible ones. `p*` receive exp2(score - m) of
// the visible scores (0 elsewhere), `m` and `l` are the running max and sum of the row (log2
// domain). Returns the factor that rescales the row of the O accumulator.
__device__ __forceinline__ float softmax_row_step(
    float x0, float x1, float x4, float x5, bool ok0, bool ok1, bool ok4,
    bool ok5, float scale_log2, float& m, float& l, float& p0, float& p1,
    float& p4, float& p5) {
  const float s0 = ok0 ? (x0 * scale_log2) : -FLT_MAX;
  const float s1 = ok1 ? (x1 * scale_log2) : -FLT_MAX;
  const float s4 = ok4 ? (x4 * scale_log2) : -FLT_MAX;
  const float s5 = ok5 ? (x5 * scale_log2) : -FLT_MAX;
  const float tile_max =
      row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
  const bool has = (tile_max > -1e30f);
  const float m_new = has ? fmaxf(m, tile_max) : m;
  const float alpha = has ? ((l > 0.0f) ? fast_exp2(m - m_new) : 0.0f) : 1.0f;
  p0 = (has && ok0) ? fast_exp2(s0 - m_new) : 0.0f;
  p1 = (has && ok1) ? fast_exp2(s1 - m_new) : 0.0f;
  p4 = (has && ok4) ? fast_exp2(s4 - m_new) : 0.0f;
  p5 = (has && ok5) ? fast_exp2(s5 - m_new) : 0.0f;
  const float tile_l = row_reduce_sum_8((p0 + p1) + (p4 + p5));
  if (has) {
    l = l * alpha + tile_l;
    m = m_new;
  }
  return alpha;
}

__global__ __launch_bounds__(kThreads, kTileCtasPerSm) void vision_flash_v100_varlen_kernel(
    const VarlenSdpaTcArgs a) {
  __shared__ alignas(16) __half s_q[kBM][kHeadDim];
  __shared__ alignas(16) __half s_kv[kBN][kHeadDim];
  __shared__ alignas(16) __half s_p[kBM][kPStride];
  __shared__ int64_t s_slot_head[kBN];
  __shared__ uint8_t s_valid[kBN];
  __shared__ int32_t s_q_lo[kBM];
  __shared__ int32_t s_q_hi[kBM];

  const int32_t tile_base = static_cast<int32_t>(blockIdx.x) * kBM;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t num_heads = a.num_heads;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t valid_end = onecat::vision::valid_token_end(
      a.total_tokens, a.cu_seqlens, a.num_images);
  if (tile_base >= valid_end) {
    return;
  }
  const onecat::vision::ImageSpan keys = onecat::vision::key_span_of_tile(
      tile_base, kBM, valid_end, a.cu_seqlens, a.num_images);
  const int32_t kv_begin = keys.begin;
  const int32_t kv_end = keys.end;

  // Stage Q[tile_base .. +kBM-1, head, 0 .. 63] into the swizzled s_q (rows behind valid_end: 0).
  constexpr int32_t kQCols8 = kHeadDim / 8;
  constexpr int32_t kQTotal8 = kBM * kQCols8;
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (tile_base + r < valid_end) {
      raw = __ldg(reinterpret_cast<const uint4*>(
          a.q +
          (static_cast<int64_t>(tile_base + r) * num_heads + head) * kHeadDim +
          c8 * 8));
    }
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 0) * 4]) =
        make_uint2(raw.x, raw.y);
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 1) * 4]) =
        make_uint2(raw.z, raw.w);
  }
  if (tid < kBM) {
    const onecat::vision::ImageSpan span = image_span_of_token(
        tile_base + tid, valid_end, a.cu_seqlens, a.num_images);
    s_q_lo[tid] = span.begin;
    s_q_hi[tid] = span.end;
  }
  __syncthreads();

  // Per-lane MMA coordinates (as flash_v100_paged_prefill_kernel).
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = a.softmax_scale * kLog2E;

  FlashOAccum<kHeadDim> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX;
  float l_e = 0.0f;
  float m_o = -FLT_MAX;
  float l_o = 0.0f;

  for (int32_t kv_tile = kv_begin; kv_tile < kv_end; kv_tile += kBN) {
    // 1. Slots of the 32 keys: K, V and the output share the `[token, head]` row index.
    if (tid < kBN) {
      const int32_t kv_pos = kv_tile + tid;
      s_valid[tid] = (kv_pos < kv_end) ? 1u : 0u;
      s_slot_head[tid] = static_cast<int64_t>(kv_pos) * num_heads + head;
    }
    __syncthreads();

    // 2. S = Q @ K^T (HMMA884).
    MmaTile8x32 s_acc;
    s_acc.zero();
    const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
    const int32_t q_row_smem = warp * 8 + in_quad;
    const int32_t k_row_smem = ((lane >> 2) & 3) * 8 + in_quad;

    load_kv_chunk_to_smem<kHeadDim, kHeadDim, ONECAT_KV_FP16, kThreads, false>(
        &s_kv[0][0], a.k, s_slot_head, s_valid, 0, tid);
    __syncthreads();
    qk_accumulate_chunk_dual<kHeadDim, kHeadDim>(
        s_acc, &s_q[0][0], &s_kv[0][0], q_row_smem, k_row_smem, 0);

    // 3. Online softmax of the rows r_e and r_o; P goes to s_p as FP16.
    const int32_t kv0 = kv_tile + c0 + 0;
    const int32_t kv1 = kv_tile + c0 + 1;
    const int32_t kv4 = kv_tile + c0 + 4;
    const int32_t kv5 = kv_tile + c0 + 5;
    const bool vld0 = (s_valid[c0 + 0] != 0u);
    const bool vld1 = (s_valid[c0 + 1] != 0u);
    const bool vld4 = (s_valid[c0 + 4] != 0u);
    const bool vld5 = (s_valid[c0 + 5] != 0u);

    float p0, p1, p4, p5;
    const int32_t lo_e = s_q_lo[r_e];
    const int32_t hi_e = s_q_hi[r_e];
    const float alpha_e = softmax_row_step(
        s_acc.v0, s_acc.v1, s_acc.v4, s_acc.v5,
        vld0 && kv0 >= lo_e && kv0 < hi_e, vld1 && kv1 >= lo_e && kv1 < hi_e,
        vld4 && kv4 >= lo_e && kv4 < hi_e, vld5 && kv5 >= lo_e && kv5 < hi_e,
        scale_log2, m_e, l_e, p0, p1, p4, p5);
    *reinterpret_cast<half2*>(&s_p[r_e][c0 + 0]) = __floats2half2_rn(p0, p1);
    *reinterpret_cast<half2*>(&s_p[r_e][c0 + 4]) = __floats2half2_rn(p4, p5);

    const int32_t lo_o = s_q_lo[r_o];
    const int32_t hi_o = s_q_hi[r_o];
    const float alpha_o = softmax_row_step(
        s_acc.v2, s_acc.v3, s_acc.v6, s_acc.v7,
        vld0 && kv0 >= lo_o && kv0 < hi_o, vld1 && kv1 >= lo_o && kv1 < hi_o,
        vld4 && kv4 >= lo_o && kv4 < hi_o, vld5 && kv5 >= lo_o && kv5 < hi_o,
        scale_log2, m_o, l_o, p0, p1, p4, p5);
    *reinterpret_cast<half2*>(&s_p[r_o][c0 + 0]) = __floats2half2_rn(p0, p1);
    *reinterpret_cast<half2*>(&s_p[r_o][c0 + 4]) = __floats2half2_rn(p4, p5);

    o_acc.scale_rows(alpha_e, alpha_o);
    __syncthreads();

    // 4. O += P @ V (HMMA884).
    const int32_t v_k_sub = lane & 3;
    const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
    load_kv_chunk_to_smem<kHeadDim, kHeadDim, ONECAT_KV_FP16, kThreads, false>(
        &s_kv[0][0], a.v, s_slot_head, s_valid, 0, tid);
    __syncthreads();
    pv_accumulate_2tiles(o_acc.t0, o_acc.t1, &s_p[q_row_smem][0], &s_kv[0][0],
                         pv_base_c4, v_k_sub);
    __syncthreads();
  }

  // 5. Epilogue: normalized FP16 rows through the dead s_q, then coalesced 16-byte stores.
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
  o_acc.store_half_smem(&s_q[0][0], r_e, r_o, c0, inv_l_e, inv_l_o);
  __syncthreads();
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    if (tile_base + r < valid_end) {
      *reinterpret_cast<uint4*>(
          a.output +
          (static_cast<int64_t>(tile_base + r) * num_heads + head) * kHeadDim +
          c8 * 8) = *reinterpret_cast<const uint4*>(&s_q[r][c8 * 8]);
    }
  }
}

// The library has two HMMA.884 kernels for this contract (FP32 accumulation and FP16 probabilities
// in both): the one above (64-row tiles, kTileCtasPerSm CTAs on an SM) and the flash kernel of the
// FP32 entry (128-row blocks, one image at a time, one CTA on an SM). The flash kernel takes about
// half the time on large images. The kernel above stays where the flash kernel needs a second round of
// CTAs for one image that the tiles finish in one, and for several small images or too few CTAs to
// even out blocks that hold two images. Measured on a Tesla V100 with 1 to 32 heads.
constexpr int32_t kFlashMinSingleImageTokens = 192;
constexpr int32_t kFlashMinMeanImageTokens = 512;  // several images
constexpr int32_t kFlashBlockRows = 128;

// `num_sms` of the stream's device.
bool flash_is_faster(const VarlenSdpaTcArgs& args, int32_t num_sms) {
  const int64_t flash_ctas =
      static_cast<int64_t>(
          onecat::sm70::ceil_div(args.total_tokens, kFlashBlockRows)) *
      args.num_heads;
  if (args.num_images == 1) {
    const int64_t tile_ctas =
        static_cast<int64_t>(onecat::sm70::ceil_div(args.total_tokens, kBM)) *
        args.num_heads;
    return args.total_tokens >= kFlashMinSingleImageTokens &&
           (flash_ctas <= num_sms || tile_ctas > kTileCtasPerSm * num_sms);
  }
  return args.total_tokens >=
             static_cast<int64_t>(kFlashMinMeanImageTokens) * args.num_images &&
         flash_ctas > num_sms;
}

OnecatStatus launch_varlen_sdpa_tc(const VarlenSdpaTcArgs& args,
                                   cudaStream_t stream) {
  const dim3 grid(
      static_cast<unsigned int>(onecat::sm70::ceil_div(args.total_tokens, kBM)),
      static_cast<unsigned int>(args.num_heads), 1u);
  vision_flash_v100_varlen_kernel<<<grid, kThreads, 0, stream>>>(args);
  return onecat::sm70::check_kernel_launch("vision_flash_v100_varlen_kernel");
}

}  // namespace

extern "C" OnecatStatus onecat_vision_varlen_sdpa_tc_fp16(
    const OnecatVisionSdpaDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->total_tokens < 0 || desc->num_images < 0 || desc->num_heads < 0 ||
      desc->num_heads > 65535) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->head_dim != kVarlenSdpaTcHeadDim) {
    onecat::detail::set_last_error(
        "vision_varlen_sdpa_tc: only head_dim 64 is supported");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->total_tokens == 0 || desc->num_images == 0 ||
      desc->num_heads == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k == nullptr || desc->v == nullptr ||
      desc->cu_seqlens == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa_tc: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!is_aligned16(desc->q) || !is_aligned16(desc->k) ||
      !is_aligned16(desc->v) || !is_aligned16(desc->output)) {
    onecat::detail::set_last_error(
        "vision_varlen_sdpa_tc: q, k, v and output must be 16-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_varlen_sdpa_tc");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const VarlenSdpaTcArgs args{
      static_cast<const __half*>(desc->q),
      static_cast<const __half*>(desc->k),
      static_cast<const __half*>(desc->v),
      desc->cu_seqlens,
      static_cast<__half*>(desc->output),
      desc->total_tokens,
      desc->num_images,
      desc->num_heads,
      (desc->softmax_scale > 0.0f)
          ? desc->softmax_scale
          : 1.0f / std::sqrt(static_cast<float>(kVarlenSdpaTcHeadDim))};
  const int32_t dev = onecat::detail::unwrap_stream_device(stream);
  int32_t num_sms = 0;
  const OnecatStatus sm_st = onecat::detail::device_sm_count(dev, &num_sms);
  if (sm_st != ONECAT_OK) return sm_st;
  if (flash_is_faster(args, num_sms)) {
    return onecat::vision_detail::launch_varlen_flash_sdpa(
        args.q, args.k, args.v, args.cu_seqlens, args.output, args.total_tokens,
        args.num_images, args.num_heads, kVarlenSdpaTcHeadDim,
        args.softmax_scale, dev, cu);
  }
  return launch_varlen_sdpa_tc(args, cu);
}

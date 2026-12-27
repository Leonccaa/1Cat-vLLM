// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 Core Attention: 576-Dim Absorbed MLA Prep (Interleaved
// RoPE on Q_rope & K_rope, RMSNorm on c_kv[512], DCP Per-64-Group INT8 c_kv +
// FP16 k_rope Paged Write, and 576-Dim FP16 SWA Window Ring Write / Commit).
// Portable across SM70 & SM86. Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_attention_mla.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_max;

__host__ __device__ __forceinline__ int32_t m576_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

__device__ __forceinline__ int32_t m576_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  return ((vb & dcp_mask) == dcp_rank) ? (vb >> dcp_shift) : -1;
}

__global__ __launch_bounds__(256, 4) void mla_latent576_prep_fp16_kernel(
    const __half* __restrict__ q_rope_in, __half* __restrict__ q_rope_out,
    const __half* __restrict__ kv_a_raw, const __half* __restrict__ kv_norm_w,
    __half* __restrict__ kv_normed_out, __half* __restrict__ win_ring_fp16,
    int8_t* __restrict__ c_kv_cache_i8, float* __restrict__ c_kv_scales_fp32,
    __half* __restrict__ k_rope_cache_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_q_heads, int32_t q_in_stride, int32_t q_in_offset,
    int32_t q_out_stride, int32_t q_out_offset, int32_t max_position,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t win_ring_len,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, int32_t write_paged,
    int32_t direct_ring_write, float norm_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t pos = __ldg(positions + tok);
  int32_t rp = pos;
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;

  // Q rope blocks (8 warps = 8 heads per CTA, interleaved -> half-split [0..32, 32..64]).
  if (y_blk > 0) {
    const int32_t h = (y_blk - 1) * 8 + warp;
    if (h >= num_q_heads) return;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    const __half* qin =
        q_rope_in +
        (static_cast<int64_t>(tok) * num_q_heads + h) * q_in_stride +
        q_in_offset;
    __half* qout =
        q_rope_out +
        (static_cast<int64_t>(tok) * num_q_heads + h) * q_out_stride +
        q_out_offset;
    const float a = __half2float(__ldg(qin + lane * 2));
    const float b = __half2float(__ldg(qin + lane * 2 + 1));
    qout[lane] = __float2half_rn(a * c - b * s);
    qout[32 + lane] = __float2half_rn(b * c + a * s);
    return;
  }

  // KV block (y_blk == 0): 256 threads = 8 warps = 8 groups of 64 dims for c_kv[512].
  __shared__ alignas(16) __half s_kv[576];
  __shared__ float s_red[8];

  const __half* raw_row = kv_a_raw + static_cast<int64_t>(tok) * 576;
  const float2 xv = __half22float2(
      __ldg(reinterpret_cast<const half2*>(raw_row) + tid));
  const float sq = fmaf(xv.x, xv.x, xv.y * xv.y);
  const float tot_sq = block_reduce_sum<8>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const float2 wv = __half22float2(
      __ldg(reinterpret_cast<const half2*>(kv_norm_w) + tid));
  const half2 nh = __floats2half2_rn(xv.x * inv_rms * wv.x,
                                     xv.y * inv_rms * wv.y);
  reinterpret_cast<half2*>(s_kv)[tid] = nh;

  // Warp 0 rotates k_rope[512..576] (interleaved -> half-split matching Q).
  if (warp == 0) {
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    const float a = __half2float(__ldg(raw_row + 512 + lane * 2));
    const float b = __half2float(__ldg(raw_row + 512 + lane * 2 + 1));
    s_kv[512 + lane] = __float2half_rn(a * c - b * s);
    s_kv[512 + 32 + lane] = __float2half_rn(b * c + a * s);
  }
  __syncthreads();

  // Optional contiguous 576-dim FP16 write (`kv_normed_out` and/or `win_ring`).
  if (tid < 72) {  // 72 * 8 = 576 halfs
    const uint4 val = reinterpret_cast<const uint4*>(s_kv)[tid];
    if (kv_normed_out != nullptr) {
      reinterpret_cast<uint4*>(kv_normed_out +
                               static_cast<int64_t>(tok) * 576)[tid] = val;
    }
    if (direct_ring_write != 0 && win_ring_fp16 != nullptr && pos >= 0) {
      const int32_t seq = __ldg(token_to_seq + tok);
      if (seq >= 0) {
        const int32_t slot = __ldg(state_slots + seq);
        if (slot >= 0) {
          __half* dst =
              win_ring_fp16 +
              (static_cast<int64_t>(slot) * win_ring_len + (pos % win_ring_len)) *
                  576;
          reinterpret_cast<uint4*>(dst)[tid] = val;
        }
      }
    }
  }

  // Optional DCP-filtered paged write: per-64-group symmetric INT8 c_kv[512] + FP16 k_rope[64].
  if (write_paged == 0 || pos < 0 || c_kv_cache_i8 == nullptr ||
      c_kv_scales_fp32 == nullptr || k_rope_cache_fp16 == nullptr) {
    return;
  }
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0) return;
  const int32_t lb = pos / block_size;
  if (lb < 0 || lb >= max_blocks_per_seq) return;
  const int32_t vb =
      __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  const int32_t pb = m576_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                                           virtual_dummy_block, phys_dummy_block);
  if (pb < 0) return;
  const int64_t dst_row =
      static_cast<int64_t>(pb) * block_size + (pos - lb * block_size);

  // Each of the 8 warps quantizes its 64-element group of c_kv[512].
  const float2 nf = __half22float2(nh);
  const float amax = warp_reduce_max(fmaxf(fabsf(nf.x), fabsf(nf.y)));
  const float scale = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
  const float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = max(-127, min(127, __float2int_rn(nf.x * inv_scale)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(nf.y * inv_scale)));
  reinterpret_cast<uint16_t*>(c_kv_cache_i8 + dst_row * 512 + warp * 64)[lane] =
      static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
  if (lane == 0) {
    c_kv_scales_fp32[dst_row * 8 + warp] = scale;
  }
  if (tid < 8) {  // 8 * 8 = 64 halfs
    reinterpret_cast<uint4*>(k_rope_cache_fp16 + dst_row * 64)[tid] =
        reinterpret_cast<const uint4*>(s_kv + 512)[tid];
  }
}

__global__ __launch_bounds__(256, 4) void mla_ring576_commit_fp16_kernel(
    const __half* __restrict__ kv_normed_fp16,
    __half* __restrict__ win_ring_fp16,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_seqs,
    int32_t window_size, int32_t win_ring_len) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) return;
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_end = __ldg(query_start_loc + seq + 1);
  if (q_end <= q_start) return;
  const int32_t commit_start = max(q_start, q_end - window_size);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __half* slot_ring =
      win_ring_fp16 + static_cast<int64_t>(slot) * win_ring_len * 576;
  for (int32_t tok = commit_start; tok < q_end; ++tok) {
    const int32_t pos = __ldg(positions + tok);
    if (pos >= 0 && tid < 72) {
      const uint4 v = __ldg(
          reinterpret_cast<const uint4*>(
              kv_normed_fp16 + static_cast<int64_t>(tok) * 576) +
          tid);
      reinterpret_cast<uint4*>(
          slot_ring + static_cast<int64_t>(pos % win_ring_len) * 576)[tid] = v;
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_mla_latent576_prep_fp16(
    const OnecatMlaLatent576PrepDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_latent576_prep_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const bool has_q =
      (desc->q_rope_in_fp16 != nullptr && desc->q_rope_out_fp16 != nullptr &&
       desc->num_q_heads > 0);
  if (!desc->kv_a_raw_fp16 || !desc->kv_norm_w_fp16 || !desc->cos_sin_cache ||
      !desc->positions || desc->max_position <= 0 ||
      (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size ||
      (desc->write_paged != 0 &&
       (!desc->c_kv_cache_i8 || !desc->c_kv_scales_fp32 ||
        !desc->k_rope_cache_fp16 || !desc->block_table || !desc->token_to_seq ||
        desc->max_blocks_per_seq <= 0 || desc->block_size <= 0)) ||
      (desc->direct_ring_write != 0 &&
       (!desc->win_ring_fp16 || !desc->token_to_seq || !desc->state_slots ||
        desc->win_ring_len <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_latent576_prep_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_latent576_prep_fp16");
  }
  const int32_t q_blks = has_q ? ((desc->num_q_heads + 7) / 8) : 0;
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(1 + q_blks));
  mla_latent576_prep_fp16_kernel<<<grid, 256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->q_rope_in_fp16),
      static_cast<__half*>(desc->q_rope_out_fp16),
      static_cast<const __half*>(desc->kv_a_raw_fp16),
      static_cast<const __half*>(desc->kv_norm_w_fp16),
      static_cast<__half*>(desc->kv_normed_out_fp16),
      static_cast<__half*>(desc->win_ring_fp16),
      static_cast<int8_t*>(desc->c_kv_cache_i8), desc->c_kv_scales_fp32,
      static_cast<__half*>(desc->k_rope_cache_fp16), desc->cos_sin_cache,
      desc->block_table, desc->token_to_seq, desc->state_slots, desc->positions,
      desc->num_tokens, desc->num_q_heads, desc->q_in_stride, desc->q_in_offset,
      desc->q_out_stride, desc->q_out_offset, desc->max_position,
      desc->max_blocks_per_seq, desc->block_size, desc->win_ring_len,
      dcp_size - 1, m576_pow2_shift(dcp_size), desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block, desc->write_paged,
      desc->direct_ring_write, desc->norm_eps);
  return check_kernel_launch("onecat_attn_mla_latent576_prep_fp16");
}

OnecatStatus onecat_attn_mla_ring576_commit_fp16(
    const OnecatMlaRingCommitDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring576_commit_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs <= 0) return ONECAT_OK;
  if (!desc->kv_normed_fp16 || !desc->win_ring_fp16 || !desc->query_start_loc ||
      !desc->state_slots || !desc->positions || desc->window_size <= 0 ||
      desc->win_ring_len <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring576_commit_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_ring576_commit_fp16");
  }
  mla_ring576_commit_fp16_kernel<<<static_cast<unsigned int>(desc->num_seqs),
                                   256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->kv_normed_fp16),
      static_cast<__half*>(desc->win_ring_fp16), desc->query_start_loc,
      desc->state_slots, desc->positions, desc->num_seqs, desc->window_size,
      desc->win_ring_len);
  return check_kernel_launch("onecat_attn_mla_ring576_commit_fp16");
}

}  // extern "C"

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Wave-10 Fused 3-Layer DSpark5 Context KV Ring Prep.
// Replaces 3 separate `onecat_spec_ctx_prep_ring_fp16` launches with ONE
// bit-exact 2D launch `grid=(count, 3), block=128` (zero lmem spill).

#include "mla_common.cuh"
#include "onecat/ops_attention.h"

namespace {

__global__ __launch_bounds__(128, 4) void v41_dspark_ctx_prep_ring_3l_kernel(
    const __half* __restrict__ kv0, const __half* __restrict__ kv1,
    const __half* __restrict__ kv2, const __half* __restrict__ nw0,
    const __half* __restrict__ nw1, const __half* __restrict__ nw2,
    __half* __restrict__ r0, __half* __restrict__ r1, __half* __restrict__ r2,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t count, int32_t ring_len,
    int32_t max_position, float norm_eps) {
  __shared__ alignas(16) float s_kv[512];
  __shared__ float s_red[4];

  const int32_t i = static_cast<int32_t>(blockIdx.x);
  const int32_t li = static_cast<int32_t>(blockIdx.y);
  if (i >= count || li >= 3) return;
  const int32_t slot = __ldg(state_slots + i);
  const int32_t pos = __ldg(positions + i);
  if (slot < 0 || pos < 0) return;
  const int tid = static_cast<int>(threadIdx.x);

  const __half* const kv_raw_l = (li == 0) ? kv0 : ((li == 1) ? kv1 : kv2);
  const __half* const kv_nw_l = (li == 0) ? nw0 : ((li == 1) ? nw1 : nw2);
  __half* const ring_l = (li == 0) ? r0 : ((li == 1) ? r1 : r2);

  const uint2 xu = __ldg(
      reinterpret_cast<const uint2*>(kv_raw_l + static_cast<int64_t>(i) * 512) +
      tid);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
  const float sq =
      fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, f0.x * f0.x)));
  const float tot_sq = v41_block_reduce_sum<4>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(kv_nw_l) + tid);
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  float v0 = __half2float(__float2half_rn(f0.x * inv_rms * w0.x));
  float v1 = __half2float(__float2half_rn(f0.y * inv_rms * w0.y));
  float v2 = __half2float(__float2half_rn(f1.x * inv_rms * w1.x));
  float v3 = __half2float(__float2half_rn(f1.y * inv_rms * w1.y));
  s_kv[tid * 4 + 0] = v0;
  s_kv[tid * 4 + 1] = v1;
  s_kv[tid * 4 + 2] = v2;
  s_kv[tid * 4 + 3] = v3;
  __syncthreads();

  if (tid < 32) {
    int32_t rp = pos;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 32 + tid);
    const float a = s_kv[448 + tid * 2];
    const float b = s_kv[448 + tid * 2 + 1];
    s_kv[448 + tid * 2] = __half2float(__float2half_rn(a * c - b * s));
    s_kv[448 + tid * 2 + 1] = __half2float(__float2half_rn(a * s + b * c));
  }
  __syncthreads();

  v0 = s_kv[tid * 4 + 0];
  v1 = s_kv[tid * 4 + 1];
  v2 = s_kv[tid * 4 + 2];
  v3 = s_kv[tid * 4 + 3];
  float amax =
      fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
  }
  const unsigned bits = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  const unsigned exponent = (bits >> 23) + ((bits & 0x7FFFFFu) != 0u);
  const float qscale = __uint_as_float(exponent << 23);
  const float qrecip = __uint_as_float((254u - exponent) << 23);
  const half2 h0 = __floats2half2_rn(v41_attn_fp8_round(v0 * qrecip) * qscale,
                                     v41_attn_fp8_round(v1 * qrecip) * qscale);
  const half2 h1 = __floats2half2_rn(v41_attn_fp8_round(v2 * qrecip) * qscale,
                                     v41_attn_fp8_round(v3 * qrecip) * qscale);
  __half* dst =
      ring_l + (static_cast<int64_t>(slot) * ring_len + (pos % ring_len)) * 512;
  reinterpret_cast<uint2*>(dst)[tid] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                 *reinterpret_cast<const uint32_t*>(&h1));
}

}  // namespace

extern "C" OnecatStatus onecat_spec_ctx_prep_ring_multi_fp16(
    const void* const* kv_raw_ptrs, const void* const* kv_norm_w_ptrs,
    void* const* ring_ptrs, const float* cos_sin_cache,
    const int32_t* state_slots, const int32_t* positions, int32_t count,
    int32_t ring_len, int32_t max_position, float norm_eps,
    OnecatStream stream) {
  if (count <= 0) return ONECAT_OK;
  if (!kv_raw_ptrs || !kv_norm_w_ptrs || !ring_ptrs || !cos_sin_cache ||
      !state_slots || !positions || ring_len <= 0 || max_position <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_ctx_prep_ring_multi_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  for (int i = 0; i < 3; ++i) {
    if (!kv_raw_ptrs[i] || !kv_norm_w_ptrs[i] || !ring_ptrs[i]) {
      onecat::detail::set_last_error(
          "onecat_spec_ctx_prep_ring_multi_fp16: null layer ptr");
      return ONECAT_ERR_INVALID_ARG;
    }
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_ctx_prep_ring_multi_fp16");
  }
  const dim3 grid(static_cast<unsigned int>(count), 3u);
  v41_dspark_ctx_prep_ring_3l_kernel<<<grid, 128, 0,
                                       onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(kv_raw_ptrs[0]),
      static_cast<const __half*>(kv_raw_ptrs[1]),
      static_cast<const __half*>(kv_raw_ptrs[2]),
      static_cast<const __half*>(kv_norm_w_ptrs[0]),
      static_cast<const __half*>(kv_norm_w_ptrs[1]),
      static_cast<const __half*>(kv_norm_w_ptrs[2]),
      static_cast<__half*>(ring_ptrs[0]), static_cast<__half*>(ring_ptrs[1]),
      static_cast<__half*>(ring_ptrs[2]), cos_sin_cache, state_slots, positions,
      count, ring_len, max_position, norm_eps);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_ctx_prep_ring_multi_fp16");
}

namespace onecat::mla_detail {

// Wave-10c Split-Head 8-Warp DSpark5 Draft Attention (LocalH=8 or 16, D=512, B<=2):
// Launches `total_toks * H` CTAs (40/80 CTAs for B=1 M=5 vs 5 CTAs before ->
// full SM utilization, 100% L2-shared 133 KB ring KV, pure FP32 dot+softmax, 0B stack!).
template <int H>
__global__ __launch_bounds__(256, 3) void v41_dspark_draft_attn_fast_kernel(
    const __half* __restrict__ q_fp16, const __half* __restrict__ ring_fp16,
    const __half* __restrict__ query_kv_fp16,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ anchor_positions,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache, __half* __restrict__ out_fp16,
    int32_t num_seqs, int32_t block_size, int32_t ring_len,
    int32_t max_position, float softmax_scale) {
  static_assert(H == 8 || H == 16);
  constexpr int D = 512;
  __shared__ float s_o[8][D];
  __shared__ float s_m[8];
  __shared__ float s_l[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t total_toks = num_seqs * block_size;
  if (tok >= total_toks || h >= H) return;

  const int32_t seq = tok / block_size;
  const int32_t q_off = tok - seq * block_size;
  const int32_t slot = __ldg(state_slots + seq);
  const int32_t anchor_pos = __ldg(anchor_positions + seq);
  const int32_t q_pos = anchor_pos + q_off;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Each lane holds 16 elements of Q[tok, h] (lane * 16 .. lane * 16 + 15).
  const __half* const q_ptr =
      q_fp16 + (static_cast<size_t>(tok) * H + h) * D + lane * 16;
  const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(q_ptr));
  const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(q_ptr + 8));
  float qf[16];
  {
    const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&q0.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&q0.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&q0.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&q0.w));
    const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&q1.x));
    const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&q1.y));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&q1.z));
    const float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&q1.w));
    qf[0] = a0.x; qf[1] = a0.y; qf[2] = a1.x; qf[3] = a1.y;
    qf[4] = a2.x; qf[5] = a2.y; qf[6] = a3.x; qf[7] = a3.y;
    qf[8] = b0.x; qf[9] = b0.y; qf[10] = b1.x; qf[11] = b1.y;
    qf[12] = b2.x; qf[13] = b2.y; qf[14] = b3.x; qf[15] = b3.y;
  }

  float of[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) of[i] = 0.0f;
  float mw = -INFINITY;
  float lw = 0.0f;

  const int32_t width = 128 + block_size;
  const __half* const slot_ring =
      (slot >= 0) ? (ring_fp16 + static_cast<size_t>(slot) * ring_len * D)
                  : nullptr;
  const __half* const seq_qkv =
      query_kv_fp16 + static_cast<size_t>(seq) * block_size * D;

  if (slot >= 0) {
    for (int32_t key = warp; key < width; key += 8) {
      const __half* src = nullptr;
      if (key < 128) {
        const int32_t at = anchor_pos - 128 + key;
        if (at >= 0) {
          src = slot_ring + static_cast<size_t>(at % ring_len) * D;
        }
      } else {
        src = seq_qkv + static_cast<size_t>(key - 128) * D;
      }
      if (src == nullptr) continue;
      const uint4 k0 = __ldg(reinterpret_cast<const uint4*>(src + lane * 16));
      const uint4 k1 =
          __ldg(reinterpret_cast<const uint4*>(src + lane * 16 + 8));
      const float2 c0 = __half22float2(*reinterpret_cast<const half2*>(&k0.x));
      const float2 c1 = __half22float2(*reinterpret_cast<const half2*>(&k0.y));
      const float2 c2 = __half22float2(*reinterpret_cast<const half2*>(&k0.z));
      const float2 c3 = __half22float2(*reinterpret_cast<const half2*>(&k0.w));
      const float2 d0 = __half22float2(*reinterpret_cast<const half2*>(&k1.x));
      const float2 d1 = __half22float2(*reinterpret_cast<const half2*>(&k1.y));
      const float2 d2 = __half22float2(*reinterpret_cast<const half2*>(&k1.z));
      const float2 d3 = __half22float2(*reinterpret_cast<const half2*>(&k1.w));
      float dot = fmaf(qf[0], c0.x, fmaf(qf[1], c0.y,
                  fmaf(qf[2], c1.x, fmaf(qf[3], c1.y,
                  fmaf(qf[4], c2.x, fmaf(qf[5], c2.y,
                  fmaf(qf[6], c3.x, qf[7] * c3.y)))))));
      dot = fmaf(qf[8], d0.x, fmaf(qf[9], d0.y,
            fmaf(qf[10], d1.x, fmaf(qf[11], d1.y,
            fmaf(qf[12], d2.x, fmaf(qf[13], d2.y,
            fmaf(qf[14], d3.x, fmaf(qf[15], d3.y, dot))))))));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      }
      const float sv = dot * softmax_scale;
      const float m_new = fmaxf(mw, sv);
      const float al = (lw > 0.0f) ? __expf(mw - m_new) : 0.0f;
      const float p = __expf(sv - m_new);
      lw = lw * al + p;
      mw = m_new;
      of[0] = fmaf(p, c0.x, of[0] * al);   of[1] = fmaf(p, c0.y, of[1] * al);
      of[2] = fmaf(p, c1.x, of[2] * al);   of[3] = fmaf(p, c1.y, of[3] * al);
      of[4] = fmaf(p, c2.x, of[4] * al);   of[5] = fmaf(p, c2.y, of[5] * al);
      of[6] = fmaf(p, c3.x, of[6] * al);   of[7] = fmaf(p, c3.y, of[7] * al);
      of[8] = fmaf(p, d0.x, of[8] * al);   of[9] = fmaf(p, d0.y, of[9] * al);
      of[10] = fmaf(p, d1.x, of[10] * al); of[11] = fmaf(p, d1.y, of[11] * al);
      of[12] = fmaf(p, d2.x, of[12] * al); of[13] = fmaf(p, d2.y, of[13] * al);
      of[14] = fmaf(p, d3.x, of[14] * al); of[15] = fmaf(p, d3.y, of[15] * al);
    }
  }

  if (lane == 0) {
    s_m[warp] = mw;
    s_l[warp] = lw;
  }
  float* const ow_dst = &s_o[warp][lane * 16];
#pragma unroll
  for (int i = 0; i < 16; ++i) ow_dst[i] = of[i];
  __syncthreads();

  const float sink_m = __ldg(attn_sink_fp32 + h);
  float mg = sink_m;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_l[w] > 0.0f) mg = fmaxf(mg, s_m[w]);
  }
  float lg = __expf(sink_m - mg);
  float v0 = 0.0f;
  float v1 = 0.0f;
  const int c0 = tid * 2;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (s_l[w] > 0.0f) {
      const float sc = __expf(s_m[w] - mg);
      lg += s_l[w] * sc;
      v0 = fmaf(sc, s_o[w][c0], v0);
      v1 = fmaf(sc, s_o[w][c0 + 1], v1);
    }
  }
  const float inv_l = 1.0f / lg;
  v0 *= inv_l;
  v1 *= inv_l;

  if (tid >= 224) {
    int32_t rp = q_pos;
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    const float* const cs_row = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const int pair = tid - 224;
    const float cv = __ldg(cs_row + pair);
    const float sv = -__ldg(cs_row + 32 + pair);
    const float a = __half2float(__float2half_rn(v0));
    const float b = __half2float(__float2half_rn(v1));
    v0 = a * cv - b * sv;
    v1 = a * sv + b * cv;
  }
  const size_t out_row =
      (H == 16)
          ? ((static_cast<size_t>(h >> 3) * total_toks + tok) * 8u + (h & 7))
          : (static_cast<size_t>(tok) * 8u + h);
  __half* const dst_row = out_fp16 + out_row * D;
  reinterpret_cast<half2*>(dst_row)[tid] = __floats2half2_rn(v0, v1);
}

OnecatStatus launch_dspark_draft_attn_h8_fast(
    const OnecatSpecDraftAttnDesc* desc, cudaStream_t cu_stream) {
  const int32_t total_toks = desc->num_seqs * desc->block_size;
  const int32_t num_q_heads = (desc->num_q_heads > 0) ? desc->num_q_heads : 16;
  if (num_q_heads == 16) {
    const dim3 grid(static_cast<unsigned int>(total_toks), 16u);
    v41_dspark_draft_attn_fast_kernel<16><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16),
        static_cast<const __half*>(desc->ring_fp16),
        static_cast<const __half*>(desc->query_kv_fp16), desc->state_slots,
        desc->anchor_positions, desc->attn_sink_fp32, desc->cos_sin_cache,
        static_cast<__half*>(desc->out_fp16), desc->num_seqs, desc->block_size,
        desc->ring_len, desc->max_position, desc->softmax_scale);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "v41_dspark_draft_attn_fast_kernel<16>");
  }
  const dim3 grid(static_cast<unsigned int>(total_toks), 8u);
  v41_dspark_draft_attn_fast_kernel<8><<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q_fp16),
      static_cast<const __half*>(desc->ring_fp16),
      static_cast<const __half*>(desc->query_kv_fp16), desc->state_slots,
      desc->anchor_positions, desc->attn_sink_fp32, desc->cos_sin_cache,
      static_cast<__half*>(desc->out_fp16), desc->num_seqs, desc->block_size,
      desc->ring_len, desc->max_position, desc->softmax_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "v41_dspark_draft_attn_fast_kernel<8>");
}

}  // namespace onecat::mla_detail

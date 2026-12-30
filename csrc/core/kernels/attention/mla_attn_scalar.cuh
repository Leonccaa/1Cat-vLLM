// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: Multi-head cooperative scalar MLA attention
// (8 heads per CTA over one shared 4-key tile) with its split-K combine. Shared
// by the FP16 entries in `mla_attn_hmma.cu` and the INT8 latent entry in
// `mla_latent_int8_entry.cuh`. Zero getenv, lmem == 0.
#pragma once

#include "kernels/attention/mla_common.cuh"

namespace {

// ----------------------------------------------------------------------------
// 5. Multi-Head Cooperative MLA Sparse + Window-128 + Attn-Sink Attention
//    8 warps/CTA = 8 Q heads share 1 cooperative 4-key SMEM tile (zero bank
//    conflicts, K==V single read, explicit scalar accumulators -> lmem == 0!).
// ----------------------------------------------------------------------------

template <bool UseSplitK, bool Int8>
__global__ __launch_bounds__(256, 2) void v41_mla_attn_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ win_cache_fp16,
    const void* __restrict__ comp_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32, __half* __restrict__ out_fp16,
    float* __restrict__ partial_m, float* __restrict__ partial_l,
    float* __restrict__ partial_o, int32_t num_tokens, int32_t num_q_heads,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t window_size, int32_t topk, float softmax_scale,
    int32_t num_splits, const float* __restrict__ comp_scales_fp32) {
  __shared__ alignas(16) __half s_k[4][512];
  // FP16 keys are addressed by pointer; INT8 keys by their row of the INT8 cache
  // and of the scale table (the latent path has no window, so no FP16 rows).
  __shared__ const __half* s_ptrs[4];
  __shared__ int64_t s_rows[Int8 ? 4 : 1];
  __shared__ uint8_t s_valid[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head_grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = UseSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t h = head_grp * 8 + warp;

  if (tok >= num_tokens) {
    return;
  }

  // Load 16 Q values (8 half2s, strided by 32 half2s = 64 halfs -> 0 bank conflicts!).
  uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
  uint32_t q4 = 0u, q5 = 0u, q6 = 0u, q7 = 0u;
  if (h < num_q_heads) {
    const auto* q_u32 = reinterpret_cast<const uint32_t*>(
        q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512);
    q0 = __ldg(q_u32 + lane + 0);
    q1 = __ldg(q_u32 + lane + 32);
    q2 = __ldg(q_u32 + lane + 64);
    q3 = __ldg(q_u32 + lane + 96);
    q4 = __ldg(q_u32 + lane + 128);
    q5 = __ldg(q_u32 + lane + 160);
    q6 = __ldg(q_u32 + lane + 192);
    q7 = __ldg(q_u32 + lane + 224);
  }

  // Without a sink (latent attention) the softmax starts empty.
  const float sink_val =
      (!Int8 && h < num_q_heads) ? __ldg(attn_sink_fp32 + h) : -1e30f;
  float m_val = (split_id == 0) ? sink_val : -1e30f;
  float l_val = (!Int8 && split_id == 0) ? 1.0f : 0.0f;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t win_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
  const int32_t win_count = (seq >= 0 && pos >= 0) ? (pos - win_start + 1) : 0;
  const int32_t comp_limit =
      (seq >= 0 && pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
  const int32_t comp_count =
      (ratio > 0 && comp_cache != nullptr && topk_indices != nullptr &&
       comp_limit > 0)
          ? topk
          : 0;
  const int32_t total_keys = win_count + comp_count;
  const int32_t comp_bs =
      (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);

  const int32_t k_begin =
      UseSplitK ? ((total_keys * split_id) / num_splits) : 0;
  const int32_t k_end =
      UseSplitK ? ((total_keys * (split_id + 1)) / num_splits) : total_keys;

  const int32_t* seq_bt =
      (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
                 : nullptr;
  const int32_t* tok_topk =
      (comp_count > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk)
                       : nullptr;

  const int32_t load_ki = tid >> 6;     // 0..3
  const int32_t load_u4 = tid & 63;     // 0..63 (64 * 8 = 512 halfs)

  for (int32_t kb = k_begin; kb < k_end; kb += 4) {
    if (tid < 4) {
      const int32_t k_idx = kb + tid;
      const __half* ptr = nullptr;
      int64_t row = 0;
      uint8_t valid = 0u;
      if (k_idx < k_end && seq_bt != nullptr) {
        if (k_idx < win_count) {
          const int32_t wp = win_start + k_idx;
          const int32_t lb = wp / block_size;
          const int32_t off = wp - lb * block_size;
          if (lb >= 0 && lb < max_blocks_per_seq) {
            const int32_t pb = __ldg(seq_bt + lb);
            if (pb >= 0) {
              ptr = win_cache_fp16 +
                    (static_cast<int64_t>(pb) * block_size + off) * 512;
              valid = 1u;
            }
          }
        } else {
          const bool mapped = onecat::mla_detail::mla_comp_row(
              seq_bt, __ldg(tok_topk + (k_idx - win_count)), comp_limit, comp_bs,
              max_blocks_per_seq, &row);
          if (mapped) {
            if constexpr (!Int8) {
              ptr = static_cast<const __half*>(comp_cache) + row * 512;
            }
            valid = 1u;
          }
        }
      }
      s_ptrs[tid] = ptr;
      if constexpr (Int8) {
        s_rows[tid] = row;
      }
      s_valid[tid] = valid;
    }
    __syncthreads();

    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    if (s_valid[load_ki]) {
      if constexpr (Int8) {
        // Eight INT8 values and the FP32 scale of their 64-value group.
        const int64_t row = s_rows[load_ki];
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                                    static_cast<const int8_t*>(comp_cache) +
                                    row * 512) +
                                load_u4);
        kv = onecat::mla_detail::dequant_i8x8_fast(
            raw, __ldg(comp_scales_fp32 + row * 8 + (load_u4 >> 3)));
      } else {
        kv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[load_ki]) + load_u4);
      }
    }
    *reinterpret_cast<uint4*>(&s_k[load_ki][load_u4 * 8]) = kv;
    __syncthreads();

    if (h < num_q_heads) {
#pragma unroll
      for (int32_t ki = 0; ki < 4; ++ki) {
        if (!s_valid[ki]) {
          continue;
        }
        const auto* ku = reinterpret_cast<const uint32_t*>(&s_k[ki][0]);
        const uint32_t k0 = ku[lane + 0];
        const uint32_t k1 = ku[lane + 32];
        const uint32_t k2 = ku[lane + 64];
        const uint32_t k3 = ku[lane + 96];
        const uint32_t k4 = ku[lane + 128];
        const uint32_t k5 = ku[lane + 160];
        const uint32_t k6 = ku[lane + 192];
        const uint32_t k7 = ku[lane + 224];

        const float2 qf0 = __half22float2(*reinterpret_cast<const half2*>(&q0));
        const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k0));
        const float2 qf1 = __half22float2(*reinterpret_cast<const half2*>(&q1));
        const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k1));
        const float2 qf2 = __half22float2(*reinterpret_cast<const half2*>(&q2));
        const float2 kf2 = __half22float2(*reinterpret_cast<const half2*>(&k2));
        const float2 qf3 = __half22float2(*reinterpret_cast<const half2*>(&q3));
        const float2 kf3 = __half22float2(*reinterpret_cast<const half2*>(&k3));
        const float2 qf4 = __half22float2(*reinterpret_cast<const half2*>(&q4));
        const float2 kf4 = __half22float2(*reinterpret_cast<const half2*>(&k4));
        const float2 qf5 = __half22float2(*reinterpret_cast<const half2*>(&q5));
        const float2 kf5 = __half22float2(*reinterpret_cast<const half2*>(&k5));
        const float2 qf6 = __half22float2(*reinterpret_cast<const half2*>(&q6));
        const float2 kf6 = __half22float2(*reinterpret_cast<const half2*>(&k6));
        const float2 qf7 = __half22float2(*reinterpret_cast<const half2*>(&q7));
        const float2 kf7 = __half22float2(*reinterpret_cast<const half2*>(&k7));

        float dot = qf0.x * kf0.x + qf0.y * kf0.y;
        dot = fmaf(qf1.x, kf1.x, dot);
        dot = fmaf(qf1.y, kf1.y, dot);
        dot = fmaf(qf2.x, kf2.x, dot);
        dot = fmaf(qf2.y, kf2.y, dot);
        dot = fmaf(qf3.x, kf3.x, dot);
        dot = fmaf(qf3.y, kf3.y, dot);
        dot = fmaf(qf4.x, kf4.x, dot);
        dot = fmaf(qf4.y, kf4.y, dot);
        dot = fmaf(qf5.x, kf5.x, dot);
        dot = fmaf(qf5.y, kf5.y, dot);
        dot = fmaf(qf6.x, kf6.x, dot);
        dot = fmaf(qf6.y, kf6.y, dot);
        dot = fmaf(qf7.x, kf7.x, dot);
        dot = fmaf(qf7.y, kf7.y, dot);

        const float score = warp_reduce_sum(dot) * softmax_scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l_val = fmaf(l_val, alpha, w);
        m_val = m_new;

        a0 = fmaf(a0, alpha, w * kf0.x);
        a1 = fmaf(a1, alpha, w * kf0.y);
        a2 = fmaf(a2, alpha, w * kf1.x);
        a3 = fmaf(a3, alpha, w * kf1.y);
        a4 = fmaf(a4, alpha, w * kf2.x);
        a5 = fmaf(a5, alpha, w * kf2.y);
        a6 = fmaf(a6, alpha, w * kf3.x);
        a7 = fmaf(a7, alpha, w * kf3.y);
        a8 = fmaf(a8, alpha, w * kf4.x);
        a9 = fmaf(a9, alpha, w * kf4.y);
        a10 = fmaf(a10, alpha, w * kf5.x);
        a11 = fmaf(a11, alpha, w * kf5.y);
        a12 = fmaf(a12, alpha, w * kf6.x);
        a13 = fmaf(a13, alpha, w * kf6.y);
        a14 = fmaf(a14, alpha, w * kf7.x);
        a15 = fmaf(a15, alpha, w * kf7.y);
      }
    }
    __syncthreads();
  }

  if (h >= num_q_heads) {
    return;
  }

  if constexpr (UseSplitK) {
    const int64_t slot_idx =
        (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits + split_id;
    if (lane == 0) {
      partial_m[slot_idx] = m_val;
      partial_l[slot_idx] = l_val;
    }
    float* po = partial_o + slot_idx * 512;
    po[(lane + 0) * 2 + 0] = a0;
    po[(lane + 0) * 2 + 1] = a1;
    po[(lane + 32) * 2 + 0] = a2;
    po[(lane + 32) * 2 + 1] = a3;
    po[(lane + 64) * 2 + 0] = a4;
    po[(lane + 64) * 2 + 1] = a5;
    po[(lane + 96) * 2 + 0] = a6;
    po[(lane + 96) * 2 + 1] = a7;
    po[(lane + 128) * 2 + 0] = a8;
    po[(lane + 128) * 2 + 1] = a9;
    po[(lane + 160) * 2 + 0] = a10;
    po[(lane + 160) * 2 + 1] = a11;
    po[(lane + 192) * 2 + 0] = a12;
    po[(lane + 192) * 2 + 1] = a13;
    po[(lane + 224) * 2 + 0] = a14;
    po[(lane + 224) * 2 + 1] = a15;
  } else {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    auto* out_u32 = reinterpret_cast<uint32_t*>(
        out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512);
    const half2 o0 = __floats2half2_rn(a0 * inv_l, a1 * inv_l);
    const half2 o1 = __floats2half2_rn(a2 * inv_l, a3 * inv_l);
    const half2 o2 = __floats2half2_rn(a4 * inv_l, a5 * inv_l);
    const half2 o3 = __floats2half2_rn(a6 * inv_l, a7 * inv_l);
    const half2 o4 = __floats2half2_rn(a8 * inv_l, a9 * inv_l);
    const half2 o5 = __floats2half2_rn(a10 * inv_l, a11 * inv_l);
    const half2 o6 = __floats2half2_rn(a12 * inv_l, a13 * inv_l);
    const half2 o7 = __floats2half2_rn(a14 * inv_l, a15 * inv_l);
    out_u32[lane + 0] = *reinterpret_cast<const uint32_t*>(&o0);
    out_u32[lane + 32] = *reinterpret_cast<const uint32_t*>(&o1);
    out_u32[lane + 64] = *reinterpret_cast<const uint32_t*>(&o2);
    out_u32[lane + 96] = *reinterpret_cast<const uint32_t*>(&o3);
    out_u32[lane + 128] = *reinterpret_cast<const uint32_t*>(&o4);
    out_u32[lane + 160] = *reinterpret_cast<const uint32_t*>(&o5);
    out_u32[lane + 192] = *reinterpret_cast<const uint32_t*>(&o6);
    out_u32[lane + 224] = *reinterpret_cast<const uint32_t*>(&o7);
  }
}

__global__ __launch_bounds__(256, 4) void v41_mla_attn_combine_kernel(
    const float* __restrict__ partial_m, const float* __restrict__ partial_l,
    const float* __restrict__ partial_o, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_q_heads, int32_t num_splits) {
  __shared__ float s_w[32];
  __shared__ float s_inv_l;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || h >= num_q_heads) {
    return;
  }

  const int64_t base_slot =
      (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits;

  if (tid == 0) {
    float g_max = -1e30f;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ls = partial_l[base_slot + s];
      if (ls > 0.0f) {
        g_max = fmaxf(g_max, partial_m[base_slot + s]);
      }
    }
    float g_l = 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ls = partial_l[base_slot + s];
      if (ls > 0.0f) {
        const float factor = expf(partial_m[base_slot + s] - g_max);
        s_w[s] = factor;
        g_l += ls * factor;
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  }
  __syncthreads();

  const int32_t d0 = tid;
  const int32_t d1 = tid + 256;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float f = s_w[s];
    if (f > 0.0f) {
      const float* po = partial_o + (base_slot + s) * 512;
      acc0 = fmaf(f, po[d0], acc0);
      acc1 = fmaf(f, po[d1], acc1);
    }
  }
  const float inv_l = s_inv_l;
  __half* out_row =
      out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512;
  out_row[d0] = __float2half_rn(acc0 * inv_l);
  out_row[d1] = __float2half_rn(acc1 * inv_l);
}

// Everything one launch of the scalar kernels reads, whichever cache format.
struct ScalarAttnLaunch {
  const __half* q_fp16;
  const __half* win_cache_fp16;
  const void* comp_cache;               // FP16 rows, or INT8 rows when Int8
  const float* comp_scales_fp32;        // INT8 only: [rows, 8]
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* topk_indices;
  const float* attn_sink_fp32;
  __half* out_fp16;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;
  int32_t window_size;
  int32_t topk;
  float softmax_scale;
};

// Heads per CTA of the scalar kernels, and the split-K of a launch: a token's key list is cut
// into kScalarSplits parts (twice as many for one or two tokens) for up to kScalarSplitMaxTokens
// tokens.
constexpr int32_t kScalarCtaHeads = 8;
constexpr int32_t kScalarSplitMaxTokens = 8;
constexpr int32_t kScalarSplits = 8;

// Parts a launch cuts every token's key list into; 1 (no split-K) for more tokens than it splits
// and for a workspace that does not hold the partial results.
inline int32_t v41_mla_scalar_splits(const ScalarAttnLaunch& a) {
  if (a.num_tokens > kScalarSplitMaxTokens || a.workspace == nullptr) {
    return 1;
  }
  const int32_t desired = (a.num_tokens <= 2) ? 2 * kScalarSplits : kScalarSplits;
  const size_t total_slots =
      static_cast<size_t>(a.num_tokens) * a.num_q_heads * desired;
  const size_t m_bytes =
      ((total_slots * sizeof(float) + 255u) & ~size_t(255u));
  const size_t l_bytes = m_bytes;
  const size_t o_bytes = total_slots * 512u * sizeof(float);
  return (m_bytes + l_bytes + o_bytes <= a.workspace_bytes) ? desired : 1;
}

// Generic-head launch (D == 512, any head count): 8 heads per CTA, split-K
// for small token counts.
template <bool Int8>
OnecatStatus v41_mla_scalar_launch(const ScalarAttnLaunch& a,
                                   cudaStream_t cu_stream) {
  const int32_t head_groups = (a.num_q_heads + kScalarCtaHeads - 1) / kScalarCtaHeads;
  const int32_t num_splits = v41_mla_scalar_splits(a);

  OnecatStatus st = ONECAT_OK;
  if (num_splits > 1) {
    const size_t total_slots =
        static_cast<size_t>(a.num_tokens) * a.num_q_heads * num_splits;
    const size_t m_bytes =
        ((total_slots * sizeof(float) + 255u) & ~size_t(255u));
    auto* ws = static_cast<uint8_t*>(a.workspace);
    auto* pm = reinterpret_cast<float*>(ws);
    auto* pl = reinterpret_cast<float*>(ws + m_bytes);
    auto* po = reinterpret_cast<float*>(ws + 2u * m_bytes);
    const dim3 grid(static_cast<unsigned int>(a.num_tokens),
                    static_cast<unsigned int>(head_groups),
                    static_cast<unsigned int>(num_splits));
    v41_mla_attn_kernel<true, Int8><<<grid, 256, 0, cu_stream>>>(
        a.q_fp16, a.win_cache_fp16, a.comp_cache, a.block_table,
        a.token_to_seq, a.positions, a.topk_indices,
        a.attn_sink_fp32, a.out_fp16, pm, pl, po, a.num_tokens, a.num_q_heads,
        a.max_blocks_per_seq, a.block_size, a.ratio, a.window_size, a.topk,
        a.softmax_scale, num_splits, a.comp_scales_fp32);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    Int8 ? "onecat_attn_mla_latent_int8(splitk)"
                                         : "onecat_attn_mla_fp16(splitk)");
    if (st != ONECAT_OK) return st;
    const dim3 cgrid(static_cast<unsigned int>(a.num_tokens),
                     static_cast<unsigned int>(a.num_q_heads));
    v41_mla_attn_combine_kernel<<<cgrid, 256, 0, cu_stream>>>(
        pm, pl, po, a.out_fp16, a.num_tokens, a.num_q_heads, num_splits);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    Int8 ? "onecat_attn_mla_latent_int8(combine)"
                                         : "onecat_attn_mla_fp16(combine)");
  } else {
    const dim3 grid(static_cast<unsigned int>(a.num_tokens),
                    static_cast<unsigned int>(head_groups));
    v41_mla_attn_kernel<false, Int8><<<grid, 256, 0, cu_stream>>>(
        a.q_fp16, a.win_cache_fp16, a.comp_cache, a.block_table,
        a.token_to_seq, a.positions, a.topk_indices,
        a.attn_sink_fp32, a.out_fp16, nullptr, nullptr, nullptr, a.num_tokens,
        a.num_q_heads, a.max_blocks_per_seq, a.block_size, a.ratio,
        a.window_size, a.topk, a.softmax_scale, 1, a.comp_scales_fp32);
    st = onecat::detail::check_cuda(
        cudaGetLastError(),
        Int8 ? "onecat_attn_mla_latent_int8" : "onecat_attn_mla_fp16");
  }
  return st;
}

}  // namespace

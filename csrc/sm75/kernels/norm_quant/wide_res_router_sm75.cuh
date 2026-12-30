// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 Wide Residual, MoE Sigmoid-Bias TopK & Spec Selector Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#pragma once

// ============================================================================
// 2. Mistral 5 Wide-Residual, Clamped-ReLU^2 & Sigmoid-Bias Top-K
// ============================================================================

__global__ __launch_bounds__(256, 4) void wide_res_init_sm75_kernel(
    const half* __restrict__ hidden_in, half* __restrict__ streams_out,
    int32_t num_tokens, int32_t num_streams, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const half* src = hidden_in + static_cast<size_t>(tok) * hidden_size;
  half* dst_base =
      streams_out + static_cast<size_t>(tok) * num_streams * hidden_size;
  for (int d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += 256) {
    const half v = __ldg(src + d);
    for (int s = 0; s < num_streams; ++s) {
      dst_base[static_cast<size_t>(s) * hidden_size + d] = v;
    }
  }
}

__global__ __launch_bounds__(256, 2)
void wide_res_write_read_rmsnorm_sm75_kernel(
    const half* __restrict__ streams_in, half* __restrict__ streams_out,
    const half* __restrict__ update, const half* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ read_logit1, const half* __restrict__ norm_w1,
    half* __restrict__ out1, const float* __restrict__ read_logit2,
    const half* __restrict__ norm_w2, half* __restrict__ out2,
    int32_t num_tokens, int32_t num_streams, int32_t hidden_size,
    float max_forget, float eps1, float eps2) {
  __shared__ float s_w[8], s_r[8], s_f1[8], s_f2[8];
  __shared__ float s_red1[8], s_red2[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const bool has_w = (update != nullptr && streams_out != nullptr &&
                      write_logit != nullptr && retention_logit != nullptr);
  const bool has_r1 =
      (read_logit1 != nullptr && norm_w1 != nullptr && out1 != nullptr);
  const bool has_r2 =
      (read_logit2 != nullptr && norm_w2 != nullptr && out2 != nullptr);

  if (tid < num_streams) {
    if (has_w) {
      s_w[tid] = 2.0f * sigmoid_f32(__ldg(write_logit + tid));
      const float neg_ret = 1.0f / (1.0f + __expf(__ldg(retention_logit + tid)));
      s_r[tid] = fmaf(neg_ret, -max_forget, 1.0f);
    }
    if (has_r1) {
      s_f1[tid] =
          __half2float(__float2half_rn(sigmoid_f32(__ldg(read_logit1 + tid))));
    }
    if (has_r2) {
      s_f2[tid] =
          __half2float(__float2half_rn(sigmoid_f32(__ldg(read_logit2 + tid))));
    }
  }
  __syncthreads();

  const size_t st_stride = static_cast<size_t>(num_streams) * hidden_size;
  const half* sin_row = streams_in + static_cast<size_t>(tok) * st_stride;
  half* sout_row =
      has_w ? (streams_out + static_cast<size_t>(tok) * st_stride) : nullptr;
  const half* up_row =
      has_w ? (update + static_cast<size_t>(tok) * hidden_size) : nullptr;
  const half* ex_row =
      (has_w && extra_update != nullptr)
          ? (extra_update + static_cast<size_t>(tok) * hidden_size)
          : nullptr;

  float sq1 = 0.0f, sq2 = 0.0f;
  for (int d = tid; d < hidden_size; d += 256) {
    float u = 0.0f;
    if (has_w) {
      u = __half2float(__ldg(up_row + d));
      if (ex_row != nullptr) u += __half2float(__ldg(ex_row + d));
    }
    float m1 = 0.0f, m2 = 0.0f;
    for (int s = 0; s < num_streams; ++s) {
      const size_t off = static_cast<size_t>(s) * hidden_size + d;
      float xv = __half2float(__ldg(sin_row + off));
      if (has_w) {
        const half nh = __float2half_rn(fmaf(u, s_w[s], xv * s_r[s]));
        sout_row[off] = nh;
        xv = __half2float(nh);
      }
      if (has_r1) m1 = fmaf(s_f1[s], xv, m1);
      if (has_r2) m2 = fmaf(s_f2[s], xv, m2);
    }
    if (has_r1) {
      out1[static_cast<size_t>(tok) * hidden_size + d] = __float2half_rn(m1);
      sq1 = fmaf(m1, m1, sq1);
    }
    if (has_r2) {
      out2[static_cast<size_t>(tok) * hidden_size + d] = __float2half_rn(m2);
      sq2 = fmaf(m2, m2, sq2);
    }
  }

  if (has_r1 || has_r2) {
    sq1 = warp_reduce_sum(sq1);
    sq2 = warp_reduce_sum(sq2);
    if (lane == 0) {
      s_red1[warp] = sq1;
      s_red2[warp] = sq2;
    }
    __syncthreads();
    float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot1 += s_red1[w];
      tot2 += s_red2[w];
    }
    const float rstd1 = rsqrtf(tot1 / static_cast<float>(hidden_size) + eps1);
    const float rstd2 = rsqrtf(tot2 / static_cast<float>(hidden_size) + eps2);
    for (int d = tid; d < hidden_size; d += 256) {
      const size_t idx = static_cast<size_t>(tok) * hidden_size + d;
      if (has_r1) {
        out1[idx] = __float2half_rn(__half2float(out1[idx]) * rstd1 *
                                    __half2float(__ldg(norm_w1 + d)));
      }
      if (has_r2) {
        out2[idx] = __float2half_rn(__half2float(out2[idx]) * rstd2 *
                                    __half2float(__ldg(norm_w2 + d)));
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void clamped_relu2_fp16_sm75_kernel(
    const half* __restrict__ input, half* __restrict__ output, int64_t numel,
    float clamp_scale) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  const float x = __half2float(__ldg(input + i));
  if (isnan(x)) {
    output[i] = input[i];
    return;
  }
  const float c =
      (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x / clamp_scale)) : x;
  const float ch = __half2float(__float2half_rn(c));
  const float r = fmaxf(ch, 0.0f);
  output[i] = __float2half_rn(r * r);
}

__global__ __launch_bounds__(128, 4) void moe_gate_gemv_f32_sm75_kernel(
    const half* __restrict__ hidden, const half* __restrict__ weight,
    float* __restrict__ out_logits, int32_t m, int32_t num_experts,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t e = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= m || e >= num_experts) return;
  const half* xr = hidden + static_cast<size_t>(tok) * hidden_size;
  const half* wr = weight + static_cast<size_t>(e) * hidden_size;
  float acc = 0.0f;
  if ((hidden_size & 7) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
    const int32_t kv = hidden_size >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    for (int32_t j = lane; j < kv; j += 32) {
      acc += dot8_u4_fp16(__ldg(x4 + j), ld_global_cs_u4(w4 + j));
    }
  } else {
    for (int32_t j = lane; j < hidden_size; j += 32) {
      acc = fmaf(__half2float(__ldg(xr + j)), __half2float(__ldg(wr + j)), acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) out_logits[static_cast<size_t>(tok) * num_experts + e] = acc;
}

__global__ __launch_bounds__(128, 4) void moe_sigmoid_bias_topk_sm75_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, float routed_scale,
    bool bias_on_logits) {
  __shared__ float s_scores[1024];
  __shared__ float s_choice[1024];
  __shared__ float s_topk_w[32];
  __shared__ float s_bv[4];
  __shared__ int32_t s_bi[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float* lrow = logits + static_cast<size_t>(tok) * num_experts;

  for (int e = tid; e < num_experts; e += 128) {
    const float x = __ldg(lrow + e);
    const float b = (biases != nullptr) ? __ldg(biases + e) : 0.0f;
    const float sc = sigmoid_f32(x);
    s_scores[e] = sc;
    s_choice[e] = bias_on_logits ? (x + b) : (sc + b);
  }
  __syncthreads();

  int32_t* ido = out_ids + static_cast<size_t>(tok) * top_k;
  float* wto = out_weights + static_cast<size_t>(tok) * top_k;

  for (int k = 0; k < top_k; ++k) {
    float bv = -1e30f;
    int32_t bi = num_experts;
    for (int e = tid; e < num_experts; e += 128) {
      const float c = s_choice[e];
      if (c > bv || (c == bv && e < bi)) {
        bv = c;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_bv[warp] = bv;
      s_bi[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fbv = s_bv[0];
      int32_t fbi = s_bi[0];
      for (int w = 1; w < 4; ++w) {
        if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) {
          fbv = s_bv[w];
          fbi = s_bi[w];
        }
      }
      if (fbi >= num_experts) fbi = 0;
      ido[k] = fbi;
      s_topk_w[k] = s_scores[fbi];
      s_choice[fbi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += s_topk_w[k];
    wto[tid] = (s_topk_w[tid] / fmaxf(sum, 1e-20f)) * routed_scale;
  }
}

// Zero-scratch fused Gate GEMV + Sigmoid-Bias Top-K (8.5 KiB SMEM).
__global__ __launch_bounds__(256, 2)
void moe_gate_sigmoid_bias_topk_fused_sm75_kernel(
    const half* __restrict__ hidden, const half* __restrict__ weight,
    const float* __restrict__ biases, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t num_tokens, int32_t hidden_size,
    int32_t num_experts, int32_t top_k, float routed_scale,
    bool bias_on_logits) {
  __shared__ float s_scores[1024];
  __shared__ float s_choice[1024];
  __shared__ float s_topk_w[32];
  __shared__ float s_bv[8];
  __shared__ int32_t s_bi[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const half* xr = hidden + static_cast<size_t>(tok) * hidden_size;
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);
  const int32_t kv = hidden_size >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(xr);

  for (int32_t e = warp; e < num_experts; e += 8) {
    const half* wr = weight + static_cast<size_t>(e) * hidden_size;
    float acc = 0.0f;
    if (vec8) {
      const uint4* w4 = reinterpret_cast<const uint4*>(wr);
      for (int32_t j = lane; j < kv; j += 32) {
        acc += dot8_u4_fp16(__ldg(x4 + j), ld_global_cs_u4(w4 + j));
      }
    } else {
      for (int32_t j = lane; j < hidden_size; j += 32) {
        acc =
            fmaf(__half2float(__ldg(xr + j)), __half2float(__ldg(wr + j)), acc);
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      const float b = (biases != nullptr) ? __ldg(biases + e) : 0.0f;
      const float sc = sigmoid_f32(acc);
      s_scores[e] = sc;
      s_choice[e] = bias_on_logits ? (acc + b) : (sc + b);
    }
  }
  __syncthreads();

  int32_t* ido = out_ids + static_cast<size_t>(tok) * top_k;
  float* wto = out_weights + static_cast<size_t>(tok) * top_k;

  for (int k = 0; k < top_k; ++k) {
    float bv = -1e30f;
    int32_t bi = num_experts;
    for (int e = tid; e < num_experts; e += 256) {
      const float c = s_choice[e];
      if (c > bv || (c == bv && e < bi)) {
        bv = c;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_bv[warp] = bv;
      s_bi[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fbv = s_bv[0];
      int32_t fbi = s_bi[0];
      for (int w = 1; w < 8; ++w) {
        if (s_bv[w] > fbv || (s_bv[w] == fbv && s_bi[w] < fbi)) {
          fbv = s_bv[w];
          fbi = s_bi[w];
        }
      }
      if (fbi >= num_experts) fbi = 0;
      ido[k] = fbi;
      s_topk_w[k] = s_scores[fbi];
      s_choice[fbi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += s_topk_w[k];
    wto[tid] = (s_topk_w[tid] / fmaxf(sum, 1e-20f)) * routed_scale;
  }
}

// ============================================================================
// 3. Speculative Candidate Selector Helpers
// ============================================================================

static __device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static __device__ __forceinline__ float ordered_u32_to_f32(uint32_t o) {
  const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  return __uint_as_float(u);
}

__global__ __launch_bounds__(256, 4) void spec_topk_pack_pairs_u64_sm75_kernel(
    const float* __restrict__ vals, const int32_t* __restrict__ ids,
    uint64_t* __restrict__ out_packed, int32_t count) {
  const int32_t i =
      static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint64_t hi = static_cast<uint64_t>(f32_to_ordered_u32(vals[i])) << 32;
  const uint64_t lo = static_cast<uint64_t>(~static_cast<uint32_t>(ids[i]));
  out_packed[i] = hi | lo;
}

__global__ __launch_bounds__(32, 4) void spec_topk_merge_packed_u64_sm75_kernel(
    const uint64_t* __restrict__ gathered, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int32_t tp_size, int32_t num_rows,
    int32_t top_k) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows || threadIdx.x != 0) return;
  __shared__ uint64_t best[32];
  for (int k = 0; k < top_k; ++k) best[k] = 0ull;
  for (int r = 0; r < tp_size; ++r) {
    const uint64_t* src =
        gathered + (static_cast<size_t>(r) * num_rows + row) * top_k;
    for (int j = 0; j < top_k; ++j) {
      const uint64_t p = src[j];
      if (p > best[top_k - 1]) {
        int pos = top_k - 1;
        while (pos > 0 && p > best[pos - 1]) {
          best[pos] = best[pos - 1];
          --pos;
        }
        best[pos] = p;
      }
    }
  }
  for (int k = 0; k < top_k; ++k) {
    out_vals[static_cast<size_t>(row) * top_k + k] =
        ordered_u32_to_f32(static_cast<uint32_t>(best[k] >> 32));
    out_ids[static_cast<size_t>(row) * top_k + k] =
        static_cast<int32_t>(~static_cast<uint32_t>(best[k] & 0xFFFFFFFFull));
  }
}

__global__ __launch_bounds__(128, 4)
void spec_selector_lookup_sharded_sm75_kernel(
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ anchor_ids, half* __restrict__ out_lookup,
    int32_t batch_size, int32_t steps, int32_t top_k, int32_t rank_dim,
    int32_t vocab_start, int32_t rows_per_rank, int32_t anchor_stride) {
  const int32_t rows_succ = steps * top_k;
  const int32_t rows_per_b = rows_succ + 1 + (steps - 1) * top_k;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x);
  if (g_row >= batch_size * rows_per_b) return;
  const int32_t b = g_row / rows_per_b;
  const int32_t r = g_row % rows_per_b;

  int32_t tok_id = 0;
  const half* table = nullptr;
  if (r < rows_succ) {
    const int32_t l = r / top_k;
    const int32_t c = r % top_k;
    tok_id = cand_ids[static_cast<size_t>(b * steps + l) * top_k + c];
    table = succ_table;
  } else if (r == rows_succ) {
    tok_id = anchor_ids[static_cast<size_t>(b) * anchor_stride];
    table = pred_table;
  } else {
    const int32_t off = r - rows_succ - 1;
    const int32_t l = off / top_k;
    const int32_t p = off % top_k;
    tok_id = cand_ids[static_cast<size_t>(b * steps + l) * top_k + p];
    table = pred_table;
  }

  const int32_t local_id = tok_id - vocab_start;
  half* dst = out_lookup + static_cast<size_t>(g_row) * rank_dim;
  const bool in_shard = (local_id >= 0 && local_id < rows_per_rank);
  for (int d = static_cast<int32_t>(threadIdx.x); d < rank_dim; d += 128) {
    dst[d] = in_shard ? table[static_cast<size_t>(local_id) * rank_dim + d]
                      : __float2half(0.0f);
  }
}

__global__ __launch_bounds__(256, 2) void spec_selector_score_walk_sm75_kernel(
    const half* __restrict__ hidden_proj,
    const float* __restrict__ unary_logits,
    const half* __restrict__ lookup_reduced,
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ anchor_ids, float* __restrict__ out_scores,
    int32_t* __restrict__ out_draft_ids, int32_t batch_size, int32_t steps,
    int32_t top_k, int32_t rank_dim, int32_t vocab_size,
    int32_t anchor_stride) {
  constexpr int kWarps = 8;
  constexpr int kMaxSmemRank = 512;
  __shared__ float s_ph[kMaxSmemRank];
  __shared__ float s_ws[kWarps];
  __shared__ int32_t s_wc[kWarps];
  __shared__ int32_t s_cur_p;

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t rows_succ = steps * top_k;
  const int32_t rows_per_b = rows_succ + 1 + (steps - 1) * top_k;
  const bool sharded = (lookup_reduced != nullptr);
  const bool use_smem = (rank_dim <= kMaxSmemRank);
  if (tid == 0) s_cur_p = 0;
  __syncthreads();

  for (int32_t l = 0; l < steps; ++l) {
    const int32_t cur_p = s_cur_p;
    const int32_t bl = b * steps + l;
    const half* h_row = hidden_proj + static_cast<size_t>(bl) * rank_dim;
    const half* p_row = nullptr;
    if (sharded) {
      const int32_t poff =
          (l == 0) ? rows_succ : (rows_succ + 1 + (l - 1) * top_k + cur_p);
      p_row = lookup_reduced +
              static_cast<size_t>(b * rows_per_b + poff) * rank_dim;
    } else {
      int32_t pid =
          (l == 0) ? anchor_ids[static_cast<size_t>(b) * anchor_stride]
                   : cand_ids[static_cast<size_t>(bl - 1) * top_k + cur_p];
      pid = max(0, min(vocab_size - 1, pid));
      p_row = pred_table + static_cast<size_t>(pid) * rank_dim;
    }

    if (use_smem) {
      for (int d = tid; d < rank_dim; d += 256) {
        s_ph[d] =
            __half2float(__ldg(p_row + d)) * __half2float(__ldg(h_row + d));
      }
      __syncthreads();
    }

    float best_s = -1e30f;
    int32_t best_c = 0;
    for (int32_t c = warp; c < top_k; c += kWarps) {
      const half* s_row = nullptr;
      if (sharded) {
        s_row = lookup_reduced +
                static_cast<size_t>(b * rows_per_b + l * top_k + c) * rank_dim;
      } else {
        int32_t cid = cand_ids[static_cast<size_t>(bl) * top_k + c];
        cid = max(0, min(vocab_size - 1, cid));
        s_row = succ_table + static_cast<size_t>(cid) * rank_dim;
      }
      float dot = 0.0f;
      if (use_smem) {
        for (int d = lane; d < rank_dim; d += 32) {
          dot = fmaf(s_ph[d], __half2float(__ldg(s_row + d)), dot);
        }
      } else {
        for (int d = lane; d < rank_dim; d += 32) {
          const float ph =
              __half2float(__ldg(p_row + d)) * __half2float(__ldg(h_row + d));
          dot = fmaf(ph, __half2float(__ldg(s_row + d)), dot);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, off);
      }
      if (lane == 0) {
        const float sc =
            __ldg(unary_logits + static_cast<size_t>(bl) * top_k + c) + dot;
        if (out_scores != nullptr) {
          out_scores[(static_cast<size_t>(bl) * top_k + cur_p) * top_k + c] =
              sc;
        }
        if (sc > best_s || (sc == best_s && c < best_c)) {
          best_s = sc;
          best_c = c;
        }
      }
    }
    if (lane == 0) {
      s_ws[warp] = best_s;
      s_wc[warp] = best_c;
    }
    __syncthreads();
    if (tid == 0) {
      float g_best = -1e30f;
      int32_t g_c = 0;
      for (int w = 0; w < kWarps; ++w) {
        if (s_ws[w] > g_best || (s_ws[w] == g_best && s_wc[w] < g_c)) {
          g_best = s_ws[w];
          g_c = s_wc[w];
        }
      }
      out_draft_ids[static_cast<size_t>(b) * steps + l] =
          cand_ids[static_cast<size_t>(bl) * top_k + g_c];
      s_cur_p = g_c;
    }
    __syncthreads();
  }
}

}  // namespace


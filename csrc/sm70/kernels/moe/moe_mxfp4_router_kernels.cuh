// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// 1Cat-vLLM 2.0.0 — L2 SM70 MoE sqrt(softplus) Router Kernels.
// Included from moe_mxfp4_mid_prefill.cu.

namespace {

// Zero-SMEM, Zero-Barrier 1-warp-per-token DeepSeek-V4.1 sqrt(softplus) router
// (E=384 K=6 and DSpark5 E=128 K=3):
//   - Precomputed=true  (M<=16): 1 warp/CTA (M SMs in parallel), reads float2
//     (sc, ch) from L2, zero exp/log/sqrt, zero __syncthreads()!
//   - Precomputed=false (M>16) : 8 warps/CTA, 128-bit float4 coalesced loads,
//     zero SMEM, zero __syncthreads(), lmem == 0!
template <int E, int K, bool Precomputed>
__global__ __launch_bounds__(Precomputed ? 32 : 256, Precomputed ? 16 : 4) void
v41_router_topk_sqrtsoftplus_kernel(
    const float* __restrict__ logits_or_pairs_fp32,
    const float* __restrict__ bias_fp32, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t num_tokens,
    float routed_scaling_factor, bool norm_topk_prob) {
  constexpr int ITEMS = E / 32;
  const int warp = Precomputed ? 0 : (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tok = Precomputed ? static_cast<int>(blockIdx.x)
                              : (static_cast<int>(blockIdx.x) * 8 + warp);
  if (tok >= num_tokens) return;

  float sc[ITEMS];
  float ch[ITEMS];
  if constexpr (Precomputed) {
    const float2* row = reinterpret_cast<const float2*>(logits_or_pairs_fp32) +
                        static_cast<size_t>(tok) * E;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const float2 p = __ldg(row + i * 32 + lane);
      sc[i] = p.x;
      ch[i] = p.y;
    }
  } else {
    constexpr int VEC4S = ITEMS / 4;
    const float4* r4 = reinterpret_cast<const float4*>(
        logits_or_pairs_fp32 + static_cast<size_t>(tok) * E);
    const float4* b4 = reinterpret_cast<const float4*>(bias_fp32);
#pragma unroll
    for (int v = 0; v < VEC4S; ++v) {
      const int idx4 = v * 32 + lane;
      const float4 xv = __ldg(r4 + idx4);
      const float4 bv =
          (b4 != nullptr) ? __ldg(b4 + idx4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
      const float bs[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float x = xs[c];
        const float sp =
            (x > 20.0f) ? x
                        : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
        const float s = sqrtf(fmaxf(sp, 0.0f));
        sc[v * 4 + c] = s;
        ch[v * 4 + c] = s + bs[c];
      }
    }
  }

  int32_t win_ids[K];
  float win_ws[K];
  float sum_w = 0.0f;

#pragma unroll
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int32_t be = E;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int e = Precomputed ? (i * 32 + lane)
                                : (((i >> 2) * 32 + lane) * 4 + (i & 3));
      const float v = ch[i];
      if (v > bv || (v == bv && e < be)) {
        bv = v;
        be = e;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
      const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, mask);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
      }
    }
    if (be < 0 || be >= E) be = 0;
    float w_owner = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int e = Precomputed ? (i * 32 + lane)
                                : (((i >> 2) * 32 + lane) * 4 + (i & 3));
      if (e == be) {
        w_owner = sc[i];
        ch[i] = -INFINITY;
      }
    }
    const int owner_lane = Precomputed ? (be & 31) : ((be >> 2) & 31);
    const float w_val = __shfl_sync(0xFFFFFFFFu, w_owner, owner_lane);
    win_ids[k] = be;
    win_ws[k] = w_val;
    sum_w += w_val;
  }

  if (lane == 0) {
    float scale = routed_scaling_factor;
    if (norm_topk_prob) {
      scale /= fmaxf(sum_w, 1e-20f);
    }
    const size_t out_off = static_cast<size_t>(tok) * K;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      out_ids[out_off + k] = win_ids[k];
      out_weights[out_off + k] = win_ws[k] * scale;
    }
  }
}

// Ultra-fast 1-CTA-per-expert Router GEMV + sqrt(softplus) + bias for M <= 16:
// grid=(E, ceil_div(M, 8)), 128 threads (4 warps cooperating on K=5120 -> ONLY
// 5 uint4 loads/thread, ZERO SMEM & ZERO __syncthreads() in K-loop!).
// Bit-exact deterministic accumulation order across all M = 1..16!
__global__ __launch_bounds__(128, 8) void v41_router_gemv_scores_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const float* __restrict__ bias_fp32, float2* __restrict__ out_pairs,
    int32_t num_tokens, int32_t num_experts, int32_t hidden_size) {
  __shared__ float s_w[4][8];

  const int e = static_cast<int>(blockIdx.x);
  if (e >= num_experts) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const half* w_row = w_fp16 + static_cast<size_t>(e) * hidden_size;

  for (int tok_base = static_cast<int>(blockIdx.y) * 8; tok_base < num_tokens;
       tok_base += static_cast<int>(gridDim.y) * 8) {
    const int bm = min(8, num_tokens - tok_base);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = tid * 8; k < hidden_size; k += 1024) {
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
      const float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
      const float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
      const float2 wf2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
      const float2 wf3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < bm) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
              x_fp16 + static_cast<size_t>(tok_base + m) * hidden_size + k));
          const float2 xf0 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.x));
          const float2 xf1 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.y));
          const float2 xf2 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.z));
          const float2 xf3 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.w));
          float a = acc[m];
          a = fmaf(xf0.x, wf0.x, a);
          a = fmaf(xf0.y, wf0.y, a);
          a = fmaf(xf1.x, wf1.x, a);
          a = fmaf(xf1.y, wf1.y, a);
          a = fmaf(xf2.x, wf2.x, a);
          a = fmaf(xf2.y, wf2.y, a);
          a = fmaf(xf3.x, wf3.x, a);
          a = fmaf(xf3.y, wf3.y, a);
          acc[m] = a;
        }
      }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < bm) {
        float x = acc[m];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          x += __shfl_xor_sync(0xFFFFFFFFu, x, mask);
        }
        if (lane == 0) s_w[warp][m] = x;
      }
    }
    __syncthreads();

    if (warp == 0 && lane < bm) {
      const float x =
          (s_w[0][lane] + s_w[1][lane]) + (s_w[2][lane] + s_w[3][lane]);
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      out_pairs[static_cast<size_t>(tok_base + lane) * num_experts + e] =
          make_float2(s, s + b);
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256, 4) void moe_router_gemv_scores_generic_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const float* __restrict__ bias_fp32, float2* __restrict__ out_pairs,
    int32_t num_tokens, int32_t num_experts, int32_t hidden_size) {
  __shared__ float s_red[8];
  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (e >= num_experts) return;

  const half* w_row = w_fp16 + static_cast<size_t>(e) * hidden_size;
  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int32_t>(gridDim.y)) {
    const half* x_row = x_fp16 + static_cast<size_t>(tok) * hidden_size;
    float acc = 0.0f;
    for (int32_t k = tid; k < hidden_size; k += 256) {
      acc = fmaf(__half2float(__ldg(x_row + k)), __half2float(__ldg(w_row + k)),
                 acc);
    }
    const float x = onecat::sm70::block_reduce_sum<8>(acc, s_red);
    if (tid == 0) {
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      out_pairs[static_cast<size_t>(tok) * num_experts + e] =
          make_float2(s, s + b);
    }
    __syncthreads();
  }
}

template <bool Precomputed>
__global__
__launch_bounds__(256, 4) void moe_router_topk_sqrtsoftplus_generic_kernel(
    const float* __restrict__ logits_or_pairs_fp32,
    const float* __restrict__ bias_fp32, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t num_tokens, int32_t num_experts,
    int32_t top_k, float routed_scaling_factor, bool norm_topk_prob) {
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ float s_ws[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t out_off = static_cast<size_t>(tok) * top_k;

  auto eval_pair = [&](int32_t e) -> float2 {
    if constexpr (Precomputed) {
      return __ldg(reinterpret_cast<const float2*>(logits_or_pairs_fp32) +
                   static_cast<size_t>(tok) * num_experts + e);
    } else {
      const float x = __ldg(logits_or_pairs_fp32 +
                            static_cast<size_t>(tok) * num_experts + e);
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      return make_float2(s, s + b);
    }
  };

  float prev_val = INFINITY;
  int32_t prev_id = -1;
  float sum_w = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    float bv = -INFINITY;
    int32_t bi = num_experts;
    float bs = 0.0f;
    for (int32_t e = tid; e < num_experts; e += 256) {
      const float2 p = eval_pair(e);
      if (p.y < prev_val || (p.y == prev_val && e > prev_id)) {
        if (p.y > bv || (p.y == bv && e < bi)) {
          bv = p.y;
          bi = e;
          bs = p.x;
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      const float os = __shfl_xor_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bs = os;
      }
    }
    if (lane == 0) {
      s_wv[warp] = bv;
      s_wi[warp] = bi;
      s_ws[warp] = bs;
    }
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? s_wv[lane] : -INFINITY;
      int32_t id = (lane < 8) ? s_wi[lane] : num_experts;
      float sc = (lane < 8) ? s_ws[lane] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        const float os = __shfl_xor_sync(0xffffffffu, sc, off);
        if (ov > v || (ov == v && oi < id)) {
          v = ov;
          id = oi;
          sc = os;
        }
      }
      if (lane == 0) {
        s_wv[0] = v;
        s_wi[0] = id;
        s_ws[0] = sc;
      }
    }
    __syncthreads();
    prev_val = s_wv[0];
    prev_id = s_wi[0];
    sum_w += s_ws[0];
    if (tid == 0) {
      const int32_t safe_id =
          (prev_id >= 0 && prev_id < num_experts) ? prev_id : 0;
      out_ids[out_off + k] = safe_id;
      out_weights[out_off + k] = s_ws[0];
    }
    __syncthreads();
  }

  const float scale =
      (norm_topk_prob && sum_w > 0.0f)
          ? (routed_scaling_factor / (sum_w + 1e-20f))
          : routed_scaling_factor;
  for (int32_t k = tid; k < top_k; k += 256) {
    out_weights[out_off + k] *= scale;
  }
}

}  // namespace

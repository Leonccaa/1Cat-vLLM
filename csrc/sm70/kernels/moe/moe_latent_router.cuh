// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 SM70 Fused Sigmoid+Bias Top-K Router & Route Planners
// for LatentMoE (one warp per token: M <= 6 with a one-warp planner, M <= 64
// with a 512-thread planner). Zero Torch/Python/getenv, lmem == 0B.
#pragma once

#include "moe_fused_common.cuh"

namespace onecat::sm70::moe_detail {

// Shared 1-warp zero-barrier first-occurrence route planner for S <= 64:
// uses SM70 hardware `__match_any_sync` and warp ballots/shuffles.
template <bool SrcSmem>
static __device__ __forceinline__ void route_plan_small_warp(
    const int32_t* ids_src, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max, int lane) {
  const uint32_t lt_mask = (1u << lane) - 1u;

  int32_t e0 = -1;
  if (lane < S) {
    const int32_t e = SrcSmem ? ids_src[lane] : __ldg(ids_src + lane);
    e0 = (e >= 0 && e < E) ? e : -1;
  }
  int32_t e1 = -1;
  const int S2 = (S > 32) ? (S - 32) : 0;
  if (lane < S2) {
    const int32_t e = SrcSmem ? ids_src[32 + lane] : __ldg(ids_src + 32 + lane);
    e1 = (e >= 0 && e < E) ? e : -1;
  }

  const uint32_t valid0 = __ballot_sync(0xFFFFFFFFu, e0 >= 0);
  const uint32_t valid1 = __ballot_sync(0xFFFFFFFFu, e1 >= 0);
  const uint32_t m00 = __match_any_sync(0xFFFFFFFFu, e0) & valid0;
  const uint32_t m11 = __match_any_sync(0xFFFFFFFFu, e1) & valid1;

  uint32_t m01 = 0u;
  uint32_t m10 = 0u;
#pragma unroll 1
  for (int j = 0; j < S2; ++j) {
    const int32_t ej = __shfl_sync(0xFFFFFFFFu, e1, j);
    const bool hit = (ej >= 0) && (e0 == ej);
    const uint32_t hit0 = __ballot_sync(0xFFFFFFFFu, hit);
    if (hit) m01 |= (1u << j);
    if (lane == j) m10 = hit0;
  }

  const int first0 = (e0 >= 0) ? (__ffs(m00) - 1) : 0;
  const bool is_head0 = (e0 >= 0) && (first0 == lane);
  const int cnt0 = is_head0 ? (__popc(m00) + __popc(m01)) : 0;
  const int rank0 = __popc(m00 & lt_mask);

  const int first1_in_0 = (m10 != 0u) ? (__ffs(m10) - 1) : 0;
  const int first1_in_1 = (e1 >= 0) ? (__ffs(m11) - 1) : 0;
  const bool is_head1 = (e1 >= 0) && (m10 == 0u) && (first1_in_1 == lane);
  const int cnt1 = is_head1 ? __popc(m11) : 0;
  const int rank1 = __popc(m10) + __popc(m11 & lt_mask);

  int c0_inc = cnt0;
  int c1_inc = cnt1;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n0 = __shfl_up_sync(0xFFFFFFFFu, c0_inc, off);
    const int n1 = __shfl_up_sync(0xFFFFFFFFu, c1_inc, off);
    if (lane >= off) {
      c0_inc += n0;
      c1_inc += n1;
    }
  }
  const int c0_exc = c0_inc - cnt0;
  const int c1_exc = c1_inc - cnt1;
  const int tot0 = __shfl_sync(0xFFFFFFFFu, c0_inc, 31);
  const int tot1 = __shfl_sync(0xFFFFFFFFu, c1_inc, 31);
  const int tot_pos = tot0 + tot1;

  const uint32_t heads0 = __ballot_sync(0xFFFFFFFFu, is_head0);
  const uint32_t heads1 = __ballot_sync(0xFFFFFFFFu, is_head1);
  const int ng0 = __popc(heads0);
  const int tot_ng = ng0 + __popc(heads1);

  const int base0 = __shfl_sync(0xFFFFFFFFu, c0_exc, first0);
  const int b1_from_0 = __shfl_sync(0xFFFFFFFFu, c0_exc, first1_in_0);
  const int b1_from_1 = __shfl_sync(0xFFFFFFFFu, c1_exc, first1_in_1);
  const int base1 = (m10 != 0u) ? b1_from_0 : (tot0 + b1_from_1);

  if (e0 >= 0) {
    perm[base0 + rank0] = lane;
    if (is_head0) {
      const int g = __popc(heads0 & lt_mask);
      gids[g] = e0;
      goff[g] = base0;
    }
  }
  if (e1 >= 0) {
    perm[base1 + rank1] = 32 + lane;
    if (is_head1) {
      const int g = ng0 + __popc(heads1 & lt_mask);
      gids[g] = e1;
      goff[g] = base1;
    }
  }
  for (int g = tot_ng + lane; g <= ngroups_max; g += 32) {
    goff[g] = tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

static __device__ __forceinline__ uint64_t router_shfl_u64(uint64_t v,
                                                           int mask) {
  const uint32_t lo =
      __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), mask);
  const uint32_t hi =
      __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

static __device__ __forceinline__ uint64_t router_pack_key(
    const float* __restrict__ lrow, const float* __restrict__ router_biases,
    bool has_b, int e, int E) {
  if (e >= E) return 0ull;
  const float lg = __ldg(lrow + e);
  const float b = has_b ? __ldg(router_biases + e) : 0.0f;
  float key = (1.0f / (1.0f + expf(-lg))) + b;
  if (isnan(key)) {
    key = INFINITY;
  } else if (key == 0.0f) {
    key = 0.0f;
  }
  const uint32_t u = __float_as_uint(key);
  const uint32_t ord = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
  return (static_cast<uint64_t>(ord) << 32) |
         (0xFFFFFFFFu - static_cast<uint32_t>(e));
}

// Order-preserving bits of one expert's key (sigmoid of its logit plus its bias), 0 past the last.
static __device__ __forceinline__ uint32_t router_key_bits(
    const float* __restrict__ lrow, const float* __restrict__ router_biases, int e, int E) {
  return static_cast<uint32_t>(
      router_pack_key(lrow, router_biases, router_biases != nullptr, e, E) >> 32);
}

// The ids of the `top_k` largest keys of one token, largest first, by one warp (E <= 512). Each lane
// holds 16 keys. A bound that top_k lanes reach with their own maxima leaves few keys: those are
// packed into `s_pool` ([32]) and ranked against each other. More than 32 (rare) go one by one.
static __device__ __forceinline__ void router_topk_warp(
    const float* __restrict__ lrow, const float* __restrict__ router_biases, int E, int top_k,
    uint64_t* s_pool, int32_t* s_ids, int lane) {
  uint32_t p[16];
  uint32_t top = 0u;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    p[i] = router_key_bits(lrow, router_biases, lane + 32 * i, E);
    top = max(top, p[i]);
  }
  // The top_k-th largest of the 32 maxima, down to its upper 20 bits.
  uint32_t cut = 0u, among = 0xFFFFFFFFu;
  int left = top_k;
#pragma unroll
  for (int bit = 31; bit >= 12; --bit) {
    const uint32_t ones = among & __ballot_sync(0xFFFFFFFFu, ((top >> bit) & 1u) != 0u);
    const int n = __popc(ones);
    if (n >= left) {
      among = ones;
      cut |= 1u << bit;
    } else {
      among &= ~ones;
      left -= n;
    }
  }
  cut = max(cut, 1u);
  int own = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) own += p[i] >= cut;
  int end = own;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xFFFFFFFFu, end, off);
    if (lane >= off) end += n;
  }
  const int passed = __shfl_sync(0xFFFFFFFFu, end, 31);
  auto key = [&](int i) {
    return (static_cast<uint64_t>(p[i]) << 32) | ~static_cast<uint32_t>(lane + 32 * i);
  };
  if (passed >= top_k && passed <= 32) {
    int pos = end - own;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (p[i] >= cut) s_pool[pos++] = key(i);
    }
    __syncwarp(0xFFFFFFFFu);
    if (lane < passed) {
      const uint64_t v = s_pool[lane];
      int above = 0;
#pragma unroll 4
      for (int j = 0; j < passed; ++j) above += s_pool[j] > v;
      if (above < top_k) s_ids[above] = static_cast<int32_t>(~static_cast<uint32_t>(v));
    }
  } else {
#pragma unroll 1
    for (int step = 0; step < top_k; ++step) {
      uint64_t mine = 0ull;
#pragma unroll
      for (int i = 0; i < 16; ++i) mine = (p[i] != 0u && key(i) > mine) ? key(i) : mine;
      uint64_t v = mine;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const uint64_t o = router_shfl_u64(v, mask);
        if (o > v) v = o;
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (key(i) == v) p[i] = 0u;
      }
      if (lane == 0) s_ids[step] = static_cast<int32_t>(~static_cast<uint32_t>(v));
    }
  }
  __syncwarp(0xFFFFFFFFu);
}

// Writes the ids and the normalized weights of one token.
static __device__ __forceinline__ void router_weights_warp(
    const float* __restrict__ lrow, const int32_t* s_ids, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int top_k, float routed_scale, int lane) {
  const int32_t eid = (lane < top_k) ? s_ids[lane] : 0;
  const float sc = (lane < top_k) ? (1.0f / (1.0f + expf(-__ldg(lrow + eid)))) : 0.0f;
  float w_sum = sc;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, mask);
  if (lane < top_k) {
    out_ids[lane] = eid;
    out_weights[lane] = (w_sum > 0.0f) ? ((sc / w_sum) * routed_scale) : 0.0f;
  }
}

__global__ __launch_bounds__(32, 1) void moe_latent_route_plan_small_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max) {
  route_plan_small_warp<false>(expert_ids, perm, gids, goff, S, E, ngroups_max,
                               static_cast<int>(threadIdx.x));
}

// Sigmoid+bias top-k and route plan of a decode round (M <= 6, S = M*top_k <= 64, E <= 512,
// top_k <= 16): one block, a warp per token.
__global__ __launch_bounds__(192, 1) void moe_latent_sigmoid_topk_plan_kernel(
    const float* __restrict__ logits_fp32,
    const float* __restrict__ router_biases, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int M, int E,
    int top_k, int ngroups_max, float routed_scale) {
  __shared__ uint64_t s_pool[6][32];
  __shared__ int32_t s_ids[64];
  const int tok = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float* lrow = logits_fp32 + static_cast<size_t>(tok) * E;
  const int at = tok * top_k;
  router_topk_warp(lrow, router_biases, E, top_k, s_pool[tok], s_ids + at, lane);
  router_weights_warp(lrow, s_ids + at, out_ids + at, out_weights + at, top_k, routed_scale, lane);
  __syncthreads();
  if (tok == 0) {
    route_plan_small_warp<true>(s_ids, perm, gids, goff, M * top_k, E, ngroups_max, lane);
  }
}

// Fused 1-CTA 1-warp/token (512t = 16 warps) Sigmoid+Bias Top-K + 512-thread
// SMEM Route Planner for concurrent decode/verify (M <= 64, S <= 640, E <= 512,
// top_k <= 16). Zero __syncthreads() in the top-k, lmem == 0B, SMEM = 10.6 KiB.
__global__ __launch_bounds__(512, 1) void moe_latent_sigmoid_topk_plan_mid_kernel(
    const float* __restrict__ logits_fp32,
    const float* __restrict__ router_biases, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int M, int E,
    int top_k, int ngroups_max, float routed_scale) {
  __shared__ uint64_t s_pool[16][32];
  __shared__ int32_t s_ids[640];
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  __shared__ int32_t s_w_act[16];
  __shared__ int32_t s_w_cnt[16];
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int tok = warp; tok < M; tok += 16) {
    const float* lrow = logits_fp32 + static_cast<size_t>(tok) * E;
    const int at = tok * top_k;
    router_topk_warp(lrow, router_biases, E, top_k, s_pool[warp], s_ids + at, lane);
    router_weights_warp(lrow, s_ids + at, out_ids + at, out_weights + at, top_k, routed_scale,
                        lane);
  }

  s_cnt[tid] = 0;
  __syncthreads();

  const int S = M * top_k;
  for (int idx = tid; idx < S; idx += 512) {
    const int32_t e = s_ids[idx];
    if (e >= 0 && e < E) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  const int c = (tid < E) ? s_cnt[tid] : 0;
  const int act = (c > 0) ? 1 : 0;
  int a_inc = act;
  int c_inc = c;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
    const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
    if (lane >= off) {
      a_inc += na;
      c_inc += nc;
    }
  }
  if (lane == 31) {
    s_w_act[warp] = a_inc;
    s_w_cnt[warp] = c_inc;
  }
  __syncthreads();

  if (warp == 0) {
    const int wa = (lane < 16) ? s_w_act[lane] : 0;
    const int wc = (lane < 16) ? s_w_cnt[lane] : 0;
    int wa_inc = wa;
    int wc_inc = wc;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
      if (lane >= off) {
        wa_inc += na;
        wc_inc += nc;
      }
    }
    if (lane < 16) {
      s_w_act[lane] = wa_inc - wa;
      s_w_cnt[lane] = wc_inc - wc;
    }
    if (lane == 15) {
      s_tot_ng = wa_inc;
      s_tot_pos = wc_inc;
    }
  }
  __syncthreads();

  if (tid < E) {
    const int p_exc = s_w_cnt[warp] + c_inc - c;
    s_cur[tid] = p_exc;
    if (act) {
      const int g_exc = s_w_act[warp] + a_inc - act;
      gids[g_exc] = tid;
      goff[g_exc] = p_exc;
    }
  }
  for (int g = s_tot_ng + tid; g <= ngroups_max; g += 512) {
    goff[g] = s_tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
  __syncthreads();

  for (int idx = tid; idx < S; idx += 512) {
    const int32_t e = s_ids[idx];
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_cur[e], 1);
      perm[pos] = idx;
    }
  }
}

}  // namespace onecat::sm70::moe_detail

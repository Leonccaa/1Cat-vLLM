// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Turing SM75 Mistral 5 Latent Clamped-ReLU^2 MXFP4/NVFP4 MoE Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.
#pragma once

// ============================================================================
// 3. Mistral 5 Non-Gated Latent Clamped-ReLU^2 MoE (MXFP4 & NVFP4 QPN2)
//    Streaming __ldcs 64-bit QPN2 loads, 100% SM75-safe __launch_bounds__.
// ============================================================================

static __device__ __forceinline__ void dequant16_qpn2_e2m1_f32(
    uint2 q, float2 out[8]) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpM = 0x0E000E00u;
  auto dec8 = [&](uint32_t w, int off) {
    const uint32_t v0 = ((w << 12) & kSign) | ((w << 9) & kExpM);
    const uint32_t v1 = ((w << 8) & kSign) | ((w << 5) & kExpM);
    const uint32_t v2 = ((w << 4) & kSign) | ((w << 1) & kExpM);
    const uint32_t v3 = (w & kSign) | ((w >> 3) & kExpM);
    out[off + 0] = __half22float2(*reinterpret_cast<const half2*>(&v0));
    out[off + 1] = __half22float2(*reinterpret_cast<const half2*>(&v1));
    out[off + 2] = __half22float2(*reinterpret_cast<const half2*>(&v2));
    out[off + 3] = __half22float2(*reinterpret_cast<const half2*>(&v3));
  };
  dec8(q.x, 0);
  dec8(q.y, 4);
}

static __device__ __forceinline__ float dot16_f2_u4(
    const float2 w[8], const uint4* __restrict__ ap) {
  const uint4 a01 = __ldg(ap);
  const uint4 a23 = __ldg(ap + 1);
  const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&a01.x));
  const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&a01.y));
  const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&a01.z));
  const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&a01.w));
  const float2 x4 = __half22float2(*reinterpret_cast<const half2*>(&a23.x));
  const float2 x5 = __half22float2(*reinterpret_cast<const half2*>(&a23.y));
  const float2 x6 = __half22float2(*reinterpret_cast<const half2*>(&a23.z));
  const float2 x7 = __half22float2(*reinterpret_cast<const half2*>(&a23.w));
  float lo = fmaf(
      w[0].x, x0.x,
      fmaf(w[0].y, x0.y,
           fmaf(w[1].x, x1.x,
                fmaf(w[1].y, x1.y,
                     fmaf(w[2].x, x2.x,
                          fmaf(w[2].y, x2.y,
                               fmaf(w[3].x, x3.x, w[3].y * x3.y)))))));
  float hi = fmaf(
      w[4].x, x4.x,
      fmaf(w[4].y, x4.y,
           fmaf(w[5].x, x5.x,
                fmaf(w[5].y, x5.y,
                     fmaf(w[6].x, x6.x,
                          fmaf(w[6].y, x6.y,
                               fmaf(w[7].x, x7.x, w[7].y * x7.y)))))));
  return lo + hi;
}

// Fast 1-CTA in-workspace expert grouping for S <= 128 (bitonic sort + CSR).
template <int kN>
__global__ __launch_bounds__(kN, 4) void moe_latent_plan_sm75_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ plan,
    int32_t num_slots) {
  __shared__ uint32_t s_key[kN];
  const int tid = static_cast<int>(threadIdx.x);
  s_key[tid] = (tid < num_slots)
                   ? ((static_cast<uint32_t>(__ldg(expert_ids + tid)) << 8) |
                      static_cast<uint32_t>(tid))
                   : 0xFFFFFFFFu;
  __syncthreads();

  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const uint32_t a = s_key[tid];
        const uint32_t b = s_key[ixj];
        const bool asc = ((tid & k) == 0);
        if ((asc && a > b) || (!asc && a < b)) {
          s_key[tid] = b;
          s_key[ixj] = a;
        }
      }
      __syncthreads();
    }
  }

  if (tid < num_slots) {
    plan[385 + tid] = static_cast<int32_t>(s_key[tid] & 0xFFu);
  }
  if (tid == 0) {
    int32_t ng = 0;
    int32_t prev_e = -1;
    for (int i = 0; i < num_slots; ++i) {
      const int32_t e = static_cast<int32_t>(s_key[i] >> 8);
      if (e != prev_e) {
        plan[1 + ng] = e;
        plan[129 + ng] = i;
        plan[257 + ng] = 1;
        ++ng;
        prev_e = e;
      } else {
        plan[257 + ng - 1] += 1;
      }
    }
    plan[0] = ng;
  }
}

template <bool IS_MXFP4, int kWarps>
__global__ __launch_bounds__(32 * kWarps, (kWarps <= 4) ? 4 : 2)
void moe_latent_w1_sm75_kernel(
    const half* __restrict__ hidden_states, const uint2* __restrict__ w1_qcodes,
    const uint8_t* __restrict__ w1_qscales,
    const float* __restrict__ w1_gscales,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_tokens, int32_t top_k, int32_t hidden_size, int32_t inter_size,
    float clamp_limit) {
  __shared__ float s_acc[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= num_tokens * top_k) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const bool col_ok = (col < inter_size);

  const int32_t tok = slot / top_k;
  const int32_t e = __ldg(expert_ids + slot);
  const float gs = (w1_gscales != nullptr) ? __ldg(w1_gscales + e) : 1.0f;
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t g32_cnt = hidden_size >> 5;
  const int32_t n_tiles = inter_size >> 5;
  const uint4* a_row = reinterpret_cast<const uint4*>(
      hidden_states + static_cast<size_t>(tok) * hidden_size);

  const uint2* ec =
      w1_qcodes + (static_cast<size_t>(e) * n_tiles + tile) * g16_cnt * 32u +
      lane;
  const uint8_t* es = w1_qscales +
                      (static_cast<size_t>(e) * n_tiles + tile) *
                          (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
                      lane;

  float acc = 0.0f;
  if (col_ok && warp < g16_cnt) {
    uint2 q_cur = __ldcs(ec + static_cast<size_t>(warp) * 32u);
    uint8_t s_cur =
        __ldg(es + static_cast<size_t>(IS_MXFP4 ? (warp >> 1) : warp) * 32u);
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 q_nxt = (gn < g16_cnt)
                        ? __ldcs(ec + static_cast<size_t>(gn) * 32u)
                        : make_uint2(0u, 0u);
      uint8_t s_nxt =
          (gn < g16_cnt)
              ? __ldg(es + static_cast<size_t>(IS_MXFP4 ? (gn >> 1) : gn) * 32u)
              : 0u;
      if constexpr (IS_MXFP4) {
        acc = fmaf(dot16_qpn2_e2m1_unscaled(q_cur, a_row + g * 2),
                   ue8m0_to_f32(s_cur), acc);
      } else {
        acc += dot16_qpn2_nvfp4(q_cur, s_cur, a_row + g * 2);
      }
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
  }
  s_acc[warp][lane] = acc;
  __syncthreads();
  if (warp == 0 && col_ok) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += s_acc[w][lane];
    const float mult = IS_MXFP4 ? (gs * 16384.0f) : (gs * 128.0f);
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half(clamped_relu2_f32(sum * mult, clamp_limit));
  }
}

template <bool IS_MXFP4, int kMaxC>
__global__ __launch_bounds__(128, 4) void moe_latent_w1_grouped_sm75_kernel(
    const half* __restrict__ hidden_states, const uint2* __restrict__ w1_qcodes,
    const uint8_t* __restrict__ w1_qscales,
    const float* __restrict__ w1_gscales, const int32_t* __restrict__ plan,
    half* __restrict__ inter_slots, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float clamp_limit) {
  constexpr int kWarps = 4;
  __shared__ float s_acc[kMaxC][kWarps][32];
  __shared__ int32_t s_slots[kMaxC];
  __shared__ const uint4* s_rows[kMaxC];

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= __ldg(plan)) return;

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const bool col_ok = (col < inter_size);

  const int32_t e = __ldg(plan + 1 + grp);
  const int32_t beg = __ldg(plan + 129 + grp);
  const int32_t cnt = __ldg(plan + 257 + grp);
  const int32_t c_cap = (cnt < kMaxC) ? cnt : kMaxC;
  if (tid < c_cap) {
    const int32_t sl = __ldg(plan + 385 + beg + tid);
    s_slots[tid] = sl;
    s_rows[tid] = reinterpret_cast<const uint4*>(
        hidden_states + static_cast<size_t>(sl / top_k) * hidden_size);
  }
  __syncthreads();

  const float gs = (w1_gscales != nullptr) ? __ldg(w1_gscales + e) : 1.0f;
  const int32_t g16_cnt = hidden_size >> 4;
  const int32_t g32_cnt = hidden_size >> 5;
  const int32_t n_tiles = inter_size >> 5;

  const uint2* ec =
      w1_qcodes + (static_cast<size_t>(e) * n_tiles + tile) * g16_cnt * 32u +
      lane;
  const uint8_t* es = w1_qscales +
                      (static_cast<size_t>(e) * n_tiles + tile) *
                          (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
                      lane;

  float acc[kMaxC];
#pragma unroll
  for (int i = 0; i < kMaxC; ++i) acc[i] = 0.0f;

  if (col_ok && warp < g16_cnt) {
    uint2 q_cur = __ldcs(ec + static_cast<size_t>(warp) * 32u);
    uint8_t s_cur =
        __ldg(es + static_cast<size_t>(IS_MXFP4 ? (warp >> 1) : warp) * 32u);
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 q_nxt = (gn < g16_cnt)
                        ? __ldcs(ec + static_cast<size_t>(gn) * 32u)
                        : make_uint2(0u, 0u);
      uint8_t s_nxt =
          (gn < g16_cnt)
              ? __ldg(es + static_cast<size_t>(IS_MXFP4 ? (gn >> 1) : gn) * 32u)
              : 0u;
      if (c_cap == 1) {
        if constexpr (IS_MXFP4) {
          acc[0] = fmaf(dot16_qpn2_e2m1_unscaled(q_cur, s_rows[0] + g * 2),
                        ue8m0_to_f32(s_cur), acc[0]);
        } else {
          acc[0] += dot16_qpn2_nvfp4(q_cur, s_cur, s_rows[0] + g * 2);
        }
      } else {
        float2 wf[8];
        dequant16_qpn2_e2m1_f32(q_cur, wf);
        const float sc =
            IS_MXFP4 ? ue8m0_to_f32(s_cur) : (fp8_e4m3_to_f32(s_cur) * 128.0f);
#pragma unroll
        for (int i = 0; i < kMaxC; ++i) {
          if (i < c_cap) {
            acc[i] = fmaf(dot16_f2_u4(wf, s_rows[i] + g * 2), sc, acc[i]);
          }
        }
      }
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
  }
#pragma unroll
  for (int i = 0; i < kMaxC; ++i) {
    if (i < c_cap) s_acc[i][warp][lane] = acc[i];
  }
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float mult = IS_MXFP4 ? (gs * 16384.0f) : (gs * 128.0f);
#pragma unroll
    for (int i = 0; i < kMaxC; ++i) {
      if (i < c_cap) {
        const float v = (s_acc[i][0][lane] + s_acc[i][1][lane] +
                         s_acc[i][2][lane] + s_acc[i][3][lane]) *
                        mult;
        inter_slots[static_cast<size_t>(s_slots[i]) * inter_size + col] =
            __float2half(clamped_relu2_f32(v, clamp_limit));
      }
    }
  }
}

template <bool IS_MXFP4, int kWarps>
__global__ __launch_bounds__(32 * kWarps, (kWarps <= 4) ? 4 : 2)
void moe_latent_w2_deferred_sm75_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales,
    const float* __restrict__ w2_gscales,
    const int32_t* __restrict__ expert_ids, float* __restrict__ out_slots_fp32,
    int32_t num_slots, int32_t hidden_size, int32_t inter_size) {
  __shared__ float s_acc[kWarps][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= num_slots) return;

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const bool col_ok = (col < hidden_size);

  const int32_t e = __ldg(expert_ids + slot);
  const float gs = (w2_gscales != nullptr) ? __ldg(w2_gscales + e) : 1.0f;
  const int32_t g16_cnt = inter_size >> 4;
  const int32_t g32_cnt = inter_size >> 5;
  const int32_t n_tiles = hidden_size >> 5;
  const uint4* ir = reinterpret_cast<const uint4*>(
      inter_slots + static_cast<size_t>(slot) * inter_size);

  const uint2* ec =
      w2_qcodes + (static_cast<size_t>(e) * n_tiles + tile) * g16_cnt * 32u +
      lane;
  const uint8_t* es = w2_qscales +
                      (static_cast<size_t>(e) * n_tiles + tile) *
                          (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
                      lane;

  float acc = 0.0f;
  if (col_ok && warp < g16_cnt) {
    uint2 q_cur = __ldcs(ec + static_cast<size_t>(warp) * 32u);
    uint8_t s_cur =
        __ldg(es + static_cast<size_t>(IS_MXFP4 ? (warp >> 1) : warp) * 32u);
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 q_nxt = (gn < g16_cnt)
                        ? __ldcs(ec + static_cast<size_t>(gn) * 32u)
                        : make_uint2(0u, 0u);
      uint8_t s_nxt =
          (gn < g16_cnt)
              ? __ldg(es + static_cast<size_t>(IS_MXFP4 ? (gn >> 1) : gn) * 32u)
              : 0u;
      if constexpr (IS_MXFP4) {
        acc = fmaf(dot16_qpn2_e2m1_unscaled(q_cur, ir + g * 2),
                   ue8m0_to_f32(s_cur), acc);
      } else {
        acc += dot16_qpn2_nvfp4(q_cur, s_cur, ir + g * 2);
      }
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
  }
  s_acc[warp][lane] = acc;
  __syncthreads();
  if (warp == 0 && col_ok) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += s_acc[w][lane];
    const float mult = IS_MXFP4 ? (gs * 16384.0f) : (gs * 128.0f);
    out_slots_fp32[static_cast<size_t>(slot) * hidden_size + col] = sum * mult;
  }
}

template <bool IS_MXFP4, int kMaxC>
__global__ __launch_bounds__(256, 2)
void moe_latent_w2_deferred_grouped_sm75_kernel(
    const half* __restrict__ inter_slots, const uint2* __restrict__ w2_qcodes,
    const uint8_t* __restrict__ w2_qscales,
    const float* __restrict__ w2_gscales, const int32_t* __restrict__ plan,
    float* __restrict__ out_slots_fp32, int32_t hidden_size,
    int32_t inter_size) {
  constexpr int kWarps = 8;
  __shared__ float s_acc[kMaxC][kWarps][32];
  __shared__ int32_t s_slots[kMaxC];
  __shared__ const uint4* s_rows[kMaxC];

  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  if (grp >= __ldg(plan)) return;

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col = tile * 32 + qpn2_col_from_lane(lane);
  const bool col_ok = (col < hidden_size);

  const int32_t e = __ldg(plan + 1 + grp);
  const int32_t beg = __ldg(plan + 129 + grp);
  const int32_t cnt = __ldg(plan + 257 + grp);
  const int32_t c_cap = (cnt < kMaxC) ? cnt : kMaxC;
  if (tid < c_cap) {
    const int32_t sl = __ldg(plan + 385 + beg + tid);
    s_slots[tid] = sl;
    s_rows[tid] = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(sl) * inter_size);
  }
  __syncthreads();

  const float gs = (w2_gscales != nullptr) ? __ldg(w2_gscales + e) : 1.0f;
  const int32_t g16_cnt = inter_size >> 4;
  const int32_t g32_cnt = inter_size >> 5;
  const int32_t n_tiles = hidden_size >> 5;

  const uint2* ec =
      w2_qcodes + (static_cast<size_t>(e) * n_tiles + tile) * g16_cnt * 32u +
      lane;
  const uint8_t* es = w2_qscales +
                      (static_cast<size_t>(e) * n_tiles + tile) *
                          (IS_MXFP4 ? g32_cnt : g16_cnt) * 32u +
                      lane;

  float acc[kMaxC];
#pragma unroll
  for (int i = 0; i < kMaxC; ++i) acc[i] = 0.0f;

  if (col_ok && warp < g16_cnt) {
    uint2 q_cur = __ldcs(ec + static_cast<size_t>(warp) * 32u);
    uint8_t s_cur =
        __ldg(es + static_cast<size_t>(IS_MXFP4 ? (warp >> 1) : warp) * 32u);
    for (int32_t g = warp; g < g16_cnt; g += kWarps) {
      const int32_t gn = g + kWarps;
      uint2 q_nxt = (gn < g16_cnt)
                        ? __ldcs(ec + static_cast<size_t>(gn) * 32u)
                        : make_uint2(0u, 0u);
      uint8_t s_nxt =
          (gn < g16_cnt)
              ? __ldg(es + static_cast<size_t>(IS_MXFP4 ? (gn >> 1) : gn) * 32u)
              : 0u;
      if (c_cap == 1) {
        if constexpr (IS_MXFP4) {
          acc[0] = fmaf(dot16_qpn2_e2m1_unscaled(q_cur, s_rows[0] + g * 2),
                        ue8m0_to_f32(s_cur), acc[0]);
        } else {
          acc[0] += dot16_qpn2_nvfp4(q_cur, s_cur, s_rows[0] + g * 2);
        }
      } else {
        float2 wf[8];
        dequant16_qpn2_e2m1_f32(q_cur, wf);
        const float sc =
            IS_MXFP4 ? ue8m0_to_f32(s_cur) : (fp8_e4m3_to_f32(s_cur) * 128.0f);
#pragma unroll
        for (int i = 0; i < kMaxC; ++i) {
          if (i < c_cap) {
            acc[i] = fmaf(dot16_f2_u4(wf, s_rows[i] + g * 2), sc, acc[i]);
          }
        }
      }
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
  }
#pragma unroll
  for (int i = 0; i < kMaxC; ++i) {
    if (i < c_cap) s_acc[i][warp][lane] = acc[i];
  }
  __syncthreads();
  if (warp == 0 && col_ok) {
    const float mult = IS_MXFP4 ? (gs * 16384.0f) : (gs * 128.0f);
#pragma unroll
    for (int i = 0; i < kMaxC; ++i) {
      if (i < c_cap) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += s_acc[i][w][lane];
        out_slots_fp32[static_cast<size_t>(s_slots[i]) * hidden_size + col] =
            sum * mult;
      }
    }
  }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The recurrence of a short prompt (SM70), included in gdn_chunk_prefill.cu.
//
// The chunk kernels solve 64 tokens at a time. With fewer the tokens go one
// after the other, two a step, but every one of the 128 rows of a head's state
// is worked on by itself, so that a head keeps eight blocks busy.
//   - A block has 16 rows in the registers of its warps, eight lanes a row.
//   - The inputs of 16 tokens lie in shared memory. Those of the next 16 are on
//     their way to registers meanwhile.
//   - What two tokens have to do with each other is the same for all rows, so
//   it
//     is worked out once for all steps of a window.

constexpr int32_t kPromptWindow = 16;
constexpr int32_t kPromptStrips = 8;  // blocks of a head
constexpr int32_t kPromptRows = 128 / kPromptStrips;

struct GdnPromptSmem {
  alignas(16) float kq[2][kPromptWindow][128];
  alignas(16) float v[kPromptWindow][kPromptRows];
  alignas(16) float o[kPromptWindow][kPromptRows];
  float2 gate[kPromptWindow];         // decay and beta
  float4 between[kPromptWindow / 2];  // k0.q0, k1.q1, k0.k1, k0.q1
};

// What a thread fetches for a window: 8 numbers each of four rows of K and Q, 8
// of V, and a token's gates.
struct GdnPromptFetch {
  uint4 kq[4];
  uint4 v;
  float2 gate;
};

__device__ __forceinline__ void gdn_halves8(const uint4& in, float4& lo,
                                            float4& hi) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&in.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&in.y));
  const float2 c = __half22float2(*reinterpret_cast<const half2*>(&in.z));
  const float2 d = __half22float2(*reinterpret_cast<const half2*>(&in.w));
  lo = make_float4(a.x, a.y, b.x, b.y);
  hi = make_float4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ float gdn_dot16(const float4 (&a)[4],
                                           const float4 (&b)[4]) {
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s = fmaf(a[i].x, b[i].x, s);
    s = fmaf(a[i].y, b[i].y, s);
    s = fmaf(a[i].z, b[i].z, s);
    s = fmaf(a[i].w, b[i].w, s);
  }
  return s;
}

template <bool StateVK>
__global__ __launch_bounds__(128, 4) void gdn_prompt_strips_kernel(
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    const __half* __restrict__ v_act, const float* __restrict__ g_buf,
    const float* __restrict__ beta_buf, float* __restrict__ ssm_state,
    float* __restrict__ o_f32, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_tokens,
    int32_t num_k_heads, int32_t num_v_heads) {
  static_assert(StateVK, "a row of the state is one of V");
  constexpr int32_t W = kPromptWindow;
  __shared__ GdnPromptSmem smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, l8 = lane & 7;
  const int32_t row = warp * 4 + (lane >> 3);  // of the block's
  const int32_t row0 = static_cast<int32_t>(blockIdx.x) * kPromptRows;
  const int32_t seq = static_cast<int32_t>(blockIdx.y) / num_v_heads;
  const int32_t vh = static_cast<int32_t>(blockIdx.y) - seq * num_v_heads;
  const int32_t kh = vh / (num_v_heads / num_k_heads);
  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t T = __ldg(query_start_loc + seq + 1) - bos;
  if (T <= 0) return;
  const int32_t slot = __ldg(state_slots + seq);
  const int64_t v_tok = static_cast<int64_t>(vh) * num_tokens + bos;
  const int64_t k_tok = static_cast<int64_t>(kh) * num_tokens + bos;
  if (slot < 0) {
    for (int32_t e = tid; e < T * (kPromptRows / 4); e += 128) {
      const int32_t t = e / (kPromptRows / 4), c = e % (kPromptRows / 4);
      __stcs(reinterpret_cast<float4*>(o_f32 + (v_tok + t) * 128 + row0) + c,
             make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
    return;
  }

  float4* const state =
      reinterpret_cast<float4*>(
          ssm_state +
          (static_cast<int64_t>(slot) * num_v_heads + vh) * (128LL * 128LL) +
          static_cast<int64_t>(row0 + row) * 128) +
      l8 * 4;
  float4 st[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) st[i] = __ldcs(state + i);

  // Tokens past the end change nothing: no decay, no new part.
  const auto fetch = [&](int32_t t0) {
    GdnPromptFetch f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t e = tid + i * 128, t = t0 + ((e & 255) >> 4);
      const __half* const from = i < 2 ? k_norm : q_norm;
      f.kq[i] = t < T ? __ldcs(reinterpret_cast<const uint4*>(
                                   from + (k_tok + t) * 128) +
                               (e & 15))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
    f.v = make_uint4(0u, 0u, 0u, 0u);
    f.gate = make_float2(0.0f, 0.0f);
    if (tid < 2 * W) {
      const int32_t t = t0 + (tid >> 1);
      if (t < T) {
        f.v = __ldcs(
            reinterpret_cast<const uint4*>(v_act + (v_tok + t) * 128 + row0) +
            (tid & 1));
      }
    } else if (tid < 3 * W) {
      const int32_t t = t0 + tid - 2 * W;
      if (t < T) {
        f.gate = make_float2(__ldcs(g_buf + v_tok + t),
                             __ldcs(beta_buf + v_tok + t));
      }
    }
    return f;
  };

  GdnPromptFetch next = fetch(0);
#pragma unroll 1
  for (int32_t t0 = 0; t0 < T; t0 += W) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t e = tid + i * 128;
      float4 lo, hi;
      gdn_halves8(next.kq[i], lo, hi);
      float4* const to = reinterpret_cast<float4*>(
          &smem.kq[i >> 1][(e & 255) >> 4][(e & 15) * 8]);
      to[0] = lo;
      to[1] = hi;
    }
    if (tid < 2 * W) {
      float4 lo, hi;
      gdn_halves8(next.v, lo, hi);
      float4* const to =
          reinterpret_cast<float4*>(&smem.v[tid >> 1][(tid & 1) * 8]);
      to[0] = lo;
      to[1] = hi;
    } else if (tid < 3 * W) {
      smem.gate[tid - 2 * W] = make_float2(expf(next.gate.x), next.gate.y);
    }
    if (t0 + W < T) next = fetch(t0 + W);
    __syncthreads();

#pragma unroll 1
    for (int32_t s = warp; s < W / 2; s += 4) {
      const float4 k0 =
          *reinterpret_cast<const float4*>(&smem.kq[0][2 * s][lane * 4]);
      const float4 k1 =
          *reinterpret_cast<const float4*>(&smem.kq[0][2 * s + 1][lane * 4]);
      const float4 q0 =
          *reinterpret_cast<const float4*>(&smem.kq[1][2 * s][lane * 4]);
      const float4 q1 =
          *reinterpret_cast<const float4*>(&smem.kq[1][2 * s + 1][lane * 4]);
      const auto dot = [](const float4& a, const float4& b) {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
      };
      float4 d =
          make_float4(dot(k0, q0), dot(k1, q1), dot(k0, k1), dot(k0, q1));
#pragma unroll
      for (int x = 16; x > 0; x >>= 1) {
        d.x += __shfl_xor_sync(0xFFFFFFFFu, d.x, x);
        d.y += __shfl_xor_sync(0xFFFFFFFFu, d.y, x);
        d.z += __shfl_xor_sync(0xFFFFFFFFu, d.z, x);
        d.w += __shfl_xor_sync(0xFFFFFFFFu, d.w, x);
      }
      if (lane == 0) smem.between[s] = d;
    }
    __syncthreads();

    const int32_t n = min(W, T - t0);
#pragma unroll 1
    for (int32_t t = 0; t < n; t += 2) {
      const auto row_of = [&](int which, int32_t token, float4(&x)[4]) {
        const float4* const from =
            reinterpret_cast<const float4*>(&smem.kq[which][token][l8 * 16]);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = from[i];
      };
      float4 k0[4], k1[4];
      row_of(0, t, k0);
      row_of(0, t + 1, k1);
      float a0 = gdn_dot16(st, k0), a1 = gdn_dot16(st, k1), e0, e1;
      {
        float4 q[4];
        row_of(1, t, q);
        e0 = gdn_dot16(st, q);
        row_of(1, t + 1, q);
        e1 = gdn_dot16(st, q);
      }
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) {
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, x);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, x);
        e0 += __shfl_xor_sync(0xFFFFFFFFu, e0, x);
        e1 += __shfl_xor_sync(0xFFFFFFFFu, e1, x);
      }
      const float2 g0 = smem.gate[t], g1 = smem.gate[t + 1];
      const float4 b = smem.between[t >> 1];
      const float both = g0.x * g1.x;
      const float u0 = (smem.v[t][row] - g0.x * a0) * g0.y;
      const float u1 =
          (smem.v[t + 1][row] - fmaf(g1.x * b.z, u0, both * a1)) * g1.y;
      if (l8 == 0) {
        smem.o[t][row] = fmaf(u0, b.x, g0.x * e0);
        smem.o[t + 1][row] = fmaf(u1, b.y, fmaf(g1.x * b.w, u0, both * e1));
      }
      const float w0 = g1.x * u0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        st[i].x = fmaf(u1, k1[i].x, fmaf(w0, k0[i].x, both * st[i].x));
        st[i].y = fmaf(u1, k1[i].y, fmaf(w0, k0[i].y, both * st[i].y));
        st[i].z = fmaf(u1, k1[i].z, fmaf(w0, k0[i].z, both * st[i].z));
        st[i].w = fmaf(u1, k1[i].w, fmaf(w0, k0[i].w, both * st[i].w));
      }
    }
    __syncthreads();

    if (tid < n * (kPromptRows / 4)) {
      const int32_t t = tid / (kPromptRows / 4), c = tid % (kPromptRows / 4);
      __stcs(
          reinterpret_cast<float4*>(o_f32 + (v_tok + t0 + t) * 128 + row0) + c,
          *reinterpret_cast<const float4*>(&smem.o[t][c * 4]));
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) __stcs(state + i, st[i]);
}

template <bool StateVK>
void prepare_prompt_strips() {
  // Room for the blocks of several heads on one SM.
  cudaFuncSetAttribute(gdn_prompt_strips_kernel<StateVK>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

template <bool StateVK>
void launch_prompt_strips(const OnecatGdnStepDesc* desc,
                          const GdnChunkWorkspace& ws, float* ssm_state,
                          cudaStream_t cu_stream) {
  const dim3 grid(kPromptStrips, static_cast<unsigned int>(desc->num_v_heads *
                                                           desc->num_seqs));
  gdn_prompt_strips_kernel<StateVK><<<grid, 128, 0, cu_stream>>>(
      ws.q_norm, ws.k_norm, ws.v_act, ws.g_buf, ws.beta_buf, ssm_state,
      ws.o_f32, desc->state_slots, desc->query_start_loc, desc->num_tokens,
      desc->num_k_heads, desc->num_v_heads);
}

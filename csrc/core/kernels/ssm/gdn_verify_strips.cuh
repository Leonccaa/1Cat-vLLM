// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Replay, verify and gated norm of the recurrence for three sequences and more,
// included in gdn_verify.cu.
//
// At these sizes the states are what takes time: 64 KB a head are read and
// written once a round, whatever is worked out with them.
//   - A block has 16 * kStrips of the 128 rows of a head's state, and works on
//   16
//     of them at a time. The next 16 rows are on their way meanwhile.
//   - What the strips need besides, and the sums they share, is there before
//   the
//     first one, so that no thread waits for another between two strips.
//   - With all 128 rows in one block the outputs stay in shared memory until
//     they are normed.

template <int32_t kStrips>
struct GdnStripsSmem {
  static constexpr int32_t kRows = 16 * kStrips;
  alignas(16) float q[kGdnVerifyTMax][128];
  alignas(16) float k[kGdnVerifyTMax][128];
  alignas(16) float rk[kGdnVerifyTMax][128];
  alignas(16) float v[kGdnVerifyTMax][kRows];
  alignas(16) float rv[kGdnVerifyTMax][kRows];
  alignas(16) float o[kStrips == 8 ? kGdnVerifyTMax : 1][128];
  alignas(16) __half vseq[3 + kGdnVerifyTMax][kRows];
  alignas(16) __half vw[4][kRows];
  float vb[kRows];
  float2 gb[kGdnVerifyTMax];
  float2 rgb[kGdnVerifyTMax];
  float kq[kGdnVerifyTMax];
  bool last;
};

template <int32_t kStrips>
__global__ __launch_bounds__(256, 3) void gdn_verify_strips_kernel(
    const __half* __restrict__ qkv_ptr, const __half* __restrict__ z_ptr,
    const __half* __restrict__ b_ptr, const __half* __restrict__ a_ptr,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ norm_weight,
    __half* __restrict__ conv_state, float* __restrict__ ssm_state,
    float* __restrict__ rbuf, __half* __restrict__ conv_hist,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ replay_lens, const int32_t* __restrict__ rmap,
    __half* __restrict__ output, __half* __restrict__ out_k16,
    float* __restrict__ o_f32_scratch, int32_t num_tokens, int32_t num_k_heads,
    int32_t num_v_heads, int32_t num_slots, int32_t rbuf_nmax,
    int32_t qkv_row_stride, int32_t z_row_stride, int32_t ba_row_stride,
    float rms_eps, bool dt_bias_fp32, bool gemma_norm) {
  static_assert(kStrips == 2 || kStrips == 4 || kStrips == 8);
  constexpr int32_t kGridX = 8 / kStrips;
  constexpr int32_t kRows = 16 * kStrips;  // of the state, a block's
  constexpr bool kWhole = kGridX == 1;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t hw = lane >> 4, l16 = lane & 15;
  const int32_t row0 = static_cast<int32_t>(blockIdx.x) * kRows;
  const int32_t n = static_cast<int32_t>(blockIdx.y) / num_v_heads;
  const int32_t hv = static_cast<int32_t>(blockIdx.y) - n * num_v_heads;
  const int32_t bos =
      query_start_loc != nullptr ? __ldg(query_start_loc + n) : 0;
  const int32_t eos =
      query_start_loc != nullptr ? __ldg(query_start_loc + n + 1) : 0;
  const int32_t Tc = min(max(0, eos - bos), kGdnVerifyTMax);
  const int32_t R0 = replay_lens != nullptr
                         ? min(max(0, __ldg(replay_lens + n)), kGdnVerifyTMax)
                         : 0;
  if (Tc == 0 && R0 == 0) return;

  const int32_t slot0 = __ldg(state_slots + n);
  const int32_t rmap_n = __ldg(rmap + n);
  const int32_t rs = rmap_n >> 1;
  if (slot0 < 0 || slot0 >= num_slots || rmap_n < 0 || rs >= rbuf_nmax) {
    // No such state: the outputs are zero.
    if (Tc > 0 && output != nullptr && warp < Tc) {
      const int32_t tok = bos + warp;
      const __half zero = __float2half_rn(0.0f);
      for (int32_t c = lane; c < kRows; c += 32) {
        const int32_t col = row0 + c;
        output[(static_cast<int64_t>(tok) * num_v_heads + hv) * 128 + col] =
            zero;
        if (out_k16 != nullptr) {
          const int64_t grp = static_cast<int64_t>(hv) * 8 + (col >> 4);
          out_k16[(grp * static_cast<int64_t>(num_tokens) + tok) * 16 +
                  (col & 15)] = zero;
        }
      }
    }
    return;
  }

  // The first strip's states are on their way while the rest is made ready.
  float* st_row =
      ssm_state +
      (static_cast<int64_t>(slot0) * num_v_heads + hv) * (128LL * 128LL) +
      static_cast<int64_t>(row0 + warp * 2 + hw) * 128LL;
  float4 st0 = __ldcs(reinterpret_cast<const float4*>(st_row) + l16);
  float4 st1 = __ldcs(reinterpret_cast<const float4*>(st_row) + 16 + l16);

  if (blockIdx.x == 0 && Tc > 0 && z_ptr != nullptr) {
    if (warp < Tc && (lane & 3) == 0) {
      gdn_prefetch_l2(z_ptr + static_cast<int64_t>(bos + warp) * z_row_stride +
                      static_cast<int64_t>(hv) * 128 + lane * 4);
    }
    if (blockIdx.y == 0 && warp == 0 && (lane & 3) == 0) {
      gdn_prefetch_l2(norm_weight + lane * 4);
    }
  }

  __shared__ GdnStripsSmem<kStrips> smem;
  const int32_t gqa_ratio = num_v_heads / num_k_heads;
  const int32_t kh = hv / gqa_ratio;
  const bool is_h_owner = hv == kh * gqa_ratio;
  const int32_t q_d = num_k_heads * 128, v_d = num_v_heads * 128;
  const int32_t qkv_d = 2 * q_d + v_d;
  const int32_t v_ch = 2 * q_d + hv * 128 + row0;  // this block's first channel
  // What a round leaves for the next one lies on the side that it doesn't read.
  const auto rb_of = [&](uint32_t side) {
    return rbuf + (static_cast<int64_t>(side) * rbuf_nmax + rs) *
                      gdn_verify_rbuf_seq_floats(num_k_heads, num_v_heads);
  };
  const auto ch_of = [&](uint32_t side) {
    return conv_hist + (static_cast<int64_t>(side) * rbuf_nmax + rs) *
                           (static_cast<int64_t>(kGdnVerifyTMax) * qkv_d);
  };

  {
    const uint32_t side = static_cast<uint32_t>(rmap_n & 1);
    const float* prv_rb = rb_of(side ^ 1u);
    const __half* prv_ch = ch_of(side ^ 1u);
    __half* cur_ch = ch_of(side);
    __half* cs_base = conv_state + static_cast<int64_t>(slot0) * qkv_d * 3;
    // The three inputs before this round's, after the replayed ones.
    const auto committed = [&](int32_t ch, __half(&c)[3]) {
      const __half* cs = cs_base + static_cast<int64_t>(ch) * 3;
#pragma unroll
      for (int32_t i = 0; i < 3; ++i) {
        const int32_t at = R0 + i;
        c[i] = at < 3
                   ? __ldg(cs + at)
                   : __ldg(prv_ch + static_cast<int64_t>(at - 3) * qkv_d + ch);
      }
    };

    if (warp < R0) {
      *reinterpret_cast<float4*>(&smem.rk[warp][lane * 4]) =
          __ldg(reinterpret_cast<const float4*>(
                    prv_rb + (warp * num_k_heads + kh) * 128) +
                lane);
      if (lane < 4 * kStrips) {
        *reinterpret_cast<float4*>(&smem.rv[warp][lane * 4]) =
            __ldg(reinterpret_cast<const float4*>(
                      prv_rb + kGdnVerifyTMax * q_d +
                      (warp * num_v_heads + hv) * 128 + row0) +
                  lane);
      }
      if (lane == 0) {
        smem.rgb[warp] = __ldg(reinterpret_cast<const float2*>(
                                   prv_rb + kGdnVerifyTMax * (q_d + v_d)) +
                               warp * num_v_heads + hv);
      }
    }
    if (tid < kRows) {
      const int32_t ch = v_ch + tid;
      __half c[3];
      committed(ch, c);
      if (R0 > 0) {
        __half* cs = cs_base + static_cast<int64_t>(ch) * 3;
#pragma unroll
        for (int32_t i = 0; i < 3; ++i) cs[i] = c[i];
      }
      if (Tc > 0) {
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(
            conv_weight + static_cast<int64_t>(ch) * 4));
        const auto* wh = reinterpret_cast<const __half*>(&w);
#pragma unroll
        for (int32_t i = 0; i < 3; ++i) smem.vseq[i][tid] = c[i];
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) smem.vw[i][tid] = wh[i];
        smem.vb[tid] =
            conv_bias != nullptr ? __half2float(__ldg(conv_bias + ch)) : 0.0f;
      }
    }
    if (warp < Tc) {
      for (int32_t c = lane * 2; c < kRows; c += 64) {
        *reinterpret_cast<uint32_t*>(&smem.vseq[3 + warp][c]) =
            __ldg(reinterpret_cast<const uint32_t*>(
                qkv_ptr + static_cast<int64_t>(bos + warp) * qkv_row_stride +
                v_ch + c));
      }
    }

    const bool is_k = tid >= 128;
    const int32_t c_local = tid & 127;
    const int32_t qk_ch = (is_k ? q_d : 0) + kh * 128 + c_local;
    __half qk[3];
    committed(qk_ch, qk);
    if (Tc > 0) {
      const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(
          conv_weight + static_cast<int64_t>(qk_ch) * 4));
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
      const float cb =
          conv_bias != nullptr ? __half2float(__ldg(conv_bias + qk_ch)) : 0.0f;
      float c0 = __half2float(qk[0]);
      float c1 = __half2float(qk[1]);
      float c2 = __half2float(qk[2]);
      float* dst_col = is_k ? &smem.k[0][c_local] : &smem.q[0][c_local];
      const bool write_qk_hist = blockIdx.x == 0 && is_h_owner;
      for (int32_t t = 0; t < Tc; ++t) {
        const __half xt_h = __ldg(
            qkv_ptr + static_cast<int64_t>(bos + t) * qkv_row_stride + qk_ch);
        if (write_qk_hist) {
          cur_ch[static_cast<int64_t>(t) * qkv_d + qk_ch] = xt_h;
        }
        const float xt = __half2float(xt_h);
        const float conv_val = fmaf(
            c0, w01.x, fmaf(c1, w01.y, fmaf(c2, w23.x, fmaf(xt, w23.y, cb))));
        c0 = c1;
        c1 = c2;
        c2 = xt;
        dst_col[t * 128] = silu_f32(conv_val);
      }

      if (warp == 7 && lane < Tc) {
        const float neg_exp_a = -expf(__ldg(a_log + hv));
        const float dt_b =
            dt_bias_fp32
                ? __ldg(static_cast<const float*>(dt_bias) + hv)
                : __half2float(__ldg(static_cast<const __half*>(dt_bias) + hv));
        const int64_t ba_row = static_cast<int64_t>(bos + lane) * ba_row_stride;
        const float b_val = __half2float(__ldg(b_ptr + ba_row + hv));
        const float a_val = __half2float(__ldg(a_ptr + ba_row + hv));
        const float decay = expf(neg_exp_a * softplus_f32(a_val + dt_b));
        const float beta = sigmoid_f32(b_val);
        smem.gb[lane] = make_float2(decay, beta);
      }
    }

    __syncthreads();

    // The inputs of Q and K are shared by the blocks of `gqa_ratio` heads: with
    // fewer than three replayed ones, the last block that read them writes.
    if (tid == 0) {
      smem.last = R0 >= 3 && blockIdx.x == 0 && is_h_owner;
      if (R0 > 0 && R0 < 3) {
        const unsigned blocks = static_cast<unsigned>(kGridX * gqa_ratio);
        unsigned* done = &g_gdn_verify_conv_done[n * num_k_heads + kh];
        smem.last = gdn_atomic_add_acq_rel_gpu(done, 1u) == blocks - 1u;
        if (smem.last) *done = 0u;
      }
    }

    if (warp < Tc) {
      for (int32_t c = lane; c < kRows; c += 32) {
        const float v0 = __half2float(smem.vseq[warp + 0][c]);
        const float v1 = __half2float(smem.vseq[warp + 1][c]);
        const float v2 = __half2float(smem.vseq[warp + 2][c]);
        const float v3 = __half2float(smem.vseq[warp + 3][c]);
        const float w0 = __half2float(smem.vw[0][c]);
        const float w1 = __half2float(smem.vw[1][c]);
        const float w2 = __half2float(smem.vw[2][c]);
        const float w3 = __half2float(smem.vw[3][c]);
        smem.v[warp][c] = silu_f32(
            fmaf(v0, w0, fmaf(v1, w1, fmaf(v2, w2, fmaf(v3, w3, smem.vb[c])))));
      }
      const float4 q4 =
          *reinterpret_cast<const float4*>(&smem.q[warp][lane * 4]);
      const float4 k4 =
          *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]);
      float sq =
          fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
      float sk =
          fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
      float skq =
          fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
      sq = warp_reduce_sum(sq);
      sk = warp_reduce_sum(sk);
      skq = warp_reduce_sum(skq);
      constexpr float kInvSqrt128 = 0.08838834764831844f;
      const float rq = rsqrtf(sq + 1e-6f) * kInvSqrt128;
      const float rk = rsqrtf(sk + 1e-6f);
      if (lane == 0) smem.kq[warp] = skq * rq * rk;
      *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
          make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
      *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) =
          make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
    }
    __syncthreads();

    if (R0 > 0 && smem.last) {
      __half* cs = cs_base + static_cast<int64_t>(qk_ch) * 3;
#pragma unroll
      for (int32_t i = 0; i < 3; ++i) cs[i] = qk[i];
    }
  }

  // Two steps of the recurrence at a time, a row of the state on 16 lanes.
#pragma unroll 1
  for (int32_t strip = 0; strip < kStrips; ++strip) {
    const int32_t row =
        strip * 16 + warp * 2;  // and the next one, of the block's
    float4 next0 = st0, next1 = st1;
    if (strip + 1 < kStrips) {
      next0 = __ldcs(reinterpret_cast<const float4*>(st_row + 16 * 128) + l16);
      next1 =
          __ldcs(reinterpret_cast<const float4*>(st_row + 16 * 128) + 16 + l16);
    }

    if (R0 > 0) {
      int32_t t = 0;
#pragma unroll 1
      for (; t + 1 < R0; t += 2) {
        const float4 k0a =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 k0b =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        const float4 k1a =
            *reinterpret_cast<const float4*>(&smem.rk[t + 1][l16 * 4]);
        const float4 k1b =
            *reinterpret_cast<const float4*>(&smem.rk[t + 1][64 + l16 * 4]);
        float d0 = gdn_dot8(st0, st1, k0a, k0b);
        float d1 = gdn_dot8(st0, st1, k1a, k1b);
        float c10 = gdn_dot8(k1a, k1b, k0a, k0b);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, s);
          d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, s);
          c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, s);
        }
        const float2 rgb0 = smem.rgb[t];
        const float2 rgb1 = smem.rgb[t + 1];
        const float g0 = rgb0.x, b0 = rgb0.y, g1 = rgb1.x, b1 = rgb1.y;
        const float g01 = g0 * g1;
        const float u0 = (smem.rv[t][row + hw] - g0 * d0) * b0;
        const float u1 =
            (smem.rv[t + 1][row + hw] - fmaf(g1 * c10, u0, g01 * d1)) * b1;
        const float w0 = g1 * u0;
        gdn_upd_f4_2step(st0, g01, w0, k0a, u1, k1a);
        gdn_upd_f4_2step(st1, g01, w0, k0b, u1, k1b);
      }
      if (t < R0) {
        const float2 rgb = smem.rgb[t];
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        float d = gdn_dot8(st0, st1, ka, kb);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d += __shfl_xor_sync(0xFFFFFFFFu, d, s);
        }
        const float u = (smem.rv[t][row + hw] - rgb.x * d) * rgb.y;
        gdn_upd_f4_1step(st0, rgb.x, u, ka);
        gdn_upd_f4_1step(st1, rgb.x, u, kb);
      }
      gdn_stcs_f4(reinterpret_cast<float4*>(st_row) + l16, st0);
      gdn_stcs_f4(reinterpret_cast<float4*>(st_row) + 16 + l16, st1);
    }

    if (Tc > 0) {
      // The outputs of a warp's two rows for one token.
      const auto emit = [&](int32_t t, float o0, float o1) {
        if constexpr (kWhole) {
          smem.o[t][row] = o0;
          smem.o[t][row + 1] = o1;
        } else {
          const int64_t at =
              (static_cast<int64_t>(bos + t) * num_v_heads + hv) * 128 + row0 +
              row;
          if (o_f32_scratch != nullptr) {
            gdn_stcg_f2(reinterpret_cast<float2*>(o_f32_scratch + at),
                        make_float2(o0, o1));
          } else {
            gdn_stcg_half2(output + at, __floats2half2_rn(o0, o1));
          }
        }
      };

      int32_t tv = 0;
#pragma unroll 1
      for (; tv + 1 < Tc; tv += 2) {
        const float4 k0a =
            *reinterpret_cast<const float4*>(&smem.k[tv][l16 * 4]);
        const float4 k0b =
            *reinterpret_cast<const float4*>(&smem.k[tv][64 + l16 * 4]);
        float d0 = gdn_dot8(st0, st1, k0a, k0b);
        float oq0, oq1, m10;
        {
          const float4 q0a =
              *reinterpret_cast<const float4*>(&smem.q[tv][l16 * 4]);
          const float4 q0b =
              *reinterpret_cast<const float4*>(&smem.q[tv][64 + l16 * 4]);
          oq0 = gdn_dot8(st0, st1, q0a, q0b);
        }
        {
          const float4 q1a =
              *reinterpret_cast<const float4*>(&smem.q[tv + 1][l16 * 4]);
          const float4 q1b =
              *reinterpret_cast<const float4*>(&smem.q[tv + 1][64 + l16 * 4]);
          oq1 = gdn_dot8(st0, st1, q1a, q1b);
          m10 = gdn_dot8(q1a, q1b, k0a, k0b);
        }
        const float4 k1a =
            *reinterpret_cast<const float4*>(&smem.k[tv + 1][l16 * 4]);
        const float4 k1b =
            *reinterpret_cast<const float4*>(&smem.k[tv + 1][64 + l16 * 4]);
        float d1 = gdn_dot8(st0, st1, k1a, k1b);
        float c10 = gdn_dot8(k1a, k1b, k0a, k0b);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, s);
          d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, s);
          oq0 += __shfl_xor_sync(0xFFFFFFFFu, oq0, s);
          oq1 += __shfl_xor_sync(0xFFFFFFFFu, oq1, s);
          c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, s);
          m10 += __shfl_xor_sync(0xFFFFFFFFu, m10, s);
        }
        const float2 gb0 = smem.gb[tv];
        const float2 gb1 = smem.gb[tv + 1];
        const float g0 = gb0.x, b0 = gb0.y, g1 = gb1.x, b1 = gb1.y;
        const float g01 = g0 * g1;
        const float u0 = (smem.v[tv][row + hw] - g0 * d0) * b0;
        const float o0 = fmaf(u0, smem.kq[tv], g0 * oq0);
        const float u1 =
            (smem.v[tv + 1][row + hw] - fmaf(g1 * c10, u0, g01 * d1)) * b1;
        const float o1 =
            fmaf(u1, smem.kq[tv + 1], fmaf(g1 * m10, u0, g01 * oq1));
        const float o0_hi = __shfl_xor_sync(0xFFFFFFFFu, o0, 16);
        const float o1_hi = __shfl_xor_sync(0xFFFFFFFFu, o1, 16);
        if (lane == 0) {
          emit(tv, o0, o0_hi);
          emit(tv + 1, o1, o1_hi);
        }
        if (tv + 2 < Tc) {
          const float w0 = g1 * u0;
          gdn_upd_f4_2step(st0, g01, w0, k0a, u1, k1a);
          gdn_upd_f4_2step(st1, g01, w0, k0b, u1, k1b);
        }
      }
      if (tv < Tc) {
        const float2 gb = smem.gb[tv];
        const float kq = smem.kq[tv];
        const float4 qa =
            *reinterpret_cast<const float4*>(&smem.q[tv][l16 * 4]);
        const float4 qb =
            *reinterpret_cast<const float4*>(&smem.q[tv][64 + l16 * 4]);
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.k[tv][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.k[tv][64 + l16 * 4]);
        float d = gdn_dot8(st0, st1, ka, kb);
        float oq = gdn_dot8(st0, st1, qa, qb);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d += __shfl_xor_sync(0xFFFFFFFFu, d, s);
          oq += __shfl_xor_sync(0xFFFFFFFFu, oq, s);
        }
        const float u = (smem.v[tv][row + hw] - gb.x * d) * gb.y;
        const float ov = fmaf(u, kq, gb.x * oq);
        const float ov_hi = __shfl_xor_sync(0xFFFFFFFFu, ov, 16);
        if (lane == 0) emit(tv, ov, ov_hi);
      }
    }
    st0 = next0;
    st1 = next1;
    st_row += 16 * 128;
  }
  if (Tc == 0) return;

  // The norm of a head's outputs: by its last block.
  if constexpr (kWhole) {
    __syncthreads();
    if (warp < Tc) {
      const float4 x =
          *reinterpret_cast<const float4*>(&smem.o[warp][lane * 4]);
      gdn_verify_norm_store(make_float2(x.x, x.y), make_float2(x.z, x.w),
                            output, out_k16, z_ptr, norm_weight, bos, hv,
                            num_v_heads, num_tokens, z_row_stride, rms_eps,
                            gemma_norm, warp, lane);
    }
  } else {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      unsigned* done = &g_gdn_verify_norm_done[blockIdx.y];
      smem.last = gdn_atomic_add_acq_rel_gpu(done, 1u) ==
                  static_cast<unsigned>(kGridX - 1);
      if (smem.last) *done = 0u;
    }
    __syncthreads();
    if (smem.last) {
      __threadfence();
      gdn_verify_fused_norm_epilogue(output, out_k16, o_f32_scratch, z_ptr,
                                     norm_weight, bos, Tc, hv, num_v_heads,
                                     num_tokens, z_row_stride, rms_eps,
                                     gemma_norm, warp, lane);
    }
  }

  // What the next round replays.
  float* cur_rb = rb_of(static_cast<uint32_t>(rmap_n & 1));
  __half* cur_ch = ch_of(static_cast<uint32_t>(rmap_n & 1));
  if (tid < Tc * 4 * kStrips) {
    const int32_t t = tid / (4 * kStrips), c = tid % (4 * kStrips) * 4;
    gdn_stcs_f4(
        reinterpret_cast<float4*>(cur_rb + kGdnVerifyTMax * q_d +
                                  (t * num_v_heads + hv) * 128 + row0 + c),
        *reinterpret_cast<const float4*>(&smem.v[t][c]));
  }
  if (warp < Tc) {
    for (int32_t c = lane * 2; c < kRows; c += 64) {
      *reinterpret_cast<uint32_t*>(cur_ch + static_cast<int64_t>(warp) * qkv_d +
                                   v_ch + c) =
          *reinterpret_cast<const uint32_t*>(&smem.vseq[3 + warp][c]);
    }
    if (blockIdx.x == 0) {
      if (is_h_owner) {
        gdn_stcs_f4(reinterpret_cast<float4*>(cur_rb +
                                              (warp * num_k_heads + kh) * 128) +
                        lane,
                    *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]));
      }
      if (lane == 0) {
        gdn_stcs_f2(
            reinterpret_cast<float2*>(cur_rb + kGdnVerifyTMax * (q_d + v_d)) +
                warp * num_v_heads + hv,
            smem.gb[warp]);
      }
    }
  }
}

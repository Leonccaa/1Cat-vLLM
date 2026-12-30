// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// A decode step of the GDP recurrence in one launch: the causal convolution,
// the recurrence and the gated norm, which gdp_step.cu runs as three kernels.
//
//  - A value head of a sequence needs nothing of another head, so a block does
//    all three for one and waits for nobody.
//  - The state after every token is stored, and an SM stores no more than 32
//    bytes a cycle. While there are SMs to spare, the 64 rows of a head are
//    divided over several blocks ("parts"). Each works out the head's keys
//    itself. The norm over the head's outputs is done by the part that finishes
//    last.
//  - Every sum is taken in the order of the three kernels, so the results are
//    the same bits.
//  - Loops are left as loops. A round runs this once a layer, each time from
//    cold instruction caches.
//
// Key heads of 128, as many value heads of 64, rank 3, a convolution over 4
// tokens. lmem == 0.
#pragma once

#include "kernels/ssm/gdn_common.cuh"

#include <atomic>
#include <cstdint>

namespace onecat::sm70::gdp_detail {

inline constexpr int kDecDk = 128, kDecDv = 64, kDecRank = 3;
// Channels of a head: q, the keys of every rank, the values of every rank.
inline constexpr int kDecKeys = kDecDk * (1 + kDecRank);
inline constexpr int kDecChannels = kDecKeys + kDecRank * kDecDv;
inline constexpr float kDecInvSqrtDk = 0.08838834764831844f;
inline constexpr int kDecTokens = 4;  // tokens a block takes at a time
inline constexpr int kDecThreads = 1024;

struct GdpDecodeArgs {
  const __half *qkv, *z, *decay, *beta, *conv_w, *conv_b, *norm_w;
  const float *a_log, *dt_bias;
  __half* conv_state;
  float* state;
  float* gated;  // [tokens, heads * 64]: what the norm is taken of
  __half* output;
  const int32_t *slots, *out_slots, *starts;
  int32_t heads, num_seqs, num_tokens;
  int32_t qkv_stride, z_stride, decay_stride, beta_stride, out_stride;
  int32_t row_shift;  // a part has 1 << row_shift rows of the state
  int32_t counters;   // where this stream's counters start
  float qk_eps, rms_eps;
};

// How many rows of a head are done. The parts of a head add 64 a launch, so a
// counter is a multiple of 64 between launches and never has to be cleared.
// Launches of one stream don't overlap. Launches of two streams may, so each
// stream has counters of its own.
inline constexpr int kDecStreams = 32, kDecMaxHeads = 256;
static __device__ uint32_t g_gdp_decode_rows_done[kDecStreams * kDecMaxHeads];

static __device__ __forceinline__ float gdp_compute_decay_mul(
    float decay_raw_val, float dt_b, float neg_exp_a, float decay_lower_bound,
    bool clamp_decay) {
  const float x = decay_raw_val + dt_b;
  const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
  float g = neg_exp_a * sp;
  if (clamp_decay && g < decay_lower_bound) {
    g = decay_lower_bound;
  }
  return expf(g);
}

static __device__ __forceinline__ float gdp_dec_dot4(const float4 s,
                                                     const float4 k) {
  return fmaf(s.x, k.x, fmaf(s.y, k.y, fmaf(s.z, k.z, s.w * k.w)));
}

static __device__ __forceinline__ float4 gdp_dec_add(float f, const float4 k,
                                                     const float4 s) {
  return make_float4(fmaf(f, k.x, s.x), fmaf(f, k.y, s.y), fmaf(f, k.z, s.z),
                     fmaf(f, k.w, s.w));
}

static __device__ __forceinline__ float4 gdp_dec_scale(float f,
                                                       const float4 s) {
  return make_float4(s.x * f, s.y * f, s.z * f, s.w * f);
}

// A sum over 32 lanes after its first step (lanes 16 apart), over the 16 lanes
// of a half warp. It takes two steps at a time: a + b and b + a are the same
// bits, so a lane can make its neighbour's sum itself.
static __device__ __forceinline__ float gdp_dec_sum16(float v) {
  constexpr unsigned kAll = 0xFFFFFFFFu;
  v = (v + __shfl_xor_sync(kAll, v, 8)) +
      (__shfl_xor_sync(kAll, v, 4) + __shfl_xor_sync(kAll, v, 12));
  return (v + __shfl_xor_sync(kAll, v, 2)) +
         (__shfl_xor_sync(kAll, v, 1) + __shfl_xor_sync(kAll, v, 3));
}

// Grid: [heads, parts, sequences].
static __global__ __launch_bounds__(kDecThreads, 1) void gdp_decode_kernel(
    const GdpDecodeArgs d) {
  // The convolution's output after its activation, rounded to FP16.
  __shared__ float key[kDecTokens][kDecKeys];
  __shared__ float val[kDecTokens][kDecRank][kDecDv];
  // The channels' last three tokens, then the present ones.
  __shared__ __align__(16) __half raw[3 + kDecTokens][kDecChannels];
  // Decay, the betas, 1 / |k| of every rank, the readout's factor.
  __shared__ float factors[kDecTokens][8];
  __shared__ float gate[kDecTokens][kDecDv];
  __shared__ float out[kDecTokens][kDecDv];  // used if one part has all rows
  __shared__ int s_last;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int vh = blockIdx.x, part = blockIdx.y, seq = blockIdx.z;
  const int rows = 1 << d.row_shift, parts = gridDim.y;
  const int q_dim = d.heads * kDecDk, conv_dim = d.heads * kDecChannels;
  const int first_row = part * rows, channels = kDecKeys + kDecRank * rows;
  auto channel = [&](int c) {
    if (c < kDecDk) return vh * kDecDk + c;
    if (c < kDecKeys) return q_dim + vh * kDecRank * kDecDk + c - kDecDk;
    const int v = c - kDecKeys;
    return q_dim * (1 + kDecRank) +
           (vh * kDecRank + (v >> d.row_shift)) * kDecDv + first_row +
           (v & (rows - 1));
  };
  // Asked for before the sequence's first token and slot are known.
  const int ch = channel(tid < channels ? tid : 0);
  const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(d.conv_w) + ch);
  const __half b =
      d.conv_b != nullptr ? __ldg(d.conv_b + ch) : __ushort_as_half(0);
  const int bos = __ldg(d.starts + seq), eos = __ldg(d.starts + seq + 1);
  const int slot = __ldg(d.slots + seq);
  const bool alone = parts == 1 && eos - bos <= kDecTokens;

  // Rows of no sequence and of a sequence without a state are zero.
  if (part == 0 && tid < kDecDv) {
    const int from = seq == 0 ? 0 : bos;
    const int to = seq == d.num_seqs - 1 ? d.num_tokens : eos;
#pragma unroll 1
    for (int t = from; t < to; ++t) {
      if (slot >= 0 && t >= bos && t < eos) {
        t = eos - 1;
      } else {
        d.output[static_cast<int64_t>(t) * d.out_stride + vh * kDecDv + tid] =
            __ushort_as_half(0);
      }
    }
  }
  if (slot < 0 || eos <= bos) return;

  // Where the state after a token goes, or -1.
  auto slot_after = [&](int tok) {
    if (d.out_slots != nullptr) return __ldg(d.out_slots + tok);
    return tok == eos - 1 ? slot : -1;
  };

  // A half warp has a row of the state, a lane of it the groups `a` and
  // `a + 16` of four key channels.
  const int a = lane & 15, row = warp * 2 + (lane >> 4);
  const int64_t seq_floats = static_cast<int64_t>(kDecDv * kDecDk) * d.heads;
  float* const mine =
      d.state + (vh * kDecDv + first_row + row) * kDecDk + a * 4;
  float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), s1 = s0;
  if (row < rows) {
    const float4* from =
        reinterpret_cast<const float4*>(mine + slot * seq_floats);
    s0 = __ldcs(from);
    s1 = __ldcs(from + 16);
  }

#pragma unroll 1
  for (int at = bos; at < eos; at += kDecTokens) {
    const int tokens = min(kDecTokens, eos - at);
    if (tid < channels) {
      // The convolution, a thread for each channel.
      const int64_t stride = d.qkv_stride;
      const __half* x_at = d.qkv + at * stride + ch;
      const __half* past =
          at == bos
              ? d.conv_state + (static_cast<int64_t>(slot) * conv_dim + ch) * 3
              : x_at - 3 * stride;
      const int64_t step = at == bos ? 1 : stride;
      __half h[3 + kDecTokens];
#pragma unroll
      for (int j = 0; j < 3; ++j) h[j] = past[j * step];
#pragma unroll
      for (int t = 0; t < kDecTokens; ++t) {
        h[3 + t] = t < tokens ? x_at[t * stride] : __ushort_as_half(0);
      }
#pragma unroll
      for (int j = 0; j < 3 + kDecTokens; ++j) raw[j][tid] = h[j];
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
      const float bias = __half2float(b);
      const int v = tid - kDecKeys;
      float* to =
          v < 0 ? &key[0][tid] : &val[0][v >> d.row_shift][v & (rows - 1)];
      const int next = v < 0 ? kDecKeys : kDecRank * kDecDv;
      float x0 = __half2float(h[0]), x1 = __half2float(h[1]);
      float x2 = __half2float(h[2]);
#pragma unroll 1
      for (int t = 0; t < tokens; ++t, to += next) {
        const float x3 = __half2float(raw[3 + t][tid]);
        const float acc = fmaf(
            x0, w01.x, fmaf(x1, w01.y, fmaf(x2, w23.x, fmaf(x3, w23.y, bias))));
        *to = __half2float(__float2half_rn(silu_f32(acc)));
        x0 = x1;
        x1 = x2;
        x2 = x3;
      }
    } else if (tid >= kDecThreads - 4 * kDecTokens) {
      // A token's decay and betas.
      const int i = tid - (kDecThreads - 4 * kDecTokens);
      const int t = i >> 2, which = i & 3;
      if (t < tokens) {
        const int64_t tok = at + t;
        float value;
        if (which == 0) {
          value = gdp_compute_decay_mul(
              __half2float(__ldg(d.decay + tok * d.decay_stride + vh)),
              __ldg(d.dt_bias + vh), -expf(__ldg(d.a_log + vh)), 0.0f, false);
        } else {
          value = sigmoid_f32(__half2float(
              __ldg(d.beta + tok * d.beta_stride + vh * kDecRank + which - 1)));
        }
        factors[t][which] = value;
      }
    } else if (tid - channels < tokens * rows) {
      // The gates of this part's outputs.
      const int i = tid - channels, t = i >> d.row_shift, g = i & (rows - 1);
      const int64_t z_at = static_cast<int64_t>(at + t) * d.z_stride;
      gate[t][g] = silu_f32(
          __half2float(__ldg(d.z + z_at + vh * kDecDv + first_row + g)));
    }
    __syncthreads();

    // A half warp for each of a token's four key vectors: one over its length.
    if (row < 4 * tokens) {
      const int t = row >> 2, which = row & 3;
      const float4* k =
          reinterpret_cast<const float4*>(&key[t][which * kDecDk]) + a;
      const float4 k0 = k[0], k1 = k[16];
      const float sq =
          gdp_dec_sum16(gdp_dec_dot4(k0, k0) + gdp_dec_dot4(k1, k1));
      const float inv = rsqrtf(sq + d.qk_eps);
      if (a == 0) {
        factors[t][which == 0 ? 7 : 3 + which] =
            which == 0 ? inv * kDecInvSqrtDk : inv;
      }
    }
    __syncthreads();

    // The convolution's state after each token, in whole pieces of 16 bytes, by
    // the warps that have no row, or by all if none is free. The keys' is the
    // first part's to store, the values' belongs to the part with their rows.
    // What replaces the sequence's present state waits until no other part
    // reads it.
    if (parts == 1 || row >= rows) {
      const int from = part == 0 ? 0 : kDecKeys * 3 / 8;
      const int pieces = channels * 3 / 8 - from;
      const int me = parts == 1 ? tid : tid - rows * 16;
      const int step = parts == 1 ? kDecThreads : kDecThreads - rows * 16;
#pragma unroll 1
      for (int i = me; i < pieces * tokens; i += step) {
        const int t = (i >= pieces) + (i >= 2 * pieces) + (i >= 3 * pieces);
        const int h0 = (from + i - t * pieces) * 8, c0 = h0 / 3;
        const int to = slot_after(at + t);
        if (to < 0 || (to == slot && parts > 1)) continue;
        __align__(16) __half piece[8];
#pragma unroll
        for (int j = 0, c = c0, k = h0 - 3 * c0; j < 8; ++j) {
          piece[j] = raw[t + 1 + k][c];
          k = k == 2 ? 0 : k + 1;
          c += k == 0;
        }
        __half* dst = d.conv_state +
                      (static_cast<int64_t>(to) * conv_dim + channel(c0)) * 3 +
                      h0 - 3 * c0;
        __stcs(reinterpret_cast<uint4*>(dst),
               *reinterpret_cast<const uint4*>(piece));
      }
    }

    // The recurrence.
    if (warp * 2 < rows) {
#pragma unroll 1
      for (int t = 0; t < tokens; ++t) {
        const int to = slot_after(at + t);
        const float decay = factors[t][0];
        s0 = gdp_dec_scale(decay, s0);
        s1 = gdp_dec_scale(decay, s1);
#pragma unroll 1
        for (int r = 0; r < kDecRank; ++r) {
          const float4* k =
              reinterpret_cast<const float4*>(&key[t][kDecDk * (1 + r)]) + a;
          const float4 k0 = k[0], k1 = k[16];
          const float beta = factors[t][1 + r], inv = factors[t][4 + r];
          const float v = val[t][r][row];
          const float dot =
              gdp_dec_sum16(gdp_dec_dot4(s0, k0) + gdp_dec_dot4(s1, k1));
          const float delta = beta * (v - dot * inv) * inv;
          s0 = gdp_dec_add(delta, k0, s0);
          s1 = gdp_dec_add(delta, k1, s1);
        }
        const float4* q = reinterpret_cast<const float4*>(&key[t][0]) + a;
        const float4 q0 = q[0], q1 = q[16];
        const float o =
            gdp_dec_sum16(gdp_dec_dot4(s0, q0) + gdp_dec_dot4(s1, q1)) *
            factors[t][7] * gate[t][row];
        if (a == 0) {
          if (alone) {
            out[t][row] = o;
          } else {
            d.gated[(static_cast<int64_t>(at + t) * d.heads + vh) * kDecDv +
                    first_row + row] = o;
          }
        }
        if (to >= 0) {
          float4* dst = reinterpret_cast<float4*>(mine + to * seq_floats);
          __stcs(dst, s0);
          __stcs(dst + 16, s1);
        }
      }
    }
    if (at + kDecTokens < eos) __syncthreads();
  }

  // The part that finishes last sees all outputs of the head.
  if (!alone && a == 0 && row < rows) __threadfence();
  __syncthreads();
  if (parts > 1) {
    if (tid == 0) {
      const uint32_t done = atomicAdd(
          g_gdp_decode_rows_done + d.counters + seq * d.heads + vh, rows);
      s_last = ((done + rows) & (kDecDv - 1)) == 0;
    }
    __syncthreads();
    if (!s_last) return;
  }
  if (!alone && warp < 8) __threadfence();
#pragma unroll 1
  for (int tok = bos + warp; tok < eos; tok += kDecThreads / 32) {
    const float2 x =
        alone ? *reinterpret_cast<const float2*>(&out[tok - bos][lane * 2])
              : reinterpret_cast<const float2*>(
                    d.gated +
                    (static_cast<int64_t>(tok) * d.heads + vh) * kDecDv)[lane];
    const uint32_t wh =
        __ldg(reinterpret_cast<const uint32_t*>(d.norm_w + vh * kDecDv) + lane);
    const float2 w = __half22float2(*reinterpret_cast<const half2*>(&wh));
    const float sq = warp_reduce_sum(fmaf(x.x, x.x, x.y * x.y));
    const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, d.rms_eps));
    const half2 y = __floats2half2_rn((x.x * inv) * w.x, (x.y * inv) * w.y);
    reinterpret_cast<uint32_t*>(
        d.output + static_cast<int64_t>(tok) * d.out_stride +
        vh * kDecDv)[lane] = *reinterpret_cast<const uint32_t*>(&y);
  }
  if (parts == 1) return;

  // The convolution's state that replaces the sequence's present one: after the
  // last token whose slot is the sequence's own.
  int own = -1;
#pragma unroll 1
  for (int tok = bos; tok < eos; ++tok)
    own = slot_after(tok) == slot ? tok : own;
  if (own < 0 || tid >= kDecChannels) return;
  const int c = tid < kDecDk     ? vh * kDecDk + tid
                : tid < kDecKeys ? q_dim + vh * kDecRank * kDecDk + tid - kDecDk
                                 : q_dim * (1 + kDecRank) +
                                       vh * kDecRank * kDecDv + tid - kDecKeys;
  __half* present =
      d.conv_state + (static_cast<int64_t>(slot) * conv_dim + c) * 3;
  __half h[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int tok = own - 2 + j;
    h[j] = tok < bos ? present[3 + tok - bos]
                     : d.qkv[static_cast<int64_t>(tok) * d.qkv_stride + c];
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) present[j] = h[j];
}

// The place of a stream's counters, or -1 if there is none left for it.
inline int gdp_decode_counters_of(cudaStream_t stream) {
  static std::atomic<uintptr_t> streams[kDecStreams];
  const auto me = reinterpret_cast<uintptr_t>(stream);
  // The handles CUDA gives a meaning stand for several streams.
  if (me <= 2u) return -1;
  for (int i = 0; i < kDecStreams; ++i) {
    uintptr_t has = streams[i].load(std::memory_order_acquire);
    if (has == 0u && streams[i].compare_exchange_strong(has, me)) has = me;
    if (has == me) return i * kDecMaxHeads;
  }
  return -1;
}

// Runs the step in one launch if it has the shape above and few tokens a
// sequence. `plain`: the decay has no lower bound and the convolution's output
// does not replace its input.
inline OnecatStatus try_launch_gdp_decode(
    const OnecatGdpStepDesc& desc, int32_t qkv_stride, int32_t z_stride,
    int32_t decay_stride, int32_t beta_stride, int32_t out_stride, float qk_eps,
    float rms_eps, bool plain, int target_dev, cudaStream_t cu_stream,
    bool* ran) {
  auto aligned = [](const void* p, uintptr_t to) {
    return (reinterpret_cast<uintptr_t>(p) & (to - 1u)) == 0u;
  };
  *ran = plain && desc.conv_kernel == 4 && desc.k_head_dim == kDecDk &&
         desc.v_head_dim == kDecDv && desc.householder_rank == kDecRank &&
         desc.num_k_heads == desc.num_v_heads && desc.dt_bias != nullptr &&
         desc.dt_bias_fp32 && !desc.norm_before_gate &&
         desc.per_channel_norm_weight && desc.o_f32_scratch != nullptr &&
         desc.num_seqs <= 65535 &&
         desc.num_tokens <= static_cast<int64_t>(desc.num_seqs) * 8 &&
         aligned(desc.conv_weight, 8u) && aligned(desc.conv_state, 16u) &&
         aligned(desc.ssm_state, 16u) && aligned(desc.o_f32_scratch, 8u) &&
         aligned(desc.o_norm_weight, 4u) && aligned(desc.output, 4u) &&
         (out_stride & 1) == 0;
  if (!*ran) return ONECAT_OK;

  int32_t sms = 0;
  const OnecatStatus st = onecat::detail::device_sm_count(target_dev, &sms);
  if (st != ONECAT_OK) return st;
  // As many parts as keep every block on an SM of its own.
  const int64_t blocks = static_cast<int64_t>(desc.num_seqs) * desc.num_v_heads;
  int parts = 8;
  while (parts > 1 && blocks * parts > sms) parts >>= 1;
  // Beyond one wave whole heads are faster, unless there are many states to
  // store (measured with 14 to 32 sequences of 2 to 4 tokens).
  if (parts == 1 && blocks > sms && desc.num_tokens >= 84) parts = 2;
  const int counters = parts > 1 ? gdp_decode_counters_of(cu_stream) : 0;
  if (counters < 0 || blocks > kDecMaxHeads) parts = 1;

  GdpDecodeArgs d{};
  d.qkv = static_cast<const __half*>(desc.qkv_raw);
  d.z = static_cast<const __half*>(desc.gate_z);
  d.decay = static_cast<const __half*>(desc.decay_raw);
  d.beta = static_cast<const __half*>(desc.beta_raw);
  d.conv_w = static_cast<const __half*>(desc.conv_weight);
  d.conv_b = static_cast<const __half*>(desc.conv_bias);
  d.norm_w = static_cast<const __half*>(desc.o_norm_weight);
  d.a_log = static_cast<const float*>(desc.a_log);
  d.dt_bias = static_cast<const float*>(desc.dt_bias);
  d.conv_state = static_cast<__half*>(desc.conv_state);
  d.state = static_cast<float*>(desc.ssm_state);
  d.gated = desc.o_f32_scratch;
  d.output = static_cast<__half*>(desc.output);
  d.slots = desc.state_slots;
  d.out_slots = desc.out_state_slots;
  d.starts = desc.query_start_loc;
  d.heads = desc.num_v_heads;
  d.num_seqs = desc.num_seqs;
  d.num_tokens = desc.num_tokens;
  d.qkv_stride = qkv_stride;
  d.z_stride = z_stride;
  d.decay_stride = decay_stride;
  d.beta_stride = beta_stride;
  d.out_stride = out_stride;
  d.row_shift = parts == 8 ? 3 : (parts == 4 ? 4 : (parts == 2 ? 5 : 6));
  d.counters = counters;
  d.qk_eps = qk_eps;
  d.rms_eps = rms_eps;
  gdp_decode_kernel<<<dim3(static_cast<unsigned>(d.heads),
                           static_cast<unsigned>(parts),
                           static_cast<unsigned>(desc.num_seqs)),
                      kDecThreads, 0, cu_stream>>>(d);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gdp_forward(decode)");
}

}  // namespace onecat::sm70::gdp_detail

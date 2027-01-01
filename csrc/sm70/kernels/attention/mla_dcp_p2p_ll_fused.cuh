// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: Zero-Barrier NVLink LL Super-Fused DCP=4
// MLA Kernels (LocalH=8, D=512, M<=10, SM70 Volta AOT):
//   1. `mla_ring_prep_dcp_ag_fp16_kernel`: fuses Q tail-64 RoPE + 1-RTT 4-GPU
//      NVLink LL Q AllGather directly into `q_ag_out_fp16` in parallel with
//      KV RMSNorm + tail-64 RoPE + direct `win_ring` write (eliminates 38
//      p2p_all_gather launches/round + 38 d_q_full write/read round-trips).
//   2. `mla_dcp_splitk_reduce_ll_combine_invrope_kernel`: fuses Split-K reduce
//      + 1-RTT 4-GPU NVLink LL O+LSE exchange + 4-shard LSE/Sink combine +
//      tail-64 InvRoPE directly into `d_attn_out` (eliminates 38 p2p_barrier +
//      38 combine_invrope launches/round + 38 O+LSE HBM staging round-trips).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.
#pragma once

#include "comm/nvlink_comm_common.cuh"
#include "mla_dcp_int8_common.cuh"

namespace onecat::mla_detail {

static __device__ __forceinline__ uint32_t mla_rot_h2_u32(
    uint32_t w, float c, float s) {
  const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
  const half2 r = __floats2half2_rn(f.x * c - f.y * s, f.x * s + f.y * c);
  return *reinterpret_cast<const uint32_t*>(&r);
}

static __device__ __forceinline__ uint4 mla_rope_tail64_u4(
    uint4 v, const float* __restrict__ cs, int p_base, float sin_sign) {
  const float c0 = __ldg(cs + p_base + 0),
              s0 = sin_sign * __ldg(cs + 32 + p_base + 0);
  const float c1 = __ldg(cs + p_base + 1),
              s1 = sin_sign * __ldg(cs + 32 + p_base + 1);
  const float c2 = __ldg(cs + p_base + 2),
              s2 = sin_sign * __ldg(cs + 32 + p_base + 2);
  const float c3 = __ldg(cs + p_base + 3),
              s3 = sin_sign * __ldg(cs + 32 + p_base + 3);
  return make_uint4(mla_rot_h2_u32(v.x, c0, s0), mla_rot_h2_u32(v.y, c1, s1),
                    mla_rot_h2_u32(v.z, c2, s2), mla_rot_h2_u32(v.w, c3, s3));
}

// Fused Ring Prep + 1-RTT 4-GPU NVLink LL Q AllGather (H=8 or 16, D=512):
//   - H=8:  kHeadsPerCta=1 (M<=10), 2 (M<=20), 4 (M<=32), 8 (M<=64).
//   - H=16: kHeadsPerCta=2 (M<=10), 4 (M<=20), 8 (M<=32).
//   - block=64 (2 warps/CTA, 100% 1-wave resident on V100 80 SMs!).
template <int kHeadsPerCta, int H = 8>
__global__ __launch_bounds__(64, 8) void mla_ring_prep_dcp_ag_fp16_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const __half* __restrict__ q_in, __half* __restrict__ q_ag_out,
    const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    __half* __restrict__ kv_normed_out_fp16, __half* __restrict__ win_ring_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t win_ring_len, int32_t max_position, float norm_eps,
    int32_t direct_ring_write) {
  static_assert(H == 8 || H == 16);
  static_assert(kHeadsPerCta == 1 || kHeadsPerCta == 2 || kHeadsPerCta == 4 ||
                kHeadsPerCta == 8);
  using namespace onecat::comm;
  constexpr int32_t kGroups = H / kHeadsPerCta;
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr size_t kHeadStrideU4 = kLlArBlockStrideU4;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);  // 0..63 (1 uint4 = 8 halfs)

  const int32_t pos = __ldg(positions + tok);
  int32_t rp = pos;
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* const cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;

  if (y_blk > 0) {
    const int32_t g_blk = y_blk - 1;  // 0..kGroups-1
    const int32_t h0 = g_blk * kHeadsPerCta;
    const int32_t q_id = tok * kGroups + g_blk;
    const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + q_id) & 1u;
    const size_t base_loc = static_cast<size_t>(q_id) * kHeadStrideU4;
    const int p1 = (self + 1) & 3;
    const int p2 = (self + 2) & 3;
    const int p3 = (self + 3) & 3;
    uint4* const tx1 =
        tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
    uint4* const tx2 =
        tbl->ll_ar_buf[parity][p2] + static_cast<size_t>(self) * kChanU4;
    uint4* const tx3 =
        tbl->ll_ar_buf[parity][p3] + static_cast<size_t>(self) * kChanU4;
    uint4* const q_ag_u4 = reinterpret_cast<uint4*>(q_ag_out);

    // Push ALL packed heads BEFORE polling so they pipeline behind ONE NVLink RTT!
#pragma unroll
    for (int k = 0; k < kHeadsPerCta; ++k) {
      const int32_t h = h0 + k;
      uint4 qv = __ldg(reinterpret_cast<const uint4*>(
                           q_in + (static_cast<int64_t>(tok) * H + h) * 512) +
                       tid);
      if (tid >= 56) {
        qv = mla_rope_tail64_u4(qv, cs, (tid - 56) * 4, 1.0f);
      }
      const size_t loc =
          base_loc + static_cast<size_t>(k) * 64u + static_cast<size_t>(tid);
      const uint4 q_esc = ll_ar_escape_u4<true>(qv);
      st_volatile_v4_u32(tx1 + loc, q_esc);
      st_volatile_v4_u32(tx2 + loc, q_esc);
      st_volatile_v4_u32(tx3 + loc, q_esc);
      q_ag_u4[((static_cast<size_t>(self) * num_tokens + tok) * H + h) * 64 +
              tid] = qv;
    }

    uint4* const mine = tbl->ll_ar_buf[parity][self];
    const uint4 kEmpty =
        make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#pragma unroll
    for (int k = 0; k < kHeadsPerCta; ++k) {
      const int32_t h = h0 + k;
      const size_t loc =
          base_loc + static_cast<size_t>(k) * 64u + static_cast<size_t>(tid);
      {
        const size_t l1 = static_cast<size_t>(p1) * kChanU4 + loc;
        const uint4 pv = ll_ar_poll_peer<true>(tbl, mine + l1);
        st_volatile_v4_u32(mine + l1, kEmpty);
        q_ag_u4[((static_cast<size_t>(p1) * num_tokens + tok) * H + h) * 64 +
                tid] = pv;
      }
      {
        const size_t l2 = static_cast<size_t>(p2) * kChanU4 + loc;
        const uint4 pv = ll_ar_poll_peer<true>(tbl, mine + l2);
        st_volatile_v4_u32(mine + l2, kEmpty);
        q_ag_u4[((static_cast<size_t>(p2) * num_tokens + tok) * H + h) * 64 +
                tid] = pv;
      }
      {
        const size_t l3 = static_cast<size_t>(p3) * kChanU4 + loc;
        const uint4 pv = ll_ar_poll_peer<true>(tbl, mine + l3);
        st_volatile_v4_u32(mine + l3, kEmpty);
        q_ag_u4[((static_cast<size_t>(p3) * num_tokens + tok) * H + h) * 64 +
                tid] = pv;
      }
    }
    __syncthreads();
    if (tid == 0) {
      tbl->ll_ar_counter[q_id] = parity ^ 1u;
    }
    return;
  }

  // y_blk == 0: KV RMSNorm + tail-64 RoPE + direct win_ring write (zero SMEM staging!).
  __shared__ float s_red[2];
  const uint4 xu = __ldg(
      reinterpret_cast<const uint4*>(kv_raw_fp16 + static_cast<int64_t>(tok) * 512) +
      tid);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xu.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xu.w));
  const float sq = fmaf(
      f3.y, f3.y,
      fmaf(f3.x, f3.x,
           fmaf(f2.y, f2.y,
                fmaf(f2.x, f2.x,
                     fmaf(f1.y, f1.y,
                          fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, f0.x * f0.x)))))));
  const float tot_sq = v41_block_reduce_sum<2>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const uint4 wu = __ldg(reinterpret_cast<const uint4*>(kv_norm_w_fp16) + tid);
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wu.z));
  const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wu.w));
  const half2 h0 = __floats2half2_rn(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y);
  const half2 h1 = __floats2half2_rn(f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y);
  const half2 h2 = __floats2half2_rn(f2.x * inv_rms * w2.x, f2.y * inv_rms * w2.y);
  const half2 h3 = __floats2half2_rn(f3.x * inv_rms * w3.x, f3.y * inv_rms * w3.y);
  uint4 val = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1),
                         *reinterpret_cast<const uint32_t*>(&h2),
                         *reinterpret_cast<const uint32_t*>(&h3));
  if (tid >= 56) {
    val = mla_rope_tail64_u4(val, cs, (tid - 56) * 4, 1.0f);
  }

  if (kv_normed_out_fp16 != nullptr) {
    reinterpret_cast<uint4*>(kv_normed_out_fp16 +
                             static_cast<int64_t>(tok) * 512)[tid] = val;
  }
  if (direct_ring_write != 0 && win_ring_fp16 != nullptr && pos >= 0) {
    const int32_t seq = __ldg(token_to_seq + tok);
    if (seq >= 0) {
      const int32_t slot = __ldg(state_slots + seq);
      if (slot >= 0) {
        __half* const dst =
            win_ring_fp16 +
            (static_cast<int64_t>(slot) * win_ring_len + (pos % win_ring_len)) *
                512;
        reinterpret_cast<uint4*>(dst)[tid] = val;
      }
    }
  }
}

// Super-Fused Split-K Reduce + 1-RTT 4-GPU NVLink LL O+LSE Exchange +
// 4-Shard LSE/Sink Combine + Tail-64 InvRoPE (LocalH=8 or 16, D=512):
//   - H=8:  kHeadsPerCta=1 (M<=10), 2 (M<=20), 4 (M<=32), 8 (M<=64).
//   - H=16: kHeadsPerCta=2 (M<=10), 4 (M<=20), 8 (M<=32), optional group2_layout!
template <int kHeadsPerCta, int H = 8>
__global__ __launch_bounds__(256, 2) void
mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_splits, int32_t max_position,
    int32_t out_token_offset, int32_t group2_layout = 0,
    int32_t out_group_stride_tokens = 0) {
  static_assert(H == 8 || H == 16);
  static_assert(kHeadsPerCta == 1 || kHeadsPerCta == 2 || kHeadsPerCta == 4 ||
                kHeadsPerCta == 8);
  using namespace onecat::comm;
  constexpr int H4 = 32, D = 512;
  constexpr int32_t kNumHg = H >> 3;
  constexpr int32_t kGroups = H / kHeadsPerCta;
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr size_t kHeadStrideU4 = kLlArBlockStrideU4;

  __shared__ float s_lse_g[kHeadsPerCta][4];
  __shared__ float s_peer_lse[kHeadsPerCta][4];
  __shared__ float s_peer_w[kHeadsPerCta][4];
  __shared__ float s_peer_inv_z[kHeadsPerCta];
  __shared__ uint4 s_own[kHeadsPerCta][64];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t g_blk = static_cast<int32_t>(blockIdx.y);  // 0..kGroups-1
  if (tok >= num_tokens || g_blk >= kGroups) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int g = tid >> 6;    // 0..3 (head-group / target DCP owner)
  const int sub = tid & 63;  // 0..63 (1 uint4 = 8 halfs)
  const int32_t h0 = g_blk * kHeadsPerCta;
  const int32_t q_id = tok * kGroups + g_blk;
  const int d = sub * 8;

  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + q_id) & 1u;
  const size_t base_loc = static_cast<size_t>(q_id) * kHeadStrideU4;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  // 1. Reduce `num_splits` partial LSE & O across all 4 head groups using
  //    warp-shuffle LSE reduction (ZERO __syncthreads() in Step 1!) and
  //    immediately push each packed head (g != self) behind ONE NVLink RTT!
  const int lane = tid & 31;
#pragma unroll
  for (int kh = 0; kh < kHeadsPerCta; ++kh) {
    const int32_t hl = h0 + kh;
    const int32_t hg = (H == 16) ? (hl >> 3) : 0;
    const int h = (g << 3) | (hl & 7);
    const size_t base_s =
        (static_cast<size_t>(tok) * kNumHg + hg) * num_splits;
    const float my_lv =
        (lane < num_splits) ? __ldg(split_lse_fp32 + (base_s + lane) * H4 + h)
                            : -1e30f;
    float g_max = (my_lv > -1e20f) ? my_lv : -1e30f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, mask));
    }
    const float my_w =
        (lane < num_splits && my_lv > -1e20f) ? expf(my_lv - g_max) : 0.0f;
    float z = my_w;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      z += __shfl_xor_sync(0xFFFFFFFFu, z, mask);
    }
    const float inv = (z > 0.0f) ? (1.0f / z) : 0.0f;
    const float lse_out = (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
    if (sub == 0) s_lse_g[kh][g] = lse_out;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float w = __shfl_sync(0xFFFFFFFFu, my_w, s);
      if (w == 0.0f) continue;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(
          split_o_fp16 + ((base_s + s) * H4 + h) * D + d));
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      a0 = fmaf(w, f0.x, a0);
      a1 = fmaf(w, f0.y, a1);
      a2 = fmaf(w, f1.x, a2);
      a3 = fmaf(w, f1.y, a3);
      a4 = fmaf(w, f2.x, a4);
      a5 = fmaf(w, f2.y, a5);
      a6 = fmaf(w, f3.x, a6);
      a7 = fmaf(w, f3.y, a7);
    }
    const half2 oh0 = __floats2half2_rn(a0 * inv, a1 * inv);
    const half2 oh1 = __floats2half2_rn(a2 * inv, a3 * inv);
    const half2 oh2 = __floats2half2_rn(a4 * inv, a5 * inv);
    const half2 oh3 = __floats2half2_rn(a6 * inv, a7 * inv);
    const uint4 out_v = make_uint4(*reinterpret_cast<const uint32_t*>(&oh0),
                                   *reinterpret_cast<const uint32_t*>(&oh1),
                                   *reinterpret_cast<const uint32_t*>(&oh2),
                                   *reinterpret_cast<const uint32_t*>(&oh3));
    if (g == self) {
      s_own[kh][sub] = out_v;
    } else {
      uint4* const peer_dst =
          tbl->ll_ar_buf[parity][g] + static_cast<size_t>(self) * kChanU4 +
          base_loc + static_cast<size_t>(kh) * 65u;
      st_volatile_v4_u32(peer_dst + sub, ll_ar_escape_u4<true>(out_v));
      if (sub == 0) {
        st_volatile_v4_u32(
            peer_dst + 64u,
            make_uint4(ll_ar_escape<false>(__float_as_uint(lse_out)),
                       0u, 0u, 0u));
      }
    }
  }
  __syncthreads();

  // 2 & 3. Overlap O+LSE peer polling: when kHeadsPerCta <= 4 (every decode
  //    bucket M <= 20), warp 2*g+1 (sub=32..63) immediately polls peer O
  //    vectors in parallel with warp 2*g (sub=0..31) polling peer LSEs &
  //    computing softmax weights, hiding the serialized LSE->sync->O stall!
  const float* cs = nullptr;
  if (cos_sin_cache != nullptr && sub >= 56) {
    int32_t rp = __ldg(positions + tok);
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
  }
  auto compute_head_lse = [&](int kh) {
    if (sub < 4) {
      float lv = s_lse_g[kh][self];
      if (sub != self) {
        const size_t lloc = static_cast<size_t>(sub) * kChanU4 + base_loc +
                            static_cast<size_t>(kh) * 65u + 64u;
        const uint4 lp = ll_ar_poll_peer<false>(tbl, mine + lloc);
        st_volatile_v4_u32(mine + lloc, kEmpty);
        lv = __uint_as_float(lp.x);
      }
      s_peer_lse[kh][sub] = lv;
    }
    if (sub < 32) {
      __syncwarp();
      if (sub == 0) {
        const int32_t hl = h0 + kh;
        const float sink =
            (attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + hl) : -1e30f;
        float g_max = sink;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          if (s_peer_lse[kh][s] > -1e20f)
            g_max = fmaxf(g_max, s_peer_lse[kh][s]);
        }
        float z = (sink > -1e20f) ? expf(sink - g_max) : 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float w = (s_peer_lse[kh][s] > -1e20f)
                              ? expf(s_peer_lse[kh][s] - g_max)
                              : 0.0f;
          s_peer_w[kh][s] = w;
          z += w;
        }
        s_peer_inv_z[kh] = (z > 0.0f) ? (1.0f / z) : 0.0f;
      }
    }
  };
  auto combine_store = [&](int kh, uint4 pv0, uint4 pv1, uint4 pv2, uint4 pv3) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    auto acc_shard = [&](uint4 v, float w) {
      if (w == 0.0f) return;
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      c0 = fmaf(w, f0.x, c0);
      c1 = fmaf(w, f0.y, c1);
      c2 = fmaf(w, f1.x, c2);
      c3 = fmaf(w, f1.y, c3);
      c4 = fmaf(w, f2.x, c4);
      c5 = fmaf(w, f2.y, c5);
      c6 = fmaf(w, f3.x, c6);
      c7 = fmaf(w, f3.y, c7);
    };
    acc_shard(pv0, s_peer_w[kh][0]);
    acc_shard(pv1, s_peer_w[kh][1]);
    acc_shard(pv2, s_peer_w[kh][2]);
    acc_shard(pv3, s_peer_w[kh][3]);

    const float pinv = s_peer_inv_z[kh];
    const half2 r0 = __floats2half2_rn(c0 * pinv, c1 * pinv);
    const half2 r1 = __floats2half2_rn(c2 * pinv, c3 * pinv);
    const half2 r2 = __floats2half2_rn(c4 * pinv, c5 * pinv);
    const half2 r3 = __floats2half2_rn(c6 * pinv, c7 * pinv);
    uint4 res = make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                           *reinterpret_cast<const uint32_t*>(&r1),
                           *reinterpret_cast<const uint32_t*>(&r2),
                           *reinterpret_cast<const uint32_t*>(&r3));
    if (cs != nullptr) {
      res = mla_rope_tail64_u4(res, cs, (sub - 56) * 4, -1.0f);
    }
    const int32_t hl = h0 + kh;
    size_t out_row = 0;
    if constexpr (H == 16) {
      if (group2_layout != 0) {
        const int32_t g_stride =
            (out_group_stride_tokens > 0) ? out_group_stride_tokens : num_tokens;
        out_row = (static_cast<size_t>(hl >> 3) * g_stride +
                   static_cast<size_t>(out_token_offset + tok)) *
                      8u +
                  static_cast<size_t>(hl & 7);
      } else {
        out_row = static_cast<size_t>(out_token_offset + tok) * H + hl;
      }
    } else {
      out_row = static_cast<size_t>(out_token_offset + tok) * H + hl;
    }
    *reinterpret_cast<uint4*>(out_fp16 + out_row * D + d) = res;
  };
  if constexpr (kHeadsPerCta <= 4) {
    uint4 pv0{}, pv1{}, pv2{}, pv3{};
    if (g < kHeadsPerCta) {
      compute_head_lse(g);
      const size_t h_base = base_loc + static_cast<size_t>(g) * 65u;
      auto poll_clear = [&](int p) -> uint4 {
        const size_t loc = static_cast<size_t>(p) * kChanU4 + h_base + sub;
        const uint4 pv = ll_ar_poll_peer<true>(tbl, mine + loc);
        st_volatile_v4_u32(mine + loc, kEmpty);
        return pv;
      };
      pv0 = (self == 0) ? s_own[g][sub] : poll_clear(0);
      pv1 = (self == 1) ? s_own[g][sub] : poll_clear(1);
      pv2 = (self == 2) ? s_own[g][sub] : poll_clear(2);
      pv3 = (self == 3) ? s_own[g][sub] : poll_clear(3);
    }
    __syncthreads();
    if (g < kHeadsPerCta) {
      combine_store(g, pv0, pv1, pv2, pv3);
    }
  } else {
    for (int kh = g; kh < kHeadsPerCta; kh += 4) {
      compute_head_lse(kh);
    }
    __syncthreads();
    for (int kh = g; kh < kHeadsPerCta; kh += 4) {
      const size_t h_base = base_loc + static_cast<size_t>(kh) * 65u;
      auto poll_clear = [&](int p) -> uint4 {
        const size_t loc = static_cast<size_t>(p) * kChanU4 + h_base + sub;
        const uint4 pv = ll_ar_poll_peer<true>(tbl, mine + loc);
        st_volatile_v4_u32(mine + loc, kEmpty);
        return pv;
      };
      const uint4 pv0 = (self == 0) ? s_own[kh][sub] : poll_clear(0);
      const uint4 pv1 = (self == 1) ? s_own[kh][sub] : poll_clear(1);
      const uint4 pv2 = (self == 2) ? s_own[kh][sub] : poll_clear(2);
      const uint4 pv3 = (self == 3) ? s_own[kh][sub] : poll_clear(3);
      combine_store(kh, pv0, pv1, pv2, pv3);
    }
  }

  __syncthreads();
  if (tid == 0) {
    tbl->ll_ar_counter[q_id] = parity ^ 1u;
  }
}

// Fused MLA Indexer Q tail-64 RoPE + weights_proj GEMV (K=5120) + 1-RTT 4-GPU
// NVLink LL AllGather of BOTH Q ([4, M, 8, 128] FP16) & weights ([4, M, 8] FP32):
//   - Replaces 4 launches (rope + gemm_fp16 + 2x p2p_all_gather) with 1 launch!
//   - kHeadsPerCta=1 (M<=10, grid=(M,8)), 2 (M<=20, grid=(M,4)),
//     4 (M<=32, grid=(M,2)), 8 (M<=64, grid=(M,1)).
template <int kHeadsPerCta>
__global__ __launch_bounds__(128, 4) void mla_idx_rope_qw_dcp_ag_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const __half* __restrict__ q_in_fp16,
    const __half* __restrict__ x_hidden_fp16,
    const __half* __restrict__ weights_proj_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ q_ag_out_fp16,
    float* __restrict__ w_ag_out_fp32, int32_t num_tokens, int32_t max_position,
    float weight_scale) {
  static_assert(kHeadsPerCta == 1 || kHeadsPerCta == 2 || kHeadsPerCta == 4 ||
                kHeadsPerCta == 8);
  using namespace onecat::comm;
  constexpr int32_t kGroups = 8 / kHeadsPerCta;
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr size_t kHeadStrideU4 = kLlArBlockStrideU4;

  __shared__ float s_red[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t g_blk = static_cast<int32_t>(blockIdx.y);  // 0..kGroups-1
  if (tok >= num_tokens || g_blk >= kGroups) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t h0 = g_blk * kHeadsPerCta;
  const int32_t q_id = tok * kGroups + g_blk;

  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + q_id) & 1u;
  const size_t base_loc = static_cast<size_t>(q_id) * kHeadStrideU4;
  const int p1 = (self + 1) & 3;
  const int p2 = (self + 2) & 3;
  const int p3 = (self + 3) & 3;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  // 1. Threads 0..15 rotate Q[tok, h0..h0+k-1, 0..127] & immediately push LL Q!
  if (tid < 16) {
    const float* cs = nullptr;
    if (tid >= 8) {
      int32_t rp = __ldg(positions + tok);
      if (rp < 0) rp = 0;
      if (rp >= max_position) rp = max_position - 1;
      cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    }
    uint4* const tx1 =
        tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
    uint4* const tx2 =
        tbl->ll_ar_buf[parity][p2] + static_cast<size_t>(self) * kChanU4;
    uint4* const tx3 =
        tbl->ll_ar_buf[parity][p3] + static_cast<size_t>(self) * kChanU4;
    uint4* const q_ag_u4 = reinterpret_cast<uint4*>(q_ag_out_fp16);
#pragma unroll 1
    for (int kh = 0; kh < kHeadsPerCta; ++kh) {
      const int32_t h = h0 + kh;
      uint4 qv = __ldg(
          reinterpret_cast<const uint4*>(
              q_in_fp16 + (static_cast<int64_t>(tok) * 8 + h) * 128) +
          tid);
      if (cs != nullptr) {
        qv = mla_rope_tail64_u4(qv, cs, (tid - 8) * 4, 1.0f);
      }
      const uint4 q_esc = ll_ar_escape_u4<true>(qv);
      const size_t loc =
          base_loc + static_cast<size_t>(kh) * 17u + static_cast<size_t>(tid);
      st_volatile_v4_u32(tx1 + loc, q_esc);
      st_volatile_v4_u32(tx2 + loc, q_esc);
      st_volatile_v4_u32(tx3 + loc, q_esc);
      q_ag_u4[((static_cast<size_t>(self) * num_tokens + tok) * 8 + h) * 16 +
              tid] = qv;
    }
  }

  // 2. All 128 threads compute weights_proj dot(x[tok], w[h]) (10 KB x[tok]
  //    stays L1-hot across heads, 100% overlapped behind Q LL RTT, 0B spill!).
  const uint4* const x4 = reinterpret_cast<const uint4*>(
      x_hidden_fp16 + static_cast<int64_t>(tok) * 5120);
#pragma unroll 1
  for (int kh = 0; kh < kHeadsPerCta; ++kh) {
    const uint4* const w4 = reinterpret_cast<const uint4*>(
        weights_proj_fp16 + static_cast<int64_t>(h0 + kh) * 5120);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int k_idx = tid + i * 128;
      const uint4 xv = __ldg(x4 + k_idx);
      const uint4 wv = __ldcs(w4 + k_idx);
      const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
      const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
      const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
      const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
      const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
      const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
      const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
      const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
      acc = fmaf(x0.x, w0.x, acc);
      acc = fmaf(x0.y, w0.y, acc);
      acc = fmaf(x1.x, w1.x, acc);
      acc = fmaf(x1.y, w1.y, acc);
      acc = fmaf(x2.x, w2.x, acc);
      acc = fmaf(x2.y, w2.y, acc);
      acc = fmaf(x3.x, w3.x, acc);
      acc = fmaf(x3.y, w3.y, acc);
    }
    const float tot = v41_block_reduce_sum<4>(acc, s_red);
    if (tid == 0) {
      const int32_t h = h0 + kh;
      const float w_val = tot * weight_scale;
      w_ag_out_fp32[(static_cast<size_t>(self) * num_tokens + tok) * 8 + h] =
          w_val;
      const uint4 w_pkt =
          make_uint4(ll_ar_escape<false>(__float_as_uint(w_val)), 0u, 0u, 0u);
      const size_t w_loc = base_loc + static_cast<size_t>(kh) * 17u + 16u;
      st_volatile_v4_u32(
          tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4 + w_loc,
          w_pkt);
      st_volatile_v4_u32(
          tbl->ll_ar_buf[parity][p2] + static_cast<size_t>(self) * kChanU4 + w_loc,
          w_pkt);
      st_volatile_v4_u32(
          tbl->ll_ar_buf[parity][p3] + static_cast<size_t>(self) * kChanU4 + w_loc,
          w_pkt);
    }
  }

  // 3. Warp 0 polls 3 peer Q vectors while Warp 1 polls 3 peer weights!
  if (tid < 16) {
    uint4* const q_ag_u4 = reinterpret_cast<uint4*>(q_ag_out_fp16);
    const int peers[3] = {p1, p2, p3};
#pragma unroll 1
    for (int kh = 0; kh < kHeadsPerCta; ++kh) {
      const int32_t h = h0 + kh;
      const size_t loc =
          base_loc + static_cast<size_t>(kh) * 17u + static_cast<size_t>(tid);
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int p = peers[k];
        const size_t pl = static_cast<size_t>(p) * kChanU4 + loc;
        const uint4 pv = ll_ar_poll_peer<true>(tbl, mine + pl);
        st_volatile_v4_u32(mine + pl, kEmpty);
        q_ag_u4[((static_cast<size_t>(p) * num_tokens + tok) * 8 + h) * 16 +
                tid] = pv;
      }
    }
  } else if (tid >= 32 && tid < 35) {
    const int p = (self + (tid - 31)) & 3;
#pragma unroll 1
    for (int kh = 0; kh < kHeadsPerCta; ++kh) {
      const int32_t h = h0 + kh;
      const size_t wl = static_cast<size_t>(p) * kChanU4 + base_loc +
                        static_cast<size_t>(kh) * 17u + 16u;
      const uint4 pv = ll_ar_poll_peer<false>(tbl, mine + wl);
      st_volatile_v4_u32(mine + wl, kEmpty);
      w_ag_out_fp32[(static_cast<size_t>(p) * num_tokens + tok) * 8 + h] =
          __uint_as_float(pv.x);
    }
  }

  __syncthreads();
  if (tid == 0) {
    tbl->ll_ar_counter[q_id] = parity ^ 1u;
  }
}

// 1-RTT 4-GPU NVLink LL AllGather for packed Top-K u64 pairs (<= 1.92 MiB/rank):
// No 32-bit word is ever 0xFFFFFFFF (upper 16b of key_u16 is 0; gid < 2^30).
// Uses strictly disjoint `kLlArBlockStrideU4` (1,638 uint4s/CTA) sub-channels!
template <int kThreads>
__global__ __launch_bounds__(kThreads, kThreads == 256 ? 4 : 8)
void mla_dcp_ll_all_gather_u64_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const uint4* __restrict__ src_u4, uint4* __restrict__ dst_u4,
    int32_t n_u4) {
  using namespace onecat::comm;
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr int32_t kStride = kLlArBlocks * kThreads;

  const int32_t q_id = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + q_id) & 1u;
  const int p1 = (self + 1) & 3;
  const int p2 = (self + 2) & 3;
  const int p3 = (self + 3) & 3;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  const size_t blk_off = static_cast<size_t>(q_id) * kLlArBlockStrideU4;
  uint4* const tx1 =
      tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
  uint4* const tx2 =
      tbl->ll_ar_buf[parity][p2] + static_cast<size_t>(self) * kChanU4;
  uint4* const tx3 =
      tbl->ll_ar_buf[parity][p3] + static_cast<size_t>(self) * kChanU4;

  size_t loc = blk_off + static_cast<size_t>(tid);
  for (int32_t idx = q_id * kThreads + tid; idx < n_u4;
       idx += kStride, loc += kThreads) {
    const uint4 v = __ldg(src_u4 + idx);
    st_volatile_v4_u32(tx1 + loc, v);
    st_volatile_v4_u32(tx2 + loc, v);
    st_volatile_v4_u32(tx3 + loc, v);
    dst_u4[static_cast<size_t>(self) * n_u4 + idx] = v;
  }

  uint4* const r1 = mine + static_cast<size_t>(p1) * kChanU4;
  uint4* const r2 = mine + static_cast<size_t>(p2) * kChanU4;
  uint4* const r3 = mine + static_cast<size_t>(p3) * kChanU4;
  loc = blk_off + static_cast<size_t>(tid);
  for (int32_t idx = q_id * kThreads + tid; idx < n_u4;
       idx += kStride, loc += kThreads) {
    const uint4 v1 = ll_ar_poll_peer<false>(tbl, r1 + loc);
    st_volatile_v4_u32(r1 + loc, kEmpty);
    dst_u4[static_cast<size_t>(p1) * n_u4 + idx] = v1;
    const uint4 v2 = ll_ar_poll_peer<false>(tbl, r2 + loc);
    st_volatile_v4_u32(r2 + loc, kEmpty);
    dst_u4[static_cast<size_t>(p2) * n_u4 + idx] = v2;
    const uint4 v3 = ll_ar_poll_peer<false>(tbl, r3 + loc);
    st_volatile_v4_u32(r3 + loc, kEmpty);
    dst_u4[static_cast<size_t>(p3) * n_u4 + idx] = v3;
  }
  __syncthreads();
  if (tid == 0) {
    tbl->ll_ar_counter[q_id] = parity ^ 1u;
  }
}

struct alignas(16) MlaH8PreCompact {
  int32_t win_start;
  int32_t lwin;
  int32_t lcomp;
  int32_t q_start;
  int32_t first_pos;
  int32_t slot;
  int32_t pad[2];
  int32_t comp_rows[512];
};

constexpr int kDynSmemH8_4Grp = static_cast<int>(
    sizeof(half) * ((32 + 16) * 512) + sizeof(float) * (3 * 32 * 20) +
    sizeof(half) * (32 * 24));

// All-4-Group (H=32) Single-CTA Pre-Compacted Split-K SM70 HMMA884 Flash-MLA:
//   - grid=(M, num_splits), 512 thr (16 warps, 4 warps/SM-partition), 57.0 KiB
//     SMEM -> reads & dequantizes each INT8/FP16 KV tile ONLY ONCE across all
//     32 Q heads (4x less KV traffic & 4x fewer INT8 dequants vs 1grp!), with
//     o[4][8] (32 regs/thr) + kv[2] (8 regs/thr) -> <= 128 regs, lmem == 0B!
__global__ __launch_bounds__(512, 1) void mla_h8_4grp_sota_kernel(
    const __half* __restrict__ q_ag_fp16,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const MlaH8PreCompact* __restrict__ pre_arr, __half* __restrict__ split_o,
    float* __restrict__ split_lse, int32_t num_tokens, int32_t win_ring_len,
    int32_t dcp_rank, float softmax_scale, int32_t num_splits,
    int32_t local_h = 8) {
  constexpr int H4 = 32, D = 512, KC = 16, QKLD = 20, PLD = 24;
  constexpr int QK_STRIDE = H4 * QKLD;
  extern __shared__ unsigned char dsm[];
  __half* qs = reinterpret_cast<__half*>(dsm);                              // 32,768 B
  __half* ks = reinterpret_cast<__half*>(dsm + sizeof(__half) * H4 * D);    // 16,384 B
  float* s_qk = reinterpret_cast<float*>(
      dsm + sizeof(__half) * (H4 + KC) * D);                                //  7,680 B
  __half* ps = reinterpret_cast<__half*>(
      dsm + sizeof(__half) * (H4 + KC) * D + sizeof(float) * 3 * QK_STRIDE);//  1,536 B
  __shared__ float run_m[H4], run_l[H4], alpha_sh[H4];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t sid = static_cast<int32_t>(blockIdx.y);
  const int32_t hg = static_cast<int32_t>(blockIdx.z);
  const int32_t num_hg = local_h >> 3;
  if (tok >= num_tokens || hg >= num_hg) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5,
            lane = tid & 31;

  const MlaH8PreCompact* const pre = pre_arr + tok;
  const int32_t win_start = __ldg(&pre->win_start);
  const int32_t lwin = __ldg(&pre->lwin);
  const int32_t lcomp = __ldg(&pre->lcomp);
  const int32_t tot_k = lwin + lcomp;
  const int32_t total_tiles = (tot_k + KC - 1) / KC;
  const int32_t tps = (total_tiles + num_splits - 1) / num_splits;
  const int32_t kb_start = min(tot_k, sid * tps * KC);
  const int32_t kb_end = min(tot_k, (sid + 1) * tps * KC);
  const size_t s_slot =
      (static_cast<size_t>(tok) * num_hg + hg) * num_splits +
      static_cast<size_t>(sid);

  if (kb_start >= kb_end) {
    if (tid < H4) {
      split_lse[s_slot * H4 + tid] = -1e30f;
    }
    return;
  }

  const int32_t q_start = __ldg(&pre->q_start);
  const int32_t first_pos = __ldg(&pre->first_pos);
  const int32_t slot = __ldg(&pre->slot);
  const __half* const slot_ring =
      (slot >= 0) ? (win_ring_fp16 + static_cast<int64_t>(slot) * win_ring_len * D)
                  : nullptr;

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + u * 512, h = i >> 6, c = (i & 63) << 3;
    const int grp = h >> 3, hl = hg * 8 + (h & 7);
    *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
        __ldg(reinterpret_cast<const uint4*>(
            q_ag_fp16 +
            ((static_cast<size_t>(grp) * num_tokens + tok) * local_h + hl) * D +
            c));
  }
  if (tid < H4) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }

  auto load_kv_tile = [&](int32_t kb_cur, int32_t cnt_cur, uint4 dst[2]) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + u * 512, j = i >> 6, c = (i & 63) << 3;
      if (j < cnt_cur) {
        const int32_t ki = kb_cur + j;
        if (ki < lwin) {
          const int32_t wp =
              win_start + ((ki & ~15) << 2) + (dcp_rank << 4) + (ki & 15);
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= first_pos)
                  ? (kv_normed_fp16 +
                     static_cast<int64_t>(q_start + (wp - first_pos)) * D + c)
                  : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * D + c);
          dst[u] = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = __ldg(pre->comp_rows + (ki - lwin));
          const uint2 raw8 = __ldcs(reinterpret_cast<const uint2*>(
              comp_cache_i8 + static_cast<int64_t>(row) * D + c));
          const float sc =
              __ldg(comp_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
          dst[u] = dequant_i8x8_to_h2x4(raw8, sc);
        }
      } else {
        dst[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  uint4 kv[2];
  load_kv_tile(kb_start, min(KC, kb_end - kb_start), kv);

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1), r_odd = r_even + 2;
  const int wm = warp >> 2, wk = warp & 3;
  const int q_h = wm * 8 + in_quad, q_swz = (q_h & 7) << 3;
  const int k_r = (quad & 1) * 8 + in_quad, k_swz = (k_r & 7) << 3;
  const int d_base_qk = wk * 128 + (quad >> 1) * 64;
  const int c_col16 = (quad & 1) * 8 + (lane & 2);
  const int he = wm * 8 + r_even, ho = wm * 8 + r_odd;
  const int d_warp = warp * 32;
  const int v_k_sub = lane & 3, v_col_sub = quad * 8 + ((lane & 16) >> 2);

  float o[4][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int i = 0; i < 8; ++i) o[hm][i] = 0.0f;

  for (int32_t kb = kb_start; kb < kb_end; kb += KC) {
    const int32_t count = min(KC, kb_end - kb);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + u * 512, j = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(ks + j * D + (c ^ ((j & 7) << 3))) = kv[u];
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();
    if (kb + KC < kb_end) {
      load_kv_tile(kb + KC, min(KC, kb_end - (kb + KC)), kv);
    }

    // Q[32, 512] @ K[16, 512]^T (4 warps per 8-head group, 64 cols/quad-pair)
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const __half* const q_row = qs + q_h * D;
    const __half* const k_row = ks + k_r * D;
#pragma unroll 2
    for (int d = 0; d < 64; d += 8) {
      const int c0 = d_base_qk + d;
      const uint4 q01 = *reinterpret_cast<const uint4*>(q_row + (c0 ^ q_swz));
      const uint4 k01 = *reinterpret_cast<const uint4*>(k_row + (c0 ^ k_swz));
      mla_mma_m8n8k4_rc(s, q01.x, q01.y, k01.x, k01.y);
      mla_mma_m8n8k4_rc(s, q01.z, q01.w, k01.z, k01.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] += __shfl_xor_sync(0xFFFFFFFFu, s[i], 8);
    if (wk > 0 && quad < 2) {
      float* const dst_qk = s_qk + (wk - 1) * QK_STRIDE;
      dst_qk[he * QKLD + c_col16 + 0] = s[0];
      dst_qk[he * QKLD + c_col16 + 1] = s[1];
      dst_qk[he * QKLD + c_col16 + 4] = s[4];
      dst_qk[he * QKLD + c_col16 + 5] = s[5];
      dst_qk[ho * QKLD + c_col16 + 0] = s[2];
      dst_qk[ho * QKLD + c_col16 + 1] = s[3];
      dst_qk[ho * QKLD + c_col16 + 4] = s[6];
      dst_qk[ho * QKLD + c_col16 + 5] = s[7];
    }
    __syncthreads();

    if (wk == 0) {
      auto finish_row = [&](int h, float v0, float v1, float v2, float v3) {
        const int idx0 = h * QKLD + c_col16;
        auto sum_qk = [&](int off, float v) {
          return (v + s_qk[idx0 + off] + s_qk[QK_STRIDE + idx0 + off] +
                  s_qk[2 * QK_STRIDE + idx0 + off]) *
                 softmax_scale;
        };
        const float sv0 = (c_col16 + 0 < count) ? sum_qk(0, v0) : -INFINITY;
        const float sv1 = (c_col16 + 1 < count) ? sum_qk(1, v1) : -INFINITY;
        const float sv2 = (c_col16 + 4 < count) ? sum_qk(4, v2) : -INFINITY;
        const float sv3 = (c_col16 + 5 < count) ? sum_qk(5, v3) : -INFINITY;
        float mx = fmaxf(fmaxf(sv0, sv1), fmaxf(sv2, sv3));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
        const float m_old = run_m[h], l_old = run_l[h];
        const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
        const float e0 = (c_col16 + 0 < count) ? __expf(sv0 - m_new) : 0.0f;
        const float e1 = (c_col16 + 1 < count) ? __expf(sv1 - m_new) : 0.0f;
        const float e2 = (c_col16 + 4 < count) ? __expf(sv2 - m_new) : 0.0f;
        const float e3 = (c_col16 + 5 < count) ? __expf(sv3 - m_new) : 0.0f;
        float ls = (e0 + e1) + (e2 + e3);
        ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 2);
        ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 4);
        if (quad < 2) {
          *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 0) =
              __floats2half2_rn(e0, e1);
          *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 4) =
              __floats2half2_rn(e2, e3);
        }
        if (quad == 0 && (lane & 2) == 0) {
          const bool chg = (l_old > 0.0f) && (m_new > m_old);
          const float a = chg ? __expf(m_old - m_new) : 1.0f;
          if (chg) any_rescale = 1u;
          alpha_sh[h] = a;
          run_l[h] = l_old * a + ls;
          run_m[h] = m_new;
        }
      };
      finish_row(he, s[0], s[1], s[4], s[5]);
      finish_row(ho, s[2], s[3], s[6], s[7]);
    }
    __syncthreads();

    if (any_rescale) {
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const float ae = alpha_sh[hm * 8 + r_even],
                    ao = alpha_sh[hm * 8 + r_odd];
        o[hm][0] *= ae;
        o[hm][1] *= ae;
        o[hm][4] *= ae;
        o[hm][5] *= ae;
        o[hm][2] *= ao;
        o[hm][3] *= ao;
        o[hm][6] *= ao;
        o[hm][7] *= ao;
      }
    }
    const int k_lim = (count + 3) & ~3;
    for (int ks_sub = 0; ks_sub < k_lim; ks_sub += 4) {
      const int vr = ks_sub + v_k_sub, v_swz = (vr & 7) << 3;
      const uint2 vv = *reinterpret_cast<const uint2*>(
          ks + vr * D + ((d_warp + v_col_sub) ^ v_swz));
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const uint2 pa = *reinterpret_cast<const uint2*>(
            ps + (hm * 8 + in_quad) * PLD + ks_sub);
        mla_mma_m8n8k4_rr(o[hm], pa.x, pa.y, vv.x, vv.y);
      }
    }
    __syncthreads();
  }

  if (tid < H4) {
    const float lv = run_l[tid];
    split_lse[s_slot * H4 + tid] =
        (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
  }
  __half* const s_o_base = split_o + s_slot * H4 * D;
  const int c_col32 = quad * 8 + (lane & 2);
#pragma unroll
  for (int hm = 0; hm < 4; ++hm) {
    const int h_e = hm * 8 + r_even, h_o = hm * 8 + r_odd;
    const float inv0 = (run_l[h_e] > 0.0f) ? (1.0f / run_l[h_e]) : 0.0f;
    const float inv2 = (run_l[h_o] > 0.0f) ? (1.0f / run_l[h_o]) : 0.0f;
    __half* const dst0 = s_o_base + h_e * D + d_warp + c_col32;
    __half* const dst2 = s_o_base + h_o * D + d_warp + c_col32;
    *reinterpret_cast<half2*>(dst0 + 0) =
        __floats2half2_rn(o[hm][0] * inv0, o[hm][1] * inv0);
    *reinterpret_cast<half2*>(dst0 + 4) =
        __floats2half2_rn(o[hm][4] * inv0, o[hm][5] * inv0);
    *reinterpret_cast<half2*>(dst2 + 0) =
        __floats2half2_rn(o[hm][2] * inv2, o[hm][3] * inv2);
    *reinterpret_cast<half2*>(dst2 + 4) =
        __floats2half2_rn(o[hm][6] * inv2, o[hm][7] * inv2);
  }
}

inline void preload_mla_dcp_ll_fused() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, mla_ring_prep_dcp_ag_fp16_kernel<1, 8>);
  (void)cudaFuncGetAttributes(&attr, mla_ring_prep_dcp_ag_fp16_kernel<2, 8>);
  (void)cudaFuncGetAttributes(&attr, mla_ring_prep_dcp_ag_fp16_kernel<4, 8>);
  (void)cudaFuncGetAttributes(&attr, mla_ring_prep_dcp_ag_fp16_kernel<8, 8>);
  (void)cudaFuncGetAttributes(&attr, mla_ring_prep_dcp_ag_fp16_kernel<2, 16>);
  (void)cudaFuncGetAttributes(&attr, mla_ring_prep_dcp_ag_fp16_kernel<4, 16>);
  (void)cudaFuncGetAttributes(&attr, mla_ring_prep_dcp_ag_fp16_kernel<8, 16>);
  (void)cudaFuncGetAttributes(
      &attr, mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<1, 8>);
  (void)cudaFuncGetAttributes(
      &attr, mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<2, 8>);
  (void)cudaFuncGetAttributes(
      &attr, mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<4, 8>);
  (void)cudaFuncGetAttributes(
      &attr, mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<8, 8>);
  (void)cudaFuncGetAttributes(
      &attr, mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<2, 16>);
  (void)cudaFuncGetAttributes(
      &attr, mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<4, 16>);
  (void)cudaFuncGetAttributes(
      &attr, mla_dcp_splitk_reduce_ll_combine_invrope_h8_kernel<8, 16>);
  (void)cudaFuncGetAttributes(&attr, mla_idx_rope_qw_dcp_ag_kernel<1>);
  (void)cudaFuncGetAttributes(&attr, mla_idx_rope_qw_dcp_ag_kernel<2>);
  (void)cudaFuncGetAttributes(&attr, mla_idx_rope_qw_dcp_ag_kernel<4>);
  (void)cudaFuncGetAttributes(&attr, mla_idx_rope_qw_dcp_ag_kernel<8>);
  (void)cudaFuncGetAttributes(&attr, mla_dcp_ll_all_gather_u64_kernel<64>);
  (void)cudaFuncGetAttributes(&attr, mla_dcp_ll_all_gather_u64_kernel<128>);
  (void)cudaFuncGetAttributes(&attr, mla_dcp_ll_all_gather_u64_kernel<256>);
  (void)cudaFuncGetAttributes(&attr, mla_h8_4grp_sota_kernel);
}

inline OnecatStatus launch_mla_idx_rope_qw_dcp_ag_impl(
    OnecatComm comm, const void* q_in_fp16, const void* x_hidden_fp16,
    const void* weights_proj_fp16, const float* cos_sin_cache,
    const int32_t* positions, void* q_ag_out_fp16, float* w_ag_out_fp32,
    int32_t num_tokens, int32_t max_position, float weight_scale,
    OnecatStream stream) {
  if (num_tokens <= 0) {
    if (comm != nullptr) {
      onecat::detail::ScopedDevice dev_guard(comm->device_id);
      preload_mla_dcp_ll_fused();
      (void)cudaGetLastError();
    }
    return ONECAT_OK;
  }
  if (!comm || !q_in_fp16 || !x_hidden_fp16 || !weights_proj_fp16 ||
      !cos_sin_cache || !positions || !q_ag_out_fp16 || !w_ag_out_fp32 ||
      max_position <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_idx_rope_qw_dcp_ag: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->world_size != 4 || comm->p2p_group == nullptr ||
      !comm->has_nvlink_p2p || num_tokens > 64 ||
      (((reinterpret_cast<uintptr_t>(q_in_fp16) |
         reinterpret_cast<uintptr_t>(x_hidden_fp16) |
         reinterpret_cast<uintptr_t>(weights_proj_fp16) |
         reinterpret_cast<uintptr_t>(q_ag_out_fp16)) &
        15u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_idx_rope_qw_dcp_ag: unsupported config");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(comm->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_idx_rope_qw_dcp_ag");
  }
  const onecat::comm::P2PDevTable* tbl =
      comm->p2p_group->dev_tables[comm->rank];
  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st = onecat::comm::query_onecat_stream_sm_count(
          comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }
  const unsigned int gy = (num_tokens <= 10)
                              ? 8u
                              : ((num_tokens <= 20)
                                     ? 4u
                                     : ((num_tokens <= 32) ? 2u : 1u));
  const int64_t total_ctas =
      static_cast<int64_t>(num_tokens) * static_cast<int64_t>(gy);
  if (static_cast<int64_t>(stream_sms) * 4 < total_ctas) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_idx_rope_qw_dcp_ag: stream SM count (%d) insufficient "
        "for co-resident launch (%lld CTAs at 4 CTAs/SM)",
        stream_sms, static_cast<long long>(total_ctas));
    return ONECAT_ERR_UNSUPPORTED;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_tokens <= 10) {
    mla_idx_rope_qw_dcp_ag_kernel<1><<<
        dim3(static_cast<unsigned int>(num_tokens), 8u), 128, 0, cu_stream>>>(
        tbl, comm->rank, static_cast<const __half*>(q_in_fp16),
        static_cast<const __half*>(x_hidden_fp16),
        static_cast<const __half*>(weights_proj_fp16), cos_sin_cache, positions,
        static_cast<__half*>(q_ag_out_fp16), w_ag_out_fp32, num_tokens,
        max_position, weight_scale);
  } else if (num_tokens <= 20) {
    mla_idx_rope_qw_dcp_ag_kernel<2><<<
        dim3(static_cast<unsigned int>(num_tokens), 4u), 128, 0, cu_stream>>>(
        tbl, comm->rank, static_cast<const __half*>(q_in_fp16),
        static_cast<const __half*>(x_hidden_fp16),
        static_cast<const __half*>(weights_proj_fp16), cos_sin_cache, positions,
        static_cast<__half*>(q_ag_out_fp16), w_ag_out_fp32, num_tokens,
        max_position, weight_scale);
  } else if (num_tokens <= 32) {
    mla_idx_rope_qw_dcp_ag_kernel<4><<<
        dim3(static_cast<unsigned int>(num_tokens), 2u), 128, 0, cu_stream>>>(
        tbl, comm->rank, static_cast<const __half*>(q_in_fp16),
        static_cast<const __half*>(x_hidden_fp16),
        static_cast<const __half*>(weights_proj_fp16), cos_sin_cache, positions,
        static_cast<__half*>(q_ag_out_fp16), w_ag_out_fp32, num_tokens,
        max_position, weight_scale);
  } else {
    mla_idx_rope_qw_dcp_ag_kernel<8><<<
        dim3(static_cast<unsigned int>(num_tokens), 1u), 128, 0, cu_stream>>>(
        tbl, comm->rank, static_cast<const __half*>(q_in_fp16),
        static_cast<const __half*>(x_hidden_fp16),
        static_cast<const __half*>(weights_proj_fp16), cos_sin_cache, positions,
        static_cast<__half*>(q_ag_out_fp16), w_ag_out_fp32, num_tokens,
        max_position, weight_scale);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_idx_rope_qw_dcp_ag");
}

inline OnecatStatus launch_mla_dcp_ll_all_gather_u64_impl(
    OnecatComm comm, const uint64_t* src_u64, uint64_t* dst_u64,
    int32_t count_u64, OnecatStream stream) {
  if (count_u64 <= 0) return ONECAT_OK;
  if (!comm || !src_u64 || !dst_u64 || (count_u64 & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_ll_all_gather_u64: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n_u4 = count_u64 >> 1;
  if (comm->world_size != 4 || comm->p2p_group == nullptr ||
      !comm->has_nvlink_p2p ||
      static_cast<size_t>(n_u4) > onecat::comm::kLlArMaxPayloadU4 ||
      (((reinterpret_cast<uintptr_t>(src_u64) |
         reinterpret_cast<uintptr_t>(dst_u64)) &
        15u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_ll_all_gather_u64: unsupported config");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(comm->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_dcp_ll_all_gather_u64");
  }
  const onecat::comm::P2PDevTable* tbl =
      comm->p2p_group->dev_tables[comm->rank];
  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st = onecat::comm::query_onecat_stream_sm_count(
          comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (n_u4 <= 5120) {
    const unsigned int grid = static_cast<unsigned int>((n_u4 + 63) / 64);
    if (static_cast<int64_t>(stream_sms) * 8 < static_cast<int64_t>(grid)) {
      onecat::detail::set_last_error(
          "onecat_attn_mla_dcp_ll_all_gather_u64: stream SM count (%d) "
          "insufficient for co-resident launch (%u CTAs at 8 CTAs/SM)",
          stream_sms, grid);
      return ONECAT_ERR_UNSUPPORTED;
    }
    mla_dcp_ll_all_gather_u64_kernel<64><<<grid, 64, 0, cu_stream>>>(
        tbl, comm->rank, reinterpret_cast<const uint4*>(src_u64),
        reinterpret_cast<uint4*>(dst_u64), n_u4);
  } else if (n_u4 <= 10240) {
    const unsigned int grid = static_cast<unsigned int>((n_u4 + 127) / 128);
    if (static_cast<int64_t>(stream_sms) * 8 < static_cast<int64_t>(grid)) {
      onecat::detail::set_last_error(
          "onecat_attn_mla_dcp_ll_all_gather_u64: stream SM count (%d) "
          "insufficient for co-resident launch (%u CTAs at 8 CTAs/SM)",
          stream_sms, grid);
      return ONECAT_ERR_UNSUPPORTED;
    }
    mla_dcp_ll_all_gather_u64_kernel<128><<<grid, 128, 0, cu_stream>>>(
        tbl, comm->rank, reinterpret_cast<const uint4*>(src_u64),
        reinterpret_cast<uint4*>(dst_u64), n_u4);
  } else {
    const unsigned int grid = static_cast<unsigned int>(
        std::min<int32_t>((n_u4 + 255) / 256, onecat::comm::kLlArBlocks));
    if (static_cast<int64_t>(stream_sms) * 4 < static_cast<int64_t>(grid)) {
      onecat::detail::set_last_error(
          "onecat_attn_mla_dcp_ll_all_gather_u64: stream SM count (%d) "
          "insufficient for co-resident launch (%u CTAs at 4 CTAs/SM)",
          stream_sms, grid);
      return ONECAT_ERR_UNSUPPORTED;
    }
    mla_dcp_ll_all_gather_u64_kernel<256><<<grid, 256, 0, cu_stream>>>(
        tbl, comm->rank, reinterpret_cast<const uint4*>(src_u64),
        reinterpret_cast<uint4*>(dst_u64), n_u4);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_ll_all_gather_u64");
}

inline OnecatStatus launch_mla_ring_prep_dcp_ag_fp16_impl(
    OnecatComm comm, const OnecatMlaRingPrepDesc* desc, void* q_ag_out_fp16,
    OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring_prep_dcp_ag_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    if (comm != nullptr) {
      onecat::detail::ScopedDevice dev_guard(comm->device_id);
      preload_mla_dcp_ll_fused();
      (void)cudaGetLastError();
    }
    return ONECAT_OK;
  }
  if (!comm || !desc->q_inout || !q_ag_out_fp16 || !desc->kv_raw_fp16 ||
      !desc->kv_norm_w_fp16 || !desc->cos_sin_cache || !desc->positions ||
      (desc->num_q_heads != 8 && desc->num_q_heads != 16) ||
      desc->head_dim != 512 || desc->max_position <= 0 ||
      (desc->direct_ring_write != 0 &&
       (!desc->win_ring_fp16 || !desc->token_to_seq || !desc->state_slots ||
        desc->win_ring_len <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring_prep_dcp_ag_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t max_m = (desc->num_q_heads == 16) ? 32 : 64;
  if (comm->world_size != 4 || comm->p2p_group == nullptr ||
      !comm->has_nvlink_p2p || desc->num_tokens > max_m ||
      ((reinterpret_cast<uintptr_t>(desc->q_inout) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(q_ag_out_fp16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->kv_raw_fp16) & 15u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring_prep_dcp_ag_fp16: requires 4-GPU full-mesh "
        "NVLink P2P, H=8/16, D=512, 16B alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(comm->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_ring_prep_dcp_ag_fp16");
  }
  const onecat::comm::P2PDevTable* tbl =
      comm->p2p_group->dev_tables[comm->rank];
  int32_t stream_sms = 0;
  if (const OnecatStatus sms_st = onecat::comm::query_onecat_stream_sm_count(
          comm->device_id, stream, &stream_sms);
      sms_st != ONECAT_OK) {
    return sms_st;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto launch_ag = [&]<int Kpc, int Hq>(unsigned int gy) -> OnecatStatus {
    const int64_t total_ctas =
        static_cast<int64_t>(desc->num_tokens) * static_cast<int64_t>(gy);
    if (static_cast<int64_t>(stream_sms) * 8 < total_ctas) {
      onecat::detail::set_last_error(
          "onecat_attn_mla_ring_prep_dcp_ag_fp16: stream SM count (%d) "
          "insufficient for co-resident launch (%lld CTAs at 8 CTAs/SM)",
          stream_sms, static_cast<long long>(total_ctas));
      return ONECAT_ERR_UNSUPPORTED;
    }
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens), gy);
    mla_ring_prep_dcp_ag_fp16_kernel<Kpc, Hq><<<grid, 64, 0, cu_stream>>>(
        tbl, comm->rank, static_cast<const __half*>(desc->q_inout),
        static_cast<__half*>(q_ag_out_fp16),
        static_cast<const __half*>(desc->kv_raw_fp16),
        static_cast<const __half*>(desc->kv_norm_w_fp16),
        static_cast<__half*>(desc->kv_normed_out_fp16),
        static_cast<__half*>(desc->win_ring_fp16), desc->cos_sin_cache,
        desc->token_to_seq, desc->state_slots, desc->positions,
        desc->num_tokens, desc->win_ring_len, desc->max_position,
        desc->norm_eps, desc->direct_ring_write);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_ring_prep_dcp_ag_fp16");
  };
  if (desc->num_q_heads == 16) {
    if (desc->num_tokens <= 10) return launch_ag.template operator()<2, 16>(9u);
    if (desc->num_tokens <= 20) return launch_ag.template operator()<4, 16>(5u);
    return launch_ag.template operator()<8, 16>(3u);
  }
  if (desc->num_tokens <= 10) return launch_ag.template operator()<1, 8>(9u);
  if (desc->num_tokens <= 20) return launch_ag.template operator()<2, 8>(5u);
  if (desc->num_tokens <= 32) return launch_ag.template operator()<4, 8>(3u);
  return launch_ag.template operator()<8, 8>(2u);
}

// 8-warp (256-thr) per-token DCP key pre-compaction for LocalH=8 SOTA Split-K:
// Window positions use an exact O(1) closed-form index formula, so only
// topk_indices (<= 512) are compacted into MlaH8PreCompact (2 barriers, lmem=0).
__global__ __launch_bounds__(256, 4) void mla_precompact_256t_kernel(
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    MlaH8PreCompact* __restrict__ out_pre, int32_t num_tokens,
    int32_t token_offset, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t ratio, int32_t window_size, int32_t topk, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  __shared__ int32_t s_wcnt[16];
  __shared__ int32_t s_total;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;

  const int32_t global_tok = token_offset + tok;
  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + global_tok);
  const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
  const int32_t comp_limit =
      (seq >= 0 && pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
  const int32_t comp_bs =
      (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);
  const int32_t tk_cap =
      (ratio > 0 && comp_cache_i8 != nullptr && comp_scales_fp32 != nullptr &&
       topk_indices != nullptr && comp_limit > 0)
          ? min(topk, 512)
          : 0;
  const int32_t* seq_bt =
      (seq >= 0)
          ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
          : nullptr;
  const int32_t* tok_topk =
      (tk_cap > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk)
                   : nullptr;

  auto eval_row = [&](int32_t i) -> int32_t {
    if (i >= tk_cap || seq_bt == nullptr) return -1;
    const int32_t tk = __ldg(tok_topk + i);
    if (tk < 0 || tk >= comp_limit) return -1;
    const int32_t lb =
        (comp_bs == 8) ? (tk >> 3) : ((comp_bs == 16) ? (tk >> 4) : (tk / comp_bs));
    const int32_t off =
        (comp_bs == 8) ? (tk & 7) : ((comp_bs == 16) ? (tk & 15) : (tk - lb * comp_bs));
    if (lb < 0 || lb >= max_blocks_per_seq) return -1;
    const int32_t pb = mla_dcp_filter_block(
        __ldg(seq_bt + lb), 3, 2, dcp_rank, virtual_dummy_block,
        phys_dummy_block);
    return (pb >= 0) ? (pb * comp_bs + off) : -1;
  };

  const int32_t r0 = eval_row(tid);
  const int32_t r1 = eval_row(tid + 256);
  const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, r0 >= 0);
  const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, r1 >= 0);
  const int32_t off0 = __popc(b0 & ((1u << lane) - 1u));
  const int32_t off1 = __popc(b1 & ((1u << lane) - 1u));
  if (lane == 0) {
    s_wcnt[warp] = __popc(b0);
    s_wcnt[8 + warp] = __popc(b1);
  }
  __syncthreads();

  if (warp == 0) {
    const int32_t c = (lane < 16) ? s_wcnt[lane] : 0;
    int32_t inc = c;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += n;
    }
    if (lane < 16) s_wcnt[lane] = inc - c;
    if (lane == 15) s_total = inc;
  }
  __syncthreads();

  MlaH8PreCompact* const dst = out_pre + tok;
  if (r0 >= 0) dst->comp_rows[s_wcnt[warp] + off0] = r0;
  if (r1 >= 0) dst->comp_rows[s_wcnt[8 + warp] + off1] = r1;
  if (tid == 0) {
    const int32_t win_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
    const int32_t win_cap =
        min((seq >= 0 && pos >= 0 && slot >= 0) ? (pos - win_start + 1) : 0,
            128);
    const int32_t lwin = ((win_cap >> 6) << 4) +
                         max(0, min(16, (win_cap & 63) - (dcp_rank << 4)));
    const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
    dst->win_start = win_start;
    dst->lwin = lwin;
    dst->lcomp = s_total;
    dst->q_start = q_start;
    dst->first_pos = (seq >= 0 && kv_normed_fp16 != nullptr)
                         ? __ldg(positions + q_start)
                         : INT_MAX;
    dst->slot = slot;
  }
}

}  // namespace onecat::mla_detail

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Extended 1-Hop TP4 NVLink P2P-LL Kernels (strided column
// AllGather, fused sharded vocab embed + RMSNorm, and tagged Top-K merge).
// Included inside nvlink_p2p_ll.cu anonymous namespace. Portable SM70/SM86, lmem == 0B.
#pragma once

// ============================================================================
// 3. 1-Hop TP4 NVLink P2P-LL Strided Column AllGather (FP16), Fused Sharded
//    Vocab Embed + RMSNorm (FP32 res), and Tagged Top-K Merge (portable SM70/86)
// ============================================================================

struct P2pAgColsArgs {
  const half* local_in;
  half* out_full;
  unsigned char* ar_self;
  unsigned char* ar_p0;
  unsigned char* ar_p1;
  unsigned char* ar_p2;
  int32_t rank;
  int32_t num_rows;
  int32_t local_u4;
};

__global__ __launch_bounds__(256, 2) void p2p_ll_all_gather_cols_tp4_kernel(
    P2pAgColsArgs a) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t rk = a.rank;
  const int32_t p0 = rk ^ 1, p1 = rk ^ 2, p2 = rk ^ 3;
  const int32_t local_u4 = a.local_u4;
  const int32_t full_u4 = local_u4 * 4;

  uint32_t* const ctrl =
      reinterpret_cast<uint32_t*>(a.ar_self + kDfPushEpochOff);
  const uint32_t slot = ll_ld_vol_u32(&ctrl[0]) & 3u;
  const uint32_t clr_slot = (slot + 2u) & 3u;
  const uint32_t clr_u4s = ll_ld_vol_u32(&ctrl[4u + clr_slot]);
  const size_t slot_base = static_cast<size_t>(slot) * kDfPushSlotBytes;
  const size_t own_off = slot_base + static_cast<size_t>(rk) * kDfPushRankBytes;

  uint4* const tx_p0 = reinterpret_cast<uint4*>(a.ar_p0 + own_off);
  uint4* const tx_p1 = reinterpret_cast<uint4*>(a.ar_p1 + own_off);
  uint4* const tx_p2 = reinterpret_cast<uint4*>(a.ar_p2 + own_off);
  const uint4* const rx_p0 = reinterpret_cast<const uint4*>(
      a.ar_self + slot_base + static_cast<size_t>(p0) * kDfPushRankBytes);
  const uint4* const rx_p1 = reinterpret_cast<const uint4*>(
      a.ar_self + slot_base + static_cast<size_t>(p1) * kDfPushRankBytes);
  const uint4* const rx_p2 = reinterpret_cast<const uint4*>(
      a.ar_self + slot_base + static_cast<size_t>(p2) * kDfPushRankBytes);
  const uint4* const in_u4 = reinterpret_cast<const uint4*>(a.local_in);
  uint4* const out_u4 = reinterpret_cast<uint4*>(a.out_full);

  for (int32_t row = static_cast<int32_t>(blockIdx.x); row < a.num_rows;
       row += static_cast<int32_t>(gridDim.x)) {
    uint4* const out_row = out_u4 + static_cast<size_t>(row) * full_u4;
    for (int32_t c = tid; c < local_u4; c += static_cast<int32_t>(blockDim.x)) {
      const int32_t u = row * local_u4 + c;
      const uint4 own_v = __ldg(in_u4 + u);
      const uint4 esc_v = df_escape_sentinel_u4(own_v);
      ll_st_vol_u4(tx_p0 + u, esc_v);
      ll_st_vol_u4(tx_p1 + u, esc_v);
      ll_st_vol_u4(tx_p2 + u, esc_v);
      out_row[rk * local_u4 + c] = esc_v;

      uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 q2 = make_uint4(0u, 0u, 0u, 0u);
      df_poll3_u4(rx_p0, rx_p1, rx_p2, u, q0, q1, q2);
      out_row[p0 * local_u4 + c] = q0;
      out_row[p1 * local_u4 + c] = q1;
      out_row[p2 * local_u4 + c] = q2;
    }
  }

  const uint4 empty_v =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  const size_t clr_base = static_cast<size_t>(clr_slot) * kDfPushSlotBytes;
  uint4* const clr_p0 = reinterpret_cast<uint4*>(
      a.ar_self + clr_base + static_cast<size_t>(p0) * kDfPushRankBytes);
  uint4* const clr_p1 = reinterpret_cast<uint4*>(
      a.ar_self + clr_base + static_cast<size_t>(p1) * kDfPushRankBytes);
  uint4* const clr_p2 = reinterpret_cast<uint4*>(
      a.ar_self + clr_base + static_cast<size_t>(p2) * kDfPushRankBytes);
  const uint32_t gtid =
      static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
      static_cast<uint32_t>(tid);
  const uint32_t gstride =
      static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(blockDim.x);
  for (uint32_t u = gtid; u < clr_u4s; u += gstride) {
    ll_st_cg_u4(clr_p0 + u, empty_v);
    ll_st_cg_u4(clr_p1 + u, empty_v);
    ll_st_cg_u4(clr_p2 + u, empty_v);
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&ctrl[1], 1u) == static_cast<uint32_t>(gridDim.x - 1u)) {
      ll_st_vol_u32(&ctrl[4u + clr_slot], 0u);
      ll_st_vol_u32(&ctrl[4u + slot],
                    static_cast<uint32_t>(a.num_rows) * static_cast<uint32_t>(local_u4));
      ll_st_vol_u32(&ctrl[1], 0u);
      ll_st_vol_u32(&ctrl[0], (slot + 1u) & 3u);
      __threadfence();
    }
  }
}

struct P2pEmbedRmsArgs {
  const int32_t* token_ids;
  const half* embed_weight;
  const half* norm_weight;
  half* out_norm;
  float* out_res_f32;
  unsigned char* ar_self;
  unsigned char* ar_p0;
  unsigned char* ar_p1;
  unsigned char* ar_p2;
  int32_t rank;
  int32_t num_rows;
  int32_t vocab_local;
  int32_t vocab_offset;
  float eps;
};

template <int32_t kHidden>
__global__ __launch_bounds__(kHidden / 8, (kHidden == 2048) ? 2 : 1)
void p2p_ll_vocab_embed_rmsnorm_tp4_kernel(P2pEmbedRmsArgs a) {
  static_assert(kHidden == 2048 || kHidden == 6144,
                "p2p_ll_vocab_embed_rmsnorm_tp4_kernel supports H in {2048, 6144}");
  constexpr int32_t kRowU4 = kHidden / 8;
  constexpr int32_t kWarps = kRowU4 / 32;

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t rk = a.rank;
  const int32_t p0 = rk ^ 1, p1 = rk ^ 2, p2 = rk ^ 3;
  const int32_t row_u4_off = row * kRowU4 + tid;

  const int32_t tok_id = __ldg(a.token_ids + row);
  const int32_t local_id = tok_id - a.vocab_offset;
  uint4 raw_own = make_uint4(0u, 0u, 0u, 0u);
  if (local_id >= 0 && local_id < a.vocab_local) {
    raw_own = __ldg(reinterpret_cast<const uint4*>(a.embed_weight) +
                    static_cast<size_t>(local_id) * kRowU4 + tid);
  }

  uint32_t* const ctrl =
      reinterpret_cast<uint32_t*>(a.ar_self + kDfPushEpochOff);
  const uint32_t slot = ll_ld_vol_u32(&ctrl[0]) & 3u;
  const uint32_t clr_slot = (slot + 2u) & 3u;
  const uint32_t clr_u4s = ll_ld_vol_u32(&ctrl[4u + clr_slot]);
  const size_t slot_base = static_cast<size_t>(slot) * kDfPushSlotBytes;
  const size_t own_off = slot_base + static_cast<size_t>(rk) * kDfPushRankBytes;

  const uint4 own_v = df_escape_sentinel_u4(raw_own);
  ll_st_vol_u4(reinterpret_cast<uint4*>(a.ar_p0 + own_off) + row_u4_off, own_v);
  ll_st_vol_u4(reinterpret_cast<uint4*>(a.ar_p1 + own_off) + row_u4_off, own_v);
  ll_st_vol_u4(reinterpret_cast<uint4*>(a.ar_p2 + own_off) + row_u4_off, own_v);

  const uint4 wh_u4 = __ldg(reinterpret_cast<const uint4*>(a.norm_weight) + tid);
  const uint4* const in_p0 = reinterpret_cast<const uint4*>(
      a.ar_self + slot_base + static_cast<size_t>(p0) * kDfPushRankBytes);
  const uint4* const in_p1 = reinterpret_cast<const uint4*>(
      a.ar_self + slot_base + static_cast<size_t>(p1) * kDfPushRankBytes);
  const uint4* const in_p2 = reinterpret_cast<const uint4*>(
      a.ar_self + slot_base + static_cast<size_t>(p2) * kDfPushRankBytes);

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q2 = make_uint4(0u, 0u, 0u, 0u);
  df_poll3_u4(in_p0, in_p1, in_p2, row_u4_off, q0, q1, q2);
  const uint4 xv = df_reduce_canon(rk, own_v, q0, q1, q2);

  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
  if (a.out_res_f32 != nullptr) {
    float4* const ro_f4 =
        reinterpret_cast<float4*>(a.out_res_f32 + static_cast<int64_t>(row) * kHidden);
    ro_f4[tid * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
    ro_f4[tid * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
  }

  float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
             fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)))))));
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);

  __shared__ float s_wsq[kWarps];
  if (lane == 0) s_wsq[warp] = sq;
  __syncthreads();
  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) total_sq += s_wsq[w];
  const float inv_rms =
      rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + a.eps);

  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.y));
  const float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.z));
  const float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wh_u4.w));

  const half2 o01 = __floats2half2_rn(
      df_bf16_rne((f0.x * inv_rms) * df_bf16_rne(w01.x)),
      df_bf16_rne((f0.y * inv_rms) * df_bf16_rne(w01.y)));
  const half2 o23 = __floats2half2_rn(
      df_bf16_rne((f1.x * inv_rms) * df_bf16_rne(w23.x)),
      df_bf16_rne((f1.y * inv_rms) * df_bf16_rne(w23.y)));
  const half2 o45 = __floats2half2_rn(
      df_bf16_rne((f2.x * inv_rms) * df_bf16_rne(w45.x)),
      df_bf16_rne((f2.y * inv_rms) * df_bf16_rne(w45.y)));
  const half2 o67 = __floats2half2_rn(
      df_bf16_rne((f3.x * inv_rms) * df_bf16_rne(w67.x)),
      df_bf16_rne((f3.y * inv_rms) * df_bf16_rne(w67.y)));

  uint4 out_u4;
  out_u4.x = *reinterpret_cast<const uint32_t*>(&o01);
  out_u4.y = *reinterpret_cast<const uint32_t*>(&o23);
  out_u4.z = *reinterpret_cast<const uint32_t*>(&o45);
  out_u4.w = *reinterpret_cast<const uint32_t*>(&o67);
  reinterpret_cast<uint4*>(a.out_norm + static_cast<int64_t>(row) * kHidden)[tid] =
      out_u4;

  const uint4 empty_v =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  const size_t clr_base = static_cast<size_t>(clr_slot) * kDfPushSlotBytes;
  uint4* const clr_p0 = reinterpret_cast<uint4*>(
      a.ar_self + clr_base + static_cast<size_t>(p0) * kDfPushRankBytes);
  uint4* const clr_p1 = reinterpret_cast<uint4*>(
      a.ar_self + clr_base + static_cast<size_t>(p1) * kDfPushRankBytes);
  uint4* const clr_p2 = reinterpret_cast<uint4*>(
      a.ar_self + clr_base + static_cast<size_t>(p2) * kDfPushRankBytes);
  const uint32_t gstride =
      static_cast<uint32_t>(a.num_rows) * static_cast<uint32_t>(kRowU4);
  for (uint32_t u = static_cast<uint32_t>(row_u4_off); u < clr_u4s; u += gstride) {
    ll_st_cg_u4(clr_p0 + u, empty_v);
    ll_st_cg_u4(clr_p1 + u, empty_v);
    ll_st_cg_u4(clr_p2 + u, empty_v);
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&ctrl[1], 1u) == static_cast<uint32_t>(a.num_rows - 1)) {
      ll_st_vol_u32(&ctrl[4u + clr_slot], 0u);
      ll_st_vol_u32(&ctrl[4u + slot], gstride);
      ll_st_vol_u32(&ctrl[1], 0u);
      ll_st_vol_u32(&ctrl[0], (slot + 1u) & 3u);
      __threadfence();
    }
  }
}

struct P2pTopkMergeArgs {
  const float* local_vals;
  const int32_t* local_ids;
  float* out_vals;
  int32_t* out_ids;
  uint4* buf_self;
  uint4* buf_p0;
  uint4* buf_p1;
  uint4* buf_p2;
  uint32_t* seq_ptr;
  int32_t rank;
  int32_t num_rows;
  int32_t top_k;
};

__global__ __launch_bounds__(256, 1) void p2p_ll_topk_merge_tp4_kernel(
    P2pTopkMergeArgs a) {
  constexpr float kNegInf = -3.402823466e+38f;
  __shared__ float s_val[8][128];
  __shared__ int32_t s_id[8][128];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  uint32_t tag = ll_ld_vol_u32(a.seq_ptr) + 1u;
  if (tag == 0u) tag = 4u;
  const uint32_t slot = tag & 3u;
  const size_t slot_off = static_cast<size_t>(slot) * kTop1SlotStrideU4;
  const int32_t rk = a.rank & 3;
  const int32_t total_pairs = a.num_rows * a.top_k;

  for (int32_t idx = tid; idx < total_pairs; idx += 256) {
    const uint32_t v_bits = __float_as_uint(__ldg(a.local_vals + idx));
    const uint32_t id_u = static_cast<uint32_t>(__ldg(a.local_ids + idx));
    const uint4 pkt = make_uint4(v_bits, tag, id_u, tag);
    const size_t own_idx = slot_off + static_cast<size_t>(rk) * kTop1MaxRows + idx;
    ll_st_vol_u4(a.buf_p0 + own_idx, pkt);
    ll_st_vol_u4(a.buf_p1 + own_idx, pkt);
    ll_st_vol_u4(a.buf_p2 + own_idx, pkt);
  }
  __threadfence_system();

  const int32_t total_cands = 4 * a.top_k;
  for (int32_t row = warp; row < a.num_rows; row += 8) {
    for (int32_t i = lane; i < total_cands; i += 32) {
      const int32_t r = i / a.top_k;
      const int32_t j = i - r * a.top_k;
      const int32_t flat = row * a.top_k + j;
      float v = kNegInf;
      int32_t id = 0x7fffffff;
      if (r == rk) {
        v = __ldg(a.local_vals + flat);
        id = __ldg(a.local_ids + flat);
      } else {
        const uint2 pk = ll_poll_top1_peer(
            a.buf_self + slot_off + static_cast<size_t>(r) * kTop1MaxRows + flat,
            tag);
        v = __uint_as_float(pk.x);
        id = static_cast<int32_t>(pk.y);
      }
      if (isnan(v)) v = kNegInf;
      s_val[warp][i] = v;
      s_id[warp][i] = id;
    }
    __syncwarp();

    for (int32_t p = 0; p < a.top_k; ++p) {
      float bv = kNegInf;
      int32_t bi = 0x7fffffff;
      int32_t bp = -1;
      for (int32_t i = lane; i < total_cands; i += 32) {
        const float v = s_val[warp][i];
        const int32_t id = s_id[warp][i];
        if (v > bv || (v == bv && id < bi)) {
          bv = v;
          bi = id;
          bp = i;
        }
      }
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
        const int32_t op = __shfl_xor_sync(0xffffffffu, bp, mask);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
          bp = op;
        }
      }
      if (lane == 0) {
        a.out_vals[static_cast<size_t>(row) * a.top_k + p] = bv;
        a.out_ids[static_cast<size_t>(row) * a.top_k + p] = bi;
        if (bp >= 0) s_val[warp][bp] = kNegInf;
      }
      __syncwarp();
    }
  }

  __syncthreads();
  if (tid == 0) {
    ll_st_vol_u32(a.seq_ptr, tag);
  }
}


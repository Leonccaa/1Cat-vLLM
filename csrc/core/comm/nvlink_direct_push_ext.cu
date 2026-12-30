// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L1 DirectPush Extensions: QKV Recv+Split+RMSNorm &
// 384x2 H=6144 Push/RecvOnly AR+Residual+RMSNorm (FP16-in & FP32-in + zero).
// STRICT HYGIENE: Portable csrc/core/ (zero arch-specific MMA PTX), lmem == 0.

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

static __device__ __forceinline__ uint4 norm_scale_u4_nobias(uint4 x_u4,
                                                             uint4 w_u4,
                                                             float inv_rms) {
  const float2 x0 = __half22float2(u32_to_half2(x_u4.x));
  const float2 x1 = __half22float2(u32_to_half2(x_u4.y));
  const float2 x2 = __half22float2(u32_to_half2(x_u4.z));
  const float2 x3 = __half22float2(u32_to_half2(x_u4.w));
  const float2 w0 = __half22float2(u32_to_half2(w_u4.x));
  const float2 w1 = __half22float2(u32_to_half2(w_u4.y));
  const float2 w2 = __half22float2(u32_to_half2(w_u4.z));
  const float2 w3 = __half22float2(u32_to_half2(w_u4.w));
  return pack_f8_to_u4(
      x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y, x1.x * inv_rms * w1.x,
      x1.y * inv_rms * w1.y, x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y,
      x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y);
}

// 1-stage recv-only DirectPush reduce + fused q_a RMSNorm (0..2048) +
// kv_raw split (2048..2624) for 4-GPU NVLink P2P.
template <int THREADS, uint32_t SENT2 = 0x7F7F7F7Fu>
__global__ __launch_bounds__(THREADS, 2)
void p2p_1stage_qkv_recv_split_rmsnorm_v2_kernel(
    const P2PDevTable* __restrict__ tbl,
    const __half* __restrict__ local_in,
    const __half* __restrict__ q_norm_weight,
    __half* __restrict__ out_q_latent,
    __half* __restrict__ out_kv_raw,
    float eps, int num_tokens, int q_lora_rank, int kv_dim, int self) {
  static_assert(SENT2 == 0x7F7F7F7Fu,
                "DirectPush mailbox uses 0x7F7F7F7Fu sentinel");
  (void)num_tokens;
  __shared__ float warp_sums[32];
  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int tid = static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(blockIdx.x);
  const int vec_q = q_lora_rank >> 3;  // 256
  const int vec_kv = kv_dim >> 3;      // 72
  const int vec_n = vec_q + vec_kv;    // 328
  const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_n);

  uint4* const self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  const int p1 = (self + 1) & 3;
  const int p2 = (self + 2) & 3;
  const int p3 = (self + 3) & 3;
  const uint4* in_v = reinterpret_cast<const uint4*>(local_in) + row_u4;
  const uint4* qw_v = reinterpret_cast<const uint4*>(q_norm_weight);
  uint4* kv_v = reinterpret_cast<uint4*>(out_kv_raw) +
                static_cast<size_t>(tok) * static_cast<size_t>(vec_kv);
  uint4* ql_v = reinterpret_cast<uint4*>(out_q_latent) +
                static_cast<size_t>(tok) * static_cast<size_t>(vec_q);

  constexpr int ITERS = (328 + THREADS - 1) / THREADS;
  uint4 out_h[ITERS];
  uint4 vw[ITERS];
  float sum_sq = 0.0f;

#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int c = tid + it * THREADS;
    if (c < vec_n) {
      const uint4 own_esc = in_v[c];
      if (c < vec_q) vw[it] = __ldg(qw_v + c);
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_recv_reduce_and_reset_u4<4>(tbl, self_rx, p1, p2, p3, row_u4, c,
                                      own_esc, a0, a1, a2, a3, a4, a5, a6, a7);
      out_h[it] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      if (c < vec_q) {
        sum_sq += sum_sq_u4(out_h[it]);
      } else {
        kv_v[c - vec_q] = out_h[it];
      }
    }
  }

  const float tot = fast_block_reduce_sum(sum_sq, warp_sums);
  p2p_commit_push_gen_post_barrier(tbl, gen);

  const float inv_rms = rsqrtf(tot / static_cast<float>(q_lora_rank) + eps);
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int c = tid + it * THREADS;
    if (c < vec_q) {
      ql_v[c] = norm_scale_u4_nobias(out_h[it], vw[it], inv_rms);
    }
  }
}

static __device__ __forceinline__ uint4 norm_scale_f8_w_u4(
    float2 x0, float2 x1, float2 x2, float2 x3, uint4 w_u4, float inv_rms) {
  const float2 w0 = __half22float2(u32_to_half2(w_u4.x));
  const float2 w1 = __half22float2(u32_to_half2(w_u4.y));
  const float2 w2 = __half22float2(u32_to_half2(w_u4.z));
  const float2 w3 = __half22float2(u32_to_half2(w_u4.w));
  return pack_f8_to_u4(
      x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y, x1.x * inv_rms * w1.x,
      x1.y * inv_rms * w1.y, x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y,
      x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y);
}

// Pipelined 384t x 2u4 1-stage DirectPush / RecvOnly AR + Residual Add +
// RMSNorm for H = 6144 on 4-GPU NVLink P2P (FP16-in, RecvOnly FP16-in, or
// MoE W2 FP32-in + optional zeroing).
template <bool SRC_F32, bool ZERO_SRC_F32 = false, bool RECV_ONLY = false>
__global__ __launch_bounds__(384, 2)
void p2p_push_rms_norm_384x2_h6144_kernel(
    const P2PDevTable* __restrict__ tbl,
    void* src_in,
    __half* hidden_out,
    __half* __restrict__ residual_inout,
    const __half* __restrict__ norm_weight,
    float eps, int num_tokens, int self) {
  static_assert(!ZERO_SRC_F32 || SRC_F32,
                "ZERO_SRC_F32 is only valid when SRC_F32 is true");
  static_assert(!RECV_ONLY || !SRC_F32,
                "RECV_ONLY is only valid when SRC_F32 is false");
  (void)num_tokens;
  constexpr int H = 6144;
  constexpr int VEC_H = 768;
  constexpr int THREADS = 384;
  constexpr int ITERS = 2;
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  __shared__ float warp_sums[32];

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int tid = static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(blockIdx.x);
  const size_t row_u4 = static_cast<size_t>(tok) * VEC_H;
  const int p1 = (self + 1) & 3;
  const int p2 = (self + 2) & 3;
  const int p3 = (self + 3) & 3;

  uint4* const self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  uint4* const res_v = reinterpret_cast<uint4*>(residual_inout) + row_u4;
  const uint4* const w_v = reinterpret_cast<const uint4*>(norm_weight);

  uint4 out_h[ITERS];
  float2 fx0[ITERS], fx1[ITERS], fx2[ITERS], fx3[ITERS];
  uint4 vw[ITERS];
  float sum_sq = 0.0f;

  if constexpr (RECV_ONLY) {
    const uint4* const src_v = reinterpret_cast<const uint4*>(src_in) + row_u4;
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
      const int c = tid + j * THREADS;
      const uint4 own_j = src_v[c];
      const uint4 vr_j = res_v[c];
      vw[j] = __ldg(w_v + c);
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_recv_reduce_and_reset_u4<4>(tbl, self_rx, p1, p2, p3, row_u4, c,
                                      own_j, a0, a1, a2, a3, a4, a5, a6, a7);
      add_u4_to_f8(vr_j, a0, a1, a2, a3, a4, a5, a6, a7);
      const uint4 oh = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      res_v[c] = oh;
      fx0[j] = __half22float2(u32_to_half2(oh.x));
      fx1[j] = __half22float2(u32_to_half2(oh.y));
      fx2[j] = __half22float2(u32_to_half2(oh.z));
      fx3[j] = __half22float2(u32_to_half2(oh.w));
      sum_sq += fx0[j].x * fx0[j].x + fx0[j].y * fx0[j].y +
                fx1[j].x * fx1[j].x + fx1[j].y * fx1[j].y +
                fx2[j].x * fx2[j].x + fx2[j].y * fx2[j].y +
                fx3[j].x * fx3[j].x + fx3[j].y * fx3[j].y;
    }
  } else {
    uint4* const tx1 = static_cast<uint4*>(tbl->push_buf[slot][p1]) +
                       static_cast<size_t>(self) * kChanStrideU4 + row_u4;
    uint4* const tx2 = static_cast<uint4*>(tbl->push_buf[slot][p2]) +
                       static_cast<size_t>(self) * kChanStrideU4 + row_u4;
    uint4* const tx3 = static_cast<uint4*>(tbl->push_buf[slot][p3]) +
                       static_cast<size_t>(self) * kChanStrideU4 + row_u4;
    uint4 own[ITERS];
    uint4 vr[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
      const int c = tid + j * THREADS;
      if constexpr (SRC_F32) {
        float4* const f4 = reinterpret_cast<float4*>(src_in) + (row_u4 + c) * 2u;
        const float4 lo = ZERO_SRC_F32 ? f4[0] : __ldg(f4);
        const float4 hi = ZERO_SRC_F32 ? f4[1] : __ldg(f4 + 1u);
        if constexpr (ZERO_SRC_F32) {
          const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          f4[0] = z;
          f4[1] = z;
        }
        own[j] = push_escape_sentinel_u4(
            pack_f8_to_u4(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w));
      } else {
        own[j] = push_escape_sentinel_u4(
            reinterpret_cast<const uint4*>(src_in)[row_u4 + c]);
      }
      st_volatile_v4_u32(tx1 + c, own[j]);
      st_volatile_v4_u32(tx2 + c, own[j]);
      st_volatile_v4_u32(tx3 + c, own[j]);
    }
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
      const int c = tid + j * THREADS;
      vr[j] = res_v[c];
      vw[j] = __ldg(w_v + c);
    }
#pragma unroll
    for (int j = 0; j < ITERS; ++j) {
      const int c = tid + j * THREADS;
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_recv_reduce_and_reset_u4<4>(tbl, self_rx, p1, p2, p3, row_u4, c,
                                      own[j], a0, a1, a2, a3, a4, a5, a6, a7);
      add_u4_to_f8(vr[j], a0, a1, a2, a3, a4, a5, a6, a7);
      out_h[j] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      res_v[c] = out_h[j];
      sum_sq += sum_sq_u4(out_h[j]);
    }
  }

  const float tot = fast_block_reduce_sum(sum_sq, warp_sums);
  p2p_commit_push_gen_post_barrier(tbl, gen);

  const float inv_rms = rsqrtf(tot / static_cast<float>(H) + eps);
  uint4* const h_out = reinterpret_cast<uint4*>(hidden_out) + row_u4;
#pragma unroll
  for (int j = 0; j < ITERS; ++j) {
    if constexpr (RECV_ONLY) {
      h_out[tid + j * THREADS] =
          norm_scale_f8_w_u4(fx0[j], fx1[j], fx2[j], fx3[j], vw[j], inv_rms);
    } else {
      h_out[tid + j * THREADS] = norm_scale_u4_nobias(out_h[j], vw[j], inv_rms);
    }
  }
}

}  // namespace

OnecatStatus launch_p2p_push_rms_norm_256x3_h6144_fp16(
    const P2PDevTable* tbl, __half* hidden_inout, __half* residual_inout,
    const __half* norm_weight, float eps, int32_t num_tokens, int self,
    bool recv_only, cudaStream_t cu_stream) {
  if (recv_only) {
    p2p_push_rms_norm_384x2_h6144_kernel<false, false, true>
        <<<static_cast<unsigned>(num_tokens), 384u, 0, cu_stream>>>(
            tbl, hidden_inout, hidden_inout, residual_inout, norm_weight, eps,
            num_tokens, self);
  } else {
    p2p_push_rms_norm_384x2_h6144_kernel<false, false, false>
        <<<static_cast<unsigned>(num_tokens), 384u, 0, cu_stream>>>(
            tbl, hidden_inout, hidden_inout, residual_inout, norm_weight, eps,
            num_tokens, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_direct_push_ext_module(int world_size) {
  if (world_size != 4) return;
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(
      &attr, p2p_1stage_qkv_recv_split_rmsnorm_v2_kernel<352, 0x7F7F7F7Fu>);
  (void)cudaFuncGetAttributes(
      &attr, p2p_push_rms_norm_384x2_h6144_kernel<false, false, false>);
  (void)cudaFuncGetAttributes(
      &attr, p2p_push_rms_norm_384x2_h6144_kernel<false, false, true>);
  (void)cudaFuncGetAttributes(
      &attr, p2p_push_rms_norm_384x2_h6144_kernel<true, false, false>);
  (void)cudaFuncGetAttributes(
      &attr, p2p_push_rms_norm_384x2_h6144_kernel<true, true, false>);
}

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_1stage_qkv_recv_split_rmsnorm_fp16(
    OnecatComm comm, const OnecatCommQkvRecvSplitRmsNormDesc* desc,
    OnecatStream stream) {
  if (!comm || !desc || desc->num_tokens < 0 || desc->q_lora_rank <= 0 ||
      desc->kv_dim <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_qkv_recv_split_rmsnorm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (!desc->local_in_fp16 || !desc->q_norm_weight_fp16 ||
      !desc->out_q_latent_fp16 || !desc->out_kv_raw_fp16) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_qkv_recv_split_rmsnorm_fp16: null data pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->has_nvlink_p2p) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const uintptr_t ptr_bits =
      reinterpret_cast<uintptr_t>(desc->local_in_fp16) |
      reinterpret_cast<uintptr_t>(desc->q_norm_weight_fp16) |
      reinterpret_cast<uintptr_t>(desc->out_q_latent_fp16) |
      reinterpret_cast<uintptr_t>(desc->out_kv_raw_fp16);
  const size_t total_elems =
      static_cast<size_t>(desc->num_tokens) *
      static_cast<size_t>(desc->q_lora_rank + desc->kv_dim);
  if (W != 4 || desc->q_lora_rank != 2048 || desc->kv_dim != 576 ||
      desc->num_tokens > 32 || total_elems > onecat::comm::kPushMaxElems ||
      (ptr_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];

  onecat::comm::p2p_1stage_qkv_recv_split_rmsnorm_v2_kernel<352, 0x7F7F7F7Fu>
      <<<static_cast<unsigned>(desc->num_tokens), 352u, 0, cu_stream>>>(
          tbl, static_cast<const __half*>(desc->local_in_fp16),
          static_cast<const __half*>(desc->q_norm_weight_fp16),
          static_cast<__half*>(desc->out_q_latent_fp16),
          static_cast<__half*>(desc->out_kv_raw_fp16), desc->eps,
          desc->num_tokens, desc->q_lora_rank, desc->kv_dim, comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_comm_1stage_push_rms_norm_f32_in(
    OnecatComm comm, const OnecatCommPushRmsNormF32Desc* desc,
    OnecatStream stream) {
  if (!comm || !desc || desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_rms_norm_f32_in: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (!desc->src_f32 || !desc->hidden_out_fp16 || !desc->residual_inout_fp16 ||
      !desc->norm_weight_fp16) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_rms_norm_f32_in: null data pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->has_nvlink_p2p) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const uintptr_t ptr_bits =
      reinterpret_cast<uintptr_t>(desc->src_f32) |
      reinterpret_cast<uintptr_t>(desc->hidden_out_fp16) |
      reinterpret_cast<uintptr_t>(desc->residual_inout_fp16) |
      reinterpret_cast<uintptr_t>(desc->norm_weight_fp16);
  const size_t total_elems =
      static_cast<size_t>(desc->num_tokens) *
      static_cast<size_t>(desc->hidden_size);
  if (W != 4 || desc->hidden_size != 6144 || desc->num_tokens > 32 ||
      total_elems > onecat::comm::kPushMaxElems || (ptr_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];

  if (desc->zero_src_f32) {
    onecat::comm::p2p_push_rms_norm_384x2_h6144_kernel<true, true, false>
        <<<static_cast<unsigned>(desc->num_tokens), 384u, 0, cu_stream>>>(
            tbl, desc->src_f32, static_cast<__half*>(desc->hidden_out_fp16),
            static_cast<__half*>(desc->residual_inout_fp16),
            static_cast<const __half*>(desc->norm_weight_fp16), desc->eps,
            desc->num_tokens, comm->rank);
  } else {
    onecat::comm::p2p_push_rms_norm_384x2_h6144_kernel<true, false, false>
        <<<static_cast<unsigned>(desc->num_tokens), 384u, 0, cu_stream>>>(
            tbl, desc->src_f32, static_cast<__half*>(desc->hidden_out_fp16),
            static_cast<__half*>(desc->residual_inout_fp16),
            static_cast<const __half*>(desc->norm_weight_fp16), desc->eps,
            desc->num_tokens, comm->rank);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // extern "C"

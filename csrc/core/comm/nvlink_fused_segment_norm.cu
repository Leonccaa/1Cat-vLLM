// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L1 Fused NVLink P2P & PCIe/NCCL-Compatible Segment
// AllReduce + Gated Residual Add + Modulated RMSNorm (SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 96 regs, 100% AOT
// sm_70. Full PCIe P2P / host-mapped / NCCL / single-GPU compatibility.
#include "comm/nvlink_comm_common.cuh"

#include <algorithm>
#include <cstdint>

namespace onecat::comm {

namespace {

__device__ __forceinline__ uint32_t seg_norm_mod_h2(uint32_t x_u, uint32_t w_u,
                                                    uint32_t sh_u,
                                                    uint32_t sc_u,
                                                    float inv_rms,
                                                    bool has_mod) {
  const float2 xf = __half22float2(u32_to_half2(x_u));
  const float2 wf = __half22float2(u32_to_half2(w_u));
  float v0 = xf.x * inv_rms * wf.x;
  float v1 = xf.y * inv_rms * wf.y;
  if (has_mod) {
    const float2 sh = __half22float2(u32_to_half2(sh_u));
    const float2 sc = __half22float2(u32_to_half2(sc_u));
    v0 = fmaf(v0, 1.0f + sc.x, sh.x);
    v1 = fmaf(v1, 1.0f + sc.y, sh.y);
  }
  return half2_to_u32(__float22half2_rn(make_float2(v0, v1)));
}

__device__ __forceinline__ uint4 seg_norm_mod_u4(uint4 x, uint4 w, uint4 sh,
                                                 uint4 sc, float inv_rms,
                                                 bool has_mod) {
  return make_uint4(seg_norm_mod_h2(x.x, w.x, sh.x, sc.x, inv_rms, has_mod),
                    seg_norm_mod_h2(x.y, w.y, sh.y, sc.y, inv_rms, has_mod),
                    seg_norm_mod_h2(x.z, w.z, sh.z, sc.z, inv_rms, has_mod),
                    seg_norm_mod_h2(x.w, w.w, sh.w, sc.w, inv_rms, has_mod));
}

__device__ __forceinline__ uint4 seg_gated_res_add_f8(
    uint4 res_u4, uint4 gate_u4, bool has_gate, float a0, float a1, float a2,
    float a3, float a4, float a5, float a6, float a7) {
  const float2 r0 = __half22float2(u32_to_half2(res_u4.x));
  const float2 r1 = __half22float2(u32_to_half2(res_u4.y));
  const float2 r2 = __half22float2(u32_to_half2(res_u4.z));
  const float2 r3 = __half22float2(u32_to_half2(res_u4.w));
  if (has_gate) {
    const float2 g0 = __half22float2(u32_to_half2(gate_u4.x));
    const float2 g1 = __half22float2(u32_to_half2(gate_u4.y));
    const float2 g2 = __half22float2(u32_to_half2(gate_u4.z));
    const float2 g3 = __half22float2(u32_to_half2(gate_u4.w));
    return pack_f8_to_u4(fmaf(g0.x, a0, r0.x), fmaf(g0.y, a1, r0.y),
                         fmaf(g1.x, a2, r1.x), fmaf(g1.y, a3, r1.y),
                         fmaf(g2.x, a4, r2.x), fmaf(g2.y, a5, r2.y),
                         fmaf(g3.x, a6, r3.x), fmaf(g3.y, a7, r3.y));
  }
  return pack_f8_to_u4(r0.x + a0, r0.y + a1, r1.x + a2, r1.y + a3, r2.x + a4,
                       r2.y + a5, r3.x + a6, r3.y + a7);
}

// ============================================================================
// 1. NVLink Full-Mesh P2P Fused Sequence-Parallel Kernel:
//    PUSH RS -> Symmetric FP32 Reduce -> Gated Segment Residual Add ->
//    Optional Modulated Segment RMSNorm -> PUSH AG (supports arbitrary M!).
//    384 threads (12 warps) keeps H <= 6144 (incl. H3 DiT H=5376) in 2 uint4
//    registers/thread with zero HBM re-reads, <= 80 regs, lmem == 0B.
// ============================================================================
template <int WORLD_SIZE, bool HAS_NORM>
__global__
__launch_bounds__(384, 1) void p2p_push_rs_segment_add_rms_ag_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout, const __half* __restrict__ gate,
    const __half* __restrict__ norm_weight,
    const __half* __restrict__ modulation, const int32_t* __restrict__ row_slots,
    int32_t num_tokens, int32_t hidden_size, int32_t prefix, float eps,
    int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4,
                "NVLink SP segment fused kernel supports WORLD_SIZE 2 or 4");
  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = hidden_size >> 3;
  const int total_tpr = (num_tokens + WORLD_SIZE - 1) / WORLD_SIZE;
  const int max_tpr_chunk = static_cast<int>(
      (kStageSlotBytes / sizeof(uint4)) /
      (static_cast<size_t>(WORLD_SIZE - 1) * static_cast<size_t>(vec_h)));

  uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout);
  uint4* res_v = reinterpret_cast<uint4*>(residual_inout);
  const bool has_gate = (gate != nullptr);
  const bool has_mod = HAS_NORM && (modulation != nullptr);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int push_rot =
      (WORLD_SIZE == 4) ? (static_cast<int>(blockIdx.x) % 3) : 0;

  uint32_t gen = ld_global_cv_u32(tbl->local_gen);
  const int num_chunks = (total_tpr + max_tpr_chunk - 1) / max_tpr_chunk;
  const int tpr_step = (num_chunks > 0)
                           ? ((total_tpr + num_chunks - 1) / num_chunks)
                           : max_tpr_chunk;
  // Loop-invariant per-peer shard stride: per-block barriers allow different
  // CTAs to overlap adjacent slots across the final partial chunk, so every
  // chunk MUST use the fixed `tpr_step * vec_h` stride to keep CTA footprints
  // strictly disjoint in `stage_in` and `stage_out`.
  const size_t shard_u4 =
      static_cast<size_t>(tpr_step) * static_cast<size_t>(vec_h);

#pragma unroll 1
  for (int base_lrow = 0; base_lrow < total_tpr; base_lrow += tpr_step) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const int cur_tpr = ((total_tpr - base_lrow) < tpr_step)
                            ? (total_tpr - base_lrow)
                            : tpr_step;

    // Phase 1: Peer-staggered streaming PUSH of each peer's owned rows.
    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
      const size_t lrow_u4 =
          static_cast<size_t>(lrow) * static_cast<size_t>(vec_h);
      for (int s = 0; s < WORLD_SIZE - 1; ++s) {
        const int step =
            (WORLD_SIZE == 4) ? (((push_rot + s) % 3) + 1) : 1;
        const int peer = (self + step) & (WORLD_SIZE - 1);
        const int row_idx = peer * total_tpr + base_lrow + lrow;
        if (row_idx < num_tokens) {
          const int p_slot = (self < peer) ? self : (self - 1);
          const size_t src_row =
              static_cast<size_t>(row_idx) * static_cast<size_t>(vec_h);
          uint4* peer_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][peer]) +
                           static_cast<size_t>(p_slot) * shard_u4 + lrow_u4;
          for (int c = tid; c < vec_h; c += 384) {
            st_cs_v4_u32(peer_in + c, __ldcs(hidden_v + src_row + c));
          }
        }
      }
    }

    p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, WORLD_SIZE,
                                  gen);

    // Phase 2: Reduce own shard (symmetric FP32) + Gated Segment Add +
    // Optional Modulated Segment RMSNorm + Peer-staggered PUSH AG.
    const uint4* local_in =
        reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);

    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
      const int row_idx = self * total_tpr + base_lrow + lrow;
      if (row_idx >= num_tokens) continue;
      const size_t row_u4 =
          static_cast<size_t>(row_idx) * static_cast<size_t>(vec_h);
      const size_t lrow_u4 =
          static_cast<size_t>(lrow) * static_cast<size_t>(vec_h);
      const int32_t slot_id =
          row_slots ? row_slots[row_idx] : ((row_idx < prefix) ? 1 : 0);
      const size_t seg_u4 =
          static_cast<size_t>(slot_id) * 6u * static_cast<size_t>(vec_h);
      const uint4* gate_v =
          has_gate ? (reinterpret_cast<const uint4*>(gate) + seg_u4) : nullptr;

      uint4 reg_x0 = z4;
      uint4 reg_x1 = z4;
      float sum_sq = 0.0f;

      for (int c = tid, iter = 0; c < vec_h; c += 384, ++iter) {
        const uint4 v0 = __ldcs(hidden_v + row_u4 + c);
        float a0, a1, a2, a3, a4, a5, a6, a7;
        if constexpr (WORLD_SIZE == 2) {
          const uint4 v1 = ld_global_cv_v4_u32(local_in + lrow_u4 + c);
          unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
          add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
        } else {
          const int p1 = (self + 1) & 3;
          const int s1 = (p1 < self) ? p1 : (p1 - 1);
          const int p2 = (self + 2) & 3;
          const int s2 = (p2 < self) ? p2 : (p2 - 1);
          const int p3 = (self + 3) & 3;
          const int s3 = (p3 < self) ? p3 : (p3 - 1);
          const uint4 v1 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s1) * shard_u4 + lrow_u4 + c);
          const uint4 v2 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s2) * shard_u4 + lrow_u4 + c);
          const uint4 v3 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s3) * shard_u4 + lrow_u4 + c);
          reduce4_sym_fp16_u4(v0, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        const uint4 g_u4 = has_gate ? __ldg(gate_v + c) : z4;
        const uint4 out_h = seg_gated_res_add_f8(
            res_v[row_u4 + c], g_u4, has_gate, a0, a1, a2, a3, a4, a5, a6, a7);
        res_v[row_u4 + c] = out_h;
        if constexpr (HAS_NORM) {
          if (iter == 0) reg_x0 = out_h;
          if (iter == 1) reg_x1 = out_h;
          sum_sq += sum_sq_u4(out_h);
        } else {
          for (int s = 0; s < WORLD_SIZE - 1; ++s) {
            const int step =
                (WORLD_SIZE == 4) ? (((push_rot + s) % 3) + 1) : 1;
            const int peer = (self + step) & (WORLD_SIZE - 1);
            const int p_slot = (self < peer) ? self : (self - 1);
            uint4* peer_out =
                reinterpret_cast<uint4*>(tbl->stage_out[slot][peer]) +
                static_cast<size_t>(p_slot) * shard_u4 + lrow_u4;
            st_cs_v4_u32(peer_out + c, out_h);
          }
        }
      }

      if constexpr (HAS_NORM) {
        const float total_sum_sq = block_reduce_sum(sum_sq);
        const float inv_rms =
            rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);
        const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);
        const uint4* sh_v =
            has_mod ? (reinterpret_cast<const uint4*>(modulation) + seg_u4)
                    : nullptr;

        for (int c = tid, iter = 0; c < vec_h; c += 384, ++iter) {
          const uint4 x_u4 =
              (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : res_v[row_u4 + c]);
          const uint4 w_u4 = __ldg(weight_v + c);
          const uint4 sh_u4 = has_mod ? __ldg(sh_v + c) : z4;
          const uint4 sc_u4 = has_mod ? __ldg(sh_v + vec_h + c) : z4;
          const uint4 norm_u4 =
              seg_norm_mod_u4(x_u4, w_u4, sh_u4, sc_u4, inv_rms, has_mod);
          hidden_v[row_u4 + c] = norm_u4;
          for (int s = 0; s < WORLD_SIZE - 1; ++s) {
            const int step =
                (WORLD_SIZE == 4) ? (((push_rot + s) % 3) + 1) : 1;
            const int peer = (self + step) & (WORLD_SIZE - 1);
            const int p_slot = (self < peer) ? self : (self - 1);
            uint4* peer_out =
                reinterpret_cast<uint4*>(tbl->stage_out[slot][peer]) +
                static_cast<size_t>(p_slot) * shard_u4 + lrow_u4;
            st_cs_v4_u32(peer_out + c, norm_u4);
          }
        }
      }
    }

    p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self,
                                  WORLD_SIZE, gen);

    // Phase 3: Burst copy of remote peers' shards from local stage_out[slot]
    // into hidden_inout (HAS_NORM) or residual_inout (!HAS_NORM).
    const uint4* local_out =
        reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
    uint4* dst_base = HAS_NORM ? hidden_v : res_v;
    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
      const size_t lrow_u4 =
          static_cast<size_t>(lrow) * static_cast<size_t>(vec_h);
      for (int s = 1; s < WORLD_SIZE; ++s) {
        const int peer = (self + s) & (WORLD_SIZE - 1);
        const int row_idx = peer * total_tpr + base_lrow + lrow;
        if (row_idx < num_tokens) {
          const int p_slot = (peer < self) ? peer : (peer - 1);
          const size_t dst_row =
              static_cast<size_t>(row_idx) * static_cast<size_t>(vec_h);
          const uint4* src_ptr =
              local_out + static_cast<size_t>(p_slot) * shard_u4 + lrow_u4;
          for (int c = tid; c < vec_h; c += 384) {
            st_cs_v4_u32(dst_base + dst_row + c,
                         ld_global_cv_v4_u32(src_ptr + c));
          }
        }
      }
    }
  }

  p2p_commit_generation(tbl, gen);
}

// ============================================================================
// 2. Local Fused Gated Segment Residual Add + Optional Modulated Segment RMSNorm
//    Used by PCIe P2P / Host-Mapped PCIe / NCCL fallback (after all_reduce),
//    single-GPU (`comm == NULL` or `world_size == 1`), and non-SP callers.
// ============================================================================
template <bool VEC16, bool HAS_NORM>
__global__ __launch_bounds__(384, 2) void local_segment_add_rms_fp16_kernel(
    __half* __restrict__ hidden_inout, __half* __restrict__ residual_inout,
    const __half* __restrict__ gate, const __half* __restrict__ norm_weight,
    const __half* __restrict__ modulation, const int32_t* __restrict__ row_slots,
    int32_t hidden_size, int32_t prefix, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t seg_off =
      static_cast<int64_t>(row_slots ? row_slots[row]
                                     : ((row < prefix) ? 1 : 0)) *
      6 * hidden_size;
  const bool has_gate = (gate != nullptr);
  const bool has_mod = HAS_NORM && (modulation != nullptr);

  if constexpr (VEC16) {
    const int vec_h = hidden_size >> 3;
    const size_t row_u4 =
        static_cast<size_t>(row) * static_cast<size_t>(vec_h);
    uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout) + row_u4;
    uint4* res_v = reinterpret_cast<uint4*>(residual_inout) + row_u4;
    const uint4* gate_v =
        has_gate ? reinterpret_cast<const uint4*>(gate + seg_off) : nullptr;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 reg_x0 = z4;
    uint4 reg_x1 = z4;
    float sum_sq = 0.0f;

    for (int c = tid, iter = 0; c < vec_h; c += 384, ++iter) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      unpack_u4_to_f8(hidden_v[c], a0, a1, a2, a3, a4, a5, a6, a7);
      const uint4 g_u4 = has_gate ? __ldg(gate_v + c) : z4;
      const uint4 out_h = seg_gated_res_add_f8(
          res_v[c], g_u4, has_gate, a0, a1, a2, a3, a4, a5, a6, a7);
      res_v[c] = out_h;
      if constexpr (HAS_NORM) {
        if (iter == 0) reg_x0 = out_h;
        if (iter == 1) reg_x1 = out_h;
        sum_sq += sum_sq_u4(out_h);
      }
    }

    if constexpr (HAS_NORM) {
      const float total_sum_sq = block_reduce_sum(sum_sq);
      const float inv_rms =
          rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);
      const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);
      const __half* mod_row = has_mod ? (modulation + seg_off) : nullptr;
      const uint4* sh_v =
          has_mod ? reinterpret_cast<const uint4*>(mod_row) : nullptr;
      const uint4* sc_v =
          has_mod ? reinterpret_cast<const uint4*>(mod_row + hidden_size)
                  : nullptr;
      for (int c = tid, iter = 0; c < vec_h; c += 384, ++iter) {
        const uint4 x_u4 =
            (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : res_v[c]);
        const uint4 w_u4 = __ldg(weight_v + c);
        const uint4 sh_u4 = has_mod ? __ldg(sh_v + c) : z4;
        const uint4 sc_u4 = has_mod ? __ldg(sc_v + c) : z4;
        hidden_v[c] =
            seg_norm_mod_u4(x_u4, w_u4, sh_u4, sc_u4, inv_rms, has_mod);
      }
    }
  } else {
    const size_t row_off =
        static_cast<size_t>(row) * static_cast<size_t>(hidden_size);
    __half* h_row = hidden_inout + row_off;
    __half* r_row = residual_inout + row_off;
    const __half* g_row = has_gate ? (gate + seg_off) : nullptr;
    float sum_sq = 0.0f;
    for (int d = tid; d < hidden_size; d += 384) {
      const float g = has_gate ? __half2float(__ldg(g_row + d)) : 1.0f;
      const float v =
          fmaf(g, __half2float(h_row[d]), __half2float(r_row[d]));
      const __half hv = __float2half_rn(v);
      r_row[d] = hv;
      if constexpr (HAS_NORM) {
        const float fv = __half2float(hv);
        sum_sq += fv * fv;
      }
    }
    if constexpr (HAS_NORM) {
      const float total_sum_sq = block_reduce_sum(sum_sq);
      const float inv_rms =
          rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);
      const __half* m_row = has_mod ? (modulation + seg_off) : nullptr;
      for (int d = tid; d < hidden_size; d += 384) {
        float v = __half2float(r_row[d]) * inv_rms *
                  __half2float(__ldg(norm_weight + d));
        if (has_mod) {
          v = fmaf(v, 1.0f + __half2float(__ldg(m_row + d + hidden_size)),
                   __half2float(__ldg(m_row + d)));
        }
        h_row[d] = __float2half_rn(v);
      }
    }
  }
}

OnecatStatus launch_local_segment_add_rms(int32_t device_id,
                                          const OnecatCommSegmentRmsDesc* desc,
                                          OnecatStream stream) {
  detail::ScopedDevice sd(device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  const bool has_norm = (desc->norm_weight != nullptr);
  const uintptr_t ptr_bits =
      reinterpret_cast<uintptr_t>(desc->hidden_inout) |
      reinterpret_cast<uintptr_t>(desc->residual_inout) |
      reinterpret_cast<uintptr_t>(desc->gate) |
      reinterpret_cast<uintptr_t>(desc->norm_weight) |
      reinterpret_cast<uintptr_t>(desc->modulation);
  const bool can_vec16 =
      ((desc->hidden_size & 7) == 0) && ((ptr_bits & 15u) == 0u);
  const unsigned int grid = static_cast<unsigned int>(desc->num_tokens);

  if (can_vec16) {
    if (has_norm) {
      local_segment_add_rms_fp16_kernel<true, true><<<grid, 384, 0, cu_stream>>>(
          static_cast<__half*>(desc->hidden_inout),
          static_cast<__half*>(desc->residual_inout),
          static_cast<const __half*>(desc->gate),
          static_cast<const __half*>(desc->norm_weight),
          static_cast<const __half*>(desc->modulation), desc->row_slots,
          desc->hidden_size, desc->prefix, desc->eps);
    } else {
      local_segment_add_rms_fp16_kernel<true, false>
          <<<grid, 384, 0, cu_stream>>>(
              static_cast<__half*>(desc->hidden_inout),
              static_cast<__half*>(desc->residual_inout),
              static_cast<const __half*>(desc->gate), nullptr, nullptr,
              desc->row_slots, desc->hidden_size, desc->prefix, desc->eps);
    }
  } else {
    if (has_norm) {
      local_segment_add_rms_fp16_kernel<false, true>
          <<<grid, 384, 0, cu_stream>>>(
              static_cast<__half*>(desc->hidden_inout),
              static_cast<__half*>(desc->residual_inout),
              static_cast<const __half*>(desc->gate),
              static_cast<const __half*>(desc->norm_weight),
              static_cast<const __half*>(desc->modulation), desc->row_slots,
              desc->hidden_size, desc->prefix, desc->eps);
    } else {
      local_segment_add_rms_fp16_kernel<false, false>
          <<<grid, 384, 0, cu_stream>>>(
              static_cast<__half*>(desc->hidden_inout),
              static_cast<__half*>(desc->residual_inout),
              static_cast<const __half*>(desc->gate), nullptr, nullptr,
              desc->row_slots, desc->hidden_size, desc->prefix, desc->eps);
    }
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_all_reduce_segment_rms_fp16(
    OnecatComm comm, const OnecatCommSegmentRmsDesc* desc,
    OnecatStream stream) {
  if (!desc || !desc->hidden_inout || !desc->residual_inout ||
      desc->num_tokens < 0 || desc->hidden_size <= 0 || desc->prefix < 0 ||
      desc->prefix > desc->num_tokens ||
      (desc->norm_weight != nullptr && !(desc->eps > 0.0f))) {
    onecat::detail::set_last_error(
        "onecat_comm_all_reduce_segment_rms_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }

  // Single-GPU path (comm == NULL or world_size == 1): 1-pass local fused op.
  if (!comm || comm->world_size <= 1) {
    const int32_t dev_id =
        comm ? comm->device_id : onecat::detail::unwrap_stream_device(stream);
    return onecat::comm::launch_local_segment_add_rms(dev_id, desc, stream);
  }

  const bool has_norm = (desc->norm_weight != nullptr);
  const uintptr_t ptr_bits =
      reinterpret_cast<uintptr_t>(desc->hidden_inout) |
      reinterpret_cast<uintptr_t>(desc->residual_inout) |
      reinterpret_cast<uintptr_t>(desc->gate) |
      reinterpret_cast<uintptr_t>(desc->norm_weight) |
      reinterpret_cast<uintptr_t>(desc->modulation);
  const bool can_vec16 =
      ((desc->hidden_size & 7) == 0) && ((ptr_bits & 15u) == 0u);

  // Fast Path: Verified Full-Mesh NVLink P2P (TP2/TP4, SP residual allowed).
  // PCIe P2P (`has_nvlink_p2p == false`), host-mapped PCIe, and NCCL skip this
  // branch cleanly and use the exact fallback below.
  if (comm->has_nvlink_p2p &&
      comm->backend == onecat::comm::CommBackend::LOCAL_P2P &&
      comm->p2p_group && comm->p2p_group->all_p2p &&
      (comm->world_size == 2 || comm->world_size == 4) &&
      desc->sp_residual && can_vec16 && desc->hidden_size <= 8192) {
    auto& g = *comm->p2p_group;
    const int W = g.world_size;
    onecat::detail::ScopedDevice sd(comm->device_id);
    ONECAT_CUDA_CHECK(sd.err);
    cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
    int32_t stream_sms = 0;
    const OnecatStatus sms_st = onecat::comm::query_onecat_stream_sm_count(
        comm->device_id, stream, &stream_sms);
    if (sms_st != ONECAT_OK) return sms_st;

    const int32_t total_tpr = (desc->num_tokens + W - 1) / W;
    const int32_t max_blocks = std::min<int32_t>(
        std::min<int32_t>(onecat::comm::kMaxBarrierBlocks, 64), stream_sms);
    const int32_t blocks =
        std::max<int32_t>(1, std::min<int32_t>(total_tpr, max_blocks));
    const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
    const int self = comm->rank;

    if (W == 4) {
      if (has_norm) {
        onecat::comm::p2p_push_rs_segment_add_rms_ag_fp16_kernel<4, true>
            <<<blocks, 384, 0, cu_stream>>>(
                tbl, static_cast<__half*>(desc->hidden_inout),
                static_cast<__half*>(desc->residual_inout),
                static_cast<const __half*>(desc->gate),
                static_cast<const __half*>(desc->norm_weight),
                static_cast<const __half*>(desc->modulation), desc->row_slots,
                desc->num_tokens, desc->hidden_size, desc->prefix, desc->eps,
                self);
      } else {
        onecat::comm::p2p_push_rs_segment_add_rms_ag_fp16_kernel<4, false>
            <<<blocks, 384, 0, cu_stream>>>(
                tbl, static_cast<__half*>(desc->hidden_inout),
                static_cast<__half*>(desc->residual_inout),
                static_cast<const __half*>(desc->gate), nullptr, nullptr,
                desc->row_slots, desc->num_tokens, desc->hidden_size,
                desc->prefix, desc->eps, self);
      }
    } else {
      if (has_norm) {
        onecat::comm::p2p_push_rs_segment_add_rms_ag_fp16_kernel<2, true>
            <<<blocks, 384, 0, cu_stream>>>(
                tbl, static_cast<__half*>(desc->hidden_inout),
                static_cast<__half*>(desc->residual_inout),
                static_cast<const __half*>(desc->gate),
                static_cast<const __half*>(desc->norm_weight),
                static_cast<const __half*>(desc->modulation), desc->row_slots,
                desc->num_tokens, desc->hidden_size, desc->prefix, desc->eps,
                self);
      } else {
        onecat::comm::p2p_push_rs_segment_add_rms_ag_fp16_kernel<2, false>
            <<<blocks, 384, 0, cu_stream>>>(
                tbl, static_cast<__half*>(desc->hidden_inout),
                static_cast<__half*>(desc->residual_inout),
                static_cast<const __half*>(desc->gate), nullptr, nullptr,
                desc->row_slots, desc->num_tokens, desc->hidden_size,
                desc->prefix, desc->eps, self);
      }
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  // PCIe P2P / Host-Mapped PCIe / NCCL / Non-SP / Unaligned Fallback:
  // Exact transport-agnostic AllReduce + 1-pass local fused segment add+norm.
  const size_t total_elems = static_cast<size_t>(desc->num_tokens) *
                             static_cast<size_t>(desc->hidden_size);
  OnecatStatus st = onecat_comm_all_reduce(comm, desc->hidden_inout,
                                           desc->hidden_inout, total_elems,
                                           ONECAT_DTYPE_FP16, stream);
  if (st != ONECAT_OK) {
    return st;
  }
  return onecat::comm::launch_local_segment_add_rms(comm->device_id, desc,
                                                    stream);
}

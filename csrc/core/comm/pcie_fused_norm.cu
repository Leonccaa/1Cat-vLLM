// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — CUDA-Graph-Safe Shared-Host-RAM RS + Residual + RMSNorm + AG for Host-Mapped PCIe.
//
// Exploits shared pinned host memory on PCIE_HOST_MAPPED (TP4/TP8, M=16..128):
//   Phase 1: Write only non-owned (W-1)/W partial rows to own stage_in[slot][self]  (D2H = 0.75 B)
//   Phase 2: Reduce own 1/W rows from peers' stage_in + own HBM, write ONE copy of
//            reduced sum to own stage_out[slot][self], and run Residual+RMSNorm     (H2D = 0.75 B, D2H = 0.25 B)
//   Phase 3: Read peers' (W-1)/W reduced sums from peers' stage_out and run
//            Residual+RMSNorm locally in registers                                   (H2D = 0.75 B)
// Total PCIe traffic on TP4: 1.00 B D2H + 1.50 B H2D = 2.50 B (vs 4.00 B OneShot -> 2x less H2D!).
// Maintains bit-identical replicated residual_inout & hidden_inout on every rank, <= 16 CTAs
// (Green-Context safe), 100% CUDA-Graph capturable, and 0 B local memory spill (lmem == 0).
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

// Block-strided ownership: block `b` exclusively processes tokens `tok = b + k * gridDim.x`
// across all 3 phases, with rank `owner = k % WORLD_SIZE`. Because per-block p2p_block_barrier
// synchronizes block `b` strictly with peer block `b`, every read in Phase 2/3 is guaranteed
// to see Phase 1/2 writes from the exact same peer block `b`.
template <int WORLD_SIZE>
__global__ __launch_bounds__(512, 1) void p2p_host_rs_norm_ag_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout, const __half* __restrict__ norm_weight,
    float eps, bool gemma_style, int32_t num_tokens, int32_t hidden_size,
    int self) {
  static_assert(WORLD_SIZE == 4 || WORLD_SIZE == 8,
                "p2p_host_rs_norm_ag_fp16_kernel supports WORLD_SIZE 4 or 8");
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int vec_h = hidden_size >> 3;
  const float weight_bias = gemma_style ? 1.0f : 0.0f;
  const int G = static_cast<int>(gridDim.x);
  const int b = static_cast<int>(blockIdx.x);

  uint4* const hidden_v = reinterpret_cast<uint4*>(hidden_inout);
  uint4* const res_v = (residual_inout != nullptr)
                           ? reinterpret_cast<uint4*>(residual_inout)
                           : nullptr;
  const uint4* const weight_v = reinterpret_cast<const uint4*>(norm_weight);
  uint4* const self_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
  uint4* const self_out = reinterpret_cast<uint4*>(tbl->stage_out[slot][self]);

  // Phase 1: Write non-owned (W-1)/W partial rows to own pinned host stage_in[slot][self].
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    if ((k & (WORLD_SIZE - 1)) == self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_h);
    for (int i = static_cast<int>(threadIdx.x); i < vec_h; i += static_cast<int>(blockDim.x)) {
      st_cs_v4_u32(self_in + row_u4 + i, hidden_v[row_u4 + i]);
    }
  }

  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, WORLD_SIZE, gen);

  // Phase 2: Reduce own 1/W rows in symmetric FP32 order, fuse FP32 residual add before a single
  // FP16 rounding (100% bit-exact to p2p_allreduce_rms_norm_fp16_kernel), publish 1 copy of
  // `out_h` to own stage_out[slot][self], and finish RMSNorm in registers.
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    if ((k & (WORLD_SIZE - 1)) != self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_h);
    uint4* const h_row = hidden_v + row_u4;
    uint4* const r_row = (res_v != nullptr) ? (res_v + row_u4) : nullptr;
    uint4* const mid_row = (r_row != nullptr) ? r_row : h_row;

    uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_load_reduce_fp16_v4<WORLD_SIZE>(tbl->stage_in[slot], row_u4 + i, self,
                                          WORLD_SIZE, h_row[i], a0, a1, a2, a3,
                                          a4, a5, a6, a7);
      if (r_row != nullptr) {
        add_u4_to_f8(r_row[i], a0, a1, a2, a3, a4, a5, a6, a7);
      }
      const uint4 out_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      // Publish exact single-rounded post-residual FP16 once to shared host RAM for peers.
      st_cs_v4_u32(self_out + row_u4 + i, out_h);
      if (r_row != nullptr) {
        r_row[i] = out_h;
      } else if (iter >= 2) {
        h_row[i] = out_h;
      }
      if (iter == 0) reg_x0 = out_h;
      if (iter == 1) reg_x1 = out_h;
      sum_sq += sum_sq_u4(out_h);
    }

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      const uint4 x_u4 = (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : mid_row[i]);
      h_row[i] = norm_scale_u4(x_u4, __ldg(weight_v + i), inv_rms, weight_bias);
    }
  }

  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self, WORLD_SIZE, gen);

  // Phase 3: Read peers' single-rounded post-residual `out_h` from shared host stage_out,
  // mirror into local `residual_inout`, and finish RMSNorm in registers (zero residual HBM read!).
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    const int owner = k & (WORLD_SIZE - 1);
    if (owner == self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_h);
    const uint4* const owner_out = reinterpret_cast<const uint4*>(tbl->stage_out[slot][owner]);
    uint4* const h_row = hidden_v + row_u4;
    uint4* const r_row = (res_v != nullptr) ? (res_v + row_u4) : nullptr;
    uint4* const mid_row = (r_row != nullptr) ? r_row : h_row;

    uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      const uint4 out_h = ld_global_cv_v4_u32(owner_out + row_u4 + i);
      if (r_row != nullptr) {
        r_row[i] = out_h;
      } else if (iter >= 2) {
        h_row[i] = out_h;
      }
      if (iter == 0) reg_x0 = out_h;
      if (iter == 1) reg_x1 = out_h;
      sum_sq += sum_sq_u4(out_h);
    }

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      const uint4 x_u4 = (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : mid_row[i]);
      h_row[i] = norm_scale_u4(x_u4, __ldg(weight_v + i), inv_rms, weight_bias);
    }
  }

  p2p_commit_generation(tbl, gen);
}

inline int32_t choose_pcie_norm_threads(int32_t hidden_size) noexcept {
  const int32_t vec_h = hidden_size >> 3;
  if (vec_h <= 128) return 128;
  if (vec_h <= 256) return 256;
  return 512;
}

}  // namespace

OnecatStatus launch_pcie_host_rs_norm_ag_fp16(
    OnecatComm comm, void* hidden_inout, void* residual_inout,
    const void* norm_weight, float eps, bool gemma_style, int32_t num_tokens,
    int32_t hidden_size, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  if (W != 4 && W != 8) return ONECAT_ERR_UNSUPPORTED;

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t stream_sms = 0;
  const OnecatStatus sms_st =
      query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
  if (sms_st != ONECAT_OK) return sms_st;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;

  // Choose grid <= min(16, stream_sms) (Green-Context safe) with balanced per-rank ownership.
  const int32_t grid = std::max<int32_t>(
      1, std::min<int32_t>(std::min<int32_t>(16, stream_sms), num_tokens / W));
  const int32_t threads = choose_pcie_norm_threads(hidden_size);
  if (W == 4) {
    p2p_host_rs_norm_ag_fp16_kernel<4><<<grid, threads, 0, cu_stream>>>(
        tbl, static_cast<__half*>(hidden_inout), static_cast<__half*>(residual_inout),
        static_cast<const __half*>(norm_weight), eps, gemma_style, num_tokens,
        hidden_size, self);
  } else {
    p2p_host_rs_norm_ag_fp16_kernel<8><<<grid, threads, 0, cu_stream>>>(
        tbl, static_cast<__half*>(hidden_inout), static_cast<__half*>(residual_inout),
        static_cast<const __half*>(norm_weight), eps, gemma_style, num_tokens,
        hidden_size, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_pcie_norm_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_host_rs_norm_ag_fp16_kernel<4>);
  } else if (world_size == 8) {
    (void)cudaFuncGetAttributes(&attr, p2p_host_rs_norm_ag_fp16_kernel<8>);
  }
}

}  // namespace onecat::comm

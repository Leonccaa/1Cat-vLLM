// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 FP8-QPN8 Strided & o_proj DirectPush HMMA884 Kernels (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "comm/nvlink_comm_common.cuh"
#include "kernels/common/sm70_common.cuh"
#include "onecat/ops_gemm.h"

#include <cstdint>
#include <cstring>

namespace {

struct DirectPushMailboxPod {
  uint4* slot0[3];
  uint4* slot1[3];
  uint32_t* push_gen;
};

static __device__ __forceinline__ uint32_t dp_ld_acquire_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

static __device__ __forceinline__ void dp_st_vol_v4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ uint32_t dp_h2_u32(half2 h) {
  uint32_t u;
  memcpy(&u, &h, sizeof(u));
  return u;
}

template <uint16_t SENT>
static __device__ __forceinline__ uint16_t dp_esc_u16_t(uint16_t b) {
  return (b == SENT) ? onecat::comm::kPushEscape : b;
}

// Unified per-channel FP8-QPN8 HMMA884 DirectPush kernel:
// - TileCols in {8, 16} doubles/quadruples CTA count on 80 V100 SMs (e.g.
//   o_proj N=6144 -> 384 CTAs = 4.8 waves instead of 192 = 2.4 waves; qkv_a
//   N=2624 -> 328 CTAs = 4.1 waves instead of 164 = 2.05 waves).
// - In-warp quadpair shuffle reduction cuts SMEM 2x-4x for 6-10 CTAs/SM.
// - Interleaved A loads halve live A registers for RowTiles=2 (M=9..16).
// - Issues remote NVLink P2P-LL uint4 writes before local HBM store to overlap
//   TX initiation with local writeback; preserves exact sentinel escaping.
template <int TileCols, int SplitK, int RowTiles, bool Unroll2, int MinBlocks,
          uint16_t SENT = onecat::comm::kPushSentinel>
__global__
__launch_bounds__(TileCols * SplitK, MinBlocks)
void fp8_qpn8_perch_strided_dp_opt_kernel(
    const uint4* __restrict__ qpn8_codes,
    const float* __restrict__ w_scales,
    const half* __restrict__ input,
    half* __restrict__ local_out,
    int m, int n, int k, int lda, int col_off,
    DirectPushMailboxPod mb) {
  static_assert(TileCols == 8 || TileCols == 16);
  static_assert(RowTiles == 1 || RowTiles == 2);
  constexpr int kThreads = TileCols * SplitK;
  static_assert((kThreads & 31) == 0);
  constexpr int kWarps = kThreads / 32;
  constexpr int kSlicesPerWarp = 32 / TileCols;
  constexpr int kQuadsPerTile = TileCols / 8;
  constexpr int kRowCols = RowTiles * 8 * TileCols;

  __shared__ float partials[kWarps][kRowCols];
  __shared__ uint32_t s_slot;
  if (threadIdx.x == 0) {
    s_slot = (dp_ld_acquire_u32(mb.push_gen) + 1u) & 1u;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int qp = (lane >> 2) & 3;
  const int slice_in_warp = qp / kQuadsPerTile;
  const int k_slice = warp_id * kSlicesPerWarp + slice_in_warp;

  const int out_tile = static_cast<int>(blockIdx.x);
  const int global_col0 = out_tile * TileCols;
  const int qpn_tile = global_col0 >> 5;
  const int sub_tile = out_tile & (kSlicesPerWarp - 1);
  const int mapped_lane =
      (lane & 19) |
      (((qp & (kQuadsPerTile - 1)) + sub_tile * kQuadsPerTile) << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int groups_k16 = k >> 4;
  const uint4* w_ptr =
      qpn8_codes + (static_cast<size_t>(qpn_tile) * groups_k16 + k_slice) * 32u +
      mapped_lane;
  const bool ok0 = (local_row < m);
  const bool ok1 = (RowTiles == 2) && ((8 + local_row) < m);
  const half* a_ptr0 =
      ok0 ? (input + static_cast<size_t>(local_row) * lda + col_off +
             k_slice * 16)
          : input;
  const half* a_ptr1 =
      ok1 ? (input + static_cast<size_t>(8 + local_row) * lda + col_off +
             k_slice * 16)
          : input;

  onecat::sm70::MmaAcc8 total0, total1;
  total0.zero();
  total1.zero();

  constexpr int kWStep = SplitK * 32;
  constexpr int kAStep = SplitK * 16;

  auto step_body = [&](const uint4* wp, const half* ap0, const half* ap1) {
    const uint4 q16 = __ldcs(wp);
    half2 w0, w1, w2, w3;

    const uint4 a0_01 = ok0 ? __ldg(reinterpret_cast<const uint4*>(ap0))
                            : make_uint4(0u, 0u, 0u, 0u);
    uint4 a1_01 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (RowTiles == 2) {
      if (ok1) a1_01 = __ldg(reinterpret_cast<const uint4*>(ap1));
    }
    onecat::sm70::fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.x, q16.y), w0,
                                                 w1, w2, w3);
    const uint32_t b0 = dp_h2_u32(w0), b1 = dp_h2_u32(w1);
    const uint32_t b2 = dp_h2_u32(w2), b3 = dp_h2_u32(w3);
    total0.mma(a0_01.x, a0_01.y, b0, b1);
    total0.mma(a0_01.z, a0_01.w, b2, b3);
    if constexpr (RowTiles == 2) {
      total1.mma(a1_01.x, a1_01.y, b0, b1);
      total1.mma(a1_01.z, a1_01.w, b2, b3);
    }

    const uint4 a0_23 = ok0 ? __ldg(reinterpret_cast<const uint4*>(ap0 + 8))
                            : make_uint4(0u, 0u, 0u, 0u);
    uint4 a1_23 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (RowTiles == 2) {
      if (ok1) a1_23 = __ldg(reinterpret_cast<const uint4*>(ap1 + 8));
    }
    onecat::sm70::fp8x8_qpn8_to_half2x4_unscaled(make_uint2(q16.z, q16.w), w0,
                                                 w1, w2, w3);
    const uint32_t b4 = dp_h2_u32(w0), b5 = dp_h2_u32(w1);
    const uint32_t b6 = dp_h2_u32(w2), b7 = dp_h2_u32(w3);
    total0.mma(a0_23.x, a0_23.y, b4, b5);
    total0.mma(a0_23.z, a0_23.w, b6, b7);
    if constexpr (RowTiles == 2) {
      total1.mma(a1_23.x, a1_23.y, b4, b5);
      total1.mma(a1_23.z, a1_23.w, b6, b7);
    }
  };

  if constexpr (Unroll2) {
    int g = k_slice;
    for (; g + SplitK < groups_k16; g += SplitK * 2) {
      step_body(w_ptr, a_ptr0, a_ptr1);
      step_body(w_ptr + kWStep, a_ptr0 + kAStep, a_ptr1 + kAStep);
      w_ptr += 2 * kWStep;
      a_ptr0 += 2 * kAStep;
      a_ptr1 += 2 * kAStep;
    }
    if (g < groups_k16) {
      step_body(w_ptr, a_ptr0, a_ptr1);
    }
  } else {
    for (int g = k_slice; g < groups_k16; g += SplitK) {
      step_body(w_ptr, a_ptr0, a_ptr1);
      w_ptr += kWStep;
      a_ptr0 += kAStep;
      a_ptr1 += kAStep;
    }
  }

  auto shfl_red = [](onecat::sm70::MmaAcc8& a, int mask) {
    a.v0 += __shfl_xor_sync(0xffffffffu, a.v0, mask);
    a.v1 += __shfl_xor_sync(0xffffffffu, a.v1, mask);
    a.v2 += __shfl_xor_sync(0xffffffffu, a.v2, mask);
    a.v3 += __shfl_xor_sync(0xffffffffu, a.v3, mask);
    a.v4 += __shfl_xor_sync(0xffffffffu, a.v4, mask);
    a.v5 += __shfl_xor_sync(0xffffffffu, a.v5, mask);
    a.v6 += __shfl_xor_sync(0xffffffffu, a.v6, mask);
    a.v7 += __shfl_xor_sync(0xffffffffu, a.v7, mask);
  };
  shfl_red(total0, 8);
  if constexpr (RowTiles == 2) shfl_red(total1, 8);
  if constexpr (TileCols == 8) {
    shfl_red(total0, 4);
    if constexpr (RowTiles == 2) shfl_red(total1, 4);
  }

  if (slice_in_warp == 0) {
    auto store_tile = [&](const onecat::sm70::MmaAcc8& a, int row_off) {
      const int qp_col =
          (TileCols == 8) ? 0 : (((lane >> 2) & (kQuadsPerTile - 1)) * 8);
      const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c_base = qp_col + (((lane >> 1) & 1) << 1);
      float* dst = partials[warp_id];
      dst[(r_base + 0) * TileCols + c_base + 0] = a.v0;
      dst[(r_base + 0) * TileCols + c_base + 1] = a.v1;
      dst[(r_base + 2) * TileCols + c_base + 0] = a.v2;
      dst[(r_base + 2) * TileCols + c_base + 1] = a.v3;
      dst[(r_base + 0) * TileCols + c_base + 4] = a.v4;
      dst[(r_base + 0) * TileCols + c_base + 5] = a.v5;
      dst[(r_base + 2) * TileCols + c_base + 4] = a.v6;
      dst[(r_base + 2) * TileCols + c_base + 5] = a.v7;
    };
    store_tile(total0, 0);
    if constexpr (RowTiles == 2) store_tile(total1, 8);
  }
  __syncthreads();

  const uint32_t slot = s_slot;
  uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
  uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
  uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
  uint4* const out_u4 = reinterpret_cast<uint4*>(local_out);
  const int vec_n = n >> 3;
  const float col_scale =
      __ldg(w_scales + global_col0 + (tid & (TileCols - 1))) * 256.0f;

  for (int base_e = 0; base_e < kRowCols; base_e += kThreads) {
    const int e = base_e + tid;
    if (e < kRowCols) {
      const int row = (TileCols == 16) ? (e >> 4) : (e >> 3);
      const int lc = e & (TileCols - 1);
      uint16_t bits = 0u;
      if (row < m) {
        float sum = partials[0][e];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) sum += partials[w][e];
        bits = dp_esc_u16_t<SENT>(
            __half_as_ushort(__float2half_rn(sum * col_scale)));
      }
      const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
      const unsigned w0 = static_cast<unsigned>(bits) | (hi << 16);
      const unsigned w1 = __shfl_down_sync(0xffffffffu, w0, 2);
      const unsigned w2 = __shfl_down_sync(0xffffffffu, w0, 4);
      const unsigned w3 = __shfl_down_sync(0xffffffffu, w0, 6);
      if (row < m && (lc & 7) == 0) {
        const size_t pack = static_cast<size_t>(row) * vec_n +
                            static_cast<size_t>((global_col0 + lc) >> 3);
        const uint4 pv = make_uint4(w0, w1, w2, w3);
        dp_st_vol_v4(tx0 + pack, pv);
        dp_st_vol_v4(tx1 + pack, pv);
        dp_st_vol_v4(tx2 + pack, pv);
        out_u4[pack] = pv;
      }
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp8_qpn8_strided_dp(
    OnecatComm comm, const OnecatGemmFp8Qpn8StridedDpDesc* desc,
    OnecatStream stream) {
  if (!comm || !desc || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_qpn8_strided_dp: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) {
    return ONECAT_OK;
  }
  if (!desc->qpn8_codes || !desc->w_scales || !desc->input_fp16 ||
      !desc->local_out_fp16) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_qpn8_strided_dp: null data pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t lda = (desc->lda <= 0) ? desc->k : desc->lda;
  if (desc->col_off < 0 || lda < desc->col_off + desc->k) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_qpn8_strided_dp: invalid lda/col_off");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->has_nvlink_p2p || comm->world_size != 4) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t total_out_elems =
      static_cast<size_t>(desc->m) * static_cast<size_t>(desc->n);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(desc->qpn8_codes) |
                             reinterpret_cast<uintptr_t>(desc->input_fp16) |
                             reinterpret_cast<uintptr_t>(desc->local_out_fp16);
  if (desc->m > 16 || (desc->n & 31) != 0 || (desc->k & 15) != 0 ||
      (lda & 7) != 0 || (desc->col_off & 7) != 0 ||
      total_out_elems > onecat::comm::kPushMaxElems ||
      (ptr_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int self = comm->rank;
  constexpr size_t kChanStrideU4 = onecat::comm::kPushMaxElems >> 3;
  const int peers[3] = {(self + 1) & 3, (self + 2) & 3, (self + 3) & 3};
  DirectPushMailboxPod mb{};
  for (int p = 0; p < 3; ++p) {
    const int peer = peers[p];
    mb.slot0[p] = static_cast<uint4*>(g.push_buf[0][peer]) +
                  static_cast<size_t>(self) * kChanStrideU4;
    mb.slot1[p] = static_cast<uint4*>(g.push_buf[1][peer]) +
                  static_cast<size_t>(self) * kChanStrideU4;
  }
  mb.push_gen = g.push_gen[self];

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* codes = static_cast<const uint4*>(desc->qpn8_codes);
  const auto* input = static_cast<const half*>(desc->input_fp16);
  auto* local_out = static_cast<half*>(desc->local_out_fp16);

  if (desc->col_off == 0 && lda == desc->k && desc->n >= 4096 &&
      desc->k >= 2048) {
    const unsigned grid_n16 = static_cast<unsigned>(desc->n >> 4);
    if (desc->m <= 8) {
      fp8_qpn8_perch_strided_dp_opt_kernel<16, 8, 1, false, 8>
          <<<grid_n16, 128u, 0, cu_stream>>>(codes, desc->w_scales, input,
                                             local_out, desc->m, desc->n,
                                             desc->k, lda, 0, mb);
    } else {
      fp8_qpn8_perch_strided_dp_opt_kernel<16, 8, 2, true, 6>
          <<<grid_n16, 128u, 0, cu_stream>>>(codes, desc->w_scales, input,
                                             local_out, desc->m, desc->n,
                                             desc->k, lda, 0, mb);
    }
  } else {
    const unsigned grid_n8 = static_cast<unsigned>(desc->n >> 3);
    if (desc->m <= 6) {
      fp8_qpn8_perch_strided_dp_opt_kernel<8, 16, 1, false, 6>
          <<<grid_n8, 128u, 0, cu_stream>>>(codes, desc->w_scales, input,
                                            local_out, desc->m, desc->n,
                                            desc->k, lda, desc->col_off, mb);
    } else if (desc->m <= 8) {
      fp8_qpn8_perch_strided_dp_opt_kernel<8, 12, 1, false, 6>
          <<<grid_n8, 96u, 0, cu_stream>>>(codes, desc->w_scales, input,
                                           local_out, desc->m, desc->n,
                                           desc->k, lda, desc->col_off, mb);
    } else if (desc->m <= 12) {
      fp8_qpn8_perch_strided_dp_opt_kernel<8, 12, 2, false, 6>
          <<<grid_n8, 96u, 0, cu_stream>>>(codes, desc->w_scales, input,
                                           local_out, desc->m, desc->n,
                                           desc->k, lda, desc->col_off, mb);
    } else {
      fp8_qpn8_perch_strided_dp_opt_kernel<8, 8, 2, false, 10>
          <<<grid_n8, 64u, 0, cu_stream>>>(codes, desc->w_scales, input,
                                           local_out, desc->m, desc->n,
                                           desc->k, lda, desc->col_off, mb);
    }
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

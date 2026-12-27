// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — High-Throughput WMMA m16n16k16 & HMMA884 Split-K
// Signed-INT8 QPN8 Kernels (M = 9..64, SM70).
// Included from fp8_qpn8_gemm.cu.

namespace {

// ============================================================================
// 6. High-Throughput WMMA m16n16k16 Signed-INT8 QPN8 Kernel (M = 9..64)
//    Ported from v1.6.1 csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu.
//    - 1.6x-3.1x speedup on general K % 128 == 0 and small-N K=2048 shapes.
//    - Supports 1..5 split outputs (SplitOutPod), alpha, and optional FusedBA.
//    - Zero stack arrays (lmem == 0B), regs <= 128 on all instantiations.
// ============================================================================

constexpr int kMaxWmmaSkTiles = 128;
constexpr int kMaxWmmaSkSlots = 128;
__device__ float g_qpn8_wmma_part[kMaxWmmaSkSlots][64 * 16];
__device__ unsigned g_qpn8_wmma_done[kMaxWmmaSkTiles];

__device__ __forceinline__ void qpn8_wmma_stcg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float qpn8_wmma_ldcg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned qpn8_wmma_atom_add_acq_rel(unsigned* p,
                                                               unsigned v) {
  unsigned r;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}

__device__ __forceinline__ int qpn8_wmma_col_from_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

template <int TileCols>
struct __align__(16) WmmaQpn8Smem {
  static constexpr int kWStride = 24;
  static constexpr int kRStride = (TileCols == 32) ? 36 : 20;
  union {
    struct {
      half w[8][TileCols][kWStride];
      half a[8][16][16];
    };
    float red[8][16][kRStride];
  };
  bool is_last;
};

template <int RowTiles16, int TileCols, int CtaSplits, bool kSplitOut,
          bool FusedBA>
__global__ __launch_bounds__(256, 2) void int8_qpn8_wmma_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int n,
    int k, int m, float alpha) {
  static_assert(RowTiles16 >= 1 && RowTiles16 <= 4,
                "WMMA QPN8 supports 1..4 16-row tiles per CTA");
  static_assert(TileCols == 16 || TileCols == 32,
                "WMMA QPN8 supports 16 or 32 columns per CTA");
  static_assert(CtaSplits == 1 || TileCols == 16,
                "Multi-CTA split-K uses TileCols == 16");
  static_assert(TileCols == 16 || RowTiles16 <= 2,
                "TileCols == 32 caps RowTiles16 <= 2 to keep regs <= 128");

  using Smem = WmmaQpn8Smem<TileCols>;
  __shared__ Smem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qpn_tiles = n / TileCols;
  const int total_qpn_ctas = qpn_tiles * CtaSplits;
  const int row_tile_base =
      (CtaSplits == 1) ? (static_cast<int>(blockIdx.y) * RowTiles16 * 16) : 0;
  const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);
  const int r_half = lane >> 1;
  const int c_half = (lane & 1) << 3;

  auto load_a_frag =
      [&](nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                 nvcuda::wmma::row_major>& a_frag,
          int rt, int group) {
        const int r0 = row_tile_base + rt * 16;
        if (in_aligned && r0 + 16 <= m) {
          nvcuda::wmma::load_matrix_sync(
              a_frag, input + static_cast<size_t>(r0) * k + group * 16, k);
        } else {
          if (r0 + r_half < m) {
            const half* ap =
                input + static_cast<size_t>(r0 + r_half) * k + group * 16 +
                c_half;
            if (in_aligned) {
              *reinterpret_cast<uint4*>(&smem.a[warp][r_half][c_half]) =
                  __ldg(reinterpret_cast<const uint4*>(ap));
            } else {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                smem.a[warp][r_half][c_half + j] = __ldg(ap + j);
              }
            }
          } else {
            *reinterpret_cast<uint4*>(&smem.a[warp][r_half][c_half]) =
                make_uint4(0u, 0u, 0u, 0u);
          }
          __syncwarp();
          nvcuda::wmma::load_matrix_sync(a_frag, &smem.a[warp][0][0], 16);
          __syncwarp();
        }
      };

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= total_qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - total_qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int groups_k16 = k >> 4;
      const int groups_per_warp = groups_k16 >> 3;
      const int group_begin = warp * groups_per_warp;
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0u);

      nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
          ba_acc[RowTiles16];
#pragma unroll
      for (int rt = 0; rt < RowTiles16; ++rt) {
        nvcuda::wmma::fill_fragment(ba_acc[rt], 0.0f);
      }

      for (int group = group_begin; group < group_begin + groups_per_warp;
           ++group) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                               nvcuda::wmma::col_major>
            b_frag;
        if (ba_aligned && ba_col_base + 16 <= ba_n) {
          nvcuda::wmma::load_matrix_sync(
              b_frag,
              ba_weight + static_cast<size_t>(ba_col_base) * k + group * 16, k);
        } else {
          if (ba_col_base + r_half < ba_n) {
            const half* bp =
                ba_weight + static_cast<size_t>(ba_col_base + r_half) * k +
                group * 16 + c_half;
            if (ba_aligned) {
              *reinterpret_cast<uint4*>(&smem.w[warp][r_half][c_half]) =
                  __ldg(reinterpret_cast<const uint4*>(bp));
            } else {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                smem.w[warp][r_half][c_half + j] = __ldg(bp + j);
              }
            }
          } else {
            *reinterpret_cast<uint4*>(&smem.w[warp][r_half][c_half]) =
                make_uint4(0u, 0u, 0u, 0u);
          }
          __syncwarp();
          nvcuda::wmma::load_matrix_sync(b_frag, &smem.w[warp][0][0],
                                         Smem::kWStride);
        }
#pragma unroll
        for (int rt = 0; rt < RowTiles16; ++rt) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                 nvcuda::wmma::row_major>
              a_frag;
          load_a_frag(a_frag, rt, group);
          nvcuda::wmma::mma_sync(ba_acc[rt], a_frag, b_frag, ba_acc[rt]);
        }
        __syncwarp();
      }

      __syncthreads();
      const int r_l = tid >> 4;
      const int c_l = tid & 15;
      const int half_ba = ba_n >> 1;
      const int out_col = ba_col_base + c_l;
#pragma unroll
      for (int rt = 0; rt < RowTiles16; ++rt) {
        nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][0], ba_acc[rt],
                                        Smem::kRStride,
                                        nvcuda::wmma::mem_row_major);
        __syncthreads();
        const int out_row = row_tile_base + rt * 16 + r_l;
        if (out_row < m && out_col < ba_n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
          const half val = __float2half_rn(sum * alpha);
          if (a_output == nullptr) {
            b_output[static_cast<size_t>(out_row) * ba_n + out_col] = val;
          } else if (out_col < half_ba) {
            b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
          } else {
            a_output[static_cast<size_t>(out_row) * half_ba +
                     (out_col - half_ba)] = val;
          }
        }
        if (rt + 1 < RowTiles16) __syncthreads();
      }
      return;
    }
  }

  const int tile_idx = (CtaSplits == 1)
                           ? static_cast<int>(blockIdx.x)
                           : (static_cast<int>(blockIdx.x) / CtaSplits);
  const int cta_s = (CtaSplits == 1)
                        ? 0
                        : (static_cast<int>(blockIdx.x) - tile_idx * CtaSplits);
  const int col_base = tile_idx * TileCols;
  const int tile32 = col_base >> 5;
  const int groups_k16 = k >> 4;
  constexpr int kTotalSplits = 8 * CtaSplits;
  const int groups_per_warp = groups_k16 / kTotalSplits;
  const int global_w = cta_s * 8 + warp;
  const int group_begin = global_w * groups_per_warp;

  int code_lane = 0;
  int local_col = 0;
  if constexpr (TileCols == 32) {
    code_lane = lane;
    local_col = qpn8_wmma_col_from_lane(lane);
  } else {
    const int half_n = (col_base >> 4) & 1;
    code_lane = ((lane & 8) << 1) | (half_n << 3) | (lane & 7);
    local_col =
        (lane < 16) ? (qpn8_wmma_col_from_lane(code_lane) - half_n * 16) : 0;
  }

  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile32) * groups_k16 * 32 +
                          code_lane;
  const half* scale_col_ptr = group_scales + col_base + local_col;

  constexpr int kNTiles16 = TileCols / 16;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
      acc[RowTiles16][kNTiles16];
#pragma unroll
  for (int rt = 0; rt < RowTiles16; ++rt) {
#pragma unroll
    for (int nt = 0; nt < kNTiles16; ++nt) {
      nvcuda::wmma::fill_fragment(acc[rt][nt], 0.0f);
    }
  }

  int loaded_sg = -1;
  half2 scale2 = __float2half2_rn(0.0f);

#pragma unroll 1
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const int sg = group >> 3;
    if (sg != loaded_sg) {
      if (TileCols == 32 || lane < 16) {
        const half sh = __ldg(scale_col_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
      }
      loaded_sg = sg;
    }

    if (TileCols == 32 || lane < 16) {
      const uint4 q = __ldcs(code_ptr + static_cast<size_t>(group) * 32);
      half* dst = &smem.w[warp][local_col][0];
      *reinterpret_cast<uint4*>(dst) =
          int8x8_scaled_to_u4_fast(make_uint2(q.x, q.y), scale2);
      *reinterpret_cast<uint4*>(dst + 8) =
          int8x8_scaled_to_u4_fast(make_uint2(q.z, q.w), scale2);
    }
    __syncwarp();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                           nvcuda::wmma::col_major>
        b_frag[kNTiles16];
#pragma unroll
    for (int nt = 0; nt < kNTiles16; ++nt) {
      nvcuda::wmma::load_matrix_sync(b_frag[nt], &smem.w[warp][nt * 16][0],
                                     Smem::kWStride);
    }

#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                             nvcuda::wmma::row_major>
          a_frag;
      load_a_frag(a_frag, rt, group);
#pragma unroll
      for (int nt = 0; nt < kNTiles16; ++nt) {
        nvcuda::wmma::mma_sync(acc[rt][nt], a_frag, b_frag[nt], acc[rt][nt]);
      }
    }
    __syncwarp();
  }

  __syncthreads();

  if constexpr (CtaSplits == 1) {
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
#pragma unroll
      for (int nt = 0; nt < kNTiles16; ++nt) {
        nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][nt * 16],
                                        acc[rt][nt], Smem::kRStride,
                                        nvcuda::wmma::mem_row_major);
      }
      __syncthreads();
      constexpr int kBandElems = 16 * TileCols;
      constexpr int kIters = kBandElems / 256;
#pragma unroll
      for (int it = 0; it < kIters; ++it) {
        const int el = tid + it * 256;
        const int r_l = (TileCols == 32) ? (el >> 5) : (el >> 4);
        const int c_l = (TileCols == 32) ? (el & 31) : (el & 15);
        const int out_row = row_tile_base + rt * 16 + r_l;
        if (out_row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
          qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_l,
                                     n, sum, alpha);
        }
      }
      if (rt + 1 < RowTiles16) __syncthreads();
    }
  } else {
    const int my_slot = tile_idx * CtaSplits + cta_s;
    const int r_l = tid >> 4;
    const int c_l = tid & 15;
    float my_vals[RowTiles16];
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][0], acc[rt][0],
                                      Smem::kRStride,
                                      nvcuda::wmma::mem_row_major);
      __syncthreads();
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
      my_vals[rt] = sum;
      if (rt * 16 + r_l < m) {
        qpn8_wmma_stcg_f32(&g_qpn8_wmma_part[my_slot][rt * 256 + tid], sum);
      }
      if (rt + 1 < RowTiles16) __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned prev =
          qpn8_wmma_atom_add_acq_rel(&g_qpn8_wmma_done[tile_idx], 1u);
      smem.is_last = (prev == static_cast<unsigned>(CtaSplits - 1));
      if (smem.is_last) atomicExch(&g_qpn8_wmma_done[tile_idx], 0u);
    }
    __syncthreads();
    if (!smem.is_last) return;

    const int col = col_base + c_l;
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      const int out_row = rt * 16 + r_l;
      if (out_row < m) {
        float total = 0.0f;
#pragma unroll
        for (int cs = 0; cs < CtaSplits; ++cs) {
          total +=
              (cs == cta_s)
                  ? my_vals[rt]
                  : qpn8_wmma_ldcg_f32(
                        &g_qpn8_wmma_part[tile_idx * CtaSplits + cs]
                                         [rt * 256 + tid]);
        }
        qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col, n, total,
                                   alpha);
      }
    }
  }
}

template <bool kSplitOut, bool FusedBA>
OnecatStatus dispatch_int8_qpn8_wmma_impl(
    const uint8_t* cw, const half* sc, const half* ah, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t k, int32_t m, float alpha, cudaStream_t stream) {
  const int ba_ctas = FusedBA ? ((ba_n + 15) >> 4) : 0;
  const int groups_k16 = k >> 4;
  auto launch_tc16 = [&](auto cs_tag) -> OnecatStatus {
    constexpr int CS = decltype(cs_tag)::value;
    const unsigned int gx =
        static_cast<unsigned int>((total_n >> 4) * CS + ba_ctas);
    if (m <= 16) {
      int8_qpn8_wmma_sm70_kernel<1, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else if (m <= 32) {
      int8_qpn8_wmma_sm70_kernel<2, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else if (m <= 48) {
      int8_qpn8_wmma_sm70_kernel<3, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else {
      int8_qpn8_wmma_sm70_kernel<4, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_wmma_sm70_kernel");
  };

  if (total_n >= 2560) {
    const unsigned int gx =
        static_cast<unsigned int>((total_n >> 5) + ba_ctas);
    if (m <= 16) {
      int8_qpn8_wmma_sm70_kernel<1, 32, 1, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else {
      const dim3 grid(gx, static_cast<unsigned int>((m + 31) >> 5), 1u);
      int8_qpn8_wmma_sm70_kernel<2, 32, 1, kSplitOut, FusedBA>
          <<<grid, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                      total_n, k, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_wmma_sm70_kernel(tc32)");
  }
  if (total_n >= 1280) {
    return launch_tc16(std::integral_constant<int, 1>{});
  }
  const int tiles16 = total_n >> 4;
  if (tiles16 <= kMaxWmmaSkTiles && tiles16 * 4 <= kMaxWmmaSkSlots &&
      (groups_k16 % 32 == 0)) {
    return launch_tc16(std::integral_constant<int, 4>{});
  }
  if (tiles16 <= kMaxWmmaSkTiles && tiles16 * 2 <= kMaxWmmaSkSlots &&
      (groups_k16 % 16 == 0)) {
    return launch_tc16(std::integral_constant<int, 2>{});
  }
  return launch_tc16(std::integral_constant<int, 1>{});
}

// Native Volta HMMA884 (m8n8k4) 4-warp TileCols=16 kernel with optional
// Multi-CTA Split-K (CtaSplits in {1, 2, 4}) for M=9..64 general K%128==0.
// Reuses g_qpn8_wmma_part (512 x 256-float slots, 0B extra BSS) & g_qpn8_wmma_done.
template <int CtaSplits, bool kSplitOut>
__global__ __launch_bounds__(128, 4) void int8_qpn8_hmma_m16_sk_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, int n, int k, int m, float alpha) {
  static_assert(CtaSplits == 1 || CtaSplits == 2 || CtaSplits == 4,
                "CtaSplits must be 1, 2, or 4");
  static_assert(kMaxWmmaSkSlots * 1024 >= kMaxWmmaSkTiles * 4 * 256,
                "g_qpn8_wmma_part must cover kMaxWmmaSkTiles * 4 M<=16 slots");
  constexpr int kSplits = 8;
  alignas(16) __shared__ float partials[kSplits][8][17];
  __shared__ bool s_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile16 = (CtaSplits == 1)
                         ? static_cast<int>(blockIdx.x)
                         : (static_cast<int>(blockIdx.x) / CtaSplits);
  const int cta_s = (CtaSplits == 1)
                        ? 0
                        : (static_cast<int>(blockIdx.x) - tile16 * CtaSplits);
  const int tile32 = tile16 >> 1, half_out = tile16 & 1;
  const int row_tile_base =
      (CtaSplits == 1) ? (static_cast<int>(blockIdx.y) * 16) : 0;
  const int split = warp * 2 + (quad >> 1), local_qp = quad & 1;
  const int lane_code =
      ((half_out * 2 + local_qp) << 2) | (lane & 3) | (lane & 16);
  const int groups_k16 = k >> 4, k_blocks = k >> 7, col_base = tile16 * 16;
  const int c_base = col_base + local_qp * 8 + (((lane >> 1) & 1) << 1);
  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  float tot[2][8] = {};
  constexpr int kb_stride = kSplits * CtaSplits;
  for (int base_kb = cta_s * kSplits + warp * 2; base_kb < k_blocks;
       base_kb += kb_stride) {
    const int kb = base_kb + (quad >> 1);
    const bool active = (kb < k_blocks);
    const int group_begin = (active ? kb : 0) * 8;
    const uint4* cp =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(tile32) * groups_k16 + group_begin) * 32 +
        lane_code;
    float sc0 = 0.0f, sc1 = 0.0f, sc4 = 0.0f, sc5 = 0.0f;
    if (active) {
      const half* sr = group_scales + static_cast<size_t>(kb) * n + c_base;
      sc0 = __half2float(__ldg(sr + 0));
      sc1 = __half2float(__ldg(sr + 1));
      sc4 = __half2float(__ldg(sr + 4));
      sc5 = __half2float(__ldg(sr + 5));
    }
    float sub[2][8] = {};
    uint4 p0 = __ldcs(cp);
    uint4 p1 = __ldcs(cp + 32);
#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
      const uint4 cur_p = p0;
      p0 = p1;
      if (step + 2 < 8) p1 = __ldcs(cp + (step + 2) * 32);
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
      int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
      const int k_off = (group_begin + step) * 16;
#pragma unroll
      for (int mg = 0; mg < 2; ++mg) {
        const int r_glob = row_tile_base + mg * 8 + row;
        const half* xp =
            input + static_cast<size_t>(r_glob < m ? r_glob : safe_row) * k +
            k_off;
        const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
        const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b0, b1);
        FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b2, b3);
        FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b4, b5);
        FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b6, b7);
      }
    }
    if (active) {
#pragma unroll
      for (int mg = 0; mg < 2; ++mg) {
        tot[mg][0] = fmaf(sub[mg][0], sc0, tot[mg][0]);
        tot[mg][1] = fmaf(sub[mg][1], sc1, tot[mg][1]);
        tot[mg][2] = fmaf(sub[mg][2], sc0, tot[mg][2]);
        tot[mg][3] = fmaf(sub[mg][3], sc1, tot[mg][3]);
        tot[mg][4] = fmaf(sub[mg][4], sc4, tot[mg][4]);
        tot[mg][5] = fmaf(sub[mg][5], sc5, tot[mg][5]);
        tot[mg][6] = fmaf(sub[mg][6], sc4, tot[mg][6]);
        tot[mg][7] = fmaf(sub[mg][7], sc5, tot[mg][7]);
      }
    }
  }

  const int r_loc = tid >> 4, c_loc = tid & 15;
  float* const part_base = &g_qpn8_wmma_part[0][0];
  const size_t my_slot_off =
      static_cast<size_t>(tile16 * CtaSplits + cta_s) * 256u;
  float my_mg[2];
#pragma unroll
  for (int mg = 0; mg < 2; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[split][out_r][out_c] = tot[mg][i];
    }
    __syncthreads();
    float val = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) val += partials[s][r_loc][c_loc];
    const int out_row = row_tile_base + mg * 8 + r_loc;
    if constexpr (CtaSplits == 1) {
      if (out_row < m) {
        qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_loc,
                                   n, val, alpha);
      }
    } else {
      my_mg[mg] = val;
      if (out_row < m) {
        qpn8_wmma_stcg_f32(part_base + my_slot_off + mg * 128 + tid, val);
      }
    }
    if (mg == 0) __syncthreads();
  }
  if constexpr (CtaSplits == 1) return;

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev =
        qpn8_wmma_atom_add_acq_rel(&g_qpn8_wmma_done[tile16], 1u);
    s_is_last = (prev == static_cast<unsigned>(CtaSplits - 1));
    if (s_is_last) atomicExch(&g_qpn8_wmma_done[tile16], 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  const size_t tile_slot_base = static_cast<size_t>(tile16 * CtaSplits) * 256u;
#pragma unroll
  for (int mg = 0; mg < 2; ++mg) {
    const int out_row = mg * 8 + r_loc;
    if (out_row < m) {
      float total = 0.0f;
#pragma unroll
      for (int cs = 0; cs < CtaSplits; ++cs) {
        total += (cs == cta_s)
                     ? my_mg[mg]
                     : qpn8_wmma_ldcg_f32(part_base + tile_slot_base +
                                          static_cast<size_t>(cs) * 256u +
                                          mg * 128 + tid);
      }
      qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_loc,
                                 n, total, alpha);
    }
  }
}

template <bool kSplitOut>
OnecatStatus launch_int8_qpn8_hmma_m16_sk_impl(
    const uint8_t* cw, const half* sc, const half* ah, half* out0,
    const SplitOutPod& pod, int32_t total_n, int32_t k, int32_t m, float alpha,
    cudaStream_t stream) {
  const int32_t tiles16 = total_n >> 4, k_blocks = k >> 7;
  if (m <= 16 && tiles16 <= 48 && k_blocks >= 32) {
    int8_qpn8_hmma_m16_sk_kernel<4, kSplitOut>
        <<<static_cast<unsigned int>(tiles16 * 4), 128u, 0, stream>>>(
            cw, sc, ah, out0, pod, total_n, k, m, alpha);
    return check_kernel_launch("int8_qpn8_hmma_m16_sk_kernel(sk4)");
  }
  if (m <= 16 && tiles16 <= kMaxWmmaSkTiles && k_blocks >= 16) {
    int8_qpn8_hmma_m16_sk_kernel<2, kSplitOut>
        <<<static_cast<unsigned int>(tiles16 * 2), 128u, 0, stream>>>(
            cw, sc, ah, out0, pod, total_n, k, m, alpha);
    return check_kernel_launch("int8_qpn8_hmma_m16_sk_kernel(sk2)");
  }
  const dim3 grid(static_cast<unsigned int>(tiles16),
                  static_cast<unsigned int>((m + 15) >> 4), 1u);
  int8_qpn8_hmma_m16_sk_kernel<1, kSplitOut><<<grid, 128u, 0, stream>>>(
      cw, sc, ah, out0, pod, total_n, k, m, alpha);
  return check_kernel_launch("int8_qpn8_hmma_m16_sk_kernel(sk1)");
}

OnecatStatus launch_int8_qpn8_wmma_sm70(
    const uint8_t* cw, const half* sc, const half* ah, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t k, int32_t m, float alpha, bool split_out,
    bool fused_ba, cudaStream_t stream) {
  if (fused_ba && split_out) {
    return dispatch_int8_qpn8_wmma_impl<true, true>(
        cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
  }
  if (fused_ba) {
    return dispatch_int8_qpn8_wmma_impl<false, true>(
        cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
  }
  if (split_out) {
    return dispatch_int8_qpn8_wmma_impl<true, false>(
        cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
  }
  return dispatch_int8_qpn8_wmma_impl<false, false>(
      cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
}

}  // namespace

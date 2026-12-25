// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Wave-10 Mega-Fused SM70 2-Stage FP8-QPN8 Chain Kernel
// (`wo_a -> wo_b`: [M, K1] -> [M, N1] -> [M, N2], M <= 8).
//
// Collapses two separate FP8-QPN8 GEMMs (e.g. TP8 MLA wo_a [M,4096]->[M,512]
// + wo_b [M,512]->[M,5120]) into ONE 160-CTA 2-phase kernel:
//   - Eliminates 43 cold kernel-switch boundaries per speculative round.
//   - Raises wo_a SM utilization from 32 CTAs (40% of V100) to 128 CTAs (100%)
//     via 8-col tiles + self-resetting Split-K=2 L2 reduction.
//   - Keeps intermediate `mid_fp16` (6-12 KiB) 100% L2-hot into Phase 2 wo_b.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_weight_loaders.cuh"

#include <atomic>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
namespace wload = onecat::sm70::wload;

__device__ uint32_t g_v41_chain2_ctrl[2] = {0u, 0u};
__device__ uint32_t g_v41_chain2_pair_done[128] = {0u};
__device__ uint32_t g_v41_qkv_chain_ctrl[2] = {0u, 0u};
__device__ uint32_t g_v41_qkv_chain_pair_done[112] = {0u};

__device__ __forceinline__ uint32_t c2_ld_vol_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void c2_st_vol_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t c2_pack_h2(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void c2_store_smem_8x8(const MmaAcc8& acc,
                                                  float* dst64, int lane) {
  const int r_base = ((lane & 16) ? 4 : 0) + (lane & 1);
  const int c_base = ((lane >> 1) & 1) << 1;
  dst64[(r_base + 0) * 8 + c_base + 0] = acc.v0;
  dst64[(r_base + 0) * 8 + c_base + 1] = acc.v1;
  dst64[(r_base + 2) * 8 + c_base + 0] = acc.v2;
  dst64[(r_base + 2) * 8 + c_base + 1] = acc.v3;
  dst64[(r_base + 0) * 8 + c_base + 4] = acc.v4;
  dst64[(r_base + 0) * 8 + c_base + 5] = acc.v5;
  dst64[(r_base + 2) * 8 + c_base + 4] = acc.v6;
  dst64[(r_base + 2) * 8 + c_base + 5] = acc.v7;
}

__device__ __forceinline__ void c2_store_smem_8x16(const MmaAcc8& acc,
                                                   float* dst128, int lane) {
  const int qp = (lane >> 2) & 3;
  const int r_base = ((lane & 16) ? 4 : 0) + (lane & 1);
  const int c_base = (qp & 1) * 8 + (((lane >> 1) & 1) << 1);
  dst128[(r_base + 0) * 16 + c_base + 0] = acc.v0;
  dst128[(r_base + 0) * 16 + c_base + 1] = acc.v1;
  dst128[(r_base + 2) * 16 + c_base + 0] = acc.v2;
  dst128[(r_base + 2) * 16 + c_base + 1] = acc.v3;
  dst128[(r_base + 0) * 16 + c_base + 4] = acc.v4;
  dst128[(r_base + 0) * 16 + c_base + 5] = acc.v5;
  dst128[(r_base + 2) * 16 + c_base + 4] = acc.v6;
  dst128[(r_base + 2) * 16 + c_base + 5] = acc.v7;
}

template <bool SmemA = false, bool L2CohA = false>
__device__ __forceinline__ MmaAcc8 c2_fp8_qpn8_m8_kslice(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a_ptr, int g_begin, int g_end, int groups_per_kb) {
  return wload::fp8_qpn8_m8_kslice_v2<SmemA, L2CohA, true>(
      code_ptr, scale_row, a_ptr, g_begin, g_end, groups_per_kb);
}

template <bool SplitK2>
__global__ __launch_bounds__(256, 3) void fp8_qpn8_chain2_m8_sm70_kernel(
    const half* __restrict__ a_fp16,
    const void* __restrict__ w1_codes, const float* __restrict__ w1_scales,
    const void* __restrict__ w2_codes, const float* __restrict__ w2_scales,
    half* __restrict__ mid_fp16, half* __restrict__ out_fp16,
    float* __restrict__ ws_part_fp32, int32_t m, int32_t k1, int32_t n1,
    int32_t n2, int32_t block_n, int32_t block_k, uint32_t grid_ctas) {
  __shared__ union {
    float p1[32][64];  // 8,192 B (32 sub-warps x 8x8)
    float p2[8][256];  // 8,192 B (8 warps x 8x32)
  } s_mem;
  __shared__ bool s_last_pair;

  const uint32_t base_gen = c2_ld_vol_u32(g_v41_chain2_ctrl + 1);
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles8 = n1 >> 3;
  const int p1_ctas = SplitK2 ? (n_tiles8 * 2) : n_tiles8;

  // ==========================================================================
  // PHASE 1: W1 ([M, K1] -> [M, N1], TileCols = 8, 32 sub-warps/CTA)
  // ==========================================================================
  if (cta < p1_ctas) {
    const int t8 = SplitK2 ? ((cta < n_tiles8) ? cta : (cta - n_tiles8)) : cta;
    const int sk = SplitK2 ? ((cta < n_tiles8) ? 0 : 1) : 0;
    const int qp = (lane >> 2) & 3;
    const int sub = (warp << 2) | qp;  // 0..31

    const int local_row0 = (t8 >> 2) << 5;
    const int local_tile = local_row0 >> 5;
    const int mapped_lane = (lane & 19) | ((t8 & 3) << 2);
    const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int safe_row = (local_row < m) ? local_row : 0;

    const int groups_k16 = k1 >> 4;
    const int slice_groups = SplitK2 ? (groups_k16 >> 1) : groups_k16;
    const int slice_base = sk * slice_groups;
    const int per_sub = slice_groups >> 5;
    const int g_begin = slice_base + sub * per_sub;
    const int g_end = g_begin + per_sub;

    const int groups_per_kb = block_k >> 4;
    const int num_kb = ceil_div(k1, block_k);
    const int nb = (block_n == 32) ? local_tile : (local_row0 / block_n);

    const uint4* const code_ptr =
        reinterpret_cast<const uint4*>(w1_codes) +
        (static_cast<size_t>(local_tile) * groups_k16 + g_begin) * 32u +
        mapped_lane;
    const float* const scale_row = w1_scales + static_cast<size_t>(nb) * num_kb;
    const half* const a_ptr =
        a_fp16 + static_cast<size_t>(safe_row) * k1 +
        static_cast<size_t>(g_begin) * 16;

    MmaAcc8 total = c2_fp8_qpn8_m8_kslice<false>(
        code_ptr, scale_row, a_ptr, g_begin, g_end, groups_per_kb);
    c2_store_smem_8x8(total, s_mem.p1[sub], lane);
    __syncthreads();

    if constexpr (SplitK2) {
      if (tid < 64) {
        const int row = tid >> 3;
        if (row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int s = 0; s < 32; ++s) sum += s_mem.p1[s][tid];
          ws_part_fp32[(static_cast<size_t>(sk) * m + row) * n1 + t8 * 8 +
                       (tid & 7)] = sum;
        }
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        s_last_pair = (atomicAdd(&g_v41_chain2_pair_done[t8], 1u) == 1u);
      }
      __syncthreads();
      if (s_last_pair) {
        if (tid == 0) c2_st_vol_u32(&g_v41_chain2_pair_done[t8], 0u);
        if (tid < 64) {
          const int row = tid >> 3;
          if (row < m) {
            const size_t off = static_cast<size_t>(row) * n1 + t8 * 8 + (tid & 7);
            const float v0 = __ldcg(ws_part_fp32 + off);
            const float v1 =
                __ldcg(ws_part_fp32 + static_cast<size_t>(m) * n1 + off);
            mid_fp16[off] = __float2half_rn(v0 + v1);
          }
        }
      }
    } else {
      if (tid < 64) {
        const int row = tid >> 3;
        if (row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int s = 0; s < 32; ++s) sum += s_mem.p1[s][tid];
          mid_fp16[static_cast<size_t>(row) * n1 + t8 * 8 + (tid & 7)] =
              __float2half_rn(sum);
        }
      }
    }
  }

  // ==========================================================================
  // GRID BARRIER (100% CUDA Graph replay safe)
  // ==========================================================================
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(g_v41_chain2_ctrl + 0, 1u) == grid_ctas - 1u) {
      c2_st_vol_u32(g_v41_chain2_ctrl + 0, 0u);
      __threadfence();
      c2_st_vol_u32(g_v41_chain2_ctrl + 1, base_gen + 1u);
    } else {
      const long long t0 = clock64();
      unsigned iter = 0u;
      while (c2_ld_vol_u32(g_v41_chain2_ctrl + 1) == base_gen) {
        if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
          __trap();
        }
      }
    }
  }
  __syncthreads();

  // ==========================================================================
  // PHASE 2: W2 ([M, N1] -> [M, N2], TileCols = 32, 8 warps/CTA)
  // ==========================================================================
  if (cta < (n2 >> 5)) {
    const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int safe_row = (local_row < m) ? local_row : 0;
    const int groups_k16 = n1 >> 4;
    const int groups_per_kb = block_k >> 4;
    const int num_kb = ceil_div(n1, block_k);
    int g_begin, g_end;
    if ((groups_k16 % groups_per_kb) == 0 && num_kb >= 8) {
      g_begin = ((warp * num_kb) >> 3) * groups_per_kb;
      g_end = (((warp + 1) * num_kb) >> 3) * groups_per_kb;
    } else {
      g_begin = (warp * groups_k16) >> 3;
      g_end = ((warp + 1) * groups_k16) >> 3;
    }
    const int nb = (block_n == 32) ? cta : ((cta * 32) / block_n);
    const uint4* const code_ptr =
        reinterpret_cast<const uint4*>(w2_codes) +
        (static_cast<size_t>(cta) * groups_k16 + g_begin) * 32u + lane;
    const float* const scale_row = w2_scales + static_cast<size_t>(nb) * num_kb;
    const half* const a_ptr =
        mid_fp16 + static_cast<size_t>(safe_row) * n1 +
        static_cast<size_t>(g_begin) * 16;

    MmaAcc8 total = c2_fp8_qpn8_m8_kslice<false>(
        code_ptr, scale_row, a_ptr, g_begin, g_end, groups_per_kb);
    total.store_smem_tile<32>(s_mem.p2[warp], 0, lane);
    __syncthreads();

    const int row = tid >> 5;
    if (row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_mem.p2[w][tid];
      out_fp16[static_cast<size_t>(row) * n2 + cta * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
  }
}

template <bool SplitK2>
inline int chain2_max_resident_cached(int dev_id) {
  static std::atomic<int> cache[16]{};
  if (dev_id >= 0 && dev_id < 16) {
    const int v = cache[dev_id].load(std::memory_order_relaxed);
    if (v > 0) return v;
  }
  int sm = 0;
  int bpsm = 0;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &bpsm, fp8_qpn8_chain2_m8_sm70_kernel<SplitK2>, 256, 0) !=
          cudaSuccess) {
    return 0;
  }
  const int cap = sm * bpsm;
  if (dev_id >= 0 && dev_id < 16 && cap > 0) {
    cache[dev_id].store(cap, std::memory_order_relaxed);
  }
  return cap;
}

// ============================================================================
// Wave-10c 100%-Coalesced 32-Col Split-K wo_a -> wo_b (M <= 8):
//   - SK1=8 for n1 <= 512 (p1_ctas <= 128) and SK1=4 for 512 < n1 <= 1024
//     (p1_ctas <= 128) so grid_ctas stays <= 160 on V100, leaving >= 26-40
//     free SMs for concurrent high-priority PP IB NCCL streams!
// ============================================================================
template <int SK1>
__global__ __launch_bounds__(256, 3) void fp8_qpn8_chain2_coal32_m8_sm70_kernel(
    const half* __restrict__ a_fp16,
    const void* __restrict__ w1_codes, const float* __restrict__ w1_scales,
    const void* __restrict__ w2_codes, const float* __restrict__ w2_scales,
    half* __restrict__ mid_fp16, half* __restrict__ out_fp16,
    float* __restrict__ ws_part_fp32, int32_t m, int32_t k1, int32_t n1,
    int32_t n2, int32_t block_n, int32_t block_k, uint32_t grid_ctas) {
  static_assert(SK1 == 4 || SK1 == 8, "SK1 must be 4 or 8");
  __shared__ float p[8][256];
  __shared__ bool s_last;

  const uint32_t base_gen = c2_ld_vol_u32(g_v41_chain2_ctrl + 1);
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;
  const int groups_per_kb = block_k >> 4;
  const int n1_tiles = n1 >> 5;
  const int p1_ctas = n1_tiles * SK1;

  if (cta < p1_ctas) {
    const int tile = cta % n1_tiles;
    const int sk = cta / n1_tiles;
    const int groups_k16 = k1 >> 4;
    const int g_per_sk = groups_k16 / SK1;
    const int g_per_w = g_per_sk >> 3;
    const int g_begin = sk * g_per_sk + warp * g_per_w;
    const int num_kb = ceil_div(k1, block_k);
    const int nb = (block_n == 32) ? tile : ((tile * 32) / block_n);
    const uint4* const cp =
        reinterpret_cast<const uint4*>(w1_codes) +
        (static_cast<size_t>(tile) * groups_k16 + g_begin) * 32u + lane;
    const float* const sr = w1_scales + static_cast<size_t>(nb) * num_kb;
    const half* const ap =
        a_fp16 + static_cast<size_t>(safe_row) * k1 +
        static_cast<size_t>(g_begin) * 16;

    MmaAcc8 total = c2_fp8_qpn8_m8_kslice<false, false>(
        cp, sr, ap, g_begin, g_begin + g_per_w, groups_per_kb);
    total.store_smem_tile<32>(p[warp], 0, lane);
    __syncthreads();

    const int row = tid >> 5;
    if (row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + row) * n1 + tile * 32 +
                   (tid & 31)] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      s_last =
          (atomicAdd(&g_v41_chain2_pair_done[tile], 1u) ==
           static_cast<uint32_t>(SK1 - 1));
    }
    __syncthreads();
    if (s_last) {
      if (tid == 0) c2_st_vol_u32(&g_v41_chain2_pair_done[tile], 0u);
      if (row < m) {
        const size_t off =
            static_cast<size_t>(row) * n1 + tile * 32 + (tid & 31);
        float tot = 0.0f;
#pragma unroll
        for (int s = 0; s < SK1; ++s) {
          tot += __ldcg(ws_part_fp32 + static_cast<size_t>(s) * m * n1 + off);
        }
        mid_fp16[off] = __float2half_rn(tot);
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(g_v41_chain2_ctrl + 0, 1u) == grid_ctas - 1u) {
      c2_st_vol_u32(g_v41_chain2_ctrl + 0, 0u);
      __threadfence();
      c2_st_vol_u32(g_v41_chain2_ctrl + 1, base_gen + 1u);
    } else {
      const long long t0 = clock64();
      unsigned iter = 0u;
      while (c2_ld_vol_u32(g_v41_chain2_ctrl + 1) == base_gen) {
        if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
          __trap();
        }
      }
    }
  }
  __syncthreads();

  if (cta < (n2 >> 5)) {
    const int groups_k16 = n1 >> 4;
    const int num_kb = ceil_div(n1, block_k);
    int g_begin, g_end;
    if ((groups_k16 % groups_per_kb) == 0 && num_kb >= 8) {
      g_begin = ((warp * num_kb) >> 3) * groups_per_kb;
      g_end = (((warp + 1) * num_kb) >> 3) * groups_per_kb;
    } else {
      g_begin = (warp * groups_k16) >> 3;
      g_end = ((warp + 1) * groups_k16) >> 3;
    }
    const int nb = (block_n == 32) ? cta : ((cta * 32) / block_n);
    const uint4* const cp =
        reinterpret_cast<const uint4*>(w2_codes) +
        (static_cast<size_t>(cta) * groups_k16 + g_begin) * 32u + lane;
    const float* const sr = w2_scales + static_cast<size_t>(nb) * num_kb;
    const half* const ap =
        mid_fp16 + static_cast<size_t>(safe_row) * n1 +
        static_cast<size_t>(g_begin) * 16;

    MmaAcc8 total = c2_fp8_qpn8_m8_kslice<false, true>(
        cp, sr, ap, g_begin, g_end, groups_per_kb);
    total.store_smem_tile<32>(p[warp], 0, lane);
    __syncthreads();

    const int row = tid >> 5;
    if (row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += p[w][tid];
      out_fp16[static_cast<size_t>(row) * n2 + cta * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
  }
}

template <int SK1>
inline int chain2_coal32_max_resident_cached(int dev_id) {
  static std::atomic<int> cache[16]{};
  if (dev_id >= 0 && dev_id < 16) {
    const int v = cache[dev_id].load(std::memory_order_relaxed);
    if (v > 0) return v;
  }
  int sm = 0, bpsm = 0;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &bpsm, fp8_qpn8_chain2_coal32_m8_sm70_kernel<SK1>, 256, 0) !=
          cudaSuccess) {
    return 0;
  }
  const int cap = sm * bpsm;
  if (dev_id >= 0 && dev_id < 16 && cap > 0) {
    cache[dev_id].store(cap, std::memory_order_relaxed);
  }
  return cap;
}

// ============================================================================
// Wave-10b Single-Kernel 2-Stage QKV Chain (M <= 8, K = 5120 -> 1280+512 -> 4096[+1024]):
//   - Phase 1: 112 16-col tiles x Split-K=2 = 224 CTAs (full V100 SM saturation!)
//              computing wq_a ([M, 1280]) and wkv ([M, 512]) concurrently.
//   - Self-resetting 224-CTA grid barrier (CTAs >= p2_ctas exit immediately!).
//   - Phase 2: 128 (or 160 w/ idx.wq_b) CTAs cache RMSNorm(q_lat) once in 20 KiB
//              SMEM and run pure HMMA884 -> q_out ([M, 4096]) [+ idx_out ([M, 1024])].
//   - <= 70 regs, 20.5 KiB SMEM (3 CTAs/SM = 240 resident >= 224), lmem == 0B!
// ============================================================================
__global__ __launch_bounds__(256, 3) void fp8_qpn8_qkv_chain_m8_sm70_kernel(
    const half* __restrict__ x_fp16,
    const void* __restrict__ wqa_codes, const float* __restrict__ wqa_scales,
    const void* __restrict__ wkv_codes, const float* __restrict__ wkv_scales,
    const half* __restrict__ q_norm_w_fp16,
    const void* __restrict__ wqb_codes, const float* __restrict__ wqb_scales,
    const void* __restrict__ idx_codes, const float* __restrict__ idx_scales,
    half* __restrict__ q_lat_fp16, half* __restrict__ kv_lat_fp16,
    float* __restrict__ ws_part_fp32, half* __restrict__ q_out_fp16,
    half* __restrict__ idx_out_fp16, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, int32_t has_idx) {
  __shared__ union {
    float p1[16][128];              // 8,192 B
    __align__(16) half a[8][1280];  // 20,480 B
    float p2[8][256];               // 8,192 B
  } s_mem;
  __shared__ bool s_last_pair;

  const uint32_t base_gen = c2_ld_vol_u32(g_v41_qkv_chain_ctrl + 1);
  const int cta = static_cast<int>(blockIdx.x);  // 0..223
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groups_per_kb = block_k >> 4;

  // Phase 1: 112 16-col tiles (80 wq_a + 32 wkv) x Split-K=2 = 224 CTAs.
  {
    const int t16 = (cta < 112) ? cta : (cta - 112);
    const int sk = (cta < 112) ? 0 : 1;
    const bool is_kv = (t16 >= 80);
    const int lt16 = is_kv ? (t16 - 80) : t16;
    const void* const wc = is_kv ? wkv_codes : wqa_codes;
    const float* const ws = is_kv ? wkv_scales : wqa_scales;

    const int qp = (lane >> 2) & 3;
    const int eff_w = (warp << 1) | (qp >> 1);
    const int mapped_lane =
        (lane & 19) | (((qp & 1) + ((lt16 & 1) << 1)) << 2);
    const int local_tile = lt16 >> 1;
    const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int safe_row = (local_row < m) ? local_row : 0;
    const int g_begin = sk * 160 + eff_w * 10;
    const int num_kb = ceil_div(5120, block_k);
    const int nb = (block_n == 32) ? local_tile : ((local_tile * 32) / block_n);
    const uint4* const code_ptr =
        reinterpret_cast<const uint4*>(wc) +
        (static_cast<size_t>(local_tile) * 320 + g_begin) * 32u + mapped_lane;
    const float* const scale_row = ws + static_cast<size_t>(nb) * num_kb;
    const half* const a_ptr = x_fp16 + static_cast<size_t>(safe_row) * 5120 +
                              static_cast<size_t>(g_begin) * 16;

    MmaAcc8 total = c2_fp8_qpn8_m8_kslice<false>(
        code_ptr, scale_row, a_ptr, g_begin, g_begin + 10, groups_per_kb);
    c2_store_smem_8x16(total, s_mem.p1[eff_w], lane);
    __syncthreads();

    if (tid < 128) {
      const int row = tid >> 4;
      const int c16 = tid & 15;
      if (row < m) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < 16; ++s) sum += s_mem.p1[s][tid];
        ws_part_fp32[(static_cast<size_t>(sk) * m + row) * 1792 + t16 * 16 +
                     c16] = sum;
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      s_last_pair = (atomicAdd(&g_v41_qkv_chain_pair_done[t16], 1u) == 1u);
    }
    __syncthreads();
    if (s_last_pair) {
      if (tid == 0) c2_st_vol_u32(&g_v41_qkv_chain_pair_done[t16], 0u);
      if (tid < 128) {
        const int row = tid >> 4;
        const int c16 = tid & 15;
        if (row < m) {
          const size_t off = static_cast<size_t>(row) * 1792 + t16 * 16 + c16;
          const float v = __ldcg(ws_part_fp32 + off) +
                          __ldcg(ws_part_fp32 + static_cast<size_t>(m) * 1792 +
                                 off);
          if (!is_kv) {
            q_lat_fp16[static_cast<size_t>(row) * 1280 + lt16 * 16 + c16] =
                __float2half_rn(v);
          } else {
            kv_lat_fp16[static_cast<size_t>(row) * 512 + lt16 * 16 + c16] =
                __float2half_rn(v);
          }
        }
      }
    }
  }

  // Self-resetting 224-CTA grid barrier (CTAs >= p2_ctas exit immediately!).
  __threadfence();
  __syncthreads();
  const int p2_ctas = (has_idx != 0) ? 160 : 128;
  if (tid == 0) {
    if (atomicAdd(g_v41_qkv_chain_ctrl + 0, 1u) == 223u) {
      c2_st_vol_u32(g_v41_qkv_chain_ctrl + 0, 0u);
      __threadfence();
      c2_st_vol_u32(g_v41_qkv_chain_ctrl + 1, base_gen + 1u);
    } else if (cta < p2_ctas) {
      const long long t0 = clock64();
      unsigned iter = 0u;
      while (c2_ld_vol_u32(g_v41_qkv_chain_ctrl + 1) == base_gen) {
        if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
          __trap();
        }
      }
    }
  }
  if (cta >= p2_ctas) return;
  __syncthreads();

  // Phase 2: SMEM-cached RMSNorm(q_lat) -> pure HMMA wq_b [+ idx.wq_b].
  if (warp < m) {
    const uint4* const in_row = reinterpret_cast<const uint4*>(
        q_lat_fp16 + static_cast<size_t>(warp) * 1280);
    const uint4* const nw_u4 = reinterpret_cast<const uint4*>(q_norm_w_fp16);
    uint4 x_reg[5];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const uint4 v = __ldcg(in_row + lane + i * 32);
      x_reg[i] = v;
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      sq = fmaf(
          f3.y, f3.y,
          fmaf(f3.x, f3.x,
               fmaf(f2.y, f2.y,
                    fmaf(f2.x, f2.x,
                         fmaf(f1.y, f1.y,
                              fmaf(f1.x, f1.x,
                                   fmaf(f0.y, f0.y, fmaf(f0.x, f0.x, sq))))))));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / 1280.0f) + norm_eps);
    uint4* const dst_row = reinterpret_cast<uint4*>(&s_mem.a[warp][0]);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int idx = lane + i * 32;
      const uint4 v = x_reg[i];
      const uint4 w = __ldg(nw_u4 + idx);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w.x));
      const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w.y));
      const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w.z));
      const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w.w));
      const half2 h0 =
          __floats2half2_rn(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y);
      const half2 h1 =
          __floats2half2_rn(f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y);
      const half2 h2 =
          __floats2half2_rn(f2.x * inv_rms * w2.x, f2.y * inv_rms * w2.y);
      const half2 h3 =
          __floats2half2_rn(f3.x * inv_rms * w3.x, f3.y * inv_rms * w3.y);
      dst_row[idx] = make_uint4(c2_pack_h2(h0), c2_pack_h2(h1), c2_pack_h2(h2),
                                c2_pack_h2(h3));
    }
  }
  __syncthreads();

  const bool is_idx = (cta >= 128);
  const int lt = is_idx ? (cta - 128) : cta;
  const void* const wc = is_idx ? idx_codes : wqb_codes;
  const float* const ws = is_idx ? idx_scales : wqb_scales;
  const int out_n = is_idx ? 1024 : 4096;
  half* const dst = is_idx ? idx_out_fp16 : q_out_fp16;

  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;
  const int g_begin = warp * 10;
  const int num_kb = ceil_div(1280, block_k);
  const int nb = (block_n == 32) ? lt : ((lt * 32) / block_n);
  const uint4* const code_ptr =
      reinterpret_cast<const uint4*>(wc) +
      (static_cast<size_t>(lt) * 80 + g_begin) * 32u + lane;
  const float* const scale_row = ws + static_cast<size_t>(nb) * num_kb;
  const half* const a_ptr = &s_mem.a[safe_row][g_begin * 16];

  MmaAcc8 total = c2_fp8_qpn8_m8_kslice<true>(
      code_ptr, scale_row, a_ptr, g_begin, g_begin + 10, groups_per_kb);
  __syncthreads();
  total.store_smem_tile<32>(s_mem.p2[warp], 0, lane);
  __syncthreads();

  const int row = tid >> 5;
  if (row < m) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_mem.p2[w][tid];
    dst[static_cast<size_t>(row) * out_n + lt * 32 + (tid & 31)] =
        __float2half_rn(sum);
  }
}

inline int qkv_chain_max_resident_cached(int dev_id) {
  static std::atomic<int> cache[16]{};
  if (dev_id >= 0 && dev_id < 16) {
    const int v = cache[dev_id].load(std::memory_order_relaxed);
    if (v > 0) return v;
  }
  int sm = 0;
  int bpsm = 0;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &bpsm, fp8_qpn8_qkv_chain_m8_sm70_kernel, 256, 0) != cudaSuccess) {
    return 0;
  }
  const int cap = sm * bpsm;
  if (dev_id >= 0 && dev_id < 16 && cap > 0) {
    cache[dev_id].store(cap, std::memory_order_relaxed);
  }
  return cap;
}

__device__ uint32_t g_v41_woa2g_done[192] = {0u};

// Zero-barrier 2-group FP8-QPN8 wo_a (2 x [1024, 4096], M <= 24, SK=2):
// M16=true reads weights ONCE for M=9..16 (2x less HBM traffic at C=16!).
template <bool M16>
__global__ __launch_bounds__(256, M16 ? 3 : 4) void fp8_qpn8_woa_2grp_sk2_m24_kernel(
    const half* __restrict__ a_fp16, const void* __restrict__ w1_codes,
    const float* __restrict__ w1_scales, half* __restrict__ mid_fp16,
    float* __restrict__ ws_part_fp32, int32_t m_stride, int32_t m,
    int32_t block_n, int32_t block_k) {
  __shared__ float s_p[8][256];
  __shared__ bool s_last;

  const int tile = static_cast<int>(blockIdx.x) & 63;
  const int sk = static_cast<int>(blockIdx.x) >> 6;  // 0 or 1
  const int mb = M16 ? 0 : static_cast<int>(blockIdx.y);
  const int m0 = mb * 8;
  const int m_rem = M16 ? m : min(8, m - m0);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = tile >> 5;  // 0 or 1
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int g_begin = sk * 128 + warp * 16;
  const int groups_per_kb = block_k >> 4;
  const int num_kb = ceil_div(4096, block_k);
  const int nb = (block_n == 32) ? tile : ((tile * 32) / block_n);

  const uint4* const cp =
      reinterpret_cast<const uint4*>(w1_codes) +
      (static_cast<size_t>(tile) * 256 + g_begin) * 32u + lane;
  const float* const sr = w1_scales + static_cast<size_t>(nb) * num_kb;
  const half* const a_grp = a_fp16 + static_cast<size_t>(grp) * m_stride * 4096 +
                            static_cast<size_t>(g_begin) * 16;
  const int r = tid >> 5;
  const int c = tid & 31;

  if constexpr (!M16) {
    const int safe_row = m0 + ((local_row < m_rem) ? local_row : 0);
    MmaAcc8 total = c2_fp8_qpn8_m8_kslice<false>(
        cp, sr, a_grp + static_cast<size_t>(safe_row) * 4096, g_begin,
        g_begin + 16, groups_per_kb);
    total.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m_rem) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + m0 + r) * 2048 + tile * 32 +
                   c] = sum;
    }
  } else {
    const int sr0 = (local_row < 8) ? local_row : 0;
    const int sr1 = (local_row < m - 8) ? (8 + local_row) : 0;
    MmaAcc8 t0, t1;
    wload::fp8_qpn8_m16_kslice_v2<false>(
        cp, sr, a_grp + static_cast<size_t>(sr0) * 4096,
        a_grp + static_cast<size_t>(sr1) * 4096, g_begin, g_begin + 16,
        groups_per_kb, t0, t1);
    t0.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + r) * 2048 + tile * 32 + c] =
          sum;
    }
    __syncthreads();
    t1.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m - 8) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + 8 + r) * 2048 + tile * 32 +
                   c] = sum;
    }
  }
  __threadfence();
  __syncthreads();
  const int done_idx = mb * 64 + tile;
  if (tid == 0) {
    s_last = (atomicAdd(&g_v41_woa2g_done[done_idx], 1u) == 1u);
  }
  __syncthreads();
  if (!s_last) return;
  if (tid == 0) c2_st_vol_u32(&g_v41_woa2g_done[done_idx], 0u);
  if constexpr (!M16) {
    if (r < m_rem) {
      const size_t off = static_cast<size_t>(m0 + r) * 2048 + tile * 32 + c;
      const float v = __ldcg(ws_part_fp32 + off) +
                      __ldcg(ws_part_fp32 + static_cast<size_t>(m) * 2048 + off);
      mid_fp16[off] = __float2half_rn(v);
    }
  } else {
    for (int row = r; row < m; row += 8) {
      const size_t off = static_cast<size_t>(row) * 2048 + tile * 32 + c;
      const float v = __ldcg(ws_part_fp32 + off) +
                      __ldcg(ws_part_fp32 + static_cast<size_t>(m) * 2048 + off);
      mid_fp16[off] = __float2half_rn(v);
    }
  }
}

// L1-cached FP8-QPN8 wo_b ([n2, 2048], M <= 24, SK=1, zero atomic).
// M16=true reads weights ONCE for M=9..16 (2x less HBM traffic at C=16!).
template <bool M16>
__global__ __launch_bounds__(256, M16 ? 3 : 4) void fp8_qpn8_wob_2048_m24_kernel(
    const half* __restrict__ mid_fp16, const void* __restrict__ w2_codes,
    const float* __restrict__ w2_scales, half* __restrict__ out_fp16, int32_t m,
    int32_t n2, int32_t block_n, int32_t block_k) {
  __shared__ float s_p[8][256];

  const int tile = static_cast<int>(blockIdx.x);
  const int mb = M16 ? 0 : static_cast<int>(blockIdx.y);
  const int m0 = mb * 8;
  const int m_rem = M16 ? m : min(8, m - m0);
  if (m_rem <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int g_begin = warp * 16;
  const int groups_per_kb = block_k >> 4;
  const int num_kb = ceil_div(2048, block_k);
  const int nb = (block_n == 32) ? tile : ((tile * 32) / block_n);

  const uint4* const cp =
      reinterpret_cast<const uint4*>(w2_codes) +
      (static_cast<size_t>(tile) * 128 + g_begin) * 32u + lane;
  const float* const sr = w2_scales + static_cast<size_t>(nb) * num_kb;
  const int r = tid >> 5;

  if constexpr (!M16) {
    const int safe_row = m0 + ((local_row < m_rem) ? local_row : 0);
    const half* const mp =
        mid_fp16 + static_cast<size_t>(safe_row) * 2048 + g_begin * 16;
    MmaAcc8 total = c2_fp8_qpn8_m8_kslice<false, false>(
        cp, sr, mp, g_begin, g_begin + 16, groups_per_kb);
    total.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m_rem) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      out_fp16[static_cast<size_t>(m0 + r) * n2 + tile * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
  } else {
    const int sr0 = (local_row < 8) ? local_row : 0;
    const int sr1 = (local_row < m - 8) ? (8 + local_row) : 0;
    MmaAcc8 t0, t1;
    wload::fp8_qpn8_m16_kslice_v2<false>(
        cp, sr, mid_fp16 + static_cast<size_t>(sr0) * 2048 + g_begin * 16,
        mid_fp16 + static_cast<size_t>(sr1) * 2048 + g_begin * 16, g_begin,
        g_begin + 16, groups_per_kb, t0, t1);
    t0.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      out_fp16[static_cast<size_t>(r) * n2 + tile * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
    __syncthreads();
    t1.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m - 8) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      out_fp16[static_cast<size_t>(8 + r) * n2 + tile * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_dense_fp8_qpn8_chain2_m8(
    OnecatSession sess, const void* a_fp16, const void* w1_codes,
    const float* w1_scales, const void* w2_codes, const float* w2_scales,
    void* mid_fp16, void* out_fp16, float* ws_part_fp32, size_t ws_bytes,
    int32_t m, int32_t k1, int32_t n1, int32_t n2, int32_t block_n,
    int32_t block_k, OnecatStream stream) {
  if (m <= 0) return ONECAT_OK;
  if (!a_fp16 || !w1_codes || !w1_scales || !w2_codes || !w2_scales ||
      !mid_fp16 || !out_fp16) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_chain2_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool is_tp4_2grp =
      (n1 == 2048 && k1 == 4096 && m <= 24 && n2 > 0 && (n2 & 31) == 0 &&
       block_n > 0 && (block_n & 31) == 0 && block_k > 0 &&
       (block_k & 15) == 0 && (16 % (block_k >> 4)) == 0 &&
       ws_part_fp32 != nullptr &&
       ws_bytes >= 2u * static_cast<size_t>(m) * 2048u * sizeof(float));
  if (!is_tp4_2grp &&
      (m > 8 || k1 <= 0 || (k1 & 511) != 0 || n1 <= 0 || (n1 & 31) != 0 ||
       n1 > 1024 || n2 <= 0 || (n2 & 31) != 0 || block_n <= 0 ||
       (block_n & 31) != 0 || block_k <= 0 || (block_k & 15) != 0)) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_chain2_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_dense_fp8_qpn8_chain2_m8");
  }
  const uint32_t n1_tiles32 = static_cast<uint32_t>(n1 >> 5);
  const uint32_t n2_tiles = static_cast<uint32_t>(n2 >> 5);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (is_tp4_2grp) {
    const uint32_t m_tiles = static_cast<uint32_t>((m + 7) >> 3);
    if (m > 8 && m <= 16) {
      fp8_qpn8_woa_2grp_sk2_m24_kernel<true><<<128u, 256, 0, cu_stream>>>(
          static_cast<const half*>(a_fp16), w1_codes, w1_scales,
          static_cast<half*>(mid_fp16), ws_part_fp32, m, m, block_n, block_k);
      OnecatStatus st = check_kernel_launch("fp8_qpn8_woa_2grp_sk2_m24_kernel");
      if (st != ONECAT_OK) return st;
      fp8_qpn8_wob_2048_m24_kernel<false>
          <<<dim3(n2_tiles, m_tiles), 256, 0, cu_stream>>>(
              static_cast<const half*>(mid_fp16), w2_codes, w2_scales,
              static_cast<half*>(out_fp16), m, n2, block_n, block_k);
      return check_kernel_launch("fp8_qpn8_wob_2048_m24_kernel");
    }
    if (m > 16) {
      const auto* a_h = static_cast<const half*>(a_fp16);
      auto* mid_h = static_cast<half*>(mid_fp16);
      fp8_qpn8_woa_2grp_sk2_m24_kernel<true><<<128u, 256, 0, cu_stream>>>(
          a_h, w1_codes, w1_scales, mid_h, ws_part_fp32, m, 16, block_n,
          block_k);
      OnecatStatus st = check_kernel_launch("fp8_qpn8_woa_2grp_sk2_m24_kernel");
      if (st != ONECAT_OK) return st;
      fp8_qpn8_woa_2grp_sk2_m24_kernel<false><<<128u, 256, 0, cu_stream>>>(
          a_h + 16 * 4096, w1_codes, w1_scales, mid_h + 16 * 2048,
          ws_part_fp32, m, m - 16, block_n, block_k);
      st = check_kernel_launch("fp8_qpn8_woa_2grp_sk2_m24_kernel");
      if (st != ONECAT_OK) return st;
      fp8_qpn8_wob_2048_m24_kernel<false>
          <<<dim3(n2_tiles, m_tiles), 256, 0, cu_stream>>>(
              mid_h, w2_codes, w2_scales, static_cast<half*>(out_fp16), m, n2,
              block_n, block_k);
      return check_kernel_launch("fp8_qpn8_wob_2048_m24_kernel");
    }
    fp8_qpn8_woa_2grp_sk2_m24_kernel<false>
        <<<dim3(128u, m_tiles), 256, 0, cu_stream>>>(
            static_cast<const half*>(a_fp16), w1_codes, w1_scales,
            static_cast<half*>(mid_fp16), ws_part_fp32, m, m, block_n, block_k);
    OnecatStatus st = check_kernel_launch("fp8_qpn8_woa_2grp_sk2_m24_kernel");
    if (st != ONECAT_OK) return st;
    fp8_qpn8_wob_2048_m24_kernel<false>
        <<<dim3(n2_tiles, m_tiles), 256, 0, cu_stream>>>(
            static_cast<const half*>(mid_fp16), w2_codes, w2_scales,
            static_cast<half*>(out_fp16), m, n2, block_n, block_k);
    return check_kernel_launch("fp8_qpn8_wob_2048_m24_kernel");
  }
  // Reserve >= 64 resident CTAs (~16-21 SMs on V100) so concurrent high-priority
  // PP IB NCCL recv/send CTAs on Stage Rank 0 can never starve the grid barrier.
  constexpr int kReserveCtas = 64;
  if (n1_tiles32 <= 16u && ((k1 & 2047) == 0) && ws_part_fp32 != nullptr &&
      ws_bytes >= 8u * static_cast<size_t>(m) * n1 * sizeof(float)) {
    const uint32_t p1_ctas = n1_tiles32 * 8u;
    const uint32_t grid_ctas = (p1_ctas > n2_tiles) ? p1_ctas : n2_tiles;
    if (chain2_coal32_max_resident_cached<8>(dev_id) >=
        static_cast<int>(grid_ctas) + kReserveCtas) {
      fp8_qpn8_chain2_coal32_m8_sm70_kernel<8>
          <<<grid_ctas, 256, 0, cu_stream>>>(
              static_cast<const half*>(a_fp16), w1_codes, w1_scales, w2_codes,
              w2_scales, static_cast<half*>(mid_fp16),
              static_cast<half*>(out_fp16), ws_part_fp32, m, k1, n1, n2,
              block_n, block_k, grid_ctas);
      return check_kernel_launch("fp8_qpn8_chain2_coal32_m8_sm70_kernel<8>");
    }
  } else if (n1_tiles32 <= 32u && ((k1 & 1023) == 0) &&
             ws_part_fp32 != nullptr &&
             ws_bytes >= 4u * static_cast<size_t>(m) * n1 * sizeof(float)) {
    const uint32_t p1_ctas = n1_tiles32 * 4u;
    const uint32_t grid_ctas = (p1_ctas > n2_tiles) ? p1_ctas : n2_tiles;
    if (chain2_coal32_max_resident_cached<4>(dev_id) >=
        static_cast<int>(grid_ctas) + kReserveCtas) {
      fp8_qpn8_chain2_coal32_m8_sm70_kernel<4>
          <<<grid_ctas, 256, 0, cu_stream>>>(
              static_cast<const half*>(a_fp16), w1_codes, w1_scales, w2_codes,
              w2_scales, static_cast<half*>(mid_fp16),
              static_cast<half*>(out_fp16), ws_part_fp32, m, k1, n1, n2,
              block_n, block_k, grid_ctas);
      return check_kernel_launch("fp8_qpn8_chain2_coal32_m8_sm70_kernel<4>");
    }
  }

  const uint32_t n_tiles8 = static_cast<uint32_t>(n1 >> 3);
  const size_t need_ws = 2u * static_cast<size_t>(m) * n1 * sizeof(float);
  const bool use_sk2 = (n_tiles8 <= 80u) && ((k1 & 1023) == 0) &&
                       (ws_part_fp32 != nullptr) && (ws_bytes >= need_ws);
  const uint32_t p1_ctas = use_sk2 ? (n_tiles8 * 2u) : n_tiles8;
  const uint32_t grid_ctas = (p1_ctas > n2_tiles) ? p1_ctas : n2_tiles;
  const int max_res = use_sk2 ? chain2_max_resident_cached<true>(dev_id)
                              : chain2_max_resident_cached<false>(dev_id);
  if (max_res < static_cast<int>(grid_ctas) + kReserveCtas) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_chain2_m8: insufficient resident CTAs");
    return ONECAT_ERR_UNSUPPORTED;
  }

  if (use_sk2) {
    fp8_qpn8_chain2_m8_sm70_kernel<true><<<grid_ctas, 256, 0, cu_stream>>>(
        static_cast<const half*>(a_fp16), w1_codes, w1_scales, w2_codes,
        w2_scales, static_cast<half*>(mid_fp16), static_cast<half*>(out_fp16),
        ws_part_fp32, m, k1, n1, n2, block_n, block_k, grid_ctas);
    return check_kernel_launch("fp8_qpn8_chain2_m8_sm70_kernel<sk2>");
  }
  fp8_qpn8_chain2_m8_sm70_kernel<false><<<grid_ctas, 256, 0, cu_stream>>>(
      static_cast<const half*>(a_fp16), w1_codes, w1_scales, w2_codes,
      w2_scales, static_cast<half*>(mid_fp16), static_cast<half*>(out_fp16),
      ws_part_fp32, m, k1, n1, n2, block_n, block_k, grid_ctas);
  return check_kernel_launch("fp8_qpn8_chain2_m8_sm70_kernel<sk1>");
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_qkv_chain_m8(
    OnecatSession sess, const void* x_fp16, const void* wqa_codes,
    const float* wqa_scales, const void* wkv_codes, const float* wkv_scales,
    const void* q_norm_w_fp16, const void* wqb_codes, const float* wqb_scales,
    const void* idx_codes, const float* idx_scales, void* q_lat_fp16,
    void* kv_lat_fp16, void* q_out_fp16, void* idx_out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, OnecatStream stream) {
  if (m <= 0) return ONECAT_OK;
  if (!x_fp16 || !wqa_codes || !wqa_scales || !wkv_codes || !wkv_scales ||
      !q_norm_w_fp16 || !wqb_codes || !wqb_scales || !q_lat_fp16 ||
      !kv_lat_fp16 || !q_out_fp16 || !ws_part_fp32) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool has_idx =
      (idx_codes != nullptr && idx_scales != nullptr && idx_out_fp16 != nullptr);
  const size_t need_ws = 2u * static_cast<size_t>(m) * 1792u * sizeof(float);
  if (m > 8 || block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
      (block_k & 15) != 0 || (160 % (block_k >> 4)) != 0 ||
      (80 % (block_k >> 4)) != 0 || ws_bytes < need_ws) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_dense_fp8_qpn8_qkv_chain_m8");
  }
  if (qkv_chain_max_resident_cached(dev_id) < 224) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_m8: insufficient resident CTAs");
    return ONECAT_ERR_UNSUPPORTED;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  fp8_qpn8_qkv_chain_m8_sm70_kernel<<<224, 256, 0, cu_stream>>>(
      static_cast<const half*>(x_fp16), wqa_codes, wqa_scales, wkv_codes,
      wkv_scales, static_cast<const half*>(q_norm_w_fp16), wqb_codes,
      wqb_scales, idx_codes, idx_scales, static_cast<half*>(q_lat_fp16),
      static_cast<half*>(kv_lat_fp16), ws_part_fp32,
      static_cast<half*>(q_out_fp16), static_cast<half*>(idx_out_fp16), m,
      block_n, block_k, norm_eps, has_idx ? 1 : 0);
  return check_kernel_launch("fp8_qpn8_qkv_chain_m8_sm70_kernel");
}

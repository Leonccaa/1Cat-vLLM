// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Wave-10c TP8-Sharded QPN8 & FP16 Dense GEMMs with
// Inline 2-Hop Dual-Island NVLink P2P-LL AllGather (M <= 8, SM70).
//   1. `onecat_dense_fp8_qpn8_qkv_chain_sharded_m8`: 8x less Phase-1 HBM
//      (wq_a 160 + wkv 64 = 1.15 MB/rank) + 2-hop P2P-LL + single-CTA RMSNorm
//      + L2-direct Phase-2 wq_b[4096] [+ idx.wq_b[1024]] (~-0.85 ms / 43L!).
//   2. `onecat_dense_fp8_qpn8_sharded_ag_m8`: Sharded dense GEMM + AG
//      [5120, 15360] -> [640, 15360]/rank (78.6 -> 9.83 MB, -95 us!).
//   3. `onecat_dense_fp16_compressor_sharded_m8`: Fused ratio-2 Compressor
//      wkv+wgate [1024, 5120] -> [128, 5120]/rank (-80 us / 4L!).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "comm/nvlink_sharded_ll.cuh"
#include "../common/sm70_weight_loaders.cuh"

#include <atomic>

namespace {

using onecat::comm::ShLlPeers;
using onecat::comm::sh_ll_ag4_u2_tile;
using onecat::comm::sh_ll_ag8_u2_tile;
using onecat::comm::sh_ll_extract_peers;
using onecat::comm::sh_ll_ld_vol_u32;
using onecat::comm::sh_ll_st_vol_u32;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
namespace wload = onecat::sm70::wload;

__device__ uint32_t g_v41_qkv_tp8_ctrl[2] = {0u, 0u};
__device__ uint32_t g_v41_qkv_tp8_tile_done[8] = {0u};
__device__ uint32_t g_v41_mp_tp8_tile_done[24] = {0u};
__device__ uint32_t g_v41_mp_tp8_fin = 0u;
__device__ uint32_t g_v41_comp_tp8_tile_done[16] = {0u};
__device__ uint32_t g_v41_comp_tp8_fin = 0u;
__device__ uint32_t g_v41_qkv_tp4_tile_done[14] = {0u};
__device__ uint32_t g_v41_qkv_tp4_fin = 0u;
__device__ uint32_t g_v41_mp_tp4_tile_done[40] = {0u};
__device__ uint32_t g_v41_mp_tp4_fin = 0u;
__device__ uint32_t g_v41_comp_tp4_tile_done[32] = {0u};
__device__ uint32_t g_v41_comp_tp4_fin = 0u;

__device__ __forceinline__ uint32_t tp8_pack_h2(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void tp8_acc_fma_scale(MmaAcc8& dst,
                                                  const MmaAcc8& src,
                                                  float sc) {
  dst.v0 = fmaf(src.v0, sc, dst.v0);
  dst.v1 = fmaf(src.v1, sc, dst.v1);
  dst.v2 = fmaf(src.v2, sc, dst.v2);
  dst.v3 = fmaf(src.v3, sc, dst.v3);
  dst.v4 = fmaf(src.v4, sc, dst.v4);
  dst.v5 = fmaf(src.v5, sc, dst.v5);
  dst.v6 = fmaf(src.v6, sc, dst.v6);
  dst.v7 = fmaf(src.v7, sc, dst.v7);
}

template <bool L2CohA = false>
__device__ __forceinline__ MmaAcc8 tp8_fp8_qpn8_m8_kslice(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a_ptr, int g_begin, int g_end, int groups_per_kb) {
  MmaAcc8 total;
  total.zero();
  if (g_begin >= g_end) return total;
  MmaAcc8 blk;
  blk.zero();

  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;

  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;

#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) {
      next_q = __ldcs(code_ptr);
      code_ptr += 32;
    }
    const uint4 a01 = L2CohA ? __ldcg(reinterpret_cast<const uint4*>(a_ptr))
                             : __ldg(reinterpret_cast<const uint4*>(a_ptr));
    const uint4 a23 = L2CohA ? __ldcg(reinterpret_cast<const uint4*>(a_ptr + 8))
                             : __ldg(reinterpret_cast<const uint4*>(a_ptr + 8));
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    blk.mma(a01.x, a01.y, tp8_pack_h2(w0), tp8_pack_h2(w1));
    blk.mma(a01.z, a01.w, tp8_pack_h2(w2), tp8_pack_h2(w3));
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    blk.mma(a23.x, a23.y, tp8_pack_h2(w0), tp8_pack_h2(w1));
    blk.mma(a23.z, a23.w, tp8_pack_h2(w2), tp8_pack_h2(w3));
    a_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;

    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      tp8_acc_fma_scale(total, blk, sc);
      blk.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }
  return total;
}

template <bool L2CohA = false>
__device__ __forceinline__ void tp8_fp8_qpn8_m16_kslice(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a0_ptr, const half* __restrict__ a1_ptr,
    int g_begin, int g_end, int groups_per_kb, MmaAcc8& t0, MmaAcc8& t1) {
  t0.zero(); t1.zero();
  if (g_begin >= g_end) return;
  MmaAcc8 b0, b1; b0.zero(); b1.zero();
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;
  uint4 cur_q = __ldcs(code_ptr);
  code_ptr += 32;
#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) { next_q = __ldcs(code_ptr); code_ptr += 32; }
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    const uint32_t u0 = tp8_pack_h2(w0), u1 = tp8_pack_h2(w1),
                   u2 = tp8_pack_h2(w2), u3 = tp8_pack_h2(w3);
    const uint4 a00 = L2CohA ? __ldcg(reinterpret_cast<const uint4*>(a0_ptr))
                             : __ldg(reinterpret_cast<const uint4*>(a0_ptr));
    const uint4 a10 = L2CohA ? __ldcg(reinterpret_cast<const uint4*>(a1_ptr))
                             : __ldg(reinterpret_cast<const uint4*>(a1_ptr));
    b0.mma(a00.x, a00.y, u0, u1); b0.mma(a00.z, a00.w, u2, u3);
    b1.mma(a10.x, a10.y, u0, u1); b1.mma(a10.z, a10.w, u2, u3);
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    const uint32_t v0 = tp8_pack_h2(w0), v1 = tp8_pack_h2(w1),
                   v2 = tp8_pack_h2(w2), v3 = tp8_pack_h2(w3);
    const uint4 a01 = L2CohA ? __ldcg(reinterpret_cast<const uint4*>(a0_ptr + 8))
                             : __ldg(reinterpret_cast<const uint4*>(a0_ptr + 8));
    const uint4 a11 = L2CohA ? __ldcg(reinterpret_cast<const uint4*>(a1_ptr + 8))
                             : __ldg(reinterpret_cast<const uint4*>(a1_ptr + 8));
    b0.mma(a01.x, a01.y, v0, v1); b0.mma(a01.z, a01.w, v2, v3);
    b1.mma(a11.x, a11.y, v0, v1); b1.mma(a11.z, a11.w, v2, v3);
    a0_ptr += 16; a1_ptr += 16;
    if (g + 1 < g_end) cur_q = next_q;
    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      tp8_acc_fma_scale(t0, b0, sc); tp8_acc_fma_scale(t1, b1, sc);
      b0.zero(); b1.zero(); ++cur_kb; next_kb_g += groups_per_kb;
    }
  }
}

// ============================================================================
// 1. TP8-Sharded 32-Col Coalesced QKV Chain (M <= 8, 8x Less Phase-1 HBM)
// ============================================================================
__global__ __launch_bounds__(256, 4) void fp8_qpn8_qkv_chain_tp8_m8_sm70_kernel(
    ShLlPeers peers, const half* __restrict__ x_fp16,
    const void* __restrict__ wqa_codes, const float* __restrict__ wqa_scales,
    const void* __restrict__ wkv_codes, const float* __restrict__ wkv_scales,
    const half* __restrict__ q_norm_w_fp16,
    const void* __restrict__ wqb_codes, const float* __restrict__ wqb_scales,
    const void* __restrict__ idx_codes, const float* __restrict__ idx_scales,
    half* __restrict__ q_lat_fp16, half* __restrict__ kv_lat_fp16,
    float* __restrict__ ws_part_fp32, half* __restrict__ q_out_fp16,
    half* __restrict__ idx_out_fp16, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, int32_t has_idx) {
  constexpr int kLocalTiles = 7;  // 5 wq_a + 2 wkv
  constexpr int kSk = 20;
  constexpr int kP1Ctas = kLocalTiles * kSk;  // 140
  constexpr size_t kTileLlStride = 448u;

  __shared__ float s_p[8][256];  // 8,192 B (4 CTAs/SM = 320 resident!)
  __shared__ bool s_last_sk;
  __shared__ bool s_last_tile;

  const uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groups_per_kb = block_k >> 4;
  const int p2_ctas = (has_idx != 0) ? 160 : 128;
  const uint32_t extra_ctas =
      (p2_ctas > kP1Ctas) ? static_cast<uint32_t>(p2_ctas - kP1Ctas) : 0u;
  // Wait for all 7 Phase-1 tiles AND any extra Phase-2 CTAs before releasing
  // Phase 2 and advancing peers.seq_ptr (single atomic barrier!).
  const uint32_t expected_done =
      static_cast<uint32_t>(kLocalTiles) + extra_ctas;
  if (tid == 0) s_last_tile = false;
  __syncthreads();

  const size_t p1_part_floats = static_cast<size_t>(kSk) * m * 224u;
  half* const q_norm_ws = reinterpret_cast<half*>(
      ws_part_fp32 + ((p1_part_floats + 63u) & ~size_t(63u)));

  if (cta < kP1Ctas) {
    const int lt = cta % kLocalTiles;  // 0..4 wq_a, 5..6 wkv
    const int sk = cta / kLocalTiles;  // 0..19
    const bool is_kv = (lt >= 5);
    const int sub_lt = is_kv ? (lt - 5) : lt;
    const int global_tile =
        is_kv ? (peers.rank * 2 + sub_lt) : (peers.rank * 5 + sub_lt);
    const void* const wc = is_kv ? wkv_codes : wqa_codes;
    const float* const ws = is_kv ? wkv_scales : wqa_scales;

    const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int safe_row = (local_row < m) ? local_row : 0;
    const int g_begin = sk * 16 + warp * 2;
    const int num_kb = ceil_div(5120, block_k);
    const int nb =
        (block_n == 32) ? global_tile : ((global_tile * 32) / block_n);
    const uint4* const cp =
        reinterpret_cast<const uint4*>(wc) +
        (static_cast<size_t>(global_tile) * 320 + g_begin) * 32u + lane;
    const float* const sr = ws + static_cast<size_t>(nb) * num_kb;
    const half* const ap =
        x_fp16 + static_cast<size_t>(safe_row) * 5120 +
        static_cast<size_t>(g_begin) * 16;

    MmaAcc8 total = tp8_fp8_qpn8_m8_kslice<false>(
        cp, sr, ap, g_begin, g_begin + 2, groups_per_kb);
    total.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();

    const int row = tid >> 5;
    if (row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + row) * 224 + lt * 32 +
                   (tid & 31)] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      s_last_sk =
          (atomicAdd(&g_v41_qkv_tp8_tile_done[lt], 1u) ==
           static_cast<uint32_t>(kSk - 1));
    }
    __syncthreads();

    if (s_last_sk) {
      if (tid == 0) sh_ll_st_vol_u32(&g_v41_qkv_tp8_tile_done[lt], 0u);
      if (row < m) {
        const size_t base =
            static_cast<size_t>(row) * 224 + lt * 32 + (tid & 31);
        float tot = 0.0f;
#pragma unroll
        for (int s = 0; s < kSk; ++s) {
          tot += __ldcg(ws_part_fp32 + static_cast<size_t>(s) * m * 224 + base);
        }
        s_p[0][tid] = tot;
      }
      __syncthreads();

      const int n_u2 = m * 8;
      uint2 own_u2 = make_uint2(0u, 0u);
      if (tid < n_u2) {
        const int r_u2 = tid >> 3;
        const int c4 = (tid & 7) << 2;
        const float* const sp = &s_p[0][r_u2 * 32 + c4];
        const half2 h0 = __floats2half2_rn(sp[0], sp[1]);
        const half2 h1 = __floats2half2_rn(sp[2], sp[3]);
        own_u2 = make_uint2(tp8_pack_h2(h0), tp8_pack_h2(h1));
      }

      const size_t slot_off =
          static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
      const size_t tile_off =
          slot_off + static_cast<size_t>(lt) * kTileLlStride;
      const int r_u2 = tid >> 3;
      const int c4 = (tid & 7) << 2;
      sh_ll_ag8_u2_tile(
          peers, tile_off, tid, n_u2, own_u2, tag, [&](int32_t src_rk, uint2 v) {
            if (!is_kv) {
              const int col = (src_rk * 5 + sub_lt) * 32 + c4;
              *reinterpret_cast<uint2*>(
                  q_lat_fp16 + static_cast<size_t>(r_u2) * 1280 + col) = v;
            } else {
              const int col = (src_rk * 2 + sub_lt) * 32 + c4;
              *reinterpret_cast<uint2*>(
                  kv_lat_fp16 + static_cast<size_t>(r_u2) * 512 + col) = v;
            }
          });

      __threadfence();
      __syncthreads();
      if (tid == 0) {
        s_last_tile =
            (atomicAdd(g_v41_qkv_tp8_ctrl + 0, 1u) == expected_done - 1u);
      }
    }
  } else {
    if (tid == 0) {
      s_last_tile =
          (atomicAdd(g_v41_qkv_tp8_ctrl + 0, 1u) == expected_done - 1u);
    }
  }
  __syncthreads();

  if (s_last_tile) {
    if (tid == 0) {
      sh_ll_st_vol_u32(g_v41_qkv_tp8_ctrl + 0, 0u);
      sh_ll_st_vol_u32(peers.seq_ptr, tag);
    }
    if (warp < m) {
      const uint4* const in_row = reinterpret_cast<const uint4*>(
          q_lat_fp16 + static_cast<size_t>(warp) * 1280);
      const uint4* const nw_u4 =
          reinterpret_cast<const uint4*>(q_norm_w_fp16);
      uint4 x_reg[5];
      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const uint4 v = __ldcg(in_row + lane + i * 32);
        x_reg[i] = v;
        const float2 f0 =
            __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 =
            __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 =
            __half22float2(*reinterpret_cast<const half2*>(&v.w));
        sq = fmaf(
            f3.y, f3.y,
            fmaf(f3.x, f3.x,
                 fmaf(f2.y, f2.y,
                      fmaf(f2.x, f2.x,
                           fmaf(f1.y, f1.y,
                                fmaf(f1.x, f1.x,
                                     fmaf(f0.y, f0.y,
                                          fmaf(f0.x, f0.x, sq))))))));
      }
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
      }
      const float inv_rms = rsqrtf(sq * (1.0f / 1280.0f) + norm_eps);
      uint4* const dst_row = reinterpret_cast<uint4*>(
          q_norm_ws + static_cast<size_t>(warp) * 1280);
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int idx = lane + i * 32;
        const uint4 v = x_reg[i];
        const uint4 w = __ldg(nw_u4 + idx);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f2 =
            __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f3 =
            __half22float2(*reinterpret_cast<const half2*>(&v.w));
        const float2 w0 =
            __half22float2(*reinterpret_cast<const half2*>(&w.x));
        const float2 w1 =
            __half22float2(*reinterpret_cast<const half2*>(&w.y));
        const float2 w2 =
            __half22float2(*reinterpret_cast<const half2*>(&w.z));
        const float2 w3 =
            __half22float2(*reinterpret_cast<const half2*>(&w.w));
        const half2 h0 =
            __floats2half2_rn(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y);
        const half2 h1 =
            __floats2half2_rn(f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y);
        const half2 h2 =
            __floats2half2_rn(f2.x * inv_rms * w2.x, f2.y * inv_rms * w2.y);
        const half2 h3 =
            __floats2half2_rn(f3.x * inv_rms * w3.x, f3.y * inv_rms * w3.y);
        dst_row[idx] = make_uint4(tp8_pack_h2(h0), tp8_pack_h2(h1),
                                  tp8_pack_h2(h2), tp8_pack_h2(h3));
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      sh_ll_st_vol_u32(g_v41_qkv_tp8_ctrl + 1, tag);
    }
  }

  if (cta >= p2_ctas) return;
  if (!s_last_tile && tid == 0) {
    const long long t0 = clock64();
    unsigned iter = 0u;
    while (sh_ll_ld_vol_u32(g_v41_qkv_tp8_ctrl + 1) != tag) {
      if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
        __trap();
      }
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
  const uint4* const cp =
      reinterpret_cast<const uint4*>(wc) +
      (static_cast<size_t>(lt) * 80 + g_begin) * 32u + lane;
  const float* const sr = ws + static_cast<size_t>(nb) * num_kb;
  const half* const ap =
      q_norm_ws + static_cast<size_t>(safe_row) * 1280 + g_begin * 16;

  MmaAcc8 total = tp8_fp8_qpn8_m8_kslice<true>(
      cp, sr, ap, g_begin, g_begin + 10, groups_per_kb);
  total.store_smem_tile<32>(s_p[warp], 0, lane);
  __syncthreads();

  const int row = tid >> 5;
  if (row < m) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
    dst[static_cast<size_t>(row) * out_n + lt * 32 + (tid & 31)] =
        __float2half_rn(sum);
  }
}

inline int qkv_tp8_max_resident_cached(int dev_id) {
  static std::atomic<int> cache[16]{};
  if (dev_id >= 0 && dev_id < 16) {
    const int v = cache[dev_id].load(std::memory_order_relaxed);
    if (v > 0) return v;
  }
  int sm = 0, bpsm = 0;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &bpsm, fp8_qpn8_qkv_chain_tp8_m8_sm70_kernel, 256, 0) !=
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
// 2. TP8-Sharded QPN8 Dense GEMM + Inline 2-Hop P2P-LL AllGather (M <= 8)
// ============================================================================
__global__ __launch_bounds__(256, 4) void fp8_qpn8_tp8_sharded_ag_m8_kernel(
    ShLlPeers peers, const half* __restrict__ a_fp16,
    const void* __restrict__ w_codes, const float* __restrict__ w_scales,
    half* __restrict__ out_fp16, float* __restrict__ ws_part_fp32, int32_t m,
    int32_t n, int32_t k, int32_t block_n, int32_t block_k) {
  constexpr int kSk = 8;
  constexpr size_t kTileLlStride = 448u;
  __shared__ float s_p[8][256];
  __shared__ bool s_last_sk;

  const uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_tiles = n >> 8;
  const int lt = cta % local_tiles;
  const int sk = cta / local_tiles;
  const int global_tile = peers.rank * local_tiles + lt;

  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;
  const int groups_k16 = k >> 4;
  const int g_per_sk = groups_k16 / kSk;
  const int g_per_w = g_per_sk >> 3;
  const int g_begin = sk * g_per_sk + warp * g_per_w;
  const int groups_per_kb = block_k >> 4;
  const int num_kb = ceil_div(k, block_k);
  const int nb =
      (block_n == 32) ? global_tile : ((global_tile * 32) / block_n);

  const uint4* const cp =
      reinterpret_cast<const uint4*>(w_codes) +
      (static_cast<size_t>(global_tile) * groups_k16 + g_begin) * 32u + lane;
  const float* const sr = w_scales + static_cast<size_t>(nb) * num_kb;
  const half* const ap =
      a_fp16 + static_cast<size_t>(safe_row) * k +
      static_cast<size_t>(g_begin) * 16;

  MmaAcc8 total = tp8_fp8_qpn8_m8_kslice<false>(
      cp, sr, ap, g_begin, g_begin + g_per_w, groups_per_kb);
  total.store_smem_tile<32>(s_p[warp], 0, lane);
  __syncthreads();

  const int row = tid >> 5;
  const int local_n = local_tiles * 32;
  if (row < m) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
    ws_part_fp32[(static_cast<size_t>(sk) * m + row) * local_n + lt * 32 +
                 (tid & 31)] = sum;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    s_last_sk =
        (atomicAdd(&g_v41_mp_tp8_tile_done[lt], 1u) ==
         static_cast<uint32_t>(kSk - 1));
  }
  __syncthreads();
  if (!s_last_sk) return;

  if (tid == 0) sh_ll_st_vol_u32(&g_v41_mp_tp8_tile_done[lt], 0u);
  if (row < m) {
    const size_t base =
        static_cast<size_t>(row) * local_n + lt * 32 + (tid & 31);
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < kSk; ++s) {
      tot += __ldcg(ws_part_fp32 + static_cast<size_t>(s) * m * local_n + base);
    }
    s_p[0][tid] = tot;
  }
  __syncthreads();

  const int n_u2 = m * 8;
  uint2 own_u2 = make_uint2(0u, 0u);
  if (tid < n_u2) {
    const int r_u2 = tid >> 3;
    const int c4 = (tid & 7) << 2;
    const float* const sp = &s_p[0][r_u2 * 32 + c4];
    own_u2 = make_uint2(tp8_pack_h2(__floats2half2_rn(sp[0], sp[1])),
                        tp8_pack_h2(__floats2half2_rn(sp[2], sp[3])));
  }

  const size_t slot_off =
      static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
  const size_t tile_off = slot_off + static_cast<size_t>(lt) * kTileLlStride;
  const int r_u2 = tid >> 3;
  const int c4 = (tid & 7) << 2;
  sh_ll_ag8_u2_tile(
      peers, tile_off, tid, n_u2, own_u2, tag, [&](int32_t src_rk, uint2 v) {
        const int col = (src_rk * local_tiles + lt) * 32 + c4;
        *reinterpret_cast<uint2*>(
            out_fp16 + static_cast<size_t>(r_u2) * n + col) = v;
      });
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&g_v41_mp_tp8_fin, 1u) ==
        static_cast<uint32_t>(local_tiles - 1)) {
      sh_ll_st_vol_u32(&g_v41_mp_tp8_fin, 0u);
      sh_ll_st_vol_u32(peers.seq_ptr, tag);
    }
  }
}

// ============================================================================
// 3. TP8-Sharded Fused FP16 Compressor (wkv[512,5120] + wgate[512,5120])
// ============================================================================
__global__ __launch_bounds__(256, 4) void fp16_compressor_tp8_m8_kernel(
    ShLlPeers peers, const half* __restrict__ x_fp16,
    const half* __restrict__ wkv_fp16, const half* __restrict__ wgate_fp16,
    float* __restrict__ out_kv_fp32, float* __restrict__ out_score_fp32,
    float* __restrict__ ws_part_fp32, int32_t m) {
  constexpr int H = 5120;
  constexpr int kLocalTiles = 16;  // 8 wkv + 8 wgate (8 rows/tile)
  constexpr int kSk = 10;
  constexpr int kSteps = 2;
  constexpr size_t kTileLlStride = 448u;

  __shared__ union {
    struct {
      __align__(16) half w[2][8][264];
    } wbuf;
    float red[8][8][9];
  } s_mem;
  __shared__ float s_out[8][8];
  __shared__ bool s_last_sk;

  const uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lt = cta % kLocalTiles;
  const int sk = cta / kLocalTiles;
  const bool is_gate = (lt >= 8);
  const int sub_lt = is_gate ? (lt - 8) : lt;
  const int row0 = (peers.rank * 8 + sub_lt) * 8;
  const half* const w_mat = is_gate ? wgate_fp16 : wkv_fp16;

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_tok = (r < m) ? r : 0;
  const int w_ld_row = tid >> 5;
  const int w_ld_c8 = (tid & 31) * 8;
  const int k_sub = warp * 32 + qp * 8;
  const int k_start = sk * (kSteps * 256);

  const half* const x_row = x_fp16 + static_cast<size_t>(safe_tok) * H;
  const half* const w_row =
      w_mat + static_cast<size_t>(row0 + w_ld_row) * H + w_ld_c8;

  MmaAcc8 acc;
  acc.zero();
  *reinterpret_cast<uint4*>(&s_mem.wbuf.w[0][w_ld_row][w_ld_c8]) =
      __ldcs(reinterpret_cast<const uint4*>(w_row + k_start));
  __syncthreads();
  int buf = 0;

#pragma unroll 1
  for (int step = 0; step < kSteps; ++step) {
    const int k_base = k_start + step * 256;
    uint4 next_w{};
    if (step + 1 < kSteps) {
      next_w = __ldcs(reinterpret_cast<const uint4*>(w_row + k_base + 256));
    }
    const uint4 b01 =
        *reinterpret_cast<const uint4*>(&s_mem.wbuf.w[buf][r][k_sub]);
    const uint4 a01 =
        __ldg(reinterpret_cast<const uint4*>(x_row + k_base + k_sub));
    acc.mma(a01.x, a01.y, b01.x, b01.y);
    acc.mma(a01.z, a01.w, b01.z, b01.w);
    if (step + 1 < kSteps) {
      *reinterpret_cast<uint4*>(&s_mem.wbuf.w[buf ^ 1][w_ld_row][w_ld_c8]) =
          next_w;
      __syncthreads();
      buf ^= 1;
    }
  }
  __syncthreads();

  float c[8] = {acc.v0, acc.v1, acc.v2, acc.v3, acc.v4, acc.v5, acc.v6, acc.v7};
  const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int out_col = (((lane >> 1) & 1) << 1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = c[i];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    if (qp == 0) {
      s_mem.red[warp][out_row | (i & 2)][out_col | (i & 1) | ((i >> 2) << 2)] =
          v;
    }
  }
  __syncthreads();

  if (tid < 64) {
    const int rl = tid >> 3;
    const int cl = tid & 7;
    if (rl < m) {
      const float sum =
          ((s_mem.red[0][rl][cl] + s_mem.red[1][rl][cl]) +
           (s_mem.red[2][rl][cl] + s_mem.red[3][rl][cl])) +
          ((s_mem.red[4][rl][cl] + s_mem.red[5][rl][cl]) +
           (s_mem.red[6][rl][cl] + s_mem.red[7][rl][cl]));
      ws_part_fp32[(static_cast<size_t>(sk) * m + rl) * 128 + lt * 8 + cl] =
          sum;
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    s_last_sk =
        (atomicAdd(&g_v41_comp_tp8_tile_done[lt], 1u) ==
         static_cast<uint32_t>(kSk - 1));
  }
  __syncthreads();
  if (!s_last_sk) return;

  if (tid == 0) sh_ll_st_vol_u32(&g_v41_comp_tp8_tile_done[lt], 0u);
  if (tid < 64) {
    const int rl = tid >> 3;
    const int cl = tid & 7;
    if (rl < m) {
      const size_t base = static_cast<size_t>(rl) * 128 + lt * 8 + cl;
      float tot = 0.0f;
#pragma unroll
      for (int s = 0; s < kSk; ++s) {
        tot += __ldcg(ws_part_fp32 + static_cast<size_t>(s) * m * 128 + base);
      }
      s_out[rl][cl] = tot;
    }
  }
  __syncthreads();

  const int n_u2 = m * 4;
  uint2 own_u2 = make_uint2(0u, 0u);
  if (tid < n_u2) {
    const int rl = tid >> 2;
    const int c2 = (tid & 3) << 1;
    own_u2 = make_uint2(__float_as_uint(s_out[rl][c2]),
                        __float_as_uint(s_out[rl][c2 + 1]));
  }
  const size_t slot_off =
      static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
  const size_t tile_off = slot_off + static_cast<size_t>(lt) * kTileLlStride;
  const int rl = tid >> 2;
  const int c2 = (tid & 3) << 1;
  float* const dst_mat = is_gate ? out_score_fp32 : out_kv_fp32;
  sh_ll_ag8_u2_tile(
      peers, tile_off, tid, n_u2, own_u2, tag, [&](int32_t src_rk, uint2 v) {
        const int col = (src_rk * 8 + sub_lt) * 8 + c2;
        *reinterpret_cast<uint2*>(
            dst_mat + static_cast<size_t>(rl) * 512 + col) = v;
      });
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&g_v41_comp_tp8_fin, 1u) ==
        static_cast<uint32_t>(kLocalTiles - 1)) {
      sh_ll_st_vol_u32(&g_v41_comp_tp8_fin, 0u);
      sh_ll_st_vol_u32(peers.seq_ptr, tag);
    }
  }
}

// ============================================================================
// 4. TP4 1-Hop Sharded QKV Chain (2-Launch Zero-Barrier, M <= 16, 4x Less HBM)
// ============================================================================
__global__ __launch_bounds__(256, 2) void fp8_qpn8_qkv_p1_tp4_m16_kernel(
    ShLlPeers peers, const half* __restrict__ x_fp16,
    const void* __restrict__ wqa_codes, const float* __restrict__ wqa_scales,
    const void* __restrict__ wkv_codes, const float* __restrict__ wkv_scales,
    const half* __restrict__ q_norm_w_fp16, half* __restrict__ q_lat_fp16,
    half* __restrict__ kv_lat_fp16, float* __restrict__ ws_part_fp32,
    int32_t m, int32_t block_n, int32_t block_k, float norm_eps) {
  constexpr int kLocalTiles = 14;  // 10 wq_a + 4 wkv
  constexpr int kSk = 10;
  constexpr size_t kTileLlStride = 384u;  // 3 peers * 128 u4 (M <= 16)

  __shared__ float s_p[8][256];
  __shared__ bool s_last_sk;
  __shared__ bool s_last_tile;

  const uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lt = cta % kLocalTiles;
  const int sk = cta / kLocalTiles;
  const bool is_kv = (lt >= 10);
  const int sub_lt = is_kv ? (lt - 10) : lt;
  const int global_tile =
      is_kv ? (peers.rank * 4 + sub_lt) : (peers.rank * 10 + sub_lt);
  const void* const wc = is_kv ? wkv_codes : wqa_codes;
  const float* const ws = is_kv ? wkv_scales : wqa_scales;

  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int g_begin = sk * 32 + warp * 4;
  const int groups_per_kb = block_k >> 4;
  const int num_kb = ceil_div(5120, block_k);
  const int nb =
      (block_n == 32) ? global_tile : ((global_tile * 32) / block_n);
  const uint4* const cp =
      reinterpret_cast<const uint4*>(wc) +
      (static_cast<size_t>(global_tile) * 320 + g_begin) * 32u + lane;
  const float* const sr = ws + static_cast<size_t>(nb) * num_kb;
  const int m_tiles = (m + 7) >> 3;
  const int r = tid >> 5;
  const int c = tid & 31;

  if (m <= 8) {
    const int safe_row = (local_row < m) ? local_row : 0;
    const half* const ap =
        x_fp16 + static_cast<size_t>(safe_row) * 5120 +
        static_cast<size_t>(g_begin) * 16;
    MmaAcc8 total = tp8_fp8_qpn8_m8_kslice<false>(
        cp, sr, ap, g_begin, g_begin + 4, groups_per_kb);
    total.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + r) * 448 + lt * 32 + c] = sum;
    }
  } else {
    const int sr0 = (local_row < 8) ? local_row : 0;
    const int sr1 = (local_row < m - 8) ? (8 + local_row) : 0;
    MmaAcc8 t0, t1;
    tp8_fp8_qpn8_m16_kslice<false>(
        cp, sr,
        x_fp16 + static_cast<size_t>(sr0) * 5120 + static_cast<size_t>(g_begin) * 16,
        x_fp16 + static_cast<size_t>(sr1) * 5120 + static_cast<size_t>(g_begin) * 16,
        g_begin, g_begin + 4, groups_per_kb, t0, t1);
    t0.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + r) * 448 + lt * 32 + c] = sum;
    }
    __syncthreads();
    t1.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m - 8) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + 8 + r) * 448 + lt * 32 + c] = sum;
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    s_last_sk = (atomicAdd(&g_v41_qkv_tp4_tile_done[lt], 1u) ==
                 static_cast<uint32_t>(kSk - 1));
  }
  __syncthreads();
  if (!s_last_sk) return;

  if (tid == 0) sh_ll_st_vol_u32(&g_v41_qkv_tp4_tile_done[lt], 0u);
  for (int mb = 0; mb < m_tiles; ++mb) {
    const int m0 = mb * 8;
    const int m_rem = min(8, m - m0);
    if (r < m_rem) {
      const size_t base = static_cast<size_t>(m0 + r) * 448 + lt * 32 + c;
      float tot = 0.0f;
#pragma unroll
      for (int s = 0; s < kSk; ++s) {
        tot += __ldcg(ws_part_fp32 + static_cast<size_t>(s) * m * 448 + base);
      }
      s_p[mb][tid] = tot;
    }
  }
  __syncthreads();

  const int n_u2 = m * 8;
  uint2 own_u2 = make_uint2(0u, 0u);
  const int r_u2 = tid >> 3;
  const int c4 = (tid & 7) << 2;
  if (tid < n_u2) {
    const float* const sp = &s_p[r_u2 >> 3][(r_u2 & 7) * 32 + c4];
    own_u2 = make_uint2(tp8_pack_h2(__floats2half2_rn(sp[0], sp[1])),
                        tp8_pack_h2(__floats2half2_rn(sp[2], sp[3])));
  }
  const size_t slot_off =
      static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
  const size_t tile_off = slot_off + static_cast<size_t>(lt) * kTileLlStride;
  sh_ll_ag4_u2_tile<128u>(
      peers, tile_off, tid, n_u2, own_u2, tag, [&](int32_t src_rk, uint2 v) {
        if (!is_kv) {
          const int col = (src_rk * 10 + sub_lt) * 32 + c4;
          *reinterpret_cast<uint2*>(
              q_lat_fp16 + static_cast<size_t>(r_u2) * 1280 + col) = v;
        } else {
          const int col = (src_rk * 4 + sub_lt) * 32 + c4;
          *reinterpret_cast<uint2*>(
              kv_lat_fp16 + static_cast<size_t>(r_u2) * 512 + col) = v;
        }
      });

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    s_last_tile = (atomicAdd(&g_v41_qkv_tp4_fin, 1u) ==
                   static_cast<uint32_t>(kLocalTiles - 1));
  }
  __syncthreads();
  if (!s_last_tile) return;

  if (tid == 0) {
    sh_ll_st_vol_u32(&g_v41_qkv_tp4_fin, 0u);
    sh_ll_st_vol_u32(peers.seq_ptr, tag);
  }
  const size_t p1_part_floats = static_cast<size_t>(kSk) * m * 448u;
  half* const q_norm_ws = reinterpret_cast<half*>(
      ws_part_fp32 + ((p1_part_floats + 63u) & ~size_t(63u)));
  const uint4* const nw_u4 = reinterpret_cast<const uint4*>(q_norm_w_fp16);
  for (int row = warp; row < m; row += 8) {
    const uint4* const in_row = reinterpret_cast<const uint4*>(
        q_lat_fp16 + static_cast<size_t>(row) * 1280);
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
    uint4* const dst_row = reinterpret_cast<uint4*>(
        q_norm_ws + static_cast<size_t>(row) * 1280);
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
      dst_row[idx] = make_uint4(tp8_pack_h2(h0), tp8_pack_h2(h1),
                                tp8_pack_h2(h2), tp8_pack_h2(h3));
    }
  }
}

__global__ __launch_bounds__(256, 4) void fp8_qpn8_qkv_p2_tp4_m16_kernel(
    const half* __restrict__ q_norm_ws, const void* __restrict__ wqb_codes,
    const float* __restrict__ wqb_scales, const void* __restrict__ idx_codes,
    const float* __restrict__ idx_scales, half* __restrict__ q_out_fp16,
    half* __restrict__ idx_out_fp16, int32_t m, int32_t block_n,
    int32_t block_k) {
  __shared__ float s_p[8][256];
  const int cta = static_cast<int>(blockIdx.x);
  const bool is_idx = (cta >= 256);
  const int lt = is_idx ? (cta - 256) : cta;
  const void* const wc = is_idx ? idx_codes : wqb_codes;
  const float* const ws = is_idx ? idx_scales : wqb_scales;
  const int out_n = is_idx ? 1024 : 8192;
  half* const dst = is_idx ? idx_out_fp16 : q_out_fp16;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int g_begin = warp * 10;
  const int groups_per_kb = block_k >> 4;
  const int num_kb = ceil_div(1280, block_k);
  const int nb = (block_n == 32) ? lt : ((lt * 32) / block_n);
  const uint4* const cp =
      reinterpret_cast<const uint4*>(wc) +
      (static_cast<size_t>(lt) * 80 + g_begin) * 32u + lane;
  const float* const sr = ws + static_cast<size_t>(nb) * num_kb;
  const int r = tid >> 5;

  if (m <= 8) {
    const int safe_row = (local_row < m) ? local_row : 0;
    MmaAcc8 total = tp8_fp8_qpn8_m8_kslice<false>(
        cp, sr, q_norm_ws + static_cast<size_t>(safe_row) * 1280 + g_begin * 16,
        g_begin, g_begin + 10, groups_per_kb);
    total.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      dst[static_cast<size_t>(r) * out_n + lt * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
  } else {
    const int sr0 = (local_row < 8) ? local_row : 0;
    const int sr1 = (local_row < m - 8) ? (8 + local_row) : 0;
    MmaAcc8 t0, t1;
    tp8_fp8_qpn8_m16_kslice<false>(
        cp, sr, q_norm_ws + static_cast<size_t>(sr0) * 1280 + g_begin * 16,
        q_norm_ws + static_cast<size_t>(sr1) * 1280 + g_begin * 16, g_begin,
        g_begin + 10, groups_per_kb, t0, t1);
    t0.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      dst[static_cast<size_t>(r) * out_n + lt * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
    __syncthreads();
    t1.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m - 8) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      dst[static_cast<size_t>(8 + r) * out_n + lt * 32 + (tid & 31)] =
          __float2half_rn(sum);
    }
  }
}

// ============================================================================
// 5. TP4 1-Hop Sharded QPN8 Dense GEMM + AG (M <= 16, main_proj 4x Less HBM)
// ============================================================================
__global__ __launch_bounds__(256, 4) void fp8_qpn8_tp4_sharded_ag_m16_kernel(
    ShLlPeers peers, const half* __restrict__ a_fp16,
    const void* __restrict__ w_codes, const float* __restrict__ w_scales,
    half* __restrict__ out_fp16, float* __restrict__ ws_part_fp32, int32_t m,
    int32_t n, int32_t k, int32_t block_n, int32_t block_k) {
  constexpr int kSk = 4;
  constexpr size_t kTileLlStride = 384u;
  __shared__ float s_p[8][256];
  __shared__ bool s_last_sk;

  const uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_tiles = n >> 7;  // (n/4)/32 = 40 for n=5120
  const int lt = cta % local_tiles;
  const int sk = cta / local_tiles;
  const int global_tile = peers.rank * local_tiles + lt;

  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int g_per_sk = groups_k16 / kSk;
  const int g_per_w = g_per_sk >> 3;
  const int g_begin = sk * g_per_sk + warp * g_per_w;
  const int groups_per_kb = block_k >> 4;
  const int num_kb = ceil_div(k, block_k);
  const int nb =
      (block_n == 32) ? global_tile : ((global_tile * 32) / block_n);
  const uint4* const cp =
      reinterpret_cast<const uint4*>(w_codes) +
      (static_cast<size_t>(global_tile) * groups_k16 + g_begin) * 32u + lane;
  const float* const sr = w_scales + static_cast<size_t>(nb) * num_kb;
  const int m_tiles = (m + 7) >> 3;
  const int r = tid >> 5;
  const int c = tid & 31;
  const int local_n = local_tiles * 32;

  for (int mb = 0; mb < m_tiles; ++mb) {
    const int m0 = mb * 8;
    const int m_rem = min(8, m - m0);
    const int safe_row = m0 + ((local_row < m_rem) ? local_row : 0);
    const half* const ap =
        a_fp16 + static_cast<size_t>(safe_row) * k +
        static_cast<size_t>(g_begin) * 16;
    MmaAcc8 total = tp8_fp8_qpn8_m8_kslice<false>(
        cp, sr, ap, g_begin, g_begin + g_per_w, groups_per_kb);
    total.store_smem_tile<32>(s_p[warp], 0, lane);
    __syncthreads();
    if (r < m_rem) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_p[w][tid];
      ws_part_fp32[(static_cast<size_t>(sk) * m + m0 + r) * local_n + lt * 32 +
                   c] = sum;
    }
    if (mb + 1 < m_tiles) __syncthreads();
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    s_last_sk = (atomicAdd(&g_v41_mp_tp4_tile_done[lt], 1u) ==
                 static_cast<uint32_t>(kSk - 1));
  }
  __syncthreads();
  if (!s_last_sk) return;

  if (tid == 0) sh_ll_st_vol_u32(&g_v41_mp_tp4_tile_done[lt], 0u);
  for (int mb = 0; mb < m_tiles; ++mb) {
    const int m0 = mb * 8;
    const int m_rem = min(8, m - m0);
    if (r < m_rem) {
      const size_t base =
          static_cast<size_t>(m0 + r) * local_n + lt * 32 + c;
      float tot = 0.0f;
#pragma unroll
      for (int s = 0; s < kSk; ++s) {
        tot += __ldcg(ws_part_fp32 + static_cast<size_t>(s) * m * local_n +
                      base);
      }
      s_p[mb][tid] = tot;
    }
  }
  __syncthreads();

  const int n_u2 = m * 8;
  uint2 own_u2 = make_uint2(0u, 0u);
  const int r_u2 = tid >> 3;
  const int c4 = (tid & 7) << 2;
  if (tid < n_u2) {
    const float* const sp = &s_p[r_u2 >> 3][(r_u2 & 7) * 32 + c4];
    own_u2 = make_uint2(tp8_pack_h2(__floats2half2_rn(sp[0], sp[1])),
                        tp8_pack_h2(__floats2half2_rn(sp[2], sp[3])));
  }
  const size_t slot_off =
      static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
  const size_t tile_off = slot_off + static_cast<size_t>(lt) * kTileLlStride;
  sh_ll_ag4_u2_tile<128u>(
      peers, tile_off, tid, n_u2, own_u2, tag, [&](int32_t src_rk, uint2 v) {
        const int col = (src_rk * local_tiles + lt) * 32 + c4;
        *reinterpret_cast<uint2*>(
            out_fp16 + static_cast<size_t>(r_u2) * n + col) = v;
      });
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&g_v41_mp_tp4_fin, 1u) ==
        static_cast<uint32_t>(local_tiles - 1)) {
      sh_ll_st_vol_u32(&g_v41_mp_tp4_fin, 0u);
      sh_ll_st_vol_u32(peers.seq_ptr, tag);
    }
  }
}

// ============================================================================
// 6. TP4 1-Hop Sharded Fused FP16 Compressor (M <= 16, 4x Less HBM)
// ============================================================================
__global__ __launch_bounds__(256, 4) void fp16_compressor_tp4_m16_kernel(
    ShLlPeers peers, const half* __restrict__ x_fp16,
    const half* __restrict__ wkv_fp16, const half* __restrict__ wgate_fp16,
    float* __restrict__ out_kv_fp32, float* __restrict__ out_score_fp32,
    float* __restrict__ ws_part_fp32, int32_t m) {
  constexpr int H = 5120;
  constexpr int kLocalTiles = 32;  // 16 wkv + 16 wgate (8 rows/tile)
  constexpr int kSk = 5;
  constexpr int kSteps = 4;  // 4 * 256 = 1024 cols/SK
  constexpr size_t kTileLlStride = 192u;  // 3 peers * 64 u4 (M <= 16)

  __shared__ union {
    struct {
      __align__(16) half w[2][8][264];
    } wbuf;
    float red[8][8][9];
  } s_mem;
  __shared__ float s_out[16][8];
  __shared__ bool s_last_sk;

  const uint32_t tag = sh_ll_ld_vol_u32(peers.seq_ptr) + 1u;
  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lt = cta % kLocalTiles;
  const int sk = cta / kLocalTiles;
  const bool is_gate = (lt >= 16);
  const int sub_lt = is_gate ? (lt - 16) : lt;
  const int row0 = (peers.rank * 16 + sub_lt) * 8;
  const half* const w_mat = is_gate ? wgate_fp16 : wkv_fp16;

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int w_ld_row = tid >> 5;
  const int w_ld_c8 = (tid & 31) * 8;
  const int k_sub = warp * 32 + qp * 8;
  const int k_start = sk * (kSteps * 256);
  const half* const w_row =
      w_mat + static_cast<size_t>(row0 + w_ld_row) * H + w_ld_c8;
  const int m_tiles = (m + 7) >> 3;

  for (int mb = 0; mb < m_tiles; ++mb) {
    const int m0 = mb * 8;
    const int m_rem = min(8, m - m0);
    const int safe_tok = m0 + ((r < m_rem) ? r : 0);
    const half* const x_row = x_fp16 + static_cast<size_t>(safe_tok) * H;
    MmaAcc8 acc;
    acc.zero();
    *reinterpret_cast<uint4*>(&s_mem.wbuf.w[0][w_ld_row][w_ld_c8]) =
        __ldcs(reinterpret_cast<const uint4*>(w_row + k_start));
    __syncthreads();
    int buf = 0;
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
      const int k_base = k_start + step * 256;
      uint4 next_w{};
      if (step + 1 < kSteps) {
        next_w = __ldcs(reinterpret_cast<const uint4*>(w_row + k_base + 256));
      }
      const uint4 b01 =
          *reinterpret_cast<const uint4*>(&s_mem.wbuf.w[buf][r][k_sub]);
      const uint4 a01 =
          __ldg(reinterpret_cast<const uint4*>(x_row + k_base + k_sub));
      acc.mma(a01.x, a01.y, b01.x, b01.y);
      acc.mma(a01.z, a01.w, b01.z, b01.w);
      if (step + 1 < kSteps) {
        *reinterpret_cast<uint4*>(&s_mem.wbuf.w[buf ^ 1][w_ld_row][w_ld_c8]) =
            next_w;
        __syncthreads();
        buf ^= 1;
      }
    }
    __syncthreads();
    float c[8] = {acc.v0, acc.v1, acc.v2, acc.v3,
                  acc.v4, acc.v5, acc.v6, acc.v7};
    const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int out_col = (((lane >> 1) & 1) << 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = c[i];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      if (qp == 0) {
        s_mem.red[warp][out_row | (i & 2)]
                 [out_col | (i & 1) | ((i >> 2) << 2)] = v;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int rl = tid >> 3;
      const int cl = tid & 7;
      if (rl < m_rem) {
        const float sum =
            ((s_mem.red[0][rl][cl] + s_mem.red[1][rl][cl]) +
             (s_mem.red[2][rl][cl] + s_mem.red[3][rl][cl])) +
            ((s_mem.red[4][rl][cl] + s_mem.red[5][rl][cl]) +
             (s_mem.red[6][rl][cl] + s_mem.red[7][rl][cl]));
        ws_part_fp32[(static_cast<size_t>(sk) * m + m0 + rl) * 256 + lt * 8 +
                     cl] = sum;
      }
    }
    if (mb + 1 < m_tiles) __syncthreads();
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    s_last_sk = (atomicAdd(&g_v41_comp_tp4_tile_done[lt], 1u) ==
                 static_cast<uint32_t>(kSk - 1));
  }
  __syncthreads();
  if (!s_last_sk) return;

  if (tid == 0) sh_ll_st_vol_u32(&g_v41_comp_tp4_tile_done[lt], 0u);
  if (tid < 128) {
    const int rl = tid >> 3;
    const int cl = tid & 7;
    if (rl < m) {
      const size_t base = static_cast<size_t>(rl) * 256 + lt * 8 + cl;
      float tot = 0.0f;
#pragma unroll
      for (int s = 0; s < kSk; ++s) {
        tot += __ldcg(ws_part_fp32 + static_cast<size_t>(s) * m * 256 + base);
      }
      s_out[rl][cl] = tot;
    }
  }
  __syncthreads();

  const int n_u2 = m * 4;
  uint2 own_u2 = make_uint2(0u, 0u);
  const int rl = tid >> 2;
  const int c2 = (tid & 3) << 1;
  if (tid < n_u2) {
    own_u2 = make_uint2(__float_as_uint(s_out[rl][c2]),
                        __float_as_uint(s_out[rl][c2 + 1]));
  }
  const size_t slot_off =
      static_cast<size_t>(tag & 3u) * onecat::comm::kShLlSlotU4;
  const size_t tile_off = slot_off + static_cast<size_t>(lt) * kTileLlStride;
  float* const dst_mat = is_gate ? out_score_fp32 : out_kv_fp32;
  sh_ll_ag4_u2_tile<64u>(
      peers, tile_off, tid, n_u2, own_u2, tag, [&](int32_t src_rk, uint2 v) {
        const int col = (src_rk * 16 + sub_lt) * 8 + c2;
        *reinterpret_cast<uint2*>(
            dst_mat + static_cast<size_t>(rl) * 512 + col) = v;
      });
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&g_v41_comp_tp4_fin, 1u) ==
        static_cast<uint32_t>(kLocalTiles - 1)) {
      sh_ll_st_vol_u32(&g_v41_comp_tp4_fin, 0u);
      sh_ll_st_vol_u32(peers.seq_ptr, tag);
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(
    OnecatSession sess, OnecatComm comm, const void* x_fp16,
    const void* wqa_codes, const float* wqa_scales, const void* wkv_codes,
    const float* wkv_scales, const void* q_norm_w_fp16, const void* wqb_codes,
    const float* wqb_scales, const void* idx_codes, const float* idx_scales,
    void* q_lat_fp16, void* kv_lat_fp16, void* q_out_fp16, void* idx_out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t block_n,
    int32_t block_k, float norm_eps, OnecatStream stream) {
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8");
  }
  if (m == 0) {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, fp8_qpn8_qkv_chain_tp8_m8_sm70_kernel);
    (void)cudaFuncGetAttributes(&attr, fp8_qpn8_tp8_sharded_ag_m8_kernel);
    (void)cudaFuncGetAttributes(&attr, fp16_compressor_tp8_m8_kernel);
    (void)cudaFuncGetAttributes(&attr, fp8_qpn8_qkv_p1_tp4_m16_kernel);
    (void)cudaFuncGetAttributes(&attr, fp8_qpn8_qkv_p2_tp4_m16_kernel);
    (void)cudaFuncGetAttributes(&attr, fp8_qpn8_tp4_sharded_ag_m16_kernel);
    (void)cudaFuncGetAttributes(&attr, fp16_compressor_tp4_m16_kernel);
    (void)cudaGetLastError();
    return ONECAT_OK;
  }
  if (m < 0) return ONECAT_OK;
  ShLlPeers peers{};
  if (!sh_ll_extract_peers(comm, &peers)) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8: requires TP4/TP8 NVLink "
        "P2P comm");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!x_fp16 || !wqa_codes || !wqa_scales || !wkv_codes || !wkv_scales ||
      !q_norm_w_fp16 || !wqb_codes || !wqb_scales || !q_lat_fp16 ||
      !kv_lat_fp16 || !q_out_fp16 || !ws_part_fp32) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool has_idx =
      (idx_codes != nullptr && idx_scales != nullptr && idx_out_fp16 != nullptr);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (peers.world_size == 4) {
    const size_t p1_floats =
        ((10u * static_cast<size_t>(m) * 448u) + 63u) & ~size_t(63u);
    const size_t need_ws =
        p1_floats * sizeof(float) + static_cast<size_t>(m) * 1280u * sizeof(half);
    if (m > 16 || block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
        (block_k & 15) != 0 || (80 % (block_k >> 4)) != 0 ||
        (32 % (block_k >> 4)) != 0 || ws_bytes < need_ws) {
      onecat::detail::set_last_error(
          "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8(tp4): unsupported shape");
      return ONECAT_ERR_UNSUPPORTED;
    }
    fp8_qpn8_qkv_p1_tp4_m16_kernel<<<140u, 256, 0, cu_stream>>>(
        peers, static_cast<const half*>(x_fp16), wqa_codes, wqa_scales,
        wkv_codes, wkv_scales, static_cast<const half*>(q_norm_w_fp16),
        static_cast<half*>(q_lat_fp16), static_cast<half*>(kv_lat_fp16),
        ws_part_fp32, m, block_n, block_k, norm_eps);
    OnecatStatus st = check_kernel_launch("fp8_qpn8_qkv_p1_tp4_m16_kernel");
    if (st != ONECAT_OK) return st;
    const half* q_norm_ws = reinterpret_cast<const half*>(ws_part_fp32 + p1_floats);
    const uint32_t p2_ctas = has_idx ? 288u : 256u;
    fp8_qpn8_qkv_p2_tp4_m16_kernel<<<p2_ctas, 256, 0, cu_stream>>>(
        q_norm_ws, wqb_codes, wqb_scales, idx_codes, idx_scales,
        static_cast<half*>(q_out_fp16), static_cast<half*>(idx_out_fp16), m,
        block_n, block_k);
    return check_kernel_launch("fp8_qpn8_qkv_p2_tp4_m16_kernel");
  }
  const size_t p1_floats =
      ((20u * static_cast<size_t>(m) * 224u) + 63u) & ~size_t(63u);
  const size_t need_ws =
      p1_floats * sizeof(float) + static_cast<size_t>(m) * 1280u * sizeof(half);
  if (m > 8 || block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
      (block_k & 15) != 0 || (80 % (block_k >> 4)) != 0 || ws_bytes < need_ws) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uint32_t grid_ctas = has_idx ? 160u : 140u;
  if (qkv_tp8_max_resident_cached(dev_id) <
      static_cast<int>(grid_ctas) + 64) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_qkv_chain_sharded_m8: insufficient resident "
        "CTAs");
    return ONECAT_ERR_UNSUPPORTED;
  }
  fp8_qpn8_qkv_chain_tp8_m8_sm70_kernel<<<grid_ctas, 256, 0, cu_stream>>>(
      peers, static_cast<const half*>(x_fp16), wqa_codes, wqa_scales, wkv_codes,
      wkv_scales, static_cast<const half*>(q_norm_w_fp16), wqb_codes,
      wqb_scales, idx_codes, idx_scales, static_cast<half*>(q_lat_fp16),
      static_cast<half*>(kv_lat_fp16), ws_part_fp32,
      static_cast<half*>(q_out_fp16), static_cast<half*>(idx_out_fp16), m,
      block_n, block_k, norm_eps, has_idx ? 1 : 0);
  return check_kernel_launch("fp8_qpn8_qkv_chain_tp8_m8_sm70_kernel");
}

extern "C" OnecatStatus onecat_dense_fp8_qpn8_sharded_ag_m8(
    OnecatSession sess, OnecatComm comm, const void* a_fp16,
    const void* w_codes, const float* w_scales, void* out_fp16,
    float* ws_part_fp32, size_t ws_bytes, int32_t m, int32_t n, int32_t k,
    int32_t block_n, int32_t block_k, OnecatStream stream) {
  if (m <= 0) return ONECAT_OK;
  ShLlPeers peers{};
  if (!sh_ll_extract_peers(comm, &peers)) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_sharded_ag_m8: requires TP4/TP8 NVLink P2P comm");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!a_fp16 || !w_codes || !w_scales || !out_fp16 || !ws_part_fp32) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_sharded_ag_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_dense_fp8_qpn8_sharded_ag_m8");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (peers.world_size == 4) {
    const int32_t local_tiles = n >> 7;
    const size_t need_ws =
        4u * static_cast<size_t>(m) * static_cast<size_t>(n >> 2) * sizeof(float);
    if (m > 16 || n <= 0 || (n & 127) != 0 || local_tiles > 40 || k <= 0 ||
        (k & 511) != 0 || block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
        (block_k & 15) != 0 || ws_bytes < need_ws) {
      onecat::detail::set_last_error(
          "onecat_dense_fp8_qpn8_sharded_ag_m8(tp4): unsupported shape");
      return ONECAT_ERR_UNSUPPORTED;
    }
    const uint32_t grid = static_cast<uint32_t>(local_tiles * 4);
    fp8_qpn8_tp4_sharded_ag_m16_kernel<<<grid, 256, 0, cu_stream>>>(
        peers, static_cast<const half*>(a_fp16), w_codes, w_scales,
        static_cast<half*>(out_fp16), ws_part_fp32, m, n, k, block_n, block_k);
    return check_kernel_launch("fp8_qpn8_tp4_sharded_ag_m16_kernel");
  }
  const int32_t local_tiles = n >> 8;
  const size_t need_ws =
      8u * static_cast<size_t>(m) * static_cast<size_t>(n >> 3) * sizeof(float);
  if (m > 8 || n <= 0 || (n & 255) != 0 || local_tiles > 20 || k <= 0 ||
      (k & 1023) != 0 || block_n <= 0 || (block_n & 31) != 0 || block_k <= 0 ||
      (block_k & 15) != 0 || ws_bytes < need_ws) {
    onecat::detail::set_last_error(
        "onecat_dense_fp8_qpn8_sharded_ag_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uint32_t grid = static_cast<uint32_t>(local_tiles * 8);
  fp8_qpn8_tp8_sharded_ag_m8_kernel<<<grid, 256, 0, cu_stream>>>(
      peers, static_cast<const half*>(a_fp16), w_codes, w_scales,
      static_cast<half*>(out_fp16), ws_part_fp32, m, n, k, block_n, block_k);
  return check_kernel_launch("fp8_qpn8_tp8_sharded_ag_m8_kernel");
}

extern "C" OnecatStatus onecat_dense_fp16_compressor_sharded_m8(
    OnecatSession sess, OnecatComm comm, const void* x_fp16,
    const void* wkv_fp16, const void* wgate_fp16, float* out_kv_fp32,
    float* out_score_fp32, float* ws_part_fp32, size_t ws_bytes, int32_t m,
    OnecatStream stream) {
  if (m <= 0) return ONECAT_OK;
  ShLlPeers peers{};
  if (!sh_ll_extract_peers(comm, &peers)) {
    onecat::detail::set_last_error(
        "onecat_dense_fp16_compressor_sharded_m8: requires TP4/TP8 NVLink P2P "
        "comm");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!x_fp16 || !wkv_fp16 || !wgate_fp16 || !out_kv_fp32 || !out_score_fp32 ||
      !ws_part_fp32) {
    onecat::detail::set_last_error(
        "onecat_dense_fp16_compressor_sharded_m8: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_dense_fp16_compressor_sharded_m8");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (peers.world_size == 4) {
    const size_t need_ws = 5u * static_cast<size_t>(m) * 256u * sizeof(float);
    if (m > 16 || ws_bytes < need_ws) {
      onecat::detail::set_last_error(
          "onecat_dense_fp16_compressor_sharded_m8(tp4): unsupported shape");
      return ONECAT_ERR_UNSUPPORTED;
    }
    fp16_compressor_tp4_m16_kernel<<<160, 256, 0, cu_stream>>>(
        peers, static_cast<const half*>(x_fp16),
        static_cast<const half*>(wkv_fp16), static_cast<const half*>(wgate_fp16),
        out_kv_fp32, out_score_fp32, ws_part_fp32, m);
    return check_kernel_launch("fp16_compressor_tp4_m16_kernel");
  }
  const size_t need_ws = 10u * static_cast<size_t>(m) * 128u * sizeof(float);
  if (m > 8 || ws_bytes < need_ws) {
    onecat::detail::set_last_error(
        "onecat_dense_fp16_compressor_sharded_m8: unsupported shape");
    return ONECAT_ERR_UNSUPPORTED;
  }
  fp16_compressor_tp8_m8_kernel<<<160, 256, 0, cu_stream>>>(
      peers, static_cast<const half*>(x_fp16),
      static_cast<const half*>(wkv_fp16), static_cast<const half*>(wgate_fp16),
      out_kv_fp32, out_score_fp32, ws_part_fp32, m);
  return check_kernel_launch("fp16_compressor_tp8_m8_kernel");
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 Native NVFP4-RAW & Dense Softcapped SwiGLU MoE
//   - Decode (M < 16): Fast unscaled-E2M1 FP32 FMA + 128-bit uint4 loads +
//     2-deep __ldcs prefetch + 4-warp parallel top_k W2 reduction.
//   - Prefill (M >= 16): Single-launch GPU-only Grouped mma.m16n8k16 TC with
//     2-stage cp.async.cg.16B double-buffered SMEM for BOTH activations AND
//     weights (NVFP4-RAW + Dense FP16/BF16, zero host sync, zero 1B loads!).
// Exact formula: y = (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "kernels/common/sm80_mma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::bf16_bits_to_f32;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1_raw_byte_h2;
using onecat::sm70::fp8_e4m3_to_half;
using onecat::sm70::fp8_e4m3_to_half2_dup;
using onecat::sm70::resolve_device;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm80::cp_async16_cg_zfill;
using onecat::sm80::cp_async_commit;
using onecat::sm80::cp_async_wait;
using onecat::sm80::mma_m16n8k16_f16;

constexpr int32_t kScTileM = 32;

struct SoftcapTileDesc {
  int32_t expert;
  int32_t start;
  int32_t count;
};

__device__ __forceinline__ float softcapped_swiglu_f32(float g, float u,
                                                       float gate_cap,
                                                       float up_cap) {
  const float gf = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
  const float uf = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
  return gf * sigmoid_f32(g) * uf;
}

// Branchless unscaled E2M1 raw byte -> float2 (value = e2m1 * 2^-14).
// Caller multiplies the 16-element FP32 sum ONCE by fp8_scale * 16384.0f
// -> eliminates 16x __hmul2 per group and guarantees zero FP16 overflow!
__device__ __forceinline__ float2 e2m1_raw_byte_unscaled_f2(uint8_t byte) {
  const uint32_t b = static_cast<uint32_t>(byte);
  const uint32_t packed = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                          ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
  return __half22float2(*reinterpret_cast<const half2*>(&packed));
}

__device__ __forceinline__ float dot16_nvfp4_raw_f32(
    uint2 packed, uint8_t scale_byte, const uint4* __restrict__ xp) {
  const uint4 x01 = __ldg(xp);
  const uint4 x23 = __ldg(xp + 1);
  const uint32_t w0 = packed.x;
  const uint32_t w1 = packed.y;
  auto pair_fma = [&](uint8_t byte, uint32_t xh_u, float acc) -> float {
    const float2 wf = e2m1_raw_byte_unscaled_f2(byte);
    const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xh_u));
    return fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  };
  float acc = 0.0f;
  acc = pair_fma(static_cast<uint8_t>(w0 & 0xFFu), x01.x, acc);
  acc = pair_fma(static_cast<uint8_t>((w0 >> 8) & 0xFFu), x01.y, acc);
  acc = pair_fma(static_cast<uint8_t>((w0 >> 16) & 0xFFu), x01.z, acc);
  acc = pair_fma(static_cast<uint8_t>((w0 >> 24) & 0xFFu), x01.w, acc);
  acc = pair_fma(static_cast<uint8_t>(w1 & 0xFFu), x23.x, acc);
  acc = pair_fma(static_cast<uint8_t>((w1 >> 8) & 0xFFu), x23.y, acc);
  acc = pair_fma(static_cast<uint8_t>((w1 >> 16) & 0xFFu), x23.z, acc);
  acc = pair_fma(static_cast<uint8_t>((w1 >> 24) & 0xFFu), x23.w, acc);
  return acc * (__half2float(fp8_e4m3_to_half(scale_byte)) * 16384.0f);
}

// ============================================================================
// 1. High-BW SM80 NVFP4 Decode Kernels (M < 16)
// ============================================================================

__global__ __launch_bounds__(128, 6) void moe_nvfp4_w13_softcap_sm80_kernel(
    const half* __restrict__ hidden, const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float w13_gscale_host,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= inter_size) return;

  const int32_t tok = slot / top_k;
  const int32_t eid = __ldg(expert_ids + slot);
  if (eid < 0 || eid >= num_experts) {
    if (lane == 0) {
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int32_t g16_cnt = hidden_size >> 4;
  const size_t exp_g_base =
      static_cast<size_t>(eid) * (2u * inter_size) * g16_cnt;
  const uint2* gc = reinterpret_cast<const uint2*>(w13_codes) + exp_g_base +
                    static_cast<size_t>(col) * g16_cnt;
  const uint2* uc = reinterpret_cast<const uint2*>(w13_codes) + exp_g_base +
                    static_cast<size_t>(inter_size + col) * g16_cnt;
  const uint8_t* gs = w13_scales + exp_g_base +
                      static_cast<size_t>(col) * g16_cnt;
  const uint8_t* us = w13_scales + exp_g_base +
                      static_cast<size_t>(inter_size + col) * g16_cnt;
  const uint4* x4 = reinterpret_cast<const uint4*>(
      hidden + static_cast<size_t>(tok) * hidden_size);

  float dg = 0.0f, du = 0.0f;
  // Use 128-bit uint4 weight loads (2 groups = 32 K-elems) when g16_cnt is even.
  if ((g16_cnt & 1) == 0 && ((reinterpret_cast<uintptr_t>(gc) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(uc) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gs) & 1u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(us) & 1u) == 0u)) {
    const int32_t g32_cnt = g16_cnt >> 1;
    const uint4* gc4 = reinterpret_cast<const uint4*>(gc);
    const uint4* uc4 = reinterpret_cast<const uint4*>(uc);
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(gs);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(us);
    uint4 qg_c = (lane < g32_cnt) ? __ldcs(gc4 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 qu_c = (lane < g32_cnt) ? __ldcs(uc4 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint16_t sg_c = (lane < g32_cnt) ? __ldg(gs2 + lane) : 0u;
    uint16_t su_c = (lane < g32_cnt) ? __ldg(us2 + lane) : 0u;
    for (int32_t g2 = lane; g2 < g32_cnt; g2 += 32) {
      const int32_t g2n = g2 + 32;
      uint4 qg_n = (g2n < g32_cnt) ? __ldcs(gc4 + g2n) : make_uint4(0u, 0u, 0u, 0u);
      uint4 qu_n = (g2n < g32_cnt) ? __ldcs(uc4 + g2n) : make_uint4(0u, 0u, 0u, 0u);
      uint16_t sg_n = (g2n < g32_cnt) ? __ldg(gs2 + g2n) : 0u;
      uint16_t su_n = (g2n < g32_cnt) ? __ldg(us2 + g2n) : 0u;
      dg += dot16_nvfp4_raw_f32(make_uint2(qg_c.x, qg_c.y), static_cast<uint8_t>(sg_c & 0xFFu), x4 + g2 * 4);
      dg += dot16_nvfp4_raw_f32(make_uint2(qg_c.z, qg_c.w), static_cast<uint8_t>(sg_c >> 8), x4 + g2 * 4 + 2);
      du += dot16_nvfp4_raw_f32(make_uint2(qu_c.x, qu_c.y), static_cast<uint8_t>(su_c & 0xFFu), x4 + g2 * 4);
      du += dot16_nvfp4_raw_f32(make_uint2(qu_c.z, qu_c.w), static_cast<uint8_t>(su_c >> 8), x4 + g2 * 4 + 2);
      qg_c = qg_n; qu_c = qu_n; sg_c = sg_n; su_c = su_n;
    }
  } else {
    uint2 qg_c = (lane < g16_cnt) ? __ldcs(gc + lane) : make_uint2(0u, 0u);
    uint2 qu_c = (lane < g16_cnt) ? __ldcs(uc + lane) : make_uint2(0u, 0u);
    uint8_t sg_c = (lane < g16_cnt) ? __ldg(gs + lane) : 0u;
    uint8_t su_c = (lane < g16_cnt) ? __ldg(us + lane) : 0u;
    for (int32_t g = lane; g < g16_cnt; g += 32) {
      const int32_t gn = g + 32;
      uint2 qg_n = (gn < g16_cnt) ? __ldcs(gc + gn) : make_uint2(0u, 0u);
      uint2 qu_n = (gn < g16_cnt) ? __ldcs(uc + gn) : make_uint2(0u, 0u);
      uint8_t sg_n = (gn < g16_cnt) ? __ldg(gs + gn) : 0u;
      uint8_t su_n = (gn < g16_cnt) ? __ldg(us + gn) : 0u;
      dg += dot16_nvfp4_raw_f32(qg_c, sg_c, x4 + g * 2);
      du += dot16_nvfp4_raw_f32(qu_c, su_c, x4 + g * 2);
      qg_c = qg_n; qu_c = qu_n; sg_c = sg_n; su_c = su_n;
    }
  }

  dg = warp_reduce_sum(dg);
  du = warp_reduce_sum(du);
  if (lane == 0) {
    const float gscale =
        (w13_gscales != nullptr) ? __ldg(w13_gscales + eid) : w13_gscale_host;
    const float y = softcapped_swiglu_f32(dg * gscale, du * gscale, gate_cap, up_cap);
    inter_slots[static_cast<size_t>(slot) * inter_size + col] = __float2half_rn(y);
  }
}

// 4-warp parallel top_k W2 reduction: 1 CTA per (tok, col), 4 warps split top_k
// experts -> 4x higher CTA parallelism and 4x shorter sequential chain on A100!
__global__ __launch_bounds__(128, 8) void moe_nvfp4_w2_softcap_sm80_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales, float w2_gscale_host,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, half* __restrict__ output,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  __shared__ float s_part[4];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (col >= hidden_size) return;

  const int32_t g16_cnt = inter_size >> 4;
  float total = 0.0f;
  for (int32_t k_idx = warp; k_idx < top_k; k_idx += 4) {
    const int32_t slot = tok * top_k + k_idx;
    const int32_t eid = __ldg(expert_ids + slot);
    if (eid < 0 || eid >= num_experts) continue;
    const float rw = __ldg(expert_weights + slot);
    if (rw == 0.0f) continue;

    const size_t row_off =
        (static_cast<size_t>(eid) * hidden_size + col) * g16_cnt;
    const uint2* wc = reinterpret_cast<const uint2*>(w2_codes) + row_off;
    const uint8_t* ws = w2_scales + row_off;
    const uint4* i4 = reinterpret_cast<const uint4*>(
        inter_slots + static_cast<size_t>(slot) * inter_size);

    float dot = 0.0f;
    if ((g16_cnt & 1) == 0 && ((reinterpret_cast<uintptr_t>(wc) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ws) & 1u) == 0u)) {
      const int32_t g32_cnt = g16_cnt >> 1;
      const uint4* wc4 = reinterpret_cast<const uint4*>(wc);
      const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(ws);
      uint4 q_c = (lane < g32_cnt) ? __ldcs(wc4 + lane) : make_uint4(0u, 0u, 0u, 0u);
      uint16_t s_c = (lane < g32_cnt) ? __ldg(ws2 + lane) : 0u;
      for (int32_t g2 = lane; g2 < g32_cnt; g2 += 32) {
        const int32_t g2n = g2 + 32;
        uint4 q_n = (g2n < g32_cnt) ? __ldcs(wc4 + g2n) : make_uint4(0u, 0u, 0u, 0u);
        uint16_t s_n = (g2n < g32_cnt) ? __ldg(ws2 + g2n) : 0u;
        dot += dot16_nvfp4_raw_f32(make_uint2(q_c.x, q_c.y), static_cast<uint8_t>(s_c & 0xFFu), i4 + g2 * 4);
        dot += dot16_nvfp4_raw_f32(make_uint2(q_c.z, q_c.w), static_cast<uint8_t>(s_c >> 8), i4 + g2 * 4 + 2);
        q_c = q_n; s_c = s_n;
      }
    } else {
      uint2 q_c = (lane < g16_cnt) ? __ldcs(wc + lane) : make_uint2(0u, 0u);
      uint8_t s_c = (lane < g16_cnt) ? __ldg(ws + lane) : 0u;
      for (int32_t g = lane; g < g16_cnt; g += 32) {
        const int32_t gn = g + 32;
        uint2 q_n = (gn < g16_cnt) ? __ldcs(wc + gn) : make_uint2(0u, 0u);
        uint8_t s_n = (gn < g16_cnt) ? __ldg(ws + gn) : 0u;
        dot += dot16_nvfp4_raw_f32(q_c, s_c, i4 + g * 2);
        q_c = q_n; s_c = s_n;
      }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      const float gscale =
          (w2_gscales != nullptr) ? __ldg(w2_gscales + eid) : w2_gscale_host;
      total = fmaf(dot * gscale, rw, total);
    }
  }
  if (lane == 0) s_part[warp] = total;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float sum = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
    output[static_cast<size_t>(tok) * hidden_size + col] = __float2half_rn(sum);
  }
}

// ============================================================================
// 2. Shared Tile-Grouping Helpers (GPU-only, zero host sync)
// ============================================================================

__global__ __launch_bounds__(256, 4) void sc_count_experts_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t S, int32_t E) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= S) return;
  const int32_t e = __ldg(expert_ids + idx);
  if (e >= 0 && e < E) atomicAdd(counts + e, 1);
}

__global__ __launch_bounds__(128, 4) void sc_build_tiles_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, SoftcapTileDesc* __restrict__ tiles,
    int32_t* __restrict__ num_tiles_out, int32_t E) {
  if (threadIdx.x != 0) return;
  int32_t sum = 0;
  int32_t nt = 0;
  for (int32_t e = 0; e < E; ++e) {
    offsets[e] = sum;
    cursors[e] = sum;
    const int32_t c = counts[e];
    for (int32_t off = 0; off < c; off += kScTileM) {
      const int32_t cnt = (c - off < kScTileM) ? (c - off) : kScTileM;
      tiles[nt++] = SoftcapTileDesc{e, sum + off, cnt};
    }
    sum += c;
  }
  offsets[E] = sum;
  num_tiles_out[0] = nt;
}

__global__ __launch_bounds__(256, 4) void sc_scatter_slots_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_slots, int32_t S, int32_t E) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= S) return;
  const int32_t e = __ldg(expert_ids + idx);
  if (e >= 0 && e < E) {
    const int32_t dst = atomicAdd(cursors + e, 1);
    sorted_slots[dst] = idx;
  }
}

__global__ __launch_bounds__(256, 4) void sc_f32_to_fp16_kernel(
    const float* __restrict__ src, half* __restrict__ dst, size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
       i < numel; i += stride) {
    dst[i] = __float2half_rn(src[i]);
  }
}

// ============================================================================
// 3. Single-Launch 2-Stage cp.async.cg.16B Double-Buffered NVFP4-RAW Grouped TC
//    BOTH activations AND weights (uint4 = 16B = 32 K-elems) staged via cp.async!
//    Zero 1-byte scattered loads -> ~10x faster than unbuffered byte reads!
// ============================================================================

__global__ __launch_bounds__(128, 5) void moe_nvfp4_raw_w13_softcap_tc_sm80_kernel(
    const half* __restrict__ hidden, const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float w13_gscale_host,
    const int32_t* __restrict__ sorted_slots,
    const SoftcapTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t top_k, int32_t hidden_size, int32_t inter_size, float gate_cap,
    float up_cap) {
  constexpr int kStrideA = 40;  // 80B (16B aligned, bank-conflict-free)
  __shared__ __align__(16) half s_a[2][32][kStrideA];     // 5,120 B
  __shared__ __align__(16) uint8_t s_wg[2][32][16];       // 1,024 B (32 cols x 16B = 32 K)
  __shared__ __align__(16) uint8_t s_wu[2][32][16];       // 1,024 B
  __shared__ uint16_t s_sg[2][32];                        // 128 B (2 scales/col)
  __shared__ uint16_t s_su[2][32];                        // 128 B
  __shared__ int32_t s_tok[32];

  const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const SoftcapTileDesc td = tiles[tile_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t col_base = cta_col + warp * 8;
  if (cta_col >= inter_size) return;

  if (tid < 32) {
    s_tok[tid] = (tid < td.count)
                     ? (__ldg(sorted_slots + td.start + tid) / top_k)
                     : -1;
  }
  __syncthreads();

  const int32_t k_bytes = hidden_size >> 1;
  const int32_t g16_cnt = hidden_size >> 4;
  const size_t exp_c_base =
      static_cast<size_t>(td.expert) * (2u * inter_size) * k_bytes;
  const size_t exp_s_base =
      static_cast<size_t>(td.expert) * (2u * inter_size) * g16_cnt;

  const int32_t a_r = tid >> 2;
  const int32_t a_c8 = (tid & 3) << 3;
  const int32_t a_tok = s_tok[a_r];
  const int32_t w_r = tid & 31;
  const int32_t w_col = cta_col + w_r;
  const bool w_ok = (w_col < inter_size);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = (a_tok >= 0)
                           ? (hidden + static_cast<size_t>(a_tok) * hidden_size + k0 + a_c8)
                           : hidden;
    cp_async16_cg_zfill(&s_a[st][a_r][a_c8], aptr, a_tok >= 0);

    const int32_t boff = k0 >> 1;
    const int32_t g16 = k0 >> 4;
    if (tid < 32) {
      const uint8_t* gp = w_ok ? (w13_codes + exp_c_base + static_cast<size_t>(w_col) * k_bytes + boff) : w13_codes;
      cp_async16_cg_zfill(&s_wg[st][w_r][0], gp, w_ok);
      s_sg[st][w_r] = w_ok ? __ldg(reinterpret_cast<const uint16_t*>(
                                 w13_scales + exp_s_base + static_cast<size_t>(w_col) * g16_cnt + g16))
                           : 0u;
    } else if (tid < 64) {
      const uint8_t* up = w_ok ? (w13_codes + exp_c_base + static_cast<size_t>(inter_size + w_col) * k_bytes + boff) : w13_codes;
      cp_async16_cg_zfill(&s_wu[st][w_r][0], up, w_ok);
      s_su[st][w_r] = w_ok ? __ldg(reinterpret_cast<const uint16_t*>(
                                 w13_scales + exp_s_base + static_cast<size_t>(inter_size + w_col) * g16_cnt + g16))
                           : 0u;
    }
    cp_async_commit();
  };

  float cg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float cu[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < hidden_size; k0 += 32) {
    if (k0 + 32 < hidden_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t row_loc = warp * 8 + g;
    const uint16_t sg_pair = s_sg[st][row_loc];
    const uint16_t su_pair = s_su[st][row_loc];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int32_t ks = sub * 16;
      const int32_t bs = sub * 8;
      const half2 sc_g = fp8_e4m3_to_half2_dup(
          static_cast<uint8_t>((sub == 0) ? (sg_pair & 0xFFu) : (sg_pair >> 8)));
      const half2 sc_u = fp8_e4m3_to_half2_dup(
          static_cast<uint8_t>((sub == 0) ? (su_pair & 0xFFu) : (su_pair >> 8)));
      const half2 bg0 = dequant_e2m1_raw_byte_h2(s_wg[st][row_loc][bs + t], sc_g);
      const half2 bg1 = dequant_e2m1_raw_byte_h2(s_wg[st][row_loc][bs + t + 4], sc_g);
      const half2 bu0 = dequant_e2m1_raw_byte_h2(s_wu[st][row_loc][bs + t], sc_u);
      const half2 bu1 = dequant_e2m1_raw_byte_h2(s_wu[st][row_loc][bs + t + 4], sc_u);
      const uint32_t bg0_u = *reinterpret_cast<const uint32_t*>(&bg0);
      const uint32_t bg1_u = *reinterpret_cast<const uint32_t*>(&bg1);
      const uint32_t bu0_u = *reinterpret_cast<const uint32_t*>(&bu0);
      const uint32_t bu1_u = *reinterpret_cast<const uint32_t*>(&bu1);

#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int32_t r0 = mt * 16 + g;
        const int32_t r1 = r0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t + 8]);
        mma_m16n8k16_f16(cg[mt][0], cg[mt][1], cg[mt][2], cg[mt][3], a0, a1, a2, a3, bg0_u, bg1_u);
        mma_m16n8k16_f16(cu[mt][0], cu[mt][1], cu[mt][2], cu[mt][3], a0, a1, a2, a3, bu0_u, bu1_u);
      }
    }
    __syncthreads();
    st ^= 1;
  }

  const float gscale =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + td.expert) : w13_gscale_host;
  const int32_t c0 = col_base + 2 * t;
  const int32_t c1 = c0 + 1;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t r0 = mt * 16 + g;
    const int32_t r1 = r0 + 8;
    if (r0 < td.count) {
      half* dst = inter_sorted + static_cast<size_t>(td.start + r0) * inter_size;
      if (c0 < inter_size) dst[c0] = __float2half_rn(softcapped_swiglu_f32(cg[mt][0] * gscale, cu[mt][0] * gscale, gate_cap, up_cap));
      if (c1 < inter_size) dst[c1] = __float2half_rn(softcapped_swiglu_f32(cg[mt][1] * gscale, cu[mt][1] * gscale, gate_cap, up_cap));
    }
    if (r1 < td.count) {
      half* dst = inter_sorted + static_cast<size_t>(td.start + r1) * inter_size;
      if (c0 < inter_size) dst[c0] = __float2half_rn(softcapped_swiglu_f32(cg[mt][2] * gscale, cu[mt][2] * gscale, gate_cap, up_cap));
      if (c1 < inter_size) dst[c1] = __float2half_rn(softcapped_swiglu_f32(cg[mt][3] * gscale, cu[mt][3] * gscale, gate_cap, up_cap));
    }
  }
}

__global__ __launch_bounds__(128, 5) void moe_nvfp4_raw_w2_tc_sm80_kernel(
    const half* __restrict__ inter_sorted, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales, float w2_gscale_host,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const SoftcapTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, float* __restrict__ out_f32,
    int32_t top_k, int32_t hidden_size, int32_t inter_size) {
  constexpr int kStrideA = 40;
  __shared__ __align__(16) half s_a[2][32][kStrideA];   // 5,120 B
  __shared__ __align__(16) uint8_t s_w[2][64][16];      // 2,048 B (64 cols x 16B = 32 K)
  __shared__ uint16_t s_sc[2][64];                      // 256 B
  __shared__ int32_t s_tok[32];
  __shared__ float s_wt[32];

  const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const SoftcapTileDesc td = tiles[tile_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t col_base = cta_col + warp * 16;
  if (cta_col >= hidden_size) return;

  if (tid < 32) {
    if (tid < td.count) {
      const int32_t sl = __ldg(sorted_slots + td.start + tid);
      s_tok[tid] = sl / top_k;
      s_wt[tid] = __ldg(expert_weights + sl);
    } else {
      s_tok[tid] = -1;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t k_bytes = inter_size >> 1;
  const int32_t g16_cnt = inter_size >> 4;
  const size_t exp_c_base = static_cast<size_t>(td.expert) * hidden_size * k_bytes;
  const size_t exp_s_base = static_cast<size_t>(td.expert) * hidden_size * g16_cnt;

  const int32_t a_r = tid >> 2;
  const int32_t a_c8 = (tid & 3) << 3;
  const bool a_ok = (a_r < td.count);
  const int32_t w_col = cta_col + tid;
  const bool w_ok = (tid < 64 && w_col < hidden_size);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = a_ok ? (inter_sorted + static_cast<size_t>(td.start + a_r) * inter_size + k0 + a_c8) : inter_sorted;
    cp_async16_cg_zfill(&s_a[st][a_r][a_c8], aptr, a_ok);
    if (tid < 64) {
      const int32_t boff = k0 >> 1;
      const int32_t g16 = k0 >> 4;
      const uint8_t* wp = w_ok ? (w2_codes + exp_c_base + static_cast<size_t>(w_col) * k_bytes + boff) : w2_codes;
      cp_async16_cg_zfill(&s_w[st][tid][0], wp, w_ok);
      s_sc[st][tid] = w_ok ? __ldg(reinterpret_cast<const uint16_t*>(
                                 w2_scales + exp_s_base + static_cast<size_t>(w_col) * g16_cnt + g16))
                           : 0u;
    }
    cp_async_commit();
  };

  float acc[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      acc[mt][nb][0] = 0.f; acc[mt][nb][1] = 0.f;
      acc[mt][nb][2] = 0.f; acc[mt][nb][3] = 0.f;
    }
  }

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < inter_size; k0 += 32) {
    if (k0 + 32 < inter_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t r0_w = warp * 16 + g;
    const int32_t r1_w = r0_w + 8;
    const uint16_t s0_pair = s_sc[st][r0_w];
    const uint16_t s1_pair = s_sc[st][r1_w];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int32_t ks = sub * 16;
      const int32_t bs = sub * 8;
      const half2 sc0 = fp8_e4m3_to_half2_dup(static_cast<uint8_t>((sub == 0) ? (s0_pair & 0xFFu) : (s0_pair >> 8)));
      const half2 sc1 = fp8_e4m3_to_half2_dup(static_cast<uint8_t>((sub == 0) ? (s1_pair & 0xFFu) : (s1_pair >> 8)));
      const half2 b00 = dequant_e2m1_raw_byte_h2(s_w[st][r0_w][bs + t], sc0);
      const half2 b01 = dequant_e2m1_raw_byte_h2(s_w[st][r0_w][bs + t + 4], sc0);
      const half2 b10 = dequant_e2m1_raw_byte_h2(s_w[st][r1_w][bs + t], sc1);
      const half2 b11 = dequant_e2m1_raw_byte_h2(s_w[st][r1_w][bs + t + 4], sc1);
      const uint32_t u00 = *reinterpret_cast<const uint32_t*>(&b00);
      const uint32_t u01 = *reinterpret_cast<const uint32_t*>(&b01);
      const uint32_t u10 = *reinterpret_cast<const uint32_t*>(&b10);
      const uint32_t u11 = *reinterpret_cast<const uint32_t*>(&b11);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int32_t r0 = mt * 16 + g;
        const int32_t r1 = r0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t + 8]);
        mma_m16n8k16_f16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, u00, u01);
        mma_m16n8k16_f16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, u10, u11);
      }
    }
    __syncthreads();
    st ^= 1;
  }

  const float gscale =
      (w2_gscales != nullptr) ? __ldg(w2_gscales + td.expert) : w2_gscale_host;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t r0 = mt * 16 + g;
    const int32_t r1 = r0 + 8;
    const int32_t t0 = s_tok[r0];
    const int32_t t1 = s_tok[r1];
    const float w0 = s_wt[r0] * gscale;
    const float w1 = s_wt[r1] * gscale;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int32_t c_lo = col_base + nb * 8 + 2 * t;
      const int32_t c_hi = c_lo + 1;
      if (t0 >= 0) {
        float* row = out_f32 + static_cast<size_t>(t0) * hidden_size;
        if (c_lo < hidden_size) atomicAdd(row + c_lo, acc[mt][nb][0] * w0);
        if (c_hi < hidden_size) atomicAdd(row + c_hi, acc[mt][nb][1] * w0);
      }
      if (t1 >= 0) {
        float* row = out_f32 + static_cast<size_t>(t1) * hidden_size;
        if (c_lo < hidden_size) atomicAdd(row + c_lo, acc[mt][nb][2] * w1);
        if (c_hi < hidden_size) atomicAdd(row + c_hi, acc[mt][nb][3] * w1);
      }
    }
  }
}

// ============================================================================
// 4. Dense FP16/BF16 Softcapped SwiGLU MoE:
//    - Vectorized uint4 Decode + 4-warp parallel W2
//    - 2-Stage cp.async.cg.16B Grouped SM80 TC Prefill (M >= 16)
// ============================================================================

template <bool kIsBf16>
__device__ __forceinline__ float2 load_u16x2_f2(uint32_t u) {
  if constexpr (kIsBf16) {
    return make_float2(bf16_bits_to_f32(static_cast<uint16_t>(u & 0xFFFFu)),
                       bf16_bits_to_f32(static_cast<uint16_t>(u >> 16)));
  }
  return __half22float2(*reinterpret_cast<const half2*>(&u));
}

template <bool kIsBf16>
__device__ __forceinline__ uint32_t smem_u16x2_to_fp16x2(const uint16_t* p) {
  const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
  if constexpr (!kIsBf16) return u;
  const half2 h2 = __halves2half2(
      __float2half_rn(bf16_bits_to_f32(static_cast<uint16_t>(u & 0xFFFFu))),
      __float2half_rn(bf16_bits_to_f32(static_cast<uint16_t>(u >> 16))));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

template <bool kIsBf16>
__global__ __launch_bounds__(128, 6) void moe_dense_w13_softcap_sm80_kernel(
    const half* __restrict__ hidden, const uint16_t* __restrict__ w13_weight,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= inter_size) return;

  const int32_t tok = slot / top_k;
  const int32_t eid = __ldg(expert_ids + slot);
  if (eid < 0 || eid >= num_experts) {
    if (lane == 0) inter_slots[static_cast<size_t>(slot) * inter_size + col] = __float2half_rn(0.0f);
    return;
  }

  const size_t exp_base = static_cast<size_t>(eid) * (2u * inter_size) * hidden_size;
  const uint16_t* gw = w13_weight + exp_base + static_cast<size_t>(col) * hidden_size;
  const uint16_t* uw = w13_weight + exp_base + static_cast<size_t>(inter_size + col) * hidden_size;
  const half* xr = hidden + static_cast<size_t>(tok) * hidden_size;

  float dg = 0.0f, du = 0.0f;
  if ((hidden_size & 7) == 0 && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gw) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(uw) & 15u) == 0u)) {
    const int32_t h_vec = hidden_size >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    const uint4* gv = reinterpret_cast<const uint4*>(gw);
    const uint4* uv = reinterpret_cast<const uint4*>(uw);
    uint4 g_c = (lane < h_vec) ? __ldcs(gv + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 u_c = (lane < h_vec) ? __ldcs(uv + lane) : make_uint4(0u, 0u, 0u, 0u);
    for (int32_t j = lane; j < h_vec; j += 32) {
      const int32_t jn = j + 32;
      uint4 g_n = (jn < h_vec) ? __ldcs(gv + jn) : make_uint4(0u, 0u, 0u, 0u);
      uint4 u_n = (jn < h_vec) ? __ldcs(uv + jn) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 x = __ldg(xv + j);
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(&x);
      const uint32_t* gu = reinterpret_cast<const uint32_t*>(&g_c);
      const uint32_t* uu = reinterpret_cast<const uint32_t*>(&u_c);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xu[p]));
        const float2 gf = load_u16x2_f2<kIsBf16>(gu[p]);
        const float2 uf = load_u16x2_f2<kIsBf16>(uu[p]);
        dg = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, dg));
        du = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, du));
      }
      g_c = g_n; u_c = u_n;
    }
  } else {
    for (int32_t j = lane; j < hidden_size; j += 32) {
      const float xv = __half2float(__ldg(xr + j));
      const float gv = kIsBf16 ? bf16_bits_to_f32(__ldcs(gw + j))
                               : __half2float(*reinterpret_cast<const half*>(gw + j));
      const float uv = kIsBf16 ? bf16_bits_to_f32(__ldcs(uw + j))
                               : __half2float(*reinterpret_cast<const half*>(uw + j));
      dg = fmaf(xv, gv, dg);
      du = fmaf(xv, uv, du);
    }
  }
  dg = warp_reduce_sum(dg);
  du = warp_reduce_sum(du);
  if (lane == 0) {
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half_rn(softcapped_swiglu_f32(dg, du, gate_cap, up_cap));
  }
}

template <bool kIsBf16, bool kOutFp32>
__global__ __launch_bounds__(128, 6) void moe_dense_w2_softcap_sm80_kernel(
    const half* __restrict__ inter_slots, const uint16_t* __restrict__ w2_weight,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, void* __restrict__ output,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  __shared__ float s_part[4];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (col >= hidden_size) return;

  float total = 0.0f;
  for (int32_t k_idx = warp; k_idx < top_k; k_idx += 4) {
    const int32_t slot = tok * top_k + k_idx;
    const int32_t eid = __ldg(expert_ids + slot);
    if (eid < 0 || eid >= num_experts) continue;
    const float rw = __ldg(expert_weights + slot);
    if (rw == 0.0f) continue;

    const uint16_t* w2r = w2_weight +
                          (static_cast<size_t>(eid) * hidden_size + col) * inter_size;
    const half* ir = inter_slots + static_cast<size_t>(slot) * inter_size;
    float dot = 0.0f;
    if ((inter_size & 7) == 0 && ((reinterpret_cast<uintptr_t>(ir) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w2r) & 15u) == 0u)) {
      const int32_t i_vec = inter_size >> 3;
      const uint4* iv = reinterpret_cast<const uint4*>(ir);
      const uint4* wv = reinterpret_cast<const uint4*>(w2r);
      uint4 w_c = (lane < i_vec) ? __ldcs(wv + lane) : make_uint4(0u, 0u, 0u, 0u);
      for (int32_t j = lane; j < i_vec; j += 32) {
        const int32_t jn = j + 32;
        uint4 w_n = (jn < i_vec) ? __ldcs(wv + jn) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x = __ldg(iv + j);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(&x);
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(&w_c);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xu[p]));
          const float2 wf = load_u16x2_f2<kIsBf16>(wu[p]);
          dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
        }
        w_c = w_n;
      }
    } else {
      for (int32_t j = lane; j < inter_size; j += 32) {
        const float iv = __half2float(__ldg(ir + j));
        const float wv = kIsBf16 ? bf16_bits_to_f32(__ldcs(w2r + j))
                                 : __half2float(*reinterpret_cast<const half*>(w2r + j));
        dot = fmaf(iv, wv, dot);
      }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) total = fmaf(dot, rw, total);
  }
  if (lane == 0) s_part[warp] = total;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float sum = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
    const size_t idx = static_cast<size_t>(tok) * hidden_size + col;
    if constexpr (kOutFp32) {
      static_cast<float*>(output)[idx] = sum;
    } else {
      static_cast<half*>(output)[idx] = __float2half_rn(sum);
    }
  }
}

template <bool kIsBf16>
__global__ __launch_bounds__(128, 4) void moe_dense_w13_softcap_tc_sm80_kernel(
    const half* __restrict__ hidden, const uint16_t* __restrict__ w13_weight,
    const int32_t* __restrict__ sorted_slots,
    const SoftcapTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, half* __restrict__ inter_sorted,
    int32_t top_k, int32_t hidden_size, int32_t inter_size, float gate_cap,
    float up_cap) {
  constexpr int kStride = 40;
  __shared__ __align__(16) half s_a[2][32][kStride];      // 5,120 B
  __shared__ __align__(16) uint16_t s_wg[2][32][kStride]; // 5,120 B
  __shared__ __align__(16) uint16_t s_wu[2][32][kStride]; // 5,120 B
  __shared__ int32_t s_tok[32];

  const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const SoftcapTileDesc td = tiles[tile_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t col_base = cta_col + warp * 8;
  if (cta_col >= inter_size) return;

  if (tid < 32) {
    s_tok[tid] = (tid < td.count)
                     ? (__ldg(sorted_slots + td.start + tid) / top_k)
                     : -1;
  }
  __syncthreads();

  const size_t exp_base = static_cast<size_t>(td.expert) * (2u * inter_size) * hidden_size;
  const int32_t r_ld = tid >> 2;
  const int32_t c8_ld = (tid & 3) << 3;
  const int32_t a_tok = s_tok[r_ld];
  const int32_t w_col = cta_col + r_ld;
  const bool w_ok = (w_col < inter_size);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = (a_tok >= 0) ? (hidden + static_cast<size_t>(a_tok) * hidden_size + k0 + c8_ld) : hidden;
    const uint16_t* gp = w_ok ? (w13_weight + exp_base + static_cast<size_t>(w_col) * hidden_size + k0 + c8_ld) : w13_weight;
    const uint16_t* up = w_ok ? (w13_weight + exp_base + static_cast<size_t>(inter_size + w_col) * hidden_size + k0 + c8_ld) : w13_weight;
    cp_async16_cg_zfill(&s_a[st][r_ld][c8_ld], aptr, a_tok >= 0);
    cp_async16_cg_zfill(&s_wg[st][r_ld][c8_ld], gp, w_ok);
    cp_async16_cg_zfill(&s_wu[st][r_ld][c8_ld], up, w_ok);
    cp_async_commit();
  };

  float cg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float cu[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < hidden_size; k0 += 32) {
    if (k0 + 32 < hidden_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t row_w = warp * 8 + g;
#pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const uint32_t bg0 = smem_u16x2_to_fp16x2<kIsBf16>(&s_wg[st][row_w][ks + 2 * t]);
      const uint32_t bg1 = smem_u16x2_to_fp16x2<kIsBf16>(&s_wg[st][row_w][ks + 2 * t + 8]);
      const uint32_t bu0 = smem_u16x2_to_fp16x2<kIsBf16>(&s_wu[st][row_w][ks + 2 * t]);
      const uint32_t bu1 = smem_u16x2_to_fp16x2<kIsBf16>(&s_wu[st][row_w][ks + 2 * t + 8]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int32_t r0 = mt * 16 + g;
        const int32_t r1 = r0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t + 8]);
        mma_m16n8k16_f16(cg[mt][0], cg[mt][1], cg[mt][2], cg[mt][3], a0, a1, a2, a3, bg0, bg1);
        mma_m16n8k16_f16(cu[mt][0], cu[mt][1], cu[mt][2], cu[mt][3], a0, a1, a2, a3, bu0, bu1);
      }
    }
    __syncthreads();
    st ^= 1;
  }

  const int32_t c0 = col_base + 2 * t;
  const int32_t c1 = c0 + 1;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t r0 = mt * 16 + g;
    const int32_t r1 = r0 + 8;
    if (r0 < td.count) {
      half* dst = inter_sorted + static_cast<size_t>(td.start + r0) * inter_size;
      if (c0 < inter_size) dst[c0] = __float2half_rn(softcapped_swiglu_f32(cg[mt][0], cu[mt][0], gate_cap, up_cap));
      if (c1 < inter_size) dst[c1] = __float2half_rn(softcapped_swiglu_f32(cg[mt][1], cu[mt][1], gate_cap, up_cap));
    }
    if (r1 < td.count) {
      half* dst = inter_sorted + static_cast<size_t>(td.start + r1) * inter_size;
      if (c0 < inter_size) dst[c0] = __float2half_rn(softcapped_swiglu_f32(cg[mt][2], cu[mt][2], gate_cap, up_cap));
      if (c1 < inter_size) dst[c1] = __float2half_rn(softcapped_swiglu_f32(cg[mt][3], cu[mt][3], gate_cap, up_cap));
    }
  }
}

template <bool kIsBf16>
__global__ __launch_bounds__(128, 4) void moe_dense_w2_tc_sm80_kernel(
    const half* __restrict__ inter_sorted, const uint16_t* __restrict__ w2_weight,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const SoftcapTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_ptr, float* __restrict__ out_f32,
    int32_t top_k, int32_t hidden_size, int32_t inter_size) {
  constexpr int kStride = 40;
  __shared__ __align__(16) half s_a[2][32][kStride];     // 5,120 B
  __shared__ __align__(16) uint16_t s_w[2][64][kStride]; // 10,240 B
  __shared__ int32_t s_tok[32];
  __shared__ float s_wt[32];

  const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const SoftcapTileDesc td = tiles[tile_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t cta_col = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t col_base = cta_col + warp * 16;
  if (cta_col >= hidden_size) return;

  if (tid < 32) {
    if (tid < td.count) {
      const int32_t sl = __ldg(sorted_slots + td.start + tid);
      s_tok[tid] = sl / top_k;
      s_wt[tid] = __ldg(expert_weights + sl);
    } else {
      s_tok[tid] = -1;
      s_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  const size_t exp_base = static_cast<size_t>(td.expert) * hidden_size * inter_size;
  const int32_t r_ld = tid >> 2;
  const int32_t c8_ld = (tid & 3) << 3;
  const bool a_ok = (r_ld < td.count);

  auto issue_stage = [&](int32_t k0, int st) {
    const half* aptr = a_ok ? (inter_sorted + static_cast<size_t>(td.start + r_ld) * inter_size + k0 + c8_ld) : inter_sorted;
    cp_async16_cg_zfill(&s_a[st][r_ld][c8_ld], aptr, a_ok);
#pragma unroll
    for (int wb = 0; wb < 2; ++wb) {
      const int32_t wr = wb * 32 + r_ld;
      const int32_t wcol = cta_col + wr;
      const bool wok = (wcol < hidden_size);
      const uint16_t* wp = wok ? (w2_weight + exp_base + static_cast<size_t>(wcol) * inter_size + k0 + c8_ld) : w2_weight;
      cp_async16_cg_zfill(&s_w[st][wr][c8_ld], wp, wok);
    }
    cp_async_commit();
  };

  float acc[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      acc[mt][nb][0] = 0.f; acc[mt][nb][1] = 0.f;
      acc[mt][nb][2] = 0.f; acc[mt][nb][3] = 0.f;
    }
  }

  issue_stage(0, 0);
  int st = 0;
  for (int32_t k0 = 0; k0 < inter_size; k0 += 32) {
    if (k0 + 32 < inter_size) {
      issue_stage(k0 + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int32_t rw0 = warp * 16 + g;
    const int32_t rw1 = rw0 + 8;
#pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const uint32_t b00 = smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw0][ks + 2 * t]);
      const uint32_t b01 = smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw0][ks + 2 * t + 8]);
      const uint32_t b10 = smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw1][ks + 2 * t]);
      const uint32_t b11 = smem_u16x2_to_fp16x2<kIsBf16>(&s_w[st][rw1][ks + 2 * t + 8]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int32_t r0 = mt * 16 + g;
        const int32_t r1 = r0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[st][r0][ks + 2 * t + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[st][r1][ks + 2 * t + 8]);
        mma_m16n8k16_f16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b10, b11);
      }
    }
    __syncthreads();
    st ^= 1;
  }

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int32_t r0 = mt * 16 + g;
    const int32_t r1 = r0 + 8;
    const int32_t t0 = s_tok[r0];
    const int32_t t1 = s_tok[r1];
    const float w0 = s_wt[r0];
    const float w1 = s_wt[r1];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int32_t c_lo = col_base + nb * 8 + 2 * t;
      const int32_t c_hi = c_lo + 1;
      if (t0 >= 0) {
        float* row = out_f32 + static_cast<size_t>(t0) * hidden_size;
        if (c_lo < hidden_size) atomicAdd(row + c_lo, acc[mt][nb][0] * w0);
        if (c_hi < hidden_size) atomicAdd(row + c_hi, acc[mt][nb][1] * w0);
      }
      if (t1 >= 0) {
        float* row = out_f32 + static_cast<size_t>(t1) * hidden_size;
        if (c_lo < hidden_size) atomicAdd(row + c_lo, acc[mt][nb][2] * w1);
        if (c_hi < hidden_size) atomicAdd(row + c_hi, acc[mt][nb][3] * w1);
      }
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_nvfp4_softcap_forward(
    OnecatSession sess, const OnecatMoeNvfp4SoftcapDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_nvfp4_softcap_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->hidden_states == nullptr || desc->w13_codes == nullptr ||
      desc->w13_scales == nullptr || desc->w2_codes == nullptr ||
      desc->w2_scales == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0 ||
      (desc->hidden_size % 16) != 0 || (desc->intermediate_size % 16) != 0) {
    onecat::detail::set_last_error("onecat_moe_nvfp4_softcap_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->layout != ONECAT_LAYOUT_NVFP4_RAW) {
    onecat::detail::set_last_error("onecat_moe_nvfp4_softcap_forward: requires NVFP4_RAW");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t tk = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t S = M * tk;
  const size_t inter_bytes_full = align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  if (desc->workspace == nullptr || desc->workspace_bytes < inter_bytes_full) {
    onecat::detail::set_last_error("onecat_moe_nvfp4_softcap_forward: workspace too small");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_nvfp4_softcap_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const bool tc_aligned =
      (M >= 16) && ((H % 32) == 0) && ((I % 32) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->hidden_states) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w13_codes) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w2_codes) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w13_scales) & 1u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w2_scales) & 1u) == 0u);
  if (tc_aligned) {
    const size_t fixed_b =
        align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u) * 2u +
        align_up_size(static_cast<size_t>(E + 1) * sizeof(int32_t), 256u) +
        align_up_size(static_cast<size_t>(E + 2) * sizeof(SoftcapTileDesc), 256u) +
        4096u;
    const size_t per_tok_b =
        static_cast<size_t>(tk) * (static_cast<size_t>(I) * sizeof(half) + 8u) +
        static_cast<size_t>(H) * sizeof(float);
    if (desc->workspace_bytes > fixed_b + per_tok_b * 16u) {
      const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
          static_cast<size_t>(M), (desc->workspace_bytes - fixed_b) / per_tok_b));
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      const auto* x_all = static_cast<const half*>(desc->hidden_states);
      auto* out_all = static_cast<half*>(desc->output);
      for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
        const int32_t mc = std::min(max_chunk, M - m0);
        const int32_t sc = mc * tk;
        const int32_t max_tiles = (sc + kScTileM - 1) / kScTileM + E;
        size_t pos = 0;
        auto alloc_w = [&](size_t b) -> uint8_t* {
          uint8_t* p = ws + pos;
          pos = align_up_size(pos + b, 256u);
          return p;
        };
        auto* inter_sorted = reinterpret_cast<half*>(alloc_w(static_cast<size_t>(sc) * I * sizeof(half)));
        auto* out_f32 = reinterpret_cast<float*>(alloc_w(static_cast<size_t>(mc) * H * sizeof(float)));
        auto* counts = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E) * sizeof(int32_t)));
        auto* offsets = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E + 1) * sizeof(int32_t)));
        auto* cursors = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E) * sizeof(int32_t)));
        auto* sorted_slots = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(sc) * sizeof(int32_t)));
        auto* tiles = reinterpret_cast<SoftcapTileDesc*>(alloc_w(static_cast<size_t>(max_tiles) * sizeof(SoftcapTileDesc)));
        auto* num_tiles = reinterpret_cast<int32_t*>(alloc_w(sizeof(int32_t)));

        const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * tk;
        const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * tk;
        ONECAT_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, static_cast<size_t>(mc) * H * sizeof(float), cu_stream));
        ONECAT_CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream));

        const unsigned sblks = static_cast<unsigned>(ceil_div(sc, 256));
        sc_count_experts_kernel<<<sblks, 256, 0, cu_stream>>>(ids_c, counts, sc, E);
        sc_build_tiles_kernel<<<1, 128, 0, cu_stream>>>(counts, offsets, cursors, tiles, num_tiles, E);
        sc_scatter_slots_kernel<<<sblks, 256, 0, cu_stream>>>(ids_c, cursors, sorted_slots, sc, E);
        OnecatStatus st = check_kernel_launch("sc_group_tiles_sm80");
        if (st != ONECAT_OK) return st;

        const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)), static_cast<unsigned>(max_tiles));
        moe_nvfp4_raw_w13_softcap_tc_sm80_kernel<<<g13, 128, 0, cu_stream>>>(
            x_all + static_cast<size_t>(m0) * H,
            static_cast<const uint8_t*>(desc->w13_codes),
            static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
            desc->w13_global_scale_host, sorted_slots, tiles, num_tiles,
            inter_sorted, tk, H, I, desc->gate_softcap, desc->up_softcap);
        st = check_kernel_launch("moe_nvfp4_raw_w13_softcap_tc_sm80");
        if (st != ONECAT_OK) return st;

        const dim3 g2(static_cast<unsigned>(ceil_div(H, 64)), static_cast<unsigned>(max_tiles));
        moe_nvfp4_raw_w2_tc_sm80_kernel<<<g2, 128, 0, cu_stream>>>(
            inter_sorted, static_cast<const uint8_t*>(desc->w2_codes),
            static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
            desc->w2_global_scale_host, sorted_slots, wts_c, tiles, num_tiles,
            out_f32, tk, H, I);
        st = check_kernel_launch("moe_nvfp4_raw_w2_tc_sm80");
        if (st != ONECAT_OK) return st;

        const size_t out_numel = static_cast<size_t>(mc) * H;
        const unsigned cblks = static_cast<unsigned>(
            std::min<size_t>(ceil_div<size_t>(out_numel, 256u), 65535u));
        sc_f32_to_fp16_kernel<<<cblks, 256, 0, cu_stream>>>(
            out_f32, out_all + static_cast<size_t>(m0) * H, out_numel);
        st = check_kernel_launch("sc_f32_to_fp16_sm80");
        if (st != ONECAT_OK) return st;
      }
      return ONECAT_OK;
    }
  }

  auto* inter_slots = static_cast<half*>(desc->workspace);
  const dim3 grid_w13(static_cast<uint32_t>(S), static_cast<uint32_t>(ceil_div(I, 4)));
  const dim3 grid_w2(static_cast<uint32_t>(M), static_cast<uint32_t>(H));

  moe_nvfp4_w13_softcap_sm80_kernel<<<grid_w13, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->hidden_states),
      static_cast<const uint8_t*>(desc->w13_codes),
      static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
      desc->w13_global_scale_host, desc->expert_ids, inter_slots, E, tk, H, I,
      desc->gate_softcap, desc->up_softcap);
  OnecatStatus st = check_kernel_launch("moe_nvfp4_w13_softcap_sm80");
  if (st != ONECAT_OK) return st;

  moe_nvfp4_w2_softcap_sm80_kernel<<<grid_w2, 128, 0, cu_stream>>>(
      inter_slots, static_cast<const uint8_t*>(desc->w2_codes),
      static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
      desc->w2_global_scale_host, desc->expert_ids, desc->expert_weights,
      static_cast<half*>(desc->output), E, tk, H, I);
  return check_kernel_launch("moe_nvfp4_w2_softcap_sm80");
}

OnecatStatus onecat_moe_dense_softcap_forward(
    OnecatSession sess, const OnecatMoeDenseSoftcapDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_dense_softcap_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->hidden_states == nullptr || desc->w13_weight == nullptr ||
      desc->w2_weight == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error("onecat_moe_dense_softcap_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->weight_dtype != ONECAT_DTYPE_FP16 &&
      desc->weight_dtype != ONECAT_DTYPE_BF16) {
    onecat::detail::set_last_error("onecat_moe_dense_softcap_forward: dtype");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t tk = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t S = M * tk;
  const size_t inter_bytes = static_cast<size_t>(S) * I * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < inter_bytes) {
    onecat::detail::set_last_error("onecat_moe_dense_softcap_forward: workspace");
    return ONECAT_ERR_OOM;
  }
  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_dense_softcap_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool is_bf16 = (desc->weight_dtype == ONECAT_DTYPE_BF16);

  const bool tc_ok =
      (M >= 16) && ((H % 32) == 0) && ((I % 32) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->hidden_states) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w13_weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w2_weight) & 15u) == 0u);
  if (tc_ok) {
    const size_t fixed_b =
        align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u) * 2u +
        align_up_size(static_cast<size_t>(E + 1) * sizeof(int32_t), 256u) +
        align_up_size(static_cast<size_t>(E + 2) * sizeof(SoftcapTileDesc), 256u) +
        4096u;
    const size_t per_tok_b =
        static_cast<size_t>(tk) * (static_cast<size_t>(I) * sizeof(half) + 8u) +
        (desc->out_fp32 ? 0u : static_cast<size_t>(H) * sizeof(float));
    if (desc->workspace_bytes > fixed_b + per_tok_b * 16u) {
      const int32_t max_chunk = static_cast<int32_t>(std::min<size_t>(
          static_cast<size_t>(M), (desc->workspace_bytes - fixed_b) / per_tok_b));
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      const auto* x_all = static_cast<const half*>(desc->hidden_states);
      for (int32_t m0 = 0; m0 < M; m0 += max_chunk) {
        const int32_t mc = std::min(max_chunk, M - m0);
        const int32_t sc = mc * tk;
        const int32_t max_tiles = (sc + kScTileM - 1) / kScTileM + E;
        size_t pos = 0;
        auto alloc_w = [&](size_t b) -> uint8_t* {
          uint8_t* p = ws + pos;
          pos = align_up_size(pos + b, 256u);
          return p;
        };
        auto* inter_sorted = reinterpret_cast<half*>(alloc_w(static_cast<size_t>(sc) * I * sizeof(half)));
        float* out_f32 = desc->out_fp32
                             ? (static_cast<float*>(desc->output) + static_cast<size_t>(m0) * H)
                             : reinterpret_cast<float*>(alloc_w(static_cast<size_t>(mc) * H * sizeof(float)));
        auto* counts = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E) * sizeof(int32_t)));
        auto* offsets = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E + 1) * sizeof(int32_t)));
        auto* cursors = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(E) * sizeof(int32_t)));
        auto* sorted_slots = reinterpret_cast<int32_t*>(alloc_w(static_cast<size_t>(sc) * sizeof(int32_t)));
        auto* tiles = reinterpret_cast<SoftcapTileDesc*>(alloc_w(static_cast<size_t>(max_tiles) * sizeof(SoftcapTileDesc)));
        auto* num_tiles = reinterpret_cast<int32_t*>(alloc_w(sizeof(int32_t)));

        const int32_t* ids_c = desc->expert_ids + static_cast<size_t>(m0) * tk;
        const float* wts_c = desc->expert_weights + static_cast<size_t>(m0) * tk;
        ONECAT_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, static_cast<size_t>(mc) * H * sizeof(float), cu_stream));
        ONECAT_CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream));

        const unsigned sblks = static_cast<unsigned>(ceil_div(sc, 256));
        sc_count_experts_kernel<<<sblks, 256, 0, cu_stream>>>(ids_c, counts, sc, E);
        sc_build_tiles_kernel<<<1, 128, 0, cu_stream>>>(counts, offsets, cursors, tiles, num_tiles, E);
        sc_scatter_slots_kernel<<<sblks, 256, 0, cu_stream>>>(ids_c, cursors, sorted_slots, sc, E);
        OnecatStatus st = check_kernel_launch("sc_dense_group_tiles_sm80");
        if (st != ONECAT_OK) return st;

        const dim3 g13(static_cast<unsigned>(ceil_div(I, 32)), static_cast<unsigned>(max_tiles));
        const dim3 g2(static_cast<unsigned>(ceil_div(H, 64)), static_cast<unsigned>(max_tiles));
        if (is_bf16) {
          moe_dense_w13_softcap_tc_sm80_kernel<true><<<g13, 128, 0, cu_stream>>>(
              x_all + static_cast<size_t>(m0) * H, static_cast<const uint16_t*>(desc->w13_weight),
              sorted_slots, tiles, num_tiles, inter_sorted, tk, H, I, desc->gate_softcap, desc->up_softcap);
          st = check_kernel_launch("moe_dense_w13_softcap_tc_sm80(bf16)");
          if (st != ONECAT_OK) return st;
          moe_dense_w2_tc_sm80_kernel<true><<<g2, 128, 0, cu_stream>>>(
              inter_sorted, static_cast<const uint16_t*>(desc->w2_weight),
              sorted_slots, wts_c, tiles, num_tiles, out_f32, tk, H, I);
        } else {
          moe_dense_w13_softcap_tc_sm80_kernel<false><<<g13, 128, 0, cu_stream>>>(
              x_all + static_cast<size_t>(m0) * H, static_cast<const uint16_t*>(desc->w13_weight),
              sorted_slots, tiles, num_tiles, inter_sorted, tk, H, I, desc->gate_softcap, desc->up_softcap);
          st = check_kernel_launch("moe_dense_w13_softcap_tc_sm80(fp16)");
          if (st != ONECAT_OK) return st;
          moe_dense_w2_tc_sm80_kernel<false><<<g2, 128, 0, cu_stream>>>(
              inter_sorted, static_cast<const uint16_t*>(desc->w2_weight),
              sorted_slots, wts_c, tiles, num_tiles, out_f32, tk, H, I);
        }
        st = check_kernel_launch("moe_dense_w2_tc_sm80");
        if (st != ONECAT_OK) return st;
        if (!desc->out_fp32) {
          const size_t out_numel = static_cast<size_t>(mc) * H;
          const unsigned cblks = static_cast<unsigned>(
              std::min<size_t>(ceil_div<size_t>(out_numel, 256u), 65535u));
          sc_f32_to_fp16_kernel<<<cblks, 256, 0, cu_stream>>>(
              out_f32, static_cast<half*>(desc->output) + static_cast<size_t>(m0) * H, out_numel);
          st = check_kernel_launch("sc_dense_f32_to_fp16_sm80");
          if (st != ONECAT_OK) return st;
        }
      }
      return ONECAT_OK;
    }
  }

  auto* inter_slots = static_cast<half*>(desc->workspace);
  const dim3 grid_w13(static_cast<uint32_t>(S), static_cast<uint32_t>(ceil_div(I, 4)));
  const dim3 grid_w2(static_cast<uint32_t>(M), static_cast<uint32_t>(H));
  if (is_bf16) {
    moe_dense_w13_softcap_sm80_kernel<true><<<grid_w13, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states),
        static_cast<const uint16_t*>(desc->w13_weight), desc->expert_ids,
        inter_slots, E, tk, H, I, desc->gate_softcap, desc->up_softcap);
  } else {
    moe_dense_w13_softcap_sm80_kernel<false><<<grid_w13, 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states),
        static_cast<const uint16_t*>(desc->w13_weight), desc->expert_ids,
        inter_slots, E, tk, H, I, desc->gate_softcap, desc->up_softcap);
  }
  OnecatStatus st = check_kernel_launch("moe_dense_w13_softcap_sm80");
  if (st != ONECAT_OK) return st;
  if (is_bf16 && desc->out_fp32) {
    moe_dense_w2_softcap_sm80_kernel<true, true><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, static_cast<const uint16_t*>(desc->w2_weight),
        desc->expert_ids, desc->expert_weights, desc->output, E, tk, H, I);
  } else if (is_bf16) {
    moe_dense_w2_softcap_sm80_kernel<true, false><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, static_cast<const uint16_t*>(desc->w2_weight),
        desc->expert_ids, desc->expert_weights, desc->output, E, tk, H, I);
  } else if (desc->out_fp32) {
    moe_dense_w2_softcap_sm80_kernel<false, true><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, static_cast<const uint16_t*>(desc->w2_weight),
        desc->expert_ids, desc->expert_weights, desc->output, E, tk, H, I);
  } else {
    moe_dense_w2_softcap_sm80_kernel<false, false><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, static_cast<const uint16_t*>(desc->w2_weight),
        desc->expert_ids, desc->expert_weights, desc->output, E, tk, H, I);
  }
  return check_kernel_launch("moe_dense_w2_softcap_sm80");
}

}  // extern "C"

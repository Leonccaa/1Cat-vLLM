// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1CatRT V2 — Turing SM75 fused MoE router + shared gate/up + route plan for the packed shapes
// (E = 256, H = 2048, top 8, shared_inter 128 / 256 / 512), tensor-core step mma.m16n8k8.
// The router and shared-expert weights of these shapes are read in the order that
// onecat_router_pack_fp16_weights writes; every other shape stays in moe_router_sm75.cu.
// STRICT HYGIENE: Zero Torch / Python. Zero env lookups. lmem == 0.

#include "moe_router_fused_sm75.hpp"

#include "kernels/common/sm75_mma.cuh"
#include "moe_router_fused_tc_sm75.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>

namespace onecat::sm75 {
namespace {

__device__ __forceinline__ unsigned rsp_key(half h, int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fffu) == 0u) b = 0u;
  unsigned ordered = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
  return (ordered << 9) | static_cast<unsigned>(511 - id);
}

__device__ __forceinline__ float rsp_unpack(unsigned packed) {
  const unsigned ordered = packed >> 9;
  return __half2float(__ushort_as_half(
      (ordered & 0x8000u) ? (ordered ^ 0x8000u) : (~ordered & 0xffffu)));
}

__device__ __forceinline__ unsigned rsp_warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffffu, value, d));
  return value;
}

__device__ __forceinline__ void rsp_cswap_desc(unsigned& a, unsigned& b) {
  const unsigned hi = max(a, b);
  const unsigned lo = min(a, b);
  a = hi;
  b = lo;
}

__device__ __forceinline__ uint4 rsp_ldcg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ int rsp_atom_add_acq_rel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}

// Exact warp-level E=256 K=8 FP16 ballot-insert Top-8 + softmax. Returns false
// if row contains NaN/+Inf or all -Inf; otherwise populates out_eid & out_w for
// lane < 8.
__device__ __forceinline__ bool rsp_warp_top8_softmax(const half* h8, int lane,
                                                      int& out_eid,
                                                      float& out_w) {
  const int base_id = lane * 8;
  unsigned bad = 0u;
  auto mk = [&](half h, int id) -> unsigned {
    const unsigned bb = __half_as_ushort(h);
    if (((bb & 0x7fffu) > 0x7c00u) || (bb == 0x7c00u)) bad = 0x80000000u;
    return rsp_key(h, id);
  };
  const unsigned k0 = mk(h8[0], base_id + 0), k1 = mk(h8[1], base_id + 1);
  const unsigned k2 = mk(h8[2], base_id + 2), k3 = mk(h8[3], base_id + 3);
  const unsigned k4 = mk(h8[4], base_id + 4), k5 = mk(h8[5], base_id + 5);
  const unsigned k6 = mk(h8[6], base_id + 6), k7 = mk(h8[7], base_id + 7);
  const unsigned a0 = max(k0, k1), b0 = min(k0, k1);
  const unsigned a1 = max(k2, k3), b1 = min(k2, k3);
  const unsigned a2 = max(k4, k5), b2 = min(k4, k5);
  const unsigned a3 = max(k6, k7), b3 = min(k6, k7);
  const unsigned c0 = max(a0, a1), d0 = min(a0, a1);
  const unsigned c1 = max(a2, a3), d1 = min(a2, a3);
  unsigned v = max(c0, c1) | bad;
  unsigned rem_max =
      max(max(min(c0, c1), max(d0, d1)), max(max(b0, b1), max(b2, b3)));

  // Fast 14-shuffle Top-8 of 32 lanes (4x8 bitonic -> 2x8 max-merge -> top-8).
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 2) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); bool hi = (((lane & 2) == 0) != ((lane & 4) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 4) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 4); bool hi = (((lane & 4) == 0) != ((lane & 8) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); bool hi = (((lane & 2) == 0) != ((lane & 8) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 8) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 8); v = max(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 4); bool hi = (((lane & 4) == 0) != ((lane & 16) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); bool hi = (((lane & 2) == 0) != ((lane & 16) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 16) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 16); v = max(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 4); v = ((lane & 4) == 0) ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); v = ((lane & 2) == 0) ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); v = ((lane & 1) == 0) ? max(v, o) : min(v, o); }
  unsigned my_top = v;

  const unsigned top0 = __shfl_sync(0xffffffffu, my_top, 0);
  const bool row_invalid =
      ((top0 & 0x80000000u) != 0u) || ((top0 >> 9) == 0x03ffu);
  if (__builtin_expect(row_invalid, 0)) return false;

  // Direct ballot insertion: inserting any candidate > thresh keeps lanes 0..7
  // sorted descending without a 5-shuffle warp-max per iteration.
  unsigned thresh = __shfl_sync(0xffffffffu, my_top, 7);
  uint32_t bm = __ballot_sync(0xffffffffu, rem_max > thresh);
  while (bm != 0u) {
    const int src = __ffs(bm) - 1;
    const unsigned cand = __shfl_sync(0xffffffffu, rem_max, src);
    const unsigned prev = __shfl_up_sync(0xffffffffu, my_top, 1);
    if (lane < 8 && cand > my_top) {
      my_top = (lane == 0 || cand <= prev) ? cand : prev;
    }
    thresh = __shfl_sync(0xffffffffu, my_top, 7);
    if (lane == src) {
      unsigned best = 0u;
      if (k0 < cand && k0 > best) best = k0;
      if (k1 < cand && k1 > best) best = k1;
      if (k2 < cand && k2 > best) best = k2;
      if (k3 < cand && k3 > best) best = k3;
      if (k4 < cand && k4 > best) best = k4;
      if (k5 < cand && k5 > best) best = k5;
      if (k6 < cand && k6 > best) best = k6;
      if (k7 < cand && k7 > best) best = k7;
      rem_max = best;
    }
    bm = __ballot_sync(0xffffffffu, rem_max > thresh);
  }
  const float largest = rsp_unpack(top0);
  float exponential = 0.0f;
  if (lane < 8) {
    const float scaled = (rsp_unpack(my_top) - largest) * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
  }
  float den = exponential;
  den += __shfl_xor_sync(0xffffffffu, den, 1);
  den += __shfl_xor_sync(0xffffffffu, den, 2);
  den += __shfl_xor_sync(0xffffffffu, den, 4);
  if (lane < 8) {
    asm("div.full.f32 %0, %1, %2;" : "=f"(out_w) : "f"(exponential), "f"(den));
    out_eid = 511 - static_cast<int>(my_top & 511u);
  }
  return true;
}

// ============================================================================
// Weight prepacker for the fused router and shared_up kernels (E=256, H=2048)
// ============================================================================

// Packs row-major router weight [256, 2048] FP16 into coalesced load order:
//   dst_u4[(col_tile * 32 + g) * 64 + hi * 32 + q_split * 8 + r]
// where row = col_tile * 8 + r, k = q_split * 512 + g * 16 + hi * 8 + (0..7).
// Packs row-major shared_gate_up [256, 2048] FP16 into coalesced load order:
//   dst_u4[(tile * 128 + g) * 64 + hi * 32 + col]
// where row = tile * 32 + col, k = g * 16 + hi * 8 + (0..7).
// Because the 32-row tile layout is chunk-independent across 256-row slices,
// larger shared_inter in {256, 512} packs via 2 or 4 sequential 256-row calls.
__global__ __launch_bounds__(256, 4) void skinny_moe_router_pack_fp16_kernel(
    const uint4* __restrict__ src_rw, uint4* __restrict__ dst_rw,
    const uint4* __restrict__ src_sw, uint4* __restrict__ dst_sw) {
  constexpr int kTotalU4 = 256 * (2048 / 8);  // 65,536 uint4s each
  const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int idx = tid; idx < kTotalU4; idx += stride) {
    // 1. Router weight pack
    {
      const int r = idx & 7;
      const int q_split = (idx >> 3) & 3;
      const int hi = (idx >> 5) & 1;
      const int g = (idx >> 6) & 31;
      const int col_tile = idx >> 11;  // 0..31
      const int row = (col_tile << 3) + r;
      const int k_u4 = (q_split << 6) + (g << 1) + hi;  // 0..255
      dst_rw[idx] = __ldg(src_rw + row * 256 + k_u4);
    }
    // 2. Shared gate_up weight pack
    {
      const int col = idx & 31;
      const int hi = (idx >> 5) & 1;
      const int g = (idx >> 6) & 127;
      const int tile = idx >> 13;  // 0..7
      const int row = (tile << 5) + col;
      const int k_u4 = (g << 1) + hi;  // 0..255
      dst_sw[idx] = __ldg(src_sw + row * 256 + k_u4);
    }
  }
}

// ============================================================================
// Single-Launch Fused Router + SharedUp + Top8 Softmax + RoutePlan (E=256)
// ============================================================================

// Caller scratch of the single-launch kernels. Launches on one stream run one after the other, so
// both kernels count in the same `done`; the last block sets it back to zero.
struct RouterScratch {
  __align__(128) float4 part[2][2][8][32];  // split-K partial logits: [K half][column half][row][tile]
  __align__(128) int done;                  // router blocks that have written their logits
};

// (64 + kInter/8)-CTA 1-counter split-K=2 router + fused Gate/Up shared_up +
// exact ballot-insert Top-8 + CSR plan kernel (1 <= M <= 8, H=2048, E=256,
// topk=8, kInter in {128, 256, 512}). 64 router CTAs (16 KiB/CTA) + 16 fused
// shared_up CTAs (kInter=128) = 80 CTAs.
template <int kInter>
__global__ __launch_bounds__(256, 4) void skinny_moe_router_80cta_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int m, RouterScratch* __restrict__ scratch) {
  constexpr int HALF_TILES = kInter / 32;
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = 128;
  constexpr int kSplitGroups = 16;

  __shared__ __align__(16) union {
    struct {
      float g[8][8][8];  // 2048 B
      float u[8][8][8];  // 2048 B
    } gemm;
    struct {
      int offsets[256];  // 0..1023 B
      int ids[64];       // 1024..1279 B
      int warp_cnt[8];   // 1280..1311 B
      int warp_grp[8];   // 1312..1343 B
      int pad[176];      // 1344..2047 B
      int counts[256];   // 2048..3071 B (disjoint from g[8][8][8])
    } plan;
  } sm;
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (blockIdx.x < 64) {
    const int col_tile = static_cast<int>(blockIdx.x) & 31;
    const int kh = static_cast<int>(blockIdx.x) >> 5;
    const int g_begin = kh * 16 + warp * 2;
    const int g = lane >> 2, t = lane & 3;
    float c[4] = {};
    rsp_sm75_router_rows<2, true>(c, x, rw, col_tile, g_begin, 0, m, g, t);
    rsp_sm75_put_cols(&sm.gemm.g[warp][0][0], c[0], c[1], g, t);
    sm.plan.counts[tid] = 0;
    __syncthreads();

    if (tid < 32) {
      if (tid < 16) {
        const int rr = tid >> 1;
        const int lh = tid & 1;
        const int c4 = lh * 4;
        if (rr < m) {
          float s0 = sm.gemm.g[0][rr][c4 + 0];
          float s1 = sm.gemm.g[0][rr][c4 + 1];
          float s2 = sm.gemm.g[0][rr][c4 + 2];
          float s3 = sm.gemm.g[0][rr][c4 + 3];
#pragma unroll
          for (int k = 1; k < 8; ++k) {
            s0 = __fadd_rn(s0, sm.gemm.g[k][rr][c4 + 0]);
            s1 = __fadd_rn(s1, sm.gemm.g[k][rr][c4 + 1]);
            s2 = __fadd_rn(s2, sm.gemm.g[k][rr][c4 + 2]);
            s3 = __fadd_rn(s3, sm.gemm.g[k][rr][c4 + 3]);
          }
          asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(&scratch->part[kh][lh][rr][col_tile]), "f"(s0),
                         "f"(s1), "f"(s2), "f"(s3)
                       : "memory");
        }
      }
      __threadfence();
      __syncwarp();
      if (tid == 0) {
        int last = 0;
        if (rsp_atom_add_acq_rel(&scratch->done, 1) == 63) {
          atomicExch(&scratch->done, 0);
          last = 1;
        }
        s_is_last = last;
      }
    }
    __syncthreads();
    if (!s_is_last) return;

    if (warp < m) {
      const int row = warp;
      const int base_id = lane * 8;
      const float4 a0 = __ldcg(&scratch->part[0][0][row][lane]);
      const float4 a1 = __ldcg(&scratch->part[0][1][row][lane]);
      const float4 b0 = __ldcg(&scratch->part[1][0][row][lane]);
      const float4 b1 = __ldcg(&scratch->part[1][1][row][lane]);
      half h8[8] = {
          __float2half_rn(__fadd_rn(a0.x, b0.x)),
          __float2half_rn(__fadd_rn(a0.y, b0.y)),
          __float2half_rn(__fadd_rn(a0.z, b0.z)),
          __float2half_rn(__fadd_rn(a0.w, b0.w)),
          __float2half_rn(__fadd_rn(a1.x, b1.x)),
          __float2half_rn(__fadd_rn(a1.y, b1.y)),
          __float2half_rn(__fadd_rn(a1.z, b1.z)),
          __float2half_rn(__fadd_rn(a1.w, b1.w)),
      };
      if (router_out != nullptr) {
        *reinterpret_cast<uint4*>(router_out +
                                  static_cast<size_t>(row) * ROUTER_N +
                                  base_id) =
            *reinterpret_cast<const uint4*>(h8);
      }

      int expert_id = lane;
      float norm_w = 0.0f;
      const bool ok = rsp_warp_top8_softmax(h8, lane, expert_id, norm_w);
      if (lane < 8) {
        if (__builtin_expect(!ok, 0)) {
          weights[row * 8 + lane] = 0.0f;
          const int ir = atomicAdd(&sm.plan.counts[lane], 1);
          sm.plan.ids[row * 8 + lane] = (ir << 8) | lane;
        } else {
          weights[row * 8 + lane] = norm_w;
          int ir = 0;
          if (expert_id >= 0 && expert_id < 256) {
            ir = atomicAdd(&sm.plan.counts[expert_id], 1);
          }
          sm.plan.ids[row * 8 + lane] = (ir << 8) | expert_id;
        }
      }
    }
    __syncthreads();

    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt, w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int ng = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += nc;
        w_grp += ng;
      }
    }
    if (lane == 31) {
      sm.plan.warp_cnt[warp] = w_cnt;
      sm.plan.warp_grp[warp] = w_grp;
    }
    if (tid < num_slots) {
      gids[tid] = 0;
      goff[tid] = num_slots;
    }
    if (tid == 0) goff[num_slots] = num_slots;
    __syncthreads();

    int p_cnt = 0, p_grp = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) {
        p_cnt += sm.plan.warp_cnt[w];
        p_grp += sm.plan.warp_grp[w];
      }
    }
    const int base_cnt = p_cnt + w_cnt - cnt;
    const int base_grp = p_grp + w_grp - act;
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int packed_id = sm.plan.ids[tid];
      const int e = packed_id & 255;
      const int ir = packed_id >> 8;
      perm[sm.plan.offsets[e] + ir] = tid;
    }
  } else {
    const int su_idx = static_cast<int>(blockIdx.x) - 64;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int g = lane >> 2, t = lane & 3;
    const int g_first = warp * kSplitGroups;
    const uint4* sw4 = reinterpret_cast<const uint4*>(sw) + target_quad * 8 + g;
    float c[4] = {};
    rsp_sm75_shared_m8(c, x, sw4 + (static_cast<size_t>(tile) * kGroups + g_first) * 64,
                       sw4 + (static_cast<size_t>(tile + HALF_TILES) * kGroups + g_first) * 64,
                       g_first, m, g, t);
    rsp_sm75_put_rows(&sm.gemm.g[warp][0][0], c[0], c[1], g, t);
    rsp_sm75_put_rows(&sm.gemm.u[warp][0][0], c[2], c[3], g, t);
    __syncthreads();
    if (tid < 64) {
      const int rr_t = tid >> 3, cc_t = tid & 7;
      if (rr_t < m) {
        float gate = sm.gemm.g[0][rr_t][cc_t], up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
        for (int s = 1; s < 8; ++s) {
          gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
          up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
        }
        const half gate_h = __float2half_rn(gate);
        const half up_h = __float2half_rn(up);
        const float value = __half2float(gate_h);
        const half activated =
            __float2half_rn(__fdividef(value, __fadd_rn(1.f, __expf(-value))));
        shared_out[static_cast<size_t>(rr_t) * kInter + tile * 32 +
                   target_quad * 8 + cc_t] = __hmul(activated, up_h);
      }
    }
  }
}

// Single-launch fused router + shared_up (+ optional select+plan) for flagship
// packed shapes (H=2048, E=256, topk=8, kInter in {128, 256, 512}):
//   - DoPlan=true  (9 <= M <= 16, MinBlocks=4): single-launch fused GEMM+plan.
//   - DoPlan=false (17 <= M <= 512, MinBlocks=2): persistent L1/L2-cached GEMM
//     paired with multi-CTA topk + CSR planner.
template <int Groups, int kInter, bool DoPlan = true, int MinBlocks = 4>
__global__ __launch_bounds__(256, MinBlocks)
void skinny_moe_router_shared_up_plan_m64_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int m, RouterScratch* __restrict__ scratch) {
  constexpr int K = 2048;
  constexpr int HALF_TILES = kInter / 32;
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = K / 16;                 // 128
  constexpr int kSplitGroups = kGroups / 8;       // 16
  constexpr int kQuadK = K / 4;                   // 512
  constexpr int kRQuadGroups = kQuadK / 16;       // 32
  constexpr int kRWarpGroups = kRQuadGroups / 8;  // 4
  constexpr int kRowTile = Groups * 8;
  // More than two blocks per SM leave a thread 80 registers: read half a k group at a time there.
  constexpr int kSm75Step = MinBlocks > 2 ? kRspChunks / 2 : kRspChunks;

  __shared__ union {
    struct {
      float g[8][8][8];
      float u[8][8][8];
    } gemm;
    struct {
      int ids[512];
      int counts[256];
      int offsets[256];
      int warp_cnt[8];
      int warp_grp[8];
      int is_last;
    } plan;
  } sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_stride = static_cast<int>(gridDim.y) * kRowTile;

  if (blockIdx.x < 32) {
    const int col_tile = static_cast<int>(blockIdx.x);
    const int g_begin = warp * kRWarpGroups;
    for (int row_base = static_cast<int>(blockIdx.y) * kRowTile; row_base < m;
         row_base += row_stride) {
      static_assert(Groups == 2, "one instruction covers two blocks of 8 rows");
      const int g = lane >> 2, t = lane & 3;
      float c[4] = {};
      rsp_sm75_router_rows<kRWarpGroups, DoPlan, kSm75Step>(c, x, rw, col_tile, g_begin, row_base,
                                                            m, g, t);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int gm = min(8, m - (row_base + p * 8));
        if (gm <= 0) break;
        rsp_sm75_put_cols(&sm.gemm.g[warp][0][0], c[2 * p], c[2 * p + 1], g, t);
        __syncthreads();
        if (tid < 64) {
          const int rr = tid >> 3, cc = tid & 7;
          if (rr < gm) {
            float sum = sm.gemm.g[0][rr][cc];
#pragma unroll
            for (int k = 1; k < 8; ++k)
              sum = __fadd_rn(sum, sm.gemm.g[k][rr][cc]);
            router_out[static_cast<size_t>(row_base + p * 8 + rr) * ROUTER_N +
                       col_tile * 8 + cc] = __float2half_rn(sum);
          }
        }
        if (!DoPlan || p + 1 < Groups) __syncthreads();
      }
      if constexpr (DoPlan) break;
    }

    if constexpr (DoPlan) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int total_router_ctas = 32 * static_cast<int>(gridDim.y);
      const int done = rsp_atom_add_acq_rel(&scratch->done, 1);
      const int last = (done == total_router_ctas - 1) ? 1 : 0;
      if (last) atomicExch(&scratch->done, 0);
      sm.plan.is_last = last;
    }
    __syncthreads();
    if (!sm.plan.is_last) return;

    sm.plan.counts[tid] = 0;
    __syncthreads();

    for (int row = warp; row < m; row += 8) {
      const uint4 raw8 = rsp_ldcg_u4(
          router_out + static_cast<size_t>(row) * ROUTER_N + lane * 8);
      int expert_id = lane;
      float norm_w = 0.0f;
      const bool ok = rsp_warp_top8_softmax(
          reinterpret_cast<const half*>(&raw8), lane, expert_id, norm_w);
      if (lane < 8) {
        if (__builtin_expect(!ok, 0)) {
          weights[row * 8 + lane] = 0.0f;
          sm.plan.ids[row * 8 + lane] = lane;
          atomicAdd(&sm.plan.counts[lane], 1);
        } else {
          weights[row * 8 + lane] = norm_w;
          sm.plan.ids[row * 8 + lane] = expert_id;
          if (expert_id >= 0 && expert_id < 256)
            atomicAdd(&sm.plan.counts[expert_id], 1);
        }
      }
    }

    __syncthreads();
    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt;
    int w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += n_cnt;
        w_grp += n_grp;
      }
    }
    if (lane == 31) {
      sm.plan.warp_cnt[warp] = w_cnt;
      sm.plan.warp_grp[warp] = w_grp;
    }
    const int max_groups = (num_slots < 256) ? num_slots : 256;
    for (int s = tid; s < max_groups; s += 256) {
      gids[s] = 0;
      goff[s] = num_slots;
    }
    if (tid == 0) goff[max_groups] = num_slots;
    __syncthreads();

    if (warp == 0) {
      int bc = lane < 8 ? sm.plan.warp_cnt[lane] : 0;
      int bg = lane < 8 ? sm.plan.warp_grp[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, bc, off);
        const int ng = __shfl_up_sync(0xffffffffu, bg, off);
        if (lane >= off) {
          bc += nc;
          bg += ng;
        }
      }
      if (lane < 8) {
        sm.plan.warp_cnt[lane] = bc;
        sm.plan.warp_grp[lane] = bg;
      }
    }
    __syncthreads();

    const int base_cnt =
        (warp > 0 ? sm.plan.warp_cnt[warp - 1] : 0) + w_cnt - cnt;
    const int base_grp =
        (warp > 0 ? sm.plan.warp_grp[warp - 1] : 0) + w_grp - act;
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    for (int s = tid; s < num_slots; s += 256) {
      const int e = sm.plan.ids[s];
      const int pos = atomicAdd(&sm.plan.offsets[e], 1);
      perm[pos] = s;
    }
    }
  } else {
    const int su_idx = static_cast<int>(blockIdx.x) - 32;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    for (int row_base = static_cast<int>(blockIdx.y) * kRowTile; row_base < m;
         row_base += row_stride) {
      const int g = lane >> 2, t = lane & 3;
      const int g_first = warp * kSplitGroups;
      const uint4* sw4 = reinterpret_cast<const uint4*>(sw) + target_quad * 8 + g;
      float c[Groups][4] = {};
      rsp_sm75_shared_rows<Groups, DoPlan, kSm75Step>(
          c, x, sw4 + (static_cast<size_t>(tile) * kGroups + g_first) * 64,
          sw4 + (static_cast<size_t>(tile + HALF_TILES) * kGroups + g_first) * 64, g_first,
          row_base, m, g, t);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int gm = min(8, m - (row_base + p * 8));
        if (gm <= 0) break;
        rsp_sm75_put_rows(&sm.gemm.g[warp][0][0], c[p][0], c[p][1], g, t);
        rsp_sm75_put_rows(&sm.gemm.u[warp][0][0], c[p][2], c[p][3], g, t);
        __syncthreads();
        if (tid < 64) {
          const int rr_t = tid >> 3, cc_t = tid & 7;
          if (rr_t < gm) {
            float gate = sm.gemm.g[0][rr_t][cc_t];
            float up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
            for (int s = 1; s < 8; ++s) {
              gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
              up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
            }
            const half gate_h = __float2half_rn(gate);
            const half up_h = __float2half_rn(up);
            const float value = __half2float(gate_h);
            const half activated =
                __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
            shared_out[static_cast<size_t>(row_base + p * 8 + rr_t) * kInter +
                       tile * 32 + target_quad * 8 + cc_t] =
                __hmul(activated, up_h);
          }
        }
        if (!DoPlan || p + 1 < Groups) __syncthreads();
      }
      if constexpr (DoPlan) break;
    }
  }
}

#include "moe_router_fused_topk_sm75.cuh"

template <int kInter>
OnecatStatus launch_router_fused(
    const OnecatMoeRouterPlanDesc* desc, cudaStream_t cu_stream) {
  const int32_t m = desc->num_tokens;
  const unsigned su_ctas = static_cast<unsigned>(kInter / 8);
  const auto* x = static_cast<const half*>(desc->x);
  const auto* rw = static_cast<const half*>(desc->rw_packed);
  const auto* sw = static_cast<const half*>(desc->sw_packed);
  auto* rout = static_cast<half*>(desc->router_out);
  auto* sout = static_cast<half*>(desc->shared_out);
  auto* scratch = static_cast<RouterScratch*>(desc->scratch);
  if (m <= 16 && (scratch == nullptr || desc->scratch_bytes < sizeof(RouterScratch))) {
    onecat::detail::set_last_error(
        "onecat_moe_router_plan_shared_up: scratch below "
        "onecat_moe_router_scratch_bytes");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m <= 8) {
    skinny_moe_router_80cta_m8_kernel<kInter><<<64u + su_ctas, 256, 0, cu_stream>>>(
        x, rw, sw, rout, sout, desc->weights, desc->perm, desc->gids,
        desc->goff, m, scratch);
    return check_kernel_launch("skinny_moe_router_80cta_m8_kernel");
  }
  if (m <= 16) {
    const unsigned grid_y = static_cast<unsigned>((m + 15) / 16);
    skinny_moe_router_shared_up_plan_m64_kernel<2, kInter, true, 3>
        <<<dim3(32u + su_ctas, grid_y), 256, 0, cu_stream>>>(
            x, rw, sw, rout, sout, desc->weights, desc->perm, desc->gids,
            desc->goff, m, scratch);
    return check_kernel_launch("skinny_moe_router_shared_up_plan_m64_kernel");
  }
  const unsigned grid_y = static_cast<unsigned>(std::min((m + 15) / 16, 4));
  OnecatStatus st = ONECAT_OK;
  if constexpr (kInter == 128) {
    skinny_moe_router_shared_up_gemm_m512_kernel<2>
        <<<dim3(48u, grid_y), 256, 0, cu_stream>>>(x, rw, sw, rout, sout, m);
    st = check_kernel_launch("skinny_moe_router_shared_up_gemm_m512_kernel");
  } else {
    skinny_moe_router_shared_up_plan_m64_kernel<2, kInter, false, 2>
        <<<dim3(32u + su_ctas, grid_y), 256, 0, cu_stream>>>(
            x, rw, sw, rout, sout, desc->weights, desc->perm, desc->gids,
            desc->goff, m, scratch);
    st = check_kernel_launch("skinny_moe_router_shared_up_plan_m64_kernel");
  }
  if (st != ONECAT_OK) return st;
  const unsigned topk_ctas = static_cast<unsigned>((m + 7) / 8);
  skinny_moe_router_topk_multi_cta_kernel
      <<<topk_ctas, 256, 0, cu_stream>>>(rout, desc->weights, desc->perm, m);
  st = check_kernel_launch("skinny_moe_router_topk_multi_cta_kernel");
  if (st != ONECAT_OK) return st;
  if (m > kRouterFusedPlanRows) return ONECAT_OK;  // the caller builds the plan
  skinny_moe_router_csr_from_ids_kernel<<<1, 512, 0, cu_stream>>>(
      desc->perm, desc->gids, desc->goff, m * 8);
  return check_kernel_launch("skinny_moe_router_csr_from_ids_kernel");
}

}  // namespace

bool router_fused_shape(int32_t num_experts, int32_t hidden_size, int32_t shared_inter,
                        int32_t top_k) {
  return num_experts == 256 && hidden_size == 2048 &&
         (shared_inter == 128 || shared_inter == 256 || shared_inter == 512) && top_k == 8;
}

size_t router_fused_scratch_bytes() { return sizeof(RouterScratch); }

OnecatStatus router_fused_launch(const OnecatMoeRouterPlanDesc* desc, int32_t shared_inter,
                                 cudaStream_t stream) {
  if (shared_inter == 128) return launch_router_fused<128>(desc, stream);
  if (shared_inter == 256) return launch_router_fused<256>(desc, stream);
  return launch_router_fused<512>(desc, stream);
}

OnecatStatus router_fused_pack(const void* src_rw, void* dst_rw, const void* src_sw, void* dst_sw,
                               cudaStream_t stream) {
  skinny_moe_router_pack_fp16_kernel<<<256, 256, 0, stream>>>(
      static_cast<const uint4*>(src_rw), static_cast<uint4*>(dst_rw),
      static_cast<const uint4*>(src_sw), static_cast<uint4*>(dst_sw));
  return check_kernel_launch("skinny_moe_router_pack_fp16_kernel");
}

}  // namespace onecat::sm75

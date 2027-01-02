// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// One launch for a whole step of the row-sharded HyperConnection: what
// onecat_hc_prefill_peer_reduce_combine_norm, the LoRA down projection with its
// activation and onecat_hc_prefill_peer_up_mix_allgather do in eight. A verify
// pass has so few rows that those eight are mostly launch, signal and wait.
//
// H / 32 blocks of 16 warps, one an SM. Block i = l16 + 16 p owns tile i of 32
// columns in the last part, and the NG tiles l16, l16 + 16, ... in the parts
// that need sums over a whole row. Its warps work in two crews, so that loading
// a matrix always hides behind the work of the other crew:
//   front: adds up the partial sums of the four ranks, updates the residual,
//     normalises the rows, then loads weights of the up projection and
//     multiplies;
//   back: loads weights of the down projection and multiplies, adds up over the
//     blocks and activates, then gates, mixes and pushes the rows to all ranks.
//
// Blocks hand each other sums through global memory past the L1 cache (.cg).
// The barriers between them therefore need no fence that invalidates it, which
// would also throw away the weights on their way.
#include <algorithm>
#include <cstdint>

#include "comm/comm_internal.hpp"
#include "hc_common.cuh"
#include "hc_peer_common.cuh"
#include "onecat/ops_norm_quant.h"

namespace {

using namespace onecat::sm70::hc_detail;
using onecat::sm70::hc_p2p_ld_u32;
using onecat::sm70::hc_p2p_st_u32;
using onecat::sm70::hc_peer_sel;
using onecat::sm70::HcPeerPtrs4;

constexpr int kMaxRows = 64;  // a rank
constexpr int kFront = 1;     // names of the crews' barriers
constexpr int kBack = 2;

struct ExchangeArgs {
  HcPeerPtrs4 rs;       // two banks of partial sums a rank
  HcPeerPtrs4 ag;       // two banks of finished rows a rank
  HcPeerPtrs4 rs_sync;  // [rank]: the round whose partial sums it has written
  HcPeerPtrs4 ag_sync;  // [rank]: the round whose finished rows it has pushed
  uint32_t* rs_ep;
  uint32_t* ag_ep;
  uint32_t* bar;  // blocks that have come; how many had when a launch ended
  int64_t bank_elems;
  const __half* norm_w;  // [H], or [4 H] with one a stream
  const __half* w_down;  // [L, 4 H]
  const __half* w_up;    // [4 H, L]
  const __half* w_inj;   // [4, 4 H]
  __half* hyper;         // [rows, 4 H]
  __half* inj;           // [rows, 4]
  __half* lora;          // [rows, L]
  float* sq;             // [rows, 16, 4]: squares by l16 and stream
  float* sums;  // [rows, L / 4 + 1, 16, 4]: LoRA and inject sums by l16
  float eps;
  int per_branch;
  int rank;
  int stride;
  int rows;
  uint32_t zero;  // is 0, but the compiler does not know
};

#define HCE_DEV __device__ __forceinline__

HCE_DEV uint16_t ld_cg_u16(const __half* p) {
  uint16_t v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

HCE_DEV uint16_t ld_cv_u16(const __half* p) {
  uint16_t v;
  asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

HCE_DEV uint4 ld_cg_u4(const __half* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

HCE_DEV float4 ld_cg_f4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

HCE_DEV float f16(uint16_t v) { return __half2float(__ushort_as_half(v)); }

HCE_DEV float clamp16(float x) { return fminf(fmaxf(x, -65504.0f), 65504.0f); }

HCE_DEV void unpack8(uint4 v, float (&f)[8]) {
  unpack_u4_to_f32x8(v, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
}

// Adds one after everything the block has written is seen by the device.
HCE_DEV uint32_t arrive(uint32_t* p) {
  uint32_t v;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v + 1u;
}

// The same for all ranks, and sees what those that came before have written.
HCE_DEV uint32_t arrive_sys(uint32_t* p) {
  uint32_t v;
  asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v + 1u;
}

HCE_DEV void st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v)
               : "memory");
}

HCE_DEV bool before(uint32_t a, uint32_t b) {
  return static_cast<int32_t>(a - b) < 0;
}

// Barrier of the kWarps warps of one crew.
template <int kCrew, int kWarps>
HCE_DEV void crew_sync() {
  asm volatile("barrier.sync.aligned %0, %1;" ::"n"(kCrew), "n"(kWarps * 32)
               : "memory");
}

// Barrier of one crew over all blocks.
template <int kCrew, int kWarps>
HCE_DEV void grid_sync(uint32_t* bar, uint32_t target, int thread) {
  crew_sync<kCrew, kWarps>();
  if (thread == 0) {
    uint32_t v = arrive(bar);
    const long long t0 = clock64();
    while (before(v, target)) {
      v = hc_p2p_ld_u32(bar);
      if (clock64() - t0 > 45000000000LL) __trap();
    }
  }
  crew_sync<kCrew, kWarps>();
}

// Threads 0 to 3 wait for one rank each.
HCE_DEV void wait_ranks(uintptr_t sync, uint32_t round, int thread) {
  if (thread >= 4) return;
  const auto* flag = reinterpret_cast<const uint32_t*>(sync) + thread;
  const long long t0 = clock64();
  while (before(hc_p2p_ld_u32(flag), round)) {
    if (clock64() - t0 > 45000000000LL) __trap();
  }
}

template <int H, int L>
__global__ __launch_bounds__(512, 1) void hc_peer_exchange_kernel(
    const ExchangeArgs a) {
  constexpr int kBlocks = H / 32;
  constexpr int NG = kBlocks / 16;  // tiles of a block
  constexpr int kBackWarps = 2 * NG;
  constexpr int kFrontWarps = 16 - kBackWarps;
  constexpr int kLeft = 16 - 2 * kFrontWarps;  // groups of 8 up rows for back
  constexpr int kVecs = L / 32;                // 16-byte pieces a quad has of L
  constexpr int kSums = L / 4 + 1;             // float4 sums a row
  constexpr int H4 = 4 * H;
  extern __shared__ __align__(16) char smem[];

  const int block = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int l16 = block & 15, p = block >> 4;
  const int lane = tid & 31, warp = tid >> 5, quad = (lane >> 2) & 3;
  const int row8 = (lane & 3) + ((lane & 16) ? 4 : 0);  // of a tensor operand
  const int even = (lane & 1) + ((lane & 16) ? 4 : 0);  // of a tensor result
  const int rows = a.rows, groups = (rows + 7) >> 3;
  const uint32_t rs_round = hcx_ld_local_u32(a.rs_ep) + 1u;
  const uint32_t ag_round = hcx_ld_local_u32(a.ag_ep) + 1u;
  const uint32_t base = hcx_ld_local_u32(a.bar + 1);

  // Shared memory, first half of the kernel. normed: [slot][group of 8 rows]
  // [stream][8 columns][row]; slot s holds tile l16 + 16 ((p + s) % NG).
  uint4* const normed = reinterpret_cast<uint4*>(smem);
  const int slot_vecs = groups * 128;
  float4* const inv_norm = reinterpret_cast<float4*>(normed + NG * slot_vecs);
  float* const inj_sum = reinterpret_cast<float*>(inv_norm + groups * 8);
  float* const down_sum = reinterpret_cast<float*>(inv_norm + groups * 8 +
                                                   (groups * 8 * NG + 3) / 4);
  // Second half: slot 0 stays, the others make room. up_sum: [quad][8 rows]
  // [stream][32 columns], and [quad][8 rows][32 columns] of the last stream for
  // the second half of L that the back crew multiplies.
  uint4* const lora = normed + slot_vecs;
  float* const up_sum = reinterpret_cast<float*>(lora + groups * L);
  __half* const mixed_row = reinterpret_cast<__half*>(up_sum + 5120);

  // Weights of the up projection for group g of 8 of this block's 128 columns.
  const auto up_weights = [&](int g) {
    const int first = (g >> 2) * H + 32 * block + (g & 3) * 8;
    return a.w_up + static_cast<size_t>(first + row8) * L + 8 * quad;
  };

  if (warp >= kBackWarps) {
    const int f = warp - kBackWarps, ft = tid - 32 * kBackWarps;
    if (block == 0 && ft < 4) {
      // The kernel that wrote the partial sums has ended: they can be read.
      hc_p2p_st_u32(
          reinterpret_cast<uint32_t*>(hc_peer_sel(a.rs_sync, ft)) + a.rank,
          rs_round);
    }
    wait_ranks(hc_peer_sel(a.rs_sync, a.rank), rs_round, ft);
    crew_sync<kFront, kFrontWarps>();

    // 1. Sum over the ranks, residual and squares: every NG-th row, all tiles
    // of this block. A warp asks for four pieces before it uses the first.
    {
      constexpr int kDepth = 4;
      const int own = rows > p ? (rows - p + NG - 1) / NG : 0;
      const int items = own * NG;
      const int64_t bank = ((rs_round - 1u) & 1u) * a.bank_elems;
      for (int i0 = 0; i0 < items; i0 += kFrontWarps * kDepth) {
        uint16_t v[kDepth][4], h[kDepth][4];
        uint2 gate[kDepth];
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
          const int it = i0 + d * kFrontWarps + f;
          if (it < items) {
            const int x = it / NG, j = it - x * NG, r = p + x * NG;
            const int col = 32 * (l16 + 16 * j) + lane;
            const int64_t at =
                bank + static_cast<int64_t>(a.rank * a.stride + r) * H + col;
            const __half* const res =
                a.hyper + static_cast<size_t>(r) * H4 + col;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const __half* src =
                  reinterpret_cast<const __half*>(q == 0   ? a.rs.p0
                                                  : q == 1 ? a.rs.p1
                                                  : q == 2 ? a.rs.p2
                                                           : a.rs.p3) +
                  at;
              v[d][q] = a.rank == q ? ld_cg_u16(src) : ld_cv_u16(src);
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) h[d][b] = ld_cg_u16(res + b * H);
            gate[d] = hcx_ldcg2(reinterpret_cast<const uint2*>(a.inj + r * 4));
          }
        }
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
          const int it = i0 + d * kFrontWarps + f;
          if (it < items) {
            const int x = it / NG, j = it - x * NG, r = p + x * NG;
            __half* const res = a.hyper + static_cast<size_t>(r) * H4 +
                                32 * (l16 + 16 * j) + lane;
            float g[4], s[4];
            h2560_decode_inj_g(gate[d], lane, g);
            const float out = __half2float(
                __float2half_rn(clamp16((f16(v[d][0]) + f16(v[d][1])) +
                                        (f16(v[d][2]) + f16(v[d][3])))));
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const __half o =
                  __float2half_rn(clamp16(fmaf(out, g[b], f16(h[d][b]))));
              hcx_st_res_half(res + b * H, o);
              const float y = __half2float(o);
              s[b] = y * y;
            }
#pragma unroll
            for (int q = 16; q > 0; q >>= 1) {
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                s[b] += __shfl_xor_sync(0xffffffffu, s[b], q);
              }
            }
            if (lane == 0) normed[x * NG + j] = *reinterpret_cast<uint4*>(s);
          }
        }
      }
      crew_sync<kFront, kFrontWarps>();
      if (ft < own) {
        const auto* q = reinterpret_cast<const float4*>(normed + ft * NG);
        float4 t = make_float4(q[0].x + q[2].x, q[0].y + q[2].y,
                               q[0].z + q[2].z, q[0].w + q[2].w);
        if constexpr (NG == 5) {
          t = make_float4(t.x + q[4].x, t.y + q[4].y, t.z + q[4].z,
                          t.w + q[4].w);
        }
        hcx_st_cg_f4(
            reinterpret_cast<float4*>(a.sq) + (p + ft * NG) * 16 + l16,
            make_float4(t.x + (q[1].x + q[3].x), t.y + (q[1].y + q[3].y),
                        t.z + (q[1].z + q[3].z), t.w + (q[1].w + q[3].w)));
      }
    }
    grid_sync<kFront, kFrontWarps>(a.bar, base + kBlocks, ft);
    if (block == 0 && ft == 0) *a.rs_ep = rs_round;

    // 2. Norms of all rows, two a warp; every lane stays in the loop because
    // the shuffles need all 32.
    for (int x = 2 * f; x < rows; x += 2 * kFrontWarps) {
      const int r = min(x + (lane >> 4), rows - 1);
      float4 s = ld_cg_f4(a.sq + (r * 16 + (lane & 15)) * 4);
#pragma unroll
      for (int q = 8; q > 0; q >>= 1) {
        s.x += __shfl_xor_sync(0xffffffffu, s.x, q);
        s.y += __shfl_xor_sync(0xffffffffu, s.y, q);
        s.z += __shfl_xor_sync(0xffffffffu, s.z, q);
        s.w += __shfl_xor_sync(0xffffffffu, s.w, q);
      }
      if ((lane & 15) == 0) {
        constexpr float k = 1.0f / static_cast<float>(H);
        inv_norm[r] =
            make_float4(rsqrtf(s.x * k + a.eps), rsqrtf(s.y * k + a.eps),
                        rsqrtf(s.z * k + a.eps), rsqrtf(s.w * k + a.eps));
      }
    }
    crew_sync<kFront, kFrontWarps>();
    // The normed rows of this block's tiles, and row p of the inject product.
    const int c8 = tid & 3;
    for (int i0 = ft >> 2; i0 < groups * 8 * NG; i0 += 24 * kFrontWarps) {
      uint4 v[3][4];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int it = i0 + d * 8 * kFrontWarps, r = it / NG, s = it - r * NG;
        if (r < rows) {
          const __half* h = a.hyper + static_cast<size_t>(r) * H4 +
                            32 * (l16 + 16 * ((p + s) % NG)) + 8 * c8;
#pragma unroll
          for (int b = 0; b < 4; ++b) v[d][b] = ld_cg_u4(h + b * H);
        }
      }
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int it = i0 + d * 8 * kFrontWarps, r = it / NG, s = it - r * NG;
        const int j = (p + s) % NG, col = 32 * (l16 + 16 * j) + 8 * c8;
        float acc[8] = {};
        if (it >= groups * 8 * NG) break;
        uint4* const dst = normed + s * slot_vecs + (r >> 3) * 128 + (r & 7);
        if (r < rows) {
          const float4 n = inv_norm[r];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float k = b == 0 ? n.x : b == 1 ? n.y : b == 2 ? n.z : n.w;
            float x[8], w[8];
            unpack8(v[d][b], x);
            unpack8(__ldg(reinterpret_cast<const uint4*>(
                        a.norm_w + (a.per_branch ? b * H : 0) + col)),
                    w);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
              const float y = x[q] * k;
              x[q] = clamp16(fmaf(y, w[q], y));
            }
            const uint4 o = pack_f32x8_to_u4(x[0], x[1], x[2], x[3], x[4], x[5],
                                             x[6], x[7]);
            dst[(b * 4 + c8) * 8] = o;
            if (p < 4) {
              unpack8(o, x);
              unpack8(__ldg(reinterpret_cast<const uint4*>(a.w_inj + p * H4 +
                                                           b * H + col)),
                      w);
#pragma unroll
              for (int q = 0; q < 8; ++q) acc[q] = fmaf(x[q], w[q], acc[q]);
            }
          }
        } else {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            dst[(b * 4 + c8) * 8] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (int q = 2; q > 0; q >>= 1) {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], q);
          }
        }
        if (c8 == 0) {
          inj_sum[r * NG + j] = ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
                                ((acc[1] + acc[5]) + (acc[3] + acc[7]));
        }
      }
    }
    crew_sync<kFront, kFrontWarps>();
    if (p < 4) {
      for (int r = ft; r < rows; r += 32 * kFrontWarps) {
        const float* q = inj_sum + r * NG;
        float t = q[0] + q[2];
        if constexpr (NG == 5) t += q[4];
        hcx_st_cg_f32(
            a.sums + ((static_cast<size_t>(r) * kSums + L / 4) * 16 + l16) * 4 +
                p,
            t + (q[1] + q[3]));
      }
    }
    __syncthreads();  // the back crew can multiply

    // 5. Two groups of 8 columns of the up projection. A load takes 512 bytes
    // in whole cache lines and waits for the one before the last.
    const int first = 2 * f;
    uint4 u[2][kVecs];
    uint32_t z = 0u;
    const __half* const weights = up_weights(first);
#pragma unroll
    for (int i = 0; i < 2 * kVecs; ++i) {
      if (i >= 2) z = u[(i - 2) / kVecs][(i - 2) % kVecs].x & a.zero;
      u[i / kVecs][i % kVecs] = hcx_ldcsv(reinterpret_cast<const uint4*>(
          weights + (i / kVecs) * 8 * L + 32 * (i % kVecs) + z));
    }
    __syncthreads();  // the LoRA values are there
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
      float c0[8] = {}, c1[8] = {};
      const uint4* x = lora + (g * (L / 8) + quad) * 8 + row8;
#pragma unroll
      for (int q = 0; q < kVecs; ++q) {
        const uint4 v = x[q * 32];
        hcx_mma(c0, v.x, v.y, u[0][q].x, u[0][q].y);
        hcx_mma(c1, v.x, v.y, u[1][q].x, u[1][q].y);
        hcx_mma(c0, v.z, v.w, u[0][q].z, u[0][q].w);
        hcx_mma(c1, v.z, v.w, u[1][q].z, u[1][q].w);
      }
      float* const dst = up_sum + quad * 1024;
      h2560_store_mma_f2(dst, 128, even, even | 2, first * 8 + (lane & 2), c0);
      h2560_store_mma_f2(dst, 128, even, even | 2, first * 8 + 8 + (lane & 2),
                         c1);
      __syncthreads();
      __syncthreads();
      if (g + 1 < groups) __syncthreads();
    }
    return;
  }

  // 3. The back crew: 64 rows of the down projection. A warp has 32 of them for
  // one tile: w[stream][group of 8 rows].
  const int slot = warp >> 1;
  uint4 w[4][4];
  {
    const int first = 64 * p + (warp & 1) * 32;
    const __half* const weights =
        a.w_down + static_cast<size_t>(first + row8) * H4 +
        32 * (l16 + 16 * ((p + slot) % NG)) + 8 * quad;
    uint32_t z = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (i >= 2) z = w[(i - 2) >> 2][(i - 2) & 3].x & a.zero;
      w[i >> 2][i & 3] = hcx_ldcsv(reinterpret_cast<const uint4*>(
          weights + (i >> 2) * H + static_cast<size_t>(i & 3) * 8 * H4 + z));
    }
  }
  __syncthreads();  // the normed rows are there
#pragma unroll 1
  for (int g = 0; g < groups; ++g) {
    float acc[4][8] = {};
    const uint4* x = normed + slot * slot_vecs + g * 128 + quad * 8 + row8;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint4 v = x[b * 32];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        hcx_mma(acc[n], v.x, v.y, w[b][n].x, w[b][n].y);
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        hcx_mma(acc[n], v.z, v.w, w[b][n].z, w[b][n].w);
      }
    }
    // Each quad has a quarter of the columns for all four groups. Two exchanges
    // give quad n the whole sum of group n: (0 + 1) + (2 + 3).
    {
      const bool odd = quad & 1, high = quad & 2;
      float pair[2][8];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          const float give = odd ? acc[2 * t][q] : acc[2 * t + 1][q];
          const float keep = odd ? acc[2 * t + 1][q] : acc[2 * t][q];
          pair[t][q] = keep + __shfl_xor_sync(0xffffffffu, give, 4);
        }
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float give = high ? pair[0][q] : pair[1][q];
        const float keep = high ? pair[1][q] : pair[0][q];
        acc[0][q] = keep + __shfl_xor_sync(0xffffffffu, give, 8);
      }
    }
    h2560_store_mma_f2(down_sum + ((p + slot) % NG) * 512, 64, even, even | 2,
                       (warp & 1) * 32 + quad * 8 + (lane & 2), acc[0]);
    crew_sync<kBack, kBackWarps>();
    if (tid < 128 && g * 8 + (tid >> 4) < rows) {
      const auto* q = reinterpret_cast<const float4*>(down_sum) + tid;
      float4 t = make_float4(q[0].x + q[256].x, q[0].y + q[256].y,
                             q[0].z + q[256].z, q[0].w + q[256].w);
      if constexpr (NG == 5) {
        t = make_float4(t.x + q[512].x, t.y + q[512].y, t.z + q[512].z,
                        t.w + q[512].w);
      }
      const size_t at =
          static_cast<size_t>(g * 8 + (tid >> 4)) * kSums + p * 16 + (tid & 15);
      hcx_st_cg_f4(
          reinterpret_cast<float4*>(a.sums) + at * 16 + l16,
          make_float4(t.x + (q[128].x + q[384].x), t.y + (q[128].y + q[384].y),
                      t.z + (q[128].z + q[384].z),
                      t.w + (q[128].w + q[384].w)));
    }
    if (g + 1 < groups) crew_sync<kBack, kBackWarps>();
  }
  grid_sync<kBack, kBackWarps>(a.bar, base + 2u * kBlocks, tid);

  // 4. Sums over all blocks: SiLU(x / 4) of the LoRA values, the inject logits.
  // On the way, weights of the up projection the front crew has no room for:
  // one group of 8 columns, half of L.
  const int left_group = 2 * kFrontWarps + (warp >> 1), side = warp & 1;
  uint4 u[kVecs / 2];
  {
    const int all = rows * kSums;
    const int from = block * all / kBlocks, to = (block + 1) * all / kBlocks;
    bool load = kLeft > 0 && warp < 2 * kLeft;
    for (int x0 = from + 2 * warp; x0 < to || load; x0 += 6 * kBackWarps) {
      float4 s3[3];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int x = x0 + d * 2 * kBackWarps;
        if (x < to) {
          const int e = min(x + (lane >> 4), to - 1);
          s3[d] = ld_cg_f4(a.sums +
                           (static_cast<size_t>(e) * 16 + (lane & 15)) * 4);
        }
      }
      if constexpr (kLeft > 0) {
        if (load) {
          const __half* const weights = up_weights(left_group) + side * (L / 2);
#pragma unroll
          for (int q = 0; q < kVecs / 2; ++q) {
            u[q] = hcx_ldcsv(reinterpret_cast<const uint4*>(weights + 32 * q));
          }
        }
      }
      load = false;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int x = x0 + d * 2 * kBackWarps;
        if (x >= to) break;
        const int e = min(x + (lane >> 4), to - 1);
        const int r = e / kSums, n = e - r * kSums;
        float4 s = s3[d];
#pragma unroll
        for (int q = 8; q > 0; q >>= 1) {
          s.x += __shfl_xor_sync(0xffffffffu, s.x, q);
          s.y += __shfl_xor_sync(0xffffffffu, s.y, q);
          s.z += __shfl_xor_sync(0xffffffffu, s.z, q);
          s.w += __shfl_xor_sync(0xffffffffu, s.w, q);
        }
        if ((lane & 15) == 0) {
          const bool is_lora = n < L / 4;
          const auto act = [&](float v) {
            const float y = v * 0.25f;
            return is_lora ? y * hcx_sigm(y) : v;
          };
          __half2 o[2] = {__floats2half2_rn(act(s.x), act(s.y)),
                          __floats2half2_rn(act(s.z), act(s.w))};
          __half* const dst = is_lora
                                  ? a.lora + static_cast<size_t>(r) * L + n * 4
                                  : a.inj + r * 4;
          hcx_st_cg_u2(reinterpret_cast<uint2*>(dst),
                       *reinterpret_cast<uint2*>(o));
        }
      }
    }
  }
  grid_sync<kBack, kBackWarps>(a.bar, base + 3u * kBlocks, tid);

  // 5. The up projection, gates, mix, and the finished rows to all ranks.
  for (int e = tid; e < groups * 8 * (L / 8); e += 32 * kBackWarps) {
    const int r = e / (L / 8), k = e - r * (L / 8);
    lora[((r >> 3) * (L / 8) + k) * 8 + (r & 7)] =
        r < rows ? ld_cg_u4(a.lora + static_cast<size_t>(r) * L + k * 8)
                 : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();  // the front crew can multiply
  const int64_t out = ((ag_round - 1u) & 1u) * a.bank_elems +
                      static_cast<int64_t>(a.rank * a.stride) * H + 32 * block;
#pragma unroll 1
  for (int g = 0; g < groups; ++g) {
    if constexpr (kLeft > 0) {
      if (warp < 2 * kLeft) {
        float c[8] = {};
        const uint4* x =
            lora + (g * (L / 8) + side * (L / 16) + quad) * 8 + row8;
#pragma unroll
        for (int q = 0; q < kVecs / 2; ++q) {
          const uint4 v = x[q * 32];
          hcx_mma(c, v.x, v.y, u[q].x, u[q].y);
          hcx_mma(c, v.z, v.w, u[q].z, u[q].w);
        }
        if (side) {
          h2560_store_mma_f2(up_sum + 4096 + quad * 256, 32, even, even | 2,
                             left_group * 8 - 96 + (lane & 2), c);
        } else {
          h2560_store_mma_f2(up_sum + quad * 1024, 128, even, even | 2,
                             left_group * 8 + (lane & 2), c);
        }
      }
    }
    __syncthreads();
    if (warp < 8 && g * 8 + warp < rows) {
      float mixed = 0.0f;
      const auto* own = reinterpret_cast<const __half*>(normed + g * 128 +
                                                        (lane >> 3) * 8 + warp);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float* q = up_sum + warp * 128 + b * 32 + lane;
        float s = (q[0] + q[1024]) + (q[2048] + q[3072]);
        if constexpr (kLeft > 0) {
          if (b == 3) {
            const float* o = up_sum + 4096 + warp * 32 + lane;
            s += (o[0] + o[256]) + (o[512] + o[768]);
          }
        }
        mixed = fmaf(hcx_sigm(__half2float(__float2half_rn(s))),
                     __half2float(own[b * 256 + (lane & 7)]), mixed);
      }
      mixed_row[warp * 32 + lane] = __float2half_rn(mixed * 0.25f);
    }
    __syncthreads();
    const int row = g * 8 + (lane >> 2);
    if (warp < 4 && row < rows) {
      auto* dst = reinterpret_cast<__half*>(hc_peer_sel(a.ag, warp)) + out +
                  static_cast<size_t>(row) * H + 8 * (lane & 3);
      hcx_st_cg4(reinterpret_cast<uint4*>(dst),
                 reinterpret_cast<const uint4*>(mixed_row)[lane]);
    }
    if (g + 1 < groups) __syncthreads();
  }

  // The last block to get here tells the other ranks and waits for them.
  crew_sync<kBack, kBackWarps>();
  if (tid >= 4) return;
  int last = 0;
  if (tid == 0) last = arrive_sys(a.bar) == base + 4u * kBlocks;
  if (__shfl_sync(0xfu, last, 0) == 0) return;
  if (tid == 0) {
    a.bar[1] = base + 4u * kBlocks;
    *a.ag_ep = ag_round;
  }
  __syncwarp(0xfu);
  st_release_sys(
      reinterpret_cast<uint32_t*>(hc_peer_sel(a.ag_sync, tid)) + a.rank,
      ag_round);
  wait_ranks(hc_peer_sel(a.ag_sync, a.rank), ag_round, tid);
}

size_t shared_bytes(int hidden, int rows) {
  const size_t groups = (rows + 7) / 8, tiles = hidden / 512, lora = hidden / 8;
  const size_t first = tiles * groups * 2048 + groups * 128 +
                       (groups * 8 * tiles + 3) / 4 * 16 + tiles * 2048;
  const size_t second = groups * 2048 + groups * lora * 16 + 5120 * 4 + 512;
  return first > second ? first : second;
}

constexpr size_t lora_bytes(int hidden) {
  return static_cast<size_t>(kMaxRows) * (hidden / 8) * sizeof(__half);
}
constexpr size_t kSquareBytes = size_t{kMaxRows} * 16 * sizeof(float4);
constexpr size_t sums_bytes(int hidden) {
  return static_cast<size_t>(kMaxRows) * (hidden / 32 + 1) * 16 *
         sizeof(float4);
}

HcPeerPtrs4 ptrs4(const uintptr_t (&p)[4]) { return {p[0], p[1], p[2], p[3]}; }

}  // namespace

namespace onecat {
namespace sm70 {

void hc_peer_exchange_init() {
  // The limit belongs to the device, not to the process.
  cudaFuncSetAttribute(hc_peer_exchange_kernel<2048, 256>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  cudaFuncSetAttribute(hc_peer_exchange_kernel<2560, 320>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
}

}  // namespace sm70
}  // namespace onecat

extern "C" {

size_t onecat_hc_prefill_peer_exchange_workspace_bytes(int32_t hidden_size) {
  if (hidden_size != 2048 && hidden_size != 2560) return 0;
  return lora_bytes(hidden_size) + kSquareBytes + sums_bytes(hidden_size);
}

OnecatStatus onecat_hc_prefill_peer_exchange(
    OnecatHcPeerPool pool, const OnecatHcPeerExchangeDesc* desc,
    void** out_ag_ptr, OnecatStream stream) {
  const char* const kName = "onecat_hc_prefill_peer_exchange";
  if (pool == nullptr || desc == nullptr || out_ag_ptr == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_exchange: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The blocks wait for each other, so each needs an SM of its own. The cards
  // of all ranks count, so that none waits for one that has been turned away.
  const int32_t blocks = pool->hidden_size == 2048 ? 64 : 80;
  int32_t sms = 0;
  if (const OnecatStatus st = onecat::comm::query_onecat_stream_sm_count(
          pool->device_id, stream, &sms);
      st != ONECAT_OK) {
    return st;
  }
  if (std::min(sms, pool->least_sms) < blocks) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_exchange: the stream has too few SMs");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->valid_rows == 0) return ONECAT_OK;
  if (desc->x_hyper == nullptr || desc->inj_logits == nullptr ||
      desc->norm_w == nullptr || desc->w_down == nullptr ||
      desc->w_up == nullptr || desc->w_inj == nullptr ||
      desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_exchange: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t H = pool->hidden_size, stride = desc->stride_rows;
  const int32_t rows = desc->local_rows;
  // The first two hold on all ranks or on none, so that none waits for one that
  // has been turned away.
  if (stride < 1 || stride > kMaxRows || desc->valid_rows <= 3 * stride ||
      desc->valid_rows > 4 * stride) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_exchange: 1 to 64 rows on every rank");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (4 * stride > pool->max_rows || rows < 1 || rows > stride ||
      desc->workspace_bytes <
          onecat_hc_prefill_peer_exchange_workspace_bytes(H)) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_exchange: rows or workspace");
    return ONECAT_ERR_INVALID_ARG;
  }
  const uintptr_t all = reinterpret_cast<uintptr_t>(desc->x_hyper) |
                        reinterpret_cast<uintptr_t>(desc->norm_w) |
                        reinterpret_cast<uintptr_t>(desc->w_down) |
                        reinterpret_cast<uintptr_t>(desc->w_up) |
                        reinterpret_cast<uintptr_t>(desc->w_inj) |
                        reinterpret_cast<uintptr_t>(desc->workspace);
  if ((all & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(desc->inj_logits) & 7u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_exchange: 16B alignment required");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(pool->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, kName);
  }
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);

  if (desc->partial != nullptr) {
    auto* slot = reinterpret_cast<__half*>(pool->rs_ptrs[pool->rank]) +
                 static_cast<int64_t>(pool->rs_epoch & 1u) * pool->bank_elems;
    const cudaError_t err = cudaMemcpyAsync(
        slot, desc->partial,
        static_cast<size_t>(desc->valid_rows) * H * sizeof(__half),
        cudaMemcpyDeviceToDevice, cs);
    if (err != cudaSuccess) return onecat::detail::check_cuda(err, kName);
  }

  auto* const work = static_cast<char*>(desc->workspace);
  ExchangeArgs a{};
  a.rs = ptrs4(pool->rs_ptrs);
  a.ag = ptrs4(pool->ag_ptrs);
  a.rs_sync = ptrs4(pool->rs_sync_ptrs);
  a.ag_sync = ptrs4(pool->ag_sync_ptrs);
  a.rs_ep = pool->rs_ep_ptr;
  a.ag_ep = pool->ag_ep_ptr;
  a.bar = pool->bar_ptr;
  a.bank_elems = pool->bank_elems;
  a.norm_w = static_cast<const __half*>(desc->norm_w);
  a.w_down = static_cast<const __half*>(desc->w_down);
  a.w_up = static_cast<const __half*>(desc->w_up);
  a.w_inj = static_cast<const __half*>(desc->w_inj);
  a.hyper = static_cast<__half*>(desc->x_hyper);
  a.inj = static_cast<__half*>(desc->inj_logits);
  a.lora = reinterpret_cast<__half*>(work);
  a.sq = reinterpret_cast<float*>(work + lora_bytes(H));
  a.sums = reinterpret_cast<float*>(work + lora_bytes(H) + kSquareBytes);
  a.eps = desc->eps;
  a.per_branch = desc->per_branch_weight;
  a.rank = pool->rank;
  a.stride = stride;
  a.rows = rows;
  const size_t smem = shared_bytes(H, rows);
  if (H == 2048) {
    hc_peer_exchange_kernel<2048, 256><<<blocks, 512, smem, cs>>>(a);
  } else {
    hc_peer_exchange_kernel<2560, 320><<<blocks, 512, smem, cs>>>(a);
  }
  auto* bank = reinterpret_cast<__half*>(pool->ag_ptrs[pool->rank]);
  *out_ag_ptr =
      bank + static_cast<int64_t>(pool->ag_epoch & 1u) * pool->bank_elems;
  pool->rs_epoch += 1u;
  pool->ag_epoch += 1u;
  return onecat::detail::check_cuda(cudaGetLastError(), kName);
}

}  // extern "C"

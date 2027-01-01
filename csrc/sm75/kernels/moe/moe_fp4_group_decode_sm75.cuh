// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) grouped NVFP4 MoE for a few tokens per expert (decode,
// verify, small batches), QPN2 weights. Included by moe_fp4_sm75.cu.
//
// The grouped forward runs them with the FP8 raster of the block scales or with
// the six-bit planes (`S6`), the skinny entries with the raster only.
//
// The selections are grouped by expert, so the weights of an expert are read
// once for all its tokens. The weights are the A operand of mma.m16n8k8 and the
// tokens the B operand ("swapped" GEMM): a single token costs one n8 block.
//   plan : one CTA, experts in increasing id, their selections in `perm`.
//   W13  : CTA = one gate/up tile pair (32 intermediate columns) of one expert;
//          the warps are interleaved K slices, their partial sums meet in
//          shared memory, then the gated activation is applied.
//   W2   : CTA = four 32-column output tiles of one expert, one warp each, full
//          K; the rows of the slots are summed by a reduction launch.
#pragma once

#include "kernels/moe/moe_group_decode_sm75_grid.h"
#include "kernels/moe/moe_qpn2_mma_sm75.cuh"

namespace {
namespace group_decode {

using onecat::sm75::mma_m16n8k8_f16_f32;
using onecat::sm75::moe_detail::WeightFrag;
using onecat::sm75::moe_detail::Qpn2Src;
using onecat::sm75::moe_detail::WeightArgs;
using namespace onecat::sm75::moe_detail;

// Codes and scales of one weight tile: the one place that names the weight
// source of these kernels (another scale format is another source type).
// `kStride`: the step of the group walk of a warp.
template <bool S6, int kStride>
using DecodeSrc = std::conditional_t<S6, Qpn2PlaneSrc<kStride>, Qpn2Src>;

constexpr int kColBlocks = 2;  // m16 blocks per 32-column weight tile
constexpr int kTokens = kDecodeTokensPerBlock;
constexpr int kW2Warps = 4;    // 32-column tiles per CTA
constexpr int kW2TileStride = 40;  // halves per staged row (16-byte aligned)
constexpr int kW2Ring = 4;         // weight groups in flight per W2 warp
constexpr int kPlanThreads = 256;
constexpr int kPlanExpertsPerThread = 2;

// The kernels load and store some buffers in wider units than their elements.
inline bool aligned_to(const void* p, uintptr_t bytes) {
  return reinterpret_cast<uintptr_t>(p) % bytes == 0;
}

// Accumulators of one warp: [weight stream][m16 block][c0..c3].
template <int kStreams>
using Acc = float[kStreams][kColBlocks][4];

__device__ __forceinline__ int acc_col(int m, int i, int lane) {
  return m * 16 + (lane >> 2) + ((i >> 1) << 3);
}
__device__ __forceinline__ int acc_token(int i, int lane) {
  return (lane & 3) * 2 + (i & 1);
}

// Weights stream through a register ring of `kRing` k16 groups per warp, each
// entry with the activation words of its group. A warp covers every kSplit-th
// group; the caller adds the kSplit partial sums. `x_row` is the activation row
// of token lane >> 2 (padding repeats a row). Loads of the steps behind the
// last one are clamped, so no load leaves its row.
template <int kSplit, int kRing, bool kRefillFirst, int kStreams, class Src>
__device__ __forceinline__ void mainloop(Src (&src)[kStreams],
                                         const half* x_row, int K,
                                         int first_group, int lane,
                                         Acc<kStreams>& acc) {
  const int n_groups = K >> 4;
  const int k_pair = (lane & 3) * 2;
  const int steps = (n_groups - first_group + kSplit - 1) / kSplit;
  const int last_group = steps > 0 ? first_group + (steps - 1) * kSplit : 0;

  struct Entry {
    decltype(src[0].load_streaming(0)) q[kStreams];
    uint32_t x[2];
  };
  auto load_entry = [&](int step) {
    const int group = min(first_group + step * kSplit, last_group);
    Entry e;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) e.q[s] = src[s].load_streaming(group);
    const half* p = x_row + group * 16 + k_pair;
    e.x[0] = __ldg(reinterpret_cast<const uint32_t*>(p));
    e.x[1] = __ldg(reinterpret_cast<const uint32_t*>(p + 8));
    return e;
  };
  auto compute = [&](const Entry& cur) {
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      WeightFrag w;
      src[s].dequant(cur.q[s], lane, w);
#pragma unroll
      for (int m = 0; m < kColBlocks; ++m) {
        mma_m16n8k8_f16_f32(acc[s][m][0], acc[s][m][1], acc[s][m][2],
                            acc[s][m][3], w.v[2 * m][0], w.v[2 * m + 1][0],
                            cur.x[0]);
        mma_m16n8k8_f16_f32(acc[s][m][0], acc[s][m][1], acc[s][m][2],
                            acc[s][m][3], w.v[2 * m][1], w.v[2 * m + 1][1],
                            cur.x[1]);
      }
    }
  };

#pragma unroll
  for (int s = 0; s < kStreams; ++s) src[s].open_walk();
  Entry ring[kRing];
#pragma unroll
  for (int j = 0; j < kRing; ++j) ring[j] = load_entry(j);
#pragma unroll
  for (int s = 0; s < kStreams; ++s) src[s].begin_walk(lane);

  int step = 0;
  for (; step + kRing <= steps; step += kRing) {
#pragma unroll
    for (int j = 0; j < kRing; ++j) {
      if constexpr (kRefillFirst) {
        const Entry cur = ring[j];
        ring[j] = load_entry(step + j + kRing);
        compute(cur);
      } else {
        compute(ring[j]);
        if (step + j + kRing < steps) ring[j] = load_entry(step + j + kRing);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kRing; ++j) {
    if (step + j < steps) compute(ring[j]);
  }
}

// Route plan of `S` selections: the experts that occur become groups in
// increasing expert id (`gids`, `goff` = first position of the group in
// `perm`); `perm` lists the selections group by group. Ids outside [0, E) are
// dropped.
__global__ __launch_bounds__(kPlanThreads, 2) void plan_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int S, int E, int max_groups) {
  __shared__ int s_warp_groups[kPlanThreads / 32];
  __shared__ int s_warp_selections[kPlanThreads / 32];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int e = tid; e < E; e += kPlanThreads) counts[e] = 0;
  __syncthreads();
  for (int i = tid; i < S; i += kPlanThreads) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
  }
  __syncthreads();

  int group_base = 0;      // groups in the experts of earlier passes
  int selection_base = 0;  // selections in the experts of earlier passes
  for (int pass = 0; pass < E; pass += kPlanThreads * kPlanExpertsPerThread) {
    const int e0 = pass + tid * kPlanExpertsPerThread;
    int count[kPlanExpertsPerThread];
    int groups_here = 0, selections_here = 0;
#pragma unroll
    for (int j = 0; j < kPlanExpertsPerThread; ++j) {
      count[j] = (e0 + j < E) ? counts[e0 + j] : 0;
      groups_here += count[j] > 0;
      selections_here += count[j];
    }
    int groups_scan = groups_here;
    int selections_scan = selections_here;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int g_up = __shfl_up_sync(0xFFFFFFFFu, groups_scan, offset);
      const int s_up = __shfl_up_sync(0xFFFFFFFFu, selections_scan, offset);
      if (lane >= offset) {
        groups_scan += g_up;
        selections_scan += s_up;
      }
    }
    if (lane == 31) {
      s_warp_groups[warp] = groups_scan;
      s_warp_selections[warp] = selections_scan;
    }
    __syncthreads();
    int groups_before = group_base, selections_before = selection_base;
    int pass_groups = 0, pass_selections = 0;
#pragma unroll
    for (int w = 0; w < kPlanThreads / 32; ++w) {
      if (w < warp) {
        groups_before += s_warp_groups[w];
        selections_before += s_warp_selections[w];
      }
      pass_groups += s_warp_groups[w];
      pass_selections += s_warp_selections[w];
    }
    groups_before += groups_scan - groups_here;
    selections_before += selections_scan - selections_here;
#pragma unroll
    for (int j = 0; j < kPlanExpertsPerThread; ++j) {
      if (e0 + j >= E) break;
      if (count[j] > 0) {
        gids[groups_before] = e0 + j;
        goff[groups_before] = selections_before;
        counts[e0 + j] = selections_before;
        ++groups_before;
        selections_before += count[j];
      } else {
        counts[e0 + j] = -1;
      }
    }
    group_base += pass_groups;
    selection_base += pass_selections;
    __syncthreads();  // the warp sums are rewritten by the next pass
  }
  // Groups that do not exist end at the total.
  for (int g = group_base + tid; g <= max_groups; g += kPlanThreads) {
    goff[g] = selection_base;
    if (g < max_groups) gids[g] = 0;
  }
  __syncthreads();
  for (int i = tid; i < S; i += kPlanThreads) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E && counts[e] >= 0) perm[atomicAdd(counts + e, 1)] = i;
  }
}

// Activation row of the token the lane reads: token lane >> 2 of the block,
// padding repeats the last one.
__device__ __forceinline__ const half* row_pointer(const half* base,
                                                   const int* slots, int rows,
                                                   int row_stride,
                                                   int slot_divisor, int lane) {
  const int token = min(lane >> 2, rows - 1);
  return base + static_cast<size_t>(__ldg(slots + token) / slot_divisor) *
                    row_stride;
}

struct W13Args {
  WeightArgs weights;
  const half* x;
  half* inter_slots;
  const int* perm;
  const int* gids;
  const int* goff;
  const float* gscales;
  float gscale_host;
  float swiglu_limit;
  OnecatMoeActivation act;
  int half_tiles;
  int hidden;
  int top_k;
  int groups;
};

// K slices per tile pair, weight groups in flight per warp and the refill order
// of a W13 instance.
template <int kCtasPerSm>
struct W13Shape {
  static constexpr int kSplit = 4;
  static constexpr int kRing = 3;
  static constexpr bool kRefillFirst = true;
};
template <>
struct W13Shape<kDecodeW13CtasPerSmWide> {
  static constexpr int kSplit = 8;
  static constexpr int kRing = 2;
  static constexpr bool kRefillFirst = false;
};

template <int kCtasPerSm, bool S6>
__global__ __launch_bounds__(W13Shape<kCtasPerSm>::kSplit * 32, kCtasPerSm) void
w13_kernel(W13Args a, int items_per_cta) {
  using Shape = W13Shape<kCtasPerSm>;
  constexpr int kSplit = Shape::kSplit;
  using Src = DecodeSrc<S6, kSplit>;
  __shared__ float red[kSplit][2][32][9];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int k_slice = tid >> 5;
  const int tile = blockIdx.x;
  const int inter = a.half_tiles * 32;

  for (int item = 0; item < items_per_cta; ++item) {
    const int group = blockIdx.y + item * gridDim.y;
    if (group >= a.groups) return;
    const int begin = __ldg(a.goff + group);
    const int count = __ldg(a.goff + group + 1) - begin;
    if (count <= 0) continue;
    const int expert = __ldg(a.gids + group);

    Src src[2] = {
        Src(a.weights, expert, 2 * a.half_tiles, tile, a.hidden, lane),
        Src(a.weights, expert, 2 * a.half_tiles, a.half_tiles + tile, a.hidden,
            lane)};
    for (int base = 0; base < count; base += kTokens) {
      const int rows = min(kTokens, count - base);
      const int* slots = a.perm + begin + base;
      Acc<2> acc = {};
      mainloop<kSplit, Shape::kRing, Shape::kRefillFirst>(
          src, row_pointer(a.x, slots, rows, a.hidden, a.top_k, lane), a.hidden,
          k_slice, lane, acc);
      const float scale =
          ((a.gscales != nullptr) ? __ldg(a.gscales + expert) : a.gscale_host) *
          128.0f;

      __syncthreads();  // red of the previous block has been consumed
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int m = 0; m < kColBlocks; ++m) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            red[k_slice][s][acc_col(m, i, lane)][acc_token(i, lane)] =
                acc[s][m][i];
          }
        }
      }
      __syncthreads();

      for (int p = tid; p < rows * 16; p += blockDim.x) {
        const int token = p >> 4;
        const int col = (p & 15) * 2;
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
        for (int s = 0; s < kSplit; ++s) {
          g0 += red[s][0][col][token];
          g1 += red[s][0][col + 1][token];
          u0 += red[s][1][col][token];
          u1 += red[s][1][col + 1][token];
        }
        *reinterpret_cast<half2*>(
            a.inter_slots +
            static_cast<size_t>(__ldg(slots + token)) * inter + tile * 32 +
            col) =
            __floats2half2_rn(
                apply_gated_act(g0 * scale, u0 * scale, a.swiglu_limit, a.act),
                apply_gated_act(g1 * scale, u1 * scale, a.swiglu_limit,
                                a.act));
      }
    }
  }
}

// What turns the per-slot W2 rows into the output of the call.
struct ReduceArgs {
  const half* ws_y;  // [slots, hidden]
  const int32_t* expert_ids;
  const float* expert_weights;
  const float* per_expert_scale;  // null: 1
  const half* shared_out;         // null: none
  const half* shared_gate_logits;  // null: ungated
  half* out;
  int tokens;
  int top_k;
  int hidden;
  int experts;
};

// out[token][col .. col + 7] = sum over k of weight * ws_y[slot] + gate * shared.
__device__ __forceinline__ void reduce_eight(const ReduceArgs& r, int token,
                                             int col) {
  const int slot = token * r.top_k;
  float acc[8] = {};
  for (int k = 0; k < r.top_k; ++k) {
    const int e = __ldg(r.expert_ids + slot + k);
    // The plan has dropped this selection, so nobody wrote its row.
    if (e < 0 || e >= r.experts) continue;
    // L2, not L1: other CTAs wrote these rows.
    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(
        r.ws_y + static_cast<size_t>(slot + k) * r.hidden + col));
    float weight = __ldg(r.expert_weights + slot + k);
    if (r.per_expert_scale != nullptr) weight *= __ldg(r.per_expert_scale + e);
    const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h[j]);
      acc[2 * j] = fmaf(f.x, weight, acc[2 * j]);
      acc[2 * j + 1] = fmaf(f.y, weight, acc[2 * j + 1]);
    }
  }
  if (r.shared_out != nullptr) {
    float gate = 1.0f;
    if (r.shared_gate_logits != nullptr) {
      gate = 1.0f / (1.0f + __expf(-__half2float(
                                __ldg(r.shared_gate_logits + token))));
    }
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(
        r.shared_out + static_cast<size_t>(token) * r.hidden + col));
    const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h[j]);
      acc[2 * j] = fmaf(f.x, gate, acc[2 * j]);
      acc[2 * j + 1] = fmaf(f.y, gate, acc[2 * j + 1]);
    }
  }
  uint4 result;
  half2* h = reinterpret_cast<half2*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    h[j] = __floats2half2_rn(acc[2 * j], acc[2 * j + 1]);
  }
  *reinterpret_cast<uint4*>(r.out + static_cast<size_t>(token) * r.hidden +
                            col) = result;
}

__global__ __launch_bounds__(128) void reduce_kernel(ReduceArgs r) {
  const int per_token = r.hidden >> 3;
  const size_t total = static_cast<size_t>(r.tokens) * per_token;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    reduce_eight(r, static_cast<int>(i / per_token),
                 static_cast<int>(i % per_token) * 8);
  }
}

struct W2Args {
  WeightArgs weights;
  const half* inter_slots;
  half* ws_y;
  const int* perm;
  const int* gids;
  const int* goff;
  const float* gscales;
  float gscale_host;
  int inter;
  int groups;
};

// Output tile `tile` of expert group `group`.
template <bool S6>
__device__ __forceinline__ void w2_group(
    half (&staged)[kW2Warps][kTokens][kW2TileStride], const W2Args& a,
    int hidden, int group, int tile) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int begin = __ldg(a.goff + group);
  const int count = __ldg(a.goff + group + 1) - begin;
  if (count <= 0) return;
  const int expert = __ldg(a.gids + group);

  using Src = DecodeSrc<S6, 1>;
  Src src[1] = {Src(a.weights, expert, hidden >> 5, tile, a.inter, lane)};
  const float scale =
      ((a.gscales != nullptr) ? __ldg(a.gscales + expert) : a.gscale_host) *
      128.0f;

  for (int base = 0; base < count; base += kTokens) {
    const int rows = min(kTokens, count - base);
    const int* slot_of = a.perm + begin + base;
    Acc<1> acc = {};
    mainloop<1, kW2Ring, false>(
        src, row_pointer(a.inter_slots, slot_of, rows, a.inter, 1, lane),
        a.inter, 0, lane, acc);

    __syncwarp();  // staged tile of the previous chunk has been copied out
#pragma unroll
    for (int m = 0; m < kColBlocks; ++m) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        staged[warp][acc_token(i, lane)][acc_col(m, i, lane)] =
            __float2half_rn(acc[0][m][i] * scale);
      }
    }
    __syncwarp();
    for (int c = lane; c < rows * 4; c += 32) {
      const int token = c >> 2;
      const int chunk = c & 3;
      *reinterpret_cast<uint4*>(
          a.ws_y + static_cast<size_t>(__ldg(slot_of + token)) * hidden +
          tile * 32 + chunk * 8) =
          *reinterpret_cast<const uint4*>(&staged[warp][token][chunk * 8]);
    }
  }
}

template <bool S6>
__global__ __launch_bounds__(kW2Warps * 32, kDecodeW2CtasPerSm) void w2_kernel(
    W2Args a, int hidden, int items_per_cta) {
  __shared__ __align__(16) half staged[kW2Warps][kTokens][kW2TileStride];
  const int tile = blockIdx.x * kW2Warps + (threadIdx.x >> 5);
  if (tile >= (hidden >> 5)) return;
  for (int item = 0; item < items_per_cta; ++item) {
    const int group = blockIdx.y + item * gridDim.y;
    if (group >= a.groups) break;
    w2_group<S6>(staged, a, hidden, group, tile);
  }
}

template <int kCtasPerSm, bool S6>
OnecatStatus launch_w13(const W13Args& a, int items_per_cta,
                        cudaStream_t stream) {
  const dim3 grid(a.half_tiles, decode_grid_rows(a.groups, items_per_cta));
  w13_kernel<kCtasPerSm, S6>
      <<<grid, W13Shape<kCtasPerSm>::kSplit * 32, 0, stream>>>(a, items_per_cta);
  return check_kernel_launch("moe_nvfp4_group_decode_w13_sm75");
}

constexpr size_t align256_bytes(size_t bytes) {
  return (bytes + 255u) & ~size_t{255};
}

template <bool S6>
OnecatStatus launch_w2(const W2Args& a, const GroupDecodeDims& g, int sm_count,
                       cudaStream_t stream) {
  const int strip_ctas = ceil_div(g.hidden >> 5, kW2Warps);
  const GroupDecodeLaunch l = decode_w2_launch(g, strip_ctas, sm_count);
  w2_kernel<S6><<<dim3(strip_ctas, decode_grid_rows(g.groups, l.items_per_cta)),
              kW2Warps * 32, 0, stream>>>(a, g.hidden, l.items_per_cta);
  return check_kernel_launch("moe_nvfp4_group_decode_w2_sm75");
}

// The W13 instance that `decode_w13_launch` picks for the raster.
inline OnecatStatus launch_w13_raster(const W13Args& a,
                                      const GroupDecodeDims& g, int sm_count,
                                      cudaStream_t stream) {
  const GroupDecodeLaunch l = decode_w13_launch(g, sm_count);
  return l.ctas_per_sm == kDecodeW13CtasPerSm
             ? launch_w13<kDecodeW13CtasPerSm, false>(a, l.items_per_cta,
                                                      stream)
             : launch_w13<kDecodeW13CtasPerSmWide, false>(a, l.items_per_cta,
                                                          stream);
}

// W13 and W2 over a plan: `inter` = [slots, intermediate], `ys` = [slots,
// hidden].
template <bool S6>
OnecatStatus launch_experts(const W13Args& a13, const W2Args& a2,
                            const GroupDecodeDims& g, int sm_count,
                            cudaStream_t stream) {
  OnecatStatus st = ONECAT_OK;
  if constexpr (S6) {
    // Planes come with the grouped forward only, whose calls are at most one
    // token block: the items are equal and take the four-slice instance. The
    // eight-slice one does not see every quad of a chunk.
    static_assert(kDecodeMaxTokens <= kDecodeTokensPerBlock);
    st = launch_w13<kDecodeW13CtasPerSm, true>(
        a13, decode_w13_launch(g, sm_count).items_per_cta, stream);
  } else {
    st = launch_w13_raster(a13, g, sm_count, stream);
  }
  if (st != ONECAT_OK) return st;

  return launch_w2<S6>(a2, g, sm_count, stream);
}

// Scratch of a grouped forward: [counts | perm | gids | goff][intermediate rows
// of the slots][W2 rows of the slots].
struct Workspace {
  size_t perm, gids, goff, inter, ys, bytes;
};

inline Workspace workspace_layout(const GroupDecodeDims& g, int experts) {
  const size_t slots = static_cast<size_t>(g.tokens) * g.top_k;
  Workspace w{};
  w.perm = align256_bytes(experts * sizeof(int32_t));
  w.gids = w.perm + align256_bytes(slots * sizeof(int32_t));
  w.goff = w.gids + align256_bytes(g.groups * sizeof(int32_t));
  w.inter = w.goff + align256_bytes((g.groups + 1) * sizeof(int32_t));
  w.ys = w.inter + align256_bytes(slots * g.inter * sizeof(half));
  w.bytes = w.ys + align256_bytes(slots * g.hidden * sizeof(half));
  return w;
}

inline OnecatStatus grouped_forward(const OnecatMoeNvfp4GroupedDesc& d,
                                    const GroupDecodeDims& g,
                                    const Workspace& w, int sm_count,
                                    cudaStream_t stream) {
  uint8_t* const ws = static_cast<uint8_t*>(d.workspace);
  auto* counts = reinterpret_cast<int32_t*>(ws);
  auto* perm = reinterpret_cast<int32_t*>(ws + w.perm);
  auto* gids = reinterpret_cast<int32_t*>(ws + w.gids);
  auto* goff = reinterpret_cast<int32_t*>(ws + w.goff);
  auto* inter = reinterpret_cast<half*>(ws + w.inter);
  auto* ys = reinterpret_cast<half*>(ws + w.ys);

  plan_kernel<<<1, kPlanThreads, 0, stream>>>(
      d.expert_ids, counts, perm, gids, goff, g.tokens * g.top_k,
      d.num_experts, g.groups);
  OnecatStatus st = check_kernel_launch("moe_nvfp4_group_decode_plan_sm75");
  if (st != ONECAT_OK) return st;

  const W13Args a13{{static_cast<const uint8_t*>(d.w13_codes),
                     static_cast<const uint8_t*>(d.w13_scales)},
                    static_cast<const half*>(d.hidden_states),
                    inter,
                    perm,
                    gids,
                    goff,
                    d.w13_gscales,
                    d.w13_global_scale_host,
                    d.swiglu_limit,
                    d.activation,
                    g.inter >> 5,
                    g.hidden,
                    g.top_k,
                    g.groups};
  const W2Args a2{{static_cast<const uint8_t*>(d.w2_codes),
                   static_cast<const uint8_t*>(d.w2_scales)},
                  inter,
                  ys,
                  perm,
                  gids,
                  goff,
                  d.w2_gscales,
                  d.w2_global_scale_host,
                  g.inter,
                  g.groups};
  with_s6(d.scale_format, [&](auto s6) {
    st = launch_experts<s6()>(a13, a2, g, sm_count, stream);
  });
  if (st != ONECAT_OK) return st;

  const ReduceArgs r{ys,
                     d.expert_ids,
                     d.expert_weights,
                     d.per_expert_scale,
                     static_cast<const half*>(d.shared_out),
                     static_cast<const half*>(d.shared_gate_logits),
                     static_cast<half*>(d.output),
                     g.tokens,
                     g.top_k,
                     g.hidden,
                     d.num_experts};
  const size_t threads = static_cast<size_t>(g.tokens) * (g.hidden >> 3);
  reduce_kernel<<<static_cast<unsigned>(std::min<size_t>(
                      (threads + 127u) / 128u, 65535u)),
                  128, 0, stream>>>(r);
  return check_kernel_launch("moe_nvfp4_group_decode_reduce_sm75");
}

// The skinny entry points run the same two kernels over the plan of their
// caller; W13 and W2 are separate calls.
inline OnecatStatus skinny_w13(const OnecatMoeSkinnyNvfp4W13Desc& d,
                               const GroupDecodeDims& g, int sm_count,
                               cudaStream_t stream) {
  const W13Args a{{static_cast<const uint8_t*>(d.w13_qcodes),
                   static_cast<const uint8_t*>(d.w13_qscales)},
                  static_cast<const half*>(d.x),
                  static_cast<half*>(d.inter_slots),
                  d.perm,
                  d.gids,
                  d.goff,
                  d.w13_gscales,
                  d.w13_global_scale_host,
                  d.swiglu_limit,
                  ONECAT_MOE_ACT_SWIGLU,
                  g.inter >> 5,
                  g.hidden,
                  g.top_k,
                  g.groups};
  return launch_w13_raster(a, g, sm_count, stream);
}

inline OnecatStatus skinny_w2(const OnecatMoeSkinnyNvfp4W2Desc& d,
                              const GroupDecodeDims& g, half* ys, int sm_count,
                              cudaStream_t stream) {
  const W2Args a{{static_cast<const uint8_t*>(d.w2_qcodes),
                  static_cast<const uint8_t*>(d.w2_qscales)},
                 static_cast<const half*>(d.inter_slots),
                 ys,
                 d.perm,
                 d.gids,
                 d.goff,
                 d.w2_gscales,
                 d.w2_global_scale_host,
                 g.inter,
                 g.groups};
  return launch_w2<false>(a, g, sm_count, stream);
}

}  // namespace group_decode
}  // namespace

// SPDX-License-Identifier: Apache-2.0
// Route plan of the skinny NVFP4 MoE: which experts occur among the (token, k) selections, in
// which order the selections of each expert are laid out. One CTA, parallel over the experts;
// shared by skinny_moe_nvfp4_w2.cu and the test that times it against the serial plan.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "skinny_moe_common.cuh"

namespace onecat::sm70::skinny_moe_detail {
namespace {  // internal linkage: the library and the test each hold their copy


// Experts one thread of the plan kernel owns (adjacent ids), so a CTA of 256 threads covers 512
// experts per pass.
constexpr int kPlanExpertsPerThread = 2;
constexpr int kPlanThreads = 256;

// Index the second window of a two-window plan starts at. The first window gets ceil(n / 2) of the
// n groups and n is at most `max_groups`, so both windows fit the capacity for every n. The one
// place of this index: the plan kernel lays the groups out by it and the grouped forward launches
// the two halves by it.
__host__ __device__ constexpr int plan_second_window_begin(int max_groups) {
  return (max_groups + 1) / 2;
}

// How the plan kernel lays the groups out: all of them from index 0 on, or as the two windows of a
// call that runs as two halves. A type of its own, so that a count or an index passed in its place
// does not compile.
enum class PlanLayout { kOneWindow, kTwoWindows };

// Inclusive scan of `v` over the lanes of a warp.
__device__ __forceinline__ int warp_inclusive_scan(int v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int up = __shfl_up_sync(0xFFFFFFFFu, v, offset);
    if (lane >= offset) v += up;
  }
  return v;
}

// The route plan of `S` (token, k) selections: the experts that occur become groups in
// increasing expert id (`gids`, `goff` = first position of the group in `perm`), `counts[e]`
// becomes the cursor the selections of expert e are placed at (-1 for an expert without one),
// and `perm` lists the selections group by group. The ids are counted, then scanned in parallel
// (a group is an expert with at least one selection, its offset the sum of the counts before it);
// `max_groups` = min(S, E) is the capacity of `gids` / `goff`, never exceeded because a group
// holds a selection. The order of the selections inside one group is the order of the atomic
// cursor, as before.
//
// With PlanLayout::kTwoWindows the plan is laid out as two windows that launch independently: the
// first ceil(n / 2) groups at index 0, the rest from index plan_second_window_begin(max_groups) on,
// the empty groups in between (offset = where the second window starts).
// Each window reads its own `gids + start`, `goff + start`; the order of the selections inside a
// group and the summation order of the later stages do not depend on the split.
//
// `kW2Tiles` > 0: the arrival counters of the one-launch W2 that follows in the same call lie directly
// in front of `counts`. Other ops write that workspace, so every call clears them here: next to the
// last writes of the plan, where the stores do not delay the call. As the first or the last thing the
// kernel does they make it measurably slower.
template <int kW2Tiles>
__global__ __launch_bounds__(kPlanThreads, 2) void moe_nvfp4_compact_plan_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int S, int E, int max_groups, PlanLayout layout) {
  static_assert(kW2Tiles <= kPlanThreads);
  __shared__ int s_warp_groups[kPlanThreads / 32];
  __shared__ int s_warp_selections[kPlanThreads / 32];
  __shared__ int s_second_begin;
  const bool two_windows = layout == PlanLayout::kTwoWindows;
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

  // The number of groups decides the windows before the first group is written.
  const int split_at = plan_second_window_begin(max_groups);
  int first_half = max_groups;  // groups of the first window; all of them without a split
  if (two_windows) {
    int groups_of_thread = 0;
    for (int e = tid; e < E; e += kPlanThreads) groups_of_thread += counts[e] > 0;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      groups_of_thread += __shfl_xor_sync(0xFFFFFFFFu, groups_of_thread, offset);
    if (lane == 0) s_warp_groups[warp] = groups_of_thread;
    __syncthreads();
    int groups_total = 0;
#pragma unroll
    for (int w = 0; w < kPlanThreads / 32; ++w) groups_total += s_warp_groups[w];
    first_half = (groups_total + 1) / 2;
    __syncthreads();  // the warp sums are rewritten by the scan below
  }
  // Index of the group of rank `rank` (its position among the groups in expert order).
  const auto window_index = [&](int rank) {
    return rank < first_half ? rank : split_at + rank - first_half;
  };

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
    int groups_scan = warp_inclusive_scan(groups_here);
    int selections_scan = warp_inclusive_scan(selections_here);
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
        const int index = window_index(groups_before);
        gids[index] = e0 + j;
        goff[index] = selections_before;
        if (two_windows && groups_before == first_half) s_second_begin = selections_before;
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
  if constexpr (kW2Tiles > 0) {
    if (tid < kW2Tiles) reinterpret_cast<W2TileCounter*>(counts)[tid - kW2Tiles][0] = 0u;
  }
  // Groups that do not exist: the gap between the windows ends where the second window starts,
  // everything behind the last group ends at the total (the whole plan when nothing is split).
  const int moved = two_windows ? max(0, group_base - first_half) : 0;
  const int second_begin = moved > 0 ? s_second_begin : selection_base;
  for (int g = min(group_base, first_half) + tid; g <= max_groups; g += kPlanThreads) {
    if (moved > 0 && g >= split_at && g < split_at + moved) continue;
    goff[g] = (g <= split_at) ? second_begin : selection_base;
    if (g < max_groups) gids[g] = 0;
  }
  __syncthreads();
  for (int i = tid; i < S; i += kPlanThreads) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E && counts[e] >= 0) perm[atomicAdd(counts + e, 1)] = i;
  }
}


}  // namespace
}  // namespace onecat::sm70::skinny_moe_detail

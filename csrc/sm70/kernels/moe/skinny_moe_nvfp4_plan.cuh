// SPDX-License-Identifier: Apache-2.0
// Route plan of the skinny NVFP4 MoE: which experts occur among the (token, k) selections, in
// which order the selections of each expert are laid out. One CTA, parallel over the experts;
// shared by skinny_moe_nvfp4_w2.cu and the test that times it against the serial plan.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace onecat::sm70::skinny_moe_detail {
namespace {  // internal linkage: the library and the test each hold their copy


// Experts one thread of the plan kernel owns (adjacent ids), so a CTA of 256 threads covers 512
// experts per pass.
constexpr int kPlanExpertsPerThread = 2;
constexpr int kPlanThreads = 256;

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
__global__ __launch_bounds__(kPlanThreads, 2) void moe_nvfp4_compact_plan_kernel(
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


}  // namespace
}  // namespace onecat::sm70::skinny_moe_detail

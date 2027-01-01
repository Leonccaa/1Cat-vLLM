// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Speculative: a tree of drafts from a drafter's candidate
// lattice, its verify rows, and the move of the cached tokens of the way taken.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include <cstdint>
#include <cuda_runtime.h>

#include "kernels/common/core_common.cuh"
#include "onecat/ops_spec_decode.h"

namespace {

constexpr int kTreeMost = 16;             // nodes, the last accepted token too
constexpr float kTaken = -3.402823466e+38f;
constexpr float kUnscored = -1.0e30f;     // a candidate without a score

struct TreeBest {
  float value;
  int32_t key;  // node * 32 + candidate: the smaller one at a tie
};

__device__ __forceinline__ TreeBest tree_better(TreeBest a, TreeBest b) {
  const bool other = b.value > a.value || (b.value == a.value && b.key < a.key);
  return other ? b : a;
}

// One warp a sequence. Every node keeps the log chances of its children, the way
// to it included; the best child of all nodes is the next node.
__global__ __launch_bounds__(32, 8) void spec_tree_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ candidate_ids,
    int32_t* __restrict__ out_ids, uint32_t* __restrict__ out_sees,
    int32_t* __restrict__ out_order, float* __restrict__ out_chance,
    float unscale, int32_t steps, int32_t top_k) {
  __shared__ float s_child[kTreeMost][32];
  __shared__ int32_t s_level[kTreeMost];   // the level of a node's children
  __shared__ int32_t s_token[kTreeMost];
  __shared__ int32_t s_parent[kTreeMost];
  __shared__ int32_t s_first[kTreeMost];   // its likeliest child, 0: none yet
  __shared__ int32_t s_place[kTreeMost];   // its row
  __shared__ uint32_t s_sees[kTreeMost];
  __shared__ float s_way[kTreeMost];

  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  int32_t level = 0;
  int32_t from = 0;  // the candidate that the node is, among its level's
  float way = 0.0f;
  if (lane == 0) {
    s_level[0] = 0;
    s_parent[0] = -1;
    s_first[0] = 0;
  }
  for (int32_t n = 0;; ++n) {
    // The children of node n.
    float child = kTaken;
    if (level < steps && lane < top_k) {
      const int64_t flat = static_cast<int64_t>(b) * steps + level;
      child = __ldg(scores + (flat * top_k + from) * top_k + lane);
      if (!(child > kUnscored)) child = kUnscored;
    }
    if (level < steps) {
      float most = child;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, mask));
      }
      float sum = lane < top_k ? expf((child - most) * unscale) : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
      }
      if (lane < top_k) {
        child = child > kUnscored
                    ? way + (child - most) * unscale - __logf(sum)
                    : kUnscored;
      }
    }
    s_child[n][lane] = child;
    __syncwarp();
    if (n == steps) break;

    TreeBest best{kTaken, 0x7fffffff};
    for (int32_t i = 0; i <= n; ++i) {
      best = tree_better(best, TreeBest{s_child[i][lane], i * 32 + lane});
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      best = tree_better(best,
                         TreeBest{__shfl_xor_sync(0xffffffffu, best.value, mask),
                                  __shfl_xor_sync(0xffffffffu, best.key, mask)});
    }
    const int32_t parent = best.key >> 5;
    const int32_t taken = best.key & 31;
    level = s_level[parent];
    from = taken;
    way = best.value;
    __syncwarp();
    if (lane == 0) {
      const int64_t flat = static_cast<int64_t>(b) * steps + level;
      s_token[n + 1] = __ldg(candidate_ids + flat * top_k + taken);
      s_level[n + 1] = level + 1;
      s_parent[n + 1] = parent;
      s_first[n + 1] = 0;
      s_way[n + 1] = way;
      if (s_first[parent] == 0) s_first[parent] = n + 1;
      s_child[parent][taken] = kTaken;
    }
    ++level;
    __syncwarp();
  }

  if (lane != 0) return;
  // The chain of likeliest children first, so that nothing has to move when it is
  // taken; then the others as they were found, each behind its parent.
  for (int32_t n = 0; n <= steps; ++n) s_place[n] = -1;
  int32_t row = 0;
  for (int32_t n = 0;; n = s_first[n]) {
    s_place[n] = row++;
    if (s_first[n] == 0) break;
  }
  for (int32_t n = 1; n <= steps; ++n) {
    if (s_place[n] < 0) s_place[n] = row++;
  }
  uint32_t* sees = out_sees + static_cast<int64_t>(b) * (steps + 1);
  int32_t* ids = out_ids + static_cast<int64_t>(b) * steps;
  s_sees[0] = 1u;
  sees[0] = 1u;
  for (int32_t n = 1; n <= steps; ++n) {
    s_sees[n] = s_sees[s_parent[n]] | (1u << s_place[n]);
    sees[s_place[n]] = s_sees[n];
    ids[s_place[n] - 1] = s_token[n];
    const int64_t at = static_cast<int64_t>(b) * steps + n - 1;
    if (out_order != nullptr) out_order[at] = s_place[n];
    if (out_chance != nullptr) out_chance[at] = expf(s_way[n]);
  }
}

__global__ __launch_bounds__(64, 8) void spec_tree_rows_kernel(
    const OnecatSpecTreeRowsDesc d) {
  const int32_t row = static_cast<int32_t>(blockIdx.x * 64u + threadIdx.x);
  const int32_t k1 = d.k + 1;
  if (row >= d.num_seqs * k1) return;
  const int32_t seq = row / k1;
  const int32_t j = row - seq * k1;
  const bool tree = __ldg(d.take_tree + seq) != 0;
  const uint32_t sees = tree ? __ldg(d.tree_sees + row) : (2u << j) - 1u;
  d.row_sees[row] = sees;
  if (j == 0) return;
  d.tokens[row] = __ldg((tree ? d.tree_ids : d.chain_ids) + seq * d.k + j - 1);
  if (!tree) return;
  const int32_t place = __popc(sees) - 1;
  d.positions[row] = d.positions[seq * k1] + place;
  if (d.rope_positions != nullptr) {
    d.rope_positions[row] = d.rope_positions[seq * k1] + place;
  }
}

constexpr int kMovesMost = 32;

__global__ __launch_bounds__(128, 2) void kv_move_tokens_kernel(
    const OnecatKvMoveLayer* __restrict__ layers,
    const int32_t* __restrict__ pairs, int32_t moves) {
  extern __shared__ uint4 s_data[];
  __shared__ float s_scale[2][kMovesMost * 16];
  const OnecatKvMoveLayer l = layers[blockIdx.x];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t* own = pairs + static_cast<int64_t>(l.list) * moves * 2;
  const int32_t vecs = l.token_bytes >> 4;
  const int32_t total = 2 * moves * vecs;
  const int32_t scales = 2 * moves * l.scales;
  auto data_at = [&](int32_t i, int32_t end) {
    const int32_t side = i / (moves * vecs);
    const int32_t rest = i - side * moves * vecs;
    const int32_t m = rest / vecs;
    const int64_t slot = own[2 * m + end];
    uint4* base = static_cast<uint4*>(side == 0 ? l.k : l.v);
    return base + slot * vecs + (rest - m * vecs);
  };
  auto scale_at = [&](int32_t i, int32_t end) {
    const int32_t side = i / (moves * l.scales);
    const int32_t rest = i - side * moves * l.scales;
    const int32_t m = rest / l.scales;
    const int64_t slot = own[2 * m + end];
    return (side == 0 ? l.k_scales : l.v_scales) + slot * l.scales +
           (rest - m * l.scales);
  };
#pragma unroll 1
  for (int32_t i = tid; i < total; i += 128) s_data[i] = *data_at(i, 0);
#pragma unroll 1
  for (int32_t i = tid; i < scales; i += 128) s_scale[0][i] = *scale_at(i, 0);
  __syncthreads();
#pragma unroll 1
  for (int32_t i = tid; i < total; i += 128) *data_at(i, 1) = s_data[i];
#pragma unroll 1
  for (int32_t i = tid; i < scales; i += 128) *scale_at(i, 1) = s_scale[0][i];
}

OnecatStatus refuse(const char* what) {
  onecat::detail::set_last_error(what);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

extern "C" {

OnecatStatus onecat_spec_selector_tree(const OnecatSpecTreeDesc* desc,
                                       OnecatStream stream) {
  constexpr const char* kName = "onecat_spec_selector_tree";
  if (desc == nullptr || desc->batch_size < 0 || desc->steps < 1 ||
      desc->steps >= kTreeMost || desc->top_k < 1 || desc->top_k > 32) {
    return refuse("onecat_spec_selector_tree: 1 to 15 steps, 1 to 32 candidates");
  }
  if (desc->batch_size == 0) return ONECAT_OK;
  if (desc->scores == nullptr || desc->candidate_ids == nullptr ||
      desc->out_ids == nullptr || desc->out_sees == nullptr) {
    return refuse("onecat_spec_selector_tree: null pointer");
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, kName);
  }
  const float unscale = desc->score_scale > 0.0f ? 1.0f / desc->score_scale : 1.0f;
  spec_tree_select_kernel<<<static_cast<unsigned>(desc->batch_size), 32, 0,
                            onecat::detail::unwrap_stream(stream)>>>(
      desc->scores, desc->candidate_ids, desc->out_ids, desc->out_sees,
      desc->out_order, desc->out_chance, unscale, desc->steps, desc->top_k);
  return onecat::detail::check_cuda(cudaGetLastError(), kName);
}

OnecatStatus onecat_spec_tree_rows(const OnecatSpecTreeRowsDesc* desc,
                                   OnecatStream stream) {
  constexpr const char* kName = "onecat_spec_tree_rows";
  if (desc == nullptr || desc->num_seqs < 0 || desc->k < 1 ||
      desc->k >= kTreeMost) {
    return refuse("onecat_spec_tree_rows: 1 to 15 drafts a sequence");
  }
  if (desc->num_seqs == 0) return ONECAT_OK;
  if (desc->chain_ids == nullptr || desc->tree_ids == nullptr ||
      desc->tree_sees == nullptr || desc->take_tree == nullptr ||
      desc->tokens == nullptr || desc->positions == nullptr ||
      desc->row_sees == nullptr) {
    return refuse("onecat_spec_tree_rows: null pointer");
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, kName);
  }
  const int32_t rows = desc->num_seqs * (desc->k + 1);
  spec_tree_rows_kernel<<<static_cast<unsigned>((rows + 63) / 64), 64, 0,
                          onecat::detail::unwrap_stream(stream)>>>(*desc);
  return onecat::detail::check_cuda(cudaGetLastError(), kName);
}

OnecatStatus onecat_kv_move_tokens(const OnecatKvMoveDesc* desc,
                                   OnecatStream stream) {
  constexpr const char* kName = "onecat_kv_move_tokens";
  if (desc == nullptr || desc->num_layers < 0 || desc->moves < 0 ||
      desc->moves > kMovesMost) {
    return refuse("onecat_kv_move_tokens: at most 32 moves");
  }
  if (desc->num_layers == 0 || desc->moves == 0) return ONECAT_OK;
  if (desc->layers == nullptr || desc->pairs == nullptr) {
    return refuse("onecat_kv_move_tokens: null pointer");
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, kName);
  }
  const size_t room = static_cast<size_t>(desc->moves) * 2u * 512u;
  kv_move_tokens_kernel<<<static_cast<unsigned>(desc->num_layers), 128, room,
                          onecat::detail::unwrap_stream(stream)>>>(
      desc->layers, desc->pairs, desc->moves);
  return onecat::detail::check_cuda(cudaGetLastError(), kName);
}

}  // extern "C"

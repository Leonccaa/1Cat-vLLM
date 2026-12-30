// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 Speculative Greedy Draft-Meta Packer &
// Multi-Step BF16 Markov Transition Kernels.
// STRICT HYGIENE: Zero Torch / Python / env lookups. lmem == 0B, shared <= 64 KiB.

#include "onecat/ops_spec_decode.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm75::check_kernel_launch;
using onecat::sm75::warp_reduce_sum;

// Workspace of the multi-step transition: the fed-back tokens, then one
// (score, id) pair per sequence and scan CTA.
constexpr int32_t kMkMaxCtas = 120;
constexpr int32_t kMkMaxSeqs = 16;
constexpr int32_t kMkHeaderInts = 32;
constexpr size_t kMkStateMinBytes =
    (kMkHeaderInts + 2 * static_cast<size_t>(kMkMaxSeqs) * kMkMaxCtas) *
    sizeof(int32_t);

__device__ __forceinline__ bool mk_better(float v, int32_t id, float best_v,
                                          int32_t best_id) {
  return v > best_v || (v == best_v && id < best_id);
}

// One transition step of all sequences: each CTA scans a slice of the local
// vocabulary (16 warps, one row per warp) and keeps its best token per sequence.
__global__ __launch_bounds__(512, 2) void v41_markov_scan_sm75_kernel(
    const half* __restrict__ base_logits, const half* __restrict__ embed,
    const uint16_t* __restrict__ head_bf16, const int32_t* __restrict__ tokens,
    float* __restrict__ ws_val, int32_t* __restrict__ ws_idx, int32_t num_seqs,
    int32_t block_size, int32_t step, int32_t local_vocab, int32_t full_vocab,
    int32_t vocab_start, int32_t rank_dim) {
  constexpr int kWarps = 16;
  __shared__ float s_val[kWarps][kMkMaxSeqs];
  __shared__ int32_t s_id[kWarps][kMkMaxSeqs];
  __shared__ int32_t s_tok[kMkMaxSeqs];

  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t v0 = static_cast<int32_t>(
      static_cast<int64_t>(cta) * local_vocab / gridDim.x);
  const int32_t v1 = static_cast<int32_t>(
      static_cast<int64_t>(cta + 1) * local_vocab / gridDim.x);

  if (tid < num_seqs) {
    const int32_t tok = __ldg(tokens + tid);
    s_tok[tid] = (tok < 0 || tok >= full_vocab) ? 0 : tok;
  }
  __syncthreads();

  for (int32_t r = 0; r < num_seqs; ++r) {
    const half* emb_row = embed + static_cast<size_t>(s_tok[r]) * rank_dim;
    const half* logits =
        base_logits +
        (static_cast<size_t>(r) * block_size + step) * local_vocab;
    float best_v = -INFINITY;
    int32_t best_id = INT_MAX;
    for (int32_t v = v0 + warp; v < v1; v += kWarps) {
      const uint16_t* w_row = head_bf16 + static_cast<size_t>(v) * rank_dim;
      float dot = 0.0f;
      for (int32_t d = lane; d < rank_dim; d += 32) {
        const float w =
            __uint_as_float(static_cast<uint32_t>(__ldg(w_row + d)) << 16);
        dot = fmaf(w, __half2float(__ldg(emb_row + d)), dot);
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) {
        const float score = __half2float(__ldg(logits + v)) + dot;
        if (mk_better(score, vocab_start + v, best_v, best_id)) {
          best_v = score;
          best_id = vocab_start + v;
        }
      }
    }
    if (lane == 0) {
      s_val[warp][r] = best_v;
      s_id[warp][r] = best_id;
    }
  }
  __syncthreads();

  if (tid < num_seqs) {
    float best_v = -INFINITY;
    int32_t best_id = INT_MAX;
    for (int32_t w = 0; w < kWarps; ++w) {
      if (mk_better(s_val[w][tid], s_id[w][tid], best_v, best_id)) {
        best_v = s_val[w][tid];
        best_id = s_id[w][tid];
      }
    }
    ws_val[tid * kMkMaxCtas + cta] = best_v;
    ws_idx[tid * kMkMaxCtas + cta] = best_id;
  }
}

// One warp per sequence: best of the scan CTAs -> draft token and next input.
__global__ __launch_bounds__(32) void v41_markov_pick_sm75_kernel(
    const float* __restrict__ ws_val, const int32_t* __restrict__ ws_idx,
    int32_t* __restrict__ tokens, int32_t* __restrict__ draft_out,
    int32_t num_ctas, int32_t block_size, int32_t step, int32_t full_vocab) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  float best_v = -INFINITY;
  int32_t best_id = INT_MAX;
  for (int32_t c = lane; c < num_ctas; c += 32) {
    const float v = ws_val[r * kMkMaxCtas + c];
    const int32_t id = ws_idx[r * kMkMaxCtas + c];
    if (mk_better(v, id, best_v, best_id)) {
      best_v = v;
      best_id = id;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
    if (mk_better(ov, oi, best_v, best_id)) {
      best_v = ov;
      best_id = oi;
    }
  }
  if (lane == 0) {
    const int32_t winner = (best_id == INT_MAX) ? 0 : best_id;
    draft_out[r * block_size + step] = winner;
    tokens[r] = (winner < 0 || winner >= full_vocab) ? 0 : winner;
  }
}

__global__ __launch_bounds__(32, 4) void spec_greedy_pack_draft_meta_sm75_kernel(
    const int32_t* __restrict__ verify_tokens,
    const int32_t* __restrict__ input_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_slots, int32_t* __restrict__ out_meta,
    int32_t actual_b, int32_t run_b, int32_t verify_k, int32_t block_size,
    int32_t max_db, int32_t dummy_slot, int32_t noise_tok) {
  const int32_t s = static_cast<int32_t>(threadIdx.x);
  if (s >= run_b) return;
  const int32_t max_dt = max_db * block_size;
  const int32_t off_tokens = 0;
  const int32_t off_positions = max_dt;
  const int32_t off_slots = 2 * max_dt;
  const int32_t off_anchors = 2 * max_dt + max_db;
  const int32_t off_markov_prev = 2 * max_dt + 2 * max_db;

  int32_t tok = 0;
  int32_t pos = 1;
  int32_t slot = dummy_slot;
  if (s < actual_b) {
    const int32_t base = s * verify_k;
    int32_t acc = 1;
    while (acc < verify_k &&
           verify_tokens[base + acc - 1] == input_tokens[base + acc]) {
      ++acc;
    }
    tok = verify_tokens[base + acc - 1];
    pos = positions[base] + acc;
    slot = state_slots[s];
  }
  out_meta[off_slots + s] = slot;
  out_meta[off_anchors + s] = pos;
  out_meta[off_markov_prev + s] = tok;
  const int32_t row_off = s * block_size;
  for (int32_t j = 0; j < block_size; ++j) {
    out_meta[off_tokens + row_off + j] = (j == 0) ? tok : noise_tok;
    out_meta[off_positions + row_off + j] = pos + j;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_spec_greedy_pack_draft_meta(
    const int32_t* verify_tokens, const int32_t* input_tokens,
    const int32_t* positions, const int32_t* state_slots,
    int32_t* out_draft_meta, int32_t actual_b, int32_t run_b, int32_t verify_k,
    int32_t draft_block_size, int32_t max_draft_batch, int32_t dummy_state_slot,
    int32_t noise_token_id, OnecatStream stream) {
  if (!verify_tokens || !input_tokens || !positions || !state_slots ||
      !out_draft_meta || run_b <= 0 || run_b > 32) {
    onecat::detail::set_last_error(
        "onecat_spec_greedy_pack_draft_meta: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "spec_greedy_pack_draft_meta");
  }
  spec_greedy_pack_draft_meta_sm75_kernel<<<
      1, 32, 0, onecat::detail::unwrap_stream(stream)>>>(
      verify_tokens, input_tokens, positions, state_slots, out_draft_meta,
      actual_b, run_b, verify_k, draft_block_size, max_draft_batch,
      dummy_state_slot, noise_token_id);
  return check_kernel_launch("spec_greedy_pack_draft_meta_sm75");
}

extern "C" OnecatStatus onecat_spec_markov_multi_step_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_seqs <= 0) return ONECAT_OK;
  if (desc->p2p_ll_handle != nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_multi_step_bf16: TP4/8 P2P-LL multi-step only");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!desc->base_logits_fp16 || !desc->markov_embed_fp16 ||
      !desc->markov_head_bf16 || !desc->prev_or_anchor_tokens ||
      !desc->draft_out || !desc->workspace ||
      desc->workspace_bytes < kMkStateMinBytes ||
      desc->num_seqs > kMkMaxSeqs || desc->block_size <= 0 ||
      desc->local_vocab <= 0 || desc->full_vocab <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_multi_step_bf16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dg(dev);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "spec_markov_multi_step_bf16");
  }
  const int32_t num_ctas = std::min<int32_t>(
      onecat::sm75::device_sm_count_cached(dev), kMkMaxCtas);
  const int32_t rank_dim = (desc->rank_dim > 0) ? desc->rank_dim : 256;
  int32_t* ws = static_cast<int32_t*>(desc->workspace);
  int32_t* fed_back = ws;
  float* ws_val = reinterpret_cast<float*>(ws + kMkHeaderInts);
  int32_t* ws_idx = ws + kMkHeaderInts + kMkMaxSeqs * kMkMaxCtas;
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  // Step 0 reads the caller's anchors, later steps the tokens fed back through
  // the workspace; the caller's buffer is not written.
  for (int32_t step = 0; step < desc->block_size; ++step) {
    v41_markov_scan_sm75_kernel<<<num_ctas, 512, 0, cu_stream>>>(
        static_cast<const half*>(desc->base_logits_fp16),
        static_cast<const half*>(desc->markov_embed_fp16),
        static_cast<const uint16_t*>(desc->markov_head_bf16),
        step == 0 ? desc->prev_or_anchor_tokens : fed_back, ws_val, ws_idx,
        desc->num_seqs, desc->block_size, step, desc->local_vocab,
        desc->full_vocab, desc->vocab_start, rank_dim);
    v41_markov_pick_sm75_kernel<<<desc->num_seqs, 32, 0, cu_stream>>>(
        ws_val, ws_idx, fed_back, desc->draft_out, num_ctas, desc->block_size,
        step, desc->full_vocab);
  }
  return check_kernel_launch("spec_markov_multi_step_sm75");
}

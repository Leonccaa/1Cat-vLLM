// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L2 core attention: sparse indexer helpers of pooled-key models.
// Hadamard-128 rotation, pooled-key compression with a per-sequence tail ring,
// and top-k expansion from pool ids to token positions.
// Plain CUDA (no tensor cores): one source for every architecture.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "kernels/attention/mla_common.cuh"

namespace {

constexpr int32_t kDim = 128;

// In-place Walsh-Hadamard butterflies over 128 values, one value per thread.
// The result is the Sylvester Hadamard transform (unnormalized).
__device__ __forceinline__ float hadamard128_block(float v, float* s_vec) {
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  s_vec[d] = v;
  __syncthreads();
#pragma unroll
  for (int32_t stride = 1; stride < kDim; stride <<= 1) {
    const float other = s_vec[d ^ stride];
    __syncthreads();
    v = (d & stride) ? (other - v) : (v + other);
    s_vec[d] = v;
    __syncthreads();
  }
  return v;
}

__global__ __launch_bounds__(128, 8) void hadamard128_fp16_kernel(
    const __half* __restrict__ input, __half* __restrict__ output,
    float scale) {
  __shared__ float s_vec[kDim];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const float x = __half2float(input[row * kDim + d]);
  const float y = hadamard128_block(x, s_vec);
  output[row * kDim + d] = __float2half_rn(y * scale);
}

// Slots of the pool come from the batch when the preceding tokens are
// contiguous in it, otherwise from the sequence's ring. A sequence with a
// negative state slot has no ring: a pool that would need it is not written.
template <int32_t kPool>
__global__ __launch_bounds__(128, 8) void pooled_key_compress_kernel(
    const __half* __restrict__ k, const __half* __restrict__ gate,
    const __half* __restrict__ ape, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots,
    const __half* __restrict__ ring_k, const __half* __restrict__ ring_gate,
    __half* __restrict__ pooled, int32_t ring_size) {
  __shared__ float s_vec[kDim];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t pos = __ldg(positions + tok);
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0 || pos < 0 || ((pos + 1) % kPool) != 0) {
    return;
  }
  const int32_t state_slot = __ldg(state_slots + seq);
  const int64_t ring_base = static_cast<int64_t>(state_slot) * ring_size;

  float max_score = -INFINITY;
  float scores[kPool];
  float values[kPool];
#pragma unroll
  for (int32_t slot = 0; slot < kPool; ++slot) {
    const int32_t back = kPool - 1 - slot;
    const int32_t q = pos - back;
    const int32_t j = tok - back;
    const bool in_batch = j >= 0 && __ldg(token_to_seq + j) == seq &&
                          __ldg(positions + j) == q;
    float g;
    if (in_batch) {
      g = __half2float(gate[static_cast<int64_t>(j) * kDim + d]);
      values[slot] = __half2float(k[static_cast<int64_t>(j) * kDim + d]);
    } else if (state_slot < 0) {
      return;
    } else {
      const int64_t r = (ring_base + (q % ring_size)) * kDim + d;
      g = __half2float(ring_gate[r]);
      values[slot] = __half2float(ring_k[r]);
    }
    scores[slot] = g + __half2float(ape[slot * kDim + d]);
    max_score = fmaxf(max_score, scores[slot]);
  }
  float acc = 0.0f;
  float denom = 0.0f;
#pragma unroll
  for (int32_t slot = 0; slot < kPool; ++slot) {
    const float prob = expf(scores[slot] - max_score);
    denom += prob;
    acc += values[slot] * prob;
  }
  const float pooled_fp16 = __half2float(__float2half_rn(acc / denom));
  const float rotated = hadamard128_block(pooled_fp16, s_vec);
  pooled[static_cast<int64_t>(tok) * kDim + d] =
      __float2half_rn(rotated * rsqrtf(static_cast<float>(kDim)));
}

// Only the last `ring_size` tokens of each sequence in the batch are stored,
// so every ring slot has exactly one writer.
__global__ __launch_bounds__(128, 8) void pooled_key_ring_write_kernel(
    const __half* __restrict__ k, const __half* __restrict__ gate,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots, __half* __restrict__ ring_k,
    __half* __restrict__ ring_gate, int32_t num_tokens, int32_t ring_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t pos = __ldg(positions + tok);
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0 || pos < 0) {
    return;
  }
  const int32_t state_slot = __ldg(state_slots + seq);
  if (state_slot < 0) {
    return;
  }
  const int32_t next = tok + ring_size;
  if (next < num_tokens && __ldg(token_to_seq + next) == seq &&
      __ldg(positions + next) == pos + ring_size) {
    return;
  }
  const int64_t dst =
      (static_cast<int64_t>(state_slot) * ring_size +
       (pos % ring_size)) *
          kDim +
      d;
  const int64_t src = static_cast<int64_t>(tok) * kDim + d;
  ring_k[dst] = k[src];
  ring_gate[dst] = gate[src];
}

// Output row layout: slots [0, pool_size * topk_pools) hold the tokens of each
// selected pool (-1 where the pool entry is -1), the following `pool_size - 1`
// slots hold the tokens after the last complete pool.
__global__ __launch_bounds__(256, 4) void pooled_key_expand_topk_kernel(
    const int32_t* __restrict__ pool_topk, const int32_t* __restrict__ positions,
    int32_t* __restrict__ out, int32_t topk_pools, int32_t pool_size) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t pos = __ldg(positions + row);
  const int32_t width = (topk_pools + 1) * pool_size - 1;
  int32_t* out_row = out + static_cast<int64_t>(row) * width;
  const int32_t pool_body = topk_pools * pool_size;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < width;
       i += static_cast<int32_t>(blockDim.x)) {
    int32_t value = -1;
    if (pos >= 0) {
      if (i < pool_body) {
        const int32_t pool =
            __ldg(pool_topk + static_cast<int64_t>(row) * topk_pools +
                  i / pool_size);
        if (pool >= 0) {
          value = pool * pool_size + (i % pool_size);
        }
      } else {
        const int32_t tail = ((pos + 1) / pool_size) * pool_size +
                             (i - pool_body);
        value = (tail <= pos) ? tail : -1;
      }
    }
    out_row[i] = value;
  }
}

}  // namespace

OnecatStatus onecat_hadamard128_fp16(const OnecatHadamard128Desc* desc,
                                     OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hadamard128_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0) {
    return ONECAT_OK;
  }
  if (!desc->input_fp16 || !desc->output_fp16) {
    onecat::detail::set_last_error("onecat_hadamard128_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hadamard128_fp16");
  }
  hadamard128_fp16_kernel<<<static_cast<unsigned int>(desc->num_rows), 128,
                                0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->input_fp16),
      static_cast<__half*>(desc->output_fp16), desc->scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hadamard128_fp16");
}

OnecatStatus onecat_pooled_key_update_fp16(const OnecatPooledKeyDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_pooled_key_update_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->k_fp16 || !desc->gate_fp16 || !desc->ape_fp16 ||
      !desc->positions || !desc->token_to_seq || !desc->state_slots ||
      !desc->ring_k_fp16 || !desc->ring_gate_fp16 || !desc->pooled_fp16 ||
      (desc->pool_size != 2 && desc->pool_size != 4 && desc->pool_size != 8) ||
      desc->ring_size < desc->pool_size ||
      (desc->ring_size % desc->pool_size) != 0) {
    onecat::detail::set_last_error("onecat_pooled_key_update_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_pooled_key_update_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned int grid = static_cast<unsigned int>(desc->num_tokens);
  const auto compress = [&](auto kernel) {
    kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->k_fp16),
        static_cast<const __half*>(desc->gate_fp16),
        static_cast<const __half*>(desc->ape_fp16), desc->positions,
        desc->token_to_seq, desc->state_slots,
        static_cast<const __half*>(desc->ring_k_fp16),
        static_cast<const __half*>(desc->ring_gate_fp16),
        static_cast<__half*>(desc->pooled_fp16), desc->ring_size);
  };
  switch (desc->pool_size) {
    case 2:
      compress(pooled_key_compress_kernel<2>);
      break;
    case 4:
      compress(pooled_key_compress_kernel<4>);
      break;
    default:
      compress(pooled_key_compress_kernel<8>);
      break;
  }
  // The ring may only change once every pool of this batch has read it.
  pooled_key_ring_write_kernel<<<grid, 128, 0, cu_stream>>>(
      static_cast<const __half*>(desc->k_fp16),
      static_cast<const __half*>(desc->gate_fp16), desc->positions,
      desc->token_to_seq, desc->state_slots,
      static_cast<__half*>(desc->ring_k_fp16),
      static_cast<__half*>(desc->ring_gate_fp16), desc->num_tokens,
      desc->ring_size);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_pooled_key_update_fp16");
}

OnecatStatus onecat_pooled_key_expand_topk(
    const OnecatPooledKeyExpandDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_pooled_key_expand_topk: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0) {
    return ONECAT_OK;
  }
  if (!desc->pool_topk || !desc->positions || !desc->out_topk ||
      desc->topk_pools <= 0 || desc->pool_size <= 0) {
    onecat::detail::set_last_error("onecat_pooled_key_expand_topk: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_pooled_key_expand_topk");
  }
  pooled_key_expand_topk_kernel<<<static_cast<unsigned int>(desc->num_rows), 256,
                                 0, onecat::detail::unwrap_stream(stream)>>>(
      desc->pool_topk, desc->positions, desc->out_topk, desc->topk_pools,
      desc->pool_size);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_pooled_key_expand_topk");
}

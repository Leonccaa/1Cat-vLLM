// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L2 capability-family C ABI: sparse indexer helpers of
// pooled-key models (Hadamard-128 rotation, pooled-key compression with a tail
// ring, top-k expansion from pool ids to token positions).
#ifndef ONECAT_OPS_ATTENTION_INDEXER_H
#define ONECAT_OPS_ATTENTION_INDEXER_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// FP16 Walsh-Hadamard transform over rows of 128: out = fp16(H128(in) * scale),
// H128 being the unnormalized Sylvester matrix.
typedef struct OnecatHadamard128Desc {
  const void* input_fp16;
  void* output_fp16;
  int32_t num_rows;
  float scale;
} OnecatHadamard128Desc;

OnecatStatus onecat_hadamard128_fp16(const OnecatHadamard128Desc* desc,
                                     OnecatStream stream);

// Pooled indexer keys (softmax-weighted key pooling with a per-slot bias).
// For every token with (position + 1) % pool_size == 0 the pool of the last
// pool_size tokens is compressed into pooled_fp16 row [token]: per dimension
// softmax over (gate + ape[slot]) weights the keys, round to FP16,
// Hadamard-128 (1/sqrt(128)), round to FP16. Other rows stay untouched.
// The tokens of a sequence must be consecutive in the batch, in ascending
// position order. Earlier tokens of a pool that are not in the batch come from
// the sequence's ring ([state_slots[seq], position % ring_size]); afterwards
// the last ring_size tokens of each sequence in the batch are stored there. A
// sequence with a negative state slot has no ring: nothing is stored for it,
// and only the pools that lie entirely in the batch are written. A
// caller that discards tokens and writes their positions again needs
// ring_size >= pool_size - 1 + the number of discarded tokens, else the ring
// no longer holds the earlier tokens of a pool. Write the rows to the pool
// cache with onecat_attn_paged_latent_write_fp16 (ratio = pool_size, dim 128);
// its sm_70 and sm_75 entries take ratio 1, 2 and 4, so a pool of 8 has no
// writer there.
typedef struct OnecatPooledKeyDesc {
  const void* k_fp16;     // [num_tokens, 128]
  const void* gate_fp16;  // [num_tokens, 128]
  const void* ape_fp16;   // [pool_size, 128]
  const int32_t* positions;
  const int32_t* token_to_seq;
  const int32_t* state_slots;  // ring slot per sequence, negative: none
  void* ring_k_fp16;           // [slots, ring_size, 128]
  void* ring_gate_fp16;        // [slots, ring_size, 128]
  void* pooled_fp16;           // [num_tokens, 128]
  int32_t num_tokens;
  int32_t pool_size;  // 2, 4 or 8
  int32_t ring_size;  // multiple of pool_size, >= pool_size
} OnecatPooledKeyDesc;

OnecatStatus onecat_pooled_key_update_fp16(const OnecatPooledKeyDesc* desc,
                                          OnecatStream stream);

// Expands top-k pool ids to token positions. out_topk row width is
// (topk_pools + 1) * pool_size - 1: pool j contributes pool * pool_size + o in
// slots [j * pool_size, (j + 1) * pool_size) (-1 for a -1 pool), the last
// pool_size - 1 slots list the tokens after the last complete pool (-1 where
// the position is not yet reached).
typedef struct OnecatPooledKeyExpandDesc {
  const int32_t* pool_topk;  // [num_rows, topk_pools]
  const int32_t* positions;
  int32_t* out_topk;
  int32_t num_rows;
  int32_t topk_pools;
  int32_t pool_size;
} OnecatPooledKeyExpandDesc;

OnecatStatus onecat_pooled_key_expand_topk(const OnecatPooledKeyExpandDesc* desc,
                                          OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_OPS_ATTENTION_INDEXER_H

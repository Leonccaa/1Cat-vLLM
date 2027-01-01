// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention SM70 C ABI: page selection on a TP-sharded
// QSA index (per-rank score, local top-K, cross-rank merge).
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python
// headers.
#ifndef ONECAT_OPS_ATTENTION_QSA_INDEX_H
#define ONECAT_OPS_ATTENTION_QSA_INDEX_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// One slot of the raw-K ring of the index (qsa_index_rotary.cuh).
// Without rotary positions a step writes the ring rows but no group start: a
// caller that keeps out_state_slots behind a picture passes its rotary ones.
typedef struct OnecatQsaRingSlot {
  uint16_t rows[4 * 128];  // the FP16 rows of the group being filled
  int32_t group_start[4];  // rotary offset (T, H, W) and KV position of the
                           // latest group start
  uint8_t pad[16];         // whole 32-byte sectors keep every slot's rows
                           // sector-aligned
} OnecatQsaRingSlot;

#define ONECAT_QSA_RING_SLOT_BYTES ((int32_t)sizeof(OnecatQsaRingSlot))

// Each rank scores the compressed groups it stores (g % shard_count ==
// shard_rank, written with the same idx_codec), takes per page the maximum
// over its causal groups, and emits its top topk_num_pages pages except the
// tail page as packed (ordered_score << 32 | ~page) u64 pairs. After the
// caller AllGathers the pairs into [shard_count, num_rows, topk_num_pages],
// merge keeps the best copy of each page, puts the tail page first and then
// the global top pages (score descending, page ascending). Rows with at most
// topk_num_pages visible pages get 0..n-1. Rows with seq_len <=
// min_sparse_kv_len (> 0) are left untouched, as on the replicated index.
typedef struct OnecatQsaShardSelectDesc {
  const void* q_idx;               // [num_rows, 4, 128] FP16
  const void* k_idx_shard;         // [num_blocks, 4 / shard_count] index rows
  const int32_t* block_table;      // [num_seqs, max_pages]
  const int32_t* token_to_seq;     // [num_rows]
  const int32_t* query_positions;  // [num_rows]
  const int32_t* seq_lens;         // [num_seqs] tokens
  const int32_t* seq_lens_cb;      // [num_seqs] complete compressed groups
  float* scores;                   // [num_rows, score_stride] FP32 workspace
  void* local_pairs;               // [num_rows, topk_num_pages] u64
  const void* gathered_pairs;      // [shard_count, num_rows, topk_num_pages]
  int32_t* out_topk_pages;         // [num_rows, topk_num_pages]
  int32_t num_seqs;
  int32_t num_rows;
  int32_t max_pages;
  int32_t block_size;
  int32_t topk_num_pages;
  int32_t min_sparse_kv_len;  // <= 0 disables gating
  int32_t shard_rank;
  int32_t shard_count;  // 1, 2 or 4; score_stride = ceil32(max_pages * 4 /
                        // shard_count)
  int32_t idx_codec;    // 0 = FP16 rows (256 B), 1 = INT8 rows (132 B)
} OnecatQsaShardSelectDesc;

OnecatStatus onecat_qsa_shard_select_score(OnecatSession sess,
                                           const OnecatQsaShardSelectDesc* desc,
                                           OnecatStream stream);

OnecatStatus onecat_qsa_shard_select_local(const OnecatQsaShardSelectDesc* desc,
                                           OnecatStream stream);

OnecatStatus onecat_qsa_shard_select_merge(const OnecatQsaShardSelectDesc* desc,
                                           OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_OPS_ATTENTION_QSA_INDEX_H

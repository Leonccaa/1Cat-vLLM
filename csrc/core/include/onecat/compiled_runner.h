// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Whole-Step Compiled Graph & Lockstep DPxEP Backend C ABI (ABI 20400).
// STRICT HYGIENE: Pure C headers only. Zero CUDA, Habana, Torch, or Python headers.
#ifndef ONECAT_COMPILED_RUNNER_H
#define ONECAT_COMPILED_RUNNER_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Declarative Macro-Block Kind (shared across compiled & eager backends) ----
typedef enum OnecatMacroBlockKind {
  ONECAT_BLOCK_EMBED_ENGRAM = 0,
  ONECAT_BLOCK_PAGED_ATTENTION = 1,
  ONECAT_BLOCK_LINEAR_SSM = 2,
  ONECAT_BLOCK_FUSED_MOE = 3,
  ONECAT_BLOCK_DENSE_FFN = 4,
  ONECAT_BLOCK_COMM_RESIDUAL = 5,
  ONECAT_BLOCK_SPEC_DRAFT = 6,
  ONECAT_BLOCK_LM_HEAD_SAMPLE = 7,
  ONECAT_BLOCK_VISION_ENCODER = 8
} OnecatMacroBlockKind;

// ---- Whole-Step Execution Phase ----
typedef enum OnecatCompiledStepKind {
  ONECAT_STEP_PREFILL = 0,
  ONECAT_STEP_DECODE = 1,
  ONECAT_STEP_SPEC_ROUND = 2,
  ONECAT_STEP_VISION = 3
} OnecatCompiledStepKind;

// ---- Multi-Tier KV & Cross-DP Migration Operations ----
typedef enum OnecatKvTransferKind {
  ONECAT_KV_XFER_L1_SAVE = 0,
  ONECAT_KV_XFER_L1_ATTACH = 1,
  ONECAT_KV_XFER_L1_TO_L2 = 2,
  ONECAT_KV_XFER_L2_TO_L1 = 3,
  ONECAT_KV_XFER_L2_TO_L3 = 4,
  ONECAT_KV_XFER_L3_TO_L2 = 5,
  ONECAT_KV_XFER_CROSS_DP_MIGRATE = 6,
  ONECAT_KV_XFER_PD_EXPORT = 7,
  ONECAT_KV_XFER_PD_IMPORT = 8
} OnecatKvTransferKind;

// ---- Startup Compilation & Topology Plan ----
typedef struct OnecatCompiledCreateDesc {
  uint32_t struct_size;
  uint32_t dp_size;
  uint32_t tp_size;
  uint32_t ep_size;
  uint32_t kv_page_tokens;
  uint32_t max_concurrency_per_dp;
  uint32_t max_context;
  uint32_t spec_max_k;
  uint32_t l2_host_kv_gib;
  uint32_t l3_nvme_kv_gib;
  uint32_t recipe_json_len;
  uint32_t flags;  // bit0: enable_vision, bit1: enable_spec, bit2: strict_parity
  const char* model_dir;
  const char* pack_dir;
  const char* l3_nvme_dir;
  const char* recipe_json;
  uint64_t reserved[8];
} OnecatCompiledCreateDesc;

typedef struct OnecatCompiledInfo {
  uint32_t dp_size;
  uint32_t usable_kv_pages_per_dp;
  uint32_t l1_prefix_slots_per_dp;
  uint32_t max_slots_per_dp;
  uint32_t num_decode_buckets;
  uint32_t spec_max_k;
  uint32_t vision_ready;
  uint32_t kv_page_tokens;
  uint32_t decode_buckets[16];
  uint64_t reserved[8];
} OnecatCompiledInfo;

// ---- Per-Sequence & Per-DP Lockstep Step Descriptors (Flat POD, zero heap) ----
typedef struct OnecatDpSeqDesc {
  uint64_t seq_id;
  uint64_t seed;
  uint64_t media_handle;
  int32_t req_slot;
  int32_t start_pos;
  uint32_t token_offset;
  uint32_t num_tokens;
  uint32_t prompt_total;
  int32_t prev3[3];
  uint32_t kv_pages_offset;
  uint32_t num_kv_pages;
  uint32_t flags;  // bit0: is_final_prefill, bit1: return_logits, bit2: greedy
  float temperature;
  float top_p;
  int32_t top_k;
  float repetition_penalty;
  float presence_penalty;
  float frequency_penalty;
  uint32_t reserved[4];
} OnecatDpSeqDesc;

typedef struct OnecatDpBatchDesc {
  uint32_t dp_rank;
  uint32_t num_seqs;
  uint32_t total_tokens;
  uint32_t kv_pages_len;
  const OnecatDpSeqDesc* seqs;
  const int32_t* token_ids;
  const int32_t* kv_page_ids;
  uint32_t reserved[4];
} OnecatDpBatchDesc;

typedef struct OnecatCompiledStepDesc {
  uint32_t struct_size;
  uint32_t step_kind;  // OnecatCompiledStepKind
  uint64_t step_id;
  uint32_t dp_size;
  uint32_t active_dp_mask;
  uint32_t spec_k;
  uint32_t flags;
  const OnecatDpBatchDesc* dp_batches;
  uint64_t reserved[8];
} OnecatCompiledStepDesc;

typedef struct OnecatDpSeqOutput {
  uint64_t seq_id;
  int32_t req_slot;
  uint32_t dp_rank;
  uint32_t num_accepted;
  uint32_t draft_proposed;
  int32_t tokens[8];
  float logprobs[8];
  uint32_t reserved[4];
} OnecatDpSeqOutput;

typedef struct OnecatCompiledStepResult {
  uint64_t step_id;
  uint32_t num_outputs;
  uint32_t capacity_outputs;
  OnecatDpSeqOutput* outputs;
  double device_step_ms;
  double comm_ms;
  uint32_t bucket_used;
  uint32_t reserved[5];
} OnecatCompiledStepResult;

typedef struct OnecatKvTransferOp {
  uint32_t kind;  // OnecatKvTransferKind
  uint32_t src_dp;
  uint32_t dst_dp;
  int32_t src_slot;
  int32_t dst_slot;
  uint32_t num_pages;
  uint64_t prefix_hash;
  const int32_t* src_pages;
  const int32_t* dst_pages;
  uint32_t reserved[4];
} OnecatKvTransferOp;

// ---- Compiled Backend Lifecycle & Async Step Execution ----
OnecatStatus onecat_compiled_create(const OnecatCompiledCreateDesc* desc,
                                    OnecatCompiledRunner* out_runner,
                                    OnecatCompiledInfo* out_info);
void onecat_compiled_destroy(OnecatCompiledRunner runner);
OnecatStatus onecat_compiled_kv_transfer(OnecatCompiledRunner runner,
                                         const OnecatKvTransferOp* ops,
                                         uint32_t num_ops);
OnecatStatus onecat_compiled_step_submit(OnecatCompiledRunner runner,
                                         const OnecatCompiledStepDesc* step);
OnecatStatus onecat_compiled_step_wait(OnecatCompiledRunner runner,
                                       OnecatCompiledStepResult* out_result);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_COMPILED_RUNNER_H

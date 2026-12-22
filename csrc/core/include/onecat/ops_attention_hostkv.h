// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#ifndef ONECAT_OPS_ATTENTION_HOSTKV_H
#define ONECAT_OPS_ATTENTION_HOSTKV_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// A binding is (global native block, rank-local RAM page, allocation
// generation). It is independent of both the hot slot and the logical page
// within a request.
typedef struct OnecatHostKvBinding {
  int32_t block;
  int32_t page;
  uint64_t generation;
} OnecatHostKvBinding;

// One layer on one execution path. All pointers below are device addresses.
// K/V and optional scales use the same absolute GPU page numbering across
// layers. A host page holds the four consecutive spans K, V, K scale, V scale.
typedef struct OnecatHostKvLayerDesc {
  void* k;
  void* v;
  void* k_scale;
  void* v_scale;
  void* ram;
  const OnecatHostKvBinding* bindings;  // [local_blocks]
  void* tags;               // [hot_count] x 16 B, shared across paths
  int32_t* page_map;        // [local_blocks], path and layer private
  uint32_t* state;          // 8 words per path per layer
  uint64_t* stats;          // optional 12 counters per path per layer
  const int32_t* boundary;  // Main slot count, device scalar
  int32_t* scratch;      // path-private 2 * local_blocks + window_count words
  int32_t data_bytes;    // per K or V page, 16 rows
  int32_t scale_bytes;   // per K or V page
  int32_t blocks;        // global active block count, excluding dummy
  int32_t local_blocks;  // allocated forward-map capacity
  int32_t host_pages;
  int32_t dcp_size;
  int32_t dcp_rank;
  int32_t lane;
  int32_t hot_base;   // absolute start of this layer
  int32_t hot_count;  // D + E, or only D for MTP
  int32_t window_base;
  int32_t window_count;
  int32_t staging_base;
  int32_t dummy;  // absolute GPU padding page for this path
} OnecatHostKvLayerDesc;

// Temporary windows and staging always write through. A retained hot page
// is private to its path until eviction or drain, even at a page boundary.
enum {
  ONECAT_HOSTKV_WRITE_FULL = 0,
  ONECAT_HOSTKV_WRITE_HANDOFF = 1,
  ONECAT_HOSTKV_WRITE_RETAIN = 2,
  // Another draft step on the same layer. Keep the preceding steps'
  // pins until verification decides how many rows to keep.
  ONECAT_HOSTKV_WRITE_CONTINUE = 3
};

typedef struct OnecatHostKvWriteDesc {
  const int32_t* logical_slots;
  int32_t* physical_slots;  // retained through write-back
  int32_t rows;
  int32_t writeback;   // ONECAT_HOSTKV_WRITE_*
  int32_t stage_only;  // Lane writes the draft head without attending
} OnecatHostKvWriteDesc;

typedef struct OnecatHostKvReadDesc {
  const int32_t* block_table;
  const int32_t* topk_pages;  // null for dense
  const int32_t* seq_lens;
  const int32_t* query_start;
  const int32_t* query_positions;
  const int32_t* token_to_seq;
  int32_t* read_table;
  int32_t seqs;
  int32_t rows;
  int32_t max_q;
  int32_t stride;
  int32_t topk;
  int32_t read_only;
} OnecatHostKvReadDesc;

OnecatStatus onecat_hostkv_bind(const OnecatHostKvBinding* changes,
                                int32_t count, OnecatHostKvBinding* bindings,
                                int32_t blocks, int32_t dcp_size,
                                int32_t dcp_rank, OnecatStream stream);
// Main only, between segments. A trim uses the same block and generation,
// with page = -(number of retained rows), in [-15,-1]. It never rebinds.
// first describes main layer 0. Tags and page maps run consecutively over
// all main layers followed by the MTP layers. boundary[1] holds MTP slots.
OnecatStatus onecat_hostkv_trim(const OnecatHostKvBinding* trims, int32_t count,
                                const OnecatHostKvLayerDesc* first,
                                int32_t main_layers, int32_t mtp_layers,
                                OnecatStream stream);
OnecatStatus onecat_hostkv_prepare(const OnecatHostKvLayerDesc* layer,
                                   const OnecatHostKvWriteDesc* write,
                                   OnecatStream stream);
OnecatStatus onecat_hostkv_writeback(const OnecatHostKvLayerDesc* layer,
                                     const OnecatHostKvWriteDesc* write,
                                     OnecatStream stream);
OnecatStatus onecat_hostkv_resolve(const OnecatHostKvLayerDesc* layer,
                                   const OnecatHostKvReadDesc* read,
                                   OnecatStream stream);
OnecatStatus onecat_hostkv_drain(const OnecatHostKvLayerDesc* layer,
                                 int32_t first, int32_t end,
                                 OnecatStream stream);

#ifdef __cplusplus
}
#endif
#endif

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Unified Tiered Host KV & Page-First HiCache SM70 C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
//
// Synthesizes direct hot-slot remapping & Main/Lane partitioning (#2021) with
// 4-codec compact page layouts (#2028), O(1) epoch-stamped directory resets
// (FlashOffloading), and page_first batched gather/scatter DMA (SGLang HiCache).
#ifndef ONECAT_OPS_ATTENTION_TIERED_KV_H
#define ONECAT_OPS_ATTENTION_TIERED_KV_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Batched GPU-side gather/scatter between layer-first PagedKvArena and a
// contiguous page_first staging buffer [num_blocks, num_layers, K|V|ks|vs].
// Used by all model families to replace O(4 * L * B) tiny cudaMemcpyAsync
// calls with one GPU kernel + contiguous multi-MB PCIe DMA.
typedef struct OnecatTieredKvPackDesc {
  void* const* layer_k_ptrs;     // Device [num_layers] K cache base pointers
  void* const* layer_v_ptrs;     // Device [num_layers] V cache base pointers
  void* const* layer_ks_ptrs;    // Optional device [num_layers] K scale pointers
  void* const* layer_vs_ptrs;    // Optional device [num_layers] V scale pointers
  const int32_t* phys_block_ids; // Device [num_blocks] physical block IDs (<0 skips)
  void* packed_staging;          // Device or mapped host [num_blocks, block_stride]
  int32_t num_blocks;            // Number of blocks in this batch
  int32_t num_layers;            // Number of KV layers
  int32_t data_bytes_per_block;   // K data bytes per block per layer (mult of 16); V bytes when v_data_bytes_per_block == 0
  int32_t scale_bytes_per_block;  // K scale bytes per block per layer (0 or mult of 16); V scale bytes when v_scale_bytes_per_block == 0
  int32_t v_data_bytes_per_block; // V data bytes per block per layer (mult of 16); 0 = equal to data_bytes_per_block
  int32_t v_scale_bytes_per_block; // V scale bytes per block per layer (0 or mult of 16); 0 = equal to scale_bytes_per_block
  int32_t pack_to_staging;        // 1 = GPU arena -> staging (evict), 0 = staging -> GPU arena
} OnecatTieredKvPackDesc;

OnecatStatus onecat_tiered_kv_pack_blocks(const OnecatTieredKvPackDesc* desc,
                                          OnecatStream stream);

// Shared layer-local GPU hot pool + compact-page pinned Host RAM descriptor.
// Compact Host page `pb` stores contiguous [K_data | V_data | K_scales | V_scales]
// with stride `2 * (data_bytes_per_page + scale_bytes_per_page)` bytes (mult of 16).
// Directory layout (zero-initialized once at boot, O(1) epoch-reset per step):
//   - hot_tags:        uint64_t[hot_capacity]  (0 = empty, else host_block_gen)
//   - hot_owners:      int32_t[hot_capacity]   (-1 = empty, else host phys page pb)
//   - hot_pin_epoch:   uint32_t[hot_capacity]  (read-pinned iff == state_hdr[0])
//   - hot_write_epoch: uint32_t[hot_capacity]  (write-pinned iff == state_hdr[1])
//   - pb_to_slot:      int32_t[host_pages]     (forward map pb -> hot_slot or -1)
//   - seen_epoch:      uint32_t[host_pages]    (O(1) dedup iff == state_hdr[0])
//   - miss_list:       int32_t[miss_capacity]  (compact list of missed pb)
//   - state_hdr:       uint32_t[8]             ([0]=epoch, [1]=write_epoch, [2]=miss_cnt,
//                                               [3]=claim_ticket, [4]=cursor_main,
//                                               [5]=cursor_lane, [6]=write_cnt, [7]=overflow)
//   - counters:        uint64_t[8]             (telemetry: hits, misses, write_allocs,
//                                               evictions, overflow, resolved_pages, loan_hits, loan_fills)
typedef struct OnecatTieredKvLayerDesc {
  void* hot_k;                   // GPU PagedKvArena K buffer [hot_capacity + 1, data_bytes]
  void* hot_v;                   // GPU PagedKvArena V buffer [hot_capacity + 1, data_bytes]
  float* hot_ks;                 // Optional GPU K scales [hot_capacity + 1, scale_elems]
  float* hot_vs;                 // Optional GPU V scales [hot_capacity + 1, scale_elems]
  void* host_pages_base;         // Pinned UVA-mapped Host RAM [host_pages, page_stride]
  const uint64_t* generations;   // Device [virtual_host_blocks] monotonic block gen (>=1)
  uint64_t* hot_tags;            // Device [hot_capacity]
  int32_t* hot_owners;           // Device [hot_capacity]
  uint32_t* hot_pin_epoch;       // Device [hot_capacity]
  uint32_t* hot_write_epoch;     // Device [hot_capacity]
  int32_t* pb_to_slot;           // Device [host_pages]
  uint32_t* seen_epoch;          // Device [host_pages]
  int32_t* miss_list;            // Device [miss_capacity]
  uint32_t* state_hdr;           // Device [8]
  uint64_t* counters;            // Optional device [8]
  const int32_t* lane_boundary;  // Optional device scalar b in [0, hot_capacity]; NULL -> S
  int32_t lane_id;               // 0 = Main [0, b), 1 = Prefill Lane [b, hot_capacity)
  int32_t hot_capacity;          // Number of usable GPU hot pages (excluding dummy)
  int32_t host_pages;            // Number of physical host pages owned by this DCP rank
  int32_t miss_capacity;         // Capacity of miss_list
  int32_t block_size;            // Tokens per page (e.g. 16)
  int32_t data_bytes_per_page;   // K (or V) payload bytes per page (mult of 16)
  int32_t scale_bytes_per_page;  // 0 or 16-byte aligned with whole float scales per token
  int32_t dcp_size;              // 1 or power-of-two >= 2
  int32_t dcp_rank;              // rank % dcp_size
  int32_t virtual_host_dummy;    // Virtual dummy block ID in host block space
  int32_t phys_hot_dummy;        // Physical dummy block ID in GPU hot arena (= hot_capacity)
  void* loan_index;             // End of zeroed index storage, excluding virtual dummy
  int32_t loan_stride_bytes;
  const uint32_t* loan_limit;   // Optional device scalar, only shrinks before index use
} OnecatTieredKvLayerDesc;

// Maps virtual token write slots -> pinned GPU hot write slots (deduplicated across
// multi-token writes to the same new page, restoring partial pages when off > 0).
typedef struct OnecatTieredKvWriteDesc {
  const int32_t* virtual_slots;  // Device [num_tokens] virtual slots in host space
  int32_t* phys_write_slots;     // Output device [num_tokens] GPU hot slots (-1 skips peer)
  int32_t num_tokens;            // Tokens written in this step
} OnecatTieredKvWriteDesc;

// Resolves sparse (or dense) read pages into the GPU hot pool and writes a
// remapped block_table pointing directly at GPU hot slots (0-copy on hits).
typedef struct OnecatTieredKvResolveDesc {
  const int32_t* src_block_table; // Device [num_seqs, max_blocks_per_seq] virtual host blocks
  int32_t* dst_block_table;       // Output device [num_seqs, max_blocks_per_seq] hot virtual blocks
  const int32_t* topk_pages;      // Optional device [num_tokens, topk_num_pages] logical pages
  const int32_t* seq_lens;        // Device [num_seqs]
  const int32_t* query_start_loc; // Device [num_seqs + 1]
  const int32_t* query_positions; // Optional device [num_tokens]
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_blocks_per_seq;
  int32_t topk_num_pages;         // 0 = dense (resolve all visible pages)
  int32_t is_causal;              // 1 = causal limit per query_positions
} OnecatTieredKvResolveDesc;

OnecatStatus onecat_tiered_kv_init_directory(const OnecatTieredKvLayerDesc* layer,
                                             int32_t identity_seed_pages,
                                             OnecatStream stream);

OnecatStatus onecat_tiered_kv_prepare_writes(const OnecatTieredKvLayerDesc* layer,
                                             const OnecatTieredKvWriteDesc* write_desc,
                                             OnecatStream stream);

OnecatStatus onecat_tiered_kv_flush_writes(const OnecatTieredKvLayerDesc* layer,
                                           const OnecatTieredKvWriteDesc* write_desc,
                                           OnecatStream stream);

OnecatStatus onecat_tiered_kv_resolve_read(const OnecatTieredKvLayerDesc* layer,
                                           const OnecatTieredKvResolveDesc* resolve_desc,
                                           OnecatStream stream);

OnecatStatus onecat_tiered_kv_invalidate_pages(const OnecatTieredKvLayerDesc* layer,
                                               const int32_t* virtual_block_ids,
                                               int32_t num_blocks,
                                               OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_OPS_ATTENTION_TIERED_KV_H

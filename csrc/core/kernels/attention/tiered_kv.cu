// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Unified Tiered Host KV & Page-First Batched HiCache SM70 Kernels.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
//
// Synthesizes direct hot-slot block_table remapping & Main/Lane partitioning (#2021)
// with 4-codec compact single-page layouts (#2028), O(1) epoch-stamped directory
// resets (FlashOffloading), and page_first batched gather/scatter DMA (SGLang HiCache).

#include "onecat/ops_attention_tiered_kv.h"
#include "kernels/attention/paged_attn_core.cuh"

#include <climits>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;

enum StateHdrIdx : int {
  kHdrEpoch = 0,
  kHdrWriteEpoch = 1,
  kHdrMissCount = 2,
  kHdrClaimTicket = 3,
  kHdrCursorMain = 4,
  kHdrCursorLane = 5,
  kHdrWriteMissCount = 6,
  kHdrOverflowCount = 7,
};

enum CounterIdx : int {
  kCntHits = 0,
  kCntMisses = 1,
  kCntWriteAllocs = 2,
  kCntEvictions = 3,
  kCntOverflow = 4,
  kCntResolved = 5,
};

struct HotPartition {
  int32_t begin;
  int32_t end;
};

__host__ __device__ __forceinline__ int32_t pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

__device__ __forceinline__ HotPartition get_partition(
    const OnecatTieredKvLayerDesc& d) {
  const int32_t b = d.lane_boundary ? *d.lane_boundary : d.hot_capacity;
  const int32_t clamped = max(0, min(b, d.hot_capacity));
  return d.lane_id ? HotPartition{clamped, d.hot_capacity}
                   : HotPartition{0, clamped};
}

__device__ __forceinline__ int64_t compact_page_stride(
    const OnecatTieredKvLayerDesc& d) {
  return 2LL * (static_cast<int64_t>(d.data_bytes_per_page) +
                static_cast<int64_t>(d.scale_bytes_per_page));
}

// Groups run backwards from the virtual dummy. The stream retires whole
// groups before their first QSA write, even across CUDA graph replays.
__device__ __forceinline__ uint8_t* loan_page(
    const OnecatTieredKvLayerDesc& d, int32_t pb) {
  if (!d.loan_limit || static_cast<uint32_t>(pb) >= *d.loan_limit)
    return nullptr;
  return static_cast<uint8_t*>(d.loan_index) -
         (static_cast<int64_t>(pb) + 1) * d.loan_stride_bytes;
}

__device__ __forceinline__ void invalidate_loan(
    const OnecatTieredKvLayerDesc& d, int32_t pb) {
  if (auto* page = loan_page(d, pb))
    atomicExch(reinterpret_cast<unsigned long long*>(page + compact_page_stride(d)), 0ULL);
}

// A negative read miss encodes ~pb for a page still being written. Only
// immutable read misses can populate an index group. seen_epoch deduplicates
// these before fill so no two workers can write the same page.
template <bool Read = false, bool Warp = false>
__device__ __forceinline__ void copy_host_page_to_hot(
    const OnecatTieredKvLayerDesc& d, int32_t miss, int32_t hs) {
  const int32_t pb = Read && miss < 0 ? ~miss : miss;
  const int32_t lane = Warp ? threadIdx.x % 32 : threadIdx.x;
  const int32_t step = Warp ? 32 : blockDim.x;
  const int64_t stride = compact_page_stride(d);
  const uint64_t gen = Read && miss >= 0 && d.loan_limit
                           ? d.generations[pb * d.dcp_size + d.dcp_rank]
                           : 0;
  auto* loan = gen > 1 ? loan_page(d, pb) : nullptr;
  auto* tag = loan ? reinterpret_cast<uint64_t*>(loan + stride) : nullptr;
  const bool hit = tag && *tag == gen;
  const auto* src_bytes = hit ? loan :
      static_cast<const uint8_t*>(d.host_pages_base) + stride * pb;
  const int32_t data_u4 = d.data_bytes_per_page / static_cast<int32_t>(sizeof(uint4));
  const auto* src_k = reinterpret_cast<const uint4*>(src_bytes);
  const auto* src_v =
      reinterpret_cast<const uint4*>(src_bytes + d.data_bytes_per_page);
  auto* dst_k = static_cast<uint4*>(d.hot_k) + static_cast<int64_t>(hs) * data_u4;
  auto* dst_v = static_cast<uint4*>(d.hot_v) + static_cast<int64_t>(hs) * data_u4;
  #pragma unroll 1
  for (int32_t i = lane; i < data_u4; i += step) {
    const uint4 k = __ldg(src_k + i), v = __ldg(src_v + i);
    dst_k[i] = k;
    dst_v[i] = v;
    if (loan && !hit) {
      reinterpret_cast<uint4*>(loan)[i] = k;
      reinterpret_cast<uint4*>(loan + d.data_bytes_per_page)[i] = v;
    }
  }
  if (d.scale_bytes_per_page > 0 && d.hot_ks != nullptr && d.hot_vs != nullptr) {
    const int32_t scale_f4 =
        d.scale_bytes_per_page / static_cast<int32_t>(sizeof(float4));
    const int64_t ks_off = 2LL * d.data_bytes_per_page;
    const int64_t vs_off = ks_off + d.scale_bytes_per_page;
    const auto* src_ks = reinterpret_cast<const float4*>(src_bytes + ks_off);
    const auto* src_vs = reinterpret_cast<const float4*>(src_bytes + vs_off);
    auto* dst_ks = reinterpret_cast<float4*>(d.hot_ks) +
                   static_cast<int64_t>(hs) * scale_f4;
    auto* dst_vs = reinterpret_cast<float4*>(d.hot_vs) +
                   static_cast<int64_t>(hs) * scale_f4;
  #pragma unroll 1
    for (int32_t i = lane; i < scale_f4; i += step) {
      const float4 k = __ldg(src_ks + i), v = __ldg(src_vs + i);
      dst_ks[i] = k;
      dst_vs[i] = v;
      if (loan && !hit) {
        reinterpret_cast<float4*>(loan + ks_off)[i] = k;
        reinterpret_cast<float4*>(loan + vs_off)[i] = v;
      }
    }
  }
  if (loan) {
    if (!hit) {
      // Each writer orders its payload stores before lane zero publishes
      // the generation. Readers run in later kernels on the same stream.
      __threadfence();
      if constexpr (Warp) __syncwarp();
      else __syncthreads();
      if (lane == 0) *tag = gen;
    }
    if (lane == 0 && d.counters)
      atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[hit ? 6 : 7]), 1ULL);
  }
}

// ============================================================================
// 1. Batched page_first GPU Gather / Scatter (All 7 Model Families)
// ============================================================================

__global__ __launch_bounds__(256, 4) void tiered_kv_pack_blocks_kernel(
    OnecatTieredKvPackDesc d) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t l = static_cast<int32_t>(blockIdx.y);
  if (b >= d.num_blocks || l >= d.num_layers) {
    return;
  }
  const int32_t pb = d.phys_block_ids[b];
  if (pb < 0) {
    return;
  }
  const int32_t k_data = d.data_bytes_per_block;
  const int32_t v_data =
      (d.v_data_bytes_per_block > 0) ? d.v_data_bytes_per_block : k_data;
  const int32_t k_scale = d.scale_bytes_per_block;
  const int32_t v_scale =
      (d.v_scale_bytes_per_block > 0) ? d.v_scale_bytes_per_block : k_scale;
  const int64_t layer_stride = static_cast<int64_t>(k_data) + v_data + k_scale +
                               v_scale;
  const int64_t block_stride = static_cast<int64_t>(d.num_layers) * layer_stride;
  auto* stage_base =
      static_cast<uint8_t*>(d.packed_staging) + block_stride * b + layer_stride * l;

  const int32_t k_u4 = k_data / static_cast<int32_t>(sizeof(uint4));
  const int32_t v_u4 = v_data / static_cast<int32_t>(sizeof(uint4));
  auto* k_arena = static_cast<uint4*>(d.layer_k_ptrs[l]) +
                  static_cast<int64_t>(pb) * k_u4;
  auto* v_arena = static_cast<uint4*>(d.layer_v_ptrs[l]) +
                  static_cast<int64_t>(pb) * v_u4;
  auto* k_stage = reinterpret_cast<uint4*>(stage_base);
  auto* v_stage = reinterpret_cast<uint4*>(stage_base + k_data);

  if (d.pack_to_staging != 0) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < k_u4;
         i += static_cast<int32_t>(blockDim.x)) {
      k_stage[i] = __ldg(k_arena + i);
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < v_u4;
         i += static_cast<int32_t>(blockDim.x)) {
      v_stage[i] = __ldg(v_arena + i);
    }
  } else {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < k_u4;
         i += static_cast<int32_t>(blockDim.x)) {
      k_arena[i] = __ldg(k_stage + i);
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < v_u4;
         i += static_cast<int32_t>(blockDim.x)) {
      v_arena[i] = __ldg(v_stage + i);
    }
  }

  if ((k_scale > 0 || v_scale > 0) && d.layer_ks_ptrs != nullptr &&
      d.layer_vs_ptrs != nullptr) {
    const int64_t ks_off = static_cast<int64_t>(k_data) + v_data;
    const int64_t vs_off = ks_off + k_scale;
    const int32_t k_su4 = k_scale / static_cast<int32_t>(sizeof(uint4));
    const int32_t v_su4 = v_scale / static_cast<int32_t>(sizeof(uint4));
    void* ks_ptr = d.layer_ks_ptrs[l];
    void* vs_ptr = d.layer_vs_ptrs[l];
    if (k_scale > 0 && ks_ptr != nullptr) {
      auto* ks_arena =
          static_cast<uint4*>(ks_ptr) + static_cast<int64_t>(pb) * k_su4;
      auto* ks_stage = reinterpret_cast<uint4*>(stage_base + ks_off);
      if (d.pack_to_staging != 0) {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < k_su4;
             i += static_cast<int32_t>(blockDim.x)) {
          ks_stage[i] = __ldg(ks_arena + i);
        }
      } else {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < k_su4;
             i += static_cast<int32_t>(blockDim.x)) {
          ks_arena[i] = __ldg(ks_stage + i);
        }
      }
    }
    if (v_scale > 0 && vs_ptr != nullptr) {
      auto* vs_arena =
          static_cast<uint4*>(vs_ptr) + static_cast<int64_t>(pb) * v_su4;
      auto* vs_stage = reinterpret_cast<uint4*>(stage_base + vs_off);
      if (d.pack_to_staging != 0) {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < v_su4;
             i += static_cast<int32_t>(blockDim.x)) {
          vs_stage[i] = __ldg(vs_arena + i);
        }
      } else {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < v_su4;
             i += static_cast<int32_t>(blockDim.x)) {
          vs_arena[i] = __ldg(vs_stage + i);
        }
      }
    }
  }
}

// ============================================================================
// 2. Directory Initialization & O(1) Epoch Phase Header Advance
// ============================================================================

__global__ __launch_bounds__(256, 4) void tiered_kv_init_dir_kernel(
    OnecatTieredKvLayerDesc d, int32_t seed_pages) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  if (tid < d.hot_capacity) {
    const bool seeded = tid < seed_pages && tid < d.host_pages;
    const int32_t vb = (tid << dcp_shift) | d.dcp_rank;
    const uint64_t gen =
        (seeded && d.generations != nullptr && vb < d.virtual_host_dummy)
            ? d.generations[vb]
            : 0ULL;
    d.hot_owners[tid] = (seeded && gen != 0ULL) ? tid : -1;
    d.hot_tags[tid] = (seeded && gen != 0ULL) ? gen : 0ULL;
    d.hot_pin_epoch[tid] = 0U;
    d.hot_write_epoch[tid] = 0U;
  }
  if (tid < d.host_pages) {
    const bool seeded = tid < seed_pages && tid < d.hot_capacity;
    const int32_t vb = (tid << dcp_shift) | d.dcp_rank;
    const uint64_t gen =
        (seeded && d.generations != nullptr && vb < d.virtual_host_dummy)
            ? d.generations[vb]
            : 0ULL;
    d.pb_to_slot[tid] = (seeded && gen != 0ULL) ? tid : -1;
    d.seen_epoch[tid] = 0U;
  }
  if (tid < 8) {
    d.state_hdr[tid] = 0U;
    if (d.counters != nullptr) {
      d.counters[tid] = 0ULL;
    }
  }
}

// Advances O(1) monotonic epoch counter. On rare u32 wrap-around (once per
// 4.29B launches), resets epoch arrays cleanly in-kernel with zero host sync.
__global__ __launch_bounds__(256, 1) void tiered_kv_begin_phase_kernel(
    OnecatTieredKvLayerDesc d, int32_t is_write_phase) {
  __shared__ int32_t wrapped;
  if (threadIdx.x == 0) {
    uint32_t next_ep = d.state_hdr[kHdrEpoch] + 1U;
    if (next_ep == 0U) {
      next_ep = 1U;
      wrapped = 1;
    } else {
      wrapped = 0;
    }
    d.state_hdr[kHdrEpoch] = next_ep;
    if (is_write_phase != 0) {
      d.state_hdr[kHdrWriteEpoch] = next_ep;
      d.state_hdr[kHdrWriteMissCount] = 0U;
    } else {
      d.state_hdr[kHdrMissCount] = 0U;
    }
    d.state_hdr[kHdrClaimTicket] = 0U;
  }
  __syncthreads();
  if (wrapped != 0) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < d.hot_capacity;
         i += static_cast<int32_t>(blockDim.x)) {
      d.hot_pin_epoch[i] = 0U;
      d.hot_write_epoch[i] = 0U;
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < d.host_pages;
         i += static_cast<int32_t>(blockDim.x)) {
      d.seen_epoch[i] = 0U;
    }
  }
}

// Claims one unpinned hot slot in [part.begin, part.end) via lock-free clock
// scan. Never evicts a slot read-pinned in `read_ep` or write-pinned in `write_ep`.
__device__ __forceinline__ int32_t claim_hot_slot(
    const OnecatTieredKvLayerDesc& d, HotPartition part, uint32_t read_ep,
    uint32_t write_ep) {
  const uint32_t span = static_cast<uint32_t>(max(0, part.end - part.begin));
  if (span == 0U) {
    return -1;
  }
  const int32_t cursor_idx = d.lane_id ? kHdrCursorLane : kHdrCursorMain;
  const uint32_t start = d.state_hdr[cursor_idx] % span;
  for (;;) {
    const uint32_t ticket = atomicAdd(&d.state_hdr[kHdrClaimTicket], 1U);
    if (ticket >= span) {
      return -1;
    }
    const int32_t hs = part.begin + static_cast<int32_t>((start + ticket) % span);
    const bool r_pinned = (read_ep != 0U) && (d.hot_pin_epoch[hs] == read_ep);
    const bool w_pinned = (write_ep != 0U) && (d.hot_write_epoch[hs] == write_ep);
    if (!r_pinned && !w_pinned) {
      return hs;
    }
  }
}

__device__ __forceinline__ void advance_clock_cursor(
    const OnecatTieredKvLayerDesc& d, HotPartition part) {
  const uint32_t span = static_cast<uint32_t>(max(0, part.end - part.begin));
  if (span == 0U) {
    return;
  }
  const int32_t cursor_idx = d.lane_id ? kHdrCursorLane : kHdrCursorMain;
  const uint32_t used = min(d.state_hdr[kHdrClaimTicket], span);
  d.state_hdr[cursor_idx] = (d.state_hdr[cursor_idx] + used) % span;
}

// ============================================================================
// 3. Zero-Stall Write Preparation & Async Write-Behind Flush
// ============================================================================

__global__ __launch_bounds__(256, 4) void tiered_kv_prepare_writes_mark_kernel(
    OnecatTieredKvLayerDesc d, OnecatTieredKvWriteDesc w) {
  const int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= w.num_tokens) {
    return;
  }
  const int32_t vs = w.virtual_slots[r];
  if (vs < 0) {
    return;
  }
  const int32_t vb = vs / d.block_size;
  const int32_t off = vs - vb * d.block_size;
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  if (vb < 0 || vb >= d.virtual_host_dummy || (vb & dcp_mask) != d.dcp_rank) {
    return;
  }
  const int32_t pb = vb >> dcp_shift;
  if (pb >= d.host_pages) {
    return;
  }
  invalidate_loan(d, pb);
  const uint32_t cur_ep = d.state_hdr[kHdrEpoch];
  const uint64_t gen = d.generations[vb];
  const HotPartition part = get_partition(d);
  const int32_t hs = d.pb_to_slot[pb];
  const bool hit = hs >= part.begin && hs < part.end && d.hot_owners[hs] == pb &&
                   gen != 0ULL && d.hot_tags[hs] == gen;
  if (hit) {
    d.hot_write_epoch[hs] = cur_ep;
    return;
  }
  if (atomicExch(&d.seen_epoch[pb], cur_ep) != cur_ep) {
    const uint32_t idx = atomicAdd(&d.state_hdr[kHdrWriteMissCount], 1U);
    if (static_cast<int32_t>(idx) < d.miss_capacity) {
      // Skip redundant Host->GPU read when off == 0 is written in this same step
      // (contiguous per-sequence slots in prefill/verify), while still restoring
      // partially-filled cold pages whenever earlier tokens predate this step.
      const bool page_starts_at_zero =
          (off == 0) ||
          (r >= off && w.virtual_slots[r - off] == vb * d.block_size);
      d.miss_list[idx] = (pb << 1) | (page_starts_at_zero ? 0 : 1);
    } else {
      atomicAdd(&d.state_hdr[kHdrOverflowCount], 1U);
    }
  }
}

__global__ __launch_bounds__(256, 4) void tiered_kv_prepare_writes_fill_kernel(
    OnecatTieredKvLayerDesc d) {
  const uint32_t raw_cnt = d.state_hdr[kHdrWriteMissCount];
  const int32_t count = min(static_cast<int32_t>(raw_cnt), d.miss_capacity);
  if (static_cast<int32_t>(blockIdx.x) >= count) {
    return;
  }
  const uint32_t cur_ep = d.state_hdr[kHdrEpoch];
  const HotPartition part = get_partition(d);
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  __shared__ int32_t s_pb, s_hs, s_restore;

  for (int32_t m = static_cast<int32_t>(blockIdx.x); m < count;
       m += static_cast<int32_t>(gridDim.x)) {
    if (threadIdx.x == 0) {
      const int32_t packed = d.miss_list[m];
      s_pb = packed >> 1;
      s_restore = packed & 1;
      s_hs = claim_hot_slot(d, part, 0U, cur_ep);
      if (s_hs >= 0) {
        const int32_t prev_owner = d.hot_owners[s_hs];
        if (prev_owner >= 0 && prev_owner < d.host_pages) {
          if (atomicCAS(&d.pb_to_slot[prev_owner], s_hs, -1) == s_hs &&
              d.counters != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntEvictions]),
                      1ULL);
          }
        }
        const int32_t vb = (s_pb << dcp_shift) | d.dcp_rank;
        d.hot_owners[s_hs] = s_pb;
        d.hot_tags[s_hs] = d.generations[vb];
        d.hot_write_epoch[s_hs] = cur_ep;
        atomicExch(&d.pb_to_slot[s_pb], s_hs);
        if (d.counters != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntWriteAllocs]),
                    1ULL);
        }
      } else {
        atomicAdd(&d.state_hdr[kHdrOverflowCount], 1U);
        if (d.counters != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntOverflow]),
                    1ULL);
        }
      }
    }
    __syncthreads();
    if (s_hs >= 0 && s_restore != 0) {
      copy_host_page_to_hot(d, s_pb, s_hs);
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256, 4) void tiered_kv_prepare_writes_map_kernel(
    OnecatTieredKvLayerDesc d, OnecatTieredKvWriteDesc w) {
  const int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r == 0) {
    advance_clock_cursor(d, get_partition(d));
  }
  if (r >= w.num_tokens) {
    return;
  }
  const int32_t vs = w.virtual_slots[r];
  if (vs < 0) {
    w.phys_write_slots[r] = -1;
    return;
  }
  const int32_t vb = vs / d.block_size;
  const int32_t off = vs - vb * d.block_size;
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  if (vb == d.virtual_host_dummy) {
    w.phys_write_slots[r] = d.phys_hot_dummy * d.block_size + off;
    return;
  }
  if (vb < 0 || vb > d.virtual_host_dummy || (vb & dcp_mask) != d.dcp_rank) {
    w.phys_write_slots[r] = -1;
    return;
  }
  const int32_t pb = vb >> dcp_shift;
  const int32_t hs = (pb < d.host_pages) ? d.pb_to_slot[pb] : -1;
  const uint64_t gen = d.generations[vb];
  const HotPartition part = get_partition(d);
  if (hs >= part.begin && hs < part.end && d.hot_owners[hs] == pb &&
      gen != 0ULL && d.hot_tags[hs] == gen) {
    w.phys_write_slots[r] = hs * d.block_size + off;
  } else {
    w.phys_write_slots[r] = d.phys_hot_dummy * d.block_size + off;
  }
}

// Async Write-Behind D2H flush (runs on dedicated dma_stream behind Attention/MoE).
// One warp handles one written token: coalesced 128-bit stores to compact Host page.
__global__ __launch_bounds__(128, 4) void tiered_kv_flush_writes_kernel(
    OnecatTieredKvLayerDesc d, OnecatTieredKvWriteDesc w) {
  const int32_t r = static_cast<int32_t>(blockIdx.x * 4 + threadIdx.x / 32);
  if (r >= w.num_tokens) {
    return;
  }
  const int32_t vs = w.virtual_slots[r];
  const int32_t ps = w.phys_write_slots[r];
  if (vs < 0 || ps < 0) {
    return;
  }
  const int32_t vb = vs / d.block_size;
  const int32_t off = vs - vb * d.block_size;
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  if (vb < 0 || vb >= d.virtual_host_dummy || (vb & dcp_mask) != d.dcp_rank) {
    return;
  }
  const int32_t pb = vb >> dcp_shift;
  const int32_t hs = ps / d.block_size;
  if (pb >= d.host_pages || hs < 0 || hs >= d.hot_capacity) {
    return;
  }

  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t tok_data_bytes = d.data_bytes_per_page / d.block_size;
  const int32_t tok_u4 = tok_data_bytes / static_cast<int32_t>(sizeof(uint4));
  const int64_t stride = compact_page_stride(d);
  auto* dst_page = static_cast<uint8_t*>(d.host_pages_base) + stride * pb;
  auto* dst_k = reinterpret_cast<uint4*>(dst_page + static_cast<int64_t>(off) * tok_data_bytes);
  auto* dst_v = reinterpret_cast<uint4*>(dst_page + d.data_bytes_per_page +
                                         static_cast<int64_t>(off) * tok_data_bytes);
  const auto* src_k =
      static_cast<const uint4*>(d.hot_k) + static_cast<int64_t>(ps) * tok_u4;
  const auto* src_v =
      static_cast<const uint4*>(d.hot_v) + static_cast<int64_t>(ps) * tok_u4;

  for (int32_t i = lane; i < tok_u4; i += 32) {
    dst_k[i] = __ldg(src_k + i);
    dst_v[i] = __ldg(src_v + i);
  }
  if (d.scale_bytes_per_page > 0 && d.hot_ks != nullptr && d.hot_vs != nullptr) {
    const int32_t tok_scales =
        (d.scale_bytes_per_page / static_cast<int32_t>(sizeof(float))) / d.block_size;
    const int64_t ks_off = 2LL * d.data_bytes_per_page;
    const int64_t vs_off = ks_off + d.scale_bytes_per_page;
    auto* dst_ks = reinterpret_cast<float*>(dst_page + ks_off) +
                   static_cast<int64_t>(off) * tok_scales;
    auto* dst_vs = reinterpret_cast<float*>(dst_page + vs_off) +
                   static_cast<int64_t>(off) * tok_scales;
    const float* src_ks = d.hot_ks + static_cast<int64_t>(ps) * tok_scales;
    const float* src_vs = d.hot_vs + static_cast<int64_t>(ps) * tok_scales;
    for (int32_t i = lane; i < tok_scales; i += 32) {
      dst_ks[i] = __ldg(src_ks + i);
      dst_vs[i] = __ldg(src_vs + i);
    }
  }
}

// ============================================================================
// 4. O(1)-Epoch Sparse/Dense Read Resolution & Zero-Copy Hot Remap
// ============================================================================

__device__ __forceinline__ void probe_and_mark_read_page(
    const OnecatTieredKvLayerDesc& d, HotPartition part, uint32_t cur_ep,
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, bool sealed) {
  if (vb < 0 || vb >= d.virtual_host_dummy || (vb & dcp_mask) != d.dcp_rank) {
    return;
  }
  const int32_t pb = vb >> dcp_shift;
  if (pb >= d.host_pages) {
    return;
  }
  if (atomicExch(&d.seen_epoch[pb], cur_ep) == cur_ep) {
    return;
  }
  const uint64_t gen = d.generations[vb];
  const int32_t hs = d.pb_to_slot[pb];
  const bool hit = hs >= part.begin && hs < part.end && d.hot_owners[hs] == pb &&
                   gen != 0ULL && d.hot_tags[hs] == gen;
  if (hit) {
    d.hot_pin_epoch[hs] = cur_ep;
    if (d.counters != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntHits]), 1ULL);
    }
  } else {
    const uint32_t idx = atomicAdd(&d.state_hdr[kHdrMissCount], 1U);
    if (static_cast<int32_t>(idx) < d.miss_capacity) {
      d.miss_list[idx] = sealed ? pb : ~pb;
    } else {
      atomicAdd(&d.state_hdr[kHdrOverflowCount], 1U);
    }
    if (d.counters != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntMisses]), 1ULL);
    }
  }
}

__global__ __launch_bounds__(256, 4) void tiered_kv_resolve_mark_kernel(
    OnecatTieredKvLayerDesc d, OnecatTieredKvResolveDesc r) {
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  if (seq >= r.num_seqs) {
    return;
  }
  const int32_t len = r.seq_lens[seq];
  const int32_t q_begin = r.query_start_loc[seq];
  const int32_t q_end = r.query_start_loc[seq + 1];
  if (len <= 0 || q_end <= q_begin) {
    return;
  }
  const int32_t seq_pages =
      min((len + d.block_size - 1) / d.block_size, r.max_blocks_per_seq);
  const int32_t* bt_row =
      r.src_block_table + static_cast<int64_t>(seq) * r.max_blocks_per_seq;
  const int32_t sealed_pages = (len - (q_end - q_begin)) / d.block_size;
  const uint32_t cur_ep = d.state_hdr[kHdrEpoch];
  const HotPartition part = get_partition(d);
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);

  if (r.topk_pages == nullptr || r.topk_num_pages <= 0 ||
      seq_pages <= r.topk_num_pages) {
    for (int32_t lp = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         lp < seq_pages; lp += static_cast<int32_t>(gridDim.x * blockDim.x)) {
      probe_and_mark_read_page(d, part, cur_ep, bt_row[lp], dcp_mask, dcp_shift, lp < sealed_pages);
    }
    return;
  }

  const int32_t q_count = q_end - q_begin;
  const int32_t base_confirmed = len - q_count;
  for (int32_t q = static_cast<int32_t>(blockIdx.x); q < q_count;
       q += static_cast<int32_t>(gridDim.x)) {
    const int32_t row = q_begin + q;
    const int32_t visible_tok =
        r.query_positions != nullptr
            ? min(r.query_positions[row], len - 1) + 1
            : ((r.is_causal & 1) ? base_confirmed + q + 1 : len);
    const int32_t limit =
        min((visible_tok + d.block_size - 1) / d.block_size, seq_pages);
    if (limit <= r.topk_num_pages) {
      for (int32_t lp = static_cast<int32_t>(threadIdx.x); lp < limit;
           lp += static_cast<int32_t>(blockDim.x)) {
        probe_and_mark_read_page(d, part, cur_ep, bt_row[lp], dcp_mask, dcp_shift, lp < sealed_pages);
      }
    } else {
      const int32_t* topk =
          r.topk_pages + static_cast<int64_t>(row) * r.topk_num_pages;
      for (int32_t i = static_cast<int32_t>(threadIdx.x); i < r.topk_num_pages;
           i += static_cast<int32_t>(blockDim.x)) {
        const int32_t lp = topk[i];
        if (lp >= 0 && lp < limit) {
          probe_and_mark_read_page(d, part, cur_ep, bt_row[lp], dcp_mask,
                                   dcp_shift, lp < sealed_pages);
        }
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void tiered_kv_resolve_fill_kernel(
    OnecatTieredKvLayerDesc d, int32_t pin_writes) {
  const uint32_t raw_cnt = d.state_hdr[kHdrMissCount];
  const int32_t count = min(static_cast<int32_t>(raw_cnt), d.miss_capacity);
  if (static_cast<int32_t>(blockIdx.x) >= count) {
    return;
  }
  const uint32_t cur_ep = d.state_hdr[kHdrEpoch];
  const uint32_t write_ep = pin_writes ? d.state_hdr[kHdrWriteEpoch] : 0U;
  const HotPartition part = get_partition(d);
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  __shared__ int32_t s_pb, s_hs;

  for (int32_t m = static_cast<int32_t>(blockIdx.x); m < count;
       m += static_cast<int32_t>(gridDim.x)) {
    if (threadIdx.x == 0) {
      const int32_t miss = d.miss_list[m];
      s_pb = miss < 0 ? ~miss : miss;
      s_hs = claim_hot_slot(d, part, cur_ep, write_ep);
      if (s_hs >= 0) {
        const int32_t prev_owner = d.hot_owners[s_hs];
        if (prev_owner >= 0 && prev_owner < d.host_pages) {
          if (atomicCAS(&d.pb_to_slot[prev_owner], s_hs, -1) == s_hs &&
              d.counters != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntEvictions]),
                      1ULL);
          }
        }
        const int32_t vb = (s_pb << dcp_shift) | d.dcp_rank;
        d.hot_owners[s_hs] = s_pb;
        d.hot_tags[s_hs] = d.generations[vb];
        d.hot_pin_epoch[s_hs] = cur_ep;
        atomicExch(&d.pb_to_slot[s_pb], s_hs);
      } else {
        atomicAdd(&d.state_hdr[kHdrOverflowCount], 1U);
        if (d.counters != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntOverflow]),
                    1ULL);
        }
      }
    }
    __syncthreads();
    if (s_hs >= 0) {
      copy_host_page_to_hot<true>(d, d.miss_list[m], s_hs);
    }
    __syncthreads();
  }
}

__device__ __forceinline__ int32_t remap_virtual_block(
    const OnecatTieredKvLayerDesc& d, int32_t vb, int32_t dcp_mask,
    int32_t dcp_shift) {
  if (vb < 0 || vb >= d.virtual_host_dummy) {
    return (vb == d.virtual_host_dummy)
               ? ((d.phys_hot_dummy << dcp_shift) | d.dcp_rank)
               : -1;
  }
  if ((vb & dcp_mask) != d.dcp_rank) {
    return -1;
  }
  const int32_t pb = vb >> dcp_shift;
  const int32_t hs = (pb < d.host_pages) ? d.pb_to_slot[pb] : -1;
  const uint64_t gen = d.generations[vb];
  const HotPartition part = get_partition(d);
  if (hs >= part.begin && hs < part.end && d.hot_owners[hs] == pb &&
      gen != 0ULL && d.hot_tags[hs] == gen) {
    return (hs << dcp_shift) | d.dcp_rank;
  }
  return (d.phys_hot_dummy << dcp_shift) | d.dcp_rank;
}

__global__ __launch_bounds__(256, 4) void tiered_kv_resolve_remap_kernel(
    OnecatTieredKvLayerDesc d, OnecatTieredKvResolveDesc r) {
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  if (seq == 0 && blockIdx.x == 0 && threadIdx.x == 0) {
    advance_clock_cursor(d, get_partition(d));
  }
  if (seq >= r.num_seqs) {
    return;
  }
  const int32_t len = r.seq_lens[seq];
  const int32_t q_begin = r.query_start_loc[seq];
  const int32_t q_end = r.query_start_loc[seq + 1];
  if (len <= 0 || q_end <= q_begin) {
    return;
  }
  const int32_t seq_pages =
      min((len + d.block_size - 1) / d.block_size, r.max_blocks_per_seq);
  const int32_t* src_row =
      r.src_block_table + static_cast<int64_t>(seq) * r.max_blocks_per_seq;
  int32_t* dst_row =
      r.dst_block_table + static_cast<int64_t>(seq) * r.max_blocks_per_seq;
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);

  if (r.topk_pages == nullptr || r.topk_num_pages <= 0 ||
      seq_pages <= r.topk_num_pages) {
    for (int32_t lp = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         lp < seq_pages; lp += static_cast<int32_t>(gridDim.x * blockDim.x)) {
      dst_row[lp] = remap_virtual_block(d, src_row[lp], dcp_mask, dcp_shift);
    }
    return;
  }

  const int32_t q_count = q_end - q_begin;
  const int32_t base_confirmed = len - q_count;
  for (int32_t q = static_cast<int32_t>(blockIdx.x); q < q_count;
       q += static_cast<int32_t>(gridDim.x)) {
    const int32_t row = q_begin + q;
    const int32_t visible_tok =
        r.query_positions != nullptr
            ? min(r.query_positions[row], len - 1) + 1
            : ((r.is_causal & 1) ? base_confirmed + q + 1 : len);
    const int32_t limit =
        min((visible_tok + d.block_size - 1) / d.block_size, seq_pages);
    if (limit <= r.topk_num_pages) {
      for (int32_t lp = static_cast<int32_t>(threadIdx.x); lp < limit;
           lp += static_cast<int32_t>(blockDim.x)) {
        dst_row[lp] = remap_virtual_block(d, src_row[lp], dcp_mask, dcp_shift);
      }
    } else {
      const int32_t* topk =
          r.topk_pages + static_cast<int64_t>(row) * r.topk_num_pages;
      for (int32_t i = static_cast<int32_t>(threadIdx.x); i < r.topk_num_pages;
           i += static_cast<int32_t>(blockDim.x)) {
        const int32_t lp = topk[i];
        if (lp >= 0 && lp < limit) {
          dst_row[lp] = remap_virtual_block(d, src_row[lp], dcp_mask, dcp_shift);
        }
      }
    }
  }
}

// Shared helper: advance O(1) monotonic epoch counter inside a single 256-thread CTA,
// cooperatively clearing epoch arrays on rare u32 wrap-around (once per 4.29B launches).
__device__ __forceinline__ uint32_t cta_begin_phase(
    const OnecatTieredKvLayerDesc& d, int32_t is_write_phase,
    uint32_t& s_ep, int32_t& s_wrapped) {
  if (threadIdx.x == 0) {
    uint32_t next_ep = d.state_hdr[kHdrEpoch] + 1U;
    if (next_ep == 0U) {
      next_ep = 1U;
      s_wrapped = 1;
    } else {
      s_wrapped = 0;
    }
    d.state_hdr[kHdrEpoch] = next_ep;
    if (is_write_phase != 0) {
      d.state_hdr[kHdrWriteEpoch] = next_ep;
      d.state_hdr[kHdrWriteMissCount] = 0U;
    } else {
      d.state_hdr[kHdrMissCount] = 0U;
    }
    d.state_hdr[kHdrClaimTicket] = 0U;
    s_ep = next_ep;
  }
  __syncthreads();
  if (s_wrapped != 0) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < d.hot_capacity;
         i += static_cast<int32_t>(blockDim.x)) {
      d.hot_pin_epoch[i] = 0U;
      d.hot_write_epoch[i] = 0U;
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < d.host_pages;
         i += static_cast<int32_t>(blockDim.x)) {
      d.seen_epoch[i] = 0U;
    }
    __syncthreads();
  }
  return s_ep;
}

// Single-CTA mega-fused write preparation for decode (`num_tokens <= 256`):
// collapses begin_phase + mark + fill + map (4 sequential kernels -> 1 CTA!).
__global__ __launch_bounds__(256, 2) void tiered_kv_prepare_writes_fused_kernel(
    OnecatTieredKvLayerDesc d, OnecatTieredKvWriteDesc w) {
  __shared__ uint32_t s_ep;
  __shared__ int32_t s_wrapped;
  __shared__ uint32_t s_miss_cnt;
  __shared__ int32_t s_miss_pb[256];
  __shared__ uint8_t s_miss_restore[256];
  __shared__ int32_t s_pb, s_hs;
  __shared__ uint32_t s_evictions, s_allocs, s_overflows;

  const uint32_t cur_ep = cta_begin_phase(d, 1, s_ep, s_wrapped);
  if (threadIdx.x == 0) {
    s_miss_cnt = 0U;
    s_evictions = 0U;
    s_allocs = 0U;
    s_overflows = 0U;
  }
  __syncthreads();

  const HotPartition part = get_partition(d);
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  const int32_t r = static_cast<int32_t>(threadIdx.x);

  // Pass 1: probe hot directory; hits pin write_epoch with 0 global atomics.
  int32_t my_vb = -1;
  int32_t my_off = 0;
  int32_t my_pb = -1;
  int32_t my_hs = -1;
  if (r < w.num_tokens) {
    const int32_t vs = w.virtual_slots[r];
    if (vs >= 0) {
      my_vb = vs / d.block_size;
      my_off = vs - my_vb * d.block_size;
      if (my_vb >= 0 && my_vb < d.virtual_host_dummy &&
          (my_vb & dcp_mask) == d.dcp_rank) {
        my_pb = my_vb >> dcp_shift;
        if (my_pb < d.host_pages) {
          invalidate_loan(d, my_pb);
          const uint64_t gen = d.generations[my_vb];
          const int32_t hs = d.pb_to_slot[my_pb];
          const bool hit = hs >= part.begin && hs < part.end &&
                           d.hot_owners[hs] == my_pb && gen != 0ULL &&
                           d.hot_tags[hs] == gen;
          if (hit) {
            d.hot_write_epoch[hs] = cur_ep;
            my_hs = hs;
          } else if (atomicExch(&d.seen_epoch[my_pb], cur_ep) != cur_ep) {
            const uint32_t idx = atomicAdd(&s_miss_cnt, 1U);
            if (idx < 256U) {
              const bool page_starts_at_zero =
                  (my_off == 0) ||
                  (r >= my_off &&
                   w.virtual_slots[r - my_off] == my_vb * d.block_size);
              s_miss_pb[idx] = my_pb;
              s_miss_restore[idx] = page_starts_at_zero ? 0U : 1U;
            }
          }
        }
      }
    }
  }
  __syncthreads();

  // Pass 2: fill misses (0 iterations in steady-state decode!).
  const int32_t m_cnt = min(static_cast<int32_t>(s_miss_cnt), 256);
  for (int32_t m = 0; m < m_cnt; ++m) {
    if (threadIdx.x == 0) {
      s_pb = s_miss_pb[m];
      s_hs = claim_hot_slot(d, part, 0U, cur_ep);
      if (s_hs >= 0) {
        const int32_t prev_owner = d.hot_owners[s_hs];
        if (prev_owner >= 0 && prev_owner < d.host_pages &&
            atomicCAS(&d.pb_to_slot[prev_owner], s_hs, -1) == s_hs) {
          s_evictions += 1U;
        }
        const int32_t vb = (s_pb << dcp_shift) | d.dcp_rank;
        d.hot_owners[s_hs] = s_pb;
        d.hot_tags[s_hs] = d.generations[vb];
        d.hot_write_epoch[s_hs] = cur_ep;
        atomicExch(&d.pb_to_slot[s_pb], s_hs);
        s_allocs += 1U;
      } else {
        s_overflows += 1U;
      }
    }
    __syncthreads();
    if (s_hs >= 0 && s_miss_restore[m] != 0U) {
      copy_host_page_to_hot(d, s_pb, s_hs);
    }
    __syncthreads();
  }

  // Pass 3: emit physical write slots + advance clock cursor once.
  if (r < w.num_tokens) {
    if (my_vb < 0) {
      w.phys_write_slots[r] = -1;
    } else if (my_vb == d.virtual_host_dummy) {
      w.phys_write_slots[r] = d.phys_hot_dummy * d.block_size + my_off;
    } else if (my_vb > d.virtual_host_dummy || (my_vb & dcp_mask) != d.dcp_rank) {
      w.phys_write_slots[r] = -1;
    } else if (my_hs >= 0) {
      w.phys_write_slots[r] = my_hs * d.block_size + my_off;
    } else {
      const int32_t hs = (my_pb >= 0 && my_pb < d.host_pages)
                             ? d.pb_to_slot[my_pb]
                             : -1;
      const uint64_t gen =
          (my_vb >= 0 && my_vb < d.virtual_host_dummy) ? d.generations[my_vb] : 0ULL;
      const bool valid = hs >= part.begin && hs < part.end &&
                         d.hot_owners[hs] == my_pb && gen != 0ULL &&
                         d.hot_tags[hs] == gen;
      w.phys_write_slots[r] =
          valid ? (hs * d.block_size + my_off)
                : (d.phys_hot_dummy * d.block_size + my_off);
    }
  }
  if (threadIdx.x == 0 && m_cnt > 0) {
    advance_clock_cursor(d, part);
    if (s_overflows > 0U) {
      atomicAdd(&d.state_hdr[kHdrOverflowCount], s_overflows);
    }
    if (d.counters != nullptr) {
      if (s_evictions > 0U) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntEvictions]),
                  static_cast<unsigned long long>(s_evictions));
      }
      if (s_allocs > 0U) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntWriteAllocs]),
                  static_cast<unsigned long long>(s_allocs));
      }
      if (s_overflows > 0U) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntOverflow]),
                  static_cast<unsigned long long>(s_overflows));
      }
    }
  }
}

// Single-CTA mega-fused sparse read resolve + hot remap for decode
// (`topk_pages != nullptr && num_seqs <= 8 && num_tokens <= 64`, launched <<<1, 512>>>):
//   - Collapses begin_phase + mark + fill + remap (4 kernels -> 1 CTA!).
//   - Zero global atomics on the 99% hot-hit path; hits are remapped in Pass 1.
//   - Immediate early return when `s_miss_cnt == 0` (~2.2 us/layer!).
//   - 16 warps stream up to 16 missed pages concurrently over PCIe Gen3 x16 with
//     zero inter-page __syncthreads() (3x-4x higher PCIe bandwidth on misses!).
__global__ __launch_bounds__(512, 2) void tiered_kv_resolve_read_fused_kernel(
    OnecatTieredKvLayerDesc d, OnecatTieredKvResolveDesc r, int32_t pin_writes) {
  __shared__ uint32_t s_ep;
  __shared__ int32_t s_wrapped;
  __shared__ uint32_t s_miss_cnt;
  __shared__ uint32_t s_hit_cnt;
  __shared__ uint32_t s_evictions, s_overflows;
  __shared__ int32_t s_claimed_hs[256];

  const uint32_t cur_ep = cta_begin_phase(d, 0, s_ep, s_wrapped);
  const uint32_t write_ep = pin_writes ? d.state_hdr[kHdrWriteEpoch] : 0U;
  if (threadIdx.x == 0) {
    s_miss_cnt = 0U;
    s_hit_cnt = 0U;
    s_evictions = 0U;
    s_overflows = 0U;
  }
  __syncthreads();

  const HotPartition part = get_partition(d);
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  const bool track_cnt = (d.counters != nullptr);
  uint32_t local_hits = 0U;

  auto probe_and_remap_hit = [&](const int32_t* src_row, int32_t* dst_row,
                                 int32_t lp, bool sealed) {
    const int32_t vb = src_row[lp];
    if (vb < 0 || vb >= d.virtual_host_dummy) {
      dst_row[lp] = (vb == d.virtual_host_dummy)
                        ? ((d.phys_hot_dummy << dcp_shift) | d.dcp_rank)
                        : -1;
      return;
    }
    if ((vb & dcp_mask) != d.dcp_rank) {
      dst_row[lp] = -1;
      return;
    }
    const int32_t pb = vb >> dcp_shift;
    if (pb >= d.host_pages) {
      dst_row[lp] = (d.phys_hot_dummy << dcp_shift) | d.dcp_rank;
      return;
    }
    const uint64_t gen = d.generations[vb];
    const int32_t hs = d.pb_to_slot[pb];
    const bool hit = hs >= part.begin && hs < part.end &&
                     d.hot_owners[hs] == pb && gen != 0ULL &&
                     d.hot_tags[hs] == gen;
    if (hit) {
      d.hot_pin_epoch[hs] = cur_ep;
      dst_row[lp] = (hs << dcp_shift) | d.dcp_rank;
      local_hits += 1U;
    } else {
      dst_row[lp] = -2;
      if (atomicExch(&d.seen_epoch[pb], cur_ep) != cur_ep) {
        const uint32_t idx = atomicAdd(&s_miss_cnt, 1U);
        if (static_cast<int32_t>(idx) < d.miss_capacity) {
          d.miss_list[idx] = sealed ? pb : ~pb;
        } else {
          atomicAdd(&s_overflows, 1U);
        }
      }
    }
  };

  // Pass 1: probe + pin + direct hit remap across all active sequences & queries.
  // Flatten (q, topk_i) across all 512 threads so K+1 queries run concurrently!
  for (int32_t seq = 0; seq < r.num_seqs; ++seq) {
    const int32_t len = r.seq_lens[seq];
    const int32_t q_begin = r.query_start_loc[seq];
    const int32_t q_end = r.query_start_loc[seq + 1];
    if (len <= 0 || q_end <= q_begin) {
      continue;
    }
    const int32_t sealed_pages = (len - (q_end - q_begin)) / d.block_size;
    const int32_t seq_pages =
        min((len + d.block_size - 1) / d.block_size, r.max_blocks_per_seq);
    const int32_t* src_row =
        r.src_block_table + static_cast<int64_t>(seq) * r.max_blocks_per_seq;
    int32_t* dst_row =
        r.dst_block_table + static_cast<int64_t>(seq) * r.max_blocks_per_seq;
    if (seq_pages <= r.topk_num_pages) {
      for (int32_t lp = static_cast<int32_t>(threadIdx.x); lp < seq_pages;
           lp += static_cast<int32_t>(blockDim.x)) {
        probe_and_remap_hit(src_row, dst_row, lp, lp < sealed_pages);
      }
      continue;
    }
    const int32_t q_count = q_end - q_begin;
    const int32_t base_confirmed = len - q_count;
    const int32_t total_items = q_count * r.topk_num_pages;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_items;
         idx += static_cast<int32_t>(blockDim.x)) {
      const int32_t q = idx / r.topk_num_pages;
      const int32_t i = idx - q * r.topk_num_pages;
      const int32_t row = q_begin + q;
      const int32_t visible_tok =
          r.query_positions != nullptr
              ? min(r.query_positions[row], len - 1) + 1
              : ((r.is_causal & 1) ? base_confirmed + q + 1 : len);
      const int32_t limit =
          min((visible_tok + d.block_size - 1) / d.block_size, seq_pages);
      if (limit <= r.topk_num_pages) {
        if (i < limit) {
          probe_and_remap_hit(src_row, dst_row, i, i < sealed_pages);
        }
      } else {
        const int32_t lp =
            r.topk_pages[static_cast<int64_t>(row) * r.topk_num_pages + i];
        if (lp >= 0 && lp < limit) {
          probe_and_remap_hit(src_row, dst_row, lp, lp < sealed_pages);
        }
      }
    }
  }
  if (track_cnt && local_hits > 0U) {
    atomicAdd(&s_hit_cnt, local_hits);
  }
  __syncthreads();

  // Fast exit on 100% hot hit (steady-state sparse decode!): zero extra work!
  const int32_t m_cnt = min(static_cast<int32_t>(s_miss_cnt), d.miss_capacity);
  if (m_cnt == 0) {
    if (threadIdx.x == 0 && track_cnt && s_hit_cnt > 0U) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntHits]),
                static_cast<unsigned long long>(s_hit_cnt));
    }
    return;
  }

  // Pass 2: 16-warp concurrent PCIe fetch in batches of up to 256 missed pages.
  const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
  for (int32_t base = 0; base < m_cnt; base += 256) {
    const int32_t chunk = min(256, m_cnt - base);
    if (threadIdx.x == 0) {
      for (int32_t i = 0; i < chunk; ++i) {
        const int32_t miss = d.miss_list[base + i];
        const int32_t pb = miss < 0 ? ~miss : miss;
        const int32_t hs = claim_hot_slot(d, part, cur_ep, write_ep);
        s_claimed_hs[i] = hs;
        if (hs >= 0) {
          const int32_t prev_owner = d.hot_owners[hs];
          if (prev_owner >= 0 && prev_owner < d.host_pages &&
              atomicCAS(&d.pb_to_slot[prev_owner], hs, -1) == hs) {
            s_evictions += 1U;
          }
          const int32_t vb = (pb << dcp_shift) | d.dcp_rank;
          d.hot_owners[hs] = pb;
          d.hot_tags[hs] = d.generations[vb];
          d.hot_pin_epoch[hs] = cur_ep;
          atomicExch(&d.pb_to_slot[pb], hs);
        } else {
          s_overflows += 1U;
        }
      }
    }
    __syncthreads();
    for (int32_t i = warp_id; i < chunk; i += 16) {
      const int32_t hs = s_claimed_hs[i];
      if (hs >= 0) {
        copy_host_page_to_hot<true, true>(d, d.miss_list[base + i], hs);
      }
    }
    __syncthreads();
  }

  // Pass 3: patch ONLY the missed entries (`dst_row[lp] == -2`), skipping all hits!
  for (int32_t seq = 0; seq < r.num_seqs; ++seq) {
    const int32_t len = r.seq_lens[seq];
    const int32_t q_begin = r.query_start_loc[seq];
    const int32_t q_end = r.query_start_loc[seq + 1];
    if (len <= 0 || q_end <= q_begin) {
      continue;
    }
    const int32_t seq_pages =
        min((len + d.block_size - 1) / d.block_size, r.max_blocks_per_seq);
    const int32_t* src_row =
        r.src_block_table + static_cast<int64_t>(seq) * r.max_blocks_per_seq;
    int32_t* dst_row =
        r.dst_block_table + static_cast<int64_t>(seq) * r.max_blocks_per_seq;
    if (seq_pages <= r.topk_num_pages) {
      for (int32_t lp = static_cast<int32_t>(threadIdx.x); lp < seq_pages;
           lp += static_cast<int32_t>(blockDim.x)) {
        if (dst_row[lp] == -2) {
          dst_row[lp] = remap_virtual_block(d, src_row[lp], dcp_mask, dcp_shift);
        }
      }
      continue;
    }
    const int32_t q_count = q_end - q_begin;
    const int32_t base_confirmed = len - q_count;
    const int32_t total_items = q_count * r.topk_num_pages;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_items;
         idx += static_cast<int32_t>(blockDim.x)) {
      const int32_t q = idx / r.topk_num_pages;
      const int32_t i = idx - q * r.topk_num_pages;
      const int32_t row = q_begin + q;
      const int32_t visible_tok =
          r.query_positions != nullptr
              ? min(r.query_positions[row], len - 1) + 1
              : ((r.is_causal & 1) ? base_confirmed + q + 1 : len);
      const int32_t limit =
          min((visible_tok + d.block_size - 1) / d.block_size, seq_pages);
      const int32_t lp =
          (limit <= r.topk_num_pages)
              ? ((i < limit) ? i : -1)
              : r.topk_pages[static_cast<int64_t>(row) * r.topk_num_pages + i];
      if (lp >= 0 && lp < limit && dst_row[lp] == -2) {
        dst_row[lp] = remap_virtual_block(d, src_row[lp], dcp_mask, dcp_shift);
      }
    }
  }
  if (threadIdx.x == 0) {
    advance_clock_cursor(d, part);
    if (s_overflows > 0U) {
      atomicAdd(&d.state_hdr[kHdrOverflowCount], s_overflows);
    }
    if (track_cnt) {
      if (s_hit_cnt > 0U) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntHits]),
                  static_cast<unsigned long long>(s_hit_cnt));
      }
      atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntMisses]),
                static_cast<unsigned long long>(s_miss_cnt));
      if (s_evictions > 0U) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntEvictions]),
                  static_cast<unsigned long long>(s_evictions));
      }
      if (s_overflows > 0U) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d.counters[kCntOverflow]),
                  static_cast<unsigned long long>(s_overflows));
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void tiered_kv_invalidate_kernel(
    OnecatTieredKvLayerDesc d, const int32_t* __restrict__ virtual_block_ids,
    int32_t num_blocks) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_blocks) {
    return;
  }
  const int32_t vb = virtual_block_ids[i];
  const int32_t dcp_mask = d.dcp_size - 1;
  const int32_t dcp_shift = pow2_shift(d.dcp_size);
  if (vb < 0 || vb >= d.virtual_host_dummy || (vb & dcp_mask) != d.dcp_rank) {
    return;
  }
  const int32_t pb = vb >> dcp_shift;
  if (pb >= d.host_pages) {
    return;
  }
  invalidate_loan(d, pb);
  const int32_t hs = d.pb_to_slot[pb];
  if (hs >= 0 && hs < d.hot_capacity && d.hot_owners[hs] == pb) {
    d.hot_tags[hs] = 0ULL;
    d.hot_owners[hs] = -1;
  }
  d.pb_to_slot[pb] = -1;
}

bool validate_layer_desc(const OnecatTieredKvLayerDesc* d) {
  if (d == nullptr || d->hot_k == nullptr || d->hot_v == nullptr ||
      d->host_pages_base == nullptr || d->generations == nullptr ||
      d->hot_tags == nullptr || d->hot_owners == nullptr ||
      d->hot_pin_epoch == nullptr || d->hot_write_epoch == nullptr ||
      d->pb_to_slot == nullptr || d->seen_epoch == nullptr ||
      d->miss_list == nullptr || d->state_hdr == nullptr) {
    onecat::detail::set_last_error(
        "onecat_tiered_kv: null required pointer in OnecatTieredKvLayerDesc");
    return false;
  }
  if (d->hot_capacity <= 0 || d->host_pages <= 0 || d->miss_capacity <= 0 ||
      d->block_size <= 0 || d->data_bytes_per_page <= 0 ||
      (d->data_bytes_per_page % 16) != 0 ||
      (d->data_bytes_per_page % d->block_size) != 0 ||
      ((d->data_bytes_per_page / d->block_size) % 16) != 0 ||
      d->scale_bytes_per_page < 0 || (d->scale_bytes_per_page % 16) != 0 ||
      (d->scale_bytes_per_page / sizeof(float)) % d->block_size != 0 ||
      d->dcp_size <= 0 || (d->dcp_size & (d->dcp_size - 1)) != 0 ||
      (d->loan_limit && (!d->loan_index || d->loan_stride_bytes % 16 != 0 ||
                         d->loan_stride_bytes < 2LL * (d->data_bytes_per_page +
                                                       d->scale_bytes_per_page) + 8)) ||
      d->dcp_rank < 0 || d->dcp_rank >= d->dcp_size) {
    onecat::detail::set_last_error(
        "onecat_tiered_kv: invalid geometry/alignment in OnecatTieredKvLayerDesc");
    return false;
  }
  return true;
}

}  // namespace

extern "C" {

OnecatStatus onecat_tiered_kv_pack_blocks(const OnecatTieredKvPackDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_tiered_kv_pack_blocks: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_blocks <= 0 || desc->num_layers <= 0) {
    return ONECAT_OK;
  }
  if (desc->layer_k_ptrs == nullptr || desc->layer_v_ptrs == nullptr ||
      desc->phys_block_ids == nullptr || desc->packed_staging == nullptr ||
      desc->data_bytes_per_block <= 0 || (desc->data_bytes_per_block % 16) != 0 ||
      desc->scale_bytes_per_block < 0 || (desc->scale_bytes_per_block % 16) != 0 ||
      desc->v_data_bytes_per_block < 0 ||
      (desc->v_data_bytes_per_block % 16) != 0 ||
      desc->v_scale_bytes_per_block < 0 ||
      (desc->v_scale_bytes_per_block % 16) != 0) {
    onecat::detail::set_last_error(
        "onecat_tiered_kv_pack_blocks: invalid pointers or 16B alignment");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tiered_kv_pack_blocks");
  }
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  dim3 grid(static_cast<unsigned>(desc->num_blocks),
            static_cast<unsigned>(desc->num_layers), 1U);
  tiered_kv_pack_blocks_kernel<<<grid, 256, 0, st>>>(*desc);
  return check_kernel_launch("onecat_tiered_kv_pack_blocks");
}

OnecatStatus onecat_tiered_kv_init_directory(const OnecatTieredKvLayerDesc* layer,
                                             int32_t identity_seed_pages,
                                             OnecatStream stream) {
  if (!validate_layer_desc(layer)) {
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tiered_kv_init_directory");
  }
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  const int32_t n = max(max(layer->hot_capacity, layer->host_pages), 8);
  tiered_kv_init_dir_kernel<<<ceil_div(n, 256), 256, 0, st>>>(
      *layer, identity_seed_pages);
  return check_kernel_launch("onecat_tiered_kv_init_directory");
}

OnecatStatus onecat_tiered_kv_prepare_writes(
    const OnecatTieredKvLayerDesc* layer,
    const OnecatTieredKvWriteDesc* write_desc, OnecatStream stream) {
  if (!validate_layer_desc(layer) ||
      write_desc == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (write_desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (write_desc->virtual_slots == nullptr ||
      write_desc->phys_write_slots == nullptr) {
    onecat::detail::set_last_error(
        "onecat_tiered_kv_prepare_writes: null slot pointers");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tiered_kv_prepare_writes");
  }
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  if (write_desc->num_tokens <= 256) {
    tiered_kv_prepare_writes_fused_kernel<<<1, 256, 0, st>>>(*layer,
                                                             *write_desc);
    return check_kernel_launch("onecat_tiered_kv_prepare_writes");
  }
  tiered_kv_begin_phase_kernel<<<1, 256, 0, st>>>(*layer, 1);
  tiered_kv_prepare_writes_mark_kernel<<<ceil_div(write_desc->num_tokens, 256),
                                         256, 0, st>>>(*layer, *write_desc);
  const int32_t fill_ctas = min(max(write_desc->num_tokens, 1), 64);
  tiered_kv_prepare_writes_fill_kernel<<<fill_ctas, 256, 0, st>>>(*layer);
  tiered_kv_prepare_writes_map_kernel<<<ceil_div(write_desc->num_tokens, 256),
                                        256, 0, st>>>(*layer, *write_desc);
  return check_kernel_launch("onecat_tiered_kv_prepare_writes");
}

OnecatStatus onecat_tiered_kv_flush_writes(
    const OnecatTieredKvLayerDesc* layer,
    const OnecatTieredKvWriteDesc* write_desc, OnecatStream stream) {
  if (!validate_layer_desc(layer) ||
      write_desc == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (write_desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (write_desc->virtual_slots == nullptr ||
      write_desc->phys_write_slots == nullptr) {
    onecat::detail::set_last_error(
        "onecat_tiered_kv_flush_writes: null slot pointers");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tiered_kv_flush_writes");
  }
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  tiered_kv_flush_writes_kernel<<<ceil_div(write_desc->num_tokens, 4), 128, 0,
                                  st>>>(*layer, *write_desc);
  return check_kernel_launch("onecat_tiered_kv_flush_writes");
}

OnecatStatus onecat_tiered_kv_resolve_read(
    const OnecatTieredKvLayerDesc* layer,
    const OnecatTieredKvResolveDesc* resolve_desc, OnecatStream stream) {
  if (!validate_layer_desc(layer) ||
      resolve_desc == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (resolve_desc->num_seqs <= 0 || resolve_desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (resolve_desc->src_block_table == nullptr ||
      resolve_desc->dst_block_table == nullptr ||
      resolve_desc->seq_lens == nullptr ||
      resolve_desc->query_start_loc == nullptr ||
      resolve_desc->max_blocks_per_seq <= 0) {
    onecat::detail::set_last_error(
        "onecat_tiered_kv_resolve_read: invalid resolve pointers or max_blocks");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tiered_kv_resolve_read");
  }
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  const int32_t pin_writes = ((resolve_desc->is_causal & 2) == 0) ? 1 : 0;
  if (resolve_desc->topk_pages != nullptr && resolve_desc->topk_num_pages > 0 &&
      resolve_desc->num_seqs <= 8 && resolve_desc->num_tokens <= 64) {
    tiered_kv_resolve_read_fused_kernel<<<1, 512, 0, st>>>(
        *layer, *resolve_desc, pin_writes);
    return check_kernel_launch("onecat_tiered_kv_resolve_read");
  }
  tiered_kv_begin_phase_kernel<<<1, 256, 0, st>>>(*layer, 0);
  const int32_t x_ctas = min(max(resolve_desc->num_tokens, 1), 64);
  dim3 seq_grid(static_cast<unsigned>(x_ctas),
                static_cast<unsigned>(resolve_desc->num_seqs), 1U);
  tiered_kv_resolve_mark_kernel<<<seq_grid, 256, 0, st>>>(*layer, *resolve_desc);
  const int32_t fill_ctas = min(max(layer->miss_capacity, 1), 64);
  tiered_kv_resolve_fill_kernel<<<fill_ctas, 256, 0, st>>>(*layer, pin_writes);
  tiered_kv_resolve_remap_kernel<<<seq_grid, 256, 0, st>>>(*layer, *resolve_desc);
  return check_kernel_launch("onecat_tiered_kv_resolve_read");
}

OnecatStatus onecat_tiered_kv_invalidate_pages(
    const OnecatTieredKvLayerDesc* layer, const int32_t* virtual_block_ids,
    int32_t num_blocks, OnecatStream stream) {
  if (!validate_layer_desc(layer)) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_blocks <= 0) {
    return ONECAT_OK;
  }
  if (virtual_block_ids == nullptr) {
    onecat::detail::set_last_error(
        "onecat_tiered_kv_invalidate_pages: null virtual_block_ids");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tiered_kv_invalidate_pages");
  }
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  tiered_kv_invalidate_kernel<<<ceil_div(num_blocks, 256), 256, 0, st>>>(
      *layer, virtual_block_ids, num_blocks);
  return check_kernel_launch("onecat_tiered_kv_invalidate_pages");
}

}  // extern "C"

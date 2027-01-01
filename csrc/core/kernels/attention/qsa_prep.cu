// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: Qwen4 QSA Pre-Indexer & Fused QK-Norm +
// NeoX RoPE + KV Write + Pre-Index Kernels. Zero getenv, LOCAL == 0 on SM70.

#include "kernels/attention/qsa_core.cuh"
#include "qsa_index_codec.cuh"
#include "qsa_index_rotary.cuh"
#include "tq4_nc_common.cuh"

namespace {

using onecat::qsa_index::kRingSlotHalves;
using onecat::qsa_index::RotaryRows;

// ============================================================================
// 2. Qwen4 QSA Pre-Indexer Helpers (idx_heads=4, idx_dim=128, rotary_dim=64,
//    compress_ratio=4, GemmaRMSNorm + NeoX RoPE, ZERO LMEM!)
//
//    A step this short is made of memory latency, so each kernel issues the
//    loads that do not depend on each other together, ahead of the arithmetic.
// ============================================================================

__device__ __forceinline__ uint2 load_row4(const __half* row, int32_t lane) {
  return __ldg(reinterpret_cast<const uint2*>(row + lane * 4));
}

__device__ __forceinline__ void store_row4(__half* row, int32_t lane, uint2 v) {
  *reinterpret_cast<uint2*>(row + lane * 4) = v;
}

// Cosines and sines of the four rotary frequencies of a lane.
struct RotaryLane {
  float4 c, s;
};

// NeoX RoPE on dims 0..63: lanes 0..7 hold dims 0..31, lanes 8..15 hold dims
// 32..63. With `kRotaryRows` the axes of `at` may differ; text has one place
// for all three and keeps the row it has.
template <bool kRotaryRows>
__device__ __forceinline__ RotaryLane load_rotary_lane(
    const float* cos_sin_cache, int3 at, const RotaryRows& rope, int32_t lane) {
  RotaryLane r{};
  if (lane >= 16) return r;
  const int32_t sub = (lane & 7) * 4;
  const float* row = cos_sin_cache + static_cast<int64_t>(at.x) * 64 + sub;
  r.c = __ldg(reinterpret_cast<const float4*>(row));
  r.s = __ldg(reinterpret_cast<const float4*>(row + 32));
  if constexpr (kRotaryRows) {
    if (at.x != at.y || at.x != at.z) {
      float* c = &r.c.x;
      float* s = &r.s.x;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const int32_t axis = onecat::qsa_index::mrope_axis(
            sub + j, rope.section[0], rope.section[1], rope.section[2],
            rope.interleaved);
        if (axis != 0) {
          const float* other =
              cos_sin_cache +
              static_cast<int64_t>(axis == 1 ? at.y : at.z) * 64 + sub + j;
          c[j] = __ldg(other);
          s[j] = __ldg(other + 32);
        }
      }
    }
  }
  return r;
}

__device__ __forceinline__ void rmsnorm_neox_rope_d128_r64_warp(
    float& v0, float& v1, float& v2, float& v3, uint2 norm_w,
    const RotaryLane& r, int32_t lane, float eps) {
  float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
  ss = warp_reduce_sum(ss);
  const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

  const half2 w01 = *reinterpret_cast<const half2*>(&norm_w.x);
  const half2 w23 = *reinterpret_cast<const half2*>(&norm_w.y);
  v0 = v0 * inv_rms * (1.0f + __low2float(w01));
  v1 = v1 * inv_rms * (1.0f + __high2float(w01));
  v2 = v2 * inv_rms * (1.0f + __low2float(w23));
  v3 = v3 * inv_rms * (1.0f + __high2float(w23));

  // Partner is lane ^ 8 -> exact exchange in 4 warp shuffles, zero SMEM!
  const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
  const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
  const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
  const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

  if (lane < 8) {
    v0 = fmaf(v0, r.c.x, -p0 * r.s.x);
    v1 = fmaf(v1, r.c.y, -p1 * r.s.y);
    v2 = fmaf(v2, r.c.z, -p2 * r.s.z);
    v3 = fmaf(v3, r.c.w, -p3 * r.s.w);
  } else if (lane < 16) {
    v0 = fmaf(v0, r.c.x, p0 * r.s.x);
    v1 = fmaf(v1, r.c.y, p1 * r.s.y);
    v2 = fmaf(v2, r.c.z, p2 * r.s.z);
    v3 = fmaf(v3, r.c.w, p3 * r.s.w);
  }
}

// Index Q of head `row_head` % `idx_heads` of one token, turned by its KV
// position or, with `kRotaryRows`, by its own rotary position. One warp.
template <bool kRotaryRows>
__device__ __forceinline__ void write_index_q(
    const __half* __restrict__ qk_raw,  // [T, (idx_heads + 1) * 128]
    const __half* __restrict__ q_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ q_idx_out,
    int32_t row_head, int32_t idx_heads, int32_t lane, float rms_eps,
    const RotaryRows& rope) {
  const int32_t tok = row_head / idx_heads;
  const int32_t h = row_head - tok * idx_heads;
  const uint2 raw = load_row4(
      qk_raw + (static_cast<int64_t>(tok) * (idx_heads + 1) + h) * 128, lane);
  const uint2 norm_w = load_row4(q_norm_w, lane);
  int3 at;
  if constexpr (kRotaryRows) {
    at = rope.at(tok);
  } else {
    const int32_t pos = __ldg(positions + tok);
    at = make_int3(pos, pos, pos);
  }
  at = make_int3(max(at.x, 0), max(at.y, 0), max(at.z, 0));
  const RotaryLane turn =
      load_rotary_lane<kRotaryRows>(cos_sin_cache, at, rope, lane);

  const half2 q01 = *reinterpret_cast<const half2*>(&raw.x);
  const half2 q23 = *reinterpret_cast<const half2*>(&raw.y);
  float v0 = __low2float(q01);
  float v1 = __high2float(q01);
  float v2 = __low2float(q23);
  float v3 = __high2float(q23);
  rmsnorm_neox_rope_d128_r64_warp(v0, v1, v2, v3, norm_w, turn, lane, rms_eps);

  const half2 o01 = __floats2half2_rn(v0, v1);
  const half2 o23 = __floats2half2_rn(v2, v3);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&o01);
  out.y = *reinterpret_cast<const unsigned int*>(&o23);
  store_row4(q_idx_out + static_cast<int64_t>(row_head) * 128, lane, out);
}

// Where the four raw K rows of a group give their compressed key.
struct IndexRow {
  int32_t phys_block = -1;  // < 0: none
  int32_t page_off = 0;
};

// Index row of the group that a token at KV position `pos` completes.
__device__ __forceinline__ IndexRow find_index_row(const int32_t* block_table,
                                                   int32_t seq, int32_t pos,
                                                   int32_t page_size_idx,
                                                   int32_t max_pages) {
  IndexRow row;
  // Only every 4th token (pos == 3, 7, 11, ...) completes a group.
  if (pos < 3 || (pos & 3) != 3) return row;
  const int32_t cblock = pos >> 2;
  const int32_t logical_page = cblock / page_size_idx;
  row.page_off = cblock - logical_page * page_size_idx;
  if (logical_page < max_pages) {
    row.phys_block = __ldg(block_table + static_cast<int64_t>(seq) * max_pages +
                           logical_page);
  }
  return row;
}

// Compressed key of four raw K rows: their mean, normed and turned. One warp.
__device__ __forceinline__ void write_index_k(
    void* __restrict__ k_idx_cache, const IndexRow& row, uint2 cur0, uint2 cur1,
    uint2 cur2, uint2 cur3, uint2 norm_w, const RotaryLane& turn,
    int32_t page_size_idx, int32_t lane, float rms_eps,
    onecat::qsa_index::Codec idx_codec) {
  const half2 a01 = *reinterpret_cast<const half2*>(&cur0.x);
  const half2 a23 = *reinterpret_cast<const half2*>(&cur0.y);
  const half2 b01 = *reinterpret_cast<const half2*>(&cur1.x);
  const half2 b23 = *reinterpret_cast<const half2*>(&cur1.y);
  const half2 c01 = *reinterpret_cast<const half2*>(&cur2.x);
  const half2 c23 = *reinterpret_cast<const half2*>(&cur2.y);
  const half2 d01 = *reinterpret_cast<const half2*>(&cur3.x);
  const half2 d23 = *reinterpret_cast<const half2*>(&cur3.y);
  float v0 = (__low2float(a01) + __low2float(b01) + __low2float(c01) +
              __low2float(d01)) *
             0.25f;
  float v1 = (__high2float(a01) + __high2float(b01) + __high2float(c01) +
              __high2float(d01)) *
             0.25f;
  float v2 = (__low2float(a23) + __low2float(b23) + __low2float(c23) +
              __low2float(d23)) *
             0.25f;
  float v3 = (__high2float(a23) + __high2float(b23) + __high2float(c23) +
              __high2float(d23)) *
             0.25f;
  rmsnorm_neox_rope_d128_r64_warp(v0, v1, v2, v3, norm_w, turn, lane, rms_eps);
  onecat::qsa_index::store_row(k_idx_cache, row.phys_block, row.page_off,
                               page_size_idx, __floats2half2_rn(v0, v1),
                               __floats2half2_rn(v2, v3), lane, idx_codec);
}

template <bool kRotaryRows>
__global__ __launch_bounds__(128, 4) void qsa_pre_index_q_d128_r64_kernel(
    const __half* __restrict__ qk_raw,  // [T, (idx_heads + 1) * 128]
    const __half* __restrict__ q_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ q_idx_out,
    int32_t num_tokens, int32_t idx_heads, float rms_eps, RotaryRows rope) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row_head = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row_head >= num_tokens * idx_heads) {
    return;
  }
  write_index_q<kRotaryRows>(qk_raw, q_norm_w, cos_sin_cache, positions,
                             q_idx_out, row_head, idx_heads, lane, rms_eps,
                             rope);
}

template <bool kRotaryRows>
__global__
__launch_bounds__(128, 4) void qsa_pre_index_k_compress_d128_r64_kernel(
    const __half* __restrict__ qk_raw,  // [T, (idx_heads + 1) * 128]
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ state_slots,
    const __half* __restrict__ raw_k_ring,  // see qsa_index_rotary.cuh
    void* __restrict__ k_idx_cache,         // see qsa_index_codec.cuh
    int32_t num_seqs, int32_t num_tokens, int32_t idx_heads,
    int32_t page_size_idx, int32_t max_pages, float rms_eps,
    onecat::qsa_index::Codec idx_codec, RotaryRows rope) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t tok = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= num_tokens) {
    return;
  }

  const int32_t pos = __ldg(positions + tok);
  if (pos < 3 || (pos & 3) != 3) {
    return;
  }
  // The group turns by its first token.
  int3 at = make_int3(pos - 3, pos - 3, pos - 3);
  if constexpr (kRotaryRows) at = rope.at(max(tok - 3, 0));

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    return;
  }
  if constexpr (kRotaryRows) {
    if (tok - 3 < seq_start) {
      at = onecat::qsa_index::group_position(
          pos - 3, onecat::qsa_index::load_group_entry(raw_k_ring, slot));
    }
  }
  const IndexRow row =
      find_index_row(block_table, seq, pos, page_size_idx, max_pages);
  if (row.phys_block < 0) {
    return;
  }

  const uint2 norm_w = load_row4(k_norm_w, lane);
  uint2 cur[4];
#pragma unroll
  for (int32_t g = 0; g < 4; ++g) {
    const int32_t r = tok - 3 + g;
    cur[g] = load_row4(
        r >= seq_start
            ? qk_raw + (static_cast<int64_t>(r) * (idx_heads + 1) + idx_heads) *
                           128
            : raw_k_ring + static_cast<int64_t>(slot) * kRingSlotHalves +
                  g * 128,
        lane);
  }
  const RotaryLane turn =
      load_rotary_lane<kRotaryRows>(cos_sin_cache, at, rope, lane);
  write_index_k(k_idx_cache, row, cur[0], cur[1], cur[2], cur[3], norm_w, turn,
                page_size_idx, lane, rms_eps, idx_codec);
}

__device__ __forceinline__ __half* ring_rows(__half* raw_k_ring, int32_t slot) {
  return raw_k_ring + static_cast<int64_t>(slot) * kRingSlotHalves;
}

// The four raw K rows of a ring slot, one lane of each.
struct RingRows {
  uint2 k0, k1, k2, k3;

  __device__ __forceinline__ void load(const __half* rows, int32_t lane) {
    k0 = load_row4(rows + 0 * 128, lane);
    k1 = load_row4(rows + 1 * 128, lane);
    k2 = load_row4(rows + 2 * 128, lane);
    k3 = load_row4(rows + 3 * 128, lane);
  }

  __device__ __forceinline__ void store(__half* rows, int32_t lane) const {
    store_row4(rows + 0 * 128, lane, k0);
    store_row4(rows + 1 * 128, lane, k1);
    store_row4(rows + 2 * 128, lane, k2);
    store_row4(rows + 3 * 128, lane, k3);
  }

  // Puts the raw K row of the token at `pos` in its place. Selects instead of
  // branches: the row is used whatever `pos` says, so its load overlaps the one
  // of `pos` and, unrolled, those of the next steps.
  __device__ __forceinline__ void take(int32_t pos, uint2 raw) {
    const int32_t row = (pos >= 0) ? (pos & 3) : -1;
    k0.x = (row == 0) ? raw.x : k0.x;
    k0.y = (row == 0) ? raw.y : k0.y;
    k1.x = (row == 1) ? raw.x : k1.x;
    k1.y = (row == 1) ? raw.y : k1.y;
    k2.x = (row == 2) ? raw.x : k2.x;
    k2.y = (row == 2) ? raw.y : k2.y;
    k3.x = (row == 3) ? raw.x : k3.x;
    k3.y = (row == 3) ? raw.y : k3.y;
  }
};

// Ring entries of a speculative step: after every token, that of the group the
// token belongs to, which started in this step or before it (`old`). One warp,
// 32 tokens at a time.
__device__ __forceinline__ void store_group_entries(
    const RotaryRows& rope, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring, int32_t seq_start, int32_t seq_end,
    int4 old, int32_t lane) {
  for (int32_t tok = seq_start + lane; tok < seq_end; tok += 32) {
    const int32_t dst_slot = __ldg(out_state_slots + tok);
    if (dst_slot < 0) continue;
    const int32_t pos = __ldg(positions + tok);
    const int32_t first = tok - (pos & 3);
    onecat::qsa_index::store_group_entry(
        raw_k_ring, dst_slot,
        first >= seq_start ? rope.group_entry(first, pos & ~3) : old);
  }
}

template <bool kRotaryRows>
__global__ __launch_bounds__(128, 4) void qsa_pre_index_k_ring_update_kernel(
    const __half* __restrict__ qk_raw, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring,  // see qsa_index_rotary.cuh
    int32_t num_seqs, int32_t idx_heads, RotaryRows rope) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t seq = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (seq >= num_seqs) {
    return;
  }
  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) {
    return;
  }
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t seq_end = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = seq_end - seq_start;
  if (seq_len <= 0) {
    return;
  }

  const int32_t qk_stride = (idx_heads + 1) * 128;
  const __half* k_raw = qk_raw + idx_heads * 128;
  __half* in_rows = ring_rows(raw_k_ring, in_slot);

  if (out_state_slots == nullptr) {
    // The last four tokens, all loads ahead of the stores.
    int32_t pos[4];
    uint2 raw[4];
    int3 at[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t tok = seq_end - 4 + i;
      pos[i] = -1;
      if (tok >= seq_start) {
        pos[i] = __ldg(positions + tok);
        raw[i] = load_row4(k_raw + static_cast<int64_t>(tok) * qk_stride, lane);
        if constexpr (kRotaryRows) at[i] = rope.at(tok);
      }
    }
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      if (pos[i] < 0) continue;
      store_row4(in_rows + (pos[i] & 3) * 128, lane, raw[i]);
      if constexpr (kRotaryRows) {
        if (lane == 0 && (pos[i] & 3) == 0) {
          onecat::qsa_index::store_group_entry(
              raw_k_ring, in_slot,
              onecat::qsa_index::group_entry(at[i], pos[i]));
        }
      }
    }
    return;
  }

  // Snapshot initial 4 ring entries in scalar regs (zero lmem!).
  RingRows cur;
  cur.load(in_rows, lane);
  if constexpr (kRotaryRows) {
    store_group_entries(
        rope, positions, out_state_slots, raw_k_ring, seq_start, seq_end,
        onecat::qsa_index::load_group_entry(raw_k_ring, in_slot), lane);
  }
  for (int32_t tok = seq_start; tok < seq_end; ++tok) {
    const int32_t pos = __ldg(positions + tok);
    const int32_t dst_slot = __ldg(out_state_slots + tok);
    cur.take(pos,
             load_row4(k_raw + static_cast<int64_t>(tok) * qk_stride, lane));
    if (dst_slot >= 0) {
      cur.store(ring_rows(raw_k_ring, dst_slot), lane);
    }
  }
}

// Shared memory of a step of at most 8 tokens: the ring slot it goes on from
// and what each token brings.
struct RingStep {
  __align__(16) uint2 old_k[4][32];
  __align__(16) uint2 new_k[8][32];
  int32_t pos[8];
  int4 group_old;  // entries, see qsa_index_rotary.cuh
  int4 group_new[8];
};

// The <= 8 tokens [seq_start, seq_end) of one request, a warp each: every token
// computes its ring state, compressed-K row and out_state_slots write at the
// same time, in O(1) latency. All 256 threads of the block call it.
template <bool kRotaryRows>
__device__ __forceinline__ void index_ring_step(
    RingStep& sm, const __half* __restrict__ k_raw,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring, void* __restrict__ k_idx_cache,
    int32_t seq, int32_t in_slot, int32_t seq_start, int32_t seq_end,
    int32_t qk_stride, int32_t page_size_idx, int32_t max_pages, int32_t warp,
    int32_t lane, float rms_eps, onecat::qsa_index::Codec idx_codec,
    const RotaryRows& rope) {
  const int32_t tok = seq_start + warp;
  const bool active = tok < seq_end;

  // First everything whose address is known, then what waits for `pos`.
  uint2 old_k = make_uint2(0, 0), new_k = old_k, norm_w = old_k;
  int4 group_old = make_int4(0, 0, 0, 0);
  int3 at = make_int3(0, 0, 0);
  int32_t pos = -1, dst_slot = -1;
  if (warp < 4) {
    old_k = load_row4(ring_rows(raw_k_ring, in_slot) + warp * 128, lane);
    if constexpr (kRotaryRows) {
      group_old = onecat::qsa_index::load_group_entry(raw_k_ring, in_slot);
    }
  }
  if (active) {
    pos = __ldg(positions + tok);
    new_k = load_row4(k_raw + static_cast<int64_t>(tok) * qk_stride, lane);
    norm_w = load_row4(k_norm_w, lane);
    if (out_state_slots != nullptr) {
      dst_slot = __ldg(out_state_slots + tok);
    } else if (tok == seq_end - 1) {
      dst_slot = in_slot;
    }
    if constexpr (kRotaryRows) at = rope.at(tok);
  }
  const IndexRow row =
      find_index_row(block_table, seq, pos, page_size_idx, max_pages);

  if (warp < 4) sm.old_k[warp][lane] = old_k;
  if (active) {
    sm.new_k[warp][lane] = new_k;
    if (lane == 0) sm.pos[warp] = pos;
  }
  if constexpr (kRotaryRows) {
    if (lane == 0) {
      if (warp == 0) sm.group_old = group_old;
      if (active) {
        sm.group_new[warp] = onecat::qsa_index::group_entry(at, pos);
      }
    }
  }
  __syncthreads();
  if (!active) return;

  int32_t src0 = -1, src1 = -1, src2 = -1, src3 = -1;
  for (int32_t s = 0; s <= warp; ++s) {
    const int32_t ps = sm.pos[s];
    if (ps >= 0) {
      const int32_t m = ps & 3;
      if (m == 0)
        src0 = s;
      else if (m == 1)
        src1 = s;
      else if (m == 2)
        src2 = s;
      else
        src3 = s;
    }
  }
  RingRows cur;
  cur.k0 = (src0 >= 0) ? sm.new_k[src0][lane] : sm.old_k[0][lane];
  cur.k1 = (src1 >= 0) ? sm.new_k[src1][lane] : sm.old_k[1][lane];
  cur.k2 = (src2 >= 0) ? sm.new_k[src2][lane] : sm.old_k[2][lane];
  cur.k3 = (src3 >= 0) ? sm.new_k[src3][lane] : sm.old_k[3][lane];
  // Entry of the latest group start up to this token: that of the ring's first
  // row, hence of the group this token completes, if it completes one.
  int4 group = make_int4(0, 0, 0, 0);
  if constexpr (kRotaryRows) {
    group = (src0 >= 0) ? sm.group_new[src0] : sm.group_old;
  }

  if (row.phys_block >= 0) {
    int3 first = make_int3(pos - 3, pos - 3, pos - 3);
    if constexpr (kRotaryRows) {
      first = onecat::qsa_index::group_position(pos - 3, group);
    }
    const RotaryLane turn =
        load_rotary_lane<kRotaryRows>(cos_sin_cache, first, rope, lane);
    write_index_k(k_idx_cache, row, cur.k0, cur.k1, cur.k2, cur.k3, norm_w,
                  turn, page_size_idx, lane, rms_eps, idx_codec);
  }
  if (dst_slot >= 0) {
    if constexpr (kRotaryRows) {
      if (lane == 0) {
        onecat::qsa_index::store_group_entry(raw_k_ring, dst_slot, group);
      }
    }
    cur.store(ring_rows(raw_k_ring, dst_slot), lane);
  }
}

// One token of a step of more than 8, on its own: the raw K rows of the ring
// after it are those of the tokens before it, or of the ring slot. One warp;
// the first round of the block's eight reads that slot before any warp writes.
template <bool kRotaryRows>
__device__ __forceinline__ void index_token_step(
    const __half* __restrict__ k_raw, uint2 norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring, void* __restrict__ k_idx_cache,
    int32_t seq, int32_t in_slot, int32_t seq_start, int32_t seq_end,
    int32_t tok, int32_t qk_stride, int32_t page_size_idx, int32_t max_pages,
    int32_t lane, float rms_eps, onecat::qsa_index::Codec idx_codec,
    const RotaryRows& rope) {
  const int32_t pos = __ldg(positions + tok);
  int32_t dst_slot = (tok == seq_end - 1) ? in_slot : -1;
  if (out_state_slots != nullptr) dst_slot = __ldg(out_state_slots + tok);

  const __half* in_rows = ring_rows(raw_k_ring, in_slot);
  uint2 cur[4];
#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
    const int32_t from = tok - ((pos - m) & 3);
    cur[m] = load_row4(
        from >= seq_start ? k_raw + static_cast<int64_t>(from) * qk_stride
                          : in_rows + m * 128,
        lane);
  }
  const IndexRow row =
      find_index_row(block_table, seq, pos, page_size_idx, max_pages);
  const int32_t first_pos = pos & ~3;
  int4 group = make_int4(0, 0, 0, 0);
  if constexpr (kRotaryRows) {
    const int32_t first = tok - (pos & 3);
    group = (first >= seq_start)
                ? rope.group_entry(first, first_pos)
                : onecat::qsa_index::load_group_entry(raw_k_ring, in_slot);
  }
  RotaryLane turn{};
  if (row.phys_block >= 0) {
    int3 at = make_int3(first_pos, first_pos, first_pos);
    if constexpr (kRotaryRows) {
      at = onecat::qsa_index::group_position(first_pos, group);
    }
    turn = load_rotary_lane<kRotaryRows>(cos_sin_cache, at, rope, lane);
  }
  if (tok < seq_start + 8) __syncthreads();

  if (row.phys_block >= 0) {
    write_index_k(k_idx_cache, row, cur[0], cur[1], cur[2], cur[3], norm_w,
                  turn, page_size_idx, lane, rms_eps, idx_codec);
  }
  if (pos >= 0 && dst_slot >= 0) {
    if constexpr (kRotaryRows) {
      if (lane == 0) {
        onecat::qsa_index::store_group_entry(raw_k_ring, dst_slot, group);
      }
    }
    RingRows{cur[0], cur[1], cur[2], cur[3]}.store(
        ring_rows(raw_k_ring, dst_slot), lane);
  }
}

// Single-launch fused decode/verify QSA pre-indexer: combines Q norm+RoPE,
// 4-token K-compress norm+RoPE -> k_idx_cache, and raw_k_ring state update
// (in-place or speculative out_state_slots) into 1 launch (ZERO lmem!).
// Uses 8 warps/CTA (256 threads): 1 warp per token step for seq_len <= 8 so all
// speculative ring-state writes & compressed-K updates execute in parallel!
template <bool kRotaryRows>
__global__
__launch_bounds__(256, 4) void qsa_pre_index_decode_fused_d128_r64_kernel(
    const __half* __restrict__ qk_raw, const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring, void* __restrict__ k_idx_cache,
    __half* __restrict__ q_idx_out, int32_t num_seqs, int32_t num_tokens,
    int32_t idx_heads, int32_t page_size_idx, int32_t max_pages,
    int32_t q_blocks, float rms_eps, onecat::qsa_index::Codec idx_codec,
    RotaryRows rope) {
  __shared__ RingStep sm;

  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t bx = static_cast<int32_t>(blockIdx.x);

  if (bx < q_blocks) {
    const int32_t row_head = bx * 8 + warp;
    if (row_head >= num_tokens * idx_heads) return;
    write_index_q<kRotaryRows>(qk_raw, q_norm_w, cos_sin_cache, positions,
                               q_idx_out, row_head, idx_heads, lane, rms_eps,
                               rope);
    return;
  }

  const int32_t seq = bx - q_blocks;
  if (seq >= num_seqs) return;
  const int32_t in_slot = __ldg(state_slots + seq);
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t seq_end = __ldg(query_start_loc + seq + 1);
  if (in_slot < 0) return;
  const int32_t seq_len = seq_end - seq_start;
  if (seq_len <= 0) return;

  const int32_t qk_stride = (idx_heads + 1) * 128;
  const __half* k_raw = qk_raw + idx_heads * 128;

  if (seq_len <= 8) {
    index_ring_step<kRotaryRows>(
        sm, k_raw, k_norm_w, cos_sin_cache, positions, block_table,
        out_state_slots, raw_k_ring, k_idx_cache, seq, in_slot, seq_start,
        seq_end, qk_stride, page_size_idx, max_pages, warp, lane, rms_eps,
        idx_codec, rope);
    return;
  }

  // Small prefill with seq_len > 8: each warp takes every eighth token.
  const uint2 norm_w = load_row4(k_norm_w, lane);
  for (int32_t tok = seq_start + warp; tok < seq_end; tok += 8) {
    index_token_step<kRotaryRows>(
        k_raw, norm_w, cos_sin_cache, positions, block_table, out_state_slots,
        raw_k_ring, k_idx_cache, seq, in_slot, seq_start, seq_end, tok,
        qk_stride, page_size_idx, max_pages, lane, rms_eps, idx_codec, rope);
  }
}

// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448.0).
// Bit-exact match with rope_kv.cu fp32_to_fp8_e4m3fn.
__device__ __forceinline__ uint8_t qsa_fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) return 0u;
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

// Single-launch fused QSA QK-norm + NeoX-RoPE + FP16/INT8/FP8 KV-cache write +
// QSA pre-indexer (D=256, rotary_dim=64, idx_dim=128). Runs kv_blocks CTAs for
// Q/K/V and (q_blocks + num_seqs) CTAs for QSA pre-indexer in parallel on
// idle SMs, hiding 100% of qsa_pre_index latency (~60-140 us/rd!).
template <OnecatKvCodec kCodec, bool kRotaryRows>
__global__ __launch_bounds__(256, 4) void
qsa_qk_norm_rope_kv_write_and_pre_index_d256_r64_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const __half* __restrict__ v, const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ rope_positions,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, const __half* __restrict__ qk_raw,
    const __half* __restrict__ idx_q_norm_w,
    const __half* __restrict__ idx_k_norm_w,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring, void* __restrict__ k_idx_cache,
    __half* __restrict__ q_idx_out, int32_t num_seqs, int32_t num_tokens,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t idx_heads,
    int32_t page_size_idx, int32_t max_pages, int32_t kv_blocks,
    int32_t q_blocks, float rms_eps, bool gemma_norm,
    onecat::qsa_index::Codec idx_codec, int3 mrope_section,
    bool interleaved_mrope) {
  __shared__ union {
    struct {
      float buf[256];
      float warp[8];
      float warp_v[8];
    } kv;
    RingStep idx;
  } sm;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (bx < kv_blocks) {
    const int32_t total_heads = num_q_heads + num_kv_heads;
    const int32_t tok = bx / total_heads;
    const int32_t head_global = bx - tok * total_heads;
    const bool is_q = head_global < num_q_heads;
    const int32_t head_idx = is_q ? head_global : (head_global - num_q_heads);

    __half* target =
        is_q ? (q + (static_cast<int64_t>(tok) * num_q_heads + head_idx) * 256)
             : (k + (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * 256);
    const __half* nw = is_q ? q_norm_w : k_norm_w;

    const float val = __half2float(__ldg(target + tid));
    sm.kv.buf[tid] = val;
    if (nw != nullptr) {
      float sq = val * val;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, offset);
      }
      if (lane == 0) sm.kv.warp[warp] = sq;
      __syncthreads();
      float wsum = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        wsum += __shfl_down_sync(0xffffffffu, wsum, offset);
      }
      const float rstd =
          rsqrtf(__shfl_sync(0xffffffffu, wsum, 0) * (1.0f / 256.0f) + rms_eps);
      float w = __half2float(__ldg(nw + tid));
      if (gemma_norm) w += 1.0f;
      sm.kv.buf[tid] = val * rstd * w;
    }
    __syncthreads();

    if (tid < 32) {
      const int32_t pos = __ldg(rope_positions + tok);
      const float* cos_ptr = cos_sin_cache + static_cast<int64_t>(pos) * 64;
      const float c = __ldg(cos_ptr + tid);
      const float s = __ldg(cos_ptr + 32 + tid);
      const float x1 = sm.kv.buf[tid];
      const float x2 = sm.kv.buf[tid + 32];
      sm.kv.buf[tid] = fmaf(x1, c, -x2 * s);
      sm.kv.buf[tid + 32] = fmaf(x2, c, x1 * s);
    }
    __syncthreads();

    const float out_f = sm.kv.buf[tid];
    const __half out_h = __float2half_rn(out_f);
    target[tid] = out_h;
    if (!is_q) {
      const int32_t slot = __ldg(slot_mapping + tok);
      if (slot >= 0) {
        const int64_t slot_head_idx =
            static_cast<int64_t>(slot) * num_kv_heads + head_idx;
        const int64_t kv_base = slot_head_idx * 256;
        const __half* v_src =
            v + (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * 256;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          static_cast<__half*>(k_cache)[kv_base + tid] = out_h;
          static_cast<__half*>(v_cache)[kv_base + tid] = __ldg(v_src + tid);
        } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
          const float vv = __half2float(__ldg(v_src + tid));
          const float rk = onecat::tq4::h8_warp_norm(out_f, lane);
          const float rv = onecat::tq4::h8_warp_norm(vv, lane);
          float k_ss = rk * rk;
          float v_ss = rv * rv;
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            k_ss += __shfl_xor_sync(0xffffffffu, k_ss, offset);
            v_ss += __shfl_xor_sync(0xffffffffu, v_ss, offset);
          }
          if (lane == 0) {
            sm.kv.warp[warp] = k_ss;
            sm.kv.warp_v[warp] = v_ss;
          }
          __syncthreads();
          float kw = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
          float vw = (lane < 8) ? sm.kv.warp_v[lane] : 0.0f;
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            kw += __shfl_xor_sync(0xffffffffu, kw, offset);
            vw += __shfl_xor_sync(0xffffffffu, vw, offset);
          }
          const float k_norm_sq = __shfl_sync(0xffffffffu, kw, 0);
          const float v_norm_sq = __shfl_sync(0xffffffffu, vw, 0);
          const float k_inv_rms =
              rsqrtf(fmaxf(k_norm_sq * (1.0f / 256.0f), 1e-12f));
          const float v_inv_rms =
              rsqrtf(fmaxf(v_norm_sq * (1.0f / 256.0f), 1e-12f));
          const uint8_t qk = onecat::tq4::quantize_scalar(rk * k_inv_rms);
          const uint8_t qv = onecat::tq4::quantize_scalar(rv * v_inv_rms);
          const float ck = onecat::tq4::centroid(qk);
          const float cv = onecat::tq4::centroid(qv);
          float qk_ss = ck * ck;
          float qv_ss = cv * cv;
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            qk_ss += __shfl_xor_sync(0xffffffffu, qk_ss, offset);
            qv_ss += __shfl_xor_sync(0xffffffffu, qv_ss, offset);
          }
          __syncthreads();
          if (lane == 0) {
            sm.kv.warp[warp] = qk_ss;
            sm.kv.warp_v[warp] = qv_ss;
          }
          __syncthreads();
          float qkw = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
          float qvw = (lane < 8) ? sm.kv.warp_v[lane] : 0.0f;
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            qkw += __shfl_xor_sync(0xffffffffu, qkw, offset);
            qvw += __shfl_xor_sync(0xffffffffu, qvw, offset);
          }
          const float qk_norm_sq = __shfl_sync(0xffffffffu, qkw, 0);
          const float qv_norm_sq = __shfl_sync(0xffffffffu, qvw, 0);
          const uint32_t qk_hi =
              __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qk), 1);
          const uint32_t qv_hi =
              __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qv), 1);
          if ((tid & 1) == 0) {
            const int64_t byte_off = (kv_base >> 1) + (tid >> 1);
            static_cast<uint8_t*>(k_cache)[byte_off] =
                static_cast<uint8_t>((static_cast<uint32_t>(qk) & 15u) |
                                     ((qk_hi & 15u) << 4));
            static_cast<uint8_t*>(v_cache)[byte_off] =
                static_cast<uint8_t>((static_cast<uint32_t>(qv) & 15u) |
                                     ((qv_hi & 15u) << 4));
          }
          if (tid == 0) {
            k_scales[slot_head_idx] =
                (k_norm_sq > 1e-12f)
                    ? sqrtf(k_norm_sq / fmaxf(qk_norm_sq, 1e-12f))
                    : 0.0f;
            v_scales[slot_head_idx] =
                (v_norm_sq > 1e-12f)
                    ? sqrtf(v_norm_sq / fmaxf(qv_norm_sq, 1e-12f))
                    : 0.0f;
          }
        } else {
          const float vv = __half2float(__ldg(v_src + tid));
          float k_amax = fabsf(out_f);
          float v_amax = fabsf(vv);
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, offset));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, offset));
          }
          if (lane == 0) {
            sm.kv.warp[warp] = k_amax;
            sm.kv.warp_v[warp] = v_amax;
          }
          __syncthreads();
          float kw = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
          float vw = (lane < 8) ? sm.kv.warp_v[lane] : 0.0f;
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            kw = fmaxf(kw, __shfl_xor_sync(0xffffffffu, kw, offset));
            vw = fmaxf(vw, __shfl_xor_sync(0xffffffffu, vw, offset));
          }
          const float k_max = __shfl_sync(0xffffffffu, kw, 0);
          const float v_max = __shfl_sync(0xffffffffu, vw, 0);
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            const float k_scale = fmaxf(k_max * (1.0f / 127.0f), 1e-6f);
            const float v_scale = fmaxf(v_max * (1.0f / 127.0f), 1e-6f);
            const float k_inv = 1.0f / k_scale;
            const float v_inv = 1.0f / v_scale;
            const float qk = fminf(fmaxf(rintf(out_f * k_inv), -127.0f), 127.0f);
            const float qv = fminf(fmaxf(rintf(vv * v_inv), -127.0f), 127.0f);
            static_cast<int8_t*>(k_cache)[kv_base + tid] =
                static_cast<int8_t>(static_cast<int32_t>(qk));
            static_cast<int8_t*>(v_cache)[kv_base + tid] =
                static_cast<int8_t>(static_cast<int32_t>(qv));
            if (tid == 0) {
              k_scales[slot_head_idx] = k_scale;
              v_scales[slot_head_idx] = v_scale;
            }
          } else {
            const float k_scale = fmaxf(k_max * (1.0f / 448.0f), 1e-6f);
            const float v_scale = fmaxf(v_max * (1.0f / 448.0f), 1e-6f);
            const float k_inv = 1.0f / k_scale;
            const float v_inv = 1.0f / v_scale;
            static_cast<uint8_t*>(k_cache)[kv_base + tid] =
                qsa_fp32_to_fp8_e4m3fn(out_f * k_inv);
            static_cast<uint8_t*>(v_cache)[kv_base + tid] =
                qsa_fp32_to_fp8_e4m3fn(vv * v_inv);
            if (tid == 0) {
              k_scales[slot_head_idx] = k_scale;
              v_scales[slot_head_idx] = v_scale;
            }
          }
        }
      }
    }
    return;
  }

  // The index turns by the same places as Q and K.
  const RotaryRows rope{rope_positions,
                        1,
                        {mrope_section.x, mrope_section.y, mrope_section.z},
                        interleaved_mrope};
  const int32_t ibx = bx - kv_blocks;
  if (ibx < q_blocks) {
    const int32_t row_head = ibx * 8 + warp;
    if (row_head >= num_tokens * idx_heads) return;
    write_index_q<kRotaryRows>(qk_raw, idx_q_norm_w, cos_sin_cache, positions,
                               q_idx_out, row_head, idx_heads, lane, rms_eps,
                               rope);
    return;
  }

  const int32_t seq = ibx - q_blocks;
  if (seq >= num_seqs) return;
  const int32_t in_slot = __ldg(state_slots + seq);
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t seq_end = __ldg(query_start_loc + seq + 1);
  if (in_slot < 0) return;
  const int32_t seq_len = seq_end - seq_start;
  if (seq_len <= 0 || seq_len > 8) return;

  index_ring_step<kRotaryRows>(
      sm.idx, qk_raw + idx_heads * 128, idx_k_norm_w, cos_sin_cache, positions,
      block_table, out_state_slots, raw_k_ring, k_idx_cache, seq, in_slot,
      seq_start, seq_end, (idx_heads + 1) * 128, page_size_idx, max_pages, warp,
      lane, rms_eps, idx_codec, rope);
}

// How both index entry points accept the split of the 32 rotary frequencies
// over [T, H, W].
bool splits_rotary_frequencies(const int32_t (&section)[3]) {
  return section[0] >= 0 && section[1] >= 0 && section[2] >= 0 &&
         section[0] + section[1] + section[2] == 32;
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_attn_qsa_pre_index_fp16(const OnecatQsaPreIndexDesc* desc,
                                            OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t idx_heads = desc->idx_heads;
  const int32_t idx_dim = desc->idx_dim;
  const int32_t rotary_dim = desc->rotary_dim;
  const int32_t page_size_idx = desc->page_size_idx;
  const int32_t max_pages = desc->max_pages;
  const float rms_eps = desc->rms_eps;
  const bool compute_q = desc->compute_q;
  const bool write_ring = desc->write_ring;
  if (num_seqs < 0 || num_tokens < 0 || idx_heads <= 0 || idx_dim != 128 ||
      rotary_dim != 64 || page_size_idx <= 0 || max_pages <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_seqs == 0 || num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->qk_raw == nullptr || desc->q_norm_w == nullptr ||
      desc->k_norm_w == nullptr || desc->cos_sin_cache == nullptr ||
      desc->positions == nullptr || desc->query_start_loc == nullptr ||
      desc->block_table == nullptr || desc->state_slots == nullptr ||
      desc->raw_k_ring == nullptr || desc->k_idx_cache == nullptr ||
      (compute_q && desc->q_idx_out == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::qsa_index::Codec idx_codec{};
  if (!onecat::qsa_index::resolve_codec(desc->idx_codec, desc->idx_shard_rank,
                                        desc->idx_shard_count, page_size_idx,
                                        idx_codec)) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: invalid index codec");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_qsa_pre_index_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  RotaryRows rope{};
  const bool rotary_rows = desc->mrope_positions != nullptr ||
                           (desc->rope_positions != nullptr &&
                            desc->rope_positions != desc->positions);
  if (rotary_rows && !splits_rotary_frequencies(desc->mrope_section)) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: mrope_section must be non-negative "
        "and sum to rotary_dim/2");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->mrope_positions != nullptr) {
    rope = {desc->mrope_positions,
            3,
            {desc->mrope_section[0], desc->mrope_section[1],
             desc->mrope_section[2]},
            desc->interleaved_mrope};
  } else if (rotary_rows) {
    // A group of an earlier step may hold three different positions.
    rope = {desc->rope_positions,
            1,
            {desc->mrope_section[0], desc->mrope_section[1],
             desc->mrope_section[2]},
            desc->interleaved_mrope};
  }
  auto launch = [&](auto rotary_tag) -> OnecatStatus {
    constexpr bool kRotaryRows = decltype(rotary_tag)::value;

    if (num_tokens <= 64 && write_ring) {
      const int32_t q_blocks =
          compute_q ? ((num_tokens * idx_heads + 7) / 8) : 0;
      const int32_t r_blocks = num_seqs;
      const unsigned int total_blocks =
          static_cast<unsigned int>(q_blocks + r_blocks);
      qsa_pre_index_decode_fused_d128_r64_kernel<kRotaryRows>
          <<<total_blocks, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->qk_raw),
          static_cast<const __half*>(desc->q_norm_w),
          static_cast<const __half*>(desc->k_norm_w),
          static_cast<const float*>(desc->cos_sin_cache), desc->positions,
          desc->query_start_loc, desc->block_table, desc->state_slots,
          desc->out_state_slots, static_cast<__half*>(desc->raw_k_ring),
          desc->k_idx_cache, static_cast<__half*>(desc->q_idx_out), num_seqs,
          num_tokens, idx_heads, page_size_idx, max_pages, q_blocks, rms_eps,
          idx_codec, rope);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(fused)");
    }

    if (compute_q) {
      const int32_t total_qh = num_tokens * idx_heads;
      const unsigned int q_blocks = static_cast<unsigned int>((total_qh + 3) / 4);
      qsa_pre_index_q_d128_r64_kernel<kRotaryRows>
          <<<q_blocks, 128, 0, cu_stream>>>(
          static_cast<const __half*>(desc->qk_raw),
          static_cast<const __half*>(desc->q_norm_w),
          static_cast<const float*>(desc->cos_sin_cache), desc->positions,
          static_cast<__half*>(desc->q_idx_out), num_tokens, idx_heads, rms_eps,
          rope);
      OnecatStatus st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(q)");
      if (st != ONECAT_OK) {
        return st;
      }
    }

    const unsigned int k_blocks = static_cast<unsigned int>((num_tokens + 3) / 4);
    qsa_pre_index_k_compress_d128_r64_kernel<kRotaryRows>
        <<<k_blocks, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->qk_raw),
        static_cast<const __half*>(desc->k_norm_w),
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->query_start_loc, desc->block_table, desc->state_slots,
        static_cast<const __half*>(desc->raw_k_ring), desc->k_idx_cache, num_seqs,
        num_tokens, idx_heads, page_size_idx, max_pages, rms_eps, idx_codec,
        rope);
    OnecatStatus st2 = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(k_compress)");
    if (st2 != ONECAT_OK) {
      return st2;
    }

    if (write_ring) {
      const unsigned int r_blocks = static_cast<unsigned int>((num_seqs + 3) / 4);
      qsa_pre_index_k_ring_update_kernel<kRotaryRows>
          <<<r_blocks, 128, 0, cu_stream>>>(
          static_cast<const __half*>(desc->qk_raw), desc->positions,
          desc->query_start_loc, desc->state_slots, desc->out_state_slots,
          static_cast<__half*>(desc->raw_k_ring), num_seqs, idx_heads, rope);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(ring_update)");
    }
    return ONECAT_OK;
  };
  return rope.rows != nullptr ? launch(std::true_type{})
                              : launch(std::false_type{});
}

OnecatStatus onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
    const OnecatQsaFusedPrepDesc* desc, OnecatKvCodec kv_codec,
    float* k_scales, float* v_scales, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t num_tokens = desc->num_tokens;
  if (num_seqs == 0 || num_tokens == 0) return ONECAT_OK;
  const bool needs_scales = (kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
                             kv_codec == ONECAT_KV_FP8_E4M3 ||
                             kv_codec == ONECAT_KV_TQ4_NC);
  if (kv_codec != ONECAT_KV_FP16 && !needs_scales) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: unsupported codec");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->q == nullptr || desc->k == nullptr || desc->v == nullptr ||
      desc->cos_sin_cache == nullptr || desc->positions == nullptr ||
      desc->slot_mapping == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->qk_raw == nullptr ||
      desc->idx_k_norm_w == nullptr || desc->query_start_loc == nullptr ||
      desc->block_table == nullptr || desc->state_slots == nullptr ||
      desc->raw_k_ring == nullptr || desc->k_idx_cache == nullptr ||
      (needs_scales && (k_scales == nullptr || v_scales == nullptr)) ||
      (desc->compute_q &&
       (desc->idx_q_norm_w == nullptr || desc->q_idx_out == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::qsa_index::Codec idx_codec{};
  if (!onecat::qsa_index::resolve_codec(desc->idx_codec, desc->idx_shard_rank,
                                        desc->idx_shard_count,
                                        desc->page_size_idx, idx_codec)) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: invalid index "
        "codec");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t kv_blocks =
      num_tokens * (desc->num_q_heads + desc->num_kv_heads);
  const int32_t q_blocks =
      desc->compute_q ? ((num_tokens * desc->idx_heads + 7) / 8) : 0;
  const int32_t total_blocks = kv_blocks + q_blocks + num_seqs;
  const bool rotary_rows = desc->rope_positions != nullptr &&
                           desc->rope_positions != desc->positions;
  if (rotary_rows && !splits_rotary_frequencies(desc->mrope_section)) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: mrope_section "
        "must be non-negative and sum to 32");
    return ONECAT_ERR_INVALID_ARG;
  }
  auto launch_rows = [&](auto codec_tag, auto rotary_tag) {
    constexpr OnecatKvCodec kCodec = decltype(codec_tag)::value;
    constexpr bool kRotaryRows = decltype(rotary_tag)::value;
    qsa_qk_norm_rope_kv_write_and_pre_index_d256_r64_kernel<kCodec,
                                                            kRotaryRows><<<
        static_cast<unsigned int>(total_blocks), 256u, 0, cu_stream>>>(
        static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
        static_cast<const __half*>(desc->v),
        static_cast<const __half*>(desc->q_norm_w),
        static_cast<const __half*>(desc->k_norm_w),
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->rope_positions != nullptr ? desc->rope_positions
                                        : desc->positions,
        desc->slot_mapping, desc->k_cache, desc->v_cache, k_scales, v_scales,
        static_cast<const __half*>(desc->qk_raw),
        static_cast<const __half*>(desc->idx_q_norm_w),
        static_cast<const __half*>(desc->idx_k_norm_w), desc->query_start_loc,
        desc->block_table, desc->state_slots, desc->out_state_slots,
        static_cast<__half*>(desc->raw_k_ring),
        desc->k_idx_cache,
        static_cast<__half*>(desc->q_idx_out), num_seqs, num_tokens,
        desc->num_q_heads, desc->num_kv_heads, desc->idx_heads,
        desc->page_size_idx, desc->max_pages, kv_blocks, q_blocks,
        desc->rms_eps, desc->gemma_norm, idx_codec,
        make_int3(desc->mrope_section[0], desc->mrope_section[1],
                  desc->mrope_section[2]),
        desc->interleaved_mrope);
  };
  auto launch = [&](auto codec_tag) {
    if (rotary_rows) {
      launch_rows(codec_tag, std::true_type{});
    } else {
      launch_rows(codec_tag, std::false_type{});
    }
  };
  if (kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_INT8_PER_TOKEN_HEAD>{});
  } else if (kv_codec == ONECAT_KV_FP8_E4M3) {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_FP8_E4M3>{});
  } else if (kv_codec == ONECAT_KV_TQ4_NC) {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_TQ4_NC>{});
  } else {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_FP16>{});
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(),
      "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant");
}

OnecatStatus onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(
    const OnecatQsaFusedPrepDesc* desc, OnecatStream stream) {
  return onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
      desc, ONECAT_KV_FP16, nullptr, nullptr, stream);
}

}  // extern "C"

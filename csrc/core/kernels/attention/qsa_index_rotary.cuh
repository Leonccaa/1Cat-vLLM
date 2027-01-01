// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: rotary positions of the QSA page index and the
// layout of its raw-K ring slot (qsa_prep.cu).
//
// The index turns like the attention: Q by the token's own M-RoPE position, a
// compressed key by that of the first token of its group. Behind a picture those
// positions differ from the KV positions, which keep counting the tokens. A
// group may have started in an earlier step, so the ring slot keeps, behind the
// four raw K rows, an int4 of the latest group start: its offset (rotary minus
// KV position, per axis) and its KV position. Steps without rotary positions do
// not write it, so a reader takes the offset only if the KV position is that of
// the group it completes; every other group turned by its KV position.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "onecat/ops_attention_qsa_index.h"

namespace onecat::qsa_index {

constexpr int32_t kRingRowHalves = 128;
constexpr int32_t kRingSlotHalves = ONECAT_QSA_RING_SLOT_BYTES / 2;
static_assert(kRingSlotHalves >= 4 * kRingRowHalves + 8 &&
                  kRingSlotHalves % 16 == 0,
              "rows and one int4 entry, in whole sectors");

// Which of the three M-RoPE positions (0 T, 1 H, 2 W) turns rotary frequency i,
// as in the K/V writer (rope_kv.cu). Interleaved: T,H,W,T,H,W,... until H and W
// have had their sections; otherwise three contiguous sections.
__device__ __forceinline__ int32_t mrope_axis(int32_t i, int32_t sec_t,
                                              int32_t sec_h, int32_t sec_w,
                                              bool interleaved) {
  if (interleaved) {
    const int32_t rem = i % 3;
    if (rem == 1 && i < sec_h * 3) return 1;
    if (rem == 2 && i < sec_w * 3) return 2;
    return 0;
  }
  if (i >= sec_t + sec_h) return 2;
  return i >= sec_t ? 1 : 0;
}

// Ring entry of a group whose first token, at KV position `pos`, turns by `at`.
__device__ __forceinline__ int4 group_entry(int3 at, int32_t pos) {
  return make_int4(at.x - pos, at.y - pos, at.z - pos, pos);
}

// Rotary positions of the tokens of a step, where they differ from the KV ones.
struct RotaryRows {
  const int32_t* rows;  // [num_tokens] or [num_tokens, 3] ([T, H, W])
  int32_t axes;         // 1 or 3
  int32_t section[3];   // M-RoPE sections (T, H, W)
  bool interleaved;

  __device__ __forceinline__ int3 at(int32_t tok) const {
    if (axes == 3) {
      const int32_t* p = rows + static_cast<int64_t>(tok) * 3;
      return make_int3(__ldg(p), __ldg(p + 1), __ldg(p + 2));
    }
    const int32_t p = __ldg(rows + tok);
    return make_int3(p, p, p);
  }

  // Ring entry of the group that `tok`, at KV position `pos`, starts.
  __device__ __forceinline__ int4 group_entry(int32_t tok, int32_t pos) const {
    return onecat::qsa_index::group_entry(at(tok), pos);
  }
};

// Rotary position of the group starting at KV position `pos`, given the slot's
// latest entry.
__device__ __forceinline__ int3 group_position(int32_t pos, int4 entry) {
  if (entry.w != pos) return make_int3(pos, pos, pos);
  return make_int3(pos + entry.x, pos + entry.y, pos + entry.z);
}

__device__ __forceinline__ int4 load_group_entry(const __half* ring,
                                                 int32_t slot) {
  return *reinterpret_cast<const int4*>(
      ring + static_cast<int64_t>(slot) * kRingSlotHalves + 4 * kRingRowHalves);
}

__device__ __forceinline__ void store_group_entry(__half* ring, int32_t slot,
                                                  int4 entry) {
  *reinterpret_cast<int4*>(ring + static_cast<int64_t>(slot) * kRingSlotHalves +
                           4 * kRingRowHalves) = entry;
}

}  // namespace onecat::qsa_index

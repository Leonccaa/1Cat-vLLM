// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Selection and summation order of the P2P RS+AG all-reduce (SM70).
//
// p2p_all_reduce chooses its kernels with these rules, and the copy path of a host-mapped group
// takes only all-reduces that the RS+AG kernels would serve and sums in their order, so both give
// the same bytes. The orders differ between the kernel bodies only in where a sum
// starts: the vectorised FP16 body adds the ranks onto rank 0's value; the vectorised FP32 body,
// the scalar tails and the unaligned (scalar) kernels add them onto +0.0f. That matters only for
// a sum whose inputs are all -0: -0 in the first case, +0 in the second. test_copy_allreduce
// compares both paths byte for byte on such sums in every body.
#pragma once

#include "comm/nvlink_comm_common.cuh"

#include <cstddef>
#include <cstdint>

namespace onecat::comm {

// The RS+AG kernels serve the all-reduces above the one-shot size.
constexpr bool rs_ag_serves(size_t count) { return count > kOneShotMaxElems; }

// The kernels take their vectorised bodies when send and receive buffer are both 16-byte aligned.
inline bool rs_ag_vectorised(const void* send_buf, const void* recv_buf) {
  return ((reinterpret_cast<uintptr_t>(send_buf) | reinterpret_cast<uintptr_t>(recv_buf)) &
          15u) == 0u;
}

// Number of leading elements that RS+AG sums starting from rank 0's value (the whole 8-element
// groups of the vectorised FP16 body); every other element is summed starting from +0.0f. That
// body works in chunks of kMaxSliceVec * W * 8 elements (whole 16-byte vectors,
// nvlink_allreduce.cu), so a full chunk has no tail: only the last chunk's tail starts from +0.0f.
inline size_t rs_ag_rank0_seeded(OnecatDtype dtype, size_t count, bool vectorised) {
  return (dtype == ONECAT_DTYPE_FP16 && vectorised) ? count / 8u * 8u : 0u;
}

}  // namespace onecat::comm

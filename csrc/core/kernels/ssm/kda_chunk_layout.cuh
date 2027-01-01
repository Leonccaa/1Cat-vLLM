// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: workspace layout of the KDA chunked prefill, shared by the size queries (kda_chunk_host.cu) and
// the forward (kda_chunk_prefill.cuh). Sections in the order documented in ops_ssm.h.
#pragma once

#include "kernels/ssm/kda_chunk_recurrent_common.cuh"

#include <cstddef>
#include <cstdint>

namespace onecat::kda_chunk {

constexpr size_t kSectionAlign = 256;

inline constexpr size_t align_up(size_t bytes) {
  return (bytes + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
}

// A section of FP16 pairs: the high halves, then the low halves in a section of the same shape.
struct PairSection {
  size_t hi;
  size_t lo;
};

// Workspace sections in the order documented in ops_ssm.h.
struct WorkspaceLayout {
  size_t g_cum;
  PairSection a_bar;
  PairSection p_mat;
  PairSection k_tilde;
  PairSection q_tilde;
  PairSection k_gate;
  size_t sequences;
  size_t total;
};

// The workspace holds one window: `capacity` chunks per head (window_capacity()), kChunk token rows each,
// and the list of its sequences (a window has at most as many as chunks).
inline WorkspaceLayout workspace_layout(int64_t capacity, int64_t heads) {
  const size_t window_chunks = static_cast<size_t>(capacity);
  const size_t chunk_rows = window_chunks * static_cast<size_t>(heads);
  const size_t rows = chunk_rows * kChunk;
  size_t next = 0;
  const auto section = [&next](size_t bytes) {
    const size_t at = next;
    next += align_up(bytes);
    return at;
  };
  const auto pair_section = [&section](size_t bytes) {
    PairSection s;
    s.hi = section(bytes);
    s.lo = section(bytes);
    return s;
  };
  WorkspaceLayout l;
  l.g_cum = section(chunk_rows * kHeadDim * sizeof(float));
  l.a_bar = pair_section(rows * kChunk * sizeof(__half));
  l.p_mat = pair_section(rows * kChunk * sizeof(__half));
  l.k_tilde = pair_section(rows * kHeadDim * sizeof(__half));
  l.q_tilde = pair_section(rows * kHeadDim * sizeof(__half));
  l.k_gate = pair_section(rows * kHeadDim * sizeof(__half));
  l.sequences = section(window_chunks * sizeof(WindowSequence));
  l.total = next;
  return l;
}

}  // namespace onecat::kda_chunk

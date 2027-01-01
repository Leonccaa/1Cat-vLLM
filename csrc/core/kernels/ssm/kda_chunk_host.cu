// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: host side of the KDA chunked prefill that does not depend on the architecture, exported by every
// library: what a step hands the chunk kernel and the workspace it needs (ops_ssm.h).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.

#include "kernels/ssm/kda_chunk_layout.cuh"
#include "runtime/internal.hpp"

#include <limits>

using namespace onecat::kda_chunk;

extern "C" {

OnecatStatus onecat_kda_chunk_count(const int32_t* query_start_loc, int32_t num_seqs, int32_t* num_chunk_seqs,
                                    int32_t* num_chunks) {
  if (query_start_loc == nullptr || num_seqs < 0 || num_chunk_seqs == nullptr || num_chunks == nullptr) {
    onecat::detail::set_last_error("onecat_kda_chunk_count: null pointer or negative num_seqs");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t seqs = 0;
  int32_t chunks = 0;
  int32_t longest = 0;
  bool has_shorter = false;
  for (int32_t s = 0; s < num_seqs; ++s) {
    if (query_start_loc[s + 1] < query_start_loc[s]) {
      onecat::detail::set_last_error("onecat_kda_chunk_count: query_start_loc decreases");
      return ONECAT_ERR_INVALID_ARG;
    }
    const int32_t tokens = query_start_loc[s + 1] - query_start_loc[s];
    const int32_t of_sequence = sequence_chunks(tokens);
    seqs += of_sequence > 0 ? 1 : 0;
    chunks += of_sequence;
    longest = of_sequence > longest ? of_sequence : longest;
    has_shorter = has_shorter || (tokens > 0 && of_sequence == 0);
  }
  // A mixed step (ops_ssm.h): the short sequences would run after the chunks instead of next to them.
  if (has_shorter && longest < ONECAT_KDA_CHUNK_MIXED_CHUNKS) {
    seqs = 0;
    chunks = 0;
  }
  *num_chunk_seqs = seqs;
  *num_chunks = chunks;
  return ONECAT_OK;
}

size_t onecat_kda_chunk_workspace_bytes(int32_t num_tokens, int32_t num_heads, int32_t window_chunks) {
  if (num_tokens <= 0 || num_heads <= 0 || window_chunks <= 0) {
    return 0;
  }
  return workspace_layout(window_capacity(num_tokens, window_chunks), num_heads).total;
}

int32_t onecat_kda_chunk_window_chunks(size_t workspace_bytes, int32_t num_heads) {
  if (num_heads <= 0) {
    return 0;
  }
  // The size grows with the chunks, so the largest window that fits is found by bisection. One section
  // alone takes more than num_heads * kChunk * kHeadDim bytes per chunk, which bounds the search (and
  // keeps the sizes it tries far from the range of size_t).
  const size_t bound = workspace_bytes / (static_cast<size_t>(num_heads) * kChunk * kHeadDim);
  const size_t most = static_cast<size_t>(std::numeric_limits<int32_t>::max());
  size_t fits = 0;
  size_t above = (bound < most ? bound : most) + 1;  // does not fit, or is past the int32 result
  while (above - fits > 1) {
    const size_t mid = fits + (above - fits) / 2;
    if (workspace_layout(static_cast<int64_t>(mid), num_heads).total <= workspace_bytes) {
      fits = mid;
    } else {
      above = mid;
    }
  }
  return static_cast<int32_t>(fits);
}

}  // extern "C"

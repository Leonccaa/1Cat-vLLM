// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: entry points of the global top-k that exchanges histograms instead of candidates, in
// three launches (mla_indexer_topk_shared.cuh) and in one (mla_indexer_topk_direct.cuh).

#include <algorithm>

#include "mla_indexer_topk_direct.cuh"
#include "mla_indexer_topk_shared.cuh"

extern "C" {

OnecatStatus onecat_attn_mla_index_topk_shared(
    const OnecatMlaTopkLocalDesc* desc, int32_t stage, int32_t ranks, int32_t rank,
    const uint16_t* all_hist, uint16_t* own_hist, uint32_t* meta, OnecatStream stream) {
  using namespace onecat::sm70::mla_topk_detail;
  const bool ok =
      desc != nullptr && stage >= 1 && stage <= 3 && ranks >= 1 && ranks <= 8 && rank >= 0 &&
      rank < ranks && meta != nullptr && desc->scores_fp16 && desc->token_to_seq &&
      desc->positions && desc->owned_lb && desc->owned_counts && desc->cand_blocks == nullptr &&
      desc->score_stride > 0 && desc->max_owned_blocks > 0 && desc->page_size_comp > 0 &&
      desc->ratio == 1 && desc->elem_group_size == 1 && desc->topk > 0 && desc->topk < 16384 &&
      (stage == 3 ? desc->out_topk_i32 != nullptr : own_hist != nullptr) &&
      (stage == 1 || all_hist != nullptr) &&
      (reinterpret_cast<uintptr_t>(desc->scores_fp16) & 15u) == 0u &&
      (desc->score_stride & 7) == 0;
  if (!ok) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_shared: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_index_topk_shared");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto rows = static_cast<unsigned int>(desc->num_rows);
  const __half* scores = static_cast<const __half*>(desc->scores_fp16);
  if (stage == 1) {
    mla_index_shared_hist1_kernel<<<rows, 256u, 0, cu_stream>>>(
        scores, desc->token_to_seq, desc->positions, desc->owned_lb, desc->owned_counts, own_hist,
        meta, desc->score_stride, desc->max_owned_blocks, desc->page_size_comp, desc->topk);
  } else if (stage == 2) {
    mla_index_shared_hist2_kernel<<<rows, 256u, 0, cu_stream>>>(
        scores, all_hist, own_hist, meta, desc->score_stride, desc->num_rows, ranks, rank,
        desc->topk);
  } else {
    mla_index_shared_emit_kernel<<<rows, 256u, 0, cu_stream>>>(
        scores, desc->token_to_seq, desc->owned_lb, all_hist, meta, desc->out_topk_i32,
        desc->score_stride, desc->max_owned_blocks, desc->page_size_comp, desc->num_rows, ranks,
        rank, desc->topk);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_index_topk_shared");
}

OnecatStatus onecat_attn_mla_index_topk_direct(
    OnecatComm comm, const OnecatMlaTopkLocalDesc* desc, OnecatStream stream) {
  using namespace onecat::sm70::mla_topk_detail;
  const bool ok =
      comm != nullptr && desc != nullptr && desc->scores_fp16 && desc->token_to_seq &&
      desc->positions && desc->owned_lb && desc->owned_counts && desc->cand_blocks == nullptr &&
      desc->out_topk_i32 && desc->score_stride > 0 && desc->max_owned_blocks > 0 &&
      desc->page_size_comp > 0 && desc->ratio == 1 && desc->elem_group_size == 1 &&
      desc->topk > 0 && desc->topk < 16384 && (desc->topk & 31) == 0 &&
      desc->num_rows <= kDirectMaxRows &&
      (reinterpret_cast<uintptr_t>(desc->scores_fp16) & 15u) == 0u &&
      (desc->score_stride & 7) == 0;
  if (!ok) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_direct: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const onecat::comm::P2PGroup* group = comm->p2p_group.get();
  constexpr int kRanks = onecat::comm::kTopkDirectRanks;
  if (comm->world_size != kRanks || group == nullptr ||
      group->topk_direct_state[comm->rank] == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_direct: no direct four-GPU group");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->num_rows <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_index_topk_direct");
  }
  IdxDirectPeers peers{};
  peers.tbl = group->dev_tables[comm->rank];
  for (int r = 0; r < kRanks; ++r) peers.buf[r] = group->topk_direct_buf[r];
  peers.mine = peers.buf[comm->rank];
  peers.state = group->topk_direct_state[comm->rank];
  peers.rank = comm->rank;
  const int splits = std::min(kDirectMaxSplits, kDirectMaxBlocks / desc->num_rows);
  const dim3 grid(static_cast<unsigned int>(splits), static_cast<unsigned int>(desc->num_rows));
  mla_index_topk_direct_kernel<kRanks><<<grid, 256u, 0, onecat::detail::unwrap_stream(stream)>>>(
      peers, static_cast<const __half*>(desc->scores_fp16), desc->token_to_seq, desc->positions,
      desc->owned_lb, desc->owned_counts, desc->out_topk_i32, desc->score_stride,
      desc->max_owned_blocks, desc->page_size_comp, desc->topk);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_index_topk_direct");
}

}  // extern "C"

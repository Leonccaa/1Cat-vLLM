// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Page selection on a tensor-parallel shard of the QSA index.
//!
//! Every rank scores the groups it stores, lists its best pages and merges the
//! lists of all ranks into the same `d_topk_pages` the full index would give.
//! Chunks follow from the step's shape alone, so ranks issue equal collectives.

use anyhow::{Result, ensure};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc,
    OnecatQsaScorerDesc, OnecatQsaShardSelectDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::shared::{Qwen4ExecView, Qwen4Shared};
use super::types::TargetStepPtrs;

impl Qwen4Shared {
    /// `(codec, shard rank, shard count)` of the index rows.
    fn index_rows(&self) -> (i32, i32, i32) {
        let (count, rank) = self.qsa_index.shards();
        let codec = i32::from(self.qsa_index.mode().is_int8());
        (codec, rank as i32, count as i32)
    }

    /// Struct-update base that tells the index writer which rows to store and
    /// how the model splits its rotary frequencies over [T, H, W].
    pub(super) fn pre_index_base(&self) -> OnecatQsaPreIndexDesc {
        let (idx_codec, idx_shard_rank, idx_shard_count) = self.index_rows();
        OnecatQsaPreIndexDesc {
            idx_codec,
            idx_shard_rank,
            idx_shard_count,
            mrope_section: self.mrope_section,
            interleaved_mrope: self.mrope_interleaved,
            ..Default::default()
        }
    }

    /// As `pre_index_base`, for the fused K/V and index writer.
    pub(super) fn fused_prep_base(&self) -> OnecatQsaFusedPrepDesc {
        let (idx_codec, idx_shard_rank, idx_shard_count) = self.index_rows();
        OnecatQsaFusedPrepDesc {
            idx_codec,
            idx_shard_rank,
            idx_shard_count,
            mrope_section: self.mrope_section,
            interleaved_mrope: self.mrope_interleaved,
            ..Default::default()
        }
    }
}

impl Qwen4ExecView<'_> {
    /// Selects pages for all rows of `scorer_desc`. Rows of sequences up to
    /// `gate_budget` tokens are left to the dense path, as on the full index.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_shard_select(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scorer_desc: &OnecatQsaScorerDesc,
        ptrs: &TargetStepPtrs,
        num_seqs: i32,
        gate_budget: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let comm = require_comm(comm, "sharded QSA index")?;
        let rows = scorer_desc.num_rows.max(0) as usize;
        let topk = sh.qsa_topk_num_pages as usize;
        let max_pages = scorer_desc.max_pages.max(0) as usize;
        let plan = sh.qsa_index.select_plan(rows, max_pages, topk);
        ensure!(
            plan.workspace_bytes() <= ws_bytes,
            "sharded QSA index needs {} B of workspace for {max_pages} pages, got {ws_bytes}",
            plan.workspace_bytes()
        );
        let local = ws_ptr.byte_add(plan.score_bytes);
        let gathered = local.byte_add(plan.local_bytes);
        let q_row_bytes = (sh.qsa_indexer_heads * sh.qsa_indexer_dim) as usize * 2;
        let (idx_codec, shard_rank, shard_count) = sh.index_rows();
        let mut off = 0;
        while off < rows {
            let n = plan.chunk_rows.min(rows - off);
            let desc = OnecatQsaShardSelectDesc {
                q_idx: DevicePtr::from_buf_offset(&sc.d_idx_q, off * q_row_bytes).as_ptr(),
                k_idx_shard: scorer_desc.k_idx_cache,
                block_table: scorer_desc.block_table,
                token_to_seq: ptrs.tok_to_seq.elem_add::<i32>(off).as_typed_ptr::<i32>(),
                query_positions: ptrs.positions.elem_add::<i32>(off).as_typed_ptr::<i32>(),
                seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                seq_lens_cb: scorer_desc.seq_lens,
                scores: ws_ptr.as_typed_mut_ptr::<f32>(),
                local_pairs: local.as_mut_ptr(),
                gathered_pairs: gathered.as_const().as_ptr(),
                out_topk_pages: DeviceMutPtr::from_buf(&sc.d_topk_pages)
                    .elem_add::<i32>(off * topk)
                    .as_typed_mut_ptr::<i32>(),
                num_seqs,
                num_rows: n as i32,
                max_pages: scorer_desc.max_pages,
                block_size: sh.kv_arena.block_size,
                topk_num_pages: topk as i32,
                min_sparse_kv_len: gate_budget,
                shard_rank,
                shard_count,
                idx_codec,
            };
            ops_attn::qsa_shard_select_score(sess, &desc, stream)?;
            ops_attn::qsa_shard_select_local(&desc, stream)?;
            // A candidate is one u64.
            ops_comm::all_gather(
                comm,
                local.as_const(),
                gathered,
                n * topk * 2,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            ops_attn::qsa_shard_select_merge(&desc, stream)?;
            off += n;
        }
        Ok(())
    }

    /// `pre_index_base` with the rotary positions of this step's tokens: the
    /// [T, H, W] ones of a prompt with a picture, else `rope_positions`.
    pub(super) fn pre_index_step_base(&self, rope_positions: DevicePtr) -> OnecatQsaPreIndexDesc {
        OnecatQsaPreIndexDesc {
            rope_positions: rope_positions.as_typed_ptr::<i32>(),
            mrope_positions: if self.has_active_mrope {
                self.mrope_positions_ptr.as_typed_ptr::<i32>()
            } else {
                std::ptr::null()
            },
            ..self.shared.pre_index_base()
        }
    }
}

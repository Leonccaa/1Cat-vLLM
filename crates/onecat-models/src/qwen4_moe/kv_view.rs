// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Dispatches Qwen4 KV writes and reads to the native arena or to host KV.
//!
//! Host KV is tested first, so the native layer arrays may be empty with it.

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::blocks::{AttnKv, DcpAttentionArgs, DcpAttentionState, PagedKvArena};
use crate::hostkv_pool::{HOSTKV_PHYS_DUMMY, HOSTKV_VIRTUAL_DUMMY};
use crate::hostkv_view::{HostKvLayer, HostKvViews, KvBases, KvReadRequest, KvWriteRequest};

use super::Qwen4MoeRank;
use super::shared::Qwen4ExecView;
use super::types::TargetStepPtrs;

#[cfg(test)]
#[path = "kv_view_tests.rs"]
mod tests;

/// A KV layer with the native arena that owns its geometry.
#[derive(Clone, Copy)]
pub(super) struct KvLayerRef<'a> {
    pub(super) arena: &'a PagedKvArena,
    pub(super) layer: HostKvLayer,
    pub(super) more_draft: bool,
}

impl<'a> KvLayerRef<'a> {
    pub(super) fn mtp(arena: &'a PagedKvArena, li: usize) -> Self {
        Self {
            arena,
            layer: HostKvLayer::Mtp(li),
            more_draft: false,
        }
    }

    fn index(&self) -> usize {
        let (HostKvLayer::Main(li) | HostKvLayer::Mtp(li)) = self.layer;
        li
    }
}

/// Target of one layer's KV write.
#[derive(Clone, Copy)]
pub(super) struct KvWriteTarget {
    pub(super) bases: KvBases,
    pub(super) slots: DevicePtr,
    pub(super) tiered: bool,
}

/// `(num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq)`.
pub(super) type AttnDims = (i32, i32, i32, i32, i32);

/// Rows of sequences up to the dense budget are never selected. The read rule
/// of `KvReadRequest` covers them only while the budget fits in the top-k.
fn check_dense_budget(budget: i32, topk_pages: i32, block_size: i32) -> Result<()> {
    ensure!(
        block_size > 0 && budget <= topk_pages.saturating_mul(block_size),
        "host KV: QSA dense budget {budget} exceeds {topk_pages} pages of {block_size} tokens"
    );
    Ok(())
}

impl Qwen4MoeRank {
    /// Routes the Main path's KV through `views` from the next step on.
    /// Call before any graph capture.
    pub fn attach_hostkv(&mut self, views: Box<dyn HostKvViews>) -> Result<()> {
        let sh = &self.shared;
        ensure!(
            sh.tiered_kv.is_none(),
            "host KV and native tiered KV are mutually exclusive"
        );
        check_dense_budget(
            sh.qsa_indexer_budget,
            sh.qsa_topk_num_pages,
            sh.kv_arena.block_size,
        )?;
        self.hostkv = Some(views);
        Ok(())
    }
}

impl Qwen4ExecView<'_> {
    pub(super) fn main_kv(&self, li: usize) -> KvLayerRef<'_> {
        KvLayerRef {
            arena: &self.shared.kv_arena,
            layer: HostKvLayer::Main(li),
            more_draft: false,
        }
    }

    pub(super) fn begin_kv_write(
        &self,
        kv: KvLayerRef<'_>,
        logical_slots: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<KvWriteTarget> {
        if let Some(hostkv) = self.hostkv {
            let req = KvWriteRequest {
                prefill: self.prefill,
                more_draft: kv.more_draft,
                layer: kv.layer,
                logical_slots,
                num_tokens,
            };
            let view = hostkv.prepare_write(&req, stream)?;
            return Ok(KvWriteTarget {
                bases: view.bases,
                slots: view.slots,
                tiered: false,
            });
        }
        let (slots, tiered) = match (kv.layer, self.dcp) {
            (HostKvLayer::Main(li), _) => {
                self.tiered_prepare_kv_write(li, logical_slots, num_tokens, stream)?
            }
            (HostKvLayer::Mtp(_), Some(dcp)) => (
                dcp.map_slots(logical_slots, num_tokens, kv.arena, stream)?,
                false,
            ),
            (HostKvLayer::Mtp(_), None) => (logical_slots, false),
        };
        Ok(KvWriteTarget {
            bases: KvBases::from_layer(&kv.arena.layers[kv.index()]),
            slots,
            tiered,
        })
    }

    /// Returns whether native tiered reads must pin the rows just written.
    pub(super) fn finish_kv_write(
        &self,
        kv: KvLayerRef<'_>,
        logical_slots: DevicePtr,
        num_tokens: i32,
        tiered: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        if let Some(hostkv) = self.hostkv {
            let req = KvWriteRequest {
                prefill: self.prefill,
                more_draft: kv.more_draft,
                layer: kv.layer,
                logical_slots,
                num_tokens,
            };
            hostkv.after_write(&req, stream)?;
            return Ok(false);
        }
        match kv.layer {
            HostKvLayer::Main(li) => {
                self.tiered_after_kv_write(li, logical_slots, num_tokens, tiered, stream)
            }
            HostKvLayer::Mtp(_) => Ok(false),
        }
    }

    /// Call after page selection. `flags` are `(pin_active_writes, tiered)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_kv_read(
        &self,
        kv: KvLayerRef<'_>,
        sparse: bool,
        ptrs: &TargetStepPtrs,
        dims: AttnDims,
        flags: (bool, bool),
        workspace: (DeviceMutPtr, usize),
        stream: OnecatStream,
    ) -> Result<AttnKv> {
        let (num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq) = dims;
        let block_table = DevicePtr::from_buf(self.d_block_table);
        if let Some(hostkv) = self.hostkv {
            let (topk_pages, topk_num_pages) = if sparse {
                (
                    DevicePtr::from_buf(&self.scratch.d_topk_pages),
                    self.shared.qsa_topk_num_pages,
                )
            } else {
                (DevicePtr::null(), 0)
            };
            let view = hostkv.resolve_read(
                &KvReadRequest {
                    layer: kv.layer,
                    block_table,
                    topk_pages,
                    topk_num_pages,
                    seq_lens: ptrs.seq_lens,
                    query_start: ptrs.q_start,
                    query_positions: ptrs.positions,
                    token_to_seq: ptrs.tok_to_seq,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    max_kv_len,
                    max_blocks_per_seq,
                    workspace: workspace.0,
                    workspace_bytes: workspace.1,
                },
                stream,
            )?;
            return Ok(AttnKv {
                bases: view.bases,
                block_table: view.block_table,
                virtual_dummy: HOSTKV_VIRTUAL_DUMMY,
                phys_dummy: HOSTKV_PHYS_DUMMY,
            });
        }
        let block_table = match kv.layer {
            HostKvLayer::Main(li) => self.tiered_resolve_attn_bt(
                li,
                sparse,
                ptrs,
                (num_seqs, num_tokens, max_blocks_per_seq),
                flags,
                stream,
            )?,
            HostKvLayer::Mtp(_) => block_table,
        };
        Ok(AttnKv::native(kv.arena, kv.index(), block_table))
    }

    /// Runs one layer's DCP attention. `flags` are `(pin_active_writes, tiered)`; only active
    /// native tiering may split a sparse prefill into sub-chunks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_dcp_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dcp: &DcpAttentionState,
        li: usize,
        use_sparse: bool,
        gate_ptr: DevicePtr,
        ptrs: &TargetStepPtrs,
        dims: AttnDims,
        softmax_scale: f32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        flags: (bool, bool),
        stream: OnecatStream,
    ) -> Result<bool> {
        if use_sparse
            && flags.1
            && let Some(gf) = self.try_run_tiered_sparse_prefill_subchunked(
                sess,
                comm,
                li,
                gate_ptr,
                ptrs,
                dims,
                softmax_scale,
                ws_ptr,
                ws_bytes,
                flags,
                stream,
            )?
        {
            return Ok(gf);
        }
        let (num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq) = dims;
        let sh = self.shared;
        let sc = self.scratch;
        let layer = self.main_kv(li);
        let ws = (ws_ptr, ws_bytes);
        let kv = self.resolve_kv_read(layer, use_sparse, ptrs, dims, flags, ws, stream)?;
        dcp.forward_attention(
            sess,
            comm,
            &DcpAttentionArgs {
                q: DevicePtr::from_buf(&sc.d_qkv),
                kv_arena: &sh.kv_arena,
                kv,
                topk_pages: if use_sparse {
                    DevicePtr::from_buf(&sc.d_topk_pages)
                } else {
                    DevicePtr::null()
                },
                seq_lens: ptrs.seq_lens,
                query_start_loc: ptrs.q_start,
                query_positions: ptrs.positions,
                q_gate: gate_ptr,
                output: DeviceMutPtr::from_buf(&sc.d_attn_out),
                workspace: ws_ptr,
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                topk_num_pages: if use_sparse { sh.qsa_topk_num_pages } else { 0 },
                softmax_scale,
                is_causal: true,
            },
            stream,
        )?;
        Ok(true)
    }

    /// Ends a target layer range that ran attention.
    pub(super) fn end_kv_segment(&self, stream: OnecatStream) -> Result<()> {
        match self.hostkv {
            Some(hostkv) => hostkv.end_segment(stream),
            None => self.tiered_join_write_behind(stream),
        }
    }

    /// Ends an MTP step; native KV has nothing to join there.
    pub(super) fn end_hostkv_segment(&self, stream: OnecatStream) -> Result<()> {
        self.hostkv.map_or(Ok(()), |h| h.end_segment(stream))
    }

    /// Settles work already enqueued by a layer range that is being cancelled.
    pub(super) fn abandon_layers(&self, stream: OnecatStream) -> Result<()> {
        if let Some(ple_scratch) = self.ple_scratch
            && ple_scratch.pending_async_wait.replace(false)
        {
            ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
        }
        self.end_hostkv_segment(stream)
    }
}

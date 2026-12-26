// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Qwen4-MoE Unified Tiered Host KV Glue (Zero-Overhead Fast Path + Active Overflow).
//
// Keeps `qsa.rs` and `layers.rs` strictly <= 800 LOC while wiring:
//   - Fast Path (`!overflow_active`): ZERO extra kernel launches (exact GPU-resident path).
//   - Overflow Path (`overflow_active`): `prepare_layer_writes` -> KV write -> async
//     `flush_layer_writes` -> QSA Scorer+TopK -> `resolve_layer_read` -> Attention ->
//     single CUDA-Graph-safe `join_write_behind` at the end of the forward pass.

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatQsaSparseAttnDesc, OnecatStream, Session};
use onecat_plan::{HostKvPlan, KvCodecKind, compact_kv_page_bytes};

use crate::blocks::{
    DcpAttentionArgs, PagedKvArena, TIERED_OVERFLOW_GRAPH_BIT, TieredKvConfig, TieredKvShared,
};

use super::Qwen4MoeRank;
use super::shared::Qwen4ExecView;
use super::types::TargetStepPtrs;

const MAX_IDX_VRAM_FRACTION: f64 = 0.60;
const MIN_HOT_VIRTUAL_BLOCKS: usize = 64;

/// KV codec of the MTP draft layers. With host RAM behind the main KV they alone keep a page on the
/// GPU for every virtual block, so their size bounds the pool. Every draft is checked by the target,
/// so INT8 there can cost accepted tokens but never change an answer. Without DCP the draft keeps
/// the target's codec: its fast decode kernels read FP16 only.
pub(super) fn mtp_kv_codec(target: KvCodecKind, dcp_size: usize, host_backed: bool) -> KvCodecKind {
    onecat_plan::resolve_mtp_draft_kv_codec(target, dcp_size, host_backed)
}

/// Computes exact `(total_virtual_blocks, l1_hot_virtual_blocks)` for Qwen4 Active Sparse Host KV
/// from actual post-load `avail_kv_bytes` and `plan.host_kv.active_host_bytes_per_rank`.
/// Returns `None` if Host RAM does not expand beyond `native_usable_blocks`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_qwen4_tiered_kv_geometry(
    host_kv: &HostKvPlan,
    avail_kv_bytes: usize,
    native_usable_blocks: usize,
    num_kv_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    kv_codec: KvCodecKind,
    dcp_size: usize,
    qsa_idx_block_bytes: usize,
    mtp_kv_layers: usize,
    extra_gpu_per_vblock: usize,
) -> Option<(usize, usize)> {
    if !host_kv.active_sparse_enabled()
        || num_kv_layers == 0
        || block_size == 0
        || host_kv.active_host_bytes_per_rank == 0
    {
        return None;
    }
    let dcp = dcp_size.max(1);
    let page_bytes = compact_kv_page_bytes(block_size, local_kv_heads, head_dim, kv_codec);
    let host_bytes_per_phys = num_kv_layers.checked_mul(page_bytes)?;
    if host_bytes_per_phys == 0 {
        return None;
    }
    let host_phys_blocks = (host_kv.active_host_bytes_per_rank as usize) / host_bytes_per_phys;
    let host_virt_blocks = host_phys_blocks.saturating_mul(dcp);

    // Per-virtual-block GPU VRAM footprint: this rank's QSA index rows + directory maps + any
    // non-ring draft/MTP KV kept GPU-resident.
    let idx_bytes = (num_kv_layers + mtp_kv_layers).saturating_mul(qsa_idx_block_bytes);
    let dir_per_vblock = (num_kv_layers * 8) / dcp + 8;
    let fixed_gpu_per_vblock = idx_bytes
        .saturating_add(dir_per_vblock)
        .saturating_add(extra_gpu_per_vblock)
        .max(1);

    let max_fixed_vram = ((avail_kv_bytes as f64) * MAX_IDX_VRAM_FRACTION) as usize;
    let max_indexable = (i32::MAX as usize) / block_size - 2;
    let gpu_bounded_virt = (max_fixed_vram / fixed_gpu_per_vblock).min(max_indexable);

    let total_virt = ((host_virt_blocks.min(gpu_bounded_virt)) / dcp) * dcp;
    if total_virt <= native_usable_blocks {
        return None;
    }

    let fixed_vram_used = (total_virt + 1).saturating_mul(fixed_gpu_per_vblock);
    let hot_vram_avail = avail_kv_bytes.saturating_sub(fixed_vram_used);
    // Reserve ~24 MiB for `TieredKvLaneScratch` (`d_resolved_block_table` + `d_phys_write_slots`)
    // and GPU hot directory headers.
    let hot_vram_net = hot_vram_avail.saturating_sub(24 * 1024 * 1024);
    let hot_bytes_per_vblock = (num_kv_layers.saturating_mul(page_bytes + 20) / dcp).max(1);
    let l1_hot_virt = ((hot_vram_net / hot_bytes_per_vblock)
        .min(total_virt)
        .saturating_sub(dcp)
        / dcp)
        * dcp;
    if l1_hot_virt < MIN_HOT_VIRTUAL_BLOCKS.min(native_usable_blocks) || total_virt <= l1_hot_virt {
        return None;
    }
    Some((total_virt, l1_hot_virt))
}

/// Allocates `PagedKvArena` and optional `TieredKvShared` for Qwen4-MoE, returning
/// `(kv_arena, tiered_kv, total_virtual_blocks, idx_total_blocks)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_qwen4_kv_arena_and_tiered(
    sess: &Session,
    host_kv: &HostKvPlan,
    avail_kv_bytes: usize,
    native_total_kv_blocks: usize,
    num_kv_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    kv_codec: KvCodecKind,
    dcp_size: usize,
    dcp_rank: usize,
    has_qsa_indexer: bool,
    qsa_idx_block_bytes: usize,
    mtp_kv_layers: usize,
    lend_indices: bool,
    df_kv_per_block: usize,
    max_step_tokens: usize,
    max_batch: usize,
    rank: usize,
    stream: OnecatStream,
) -> Result<(PagedKvArena, Option<TieredKvShared>, usize, usize)> {
    let native_usable = native_total_kv_blocks.saturating_sub(1);
    let mtp_kv_per_block = if mtp_kv_layers > 0 {
        // Counts only if the pool below gets its host RAM.
        let codec = mtp_kv_codec(kv_codec, dcp_size, true);
        let page = compact_kv_page_bytes(block_size, local_kv_heads, head_dim, codec);
        (mtp_kv_layers * page) / dcp_size.max(1)
    } else {
        0
    };
    let geom = if has_qsa_indexer {
        compute_qwen4_tiered_kv_geometry(
            host_kv,
            avail_kv_bytes,
            native_usable,
            num_kv_layers,
            block_size,
            local_kv_heads,
            head_dim,
            kv_codec,
            dcp_size,
            qsa_idx_block_bytes,
            mtp_kv_layers,
            df_kv_per_block.saturating_add(mtp_kv_per_block),
        )
    } else {
        None
    };
    let (arena_blocks, total_virt, idx_blocks) = match geom {
        Some((tv, hv)) => (hv + 1, tv, tv + 1),
        None => (
            native_total_kv_blocks,
            native_usable,
            native_total_kv_blocks,
        ),
    };
    let kv_arena = PagedKvArena::alloc_dcp(
        sess,
        num_kv_layers,
        arena_blocks,
        block_size,
        local_kv_heads,
        head_dim,
        kv_codec,
        dcp_size,
        dcp_rank,
        stream,
    )?;
    let tiered_kv = match geom {
        Some((tv, hv)) => Some(TieredKvShared::alloc(
            sess,
            &kv_arena,
            TieredKvConfig {
                loan_block_bytes: if lend_indices { qsa_idx_block_bytes } else { 0 },
                total_virtual_blocks: tv,
                l1_hot_virtual_blocks: hv,
                max_step_tokens,
                max_miss_capacity: (max_batch * 256).max(max_step_tokens).max(1024),
            },
            rank,
            stream,
        )?),
        None => None,
    };
    Ok((kv_arena, tiered_kv, total_virt, idx_blocks))
}

/// All ranks must split the same queries, even when a larger local pool could
/// serve the entire pass. The shared limit counts virtual blocks, not DCP pages.
fn prefill_read_slots(local: usize, common_blocks: usize, dcp: usize, writes: usize) -> usize {
    local.min(common_blocks / dcp).saturating_sub(writes)
}

/// How many queries of a prompt pass one sparse attention call may take so that every page they read
/// has one of the `avail_read` hot slots; `None` when the whole pass fits in one call.
///
/// A sequence never reads more pages than it has blocks, however many queries read them. Only
/// `queries * topk` would cut a pass over a short conversation into dozens of calls. `kv_blocks` is the
/// longest sequence's; its blocks are counted as if one DCP rank held them all.
fn prefill_sub_queries(
    avail_read: usize,
    topk: usize,
    num_seqs: usize,
    num_tokens: usize,
    kv_blocks: usize,
) -> Option<usize> {
    let raw_sub = (avail_read / topk.max(1)).max(1);
    if num_tokens <= raw_sub || num_seqs * kv_blocks <= avail_read {
        return None;
    }
    if kv_blocks <= avail_read {
        return Some(num_tokens);
    }
    Some(if raw_sub >= 64 {
        ((raw_sub / 64) * 64).min(256)
    } else if raw_sub >= 16 {
        (raw_sub / 16) * 16
    } else {
        raw_sub
    })
}

impl Qwen4ExecView<'_> {
    /// Returns `(kv_slot_mapping, tiered_active)` for layer `li`.
    /// Fast Path (`!overflow_active`) executes ZERO extra kernels and matches native GPU/DCP.
    #[inline]
    pub(super) fn tiered_prepare_kv_write(
        &self,
        li: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, bool)> {
        let sh = self.shared;
        if let (Some(tkv), Some(sc_tkv)) = (sh.tiered_kv.as_ref(), self.tiered_scratch)
            && tkv.is_overflow_active()
        {
            let slots = sc_tkv.prepare_layer_writes(
                tkv,
                &sh.kv_arena,
                li,
                virtual_slots,
                num_tokens,
                stream,
            )?;
            return Ok((slots, true));
        }
        let slots = if let Some(dcp) = self.dcp {
            dcp.map_slots(virtual_slots, num_tokens, &sh.kv_arena, stream)?
        } else {
            virtual_slots
        };
        Ok((slots, false))
    }

    /// Launches async write-behind D2H flush for layer `li` when Active Overflow is engaged.
    /// Returns `true` when async write-behind is in-flight so `resolve_layer_read` pins writes.
    #[inline]
    pub(super) fn tiered_after_kv_write(
        &self,
        li: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        tiered_active: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        if !tiered_active {
            return Ok(false);
        }
        if let (Some(tkv), Some(sc_tkv)) = (self.shared.tiered_kv.as_ref(), self.tiered_scratch) {
            return sc_tkv.flush_layer_writes(
                tkv,
                &self.shared.kv_arena,
                li,
                virtual_slots,
                num_tokens,
                stream,
            );
        }
        Ok(false)
    }

    /// Resolves sparse (or dense) visible pages into GPU L1 hot slots and returns the attention
    /// `block_table` pointer (`self.d_block_table` with 0 overhead on Fast Path; remapped hot
    /// `d_resolved_block_table` on Active Overflow).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn tiered_resolve_attn_bt(
        &self,
        li: usize,
        use_sparse: bool,
        ptrs: &TargetStepPtrs,
        dims: (i32, i32, i32),
        flags: (bool, bool),
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let (num_seqs, num_tokens, max_blocks_per_seq) = dims;
        let (pin_active_writes, tiered_active) = flags;
        let virt_bt = DevicePtr::from_buf(self.d_block_table);
        if !tiered_active {
            return Ok(virt_bt);
        }
        let sh = self.shared;
        let (Some(tkv), Some(sc_tkv)) = (sh.tiered_kv.as_ref(), self.tiered_scratch) else {
            return Ok(virt_bt);
        };
        let (topk_ptr, topk_num) = if use_sparse {
            (
                DevicePtr::from_buf(&self.scratch.d_topk_pages),
                sh.qsa_topk_num_pages,
            )
        } else {
            (DevicePtr::null(), 0)
        };
        sc_tkv.resolve_layer_read(
            tkv,
            &sh.kv_arena,
            li,
            virt_bt,
            topk_ptr,
            ptrs.seq_lens,
            ptrs.q_start,
            ptrs.positions,
            num_seqs,
            num_tokens,
            max_blocks_per_seq,
            topk_num,
            true,
            pin_active_writes,
            stream,
        )
    }

    /// Zero-overflow query-sub-chunked sparse prefill attention for Active Sparse Host KV.
    ///
    /// Guarantees `sub_q * topk_num_pages <= partition_hot_capacity - write_pages` on every
    /// sub-chunk so GPU L1 hot-slot resolution can mathematically NEVER overflow (`kCntOverflow=0`)
    /// during long-context 4K-chunk prefill (e.g. 500K-1M context on tight VRAM), while keeping
    /// Q/K/V GEMMs, GDN, QSA Scorer, TopK, O-proj, and MoE at full `M = 4096` Tensor Core speed.
    /// Returns `Ok(Some(gate_fused))` if handled, or `Ok(None)` when single-shot fits safely.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_tiered_sparse_prefill_subchunked(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        li: usize,
        gate_ptr: DevicePtr,
        ptrs: &TargetStepPtrs,
        dims: (i32, i32, i32, i32, i32),
        softmax_scale: f32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        flags: (bool, bool),
        stream: OnecatStream,
    ) -> Result<Option<bool>> {
        let (num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq) = dims;
        let (pin_active_writes, tiered_active) = flags;
        if !tiered_active || max_q_len <= 8 || num_seqs <= 0 || num_tokens <= 0 {
            return Ok(None);
        }
        let sh = self.shared;
        let sc = self.scratch;
        let (Some(tkv), Some(sc_tkv)) = (sh.tiered_kv.as_ref(), self.tiered_scratch) else {
            return Ok(None);
        };
        let q_starts = sc_tkv.query_start_loc();
        if q_starts.len() <= (num_seqs as usize) {
            return Ok(None);
        }
        let part_hot = tkv.partition_hot_capacity(sc_tkv.lane_id());
        let dcp = sh.kv_arena.dcp_size.max(1);
        let blk_sz = sh.kv_arena.block_size.max(1) as usize;
        let write_pages =
            ((num_tokens as usize) / blk_sz + (num_seqs as usize) * 2).div_ceil(dcp) + 16;
        let avail_read = prefill_read_slots(part_hot, tkv.prefill_block_limit(), dcp, write_pages);
        let topk_num = sh.qsa_topk_num_pages.max(1) as usize;
        let kv_blocks = (max_kv_len.max(1) as usize).div_ceil(blk_sz);
        let Some(safe_sub_q) = prefill_sub_queries(
            avail_read,
            topk_num,
            num_seqs as usize,
            num_tokens as usize,
            kv_blocks,
        ) else {
            return Ok(None);
        };
        let safe_sub_q = safe_sub_q as i32;

        let q_dim_local = (sh.local_q_heads * sh.head_dim) as usize;
        let kv = &sh.kv_arena.layers[li];
        let ks = DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref());

        for s in 0..(num_seqs as usize) {
            let s_beg = q_starts[s].max(0);
            let s_end = q_starts[s + 1].clamp(s_beg, num_tokens);
            let mut q_off = s_beg;
            while q_off < s_end {
                let cur_q = (s_end - q_off).min(safe_sub_q);
                let q_off_u = q_off as usize;
                let sub_bt_src = DevicePtr::from_buf_offset(
                    self.d_block_table,
                    s * (max_blocks_per_seq as usize) * 4,
                );
                let sub_seq_lens = ptrs.seq_lens.byte_add(s * 4);
                let sub_topk = DevicePtr::from_buf_offset(&sc.d_topk_pages, q_off_u * topk_num * 4);
                let sub_pos = ptrs.positions.byte_add(q_off_u * 4);
                let sub_q_start = sc_tkv.sub_q_start_ptr(cur_q as usize);
                let sub_q = DevicePtr::from_buf_offset(&sc.d_qkv, q_off_u * q_dim_local * 2);
                let sub_out =
                    DeviceMutPtr::from_buf_offset(&sc.d_attn_out, q_off_u * q_dim_local * 2);
                let sub_gate = if gate_ptr.is_null() {
                    DevicePtr::null()
                } else {
                    gate_ptr.byte_add(q_off_u * q_dim_local * 2)
                };

                let attn_bt = sc_tkv.resolve_layer_read(
                    tkv,
                    &sh.kv_arena,
                    li,
                    sub_bt_src,
                    sub_topk,
                    sub_seq_lens,
                    sub_q_start,
                    sub_pos,
                    1,
                    cur_q,
                    max_blocks_per_seq,
                    sh.qsa_topk_num_pages,
                    true,
                    pin_active_writes,
                    stream,
                )?;

                if let Some(dcp_st) = self.dcp {
                    dcp_st.forward_attention(
                        sess,
                        comm,
                        &DcpAttentionArgs {
                            q: sub_q,
                            kv_arena: &sh.kv_arena,
                            kv_layer_idx: li,
                            block_table: attn_bt,
                            topk_pages: sub_topk,
                            seq_lens: sub_seq_lens,
                            query_start_loc: sub_q_start,
                            query_positions: sub_pos,
                            q_gate: sub_gate,
                            output: sub_out,
                            workspace: ws_ptr,
                            workspace_bytes: ws_bytes,
                            num_seqs: 1,
                            num_tokens: cur_q,
                            max_q_len: cur_q,
                            max_kv_len,
                            max_blocks_per_seq,
                            topk_num_pages: sh.qsa_topk_num_pages,
                            softmax_scale,
                            is_causal: true,
                        },
                        stream,
                    )?;
                } else {
                    ops_attn::qsa_sparse_attention(
                        sess,
                        &OnecatQsaSparseAttnDesc {
                            q: sub_q.as_ptr(),
                            k_cache: kv.k_cache.as_ptr(),
                            v_cache: kv.v_cache.as_ptr(),
                            k_scales: ks.as_ptr(),
                            v_scales: vs.as_ptr(),
                            block_table: attn_bt.as_typed_ptr::<i32>(),
                            topk_pages: sub_topk.as_typed_ptr::<i32>(),
                            token_to_seq: sc_tkv.sub_zero_t2s_ptr().as_typed_ptr::<i32>(),
                            seq_lens: sub_seq_lens.as_typed_ptr::<i32>(),
                            query_positions: sub_pos.as_typed_ptr::<i32>(),
                            output: sub_out.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_seqs: 1,
                            num_tokens: cur_q,
                            topk_num_pages: sh.qsa_topk_num_pages,
                            max_blocks_per_seq,
                            num_q_heads: sh.local_q_heads,
                            num_kv_heads: sh.local_kv_heads,
                            head_dim: sh.head_dim,
                            block_size: sh.kv_arena.block_size,
                            softmax_scale,
                            kv_codec: sh.kv_arena.kv_codec,
                        },
                        stream,
                    )?;
                }
                q_off += cur_q;
            }
        }
        Ok(Some(self.dcp.is_some()))
    }

    /// Runs DCP attention with automatic zero-overflow sub-chunking when Active Sparse Host KV
    /// is active during long-context sparse prefill, or single-shot DCP attention otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_dcp_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dcp: &crate::blocks::DcpAttentionState,
        li: usize,
        use_sparse: bool,
        gate_ptr: DevicePtr,
        ptrs: &TargetStepPtrs,
        dims: (i32, i32, i32, i32, i32),
        softmax_scale: f32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        flags: (bool, bool),
        stream: OnecatStream,
    ) -> Result<bool> {
        if use_sparse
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
        let attn_bt = self.tiered_resolve_attn_bt(
            li,
            use_sparse,
            ptrs,
            (num_seqs, num_tokens, max_blocks_per_seq),
            flags,
            stream,
        )?;
        dcp.forward_attention(
            sess,
            comm,
            &DcpAttentionArgs {
                q: DevicePtr::from_buf(&sc.d_qkv),
                kv_arena: &sh.kv_arena,
                kv_layer_idx: li,
                block_table: attn_bt,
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

    /// Closes the CUDA-Graph-safe write-behind fork-join edge at the end of a layer range.
    #[inline]
    pub(super) fn tiered_join_write_behind(&self, stream: OnecatStream) -> Result<()> {
        if let (Some(tkv), Some(sc_tkv)) = (self.shared.tiered_kv.as_ref(), self.tiered_scratch)
            && tkv.is_overflow_active()
        {
            sc_tkv.join_write_behind(tkv, stream)?;
        }
        Ok(())
    }
}

impl Qwen4MoeRank {
    /// Active dummy KV block ID for padded step/graph rows:
    ///   - Fast Path (`!overflow_active`): `kv_arena.dummy_block` (`l1_hot_virtual_blocks`)
    ///   - Active Overflow (`overflow_active`): `tiered_kv.virtual_dummy_block()` (`total_virtual_blocks`)
    #[inline]
    pub(super) fn active_dummy_kv_block(&self) -> i32 {
        match self.shared.tiered_kv.as_ref() {
            Some(tkv) if tkv.is_overflow_active() => tkv.virtual_dummy_block(),
            _ => self.shared.kv_arena.dummy_block,
        }
    }

    #[inline]
    pub(super) fn usable_kv_blocks_impl(&self) -> usize {
        self.shared
            .tiered_kv
            .as_ref()
            .map_or(self.shared.kv_arena.usable_blocks, |t| {
                t.total_virtual_blocks()
            })
    }

    #[inline]
    pub(super) fn l1_hot_kv_blocks_impl(&self) -> usize {
        self.shared
            .tiered_kv
            .as_ref()
            .map_or(self.shared.kv_arena.usable_blocks, |t| {
                t.l1_hot_virtual_blocks()
            })
    }

    #[inline]
    pub(super) fn tiered_kv_overflow_active_impl(&self) -> bool {
        self.shared
            .tiered_kv
            .as_ref()
            .is_some_and(|t| t.is_overflow_active())
    }

    #[inline]
    pub(super) fn active_graph_key_bit(&self) -> u64 {
        if self.tiered_kv_overflow_active_impl() {
            TIERED_OVERFLOW_GRAPH_BIT
        } else {
            0
        }
    }

    #[inline]
    pub(super) fn active_sub_key_bit(&self) -> usize {
        if self.tiered_kv_overflow_active_impl() {
            0x8000
        } else {
            0
        }
    }

    pub(super) fn sync_tiered_kv_state_impl(
        &mut self,
        sess: &Session,
        dirty_generations: &[(i32, u64)],
        overflow_active: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref tkv) = self.shared.tiered_kv else {
            return Ok(());
        };
        let prev = tkv.is_overflow_active();
        tkv.sync_state(
            sess,
            &self.shared.kv_arena,
            dirty_generations,
            overflow_active,
            stream,
        )?;
        // When crossing between Fast Path and Active Overflow, active_dummy_kv_block() changes,
        // so invalidate cached DFlash2/MTP block-table diffs cleanly.
        if prev != overflow_active {
            if let Some(ref mut df) = self.dflash2 {
                df.invalidate_bt_cache();
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.invalidate_bt_cache();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use onecat_plan::HostKvTierMode;

    use super::*;

    #[test]
    fn the_draft_layers_kv_shrinks_only_behind_a_host_backed_pool() {
        use KvCodecKind::{Fp16, Int8PerTokenHead};
        assert_eq!(mtp_kv_codec(Fp16, 2, true), Int8PerTokenHead);
        assert_eq!(mtp_kv_codec(Fp16, 2, false), Fp16);
        assert_eq!(mtp_kv_codec(Fp16, 1, true), Fp16);
        assert_eq!(mtp_kv_codec(Int8PerTokenHead, 2, true), Int8PerTokenHead);
    }

    /// Qwen 3.8 Flash-Next on four V100-32GB with 120 GB of host RAM: the GPUs bound the pool.
    #[test]
    fn the_smaller_draft_kv_enlarges_a_pool_that_the_gpus_bound() {
        let host_kv = HostKvPlan {
            mode: HostKvTierMode::UnifiedActiveSparse,
            active_host_bytes_per_rank: 24_159_191_040,
            total_virtual_blocks: 245_760,
            ..HostKvPlan::default()
        };
        let blocks = |draft: KvCodecKind| {
            let page = compact_kv_page_bytes(16, 1, 256, draft);
            compute_qwen4_tiered_kv_geometry(
                &host_kv,
                3_331 << 20,
                30_000,
                12,
                16,
                1,
                256,
                KvCodecKind::Fp16,
                2,
                4 * 128 * 2,
                1,
                page / 2,
            )
            .unwrap()
            .0
        };
        let (fp16, int8) = (
            blocks(KvCodecKind::Fp16),
            blocks(KvCodecKind::Int8PerTokenHead),
        );
        assert!(int8 * 100 > fp16 * 122, "{fp16} to {int8} blocks");
    }

    // Qwen 3.8 Flash-Next: 6,968 hot slots, 81 of them for the pass's own writes, 129 pages a query.
    const AVAIL: usize = 6_887;
    const TOPK: usize = 129;

    #[test]
    fn a_prompt_whose_blocks_all_fit_is_read_in_one_call() {
        assert_eq!(prefill_sub_queries(AVAIL, TOPK, 1, 2_048, 650), None);
        assert_eq!(prefill_sub_queries(AVAIL, TOPK, 1, 2_048, AVAIL), None);
        assert_eq!(prefill_sub_queries(AVAIL, TOPK, 4, 2_048, 1_700), None);
    }

    #[test]
    fn prompts_that_fit_alone_but_not_together_are_read_one_by_one() {
        assert_eq!(
            prefill_sub_queries(AVAIL, TOPK, 4, 2_048, 1_800),
            Some(2_048)
        );
    }

    #[test]
    fn a_longer_prompt_is_cut_so_that_its_queries_fit() {
        for (avail, topk) in [(AVAIL, TOPK), (40_000, TOPK), (1_000, TOPK), (6_887, 33)] {
            let n = prefill_sub_queries(avail, topk, 1, 4_096, avail + 1).unwrap();
            assert!((1..=256).contains(&n) && n * topk <= avail, "{n} queries");
        }
        assert_eq!(prefill_sub_queries(AVAIL, TOPK, 1, 48, 60_000), None);
    }

    #[test]
    fn dcp_peers_split_the_same_queries_even_at_the_single_call_boundary() {
        // DCP2, one 4096-token pass reserves 145 slots per rank for writes.
        for (lo, hi, width) in [(16_397, 16_687, 64), (24_662, 24_952, 128)] {
            let split = |local, common, blocks| {
                let read = prefill_read_slots(local, common, 2, 145);
                prefill_sub_queries(read, TOPK, 1, 4096, blocks)
            };
            assert_eq!(split(hi, 2 * hi, 32_768), Some(width + 64));
            for local in [lo, hi] {
                assert_eq!(split(local, 2 * lo, 32_768), Some(width));
                assert_eq!(split(local, 2 * lo, lo - 145), None);
                assert_eq!(split(local, 2 * lo, lo - 144), Some(width));
            }
        }
    }
}

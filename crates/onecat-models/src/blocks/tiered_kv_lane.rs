// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Per-Lane Scratch & Async Write-Behind Stream for `TieredKvShared`.

use anyhow::{Context, Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, OnecatTieredKvResolveDesc,
    OnecatTieredKvWriteDesc, Session, Stream,
};

use super::{PagedKvArena, TieredKvShared};
use crate::runner_io::StepInput;

/// Private (`Send`, per-runner) scratch buffers and dedicated async write-behind stream.
/// Main Path uses `lane_id = 0`; concurrent Mini-PD Prefill Lane uses `lane_id = 1`.
pub struct TieredKvLaneScratch {
    lane_id: i32,
    num_layers: usize,
    max_step_tokens: usize,
    max_batch: usize,
    max_blocks_per_seq: usize,
    /// Per-layer physical write slot buffers `[num_layers, max_step_tokens]` so async
    /// `write_behind_stream` flushes for layer `li` NEVER race with `compute_stream`
    /// preparing layer `li + 1`!
    d_phys_write_slots: DeviceBuffer,
    d_resolved_block_table: DeviceBuffer,
    d_sub_q_start_table: DeviceBuffer,
    d_sub_zero_t2s: DeviceBuffer,
    h_query_start_loc: Vec<i32>,
    /// The most KV pages of the staged sequences on one DCP rank: all of them, and of one sequence.
    seq_pages: (usize, usize),
    write_behind_stream: Stream,
    ev_kv_written: Vec<Event>,
    ev_flush_done: Event,
}

impl TieredKvLaneScratch {
    pub fn alloc(
        sess: &Session,
        lane_id: i32,
        num_layers: usize,
        max_step_tokens: usize,
        max_batch: usize,
        max_blocks_per_seq: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let num_l = num_layers.max(1);
        let max_t = max_step_tokens.max(1);
        let max_b = max_batch.max(1);
        let max_p = max_blocks_per_seq.max(1);
        // Pre-populate `[0, k]` pairs for every sub-chunk token width `k in 0..=max_t` so
        // zero-overflow prefill sub-chunking never incurs per-chunk H2D copies or races.
        let mut h_sub_q = Vec::with_capacity((max_t + 1) * 2);
        for k in 0..=max_t {
            h_sub_q.push(0i32);
            h_sub_q.push(k as i32);
        }
        let d_sub_q_start_table = sess.alloc_buffer(h_sub_q.len() * 4)?;
        d_sub_q_start_table.copy_from_host_slice(&h_sub_q, stream)?;
        let mut ev_kv_written = Vec::with_capacity(num_l);
        for _ in 0..num_l {
            ev_kv_written.push(Event::new(sess, false)?);
        }
        Ok(Self {
            lane_id,
            num_layers: num_l,
            max_step_tokens: max_t,
            max_batch: max_b,
            max_blocks_per_seq: max_p,
            d_phys_write_slots: sess.alloc_zeroed(num_l * max_t * 4, stream)?,
            d_resolved_block_table: sess.alloc_zeroed(max_b * max_p * 4, stream)?,
            d_sub_q_start_table,
            d_sub_zero_t2s: sess.alloc_zeroed(max_t * 4, stream)?,
            h_query_start_loc: Vec::with_capacity(max_b + 1),
            seq_pages: (0, 0),
            write_behind_stream: Stream::new(sess, false)?,
            ev_kv_written,
            ev_flush_done: Event::new(sess, false)?,
        })
    }

    /// Keeps what a prompt pass has to know on the host about its sequences.
    pub fn stage_sequences(&mut self, shared: &TieredKvShared, step: &StepInput) {
        self.h_query_start_loc.clear();
        self.h_query_start_loc
            .extend_from_slice(&step.query_start_loc);
        self.seq_pages = if shared.is_overflow_active() {
            shared.most_pages_of_a_rank(step)
        } else {
            (0, 0)
        };
    }

    #[inline]
    pub fn seq_pages(&self) -> (usize, usize) {
        self.seq_pages
    }

    #[inline]
    pub fn query_start_loc(&self) -> &[i32] {
        &self.h_query_start_loc
    }

    #[inline]
    pub fn sub_q_start_ptr(&self, cur_q: usize) -> DevicePtr {
        let clamped = cur_q.min(self.max_step_tokens);
        DevicePtr::from_buf_offset(&self.d_sub_q_start_table, clamped * 8)
    }

    #[inline]
    pub fn sub_zero_t2s_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_sub_zero_t2s)
    }

    #[inline]
    pub fn lane_id(&self) -> i32 {
        self.lane_id
    }

    #[inline]
    pub fn phys_write_slots_ptr(&self, layer_idx: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(
            &self.d_phys_write_slots,
            layer_idx * self.max_step_tokens * 4,
        )
    }

    #[inline]
    fn phys_write_slots_mut_ptr(&self, layer_idx: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(
            &self.d_phys_write_slots,
            layer_idx * self.max_step_tokens * 4,
        )
    }

    #[inline]
    pub fn resolved_block_table_buf(&self) -> &DeviceBuffer {
        &self.d_resolved_block_table
    }

    #[inline]
    pub fn resolved_block_table_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_resolved_block_table)
    }

    /// Maps virtual write slots to pinned GPU hot write slots for `layer_idx`.
    pub fn prepare_layer_writes(
        &self,
        shared: &TieredKvShared,
        kv_arena: &PagedKvArena,
        layer_idx: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        if layer_idx >= self.num_layers {
            bail!(
                "TieredKvLaneScratch::prepare_layer_writes: layer_idx {layer_idx} >= {}",
                self.num_layers
            );
        }
        if (num_tokens as usize) > self.max_step_tokens {
            bail!(
                "TieredKvLaneScratch::prepare_layer_writes: num_tokens {num_tokens} > max {}",
                self.max_step_tokens
            );
        }
        let layer_desc = shared.layer_desc(kv_arena, layer_idx, self.lane_id);
        let pslots = self.phys_write_slots_mut_ptr(layer_idx);
        ops_attn::tiered_kv_prepare_writes(
            &layer_desc,
            &OnecatTieredKvWriteDesc {
                virtual_slots: virtual_slots.as_typed_ptr::<i32>(),
                phys_write_slots: pslots.as_typed_mut_ptr::<i32>(),
                num_tokens,
            },
            stream,
        )?;
        Ok(pslots.as_const())
    }

    /// Flushes newly written tokens from GPU hot slots into authoritative compact Host RAM.
    /// Uses dedicated `write_behind_stream` (overlapped with Scorer/TopK/Attention/MoE) when
    /// `shared.supports_async_write_behind()` is true; otherwise flushes inline on `compute_stream`.
    /// Returns `true` when async write-behind is in-flight (so `resolve_layer_read` keeps write pins).
    pub fn flush_layer_writes(
        &self,
        shared: &TieredKvShared,
        kv_arena: &PagedKvArena,
        layer_idx: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        compute_stream: OnecatStream,
    ) -> Result<bool> {
        if shared.supports_async_write_behind() {
            let wb = self.write_behind_stream.raw();
            let written = self
                .ev_kv_written
                .get(layer_idx)
                .context("missing write-behind event for KV layer")?;
            ops_mem::event_record(written, compute_stream)?;
            ops_mem::stream_wait_event(wb, written)?;
            self.flush_layer_inline(shared, kv_arena, layer_idx, virtual_slots, num_tokens, wb)?;
            ops_mem::event_record(&self.ev_flush_done, wb)?;
            Ok(true)
        } else {
            self.flush_layer_inline(
                shared,
                kv_arena,
                layer_idx,
                virtual_slots,
                num_tokens,
                compute_stream,
            )?;
            Ok(false)
        }
    }

    /// Order the flush before the next read or scratch reuse on the same stream.
    pub(crate) fn flush_layer_inline(
        &self,
        shared: &TieredKvShared,
        kv_arena: &PagedKvArena,
        layer_idx: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if layer_idx >= self.num_layers {
            bail!(
                "TieredKvLaneScratch::flush_layer_writes: layer_idx {layer_idx} >= {}",
                self.num_layers
            );
        }
        let layer_desc = shared.layer_desc(kv_arena, layer_idx, self.lane_id);
        let write_desc = OnecatTieredKvWriteDesc {
            virtual_slots: virtual_slots.as_typed_ptr::<i32>(),
            phys_write_slots: self
                .phys_write_slots_mut_ptr(layer_idx)
                .as_typed_mut_ptr::<i32>(),
            num_tokens,
        };
        ops_attn::tiered_kv_flush_writes(&layer_desc, &write_desc, stream)
    }

    /// Closes the CUDA-Graph-safe fork-join edge so `compute_stream` waits for all async
    /// write-behind flushes recorded during the forward pass before finishing the step/graph.
    #[inline]
    pub fn join_write_behind(
        &self,
        shared: &TieredKvShared,
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if shared.supports_async_write_behind() {
            ops_mem::stream_wait_event(compute_stream, &self.ev_flush_done)?;
        }
        Ok(())
    }

    #[inline]
    pub fn sync_write_behind(&self) -> Result<()> {
        self.write_behind_stream.sync()?;
        Ok(())
    }

    /// Resolves sparse (or dense) visible pages into GPU L1 hot slots and populates
    /// `self.d_resolved_block_table` with direct hot-slot (and DCP-encoded) entries.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_layer_read(
        &self,
        shared: &TieredKvShared,
        kv_arena: &PagedKvArena,
        layer_idx: usize,
        src_block_table: DevicePtr,
        topk_pages: DevicePtr,
        seq_lens: DevicePtr,
        query_start_loc: DevicePtr,
        query_positions: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        topk_num_pages: i32,
        is_causal: bool,
        pin_active_writes: bool,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        if (num_seqs as usize) > self.max_batch
            || (max_blocks_per_seq as usize) > self.max_blocks_per_seq
        {
            bail!(
                "TieredKvLaneScratch::resolve_layer_read: dims ({num_seqs}, {max_blocks_per_seq}) \
                 exceed cap ({}, {})",
                self.max_batch,
                self.max_blocks_per_seq
            );
        }
        let layer_desc = shared.layer_desc(kv_arena, layer_idx, self.lane_id);
        let causal_flags = i32::from(is_causal) | if pin_active_writes { 0 } else { 2 };
        ops_attn::tiered_kv_resolve_read(
            &layer_desc,
            &OnecatTieredKvResolveDesc {
                src_block_table: src_block_table.as_typed_ptr::<i32>(),
                dst_block_table: self.d_resolved_block_table.as_mut_ptr() as *mut i32,
                topk_pages: topk_pages.as_typed_ptr::<i32>(),
                seq_lens: seq_lens.as_typed_ptr::<i32>(),
                query_start_loc: query_start_loc.as_typed_ptr::<i32>(),
                query_positions: query_positions.as_typed_ptr::<i32>(),
                num_seqs,
                num_tokens,
                max_blocks_per_seq,
                topk_num_pages,
                is_causal: causal_flags,
            },
            stream,
        )?;
        Ok(self.resolved_block_table_ptr())
    }
}

impl Drop for TieredKvLaneScratch {
    fn drop(&mut self) {
        let _ = self.write_behind_stream.sync();
    }
}

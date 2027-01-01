// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — `ModelRunner` implementation for `MuseGlimmerRank`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ffi::c_void;

use anyhow::Result;
use onecat_ops::{
    Comm, DeviceMutPtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::blocks::{SharedDFlash2Engine, SpecGpuTiming};
use crate::{
    DraftTrees, ForwardOutcome, GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput,
    StepCancelContext, StepInput,
};

use super::MuseGlimmerRank;
use super::types::{WHOLE_TREES, muse_glimmer_spec_widths_for_bucket};

impl MuseGlimmerRank {
    /// Standard steps and DFlash-2 share step_io.d_block_table. Even a single
    /// ordinary tail token can replace row zero while another request is still
    /// drafting. Its next differential upload must start from an empty shadow.
    fn invalidate_dflash2_block_table(&mut self) {
        if let Some(df) = &mut self.dflash2 {
            df.invalidate_bt_cache();
        }
    }
}

impl ModelRunner for MuseGlimmerRank {
    fn supports_lora(&self) -> bool {
        true
    }

    fn load_lora_adapter(
        &mut self,
        sess: &Session,
        name: &str,
        path: &std::path::Path,
        stream: OnecatStream,
    ) -> Result<crate::LoraAdapterSummary> {
        let sh = &self.shared;
        let dims = crate::blocks::lora::Geometry {
            hidden: sh.hidden_size as usize,
            head_dim: sh.head_dim as usize,
            q: (sh.local_q_heads * sh.head_dim) as usize,
            kv: (sh.local_kv_heads * sh.head_dim) as usize,
            intermediate: sh.inter_local as usize,
            max_tokens: self.scratch.d_hidden.len() / (2 * sh.hidden_size as usize),
            attention: vec![Some(false); sh.layers.len()],
            kv_heads: Some(sh.meta.num_key_value_heads),
            attn_gate: true,
        };
        self.lora.load(
            sess,
            name,
            path,
            (sh.rank, sh.tp_size),
            dims,
            self.scratch.d_gate_up.len(),
            stream,
        )
    }

    fn unload_lora_adapter(&mut self, name: &str) -> Result<bool> {
        Ok(self.lora.unload(name))
    }

    fn list_lora_adapters(&self) -> Vec<crate::LoraAdapterSummary> {
        self.lora.list()
    }

    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.lora.prepare(input, stream)?;
        self.two_part_meta.stage_step(input);
        self.invalidate_dflash2_block_table();
        if let Some(vis) = self.vision.as_mut() {
            vis.stage_and_ensure(sess, input.is_pure_decode, &input.vision_inputs)?;
        }
        if let Some(ref mut swa) = self.swa_ring {
            swa.reset_slots(&input.reset_state_slots);
            swa.stage_step(input, stream)?;
        }
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.lora.clear();
        self.two_part_meta.clear();
        self.invalidate_dflash2_block_table();
        if let Some(vis) = self.vision.as_mut() {
            vis.clear_pending();
        }
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            0,
            self.shared.graph_max_kv_len,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            swa.stage_graph_capture(bucket_size, dims.max_blocks_per_seq as usize, stream)?;
        }
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        debug_assert!(input.is_pure_decode);
        self.lora.clear();
        self.two_part_meta.clear();
        self.invalidate_dflash2_block_table();
        if let Some(vis) = self.vision.as_mut() {
            vis.clear_pending();
        }
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            0,
            |s| s,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            // GPU-only decode-ring chaining would advance the paged slot mapping without the
            // host, leaving the SWA ring's slot mapping one step behind.
            self.step_io.unregister_decode_ring();
            swa.reset_slots(&input.reset_state_slots);
            swa.stage_graph_replay(
                input,
                bucket_size,
                self.step_io.max_blocks_per_seq_cap,
                stream,
            )?;
        }
        Ok(())
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(self.lm_head.logits_ptr()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        self.forward_prepared_impl(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            logit_token_indices,
            cancel,
            stream,
        )
    }

    #[inline]
    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    #[inline]
    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    #[inline]
    fn graph_max_kv_len(&self) -> i32 {
        self.shared.graph_max_kv_len
    }

    #[inline]
    fn usable_kv_blocks(&self) -> usize {
        self.shared.kv_arena.usable_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        self.usable_state_slots
    }

    #[inline]
    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_state_slots
    }

    #[inline]
    fn gdn_prefix_slot_start(&self) -> i32 {
        (self.usable_state_slots + 1) as i32
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(ref mut swa) = self.swa_ring {
            swa.validate_prefix_restores(copies)?;
            swa.restore_prefix_tails(copies, None, stream)?;
            if let (Some(t), Some(df)) = (self.df_tails.as_ref(), self.dflash2.as_ref()) {
                for &(src, dst) in copies {
                    if let Some((base, runs)) = swa.restore_runs(src, dst)? {
                        let sh = &df.shared;
                        t.copy(&sh.k_caches, &sh.v_caches, &runs, base, true, stream)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(ref mut swa) = self.swa_ring {
            swa.save_prefix_tails(copies, false, stream)?;
        }
        Ok(())
    }

    fn save_state_tails(&mut self, saves: &[(i32, i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(ref mut swa) = self.swa_ring {
            if let (Some(t), Some(df)) = (self.df_tails.as_ref(), self.dflash2.as_ref()) {
                for &(src, dst, tokens) in saves {
                    let at = swa.tail_runs_at(src, tokens.max(0) as usize)?;
                    if let (Some(base), Some(runs)) = (swa.prefix_base(dst), at) {
                        let sh = &df.shared;
                        t.copy(&sh.k_caches, &sh.v_caches, &runs, base, false, stream)?;
                    }
                }
            }
            swa.save_prefix_tails_at(saves, stream)?;
        }
        Ok(())
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        if let Some(ref mut swa) = self.swa_ring {
            swa.release_slots(slots);
        }
    }

    #[inline]
    fn has_vision_tower(&self) -> bool {
        self.vision.is_some()
    }

    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.dflash2.is_some()
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        self.dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::max_steps)
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        self.dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::max_batch)
    }

    #[inline]
    fn spec_capture_widths(&self) -> Vec<usize> {
        let k = self.mtp_steps();
        if k == 0 {
            Vec::new()
        } else {
            let mut all = muse_glimmer_spec_widths_for_bucket(k, 1);
            for b in [8usize, 16] {
                for w in muse_glimmer_spec_widths_for_bucket(k, b) {
                    if !all.contains(&w) {
                        all.push(w);
                    }
                }
            }
            all.sort_unstable_by(|a, b| b.cmp(a));
            all
        }
    }

    #[inline]
    fn spec_capture_widths_for_bucket(&self, bucket_size: usize) -> Vec<usize> {
        let mut widths = muse_glimmer_spec_widths_for_bucket(self.mtp_steps(), bucket_size);
        let tree = self.dflash2.as_ref().and_then(|df| df.tree.as_ref());
        if bucket_size <= WHOLE_TREES && tree.is_some() {
            widths.truncate(1);
        }
        widths
    }

    #[inline]
    fn set_mtp_capture_width(&mut self, k: usize) {
        let max_k = self.mtp_steps().max(1);
        self.capture_spec_k = k.clamp(1, max_k);
    }

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_draft_capture(bucket_size, stream)
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_draft_prepared(sess, comm, bucket_size, stream)
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_capture(bucket_size, stream)
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_verify_prepared(sess, comm, bucket_size, stream)
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_sync_capture(bucket_size, stream)
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_sync_prepared(sess, bucket_size, stream)
    }

    fn mtp_prefill_sync(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        _sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.dflash2_prefill_sync(sess, input, stream)
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.execute_dflash2_round(sess, comm, graph_cache, round, bucket_size, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.execute_dflash2_sync(sess, graph_cache, sync, stream)
    }

    fn take_draft_trees(&mut self) -> Option<DraftTrees> {
        self.dflash2.as_mut().and_then(|df| df.trees.take())
    }

    #[inline]
    fn mtp_sync_launched_in_round(&self) -> bool {
        self.dflash2
            .as_ref()
            .is_some_and(|df| df.sync_launched_in_round)
    }

    fn set_spec_gpu_timing(&mut self, enabled: bool) {
        if let Some(ref mut df) = self.dflash2 {
            df.spec_timer.set_enabled(enabled);
        }
    }

    fn finish_spec_gpu_timing(&mut self) -> Option<SpecGpuTiming> {
        let df = self.dflash2.as_mut()?;
        df.spec_timer.finish_already_synced(false);
        df.spec_timer.take_last()
    }

    crate::delegate_kv_arena_hicache!(
        shared.kv_arena;
        draft_bytes = |this| if this.df_tails.is_none() {
            this.dflash2.as_ref().map_or(0, |df| df.shared.paged_kv_bytes_per_block())
        } else {
            0
        },
        draft_evict = |this, bid, dst, st| match (&this.df_tails, &this.dflash2) {
            (None, Some(df)) => df.shared.evict_paged_kv_block_to_host_async(bid, dst, st),
            _ => Ok(0),
        },
        draft_prefetch = |this, src, bid, st| match (&this.df_tails, &this.dflash2) {
            (None, Some(df)) => df.shared.prefetch_paged_kv_block_from_host_async(src, bid, st),
            _ => Ok(0),
        },
        extra_init = |this, sess, stream| {
            if let Some(ref swa) = this.swa_ring {
                swa.init_host_packer(sess, None, stream)?;
            }
            Ok(())
        }
    );

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        let Some(ref swa) = self.swa_ring else {
            return 0;
        };
        let swa_bytes = swa.host_bytes_per_prefix_slot(None);
        if swa_bytes == 0 {
            return 0;
        }
        let df_bytes = self
            .df_tails
            .as_ref()
            .map_or(0, |t| t.host_bytes_per_slot(swa.tail_blocks));
        swa_bytes.saturating_add(df_bytes)
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let Some(ref swa) = self.swa_ring else {
            return Ok(0);
        };
        let mut copied =
            swa.evict_prefix_slot_to_host_async(slot, dst_host_buf, None, dma_stream, done_event)?;
        if let (Some(df), Some(p_idx)) = (self.df_tails.as_ref(), swa.prefix_slot_idx(slot)) {
            let base = p_idx * swa.tail_blocks;
            copied = copied.saturating_add(df.evict_slot_to_host_async(
                base,
                swa.tail_blocks,
                dst_host_buf.byte_add(copied),
                dma_stream,
                done_event,
            )?);
        }
        Ok(copied)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let Some(ref swa) = self.swa_ring else {
            return Ok(0);
        };
        let mut copied = swa.prefetch_prefix_slot_from_host_async(
            src_host_buf,
            slot,
            None,
            dma_stream,
            done_event,
        )?;
        if let (Some(df), Some(p_idx)) = (self.df_tails.as_ref(), swa.prefix_slot_idx(slot)) {
            let base = p_idx * swa.tail_blocks;
            copied = copied.saturating_add(df.prefetch_slot_from_host_async(
                src_host_buf.byte_add(copied),
                base,
                swa.tail_blocks,
                dma_stream,
                done_event,
            )?);
        }
        Ok(copied)
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head
            .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        if self.lm_head.is_sharded() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — ModelRunner implementation for DeepseekV41Rank (prepare, graph capture/replay, forward).

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatHcCollapseExpandDesc,
    OnecatHcTransitionDesc, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;
use onecat_vision::deepseek_vit::{DeepseekV41VisionTower, DeepseekV41VisionWork};

use crate::blocks::vision_bridge::VisionBridge;
use crate::{
    ForwardOutcome, GraphCaptureDims, LayerCancelPacer, ModelRunner, StepCancelContext, StepInput,
};

use super::DeepseekV41Rank;
use super::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, DSV41_IMAGE_TOKEN_ID, DSV41_RMS_EPS,
};

impl DeepseekV41Rank {
    /// Same as `prepare_graph_replay` but launches CPU/IB-peer Engram row gathering asynchronously
    /// so PP stages overlap Engram fetch with `step_io` H2D and upstream IB recv; caller MUST
    /// invoke `finish_engram_upload(stream)` right before `graph_cache.launch`.
    pub fn prepare_graph_replay_async_engram(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_image_runs.clear();
        if let Some(dv) = self.dsv41_vision.as_mut() {
            dv.clear_prepared();
        }
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, true, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )
    }

    /// Final PP stage: delayed mHC collapse + RMSNorm -> optional row gather -> `lm_head` -> local argmax.
    fn run_final_stage_lm_head(
        &self,
        sess: &Session,
        num_tokens: i32,
        logit_token_indices: Option<&[i32]>,
        final_collapsed: bool,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if let Some(indices) = logit_token_indices
            && indices.is_empty()
        {
            return Ok(ptr::null());
        }
        if !final_collapsed {
            ops_mhc::hc_collapse_norm_fp16(
                &OnecatHcCollapseExpandDesc {
                    hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                    pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                    norm_w_fp16: self.final_norm.as_ptr(),
                    out_fp16: self.d_block_out_fp16.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
        }

        if self.lm_head.is_sharded() || self.rank == 0 {
            let (lm_input, logit_rows) = self.lm_head.select_lm_input(
                &self.d_block_out_fp16,
                num_tokens,
                num_tokens,
                logit_token_indices,
                false,
                stream,
            )?;
            let used_qpn4 = self.verify_save_c2
                && self
                    .lm_head
                    .project_qpn4_certify_local_argmax(lm_input, logit_rows, stream)?;
            if !used_qpn4 {
                self.lm_head.project_and_local_argmax(
                    sess,
                    lm_input,
                    logit_rows,
                    DeviceMutPtr::from_buf(&self.d_workspace),
                    self.d_workspace.len(),
                    0,
                    4096,
                    stream,
                )?;
            }
            if self.verify_save_c2 {
                let _ = self
                    .lm_head
                    .try_fuse_p2p_ll_verify_top1x(logit_rows, stream)?;
            }
            Ok(self.lm_head.logits_ptr())
        } else {
            Ok(ptr::null())
        }
    }

    /// Materializes exact FP16 full logits into `lm_head.d_logits` from the preserved post-norm
    /// `d_block_out_fp16` hidden states when a Verify step skipped FP16 logits via QPN4-certify
    /// but the request requires non-greedy sampling, penalties, bitmasks, or logprobs.
    pub fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage()
            && (self.lm_head.is_sharded() || self.rank == 0)
            && self.lm_head.has_qpn4_certify()
            && (1..=512).contains(&num_tokens)
        {
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                0,
                4096,
                stream,
            )?;
        }
        Ok(())
    }

    /// Returns the number of active Engram channels on this stage (`0`, `1`, or `2`).
    #[inline]
    pub fn engram_channel_count(&self) -> usize {
        self.engram_channels.len()
    }

    /// Returns the local layer index `li > 0` where CUDA Graph capture splits around an Engram
    /// layer so remote IB Engram RTT overlaps 100% behind prior layers' GPU compute:
    /// - 2-channel stage (PP2 Stage 0: L1 local + L14 remote): splits before channel 1 (`Some(14)`).
    /// - 1-channel stage (PP4 Stage 0 L1 or Stage 1 L14): splits before channel 0 (`Some(1)`/`Some(3)`).
    #[inline]
    pub fn engram_split_layer_idx(&self) -> Option<usize> {
        if self.engram_channels.len() >= 2 {
            self.layers.iter().enumerate().skip(1).find_map(|(li, l)| {
                l.engram
                    .as_ref()
                    .is_some_and(|e| e.channel == 1)
                    .then_some(li)
            })
        } else {
            self.layers
                .iter()
                .position(|l| l.engram.is_some())
                .filter(|&li| li > 0)
        }
    }

    /// Executes a contiguous local layer range `[start_li..end_li)` with optional stage ingress
    /// and egress, enabling zero-stall Engram split-graph capture on multi-Engram PP stages.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_layer_range(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        start_li: usize,
        end_li: usize,
        do_ingress: bool,
        do_egress: bool,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let GraphCaptureDims {
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
        } = dims;
        // Cooperative abort is enabled ONLY for single-stage runs (never breaks PP stage lockstep).
        let single_stage = self.is_first_stage() && self.is_last_stage();
        let mut pacer = LayerCancelPacer::new(single_stage.then_some(cancel).flatten(), num_tokens);
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let hidden_elems = (num_tokens as usize) * (self.hidden_size as usize);
        let hidden_fp32_bytes =
            (num_tokens as usize) * (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let pre_bytes = (num_tokens as usize) * 4 * 4;

        let num_layers = self.layers.len();
        let end_clamped = end_li.min(num_layers);
        let mut attn_mhc_precomputed = false;
        let mut egress_hidden_packed = false;
        // 1. Stage ingress: Stage 0 embeds into FP32 4-stream mHC + pre=[1,0,0,0];
        //    Stages > 0 unpack upstream PP transfer + ingest mirrored KV/index rows.
        if do_ingress {
            if self.is_first_stage() {
                ops_tensor::embedding_lookup_fp16(
                    DevicePtr::from_buf(&self.step_io.d_token_ids),
                    self.embed_tokens,
                    DeviceMutPtr::from_buf(&self.d_block_in),
                    num_tokens,
                    self.hidden_size,
                    self.vocab_size,
                    stream,
                )?;
                if let Some(dv) = self.dsv41_vision.as_mut() {
                    let _ = dv.scatter_prepared(
                        DeviceMutPtr::from_buf(&self.d_block_in),
                        num_tokens,
                        stream,
                    )?;
                } else {
                    self.step_io.scatter_prepared_vision(
                        DeviceMutPtr::from_buf(&self.d_block_in),
                        num_tokens,
                        stream,
                    )?;
                }
                ops_mhc::hc_init_fp32(
                    DevicePtr::from_buf(&self.d_block_in),
                    DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                    DeviceMutPtr::from_buf(&self.d_pre_a),
                    num_tokens,
                    self.hidden_size,
                    stream,
                )?;
            } else {
                let fuse_l0 = start_li == 0
                    && end_clamped > 0
                    && self.layers[0].engram.is_none()
                    && !(37..=39).contains(&self.layers[0].global_id);
                attn_mhc_precomputed = self.unpack_pp_ingress(
                    num_tokens,
                    max_blocks_per_seq,
                    hidden_fp32_bytes,
                    pre_bytes,
                    fuse_l0,
                    stream,
                )?;
            }
        }

        // `d_pre_a` holds the delayed pre-mix entering each layer (initially [1,0,0,0] or received).
        let mut final_collapsed = false;
        let mut precompact_valid_ratio = -1i32;
        let mut mode_a_compacted = false;
        for li in start_li..end_clamped {
            let layer = &self.layers[li];
            if pacer.before_layer(li)? {
                for ch in &self.engram_channels {
                    if let Ok(mut guard) = ch.pending.lock() {
                        let _ = guard.take();
                    }
                }
                return Ok(ForwardOutcome::Aborted);
            }
            // ---- Optional Engram Residual Gate (layers 1 & 14, BEFORE mHC) ----
            if let Some(engram) = &layer.engram {
                debug_assert!(!attn_mhc_precomputed);
                self.run_engram(sess, comm, engram, num_tokens, stream)?;
            }

            // ---- Optional DSpark5 Target Aux Feature Capture (BEFORE layers 37, 38, 39) ----
            if (37..=39).contains(&layer.global_id)
                && let Some(dspark) = &self.dspark
                && dspark.aux_capture_count > 0
            {
                let src_idx = if dspark.aux_capture_direct {
                    DevicePtr::null()
                } else {
                    DevicePtr::from_buf(&dspark.d_aux_src_idx)
                };
                ops_spec::tensor_aux_capture_fp16(
                    DevicePtr::from_buf(&self.d_hidden_fp32),
                    src_idx,
                    DeviceMutPtr::from_buf(&dspark.d_aux_cat),
                    dspark.aux_capture_count,
                    (layer.global_id - 37) as i32,
                    self.hidden_size,
                    stream,
                )?;
            }

            // ---- Pre-Attention Delayed mHC: mixes -> (d_pre_b, d_post, d_comb), collapse(d_pre_a) ----
            if !attn_mhc_precomputed {
                self.run_mhc_mixes(
                    &layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    num_tokens,
                    stream,
                )?;
                ops_mhc::hc_collapse_norm_fp16(
                    &OnecatHcCollapseExpandDesc {
                        hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                        pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                        norm_w_fp16: layer.attn_norm.as_ptr(),
                        out_fp16: self.d_block_in.as_mut_ptr(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        eps: DSV41_RMS_EPS,
                        ..Default::default()
                    },
                    stream,
                )?;
            }

            // ---- MLA Attention (Q/KV + Compressor + Indexer + Window Ring/DCP INT8 Attn + wo_a/wo_b) ----
            let fuse_ll_ar_mhc = self.can_fuse_ll_ar_mhc(comm, num_tokens);
            let fused_ar_comm = fuse_ll_ar_mhc.then_some(comm).flatten();
            self.run_layer_attention(
                sess,
                comm,
                layer,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                softmax_scale,
                hidden_elems,
                fuse_ll_ar_mhc,
                &mut precompact_valid_ratio,
                &mut mode_a_compacted,
                stream,
            )?;

            // ---- Fused Post-Attention 1-RTT LL AR + FP32 mHC Transition ----
            self.run_mhc_transition(
                fused_ar_comm,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                DevicePtr::from_buf(&self.d_pre_b),
                layer.ffn_norm,
                &layer.hc_ffn,
                DeviceMutPtr::from_buf(&self.d_pre_a),
                num_tokens,
                false,
                super::moe::MoeDeferMode::None,
                stream,
            )?;

            // ---- 384-choose-6 Volta QPN MXFP4 MoE + Async-Overlapped FP8 Shared Expert ----
            let can_fuse_next_attn = li + 1 < end_clamped && self.layers[li + 1].engram.is_none();
            let can_fuse_final = !can_fuse_next_attn
                && li + 1 == end_clamped
                && do_egress
                && self.is_last_stage()
                && fuse_ll_ar_mhc
                && num_tokens <= 24;
            let fuse_moe_ar = fuse_ll_ar_mhc;
            let allow_defer_w2_sg4 = fuse_ll_ar_mhc && num_tokens <= 24;
            let w2_defer = self.run_moe_block(
                sess,
                comm,
                &layer.moe,
                self.num_experts,
                self.top_k,
                num_tokens,
                hidden_elems,
                fuse_moe_ar,
                allow_defer_w2_sg4,
                stream,
            )?;

            // ---- Post-FFN 1-RTT LL AR + FP32 mHC Transition (fused with next layer's Attn mHC + collapse!) ----
            if can_fuse_next_attn {
                let next_layer = &self.layers[li + 1];
                self.run_mhc_transition(
                    fuse_moe_ar.then_some(comm).flatten(),
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    DevicePtr::from_buf(&self.d_pre_a),
                    next_layer.attn_norm,
                    &next_layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    num_tokens,
                    true,
                    w2_defer,
                    stream,
                )?;
                attn_mhc_precomputed = true;
            } else if can_fuse_final && let Some(c) = fused_ar_comm {
                self.run_mhc_final_collapse(
                    c,
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    DevicePtr::from_buf(&self.d_pre_a),
                    self.final_norm,
                    num_tokens,
                    w2_defer,
                    stream,
                )?;
                attn_mhc_precomputed = false;
                final_collapsed = true;
            } else if let Some(c) = fused_ar_comm {
                self.run_mhc_ll_ar_expand_only(
                    c,
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    num_tokens,
                    true,
                    w2_defer,
                    stream,
                )?;
                attn_mhc_precomputed = false;
            } else {
                let pp_exit = !self.is_last_stage()
                    && do_egress
                    && li + 1 == end_clamped
                    && end_clamped == num_layers
                    && self.pp_size > 1
                    && self.hc_count == 4
                    && !self.d_pp_send.is_empty();
                egress_hidden_packed =
                    self.finish_layer_expand_or_pp_pack(num_tokens, pp_exit, stream)?;
                attn_mhc_precomputed = false;
            }
            pacer.after_layer(li, stream)?;
        }
        if !do_egress {
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }
        if pacer.check_before_head(num_layers) {
            for ch in &self.engram_channels {
                if let Ok(mut guard) = ch.pending.lock() {
                    let _ = guard.take();
                }
            }
            return Ok(ForwardOutcome::Aborted);
        }

        // 2. Stage egress: non-last PP stage packs boundary payload into `d_pp_send` (rank 0 sends).
        if !self.is_last_stage() {
            self.pack_pp_egress(
                num_tokens,
                hidden_fp32_bytes,
                pre_bytes,
                egress_hidden_packed,
                stream,
            )?;
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }

        // 3. Last PP stage: exact delayed collapse_hc(hidden, pre, norm.weight) -> lm_head.
        Ok(ForwardOutcome::Completed(self.run_final_stage_lm_head(
            sess,
            num_tokens,
            logit_token_indices,
            final_collapsed,
            stream,
        )?))
    }

    #[inline]
    pub fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    pub fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }
}

impl ModelRunner for DeepseekV41Rank {
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.step_image_runs.clear();
        if !input.is_pure_decode && input.token_ids.contains(&DSV41_IMAGE_TOKEN_ID) {
            let mut run_start = 0i32;
            let mut run_img = input.token_ids[0] == DSV41_IMAGE_TOKEN_ID;
            for (i, &tid) in input.token_ids.iter().enumerate().skip(1) {
                let is_img = tid == DSV41_IMAGE_TOKEN_ID;
                if is_img != run_img {
                    self.step_image_runs
                        .push((run_start, (i as i32) - run_start, run_img));
                    run_start = i as i32;
                    run_img = is_img;
                }
            }
            self.step_image_runs.push((
                run_start,
                (input.token_ids.len() as i32) - run_start,
                run_img,
            ));
        }
        if self.is_first_stage() {
            if let Some(dv) = self.dsv41_vision.as_mut() {
                dv.clear_prepared();
                if !input.is_pure_decode && !input.vision_inputs.is_empty() {
                    let work: Vec<DeepseekV41VisionWork<'_>> = input
                        .vision_inputs
                        .iter()
                        .map(|vi| DeepseekV41VisionWork {
                            image: &vi.image,
                            content_hash: vi.content_hash,
                            step_token_positions: &vi.step_token_positions,
                        })
                        .collect();
                    let _ = dv.prepare_prefill(sess, &work, stream)?;
                } else if self.pp_size == 1 && !input.is_pure_decode {
                    dv.maybe_release_idle_staged(sess, stream)?;
                }
            } else {
                let _ = self.step_io.prepare_vision_prefill(
                    sess,
                    input.is_pure_decode,
                    &input.vision_inputs,
                    stream,
                )?;
            }
        }
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        // Overlap CPU Engram pread with Layer 0 GPU compute during eager prefill (M > 32)!
        let async_engram = input.num_tokens > 32;
        self.prepare_engram_rows(input, input.num_tokens as usize, async_engram, stream)?;
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                bucket_size * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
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
        self.step_image_runs.clear();
        if let Some(dv) = self.dsv41_vision.as_mut() {
            dv.clear_prepared();
        }
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, false, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )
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
            ForwardOutcome::Aborted => Ok(ptr::null()),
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
        let num_layers = self.layers.len();
        self.forward_prepared_layer_range(
            sess,
            comm,
            dims,
            logit_token_indices,
            0,
            num_layers,
            true,
            true,
            cancel,
            stream,
        )
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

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

    fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }

    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    fn usable_kv_blocks(&self) -> usize {
        self.usable_kv_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.step_io.max_batch
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_slots
    }

    fn gdn_prefix_slot_start(&self) -> i32 {
        self.prefix_slot_start
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_prefix_state_slots(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_prefix_state_slots(copies, stream)
    }

    #[inline]
    fn supports_decode_frontier_checkpoints(&self) -> bool {
        true
    }

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.prefix_state_host_bytes_per_slot()
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst: HostMutPtr,
        dma_stream: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.evict_prefix_state_slot_to_host_async(slot, dst, dma_stream, done)
    }
    fn prefetch_gdn_slot_from_host_async(
        &self,
        src: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.prefetch_prefix_state_slot_from_host_async(src, slot, dma_stream, done)
    }
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }
    fn has_vision_tower(&self) -> bool {
        self.dsv41_vision.is_some() || self.step_io.vision_bridge.is_some()
    }
    fn vision_workspace_retained_bytes(&self) -> usize {
        let br = self.step_io.vision_bridge.as_deref();
        let dv = self.dsv41_vision.as_deref();
        br.map_or(0, VisionBridge::workspace_retained_bytes)
            .saturating_add(dv.map_or(0, DeepseekV41VisionTower::retained_staged_bytes))
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head
            .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        let _ = self.ensure_lm_head_p2p_ll_ready(comm)?;
        if let Some(tp_comm) = comm
            && tp_comm.has_nvlink_p2p()
        {
            ops_mhc::comm_ll_ar_mhc_transition_fp32(
                tp_comm,
                &OnecatHcTransitionDesc {
                    num_tokens: 0,
                    ..Default::default()
                },
                stream,
            )?;
            if matches!(tp_comm.world_size(), 4 | 8) {
                self.preload_tp8_sharded_modules(sess, tp_comm, stream)?;
            }
        }
        if self.dcp_size == 4
            && let Some(dcp_comm) = self.dcp_comm.as_ref().or(comm)
            && dcp_comm.has_nvlink_p2p()
        {
            self.warmup_dcp_p2p(sess, dcp_comm, stream)?;
        }
        Ok(())
    }
}

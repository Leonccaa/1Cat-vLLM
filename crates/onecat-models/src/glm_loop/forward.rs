// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`GlmLoop`) Pass-Structured Forward, `ModelRunner` & Stage-3 QPN4/DFlash2.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDampGateDesc, OnecatRmsNormDesc,
    OnecatStream, Session,
};

use crate::blocks::SharedDFlash2Engine;
use crate::{GraphCaptureDims, ModelRunner, StepInput};

use super::GlmLoopRank;
use super::types::{GLM_IDX_TOPK, GLM_RMS_EPS, GlmLoopPass};

impl GlmLoopRank {
    /// Looks up Stage-0 / PP1 token embeddings, transparently handling both TP vocab-sharded
    /// (`VocabParallelEmbed`) and legacy replicated `.1cw` packs.
    fn lookup_input_embeddings(
        &self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref ve) = self.vocab_embed {
            ve.lookup(
                tp_comm,
                DevicePtr::from_buf(&self.step_io.d_token_ids),
                DeviceMutPtr::from_buf(&self.d_hidden),
                num_tokens,
                stream,
            )
        } else {
            ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&self.step_io.d_token_ids),
                self.embed_tokens,
                DeviceMutPtr::from_buf(&self.d_hidden),
                num_tokens,
                self.hidden_size,
                self.vocab_size,
                stream,
            )
        }
    }

    /// Runs a contiguous range of physical layers `[from_global..to_global)` in `cycle` (`0` or `1`),
    /// assuming `d_hidden` holds the entry hidden states and `d_normed` is NOT yet normalized.
    /// Captures Stage-2/3 DFlash2 aux taps (`87 -> phys 59`, `93 -> 65`, `99 -> 71`, `105 -> 77`),
    /// tracks `cur_topk_ptr` zero-copy across loop layers, and sets `reuse_owned` after the first
    /// full-indexer layer in the span.
    #[allow(clippy::too_many_arguments)]
    fn run_layer_span(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        from_global: usize,
        to_global: usize,
        cycle: usize,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<()> {
        let local_indices: Vec<usize> = self
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.global_id >= from_global && l.global_id < to_global)
            .map(|(i, _)| i)
            .collect();
        if local_indices.is_empty() {
            return Ok(());
        }

        let first = &self.layers[local_indices[0]];
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_hidden.as_ptr(),
                weight: first.input_layernorm.as_ptr(),
                output: self.d_normed.as_mut_ptr(),
                num_tokens: dims.num_tokens,
                hidden_size: self.hidden_size,
                eps: GLM_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;

        let h_bytes = (dims.num_tokens as usize) * (self.hidden_size as usize) * 2;
        let mut cur_topk_ptr = DevicePtr::from_buf(&self.d_cur_topk);
        let mut first_idx_done = false;

        for (pos, &li) in local_indices.iter().enumerate() {
            let layer = &self.layers[li];
            self.run_mla_block(
                sess,
                tp_comm,
                layer,
                cycle,
                &mut cur_topk_ptr,
                first_idx_done,
                dims.num_seqs,
                dims.num_tokens,
                dims.max_kv_len,
                dims.max_q_len,
                dims.max_blocks_per_seq,
                stream,
            )?;
            if !(cycle > 0 && layer.is_loop) && layer.indexer.is_some() && layer.idx_slot.is_some()
            {
                first_idx_done = true;
            }

            let next_norm_w = (pos + 1 < local_indices.len())
                .then(|| self.layers[local_indices[pos + 1]].input_layernorm);
            self.run_ffn_block(sess, tp_comm, layer, dims.num_tokens, next_norm_w, stream)?;

            // Capture post-layer residual hidden state for DFlash2 taps.
            if layer.global_id == 59 {
                if !self.d_aux_87.is_empty() {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.d_aux_87),
                        DevicePtr::from_buf(&self.d_hidden),
                        h_bytes,
                        stream,
                    )?;
                }
                if self.dflash2_capture_aux
                    && let Some(ref df) = self.dflash2
                {
                    df.capture_target_hidden_ptr(
                        87,
                        DevicePtr::from_buf(&self.d_hidden),
                        dims.num_tokens,
                        stream,
                    )?;
                }
            }
            if self.dflash2_capture_aux
                && let Some(ref df) = self.dflash2
                && let Some(eff_id) = match layer.global_id {
                    65 => Some(93usize),
                    71 => Some(99usize),
                    77 => Some(105usize),
                    _ => None,
                }
            {
                df.capture_target_hidden_ptr(
                    eff_id,
                    DevicePtr::from_buf(&self.d_hidden),
                    dims.num_tokens,
                    stream,
                )?;
            }
        }

        // Materialize `cur_topk_ptr -> d_cur_topk` ONLY when a downstream shared-indexer boundary
        // (either `pack_pp_forward_send` or a subsequent local span) actually reads `d_cur_topk`.
        let needs_export_topk = (to_global == self.end_layer && self.pp_send_needs_topk())
            || (to_global < self.end_layer && !self.glm_cfg.is_full_indexer(to_global));
        if needs_export_topk
            && dims.num_tokens > 0
            && cur_topk_ptr.as_u64() != DevicePtr::from_buf(&self.d_cur_topk).as_u64()
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_cur_topk),
                cur_topk_ptr,
                (dims.num_tokens as usize) * (GLM_IDX_TOPK as usize) * 4,
                stream,
            )?;
        }
        Ok(())
    }

    fn run_damp_entry(&self, cycle: usize, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        let gate = self.loop_gates.get(cycle).ok_or_else(|| {
            anyhow::anyhow!(
                "GLM-5.4 stage {} missing loop_region_gate_1_{cycle}",
                self.pp_stage
            )
        })?;
        ops_norm::damp_gate_entry_fp16(
            &OnecatDampGateDesc {
                x_in: self.d_hidden.as_ptr(),
                x_entry: self.d_x_entry.as_mut_ptr(),
                gate_w_fp32: gate.weight_f32.as_typed_ptr::<f32>(),
                gate_b_fp32: gate.bias_f32.as_typed_ptr::<f32>(),
                beta_fp32: DeviceMutPtr::from_buf(&self.d_beta_f32).as_typed_mut_ptr::<f32>(),
                out_fp16: ptr::null_mut(),
                num_tokens,
                hidden_size: self.hidden_size,
                eps: GLM_RMS_EPS,
            },
            stream,
        )
    }

    fn run_damp_exit(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        ops_norm::damp_gate_exit_fp16(
            &OnecatDampGateDesc {
                x_in: self.d_hidden.as_ptr(),
                x_entry: self.d_x_entry.as_mut_ptr(),
                gate_w_fp32: ptr::null(),
                gate_b_fp32: ptr::null(),
                beta_fp32: DeviceMutPtr::from_buf(&self.d_beta_f32).as_typed_mut_ptr::<f32>(),
                out_fp16: self.d_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: self.hidden_size,
                eps: GLM_RMS_EPS,
            },
            stream,
        )
    }

    /// Reconciles optional quantized LM-head packs (`qpn8`, `qpn4`) across TP ranks in lockstep.
    pub fn reconcile_lm_head_packs(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_active() {
            self.lm_head
                .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        }
        Ok(())
    }

    /// Returns the fused 1-hop TP4 P2P-LL verify token buffer when populated inside verify graphs.
    #[inline]
    pub fn verify_tokens_buf(&self) -> Option<&DeviceBuffer> {
        if self.is_last_stage()
            && self.lm_head.p2p_ll_handle().is_some()
            && !self.lm_head.d_verify_tokens.is_empty()
        {
            Some(&self.lm_head.d_verify_tokens)
        } else {
            None
        }
    }

    /// Materializes exact FP16 full logits into `lm_head.d_logits` from the preserved post-norm
    /// `lm_head.d_last_hidden` when a Verify step ran QPN4-certify but requires non-greedy sampling,
    /// penalties, bitmasks, or logprobs.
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
                DevicePtr::from_buf(&self.lm_head.d_last_hidden),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                32,
                4096,
                stream,
            )?;
        }
        Ok(())
    }

    fn finish_lm_head(
        &mut self,
        sess: &Session,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let (norm_in, num_rows) = if let Some(indices) = logit_token_indices {
            if indices.is_empty() {
                return Ok(ptr::null());
            }
            let n = indices.len() as i32;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&self.step_io.d_token_to_seq),
                indices,
                stream,
            )?;
            ops_tensor::qpn_gather_rows_fp16(
                DevicePtr::from_buf(&self.d_hidden),
                DevicePtr::from_buf(&self.step_io.d_token_to_seq),
                DeviceMutPtr::from_buf(&self.lm_head.d_last_hidden),
                n,
                self.hidden_size,
                stream,
            )?;
            (self.lm_head.d_last_hidden.as_ptr(), n)
        } else {
            (self.d_hidden.as_ptr(), dims.num_tokens)
        };

        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: norm_in,
                weight: self.final_norm.as_ptr(),
                output: self.lm_head.d_last_hidden.as_mut_ptr(),
                num_tokens: num_rows,
                hidden_size: self.hidden_size,
                eps: GLM_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;
        let lm_in = DevicePtr::from_buf(&self.lm_head.d_last_hidden);
        let is_verify_lm = self.dflash2_capture_aux && logit_token_indices.is_none();
        let used_qpn4 = is_verify_lm
            && self
                .lm_head
                .project_qpn4_certify_local_argmax(lm_in, num_rows, stream)?;
        if !used_qpn4 {
            self.lm_head.project_and_local_argmax(
                sess,
                lm_in,
                num_rows,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                32,
                4096,
                stream,
            )?;
        }
        if is_verify_lm {
            let _ = self
                .lm_head
                .try_fuse_p2p_ll_verify_top1x(num_rows, stream)?;
        }
        Ok(self.lm_head.logits_ptr())
    }

    /// Executes one pass of the GLM-5.4 looped forward graph (capturable in CUDA Graph when
    /// `pp_external_io == true`!).
    pub fn forward_pass(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        pass: GlmLoopPass,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let pre_end = self.glm_cfg.loop_prelude_layers;
        let loop_end = pre_end + self.glm_cfg.loop_layers;
        let total_l = self.glm_cfg.loop_prelude_layers
            + self.glm_cfg.loop_layers
            + self.glm_cfg.loop_coda_layers;
        let h_bytes = (dims.num_tokens as usize) * (self.hidden_size as usize) * 2;

        match pass {
            GlmLoopPass::FullPp1 => {
                self.lookup_input_embeddings(tp_comm, dims.num_tokens, stream)?;
                self.run_layer_span(sess, tp_comm, 0, pre_end, 0, dims, stream)?;
                for c in 0..self.glm_cfg.loop_cycles {
                    self.run_damp_entry(c, dims.num_tokens, stream)?;
                    self.run_layer_span(sess, tp_comm, pre_end, loop_end, c, dims, stream)?;
                    self.run_damp_exit(dims.num_tokens, stream)?;
                    if c + 1 == self.glm_cfg.loop_cycles
                        && self.dflash2_capture_aux
                        && let Some(ref df) = self.dflash2
                    {
                        df.capture_target_hidden_ptr(
                            81,
                            DevicePtr::from_buf(&self.d_hidden),
                            dims.num_tokens,
                            stream,
                        )?;
                    }
                }
                self.run_layer_span(sess, tp_comm, loop_end, total_l, 0, dims, stream)?;
                self.finish_lm_head(sess, dims, logit_token_indices, stream)
            }
            GlmLoopPass::Stage0 => {
                self.lookup_input_embeddings(tp_comm, dims.num_tokens, stream)?;
                self.run_layer_span(
                    sess,
                    tp_comm,
                    self.start_layer,
                    self.end_layer,
                    0,
                    dims,
                    stream,
                )?;
                self.pack_pp_forward_send(dims.num_tokens, stream)?;
                Ok(ptr::null())
            }
            GlmLoopPass::Stage1PassA => {
                self.unpack_pp_forward_recv(dims.num_tokens, stream)?;
                self.run_layer_span(sess, tp_comm, self.start_layer, pre_end, 0, dims, stream)?;
                self.run_damp_entry(0, dims.num_tokens, stream)?;
                self.run_layer_span(sess, tp_comm, pre_end, self.end_layer, 0, dims, stream)?;
                self.pack_pp_forward_send(dims.num_tokens, stream)?;
                Ok(ptr::null())
            }
            GlmLoopPass::Stage1PassB => {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&self.d_hidden),
                    DevicePtr::from_buf(&self.d_pp_loop_buf),
                    h_bytes,
                    stream,
                )?;
                self.run_damp_entry(1, dims.num_tokens, stream)?;
                self.run_layer_span(sess, tp_comm, pre_end, self.end_layer, 1, dims, stream)?;
                self.pack_pp_forward_send(dims.num_tokens, stream)?;
                Ok(ptr::null())
            }
            GlmLoopPass::Stage2PassA => {
                self.unpack_pp_forward_recv(dims.num_tokens, stream)?;
                self.run_layer_span(sess, tp_comm, self.start_layer, loop_end, 0, dims, stream)?;
                self.run_damp_exit(dims.num_tokens, stream)?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&self.d_pp_loop_buf),
                    DevicePtr::from_buf(&self.d_hidden),
                    h_bytes,
                    stream,
                )?;
                Ok(ptr::null())
            }
            GlmLoopPass::Stage2PassB => {
                self.unpack_pp_forward_recv(dims.num_tokens, stream)?;
                self.run_layer_span(sess, tp_comm, self.start_layer, loop_end, 1, dims, stream)?;
                self.run_damp_exit(dims.num_tokens, stream)?;
                if !self.d_aux_81.is_empty() {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.d_aux_81),
                        DevicePtr::from_buf(&self.d_hidden),
                        h_bytes,
                        stream,
                    )?;
                }
                self.run_layer_span(sess, tp_comm, loop_end, self.end_layer, 0, dims, stream)?;
                self.pack_pp_forward_send(dims.num_tokens, stream)?;
                Ok(ptr::null())
            }
            GlmLoopPass::Stage3 => {
                self.unpack_pp_forward_recv(dims.num_tokens, stream)?;
                if self.dflash2_capture_aux
                    && let Some(ref df) = self.dflash2
                {
                    df.capture_target_hidden_ptr(
                        81,
                        DevicePtr::from_buf(&self.d_aux_81),
                        dims.num_tokens,
                        stream,
                    )?;
                    if self.start_layer > 59 {
                        df.capture_target_hidden_ptr(
                            87,
                            DevicePtr::from_buf(&self.d_aux_87),
                            dims.num_tokens,
                            stream,
                        )?;
                    }
                }
                self.run_layer_span(
                    sess,
                    tp_comm,
                    self.start_layer,
                    self.end_layer,
                    0,
                    dims,
                    stream,
                )?;
                self.finish_lm_head(sess, dims, logit_token_indices, stream)
            }
        }
    }

    pub fn prepare_verify_capture(
        &mut self,
        _sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let vk = verify_k.max(1);
        self.dflash2_capture_aux = self.dflash2.is_some();
        self.dflash2_verify_capture_k = vk;
        self.step_io.prepare_verify_graph_capture(
            batch_size,
            vk,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )
    }

    pub fn prepare_verify_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_batch: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let vk = verify_k.max(1);
        self.dflash2_capture_aux = self.dflash2.is_some();
        self.dflash2_verify_capture_k = vk;
        self.zero_reset_state_slots(&input.reset_state_slots, stream)?;
        self.step_io.prepare_verify_step_replay(
            input,
            bucket_batch,
            vk,
            self.dummy_kv_block,
            self.dummy_state_slot,
            stream,
        )
    }

    fn zero_reset_state_slots(&self, slots: &[i32], stream: OnecatStream) -> Result<()> {
        if slots.is_empty() || self.win_ring_fp16.is_empty() {
            return Ok(());
        }
        let slot_bytes =
            (super::types::GLM_WIN_RING_LEN as usize) * (super::types::GLM_KV_DIM as usize) * 2;
        for &slot in slots {
            if slot >= 0 {
                let off = (slot as usize) * slot_bytes;
                for ring in &self.win_ring_fp16 {
                    if off + slot_bytes <= ring.len() {
                        ops_mem::memset_async(
                            DeviceMutPtr::from_buf_offset(ring, off),
                            0,
                            slot_bytes,
                            stream,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl ModelRunner for GlmLoopRank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.zero_reset_state_slots(&input.reset_state_slots, stream)?;
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let pass = if self.pp_size <= 1 {
            GlmLoopPass::FullPp1
        } else {
            match self.pp_stage {
                0 => GlmLoopPass::Stage0,
                1 => GlmLoopPass::Stage1PassA,
                2 => GlmLoopPass::Stage2PassA,
                3 => GlmLoopPass::Stage3,
                s => bail!("unsupported GLM-5.4 PP stage {s}"),
            }
        };
        self.forward_pass(sess, comm, pass, dims, logit_token_indices, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let dims = self.prepare_verify_capture(sess, bucket_size, 1, stream)?;
        self.dflash2_capture_aux = false;
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_replay(sess, input, bucket_size, 1, stream)?;
        self.dflash2_capture_aux = false;
        Ok(())
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.reconcile_lm_head_packs(sess, comm, stream)?;
        GlmLoopRank::warmup_comm(self, sess, comm, stream)
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.sharded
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
            DeviceMutPtr::from_raw(out_token_ids.cast::<c_void>()),
            self.lm_head.sharded,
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
        self.usable_state_slots
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_slots
    }

    fn gdn_prefix_slot_start(&self) -> i32 {
        self.prefix_slot_start
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_win_ring_slots(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_win_ring_slots(copies, stream)
    }

    fn accel_profile(&self) -> Option<&onecat_plan::AccelerationProfile> {
        Some(&self.accel)
    }

    fn has_mtp(&self) -> bool {
        self.dflash2.is_some()
    }

    fn mtp_steps(&self) -> usize {
        self.dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::max_steps)
    }

    fn mtp_max_batch(&self) -> usize {
        self.dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::max_batch)
    }
}

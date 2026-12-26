// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Qwen3.5 / Qwen3.8 Dense MTP boot-time buffer allocation.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, GraphCache, OnecatCommRmsNormDesc,
    OnecatKvCodec, OnecatStream, PinnedBuf, Session,
};

use crate::blocks::{KvLayerStorage, PagedKvArena, require_comm};
use crate::{
    MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput, StepInput,
    spec_graph_key,
};

use super::Qwen35DenseRank;
use super::types::{MtpRunnerState, MtpShared, MtpWeights, Qwen35ExecView, TargetForwardPtrs};
use super::weights::quantize_mtp_layer_weights;

pub(super) struct MtpAllocParams {
    pub(super) tp_size: usize,
    pub(super) hidden_size: i32,
    pub(super) mtp_steps: usize,
    pub(super) mtp_max_batch: usize,
    pub(super) max_batch: usize,
    pub(super) max_step_tokens: usize,
    pub(super) max_logit_rows: usize,
    pub(super) max_blocks_per_seq_cap: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) dummy_gdn_slot: i32,
}

pub(super) fn init_mtp_runner_state(
    sess: &Session,
    kv_arena: &PagedKvArena,
    weights: MtpWeights,
    d_workspace: &DeviceBuffer,
    p: &MtpAllocParams,
    stream: OnecatStream,
) -> Result<MtpRunnerState> {
    let (kv, kv_codec) = if kv_arena.kv_codec == OnecatKvCodec::ONECAT_KV_FP16 {
        // Target Verify never reads `mtp.kv`, so INT8 per-token-head on MTP's private draft KV
        // layer is 100% mathematically lossless on Target distribution while halving MTP KV
        // bandwidth and saving VRAM in FP16 Target KV mode.
        let tok_heads_per_block =
            (kv_arena.block_size as usize) * (kv_arena.local_kv_heads as usize);
        let data_bytes =
            kv_arena.phys_total_blocks * tok_heads_per_block * (kv_arena.head_dim as usize);
        let scale_bytes =
            kv_arena.phys_total_blocks * tok_heads_per_block * std::mem::size_of::<f32>();
        (
            KvLayerStorage::alloc(sess, data_bytes, scale_bytes, stream)?,
            OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
        )
    } else {
        (kv_arena.alloc_extra_layer(sess, stream)?, kv_arena.kv_codec)
    };
    let quant_layer = quantize_mtp_layer_weights(sess, &weights, d_workspace, stream)?;
    let fc_buf_cols = if p.tp_size == 1 {
        2 * (p.hidden_size as usize)
    } else {
        p.hidden_size as usize
    };
    let k1 = p.mtp_steps + 1;
    let verify_cap = p.mtp_max_batch * k1;
    let mtp_slot_cap = p.max_batch.max(p.mtp_max_batch).max(1);
    let round_meta_cap =
        4 * verify_cap + 4 * p.mtp_max_batch + 1 + 3 * p.mtp_steps * p.mtp_max_batch;
    let sync_meta_cap = verify_cap + 2 * p.mtp_max_batch;
    let bt_cap = p.mtp_max_batch.max(1) * p.max_blocks_per_seq_cap.max(1);

    let shared = Arc::new(MtpShared {
        weights,
        quant_layer,
        kv,
        kv_codec,
    });
    Ok(MtpRunnerState {
        steps: p.mtp_steps,
        max_batch: p.mtp_max_batch,
        shared,
        d_seq_hidden: sess.alloc_zeroed(mtp_slot_cap * (p.hidden_size as usize) * 2, stream)?,
        d_seq_draft0: sess.alloc_zeroed(mtp_slot_cap * 4, stream)?,
        d_norm_tmp: sess.alloc_buffer(p.max_step_tokens * (p.hidden_size as usize) * 2)?,
        d_fc_buf: sess.alloc_buffer(p.max_step_tokens * fc_buf_cols * 2)?,
        d_in_hidden: sess.alloc_zeroed(p.mtp_max_batch * (p.hidden_size as usize) * 2, stream)?,
        d_token_ids: sess.alloc_zeroed(p.max_step_tokens * 4, stream)?,
        d_positions: sess.alloc_zeroed(p.mtp_max_batch * 4, stream)?,
        d_slot_mapping: sess.alloc_zeroed(p.mtp_max_batch * 4, stream)?,
        d_seq_lens: sess.alloc_zeroed(p.mtp_max_batch * 4, stream)?,
        d_query_start_loc: sess.alloc_zeroed((p.mtp_max_batch + 1) * 4, stream)?,
        d_accept_indices: sess.alloc_zeroed(p.mtp_max_batch * 4, stream)?,
        d_out_state_slots: sess.alloc_zeroed(verify_cap * 4, stream)?,
        d_draft_next_tok: sess.alloc_zeroed(p.mtp_max_batch * 4, stream)?,
        draft_out_cap: p.mtp_max_batch * p.mtp_steps,
        d_round_out: sess.alloc_zeroed(
            (p.mtp_max_batch * p.mtp_steps + p.max_logit_rows) * 4,
            stream,
        )?,
        d_round_meta: sess.alloc_zeroed(round_meta_cap * 4, stream)?,
        d_sync_meta: sess.alloc_zeroed(sync_meta_cap * 4, stream)?,
        last_verify_max_blocks: p.max_blocks_per_seq_cap as i32,
        last_verify_max_kv_len: p.graph_max_kv_len,
        h_draft_pos: PinnedBuf::filled(p.mtp_steps * p.mtp_max_batch, 0)?,
        h_draft_slots: PinnedBuf::filled(p.mtp_steps * p.mtp_max_batch, 0)?,
        h_draft_seq_lens: PinnedBuf::filled(p.mtp_steps * p.mtp_max_batch, 1)?,
        h_draft_q_start: PinnedBuf::filled(p.mtp_max_batch + 1, 0)?,
        h_verify_tokens: PinnedBuf::filled(verify_cap, 0)?,
        h_verify_pos: PinnedBuf::filled(verify_cap, 0)?,
        h_verify_slots: PinnedBuf::filled(verify_cap, 0)?,
        h_verify_seq_lens: PinnedBuf::filled(p.mtp_max_batch, 1)?,
        h_verify_q_start: PinnedBuf::filled(p.mtp_max_batch + 1, 0)?,
        h_verify_state_slots: PinnedBuf::filled(p.mtp_max_batch, p.dummy_gdn_slot)?,
        h_verify_out_state_slots: PinnedBuf::filled(verify_cap, -1)?,
        h_sync_tokens: PinnedBuf::filled(verify_cap, 0)?,
        h_accept_indices: PinnedBuf::filled(p.mtp_max_batch, 0)?,
        h_round_meta: PinnedBuf::filled(round_meta_cap, 0)?,
        h_sync_meta: PinnedBuf::filled(sync_meta_cap, 0)?,
        h_round_out: PinnedBuf::filled(p.mtp_max_batch * p.mtp_steps + verify_cap, 0)?,
        last_bt: vec![0i32; bt_cap],
        last_bt_row_lens: vec![0usize; p.mtp_max_batch.max(1)],
        last_bt_stride: 0,
        verify_done_ev: Event::new(sess, false)?,
        sync_launched_in_round: false,
        stochastic: None,
        last_draft_dist: None,
    })
}

impl Qwen35ExecView<'_> {
    /// Target-layer AR + Residual + RMSNorm that additionally returns `used_prefill_sp` so
    /// `DFlash2Shared::capture_target_hidden_into` can AllGather sharded SP residuals during
    /// prefill without touching non-DFlash2 paths.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn ar_norm_target_with_sp_flag(
        &self,
        comm: Option<&Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        did_direct_push: bool,
        want_k16: bool,
        allow_prefill_sp: bool,
        stream: OnecatStream,
    ) -> Result<(bool, bool)> {
        let sh = self.shared;
        let sc = self.scratch;
        if sh.tp_size > 1 {
            let comm_ref = require_comm(comm, "Qwen35 ar_norm_target_with_sp_flag")?;
            if did_direct_push || (want_k16 && num_tokens <= 64) {
                // Only request K16 twin write alongside DirectPush (`recv_only=true`) for
                // M=9..40 (M<=8 is faster reading contiguous row-major `a_fp16` in L1; M>40
                // uses `dense_tiled_hmma`).
                let k16_ptr = if did_direct_push && want_k16 && (9..=40).contains(&num_tokens) {
                    DeviceMutPtr::from_buf(&sc.d_hidden_k16)
                } else {
                    DeviceMutPtr::null()
                };
                match ops_comm::push_1stage_rms_norm_fp16(
                    comm_ref,
                    &OnecatCommRmsNormDesc {
                        hidden_inout: sc.d_hidden.as_mut_ptr(),
                        residual_inout: sc.d_residual.as_mut_ptr(),
                        norm_weight: norm_weight.as_ptr(),
                        k16_output: k16_ptr.as_mut_ptr(),
                        num_tokens,
                        hidden_size: sh.hidden_size,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        recv_only: did_direct_push,
                    },
                    stream,
                ) {
                    Ok(()) => return Ok((!k16_ptr.is_null(), false)),
                    Err(err) if did_direct_push => return Err(err),
                    Err(_) => {}
                }
            }
            if allow_prefill_sp
                && num_tokens > 64
                && (sh.tp_size == 2 || sh.tp_size == 4)
                && (num_tokens as usize).is_multiple_of(sh.tp_size)
                && ops_comm::prefill_push_rs_rms_norm_ag_fp16(
                    comm_ref,
                    &OnecatCommRmsNormDesc {
                        hidden_inout: sc.d_hidden.as_mut_ptr(),
                        residual_inout: sc.d_residual.as_mut_ptr(),
                        norm_weight: norm_weight.as_ptr(),
                        num_tokens,
                        hidden_size: sh.hidden_size,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )
                .is_ok()
            {
                return Ok((false, true));
            }
        }
        self.all_reduce_add_rms_norm(comm, norm_weight, num_tokens, stream)?;
        Ok((false, false))
    }
}

impl Qwen35DenseRank {
    #[inline]
    pub(super) fn dflash2_verify_step_ptrs(
        &self,
        has_rope_pos_delta: bool,
    ) -> Result<TargetForwardPtrs> {
        let df = self.dflash2_ref()?;
        let pos_ptr = if has_rope_pos_delta {
            df.ver_slot_ptr(12)
        } else {
            df.ver_slot_ptr(1)
        };
        Ok(TargetForwardPtrs {
            token_ids: df.ver_slot_ptr(0),
            positions: pos_ptr,
            slot_mapping: df.ver_slot_ptr(2),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            seq_lens: df.ver_slot_ptr(3),
            query_start_loc: df.ver_slot_ptr(6),
            state_slots: df.ver_slot_ptr(8),
            replay_lens: df.ver_slot_ptr(9),
            rmap: df.ver_slot_ptr(10),
            out_state_slots: df.ver_slot_ptr(11),
        })
    }

    pub(super) fn dflash2_forward_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.ensure_qpn4_ready(sess, comm, stream)?;
        if !self.dflash2_ref()?.has_candidate_selector() {
            self.lm_head.ensure_hot_nvfp4_draft_ready(
                sess,
                comm,
                &self.scratch.d_workspace,
                stream,
            )?;
        }
        let active_k = self.active_capture_k();
        let df = self.dflash2_ref()?;
        df.forward_draft(
            sess,
            comm,
            self.shared.embed_tokens,
            &self.lm_head,
            &self.step_io.d_block_table,
            &self.scratch.d_workspace,
            bucket_size,
            active_k,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )
    }

    pub(super) fn dflash2_forward_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.ensure_qpn4_ready(sess, comm, stream)?;
        let active_k = self.active_capture_k();
        let k1 = {
            let df = self.dflash2_ref()?;
            // Capture GPU draft->verify token scatter as node #0 of MTP_VERIFY_GRAPH so Draft
            // chains directly into 64-layer Target Verify with zero CPU-GPU host sync bubble!
            df.scatter_draft_tokens_to_verify(bucket_size, active_k, stream)?;
            active_k + 1
        };
        let verify_tokens = (bucket_size * k1) as i32;
        let ptrs = self.dflash2_verify_step_ptrs(false)?;
        self.forward_target_layers_with_ptrs(
            sess,
            comm,
            bucket_size as i32,
            verify_tokens,
            k1 as i32,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            &ptrs,
            stream,
        )?;
        // Capture greedy verify LM head inside `MTP_VERIFY_GRAPH` (`d_hidden` stays read-only so
        // non-greedy `materialize_logits` still projects exact FP16 logits right after!).
        if self.lm_head.can_capture_argmax(comm) {
            let verify_out_ptr = DeviceMutPtr::from_buf(&self.dflash2_ref()?.d_verify_out_ids);
            self.lm_head.run_bounded_w8a8_verify_argmax(
                sess,
                comm,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                verify_tokens,
                verify_out_ptr,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn dflash2_forward_sync_prepared(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let active_k = self.active_capture_k();
        let df = self.dflash2_ref()?;
        let num_tokens = (bucket_size * (active_k + 1)) as i32;
        df.populate_context_kv(
            sess,
            num_tokens,
            df.ver_slot_ptr(1),
            df.ver_slot_ptr(2),
            &self.scratch.d_workspace,
            stream,
        )
    }

    pub(super) fn dflash2_prefill_sync(
        &self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let df = self.dflash2_ref()?;
        df.prefill_sync(
            sess,
            input.num_tokens,
            DevicePtr::from_buf(&self.step_io.d_positions),
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            &self.scratch.d_workspace,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dflash2_execute_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.step_io.has_active_mrope = false;
        self.lm_head.ensure_qpn4_ready(sess, comm, stream)?;
        if !self.dflash2_ref()?.has_candidate_selector() {
            self.lm_head.ensure_hot_nvfp4_draft_ready(
                sess,
                comm,
                &self.scratch.d_workspace,
                stream,
            )?;
        }
        let lm_sharded = self.lm_head.is_sharded();
        let rank = self.shared.rank;
        let sync_verify_on_host = rank == 0 || comm.is_none() || !lm_sharded;
        let need_draft_d2h = round.materialize_logits || sync_verify_on_host;

        // 1. Direct zero-copy active-prefix block_table diff + overlapped DFlash2 Draft -> Verify.
        let layout = self.dflash2_prepare_draft_direct(
            sess,
            comm,
            graph_cache,
            round,
            bucket_size,
            need_draft_d2h,
            stream,
        )?;
        self.has_rope_pos_delta = layout.has_rope_delta;

        // 2. Target Verify (64 layers + captured greedy verify LM head when `use_graph`).
        let verify_lm_in_graph = layout.use_graph && self.lm_head.can_capture_argmax(comm);
        if layout.use_graph {
            let verify_key = spec_graph_key(
                MTP_VERIFY_GRAPH_BASE,
                layout.eff_b,
                layout.active_k,
                self.max_spec_steps(),
            );
            graph_cache.launch(verify_key, stream)?;
        } else {
            let ptrs = self.dflash2_verify_step_ptrs(layout.has_rope_delta)?;
            self.forward_target_layers_with_ptrs(
                sess,
                comm,
                layout.eff_b as i32,
                (layout.eff_b * layout.k1) as i32,
                layout.k1 as i32,
                round.max_kv_len,
                layout.dst_stride as i32,
                &ptrs,
                stream,
            )?;
        }

        // 3. Target Verify LM Head + overlapped DFlash2 context KV sync (`MTP_SYNC_GRAPH`).
        let n_verify = (layout.actual_b * layout.k1) as i32;
        if round.materialize_logits {
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                n_verify,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                0,
                0,
                stream,
            )?;
            let out_drafts = {
                let df = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("Qwen35 DFlash2 state not initialized"))?;
                df.spec_timer.mark_after_verify(stream)?;
                df.finish_pending_draft_d2h(sess)?;
                df.collect_draft_tokens(layout.actual_b, layout.active_k)
            };
            return Ok((out_drafts, Vec::new()));
        }

        if !verify_lm_in_graph {
            let verify_out_ptr = DeviceMutPtr::from_buf(&self.dflash2_ref()?.d_verify_out_ids);
            self.lm_head.run_bounded_w8a8_verify_argmax(
                sess,
                comm,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                n_verify,
                verify_out_ptr,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                stream,
            )?;
        }

        // Launch `MTP_SYNC_GRAPH` immediately on `stream` on ALL ranks; overlap Rank 0's verify
        // D2H + sync on `copy_stream` (skipping host sync on non-zero ranks when sharded LM head
        // already synchronized via 4-rank `top1x_argmax` / `all_gather`).
        let copy_stream = sess.copy_stream();
        let ver_count = layout.actual_b * layout.k1;
        let sync_key = spec_graph_key(
            MTP_SYNC_GRAPH_BASE,
            layout.eff_b,
            layout.active_k,
            self.max_spec_steps(),
        );
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Qwen35 DFlash2 state not initialized"))?;
        if sync_verify_on_host {
            df.spec_timer.mark_after_verify(stream)?;
            df.ver_meta_h2d_done_ev.record(stream)?;
        }
        if layout.use_graph && graph_cache.has(sync_key) {
            graph_cache.launch(sync_key, stream)?;
        } else {
            let pos_ptr = if layout.has_rope_delta {
                df.ver_slot_ptr(12)
            } else {
                df.ver_slot_ptr(1)
            };
            df.populate_context_kv(
                sess,
                (layout.eff_b * layout.k1) as i32,
                pos_ptr,
                df.ver_slot_ptr(2),
                &self.scratch.d_workspace,
                stream,
            )?;
        }
        df.sync_launched_in_round = true;
        df.prev_round_synced_async = true;
        if sync_verify_on_host {
            ops_mem::stream_wait_event(copy_stream, &df.ver_meta_h2d_done_ev)?;
            if rank == 0 || lm_sharded {
                df.d_verify_out_ids
                    .copy_to_host_slice(&mut df.h_verify_ids[..ver_count], copy_stream)?;
            }
            df.verify_ids_done.record(copy_stream)?;
            df.verify_ids_done.sync()?;
            // Earlier `d_draft_out_ids` D2H on the same `copy_stream` is guaranteed complete too.
            df.draft_d2h_pending = false;
            let out_drafts = df.collect_draft_tokens(layout.actual_b, layout.active_k);
            let out_verify = if rank == 0 || lm_sharded {
                df.h_verify_ids[..ver_count].to_vec()
            } else {
                vec![0i32; ver_count]
            };
            Ok((out_drafts, out_verify))
        } else {
            Ok((Vec::new(), Vec::new()))
        }
    }

    pub(super) fn dflash2_execute_sync(
        &mut self,
        sess: &Session,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let has_rope_delta = self.has_rope_pos_delta;
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Qwen35 DFlash2 state not initialized"))?;
        df.sync_post_verify(
            sess,
            graph_cache,
            Some(&self.shared.gdn_pool),
            sync,
            has_rope_delta,
            &self.scratch.d_workspace,
            stream,
        )
    }
}

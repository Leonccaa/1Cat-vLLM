// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini DSpark CUDA-Graph capture/replay, sampling & sync.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatDtype, OnecatSpecMarkovDesc, OnecatStream,
    P2pLlHandle, Session,
};

use crate::blocks::require_comm;
use crate::{
    MTP_DRAFT_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput, spec_graph_key,
};

use super::Inkling2Rank;
use super::dspark::DraftTokens;
use super::sconv::VerifySconvCtx;
use super::types::{LayerMixer, SConvOpKind, SConvOpWeights};

impl Inkling2Rank {
    /// B-2.2: capture-safety guard for the sconv verify path. The fused single-launch verify
    /// kernels (`sconv_dynamic_verify`/`sconv_residual_verify`, `kernel_size == 4`) are fully
    /// device-driven (in/out state slots and query-start-loc all live in staged device buffers),
    /// so they are CUDA-Graph safe. The per-token fallback loop bakes host-chosen slot offsets
    /// into d2d memcpys and is NOT capturable — refuse capture (the tier falls back to eager)
    /// if any sconv op reachable from the verify forward misses the fused pattern.
    pub(super) fn dspark_verify_sconv_fusable(&self) -> bool {
        if self.sconv_states.is_empty() {
            return true;
        }
        fn fusable(op: &SConvOpWeights) -> bool {
            op.kernel_size == 4
                && match &op.kind {
                    SConvOpKind::Dynamic { .. } => true,
                    SConvOpKind::Static { .. } => op.is_residual_scaled,
                }
        }
        for layer in &self.layers {
            let mixer_ok = match &layer.mixer {
                LayerMixer::RelAttn(rel) => {
                    rel.k_sconv.as_ref().is_none_or(fusable)
                        && rel.v_sconv.as_ref().is_none_or(fusable)
                        && rel.attn_sconv.as_ref().is_none_or(fusable)
                }
                LayerMixer::SConv(sc) => fusable(&sc.sconv),
                LayerMixer::Gqa(gqa) => gqa.attn_sconv.as_ref().is_none_or(fusable),
            };
            if !mixer_ok || !layer.mlp_sconv.as_ref().is_none_or(fusable) {
                return false;
            }
        }
        true
    }

    /// B-2.2: capture-time draft staging for bucket `bucket` at tier width `k`: neutralized
    /// dummy inputs in the exact graph geometry (bucket rows, cap block-table stride, tier k1).
    /// Runs once per tier, before the warmup + capture forwards.
    pub(super) fn prepare_dspark_draft_capture_impl(
        &mut self,
        bucket: usize,
        k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.dspark_verify_sconv_fusable() {
            bail!(
                "DSpark sconv verify ops are not fused-capture-safe (kernel_size != 4 or \
                 non-residual-scaled static); skipping MTP graph capture"
            );
        }
        let ds = self
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
        let k1 = k + 1;
        let (dummy_kv, block_size) = (ds.kv_arena.dummy_block, ds.kv_arena.block_size);
        let bt_stride = self.step_io.max_blocks_per_seq_cap.max(1);
        let dummy_slot = dummy_kv * block_size;
        let pad_seq_len = (k1 as i32).min(block_size.max(1));

        let h_anchor = vec![0i32; bucket];
        let h_positions = vec![0i32; bucket * k1];
        let h_seq_lens = vec![pad_seq_len; bucket];
        let mut h_q_start = vec![0i32; bucket + 1];
        for (s, q) in h_q_start.iter_mut().enumerate().take(bucket) {
            *q = (s * k1) as i32;
        }
        h_q_start[bucket] = (bucket * k1) as i32;
        let mut h_slots = vec![0i32; bucket * k1];
        for s in 0..bucket {
            for j in 0..k1 {
                h_slots[s * k1 + j] = dummy_slot + (j as i32).min(block_size - 1);
            }
        }
        let mut h_bt = vec![-1i32; bucket * bt_stride];
        for s in 0..bucket {
            h_bt[s * bt_stride] = dummy_kv;
        }

        ds.d_anchor_ids.copy_from_host_slice(&h_anchor, stream)?;
        ds.d_draft_positions
            .copy_from_host_slice(&h_positions, stream)?;
        ds.d_draft_slots.copy_from_host_slice(&h_slots, stream)?;
        ds.d_draft_block_table.copy_from_host_slice(&h_bt, stream)?;
        ds.d_draft_seq_lens
            .copy_from_host_slice(&h_seq_lens, stream)?;
        ds.d_draft_q_start
            .copy_from_host_slice(&h_q_start, stream)?;
        // Deterministic dummy `f_rnn` for the warmup/capture Markov forwards (each replay
        // stages the real per-seq gather before the Draft graph launch).
        if let Some(mk) = ds.rnn_markov.as_ref() {
            let row_bytes = (self.hidden_size as usize) * 2;
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&mk.d_batch_f_rnn),
                0,
                bucket * row_bytes,
                stream,
            )?;
        }
        self.stage_dspark_capture_ring(bucket, k1, stream)
    }

    /// Points the window ring at its dummy place. A tier is captured when it is first needed, and the ring's
    /// tables then still are those of the last round: the captured forwards would write their dummy tokens
    /// into the windows of running requests.
    fn stage_dspark_capture_ring(
        &mut self,
        bucket: usize,
        k1: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let stride = self.step_io.max_blocks_per_seq_cap.max(1);
        match self.swa_ring.as_mut() {
            Some(swa) => swa.stage_graph_capture_tokens(bucket, bucket * k1, stride, stream),
            None => Ok(()),
        }
    }

    /// B-2.2: the captured Draft graph body — draft layer kernels + RNN-Markov sampler at the
    /// active tier width. Runs as warmup (pre-capture) and again inside `begin/end_capture`.
    pub(super) fn forward_dspark_draft_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        if k == 0 {
            bail!("DSpark draft capture requested with no active speculative width");
        }
        let k1 = k + 1;
        let bt_stride = self.step_io.max_blocks_per_seq_cap as i32;
        let swa_ptrs = self
            .swa_ring
            .as_ref()
            .map(|swa| (swa.d_slot_mapping_ptr(), swa.d_block_table_ptr()));
        {
            let ds = self
                .dspark
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            self.forward_dspark_draft_layers(
                ds,
                sess,
                comm,
                bucket,
                k1,
                self.graph_max_kv_len,
                bt_stride,
                swa_ptrs,
                stream,
            )?;
        }
        self.sample_rnn_markov_drafts(sess, comm, bucket, k, k1, stream)?;
        Ok(())
    }

    /// B-2.2: capture-time verify staging — all-dummy neutralized verify meta in graph geometry
    /// (via the shared `step_io` capture stager) plus neutralized sconv out-slots for the fused
    /// verify kernels.
    pub(super) fn prepare_dspark_verify_capture_impl(
        &mut self,
        bucket: usize,
        k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k1 = k + 1;
        let _dims = self.step_io.prepare_verify_graph_capture(
            bucket,
            k1,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        if !self.sconv_states.is_empty() {
            let h_out = vec![self.dummy_state_slot; bucket * k1];
            self.d_verify_out_slots
                .copy_from_host_slice(&h_out, stream)?;
        }
        self.stage_dspark_capture_ring(bucket, k1, stream)
    }

    /// B-2.2: the captured Verify graph body — node #0 scatters the device-resident step-major
    /// drafts into the verify token slab (zero host round-trip), then the target backbone runs
    /// at bucket geometry. The sconv fused verify kernels read only staged device buffers; the
    /// host `in_slots`/`out_slots` slices are unreachable on the fused path (guarded at capture
    /// prepare), so empty dummies are safe here.
    pub(super) fn forward_dspark_verify_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let k1 = k + 1;
        let (draft_out_ptr, ver_tok_ptr) = {
            let ds = self
                .dspark
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            (
                DevicePtr::from_buf(&ds.d_draft_out),
                DeviceMutPtr::from_buf(&self.step_io.d_token_ids),
            )
        };
        ops_spec::spec_scatter_draft_tokens_stepmajor(
            draft_out_ptr,
            ver_tok_ptr,
            bucket as i32,
            k as i32,
            stream,
        )?;
        let vctx = if self.sconv_states.is_empty() {
            None
        } else {
            Some(VerifySconvCtx {
                actual_b: bucket,
                k1,
                in_slots: &[],
                out_slots: &[],
            })
        };
        self.forward_backbone_tokens(
            sess,
            comm,
            bucket as i32,
            (bucket * k1) as i32,
            k1 as i32,
            self.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            vctx.as_ref(),
            stream,
        )
    }

    /// B-2.2: one graphed DSpark round — eager host staging at bucket geometry, then the
    /// captured Draft graph, the captured Verify graph (the step-major scatter is its node #0),
    /// and the overlapped draft-ID D2H. Sync/acceptance and the verify LM head stay eager
    /// (lean B-2.2 scope); the LM head runs over the real rows only (padded `d_hidden` rows
    /// are contiguous at the tail and discarded).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_dspark_round_graph_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        actual_b: usize,
        k: usize,
        k1: usize,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let max_k = self.dspark.as_ref().map_or(0, |ds| ds.steps());
        let draft_key = spec_graph_key(MTP_DRAFT_GRAPH_BASE, bucket, k, max_k);
        let verify_key = spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, k, max_k);
        let bt_stride = self.step_io.max_blocks_per_seq_cap;

        // 1. Eager staging at graph geometry (neutralized padding rows).
        self.stage_dspark_draft_inputs(round, actual_b, bucket, k1, bt_stride, stream)?;

        // 2. Draft graph (embeddings + draft layers + RNN-Markov sampler).
        graph_cache.launch(draft_key, stream)?;
        {
            let ds = self
                .dspark
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            // 3. Record the draft-ready event for the overlapped D2H.
            ds.draft_ids_ready_ev.record(stream)?;
        }

        // 4. Verify meta: anchor j=0 + zero draft placeholders (the captured scatter overwrites
        //    j>=1 from `d_draft_out`), neutralized padding rows, graph stride/cap geometry.
        let zero_staging = vec![0i32; actual_b * k];
        let (_dst_stride, _eff_max_kv_len) = self.step_io.upload_mtp_verify_round(
            round,
            &zero_staging,
            bucket,
            true,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        if !self.sconv_states.is_empty() {
            // Fused sconv verify kernels read the out-slots from this device buffer; real rows
            // from the round, padded rows neutralized to the dummy state slot.
            let mut h_out = round.out_state_slots[..actual_b * k1].to_vec();
            h_out.resize(bucket * k1, self.dummy_state_slot);
            self.d_verify_out_slots
                .copy_from_host_slice(&h_out, stream)?;
        }

        // 5. Verify graph: node #0 scatter + target backbone.
        graph_cache.launch(verify_key, stream)?;

        // 6. Overlapped draft-ID D2H on the copy stream behind the verify graph, then the
        //    step-major -> seq-major transpose (host, off the GPU critical path).
        let drafts = {
            let ds = self
                .dspark
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            let copy_stream = sess.copy_stream();
            ops_mem::stream_wait_event(copy_stream, &ds.draft_ids_ready_ev)?;
            ds.d_draft_out
                .copy_to_host_slice(&mut ds.h_draft_stepmajor[..bucket * k], copy_stream)?;
            // The D2H only waits on the draft-ready event, so it completes behind the verify
            // graph; the host transpose then overlaps the remaining verify execution.
            ops_mem::stream_sync(copy_stream)?;
            let mut out = vec![0i32; actual_b * k];
            for b in 0..actual_b {
                for j in 0..k {
                    out[b * k + j] = ds.h_draft_stepmajor[j * bucket + b];
                }
            }
            out
        };

        // 7. Eager LM head + acceptance inputs over the real rows only.
        self.finish_inkling2_verify_lm_head(
            sess,
            comm,
            (actual_b * k1) as i32,
            round.materialize_logits,
            drafts,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_dspark_draft_tokens(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        actual_b: usize,
        k: usize,
        k1: usize,
        stream: OnecatStream,
    ) -> Result<DraftTokens> {
        let has_rnn_markov = self
            .dspark
            .as_ref()
            .is_some_and(|ds| ds.rnn_markov.is_some());
        if has_rnn_markov {
            // B-2.1: RNN-Markov drafts stay device-resident (step-major `d_draft_out`);
            // no mid-round D2H. The caller scatters them into the verify token slab and
            // reads them back once at end-of-round.
            self.sample_rnn_markov_drafts(sess, comm, actual_b, k, k1, stream)?;
            return Ok(DraftTokens::DeviceStepMajor);
        }

        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let t = (actual_b * k1) as i32;
        let ds = self
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;

        if let Some(ref mk) = ds.legacy_markov {
            ds.d_markov_prev
                .copy_from_host_slice(&round.last_accepted_tokens[..actual_b], stream)?;
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&ds.d_hidden),
                t,
                ws_ptr,
                ws_bytes,
                32,
                4096,
                stream,
            )?;
            self.apply_logit_softcap_and_mask(t, stream)?;
            let p2p_ll = self.lm_head.p2p_ll_handle();
            if self.tp_size > 1 && !self.lm_head.is_sharded() {
                // Tied/replicated LM head only materializes `d_logits` on rank 0; run multi-step
                // Markov decoding on rank 0 without P2P-LL and broadcast drafted IDs to all ranks.
                if self.rank == 0 {
                    ops_spec::spec_markov_multi_step_bf16(
                        &OnecatSpecMarkovDesc {
                            base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                            markov_embed_fp16: mk.markov_embed.as_ptr(),
                            markov_head_bf16: mk.markov_head_bf16.as_ptr(),
                            prev_or_anchor_tokens: ds.d_markov_prev.as_ptr() as *const i32,
                            draft_out: ds.d_draft_out.as_mut_ptr() as *mut i32,
                            workspace: ds.d_markov_state_ws.as_mut_ptr(),
                            workspace_bytes: ds.d_markov_state_ws.len(),
                            p2p_ll_handle: ptr::null_mut(),
                            num_seqs: actual_b as i32,
                            block_size: k1 as i32,
                            local_vocab: self.vocab_size,
                            full_vocab: self.vocab_size,
                            vocab_start: 0,
                            rank_dim: mk.markov_rank,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
                ops_comm::broadcast(
                    require_comm(comm, "Inkling2 DSpark markov broadcast")?,
                    DeviceMutPtr::from_buf(&ds.d_draft_out),
                    actual_b * k1 * std::mem::size_of::<i32>(),
                    0,
                    stream,
                )?;
            } else if self.tp_size == 1 || p2p_ll.is_some() {
                let p2p_raw = if self.tp_size > 1 {
                    p2p_ll.map_or(ptr::null_mut(), P2pLlHandle::raw)
                } else {
                    ptr::null_mut()
                };
                ops_spec::spec_markov_multi_step_bf16(
                    &OnecatSpecMarkovDesc {
                        base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                        markov_embed_fp16: mk.markov_embed.as_ptr(),
                        markov_head_bf16: mk.markov_head_bf16.as_ptr(),
                        prev_or_anchor_tokens: ds.d_markov_prev.as_ptr() as *const i32,
                        draft_out: ds.d_draft_out.as_mut_ptr() as *mut i32,
                        workspace: ds.d_markov_state_ws.as_mut_ptr(),
                        workspace_bytes: ds.d_markov_state_ws.len(),
                        p2p_ll_handle: p2p_raw,
                        num_seqs: actual_b as i32,
                        block_size: k1 as i32,
                        local_vocab: self.lm_head.vocab_local,
                        full_vocab: self.vocab_size,
                        vocab_start: self.lm_head.vocab_offset,
                        rank_dim: mk.markov_rank,
                        ..Default::default()
                    },
                    stream,
                )?;
            } else {
                for step in 0..(k1 as i32) {
                    ops_spec::spec_markov_step_local_argmax_bf16(
                        &OnecatSpecMarkovDesc {
                            base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                            markov_embed_fp16: mk.markov_embed.as_ptr(),
                            markov_head_bf16: mk.markov_head_bf16.as_ptr(),
                            prev_or_anchor_tokens: ds.d_markov_prev.as_ptr() as *const i32,
                            out_pair_fp32: ds.d_markov_local_pair.as_mut_ptr() as *mut f32,
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_seqs: actual_b as i32,
                            block_size: k1 as i32,
                            step,
                            local_vocab: self.lm_head.vocab_local,
                            full_vocab: self.vocab_size,
                            vocab_start: self.lm_head.vocab_offset,
                            rank_dim: mk.markov_rank,
                            ..Default::default()
                        },
                        stream,
                    )?;
                    let gathered = if self.tp_size > 1 {
                        ops_comm::all_gather(
                            require_comm(comm, "Inkling2 DSpark markov all_gather")?,
                            DevicePtr::from_buf(&ds.d_markov_local_pair),
                            DeviceMutPtr::from_buf(&ds.d_markov_gather_pair),
                            actual_b * 2,
                            OnecatDtype::ONECAT_DTYPE_FP32,
                            stream,
                        )?;
                        DevicePtr::from_buf(&ds.d_markov_gather_pair)
                    } else {
                        DevicePtr::from_buf(&ds.d_markov_local_pair)
                    };
                    ops_spec::spec_markov_pick_global_argmax(
                        &OnecatSpecMarkovDesc {
                            gathered_pairs_fp32: gathered.as_typed_ptr::<f32>(),
                            prev_tokens_inout: ds.d_markov_prev.as_mut_ptr() as *mut i32,
                            draft_out: ds.d_draft_out.as_mut_ptr() as *mut i32,
                            num_seqs: actual_b as i32,
                            tp_size: self.tp_size as i32,
                            block_size: k1 as i32,
                            step,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }
            let mut full_out = vec![0i32; actual_b * k1];
            ds.d_draft_out.copy_to_host_slice(&mut full_out, stream)?;
            ops_mem::stream_sync(stream)?;
            let mut drafts = Vec::with_capacity(actual_b * k);
            for s in 0..actual_b {
                // `sample_from_anchor = false`: mask rows are `1..k1`.
                drafts.extend_from_slice(&full_out[s * k1 + 1..s * k1 + k1]);
            }
            return Ok(DraftTokens::HostSeqMajor(drafts));
        }

        self.project_inkling2_logits_and_local_argmax(
            sess,
            DevicePtr::from_buf(&ds.d_hidden),
            t,
            stream,
        )?;
        self.lm_head.finish_greedy_argmax(
            comm,
            t,
            DeviceMutPtr::from_buf(&ds.d_draft_out),
            true,
            true,
            false,
            stream,
        )?;
        let mut full_out = vec![0i32; actual_b * k1];
        ds.d_draft_out.copy_to_host_slice(&mut full_out, stream)?;
        ops_mem::stream_sync(stream)?;
        let mut drafts = Vec::with_capacity(actual_b * k);
        for s in 0..actual_b {
            // `sample_from_anchor = false`: mask rows are `1..k1`.
            drafts.extend_from_slice(&full_out[s * k1 + 1..s * k1 + k1]);
        }
        Ok(DraftTokens::HostSeqMajor(drafts))
    }

    /// Post-verify DSpark sync: overwrites accepted token positions in `dspark.kv_arena`
    /// with true DFlare-mixed target context K/V and updates per-seq `f_rnn` at `s * k1 + acc`.
    pub(super) fn execute_dspark_sync_impl(
        &mut self,
        sess: &Session,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref dspark) = self.dspark else {
            return Ok(());
        };
        let b = dspark.last_verify_b.min(sync.num_seqs.max(0) as usize);
        let k1 = dspark.last_verify_k1;
        if b == 0 || k1 == 0 {
            return Ok(());
        }
        let total = b * k1;
        let has_swa_ctx =
            dspark.swa_kv_arena.is_some() && dspark.last_verify_swa_slots.len() >= total;
        let mut commit_slots = vec![-1i32; total];
        let mut commit_swa_slots = if has_swa_ctx {
            vec![-1i32; total]
        } else {
            Vec::new()
        };
        let mut commit_pos = vec![0i32; total];
        let mut f_rnn_rows = Vec::with_capacity(b);
        let mut f_rnn_slots = Vec::with_capacity(b);
        for s in 0..b {
            let acc = sync
                .accept_indices
                .get(s)
                .copied()
                .unwrap_or(0)
                .clamp(0, (k1 - 1) as i32) as usize;
            let keep = (acc + 1).min(k1);
            for j in 0..keep {
                let idx = s * k1 + j;
                commit_slots[idx] = dspark.last_verify_slots[idx];
                if has_swa_ctx {
                    commit_swa_slots[idx] = dspark.last_verify_swa_slots[idx];
                }
                commit_pos[idx] = dspark.last_verify_positions[idx];
            }
            f_rnn_rows.push((s * k1 + acc) as i32);
            let slot = sync
                .mtp_seq_slots
                .get(s)
                .copied()
                .or_else(|| dspark.last_verify_mtp_slots.get(s).copied())
                .unwrap_or(-1);
            f_rnn_slots.push(slot);
        }
        dspark
            .d_ctx_slots
            .copy_from_host_slice(&commit_slots, stream)?;
        let swa_ctx_ptr = if has_swa_ctx {
            dspark
                .d_swa_ctx_slots
                .copy_from_host_slice(&commit_swa_slots, stream)?;
            Some(DevicePtr::from_buf(&dspark.d_swa_ctx_slots))
        } else {
            None
        };
        dspark
            .d_ctx_positions
            .copy_from_host_slice(&commit_pos, stream)?;
        dspark.commit_context_kv(
            sess,
            DevicePtr::from_buf(&dspark.d_ctx_positions),
            DevicePtr::from_buf(&dspark.d_ctx_slots),
            swa_ctx_ptr,
            total as i32,
            self.hidden_size,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            stream,
        )?;
        if let Some(ref mk) = dspark.rnn_markov {
            mk.update_seq_f_rnn(
                DevicePtr::from_buf(&dspark.d_aux_taps),
                dspark.max_step_tokens as i32,
                dspark.target_layer_ids.len() as i32,
                dspark.alpha_row_ptr(dspark.layers.len()),
                &f_rnn_rows,
                &f_rnn_slots,
                self.hidden_size,
                dspark.rms_eps,
                stream,
            )?;
        }
        if let Some(ref mut swa) = self.swa_ring {
            swa.commit_mtp_sync(&sync.accept_indices);
        }
        Ok(())
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini DSpark-7 speculative draft, Markov sampling, target verify & sync.

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc,
    OnecatRmsNormDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::{all_reduce_add_rms_norm_dense, forward_dense_mlp};
use crate::{
    MTP_DRAFT_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, StepInput, spec_graph_key,
};

use super::Inkling2Rank;
use super::dspark_load::Inkling2DSparkState;
use super::sconv::VerifySconvCtx;

/// Where a DSpark drafter's proposed tokens live after `sample_dspark_draft_tokens`.
///
/// - `DeviceStepMajor`: the RNN-Markov path (B-2.1). Drafts stay device-resident in
///   `Dspark::d_draft_out` in step-major `[k, num_seqs]` layout (the autoregressive
///   Markov loop's natural output). The caller scatters them into the verify token
///   slab via `onecat_spec_scatter_draft_tokens_stepmajor` (zero host sync on the
///   draft->verify handoff) and reads them back once at end-of-round.
/// - `HostSeqMajor`: the legacy-Markov / plain-greedy fallback paths return a
///   seq-major `[num_seqs, k]` host Vec (unchanged from pre-B-2.1).
pub(super) enum DraftTokens {
    DeviceStepMajor,
    HostSeqMajor(Vec<i32>),
}

impl Inkling2Rank {
    /// Commits prefill target aux features into DSpark's context KV cache and updates per-seq `f_rnn`.
    pub(super) fn dspark_prefill_sync_impl(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref dspark) = self.dspark else {
            return Ok(());
        };
        if input.num_tokens <= 0 {
            return Ok(());
        }
        let swa_slots = self
            .swa_ring
            .as_ref()
            .map(super::swa_ring::SwaRingManager::d_slot_mapping_dev_ptr);
        dspark.commit_context_kv(
            sess,
            DevicePtr::from_buf(&self.step_io.d_positions),
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            swa_slots,
            input.num_tokens,
            self.hidden_size,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            stream,
        )?;
        if let Some(ref mk) = dspark.rnn_markov
            && !input.mtp_seq_slots.is_empty()
            && !input.logit_token_indices.is_empty()
        {
            mk.update_seq_f_rnn(
                DevicePtr::from_buf(&dspark.d_aux_taps),
                dspark.max_step_tokens as i32,
                dspark.target_layer_ids.len() as i32,
                dspark.alpha_row_ptr(dspark.layers.len()),
                &input.logit_token_indices,
                &input.mtp_seq_slots,
                self.hidden_size,
                dspark.rms_eps,
                stream,
            )?;
        }
        if let (Some(swa), Some(ds_src), Some(ds_prefix)) = (
            self.swa_ring.as_mut(),
            dspark.swa_kv_arena.as_ref(),
            dspark.prefix_swa_kv_arena.as_ref(),
        ) {
            swa.flush_dspark_prefix_saves(ds_src, ds_prefix, stream)?;
        }
        Ok(())
    }

    /// Runs one DSpark-7 speculative draft + target multi-token verify round.
    pub(super) fn execute_dspark_round_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let actual_b = round.num_seqs as usize;
        let k = round.mtp_steps as usize;
        let k1 = k + 1;
        let (draft_block_size, max_b) = {
            let ds = self
                .dspark
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter not active on Inkling2Rank"))?;
            (ds.draft_block_size, ds.max_batch())
        };
        if actual_b == 0 || actual_b > max_b || k == 0 || k1 > draft_block_size {
            bail!(
                "invalid Inkling2 DSpark round: num_seqs={actual_b} (max={max_b}), k={k}, block={draft_block_size}"
            );
        }

        // B-2.2: Draft+Verify CUDA-Graph replay (lean scope — sync/accept stay eager). The
        // engine only passes `bucket_size` when all three tier graphs are captured and the
        // (bucket, k) tier is registered; re-check the keys here so a missing/partial capture
        // degrades to the B-2.1 eager path instead of failing the round.
        let max_k = self.dspark.as_ref().map_or(0, |ds| ds.steps());
        let graph_bucket = bucket_size.filter(|&b| {
            b >= actual_b
                && b <= max_b
                && round.max_kv_len <= self.graph_max_kv_len
                && self
                    .dspark
                    .as_ref()
                    .is_some_and(|ds| ds.rnn_markov.is_some())
                && graph_cache.has(spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k))
                && graph_cache.has(spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k))
        });
        if let Some(bucket) = graph_bucket {
            return self.execute_dspark_round_graph_impl(
                sess,
                comm,
                graph_cache,
                round,
                actual_b,
                k,
                k1,
                bucket,
                stream,
            );
        }

        let total_draft_tokens = actual_b * k1;
        let max_blocks = round.max_blocks_per_seq.max(1) as usize;

        // B-2.2: stage every host-dependent input (H2D/d2d, SWA ring, sync snapshots) in one
        // place shared with the graph replay path. With `eff_b == actual_b` and
        // `bt_stride == max_blocks` this is byte-identical to the pre-B-2.2 eager staging.
        let max_kv_len =
            self.stage_dspark_draft_inputs(round, actual_b, actual_b, k1, max_blocks, stream)?;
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
                actual_b,
                k1,
                max_kv_len,
                max_blocks as i32,
                swa_ptrs,
                stream,
            )?;
        }

        let drafts_tokens =
            self.sample_dspark_draft_tokens(sess, comm, round, actual_b, k, k1, stream)?;
        // B-2.1 zero-bubble draft->verify handoff: RNN-Markov drafts stay device-resident
        // (step-major `d_draft_out`). Record the ready event, stage verify meta with zero
        // placeholders (the anchor j=0 is staged from `last_accepted_tokens`), scatter the
        // real drafts into the verify token slab on-GPU, and hide the host readback behind
        // Target Verify on the copy stream. Host-draft paths (legacy Markov / greedy) stage
        // the seq-major drafts directly, exactly as pre-B-2.1.
        let device_drafts = matches!(drafts_tokens, DraftTokens::DeviceStepMajor);
        if device_drafts {
            let ds = self
                .dspark
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            ds.draft_ids_ready_ev.record(stream)?;
        }

        let zero_staging = vec![0i32; actual_b * k];
        let (dst_stride, eff_max_kv_len) = {
            let upload_src: &[i32] = if device_drafts {
                &zero_staging
            } else if let DraftTokens::HostSeqMajor(ref v) = drafts_tokens {
                v.as_slice()
            } else {
                &zero_staging
            };
            self.step_io.upload_mtp_verify_round(
                round,
                upload_src,
                actual_b,
                false,
                self.kv_arena.dummy_block,
                self.kv_arena.block_size,
                self.dummy_state_slot,
                self.graph_max_kv_len,
                stream,
            )?
        };
        if device_drafts {
            // Scatter device-resident step-major drafts into the seq-major verify token slab:
            // `d_token_ids[b*k1 + 1 + j] = d_draft_out[j*actual_b + b]`. Ordered after the
            // verify-meta H2D by `flush_padded_h2d`'s `h2d_ready_event` wait on this stream.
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
                actual_b as i32,
                k as i32,
                stream,
            )?;
            // Overlap the draft-ID D2H on the copy stream behind Target Verify (zero host
            // bubble), mirroring DFlash2 `draft_and_prepare_verify_zero_bubble`.
            let ds = self
                .dspark
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            let copy_stream = sess.copy_stream();
            ops_mem::stream_wait_event(copy_stream, &ds.draft_ids_ready_ev)?;
            ds.d_draft_out
                .copy_to_host_slice(&mut ds.h_draft_stepmajor[..actual_b * k], copy_stream)?;
            ds.draft_d2h_pending = true;
        }
        if dst_stride != max_blocks
            && let Some(ref mut swa) = self.swa_ring
        {
            let _ = swa.stage_mtp_verify(round, actual_b, dst_stride, stream)?;
        }
        let has_sconv = !self.sconv_states.is_empty();
        let vctx = if has_sconv {
            self.d_verify_out_slots
                .copy_from_host_slice(&round.out_state_slots[..total_draft_tokens], stream)?;
            Some(VerifySconvCtx {
                actual_b,
                k1,
                in_slots: &round.state_slots,
                out_slots: &round.out_state_slots,
            })
        } else {
            None
        };
        self.forward_backbone_tokens(
            sess,
            comm,
            actual_b as i32,
            total_draft_tokens as i32,
            k1 as i32,
            eff_max_kv_len,
            dst_stride as i32,
            vctx.as_ref(),
            stream,
        )?;

        // B-2.1: materialize the seq-major `[actual_b, k]` drafts for the rejection sampler.
        // Device path: the overlapped D2H completed behind Target Verify; sync the copy stream
        // and transpose step-major -> seq-major on the host (off the GPU critical path). Host
        // path: the drafts were already on the host.
        let drafts: Vec<i32> = if device_drafts {
            let ds = self
                .dspark
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            if ds.draft_d2h_pending {
                ops_mem::stream_sync(sess.copy_stream())?;
                ds.draft_d2h_pending = false;
            }
            let mut out = vec![0i32; actual_b * k];
            for b in 0..actual_b {
                for j in 0..k {
                    out[b * k + j] = ds.h_draft_stepmajor[j * actual_b + b];
                }
            }
            out
        } else if let DraftTokens::HostSeqMajor(v) = drafts_tokens {
            v
        } else {
            Vec::new()
        };

        self.finish_inkling2_verify_lm_head(
            sess,
            comm,
            total_draft_tokens as i32,
            round.materialize_logits,
            drafts,
            stream,
        )
    }

    /// Stages every host-dependent input of a DSpark draft round into the device buffers the
    /// (capturable) draft kernel sequence reads: draft meta H2D, RNN-Markov `f_rnn` gather +
    /// `prev_tokens` seed, SWA ring staging, and the sync snapshots. Shared by the eager round
    /// (`eff_b == actual_b`, `bt_stride == max_blocks`) and the B-2.2 graph replay
    /// (`eff_b == bucket`, `bt_stride == max_blocks_per_seq_cap`); padded rows `actual_b..eff_b`
    /// are neutralized exactly like `step_io::finish_padded_rows` so the graph geometry matches.
    /// Returns the round-derived `max_kv_len` (the eager draft-attention hint).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_dspark_draft_inputs(
        &mut self,
        round: &MtpRoundInput,
        actual_b: usize,
        eff_b: usize,
        k1: usize,
        bt_stride: usize,
        stream: OnecatStream,
    ) -> Result<i32> {
        let total_real = actual_b * k1;
        let src_bt_stride = round.max_blocks_per_seq.max(1) as usize;

        let mut h_anchor = vec![0i32; eff_b];
        h_anchor[..actual_b].copy_from_slice(&round.last_accepted_tokens[..actual_b]);
        let mut h_positions = vec![0i32; eff_b * k1];
        let mut h_seq_lens = vec![0i32; eff_b];
        let mut h_q_start = vec![0i32; eff_b + 1];
        let mut h_slots = vec![0i32; eff_b * k1];
        let mut max_kv_len = 0i32;
        for s in 0..actual_b {
            let base = round.base_kv_lens[s];
            for j in 0..k1 {
                h_positions[s * k1 + j] = base + j as i32;
            }
            let seq_len = base + k1 as i32;
            max_kv_len = max_kv_len.max(seq_len);
            h_seq_lens[s] = seq_len;
            h_slots[s * k1..(s + 1) * k1]
                .copy_from_slice(&round.verify_slot_mapping[s * k1..(s + 1) * k1]);
        }
        for (s, q) in h_q_start.iter_mut().enumerate().take(eff_b) {
            *q = (s * k1) as i32;
        }
        h_q_start[eff_b] = (eff_b * k1) as i32;

        // Neutralized padding rows (mirror `step_io::finish_padded_rows`).
        let (dummy_kv, block_size) = {
            let ds = self
                .dspark
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            (ds.kv_arena.dummy_block, ds.kv_arena.block_size)
        };
        let dummy_slot = dummy_kv * block_size;
        let pad_seq_len = (k1 as i32).min(block_size.max(1));
        for s in actual_b..eff_b {
            h_seq_lens[s] = pad_seq_len;
            for j in 0..k1 {
                h_slots[s * k1 + j] = dummy_slot + (j as i32).min(block_size - 1);
            }
        }

        // Draft block table at the round/eager or graph stride: real rows copy the round's
        // compact table (remainder columns -1, exactly like `step_io::copy_bt_row`), padded
        // rows point at the draft arena's dummy block.
        let mut h_bt = vec![0i32; eff_b * bt_stride];
        for s in 0..actual_b {
            let len = src_bt_stride.min(bt_stride);
            let (s0, d0) = (s * src_bt_stride, s * bt_stride);
            if s0 + len <= round.block_table.len() {
                h_bt[d0..d0 + len].copy_from_slice(&round.block_table[s0..s0 + len]);
            }
            if len < bt_stride {
                h_bt[d0 + len..d0 + bt_stride].fill(-1);
            }
        }
        for s in actual_b..eff_b {
            h_bt[s * bt_stride] = dummy_kv;
            if bt_stride > 1 {
                h_bt[s * bt_stride + 1..(s + 1) * bt_stride].fill(-1);
            }
        }

        let swa_out_slots = if let Some(ref mut swa) = self.swa_ring {
            Some(swa.stage_mtp_verify(round, eff_b, bt_stride, stream)?)
        } else {
            None
        };

        {
            let ds = self
                .dspark
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            ds.last_verify_slots.clear();
            ds.last_verify_slots
                .extend_from_slice(&round.verify_slot_mapping[..total_real]);
            ds.last_verify_swa_slots.clear();
            if let Some(ref ss) = swa_out_slots {
                ds.last_verify_swa_slots.extend_from_slice(ss);
            }
            ds.last_verify_positions.clear();
            ds.last_verify_positions
                .extend_from_slice(&h_positions[..total_real]);
            ds.last_verify_mtp_slots.clear();
            ds.last_verify_mtp_slots
                .extend_from_slice(&round.mtp_seq_slots[..actual_b.min(round.mtp_seq_slots.len())]);
            ds.last_verify_b = actual_b;
            ds.last_verify_k1 = k1;

            ds.d_anchor_ids.copy_from_host_slice(&h_anchor, stream)?;
            ds.d_draft_positions
                .copy_from_host_slice(&h_positions, stream)?;
            ds.d_draft_slots.copy_from_host_slice(&h_slots, stream)?;
            ds.d_draft_block_table.copy_from_host_slice(&h_bt, stream)?;
            ds.d_draft_seq_lens
                .copy_from_host_slice(&h_seq_lens, stream)?;
            ds.d_draft_q_start
                .copy_from_host_slice(&h_q_start, stream)?;
        }

        // RNN-Markov host staging (hoisted out of the capturable Markov kernel sequence):
        // per-seq `f_rnn` gather + `prev_tokens = last_accepted_tokens` seed (+ zero padding
        // for graph determinism; `h_anchor` already holds exactly that layout).
        if self
            .dspark
            .as_ref()
            .is_some_and(|ds| ds.rnn_markov.is_some())
        {
            self.stage_dspark_rnn_markov_inputs(round, actual_b, eff_b, stream)?;
            let ds = self
                .dspark
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            if let Some(mk) = ds.rnn_markov.as_ref() {
                mk.d_prev_tokens.copy_from_host_slice(&h_anchor, stream)?;
            }
        }

        Ok(max_kv_len)
    }

    /// B-2.2: the capturable DSpark draft kernel sequence — mask/anchor embeddings, anchor
    /// residual seeding, and the full draft-layer loop (QKV/split/rope-KV-write/paged-attn/
    /// O-proj/TP all-reduce/MLP). Pure device work reading only the buffers staged by
    /// [`Self::stage_dspark_draft_inputs`]; `eff_b`/`max_kv_len`/`max_blocks_per_seq` are the
    /// graph's baked geometry at capture time and the live round geometry on the eager path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_dspark_draft_layers(
        &self,
        ds: &Inkling2DSparkState,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k1: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        swa_ptrs: Option<(*const i32, *const i32)>,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let total_draft_tokens = eff_b * k1;
        let h = self.hidden_size as usize;

        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&ds.d_zero_ids),
            ds.mask_embed,
            DeviceMutPtr::from_buf(&ds.d_residual),
            total_draft_tokens as i32,
            self.hidden_size,
            1,
            stream,
        )?;
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&ds.d_anchor_ids),
            self.embed_tokens,
            DeviceMutPtr::from_buf(&ds.d_anchor_embed),
            eff_b as i32,
            self.hidden_size,
            self.vocab_size,
            stream,
        )?;
        if !self.embed_norm.is_null() {
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: ds.d_anchor_embed.as_ptr(),
                    weight: self.embed_norm.as_ptr(),
                    output: ds.d_anchor_embed.as_mut_ptr(),
                    num_tokens: eff_b as i32,
                    hidden_size: self.hidden_size,
                    eps: self.rms_eps,
                    gemma_style: self.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        }
        let row_bytes = h * 2;
        for s in 0..eff_b {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&ds.d_residual, s * k1 * row_bytes),
                DevicePtr::from_buf_offset(&ds.d_anchor_embed, s * row_bytes),
                row_bytes,
                stream,
            )?;
        }

        let t = total_draft_tokens as i32;
        let q_dim = ds.local_q_heads * ds.head_dim;
        let kv_dim = ds.local_kv_heads * ds.head_dim;
        let softmax_scale = 1.0f32 / (ds.head_dim as f32).sqrt();

        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: ds.d_residual.as_ptr(),
                weight: ds.layers[0].input_layernorm.as_ptr(),
                output: ds.d_hidden.as_mut_ptr(),
                num_tokens: t,
                hidden_size: self.hidden_size,
                eps: ds.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;

        let num_draft_layers = ds.layers.len();
        for li in 0..num_draft_layers {
            let layer = &ds.layers[li];
            layer.qkv_proj.forward(
                sess,
                ds.d_hidden.as_ptr(),
                ds.d_fused_proj.as_mut_ptr(),
                t,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: ds.d_fused_proj.as_ptr(),
                    out0: ds.d_q.as_mut_ptr(),
                    out1: ds.d_k.as_mut_ptr(),
                    out2: ds.d_v.as_mut_ptr(),
                    out3: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens: t,
                    d0: q_dim,
                    d1: kv_dim,
                    d2: kv_dim,
                    d3: 0,
                },
                stream,
            )?;
            let (kv, layer_slots_ptr, layer_bt_ptr) = if layer.is_local {
                let swa_arena = ds
                    .swa_kv_arena
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DSpark SWA KV arena missing"))?;
                let (sp, bp) =
                    swa_ptrs.ok_or_else(|| anyhow::anyhow!("DSpark SWA staging missing"))?;
                (swa_arena.layer(layer.kv_layer_idx), sp, bp)
            } else {
                (
                    ds.kv_arena.layer(layer.kv_layer_idx),
                    ds.d_draft_slots.as_ptr() as *const i32,
                    ds.d_draft_block_table.as_ptr() as *const i32,
                )
            };
            ops_attention::qk_norm_rope_kv_write(
                &OnecatQkNormRopeKvDesc {
                    q: ds.d_q.as_mut_ptr(),
                    k: ds.d_k.as_mut_ptr(),
                    v: ds.d_v.as_ptr(),
                    q_norm_w: layer.q_norm.as_ptr(),
                    k_norm_w: layer.k_norm.as_ptr(),
                    cos_sin_cache: ds.cos_sin_cache.as_ptr(),
                    positions: ds.d_draft_positions.as_ptr() as *const i32,
                    slot_mapping: layer_slots_ptr,
                    k_cache: kv.k_cache.as_mut_ptr(),
                    v_cache: kv.v_cache.as_mut_ptr(),
                    k_scales: kv.k_scales_mut_ptr(),
                    v_scales: kv.v_scales_mut_ptr(),
                    num_tokens: t,
                    num_q_heads: ds.local_q_heads,
                    num_kv_heads: ds.local_kv_heads,
                    head_dim: ds.head_dim,
                    rotary_dim: ds.head_dim,
                    block_size: ds.kv_arena.block_size,
                    rms_eps: ds.rms_eps,
                    gemma_norm: false,
                    neox_style: true,
                    kv_codec: ds.kv_arena.kv_codec,
                },
                stream,
            )?;
            ops_attention::paged_attention(
                sess,
                &OnecatPagedAttnDesc {
                    q: ds.d_q.as_ptr(),
                    k_cache: kv.k_cache.as_ptr(),
                    v_cache: kv.v_cache.as_ptr(),
                    k_scales: kv.k_scales_ptr(),
                    v_scales: kv.v_scales_ptr(),
                    block_table: layer_bt_ptr,
                    seq_lens: ds.d_draft_seq_lens.as_ptr() as *const i32,
                    query_start_loc: ds.d_draft_q_start.as_ptr() as *const i32,
                    output: ds.d_attn_out.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_seqs: eff_b as i32,
                    num_tokens: t,
                    max_q_len: k1 as i32,
                    max_kv_len,
                    max_blocks_per_seq,
                    num_q_heads: ds.local_q_heads,
                    num_kv_heads: ds.local_kv_heads,
                    head_dim: ds.head_dim,
                    block_size: ds.kv_arena.block_size,
                    sliding_window: layer.sliding_window,
                    softmax_scale,
                    kv_codec: ds.kv_arena.kv_codec,
                    is_causal: false,
                },
                stream,
            )?;
            layer.o_proj.forward(
                sess,
                ds.d_attn_out.as_ptr(),
                ds.d_hidden.as_mut_ptr(),
                t,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            all_reduce_add_rms_norm_dense(
                comm,
                self.tp_size,
                self.tp_size > 1,
                &ds.d_hidden,
                &ds.d_residual,
                layer.post_attention_layernorm,
                t,
                self.hidden_size,
                ds.rms_eps,
                false,
                stream,
            )?;
            forward_dense_mlp(
                sess,
                Default::default(),
                &layer.mlp,
                self.rank,
                ds.inter_local,
                &ds.d_hidden,
                &ds.d_gate_up,
                &ds.d_mlp_mid,
                &ds.d_mlp_aux,
                t,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            let next_norm = if li + 1 < num_draft_layers {
                ds.layers[li + 1].input_layernorm
            } else {
                ds.final_norm
            };
            all_reduce_add_rms_norm_dense(
                comm,
                self.tp_size,
                self.tp_size > 1,
                &ds.d_hidden,
                &ds.d_residual,
                next_norm,
                t,
                self.hidden_size,
                ds.rms_eps,
                false,
                stream,
            )?;
        }
        Ok(())
    }
}

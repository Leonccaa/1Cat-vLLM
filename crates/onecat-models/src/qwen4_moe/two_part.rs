// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Two-part prefill of Qwen4-MoE: the two parts of one prompt pass run layer by layer on one stream,
//! the all-reduce of each part under the compute of the other (`blocks::run_two_part_layers`).
//!
//! The two parts are two consecutive prompt chunks, interleaved per layer. What a part keeps beyond
//! one call lies in row-indexed buffers, which a view reaches through its [`RowWindow`].

use anyhow::{Result, anyhow};
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatRmsNormDesc, OnecatStream, P2pLlHandle,
    PinnedBuf, Session,
};

use crate::blocks::{
    LayerCancelPacer, SplitSave, SplitSavePlan, StepCancelContext, TwoPartDeviceMeta, TwoPartId,
    TwoPartMetaBuf, TwoPartPlan, TwoPartPolicy, TwoPartSublayer, run_two_part_layers,
};
use crate::{GraphCaptureDims, StepInput};

use super::shared::{Qwen4ExecView, Qwen4Shared};
use super::types::{HcWeights, PleScratch, Qwen4AttnBlock, TargetStepPtrs};

/// The rows a view works on: all of the pass, or the part of it that starts at `rows`.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct RowWindow {
    rows: usize,
    /// Byte offset of the part's first sequence in the block table.
    block_table_bytes: usize,
}

impl RowWindow {
    pub(super) fn is_later_part(&self) -> bool {
        self.rows > 0
    }
}

/// The buffers that hold one row per token across the calls of a pass.
impl Qwen4ExecView<'_> {
    fn rows_of(&self, buf: &DeviceBuffer, row_bytes: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(buf, self.window.rows * row_bytes)
    }

    /// The rows of a `[tokens, hidden]` FP16 buffer.
    pub(super) fn hidden_rows(&self, buf: &DeviceBuffer) -> DeviceMutPtr {
        self.rows_of(buf, self.shared.hidden_size as usize * 2)
    }

    pub(super) fn hidden(&self) -> DeviceMutPtr {
        self.hidden_rows(&self.scratch.d_hidden)
    }

    pub(super) fn residual(&self) -> DeviceMutPtr {
        self.hidden_rows(&self.scratch.d_residual)
    }

    pub(super) fn hyper(&self) -> DeviceMutPtr {
        self.rows_of(&self.scratch.d_hyper, self.shared.hyper_dim as usize * 2)
    }

    pub(super) fn hc_normed(&self) -> DeviceMutPtr {
        self.rows_of(
            &self.scratch.d_hc_normed,
            self.shared.hyper_dim as usize * 2,
        )
    }

    pub(super) fn hc_inj(&self) -> DeviceMutPtr {
        self.rows_of(&self.scratch.d_hc_inj, self.shared.hc_count as usize * 2)
    }

    pub(super) fn ple_emb(&self, ple_scratch: &PleScratch) -> DeviceMutPtr {
        self.hidden_rows(&ple_scratch.d_emb)
    }

    pub(super) fn block_table(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(self.d_block_table, self.window.block_table_bytes)
    }
}

/// HyperConnection models on TP4 shard their mixes across the ranks with collectives of their own
/// (SP-HC), and a sharded QSA index gathers its scores per pass. `per_pass_kv` marks runners whose
/// KV reads are set up once per pass (host KV tier, decode context parallelism).
pub(super) fn layout_allows_two_part(
    use_hc: bool,
    tp_size: usize,
    sharded_index: bool,
    per_pass_kv: bool,
) -> bool {
    !(sharded_index || per_pass_kv || use_hc && tp_size == 4)
}

/// The state is saved inside a pass after `save_rows` tokens. The first part of a split pass cannot
/// save it: the later part takes its recurrent state over from the first one.
pub(super) fn save_allows_cut(save_rows: Option<i32>, cut: i32) -> bool {
    save_rows.is_none_or(|rows| rows > cut)
}

/// Whether the mix of the layer behind an MLP can run right after that MLP's combine: not when the
/// PLE layer or a hidden-state mean tap changes or reads the streams first. Behind the last layer
/// comes the final mixer, which no tap precedes.
pub(super) fn mix_follows_mlp(
    next: usize,
    num_layers: usize,
    next_is_ple: bool,
    next_is_mean_tap: bool,
) -> bool {
    !(next_is_ple || next < num_layers && next_is_mean_tap)
}

/// The sequence of each token of a part, numbered from the part's first sequence.
pub(super) fn part_token_to_seq(query_start_loc: &[i32], out: &mut [i32]) {
    for (seq, bounds) in query_start_loc.windows(2).enumerate() {
        out[bounds[0] as usize..bounds[1] as usize].fill(seq as i32);
    }
}

/// The query length a part passes to its kernels. The attention kernels pick their path by it (a single
/// sequence is recognised by `num_tokens == max_q_len`), so a part has to state its own length to run
/// like a prompt chunk of its size. Above 8 it stays above 8: a part of a prefill pass whose sequences
/// are all short must not enter the decode kernels.
pub(super) fn part_max_q_len(pass: i32, part: i32) -> i32 {
    const LONGEST_DECODE_QUERY: i32 = 8;
    part.max(pass.min(LONGEST_DECODE_QUERY + 1))
}

/// One two-part pass, planned and uploaded.
pub(super) struct TwoPartStep {
    plan: TwoPartPlan,
    meta: TwoPartDeviceMeta,
    token_to_seq_b: DevicePtr,
    seq_lens_cb: [DevicePtr; 2],
    /// The state save the later part makes on its way.
    split_b: Option<SplitSave>,
}

/// Per-runner metadata of the two parts.
pub(super) struct TwoPartStaging {
    meta: TwoPartMetaBuf,
    /// `[sequence of each token of part B | seq_len / 4 of part A | seq_len / 4 of part B]`.
    host: PinnedBuf<i32>,
    device: DeviceBuffer,
    /// What the last `prepare` decided, for the card test: `None` for a pass that stays whole,
    /// else the length of the first part and the row at which the later part saves.
    #[cfg(test)]
    pub(super) prepared: Option<(i32, Option<i32>)>,
}

impl TwoPartStaging {
    pub(super) fn alloc(
        sess: &Session,
        max_tokens: usize,
        max_batch: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        // `TwoPartMetaBuf` holds at least 16 sequences.
        let ints = max_tokens + 2 * max_batch.max(16);
        Ok(Self {
            meta: TwoPartMetaBuf::alloc(sess, max_batch, stream)?,
            host: PinnedBuf::filled(ints, 0)?,
            device: sess.alloc_zeroed(ints * 4, stream)?,
            #[cfg(test)]
            prepared: None,
        })
    }

    pub(super) fn stage_step(&mut self, input: &StepInput) {
        self.meta.stage_step(input);
    }

    pub(super) fn clear(&mut self) {
        self.meta.clear();
    }

    /// Plans and uploads the staged step's two parts, or `None` when the step runs as one pass.
    /// `save` is the state save armed for this pass, with the plan that rewrites it for the later
    /// part.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        shared: &Qwen4Shared,
        per_pass_kv: bool,
        comm: Option<&Comm>,
        num_tokens: i32,
        save: Option<(SplitSave, &mut SplitSavePlan)>,
        stream: OnecatStream,
    ) -> Result<Option<TwoPartStep>> {
        #[cfg(test)]
        {
            self.prepared = None;
        }
        let sharded_index = shared.qsa_index.mode().is_sharded();
        if !layout_allows_two_part(shared.use_hc, shared.tp_size, sharded_index, per_pass_kv) {
            return Ok(None);
        }
        let Some(plan) = self.meta.try_plan(
            comm,
            TwoPartPolicy::PcieOnly,
            shared.tp_size,
            num_tokens,
            shared.hidden_size,
            &[],
        ) else {
            return Ok(None);
        };
        let cut = plan.part_a.num_tokens;
        if !save_allows_cut(save.as_ref().map(|(s, _)| s.rows()), cut) {
            return Ok(None);
        }
        let split_b = match save {
            Some((s, split_plan)) => {
                Some(split_plan.rebase(s, cut, plan.part_b.num_tokens, stream)?)
            }
            None => None,
        };
        let meta = self.meta.upload_plan(&plan, stream)?;
        let tokens_b = plan.part_b.num_tokens as usize;
        let cb_a = tokens_b;
        let cb_b = cb_a + plan.part_a.seq_lens.len();
        let end = cb_b + plan.part_b.seq_lens.len();
        let host = self.host.as_mut_slice();
        part_token_to_seq(&plan.part_b.query_start_loc, &mut host[..tokens_b]);
        let lens = plan.part_a.seq_lens.iter().chain(&plan.part_b.seq_lens);
        for (out, &seq_len) in host[cb_a..end].iter_mut().zip(lens) {
            *out = seq_len / 4;
        }
        self.device.copy_from_host_slice(&host[..end], stream)?;
        #[cfg(test)]
        {
            self.prepared = Some((cut, split_b.as_ref().map(SplitSave::rows)));
        }
        Ok(Some(TwoPartStep {
            plan,
            meta,
            token_to_seq_b: DevicePtr::from_buf(&self.device),
            seq_lens_cb: [
                DevicePtr::from_buf_offset(&self.device, cb_a * 4),
                DevicePtr::from_buf_offset(&self.device, cb_b * 4),
            ],
            split_b,
        }))
    }
}

/// One part of the pass: its view, its step pointers and its shape.
struct Part<'a> {
    view: Qwen4ExecView<'a>,
    ptrs: TargetStepPtrs,
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    max_kv_len: i32,
}

/// The step pointers of the part starting at token `first_token` and sequence `first_seq`.
fn part_ptrs(
    whole: &TargetStepPtrs,
    first_token: i32,
    first_seq: i32,
    [seq_lens, seq_lens_cb, tok_to_seq, q_start]: [DevicePtr; 4],
) -> TargetStepPtrs {
    let tok = first_token as usize * 4;
    let seq = first_seq as usize * 4;
    TargetStepPtrs {
        token_ids: whole.token_ids.byte_add(tok),
        positions: whole.positions.byte_add(tok),
        rope_positions: whole.rope_positions.byte_add(tok),
        slot_mapping: whole.slot_mapping.byte_add(tok),
        seq_lens,
        seq_lens_cb,
        tok_to_seq,
        q_start,
        state_slots: whole.state_slots.byte_add(seq),
        gdn_state_slots: whole.gdn_state_slots.byte_add(seq),
        // Only the verify pass, which is never split, reads these three.
        gdn_replay_lens: DevicePtr::null(),
        gdn_rmap: DevicePtr::null(),
        out_state_slots: DevicePtr::null(),
    }
}

/// What both parts of a pass share.
struct PassShape {
    max_blocks_per_seq: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
}

impl<'a> Qwen4ExecView<'a> {
    fn part(
        &self,
        step: &TwoPartStep,
        id: TwoPartId,
        whole: &TargetStepPtrs,
        max_q_len: i32,
        max_blocks_per_seq: i32,
    ) -> Part<'a> {
        let (meta, q_start, seq_lens, seq_lens_cb, tok_to_seq, split) = match id {
            TwoPartId::A => (
                &step.plan.part_a,
                step.meta.q_start_a,
                step.meta.seq_lens_a,
                step.seq_lens_cb[0],
                whole.tok_to_seq,
                None,
            ),
            TwoPartId::B => (
                &step.plan.part_b,
                step.meta.q_start_b,
                step.meta.seq_lens_b,
                step.seq_lens_cb[1],
                step.token_to_seq_b,
                step.split_b,
            ),
        };
        let window = RowWindow {
            rows: meta.tok_offset as usize,
            block_table_bytes: meta.seq_offset as usize * max_blocks_per_seq.max(0) as usize * 4,
        };
        Part {
            view: Qwen4ExecView {
                window,
                split,
                ..*self
            },
            ptrs: part_ptrs(
                whole,
                meta.tok_offset,
                meta.seq_offset,
                [seq_lens, seq_lens_cb, tok_to_seq, q_start],
            ),
            num_seqs: meta.num_seqs,
            num_tokens: meta.num_tokens,
            max_q_len: part_max_q_len(max_q_len, meta.max_q_len),
            max_kv_len: meta.max_kv_len,
        }
    }

    fn is_ple_layer(&self, layer: usize) -> bool {
        self.shared
            .ple
            .as_ref()
            .is_some_and(|p| p.layer_idx == layer)
    }

    /// The hidden-state mean of the draft model is read before this layer's mix.
    fn is_hyper_mean_tap(&self, layer: usize) -> bool {
        self.shared.use_hc
            && self
                .shared
                .dflash2
                .as_ref()
                .is_some_and(|df| !df.is_causal && df.target_layer_ids.contains(&layer))
    }

    /// The HyperConnection mix that follows the MLP of `layer`, when it can run right after the
    /// MLP's combine: the PLE layer and a hidden-state mean tap change or read the streams first.
    fn hc_after_mlp(&self, layer: usize) -> Result<Option<&'a HcWeights>> {
        let sh = self.shared;
        let next = layer + 1;
        let (is_ple, is_tap) = (self.is_ple_layer(next), self.is_hyper_mean_tap(next));
        if !mix_follows_mlp(next, sh.layers.len(), is_ple, is_tap) {
            return Ok(None);
        }
        let mix = match sh.layers.get(next) {
            Some(l) => l.attn_hc.as_ref(),
            None => sh.final_hc.as_ref(),
        };
        mix.map(Some)
            .ok_or_else(|| anyhow!("HC model misses the mix after layer {layer}"))
    }

    fn part_tap(&self, layer: usize) -> Option<&'a DeviceBuffer> {
        let df = self.shared.dflash2.as_deref()?;
        let tap = df.target_layer_ids.iter().position(|&id| id == layer)?;
        self.df_aux_taps?.get(tap)
    }

    /// Runs all target layers of a prompt pass: over its two parts when `step` plans them, else at
    /// once. Returns `Ok(false)` when cancelled.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prompt_pass(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        ptrs: &TargetStepPtrs,
        step: Option<&TwoPartStep>,
        dims: GraphCaptureDims,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        match (step, comm) {
            (Some(step), Some(comm)) => self.forward_target_layers_two_part(
                sess,
                comm,
                step,
                ptrs,
                dims.max_q_len,
                dims.max_blocks_per_seq,
                cancel,
                stream,
            ),
            _ => self.forward_target_layers_range_with_ptrs(
                sess,
                comm,
                p2p_ll,
                ptrs,
                0,
                self.shared.layers.len(),
                true,
                true,
                dims.num_seqs,
                dims.num_tokens,
                dims.max_q_len,
                dims.max_kv_len,
                dims.max_blocks_per_seq,
                cancel,
                stream,
            ),
        }
    }

    /// Runs all target layers over the two parts of the pass. Returns `Ok(false)` when cancelled.
    #[allow(clippy::too_many_arguments)]
    fn forward_target_layers_two_part(
        &self,
        sess: &Session,
        comm: &Comm,
        step: &TwoPartStep,
        ptrs: &TargetStepPtrs,
        max_q_len: i32,
        max_blocks_per_seq: i32,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sh = self.shared;
        let sc = self.scratch;
        let num_tokens = step.plan.part_a.num_tokens + step.plan.part_b.num_tokens;
        let shape = PassShape {
            max_blocks_per_seq,
            ws_ptr: DeviceMutPtr::from_buf(&sc.d_workspace),
            ws_bytes: sc.d_workspace.len(),
            stream,
        };
        let parts = [TwoPartId::A, TwoPartId::B]
            .map(|id| self.part(step, id, ptrs, max_q_len, max_blocks_per_seq));

        self.run_target_embedding(Some(comm), ptrs.token_ids, num_tokens, stream)?;

        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);
        let completed = run_two_part_layers(
            comm,
            sh.layers.len(),
            &sc.d_hidden,
            sh.hidden_size,
            step.plan.part_a.num_tokens,
            num_tokens,
            &mut pacer,
            stream,
            None,
            |layer, id| parts[id as usize].attention(sess, comm, layer, &shape),
            |layer, id| parts[id as usize].mlp(sess, layer, &shape),
            |layer, sublayer, id| parts[id as usize].combine(sess, layer, sublayer, &shape),
            // The taps of the draft model are taken in front of each layer's attention.
            |_, _| Ok(()),
        )?;
        if !completed
            && let Some(ple_scratch) = self.ple_scratch
            && ple_scratch.pending_async_wait.replace(false)
        {
            ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
        }
        Ok(completed)
    }
}

impl Part<'_> {
    /// Everything of `layer` up to its attention output, which lands in the part's `d_hidden` rows.
    fn attention(
        &self,
        sess: &Session,
        comm: &Comm,
        layer: usize,
        shape: &PassShape,
    ) -> Result<()> {
        let v = &self.view;
        let sh = v.shared;
        let PassShape {
            max_blocks_per_seq,
            ws_ptr,
            ws_bytes,
            stream,
        } = *shape;
        let n = self.num_tokens;
        let max_q_len = self.max_q_len;
        let is_ple = v.is_ple_layer(layer);
        if is_ple && let (Some(ple), Some(ple_scratch)) = (sh.ple.as_deref(), v.ple_scratch) {
            v.run_ple_layer(
                sess,
                ple,
                ple_scratch,
                self.num_seqs,
                n,
                max_q_len,
                self.ptrs.state_slots,
                self.ptrs.out_state_slots,
                self.ptrs.q_start,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        if let Some(tap) = v.part_tap(layer)
            && v.is_hyper_mean_tap(layer)
        {
            v.capture_dflash2_hyper_mean_tap(Some(comm), tap, false, 0, 0, 0, n, stream)?;
        }
        // Every other mix already ran with the combine in front of it.
        if sh.use_hc && (layer == 0 || is_ple || v.is_hyper_mean_tap(layer)) {
            let hc = sh.layers[layer]
                .attn_hc
                .as_ref()
                .ok_or_else(|| anyhow!("HC layer {layer} missing attn_hc"))?;
            v.hc_mix_fast(sess, hc, n, true, false, false, ws_ptr, ws_bytes, stream)?;
        }
        let input = v.hidden().as_const();
        if sh.use_hc
            && !v.is_hyper_mean_tap(layer)
            && let Some(tap) = v.part_tap(layer)
        {
            ops_mem::memcpy_d2d_async(
                v.hidden_rows(tap),
                input,
                n as usize * sh.hidden_size as usize * 2,
                stream,
            )?;
        }
        match &sh.layers[layer].attn {
            Qwen4AttnBlock::Gdn(gdn) => {
                v.run_gdn_block(
                    sess,
                    gdn,
                    input,
                    v.hidden(),
                    &self.ptrs,
                    self.num_seqs,
                    n,
                    max_q_len,
                    false,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            Qwen4AttnBlock::FullOrQsa(attn) => {
                v.run_qsa_or_full_attn_block(
                    sess,
                    Some(comm),
                    attn,
                    input,
                    v.hidden(),
                    &self.ptrs,
                    self.num_seqs,
                    n,
                    max_q_len,
                    self.max_kv_len,
                    max_blocks_per_seq,
                    1.0f32 / (sh.head_dim as f32).sqrt(),
                    sh.local_q_heads * sh.head_dim,
                    false,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// The MLP of `layer`, its output in the part's `d_hidden` rows.
    fn mlp(&self, sess: &Session, layer: usize, shape: &PassShape) -> Result<()> {
        let v = &self.view;
        let (in_moe_buf, _, _) = v.run_mlp_compute(
            sess,
            None,
            &v.shared.layers[layer].mlp,
            v.hidden().as_const(),
            None,
            None,
            self.num_tokens,
            self.max_q_len,
            shape.ws_ptr,
            shape.ws_bytes,
            shape.stream,
        )?;
        if in_moe_buf {
            ops_mem::memcpy_d2d_async(
                v.hidden(),
                DevicePtr::from_buf(&v.scratch.d_moe_out),
                self.num_tokens as usize * v.shared.hidden_size as usize * 2,
                shape.stream,
            )?;
        }
        Ok(())
    }

    /// What follows the all-reduce of a sublayer: the residual update and the next input.
    fn combine(
        &self,
        sess: &Session,
        layer: usize,
        sublayer: TwoPartSublayer,
        shape: &PassShape,
    ) -> Result<()> {
        let v = &self.view;
        let sh = v.shared;
        let n = self.num_tokens;
        if !sh.use_hc {
            let weight = match sublayer {
                TwoPartSublayer::Attn => sh.layers[layer].post_attention_layernorm,
                TwoPartSublayer::Mlp => sh
                    .layers
                    .get(layer + 1)
                    .map_or(sh.final_norm, |next| next.input_layernorm),
            };
            return ops_hc::fused_add_rms_norm_fp16(
                &OnecatRmsNormDesc {
                    hidden_inout: v.hidden().as_mut_ptr(),
                    residual_inout: v.residual().as_mut_ptr(),
                    weight: weight.as_ptr(),
                    num_tokens: n,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                shape.stream,
            );
        }
        let (next, inject) = match sublayer {
            TwoPartSublayer::Attn => {
                let mlp_hc = sh.layers[layer]
                    .mlp_hc
                    .as_ref()
                    .ok_or_else(|| anyhow!("HC layer {layer} missing mlp_hc"))?;
                (Some(mlp_hc), true)
            }
            // The final mixer has no injection behind it.
            TwoPartSublayer::Mlp => (v.hc_after_mlp(layer)?, layer + 1 < sh.layers.len()),
        };
        let (norm_done, inj_done) = v.run_hc_combine_step(
            v.hyper().as_const(),
            v.hyper(),
            v.hidden().as_const(),
            next,
            n,
            false,
            shape.stream,
        )?;
        if let Some(hc) = next {
            v.hc_mix_fast(
                sess,
                hc,
                n,
                inject,
                norm_done,
                inj_done,
                shape.ws_ptr,
                shape.ws_bytes,
                shape.stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "two_part_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "two_part_card_tests.rs"]
mod card_tests;

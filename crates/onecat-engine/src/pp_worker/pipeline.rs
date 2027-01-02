// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Micro-Batch Pipelining, In-Flight State & Verify Frame Builders.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_models::StepInput;
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};

use crate::engine::sampler::SEED_STEP_MIX;

use super::adaptive_verify::{DSPARK_MAX_CONCURRENCY, PrefetchedVerifyResult};
use super::coordinator::{PpCoordinator, is_dsv41_eos};
use super::radix_sync::{
    StandardReassembled, plan_micro_batches, reassemble_standard_with_logprobs,
};
use super::suffix_draft::DraftOrigin;
use super::wire::{
    PpStepWire, PpWireFrame, STEP_LOOP_OP_FLUSH_B, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK,
    StageStepReply, TAG_STEP, TAG_TOKENS, read_frame, write_frame,
};

pub(super) type VerifyReplyTuple = (u32, Vec<i32>, Vec<i32>, Vec<i32>);

pub(super) struct VerifySeqSpec<'a> {
    pub(super) orig_i: usize,
    pub(super) slot: i32,
    pub(super) pos: i32,
    pub(super) tok: i32,
    pub(super) seed: u64,
    pub(super) known_blocks: &'a [i32],
}

/// Returns `true` if sequence `idx` has either an active single-step bitmask or a deferred/latent
/// `TokenMaskProvider` (such as `LlGuidanceConstraint` during `<think>`, `ThinkingBudgetMask`, or
/// `SingleToolStopMask`) that must be evaluated per token and never skipped by DSpark5 verify.
#[inline]
pub(super) fn seq_is_masked(step: &PpStepWire, has_mask_provider: &[bool], i: usize) -> bool {
    has_mask_provider.get(i).copied().unwrap_or(false)
        || step.token_mask_bitmasks.get(i).is_some_and(Option::is_some)
}

#[inline]
pub(super) fn seq_requests_logprobs(step: &PpStepWire, idx: usize) -> bool {
    step.want_logprobs.get(idx).copied().unwrap_or(false)
        || step.top_logprobs.get(idx).copied().unwrap_or(0) > 0
}

/// Advances a derived per-sequence seed (`req_base_seed ^ (s * SEED_STEP_MIX)`) by `acc_cnt`
/// accepted tokens without double-XORing `req_base_seed`, matching
/// `derive_seq_seed(req_base_seed, s + acc_cnt)` identically.
#[inline]
pub(super) fn advance_prelaunch_seed(cur_seed: u64, req_base_seed: u64, acc_cnt: usize) -> u64 {
    let cur_off = cur_seed ^ req_base_seed;
    req_base_seed ^ cur_off.wrapping_add((acc_cnt as u64).wrapping_mul(SEED_STEP_MIX))
}

impl PpCoordinator {
    pub(super) fn build_decode_subset_step(
        &self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> PpStepWire {
        let n = indices.len();
        let src_stride = base.input.max_blocks_per_seq as usize;
        let mut token_ids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut block_table = Vec::with_capacity(n * src_stride);
        let mut seq_lens = Vec::with_capacity(n);
        let mut query_start_loc = Vec::with_capacity(n + 1);
        let mut state_slots = Vec::with_capacity(n);
        let mut logit_token_indices = Vec::with_capacity(n);
        let has_rope_deltas = !base.input.rope_pos_deltas.is_empty();
        let mut rope_pos_deltas = if has_rope_deltas {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let has_masks = base.has_token_masks();
        let has_lp = base.requests_logprobs();
        let mut logit_bias = Vec::new();
        let mut token_mask_bitmasks = Vec::new();
        let mut want_logprobs = Vec::new();
        let mut top_logprobs = Vec::new();
        let has_engram_seeds = !base.input.engram_prefix_seeds.is_empty();
        let mut engram_prefix_seeds = if has_engram_seeds {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut penalty_history_seeds = Vec::new();
        let pure_greedy = base.is_pure_greedy();
        let mut max_kv_len = 0i32;

        for (k, &orig) in indices.iter().enumerate() {
            token_ids.push(base.input.token_ids[orig]);
            positions.push(base.input.positions[orig]);
            let sl = base.input.seq_lens[orig];
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push(k as i32);
            logit_token_indices.push(k as i32);
            let slot = base.input.state_slots[orig];
            state_slots.push(slot);
            if has_engram_seeds {
                engram_prefix_seeds.push(
                    base.input
                        .engram_prefix_seeds
                        .get(orig)
                        .copied()
                        .unwrap_or([-1; 3]),
                );
            }
            if let Some(seed_entry) = base
                .penalty_history_seeds
                .iter()
                .find(|(seeded_slot, _)| *seeded_slot == slot)
            {
                penalty_history_seeds.push(seed_entry.clone());
            }
            if has_rope_deltas {
                rope_pos_deltas.push(base.input.rope_pos_deltas.get(orig).copied().unwrap_or(0));
            }
            block_table.extend_from_slice(
                &base.input.block_table[orig * src_stride..(orig + 1) * src_stride],
            );
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig).copied().unwrap_or(0.0));
                repetition_penalties
                    .push(base.repetition_penalties.get(orig).copied().unwrap_or(1.0));
                presence_penalties.push(base.presence_penalties.get(orig).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig).cloned().unwrap_or_default());
            }
            if has_masks {
                token_mask_bitmasks.push(base.token_mask_bitmasks.get(orig).cloned().flatten());
            }
            if has_lp {
                want_logprobs.push(base.want_logprobs.get(orig).copied().unwrap_or(false));
                top_logprobs.push(base.top_logprobs.get(orig).copied().unwrap_or(0));
            }
        }
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        if !token_mask_bitmasks.iter().any(Option::is_some) {
            token_mask_bitmasks.clear();
        }
        if !want_logprobs.iter().any(|&w| w) && !top_logprobs.iter().any(|&k| k > 0) {
            want_logprobs.clear();
            top_logprobs.clear();
        }
        query_start_loc.push(n as i32);
        let graph_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_buckets.iter().copied().find(|&cap| cap >= n)
        } else {
            None
        };
        let sub_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };
        PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: base.input.max_blocks_per_seq,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: if include_resets {
                    base.input.reset_state_slots.clone()
                } else {
                    Vec::new()
                },
                logit_token_indices,
                num_seqs: n as i32,
                num_tokens: n as i32,
                max_q_len: 1,
                max_kv_len,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds,
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas,
            },
            graph_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            logit_bias,
            token_mask_bitmasks,
            want_logprobs,
            top_logprobs,
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds,
            all_greedy: sub_all_greedy,
            seeds: indices.iter().map(|&i| base.seeds[i]).collect(),
            step_offset: base.step_offset,
        }
    }

    /// Runs concurrent decode requests (`C >= 4`, `pp_size > 1`) as
    /// `num_mb = C.min(pp_size.min(4))` balanced pipelined micro-batches across all PP
    /// stages simultaneously, reassembling sampled tokens in strict original sequence order.
    pub(super) fn run_pipelined_standard_decode(
        &mut self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> Result<StandardReassembled> {
        let local_indices: Vec<usize> = (0..indices.len()).collect();
        let slices = plan_micro_batches(&local_indices, self.pp_size);
        let actual_mbs = slices.len();

        // Pipeline: launch micro-batch m+1 on Stage 0 right after sending micro-batch m to Stage 1.
        for slice in &slices {
            let mb_idx = slice.micro_batch_id as usize;
            let orig_subset: Vec<usize> = slice
                .seq_indices
                .iter()
                .map(|&local_i| indices[local_i])
                .collect();
            let sub =
                self.build_decode_subset_step(base, &orig_subset, include_resets && mb_idx == 0);
            let frame = self.next_frame(sub, STEP_MODE_STANDARD, slice.micro_batch_id);
            let payload = self.encode_frame_for_peers(&frame);
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending pipelined micro-batch {mb_idx}/{actual_mbs} to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
        }

        // Collect tagged replies from final PP stage and reassemble in strict original seq order.
        let mut replies = Vec::with_capacity(actual_mbs);
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        for mb_idx in 0..actual_mbs {
            let (tag, reply) = read_frame(last_sock).with_context(|| {
                format!("failed reading pipelined TAG_TOKENS for micro-batch {mb_idx}")
            })?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            let (reply_mb_id, decoded) = StageStepReply::decode_tagged(&reply)?;
            match decoded {
                StageStepReply::Standard { tokens, logprobs } => {
                    replies.push((reply_mb_id, tokens, logprobs));
                }
                other => bail!("unexpected reply variant {other:?} in pipelined standard decode"),
            }
        }
        reassemble_standard_with_logprobs(indices.len(), &slices, &replies)
    }

    /// Flushes a single stashed Loop-PP4 Pass-B micro-batch on Stages 1..3 (Stage 0 is a no-op).
    pub(super) fn flush_loop_pending_b(&mut self) -> Result<()> {
        if !self.loop_b_pending {
            return Ok(());
        }
        self.loop_b_pending = false;
        let frame = Arc::new(PpWireFrame {
            step: PpStepWire::empty_flush(),
            mode: STEP_MODE_VERIFY6_DSPARK | STEP_LOOP_OP_FLUSH_B,
            micro_batch_id: 0,
            commit_slots: Vec::new(),
            commit_accept_idx: Vec::new(),
            kv_copy_src: Vec::new(),
            kv_copy_dst: Vec::new(),
            prefix_deltas: Vec::new(),
        });
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            write_frame(sock, TAG_STEP, &payload)
                .with_context(|| format!("failed sending FLUSH_B to PP stage {}", idx + 1))?;
        }
        Ok(())
    }

    pub(super) fn send_and_run_stage0(&mut self, frame: Arc<PpWireFrame>) -> Result<()> {
        let _ = self.stage0_pool.submit_local_step(Arc::clone(&frame))?;
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            if let Err(e) = write_frame(sock, TAG_STEP, &payload) {
                let _ = self.stage0_pool.collect_local_step();
                return Err(e)
                    .with_context(|| format!("failed sending TAG_STEP to PP stage {}", idx + 1));
            }
        }
        let _ = self.stage0_pool.collect_local_step()?;
        Ok(())
    }

    pub(super) fn read_mixed_standard(&mut self, count: usize) -> Result<StageStepReply> {
        let sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("missing final PP stage"))?;
        let (tag, data) = read_frame(sock).context("reading mixed decode reply")?;
        if tag != TAG_TOKENS {
            bail!("expected mixed decode tokens, got tag {tag}");
        }
        let (id, reply) = StageStepReply::decode_tagged(&data)?;
        if id != 0
            || !matches!(&reply, StageStepReply::Standard { tokens, .. } if tokens.len() == count)
        {
            bail!("unexpected mixed decode reply id or token count");
        }
        Ok(reply)
    }

    pub(super) fn read_verify_reply(&mut self) -> Result<VerifyReplyTuple> {
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        let (tag, reply) = read_frame(last_sock)
            .context("failed reading DSpark5 verify reply from final stage")?;
        if tag != TAG_TOKENS {
            bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
        }
        let (mb_id, decoded) = StageStepReply::decode_tagged(&reply)?;
        match decoded {
            StageStepReply::Verify6Dspark {
                accepted_counts,
                accepted_tokens,
                new_drafts,
                ..
            } => Ok((mb_id, accepted_counts, accepted_tokens, new_drafts)),
            other => bail!("unexpected reply {other:?} for DSpark5 verify step"),
        }
    }

    /// Observes a completed verify round for `slot`, appends its accepted tokens to the
    /// Stage-0 suffix index, and refines the next DSpark5 draft when hybrid suffix hits.
    pub(super) fn finalize_verify_seq_drafts(
        &mut self,
        slot: i32,
        anchor_pos: i32,
        verify_k: usize,
        acc_slice: &[i32],
        raw_drafts: Option<[i32; DSPARK_BLOCK_SIZE]>,
    ) -> Option<([i32; DSPARK_BLOCK_SIZE], DraftOrigin)> {
        let used_origin = if slot >= 0 && (slot as usize) < self.spec_slots.len() {
            std::mem::take(&mut self.spec_slots[slot as usize].in_flight_draft_origin)
        } else {
            DraftOrigin::DsparkOnly
        };
        let proposed = verify_k.saturating_sub(1);
        let accepted = acc_slice.len().saturating_sub(1).min(proposed);
        self.suffix_drafter
            .observe_round(slot, used_origin, proposed, accepted);
        if slot >= 0 && anchor_pos >= 0 {
            self.suffix_drafter
                .append_at(slot, (anchor_pos as usize) + 1, acc_slice);
        }
        raw_drafts.map(|mut d| {
            let origin = self.suffix_drafter.refine_draft(slot, &mut d);
            (d, origin)
        })
    }

    pub(super) fn drain_in_flight(&mut self) -> Result<()> {
        while let Some(mb) = self.in_flight.pop_front() {
            if self.loop_b_pending && self.in_flight.is_empty() {
                self.flush_loop_pending_b()?;
            }
            let (reply_mb_id, accepted_counts, accepted_tokens, new_drafts) =
                self.read_verify_reply()?;
            if reply_mb_id != mb.micro_batch_id {
                bail!(
                    "in-flight verify micro_batch_id mismatch: expected {}, got {reply_mb_id}",
                    mb.micro_batch_id
                );
            }
            let vb = mb.seqs.len();
            let verify_k = mb.verify_k.clamp(1, DSPARK_VERIFY_K);
            let mut tok_off = 0usize;
            for (s_idx, seq) in mb.seqs.iter().enumerate() {
                let acc_cnt = (accepted_counts[s_idx] as usize).clamp(1, verify_k);
                let acc_slice = &accepted_tokens[tok_off..tok_off + acc_cnt];
                tok_off += acc_cnt;

                let raw_drafts = if new_drafts.len() == vb * DSPARK_BLOCK_SIZE {
                    let mut d = [0i32; DSPARK_BLOCK_SIZE];
                    d.copy_from_slice(
                        &new_drafts[s_idx * DSPARK_BLOCK_SIZE..(s_idx + 1) * DSPARK_BLOCK_SIZE],
                    );
                    Some(d)
                } else {
                    None
                };
                let refined = self
                    .finalize_verify_seq_drafts(seq.slot, seq.pos, verify_k, acc_slice, raw_drafts);
                let (drafts_arr, draft_origin) = match refined {
                    Some((d, origin)) => (Some(d), origin),
                    None => (None, DraftOrigin::DsparkOnly),
                };

                if seq.slot >= 0 && (seq.slot as usize) < self.spec_slots.len() {
                    let st = &mut self.spec_slots[seq.slot as usize];
                    st.prune_unreached((seq.pos as usize) + acc_cnt - 1, self.block_size);
                    st.pending_drafts = None;
                    st.pending_draft_origin = DraftOrigin::DsparkOnly;
                    st.prefetched_result = Some(PrefetchedVerifyResult {
                        expected_pos: seq.pos,
                        expected_tok: seq.tok,
                        expected_seed: seq.seed,
                        accepted_tokens: acc_slice.to_vec(),
                        new_drafts: drafts_arr,
                        new_draft_origin: draft_origin,
                        verify_len: verify_k,
                    });
                }
                self.maintenance
                    .queue_commit(seq.slot, (acc_cnt - 1) as i32);
            }
        }
        Ok(())
    }

    pub(super) fn in_flight_matches_step(
        &self,
        step: &PpStepWire,
        has_mask_provider: &[bool],
    ) -> bool {
        let b = step.input.num_seqs as usize;
        if !self.dspark_enabled
            || !step.input.is_pure_decode
            || b > DSPARK_MAX_CONCURRENCY
            || !step.input.reset_state_slots.is_empty()
        {
            return false;
        }
        let pure_greedy = step.is_pure_greedy();
        for mb in &self.in_flight {
            for seq in &mb.seqs {
                let matched = (0..b).any(|i| {
                    step.input.state_slots[i] == seq.slot
                        && step.input.positions[i] == seq.pos
                        && step.input.token_ids[i] == seq.tok
                        && (pure_greedy || step.seeds.get(i).copied() == Some(seq.seed))
                        && !seq_is_masked(step, has_mask_provider, i)
                        && !seq_requests_logprobs(step, i)
                });
                if !matched {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn known_blocks_for_seq<'a>(
        &self,
        step: &'a PpStepWire,
        orig_i: usize,
    ) -> &'a [i32] {
        let src_stride = step.input.max_blocks_per_seq as usize;
        let alloc_blks = (step.input.seq_lens[orig_i].max(0) as usize).div_ceil(self.block_size);
        let valid_blks = alloc_blks.min(src_stride);
        &step.input.block_table[orig_i * src_stride..orig_i * src_stride + valid_blks]
    }

    pub(super) fn can_prelaunch_seq(
        &self,
        slot: i32,
        next_pos: i32,
        verify_k: usize,
        acc_slice: &[i32],
        known_blocks: &[i32],
    ) -> bool {
        if slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return false;
        }
        if acc_slice.iter().any(|&t| is_dsv41_eos(t)) {
            return false;
        }
        let draft_k = verify_k.clamp(1, DSPARK_VERIFY_K).saturating_sub(1);
        if next_pos + (draft_k as i32) >= self.graph_max_kv_len {
            return false;
        }
        let st = &self.spec_slots[slot as usize];
        if st.pending_drafts.is_none() {
            return false;
        }
        st.can_prelaunch_blocks(
            next_pos as usize,
            draft_k,
            self.block_size,
            self.staging_per_slot,
            known_blocks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_verify_from_specs(
        &mut self,
        base: &PpStepWire,
        specs: &[VerifySeqSpec<'_>],
        verify_k: usize,
        reset_state_slots: Vec<i32>,
        step_offset: u64,
        is_prelaunch: bool,
    ) -> Result<PpStepWire> {
        let vb = specs.len();
        let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
        let draft_k = vk - 1;
        let total_toks = vb * vk;
        let pure_greedy = base.is_pure_greedy();
        let mut verify_stride = 1usize;
        for spec in specs {
            let end_lblk = ((spec.pos as usize) + draft_k) / self.block_size;
            verify_stride = verify_stride.max(spec.known_blocks.len()).max(end_lblk + 1);
        }

        let mut token_ids = Vec::with_capacity(total_toks);
        let mut positions = Vec::with_capacity(total_toks);
        let mut block_table = vec![-1i32; vb * verify_stride];
        let mut seq_lens = Vec::with_capacity(vb);
        let mut query_start_loc = Vec::with_capacity(vb + 1);
        let mut state_slots = Vec::with_capacity(vb);
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let mut logit_bias = Vec::new();
        let has_engram_seeds = !is_prelaunch && !base.input.engram_prefix_seeds.is_empty();
        let mut engram_prefix_seeds = if has_engram_seeds {
            Vec::with_capacity(vb)
        } else {
            Vec::new()
        };
        let mut penalty_history_seeds = Vec::new();
        let mut max_kv_len = 0i32;

        for (s_idx, spec) in specs.iter().enumerate() {
            let orig_i = spec.orig_i;
            let slot = spec.slot;
            let pos = spec.pos;
            let tok = spec.tok;
            let known_blocks = spec.known_blocks;
            let st = &mut self.spec_slots[slot as usize];
            let (_, _, drafts) = st.pending_drafts.take().ok_or_else(|| {
                anyhow::anyhow!("missing pending_drafts for PP verify spec slot {slot}")
            })?;
            st.in_flight_draft_origin = std::mem::take(&mut st.pending_draft_origin);
            token_ids.push(tok);
            positions.push(pos);
            for (j, &draft) in drafts.iter().enumerate().take(draft_k) {
                token_ids.push(draft);
                positions.push(pos + (j as i32) + 1);
            }
            let sl = pos + (vk as i32);
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push((s_idx * vk) as i32);
            state_slots.push(slot);
            if has_engram_seeds {
                engram_prefix_seeds.push(
                    base.input
                        .engram_prefix_seeds
                        .get(orig_i)
                        .copied()
                        .unwrap_or([-1; 3]),
                );
            }
            if !is_prelaunch
                && let Some(seed_entry) = base
                    .penalty_history_seeds
                    .iter()
                    .find(|(seeded_slot, _)| *seeded_slot == slot)
            {
                penalty_history_seeds.push(seed_entry.clone());
            }
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig_i).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig_i).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig_i).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig_i).copied().unwrap_or(0.0));
                repetition_penalties.push(
                    base.repetition_penalties
                        .get(orig_i)
                        .copied()
                        .unwrap_or(1.0),
                );
                presence_penalties
                    .push(base.presence_penalties.get(orig_i).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig_i).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig_i).cloned().unwrap_or_default());
            }

            let dst_row = &mut block_table[s_idx * verify_stride..(s_idx + 1) * verify_stride];
            dst_row[..known_blocks.len()].copy_from_slice(known_blocks);

            // Map every logical block touched by `[pos .. pos + draft_k]` to its real block,
            // an already-live staging block, or a freshly allocated staging block from the ring.
            let start_lblk = (pos as usize) / self.block_size;
            let end_lblk = ((pos as usize) + draft_k) / self.block_size;
            for lblk in start_lblk..=end_lblk {
                let st = &mut self.spec_slots[slot as usize];
                if let Some(sblk) = st.staged_block_for(lblk) {
                    dst_row[lblk] = sblk;
                    continue;
                }
                if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                    dst_row[lblk] = known_blocks[lblk];
                } else {
                    let sblk = st
                        .allocate_staging_block(
                            self.staging_base,
                            slot,
                            self.staging_per_slot,
                            lblk,
                            self.dcp_size,
                        )
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "exhausted {} staging blocks for PP verify slot {slot} at lblk {lblk}",
                                self.staging_per_slot
                            )
                        })?;
                    dst_row[lblk] = sblk;
                }
            }
        }
        query_start_loc.push(total_toks as i32);

        let verify_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_verify_shapes
                .iter()
                .filter(|&&(_, cap_vk)| cap_vk == vk)
                .map(|&(cap_vb, _)| cap_vb)
                .filter(|&cap_vb| cap_vb >= vb)
                .min()
        } else {
            None
        };
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        let verify_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };

        Ok(PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: verify_stride as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots,
                logit_token_indices: Vec::new(),
                num_seqs: vb as i32,
                num_tokens: total_toks as i32,
                max_q_len: vk as i32,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds,
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: verify_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            logit_bias,
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds,
            all_greedy: verify_all_greedy,
            seeds: specs.iter().map(|s| s.seed).collect(),
            step_offset,
        })
    }
}

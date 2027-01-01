// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Continuous Cross-Chunk PP4 Prefill Pipelining (Single & Multi-Request).

use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_models::PP_ASYNC_MAX_TOKENS;
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;
use onecat_models::{StepInput, VisionStepInput};

use crate::request::TokenLogprobInfo;

use super::coordinator::PpCoordinator;
use super::stage_step_pack::seq_produces_output;
use super::wire::{
    PpStepWire, STEP_LOOP_OP_INTERLEAVE, STEP_LOOP_OP_PASS_A_ONLY, STEP_MODE_PREFILL_DSPARK,
    STEP_MODE_PREFILL_DSPARK_CTX_ONLY, STEP_MODE_STANDARD, StageStepReply, TAG_STEP, TAG_TOKENS,
    read_frame, write_frame,
};

pub(super) struct PrefillSubChunk {
    pub(super) seq_idx: usize,
    pub(super) range: std::ops::Range<usize>,
    pub(super) is_seq_first: bool,
    pub(super) is_seq_last: bool,
    pub(super) emits_output: bool,
}

/// Returns whether `PpCoordinator` should use Loop-PP4 Pass-A/Pass-B interleaving for prefill.
#[inline]
pub(super) fn prefill_interleave_enabled(uses_looped_pp: bool, pp_size: usize) -> bool {
    uses_looped_pp && pp_size == 4
}

/// Computes the maximum number of pipelined prefill frames kept in flight simultaneously.
/// Looped PP4 interleaving stashes 1 frame on Stages 1..3 before emitting its reply, so
/// `pp_size + 2` keeps Stage 0 fed without backpressure stalls and always guarantees `>= 1`
/// emitted reply is ready before any backpressure drain.
#[inline]
pub(super) fn prefill_max_in_flight(uses_looped_pp: bool, pp_size: usize) -> usize {
    if prefill_interleave_enabled(uses_looped_pp, pp_size) {
        pp_size + 2
    } else {
        (pp_size + 1).max(2)
    }
}

/// Returns whether an incoming prefill step resets or restores a state slot currently in flight
/// (requiring a drain + `STEP_LOOP_OP_FLUSH_B` so `Pass A` never clobbers a stashed frame's
/// `win_ring_fp16` slot).
#[inline]
pub(super) fn prefill_step_conflicts_with_in_flight(
    step: &PpStepWire,
    in_flight_slots: &[i32],
) -> bool {
    if in_flight_slots.is_empty() {
        return false;
    }
    step.input
        .reset_state_slots
        .iter()
        .any(|s| in_flight_slots.contains(s))
        || step
            .restore_state_copies
            .iter()
            .any(|&(_, dst)| in_flight_slots.contains(&dst))
}

/// Resolves the wire `mode` byte for one prefill frame (combining `base_mode` with
/// `STEP_LOOP_OP_{BOTH,PASS_A_ONLY,INTERLEAVE}`) and updates `loop_b_pending` in lockstep.
#[inline]
pub(super) fn next_prefill_frame_mode(
    base_mode: u8,
    interleave: bool,
    chunk_tokens: usize,
    has_more_frames: bool,
    loop_b_pending: &mut bool,
) -> u8 {
    let can_async = chunk_tokens > 0 && chunk_tokens <= PP_ASYNC_MAX_TOKENS;
    if !interleave || !can_async {
        return base_mode;
    }
    if *loop_b_pending {
        base_mode | STEP_LOOP_OP_INTERLEAVE
    } else if has_more_frames {
        *loop_b_pending = true;
        base_mode | STEP_LOOP_OP_PASS_A_ONLY
    } else {
        base_mode
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillSplitPolicy {
    /// Keep each sequence intact (only slicing at `max_chunk` when `seq_len > max_chunk`).
    Whole,
    /// Balanced `512..=1024`-token micro-chunks (Looped PP4 prime/drain + non-looped standalone).
    Balanced,
}

/// Returns whether a single-sequence prefill step (`>= 2048` tokens) splits into balanced
/// `512..=1024`-token micro-chunks (non-looped standalone outputs; looped PP4 cold prime ramps
/// and large final-chunk tail drains).
#[inline]
pub(super) fn prefill_should_split_balanced(
    interleave: bool,
    num_seqs: usize,
    total_tokens: usize,
    is_output_step: bool,
    in_flight_prefill_replies: usize,
    loop_b_pending: bool,
) -> bool {
    if num_seqs != 1 || total_tokens < 2048 {
        return false;
    }
    if interleave {
        let cold_prime_ramp = in_flight_prefill_replies == 0 && !loop_b_pending;
        cold_prime_ramp || is_output_step
    } else {
        is_output_step && in_flight_prefill_replies == 0
    }
}

/// Resolves the causal prefill sub-chunk split policy:
/// - Single-stage (`pp_size < 2`), multi-seq, or short (`< 2048`) steps stay `Whole`.
/// - Looped PP4 (`interleave`): preserves exact `Balanced` / `Whole` behavior.
/// - Non-looped PP (`!interleave`): standalone output (`in_flight == 0`, `>= 2048`, e.g. 4K) ->
///   `Balanced`; multi-chunk streams (`!is_output_step` or `in_flight > 0`) stay `Whole` so
///   first/last `<= 4096` chunks avoid extra Flow-Shop weight-read intercepts (`+2*a` per split).
#[inline]
pub(super) fn prefill_split_policy(
    interleave: bool,
    pp_size: usize,
    num_seqs: usize,
    total_tokens: usize,
    is_output_step: bool,
    in_flight_prefill_replies: usize,
    loop_b_pending: bool,
) -> PrefillSplitPolicy {
    if pp_size >= 2
        && prefill_should_split_balanced(
            interleave,
            num_seqs,
            total_tokens,
            is_output_step,
            in_flight_prefill_replies,
            loop_b_pending,
        )
    {
        PrefillSplitPolicy::Balanced
    } else {
        PrefillSplitPolicy::Whole
    }
}

/// Plans causal per-sequence prefill sub-chunks (`Whole` or `Balanced`, test convenience wrapper).
#[cfg(test)]
pub(super) fn plan_prefill_sub_chunks(
    query_start_loc: &[i32],
    is_output_step: bool,
    split_balanced_single: bool,
    pp_size: usize,
    max_chunk: usize,
) -> Vec<PrefillSubChunk> {
    let p = if split_balanced_single {
        PrefillSplitPolicy::Balanced
    } else {
        PrefillSplitPolicy::Whole
    };
    plan_prefill_sub_chunks_with_policy(query_start_loc, is_output_step, p, pp_size, max_chunk)
}

/// Plans causal per-sequence prefill sub-chunks according to `PrefillSplitPolicy`.
pub(super) fn plan_prefill_sub_chunks_with_policy(
    query_start_loc: &[i32],
    is_output_step: bool,
    policy: PrefillSplitPolicy,
    pp_size: usize,
    max_chunk: usize,
) -> Vec<PrefillSubChunk> {
    let push_chunks = |sizes: &mut Vec<usize>, mut rem: usize, step: usize| {
        while rem > 0 {
            let take = rem.min(step);
            sizes.push(take);
            rem -= take;
        }
    };
    let num_seqs = query_start_loc.len().saturating_sub(1);
    let mut plan: Vec<PrefillSubChunk> = Vec::new();
    for s_idx in 0..num_seqs {
        let seq_start = query_start_loc[s_idx] as usize;
        let seq_end = query_start_loc[s_idx + 1] as usize;
        let seq_len = seq_end.saturating_sub(seq_start);
        if seq_len == 0 {
            continue;
        }
        let mut sizes: Vec<usize> = Vec::with_capacity(4);
        match policy {
            PrefillSplitPolicy::Balanced => {
                let nc = pp_size.min(seq_len / 512).max(2);
                let step = seq_len.div_ceil(nc).min(1024);
                push_chunks(&mut sizes, seq_len, step);
            }
            PrefillSplitPolicy::Whole => push_chunks(&mut sizes, seq_len, max_chunk),
        }
        let mut pos = seq_start;
        for (idx, &sz) in sizes.iter().enumerate() {
            let end = (pos + sz).min(seq_end);
            let last = idx + 1 == sizes.len() || end == seq_end;
            plan.push(PrefillSubChunk {
                seq_idx: s_idx,
                range: pos..end,
                is_seq_first: idx == 0,
                is_seq_last: last,
                emits_output: last && is_output_step,
            });
            pos = end;
        }
    }
    plan
}

impl PpCoordinator {
    /// Drains all outstanding intermediate `STEP_MODE_PREFILL_DSPARK_CTX_ONLY` replies from
    /// the final PP stage so TCP framing, KV slots, and GPU streams stay 100% synchronized
    /// across prefill -> decode / reset / slot-release / shutdown transitions.
    pub(super) fn drain_in_flight_prefill(&mut self) -> Result<()> {
        if self.in_flight_prefill_replies == 0 {
            self.in_flight_prefill_slots.clear();
            return Ok(());
        }
        // Flush any stashed Loop-PP4 Pass-B prefill frame BEFORE reading replies so Stage 3 emits
        // the final stashed TAG_TOKENS frame (only when `in_flight_prefill_replies > 0` so
        // continuous interleaved decode's `loop_b_pending` is never touched).
        if self.loop_b_pending {
            self.flush_loop_pending_b()?;
        }
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        while self.in_flight_prefill_replies > 0 {
            let (tag, reply) = read_frame(last_sock)
                .context("failed draining in-flight pipelined prefill reply")?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS draining prefill reply, got tag {tag}");
            }
            let _ = StageStepReply::decode(&reply)?;
            self.in_flight_prefill_replies -= 1;
        }
        self.in_flight_prefill_slots.clear();
        Ok(())
    }

    /// Streams single- or multi-request prefill steps as `<= PP_ASYNC_MAX_TOKENS` (4096-tok)
    /// contiguous causal micro-chunks across all PP stages simultaneously:
    /// - Steady-state `<= 4096`-tok multi-chunk or multi-request steps stay intact (amortizing
    ///   384-expert MXFP4 MoE weight reads 4x and hitting `BM=64` TensorCore tiles!), keeping up
    ///   to `max_in_flight` frames continuously in flight with ZERO inter-chunk fill/drain bubble.
    /// - Single-sequence cold-start prime ramps (looped PP4 first `>= 2048`-tok chunk, output or
    ///   non-output), standalone short prompts (`is_output_step`, `in_flight == 0`), and looped
    ///   PP4 large final-chunk tail drains (`is_output_step`, `>= 2048` tok, even with prior
    ///   in-flight chunks) split into balanced `512..=1024`-tok sub-chunks to eliminate PP fill
    ///   and drain bubbles while keeping `STEP_LOOP_OP_INTERLEAVE` continuously active.
    /// - Output-producing chunks drain all in-flight replies and reassemble exact per-sequence
    ///   tokens, DSpark drafts, and logprobs.
    pub(super) fn run_pipelined_prefill(
        &mut self,
        step: &PpStepWire,
        use_dspark: bool,
    ) -> Result<StageStepReply> {
        let num_seqs = step.input.num_seqs as usize;
        let total_tokens = step.input.num_tokens as usize;
        let is_output_step = step.input.logit_token_indices.iter().any(|&idx| idx >= 0);
        let max_chunk = PP_ASYNC_MAX_TOKENS.max(256);
        let interleave = prefill_interleave_enabled(self.uses_looped_pp, self.pp_size);
        let max_in_flight = prefill_max_in_flight(self.uses_looped_pp, self.pp_size);

        // Fast path: stream an entire `<= max_chunk` (up to 4096-tok) step intact without
        // fragmenting multi-seq batches or steady-state 4096-tok chunks into 1024-tok pieces
        // (4x fewer 384-expert MoE weight reads + BM=64 TensorCore prefill + full async IB).
        let split_policy = prefill_split_policy(
            interleave,
            self.pp_size,
            num_seqs,
            total_tokens,
            is_output_step,
            self.in_flight_prefill_replies,
            self.loop_b_pending,
        );
        let can_stream_whole = total_tokens <= max_chunk
            && split_policy == PrefillSplitPolicy::Whole
            && (!is_output_step || step.input.logit_token_indices.len() == num_seqs);
        if can_stream_whole {
            if self.loop_b_pending && (total_tokens == 0 || total_tokens > PP_ASYNC_MAX_TOKENS) {
                self.drain_in_flight_prefill()?;
            }
            while self.in_flight_prefill_replies >= max_in_flight {
                let last_sock = self
                    .peer_streams
                    .last_mut()
                    .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
                let (tag, reply) =
                    read_frame(last_sock).context("failed reading pipelined prefill TAG_TOKENS")?;
                if tag != TAG_TOKENS {
                    bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
                }
                let _ = StageStepReply::decode(&reply)?;
                self.in_flight_prefill_replies -= 1;
            }
            let base_mode = if !is_output_step {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            } else if use_dspark {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_STANDARD
            };
            let mode = next_prefill_frame_mode(
                base_mode,
                interleave,
                total_tokens,
                !is_output_step,
                &mut self.loop_b_pending,
            );
            let frame = self.next_frame(step.clone(), mode, 0);
            let payload = self.encode_frame_for_peers(&frame);
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending streamed prefill chunk to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
            if !is_output_step {
                self.in_flight_prefill_replies += 1;
                for &slot in &step.input.state_slots {
                    if !self.in_flight_prefill_slots.contains(&slot) {
                        self.in_flight_prefill_slots.push(slot);
                    }
                }
                return Ok(StageStepReply::Standard {
                    tokens: vec![0i32; num_seqs],
                    logprobs: Vec::new(),
                });
            }
            if self.loop_b_pending {
                self.flush_loop_pending_b()?;
            }
            self.drain_in_flight_prefill()?;
            let last_sock = self
                .peer_streams
                .last_mut()
                .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
            let (tag, reply) = read_frame(last_sock)
                .context("failed reading final streamed prefill TAG_TOKENS")?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            return StageStepReply::decode(&reply);
        }

        let mut plan = plan_prefill_sub_chunks_with_policy(
            &step.input.query_start_loc,
            is_output_step,
            split_policy,
            self.pp_size,
            max_chunk,
        );
        if is_output_step {
            for item in &mut plan {
                if item.emits_output && !seq_produces_output(step, item.seq_idx) {
                    item.emits_output = false;
                }
            }
        }

        // Seed `pending` with any already-in-flight CTX_ONLY replies so continuation steps
        // (e.g., looped PP4 large final-chunk tail drains with `loop_b_pending == true`) keep
        // `STEP_LOOP_OP_INTERLEAVE` active with zero premature drain bubble and exact FIFO order.
        let mut pending: VecDeque<Option<usize>> =
            VecDeque::with_capacity(self.in_flight_prefill_replies + max_in_flight);
        for _ in 0..self.in_flight_prefill_replies {
            pending.push_back(None);
        }
        self.in_flight_prefill_replies = 0;

        let mut out_tokens = vec![0i32; num_seqs];
        let mut out_drafts = if use_dspark && is_output_step {
            vec![0i32; num_seqs * DSPARK_BLOCK_SIZE]
        } else {
            Vec::new()
        };
        let mut out_logprobs: Vec<Option<TokenLogprobInfo>> = Vec::new();
        let mut has_any_drafts = false;

        let consume_one_reply = |peer_streams: &mut [std::net::TcpStream],
                                 pending: &mut VecDeque<Option<usize>>,
                                 out_tokens: &mut [i32],
                                 out_drafts: &mut [i32],
                                 out_logprobs: &mut Vec<Option<TokenLogprobInfo>>,
                                 has_any_drafts: &mut bool|
         -> Result<()> {
            let expected = pending
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("prefill reply queue underflow"))?;
            let last_sock = peer_streams
                .last_mut()
                .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
            let (tag, reply) =
                read_frame(last_sock).context("failed reading pipelined prefill TAG_TOKENS")?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            let decoded = StageStepReply::decode(&reply)?;
            if let Some(si) = expected {
                let (tokens, drafts, logprobs) = match decoded {
                    StageStepReply::Standard { tokens, logprobs } => (tokens, Vec::new(), logprobs),
                    StageStepReply::PrefillDspark {
                        tokens,
                        drafts,
                        logprobs,
                    } => (tokens, drafts, logprobs),
                    other => bail!("unexpected reply {other:?} for pipelined prefill output"),
                };
                if let Some(&tok) = tokens.first() {
                    out_tokens[si] = tok;
                }
                if drafts.len() == DSPARK_BLOCK_SIZE
                    && (si + 1) * DSPARK_BLOCK_SIZE <= out_drafts.len()
                {
                    out_drafts[si * DSPARK_BLOCK_SIZE..(si + 1) * DSPARK_BLOCK_SIZE]
                        .copy_from_slice(&drafts);
                    *has_any_drafts = true;
                }
                if let Some(lp) = logprobs.into_iter().next().flatten() {
                    if out_logprobs.is_empty() {
                        out_logprobs.resize(out_tokens.len(), None);
                    }
                    out_logprobs[si] = Some(lp);
                }
            }
            Ok(())
        };

        let bt_stride = step.input.max_blocks_per_seq as usize;

        for (c_idx, item) in plan.iter().enumerate() {
            while pending.len() >= max_in_flight {
                consume_one_reply(
                    &mut self.peer_streams,
                    &mut pending,
                    &mut out_tokens,
                    &mut out_drafts,
                    &mut out_logprobs,
                    &mut has_any_drafts,
                )?;
            }

            let sub = build_prefill_sub_step(step, item, bt_stride);
            let base_mode = if !item.emits_output {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            } else if use_dspark {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_STANDARD
            };
            let has_more_frames = !is_output_step || (c_idx + 1 < plan.len());
            let mode = next_prefill_frame_mode(
                base_mode,
                interleave,
                sub.input.num_tokens as usize,
                has_more_frames,
                &mut self.loop_b_pending,
            );
            let frame = self.next_frame(sub, mode, c_idx as u32);
            let payload = self.encode_frame_for_peers(&frame);
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending pipelined prefill chunk {c_idx}/{} to PP stage {}",
                        plan.len(),
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
            pending.push_back(item.emits_output.then_some(item.seq_idx));
        }

        if !is_output_step {
            // Keep all `CTX_ONLY` micro-chunks flowing continuously into the next scheduler chunk!
            self.in_flight_prefill_replies = pending.len();
            for &slot in &step.input.state_slots {
                if !self.in_flight_prefill_slots.contains(&slot) {
                    self.in_flight_prefill_slots.push(slot);
                }
            }
            return Ok(StageStepReply::Standard {
                tokens: vec![0i32; num_seqs],
                logprobs: Vec::new(),
            });
        }

        if self.loop_b_pending {
            self.flush_loop_pending_b()?;
        }
        while !pending.is_empty() {
            consume_one_reply(
                &mut self.peer_streams,
                &mut pending,
                &mut out_tokens,
                &mut out_drafts,
                &mut out_logprobs,
                &mut has_any_drafts,
            )?;
        }
        self.in_flight_prefill_slots.clear();

        if use_dspark && has_any_drafts {
            Ok(StageStepReply::PrefillDspark {
                tokens: out_tokens,
                drafts: out_drafts,
                logprobs: out_logprobs,
            })
        } else {
            Ok(StageStepReply::Standard {
                tokens: out_tokens,
                logprobs: out_logprobs,
            })
        }
    }
}

pub(super) fn build_prefill_sub_step(
    step: &PpStepWire,
    item: &PrefillSubChunk,
    bt_stride: usize,
) -> PpStepWire {
    let s = item.seq_idx;
    let range = &item.range;
    let len = range.end - range.start;
    let last_pos = step.input.positions[range.end - 1];
    let slot = step.input.state_slots[s];
    let chunk_mrope = step
        .input
        .mrope_positions
        .as_ref()
        .and_then(|mp| mp.get(range.clone()).map(<[[i32; 3]]>::to_vec));

    let mut chunk_vision_inputs = Vec::new();
    for vi in &step.input.vision_inputs {
        let mut any_in_chunk = false;
        let mut rebased = Vec::with_capacity(vi.step_token_positions.len());
        for &pos in &vi.step_token_positions {
            if pos >= range.start as i32 && pos < range.end as i32 {
                rebased.push(pos - range.start as i32);
                any_in_chunk = true;
            } else {
                rebased.push(-1);
            }
        }
        if any_in_chunk {
            chunk_vision_inputs.push(VisionStepInput {
                image: Arc::clone(&vi.image),
                video_frames: vi.video_frames.clone(),
                content_hash: vi.content_hash,
                grid_thw: vi.grid_thw,
                step_token_positions: rebased,
                precomputed_embeds_fp16: vi.precomputed_embeds_fp16.clone(),
            });
        }
    }

    let block_table = if bt_stride > 0 && (s + 1) * bt_stride <= step.input.block_table.len() {
        step.input.block_table[s * bt_stride..(s + 1) * bt_stride].to_vec()
    } else {
        step.input.block_table.clone()
    };
    let reset_state_slots = if item.is_seq_first {
        step.input
            .reset_state_slots
            .iter()
            .copied()
            .filter(|&rs| rs == slot)
            .collect()
    } else {
        Vec::new()
    };
    let engram_prefix_seeds = if item.is_seq_first {
        step.input
            .engram_prefix_seeds
            .get(s)
            .copied()
            .map(|seed| vec![seed])
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let rope_pos_deltas = step
        .input
        .rope_pos_deltas
        .get(s)
        .copied()
        .map(|d| vec![d])
        .unwrap_or_default();
    let restore_state_copies = if item.is_seq_first {
        step.restore_state_copies
            .iter()
            .copied()
            .filter(|&(_, dst)| dst == slot)
            .collect()
    } else {
        Vec::new()
    };
    let save_state_copies = if item.is_seq_last {
        step.save_state_copies
            .iter()
            .copied()
            .filter(|&(src, _)| src == slot)
            .collect()
    } else {
        Vec::new()
    };
    let penalty_history_seeds = if item.emits_output && !step.penalty_history_seeds.is_empty() {
        step.penalty_history_seeds
            .iter()
            .filter(|(s_slot, _)| *s_slot == slot)
            .cloned()
            .collect()
    } else {
        Vec::new()
    };

    let pick_f32 = |v: &[f32], def: f32| -> Vec<f32> {
        if v.is_empty() {
            Vec::new()
        } else {
            vec![v.get(s).copied().unwrap_or(def)]
        }
    };
    let pick_i32 = |v: &[i32], def: i32| -> Vec<i32> {
        if v.is_empty() {
            Vec::new()
        } else {
            vec![v.get(s).copied().unwrap_or(def)]
        }
    };
    let temperatures = pick_f32(&step.temperatures, 0.0);
    let top_ps = pick_f32(&step.top_ps, 1.0);
    let top_ks = pick_i32(&step.top_ks, -1);
    let min_ps = pick_f32(&step.min_ps, 0.0);
    let repetition_penalties = pick_f32(&step.repetition_penalties, 1.0);
    let presence_penalties = pick_f32(&step.presence_penalties, 0.0);
    let frequency_penalties = pick_f32(&step.frequency_penalties, 0.0);
    let logit_bias = if item.emits_output && !step.logit_bias.is_empty() {
        let b = step.logit_bias.get(s).cloned().unwrap_or_default();
        if b.is_empty() { Vec::new() } else { vec![b] }
    } else {
        Vec::new()
    };
    let token_mask_bitmasks = if item.emits_output && !step.token_mask_bitmasks.is_empty() {
        match step.token_mask_bitmasks.get(s).cloned().flatten() {
            Some(m) => vec![Some(m)],
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };
    let want_logprobs = if item.emits_output && !step.want_logprobs.is_empty() {
        let w = step.want_logprobs.get(s).copied().unwrap_or(false);
        if w { vec![true] } else { Vec::new() }
    } else {
        Vec::new()
    };
    let top_logprobs = if item.emits_output && !step.top_logprobs.is_empty() {
        let k = step.top_logprobs.get(s).copied().unwrap_or(0);
        if k > 0 { vec![k] } else { Vec::new() }
    } else {
        Vec::new()
    };
    let sub_greedy = if step.all_greedy {
        true
    } else {
        temperatures.first().copied().unwrap_or(0.0) <= 0.0
            || top_ks.first().copied().unwrap_or(-1) == 1
    };

    PpStepWire {
        input: StepInput {
            lora_adapter_ids: Vec::new(),
            token_ids: step.input.token_ids[range.clone()].to_vec(),
            positions: step.input.positions[range.clone()].to_vec(),
            slot_mapping: Vec::new(),
            block_table,
            max_blocks_per_seq: step.input.max_blocks_per_seq,
            seq_lens: vec![last_pos + 1],
            query_start_loc: vec![0, len as i32],
            state_slots: vec![slot],
            reset_state_slots,
            logit_token_indices: if item.emits_output {
                vec![(len - 1) as i32]
            } else {
                Vec::new()
            },
            num_seqs: 1,
            num_tokens: len as i32,
            max_q_len: len as i32,
            max_kv_len: last_pos + 1,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds,
            vision_inputs: chunk_vision_inputs,
            mrope_positions: chunk_mrope,
            rope_pos_deltas,
        },
        graph_bucket: None,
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
        restore_state_copies,
        save_state_copies,
        penalty_history_seeds,
        all_greedy: sub_greedy,
        seeds: vec![step.seeds.get(s).copied().unwrap_or(0)],
        step_offset: step.step_offset,
    }
}

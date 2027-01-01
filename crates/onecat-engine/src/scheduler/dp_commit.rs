// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep DPxEP step output commit, O(1) incremental detokenization & telemetry.

use std::time::Instant;

use onecat_ops::CompiledStepOutcome;

use crate::request::FinishReason;
use crate::tokenizer::TokenizerDecode;

use super::detokenizer::{DeferredToken, emit_deferred_token};
use super::dp_coordinator::{DpActiveSeq, DpLockstepScheduler};
use super::dp_policy::DpSchedulerSnapshot;
use super::dp_tiering::STATE_RING_ANCHOR_MAX_TAIL;

impl DpLockstepScheduler {
    pub fn snapshot(&self) -> DpSchedulerSnapshot {
        let kv_blocks_free: usize = self
            .partitions
            .iter()
            .map(|p| p.kv_pool.free_blocks())
            .sum();
        let kv_blocks_total: usize = self
            .partitions
            .iter()
            .map(|p| p.kv_pool.total_blocks())
            .sum();
        let (qw_p50, qw_p95, _) = self.queue_wait_window.percentiles();
        let (itl_p50, itl_p95, itl_p99) = self.itl_window.percentiles();
        DpSchedulerSnapshot {
            running_reqs: self.active.len(),
            waiting_reqs: self.waiting.len(),
            kv_blocks_free,
            kv_blocks_total,
            total_prompt_tokens: self.total_prompt_tokens,
            total_completion_tokens: self.total_completion_tokens,
            prefix_cache_hit_tokens: self.prefix_cache_hit_tokens,
            prefix_cache_total_prompt_tokens: self.prefix_cache_total_prompt_tokens,
            prefix_cache_hits: self.prefix_cache_hits,
            prefix_cache_lookups: self.prefix_cache_lookups,
            spec_rounds: self.spec_rounds,
            spec_accepted_tokens: self.spec_accepted_tokens,
            spec_draft_proposed: self.spec_draft_proposed,
            decode_batch_steps: self.decode_batch_steps,
            migrations_planned: self.prefix_dir.total_migrations_planned(),
            live_rebalances: self.live_rebalances,
            hol_bypasses: self.hol_bypasses,
            tiny_lfu_rejects: self.prefix_dir.tiny_lfu_rejects(),
            linear_compactions: self.prefix_dir.linear_compactions(),
            idle_offloads_planned: self.idle_offloads_planned,
            preemptions_total: self.preemptions_total,
            l2_hits: self.l2_hits,
            l3_hits: self.l3_hits,
            l2_offloads: self.l2_offloads,
            l3_spills: self.l3_spills,
            l2_blocks_stored: self.l2_dir.used_blocks(),
            l2_bytes_used: self.l2_dir.used_bytes(),
            prefill_time_us: self.prefill_time_us,
            decode_time_us: self.decode_time_us,
            last_device_step_ms: self.last_device_step_ms,
            last_comm_ms: self.last_comm_ms,
            last_bucket_used: self.last_bucket_used,
            last_queue_wait_ms: self.queue_wait_window.last_ms(),
            avg_queue_wait_ms: self.queue_wait_window.avg_ms(),
            queue_wait_p50_ms: qw_p50,
            queue_wait_p95_ms: qw_p95,
            itl_p50_ms: itl_p50,
            itl_p95_ms: itl_p95,
            itl_p99_ms: itl_p99,
            itl_max_ms: self.itl_window.max_ms(),
            itl_samples: self.itl_window.total_samples(),
            phase: self.phase,
        }
    }
    /// Commits returned device outputs using the shared O(1) sliding-window detokenizer
    /// (preserving structural `<think>` / tool-call tags and stop strings), records device
    /// step/ITL telemetry, and caches completed prompt+output prefixes in per-DP Radix pools.
    pub fn commit_step<T: TokenizerDecode>(
        &mut self,
        outcome: &CompiledStepOutcome,
        tokenizer: &T,
    ) {
        self.commit_step_with_phase(outcome, tokenizer, false);
    }

    /// Commits returned device outputs and attributes `outcome.device_step_ms` to either
    /// prefill or decode time-share telemetry.
    pub fn commit_step_with_phase<T: TokenizerDecode>(
        &mut self,
        outcome: &CompiledStepOutcome,
        tokenizer: &T,
        is_prefill: bool,
    ) {
        self.confirm_kv_transfers_succeeded();
        let now = Instant::now();
        if outcome.device_step_ms.is_finite() && outcome.device_step_ms >= 0.0 {
            self.last_device_step_ms = outcome.device_step_ms;
            let us = (outcome.device_step_ms * 1000.0) as u64;
            if is_prefill {
                self.prefill_time_us = self.prefill_time_us.saturating_add(us);
            } else {
                self.decode_time_us = self.decode_time_us.saturating_add(us);
                if !outcome.outputs.is_empty() {
                    self.decode_batch_steps = self.decode_batch_steps.saturating_add(1);
                }
            }
        }
        if outcome.comm_ms.is_finite() && outcome.comm_ms >= 0.0 {
            self.last_comm_ms = outcome.comm_ms;
        }
        if outcome.bucket_used > 0 {
            self.last_bucket_used = outcome.bucket_used;
        }

        let bs = self.cfg.block_size.max(1);
        let mut finished: Vec<(u64, bool)> = Vec::new();
        let mut prefill_completed: Vec<u64> = Vec::new();
        let mut decode_boundary_anchors: Vec<(u64, usize)> = Vec::new();

        for out in &outcome.outputs {
            let n_acc = (out.num_accepted as usize).min(out.tokens.len());
            if n_acc == 0 {
                continue;
            }
            let Some(seq) = self.active.get_mut(&out.seq_id) else {
                continue;
            };
            let prev_blocks = seq.kv_len / bs;
            if let Some(prev) = seq.last_token_at {
                let per_tok_ms =
                    (now.saturating_duration_since(prev).as_secs_f64() * 1000.0) / (n_acc as f64);
                self.itl_window.record(per_tok_ms);
            }
            seq.last_token_at = Some(now);

            if out.draft_proposed > 0 {
                self.spec_rounds = self.spec_rounds.saturating_add(1);
                self.spec_accepted_tokens = self.spec_accepted_tokens.saturating_add(n_acc as u64);
                self.spec_draft_proposed = self
                    .spec_draft_proposed
                    .saturating_add(out.draft_proposed as u64);
                seq.detok
                    .record_spec_round(out.draft_proposed as usize, n_acc.saturating_sub(1));
            }

            if is_prefill && self.pd_pending_prefills.contains_key(&out.seq_id) {
                let first_tok = out.tokens[0];
                let first_lp =
                    out.logprobs[0]
                        .is_finite()
                        .then(|| crate::request::TokenLogprobInfo {
                            logprob: out.logprobs[0],
                            top_logprobs: Vec::new(),
                        });
                let _ = self.pd_on_prefill_done(out.seq_id, first_tok, first_lp);
                prefill_completed.push(out.seq_id);
                finished.push((out.seq_id, true));
                continue;
            }
            let done = apply_seq_tokens(
                seq,
                &out.tokens[..n_acc],
                &out.logprobs[..n_acc],
                &self.cfg.eos_token_ids,
                self.cfg.max_context,
                tokenizer,
                &mut self.total_completion_tokens,
            );
            let new_blocks = seq.kv_len / bs;
            if is_prefill && !seq.is_prefilling() && !seq.req.tx.is_closed() {
                prefill_completed.push(out.seq_id);
            }
            if done || seq.req.tx.is_closed() {
                finished.push((out.seq_id, done));
            } else if !is_prefill && new_blocks > prev_blocks {
                let aligned = new_blocks * bs;
                if seq.kv_len.saturating_sub(aligned) <= STATE_RING_ANCHOR_MAX_TAIL {
                    decode_boundary_anchors.push((out.seq_id, aligned));
                }
            }
        }

        if is_prefill && self.cfg.enable_prefix_cache {
            let boundary_paused: Vec<(u64, usize)> = self
                .active
                .iter()
                .filter_map(|(&id, s)| {
                    let aligned_prompt = (s.req.prompt_tokens.len() / bs) * bs;
                    (s.is_prefilling()
                        && s.prompt_processed == aligned_prompt
                        && aligned_prompt >= bs.saturating_mul(2))
                    .then_some((id, aligned_prompt))
                })
                .collect();
            for (seq_id, aligned) in boundary_paused {
                self.anchor_prefix_at(seq_id, aligned, true);
            }
        }

        for seq_id in prefill_completed {
            self.anchor_completed_prompt_prefix(seq_id);
        }

        for (seq_id, aligned) in decode_boundary_anchors {
            self.anchor_prefix_at(seq_id, aligned, false);
        }

        for (seq_id, cache_prefix) in finished {
            self.release_seq(seq_id, cache_prefix && self.cfg.enable_prefix_cache);
        }
    }
}

pub(super) fn apply_seq_tokens<T: TokenizerDecode>(
    seq: &mut DpActiveSeq,
    tokens: &[i32],
    logprobs: &[f32],
    eos_token_ids: &[i32],
    max_context: usize,
    tokenizer: &T,
    total_completion_tokens: &mut u64,
) -> bool {
    let want_lp = seq.req.sampling.logprobs || seq.req.sampling.top_logprobs > 0;
    for (idx, &tok) in tokens.iter().enumerate() {
        seq.generated_tokens.push(tok);
        seq.all_tokens.push(tok);
        // `all_tokens.last()` is the latest sampled (unfed) golden token; positions
        // `0..all_tokens.len()-1` are already resident in KV cache.
        seq.kv_len = seq.all_tokens.len().saturating_sub(1);
        *total_completion_tokens = total_completion_tokens.saturating_add(1);

        let is_eos = !seq.req.sampling.ignore_eos
            && (eos_token_ids.contains(&tok) || seq.req.sampling.stop_token_ids.contains(&tok));
        let finish_reason = if is_eos {
            Some(FinishReason::Stop)
        } else if seq.generated_tokens.len() >= seq.req.sampling.max_tokens
            || seq.all_tokens.len() >= max_context
        {
            Some(FinishReason::Length)
        } else {
            None
        };

        let logprob_info = if want_lp {
            let lp = logprobs.get(idx).copied().unwrap_or(0.0);
            lp.is_finite().then(|| crate::request::TokenLogprobInfo {
                logprob: lp,
                top_logprobs: Vec::new(),
            })
        } else {
            None
        };

        let item = DeferredToken {
            seq_id: seq.req.id,
            token_id: tok,
            is_eos,
            finish_reason,
            completion_tokens: seq.generated_tokens.len(),
            logprob_info,
        };
        if emit_deferred_token(&mut seq.detok, &item, tokenizer) {
            return true;
        }
    }
    false
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep DPxEP step output commit, O(1) incremental detokenization & telemetry.

use std::time::Instant;

use onecat_ops::CompiledStepOutcome;

use crate::request::FinishReason;
use crate::tokenizer::TokenizerDecode;

use super::detokenizer::{DeferredToken, emit_deferred_token};
use super::dp_coordinator::{DpActiveSeq, DpLockstepScheduler};

impl DpLockstepScheduler {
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

        let mut finished: Vec<(u64, bool)> = Vec::new();

        for out in &outcome.outputs {
            let n_acc = (out.num_accepted as usize).min(out.tokens.len());
            if n_acc == 0 {
                continue;
            }
            let Some(seq) = self.active.get_mut(&out.seq_id) else {
                continue;
            };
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

            let done = apply_seq_tokens(
                seq,
                &out.tokens[..n_acc],
                &self.cfg.eos_token_ids,
                self.cfg.max_context,
                tokenizer,
                &mut self.total_completion_tokens,
            );
            if done || seq.req.tx.is_closed() {
                finished.push((out.seq_id, done));
            }
        }

        for (seq_id, cache_prefix) in finished {
            self.release_seq(seq_id, cache_prefix && self.cfg.enable_prefix_cache);
        }
    }
}

fn apply_seq_tokens<T: TokenizerDecode>(
    seq: &mut DpActiveSeq,
    tokens: &[i32],
    eos_token_ids: &[i32],
    max_context: usize,
    tokenizer: &T,
    total_completion_tokens: &mut u64,
) -> bool {
    for &tok in tokens {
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

        let item = DeferredToken {
            seq_id: seq.req.id,
            token_id: tok,
            is_eos,
            finish_reason,
            completion_tokens: seq.generated_tokens.len(),
            logprob_info: None,
        };
        if emit_deferred_token(&mut seq.detok, &item, tokenizer) {
            return true;
        }
    }
    false
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep DPxEP step output commit, O(1) incremental detokenization & telemetry.

use onecat_ops::CompiledStepOutcome;

use crate::request::FinishReason;
use crate::tokenizer::TokenizerDecode;

use super::detokenizer::{DeferredToken, emit_deferred_token};
use super::dp_coordinator::{DpActiveSeq, DpLockstepScheduler};

impl DpLockstepScheduler {
    /// Commits returned device outputs using the shared O(1) sliding-window detokenizer
    /// (preserving structural `<think>` / tool-call tags and stop strings), and caches
    /// completed prompt+output prefixes in per-DP Radix pools.
    pub fn commit_step<T: TokenizerDecode>(
        &mut self,
        outcome: &CompiledStepOutcome,
        tokenizer: &T,
    ) {
        let mut finished: Vec<(u64, bool)> = Vec::new();

        for out in &outcome.outputs {
            let n_acc = (out.num_accepted as usize).min(out.tokens.len());
            if n_acc == 0 {
                continue;
            }
            let Some(seq) = self.active.get_mut(&out.seq_id) else {
                continue;
            };
            if out.draft_proposed > 0 {
                self.spec_rounds = self.spec_rounds.saturating_add(1);
                self.spec_accepted_tokens = self.spec_accepted_tokens.saturating_add(n_acc as u64);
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

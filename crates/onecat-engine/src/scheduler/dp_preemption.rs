// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Lockstep DPxEP KV-full victim preemption and capacity-exhaustion termination helpers.

use std::time::Instant;

use tracing::warn;

use crate::request::{FinishReason, TokenOutput};

use super::dp_coordinator::{DpLockstepScheduler, WaitingDpItem};

impl DpLockstepScheduler {
    pub(super) fn extra_dp_blocks_needed(
        &self,
        dp: usize,
        seq_id: u64,
        kv_len: usize,
        extra_tokens: usize,
    ) -> usize {
        let cur_blocks = self.partitions[dp]
            .kv_pool
            .block_table(seq_id)
            .map_or(0, <[i32]>::len);
        let needed_blocks =
            (kv_len.saturating_add(extra_tokens)).div_ceil(self.cfg.block_size.max(1));
        needed_blocks.saturating_sub(cur_blocks)
    }

    /// Ensures every DP partition has enough free/evictable KV blocks for its active decoding
    /// sequences. Under KV saturation, preempts the newest/least-progressed active sequence back
    /// to `waiting` (preserving all generated tokens and detokenizer state), or gracefully ends
    /// a sole sequence with `FinishReason::Length` rather than hanging or crashing.
    pub(super) fn make_dp_decode_space(&mut self, extra_tokens: usize) {
        let dp_size = self.partitions.len();
        for dp in 0..dp_size {
            loop {
                let mut decoders: Vec<(u64, usize, usize)> = self
                    .active
                    .iter()
                    .filter(|(_, s)| !s.is_prefilling() && s.dp_rank == dp)
                    .map(|(&id, s)| {
                        let extra = self.extra_dp_blocks_needed(dp, id, s.kv_len, extra_tokens);
                        (id, s.generated_tokens.len(), extra)
                    })
                    .collect();
                let total_extra: usize = decoders.iter().map(|(_, _, e)| *e).sum();
                if total_extra <= self.partitions[dp].kv_pool.free_blocks() {
                    break;
                }
                if decoders.len() > 1 {
                    decoders.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
                    let victim_id = decoders[0].0;
                    self.preempt_dp_seq(victim_id);
                } else if let Some(&(sole_id, _, _)) = decoders.first() {
                    self.finish_dp_seq_kv_exhausted(sole_id);
                    break;
                } else {
                    break;
                }
            }
        }
    }

    /// Preempts one active sequence on `dp` other than `exclude_seq_id` to relieve KV pressure.
    pub(super) fn preempt_dp_victim_except(&mut self, dp: usize, exclude_seq_id: u64) -> bool {
        let victim = self
            .active
            .iter()
            .filter(|&(&id, s)| s.dp_rank == dp && id != exclude_seq_id)
            .min_by_key(|&(id, s)| (s.generated_tokens.len(), std::cmp::Reverse(*id)))
            .map(|(&id, _)| id);
        if let Some(vid) = victim {
            self.preempt_dp_seq(vid);
            true
        } else {
            false
        }
    }

    /// Preempts `seq_id` back to the front of `waiting`, freeing its KV blocks and request slot
    /// while preserving `all_tokens`, `generated_tokens`, and `SeqDetokState` for seamless resume.
    pub(super) fn preempt_dp_seq(&mut self, seq_id: u64) {
        let Some(victim) = self.active.remove(&seq_id) else {
            return;
        };
        let dp = victim.dp_rank;
        self.preemptions_total = self.preemptions_total.saturating_add(1);
        warn!(
            seq_id,
            dp,
            kv_len = victim.kv_len,
            generated = victim.generated_tokens.len(),
            free_blocks = self.partitions[dp].kv_pool.free_blocks(),
            "DP KV pressure: preempting active sequence back to waiting queue"
        );
        if let Some(ph) = victim.parent_prefix_hash {
            self.prefix_dir.unpin_prefix(dp, ph);
        }
        self.partitions[dp].kv_pool.free_sequence(seq_id);
        self.drain_evicted_dp(dp);
        self.partitions[dp].free_slot(victim.req_slot);

        let mut req = victim.req;
        req.prompt_tokens = victim.all_tokens;
        self.waiting.push_front(WaitingDpItem {
            req,
            enqueued_at: Instant::now(),
            preempted_generated_tokens: victim.generated_tokens,
            preempted_detok: Some(victim.detok),
        });
    }

    /// Gracefully ends a sole active sequence whose KV demand exhausts its entire DP pool.
    pub(super) fn finish_dp_seq_kv_exhausted(&mut self, seq_id: u64) {
        self.terminate_dp_seq_with_reason(seq_id, FinishReason::Length);
    }

    /// Cleanly fails a sole prefilling sequence that exceeds its DP KV pool capacity.
    pub(super) fn fail_dp_prefill_capacity(&mut self, seq_id: u64) {
        self.terminate_dp_seq_with_reason(seq_id, FinishReason::CapacityExceeded);
    }

    fn terminate_dp_seq_with_reason(&mut self, seq_id: u64, reason: FinishReason) {
        let Some(victim) = self.active.remove(&seq_id) else {
            return;
        };
        let dp = victim.dp_rank;
        warn!(
            seq_id,
            dp,
            ?reason,
            kv_len = victim.kv_len,
            free_blocks = self.partitions[dp].kv_pool.free_blocks(),
            total_blocks = self.partitions[dp].kv_pool.total_blocks(),
            "DP KV pool exhausted for sole sequence; terminating cleanly"
        );
        if let Some(ph) = victim.parent_prefix_hash {
            self.prefix_dir.unpin_prefix(dp, ph);
        }
        self.partitions[dp].kv_pool.free_sequence(seq_id);
        self.drain_evicted_dp(dp);
        self.partitions[dp].free_slot(victim.req_slot);

        let text_delta = victim.detok.decoded_text[victim.detok.emitted_len..].to_owned();
        let _ = victim.req.tx.send(TokenOutput {
            token_id: -1,
            text_delta,
            finish_reason: Some(reason),
            prompt_tokens: victim.detok.prompt_len,
            cached_tokens: victim.detok.cached_tokens,
            completion_tokens: victim.generated_tokens.len(),
            logprob_info: None,
            matched_stop: None,
            telemetry: None,
        });
    }
}

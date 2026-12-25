// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Preemption and the KV-exhausted end of a running sequence.

use std::time::Instant;

use tracing::warn;

use crate::request::{FinishReason, TokenOutput};

use super::{ContinuousScheduler, WaitingRequest};
impl ContinuousScheduler {
    /// Preempts `self.running[idx]` back to the front of `self.waiting`, freeing its KV blocks,
    /// GDN slot, and MTP slot while preserving any tokens already generated.
    pub(super) fn preempt_running_at(&mut self, idx: usize) {
        if idx >= self.running.len() {
            return;
        }
        let victim = self.running.remove(idx);
        self.policy.record_preemption();
        warn!(
            seq_id = victim.req.id,
            "KV pressure: preempting sequence back to waiting queue"
        );
        if let Some((_, pin_hash)) = victim.pending_gdn_restore {
            self.unpin_hybrid_hash(pin_hash);
        }
        self.discard_decode_frontier(victim.decode_checkpoint);
        self.kv_pool.free_sequence(victim.req.id);
        self.adaptive_spec.remove_seq(victim.req.id);
        self.release_gdn_slot(victim.gdn_slot);
        self.release_mtp_slot(victim.mtp_slot);
        let mut req = victim.req;
        req.prompt_tokens = victim.all_tokens;
        let cycle = self.enqueue_seq;
        self.enqueue_seq += 1;
        self.waiting.push_front(WaitingRequest {
            req,
            enqueued_at_cycle: cycle,
            enqueued_at: Instant::now(),
            wait_steps: self.lpm_max_wait_steps,
            bypassed_by_long: false,
            preempted_generated_tokens: victim.generated_tokens,
        });
    }

    /// Gracefully terminates a sole running sequence when even 1 additional KV block cannot be
    /// allocated from the entire GPU KV pool (prevents infinite stall until HTTP 504 timeout).
    pub(super) fn finish_sequence_kv_exhausted(&mut self, idx: usize) {
        if idx >= self.running.len() {
            return;
        }
        let victim = self.running.remove(idx);
        let seq_id = victim.req.id;
        warn!(
            seq_id,
            kv_len = victim.kv_len,
            free_blocks = self.kv_pool.free_blocks(),
            total_blocks = self.kv_pool.total_blocks(),
            "KV pool exhausted for sole running sequence; finishing with FinishReason::Length"
        );
        if let Some((_, pin_hash)) = victim.pending_gdn_restore {
            self.unpin_hybrid_hash(pin_hash);
        }
        self.discard_decode_frontier(victim.decode_checkpoint);
        self.kv_pool.free_sequence(seq_id);
        self.fail_pending_pd_hold(seq_id, "KV pool exhausted for sole running sequence");
        self.adaptive_spec.remove_seq(seq_id);
        self.release_gdn_slot(victim.gdn_slot);
        self.release_mtp_slot(victim.mtp_slot);
        self.promote_prefix_leader_followers(seq_id);
        let (prompt_tokens, cached_tokens, text_delta) = self.detok_states.remove(&seq_id).map_or(
            (victim.req.prompt_tokens.len(), 0, String::new()),
            |d| {
                let tail = d.decoded_text[d.emitted_len..].to_string();
                (d.prompt_len, d.cached_tokens, tail)
            },
        );
        let _ = victim.req.tx.send(TokenOutput {
            token_id: -1,
            text_delta,
            finish_reason: Some(FinishReason::Length),
            prompt_tokens,
            cached_tokens,
            completion_tokens: victim.generated_tokens.len(),
            logprob_info: None,
            matched_stop: None,
            telemetry: None,
        });
    }

    /// Fails the sole prefilling sequence cleanly when its prompt exceeds the entire free KV pool.
    pub(super) fn fail_single_prefill_capacity_exceeded(&mut self) {
        if let Some(seq) = self.running.pop() {
            warn!(
                seq_id = seq.req.id,
                prompt_len = seq.req.prompt_tokens.len(),
                free_blocks = self.kv_pool.free_blocks(),
                total_blocks = self.kv_pool.total_blocks(),
                "KV pressure: failing single prefilling sequence that exceeds free KV capacity"
            );
            if let Some((_, pin_hash)) = seq.pending_gdn_restore {
                self.unpin_hybrid_hash(pin_hash);
            }
            self.discard_decode_frontier(seq.decode_checkpoint);
            self.kv_pool.free_sequence(seq.req.id);
            self.fail_pending_pd_hold(seq.req.id, "KV pool capacity exceeded during prefill");
            self.adaptive_spec.remove_seq(seq.req.id);
            let (prompt_tokens, cached_tokens, text_delta) = self
                .detok_states
                .remove(&seq.req.id)
                .map_or((seq.req.prompt_tokens.len(), 0, String::new()), |d| {
                    let tail = d.decoded_text[d.emitted_len..].to_string();
                    (d.prompt_len, d.cached_tokens, tail)
                });
            self.release_gdn_slot(seq.gdn_slot);
            self.release_mtp_slot(seq.mtp_slot);
            self.promote_prefix_leader_followers(seq.req.id);
            let _ = seq.req.tx.send(TokenOutput {
                token_id: -1,
                text_delta,
                finish_reason: Some(FinishReason::CapacityExceeded),
                prompt_tokens,
                cached_tokens,
                completion_tokens: seq.generated_tokens.len(),
                logprob_info: None,
                matched_stop: None,
                telemetry: None,
            });
        }
    }

    /// Fails a request whose KV prefix registration errored during `admit_waiting()` with an
    /// explicit `FinishReason::InternalError` instead of silently dropping its response channel.
    pub(super) fn fail_admission_internal_error(
        &mut self,
        req: crate::request::GenerateRequest,
        completion_tokens: usize,
        reason: &str,
    ) {
        let seq_id = req.id;
        self.fail_pending_pd_hold(seq_id, reason);
        let (prompt_tokens, cached_tokens, text_delta) = self.detok_states.remove(&seq_id).map_or(
            (req.prompt_tokens.len(), 0, String::new()),
            |d| {
                let tail = d.decoded_text[d.emitted_len..].to_string();
                (d.prompt_len, d.cached_tokens, tail)
            },
        );
        let _ = req.tx.send(TokenOutput {
            token_id: -1,
            text_delta,
            finish_reason: Some(FinishReason::InternalError),
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            logprob_info: None,
            matched_stop: None,
            telemetry: None,
        });
        self.promote_prefix_leader_followers(seq_id);
    }

    pub(super) fn make_decode_space(&mut self) -> Option<()> {
        // Ensure aggregate KV block demand fits; preempt newest running sequence under OOM pressure.
        while self.running.len() > 1 {
            let total_extra_blocks: usize = self
                .running
                .iter()
                .map(|s| self.extra_kv_blocks_needed(s.req.id, s.kv_len, 1))
                .sum();
            if total_extra_blocks <= self.kv_pool.free_blocks() {
                break;
            }
            if self.unpin_tail_save_blocks() {
                continue;
            }
            let last_idx = self.running.len() - 1;
            self.preempt_running_at(last_idx);
        }
        if self.running.len() == 1 {
            let need =
                self.extra_kv_blocks_needed(self.running[0].req.id, self.running[0].kv_len, 1);
            if need > self.kv_pool.free_blocks() {
                self.unpin_tail_save_blocks();
            }
            // The last block of a Lane prompt is never shared, so one job back is enough.
            if need > self.kv_pool.free_blocks() && !self.requeue_idle_lane_job() {
                // A chunk in flight still writes to its blocks. Decide when it is back.
                if !self.has_active_lane_jobs() {
                    self.finish_sequence_kv_exhausted(0);
                }
                return None;
            }
        }

        Some(())
    }

    /// Immediately evicts any cancelled or disconnected requests from both queues (<10ms).
    pub fn evict_cancelled(&mut self) {
        let mut w_idx = 0;
        while w_idx < self.waiting.len() {
            if self.waiting[w_idx].req.cancel.is_cancelled()
                || self.waiting[w_idx].req.tx.is_closed()
            {
                if let Some(entry) = self.waiting.remove(w_idx) {
                    self.fail_pending_pd_hold(entry.req.id, "request cancelled in queue");
                    self.detok_states.remove(&entry.req.id);
                    self.promote_prefix_leader_followers(entry.req.id);
                }
            } else {
                w_idx += 1;
            }
        }

        self.evict_cancelled_running();
        let _ = self.cancel_idle_lane_jobs();
    }

    fn evict_cancelled_running(&mut self) {
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].req.cancel.is_cancelled() || self.running[i].req.tx.is_closed() {
                let seq = self.running.remove(i);
                if let Some((_, pin_hash)) = seq.pending_gdn_restore {
                    self.unpin_hybrid_hash(pin_hash);
                }
                self.discard_decode_frontier(seq.decode_checkpoint);
                self.fail_pending_pd_hold(seq.req.id, "request cancelled while running");
                self.detok_states.remove(&seq.req.id);
                self.adaptive_spec.remove_seq(seq.req.id);
                self.kv_pool.free_sequence(seq.req.id);
                self.release_gdn_slot(seq.gdn_slot);
                self.release_mtp_slot(seq.mtp_slot);
                self.promote_prefix_leader_followers(seq.req.id);
            } else {
                i += 1;
            }
        }
    }

    /// Aborts and clears every in-flight (`running`, `waiting`, and Prefill Lane) request when
    /// the coordinator exits abnormally or shuts down, releasing all KV/GDN/MTP slots.
    pub fn abort_all_requests(&mut self) -> usize {
        if self.has_active_lane_jobs() {
            self.disable_prefill_lane_and_requeue("coordinator exiting");
        }
        let mut aborted = 0usize;
        while let Some(entry) = self.waiting.pop_front() {
            entry.req.cancel.cancel();
            self.detok_states.remove(&entry.req.id);
            aborted += 1;
        }
        let running_ids: Vec<u64> = self.running.iter().map(|s| s.req.id).collect();
        for seq in &self.running {
            seq.req.cancel.cancel();
        }
        for &id in &running_ids {
            self.detok_states.remove(&id);
        }
        self.free_finished_seqs(&running_ids);
        aborted += running_ids.len();
        aborted += self.abort_all_pd_state();
        self.detok_states.clear();
        aborted
    }

    /// Defensive deadlock breaker: if the engine is idle yet `waiting` cannot be admitted,
    /// rejects blocking head-of-line requests with `FinishReason::CapacityExceeded`.
    pub fn reject_unadmittable_waiting(&mut self) -> usize {
        if !self.running.is_empty() || self.has_active_lane_jobs() || self.waiting.is_empty() {
            return 0;
        }
        if !self.free_gdn_slots.is_empty() && self.select_next_waiting_idx().is_some() {
            return 0;
        }
        let mut rejected = 0usize;
        while !self.waiting.is_empty() {
            let victim_idx = self
                .waiting
                .iter()
                .enumerate()
                .filter(|(_, w)| w.wait_steps >= self.lpm_max_wait_steps)
                .min_by_key(|(_, w)| w.enqueued_at_cycle)
                .map_or(0, |(idx, _)| idx);
            let Some(entry) = self.waiting.remove(victim_idx) else {
                break;
            };
            let seq_id = entry.req.id;
            warn!(
                seq_id,
                prompt_len = entry.req.prompt_tokens.len(),
                free_blocks = self.kv_pool.free_blocks(),
                total_blocks = self.kv_pool.total_blocks(),
                free_gdn_slots = self.free_gdn_slots.len(),
                "rejecting un-admittable waiting request on idle engine to prevent deadlock"
            );
            let (prompt_tokens, cached_tokens, text_delta) = self
                .detok_states
                .remove(&seq_id)
                .map_or((entry.req.prompt_tokens.len(), 0, String::new()), |d| {
                    let tail = d.decoded_text[d.emitted_len..].to_string();
                    (d.prompt_len, d.cached_tokens, tail)
                });
            let _ = entry.req.tx.send(TokenOutput {
                token_id: -1,
                text_delta,
                finish_reason: Some(FinishReason::CapacityExceeded),
                prompt_tokens,
                cached_tokens,
                completion_tokens: entry.preempted_generated_tokens.len(),
                logprob_info: None,
                matched_stop: None,
                telemetry: None,
            });
            self.fail_pending_pd_hold(seq_id, "capacity exceeded on idle engine");
            self.promote_prefix_leader_followers(seq_id);
            rejected += 1;
            if !self.waiting.is_empty()
                && !self.free_gdn_slots.is_empty()
                && self.select_next_waiting_idx().is_some()
            {
                break;
            }
        }
        rejected
    }
}

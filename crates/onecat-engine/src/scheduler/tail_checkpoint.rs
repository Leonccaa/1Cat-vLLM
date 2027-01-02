// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The recurrent-state checkpoints near the end of a long prompt: another question at the end of the
//! same message resumes there.

use onecat_kv::{CheckpointTier, L2StateCache};

use super::ContinuousScheduler;
use super::prefix::AdmittedPrefixPlan;
use super::prefix_boundaries::{
    MIN_PERIODIC_BOUNDARY_GAP_TOKENS, SMALL_STATE_POOL_SLOTS, add_tail_boundary, last_pass_boundary,
};
use crate::request::GenerateRequest;

impl ContinuousScheduler {
    /// A state pool too small for checkpoints inside prompts, with a host tier that keeps the
    /// states it has to give up.
    pub(super) fn host_tier_backs_small_pool(&self) -> bool {
        self.l2_state_cache.is_some()
            && self
                .hybrid_cache
                .as_ref()
                .is_some_and(|hc| hc.gdn_slot_capacity() < SMALL_STATE_POOL_SLOTS)
    }

    /// Adds the checkpoints near the end of the prompt to a plan whose other targets are final: a
    /// spare one before the last pass ([`last_pass_boundary`]), and further back the one of a small
    /// pool whose host tier can keep it ([`add_tail_boundary`]).
    ///
    /// The end of another question to the same text becomes a spare one itself: it lies right behind
    /// the point where the prompts part, and saves next to nothing on top of the state there.
    pub(super) fn plan_tail_checkpoint(
        &self,
        req: &GenerateRequest,
        plan: &mut AdmittedPrefixPlan,
    ) {
        if plan.checkpoint_targets.is_empty() {
            return;
        }
        let Some(hc) = self.hybrid_cache.as_ref() else {
            return;
        };
        let prompt_len = req.prompt_tokens.len();
        let block_size = self.kv_pool.block_size();
        let chunk = self.prefill_chunk_limit(prompt_len);
        let interval = hc.policy().retention_interval_tokens;
        if self.host_tier_backs_small_pool() {
            add_tail_boundary(
                &mut plan.checkpoint_targets,
                &mut plan.periodic_checkpoints,
                prompt_len,
                block_size,
                plan.cached_tokens,
                chunk,
                interval,
            );
        }
        if let [.., fork, end] = plan.checkpoint_targets[..]
            && self.open_turn_tokens(req, fork).is_some()
            && plan.split_checkpoints.is_fork(fork)
            && !plan.split_checkpoints.is_fork(end)
            && plan.split_checkpoints.turn_end().is_none()
            && end - fork < MIN_PERIODIC_BOUNDARY_GAP_TOKENS
        {
            plan.split_checkpoints.set_spare(end);
            return;
        }
        let has_room =
            self.l2_state_cache.is_some() || plan.checkpoint_targets.len() < hc.gdn_slot_capacity();
        if let Some(at) = last_pass_boundary(
            &plan.checkpoint_targets,
            prompt_len,
            block_size,
            plan.cached_tokens,
            chunk,
            interval,
        )
        .filter(|_| has_room)
        {
            let end = plan.checkpoint_targets.len() - 1;
            plan.checkpoint_targets.insert(end, at);
            plan.split_checkpoints.set_spare(at);
        }
    }

    /// A slot for a state that is only kept where it costs no other one its place. In a full pool one
    /// of the others moves to the host if there is room for both there: the spare state is the next
    /// to follow.
    pub(super) fn alloc_spare_checkpoint(&mut self) -> Option<i32> {
        let host_has_room = self
            .l2_state_cache
            .as_ref()
            .is_some_and(|host: &L2StateCache| host.spare_slots() >= 2);
        let hc = self.hybrid_cache.as_mut()?;
        let slot = hc
            .alloc_checkpoint_slot_with_tier(CheckpointTier::Superseded)
            .or_else(|| host_has_room.then(|| hc.alloc_checkpoint_slot()).flatten());
        self.sync_state_unit_evictions(true);
        slot
    }
}

#[cfg(test)]
#[path = "tail_checkpoint_tests.rs"]
mod tests;

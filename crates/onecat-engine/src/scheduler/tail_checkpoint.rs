// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The recurrent-state checkpoint near the end of a long prompt, kept by the host tier of a small
//! state pool: another question at the end of the same message resumes there.

use super::ContinuousScheduler;
use super::prefix::AdmittedPrefixPlan;
use super::prefix_boundaries::{SMALL_STATE_POOL_SLOTS, add_tail_boundary};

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

    /// Adds the checkpoint near the end of the prompt ([`add_tail_boundary`]) to a plan whose other
    /// targets are final, where a host tier can keep it.
    pub(super) fn plan_tail_checkpoint(&self, prompt_len: usize, plan: &mut AdmittedPrefixPlan) {
        if !self.host_tier_backs_small_pool() || plan.checkpoint_targets.is_empty() {
            return;
        }
        let Some(hc) = self.hybrid_cache.as_ref() else {
            return;
        };
        add_tail_boundary(
            &mut plan.checkpoint_targets,
            &mut plan.periodic_checkpoints,
            prompt_len,
            self.kv_pool.block_size(),
            plan.cached_tokens,
            self.prefill_chunk_limit(prompt_len),
            hc.policy().retention_interval_tokens,
        );
    }
}

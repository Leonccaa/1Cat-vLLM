// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Work the stages do ahead of a step, and the one place that builds step frames.
//
// A verify round that crosses a block boundary before the scheduler allocated the next block writes
// into a staging block; the copy `staging -> real` waits here for a frame. Between two steps the
// real block can go to another sequence, so a copy that waits while other frames pass would
// overwrite the new owner's KV. Two rules keep a copy from outliving its block:
// - every frame takes everything that waits (`PpCoordinator::next_frame` builds all frames), so a
//   copy runs before any forward that can write or read its block;
// - a block has at most one waiting copy, the youngest: an older one belongs to a former owner, and
//   the copy kernel runs all pairs of a frame at once.
// A copy is not dropped when its sequence ends: the block may live on in the prefix cache.

use std::sync::Arc;

use onecat_kv::{StateL2DemoteOp, StateL2PromoteOp};

use super::coordinator::PpCoordinator;
use super::wire::{PpStepWire, PpWireFrame, PrefixControlDelta};
use super::wire_ext::StateTierOps;

/// What the stages do before the forward of the next frame.
#[derive(Debug, Default)]
pub(super) struct FrameMaintenance {
    /// `(state slot, index of the last accepted token)` of settled verify rounds.
    commits: Vec<(i32, i32)>,
    /// `(staging block, real block)`, every real block at most once.
    kv_copies: Vec<(i32, i32)>,
    prefix_deltas: Vec<PrefixControlDelta>,
}

impl FrameMaintenance {
    /// Settles the last verify round of `slot`: `accept_idx` is the index of its last accepted token.
    pub(super) fn queue_commit(&mut self, slot: i32, accept_idx: i32) {
        self.commits.push((slot, accept_idx));
    }

    /// Queues `(staging block, real block)` copies.
    pub(super) fn queue_kv_copies(&mut self, copies: Vec<(i32, i32)>) {
        for copy in copies {
            self.forget_kv_copies_into(&[copy.1]);
            self.kv_copies.push(copy);
        }
    }

    /// Drops the waiting copies into `blocks`: they were allocated anew and something other than a
    /// frame is about to fill them.
    pub(super) fn forget_kv_copies_into(&mut self, blocks: &[i32]) {
        self.kv_copies.retain(|(_, real)| !blocks.contains(real));
    }

    /// Drops the waiting commits of `slot`: they belong to its former owner, and something other than
    /// a frame is about to fill its state.
    pub(super) fn forget_commits_of(&mut self, slot: i32) {
        self.commits.retain(|&(committed, _)| committed != slot);
    }

    /// Whether a copy into `block` still waits for a frame.
    #[cfg(test)]
    pub(super) fn has_kv_copy_into(&self, block: i32) -> bool {
        self.kv_copies.iter().any(|&(_, real)| real == block)
    }

    pub(super) fn queue_delta(&mut self, delta: PrefixControlDelta) {
        self.prefix_deltas.push(delta);
    }

    /// Queues the reset of a released slot, once however often the slot is released.
    pub(super) fn queue_slot_release(&mut self, slot: i32) {
        let delta = PrefixControlDelta::ReleaseSlot { slot };
        if !self.prefix_deltas.contains(&delta) {
            self.prefix_deltas.push(delta);
        }
    }
}

impl PpCoordinator {
    /// Takes over the host state copies of a scheduled step. The scheduler counts them as done, and
    /// the step itself may need no frame (rounds that ran ahead can answer all of it).
    pub(crate) fn queue_state_tier_ops(
        &mut self,
        demotes: Vec<StateL2DemoteOp>,
        promotes: Vec<StateL2PromoteOp>,
    ) {
        if !demotes.is_empty() || !promotes.is_empty() {
            let ops = StateTierOps { demotes, promotes };
            self.maintenance
                .queue_delta(PrefixControlDelta::StateTier(ops));
        }
    }

    /// The next frame to send: `step` behind everything that waits for the stages.
    pub(super) fn next_frame(
        &mut self,
        step: PpStepWire,
        mode: u8,
        micro_batch_id: u32,
    ) -> Arc<PpWireFrame> {
        let FrameMaintenance {
            commits,
            kv_copies,
            prefix_deltas,
        } = std::mem::take(&mut self.maintenance);
        let (commit_slots, commit_accept_idx) = commits.into_iter().unzip();
        let (kv_copy_src, kv_copy_dst) = kv_copies.into_iter().unzip();
        Arc::new(PpWireFrame {
            step,
            mode,
            micro_batch_id,
            commit_slots,
            commit_accept_idx,
            kv_copy_src,
            kv_copy_dst,
            prefix_deltas,
        })
    }

    /// `slot` and `blocks` were reserved for a sequence whose state and KV a remote prefill cluster
    /// writes outside of any frame.
    pub(crate) fn reserved_for_remote_fill(&mut self, slot: i32, blocks: &[i32]) {
        self.maintenance.forget_commits_of(slot);
        self.maintenance.forget_kv_copies_into(blocks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_has_at_most_its_youngest_copy_waiting() {
        let mut maintenance = FrameMaintenance::default();
        maintenance.queue_kv_copies(vec![(100, 7), (101, 8)]);
        // Block 7 went to another sequence, whose own staging block follows.
        maintenance.queue_kv_copies(vec![(116, 7)]);
        assert_eq!(maintenance.kv_copies, [(101, 8), (116, 7)]);
    }

    #[test]
    fn blocks_filled_outside_of_a_frame_lose_their_waiting_copies() {
        let mut maintenance = FrameMaintenance::default();
        maintenance.queue_kv_copies(vec![(100, 7), (101, 8), (102, 9)]);
        maintenance.forget_kv_copies_into(&[9, 7]);
        assert_eq!(maintenance.kv_copies, [(101, 8)]);
    }

    #[test]
    fn a_slot_filled_outside_of_a_frame_loses_its_waiting_commits() {
        let mut maintenance = FrameMaintenance::default();
        maintenance.queue_commit(2, 4);
        maintenance.queue_commit(3, 0);
        maintenance.forget_commits_of(2);
        assert_eq!(maintenance.commits, [(3, 0)]);
    }
}

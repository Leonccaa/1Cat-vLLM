// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The slot of a checkpoint that replaces its predecessor.
//!
//! A checkpoint that extends another one linearly makes it obsolete, but only when it commits. Until
//! then the predecessor looks as alive as the checkpoint of any other sequence, and in a full pool
//! one of those would give way to the new one.

use super::{
    CheckpointTier, DetachedStateEviction, HybridCheckpointLevel, HybridPrefixCache,
    HybridStateKind, prefill_cost_units,
};

impl HybridPrefixCache {
    /// Evicts `victim` and notes it, so that the caller releases or moves its KV blocks and state.
    pub(super) fn detach(&mut self, victim: u64) -> Option<HybridStateKind> {
        self.evictions = self.evictions.saturating_add(1);
        let removed = self.invalidate_hash(victim)?;
        self.detached_evictions.push(DetachedStateEviction {
            block_hash: victim,
            state: removed.state.clone(),
            token_count: removed.token_count,
            rebuild_tokens: removed.rebuild_tokens,
            is_fork: removed.is_fork,
            turn_end: removed.turn_end,
            outdated: removed.tier == CheckpointTier::Superseded,
        });
        Some(removed.state)
    }

    /// Allocates the slot for the checkpoint `successor` that extends `predecessor`. With no slot
    /// free or obsolete, the predecessor gives up its own, unless anything but the caller's pin
    /// (`own_pin`) reads it or it is a point that several sequences branch from.
    ///
    /// Returns the slot and whether the predecessor was evicted for it. The caller restores from
    /// that slot, if at all, before it writes to it, and then holds no pin on the predecessor.
    pub fn alloc_successor_slot(
        &mut self,
        tier: CheckpointTier,
        predecessor: u64,
        successor: u64,
        own_pin: bool,
    ) -> Option<(i32, bool)> {
        let obsolete = |e: &super::HybridPrefixEntry| {
            e.tier == CheckpointTier::Superseded
                && e.ref_count == 0
                && matches!(e.state, HybridStateKind::GdnSlot(_))
        };
        let replace = self.free_gdn_slots.is_empty()
            && !self.entries.values().any(obsolete)
            && self.checkpoint_level != HybridCheckpointLevel::Chunked
            && self.entries.get(&predecessor).is_some_and(|e| {
                e.tier == tier
                    && !e.is_fork
                    && e.save_pins == 0
                    && e.ref_count == u32::from(own_pin)
                    && e.last_child_hash.is_none()
                    && matches!(e.state, HybridStateKind::GdnSlot(_))
            });
        if !replace {
            return Some((self.alloc_checkpoint_slot_with_tier(tier)?, false));
        }
        self.detach(predecessor)?;
        // The successor takes the predecessor's place in the chain: the checkpoint before it has
        // not branched just because the next one now hangs below it directly.
        for e in self.entries.values_mut() {
            if e.last_child_hash == Some(predecessor) {
                e.last_child_hash = Some(successor);
            }
        }
        Some((self.free_gdn_slots.pop_front()?, true))
    }

    /// Lets an endpoint that turned out to save only `rebuild_tokens`, on top of another checkpoint,
    /// give way to endpoints. A point that several sequences branch from stays one.
    pub fn make_periodic(&mut self, block_hash: u64, rebuild_tokens: usize) {
        let clock = self.aging_clock;
        if let Some(e) = self.entries.get_mut(&block_hash)
            && e.tier == CheckpointTier::Endpoint
            && !e.is_fork
        {
            e.tier = CheckpointTier::Periodic;
            e.rebuild_tokens = rebuild_tokens;
            e.cost_priority = clock + prefill_cost_units(rebuild_tokens, false, e.hit_count);
        }
    }

    /// Whether some endpoint that nothing reads costs less to compute again than `rebuild_tokens`.
    pub fn outweighs_an_endpoint(&self, rebuild_tokens: usize) -> bool {
        let cost = self.aging_clock + prefill_cost_units(rebuild_tokens, false, 1);
        self.entries.values().any(|e| {
            e.tier == CheckpointTier::Endpoint
                && e.ref_count == 0
                && matches!(e.state, HybridStateKind::GdnSlot(_))
                && e.cost_priority < cost
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full pool of the checkpoints of three chats, 1 to 3, and nothing free.
    fn full() -> HybridPrefixCache {
        let mut hc = HybridPrefixCache::new_gdn(10, 3);
        for hash in 1..=3 {
            let slot = hc.alloc_checkpoint_slot().unwrap();
            hc.insert_checkpoint(hash, 16 * hash as usize, HybridStateKind::GdnSlot(slot));
        }
        hc
    }

    #[test]
    fn an_endpoint_made_periodic_gives_way_first() {
        let mut hc = full();
        hc.make_periodic(2, 16);
        assert_eq!(hc.periodic_count(), 1);
        hc.alloc_checkpoint_slot().unwrap();
        assert!(hc.contains(1) && !hc.contains(2) && hc.contains(3));
        // A point that several sequences branch from is left as it is.
        hc.mark_fork(3);
        hc.make_periodic(3, 16);
        assert_eq!(hc.periodic_count(), 0);
    }

    #[test]
    fn only_a_costlier_checkpoint_outweighs_an_endpoint() {
        let mut hc = HybridPrefixCache::new_gdn(10, 1);
        assert!(!hc.outweighs_an_endpoint(20_000));
        let slot = hc.alloc_checkpoint_slot().unwrap();
        hc.insert_checkpoint(1, 8000, HybridStateKind::GdnSlot(slot));
        assert!(!hc.outweighs_an_endpoint(4000));
        assert!(hc.outweighs_an_endpoint(20_000));
        hc.pin(1);
        assert!(!hc.outweighs_an_endpoint(20_000));
    }

    #[test]
    fn the_successor_takes_the_slot_of_its_predecessor_not_of_another_chat() {
        let mut hc = full();
        hc.pin(3);
        let (slot, taken) = hc
            .alloc_successor_slot(CheckpointTier::Endpoint, 3, 4, true)
            .unwrap();
        assert!(taken);
        assert_eq!(slot, 12, "the slot the third chat held");
        assert!(hc.contains(1) && hc.contains(2) && !hc.contains(3));
        let evicted = hc.drain_detached_evictions();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].block_hash, 3);
    }

    #[test]
    fn a_predecessor_others_read_or_branch_from_keeps_its_slot() {
        let other_reader = |hc: &mut HybridPrefixCache| {
            hc.pin(3);
            hc.pin(3);
        };
        let branch_point = |hc: &mut HybridPrefixCache| {
            hc.mark_fork(3);
            hc.pin(3);
        };
        let copy_pending = |hc: &mut HybridPrefixCache| {
            hc.pin_for_save(3);
        };
        let extended_before = |hc: &mut HybridPrefixCache| {
            hc.pin(3);
            hc.mark_parent_extended(3, 99);
        };
        let cases: [&dyn Fn(&mut HybridPrefixCache); 4] = [
            &other_reader,
            &branch_point,
            &copy_pending,
            &extended_before,
        ];
        for prepare in cases {
            let mut hc = full();
            prepare(&mut hc);
            let (_, taken) = hc
                .alloc_successor_slot(CheckpointTier::Endpoint, 3, 4, true)
                .unwrap();
            assert!(!taken && hc.contains(3));
        }
    }

    #[test]
    fn a_free_slot_goes_first() {
        let mut hc = HybridPrefixCache::new_gdn(10, 2);
        let slot = hc.alloc_checkpoint_slot().unwrap();
        hc.insert_checkpoint(1, 16, HybridStateKind::GdnSlot(slot));
        let (free, taken) = hc
            .alloc_successor_slot(CheckpointTier::Endpoint, 1, 2, false)
            .unwrap();
        assert!(!taken && free != slot && hc.contains(1));
    }

    #[test]
    fn the_checkpoint_before_is_not_taken_for_a_branch_point() {
        let mut hc = HybridPrefixCache::new_gdn(10, 3);
        // Checkpoint 1 is one the pool keeps although the chat has gone on from it.
        for (hash, tier) in [
            (1, CheckpointTier::Periodic),
            (2, CheckpointTier::Endpoint),
            (3, CheckpointTier::Endpoint),
        ] {
            let slot = hc.alloc_checkpoint_slot().unwrap();
            let state = HybridStateKind::GdnSlot(slot);
            hc.insert_checkpoint_with_tier(hash, 16 * hash as usize, state, tier);
        }
        hc.mark_parent_extended(1, 3);
        let (slot, taken) = hc
            .alloc_successor_slot(CheckpointTier::Endpoint, 3, 4, false)
            .unwrap();
        assert!(taken);
        hc.insert_checkpoint(4, 64, HybridStateKind::GdnSlot(slot));
        hc.mark_parent_extended(1, 4);
        assert!(!hc.get(1).unwrap().is_fork);
    }
}

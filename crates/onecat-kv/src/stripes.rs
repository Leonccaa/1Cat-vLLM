// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::{HiCacheEvictOp, L2HostHiCache};
use crate::{L2StateCache, PagedKvPool, StateL2DemoteOp, StateL2PromoteOp};

pub const DROP_HISTORY_SEGMENT: usize = usize::MAX - 2;
pub const DROP_PRIVATE_SEGMENT: usize = usize::MAX - 3;

impl HiCacheEvictOp {
    pub fn is_drop(&self) -> bool {
        matches!(
            self.l1_block_id,
            super::HICACHE_DROP_GDN_ONLY_L1_BLOCK | DROP_HISTORY_SEGMENT | DROP_PRIVATE_SEGMENT
        )
    }
}

/// One credit per physical segment across the two state directories and
/// striped KV. Only used by the coordinator. Workers retire page bindings
/// before reusing a segment for a checkpoint.
#[derive(Clone, Debug)]
pub struct Segments(pub(super) std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Segments {
    pub(crate) fn take(&self) -> bool {
        self.0
            .fetch_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |n| n.checked_sub(1),
            )
            .is_ok()
    }
    pub(crate) fn give(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Debug)]
pub(super) struct Stripes {
    pub(super) free: Vec<Vec<usize>>,
    width: usize,
    pub(super) keys: Vec<Option<u64>>,
    pressure: bool,
    // Child-first, discarded at dispatch. Only a failed spill needs a walk.
    parents: Vec<(u64, u64)>,
    incomplete: std::collections::HashSet<u64>,
    pub(super) budget: Segments,
}

impl Stripes {
    pub(super) fn incomplete(&mut self, hash: u64) -> bool {
        if self.incomplete.is_empty() {
            return false;
        }
        // A popped parent can have several previously popped children.
        for &(child, parent) in self.parents.iter().rev() {
            if self.incomplete.contains(&parent) {
                self.incomplete.insert(child);
            }
        }
        self.incomplete.contains(&hash)
    }

    pub(super) fn finish_batch(&mut self) {
        self.parents.clear();
        self.incomplete.clear();
        self.pressure = false;
    }
}

impl L2HostHiCache {
    pub(crate) fn striped(&self) -> bool {
        self.stripes.is_some()
    }
    pub(crate) fn enable_stripes(&mut self, rows: usize, segments: usize) -> Option<Segments> {
        // Reserve the first stripe, one private and one attached checkpoint.
        let budget = Segments(std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(
            segments.checked_sub(3)?,
        )));
        self.stripes = Some(Stripes {
            free: vec![Vec::new(); self.dcp_size],
            width: rows * self.dcp_size,
            keys: Vec::new(),
            pressure: false,
            parents: Vec::new(),
            incomplete: Default::default(),
            budget: budget.clone(),
        });
        Some(budget)
    }

    pub(super) fn alloc_striped_slot(&mut self, owner: usize) -> Option<usize> {
        if let Some(s) = &mut self.stripes {
            if let Some(slot) = s.free[owner].pop() {
                return Some(slot);
            }
            if self.next_slot_id + s.width <= self.max_slots
                && (self.next_slot_id == 0 || s.budget.take())
            {
                for id in (self.next_slot_id..self.next_slot_id + s.width).rev() {
                    s.free[id % self.dcp_size].push(id);
                }
                self.next_slot_id += s.width;
                s.keys.resize(self.next_slot_id, None);
                return s.free[owner].pop();
            }
            s.pressure = true;
            // The other shard's page cannot store this body.
            self.evict_for(None, Some(owner));
            return self.stripes.as_mut()?.free[owner].pop();
        }
        None
    }
}

impl L2HostHiCache {
    // Fixed-width stripes enforce their own KV budget per DCP owner. Inline
    // payloads also consume bytes, even on a subsequent KV-only insertion.
    pub(super) fn needs_byte_check(&self, payload: usize) -> bool {
        !self.striped()
            || payload != 0
            || self.l2_bytes_used > self.entries.len() * self.bytes_per_block
    }

    pub(super) fn alloc_slot(&mut self, owner: usize) -> Option<usize> {
        if self.striped() {
            return self.alloc_striped_slot(owner);
        }
        if let Some(slot) = self.free_slots.pop_front() {
            return Some(slot);
        }
        if self.next_slot_id < self.max_slots {
            let slot = self.next_slot_id;
            self.next_slot_id += 1;
            return Some(slot);
        }
        if self.evict_one_lru(None) {
            return self.free_slots.pop_front();
        }
        None
    }
}

impl L2HostHiCache {
    // A KV eviction can precede its state eviction. If one DCP owner is
    // pinned, don't replace a useful checkpoint with this broken suffix.
    pub(crate) fn note_leaf_pop(&mut self, hash: u64, parent: Option<u64>, stored: bool) {
        let Some(s) = &mut self.stripes else { return };
        if !stored && !self.entries.contains_key(&hash) {
            s.incomplete.insert(hash);
        } else if let Some(parent) = parent {
            s.parents.push((hash, parent));
        }
    }
}

impl L2HostHiCache {
    fn released_segment(&self) -> bool {
        self.pending_gdn_drops
            .iter()
            .any(|op| matches!(op.l1_block_id, DROP_HISTORY_SEGMENT | DROP_PRIVATE_SEGMENT))
    }

    fn release_segment(&mut self, kind: usize, id: usize) {
        self.pending_gdn_drops.push(HiCacheEvictOp {
            l1_block_id: kind,
            l2_slot_id: id,
            block_hash: 0,
            src_state_slab_slot: None,
            gdn_snapshot_slot: None,
        });
    }

    // Check just the tail stripe, across all DCP owners. Never split a
    // stripe, touch a reader, or discard an attached checkpoint.
    fn trim_history(&mut self, states: &L2StateCache) {
        let Some(s) = &self.stripes else { return };
        if self.next_slot_id <= s.width {
            return;
        }
        let start = self.next_slot_id - s.width;
        let keys = &s.keys[start..];
        if keys.iter().flatten().any(|h| {
            let entry = &self.entries[h];
            entry.in_flight_pins != 0 || entry.has_gdn() || states.contains(*h)
        }) {
            return;
        }
        let ids = keys.to_vec();
        for h in ids.into_iter().flatten() {
            self.remove(h);
            self.l2_evictions += 1;
        }
        let Some(s) = &mut self.stripes else { return };
        for list in &mut s.free {
            list.retain(|&id| id < start);
        }
        s.keys.truncate(start);
        self.next_slot_id = start;
        s.budget.give();
        let segment = start / s.width;
        self.release_segment(DROP_HISTORY_SEGMENT, segment);
    }
}

impl Segments {
    pub(crate) fn available(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub(crate) fn empty(&self) -> bool {
        self.available() == 0
    }
}

impl PagedKvPool {
    // Called only for a real state demotion, never on each decode step.
    pub fn prepare_private_segment(
        &mut self,
        states: &mut L2StateCache,
        hash: u64,
        reads: &[StateL2PromoteOp],
        writes: &[StateL2DemoteOp],
    ) {
        if let Some(l2) = &mut self.hicache
            && let Some(s) = &l2.stripes
            && s.budget.empty()
            && states.prepare_demotion(hash, reads, writes, |h| {
                self.radix.contains_hash(h) || l2.contains(h)
            })
            // Reusing a paid slot is independent of pending KV writes.
            // Only a physical role change requires a clear handoff.
            && self.pending_evict_ops.is_empty()
            && !l2.released_segment()
        {
            l2.trim_history(states);
        }
    }

    // Give the next stripe room only after an owner actually ran out of
    // rows. Pending promotions, demotions and handoffs retain their source.
    pub fn prepare_history_segment(
        &mut self,
        states: &mut L2StateCache,
        reads: &[StateL2PromoteOp],
        writes: &[StateL2DemoteOp],
    ) {
        let Some(l2) = &mut self.hicache else { return };
        let Some(s) = &mut l2.stripes else { return };
        if !std::mem::take(&mut s.pressure) || !s.budget.empty() || l2.released_segment() {
            return;
        }
        if let Some(id) = states.yield_segment(|h, e| {
            let id = e.l2_state_slot;
            (e.mirrored_in_l1 || (!self.radix.contains_hash(h) && !l2.contains(h)))
                && reads.iter().all(|op| op.l2_state_slot != id)
                && writes.iter().all(|op| op.l2_state_slot != id)
                && self
                    .pending_evict_ops
                    .iter()
                    .all(|op| op.src_state_slab_slot != Some(id))
        }) {
            l2.release_segment(DROP_PRIVATE_SEGMENT, id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undersized_pool_keeps_separate_history() {
        let mut p = PagedKvPool::new(8, 4, true).with_dcp_size(2);
        p.enable_hicache(4 * 64, 64);
        assert!(p.stripe_history(1, 2).is_none());
        assert!(!p.hicache().unwrap().striped());
        assert!(p.stripe_history(1, 3).unwrap().empty());
    }

    #[test]
    fn payload_rechecks_budget_after_allocating_last_stripe() {
        for pinned in [false, true] {
            let mut l = L2HostHiCache::new(4 * 64, 64).with_dcp_size(2);
            l.enable_stripes(1, 4);
            l.set_max_gdn_snapshots(2);
            l.record_evict(1, 0, Some(0), None).unwrap();
            if pinned {
                l.pin_hashes(&[1]);
            }
            // Same DCP owner needs another stripe, spending the last segment.
            l.record_evict(2, 2, None, Some(vec![7])).unwrap();
            assert!(l.contains(2));
            assert_eq!(l.has_gdn_snapshot(1), pinned);
            assert_eq!(l.gdn_payload(2), (!pinned).then_some(&[7][..]));
            assert_eq!(l.l2_bytes_used, 128 + usize::from(!pinned));
            l.record_evict(3, 1, None, None).unwrap();
            l.record_evict(4, 3, None, None).unwrap();
            assert!(l.l2_bytes_used <= l.max_bytes());
            assert_eq!(l.l2_blocks_stored(), if pinned { 4 } else { 3 });
        }
    }

    #[test]
    fn pinned_owner_cannot_displace_an_unrelated_checkpoint() {
        let mut l = L2HostHiCache::new(2 * 64, 64).with_dcp_size(2);
        l.enable_stripes(1, 3);
        l.record_evict(1, 0, None, None).unwrap();
        l.pin_hashes(&[1]);
        l.record_evict(2, 1, Some(1), None).unwrap();
        assert!(l.record_evict(3, 2, Some(2), None).is_none());
        assert!(l.has_gdn_snapshot(2));
    }

    fn small() -> (PagedKvPool, L2StateCache) {
        let mut p = PagedKvPool::new(16, 4, true).with_dcp_size(2);
        p.enable_hicache(4 * 64, 64);
        let mut st = L2StateCache::new(2);
        st.share_segments(p.stripe_history(1, 4).unwrap());
        st.record_demote(80, 16, 16, false, 0, &[], &[]);
        (p, st)
    }

    #[test]
    fn exchange_both_ways_preserves_reads_and_pays_once() {
        let (mut pool, mut states) = small();
        pool.register_sequence(42, &[], false).unwrap();
        pool.append_slots(42, 4).unwrap();
        pool.commit_prefix_keys(42, &[80]);
        for i in 0..2 {
            pool.hicache_mut()
                .unwrap()
                .record_evict(i, i as usize, None, None)
                .unwrap();
        }
        for j in 0..4 {
            let h = 10 + j * 10;
            let kv = pool.hicache_mut().unwrap();
            for i in 0..2 {
                assert_eq!(
                    kv.record_evict(h + i, i as usize, None, None)
                        .unwrap()
                        .l2_slot_id,
                    2 + i as usize
                );
            }
            kv.pin_hashes(&[h + 1]);
            pool.prepare_private_segment(&mut states, h + 2, &[], &[]);
            assert!(pool.hicache().unwrap().contains(h));
            assert!(pool.take_evict_ops().is_empty());
            pool.hicache_mut().unwrap().unpin_hashes(&[h + 1]);
            pool.prepare_private_segment(&mut states, h + 2, &[], &[]);
            assert_eq!(pool.take_evict_ops()[0].l1_block_id, DROP_HISTORY_SEGMENT);
            assert!(!pool.hicache().unwrap().contains(h));
            assert!(!pool.hicache().unwrap().contains(h + 1));
            let (op, victim) = states.record_demote(h + 2, 16, 16, false, 1, &[], &[]);
            assert!(victim.is_none());
            let op = op.unwrap();
            assert_eq!(op.l2_state_slot, 1);
            pool.hicache_mut()
                .unwrap()
                .record_evict(h + 3, 0, None, None)
                .unwrap();
            pool.prepare_history_segment(&mut states, &[], &[op]);
            assert!(pool.take_evict_ops().is_empty());
            let read = states.plan_promote(h + 2, 1).unwrap();
            pool.hicache_mut()
                .unwrap()
                .record_evict(h + 4, 1, None, None)
                .unwrap();
            pool.prepare_history_segment(&mut states, &[read], &[]);
            assert!(states.contains(h + 2));
            pool.hicache_mut()
                .unwrap()
                .record_evict(h + 5, 0, None, None)
                .unwrap();
            pool.prepare_history_segment(&mut states, &[], &[]);
            assert!(!states.contains(h + 2));
            let drops = pool.take_evict_ops();
            assert_eq!(drops.len(), 1);
            assert_eq!(drops[0].l1_block_id, DROP_PRIVATE_SEGMENT);
            pool.requeue_evict_ops(&drops);
            assert_eq!(pool.take_evict_ops(), drops);
            assert!(states.contains(80));
        }
    }

    #[test]
    fn no_second_stripe_cut_or_new_cut_for_a_clean_mirror() {
        let mut pool = PagedKvPool::new(16, 4, true).with_dcp_size(2);
        pool.enable_hicache(6 * 64, 64);
        let mut states = L2StateCache::new(3);
        states.share_segments(pool.stripe_history(1, 5).unwrap());
        states.record_demote(80, 16, 16, false, 0, &[], &[]);
        for i in 0..6 {
            pool.hicache_mut()
                .unwrap()
                .record_evict(80 + i, i as usize, None, None)
                .unwrap();
        }
        pool.prepare_private_segment(&mut states, 81, &[], &[]);
        states.record_demote(81, 16, 16, false, 1, &[], &[]);
        pool.prepare_private_segment(&mut states, 82, &[], &[]);
        assert_eq!(pool.l2_cached_blocks(), 4);
        assert_eq!(pool.take_evict_ops().len(), 1);
        let read = states.plan_promote(81, 1).unwrap();
        pool.prepare_private_segment(&mut states, 82, &[], &[]);
        assert_eq!(pool.l2_cached_blocks(), 4);
        // A mirror still being read cannot be used to pay for a demotion.
        pool.prepare_private_segment(&mut states, 82, &[read], &[]);
        assert_eq!(pool.l2_cached_blocks(), 2);
    }

    #[test]
    fn a_host_only_state_survives_eviction_of_its_kv_to_history() {
        let (mut p, mut st) = small();
        st.record_demote(11, 16, 16, false, 1, &[], &[]);
        st.plan_promote(11, 1).unwrap();
        st.set_l1_mirror(11, false);
        let l = p.hicache_mut().unwrap();
        l.record_evict(1, 0, None, None).unwrap();
        l.record_evict(11, 0, None, None).unwrap();
        p.prepare_history_segment(&mut st, &[], &[]);
        assert!(st.contains(11));
        let l = p.hicache_mut().unwrap();
        l.record_evict(12, 0, None, None).unwrap();
        // End the batch before reacting to pressure. The next owner
        // has a row available and must not shed a private slot.
        assert!(p.take_evict_ops().is_empty());
        p.hicache_mut()
            .unwrap()
            .record_evict(13, 1, None, None)
            .unwrap();
        p.prepare_history_segment(&mut st, &[], &[]);
        assert!(st.contains(11));
    }

    #[test]
    fn outdated_state_respects_the_physical_segment_budget() {
        let (mut p, mut st) = small();
        for id in 0..4 {
            p.hicache_mut()
                .unwrap()
                .record_evict(80 + id, id as usize, None, None)
                .unwrap();
        }
        // One unused state slot number, but its memory is holding history.
        assert!(!st.takes_outdated(9, &[], &[]));
        assert_eq!(st.spare_slots(), 0);
        st.outdate(80);
        let busy = StateL2DemoteOp {
            ahead: false,
            block_hash: 80,
            src_l1_slot: 0,
            l2_state_slot: 0,
        };
        assert!(!st.takes_outdated(9, &[], &[busy]));
        st.set_protected_hash(Some(80));
        assert!(!st.takes_outdated(9, &[], &[]));
        st.set_protected_hash(None);
        assert!(st.takes_outdated(9, &[], &[]));
        assert_eq!(st.spare_slots(), 1);
        p.prepare_private_segment(&mut st, 9, &[], &[]);
        assert!((80..84).all(|h| p.hicache().unwrap().contains(h)));
        assert!(p.take_evict_ops().is_empty());
        let (op, _) = st.record_demote(9, 16, 16, false, 1, &[], &[]);
        assert_eq!(op.unwrap().l2_state_slot, 0);
    }

    #[test]
    fn pending_kv_write_only_blocks_a_stripe_cut() {
        let (mut p, mut st) = small();
        let l = p.hicache_mut().unwrap();
        for i in 0..3 {
            l.record_evict(i, i as usize, None, None).unwrap();
        }
        let op = l.record_evict(3, 3, None, None).unwrap();
        p.requeue_evict_ops(&[op]);
        let write = StateL2DemoteOp {
            ahead: true,
            block_hash: 80,
            src_l1_slot: 0,
            l2_state_slot: 0,
        };
        p.prepare_private_segment(&mut st, 9, &[], &[write]);
        assert!(st.contains(80));
        p.prepare_private_segment(&mut st, 9, &[], &[]);
        assert!(!st.contains(80));
        assert_eq!(p.l2_cached_blocks(), 4);
        assert_eq!(p.take_evict_ops(), [op]);
    }

    #[test]
    fn checkpointed_stripe_is_not_disposable() {
        let (mut p, mut st) = small();
        let l = p.hicache_mut().unwrap();
        for i in 0..3 {
            l.record_evict(80 + i, i as usize, None, None).unwrap();
        }
        assert!(l.attach_gdn_snapshot(82, 1, None));
        p.prepare_private_segment(&mut st, 99, &[], &[]);
        assert!(p.hicache().unwrap().contains(82));
        assert!(p.take_evict_ops().is_empty());
    }

    #[test]
    fn failed_parent_excludes_both_evicted_children() {
        let mut l = L2HostHiCache::new(6 * 64, 64).with_dcp_size(2);
        l.enable_stripes(3, 3);
        l.record_evict(9, 5, Some(3), None).unwrap();
        l.record_evict(1, 1, None, None).unwrap();
        l.record_evict(3, 3, None, None).unwrap();
        l.note_leaf_pop(7, None, false);
        l.note_leaf_pop(1, Some(0), true);
        // Another checkpoint can be attached between two rounds of pops
        // in the same dispatch. The parent is still resident at this point.
        assert!(l.attach_gdn_snapshot(9, 3, None));
        l.note_leaf_pop(3, Some(0), true);
        l.note_leaf_pop(0, None, false);
        assert!(!l.attach_gdn_snapshot(1, 1, None));
        assert!(!l.attach_gdn_snapshot(3, 3, None));
        assert!(l.has_gdn_snapshot(9));
    }
}

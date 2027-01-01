// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Decoupled L2 CPU Warm Prefix-State Tier (`L2StateCache`).
//
// Implements Premix (`RadixGraph`) L1-KV / L2-State decoupling with zero-copy mirroring:
//   - When GPU L1 prefix state slots fill while GPU KV still has ample free capacity, state
//     snapshots demote independently into L2 CPU pinned RAM (`StateL2DemoteOp`) WITHOUT
//     unit-evicting 30K-100K warm GPU KV blocks.
//   - Promoted states (`StateL2PromoteOp`) keep their clean mirror in L2 so a subsequent L1
//     eviction is an O(1) zero-copy metadata transition (`zero_copy_demotes`).
//   - Eviction within L2 uses the shared MARCONI / FlashStates GreedyDual-Size + Aging score
//     (`prefill_cost_units`), only triggering true `UnifiedRadixCache` detachment when L2 itself
//     evicts an entry.

use std::collections::{HashMap, VecDeque};

use crate::prefix_policy::prefill_cost_units;

/// Async D2H operation demoting a GPU L1 prefix state slot into a bounded L2 CPU host state slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateL2DemoteOp {
    pub block_hash: u64,
    pub src_l1_slot: usize,
    pub l2_state_slot: usize,
    /// The slot is free only from the next step on, so this one need not wait for the copy.
    pub ahead: bool,
}

/// Async H2D operation promoting a warm L2 CPU host state into a freshly allocated GPU L1 slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateL2PromoteOp {
    pub block_hash: u64,
    pub l2_state_slot: usize,
    pub dst_l1_slot: usize,
}

/// Telemetry snapshot for [`L2StateCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct L2StateMetrics {
    pub capacity: usize,
    pub used: usize,
    pub demotes: u64,
    pub zero_copy_demotes: u64,
    pub promotes: u64,
    pub hits: u64,
    pub evictions: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2StateEntry {
    pub l2_state_slot: usize,
    pub token_count: usize,
    pub rebuild_tokens: usize,
    pub is_fork: bool,
    pub hit_count: u32,
    pub lru_tick: u64,
    pub cost_priority: f64,
    /// True when the state is mirrored in GPU L1 (still resident in L1); false when L2 is the
    /// sole remaining owner of this state anchor (`L2HostOnly`).
    pub mirrored_in_l1: bool,
    /// As [`crate::HybridPrefixEntry::turn_end`].
    pub turn_end: bool,
    /// The next turn of its conversation has a state of its own: this one goes first.
    pub outdated: bool,
}

/// Bounded L2 CPU warm prefix-state directory decoupled from L2 KV eviction.
pub struct L2StateCache {
    segments: Option<crate::hicache::Segments>,
    paid: Vec<bool>,
    capacity: usize,
    free_slots: VecDeque<usize>,
    entries: HashMap<u64, L2StateEntry>,
    tick: u64,
    aging_clock: f64,
    protected_hash: Option<u64>,
    demotes: u64,
    zero_copy_demotes: u64,
    promotes: u64,
    hits: u64,
    evictions: u64,
}

impl L2StateCache {
    pub fn share_segments(&mut self, budget: crate::hicache::Segments) {
        self.paid = (0..self.capacity).map(|i| i == 0).collect();
        self.segments = Some(budget);
    }
    pub fn new(capacity: usize) -> Self {
        let free_slots = (0..capacity).collect();
        Self {
            capacity,
            segments: None,
            paid: Vec::new(),
            free_slots,
            entries: HashMap::with_capacity(capacity.min(4096)),
            tick: 0,
            aging_clock: 0.0,
            protected_hash: None,
            demotes: 0,
            zero_copy_demotes: 0,
            promotes: 0,
            hits: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn contains(&self, block_hash: u64) -> bool {
        self.entries.contains_key(&block_hash)
    }

    #[inline]
    pub fn get(&self, block_hash: u64) -> Option<&L2StateEntry> {
        self.entries.get(&block_hash)
    }

    #[inline]
    pub fn metrics(&self) -> L2StateMetrics {
        L2StateMetrics {
            capacity: self.capacity,
            used: self.entries.len(),
            demotes: self.demotes,
            zero_copy_demotes: self.zero_copy_demotes,
            promotes: self.promotes,
            hits: self.hits,
            evictions: self.evictions,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Records an L1 GPU state eviction demoting into L2 CPU host memory.
    ///
    /// Returns `(demote_dma_op, truly_evicted)`:
    /// - If `block_hash` is already cleanly mirrored in L2, transitions `mirrored_in_l1 = false`
    ///   with **zero PCIe D2H copy** (`demote_dma_op == None`).
    /// - Otherwise allocates an L2 slot (evicting the lowest MARCONI-cost entry when full) and
    ///   emits `Some(StateL2DemoteOp)`. When an unmirrored cold entry is evicted from slot `s`,
    ///   `truly_evicted` returns `Some((victim_hash, Some(s)))` so callers with an active
    ///   `L2HostHiCache` can spill both its KV blocks and its already-host-resident state snapshot
    ///   from `HostStateSlab[s]` into `L2HostHiCache` before the demote overwrites `s`.
    ///   In the shared pool, a superseded victim instead returns `(victim_hash, None)` with the new
    ///   demotion. Detach its anchor without saving an obsolete checkpoint.
    /// - When `capacity == 0` or every L2 slot is pinned by `reads`/`pending_demotes` in this step,
    ///   returns `(None, Some((block_hash, None)))` so the caller can fall back to direct GPU
    ///   offload/reclaim of the incoming `block_hash`.
    ///
    /// `reads` are the promotions and `pending_demotes` are the demotions planned for this step
    /// that have not run yet; slots referenced by either are never given out here.
    #[allow(clippy::too_many_arguments)]
    pub fn record_demote(
        &mut self,
        block_hash: u64,
        token_count: usize,
        rebuild_tokens: usize,
        is_fork: bool,
        src_l1_slot: usize,
        reads: &[StateL2PromoteOp],
        pending_demotes: &[StateL2DemoteOp],
    ) -> (Option<StateL2DemoteOp>, Option<(u64, Option<usize>)>) {
        if self.capacity == 0 {
            return (None, Some((block_hash, None)));
        }
        let t = self.next_tick();
        let clock = self.aging_clock;
        if let Some(existing) = self.entries.get_mut(&block_hash) {
            existing.mirrored_in_l1 = false;
            existing.token_count = existing.token_count.max(token_count);
            existing.rebuild_tokens = existing.rebuild_tokens.max(rebuild_tokens);
            existing.is_fork |= is_fork;
            existing.outdated = false;
            existing.lru_tick = t;
            existing.cost_priority = clock
                + prefill_cost_units(
                    existing.rebuild_tokens,
                    existing.is_fork,
                    existing.hit_count,
                );
            self.zero_copy_demotes = self.zero_copy_demotes.saturating_add(1);
            return (None, None);
        }

        let mut evicted: Option<(u64, Option<usize>)> = None;
        let idle = |slot: usize| {
            reads.iter().all(|r| r.l2_state_slot != slot)
                && pending_demotes.iter().all(|d| d.l2_state_slot != slot)
        };
        let free = if let Some(b) = &self.segments {
            let recycled = self
                .free_slots
                .iter()
                .position(|&s| self.paid[s] && idle(s));
            recycled.or_else(|| {
                let i = self.free_slots.iter().position(|&s| idle(s))?;
                if !b.take() {
                    return None;
                }
                self.paid[self.free_slots[i]] = true;
                Some(i)
            })
        } else {
            self.free_slots.iter().position(|&s| idle(s))
        };
        let l2_state_slot = match free.and_then(|i| self.free_slots.remove(i)) {
            Some(s) => s,
            None => {
                let Some((victim_hash, victim)) =
                    self.evict_one_by_cost(|_, e| idle(e.l2_state_slot))
                else {
                    return (None, Some((block_hash, None)));
                };
                // Only tell UnifiedRadixCache to detach/spill the anchor if the victim is NOT still
                // resident in GPU L1 (an entry mirrored in L1 keeps its live L1 anchor).
                if !victim.mirrored_in_l1 {
                    evicted = Some((
                        victim_hash,
                        (self.segments.is_none() || !victim.outdated)
                            .then_some(victim.l2_state_slot),
                    ));
                }
                victim.l2_state_slot
            }
        };

        let cost_priority =
            self.aging_clock + prefill_cost_units(rebuild_tokens.max(token_count), is_fork, 1);
        self.entries.insert(
            block_hash,
            L2StateEntry {
                l2_state_slot,
                token_count,
                rebuild_tokens: rebuild_tokens.max(token_count),
                is_fork,
                hit_count: 1,
                lru_tick: t,
                cost_priority,
                mirrored_in_l1: false,
                turn_end: false,
                outdated: false,
            },
        );
        self.demotes = self.demotes.saturating_add(1);
        (
            Some(StateL2DemoteOp {
                block_hash,
                src_l1_slot,
                l2_state_slot,
                ahead: false,
            }),
            evicted,
        )
    }

    /// Whether a state that its conversation's next turn has outdated can come in without pushing
    /// out one that may still be asked for.
    pub fn takes_outdated(
        &self,
        block_hash: u64,
        reads: &[StateL2PromoteOp],
        writes: &[StateL2DemoteOp],
    ) -> bool {
        if self.segments.is_none() {
            return !self.free_slots.is_empty()
                || self.contains(block_hash)
                || self.entries.values().any(|e| e.outdated);
        }
        if self.contains(block_hash) {
            return true;
        }
        // A free slot number may have given its memory back to history.
        let idle = |slot| {
            reads.iter().all(|r| r.l2_state_slot != slot)
                && writes.iter().all(|w| w.l2_state_slot != slot)
        };
        self.free_slots.iter().any(|&s| {
            idle(s)
                && self
                    .segments
                    .as_ref()
                    .is_none_or(|b| self.paid[s] || !b.empty())
        }) || self
            .entries
            .iter()
            .any(|(&h, e)| e.outdated && Some(h) != self.protected_hash && idle(e.l2_state_slot))
    }

    /// Slots that new states get without pushing out one that may still be asked for.
    pub fn spare_slots(&self) -> usize {
        let free = if let Some(b) = &self.segments {
            let paid = self.free_slots.iter().filter(|&&s| self.paid[s]).count();
            paid + (self.free_slots.len() - paid).min(b.available())
        } else {
            self.free_slots.len()
        };
        free + self.entries.values().filter(|e| e.outdated).count()
    }

    /// Marks a state as outdated: the next turn of its conversation has its own.
    pub fn outdate(&mut self, block_hash: u64) {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.outdated = true;
        }
    }

    /// As [`crate::HybridPrefixCache::note_turn_end`].
    pub fn note_turn_end(&mut self, block_hash: u64) {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.turn_end = true;
        }
    }

    /// Plans an H2D promotion from L2 CPU warm state into freshly allocated GPU `dst_l1_slot`.
    /// Leaves the clean host copy mirrored (`mirrored_in_l1 = true`) for O(1) future re-demotion.
    pub fn plan_promote(
        &mut self,
        block_hash: u64,
        dst_l1_slot: usize,
    ) -> Option<StateL2PromoteOp> {
        let t = self.next_tick();
        let clock = self.aging_clock;
        let entry = self.entries.get_mut(&block_hash)?;
        entry.mirrored_in_l1 = true;
        entry.outdated = false;
        entry.hit_count = entry.hit_count.saturating_add(1);
        entry.lru_tick = t;
        entry.cost_priority =
            clock + prefill_cost_units(entry.rebuild_tokens, entry.is_fork, entry.hit_count);
        let l2_state_slot = entry.l2_state_slot;
        self.promotes = self.promotes.saturating_add(1);
        self.hits = self.hits.saturating_add(1);
        Some(StateL2PromoteOp {
            block_hash,
            l2_state_slot,
            dst_l1_slot,
        })
    }

    /// Reverts a planned promotion when the surrounding L2 prefix restore rolled back before
    /// dispatching the GPU DMA op.
    pub fn rollback_promote(&mut self, block_hash: u64) {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.mirrored_in_l1 = false;
            entry.hit_count = entry.hit_count.saturating_sub(1);
        }
        self.promotes = self.promotes.saturating_sub(1);
        self.hits = self.hits.saturating_sub(1);
    }

    /// Finds the longest prefix inside `resident_hashes` (KV blocks already resident in GPU L1)
    /// that has a warm state snapshot in `L2StateCache`. Uses O(`entries.len()`) direct probing
    /// when `resident_hashes.len() > 2 * entries.len()`.
    pub fn lookup_longest_prefix(
        &self,
        resident_hashes: &[u64],
        block_size: usize,
    ) -> Option<(usize, u64, L2StateEntry)> {
        if self.entries.is_empty() || resident_hashes.is_empty() {
            return None;
        }
        if block_size > 0 && resident_hashes.len() > self.entries.len().saturating_mul(2) {
            let mut best: Option<(usize, u64, L2StateEntry)> = None;
            let mut all_aligned = true;
            for (&h, &e) in &self.entries {
                if e.token_count == 0 || !e.token_count.is_multiple_of(block_size) {
                    all_aligned = false;
                    break;
                }
                let m = e.token_count / block_size;
                if m >= 1
                    && m <= resident_hashes.len()
                    && resident_hashes[m - 1] == h
                    && best.is_none_or(|(bm, _, _)| m > bm)
                {
                    best = Some((m, h, e));
                }
            }
            if all_aligned {
                return best;
            }
        }
        (1..=resident_hashes.len()).rev().find_map(|m| {
            let h = resident_hashes[m - 1];
            self.entries.get(&h).copied().map(|e| (m, h, e))
        })
    }

    /// Invalidates `block_hash` when its underlying KV block is permanently evicted from GPU L1
    /// (and not promoted into L2 KV HiCache), reclaiming its host state slot immediately.
    pub fn invalidate(&mut self, block_hash: u64) -> bool {
        if let Some(removed) = self.entries.remove(&block_hash) {
            self.free_slots.push_back(removed.l2_state_slot);
            true
        } else {
            false
        }
    }

    /// KV eviction and attached restores bypass state promotion/demotion.
    pub fn set_l1_mirror(&mut self, hash: u64, resident: bool) {
        if self.segments.is_some()
            && let Some(entry) = self.entries.get_mut(&hash)
        {
            entry.mirrored_in_l1 = resident;
        }
    }

    // With no spare segment, reuse a paid slot before dropping a whole
    // history stripe. A private checkpoint without KV cannot be restored.
    pub(crate) fn prepare_demotion(
        &mut self,
        hash: u64,
        reads: &[StateL2PromoteOp],
        writes: &[StateL2DemoteOp],
        has_kv: impl Fn(u64) -> bool,
    ) -> bool {
        if self.contains(hash) || self.free_slots.iter().any(|&s| self.paid[s]) {
            return false;
        }
        let mut reusable = false;
        let mut stale = None;
        for (&h, e) in &self.entries {
            if Some(h) == self.protected_hash
                || reads.iter().any(|r| r.l2_state_slot == e.l2_state_slot)
                || writes.iter().any(|w| w.l2_state_slot == e.l2_state_slot)
            {
                continue;
            }
            if e.mirrored_in_l1 || e.outdated {
                reusable = true;
            } else if !has_kv(h) && stale.is_none_or(|(tick, _)| e.lru_tick < tick) {
                stale = Some((e.lru_tick, h));
            }
        }
        if let Some((_, h)) = stale {
            // Invalidation frees the paid slot without aging useful entries.
            self.invalidate(h);
            return false;
        }
        // record_demote already prefers outdated checkpoints and clean mirrors.
        !reusable && self.protected_hash.is_none() && !self.free_slots.is_empty()
    }

    // A clean mirror can disappear without touching the L1 anchor. Otherwise
    // only retire checkpoints whose KV has left both cache directories.
    pub(crate) fn yield_segment(
        &mut self,
        allowed: impl Fn(u64, &L2StateEntry) -> bool,
    ) -> Option<usize> {
        let (_, victim) = self.evict_one_by_cost(|h, e| e.l2_state_slot != 0 && allowed(h, e))?;
        let id = victim.l2_state_slot;
        self.free_slots.push_back(id);
        self.paid[id] = false;
        self.segments.as_ref()?.give();
        Some(id)
    }

    /// Protects `hash` from L2 eviction during an in-progress L1 slot allocation + promotion.
    #[inline]
    pub fn set_protected_hash(&mut self, hash: Option<u64>) {
        self.protected_hash = hash;
    }

    /// Remove the lowest-cost idle checkpoint, retaining its ownership metadata.
    fn evict_one_by_cost(
        &mut self,
        idle: impl Fn(u64, &L2StateEntry) -> bool,
    ) -> Option<(u64, L2StateEntry)> {
        let protected = self.protected_hash;
        let (&victim_hash, &victim_entry) = self
            .entries
            .iter()
            .filter(|&(&h, e)| Some(h) != protected && idle(h, e))
            .min_by(|(_, a), (_, b)| {
                // Outdated entries first, then those still mirrored in L1 (0 radix detachment),
                // then lowest MARCONI cost_priority, then oldest lru_tick.
                b.outdated
                    .cmp(&a.outdated)
                    .then_with(|| b.mirrored_in_l1.cmp(&a.mirrored_in_l1))
                    .then_with(|| a.cost_priority.total_cmp(&b.cost_priority))
                    .then_with(|| a.lru_tick.cmp(&b.lru_tick))
            })?;
        // An outdated one says nothing about what the others are worth by now.
        if victim_entry.cost_priority.is_finite() && !victim_entry.outdated {
            self.aging_clock = self.aging_clock.max(victim_entry.cost_priority);
        }
        self.entries.remove(&victim_hash);
        self.evictions = self.evictions.saturating_add(1);
        Some((victim_hash, victim_entry))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demote_promote_zero_copy_mirror_and_marconi_eviction() {
        let mut l2 = L2StateCache::new(2);
        // Demote short 4K prompt (slot 10) and long 64K prompt (slot 11).
        let (op_short, ev0) = l2.record_demote(0x100, 4096, 4096, false, 10, &[], &[]);
        assert!(ev0.is_none());
        let op_short = op_short.unwrap();
        assert_eq!(op_short.src_l1_slot, 10);
        assert_eq!(op_short.l2_state_slot, 0);

        let (op_long, ev1) = l2.record_demote(0x200, 65_536, 65_536, false, 11, &[], &[]);
        assert!(ev1.is_none());
        assert_eq!(op_long.unwrap().l2_state_slot, 1);

        // Promote long 64K prompt back to GPU L1 -> keeps clean mirror in L2!
        let prom = l2.plan_promote(0x200, 12).unwrap();
        assert_eq!(prom.l2_state_slot, 1);
        assert_eq!(prom.dst_l1_slot, 12);

        // Re-demoting 0x200 from L1 -> 0 PCIe bytes copied!
        let (re_op, re_ev) = l2.record_demote(0x200, 65_536, 65_536, false, 12, &[], &[]);
        assert!(re_op.is_none());
        assert!(re_ev.is_none());
        assert_eq!(l2.metrics().zero_copy_demotes, 1);

        // Demoting a 3rd 32K prompt must evict the low-FLOP 4K entry (0x100) from slot 0,
        // returning both its hash and host slot for zero-PCIe HiCache spillover!
        let (op3, evicted) = l2.record_demote(0x300, 32_768, 32_768, false, 13, &[], &[]);
        assert_eq!(evicted, Some((0x100, Some(0))));
        assert_eq!(op3.unwrap().l2_state_slot, 0);
        assert!(l2.contains(0x200));
        assert!(l2.contains(0x300));
        assert!(!l2.contains(0x100));
    }

    #[test]
    fn an_outdated_state_goes_first_and_never_pushes_out_another() {
        let mut l2 = L2StateCache::new(2);
        let demote = |l2: &mut L2StateCache, hash, tokens, slot| {
            l2.record_demote(hash, tokens, tokens, false, slot, &[], &[])
                .1
        };
        // A long conversation's turn that its next one has outdated, beside a short one's newest.
        assert!(l2.takes_outdated(0x100, &[], &[]));
        assert_eq!(demote(&mut l2, 0x100, 65_536, 1), None);
        assert_eq!(l2.spare_slots(), 1);
        l2.outdate(0x100);
        assert_eq!(l2.spare_slots(), 2, "one free, one outdated");
        assert_eq!(demote(&mut l2, 0x200, 4096, 2), None);
        // It would cost the most to compute again, and nobody will ask for it.
        assert!(l2.takes_outdated(0x300, &[], &[]));
        assert_eq!(demote(&mut l2, 0x300, 4096, 3), Some((0x100, Some(0))));
        // Two are left that are needed: no other outdated one comes in.
        assert!(!l2.takes_outdated(0x400, &[], &[]));
        assert_eq!(l2.spare_slots(), 0);
        assert!(l2.takes_outdated(0x300, &[], &[]), "it is there already");
        // Asked for again, it counts like any other.
        l2.outdate(0x300);
        assert!(l2.plan_promote(0x300, 5).is_some());
        assert!(!l2.takes_outdated(0x400, &[], &[]));
    }

    #[test]
    fn longest_prefix_lookup_handles_large_resident_slices_and_invalidation() {
        let mut l2 = L2StateCache::new(4);
        let hashes: Vec<u64> = (1..=64).collect();
        let _ = l2.record_demote(hashes[15], 16 * 16, 16 * 16, true, 1, &[], &[]);
        let _ = l2.record_demote(hashes[47], 48 * 16, 48 * 16, false, 2, &[], &[]);

        let (matched, h, _) = l2.lookup_longest_prefix(&hashes, 16).unwrap();
        assert_eq!(matched, 48);
        assert_eq!(h, hashes[47]);

        assert!(l2.invalidate(hashes[47]));
        let (matched2, h2, _) = l2.lookup_longest_prefix(&hashes, 16).unwrap();
        assert_eq!(matched2, 16);
        assert_eq!(h2, hashes[15]);
    }

    #[test]
    fn a_slot_a_planned_promotion_or_demotion_still_uses_is_not_given_out() {
        let mut l2 = L2StateCache::new(2);
        let _ = l2.record_demote(1, 4096, 4096, false, 10, &[], &[]);
        let _ = l2.record_demote(2, 65_536, 65_536, false, 11, &[], &[]);
        let up = l2.plan_promote(1, 12).unwrap();
        assert_eq!(up.l2_state_slot, 0);

        // Entry 1 has a copy on the GPU again and is the cheaper one, but its slot is still read.
        let (down, gone) = l2.record_demote(3, 4096, 4096, false, 13, &[up], &[]);
        let d3 = down.unwrap();
        assert_eq!((d3.l2_state_slot, gone), (1, Some((2, Some(1)))));
        // Same step: slot 0 is read by `up` and slot 1 is written by `d3` -> cannot reuse either!
        let (down_blocked, fallback) = l2.record_demote(99, 4096, 4096, false, 16, &[up], &[d3]);
        assert!(down_blocked.is_none());
        assert_eq!(fallback, Some((99, None)));
        // Freed or not, slot 0 still waits for `up`.
        assert!(l2.invalidate(1));
        let (down, gone) = l2.record_demote(4, 4096, 4096, false, 14, &[up], &[]);
        assert_eq!((down.unwrap().l2_state_slot, gone), (1, Some((3, Some(1)))));
        let (down, gone) = l2.record_demote(5, 4096, 4096, false, 15, &[], &[]);
        assert_eq!((down.unwrap().l2_state_slot, gone), (0, None));
    }
}

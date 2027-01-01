// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L3 NVMe Direct KV Backing Store Metadata Directory (`KvBackingStore`).
//
// Extends the 2-tier L1 VRAM <-> L2 Host HiCache hierarchy to a bounded L3 NVMe tier with
// O(1) generation-tracked LRU eviction, zero device dependencies, and explicit IO transfer ops.

use std::collections::{HashMap, VecDeque};

use crate::backing::KvBackingStore;

/// Transfer plan for spilling one evicted L2 Host KV block down to L3 NVMe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L3NvmeDemoteOp {
    pub block_hash: u64,
    pub src_l2_slot: usize,
    pub dst_l3_slot: usize,
}

/// Transfer plan for promoting one warm L3 NVMe KV block back into L2 Host RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L3NvmePromoteOp {
    pub block_hash: u64,
    pub src_l3_slot: usize,
    pub dst_l2_slot: usize,
}

/// Residency and hit/miss telemetry for [`L3NvmeKvCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct L3NvmeMetrics {
    pub blocks_stored: usize,
    pub bytes_used: usize,
    pub max_bytes: usize,
    pub demote_writes: u64,
    pub promote_hits: u64,
    pub promote_misses: u64,
    pub evictions: u64,
}

#[derive(Debug, Clone, Copy)]
struct L3SlotEntry {
    slot_id: usize,
    generation: u64,
    pinned: u32,
}

/// Bounded L3 NVMe content-addressed KV block directory implementing [`KvBackingStore`].
#[derive(Debug)]
pub struct L3NvmeKvCache {
    max_bytes: usize,
    bytes_per_block: usize,
    max_slots: usize,
    entries: HashMap<u64, L3SlotEntry>,
    free_slots: Vec<usize>,
    lru: VecDeque<(u64, u64)>,
    next_gen: u64,
    metrics: L3NvmeMetrics,
}

impl L3NvmeKvCache {
    pub fn new(max_bytes: usize, bytes_per_block: usize) -> Self {
        let max_slots = max_bytes.checked_div(bytes_per_block).unwrap_or(0);
        let free_slots = (0..max_slots).rev().collect();
        Self {
            max_bytes,
            bytes_per_block,
            max_slots,
            entries: HashMap::with_capacity(max_slots.min(65_536)),
            free_slots,
            lru: VecDeque::with_capacity(max_slots.min(65_536)),
            next_gen: 1,
            metrics: L3NvmeMetrics {
                max_bytes,
                ..L3NvmeMetrics::default()
            },
        }
    }

    #[inline]
    pub fn metrics(&self) -> L3NvmeMetrics {
        self.metrics
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_slots > 0
    }

    /// Allocates or refreshes an L3 slot for `block_hash` evicted from `src_l2_slot`.
    pub fn plan_demote(&mut self, block_hash: u64, src_l2_slot: usize) -> Option<L3NvmeDemoteOp> {
        if self.max_slots == 0 {
            return None;
        }
        if self.entries.contains_key(&block_hash) {
            let g = self.bump_gen();
            let slot = {
                let existing = self.entries.get_mut(&block_hash)?;
                existing.generation = g;
                existing.slot_id
            };
            self.lru.push_back((block_hash, g));
            return Some(L3NvmeDemoteOp {
                block_hash,
                src_l2_slot,
                dst_l3_slot: slot,
            });
        }

        let dst_l3_slot = self.alloc_or_evict_slot()?;
        let g = self.bump_gen();
        self.entries.insert(
            block_hash,
            L3SlotEntry {
                slot_id: dst_l3_slot,
                generation: g,
                pinned: 0,
            },
        );
        self.lru.push_back((block_hash, g));
        self.metrics.blocks_stored = self.entries.len();
        self.metrics.bytes_used = self.entries.len().saturating_mul(self.bytes_per_block);
        self.metrics.demote_writes = self.metrics.demote_writes.saturating_add(1);
        Some(L3NvmeDemoteOp {
            block_hash,
            src_l2_slot,
            dst_l3_slot,
        })
    }

    /// Plans promotion of `block_hash` into `dst_l2_slot` and refreshes its LRU recency.
    pub fn plan_promote(&mut self, block_hash: u64, dst_l2_slot: usize) -> Option<L3NvmePromoteOp> {
        let slot_id = match self.entries.get(&block_hash) {
            Some(e) => e.slot_id,
            None => {
                self.metrics.promote_misses = self.metrics.promote_misses.saturating_add(1);
                return None;
            }
        };
        let g = self.bump_gen();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.generation = g;
        }
        self.lru.push_back((block_hash, g));
        self.metrics.promote_hits = self.metrics.promote_hits.saturating_add(1);
        Some(L3NvmePromoteOp {
            block_hash,
            src_l3_slot: slot_id,
            dst_l2_slot,
        })
    }

    pub fn pin(&mut self, block_hash: u64) -> bool {
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.pinned = e.pinned.saturating_add(1);
            true
        } else {
            false
        }
    }

    pub fn unpin(&mut self, block_hash: u64) {
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.pinned = e.pinned.saturating_sub(1);
        }
    }

    /// Removes a stale `block_hash` (e.g. after backend L3 eviction/miss) and reclaims its slot.
    pub fn invalidate(&mut self, block_hash: u64) -> bool {
        let Some(removed) = self.entries.remove(&block_hash) else {
            return false;
        };
        self.free_slots.push(removed.slot_id);
        self.metrics.blocks_stored = self.entries.len();
        self.metrics.bytes_used = self.entries.len().saturating_mul(self.bytes_per_block);
        true
    }

    fn bump_gen(&mut self) -> u64 {
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        g
    }

    fn alloc_or_evict_slot(&mut self) -> Option<usize> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        let mut scanned = 0usize;
        let limit = self.lru.len();
        while scanned < limit {
            scanned += 1;
            let (hash, gen_id) = self.lru.pop_front()?;
            match self.entries.get(&hash) {
                Some(e) if e.generation == gen_id && e.pinned == 0 => {
                    let evicted = self.entries.remove(&hash)?;
                    self.metrics.evictions = self.metrics.evictions.saturating_add(1);
                    self.metrics.blocks_stored = self.entries.len();
                    self.metrics.bytes_used =
                        self.entries.len().saturating_mul(self.bytes_per_block);
                    return Some(evicted.slot_id);
                }
                Some(e) if e.generation == gen_id && e.pinned > 0 => {
                    self.lru.push_back((hash, gen_id));
                }
                _ => {}
            }
        }
        None
    }
}

impl KvBackingStore for L3NvmeKvCache {
    #[inline]
    fn tier_name(&self) -> &'static str {
        "l3_nvme"
    }

    #[inline]
    fn capacity_slots(&self) -> usize {
        self.max_slots
    }

    #[inline]
    fn used_slots(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    fn used_bytes(&self) -> usize {
        self.metrics.bytes_used
    }

    #[inline]
    fn contains_hash(&self, block_hash: u64) -> bool {
        self.entries.contains_key(&block_hash)
    }

    #[inline]
    fn slot_of_hash(&self, block_hash: u64) -> Option<usize> {
        self.entries.get(&block_hash).map(|e| e.slot_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l3_nvme_lru_demote_promote_and_pin() {
        let mut l3 = L3NvmeKvCache::new(3 * 1024, 1024);
        assert_eq!(l3.tier_name(), "l3_nvme");
        assert_eq!(l3.capacity_slots(), 3);

        let d1 = l3.plan_demote(10, 0).unwrap();
        let d2 = l3.plan_demote(20, 1).unwrap();
        let d3 = l3.plan_demote(30, 2).unwrap();
        assert_eq!(l3.used_slots(), 3);
        assert_eq!(l3.slot_of_hash(10), Some(d1.dst_l3_slot));

        // Pin block 10 and touch block 20 so block 30 is NOT evicted before unpinned oldest.
        assert!(l3.pin(10));
        assert!(l3.plan_promote(20, 9).is_some());
        assert_eq!(l3.metrics().promote_hits, 1);

        // Next demote must evict block 30 (since 10 is pinned and 20 was promoted recently).
        let d4 = l3.plan_demote(40, 3).unwrap();
        assert_eq!(d4.dst_l3_slot, d3.dst_l3_slot);
        assert!(l3.contains_hash(10));
        assert!(l3.contains_hash(20));
        assert!(!l3.contains_hash(30));
        assert!(l3.contains_hash(40));
        assert_eq!(l3.metrics().evictions, 1);
        let _ = d2;

        // Invalidating a stale hash reclaims its slot immediately without bumping evictions.
        assert!(l3.invalidate(20));
        assert!(!l3.contains_hash(20));
        assert!(!l3.invalidate(20));
        assert_eq!(l3.used_slots(), 2);
        assert_eq!(l3.used_bytes(), 2 * 1024);
        assert!(l3.plan_demote(50, 4).is_some());
        assert_eq!(l3.used_slots(), 3);
        assert_eq!(l3.metrics().evictions, 1);
    }
}

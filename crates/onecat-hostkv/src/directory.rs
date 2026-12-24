// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Host RAM that prefix snapshots need beside their payload.
//!
//! Every rank keeps an index record for every global block, whoever owns the KV. The
//! coordinator keeps one more per block and a whole key chain per endpoint, once for all
//! ranks. Both follow from the payload cap, so the planner takes them out of the optional
//! snapshot RAM and never out of the active blocks. Record tables are allocated at that
//! size once: they have no growth peak.

use std::ops::Index;

use crate::layout::{Layout, align_up, largest_fit};
use crate::prefix::{COPY_DEPTH, RECORD_ENTRY_BYTES};

/// Entry of a rank's record table. The snapshot store checks its own type against this.
pub const RANK_ENTRY_BYTES: u64 = 32;
/// Slab headers, their lists in the store and in both batches, and allocator overhead.
pub const SLAB_META_BYTES: u64 = 512;
/// Slabs a store may always have, beyond twice the full ones that its cap can hold.
pub const SPARE_SLABS: u64 = 16;
/// A full slab of small records is larger than this: twice as many pages never pad more.
const MIN_FULL_SLAB: u64 = crate::store::SLAB_BYTES as u64 / 2;
/// Record on a slab page, and one ID on its way to the save thread.
const RANK_PAGE_BYTES: u64 = 8 + 8;
/// Retired IDs: a doubling `Vec` while it moves, and the copy that all ranks share.
const RETIRED_BYTES: u64 = 3 * 8 + 8;
/// Per endpoint besides the key chain, including old and new hash tables during
/// growth and the terminal key queued on removal (at most 24 B per key).
const ENDPOINT_BYTES: u64 = 1024;
/// Each outstanding pair carries (block, record) IDs. Only the job running
/// on each thread also holds leases, runs and, for a save, slots.
const RANK_TRANSFER_BYTES: u64 = COPY_DEPTH as u64 * 2 * 16 + 2 * (24 + 40) + 32;
const SHARED_TRANSFER_BYTES: u64 = 192;
/// State pieces of both batches, a paged draft window included.
const RANK_FIXED_BYTES: u64 = 1 << 20;

/// The payload cap counts whole pages of this size.
const GRANULE: u64 = crate::store::HOST_PAGE_BYTES as u64;

const fn slots(capacity: usize) -> usize {
    // One in five stays empty, and at least one, which ends every probe.
    capacity.saturating_add(capacity / 4).saturating_add(1)
}

const fn table_bytes(capacity: u64, entry: u64) -> u64 {
    slots(capacity as usize) as u64 * entry
}

impl Layout {
    /// Bound of all RAM per rank beside `payload` bytes of slabs, with the coordinator's
    /// share split over the ranks. `state` is one checkpoint without its index.
    pub fn snapshot_metadata(&self, payload: u64, state: u64) -> u64 {
        if payload == 0 {
            return 0;
        }
        let tp = self.geometry.tp;
        // A record is on a slab page of its own on every rank.
        let blocks = payload / self.geometry.index_block_bytes().max(1);
        let states = payload / state.max(1);
        let records = blocks + states;
        let slabs = 2 * (payload / MIN_FULL_SLAB + states + 1) + SPARE_SLABS;
        let chain = self.context_pages();
        let rank = table_bytes(records, RANK_ENTRY_BYTES)
            + records * RANK_PAGE_BYTES
            + slabs * SLAB_META_BYTES
            + chain * RANK_TRANSFER_BYTES
            + RANK_FIXED_BYTES * COPY_DEPTH as u64;
        let shared = table_bytes(blocks, RECORD_ENTRY_BYTES)
            + records * RETIRED_BYTES
            + states * (chain * 8 + ENDPOINT_BYTES)
            + chain * SHARED_TRANSFER_BYTES * COPY_DEPTH as u64;
        rank + shared.div_ceil(tp)
    }

    /// A mapped state needs a key chain and an endpoint, but no slab or
    /// additional index room. Allow one header per rank for the segment
    /// lists and their ID maps, including growth.
    pub fn mapped_metadata(&self, count: u64) -> u64 {
        count
            * (SLAB_META_BYTES
                + (self.context_pages() * 8 + ENDPOINT_BYTES + RETIRED_BYTES)
                    .div_ceil(self.geometry.tp))
    }

    pub(crate) fn slab_capacity(&self, room: u64, state: u64) -> u64 {
        let fits = |payload| payload + self.snapshot_metadata(payload, state) <= room;
        GRANULE * largest_fit(room / GRANULE, |n| fits(n * GRANULE))
    }

    /// Largest slab payload that fits `room` bytes per rank together with its metadata.
    /// Zero if that cannot hold the smallest endpoint, one block and its state: nothing is
    /// saved then.
    pub fn snapshot_payload(&self, room: u64, state: u64) -> u64 {
        let payload = self.slab_capacity(room, state);
        // State and index records never share a slab, so each rounds up by itself.
        let first = align_up(state, GRANULE) + align_up(self.geometry.index_block_bytes(), GRANULE);
        if payload < first { 0 } else { payload }
    }
}

/// Hash table of a fixed capacity. `HashMap` doubles, with both tables alive, once removals
/// used up its free slots, however few entries it has. This one closes the gap instead.
pub struct Table<V> {
    slots: Vec<Option<(u64, V)>>,
    capacity: usize,
    len: usize,
}

impl<V> Table<V> {
    /// `None` if the host cannot provide the memory.
    pub fn new(capacity: usize) -> Option<Self> {
        let n = slots(capacity);
        let mut slots = Vec::new();
        slots.try_reserve_exact(n).ok()?;
        slots.resize_with(n, || None);
        Some(Self {
            slots,
            capacity,
            len: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn allocated_bytes(&self) -> usize {
        self.slots.capacity() * size_of::<Option<(u64, V)>>()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn home(&self, key: u64) -> usize {
        // Record IDs count up. Spread them, then scale to the table.
        let hash = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((u128::from(hash) * self.slots.len() as u128) >> 64) as usize
    }

    fn next(&self, slot: usize) -> usize {
        if slot + 1 == self.slots.len() {
            0
        } else {
            slot + 1
        }
    }

    /// Steps from slot `a` forward to slot `b`.
    fn distance(&self, a: usize, b: usize) -> usize {
        if b >= a {
            b - a
        } else {
            b + self.slots.len() - a
        }
    }

    /// The slot of `key`, or the empty one that ends its probe.
    fn find(&self, key: u64) -> Result<usize, usize> {
        let mut slot = self.home(key);
        while let Some((k, _)) = &self.slots[slot] {
            if *k == key {
                return Ok(slot);
            }
            slot = self.next(slot);
        }
        Err(slot)
    }

    pub fn contains_key(&self, key: &u64) -> bool {
        self.find(*key).is_ok()
    }

    pub fn get(&self, key: &u64) -> Option<&V> {
        let slot = self.find(*key).ok()?;
        self.slots[slot].as_ref().map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &u64) -> Option<&mut V> {
        let slot = self.find(*key).ok()?;
        self.slots[slot].as_mut().map(|(_, v)| v)
    }

    /// False, without a change, if a new key exceeds the capacity.
    #[must_use]
    pub fn insert(&mut self, key: u64, value: V) -> bool {
        let slot = match self.find(key) {
            Ok(slot) => slot,
            Err(_) if self.len == self.capacity => return false,
            Err(slot) => {
                self.len += 1;
                slot
            }
        };
        self.slots[slot] = Some((key, value));
        true
    }

    pub fn remove(&mut self, key: &u64) -> Option<V> {
        let mut hole = self.find(*key).ok()?;
        let (_, value) = self.slots[hole].take()?;
        self.len -= 1;
        // Pull back every later entry of the run whose probe would now stop at the hole.
        let mut slot = self.next(hole);
        while let Some((k, _)) = &self.slots[slot] {
            if self.distance(self.home(*k), slot) >= self.distance(hole, slot) {
                self.slots.swap(hole, slot);
                hole = slot;
            }
            slot = self.next(slot);
        }
        Some(value)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.slots.iter().flatten().map(|(_, v)| v)
    }
}

impl<V> Index<&u64> for Table<V> {
    type Output = V;

    fn index(&self, key: &u64) -> &V {
        match self.get(key) {
            Some(value) => value,
            None => panic!("no record {key}"),
        }
    }
}

#[cfg(test)]
#[path = "directory_tests.rs"]
mod tests;

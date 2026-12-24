// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Pageable RAM records behind Host KV prefix endpoints.
//!
//! A slab stores fixed-size pages as `stripes` equal parts, so one index page keeps its
//! layers apart: part `s` of page `p` starts at `(s * capacity + p) * width`. A batch
//! holds an `Arc` for every slab it touches. Only idle slabs are grown, emptied or
//! released, so a copy can never observe a layout other than the one it planned for.

use std::cmp::Reverse;
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use std::io::{Error, Result};

use crate::directory::{RANK_ENTRY_BYTES, SPARE_SLABS, Table};

/// Allocation granule. The cap counts whole granules, including holes and padding.
pub(crate) const HOST_PAGE_BYTES: usize = 4096;
pub(crate) const SLAB_BYTES: usize = 1024 * 1024;
/// Upper bound of transient payload above the cap: a slab being filled beside the one it
/// replaces.
pub const PACK_BYTES: usize = 2 * SLAB_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    State,
    Index,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Slot {
    slab: usize,
    pub page: usize,
}

/// Page payload split into equal stripes (index layers). States use one stripe.
#[derive(Clone, Copy, Debug)]
pub struct PageShape {
    bytes: usize,
    stripes: usize,
    /// Pages of a full slab. No smaller slab stores a page in fewer bytes, so merging
    /// slabs into full ones never adds padding, however many are merged.
    full: usize,
}

impl PageShape {
    pub fn new(bytes: usize, stripes: usize) -> Result<Self> {
        Self::within(SLAB_BYTES, bytes, stripes)
    }

    fn within(slab: usize, bytes: usize, stripes: usize) -> Result<Self> {
        if stripes == 0 || !bytes.is_multiple_of(stripes) {
            return Err(Error::other(format!(
                "Host KV record of {bytes} B does not split into {stripes} stripes"
            )));
        }
        // Least padding per page, then the largest.
        let full = (1..=slab.checked_div(bytes).unwrap_or(1).max(1))
            .min_by(|&a, &b| {
                let (pad_a, pad_b) = (rounded(a * bytes) * b, rounded(b * bytes) * a);
                pad_a.cmp(&pad_b).then(b.cmp(&a))
            })
            .unwrap_or(1);
        Ok(Self {
            bytes,
            stripes,
            full,
        })
    }

    fn width(self) -> usize {
        self.bytes / self.stripes
    }

    fn stripe(self, capacity: usize, page: usize, stripe: usize) -> std::ops::Range<usize> {
        let from = (stripe * capacity + page) * self.width();
        from..from + self.width()
    }

    fn slab_bytes(self, pages: usize) -> usize {
        rounded(pages * self.bytes)
    }

    /// Smallest capacity covering `pages` once its bytes are rounded up.
    fn capacity(self, pages: usize) -> usize {
        self.slab_bytes(pages)
            .checked_div(self.bytes)
            .unwrap_or(pages)
            .min(self.full)
    }

    /// Packed footprint including padding on each slab. A candidate in the
    /// planner's search may be larger than the address space.
    pub fn packed_bytes(self, pages: u64) -> u128 {
        let full = self.full as u64;
        u128::from(pages / full) * self.slab_bytes(self.full) as u128
            + self.slab_bytes((pages % full) as usize) as u128
    }

    fn cost(self, pages: usize) -> usize {
        self.packed_bytes(pages as u64) as usize
    }
}

fn rounded(bytes: usize) -> usize {
    bytes.next_multiple_of(HOST_PAGE_BYTES)
}

/// Fails instead of aborting when the host cannot provide the pages. Writing the zeros
/// is the first touch, so this belongs on the copy thread and outside the store lock.
pub(crate) fn zeroed(bytes: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(bytes)
        .map_err(|e| Error::other(format!("allocate {bytes} B of Host KV prefix RAM: {e}")))?;
    buf.resize(bytes, 0);
    Ok(buf)
}

pub(crate) struct Slab {
    data: RwLock<Vec<u8>>,
    capacity: usize,
}

impl Slab {
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    // Both directions may use different pages of one slab. Guards cover a single host
    // copy and are never held across a device wait.
    pub fn read(&self) -> RwLockReadGuard<'_, Vec<u8>> {
        self.data.read().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn write(&self) -> RwLockWriteGuard<'_, Vec<u8>> {
        self.data.write().unwrap_or_else(PoisonError::into_inner)
    }

    fn data_mut(&mut self) -> &mut Vec<u8> {
        self.data.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    fn grow(&mut self, shape: PageShape, new: usize) -> Result<()> {
        let (old, width, len) = (self.capacity, shape.width(), shape.slab_bytes(new));
        let data = self.data_mut();
        data.try_reserve_exact(len.saturating_sub(data.len()))
            .map_err(|e| Error::other(format!("extend Host KV index slab: {e}")))?;
        data.resize(len, 0);
        for s in (1..shape.stripes).rev() {
            data.copy_within(s * old * width..(s + 1) * old * width, s * new * width);
        }
        self.capacity = new;
        Ok(())
    }
}

/// Pages without a record: free, or taken by a save that has not published it yet.
const FREE: u64 = u64::MAX;
const TAKEN: u64 = FREE - 1;

struct Entry {
    slab: Arc<Slab>,
    free: usize,
    /// Record on each page, `FREE` or `TAKEN`. Pages are taken lowest first, so live ones
    /// gather at the front.
    owners: Vec<u64>,
}

impl Entry {
    fn live(&self) -> usize {
        self.slab.capacity - self.free
    }

    /// Clones are only made under the store lock, so an idle slab stays idle while the
    /// caller holds it. A slab in use may turn idle at any time, lock or not.
    fn idle(&self) -> bool {
        #[cfg(test)]
        tests::note_idle_check();
        Arc::strong_count(&self.slab) == 1
    }

    fn grow(&mut self, shape: PageShape, new: usize) -> Result<()> {
        let old = self.slab.capacity;
        Arc::get_mut(&mut self.slab)
            .ok_or_else(|| Error::other("Host KV slab layout is in use"))?
            .grow(shape, new)?;
        self.free += new - old;
        self.owners.reserve_exact(new - old);
        self.owners.resize(new, FREE);
        Ok(())
    }
}

struct Pool {
    shape: PageShape,
    slabs: Vec<Option<Entry>>,
}

/// Slabs to allocate outside the store lock, by capacity.
#[derive(Default)]
struct Growth {
    extend: Option<(usize, usize)>, // (slab, new capacity)
    slabs: Vec<usize>,
    bytes: usize,
}

impl Pool {
    fn new(shape: PageShape) -> Self {
        Self {
            shape,
            slabs: Vec::new(),
        }
    }

    fn entries(&self) -> impl Iterator<Item = (usize, &Entry)> {
        self.slabs
            .iter()
            .enumerate()
            .filter_map(|(i, e)| Some((i, e.as_ref()?)))
    }

    fn entry_mut(&mut self, slab: usize) -> Result<&mut Entry> {
        self.slabs
            .get_mut(slab)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::other("missing Host KV slab"))
    }

    fn bytes(&self) -> usize {
        self.entries()
            .map(|(_, e)| self.shape.slab_bytes(e.slab.capacity))
            .sum()
    }

    fn free(&self) -> usize {
        self.entries().map(|(_, e)| e.free).sum()
    }

    /// Extend the idle partial slab that leaves the fewest bytes to add, the largest among
    /// equals, then add full slabs and a new tail. A lease ending meanwhile only adds a
    /// candidate, so it never makes the same pages cost more.
    fn growth(&self, pages: usize) -> Growth {
        let mut missing = pages.saturating_sub(self.free());
        let mut out = Growth::default();
        if missing == 0 {
            return out;
        }
        let shape = self.shape;
        let extend = self
            .entries()
            .filter(|(_, e)| e.slab.capacity < shape.full && e.idle())
            .map(|(i, e)| {
                let old = e.slab.capacity;
                let new = shape.capacity((old + missing).min(shape.full));
                let grown = shape.slab_bytes(new) - shape.slab_bytes(old);
                let rest = missing.saturating_sub(new - old);
                (grown + shape.cost(rest), Reverse(old), i, new)
            })
            .min();
        if let Some((_, Reverse(old), i, new)) = extend {
            out.extend = Some((i, new));
            out.bytes = shape.slab_bytes(new) - shape.slab_bytes(old);
            missing = missing.saturating_sub(new - old);
        }
        out.bytes += shape.cost(missing);
        out.slabs = vec![shape.full; missing / shape.full];
        if !missing.is_multiple_of(shape.full) {
            out.slabs.push(shape.capacity(missing % shape.full));
        }
        out
    }

    /// Bytes of slabs in use, live pages of idle ones, and how many of `need` new pages
    /// slabs in use cannot take. One look at each slab, so none counts as both.
    fn demand(&self, need: usize) -> (usize, usize, usize) {
        let (mut busy, mut live, mut busy_free) = (0, 0, 0);
        for (_, e) in self.entries() {
            if e.idle() {
                live += e.live();
            } else {
                busy += self.shape.slab_bytes(e.slab.capacity);
                busy_free += e.free;
            }
        }
        (busy, live, need.saturating_sub(busy_free))
    }

    /// Footprint once idle slabs are packed and grown for `need` pages.
    fn packed_bytes(&self, need: usize) -> usize {
        let (busy, live, new) = self.demand(need);
        busy + self.shape.cost(live + new)
    }

    /// Release empty idle slabs, except full ones that `need` pages would ask for again.
    fn release_empty(&mut self, need: usize) {
        let full = self.shape.full;
        let mut reuse = self.demand(need).2 / full;
        for slot in &mut self.slabs {
            if slot.as_ref().is_some_and(|e| e.idle() && e.live() == 0) {
                if reuse > 0 && slot.as_ref().is_some_and(|e| e.slab.capacity == full) {
                    reuse -= 1;
                } else {
                    *slot = None;
                }
            }
        }
    }

    /// Idle slabs that packing may empty, fewest live pages last.
    fn partial(&self) -> Vec<usize> {
        let mut out: Vec<_> = self
            .entries()
            .filter(|(_, e)| e.idle() && e.live() > 0 && e.live() < self.shape.full)
            .map(|(i, e)| (Reverse(e.live()), i))
            .collect();
        out.sort_unstable();
        out.into_iter().map(|(_, i)| i).collect()
    }

    fn hole(&self, slab: usize) -> Option<Slot> {
        let entry = self.slabs.get(slab)?.as_ref().filter(|e| e.free > 0)?;
        let page = entry.owners.iter().position(|&id| id == FREE)?;
        Some(Slot { slab, page })
    }

    /// Move a live page to a free one of another slab. Returns its record.
    fn move_page(&mut self, from: Slot, to: Slot) -> Result<u64> {
        let shape = self.shape;
        let src = self.entry_mut(from.slab)?;
        src.free += 1;
        let id = std::mem::replace(&mut src.owners[from.page], FREE);
        let src = src.slab.clone();
        let dst = self.entry_mut(to.slab)?;
        dst.free -= 1;
        dst.owners[to.page] = id;
        let (old, mut new) = (src.read(), dst.slab.write());
        for s in 0..shape.stripes {
            let (a, b) = (
                shape.stripe(src.capacity, from.page, s),
                shape.stripe(dst.slab.capacity, to.page, s),
            );
            new[b].copy_from_slice(&old[a]);
        }
        Ok(id)
    }

    fn insert(&mut self, capacity: usize, data: Vec<u8>) -> usize {
        let entry = Some(Entry {
            slab: Arc::new(Slab {
                data: RwLock::new(data),
                capacity,
            }),
            free: capacity,
            owners: vec![FREE; capacity],
        });
        if let Some(i) = self.slabs.iter().position(Option::is_none) {
            self.slabs[i] = entry;
            return i;
        }
        self.slabs.push(entry);
        self.slabs.len() - 1
    }

    fn take(&mut self, count: usize) -> Vec<Slot> {
        let mut out = Vec::with_capacity(count);
        for (slab, entry) in self.slabs.iter_mut().enumerate() {
            let Some(entry) = entry.as_mut().filter(|e| e.free > 0) else {
                continue;
            };
            let free = entry.owners.iter_mut().enumerate();
            let free = free.filter(|(_, id)| **id == FREE).take(count - out.len());
            let taken = out.len();
            out.extend(free.map(|(page, id)| {
                *id = TAKEN;
                Slot { slab, page }
            }));
            entry.free -= out.len() - taken;
        }
        out
    }

    fn lease(&mut self, slot: Slot) -> Result<Lease> {
        let slab = self.entry_mut(slot.slab)?.slab.clone();
        Ok(Lease { slot, slab })
    }

    fn release(&mut self, slot: Slot) {
        if let Some(Some(entry)) = self.slabs.get_mut(slot.slab) {
            entry.free += 1;
            entry.owners[slot.page] = FREE;
        }
    }
}

struct Record {
    kind: Kind,
    slot: Slot,
}

const _: () = assert!(size_of::<Option<(u64, Record)>>() as u64 == RANK_ENTRY_BYTES);

pub(crate) struct SnapshotStore {
    /// One published state outside the ordinary slabs.
    pub mapped: Option<(u64, crate::prefix::StateSegment)>,
    states: Pool,
    indices: Pool,
    /// Sized for all pages that the cap admits.
    records: Table<Record>,
    cap: usize,
    /// Twice what full slabs need. Partial slabs in use cannot merge, so without a limit
    /// their headers would grow with every save that overlaps a restore.
    max_slabs: usize,
}

/// A record and the slab a batch must hold while using it.
pub(crate) struct Lease {
    pub slot: Slot,
    pub slab: Arc<Slab>,
}

impl SnapshotStore {
    pub fn new(state: PageShape, index: PageShape, cap: usize) -> Result<Self> {
        let pages = |shape: PageShape| cap.checked_div(shape.bytes).unwrap_or(0);
        let full = |shape: PageShape| cap.checked_div(shape.slab_bytes(shape.full)).unwrap_or(0);
        Ok(Self {
            mapped: None,
            states: Pool::new(state),
            indices: Pool::new(index),
            records: Table::new(pages(state).saturating_add(pages(index)))
                .ok_or_else(|| Error::other("allocate the Host KV record table"))?,
            cap,
            max_slabs: 2 * (full(state) + full(index)) + SPARE_SLABS as usize,
        })
    }

    fn pool(&mut self, kind: Kind) -> &mut Pool {
        match kind {
            Kind::State => &mut self.states,
            Kind::Index => &mut self.indices,
        }
    }

    fn bytes(&self) -> usize {
        self.states.bytes() + self.indices.bytes()
    }

    pub fn contains(&self, id: u64) -> bool {
        self.records.contains_key(&id) || self.mapped.is_some_and(|(k, _)| k == id)
    }

    fn slabs(&self) -> usize {
        self.states.entries().count() + self.indices.entries().count()
    }

    /// Unknown IDs are fine: another rank may have kept what this one refused.
    pub fn remove(&mut self, ids: &[u64]) {
        for id in ids {
            if self.mapped.is_some_and(|(key, _)| key == *id) {
                self.mapped = None;
            }
            if let Some(Record { kind, slot }) = self.records.remove(id) {
                self.pool(kind).release(slot);
            }
        }
    }

    /// Growth for the new records, if it stays under both limits as things are.
    fn growth(&self, states: usize, pages: usize) -> Option<(Growth, Growth)> {
        let (state, index) = (self.states.growth(states), self.indices.growth(pages));
        let slabs = self.slabs() + state.slabs.len() + index.slabs.len();
        let bytes = self.bytes() + state.bytes + index.bytes;
        (bytes <= self.cap && slabs <= self.max_slabs).then_some((state, index))
    }

    /// Empty idle slabs, fewest live pages first, until the new records fit. Slabs used by
    /// a batch keep their address, pages and stripes.
    ///
    /// Pages go to holes of other idle slabs. Only when none is left is a new slab opened,
    /// so at any time at most one new slab is partly filled and one old slab partly
    /// emptied. All finished work takes no more bytes than before (`PageShape::full`), so
    /// the footprint of both pools stays below its start + `PACK_BYTES`. A slab with room
    /// for one record is never copied: it is either full or already released.
    fn pack(&mut self, kind: Kind, states: usize, pages: usize) -> Result<()> {
        let mut idle = self.pool(kind).partial();
        let mut filling = None;
        while self.growth(states, pages).is_none()
            && let Some(from) = idle.pop()
        {
            let pool = self.pool(kind);
            let shape = pool.shape;
            let entry = pool.entry_mut(from)?;
            if entry.live() == shape.full {
                continue; // filled up meanwhile
            }
            let live: Vec<_> = (0..entry.slab.capacity)
                .filter(|&p| entry.owners[p] != FREE)
                .collect();
            for (moved, &page) in live.iter().enumerate() {
                let pool = self.pool(kind);
                let hole = filling
                    .filter(|&slab| slab != from)
                    .and_then(|slab| pool.hole(slab))
                    .or_else(|| idle.iter().find_map(|&slab| pool.hole(slab)));
                let to = match hole {
                    Some(to) => to,
                    None => {
                        // Size the last one for what is left to merge.
                        let rest: usize = idle
                            .iter()
                            .filter_map(|&i| pool.slabs[i].as_ref())
                            .map(Entry::live)
                            .filter(|&n| n < shape.full)
                            .sum();
                        let left = live.len() - moved + rest;
                        let capacity = shape.capacity(left.min(shape.full));
                        let slab = pool.insert(capacity, zeroed(shape.slab_bytes(capacity))?);
                        #[cfg(test)]
                        tests::note_peak(self.bytes());
                        Slot { slab, page: 0 }
                    }
                };
                filling = Some(to.slab);
                let id = self.pool(kind).move_page(Slot { slab: from, page }, to)?;
                if let Some(record) = self.records.get_mut(&id) {
                    record.slot = to;
                }
            }
            self.pool(kind).slabs[from] = None;
        }
        Ok(())
    }

    /// Make room under the cap. Only the save thread changes the layout, so the returned
    /// growth stays valid while its slabs are allocated without the lock.
    pub fn reserve(&mut self, states: usize, pages: usize) -> Result<Reservation> {
        let grow = match self.growth(states, pages) {
            Some(grow) => grow,
            None => {
                // Decide before moving anything: a save that cannot fit changes nothing.
                let packed = self.states.packed_bytes(states) + self.indices.packed_bytes(pages);
                if packed > self.cap {
                    return Err(Error::other(format!(
                        "Host KV prefix RAM limit: {packed} B needed, {} B allowed",
                        self.cap
                    )));
                }
                // Often enough by itself, and leaves the most room for packing.
                self.states.release_empty(states);
                self.indices.release_empty(pages);
                self.pack(Kind::State, states, pages)?;
                self.pack(Kind::Index, states, pages)?;
                self.growth(states, pages)
                    .ok_or_else(|| Error::other("Host KV prefix RAM limit after packing"))?
            }
        };
        for (kind, growth) in [(Kind::State, &grow.0), (Kind::Index, &grow.1)] {
            if let Some((slab, capacity)) = growth.extend {
                let shape = self.pool(kind).shape;
                // The allocator may hold the old and the new buffer at once.
                #[cfg(test)]
                tests::note_peak(self.bytes() + shape.slab_bytes(capacity));
                self.pool(kind).entry_mut(slab)?.grow(shape, capacity)?;
            }
        }
        Ok(Reservation {
            slabs: [(Kind::State, grow.0), (Kind::Index, grow.1)]
                .into_iter()
                .flat_map(|(kind, g)| g.slabs.into_iter().map(move |n| (kind, n)))
                .map(|(kind, n)| (kind, n, self.pool(kind).shape.slab_bytes(n)))
                .collect(),
        })
    }

    pub fn add_slab(&mut self, kind: Kind, capacity: usize, data: Vec<u8>) {
        self.pool(kind).insert(capacity, data);
    }

    /// Take free pages, lowest first. `reserve` made them available.
    pub fn take(&mut self, kind: Kind, count: usize) -> Result<Vec<Lease>> {
        let pool = self.pool(kind);
        if pool.free() < count {
            return Err(Error::other("Host KV reservation is short of pages"));
        }
        let mut leases = Vec::with_capacity(count);
        for slot in pool.take(count) {
            leases.push(pool.lease(slot)?);
        }
        Ok(leases)
    }

    /// End the life of a taken page: publish it under `id`, or return it. The caller must
    /// have dropped its leases.
    pub fn settle(&mut self, kind: Kind, id: u64, slot: Slot, keep: bool) {
        let pool = self.pool(kind);
        if !keep {
            pool.release(slot);
        } else if let Ok(entry) = pool.entry_mut(slot.slab) {
            entry.owners[slot.page] = id;
            let stored = self.records.insert(id, Record { kind, slot });
            debug_assert!(stored, "every page under the cap has a table entry");
        }
    }

    pub fn read(&mut self, kind: Kind, ids: impl Iterator<Item = u64>) -> Result<Vec<Lease>> {
        let mut leases = Vec::with_capacity(ids.size_hint().0);
        for id in ids {
            let record = self.records.get(&id).filter(|r| r.kind == kind);
            let slot = record
                .ok_or_else(|| Error::other(format!("Host KV RAM record {id} is not available")))?
                .slot;
            leases.push(self.pool(kind).lease(slot)?);
        }
        Ok(leases)
    }
}

/// Slabs still to be allocated, as `(kind, capacity, bytes)`.
pub(crate) struct Reservation {
    pub slabs: Vec<(Kind, usize, usize)>,
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "ram_tests.rs"]
mod ram_tests;

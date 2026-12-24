// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One scheduler owns the directory. Rank-local stores hold the opaque snapshot
//! and encoded-index payloads. No operation here allocates a native block number.
mod batches;
mod retention;
mod segment;
/// The measured baseline has one outstanding copy per direction.
pub const COPY_DEPTH: usize = 1 + cfg!(feature = "two-batches") as usize;

pub use retention::Checkpoint;
pub use segment::StateSegment;
use std::collections::HashMap;

use crate::directory::Table;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Page {
    pub owner: usize,
    pub local: i32,
}

/// The exact boundary handed off by the scheduler. A shared fork can
/// itself be the last complete checkpoint of a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveKind {
    Turn,
    Fork,
    TurnAtFork,
}

impl SaveKind {
    /// A turn can replace an older turn in its session, but a fork stays shared.
    pub fn is_turn(self) -> bool {
        self != Self::Fork
    }

    pub fn is_fork(self) -> bool {
        self != Self::Turn
    }
}

/// IDs for the state and encoded index records are never reused within an arena.
#[derive(Debug, Clone)]
pub struct Transfer {
    pub batch_id: u64,
    pub save: bool,
    pub slot: i32,
    pub state: u64,
    /// Global native block number and RAM index record, excluding shared pages.
    pub indices: Vec<(i32, u64)>,
}

/// A batch is ready for the scheduler only after all participants have
/// finished touching their buffers. The caller handles device errors.
struct Pending {
    id: u64,
    remaining: u8,
    keep: bool,
    notify_cancel: bool,
    bytes: u64,
    slot: i32,
}

impl Pending {
    fn report(&mut self, rank: usize, success: bool) -> Option<bool> {
        let bit = 1u8.checked_shl(u32::try_from(rank).ok()?)?;
        if self.remaining & bit == 0 {
            return None;
        }
        self.remaining &= !bit;
        self.keep &= success;
        (self.remaining == 0).then_some(self.keep)
    }
}

struct Save {
    pending: Pending,
    key: u64,
    shared: usize,
    endpoint: Endpoint,
    // The published turn to protect can change while this copy drains.
    session: Option<u64>,
    /// Gave its KV pages up to active blocks. Only its copied records remain.
    yielded: bool,
}

struct Restore {
    targets: usize,
    pending: Pending,
    key: u64,
    /// The endpoint, withdrawn from the directory, once its KV pages were given up.
    yielded: Option<Endpoint>,
}

struct Record {
    page: Page,
    index: u64,
    /// Endpoints and copies that need the index.
    users: usize,
    /// Those of them that also keep the KV page. Zero only while a yielded copy drains.
    page_users: usize,
}

pub(crate) const RECORD_ENTRY_BYTES: u64 = size_of::<Option<(u64, Record)>>() as u64;

struct Endpoint {
    state: u64,
    keys: Box<[u64]>,
    // A session's current turn can also be a fork. Saving an intermediate
    // fork does not advance the turn, even if its copy finishes later.
    latest_for: Option<u64>,
    request: u64,
    next: Box<[i32]>,
    fork: bool,
    superseded: bool,
    touch: u64,
}

struct Shard {
    refs: Vec<u32>,
    free: Vec<i32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub pages_per_owner: usize,
    /// One global block of encoded indices, all layers and ranks combined.
    pub index_bytes: usize,
    /// One complete endpoint, all ranks combined.
    pub state_bytes: usize,
    /// Payload budget across ranks after mappings, staging and scratch.
    pub prefix_bytes: usize,
}

/// Each mapped page has one reference per active binding and one when retained
/// by the content directory. Evicting an endpoint never invalidates a binding.
///
/// Copies move index and state bytes, never KV pages. So a page without a binding can
/// always be handed to an active block, if need be by giving up the copy that keeps it.
/// With at least as many pages as native blocks on each owner, `bind_fresh` cannot fail:
/// a block holds at most one page, and the one asking holds none.
pub struct History {
    owners: Vec<Shard>,
    loan: Option<segment::Loan>,
    budget: Budget,
    records: Table<Record>,
    endpoints: HashMap<u64, Endpoint>,
    retired: Vec<u64>,
    lost_endpoints: Vec<u64>,
    serial: u64,
    capacity_skips: u64,
    // Bounded by COPY_DEPTH. Waiting requests stay in the engine.
    saving: Vec<Save>,
    restoring: Vec<Restore>,
    rank_mask: u8,
}

impl History {
    pub fn new(tp: usize, budget: Budget) -> Option<Self> {
        if !matches!(tp, 2 | 4) || budget.pages_per_owner > i32::MAX as usize {
            return None;
        }
        let dcp = tp / 2;
        let n = budget.pages_per_owner;
        // Count draining records toward this limit even after they yielded
        // their pages. A concurrent save can use only remaining entries.
        let records = budget.prefix_bytes.checked_div(budget.index_bytes);
        let records = Table::new(records.unwrap_or(usize::MAX).min(dcp * n))?;
        Some(Self {
            loan: None,
            owners: (0..dcp)
                .map(|_| Shard {
                    refs: vec![0; n],
                    free: (0..n as i32).rev().collect(),
                })
                .collect(),
            budget,
            records,
            endpoints: HashMap::new(),
            retired: Vec::new(),
            lost_endpoints: Vec::new(),
            serial: 0,
            capacity_skips: 0,
            saving: Vec::new(),
            restoring: Vec::new(),
            rank_mask: (1 << tp) - 1,
        })
    }

    pub fn bind_fresh(&mut self, owner: usize) -> Option<i32> {
        while self.owners.get(owner)?.free.is_empty() {
            self.reclaim_page(owner)?;
        }
        let shard = &mut self.owners[owner];
        let id = shard.free.pop()?;
        shard.refs[id as usize] = 1;
        Some(id)
    }

    /// Acquire only live pages. A stale ID must never resurrect a free page.
    pub fn acquire(&mut self, p: Page) -> bool {
        let Some(count) = self
            .owners
            .get_mut(p.owner)
            .and_then(|s| s.refs.get_mut(p.local as usize))
        else {
            return false;
        };
        if *count == 0 || *count == u32::MAX {
            return false;
        }
        *count += 1;
        true
    }

    pub fn release(&mut self, p: Page) -> bool {
        let Some(shard) = self.owners.get_mut(p.owner) else {
            return false;
        };
        let Some(count) = shard.refs.get_mut(p.local as usize) else {
            return false;
        };
        if *count == 0 {
            return false;
        }
        *count -= 1;
        if *count == 0 {
            shard.free.push(p.local);
        }
        true
    }

    pub fn capacity_skips(&self) -> u64 {
        self.capacity_skips
    }

    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// Mapped pages of all owners.
    pub fn total_pages(&self) -> usize {
        self.owners.len() * self.budget.pages_per_owner
    }

    /// Occupied mapped pages, including pages still bound to the native pool.
    /// Count each physical page once regardless of shared references.
    pub fn occupied_pages(&self) -> usize {
        self.owners
            .iter()
            .map(|s| s.refs.len() - s.free.len())
            .sum::<usize>()
            - self.idle_pages()
    }

    /// Published endpoints, retained pages, payload bytes including pending saves.
    pub fn usage(&self) -> (usize, usize, usize) {
        let draining = self.unpublished().count();
        (
            self.endpoints.len(),
            self.records.len(),
            (self.endpoints.len() + draining) * self.budget.state_bytes
                + self.records.len() * self.budget.index_bytes,
        )
    }

    /// RAM of the record table, the key chains and both retirement queues. Once for all ranks, and
    /// at most what `Layout::snapshot_metadata` charges for the payload cap.
    pub fn directory_bytes(&self) -> usize {
        let endpoints = self.endpoints.values().chain(self.unpublished());
        let keys: usize = endpoints.map(|e| e.keys.len()).sum();
        self.records.allocated_bytes()
            + (keys + self.retired.capacity() + self.lost_endpoints.capacity()) * size_of::<u64>()
    }

    /// Open an idle segment before sacrificing cached endpoints or in-flight copies.
    #[inline(never)]
    fn reclaim_page(&mut self, owner: usize) -> Option<()> {
        if self.grow_kv().is_some() {
            return Some(());
        }
        let Some((depth, hash)) = self
            .victim(owner, true)
            .or_else(|| self.victim(owner, false))
        else {
            return self.yield_copy(owner);
        };
        let victims: Vec<_> = self
            .endpoints
            .iter()
            .filter(|(_, e)| e.keys.get(depth) == Some(&hash))
            .map(|(&k, _)| k)
            .collect();
        for key in victims {
            self.evict(key);
        }
        Some(())
    }

    /// The directory holds the only reference to this record's page.
    fn unbound(&self, owner: usize, key: u64) -> bool {
        let page = self.records[&key].page;
        page.owner == owner && self.owners[owner].refs[page.local as usize] == 1
    }

    fn evict(&mut self, key: u64) {
        if let Some(endpoint) = self.endpoints.remove(&key) {
            self.lost_endpoints.push(key);
            self.drop_pages(&endpoint.keys);
            self.retire(endpoint);
        }
    }

    fn drop_pages(&mut self, keys: &[u64]) {
        for key in keys {
            if let Some(record) = self.records.get_mut(key) {
                record.page_users -= 1;
                if record.page_users == 0 {
                    let page = record.page;
                    self.release(page);
                }
            }
        }
    }

    // Chained keys can overlap only in a common prefix. Count each protected
    // chain's distinct suffix once, including a restore awaiting its last rank.
    fn make_room(&mut self, keys: &[u64], fallback: &[u64]) -> Option<bool> {
        let mut states = self.endpoints.len() + self.unpublished().count() + 1;
        let mut indices = self.records.len()
            + keys
                .iter()
                .filter(|k| !self.records.contains_key(k))
                .count();
        if let Some(mapped) = self.placement(states, indices, None) {
            return Some(mapped);
        }
        // A second writer only borrows spare capacity. Never evict the
        // first writer's fallback or reuse records still waiting for replies.
        if self.unpublished().next().is_some() {
            return None;
        }
        let mut keep = fallback.to_vec();
        for r in &self.restoring {
            if !keep.contains(&r.key) {
                keep.push(r.key);
            }
        }
        let mut pages = keys.len();
        for (i, k) in keep.iter().enumerate() {
            let chain = &self.endpoints[k].keys;
            let overlap = std::iter::once(keys)
                .chain(
                    keep[..i]
                        .iter()
                        .map(|prev| self.endpoints[prev].keys.as_ref()),
                )
                .map(|other| chain.iter().zip(other).take_while(|(a, b)| a == b).count())
                .max()
                .unwrap_or(0);
            pages += chain.len() - overlap;
        }
        self.placement(1 + keep.len(), pages, Some(&keep))?;
        loop {
            // Would the existing ordinary states and the new indices fit even
            // if the next state were free? Otherwise giving back a mapped
            // slot can only help if its last index is also released.
            let need_bytes =
                self.loan.is_some() && self.placement(states - 1, indices, None) != Some(false);
            let (&victim, e) = self
                .endpoints
                .iter()
                .filter(|(k, _)| !keep.contains(k))
                .filter(|(k, e)| {
                    !need_bytes
                        || self.state_segment(e.state).is_none()
                        || (self.records[k].users == 1 && keys.get(e.keys.len() - 1) != Some(k))
                })
                .min_by_key(|(_, e)| e.retention())?;
            let released = e
                .keys
                .iter()
                .enumerate()
                .filter(|&(i, k)| keys.get(i) != Some(k) && self.records[k].users == 1)
                .count();
            states -= 1;
            indices -= released;
            self.evict(victim);
            if let Some(mapped) = self.placement(states, indices, None) {
                return Some(mapped);
            }
        }
    }

    /// Call once the endpoint has dropped its KV pages.
    fn retire(&mut self, endpoint: Endpoint) {
        self.return_segment(endpoint.state);
        self.retired.push(endpoint.state);
        for key in &endpoint.keys {
            if let Some(record) = self.records.get_mut(key) {
                record.users -= 1;
                if record.users == 0 {
                    self.retired.push(record.index);
                    self.records.remove(key);
                }
            }
        }
    }

    /// Return these record IDs to all rank stores before submitting new copies.
    pub fn take_retired(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.retired)
    }

    /// Checkpoint keys removed from the directory. In-flight record IDs are
    /// retired separately, only once every rank has finished using them.
    pub fn take_lost_endpoints(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.lost_endpoints)
    }

    /// Only published endpoints can replace a displaced GPU checkpoint.
    pub fn has_endpoint(&self, key: u64) -> bool {
        self.endpoints.contains_key(&key)
    }

    pub fn longest(&self, keys: &[u64]) -> Option<usize> {
        keys.iter().enumerate().rev().find_map(|(i, k)| {
            let e = self.endpoints.get(k)?;
            (e.keys.as_ref() == &keys[..=i]).then_some(i + 1)
        })
    }

    /// Supply the post-dedup native table, with chained, scoped keys.
    /// A fork alone never changes the current turn.
    /// Pin the source blocks, snapshot slot and bindings until the last reply.
    pub fn begin_save(
        &mut self,
        keys: &[u64],
        blocks: &[i32],
        bindings: &[i32],
        slot: i32,
        source: impl Into<Checkpoint>,
    ) -> Option<Transfer> {
        let last = *keys.last()?;
        let Checkpoint {
            kind,
            session,
            request,
            next,
        } = source.into();
        let turn = session.filter(|_| kind.is_turn());
        let pending = self.saving.iter().find(|s| s.key == last);
        if let Some(e) = self
            .endpoints
            .get(&last)
            .or_else(|| pending.map(|s| &s.endpoint))
        {
            if e.keys.as_ref() == keys && (request == 0 || e.request != request) {
                self.used(last, &next, turn.map(|id| (id, request)));
            }
            return None;
        }
        if self.saving.len() >= COPY_DEPTH || blocks.len() < keys.len() || self.slot_busy(slot) {
            return None;
        }
        // Validate the native snapshot before changing references or evicting.
        for &block in &blocks[..keys.len()] {
            let id = usize::try_from(block).ok()?;
            let local = usize::try_from(*bindings.get(id)?).ok()?;
            if *self.owners[id % self.owners.len()].refs.get(local)? == 0 {
                return None;
            }
        }
        if !self.save_ready(keys) {
            self.capacity_skips += 1;
            return None;
        }
        // The best shared fallback and this session's previous endpoint
        // can be different. Neither may retire before the new copy commits.
        let mut keep = Vec::with_capacity(2);
        if let Some(n) = self.longest(keys) {
            keep.push(keys[n - 1]);
        }
        // An edit can change the old suffix, including the MTP lookahead key.
        if let Some(k) = session.and_then(|id| self.published_turn(id))
            && !keep.contains(&k)
        {
            keep.push(k);
        }
        let Some(mapped) = self.make_room(keys, &keep) else {
            self.capacity_skips += 1;
            return None;
        };
        let known = keys.iter().filter(|k| self.records.contains_key(k)).count();
        let fresh = keys.len() - known;
        if fresh > self.records.capacity() - self.records.len() {
            self.capacity_skips += 1;
            return None;
        }
        self.serial += 1;
        let state = self.serial;
        if mapped {
            self.place_state(state)?;
        }
        let mut indices = Vec::with_capacity(fresh);
        // New records are unreachable by lookup until the endpoint is published.
        for (&key, &block) in keys.iter().zip(blocks) {
            if let Some(record) = self.records.get_mut(&key) {
                record.users += 1;
                record.page_users += 1;
            } else {
                self.serial += 1;
                let page = Page {
                    owner: block as usize % self.owners.len(),
                    local: bindings[block as usize],
                };
                // The caller holds the validated binding until the last reply.
                self.owners[page.owner].refs[page.local as usize] += 1;
                let record = Record {
                    page,
                    index: self.serial,
                    users: 1,
                    page_users: 1,
                };
                let stored = self.records.insert(key, record);
                debug_assert!(stored, "the table has room for every new record");
                indices.push((block, self.serial));
            }
        }
        self.saving.push(Save {
            pending: Pending {
                id: state,
                remaining: self.rank_mask,
                keep: true,
                notify_cancel: false,
                bytes: 0,
                slot,
            },
            key: last,
            shared: known,
            endpoint: Endpoint {
                state,
                keys: keys.into(),
                latest_for: turn,
                request,
                next,
                fork: false,
                superseded: false,
                touch: state,
            },
            session,
            yielded: false,
        });
        Some(Transfer {
            batch_id: state,
            save: true,
            slot,
            state,
            indices,
        })
    }

    fn pending(&mut self) -> impl Iterator<Item = &mut Pending> {
        self.saving
            .iter_mut()
            .map(|s| &mut s.pending)
            .chain(self.restoring.iter_mut().map(|r| &mut r.pending))
    }

    /// Pass explicit cancellations to the copy workers once. A declined rank
    /// blocks publication but does not request cancellation on other ranks.
    pub fn take_cancellations(&mut self) -> impl Iterator<Item = u64> + '_ {
        self.pending()
            .filter_map(|p| std::mem::take(&mut p.notify_cancel).then_some(p.id))
    }

    /// Cancel publication, keeping source and target references until the last reply.
    /// An unbound KV page can still leave earlier if an active block needs it.
    pub fn cancel(&mut self, id: u64) {
        if let Some(p) = self.pending().find(|p| p.id == id) {
            p.keep = false;
            p.notify_cancel = true;
        }
    }

    /// None until the last distinct rank, then exactly one decision. A rank
    /// that declined submission must also report false. On restore success
    /// the caller already holds its own page references for native publication.
    pub fn complete(&mut self, id: u64, rank: usize, success: bool) -> Option<bool> {
        let keep = self.pending().find(|p| p.id == id)?.report(rank, success)?;
        if let Some(i) = self.restoring.iter().position(|r| r.pending.id == id) {
            if let Some(endpoint) = self.restoring.swap_remove(i).yielded {
                self.retire(endpoint);
            }
        } else {
            let i = self.saving.iter().position(|s| s.pending.id == id)?;
            let mut save = self.saving.swap_remove(i);
            if keep {
                let session = save.endpoint.latest_for.take();
                let request = save.endpoint.request;
                self.endpoints.insert(save.key, save.endpoint);
                self.check_branch(save.key, save.shared);
                if let Some(session) = session {
                    self.advance_turn(save.key, session, request);
                }
            } else {
                if !save.yielded {
                    self.drop_pages(&save.endpoint.keys);
                }
                self.retire(save.endpoint);
            }
        }
        Some(keep)
    }

    pub fn save_in_flight(&self) -> bool {
        !self.saving.is_empty()
    }

    pub fn restore_in_flight(&self) -> bool {
        !self.restoring.is_empty()
    }

    /// Inspect the immutable history before reserving native IDs. The caller
    /// binds these pages and begins restore in one scheduler turn.
    pub fn pages(&self, keys: &[u64]) -> Option<Vec<Page>> {
        let end = self.endpoints.get(keys.last()?)?;
        if end.keys.as_ref() != keys {
            return None;
        }
        keys.iter()
            .map(|k| self.records.get(k).map(|r| r.page))
            .collect()
    }

    /// The native prefix already covers the first `first` pages. Only transfer
    /// indices for the suffix, into exclusive blocks on the original owners.
    pub fn begin_restore(
        &mut self,
        keys: &[u64],
        first: usize,
        blocks: &[i32],
        slot: i32,
    ) -> Option<Transfer> {
        if !self.restore_ready(keys) || self.slot_busy(slot) {
            return None;
        }
        let key = *keys.last()?;
        let endpoint = self.endpoints.get(&key)?;
        if keys != endpoint.keys.as_ref() || first.checked_add(blocks.len())? != keys.len() {
            return None;
        }
        let indices = keys[first..]
            .iter()
            .zip(blocks)
            .map(|(key, &block)| {
                let record = self.records.get(key)?;
                let owner = usize::try_from(block).ok()? % self.owners.len();
                (record.page.owner == owner).then_some((block, record.index))
            })
            .collect::<Option<Vec<_>>>()?;
        self.serial += 1;
        self.restoring.push(Restore {
            targets: blocks.len(),
            pending: Pending {
                id: self.serial,
                remaining: self.rank_mask,
                keep: true,
                notify_cancel: false,
                bytes: 0,
                slot,
            },
            key,
            yielded: None,
        });
        Some(Transfer {
            batch_id: self.serial,
            save: false,
            state: endpoint.state,
            slot,
            indices,
        })
    }
}

/// The first depth below `n` where `holds` fails, or `n`. It must fail at all later ones.
fn first_failing(n: usize, holds: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, n);
    while low < high {
        let mid = low + (high - low) / 2;
        if holds(mid) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

#[cfg(test)]
#[path = "prefix_tests.rs"]
mod tests;

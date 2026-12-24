// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Scheduler ownership of an asynchronous RAM restore, through native admission.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use anyhow::Result;
use onecat_hostkv::prefix::COPY_DEPTH;
use onecat_kv::{
    HybridStateKind, PrefixKey,
    hostkv_restore::{RestoreLease, RestoredBoundary, abort_restore, publish_restored},
};
use onecat_models::HostKvSnapshotBatch;

use super::{ContinuousScheduler, GenerateRequest, WaitingRequest, hostkv::RestoreRequest};

#[path = "hostkv_credit.rs"]
mod credit;
use credit::Credit;

#[path = "hostkv_full.rs"]
mod full;

/// Inline so a long queue of callers sharing a single checkpoint needs no ID table.
#[derive(Clone, Copy, Default)]
pub(super) struct RamWait {
    /// True for capacity pressure (counts towards starvation), false for copy only.
    blocked: Option<bool>,
    tried: bool,
    counted: bool,
    /// Outside the full-key budget, retain only a hint for invalidating a known miss.
    /// A collision causes one extra lookup, never a false hit.
    miss: Option<u8>,
    /// Looked up since the running set filled up, and whether a restore could start then.
    pub(super) looked: Option<bool>,
    native: bool,
}

impl RamWait {
    pub(super) fn copying(self) -> bool {
        self.blocked == Some(false)
    }
}

#[derive(Default)]
pub(crate) struct RecallState {
    flight: Vec<Flight>,
    ready: Vec<Ready>,
    /// The capacity wait that reached the native limit. Nobody else is admitted while
    /// running work or a save can still free what it needs.
    hold: Option<u64>,
    /// By enqueue cycle, so a requeued request with a longer prompt gets a new key.
    /// Recheck at most the longest known match. Evictions can shorten it, and only
    /// publication can extend it. A short shared prefix need not rescan the suffix.
    keys: HashMap<u64, (Arc<PrefixKey>, usize)>,
    native: HashSet<u64>,
    // Only admitted requests need an entry. Requeue transfers these flags back to RamWait.
    tried: HashSet<u64>,
    counted: HashSet<u64>,
    credit: HashMap<u64, Credit>,
    stats: HostKvRecallStats,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostKvRecallStats {
    /// Descriptors handed to the coordinator, not acknowledgements from workers.
    pub submitted: u64,
    pub published: u64,
    /// Requests whose first prefill from a newly restored boundary was committed.
    pub used: u64,
    pub ram_hit_tokens: u64,
    pub native_hit_tokens: u64,
}

struct Target {
    key: PrefixKey,
    tenant: u64,
    /// The request that chose this endpoint. It may have had to pass over a longer one.
    owner: u64,
    tail: usize,
}

struct Flight {
    target: Target,
    seq_id: u64,
    slot: i32,
    batch_id: u64,
    /// Window targets of this batch, `-1` where nothing is written.
    draft_blocks: Vec<i32>,
    fallback: Option<u64>,
    cancelled: bool,
}

struct Ready {
    target: Target,
    lease: RestoreLease,
    native_tokens: usize,
}

impl RecallState {
    #[cfg(test)]
    pub(super) fn cached_key_words(&self) -> usize {
        self.keys
            .values()
            .map(|(k, _)| k.block_hashes.capacity())
            .sum()
    }

    /// A save published this endpoint. Only then can a miss become a hit, so have the
    /// next poll look up the requests that extend it, even in the middle of a copy.
    /// Empty if the save was refused. Either way it returns the blocks and slot it held.
    pub(super) fn saved(&mut self, keys: &[u64], waiting: &mut VecDeque<WaitingRequest>) {
        waiting.iter_mut().for_each(|w| w.ram.looked = None);
        // Keys are chained, so the last one stands for the whole endpoint.
        let Some((last, front)) = keys.split_last() else {
            return;
        };
        for w in waiting {
            if w.ram.miss == Some(keys[0] as u8) {
                w.ram.miss = None;
            }
        }
        for (key, bound) in self.keys.values_mut() {
            if key.as_slice().get(front.len()) == Some(last) {
                *bound = (*bound).max(keys.len());
            }
        }
    }
}

impl ContinuousScheduler {
    pub fn hostkv_recall_stats(&self) -> HostKvRecallStats {
        self.hostkv
            .as_ref()
            .map_or_else(Default::default, |s| s.recall.stats)
    }

    /// True even for a cancelled batch: the coordinator must still drain it.
    pub fn hostkv_restore_in_flight(&self) -> bool {
        self.hostkv
            .as_ref()
            .is_some_and(|s| s.history.restore_in_flight())
    }

    /// A published prefix still holds its blocks and slot for a waiting request.
    pub(super) fn hostkv_restore_ready(&self) -> usize {
        self.hostkv.as_ref().map_or(0, |s| s.recall.ready.len())
    }

    /// Call after pruning waiters to cancel device work, not to recycle targets.
    pub fn hostkv_restore_cancelled(&self, batch_id: u64) -> bool {
        self.hostkv.as_ref().is_some_and(|s| {
            s.recall
                .flight
                .iter()
                .any(|f| f.batch_id == batch_id && f.cancelled)
        })
    }

    #[cfg(test)]
    pub(super) fn hostkv_waiting(&self, id: u64) -> bool {
        self.waiting
            .iter()
            .any(|w| w.req.id == id && self.hostkv_waits(w))
    }

    pub(super) fn hostkv_waits(&self, w: &WaitingRequest) -> bool {
        self.hostkv.as_ref().is_some_and(|s| {
            let r = &s.recall;
            // A published copy already owns its blocks. Let its taker through.
            w.ram.blocked.is_some()
                || (r.hold.is_some()
                    && self.hostkv_others_progress()
                    && (r.ready.is_empty() || !w.ram.tried))
        })
    }

    /// Work that frees blocks or slots without any new admission.
    fn hostkv_others_progress(&self) -> bool {
        !self.running.is_empty() || self.has_active_lane_jobs() || self.hostkv_has_saves()
    }

    /// Checkpoint slots pinned by a save or an unread restore come back within a few steps.
    fn hostkv_slots_return_soon(&self) -> bool {
        self.hostkv_has_saves()
            || self.hostkv_restore_in_flight()
            || self.hostkv_restore_ready() > 0
            || self.running.iter().any(|r| r.pending_gdn_restore.is_some())
            || self
                .lane
                .jobs
                .iter()
                .any(|j| j.pending_gdn_restore.is_some())
    }

    pub(super) fn hostkv_pressure_can_clear(&self) -> bool {
        self.hostkv
            .as_ref()
            .is_some_and(|s| s.history.restore_in_flight() || s.history.save_in_flight())
    }

    pub(super) fn hostkv_prefix_enabled(&self) -> bool {
        self.hostkv.is_some()
            && self.hybrid_cache.is_some()
            && self.allow_prefix_reuse
            && !self.disable_local_prefill_prefix_reuse
            && !self.kv_pool.has_hicache()
            && self.l2_state_cache.is_none()
    }

    /// Hash on demand, including for requests outside the bounded key cache.
    fn recall_key(&self, w: &WaitingRequest) -> (Arc<PrefixKey>, usize) {
        self.hostkv
            .as_ref()
            .and_then(|s| s.recall.keys.get(&w.enqueued_at_cycle))
            .cloned()
            .unwrap_or_else(|| {
                let key = self.admission_prefix_key(
                    &w.req.prompt_tokens,
                    &w.req.vision_images,
                    w.req.lora_hash(),
                    usize::MAX,
                );
                let bound = key.as_slice().len();
                (Arc::new(key), bound)
            })
    }

    fn recall_longest(&self, keys: &[u64]) -> usize {
        self.hostkv
            .as_ref()
            .and_then(|s| s.history.longest(keys))
            .unwrap_or(0)
    }

    /// Native boundary that admission can use as is, in blocks.
    fn recall_native(&mut self, keys: &[u64], tenant: u64) -> usize {
        let resident = &keys[..self.kv_pool.match_prefix_len(keys)];
        let usable = self.hostkv_native_limit(resident, tenant);
        self.peek_matched_prefix_blocks(&resident[..usable])
    }

    /// A native request past its wait limit that still lacks blocks. Restores take blocks
    /// before admission, so one queued behind it must not start first.
    fn recall_yields_to(&self, w: &WaitingRequest) -> bool {
        w.wait_steps >= self.lpm_max_wait_steps
            && !self.hostkv_waits(w)
            && Self::recall_live(&w.req)
            && !self.whole_prompt_fits(&w.req)
            && !self.is_waiting_on_prefix_leader(w)
            && !self.should_hold_long_waiting_for_lane(&w.req)
            && {
                let (key, _) = self.recall_key(w);
                let resident = self.kv_pool.match_prefix_len(key.as_slice());
                !self.resident_prefix_fits(&w.req, &key.as_slice()[..resident])
            }
    }

    /// A leader that is cancelled but still queued will not do anything for its choices.
    fn recall_follows(&self, w: &WaitingRequest) -> bool {
        self.is_waiting_on_prefix_leader(w)
            && !self.waiting.iter().any(|leader| {
                w.req.prefix_leader_id == Some(leader.req.id) && !Self::recall_live(&leader.req)
            })
    }

    fn recall_live(req: &GenerateRequest) -> bool {
        !req.cancel.is_cancelled() && !req.tx.is_closed() && req.sampling.max_tokens > 0
    }

    /// Avoid adopting a checkpoint whose winning native chain lacks draft context.
    /// Use a non-metered native match for the actual admission limit. Read-only
    /// estimates continue to use the directory (no temporary pins during ranking).
    pub(super) fn hostkv_native_limit(&mut self, resident: &[u64], tenant: u64) -> usize {
        if !self.hostkv_prefix_enabled() {
            return resident.len();
        }
        let (Some(s), Some(cache)) = (&self.hostkv, &self.hybrid_cache) else {
            return resident.len();
        };
        if s.draft.pages == 0 {
            return resident.len();
        }
        let n = self.peek_matched_prefix_blocks(resident);
        if n == 0 {
            return 0;
        }
        let seq_id = self.next_temp_embed_id;
        self.next_temp_embed_id = seq_id.wrapping_add(1);
        let key = PrefixKey {
            block_hashes: resident[..n].to_vec(),
        };
        let Ok(hit) = self
            .kv_pool
            .register_prefix_unmetered(seq_id, &key, n, tenant)
        else {
            return 0;
        };
        let usable = self
            .kv_pool
            .block_table(seq_id)
            .and_then(|table| {
                (1..=hit.cached_blocks).rev().find(|&i| {
                    cache
                        .get(resident[i - 1])
                        .is_some_and(|e| matches!(e.state, HybridStateKind::GdnSlot(_)))
                        && s.draft
                            .ready(&table[..i], |id| s.draft_blocks.valid(&self.kv_pool, id))
                })
            })
            .unwrap_or(0);
        self.kv_pool.free_sequence(seq_id);
        usable
    }

    fn recall_matches(&self, w: &WaitingRequest, target: &Target) -> bool {
        if w.ram.miss.is_some() || !Self::recall_live(&w.req) || w.req.lora_hash() != target.tenant
        {
            return false;
        }
        self.hostkv.as_ref().is_some_and(|s| {
            let (key, bound) = self.recall_key(w);
            s.history.can_join_restore(
                target.key.as_slice(),
                key.as_slice(),
                bound,
                w.req.id == target.owner,
            )
        })
    }

    fn release_waiters(&mut self, target: &Target, attempted: bool) -> bool {
        let mut found = false;
        for i in 0..self.waiting.len() {
            if self.recall_matches(&self.waiting[i], target) {
                let ram = &mut self.waiting[i].ram;
                ram.blocked = None;
                ram.tried |= attempted;
                found = true;
            } else if self.waiting[i].ram.tried && self.waiting[i].ram.copying() {
                // It could borrow this prefix, but not keep the batch alive.
                self.recheck_borrower(i);
            }
        }
        found
    }

    pub(super) fn hostkv_prune_waiters(&mut self) {
        let Some(s) = &self.hostkv else { return };
        let mut cancelled = false;
        for i in 0..s.recall.flight.len() {
            let Some(s) = &self.hostkv else { return };
            let f = &s.recall.flight[i];
            if !f.cancelled
                && !self.recall_wanted(&f.target)
                && let Some(s) = &mut self.hostkv
            {
                let f = &mut s.recall.flight[i];
                f.cancelled = true;
                s.history.cancel(f.batch_id);
                cancelled = true;
            }
        }
        if cancelled {
            for i in 0..self.waiting.len() {
                if self.waiting[i].ram.tried && self.waiting[i].ram.copying() {
                    self.recheck_borrower(i);
                }
            }
        }
        while let Some(i) = self.hostkv.as_ref().and_then(|s| {
            s.recall
                .ready
                .iter()
                .position(|r| !self.recall_wanted(&r.target))
        }) {
            self.release_ready(i);
        }
    }

    fn release_ready(&mut self, i: usize) {
        let Some(s) = &mut self.hostkv else { return };
        let ready = s.recall.ready.swap_remove(i);
        self.release_waiters(&ready.target, true);
        if let Some(cache) = &mut self.hybrid_cache {
            ready.lease.release(&mut self.kv_pool, cache);
        }
    }

    /// Native pressure takes priority over unread restore leases.
    pub(super) fn hostkv_yield_published(&mut self) -> bool {
        let count = self.hostkv_restore_ready();
        for i in (0..count).rev() {
            self.release_ready(i);
        }
        count != 0
    }

    /// Fill available positions in a single scan. An empty slice drains
    /// sleep/shutdown dependencies without starting any new transfer.
    pub(crate) fn hostkv_poll_restore(&mut self, batches: &mut [Option<HostKvSnapshotBatch>]) {
        let accept = !batches.is_empty();
        if !self.hostkv_prefix_enabled() {
            return;
        }
        self.hostkv_prune_waiters();
        let (Some(s), Some(cache)) = (&mut self.hostkv, &self.hybrid_cache) else {
            return;
        };
        let active = |id: &u64| {
            self.running.iter().any(|r| r.req.id == *id)
                || self.lane.jobs.iter().any(|j| j.req.id == *id)
        };
        s.recall.tried.retain(active);
        s.recall.counted.retain(active);
        s.recall
            .credit
            .retain(|id, _| active(id) || self.waiting.iter().any(|w| w.req.id == *id));
        s.recall.hold = None;
        let busy = s.recall.flight.len() + s.recall.ready.len();
        let idle = busy == 0;
        if idle && (!accept || (!s.history.save_in_flight() && s.history.usage().0 == 0)) {
            s.recall.keys.clear();
            for w in &mut self.waiting {
                w.ram.blocked = None;
                w.ram.looked = None;
            }
            return;
        }
        // The caller supplies the total window, including outstanding leases.
        let width = batches.len().min(COPY_DEPTH);
        // With no checkpoint slots, still look up the first candidate so
        // prepare can fall back to native admission instead of waiting.
        let slots = width
            .min(cache.gdn_slot_capacity().max(1))
            .saturating_sub(busy);
        let mut may_start = slots > 0;
        self.recall_check_native(false);
        let full = accept && self.recall_full();
        // One cached u64 per active block in total. Count short keys as at least
        // 16 words for the Arc and map entry. A miss here never rules out a restore.
        let mut words = self.kv_pool.total_blocks();
        let mut keys = HashMap::new();
        let mut started = 0;
        let mut checked = 0;
        // Wait for a longer RAM prefix even when another restore is ahead of us.
        for i in 0..self.waiting.len() {
            let can_start = started < slots;
            if full && self.recall_settled(i, can_start) {
                may_start &= !self.recall_held();
                continue;
            }
            let w = &mut self.waiting[i];
            w.ram.native = false;
            w.ram.looked = full.then_some(can_start);
            // A request overtaken while short of capacity keeps counting through other copies.
            let counting = w.ram.blocked.take() == Some(true);
            let w = &self.waiting[i];
            if w.ram.miss.is_some() {
                continue;
            }
            let (id, tenant) = (w.req.id, w.req.lora_hash());
            let (shared_key, bound) = self.recall_key(w);
            let key = shared_key.as_slice();
            let longest = self.recall_longest(&key[..bound]);
            let cost = shared_key.block_hashes.capacity().max(16);
            if cost <= words {
                words -= cost;
                keys.insert(w.enqueued_at_cycle, (shared_key.clone(), longest));
            } else if longest == 0
                && !self.hostkv.as_ref().is_some_and(|s| {
                    // A leased endpoint can outlive its directory entry.
                    s.recall
                        .flight
                        .iter()
                        .any(|f| key.starts_with(f.target.key.as_slice()))
                        || s.recall
                            .ready
                            .iter()
                            .any(|r| key.starts_with(r.target.key.as_slice()))
                })
            {
                self.waiting[i].ram.miss = key.first().map(|v| *v as u8);
                continue;
            }
            if !Self::recall_live(&w.req) {
                continue;
            }
            if w.ram.tried || !accept {
                // A newly started batch is handled once for the whole queue below.
                if started == 0 {
                    self.recall_join(i, key, tenant);
                }
                continue;
            }
            let mut n = longest;
            if n == 0 {
                continue;
            }
            let mut wait = None;
            // A choice whose leader can still run starts nothing, but it waits like the leader
            // does. That one can be cancelled at any time, with no poll before admission.
            let start = may_start && !self.recall_follows(w);
            // A usable native checkpoint may be past the last one saved to RAM.
            let native = self.recall_native(key, tenant);
            if start {
                let prompt_len = self.waiting[i].req.prompt_tokens.len();
                while n > native {
                    while may_start && checked < i {
                        may_start = !self.recall_yields_to(&self.waiting[checked]);
                        checked += 1;
                    }
                    // A caller must not reserve a second destination for its
                    // own fallback, or for a copy that a peer already issued.
                    if !may_start || self.recall_busy(id, &key[..n]) {
                        wait = Some(counting);
                        break;
                    }
                    let target = Target {
                        key: PrefixKey {
                            block_hashes: key[..n].to_vec(),
                        },
                        tenant,
                        owner: id,
                        tail: prompt_len.div_ceil(self.kv_pool.block_size()) - n,
                    };
                    match self.hostkv_prepare_restore(target, native) {
                        Prepare::Started(b) => {
                            batches[started] = Some(b);
                            started += 1;
                            may_start = started < slots;
                            wait = Some(false);
                        }
                        Prepare::Wait { placement } => {
                            wait = Some(true);
                            if self.waiting[i].wait_steps >= self.lpm_max_wait_steps {
                                may_start = false;
                                if placement && !self.hostkv_slots_return_soon() {
                                    // Native admission needs neither this owner nor a slot.
                                    wait = None;
                                } else if let Some(s) = &mut self.hostkv {
                                    s.recall.hold = Some(id);
                                }
                            }
                        }
                        Prepare::Shorter => {
                            n = self.recall_longest(&key[..n - 1]);
                            continue;
                        }
                    }
                    break;
                }
            } else if native < n {
                wait = Some(counting);
                if counting
                    && self.waiting[i].wait_steps >= self.lpm_max_wait_steps
                    && let Some(s) = &mut self.hostkv
                {
                    s.recall.hold = Some(id);
                }
            }
            self.recall_answer(i, wait, &key[..native]);
        }
        self.recall_scanned(keys, started != 0);
    }

    fn hostkv_prepare_restore(&mut self, target: Target, native: usize) -> Prepare {
        let (Some(s), Some(cache)) = (&self.hostkv, &self.hybrid_cache) else {
            return Prepare::Shorter;
        };
        let keys = target.key.as_slice();
        let n = keys.len();
        let fallback = native.checked_sub(1).map(|i| keys[i]);
        if cache.gdn_slot_capacity() <= usize::from(fallback.is_some()) {
            return Prepare::Shorter;
        }
        let independent = self.hostkv_others_progress()
            || s.history.restore_in_flight()
            || !s.recall.ready.is_empty();
        let shortage = |placement| {
            if independent {
                Prepare::Wait { placement }
            } else {
                Prepare::Shorter
            }
        };
        let Some(pages) = s.history.pages(keys) else {
            return Prepare::Shorter;
        };
        let Some(shared) = onecat_kv::hostkv_restore::prepare_draft_prefix(
            &mut self.kv_pool,
            cache,
            keys,
            n.saturating_sub(s.draft.pages),
            None,
            |pool, id| s.draft_blocks.valid(pool, id),
        ) else {
            return Prepare::Shorter;
        };
        // Exact owner feasibility after unrelated requests drain. Tail allocation is
        // still the native allocator's job and can use its normal owner fallback.
        let dcp = self.kv_pool.dcp_size();
        let mut owners = vec![0; dcp];
        for page in &pages[shared..] {
            owners[page.owner] += 1;
        }
        if owners.iter().enumerate().any(|(owner, &need)| {
            need > self
                .kv_pool
                .total_blocks()
                .saturating_sub(owner)
                .div_ceil(dcp)
        }) {
            return Prepare::Shorter;
        }
        let pin = self.kv_pool.count_unpinned_prefix_blocks(&keys[..shared]);
        // Don't give the next destination the space an earlier taker needs.
        let tail = target.tail + s.recall.reserved_tail();
        let (decoders, next_decode_blocks) = self.decode_block_demand();
        let reserve = next_decode_blocks.max(
            self.policy
                .watermark()
                .reserved_blocks(decoders, self.kv_pool.total_blocks()),
        );
        if pin + (n - shared) + tail + reserve > self.effective_free_kv_blocks() {
            return shortage(false);
        }
        let seq_id = self.next_temp_embed_id;
        self.next_temp_embed_id = seq_id.wrapping_add(1);
        let (Some(s), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) else {
            return Prepare::Shorter;
        };
        if let Some(h) = fallback {
            cache.pin(h);
        }
        let draft_blocks = &s.draft_blocks;
        let batch = RestoreRequest {
            seq_id,
            key: &target.key,
            blocks: n,
            lora_adapter_hash: target.tenant,
        }
        .prepare(
            &mut s.history,
            &mut self.kv_pool,
            cache,
            shared,
            s.draft,
            |pool, id| draft_blocks.valid(pool, id),
        );
        if let Some(b) = &batch {
            // Other requests can allocate blocks and run throughout the transfer.
            // The private targets get a RAM page only upon successful publication.
            for &(block, _) in &b.indices {
                s.bindings
                    .reserve_restore(&self.kv_pool, &mut s.history, block);
            }
            s.recall.stats.submitted += 1;
            s.recall.flight.push(Flight {
                target,
                seq_id,
                slot: b.states[0].0,
                batch_id: b.batch_id,
                draft_blocks: b.draft_blocks.clone(),
                fallback,
                cancelled: false,
            });
        } else if let Some(h) = fallback {
            cache.unpin(h);
        }
        self.sync_hybrid_evictions();
        self.sync_state_unit_evictions(false);
        batch.map_or_else(|| shortage(true), Prepare::Started)
    }

    /// Call once after `History::complete` returns its all-rank verdict, before any
    /// new history mutations. True means the destination, including draft KV,
    /// is readable. An error is an engine failure.
    pub fn hostkv_finish_restore(&mut self, batch_id: u64, adopted: bool) -> Result<()> {
        let Some(s) = &mut self.hostkv else {
            return Ok(());
        };
        if s.history.restoring_batch(batch_id) {
            return Ok(());
        }
        let Some(i) = s.recall.flight.iter().position(|f| f.batch_id == batch_id) else {
            return Ok(());
        };
        let f = s.recall.flight.swap_remove(i);
        // A request joining after cancellation still gets its own attempt.
        let members = self.release_waiters(&f.target, !f.cancelled);
        self.sync_hybrid_evictions();
        self.sync_state_unit_evictions(false);
        let adopted = adopted && !f.cancelled && members;
        if adopted && let Some(s) = &mut self.hostkv {
            s.draft_blocks.restored(&self.kv_pool, &f.draft_blocks);
        }
        let fallback = f.fallback;
        let result = self.hostkv_publish_restore(f, adopted);
        if let Some(h) = fallback {
            self.unpin_hybrid_hash(h);
        }
        if let Some(s) = &mut self.hostkv
            && let Ok(Some(ready)) = &result
        {
            s.recall.stats.published += u64::from(ready.lease.tokens() > ready.native_tokens);
            tracing::debug!(
                batch_id,
                tokens = ready.lease.tokens(),
                "Host KV restore published"
            );
        }
        self.sync_hybrid_evictions();
        self.sync_state_unit_evictions(false);
        if let Some(ready) = result?
            && let Some(s) = &mut self.hostkv
        {
            s.recall.ready.push(ready);
        }
        Ok(())
    }

    fn hostkv_publish_restore(&mut self, f: Flight, adopted: bool) -> Result<Option<Ready>> {
        let keys = f.target.key.as_slice();
        let n = keys.len();
        if adopted {
            self.hostkv_replace_draft_holes(f.seq_id, keys);
        }
        let shared = self.kv_pool.match_prefix_len(keys);
        let usable = self.hostkv_native_limit(&keys[..shared], f.target.tenant);
        let native = self.peek_matched_prefix_blocks(&keys[..usable]);
        let (Some(s), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) else {
            return Ok(None);
        };
        if !adopted {
            abort_restore(&mut self.kv_pool, cache, f.seq_id, f.slot);
            return Ok(None);
        }
        let Some(pages) = s.history.pages(keys) else {
            abort_restore(&mut self.kv_pool, cache, f.seq_id, f.slot);
            return Ok(None);
        };
        let bs = self.kv_pool.block_size();
        let mut bind_result = Ok(());
        // Keep the actual native winner on a complete race, even if currently unpinned.
        let peer = keys.last().copied().filter(|_| native == n);
        if let Some(h) = peer {
            cache.pin(h);
        }
        let result = publish_restored(
            &mut self.kv_pool,
            cache,
            RestoredBoundary {
                seq_id: f.seq_id,
                key: &f.target.key,
                blocks: n,
                slot: f.slot,
                is_fork: false,
                session_id: None,
                parent_hash: None,
                rebuild_tokens: n * bs,
            },
            |pool, winners| {
                if !s.draft.ready(winners, |id| s.draft_blocks.valid(pool, id)) {
                    return false;
                }
                // The native helper computes the winning chain before committing it.
                // Only its private suffix takes a RAM binding; displaced blocks do not.
                bind_result = winners[shared..].iter().zip(&pages[shared..]).try_for_each(
                    |(&block, &page)| s.bindings.restore(pool, &mut s.history, block, page),
                );
                bind_result.is_ok()
            },
        );
        if let Some(h) = peer {
            cache.unpin(h);
        }
        bind_result?;
        if result.is_ok() {
            s.anchor_ram_parents(&mut self.kv_pool, &keys[shared..]);
        }
        Ok(result.ok().map(|lease| Ready {
            target: f.target,
            lease,
            native_tokens: native * bs,
        }))
    }
}

enum Prepare {
    Started(HostKvSnapshotBatch),
    /// `placement`: enough blocks in total, but not on the right owners, or no free slot.
    Wait {
        placement: bool,
    },
    Shorter,
}

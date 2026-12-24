// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Retain native save sources across the scheduler/transfer handoff.
use std::time::Instant;

use onecat_hostkv::{
    draft::DraftWindow,
    prefix::{COPY_DEPTH, Checkpoint, History},
    queue::{SaveQueue, Skipped},
};
use onecat_kv::{
    HybridPrefixCache, HybridStateKind, PagedKvPool, PrefixKey, hostkv_save::PrefixSource,
};
use onecat_models::HostKvSnapshotBatch;

use super::{
    ContinuousScheduler,
    hostkv::{SaveKind, SaveRequest},
    vision_prefix::prefix_key_for_end,
};
use crate::request::GenerateRequest;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HostKvSaveStats {
    pub queued: u64,
    pub submitted: u64,
    pub published: u64,
    pub reused: u64,
    pub source_unavailable: u64,
    pub draft_unavailable: u64,
    /// Candidate count or aggregate source-chain limit, including displaced forks.
    pub source_budget: u64,
    /// Snapshot capacity refused the save, possibly before acquiring a source.
    pub ram_budget: u64,
    pub binding_unavailable: u64,
    pub native_pressure: u64,
    pub superseded: u64,
    pub cancelled: u64,
    pub failed: u64,
    /// Most sources held at once, queued and submitted.
    pub peak_held: u64,
    /// Of the saves that were submitted.
    pub max_queue_us: u64,
}

struct SaveSource {
    checkpoint: Checkpoint,
    key: PrefixKey,
    blocks: PrefixSource,
    anchor: u64,
    slot: i32,
    held_since: Instant,
}

impl SaveSource {
    fn acquire(
        pool: &mut PagedKvPool,
        cache: &mut HybridPrefixCache,
        key: PrefixKey,
        checkpoint: Checkpoint,
    ) -> Option<Self> {
        let &anchor = key.as_slice().last()?;
        let HybridStateKind::GdnSlot(slot) = cache.get(anchor)?.state else {
            return None;
        };
        let blocks = pool.hold_prefix_source(checkpoint.request, &key)?;
        cache.hold(anchor);
        Some(Self {
            checkpoint,
            key,
            blocks,
            anchor,
            slot,
            held_since: Instant::now(),
        })
    }

    fn release(self, pool: &mut PagedKvPool, cache: &mut HybridPrefixCache) {
        cache.release_hold(self.anchor);
        self.blocks.release(pool);
    }
}

struct InFlight {
    batch_id: u64,
    source: SaveSource,
    cancelled: bool,
}

pub(super) struct HostKvSaves {
    queue: SaveQueue<SaveSource>,
    in_flight: Vec<InFlight>,
    stats: HostKvSaveStats,
}

impl HostKvSaves {
    pub(super) fn queued(&self) -> usize {
        self.queue.pending.len()
    }

    pub(super) fn cancelled_in_flight(&self) -> usize {
        self.in_flight
            .iter()
            .filter(|batch| batch.cancelled)
            .count()
    }

    /// Source limits cover queued and issued work together. History separately
    /// admits exact RAM payload bytes when the next transfer is prepared.
    pub(super) fn new(max_slots: usize, max_blocks: usize) -> Self {
        Self {
            queue: SaveQueue::new(max_slots, max_blocks),
            in_flight: Vec::new(),
            stats: HostKvSaveStats::default(),
        }
    }

    fn enqueue(
        &mut self,
        pool: &mut PagedKvPool,
        cache: &mut HybridPrefixCache,
        key: PrefixKey,
        checkpoint: Checkpoint,
    ) {
        let issued = self.in_flight.iter().map(|f| f.source.key.len());
        let old = self.queue.enqueue(
            checkpoint.candidate(key.len()),
            issued,
            |s| s.checkpoint.candidate(s.key.len()),
            || SaveSource::acquire(pool, cache, key, checkpoint),
        );
        match old {
            Err(Skipped::Superseded) => {
                self.stats.superseded += 1;
                return;
            }
            Err(Skipped::Budget) => {
                self.stats.source_budget += 1;
                return;
            }
            Err(Skipped::Unavailable) => {
                self.stats.source_unavailable += 1;
                return;
            }
            Ok(Some(old)) => {
                if old.checkpoint.kind.is_turn() {
                    self.stats.superseded += 1;
                } else {
                    self.stats.source_budget += 1;
                }
                old.release(pool, cache);
            }
            Ok(None) => {}
        }
        self.stats.queued += 1;
        let held = self.queued() + self.in_flight.len();
        self.stats.peak_held = self.stats.peak_held.max(held as u64);
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "used by the coordinator save entry point"
    )]
    fn submit(
        &mut self,
        mut source: SaveSource,
        history: &mut History,
        pool: &mut PagedKvPool,
        cache: &mut HybridPrefixCache,
        bindings: &[i32],
        draft: DraftWindow,
        draft_ready: bool,
    ) -> Option<HostKvSnapshotBatch> {
        if draft_ready {
            let keys = source.key.as_slice();
            let blocks = source.blocks.blocks();
            let reused = history.longest(keys) == Some(keys.len());
            let skips = history.capacity_skips();
            if let Some(batch) = (SaveRequest {
                keys,
                blocks,
                slot: source.slot,
                checkpoint: Checkpoint {
                    next: std::mem::take(&mut source.checkpoint.next),
                    ..source.checkpoint
                },
            })
            .prepare(history, bindings, draft, |_| draft_ready)
            {
                self.stats.submitted += 1;
                let queue_us = source.held_since.elapsed().as_micros() as u64;
                self.stats.max_queue_us = self.stats.max_queue_us.max(queue_us);
                self.in_flight.push(InFlight {
                    batch_id: batch.batch_id,
                    source,
                    cancelled: false,
                });
                return Some(batch);
            }
            if reused {
                self.stats.reused += 1;
            } else if history.capacity_skips() != skips {
                self.stats.ram_budget += 1;
            } else {
                self.stats.binding_unavailable += 1;
            }
        } else {
            self.stats.draft_unavailable += 1;
        }
        source.release(pool, cache);
        None
    }

    fn cancel(
        &mut self,
        history: &mut History,
        pool: &mut PagedKvPool,
        cache: &mut HybridPrefixCache,
        mut cancelled: impl FnMut(u64) -> bool,
    ) {
        for _ in 0..self.queued() {
            if let Some(source) = self.queue.pending.pop_front() {
                if cancelled(source.checkpoint.request) {
                    self.stats.cancelled += 1;
                    source.release(pool, cache);
                } else {
                    self.queue.pending.push_back(source);
                }
            }
        }
        for batch in self
            .in_flight
            .iter_mut()
            .filter(|b| !b.cancelled && cancelled(b.source.checkpoint.request))
        {
            batch.cancelled = true;
            history.cancel(batch.batch_id);
            self.stats.cancelled += 1;
        }
    }

    fn finish(
        &mut self,
        pool: &mut PagedKvPool,
        cache: &mut HybridPrefixCache,
        batch_id: u64,
        adopted: bool,
    ) {
        if let Some(i) = self.in_flight.iter().position(|b| b.batch_id == batch_id) {
            let batch = self.in_flight.swap_remove(i);
            if adopted {
                self.stats.published += 1;
            } else if !batch.cancelled {
                self.stats.failed += 1;
            }
            batch.source.release(pool, cache);
        }
    }
}

impl ContinuousScheduler {
    pub(super) fn hostkv_note_source_unavailable(&mut self) {
        if let Some(state) = &mut self.hostkv {
            state.saves.stats.source_unavailable += 1;
        }
    }

    // MTP already includes the first successor in the key. Only the next
    // block can diverge at this boundary. Never inspect speculative output.
    pub(super) fn hostkv_successor<'a>(&self, req: &'a GenerateRequest, end: usize) -> &'a [i32] {
        let start = end + usize::from(self.mtp_prefix_next);
        let tail = req.prompt_tokens.get(start..).unwrap_or_default();
        &tail[..tail.len().min(self.kv_pool.block_size())]
    }

    pub(super) fn hostkv_turn(&self, req: &GenerateRequest, end: usize) -> bool {
        let bs = self.kv_pool.block_size();
        end == (req.prompt_tokens.len().saturating_sub(1) / bs) * bs
    }

    pub(super) fn hostkv_checkpoint(
        &self,
        req: &GenerateRequest,
        end: usize,
        tier: onecat_kv::CheckpointTier,
        splits: &[usize],
    ) -> Option<Checkpoint> {
        Some(Checkpoint {
            kind: self.hostkv_save_kind(req, end, tier, splits)?,
            request: req.id,
            session: req.sampling.session_id,
            next: self.hostkv_successor(req, end).into(),
        })
    }

    pub(super) fn hostkv_save_kind(
        &self,
        req: &GenerateRequest,
        end: usize,
        tier: onecat_kv::CheckpointTier,
        splits: &[usize],
    ) -> Option<SaveKind> {
        let turn = self.hostkv_turn(req, end);
        match (turn, splits.binary_search(&end).is_ok()) {
            (true, true) => Some(SaveKind::TurnAtFork),
            (true, false) => Some(SaveKind::Turn),
            (false, true) => Some(SaveKind::Fork),
            (false, false) if tier == onecat_kv::CheckpointTier::Endpoint => Some(SaveKind::Turn),
            (false, false) => None,
        }
    }

    /// Canonicalize only the pages covered by an exact completed checkpoint.
    /// For DFlash2, a pre-existing canonical peer must have the required draft window.
    pub(super) fn hostkv_commit_prefix(&mut self, key: &PrefixKey, seq_id: u64) -> bool {
        self.hostkv_replace_draft_holes(seq_id, key.as_slice());
        let Some(state) = &mut self.hostkv else {
            return false;
        };
        let ready = onecat_kv::hostkv_restore::try_commit_prefix_key(
            &mut self.kv_pool,
            seq_id,
            key,
            |pool, blocks| {
                blocks.len() == key.len()
                    && state
                        .draft
                        .ready(blocks, |id| state.draft_blocks.valid(pool, id))
            },
        );
        if let Some(shared) = ready {
            state.anchor_ram_parents(&mut self.kv_pool, &key.as_slice()[shared..]);
            self.recall_native_added();
        } else {
            state.saves.stats.draft_unavailable += 1;
        }
        ready.is_some()
    }

    pub(super) fn hostkv_checkpoint_key(
        &self,
        req: &GenerateRequest,
        end: usize,
        confirmed: usize,
        hash: u64,
    ) -> Option<PrefixKey> {
        let bs = self.kv_pool.block_size();
        if end == 0 || !end.is_multiple_of(bs) || end > confirmed || end >= req.prompt_tokens.len()
        {
            return None;
        }
        let key = prefix_key_for_end(
            &req.prompt_tokens,
            &req.vision_images,
            req.lora_hash(),
            bs,
            end,
            self.mtp_prefix_next,
        );
        (key.len() == end / bs && key.as_slice().last() == Some(&hash)).then_some(key)
    }

    pub(super) fn hostkv_queue_checkpoint(&mut self, key: PrefixKey, checkpoint: Checkpoint) {
        let (Some(state), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) else {
            return;
        };
        // Only the RAM save is optional: the caller has already registered the
        // native prefix and checkpoint, and active bindings still use History.
        // The plan leaves no payload at all if it could not hold one endpoint.
        if state.history.budget().prefix_bytes == 0 {
            state.saves.stats.ram_budget += 1;
            return;
        }
        state
            .saves
            .enqueue(&mut self.kv_pool, cache, key, checkpoint);
    }

    #[cfg(test)]
    pub(crate) fn hostkv_next_save(&mut self) -> Option<HostKvSnapshotBatch> {
        let mut batch = None;
        self.hostkv_poll_saves(std::slice::from_mut(&mut batch));
        batch
    }

    /// Fill the free part of the caller's window after staging the bindings.
    /// Sources remain pinned until each batch gets its last reply.
    pub(crate) fn hostkv_poll_saves(&mut self, batches: &mut [Option<HostKvSnapshotBatch>]) {
        self.hostkv_poll_save_cancellations();
        let Some(state) = self.hostkv.as_ref() else {
            return;
        };
        let width = batches.len().min(COPY_DEPTH);
        let free = width.saturating_sub(state.history.saving());
        if free == 0 {
            return;
        }
        if state.history.restore_yielded() {
            self.hostkv_yield_queued_saves(self.decode_block_demand().1);
            if width == 1 {
                return;
            }
        }
        let (Some(state), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) else {
            return;
        };
        let (mut i, mut sent) = (0, 0);
        while sent < free && i < state.saves.queue.pending.len() {
            let source = &state.saves.queue.pending[i];
            // Let Main finish its last prompt block before copying the checkpoint.
            let handoff = self.running.iter().any(|s| !s.is_prefilling())
                && self.running.iter().any(|s| {
                    s.req.id == source.checkpoint.request
                        && s.is_prefilling()
                        && s.req.prompt_tokens.len() - s.prompt_processed
                            <= self.kv_pool.block_size()
                });
            if handoff || !state.history.save_ready(source.key.as_slice()) {
                // Keep the original single-batch FIFO. A wider window can skip
                // a conflict without moving the source or dropping its pins.
                if width == 1 {
                    break;
                }
                i += 1;
                continue;
            }
            let Some(source) = state.saves.queue.pending.remove(i) else {
                break;
            };
            let ready = state.draft.ready(source.blocks.blocks(), |id| {
                state.draft_blocks.valid(&self.kv_pool, id)
            });
            if let Some(batch) = state.saves.submit(
                source,
                &mut state.history,
                &mut self.kv_pool,
                cache,
                state.bindings.pages(),
                state.draft,
                ready,
            ) {
                batches[sent] = Some(batch);
                sent += 1;
            }
        }
    }

    /// Call only after History::complete returns its final verdict.
    pub(crate) fn hostkv_finish_save(&mut self, batch_id: u64, adopted: bool) {
        if let (Some(state), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) {
            if let Some(batch) = state
                .saves
                .in_flight
                .iter()
                .find(|b| b.batch_id == batch_id)
            {
                let published = if adopted {
                    batch.source.key.as_slice()
                } else {
                    &[]
                };
                state.recall.saved(published, &mut self.waiting);
            }
            state
                .saves
                .finish(&mut self.kv_pool, cache, batch_id, adopted);
        }
    }

    /// Sleep drains issued work only; queued sources have no device readers.
    /// True if any source was dropped, so that the caller publishes the new counts.
    pub(crate) fn hostkv_discard_queued_saves(&mut self) -> bool {
        let (Some(state), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) else {
            return false;
        };
        let dropped = state.saves.queued() as u64;
        state.saves.stats.cancelled += dropped;
        for source in state.saves.queue.pending.drain(..) {
            source.release(&mut self.kv_pool, cache);
        }
        dropped != 0
    }

    pub(crate) fn hostkv_has_saves(&self) -> bool {
        self.hostkv.as_ref().is_some_and(|state| {
            state.history.save_in_flight() || !state.saves.queue.pending.is_empty()
        })
    }

    pub(crate) fn hostkv_save_stats(&self) -> Option<HostKvSaveStats> {
        self.hostkv.as_ref().map(|state| state.saves.stats)
    }

    pub(crate) fn hostkv_save_cancelled(&self, id: u64) -> bool {
        self.hostkv.as_ref().is_some_and(|s| {
            s.saves
                .in_flight
                .iter()
                .any(|b| b.batch_id == id && b.cancelled)
        })
    }

    pub(super) fn hostkv_cancel_save(&mut self, seq_id: u64) {
        if let (Some(state), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) {
            state
                .saves
                .cancel(&mut state.history, &mut self.kv_pool, cache, |id| {
                    id == seq_id
                });
        }
    }

    /// Poll before applying rank replies. A request that finished normally has
    /// left both active sets; its save survives the output channel closing.
    pub(crate) fn hostkv_poll_save_cancellations(&mut self) {
        if let (Some(state), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) {
            state
                .saves
                .cancel(&mut state.history, &mut self.kv_pool, cache, |id| {
                    self.running
                        .iter()
                        .map(|s| &s.req)
                        .chain(self.lane.jobs.iter().map(|j| &j.req))
                        .find(|req| req.id == id)
                        .is_some_and(|req| req.cancel.is_cancelled() || req.tx.is_closed())
                });
        }
    }

    /// Yield unissued saves under native pressure. Once issued, the source can
    /// only be returned by an independently progressing completion.
    pub(super) fn hostkv_make_native_space(&mut self, needed: usize) -> bool {
        let missing = needed.saturating_sub(self.kv_pool.free_blocks());
        if missing == 0 || self.hostkv.is_none() {
            return false;
        }
        self.hostkv_yield_queued_saves(needed);
        let missing = needed.saturating_sub(self.kv_pool.free_blocks());
        missing != 0 && missing <= self.hostkv_reclaimable_save_blocks()
    }

    pub(crate) fn hostkv_yield_for_embed(&mut self, token_len: usize) {
        if !self.free_gdn_slots.is_empty() {
            self.hostkv_yield_queued_saves(token_len.div_ceil(self.kv_pool.block_size().max(1)));
        }
    }

    fn hostkv_yield_queued_saves(&mut self, needed: usize) {
        while needed > self.kv_pool.free_blocks() && self.hostkv_drop_queued_save() {}
    }

    pub(super) fn hostkv_wait_for_save_on_idle(&mut self) -> bool {
        while self.hostkv_drop_queued_save() {
            if self.select_next_waiting_idx().is_some() {
                return true;
            }
        }
        self.hostkv_reclaimable_save_blocks() != 0
    }

    pub(super) fn hostkv_prefill_waits_for_save(&self, budget: usize) -> bool {
        let reclaimable = self.hostkv_reclaimable_save_blocks();
        if reclaimable == 0 {
            return false;
        }
        let free = self.kv_pool.free_blocks();
        self.running.iter().enumerate().any(|(i, s)| {
            let left = s.req.prompt_tokens.len().saturating_sub(s.prompt_processed);
            let (chunk, _) = self.choose_prefill_chunk(i, left, budget);
            let needed = self.extra_kv_blocks_needed(s.req.id, s.prompt_processed, chunk);
            needed > free && needed - free <= reclaimable
        })
    }

    fn hostkv_drop_queued_save(&mut self) -> bool {
        let (Some(state), Some(cache)) = (&mut self.hostkv, &mut self.hybrid_cache) else {
            return false;
        };
        let Some(source) = state.saves.queue.pending.pop_back() else {
            return false;
        };
        state.saves.stats.native_pressure += 1;
        source.release(&mut self.kv_pool, cache);
        true
    }

    pub(super) fn hostkv_reclaimable_save_blocks(&self) -> usize {
        let Some(s) = &self.hostkv else {
            return 0;
        };
        let mut sources = s.saves.in_flight.iter().map(|b| &b.source.blocks);
        let Some(first) = sources.next() else {
            return 0;
        };
        first.reclaimable_blocks(&self.kv_pool, sources.next())
    }
}

#[cfg(test)]
#[path = "hostkv_save_tests.rs"]
mod tests;

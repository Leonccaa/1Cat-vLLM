// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_hostkv::{draft::DraftWindow, prefix::History};
use onecat_kv::PagedKvPool;

use super::{hostkv_bindings::HostKvBindings, hostkv_save::HostKvSaves};

pub(super) struct HostKvState {
    pub(super) history: History,
    pub(super) bindings: HostKvBindings,
    pub(super) draft: DraftWindow,
    pub(super) recall: super::hostkv_recall::RecallState,
    pub(super) saves: HostKvSaves,
    pub(super) draft_blocks: DraftBlocks,
    pub(super) transfers: super::hostkv_stats::Transfers,
}

impl HostKvState {
    // A physical eviction also removed the anchors of RAM-only ancestors.
    // Only the newly inserted suffix needs to recover them.
    pub(super) fn anchor_ram_parents(&self, pool: &mut PagedKvPool, inserted: &[u64]) {
        for &key in inserted {
            if self.history.has_endpoint(key) {
                pool.attach_state_anchor(key);
            }
        }
    }

    /// Main prefill and Lane chunks write draft context for every row they compute. Call
    /// once the forward has completed, before native deduplication can replace the blocks.
    /// Ordinary decode writes none and must not be reported here. Jump-forward and verify
    /// rounds do write, but only past the prompt, where no checkpoint is taken.
    pub(super) fn draft_written(
        &mut self,
        pool: &PagedKvPool,
        seq_id: u64,
        start: usize,
        end: usize,
    ) {
        if self.draft.pages != 0
            && let Some(table) = pool.block_table(seq_id)
        {
            self.draft_blocks.write(pool, table, start, end);
        }
    }
}

/// Leading rows of each global block that hold draft context, with the block generation
/// they were written under. A reallocated block starts over without an explicit reset.
/// Stays empty unless DFlash2 keeps its context in native blocks.
#[derive(Default)]
pub(super) struct DraftBlocks(Vec<(u64, usize)>);

impl DraftBlocks {
    pub(super) fn valid(&self, pool: &PagedKvPool, block: i32) -> bool {
        self.rows(pool, block) == pool.block_size()
    }

    fn rows(&self, pool: &PagedKvPool, block: i32) -> usize {
        let id = block as usize;
        self.0
            .get(id)
            .filter(|&&(generation, _)| generation == pool.block_generation(id))
            .map_or(0, |&(_, rows)| rows)
    }

    fn set(&mut self, pool: &PagedKvPool, block: i32, rows: usize) {
        if self.0.is_empty() {
            self.0.resize(pool.total_blocks(), (0, 0));
        }
        let id = block as usize;
        self.0[id] = (pool.block_generation(id), rows);
    }

    /// Chunks need not end on a block. A gap left by any other forward keeps the block
    /// incomplete, whatever is written after it.
    fn write(&mut self, pool: &PagedKvPool, table: &[i32], start: usize, end: usize) {
        let bs = pool.block_size();
        let blocks = table.iter().enumerate().take(end.div_ceil(bs));
        for (i, &block) in blocks.skip(start / bs) {
            let first = start.saturating_sub(i * bs);
            let rows = self.rows(pool, block);
            if first <= rows {
                self.set(pool, block, rows.max((end - i * bs).min(bs)));
            }
        }
    }

    /// Private targets of a restore that every rank finished. `-1` was not written.
    pub(super) fn restored(&mut self, pool: &PagedKvPool, targets: &[i32]) {
        for &block in targets.iter().filter(|&&id| id >= 0) {
            self.set(pool, block, pool.block_size());
        }
    }
}

#[cfg(test)]
#[path = "hostkv_draft_tests.rs"]
mod tests;

impl super::ContinuousScheduler {
    pub(super) fn hostkv_replace_draft_holes(&mut self, seq_id: u64, keys: &[u64]) {
        if let (Some(s), Some(cache)) = (&self.hostkv, &self.hybrid_cache)
            && s.draft.pages != 0
        {
            // If a peer still needs the old chain, canonicalization will
            // reject the incomplete window and leave this sequence private.
            let _ = onecat_kv::hostkv_restore::prepare_draft_prefix(
                &mut self.kv_pool,
                cache,
                keys,
                keys.len().saturating_sub(s.draft.pages),
                Some(seq_id),
                |pool, id| s.draft_blocks.valid(pool, id),
            );
        }
    }

    /// Install only after all ranks agree on the allocated pool and snapshot sizes.
    /// Rebuilding the scheduler after wake starts an empty, independent history.
    pub(crate) fn enable_hostkv(
        &mut self,
        tp: usize,
        budget: onecat_hostkv::prefix::Budget,
        segment: Option<onecat_hostkv::prefix::StateSegment>,
        draft: DraftWindow,
        lane: bool,
    ) -> anyhow::Result<()> {
        let history = History::new_with_segment(tp, budget, segment)
            .ok_or_else(|| anyhow::anyhow!("invalid Host KV geometry for TP{tp}"))?;
        let slots = self
            .hybrid_cache
            .as_ref()
            .map_or(0, |c| c.gdn_slot_capacity());
        self.hostkv = Some(HostKvState {
            history,
            bindings: HostKvBindings::new(&mut self.kv_pool, lane),
            draft,
            draft_blocks: Default::default(),
            recall: Default::default(),
            transfers: Default::default(),
            saves: HostKvSaves::new(slots, self.kv_pool.total_blocks()),
        });
        Ok(())
    }

    pub(crate) fn hostkv_take_bindings(
        &mut self,
        lane: bool,
    ) -> anyhow::Result<Vec<onecat_models::HostKvBinding>> {
        let Some(s) = &mut self.hostkv else {
            return Ok(Vec::new());
        };
        s.bindings.sync(&mut self.kv_pool, &mut s.history)?;
        s.transfers.dispatched();
        Ok(s.bindings.take(lane))
    }

    pub(crate) fn hostkv_poll_cancellations(&mut self) {
        self.hostkv_prune_waiters();
        self.hostkv_poll_save_cancellations();
    }

    pub(crate) fn hostkv_take_cancellations(&mut self) -> impl Iterator<Item = u64> + '_ {
        self.hostkv
            .iter_mut()
            .flat_map(|s| s.history.take_cancellations())
    }

    pub(crate) fn hostkv_retired(&mut self) -> Vec<u64> {
        let Some(s) = &mut self.hostkv else {
            return Vec::new();
        };
        // Removal can race a new GPU checkpoint or a replacement RAM copy.
        for key in s.history.take_lost_endpoints() {
            if !s.history.has_endpoint(key)
                && !self.hybrid_cache.as_ref().is_some_and(|c| c.contains(key))
            {
                onecat_kv::hostkv_restore::retire_checkpoint(&mut self.kv_pool, key);
            }
        }
        s.history.take_retired()
    }

    pub(crate) fn hostkv_rank_complete(
        &mut self,
        batch: u64,
        rank: usize,
        save: bool,
        success: bool,
    ) -> anyhow::Result<Option<bool>> {
        let cancelled = if save {
            self.hostkv_save_cancelled(batch)
        } else {
            self.hostkv_restore_cancelled(batch)
        };
        let Some(s) = &mut self.hostkv else {
            return Ok(None);
        };
        let Some(adopted) = s.history.complete(batch, rank, success) else {
            return Ok(None);
        };
        s.transfers.settle(save, adopted, cancelled);
        if save {
            self.hostkv_finish_save(batch, adopted);
        } else {
            self.hostkv_finish_restore(batch, adopted)?;
        }
        Ok(Some(adopted))
    }

    pub(crate) fn hostkv_busy(&self) -> bool {
        self.hostkv_has_saves() || self.hostkv_restore_in_flight()
    }

    pub(crate) fn release_hostkv(&mut self) {
        self.hostkv = None;
    }
}

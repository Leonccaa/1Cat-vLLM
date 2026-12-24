// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Prepare a high-capacity prefix copy without admitting a running request.
pub use onecat_hostkv::prefix::SaveKind;
use onecat_hostkv::{
    draft::DraftWindow,
    prefix::{History, Transfer},
};
use onecat_kv::{
    HybridPrefixCache, PagedKvPool, PrefixKey, hostkv_reserve::append_blocks_on_owners,
};
use onecat_models::{HostKvSnapshotBatch, HostKvSnapshotDirection};

fn batch(history: &History, t: Transfer, draft_blocks: Vec<i32>) -> HostKvSnapshotBatch {
    HostKvSnapshotBatch {
        batch_id: t.batch_id,
        segment: history.state_segment(t.state),
        direction: if t.save {
            HostKvSnapshotDirection::Save
        } else {
            HostKvSnapshotDirection::Restore
        },
        states: vec![(t.slot, t.state)],
        indices: t.indices,
        draft_blocks,
    }
}

/// Engine-selected complete RAM boundary. The caller holds any native fallback
/// checkpoint and reserves room for running requests before starting the copy.
pub struct RestoreRequest<'a> {
    pub seq_id: u64,
    pub key: &'a PrefixKey,
    pub blocks: usize,
    pub lora_adapter_hash: u64,
}

impl RestoreRequest<'_> {
    /// The caller limits sharing to the prefix with valid draft context.
    /// A successful batch owns the temporary sequence and its new state slot
    /// until the last rank replies. At that point bind the winning pages and
    /// publish, or abort both resources. The high-capacity backend has no
    /// HiCache mirrors. Drain detached state evictions after this call.
    pub fn prepare(
        &self,
        history: &mut History,
        pool: &mut PagedKvPool,
        cache: &mut HybridPrefixCache,
        shared: usize,
        draft: DraftWindow,
        valid: impl Fn(&PagedKvPool, i32) -> bool,
    ) -> Option<HostKvSnapshotBatch> {
        // The caller has pinned the fallback. If every remaining slot is
        // held, don't evict resident KV for a transfer we cannot start.
        if history.restore_in_flight() || !cache.can_alloc_checkpoint_slot() {
            return None;
        }
        let keys = self.key.as_slice().get(..self.blocks)?;
        let pages = history.pages(keys)?;
        let seq = self.seq_id;
        let first = pool
            .register_prefix_unmetered(seq, self.key, shared, self.lora_adapter_hash)
            .ok()?
            .cached_blocks;
        let prepared = (|| {
            let owners: Vec<_> = pages[first..].iter().map(|p| p.owner).collect();
            // Taking the slot first could evict an unrelated checkpoint even
            // when a DCP owner cannot supply the missing blocks.
            append_blocks_on_owners(pool, seq, &owners).ok()?;
            // The blocks just taken may already have freed a checkpoint slot.
            cache.sync_evictions(pool);
            let table = pool.block_table(seq)?;
            let blocks = draft.restore(table, first, |id| valid(pool, id))?;
            let slot = cache.alloc_checkpoint_slot()?;
            let Some(t) = history.begin_restore(keys, first, &table[first..], slot) else {
                cache.recycle_gdn_slot(slot);
                return None;
            };
            Some(batch(history, t, blocks))
        })();
        if prepared.is_none() {
            pool.free_sequence(seq);
        }
        prepared
    }
}

/// A ready, canonical boundary. Keep the native blocks and slot pinned until
/// all ranks finish. A turn may also be a fork; only the turn advances the
/// session. Reusing an existing checkpoint requires no additional transfer.
/// Send retired IDs to every rank before submitting the next save, so the
/// save thread reclaims their space before allocating the new records.
pub struct SaveRequest<'a> {
    pub keys: &'a [u64],
    pub blocks: &'a [i32],
    pub slot: i32,
    pub session: Option<u64>,
    pub kind: SaveKind,
}

impl SaveRequest<'_> {
    pub fn prepare(
        &self,
        history: &mut History,
        bindings: &[i32],
        draft: DraftWindow,
        valid: impl Fn(i32) -> bool,
    ) -> Option<HostKvSnapshotBatch> {
        let blocks = self.blocks.get(..self.keys.len())?;
        let draft_blocks = draft.save(blocks, valid)?;
        let t = history.begin_save(
            self.keys,
            blocks,
            bindings,
            self.slot,
            (self.kind, self.session),
        )?;
        Some(batch(history, t, draft_blocks))
    }
}

#[cfg(test)]
#[path = "hostkv_tests.rs"]
mod tests;

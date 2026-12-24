// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Once every rank has restored a boundary, publish it straight into the
//! native Radix and checkpoint directory, then keep both the canonical block chain and the
//! checkpoint slot that actually won protected until a request takes over.
//!
//! The engine owns the transfer, the temporary sequence (registered with
//! [`PagedKvPool::register_prefix_unmetered`] and extended to the boundary), the waits and
//! the all-rank verdict. This module only composes the existing native calls:
//! [`PagedKvPool::commit_prefix_key`], [`HybridPrefixCache::insert_checkpoint_with_meta`],
//! a temporary checkpoint hold and [`PagedKvPool::attach_state_anchor`]. Run the usual
//! eviction drains for old block hashes and detached anchors before republishing
//! a key, and sync state-unit evictions again after checkpoint insertion.

use crate::{CheckpointTier, HybridPrefixCache, HybridStateKind, PagedKvPool, PrefixKey};

/// The last state copy expired without an L2 offload.
pub fn retire_checkpoint(pool: &mut PagedKvPool, key: u64) {
    let blocks = pool.radix.detach_state_anchor_and_reclaim_unit(key);
    for id in blocks.block_ids {
        pool.recycle_radix_block(id);
    }
    pool.maybe_reset_overflow_latch();
}

/// A long restore may leave holes before its draft window. A shorter
/// endpoint needs private destinations from the first hole onward.
/// With no completed sequence this only limits sharing for the proposed
/// restore. Recheck the entire conflicting subtree just before publishing
/// a short prefill or restore. Live readers and GPU checkpoints win.
pub fn prepare_draft_prefix(
    pool: &mut PagedKvPool,
    cache: &HybridPrefixCache,
    keys: &[u64],
    window_start: usize,
    completed: Option<u64>,
    valid: impl Fn(&PagedKvPool, i32) -> bool,
) -> Option<usize> {
    let mut scanned = 0;
    let mut cut = None;
    let shared = pool.radix.visit_prefix_blocks(keys, |blocks| {
        if cut.is_none() {
            let skip = window_start.saturating_sub(scanned).min(blocks.len());
            cut = blocks[skip..]
                .iter()
                .position(|&id| !valid(pool, id))
                .map(|i| scanned + skip + i);
        }
        scanned += blocks.len();
    });
    let Some(cut) = cut else { return Some(shared) };
    let tree = &pool.radix;
    let root = *tree.hash_to_node.get(&keys[cut])?;
    let offset = tree.node(root)?.keys.iter().position(|&k| k == keys[cut])?;
    let mut parts = vec![(root, offset)];
    let mut i = 0;
    while let Some(&(id, keep)) = parts.get(i) {
        let node = tree.node(id)?;
        if node.lock_ref != 0 || node.keys[keep..].iter().any(|&k| cache.contains(k)) {
            return None;
        }
        parts.extend(node.children.values().map(|&child| (child, 0)));
        i += 1;
    }
    let Some(seq) = completed else {
        return Some(cut);
    };
    let replacement = pool.block_table(seq)?.get(cut..keys.len())?;
    if pool.seq_len(seq) / pool.block_size() < keys.len()
        || !replacement.iter().all(|&id| valid(pool, id))
    {
        return None;
    }
    // Remove children before their parents. Do not cross the shared boundary.
    for (id, keep) in parts.into_iter().rev() {
        let count = pool.radix.node(id)?.keys.len() - keep;
        let evicted = pool.radix.evict_blocks_from(count, Some(id));
        for id in evicted.block_ids {
            pool.recycle_radix_block(id);
        }
    }
    Some(cut)
}

/// A boundary that every participating rank reported as fully restored.
#[derive(Debug, Clone, Copy)]
pub struct RestoredBoundary<'a> {
    /// Temporary sequence that holds the target blocks. It is not in the running set.
    pub seq_id: u64,
    /// Native content key of the request. Only the first `blocks` entries are published.
    pub key: &'a PrefixKey,
    /// Complete boundary length in blocks.
    pub blocks: usize,
    /// Checkpoint slot written by this restore batch, not yet in the directory.
    pub slot: i32,
    pub is_fork: bool,
    pub session_id: Option<u64>,
    pub parent_hash: Option<u64>,
    pub rebuild_tokens: usize,
}

/// Why a restored boundary was not published. The temporary sequence and the batch slot
/// have already been released either way; the caller can retry or resume native prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreMiss {
    /// The temporary sequence does not end exactly at the boundary.
    Boundary,
    /// The block chain is not fully matchable after canonicalization.
    NotResident,
    /// Native deduplication picked blocks without all required auxiliary data.
    IncompleteContext,
    /// The checkpoint directory kept no GDN slot for the boundary.
    CheckpointRejected,
}

/// Temporary protection after publication: the temporary sequence still holds the canonical
/// block chain and the directory holds its winning slot until handoff.
#[must_use = "a published restore stays pinned until released"]
#[derive(Debug, PartialEq, Eq)]
pub struct RestoreLease {
    seq_id: u64,
    anchor: u64,
    slot: i32,
    tokens: usize,
}

impl RestoreLease {
    pub fn seq_id(&self) -> u64 {
        self.seq_id
    }

    /// Block hash that carries the checkpoint and the state anchor.
    pub fn anchor(&self) -> u64 {
        self.anchor
    }

    /// Checkpoint slot the directory actually kept (ours or an earlier pinned peer).
    pub fn slot(&self) -> i32 {
        self.slot
    }

    /// Published length `R` in tokens.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Drops the temporary protection. A taker must already hold its own block and
    /// checkpoint references. The published prefix then follows native retention.
    pub fn release(self, pool: &mut PagedKvPool, cache: &mut HybridPrefixCache) {
        cache.release_hold(self.anchor);
        pool.free_sequence(self.seq_id);
    }
}

/// Return the previously shared length on successful canonicalization.
/// A long restore may have initialized only its last draft window. If an
/// existing prefix would replace freshly computed draft blocks with holes,
/// keep the private table and skip attaching a checkpoint for this turn.
pub fn try_commit_prefix_key(
    pool: &mut PagedKvPool,
    seq_id: u64,
    key: &PrefixKey,
    ready: impl FnOnce(&PagedKvPool, &[i32]) -> bool,
) -> Option<usize> {
    let table = pool.block_table(seq_id)?;
    let n = (pool.seq_len(seq_id) / pool.block_size()).min(key.len());
    let mut winners = Vec::new();
    let shared = pool
        .radix
        .visit_prefix_blocks(&key.as_slice()[..n], |blocks| {
            winners.extend_from_slice(blocks);
        });
    winners.extend_from_slice(&table[shared..n]);
    if !ready(pool, &winners) {
        return None;
    }
    pool.commit_prefix_keys(seq_id, key.as_slice());
    Some(shared)
}

/// Publishes a boundary after all ranks succeeded. Registration and both protections happen
/// in this one call, so no admission or eviction can run in between. The batch slot is
/// consumed on every path: kept by the directory, recycled by native dedup, or recycled here.
/// The caller checks the prospective canonical chain for auxiliary data
/// before publication. Without a paged draft window, pass `|_, _| true`.
/// Keep the transferred target IDs until this returns. Compare them to the
/// lease sequence's table and release any displaced targets' RAM bindings
/// before allocating more blocks. Never detach the canonical peer's binding.
pub fn publish_restored(
    pool: &mut PagedKvPool,
    cache: &mut HybridPrefixCache,
    b: RestoredBoundary<'_>,
    ready: impl FnOnce(&PagedKvPool, &[i32]) -> bool,
) -> Result<RestoreLease, RestoreMiss> {
    let keys = b.key.as_slice();
    let tokens = b.blocks * pool.block_size();
    let table = pool.block_table(b.seq_id).map_or(0, <[i32]>::len);
    let exact = b.blocks > 0
        && b.blocks <= keys.len()
        && table == b.blocks
        && pool.seq_len(b.seq_id) == tokens;
    if !exact {
        abort_restore(pool, cache, b.seq_id, b.slot);
        return Err(RestoreMiss::Boundary);
    }
    let anchor = keys[b.blocks - 1];
    if try_commit_prefix_key(pool, b.seq_id, b.key, ready).is_none() {
        abort_restore(pool, cache, b.seq_id, b.slot);
        return Err(RestoreMiss::IncompleteContext);
    }
    if pool.match_prefix_len(&keys[..b.blocks]) != b.blocks {
        abort_restore(pool, cache, b.seq_id, b.slot);
        return Err(RestoreMiss::NotResident);
    }
    let _ = cache.insert_checkpoint_with_meta(
        anchor,
        tokens,
        HybridStateKind::GdnSlot(b.slot),
        CheckpointTier::Endpoint,
        b.is_fork,
        b.rebuild_tokens,
    );
    // Native dedup keeps a pinned peer and recycles our slot, or replaces an unpinned one.
    let Some(&HybridStateKind::GdnSlot(slot)) = cache.get(anchor).map(|e| &e.state) else {
        // Insertion recycled our slot already.
        pool.free_sequence(b.seq_id);
        return Err(RestoreMiss::CheckpointRejected);
    };
    if !b.is_fork {
        if let Some(parent) = b.parent_hash {
            cache.mark_parent_extended(parent, anchor);
        }
        if let Some(session) = b.session_id {
            cache.record_session_checkpoint(session, anchor);
        }
    }
    cache.hold(anchor);
    pool.attach_state_anchor(anchor);
    Ok(RestoreLease {
        seq_id: b.seq_id,
        anchor,
        slot,
        tokens,
    })
}

/// Releases a restore that will not be published (cancelled, partially refused or failed).
/// Call only after every issued transfer has finished. Nothing is registered.
pub fn abort_restore(
    pool: &mut PagedKvPool,
    cache: &mut HybridPrefixCache,
    seq_id: u64,
    slot: i32,
) {
    pool.free_sequence(seq_id);
    cache.recycle_gdn_slot(slot);
}

#[cfg(test)]
#[path = "hostkv_restore_tests.rs"]
mod tests;

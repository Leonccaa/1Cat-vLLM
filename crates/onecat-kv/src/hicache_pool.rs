// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — L2 HiCache integration, two-tier L1+L2 prefix restore & live Radix digest
// for `PagedKvPool`.

use std::collections::HashSet;

use anyhow::{Result, bail};

use crate::block_pool::{PagedKvPool, PrefixMatch, SequenceKvState};
use crate::hicache::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCacheMetrics, HiCachePrefetchOp,
    L2HostHiCache, PrefixL2Match,
};
use crate::radix_cache::{PrefixKey, TextBlockHashIter, root_prefix_seed};

impl PagedKvPool {
    /// An old turn can still be the GPU parent of a newer turn in HiCache.
    /// Keep its KV evictable unless the turn itself has a host snapshot.
    /// An unanchored GPU hit would hide that snapshot from the L2 lookup.
    pub fn discard_superseded_state(&mut self, hash: u64) {
        if self
            .hicache
            .as_ref()
            .is_some_and(|l2| l2.striped() && !l2.has_gdn_snapshot(hash))
        {
            self.radix.detach_state_anchor(hash, false);
        } else {
            self.reclaim_unit_evicted_state(hash, &crate::HybridStateKind::GdnSlot(-1), false);
        }
    }

    pub(crate) fn pop_radix_leaf(&mut self) -> Option<i32> {
        // A single-key leaf disappears during the pop. Its predecessor can
        // be the last block of a different (previously split) radix edge.
        let next = self.hicache.as_ref().filter(|h| h.striped()).and_then(|_| {
            let &(_, _, id) = self.radix.evictable_leaves.first()?;
            let leaf = self.radix.node(id)?;
            match leaf.keys.as_slice() {
                [.., prev, _] => Some(*prev),
                _ => self.radix.node(leaf.parent?)?.keys.last().copied(),
            }
        });
        let evicted = self.radix.evict_blocks(1);
        let id = *evicted.block_ids.first()?;
        if let Some(l2) = &mut self.hicache {
            let hash = evicted.hashes[0];
            let op = l2.record_evict(hash, id as usize, None, None);
            l2.note_leaf_pop(hash, next, op.is_some());
            if let Some(op) = op {
                self.overflow_mode_latched |= l2.striped();
                self.pending_evict_ops.push(op);
            }
        }
        self.evicted_hashes.extend(evicted.hashes);
        Some(id)
    }

    // The tail can fit while another DCP owner has only pinned slots.
    // Don't spend a snapshot on a chain known to have lost a block.
    pub(crate) fn can_attach_state(&self, reclaimed: &[u64]) -> bool {
        self.hicache
            .as_ref()
            .is_some_and(|l2| !l2.striped() || reclaimed.iter().all(|&h| l2.contains(h)))
    }

    /// Enables the bounded L2 CPU host HiCache backing evicted L1 KV blocks & GDN snapshots.
    pub fn enable_hicache(&mut self, max_bytes: usize, bytes_per_block: usize) {
        if max_bytes > 0 && bytes_per_block > 0 {
            self.hicache =
                Some(L2HostHiCache::new(max_bytes, bytes_per_block).with_dcp_size(self.dcp_size));
        } else {
            self.hicache = None;
        }
    }

    pub fn has_striped_history(&self) -> bool {
        self.hicache.as_ref().is_some_and(L2HostHiCache::striped)
    }

    pub fn stripe_history(
        &mut self,
        rows: usize,
        segments: usize,
    ) -> Option<crate::hicache::Segments> {
        self.hicache
            .as_mut()
            .and_then(|h| h.enable_stripes(rows, segments))
    }

    /// Caps concurrent host GDN/SWA snapshots tracked in L2 to match `RankHiCacheHost`.
    #[inline]
    pub fn set_hicache_max_gdn_snapshots(&mut self, max_gdn_snapshots: usize) {
        if let Some(ref mut l2) = self.hicache {
            l2.set_max_gdn_snapshots(max_gdn_snapshots);
        }
    }

    #[inline]
    pub fn has_hicache(&self) -> bool {
        self.hicache.is_some()
    }

    #[inline]
    pub fn hicache(&self) -> Option<&L2HostHiCache> {
        self.hicache.as_ref()
    }

    #[inline]
    pub fn hicache_mut(&mut self) -> Option<&mut L2HostHiCache> {
        self.hicache.as_mut()
    }

    #[inline]
    pub fn l2_cached_blocks(&self) -> usize {
        self.hicache
            .as_ref()
            .map_or(0, L2HostHiCache::l2_blocks_stored)
    }

    #[inline]
    pub fn hicache_metrics(&self) -> HiCacheMetrics {
        self.hicache
            .as_ref()
            .map_or_else(HiCacheMetrics::default, L2HostHiCache::metrics)
    }

    /// Pins `block_hash` (and its ancestor KV blocks) in [`UnifiedRadixCache`] against eviction
    /// until [`Self::unpin_prefix_hash`] is called (guards unmaterialized `pending_tail_saves`).
    #[inline]
    pub fn pin_prefix_hash(&mut self, block_hash: u64) -> bool {
        self.radix.pin_hash(block_hash)
    }

    /// Releases a KV eviction pin acquired via [`Self::pin_prefix_hash`].
    #[inline]
    pub fn unpin_prefix_hash(&mut self, block_hash: u64) {
        self.radix.unpin_hash(block_hash);
    }

    /// Returns `true` if any pending L1 -> L2 HiCache evict op still references GPU `gdn_slot`.
    #[inline]
    pub fn has_pending_evict_for_gdn_slot(&self, gdn_slot: usize) -> bool {
        self.pending_evict_ops
            .iter()
            .any(|op| op.gdn_snapshot_slot == Some(gdn_slot))
    }

    /// Drains all queued L1 -> L2 DMA eviction ops accumulated since the previous drain,
    /// prepending any scheduler-driven host GDN snapshot drop directives so workers stay in lockstep.
    pub fn take_evict_ops(&mut self) -> Vec<HiCacheEvictOp> {
        let mut ops = self
            .hicache
            .as_mut()
            .map(L2HostHiCache::take_pending_gdn_drops)
            .unwrap_or_default();
        // A later eviction in this dispatch can displace a queued snapshot.
        // Do not recreate that buffer after applying the drop directives.
        if let Some(l2) = &self.hicache {
            self.pending_evict_ops.retain_mut(|op| {
                if op.is_drop() {
                    return true;
                }
                if l2.slot_of(op.block_hash) != Some(op.l2_slot_id) {
                    return false;
                }
                if (op.gdn_snapshot_slot.is_some() || op.src_state_slab_slot.is_some())
                    && !l2.has_gdn_snapshot(op.block_hash)
                {
                    op.gdn_snapshot_slot = None;
                    op.src_state_slab_slot = None;
                    return op.l1_block_id != HICACHE_SKIP_KV_EVICT_L1_BLOCK;
                }
                true
            });
        }
        ops.append(&mut self.pending_evict_ops);
        ops
    }

    /// Drains all queued L2 -> L1 DMA prefetch ops accumulated since the previous drain.
    pub fn take_prefetch_ops(&mut self) -> Vec<HiCachePrefetchOp> {
        std::mem::take(&mut self.pending_prefetch_ops)
    }

    /// Re-queues L1 -> L2 DMA eviction ops (ahead of any newer ops) when a scheduled step was
    /// consumed locally without dispatching a GPU step command.
    pub fn requeue_evict_ops(&mut self, ops: &[HiCacheEvictOp]) {
        if !ops.is_empty() {
            let mut restored = Vec::with_capacity(ops.len() + self.pending_evict_ops.len());
            restored.extend_from_slice(ops);
            restored.append(&mut self.pending_evict_ops);
            self.pending_evict_ops = restored;
        }
    }

    /// Keeps a HiCache entry, with its state, until [`Self::unpin_hicache`].
    pub fn pin_hicache(&mut self, block_hash: u64) {
        if let Some(ref mut l2) = self.hicache {
            l2.pin_hashes(&[block_hash]);
        }
    }

    pub fn unpin_hicache(&mut self, block_hash: u64) {
        if let Some(ref mut l2) = self.hicache {
            l2.unpin_hashes(&[block_hash]);
        }
    }

    /// Releases in-flight L2 prefetch pins once the GPU step carrying `ops` has finished.
    pub fn unpin_hicache_prefetch_ops(&mut self, ops: &[HiCachePrefetchOp]) {
        if let Some(ref mut l2) = self.hicache {
            l2.unpin_prefetch_ops(ops);
        }
    }

    /// Attaches an evicted GPU GDN checkpoint slot (and optional serialized host payload) to a
    /// block hash recently promoted into L2, updating both the L2 index and pending evict op.
    pub fn attach_evicted_gdn_snapshot(
        &mut self,
        block_hash: u64,
        gdn_snapshot_slot: usize,
        gdn_payload: Option<Vec<u8>>,
    ) -> bool {
        let Some(ref mut l2) = self.hicache else {
            return false;
        };
        let had_gdn = l2.has_gdn_snapshot(block_hash);
        let is_gpu_slot = gdn_payload.is_none();
        if !l2.attach_gdn_snapshot(block_hash, gdn_snapshot_slot, gdn_payload) {
            return false;
        }
        let mut updated_existing = false;
        for op in self.pending_evict_ops.iter_mut().rev() {
            if op.block_hash == block_hash && !op.is_drop() {
                op.gdn_snapshot_slot = Some(gdn_snapshot_slot);
                updated_existing = true;
                break;
            }
        }
        if !updated_existing
            && is_gpu_slot
            && !had_gdn
            && let Some(l2_slot_id) = l2.slot_of(block_hash)
        {
            // Block KV was already resident in L2 (skipped redundant KV overwrite), so emit a
            // GDN-only D2H op to materialize the newly attached GDN snapshot on host.
            self.pending_evict_ops.push(HiCacheEvictOp {
                block_hash,
                l1_block_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
                l2_slot_id,
                gdn_snapshot_slot: Some(gdn_snapshot_slot),
                src_state_slab_slot: None,
            });
        }
        true
    }

    /// Attaches an already-host-resident `HostStateSlab` slot to a block hash in L2 HiCache,
    /// updating any matching pending evict op (or emitting a state-only host-to-host copy op when
    /// the KV block itself was already resident in L2).
    pub fn attach_evicted_state_slab_snapshot(
        &mut self,
        block_hash: u64,
        state_slab_slot: usize,
    ) -> bool {
        let Some(ref mut l2) = self.hicache else {
            return false;
        };
        let had_gdn = l2.has_gdn_snapshot(block_hash);
        if !l2.attach_gdn_snapshot(block_hash, usize::MAX, None) {
            return false;
        }
        let mut updated_existing = false;
        for op in self.pending_evict_ops.iter_mut().rev() {
            if op.block_hash == block_hash && !op.is_drop() {
                op.gdn_snapshot_slot = None;
                op.src_state_slab_slot = Some(state_slab_slot);
                updated_existing = true;
                break;
            }
        }
        if !updated_existing
            && !had_gdn
            && let Some(l2_slot_id) = l2.slot_of(block_hash)
        {
            self.pending_evict_ops.push(HiCacheEvictOp {
                block_hash,
                l1_block_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
                l2_slot_id,
                gdn_snapshot_slot: None,
                src_state_slab_slot: Some(state_slab_slot),
            });
        }
        true
    }

    /// Returns whether `block_hash` is resident in either L1 GPU RadixCache or L2 CPU HiCache.
    #[inline]
    pub fn contains_prefix_hash_l1_or_l2(&self, block_hash: u64) -> bool {
        self.radix.contains_hash(block_hash)
            || self
                .hicache
                .as_ref()
                .is_some_and(|l2| l2.contains(block_hash))
    }

    /// Read-only two-tier prefix lookup across L1 GPU RadixCache followed by warm L2 CPU HiCache
    /// for canonical block hashes `keys`.
    pub fn peek_prefix_keys_with_l2(&self, keys: &[u64]) -> PrefixL2Match {
        if !self.enable_prefix_cache || keys.is_empty() {
            return PrefixL2Match::default();
        }
        let l1_blocks = self.radix.match_prefix_len(keys);
        let l2_blocks = if let Some(ref l2) = self.hicache {
            keys[l1_blocks..]
                .iter()
                .take_while(|&&h| l2.contains(h))
                .count()
        } else {
            0
        };
        let total = l1_blocks + l2_blocks;
        PrefixL2Match {
            l1_blocks,
            l2_blocks,
            hashes: keys[..total].to_vec(),
        }
    }

    /// Read-only two-tier prefix lookup across L1 GPU RadixCache + L2 CPU HiCache for text
    /// prompts, always leaving at least 1 uncached token so logits are produced.
    pub fn peek_prefix_with_l2(&self, prompt_tokens: &[i32]) -> PrefixL2Match {
        self.peek_prefix_with_l2_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::peek_prefix_with_l2`].
    pub fn peek_prefix_with_l2_for_lora(
        &self,
        prompt_tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> PrefixL2Match {
        self.peek_text_prefix_with_l2(prompt_tokens, lora_adapter_hash, false)
    }

    /// Follow the contiguous L1 and L2 prefix without hashing the rest of the prompt.
    pub fn peek_text_prefix_with_l2(
        &self,
        tokens: &[i32],
        adapter: u64,
        with_next: bool,
    ) -> PrefixL2Match {
        if !self.enable_prefix_cache {
            return PrefixL2Match::default();
        }
        let keys = TextBlockHashIter::for_prompt(tokens, self.block_size, adapter);
        if with_next {
            self.peek_iter_with_l2(keys.shifted())
        } else {
            self.peek_iter_with_l2(keys)
        }
    }

    fn peek_iter_with_l2(&self, mut keys: impl Iterator<Item = u64>) -> PrefixL2Match {
        let mut hashes = Vec::new();
        let first_missing = self.radix.walk_iter(&mut keys, |k| hashes.push(k));
        let l1_blocks = hashes.len();
        if let (Some(first), Some(l2)) = (first_missing, &self.hicache) {
            hashes.extend(
                std::iter::once(first)
                    .chain(keys)
                    .take_while(|&k| l2.contains(k)),
            );
        }
        PrefixL2Match {
            l1_blocks,
            l2_blocks: hashes.len() - l1_blocks,
            hashes,
        }
    }

    /// Registers a text sequence reusing BOTH L1 resident blocks and L2 warm blocks, allocating
    /// L1 blocks and emitting [`HiCachePrefetchOp`]s for any L2-restored suffix.
    pub fn register_sequence_with_l2(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        max_prefix_blocks: usize,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)> {
        self.register_sequence_with_l2_for_lora(seq_id, prompt_tokens, max_prefix_blocks, 0)
    }

    /// LoRA-isolated variant of [`Self::register_sequence_with_l2`].
    pub fn register_sequence_with_l2_for_lora(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)> {
        let max_match = if self.enable_prefix_cache
            && max_prefix_blocks > 0
            && prompt_tokens.len() > self.block_size
        {
            ((prompt_tokens.len() - 1) / self.block_size).min(max_prefix_blocks)
        } else {
            0
        };
        let key = if max_match > 0 {
            PrefixKey::from_tokens_for_lora(
                &prompt_tokens[..max_match * self.block_size],
                self.block_size,
                lora_adapter_hash,
            )
        } else {
            PrefixKey::default()
        };
        self.register_sequence_with_l2_key_for_lora(
            seq_id,
            &key,
            prompt_tokens.len(),
            max_match,
            lora_adapter_hash,
            |_| None,
        )
    }

    /// Registers a sequence using canonical [`PrefixKey`], reusing L1 blocks and restoring
    /// contiguous L2 warm blocks into L1 while emitting [`HiCachePrefetchOp`] DMA restore plans
    /// (invoking `gdn_dst_slot_for_hash` to assign destination GPU GDN checkpoint slots).
    pub fn register_sequence_with_l2_key<F>(
        &mut self,
        seq_id: u64,
        key: &PrefixKey,
        total_tokens: usize,
        max_prefix_blocks: usize,
        gdn_dst_slot_for_hash: F,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)>
    where
        F: FnMut(u64) -> Option<usize>,
    {
        self.register_sequence_with_l2_key_for_lora(
            seq_id,
            key,
            total_tokens,
            max_prefix_blocks,
            0,
            gdn_dst_slot_for_hash,
        )
    }

    /// LoRA-isolated variant of [`Self::register_sequence_with_l2_key`].
    pub fn register_sequence_with_l2_key_for_lora<F>(
        &mut self,
        seq_id: u64,
        key: &PrefixKey,
        total_tokens: usize,
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
        gdn_dst_slot_for_hash: F,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)>
    where
        F: FnMut(u64) -> Option<usize>,
    {
        self.register_sequence_with_l2_key_atomic_for_lora(
            seq_id,
            key,
            total_tokens,
            max_prefix_blocks,
            lora_adapter_hash,
            false,
            gdn_dst_slot_for_hash,
        )
    }

    /// Atomic LoRA-isolated L2 prefix restore: when `require_all_l2` is `true`, if the full
    /// `max_prefix_blocks` target cannot be restored from L1+L2, every newly-allocated L1 block
    /// and L2 prefetch pin is rolled back **before** inserting into `UnifiedRadixCache` (zero
    /// orphan blocks and zero dangling `HiCachePrefetchOp`s).
    #[allow(clippy::too_many_arguments)]
    pub fn register_sequence_with_l2_key_atomic_for_lora<F>(
        &mut self,
        seq_id: u64,
        key: &PrefixKey,
        total_tokens: usize,
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
        require_all_l2: bool,
        mut gdn_dst_slot_for_hash: F,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)>
    where
        F: FnMut(u64) -> Option<usize>,
    {
        if self.seqs.contains_key(&seq_id) {
            bail!("sequence {seq_id} is already registered in PagedKvPool");
        }

        let mut block_table = Vec::new();
        let mut last_block_hash = root_prefix_seed(lora_adapter_hash);
        let mut matched_blocks = 0usize;
        let mut radix_leaf = None;
        let mut prefetch_ops = Vec::new();

        if self.enable_prefix_cache && max_prefix_blocks > 0 && total_tokens > self.block_size {
            let max_match = ((total_tokens - 1) / self.block_size)
                .min(max_prefix_blocks)
                .min(key.len());
            if max_match > 0 {
                // 1. Match and pin any contiguous L1 GPU RadixCache prefix first.
                let m = self.radix.match_and_pin(key.as_slice(), max_match);
                let l1_matched = m.blocks.len();
                for &phys_id in &m.blocks {
                    self.inc_block_ref(phys_id);
                }
                block_table = m.blocks;
                radix_leaf = m.last_node;
                if let Some(h) = m.last_hash {
                    last_block_hash = h;
                }

                // 2. Restore contiguous L2 warm tail blocks into freshly allocated L1 blocks.
                let mut restored_keys = Vec::new();
                let mut restored_blocks = Vec::new();
                let l2_candidates: Vec<u64> = if l1_matched < max_match
                    && let Some(ref mut l2) = self.hicache
                {
                    let mut cands = Vec::new();
                    for &h in &key.as_slice()[l1_matched..max_match] {
                        if l2.contains(h) {
                            l2.touch(h);
                            cands.push(h);
                        } else {
                            break;
                        }
                    }
                    cands
                } else {
                    Vec::new()
                };

                if !l2_candidates.is_empty() {
                    // Pin all candidate L2 entries across the allocation loop so L1 evictions
                    // triggered by earlier blocks cannot LRU-evict later candidates in the chain.
                    if let Some(ref mut l2) = self.hicache {
                        l2.pin_hashes(&l2_candidates);
                    }
                    let want_full_target =
                        require_all_l2 && l1_matched + l2_candidates.len() == max_match;
                    if !require_all_l2 || want_full_target {
                        for &h in &l2_candidates {
                            // Leave at least 1 free L1 block for the uncached prompt tail token.
                            if self.free_blocks() <= 1 {
                                break;
                            }
                            let Some(req_shard) =
                                self.hicache.as_ref().and_then(|l2| l2.dcp_shard_of(h))
                            else {
                                break;
                            };
                            let dst_l1 = if self.dcp_size > 1 {
                                let shard = usize::from(req_shard);
                                let Some(id) = self.alloc_block_for_dcp_shard(shard) else {
                                    break;
                                };
                                id as i32
                            } else {
                                let Ok(id) = self.alloc_block_for_logical(block_table.len()) else {
                                    break;
                                };
                                id
                            };
                            let dst_gdn = gdn_dst_slot_for_hash(h);
                            let op_opt = self
                                .hicache
                                .as_mut()
                                .and_then(|l2| l2.plan_prefetch(h, dst_l1 as usize, dst_gdn));
                            if let Some(op) = op_opt {
                                restored_keys.push(h);
                                restored_blocks.push(dst_l1);
                                block_table.push(dst_l1);
                                prefetch_ops.push(op);
                            } else {
                                self.release_block(dst_l1);
                                break;
                            }
                        }
                    }
                    if let Some(ref mut l2) = self.hicache {
                        l2.unpin_hashes(&l2_candidates);
                    }

                    if require_all_l2 && l1_matched + restored_keys.len() < max_match {
                        // Roll back partial L2 restore BEFORE touching UnifiedRadixCache so zero
                        // unpopulated Rank-0 orphan blocks or dead prefetch DMA ops leak.
                        if let Some(ref mut l2) = self.hicache {
                            l2.unpin_prefetch_ops(&prefetch_ops);
                        }
                        prefetch_ops.clear();
                        restored_keys.clear();
                        block_table.truncate(l1_matched);
                        for phys_id in restored_blocks.drain(..) {
                            self.release_block(phys_id);
                        }
                    }

                    if !restored_keys.is_empty() {
                        let (end_node, adopted) = self.radix.insert_from(
                            radix_leaf,
                            &restored_keys,
                            &restored_blocks,
                            true,
                        );
                        for (&phys_id, &was_adopted) in restored_blocks.iter().zip(adopted.iter()) {
                            if was_adopted {
                                self.blocks[phys_id as usize].in_radix = true;
                            }
                        }
                        radix_leaf = end_node;
                        if let Some(&last_h) = restored_keys.last() {
                            last_block_hash = last_h;
                        }
                    }
                }

                matched_blocks = l1_matched + restored_blocks.len();
                self.prefix_hits += matched_blocks as u64;
                self.prefix_lookups +=
                    matched_blocks as u64 + u64::from(matched_blocks < max_match);
            }
        }

        let cached_tokens = matched_blocks * self.block_size;
        self.seqs.insert(
            seq_id,
            SequenceKvState {
                block_table,
                committed_len: cached_tokens,
                hashed_blocks: matched_blocks,
                last_block_hash,
                radix_leaf,
                lora_adapter_hash,
            },
        );

        if !prefetch_ops.is_empty() && self.hicache.as_ref().is_some_and(|h| h.striped()) {
            self.overflow_mode_latched = true;
        }
        Ok((
            PrefixMatch {
                cached_tokens,
                cached_blocks: matched_blocks,
            },
            prefetch_ops,
        ))
    }

    /// Returns up to `max_hashes` hottest resident L1 + L2 prefix block hashes ordered by
    /// recency and pin refcount (pinned L1 first, then recent L1, then warm L2).
    pub fn radix_digest(&self, max_hashes: usize) -> Vec<u64> {
        if max_hashes == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(
            max_hashes.min(self.radix.total_cached_blocks() + self.l2_cached_blocks()),
        );
        let mut seen = HashSet::with_capacity(out.capacity());
        for (h, _, _, _) in self.radix.hot_entries_top_k(max_hashes) {
            if seen.insert(h) {
                out.push(h);
                if out.len() >= max_hashes {
                    return out;
                }
            }
        }
        if let Some(ref l2) = self.hicache {
            for (h, _, _) in l2.hot_entries() {
                if seen.insert(h) {
                    out.push(h);
                    if out.len() >= max_hashes {
                        break;
                    }
                }
            }
        }
        out
    }
}

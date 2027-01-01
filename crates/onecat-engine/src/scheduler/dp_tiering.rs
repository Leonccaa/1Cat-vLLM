// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep DPxEP Anchored State Directory, L2/L3 KV Tiering & KV-Full Preemption.
//
// Keeps multi-tier prefix residency (L1 Device <-> L2 Host DRAM <-> L3 NVMe) synchronized with
// state-anchored hybrid backends and prevents KV-full crashes or hangs via SOTA preemption.

use std::collections::{HashMap, VecDeque};

use onecat_kv::{DpRoutingDecision, KvBackingStore, PrefixKey};
use onecat_ops::{CompiledKvTransfer, OnecatKvTransferKind};

use super::dp_coordinator::DpLockstepScheduler;
use super::dp_policy::vision_salted_prefix_tokens;
use super::dp_recovery::PendingL2Commit;

/// Estimated fixed per-prefix state snapshot bytes (compact hybrid SWA/SSM boundary).
const EST_STATE_SNAP_BYTES: usize = 6 * 1024 * 1024;
/// Estimated compressed KV payload bytes per token stored in L2/L3 snapshots.
/// Actual Gaudi2 C2+Engram L2 snapshot stores 1,040 B/token (`720 B` btab + `320 B` idx_k);
/// `1,152 B/token` (+10.8% headroom) guarantees Rust spills/evicts to L3 slightly before C++.
const EST_KV_BYTES_PER_TOKEN: usize = 1152;
/// Maximum single L2 snapshot size admitted to the Host L2 directory (matches backend per-DP
/// transfer SHM half-capacity `1,280 MiB` minus safety margin; covers full 1M-token prompts).
const MAX_SINGLE_L2_SNAP_BYTES: usize = 1_260 * 1024 * 1024;
/// Maximum tokens past an aligned KV block boundary for which a 256-entry sliding state
/// ring still retains the exact 128-token prefix window `[aligned - 128 .. aligned - 1]`.
pub(super) const STATE_RING_ANCHOR_MAX_TAIL: usize = 128;
/// Prefill backend captures exact aligned-boundary SWA anchors in-wave up to a full block tail.
pub(super) const PREFILL_INWAVE_ANCHOR_MAX_TAIL: usize = 511;

#[derive(Debug, Clone)]
struct DpAnchorEntry {
    pages: Vec<i32>,
    tick: u64,
}

/// Per-DP bounded O(1)-amortized LRU cache of state-anchored prefix tips mirrored to the backend.
#[derive(Debug, Clone)]
pub(super) struct DpAnchorCache {
    cap: usize,
    entries: HashMap<u64, DpAnchorEntry>,
    lru: VecDeque<(u64, u64)>,
    tick: u64,
}

impl DpAnchorCache {
    pub(super) fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            cap,
            entries: HashMap::with_capacity(cap.min(4096)),
            lru: VecDeque::with_capacity(cap.min(4096)),
            tick: 1,
        }
    }

    #[inline]
    pub(super) fn contains(&self, hash: u64) -> bool {
        self.entries.contains_key(&hash)
    }

    #[inline]
    pub(super) fn get_pages(&self, hash: u64) -> Option<&[i32]> {
        self.entries.get(&hash).map(|e| e.pages.as_slice())
    }

    pub(super) fn touch(&mut self, hash: u64) -> Option<Vec<i32>> {
        let tick = self.next_tick();
        let pages = self.entries.get_mut(&hash).map(|e| {
            e.tick = tick;
            e.pages.clone()
        })?;
        self.lru.push_back((hash, tick));
        Some(pages)
    }

    pub(super) fn insert(&mut self, hash: u64, pages: Vec<i32>) {
        if hash == 0 || pages.is_empty() {
            return;
        }
        let tick = self.next_tick();
        if let Some(e) = self.entries.get_mut(&hash) {
            e.pages = pages;
            e.tick = tick;
            self.lru.push_back((hash, tick));
            return;
        }
        while self.entries.len() >= self.cap {
            let Some((old_h, old_t)) = self.lru.pop_front() else {
                break;
            };
            if self.entries.get(&old_h).is_some_and(|e| e.tick == old_t) {
                self.entries.remove(&old_h);
            }
        }
        self.entries.insert(hash, DpAnchorEntry { pages, tick });
        self.lru.push_back((hash, tick));
    }

    pub(super) fn remove(&mut self, hash: u64) {
        self.entries.remove(&hash);
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }
}

#[derive(Debug, Clone, Copy)]
struct L2PrefixMeta {
    num_blocks: usize,
    bytes: usize,
    tick: u64,
}

/// Bounded global Host RAM L2 prefix directory shared across all lockstep DP groups.
#[derive(Debug, Clone)]
pub(super) struct DpHostL2Dir {
    max_bytes: usize,
    used_bytes: usize,
    used_blocks: usize,
    entries: HashMap<u64, L2PrefixMeta>,
    lru: VecDeque<(u64, u64)>,
    tick: u64,
}

impl DpHostL2Dir {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            used_blocks: 0,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            tick: 1,
        }
    }

    #[inline]
    pub(super) fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    #[inline]
    pub(super) fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub(super) fn used_blocks(&self) -> usize {
        self.used_blocks
    }

    #[inline]
    pub(super) fn contains(&self, hash: u64) -> bool {
        self.entries.contains_key(&hash)
    }

    pub(super) fn touch(&mut self, hash: u64) -> bool {
        let tick = self.next_tick();
        if let Some(meta) = self.entries.get_mut(&hash) {
            meta.tick = tick;
            self.lru.push_back((hash, tick));
            true
        } else {
            false
        }
    }

    /// Inserts or refreshes `hash` in L2 and returns any LRU-evicted hashes to spill to L3.
    pub(super) fn insert(&mut self, hash: u64, num_blocks: usize, bytes: usize) -> Vec<u64> {
        if hash == 0 || num_blocks == 0 || self.max_bytes == 0 || bytes > self.max_bytes {
            return Vec::new();
        }
        let tick = self.next_tick();
        if let Some(meta) = self.entries.get_mut(&hash) {
            meta.tick = tick;
            self.lru.push_back((hash, tick));
            return Vec::new();
        }
        let mut spilled = Vec::new();
        while self.used_bytes.saturating_add(bytes) > self.max_bytes {
            let Some((old_h, old_t)) = self.lru.pop_front() else {
                break;
            };
            if self.entries.get(&old_h).is_some_and(|e| e.tick == old_t)
                && let Some(ev) = self.entries.remove(&old_h)
            {
                self.used_bytes = self.used_bytes.saturating_sub(ev.bytes);
                self.used_blocks = self.used_blocks.saturating_sub(ev.num_blocks);
                spilled.push(old_h);
            }
        }
        self.entries.insert(
            hash,
            L2PrefixMeta {
                num_blocks,
                bytes,
                tick,
            },
        );
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.used_blocks = self.used_blocks.saturating_add(num_blocks);
        self.lru.push_back((hash, tick));
        spilled
    }

    pub(super) fn remove(&mut self, hash: u64) -> bool {
        let Some(ev) = self.entries.remove(&hash) else {
            return false;
        };
        self.used_bytes = self.used_bytes.saturating_sub(ev.bytes);
        self.used_blocks = self.used_blocks.saturating_sub(ev.num_blocks);
        true
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }
}

impl DpLockstepScheduler {
    #[inline]
    pub(super) fn estimate_snapshot_bytes(&self, num_blocks: usize) -> usize {
        EST_STATE_SNAP_BYTES.saturating_add(
            num_blocks.saturating_mul(self.cfg.block_size.saturating_mul(EST_KV_BYTES_PER_TOKEN)),
        )
    }

    /// Drains evicted Radix hashes on `dp` and synchronizes both `prefix_dir` and `dp_anchors`.
    pub(super) fn drain_evicted_dp(&mut self, dp: usize) {
        let evicted = self.partitions[dp].kv_pool.take_evicted_hashes();
        if !evicted.is_empty() {
            for &h in &evicted {
                self.dp_anchors[dp].remove(h);
            }
            self.prefix_dir.record_evicted(dp, &evicted);
        }
    }

    /// Computes the deepest state-anchored block count resident in L1 on `dp` for `hashes`.
    pub(super) fn deepest_l1_anchored_blocks(&self, dp: usize, hashes: &[u64]) -> usize {
        for idx in (0..hashes.len()).rev() {
            let h = hashes[idx];
            if h != 0
                && self.dp_anchors[dp].contains(h)
                && self.partitions[dp].kv_pool.contains_prefix_hash(h)
            {
                return idx + 1;
            }
        }
        0
    }

    /// Finds the deepest prefix in L2 Host RAM or L3 NVMe strictly exceeding `min_blocks`.
    /// Returns `Some((matched_blocks, tip_hash, from_l3))`.
    pub(super) fn find_deeper_l2_l3_prefix(
        &self,
        hashes: &[u64],
        min_blocks: usize,
    ) -> Option<(usize, u64, bool)> {
        if !self.l2_dir.is_enabled() && !self.l3_nvme.is_enabled() {
            return None;
        }
        for idx in (min_blocks..hashes.len()).rev() {
            let h = hashes[idx];
            if h == 0 {
                continue;
            }
            if self.l2_dir.contains(h) {
                return Some((idx + 1, h, false));
            }
            if self.l3_nvme.contains_hash(h) {
                return Some((idx + 1, h, true));
            }
        }
        None
    }

    /// Resolves state-anchored L1 / L2 / L3 or cross-DP prefix reuse during sequence admission.
    /// Returns `(cached_tokens, parent_prefix_hash)`.
    pub(super) fn attach_admitted_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        target_dp: usize,
        req_slot: i32,
        decision: DpRoutingDecision,
        transfers: &mut Vec<CompiledKvTransfer>,
    ) -> (usize, Option<u64>) {
        if !self.cfg.enable_prefix_cache {
            let _ =
                self.partitions[target_dp]
                    .kv_pool
                    .register_sequence(seq_id, prompt_tokens, false);
            return (0, None);
        }
        let prompt_len = prompt_tokens.len();
        let bs = self.cfg.block_size.max(1);
        let max_match = prompt_len.saturating_sub(1) / bs;
        let full_key = if max_match > 0 {
            PrefixKey::from_tokens(&prompt_tokens[..max_match * bs], bs)
        } else {
            PrefixKey::default()
        };

        match decision {
            DpRoutingDecision::DirectAdmit { .. } => {
                let l1_anchored =
                    self.deepest_l1_anchored_blocks(target_dp, &full_key.block_hashes);
                if let Some((tier_blocks, tip_hash, from_l3)) =
                    self.find_deeper_l2_l3_prefix(&full_key.block_hashes, l1_anchored)
                    && self.partitions[target_dp].kv_pool.free_blocks() > tier_blocks
                {
                    return self.promote_l2_l3_for_seq(
                        seq_id,
                        prompt_tokens,
                        &full_key.block_hashes,
                        target_dp,
                        req_slot,
                        tier_blocks,
                        tip_hash,
                        from_l3,
                        transfers,
                    );
                }
                if let Ok(m) = self.partitions[target_dp]
                    .kv_pool
                    .register_sequence_with_limit(seq_id, prompt_tokens, l1_anchored)
                {
                    let cached = m.cached_tokens.min(prompt_len.saturating_sub(1));
                    let matched_blocks = cached / bs;
                    if matched_blocks > 0
                        && let Some(pages) = self.partitions[target_dp].kv_pool.block_table(seq_id)
                    {
                        let count = matched_blocks.min(pages.len());
                        let last_hash = full_key
                            .block_hashes
                            .get(count.saturating_sub(1))
                            .copied()
                            .unwrap_or(0);
                        let parent = (last_hash != 0).then(|| {
                            let _ = self.dp_anchors[target_dp].touch(last_hash);
                            self.prefix_dir.pin_prefix(target_dp, last_hash);
                            last_hash
                        });
                        transfers.push(CompiledKvTransfer {
                            kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_ATTACH,
                            src_dp: target_dp as u32,
                            dst_dp: target_dp as u32,
                            src_slot: -1,
                            dst_slot: req_slot,
                            prefix_hash: last_hash,
                            src_pages: Vec::new(),
                            dst_pages: pages[..count].to_vec(),
                            pd_params: [0; 3],
                        });
                        return (cached, parent);
                    }
                    return (cached, None);
                }
                (0, None)
            }
            DpRoutingDecision::MigrateAndAdmit(plan) => {
                let mig_cap = plan
                    .matched_blocks
                    .min(max_match)
                    .min(plan.prefix_hashes.len());
                let mig_blocks =
                    self.deepest_l1_anchored_blocks(plan.src_dp, &plan.prefix_hashes[..mig_cap]);
                let mig_tokens = mig_blocks * bs;
                let reg_ok = self.partitions[target_dp]
                    .kv_pool
                    .register_sequence(seq_id, prompt_tokens, false)
                    .is_ok();
                let mut tmp_slots = Vec::new();
                let alloc_ok = reg_ok
                    && (mig_tokens == 0
                        || self.partitions[target_dp]
                            .kv_pool
                            .ensure_slots_into(seq_id, 0, mig_tokens, &mut tmp_slots)
                            .is_ok());
                if alloc_ok && mig_blocks > 0 {
                    let dst_pages = self.partitions[target_dp]
                        .kv_pool
                        .block_table(seq_id)
                        .map(<[i32]>::to_vec)
                        .unwrap_or_default();
                    let count = mig_blocks.min(dst_pages.len());
                    let last_hash = plan
                        .prefix_hashes
                        .get(count.saturating_sub(1))
                        .copied()
                        .unwrap_or(0);
                    if count > 0 && last_hash != 0 {
                        let src_pages = self.dp_anchors[plan.src_dp]
                            .touch(last_hash)
                            .unwrap_or_default();
                        self.dp_anchors[target_dp].insert(last_hash, dst_pages[..count].to_vec());
                        transfers.push(CompiledKvTransfer {
                            kind: OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE,
                            src_dp: plan.src_dp as u32,
                            dst_dp: target_dp as u32,
                            src_slot: -1,
                            dst_slot: req_slot,
                            prefix_hash: last_hash,
                            src_pages: src_pages.into_iter().take(count).collect(),
                            dst_pages: dst_pages[..count].to_vec(),
                            pd_params: [0; 3],
                        });
                        return (count * bs, Some(last_hash));
                    }
                }
                (0, None)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn promote_l2_l3_for_seq(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        block_hashes: &[u64],
        target_dp: usize,
        req_slot: i32,
        tier_blocks: usize,
        tip_hash: u64,
        from_l3: bool,
        transfers: &mut Vec<CompiledKvTransfer>,
    ) -> (usize, Option<u64>) {
        let tier_tokens = tier_blocks * self.cfg.block_size.max(1);
        let reg_ok = self.partitions[target_dp]
            .kv_pool
            .register_sequence(seq_id, prompt_tokens, false)
            .is_ok();
        let mut tmp_slots = Vec::new();
        let alloc_ok = reg_ok
            && self.partitions[target_dp]
                .kv_pool
                .ensure_slots_into(seq_id, 0, tier_tokens, &mut tmp_slots)
                .is_ok();
        let Some(pages) = alloc_ok
            .then(|| self.partitions[target_dp].kv_pool.block_table(seq_id))
            .flatten()
        else {
            return (0, None);
        };
        let count = tier_blocks.min(pages.len());
        if count != tier_blocks {
            return (0, None);
        }
        let dst_pages = pages[..count].to_vec();
        if from_l3 {
            let _ = self.l3_nvme.plan_promote(tip_hash, target_dp);
            let snap_bytes = self.estimate_snapshot_bytes(count);
            let spilled = self.l2_dir.insert(tip_hash, count, snap_bytes);
            for old_h in spilled {
                if self.l3_nvme.plan_demote(old_h, target_dp).is_some() {
                    self.l3_spills = self.l3_spills.saturating_add(1);
                    transfers.push(CompiledKvTransfer {
                        kind: OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L3,
                        src_dp: target_dp as u32,
                        dst_dp: target_dp as u32,
                        src_slot: -1,
                        dst_slot: -1,
                        prefix_hash: old_h,
                        src_pages: Vec::new(),
                        dst_pages: Vec::new(),
                        pd_params: [0; 3],
                    });
                }
            }
            self.l3_hits = self.l3_hits.saturating_add(1);
            transfers.push(CompiledKvTransfer {
                kind: OnecatKvTransferKind::ONECAT_KV_XFER_L3_TO_L2,
                src_dp: target_dp as u32,
                dst_dp: target_dp as u32,
                src_slot: -1,
                dst_slot: -1,
                prefix_hash: tip_hash,
                src_pages: Vec::new(),
                dst_pages: Vec::new(),
                pd_params: [0; 3],
            });
        } else {
            let _ = self.l2_dir.touch(tip_hash);
            self.l2_hits = self.l2_hits.saturating_add(1);
        }
        transfers.push(CompiledKvTransfer {
            kind: OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L1,
            src_dp: target_dp as u32,
            dst_dp: target_dp as u32,
            src_slot: -1,
            dst_slot: req_slot,
            prefix_hash: tip_hash,
            src_pages: Vec::new(),
            dst_pages: dst_pages.clone(),
            pd_params: [0; 3],
        });
        // Defer Radix/Anchor commitment until `L2_TO_L1` succeeds on the backend so a cache miss
        // can rewind cleanly without leaving uninitialized pages in `PagedKvPool::radix`.
        self.pending_l2_commits.push(PendingL2Commit {
            dp: target_dp,
            seq_id,
            tier_tokens,
            tip_hash,
            block_hashes: block_hashes[..count].to_vec(),
            dst_pages,
        });
        (tier_tokens, Some(tip_hash))
    }

    /// Anchors a prefix boundary `aligned_len` (multiple of `block_size`) into L1 when the
    /// live sliding state ring has not wrapped past `[aligned_len - 128 .. aligned_len - 1]`.
    pub(super) fn anchor_prefix_at(&mut self, seq_id: u64, aligned_len: usize, bypass_lfu: bool) {
        self.anchor_prefix_at_with_tail(
            seq_id,
            aligned_len,
            bypass_lfu,
            STATE_RING_ANCHOR_MAX_TAIL,
        );
    }

    pub(super) fn anchor_prefix_at_with_tail(
        &mut self,
        seq_id: u64,
        aligned_len: usize,
        bypass_lfu: bool,
        max_tail: usize,
    ) {
        if !self.cfg.enable_prefix_cache {
            return;
        }
        let bs = self.cfg.block_size.max(1);
        if aligned_len < bs || !aligned_len.is_multiple_of(bs) {
            return;
        }
        let Some((dp, req_slot, parent_hash, prefix_tokens)) =
            self.active.get(&seq_id).and_then(|s| {
                let cur_pos = s.kv_len.max(s.prompt_processed);
                if cur_pos < aligned_len
                    || cur_pos.saturating_sub(aligned_len) > max_tail
                    || s.all_tokens.len() < aligned_len
                {
                    return None;
                }
                let salted = vision_salted_prefix_tokens(
                    &s.all_tokens[..aligned_len],
                    &s.req.vision_images,
                    bs,
                );
                Some((
                    s.dp_rank,
                    s.req_slot,
                    s.parent_prefix_hash,
                    salted.into_owned(),
                ))
            })
        else {
            return;
        };
        let full_blocks = aligned_len / bs;
        let key = PrefixKey::from_tokens(&prefix_tokens, bs);
        let tip_hash = key.block_hashes.last().copied().unwrap_or(0);
        if tip_hash == 0 || self.dp_anchors[dp].contains(tip_hash) {
            return;
        }
        if !bypass_lfu && !self.prefix_dir.should_admit_l1(tip_hash, aligned_len) {
            return;
        }
        self.partitions[dp]
            .kv_pool
            .commit_prefix_blocks(seq_id, &prefix_tokens);
        let _ = self.partitions[dp].kv_pool.attach_state_anchor(tip_hash);
        let Some(pages) = self.partitions[dp].kv_pool.block_table(seq_id) else {
            return;
        };
        let count = full_blocks.min(pages.len());
        if count == 0 {
            return;
        }
        let saved_pages = pages[..count].to_vec();
        self.dp_anchors[dp].insert(tip_hash, saved_pages.clone());
        self.prefix_dir.record_resident(dp, &key.block_hashes);
        let _ = self
            .prefix_dir
            .record_turn_extension(dp, parent_hash, tip_hash, aligned_len);
        self.pending_kv_transfers.push(CompiledKvTransfer {
            kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE,
            src_dp: dp as u32,
            dst_dp: dp as u32,
            src_slot: req_slot,
            dst_slot: -1,
            prefix_hash: tip_hash,
            src_pages: saved_pages,
            dst_pages: Vec::new(),
            pd_params: [0; 3],
        });
    }

    /// Anchors a long prompt's full-block prefix right when its final prefill chunk finishes
    /// (only when the tail beyond the aligned block boundary fits within `STATE_RING_ANCHOR_MAX_TAIL`).
    pub(super) fn anchor_completed_prompt_prefix(&mut self, seq_id: u64) {
        let bs = self.cfg.block_size.max(1);
        let Some(aligned_len) = self.active.get(&seq_id).and_then(|s| {
            let plen = s.req.prompt_tokens.len();
            (!s.is_prefilling() && plen >= bs.saturating_mul(2)).then_some((plen / bs) * bs)
        }) else {
            return;
        };
        self.anchor_prefix_at_with_tail(seq_id, aligned_len, true, PREFILL_INWAVE_ANCHOR_MAX_TAIL);
    }

    /// Mirrors a committed L1 prefix tip on `dp` to L2 Host RAM (and spills LRU L2 victims to L3).
    pub(super) fn enqueue_l1_to_l2_mirror(
        &mut self,
        dp: usize,
        src_slot: i32,
        tip_hash: u64,
        src_pages: Vec<i32>,
        out_ops: &mut Vec<CompiledKvTransfer>,
    ) {
        if tip_hash == 0 || src_pages.is_empty() || self.l2_dir.contains(tip_hash) {
            return;
        }
        let n_blocks = src_pages.len();
        let snap_bytes = self.estimate_snapshot_bytes(n_blocks);
        self.prefix_dir.mark_l2_mirrored(dp, tip_hash);
        if snap_bytes > MAX_SINGLE_L2_SNAP_BYTES {
            return;
        }
        if self.l2_dir.is_enabled() {
            let spilled = self.l2_dir.insert(tip_hash, n_blocks, snap_bytes);
            for old_h in spilled {
                if self.l3_nvme.plan_demote(old_h, dp).is_some() {
                    self.l3_spills = self.l3_spills.saturating_add(1);
                    out_ops.push(CompiledKvTransfer {
                        kind: OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L3,
                        src_dp: dp as u32,
                        dst_dp: dp as u32,
                        src_slot: -1,
                        dst_slot: -1,
                        prefix_hash: old_h,
                        src_pages: Vec::new(),
                        dst_pages: Vec::new(),
                        pd_params: [0; 3],
                    });
                }
            }
        } else {
            let _ = self.l3_nvme.plan_demote(tip_hash, dp);
        }
        self.l2_offloads = self.l2_offloads.saturating_add(1);
        out_ops.push(CompiledKvTransfer {
            kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_TO_L2,
            src_dp: dp as u32,
            dst_dp: dp as u32,
            src_slot,
            dst_slot: -1,
            prefix_hash: tip_hash,
            src_pages,
            dst_pages: Vec::new(),
            pd_params: [0; 3],
        });
    }

    /// Plans background L1 -> L2/L3 tier-down offloads strictly during idle windows so active
    /// decode steps never suffer synchronous offload latency spikes.
    pub fn plan_idle_offload(&mut self) -> Vec<CompiledKvTransfer> {
        if self.has_work()
            || !self.cfg.enable_prefix_cache
            || self.cfg.sota.idle_offload_batch == 0
            || (!self.l2_dir.is_enabled() && !self.l3_nvme.is_enabled())
        {
            return Vec::new();
        }
        let mut ops = Vec::new();
        let dp_size = self.partitions.len();
        for dp in 0..dp_size {
            let candidates = self
                .prefix_dir
                .plan_idle_demotes(dp, self.cfg.sota.idle_offload_batch);
            for hash in candidates {
                let Some(pages) = self.dp_anchors[dp].get_pages(hash).map(<[i32]>::to_vec) else {
                    self.prefix_dir.mark_l2_mirrored(dp, hash);
                    continue;
                };
                self.idle_offloads_planned = self.idle_offloads_planned.saturating_add(1);
                self.enqueue_l1_to_l2_mirror(dp, -1, hash, pages, &mut ops);
            }
        }
        ops
    }
}

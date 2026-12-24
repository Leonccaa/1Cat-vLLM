// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat-loc-exempt: Cohesive LPM/FCFS prefix admission, sparse multi-scale checkpoint planner, and FlashStates Unit Eviction sync
// 1Cat-vLLM 2.3.1 — LPM/FCFS Radix Admission, AdmissionWatermark & Sparse Hybrid Checkpoint Coordination.

use anyhow::Result;
use onecat_kv::{
    CheckpointTier, HiCachePrefetchOp, HybridCacheTierMetrics, HybridCheckpointLevel,
    HybridPrefixCache, HybridStateKind, PrefixL2Match, PrefixMatch, RadixEvictionPolicy,
    SparseCheckpointPolicy,
};

use crate::request::{GenerateRequest, VisionImageInput};

#[cfg(test)]
pub(crate) use super::prefix_boundaries::plan_multiscale_boundaries;
pub(crate) use super::prefix_boundaries::{
    DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, checkpoint_rebuild_tokens,
    plan_multiscale_boundaries_with_turn, touch_resident_ancestors, trailing_turn_boundary,
};
use super::vision_prefix::common_multimodal_prefix_len;
use super::{ContinuousScheduler, SchedulePolicy};

pub(super) struct AdmittedPrefixPlan {
    pub(super) cached_tokens: usize,
    pub(super) needs_gdn_reset: bool,
    pub(super) pending_gdn_restore: Option<(i32, u64)>,
    pub(super) checkpoint_targets: Vec<usize>,
    pub(super) periodic_checkpoints: Vec<usize>,
    pub(super) split_checkpoints: Vec<usize>,
}

impl ContinuousScheduler {
    /// Enables the bounded L2 CPU host HiCache backing evicted L1 KV blocks & state snapshots.
    pub fn with_hicache(mut self, max_bytes: usize, bytes_per_block: usize) -> Self {
        self.enable_hicache(max_bytes, bytes_per_block);
        self
    }

    /// Enables (or disables when `max_bytes == 0`) the L2 CPU host HiCache on this scheduler.
    pub fn enable_hicache(&mut self, max_bytes: usize, bytes_per_block: usize) {
        if self.allow_prefix_reuse && max_bytes > 0 && bytes_per_block > 0 {
            self.kv_pool.enable_hicache(max_bytes, bytes_per_block);
        }
    }

    /// Caps concurrent host GDN/SWA snapshots tracked in L2 HiCache to match `RankHiCacheHost`.
    pub fn set_hicache_max_gdn_snapshots(&mut self, max_gdn_snapshots: usize) {
        self.kv_pool
            .set_hicache_max_gdn_snapshots(max_gdn_snapshots);
    }

    /// Attaches a GPU state prefix-snapshot checkpoint cache covering dedicated slots
    /// `[slot_start .. slot_start + num_prefix_slots)` disjoint from active slots, and enables
    /// FlashStates Unit Eviction + Orphan-First KV eviction on `PagedKvPool`.
    pub fn with_hybrid_prefix_cache(self, slot_start: i32, num_prefix_slots: usize) -> Self {
        self.with_hybrid_prefix_cache_kind(slot_start, num_prefix_slots, false)
    }

    /// Variant of [`Self::with_hybrid_prefix_cache`] allowing pure sliding-window families
    /// (e.g. Muse-Glimmer SWA-2048) to use Tombstone semantics without unit-evicting Global KV.
    pub fn with_hybrid_prefix_cache_kind(
        mut self,
        slot_start: i32,
        num_prefix_slots: usize,
        pure_sliding_window: bool,
    ) -> Self {
        if self.allow_prefix_reuse && num_prefix_slots > 0 {
            if !pure_sliding_window {
                self.kv_pool.enable_state_unit_eviction();
            }
            self.hybrid_cache = Some(
                HybridPrefixCache::new_gdn(slot_start, num_prefix_slots)
                    .with_endpoint_capacity(self.max_concurrency),
            );
        }
        self
    }

    /// Configures the anti-starvation aging threshold (in bypass/wait steps) for LPM admission.
    pub fn with_lpm_max_wait_steps(mut self, max_wait_steps: u64) -> Self {
        self.lpm_max_wait_steps = max_wait_steps.max(1);
        self
    }

    /// Configures the sparse recurrent-state checkpoint retention policy.
    pub fn with_sparse_checkpoint_policy(mut self, policy: SparseCheckpointPolicy) -> Self {
        if let Some(ref mut hc) = self.hybrid_cache {
            hc.set_policy(policy);
        }
        self
    }

    /// Configures the SGLang `--radix-eviction-policy` (`StateCost` | `Lru`) for state checkpoints.
    pub fn with_radix_eviction_policy(mut self, policy: RadixEvictionPolicy) -> Self {
        if let Some(ref mut hc) = self.hybrid_cache {
            hc.set_eviction_policy(policy);
        }
        self
    }

    /// Configures the SGLang `--hybrid-cache-checkpoints-level` (`Minimal` | `ForkEndpoint` | `Chunked`).
    pub fn with_hybrid_checkpoint_level(mut self, level: HybridCheckpointLevel) -> Self {
        if let Some(ref mut hc) = self.hybrid_cache {
            hc.set_checkpoint_level(level);
        }
        self
    }

    #[inline]
    pub fn hybrid_cache_tier_metrics(&self) -> Option<HybridCacheTierMetrics> {
        self.hybrid_cache
            .as_ref()
            .map(HybridPrefixCache::tier_metrics)
    }

    #[inline]
    pub fn unit_eviction_stats(&self) -> onecat_kv::UnitEvictionStats {
        self.kv_pool.unit_eviction_stats()
    }

    #[inline]
    pub fn prefix_cache_hit_tokens(&self) -> u64 {
        self.prefix_cache_hit_tokens
    }

    #[inline]
    pub fn prefix_cache_total_prompt_tokens(&self) -> u64 {
        self.prefix_cache_total_prompt_tokens
    }

    #[inline]
    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits
    }

    #[inline]
    pub fn prefix_cache_lookups(&self) -> u64 {
        self.prefix_cache_lookups
    }

    /// Drains detached state-checkpoint evictions from `HybridPrefixCache`:
    /// - When decoupled Premix L2 State Tier (`l2_state_cache`) is active, demotes GPU L1 slots
    ///   into CPU L2 (`pending_state_l2_demotes`) while keeping ALL GPU L1 KV blocks warm in
    ///   `UnifiedRadixCache` (zero KV eviction, zero KV PCIe traffic). Only if L2 itself evicts
    ///   an unmirrored cold entry does `PagedKvPool` execute FlashStates Unit Eviction on it.
    /// - A published Host KV snapshot can restore the state alone. Its KV stays
    ///   resident until the allocator actually needs the blocks.
    /// - Otherwise immediately execute FlashStates Unit Eviction.
    pub(super) fn sync_state_unit_evictions(&mut self, allow_l2_offload: bool) {
        let detached = match self.hybrid_cache.as_mut() {
            Some(hc) => hc.drain_detached_evictions(),
            None => return,
        };
        for ev in detached {
            if self
                .hostkv
                .as_ref()
                .is_some_and(|s| s.history.has_endpoint(ev.block_hash))
            {
                // The RAM copy can still restore this boundary. Keep its anchor.
                continue;
            }
            if allow_l2_offload
                && let Some(ref mut l2_st) = self.l2_state_cache
                && let HybridStateKind::GdnSlot(slot) = ev.state
                && slot >= 0
            {
                let (demote_op, truly_evicted) = l2_st.record_demote(
                    ev.block_hash,
                    ev.token_count,
                    ev.rebuild_tokens,
                    ev.is_fork,
                    slot as usize,
                    &self.pending_state_l2_promotes,
                    &self.pending_state_l2_demotes,
                );
                if let Some(op) = demote_op {
                    self.pending_state_l2_demotes.push(op);
                }
                match truly_evicted {
                    Some((evicted_l2_hash, Some(evicted_l2_slot))) => {
                        let offload = self.kv_pool.has_hicache();
                        let state = if offload {
                            HybridStateKind::HostStateSlot(evicted_l2_slot)
                        } else {
                            HybridStateKind::GdnSlot(-1)
                        };
                        self.kv_pool
                            .reclaim_unit_evicted_state(evicted_l2_hash, &state, offload);
                    }
                    Some((_, None)) => {
                        // Every HostStateSlab slot is pinned by in-flight ops in this step;
                        // fall back to direct GPU unit offload/reclaim of the incoming entry.
                        self.kv_pool.reclaim_unit_evicted_state(
                            ev.block_hash,
                            &ev.state,
                            allow_l2_offload,
                        );
                    }
                    None => {}
                }
                continue;
            }
            self.kv_pool
                .reclaim_unit_evicted_state(ev.block_hash, &ev.state, allow_l2_offload);
        }
    }

    pub(super) fn sync_hybrid_evictions(&mut self) {
        let evicted = self.kv_pool.take_evicted_hashes();
        if evicted.is_empty() {
            return;
        }
        let has_l2 = self.kv_pool.has_hicache();
        if let Some(ref mut hc) = self.hybrid_cache {
            for &h in &evicted {
                if let Some(removed) = hc.invalidate_hash(h) {
                    if removed.save_pins > 0 {
                        // Defense-in-depth: never offload an unmaterialized tail-save slot into
                        // L2, and cancel any matching pending tail save + pin entry.
                        if let HybridStateKind::GdnSlot(slot) = removed.state {
                            self.pending_tail_saves.retain(|&(_, dst, _)| dst != slot);
                            self.pending_tail_save_pins
                                .retain(|&(s, hash, _)| !(s == slot && hash == h));
                        }
                        continue;
                    }
                    if has_l2 {
                        match removed.state {
                            HybridStateKind::GdnSlot(slot) if slot >= 0 => {
                                self.kv_pool
                                    .attach_evicted_gdn_snapshot(h, slot as usize, None);
                            }
                            HybridStateKind::CompactBoundary(bytes) => {
                                self.kv_pool.attach_evicted_gdn_snapshot(h, 0, Some(bytes));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if !has_l2 && let Some(ref mut l2_st) = self.l2_state_cache {
            for &h in &evicted {
                l2_st.invalidate(h);
            }
        }
        self.sync_state_unit_evictions(true);
    }

    pub(super) fn rollback_prefix_lookup_stats(&mut self, cached_tokens: usize, prompt_len: usize) {
        self.prefix_cache_lookups = self.prefix_cache_lookups.saturating_sub(1);
        self.prefix_cache_total_prompt_tokens = self
            .prefix_cache_total_prompt_tokens
            .saturating_sub(prompt_len as u64);
        // Host KV counts hits on first committed use, so admission only added a lookup.
        if cached_tokens > 0 && !self.hostkv_prefix_enabled() {
            self.prefix_cache_hits = self.prefix_cache_hits.saturating_sub(1);
            self.prefix_cache_hit_tokens = self
                .prefix_cache_hit_tokens
                .saturating_sub(cached_tokens as u64);
        }
    }

    pub(super) fn has_l2_state_hit_beyond_l1(
        &self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> bool {
        let (Some(hc), Some(l2_st)) = (&self.hybrid_cache, &self.l2_state_cache) else {
            return false;
        };
        let bs = self.kv_pool.block_size();
        let resident = self.peek_resident_hashes(prompt_tokens, images, tenant);
        if resident.is_empty() {
            return false;
        }
        let l1_matched = (1..=resident.len())
            .rev()
            .find(|&m| hc.contains(resident[m - 1]))
            .unwrap_or(0);
        l2_st
            .lookup_longest_prefix(&resident, bs)
            .is_some_and(|(mb, _, _)| mb > l1_matched)
    }

    fn slot_has_pending_offload(&self, slot: i32) -> bool {
        if slot < 0 {
            return false;
        }
        let su = slot as usize;
        self.pending_state_l2_demotes
            .iter()
            .any(|op| op.src_l1_slot == su)
            || self.kv_pool.has_pending_evict_for_gdn_slot(su)
    }

    pub(super) fn recycle_gdn_slot_safe(&mut self, slot: i32) {
        if slot < 0 {
            return;
        }
        if self.slot_has_pending_offload(slot) {
            self.deferred_gdn_slot_recycles.push(slot);
        } else if let Some(ref mut hc) = self.hybrid_cache {
            hc.recycle_gdn_slot(slot);
        }
    }

    pub(super) fn drain_deferred_gdn_slot_recycles(&mut self) {
        if self.deferred_gdn_slot_recycles.is_empty() {
            return;
        }
        let recycles = std::mem::take(&mut self.deferred_gdn_slot_recycles);
        if let Some(ref mut hc) = self.hybrid_cache {
            for slot in recycles {
                hc.recycle_gdn_slot(slot);
            }
        }
    }

    pub(super) fn unpin_hybrid_hash(&mut self, block_hash: u64) {
        if let Some(ref mut hc) = self.hybrid_cache {
            let _ = hc.unpin(block_hash);
        }
    }

    pub(super) fn peek_resident_with_l2(
        &self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> PrefixL2Match {
        if images.is_empty() {
            return self.kv_pool.peek_text_prefix_with_l2(
                prompt_tokens,
                tenant,
                self.mtp_prefix_next,
            );
        }
        let key = self.admission_prefix_key(prompt_tokens, images, tenant, usize::MAX);
        self.kv_pool.peek_prefix_keys_with_l2(key.as_slice())
    }

    #[allow(clippy::too_many_arguments)]
    fn register_kv_prefix_with_l2_atomic<F>(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
        max_blocks: usize,
        require_all_l2: bool,
        gdn_dst_slot_for_hash: F,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)>
    where
        F: FnMut(u64) -> Option<usize>,
    {
        let key = self.admission_prefix_key(prompt_tokens, images, tenant, max_blocks);
        self.kv_pool.register_sequence_with_l2_key_atomic_for_lora(
            seq_id,
            &key,
            prompt_tokens.len(),
            key.len(),
            tenant,
            require_all_l2,
            gdn_dst_slot_for_hash,
        )
    }

    pub(super) fn peek_matched_prefix_blocks(&self, resident: &[u64]) -> usize {
        if resident.is_empty() {
            return 0;
        }
        if let Some(ref hc) = self.hybrid_cache {
            let l2_st = self.l2_state_cache.as_ref();
            for m in (1..=resident.len()).rev() {
                let h = resident[m - 1];
                if hc.contains(h) || l2_st.is_some_and(|st| st.contains(h)) {
                    return m;
                }
            }
            0
        } else {
            resident.len()
        }
    }

    /// The longest prefix that reaches into HiCache and has its state on the host as well:
    /// `(blocks, hash)`. The state left the GPU either with its KV block (attached to the HiCache
    /// entry) or before it (`L2StateCache`).
    fn host_state_boundary(&self, m: &PrefixL2Match) -> Option<(usize, u64)> {
        let l2 = self.kv_pool.hicache()?;
        let states = self.l2_state_cache.as_ref();
        (m.l1_blocks + 1..=m.total_blocks())
            .rev()
            .map(|blocks| (blocks, m.hashes[blocks - 1]))
            .find(|&(_, h)| l2.has_gdn_snapshot(h) || states.is_some_and(|st| st.contains(h)))
    }

    /// Returns `(l1_reusable, l2_reusable, total_kv_match)` for SGLang LPM sorting:
    /// L1 GPU hits strictly outrank L2 warm hits, and L2 warm hits strictly outrank cold prompts.
    fn waiting_lpm_score(&self, req: &GenerateRequest) -> (usize, usize, usize) {
        if !self.allow_prefix_reuse || req.prompt_tokens.len() <= self.kv_pool.block_size() {
            return (0, 0, 0);
        }
        if self.kv_pool.has_hicache() {
            let m =
                self.peek_resident_with_l2(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            if self.hybrid_cache.is_some() {
                let l1_reuse = self.peek_matched_prefix_blocks(&m.hashes[..m.l1_blocks]);
                let l2_reuse = self
                    .host_state_boundary(&m)
                    .map_or(0, |(blocks, _)| blocks - m.l1_blocks);
                return (l1_reuse, l2_reuse, m.total_blocks());
            }
            return (m.l1_blocks, m.l2_blocks, m.total_blocks());
        }
        if self.hybrid_cache.is_some() {
            let resident =
                self.peek_resident_hashes(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            let reusable = self.peek_matched_prefix_blocks(&resident);
            (reusable, 0, resident.len())
        } else {
            let kv_blocks = self.match_req_prefix_blocks(
                &req.prompt_tokens,
                &req.vision_images,
                req.lora_hash(),
            );
            (kv_blocks, 0, kv_blocks)
        }
    }

    /// Selects the next waiting queue index to admit using configured [`SchedulePolicy`]
    /// (`Lpm` with L2 HiCache warm-hit prioritization & anti-starvation aging, or strict `Fcfs`).
    pub(super) fn select_next_waiting_idx(&self) -> Option<usize> {
        if self.waiting.is_empty() {
            return None;
        }

        let is_eligible = |w: &super::WaitingRequest| {
            !self.hostkv_waits(w) && !self.is_waiting_on_prefix_leader(w)
        };
        // Strict FCFS mode: preserve arrival order directly (skipping LPM & SJF reordering).
        if self.policy.schedule_policy() == SchedulePolicy::Fcfs {
            return self
                .waiting
                .iter()
                .enumerate()
                .find(|(_, w)| is_eligible(w) && !self.should_hold_long_waiting_for_lane(&w.req))
                .and_then(|(idx, w)| self.can_admit_request(&w.req).then_some(idx));
        }

        // 1. Starvation-protected tier takes strict precedence; hold head-of-line if KV-tight.
        if let Some((idx, entry)) = self
            .waiting
            .iter()
            .enumerate()
            .filter(|(_, w)| {
                is_eligible(w)
                    && !self.should_hold_long_waiting_for_lane(&w.req)
                    && w.wait_steps >= self.lpm_max_wait_steps
            })
            .min_by_key(|(_, w)| w.enqueued_at_cycle)
        {
            return if self.can_admit_request(&entry.req) {
                Some(idx)
            } else {
                None
            };
        }

        // 2. SJF short-request fast-lane: prioritize the oldest KV-admissible short prompt
        //    (<= 256 tokens) once it has waited >= 2 steps or waited while a longer prompt ran.
        if let Some((idx, _)) = self
            .waiting
            .iter()
            .enumerate()
            .filter(|(_, w)| {
                is_eligible(w)
                    && w.req.prompt_tokens.len() <= super::SJF_SHORT_PROMPT_TOKENS
                    && (w.wait_steps >= super::SJF_FAST_LANE_WAIT_STEPS || w.bypassed_by_long)
                    && self.can_admit_request(&w.req)
            })
            .min_by_key(|(_, w)| w.enqueued_at_cycle)
        {
            return Some(idx);
        }

        // 3. Pure FIFO when prefix caching is disabled (zero RadixTree lookups).
        if !self.allow_prefix_reuse {
            return self
                .waiting
                .iter()
                .enumerate()
                .find(|(_, w)| is_eligible(w) && !self.should_hold_long_waiting_for_lane(&w.req))
                .and_then(|(idx, w)| self.can_admit_request(&w.req).then_some(idx));
        }

        // 4. Longest Prefix Match (L1 > L2 warm > cold) among KV-admissible waiting requests,
        //    breaking equal-LPM ties by smaller uncached token count, then FIFO.
        struct LpmCandidate {
            idx: usize,
            score: (usize, usize, usize),
            uncached: usize,
            cycle: u64,
        }
        let bs = self.kv_pool.block_size();
        let mut best: Option<LpmCandidate> = None;
        for (idx, w) in self.waiting.iter().enumerate() {
            if !is_eligible(w) || !self.can_admit_request(&w.req) {
                continue;
            }
            let score = self.waiting_lpm_score(&w.req);
            let uncached = w
                .req
                .prompt_tokens
                .len()
                .saturating_sub(score.0.saturating_mul(bs));
            let is_better = match &best {
                None => true,
                Some(b) => {
                    score > b.score
                        || (score == b.score
                            && (uncached < b.uncached
                                || (uncached == b.uncached && w.enqueued_at_cycle < b.cycle)))
                }
            };
            if is_better {
                best = Some(LpmCandidate {
                    idx,
                    score,
                    uncached,
                    cycle: w.enqueued_at_cycle,
                });
            }
        }
        best.map(|b| b.idx)
    }

    /// Whether the next schedule can start a waiting request. If Main is idle and it cannot, only
    /// the Lane frees blocks. The unified tier starts nothing but a `Full` chunk near its GPU
    /// limit, so its Lane must not hold back for such a request.
    pub(crate) fn can_admit_waiting(&self) -> bool {
        self.running.len() + self.lane_active_jobs() < self.max_concurrency
            && !self.free_gdn_slots.is_empty()
            && self.select_next_waiting_idx().is_some()
    }

    /// Total unallocated KV blocks still required to finish remaining prompts of already-admitted
    /// `running` prefilling sequences.
    pub(super) fn pending_running_prefill_blocks(&self) -> usize {
        let bs = self.kv_pool.block_size().max(1);
        self.running
            .iter()
            .filter(|s| s.is_prefilling())
            .map(|s| {
                let needed_total = s.req.prompt_tokens.len().div_ceil(bs);
                let allocated = self.kv_pool.block_table(s.req.id).map_or(0, |bt| bt.len());
                needed_total.saturating_sub(allocated)
            })
            .sum()
    }

    /// Effective free KV blocks available for new admissions after reserving remaining prompt blocks
    /// promised to already-admitted `running` prefillers.
    #[inline]
    pub(super) fn effective_free_kv_blocks(&self) -> usize {
        self.kv_pool
            .free_blocks()
            .saturating_sub(self.pending_running_prefill_blocks())
    }

    /// Whether nothing is running, and the free blocks left above [`super::AdmissionWatermark`].
    fn admission_room(&self) -> (bool, usize) {
        let idle = self.running.is_empty() && !self.has_active_lane_jobs();
        let active_decoders = self.running.iter().filter(|s| !s.is_prefilling()).count();
        let watermark_reserve = if idle {
            0
        } else {
            self.policy
                .watermark()
                .reserved_blocks(active_decoders, self.kv_pool.total_blocks())
        };
        let free = self
            .effective_free_kv_blocks()
            .saturating_sub(watermark_reserve);
        (idle, free)
    }

    /// `pinned` blocks plus the prompt past its first `matched` blocks.
    fn admission_fits(&self, req: &GenerateRequest, pinned: usize, matched: usize) -> bool {
        let bs = self.kv_pool.block_size().max(1);
        let (idle, free) = self.admission_room();
        let uncached = req
            .prompt_tokens
            .len()
            .saturating_sub(matched.saturating_mul(bs));
        if idle {
            free >= pinned + uncached.min(self.prefill_chunk).div_ceil(bs)
        } else {
            free > pinned + uncached.div_ceil(bs)
        }
    }

    /// Beside running work, a resident prefix never needs more blocks than a cold prompt.
    /// True therefore settles admission without a lookup, but false does not.
    pub(super) fn whole_prompt_fits(&self, req: &GenerateRequest) -> bool {
        !self.admission_room().0 && self.admission_fits(req, 0, 0)
    }

    pub(super) fn resident_prefix_fits(&self, req: &GenerateRequest, resident: &[u64]) -> bool {
        let matched = self.peek_matched_prefix_blocks(resident);
        let newly_pinned = self
            .kv_pool
            .count_unpinned_prefix_blocks(&resident[..matched]);
        self.admission_fits(req, newly_pinned, matched)
    }

    /// Checks whether enough free/evictable KV blocks exist to admit a prompt, honoring SGLang's
    /// [`super::AdmissionWatermark`] (`--schedule-conservativeness`) to protect active decoders
    /// from KV OOM preemption storms.
    pub(super) fn can_admit_request(&self, req: &GenerateRequest) -> bool {
        if self.should_hold_long_waiting_for_lane(req) {
            return false;
        }
        if !self.allow_prefix_reuse || self.disable_local_prefill_prefix_reuse {
            return self.admission_fits(req, 0, 0);
        }
        if self.kv_pool.has_hicache() {
            let (idle, free) = self.admission_room();
            let m =
                self.peek_resident_with_l2(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            let l1_matched = self.peek_matched_prefix_blocks(&m.hashes[..m.l1_blocks]);
            let newly_pinned = self
                .kv_pool
                .count_unpinned_prefix_blocks(&m.hashes[..l1_matched]);
            let l2_matched = if self.hybrid_cache.is_some() {
                self.host_state_boundary(&m)
                    .map_or(0, |(blocks, _)| blocks - m.l1_blocks)
            } else {
                m.l2_blocks
            };
            let reserve = if idle { 1 } else { 2 };
            let effective_l2 = if l2_matched > 0 {
                l2_matched.min(free.saturating_sub(newly_pinned + reserve))
            } else {
                0
            };
            return self.admission_fits(
                req,
                newly_pinned + effective_l2,
                l1_matched + effective_l2,
            );
        }
        let resident =
            self.peek_resident_hashes(&req.prompt_tokens, &req.vision_images, req.lora_hash());
        self.resident_prefix_fits(req, &resident)
    }

    /// Detects shared-prefix split boundaries against BOTH the persistent RadixTree and currently
    /// running peer sequences (catching simultaneous cold-batch splits).
    fn detect_shared_split_boundaries(
        &mut self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> Vec<usize> {
        let bs = self.kv_pool.block_size();
        let mut splits = self.detect_kv_split_boundaries(prompt_tokens, images, tenant);
        if bs == 0 || prompt_tokens.len() <= bs {
            return splits;
        }
        for img in images {
            let img_end = img.token_offset.saturating_add(img.num_vision_tokens);
            let floor_b = (img_end.min(prompt_tokens.len() - 1) / bs) * bs;
            if floor_b > 0 {
                splits.push(floor_b);
            }
            let ceil_b = img_end.div_ceil(bs) * bs;
            if ceil_b > floor_b && ceil_b < prompt_tokens.len() {
                splits.push(ceil_b);
            }
        }
        let has_hybrid = self.hybrid_cache.is_some();
        let next = usize::from(self.mtp_prefix_next);
        for peer in &mut self.running {
            let peer_prompt = &peer.req.prompt_tokens;
            if peer.req.lora_hash() != tenant || peer_prompt.len() <= bs {
                continue;
            }
            let common_toks = common_multimodal_prefix_len(
                peer_prompt,
                &peer.req.vision_images,
                prompt_tokens,
                images,
            );
            let aligned = (common_toks
                .saturating_sub(next)
                .min(prompt_tokens.len() - 1)
                / bs)
                * bs;
            if aligned >= bs.saturating_mul(2) {
                splits.push(aligned);
                if has_hybrid && peer.prompt_processed < aligned && aligned < peer_prompt.len() {
                    if let Ok(p_idx) = peer.periodic_checkpoints.binary_search(&aligned) {
                        peer.periodic_checkpoints.remove(p_idx);
                    }
                    if peer.checkpoint_targets.binary_search(&aligned).is_err() {
                        peer.checkpoint_targets.push(aligned);
                        peer.checkpoint_targets.sort_unstable();
                    }
                    if peer.split_checkpoints.binary_search(&aligned).is_err() {
                        peer.split_checkpoints.push(aligned);
                        peer.split_checkpoints.sort_unstable();
                    }
                }
            }
        }
        self.collect_lane_split_boundaries(prompt_tokens, images, tenant, bs, &mut splits);
        splits.sort_unstable();
        splits.dedup();
        splits
    }

    /// Registers a newly admitted sequence in `PagedKvPool` (with L1 + L2 HiCache restore) and
    /// for hybrid/SWA models pins/restores the longest synchronized state boundary checkpoint.
    pub(super) fn register_admitted_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> Result<AdmittedPrefixPlan> {
        self.prefix_cache_lookups += 1;
        self.prefix_cache_total_prompt_tokens += prompt_tokens.len() as u64;

        if !self.allow_prefix_reuse || self.disable_local_prefill_prefix_reuse {
            let m = self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, 0)?;
            return Ok(AdmittedPrefixPlan {
                cached_tokens: m.cached_tokens,
                needs_gdn_reset: true,
                pending_gdn_restore: None,
                checkpoint_targets: Vec::new(),
                periodic_checkpoints: Vec::new(),
                split_checkpoints: Vec::new(),
            });
        }

        if self.hybrid_cache.is_some() {
            let bs = self.kv_pool.block_size();
            let split_boundaries =
                self.detect_shared_split_boundaries(prompt_tokens, images, tenant);
            let l2_peek = if self.kv_pool.has_hicache() {
                self.peek_resident_with_l2(prompt_tokens, images, tenant)
            } else {
                let hashes = self.peek_resident_hashes(prompt_tokens, images, tenant);
                PrefixL2Match {
                    l1_blocks: hashes.len(),
                    l2_blocks: 0,
                    hashes,
                }
            };

            let l2_gdn_hit = self.host_state_boundary(&l2_peek);
            let mut l2_attempted = false;
            if let Some((l2_total_blocks, boundary_hash)) = l2_gdn_hit {
                // Which tier holds the state: HiCache restores it with the KV blocks, the state
                // tier promotes it beside them.
                let with_kv = self
                    .kv_pool
                    .hicache()
                    .is_some_and(|l2| l2.has_gdn_snapshot(boundary_hash));
                if !with_kv && let Some(ref mut st) = self.l2_state_cache {
                    st.set_protected_hash(Some(boundary_hash));
                }
                let newly_pinned = self
                    .kv_pool
                    .count_unpinned_prefix_blocks(&l2_peek.hashes[..l2_peek.l1_blocks]);
                let l2_needed = l2_total_blocks.saturating_sub(l2_peek.l1_blocks);
                if newly_pinned + l2_needed < self.kv_pool.free_blocks()
                    && let Some(dst_slot) = self
                        .hybrid_cache
                        .as_mut()
                        .and_then(HybridPrefixCache::alloc_checkpoint_slot)
                {
                    self.sync_state_unit_evictions(true);
                    let promote_op = if !with_kv {
                        self.l2_state_cache
                            .as_mut()
                            .and_then(|st| st.plan_promote(boundary_hash, dst_slot as usize))
                    } else {
                        None
                    };
                    if with_kv || promote_op.is_some() {
                        l2_attempted = true;
                        let (m, prefetch_ops) = self.register_kv_prefix_with_l2_atomic(
                            seq_id,
                            prompt_tokens,
                            images,
                            tenant,
                            l2_total_blocks,
                            true,
                            |h| (with_kv && h == boundary_hash).then_some(dst_slot as usize),
                        )?;
                        let _ = self.kv_pool.take_prefetch_ops();
                        self.sync_hybrid_evictions();
                        let restored = m.cached_blocks == l2_total_blocks && m.cached_tokens > 0;
                        if restored {
                            if let Some(ref mut st) = self.l2_state_cache {
                                st.set_protected_hash(None);
                            }
                            self.pending_state_l2_promotes.extend(promote_op);
                            self.pending_hicache_prefetch.extend(prefetch_ops);
                            let (targets, periodic, splits) = self
                                .plan_hybrid_checkpoints_for_prompt(
                                    prompt_tokens,
                                    bs,
                                    m.cached_tokens,
                                    &split_boundaries,
                                );
                            if let Some(ref mut hc) = self.hybrid_cache {
                                touch_resident_ancestors(hc, &l2_peek.hashes, l2_total_blocks, bs);
                                hc.insert_checkpoint(
                                    boundary_hash,
                                    m.cached_tokens,
                                    HybridStateKind::GdnSlot(dst_slot),
                                );
                                hc.pin(boundary_hash);
                            }
                            self.kv_pool.attach_state_anchor(boundary_hash);
                            self.sync_state_unit_evictions(true);
                            self.prefix_cache_hits += 1;
                            self.prefix_cache_hit_tokens += m.cached_tokens as u64;
                            return Ok(AdmittedPrefixPlan {
                                cached_tokens: m.cached_tokens,
                                needs_gdn_reset: false,
                                pending_gdn_restore: Some((dst_slot, boundary_hash)),
                                checkpoint_targets: targets,
                                periodic_checkpoints: periodic,
                                split_checkpoints: splits,
                            });
                        }
                        if let Some(op) = promote_op
                            && let Some(ref mut st) = self.l2_state_cache
                        {
                            st.rollback_promote(op.block_hash);
                        }
                        if !prefetch_ops.is_empty() {
                            self.kv_pool.unpin_hicache_prefetch_ops(&prefetch_ops);
                        }
                        self.kv_pool.free_sequence(seq_id);
                    }
                    self.recycle_gdn_slot_safe(dst_slot);
                }
                if let Some(ref mut st) = self.l2_state_cache {
                    st.set_protected_hash(None);
                }
            }

            let fresh_l1;
            let resident: &[u64] = if l2_attempted {
                fresh_l1 = self.peek_resident_hashes(prompt_tokens, images, tenant);
                &fresh_l1
            } else {
                &l2_peek.hashes[..l2_peek.l1_blocks]
            };
            let resident = &resident[..self.hostkv_native_limit(resident, tenant)];
            let hit = self.hybrid_cache.as_mut().and_then(|hc| {
                hc.lookup_longest_prefix_mut(&self.kv_pool, resident)
                    .and_then(|(matched_blocks, entry)| match entry.state {
                        HybridStateKind::GdnSlot(src_slot) if matched_blocks > 0 => {
                            Some((matched_blocks, src_slot, resident[matched_blocks - 1]))
                        }
                        _ => None,
                    })
            });
            let l1_matched_blocks = hit.map_or(0, |(b, _, _)| b);
            // Premix L2-State lookup: KV blocks are ALREADY warm in GPU L1, while the state
            // snapshot was demoted to CPU L2. If L2 state beats L1 GPU state, promote the state
            // slot via `StateL2PromoteOp` (0.2-7 ms H2D, 0 KV copies) and skip full prefill!
            let l2_state_hit = self
                .l2_state_cache
                .as_ref()
                .and_then(|st| st.lookup_longest_prefix(resident, bs))
                .filter(|&(mb, _, _)| mb > l1_matched_blocks);
            if let Some((l2_blocks, l2_hash, l2_entry)) = l2_state_hit {
                if let Some(ref mut l2_st) = self.l2_state_cache {
                    l2_st.set_protected_hash(Some(l2_hash));
                }
                let dst_slot_opt = self
                    .hybrid_cache
                    .as_mut()
                    .and_then(HybridPrefixCache::alloc_checkpoint_slot);
                if let Some(dst_slot) = dst_slot_opt {
                    self.sync_state_unit_evictions(true);
                    let m =
                        self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, l2_blocks)?;
                    let promote_op = if m.cached_blocks == l2_blocks && m.cached_tokens > 0 {
                        self.l2_state_cache
                            .as_mut()
                            .and_then(|st| st.plan_promote(l2_hash, dst_slot as usize))
                    } else {
                        None
                    };
                    if let Some(ref mut l2_st) = self.l2_state_cache {
                        l2_st.set_protected_hash(None);
                    }
                    if let Some(promote_op) = promote_op {
                        self.pending_state_l2_promotes.push(promote_op);
                        let (targets, periodic, splits) = self.plan_hybrid_checkpoints_for_prompt(
                            prompt_tokens,
                            bs,
                            m.cached_tokens,
                            &split_boundaries,
                        );
                        if let Some(ref mut hc) = self.hybrid_cache {
                            touch_resident_ancestors(hc, resident, l2_blocks, bs);
                            hc.insert_checkpoint_with_meta(
                                l2_hash,
                                m.cached_tokens,
                                HybridStateKind::GdnSlot(dst_slot),
                                onecat_kv::CheckpointTier::Endpoint,
                                l2_entry.is_fork,
                                l2_entry.rebuild_tokens,
                            );
                            hc.pin(l2_hash);
                        }
                        self.kv_pool.attach_state_anchor(l2_hash);
                        self.sync_state_unit_evictions(true);
                        self.prefix_cache_hits += 1;
                        self.prefix_cache_hit_tokens += m.cached_tokens as u64;
                        return Ok(AdmittedPrefixPlan {
                            cached_tokens: m.cached_tokens,
                            needs_gdn_reset: false,
                            pending_gdn_restore: Some((dst_slot, l2_hash)),
                            checkpoint_targets: targets,
                            periodic_checkpoints: periodic,
                            split_checkpoints: splits,
                        });
                    }
                    self.recycle_gdn_slot_safe(dst_slot);
                    self.kv_pool.free_sequence(seq_id);
                } else if let Some(ref mut l2_st) = self.l2_state_cache {
                    l2_st.set_protected_hash(None);
                }
            }
            if let Some((matched_blocks, src_slot, boundary_hash)) = hit {
                let m =
                    self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, matched_blocks)?;
                if m.cached_blocks == matched_blocks && m.cached_tokens > 0 {
                    let (targets, periodic, splits) = self.plan_hybrid_checkpoints_for_prompt(
                        prompt_tokens,
                        bs,
                        m.cached_tokens,
                        &split_boundaries,
                    );
                    if let Some(ref mut hc) = self.hybrid_cache {
                        touch_resident_ancestors(hc, resident, matched_blocks, bs);
                        hc.pin(boundary_hash);
                    }
                    if !self.hostkv_prefix_enabled() {
                        self.prefix_cache_hits += 1;
                        self.prefix_cache_hit_tokens += m.cached_tokens as u64;
                    }
                    return Ok(AdmittedPrefixPlan {
                        cached_tokens: m.cached_tokens,
                        needs_gdn_reset: false,
                        pending_gdn_restore: Some((src_slot, boundary_hash)),
                        checkpoint_targets: targets,
                        periodic_checkpoints: periodic,
                        split_checkpoints: splits,
                    });
                }
                self.kv_pool.free_sequence(seq_id);
                let partial_slice = &resident[..m.cached_blocks];
                if m.cached_blocks > 0
                    && let Some((shorter_blocks, shorter_slot, shorter_hash)) =
                        self.hybrid_cache.as_mut().and_then(|hc| {
                            hc.lookup_longest_prefix_mut(&self.kv_pool, partial_slice)
                                .and_then(|(mb, entry)| match entry.state {
                                    HybridStateKind::GdnSlot(s) if mb > 0 => {
                                        Some((mb, s, resident[mb - 1]))
                                    }
                                    _ => None,
                                })
                        })
                {
                    let m2 = self.register_kv_prefix(
                        seq_id,
                        prompt_tokens,
                        images,
                        tenant,
                        shorter_blocks,
                    )?;
                    if m2.cached_blocks == shorter_blocks && m2.cached_tokens > 0 {
                        let (targets, periodic, splits) = self.plan_hybrid_checkpoints_for_prompt(
                            prompt_tokens,
                            bs,
                            m2.cached_tokens,
                            &split_boundaries,
                        );
                        if let Some(ref mut hc) = self.hybrid_cache {
                            touch_resident_ancestors(hc, resident, shorter_blocks, bs);
                            hc.pin(shorter_hash);
                        }
                        if !self.hostkv_prefix_enabled() {
                            self.prefix_cache_hits += 1;
                            self.prefix_cache_hit_tokens += m2.cached_tokens as u64;
                        }
                        return Ok(AdmittedPrefixPlan {
                            cached_tokens: m2.cached_tokens,
                            needs_gdn_reset: false,
                            pending_gdn_restore: Some((shorter_slot, shorter_hash)),
                            checkpoint_targets: targets,
                            periodic_checkpoints: periodic,
                            split_checkpoints: splits,
                        });
                    }
                    self.kv_pool.free_sequence(seq_id);
                }
            }
            let m = self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, 0)?;
            let (targets, periodic, splits) =
                self.plan_hybrid_checkpoints_for_prompt(prompt_tokens, bs, 0, &split_boundaries);
            return Ok(AdmittedPrefixPlan {
                cached_tokens: m.cached_tokens,
                needs_gdn_reset: true,
                pending_gdn_restore: None,
                checkpoint_targets: targets,
                periodic_checkpoints: periodic,
                split_checkpoints: splits,
            });
        }

        if self.kv_pool.has_hicache() {
            let (m, prefetch_ops) = self.register_kv_prefix_with_l2_atomic(
                seq_id,
                prompt_tokens,
                images,
                tenant,
                usize::MAX,
                false,
                |_| None,
            )?;
            let _ = self.kv_pool.take_prefetch_ops();
            self.sync_hybrid_evictions();
            self.pending_hicache_prefetch.extend(prefetch_ops);
            if m.cached_tokens > 0 {
                self.prefix_cache_hits += 1;
                self.prefix_cache_hit_tokens += m.cached_tokens as u64;
            }
            return Ok(AdmittedPrefixPlan {
                cached_tokens: m.cached_tokens,
                needs_gdn_reset: true,
                pending_gdn_restore: None,
                checkpoint_targets: Vec::new(),
                periodic_checkpoints: Vec::new(),
                split_checkpoints: Vec::new(),
            });
        }

        let m = self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, usize::MAX)?;
        if m.cached_tokens > 0 {
            self.prefix_cache_hits += 1;
            self.prefix_cache_hit_tokens += m.cached_tokens as u64;
        }
        Ok(AdmittedPrefixPlan {
            cached_tokens: m.cached_tokens,
            needs_gdn_reset: true,
            pending_gdn_restore: None,
            checkpoint_targets: Vec::new(),
            periodic_checkpoints: Vec::new(),
            split_checkpoints: Vec::new(),
        })
    }

    // =========================================================================
    // Sparse Multi-Scale Hybrid Checkpoint Planning, Saving & Commit
    // =========================================================================

    pub(super) fn plan_hybrid_checkpoints_for_prompt(
        &self,
        prompt_tokens: &[i32],
        bs: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let turn_boundary =
            trailing_turn_boundary(prompt_tokens, &self.eos_token_ids, bs, cached_tokens);
        self.plan_hybrid_checkpoints_inner(
            prompt_tokens.len(),
            bs,
            cached_tokens,
            split_boundaries,
            turn_boundary,
        )
    }

    #[cfg(test)]
    pub(super) fn plan_hybrid_checkpoints(
        &self,
        prompt_len: usize,
        bs: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        self.plan_hybrid_checkpoints_inner(prompt_len, bs, cached_tokens, split_boundaries, None)
    }

    fn plan_hybrid_checkpoints_inner(
        &self,
        prompt_len: usize,
        bs: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
        turn_boundary: Option<usize>,
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let Some(ref hc) = self.hybrid_cache else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        let cap = hc.gdn_slot_capacity();
        let observed_docs = hc
            .endpoint_count()
            .saturating_add(usize::from(cached_tokens == 0))
            .max(self.running.len() + self.lane.jobs.len() + self.waiting.len() + 1);
        let floor_docs = self.max_concurrency.max(4);
        let effective_conc = if cap >= floor_docs.saturating_mul(2) && self.max_concurrency <= 8 {
            floor_docs
        } else if cap >= 8 {
            observed_docs.clamp(4, floor_docs)
        } else {
            observed_docs.clamp(1, cap.max(1))
        };
        plan_multiscale_boundaries_with_turn(
            prompt_len,
            bs,
            cached_tokens,
            split_boundaries,
            turn_boundary,
            hc.policy(),
            cap,
            effective_conc,
        )
    }

    /// Selects the prefill chunk length for `seq_idx` using sparse checkpoint scheduling:
    /// batches across discarded intermediate blocks at full `prefill_chunk` GEMM efficiency and
    /// stops ONLY at uncached `checkpoint_targets` (detected RadixTree splits & replay boundary).
    /// The second value is the checkpoint the chunk runs over, to be saved on the way through.
    pub(super) fn choose_prefill_chunk(
        &self,
        seq_idx: usize,
        left: usize,
        remaining_budget: usize,
    ) -> (usize, Option<usize>) {
        let seq = &self.running[seq_idx];
        // The cap depends on the whole prompt length, so a long prompt with a large cached part
        // stays long. Checkpoint targets below only ever shorten the chunk further.
        let mut chunk = left
            .min(remaining_budget)
            .min(self.prefill_chunk_limit(seq.req.prompt_tokens.len()));
        let mut passed = None;
        let Some(ref hc) = self.hybrid_cache else {
            return (chunk, passed);
        };
        if self.tail_snapshots {
            return (chunk, passed);
        }
        let start = seq.prompt_processed;
        let planned_end = start + chunk;
        // The first checkpoint inside a pass of its own is saved on the way through.
        // A native MTP drafter lags one token behind, so its state is saved at the end of a pass only.
        let mut on_the_way = !self.mtp_prefix_next
            && self.policy.pp_stages() <= 1
            && self.running.iter().filter(|s| s.is_prefilling()).count() == 1;

        for &target in &seq.checkpoint_targets {
            if target <= start {
                continue;
            }
            if target >= planned_end {
                break;
            }
            if let Some(h) = self.checkpoint_hash(&seq.req, target)
                && !hc.contains(h)
            {
                let rows = (target - start, planned_end - target);
                if std::mem::take(&mut on_the_way) && rows.0 >= 2 && rows.1 <= self.split_saves {
                    passed = Some(target);
                    continue;
                }
                chunk = target - start;
                break;
            }
        }
        (chunk, passed)
    }

    /// Plans the save of the checkpoint `target` that [`Self::choose_prefill_chunk`] ran the chunk
    /// from `start` over: `(src_active, dst_prefix, rows before it)`. Only that one: making room for
    /// the chunk may have evicted another it counted as cached, further back than a pass may save.
    pub(super) fn plan_split_save(
        &mut self,
        seq_idx: usize,
        start: usize,
        target: usize,
        pending_gdn_saves: &mut Vec<(u64, usize, i32, u64, CheckpointTier)>,
    ) -> Option<(i32, i32, i32)> {
        let mut copies = Vec::new();
        self.maybe_plan_gdn_save(seq_idx, target, &mut copies, pending_gdn_saves);
        let (src, dst) = copies.pop()?;
        Some((src, dst, (target - start) as i32))
    }

    /// Plans an async post-forward state snapshot D2D copy ONLY when a prefill chunk lands on a
    /// sparse checkpoint boundary (`checkpoint_targets`) not yet cached or queued in this step.
    pub(super) fn maybe_plan_gdn_save(
        &mut self,
        seq_idx: usize,
        end_len: usize,
        save_gdn_copies: &mut Vec<(i32, i32)>,
        pending_gdn_saves: &mut Vec<(u64, usize, i32, u64, CheckpointTier)>,
    ) {
        let bs = self.kv_pool.block_size();
        if end_len == 0 || !end_len.is_multiple_of(bs) || self.hybrid_cache.is_none() {
            return;
        }
        if self.running[seq_idx]
            .checkpoint_targets
            .binary_search(&end_len)
            .is_err()
        {
            return;
        }
        let tier = if self.running[seq_idx]
            .periodic_checkpoints
            .binary_search(&end_len)
            .is_ok()
        {
            CheckpointTier::Periodic
        } else {
            CheckpointTier::Endpoint
        };
        let seq_id = self.running[seq_idx].req.id;
        let src_gdn_slot = self.running[seq_idx].gdn_slot;
        let Some(boundary_hash) = self.checkpoint_hash(&self.running[seq_idx].req, end_len) else {
            return;
        };
        if pending_gdn_saves
            .iter()
            .any(|&(_, _, _, h, _)| h == boundary_hash)
        {
            return;
        }
        let allocated = if let Some(ref mut hc) = self.hybrid_cache {
            if hc.contains(boundary_hash) {
                hc.touch(boundary_hash);
                return;
            }
            hc.alloc_checkpoint_slot_with_tier(tier)
        } else {
            return;
        };
        self.sync_state_unit_evictions(true);
        if let Some(dst_prefix_slot) = allocated {
            save_gdn_copies.push((src_gdn_slot, dst_prefix_slot));
            pending_gdn_saves.push((seq_id, end_len, dst_prefix_slot, boundary_hash, tier));
        } else if self.hostkv.is_some() {
            let seq = &self.running[seq_idx];
            if self
                .hostkv_save_kind(&seq.req, end_len, tier, &seq.split_checkpoints)
                .is_some()
            {
                self.hostkv_note_source_unavailable();
            }
        }
    }

    /// Commits one completed Prefill Lane state checkpoint snapshot with FlashStates metadata,
    /// SGLang level=2 linear-parent demotion, and optional per-session 2-turn soft protection.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_lane_gdn_checkpoint(
        &mut self,
        boundary_hash: u64,
        token_count: usize,
        dst_prefix_slot: i32,
        tier: CheckpointTier,
        split_checkpoints: &[usize],
        checkpoint_targets: &[usize],
        restored_prefix_hash: Option<u64>,
        session_id: Option<u64>,
    ) {
        let resident = self.kv_pool.contains_prefix_hash(boundary_hash);
        let is_fork = split_checkpoints.binary_search(&token_count).is_ok();
        let rebuild = checkpoint_rebuild_tokens(token_count, tier, is_fork, checkpoint_targets);
        let mut attached = false;
        if let Some(ref mut hc) = self.hybrid_cache {
            if resident && !hc.contains(boundary_hash) {
                hc.insert_checkpoint_with_meta(
                    boundary_hash,
                    token_count,
                    HybridStateKind::GdnSlot(dst_prefix_slot),
                    tier,
                    is_fork,
                    rebuild,
                );
                attached = true;
                if tier == CheckpointTier::Endpoint && !is_fork {
                    if let Some(ph) = restored_prefix_hash {
                        hc.mark_parent_extended(ph, boundary_hash);
                    }
                    if let Some(sid) = session_id {
                        hc.record_session_checkpoint(sid, boundary_hash);
                    }
                }
            } else {
                hc.recycle_gdn_slot(dst_prefix_slot);
            }
        }
        if attached {
            self.kv_pool.attach_state_anchor(boundary_hash);
        }
        self.sync_state_unit_evictions(true);
    }

    /// Commits materialized post-forward state snapshots into `HybridPrefixCache` once their KV
    /// blocks are registered in `PagedKvPool`, recycling any slot whose sequence was cancelled.
    pub(super) fn commit_pending_gdn_saves(
        &mut self,
        pending: &[(u64, usize, i32, u64, CheckpointTier)],
    ) {
        if pending.is_empty() || self.hybrid_cache.is_none() {
            return;
        }
        for &(seq_id, token_count, dst_prefix_slot, boundary_hash, tier) in pending {
            let mut hostkv_source = None;
            if self.hostkv.is_some() {
                let exact = self
                    .running
                    .iter()
                    .find(|s| s.req.id == seq_id)
                    .and_then(|s| {
                        if s.req.cancel.is_cancelled() || s.req.tx.is_closed() {
                            return None;
                        }
                        let key = self.hostkv_checkpoint_key(
                            &s.req,
                            token_count,
                            s.prompt_processed.min(s.kv_len),
                            boundary_hash,
                        )?;
                        let kind =
                            self.hostkv_save_kind(&s.req, token_count, tier, &s.split_checkpoints);
                        Some((key, kind, s.req.sampling.session_id))
                    });
                if let Some((key, kind, session)) = exact
                    && self.hostkv_commit_prefix(&key, seq_id)
                {
                    hostkv_source = kind.map(|kind| (key, kind, session));
                } else {
                    if let Some(cache) = &mut self.hybrid_cache {
                        cache.recycle_gdn_slot(dst_prefix_slot);
                    }
                    continue;
                }
            }
            let seq_meta = self
                .running
                .iter()
                .find(|s| s.req.id == seq_id && s.all_tokens.len() >= token_count)
                .map(|s| {
                    let is_fork = s.split_checkpoints.binary_search(&token_count).is_ok();
                    let rebuild = checkpoint_rebuild_tokens(
                        token_count,
                        tier,
                        is_fork,
                        &s.checkpoint_targets,
                    );
                    (
                        is_fork,
                        rebuild,
                        s.restored_prefix_hash,
                        s.req.sampling.session_id,
                    )
                });
            let resident = seq_meta.is_some() && self.kv_pool.contains_prefix_hash(boundary_hash);
            let mut attached = false;
            if let Some(ref mut hc) = self.hybrid_cache {
                if resident
                    && let Some((is_fork, rebuild_tokens, parent_hash, session_id)) = seq_meta
                {
                    hc.insert_checkpoint_with_meta(
                        boundary_hash,
                        token_count,
                        HybridStateKind::GdnSlot(dst_prefix_slot),
                        tier,
                        is_fork,
                        rebuild_tokens,
                    );
                    attached = true;
                    if tier == CheckpointTier::Endpoint && !is_fork {
                        if let Some(ph) = parent_hash {
                            hc.mark_parent_extended(ph, boundary_hash);
                        }
                        if let Some(sid) = session_id {
                            hc.record_session_checkpoint(sid, boundary_hash);
                        }
                    }
                } else {
                    hc.recycle_gdn_slot(dst_prefix_slot);
                }
            }
            if attached {
                self.kv_pool.attach_state_anchor(boundary_hash);
            }
            if let Some((key, kind, session)) = hostkv_source {
                self.hostkv_queue_checkpoint(seq_id, key, kind, session);
            }
        }
        self.sync_state_unit_evictions(true);
    }
}

#[cfg(test)]
#[path = "prefix_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "turn_boundary_checkpoint_tests.rs"]
mod turn_boundary_tests;

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep Attention-DP x Global-EP Continuous Batching Coordinator.
//
// Coordinates `dp_size` independent KV pools and slot arenas under a single lockstep scheduler:
//   - Strict pure-phase Prefill / Decode separation (never mixes prefill & decode on one step)
//   - Anti-HoL 3-Lane admission (`ShortWarm <= 512` / `WarmSuffix <= 16K` / `ColdHeavy > 16K`)
//     with SGLang LPM prefix grouping and `cold_defer_cap` starvation protection
//   - `Min-Decode-Quantum` + adaptive micro-batch coalescing window `W_coalesce(active)`
//   - Decode-time step-boundary cross-DP skew live rebalance (`CROSS_DP_MIGRATE`)
//   - TinyLFU short-prompt L1 admission filter, linear turn-chain compaction & idle tier-down.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use onecat_kv::{DpPrefixDirectory, DpRoutingPolicy, L3NvmeKvCache, PagedKvPool, PrefixKey};
use onecat_ops::{CompiledKvTransfer, CompiledStepRequest, OnecatKvTransferKind};
use onecat_plan::TopologyConfig;

use crate::request::GenerateRequest;

use super::detokenizer::SeqDetokState;
use super::dp_policy::{
    DpRollingWindow, DpSotaPolicyConfig, min_decode_quantum_for, vision_salted_prefix_tokens,
};
use super::dp_recovery::PendingL2Commit;
use super::dp_tiering::{DpAnchorCache, DpHostL2Dir, STATE_RING_ANCHOR_MAX_TAIL};
use super::policy::SchedulerPhase;

#[cfg(test)]
#[path = "dp_coordinator_tests.rs"]
mod tests;

/// Configuration for [`DpLockstepScheduler`].
#[derive(Debug, Clone)]
pub struct DpSchedulerConfig {
    pub topology: TopologyConfig,
    pub block_size: usize,
    pub max_slots_per_dp: usize,
    pub usable_kv_pages_per_dp: usize,
    pub prefill_chunk_per_dp: usize,
    pub max_context: usize,
    pub spec_max_k: usize,
    pub eos_token_ids: Vec<i32>,
    pub enable_prefix_cache: bool,
    pub sota: DpSotaPolicyConfig,
}

/// One admitted request executing on a specific DP group and physical request slot.
pub(super) struct DpActiveSeq {
    pub(super) req: GenerateRequest,
    pub(super) dp_rank: usize,
    pub(super) req_slot: i32,
    pub(super) prompt_processed: usize,
    pub(super) kv_len: usize,
    pub(super) parent_prefix_hash: Option<u64>,
    pub(super) last_token_at: Option<Instant>,
    pub(super) generated_tokens: Vec<i32>,
    pub(super) all_tokens: Vec<i32>,
    pub(super) detok: SeqDetokState,
}

impl DpActiveSeq {
    #[inline]
    pub(super) fn is_prefilling(&self) -> bool {
        self.prompt_processed < self.req.prompt_tokens.len()
    }
}

/// Per-DP physical request-slot allocator and paged KV pool.
pub(super) struct DpPartition {
    pub(super) kv_pool: PagedKvPool,
    free_slots: Vec<i32>,
    pub(super) active_count: usize,
}

impl DpPartition {
    fn new(
        usable_pages: usize,
        block_size: usize,
        max_slots: usize,
        enable_prefix_cache: bool,
    ) -> Self {
        let kv_pool = PagedKvPool::new(usable_pages.max(1), block_size.max(1), enable_prefix_cache);
        let free_slots = (0..max_slots as i32).rev().collect();
        Self {
            kv_pool,
            free_slots,
            active_count: 0,
        }
    }

    pub(super) fn alloc_slot(&mut self) -> Option<i32> {
        let slot = self.free_slots.pop()?;
        self.active_count = self.active_count.saturating_add(1);
        Some(slot)
    }

    pub(super) fn free_slot(&mut self, slot: i32) {
        self.free_slots.push(slot);
        self.active_count = self.active_count.saturating_sub(1);
    }
}

/// Output produced when stepping [`DpLockstepScheduler::build_next_step`].
pub struct PlannedLockstepStep {
    pub kv_transfers: Vec<CompiledKvTransfer>,
    pub step_req: CompiledStepRequest,
    pub expected_outputs: usize,
}

/// One queued request waiting for DP admission (preserving progress across KV preemption).
pub(super) struct WaitingDpItem {
    pub(super) req: GenerateRequest,
    pub(super) enqueued_at: Instant,
    pub(super) preempted_generated_tokens: Vec<i32>,
    pub(super) preempted_detok: Option<SeqDetokState>,
}

impl WaitingDpItem {
    #[inline]
    pub(super) fn is_preempted(&self) -> bool {
        self.preempted_detok.is_some()
    }
}

/// Lockstep Attention-DP x Global-EP scheduler driving any [`onecat_ops::CompiledRunner`].
pub struct DpLockstepScheduler {
    pub(super) cfg: DpSchedulerConfig,
    pub(super) partitions: Vec<DpPartition>,
    pub(super) dp_anchors: Vec<DpAnchorCache>,
    pub(super) prefix_dir: DpPrefixDirectory,
    pub(super) l2_dir: DpHostL2Dir,
    pub(super) l3_nvme: L3NvmeKvCache,
    pub(super) waiting: VecDeque<WaitingDpItem>,
    pub(super) active: HashMap<u64, DpActiveSeq>,
    pub(super) pd_pending_prefills: HashMap<u64, super::dp_pd::PendingCompiledPdPrefill>,
    pub(super) completed_pd_prefills: Vec<super::dp_pd::CompletedCompiledPdPrefill>,
    pub(super) pending_kv_transfers: Vec<CompiledKvTransfer>,
    pub(super) pending_l2_commits: Vec<PendingL2Commit>,
    pub(super) next_step_id: u64,
    pub(super) decode_quantum_steps: u32,
    pub(super) consec_prefill_steps: u32,
    pub(super) cold_defer_waves: u32,
    pub(super) steps_since_rebalance: u32,
    pub(super) phase: SchedulerPhase,
    pub(super) total_prompt_tokens: u64,
    pub(super) total_completion_tokens: u64,
    pub(super) prefix_cache_hit_tokens: u64,
    pub(super) prefix_cache_total_prompt_tokens: u64,
    pub(super) prefix_cache_hits: u64,
    pub(super) prefix_cache_lookups: u64,
    pub(super) spec_rounds: u64,
    pub(super) spec_accepted_tokens: u64,
    pub(super) spec_draft_proposed: u64,
    pub(super) decode_batch_steps: u64,
    pub(super) live_rebalances: u64,
    pub(super) hol_bypasses: u64,
    pub(super) idle_offloads_planned: u64,
    pub(super) preemptions_total: u64,
    pub(super) l2_hits: u64,
    pub(super) l3_hits: u64,
    pub(super) l2_offloads: u64,
    pub(super) l3_spills: u64,
    pub(super) prefill_time_us: u64,
    pub(super) decode_time_us: u64,
    pub(super) last_device_step_ms: f64,
    pub(super) last_comm_ms: f64,
    pub(super) last_bucket_used: u32,
    pub(super) queue_wait_window: DpRollingWindow,
    pub(super) itl_window: DpRollingWindow,
}

impl DpLockstepScheduler {
    pub fn new(cfg: DpSchedulerConfig) -> Self {
        let dp_size = cfg.topology.dp_size.max(1);
        let partitions = (0..dp_size)
            .map(|_| {
                DpPartition::new(
                    cfg.usable_kv_pages_per_dp,
                    cfg.block_size,
                    cfg.max_slots_per_dp,
                    cfg.enable_prefix_cache,
                )
            })
            .collect();
        let dp_anchors = (0..dp_size)
            .map(|_| DpAnchorCache::new(cfg.sota.max_prefix_anchors_per_dp))
            .collect();
        let mut routing = DpRoutingPolicy::new(dp_size, cfg.block_size);
        routing.migrate_enabled = cfg.topology.dp_kv_migrate;
        routing.migrate_min_tokens = cfg.topology.dp_kv_migrate_min_tokens;
        let prefix_dir = DpPrefixDirectory::new(routing);
        let l2_bytes = if cfg.sota.l2_host_kv_bytes > 0 {
            cfg.sota.l2_host_kv_bytes
        } else {
            cfg.sota.l2_host_kv_gib.saturating_mul(1024 * 1024 * 1024)
        };
        let l2_dir = DpHostL2Dir::new(l2_bytes);
        let l3_bytes = if cfg.topology.l3_nvme_gb > 0.0 {
            (cfg.topology.l3_nvme_gb as f64 * 1024.0 * 1024.0 * 1024.0) as usize
        } else {
            0
        };
        let bytes_per_block = cfg.block_size.saturating_mul(2048).max(1);
        let l3_nvme = L3NvmeKvCache::new(l3_bytes, bytes_per_block);

        Self {
            cfg,
            partitions,
            dp_anchors,
            prefix_dir,
            l2_dir,
            l3_nvme,
            waiting: VecDeque::new(),
            active: HashMap::new(),
            pd_pending_prefills: HashMap::new(),
            completed_pd_prefills: Vec::new(),
            pending_kv_transfers: Vec::new(),
            pending_l2_commits: Vec::new(),
            next_step_id: 1,
            decode_quantum_steps: 0,
            consec_prefill_steps: 0,
            cold_defer_waves: 0,
            steps_since_rebalance: u32::MAX / 2,
            phase: SchedulerPhase::Idle,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            prefix_cache_hit_tokens: 0,
            prefix_cache_total_prompt_tokens: 0,
            prefix_cache_hits: 0,
            prefix_cache_lookups: 0,
            spec_rounds: 0,
            spec_accepted_tokens: 0,
            spec_draft_proposed: 0,
            decode_batch_steps: 0,
            live_rebalances: 0,
            hol_bypasses: 0,
            idle_offloads_planned: 0,
            preemptions_total: 0,
            l2_hits: 0,
            l3_hits: 0,
            l2_offloads: 0,
            l3_spills: 0,
            prefill_time_us: 0,
            decode_time_us: 0,
            last_device_step_ms: 0.0,
            last_comm_ms: 0.0,
            last_bucket_used: 0,
            queue_wait_window: DpRollingWindow::new(256),
            itl_window: DpRollingWindow::new(256),
        }
    }

    pub fn enqueue(&mut self, req: GenerateRequest) {
        if req.cancel.is_cancelled() || req.tx.is_closed() {
            return;
        }
        self.waiting.push_back(WaitingDpItem {
            req,
            enqueued_at: Instant::now(),
            preempted_generated_tokens: Vec::new(),
            preempted_detok: None,
        });
    }

    #[inline]
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.active.is_empty()
    }

    /// Minimum free-block ratio (`free / total`) across all DP L1 KV partitions.
    pub fn l1_free_block_ratio(&self) -> f64 {
        self.partitions
            .iter()
            .map(|p| {
                let total = p.kv_pool.total_blocks().max(1);
                p.kv_pool.free_blocks() as f64 / total as f64
            })
            .fold(1.0_f64, f64::min)
    }

    #[inline]
    pub fn l3_nvme(&self) -> &L3NvmeKvCache {
        &self.l3_nvme
    }

    /// Drains any post-step KV tiering ops (e.g. `L1_SAVE` on sequence completion).
    pub fn take_pending_kv_transfers(&mut self) -> Vec<CompiledKvTransfer> {
        std::mem::take(&mut self.pending_kv_transfers)
    }

    /// Cancels all active and waiting requests cleanly on engine shutdown.
    pub fn abort_all(&mut self) {
        while let Some(item) = self.waiting.pop_front() {
            item.req.cancel.cancel();
        }
        let ids: Vec<u64> = self.active.keys().copied().collect();
        for seq_id in ids {
            self.release_seq(seq_id, false);
        }
        self.pending_l2_commits.clear();
        self.pd_abort_pending_prefills("compiled scheduler aborted");
        self.phase = SchedulerPhase::Idle;
    }

    /// Prunes client-cancelled requests and releases their physical KV pages and request slots.
    pub fn prune_cancelled(&mut self) {
        let pd_map = &mut self.pd_pending_prefills;
        self.waiting.retain(|item| {
            let is_pd = pd_map.contains_key(&item.req.id);
            let alive = !item.req.cancel.is_cancelled() && (is_pd || !item.req.tx.is_closed());
            if !alive
                && is_pd
                && let Some(p) = pd_map.remove(&item.req.id)
            {
                let _ = p
                    .ready_tx
                    .send(Err(anyhow::anyhow!("PD prefill cancelled")));
            }
            alive
        });
        let dead: Vec<u64> = self
            .active
            .iter()
            .filter_map(|(&id, s)| {
                let is_pd = self.pd_pending_prefills.contains_key(&id);
                (s.req.cancel.is_cancelled() || (!is_pd && s.req.tx.is_closed())).then_some(id)
            })
            .collect();
        for id in dead {
            if let Some(p) = self.pd_pending_prefills.remove(&id) {
                let _ = p
                    .ready_tx
                    .send(Err(anyhow::anyhow!("PD prefill cancelled")));
            }
            self.release_seq(id, false);
        }
    }

    /// Admits waiting requests onto optimal DP partitions and builds the next lockstep step.
    /// Strictly enforces pure-phase separation (`PREFILL` vs `DECODE`/`SPEC_ROUND`) while using
    /// `Min-Decode-Quantum` + adaptive coalescing and Anti-HoL 3-lane admission.
    /// Returns `(seq_id, wait_ms)` if the coordinator is transitioning from Idle into a multi-DP
    /// long cold prompt (`>= 2048` tokens). Wakes immediately on the Condvar as soon as request #2
    /// arrives so simultaneous bursts pair into lockstep DP2 waves instead of splitting 1+2+2+...+1,
    /// while leaving short prompts (`< 2048`) and C=1 decode at 0 ms wait.
    /// Returns `(seq_id, blind_wait_ms, peer_wait_ms)` when transitioning from Idle into a
    /// multi-DP long prompt (`>= 2048` tokens):
    /// - `blind_wait_ms`: used only when NO peer HTTP request is currently parsing/tokenizing
    ///   (`0ms` for `>= 12K` prompts whose own parse/tokenize time already exceeds burst arrival
    ///   jitter, giving true solo `C=1` requests zero idle wait).
    /// - `peer_wait_ms`: ceiling when `pending_http_admissions > 0` (another request is actively
    ///   parsing/tokenizing right now); wakes immediately on Condvar as soon as the peer submits
    ///   or errors out.
    pub fn idle_burst_coalesce_target(&self) -> Option<(u64, u64, u64)> {
        if self.active.is_empty() && self.partitions.len() >= 2 && self.waiting.len() == 1 {
            let len = self.waiting[0].req.prompt_tokens.len();
            if len < 2_048 {
                return None;
            }
            let blind_ms = if len >= 12_288 { 0 } else { 2 };
            let peer_ms = if len >= 262_144 {
                200
            } else if len >= 131_072 {
                150
            } else if len >= 32_768 {
                100
            } else if len >= 12_288 {
                60
            } else {
                25
            };
            return Some((self.waiting[0].req.id, blind_ms, peer_ms));
        }
        None
    }

    pub fn build_next_step(&mut self) -> Option<PlannedLockstepStep> {
        self.prune_cancelled();
        let mut kv_transfers = std::mem::take(&mut self.pending_kv_transfers);

        let active_prefilling = self.active.values().any(DpActiveSeq::is_prefilling);
        let active_decoders = self.active.values().filter(|s| !s.is_prefilling()).count();
        let prefill_cap = self.cfg.sota.max_consec_prefill_with_decoders.max(1);
        if active_decoders > 0 && active_prefilling && self.consec_prefill_steps >= prefill_cap {
            self.phase = SchedulerPhase::Decode;
            let step = self.build_decode_step(&mut kv_transfers);
            if self.decode_quantum_steps >= min_decode_quantum_for(active_decoders) {
                self.consec_prefill_steps = 0;
            }
            return step;
        }
        let defer_admit = !active_prefilling
            && active_decoders > 0
            && self.should_defer_admit_for_coalesce(active_decoders);

        if defer_admit {
            self.phase = SchedulerPhase::DecodeCoalescing;
        } else {
            kv_transfers.extend(self.admit_waiting());
        }

        let has_prefill = self.active.values().any(DpActiveSeq::is_prefilling);
        if has_prefill {
            self.decode_quantum_steps = 0;
            self.consec_prefill_steps = self.consec_prefill_steps.saturating_add(1);
            self.phase = SchedulerPhase::PrefillBurst;
            return self.build_prefill_wave(kv_transfers);
        }
        if !self.active.is_empty() {
            if !defer_admit {
                self.phase = SchedulerPhase::Decode;
            }
            self.consec_prefill_steps = 0;
            return self.build_decode_step(&mut kv_transfers);
        }
        self.consec_prefill_steps = 0;
        self.phase = SchedulerPhase::Idle;
        None
    }

    pub(super) fn release_seq(&mut self, seq_id: u64, cache_prefix: bool) {
        let Some(seq) = self.active.remove(&seq_id) else {
            return;
        };
        let dp = seq.dp_rank;
        if let Some(ph) = seq.parent_prefix_hash {
            self.prefix_dir.unpin_prefix(dp, ph);
        }
        if cache_prefix && seq.kv_len >= self.cfg.block_size {
            let raw_commit = &seq.all_tokens[..seq.kv_len.min(seq.all_tokens.len())];
            let salted_commit = vision_salted_prefix_tokens(
                raw_commit,
                &seq.req.vision_images,
                self.cfg.block_size,
            );
            let commit_tokens = salted_commit.as_ref();
            let full_blocks = commit_tokens.len() / self.cfg.block_size;
            let aligned_len = full_blocks * self.cfg.block_size;
            let ring_tail = commit_tokens.len().saturating_sub(aligned_len);
            let key = PrefixKey::from_tokens(commit_tokens, self.cfg.block_size);
            let tip_hash = key.block_hashes.last().copied().unwrap_or(0);
            if tip_hash != 0
                && self
                    .prefix_dir
                    .should_admit_l1(tip_hash, commit_tokens.len())
            {
                let already_anchored = self.dp_anchors[dp].contains(tip_hash);
                let mut saved_pages = Vec::new();
                if full_blocks > 0 && !already_anchored && ring_tail <= STATE_RING_ANCHOR_MAX_TAIL {
                    self.partitions[dp]
                        .kv_pool
                        .commit_prefix_blocks(seq_id, commit_tokens);
                    let _ = self.partitions[dp].kv_pool.attach_state_anchor(tip_hash);
                    if let Some(pages) = self.partitions[dp].kv_pool.block_table(seq_id) {
                        let count = full_blocks.min(pages.len());
                        saved_pages = pages[..count].to_vec();
                        self.dp_anchors[dp].insert(tip_hash, saved_pages.clone());
                        self.pending_kv_transfers.push(CompiledKvTransfer {
                            kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE,
                            src_dp: dp as u32,
                            dst_dp: dp as u32,
                            src_slot: seq.req_slot,
                            dst_slot: -1,
                            prefix_hash: tip_hash,
                            src_pages: saved_pages.clone(),
                            dst_pages: Vec::new(),
                            pd_params: [0; 3],
                        });
                    }
                    self.prefix_dir.record_resident(dp, &key.block_hashes);
                    let _ = self.prefix_dir.record_turn_extension(
                        dp,
                        seq.parent_prefix_hash,
                        tip_hash,
                        commit_tokens.len(),
                    );
                } else if full_blocks > 0
                    && already_anchored
                    && let Some(pages) = self.partitions[dp].kv_pool.block_table(seq_id)
                {
                    let count = full_blocks.min(pages.len());
                    saved_pages = pages[..count].to_vec();
                }
                // Defer mid-burst L1->L2 mirroring unless L1 is under true eviction pressure
                // (>= 90% used) or the engine is idle; L1_SAVE prefix anchoring remains immediate.
                let total_b = self.partitions[dp].kv_pool.total_blocks();
                let free_b = self.partitions[dp].kv_pool.free_blocks();
                if self.l2_dir.is_enabled()
                    && !saved_pages.is_empty()
                    && free_b.saturating_mul(10) <= total_b
                {
                    let mut extra_ops = Vec::new();
                    self.enqueue_l1_to_l2_mirror(dp, -1, tip_hash, saved_pages, &mut extra_ops);
                    self.pending_kv_transfers.extend(extra_ops);
                }
            }
        }
        self.partitions[dp].kv_pool.free_sequence(seq_id);
        self.drain_evicted_dp(dp);
        self.partitions[dp].free_slot(seq.req_slot);
    }
}

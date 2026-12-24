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

use onecat_kv::{
    DpPrefixDirectory, DpRoutingDecision, DpRoutingPolicy, L3NvmeKvCache, PagedKvPool, PrefixKey,
};
use onecat_ops::{CompiledKvTransfer, CompiledStepRequest, OnecatKvTransferKind};
use onecat_plan::TopologyConfig;

use crate::request::{FinishReason, GenerateRequest, TokenOutput};

use super::detokenizer::SeqDetokState;
use super::dp_policy::{
    DpRollingWindow, DpSchedulerSnapshot, DpSotaPolicyConfig, PrefillLane, WaitingOrderKey,
    classify_prefill_lane, coalesce_window, min_decode_quantum_for, rank_waiting_candidates,
};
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

/// Lockstep Attention-DP x Global-EP scheduler driving any [`onecat_ops::CompiledRunner`].
pub struct DpLockstepScheduler {
    pub(super) cfg: DpSchedulerConfig,
    pub(super) partitions: Vec<DpPartition>,
    pub(super) prefix_dir: DpPrefixDirectory,
    l3_nvme: L3NvmeKvCache,
    waiting: VecDeque<(GenerateRequest, Instant)>,
    pub(super) active: HashMap<u64, DpActiveSeq>,
    pending_kv_transfers: Vec<CompiledKvTransfer>,
    pub(super) next_step_id: u64,
    pub(super) decode_quantum_steps: u32,
    cold_defer_waves: u32,
    pub(super) steps_since_rebalance: u32,
    phase: SchedulerPhase,
    total_prompt_tokens: u64,
    pub(super) total_completion_tokens: u64,
    prefix_cache_hit_tokens: u64,
    prefix_cache_total_prompt_tokens: u64,
    prefix_cache_hits: u64,
    prefix_cache_lookups: u64,
    pub(super) spec_rounds: u64,
    pub(super) spec_accepted_tokens: u64,
    pub(super) spec_draft_proposed: u64,
    pub(super) decode_batch_steps: u64,
    pub(super) live_rebalances: u64,
    hol_bypasses: u64,
    idle_offloads_planned: u64,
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
        let mut routing = DpRoutingPolicy::new(dp_size, cfg.block_size);
        routing.migrate_enabled = cfg.topology.dp_kv_migrate;
        routing.migrate_min_tokens = cfg.topology.dp_kv_migrate_min_tokens;
        let prefix_dir = DpPrefixDirectory::new(routing);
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
            prefix_dir,
            l3_nvme,
            waiting: VecDeque::new(),
            active: HashMap::new(),
            pending_kv_transfers: Vec::new(),
            next_step_id: 1,
            decode_quantum_steps: 0,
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
        self.waiting.push_back((req, Instant::now()));
    }

    #[inline]
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.active.is_empty()
    }

    #[inline]
    pub fn l3_nvme(&self) -> &L3NvmeKvCache {
        &self.l3_nvme
    }

    /// Drains any post-step KV tiering ops (e.g. `L1_SAVE` on sequence completion).
    pub fn take_pending_kv_transfers(&mut self) -> Vec<CompiledKvTransfer> {
        std::mem::take(&mut self.pending_kv_transfers)
    }

    /// Plans background L1 -> L2/L3 tier-down offloads strictly during idle windows so active
    /// decode steps never suffer synchronous offload latency spikes.
    pub fn plan_idle_offload(&mut self) -> Vec<CompiledKvTransfer> {
        if self.has_work() || !self.cfg.enable_prefix_cache || self.cfg.sota.idle_offload_batch == 0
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
                self.prefix_dir.mark_l2_mirrored(dp, hash);
                let _ = self.l3_nvme.plan_demote(hash, dp);
                self.idle_offloads_planned = self.idle_offloads_planned.saturating_add(1);
                ops.push(CompiledKvTransfer {
                    kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_TO_L2,
                    src_dp: dp as u32,
                    dst_dp: dp as u32,
                    src_slot: -1,
                    dst_slot: -1,
                    prefix_hash: hash,
                    src_pages: Vec::new(),
                    dst_pages: Vec::new(),
                });
            }
        }
        ops
    }

    pub fn snapshot(&self) -> DpSchedulerSnapshot {
        let kv_blocks_free: usize = self
            .partitions
            .iter()
            .map(|p| p.kv_pool.free_blocks())
            .sum();
        let kv_blocks_total: usize = self
            .partitions
            .iter()
            .map(|p| p.kv_pool.total_blocks())
            .sum();
        let (qw_p50, qw_p95, _) = self.queue_wait_window.percentiles();
        let (itl_p50, itl_p95, itl_p99) = self.itl_window.percentiles();
        DpSchedulerSnapshot {
            running_reqs: self.active.len(),
            waiting_reqs: self.waiting.len(),
            kv_blocks_free,
            kv_blocks_total,
            total_prompt_tokens: self.total_prompt_tokens,
            total_completion_tokens: self.total_completion_tokens,
            prefix_cache_hit_tokens: self.prefix_cache_hit_tokens,
            prefix_cache_total_prompt_tokens: self.prefix_cache_total_prompt_tokens,
            prefix_cache_hits: self.prefix_cache_hits,
            prefix_cache_lookups: self.prefix_cache_lookups,
            spec_rounds: self.spec_rounds,
            spec_accepted_tokens: self.spec_accepted_tokens,
            spec_draft_proposed: self.spec_draft_proposed,
            decode_batch_steps: self.decode_batch_steps,
            migrations_planned: self.prefix_dir.total_migrations_planned(),
            live_rebalances: self.live_rebalances,
            hol_bypasses: self.hol_bypasses,
            tiny_lfu_rejects: self.prefix_dir.tiny_lfu_rejects(),
            linear_compactions: self.prefix_dir.linear_compactions(),
            idle_offloads_planned: self.idle_offloads_planned,
            prefill_time_us: self.prefill_time_us,
            decode_time_us: self.decode_time_us,
            last_device_step_ms: self.last_device_step_ms,
            last_comm_ms: self.last_comm_ms,
            last_bucket_used: self.last_bucket_used,
            last_queue_wait_ms: self.queue_wait_window.last_ms(),
            avg_queue_wait_ms: self.queue_wait_window.avg_ms(),
            queue_wait_p50_ms: qw_p50,
            queue_wait_p95_ms: qw_p95,
            itl_p50_ms: itl_p50,
            itl_p95_ms: itl_p95,
            itl_p99_ms: itl_p99,
            itl_max_ms: self.itl_window.max_ms(),
            itl_samples: self.itl_window.total_samples(),
            phase: self.phase,
        }
    }

    /// Cancels all active and waiting requests cleanly on engine shutdown.
    pub fn abort_all(&mut self) {
        while let Some((req, _)) = self.waiting.pop_front() {
            req.cancel.cancel();
        }
        let ids: Vec<u64> = self.active.keys().copied().collect();
        for seq_id in ids {
            self.release_seq(seq_id, false);
        }
        self.phase = SchedulerPhase::Idle;
    }

    /// Prunes client-cancelled requests and releases their physical KV pages and request slots.
    pub fn prune_cancelled(&mut self) {
        self.waiting
            .retain(|(req, _)| !req.cancel.is_cancelled() && !req.tx.is_closed());
        let dead: Vec<u64> = self
            .active
            .iter()
            .filter_map(|(&id, s)| {
                (s.req.cancel.is_cancelled() || s.req.tx.is_closed()).then_some(id)
            })
            .collect();
        for id in dead {
            self.release_seq(id, false);
        }
    }

    /// Admits waiting requests onto optimal DP partitions and builds the next lockstep step.
    /// Strictly enforces pure-phase separation (`PREFILL` vs `DECODE`/`SPEC_ROUND`) while using
    /// `Min-Decode-Quantum` + adaptive coalescing and Anti-HoL 3-lane admission.
    pub fn build_next_step(&mut self) -> Option<PlannedLockstepStep> {
        self.prune_cancelled();
        let mut kv_transfers = std::mem::take(&mut self.pending_kv_transfers);

        let active_prefilling = self.active.values().any(DpActiveSeq::is_prefilling);
        let active_decoders = self.active.values().filter(|s| !s.is_prefilling()).count();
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
            self.phase = SchedulerPhase::PrefillBurst;
            return self.build_prefill_wave(kv_transfers);
        }
        if !self.active.is_empty() {
            if !defer_admit {
                self.phase = SchedulerPhase::Decode;
            }
            return self.build_decode_step(&mut kv_transfers);
        }
        self.phase = SchedulerPhase::Idle;
        None
    }

    fn should_defer_admit_for_coalesce(&self, active_decoders: usize) -> bool {
        if self.waiting.is_empty() || active_decoders == 0 {
            return false;
        }
        let dp_size = self.partitions.len().max(1);
        if self.waiting.len() >= dp_size {
            let total_uncached: usize = self
                .waiting
                .iter()
                .map(|(r, _)| {
                    let (matched, _) = self.prefix_dir.estimate_best_match(&r.prompt_tokens, 0);
                    r.prompt_tokens.len().saturating_sub(matched)
                })
                .sum();
            if total_uncached >= self.cfg.prefill_chunk_per_dp || self.waiting.len() >= dp_size * 2
            {
                return false;
            }
        }
        let quantum = min_decode_quantum_for(active_decoders);
        if self.decode_quantum_steps < quantum {
            return true;
        }
        let window = coalesce_window(active_decoders);
        let oldest_wait = self
            .waiting
            .iter()
            .map(|(_, t)| t.elapsed())
            .max()
            .unwrap_or_default();
        oldest_wait < window
    }

    fn admit_waiting(&mut self) -> Vec<CompiledKvTransfer> {
        let mut transfers = Vec::new();
        if self.waiting.is_empty() {
            return transfers;
        }

        let mut valid_queue: Vec<(GenerateRequest, Instant)> =
            Vec::with_capacity(self.waiting.len());
        while let Some((req, enq)) = self.waiting.pop_front() {
            if req.prompt_tokens.is_empty() || req.prompt_tokens.len() > self.cfg.max_context {
                let _ = req.tx.send(TokenOutput {
                    token_id: -1,
                    text_delta: String::new(),
                    finish_reason: Some(FinishReason::CapacityExceeded),
                    prompt_tokens: req.prompt_tokens.len(),
                    cached_tokens: 0,
                    completion_tokens: 0,
                    logprob_info: None,
                    matched_stop: None,
                    telemetry: None,
                });
            } else {
                valid_queue.push((req, enq));
            }
        }
        if valid_queue.is_empty() {
            return transfers;
        }

        let mut keys: Vec<WaitingOrderKey> = valid_queue
            .iter()
            .enumerate()
            .map(|(idx, (req, _))| {
                let (matched, grp_hash) =
                    self.prefix_dir.estimate_best_match(&req.prompt_tokens, 0);
                let uncached = req.prompt_tokens.len().saturating_sub(matched);
                WaitingOrderKey {
                    lane: classify_prefill_lane(uncached),
                    prefix_group_hash: grp_hash,
                    matched_tokens: matched,
                    uncached_tokens: uncached,
                    fifo_idx: idx,
                }
            })
            .collect();

        let has_warm = keys.iter().any(|k| k.lane != PrefillLane::ColdHeavy);
        let has_cold = keys.iter().any(|k| k.lane == PrefillLane::ColdHeavy);
        let force_cold = has_cold && self.cold_defer_waves >= self.cfg.sota.cold_defer_cap;
        let warm_bypass_cold = has_warm && has_cold && !force_cold;

        rank_waiting_candidates(&mut keys, force_cold);

        let dp_size = self.partitions.len();
        let mut loads: Vec<usize> = self.partitions.iter().map(|p| p.active_count).collect();
        let mut slots: Vec<Option<(GenerateRequest, Instant)>> =
            valid_queue.into_iter().map(Some).collect();
        let mut admitted_warm = false;
        let mut admitted_cold = false;

        for key in &keys {
            if warm_bypass_cold && key.lane == PrefillLane::ColdHeavy {
                continue;
            }
            let Some((req_ref, _)) = slots[key.fifo_idx].as_ref() else {
                continue;
            };
            let decision =
                self.prefix_dir
                    .route(&req_ref.prompt_tokens, 0, &loads, self.cfg.max_slots_per_dp);
            let Some(decision) = decision else {
                break;
            };
            let target_dp = decision.target_dp();
            let uncached_blocks = key.uncached_tokens.div_ceil(self.cfg.block_size).max(1);
            let needed_blocks = uncached_blocks.min(self.cfg.usable_kv_pages_per_dp.max(1));
            if self.partitions[target_dp].kv_pool.free_blocks() < needed_blocks {
                continue;
            }
            let Some(req_slot) = self.partitions[target_dp].alloc_slot() else {
                continue;
            };
            let Some((req, enqueued_at)) = slots[key.fifo_idx].take() else {
                self.partitions[target_dp].free_slot(req_slot);
                continue;
            };

            self.queue_wait_window
                .record(enqueued_at.elapsed().as_secs_f64() * 1000.0);
            if key.lane == PrefillLane::ColdHeavy {
                admitted_cold = true;
            } else {
                admitted_warm = true;
            }

            self.admit_one_seq(
                req,
                enqueued_at,
                target_dp,
                req_slot,
                decision,
                &mut transfers,
            );
            loads[target_dp] = self.partitions[target_dp].active_count;
            if loads.iter().all(|&l| l >= self.cfg.max_slots_per_dp) && dp_size > 0 {
                break;
            }
        }

        for item in slots.into_iter().flatten() {
            self.waiting.push_back(item);
        }

        if admitted_cold {
            self.cold_defer_waves = 0;
        } else if warm_bypass_cold && admitted_warm {
            self.cold_defer_waves = self.cold_defer_waves.saturating_add(1);
            self.hol_bypasses = self.hol_bypasses.saturating_add(1);
        }

        transfers
    }

    fn admit_one_seq(
        &mut self,
        req: GenerateRequest,
        enqueued_at: Instant,
        target_dp: usize,
        req_slot: i32,
        decision: DpRoutingDecision,
        transfers: &mut Vec<CompiledKvTransfer>,
    ) {
        let seq_id = req.id;
        let prompt_len = req.prompt_tokens.len();
        self.prefix_cache_lookups = self.prefix_cache_lookups.saturating_add(1);
        self.prefix_cache_total_prompt_tokens = self
            .prefix_cache_total_prompt_tokens
            .saturating_add(prompt_len as u64);

        let mut cached_tokens = 0usize;
        let mut parent_prefix_hash: Option<u64> = None;

        if self.cfg.enable_prefix_cache {
            match decision {
                DpRoutingDecision::DirectAdmit { .. } => {
                    if let Ok(m) = self.partitions[target_dp].kv_pool.register_sequence(
                        seq_id,
                        &req.prompt_tokens,
                        true,
                    ) {
                        cached_tokens = m.cached_tokens.min(prompt_len.saturating_sub(1));
                        let matched_blocks = cached_tokens / self.cfg.block_size;
                        if matched_blocks > 0
                            && let Some(pages) =
                                self.partitions[target_dp].kv_pool.block_table(seq_id)
                        {
                            let count = matched_blocks.min(pages.len());
                            let key = PrefixKey::from_tokens(
                                &req.prompt_tokens[..count * self.cfg.block_size],
                                self.cfg.block_size,
                            );
                            let last_hash = key.block_hashes.last().copied().unwrap_or(0);
                            if last_hash != 0 {
                                parent_prefix_hash = Some(last_hash);
                                self.prefix_dir.pin_prefix(target_dp, last_hash);
                            }
                            transfers.push(CompiledKvTransfer {
                                kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_ATTACH,
                                src_dp: target_dp as u32,
                                dst_dp: target_dp as u32,
                                src_slot: -1,
                                dst_slot: req_slot,
                                prefix_hash: last_hash,
                                src_pages: Vec::new(),
                                dst_pages: pages[..count].to_vec(),
                            });
                        }
                    }
                }
                DpRoutingDecision::MigrateAndAdmit(plan) => {
                    let mig_blocks = plan
                        .matched_blocks
                        .min(prompt_len.saturating_sub(1) / self.cfg.block_size);
                    let mig_tokens = mig_blocks * self.cfg.block_size;
                    let reg_ok = self.partitions[target_dp]
                        .kv_pool
                        .register_sequence(seq_id, &req.prompt_tokens, false)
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
                        if count > 0 {
                            let last_hash = plan.prefix_hashes.get(count - 1).copied().unwrap_or(0);
                            if last_hash != 0 {
                                parent_prefix_hash = Some(last_hash);
                            }
                            transfers.push(CompiledKvTransfer {
                                kind: OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE,
                                src_dp: plan.src_dp as u32,
                                dst_dp: target_dp as u32,
                                src_slot: -1,
                                dst_slot: req_slot,
                                prefix_hash: last_hash,
                                src_pages: Vec::new(),
                                dst_pages: dst_pages[..count].to_vec(),
                            });
                            cached_tokens = count * self.cfg.block_size;
                        }
                    }
                }
            }
        } else {
            let _ = self.partitions[target_dp].kv_pool.register_sequence(
                seq_id,
                &req.prompt_tokens,
                false,
            );
        }
        let evicted = self.partitions[target_dp].kv_pool.take_evicted_hashes();
        if !evicted.is_empty() {
            self.prefix_dir.record_evicted(target_dp, &evicted);
        }

        if cached_tokens > 0 {
            self.prefix_cache_hits = self.prefix_cache_hits.saturating_add(1);
            self.prefix_cache_hit_tokens = self
                .prefix_cache_hit_tokens
                .saturating_add(cached_tokens as u64);
        }
        self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(prompt_len as u64);

        let all_tokens = req.prompt_tokens.clone();
        let detok = SeqDetokState::new(
            prompt_len,
            cached_tokens,
            req.sampling.stop_strings.clone(),
            req.tx.clone(),
        )
        .with_queued_at(enqueued_at);
        self.active.insert(
            seq_id,
            DpActiveSeq {
                req,
                dp_rank: target_dp,
                req_slot,
                prompt_processed: cached_tokens,
                kv_len: cached_tokens,
                parent_prefix_hash,
                last_token_at: None,
                generated_tokens: Vec::new(),
                all_tokens,
                detok,
            },
        );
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
            let commit_tokens = &seq.all_tokens[..seq.kv_len.min(seq.all_tokens.len())];
            let full_blocks = commit_tokens.len() / self.cfg.block_size;
            let key = PrefixKey::from_tokens(commit_tokens, self.cfg.block_size);
            let tip_hash = key.block_hashes.last().copied().unwrap_or(0);
            if tip_hash != 0
                && self
                    .prefix_dir
                    .should_admit_l1(tip_hash, commit_tokens.len())
            {
                self.partitions[dp]
                    .kv_pool
                    .commit_prefix_blocks(seq_id, commit_tokens);
                if full_blocks > 0
                    && let Some(pages) = self.partitions[dp].kv_pool.block_table(seq_id)
                {
                    let count = full_blocks.min(pages.len());
                    self.pending_kv_transfers.push(CompiledKvTransfer {
                        kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE,
                        src_dp: dp as u32,
                        dst_dp: dp as u32,
                        src_slot: seq.req_slot,
                        dst_slot: -1,
                        prefix_hash: tip_hash,
                        src_pages: pages[..count].to_vec(),
                        dst_pages: Vec::new(),
                    });
                }
                self.prefix_dir.record_resident(dp, &key.block_hashes);
                let _ = self.prefix_dir.record_turn_extension(
                    dp,
                    seq.parent_prefix_hash,
                    tip_hash,
                    commit_tokens.len(),
                );
            }
        }
        self.partitions[dp].kv_pool.free_sequence(seq_id);
        let evicted = self.partitions[dp].kv_pool.take_evicted_hashes();
        if !evicted.is_empty() {
            self.prefix_dir.record_evicted(dp, &evicted);
        }
        self.partitions[dp].free_slot(seq.req_slot);
    }
}

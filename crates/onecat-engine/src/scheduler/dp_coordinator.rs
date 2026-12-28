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

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use onecat_kv::{
    DpPrefixDirectory, DpRoutingDecision, DpRoutingPolicy, L3NvmeKvCache, PagedKvPool, PrefixKey,
};
use onecat_ops::{CompiledKvTransfer, CompiledStepRequest, OnecatKvTransferKind};
use onecat_plan::TopologyConfig;

use crate::request::{FinishReason, GenerateRequest, TokenOutput};

use super::detokenizer::SeqDetokState;
use super::dp_policy::{
    DpRollingWindow, DpSotaPolicyConfig, PrefillLane, WaitingOrderKey,
    can_admit_onto_dp_prefill_wave, classify_prefill_lane, coalesce_window, min_decode_quantum_for,
    rank_waiting_candidates, sibling_prefix_fingerprint, vision_salted_prefix_tokens,
};
use super::dp_tiering::{DpAnchorCache, DpHostL2Dir};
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
    pub(super) pending_kv_transfers: Vec<CompiledKvTransfer>,
    pub(super) next_step_id: u64,
    pub(super) decode_quantum_steps: u32,
    consec_prefill_steps: u32,
    cold_defer_waves: u32,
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
        let l2_bytes = cfg.sota.l2_host_kv_gib.saturating_mul(1024 * 1024 * 1024);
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
            pending_kv_transfers: Vec::new(),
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
        self.phase = SchedulerPhase::Idle;
    }

    /// Prunes client-cancelled requests and releases their physical KV pages and request slots.
    pub fn prune_cancelled(&mut self) {
        self.waiting
            .retain(|item| !item.req.cancel.is_cancelled() && !item.req.tx.is_closed());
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

    fn should_defer_admit_for_coalesce(&self, active_decoders: usize) -> bool {
        if self.waiting.is_empty() || active_decoders == 0 {
            return false;
        }
        let quantum = min_decode_quantum_for(active_decoders);
        if self.decode_quantum_steps < quantum {
            return true;
        }
        let dp_size = self.partitions.len().max(1);
        if self.waiting.len() >= dp_size {
            let total_uncached: usize = self
                .waiting
                .iter()
                .map(|item| {
                    let (matched, _) = self
                        .prefix_dir
                        .estimate_best_match(&item.req.prompt_tokens, 0);
                    item.req.prompt_tokens.len().saturating_sub(matched)
                })
                .sum();
            if total_uncached >= self.cfg.prefill_chunk_per_dp || self.waiting.len() >= dp_size * 2
            {
                return false;
            }
        }
        let window = coalesce_window(active_decoders);
        let oldest_wait = self
            .waiting
            .iter()
            .map(|item| item.enqueued_at.elapsed())
            .max()
            .unwrap_or_default();
        oldest_wait < window
    }

    fn admit_waiting(&mut self) -> Vec<CompiledKvTransfer> {
        let mut transfers = Vec::new();
        if self.waiting.is_empty() {
            return transfers;
        }

        let max_pool_blocks = self.cfg.usable_kv_pages_per_dp.max(1);
        let mut valid_queue: Vec<WaitingDpItem> = Vec::with_capacity(self.waiting.len());
        while let Some(item) = self.waiting.pop_front() {
            let plen = item.req.prompt_tokens.len();
            let prompt_blocks = plen.div_ceil(self.cfg.block_size.max(1));
            if plen == 0 || plen > self.cfg.max_context || prompt_blocks > max_pool_blocks {
                let (reason, prompt_tokens, cached_tokens, text_delta) =
                    if let Some(d) = item.preempted_detok {
                        (
                            FinishReason::Length,
                            d.prompt_len,
                            d.cached_tokens,
                            d.decoded_text[d.emitted_len..].to_owned(),
                        )
                    } else {
                        (FinishReason::CapacityExceeded, plen, 0, String::new())
                    };
                let _ = item.req.tx.send(TokenOutput {
                    token_id: -1,
                    text_delta,
                    finish_reason: Some(reason),
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens: item.preempted_generated_tokens.len(),
                    logprob_info: None,
                    matched_stop: None,
                    telemetry: None,
                });
            } else {
                valid_queue.push(item);
            }
        }
        if valid_queue.is_empty() {
            return transfers;
        }

        let mut keys: Vec<WaitingOrderKey> = valid_queue
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let ptoks = vision_salted_prefix_tokens(
                    &item.req.prompt_tokens,
                    &item.req.vision_images,
                    self.cfg.block_size,
                );
                let (matched, grp_hash) = self.prefix_dir.estimate_best_match(&ptoks, 0);
                let uncached = item.req.prompt_tokens.len().saturating_sub(matched);
                WaitingOrderKey {
                    lane: if item.is_preempted() {
                        PrefillLane::ShortWarm
                    } else {
                        classify_prefill_lane(uncached)
                    },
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
        // Always prioritize preempted sequences resuming ahead of fresh arrivals.
        let is_preempted_flags: Vec<bool> = valid_queue
            .iter()
            .map(WaitingDpItem::is_preempted)
            .collect();
        keys.sort_by_key(|k| !is_preempted_flags[k.fifo_idx]);

        let dp_size = self.partitions.len();
        let chunk_per_dp = self.cfg.prefill_chunk_per_dp.max(1);
        let sib_min_uncached = (chunk_per_dp / 2).max(1);
        let bs = self.cfg.block_size.max(1);
        let mut active_decoders_per_dp = vec![0usize; dp_size];
        let mut dp_prefill_rem = vec![0usize; dp_size];
        let mut dp_prefill_cnt = vec![0usize; dp_size];
        let mut active_sibling_fps: HashSet<u64> = HashSet::new();
        for s in self.active.values() {
            if s.dp_rank >= dp_size {
                continue;
            }
            if s.is_prefilling() {
                let rem = s.req.prompt_tokens.len().saturating_sub(s.prompt_processed);
                dp_prefill_rem[s.dp_rank] = dp_prefill_rem[s.dp_rank].saturating_add(rem);
                dp_prefill_cnt[s.dp_rank] += 1;
                if s.req.prompt_tokens.len() >= sib_min_uncached {
                    let salted =
                        vision_salted_prefix_tokens(&s.req.prompt_tokens, &s.req.vision_images, bs);
                    let fp = sibling_prefix_fingerprint(&salted, bs);
                    if fp != 0 {
                        active_sibling_fps.insert(fp);
                    }
                }
            } else {
                active_decoders_per_dp[s.dp_rank] += 1;
            }
        }
        let mut loads: Vec<usize> = self.partitions.iter().map(|p| p.active_count).collect();
        let mut slots: Vec<Option<WaitingDpItem>> = valid_queue.into_iter().map(Some).collect();
        let mut admitted_warm = false;
        let mut admitted_cold = false;

        for key in &keys {
            let is_preempted = is_preempted_flags[key.fifo_idx];
            if !is_preempted && warm_bypass_cold && key.lane == PrefillLane::ColdHeavy {
                continue;
            }
            let Some(item_ref) = slots[key.fifo_idx].as_ref() else {
                continue;
            };
            let salted = vision_salted_prefix_tokens(
                &item_ref.req.prompt_tokens,
                &item_ref.req.vision_images,
                bs,
            );
            let sib_fp = sibling_prefix_fingerprint(&salted, bs);
            if !is_preempted
                && sib_fp != 0
                && key.uncached_tokens >= sib_min_uncached
                && active_sibling_fps.contains(&sib_fp)
            {
                continue;
            }
            let decision = self
                .prefix_dir
                .route(&salted, 0, &loads, self.cfg.max_slots_per_dp);
            let Some(mut decision) = decision else {
                break;
            };
            let mut target_dp = decision.target_dp();
            let prompt_blocks = item_ref.req.prompt_tokens.len().div_ceil(bs).max(1);
            let uncached_blocks = key.uncached_tokens.div_ceil(bs).max(1);
            let needed_blocks = uncached_blocks.min(max_pool_blocks);
            let reserve = self.dp_decode_reserve(target_dp, active_decoders_per_dp[target_dp]);
            let wave_ok = is_preempted
                || can_admit_onto_dp_prefill_wave(
                    dp_prefill_rem[target_dp],
                    dp_prefill_cnt[target_dp],
                    key.uncached_tokens,
                    chunk_per_dp,
                );
            let kv_ok = self.partitions[target_dp].kv_pool.free_blocks()
                >= needed_blocks.saturating_add(reserve);

            if !kv_ok || !wave_ok {
                if !wave_ok && kv_ok && decision.matched_blocks() > 0 {
                    continue;
                }
                let fallback_dp = (0..dp_size)
                    .filter(|&d| {
                        d != target_dp
                            && loads[d] < self.cfg.max_slots_per_dp
                            && (is_preempted
                                || can_admit_onto_dp_prefill_wave(
                                    dp_prefill_rem[d],
                                    dp_prefill_cnt[d],
                                    key.uncached_tokens,
                                    chunk_per_dp,
                                ))
                            && self.partitions[d].kv_pool.free_blocks()
                                >= prompt_blocks.saturating_add(
                                    self.dp_decode_reserve(d, active_decoders_per_dp[d]),
                                )
                    })
                    .min_by_key(|&d| (dp_prefill_rem[d], loads[d]));
                let Some(fb) = fallback_dp else {
                    continue;
                };
                target_dp = fb;
                decision = DpRoutingDecision::DirectAdmit {
                    dp_rank: fb,
                    matched_blocks: 0,
                };
            }

            let Some(req_slot) = self.partitions[target_dp].alloc_slot() else {
                continue;
            };
            let Some(item) = slots[key.fifo_idx].take() else {
                self.partitions[target_dp].free_slot(req_slot);
                continue;
            };

            self.queue_wait_window
                .record(item.enqueued_at.elapsed().as_secs_f64() * 1000.0);
            if key.lane == PrefillLane::ColdHeavy {
                admitted_cold = true;
            } else {
                admitted_warm = true;
            }

            let seq_id = item.req.id;
            self.admit_one_seq(item, target_dp, req_slot, decision, &mut transfers);
            loads[target_dp] = self.partitions[target_dp].active_count;
            if let Some(admitted) = self.active.get(&seq_id) {
                let rem = admitted
                    .req
                    .prompt_tokens
                    .len()
                    .saturating_sub(admitted.prompt_processed);
                dp_prefill_rem[target_dp] = dp_prefill_rem[target_dp].saturating_add(rem);
                dp_prefill_cnt[target_dp] += 1;
                if sib_fp != 0 && rem >= sib_min_uncached {
                    active_sibling_fps.insert(sib_fp);
                }
            }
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

    /// Always reserves decode headroom whenever active decoders are present (including for
    /// resuming preempted sequences) to prevent immediate re-admit preemption ping-pong storms.
    #[inline]
    fn dp_decode_reserve(&self, dp: usize, active_decoders: usize) -> usize {
        if active_decoders == 0 || self.cfg.sota.decode_reserve_blocks_per_seq == 0 {
            return 0;
        }
        let total = self.partitions[dp].kv_pool.total_blocks();
        if total < 32 {
            return 0;
        }
        active_decoders
            .saturating_mul(self.cfg.sota.decode_reserve_blocks_per_seq)
            .min(total / 8)
    }

    fn admit_one_seq(
        &mut self,
        item: WaitingDpItem,
        target_dp: usize,
        req_slot: i32,
        decision: DpRoutingDecision,
        transfers: &mut Vec<CompiledKvTransfer>,
    ) {
        let req = item.req;
        let enqueued_at = item.enqueued_at;
        let is_resume = item.preempted_detok.is_some();
        let seq_id = req.id;
        let prompt_len = req.prompt_tokens.len();
        self.prefix_cache_lookups = self.prefix_cache_lookups.saturating_add(1);
        self.prefix_cache_total_prompt_tokens = self
            .prefix_cache_total_prompt_tokens
            .saturating_add(prompt_len as u64);

        let prefix_tokens = vision_salted_prefix_tokens(
            &req.prompt_tokens,
            &req.vision_images,
            self.cfg.block_size,
        );
        let (cached_tokens, parent_prefix_hash) = self.attach_admitted_prefix(
            seq_id,
            &prefix_tokens,
            target_dp,
            req_slot,
            decision,
            transfers,
        );
        self.drain_evicted_dp(target_dp);

        if cached_tokens > 0 {
            self.prefix_cache_hits = self.prefix_cache_hits.saturating_add(1);
            self.prefix_cache_hit_tokens = self
                .prefix_cache_hit_tokens
                .saturating_add(cached_tokens as u64);
        }
        if !is_resume {
            self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(prompt_len as u64);
        }

        let all_tokens = req.prompt_tokens.clone();
        let detok = item.preempted_detok.unwrap_or_else(|| {
            SeqDetokState::new(
                prompt_len,
                cached_tokens,
                req.sampling.stop_strings.clone(),
                req.tx.clone(),
            )
            .with_queued_at(enqueued_at)
        });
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
                generated_tokens: item.preempted_generated_tokens,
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
            let raw_commit = &seq.all_tokens[..seq.kv_len.min(seq.all_tokens.len())];
            let salted_commit = vision_salted_prefix_tokens(
                raw_commit,
                &seq.req.vision_images,
                self.cfg.block_size,
            );
            let commit_tokens = salted_commit.as_ref();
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
                let _ = self.partitions[dp].kv_pool.attach_state_anchor(tip_hash);
                let mut saved_pages = Vec::new();
                if full_blocks > 0
                    && let Some(pages) = self.partitions[dp].kv_pool.block_table(seq_id)
                {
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
                    });
                }
                self.prefix_dir.record_resident(dp, &key.block_hashes);
                let _ = self.prefix_dir.record_turn_extension(
                    dp,
                    seq.parent_prefix_hash,
                    tip_hash,
                    commit_tokens.len(),
                );
                // Under L1 pressure (>= 50% used), proactively back up to L2 DRAM before eviction!
                let total_b = self.partitions[dp].kv_pool.total_blocks();
                let free_b = self.partitions[dp].kv_pool.free_blocks();
                if self.l2_dir.is_enabled()
                    && !saved_pages.is_empty()
                    && free_b.saturating_mul(2) <= total_b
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

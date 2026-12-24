// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep Attention-DP x Global-EP Continuous Batching Coordinator.
//
// Manages `dp_size` independent KV pools and slot arenas under a single lockstep scheduler so
// every Attention-DP group enters global MoE EP All-to-All together with zero straggler stalls,
// prefix-aware DP routing, cross-DP hot-prefix migration, and pure-phase prefill/decode control.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use onecat_kv::{
    DpPrefixDirectory, DpRoutingDecision, DpRoutingPolicy, L3NvmeKvCache, PagedKvPool, PrefixKey,
};
use onecat_ops::{
    CompiledDpBatch, CompiledKvTransfer, CompiledStepRequest, OnecatCompiledStepKind,
    OnecatDpSeqDesc, OnecatKvTransferKind,
};
use onecat_plan::TopologyConfig;

use crate::request::{FinishReason, GenerateRequest, TokenOutput};

use super::detokenizer::SeqDetokState;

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
}

/// One admitted request executing on a specific DP group and physical request slot.
pub(super) struct DpActiveSeq {
    pub(super) req: GenerateRequest,
    pub(super) dp_rank: usize,
    pub(super) req_slot: i32,
    pub(super) prompt_processed: usize,
    pub(super) kv_len: usize,
    pub(super) generated_tokens: Vec<i32>,
    pub(super) all_tokens: Vec<i32>,
    pub(super) detok: SeqDetokState,
}

impl DpActiveSeq {
    #[inline]
    fn is_prefilling(&self) -> bool {
        self.prompt_processed < self.req.prompt_tokens.len()
    }
}

/// Per-DP physical request-slot allocator and paged KV pool.
struct DpPartition {
    kv_pool: PagedKvPool,
    free_slots: Vec<i32>,
    active_count: usize,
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

    fn alloc_slot(&mut self) -> Option<i32> {
        let slot = self.free_slots.pop()?;
        self.active_count = self.active_count.saturating_add(1);
        Some(slot)
    }

    fn free_slot(&mut self, slot: i32) {
        self.free_slots.push(slot);
        self.active_count = self.active_count.saturating_sub(1);
    }
}

/// Snapshot of scheduler load and KV cache metrics for `EngineStats`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DpSchedulerSnapshot {
    pub running_reqs: usize,
    pub waiting_reqs: usize,
    pub kv_blocks_free: usize,
    pub kv_blocks_total: usize,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub prefix_cache_hit_tokens: u64,
    pub prefix_cache_total_prompt_tokens: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_lookups: u64,
    pub spec_rounds: u64,
    pub spec_accepted_tokens: u64,
    pub migrations_planned: u64,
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
    partitions: Vec<DpPartition>,
    prefix_dir: DpPrefixDirectory,
    l3_nvme: L3NvmeKvCache,
    waiting: VecDeque<(GenerateRequest, Instant)>,
    pub(super) active: HashMap<u64, DpActiveSeq>,
    pending_kv_transfers: Vec<CompiledKvTransfer>,
    next_step_id: u64,
    total_prompt_tokens: u64,
    pub(super) total_completion_tokens: u64,
    prefix_cache_hit_tokens: u64,
    prefix_cache_total_prompt_tokens: u64,
    prefix_cache_hits: u64,
    prefix_cache_lookups: u64,
    pub(super) spec_rounds: u64,
    pub(super) spec_accepted_tokens: u64,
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
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            prefix_cache_hit_tokens: 0,
            prefix_cache_total_prompt_tokens: 0,
            prefix_cache_hits: 0,
            prefix_cache_lookups: 0,
            spec_rounds: 0,
            spec_accepted_tokens: 0,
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
            migrations_planned: self.prefix_dir.total_migrations_planned(),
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
    /// Strictly enforces pure-phase separation: a step is either `PREFILL` or `DECODE`/`SPEC_ROUND`.
    pub fn build_next_step(&mut self) -> Option<PlannedLockstepStep> {
        self.prune_cancelled();
        let mut kv_transfers = std::mem::take(&mut self.pending_kv_transfers);
        kv_transfers.extend(self.admit_waiting());

        let has_prefill = self.active.values().any(DpActiveSeq::is_prefilling);
        if has_prefill {
            return self.build_prefill_wave(kv_transfers);
        }
        if !self.active.is_empty() {
            return self.build_decode_step(&mut kv_transfers);
        }
        None
    }

    fn admit_waiting(&mut self) -> Vec<CompiledKvTransfer> {
        let mut transfers = Vec::new();
        let dp_size = self.partitions.len();
        let mut loads: Vec<usize> = self.partitions.iter().map(|p| p.active_count).collect();

        while let Some((req, _)) = self.waiting.front() {
            if req.prompt_tokens.is_empty() || req.prompt_tokens.len() > self.cfg.max_context {
                if let Some((bad, _)) = self.waiting.pop_front() {
                    let _ = bad.tx.send(TokenOutput {
                        token_id: -1,
                        text_delta: String::new(),
                        finish_reason: Some(FinishReason::CapacityExceeded),
                        prompt_tokens: bad.prompt_tokens.len(),
                        cached_tokens: 0,
                        completion_tokens: 0,
                        logprob_info: None,
                        matched_stop: None,
                        telemetry: None,
                    });
                }
                continue;
            }
            let decision =
                self.prefix_dir
                    .route(&req.prompt_tokens, 0, &loads, self.cfg.max_slots_per_dp);
            let Some(decision) = decision else {
                break;
            };
            let target_dp = decision.target_dp();
            let prompt_blocks = req.prompt_tokens.len().div_ceil(self.cfg.block_size);
            if self.partitions[target_dp].kv_pool.free_blocks() < prompt_blocks.min(4) {
                break;
            }
            let Some((req, enqueued_at)) = self.waiting.pop_front() else {
                break;
            };
            let Some(req_slot) = self.partitions[target_dp].alloc_slot() else {
                self.waiting.push_front((req, enqueued_at));
                break;
            };

            let seq_id = req.id;
            let prompt_len = req.prompt_tokens.len();
            self.prefix_cache_lookups = self.prefix_cache_lookups.saturating_add(1);
            self.prefix_cache_total_prompt_tokens = self
                .prefix_cache_total_prompt_tokens
                .saturating_add(prompt_len as u64);

            let mut cached_tokens = 0usize;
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
                                let last_hash =
                                    plan.prefix_hashes.get(count - 1).copied().unwrap_or(0);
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

            loads[target_dp] = self.partitions[target_dp].active_count;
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
                    generated_tokens: Vec::new(),
                    all_tokens,
                    detok,
                },
            );
            if loads.iter().all(|&l| l >= self.cfg.max_slots_per_dp) && dp_size > 0 {
                break;
            }
        }
        transfers
    }

    fn build_prefill_wave(
        &mut self,
        kv_transfers: Vec<CompiledKvTransfer>,
    ) -> Option<PlannedLockstepStep> {
        let dp_size = self.partitions.len();
        let mut batches: Vec<CompiledDpBatch> = (0..dp_size)
            .map(|d| CompiledDpBatch {
                dp_rank: d as u32,
                ..CompiledDpBatch::default()
            })
            .collect();
        let mut dp_budget = vec![self.cfg.prefill_chunk_per_dp.max(1); dp_size];
        let mut active_dp_mask = 0u32;
        let mut expected_outputs = 0usize;

        // Aging-SRPT: prioritize shorter remaining uncached prompts to prevent HOL blocking.
        let mut candidates: Vec<(usize, u64)> = self
            .active
            .iter()
            .filter_map(|(&id, s)| {
                if s.is_prefilling() {
                    Some((
                        s.req.prompt_tokens.len().saturating_sub(s.prompt_processed),
                        id,
                    ))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_unstable();
        let solo_cp_mult = if candidates.len() == 1 && dp_size > 1 {
            dp_size
        } else {
            1
        };

        for (_, seq_id) in candidates {
            let Some(seq) = self.active.get_mut(&seq_id) else {
                continue;
            };
            let dp = seq.dp_rank;
            if dp_budget[dp] == 0 {
                continue;
            }
            let start = seq.prompt_processed;
            let total = seq.req.prompt_tokens.len();
            let eff_budget = dp_budget[dp].saturating_mul(solo_cp_mult);
            let chunk = (total - start).min(eff_budget);
            if chunk == 0 {
                continue;
            }
            let mut tmp_slots = Vec::new();
            if self.partitions[dp]
                .kv_pool
                .ensure_slots_into(seq_id, start, chunk, &mut tmp_slots)
                .is_err()
            {
                continue;
            }
            let evicted = self.partitions[dp].kv_pool.take_evicted_hashes();
            if !evicted.is_empty() {
                self.prefix_dir.record_evicted(dp, &evicted);
            }
            let pages = self.partitions[dp]
                .kv_pool
                .block_table(seq_id)
                .map(<[i32]>::to_vec)
                .unwrap_or_default();

            let b = &mut batches[dp];
            let token_offset = b.token_ids.len() as u32;
            b.token_ids
                .extend_from_slice(&seq.req.prompt_tokens[start..start + chunk]);
            let kv_pages_offset = b.kv_page_ids.len() as u32;
            b.kv_page_ids.extend_from_slice(&pages);

            let prev3 = [
                if start >= 3 {
                    seq.req.prompt_tokens[start - 3]
                } else {
                    -1
                },
                if start >= 2 {
                    seq.req.prompt_tokens[start - 2]
                } else {
                    -1
                },
                if start >= 1 {
                    seq.req.prompt_tokens[start - 1]
                } else {
                    -1
                },
            ];
            let is_final = start + chunk == total;
            let greedy = seq.req.sampling.temperature <= 1e-6;
            let mut flags = 0u32;
            if is_final {
                flags |= 1 << 0;
                expected_outputs += 1;
            }
            if greedy {
                flags |= 1 << 2;
            }

            b.seqs.push(OnecatDpSeqDesc {
                seq_id,
                seed: seq.req.sampling.seed,
                media_handle: 0,
                req_slot: seq.req_slot,
                start_pos: start as i32,
                token_offset,
                num_tokens: chunk as u32,
                prompt_total: total as u32,
                prev3,
                kv_pages_offset,
                num_kv_pages: pages.len() as u32,
                flags,
                temperature: seq.req.sampling.temperature,
                top_p: seq.req.sampling.top_p,
                top_k: seq.req.sampling.top_k,
                repetition_penalty: seq.req.sampling.repetition_penalty,
                presence_penalty: seq.req.sampling.presence_penalty,
                frequency_penalty: seq.req.sampling.frequency_penalty,
                reserved: [0u32; 4],
            });
            seq.prompt_processed = start + chunk;
            seq.kv_len = seq.prompt_processed;
            dp_budget[dp] = dp_budget[dp].saturating_sub(chunk);
            active_dp_mask |= 1u32 << dp;
        }

        if active_dp_mask == 0 {
            return None;
        }
        let step_id = self.next_step_id;
        self.next_step_id = self.next_step_id.saturating_add(1);
        let step_flags = if self.active.len() == 1 { 1u32 } else { 0u32 };
        Some(PlannedLockstepStep {
            kv_transfers,
            step_req: CompiledStepRequest {
                step_kind: OnecatCompiledStepKind::ONECAT_STEP_PREFILL,
                step_id,
                active_dp_mask,
                spec_k: 0,
                flags: step_flags,
                dp_batches: batches,
            },
            expected_outputs: expected_outputs.max(1),
        })
    }

    fn build_decode_step(
        &mut self,
        kv_transfers: &mut Vec<CompiledKvTransfer>,
    ) -> Option<PlannedLockstepStep> {
        let dp_size = self.partitions.len();
        let mut batches: Vec<CompiledDpBatch> = (0..dp_size)
            .map(|d| CompiledDpBatch {
                dp_rank: d as u32,
                ..CompiledDpBatch::default()
            })
            .collect();
        let mut active_dp_mask = 0u32;
        let mut expected_outputs = 0usize;
        let use_spec = self.cfg.spec_max_k > 0;
        let extra_tokens = if use_spec { self.cfg.spec_max_k + 1 } else { 1 };

        let mut seq_ids: Vec<(usize, i32, u64)> = self
            .active
            .iter()
            .filter_map(|(&id, s)| (!s.is_prefilling()).then_some((s.dp_rank, s.req_slot, id)))
            .collect();
        seq_ids.sort_unstable();

        for (dp, _, seq_id) in seq_ids {
            let Some(seq) = self.active.get(&seq_id) else {
                continue;
            };
            let mut tmp_slots = Vec::new();
            if self.partitions[dp]
                .kv_pool
                .ensure_slots_into(seq_id, seq.kv_len, extra_tokens, &mut tmp_slots)
                .is_err()
            {
                continue;
            }
            let evicted = self.partitions[dp].kv_pool.take_evicted_hashes();
            if !evicted.is_empty() {
                self.prefix_dir.record_evicted(dp, &evicted);
            }
            let pages = self.partitions[dp]
                .kv_pool
                .block_table(seq_id)
                .map(<[i32]>::to_vec)
                .unwrap_or_default();
            let last_tok = seq.all_tokens.last().copied().unwrap_or(0);
            let n_all = seq.all_tokens.len();
            let prev3 = [
                if n_all >= 4 {
                    seq.all_tokens[n_all - 4]
                } else {
                    -1
                },
                if n_all >= 3 {
                    seq.all_tokens[n_all - 3]
                } else {
                    -1
                },
                if n_all >= 2 {
                    seq.all_tokens[n_all - 2]
                } else {
                    -1
                },
            ];
            let greedy = seq.req.sampling.temperature <= 1e-6;
            let flags = if greedy { 1u32 << 2 } else { 0u32 };

            let b = &mut batches[dp];
            let token_offset = b.token_ids.len() as u32;
            b.token_ids.push(last_tok);
            let kv_pages_offset = b.kv_page_ids.len() as u32;
            b.kv_page_ids.extend_from_slice(&pages);

            b.seqs.push(OnecatDpSeqDesc {
                seq_id,
                seed: seq
                    .req
                    .sampling
                    .seed
                    .wrapping_add(seq.generated_tokens.len() as u64),
                media_handle: 0,
                req_slot: seq.req_slot,
                start_pos: seq.kv_len as i32,
                token_offset,
                num_tokens: 1,
                prompt_total: seq.req.prompt_tokens.len() as u32,
                prev3,
                kv_pages_offset,
                num_kv_pages: pages.len() as u32,
                flags,
                temperature: seq.req.sampling.temperature,
                top_p: seq.req.sampling.top_p,
                top_k: seq.req.sampling.top_k,
                repetition_penalty: seq.req.sampling.repetition_penalty,
                presence_penalty: seq.req.sampling.presence_penalty,
                frequency_penalty: seq.req.sampling.frequency_penalty,
                reserved: [0u32; 4],
            });
            active_dp_mask |= 1u32 << dp;
            expected_outputs += 1;
        }

        if active_dp_mask == 0 {
            return None;
        }
        let step_id = self.next_step_id;
        self.next_step_id = self.next_step_id.saturating_add(1);
        let step_kind = if use_spec {
            OnecatCompiledStepKind::ONECAT_STEP_SPEC_ROUND
        } else {
            OnecatCompiledStepKind::ONECAT_STEP_DECODE
        };
        Some(PlannedLockstepStep {
            kv_transfers: std::mem::take(kv_transfers),
            step_req: CompiledStepRequest {
                step_kind,
                step_id,
                active_dp_mask,
                spec_k: if use_spec {
                    self.cfg.spec_max_k as u32
                } else {
                    0
                },
                flags: 0,
                dp_batches: batches,
            },
            expected_outputs,
        })
    }

    pub(super) fn release_seq(&mut self, seq_id: u64, cache_prefix: bool) {
        let Some(seq) = self.active.remove(&seq_id) else {
            return;
        };
        let dp = seq.dp_rank;
        if cache_prefix && seq.kv_len >= self.cfg.block_size {
            let commit_tokens = &seq.all_tokens[..seq.kv_len.min(seq.all_tokens.len())];
            let full_blocks = commit_tokens.len() / self.cfg.block_size;
            self.partitions[dp]
                .kv_pool
                .commit_prefix_blocks(seq_id, commit_tokens);
            let key = PrefixKey::from_tokens(commit_tokens, self.cfg.block_size);
            if full_blocks > 0
                && let Some(pages) = self.partitions[dp].kv_pool.block_table(seq_id)
                && let Some(&last_hash) = key.block_hashes.last()
            {
                let count = full_blocks.min(pages.len());
                self.pending_kv_transfers.push(CompiledKvTransfer {
                    kind: OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE,
                    src_dp: dp as u32,
                    dst_dp: dp as u32,
                    src_slot: seq.req_slot,
                    dst_slot: -1,
                    prefix_hash: last_hash,
                    src_pages: pages[..count].to_vec(),
                    dst_pages: Vec::new(),
                });
            }
            self.prefix_dir.record_resident(dp, &key.block_hashes);
        }
        self.partitions[dp].kv_pool.free_sequence(seq_id);
        let evicted = self.partitions[dp].kv_pool.take_evicted_hashes();
        if !evicted.is_empty() {
            self.prefix_dir.record_evicted(dp, &evicted);
        }
        self.partitions[dp].free_slot(seq.req_slot);
    }
}

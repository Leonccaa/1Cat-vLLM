// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Lockstep DPxEP Prefill Wave Builder, Decode Step Builder & Live Skew Rebalance.

use onecat_ops::{
    CompiledDpBatch, CompiledKvTransfer, CompiledStepRequest, OnecatCompiledStepKind,
    OnecatDpSeqDesc, OnecatKvTransferKind,
};

use super::dp_coordinator::{DpLockstepScheduler, PlannedLockstepStep};
use super::dp_policy::should_live_rebalance;

impl DpLockstepScheduler {
    pub(super) fn build_prefill_wave(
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

        let mut candidates: Vec<(usize, u64)> = self
            .active
            .iter()
            .filter_map(|(&id, s)| {
                s.is_prefilling().then_some((
                    s.req.prompt_tokens.len().saturating_sub(s.prompt_processed),
                    id,
                ))
            })
            .collect();
        candidates.sort_unstable();
        let solo_cp_mult = if candidates.len() == 1 && dp_size > 1 {
            dp_size
        } else {
            1
        };

        for (_, seq_id) in candidates {
            let (dp, start, total) = match self.active.get(&seq_id) {
                Some(seq) => (
                    seq.dp_rank,
                    seq.prompt_processed,
                    seq.req.prompt_tokens.len(),
                ),
                None => continue,
            };
            if dp_budget[dp] == 0 {
                continue;
            }
            let eff_budget = dp_budget[dp].saturating_mul(solo_cp_mult);
            let chunk = (total - start).min(eff_budget);
            if chunk == 0 {
                continue;
            }
            let mut tmp_slots = Vec::new();
            let mut alloc_ok = self.partitions[dp]
                .kv_pool
                .ensure_slots_into(seq_id, start, chunk, &mut tmp_slots)
                .is_ok();
            while !alloc_ok && self.preempt_dp_victim_except(dp, seq_id) {
                tmp_slots.clear();
                alloc_ok = self.partitions[dp]
                    .kv_pool
                    .ensure_slots_into(seq_id, start, chunk, &mut tmp_slots)
                    .is_ok();
            }
            if !alloc_ok {
                self.fail_dp_prefill_capacity(seq_id);
                continue;
            }
            self.drain_evicted_dp(dp);
            let pages = self.partitions[dp]
                .kv_pool
                .block_table(seq_id)
                .map(<[i32]>::to_vec)
                .unwrap_or_default();
            let Some(seq) = self.active.get_mut(&seq_id) else {
                continue;
            };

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
                media_handle: if seq.req.vision_images.is_empty() {
                    0
                } else {
                    seq_id
                },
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

    /// Migrates 1 shortest-KV active decoder across DP groups at a clean decode step boundary
    /// when load skew crosses a static decode bucket or leaves a peer DP idle.
    fn try_live_skew_rebalance(&mut self, kv_transfers: &mut Vec<CompiledKvTransfer>) {
        let dp_size = self.partitions.len();
        if dp_size < 2 || !self.cfg.topology.dp_kv_migrate {
            return;
        }
        let mut loads = vec![0usize; dp_size];
        for s in self.active.values() {
            if !s.is_prefilling() && s.dp_rank < dp_size {
                loads[s.dp_rank] += 1;
            }
        }
        let Some((src_dp, dst_dp)) = should_live_rebalance(
            &loads,
            &self.cfg.sota.decode_buckets,
            self.steps_since_rebalance,
            self.cfg.sota.rebalance_cooldown_steps,
            self.cfg.sota.rebalance_min_skew,
        ) else {
            return;
        };

        let Some(victim_id) = self
            .active
            .iter()
            .filter(|(_, s)| !s.is_prefilling() && s.dp_rank == src_dp && s.kv_len > 0)
            .min_by_key(|(id, s)| (s.kv_len, **id))
            .map(|(&id, _)| id)
        else {
            return;
        };
        let Some(src_pages) = self.partitions[src_dp]
            .kv_pool
            .block_table(victim_id)
            .map(<[i32]>::to_vec)
        else {
            return;
        };
        if src_pages.is_empty()
            || self.partitions[dst_dp].kv_pool.free_blocks() < src_pages.len() + 2
        {
            return;
        }
        let Some(dst_slot) = self.partitions[dst_dp].alloc_slot() else {
            return;
        };
        let Some(seq) = self.active.get(&victim_id) else {
            self.partitions[dst_dp].free_slot(dst_slot);
            return;
        };
        let src_slot = seq.req_slot;
        let kv_len = seq.kv_len;
        let reg_ok = self.partitions[dst_dp]
            .kv_pool
            .register_sequence(victim_id, &seq.all_tokens, false)
            .is_ok();
        let mut tmp_slots = Vec::new();
        let alloc_ok = reg_ok
            && self.partitions[dst_dp]
                .kv_pool
                .ensure_slots_into(victim_id, 0, kv_len.max(1), &mut tmp_slots)
                .is_ok();
        let dst_pages = if alloc_ok {
            self.partitions[dst_dp]
                .kv_pool
                .block_table(victim_id)
                .map(<[i32]>::to_vec)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let n_pg = src_pages.len().min(dst_pages.len());
        if !alloc_ok || n_pg == 0 {
            self.partitions[dst_dp].kv_pool.free_sequence(victim_id);
            self.partitions[dst_dp].free_slot(dst_slot);
            return;
        }

        if let Some(seq_mut) = self.active.get_mut(&victim_id) {
            if let Some(ph) = seq_mut.parent_prefix_hash.take() {
                self.prefix_dir.unpin_prefix(src_dp, ph);
            }
            seq_mut.dp_rank = dst_dp;
            seq_mut.req_slot = dst_slot;
        }
        self.partitions[src_dp].kv_pool.free_sequence(victim_id);
        self.partitions[src_dp].free_slot(src_slot);

        kv_transfers.push(CompiledKvTransfer {
            kind: OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE,
            src_dp: src_dp as u32,
            dst_dp: dst_dp as u32,
            src_slot,
            dst_slot,
            prefix_hash: 0,
            src_pages: src_pages[..n_pg].to_vec(),
            dst_pages: dst_pages[..n_pg].to_vec(),
        });
        self.steps_since_rebalance = 0;
        self.live_rebalances = self.live_rebalances.saturating_add(1);
    }

    pub(super) fn build_decode_step(
        &mut self,
        kv_transfers: &mut Vec<CompiledKvTransfer>,
    ) -> Option<PlannedLockstepStep> {
        self.steps_since_rebalance = self.steps_since_rebalance.saturating_add(1);
        self.decode_quantum_steps = self.decode_quantum_steps.saturating_add(1);
        self.try_live_skew_rebalance(kv_transfers);

        let use_spec = self.cfg.spec_max_k > 0;
        let extra_tokens = if use_spec { self.cfg.spec_max_k + 1 } else { 1 };
        self.make_dp_decode_space(extra_tokens);

        let dp_size = self.partitions.len();
        let mut batches: Vec<CompiledDpBatch> = (0..dp_size)
            .map(|d| CompiledDpBatch {
                dp_rank: d as u32,
                ..CompiledDpBatch::default()
            })
            .collect();
        let mut active_dp_mask = 0u32;
        let mut expected_outputs = 0usize;

        let mut seq_ids: Vec<(usize, i32, u64)> = self
            .active
            .iter()
            .filter_map(|(&id, s)| (!s.is_prefilling()).then_some((s.dp_rank, s.req_slot, id)))
            .collect();
        seq_ids.sort_unstable();

        for (dp, _, seq_id) in seq_ids {
            let Some(kv_len) = self.active.get(&seq_id).map(|s| s.kv_len) else {
                continue;
            };
            let mut tmp_slots = Vec::new();
            if self.partitions[dp]
                .kv_pool
                .ensure_slots_into(seq_id, kv_len, extra_tokens, &mut tmp_slots)
                .is_err()
            {
                continue;
            }
            self.drain_evicted_dp(dp);
            let Some(seq) = self.active.get(&seq_id) else {
                continue;
            };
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
}

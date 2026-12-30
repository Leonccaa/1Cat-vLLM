// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Lockstep DPxEP request admission, 3-lane coalescing, and 128K+ long-context DP balancing.

use std::collections::HashSet;
use std::time::Duration;

use onecat_kv::DpRoutingDecision;
use onecat_ops::CompiledKvTransfer;

use crate::request::{FinishReason, TokenOutput};

use super::detokenizer::SeqDetokState;
use super::dp_coordinator::{DpActiveSeq, DpLockstepScheduler, WaitingDpItem};
use super::dp_policy::{
    PrefillLane, WaitingOrderKey, can_admit_onto_dp_prefill_wave, classify_prefill_lane,
    coalesce_window, cold_coalesce_window, min_decode_quantum_for, rank_waiting_candidates,
    sibling_prefix_fingerprint, vision_salted_prefix_tokens, warm_batch_count_threshold,
    warm_batch_token_threshold,
};

impl DpLockstepScheduler {
    pub(super) fn should_defer_admit_for_coalesce(&self, active_decoders: usize) -> bool {
        if self.waiting.is_empty() || active_decoders == 0 {
            return false;
        }
        let quantum = min_decode_quantum_for(active_decoders);
        let dp_size = self.partitions.len().max(1);
        let bs = self.cfg.block_size.max(1);
        let mut warm_cnt = 0usize;
        let mut warm_uncached = 0usize;
        let mut oldest_warm_wait = Duration::ZERO;
        let mut oldest_cold_wait = Duration::ZERO;
        let mut cold_cnt = 0usize;
        for item in &self.waiting {
            let age = item.enqueued_at.elapsed();
            if item.is_preempted() {
                // Preempted sequences resume as soon as the minimum decode quantum completes.
                return self.decode_quantum_steps < quantum;
            }
            let salted =
                vision_salted_prefix_tokens(&item.req.prompt_tokens, &item.req.vision_images, bs);
            let (matched, _) = self.prefix_dir.estimate_best_match(&salted, 0);
            let uncached = item.req.prompt_tokens.len().saturating_sub(matched);
            if classify_prefill_lane(uncached) != PrefillLane::ColdHeavy {
                warm_cnt += 1;
                warm_uncached = warm_uncached.saturating_add(uncached);
                oldest_warm_wait = oldest_warm_wait.max(age);
            } else {
                cold_cnt += 1;
                oldest_cold_wait = oldest_cold_wait.max(age);
            }
        }
        if warm_cnt > 0 {
            let slo_due = oldest_warm_wait >= coalesce_window(active_decoders);
            let cnt_thresh = warm_batch_count_threshold(active_decoders);
            let tok_thresh = warm_batch_token_threshold(active_decoders);
            let batch_full =
                warm_cnt >= cnt_thresh || (warm_cnt >= dp_size && warm_uncached >= tok_thresh);
            return !slo_due && (self.decode_quantum_steps < quantum || !batch_full);
        }
        let cold_due = oldest_cold_wait >= cold_coalesce_window(active_decoders);
        let cold_pair_ready = cold_cnt >= dp_size;
        !cold_due && (self.decode_quantum_steps < quantum || !cold_pair_ready)
    }

    pub(super) fn admit_waiting(&mut self) -> Vec<CompiledKvTransfer> {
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
        let mut dp_long_cnt = vec![0usize; dp_size];
        let mut dp_kv_sum = vec![0usize; dp_size];
        const LONG_CTX_THRESH: usize = 131_072;
        let mut active_sibling_fps: HashSet<u64> = HashSet::new();
        for s in self.active.values() {
            if s.dp_rank >= dp_size {
                continue;
            }
            let eff_len = s.req.prompt_tokens.len().max(s.kv_len);
            dp_kv_sum[s.dp_rank] = dp_kv_sum[s.dp_rank].saturating_add(eff_len);
            if eff_len >= LONG_CTX_THRESH {
                dp_long_cnt[s.dp_rank] += 1;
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
            // For cold prompts (no prefix hit), balance by prefill token backlog before active slot
            // count so heterogeneous cold bursts pack evenly across DPs instead of skewing one DP.
            if decision.matched_blocks() == 0 {
                let is_long_req = item_ref.req.prompt_tokens.len() >= LONG_CTX_THRESH;
                if let Some(best_dp) = (0..dp_size)
                    .filter(|&d| loads[d] < self.cfg.max_slots_per_dp)
                    .min_by_key(|&d| {
                        if is_long_req {
                            (dp_long_cnt[d], dp_prefill_rem[d], loads[d])
                        } else {
                            (dp_prefill_rem[d], loads[d], dp_kv_sum[d])
                        }
                    })
                {
                    target_dp = best_dp;
                    decision = DpRoutingDecision::DirectAdmit {
                        dp_rank: best_dp,
                        matched_blocks: 0,
                    };
                }
            }
            let prompt_blocks = item_ref.req.prompt_tokens.len().div_ceil(bs).max(1);
            let uncached_blocks = key.uncached_tokens.div_ceil(bs).max(1);
            let needed_blocks = uncached_blocks.min(max_pool_blocks);
            let reserve = self.dp_decode_reserve(target_dp, active_decoders_per_dp[target_dp]);
            let heavy_thresh = (chunk_per_dp / 2).max(4_096);
            let active_heavy_dps = dp_prefill_rem
                .iter()
                .filter(|&&r| r >= heavy_thresh)
                .count();
            let solo_heavy_burst = dp_size > 1
                && active_heavy_dps == 1
                && dp_prefill_cnt.iter().filter(|&&c| c > 0).count() == 1
                && self.consec_prefill_steps
                    < self.cfg.sota.max_consec_prefill_with_decoders.max(1);
            let blocked_by_solo_cp =
                !is_preempted && solo_heavy_burst && key.uncached_tokens < heavy_thresh;
            if blocked_by_solo_cp {
                continue;
            }
            let wave_ok = is_preempted
                || (can_admit_onto_dp_prefill_wave(
                    dp_prefill_rem[target_dp],
                    dp_prefill_cnt[target_dp],
                    key.uncached_tokens,
                    chunk_per_dp,
                ));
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
                let eff_len = admitted.req.prompt_tokens.len().max(admitted.kv_len);
                dp_kv_sum[target_dp] = dp_kv_sum[target_dp].saturating_add(eff_len);
                if eff_len >= LONG_CTX_THRESH {
                    dp_long_cnt[target_dp] += 1;
                }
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
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-Prefill, Pure Jump-Forward & Pure-Decode Step Batch Construction.

use std::sync::Arc;

use onecat_models::{StepInput, VisionStepInput};

use crate::request::SamplingParams;

use super::pd_handoff::{ForcedSingleTokenMask, take_pd_decode_engram_seed};
use super::{
    ContinuousScheduler, ScheduledSeqMeta, ScheduledStep, pack_block_tables, vision_prefix,
};

impl ContinuousScheduler {
    pub(super) fn build_prefill_step(&mut self, budget: usize) -> Option<ScheduledStep> {
        let mut next_tokens = Vec::new();
        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut seq_lens = Vec::new();
        let mut query_start_loc = vec![0i32];
        let mut state_slots = Vec::new();
        let mut reset_state_slots = Vec::new();
        let mut logit_token_indices = Vec::new();
        let mut mtp_shifted_tokens = Vec::new();
        let mut mtp_seq_slots = Vec::new();
        let mut mtp_produces_output = Vec::new();
        let mut engram_prefix_seeds = Vec::new();
        let mut has_engram_seed = false;
        let mut vision_inputs: Vec<VisionStepInput> = Vec::new();
        let mut mrope_positions: Vec<[i32; 3]> = Vec::new();
        let mut has_mrope = false;
        let mut restore_gdn_copies = Vec::new();
        let mut save_gdn_copies = Vec::new();
        let mut split_saves = Vec::new();
        let mut pinned_restore_hashes = Vec::new();
        let mut pending_gdn_saves = Vec::new();
        let mut deferred_tail_saves = Vec::new();
        let mut ngram_prefix_seeds = Vec::new();
        let mut seqs = Vec::new();
        let mut block_tables_tmp: Vec<Vec<i32>> = Vec::new();

        let mut remaining_budget = budget;
        let mut max_q_len = 0i32;
        let mut max_kv_len = 0i32;
        let mut max_blocks = 1usize;
        let use_mtp = self.mtp_steps > 0;
        let (tail_reserve, hold_tails) = self.pp_prefill_tail_reserve(budget);
        if hold_tails {
            let any_parked = self.running.iter().any(|s| {
                s.is_prefilling()
                    && s.req.prompt_tokens.len().saturating_sub(s.prompt_processed) <= tail_reserve
            });
            if any_parked {
                self.policy.note_pp_tail_hold();
            }
        } else {
            self.policy.clear_pp_tail_hold();
        }

        // Single stage keeps admission order only while every prompt left fits in the budget.
        // Past that, FIFO let one long cold prompt take every chunk while short and cached prompts
        // waited behind it, so the step goes by Aging-SRPT as in PP mode. FCFS keeps FIFO.
        let prefill_left: usize = self
            .running
            .iter()
            .filter(|s| s.is_prefilling())
            .map(|s| s.req.prompt_tokens.len().saturating_sub(s.prompt_processed))
            .sum();
        let prefill_order = super::policy::order_prefill_indices(
            &self.running,
            std::time::Instant::now(),
            hold_tails
                || (self.policy.pp_stages() <= 1 && prefill_left <= remaining_budget)
                || self.policy.schedule_policy() == super::SchedulePolicy::Fcfs,
        );
        for idx in prefill_order {
            if !self.running[idx].is_prefilling() || remaining_budget == 0 {
                continue;
            }
            let seq_id = self.running[idx].req.id;
            let start = self.running[idx].prompt_processed;
            let prompt_len = self.running[idx].req.prompt_tokens.len();
            let left = prompt_len - start;
            let eff_left = if hold_tails {
                left.saturating_sub(tail_reserve)
            } else {
                left
            };
            if eff_left == 0 {
                continue;
            }
            let (chunk, passed) = self.choose_prefill_chunk(idx, eff_left, remaining_budget);
            if !self.can_ensure_kv(seq_id, start, chunk) {
                continue;
            }

            let slots = match self.ensure_kv_slots(seq_id, start, chunk) {
                Ok(s) => s,
                Err(_) => continue,
            };

            let end = start + chunk;
            let produces_output = end == prompt_len;
            let raw_prefix = self
                .detok_states
                .get(&seq_id)
                .map_or("", |d| d.decoded_text.as_str());
            let mask_active = produces_output
                && self.running[idx]
                    .req
                    .token_mask
                    .as_ref()
                    .is_some_and(|m| !m.is_unconstrained_for_next(raw_prefix, 1));
            let generated_prefix =
                if mask_active && let Some(mask) = &self.running[idx].req.token_mask {
                    self.detok_states
                        .get(&seq_id)
                        .map(|d| d.mask_prefix(mask.as_ref()).to_owned())
                        .unwrap_or_default()
                } else {
                    String::new()
                };
            let mut restore_pin = None;
            {
                let seq = &mut self.running[idx];
                let seq_step_base = token_ids.len();
                if !has_mrope && seq.req.mrope_positions.is_some() {
                    has_mrope = true;
                    mrope_positions = positions[..seq_step_base]
                        .iter()
                        .map(|&p| [p, p, p])
                        .collect();
                }
                vision_prefix::collect_chunk_vision_inputs(
                    &seq.req.vision_images,
                    start,
                    end,
                    seq_step_base,
                    &mut vision_inputs,
                );
                let chunk_mrope = if has_mrope {
                    vision_prefix::slice_chunk_mrope_positions(
                        seq.req.mrope_positions.as_deref(),
                        start,
                        end,
                    )
                } else {
                    None
                };
                for (tok_off, &tok) in seq.req.prompt_tokens[start..end].iter().enumerate() {
                    let pos_idx = start + tok_off;
                    let pos_i32 = pos_idx as i32;
                    token_ids.push(tok);
                    positions.push(pos_i32);
                    if has_mrope {
                        let coord = chunk_mrope
                            .as_ref()
                            .and_then(|mp| mp.get(tok_off).copied())
                            .unwrap_or([pos_i32, pos_i32, pos_i32]);
                        mrope_positions.push(coord);
                    }
                    if use_mtp {
                        let next_pos = pos_idx + 1;
                        if next_pos < prompt_len {
                            mtp_shifted_tokens.push(seq.req.prompt_tokens[next_pos]);
                        } else {
                            // Final prompt token: patched with sampled t_L inside mtp_prefill_sync!
                            mtp_shifted_tokens.push(0);
                        }
                    }
                }
                if seqs.is_empty() {
                    let next_end = prompt_len.min(end + budget);
                    next_tokens.extend_from_slice(&seq.req.prompt_tokens[end..next_end]);
                }
                seq.kv_len = end;
                slot_mapping.extend_from_slice(&slots);

                let total_kv = end as i32;
                seq_lens.push(total_kv);
                query_start_loc.push(token_ids.len() as i32);
                logit_token_indices.push((token_ids.len() - 1) as i32);
                state_slots.push(seq.gdn_slot);
                if let Some((src_prefix_slot, pin_hash)) = seq.pending_gdn_restore.take() {
                    restore_gdn_copies.push((src_prefix_slot, seq.gdn_slot));
                    restore_pin = Some(pin_hash);
                    seq.needs_gdn_reset = false;
                } else if seq.needs_gdn_reset {
                    reset_state_slots.push(seq.gdn_slot);
                    seq.needs_gdn_reset = false;
                }
                if use_mtp {
                    mtp_seq_slots.push(seq.mtp_slot);
                    mtp_produces_output.push(produces_output && seq.mtp_slot >= 0);
                    if seq.needs_ngram_prefix_seed {
                        seq.needs_ngram_prefix_seed = false;
                        if seq.mtp_slot >= 0 && start > 0 {
                            let seed_start = start.saturating_sub(super::NGRAM_PREFIX_SEED_WINDOW);
                            ngram_prefix_seeds.push((
                                seq.mtp_slot,
                                seq.req.prompt_tokens[seed_start..start].to_vec(),
                            ));
                        }
                    }
                }

                max_q_len = max_q_len.max(chunk as i32);
                max_kv_len = max_kv_len.max(total_kv);
                remaining_budget -= chunk;

                let mut seed3 = [-1i32; 3];
                if start > 0 {
                    has_engram_seed = true;
                    for lag in 1..=3usize {
                        if start >= lag {
                            seed3[3 - lag] = seq.req.prompt_tokens[start - lag];
                        }
                    }
                }
                engram_prefix_seeds.push(seed3);
                let token_mask = if mask_active {
                    seq.req.token_mask.clone()
                } else {
                    None
                };
                seqs.push(ScheduledSeqMeta {
                    seq_id,
                    seed: crate::engine::sampler::derive_seq_seed(
                        seq.req.sampling.seed,
                        seq.generated_tokens.len() as u64,
                    ),
                    lora_slot: seq.req.lora_adapter.as_ref().map_or(-1, |a| a.slot_id()),
                    chunk_tokens: chunk,
                    produces_output,
                    sampling: seq.req.sampling.clone(),
                    token_mask,
                    generated_prefix,
                    jump_forward_tokens: Vec::new(),
                    cancel: seq.req.cancel.clone(),
                    needs_penalty_seed: false,
                });
            }

            if self.tail_snapshots {
                self.plan_prompt_tail_saves(
                    idx,
                    start,
                    end,
                    &mut pending_gdn_saves,
                    &mut deferred_tail_saves,
                );
            } else {
                self.plan_split_saves(
                    idx,
                    start,
                    token_ids.len() - (end - start),
                    &passed,
                    &mut restore_pin,
                    &mut split_saves,
                    &mut pending_gdn_saves,
                );
                self.maybe_plan_gdn_save(
                    idx,
                    end,
                    &mut restore_pin,
                    &mut save_gdn_copies,
                    &mut pending_gdn_saves,
                );
            }
            pinned_restore_hashes.extend(restore_pin);
            let bt = self.kv_pool.block_table(seq_id).unwrap_or(&[]).to_vec();
            max_blocks = max_blocks.max(bt.len());
            block_tables_tmp.push(bt);
        }

        if seqs.is_empty() {
            return None;
        }

        // Intermediate prefill chunks emit no token; skip LM head, sampling, and mid-chunk sync.
        if seqs.iter().all(|s| !s.produces_output) {
            logit_token_indices.clear();
        }

        let num_seqs = seqs.len();
        let block_table = pack_block_tables(&block_tables_tmp, max_blocks);
        let penalty_csr = self.build_penalty_csr_for_seqs(&seqs);
        self.make_state_room_ahead();
        let hicache_evict_ops = self.kv_pool.take_evict_ops();
        let hicache_prefetch_ops = std::mem::take(&mut self.pending_hicache_prefetch);
        let (state_l2_demote_ops, state_l2_promote_ops) = self.take_state_l2_ops();

        Some(ScheduledStep {
            next_tokens,
            input: StepInput {
                lora_adapter_ids: super::adapter_ids(&seqs),
                num_tokens: token_ids.len() as i32,
                num_seqs: num_seqs as i32,
                token_ids,
                positions,
                slot_mapping,
                block_table,
                max_blocks_per_seq: max_blocks as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots,
                logit_token_indices,
                max_q_len,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens,
                mtp_seq_slots,
                mtp_produces_output,
                engram_prefix_seeds: if has_engram_seed {
                    engram_prefix_seeds
                } else {
                    Vec::new()
                },
                vision_inputs,
                mrope_positions: if has_mrope {
                    Some(mrope_positions)
                } else {
                    None
                },
                rope_pos_deltas: Vec::new(),
            },
            seqs,
            penalty_csr,
            restore_gdn_copies,
            save_gdn_copies,
            split_saves,
            released_gdn_slots: self.take_released_gdn_slots(),
            tail_saves: self.take_tail_saves(),
            hicache_evict_ops,
            hicache_prefetch_ops,
            state_l2_demote_ops,
            state_l2_promote_ops,
            pinned_restore_hashes,
            pending_gdn_saves,
            deferred_tail_saves,
            ngram_prefix_seeds,
        })
    }

    /// Queries grammar-constrained decode sequences for deterministic Jump-Forward spans
    /// (`forced_tokens.len() >= 2`) and batches them into a single pure multi-token forward pass
    /// (`is_pure_decode = false`), updating KV/GDN/MTP state in 1 pass instead of `L` decode steps.
    pub(super) fn build_jump_forward_step(&mut self) -> Option<ScheduledStep> {
        if !self.allow_jump_forward {
            return None;
        }
        let mut candidates: Vec<(usize, Vec<i32>)> = Vec::new();
        let mut remaining_budget = self.prefill_chunk;

        for idx in 0..self.running.len() {
            if remaining_budget < 2 {
                break;
            }
            let seq = &self.running[idx];
            if seq.is_prefilling() || seq.req.sampling.logprobs || seq.req.sampling.top_logprobs > 0
            {
                continue;
            }
            let Some(ref mask) = seq.req.token_mask else {
                continue;
            };
            let rem_gen = seq
                .req
                .sampling
                .max_tokens
                .saturating_sub(seq.generated_tokens.len());
            let rem_ctx = self.max_context.saturating_sub(seq.all_tokens.len());
            let cap = rem_gen.min(rem_ctx).min(remaining_budget);
            if cap < 2 {
                continue;
            }
            let decoded_prefix = self
                .detok_states
                .get(&seq.req.id)
                .map(|d| d.mask_prefix(mask.as_ref()))
                .unwrap_or("");
            let raw = mask.forced_tokens(decoded_prefix, self.vocab_size);
            if raw.len() < 2 {
                continue;
            }
            let mut forced = Vec::with_capacity(raw.len().min(cap));
            for tok in raw.into_iter().take(cap) {
                if tok < 0 || (tok as usize) >= self.vocab_size {
                    break;
                }
                let is_stop = (!seq.req.sampling.ignore_eos && self.eos_token_ids.contains(&tok))
                    || seq.req.sampling.stop_token_ids.contains(&tok);
                forced.push(tok);
                if is_stop {
                    break;
                }
            }
            if forced.len() >= 2 && self.can_ensure_kv(seq.req.id, seq.kv_len, forced.len()) {
                remaining_budget -= forced.len();
                candidates.push((idx, forced));
            }
        }

        if candidates.is_empty() {
            return None;
        }

        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut seq_lens = Vec::new();
        let mut query_start_loc = vec![0i32];
        let mut state_slots = Vec::new();
        let mut logit_token_indices = Vec::new();
        let mut mtp_shifted_tokens = Vec::new();
        let mut mtp_seq_slots = Vec::new();
        let mut mtp_produces_output = Vec::new();
        let mut engram_prefix_seeds = Vec::new();
        let mut has_engram_seed = false;
        let mut rope_pos_deltas = Vec::with_capacity(candidates.len());
        let mut has_rope_delta = false;
        let mut seqs = Vec::with_capacity(candidates.len());
        let mut block_tables_tmp: Vec<Vec<i32>> = Vec::with_capacity(candidates.len());

        let mut max_q_len = 0i32;
        let mut max_kv_len = 0i32;
        let mut max_blocks = 1usize;
        let use_mtp = self.mtp_steps > 0;

        for (idx, forced) in candidates {
            let seq_id = self.running[idx].req.id;
            let start_pos = self.running[idx].kv_len;
            let chunk = forced.len();
            let slots = match self.ensure_kv_slots(seq_id, start_pos, chunk) {
                Ok(s) => s,
                Err(_) => continue,
            };
            {
                let seq = &mut self.running[idx];
                let last_tok = *seq
                    .generated_tokens
                    .last()
                    .unwrap_or(seq.req.prompt_tokens.last().unwrap_or(&0));
                let forced_last = forced[chunk - 1];

                let delta = seq.req.mrope_position_delta;
                let pos_bias = if self.uses_physical_kv_positions {
                    if delta != 0 {
                        has_rope_delta = true;
                    }
                    rope_pos_deltas.push(delta);
                    0
                } else {
                    delta
                };

                // Feed [last_tok, forced[0], ..., forced[L-2]] in 1 batched forward pass;
                // ForcedSingleTokenMask(forced[L-1]) locks the final logit to forced[L-1].
                token_ids.push(last_tok);
                positions.push(((start_pos as i32) + pos_bias).max(0));
                for (off, &ftok) in forced[..chunk - 1].iter().enumerate() {
                    token_ids.push(ftok);
                    positions.push((((start_pos + 1 + off) as i32) + pos_bias).max(0));
                }
                if use_mtp {
                    mtp_shifted_tokens.extend_from_slice(&forced[..chunk - 1]);
                    mtp_shifted_tokens.push(0);
                    let jf_mtp_active = seq.mtp_ready && seq.mtp_slot >= 0;
                    mtp_seq_slots.push(if jf_mtp_active { seq.mtp_slot } else { -1 });
                    mtp_produces_output.push(jf_mtp_active);
                }

                let end_pos = start_pos + chunk;
                seq.kv_len = end_pos;
                slot_mapping.extend_from_slice(&slots);
                let total_kv = end_pos as i32;
                seq_lens.push(total_kv);
                query_start_loc.push(token_ids.len() as i32);
                logit_token_indices.push((token_ids.len() - 1) as i32);
                state_slots.push(seq.gdn_slot);
                max_q_len = max_q_len.max(chunk as i32);
                max_kv_len = max_kv_len.max(total_kv);

                let mut seed3 = [-1i32; 3];
                if start_pos > 0 {
                    has_engram_seed = true;
                    for lag in 1..=3usize {
                        if let Some(p) = start_pos.checked_sub(lag)
                            && let Some(&prev_tok) = seq.all_tokens.get(p)
                        {
                            seed3[3 - lag] = prev_tok;
                        }
                    }
                }
                engram_prefix_seeds.push(seed3);

                let jf_sampling = SamplingParams {
                    temperature: 0.0,
                    max_tokens: seq.req.sampling.max_tokens,
                    stop_token_ids: seq.req.sampling.stop_token_ids.clone(),
                    stop_strings: seq.req.sampling.stop_strings.clone(),
                    seed: seq.req.sampling.seed,
                    logprobs: seq.req.sampling.logprobs,
                    top_logprobs: seq.req.sampling.top_logprobs,
                    ..SamplingParams::default()
                };
                seqs.push(ScheduledSeqMeta {
                    seq_id,
                    seed: crate::engine::sampler::derive_seq_seed(
                        seq.req.sampling.seed,
                        seq.generated_tokens.len() as u64,
                    ),
                    lora_slot: seq.req.lora_adapter.as_ref().map_or(-1, |a| a.slot_id()),
                    chunk_tokens: chunk,
                    produces_output: true,
                    sampling: jf_sampling,
                    token_mask: Some(Arc::new(ForcedSingleTokenMask(forced_last))),
                    generated_prefix: String::new(),
                    jump_forward_tokens: forced,
                    cancel: seq.req.cancel.clone(),
                    needs_penalty_seed: false,
                });
            }

            let bt = self.kv_pool.block_table(seq_id).unwrap_or(&[]).to_vec();
            max_blocks = max_blocks.max(bt.len());
            block_tables_tmp.push(bt);
        }

        if seqs.is_empty() {
            return None;
        }

        let num_seqs = seqs.len();
        let block_table = pack_block_tables(&block_tables_tmp, max_blocks);
        self.make_state_room_ahead();
        let hicache_evict_ops = self.kv_pool.take_evict_ops();
        let hicache_prefetch_ops = std::mem::take(&mut self.pending_hicache_prefetch);
        let (state_l2_demote_ops, state_l2_promote_ops) = self.take_state_l2_ops();
        Some(ScheduledStep {
            next_tokens: Vec::new(),
            input: StepInput {
                lora_adapter_ids: super::adapter_ids(&seqs),
                num_tokens: token_ids.len() as i32,
                num_seqs: num_seqs as i32,
                token_ids,
                positions,
                slot_mapping,
                block_table,
                max_blocks_per_seq: max_blocks as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: Vec::new(),
                logit_token_indices,
                max_q_len,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens,
                mtp_seq_slots,
                mtp_produces_output,
                engram_prefix_seeds: if has_engram_seed {
                    engram_prefix_seeds
                } else {
                    Vec::new()
                },
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: if has_rope_delta {
                    rope_pos_deltas
                } else {
                    Vec::new()
                },
            },
            seqs,
            penalty_csr: None,
            restore_gdn_copies: Vec::new(),
            save_gdn_copies: Vec::new(),
            split_saves: Vec::new(),
            released_gdn_slots: self.take_released_gdn_slots(),
            tail_saves: self.take_tail_saves(),
            hicache_evict_ops,
            hicache_prefetch_ops,
            state_l2_demote_ops,
            state_l2_promote_ops,
            pinned_restore_hashes: Vec::new(),
            pending_gdn_saves: Vec::new(),
            deferred_tail_saves: Vec::new(),
            ngram_prefix_seeds: Vec::new(),
        })
    }

    pub(super) fn build_decode_step(&mut self, rows: &[usize]) -> Option<ScheduledStep> {
        let num_seqs = rows.len();
        let mut token_ids = Vec::with_capacity(num_seqs);
        let mut positions = Vec::with_capacity(num_seqs);
        let mut slot_mapping = Vec::with_capacity(num_seqs);
        let mut seq_lens = Vec::with_capacity(num_seqs);
        let mut query_start_loc = Vec::with_capacity(num_seqs + 1);
        let mut state_slots = Vec::with_capacity(num_seqs);
        let mut logit_token_indices = Vec::with_capacity(num_seqs);
        let mut engram_prefix_seeds = Vec::with_capacity(num_seqs);
        let mut has_engram_seed = false;
        let mut rope_pos_deltas = Vec::with_capacity(num_seqs);
        let mut has_rope_delta = false;
        let mut save_gdn_copies = Vec::new();
        let mut seqs = Vec::with_capacity(num_seqs);

        query_start_loc.push(0);
        let mut max_kv_len = 0i32;
        let mut max_blocks = 1usize;

        for &idx in rows {
            let seq_id = self.running[idx].req.id;
            let pos = self.running[idx].kv_len;
            let slots = match self.ensure_kv_slots(seq_id, pos, 1) {
                Ok(s) => s,
                Err(_) => continue,
            };
            // PP DSpark5 speculatively verifies up to 6+ positions per decode dispatch on stage
            // workers; require unconstrained headroom across those positions when PP > 1.
            let decode_mask_positions = if self.policy.pp_stages() > 1 { 8 } else { 1 };
            let raw_prefix = self
                .detok_states
                .get(&seq_id)
                .map_or("", |d| d.decoded_text.as_str());
            let mask_active =
                self.running[idx].req.token_mask.as_ref().is_some_and(|m| {
                    !m.is_unconstrained_for_next(raw_prefix, decode_mask_positions)
                });
            let generated_prefix =
                if mask_active && let Some(mask) = &self.running[idx].req.token_mask {
                    self.detok_states
                        .get(&seq_id)
                        .map(|d| d.mask_prefix(mask.as_ref()).to_owned())
                        .unwrap_or_default()
                } else {
                    String::new()
                };
            {
                let seq = &mut self.running[idx];
                seq.kv_len = pos + 1;
                // Standard 1-token decode advances target KV without updating MTP KV.
                seq.mtp_ready = false;

                let last_tok = *seq
                    .generated_tokens
                    .last()
                    .unwrap_or(seq.req.prompt_tokens.last().unwrap_or(&0));
                let total_kv = seq.kv_len as i32;

                let delta = seq.req.mrope_position_delta;
                let rope_pos = if self.uses_physical_kv_positions {
                    if delta != 0 {
                        has_rope_delta = true;
                    }
                    rope_pos_deltas.push(delta);
                    pos as i32
                } else {
                    ((pos as i32) + delta).max(0)
                };

                token_ids.push(last_tok);
                positions.push(rope_pos);
                slot_mapping.push(slots[0]);
                seq_lens.push(total_kv);
                query_start_loc.push((seqs.len() + 1) as i32);
                logit_token_indices.push(seqs.len() as i32);
                state_slots.push(seq.gdn_slot);
                max_kv_len = max_kv_len.max(total_kv);

                let (seed3, seed_active) = take_pd_decode_engram_seed(seq, pos);
                has_engram_seed |= seed_active;
                engram_prefix_seeds.push(seed3);
                let needs_penalty_seed = seq.needs_penalty_seed;
                seq.needs_penalty_seed = false;

                seqs.push(ScheduledSeqMeta {
                    seq_id,
                    seed: crate::engine::sampler::derive_seq_seed(
                        seq.req.sampling.seed,
                        seq.generated_tokens.len() as u64,
                    ),
                    lora_slot: seq.req.lora_adapter.as_ref().map_or(-1, |a| a.slot_id()),
                    chunk_tokens: 1,
                    produces_output: true,
                    sampling: seq.req.sampling.clone(),
                    token_mask: if mask_active {
                        seq.req.token_mask.clone()
                    } else {
                        None
                    },
                    generated_prefix,
                    jump_forward_tokens: Vec::new(),
                    cancel: seq.req.cancel.clone(),
                    needs_penalty_seed,
                });
            }

            let new_kv_len = pos + 1;
            self.plan_decode_step_frontier_save(idx, new_kv_len, &mut save_gdn_copies);

            if let Some(bt) = self.kv_pool.block_table(seq_id) {
                max_blocks = max_blocks.max(bt.len());
            }
        }

        if seqs.is_empty() {
            return None;
        }

        let actual_seqs = seqs.len();
        let mut block_table = vec![-1i32; actual_seqs * max_blocks];
        for (row, meta) in seqs.iter().enumerate() {
            if let Some(bt) = self.kv_pool.block_table(meta.seq_id) {
                block_table[row * max_blocks..row * max_blocks + bt.len()].copy_from_slice(bt);
            }
        }
        let penalty_csr = self.build_penalty_csr_for_seqs(&seqs);
        self.make_state_room_ahead();
        let hicache_evict_ops = self.kv_pool.take_evict_ops();
        let hicache_prefetch_ops = std::mem::take(&mut self.pending_hicache_prefetch);
        let (state_l2_demote_ops, state_l2_promote_ops) = self.take_state_l2_ops();

        Some(ScheduledStep {
            next_tokens: Vec::new(),
            input: StepInput {
                lora_adapter_ids: super::adapter_ids(&seqs),
                num_tokens: actual_seqs as i32,
                num_seqs: actual_seqs as i32,
                token_ids,
                positions,
                slot_mapping,
                block_table,
                max_blocks_per_seq: max_blocks as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: Vec::new(),
                logit_token_indices,
                max_q_len: 1,
                max_kv_len,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: if has_engram_seed {
                    engram_prefix_seeds
                } else {
                    Vec::new()
                },
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: if has_rope_delta {
                    rope_pos_deltas
                } else {
                    Vec::new()
                },
            },
            seqs,
            penalty_csr,
            restore_gdn_copies: Vec::new(),
            save_gdn_copies,
            split_saves: Vec::new(),
            released_gdn_slots: self.take_released_gdn_slots(),
            tail_saves: self.take_tail_saves(),
            hicache_evict_ops,
            hicache_prefetch_ops,
            state_l2_demote_ops,
            state_l2_promote_ops,
            pinned_restore_hashes: Vec::new(),
            pending_gdn_saves: Vec::new(),
            deferred_tail_saves: Vec::new(),
            ngram_prefix_seeds: Vec::new(),
        })
    }
}

#[cfg(test)]
#[path = "batch_logit_tests.rs"]
mod logit_tests;

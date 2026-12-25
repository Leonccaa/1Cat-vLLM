// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rolling decode-frontier prefix checkpoints for recurrent hybrid architectures
//! (Mistral 5 GDP, Qwen3.5 Dense GDN, DeepSeek-V4.1 C2+ring, Inkling-2 SConv+SWA, Qwen4 MoE).
//!
//! Unlike pure sliding-window families (`tail_snapshot.rs`), recurrent states cannot be rewound
//! after unaligned trailing tokens. Each decoding sequence therefore maintains at most ONE
//! private rolling prefix snapshot slot updated at exact `block_size`-aligned decode boundaries
//! (`save_gdn_copies` on standard 1-token decode; `pending_tail_saves` from `out_state_slots[t_b]`
//! on speculative MTP/DFlash2 rounds). When the sequence finishes normally, its latest frontier
//! snapshot and KV blocks are committed to `HybridPrefixCache` + `UnifiedRadixCache` and paired
//! with the prompt-end checkpoint via `pair_turn_checkpoints` so Turn `N+1` hits either frontier
//! (echoed reasoning/text OR stripped reasoning) while automatically superseding the unused twin.

use onecat_kv::{CheckpointTier, HybridStateKind};

use super::{ActiveSequence, ContinuousScheduler};

/// Rolling per-sequence decode-frontier checkpoint state held privately while decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DecodeCheckpointState {
    /// Dedicated prefix snapshot slot borrowed from `HybridPrefixCache` (not yet registered in
    /// `HybridPrefixCache::entries` until the sequence finishes normally).
    pub(super) prefix_slot: i32,
    /// Block-aligned token count (`> prompt_tokens.len()` and multiple of `block_size`) captured
    /// in `prefix_slot`.
    pub(super) token_count: usize,
    /// True while a queued `(src_active, prefix_slot, token_count)` copy in `pending_tail_saves`
    /// has not yet executed on GPU.
    pub(super) copy_pending: bool,
}

impl ContinuousScheduler {
    /// Enables rolling decode-frontier checkpoints for self-contained recurrent hybrid families.
    pub fn with_decode_frontier_checkpoints(mut self, on: bool) -> Self {
        self.decode_frontier_checkpoints = on
            && self.allow_prefix_reuse
            && self.hybrid_cache.is_some()
            && !self.tail_snapshots
            && !self.mtp_prefix_next
            && self.policy.pp_stages() <= 1;
        self
    }

    /// Whether rolling recurrent decode-frontier checkpointing is active on this scheduler.
    #[inline]
    pub fn decode_frontier_checkpoints_enabled(&self) -> bool {
        self.decode_frontier_checkpoints
            && self.allow_prefix_reuse
            && !self.disable_local_prefill_prefix_reuse
            && self.hybrid_cache.is_some()
            && !self.tail_snapshots
            && !self.mtp_prefix_next
            && self.policy.pp_stages() <= 1
    }

    fn alloc_or_reuse_decode_prefix_slot(&mut self, seq_idx: usize) -> Option<i32> {
        if let Some(dc) = self.running[seq_idx].decode_checkpoint {
            return Some(dc.prefix_slot);
        }
        let cap = self.hybrid_cache.as_ref()?.gdn_slot_capacity();
        if cap < 4 {
            return None;
        }
        let active_rolling = self
            .running
            .iter()
            .filter(|s| s.decode_checkpoint.is_some())
            .count();
        if active_rolling.saturating_mul(2) >= cap {
            return None;
        }
        let slot = self
            .hybrid_cache
            .as_mut()?
            .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)?;
        self.sync_state_unit_evictions(true);
        Some(slot)
    }

    /// Plans an inline post-forward `save_gdn_copies` snapshot during standard 1-token decode
    /// (`build_decode_step`) whenever `new_kv_len` lands on a `block_size` boundary past the prompt.
    pub(super) fn plan_decode_step_frontier_save(
        &mut self,
        seq_idx: usize,
        new_kv_len: usize,
        save_gdn_copies: &mut Vec<(i32, i32)>,
    ) {
        if !self.decode_frontier_checkpoints_enabled() {
            return;
        }
        let bs = self.kv_pool.block_size();
        if bs == 0 || !new_kv_len.is_multiple_of(bs) {
            return;
        }
        let seq = &self.running[seq_idx];
        if seq.gdn_slot < 0
            || new_kv_len < seq.req.prompt_tokens.len().saturating_add(bs)
            || seq
                .decode_checkpoint
                .is_some_and(|dc| new_kv_len <= dc.token_count)
        {
            return;
        }
        let src_slot = seq.gdn_slot;
        let Some(prefix_slot) = self.alloc_or_reuse_decode_prefix_slot(seq_idx) else {
            return;
        };
        // Supersede any stale queued copy targeting the same rolling prefix slot.
        self.cancel_pending_decode_save_for_dst(prefix_slot);
        save_gdn_copies.push((src_slot, prefix_slot));
        // `save_gdn_copies` executes after `forward` on this same step, so by commit time
        // `prefix_slot` is already materialized on GPU (`copy_pending = false`).
        self.running[seq_idx].decode_checkpoint = Some(DecodeCheckpointState {
            prefix_slot,
            token_count: new_kv_len,
            copy_pending: false,
        });
    }

    /// Records a block-aligned decode-frontier snapshot crossed during an MTP/DFlash2 verify round
    /// (`old_kv_len < boundary <= new_kv_len`), queuing `(cand_slice[t_b], prefix_slot, boundary)`
    /// into `pending_tail_saves` so the very next GPU step copies it before slot reuse.
    ///
    /// Returns `Some(src_slot)` when `t_b != chosen_j` and `src_slot` has been held in
    /// `pending_decode_src_recycles` (caller MUST NOT push `src_slot` back into `free_gdn_slots`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_mtp_decode_frontier(
        &mut self,
        seq_idx: usize,
        old_kv_len: usize,
        new_kv_len: usize,
        cand_slice: &[i32],
        chosen_j: usize,
        finished: bool,
        allow_final_boundary: bool,
    ) -> Option<i32> {
        if !self.decode_frontier_checkpoints_enabled() {
            return None;
        }
        let bs = self.kv_pool.block_size();
        if bs == 0 {
            return None;
        }
        let boundary = (new_kv_len / bs) * bs;
        let prompt_len = self.running[seq_idx].req.prompt_tokens.len();
        if boundary <= old_kv_len || boundary < prompt_len.saturating_add(bs) {
            return None;
        }
        if let Some(dc) = self.running[seq_idx].decode_checkpoint {
            if boundary <= dc.token_count {
                return None;
            }
            // Under stochastic MTP finishing on this round, keep the already-synced prior frontier
            // (<= 1 block earlier) whose `execute_mtp_sync` already populated draft KV cleanly.
            if finished && !allow_final_boundary {
                return None;
            }
        }
        let t_b = boundary - old_kv_len - 1;
        let src_slot = *cand_slice.get(t_b)?;
        if src_slot < 0 {
            return None;
        }
        let hold_non_winner = t_b != chosen_j;
        if hold_non_winner {
            // Keep enough free active slots so holding `cand_slice[t_b]` for 1 step never starves
            // the next speculative round on tiny slot pools.
            let min_headroom = cand_slice.len().saturating_add(1);
            if self.free_gdn_slots.len() < min_headroom {
                return None;
            }
        }
        let prefix_slot = self.alloc_or_reuse_decode_prefix_slot(seq_idx)?;
        self.cancel_pending_decode_save_for_dst(prefix_slot);
        self.pending_tail_saves
            .push((src_slot, prefix_slot, boundary as i32));
        self.running[seq_idx].decode_checkpoint = Some(DecodeCheckpointState {
            prefix_slot,
            token_count: boundary,
            copy_pending: true,
        });
        if hold_non_winner {
            self.pending_decode_src_recycles
                .push((src_slot, prefix_slot, false));
            Some(src_slot)
        } else {
            None
        }
    }

    /// Commits a finished sequence's rolling decode-frontier checkpoint into `HybridPrefixCache`
    /// + `UnifiedRadixCache`, pairing it with the prompt-end checkpoint via `pair_turn_checkpoints`.
    ///
    /// Returns `true` when `seq.gdn_slot` is held in `pending_decode_src_recycles` until its
    /// queued `pending_tail_saves` copy runs (caller MUST defer `release_gdn_slot(seq.gdn_slot)`).
    pub(super) fn commit_decode_frontier_on_finish(&mut self, seq: &mut ActiveSequence) -> bool {
        let Some(dc) = seq.decode_checkpoint.take() else {
            return false;
        };
        if !self.decode_frontier_checkpoints_enabled()
            || seq.req.cancel.is_cancelled()
            || seq.req.tx.is_closed()
            || seq.generated_tokens.is_empty()
        {
            self.discard_decode_frontier(Some(dc));
            return false;
        }
        let bs = self.kv_pool.block_size();
        let end = dc.token_count;
        if bs == 0
            || !end.is_multiple_of(bs)
            || end <= seq.req.prompt_tokens.len()
            || end > seq.kv_len
            || end > seq.all_tokens.len()
        {
            self.discard_decode_frontier(Some(dc));
            return false;
        }
        let Some(boundary_hash) = self.prompt_keys.with(
            &seq.all_tokens[..end],
            &seq.req.vision_images,
            seq.req.lora_hash(),
            bs,
            false,
            |keys| keys.last().copied(),
        ) else {
            self.discard_decode_frontier(Some(dc));
            return false;
        };
        if let Some(ref mut hc) = self.hybrid_cache
            && hc.contains(boundary_hash)
        {
            hc.touch(boundary_hash);
            self.discard_decode_frontier(Some(dc));
            return false;
        }

        super::vision_prefix::commit_kv_prefix(
            &mut self.kv_pool,
            &self.prompt_keys,
            seq.req.id,
            &seq.all_tokens,
            end,
            &seq.req.vision_images,
        );
        let prompt_len = seq.req.prompt_tokens.len();
        let prompt_end = (prompt_len.saturating_sub(1) / bs) * bs;
        let twin = seq
            .checkpoint_targets
            .iter()
            .rev()
            .copied()
            .find(|&t| t <= prompt_len)
            .into_iter()
            .chain((prompt_end > 0).then_some(prompt_end))
            .filter_map(|t| self.checkpoint_hash(&seq.req, t))
            .find(|&h| {
                Some(h) != seq.restored_prefix_hash
                    && self.hybrid_cache.as_ref().is_some_and(|hc| hc.contains(h))
            });
        self.commit_lane_gdn_checkpoint(
            boundary_hash,
            end,
            dc.prefix_slot,
            CheckpointTier::Endpoint,
            &seq.split_checkpoints,
            &seq.checkpoint_targets,
            seq.restored_prefix_hash.filter(|_| twin.is_none()),
            seq.req.sampling.session_id,
        );
        if let (Some(hc), Some(twin)) = (self.hybrid_cache.as_mut(), twin) {
            hc.pair_turn_checkpoints(twin, boundary_hash);
        }

        let committed = self.hybrid_cache.as_ref().is_some_and(|hc| {
            hc.get(boundary_hash).is_some_and(
                |e| matches!(e.state, HybridStateKind::GdnSlot(s) if s == dc.prefix_slot),
            )
        });
        if !committed {
            self.cancel_pending_decode_save_for_dst(dc.prefix_slot);
            return false;
        }
        if !dc.copy_pending {
            return false;
        }
        let pinned_kv = self.kv_pool.pin_prefix_hash(boundary_hash);
        if let Some(ref mut hc) = self.hybrid_cache {
            let _ = hc.pin_for_save(boundary_hash);
            self.pending_tail_save_pins
                .push((dc.prefix_slot, boundary_hash, pinned_kv));
        } else if pinned_kv {
            self.kv_pool.unpin_prefix_hash(boundary_hash);
        }
        let reads_seq_slot = self
            .pending_tail_saves
            .iter()
            .any(|&(src, dst, _)| src == seq.gdn_slot && dst == dc.prefix_slot);
        if reads_seq_slot && seq.gdn_slot >= 0 && !self.free_gdn_slots.is_empty() {
            self.pending_decode_src_recycles
                .push((seq.gdn_slot, dc.prefix_slot, true));
            true
        } else {
            false
        }
    }

    /// Discards an uncommitted rolling decode-frontier slot (cancel, preempt, OOM, or abort)
    /// and recycles its prefix slot + any pending source slot cleanly.
    pub(super) fn discard_decode_frontier(&mut self, dc: Option<DecodeCheckpointState>) {
        let Some(dc) = dc else {
            return;
        };
        self.cancel_pending_decode_save_for_dst(dc.prefix_slot);
        self.recycle_gdn_slot_safe(dc.prefix_slot);
    }

    /// Cancels any un-dispatched `pending_tail_saves` copy targeting `dst_prefix_slot` and
    /// releases any active source slot held exclusively for it.
    pub(super) fn cancel_pending_decode_save_for_dst(&mut self, dst_prefix_slot: i32) {
        self.pending_tail_saves
            .retain(|&(_, dst, _)| dst != dst_prefix_slot);
        let mut idx = 0;
        while idx < self.pending_decode_src_recycles.len() {
            if self.pending_decode_src_recycles[idx].1 == dst_prefix_slot {
                let (src, _, call_release) = self.pending_decode_src_recycles.remove(idx);
                if call_release {
                    self.release_gdn_slot(src);
                } else {
                    self.free_gdn_slots.push_back(src);
                }
            } else {
                idx += 1;
            }
        }
    }

    /// Marks running decode-frontier copies carried by `tail_saves` as materialized and releases
    /// any active source slots held exclusively for those copies.
    pub(super) fn on_decode_tail_saves_completed(&mut self, tail_saves: &[(i32, i32, i32)]) {
        if tail_saves.is_empty() {
            return;
        }
        for &(src, dst, _) in tail_saves {
            for seq in &mut self.running {
                if let Some(ref mut dc) = seq.decode_checkpoint
                    && dc.prefix_slot == dst
                    && !self.pending_tail_saves.iter().any(|&(_, d, _)| d == dst)
                {
                    dc.copy_pending = false;
                }
            }
            if let Some(pos) = self
                .pending_decode_src_recycles
                .iter()
                .position(|&(s, d, _)| s == src && d == dst)
            {
                let (slot, _, call_release) = self.pending_decode_src_recycles.remove(pos);
                if call_release {
                    self.release_gdn_slot(slot);
                } else {
                    self.free_gdn_slots.push_back(slot);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "decode_snapshot_tests.rs"]
mod tests;

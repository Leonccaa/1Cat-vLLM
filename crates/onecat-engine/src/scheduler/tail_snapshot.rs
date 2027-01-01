// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Window snapshots at the end of an answer, for models whose only prefix state is the tail of
//! their sliding-window layers (`snapshots_window_at_request_end` on the model family).
//!
//! In hybrid mode a decode step never saves a state checkpoint, so its KV blocks are never
//! committed and the next turn of a conversation reads the whole previous answer again. A window
//! tail can still be copied after the fact (the ring keeps more than the window), so when a
//! request finishes the last full block of what it wrote becomes a checkpoint: its KV blocks are
//! committed and the tail is copied into a snapshot slot before the request's slot is released.
//! For the same reason a prompt checkpoint does not end a prefill chunk: the chunks are those of a
//! model without prefix state, and each checkpoint inside one is copied once the step has run.

use onecat_kv::{CheckpointTier, HybridStateKind};
use onecat_plan::{AccelerationProfile, ModelFamily};

use super::{ActiveSequence, ContinuousScheduler};

impl ContinuousScheduler {
    /// Turns window snapshots at the end of every answer on (needs the hybrid prefix cache).
    pub fn with_tail_snapshots(mut self, on: bool) -> Self {
        self.tail_snapshots = on && self.hybrid_cache.is_some();
        self
    }

    /// Saves a prompt checkpoint inside the pass that runs over it, up to `max_rows` tokens past it,
    /// instead of cutting the pass there.
    pub fn with_split_saves(mut self, max_rows: usize) -> Self {
        self.split_saves = max_rows;
        self
    }

    /// What the loaded drafter means for prefix checkpoints: whether their keys hold the next token,
    /// and how far a pass may run past one that it saves. The runners' own `split_saves` go first.
    pub(crate) fn with_drafter(
        self,
        family: ModelFamily,
        accel: Option<&AccelerationProfile>,
        split_saves: Option<usize>,
    ) -> Self {
        self.with_mtp_prefix_next(family.uses_shifted_mtp_prefix(accel))
            .with_split_saves(
                split_saves.unwrap_or_else(|| family.max_rows_after_saved_state(accel)),
            )
    }

    /// `(src_active_slot, dst_prefix_slot, token_count)` copies queued since the last dispatch.
    /// They must run on the workers before the same dispatch's released slots are freed.
    pub(crate) fn take_tail_saves(&mut self) -> Vec<(i32, i32, i32)> {
        std::mem::take(&mut self.pending_tail_saves)
    }

    /// Puts back tail saves drained into a step that was consumed without being dispatched.
    pub fn requeue_tail_saves(&mut self, saves: &[(i32, i32, i32)]) {
        if !saves.is_empty() {
            let mut restored = saves.to_vec();
            restored.append(&mut self.pending_tail_saves);
            self.pending_tail_saves = restored;
        }
    }

    /// Plans every uncached prompt checkpoint inside the chunk `(start, end]` of `running[seq_idx]`
    /// without cutting the chunk there (the tail is copied after the step, from the ring), so the
    /// prompt is read in the same chunks as without a prefix cache.
    pub(super) fn plan_prompt_tail_saves(
        &mut self,
        seq_idx: usize,
        start: usize,
        end: usize,
        pending_gdn_saves: &mut Vec<(u64, usize, i32, u64, CheckpointTier)>,
        deferred: &mut Vec<(i32, i32, i32, u64)>,
    ) {
        let bs = self.kv_pool.block_size();
        if bs == 0 || self.hybrid_cache.is_none() {
            return;
        }
        let seq = &self.running[seq_idx];
        let targets: Vec<(usize, CheckpointTier)> = seq
            .checkpoint_targets
            .iter()
            .copied()
            .filter(|&t| t > start && t <= end && t.is_multiple_of(bs))
            .map(|t| {
                let periodic = seq.periodic_checkpoints.binary_search(&t).is_ok();
                let tier = if periodic {
                    CheckpointTier::Periodic
                } else {
                    CheckpointTier::Endpoint
                };
                (t, tier)
            })
            .collect();
        for (t, tier) in targets {
            let seq = &self.running[seq_idx];
            let (seq_id, src) = (seq.req.id, seq.gdn_slot);
            let Some(hash) = self.checkpoint_hash(&seq.req, t) else {
                continue;
            };
            if pending_gdn_saves.iter().any(|&(_, _, _, h, _)| h == hash) {
                continue;
            }
            let allocated = match self.hybrid_cache.as_mut() {
                Some(hc) if hc.contains(hash) => {
                    hc.touch(hash);
                    continue;
                }
                Some(hc) => hc.alloc_checkpoint_slot_with_tier(tier),
                None => return,
            };
            self.sync_state_unit_evictions(true);
            if let Some(dst) = allocated {
                pending_gdn_saves.push((seq_id, t, dst, hash, tier));
                deferred.push((src, dst, t as i32, hash));
            }
        }
    }

    /// Unpins tail-save prefix checkpoints whose GPU `save_state_tails` copy has now executed.
    pub(super) fn release_tail_save_pins(&mut self, tail_saves: &[(i32, i32, i32)]) {
        if tail_saves.is_empty() {
            return;
        }
        self.on_decode_tail_saves_completed(tail_saves);
        if self.pending_tail_save_pins.is_empty() {
            return;
        }
        for &(_, dst, _) in tail_saves {
            if let Some(pos) = self
                .pending_tail_save_pins
                .iter()
                .position(|&(slot, _, _)| slot == dst)
            {
                let (_, hash, pinned_kv) = self.pending_tail_save_pins.remove(pos);
                if pinned_kv {
                    self.kv_pool.unpin_prefix_hash(hash);
                }
                if let Some(ref mut hc) = self.hybrid_cache {
                    let _ = hc.unpin_saved(hash);
                }
            }
        }
    }

    /// Lets KV eviction take the blocks of copies that are still to be made: a copy is worth less
    /// than the request that would end for want of them. Returns whether any were held.
    pub(super) fn unpin_tail_save_blocks(&mut self) -> bool {
        let mut held = false;
        for (_, hash, pinned_kv) in &mut self.pending_tail_save_pins {
            if std::mem::take(pinned_kv) {
                self.kv_pool.unpin_prefix_hash(*hash);
                held = true;
            }
        }
        held
    }

    /// Queues the copies of a finished step's prompt checkpoints that were registered.
    /// Pins each target hash in BOTH `HybridPrefixCache` and `UnifiedRadixCache` until the next
    /// step finishes `save_state_tails` so KV eviction, Premix L2 demotion, or slot reuse can
    /// never read or overwrite an unmaterialized GPU tail slot.
    pub(super) fn queue_prompt_tail_saves(&mut self, deferred: &[(i32, i32, i32, u64)]) {
        for &(src, dst, tokens, hash) in deferred {
            if self
                .hybrid_cache
                .as_ref()
                .is_some_and(|hc| holds(hc, hash, dst))
            {
                let pinned_kv = self.kv_pool.pin_prefix_hash(hash);
                if let Some(ref mut hc) = self.hybrid_cache {
                    let _ = hc.pin_for_save(hash);
                    self.pending_tail_save_pins.push((dst, hash, pinned_kv));
                } else if pinned_kv {
                    self.kv_pool.unpin_prefix_hash(hash);
                }
                self.pending_tail_saves.push((src, dst, tokens));
            }
        }
    }

    /// Plans the end-of-answer checkpoint of `seq` (still registered in `kv_pool`).
    pub(super) fn plan_tail_snapshot(&mut self, seq: &ActiveSequence) {
        if !self.tail_snapshots || seq.gdn_slot < 0 || seq.generated_tokens.is_empty() {
            return;
        }
        let bs = self.kv_pool.block_size();
        let end = (seq.kv_len.min(seq.all_tokens.len()) / bs.max(1)) * bs;
        if end <= seq.req.prompt_tokens.len() {
            return;
        }
        let Some(boundary_hash) = self.prompt_keys.with(
            &seq.all_tokens[..end],
            &seq.req.vision_images,
            seq.req.lora_hash(),
            bs,
            false,
            |keys| keys.last().copied(),
        ) else {
            return;
        };
        let allocated = match self.hybrid_cache.as_mut() {
            Some(hc) if hc.contains(boundary_hash) => {
                hc.touch(boundary_hash);
                return;
            }
            Some(hc) => hc.alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint),
            None => return,
        };
        self.sync_state_unit_evictions(true);
        let Some(dst_prefix_slot) = allocated else {
            return;
        };
        super::vision_prefix::commit_kv_prefix(
            &mut self.kv_pool,
            &self.prompt_keys,
            seq.req.id,
            &seq.all_tokens,
            end,
            &seq.req.vision_images,
        );
        // The prompt's own checkpoint already extended the state this turn started from. A second
        // child would make that state look like a fork shared by two conversations.
        let prompt_len = seq.req.prompt_tokens.len();
        let prompt_end = (prompt_len.saturating_sub(1) / bs) * bs;
        let last_saved = seq.checkpoint_targets.iter().rev().copied();
        let twin = last_saved
            .filter(|&t| t <= prompt_len)
            .take(1)
            .chain((prompt_end > 0).then_some(prompt_end))
            .filter_map(|t| self.checkpoint_hash(&seq.req, t))
            .find(|&h| {
                Some(h) != seq.restored_prefix_hash
                    && self.hybrid_cache.as_ref().is_some_and(|hc| hc.contains(h))
            });
        self.commit_lane_gdn_checkpoint(
            boundary_hash,
            end,
            dst_prefix_slot,
            CheckpointTier::Endpoint,
            &seq.split_checkpoints,
            &seq.checkpoint_targets,
            seq.restored_prefix_hash.filter(|_| twin.is_none()),
            seq.req.sampling.session_id,
        );
        if let (Some(hc), Some(twin)) = (self.hybrid_cache.as_mut(), twin) {
            hc.pair_turn_checkpoints(twin, boundary_hash);
        }
        if self
            .hybrid_cache
            .as_ref()
            .is_some_and(|hc| holds(hc, boundary_hash, dst_prefix_slot))
        {
            let pinned_kv = self.kv_pool.pin_prefix_hash(boundary_hash);
            if let Some(ref mut hc) = self.hybrid_cache {
                let _ = hc.pin_for_save(boundary_hash);
                self.pending_tail_save_pins
                    .push((dst_prefix_slot, boundary_hash, pinned_kv));
            } else if pinned_kv {
                self.kv_pool.unpin_prefix_hash(boundary_hash);
            }
            self.pending_tail_saves
                .push((seq.gdn_slot, dst_prefix_slot, end as i32));
        }
    }
}

/// Whether the checkpoint at `hash` is the one registered in `slot`: a pinned entry keeps its
/// own slot and recycles the new one, which must then not be written.
fn holds(hc: &onecat_kv::HybridPrefixCache, hash: u64, slot: i32) -> bool {
    hc.get(hash)
        .is_some_and(|e| matches!(e.state, HybridStateKind::GdnSlot(s) if s == slot))
}

#[cfg(test)]
#[path = "tail_snapshot_tests.rs"]
mod tests;

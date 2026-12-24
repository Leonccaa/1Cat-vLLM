// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Transfer prefix accounting between a waiting request and its live slot.

use super::super::ScheduledStep;
use super::{ContinuousScheduler, RamWait};

pub(super) struct Credit {
    restore: (i32, u64),
    tail: (i32, u64),
    ram_tokens: usize,
}

impl ContinuousScheduler {
    pub(in crate::scheduler) fn hostkv_requeue(&mut self, seq_id: u64) -> RamWait {
        let Some(s) = &mut self.hostkv else {
            return RamWait::default();
        };
        RamWait {
            tried: s.recall.tried.remove(&seq_id),
            counted: s.recall.counted.remove(&seq_id),
            ..RamWait::default()
        }
    }

    /// Called only once admission has taken its own block and state references.
    /// Attribution follows the admitted request, not the registration attempt.
    pub(in crate::scheduler) fn hostkv_take_prefix(
        &mut self,
        seq_id: u64,
        ram: RamWait,
        restore: Option<(i32, u64)>,
    ) {
        let Some(s) = &mut self.hostkv else { return };
        if ram.tried {
            s.recall.tried.insert(seq_id);
        }
        if ram.counted {
            s.recall.counted.insert(seq_id);
        }
        if let Some(restore) = restore
            && let Some(i) = s
                .recall
                .ready
                .iter()
                .position(|r| restore == (r.lease.slot(), r.lease.anchor()))
            && let Some(cache) = &mut self.hybrid_cache
        {
            let ready = s.recall.ready.swap_remove(i);
            s.recall.tried.insert(seq_id);
            let ram_tokens = ready.lease.tokens().saturating_sub(ready.native_tokens);
            if let Some(&block) = self
                .kv_pool
                .block_table(ready.lease.seq_id())
                .and_then(|t| t.last())
            {
                s.recall.credit.insert(
                    seq_id,
                    Credit {
                        restore,
                        tail: (block, self.kv_pool.block_generation(block as usize)),
                        ram_tokens,
                    },
                );
            }
            ready.lease.release(&mut self.kv_pool, cache);
        }
    }

    /// Call before the step moves its requests past the restored prefix.
    pub(in crate::scheduler) fn hostkv_commit_restores(&mut self, step: &ScheduledStep) {
        if !self.hostkv_prefix_enabled() {
            return;
        }
        let restores = step.restore_gdn_copies.iter();
        for (&(src, dst), &hash) in restores.zip(&step.pinned_restore_hashes) {
            if let Some(i) = self.running.iter().position(|s| s.gdn_slot == dst) {
                self.hostkv_use_prefix((src, hash), i, false);
            }
        }
    }

    /// Count a prefix once, when the first prefill from it has run. Until then the credit
    /// stays, so an aborted step claims nothing and a retry still knows its source.
    pub(in crate::scheduler) fn hostkv_use_prefix(
        &mut self,
        restore: (i32, u64),
        position: usize,
        lane: bool,
    ) {
        if !self.hostkv_prefix_enabled() {
            return;
        }
        let (req, tokens) = if lane {
            let job = &self.lane.jobs[position];
            (&job.req, job.computed_tokens)
        } else {
            let seq = &self.running[position];
            (&seq.req, seq.prompt_processed)
        };
        let seq_id = req.id;
        let next = self.hostkv_successor(req, tokens);
        let turn = req
            .sampling
            .session_id
            .filter(|_| self.hostkv_turn(req, tokens))
            .map(|id| (id, seq_id));
        let Some(s) = &mut self.hostkv else { return };
        let extra = s
            .recall
            .credit
            .remove(&seq_id)
            .filter(|credit| {
                let (block, generation) = credit.tail;
                let last = (tokens / self.kv_pool.block_size()).checked_sub(1);
                credit.restore == restore
                    && last.is_some_and(|i| {
                        self.kv_pool.block_table(seq_id).and_then(|t| t.get(i)) == Some(&block)
                            && self.kv_pool.block_generation(block as usize) == generation
                    })
            })
            .map_or(0, |credit| credit.ram_tokens.min(tokens));
        if s.recall.counted.insert(seq_id) {
            s.history.used(restore.1, next, turn);
            self.prefix_cache_hits += 1;
            self.prefix_cache_hit_tokens += tokens as u64;
            s.recall.stats.used += u64::from(extra > 0);
            s.recall.stats.ram_hit_tokens += extra as u64;
            s.recall.stats.native_hit_tokens += (tokens - extra) as u64;
        }
    }
}

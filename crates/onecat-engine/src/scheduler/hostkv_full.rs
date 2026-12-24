// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Avoid hashing long waiting prompts again while every running slot is taken.
//!
//! A poll can then only start a restore ahead of time. All else it decides matters once a
//! running request leaves, and the poll that follows looks at everyone again.

use super::*;

impl RecallState {
    pub(super) fn reserved_tail(&self) -> usize {
        self.flight
            .iter()
            .map(|f| f.target.tail)
            .chain(self.ready.iter().map(|r| r.target.tail))
            .sum()
    }
}

impl ContinuousScheduler {
    /// Call before selecting Main or Lane work, after draining ready completions.
    /// A returned batch must be completed (including synthetic refusal replies)
    /// even if no worker accepts it. Temporary blocks/slot belong to this batch.
    pub fn hostkv_next_restore(&mut self) -> Result<Option<HostKvSnapshotBatch>> {
        let mut batch = None;
        self.hostkv_poll_restore(std::slice::from_mut(&mut batch));
        Ok(batch)
    }

    pub fn hostkv_pause_restore(&mut self) {
        self.hostkv_poll_restore(&mut []);
    }

    pub(super) fn recall_busy(&self, id: u64, key: &[u64]) -> bool {
        self.hostkv.as_ref().is_some_and(|s| {
            let conflicts = |t: &Target| {
                let i = key.len().min(t.key.len()) - 1;
                t.owner == id || t.key.as_slice()[i] == key[i]
            };
            s.recall.flight.iter().any(|f| conflicts(&f.target))
                || s.recall.ready.iter().any(|r| conflicts(&r.target))
        })
    }

    /// A request that is already cancelled leaves without another poll in between.
    pub(super) fn recall_full(&self) -> bool {
        self.running.len() + self.lane_active_jobs() >= self.max_concurrency
            && self.running.iter().all(|r| Self::recall_live(&r.req))
            && self.lane.jobs.iter().all(|j| Self::recall_live(&j.req))
    }

    /// An uncached request gets one look on arrival and one whenever a restore can
    /// start again, even if it had to fall back for lack of draft context. Cached keys cost
    /// no hashing and are always checked. They belong to the front of the queue.
    pub(super) fn recall_settled(&mut self, i: usize, can_start: bool) -> bool {
        let w = &self.waiting[i];
        let Some(s) = &mut self.hostkv else {
            return false;
        };
        if w.ram.looked < Some(can_start) || s.recall.keys.contains_key(&w.enqueued_at_cycle) {
            return false;
        }
        // Its wait for capacity can still reach the limit in the meantime.
        if w.ram.blocked == Some(true) && w.wait_steps >= self.lpm_max_wait_steps {
            s.recall.hold = Some(w.req.id);
        }
        true
    }

    pub(super) fn recall_held(&self) -> bool {
        self.hostkv
            .as_ref()
            .is_some_and(|s| s.recall.hold.is_some())
    }

    pub(super) fn recall_answer(&mut self, i: usize, wait: Option<bool>, native: &[u64]) {
        let ram = &mut self.waiting[i].ram;
        ram.blocked = wait;
        if wait.is_none()
            && let Some(&last) = native.last()
            && let Some(s) = &mut self.hostkv
        {
            ram.native = true;
            s.recall.native.insert(last);
        }
    }

    // Main and Lane can make a longer native hit available while an unrelated
    // restore is still running. Only blocked callers can now change to runnable.
    pub(in crate::scheduler) fn recall_native_added(&mut self) {
        for w in &mut self.waiting {
            if w.ram.blocked.is_some() {
                w.ram.looked = None;
            }
        }
    }

    // Keep one key per distinct resident checkpoint, even if the queue contains many
    // callers of the same prefix. A missing key invalidates only native-hit decisions.
    pub(super) fn recall_check_native(&mut self, after_scan: bool) {
        let Some(s) = &mut self.hostkv else { return };
        if self.waiting.is_empty() {
            s.recall.native.clear();
            return;
        }
        if s.recall.native.iter().all(|&key| {
            self.kv_pool.contains_prefix_hash(key)
                && self.hybrid_cache.as_ref().is_some_and(|c| c.contains(key))
        }) {
            return;
        }
        s.recall.native.clear();
        for i in 0..self.waiting.len() {
            let w = &mut self.waiting[i];
            if !std::mem::take(&mut w.ram.native) {
                continue;
            }
            w.ram.looked = None;
            // A new restore can evict a checkpoint earlier in this same scan. Admission
            // may run before another poll, so check those callers now.
            if after_scan && !w.ram.tried {
                let tenant = w.req.lora_hash();
                let (key, bound) = self.recall_key(&self.waiting[i]);
                let key = key.as_slice();
                let n = self.recall_longest(&key[..bound]);
                if n != 0 && self.recall_native(key, tenant) < n {
                    self.waiting[i].ram.blocked = Some(false);
                }
            }
        }
    }

    pub(super) fn recall_scanned(
        &mut self,
        keys: HashMap<u64, (Arc<PrefixKey>, usize)>,
        started: bool,
    ) {
        if let Some(s) = &mut self.hostkv {
            s.recall.keys = keys;
        }
        if started {
            // Admission may run before the next poll. Check previously refused callers
            // now, even those outside the key cache that skipped this scan.
            for i in 0..self.waiting.len() {
                let w = &self.waiting[i];
                if w.ram.tried && w.ram.miss.is_none() && Self::recall_live(&w.req) {
                    let (key, _) = self.recall_key(w);
                    self.recall_join(i, key.as_slice(), w.req.lora_hash());
                }
            }
        }
        self.recall_check_native(true);
    }

    /// A caller with no retry left can still use a shorter copy. Compare it to
    /// the caller's full native hit, not just checkpoints inside the copied span.
    pub(super) fn recall_join(&mut self, i: usize, key: &[u64], tenant: u64) {
        let Some(s) = self.hostkv.as_ref() else {
            return;
        };
        if let Some(n) = s
            .recall
            .flight
            .iter()
            .filter(|f| {
                !f.cancelled
                    && f.target.tenant == tenant
                    && key.starts_with(f.target.key.as_slice())
            })
            .map(|f| f.target.key.len())
            .max()
        {
            let native = self.recall_native(key, tenant);
            self.recall_answer(i, (native < n).then_some(false), &key[..native]);
        }
    }

    // A cancelled or settled batch can only release its own borrowers.
    pub(super) fn recheck_borrower(&mut self, i: usize) {
        self.waiting[i].ram.blocked = None;
        if self
            .hostkv
            .as_ref()
            .is_some_and(|s| s.recall.flight.iter().any(|f| !f.cancelled))
        {
            let w = &self.waiting[i];
            let (key, _) = self.recall_key(w);
            self.recall_join(i, key.as_slice(), w.req.lora_hash());
        }
    }

    /// The owner always matches, so look for it before hashing anybody else's prompt.
    pub(super) fn recall_wanted(&self, target: &Target) -> bool {
        let mut waiting = self.waiting.iter();
        waiting.any(|w| w.req.id == target.owner && Self::recall_live(&w.req))
            || self.waiting.iter().any(|w| self.recall_matches(w, target))
    }
}

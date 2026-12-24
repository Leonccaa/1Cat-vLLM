// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::{COPY_DEPTH, Endpoint, History, first_failing};

impl History {
    pub fn saving(&self) -> usize {
        self.saving.len()
    }
    pub fn restoring(&self) -> usize {
        self.restoring.len()
    }

    pub fn restoring_batch(&self, id: u64) -> bool {
        self.restoring.iter().any(|r| r.pending.id == id)
    }

    pub(super) fn slot_busy(&self, slot: i32) -> bool {
        self.saving.iter().any(|s| s.pending.slot == slot)
            || self.restoring.iter().any(|r| r.pending.slot == slot)
    }

    pub fn restore_ready(&self, keys: &[u64]) -> bool {
        self.restoring.len() < COPY_DEPTH
            && !self.restoring.iter().any(|r| Some(&r.key) == keys.last())
    }

    /// Check before taking a source out of the existing queue. A writer
    /// owns its entire new suffix, starting at the first unpublished key.
    pub fn save_ready(&self, keys: &[u64]) -> bool {
        if self.saving.len() >= COPY_DEPTH {
            return false;
        }
        if self.unpublished().next().is_none() {
            return true;
        }
        if COPY_DEPTH == 1
            || self.saving.iter().any(|s| {
                keys.last() == Some(&s.key)
                    || keys
                        .get(s.shared)
                        .is_some_and(|k| s.endpoint.keys.get(s.shared) == Some(k))
            })
        {
            return false;
        }
        let known = first_failing(keys.len(), |i| self.records.contains_key(&keys[i]));
        // An index can outlive the page it described while a copy drains.
        if known > 0 && self.records[&keys[known - 1]].page_users == 0 {
            return false;
        }
        let indices = self.records.len() + keys.len() - known;
        let states = self.endpoints.len() + self.unpublished().count() + 1;
        indices <= self.records.capacity() && self.placement(states, indices, None).is_some()
    }

    pub(super) fn unpublished(&self) -> impl Iterator<Item = &Endpoint> + Clone {
        self.saving
            .iter()
            .map(|s| &s.endpoint)
            .chain(self.restoring.iter().filter_map(|r| r.yielded.as_ref()))
    }

    /// Published pages form a prefix of each chain. Subtract each
    /// unpublished suffix once, even when copies share records.
    pub fn indexed_blocks(&self) -> usize {
        let mut count = self.records.len();
        for (j, e) in self.unpublished().enumerate() {
            let seen = first_failing(e.keys.len(), |i| {
                let k = e.keys[i];
                let mut copies = 0;
                for (n, other) in self.unpublished().enumerate() {
                    if other.keys.get(i) == Some(&k) {
                        if n < j {
                            return true;
                        }
                        copies += 1;
                    }
                }
                self.records[&k].users > copies
            });
            count -= e.keys.len() - seen;
        }
        count
    }

    /// Private native targets and the subset still backed by directory pages.
    pub fn restore_targets(&self) -> (usize, usize) {
        self.restoring.iter().fold((0, 0), |(all, held), r| {
            (
                all + r.targets,
                held + if r.yielded.is_none() { r.targets } else { 0 },
            )
        })
    }

    pub fn record_bytes(&mut self, id: u64, bytes: u64) -> u64 {
        let Some(p) = self.pending().find(|p| p.id == id) else {
            return 0;
        };
        p.bytes += bytes;
        p.bytes
    }

    pub(super) fn restore_keys(&self) -> impl Iterator<Item = &[u64]> + Clone {
        self.restoring
            .iter()
            .filter(|r| r.yielded.is_none())
            .map(|r| self.endpoints[&r.key].keys.as_ref())
    }

    pub fn restore_yielded(&self) -> bool {
        self.restoring.iter().any(|r| r.yielded.is_some())
    }

    /// Keep the records until the final reply, but release KV references
    /// under native pressure. Prefer a save that can help without a restore.
    pub(super) fn yield_copy(&mut self, owner: usize) -> Option<()> {
        let save = self.saving.iter().position(|s| {
            !s.yielded
                && s.endpoint.keys.iter().enumerate().any(|(i, &k)| {
                    self.unbound(owner, k)
                        && !self.restore_keys().any(|keys| keys.get(i) == Some(&k))
                })
        });
        let keys = if let Some(i) = save {
            let s = &mut self.saving[i];
            s.yielded = true;
            s.pending.keep = false;
            s.endpoint.keys.clone()
        } else {
            let i = self.restoring.iter().position(|r| {
                r.yielded.is_none()
                    && self.endpoints[&r.key]
                        .keys
                        .iter()
                        .any(|&k| self.unbound(owner, k))
            })?;
            let r = &mut self.restoring[i];
            let endpoint = self.endpoints.remove(&r.key)?;
            self.lost_endpoints.push(r.key);
            r.pending.keep = false;
            r.yielded.insert(endpoint).keys.clone()
        };
        self.drop_pages(&keys);
        Some(())
    }
}

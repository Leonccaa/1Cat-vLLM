// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Retention concerns completed checkpoints only. A scheduler split is a
//! candidate, not proof that two accepted continuations actually differ.
use super::{COPY_DEPTH, Endpoint, History, SaveKind};
use std::collections::HashMap;

/// A candidate split may still turn out to be a duplicate or a linear extension.
pub struct Checkpoint {
    pub kind: SaveKind,
    pub session: Option<u64>,
    /// Monotonic submission ID, independent of prefill and copy completion.
    pub request: u64,
    /// At most one block of real prompt tokens after the scoped boundary.
    pub next: Box<[i32]>,
}

/// In-order callers without a submission ID or continuation.
impl From<(SaveKind, Option<u64>)> for Checkpoint {
    fn from((kind, session): (SaveKind, Option<u64>)) -> Self {
        Self {
            kind,
            session,
            request: 0,
            next: Box::default(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Retention {
    Superseded,
    Ordinary,
    Current,
    Fork,
}

impl Endpoint {
    pub(super) fn retention(&self) -> (Retention, u64) {
        let class = if self.fork {
            Retention::Fork
        } else if self.superseded {
            Retention::Superseded
        } else if self.latest_for.is_some() {
            Retention::Current
        } else {
            Retention::Ordinary
        };
        (class, self.touch)
    }

    fn promote(&mut self) {
        self.fork = true;
        self.superseded = false;
        self.next = Box::default();
    }

    fn observe(&mut self, next: &[i32]) {
        if self.fork {
            return;
        }
        if self.next.iter().zip(next).any(|(a, b)| a != b) {
            self.promote();
        } else if next.len() > self.next.len() {
            self.next = next.into();
        }
    }
}

impl History {
    /// A committed step, including a native hit. Lookups and copy completion
    /// alone don't mean a request ever ran from this checkpoint.
    /// Pass (session, request) only when this is also the new turn boundary.
    pub fn used(&mut self, key: u64, next: &[i32], turn: Option<(u64, u64)>) {
        let published = self.endpoints.get_mut(&key);
        let pending = self.saving.iter_mut().find(|s| s.key == key);
        let Some(e) = published.or_else(|| pending.map(|s| &mut s.endpoint)) else {
            return;
        };
        self.serial += 1;
        e.touch = self.serial;
        e.observe(next);
        if let Some((session, request)) = turn
            && e.latest_for.is_none_or(|id| id == session)
        {
            if let Some(save) = self.saving.iter_mut().find(|s| s.key == key) {
                if request >= save.endpoint.request {
                    save.session = Some(session);
                    save.endpoint.latest_for = Some(session);
                    save.endpoint.request = request;
                    save.endpoint.superseded = false;
                }
            } else {
                self.advance_turn(key, session, request);
            }
        }
    }

    // Concurrent cold requests need not hit the common state. Their scoped
    // child keys prove a split even when the fork-only copy arrives last.
    pub(super) fn check_branch(&mut self, key: u64, shared: usize) {
        if shared == 0 {
            return;
        }
        let parent = self.endpoints[&key].keys[shared - 1];
        if !self.endpoints.contains_key(&parent) || self.records[&parent].page_users < 3 {
            return;
        }
        let mut children = self
            .endpoints
            .values()
            .filter(|e| e.keys.get(shared - 1) == Some(&parent))
            .filter_map(|e| e.keys.get(shared));
        if let Some(first) = children.next()
            && children.any(|k| k != first)
            && let Some(e) = self.endpoints.get_mut(&parent)
        {
            e.promote();
        }
    }

    pub(super) fn published_turn(&self, session: u64) -> Option<u64> {
        self.endpoints
            .iter()
            .find_map(|(&k, e)| (e.latest_for == Some(session)).then_some(k))
    }

    pub(super) fn advance_turn(&mut self, key: u64, session: u64, request: u64) {
        let previous = self.published_turn(session);
        if let Some(old) = previous.and_then(|k| self.endpoints.get_mut(&k)) {
            if old.request > request {
                if previous != Some(key)
                    && let Some(e) = self.endpoints.get_mut(&key)
                {
                    e.superseded = !e.fork;
                }
                return;
            }
            old.latest_for = None;
            old.superseded = !old.fork;
        }
        // A previous save may finish after a newer turn reused a published state.
        for s in self
            .saving
            .iter_mut()
            .filter(|s| s.endpoint.latest_for == Some(session) && s.endpoint.request <= request)
        {
            s.endpoint.latest_for = None;
            s.endpoint.superseded = !s.endpoint.fork;
        }
        if let Some(e) = self.endpoints.get_mut(&key) {
            e.latest_for = Some(session);
            e.request = request;
            e.superseded = false;
        }
    }

    // Only the last directory user of an otherwise unbound page can
    // return it to this shard. A protected chain pins its entire prefix.
    pub(super) fn victim(&self, owner: usize, keep_turn: bool) -> Option<(usize, u64)> {
        let mut turns = [None; COPY_DEPTH];
        if keep_turn {
            for (turn, save) in turns.iter_mut().zip(&self.saving) {
                *turn = save
                    .session
                    .and_then(|id| self.published_turn(id))
                    .map(|k| self.endpoints[&k].keys.as_ref());
            }
        }
        let protected = self
            .saving
            .iter()
            .filter(|s| !s.yielded)
            .map(|s| s.endpoint.keys.as_ref())
            .chain(turns.into_iter().flatten())
            .chain(self.restore_keys());
        // Only shared victims need grouping. Charge the strongest retention
        // class among all users. If one can release a deeper page instead,
        // the ancestor is not a candidate on this pass.
        let mut groups = HashMap::new();
        self.endpoints
            .values()
            .filter_map(|e| {
                for (i, &k) in e.keys.iter().enumerate().rev() {
                    if protected.clone().any(|keys| keys.get(i) == Some(&k)) {
                        break;
                    }
                    if self.unbound(owner, k) {
                        let users = self.records[&k].page_users;
                        let mut rank = e.retention();
                        if users > 1 {
                            let group = groups.entry(k).or_insert((0, rank));
                            group.0 += 1;
                            group.1 = group.1.max(rank);
                            if group.0 < users {
                                return None;
                            }
                            rank = group.1;
                        }
                        return Some(((rank.0, users, rank.1), i, k));
                    }
                }
                None
            })
            .min_by_key(|v| v.0)
            .map(|(_, depth, hash)| (depth, hash))
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Pending endpoints. The engine owns native resources and request admission.
use crate::prefix::{Checkpoint, History, SaveKind};
use std::collections::VecDeque;

pub struct Candidate {
    pub kind: SaveKind,
    pub session: Option<u64>,
    pub request: u64,
    pub blocks: usize,
}

impl Checkpoint {
    pub fn candidate(&self, blocks: usize) -> Candidate {
        Candidate {
            kind: self.kind,
            session: self.session,
            request: self.request,
            blocks,
        }
    }
}

pub enum Skipped {
    Budget,
    Unavailable,
    Superseded,
}

/// Each entry owns its source. No second queue or copy of the prefix key.
pub struct SaveQueue<T> {
    pub pending: VecDeque<T>,
    max_slots: usize,
    max_blocks: usize,
}

impl<T> SaveQueue<T> {
    pub fn new(max_slots: usize, max_blocks: usize) -> Self {
        Self {
            pending: VecDeque::new(),
            max_slots,
            max_blocks,
        }
    }

    /// Count the issued batch too. Pin the new source before displacing the old one.
    /// Turns go first and may replace an older turn, but never a shared fork.
    pub fn enqueue(
        &mut self,
        next: Candidate,
        issued: impl Iterator<Item = usize>,
        describe: impl Fn(&T) -> Candidate,
        pin: impl FnOnce() -> Option<T>,
    ) -> Result<Option<T>, Skipped> {
        let q = &mut self.pending;
        let available = self
            .max_blocks
            .checked_sub(next.blocks)
            .ok_or(Skipped::Budget)?;
        let (held, issued) = issued.fold((q.len(), 0), |(n, used), len| (n + 1, used + len));
        let fits = |omit: Option<usize>| {
            held - usize::from(omit.is_some()) < self.max_slots
                && q.iter()
                    .enumerate()
                    .filter(|(i, _)| Some(*i) != omit)
                    .map(|(_, s)| describe(s).blocks)
                    .sum::<usize>()
                    + issued
                    <= available
        };
        let turn = next.kind.is_turn();
        let mut replace = next.session.filter(|_| turn).and_then(|session| {
            q.iter().position(|s| {
                let old = describe(s);
                old.session == Some(session) && !old.kind.is_fork()
            })
        });
        if replace.is_some_and(|i| describe(&q[i]).request > next.request) {
            return Err(Skipped::Superseded);
        }
        if !fits(replace) {
            // Under pressure a turn can displace the last fork-only candidate.
            if !turn || replace.is_some() || q.back().is_none_or(|s| describe(s).kind.is_turn()) {
                return Err(Skipped::Budget);
            }
            replace = Some(q.len() - 1);
            if !fits(replace) {
                return Err(Skipped::Budget);
            }
        }
        let source = pin().ok_or(Skipped::Unavailable)?;
        let old = replace.and_then(|i| q.remove(i));
        if turn && let Some(i) = q.iter().position(|s| !describe(s).kind.is_turn()) {
            q.insert(i, source);
        } else {
            q.push_back(source);
        }
        Ok(old)
    }
}

impl History {
    /// A matching request waits for a longer RAM endpoint of its own, unless
    /// it chose this restore itself. Its cached search bound can be shorter
    /// than the key, so compare the full prefix before consulting the directory.
    pub fn can_join_restore(&self, target: &[u64], key: &[u64], bound: usize, owner: bool) -> bool {
        key.starts_with(target)
            && (owner
                || self
                    .longest(&key[..bound])
                    .is_none_or(|n| n <= target.len()))
    }
}

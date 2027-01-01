// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One prompt pass that saves recurrent states as they stood after some of its tokens: each recurrent
//! step runs in parts that end where a state is saved, one after the other, everything else runs once
//! over all tokens.

use std::ops::Range;

use anyhow::{Result, ensure};
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, PinnedBuf, Session};

use super::HybridGdnPool;

/// The `(active, prefix)` slots of a saved state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedSlots {
    /// As the scheduler numbers them.
    pub logical: (usize, usize),
    /// In the GDN pool's buffers.
    pub physical: (usize, usize),
}

/// A state to save after the first `rows` tokens of the pass.
#[derive(Debug, Clone, Copy)]
struct StateSave {
    rows: i32,
    slots: SavedSlots,
}

/// Consecutive tokens that a recurrent step takes at once: the rest of one sequence, whole ones and
/// the beginning of another. Counted within the tokens and sequences the step runs over, which are
/// those of one half when the pass runs in two.
#[derive(Debug, Clone, Copy)]
pub struct RecurrentPart {
    pub first_token: i32,
    pub num_tokens: i32,
    first_seq: i32,
    pub num_seqs: i32,
    /// Its query starts on the GPU, from its own first token on.
    pub starts: DevicePtr,
    /// The state that is saved behind it.
    save: Option<SavedSlots>,
}

impl RecurrentPart {
    /// The entries of the part's sequences in a list with an `i32` for every sequence of the step.
    pub fn of_sequences(&self, list: DevicePtr) -> DevicePtr {
        list.byte_add(self.first_seq as usize * 4)
    }

    /// Runs `step` over `parts` with `copy` behind those that save a state, or once over the whole
    /// pass if it has none.
    pub fn run(
        parts: &[Self],
        [num_seqs, num_tokens]: [i32; 2],
        starts: DevicePtr,
        step: impl Fn(&Self) -> Result<()>,
        copy: impl Fn(&SavedSlots) -> Result<()>,
    ) -> Result<()> {
        if parts.is_empty() {
            return step(&Self {
                first_token: 0,
                num_tokens,
                first_seq: 0,
                num_seqs,
                starts,
                save: None,
            });
        }
        for part in parts {
            step(part)?;
            if let Some(slots) = &part.save {
                copy(slots)?;
            }
        }
        Ok(())
    }
}

/// The tokens and sequences of a part, and the state saved behind it.
type PartRange = (Range<i32>, Range<usize>, Option<SavedSlots>);

/// The parts of the tokens `window` of a pass whose sequences begin at `query_starts`, or none if it
/// saves no state. They count tokens and sequences from the first ones of the window, where the
/// buffers and lists of its steps begin. Appends the query starts of each to `starts`.
fn parts_of(
    query_starts: &[i32],
    saves: &[StateSave],
    window: Range<i32>,
    starts: &mut Vec<i32>,
) -> Vec<PartRange> {
    let mut parts = Vec::new();
    let mut from = window.start;
    let seq_at = |token: i32| query_starts.partition_point(|&q| q <= token) - 1;
    let inside = saves
        .iter()
        .filter(|s| window.start < s.rows && s.rows <= window.end);
    let mut stops: Vec<_> = inside.map(|s| (s.rows, Some(s.slots))).collect();
    if stops.last().is_some_and(|&(rows, _)| rows < window.end) {
        stops.push((window.end, None));
    }
    for (to, save) in stops {
        let seqs = seq_at(from)..seq_at(to - 1) + 1;
        starts.extend(
            query_starts[seqs.clone()]
                .iter()
                .map(|&q| q.max(from) - from),
        );
        starts.push(to - from);
        let before = seq_at(window.start);
        parts.push((
            from - window.start..to - window.start,
            seqs.start - before..seqs.end - before,
            save,
        ));
        from = to;
    }
    parts
}

/// The states the next prompt pass saves, and the query starts of its parts.
pub struct SplitSavePlan {
    device: DeviceBuffer,
    host: PinnedBuf<i32>,
    query_starts: Vec<i32>,
    saves: Vec<StateSave>,
}

impl SplitSavePlan {
    pub fn alloc(
        sess: &Session,
        max_tokens: usize,
        max_batch: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        // States lie at least a block of tokens apart, so this holds the starts of every plan.
        let ints = max_tokens + max_batch.max(16);
        Ok(Self {
            device: sess.alloc_zeroed(ints * 4, stream)?,
            host: PinnedBuf::filled(ints, 0)?,
            query_starts: Vec::new(),
            saves: Vec::new(),
        })
    }

    /// Plans `saves`, `(active slot, prefix slot, rows)` in the order of their rows, for a pass whose
    /// sequences begin at `query_starts`. The last entry there is the number of tokens.
    pub fn set(
        &mut self,
        pool: &HybridGdnPool,
        saves: &[(i32, i32, i32)],
        query_starts: &[i32],
    ) -> Result<()> {
        self.clear();
        let num_tokens = query_starts.last().copied().unwrap_or(0);
        let mut before = 0;
        for &(active, prefix, rows) in saves {
            ensure!(
                before < rows && rows < num_tokens,
                "split save after {rows} of {num_tokens} tokens, the one before it after {before}"
            );
            before = rows;
            let slots = SavedSlots {
                logical: (active as usize, prefix as usize),
                physical: pool.snapshot_slots(active, prefix)?,
            };
            self.saves.push(StateSave { rows, slots });
        }
        self.query_starts.extend_from_slice(query_starts);
        Ok(())
    }

    pub fn clear(&mut self) {
        self.saves.clear();
        self.query_starts.clear();
    }

    /// Uploads the planned saves as the parts of each window, the consecutive token ranges of the pass
    /// that run on their own and stop at `ends`. A window that saves nothing has none.
    pub fn take<const N: usize>(
        &mut self,
        ends: [i32; N],
        stream: OnecatStream,
    ) -> Result<[Vec<RecurrentPart>; N]> {
        let mut starts = Vec::new();
        let mut from = 0;
        let ranges = ends.map(|end| {
            let window = from..end;
            from = end;
            parts_of(&self.query_starts, &self.saves, window, &mut starts)
        });
        self.clear();
        if !starts.is_empty() {
            ensure!(
                starts.len() <= self.host.len(),
                "split save of {} query starts",
                starts.len()
            );
            self.host[..starts.len()].copy_from_slice(&starts);
            self.device
                .copy_from_host_slice(&self.host[..starts.len()], stream)?;
        }
        let mut at = 0;
        Ok(ranges.map(|parts| {
            let part = |(tokens, seqs, save): PartRange| {
                let starts = DevicePtr::from_buf_offset(&self.device, at * 4);
                at += seqs.len() + 1;
                RecurrentPart {
                    first_token: tokens.start,
                    num_tokens: tokens.end - tokens.start,
                    first_seq: seqs.start as i32,
                    num_seqs: seqs.len() as i32,
                    starts,
                    save,
                }
            };
            parts.into_iter().map(part).collect()
        }))
    }
}

#[cfg(test)]
#[path = "split_save_tests.rs"]
mod tests;

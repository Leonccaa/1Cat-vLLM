// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Whole segments outside the active floor. An idle segment can become
//! one checkpoint or replenish all owners' KV free lists.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;

use super::{Budget, History};
use crate::layout::{Layout, MAX_BYTES, largest_fit};
use crate::store::PageShape;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateSegment {
    pub(crate) first: usize,
    pub(crate) pages: usize,
    pub(crate) page_bytes: usize,
    pub(crate) state_bytes: usize,
}

impl StateSegment {
    /// In a plan, the first segment describes the entire elastic tail.
    pub fn count(self, pages: usize) -> usize {
        (pages - self.first) / self.pages
    }

    /// Split a piece at layer boundaries without staging the entire state.
    pub(crate) fn visit<P: 'static>(
        self,
        source: &dyn crate::snapshot::SnapshotSource<P>,
        mut at: usize,
        len: usize,
        mut f: impl FnMut(Range<usize>, &mut [u8]),
    ) -> crate::snapshot::CopyResult<()> {
        let width = self.pages * self.page_bytes;
        let mut done = 0;
        while done < len {
            let start = self.first * self.page_bytes + at % width;
            let n = (len - done).min(width - at % width);
            source.mapped_range(at / width, start..start + n, &mut |ram| {
                f(done..done + n, ram)
            })?;
            at += n;
            done += n;
        }
        Ok(())
    }

    /// In state byte order, one contiguous host range per layer touched.
    /// The final layer may end partway through a page.
    pub fn ranges(self) -> impl Iterator<Item = (usize, Range<usize>)> {
        let start = self.first * self.page_bytes;
        let width = self.pages * self.page_bytes;
        (0..self.state_bytes)
            .step_by(width)
            .enumerate()
            .map(move |(layer, at)| (layer, start..start + width.min(self.state_bytes - at)))
    }
}

impl Layout {
    /// Per-rank payload, including the state already paid for in the mapping.
    pub fn snapshot_capacity(
        &self,
        blocks: u64,
        pages: u64,
        room: u64,
        state: u64,
    ) -> (u64, Option<StateSegment>) {
        let ordinary = self.snapshot_payload(room, state);
        let g = &self.geometry;
        let needed = state.div_ceil(g.page_bytes());
        let spare = pages.saturating_sub(g.local_blocks(blocks));
        if needed == 0 || needed > spare || g.index_block_bytes() == 0 {
            return (ordinary, None);
        }
        // Each distinct endpoint needs at least one index record. These
        // always live in ordinary slabs, even for a mapped checkpoint.
        let Ok(index) = PageShape::new(g.index_block_bytes() as usize, 1) else {
            return (ordinary, None);
        };
        let count = largest_fit(spare / needed, |n| {
            let bytes = index.packed_bytes(n);
            bytes <= room as u128
                && bytes as u64
                    + self.snapshot_metadata(bytes as u64, state)
                    + self.mapped_metadata(n)
                    <= room
        });
        let slabs = self.slab_capacity(room - self.mapped_metadata(count), state);
        let payload = slabs + count * state;
        if count == 0 || payload <= ordinary {
            return (ordinary, None);
        }
        (
            payload,
            Some(StateSegment {
                first: (pages - count * needed) as usize,
                pages: needed as usize,
                page_bytes: g.page.total() as usize,
                state_bytes: state as usize,
            }),
        )
    }
}

pub(super) struct Loan {
    states: PageShape,
    indices: PageShape,
    segment: StateSegment,
    idle: VecDeque<usize>,
    taken: HashMap<u64, usize>,
}

impl History {
    /// Size the directory for the full payload. A mapped checkpoint is already
    /// charged in the arena, so only its metadata comes out of the remaining RAM.
    pub fn from_layout(
        layout: &Layout,
        blocks: u64,
        pages: u64,
        state: u64,
        host_bytes: u64,
    ) -> Option<Self> {
        let g = &layout.geometry;
        g.validate().ok()?;
        pages.checked_sub(g.local_blocks(blocks))?;
        let arena = layout.host(blocks, pages).ok()?.total();
        let room = (host_bytes / g.tp).checked_sub(arena)?;
        if state == 0 || state > MAX_BYTES || host_bytes > MAX_BYTES {
            return None;
        }
        let (payload, segment) = layout.snapshot_capacity(blocks, pages, room, state);
        let budget = Budget {
            pages_per_owner: pages as usize,
            state_bytes: (state * g.tp) as usize,
            index_bytes: (g.index_block_bytes() * g.tp) as usize,
            prefix_bytes: (payload * g.tp) as usize,
        };
        Self::new_with_segment(g.tp as usize, budget, segment)
    }

    /// Use the same layout decision as the rank-local stores.
    pub fn new_with_segment(tp: usize, b: Budget, segment: Option<StateSegment>) -> Option<Self> {
        let Some(segment) = segment else {
            return Self::new(tp, b);
        };
        let n = b.pages_per_owner;
        if segment.first >= n
            || !(n - segment.first).is_multiple_of(segment.pages)
            || segment.state_bytes * tp != b.state_bytes
        {
            return None;
        }
        let lent = segment.count(n) * b.state_bytes;
        // Only the pageable part can contain index records.
        let mut history = Self::new(
            tp,
            Budget {
                prefix_bytes: b.prefix_bytes.checked_sub(lent)?,
                ..b
            },
        )?;
        history.budget = b;
        for shard in &mut history.owners {
            shard.free.drain(..n - segment.first);
        }
        history.loan = Some(Loan {
            states: PageShape::new(segment.state_bytes, 1).ok()?,
            indices: PageShape::new(b.index_bytes / tp, 1).ok()?,
            idle: (segment.first..n).step_by(segment.pages).collect(),
            taken: HashMap::new(),
            segment,
        });
        Some(history)
    }

    pub fn loaned_pages(&self) -> usize {
        self.loan
            .as_ref()
            .map_or(0, |l| l.taken.len() * l.segment.pages * self.owners.len())
    }

    pub(super) fn idle_pages(&self) -> usize {
        self.loan
            .as_ref()
            .map_or(0, |l| l.idle.len() * l.segment.pages * self.owners.len())
    }

    /// Only on an empty free stack. Once converted, even a released KV
    /// page could have a device binding in flight. Never lend it back.
    pub(super) fn grow_kv(&mut self) -> Option<()> {
        let loan = self.loan.as_mut()?;
        let first = loan.idle.pop_front()?;
        // This segment is now KV on all owners. Keep the pageable cap
        // unchanged and stop advertising its state in the snapshot budget.
        self.budget.prefix_bytes -= self.budget.state_bytes;
        for shard in &mut self.owners {
            shard
                .free
                .extend((first as i32..(first + loan.segment.pages) as i32).rev());
        }
        Some(())
    }

    pub fn pageable_bytes(&self) -> usize {
        let b = self.budget;
        let count = self
            .loan
            .as_ref()
            .map_or(0, |l| l.idle.len() + l.taken.len());
        b.prefix_bytes - count * b.state_bytes
    }

    /// Simulate the exact survivors before evicting anything. An existing
    /// state never changes its placement to make room for the new one.
    pub(super) fn placement(
        &self,
        states: usize,
        indices: usize,
        keep: Option<&[u64]>,
    ) -> Option<bool> {
        let b = self.budget;
        let Some(loan) = &self.loan else {
            let size = states * b.state_bytes + indices * b.index_bytes;
            return (size <= b.prefix_bytes).then_some(false);
        };
        let mapped = keep.map_or(loan.taken.len(), |keys| {
            keys.iter()
                .filter(|k| loan.taken.contains_key(&self.endpoints[k].state))
                .count()
        });
        let cap = self.pageable_bytes() / self.rank_mask.count_ones() as usize;
        let room = (cap as u128).checked_sub(loan.indices.packed_bytes(indices as u64))?;
        let regular = states - mapped;
        if loan.states.packed_bytes(regular as u64) <= room {
            return Some(false);
        }
        (mapped < loan.taken.len() + loan.idle.len()
            && loan.states.packed_bytes((regular - 1) as u64) <= room)
            .then_some(true)
    }

    pub(super) fn place_state(&mut self, state: u64) -> Option<()> {
        let loan = self.loan.as_mut()?;
        let first = loan.idle.pop_back()?;
        loan.taken.insert(state, first);
        Some(())
    }

    pub fn state_segment(&self, state: u64) -> Option<StateSegment> {
        let loan = self.loan.as_ref()?;
        Some(StateSegment {
            first: *loan.taken.get(&state)?,
            ..loan.segment
        })
    }

    pub(super) fn return_segment(&mut self, state: u64) {
        if let Some(loan) = &mut self.loan
            && let Some(first) = loan.taken.remove(&state)
        {
            loan.idle.push_back(first);
        }
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! One state may occupy the unused tail of every rank's existing KV mapping.
//! The normal allocator takes pages at the other end of the free list.

use std::ops::Range;

use super::{Budget, History};
use crate::layout::{Layout, MAX_BYTES};
use crate::store::PageShape;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateSegment {
    first: usize,
    pages: usize,
    page_bytes: usize,
    state_bytes: usize,
}

impl StateSegment {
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

pub(super) struct Loan {
    states: PageShape,
    indices: PageShape,
    segment: StateSegment,
    state: Option<u64>,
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
        let spare = pages.checked_sub(g.local_blocks(blocks))?;
        let arena = layout.host(blocks, pages).ok()?.total();
        let room = (host_bytes / g.tp).checked_sub(arena)?;
        if state == 0 || state > MAX_BYTES || host_bytes > MAX_BYTES {
            return None;
        }
        let needed = state.div_ceil(g.page_bytes());
        let ordinary = layout.snapshot_payload(room, state);
        let payload = if needed <= spare {
            layout.snapshot_payload(room + state, state)
        } else {
            ordinary
        };
        let budget = Budget {
            pages_per_owner: pages as usize,
            state_bytes: (state * g.tp) as usize,
            index_bytes: (g.index_block_bytes() * g.tp) as usize,
            prefix_bytes: (payload * g.tp) as usize,
        };
        let mut history = Self::new(g.tp as usize, budget)?;
        if payload > ordinary {
            history.loan = Some(Loan {
                states: PageShape::new(state as usize, 1).ok()?,
                indices: PageShape::new(g.index_block_bytes() as usize, g.layers() as usize)
                    .ok()?,
                state: None,
                segment: StateSegment {
                    first: (pages - needed) as usize,
                    pages: needed as usize,
                    page_bytes: g.page.total() as usize,
                    state_bytes: state as usize,
                },
            });
        }
        Some(history)
    }

    /// Across all ranks, excluding bytes already in the mapped arena.
    pub fn pageable_bytes(&self) -> usize {
        self.budget.prefix_bytes - usize::from(self.loan.is_some()) * self.budget.state_bytes
    }

    /// None if the next save cannot fit. Otherwise, does it need the mapped state?
    pub(super) fn placement(&self, states: usize, indices: usize) -> Option<bool> {
        let b = self.budget;
        let Some(loan) = &self.loan else {
            let size = states * b.state_bytes + indices * b.index_bytes;
            return (size <= b.prefix_bytes).then_some(false);
        };
        let cap = self.pageable_bytes() / self.rank_mask.count_ones() as usize;
        let room = (cap as u128).checked_sub(loan.indices.packed_bytes(indices as u64))?;
        if loan.states.packed_bytes(states as u64) <= room {
            return Some(false);
        }
        if loan.states.packed_bytes((states - 1) as u64) > room {
            return None;
        }
        if loan.state.is_some() {
            return Some(true);
        }
        // Test every owner before taking a single page. Leave fragmented tails alone.
        let end = self.budget.pages_per_owner as i32;
        let tail = (loan.segment.first as i32..end).rev();
        for shard in &self.owners {
            if !shard
                .free
                .iter()
                .take(loan.segment.pages)
                .copied()
                .eq(tail.clone())
            {
                return None;
            }
        }
        Some(true)
    }

    pub(super) fn place_state(&mut self, state: u64) {
        // make_room checked the tail, or the previous loan was just returned.
        // Eviction can only append free KV pages at the opposite end.
        if let Some(loan) = &mut self.loan
            && loan.state.is_none()
        {
            for shard in &mut self.owners {
                // Remove the bottom of the stack in time proportional to the loan.
                for i in (0..loan.segment.pages).rev() {
                    shard.free.swap_remove(i);
                }
            }
            loan.state = Some(state);
        }
    }

    pub fn state_segment(&self, state: u64) -> Option<StateSegment> {
        let loan = self.loan.as_ref()?;
        (loan.state == Some(state)).then_some(loan.segment)
    }

    pub(super) fn return_segment(&mut self, state: u64) {
        if let Some(loan) = &mut self.loan
            && loan.state == Some(state)
        {
            for shard in &mut self.owners {
                // Undo swap_remove even if active allocations changed the stack length.
                let tail = loan.segment.first..self.budget.pages_per_owner;
                for (i, page) in tail.rev().enumerate() {
                    let end = shard.free.len();
                    shard.free.push(page as i32);
                    shard.free.swap(i, end);
                }
            }
            loan.state = None;
        }
    }
}

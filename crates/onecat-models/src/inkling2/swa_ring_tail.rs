// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Window snapshots taken after the fact: the tail `[tokens - W, tokens)` of a slot whose ring
//! has already moved on (an answer that just ended), copied before the slot is released.

use std::sync::atomic::Ordering;

use anyhow::Result;
use onecat_ops::OnecatStream;

use super::{SwaRingManager, copy_kv_blocks_d2d, live_tail_block_range, ring_tail_runs};

/// Ring runs `(ring_block, tail_offset, count)` of one window tail.
pub(crate) type TailRuns = [(usize, usize, usize); 2];

impl SwaRingManager {
    /// Ring of `slot`, or, when `slot` is an MTP candidate whose round was never synced (every
    /// row of it finished), the ring of that round's pre-round slot, which the verify wrote.
    fn ring_of(&self, slot: i32) -> Option<usize> {
        if slot < 0 || slot == self.dummy_state_slot {
            return None;
        }
        if let Some(r) = self.slot_to_ring.get(slot as usize).copied().flatten() {
            return Some(r);
        }
        self.last_mtp_slots
            .iter()
            .find(|(_, _, cands)| cands.contains(&slot))
            .and_then(|&(old, _, _)| self.slot_to_ring.get(old as usize).copied().flatten())
    }

    /// Slot mapping staged by the last verify / capture staging (`n` tokens).
    pub(crate) fn staged_slots(&self, n: usize) -> &[i32] {
        &self.h_slot_mapping[..n.min(self.h_slot_mapping.len())]
    }

    /// First snapshot block of prefix slot `slot`.
    pub(crate) fn prefix_base(&self, slot: i32) -> Option<usize> {
        self.prefix_slot_index(slot).map(|p| p * self.tail_blocks)
    }

    /// Ring runs `(ring_block, tail_offset, count)` of the window tail ending at `tokens` of
    /// `src_active` (as `save_prefix_tails_at` copies them).
    pub(crate) fn tail_runs_at(&self, src_active: i32, tokens: usize) -> Result<Option<TailRuns>> {
        let Some(ring) = self.ring_of(src_active) else {
            return Ok(None);
        };
        let (start_blk, count) = live_tail_block_range(
            tokens,
            self.max_swa_window,
            self.block_size,
            self.tail_blocks,
        )?;
        Ok(Some(ring_tail_runs(
            ring * self.ring_blocks,
            self.ring_blocks,
            start_blk,
            count,
        )))
    }

    /// `(snapshot base, runs)` of a restore of `src_prefix` into `dst_active`, once
    /// `restore_prefix_tails` has bound the ring.
    pub(crate) fn restore_runs(
        &self,
        src_prefix: i32,
        dst_active: i32,
    ) -> Result<Option<(usize, TailRuns)>> {
        let Some(p_idx) = self.prefix_slot_index(src_prefix) else {
            return Ok(None);
        };
        let Some(runs) = self.tail_runs_at(
            dst_active,
            self.prefix_seq_len[p_idx].load(Ordering::Relaxed),
        )?
        else {
            return Ok(None);
        };
        Ok(Some((p_idx * self.tail_blocks, runs)))
    }

    /// Copies, for each `(src_active, dst_prefix, tokens)`, the window tail ending at `tokens`
    /// into the snapshot slot. `tokens` is block aligned and at most one block plus one verify
    /// behind what the ring wrote, far inside the ring's slack.
    pub(crate) fn save_prefix_tails_at(
        &mut self,
        saves: &[(i32, i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_active, dst_prefix, tokens) in saves {
            let Some(p_idx) = self.prefix_slot_index(dst_prefix) else {
                continue;
            };
            let pgen = self.bump_gen();
            self.prefix_gen[p_idx] = pgen;
            self.prefix_valid[p_idx].store(false, Ordering::Relaxed);
            let Some(src_ring) = self.ring_of(src_active) else {
                tracing::warn!(src_active, dst_prefix, "SWA tail save: slot has no ring");
                continue;
            };
            let seq_len = tokens.max(0) as usize;
            let (start_blk, count) = live_tail_block_range(
                seq_len,
                self.max_swa_window,
                self.block_size,
                self.tail_blocks,
            )?;
            let runs = ring_tail_runs(
                src_ring * self.ring_blocks,
                self.ring_blocks,
                start_blk,
                count,
            );
            let dst_base = p_idx * self.tail_blocks;
            if let Some(ref prefix_arena) = self.prefix_arena {
                for (ring_phys, snap_off, len) in runs {
                    copy_kv_blocks_d2d(
                        &self.arena,
                        ring_phys,
                        prefix_arena,
                        dst_base + snap_off,
                        len,
                        stream,
                    )?;
                }
            }
            self.prefix_seq_len[p_idx].store(seq_len, Ordering::Relaxed);
            self.prefix_valid[p_idx].store(true, Ordering::Relaxed);
        }
        Ok(())
    }
}

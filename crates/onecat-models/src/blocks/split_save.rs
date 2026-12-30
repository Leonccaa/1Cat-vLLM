// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One prompt pass that saves the recurrent state as it stood after its first `rows` tokens: each
//! recurrent step runs its two parts one after the other, everything else runs once over all tokens.

use anyhow::{Result, ensure};
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, PinnedBuf, Session};

use super::HybridGdnPool;

#[derive(Debug, Clone, Copy)]
pub struct SplitSave {
    rows: i32,
    /// `(active, prefix)` slots as the scheduler numbers them, and in the GDN pool's buffers.
    pub logical: (usize, usize),
    pub physical: (usize, usize),
    /// `[0, rows, 0, num_tokens - rows]` on the GPU: the query starts of the two parts.
    starts: DevicePtr,
}

impl SplitSave {
    /// The number of the pass's tokens after which the state is saved.
    pub fn rows(&self) -> i32 {
        self.rows
    }

    /// Runs `step(first token, tokens, query starts)` over the whole pass, or over its two parts with
    /// `copy` between them.
    pub fn run(
        split: Option<&Self>,
        num_tokens: i32,
        starts: DevicePtr,
        step: impl Fn(i32, i32, DevicePtr) -> Result<()>,
        copy: impl FnOnce(&Self) -> Result<()>,
    ) -> Result<()> {
        let Some(s) = split else {
            return step(0, num_tokens, starts);
        };
        step(0, s.rows, s.starts)?;
        copy(s)?;
        step(s.rows, num_tokens - s.rows, s.starts.byte_add(8))
    }
}

/// The split the next prompt pass makes, and its query starts.
pub struct SplitSavePlan {
    device: DeviceBuffer,
    host: PinnedBuf<i32>,
    next: Option<SplitSave>,
}

impl SplitSavePlan {
    pub fn alloc(sess: &Session, stream: OnecatStream) -> Result<Self> {
        Ok(Self {
            device: sess.alloc_zeroed(4 * 4, stream)?,
            host: PinnedBuf::filled(4, 0)?,
            next: None,
        })
    }

    pub fn set(
        &mut self,
        pool: &HybridGdnPool,
        [active, prefix]: [i32; 2],
        rows: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows < num_tokens,
            "split save after {rows} of {num_tokens} tokens"
        );
        let physical = pool.snapshot_slots(active, prefix)?;
        self.host.copy_from_slice(&[0, rows, 0, num_tokens - rows]);
        self.device.copy_from_host_slice(&self.host[..], stream)?;
        self.next = Some(SplitSave {
            rows,
            logical: (active as usize, prefix as usize),
            physical,
            starts: DevicePtr::from_buf(&self.device),
        });
        Ok(())
    }

    pub fn take(&mut self) -> Option<SplitSave> {
        self.next.take()
    }

    /// `split` as the part of the pass that starts at token `first` and holds `tokens` tokens makes
    /// it. The state has to be saved inside that part.
    pub fn rebase(
        &mut self,
        split: SplitSave,
        first: i32,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<SplitSave> {
        let starts = part_starts(split.rows, first, tokens)?;
        let rows = starts[1];
        self.host.copy_from_slice(&starts);
        self.device.copy_from_host_slice(&self.host[..], stream)?;
        Ok(SplitSave {
            rows,
            starts: DevicePtr::from_buf(&self.device),
            ..split
        })
    }
}

/// The query starts of the two parts of the part `[first, first + tokens)` of a pass that saves its
/// state after `rows` tokens.
fn part_starts(rows: i32, first: i32, tokens: i32) -> Result<[i32; 4]> {
    let local = rows - first;
    ensure!(
        local > 0 && local < tokens,
        "split save after {rows} is outside the part [{first}, {first} + {tokens})"
    );
    Ok([0, local, 0, tokens - local])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_later_part_saves_at_its_own_row_and_refuses_a_save_outside_of_it() {
        assert_eq!(part_starts(2032, 1024, 1024).unwrap(), [0, 1008, 0, 16]);
        for rows in [1024, 2048, 16] {
            assert!(part_starts(rows, 1024, 1024).is_err(), "{rows}");
        }
    }
}

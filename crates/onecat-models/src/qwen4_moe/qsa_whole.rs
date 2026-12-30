// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Long prompt passes on a sharded QSA index.
//!
//! With the index spread over the ranks every rank has to list its best pages for every row of a
//! pass, and the lists are exchanged and merged. With whole rows a rank picks the pages of its own
//! rows alone. A prompt pass has thousands of rows and one sequence or a few, so before it scores,
//! the ranks put those sequences' index together in the workspace, and the pass goes on as on a
//! replicated index.
//!
//! `embedding_lookup_fp16` takes this rank's rows of the pages in the order of the block table, the
//! all-gather puts the ranks' parts one behind the other, and a table that is made once tells the
//! scorer where group `g` of page `i` lies.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQsaScorerDesc, OnecatStream,
    Session,
};
use onecat_plan::{QsaIndexLayout, QsaIndexMode};

use crate::blocks::require_comm;

use super::shared::Qwen4ExecView;

/// Rows of the index a page.
const GROUPS: usize = 4;

/// The ranks' parts are cut to a multiple of this many pages, for each of which there is a table.
const STEP: usize = 2048;

/// Most pages of a pass whose index is put together: 262,144 tokens, 20 MiB of the workspace.
const MOST_PAGES: usize = 16_384;

const ALIGN: usize = 256;

pub(super) struct WholeIndex {
    /// For every part size: the row of group `g` of page `i`, `[pages, GROUPS]`.
    tables: DeviceBuffer,
    ranks: usize,
    dim: usize,
}

/// Where the table for parts of `steps * STEP` pages begins, in entries.
fn table_offset(steps: usize) -> usize {
    GROUPS * STEP * (steps * (steps - 1) / 2)
}

/// Rows of `dim` numbers, by group and page, once the parts of `ranks` ranks of `pages` pages each
/// lie one behind the other.
fn row_of(group: usize, page: usize, pages: usize, ranks: usize) -> usize {
    let own = GROUPS / ranks;
    (group % ranks) * pages * own + page * own + group / ranks
}

/// The pages of a rank's part, if putting the index together is worth it for a pass of `rows` rows
/// over sequences with room for `pages` pages. On four V100s listing for all rows, exchanging and
/// merging take 0.2 us a row and layer more than whole rows do, and putting 3,600 pages together
/// takes 80 us, most of it the all-gather.
fn part_pages(rows: usize, pages: usize) -> Option<usize> {
    let worth = pages <= MOST_PAGES && rows * 16 >= 4800 + pages;
    worth.then(|| pages.max(1).next_multiple_of(STEP))
}

impl WholeIndex {
    /// `None` when the index is not spread over ranks as FP16 rows.
    pub(super) fn alloc(
        sess: &Session,
        index: &QsaIndexLayout,
        dim: usize,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let ranks = index.shards().0;
        if index.mode() != QsaIndexMode::ShardedFp16
            || !matches!(ranks, 2 | 4)
            || index.rows_per_block() * ranks != GROUPS
        {
            return Ok(None);
        }
        let mut host = Vec::with_capacity(table_offset(MOST_PAGES / STEP + 1));
        for steps in 1..=MOST_PAGES / STEP {
            for page in 0..steps * STEP {
                host.extend((0..GROUPS).map(|g| row_of(g, page, steps * STEP, ranks) as i32));
            }
        }
        let tables = sess.alloc_buffer(host.len() * size_of::<i32>())?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&tables), &host, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(Some(Self { tables, ranks, dim }))
    }
}

impl Qwen4ExecView<'_> {
    /// Puts the index of a prompt pass together at the end of the workspace. Returns the scorer's
    /// input for it and what is left of the workspace; `None` if the pass is better off on the
    /// shards. The shape of the pass alone decides, so all ranks do the same.
    pub(super) fn whole_index(
        &self,
        comm: Option<&Comm>,
        scorer: &OnecatQsaScorerDesc,
        num_seqs: i32,
        (ws_ptr, ws_bytes): (DeviceMutPtr, usize),
        stream: OnecatStream,
    ) -> Result<Option<(OnecatQsaScorerDesc, usize)>> {
        let Some(whole) = &self.shared.whole_index else {
            return Ok(None);
        };
        let pages = num_seqs.max(0) as usize * scorer.max_pages.max(0) as usize;
        let Some(part) = part_pages(scorer.num_rows.max(0) as usize, pages) else {
            return Ok(None);
        };
        let numbers = part * (GROUPS / whole.ranks) * whole.dim;
        let part_bytes = (numbers * 2).next_multiple_of(ALIGN);
        let taken = part_bytes * (1 + whole.ranks);
        if ws_bytes < 2 * taken {
            return Ok(None);
        }
        let left = (ws_bytes - taken) / ALIGN * ALIGN;
        let own = ws_ptr.byte_add(left);
        let all = own.byte_add(part_bytes);
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_raw(scorer.block_table.cast()),
            DevicePtr::from_raw(scorer.k_idx_cache),
            own,
            pages as i32,
            (numbers / part) as i32,
            i32::MAX,
            stream,
        )?;
        ops_comm::all_gather(
            require_comm(comm, "sharded QSA index")?,
            own.as_const(),
            all,
            numbers,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let table = table_offset(part / STEP) * size_of::<i32>();
        let scorer = OnecatQsaScorerDesc {
            k_idx_cache: all.as_const().as_ptr(),
            block_table: DevicePtr::from_buf_offset(&whole.tables, table).as_typed_ptr::<i32>(),
            page_size: 1,
            max_pages: scorer.max_pages * GROUPS as i32,
            ..*scorer
        };
        Ok(Some((scorer, left)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_of_a_part_is_named_once() {
        for ranks in [2usize, 4] {
            let pages = 5;
            let mut seen = vec![false; ranks * pages * (GROUPS / ranks)];
            for page in 0..pages {
                for group in 0..GROUPS {
                    let row = row_of(group, page, pages, ranks);
                    // A rank holds group g if g % ranks is its number, its groups in order.
                    let own = GROUPS / ranks;
                    assert_eq!(row / (pages * own), group % ranks);
                    assert_eq!(row % (pages * own), page * own + group / ranks);
                    assert!(!std::mem::replace(&mut seen[row], true));
                }
            }
            assert!(seen.into_iter().all(|s| s));
        }
    }

    #[test]
    fn the_tables_lie_one_behind_the_other() {
        assert_eq!(table_offset(1), 0);
        for steps in 1..=MOST_PAGES / STEP {
            let next = table_offset(steps) + GROUPS * steps * STEP;
            assert_eq!(table_offset(steps + 1), next);
        }
    }

    #[test]
    fn only_passes_with_many_rows_put_the_index_together() {
        // A chunk of 4,096 rows anywhere in a prompt of 262,144 tokens.
        assert_eq!(part_pages(4096, 256), Some(2048));
        assert_eq!(part_pages(4096, 2049), Some(4096));
        assert_eq!(part_pages(4096, 16_384), Some(16_384));
        assert_eq!(part_pages(4096, 16_385), None);
        // A round, and a short turn of a long conversation.
        assert_eq!(part_pages(256, 32 * 2800), None);
        assert_eq!(part_pages(256, 100), None);
        assert_eq!(part_pages(500, 6000), None);
        assert_eq!(part_pages(600, 2800), Some(4096));
    }
}

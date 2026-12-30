// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! How the ranks of a tensor-parallel group share one picture batch.
//!
//! The tower's weights are whole on every rank, so each rank runs all layers for a range of the
//! patches and only the attention needs the others: keys and values are gathered in every layer,
//! the projected embeddings once at the end. A row's arithmetic does not depend on the range it is
//! computed in, so the result has the bits of a run on one GPU.

use std::sync::OnceLock;

use onecat_ops::{Comm, query_backend_info};

use crate::preprocess::PreparedVisionBatch;
use crate::tower_types::VisionTowerConfig;

/// Shares start on a multiple of this many patches: whole merge groups of any merge size in use.
const SHARE_ALIGN: usize = 32;

/// Below this many patches the exchange costs about as much as the split saves.
const MIN_SPLIT_PATCHES: usize = 512;

const MAX_SPLIT_RANKS: usize = 8;

/// Patches that equal shares can add to a batch, at most.
pub(crate) const SPLIT_SLACK_ROWS: usize = SHARE_ALIGN * MAX_SPLIT_RANKS;

/// The patches `[first, first + rows)` of a batch that this rank runs. All ranks exchange `stride`,
/// and a rank's rows have to begin at `rank * stride`, so every rank needs some (`splits`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PatchShare {
    pub first: usize,
    pub rows: usize,
    pub stride: usize,
}

impl PatchShare {
    pub(crate) fn whole(total: usize) -> Self {
        Self {
            first: 0,
            rows: total,
            stride: total,
        }
    }

    pub(crate) fn of(total: usize, rank: usize, world: usize) -> Self {
        let stride = total.div_ceil(world).next_multiple_of(SHARE_ALIGN);
        let first = (rank * stride).min(total);
        Self {
            first,
            rows: stride.min(total - first),
            stride,
        }
    }
}

/// Whether the last rank has rows. Eight ranks can cover a small batch without it: 520 patches make
/// shares of 96, and two of them stay empty.
fn all_have_work(total: usize, world: usize) -> bool {
    PatchShare::of(total, world - 1, world).rows > 0
}

/// Whether the batch can be split at all, and is worth it.
pub(crate) fn splits(cfg: &VisionTowerConfig, batch: &PreparedVisionBatch, world: usize) -> bool {
    (2..=MAX_SPLIT_RANKS).contains(&world)
        && batch.merge_grouped
        && SHARE_ALIGN.is_multiple_of(cfg.merge_size * cfg.merge_size)
        && matches!(cfg.head_dim, 64 | 72 | 80 | 96 | 128)
        && batch.total_patches >= MIN_SPLIT_PATCHES
        && all_have_work(batch.total_patches, world)
        && batch.total_patches >= 64 * batch.num_images
}

/// Whether this backend has the attention kernel for a range of rows: only Volta does.
fn has_rows_kernel() -> bool {
    static VOLTA: OnceLock<bool> = OnceLock::new();
    *VOLTA.get_or_init(|| query_backend_info().is_ok_and(|b| b.max_sm <= 70))
}

/// The group to split `batch` over, if it is to be split.
pub(crate) fn split_group<'a>(
    cfg: &VisionTowerConfig,
    batch: &PreparedVisionBatch,
    comm: Option<&'a Comm>,
) -> Option<&'a Comm> {
    comm.filter(|c| {
        c.has_nvlink_p2p()
            && has_rows_kernel()
            && splits(cfg, batch, c.world_size().max(0) as usize)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_cover_the_batch_once_in_whole_merge_groups() {
        for world in [2usize, 4, 8] {
            for total in (512..2200).step_by(4).chain([4096, 9216, 16384]) {
                let mut next = 0;
                for rank in 0..world {
                    let s = PatchShare::of(total, rank, world);
                    assert_eq!(s.first, next, "{total} patches, rank {rank} of {world}");
                    assert!(s.first == total || s.first == rank * s.stride);
                    assert_eq!(s.first % 4, 0);
                    assert!(s.rows <= s.stride);
                    next += s.rows;
                }
                assert_eq!(next, total);
                let s = PatchShare::of(total, 0, world);
                assert!(s.stride * world <= total + SPLIT_SLACK_ROWS);
            }
        }
    }

    #[test]
    fn a_split_batch_has_work_for_every_rank_where_the_exchange_expects_it() {
        for world in [2usize, 4, 8] {
            for total in (MIN_SPLIT_PATCHES..5000).step_by(4) {
                if !all_have_work(total, world) {
                    assert_eq!(world, 8, "{total} patches");
                    continue;
                }
                for rank in 0..world {
                    let s = PatchShare::of(total, rank, world);
                    assert!(s.rows > 0 && s.first == rank * s.stride, "{total}, {rank}");
                }
            }
        }
        assert!(all_have_work(512, 8) && !all_have_work(520, 8));
    }

    #[test]
    fn one_rank_runs_everything() {
        let s = PatchShare::whole(777);
        assert_eq!((s.first, s.rows, s.stride), (0, 777, 777));
    }
}

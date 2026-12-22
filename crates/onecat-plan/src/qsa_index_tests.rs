// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::QsaIndexMode::{ReplicatedFp16, ShardedFp16, ShardedInt8};
use super::*;

fn layout(mode: QsaIndexMode, tp: usize) -> QsaIndexLayout {
    QsaIndexLayout::new(mode, tp, tp - 1, 16, 128).unwrap()
}

#[test]
fn bytes_per_block_and_rank() {
    for (mode, tp, bytes) in [
        (ReplicatedFp16, 1, 1024),
        (ReplicatedFp16, 2, 1024),
        (ReplicatedFp16, 4, 1024),
        (ShardedFp16, 2, 512),
        (ShardedFp16, 4, 256),
        (ShardedInt8, 2, 264),
        (ShardedInt8, 4, 132),
    ] {
        assert_eq!(layout(mode, tp).block_bytes(), bytes, "{mode:?} TP{tp}");
    }
    // The replicated formula also covers geometries the shards do not.
    let other = QsaIndexLayout::new(ReplicatedFp16, 8, 3, 32, 64).unwrap();
    assert_eq!(other.block_bytes(), 8 * 64 * 2);
    assert_eq!(other.shards(), (1, 0));
}

/// Every group of a block has one home, and the shares add up to a block.
#[test]
fn shards_partition_the_groups() {
    for (mode, tp) in [(ShardedFp16, 2), (ShardedFp16, 4), (ShardedInt8, 4)] {
        let row = if mode.is_int8() { 132 } else { 256 };
        assert_eq!(layout(mode, tp).block_bytes() * tp, 4 * row);
        let mut homes = vec![];
        for rank in 0..tp {
            let l = QsaIndexLayout::new(mode, tp, rank, 16, 128).unwrap();
            assert_eq!(l.shards(), (tp, rank));
            for row in 0..l.rows_per_block() {
                homes.push(row * tp + rank);
            }
        }
        homes.sort_unstable();
        assert_eq!(homes, [0, 1, 2, 3]);
    }
}

#[test]
fn unsupported_shapes_are_rejected() {
    for mode in [ShardedFp16, ShardedInt8] {
        for tp in [0, 1, 3, 8] {
            assert!(QsaIndexLayout::new(mode, tp, 0, 16, 128).is_err());
        }
        assert!(QsaIndexLayout::new(mode, 4, 0, 32, 128).is_err());
        assert!(QsaIndexLayout::new(mode, 4, 0, 16, 64).is_err());
    }
    assert!(QsaIndexLayout::new(ReplicatedFp16, 4, 4, 16, 128).is_err());
}

#[test]
fn selection_scratch_follows_the_shape() {
    // C16 with 5 drafts at 512K: 96 rows, 32,768 pages, 129 picks.
    let p = layout(ShardedInt8, 4).select_plan(96, 32_768, 129);
    assert_eq!(p.chunk_rows, 96);
    assert_eq!(p.score_bytes, 12 << 20);
    assert_eq!((p.local_bytes, p.gathered_bytes), (99_072, 396_288));
    // Both codecs score the same number of rows.
    assert_eq!(p, layout(ShardedFp16, 4).select_plan(96, 32_768, 129));
    // 1M on TP2 needs 512 KiB of scores per query, so a prefill is split.
    let tp2 = layout(ShardedFp16, 2);
    let p = tp2.select_plan(4096, 65_536, 129);
    assert_eq!(p.chunk_rows, 63);
    assert!(p.workspace_bytes() <= SELECT_CHUNK_BYTES + 3 * SELECT_ALIGN);
    for rank in 0..2 {
        let l = QsaIndexLayout::new(ShardedFp16, 2, rank, 16, 128).unwrap();
        assert_eq!(l.select_plan(4096, 65_536, 129), p);
    }
    // A single row always fits a chunk of its own.
    assert_eq!(tp2.select_plan(0, 1 << 24, 129).chunk_rows, 1);
}

#[test]
fn mode_names_round_trip() {
    for mode in [ReplicatedFp16, ShardedFp16, ShardedInt8] {
        assert_eq!(QsaIndexMode::parse_str(mode.as_str()).unwrap(), mode);
        let json = serde_json::to_string(&mode).unwrap();
        assert_eq!(json, format!("\"{}\"", mode.as_str()));
        assert_eq!(serde_json::from_str::<QsaIndexMode>(&json).unwrap(), mode);
    }
    assert_eq!(QsaIndexMode::default(), ReplicatedFp16);
    assert!(QsaIndexMode::parse_str("replicated-int8").is_err());
}

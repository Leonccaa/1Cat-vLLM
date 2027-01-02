// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for VisionEmbedCache LRU behavior and for the rows a step keeps of its images.

use onecat_vision::EncodeTarget;

use super::rows::{RowCopy, encode_batches, precomputed_rows, rows_in_step, step_rows};
use super::staged::{StagedSize, keeps_scratch, should_retire_scratch};
use super::*;

/// A step whose images are all fresh copies no row when its rows hold the encode batch: the
/// encode wrote them where the scatter reads them. That is every such step of a workspace that
/// owns its buffers. Every other step copies the rows inside it.
#[test]
fn a_step_of_fresh_images_copies_no_row() {
    const ROW_BYTES: usize = 8;
    // Two images of three and four rows; the end of the step cuts the second.
    let items: [&[i32]; 2] = [&[4, 5, 6], &[9, 10, -1, -1]];
    let offsets = [0, 3];
    let fresh = |rows_on_views: Option<usize>| {
        let target =
            EncodeTarget::for_output(7 * ROW_BYTES, rows_on_views.map(|rows| rows * ROW_BYTES));
        step_rows(
            &items,
            EncodedRows::of_fresh_batch(target, DevicePtr::null(), &offsets),
        )
    };
    // Buffers of the workspace's own, and views that hold the seven rows of the batch.
    for rows_on_views in [None, Some(7), Some(64)] {
        let rows = fresh(rows_on_views);
        assert_eq!(rows.copies.len(), 0, "step rows {rows_on_views:?}");
        assert_eq!(rows.positions, [4, 5, 6, 9, 10, -1, -1]);
    }
    // Views one row short of the batch: the encode keeps its own buffer and the five rows inside
    // the step are copied out of it.
    let inside = [
        RowCopy {
            item: 0,
            first: 0,
            rows: 3,
        },
        RowCopy {
            item: 1,
            first: 0,
            rows: 2,
        },
    ];
    let staged = fresh(Some(6));
    assert_eq!(staged.copies, inside);
    assert_eq!(staged.positions, [4, 5, 6, 9, 10]);
    // Rows from a cache, and rows of a batch read back to the host, are copied the same way.
    let host = [0u16; 7];
    for encoded in [
        EncodedRows::Absent,
        EncodedRows::Host {
            rows: &host,
            offsets: &offsets,
        },
    ] {
        assert_eq!(step_rows(&items, encoded), staged);
    }
}

/// A step keeps the rows of an image whose position lies in it: an image a chunk boundary cuts
/// has the rows outside the chunk at position -1.
#[test]
fn a_step_keeps_the_rows_of_an_image_that_lie_inside_it() {
    // The whole image, the tail, the head, the middle.
    assert_eq!(rows_in_step(&[4, 5, 6]), [(0, 3)]);
    assert_eq!(rows_in_step(&[-1, -1, 0, 1]), [(2, 2)]);
    assert_eq!(rows_in_step(&[7, 8, -1]), [(0, 2)]);
    assert_eq!(rows_in_step(&[-1, 3, 4, -1, -1]), [(1, 2)]);
    // Positions need not be one run.
    assert_eq!(rows_in_step(&[-1, 3, -1, 9, 10]), [(1, 1), (3, 2)]);
    // No row inside: nothing is kept.
    assert_eq!(rows_in_step(&[-1, -1]), []);
    assert_eq!(rows_in_step(&[]), []);
}

/// Precomputed embeddings cover every token of the item, also those outside the step; any other
/// length is an error, not a read past the end.
#[test]
fn precomputed_embeddings_have_one_row_per_token_of_the_item() {
    const HIDDEN: usize = 2;
    let item = |values: Option<usize>| VisionStepInput {
        image: std::sync::Arc::new(RgbImage {
            data: Vec::new(),
            width: 0,
            height: 0,
        }),
        video_frames: Vec::new(),
        content_hash: 0,
        grid_thw: None,
        step_token_positions: vec![7, 8, -1],
        precomputed_embeds_fp16: values.map(|n| std::sync::Arc::new(vec![1u16; n])),
    };
    assert_eq!(
        precomputed_rows(&item(Some(6)), HIDDEN).unwrap(),
        [1u16; 6].as_slice()
    );
    for values in [None, Some(0), Some(4), Some(5), Some(8)] {
        assert!(
            precomputed_rows(&item(values), HIDDEN).is_err(),
            "{values:?}"
        );
    }
}

fn mk(content_hash: u64, grid_thw: [i32; 3]) -> VisionCacheKey {
    VisionCacheKey {
        content_hash,
        grid_thw,
    }
}

#[test]
fn vision_embed_cache_lru_hits_misses_and_eviction() {
    let mut cache = VisionEmbedCache::new(2, 32);
    let (k1, k2, k3) = (
        mk(0x1111, [1, 2, 2]),
        mk(0x2222, [1, 2, 2]),
        mk(0x3333, [2, 2, 2]),
    );
    assert!(cache.get(k1).is_none());
    assert_eq!((cache.cache_hits(), cache.cache_misses()), (0, 1));

    assert!(cache.insert(k1, 2, 4, vec![1u16; 8]));
    assert!(cache.insert(k2, 2, 4, vec![2u16; 8]));
    assert_eq!((cache.len(), cache.used_bytes()), (2, 32));

    // Touch k1 so k2 becomes LRU (even when system prompt changes, k1 hits!).
    assert_eq!(cache.get(k1), Some([1u16; 8].as_slice()));
    assert_eq!((cache.cache_hits(), cache.cache_misses()), (1, 1));

    // Inserting k3 evicts k2 (LRU), preserving k1.
    assert!(cache.insert(k3, 2, 4, vec![3u16; 8]));
    assert_eq!((cache.len(), cache.used_bytes()), (2, 32));
    assert!(cache.peek(k1).is_some() && cache.peek(k2).is_none());
    assert_eq!(cache.peek(k3), Some([3u16; 8].as_slice()));

    // Oversized entry (> max_bytes) is rejected; distinct grid_thw misses.
    assert!(!cache.insert(mk(0x4444, [4, 4, 4]), 4, 8, vec![9u16; 32]));
    assert_eq!(cache.len(), 2);
    assert!(cache.get(mk(0x1111, [1, 4, 4])).is_none());
    assert_eq!(cache.cache_misses(), 2);
}

#[test]
fn vision_embed_cache_byte_budget_evicts_multiple_small_entries() {
    let mut cache = VisionEmbedCache::new(8, 24);
    let (k1, k2, k3) = (mk(1, [1, 1, 2]), mk(2, [1, 1, 2]), mk(3, [1, 2, 2]));
    assert!(cache.insert(k1, 2, 2, vec![10u16; 4]));
    assert!(cache.insert(k2, 2, 2, vec![20u16; 4]));
    assert!(cache.insert(k3, 2, 5, vec![30u16; 10]));
    assert_eq!((cache.len(), cache.used_bytes()), (1, 20));
    assert!(cache.peek(k1).is_none() && cache.peek(k2).is_none() && cache.peek(k3).is_some());
}

/// A workspace on views holds per-image buffers for a fixed number of pictures (here 500): a step
/// with more one-token pictures than that is cut although their tokens fit one batch.
#[test]
fn a_batch_holds_no_more_images_than_the_workspace() {
    assert_eq!(
        encode_batches(&[1; 1100], 4096, 500),
        [0..500, 500..1000, 1000..1100]
    );
    assert_eq!(
        encode_batches(&[3000, 1000, 97, 8000, 1], 4096, 500),
        [0..2, 2..3, 3..4, 4..5]
    );
    assert_eq!(
        encode_batches(&[8000], 4096, 500).as_slice(),
        std::slice::from_ref(&(0..1))
    );
    assert!(encode_batches(&[], 4096, 500).is_empty());
}

#[test]
fn encoder_scratch_stays_while_768_mib_are_free() {
    let mib = 1usize << 20;
    assert!(keeps_scratch(10 * mib, 0));
    assert!(keeps_scratch(330 * mib, 768 << 20));
    assert!(!keeps_scratch(330 * mib, (768 << 20) - 1));
}

#[test]
fn encoder_scratch_re_evaluates_without_monotonic_latch() {
    let mib = 1usize << 20;
    // Small idle scratch is never retired even under tight VRAM.
    assert!(!should_retire_scratch(64 * mib, 0));
    // Oversized scratch stays when >= 768 MiB are free, then retires once VRAM tightens
    // (for both the same and smaller oversized allocations — no monotonic kept_bytes latch).
    assert!(!should_retire_scratch(330 * mib, 1024 << 20));
    assert!(should_retire_scratch(330 * mib, 512 << 20));
    assert!(should_retire_scratch(128 * mib, (768 << 20) - 1));
    assert!(!should_retire_scratch(128 * mib, 768 << 20));
}

#[test]
fn staged_size_is_the_largest_batch_the_encoder_gets() {
    let mut s = StagedSize::default();
    s.add(1024, 0);
    s.add(300, 5);
    assert_eq!((s.images, s.batch_tokens()), (6, 1324));
    s.add(3000, 0);
    assert_eq!(s.batch_tokens(), MAX_VIT_SUBBATCH_MERGED_TOKENS);
    s.add(MAX_VIT_SUBBATCH_MERGED_TOKENS + 7, 0);
    assert_eq!(s.batch_tokens(), MAX_VIT_SUBBATCH_MERGED_TOKENS + 7);
}

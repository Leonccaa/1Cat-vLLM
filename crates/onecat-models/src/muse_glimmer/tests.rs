// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::muse_glimmer_spec_widths_for_bucket;

#[test]
fn bucket_widths_scale_7_4_3_across_concurrency() {
    assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 1), vec![7, 4, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 2), vec![7, 4, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 4), vec![7, 4, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 8), vec![4, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 16), vec![3, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 32), vec![3, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 1), vec![4, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 16), vec![3, 2, 1]);
    assert_eq!(muse_glimmer_spec_widths_for_bucket(2, 16), vec![2, 1]);
    assert!(muse_glimmer_spec_widths_for_bucket(0, 1).is_empty());
}

#[test]
fn swa_ring_geometry_for_glimmer_fp16_tp4() {
    // 13 global + 39 SWA-2048 layers, 1 local KV head of 128, 4096-token steps,
    // 16 sequences and 16 prefix snapshots.
    let l = onecat_plan::Inkling2CacheLayout::resolve(
        13,
        39,
        0,
        0,
        onecat_plan::KvCodecKind::Fp16,
        16,
        1,
        128,
        2048,
        4096,
        16,
        16,
    );
    assert_eq!(l.ring_blocks, 385);
    assert_eq!(l.tail_blocks, 129);
    assert_eq!(l.num_active_rings, 18);
    assert_eq!(l.main_global_bytes_per_block, 13 * 8192);
    assert_eq!(
        l.total_swa_fixed_bytes,
        39 * ((19 * 385 + 1) + (16 * 129 + 1)) * 8192
    );
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_plan::HostKvTierMode;

use super::*;

#[test]
fn the_draft_layers_kv_shrinks_only_behind_a_host_backed_pool() {
    use KvCodecKind::{Fp16, Int8PerTokenHead};
    assert_eq!(mtp_kv_codec(Fp16, 2, true), Int8PerTokenHead);
    assert_eq!(mtp_kv_codec(Fp16, 2, false), Fp16);
    assert_eq!(mtp_kv_codec(Fp16, 1, true), Fp16);
    assert_eq!(mtp_kv_codec(Int8PerTokenHead, 2, true), Int8PerTokenHead);
}

/// Qwen 3.8 Flash-Next on four V100-32GB with 120 GB of host RAM: the GPUs bound the pool.
#[test]
fn the_smaller_draft_kv_enlarges_a_pool_that_the_gpus_bound() {
    let host_kv = HostKvPlan {
        mode: HostKvTierMode::UnifiedActiveSparse,
        active_host_bytes_per_rank: 24_159_191_040,
        total_virtual_blocks: 245_760,
        ..HostKvPlan::default()
    };
    let blocks = |draft: KvCodecKind| {
        let page = compact_kv_page_bytes(16, 1, 256, draft);
        compute_qwen4_tiered_kv_geometry(
            &host_kv,
            3_331 << 20,
            30_000,
            12,
            16,
            compact_kv_page_bytes(16, 1, 256, KvCodecKind::Fp16),
            2,
            onecat_ops::ONECAT_QSA_RING_SLOT_BYTES,
            1,
            page / 2,
            None,
        )
        .unwrap()
        .0
    };
    let (fp16, int8) = (
        blocks(KvCodecKind::Fp16),
        blocks(KvCodecKind::Int8PerTokenHead),
    );
    assert!(int8 * 100 > fp16 * 122, "{fp16} to {int8} blocks");
}

// Qwen 3.8 Flash-Next: 6,968 hot slots, 81 of them for the pass's own writes, 129 pages a query.
const AVAIL: usize = 6_887;
const TOPK: usize = 129;

#[test]
fn a_prompt_whose_blocks_all_fit_is_read_in_one_call() {
    for pages in [(650, 650), (AVAIL, AVAIL), (4 * 1_700, 1_700)] {
        assert_eq!(prefill_sub_queries(AVAIL, TOPK, 2_048, pages), None);
    }
}

#[test]
fn prompts_that_fit_alone_but_not_together_are_read_one_by_one() {
    assert_eq!(
        prefill_sub_queries(AVAIL, TOPK, 2_048, (4 * 1_800, 1_800)),
        Some(2_048)
    );
}

#[test]
fn a_longer_prompt_is_cut_so_that_its_queries_fit() {
    for (avail, topk) in [(AVAIL, TOPK), (40_000, TOPK), (1_000, TOPK), (6_887, 33)] {
        let n = prefill_sub_queries(avail, topk, 4_096, (avail + 1, avail + 1)).unwrap();
        assert!((1..=256).contains(&n) && n * topk <= avail, "{n} queries");
    }
    assert_eq!(prefill_sub_queries(AVAIL, TOPK, 48, (60_000, 60_000)), None);
}

#[test]
fn dcp_peers_split_the_same_queries_even_at_the_single_call_boundary() {
    // DCP2, one 4096-token pass reserves 145 slots per rank for writes.
    for (lo, hi, width) in [(16_397, 16_687, 64), (24_662, 24_952, 128)] {
        let split = |local, common, pages| {
            let read = prefill_read_slots(local, common, 2, 145);
            prefill_sub_queries(read, TOPK, 4096, (pages, pages))
        };
        assert_eq!(split(hi, 2 * hi, 32_768), Some(width + 64));
        for local in [lo, hi] {
            assert_eq!(split(local, 2 * lo, 32_768), Some(width));
            assert_eq!(split(local, 2 * lo, lo - 145), None);
            assert_eq!(split(local, 2 * lo, lo - 144), Some(width));
        }
    }
}

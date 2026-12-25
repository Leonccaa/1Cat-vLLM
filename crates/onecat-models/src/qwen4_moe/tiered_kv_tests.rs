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
            1,
            256,
            KvCodecKind::Fp16,
            2,
            4 * 128 * 2,
            1,
            page / 2,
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
    assert_eq!(prefill_sub_queries(AVAIL, TOPK, 1, 2_048, 650), None);
    assert_eq!(prefill_sub_queries(AVAIL, TOPK, 1, 2_048, AVAIL), None);
    assert_eq!(prefill_sub_queries(AVAIL, TOPK, 4, 2_048, 1_700), None);
}

#[test]
fn prompts_that_fit_alone_but_not_together_are_read_one_by_one() {
    assert_eq!(
        prefill_sub_queries(AVAIL, TOPK, 4, 2_048, 1_800),
        Some(2_048)
    );
}

#[test]
fn a_longer_prompt_is_cut_so_that_its_queries_fit() {
    for (avail, topk) in [(AVAIL, TOPK), (40_000, TOPK), (1_000, TOPK), (6_887, 33)] {
        let n = prefill_sub_queries(avail, topk, 1, 4_096, avail + 1).unwrap();
        assert!((1..=256).contains(&n) && n * topk <= avail, "{n} queries");
    }
    assert_eq!(prefill_sub_queries(AVAIL, TOPK, 1, 48, 60_000), None);
}

#[test]
fn a_shared_int8_draft_counts_as_one_host_layer_and_keeps_its_index() {
    let host_kv = HostKvPlan {
        mode: HostKvTierMode::UnifiedActiveSparse,
        active_host_bytes_per_rank: 28 << 30,
        total_virtual_blocks: 524_288,
        ..HostKvPlan::default()
    };
    let pool = |shared: bool, index_bytes| {
        compute_qwen4_tiered_kv_geometry(
            &host_kv,
            3331 << 20,
            30_000,
            12 + usize::from(shared),
            16,
            1,
            256,
            KvCodecKind::Int8PerTokenHead,
            2,
            index_bytes,
            usize::from(!shared),
            if shared { 0 } else { 4160 },
        )
        .unwrap()
    };
    for index_bytes in [256, 132] {
        let (blocks, hot) = pool(true, index_bytes);
        assert_eq!(blocks, 555_930);
        assert!(hot / 2 >= 16 * (6 * TOPK + 2));
        assert!(pool(false, index_bytes).0 < 524_288);
    }
    assert!(pool(true, 132).1 > pool(true, 256).1);
}

#[test]
fn unequal_dcp_hot_budgets_straddle_prefill_collective_widths() {
    // QFN TP4, DCP2. A 4096-token pass reserves 145 local slots for writes.
    let split = |hot: usize, blocks| prefill_sub_queries(hot / 2 - 145, TOPK, 1, 4096, blocks);
    for (lo, hi, rows) in [(16_438, 16_728, 64), (24_703, 24_993, 128)] {
        let ranks = [2 * lo, 2 * hi];
        assert_eq!(split(ranks[0], 28_672), Some(rows));
        assert_eq!(split(ranks[1], 28_672), Some(rows + 64));
        let common = ranks[0].min(ranks[1]);
        for local in ranks {
            let hot = local.min(common);
            assert_eq!(split(hot, lo - 145), None);
            assert_eq!(split(hot, lo - 144), Some(rows));
        }
    }
}

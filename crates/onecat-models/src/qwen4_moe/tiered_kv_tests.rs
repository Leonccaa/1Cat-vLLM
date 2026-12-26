// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn the_draft_layers_kv_shrinks_only_behind_a_host_backed_pool() {
    use KvCodecKind::{Fp16, Int8PerTokenHead};
    assert_eq!(mtp_kv_codec(Fp16, 2, true), Int8PerTokenHead);
    assert_eq!(mtp_kv_codec(Fp16, 2, false), Fp16);
    assert_eq!(mtp_kv_codec(Fp16, 1, true), Fp16);
    assert_eq!(mtp_kv_codec(Int8PerTokenHead, 2, true), Int8PerTokenHead);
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
fn dcp_peers_split_the_same_queries_even_at_the_single_call_boundary() {
    // DCP2, one 4096-token pass reserves 145 slots per rank for writes.
    for (lo, hi, width) in [(16_397, 16_687, 64), (24_662, 24_952, 128)] {
        let split = |local, common, blocks| {
            let read = prefill_read_slots(local, common, 2, 145);
            prefill_sub_queries(read, TOPK, 1, 4096, blocks)
        };
        assert_eq!(split(hi, 2 * hi, 32_768), Some(width + 64));
        for local in [lo, hi] {
            assert_eq!(split(local, 2 * lo, 32_768), Some(width));
            assert_eq!(split(local, 2 * lo, lo - 145), None);
            assert_eq!(split(local, 2 * lo, lo - 144), Some(width));
        }
    }
}

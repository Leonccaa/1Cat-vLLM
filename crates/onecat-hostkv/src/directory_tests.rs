// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use std::collections::HashMap;

use super::*;
use crate::layout::{Draft, Geometry, IndexBytes, MetaBytes, PageBytes, Shape};
use crate::prefix::{Budget, History, SaveKind};

#[test]
fn a_table_agrees_with_a_map_and_never_grows() {
    for capacity in [0, 1, 2, 7, 64, 500] {
        let mut table = Table::new(capacity).unwrap();
        let bytes = table.allocated_bytes();
        assert_eq!(
            bytes as u64,
            table_bytes(capacity as u64, size_of::<Option<(u64, u64)>>() as u64)
        );
        let mut map = HashMap::new();
        let mut x = 88_172_645_463_325_252u64;
        // Keys from a small range, so that removals hit and the table stays nearly full.
        for step in 0..40_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let key = (x >> 8) % (capacity as u64 * 5 / 4 + 1);
            if x.is_multiple_of(8) {
                assert_eq!(table.remove(&key), map.remove(&key));
            } else {
                let fits = map.len() < capacity || map.contains_key(&key);
                assert_eq!(table.insert(key, step), fits);
                if fits {
                    map.insert(key, step);
                }
            }
            assert_eq!((table.len(), table.get(&key)), (map.len(), map.get(&key)));
        }
        assert!(map.iter().all(|(k, v)| table[k] == *v));
        assert_eq!(table.values().count(), map.len());
        assert_eq!(table.allocated_bytes(), bytes);
    }
    assert!(Table::<u64>::new(usize::MAX).is_none());
}

const STATE: u64 = 29_062_160;

/// QFN TP4 with INT8 KV and the sharded INT8 index.
fn layout(tp: u64, context: u64) -> Layout {
    Layout::new(
        Geometry {
            tp,
            main_layers: 12,
            draft: Draft::Mtp {
                layers: 1,
                steps: 5,
            },
            page: PageBytes::new(16, 4096, 64).unwrap(),
            index: IndexBytes(132 * 4 / tp),
        },
        Shape {
            context,
            decode_seqs: 8,
            topk_pages: 129,
            lane: false,
            read_seqs: 8,
            main_write_rows: 4096,
            lane_write_rows: 0,
        },
        MetaBytes {
            slot_tag: 16,
            table_entry: 4,
            binding: 16,
            layer_state: 32,
            layer_counters: 96,
            bind_staging: 65_536,
            device_fixed: 8,
            host_per_page: 64,
            host_fixed: (2 << 20) + (64 << 10),
            device_align: 256,
            host_align: 4096,
        },
    )
    .unwrap()
}

/// Slabs of one block and its state on a rank.
fn first_endpoint(l: &Layout, state: u64) -> u64 {
    state.next_multiple_of(GRANULE) + l.geometry.index_block_bytes().next_multiple_of(GRANULE)
}

#[test]
fn state_and_index_round_up_separately_for_the_first_endpoint() {
    for (tp, index, state, end) in [
        (4, 132, STATE, 29_069_312),  // sharded INT8, 1,716 B per block
        (2, 264, STATE, 29_069_312),  // sharded INT8, 3,432 B per block
        (4, 1024, STATE, 29_081_600), // replicated FP16, 13,312 B per block
        (4, 132, 4097, 12_288),       // both records fit in 8,192 B, their slabs do not
        (4, 132, 4096, 8192),
    ] {
        let mut l = layout(tp, 524_288);
        l.geometry.index = IndexBytes(index);
        assert_eq!(first_endpoint(&l, state), end);
        // Room for exactly `cap` bytes of slabs and their directory.
        for cap in [GRANULE, end - GRANULE, end, end + GRANULE] {
            let room = cap + l.snapshot_metadata(cap, state);
            let expected = if cap < end { 0 } else { cap };
            assert_eq!(l.snapshot_payload(room, state), expected, "{end}: {cap}");
        }
    }
}

#[test]
fn payload_and_directory_share_the_room() {
    for (tp, context) in [(2, 4096), (4, 524_288), (4, 1 << 20)] {
        let l = layout(tp, context);
        assert_eq!(l.snapshot_metadata(0, STATE), 0);
        assert_eq!(l.snapshot_payload(0, STATE), 0);
        // Less than one block with its state is no payload.
        let end = first_endpoint(&l, STATE);
        let first = end + l.snapshot_metadata(end, STATE);
        assert_eq!(l.snapshot_payload(first - 1, STATE), 0);
        assert_eq!(l.snapshot_payload(first, STATE), end);
        for room in [first + 1, 64 << 20, 675_938_304, 40 << 30] {
            // Small states make key chains, one per endpoint, the largest part.
            for state in [STATE, 50_000] {
                let payload = l.snapshot_payload(room, state);
                assert!(payload + l.snapshot_metadata(payload, state) <= room);
                let next = payload + GRANULE;
                assert!(next + l.snapshot_metadata(next, state) > room);
            }
        }
    }
}

/// Bytes the payload cap leaves for the coordinator, all ranks together.
fn shared_charge(l: &Layout, payload: u64, state: u64) -> u64 {
    let blocks = payload / l.geometry.index_block_bytes();
    let states = payload / state;
    table_bytes(blocks, RECORD_ENTRY_BYTES)
        + (blocks + states) * RETIRED_BYTES
        + states * l.context_pages() * 8
}

/// Independent chains, forks of one long ancestor, and both in turn, with every page given
/// back and used again.
#[test]
fn key_chains_and_records_stay_within_their_charge() {
    const PAGES: usize = 4096;
    for (tp, state) in [(2, 60_000), (4, 60_000), (4, 2_000_000)] {
        let l = layout(tp, 16_384); // 1,024 pages
        let payload = l.snapshot_payload(24 << 20, state);
        let dcp = l.geometry.dcp() as usize;
        let budget = Budget {
            pages_per_owner: PAGES / dcp,
            index_bytes: (l.geometry.index_block_bytes() * tp) as usize,
            state_bytes: (state * tp) as usize,
            prefix_bytes: (payload * tp) as usize,
        };
        let mut h = History::new(tp as usize, budget).unwrap();
        let charge = shared_charge(&l, payload, state) as usize;
        let (mut peak_keys, mut peak_records) = (0, 0);
        for turn in 0..400u64 {
            let shared = if turn / 50 % 2 == 0 { 0 } else { 1_000 };
            let keys: Vec<u64> = (0..1_024)
                .map(|i| {
                    if i < shared {
                        i + 1
                    } else {
                        (turn + 1) << 32 | i
                    }
                })
                .collect();
            // Active blocks take pages first, whatever the directory holds.
            let bindings: Vec<_> = (0..1_024)
                .map(|b| h.bind_fresh(b % dcp).expect("active blocks come first"))
                .collect();
            let blocks: Vec<i32> = (0..1_024).collect();
            let fork = (SaveKind::Fork, None);
            let batch = h.begin_save(&keys, &blocks, &bindings, 0, fork).unwrap();
            assert!(h.directory_bytes() <= charge);
            // Some saves fail on one rank.
            for rank in 0..tp as usize {
                h.complete(batch.batch_id, rank, turn % 7 != 0 || rank != 1);
            }
            for (block, &local) in bindings.iter().enumerate() {
                let owner = block % dcp;
                assert!(h.release(crate::prefix::Page { owner, local }));
            }
            assert!(h.directory_bytes() <= charge);
            h.take_retired();
            let (endpoints, records, bytes) = h.usage();
            assert!(bytes <= budget.prefix_bytes);
            peak_keys = peak_keys.max(endpoints * 1_024);
            peak_records = peak_records.max(records);
        }
        // Long ancestors repeat in every chain, not in the records.
        assert!(state > 60_000 || peak_keys > 10 * peak_records);
    }
}

/// Without snapshot RAM every save is declined and active blocks keep all pages.
#[test]
fn no_snapshot_ram_means_no_directory() {
    let budget = Budget {
        pages_per_owner: 8,
        index_bytes: 4 * 1_716,
        state_bytes: 4 * STATE as usize,
        prefix_bytes: 0,
    };
    let mut h = History::new(4, budget).unwrap();
    assert_eq!(h.directory_bytes() as u64, RECORD_ENTRY_BYTES);
    let bindings: Vec<_> = (0..16).map(|b| h.bind_fresh(b % 2).unwrap()).collect();
    let turn = (SaveKind::Turn, Some(1));
    assert!(h.begin_save(&[1, 2], &[0, 1], &bindings, 0, turn).is_none());
    assert_eq!((h.capacity_skips(), h.usage()), (1, (0, 0, 0)));
    assert!(h.take_retired().is_empty());
    assert_eq!(h.occupied_pages(), 16);
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::HostKvPath::{Lane, Main};
use super::*;

/// QFN, TP4/DCP2, INT8 KV, one MTP layer, five draft steps, 16 sequences.
fn qfn(lane: bool, extra: usize) -> HostKvPoolShape {
    HostKvPoolShape {
        main_layers: 12,
        mtp_layers: 1,
        decode_slots: 16 * 6 * MAX_ROW_PAGES,
        extra_slots: extra,
        context_pages: 32_768,
        lane,
        main_write_rows: 4096,
        lane_write_rows: if lane { 1024 } else { 0 },
        page_tokens: 16,
        page_data_bytes: 4096,
        page_scale_bytes: 64,
        dcp_size: 2,
        dcp_rank: 1,
    }
}

fn geometry(shape: HostKvPoolShape) -> Geometry {
    Geometry::new(shape, 524_287, 300_000, 16).unwrap()
}

#[test]
fn table_sizes() {
    let g = geometry(qfn(true, 100));
    assert_eq!((g.layers(), g.local_blocks), (13, 262_144));
    assert_eq!(g.host_page_bytes(), 8_320);
    assert_eq!(g.tag_bytes(), (12 * 12_484 + 12_384) * 16);
    assert_eq!(g.scratch_bytes(Main), (2 * 262_144 + 32_768) * 4);
    assert_eq!(g.scratch_bytes(Lane), (2 * 262_144 + 32_768) * 4);
    assert_eq!(g.read_table_entries(), 16 * 32_769);
    assert_eq!(g.physical_slot_bytes(Main), 13 * 4096 * 4);
    assert_eq!(g.physical_slot_bytes(Lane), 13 * 1024 * 4);
    assert_eq!(size_of::<OnecatHostKvBinding>(), 16);
}

#[test]
fn tags_are_dense_across_layers() {
    let g = geometry(qfn(true, 7));
    let mut next = 0;
    for layer in 0..g.layers() {
        assert_eq!(g.tag_offset(layer), next);
        next += g.layout.layer_slots(layer) * TAG_BYTES;
    }
    assert_eq!(next, g.tag_bytes());
}

#[test]
fn mtp_layers_follow_main_layers() {
    let g = geometry(qfn(false, 0));
    assert_eq!(g.layer(HostKvLayer::Main(11)).unwrap(), 11);
    assert_eq!(g.layer(HostKvLayer::Mtp(0)).unwrap(), 12);
    assert!(!g.is_mtp(11) && g.is_mtp(12));
    assert!(g.layer(HostKvLayer::Main(12)).is_err());
    assert!(g.layer(HostKvLayer::Mtp(1)).is_err());
}

#[test]
fn decode_steps_stay_in_the_hot_slots() {
    let g = geometry(qfn(true, 0));
    // Sixteen sequences verify five drafts each.
    assert!(!g.spills(Main, 96 * MAX_ROW_PAGES));
    assert!(g.spills(Main, 97 * MAX_ROW_PAGES));
    assert!(g.spills(Lane, 1));
    let short = g.spills(Main, 4 * MAX_ROW_PAGES);
    assert_eq!(g.writeback(true, short, false), Writeback::Handoff);
    assert_eq!(g.writeback(false, short, false), Writeback::Retain);
    assert_eq!(
        g.writeback(false, g.spills(Lane, 1), false),
        Writeback::Handoff
    );
    assert_eq!(g.writeback(false, short, true), Writeback::Continue);
    assert_eq!(g.writeback(true, short, true), Writeback::Handoff);
    let main = geometry(qfn(false, 0));
    assert_eq!(main.writeback(true, short, false), Writeback::Full);
    assert_eq!(main.writeback(false, short, false), Writeback::Retain);
}

#[test]
fn unsupported_geometry_is_rejected() {
    let new = |shape, blocks, pages, seqs| Geometry::new(shape, blocks, pages, seqs);
    let shape = qfn(true, 0);
    assert!(new(shape, 0, 1, 1).is_err());
    assert!(new(shape, 1, 0, 1).is_err());
    assert!(new(shape, 1, 1, 0).is_err());
    assert!(new(shape, i32::MAX as usize / 16 - 1, 1, 1).is_ok());
    assert!(new(shape, i32::MAX as usize / 16, 1, 1).is_err());
    let page32 = HostKvPoolShape {
        page_tokens: 32,
        ..shape
    };
    assert!(new(page32, 1, 1, 1).is_err());
}

fn bind(block: i32, page: i32, generation: u64) -> HostKvBinding {
    HostKvBinding {
        block,
        page,
        generation,
    }
}

#[test]
fn bindings_keep_the_last_local_update() {
    let g = geometry(qfn(true, 0));
    let updates = [
        bind(9, 4, 1),
        bind(2, 7, 5), // the peer's
        bind(3, 1, 2),
        bind(9, 299_999, 3),
        bind(5, -1, 0),  // unbinds
        bind(7, -15, 5), // shorten an existing Main tag
    ];
    let local: Vec<_> = g
        .local_bindings(&updates)
        .unwrap()
        .iter()
        .map(|b| (b.block, b.page, b.generation))
        .collect();
    assert_eq!(local, [(3, 1, 2), (5, -1, 0), (7, -15, 5), (9, 299_999, 3)]);
}

#[test]
fn bindings_out_of_range_are_rejected() {
    let g = geometry(qfn(true, 0));
    for bad in [
        bind(-1, 0, 1),
        bind(524_287, 0, 1), // the padding block
        bind(1, 300_000, 1),
        bind(1, -16, 1),
    ] {
        let (block, page) = (bad.block, bad.page);
        assert!(g.local_bindings(&[bad]).is_err(), "{block} -> {page}");
    }
}

fn flushing(layer: usize, spilled: bool) -> Segment {
    Segment {
        write: Some((layer, 1)),
        flushing: Some((layer, spilled)),
    }
}

#[test]
fn an_empty_segment_never_waits() {
    let idle = Segment::default();
    for spills in [false, true] {
        assert!(!idle.write_waits(3, spills));
        assert!(!idle.read_waits(3, spills));
    }
}

#[test]
fn direct_prefill_overlaps_write_backs_of_different_layers() {
    let s = flushing(3, false);
    assert!(!s.read_waits(3, false));
    assert!(!s.write_waits(4, false));
    assert!(!s.read_waits(4, false));
    // The slot table of layer 3, or of a lower layer, may still be read.
    assert!(s.write_waits(3, false));
    assert!(s.write_waits(2, false));
}

#[test]
fn shared_memory_is_reused_after_its_write_back() {
    for (earlier, now) in [(true, false), (false, true), (true, true)] {
        let s = flushing(3, earlier);
        assert!(!s.read_waits(3, now), "its own attention goes on");
        assert!(s.write_waits(4, now));
        assert!(s.read_waits(4, now));
    }
}

#[test]
fn traffic_sums_bytes_and_calls_but_takes_the_largest_window() {
    let mut aggregate = HostKvTraffic::default();
    for (read, write, peak, calls, full) in [(0, 23, 3, 4, 4), (15, 37, 2, 6, 3)] {
        let mut raw = [0; STAT_WORDS];
        raw[2] = read;
        raw[3] = write;
        raw[7] = peak;
        raw[8] = calls;
        raw[9] = full;
        aggregate.merge(HostKvTraffic::from_layer(&raw));
    }
    assert_eq!(
        aggregate,
        HostKvTraffic {
            page_in_bytes: 15,
            write_back_bytes: 60,
            window_peak_pages: 3,
            read_calls: 10,
            full_hit_calls: 7,
        }
    );
}

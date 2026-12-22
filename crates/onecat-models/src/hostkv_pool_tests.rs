// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::HostKvPath::{Lane, Main};
use super::*;

/// (K or V bytes, scale bytes) of a Page16, D256, one-head page.
const FP16: (usize, usize) = (8_192, 0);
const INT8_FP8: (usize, usize) = (4_096, 64);
const TQ4: (usize, usize) = (2_048, 64);

fn qfn(codec: (usize, usize)) -> HostKvPoolShape {
    HostKvPoolShape {
        main_layers: 12,
        mtp_layers: 1,
        decode_slots: 16 * 6 * 129,
        extra_slots: 0,
        context_pages: 32_768,
        lane: true,
        main_write_rows: 4096,
        lane_write_rows: 4096,
        page_tokens: 16,
        page_data_bytes: codec.0,
        page_scale_bytes: codec.1,
        dcp_size: 2,
        dcp_rank: 0,
    }
}

fn small(lane: bool, w: usize, mtp: usize, dcp: (usize, usize)) -> HostKvPoolShape {
    HostKvPoolShape {
        main_layers: 3,
        mtp_layers: mtp,
        decode_slots: 5,
        extra_slots: if lane { w.min(3) } else { 0 },
        context_pages: w,
        lane,
        main_write_rows: 33,
        lane_write_rows: if lane { 17 } else { 0 },
        dcp_size: dcp.0,
        dcp_rank: dcp.1,
        ..qfn(INT8_FP8)
    }
}

/// Mirrors `dcp_filter_block` in dcp_hmma_common.cuh.
fn dcp_filter(vb: i32, dcp: i32, rank: i32, v_dummy: i32, p_dummy: i32) -> i32 {
    if vb < 0 {
        -1
    } else if vb == v_dummy {
        p_dummy
    } else if vb & (dcp - 1) == rank {
        vb >> dcp.trailing_zeros()
    } else {
        -1
    }
}

#[test]
fn design_capacity() {
    let mib = |codec, main, w, e| {
        let l = HostKvPoolLayout::new(HostKvPoolShape {
            main_layers: main,
            context_pages: w,
            extra_slots: e,
            ..qfn(codec)
        })
        .unwrap();
        let (data, scale) = l.buffer_bytes();
        let tenths = (2 * (data + scale)) as f64 / 1_048_576.0 * 10.0;
        (l.total_pages(), tenths.round() / 10.0)
    };
    assert_eq!(mib(FP16, 12, 32_768, 0), (227_055, 3_547.7));
    assert_eq!(mib(INT8_FP8, 12, 32_768, 0), (227_055, 1_801.6));
    assert_eq!(mib(TQ4, 12, 32_768, 0), (227_055, 914.7));
    assert_eq!(mib(INT8_FP8, 12, 65_536, 0), (292_591, 2_321.6));
    assert_eq!(mib(INT8_FP8, 10, 32_768, 0), (202_285, 1_605.0));
    assert_eq!(mib(INT8_FP8, 12, 32_768, 32_768), (620_271, 4_921.6));
}

/// Every page belongs to exactly one hot slot, window, staging or dummy.
#[test]
fn regions_tile_the_pool() {
    for (lane, w, mtp) in [(true, 9, 1), (true, 2, 2), (false, 9, 0), (false, 2, 1)] {
        let l = HostKvPoolLayout::new(small(lane, w, mtp, (1, 0))).unwrap();
        let s = *l.shape();
        for b in s.decode_slots..=s.decode_slots + s.extra_slots {
            let mut uses = vec![0; l.total_pages()];
            let mut take = |r: Range<usize>| r.for_each(|p| uses[p] += 1);
            for layer in 0..s.main_layers + s.mtp_layers {
                let (m, n) = (l.hot(Main, layer, b), l.hot(Lane, layer, b));
                assert!(m.len() >= s.decode_slots);
                assert_eq!(m.len() + n.len(), l.layer_slots(layer));
                assert!(layer < s.main_layers || n.is_empty());
                take(m);
                take(n);
                let d = l.dummy(Main, layer, false);
                take(d..d + 1);
            }
            for path in [Main, Lane] {
                take(l.window(path));
                take(l.staging(path));
            }
            let d = l.dummy(Main, 0, true);
            take(d..d + 1);
            if lane {
                let d = l.dummy(Lane, 0, false);
                assert_eq!(d, l.dummy(Lane, 1, true));
                take(d..d + 1);
            }
            assert!(uses.iter().all(|&n| n == 1), "{s:?} b={b}: {uses:?}");
        }
        assert_eq!(l.window(Main).len(), w.max(s.decode_slots));
        assert_eq!(l.window(Lane).len(), if lane { w } else { 0 });
        assert_eq!(l.staging(Main).len(), 3);
        assert_eq!(l.staging(Lane).len(), if lane { 2 } else { 0 });
    }
}

/// Writers and readers reach the same page; the peer rank skips it.
#[test]
fn entries_resolve_through_native_kernels() {
    for dcp in [(1, 0), (2, 0), (2, 1)] {
        let l = HostKvPoolLayout::new(small(true, 9, 1, dcp)).unwrap();
        let (d, r) = (dcp.0 as i32, dcp.1 as i32);
        for page in 0..l.total_pages() {
            let (v, p) = (HOSTKV_VIRTUAL_DUMMY, HOSTKV_PHYS_DUMMY);
            let entry = l.read_entry(page);
            assert_eq!(dcp_filter(entry, d, r, v, p), page as i32);
            if d == 2 {
                assert_eq!(dcp_filter(entry, d, 1 - r, v, p), -1);
            }
            assert_eq!(l.write_slot(page, 15) / 16, page as i32);
        }
        assert_eq!(
            dcp_filter(-1, d, r, HOSTKV_VIRTUAL_DUMMY, HOSTKV_PHYS_DUMMY),
            -1
        );
    }
}

/// TP4 ranks 2 and 3 are owners 0 and 1 of the second head. Each global block
/// is readable on exactly one rank per head, page 0 and the dummies included.
#[test]
fn tp4_ranks_fold_to_dcp_owners() {
    let pool = |tp_rank: usize| HostKvPoolLayout::new(small(true, 9, 1, (2, tp_rank % 2))).unwrap();
    let resolve = |entry, rank| dcp_filter(entry, 2, rank, HOSTKV_VIRTUAL_DUMMY, HOSTKV_PHYS_DUMMY);
    for head in 0..2 {
        for block in 0..10usize {
            let slot = block / 2;
            let hits: Vec<_> = (2 * head..2 * head + 2)
                .filter(|&tp_rank| {
                    // A rank tables only its own blocks and leaves peers at -1.
                    let own = block % 2 == tp_rank % 2;
                    let entry = if own {
                        pool(tp_rank).read_entry(slot)
                    } else {
                        -1
                    };
                    resolve(entry, tp_rank as i32 % 2) == slot as i32
                })
                .collect();
            assert_eq!(hits, [2 * head + block % 2]);
        }
    }
    for tp_rank in 0..4 {
        let l = pool(tp_rank);
        for path in [Main, Lane] {
            let d = l.dummy(path, 0, true);
            assert_eq!(resolve(l.read_entry(d), tp_rank as i32 % 2), d as i32);
        }
    }
    // The TP rank itself is not an owner.
    for tp_rank in [2, 3] {
        assert!(HostKvPoolLayout::new(small(true, 9, 1, (2, tp_rank))).is_err());
    }
}

/// Why the native dummy number cannot be kept: it equals a live entry.
#[test]
fn native_virtual_dummy_would_swallow_a_page() {
    let l = HostKvPoolLayout::new(small(true, 9, 1, (2, 0))).unwrap();
    let entry = l.read_entry(4);
    let native_dummy = 8;
    assert_eq!(dcp_filter(entry, 2, 0, native_dummy, 99), 99);
    assert_eq!(dcp_filter(entry, 2, 0, HOSTKV_VIRTUAL_DUMMY, 99), 4);
}

#[test]
fn token_slots_stop_at_i32() {
    // Without MTP and Lane: pages = (D + 1) + (max(W, D) + 1) + 1 staging.
    let shape = |d: usize| HostKvPoolShape {
        main_layers: 1,
        mtp_layers: 0,
        decode_slots: d,
        context_pages: d + 1,
        lane: false,
        main_write_rows: 16,
        lane_write_rows: 0,
        ..qfn(FP16)
    };
    let limit = 1usize << 27;
    let l = HostKvPoolLayout::new(shape(limit / 2 - 2)).unwrap();
    assert_eq!(l.total_pages(), limit);
    assert_eq!(l.write_slot(limit - 1, 15), i32::MAX);
    assert_eq!(l.read_entry(limit - 1), 2 * (limit as i32 - 1));
    // One more staging page is one page too many.
    let over = HostKvPoolShape {
        main_write_rows: 17,
        ..shape(limit / 2 - 2)
    };
    assert!(HostKvPoolLayout::new(over).is_err());
    assert!(HostKvPoolLayout::new(shape(usize::MAX - 1)).is_err());
}

#[test]
fn invalid_shapes_are_rejected() {
    let ok = small(true, 9, 1, (2, 0));
    let bad = [
        HostKvPoolShape {
            main_layers: 0,
            ..ok
        },
        HostKvPoolShape {
            decode_slots: 0,
            ..ok
        },
        HostKvPoolShape {
            context_pages: 0,
            ..ok
        },
        HostKvPoolShape {
            page_tokens: 0,
            ..ok
        },
        HostKvPoolShape {
            page_data_bytes: 0,
            ..ok
        },
        HostKvPoolShape {
            main_write_rows: 0,
            ..ok
        },
        HostKvPoolShape {
            lane_write_rows: 0,
            ..ok
        },
        HostKvPoolShape {
            extra_slots: 10,
            ..ok
        },
        HostKvPoolShape { lane: false, ..ok },
        HostKvPoolShape { dcp_size: 4, ..ok },
        HostKvPoolShape { dcp_rank: 2, ..ok },
    ];
    // Both shapes without lending stay valid.
    assert!(
        HostKvPoolLayout::new(HostKvPoolShape {
            extra_slots: 0,
            ..ok
        })
        .is_ok()
    );
    assert!(HostKvPoolLayout::new(small(false, 9, 1, (2, 0))).is_ok());
    for shape in bad {
        assert!(HostKvPoolLayout::new(shape).is_err(), "{shape:?}");
    }
}

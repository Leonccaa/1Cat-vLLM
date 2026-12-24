// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_hostkv::layout::{Draft, Geometry, IndexBytes, PageBytes, Shape, align_up};

use super::*;

const CHECKPOINT: u64 = 29_062_160; // B1 QFN TP4: GDN + 13 raw-K rings + PLE
const QFN_B: u64 = 524_288;
// 13 x 262,144 pages of 8,320 B, 8 MiB update lists, 16 MiB snapshot staging,
// directory. Itemized in `hostkv_preflight_tests`, as is the device figure.
const QFN_RAM_PER_RANK: u64 = 28_397_600_768;
const QFN_STATE: u64 = 29_065_216;
const QFN_INDEX: u64 = 436_207_616;
const QFN_FIRST_SNAPSHOT: u64 = QFN_STATE + QFN_INDEX;
const QFN_VRAM: u64 = 8_915_872_512;

fn qfn_layout(tp: u64, lane: bool) -> Layout {
    Layout::new(
        Geometry {
            tp,
            main_layers: 12,
            draft: Draft::Mtp {
                layers: 1,
                steps: 5,
            },
            page: PageBytes::new(16, 4096, 64).unwrap(),
            index: IndexBytes(1024),
        },
        Shape {
            context: 524_288,
            decode_seqs: 16,
            topk_pages: 129,
            lane,
            read_seqs: 16,
            main_write_rows: 4096,
            lane_write_rows: 4096,
        },
        crate::hostkv_preflight::meta(),
    )
    .unwrap()
}

fn limits(device_avail: u64, host_budget: u64) -> Limits {
    Limits {
        device_avail,
        host_budget,
        native_blocks: MAX_BLOCKS,
        max_requests: 16,
    }
}

#[test]
fn annex_qfn_exact_active_reservation() {
    let layout = qfn_layout(4, true);
    let limits = limits(QFN_VRAM, 4 * QFN_RAM_PER_RANK);
    let fit = HostKvBudget::fit(layout, limits, CHECKPOINT, None).unwrap();
    assert_eq!(
        (fit.blocks, fit.host_pages, fit.full_context_seqs),
        (524_288, 262_144, 16)
    );
    assert_eq!(
        (
            fit.main_window,
            fit.lane_window,
            fit.decode_slots,
            fit.extra_slots
        ),
        (32_768, 32_768, 12_384, 0)
    );
    assert_eq!(fit.host_arena_bytes_per_rank, QFN_RAM_PER_RANK);
    assert_eq!(fit.snapshot_bytes, 0);
    assert_eq!(fit.device_bytes_per_rank, QFN_VRAM);
    assert_eq!(fit.limit, HostKvLimit::Device);
    let tp2 = qfn_layout(2, true);
    assert_eq!(tp2.geometry.local_blocks(QFN_B), 524_288);
    assert_eq!(tp2.device(QFN_B, 0).unwrap().index, 6_979_335_168); // replicated, not DCP-sharded
    assert_eq!(layout.device(QFN_B, 0).unwrap().index, 6_979_335_168);
    assert_eq!(
        (layout.geometry.local_blocks(QFN_B) * layout.geometry.page_bytes()) * 4,
        (tp2.geometry.local_blocks(QFN_B) * tp2.geometry.page_bytes()) * 2
    );
    // B is preserved before E grows. Larger RAM can hold history beyond B.
    let target = layout.device(QFN_B, 321).unwrap().total();
    let rich = HostKvBudget::fit(
        layout,
        Limits {
            device_avail: target,
            host_budget: 144 << 30,
            ..limits
        },
        CHECKPOINT,
        None,
    )
    .unwrap();
    assert_eq!((rich.blocks, rich.extra_slots), (524_288, 321));
    assert!(rich.host_pages > fit.host_pages && rich.snapshot_bytes > fit.snapshot_bytes);
    assert!(
        4 * (rich.host_arena_bytes_per_rank
            + rich.pageable_bytes() as u64
            + layout.snapshot_metadata(rich.pageable_bytes() as u64, CHECKPOINT)
            + layout.mapped_metadata(
                ((rich.snapshot_bytes - rich.pageable_bytes()) as u64) / CHECKPOINT
            ))
            <= rich.host_budget_bytes
    );
    assert!(layout.device(QFN_B, 322).unwrap().total() > target);
}

#[test]
fn one_full_length_is_a_hard_floor_and_wake_never_reduces_b() {
    let layout = qfn_layout(4, false);
    let one = 32_768;
    let bytes = layout.device(one, 0).unwrap().total();
    let host_floor = layout.host(one, 0).unwrap();
    assert_eq!(host_floor.snapshot_staging, 16 << 20);
    assert_eq!(host_floor.fixed, layout.meta.host_fixed + 16_384 * 64);
    let ram = 4 * host_floor.total();
    for insufficient in [limits(bytes - 1, ram), limits(bytes, ram - 1)] {
        assert!(HostKvBudget::fit(layout, insufficient, CHECKPOINT, None).is_err());
    }
    let exact = HostKvBudget::fit(layout, limits(bytes, ram), CHECKPOINT, None).unwrap();
    assert_eq!(
        (exact.blocks, exact.host_pages, exact.snapshot_bytes),
        (32_768, 16_384, 0)
    );
    for phase in [HostKvFit::Load, HostKvFit::Wake, HostKvFit::Verify] {
        let fit = HostKvBudget::fit(
            layout,
            limits(bytes, ram),
            CHECKPOINT,
            Some((&exact, phase)),
        )
        .unwrap();
        assert_eq!(
            (fit.blocks, fit.host_pages, fit.snapshot_bytes),
            (32_768, 16_384, 0)
        );
    }
    let b = one + 200;
    let full = layout.device(b, 0).unwrap().total();
    let generous_ram = ram + (2 << 30);
    let boot = HostKvBudget::fit(layout, limits(full, generous_ram), CHECKPOINT, None).unwrap();
    assert_eq!(boot.blocks, b as usize);
    for reduced in [limits(full - 1, generous_ram), limits(full, ram)] {
        let loaded =
            HostKvBudget::fit(layout, reduced, CHECKPOINT, Some((&boot, HostKvFit::Load))).unwrap();
        assert!(loaded.blocks < boot.blocks && loaded.blocks >= one as usize);
        assert!(
            HostKvBudget::fit(layout, reduced, CHECKPOINT, Some((&boot, HostKvFit::Wake))).is_err()
        );
    }
    let wake = HostKvBudget::fit(
        layout,
        limits(full, generous_ram - (1 << 30)),
        CHECKPOINT,
        Some((&boot, HostKvFit::Wake)),
    )
    .unwrap();
    assert_eq!(wake.blocks, boot.blocks);
    assert!(wake.host_pages < boot.host_pages);
}

#[test]
fn verify_can_trim_the_unallocated_store_but_keeps_the_mapped_history() {
    let layout = qfn_layout(4, false);
    let w = layout.context_pages();
    let device = layout.device(w, 0).unwrap().total();
    let arena = layout.host(w, 0).unwrap().total();
    // Four global index records fit in 13 granules; the state is in a separate pool.
    let short = QFN_STATE + 13 * 4096;
    let room = short + layout.snapshot_metadata(short, CHECKPOINT);
    let old =
        HostKvBudget::fit(layout, limits(device, 4 * (arena + room)), CHECKPOINT, None).unwrap();
    assert_eq!(old.snapshot_bytes as u64, short);
    assert_eq!(old.host_pages, 16_384);
    // Capture doesn't need RAM for a complete snapshot, even with a larger live state.
    let held = Some((&old, HostKvFit::Verify));
    let ram = 4 * (arena + room);
    let fit = HostKvBudget::fit(layout, limits(device, ram), CHECKPOINT + 4096, held).unwrap();
    assert_eq!(fit.snapshot_bytes, old.snapshot_bytes);
    for (available, expected) in [
        (ram + 4096 * 4, short),
        (ram - 1, short - 4096),
        // The first page of payload brings the whole fixed part of the directory with it.
        (4 * (arena + layout.snapshot_metadata(4096, CHECKPOINT)), 0),
        (4 * arena, 0),
    ] {
        let fit = HostKvBudget::fit(layout, limits(device, available), CHECKPOINT, held).unwrap();
        assert_eq!(fit.snapshot_bytes as u64, expected);
        assert_eq!((fit.blocks, fit.host_pages), (old.blocks, old.host_pages));
        assert_eq!(fit.host_budget_bytes, available.min(ram));
    }
    assert!(HostKvBudget::fit(layout, limits(device, 4 * arena - 1), CHECKPOINT, held).is_err());

    let full = QFN_FIRST_SNAPSHOT + layout.snapshot_metadata(QFN_FIRST_SNAPSHOT, CHECKPOINT);
    for (remainder, cap) in [
        (full - 1, QFN_FIRST_SNAPSHOT - 4096),
        (full, QFN_FIRST_SNAPSHOT),
    ] {
        let fit = HostKvBudget::fit(
            layout,
            limits(device, 4 * (arena + remainder)),
            CHECKPOINT,
            None,
        )
        .unwrap();
        assert_eq!((fit.host_pages, fit.snapshot_bytes), (16_384, cap as usize));
    }
}

/// `--hostkv-ram-gb 0.2873999550938606 --max-context 8192 --max-concurrency 1` leaves room for
/// one block and its state, to the byte.
// Extra descriptors come out of the optional history budget. Keep
// exact byte checks for both builds, including the one-byte cutoff.
const fn by_depth<T: Copy>(one: T, two: T) -> T {
    [one, two][onecat_hostkv::prefix::COPY_DEPTH - 1]
}

#[test]
fn ram_below_the_first_endpoint_plans_no_payload_and_the_same_active_blocks() {
    const FIRST: u64 = QFN_STATE + 16_384;
    const RAM: u64 = 4 * by_depth(77_148_338, 78_237_874);
    let base = qfn_layout(4, false);
    let shape = Shape {
        context: 8192,
        decode_seqs: 1,
        read_seqs: 1,
        ..base.shape
    };
    let layout = Layout::new(base.geometry, shape, base.meta).unwrap();
    let limits = |ram| Limits {
        max_requests: 1,
        ..limits(u64::MAX, ram)
    };
    let sizes = |fit: &HostKvBudget| (fit.blocks, fit.host_pages, fit.snapshot_bytes as u64);
    let fit = |ram, state, held| HostKvBudget::fit(layout, limits(ram), state, held).unwrap();

    let full = fit(RAM, CHECKPOINT, None);
    assert_eq!(full.host_arena_bytes_per_rank, 46_649_344);
    assert_eq!(
        layout.snapshot_metadata(FIRST, CHECKPOINT),
        by_depth(1_417_394, 2_506_930)
    );
    let short = fit(RAM - 1, CHECKPOINT, None);
    for phase in [HostKvFit::Load, HostKvFit::Wake, HostKvFit::Verify] {
        assert_eq!(
            sizes(&fit(RAM, CHECKPOINT, Some((&full, phase)))),
            (512, 256, FIRST)
        );
        for old in [&full, &short] {
            let fit = fit(RAM - 1, CHECKPOINT, Some((old, phase)));
            assert_eq!(sizes(&fit), (512, 256, 0), "{phase:?}");
        }
    }

    // The captured state decides, whether the estimate was too small or too large.
    let verify = |old, state| sizes(&fit(RAM, state, Some((old, HostKvFit::Verify))));
    assert_eq!(verify(&full, QFN_STATE + 1), (512, 256, 0));
    let over = fit(RAM, QFN_STATE + 1, None);
    assert_eq!(sizes(&over), (512, 256, 0));
    assert_eq!(verify(&over, CHECKPOINT), (512, 256, FIRST));
    // More RAM than committed adds nothing.
    let more = fit(2 * RAM, CHECKPOINT, Some((&short, HostKvFit::Verify)));
    assert_eq!(
        (sizes(&more), more.host_budget_bytes),
        ((512, 256, 0), RAM - 1)
    );
}

#[test]
fn pageable_pools_round_their_own_slabs() {
    let layout = qfn_layout(4, false);
    let index = PageShape::new(
        layout.geometry.index_block_bytes() as usize,
        layout.geometry.layers() as usize,
    )
    .unwrap();
    let state = PageShape::new(CHECKPOINT as usize, 1).unwrap();
    assert_eq!(index.packed_bytes(0) + state.packed_bytes(0), 0);
    assert_eq!(index.packed_bytes(1), 4 * 4096);
    assert_eq!(index.packed_bytes(4), 13 * 4096);
    assert_eq!(index.packed_bytes(77), 19 * 13 * 4096 + 4 * 4096);
    assert_eq!(state.packed_bytes(2), 2 * u128::from(QFN_STATE));
    assert_eq!(index.packed_bytes(32_768), u128::from(QFN_INDEX));

    // A non-4K-aligned full slab still rounds before the next slab starts.
    let sharded = PageShape::new(13 * 132, 13).unwrap();
    assert_eq!(sharded.packed_bytes(951), 2 * 815_104 + 4096);
}

#[test]
fn qfn_tp4_512k_144_gib_sizes_snapshots_for_all_mapped_pages() {
    // C16, MTP5, replicated FP16 index, single path. Use the same remaining
    // device budget for both KV codecs; weight/native charges are out of Layout.
    let base = qfn_layout(4, false);
    let device = 3_676_170_195;
    let ram = 144 << 30;
    let share = ram / 4;
    let w = base.context_pages();
    for (data, scale, blocks, pages, arena, cap, floor) in [
        (
            8192,
            0,
            36_860,
            by_depth(159_749, 159_734),
            by_depth(34_054_717_728, 34_051_521_888),
            by_depth(4_543_938_560, 4_543_467_520),
            14_039_646_208,
        ),
        (
            4096,
            64,
            154_063,
            by_depth(281_940, 281_913),
            by_depth(30_532_866_944, 30_529_936_576),
            by_depth(8_029_614_080, 8_028_880_896),
            7_169_376_256,
        ),
    ] {
        let layout = Layout::new(
            Geometry {
                page: PageBytes::new(16, data, scale).unwrap(),
                ..base.geometry
            },
            base.shape,
            base.meta,
        )
        .unwrap();
        assert_eq!(layout.host(w, 0).unwrap().total() * 4, floor);
        let fit = HostKvBudget::fit(layout, limits(device, ram), CHECKPOINT, None).unwrap();
        assert_eq!((fit.blocks, fit.host_pages), (blocks, pages));
        assert_eq!(layout.snapshot_payload(share - arena, CHECKPOINT), cap);
        assert!(fit.snapshot_bytes as u64 > cap);
        let count = (pages as u64 - layout.geometry.local_blocks(blocks as u64))
            / CHECKPOINT.div_ceil(layout.geometry.page_bytes());
        assert_eq!(
            fit.snapshot_bytes - fit.pageable_bytes(),
            (count * CHECKPOINT) as usize
        );
        assert_eq!(fit.host_arena_bytes_per_rank, arena);
        assert_eq!(fit.limit, HostKvLimit::Device);
        let index = layout.geometry.index_block_bytes();
        let target = |p: u64| (2 * p).div_ceil(w) * QFN_STATE + align_up(2 * p * index, 4096);
        let charged = |bytes: u64| bytes + layout.snapshot_metadata(bytes, CHECKPOINT);
        assert!(target(fit.host_pages as u64) <= cap);
        assert!(
            arena + charged(fit.pageable_bytes() as u64) + layout.mapped_metadata(count) <= share
        );
        let next = fit.host_pages as u64 + 1;
        assert!(layout.host(blocks as u64, next).unwrap().total() + charged(target(next)) > share);

        // These caps used to reject even C1. The full active request still fits,
        // along with a shorter checkpoint but not the full-length snapshot.
        let (gib, short_cap) = if scale == 0 {
            (14, by_depth(236_814_336, 233_172_992))
        } else {
            (8, by_depth(342_712_320, 339_070_976))
        };
        let low = Limits {
            max_requests: 1,
            ..limits(device, gib << 30)
        };
        let fit = HostKvBudget::fit(layout, low, CHECKPOINT, None).unwrap();
        assert_eq!(
            (fit.blocks, fit.host_pages, fit.snapshot_bytes),
            (32_768, 16_384, short_cap)
        );
    }
}

#[test]
fn binary_gib_explicit_cap_and_auto_distinguish_an_exhausted_cap() {
    assert_eq!(hostkv_cap_bytes(0.0).unwrap(), None);
    assert_eq!(hostkv_cap_bytes(144.5).unwrap(), Some(155_155_693_568));
    assert_eq!(
        hostkv_cap_bytes(0.5 / (1u64 << 30) as f64).unwrap(),
        Some(0)
    );
    for bad in [-1.0, f64::NAN, f64::INFINITY, 2f64.powi(34)] {
        assert!(hostkv_cap_bytes(bad).is_err());
    }
}

/// TP4 INT8 KV with the sharded INT8 index: the smallest payload per directory record.
fn sharded(c: u64, lane: bool) -> Layout {
    let base = qfn_layout(4, lane);
    let geometry = Geometry {
        index: IndexBytes(132),
        ..base.geometry
    };
    let shape = Shape {
        decode_seqs: c,
        ..base.shape
    };
    Layout::new(geometry, shape, base.meta).unwrap()
}

#[test]
fn the_directory_comes_out_of_the_snapshots_and_never_out_of_b() {
    // The first budget is exactly 8 full-length requests and slabs for 8 endpoints of
    // 32,300 blocks. It left nothing for the directory of those slabs.
    const EIGHT: u64 = 8 * QFN_STATE + 8 * 68 * 815_104;
    let small = sharded(8, false);
    let floor = small.host(262_144, 0).unwrap().total();
    assert_eq!((floor, EIGHT), (14_206_173_184, 675_938_304));
    assert_eq!(4 * (floor + EIGHT), 59_528_445_952); // 55.440185546875 GiB
    // B, pages, snapshot cap and directory per rank.
    for (share, c, lane, blocks, pages, cap, directory) in [
        (
            floor + EIGHT,
            8,
            false,
            262_144,
            131_072,
            by_depth(634_249_216, 630_751_232),
            by_depth(41_687_768, 45_185_450),
        ),
        (
            36 << 30,
            16,
            false,
            524_288,
            by_depth(339_617, 339_584),
            by_depth(1_775_988_736, 1_775_943_680),
            by_depth(100_819_172, 104_487_092),
        ),
        (
            36 << 30,
            16,
            true,
            524_288,
            by_depth(339_580, 339_547),
            by_depth(1_775_849_472, 1_775_755_264),
            by_depth(100_812_582, 104_477_080),
        ),
        // Just the active requests: nothing is left to save prefixes.
        (floor, 8, false, 262_144, 131_072, 0, 0),
    ] {
        let layout = sharded(c, lane);
        let limits = Limits {
            max_requests: c,
            ..limits(u64::MAX, 4 * share)
        };
        let fit = HostKvBudget::fit(layout, limits, CHECKPOINT, None).unwrap();
        assert_eq!((fit.blocks, fit.host_pages), (blocks, pages));
        let room = share - fit.host_arena_bytes_per_rank;
        assert_eq!(layout.snapshot_payload(room, CHECKPOINT), cap);
        let count = (pages as u64 - layout.geometry.local_blocks(blocks as u64))
            / CHECKPOINT.div_ceil(layout.geometry.page_bytes());
        assert_eq!(
            fit.snapshot_bytes - fit.pageable_bytes(),
            (count * CHECKPOINT) as usize
        );
        assert_eq!(layout.snapshot_metadata(cap, CHECKPOINT), directory);
        let directory = layout.snapshot_metadata(fit.pageable_bytes() as u64, CHECKPOINT)
            + layout.mapped_metadata(count);
        let unused = room - fit.pageable_bytes() as u64 - directory;
        assert!(unused < 2 * 4096, "{unused} B");
        if c == 16 {
            // All 16 full-length histories fit with one endpoint each.
            let index = PageShape::new(
                layout.geometry.index_block_bytes() as usize,
                layout.geometry.layers() as usize,
            )
            .unwrap();
            let all = 16 * u128::from(QFN_STATE) + index.packed_bytes(QFN_B);
            assert!(all < fit.pageable_bytes() as u128);
        }
    }
}

#[test]
fn the_native_ratio_and_active_floor_limit_the_checkpoint_reservation() {
    let slot = CHECKPOINT - 16;
    for tp in [2, 4] {
        let layout = qfn_layout(tp, true);
        let active = layout.device(QFN_B, 0).unwrap().total();
        let ram = layout.host(QFN_B, 0).unwrap().total() * tp;
        for (spare, ratio, host, expected) in [
            (slot - 1, 0.5, 144 << 30, 1),
            (slot, 0.5, 144 << 30, 2),
            (15 * slot, 0.5, 144 << 30, 16),
            (15 * slot, 0.5, ram, 1),
            (
                15 * slot,
                0.05,
                144 << 30,
                ((active + 16 * slot) / 20 / slot).min(16),
            ),
        ] {
            let limits = limits(active + spare, host);
            let mut budget = HostKvBudget::fit(layout, limits, CHECKPOINT, None).unwrap();
            let slots = budget.reserve_batch(&layout, limits, slot, ratio).unwrap();
            assert_eq!((budget.blocks, slots), (QFN_B as usize, expected as usize));
            let reserve = (expected - 1) * slot;
            assert_eq!(budget.extra_snapshot_bytes_per_rank, reserve);
            assert!(budget.device_bytes_per_rank + reserve <= active + spare);
            let next = layout.device(QFN_B, budget.extra_slots as u64 + 1).unwrap();
            assert!(next.total() + reserve > active + spare);
        }
    }
}

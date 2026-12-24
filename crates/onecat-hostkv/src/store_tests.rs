// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::cell::{Cell, RefCell};
use std::collections::HashSet;

use super::*;

thread_local! {
    static PEAK: Cell<usize> = const { Cell::new(0) };
    /// Leases of a restore that ends after this many more idle checks, amid a save.
    static ENDING: RefCell<(usize, Vec<Lease>)> = const { RefCell::new((0, Vec::new())) };
}

/// Payload of both pools at a layout change, with every buffer that exists right then.
pub(super) fn note_peak(bytes: usize) {
    PEAK.set(PEAK.get().max(bytes));
}

pub(super) fn note_idle_check() {
    ENDING.with_borrow_mut(|(checks, leases)| match checks.checked_sub(1) {
        Some(left) => *checks = left,
        None => leases.clear(),
    });
}

/// Large enough for several partial slabs left behind by overlapping restores.
const CAP: usize = 9 * SLAB_BYTES;
const WIDTH: usize = 132; // INT8 index share of one block on TP4
const LAYERS: usize = 13;
const QFN_STATE: usize = 29_062_160;

fn store(state: usize, width: usize, layers: usize, cap: usize) -> SnapshotStore {
    SnapshotStore::new(
        PageShape::new(state, 1).unwrap(),
        PageShape::new(width * layers, layers).unwrap(),
        cap,
    )
    .unwrap()
}

/// Pages of a save that is still copying: states first, then index pages.
fn save(s: &mut SnapshotStore, states: usize, pages: usize) -> Result<Vec<Lease>> {
    for (kind, capacity, bytes) in s.reserve(states, pages)?.slabs {
        s.add_slab(kind, capacity, zeroed(bytes)?);
    }
    let mut leases = s.take(Kind::State, states)?;
    leases.extend(s.take(Kind::Index, pages)?);
    Ok(leases)
}

fn settle(s: &mut SnapshotStore, leases: Vec<Lease>, states: &[u64], pages: &[u64], keep: bool) {
    let slots: Vec<_> = leases.iter().map(|l| l.slot).collect();
    drop(leases);
    let kinds = states.iter().map(|&id| (Kind::State, id));
    let ids = kinds.chain(pages.iter().map(|&id| (Kind::Index, id)));
    for ((kind, id), slot) in ids.zip(slots) {
        s.settle(kind, id, slot, keep);
    }
}

fn save_done(s: &mut SnapshotStore, states: &[u64], pages: &[u64]) -> Result<()> {
    let leases = save(s, states.len(), pages.len())?;
    settle(s, leases, states, pages, true);
    Ok(())
}

fn read(s: &mut SnapshotStore, kind: Kind, ids: &[u64]) -> Result<Vec<Lease>> {
    s.read(kind, ids.iter().copied())
}

fn stripe(l: &Lease, layer: usize, width: usize) -> std::ops::Range<usize> {
    let from = (layer * l.slab.capacity() + l.slot.page) * width;
    from..from + width
}

/// Every layer of a page gets its own bytes, so a wrong stripe cannot pass.
fn mark(l: &Lease, id: u64, layers: usize, width: usize) {
    for layer in 0..layers {
        l.slab.write()[stripe(l, layer, width)].fill((id * 31 + layer as u64 * 7 + 1) as u8);
    }
}

fn check(l: &Lease, id: u64, layers: usize, width: usize) {
    for layer in 0..layers {
        let want = (id * 31 + layer as u64 * 7 + 1) as u8;
        assert!(
            l.slab.read()[stripe(l, layer, width)]
                .iter()
                .all(|&b| b == want),
            "record {id} layer {layer}"
        );
    }
}

#[test]
fn a_growing_tail_moves_layers_only_while_no_copy_uses_it() {
    let mut s = store(8, WIDTH, LAYERS, SLAB_BYTES);
    let leases = save(&mut s, 0, 2).unwrap();
    for (l, id) in leases.iter().zip(1..) {
        assert_eq!(l.slab.capacity(), 2);
        mark(l, id, LAYERS, WIDTH);
    }
    settle(&mut s, leases, &[], &[1, 2], true);

    // A restore planned layer 2 of page 0 at 528 B. Capacity 4 would put it at 1,056 B.
    let held = read(&mut s, Kind::Index, &[1]).unwrap();
    assert_eq!(stripe(&held[0], 2, WIDTH).start, 528);
    let new = save(&mut s, 0, 1).unwrap();
    assert_ne!(new[0].slot.slab, held[0].slot.slab);
    assert_eq!(stripe(&held[0], 2, WIDTH).start, 528);
    check(&held[0], 1, LAYERS, WIDTH);
    mark(&new[0], 3, LAYERS, WIDTH);
    settle(&mut s, new, &[], &[3], true);

    // Idle again: the next page extends a slab in place and nothing is lost.
    drop(held);
    save_done(&mut s, &[], &[4, 5, 6]).unwrap();
    let held = read(&mut s, Kind::Index, &[1, 2, 3]).unwrap();
    assert!(held.iter().any(|l| l.slab.capacity() > 2));
    for (l, id) in held.iter().zip(1..) {
        check(l, id, LAYERS, WIDTH);
    }
}

#[test]
fn records_exist_only_between_a_complete_save_and_their_removal() {
    let p = HOST_PAGE_BYTES;
    let mut s = store(p, p, 1, SLAB_BYTES);
    let filling = save(&mut s, 1, 1).unwrap();
    assert!(!s.contains(1) && !s.contains(2));
    assert_eq!((s.states.free(), s.indices.free()), (0, 0));
    settle(&mut s, filling, &[1], &[2], true);
    assert!(
        read(&mut s, Kind::Index, &[2, 3]).is_err(),
        "one is missing"
    );
    assert!(read(&mut s, Kind::State, &[2]).is_err(), "wrong kind");
    assert!(read(&mut s, Kind::State, &[1]).is_ok());

    // A failed save returns its pages and leaves the others alone.
    let filling = save(&mut s, 1, 1).unwrap();
    settle(&mut s, filling, &[3], &[4], false);
    assert!(!s.contains(3) && !s.contains(4) && s.contains(1) && s.contains(2));

    // Removing twice, or what this rank never kept, changes nothing.
    s.remove(&[1, 3, 99]);
    s.remove(&[1]);
    assert_eq!((s.states.free(), s.indices.free()), (2, 1));
    assert!(s.contains(2));
}

#[test]
fn a_save_over_the_cap_changes_nothing() {
    let p = HOST_PAGE_BYTES;
    let mut s = store(p, p / 2, 1, 3 * p);
    save_done(&mut s, &[1], &[2, 3, 4]).unwrap();
    assert_eq!(s.bytes(), 3 * p);
    assert!(s.reserve(0, 2).is_err());
    assert!(s.reserve(1, 0).is_err());
    assert_eq!((s.bytes(), s.indices.free()), (3 * p, 1));
    save_done(&mut s, &[], &[5]).unwrap();
    s.remove(&[2, 3, 4]);
    // One live page is packed so that another state fits.
    save_done(&mut s, &[6], &[]).unwrap();
    assert_eq!(s.bytes(), 3 * p);
    assert!(read(&mut s, Kind::Index, &[5]).is_ok());
}

#[test]
fn free_states_are_reused_and_live_ones_never_move() {
    let p = HOST_PAGE_BYTES;
    let mut s = store(2 * SLAB_BYTES, p, 1, 4 * SLAB_BYTES + p);
    save_done(&mut s, &[1], &[]).unwrap();
    save_done(&mut s, &[2], &[]).unwrap();
    s.remove(&[1]);
    let live = s.records[&2].slot;
    save_done(&mut s, &[3], &[4]).unwrap();
    assert_eq!(s.bytes(), 4 * SLAB_BYTES + p);
    s.remove(&[3]);
    // Packing for index pages drops the free state and keeps the live one in place.
    save_done(&mut s, &[], &[5, 6]).unwrap();
    assert_eq!(s.bytes(), 2 * SLAB_BYTES + 3 * p);
    assert_eq!(s.records[&2].slot, live);
}

#[test]
fn production_endpoints_fit_the_same_caps_as_an_empty_store() {
    let index = |pages: usize| rounded(pages * WIDTH * LAYERS);
    let ids = |start: u64, n: u64| (start..start + n).collect::<Vec<_>>();
    // One 32K session at --hostkv-ram-gb 2.19 grows turn by turn, then restarts.
    let mut s = store(QFN_STATE, WIDTH, LAYERS, 32_590_440);
    let mut live = Vec::new();
    for (turn, pages) in [42, 84, 126, 168, 210, 252].into_iter().enumerate() {
        s.remove(&live);
        live = ids(10_000 * (turn as u64 + 1), pages + 1);
        save_done(&mut s, &live[..1], &live[1..]).unwrap();
    }
    assert_eq!(s.bytes(), 29_065_216 + index(252));
    s.remove(&live);
    let full = ids(90_000, 2_048);
    save_done(&mut s, &full[..1], &full[1..]).unwrap();
    assert_eq!(s.bytes(), 32_579_584);

    // Short endpoints left behind at the end of a recycled slab still pack.
    let mut s = store(QFN_STATE, WIDTH, LAYERS, 87_440_232);
    let (x, y, z, t) = (ids(1, 610), ids(1_000, 3), ids(2_000, 3), ids(3_000, 3));
    save_done(&mut s, &x[..1], &x[1..]).unwrap();
    save_done(&mut s, &y[..1], &y[1..]).unwrap();
    s.remove(&x);
    save_done(&mut s, &z[..1], &z[1..]).unwrap();
    save_done(&mut s, &t[..1], &t[1..]).unwrap();
    assert!(s.bytes() <= 87_440_232);
    let slots: HashSet<_> = [&y, &z, &t]
        .into_iter()
        .flat_map(|r| {
            r.iter()
                .map(|id| s.records[id].slot)
                .map(|x| (x.slab, x.page))
        })
        .collect();
    assert!(slots.len() >= 6);
}

/// A 29 MB state next to replicated FP16 index pages. Packing only has to drop the free
/// state and cut the index, without room for a second state.
#[test]
fn packing_never_buffers_a_production_state() {
    const PAGE: usize = 13 * 1024;
    let state = rounded(QFN_STATE);
    let cap = 2 * state + rounded(PAGE);
    let mut s = store(QFN_STATE, 1024, 13, cap);
    save_done(&mut s, &[1], &[3]).unwrap();
    let live = save(&mut s, 1, 0).unwrap();
    live[0].slab.write()[QFN_STATE - 1] = 0x5a;
    let address = live[0].slab.read().as_ptr();
    settle(&mut s, live, &[2], &[], true);
    assert_eq!(s.bytes(), cap);
    s.remove(&[1]);
    PEAK.set(0);
    save_done(&mut s, &[], &[4]).unwrap();
    assert_eq!(s.bytes(), state + rounded(2 * PAGE));
    assert!(PEAK.get() <= cap + PACK_BYTES, "{}", PEAK.get());
    let live = read(&mut s, Kind::State, &[2]).unwrap();
    assert_eq!(live[0].slab.read()[QFN_STATE - 1], 0x5a);
    assert_eq!(
        live[0].slab.read().as_ptr(),
        address,
        "a live state stays put"
    );
}

/// Two half-empty slabs become one slab, so that a state fits beside them.
#[test]
fn packing_merges_two_slabs_within_its_bound() {
    const W: usize = 700;
    const L: usize = 3;
    let ids = |from: u64| (from..from + 300).collect::<Vec<_>>();
    let (a, b) = (ids(1_000), ids(2_000));
    let index = rounded(300 * W * L);
    let mut s = store(4 * SLAB_BYTES, W, L, 4 * SLAB_BYTES + rounded(430 * W * L));
    let mut held = Vec::new();
    for (ids, retained) in [(&a, 250), (&b, 0)] {
        let leases = save(&mut s, 0, 300).unwrap();
        for (l, &id) in leases.iter().zip(ids) {
            mark(l, id, L, W);
        }
        settle(&mut s, leases, &[], ids, true);
        // Keeps the second save from extending the first slab.
        held.extend(read(&mut s, Kind::Index, &ids[retained..=retained]).unwrap());
    }
    assert_eq!(s.bytes(), 2 * index);
    s.remove(&a[..200]);
    s.remove(&b[100..]);
    // Both slabs are still being read, so neither may move.
    assert!(s.reserve(1, 230).is_err());
    assert_eq!(s.bytes(), 2 * index);
    held.clear();
    PEAK.set(0);
    let leases = save(&mut s, 1, 230).unwrap();
    assert_eq!(s.bytes(), s.cap);
    assert!(PEAK.get() > 0 && PEAK.get() <= s.cap + PACK_BYTES);
    assert!(
        leases[1..]
            .iter()
            .all(|l| l.slot.slab == leases[1].slot.slab)
    );
    drop(leases);
    for kept in [&a[200..], &b[..100]] {
        for (l, &id) in read(&mut s, Kind::Index, kept).unwrap().iter().zip(kept) {
            check(l, id, L, W);
        }
    }
}

/// A restore drops its leases without the store lock, so a slab in use may turn idle at
/// any point of a save. Wherever that is, a save that fits exactly is accepted.
#[test]
fn a_restore_ending_during_a_save_never_costs_the_save() {
    let p = HOST_PAGE_BYTES;
    // Pages take 3.25 granules: 4 need 13, 5 need 17, 1 needs 4 and 2 need 7.
    let cap = 4 * SLAB_BYTES + (13 + 7) * p;
    let mut refused = Vec::new();
    for checks in 0.. {
        let mut s = store(SLAB_BYTES, FP16_WIDTH, LAYERS, 8 * SLAB_BYTES);
        save_done(&mut s, &[101, 102, 103], &[]).unwrap();
        let mut held = Vec::new();
        for ids in [[1, 2, 3, 4], [5, 6, 7, 8]] {
            let leases = save(&mut s, 0, 4).unwrap();
            for (l, id) in leases.iter().zip(ids) {
                mark(l, id, LAYERS, FP16_WIDTH);
            }
            settle(&mut s, leases, &[], &ids, true);
            // The first slab is in use, so the second save opens another.
            held = read(&mut s, Kind::Index, &[1, 2, 3, 4]).unwrap();
        }
        s.remove(&[6, 7, 8]);
        s.cap = cap;

        PEAK.set(0);
        ENDING.set((checks, held));
        let saved = save(&mut s, 1, 1);
        let (_, held) = ENDING.take();
        for (l, id) in held.iter().zip(1..) {
            check(l, id, LAYERS, FP16_WIDTH);
        }
        match saved {
            Ok(leases) => {
                mark(&leases[1], 9, LAYERS, FP16_WIDTH);
                settle(&mut s, leases, &[104], &[9], true);
                assert_eq!(s.bytes(), cap);
            }
            Err(err) => refused.push(format!("after {checks} checks: {err}")),
        }
        assert!(PEAK.get() <= cap + PACK_BYTES);
        let ids = [1, 2, 3, 4, 5];
        for (l, id) in read(&mut s, Kind::Index, &ids).unwrap().iter().zip(ids) {
            check(l, id, LAYERS, FP16_WIDTH);
        }
        if !held.is_empty() {
            assert!(checks > 10, "the restore must have ended within the save");
            break; // it outlived the save
        }
    }
    assert!(refused.is_empty(), "{refused:#?}");
}

const FP16_WIDTH: usize = 1024; // replicated FP16 index of one block
/// Room for five FP16 pages, which leave padding, while four fill their granules exactly.
/// The same goes for 78 and 76 pages in a slab of 1 MiB.
const SMALL_SLAB: usize = 17 * HOST_PAGE_BYTES;

/// Build `(slabs, pages, live pages)` groups the way saves during a restore do, take the
/// footprint as the cap, then save one more state and `new` pages. Returns the cap, the
/// peak and the final footprint.
fn repack(
    slab: usize,
    (state, states): (usize, u64),
    groups: &[(usize, u64, usize)],
    new: u64,
) -> (usize, usize, usize) {
    let mut s = SnapshotStore::new(
        PageShape::within(slab, state, 1).unwrap(),
        PageShape::within(slab, FP16_WIDTH * LAYERS, LAYERS).unwrap(),
        1 << 30,
    )
    .unwrap();
    for id in 1..=states {
        save_done(&mut s, &[id], &[]).unwrap();
    }
    let (mut id, mut held, mut live, mut gone) = (1_000, Vec::new(), Vec::new(), Vec::new());
    for &(slabs, pages, keep) in groups {
        for _ in 0..slabs {
            let ids: Vec<_> = (id..id + pages).collect();
            id += pages;
            let leases = save(&mut s, 0, ids.len()).unwrap();
            for (l, &id) in leases.iter().zip(&ids) {
                mark(l, id, LAYERS, FP16_WIDTH);
            }
            settle(&mut s, leases, &[], &ids, true);
            held.extend(read(&mut s, Kind::Index, &ids[..1]).unwrap());
            live.extend_from_slice(&ids[..keep]);
            gone.extend_from_slice(&ids[keep..]);
        }
    }
    held.clear();
    s.remove(&gone);
    s.cap = s.bytes();
    PEAK.set(s.bytes());
    let ids: Vec<_> = (id..id + new).collect();
    save_done(&mut s, &[states + 1], &ids).unwrap();
    assert!(s.bytes() <= s.cap);
    for (l, &id) in read(&mut s, Kind::Index, &live).unwrap().iter().zip(&live) {
        check(l, id, LAYERS, FP16_WIDTH);
    }
    (s.cap, PEAK.get(), s.bytes())
}

#[test]
fn packing_many_slabs_adds_up_no_padding() {
    let cases: [(_, &[_], _); 3] = [
        // Releasing the empty slabs is enough.
        ((131_072, 3), &[(48, 4, 4), (16, 3, 3), (8, 4, 0)], 1),
        // One live page in each of them.
        ((131_072, 3), &[(48, 4, 4), (16, 3, 3), (8, 4, 1)], 1),
        // No free page anywhere: only merging into new slabs helps.
        ((20_480, 0), &[(24, 3, 3)], 0),
    ];
    for (state, groups, new) in cases {
        let (cap, peak, _) = repack(SMALL_SLAB, state, groups, new);
        assert!(peak <= cap + 2 * SMALL_SLAB, "{peak} B, cap {cap} B");
        assert_eq!(peak > cap, new == 0, "{peak} B, cap {cap} B");
    }
}

/// The production layout behind the small one, with 47,328 pages in 624 slabs.
#[test]
#[ignore = "needs 720 MB of RAM"]
fn packing_a_production_store_stays_within_its_bound() {
    for keep in [0, 1] {
        let groups = [(576, 76, 76), (16, 72, 72), (32, 75, keep)];
        let (cap, peak, end) = repack(SLAB_BYTES, (QFN_STATE, 3), &groups, 1);
        println!("live {keep}: cap {cap} B, peak {peak} B, end {end} B");
        assert_eq!(cap, 717_258_752);
        assert!(peak <= cap + PACK_BYTES);
    }
}

#[test]
fn a_full_slab_has_the_least_padding() {
    assert_eq!(PageShape::new(13 * 1024, 13).unwrap().full, 76);
    assert_eq!(PageShape::new(QFN_STATE, 1).unwrap().full, 1);
    assert_eq!(PageShape::new(13 * 132, 13).unwrap().full, 475);
    for bytes in (1..3_000).chain([6_864, 13_312, 26_624, 300_000, SLAB_BYTES, QFN_STATE]) {
        let shape = PageShape::new(bytes, 1).unwrap();
        let full = shape.slab_bytes(shape.full);
        assert!(full <= SLAB_BYTES || shape.full == 1);
        for pages in (1..=SLAB_BYTES / bytes).step_by(7).chain([1, shape.full]) {
            assert!(
                full * pages <= shape.slab_bytes(pages) * shape.full,
                "{bytes}"
            );
        }
    }
}

/// Small slabs make many merges cheap to test. Both pools hold several records per slab.
#[test]
fn random_repacking_keeps_its_bound_and_never_gives_up_midway() {
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % n as u64) as usize
    };
    let mut above = 0;
    for (state, index) in [
        (5_000, 13_312),
        (13_312, 2_100),
        (100_000, 6_864),
        (900, 1_716),
    ] {
        let mut s = SnapshotStore::new(
            PageShape::within(SMALL_SLAB, state, 1).unwrap(),
            PageShape::within(SMALL_SLAB, index, 1).unwrap(),
            40 * SMALL_SLAB,
        )
        .unwrap();
        let (mut id, mut refused) = (0, 0);
        let mut live: Vec<(Kind, u64)> = Vec::new();
        let mut held: Vec<(u64, Lease)> = Vec::new();
        PEAK.set(0);
        for _ in 0..4_000 {
            match next(8) {
                0..=3 => {
                    let (states, pages) = (next(3), 1 + next(3 * SMALL_SLAB / index));
                    if !held.is_empty() && next(2) == 0 {
                        let (_, lease) = held.swap_remove(next(held.len()));
                        ENDING.set((next(200), vec![lease]));
                    }
                    let saved = save(&mut s, states, pages);
                    ENDING.take();
                    match saved {
                        Ok(leases) => {
                            let ids: Vec<_> = (id..).take(leases.len()).collect();
                            id += ids.len() as u64;
                            settle(&mut s, leases, &ids[..states], &ids[states..], true);
                            live.extend(ids[..states].iter().map(|&id| (Kind::State, id)));
                            live.extend(ids[states..].iter().map(|&id| (Kind::Index, id)));
                        }
                        Err(err) => {
                            assert!(!err.to_string().contains("after packing"), "{err}");
                            refused += 1;
                        }
                    }
                }
                4..=5 if !live.is_empty() => {
                    for _ in 0..next(live.len() / 4 + 2).min(live.len()) {
                        let (kind, id) = live.swap_remove(next(live.len()));
                        if held.iter().any(|h| h.0 == id) {
                            live.push((kind, id));
                        } else {
                            s.remove(&[id]);
                        }
                    }
                }
                6 if !live.is_empty() && held.len() < 6 => {
                    let (kind, id) = live[next(live.len())];
                    held.extend(
                        read(&mut s, kind, &[id])
                            .unwrap()
                            .into_iter()
                            .map(|l| (id, l)),
                    );
                }
                _ if !held.is_empty() => drop(held.swap_remove(next(held.len()))),
                _ => {}
            }
            assert!(s.bytes() <= s.cap);
            assert!(PEAK.get() <= s.cap + 2 * SMALL_SLAB, "{} B", PEAK.get());
            for pool in [&s.states, &s.indices] {
                for (_, e) in pool.entries() {
                    let bytes = pool.shape.slab_bytes(e.slab.capacity);
                    assert_eq!(e.slab.read().capacity(), bytes);
                }
            }
            assert_eq!(s.records.len(), live.len());
        }
        assert!(refused > 20, "the cap must bind");
        above = above.max(PEAK.get().saturating_sub(s.cap));
    }
    assert!(above > SMALL_SLAB / 2, "merging must have been needed");
}

/// Random saves, removals and overlapping restores against a list of live IDs.
#[test]
fn random_lifetimes_keep_bytes_cap_and_layout() {
    const W: usize = 700;
    const L: usize = 3;
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % n
    };
    let cap = CAP;
    let mut s = store(3 * HOST_PAGE_BYTES, W, L, cap);
    PEAK.set(0);
    let (mut live, mut id): (Vec<u64>, u64) = (Vec::new(), 0);
    let mut reads: Vec<(Vec<u64>, Vec<Lease>, Vec<usize>)> = Vec::new();
    let (mut refused, mut extra) = (0, 0);
    for _ in 0..4_000 {
        match next(10) {
            0..=4 => {
                let n = 1 + next(260);
                let ids: Vec<_> = (id..id + n).collect();
                id += n;
                match save(&mut s, 0, ids.len()) {
                    Ok(leases) => {
                        for (l, &id) in leases.iter().zip(&ids) {
                            mark(l, id, L, W);
                        }
                        settle(&mut s, leases, &[], &ids, true);
                        live.extend(ids);
                    }
                    Err(_) => refused += 1,
                }
            }
            5..=6 if !live.is_empty() => {
                let from = next(live.len() as u64) as usize;
                let to = (from + 1 + next(500) as usize).min(live.len());
                let reading: HashSet<_> = reads.iter().flat_map(|(ids, ..)| ids).collect();
                let (kept, gone): (Vec<_>, Vec<_>) =
                    live.drain(from..to).partition(|id| reading.contains(id));
                live.extend(kept);
                s.remove(&gone);
            }
            7..=8 if !live.is_empty() && reads.len() < 6 => {
                let at = next(live.len() as u64) as usize;
                let ids = live[at..(at + 40).min(live.len())].to_vec();
                let leases = read(&mut s, Kind::Index, &ids).unwrap();
                let shape = leases.iter().map(|l| l.slab.capacity()).collect();
                reads.push((ids, leases, shape));
            }
            _ if !reads.is_empty() => {
                let (ids, leases, shape) = reads.remove(next(reads.len() as u64) as usize);
                for ((l, &id), &capacity) in leases.iter().zip(&ids).zip(&shape) {
                    assert_eq!(l.slab.capacity(), capacity);
                    check(l, id, L, W);
                }
            }
            _ => {}
        }
        assert!(s.bytes() <= cap);
        extra = extra.max(PEAK.get().saturating_sub(cap));
    }
    assert!(refused > 20, "the cap must bind");
    assert!(extra <= PACK_BYTES, "{extra} B above the cap");
    drop(reads);
    for (l, &id) in read(&mut s, Kind::Index, &live).unwrap().iter().zip(&live) {
        check(l, id, L, W);
    }
    s.remove(&live);
    assert_eq!(s.records.len(), 0);
    assert!(s.indices.entries().all(|(_, e)| e.live() == 0 && e.idle()));
}

#[test]
fn allocation_failure_is_an_error_not_an_abort() {
    assert!(zeroed(usize::MAX).is_err());
    assert!(PageShape::new(10, 3).is_err() && PageShape::new(10, 0).is_err());
}

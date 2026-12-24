// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::sync::atomic::AtomicUsize;
use std::thread::JoinHandle;
use std::time::Duration;

use super::*;
use crate::store::{Kind, PageShape, SnapshotStore, zeroed};

const BASE: usize = 0x7f00_0000_0000;

fn gpu(off: usize) -> usize {
    BASE + off
}

/// Copies run at `sync`. Touching a half whose DMA is still queued sees stale bytes.
struct Model {
    mem: Vec<u8>,
    queued: Vec<(bool, usize, usize, usize)>,
    fail_issue: Option<usize>,
    fail_sync: bool,
}

impl Model {
    fn new(mem: Vec<u8>) -> Self {
        Self {
            mem,
            queued: Vec::new(),
            fail_issue: None,
            fail_sync: false,
        }
    }

    fn issue(&mut self, op: (bool, usize, usize, usize)) -> Result<()> {
        if let Some(left) = &mut self.fail_issue {
            if *left == 0 {
                return Err("injected enqueue failure".into());
            }
            *left -= 1;
        }
        self.queued.push(op);
        Ok(())
    }
}

impl Dma for Model {
    type Ptr = usize;
    fn offset(ptr: usize, bytes: usize) -> usize {
        ptr + bytes
    }
    type Ready = ();
    fn after(&mut self, _: &()) -> Result<()> {
        Ok(())
    }
    fn d2h(&mut self, stage: usize, g: usize, n: usize) -> Result<()> {
        self.issue((true, stage, g - BASE, n))
    }
    fn h2d(&mut self, g: usize, stage: usize, n: usize) -> Result<()> {
        self.issue((false, stage, g - BASE, n))
    }
    fn sync(&mut self, staging: &mut [u8]) -> Result<()> {
        if self.fail_sync {
            return Err("injected sync failure".into());
        }
        for (d2h, stage, g, n) in self.queued.drain(..) {
            if d2h {
                staging[stage..stage + n].copy_from_slice(&self.mem[g..g + n]);
            } else {
                self.mem[g..g + n].copy_from_slice(&staging[stage..stage + n]);
            }
        }
        Ok(())
    }
}

fn run(
    dma: &mut Model,
    staging: &mut [u8],
    slabs: &SlabSet,
    segments: impl Iterator<Item = Segment<usize>> + Clone,
    saving: bool,
) -> (Result<u64, Stop>, HostKvSnapshotTiming) {
    let mut timing = HostKvSnapshotTiming::default();
    let result = Pipe {
        mapped: None,
        dma,
        staging,
        slabs,
        saving,
        cancelled: &AtomicBool::new(false),
        timing: &mut timing,
        bytes: 0,
    }
    .run(segments);
    (result, timing)
}

/// A QFN TP4 endpoint: 74 separate state buffers, 13 rings, PLE and 13 index layers.
#[test]
fn a_32k_endpoint_round_trips_whatever_the_page_order() {
    const PAGES: usize = 2047;
    const BLOCKS: usize = 4096;
    for width in [132, 256, 1024] {
        let layers = 13;
        let sizes: Vec<usize> = (0..36)
            .flat_map(|_| [15_360, 786_432])
            .chain([1024; 13])
            .chain([184_320])
            .collect();
        let state: usize = sizes.iter().sum();
        let total = state + layers * BLOCKS * width;
        let src: Vec<u8> = (0..total)
            .map(|i| (31 * i + (i >> 7) + (i >> 13) + 95) as u8)
            .collect();
        let mut staging = vec![0; 8 << 20];
        for (scattered, reversed) in [(false, false), (true, false), (false, true)] {
            let blocks: Vec<usize> = if scattered {
                (1..2047)
                    .step_by(2)
                    .chain((2048..4096).step_by(2))
                    .collect()
            } else {
                (0..PAGES).collect()
            };
            let mut store = SnapshotStore::new(
                PageShape::new(state, 1).unwrap(),
                PageShape::new(layers * width, layers).unwrap(),
                1 << 30,
            )
            .unwrap();
            for (kind, n, bytes) in store.reserve(1, PAGES).unwrap().slabs {
                store.add_slab(kind, n, zeroed(bytes).unwrap());
            }
            let mut slabs = SlabSet::default();
            let slab = slabs.add(store.take(Kind::State, 1).unwrap().remove(0).slab);
            let mut leases = store.take(Kind::Index, PAGES).unwrap();
            if reversed {
                leases.reverse();
            }
            let mut off = 0;
            let parts: Vec<_> = sizes
                .iter()
                .map(|&bytes| {
                    off += bytes;
                    Segment {
                        gpu: gpu(off - bytes),
                        slab,
                        off: off - bytes,
                        bytes,
                        index: false,
                    }
                })
                .collect();
            let runs = index_runs(blocks.iter().copied(), leases, &mut slabs);
            let bases: Vec<_> = (0..layers)
                .map(|l| gpu(state + l * BLOCKS * width))
                .collect();
            let segments = parts
                .iter()
                .copied()
                .chain(index_segments::<Model>(&runs, &bases, width));

            let mut dma = Model::new(src.clone());
            let (saved, timing) = run(&mut dma, &mut staging, &slabs, segments.clone(), true);
            assert!(saved.is_ok() && dma.queued.is_empty());
            assert_eq!(
                timing.chunks,
                (state + PAGES * layers * width).div_ceil(4 << 20)
            );
            if !scattered {
                // Contiguous GPU blocks stay one command per layer and half.
                assert!(timing.copies <= sizes.len() + layers + timing.chunks);
            }
            let mut dma = Model::new(vec![0xee; total]);
            staging.fill(0x55);
            assert!(
                run(&mut dma, &mut staging, &slabs, segments, false)
                    .0
                    .is_ok()
            );
            assert!(dma.queued.is_empty());
            assert!(dma.mem[..state] == src[..state]);
            for (i, (got, want)) in dma.mem[state..]
                .chunks(width)
                .zip(src[state..].chunks(width))
                .enumerate()
            {
                if blocks.binary_search(&(i % BLOCKS)).is_ok() {
                    assert!(got == want, "row {i}");
                } else {
                    assert!(got.iter().all(|&b| b == 0xee), "row {i} is not a target");
                }
            }
        }
    }
}

fn small() -> (SnapshotStore, SlabSet, Vec<Segment<usize>>) {
    let mut store = SnapshotStore::new(
        PageShape::new(300, 1).unwrap(),
        PageShape::new(8, 1).unwrap(),
        1 << 20,
    )
    .unwrap();
    for (kind, n, bytes) in store.reserve(1, 0).unwrap().slabs {
        store.add_slab(kind, n, zeroed(bytes).unwrap());
    }
    let mut slabs = SlabSet::default();
    let slab = slabs.add(store.take(Kind::State, 1).unwrap().remove(0).slab);
    let mut off = 0;
    let segments = [7, 64, 1, 0, 33, 120, 5, 70]
        .map(|bytes| {
            off += bytes;
            Segment {
                gpu: gpu(2 * (off - bytes)),
                slab,
                off: off - bytes,
                bytes,
                index: false,
            }
        })
        .to_vec();
    (store, slabs, segments)
}

#[test]
fn segments_split_at_any_half_size() {
    let src: Vec<u8> = (0..600).map(|i| (i * 7 + 3) as u8).collect();
    for half in [1, 7, 16, 64, 300, 4096] {
        let (_store, slabs, segments) = small();
        let mut staging = vec![0; 2 * half];
        let it = segments.iter().copied();
        let (r, t) = run(
            &mut Model::new(src.clone()),
            &mut staging,
            &slabs,
            it.clone(),
            true,
        );
        assert!(r.is_ok());
        assert_eq!(t.chunks, 300usize.div_ceil(half));
        let mut dma = Model::new(vec![0xee; 600]);
        assert!(run(&mut dma, &mut staging, &slabs, it, false).0.is_ok());
        let mut want = vec![0xee; 600];
        for s in &segments {
            want[2 * s.off..2 * s.off + s.bytes]
                .copy_from_slice(&src[2 * s.off..2 * s.off + s.bytes]);
        }
        assert_eq!(dma.mem, want, "half {half}");
    }
}

#[test]
fn touching_state_buffers_are_never_merged() {
    let (_store, slabs, _) = small();
    let seg = |g: usize, index| Segment {
        gpu: gpu(g),
        slab: 0,
        off: g,
        bytes: 8,
        index,
    };
    for (index, copies) in [(false, 2), (true, 1)] {
        let segments = [seg(0, index), seg(8, index)].into_iter();
        let mut dma = Model::new(vec![1; 16]);
        assert_eq!(
            run(&mut dma, &mut [0; 64], &slabs, segments, true).1.copies,
            copies
        );
    }
}

#[test]
fn an_enqueue_failure_drains_and_a_sync_failure_is_fatal() {
    let (_store, slabs, segments) = small();
    for saving in [true, false] {
        let mut dma = Model::new(vec![1; 600]);
        dma.fail_issue = Some(4);
        let (r, _) = run(
            &mut dma,
            &mut [0; 32],
            &slabs,
            segments.iter().copied(),
            saving,
        );
        assert!(matches!(r, Err(Stop::Drained(_))) && dma.queued.is_empty());
        let mut dma = Model::new(vec![1; 600]);
        dma.fail_sync = true;
        let (r, _) = run(
            &mut dma,
            &mut [0; 32],
            &slabs,
            segments.iter().copied(),
            saving,
        );
        assert!(matches!(r, Err(Stop::Fatal(_))));
    }
    let past = [Segment {
        gpu: gpu(0),
        slab: 0,
        off: 4090,
        bytes: 16,
        index: false,
    }];
    let mut dma = Model::new(vec![1; 600]);
    let (r, _) = run(&mut dma, &mut [0; 32], &slabs, past.into_iter(), true);
    assert!(matches!(r, Err(Stop::Drained(_))) && dma.queued.is_empty());
    let (r, t) = run(&mut dma, &mut [0; 32], &slabs, std::iter::empty(), true);
    assert!(r.is_ok() && t == HostKvSnapshotTiming::default());
}

#[test]
fn restore_cancelled_during_first_stage_does_not_issue_dma() {
    // The first half is staged before any DMA. The second overlaps the
    // first DMA and cannot cancel that copy, which must drain and be counted.
    for (cancel_at, issued) in [(0, 0), (71, 64)] {
        let (_store, slabs, segments) = small();
        let mut dma = Model::new(vec![0xee; 600]);
        let cancelled = AtomicBool::new(false);
        let mut timing = HostKvSnapshotTiming::default();
        let result = Pipe {
            mapped: None,
            dma: &mut dma,
            staging: &mut [0; 128],
            slabs: &slabs,
            saving: false,
            cancelled: &cancelled,
            timing: &mut timing,
            bytes: 0,
        }
        .run(segments.into_iter().inspect(|seg| {
            if seg.off == cancel_at {
                cancelled.store(true, Ordering::Release);
            }
        }));
        assert!(matches!(result, Err(Stop::Cancelled)));
        assert_eq!(timing.dma_bytes, issued);
        assert!(dma.queued.is_empty());
        if issued == 0 {
            assert_eq!(timing.copies, 0);
            assert!(dma.mem.iter().all(|&b| b == 0xee));
        }
    }
}

type Turn = Option<Arc<Mutex<()>>>;

/// A rank whose copies take real time. `busy` counts the ranks of one engine that copy now.
struct Rank {
    model: Model,
    turn: Turn,
    busy: Arc<[AtomicUsize; 2]>, // now, most at once
    copying: bool,
}

impl Dma for Rank {
    type Ptr = usize;
    fn offset(ptr: usize, bytes: usize) -> usize {
        ptr + bytes
    }
    type Ready = ();
    fn turn(&self) -> Turn {
        self.turn.clone()
    }
    fn after(&mut self, _: &()) -> Result<()> {
        Ok(())
    }
    fn d2h(&mut self, stage: usize, g: usize, n: usize) -> Result<()> {
        if !std::mem::replace(&mut self.copying, true) {
            let now = self.busy[0].fetch_add(1, Ordering::SeqCst) + 1;
            self.busy[1].fetch_max(now, Ordering::SeqCst);
        }
        self.model.d2h(stage, g, n)
    }
    fn h2d(&mut self, g: usize, stage: usize, n: usize) -> Result<()> {
        self.model.h2d(g, stage, n)
    }
    fn sync(&mut self, staging: &mut [u8]) -> Result<()> {
        if std::mem::take(&mut self.copying) {
            std::thread::sleep(Duration::from_millis(1));
            self.busy[0].fetch_sub(1, Ordering::SeqCst);
        }
        self.model.sync(staging)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Complete,
    Enqueue,
    Sync,
    Cancel,
}

/// One rank's save of ten full chunks and a short one. Checks its result and its bytes.
fn save(rank: usize, turn: &Turn, busy: &Arc<[AtomicUsize; 2]>, end: End) -> JoinHandle<()> {
    const HALF: usize = 4096;
    let (turn, busy) = (turn.clone(), busy.clone());
    std::thread::spawn(move || {
        let bytes = 10 * HALF + 77;
        let src: Vec<u8> = (0..bytes).map(|i| (i * 7 + i / 251 + rank) as u8).collect();
        let state = PageShape::new(bytes, 1).unwrap();
        let mut store = SnapshotStore::new(state, state, 1 << 30).unwrap();
        for (kind, n, bytes) in store.reserve(1, 0).unwrap().slabs {
            store.add_slab(kind, n, zeroed(bytes).unwrap());
        }
        let mut slabs = SlabSet::default();
        slabs.add(store.take(Kind::State, 1).unwrap().remove(0).slab);
        let mut model = Model::new(src.clone());
        model.fail_issue = (end == End::Enqueue).then_some(2);
        model.fail_sync = end == End::Sync;
        let segment = Segment {
            gpu: gpu(0),
            slab: 0,
            off: 0,
            bytes,
            index: false,
        };
        let result = Pipe {
            mapped: None,
            dma: &mut Rank {
                model,
                turn,
                busy,
                copying: false,
            },
            staging: &mut vec![0; 2 * HALF],
            slabs: &slabs,
            saving: true,
            cancelled: &AtomicBool::new(end == End::Cancel),
            timing: &mut HostKvSnapshotTiming::default(),
            bytes: 0,
        }
        .run([segment].into_iter());
        match (end, result) {
            (End::Complete, Ok(n)) => {
                assert_eq!(n, bytes as u64);
                assert_eq!(slabs.get(0).unwrap().read()[..bytes], src);
            }
            (End::Enqueue, Err(Stop::Drained(_)))
            | (End::Sync, Err(Stop::Fatal(_)))
            | (End::Cancel, Err(Stop::Cancelled)) => {}
            (end, _) => panic!("rank {rank}: wrong result for {end:?}"),
        }
    })
}

#[test]
fn cancelled_save_does_not_start_dma_when_its_turn_arrives() {
    let busy = Arc::default();
    save(0, &Some(Arc::default()), &busy, End::Cancel)
        .join()
        .unwrap();
    assert_eq!(busy[1].load(Ordering::SeqCst), 0);
}

#[test]
fn ranks_with_a_turn_copy_one_at_a_time_and_all_finish() {
    let most = |turn: &Turn, end| {
        let busy = Arc::default();
        // Rank 1 may end early. The others still get their turns.
        let ranks: Vec<_> = (0..4)
            .map(|r| save(r, turn, &busy, if r == 1 { end } else { End::Complete }))
            .collect();
        ranks.into_iter().for_each(|r| r.join().unwrap());
        assert_eq!(busy[0].load(Ordering::SeqCst), 0);
        busy[1].load(Ordering::SeqCst)
    };
    assert!(
        most(&None, End::Complete) > 1,
        "the copies never overlapped"
    );
    let turn = Some(Arc::default());
    for end in [End::Complete, End::Enqueue, End::Sync, End::Cancel] {
        assert_eq!(most(&turn, end), 1, "{end:?}");
    }
}

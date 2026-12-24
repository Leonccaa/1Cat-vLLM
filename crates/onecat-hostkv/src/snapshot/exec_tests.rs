// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::sync::Condvar;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::Duration;

use super::super::HostKvSnapshotLayout;
use super::*;

const SLOTS: usize = 8;
const STATE: usize = 5_000; // GPU part of one slot
const HOST: usize = 16;
const LAYERS: usize = 3;
const WIDTH: usize = 132;
const BLOCKS: usize = 512; // the last one is the dummy
const INDEX_AT: usize = SLOTS * STATE;
const DRAFT_AT: usize = INDEX_AT + LAYERS * BLOCKS * WIDTH;
const DRAFT: usize = 300; // draft context of one block
const MEM: usize = DRAFT_AT + BLOCKS * DRAFT;
const BASE: usize = 0x7f00_0000_0000;
const SOON: Duration = Duration::from_secs(20);
const QUIET: Duration = Duration::from_millis(60);

fn gpu(off: usize) -> usize {
    BASE + off
}

/// GPU work the test releases by hand.
#[derive(Default)]
struct Gate(Mutex<bool>, Condvar);

impl Gate {
    fn open(&self) {
        *lock(&self.0) = true;
        self.1.notify_all();
    }
    fn wait(&self) {
        let mut open = lock(&self.0);
        while !*open {
            open = self.1.wait(open).unwrap();
        }
    }
}

type Mem = Arc<Mutex<Vec<u8>>>;
type Pairs<'a> = &'a [(i32, u64)];

/// Runs queued copies at `sync`.
struct Model {
    mem: Mem,
    queued: Vec<(bool, usize, usize, usize)>,
    issued: Arc<AtomicUsize>,
    fail_sync: Arc<AtomicBool>,
}

impl Dma for Model {
    type Ptr = usize;
    fn offset(ptr: usize, bytes: usize) -> usize {
        ptr + bytes
    }
    type Ready = Arc<Gate>;
    fn after(&mut self, ready: &Arc<Gate>) -> Result<()> {
        ready.wait();
        Ok(())
    }
    fn d2h(&mut self, stage: usize, g: usize, n: usize) -> Result<()> {
        self.issued.fetch_add(1, Ordering::Relaxed);
        self.queued.push((true, stage, g - BASE, n));
        Ok(())
    }
    fn h2d(&mut self, g: usize, stage: usize, n: usize) -> Result<()> {
        self.issued.fetch_add(1, Ordering::Relaxed);
        self.queued.push((false, stage, g - BASE, n));
        Ok(())
    }
    fn sync(&mut self, staging: &mut [u8]) -> Result<()> {
        if self.fail_sync.load(Ordering::Acquire) {
            return Err("injected device error".into());
        }
        let mut mem = lock(&self.mem);
        for (d2h, stage, g, n) in self.queued.drain(..) {
            if d2h {
                staging[stage..stage + n].copy_from_slice(&mem[g..g + n]);
            } else {
                mem[g..g + n].copy_from_slice(&staging[stage..stage + n]);
            }
        }
        Ok(())
    }
}

struct Source {
    mapped: Mutex<Vec<Vec<u8>>>,
    layers: Vec<usize>,
    host: Mutex<Vec<[u8; HOST]>>,
    window: usize,
}

impl SnapshotSource<usize> for Source {
    fn layout(&self) -> HostKvSnapshotLayout {
        HostKvSnapshotLayout {
            state_bytes: STATE + self.window * DRAFT + HOST,
            draft_window_pages: self.window,
            index_layers: LAYERS,
            index_block_bytes_per_layer: WIDTH,
            index_page_bytes: LAYERS * WIDTH,
        }
    }
    fn index(&self) -> (&[usize], usize) {
        (&self.layers, BLOCKS - 1)
    }
    fn state_parts(&self, slot: i32, draft: &[i32]) -> Result<Vec<StatePiece<usize>>> {
        if !(0..SLOTS as i32).contains(&slot) {
            return Err("bad slot".into());
        }
        let at = slot as usize * STATE;
        let piece = |gpu, bytes| StatePiece { gpu, bytes };
        let mut out = vec![
            piece(Some(gpu(at)), 1_000),
            piece(Some(gpu(at + 1_000)), STATE - 1_000),
        ];
        out.extend(draft.iter().map(|&b| {
            let at = (b != -1).then(|| gpu(DRAFT_AT + b as usize * DRAFT));
            piece(at, DRAFT)
        }));
        Ok(out)
    }
    fn mapped_range(
        &self,
        layer: usize,
        range: std::ops::Range<usize>,
        visit: &mut dyn FnMut(&mut [u8]),
    ) -> Result<()> {
        visit(&mut lock(&self.mapped)[layer][range]);
        Ok(())
    }
    fn host_state(&self, slot: i32) -> Vec<u8> {
        lock(&self.host)[slot as usize].to_vec()
    }
    fn set_host_state(&self, slot: i32, state: &[u8]) -> Result<()> {
        lock(&self.host)[slot as usize] = state.try_into()?;
        Ok(())
    }
}

/// A cap no test reaches.
const AMPLE: usize = 1 << 20;

struct Rig {
    segment: Option<crate::prefix::StateSegment>,
    io: SnapshotIo<Model>,
    mem: Mem,
    source: Arc<Source>,
    replies: Receiver<HostKvSnapshotResult>,
    tx: mpsc::Sender<HostKvSnapshotResult>,
    fail: [Arc<AtomicBool>; 2],
    issued: Arc<AtomicUsize>,
    gates: Vec<Arc<Gate>>,
    next: u64,
}

/// A failed assertion must not leave a copy thread waiting for a gate.
impl Drop for Rig {
    fn drop(&mut self) {
        self.gates.iter().for_each(|gate| gate.open());
    }
}

fn pattern(i: usize) -> u8 {
    (i * 31 + (i >> 8) * 17 + 5) as u8
}

impl Rig {
    fn new(cap: usize) -> Self {
        Self::with_window(cap, 0)
    }

    fn with_window(cap: usize, window: usize) -> Self {
        let mem: Mem = Arc::new(Mutex::new((0..MEM).map(pattern).collect()));
        let source = Arc::new(Source {
            mapped: Mutex::default(),
            layers: (0..LAYERS)
                .map(|l| gpu(INDEX_AT + l * BLOCKS * WIDTH))
                .collect(),
            window,
            host: Mutex::new((0..SLOTS).map(|s| [s as u8 + 100; HOST]).collect()),
        });
        let fail = [(); 2].map(|()| Arc::new(AtomicBool::new(false)));
        let issued = Arc::new(AtomicUsize::new(0));
        let lane = |fail: &Arc<AtomicBool>| {
            let dma = Model {
                mem: mem.clone(),
                queued: Vec::new(),
                issued: issued.clone(),
                fail_sync: fail.clone(),
            };
            (dma, vec![0u8; 2 * 1_024])
        };
        let (tx, replies) = channel();
        Self {
            segment: None,
            io: SnapshotIo::new(source.clone(), cap, lane(&fail[0]), lane(&fail[1])).unwrap(),
            mem,
            source,
            replies,
            tx,
            fail,
            issued,
            gates: Vec::new(),
            next: 0,
        }
    }

    fn submit(
        &mut self,
        direction: HostKvSnapshotDirection,
        states: &[(i32, u64)],
        indices: &[(i32, u64)],
        gate: &Arc<Gate>,
    ) -> u64 {
        self.submit_draft(direction, states, indices, &[], gate)
    }

    fn submit_draft(
        &mut self,
        direction: HostKvSnapshotDirection,
        states: Pairs,
        indices: Pairs,
        draft_blocks: &[i32],
        gate: &Arc<Gate>,
    ) -> u64 {
        self.next += 1;
        self.gates.push(gate.clone());
        let (tx, ready) = (self.tx.clone(), gate.clone());
        self.io.submit(
            HostKvSnapshotBatch {
                segment: self.segment,
                batch_id: self.next,
                direction,
                states: states.to_vec(),
                indices: indices.to_vec(),
                draft_blocks: draft_blocks.to_vec(),
            },
            || Ok(ready),
            Box::new(move |r| drop(tx.send(r))),
        );
        self.next
    }

    fn reply(&self) -> HostKvSnapshotResult {
        self.replies.recv_timeout(SOON).unwrap()
    }

    fn quiet(&self) {
        let got = self.replies.recv_timeout(QUIET);
        assert!(matches!(got, Err(RecvTimeoutError::Timeout)), "{got:?}");
    }

    fn now(&mut self, d: HostKvSnapshotDirection, s: &[(i32, u64)], i: &[(i32, u64)]) -> Outcome {
        let gate = opened();
        let id = self.submit(d, s, i, &gate);
        let r = self.reply();
        assert_eq!((r.batch_id, r.direction), (id, d));
        r.outcome
    }

    fn state(&self, slot: usize) -> Vec<u8> {
        lock(&self.mem)[slot * STATE..(slot + 1) * STATE].to_vec()
    }

    fn row(&self, layer: usize, block: usize) -> Vec<u8> {
        let at = INDEX_AT + (layer * BLOCKS + block) * WIDTH;
        lock(&self.mem)[at..at + WIDTH].to_vec()
    }

    fn poison(&self) {
        lock(&self.mem).fill(0xee);
        lock(&self.source.host).fill([0xee; HOST]);
    }
}

fn opened() -> Arc<Gate> {
    let gate = Arc::new(Gate::default());
    gate.open();
    gate
}

fn original(at: usize, n: usize) -> Vec<u8> {
    (at..at + n).map(pattern).collect()
}

fn original_row(layer: usize, block: usize) -> Vec<u8> {
    original(INDEX_AT + (layer * BLOCKS + block) * WIDTH, WIDTH)
}

fn pages(blocks: std::ops::Range<i32>, id: u64) -> Vec<(i32, u64)> {
    blocks.zip(id..).collect()
}

fn done(outcome: &Outcome) -> bool {
    matches!(outcome, Outcome::Completed { .. })
}

use HostKvSnapshotDirection::{Restore, Save};

#[test]
fn an_endpoint_returns_to_new_slots_and_blocks_with_its_host_state() {
    let mut rig = Rig::new(AMPLE);
    // Unsorted on purpose: the batch pairs blocks with records, not positions.
    let mut saved = pages(3..60, 100);
    saved.reverse();
    let bytes = (STATE + 57 * LAYERS * WIDTH) as u64;
    let got = rig.now(Save, &[(2, 1)], &saved);
    assert!(
        matches!(got, Outcome::Completed { bytes: b } if b == bytes),
        "{got:?}"
    );
    rig.poison();
    assert!(done(&rig.now(Restore, &[(5, 1)], &pages(200..257, 100))));
    assert_eq!(rig.state(5), original(2 * STATE, STATE));
    assert_eq!(lock(&rig.source.host)[5], [102; HOST]);
    assert_eq!(lock(&rig.source.host)[2], [0xee; HOST]);
    for layer in 0..LAYERS {
        for b in 0..57 {
            assert_eq!(rig.row(layer, 200 + b), original_row(layer, 3 + b));
        }
        assert!(
            rig.row(layer, 199)
                .iter()
                .chain(&rig.row(layer, 257))
                .all(|&x| x == 0xee)
        );
    }
}

#[test]
fn neither_direction_nor_the_caller_waits_for_a_stalled_copy() {
    let mut rig = Rig::new(AMPLE);
    assert!(done(&rig.now(Save, &[(0, 1)], &pages(0..40, 100))));

    // The restore is stuck behind its target's last user. Saves go on.
    let stuck = Arc::new(Gate::default());
    let restore = rig.submit(Restore, &[(7, 1)], &pages(300..340, 100), &stuck);
    let host = lock(&rig.source.host)[7];
    assert!(done(&rig.now(Save, &[(1, 2)], &pages(40..80, 200))));
    rig.quiet();
    assert_eq!(
        lock(&rig.source.host)[7],
        host,
        "not ready before the last copy"
    );
    stuck.open();
    let r = rig.reply();
    assert!(r.batch_id == restore && done(&r.outcome));
    assert_eq!(rig.state(7), original(0, STATE));

    // And the other way round, with a save whose source is still being written.
    let stuck = Arc::new(Gate::default());
    let save = rig.submit(Save, &[(3, 3)], &[], &stuck);
    assert!(done(&rig.now(Restore, &[(6, 2)], &pages(400..440, 200))));
    assert!(matches!(
        rig.now(Restore, &[(6, 3)], &[]),
        Outcome::NotAccepted(_)
    ));
    lock(&rig.mem)[3 * STATE..4 * STATE].fill(0x42);
    stuck.open();
    let r = rig.reply();
    assert!(r.batch_id == save && done(&r.outcome));
    assert!(done(&rig.now(Restore, &[(4, 3)], &[])));
    assert_eq!(
        rig.state(4),
        [0x42; STATE],
        "the source is read after its last write"
    );
}

#[test]
fn removals_keep_their_place_between_saves() {
    // Room for two states. The third save only fits after the removal in front of it.
    let mut rig = Rig::new(12 * 1024);
    let stuck = Arc::new(Gate::default());
    assert!(done(&rig.now(Save, &[(0, 1)], &[])));
    rig.submit(Save, &[(1, 2)], &[], &stuck);
    // The forward thread hands these over while the save thread waits.
    rig.io.remove(&[1, 77]);
    rig.submit(Save, &[(2, 3)], &[], &opened());
    rig.submit(Save, &[(3, 4)], &[], &opened());
    rig.quiet();
    stuck.open();
    assert!(done(&rig.reply().outcome) && done(&rig.reply().outcome));
    assert!(
        matches!(rig.reply().outcome, Outcome::NotAccepted(_)),
        "no removal before it"
    );
    assert!(matches!(
        rig.now(Restore, &[(4, 1)], &[]),
        Outcome::NotAccepted(_)
    ));
    for (slot, id) in [(1, 2), (2, 3)] {
        assert!(done(&rig.now(Restore, &[(5, id)], &[])));
        assert_eq!(rig.state(5), original(slot * STATE, STATE));
    }
    // Closing applies removals that were handed over last.
    let shared = rig.io.shared.clone();
    rig.io.remove(&[2, 3]);
    rig.io.close().unwrap();
    assert!(!lock(&shared.store).contains(2) && !lock(&shared.store).contains(3));
    rig.io.remove(&[4]);
}

#[test]
fn a_candidate_dropped_after_the_reply_leaves_the_rest_of_its_batch() {
    // Two states share one 12 KiB slab, so a leftover record would keep a third out.
    let mut rig = Rig::new(20 * 1024);
    let index = [pages(0..5, 100), pages(5..10, 200)].concat();
    assert!(done(&rig.now(Save, &[(0, 1), (1, 2)], &index)));
    rig.io.remove(&[2]);
    rig.io.remove(&(200..205).collect::<Vec<_>>());
    assert!(
        done(&rig.now(Save, &[(3, 3)], &pages(20..25, 300))),
        "reuses their pages"
    );
    rig.poison();
    assert!(done(&rig.now(Restore, &[(4, 1)], &pages(50..55, 100))));
    assert!(done(&rig.now(Restore, &[(5, 3)], &pages(60..65, 300))));
    assert_eq!(rig.state(4), original(0, STATE));
    assert_eq!(rig.state(5), original(3 * STATE, STATE));
    assert_eq!(rig.row(1, 64), original_row(1, 24));
    assert!(matches!(
        rig.now(Restore, &[(5, 2)], &[]),
        Outcome::NotAccepted(_)
    ));
}

#[test]
fn saves_cannot_disturb_a_restore_that_already_planned_its_offsets() {
    // Room for the first pages, one more slab, and nothing else.
    let mut rig = Rig::new(28 * 1024);
    assert!(done(&rig.now(Save, &[], &pages(0..31, 100))));
    let stuck = Arc::new(Gate::default());
    rig.submit(Restore, &[], &pages(300..331, 100), &stuck);
    rig.quiet();
    // Extends the store, frees holes in the new slab, and asks for more than packing
    // could give without the slab in use.
    assert!(done(&rig.now(Save, &[], &pages(40..70, 200))));
    let got = rig.now(Save, &[], &pages(80..120, 300));
    assert!(matches!(got, Outcome::NotAccepted(_)), "{got:?}");
    stuck.open();
    assert!(done(&rig.reply().outcome));
    for layer in 0..LAYERS {
        for b in 0..31 {
            assert_eq!(rig.row(layer, 300 + b), original_row(layer, b));
        }
    }
    // Once its batch has replied, the pages can go.
    rig.io.remove(&(100..131).collect::<Vec<_>>());
    assert!(done(&rig.now(Save, &[], &pages(80..120, 400))));
    assert!(done(&rig.now(Restore, &[], &pages(350..380, 200))));
    assert_eq!(rig.row(2, 379), original_row(2, 69));
}

#[test]
fn cancelling_queued_and_running_batches_leaves_nothing_behind() {
    let mut rig = Rig::new(AMPLE);
    let stuck = Arc::new(Gate::default());
    let copies = |rig: &Rig| rig.issued.load(Ordering::Relaxed);
    let running = rig.submit(Save, &[(0, 1)], &pages(0..50, 100), &stuck);
    let queued = rig.submit(Save, &[(1, 2)], &pages(50..90, 200), &opened());
    rig.quiet();
    rig.io.cancel(running);
    rig.io.cancel(queued);
    rig.io.cancel(999);
    rig.quiet();
    stuck.open();
    for id in [running, queued] {
        let r = rig.reply();
        assert!(r.batch_id == id && matches!(r.outcome, Outcome::Cancelled));
    }
    assert_eq!(copies(&rig), 0, "cancelled before the first copy");
    // The same source can be saved again under new records.
    assert!(done(&rig.now(Save, &[(0, 3)], &pages(0..50, 300))));
    assert!(matches!(
        rig.now(Restore, &[(4, 1)], &[]),
        Outcome::NotAccepted(_)
    ));

    let stuck = Arc::new(Gate::default());
    let before = copies(&rig);
    let restore = rig.submit(Restore, &[(6, 3)], &pages(200..250, 300), &stuck);
    let host = lock(&rig.source.host)[6];
    rig.quiet();
    rig.io.cancel(restore);
    stuck.open();
    assert!(matches!(rig.reply().outcome, Outcome::Cancelled));
    assert_eq!(lock(&rig.source.host)[6], host);
    assert_eq!(copies(&rig), before);
    assert!(done(&rig.now(Restore, &[(6, 3)], &pages(200..250, 300))));
}

#[test]
fn bad_batches_are_refused_before_any_copy() {
    let mut rig = Rig::new(8 * 1024);
    assert!(done(&rig.now(Save, &[], &[(1, 50)])));
    let refused: [(HostKvSnapshotDirection, Pairs, Pairs); 9] = [
        (Save, &[(9, 1)], &[]),                 // no such slot
        (Save, &[(1, 1), (1, 2)], &[]),         // one slot twice
        (Save, &[], &[(4, 1), (4, 2)]),         // one block twice
        (Save, &[(1, 1)], &[(4, 1)]),           // one record twice
        (Save, &[], &[(BLOCKS as i32 - 1, 1)]), // the dummy block
        (Save, &[], &[(-1, 1)]),
        (Save, &[], &[(2, 50)]),             // record exists
        (Save, &[(1, 1), (2, 2)], &[]),      // over the cap
        (Restore, &[], &[(1, 50), (2, 51)]), // incomplete
    ];
    for (direction, states, indices) in refused {
        let got = rig.now(direction, states, indices);
        assert!(
            matches!(got, Outcome::NotAccepted(_)),
            "{states:?} {indices:?} {got:?}"
        );
    }
    let stuck = Arc::new(Gate::default());
    rig.submit(Restore, &[], &[(1, 50)], &stuck);
    rig.next -= 1;
    rig.submit(Restore, &[], &[(1, 50)], &stuck);
    assert!(
        matches!(rig.reply().outcome, Outcome::NotAccepted(_)),
        "batch ID still open"
    );
    stuck.open();
    assert!(done(&rig.reply().outcome));
    rig.io.remove(&[50]);
    assert!(done(&rig.now(Save, &[], &[(3, 60)])));
    assert!(lock(&rig.io.shared.open).is_empty());
}

#[test]
fn every_batch_replies_once_through_shutdown_and_device_errors() {
    // Closing finishes what was accepted.
    let mut rig = Rig::new(AMPLE);
    let stuck = Arc::new(Gate::default());
    for i in 0..4 {
        rig.submit(Save, &[(i, i as u64 + 1)], &[], &stuck);
    }
    let opener = std::thread::spawn({
        let stuck = stuck.clone();
        move || {
            std::thread::sleep(QUIET);
            stuck.open();
        }
    });
    rig.io.close().unwrap();
    opener.join().unwrap();
    assert!((0..4).all(|_| done(&rig.replies.try_recv().unwrap().outcome)));
    assert!(matches!(rig.now(Save, &[(1, 9)], &[]), Outcome::Failed(_)));

    // A stream that cannot drain fails its batch and everything queued behind it. The
    // other direction still answers.
    let mut rig = Rig::new(AMPLE);
    assert!(done(&rig.now(Save, &[(0, 1)], &[])));
    let stuck = Arc::new(Gate::default());
    rig.fail[0].store(true, Ordering::Release);
    for i in 1..4 {
        rig.submit(Save, &[(i, i as u64 + 1)], &[], &stuck);
    }
    stuck.open();
    for _ in 1..4 {
        assert!(matches!(rig.reply().outcome, Outcome::Failed(_)));
    }
    assert!(matches!(rig.now(Save, &[(4, 9)], &[]), Outcome::Failed(_)));
    assert!(matches!(
        rig.now(Restore, &[(4, 2)], &[]),
        Outcome::NotAccepted(_)
    ));
    assert!(done(&rig.now(Restore, &[(4, 1)], &[])));
    rig.quiet();
}

#[test]
fn draft_windows_travel_with_their_endpoint_and_gaps_stay_untouched() {
    let mut rig = Rig::with_window(AMPLE, 4);
    let go = |rig: &mut Rig, d, s: Pairs, blocks: &[i32]| {
        rig.submit_draft(d, s, &[], blocks, &opened());
        rig.reply().outcome
    };
    let draft = |rig: &Rig, b: usize| {
        let at = DRAFT_AT + b * DRAFT;
        lock(&rig.mem)[at..at + DRAFT].to_vec()
    };
    let old = |b: usize| original(DRAFT_AT + b * DRAFT, DRAFT);

    // Leave another endpoint's bytes behind in the slot that the short one reuses.
    assert!(done(&go(&mut rig, Save, &[(0, 1)], &[1, 2, 3, 4])));
    rig.io.remove(&[1]);
    let two = [-1, -1, 10, 11, 20, 21, 40, 23];
    let moved = |o: &Outcome, blocks: usize| matches!(o, Outcome::Completed { bytes } if *bytes == (2 * STATE + blocks * DRAFT) as u64);
    assert!(moved(&go(&mut rig, Save, &[(1, 2), (2, 3)], &two), 6));
    rig.poison();

    // Block 51 is a hole on restore: its native draft context is valid already.
    let to = [-1, -1, 60, 61, 50, -1, 52, 70];
    assert!(moved(&go(&mut rig, Restore, &[(5, 2), (6, 3)], &to), 5));
    assert_eq!(rig.state(5), original(STATE, STATE));
    assert_eq!(rig.state(6), original(2 * STATE, STATE));
    assert_eq!(lock(&rig.source.host)[6], [102; HOST]);
    for (new, from) in [(60, 10), (61, 11), (50, 20), (52, 40), (70, 23)] {
        assert_eq!(draft(&rig, new), old(from), "block {new}");
    }
    for untouched in [0, 1, 10, 49, 51, 53, 62, 69, 71] {
        assert_eq!(draft(&rig, untouched), [0xee; DRAFT], "block {untouched}");
    }
    // The places a short endpoint never had read back as zeros, not as endpoint 1.
    assert!(done(&go(&mut rig, Restore, &[(7, 2)], &[80, 81, 82, 83])));
    assert_eq!([draft(&rig, 80), draft(&rig, 81)], [[0; DRAFT]; 2]);
    assert_eq!(draft(&rig, 83), old(11));

    for bad in [&[1, 2, 3][..], &[]] {
        let got = go(&mut rig, Restore, &[(7, 2)], bad);
        assert!(matches!(got, Outcome::NotAccepted(_)), "{got:?}");
    }
}

#[test]
fn a_mapped_snapshot_spans_layers_and_only_its_indices_need_a_slab() {
    // The host-only suffix straddles a layer boundary, as do the GPU payload
    // and the second staging chunk. Leave a prefix in each layer for live KV.
    let mut r = Rig::with_window(4096, 2);
    let n = STATE + 2 * DRAFT + HOST;
    let width = (n - HOST / 2) / 2;
    let segment = crate::prefix::StateSegment {
        first: 1,
        pages: 1,
        page_bytes: width,
        state_bytes: n,
    };
    *lock(&r.source.mapped) = vec![vec![0x77; 2 * width]; 3];
    r.segment = Some(segment);
    let send = |r: &mut Rig, dir, slot, (id, index), block| {
        r.submit_draft(
            dir,
            &[(slot, id)],
            &[(block, index)],
            &[-1, block],
            &opened(),
        );
        r.reply().outcome
    };
    let gate = Arc::new(Gate::default());
    let id = r.submit_draft(Save, &[(2, 90)], &[], &[-1, 7], &gate);
    r.io.cancel(id);
    gate.open();
    assert!(matches!(r.reply().outcome, Outcome::Cancelled));
    assert!(lock(&r.source.mapped).iter().flatten().all(|&b| b == 0x77));
    assert!(done(&send(&mut r, Save, 2, (1, 2), 7)));
    {
        let ram = lock(&r.source.mapped);
        let mut expected = original(2 * STATE, STATE);
        expected.extend([0; DRAFT]);
        expected.extend(original(DRAFT_AT + 7 * DRAFT, DRAFT));
        expected.extend([102; HOST]);
        let data: Vec<_> = segment
            .ranges()
            .flat_map(|(l, range)| ram[l][range].iter().copied())
            .collect();
        assert_eq!(data, expected);
        assert!(ram.iter().all(|l| l[..width].iter().all(|&b| b == 0x77)));
        assert!(ram[2][width + HOST / 2..].iter().all(|&b| b == 0x77));
    }
    r.poison();
    assert!(matches!(
        send(&mut r, Restore, 4, (99, 2), 19),
        Outcome::NotAccepted(_)
    ));
    assert!(done(&send(&mut r, Restore, 5, (1, 2), 19)));
    assert_eq!(r.state(5), original(2 * STATE, STATE));
    assert_eq!(lock(&r.source.host)[5], [102; HOST]);
    let at = DRAFT_AT + 19 * DRAFT;
    assert_eq!(
        lock(&r.mem)[at..at + DRAFT],
        original(DRAFT_AT + 7 * DRAFT, DRAFT)
    );
    for l in 0..LAYERS {
        assert_eq!(r.row(l, 19), original_row(l, 7));
    }
    let other = crate::prefix::StateSegment {
        first: 0,
        ..segment
    };
    assert!(matches!(
        send(&mut r, Save, 5, (3, 4), 19),
        Outcome::NotAccepted(_)
    ));
    r.segment = Some(other);
    assert!(done(&send(&mut r, Save, 5, (5, 6), 19)));
    assert!(matches!(
        send(&mut r, Restore, 6, (1, 2), 8),
        Outcome::NotAccepted(_)
    ));
    r.io.remove(&[1, 2]);
    r.segment = Some(segment);
    assert!(done(&send(&mut r, Save, 5, (3, 4), 19)));
    r.segment = Some(other);
    assert!(done(&send(&mut r, Restore, 6, (5, 6), 8)));
    assert_eq!(r.state(6), original(2 * STATE, STATE));
    r.segment = Some(segment);
    assert!(matches!(
        send(&mut r, Restore, 6, (1, 4), 8),
        Outcome::NotAccepted(_)
    ));
}

#[test]
fn cancelling_a_pair_leaves_the_next_job_on_each_thread_intact() {
    let mut rig = Rig::new(AMPLE);
    assert!(done(&rig.now(Save, &[(0, 1)], &[])));
    let gate = Arc::new(Gate::default());
    let a = rig.submit(Save, &[(1, 2)], &[], &gate);
    let b = rig.submit(Restore, &[(5, 1)], &[], &gate);
    let c = rig.submit(Save, &[(2, 3)], &[], &opened());
    let d = rig.submit(Restore, &[(6, 1)], &[], &opened());
    rig.quiet();
    rig.io.cancel(a);
    rig.io.cancel(b);
    gate.open();
    let mut results = (0..4).map(|_| rig.reply()).collect::<Vec<_>>();
    results.sort_by_key(|r| r.batch_id);
    for (result, id) in results.iter().zip([a, b, c, d]) {
        assert_eq!(result.batch_id, id);
        if id == a || id == b {
            assert!(matches!(result.outcome, Outcome::Cancelled));
        } else {
            assert!(done(&result.outcome));
        }
    }
    assert_eq!(rig.state(6), original(0, STATE));
    assert!(done(&rig.now(Restore, &[(7, 3)], &[])));
    assert_eq!(rig.state(7), original(2 * STATE, STATE));
}

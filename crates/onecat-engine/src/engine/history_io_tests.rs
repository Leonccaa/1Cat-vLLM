// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::sync::atomic::Ordering;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use onecat_models::HostKvSnapshotLayout;

use super::super::types::EngineStats;
use super::*;

use HostKvSnapshotDirection::{Restore, Save};
use HostKvSnapshotOutcome::{Completed, Failed, NotAccepted};

const LONG: Duration = Duration::from_secs(20);

#[path = "hostkv_stats_tests.rs"]
mod stats;

#[derive(Debug, PartialEq, Eq)]
enum Seen {
    Submit(BatchParts),
    Cancel(u64),
    Remove(Vec<u64>),
}

/// The parts of a batch that a rank must receive unchanged.
type BatchParts = (u64, HostKvSnapshotDirection, Vec<(i32, u64)>, Vec<i32>);

/// Records commands and leaves each reply to the test, as a copy thread would.
struct FakeStore {
    seen: mpsc::Sender<Seen>,
    replies: mpsc::Sender<HostKvSnapshotReply>,
}

impl FakeStore {
    fn accept(&mut self, batch: HostKvSnapshotBatch, reply: HostKvSnapshotReply) {
        let parts = (
            batch.batch_id,
            batch.direction,
            batch.indices,
            batch.draft_blocks,
        );
        self.seen.send(Seen::Submit(parts)).unwrap();
        self.replies.send(reply).unwrap();
    }
}

impl HostKvSnapshotRunner for FakeStore {
    fn layout(&self) -> Result<HostKvSnapshotLayout> {
        unreachable!()
    }

    fn start(&mut self, _: &Session, _: HostKvSnapshotConfig) -> Result<()> {
        unreachable!()
    }

    fn submit(
        &mut self,
        _: &Session,
        _: HostKvSnapshotBatch,
        _: OnecatStream,
        _: HostKvSnapshotReply,
    ) {
        unreachable!()
    }

    fn cancel(&self, batch_id: u64) {
        self.seen.send(Seen::Cancel(batch_id)).unwrap();
    }

    fn remove(&self, ids: &[u64]) {
        self.seen.send(Seen::Remove(ids.to_vec())).unwrap();
    }

    fn stop(&mut self) -> Result<()> {
        Ok(())
    }
}

struct Rank {
    seen: mpsc::Receiver<Seen>,
    replies: mpsc::Receiver<HostKvSnapshotReply>,
    worker: JoinHandle<()>,
}

impl Rank {
    fn reply(&self) -> HostKvSnapshotReply {
        self.replies.recv_timeout(LONG).unwrap()
    }
}

fn shared() -> Arc<SharedState> {
    Arc::new(SharedState::new(EngineStats::default()))
}

fn ranks(n: usize) -> (HistoryIo, Vec<Rank>) {
    let (workers, ranks) = (0..n)
        .map(|_| {
            let (tx, rx) = mpsc::channel();
            let (seen_tx, seen) = mpsc::channel();
            let (reply_tx, replies) = mpsc::channel();
            let worker = thread::spawn(move || {
                let mut store = FakeStore {
                    seen: seen_tx,
                    replies: reply_tx,
                };
                while let Ok(WorkerCmd::History(cmd)) = rx.recv() {
                    cmd.apply(Some(&mut store), FakeStore::accept);
                }
            });
            let rank = Rank {
                seen,
                replies,
                worker,
            };
            (tx, rank)
        })
        .unzip();
    (HistoryIo::new(workers, shared()), ranks)
}

fn batch(batch_id: u64, direction: HostKvSnapshotDirection) -> HostKvSnapshotBatch {
    HostKvSnapshotBatch {
        segment: None,
        batch_id,
        direction,
        states: vec![(9, 100)],
        indices: vec![(4, 101), (7, 102)],
        draft_blocks: vec![-1, 7],
    }
}

fn done(batch_id: u64, direction: HostKvSnapshotDirection, bytes: u64) -> HostKvSnapshotResult {
    HostKvSnapshotResult {
        batch_id,
        direction,
        outcome: Completed { bytes },
        timing: HostKvSnapshotTiming::default(),
    }
}

fn next(io: &mut HistoryIo) -> RankReply {
    let end = Instant::now() + LONG;
    loop {
        if let Some(reply) = io.try_recv() {
            return reply;
        }
        assert!(Instant::now() < end, "no reply");
        io.wait(LONG, |_| false);
    }
}

#[test]
fn staging_is_8_mib_per_direction() {
    assert_eq!(STAGING_BYTES, 8 << 20);
}

#[test]
fn both_directions_stay_open_and_each_rank_answers_for_itself() {
    let (mut io, ranks) = ranks(2);
    io.remove(vec![1, 2]);
    io.remove(Vec::new());
    io.submit(batch(5, Save));
    io.submit(batch(6, Restore));
    io.cancel(5);
    // No rank has answered yet, and none of the calls above waited for one.
    assert_eq!(io.owed(), 4);
    assert!(io.try_recv().is_none());

    let copies = || (vec![(4, 101), (7, 102)], vec![-1, 7]);
    for rank in &ranks {
        let seen: Vec<_> = (0..4)
            .map(|_| rank.seen.recv_timeout(LONG).unwrap())
            .collect();
        let ((a, b), (c, d)) = (copies(), copies());
        assert_eq!(
            seen,
            [
                Seen::Remove(vec![1, 2]),
                Seen::Submit((5, Save, a, b)),
                Seen::Submit((6, Restore, c, d)),
                Seen::Cancel(5),
            ]
        );
    }

    let saves: Vec<_> = ranks.iter().map(Rank::reply).collect();
    let restores: Vec<_> = ranks.iter().map(Rank::reply).collect();
    // The restore finishes while the save is still out, last rank first.
    for (rank, reply) in restores.into_iter().enumerate().rev() {
        reply(done(6, Restore, rank as u64));
        let got = next(&mut io);
        assert_eq!((got.rank, got.result.batch_id), (rank, 6));
        assert!(matches!(got.result.outcome, Completed { bytes } if bytes == rank as u64));
    }
    assert_eq!(io.owed(), 2);
    for reply in saves {
        reply(done(5, Save, 0));
    }
    assert_eq!(next(&mut io).rank, 0);
    assert_eq!(next(&mut io).rank, 1);
    assert_eq!(io.owed(), 0);
    assert!(!io.has_ready());

    drop(io);
    for rank in ranks {
        rank.worker.join().unwrap();
    }
}

#[test]
fn a_reply_ends_the_wait() {
    let (mut io, ranks) = ranks(1);
    io.submit(batch(1, Save));
    let reply = ranks[0].reply();
    let shared = io.inbox.shared.clone();
    let copy = thread::spawn(move || {
        // `busy` runs under this lock, so the reply can only land once the wait began.
        while shared.gpu_step_tokens.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }
        reply(done(1, Save, 3));
    });
    let start = Instant::now();
    io.wait(LONG, |incoming| {
        assert!(incoming.is_empty());
        io.inbox.shared.gpu_step_tokens.store(1, Ordering::Release);
        false
    });
    assert!(io.has_ready());
    // Already there, so this wait must not sleep, nor ask for other work.
    io.wait(LONG, |_| unreachable!());
    assert!(start.elapsed() < LONG / 2);
    copy.join().unwrap();
    assert_eq!(next(&mut io).result.batch_id, 1);
}

#[test]
fn other_work_skips_the_wait() {
    let io = HistoryIo::new(Vec::new(), shared());
    let start = Instant::now();
    io.wait(LONG, |_| true);
    assert!(start.elapsed() < LONG / 2);
    io.wait(Duration::from_millis(1), |_| false);
}

#[test]
fn a_rank_without_a_store_refuses() {
    let (tx, rx) = mpsc::channel();
    let mut io = HistoryIo::new(vec![tx], shared());
    io.submit(batch(3, Restore));
    io.cancel(3);
    io.remove(vec![100]);
    while let Ok(WorkerCmd::History(cmd)) = rx.try_recv() {
        cmd.apply(None::<&mut FakeStore>, FakeStore::accept);
    }
    let got = io.try_recv().unwrap();
    assert_eq!((got.result.batch_id, got.result.direction), (3, Restore));
    assert!(matches!(got.result.outcome, NotAccepted(_)));
    assert_eq!(io.owed(), 0);
}

#[test]
fn a_lost_batch_still_gets_one_reply_per_rank() {
    let (gone, _) = mpsc::channel();
    let (queued, queue) = mpsc::channel();
    let (dropped, rx) = mpsc::channel();
    let mut io = HistoryIo::new(vec![gone, queued, dropped], shared());
    io.submit(batch(8, Save));
    // Rank 0 was gone before the send. Rank 1 exits with the command queued.
    drop(queue);
    // Rank 2 loses the callback after it took the batch.
    let (seen, _seen) = mpsc::channel();
    let (replies, _) = mpsc::channel();
    let mut store = FakeStore { seen, replies };
    let Ok(WorkerCmd::History(cmd)) = rx.try_recv() else {
        panic!("expected a Host KV command");
    };
    cmd.apply(Some(&mut store), |_, _, reply| drop(reply));

    for rank in 0..3 {
        let got = io.try_recv().unwrap();
        assert_eq!((got.rank, got.result.batch_id), (rank, 8));
        assert!(matches!(got.result.outcome, Failed(_)));
    }
    assert!(io.try_recv().is_none());
    assert_eq!(io.owed(), 0);
}

#[test]
fn replies_from_before_a_wake_stay_in_the_old_inbox() {
    let shared = shared();
    let (tx, rx) = mpsc::channel();
    let mut old = HistoryIo::new(vec![tx.clone()], shared.clone());
    old.submit(batch(1, Save));
    let new = HistoryIo::new(vec![tx], shared);
    drop(rx);
    assert!(old.has_ready() && !new.has_ready());
}

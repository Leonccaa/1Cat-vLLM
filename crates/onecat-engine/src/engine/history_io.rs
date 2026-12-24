// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Background save and restore of Host KV prefixes, between the coordinator and the ranks.
//!
//! A batch travels through each rank's command queue, so it stays behind the Main work
//! already dispatched. The worker passes it to its copy threads and goes on. Every rank
//! answers a batch exactly once, into an inbox that also wakes the coordinator.
//!
//! The coordinator decides what to copy, keeps sources and targets alive until all ranks
//! answered, and publishes or drops the result. Before `submit` it must have:
//! - for a save, committed the step that carries `save_gdn_copies`, or dispatched the one
//!   that carries `tail_saves`. An aborted step leaves the snapshot slot unwritten;
//! - sent any deferred MTP sync, which may still write to source or target blocks;
//! - collected the Lane chunk that last used the blocks or slot. Lane ranks synchronize
//!   their stream before they reply, and `ready` covers Main streams only.

use std::collections::VecDeque;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use onecat_hostkv::layout::SNAPSHOT_HALF_BYTES;
use onecat_models::{
    HostKvSnapshotBatch, HostKvSnapshotConfig, HostKvSnapshotDirection, HostKvSnapshotOutcome,
    HostKvSnapshotReply, HostKvSnapshotResult, HostKvSnapshotRunner, HostKvSnapshotTiming,
    HostKvTraffic, ModelRunner,
};
use onecat_ops::{OnecatStream, Session};
use parking_lot::Mutex;

use super::types::{SharedState, WorkerCmd};
use crate::request::GenerateRequest;

/// Pinned staging of each direction, two halves.
const STAGING_BYTES: usize = 2 * SNAPSHOT_HALF_BYTES as usize;

/// Copy settings of all ranks, each with `payload_bytes` of pageable records. Every call makes
/// a new turn, so two engines never wait for each other.
pub(super) fn config(payload_bytes: usize, serial_save: bool) -> HostKvSnapshotConfig {
    HostKvSnapshotConfig {
        staging_bytes_per_direction: STAGING_BYTES,
        payload_cap_bytes: payload_bytes,
        save_turn: serial_save.then(Arc::default),
    }
}

/// Start both copy threads of this rank.
pub(super) fn start(
    runner: &mut dyn ModelRunner,
    sess: &Session,
    config: HostKvSnapshotConfig,
) -> Result<()> {
    runner
        .hostkv_snapshot()
        .context("this model has no Host KV prefix checkpoints")?
        .start(sess, config)
        .context("start Host KV prefix copies")
}

/// Finish accepted batches and drop all records. Their replies are in the inbox on return.
pub(super) fn stop(runner: &mut dyn ModelRunner) {
    if let Some(store) = runner.hostkv_snapshot()
        && let Err(error) = store.stop()
    {
        tracing::error!("Host KV prefix copies did not stop cleanly: {error:#}");
    }
}

/// One rank's final result of a batch.
#[derive(Debug)]
pub(super) struct RankReply {
    pub(super) rank: usize,
    pub(super) result: HostKvSnapshotResult,
}

struct Inbox {
    replies: Mutex<VecDeque<RankReply>>,
    shared: Arc<SharedState>,
}

impl Inbox {
    fn push(&self, reply: RankReply) {
        self.replies.lock().push_back(reply);
        // `HistoryIo::wait` checks the inbox under this lock, so it cannot miss the wake-up.
        let _incoming = self.shared.incoming.lock();
        self.shared.wake.notify_all();
    }
}

/// Owes the coordinator one reply, and still sends it if the batch is lost on the way.
pub(super) struct ReplyTo {
    rank: usize,
    batch_id: u64,
    direction: HostKvSnapshotDirection,
    inbox: Option<Arc<Inbox>>,
}

impl ReplyTo {
    pub(super) fn send(mut self, result: HostKvSnapshotResult) {
        if let Some(inbox) = self.inbox.take() {
            inbox.push(RankReply {
                rank: self.rank,
                result,
            });
        }
    }

    fn without_copy(&self, outcome: HostKvSnapshotOutcome) -> HostKvSnapshotResult {
        HostKvSnapshotResult {
            batch_id: self.batch_id,
            direction: self.direction,
            outcome,
            timing: HostKvSnapshotTiming::default(),
        }
    }
}

impl Drop for ReplyTo {
    fn drop(&mut self) {
        if let Some(inbox) = self.inbox.take() {
            let error = format!("rank {} dropped Host KV batch {}", self.rank, self.batch_id);
            inbox.push(RankReply {
                rank: self.rank,
                result: self.without_copy(HostKvSnapshotOutcome::Failed(error.into())),
            });
        }
    }
}

/// Payload of `WorkerCmd::History`. Never answered on the worker's own reply channel.
pub(super) enum HistoryCmd {
    Submit(Arc<HostKvSnapshotBatch>, ReplyTo),
    Cancel(u64),
    Remove(Arc<[u64]>),
}

impl HistoryCmd {
    /// `ready` is the stream of the worker's latest Main work. `store` is `None` during sleep.
    pub(super) fn run(
        self,
        sess: &Session,
        store: Option<&mut dyn HostKvSnapshotRunner>,
        ready: OnecatStream,
    ) {
        self.apply(store, |store, batch, reply| {
            store.submit(sess, batch, ready, reply);
        });
    }

    fn apply<S: HostKvSnapshotRunner + ?Sized>(
        self,
        store: Option<&mut S>,
        submit: impl FnOnce(&mut S, HostKvSnapshotBatch, HostKvSnapshotReply),
    ) {
        match (self, store) {
            (Self::Submit(batch, reply), Some(store)) => submit(
                store,
                Arc::unwrap_or_clone(batch),
                Box::new(move |result| reply.send(result)),
            ),
            (Self::Submit(_, reply), None) => {
                let why = "this rank holds no Host KV records".to_string();
                let result = reply.without_copy(HostKvSnapshotOutcome::NotAccepted(why));
                reply.send(result);
            }
            (Self::Cancel(batch_id), Some(store)) => store.cancel(batch_id),
            (Self::Remove(ids), Some(store)) => store.remove(&ids),
            // Sleep already dropped the records.
            (Self::Cancel(_) | Self::Remove(_), None) => {}
        }
    }
}

/// Sample device counters at idle. The last reply can be collected on a
/// later idle poll, without holding up dispatch or a control request.
pub(super) struct TrafficSample {
    replies: mpsc::Receiver<Result<HostKvTraffic>>,
    remaining: usize,
    sum: HostKvTraffic,
}

impl TrafficSample {
    pub(super) fn poll(&mut self) -> Result<Option<HostKvTraffic>> {
        while self.remaining > 0 {
            match self.replies.try_recv() {
                Ok(traffic) => self.sum.merge(traffic?),
                Err(mpsc::TryRecvError::Empty) => return Ok(None),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(anyhow!("host KV worker stopped"));
                }
            }
            self.remaining -= 1;
        }
        Ok(Some(std::mem::take(&mut self.sum)))
    }
}

/// Coordinator end. Build a new one after each wake: late replies of an older one cannot
/// reach it. Do not call `submit` while holding `SharedState::incoming`.
pub(super) struct HistoryIo {
    workers: Vec<mpsc::Sender<WorkerCmd>>,
    inbox: Arc<Inbox>,
    owed: usize,
}

impl HistoryIo {
    pub(super) fn new(workers: Vec<mpsc::Sender<WorkerCmd>>, shared: Arc<SharedState>) -> Self {
        Self {
            workers,
            inbox: Arc::new(Inbox {
                replies: Mutex::default(),
                shared,
            }),
            owed: 0,
        }
    }

    /// Queue the batch on every rank. Never waits. A rank whose worker is gone answers
    /// `Failed`.
    pub(super) fn submit(&mut self, batch: HostKvSnapshotBatch) {
        let batch = Arc::new(batch);
        self.owed += self.workers.len();
        for (rank, worker) in self.workers.iter().enumerate() {
            let reply = ReplyTo {
                rank,
                batch_id: batch.batch_id,
                direction: batch.direction,
                inbox: Some(self.inbox.clone()),
            };
            // A failed send returns the command, and dropping it replies.
            drop(worker.send(WorkerCmd::History(HistoryCmd::Submit(batch.clone(), reply))));
        }
    }

    /// Stop the batch on every rank at the next safe point. All ranks still reply.
    pub(super) fn cancel(&self, batch_id: u64) {
        self.broadcast(|| HistoryCmd::Cancel(batch_id));
    }

    /// Drop RAM records that no open batch uses. Later saves can reuse their space.
    pub(super) fn remove(&self, ids: Vec<u64>) {
        if !ids.is_empty() {
            let ids: Arc<[u64]> = ids.into();
            self.broadcast(|| HistoryCmd::Remove(ids.clone()));
        }
    }

    fn broadcast(&self, command: impl Fn() -> HistoryCmd) {
        for worker in &self.workers {
            // A worker that is gone has no records left.
            drop(worker.send(WorkerCmd::History(command())));
        }
    }

    pub(super) fn try_recv(&mut self) -> Option<RankReply> {
        let reply = self.inbox.replies.lock().pop_front()?;
        self.owed -= 1;
        Some(reply)
    }

    /// Called at idle after all step acknowledgements.
    pub(super) fn traffic(&self) -> Result<TrafficSample> {
        let (tx, rx) = mpsc::channel();
        for worker in &self.workers {
            worker
                .send(WorkerCmd::HostKvTraffic(tx.clone()))
                .map_err(|_| anyhow!("host KV worker stopped"))?;
        }
        Ok(TrafficSample {
            replies: rx,
            remaining: self.workers.len(),
            sum: HostKvTraffic::default(),
        })
    }

    /// Rank replies not received yet, including those in the inbox. Zero once drained.
    pub(super) fn owed(&self) -> usize {
        self.owed
    }

    /// For wait loops that already hold `SharedState::incoming`.
    pub(super) fn has_ready(&self) -> bool {
        !self.inbox.replies.lock().is_empty()
    }

    /// Sleep until a reply, any other coordinator wake-up or `timeout`. Returns at once if a
    /// reply is ready or `busy` reports other work. `busy` sees the new requests under their
    /// lock and leaves them queued. When draining for sleep, pass `|_| false`.
    pub(super) fn wait(&self, timeout: Duration, busy: impl FnOnce(&[GenerateRequest]) -> bool) {
        let mut incoming = self.inbox.shared.incoming.lock();
        if !self.has_ready() && !busy(&incoming) {
            self.inbox.shared.wake.wait_for(&mut incoming, timeout);
        }
    }
}

#[cfg(test)]
#[path = "history_io_tests.rs"]
mod tests;

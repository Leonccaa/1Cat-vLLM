// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Copy threads of one rank and the life of a batch.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::ops::DerefMut;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result, ensure};

use super::pipe::{
    Dma, IndexRun, Pipe, PipeError, Segment, SlabSet, index_runs, index_segments, us,
};
use super::store::{Kind, PageShape, Slot, SnapshotStore, zeroed};
use super::{
    HostKvSnapshotBatch, HostKvSnapshotDirection, HostKvSnapshotOutcome as Outcome,
    HostKvSnapshotReply, HostKvSnapshotResult, HostKvSnapshotTiming, SnapshotSource, StatePiece,
};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Shared {
    /// Batches without a reply yet, with their cancel flags.
    open: Mutex<HashMap<u64, Arc<AtomicBool>>>,
    store: Mutex<SnapshotStore>,
}

/// Replies exactly once, even if the batch is dropped with its queue.
struct Reply {
    batch_id: u64,
    direction: HostKvSnapshotDirection,
    timing: HostKvSnapshotTiming,
    send: Option<HostKvSnapshotReply>,
    shared: Arc<Shared>,
}

impl Reply {
    fn send(mut self, outcome: Outcome) {
        self.finish(outcome);
    }

    fn finish(&mut self, outcome: Outcome) {
        let Some(send) = self.send.take() else {
            return;
        };
        lock(&self.shared.open).remove(&self.batch_id);
        send(HostKvSnapshotResult {
            batch_id: self.batch_id,
            direction: self.direction,
            outcome,
            timing: self.timing,
        });
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        self.finish(Outcome::Failed(anyhow::anyhow!(
            "Host KV copy thread stopped before batch {} finished",
            self.batch_id
        )));
    }
}

struct State {
    slot: i32,
    id: u64,
    parts: Vec<StatePiece>,
    host: Vec<u8>,
}

struct Job<R> {
    states: Vec<State>,
    /// `(global block, record)`, ascending once accepted.
    indices: Vec<(i32, u64)>,
    ready: R,
    cancelled: Arc<AtomicBool>,
    queued: Instant,
    reply: Reply,
}

/// What a copy thread receives, in order. Removals go to the save thread, the only one
/// that takes and returns pages.
enum Work<R> {
    Copy(Job<R>),
    Remove(Vec<u64>),
}

/// The slabs and copies of an accepted batch.
struct Plan {
    slabs: SlabSet,
    states: Vec<(usize, usize)>, // slab and offset of each state
    segments: Vec<Segment>,
    runs: Vec<IndexRun>,
    /// Pages a save has to publish or return.
    slots: Vec<(Kind, u64, Slot)>,
}

/// One direction: its thread owns the stream and the staging area.
struct Lane<D, S> {
    dma: D,
    staging: S,
    source: Arc<dyn SnapshotSource>,
    shared: Arc<Shared>,
}

/// Why a batch ended without completing.
enum Stop {
    NotAccepted(anyhow::Error),
    Cancelled,
    Failed(anyhow::Error),
    /// The device may still own the staging area and the GPU ranges.
    Lost(anyhow::Error),
}

impl From<PipeError> for Stop {
    fn from(err: PipeError) -> Self {
        match err {
            PipeError::Cancelled => Self::Cancelled,
            PipeError::Drained(err) => Self::Failed(err),
            PipeError::Fatal(err) => Self::Lost(err),
        }
    }
}

impl<D: Dma, S: DerefMut<Target = [u8]> + Send + 'static> Lane<D, S> {
    fn run(mut self, queue: mpsc::Receiver<Work<D::Ready>>) {
        while let Ok(work) = queue.recv() {
            let mut job = match work {
                Work::Copy(job) => job,
                Work::Remove(ids) => {
                    lock(&self.shared.store).remove(&ids);
                    continue;
                }
            };
            job.reply.timing.queued_us = us(job.queued);
            let result = if job.cancelled.load(Ordering::Acquire) {
                Err(Stop::Cancelled)
            } else if job.reply.direction == HostKvSnapshotDirection::Save {
                self.save(&mut job)
            } else {
                self.restore(&mut job)
            };
            let mut lost = false;
            let outcome = match result {
                Ok(bytes) => Outcome::Completed { bytes },
                Err(Stop::NotAccepted(err)) => Outcome::NotAccepted(format!("{err:#}")),
                Err(Stop::Cancelled) => Outcome::Cancelled,
                Err(Stop::Failed(err)) => Outcome::Failed(err),
                Err(Stop::Lost(err)) => {
                    lost = true;
                    Outcome::Failed(err)
                }
            };
            tracing::debug!(
                batch = job.reply.batch_id,
                direction = ?job.reply.direction,
                states = job.states.len(),
                pages = job.indices.len(),
                timing = ?job.reply.timing,
                ?outcome,
                "hostkv_snapshot"
            );
            job.reply.send(outcome);
            if lost {
                // Never free memory the device might still write.
                std::mem::forget(self);
                return;
            }
        }
    }

    /// Reserve, copy and publish on this rank. Zeroing new slabs happens here, outside
    /// the store lock. Records appear only once their bytes are complete.
    fn save(&mut self, job: &mut Job<D::Ready>) -> Result<u64, Stop> {
        let mut plan = self.accept_save(job).map_err(Stop::NotAccepted)?;
        let result = self.fill(job, &plan);
        let slots = std::mem::take(&mut plan.slots);
        drop(plan); // let go of the slabs before the next save may pack them
        let mut store = lock(&self.shared.store);
        for (kind, id, slot) in slots {
            store.settle(kind, id, slot, result.is_ok());
        }
        result
    }

    fn fill(&mut self, job: &mut Job<D::Ready>, plan: &Plan) -> Result<u64, Stop> {
        for (state, &(slab, at)) in job.states.iter().zip(&plan.states) {
            let mut ram = plan.slabs.get(slab).map_err(Stop::Failed)?.write();
            let ram = &mut ram[at..];
            let mut off = 0;
            for part in &state.parts {
                // A reused slot must not pass old bytes off as this endpoint's.
                if part.gpu.is_none() {
                    ram[off..off + part.bytes].fill(0);
                }
                off += part.bytes;
            }
            ram[state.host_range()].copy_from_slice(&state.host);
        }
        self.copy(job, plan, true)
    }

    fn accept_save(&mut self, job: &mut Job<D::Ready>) -> Result<Plan> {
        self.check(job)?;
        let grow = {
            let mut store = lock(&self.shared.store);
            ensure!(
                job.ids().all(|id| !store.contains(id)),
                "Host KV RAM record already exists"
            );
            store.reserve(job.states.len(), job.indices.len())?
        };
        let start = Instant::now();
        let mut slabs = Vec::with_capacity(grow.slabs.len());
        let mut failed = None;
        for (kind, capacity, bytes) in grow.slabs {
            match zeroed(bytes) {
                Ok(data) => slabs.push((kind, capacity, data)),
                Err(err) => {
                    failed = Some(err);
                    break;
                }
            }
        }
        job.reply.timing.alloc_us = us(start);
        let mut store = lock(&self.shared.store);
        // Memory obtained before a failure stays for the next batch.
        for (kind, capacity, data) in slabs {
            store.add_slab(kind, capacity, data);
        }
        if let Some(err) = failed {
            return Err(err.into());
        }
        let states = store.take(Kind::State, job.states.len())?;
        let indices = store.take(Kind::Index, job.indices.len())?;
        let slots = job
            .states
            .iter()
            .zip(&states)
            .map(|(s, lease)| (Kind::State, s.id, lease.slot))
            .chain(
                job.indices
                    .iter()
                    .zip(&indices)
                    .map(|(&(_, id), lease)| (Kind::Index, id, lease.slot)),
            )
            .collect();
        Ok(Plan {
            slots,
            ..Plan::new(job, states, indices)
        })
    }

    /// Large index lists are checked here, not on the forward thread.
    fn check(&self, job: &mut Job<D::Ready>) -> Result<()> {
        let mut ids = HashSet::with_capacity(job.states.len() + job.indices.len());
        for id in job.ids() {
            ensure!(ids.insert(id), "duplicate Host KV RAM record {id}");
        }
        job.indices.sort_unstable();
        ensure!(
            job.indices.windows(2).all(|w| w[0].0 != w[1].0),
            "duplicate Host KV index block"
        );
        let (_, blocks) = self.source.index();
        for &(block, _) in [job.indices.first(), job.indices.last()]
            .into_iter()
            .flatten()
        {
            ensure!(
                usize::try_from(block).is_ok_and(|b| b < blocks),
                "invalid Host KV index block {block}"
            );
        }
        Ok(())
    }

    /// The caller keeps the records until the reply, so holding their slabs is enough.
    fn restore(&mut self, job: &mut Job<D::Ready>) -> Result<u64, Stop> {
        let plan = self.accept_restore(job).map_err(Stop::NotAccepted)?;
        let bytes = self.copy(job, &plan, false)?;
        for (state, &(slab, at)) in job.states.iter().zip(&plan.states) {
            let ram = plan.slabs.get(slab).map_err(Stop::Failed)?.read();
            self.source
                .set_host_state(state.slot, &ram[at..][state.host_range()])
                .map_err(Stop::Failed)?;
        }
        Ok(bytes)
    }

    fn accept_restore(&mut self, job: &mut Job<D::Ready>) -> Result<Plan> {
        self.check(job)?;
        let mut store = lock(&self.shared.store);
        let states = store.read(Kind::State, job.states.iter().map(|s| s.id))?;
        let indices = store.read(Kind::Index, job.indices.iter().map(|&(_, id)| id))?;
        Ok(Plan::new(job, states, indices))
    }

    /// Bytes moved between GPU and RAM.
    fn copy(&mut self, job: &mut Job<D::Ready>, plan: &Plan, saving: bool) -> Result<u64, Stop> {
        let start = Instant::now();
        self.dma.after(&job.ready).map_err(Stop::Failed)?;
        job.reply.timing.ready_wait_us = us(start);
        if job.cancelled.load(Ordering::Acquire) {
            return Err(Stop::Cancelled);
        }
        let source = self.source.clone();
        let (layers, _) = source.index();
        let width = source.layout().index_block_bytes_per_layer;
        let segments = plan
            .segments
            .iter()
            .copied()
            .chain(index_segments(&plan.runs, layers, width));
        let bytes = Pipe {
            dma: &mut self.dma,
            staging: &mut self.staging,
            slabs: &plan.slabs,
            saving,
            cancelled: &job.cancelled,
            timing: &mut job.reply.timing,
            bytes: 0,
        }
        .run(segments)?;
        Ok(bytes)
    }
}

impl State {
    /// Host-side state follows the GPU parts in RAM.
    fn host_range(&self) -> std::ops::Range<usize> {
        let start = self.parts.iter().map(|p| p.bytes).sum::<usize>();
        start..start + self.host.len()
    }
}

impl<R> Job<R> {
    fn ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.states
            .iter()
            .map(|s| s.id)
            .chain(self.indices.iter().map(|&(_, id)| id))
    }
}

impl Plan {
    fn new<R>(
        job: &Job<R>,
        states: Vec<super::store::Lease>,
        indices: Vec<super::store::Lease>,
    ) -> Self {
        let mut plan = Self {
            slabs: SlabSet::default(),
            states: Vec::with_capacity(states.len()),
            segments: Vec::new(),
            runs: Vec::new(),
            slots: Vec::new(),
        };
        for (state, lease) in job.states.iter().zip(states) {
            let mut off = lease.slot.page * state.host_range().end;
            let slab = plan.slabs.add(lease.slab);
            plan.states.push((slab, off));
            for part in &state.parts {
                plan.segments.extend(part.gpu.map(|gpu| Segment {
                    gpu,
                    slab,
                    off,
                    bytes: part.bytes,
                    index: false,
                }));
                off += part.bytes;
            }
        }
        plan.runs = index_runs(
            job.indices.iter().map(|&(block, _)| block as usize),
            indices,
            &mut plan.slabs,
        );
        plan
    }
}

/// Both directions of one rank. Dropping it finishes accepted batches first.
pub(crate) struct SnapshotIo<R> {
    source: Arc<dyn SnapshotSource>,
    shared: Arc<Shared>,
    save: Option<mpsc::Sender<Work<R>>>,
    restore: Option<mpsc::Sender<Work<R>>>,
    threads: Vec<JoinHandle<()>>,
}

impl<R> SnapshotIo<R> {
    /// Finish accepted batches and join both threads. Later batches are refused.
    pub fn close(&mut self) -> Result<()> {
        // Queued jobs outlive their senders, so closing first still runs all of them.
        self.save = None;
        self.restore = None;
        let mut ok = true;
        for thread in self.threads.drain(..) {
            ok &= thread.join().is_ok();
        }
        ensure!(ok, "Host KV copy thread panicked");
        Ok(())
    }
}

impl<R: Send + 'static> SnapshotIo<R> {
    /// `save` and `restore` are each a stream and its staging area.
    pub fn new<D, S>(
        source: Arc<dyn SnapshotSource>,
        cap: usize,
        save: (D, S),
        restore: (D, S),
    ) -> Result<Self>
    where
        D: Dma<Ready = R>,
        S: DerefMut<Target = [u8]> + Send + 'static,
    {
        let layout = source.layout();
        ensure!(
            layout.index_page_bytes == layout.index_layers * layout.index_block_bytes_per_layer
                && source.index().0.len() == layout.index_layers,
            "inconsistent Host KV snapshot layout"
        );
        let store = SnapshotStore::new(
            PageShape::new(layout.state_bytes, 1)?,
            PageShape::new(layout.index_page_bytes, layout.index_layers.max(1))?,
            cap,
        )?;
        let mut io = Self {
            source,
            shared: Arc::new(Shared {
                open: Mutex::default(),
                store: Mutex::new(store),
            }),
            save: None,
            restore: None,
            threads: Vec::with_capacity(2),
        };
        io.save = Some(io.spawn("hostkv-save", save)?);
        io.restore = Some(io.spawn("hostkv-restore", restore)?);
        Ok(io)
    }

    fn spawn<D, S>(&mut self, name: &str, (dma, staging): (D, S)) -> Result<mpsc::Sender<Work<R>>>
    where
        D: Dma<Ready = R>,
        S: DerefMut<Target = [u8]> + Send + 'static,
    {
        ensure!(
            staging.len() >= 2 && staging.len().is_multiple_of(2),
            "Host KV staging area needs two equal halves"
        );
        let lane = Lane {
            dma,
            staging,
            source: self.source.clone(),
            shared: self.shared.clone(),
        };
        let (tx, rx) = mpsc::channel();
        self.threads.push(
            std::thread::Builder::new()
                .name(name.into())
                .spawn(move || lane.run(rx))
                .context("start Host KV copy thread")?,
        );
        Ok(tx)
    }

    /// `ready` captures the batch's dependency. It runs on the caller's thread, only for
    /// a valid batch.
    pub fn submit(
        &self,
        batch: HostKvSnapshotBatch,
        ready: impl FnOnce() -> Result<R>,
        reply: HostKvSnapshotReply,
    ) {
        let (batch_id, direction) = (batch.batch_id, batch.direction);
        let cancelled = Arc::new(AtomicBool::new(false));
        let fresh = match lock(&self.shared.open).entry(batch_id) {
            Entry::Occupied(_) => false,
            Entry::Vacant(e) => {
                e.insert(cancelled.clone());
                true
            }
        };
        let timing = HostKvSnapshotTiming::default();
        if !fresh {
            return reply(HostKvSnapshotResult {
                batch_id,
                direction,
                outcome: Outcome::NotAccepted(format!("Host KV batch {batch_id} is still open")),
                timing,
            });
        }
        let reply = Reply {
            batch_id,
            direction,
            timing,
            send: Some(reply),
            shared: self.shared.clone(),
        };
        let states = match self.states(&batch.states, &batch.draft_blocks) {
            Ok(states) => states,
            Err(err) => return reply.send(Outcome::NotAccepted(format!("{err:#}"))),
        };
        let ready = match ready() {
            Ok(ready) => ready,
            Err(err) => return reply.send(Outcome::Failed(err)),
        };
        let job = Job {
            states,
            indices: batch.indices,
            ready,
            cancelled,
            queued: Instant::now(),
            reply,
        };
        let queue = match direction {
            HostKvSnapshotDirection::Save => &self.save,
            HostKvSnapshotDirection::Restore => &self.restore,
        };
        // A stopped thread hands the job back, and dropping it replies.
        if let Some(queue) = queue {
            drop(queue.send(Work::Copy(job)));
        }
    }

    /// Slot mapping and host-side state belong to the caller's thread.
    fn states(&self, states: &[(i32, u64)], draft: &[i32]) -> Result<Vec<State>> {
        let layout = self.source.layout();
        let pages = layout.draft_window_pages;
        ensure!(
            draft.len() == states.len() * pages,
            "Host KV batch lists {} draft blocks for {} states of {pages}",
            draft.len(),
            states.len()
        );
        let mut out: Vec<State> = Vec::with_capacity(states.len());
        for (i, &(slot, id)) in states.iter().enumerate() {
            ensure!(
                out.iter().all(|s| s.slot != slot),
                "duplicate prefix snapshot slot {slot}"
            );
            let state = State {
                slot,
                id,
                parts: self
                    .source
                    .state_parts(slot, &draft[i * pages..(i + 1) * pages])?,
                host: self.source.host_state(slot),
            };
            ensure!(
                state.host_range().end == layout.state_bytes,
                "prefix snapshot slot {slot} does not match its layout"
            );
            out.push(state);
        }
        Ok(out)
    }

    pub fn cancel(&self, batch_id: u64) {
        if let Some(flag) = lock(&self.shared.open).get(&batch_id) {
            flag.store(true, Ordering::Release);
        }
    }

    pub fn remove(&self, ids: &[u64]) {
        if let Some(queue) = &self.save {
            // A stopped thread has no use for the pages either.
            drop(queue.send(Work::Remove(ids.to_vec())));
        }
    }
}

impl<R> Drop for SnapshotIo<R> {
    fn drop(&mut self) {
        if let Err(err) = self.close() {
            tracing::error!("{err:#}");
        }
    }
}

#[cfg(test)]
#[path = "hostkv_snapshot_exec_tests.rs"]
mod tests;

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

use super::pipe::{Dma, IndexRun, Pipe, Segment, SlabSet, index_runs, index_segments, us};
use super::{
    CopyResult as Result, HostKvSnapshotBatch, HostKvSnapshotDirection,
    HostKvSnapshotOutcome as Outcome, HostKvSnapshotReply, HostKvSnapshotResult,
    HostKvSnapshotTiming, SnapshotSource, StatePiece, Stop,
};
use crate::store::{Kind, PageShape, Slot, SnapshotStore, zeroed};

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
        self.finish(outcome, |_| {});
    }

    fn finish(&mut self, outcome: Outcome, report: impl FnOnce(&HostKvSnapshotResult)) {
        let result = HostKvSnapshotResult {
            batch_id: self.batch_id,
            direction: self.direction,
            outcome,
            timing: self.timing,
        };
        report(&result);
        let Some(send) = self.send.take() else {
            return;
        };
        lock(&self.shared.open).remove(&self.batch_id);
        send(result);
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if self.send.is_some() {
            let msg = format!(
                "Host KV copy thread stopped before batch {} finished",
                self.batch_id
            );
            self.finish(Outcome::Failed(msg.into()), |_| {});
        }
    }
}

struct State<P> {
    slot: i32,
    id: u64,
    parts: Vec<StatePiece<P>>,
    host: Vec<u8>,
}

struct Job<D: Dma> {
    segment: Option<crate::prefix::StateSegment>,
    states: Vec<State<D::Ptr>>,
    /// `(global block, record)`, ascending once accepted.
    indices: Vec<(i32, u64)>,
    ready: D::Ready,
    cancelled: Arc<AtomicBool>,
    queued: Instant,
    reply: Reply,
}

/// What a copy thread receives, in order. Removals go to the save thread, the only one
/// that takes and returns pages.
enum Work<D: Dma> {
    Copy(Job<D>),
    Remove(Vec<u64>),
}

/// The slabs and copies of an accepted batch.
struct Plan<P> {
    slabs: SlabSet,
    states: Vec<(usize, usize)>, // slab and offset of each pageable state
    segments: Vec<Segment<P>>,
    runs: Vec<IndexRun>,
    /// Pages a save has to publish or return.
    slots: Vec<(Kind, u64, Slot)>,
}

/// One direction: its thread owns the stream and the staging area.
struct Lane<D: Dma, S> {
    dma: D,
    staging: S,
    source: Arc<dyn SnapshotSource<D::Ptr>>,
    shared: Arc<Shared>,
}

impl<D: Dma, S: DerefMut<Target = [u8]> + Send + 'static> Lane<D, S> {
    fn run(mut self, queue: mpsc::Receiver<Work<D>>) {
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
            let lost = matches!(result, Err(Stop::Fatal(_)));
            let outcome = match result {
                Ok(bytes) => Outcome::Completed { bytes },
                Err(Stop::NotAccepted(err)) => Outcome::NotAccepted(format!("{err:#}")),
                Err(Stop::Cancelled) => Outcome::Cancelled,
                Err(Stop::Drained(err) | Stop::Fatal(err)) => Outcome::Failed(err),
            };
            job.reply.finish(outcome, |result| {
                D::report(result, job.states.len(), job.indices.len())
            });
            if lost {
                // Never free memory the device might still write.
                std::mem::forget(self);
                return;
            }
        }
    }

    /// Reserve, copy and publish on this rank. Zeroing new slabs happens here, outside
    /// the store lock. Records appear only once their bytes are complete.
    fn save(&mut self, job: &mut Job<D>) -> Result<u64, Stop> {
        let mut plan = self.accept_save(job).map_err(Stop::NotAccepted)?;
        let result = self.fill(job, &plan);
        let slots = std::mem::take(&mut plan.slots);
        drop(plan); // let go of the slabs before the next save may pack them
        let mut store = lock(&self.shared.store);
        if let Some(segment) = job.segment
            && result.is_ok()
        {
            store.mapped.insert(job.states[0].id, segment);
        }
        for (kind, id, slot) in slots {
            store.settle(kind, id, slot, result.is_ok());
        }
        result
    }

    fn fill(&mut self, job: &mut Job<D>, plan: &Plan<D::Ptr>) -> Result<u64, Stop> {
        for (state, &(slab, at)) in job.states.iter().zip(&plan.states) {
            let mut ram = plan.slabs.get(slab).map_err(Stop::Drained)?.write();
            let ram = &mut ram[at..];
            for gap in state.holes() {
                ram[gap].fill(0);
            }
            ram[state.host_range()].copy_from_slice(&state.host);
        }
        let bytes = self.copy(job, plan, true)?;
        // The ready event and every DMA have completed before touching the
        // mapped holes and the host-only suffix.
        if let Some(segment) = job.segment {
            let state = &job.states[0];
            let source = self.source.as_ref();
            for gap in state.holes() {
                segment
                    .visit(source, gap.start, gap.len(), |_, ram| ram.fill(0))
                    .map_err(Stop::Drained)?;
            }
            segment
                .visit(
                    source,
                    state.host_range().start,
                    state.host.len(),
                    |part, ram| ram.copy_from_slice(&state.host[part]),
                )
                .map_err(Stop::Drained)?;
        }
        Ok(bytes)
    }

    fn accept_save(&mut self, job: &mut Job<D>) -> Result<Plan<D::Ptr>> {
        self.check(job)?;
        let count = if job.segment.is_some() {
            0
        } else {
            job.states.len()
        };
        let grow = {
            let mut store = lock(&self.shared.store);
            if job.ids().any(|id| store.contains(id)) {
                return Err("Host KV RAM record already exists".into());
            }
            if let Some(segment) = job.segment
                && store.mapped.values().any(|&s| s == segment)
            {
                return Err("Host KV mapped state already occupied".into());
            }
            store.reserve(count, job.indices.len())?
        };
        let start = Instant::now();
        let mut slabs = Vec::with_capacity(grow.slabs.len());
        let allocated = grow
            .slabs
            .into_iter()
            .try_for_each(|(kind, capacity, bytes)| {
                zeroed(bytes).map(|data| slabs.push((kind, capacity, data)))
            });
        job.reply.timing.alloc_us = us(start);
        let mut store = lock(&self.shared.store);
        // Memory obtained before a failure stays for the next batch.
        for (kind, capacity, data) in slabs {
            store.add_slab(kind, capacity, data);
        }
        allocated?;
        let states = store.take(Kind::State, count)?;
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
    fn check(&self, job: &mut Job<D>) -> Result<()> {
        if let Some(segment) = job.segment
            && (job.states.len() != 1 || segment.state_bytes != self.source.layout().state_bytes)
        {
            return Err("invalid Host KV mapped checkpoint".into());
        }
        let mut ids = HashSet::with_capacity(job.states.len() + job.indices.len());
        for id in job.ids() {
            if !ids.insert(id) {
                return Err(format!("duplicate Host KV RAM record {id}").into());
            }
        }
        job.indices.sort_unstable();
        if job.indices.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err("duplicate Host KV index block".into());
        }
        let (_, blocks) = self.source.index();
        for &(block, _) in [job.indices.first(), job.indices.last()]
            .into_iter()
            .flatten()
        {
            if block < 0 || block as usize >= blocks {
                return Err(format!("invalid Host KV index block {block}").into());
            }
        }
        Ok(())
    }

    /// The caller keeps the records until the reply, so holding their slabs is enough.
    fn restore(&mut self, job: &mut Job<D>) -> Result<u64, Stop> {
        let plan = self.accept_restore(job).map_err(Stop::NotAccepted)?;
        let bytes = self.copy(job, &plan, false)?;
        if let Some(segment) = job.segment {
            let state = &mut job.states[0];
            segment
                .visit(
                    self.source.as_ref(),
                    state.host_range().start,
                    state.host.len(),
                    |part, ram| state.host[part].copy_from_slice(ram),
                )
                .map_err(Stop::Drained)?;
            self.source
                .set_host_state(state.slot, &state.host)
                .map_err(Stop::Drained)?;
        }
        for (state, &(slab, at)) in job.states.iter().zip(&plan.states) {
            let ram = plan.slabs.get(slab).map_err(Stop::Drained)?.read();
            self.source
                .set_host_state(state.slot, &ram[at..][state.host_range()])
                .map_err(Stop::Drained)?;
        }
        Ok(bytes)
    }

    fn accept_restore(&mut self, job: &mut Job<D>) -> Result<Plan<D::Ptr>> {
        self.check(job)?;
        let mut store = lock(&self.shared.store);
        let states = if let Some(segment) = job.segment {
            if store.mapped.get(&job.states[0].id) != Some(&segment) {
                return Err("Host KV mapped checkpoint unavailable".into());
            }
            Vec::new()
        } else {
            store.read(Kind::State, job.states.iter().map(|s| s.id))?
        };
        let indices = store.read(Kind::Index, job.indices.iter().map(|&(_, id)| id))?;
        Ok(Plan::new(job, states, indices))
    }

    /// Bytes moved between GPU and RAM.
    fn copy(&mut self, job: &mut Job<D>, plan: &Plan<D::Ptr>, saving: bool) -> Result<u64, Stop> {
        let start = Instant::now();
        self.dma.after(&job.ready).map_err(Stop::Drained)?;
        job.reply.timing.ready_wait_us = us(start);
        if job.cancelled.load(Ordering::Acquire) {
            return Err(Stop::Cancelled);
        }
        let (layers, _) = self.source.index();
        let width = self.source.layout().index_block_bytes_per_layer;
        let segments = plan
            .segments
            .iter()
            .copied()
            .chain(index_segments::<D>(&plan.runs, layers, width));
        Pipe {
            mapped: job.segment.map(|s| (s, self.source.as_ref())),
            dma: &mut self.dma,
            staging: &mut self.staging,
            slabs: &plan.slabs,
            saving,
            cancelled: &job.cancelled,
            timing: &mut job.reply.timing,
            bytes: 0,
        }
        .run(segments)
    }
}

impl<P> State<P> {
    /// Do not pass old bytes off as part of a shorter draft window.
    fn holes(&self) -> impl Iterator<Item = std::ops::Range<usize>> {
        let mut at = 0;
        self.parts.iter().filter_map(move |p| {
            let start = at;
            at += p.bytes;
            p.gpu.is_none().then_some(start..at)
        })
    }

    /// Host-side state follows the GPU parts in RAM.
    fn host_range(&self) -> std::ops::Range<usize> {
        let start = self.parts.iter().map(|p| p.bytes).sum::<usize>();
        start..start + self.host.len()
    }
}

impl<D: Dma> Job<D> {
    fn ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.states
            .iter()
            .map(|s| s.id)
            .chain(self.indices.iter().map(|&(_, id)| id))
    }
}

impl<P: Copy> Plan<P> {
    fn new<D: Dma<Ptr = P>>(
        job: &Job<D>,
        states: Vec<crate::store::Lease>,
        indices: Vec<crate::store::Lease>,
    ) -> Self {
        let mut plan = Self {
            slabs: SlabSet::default(),
            states: Vec::with_capacity(states.len()),
            segments: Vec::new(),
            runs: Vec::new(),
            slots: Vec::new(),
        };
        let mut leases = states.into_iter();
        for state in &job.states {
            let (slab, mut off) = if let Some(lease) = leases.next() {
                let loc = (
                    plan.slabs.add(lease.slab),
                    lease.slot.page * state.host_range().end,
                );
                plan.states.push(loc);
                loc
            } else {
                debug_assert!(job.segment.is_some());
                (0, 0) // mapped state offsets are relative to the segment
            };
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
pub struct SnapshotIo<D: Dma> {
    source: Arc<dyn SnapshotSource<D::Ptr>>,
    shared: Arc<Shared>,
    save: Option<mpsc::Sender<Work<D>>>,
    restore: Option<mpsc::Sender<Work<D>>>,
    threads: Vec<JoinHandle<()>>,
}

impl<D: Dma> SnapshotIo<D> {
    /// Finish accepted batches and join both threads. Later batches are refused.
    pub fn close(&mut self) -> Result<()> {
        // Queued jobs outlive their senders, so closing first still runs all of them.
        self.save = None;
        self.restore = None;
        let mut ok = true;
        for thread in self.threads.drain(..) {
            ok &= thread.join().is_ok();
        }
        if ok {
            Ok(())
        } else {
            Err("Host KV copy thread panicked".into())
        }
    }

    /// `save` and `restore` are each a stream and its staging area.
    pub fn new<S>(
        source: Arc<dyn SnapshotSource<D::Ptr>>,
        cap: usize,
        save: (D, S),
        restore: (D, S),
    ) -> Result<Self>
    where
        S: DerefMut<Target = [u8]> + Send + 'static,
    {
        let layout = source.layout();
        if layout.index_page_bytes != layout.index_layers * layout.index_block_bytes_per_layer
            || source.index().0.len() != layout.index_layers
        {
            return Err("inconsistent Host KV snapshot layout".into());
        }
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

    fn spawn<S>(&mut self, name: &str, (dma, staging): (D, S)) -> Result<mpsc::Sender<Work<D>>>
    where
        S: DerefMut<Target = [u8]> + Send + 'static,
    {
        if staging.len() < 2 || !staging.len().is_multiple_of(2) {
            return Err("Host KV staging area needs two equal halves".into());
        }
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
                .map_err(|e| format!("start Host KV copy thread: {e}"))?,
        );
        Ok(tx)
    }

    /// `ready` captures the batch's dependency. It runs on the caller's thread, only for
    /// a valid batch.
    pub fn submit(
        &self,
        batch: HostKvSnapshotBatch,
        ready: impl FnOnce() -> Result<D::Ready>,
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
            segment: batch.segment,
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
    fn states(&self, states: &[(i32, u64)], draft: &[i32]) -> Result<Vec<State<D::Ptr>>> {
        let layout = self.source.layout();
        let pages = layout.draft_window_pages;
        if draft.len() != states.len() * pages {
            return Err(format!(
                "Host KV batch lists {} draft blocks for {} states of {pages}",
                draft.len(),
                states.len()
            )
            .into());
        }
        let mut out: Vec<State<D::Ptr>> = Vec::with_capacity(states.len());
        for (i, &(slot, id)) in states.iter().enumerate() {
            if out.iter().any(|s| s.slot == slot) {
                return Err(format!("duplicate prefix snapshot slot {slot}").into());
            }
            let state = State {
                slot,
                id,
                parts: self
                    .source
                    .state_parts(slot, &draft[i * pages..(i + 1) * pages])?,
                host: self.source.host_state(slot),
            };
            if state.host_range().end != layout.state_bytes {
                return Err(
                    format!("prefix snapshot slot {slot} does not match its layout").into(),
                );
            }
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

impl<D: Dma> Drop for SnapshotIo<D> {
    fn drop(&mut self) {
        if let Err(err) = self.close() {
            eprintln!("{err:#}");
        }
    }
}

#[cfg(test)]
#[path = "exec_tests.rs"]
mod tests;

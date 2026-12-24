// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Copies between GPU ranges and pageable RAM through one pinned staging area.
//!
//! The staging area is split in two halves. While DMA fills or drains one half, the copy
//! thread moves the other half between staging and storage.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use super::{CopyError, CopyResult as Result, HostKvSnapshotTiming, Stop};
use crate::store::{Lease, Slab};

/// One contiguous GPU range and its bytes in a slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment<P> {
    pub gpu: P,
    /// Position in the batch's slab list.
    pub slab: usize,
    pub off: usize,
    pub bytes: usize,
    /// Index runs of one layer share an allocation and may use one DMA command. State
    /// parts are separate allocations, even when their addresses happen to touch.
    pub index: bool,
}

/// Consecutive GPU blocks stored in consecutive pages of one slab.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexRun {
    slab: usize,
    capacity: usize,
    block: usize,
    page: usize,
    len: usize,
}

/// Slabs held by a batch, each once.
#[derive(Default)]
pub(crate) struct SlabSet(Vec<Arc<Slab>>);

impl SlabSet {
    pub fn add(&mut self, slab: Arc<Slab>) -> usize {
        // Leases arrive in slab order, so the previous one nearly always matches.
        if let Some(i) = self.0.iter().rposition(|s| Arc::ptr_eq(s, &slab)) {
            return i;
        }
        self.0.push(slab);
        self.0.len() - 1
    }

    pub fn get(&self, i: usize) -> Result<&Slab> {
        self.0
            .get(i)
            .map(Arc::as_ref)
            .ok_or_else(|| "missing Host KV slab".into())
    }
}

/// `blocks` must be ascending and paired with `leases`.
pub(crate) fn index_runs(
    blocks: impl Iterator<Item = usize>,
    leases: Vec<Lease>,
    slabs: &mut SlabSet,
) -> Vec<IndexRun> {
    // Scattered pages need one each. Growing would hold two lists at the end.
    let mut runs: Vec<IndexRun> = Vec::with_capacity(leases.len());
    for (block, lease) in blocks.zip(leases) {
        let capacity = lease.slab.capacity();
        let slab = slabs.add(lease.slab);
        let page = lease.slot.page;
        match runs.last_mut() {
            Some(r) if r.slab == slab && r.block + r.len == block && r.page + r.len == page => {
                r.len += 1;
            }
            _ => runs.push(IndexRun {
                slab,
                capacity,
                block,
                page,
                len: 1,
            }),
        }
    }
    runs
}

/// Layer by layer in GPU block order, generated on demand: a scattered 512K-token
/// endpoint has hundreds of thousands of segments.
pub(crate) fn index_segments<'a, D: Dma>(
    runs: &'a [IndexRun],
    layers: &'a [D::Ptr],
    width: usize,
) -> impl Iterator<Item = Segment<D::Ptr>> + Clone + 'a {
    layers.iter().enumerate().flat_map(move |(layer, gpu)| {
        runs.iter().map(move |r| Segment {
            gpu: D::offset(*gpu, r.block * width),
            slab: r.slab,
            off: (layer * r.capacity + r.page) * width,
            bytes: r.len * width,
            index: true,
        })
    })
}

#[derive(Clone, Copy)]
struct Piece<P> {
    seg: Segment<P>,
    stage: usize,
}

/// DMA and host copies walk the same segments independently. A cursor holds at most one
/// pending segment, possibly the rest of one split at a half boundary.
#[derive(Clone)]
struct Cursor<I, P> {
    segments: I,
    pending: Option<Segment<P>>,
}

impl<I: Iterator<Item = Segment<P>>, P: Copy> Cursor<I, P> {
    fn has_next(&mut self) -> bool {
        if self.pending.is_none() {
            self.pending = self.segments.find(|seg| seg.bytes != 0);
        }
        self.pending.is_some()
    }

    fn pieces<D: Dma<Ptr = P>>(&mut self, half: usize) -> impl Iterator<Item = Piece<P>> + '_ {
        let mut used = 0;
        std::iter::from_fn(move || {
            if used == half || !self.has_next() {
                return None;
            }
            let seg = self.pending.take()?;
            let bytes = seg.bytes.min(half - used);
            if bytes < seg.bytes {
                self.pending = Some(Segment {
                    gpu: D::offset(seg.gpu, bytes),
                    off: seg.off + bytes,
                    bytes: seg.bytes - bytes,
                    ..seg
                });
            }
            let piece = Piece {
                seg: Segment { bytes, ..seg },
                stage: used,
            };
            used += bytes;
            Some(piece)
        })
    }
}

/// One direction's stream. Tests replace it with a CPU model.
pub trait Dma: Send + 'static {
    /// Opaque device range base. Only the adapter knows how to advance it.
    type Ptr: Copy + Eq + Send + Sync + 'static;
    fn offset(ptr: Self::Ptr, bytes: usize) -> Self::Ptr;

    type Ready: Send + 'static;

    fn report(_result: &super::HostKvSnapshotResult, _states: usize, _pages: usize) {}

    /// Held from the first copy of a saved chunk until the stream is empty again.
    fn turn(&self) -> Option<Arc<Mutex<()>>> {
        None
    }

    /// Wait on this thread for the batch's dependency. A stream that waits instead could
    /// hold back unrelated streams that share its hardware queue.
    fn after(&mut self, ready: &Self::Ready) -> Result<()>;
    fn d2h(&mut self, stage: usize, gpu: Self::Ptr, bytes: usize) -> Result<()>;
    fn h2d(&mut self, gpu: Self::Ptr, stage: usize, bytes: usize) -> Result<()>;
    /// Wait for every issued copy. `staging` is the host view of the staging area.
    fn sync(&mut self, staging: &mut [u8]) -> Result<()>;
}

pub(crate) struct Pipe<'a, D: Dma> {
    pub mapped: Option<(
        crate::prefix::StateSegment,
        &'a dyn super::SnapshotSource<D::Ptr>,
    )>,
    pub dma: &'a mut D,
    pub staging: &'a mut [u8],
    pub slabs: &'a SlabSet,
    pub saving: bool,
    pub cancelled: &'a AtomicBool,
    pub timing: &'a mut HostKvSnapshotTiming,
    pub bytes: u64,
}

pub(crate) fn us(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

impl<D: Dma> Pipe<'_, D> {
    fn half(&self) -> usize {
        self.staging.len() / 2
    }

    fn drain_then(&mut self, err: CopyError) -> Stop {
        match self.dma.sync(self.staging) {
            Ok(()) => {
                self.timing.dma_bytes = self.bytes;
                Stop::Drained(err)
            }
            Err(sync) => Stop::Fatal(
                format!("Host KV copy failed and its stream could not drain: {err:#}: {sync:#}")
                    .into(),
            ),
        }
    }

    fn issue(&mut self, chunk: impl Iterator<Item = Piece<D::Ptr>>, i: usize) -> Result<(), Stop> {
        let base = (i % 2) * self.half();
        let start = Instant::now();
        let mut pieces = chunk.peekable();
        while let Some(mut p) = pieces.next() {
            // The dummy block at the end of each layer keeps two layers from touching.
            while p.seg.index
                && let Some(next) = pieces
                    .next_if(|n| n.seg.index && n.seg.gpu == D::offset(p.seg.gpu, p.seg.bytes))
            {
                p.seg.bytes += next.seg.bytes;
            }
            let stage = base + p.stage;
            let issued = if self.saving {
                self.dma.d2h(stage, p.seg.gpu, p.seg.bytes)
            } else {
                self.dma.h2d(p.seg.gpu, stage, p.seg.bytes)
            };
            if let Err(err) = issued {
                return Err(self.drain_then(err));
            }
            self.timing.copies += 1;
            self.bytes += p.seg.bytes as u64;
        }
        self.timing.enqueue_us += us(start);
        Ok(())
    }

    fn wait(&mut self) -> Result<(), Stop> {
        let start = Instant::now();
        self.dma.sync(self.staging).map_err(|e| {
            Stop::Fatal(format!("Host KV copy stream could not drain: {e:#}").into())
        })?;
        self.timing.copy_wait_us += us(start);
        self.timing.dma_bytes = self.bytes;
        self.timing.chunks += 1;
        Ok(())
    }

    fn host_copy(
        &mut self,
        chunk: impl Iterator<Item = Piece<D::Ptr>>,
        i: usize,
    ) -> Result<(), Stop> {
        let base = (i % 2) * self.half();
        let start = Instant::now();
        for p in chunk {
            let stage = base + p.stage..base + p.stage + p.seg.bytes;
            if let Err(err) = self.copy_piece(p.seg, stage) {
                return Err(self.drain_then(err));
            }
        }
        self.timing.host_copy_us += us(start);
        Ok(())
    }

    fn copy_piece(&mut self, seg: Segment<D::Ptr>, stage: std::ops::Range<usize>) -> Result<()> {
        if !seg.index
            && let Some((segment, source)) = self.mapped
        {
            let buf = &mut self.staging[stage];
            return segment.visit(source, seg.off, seg.bytes, |part, ram| {
                if self.saving {
                    ram.copy_from_slice(&buf[part]);
                } else {
                    buf[part].copy_from_slice(ram);
                }
            });
        }
        let host = seg.off..seg.off + seg.bytes;
        let slab = self.slabs.get(seg.slab)?;
        let short = "Host KV copy exceeds its slab";
        if self.saving {
            let mut ram = slab.write();
            ram.get_mut(host)
                .ok_or(short)?
                .copy_from_slice(&self.staging[stage]);
        } else {
            self.staging[stage].copy_from_slice(slab.read().get(host).ok_or(short)?);
        }
        Ok(())
    }

    /// The stream is idle here, so the remaining chunks can simply be dropped.
    fn stop_if_cancelled(&self) -> Result<(), Stop> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Stop::Cancelled);
        }
        Ok(())
    }

    /// Returns the bytes copied, with every copy finished.
    pub fn run(
        mut self,
        segments: impl Iterator<Item = Segment<D::Ptr>> + Clone,
    ) -> Result<u64, Stop> {
        let half = self.half();
        let mut dma = Cursor {
            segments,
            pending: None,
        };
        let mut cpu = dma.clone();
        let mut i = 0;
        if self.saving
            && let Some(turn) = self.dma.turn()
        {
            // No host copy under the lock: the other ranks use the bus meanwhile. An engine
            // saves one batch at a time, so a rank waits at most for the rest of that batch.
            while dma.has_next() {
                let held = turn.lock().unwrap_or_else(PoisonError::into_inner);
                self.stop_if_cancelled()?;
                self.issue(dma.pieces::<D>(half), 0)?;
                self.wait()?;
                drop(held);
                self.stop_if_cancelled()?;
                self.host_copy(cpu.pieces::<D>(half), 0)?;
            }
        } else if self.saving {
            // The DMA of chunk i + 1 overlaps the host copy of chunk i.
            if dma.has_next() {
                self.issue(dma.pieces::<D>(half), 0)?;
            }
            while cpu.has_next() {
                self.wait()?;
                self.stop_if_cancelled()?;
                if dma.has_next() {
                    self.issue(dma.pieces::<D>(half), i + 1)?;
                }
                self.host_copy(cpu.pieces::<D>(half), i)?;
                i += 1;
            }
        } else {
            // The host copy of chunk i + 1 overlaps the DMA of chunk i.
            if cpu.has_next() {
                self.host_copy(cpu.pieces::<D>(half), 0)?;
                self.stop_if_cancelled()?;
            }
            while dma.has_next() {
                self.issue(dma.pieces::<D>(half), i)?;
                if cpu.has_next() {
                    self.host_copy(cpu.pieces::<D>(half), i + 1)?;
                }
                self.wait()?;
                self.stop_if_cancelled()?;
                i += 1;
            }
        }
        Ok(self.bytes)
    }
}

#[cfg(test)]
#[path = "pipe_tests.rs"]
mod tests;

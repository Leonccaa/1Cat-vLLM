// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! CUDA stream behind each copy direction.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use onecat_ops::{DeviceMutPtr, Event, OnecatStream, PinnedBuf, Session, Stream, mem};

use super::{
    HostKvSnapshotBatch, HostKvSnapshotConfig, HostKvSnapshotOutcome, HostKvSnapshotReply,
    HostKvSnapshotResult, HostKvSnapshotTiming, SnapshotSource,
};
use onecat_hostkv::snapshot::{CopyResult, Dma, SnapshotIo};

pub(crate) type DeviceSnapshotIo = SnapshotIo<StreamDma>;

pub(crate) struct StreamDma {
    stream: Stream,
    staging: DeviceMutPtr,
    turn: Option<Arc<Mutex<()>>>,
}

impl Dma for StreamDma {
    type Ready = Event;
    type Ptr = DeviceMutPtr;

    fn offset(ptr: DeviceMutPtr, bytes: usize) -> DeviceMutPtr {
        ptr.byte_add(bytes)
    }

    fn report(result: &HostKvSnapshotResult, states: usize, pages: usize) {
        tracing::debug!(
            batch = result.batch_id,
            direction = ?result.direction,
            states,
            pages,
            timing = ?result.timing,
            outcome = ?result.outcome,
            "hostkv_snapshot"
        );
    }

    fn turn(&self) -> Option<Arc<Mutex<()>>> {
        self.turn.clone()
    }

    fn after(&mut self, ready: &Event) -> CopyResult<()> {
        Ok(ready.sync()?)
    }

    fn d2h(&mut self, stage: usize, gpu: DeviceMutPtr, bytes: usize) -> CopyResult<()> {
        let to = self.staging.byte_add(stage);
        Ok(mem::memcpy_d2h_ptr_async(
            to,
            gpu.as_const(),
            bytes,
            self.stream.raw(),
        )?)
    }

    fn h2d(&mut self, gpu: DeviceMutPtr, stage: usize, bytes: usize) -> CopyResult<()> {
        let from = self.staging.byte_add(stage).as_const();
        Ok(mem::memcpy_h2d_ptr_async(
            gpu,
            from,
            bytes,
            self.stream.raw(),
        )?)
    }

    fn sync(&mut self, _staging: &mut [u8]) -> CopyResult<()> {
        Ok(self.stream.sync()?)
    }
}

impl Drop for StreamDma {
    fn drop(&mut self) {
        // An unwinding copy thread frees the staging area right after this.
        if let Err(err) = self.stream.sync() {
            tracing::error!("Host KV copy stream could not drain: {err:#}");
        }
    }
}

/// Pins both staging areas, so later batches never page-lock memory.
pub(crate) fn on_device(
    sess: &Session,
    source: Arc<dyn SnapshotSource<DeviceMutPtr>>,
    cfg: HostKvSnapshotConfig,
) -> Result<DeviceSnapshotIo> {
    let lane = |turn| -> Result<_> {
        let staging = PinnedBuf::<u8>::zeroed(cfg.staging_bytes_per_direction)?;
        let dma = StreamDma {
            stream: Stream::new(sess, false)?,
            staging: staging.as_device_mut_ptr(),
            turn,
        };
        Ok((dma, staging))
    };
    SnapshotIo::new(
        source,
        cfg.payload_cap_bytes,
        lane(cfg.save_turn)?,
        lane(None)?,
    )
    .map_err(anyhow::Error::from_boxed)
}

/// Record the dependency on `ready` and queue the batch. `io` is `None` when the rank
/// has no running store, for example after sleep.
pub(crate) fn submit_after(
    io: Option<&DeviceSnapshotIo>,
    sess: &Session,
    batch: HostKvSnapshotBatch,
    ready: OnecatStream,
    reply: HostKvSnapshotReply,
) {
    let Some(io) = io else {
        return reply(HostKvSnapshotResult {
            batch_id: batch.batch_id,
            direction: batch.direction,
            outcome: HostKvSnapshotOutcome::NotAccepted("Host KV snapshots are stopped".into()),
            timing: HostKvSnapshotTiming::default(),
        });
    };
    io.submit(
        batch,
        || {
            let event = Event::new(sess, false)?;
            event.record(ready)?;
            Ok(event)
        },
        reply,
    );
}

#[cfg(test)]
#[path = "hostkv_snapshot_device_tests.rs"]
mod tests;

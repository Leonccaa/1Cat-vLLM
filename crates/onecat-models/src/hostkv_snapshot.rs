// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rank-local device adapter for Host KV snapshot transfers.

#[path = "hostkv_snapshot_device.rs"]
mod device;

use anyhow::Result;
use onecat_ops::{DeviceMutPtr, OnecatStream, Session};

pub(crate) use device::{DeviceSnapshotIo, on_device, submit_after};
pub(crate) use onecat_hostkv::snapshot::SnapshotSource;
pub use onecat_hostkv::snapshot::{
    HOSTKV_SNAPSHOT_PACK_BYTES, HostKvSnapshotBatch, HostKvSnapshotConfig, HostKvSnapshotDirection,
    HostKvSnapshotLayout, HostKvSnapshotOutcome, HostKvSnapshotReply, HostKvSnapshotResult,
    HostKvSnapshotTiming,
};
pub(crate) type StatePiece = onecat_hostkv::snapshot::StatePiece<DeviceMutPtr>;

/// Rank-local prefix storage. Everything except `start` and `stop` returns without
/// waiting for a copy, an allocation or the record store.
pub trait HostKvSnapshotRunner {
    fn layout(&self) -> Result<HostKvSnapshotLayout>;

    fn start(&mut self, sess: &Session, cfg: HostKvSnapshotConfig) -> Result<()>;

    /// `ready` carries the last write to a save's sources, or the last use of a restore's
    /// targets, already enqueued. Both stay owned by the caller until `reply` runs.
    fn submit(
        &mut self,
        sess: &Session,
        batch: HostKvSnapshotBatch,
        ready: OnecatStream,
        reply: HostKvSnapshotReply,
    );

    /// Stop a whole batch at the next safe point. It still replies.
    fn cancel(&self, batch_id: u64);

    /// Drop records that no unanswered batch reads or writes. The save thread returns
    /// their pages in submission order, before any later save. IDs this rank never kept
    /// are ignored.
    fn remove(&self, ids: &[u64]);

    /// Finish accepted batches, then release every record and thread. Blocks, so only
    /// for sleep and shutdown.
    fn stop(&mut self) -> Result<()>;
}

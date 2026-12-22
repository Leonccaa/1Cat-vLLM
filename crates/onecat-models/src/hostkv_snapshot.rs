// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Rank-local save and restore of Host KV prefix endpoints.
//!
//! KV pages stay where the host history keeps them. This module moves what an endpoint
//! needs beside them: index pages and recurrent checkpoints. Each direction owns a
//! thread, a stream and a staging area, so neither waits for the other and the forward
//! thread never waits for a copy.

#[path = "hostkv_snapshot_device.rs"]
mod device;
#[path = "hostkv_snapshot_exec.rs"]
mod exec;
#[path = "hostkv_snapshot_pipe.rs"]
mod pipe;
#[path = "hostkv_snapshot_store.rs"]
mod store;

use std::sync::{Arc, Mutex};

use anyhow::Result;
use onecat_ops::{DeviceMutPtr, OnecatStream, Session};

pub(crate) use device::DeviceSnapshotIo;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostKvSnapshotDirection {
    /// GPU to RAM. Creates the listed RAM records.
    Save,
    /// RAM to GPU. Reads the listed RAM records.
    Restore,
}

/// One rank's part of a transfer. The caller assigns batch and record IDs and never
/// reuses them while the runner lives. States and index pages share one ID namespace.
#[derive(Clone, Debug)]
pub struct HostKvSnapshotBatch {
    pub batch_id: u64,
    pub direction: HostKvSnapshotDirection,
    /// `(native prefix snapshot slot, RAM record)`.
    pub states: Vec<(i32, u64)>,
    /// `(global native block, RAM record)`. Every rank stores its index share of every
    /// block, whichever DCP rank owns the block's KV.
    pub indices: Vec<(i32, u64)>,
    /// Draft context blocks of each state in turn, `draft_window_pages` apiece, oldest
    /// first. `-1` marks a place without a copy: left of a short endpoint, or a restore
    /// target whose draft context is already valid. A save stores zeros there.
    pub draft_blocks: Vec<i32>,
}

/// Exact payload sizes on this rank, before slab rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostKvSnapshotLayout {
    /// Includes a full draft window.
    pub state_bytes: usize,
    /// Native blocks holding the draft context in front of an endpoint. Zero without a
    /// drafter, or when its context is a ring inside the snapshot slot.
    pub draft_window_pages: usize,
    pub index_layers: usize,
    pub index_block_bytes_per_layer: usize,
    pub index_page_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct HostKvSnapshotConfig {
    /// Pinned staging of each direction, used as two halves.
    pub staging_bytes_per_direction: usize,
    /// Retained pageable payload, including holes and padding.
    pub payload_cap_bytes: usize,
    /// Shared by the ranks of one engine that copy saves to the host one at a time.
    pub save_turn: Option<Arc<Mutex<()>>>,
}

/// Upper bound of pageable RAM above `payload_cap_bytes` while records are repacked.
pub const HOSTKV_SNAPSHOT_PACK_BYTES: usize = store::PACK_BYTES;

/// Final result of a batch on this rank. The caller publishes or adopts only after every
/// rank completed.
#[derive(Debug)]
pub enum HostKvSnapshotOutcome {
    /// Save: every byte is in pageable RAM. Restore: every GPU write has finished and the
    /// host-side state is in place, so any stream may read the targets. `bytes` counts
    /// what crossed the bus, without host-side state and places that hold no data.
    Completed { bytes: u64 },
    /// No copy was issued.
    NotAccepted(String),
    /// Issued copies have finished. Records of a cancelled save are gone.
    Cancelled,
    /// A device or execution error, not a cache miss.
    Failed(anyhow::Error),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostKvSnapshotTiming {
    pub queued_us: u64,
    pub alloc_us: u64,
    /// Wait for the work the batch depends on, before its first copy.
    pub ready_wait_us: u64,
    /// Waits for its own copies.
    pub copy_wait_us: u64,
    pub host_copy_us: u64,
    pub enqueue_us: u64,
    /// Bytes confirmed by a successful DMA drain, including partial work on
    /// cancelled batches. Do not add these to the completed outcome's bytes.
    pub dma_bytes: u64,
    pub copies: usize,
    pub chunks: usize,
}

#[derive(Debug)]
pub struct HostKvSnapshotResult {
    pub batch_id: u64,
    pub direction: HostKvSnapshotDirection,
    pub outcome: HostKvSnapshotOutcome,
    pub timing: HostKvSnapshotTiming,
}

/// Runs once per submitted batch, normally on a copy thread. It should only pass the
/// result on and wake the coordinator.
pub type HostKvSnapshotReply = Box<dyn FnOnce(HostKvSnapshotResult) + Send>;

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

/// One stretch of a state payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StatePiece {
    /// `None` keeps the place of data this endpoint does not have.
    pub gpu: Option<DeviceMutPtr>,
    pub bytes: usize,
}

/// GPU ranges and host-side state of a model's checkpoints.
pub(crate) trait SnapshotSource: Send + Sync + 'static {
    fn layout(&self) -> HostKvSnapshotLayout;

    /// Index buffer of each layer, and the number of blocks they can address.
    fn index(&self) -> (&[DeviceMutPtr], usize);

    /// GPU parts of a prefix snapshot slot and its draft window, in payload order. Called
    /// on the thread that owns the slot mapping.
    fn state_parts(&self, slot: i32, draft_blocks: &[i32]) -> Result<Vec<StatePiece>>;

    /// Host-side state of the slot, stored after the GPU parts.
    fn host_state(&self, slot: i32) -> Vec<u8>;

    fn set_host_state(&self, slot: i32, state: &[u8]) -> Result<()>;
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Contract between a model's KV call sites and the high-capacity host KV.
//!
//! Per KV layer the model calls `prepare_write`, runs the native KV and index
//! writers, calls `after_write`, selects pages, calls `resolve_read` and then
//! attends. `end_segment` closes every captured or eager segment. A prefill may
//! split one layer into a write-only and a read-only segment.
//!
//! All calls enqueue work on `stream` and may run inside graph capture: returned
//! addresses must stay fixed for a given graph key, only device tables change.

use anyhow::{Result, bail};
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream};

use crate::blocks::KvLayerStorage;

/// A native block update. Generation zero releases its page. With a live
/// generation a nonnegative page binds owner-local RAM and a negative one
/// shortens the Main tail to -page rows without changing its binding.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostKvBinding {
    pub block: i32,
    pub page: i32,
    pub generation: u64,
}

/// KV layer of the target model or of its native MTP head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostKvLayer {
    Main(usize),
    Mtp(usize),
}

/// Base addresses handed to the native writers and attention kernels.
/// Scales are null for unscaled codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBases {
    pub k: DeviceMutPtr,
    pub v: DeviceMutPtr,
    pub k_scales: DeviceMutPtr,
    pub v_scales: DeviceMutPtr,
}

impl KvBases {
    pub(crate) fn from_layer(kv: &KvLayerStorage) -> Self {
        Self {
            k: DeviceMutPtr::from_buf(&kv.k_cache),
            v: DeviceMutPtr::from_buf(&kv.v_cache),
            k_scales: DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref()),
            v_scales: DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref()),
        }
    }
}

/// Rows about to be written. `logical_slots` are native virtual token slots.
#[derive(Debug, Clone, Copy)]
pub struct KvWriteRequest {
    /// This chunk may leave a partial page for another execution path.
    pub prefill: bool,
    /// A later draft step on the same layer in this speculative round.
    pub more_draft: bool,
    pub layer: HostKvLayer,
    pub logical_slots: DevicePtr,
    pub num_tokens: i32,
}

/// `slots`: one physical `i32` token slot per row, -1 for rows of a DCP peer.
#[derive(Debug, Clone, Copy)]
pub struct KvWriteView {
    pub bases: KvBases,
    pub slots: DevicePtr,
}

/// One attention call after page selection.
///
/// A query row with `n = ceil(min(position + 1, seq_len) / block_size)` visible
/// pages reads pages `0..n` if `topk_pages` is null or `n <= topk_num_pages`,
/// and otherwise the non-negative entries of its `topk_pages` row. Selection
/// skips short sequences and leaves their rows stale, so `n` comes first.
#[derive(Debug, Clone, Copy)]
pub struct KvReadRequest {
    pub layer: HostKvLayer,
    /// Native virtual blocks, `[num_seqs, max_blocks_per_seq]`.
    pub block_table: DevicePtr,
    /// `[num_tokens, topk_num_pages]`, or null for dense attention.
    pub topk_pages: DevicePtr,
    pub topk_num_pages: i32,
    pub seq_lens: DevicePtr,
    pub query_start: DevicePtr,
    pub query_positions: DevicePtr,
    pub token_to_seq: DevicePtr,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub max_blocks_per_seq: i32,
    /// Scratch the producer may overwrite until it returns.
    pub workspace: DeviceMutPtr,
    pub workspace_bytes: usize,
}

/// `block_table` has the shape of the request's table. Its entries are encoded
/// by `HostKvPoolLayout::read_entry` for the read set above. DCP peer pages in
/// that set are -1. Entries outside it are scratch and may belong to an older call.
#[derive(Debug, Clone, Copy)]
pub struct KvReadView {
    pub bases: KvBases,
    pub block_table: DevicePtr,
}

/// Producer of physical KV views for one execution path.
pub trait HostKvViews: Send {
    /// Called at a dispatch boundary, before captured work can use the new block IDs.
    fn sync_bindings(&mut self, updates: &[HostKvBinding], stream: OnecatStream) -> Result<()>;

    /// Transfers only the extra slots. All previous users have stopped.
    fn lend(&mut self, lending: bool, stream: OnecatStream) -> Result<()>;

    fn prepare_write(&self, req: &KvWriteRequest, stream: OnecatStream) -> Result<KvWriteView>;

    /// The rows of `req` are written on `stream`.
    fn after_write(&self, req: &KvWriteRequest, stream: OnecatStream) -> Result<()>;

    /// Must fail rather than drop pages if the read set does not fit.
    fn resolve_read(&self, req: &KvReadRequest, stream: OnecatStream) -> Result<KvReadView>;

    /// Joins outstanding work into `stream`. Also called when a step is
    /// cancelled between layers.
    fn end_segment(&self, stream: OnecatStream) -> Result<()>;
}

/// Views of one path. `'static` because they own their part of the pool.
type Views<'a> = Option<&'a mut (dyn HostKvViews + 'static)>;

/// Bindings of another KV backend must not get lost silently.
pub(crate) fn sync_bindings(
    views: Views<'_>,
    updates: &[HostKvBinding],
    stream: OnecatStream,
) -> Result<()> {
    match views {
        Some(views) => views.sync_bindings(updates, stream),
        None if updates.is_empty() => Ok(()),
        None => bail!(
            "{} host KV bindings for a runner on native KV",
            updates.len()
        ),
    }
}

pub(crate) fn lend(views: Views<'_>, lending: bool, stream: OnecatStream) -> Result<()> {
    match views {
        Some(views) => views.lend(lending, stream),
        None if !lending => Ok(()),
        None => bail!("a runner on native KV has no host KV slots to lend"),
    }
}

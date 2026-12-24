// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Device side of the high-capacity host KV on one rank.
//!
//! [`HostKvDevice`] owns the hot pool, the mapped RAM history and the tables
//! of both execution paths. [`HostKvContext`] is one path's producer of KV
//! views. Its write-backs run on a stream of their own and are joined into the
//! caller's stream by `end_segment`, or earlier where memory is reused.
//!
//! CPU waits are limited to setup, lending and reading counters at idle.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatHostKvBinding, OnecatHostKvLayerDesc,
    OnecatHostKvReadDesc, OnecatHostKvWriteDesc, OnecatStream, PinnedBuf, Session, Stream,
    attention, mem,
};

use crate::blocks::KvLayerStorage;
use crate::{
    HostKvBinding, HostKvLayer, HostKvPath, HostKvPoolLayout, HostKvPoolShape, HostKvViews,
    KvBases, KvReadRequest, KvReadView, KvWriteRequest, KvWriteView,
};

#[cfg(test)]
#[path = "hostkv_active_tests.rs"]
mod tests;

/// The kernels address pages of this many rows.
const PAGE_ROWS: usize = 16;
/// Pages one query row may read, its own tail included. The planner's decode
/// slots are `rows x MAX_ROW_PAGES`.
const MAX_ROW_PAGES: usize = 129;
/// Bindings uploaded per kernel call.
const BIND_BATCH: usize = 4096;

const BINDING_BYTES: usize = size_of::<OnecatHostKvBinding>();
const TAG_BYTES: usize = 16;
const STATE_BYTES: usize = 8 * 4;
const STAT_WORDS: usize = 12;
const STAT_BYTES: usize = STAT_WORDS * size_of::<u64>();

// Mirrors ONECAT_HOSTKV_WRITE_*.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum Writeback {
    Full = 0,
    Handoff = 1,
    Retain = 2,
    Continue = 3,
}

/// Validated geometry. Every allocation size and descriptor field follows
/// from it, so planning arithmetic can be checked without a device.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    layout: HostKvPoolLayout,
    blocks: usize,
    local_blocks: usize,
    host_pages: usize,
    max_seqs: usize,
}

impl Geometry {
    fn new(
        shape: HostKvPoolShape,
        blocks: usize,
        host_pages: usize,
        max_seqs: usize,
    ) -> Result<Self> {
        let layout = HostKvPoolLayout::new(shape)?;
        ensure!(
            shape.page_tokens == PAGE_ROWS,
            "host KV: kernels need pages of {PAGE_ROWS} tokens, got {}",
            shape.page_tokens
        );
        ensure!(
            blocks > 0 && host_pages > 0 && max_seqs > 0,
            "host KV: blocks {blocks}, host pages {host_pages} and sequences {max_seqs} \
             must be positive"
        );
        // The padding block follows the last active one.
        ensure!(
            blocks < i32::MAX as usize / PAGE_ROWS && host_pages <= i32::MAX as usize,
            "host KV: {blocks} blocks or {host_pages} host pages exceed 32-bit numbers"
        );
        let geometry = Self {
            layout,
            blocks,
            local_blocks: blocks.div_ceil(shape.dcp_size),
            host_pages,
            max_seqs,
        };
        ensure!(
            geometry.host_page_bytes().checked_mul(host_pages).is_some(),
            "host KV: RAM of {host_pages} pages overflows"
        );
        Ok(geometry)
    }

    fn shape(&self) -> &HostKvPoolShape {
        self.layout.shape()
    }

    fn layers(&self) -> usize {
        self.shape().main_layers + self.shape().mtp_layers
    }

    fn layer(&self, layer: HostKvLayer) -> Result<usize> {
        let s = self.shape();
        let (index, first, count) = match layer {
            HostKvLayer::Main(i) => (i, 0, s.main_layers),
            HostKvLayer::Mtp(i) => (i, s.main_layers, s.mtp_layers),
        };
        ensure!(index < count, "host KV: {layer:?} out of {count} layers");
        Ok(first + index)
    }

    fn is_mtp(&self, layer: usize) -> bool {
        layer >= self.shape().main_layers
    }

    fn write_rows(&self, path: HostKvPath) -> usize {
        match path {
            HostKvPath::Main => self.shape().main_write_rows,
            HostKvPath::Lane => self.shape().lane_write_rows,
        }
    }

    /// Whether a batch reading up to `pages` pages may exceed the hot slots
    /// Main always keeps, and so may use the window and staging that all
    /// layers of a path share. Every Lane chunk may.
    fn spills(&self, path: HostKvPath, pages: usize) -> bool {
        path == HostKvPath::Lane || pages > self.shape().decode_slots
    }

    fn writeback(&self, prefill: bool, spills: bool, more_draft: bool) -> Writeback {
        if spills || (prefill && self.shape().lane_write_rows != 0) {
            // Even a short mixed prefill may hand its last page to the Lane.
            Writeback::Handoff
        } else if prefill {
            Writeback::Full
        } else if more_draft {
            Writeback::Continue
        } else {
            // Only prompt checkpoints are published. Decode is private to
            // Main and a speculative page can become partial again on rollback.
            Writeback::Retain
        }
    }

    /// One RAM page: K, V, K scales and V scales in turn.
    fn host_page_bytes(&self) -> usize {
        2 * (self.shape().page_data_bytes + self.shape().page_scale_bytes)
    }

    /// Every layer has one untagged padding page, so tags skip `layer` pages.
    fn tag_offset(&self, layer: usize) -> usize {
        (self.layout.layer_base(layer) - layer) * TAG_BYTES
    }

    fn tag_bytes(&self) -> usize {
        (self.layout.window(HostKvPath::Main).start - self.layers()) * TAG_BYTES
    }

    fn scratch_bytes(&self, path: HostKvPath) -> usize {
        (2 * self.local_blocks + self.layout.window(path).len()) * 4
    }

    /// Native tables have one column more than a full-length sequence needs.
    fn read_table_entries(&self) -> usize {
        self.max_seqs * (self.shape().context_pages + 1)
    }

    fn physical_slot_bytes(&self, path: HostKvPath) -> usize {
        self.layers() * self.write_rows(path) * 4
    }

    /// Checks `updates` and keeps this rank's, the last one per block, by
    /// block. The upload kernel does not order duplicates.
    fn local_bindings(&self, updates: &[HostKvBinding]) -> Result<Vec<OnecatHostKvBinding>> {
        let s = self.shape();
        let mut last = BTreeMap::new();
        for u in updates {
            let block = usize::try_from(u.block).unwrap_or(usize::MAX);
            ensure!(
                block < self.blocks,
                "host KV: binding of block {} out of {}",
                u.block,
                self.blocks
            );
            if block % s.dcp_size != s.dcp_rank {
                continue;
            }
            // Generation 0 unbinds; its page is never read.
            let page = usize::try_from(u.page).unwrap_or(usize::MAX);
            ensure!(
                u.generation == 0 || page < self.host_pages || (-15..0).contains(&u.page),
                "host KV: block {} bound to RAM page {} out of {}",
                u.block,
                u.page,
                self.host_pages
            );
            last.insert(
                u.block,
                OnecatHostKvBinding {
                    block: u.block,
                    page: u.page,
                    generation: u.generation,
                },
            );
        }
        Ok(last.into_values().collect())
    }
}

/// Tables of one path. They live in the pool because Main drains the Lane's
/// slots when it takes them back.
struct PathTables {
    bindings: DeviceBuffer,
    page_maps: DeviceBuffer,
    states: DeviceBuffer,
    stats: DeviceBuffer,
    scratch: DeviceBuffer,
    in_use: AtomicBool,
}

impl PathTables {
    /// Zeroes match no tag and bind no block: generations start at 1.
    fn alloc(
        sess: &Session,
        geometry: &Geometry,
        path: HostKvPath,
        stream: OnecatStream,
    ) -> Result<Self> {
        let (local, layers) = (geometry.local_blocks, geometry.layers());
        Ok(Self {
            bindings: sess.alloc_zeroed(local * BINDING_BYTES, stream)?,
            page_maps: sess.alloc_zeroed(layers * local * 4, stream)?,
            states: sess.alloc_zeroed(layers * STATE_BYTES, stream)?,
            stats: sess.alloc_zeroed(layers * STAT_BYTES, stream)?,
            scratch: sess.alloc_zeroed(geometry.scratch_bytes(path), stream)?,
            in_use: AtomicBool::new(false),
        })
    }
}

struct Pool {
    geometry: Geometry,
    kv: KvLayerStorage,
    tags: DeviceBuffer,
    /// Slots Main holds of a main layer, then of an MTP layer. The second
    /// never changes: MTP slots are not lent.
    boundary: DeviceBuffer,
    main: PathTables,
    lane: Option<PathTables>,
    lent: AtomicBool,
    ram: Vec<PinnedBuf<u8>>,
}

impl Pool {
    fn tables(&self, path: HostKvPath) -> Result<&PathTables> {
        match path {
            HostKvPath::Main => Ok(&self.main),
            HostKvPath::Lane => self.lane.as_ref().context("host KV pool has no Lane"),
        }
    }

    fn descriptor(&self, path: HostKvPath, layer: usize) -> Result<OnecatHostKvLayerDesc> {
        let g = &self.geometry;
        let (s, l, t) = (g.shape(), &g.layout, self.tables(path)?);
        let bases = KvBases::from_layer(&self.kv);
        let window = l.window(path);
        let boundary = usize::from(g.is_mtp(layer)) * 4;
        let map = layer * g.local_blocks * 4;
        Ok(OnecatHostKvLayerDesc {
            k: bases.k.as_mut_ptr(),
            v: bases.v.as_mut_ptr(),
            k_scale: bases.k_scales.as_mut_ptr(),
            v_scale: bases.v_scales.as_mut_ptr(),
            ram: self.ram[layer].as_device_mut_ptr().as_mut_ptr(),
            bindings: DevicePtr::from_buf(&t.bindings).as_typed_ptr(),
            tags: DeviceMutPtr::from_buf_offset(&self.tags, g.tag_offset(layer)).as_mut_ptr(),
            page_map: DeviceMutPtr::from_buf_offset(&t.page_maps, map).as_typed_mut_ptr(),
            state: DeviceMutPtr::from_buf_offset(&t.states, layer * STATE_BYTES).as_typed_mut_ptr(),
            stats: DeviceMutPtr::from_buf_offset(&t.stats, layer * STAT_BYTES).as_typed_mut_ptr(),
            boundary: DevicePtr::from_buf_offset(&self.boundary, boundary).as_typed_ptr(),
            scratch: DeviceMutPtr::from_buf(&t.scratch).as_typed_mut_ptr(),
            data_bytes: s.page_data_bytes as i32,
            scale_bytes: s.page_scale_bytes as i32,
            blocks: g.blocks as i32,
            local_blocks: g.local_blocks as i32,
            host_pages: g.host_pages as i32,
            dcp_size: s.dcp_size as i32,
            dcp_rank: s.dcp_rank as i32,
            lane: i32::from(path == HostKvPath::Lane),
            hot_base: l.layer_base(layer) as i32,
            hot_count: l.layer_slots(layer) as i32,
            window_base: window.start as i32,
            window_count: window.len() as i32,
            staging_base: l.staging(path).start as i32,
            dummy: l.dummy(path, layer, false) as i32,
        })
    }
}

/// Host KV storage of one rank. Contexts keep it alive.
///
/// Drain every stream that used a context before dropping the last of them:
/// kernels access the RAM history directly.
pub struct HostKvDevice {
    pool: Arc<Pool>,
}

/// Payload bytes include scales. A call covers one layer on one execution path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostKvTraffic {
    pub page_in_bytes: u64,
    pub write_back_bytes: u64,
    pub window_peak_pages: u64,
    pub read_calls: u64,
    pub full_hit_calls: u64,
}

impl HostKvTraffic {
    pub fn merge(&mut self, other: Self) {
        self.page_in_bytes += other.page_in_bytes;
        self.write_back_bytes += other.write_back_bytes;
        self.window_peak_pages = self.window_peak_pages.max(other.window_peak_pages);
        self.read_calls += other.read_calls;
        self.full_hit_calls += other.full_hit_calls;
    }

    // Counter positions in kernels/attention/hostkv.cu.
    fn from_layer(c: &[u64]) -> Self {
        Self {
            page_in_bytes: c[2],
            write_back_bytes: c[3],
            window_peak_pages: c[7],
            read_calls: c[8],
            full_hit_calls: c[9],
        }
    }
}

impl HostKvDevice {
    /// The scheduler holds these pages out of all KV bindings until the
    /// last copy replies. Only borrow that subrange, never the live prefix.
    pub(crate) fn mapped_range(
        &self,
        layer: usize,
        range: std::ops::Range<usize>,
        visit: &mut dyn FnMut(&mut [u8]),
    ) -> Result<()> {
        let ram = self.pool.ram.get(layer).context("invalid Host KV layer")?;
        ensure!(range.end <= ram.len(), "Host KV mapped state exceeds layer");
        ram.as_host_mut_ptr()
            .byte_add(range.start)
            .with_mut_slice(range.len(), visit);
        Ok(())
    }

    /// Discard any warm-up work before serving the first request.
    pub fn reset_traffic(&self, stream: OnecatStream) -> Result<()> {
        for t in std::iter::once(&self.pool.main).chain(&self.pool.lane) {
            t.stats.memset(0, stream)?;
        }
        mem::stream_sync(stream)
    }

    /// Called on the owning worker with both paths idle, never by a status request.
    pub fn traffic(&self, rank: usize, stream: OnecatStream) -> Result<HostKvTraffic> {
        let mut result = HostKvTraffic::default();
        let words = self.pool.geometry.layers() * STAT_WORDS;
        for (path, t) in [
            ("main", Some(&self.pool.main)),
            ("lane", self.pool.lane.as_ref()),
        ] {
            let Some(t) = t else { continue };
            let rows = mem::read_device_vec::<u64>(DevicePtr::from_buf(&t.stats), words, stream)?;
            for (layer, counters) in rows.chunks_exact(STAT_WORDS).enumerate() {
                result.merge(HostKvTraffic::from_layer(counters));
                tracing::debug!(rank, path, layer, ?counters, "hostkv_layer");
            }
        }
        Ok(result)
    }

    /// `blocks` counts native blocks without the padding block, `host_pages`
    /// this rank's RAM pages per layer. `max_seqs` is the largest batch,
    /// graph padding included. Returns once the tables are cleared.
    pub fn new(
        sess: &Session,
        shape: HostKvPoolShape,
        blocks: usize,
        host_pages: usize,
        max_seqs: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let geometry = Geometry::new(shape, blocks, host_pages, max_seqs)?;
        let (data, scale) = geometry.layout.buffer_bytes();
        let kv = KvLayerStorage::alloc(sess, data, scale, stream)
            .with_context(|| format!("host KV: GPU pool of 2 x ({data} + {scale}) bytes"))?;
        let ram_bytes = host_pages * geometry.host_page_bytes();
        let ram = (0..geometry.layers())
            .map(|layer| {
                PinnedBuf::<u8>::zeroed(ram_bytes)
                    .with_context(|| format!("host KV: {ram_bytes} pinned bytes of layer {layer}"))
            })
            .collect::<Result<_>>()?;
        let tables = |path| PathTables::alloc(sess, &geometry, path, stream);
        let boundary = sess.alloc_buffer(8)?;
        let slots = [shape.decode_slots + shape.extra_slots, shape.decode_slots];
        boundary.copy_from_host_slice(&slots.map(|n| n as i32), stream)?;
        let pool = Pool {
            kv,
            tags: sess.alloc_zeroed(geometry.tag_bytes(), stream)?,
            boundary,
            main: tables(HostKvPath::Main)?,
            lane: shape.lane.then(|| tables(HostKvPath::Lane)).transpose()?,
            lent: AtomicBool::new(false),
            ram,
            geometry,
        };
        // The Lane runs on another stream.
        mem::stream_sync(stream)?;
        Ok(Self {
            pool: Arc::new(pool),
        })
    }

    pub(crate) fn main_views(
        &self,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<Box<dyn HostKvViews>> {
        Ok(Box::new(self.path(sess, HostKvPath::Main, stream)?))
    }

    pub(crate) fn lane_views(
        &self,
        sess: &Session,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Box<dyn HostKvViews>> {
        let rows = self.pool.geometry.write_rows(HostKvPath::Lane);
        ensure!(
            max_chunk_tokens <= rows,
            "host KV: Lane chunks of {max_chunk_tokens} tokens exceed the planned {rows} rows"
        );
        Ok(Box::new(self.path(sess, HostKvPath::Lane, stream)?))
    }

    /// Views of one path. A path has one writer, so one context at a time.
    pub fn path(
        &self,
        sess: &Session,
        path: HostKvPath,
        stream: OnecatStream,
    ) -> Result<HostKvContext> {
        let g = &self.pool.geometry;
        let tables = self.pool.tables(path)?;
        // -1 in both tables means no page.
        let unmapped = |bytes: usize| -> Result<DeviceBuffer> {
            let buf = sess.alloc_buffer(bytes)?;
            mem::memset_async(DeviceMutPtr::from_buf(&buf), 0xff, bytes, stream)?;
            Ok(buf)
        };
        let read_table = unmapped(g.read_table_entries() * 4)?;
        let physical_slots = unmapped(g.physical_slot_bytes(path))?;
        let changes = sess.alloc_buffer(BIND_BATCH * BINDING_BYTES)?;
        let write_back = Stream::new(sess, false)?;
        let (written, flushed) = (Event::new(sess, false)?, Event::new(sess, false)?);
        ensure!(
            !tables.in_use.swap(true, Ordering::AcqRel),
            "host KV: the {path:?} path already has a context"
        );
        Ok(HostKvContext {
            pool: Arc::clone(&self.pool),
            path,
            read_table,
            physical_slots,
            changes,
            write_back,
            written,
            flushed,
            segment: Cell::default(),
        })
    }
}

/// Work of the current captured or eager segment. It decides which calls wait,
/// so it only depends on the order of calls and replays with the graph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Segment {
    /// Last prepared write: layer and rows.
    write: Option<(usize, i32)>,
    /// Layer of the newest write-back that no caller waited for, and whether
    /// it may read memory shared between layers. Older ones have lower layers.
    flushing: Option<(usize, bool)>,
}

impl Segment {
    /// A write may reuse the layer's slot table and the shared staging area.
    fn write_waits(&self, layer: usize, spills: bool) -> bool {
        self.flushing
            .is_some_and(|(last, spilled)| layer <= last || spilled || spills)
    }

    /// A read may overwrite the shared window. The write-back of its own layer
    /// goes on: `resolve` keeps the pages of the prepared write.
    fn read_waits(&self, layer: usize, spills: bool) -> bool {
        self.flushing
            .is_some_and(|(last, spilled)| layer != last && (spilled || spills))
    }
}

/// KV views of one execution path.
pub struct HostKvContext {
    pool: Arc<Pool>,
    path: HostKvPath,
    read_table: DeviceBuffer,
    /// One row per layer: a write-back reads it while later layers prepare.
    physical_slots: DeviceBuffer,
    changes: DeviceBuffer,
    write_back: Stream,
    written: Event,
    flushed: Event,
    segment: Cell<Segment>,
}

impl HostKvContext {
    fn update(&self, change: impl FnOnce(&mut Segment)) {
        let mut segment = self.segment.get();
        change(&mut segment);
        self.segment.set(segment);
    }

    fn join(&self, stream: OnecatStream) -> Result<()> {
        // Without a write-back of this segment the event belongs to an older
        // one, which a captured graph must not depend on.
        if self.segment.get().flushing.is_some() {
            mem::stream_wait_event(stream, &self.flushed)?;
            self.update(|s| s.flushing = None);
        }
        Ok(())
    }

    /// Layer and descriptor of a write, and whether its batch spills.
    fn write_desc(&self, req: &KvWriteRequest) -> Result<(usize, OnecatHostKvWriteDesc, bool)> {
        let g = &self.pool.geometry;
        let layer = g.layer(req.layer)?;
        let cap = g.write_rows(self.path);
        let rows = usize::try_from(req.num_tokens).unwrap_or(0);
        ensure!(
            (1..=cap).contains(&rows),
            "host KV: {} rows written on {:?}, at most {cap} fit",
            req.num_tokens,
            self.path
        );
        let slots = DeviceMutPtr::from_buf_offset(&self.physical_slots, layer * cap * 4);
        // Page selection comes later, so take the most these rows can read.
        let spills = g.spills(self.path, rows * MAX_ROW_PAGES);
        let desc = OnecatHostKvWriteDesc {
            logical_slots: req.logical_slots.as_typed_ptr(),
            physical_slots: slots.as_typed_mut_ptr(),
            rows: req.num_tokens,
            writeback: g.writeback(req.prefill, spills, req.more_draft) as i32,
            // The Lane fills the MTP history but never attends to it.
            stage_only: i32::from(self.path == HostKvPath::Lane && g.is_mtp(layer)),
        };
        Ok((layer, desc, spills))
    }
}

impl HostKvViews for HostKvContext {
    fn prepare_write(&self, req: &KvWriteRequest, stream: OnecatStream) -> Result<KvWriteView> {
        let (layer, write, spills) = self.write_desc(req)?;
        if self.segment.get().write_waits(layer, spills) {
            self.join(stream)?;
        }
        let desc = self.pool.descriptor(self.path, layer)?;
        attention::hostkv_prepare(&desc, &write, stream)?;
        self.update(|s| s.write = Some((layer, req.num_tokens)));
        Ok(KvWriteView {
            bases: KvBases::from_layer(&self.pool.kv),
            slots: DevicePtr::from_typed(write.physical_slots.cast_const()),
        })
    }

    fn after_write(&self, req: &KvWriteRequest, stream: OnecatStream) -> Result<()> {
        let (layer, write, spills) = self.write_desc(req)?;
        ensure!(
            self.segment.get().write == Some((layer, req.num_tokens)),
            "host KV: write-back of {:?} without its prepared write",
            req.layer
        );
        let desc = self.pool.descriptor(self.path, layer)?;
        // Only a temporary window needs a copy on private decode. Keep
        // that check inline to avoid a stream fork in each graph layer.
        if !req.prefill && !spills {
            return attention::hostkv_writeback(&desc, &write, stream);
        }
        let behind = self.write_back.raw();
        mem::event_record(&self.written, stream)?;
        mem::stream_wait_event(behind, &self.written)?;
        let sent = attention::hostkv_writeback(&desc, &write, behind);
        // A failed call may have enqueued part of its work.
        mem::event_record(&self.flushed, behind)?;
        self.update(|s| s.flushing = Some((layer, spills)));
        sent
    }

    fn resolve_read(&self, req: &KvReadRequest, stream: OnecatStream) -> Result<KvReadView> {
        let g = &self.pool.geometry;
        let layer = g.layer(req.layer)?;
        let size = |n: i32| usize::try_from(n).unwrap_or(0);
        let (seqs, rows) = (size(req.num_seqs), size(req.num_tokens));
        let stride = size(req.max_blocks_per_seq);
        ensure!(
            seqs > 0 && rows > 0 && stride > 0 && seqs * stride <= g.read_table_entries(),
            "host KV: read table {seqs} x {stride} with {rows} rows, {} entries allocated",
            g.read_table_entries()
        );
        let topk = if req.topk_pages.is_null() {
            0
        } else {
            req.topk_num_pages
        };
        ensure!(
            req.topk_pages.is_null() || (1..=MAX_ROW_PAGES).contains(&size(topk)),
            "host KV: {topk} selected pages per row, at most {MAX_ROW_PAGES} are planned"
        );
        let pages = if topk == 0 {
            seqs * size(req.max_kv_len).div_ceil(PAGE_ROWS)
        } else {
            rows * size(topk)
        };
        let segment = self.segment.get();
        if segment.read_waits(layer, g.spills(self.path, pages)) {
            self.join(stream)?;
        }
        let read = OnecatHostKvReadDesc {
            block_table: req.block_table.as_typed_ptr(),
            topk_pages: req.topk_pages.as_typed_ptr(),
            seq_lens: req.seq_lens.as_typed_ptr(),
            query_start: req.query_start.as_typed_ptr(),
            query_positions: req.query_positions.as_typed_ptr(),
            token_to_seq: req.token_to_seq.as_typed_ptr(),
            read_table: DeviceMutPtr::from_buf(&self.read_table).as_typed_mut_ptr(),
            seqs: req.num_seqs,
            rows: req.num_tokens,
            max_q: req.max_q_len,
            stride: req.max_blocks_per_seq,
            topk,
            read_only: i32::from(segment.write.is_none_or(|(written, _)| written != layer)),
        };
        let desc = self.pool.descriptor(self.path, layer)?;
        attention::hostkv_resolve(&desc, &read, stream)?;
        Ok(KvReadView {
            bases: KvBases::from_layer(&self.pool.kv),
            block_table: DevicePtr::from_buf(&self.read_table),
        })
    }

    fn end_segment(&self, stream: OnecatStream) -> Result<()> {
        self.join(stream)?;
        self.segment.set(Segment::default());
        Ok(())
    }

    /// Applies `updates` to this path's table only, in `stream` order. Call
    /// between segments and outside graph capture.
    fn sync_bindings(&mut self, updates: &[HostKvBinding], stream: OnecatStream) -> Result<()> {
        // Write-backs look their RAM pages up in the table.
        self.end_segment(stream)?;
        let g = &self.pool.geometry;
        let table = DeviceMutPtr::from_buf(&self.pool.tables(self.path)?.bindings);
        let s = g.shape();
        let mut local = g.local_bindings(updates)?;
        // Keep rebinding and shortening disjoint, with one upload per kind.
        let trim = |b: &OnecatHostKvBinding| b.generation != 0 && b.page < 0;
        local.sort_unstable_by_key(trim);
        let split = local.partition_point(|b| !trim(b));
        let (bindings, trims) = local.split_at(split);
        for batch in bindings.chunks(BIND_BATCH) {
            // The copy waits on `stream` for the batch before it.
            self.changes.copy_from_host_slice(batch, stream)?;
            attention::hostkv_bind(
                DevicePtr::from_buf(&self.changes),
                batch.len() as i32,
                table,
                g.blocks as i32,
                s.dcp_size as i32,
                s.dcp_rank as i32,
                stream,
            )?;
        }
        for batch in trims.chunks(BIND_BATCH) {
            self.changes.copy_from_host_slice(batch, stream)?;
            attention::hostkv_trim(
                DevicePtr::from_buf(&self.changes),
                batch.len() as i32,
                &self.pool.descriptor(self.path, 0)?,
                s.main_layers as i32,
                s.mtp_layers as i32,
                stream,
            )?;
        }
        Ok(())
    }

    /// Moves the extra main-layer slots to the Lane or back. Main calls it on
    /// its own stream while neither path has a segment open and the Lane's
    /// stream is drained. The Lane may start once it returns.
    fn lend(&mut self, lending: bool, stream: OnecatStream) -> Result<()> {
        ensure!(
            self.path == HostKvPath::Main,
            "host KV: only Main moves the slot boundary"
        );
        self.end_segment(stream)?;
        let pool = &self.pool;
        let s = pool.geometry.shape();
        if s.extra_slots == 0 || pool.lent.load(Ordering::Acquire) == lending {
            return Ok(());
        }
        let (kept, all) = (s.decode_slots, s.decode_slots + s.extra_slots);
        // The path giving the slots up still holds them until the copy below.
        let owner = if lending {
            HostKvPath::Main
        } else {
            HostKvPath::Lane
        };
        for layer in 0..s.main_layers {
            let desc = pool.descriptor(owner, layer)?;
            attention::hostkv_drain(&desc, kept as i32, all as i32, stream)?;
        }
        let held = if lending { kept } else { all };
        pool.boundary.copy_from_host_slice(&[held as i32], stream)?;
        // The next Lane chunk uses these tables on another stream.
        mem::stream_sync(stream)?;
        pool.lent.store(lending, Ordering::Release);
        Ok(())
    }
}

impl Drop for HostKvContext {
    fn drop(&mut self) {
        if let Err(err) = self.write_back.sync() {
            tracing::error!("host KV write-back stream could not drain: {err:#}");
        }
        if let Ok(tables) = self.pool.tables(self.path) {
            tables.in_use.store(false, Ordering::Release);
        }
    }
}

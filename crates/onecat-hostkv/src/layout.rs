// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! High-capacity Host KV layout and memory arithmetic.
//!
//! Pure Rust; one copy serves planning, post-load checks and wake-up. Page
//! layout, index bytes and table element sizes come from the caller. Every
//! buffer of the device pool and its two paths is charged once, with its own
//! alignment. Inputs are bounded, so `u64` math cannot overflow.

use std::fmt;

/// Save and restore each use two 4 MiB halves; both may be in flight.
pub const SNAPSHOT_HALF_BYTES: u64 = 4 << 20;
pub const SNAPSHOT_STAGING_PER_RANK: u64 = 2 * 2 * SNAPSHOT_HALF_BYTES;
/// DFlash2 K and V data segments are aligned to this before their scales.
pub const DRAFT_SEGMENT_ALIGN: u64 = 256;
/// Largest global block count and caller byte lump (1 PiB) accepted.
pub const MAX_BLOCKS: u64 = 1 << 30;
pub const MAX_BYTES: u64 = 1 << 50;

const MAX_TOKENS: u64 = 1 << 24;
const MAX_LAYERS: u64 = 1 << 8;
const MAX_STEPS: u64 = 1 << 6;
const MAX_DIM: u64 = 1 << 12;
const MAX_PAGE_BYTES: u64 = 1 << 22;
const MAX_ALIGN: u64 = 1 << 21;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    /// Combination outside what the high-capacity backend admits.
    Unsupported(String),
    /// A count or byte figure is zero where it must not be, or too large.
    OutOfRange(&'static str, u64),
    /// One full-length request does not fit; `bound` is the tightest limit.
    Shortfall {
        need: u64,
        have: u64,
        bound: BlockBound,
    },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(why) => f.write_str(why),
            Self::OutOfRange(what, value) => write!(f, "{what} = {value} is out of range"),
            Self::Shortfall { need, have, bound } => {
                write!(f, "need {need}, {bound:?} allows {have}")
            }
        }
    }
}

impl std::error::Error for LayoutError {}

/// Each `(name, value, min, max)` must lie in `min..=max`.
fn bounds(items: &[(&'static str, u64, u64, u64)]) -> Result<(), LayoutError> {
    match items.iter().find(|&&(_, v, min, max)| v < min || v > max) {
        Some(&(what, value, _, _)) => Err(LayoutError::OutOfRange(what, value)),
        None => Ok(()),
    }
}

const fn on(enabled: bool, bytes: u64) -> u64 {
    if enabled { bytes } else { 0 }
}

/// Round `bytes` up to `align` (1 means unaligned).
pub const fn align_up(bytes: u64, align: u64) -> u64 {
    bytes.div_ceil(align) * align
}

/// One physical page of one layer on one rank, as the model allocates it.
/// `data` and `scale` are for K alone; V has the same size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageBytes {
    pub tokens: u64,
    pub data: u64,
    pub scale: u64,
}

impl PageBytes {
    /// Caller-supplied bytes from the model's real allocation.
    pub fn new(tokens: u64, data: u64, scale: u64) -> Result<Self, LayoutError> {
        let page = Self {
            tokens,
            data,
            scale,
        };
        page.validate()?;
        Ok(page)
    }

    fn validate(&self) -> Result<(), LayoutError> {
        bounds(&[
            ("page tokens", self.tokens, 1, MAX_TOKENS),
            ("page data bytes", self.data, 1, MAX_PAGE_BYTES),
            ("page scale bytes", self.scale, 0, MAX_PAGE_BYTES),
        ])
    }

    /// K, V and both scales (P).
    pub const fn total(&self) -> u64 {
        2 * (self.data + self.scale)
    }

    /// `pages` pages as K, V, K-scale and V-scale buffers, each `align`-rounded.
    pub const fn buffers(&self, pages: u64, align: u64) -> u64 {
        let scale = on(self.scale > 0, align_up(pages * self.scale, align));
        2 * (align_up(pages * self.data, align) + scale)
    }
}

/// QSA index bytes of one global block and layer on one rank. The model
/// supplies the real figure; hostkv never divides it again by TP or DCP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexBytes(pub u64);

/// Placement of DFlash2 draft context KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftContext {
    /// GPU ring: `slots` rings of `window_tokens`, plus one dummy page.
    Ring { window_tokens: u64, slots: u64 },
    /// One draft page per global block, plus a dummy.
    Blocks,
}

/// DFlash2 drafter. Its KV uses its own layers, heads, head dim and
/// effective encoding, never the main QSA or DCP formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2 {
    /// Largest draft count of the captured verify buckets (Kmax).
    pub steps: u64,
    pub layers: u64,
    pub page: PageBytes,
    pub context: DraftContext,
    /// Graph, tables, projection staging and snapshots the model reports.
    pub extra_bytes: u64,
}

impl DFlash2 {
    /// Draft pages per layer: ring `ceil((window + K + page - 1) / page)` per
    /// slot plus one dummy, or the block capacity.
    pub fn pages(&self, blocks: u64) -> u64 {
        match self.context {
            DraftContext::Ring {
                window_tokens: w,
                slots,
            } => (w + self.steps + self.page.tokens - 1).div_ceil(self.page.tokens) * slots + 1,
            DraftContext::Blocks => blocks + 1,
        }
    }

    /// Device bytes per rank: K and V data each 256 B-aligned, then scales.
    pub fn device_bytes(&self, blocks: u64, align: u64) -> u64 {
        let pages = self.pages(blocks);
        let data = pages * self.page.data;
        let kv = if self.page.scale == 0 {
            data
        } else {
            align_up(data, DRAFT_SEGMENT_ALIGN) + pages * self.page.scale
        };
        self.layers * 2 * align_up(kv, align) + self.extra_bytes
    }

    fn validate(&self) -> Result<(), LayoutError> {
        self.page.validate()?;
        bounds(&[
            ("DFlash2 layers", self.layers, 1, MAX_LAYERS),
            ("DFlash2 extra bytes", self.extra_bytes, 0, MAX_BYTES),
        ])?;
        if let DraftContext::Ring {
            window_tokens: w,
            slots,
        } = self.context
        {
            bounds(&[
                ("DFlash2 window", w, 1, MAX_TOKENS),
                ("DFlash2 slots", slots, 1, MAX_DIM),
            ])?;
        }
        // Bounds the device bytes below 2^62 for any accepted page size.
        bounds(&[("DFlash2 pages", self.pages(0), 1, MAX_BLOCKS)])
    }
}

/// The drafter the instance actually loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Draft {
    None,
    /// Native MTP: its QSA layers share the main page layout and host history.
    Mtp {
        layers: u64,
        steps: u64,
    },
    DFlash2(DFlash2),
}

impl Draft {
    /// Kmax that sizes D.
    pub const fn steps(&self) -> u64 {
        match self {
            Self::None => 0,
            Self::Mtp { steps, .. } => *steps,
            Self::DFlash2(d) => d.steps,
        }
    }

    pub const fn mtp_layers(&self) -> u64 {
        match self {
            Self::Mtp { layers, .. } => *layers,
            _ => 0,
        }
    }
}

/// Model and rank geometry of the growing KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// TP width t; DCP width is t/2 so each rank owns one local KV head.
    pub tp: u64,
    /// Main QSA layers (QFN 12, 35B 10).
    pub main_layers: u64,
    pub draft: Draft,
    /// Main and MTP page on one rank.
    pub page: PageBytes,
    pub index: IndexBytes,
}

impl Geometry {
    pub fn validate(&self) -> Result<(), LayoutError> {
        if self.tp != 2 && self.tp != 4 {
            return Err(LayoutError::Unsupported(format!(
                "high-capacity host KV needs PP1 TP2/DCP1 or TP4/DCP2, got TP{}",
                self.tp
            )));
        }
        self.page.validate()?;
        bounds(&[
            ("main layers", self.main_layers, 1, MAX_LAYERS),
            ("MTP layers", self.draft.mtp_layers(), 0, MAX_LAYERS),
            ("draft steps", self.draft.steps(), 0, MAX_STEPS),
            ("index bytes", self.index.0, 0, MAX_DIM),
        ])?;
        match &self.draft {
            Draft::DFlash2(d) => d.validate(),
            _ => Ok(()),
        }
    }

    pub const fn dcp(&self) -> u64 {
        self.tp / 2
    }

    /// Layers with host history (N): main plus loaded MTP layers.
    pub const fn layers(&self) -> u64 {
        self.main_layers + self.draft.mtp_layers()
    }

    /// Local pages of the busiest rank for `blocks` global blocks: ceil(B/d).
    pub const fn local_blocks(&self, blocks: u64) -> u64 {
        blocks.div_ceil(self.dcp())
    }

    /// Host KV bytes of one local page across all layers (N x P).
    pub const fn page_bytes(&self) -> u64 {
        self.layers() * self.page.total()
    }

    /// Index bytes per global block on one rank, all N layers.
    pub const fn index_block_bytes(&self) -> u64 {
        self.layers() * self.index.0
    }
}

/// Execution limits that size fixed device buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Instance context L including input, output and speculative reserve.
    pub context: u64,
    /// Largest real execution bucket including graph padding (Q).
    pub decode_seqs: u64,
    /// Pages one query may select (T).
    pub topk_pages: u64,
    /// Whether a Mini-PD Lane is admitted.
    pub lane: bool,
    /// Rows of the read table of each path. Both use the larger batch of the
    /// two, graph padding included.
    pub read_seqs: u64,
    /// Largest rows one Main step or Lane chunk writes, not owner-compressed.
    pub main_write_rows: u64,
    pub lane_write_rows: u64,
}

/// Element sizes of the device tables, fixed buffers and host bookkeeping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaBytes {
    /// Per usable hot slot and layer: owner, generation, valid rows.
    pub slot_tag: u64,
    /// One entry of a path's page maps, scratch, write slots or read table.
    pub table_entry: u64,
    /// Per path and local block: RAM page and generation. Also one entry of
    /// the update list a path uploads from.
    pub binding: u64,
    /// Per path and layer: replacement state, and resident counters.
    pub layer_state: u64,
    pub layer_counters: u64,
    /// Per path: device staging of one binding upload.
    pub bind_staging: u64,
    /// Once per rank: the slot boundary shared by both paths.
    pub device_fixed: u64,
    /// Host bytes per mapped local page and per rank whatever is saved: page counts, free
    /// lists, bindings and save candidates. `Layout::snapshot_metadata` has the rest.
    pub host_per_page: u64,
    pub host_fixed: u64,
    /// Alignment of each separately allocated device / pinned host buffer.
    pub device_align: u64,
    pub host_align: u64,
}

impl MetaBytes {
    fn validate(&self) -> Result<(), LayoutError> {
        bounds(&[
            ("device alignment", self.device_align, 1, MAX_ALIGN),
            ("host alignment", self.host_align, 1, MAX_ALIGN),
            ("slot tag bytes", self.slot_tag, 0, MAX_DIM),
            ("table entry bytes", self.table_entry, 0, MAX_DIM),
            ("binding bytes", self.binding, 0, MAX_DIM),
            ("layer state bytes", self.layer_state, 0, MAX_DIM),
            ("layer counter bytes", self.layer_counters, 0, MAX_DIM),
            ("host bytes per page", self.host_per_page, 0, MAX_DIM),
            ("binding staging bytes", self.bind_staging, 0, MAX_BYTES),
            ("device fixed bytes", self.device_fixed, 0, MAX_BYTES),
            ("host fixed bytes", self.host_fixed, 0, MAX_BYTES),
        ])
    }
}

/// Per-rank device reservation of the hostkv backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceBytes {
    /// Native index and draft allocations depend on the candidate B.
    pub index: u64,
    pub draft: u64,
    /// Per-layer hot pools: N x (D+1) plus main layers x E slots. Includes the
    /// rounding of the K, V and scale buffers, which all layers, windows and
    /// write staging pages share.
    pub hot_pool: u64,
    /// Main max(W,D)+1 and Lane W+1 cross-layer windows.
    pub main_window: u64,
    pub lane_window: u64,
    /// Row-packed write staging pages of both paths.
    pub write_staging: u64,
    /// Slot tags, plus the binding table and page maps of each path.
    pub mapping: u64,
    /// Scratch, read table, write slots and binding staging of each path.
    pub workspace: u64,
    /// Layer state and counters of each path, and the slot boundary.
    pub fixed: u64,
}

impl DeviceBytes {
    pub const fn total(&self) -> u64 {
        let s = self;
        s.index
            + s.draft
            + s.hot_pool
            + s.main_window
            + s.lane_window
            + s.write_staging
            + s.mapping
            + s.workspace
            + s.fixed
    }
}

/// Per-rank host reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostBytes {
    /// Mapped KV pages, one pinned buffer per layer. Padding stays on the GPU.
    pub kv: u64,
    /// Largest binding update list of each path. It is pageable and dropped
    /// after the upload: no pinned copy of a binding table exists.
    pub mapping: u64,
    /// Save and restore staging, 2 x 2 x 4 MiB.
    pub snapshot_staging: u64,
    /// Page and binding lists, and caller-supplied fixed bytes.
    pub fixed: u64,
}

impl HostBytes {
    pub const fn total(&self) -> u64 {
        self.kv + self.mapping + self.snapshot_staging + self.fixed
    }
}

/// What bounds the planned active block count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockBound {
    Device,
    Host,
    Native,
    Concurrency,
}

/// Inputs of one planning pass, all measured by the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Tightest rank's remaining bytes before index, draft and Host KV allocations.
    pub device_avail: u64,
    /// Remaining instance budget from the planner, across all ranks.
    pub host_budget: u64,
    /// Global blocks the native pool and tables can address (dummy excluded).
    pub native_blocks: u64,
    /// Active request limit C.
    pub max_requests: u64,
}

/// Result of `Layout::plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// Active global blocks B (dummy excluded) and its tightest limit.
    pub blocks: u64,
    pub bound: BlockBound,
    /// Extra main-layer slots E lent between Main and Lane.
    pub extra: u64,
    /// Independent full-length requests: min(C, floor(B/W)).
    pub full_requests: u64,
    /// Device reservation at (B, E) and the E = 0 base.
    pub device: DeviceBytes,
    pub device_base: DeviceBytes,
    /// Per-rank host reservation of the active floor, and all ranks.
    pub host: HostBytes,
    pub host_instance: u64,
    /// Remaining per-rank bytes at the active floor, shared by optional mapped
    /// pages and the entire snapshot store (including indices of active pages).
    pub host_remaining: u64,
}

/// One validated geometry, shape and metadata set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub geometry: Geometry,
    pub shape: Shape,
    pub meta: MetaBytes,
}

impl Layout {
    pub fn new(geometry: Geometry, mut shape: Shape, meta: MetaBytes) -> Result<Self, LayoutError> {
        geometry.validate()?;
        meta.validate()?;
        // The model consumes the admitted shape, even if the configured
        // chunk size survived a Lane fallback at load or wake.
        shape.lane_write_rows = on(shape.lane, shape.lane_write_rows);
        let lane = u64::from(shape.lane);
        bounds(&[
            ("context", shape.context, 1, MAX_TOKENS),
            ("decode bucket", shape.decode_seqs, 1, MAX_DIM),
            ("top-k pages", shape.topk_pages, 1, MAX_DIM),
            ("read table rows", shape.read_seqs, 1, MAX_DIM),
            ("Main write rows", shape.main_write_rows, 1, MAX_TOKENS),
            ("Lane write rows", shape.lane_write_rows, lane, MAX_TOKENS),
        ])?;
        Ok(Self {
            geometry,
            shape,
            meta,
        })
    }

    fn paths(&self) -> u64 {
        1 + u64::from(self.shape.lane)
    }

    /// W: pages of one full-length sequence.
    pub fn context_pages(&self) -> u64 {
        self.shape.context.div_ceil(self.geometry.page.tokens)
    }

    /// D = Q x (Kmax + 1) x T, reserved per layer for Main and never lent.
    pub fn decode_slots(&self) -> u64 {
        self.shape.decode_seqs * (self.geometry.draft.steps() + 1) * self.shape.topk_pages
    }

    /// Main cross-layer window pages max(W, D), dummy excluded.
    pub fn main_window(&self) -> u64 {
        self.context_pages().max(self.decode_slots())
    }

    /// Lane window pages W, or 0. Also the cap of E (at most W per layer).
    pub fn lane_window(&self) -> u64 {
        on(self.shape.lane, self.context_pages())
    }

    /// Per-rank device reservation for `blocks` active blocks and `extra`
    /// slots per main layer, metadata and alignment included.
    pub fn device(&self, blocks: u64, extra: u64) -> Result<DeviceBytes, LayoutError> {
        bounds(&[
            ("blocks", blocks, 0, MAX_BLOCKS),
            ("extra slots", extra, 0, self.lane_window()),
        ])?;
        Ok(self.device_at(blocks, extra))
    }

    // The per-path context owns its read table, layer write slots and
    // binding upload. All other buffers belong to the shared pool.
    fn context_bytes(&self, rows: u64) -> u64 {
        let m = &self.meta;
        let table = |entries: u64| align_up(entries * m.table_entry, m.device_align);
        table(self.shape.read_seqs * (self.context_pages() + 1))
            + table(self.geometry.layers() * rows)
            + align_up(m.bind_staging, m.device_align)
    }

    /// Device allocations still pending when the Main graph has been captured.
    pub fn lane_context_bytes(&self) -> u64 {
        on(
            self.shape.lane,
            self.context_bytes(self.shape.lane_write_rows),
        )
    }

    fn device_at(&self, blocks: u64, extra: u64) -> DeviceBytes {
        let (g, m, s) = (&self.geometry, &self.meta, &self.shape);
        let (a, d) = (m.device_align, self.decode_slots());
        let (main, mtp) = (g.main_layers, g.draft.mtp_layers());
        // Extra slots extend each main layer's pool, so one slot number
        // addresses K, V and scales over the whole S = D + E range.
        let hot = main * (d + extra) + mtp * d;
        let main_window = self.main_window() + 1;
        let lane_window = on(s.lane, self.lane_window() + 1);
        let staging = s.main_write_rows.div_ceil(g.page.tokens)
            + on(s.lane, s.lane_write_rows.div_ceil(g.page.tokens));
        // One buffer each for K, V and scales holds the pages of all regions.
        let shared = main_window + lane_window + staging;
        let pool = g.page.buffers(hot + g.layers() + shared, a);
        let page = g.page.total();
        let mut out = DeviceBytes {
            index: g.layers() * align_up((blocks + 1) * g.index.0, a),
            draft: match g.draft {
                Draft::DFlash2(df) => df.device_bytes(blocks, a),
                _ => 0,
            },
            hot_pool: pool - shared * page,
            main_window: main_window * page,
            lane_window: lane_window * page,
            write_staging: staging * page,
            // Padding pages have no tag, and padding blocks no table entry.
            mapping: align_up(hot * m.slot_tag, a),
            workspace: 0,
            fixed: align_up(m.device_fixed, a),
        };
        let (layers, local) = (g.layers(), g.local_blocks(blocks));
        let table = |entries: u64| align_up(entries * m.table_entry, a);
        // The Lane has every table of Main, MTP layers included: it writes
        // their history although it never attends to it.
        let mut path = |window: u64, rows: u64| {
            out.mapping += align_up(local * m.binding, a) + table(layers * local);
            out.workspace += table(2 * local + window) + self.context_bytes(rows);
            out.fixed +=
                align_up(layers * m.layer_state, a) + align_up(layers * m.layer_counters, a);
        };
        path(self.main_window(), s.main_write_rows);
        if s.lane {
            path(self.lane_window(), s.lane_write_rows);
        }
        out
    }

    /// Per-rank host reservation for `blocks` active blocks and `pages`
    /// mapped local pages (raised to the active floor ceil(B/d)). The
    /// snapshot store charges all retained index rows, never this arena.
    pub fn host(&self, blocks: u64, pages: u64) -> Result<HostBytes, LayoutError> {
        bounds(&[("blocks or pages", blocks.max(pages), 0, MAX_BLOCKS)])?;
        Ok(self.host_at(blocks, pages))
    }

    fn host_at(&self, blocks: u64, pages: u64) -> HostBytes {
        let (g, m) = (&self.geometry, &self.meta);
        let active = g.local_blocks(blocks);
        let pages = pages.max(active);
        HostBytes {
            kv: g.layers() * align_up(pages * g.page.total(), m.host_align),
            mapping: self.paths() * active * m.binding,
            snapshot_staging: SNAPSHOT_STAGING_PER_RANK,
            fixed: m.host_fixed + pages * m.host_per_page,
        }
    }

    /// Largest borrowable partition for an already fitted active capacity.
    pub fn extra_slots(&self, blocks: u64, available: u64) -> Result<u64, LayoutError> {
        bounds(&[("blocks", blocks, 0, MAX_BLOCKS)])?;
        Ok(largest_fit(self.lane_window(), |e| {
            self.device_at(blocks, e).total() <= available
        }))
    }

    /// B with E = 0, then E from what remains; `Shortfall` if W does not fit.
    pub fn plan(&self, limits: &Limits) -> Result<Plan, LayoutError> {
        let w = self.context_pages();
        let share = limits.host_budget / self.geometry.tp;
        let full = limits.max_requests.saturating_mul(w);
        let device = largest_fit(MAX_BLOCKS, |b| {
            self.device_at(b, 0).total() <= limits.device_avail
        });
        let host = largest_fit(MAX_BLOCKS, |b| self.host_at(b, 0).total() <= share);
        let (blocks, bound) = [
            (device, BlockBound::Device),
            (host, BlockBound::Host),
            (limits.native_blocks.min(MAX_BLOCKS), BlockBound::Native),
            (full, BlockBound::Concurrency),
        ]
        .into_iter()
        .min_by_key(|(b, _)| *b)
        .unwrap_or((0, BlockBound::Device));
        if blocks < w {
            return Err(LayoutError::Shortfall {
                need: w,
                have: blocks,
                bound,
            });
        }
        let extra = self.extra_slots(blocks, limits.device_avail)?;
        let host = self.host_at(blocks, 0);
        Ok(Plan {
            blocks,
            bound,
            extra,
            full_requests: limits.max_requests.min(blocks / w),
            device: self.device_at(blocks, extra),
            device_base: self.device_at(blocks, 0),
            host,
            host_instance: self.geometry.tp * host.total(),
            host_remaining: share - host.total(),
        })
    }
}

// Zero when even the smallest value does not fit. `fits` must be monotone.
pub(crate) fn largest_fit(max: u64, fits: impl Fn(u64) -> bool) -> u64 {
    let (mut low, mut high) = (0, max);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;

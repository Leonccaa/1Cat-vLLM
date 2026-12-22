// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Page numbering of the high-capacity host KV device pool on one rank.
//!
//! One K, one V and (for scaled codecs) two scale buffers hold every hot slot,
//! window and write staging page of all layers, addressed by one page number.
//! Kernel base pointers are therefore the same for every layer and path, and a
//! captured graph switches between them through device-side tables only:
//!
//! `[main layer: S slots, dummy] x M | [MTP layer: D slots, dummy] x m |`
//! `Main window, dummy | Lane window, dummy | Main staging | Lane staging`

use std::ops::Range;

use anyhow::{Result, ensure};

#[cfg(test)]
#[path = "hostkv_pool_device_tests.rs"]
mod device_tests;
#[cfg(test)]
#[path = "hostkv_pool_tests.rs"]
mod tests;

/// DCP kernels compare a block with the virtual dummy before testing its
/// owner, so any non-negative value could swallow an encoded page. Host KV
/// encodes its dummies as ordinary pages and disables that remapping.
pub const HOSTKV_VIRTUAL_DUMMY: i32 = -1;
/// Never read while `HOSTKV_VIRTUAL_DUMMY` is negative.
pub const HOSTKV_PHYS_DUMMY: i32 = 0;

/// Execution path that owns a partition, window and staging area.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostKvPath {
    Main,
    Lane,
}

/// Planner results that size one rank's pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostKvPoolShape {
    pub main_layers: usize,
    pub mtp_layers: usize,
    /// D: slots of every layer reserved for Main.
    pub decode_slots: usize,
    /// E: extra slots of each main layer, lent between the paths.
    pub extra_slots: usize,
    /// W: pages of one full-length sequence.
    pub context_pages: usize,
    pub lane: bool,
    /// Largest rows one Main step or Lane chunk writes.
    pub main_write_rows: usize,
    pub lane_write_rows: usize,
    pub page_tokens: usize,
    /// Bytes of one page in the K (or V) buffer and in its scale buffer.
    pub page_data_bytes: usize,
    pub page_scale_bytes: usize,
    pub dcp_size: usize,
    /// Owner index `plan.dcp_rank(rank)`, not the TP rank.
    pub dcp_rank: usize,
}

/// Validated page numbering. Page numbers and token slots all fit `i32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostKvPoolLayout {
    shape: HostKvPoolShape,
    main_window: usize,
    lane_window: usize,
    main_staging: usize,
    lane_staging: usize,
    total: usize,
}

impl HostKvPoolLayout {
    pub fn new(shape: HostKvPoolShape) -> Result<Self> {
        let s = &shape;
        ensure!(
            s.main_layers > 0 && s.decode_slots > 0 && s.context_pages > 0,
            "host KV pool: main layers, decode slots and context pages must be positive"
        );
        ensure!(
            s.page_tokens > 0 && s.page_data_bytes > 0 && s.main_write_rows > 0,
            "host KV pool: page geometry and Main write rows must be positive"
        );
        ensure!(
            matches!(s.dcp_size, 1 | 2) && s.dcp_rank < s.dcp_size,
            "host KV pool: unsupported DCP rank {}/{}",
            s.dcp_rank,
            s.dcp_size
        );
        ensure!(
            if s.lane {
                s.lane_write_rows > 0 && s.extra_slots <= s.context_pages
            } else {
                s.lane_write_rows == 0 && s.extra_slots == 0
            },
            "host KV pool: Lane rows and extra slots (at most W) need a Lane"
        );
        Self::number(shape)
            .filter(|l| {
                // Writers take page x tokens + row, readers page x dcp + owner.
                let widest = s.page_tokens.max(s.dcp_size);
                l.total
                    .checked_mul(widest)
                    .is_some_and(|n| i32::try_from(n - 1).is_ok())
                    && l.total
                        .checked_mul(s.page_data_bytes.max(s.page_scale_bytes))
                        .is_some()
            })
            .ok_or_else(|| anyhow::anyhow!("host KV pool exceeds 32-bit token slots: {shape:?}"))
    }

    fn number(shape: HostKvPoolShape) -> Option<Self> {
        let s = &shape;
        let main_stride = s.decode_slots.checked_add(s.extra_slots)?.checked_add(1)?;
        let mtp_pages = s.mtp_layers.checked_mul(s.decode_slots + 1)?;
        let main_window = s
            .main_layers
            .checked_mul(main_stride)?
            .checked_add(mtp_pages)?;
        let lane_window = main_window
            .checked_add(s.context_pages.max(s.decode_slots))?
            .checked_add(1)?;
        let lane_pages = if s.lane {
            s.context_pages.checked_add(1)?
        } else {
            0
        };
        let main_staging = lane_window.checked_add(lane_pages)?;
        let lane_staging = main_staging.checked_add(s.main_write_rows.div_ceil(s.page_tokens))?;
        let total = lane_staging.checked_add(s.lane_write_rows.div_ceil(s.page_tokens))?;
        Some(Self {
            shape,
            main_window,
            lane_window,
            main_staging,
            lane_staging,
            total,
        })
    }

    pub fn shape(&self) -> &HostKvPoolShape {
        &self.shape
    }

    pub fn total_pages(&self) -> usize {
        self.total
    }

    /// Unaligned bytes of the K (or V) buffer and of its scale buffer (0 if
    /// unscaled). The allocator's alignment is budgeted by the planner.
    pub fn buffer_bytes(&self) -> (usize, usize) {
        (
            self.total * self.shape.page_data_bytes,
            self.total * self.shape.page_scale_bytes,
        )
    }

    /// Usable slots of `layer`; MTP layers follow the main layers.
    pub fn layer_slots(&self, layer: usize) -> usize {
        assert!(layer < self.shape.main_layers + self.shape.mtp_layers);
        if layer < self.shape.main_layers {
            self.shape.decode_slots + self.shape.extra_slots
        } else {
            self.shape.decode_slots
        }
    }

    /// First page of `layer`: page = base + layer-local slot.
    pub fn layer_base(&self, layer: usize) -> usize {
        let slots = self.layer_slots(layer);
        let mtp = layer.saturating_sub(self.shape.main_layers);
        let main_stride = self.shape.decode_slots + self.shape.extra_slots + 1;
        (layer - mtp) * main_stride + mtp * (slots + 1)
    }

    /// Hot pages `path` may use with `boundary` main-layer slots held by Main.
    /// MTP slots always belong to Main.
    pub fn hot(&self, path: HostKvPath, layer: usize, boundary: usize) -> Range<usize> {
        let slots = self.layer_slots(layer);
        assert!(
            boundary >= self.shape.decode_slots
                && boundary <= self.shape.decode_slots + self.shape.extra_slots,
            "host KV boundary {boundary} outside [D, S]"
        );
        let split = boundary.min(slots);
        let base = self.layer_base(layer);
        match path {
            HostKvPath::Main => base..base + split,
            HostKvPath::Lane => base + split..base + slots,
        }
    }

    /// Cross-layer read window of `path`, dummy excluded. Empty without a Lane.
    pub fn window(&self, path: HostKvPath) -> Range<usize> {
        match path {
            HostKvPath::Main => self.main_window..self.lane_window - 1,
            HostKvPath::Lane => self.lane_window..self.main_staging - usize::from(self.shape.lane),
        }
    }

    /// Row-packed write staging: row r is token slot `start x page_tokens + r`.
    /// Attention cannot read it as pages; its rows are merged first.
    pub fn staging(&self, path: HostKvPath) -> Range<usize> {
        match path {
            HostKvPath::Main => self.main_staging..self.lane_staging,
            HostKvPath::Lane => self.lane_staging..self.total,
        }
    }

    /// Padding page. The paths may run concurrently and never share one.
    pub fn dummy(&self, path: HostKvPath, layer: usize, windowed: bool) -> usize {
        match path {
            HostKvPath::Main if windowed => self.window(path).end,
            HostKvPath::Main => self.layer_base(layer) + self.layer_slots(layer),
            HostKvPath::Lane => {
                assert!(self.shape.lane, "host KV pool has no Lane");
                self.window(path).end
            }
        }
    }

    /// Read-table entry of a page held by this rank. Peer pages stay -1.
    pub fn read_entry(&self, page: usize) -> i32 {
        assert!(page < self.total);
        (page * self.shape.dcp_size + self.shape.dcp_rank) as i32
    }

    /// Physical token slot for the native writers.
    pub fn write_slot(&self, page: usize, row: usize) -> i32 {
        assert!(page < self.total && row < self.shape.page_tokens);
        (page * self.shape.page_tokens + row) as i32
    }
}

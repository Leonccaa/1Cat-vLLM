// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::super::host_state_slab::ChunkFeeder;
use super::{Arc, HostMutPtr, Mutex, NumaInterleaveGuard, PinnedBuf, Result, Session, info};
pub(crate) type Depot = Arc<Mutex<Buffers>>;

pub(crate) struct Buffers {
    feeder: ChunkFeeder<PinnedBuf<u8>>,
    free: Vec<PinnedBuf<u8>>,
}
impl Buffers {
    pub(crate) fn take(&mut self) -> Result<PinnedBuf<u8>> {
        self.free.pop().map_or_else(|| self.feeder.take(), Ok)
    }
    pub(crate) fn give(&mut self, buf: PinnedBuf<u8>) {
        self.free.push(buf);
    }
}

pub(crate) struct Stripes {
    pub(crate) pool: Depot,
    pub(crate) count: usize,
    pub(crate) rows: usize,
    dcp: usize,
    stride: usize,
    index: usize,
    pages: Option<Arc<onecat_models::blocks::ram_pages::RamPages>>,
    chunks: Vec<PinnedBuf<u8>>,
}

impl Stripes {
    pub(super) fn new(
        sess: &Session,
        rank: usize,
        bytes: usize,
        layout: &onecat_models::blocks::ram_pages::StripeLayout,
        state: usize,
        dcp: usize,
    ) -> Result<Option<Self>> {
        // A stripe stores one body on its DCP owner and every rank's local
        // index for every member of the stripe. Never split a state snapshot.
        let (body, index) = (layout.body, layout.index);
        let stride = layout
            .pages
            .as_ref()
            .map_or(body + index * dcp, |p| p.stride());
        let rows = state / stride;
        let count = bytes
            .checked_div(onecat_ops::mem::prefaulted_bytes(state))
            .unwrap_or(0);
        if rows == 0 || count < 3 {
            return Ok(None);
        }
        let device = sess.device_id();
        let feeder = ChunkFeeder::start(format!("ram-pin-{rank}"), count, move |_| {
            let _guard = NumaInterleaveGuard::enter();
            PinnedBuf::prefaulted(device, state)
        })?;
        info!(
            rank,
            count, rows, stride, state, bytes, body, index, "shared RAM segment budget"
        );
        Ok(Some(Self {
            pool: Arc::new(Mutex::new(Buffers {
                feeder,
                free: Vec::new(),
            })),
            count,
            rows,
            dcp,
            stride,
            index,
            pages: layout.pages.clone(),
            chunks: Vec::new(),
        }))
    }
    pub(super) fn release_tail(
        &mut self,
        id: usize,
        stream: onecat_ops::OnecatStream,
    ) -> Result<()> {
        while self.chunks.len() > id {
            if let Some(pages) = &self.pages {
                pages.retire(&self.chunks[self.chunks.len() - 1], stream)?;
            }
            if let Some(buf) = self.chunks.pop() {
                self.pool.lock().give(buf);
            }
        }
        Ok(())
    }
    pub(crate) fn slots(&self) -> usize {
        (self.count - 2) * self.rows * self.dcp
    }
    pub(crate) fn charge(&self) -> usize {
        self.stride / self.dcp
    }
    pub(super) fn slot(&mut self, id: usize, vb: usize, write: bool) -> Result<HostMutPtr> {
        anyhow::ensure!(id % self.dcp == vb % self.dcp, "RAM owner mismatch");
        let row = id / self.dcp;
        let seg = row / self.rows;
        while self.chunks.len() <= seg {
            anyhow::ensure!(write, "missing RAM history segment");
            self.chunks.push(self.pool.lock().take()?);
        }
        let off = (row % self.rows) * self.stride + (id % self.dcp) * self.index;
        Ok(self.chunks[seg].as_host_mut_ptr().byte_add(off))
    }
}

// Ranks must agree on both the history slot layout and which state
// allocations enter a TP barrier, including after wake.
impl super::super::types::RankInitReport {
    pub(crate) fn prefix_budget(reports: &[Self]) -> (usize, usize, usize) {
        let rows = reports.first().map_or(0, |r| r.ram_rows);
        if reports.iter().any(|r| r.ram_rows != rows) {
            tracing::warn!("inconsistent segment layouts; disabling RAM prefix and state spill");
            return (0, 0, 0);
        }
        let min = |f: fn(&Self) -> usize| reports.iter().map(f).min().unwrap_or(0);
        (
            min(|r| r.prefix_hicache_bytes_per_rank),
            min(|r| r.l2_state_slots),
            rows,
        )
    }
}

#[test]
fn prefaulted_segments_include_mapping_padding() {
    let available = (110usize << 28) - 22_145_871_872;
    assert_eq!(available / 29_062_160, 254);
    assert!(available / onecat_ops::mem::prefaulted_bytes(29_062_160) <= 253);
}

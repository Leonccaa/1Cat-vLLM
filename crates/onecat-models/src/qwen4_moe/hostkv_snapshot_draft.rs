// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! DFlash2 context stored in native KV blocks instead of a ring.
//!
//! Draft attention at `q` reads from `max(0, q - W + 1)`. After an endpoint `R`, a multiple
//! of the block size, every query is at `R` or later, so the blocks in front of `R` that
//! matter are the last `ceil((W - 1) / block)`. Every rank keeps its own heads of every
//! block, whichever DCP rank owns the block's main KV.

use anyhow::{Result, ensure};
use onecat_ops::{DeviceBuffer, DeviceMutPtr};
use onecat_plan::KvCodecKind;

use super::buffers::{df_kv_buffer_layout, effective_df_kv_codec};
use super::dflash2_ring::df_block_bytes;
use super::types::Qwen4DFlash2Shared;
use crate::hostkv_snapshot::StatePiece;

/// Blocks an endpoint needs. A drafter without a window reads its whole history.
pub(super) fn window_pages(window: i32, block_size: usize) -> Result<usize> {
    ensure!(
        window > 0 && block_size > 0,
        "Host KV snapshots do not support a DFlash2 context without a sliding window"
    );
    Ok((window as usize - 1).div_ceil(block_size))
}

pub(super) struct DraftWindow {
    pub pages: usize,
    blocks: usize,
    /// `(block 0, bytes per block)` of every K and V data and scale area.
    areas: Vec<(DeviceMutPtr, usize)>,
}

impl DraftWindow {
    /// `blocks` counts the blocks a request can own, without the dummy.
    pub fn new(
        s: &Qwen4DFlash2Shared,
        block_size: usize,
        blocks: usize,
        kv_codec: KvCodecKind,
    ) -> Result<Self> {
        let (heads, dim) = (s.local_kv_heads as usize, s.head_dim as usize);
        let codec = effective_df_kv_codec(kv_codec);
        let (total, scale_at, _) = df_kv_buffer_layout(s.kv_blocks, block_size, heads, dim, codec);
        ensure!(
            s.kv_blocks > blocks
                && s.k_caches
                    .iter()
                    .chain(&s.v_caches)
                    .all(|buf| buf.len() == total),
            "DFlash2 context buffers do not match the KV block pool"
        );
        let (data, scale) = df_block_bytes(block_size, heads, dim, kv_codec);
        Ok(Self {
            pages: window_pages(s.sliding_window, block_size)?,
            blocks,
            areas: s
                .k_caches
                .iter()
                .chain(&s.v_caches)
                .flat_map(|buf| areas(buf, data, scale_at, scale))
                .collect(),
        })
    }

    pub fn bytes(&self) -> usize {
        self.pages * self.areas.iter().map(|&(_, n)| n).sum::<usize>()
    }

    /// Payload pieces of one endpoint, oldest block first. `-1` keeps its place without
    /// a copy.
    pub fn pieces(&self, window: &[i32], out: &mut Vec<StatePiece>) -> Result<()> {
        ensure!(
            window.len() == self.pages,
            "DFlash2 window lists {} blocks instead of {}",
            window.len(),
            self.pages
        );
        for &block in window {
            ensure!(
                block == -1 || usize::try_from(block).is_ok_and(|b| b < self.blocks),
                "invalid DFlash2 context block {block}"
            );
        }
        for &(base, bytes) in &self.areas {
            // Neighbouring blocks travel together. Areas are never joined.
            for run in window.chunk_by(|&a, &b| if a == -1 { b == -1 } else { b == a + 1 }) {
                out.push(StatePiece {
                    gpu: run
                        .first()
                        .filter(|&&b| b != -1)
                        .map(|&b| base.byte_add(b as usize * bytes)),
                    bytes: run.len() * bytes,
                });
            }
        }
        Ok(())
    }
}

fn areas(
    buf: &DeviceBuffer,
    data: usize,
    scale_at: usize,
    scale: usize,
) -> impl Iterator<Item = (DeviceMutPtr, usize)> {
    let data = (DeviceMutPtr::from_buf(buf), data);
    let scale = (scale != 0).then(|| (DeviceMutPtr::from_buf_offset(buf, scale_at), scale));
    std::iter::once(data).chain(scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_covers_every_read_after_an_endpoint() {
        for w in [1, 2, 16, 17, 18, 2048, 4096] {
            let pages = window_pages(w, 16).unwrap();
            for r in [0usize, 16, 2032, 2048, 2064, 524_288] {
                let first = (r / 16).saturating_sub(pages) * 16;
                let lowest = |q: usize| (q + 1).saturating_sub(w as usize);
                assert!((r..r + 64).all(|q| lowest(q) >= first || lowest(q) >= r));
                // One block less would miss the first query's oldest position.
                if pages > 0 && r / 16 >= pages {
                    assert!(lowest(r) < first + 16);
                }
            }
        }
        assert_eq!(window_pages(1, 16).unwrap(), 0);
        assert_eq!(window_pages(2048, 16).unwrap(), 128);
        assert!(window_pages(0, 16).is_err() && window_pages(-1, 16).is_err());
    }

    fn window(codec: KvCodecKind) -> DraftWindow {
        // QFN TP4: five layers of K and V, two 128-dim heads per rank.
        let (data, scale) = df_block_bytes(16, 2, 128, codec);
        let codec = effective_df_kv_codec(codec);
        let (total, scale_at, _) = df_kv_buffer_layout(1_001, 16, 2, 128, codec);
        let areas = (0..10u64).flat_map(|i| {
            let base = (i + 1) * (total as u64).next_multiple_of(1 << 21);
            let at = |off: usize| DeviceMutPtr::from_raw_u64(base + off as u64);
            [(at(0), data), (at(scale_at), scale)]
        });
        DraftWindow {
            pages: 128,
            blocks: 1_000,
            areas: areas.filter(|&(_, n)| n != 0).collect(),
        }
    }

    #[test]
    fn payload_size_follows_the_drafter_codec() {
        assert_eq!(window(KvCodecKind::Int8PerTokenHead).bytes(), 5_406_720);
        assert_eq!(window(KvCodecKind::Fp8E4m3).bytes(), 5_406_720);
        assert_eq!(window(KvCodecKind::Tq4Nc).bytes(), 5_406_720);
        assert_eq!(window(KvCodecKind::Fp16).bytes(), 10_485_760);
    }

    #[test]
    fn every_block_keeps_its_place_whatever_its_neighbours() {
        for codec in [KvCodecKind::Tq4Nc, KvCodecKind::Fp16] {
            let w = window(codec);
            let mut blocks: Vec<i32> = (300..428).collect();
            blocks[..5].fill(-1);
            blocks[20] = 7;
            blocks[21] = 6; // descending: not one run
            blocks[60] = -1;
            blocks[127] = 999;
            let mut pieces = Vec::new();
            w.pieces(&blocks, &mut pieces).unwrap();
            // Expand the runs again and compare with one copy per block and area.
            let mut got = Vec::new();
            for p in &pieces {
                let (_, n) = w.areas[got.len() / w.pages];
                assert_eq!(p.bytes % n, 0);
                got.extend((0..p.bytes / n).map(|i| p.gpu.map(|g| g.as_u64() + (i * n) as u64)));
            }
            let want: Vec<_> = w
                .areas
                .iter()
                .flat_map(|&(base, n)| {
                    blocks
                        .iter()
                        .map(move |&b| (b != -1).then(|| base.as_u64() + b as u64 * n as u64))
                })
                .collect();
            assert_eq!(got, want);
            assert_eq!(pieces.iter().map(|p| p.bytes).sum::<usize>(), w.bytes());
            assert!(pieces.len() < 10 * w.areas.len());
        }
        let w = window(KvCodecKind::Fp16);
        for bad in [-2, 1_000] {
            assert!(w.pieces(&[bad; 128], &mut Vec::new()).is_err());
        }
        assert!(w.pieces(&[1; 127], &mut Vec::new()).is_err());
    }
}

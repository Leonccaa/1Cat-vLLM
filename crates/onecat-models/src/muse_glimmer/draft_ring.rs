// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The DFlash-2 drafter's KV in the sliding-window ring too.
//!
//! The drafter's layers all attend over the same 2048-token window as the model's sliding layers,
//! so they use the ring's slot mapping and block table: the drafter keeps rings of the same
//! geometry instead of a paged block for every token of the pool. Prefix snapshots copy the
//! drafter's window tail beside the model's (`DraftTails`).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::KvCodecKind;

use crate::blocks::dflash2::{DFlash2Meta, df_kv_buffer_layout};

/// Whether the drafter can share the ring (`ONECAT_GLIMMER_DRAFT_RING=0` keeps it paged).
pub(super) fn enabled(ring_on: bool, dm: Option<&DFlash2Meta>, window: usize) -> bool {
    ring_on
        && dm.is_some_and(|d| d.sliding_window > 0 && d.sliding_window as usize <= window)
        && std::env::var("ONECAT_GLIMMER_DRAFT_RING").map_or(true, |v| v != "0")
}

fn geometry(dm: &DFlash2Meta, tp: usize) -> (usize, usize) {
    (
        (dm.num_key_value_heads / tp.max(1)).max(1),
        dm.head_dim.max(1) as usize,
    )
}

/// Bytes of drafter KV for `blocks` blocks over all its layers (K and V, scales included).
pub(super) fn bytes(
    dm: &DFlash2Meta,
    tp: usize,
    block_size: usize,
    codec: KvCodecKind,
    blocks: usize,
) -> usize {
    let (kv, hd) = geometry(dm, tp);
    dm.num_layers * 2 * df_kv_buffer_layout(blocks, block_size, kv, hd, codec).0
}

/// Snapshot slots of the drafter's window tail, laid out like its ring buffers.
pub(super) struct DraftTails {
    k: Vec<DeviceBuffer>,
    v: Vec<DeviceBuffer>,
    ring_scale_off: usize,
    tail_scale_off: usize,
    blk_data: usize,
    blk_scale: usize,
}

impl DraftTails {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        dm: &DFlash2Meta,
        tp: usize,
        block_size: usize,
        codec: KvCodecKind,
        ring_blocks_total: usize,
        tail_blocks_total: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let (kv, hd) = geometry(dm, tp);
        let (tail_bytes, tail_scale_off, _) =
            df_kv_buffer_layout(tail_blocks_total, block_size, kv, hd, codec);
        let (_, ring_scale_off, _) =
            df_kv_buffer_layout(ring_blocks_total, block_size, kv, hd, codec);
        let mut k = Vec::with_capacity(dm.num_layers);
        let mut v = Vec::with_capacity(dm.num_layers);
        for _ in 0..dm.num_layers {
            k.push(sess.alloc_zeroed(tail_bytes, stream)?);
            v.push(sess.alloc_zeroed(tail_bytes, stream)?);
        }
        let blk_scale = if codec.has_scales() {
            block_size * kv * std::mem::size_of::<f32>()
        } else {
            0
        };
        Ok(Self {
            k,
            v,
            ring_scale_off,
            tail_scale_off,
            blk_data: (block_size * kv * hd * codec.bytes_per_elem_x2()) / 2,
            blk_scale,
        })
    }

    /// Copies the `(ring_block, tail_offset, count)` runs between the drafter's ring buffers and
    /// the snapshot at block `base` (`to_ring`: restore; else save).
    pub(super) fn copy(
        &self,
        ring_k: &[DeviceBuffer],
        ring_v: &[DeviceBuffer],
        runs: &[(usize, usize, usize); 2],
        base: usize,
        to_ring: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut copies = Vec::with_capacity(self.k.len() * 8);
        for (ring, tail) in ring_k.iter().zip(&self.k).chain(ring_v.iter().zip(&self.v)) {
            for &(ring_blk, off, n) in runs {
                if n == 0 {
                    continue;
                }
                let tail_blk = base + off;
                let mut spans = vec![(
                    ring_blk * self.blk_data,
                    tail_blk * self.blk_data,
                    n * self.blk_data,
                )];
                if self.blk_scale > 0 {
                    spans.push((
                        self.ring_scale_off + ring_blk * self.blk_scale,
                        self.tail_scale_off + tail_blk * self.blk_scale,
                        n * self.blk_scale,
                    ));
                }
                for (ring_off, tail_off, len) in spans {
                    let (dst, dst_off, src, src_off) = if to_ring {
                        (ring, ring_off, tail, tail_off)
                    } else {
                        (tail, tail_off, ring, ring_off)
                    };
                    copies.push((
                        DeviceMutPtr::from_buf_offset(dst, dst_off),
                        DevicePtr::from_buf_offset(src, src_off),
                        len,
                    ));
                }
            }
        }
        ops_mem::copy_spans_async(&copies, stream)
    }

    /// Pinned host bytes needed to serialize one drafter SWA tail snapshot (`tail_blocks` blocks
    /// across all drafter layers, K + V data + optional scales).
    #[inline]
    pub(super) fn host_bytes_per_slot(&self, tail_blocks: usize) -> usize {
        let per_plane = tail_blocks.saturating_mul(self.blk_data.saturating_add(self.blk_scale));
        self.k.len().saturating_mul(2).saturating_mul(per_plane)
    }

    /// Evicts one drafter SWA tail snapshot starting at block `base` (`tail_blocks` contiguous
    /// blocks per plane) to pinned host memory.
    pub(super) fn evict_slot_to_host_async(
        &self,
        base: usize,
        tail_blocks: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let data_len = tail_blocks.saturating_mul(self.blk_data);
        let scale_len = tail_blocks.saturating_mul(self.blk_scale);
        let mut cursor = 0usize;
        for buf in self.k.iter().chain(&self.v) {
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(cursor),
                DevicePtr::from_buf_offset(buf, base * self.blk_data),
                data_len,
                dma_stream,
            )?;
            cursor = cursor.saturating_add(data_len);
            if scale_len > 0 {
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(cursor),
                    DevicePtr::from_buf_offset(buf, self.tail_scale_off + base * self.blk_scale),
                    scale_len,
                    dma_stream,
                )?;
                cursor = cursor.saturating_add(scale_len);
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(cursor)
    }

    /// Restores one drafter SWA tail snapshot starting at block `base` from pinned host memory.
    pub(super) fn prefetch_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        base: usize,
        tail_blocks: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let data_len = tail_blocks.saturating_mul(self.blk_data);
        let scale_len = tail_blocks.saturating_mul(self.blk_scale);
        let mut cursor = 0usize;
        for buf in self.k.iter().chain(&self.v) {
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(buf, base * self.blk_data),
                src_host_buf.byte_add(cursor),
                data_len,
                dma_stream,
            )?;
            cursor = cursor.saturating_add(data_len);
            if scale_len > 0 {
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(buf, self.tail_scale_off + base * self.blk_scale),
                    src_host_buf.byte_add(cursor),
                    scale_len,
                    dma_stream,
                )?;
                cursor = cursor.saturating_add(scale_len);
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(cursor)
    }
}

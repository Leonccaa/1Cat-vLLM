// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Batched `page_first` L2 Host State Offload for `SwaRingManager` (Muse-Glimmer + Inkling-2).
//
// Serializes each SWA prefix slot into a contiguous host buffer:
//   [16B header: seq_len (u64), MAGIC (u64)]
//   [main prefix_arena tail_blocks x host_bytes_per_block]  (via SM70 `onecat_tiered_kv_pack_blocks`)
//   [optional extra/DSpark prefix_arena tail_blocks x host_bytes_per_block]

use std::sync::atomic::Ordering;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Event, HostMutPtr, HostPtr, OnecatStream, Session};

use crate::blocks::PagedKvArena;

use super::SwaRingManager;

/// Magic tag written into the 16-byte SWA host state header to validate intact L2 restores.
const SWA_HOST_META_MAGIC: u64 = 0x5357_4154_4149_4C31;
pub(crate) const SWA_HOST_META_BYTES: usize = 16;

impl SwaRingManager {
    /// Initializes GPU `page_first` gather/scatter packers for the main SWA prefix arena and an
    /// optional companion prefix arena (e.g. Inkling-2 DSpark SWA prefix arena).
    pub(crate) fn init_host_packer(
        &self,
        sess: &Session,
        extra_prefix: Option<&PagedKvArena>,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref arena) = self.prefix_arena {
            arena.init_page_first_packer(sess, stream)?;
        }
        if let Some(extra) = extra_prefix {
            extra.init_page_first_packer(sess, stream)?;
        }
        Ok(())
    }

    /// Exact pinned host bytes required for one SWA prefix-tail slot (header + main + optional extra).
    pub(crate) fn host_bytes_per_prefix_slot(&self, extra_prefix: Option<&PagedKvArena>) -> usize {
        let Some(ref arena) = self.prefix_arena else {
            return 0;
        };
        if self.tail_blocks == 0 || self.num_prefix_slots == 0 {
            return 0;
        }
        let main_bytes = self
            .tail_blocks
            .saturating_mul(arena.host_bytes_per_block());
        if main_bytes == 0 {
            return 0;
        }
        let extra_bytes = extra_prefix.map_or(0, |a| {
            self.tail_blocks.saturating_mul(a.host_bytes_per_block())
        });
        SWA_HOST_META_BYTES
            .saturating_add(main_bytes)
            .saturating_add(extra_bytes)
    }

    /// Returns the zero-based prefix slot index if `slot` belongs to the SWA prefix pool.
    #[inline]
    pub(crate) fn prefix_slot_idx(&self, slot: usize) -> Option<usize> {
        self.prefix_slot_index(slot as i32)
    }

    pub(crate) fn validate_prefix_restores(&self, copies: &[(i32, i32)]) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_prefix, _) in copies {
            let Some(p_idx) = self.prefix_slot_index(src_prefix) else {
                continue;
            };
            if !self.prefix_valid[p_idx].load(Ordering::Relaxed) {
                bail!("SwaRingManager::validate_prefix_restores: slot {src_prefix} not finalized");
            }
        }
        Ok(())
    }

    /// Evicts one SWA prefix slot to pinned host memory using batched `page_first` GPU gather +
    /// coalesced PCIe D2H transfers.
    pub(crate) fn evict_prefix_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        extra_prefix: Option<&PagedKvArena>,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total = self.host_bytes_per_prefix_slot(extra_prefix);
        if total == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if dst_host_buf.is_null() {
            bail!("SwaRingManager::evict_prefix_slot_to_host_async: dst_host_buf is null");
        }
        let Some(p_idx) = self.prefix_slot_index(slot as i32) else {
            bail!(
                "SwaRingManager::evict_prefix_slot_to_host_async: slot {slot} outside prefix range [{}..{})",
                self.prefix_slot_start,
                self.prefix_slot_start as usize + self.num_prefix_slots
            );
        };
        let seq_len = self.prefix_seq_len[p_idx].load(Ordering::Relaxed);
        let valid = self.prefix_valid[p_idx].load(Ordering::Relaxed);
        let hdr = [seq_len as u64, if valid { SWA_HOST_META_MAGIC } else { 0 }];
        dst_host_buf.copy_from_slice(&hdr);

        let mut cursor = SWA_HOST_META_BYTES;
        let base_blk = p_idx * self.tail_blocks;
        if let Some(ref arena) = self.prefix_arena {
            let bpb = arena.host_bytes_per_block();
            let ops: Vec<(usize, HostMutPtr)> = (0..self.tail_blocks)
                .map(|i| (base_blk + i, dst_host_buf.byte_add(cursor + i * bpb)))
                .collect();
            let copied = arena.evict_blocks_batch_to_host_async(&ops, dma_stream, done_event)?;
            cursor = cursor.saturating_add(copied);
        }
        if let Some(extra) = extra_prefix {
            let bpb = extra.host_bytes_per_block();
            if bpb > 0 {
                let ops: Vec<(usize, HostMutPtr)> = (0..self.tail_blocks)
                    .map(|i| (base_blk + i, dst_host_buf.byte_add(cursor + i * bpb)))
                    .collect();
                let copied =
                    extra.evict_blocks_batch_to_host_async(&ops, dma_stream, done_event)?;
                cursor = cursor.saturating_add(copied);
            }
        }
        Ok(cursor)
    }

    /// Restores one SWA prefix slot from pinned host memory using coalesced PCIe H2D transfers +
    /// batched `page_first` GPU scatter, restoring `prefix_seq_len` and `prefix_valid` atomically.
    pub(crate) fn prefetch_prefix_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        extra_prefix: Option<&PagedKvArena>,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total = self.host_bytes_per_prefix_slot(extra_prefix);
        if total == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if src_host_buf.is_null() {
            bail!("SwaRingManager::prefetch_prefix_slot_from_host_async: src_host_buf is null");
        }
        let Some(p_idx) = self.prefix_slot_index(slot as i32) else {
            bail!(
                "SwaRingManager::prefetch_prefix_slot_from_host_async: slot {slot} outside prefix range [{}..{})",
                self.prefix_slot_start,
                self.prefix_slot_start as usize + self.num_prefix_slots
            );
        };
        let hdr = src_host_buf.read_slice::<u64>(2);
        let seq_len = hdr[0] as usize;
        let magic = hdr[1];
        if magic != SWA_HOST_META_MAGIC {
            bail!(
                "SwaRingManager::prefetch_prefix_slot_from_host_async: invalid header magic {magic:#x} for slot {slot}"
            );
        }

        let mut cursor = SWA_HOST_META_BYTES;
        let base_blk = p_idx * self.tail_blocks;
        if let Some(ref arena) = self.prefix_arena {
            let bpb = arena.host_bytes_per_block();
            let ops: Vec<(HostPtr, usize)> = (0..self.tail_blocks)
                .map(|i| (src_host_buf.byte_add(cursor + i * bpb), base_blk + i))
                .collect();
            let copied =
                arena.prefetch_blocks_batch_from_host_async(&ops, dma_stream, done_event)?;
            cursor = cursor.saturating_add(copied);
        }
        if let Some(extra) = extra_prefix {
            let bpb = extra.host_bytes_per_block();
            if bpb > 0 {
                let ops: Vec<(HostPtr, usize)> = (0..self.tail_blocks)
                    .map(|i| (src_host_buf.byte_add(cursor + i * bpb), base_blk + i))
                    .collect();
                let copied =
                    extra.prefetch_blocks_batch_from_host_async(&ops, dma_stream, done_event)?;
                cursor = cursor.saturating_add(copied);
            }
        }
        self.prefix_seq_len[p_idx].store(seq_len, Ordering::Relaxed);
        self.prefix_valid[p_idx].store(true, Ordering::Relaxed);
        Ok(cursor)
    }
}

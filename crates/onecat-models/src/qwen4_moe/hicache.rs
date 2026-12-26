// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Complete Qwen4-MoE L2 CPU HiCache host offload (GDN + QSA + PLE + k_idx).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream};

use crate::blocks::{PagedKvArena, TieredKvShared};

use super::Qwen4MoeRank;

/// Serialized host byte width of one PLE `ngram_ctx` slot (`[i64; 2]`, little-endian).
pub(super) const PLE_NGRAM_SLOT_BYTES: usize = std::mem::size_of::<[i64; 2]>();

/// Contiguous L2 CPU HiCache host-buffer byte layout for one Qwen4-MoE recurrent slot:
/// `[gdn_pool | qsa_raw_k_rings | ple_conv_state | ple_ngram_ctx | draft window]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Qwen4RecurrentHostLayout {
    pub(super) gdn_bytes: usize,
    pub(super) qsa_rings_offset: usize,
    pub(super) qsa_rings_bytes: usize,
    pub(super) qsa_num_layers: usize,
    pub(super) qsa_ring_slot_bytes: usize,
    pub(super) ple_conv_offset: usize,
    pub(super) ple_conv_bytes: usize,
    pub(super) ple_ngram_offset: usize,
    pub(super) ple_ngram_bytes: usize,
    pub(super) total_bytes: usize,
}

impl Qwen4RecurrentHostLayout {
    #[inline]
    pub(super) fn new(
        gdn_bytes: usize,
        has_qsa_indexer: bool,
        num_qsa_rings: usize,
        qsa_ring_slot_bytes: usize,
        has_ple: bool,
        ple_conv_slot_bytes: usize,
    ) -> Self {
        let qsa_num_layers = if has_qsa_indexer { num_qsa_rings } else { 0 };
        let qsa_rings_offset = gdn_bytes;
        let qsa_rings_bytes = qsa_num_layers.saturating_mul(qsa_ring_slot_bytes);
        let ple_conv_offset = qsa_rings_offset.saturating_add(qsa_rings_bytes);
        let ple_conv_bytes = if has_ple { ple_conv_slot_bytes } else { 0 };
        let ple_ngram_offset = ple_conv_offset.saturating_add(ple_conv_bytes);
        let ple_ngram_bytes = if has_ple { PLE_NGRAM_SLOT_BYTES } else { 0 };
        let total_bytes = ple_ngram_offset.saturating_add(ple_ngram_bytes);
        Self {
            gdn_bytes,
            qsa_rings_offset,
            qsa_rings_bytes,
            qsa_num_layers,
            qsa_ring_slot_bytes,
            ple_conv_offset,
            ple_conv_bytes,
            ple_ngram_offset,
            ple_ngram_bytes,
            total_bytes,
        }
    }
}

/// Contiguous L2 CPU HiCache host-buffer byte layout for one Qwen4-MoE KV block:
/// `[kv_arena | qsa_k_idx_caches (if has_qsa_indexer) | paged draft KV (if unringed DF2 or MTP)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Qwen4KvBlockHostLayout {
    pub(super) kv_arena_bytes: usize,
    pub(super) qsa_idx_offset: usize,
    pub(super) qsa_idx_num_layers: usize,
    pub(super) qsa_idx_block_bytes: usize,
    pub(super) qsa_idx_bytes: usize,
    pub(super) draft_kv_offset: usize,
    pub(super) draft_kv_bytes: usize,
    pub(super) total_bytes: usize,
}

impl Qwen4KvBlockHostLayout {
    #[cfg(test)]
    #[inline]
    pub(super) fn new(
        kv_arena_bytes: usize,
        has_qsa_indexer: bool,
        num_qsa_idx_layers: usize,
        qsa_idx_block_bytes: usize,
    ) -> Self {
        Self::with_draft_kv(
            kv_arena_bytes,
            has_qsa_indexer,
            num_qsa_idx_layers,
            qsa_idx_block_bytes,
            0,
        )
    }

    #[inline]
    pub(super) fn with_draft_kv(
        kv_arena_bytes: usize,
        has_qsa_indexer: bool,
        num_qsa_idx_layers: usize,
        qsa_idx_block_bytes: usize,
        draft_kv_bytes: usize,
    ) -> Self {
        let qsa_idx_num_layers = if has_qsa_indexer {
            num_qsa_idx_layers
        } else {
            0
        };
        let qsa_idx_block_bytes = if qsa_idx_num_layers > 0 {
            qsa_idx_block_bytes
        } else {
            0
        };
        let qsa_idx_offset = kv_arena_bytes;
        let qsa_idx_bytes = qsa_idx_num_layers.saturating_mul(qsa_idx_block_bytes);
        let draft_kv_offset = qsa_idx_offset.saturating_add(qsa_idx_bytes);
        let total_bytes = draft_kv_offset.saturating_add(draft_kv_bytes);
        Self {
            kv_arena_bytes,
            qsa_idx_offset,
            qsa_idx_num_layers,
            qsa_idx_block_bytes,
            qsa_idx_bytes,
            draft_kv_offset,
            draft_kv_bytes,
            total_bytes,
        }
    }
}

#[path = "hicache_ple.rs"]
mod ple;
use ple::*;
impl Qwen4MoeRank {
    fn state_rings(&self) -> impl Iterator<Item = &DeviceBuffer> {
        self.shared
            .qsa_raw_k_rings
            .iter()
            .chain(self.shared.mtp.iter().flat_map(|mtp| &mtp.qsa_raw_k_rings))
    }

    #[inline]
    pub(super) fn recurrent_host_layout(&self) -> Qwen4RecurrentHostLayout {
        let sh = &self.shared;
        let (has_ple, ple_conv_slot_bytes) = match sh.ple.as_deref() {
            Some(ple) => (true, ple.conv_slot_bytes),
            None => (false, 0),
        };
        let mut layout = Qwen4RecurrentHostLayout::new(
            sh.gdn_pool.host_bytes_per_slot(),
            sh.has_qsa_indexer,
            self.state_rings().count(),
            sh.qsa_ring_slot_bytes,
            has_ple,
            ple_conv_slot_bytes,
        );
        layout.total_bytes += self.draft_snapshot_bytes();
        layout
    }

    #[inline]
    fn paged_draft_kv_bytes_per_block(&self) -> usize {
        if let Some(ref df) = self.dflash2
            && df.ring.is_none()
        {
            let s = &df.shared;
            let (data, scale) = crate::blocks::dflash2::ctx_kv::dflash2_paged_kv_block_strides(
                self.shared.kv_arena.block_size as usize,
                s.local_kv_heads as usize,
                s.head_dim as usize,
                s.kv_codec_kind,
            );
            return s.num_layers * 2 * (data + scale);
        }
        if let Some(ref mtp) = self.mtp {
            return mtp.shared.kv_arena.host_bytes_per_block();
        }
        0
    }

    pub(super) fn active_kv_host_bytes_impl(&self) -> usize {
        let sh = &self.shared;
        let draft = sh.mtp.as_ref().and_then(|m| m.tiered_kv.as_ref());
        if let Some(pages) = sh.tiered_kv.as_ref().and_then(|t| t.pages.as_ref()) {
            // Target and MTP share a single page-aligned allocation.
            return pages.registered_bytes();
        }
        let tiers = sh.tiered_kv.iter().chain(draft);
        if sh.tiered_kv.as_ref().is_some_and(|t| t.striped_history) {
            tiers.map(TieredKvShared::registered_bytes).sum()
        } else {
            tiers.map(TieredKvShared::host_bytes).sum()
        }
    }

    // During overflow a virtual draft block lives in RAM, not at its GPU slot number.
    fn active_draft_kv(&self) -> Option<(&TieredKvShared, &PagedKvArena)> {
        let mtp = &self.mtp.as_ref()?.shared;
        Some((mtp.active_tier()?, &mtp.kv_arena))
    }

    // Each TP rank stores its own index rows for every virtual block, including
    // those whose KV belongs to the other DCP rank. Move the draft rows too.
    fn block_indices(&self) -> impl Iterator<Item = &DeviceBuffer> {
        self.shared
            .k_idx_caches
            .iter()
            .chain(self.shared.mtp.iter().flat_map(|m| &m.k_idx_caches))
    }

    #[inline]
    pub(super) fn kv_block_host_layout(&self) -> Qwen4KvBlockHostLayout {
        let sh = &self.shared;
        Qwen4KvBlockHostLayout::with_draft_kv(
            sh.kv_arena.host_bytes_per_block(),
            sh.has_qsa_indexer,
            self.block_indices().count(),
            sh.qsa_index.block_bytes(),
            self.paged_draft_kv_bytes_per_block(),
        )
    }

    pub(super) fn kv_host_bytes_per_block_impl(&self) -> usize {
        self.kv_block_host_layout().total_bytes
    }

    // A striped slot starts at this block's index. Both owners' index
    // rows precede one local body. Only the owner copies the actual KV.
    fn history_offsets(&self, layout: &mut Qwen4KvBlockHostLayout, draft: bool) -> Result<usize> {
        let sh = &self.shared;
        let Some(tier) = sh.tiered_kv.as_ref().filter(|t| t.striped_history) else {
            return Ok(0);
        };
        anyhow::ensure!(
            draft && tier.is_overflow_active(),
            "striped history needs active RAM"
        );
        let body = (sh.kv_arena.dcp_size - sh.kv_arena.dcp_rank) * layout.qsa_idx_bytes;
        layout.qsa_idx_offset = 0;
        layout.draft_kv_offset = body + tier.host_bytes_per_virtual_block();
        Ok(body)
    }

    fn validate_kv_block_qsa(
        &self,
        op_name: &str,
        block_id: usize,
        layout: &Qwen4KvBlockHostLayout,
    ) -> Result<()> {
        let usable = self.usable_kv_blocks_impl();
        if block_id >= usable {
            bail!("Qwen4MoeRank::{op_name}: block_id {block_id} >= usable_blocks {usable}");
        }
        let idx_end = (block_id + 1).saturating_mul(layout.qsa_idx_block_bytes);
        for (li, k_idx) in self
            .block_indices()
            .take(layout.qsa_idx_num_layers)
            .enumerate()
        {
            if idx_end > k_idx.len() {
                bail!(
                    "Qwen4MoeRank::{op_name}: k_idx_caches[{li}] len {} < required {idx_end}",
                    k_idx.len()
                );
            }
        }
        Ok(())
    }

    pub(super) fn evict_kv_blocks_batch_to_host_async_impl(
        &self,
        ops: &[(usize, HostMutPtr)],
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if ops.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let sh = &self.shared;
        let mut layout = self.kv_block_host_layout();
        let draft = self.active_draft_kv();
        let body = self.history_offsets(&mut layout, draft.is_some())?;
        let mut total_bytes = 0usize;
        if let Some(ref tkv) = sh.tiered_kv
            && tkv.is_overflow_active()
        {
            // Sync `dma_stream` (which already waits on `compute_ready_ev`) AND
            // `write_behind_stream` before CPU reads from `tkv.host_layers`.
            ops_mem::stream_sync(dma_stream)?;
            if let Some(ref sc_tkv) = self.tiered_scratch {
                sc_tkv.sync_write_behind()?;
            }
            if let Some(pages) = &tkv.pages {
                pages.save(ops, dma_stream)?;
            } else {
                for &(block_id, dst_host_buf) in ops {
                    self.validate_kv_block_qsa("evict_kv_blocks_batch", block_id, &layout)?;
                    if dst_host_buf.is_null() {
                        bail!("Qwen4MoeRank::evict_kv_blocks_batch: dst_host_buf is null");
                    }
                    total_bytes += tkv
                        .copy_virtual_block_host_to_prefix(block_id, dst_host_buf.byte_add(body))?;
                    if let Some((tier, _)) = draft {
                        total_bytes += tier.copy_virtual_block_host_to_prefix(
                            block_id,
                            dst_host_buf.byte_add(layout.draft_kv_offset),
                        )?;
                    }
                }
            }
        } else {
            total_bytes += sh
                .kv_arena
                .evict_blocks_batch_to_host_async(ops, dma_stream, done_event)?;
        }
        if layout.qsa_idx_bytes > 0 {
            for &(block_id, dst_host_buf) in ops {
                self.validate_kv_block_qsa("evict_kv_blocks_batch", block_id, &layout)?;
                let idx_dev_off = block_id * layout.qsa_idx_block_bytes;
                for (li, k_idx) in self.block_indices().enumerate() {
                    let host_off = layout.qsa_idx_offset + li * layout.qsa_idx_block_bytes;
                    ops_mem::memcpy_d2h_host_async(
                        dst_host_buf.byte_add(host_off),
                        DevicePtr::from_buf_offset(k_idx, idx_dev_off),
                        layout.qsa_idx_block_bytes,
                        dma_stream,
                    )?;
                }
                total_bytes += layout.qsa_idx_bytes;
            }
        }
        if layout.draft_kv_bytes > 0 && draft.is_none() {
            if let Some(ref df) = self.dflash2
                && df.ring.is_none()
            {
                let s = &df.shared;
                let bs = sh.kv_arena.block_size as usize;
                let (_, df_scale_off, _) = super::buffers::df_kv_buffer_layout(
                    s.kv_blocks,
                    bs,
                    s.local_kv_heads as usize,
                    s.head_dim as usize,
                    s.kv_codec_kind,
                );
                let (data, scale) = crate::blocks::dflash2::ctx_kv::dflash2_paged_kv_block_strides(
                    bs,
                    s.local_kv_heads as usize,
                    s.head_dim as usize,
                    s.kv_codec_kind,
                );
                for &(block_id, dst_host_buf) in ops {
                    total_bytes +=
                        crate::blocks::dflash2::ctx_kv::evict_dflash2_paged_kv_block_async(
                            &s.k_caches,
                            &s.v_caches,
                            block_id,
                            data,
                            df_scale_off,
                            scale,
                            dst_host_buf.byte_add(layout.draft_kv_offset),
                            dma_stream,
                        )?;
                }
            } else if let Some(ref mtp) = self.mtp {
                let mtp_ops: Vec<(usize, HostMutPtr)> = ops
                    .iter()
                    .map(|&(bid, dst)| (bid, dst.byte_add(layout.draft_kv_offset)))
                    .collect();
                total_bytes += mtp
                    .shared
                    .kv_arena
                    .evict_blocks_batch_to_host_async(&mtp_ops, dma_stream, done_event)?;
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(total_bytes)
    }

    pub(super) fn prefetch_kv_blocks_batch_from_host_async_impl(
        &self,
        ops: &[(HostPtr, usize)],
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if ops.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let sh = &self.shared;
        let mut layout = self.kv_block_host_layout();
        let draft = self.active_draft_kv();
        let body = self.history_offsets(&mut layout, draft.is_some())?;
        let mut total_bytes = 0usize;
        if let Some(ref tkv) = sh.tiered_kv
            && tkv.is_overflow_active()
        {
            // Wait for prior compute/evict GPU work before CPU overwrites `tkv.host_layers`.
            ops_mem::stream_sync(dma_stream)?;
            if let Some(ref sc_tkv) = self.tiered_scratch {
                sc_tkv.sync_write_behind()?;
            }
            let mut restored_ids = Vec::with_capacity(ops.len());
            if let Some(pages) = &tkv.pages {
                pages.restore(ops, dma_stream)?;
                restored_ids.extend(ops.iter().map(|&(_, vb)| vb as i32));
            } else {
                for &(src_host_buf, block_id) in ops {
                    self.validate_kv_block_qsa("prefetch_kv_blocks_batch", block_id, &layout)?;
                    if src_host_buf.is_null() {
                        bail!("Qwen4MoeRank::prefetch_kv_blocks_batch: src_host_buf is null");
                    }
                    total_bytes += tkv
                        .copy_prefix_to_virtual_block_host(src_host_buf.byte_add(body), block_id)?;
                    if let Some((tier, _)) = draft {
                        total_bytes += tier.copy_prefix_to_virtual_block_host(
                            src_host_buf.byte_add(layout.draft_kv_offset),
                            block_id,
                        )?;
                    }
                    restored_ids.push(block_id as i32);
                }
            }
            tkv.invalidate_virtual_blocks(&sh.kv_arena, &restored_ids, dma_stream)?;
            if let Some((tier, arena)) = draft {
                tier.invalidate_virtual_blocks(arena, &restored_ids, dma_stream)?;
            }
        } else {
            total_bytes += sh
                .kv_arena
                .prefetch_blocks_batch_from_host_async(ops, dma_stream, done_event)?;
        }
        if layout.qsa_idx_bytes > 0 {
            for &(src_host_buf, block_id) in ops {
                self.validate_kv_block_qsa("prefetch_kv_blocks_batch", block_id, &layout)?;
                let idx_dev_off = block_id * layout.qsa_idx_block_bytes;
                for (li, k_idx) in self.block_indices().enumerate() {
                    let host_off = layout.qsa_idx_offset + li * layout.qsa_idx_block_bytes;
                    ops_mem::memcpy_h2d_host_async(
                        DeviceMutPtr::from_buf_offset(k_idx, idx_dev_off),
                        src_host_buf.byte_add(host_off),
                        layout.qsa_idx_block_bytes,
                        dma_stream,
                    )?;
                }
                total_bytes += layout.qsa_idx_bytes;
            }
        }
        if layout.draft_kv_bytes > 0 && draft.is_none() {
            if let Some(ref df) = self.dflash2
                && df.ring.is_none()
            {
                let s = &df.shared;
                let bs = sh.kv_arena.block_size as usize;
                let (_, df_scale_off, _) = super::buffers::df_kv_buffer_layout(
                    s.kv_blocks,
                    bs,
                    s.local_kv_heads as usize,
                    s.head_dim as usize,
                    s.kv_codec_kind,
                );
                let (data, scale) = crate::blocks::dflash2::ctx_kv::dflash2_paged_kv_block_strides(
                    bs,
                    s.local_kv_heads as usize,
                    s.head_dim as usize,
                    s.kv_codec_kind,
                );
                for &(src_host_buf, block_id) in ops {
                    total_bytes +=
                        crate::blocks::dflash2::ctx_kv::prefetch_dflash2_paged_kv_block_async(
                            &s.k_caches,
                            &s.v_caches,
                            src_host_buf.byte_add(layout.draft_kv_offset),
                            block_id,
                            data,
                            df_scale_off,
                            scale,
                            dma_stream,
                        )?;
                }
            } else if let Some(ref mtp) = self.mtp {
                let mtp_ops: Vec<(HostPtr, usize)> = ops
                    .iter()
                    .map(|&(src, bid)| (src.byte_add(layout.draft_kv_offset), bid))
                    .collect();
                total_bytes += mtp
                    .shared
                    .kv_arena
                    .prefetch_blocks_batch_from_host_async(&mtp_ops, dma_stream, done_event)?;
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(total_bytes)
    }

    pub(super) fn evict_kv_block_to_host_async_impl(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.evict_kv_blocks_batch_to_host_async_impl(
            &[(block_id, dst_host_buf)],
            dma_stream,
            done_event,
        )
    }

    pub(super) fn prefetch_kv_block_from_host_async_impl(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.prefetch_kv_blocks_batch_from_host_async_impl(
            &[(src_host_buf, block_id)],
            dma_stream,
            done_event,
        )
    }

    #[inline]
    pub(super) fn gdn_host_bytes_per_slot_impl(&self) -> usize {
        self.recurrent_host_layout().total_bytes
    }

    fn validate_recurrent_slot(
        &self,
        op_name: &str,
        slot: usize,
        layout: &Qwen4RecurrentHostLayout,
    ) -> Result<Option<usize>> {
        let sh = &self.shared;
        if slot >= sh.gdn_pool.total_slots {
            bail!(
                "Qwen4MoeRank::{op_name}: slot {slot} >= total_slots {}",
                sh.gdn_pool.total_slots
            );
        }
        let slot_i32 = i32::try_from(slot)
            .map_err(|_| anyhow::anyhow!("Qwen4MoeRank::{op_name}: slot {slot} overflows i32"))?;

        let phys_opt = if layout.gdn_bytes > 0 {
            let phys = sh.gdn_pool.translate_slot(slot_i32);
            if phys < 0 || (phys as usize) >= sh.gdn_pool.phys_total_slots {
                bail!(
                    "Qwen4MoeRank::{op_name}: slot {slot} (phys {phys}) >= phys_total_slots {}",
                    sh.gdn_pool.phys_total_slots
                );
            }
            let phys_u = phys as usize;
            let conv_end = (phys_u + 1).saturating_mul(sh.gdn_pool.conv_slot_bytes);
            let ssm_end = (phys_u + 1).saturating_mul(sh.gdn_pool.ssm_slot_bytes);
            for (li, gl) in sh.gdn_pool.layers.iter().enumerate() {
                if conv_end > gl.conv_state.len() || ssm_end > gl.ssm_state.len() {
                    bail!(
                        "Qwen4MoeRank::{op_name}: GDN layer {li} buffer too small \
                         for phys slot {phys_u}"
                    );
                }
            }
            Some(phys_u)
        } else {
            None
        };

        if layout.qsa_rings_bytes > 0 {
            let ring_end = (slot + 1).saturating_mul(layout.qsa_ring_slot_bytes);
            for (li, ring) in self.state_rings().take(layout.qsa_num_layers).enumerate() {
                if ring_end > ring.len() {
                    bail!(
                        "Qwen4MoeRank::{op_name}: qsa_raw_k_rings[{li}] len {} < {ring_end}",
                        ring.len()
                    );
                }
            }
        }

        if let Some(ple) = sh.ple.as_deref() {
            let conv_end = (slot + 1).saturating_mul(layout.ple_conv_bytes);
            if conv_end > ple.conv_state.len() {
                bail!(
                    "Qwen4MoeRank::{op_name}: ple.conv_state len {} < required {conv_end}",
                    ple.conv_state.len()
                );
            }
            if slot >= ple.ngram_ctx.len() {
                bail!(
                    "Qwen4MoeRank::{op_name}: slot {slot} >= ple.ngram_ctx.len() {}",
                    ple.ngram_ctx.len()
                );
            }
        }

        Ok(phys_opt)
    }

    pub(super) fn evict_gdn_slot_to_host_async_impl(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let sh = &self.shared;
        let layout = self.recurrent_host_layout();
        let phys_opt =
            self.validate_recurrent_slot("evict_gdn_slot_to_host_async", slot, &layout)?;
        if layout.total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if dst_host_buf.is_null() {
            bail!("Qwen4MoeRank::evict_gdn_slot_to_host_async: dst_host_buf is null");
        }

        let mut gdn_off = 0usize;
        if let Some(phys_u) = phys_opt {
            let conv_off = phys_u * sh.gdn_pool.conv_slot_bytes;
            let ssm_off = phys_u * sh.gdn_pool.ssm_slot_bytes;
            for gl in &sh.gdn_pool.layers {
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(gdn_off),
                    DevicePtr::from_buf_offset(&gl.conv_state, conv_off),
                    sh.gdn_pool.conv_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.conv_slot_bytes;
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(gdn_off),
                    DevicePtr::from_buf_offset(&gl.ssm_state, ssm_off),
                    sh.gdn_pool.ssm_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.ssm_slot_bytes;
            }
        }
        if gdn_off != layout.gdn_bytes {
            bail!(
                "Qwen4MoeRank::evict_gdn_slot_to_host_async: GDN byte mismatch ({gdn_off} != {})",
                layout.gdn_bytes
            );
        }

        if layout.qsa_rings_bytes > 0 {
            let ring_off = slot * layout.qsa_ring_slot_bytes;
            for (li, ring) in self.state_rings().take(layout.qsa_num_layers).enumerate() {
                let host_off = layout.qsa_rings_offset + li * layout.qsa_ring_slot_bytes;
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(host_off),
                    DevicePtr::from_buf_offset(ring, ring_off),
                    layout.qsa_ring_slot_bytes,
                    dma_stream,
                )?;
            }
        }

        if let Some(ple) = sh.ple.as_deref() {
            let conv_off = slot * layout.ple_conv_bytes;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(layout.ple_conv_offset),
                DevicePtr::from_buf_offset(&ple.conv_state, conv_off),
                layout.ple_conv_bytes,
                dma_stream,
            )?;
            if slot >= ple.ngram_ctx.len() {
                bail!(
                    "Qwen4MoeRank::evict_gdn_slot_to_host_async: slot {slot} >= ngram_ctx len {}",
                    ple.ngram_ctx.len()
                );
            }
            debug_assert_eq!(layout.ple_ngram_bytes, PLE_NGRAM_SLOT_BYTES);
            write_ngram_ctx_to_host(
                dst_host_buf,
                layout.ple_ngram_offset,
                ple.ctx_at(slot as i32),
            );
        }

        self.draft_host_copy(
            slot,
            layout.total_bytes,
            Some(dst_host_buf),
            None,
            dma_stream,
        )?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(layout.total_bytes)
    }

    pub(super) fn prefetch_gdn_slot_from_host_async_impl(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let sh = &self.shared;
        let layout = self.recurrent_host_layout();
        let phys_opt =
            self.validate_recurrent_slot("prefetch_gdn_slot_from_host_async", slot, &layout)?;
        if layout.total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if src_host_buf.is_null() {
            bail!("Qwen4MoeRank::prefetch_gdn_slot_from_host_async: src_host_buf is null");
        }

        let mut gdn_off = 0usize;
        if let Some(phys_u) = phys_opt {
            let conv_off = phys_u * sh.gdn_pool.conv_slot_bytes;
            let ssm_off = phys_u * sh.gdn_pool.ssm_slot_bytes;
            for gl in &sh.gdn_pool.layers {
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&gl.conv_state, conv_off),
                    src_host_buf.byte_add(gdn_off),
                    sh.gdn_pool.conv_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.conv_slot_bytes;
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&gl.ssm_state, ssm_off),
                    src_host_buf.byte_add(gdn_off),
                    sh.gdn_pool.ssm_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.ssm_slot_bytes;
            }
        }
        if gdn_off != layout.gdn_bytes {
            bail!(
                "Qwen4MoeRank::prefetch_gdn_slot_from_host_async: GDN byte mismatch \
                 ({gdn_off} != {})",
                layout.gdn_bytes
            );
        }

        if layout.qsa_rings_bytes > 0 {
            let ring_off = slot * layout.qsa_ring_slot_bytes;
            for (li, ring) in self.state_rings().take(layout.qsa_num_layers).enumerate() {
                let host_off = layout.qsa_rings_offset + li * layout.qsa_ring_slot_bytes;
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(ring, ring_off),
                    src_host_buf.byte_add(host_off),
                    layout.qsa_ring_slot_bytes,
                    dma_stream,
                )?;
            }
        }

        if let Some(ple) = sh.ple.as_deref() {
            let conv_off = slot * layout.ple_conv_bytes;
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(&ple.conv_state, conv_off),
                src_host_buf.byte_add(layout.ple_conv_offset),
                layout.ple_conv_bytes,
                dma_stream,
            )?;
            if layout.ple_ngram_bytes != PLE_NGRAM_SLOT_BYTES {
                bail!(
                    "Qwen4MoeRank::prefetch_gdn_slot_from_host_async: PLE ngram byte mismatch \
                     ({} != {PLE_NGRAM_SLOT_BYTES})",
                    layout.ple_ngram_bytes
                );
            }
            let restored_ctx = read_ngram_ctx_from_host(src_host_buf, layout.ple_ngram_offset)?;
            if slot >= ple.ngram_ctx.len() {
                bail!(
                    "Qwen4MoeRank::prefetch_gdn_slot: slot {slot} >= ngram_ctx len {}",
                    ple.ngram_ctx.len()
                );
            }
            ple.set_ctx(slot as i32, restored_ctx);
        }

        self.draft_host_copy(
            slot,
            layout.total_bytes,
            None,
            Some(src_host_buf),
            dma_stream,
        )?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(layout.total_bytes)
    }
}

#[cfg(test)]
#[path = "hicache_tests.rs"]
mod tests;

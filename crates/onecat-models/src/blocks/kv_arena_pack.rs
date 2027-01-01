// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Batched `page_first` GPU Gather/Scatter Packer for `PagedKvArena` L2 HiCache DMA.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream,
    OnecatTieredKvPackDesc, Session,
};

use super::PagedKvArena;

const MAX_PAGE_FIRST_BATCH: usize = 64;
const TARGET_PAGE_FIRST_STAGING_BYTES: usize = 8 * 1024 * 1024;

/// Reusable GPU staging arena for batched `page_first` L2 HiCache DMA across all layers.
/// Replaces `4 * L * B` tiny `cudaMemcpyAsync` calls with one SM70 gather/scatter kernel
/// (`onecat_tiered_kv_pack_blocks`) plus coalesced contiguous PCIe DMA.
pub struct KvPageFirstPacker {
    max_batch_blocks: usize,
    host_block_bytes: usize,
    d_layer_k_ptrs: DeviceBuffer,
    d_layer_v_ptrs: DeviceBuffer,
    d_layer_ks_ptrs: Option<DeviceBuffer>,
    d_layer_vs_ptrs: Option<DeviceBuffer>,
    d_phys_block_ids: DeviceBuffer,
    d_staging: DeviceBuffer,
}

impl PagedKvArena {
    /// Lazily initializes the reusable GPU `page_first` gather/scatter staging arena used by
    /// batched HiCache L2 evict/prefetch DMA. Safe to call once when `--hicache-gb > 0`.
    pub fn init_page_first_packer(&self, sess: &Session, stream: OnecatStream) -> Result<()> {
        if self.packer.get().is_some()
            || self.layers.is_empty()
            || self.data_bytes_per_block == 0
            || !self.data_bytes_per_block.is_multiple_of(16)
            || !self.scale_bytes_per_block.is_multiple_of(16)
            || self.v_data_bytes_per_block == 0
            || !self.v_data_bytes_per_block.is_multiple_of(16)
            || !self.v_scale_bytes_per_block.is_multiple_of(16)
        {
            return Ok(());
        }
        let host_block_bytes = self.host_bytes_per_block();
        if host_block_bytes == 0 {
            return Ok(());
        }
        let max_batch_blocks =
            (TARGET_PAGE_FIRST_STAGING_BYTES / host_block_bytes).clamp(4, MAX_PAGE_FIRST_BATCH);
        let num_layers = self.layers.len();
        let k_addrs: Vec<u64> = self
            .layers
            .iter()
            .map(|l| DevicePtr::from_buf(&l.k_cache).as_u64())
            .collect();
        let v_addrs: Vec<u64> = self
            .layers
            .iter()
            .map(|l| DevicePtr::from_buf(&l.v_cache).as_u64())
            .collect();
        let d_layer_k_ptrs = sess.alloc_buffer(num_layers * 8)?;
        let d_layer_v_ptrs = sess.alloc_buffer(num_layers * 8)?;
        d_layer_k_ptrs.copy_from_host_slice(&k_addrs, stream)?;
        d_layer_v_ptrs.copy_from_host_slice(&v_addrs, stream)?;
        let (d_layer_ks_ptrs, d_layer_vs_ptrs) =
            if self.scale_bytes_per_block > 0 || self.v_scale_bytes_per_block > 0 {
                let ks_addrs: Vec<u64> = self
                    .layers
                    .iter()
                    .map(|l| DevicePtr::from_opt_buf(l.k_scales.as_ref()).as_u64())
                    .collect();
                let vs_addrs: Vec<u64> = self
                    .layers
                    .iter()
                    .map(|l| DevicePtr::from_opt_buf(l.v_scales.as_ref()).as_u64())
                    .collect();
                let ks_buf = sess.alloc_buffer(num_layers * 8)?;
                let vs_buf = sess.alloc_buffer(num_layers * 8)?;
                ks_buf.copy_from_host_slice(&ks_addrs, stream)?;
                vs_buf.copy_from_host_slice(&vs_addrs, stream)?;
                (Some(ks_buf), Some(vs_buf))
            } else {
                (None, None)
            };
        let d_phys_block_ids = sess.alloc_zeroed(max_batch_blocks * 4, stream)?;
        let d_staging = sess.alloc_buffer(max_batch_blocks * host_block_bytes)?;
        let _ = self.packer.set(KvPageFirstPacker {
            max_batch_blocks,
            host_block_bytes,
            d_layer_k_ptrs,
            d_layer_v_ptrs,
            d_layer_ks_ptrs,
            d_layer_vs_ptrs,
            d_phys_block_ids,
            d_staging,
        });
        Ok(())
    }

    #[inline]
    pub fn has_page_first_packer(&self) -> bool {
        self.packer.get().is_some()
    }

    /// Batched `page_first` L1->L2 async eviction for all layers in `ops` (`(block_id, dst_host)`).
    /// Gathers blocks into contiguous GPU staging via `onecat_tiered_kv_pack_blocks`, coalesces
    /// adjacent host buffers into bulk PCIe D2H transfers, and records `done_event` once.
    pub fn evict_blocks_batch_to_host_async(
        &self,
        ops: &[(usize, HostMutPtr)],
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if ops.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let Some(packer) = self.packer.get() else {
            let mut total = 0usize;
            for &(block_id, dst) in ops {
                total += self.evict_block_to_host_async(block_id, dst, dma_stream, done_event)?;
            }
            return Ok(total);
        };
        let mut owned: Vec<(i32, HostMutPtr)> = Vec::with_capacity(ops.len());
        for &(block_id, dst) in ops {
            if block_id >= self.usable_blocks {
                bail!(
                    "KvArena::evict_blocks_batch_to_host_async: block_id {block_id} >= usable {}",
                    self.usable_blocks
                );
            }
            if dst.is_null() {
                bail!("KvArena::evict_blocks_batch_to_host_async: dst_host_buf is null");
            }
            if let Some(pb) = self.virtual_to_phys_block(block_id) {
                owned.push((pb as i32, dst));
            }
        }
        if owned.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let block_bytes = packer.host_block_bytes;
        let mut phys_ids = [0i32; MAX_PAGE_FIRST_BATCH];
        let mut total_bytes = 0usize;
        for chunk in owned.chunks(packer.max_batch_blocks) {
            let n = chunk.len();
            for (i, &(pb, _)) in chunk.iter().enumerate() {
                phys_ids[i] = pb;
            }
            packer
                .d_phys_block_ids
                .copy_from_host_slice(&phys_ids[..n], dma_stream)?;
            ops_attn::tiered_kv_pack_blocks(
                &OnecatTieredKvPackDesc {
                    host_page_ptrs: std::ptr::null(),
                    host_layer_offset: 0,
                    layer_k_ptrs: packer.d_layer_k_ptrs.as_ptr() as *const *mut c_void,
                    layer_v_ptrs: packer.d_layer_v_ptrs.as_ptr() as *const *mut c_void,
                    layer_ks_ptrs: packer
                        .d_layer_ks_ptrs
                        .as_ref()
                        .map_or(ptr::null(), |b| b.as_ptr() as *const *mut c_void),
                    layer_vs_ptrs: packer
                        .d_layer_vs_ptrs
                        .as_ref()
                        .map_or(ptr::null(), |b| b.as_ptr() as *const *mut c_void),
                    phys_block_ids: packer.d_phys_block_ids.as_ptr() as *const i32,
                    packed_staging: packer.d_staging.as_mut_ptr(),
                    num_blocks: n as i32,
                    num_layers: self.layers.len() as i32,
                    data_bytes_per_block: self.data_bytes_per_block as i32,
                    scale_bytes_per_block: self.scale_bytes_per_block as i32,
                    v_data_bytes_per_block: self.v_data_bytes_per_block as i32,
                    v_scale_bytes_per_block: self.v_scale_bytes_per_block as i32,
                    pack_to_staging: 1,
                },
                dma_stream,
            )?;
            let mut i = 0usize;
            while i < n {
                let base_addr = chunk[i].1.as_u64();
                let mut run = 1usize;
                while i + run < n
                    && chunk[i + run].1.as_u64()
                        == base_addr.wrapping_add((run * block_bytes) as u64)
                {
                    run += 1;
                }
                let run_bytes = run * block_bytes;
                ops_mem::memcpy_d2h_host_async(
                    chunk[i].1,
                    DevicePtr::from_buf_offset(&packer.d_staging, i * block_bytes),
                    run_bytes,
                    dma_stream,
                )?;
                total_bytes += run_bytes;
                i += run;
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(total_bytes)
    }

    /// Batched `page_first` L2->L1 async prefetch for all layers in `ops` (`(src_host, block_id)`).
    /// Coalesces adjacent host reads into bulk PCIe H2D staging transfers, scatters across all
    /// layers in one SM70 kernel launch, and records `done_event` once.
    pub fn prefetch_blocks_batch_from_host_async(
        &self,
        ops: &[(HostPtr, usize)],
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if ops.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let Some(packer) = self.packer.get() else {
            let mut total = 0usize;
            for &(src, block_id) in ops {
                total +=
                    self.prefetch_block_from_host_async(src, block_id, dma_stream, done_event)?;
            }
            return Ok(total);
        };
        let mut owned: Vec<(HostPtr, i32)> = Vec::with_capacity(ops.len());
        for &(src, block_id) in ops {
            if block_id >= self.usable_blocks {
                bail!(
                    "KvArena::prefetch_blocks_batch_from_host_async: block_id {block_id} >= usable {}",
                    self.usable_blocks
                );
            }
            if src.is_null() {
                bail!("KvArena::prefetch_blocks_batch_from_host_async: src_host_buf is null");
            }
            if let Some(pb) = self.virtual_to_phys_block(block_id) {
                owned.push((src, pb as i32));
            }
        }
        if owned.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let block_bytes = packer.host_block_bytes;
        let mut phys_ids = [0i32; MAX_PAGE_FIRST_BATCH];
        let mut total_bytes = 0usize;
        for chunk in owned.chunks(packer.max_batch_blocks) {
            let n = chunk.len();
            for (i, &(_, pb)) in chunk.iter().enumerate() {
                phys_ids[i] = pb;
            }
            packer
                .d_phys_block_ids
                .copy_from_host_slice(&phys_ids[..n], dma_stream)?;
            let mut i = 0usize;
            while i < n {
                let base_addr = chunk[i].0.as_u64();
                let mut run = 1usize;
                while i + run < n
                    && chunk[i + run].0.as_u64()
                        == base_addr.wrapping_add((run * block_bytes) as u64)
                {
                    run += 1;
                }
                let run_bytes = run * block_bytes;
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&packer.d_staging, i * block_bytes),
                    chunk[i].0,
                    run_bytes,
                    dma_stream,
                )?;
                total_bytes += run_bytes;
                i += run;
            }
            ops_attn::tiered_kv_pack_blocks(
                &OnecatTieredKvPackDesc {
                    host_page_ptrs: std::ptr::null(),
                    host_layer_offset: 0,
                    layer_k_ptrs: packer.d_layer_k_ptrs.as_ptr() as *const *mut c_void,
                    layer_v_ptrs: packer.d_layer_v_ptrs.as_ptr() as *const *mut c_void,
                    layer_ks_ptrs: packer
                        .d_layer_ks_ptrs
                        .as_ref()
                        .map_or(ptr::null(), |b| b.as_ptr() as *const *mut c_void),
                    layer_vs_ptrs: packer
                        .d_layer_vs_ptrs
                        .as_ref()
                        .map_or(ptr::null(), |b| b.as_ptr() as *const *mut c_void),
                    phys_block_ids: packer.d_phys_block_ids.as_ptr() as *const i32,
                    packed_staging: packer.d_staging.as_mut_ptr(),
                    num_blocks: n as i32,
                    num_layers: self.layers.len() as i32,
                    data_bytes_per_block: self.data_bytes_per_block as i32,
                    scale_bytes_per_block: self.scale_bytes_per_block as i32,
                    v_data_bytes_per_block: self.v_data_bytes_per_block as i32,
                    v_scale_bytes_per_block: self.v_scale_bytes_per_block as i32,
                    pack_to_staging: 0,
                },
                dma_stream,
            )?;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(total_bytes)
    }
}

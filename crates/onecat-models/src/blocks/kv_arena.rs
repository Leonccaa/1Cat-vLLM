// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Shared Paged KV Cache Arena (`PagedKvArena`) with Stage-3 L2 HiCache hooks.

use std::ptr;
use std::sync::OnceLock;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatKvCodec, OnecatStream,
    Session,
};
use onecat_plan::KvCodecKind;

#[path = "kv_arena_pack.rs"]
mod pack;
pub use pack::KvPageFirstPacker;

/// Delegates the 6 `ModelRunner` L2 HiCache KV methods (including batched `page_first` DMA)
/// directly to a runner's `PagedKvArena` field (e.g. `kv_arena` or `shared.kv_arena`).
#[macro_export]
macro_rules! delegate_kv_arena_hicache {
    ($($field:ident).+) => {
        $crate::delegate_kv_arena_hicache!($($field).+; extra_init = |_this, _sess, _stream| Ok(()));
    };
    ($($field:ident).+; extra_init = |$this:ident, $sess:ident, $stream:ident| $extra:expr) => {
        #[inline]
        fn kv_host_bytes_per_block(&self) -> usize {
            self.$($field).+.host_bytes_per_block()
        }
        fn init_hicache_packer(
            &mut self,
            sess: &onecat_ops::Session,
            stream: onecat_ops::OnecatStream,
        ) -> anyhow::Result<()> {
            self.$($field).+.init_page_first_packer(sess, stream)?;
            let $this = &*self;
            let $sess = sess;
            let $stream = stream;
            $extra
        }
        fn evict_kv_block_to_host_async(
            &self,
            block_id: usize,
            dst_host_buf: onecat_ops::HostMutPtr,
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            self.$($field).+.evict_block_to_host_async(
                block_id,
                dst_host_buf,
                dma_stream,
                done_event,
            )
        }
        fn prefetch_kv_block_from_host_async(
            &self,
            src_host_buf: onecat_ops::HostPtr,
            block_id: usize,
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            self.$($field).+.prefetch_block_from_host_async(
                src_host_buf,
                block_id,
                dma_stream,
                done_event,
            )
        }
        fn evict_kv_blocks_batch_to_host_async(
            &self,
            ops: &[(usize, onecat_ops::HostMutPtr)],
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            self.$($field).+.evict_blocks_batch_to_host_async(ops, dma_stream, done_event)
        }
        fn prefetch_kv_blocks_batch_from_host_async(
            &self,
            ops: &[(onecat_ops::HostPtr, usize)],
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            self.$($field).+.prefetch_blocks_batch_from_host_async(ops, dma_stream, done_event)
        }
    };
    ($($field:ident).+; draft_bytes = |$tb:ident| $db:expr, draft_evict = |$te:ident, $be:ident, $dst:ident, $ste:ident| $de:expr, draft_prefetch = |$tp:ident, $src:ident, $bp:ident, $stp:ident| $dp:expr, extra_init = |$ti:ident, $si:ident, $sti:ident| $extra:expr) => {
        #[inline]
        fn kv_host_bytes_per_block(&self) -> usize {
            let $tb = self;
            let draft_b: usize = $db;
            self.$($field).+.host_bytes_per_block().saturating_add(draft_b)
        }
        fn init_hicache_packer(
            &mut self,
            sess: &onecat_ops::Session,
            stream: onecat_ops::OnecatStream,
        ) -> anyhow::Result<()> {
            self.$($field).+.init_page_first_packer(sess, stream)?;
            let $ti = &*self;
            let $si = sess;
            let $sti = stream;
            $extra
        }
        fn evict_kv_block_to_host_async(
            &self,
            block_id: usize,
            dst_host_buf: onecat_ops::HostMutPtr,
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            self.evict_kv_blocks_batch_to_host_async(&[(block_id, dst_host_buf)], dma_stream, done_event)
        }
        fn prefetch_kv_block_from_host_async(
            &self,
            src_host_buf: onecat_ops::HostPtr,
            block_id: usize,
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            self.prefetch_kv_blocks_batch_from_host_async(&[(src_host_buf, block_id)], dma_stream, done_event)
        }
        fn evict_kv_blocks_batch_to_host_async(
            &self,
            ops: &[(usize, onecat_ops::HostMutPtr)],
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            let mut total = self.$($field).+.evict_blocks_batch_to_host_async(ops, dma_stream, done_event)?;
            let $tb = self;
            let draft_b: usize = $db;
            if draft_b > 0 {
                let base_off = self.$($field).+.host_bytes_per_block();
                let $te = self;
                let $ste = dma_stream;
                for &(block_id, dst_host_buf) in ops {
                    let $be = block_id;
                    let $dst = dst_host_buf.byte_add(base_off);
                    let added: usize = $de?;
                    total += added;
                }
                onecat_ops::mem::event_record(done_event, dma_stream)?;
            }
            Ok(total)
        }
        fn prefetch_kv_blocks_batch_from_host_async(
            &self,
            ops: &[(onecat_ops::HostPtr, usize)],
            dma_stream: onecat_ops::OnecatStream,
            done_event: &onecat_ops::Event,
        ) -> anyhow::Result<usize> {
            let mut total = self.$($field).+.prefetch_blocks_batch_from_host_async(ops, dma_stream, done_event)?;
            let $tb = self;
            let draft_b: usize = $db;
            if draft_b > 0 {
                let base_off = self.$($field).+.host_bytes_per_block();
                let $tp = self;
                let $stp = dma_stream;
                for &(src_host_buf, block_id) in ops {
                    let $src = src_host_buf.byte_add(base_off);
                    let $bp = block_id;
                    let added: usize = $dp?;
                    total += added;
                }
                onecat_ops::mem::event_record(done_event, dma_stream)?;
            }
            Ok(total)
        }
    };
}

/// Device storage for one full-attention layer's paged K/V cache (and optional quant scales).
pub struct KvLayerStorage {
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
    pub k_scales: Option<DeviceBuffer>,
    pub v_scales: Option<DeviceBuffer>,
}

impl KvLayerStorage {
    /// Allocates zero-initialized K/V data and optional scale buffers for one layer.
    pub fn alloc(
        sess: &Session,
        kv_data_bytes: usize,
        kv_scale_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let k_cache = sess.alloc_zeroed(kv_data_bytes, stream)?;
        let v_cache = sess.alloc_zeroed(kv_data_bytes, stream)?;
        let (k_scales, v_scales) = if kv_scale_bytes > 0 {
            (
                Some(sess.alloc_zeroed(kv_scale_bytes, stream)?),
                Some(sess.alloc_zeroed(kv_scale_bytes, stream)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        })
    }

    #[inline]
    pub fn k_scales_ptr(&self) -> *const std::ffi::c_void {
        self.k_scales
            .as_ref()
            .map_or(ptr::null(), DeviceBuffer::as_ptr)
    }

    #[inline]
    pub fn v_scales_ptr(&self) -> *const std::ffi::c_void {
        self.v_scales
            .as_ref()
            .map_or(ptr::null(), DeviceBuffer::as_ptr)
    }

    #[inline]
    pub fn k_scales_mut_ptr(&self) -> *mut std::ffi::c_void {
        self.k_scales
            .as_ref()
            .map_or(ptr::null_mut(), DeviceBuffer::as_mut_ptr)
    }

    #[inline]
    pub fn v_scales_mut_ptr(&self) -> *mut std::ffi::c_void {
        self.v_scales
            .as_ref()
            .map_or(ptr::null_mut(), DeviceBuffer::as_mut_ptr)
    }

    /// Host byte footprint for one physical KV block in this single-layer storage (K+V + scales).
    #[inline]
    pub fn host_bytes_per_block(&self, data_bytes: usize, scale_bytes: usize) -> usize {
        let sc = if self.k_scales.is_some() && self.v_scales.is_some() {
            scale_bytes
        } else {
            0
        };
        2usize.saturating_mul(data_bytes.saturating_add(sc))
    }

    /// Asynchronously copies one physical KV block from this single-layer storage to host.
    pub fn evict_block_to_host_async(
        &self,
        block_id: usize,
        data_bytes: usize,
        scale_bytes: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
    ) -> Result<usize> {
        let data_off = block_id * data_bytes;
        let mut host_off = 0usize;
        ops_mem::memcpy_d2h_host_async(
            dst_host_buf.byte_add(host_off),
            DevicePtr::from_buf_offset(&self.k_cache, data_off),
            data_bytes,
            dma_stream,
        )?;
        host_off += data_bytes;
        ops_mem::memcpy_d2h_host_async(
            dst_host_buf.byte_add(host_off),
            DevicePtr::from_buf_offset(&self.v_cache, data_off),
            data_bytes,
            dma_stream,
        )?;
        host_off += data_bytes;
        if scale_bytes > 0
            && let (Some(ks), Some(vs)) = (&self.k_scales, &self.v_scales)
        {
            let scale_off = block_id * scale_bytes;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(ks, scale_off),
                scale_bytes,
                dma_stream,
            )?;
            host_off += scale_bytes;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(vs, scale_off),
                scale_bytes,
                dma_stream,
            )?;
            host_off += scale_bytes;
        }
        Ok(host_off)
    }

    /// Asynchronously restores one physical KV block into this single-layer storage from host.
    pub fn prefetch_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        data_bytes: usize,
        scale_bytes: usize,
        dma_stream: OnecatStream,
    ) -> Result<usize> {
        let data_off = block_id * data_bytes;
        let mut host_off = 0usize;
        ops_mem::memcpy_h2d_host_async(
            DeviceMutPtr::from_buf_offset(&self.k_cache, data_off),
            src_host_buf.byte_add(host_off),
            data_bytes,
            dma_stream,
        )?;
        host_off += data_bytes;
        ops_mem::memcpy_h2d_host_async(
            DeviceMutPtr::from_buf_offset(&self.v_cache, data_off),
            src_host_buf.byte_add(host_off),
            data_bytes,
            dma_stream,
        )?;
        host_off += data_bytes;
        if scale_bytes > 0
            && let (Some(ks), Some(vs)) = (&self.k_scales, &self.v_scales)
        {
            let scale_off = block_id * scale_bytes;
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(ks, scale_off),
                src_host_buf.byte_add(host_off),
                scale_bytes,
                dma_stream,
            )?;
            host_off += scale_bytes;
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(vs, scale_off),
                src_host_buf.byte_add(host_off),
                scale_bytes,
                dma_stream,
            )?;
            host_off += scale_bytes;
        }
        Ok(host_off)
    }
}

/// Physical byte descriptor for one KV block slice within one layer (Stage-3 L2 HiCache hook).
#[derive(Debug, Clone, Copy)]
pub struct KvBlockSliceDesc {
    pub layer_idx: usize,
    pub block_id: usize,
    pub k_data: DevicePtr,
    pub v_data: DevicePtr,
    pub data_bytes_per_block: usize,
    pub k_scale: Option<DevicePtr>,
    pub v_scale: Option<DevicePtr>,
    pub scale_bytes_per_block: usize,
}

/// Consolidated multi-layer paged KV cache arena with reserved CUDA-Graph dummy block accounting
/// and optional Decode Context Parallelism (DCP) block sharding across duplicate-KV TP peers.
pub struct PagedKvArena {
    pub kv_codec_kind: KvCodecKind,
    pub kv_codec: OnecatKvCodec,
    pub block_size: i32,
    pub local_kv_heads: i32,
    pub head_dim: i32,
    pub total_blocks: usize,
    pub usable_blocks: usize,
    pub dummy_block: i32,
    pub dcp_size: usize,
    pub dcp_rank: usize,
    pub phys_total_blocks: usize,
    pub phys_dummy_block: i32,
    pub data_bytes_per_block: usize,
    pub scale_bytes_per_block: usize,
    pub layer_data_bytes: usize,
    pub layer_scale_bytes: usize,
    pub layers: Vec<KvLayerStorage>,
    packer: OnceLock<KvPageFirstPacker>,
}

impl PagedKvArena {
    /// Allocates `num_layers` zeroed paged KV caches with `total_blocks` physical blocks
    /// (automatically reserving the final block `total_blocks - 1` as `dummy_block`).
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        sess: &Session,
        num_layers: usize,
        total_blocks: usize,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        kv_codec_kind: KvCodecKind,
        stream: OnecatStream,
    ) -> Result<Self> {
        Self::alloc_dcp(
            sess,
            num_layers,
            total_blocks,
            block_size,
            local_kv_heads,
            head_dim,
            kv_codec_kind,
            1,
            0,
            stream,
        )
    }

    /// Allocates `num_layers` zeroed paged KV caches representing `total_blocks` virtual blocks,
    /// physically storing only the `1/dcp_size` subset owned by `dcp_rank` (`vb % dcp_size == dcp_rank`)
    /// plus one dedicated physical dummy block for CUDA-Graph padding.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_dcp(
        sess: &Session,
        num_layers: usize,
        total_blocks: usize,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        kv_codec_kind: KvCodecKind,
        dcp_size: usize,
        dcp_rank: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        if dcp_size == 0 || !dcp_size.is_power_of_two() || dcp_rank >= dcp_size {
            bail!(
                "PagedKvArena::alloc_dcp: invalid dcp_size={dcp_size} dcp_rank={dcp_rank} \
                 (dcp_size must be power-of-2 >= 1 and dcp_rank < dcp_size)"
            );
        }
        onecat_plan::VramBudget::require_blocks(total_blocks, 2)?;
        let usable_blocks = total_blocks - 1;
        let dummy_block = usable_blocks as i32;

        let (phys_total_blocks, phys_dummy_block) = if dcp_size == 1 {
            (total_blocks, dummy_block)
        } else {
            let phys_usable = if usable_blocks > dcp_rank {
                (usable_blocks - 1 - dcp_rank) / dcp_size + 1
            } else {
                0
            };
            (phys_usable + 1, phys_usable as i32)
        };

        let data_bytes_per_block =
            (block_size * local_kv_heads * head_dim * kv_codec_kind.bytes_per_elem_x2()) / 2;
        let scale_bytes_per_block = if kv_codec_kind.has_scales() {
            block_size * local_kv_heads * std::mem::size_of::<f32>()
        } else {
            0
        };
        let layer_data_bytes = phys_total_blocks * data_bytes_per_block;
        let layer_scale_bytes = phys_total_blocks * scale_bytes_per_block;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(KvLayerStorage::alloc(
                sess,
                layer_data_bytes,
                layer_scale_bytes,
                stream,
            )?);
        }

        Ok(Self {
            kv_codec_kind,
            kv_codec: kv_codec_kind.to_ffi(),
            block_size: block_size as i32,
            local_kv_heads: local_kv_heads as i32,
            head_dim: head_dim as i32,
            total_blocks,
            usable_blocks,
            dummy_block,
            dcp_size,
            dcp_rank,
            phys_total_blocks,
            phys_dummy_block,
            data_bytes_per_block,
            scale_bytes_per_block,
            layer_data_bytes,
            layer_scale_bytes,
            layers,
            packer: OnceLock::new(),
        })
    }

    #[inline]
    pub fn is_dcp(&self) -> bool {
        self.dcp_size > 1
    }

    #[inline]
    pub fn owns_virtual_block(&self, block_id: usize) -> bool {
        block_id < self.usable_blocks
            && (self.dcp_size <= 1 || (block_id % self.dcp_size) == self.dcp_rank)
    }

    #[inline]
    pub fn virtual_to_phys_block(&self, block_id: usize) -> Option<usize> {
        if self.owns_virtual_block(block_id) {
            Some(block_id / self.dcp_size.max(1))
        } else {
            None
        }
    }

    #[inline]
    pub fn physical_vram_bytes(&self) -> usize {
        self.layers.len() * 2 * (self.layer_data_bytes + self.layer_scale_bytes)
    }

    /// Allocates one additional standalone KV layer matching this arena's geometry (e.g. MTP KV).
    pub fn alloc_extra_layer(
        &self,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<KvLayerStorage> {
        KvLayerStorage::alloc(sess, self.layer_data_bytes, self.layer_scale_bytes, stream)
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    #[inline]
    pub fn layer(&self, idx: usize) -> &KvLayerStorage {
        &self.layers[idx]
    }

    #[inline]
    pub fn dummy_slot(&self) -> i32 {
        self.dummy_block * self.block_size
    }

    /// Total contiguous host bytes required to serialize one physical KV block across all layers
    /// (K data + V data + optional K/V quant scales per layer) for L2 CPU HiCache DMA transfers.
    #[inline]
    pub fn host_bytes_per_block(&self) -> usize {
        self.layers.len() * 2 * (self.data_bytes_per_block + self.scale_bytes_per_block)
    }

    /// Asynchronously evicts one L1 GPU KV block (K/V data + optional quant scales across all
    /// layers) into a caller-owned pinned host buffer on `dma_stream` and records `done_event`.
    pub fn evict_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if self.packer.get().is_some() {
            return self.evict_blocks_batch_to_host_async(
                &[(block_id, dst_host_buf)],
                dma_stream,
                done_event,
            );
        }
        if block_id >= self.usable_blocks {
            bail!(
                "KvArena::evict_block_to_host_async: block_id {block_id} >= usable_blocks {}",
                self.usable_blocks
            );
        }
        if dst_host_buf.is_null() {
            bail!("KvArena::evict_block_to_host_async: dst_host_buf is null");
        }
        let Some(phys_block) = self.virtual_to_phys_block(block_id) else {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        };
        let data_off = phys_block * self.data_bytes_per_block;
        let scale_off = phys_block * self.scale_bytes_per_block;
        let mut host_off = 0usize;
        for layer in &self.layers {
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(&layer.k_cache, data_off),
                self.data_bytes_per_block,
                dma_stream,
            )?;
            host_off += self.data_bytes_per_block;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(&layer.v_cache, data_off),
                self.data_bytes_per_block,
                dma_stream,
            )?;
            host_off += self.data_bytes_per_block;
            if self.scale_bytes_per_block > 0 {
                if let Some(ref ks) = layer.k_scales {
                    ops_mem::memcpy_d2h_host_async(
                        dst_host_buf.byte_add(host_off),
                        DevicePtr::from_buf_offset(ks, scale_off),
                        self.scale_bytes_per_block,
                        dma_stream,
                    )?;
                    host_off += self.scale_bytes_per_block;
                }
                if let Some(ref vs) = layer.v_scales {
                    ops_mem::memcpy_d2h_host_async(
                        dst_host_buf.byte_add(host_off),
                        DevicePtr::from_buf_offset(vs, scale_off),
                        self.scale_bytes_per_block,
                        dma_stream,
                    )?;
                    host_off += self.scale_bytes_per_block;
                }
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(host_off)
    }

    /// Asynchronously prefetches one L2 CPU KV block (K/V data + optional quant scales across all
    /// layers) from a pinned host buffer into L1 GPU `block_id` on `dma_stream` and records
    /// `done_event` for compute-stream synchronization.
    pub fn prefetch_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if self.packer.get().is_some() {
            return self.prefetch_blocks_batch_from_host_async(
                &[(src_host_buf, block_id)],
                dma_stream,
                done_event,
            );
        }
        if block_id >= self.usable_blocks {
            bail!(
                "KvArena::prefetch_block_from_host_async: block_id {block_id} >= usable_blocks {}",
                self.usable_blocks
            );
        }
        if src_host_buf.is_null() {
            bail!("KvArena::prefetch_block_from_host_async: src_host_buf is null");
        }
        let Some(phys_block) = self.virtual_to_phys_block(block_id) else {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        };
        let data_off = phys_block * self.data_bytes_per_block;
        let scale_off = phys_block * self.scale_bytes_per_block;
        let mut host_off = 0usize;
        for layer in &self.layers {
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(&layer.k_cache, data_off),
                src_host_buf.byte_add(host_off),
                self.data_bytes_per_block,
                dma_stream,
            )?;
            host_off += self.data_bytes_per_block;
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(&layer.v_cache, data_off),
                src_host_buf.byte_add(host_off),
                self.data_bytes_per_block,
                dma_stream,
            )?;
            host_off += self.data_bytes_per_block;
            if self.scale_bytes_per_block > 0 {
                if let Some(ref ks) = layer.k_scales {
                    ops_mem::memcpy_h2d_host_async(
                        DeviceMutPtr::from_buf_offset(ks, scale_off),
                        src_host_buf.byte_add(host_off),
                        self.scale_bytes_per_block,
                        dma_stream,
                    )?;
                    host_off += self.scale_bytes_per_block;
                }
                if let Some(ref vs) = layer.v_scales {
                    ops_mem::memcpy_h2d_host_async(
                        DeviceMutPtr::from_buf_offset(vs, scale_off),
                        src_host_buf.byte_add(host_off),
                        self.scale_bytes_per_block,
                        dma_stream,
                    )?;
                    host_off += self.scale_bytes_per_block;
                }
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(host_off)
    }

    /// Inserts a non-blocking GPU stream dependency so `stream` waits for a HiCache DMA
    /// `done_event` (e.g. compute stream waiting for H2D prefetch or DMA stream waiting for D2H).
    #[inline]
    pub fn wait_dma_event(stream: OnecatStream, done_event: &Event) -> Result<()> {
        ops_mem::stream_wait_event(stream, done_event)
    }

    /// Exports physical block-slice descriptors across all layers for a given `block_id`
    /// (Stage-3 L2 HiCache host offload / RDMA transfer hook).
    pub fn export_block_slices(&self, block_id: usize) -> Result<Vec<KvBlockSliceDesc>> {
        if block_id >= self.usable_blocks {
            bail!(
                "KvArena::export_block_slices: block_id {block_id} >= usable_blocks {}",
                self.usable_blocks
            );
        }
        let Some(phys_block) = self.virtual_to_phys_block(block_id) else {
            return Ok(Vec::new());
        };
        let data_off = phys_block * self.data_bytes_per_block;
        let scale_off = phys_block * self.scale_bytes_per_block;
        let mut out = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            out.push(KvBlockSliceDesc {
                layer_idx,
                block_id,
                k_data: DevicePtr::from_buf_offset(&layer.k_cache, data_off),
                v_data: DevicePtr::from_buf_offset(&layer.v_cache, data_off),
                data_bytes_per_block: self.data_bytes_per_block,
                k_scale: layer
                    .k_scales
                    .as_ref()
                    .map(|b| DevicePtr::from_buf_offset(b, scale_off)),
                v_scale: layer
                    .v_scales
                    .as_ref()
                    .map(|b| DevicePtr::from_buf_offset(b, scale_off)),
                scale_bytes_per_block: self.scale_bytes_per_block,
            });
        }
        Ok(out)
    }

    /// Imports one physical block's K/V (and optional scale) payload across all layers from
    /// device-accessible source descriptors (Stage-3 L2 HiCache restore hook).
    pub fn import_block_slices(
        &self,
        dst_block_id: usize,
        slices: &[KvBlockSliceDesc],
        stream: OnecatStream,
    ) -> Result<()> {
        if dst_block_id >= self.usable_blocks {
            bail!(
                "KvArena::import_block_slices: dst_block_id {dst_block_id} >= usable_blocks {}",
                self.usable_blocks
            );
        }
        let Some(phys_block) = self.virtual_to_phys_block(dst_block_id) else {
            return Ok(());
        };
        let data_off = phys_block * self.data_bytes_per_block;
        let scale_off = phys_block * self.scale_bytes_per_block;
        for slice in slices {
            let layer = self.layers.get(slice.layer_idx).ok_or_else(|| {
                anyhow::anyhow!(
                    "KvArena::import_block_slices: invalid layer_idx {} (layers={})",
                    slice.layer_idx,
                    self.layers.len()
                )
            })?;
            let copy_data = slice.data_bytes_per_block.min(self.data_bytes_per_block);
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&layer.k_cache, data_off),
                slice.k_data,
                copy_data,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&layer.v_cache, data_off),
                slice.v_data,
                copy_data,
                stream,
            )?;
            if let (Some(dst_ks), Some(src_ks)) = (layer.k_scales.as_ref(), slice.k_scale) {
                let copy_sc = slice.scale_bytes_per_block.min(self.scale_bytes_per_block);
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(dst_ks, scale_off),
                    src_ks,
                    copy_sc,
                    stream,
                )?;
            }
            if let (Some(dst_vs), Some(src_vs)) = (layer.v_scales.as_ref(), slice.v_scale) {
                let copy_sc = slice.scale_bytes_per_block.min(self.scale_bytes_per_block);
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(dst_vs, scale_off),
                    src_vs,
                    copy_sc,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

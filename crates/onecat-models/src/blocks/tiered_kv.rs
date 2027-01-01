// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Shared GPU-Graph-Native Tiered Host KV Block (`TieredKvShared` + `TieredKvLaneScratch`).
//
// Zero-`unsafe` model-agnostic block combining:
//   - Pinned UVA-mapped compact-page Host RAM (`[K | V | ks | vs]` for all 4 KV codecs)
//   - GPU-resident O(1) epoch-stamped hot directory (`onecat_tiered_kv_*` SM70 kernels)
//   - Lock-free zero-overhead Fast Path when active working set fits inside GPU L1 hot pool
//   - Async write-behind D2H stream with CUDA-Graph-safe fork-join synchronization
//   - Physically partitioned Main (`lane_id=0`) & Mini-PD Prefill Lane (`lane_id=1`) hot slots

use super::ram_pages::RamPages;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::host::{reset_thread_numa_policy, set_thread_numa_interleave};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, HostMutPtr, HostPtr, OnecatStream,
    OnecatTieredKvLayerDesc, OnecatTieredKvPackDesc, PinnedBuf, Session,
};
use tracing::info;

use super::PagedKvArena;
use crate::runner_io::StepInput;

#[path = "tiered_kv_lane.rs"]
mod lane;
pub use lane::TieredKvLaneScratch;

/// CUDA Graph cache key bit separating Active Overflow graphs from Zero-Overhead Fast Path graphs.
pub const TIERED_OVERFLOW_GRAPH_BIT: u64 = 1u64 << 20;

const MIN_ASYNC_WRITE_BEHIND_HOT_SLOTS: usize = 512;
const MAX_INVALIDATE_BATCH: usize = 256;

/// Snapshot of GPU-side tiered KV hit/miss/eviction/overflow telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TieredKvTelemetry {
    pub hits: u64,
    pub misses: u64,
    pub write_allocs: u64,
    pub evictions: u64,
    pub overflow: u64,
}

impl TieredKvTelemetry {
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            1.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

/// Geometry descriptor for allocating [`TieredKvShared`].
#[derive(Clone)]
pub struct TieredKvConfig {
    pub(crate) pages: Option<Arc<RamPages>>,
    pub(crate) layer_offset: usize,
    pub total_virtual_blocks: usize,
    pub l1_hot_virtual_blocks: usize,
    pub max_step_tokens: usize,
    pub max_miss_capacity: usize,
}

struct TieredKvLayerDir {
    hot_tags: DeviceBuffer,
    hot_owners: DeviceBuffer,
    hot_pin_epoch: DeviceBuffer,
    hot_write_epoch: DeviceBuffer,
    pb_to_slot: DeviceBuffer,
    seen_epoch: DeviceBuffer,
    miss_list: DeviceBuffer,
    state_hdr: DeviceBuffer,
    counters: DeviceBuffer,
}

struct TieredKvHostState {
    h_generations: Vec<u64>,
    lane_boundary_host: i32,
    host_seeded: bool,
}

/// Shared (`Send + Sync`) GPU hot directory and pinned compact-page Host RAM backing for
/// Active Sparse Host KV overflow. Lives inside model `Arc<*Shared>` so Main Path and
/// Same-GPU Mini-PD Prefill Lane share the exact same host pages and hot directory cleanly.
pub struct TieredKvShared {
    num_layers: usize,
    total_virtual_blocks: usize,
    l1_hot_virtual_blocks: usize,
    virtual_dummy_block: i32,
    hot_capacity: usize,
    identity_pages: usize,
    prefill_block_limit: AtomicUsize,
    phys_hot_dummy: i32,
    host_pages: usize,
    miss_capacity: usize,
    block_size: i32,
    data_bytes_per_page: usize,
    scale_bytes_per_page: usize,
    compact_page_bytes: usize,
    dcp_size: usize,
    dcp_rank: usize,
    pub(crate) pages: Option<Arc<RamPages>>,
    layer_offset: usize,
    host_layers: Vec<PinnedBuf<u8>>,
    dir_layers: Vec<TieredKvLayerDir>,
    d_generations: DeviceBuffer,
    d_lane_boundary: DeviceBuffer,
    d_invalidate_ids: DeviceBuffer,
    /// Pre-allocated identity seed indices `[0..identity_pages)` & per-layer arena pointer
    /// tables so `seed_l1_pages_to_host` performs ZERO runtime `cudaMalloc`/`cudaFree`/H2D.
    d_seed_ids: DeviceBuffer,
    d_layer_k_ptrs: DeviceBuffer,
    d_layer_v_ptrs: DeviceBuffer,
    d_layer_ks_ptrs: Option<DeviceBuffer>,
    d_layer_vs_ptrs: Option<DeviceBuffer>,
    overflow_active: AtomicBool,
    lane_boundary_atomic: AtomicI32,
    state: Mutex<TieredKvHostState>,
}

/// See `TieredKvShared::most_pages_of_a_rank`. Block `b` lies on DCP rank `b % dcp`.
fn most_pages_of_a_rank(
    seq_lens: &[i32],
    block_table: &[i32],
    max_blocks_per_seq: usize,
    block_size: usize,
    dcp: usize,
) -> (usize, usize) {
    let mut all = vec![0usize; dcp];
    let mut longest = 0;
    for (&len, row) in seq_lens
        .iter()
        .zip(block_table.chunks(max_blocks_per_seq.max(1)))
    {
        let mut one = vec![0usize; dcp];
        for &b in &row[..(len.max(0) as usize).div_ceil(block_size).min(row.len())] {
            one[b.max(0) as usize % dcp] += 1;
        }
        longest = longest.max(one.iter().copied().max().unwrap_or(0));
        all.iter_mut().zip(&one).for_each(|(a, o)| *a += o);
    }
    (all.into_iter().max().unwrap_or(0), longest)
}

pub(super) struct NumaInterleaveGuard(bool);

impl NumaInterleaveGuard {
    pub(super) fn enter() -> Self {
        Self(set_thread_numa_interleave())
    }
}

impl Drop for NumaInterleaveGuard {
    fn drop(&mut self) {
        if self.0 {
            reset_thread_numa_policy();
        }
    }
}

impl TieredKvShared {
    /// Allocates per-layer pinned compact Host RAM (`[K | V | ks | vs]`) and GPU O(1)-epoch
    /// directory structures for `kv_arena`, seeding identity mappings for L1 hot pages
    /// `[0..hot_capacity)`.
    pub fn alloc(
        sess: &Session,
        kv_arena: &PagedKvArena,
        cfg: TieredKvConfig,
        rank: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let pages = kv_arena.phys_dummy_block as usize;
        Self::alloc_with_identity(sess, kv_arena, cfg, pages, rank, stream)
    }

    /// A second arena may have extra slots beyond the common fast path. Keep
    /// them empty at startup and after a drain, and never seed them to RAM.
    pub(crate) fn alloc_with_identity(
        sess: &Session,
        kv_arena: &PagedKvArena,
        cfg: TieredKvConfig,
        identity_pages: usize,
        rank: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let num_layers = kv_arena.num_layers();
        let dcp_size = kv_arena.dcp_size.max(1);
        let dcp_rank = kv_arena.dcp_rank;
        if num_layers == 0 {
            bail!("TieredKvShared::alloc: kv_arena has 0 layers");
        }
        if cfg.total_virtual_blocks <= kv_arena.usable_blocks {
            bail!(
                "TieredKvShared::alloc: total_virtual_blocks {} <= kv_arena.usable_blocks {}",
                cfg.total_virtual_blocks,
                kv_arena.usable_blocks
            );
        }
        if !kv_arena.data_bytes_per_block.is_multiple_of(16)
            || !kv_arena.scale_bytes_per_block.is_multiple_of(16)
        {
            bail!(
                "TieredKvShared::alloc: unaligned page sizes data={} scale={}",
                kv_arena.data_bytes_per_block,
                kv_arena.scale_bytes_per_block
            );
        }

        let hot_capacity = kv_arena.phys_dummy_block as usize;
        if identity_pages == 0 || identity_pages > hot_capacity {
            bail!("invalid identity page count {identity_pages} for {hot_capacity} hot slots");
        }
        let phys_hot_dummy = kv_arena.phys_dummy_block;
        let virtual_dummy_block = cfg.total_virtual_blocks as i32;
        let host_pages = if cfg.total_virtual_blocks > dcp_rank {
            (cfg.total_virtual_blocks - 1 - dcp_rank) / dcp_size + 1
        } else {
            0
        };
        if host_pages <= hot_capacity {
            bail!("TieredKvShared::alloc: host_pages {host_pages} <= hot_capacity {hot_capacity}");
        }
        let compact_page_bytes =
            2 * (kv_arena.data_bytes_per_block + kv_arena.scale_bytes_per_block);
        let miss_capacity = hot_capacity
            .max(cfg.max_miss_capacity)
            .max(cfg.max_step_tokens)
            .clamp(256, host_pages);

        // Allocate pinned UVA-mapped compact Host RAM across NUMA nodes to avoid Socket-0 OOM.
        let mut host_layers = Vec::with_capacity(num_layers);
        let layer_host_bytes = host_pages
            .checked_mul(compact_page_bytes)
            .context("TieredKvShared host layer byte size overflow")?;
        if cfg.pages.is_none() {
            let _numa = NumaInterleaveGuard::enter();
            let total_gib = (num_layers * layer_host_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
            for li in 0..num_layers {
                let pages = PinnedBuf::prefaulted(sess.device_id(), layer_host_bytes);
                host_layers.push(pages.with_context(|| {
                    format!(
                        "failed to pin {:.2} GiB Host RAM for Active Sparse Host KV (rank={rank}, \
                         layer={li}/{num_layers}); check available host RAM, container memory limit, \
                         and `ulimit -l`, or pass a smaller `--hicache-gb`",
                        total_gib
                    )
                })?);
            }
        }

        // Seed monotonic generations = 1 so identity-mapped L1 hot pages are immediately valid
        // on Fast Path -> Overflow transition.
        let h_generations = vec![1u64; cfg.total_virtual_blocks];
        let d_generations = sess.alloc_buffer(cfg.total_virtual_blocks * 8)?;
        d_generations.copy_from_host_slice(&h_generations, stream)?;

        let lane_boundary_host = hot_capacity as i32;
        let d_lane_boundary = sess.alloc_buffer(4)?;
        d_lane_boundary.copy_from_host_slice(&[lane_boundary_host], stream)?;
        let d_invalidate_ids = sess.alloc_zeroed(MAX_INVALIDATE_BATCH * 4, stream)?;

        // Pre-populate identity seed IDs and per-layer arena base pointers once at boot so
        // `seed_l1_pages_to_host()` never allocates GPU memory or issues stack-temp H2D copies.
        let seed_ids: Vec<i32> = (0..identity_pages as i32).collect();
        let d_seed_ids = sess.alloc_buffer(identity_pages * 4)?;
        d_seed_ids.copy_from_host_slice(&seed_ids, stream)?;
        let k_addrs: Vec<u64> = kv_arena
            .layers
            .iter()
            .map(|l| DevicePtr::from_buf(&l.k_cache).as_u64())
            .collect();
        let v_addrs: Vec<u64> = kv_arena
            .layers
            .iter()
            .map(|l| DevicePtr::from_buf(&l.v_cache).as_u64())
            .collect();
        let d_layer_k_ptrs = sess.alloc_buffer(num_layers * 8)?;
        let d_layer_v_ptrs = sess.alloc_buffer(num_layers * 8)?;
        d_layer_k_ptrs.copy_from_host_slice(&k_addrs, stream)?;
        d_layer_v_ptrs.copy_from_host_slice(&v_addrs, stream)?;
        let (d_layer_ks_ptrs, d_layer_vs_ptrs) = if kv_arena.scale_bytes_per_block > 0 {
            let ks_addrs: Vec<u64> = kv_arena
                .layers
                .iter()
                .map(|l| DevicePtr::from_opt_buf(l.k_scales.as_ref()).as_u64())
                .collect();
            let vs_addrs: Vec<u64> = kv_arena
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

        let mut dir_layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            dir_layers.push(TieredKvLayerDir {
                hot_tags: sess.alloc_zeroed(hot_capacity * 8, stream)?,
                hot_owners: sess.alloc_zeroed(hot_capacity * 4, stream)?,
                hot_pin_epoch: sess.alloc_zeroed(hot_capacity * 4, stream)?,
                hot_write_epoch: sess.alloc_zeroed(hot_capacity * 4, stream)?,
                pb_to_slot: sess.alloc_zeroed(host_pages * 4, stream)?,
                seen_epoch: sess.alloc_zeroed(host_pages * 4, stream)?,
                miss_list: sess.alloc_zeroed(miss_capacity * 4, stream)?,
                state_hdr: sess.alloc_zeroed(8 * 4, stream)?,
                counters: sess.alloc_zeroed(8 * 8, stream)?,
            });
        }

        let this = Self {
            num_layers,
            total_virtual_blocks: cfg.total_virtual_blocks,
            l1_hot_virtual_blocks: cfg.l1_hot_virtual_blocks.min(kv_arena.usable_blocks),
            virtual_dummy_block,
            hot_capacity,
            identity_pages,
            prefill_block_limit: AtomicUsize::new(cfg.l1_hot_virtual_blocks),
            phys_hot_dummy,
            host_pages,
            miss_capacity,
            block_size: kv_arena.block_size,
            data_bytes_per_page: kv_arena.data_bytes_per_block,
            scale_bytes_per_page: kv_arena.scale_bytes_per_block,
            compact_page_bytes,
            dcp_size,
            dcp_rank,
            host_layers,
            pages: cfg.pages,
            layer_offset: cfg.layer_offset,
            dir_layers,
            d_generations,
            d_lane_boundary,
            d_invalidate_ids,
            d_seed_ids,
            d_layer_k_ptrs,
            d_layer_v_ptrs,
            d_layer_ks_ptrs,
            d_layer_vs_ptrs,
            overflow_active: AtomicBool::new(false),
            lane_boundary_atomic: AtomicI32::new(lane_boundary_host),
            state: Mutex::new(TieredKvHostState {
                h_generations,
                lane_boundary_host,
                host_seeded: false,
            }),
        };

        for li in 0..num_layers {
            let desc = this.layer_desc(kv_arena, li, 0);
            ops_attn::tiered_kv_init_directory(&desc, identity_pages as i32, stream)?;
        }

        if rank == 0 {
            let total_host_mb = (num_layers * layer_host_bytes) as f64 / (1024.0 * 1024.0);
            info!(
                num_layers,
                dcp_size,
                l1_hot_virtual_blocks = this.l1_hot_virtual_blocks,
                total_virtual_blocks = this.total_virtual_blocks,
                hot_capacity,
                host_pages,
                compact_page_bytes,
                host_slab_mb = format_args!("{total_host_mb:.1}"),
                "initialized Unified Tiered Host KV (Fast Path <= L1 hot, zero-copy overflow > L1)"
            );
        }
        Ok(this)
    }

    #[inline]
    pub fn total_virtual_blocks(&self) -> usize {
        self.total_virtual_blocks
    }

    #[inline]
    pub fn l1_hot_virtual_blocks(&self) -> usize {
        self.l1_hot_virtual_blocks
    }

    #[inline]
    pub fn virtual_dummy_block(&self) -> i32 {
        self.virtual_dummy_block
    }

    #[inline]
    pub fn hot_capacity(&self) -> usize {
        self.hot_capacity
    }

    pub(crate) fn limit_prefill(&self, blocks: usize) {
        self.prefill_block_limit.store(blocks, Ordering::Relaxed);
    }

    pub(crate) fn prefill_block_limit(&self) -> usize {
        self.prefill_block_limit.load(Ordering::Relaxed)
    }

    /// Returns the currently active hot-slot partition capacity for `lane_id` (`0`=Main, `1`=Lane).
    #[inline]
    pub fn partition_hot_capacity(&self, lane_id: i32) -> usize {
        let b = (self.lane_boundary_atomic.load(Ordering::Relaxed).max(0) as usize)
            .min(self.hot_capacity);
        if lane_id == 0 {
            b
        } else {
            self.hot_capacity.saturating_sub(b)
        }
    }

    #[inline]
    pub fn is_overflow_active(&self) -> bool {
        self.overflow_active.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn supports_async_write_behind(&self) -> bool {
        self.hot_capacity >= MIN_ASYNC_WRITE_BEHIND_HOT_SLOTS
    }

    #[inline]
    pub fn host_bytes_per_virtual_block(&self) -> usize {
        self.num_layers * self.compact_page_bytes
    }

    pub(crate) fn registered_bytes(&self) -> usize {
        self.num_layers * ops_mem::prefaulted_bytes(self.host_pages * self.compact_page_bytes)
    }

    pub(crate) fn host_bytes(&self) -> usize {
        self.host_pages * self.host_bytes_per_virtual_block()
    }

    /// How many KV pages these sequences have on the DCP rank that holds the most of them: all
    /// sequences together, and the one with the most.
    fn most_pages_of_a_rank(&self, step: &StepInput) -> (usize, usize) {
        most_pages_of_a_rank(
            &step.seq_lens[..(step.num_seqs.max(0) as usize).min(step.seq_lens.len())],
            &step.block_table,
            step.max_blocks_per_seq.max(1) as usize,
            self.block_size.max(1) as usize,
            self.dcp_size,
        )
    }

    /// Updates the dynamic Main / Mini-PD Prefill Lane GPU hot-slot partition boundary `b`.
    /// Main owns `[0, b)`, Prefill Lane owns `[b, hot_capacity)`.
    pub fn set_lane_partition(&self, enable_lane: bool, stream: OnecatStream) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let target = if enable_lane && self.hot_capacity >= 16 {
            ((self.hot_capacity * 3) / 4).clamp(8, self.hot_capacity - 8) as i32
        } else {
            self.hot_capacity as i32
        };
        if target != st.lane_boundary_host {
            st.lane_boundary_host = target;
            self.lane_boundary_atomic.store(target, Ordering::Release);
            self.d_lane_boundary
                .copy_from_host_slice(&[target], stream)?;
        }
        Ok(())
    }

    /// Incrementally syncs scheduler `dirty_generations` into GPU `d_generations`, and
    /// performs the one-time L1 -> Host RAM seed the first time `overflow_active` flips `true`.
    pub fn sync_state(
        &self,
        _sess: &Session,
        kv_arena: &PagedKvArena,
        dirty_generations: &[(i32, u64)],
        overflow_active: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.layer_offset == 0
            && let Some(pages) = &self.pages
        {
            pages.generations(
                dirty_generations,
                !overflow_active && st.host_seeded,
                stream,
            )?;
        }
        if !dirty_generations.is_empty() {
            let mut min_vb = usize::MAX;
            let mut max_vb = 0usize;
            let mut applied = 0usize;
            for &(vb_i32, block_gen) in dirty_generations {
                if vb_i32 >= 0 {
                    let vb = vb_i32 as usize;
                    if vb < self.total_virtual_blocks {
                        st.h_generations[vb] = block_gen.max(1);
                        min_vb = min_vb.min(vb);
                        max_vb = max_vb.max(vb);
                        applied += 1;
                    }
                }
            }
            if applied > 0 {
                if applied <= 8 {
                    for &(vb_i32, _) in dirty_generations {
                        if vb_i32 >= 0 {
                            let vb = vb_i32 as usize;
                            if vb < self.total_virtual_blocks {
                                ops_mem::memcpy_h2d_slice_async(
                                    DeviceMutPtr::from_buf_offset(&self.d_generations, vb * 8),
                                    &st.h_generations[vb..=vb],
                                    stream,
                                )?;
                            }
                        }
                    }
                } else if max_vb - min_vb < 4096 {
                    ops_mem::memcpy_h2d_slice_async(
                        DeviceMutPtr::from_buf_offset(&self.d_generations, min_vb * 8),
                        &st.h_generations[min_vb..=max_vb],
                        stream,
                    )?;
                } else {
                    let mut sorted: Vec<usize> = dirty_generations
                        .iter()
                        .filter_map(|&(vb, _)| {
                            let u = usize::try_from(vb).ok()?;
                            (u < self.total_virtual_blocks).then_some(u)
                        })
                        .collect();
                    sorted.sort_unstable();
                    sorted.dedup();
                    let mut i = 0usize;
                    while i < sorted.len() {
                        let start = sorted[i];
                        let mut end = start;
                        while i + 1 < sorted.len() && sorted[i + 1] == end + 1 {
                            i += 1;
                            end = sorted[i];
                        }
                        ops_mem::memcpy_h2d_slice_async(
                            DeviceMutPtr::from_buf_offset(&self.d_generations, start * 8),
                            &st.h_generations[start..=end],
                            stream,
                        )?;
                        i += 1;
                    }
                }
            }
        }

        let prev_overflow = self.overflow_active.load(Ordering::Acquire);
        if overflow_active && !st.host_seeded {
            self.seed_l1_pages_to_host(kv_arena, stream)?;
            st.host_seeded = true;
        } else if !overflow_active && prev_overflow {
            // Pool has completely drained (0 live seqs & 0 radix blocks): reset the GPU
            // directory back to clean identity mapping so the next Fast Path wave is fresh.
            for li in 0..self.num_layers {
                let desc = self.layer_desc(kv_arena, li, 0);
                ops_attn::tiered_kv_init_directory(&desc, self.identity_pages as i32, stream)?;
            }
            st.host_seeded = false;
        }
        self.overflow_active
            .store(overflow_active, Ordering::Release);
        Ok(())
    }

    /// One-time transition when active blocks first cross GPU L1 capacity: copies all live
    /// identity-mapped L1 hot pages `[0..identity_pages)` into compact Host RAM and re-syncs
    /// GPU hot tags with current `d_generations` so zero live KV data is ever lost.
    /// Performs zero runtime `cudaMalloc`/`cudaFree` or host-temp H2D copies.
    fn seed_l1_pages_to_host(&self, kv_arena: &PagedKvArena, stream: OnecatStream) -> Result<()> {
        let count = self.identity_pages;
        for li in 0..self.num_layers {
            let off = li * 8;
            ops_attn::tiered_kv_pack_blocks(
                &OnecatTieredKvPackDesc {
                    layer_k_ptrs: DevicePtr::from_buf_offset(&self.d_layer_k_ptrs, off).as_ptr()
                        as *const *mut c_void,
                    layer_v_ptrs: DevicePtr::from_buf_offset(&self.d_layer_v_ptrs, off).as_ptr()
                        as *const *mut c_void,
                    layer_ks_ptrs: self.d_layer_ks_ptrs.as_ref().map_or(ptr::null(), |b| {
                        DevicePtr::from_buf_offset(b, off).as_ptr() as *const *mut c_void
                    }),
                    layer_vs_ptrs: self.d_layer_vs_ptrs.as_ref().map_or(ptr::null(), |b| {
                        DevicePtr::from_buf_offset(b, off).as_ptr() as *const *mut c_void
                    }),
                    phys_block_ids: self.d_seed_ids.as_ptr() as *const i32,
                    packed_staging: self.host_base(li),
                    host_page_ptrs: self.pages.as_ref().map_or(ptr::null(), |p| p.ptr()),
                    host_layer_offset: (self.layer_offset + li * self.compact_page_bytes) as i32,
                    num_blocks: count as i32,
                    num_layers: 1,
                    data_bytes_per_block: self.data_bytes_per_page as i32,
                    scale_bytes_per_block: self.scale_bytes_per_page as i32,
                    v_data_bytes_per_block: 0,
                    v_scale_bytes_per_block: 0,
                    pack_to_staging: 1,
                },
                stream,
            )?;
            let desc = self.layer_desc(kv_arena, li, 0);
            ops_attn::tiered_kv_init_directory(&desc, count as i32, stream)?;
        }
        ops_mem::stream_sync(stream)?;
        info!(
            seeded_hot_pages = count,
            num_layers = self.num_layers,
            "seeded GPU L1 hot KV pages to Host RAM on active overflow transition"
        );
        Ok(())
    }

    fn host_base(&self, li: usize) -> *mut c_void {
        self.pages.as_ref().map_or_else(
            || self.host_layers[li].as_device_mut_ptr().as_mut_ptr(),
            |p| p.ptr().cast_mut().cast(),
        )
    }

    /// Builds the flat C ABI descriptor for layer `layer_idx` and lane `lane_id` (`0`=Main, `1`=Lane).
    #[inline]
    pub fn layer_desc(
        &self,
        kv_arena: &PagedKvArena,
        layer_idx: usize,
        lane_id: i32,
    ) -> OnecatTieredKvLayerDesc {
        let kv = &kv_arena.layers[layer_idx];
        let dir = &self.dir_layers[layer_idx];
        OnecatTieredKvLayerDesc {
            hot_k: kv.k_cache.as_mut_ptr(),
            hot_v: kv.v_cache.as_mut_ptr(),
            hot_ks: kv.k_scales_mut_ptr() as *mut f32,
            hot_vs: kv.v_scales_mut_ptr() as *mut f32,
            host_pages_base: self.host_base(layer_idx),
            host_page_ptrs: self.pages.as_ref().map_or(ptr::null(), |p| p.ptr()),
            host_layer_offset: (self.layer_offset + layer_idx * self.compact_page_bytes) as i32,
            generations: self.d_generations.as_ptr() as *const u64,
            hot_tags: dir.hot_tags.as_mut_ptr() as *mut u64,
            hot_owners: dir.hot_owners.as_mut_ptr() as *mut i32,
            hot_pin_epoch: dir.hot_pin_epoch.as_mut_ptr() as *mut u32,
            hot_write_epoch: dir.hot_write_epoch.as_mut_ptr() as *mut u32,
            pb_to_slot: dir.pb_to_slot.as_mut_ptr() as *mut i32,
            seen_epoch: dir.seen_epoch.as_mut_ptr() as *mut u32,
            miss_list: dir.miss_list.as_mut_ptr() as *mut i32,
            state_hdr: dir.state_hdr.as_mut_ptr() as *mut u32,
            counters: dir.counters.as_mut_ptr() as *mut u64,
            lane_boundary: self.d_lane_boundary.as_ptr() as *const i32,
            lane_id,
            hot_capacity: self.hot_capacity as i32,
            host_pages: self.host_pages as i32,
            miss_capacity: self.miss_capacity as i32,
            block_size: self.block_size,
            data_bytes_per_page: self.data_bytes_per_page as i32,
            scale_bytes_per_page: self.scale_bytes_per_page as i32,
            dcp_size: self.dcp_size as i32,
            dcp_rank: self.dcp_rank as i32,
            virtual_host_dummy: self.virtual_dummy_block,
            phys_hot_dummy: self.phys_hot_dummy,
        }
    }

    /// Invalidates any cached GPU hot tags for virtual blocks whose Host RAM payload was
    /// overwritten directly on CPU (e.g. L2 Prefix HiCache restore in overflow mode).
    pub fn invalidate_virtual_blocks(
        &self,
        kv_arena: &PagedKvArena,
        virtual_block_ids: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if virtual_block_ids.is_empty() {
            return Ok(());
        }
        for chunk in virtual_block_ids.chunks(MAX_INVALIDATE_BATCH) {
            self.d_invalidate_ids.copy_from_host_slice(chunk, stream)?;
            for li in 0..self.num_layers {
                let desc = self.layer_desc(kv_arena, li, 0);
                ops_attn::tiered_kv_invalidate_pages(
                    &desc,
                    DevicePtr::from_buf(&self.d_invalidate_ids),
                    chunk.len() as i32,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Zero-PCIe CPU-to-CPU eviction of one virtual block from authoritative Host RAM into an
    /// L2 Prefix HiCache host slot (used when `is_overflow_active()` is true).
    pub fn copy_virtual_block_host_to_prefix(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
    ) -> Result<usize> {
        if block_id >= self.total_virtual_blocks {
            bail!(
                "TieredKvShared::copy_virtual_block_host_to_prefix: block_id {block_id} >= {}",
                self.total_virtual_blocks
            );
        }
        if self.dcp_size > 1 && (block_id % self.dcp_size) != self.dcp_rank {
            return Ok(0);
        }
        let pb = block_id / self.dcp_size;
        let src_off = pb * self.compact_page_bytes;
        for (li, layer_buf) in self.host_layers.iter().enumerate() {
            let dst = dst_host_buf.byte_add(li * self.compact_page_bytes);
            let src = layer_buf.as_host_ptr().byte_add(src_off);
            dst.copy_nonoverlapping::<u8>(src, self.compact_page_bytes);
        }
        Ok(self.num_layers * self.compact_page_bytes)
    }

    /// Zero-PCIe CPU-to-CPU restore of one virtual block from an L2 Prefix HiCache host slot
    /// into authoritative Host RAM (caller invokes `invalidate_virtual_blocks` afterward).
    pub fn copy_prefix_to_virtual_block_host(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
    ) -> Result<usize> {
        if block_id >= self.total_virtual_blocks {
            bail!(
                "TieredKvShared::copy_prefix_to_virtual_block_host: block_id {block_id} >= {}",
                self.total_virtual_blocks
            );
        }
        if self.dcp_size > 1 && (block_id % self.dcp_size) != self.dcp_rank {
            return Ok(0);
        }
        let pb = block_id / self.dcp_size;
        let dst_off = pb * self.compact_page_bytes;
        for (li, layer_buf) in self.host_layers.iter().enumerate() {
            let dst = layer_buf.as_host_mut_ptr().byte_add(dst_off);
            let src = src_host_buf.byte_add(li * self.compact_page_bytes);
            dst.copy_nonoverlapping::<u8>(src, self.compact_page_bytes);
        }
        Ok(self.num_layers * self.compact_page_bytes)
    }

    /// Reads summed GPU telemetry counters across all layers (host sync on `stream`; diagnostics only).
    pub fn read_telemetry(&self, stream: OnecatStream) -> Result<TieredKvTelemetry> {
        let mut out = TieredKvTelemetry::default();
        for dir in &self.dir_layers {
            let vals: Vec<u64> =
                ops_mem::read_device_vec(DevicePtr::from_buf(&dir.counters), 8, stream)?;
            out.hits = out.hits.saturating_add(vals[0]);
            out.misses = out.misses.saturating_add(vals[1]);
            out.write_allocs = out.write_allocs.saturating_add(vals[2]);
            out.evictions = out.evictions.saturating_add(vals[3]);
            out.overflow = out.overflow.saturating_add(vals[4]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::most_pages_of_a_rank;

    #[test]
    fn pages_are_counted_on_the_rank_that_holds_the_most_of_them() {
        // Two sequences of 40 and 90 tokens, 8 entries a row, blocks of 16 tokens.
        let table = [
            2, 4, 7, 9, 9, 9, 9, 9, // 3 blocks: two on rank 0, one on rank 1
            1, 3, 5, 8, 11, 6, 9, 9, // 6 blocks: two on rank 0, four on rank 1
        ];
        let count = |lens: &[i32], dcp| most_pages_of_a_rank(lens, &table, 8, 16, dcp);
        assert_eq!(count(&[40, 90], 2), (5, 4));
        assert_eq!(count(&[40, 90], 1), (9, 6));
        assert_eq!(count(&[40], 2), (2, 2));
        assert_eq!(count(&[0, -1], 2), (0, 0));
        // Entries behind the length do not count, and a length past the row counts the row.
        assert_eq!(count(&[16, 1_000], 2), (6, 6));
    }
}

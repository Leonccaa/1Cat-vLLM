// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Unified 3-State Tiered KV Lifecycle & Pluggable Backing Store Trait.
//
// Aligns with NVIDIA Dynamo KVBM & SGLang HiCache tiered abstractions:
// L2 Pinned CPU RAM is built-in (`L2HostHiCache`); L3 NVMe or distributed RDMA
// stores plug in cleanly via `KvBackingStore` without touching L2 CUDA or L4 scheduling.

use crate::block_pool::PagedKvPool;
use crate::hicache::L2HostHiCache;

pub(crate) struct NewAllocations {
    ids: Vec<i32>,
    pending: Vec<bool>,
}

impl NewAllocations {
    fn record(&mut self, id: i32) {
        let pending = &mut self.pending[id as usize];
        if !*pending {
            *pending = true;
            self.ids.push(id);
        }
    }
}

pub(crate) enum AllocationUpdates {
    Generations(Vec<(i32, u64)>),
    Ids(Box<NewAllocations>),
}

/// Residency state of one physical block in the unified L1 GPU <-> L2 Host hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlockTierState {
    /// Block currently resides only in GPU L1 VRAM (active write / unmirrored).
    #[default]
    L1Resident,
    /// Block resides in GPU L1 hot cache AND has a clean mirror copy in Host RAM,
    /// allowing O(1) zero-copy eviction from GPU L1 on memory pressure.
    L1HotMirrored,
    /// Block payload currently resides only in Host RAM (prefix cache or active
    /// sparse cold page), fetched on demand into a GPU L1 hot slot.
    L2HostOnly,
}

/// Pluggable host/storage backing-store metadata interface for tiered KV caches.
pub trait KvBackingStore: Send + Sync {
    /// Human-readable tier identifier (e.g. `"l2_pinned_ram"`, `"l3_nvme"`).
    fn tier_name(&self) -> &'static str;

    /// Maximum number of fixed-size KV block slots managed by this tier.
    fn capacity_slots(&self) -> usize;

    /// Number of currently occupied block slots in this tier.
    fn used_slots(&self) -> usize;

    /// Maximum byte budget configured for this tier.
    fn max_bytes(&self) -> usize;

    /// Current bytes used by stored KV blocks and attached hybrid boundary snapshots.
    fn used_bytes(&self) -> usize;

    /// Returns `true` if content-addressed `block_hash` is resident in this backing tier.
    fn contains_hash(&self, block_hash: u64) -> bool;

    /// Returns the physical backing slot index for `block_hash`, if resident.
    fn slot_of_hash(&self, block_hash: u64) -> Option<usize>;
}

impl KvBackingStore for L2HostHiCache {
    #[inline]
    fn tier_name(&self) -> &'static str {
        "l2_pinned_ram"
    }

    #[inline]
    fn capacity_slots(&self) -> usize {
        self.max_slots()
    }

    #[inline]
    fn used_slots(&self) -> usize {
        self.l2_blocks_stored()
    }

    #[inline]
    fn max_bytes(&self) -> usize {
        self.metrics().l2_max_bytes
    }

    #[inline]
    fn used_bytes(&self) -> usize {
        self.metrics().l2_bytes_used
    }

    #[inline]
    fn contains_hash(&self, block_hash: u64) -> bool {
        self.contains(block_hash)
    }

    #[inline]
    fn slot_of_hash(&self, block_hash: u64) -> Option<usize> {
        self.slot_of(block_hash)
    }
}

impl PagedKvPool {
    /// Configures the GPU L1 hot-block boundary (`l1_hot_blocks <= num_blocks`) for Unified
    /// Tiered Active Sparse Host KV. Blocks `< l1_hot_blocks` are always allocated first.
    pub fn with_l1_hot_blocks(mut self, l1_hot_blocks: usize) -> Self {
        self.l1_hot_blocks = l1_hot_blocks.min(self.num_blocks);
        self
    }

    #[inline]
    pub fn l1_hot_blocks(&self) -> usize {
        self.l1_hot_blocks
    }

    /// Returns `true` when GPU L1 hot slots may be remapped / backed by Host RAM (either an
    /// active sequence holds an overflow block `>= l1_hot_blocks` OR overflow mode is latched
    /// until all live sequences and cached RadixTree blocks drain). When `false`, execution
    /// takes the 0%-overhead identity-mapped Fast Path safely.
    #[inline]
    pub fn has_active_overflow(&self) -> bool {
        self.overflow_mode_latched || self.active_overflow_blocks > 0
    }

    #[inline]
    pub(crate) fn maybe_reset_overflow_latch(&mut self) {
        if self.overflow_mode_latched
            && self.active_overflow_blocks == 0
            && self.seqs.is_empty()
            && self.radix.total_cached_blocks() == 0
        {
            self.overflow_mode_latched = false;
        }
    }

    #[inline]
    pub fn block_generation(&self, block_id: usize) -> u64 {
        self.blocks.get(block_id).map_or(0, |b| b.generation)
    }

    #[inline]
    pub fn block_tier(&self, block_id: usize) -> BlockTierState {
        self.blocks
            .get(block_id)
            .map_or(BlockTierState::L1Resident, |b| b.tier)
    }

    #[inline]
    pub fn mark_block_mirrored(&mut self, block_id: usize) {
        if let Some(blk) = self.blocks.get_mut(block_id) {
            blk.tier = BlockTierState::L1HotMirrored;
        }
    }

    /// Returns a snapshot of all block generations `[0..num_blocks]` for device upload at boot.
    pub fn generation_snapshot(&self) -> Vec<u64> {
        self.blocks.iter().map(|b| b.generation).collect()
    }

    /// Drains incremental `(block_id, generation)` updates since the previous drain.
    pub fn drain_dirty_generations(&mut self) -> Vec<(i32, u64)> {
        match &mut self.allocation_updates {
            AllocationUpdates::Generations(dirty) => std::mem::take(dirty),
            AllocationUpdates::Ids(_) => Vec::new(),
        }
    }

    /// Opt into allocation IDs at startup for the backend that uses its own bindings.
    /// This replaces the Unified generation deltas. Enable before taking any blocks.
    pub fn track_new_allocations(&mut self) {
        if matches!(self.allocation_updates, AllocationUpdates::Generations(_)) {
            self.allocation_updates = AllocationUpdates::Ids(Box::new(NewAllocations {
                ids: Vec::with_capacity(self.num_blocks),
                pending: vec![false; self.num_blocks],
            }));
        }
    }

    /// Unique IDs taken from or returned to the free list since the previous clear.
    /// Read their current generation and [`Self::is_live_block`] separately.
    pub fn new_allocations(&self) -> &[i32] {
        match &self.allocation_updates {
            AllocationUpdates::Generations(_) => &[],
            AllocationUpdates::Ids(allocations) => &allocations.ids,
        }
    }

    pub fn clear_new_allocations(&mut self) {
        if let AllocationUpdates::Ids(allocations) = &mut self.allocation_updates {
            for id in allocations.ids.drain(..) {
                allocations.pending[id as usize] = false;
            }
        }
    }

    pub(crate) fn record_allocation(&mut self, id: i32, generation: u64) {
        match &mut self.allocation_updates {
            AllocationUpdates::Generations(dirty) => dirty.push((id, generation)),
            AllocationUpdates::Ids(allocations) => allocations.record(id),
        }
    }

    /// A live block has a sequence reference or remains in the native prefix tree.
    pub fn is_live_block(&self, id: usize) -> bool {
        self.blocks
            .get(id)
            .is_some_and(|block| block.ref_count != 0 || block.in_radix)
    }

    /// A private block has exactly one reference and has not been published.
    pub fn is_private_block(&self, id: usize) -> bool {
        self.blocks
            .get(id)
            .is_some_and(|block| block.ref_count == 1 && !block.in_radix)
    }

    #[inline]
    pub(crate) fn inc_block_ref(&mut self, phys_id: i32) {
        let idx = phys_id as usize;
        let blk = &mut self.blocks[idx];
        if blk.ref_count == 0 && idx >= self.l1_hot_blocks {
            self.active_overflow_blocks += 1;
            self.overflow_mode_latched = true;
        }
        blk.ref_count += 1;
    }

    #[inline]
    pub(crate) fn push_free_unhashed(&mut self, phys_id: i32) {
        let idx = phys_id as usize;
        let shard = idx % self.dcp_size;
        if idx < self.l1_hot_blocks {
            self.free_unhashed_shards[shard].push_front(phys_id);
        } else {
            self.free_unhashed_shards[shard].push_back(phys_id);
        }
        self.free_unhashed_count += 1;
        if let AllocationUpdates::Ids(allocations) = &mut self.allocation_updates {
            allocations.record(phys_id);
        }
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unified Paged KV Cache, UnifiedRadixCache (FlashStates Unit Eviction) & Hybrid State Pool.

pub mod backing;
pub mod block_pool;
pub mod dp_radix;
pub mod hicache;
mod hicache_pool;
pub mod hostkv_reserve;
pub mod hostkv_restore;
pub mod hostkv_save;
pub mod l3_nvme;
mod pd_reserve;
mod prefix_policy;
pub mod prefix_state;
pub mod ssm_pool;
pub mod state_tier;
pub mod unified_radix;

/// Backwards-compatible module path alias for [`unified_radix`].
pub use unified_radix as radix_cache;

pub use backing::{BlockTierState, KvBackingStore};
pub use block_pool::{PagedKvPool, PrefixMatch};
pub use dp_radix::{CrossDpKvMigratePlan, DpPrefixDirectory, DpRoutingDecision, DpRoutingPolicy};
pub use hicache::{
    DEFAULT_HICACHE_MAX_BYTES, HICACHE_DROP_GDN_ONLY_L1_BLOCK, HICACHE_SKIP_KV_EVICT_L1_BLOCK,
    HiCacheEvictOp, HiCacheMetrics, HiCachePrefetchOp, L2HostHiCache, PrefixL2Match,
};
pub use hostkv_restore::{
    RestoreLease, RestoreMiss, RestoredBoundary, abort_restore, publish_restored,
};
pub use l3_nvme::{L3NvmeDemoteOp, L3NvmeKvCache, L3NvmeMetrics, L3NvmePromoteOp};
pub use pd_reserve::RemoteReserveResult;
pub use prefix_state::{
    CheckpointTier, DetachedStateEviction, HybridCacheTierMetrics, HybridCheckpointLevel,
    HybridPrefixCache, HybridPrefixEntry, HybridStateKind, PrefixCacheStats, RadixEvictionPolicy,
    SparseCheckpointPolicy,
};
pub use ssm_pool::GdnStatePool;
pub use state_tier::{
    L2StateCache, L2StateEntry, L2StateMetrics, StateL2DemoteOp, StateL2PromoteOp,
};
pub use unified_radix::{
    EvictedBlocks, NodeId, PrefixKey, PrefixToken, RadixCache, RadixMatch, UnifiedRadixCache,
    UnitEvictionStats, lora_adapter_hash, mix_image_patch_hash, root_prefix_seed,
};

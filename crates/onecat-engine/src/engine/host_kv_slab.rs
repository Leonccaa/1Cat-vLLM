// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Unified NUMA-Aware L2 Pinned Host Slab & Batched `page_first` HiCache DMA.
//
// Upgrades legacy per-block `4 * L` HiCache copies with:
//   - Unified single-budget sizing (`plan.host_kv.prefix_hicache_bytes_per_rank`)
//   - Batched `page_first` GPU gather/scatter + coalesced contiguous PCIe DMA (all 7 families)
//   - Single-process `kv_replica_group` host RAM deduplication & leader-only D2H writes
//   - Linux NUMA interleave guard preventing Socket-0 exhaustion on multi-socket nodes

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_kv::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCachePrefetchOp, PagedKvPool,
    SparseCheckpointPolicy,
};
use onecat_models::ModelRunner;
use onecat_models::blocks::PagedKvArena;
use onecat_ops::host::{reset_thread_numa_policy, set_thread_numa_interleave};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Event, HostMutPtr, HostPtr, OnecatStream, PinnedBuf, Session, Stream};
use onecat_plan::{
    ModelConfig, ModelFamily, PdRole, PrefillLanePlan, SM70ExecutionPlan, SchedulerPolicyConfig,
};
use parking_lot::Mutex;
use tracing::info;

use crate::scheduler::{ContinuousScheduler, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS};

#[inline]
pub(super) fn hicache_per_rank_bytes(hicache_cpu_gb: f32, tp_size: usize) -> usize {
    if !hicache_cpu_gb.is_finite() || hicache_cpu_gb <= 0.0 {
        return 0;
    }
    ((hicache_cpu_gb as f64) * (1024.0 * 1024.0 * 1024.0) / (tp_size.max(1) as f64)) as usize
}

/// Bytes of a rank's HiCache budget that hold state snapshots: half, or an eighth where
/// `HostStateSlab` has a budget of its own and HiCache keeps only what that one spills.
#[inline]
fn hicache_state_bytes(per_rank_bytes: usize, state_tier: bool) -> usize {
    per_rank_bytes / if state_tier { 8 } else { 2 }
}

/// What the state snapshots leave of a rank's HiCache budget for copies of KV blocks.
#[inline]
pub(super) fn hicache_text_bytes(
    per_rank_bytes: usize,
    gdn_slot_bytes: usize,
    state_tier: bool,
) -> usize {
    if gdn_slot_bytes == 0 {
        per_rank_bytes
    } else {
        per_rank_bytes - hicache_state_bytes(per_rank_bytes, state_tier)
    }
}

/// Shared cap on concurrent pinned host GDN/SWA snapshot buffers per rank, used identically by
/// `SchedulerRebuildConfig` (`L2HostHiCache`) and `RankHiCacheHost` so metadata and buffers stay
/// strictly in lockstep.
#[inline]
pub(super) fn hicache_max_gdn_host_bufs(
    per_rank_bytes: usize,
    gdn_slot_bytes: usize,
    state_tier: bool,
) -> usize {
    hicache_state_bytes(per_rank_bytes, state_tier)
        .checked_div(gdn_slot_bytes)
        .map_or(0, |n| n.max(16))
}

/// A prefix hit must restore the per-sequence state a model keeps outside the KV blocks, and only a
/// prefix snapshot slot holds it; a model without such state has nothing to restore.
#[inline]
pub(super) fn prefix_state_restorable(
    has_recurrent_prefix_state: bool,
    num_prefix_state_slots: usize,
) -> bool {
    !has_recurrent_prefix_state || num_prefix_state_slots > 0
}

/// An L2 HiCache block of a model with per-sequence state must carry that state to the host.
#[inline]
pub(super) fn hicache_carries_prefix_state(
    has_recurrent_prefix_state: bool,
    state_host_bytes_per_slot: usize,
) -> bool {
    !has_recurrent_prefix_state || state_host_bytes_per_slot > 0
}

/// Whether a rank pins an L2 HiCache slab: only where `build_tiered` can enable the HiCache, so no
/// pinned host RAM is held while prefix reuse is off for lack of state snapshot slots.
pub(super) fn rank_hicache_slab_enabled(
    plan: &SM70ExecutionPlan,
    model_cfg: &ModelConfig,
    num_prefix_state_slots: usize,
    state_host_bytes_per_slot: usize,
) -> bool {
    let has_state = model_cfg.has_recurrent_prefix_state();
    plan.enable_prefix_cache
        && plan.hicache_cpu_gb > 0.0
        && prefix_state_restorable(has_state, num_prefix_state_slots)
        && hicache_carries_prefix_state(has_state, state_host_bytes_per_slot)
}

/// Startup note when the prefix cache is off because the model keeps per-sequence state outside the
/// KV blocks and has no snapshot slot to restore it. A PD decode node resolves 0 slots by design and
/// keeps its radix cache; GDN models report 0 slots in the tight-capacity warning with a VRAM fix.
pub(super) fn prefix_state_restore_note(
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    num_prefix_state_slots: usize,
) -> Option<String> {
    let has_state = model_cfg.has_recurrent_prefix_state();
    if !plan.enable_prefix_cache
        || plan.scheduler.pd_role == PdRole::Decode
        || model_cfg.num_gdn_layers() > 0
        || prefix_state_restorable(has_state, num_prefix_state_slots)
    {
        return None;
    }
    Some(format!(
        "Prefix cache is off for {}: 0 prefix state snapshot slots are available, so a prefix hit \
         could not restore the per-sequence state this family keeps outside the KV blocks",
        model_cfg.family.as_str()
    ))
}

#[derive(Clone)]
pub(super) struct SchedulerRebuildConfig {
    pub(super) block_size: usize,
    pub(super) max_concurrency: usize,
    pub(super) prefill_chunk: usize,
    pub(super) max_context: usize,
    pub(super) vocab_size: usize,
    pub(super) hidden_size: usize,
    pub(super) allow_prefix_reuse_base: bool,
    pub(super) has_gdn: bool,
    pub(super) model_family: ModelFamily,
    pub(super) hicache_cpu_gb: f32,
    pub(super) spec_dynamic: bool,
    /// Configured scheduler draft width (`--mtp-steps`, reconciled at boot).
    /// When non-zero, clamps the pack-native worker-reported width to
    /// `min(reported, configured_mtp_steps)`. `0` disables clamping.
    pub(super) configured_mtp_steps: usize,
    pub(super) uses_ngram_drafter: bool,
    pub(super) tp_size: usize,
    pub(super) dcp_size: usize,
    pub(super) eos_token_ids: Vec<i32>,
    pub(super) prefill_lane: Option<PrefillLanePlan>,
    pub(super) scheduler_policy: SchedulerPolicyConfig,
}

impl SchedulerRebuildConfig {
    /// Clamps pack-native worker-reported `mtp_steps` to `configured_mtp_steps` when non-zero.
    #[inline]
    pub(super) fn clamp_mtp_steps(&self, reported: usize) -> usize {
        if self.configured_mtp_steps > 0 {
            reported.min(self.configured_mtp_steps)
        } else {
            reported
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        &self,
        usable_kv_blocks: usize,
        usable_gdn_slots: usize,
        num_gdn_prefix_slots: usize,
        gdn_prefix_slot_start: i32,
        active_mtp_steps: usize,
        active_mtp_max_batch: usize,
        kv_host_bytes_per_block: usize,
        gdn_host_bytes_per_slot: usize,
    ) -> ContinuousScheduler {
        self.build_tiered(
            usable_kv_blocks,
            usable_kv_blocks,
            hicache_per_rank_bytes(self.hicache_cpu_gb, self.tp_size),
            usable_gdn_slots,
            num_gdn_prefix_slots,
            gdn_prefix_slot_start,
            active_mtp_steps,
            active_mtp_max_batch,
            kv_host_bytes_per_block,
            gdn_host_bytes_per_slot,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_tiered(
        &self,
        usable_kv_blocks: usize,
        l1_hot_kv_blocks: usize,
        prefix_hicache_bytes_per_rank: usize,
        usable_gdn_slots: usize,
        num_gdn_prefix_slots: usize,
        gdn_prefix_slot_start: i32,
        active_mtp_steps: usize,
        active_mtp_max_batch: usize,
        kv_host_bytes_per_block: usize,
        gdn_host_bytes_per_slot: usize,
        l2_state_slots: usize,
    ) -> ContinuousScheduler {
        let allow_prefix_reuse = self.allow_prefix_reuse_base
            && prefix_state_restorable(self.has_gdn, num_gdn_prefix_slots);
        let kv_pool = PagedKvPool::new(usable_kv_blocks, self.block_size, allow_prefix_reuse)
            .with_dcp_size(self.dcp_size)
            .with_l1_hot_blocks(l1_hot_kv_blocks);
        let mut scheduler = ContinuousScheduler::new(
            kv_pool,
            usable_gdn_slots,
            self.max_concurrency,
            self.prefill_chunk,
            self.max_context,
            allow_prefix_reuse,
            active_mtp_steps,
            active_mtp_max_batch,
            self.eos_token_ids.clone(),
        )
        .with_vocab_size(self.vocab_size)
        .with_model_family(self.model_family)
        .with_spec_dynamic(self.spec_dynamic)
        .with_ngram_prefix_seed(self.uses_ngram_drafter && active_mtp_steps > 0);
        if allow_prefix_reuse && self.has_gdn && num_gdn_prefix_slots > 0 {
            let policy = SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);
            let pure_swa = self.model_family.snapshots_window_at_request_end();
            scheduler = scheduler
                .with_hybrid_prefix_cache_kind(
                    gdn_prefix_slot_start,
                    num_gdn_prefix_slots,
                    pure_swa,
                )
                .with_tail_snapshots(self.model_family.snapshots_window_at_request_end())
                .with_sparse_checkpoint_policy(policy);
        }
        scheduler = scheduler.with_scheduler_policy_config(&self.scheduler_policy);
        let state_tier = l2_state_slots > 0;
        let text_bytes = hicache_text_bytes(
            prefix_hicache_bytes_per_rank,
            gdn_host_bytes_per_slot,
            state_tier,
        );
        let supports_hicache = hicache_carries_prefix_state(self.has_gdn, gdn_host_bytes_per_slot);
        if allow_prefix_reuse
            && supports_hicache
            && kv_host_bytes_per_block > 0
            && text_bytes >= kv_host_bytes_per_block
        {
            scheduler.enable_hicache(text_bytes, kv_host_bytes_per_block);
            if gdn_host_bytes_per_slot > 0 {
                let cap = hicache_max_gdn_host_bufs(
                    prefix_hicache_bytes_per_rank,
                    gdn_host_bytes_per_slot,
                    state_tier,
                );
                scheduler.set_hicache_max_gdn_snapshots(cap);
            }
        }
        scheduler = scheduler.with_l2_state_cache(l2_state_slots);
        if let Some(ref lane_plan) = self.prefill_lane {
            scheduler = scheduler.with_prefill_lane(lane_plan.clone());
        }
        scheduler
    }
}

const MAX_RECYCLED_GDN_HOST_BUFS: usize = 32;

/// Returns `true` only when an L2 slot previously held a different `block_hash`, so re-evicting
/// the same content-addressed block without a GDN snapshot never deletes its host GDN buffer.
#[inline]
pub(super) fn should_clear_gdn_buf_on_evict(prev_hash: Option<u64>, new_hash: u64) -> bool {
    prev_hash.is_some_and(|h| h != new_hash)
}

struct NumaInterleaveGuard(bool);

impl NumaInterleaveGuard {
    fn enter() -> Self {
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

/// Process-wide registry deduplicating identical L2 HiCache KV host slabs across TP ranks
/// within the same `kv_replica_group` (e.g. TP4 with 1 KV head at `dcp_size == 1`).
pub(super) struct SharedHostKvRegistry {
    // Minimum hot blocks and whether every rank can enter overflow.
    hot_pool: Mutex<(usize, bool)>,
    groups: Mutex<HashMap<usize, Arc<PinnedBuf<u8>>>>,
}

impl SharedHostKvRegistry {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            hot_pool: Mutex::new((usize::MAX, true)),
            groups: Mutex::default(),
        })
    }

    pub(super) fn clear(&self) {
        self.groups.lock().clear();
        *self.hot_pool.lock() = (usize::MAX, true);
    }

    pub(super) fn register_capacity(&self, hot: usize, usable: usize) {
        let mut pool = self.hot_pool.lock();
        pool.0 = pool.0.min(hot);
        pool.1 &= hot < usable;
    }

    // A GPU-only rank cannot join the overflow transition or split its DCP calls.
    // Keep the scheduler in the identity-mapped range if any peer stayed resident.
    pub(super) fn rank_limits(&self, hot: usize, usable: usize) -> (usize, usize) {
        let (common_hot, all_tiered) = *self.hot_pool.lock();
        (common_hot, if all_tiered { usable } else { hot })
    }

    fn get_or_alloc(&self, group_id: usize, slab_bytes: usize) -> Result<Arc<PinnedBuf<u8>>> {
        let mut map = self.groups.lock();
        if let Some(existing) = map.get(&group_id)
            && existing.len() == slab_bytes
        {
            return Ok(Arc::clone(existing));
        }
        let _numa = NumaInterleaveGuard::enter();
        let gib = slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let buf = Arc::new(PinnedBuf::zeroed(slab_bytes).with_context(|| {
            format!(
                "failed to pin {gib:.2} GiB shared L2 HiCache Host RAM (group={group_id}); \
                 check available host RAM, container memory limit, and `ulimit -l`, or pass \
                 a smaller `--hicache-gb`"
            )
        })?);
        map.insert(group_id, Arc::clone(&buf));
        Ok(buf)
    }
}

/// Resolves the per-rank L2 Prefix HiCache CPU RAM budget (bytes) from the unified `HostKvPlan`
/// (or falls back to `hicache_per_rank_bytes` if `HostKvPlan` was left default in unit tests).
/// `host_backed`: the KV pool itself lives in host RAM (`l1_hot < usable`).
#[inline]
pub(super) fn effective_prefix_hicache_bytes(
    plan: &SM70ExecutionPlan,
    world_size: usize,
    host_backed: bool,
) -> usize {
    if plan.host_kv.total_host_ram_bytes > 0 {
        plan.host_text_bytes_per_rank(host_backed) as usize
    } else {
        hicache_per_rank_bytes(plan.hicache_cpu_gb, world_size)
    }
}

/// Host buffer for one L2 HiCache GDN/SWA state snapshot: prefers pinned RAM and degrades
/// gracefully to pageable host RAM if mid-inference `cudaHostAlloc` hits `RLIMIT_MEMLOCK`.
enum HostSlotBuf {
    Pinned(PinnedBuf<u8>),
    Pageable(Vec<u8>),
}

impl HostSlotBuf {
    #[inline]
    fn as_host_mut_ptr(&mut self) -> HostMutPtr {
        match self {
            Self::Pinned(b) => b.as_host_mut_ptr(),
            Self::Pageable(v) => HostMutPtr::from_mut_slice(v),
        }
    }

    #[inline]
    fn as_host_ptr(&self) -> HostPtr {
        match self {
            Self::Pinned(b) => b.as_host_ptr(),
            Self::Pageable(v) => HostPtr::from_slice(v),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned(b) => b,
            Self::Pageable(v) => v,
        }
    }
}

/// Per-rank pinned CPU host slab & dedicated async DMA stream for batched `page_first` L2 HiCache.
pub(super) struct RankHiCacheHost {
    kv_slab: Arc<PinnedBuf<u8>>,
    kv_block_bytes: usize,
    max_slots: usize,
    gdn_slot_bytes: usize,
    replica_group_size: usize,
    is_replica_leader: bool,
    slot_hashes: HashMap<usize, u64>,
    gdn_bufs: HashMap<usize, HostSlotBuf>,
    gdn_free_bufs: Vec<HostSlotBuf>,
    dma_stream: Stream,
    compute_ready_ev: Event,
    dma_done_ev: Event,
}

impl RankHiCacheHost {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        rank: usize,
        world_size: usize,
        plan: &SM70ExecutionPlan,
        model_cfg: &ModelConfig,
        runner: &mut dyn ModelRunner,
        shared_registry: Option<&SharedHostKvRegistry>,
        state_tier: bool,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let gdn_slot_bytes = runner.gdn_host_bytes_per_slot();
        let num_prefix_state_slots = runner.num_gdn_prefix_slots();
        if !rank_hicache_slab_enabled(plan, model_cfg, num_prefix_state_slots, gdn_slot_bytes) {
            return Ok(None);
        }
        let kv_block_bytes = runner.kv_host_bytes_per_block();
        let host_backed = runner.l1_hot_kv_blocks() < runner.usable_kv_blocks();
        let per_rank_bytes = effective_prefix_hicache_bytes(plan, world_size, host_backed);
        let text_bytes = hicache_text_bytes(per_rank_bytes, gdn_slot_bytes, state_tier);
        if kv_block_bytes == 0 || text_bytes < kv_block_bytes {
            return Ok(None);
        }
        let max_slots = text_bytes / kv_block_bytes;
        let max_gdn_host_bufs =
            hicache_max_gdn_host_bufs(per_rank_bytes, gdn_slot_bytes, state_tier);
        let kv_slab_bytes = max_slots
            .checked_mul(kv_block_bytes)
            .context("RankHiCacheHost kv_slab byte size overflow")?;

        // Initialize reusable GPU `page_first` staging arena before allocating host slab.
        runner.init_hicache_packer(sess, stream)?;

        let replica_group_size = plan.host_kv.kv_replica_group_size.max(1);
        let (kv_slab, is_replica_leader) = if replica_group_size > 1
            && let Some(reg) = shared_registry
        {
            let group_id = rank / replica_group_size;
            let leader = rank.is_multiple_of(replica_group_size);
            (reg.get_or_alloc(group_id, kv_slab_bytes)?, leader)
        } else {
            let _numa = NumaInterleaveGuard::enter();
            let gib = kv_slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            (
                Arc::new(PinnedBuf::zeroed(kv_slab_bytes).with_context(|| {
                    format!(
                        "failed to pin {gib:.2} GiB L2 HiCache Host RAM (rank={rank}); \
                         check available host RAM, container memory limit, and `ulimit -l`, \
                         or pass a smaller `--hicache-gb`"
                    )
                })?),
                true,
            )
        };

        let dma_stream = Stream::new(sess, false)?;
        let compute_ready_ev = Event::new(sess, false)?;
        let dma_done_ev = Event::new(sess, false)?;
        info!(
            rank,
            max_slots,
            rank_budget_bytes = per_rank_bytes,
            replica_group_size,
            is_replica_leader,
            max_state_snapshots = max_gdn_host_bufs,
            kv_slab_mb = format_args!("{:.1}", kv_slab_bytes as f64 / (1024.0 * 1024.0)),
            gdn_slot_kb = format_args!("{:.1}", gdn_slot_bytes as f64 / 1024.0),
            "allocated unified L2 pinned CPU host HiCache slab (batched page_first DMA)"
        );
        Ok(Some(Self {
            kv_slab,
            kv_block_bytes,
            max_slots,
            gdn_slot_bytes,
            replica_group_size,
            is_replica_leader,
            slot_hashes: HashMap::new(),
            gdn_bufs: HashMap::new(),
            gdn_free_bufs: Vec::new(),
            dma_stream,
            compute_ready_ev,
            dma_done_ev,
        }))
    }

    /// True if capturing `src_state_slab_slot` snapshots may invoke `cudaHostAlloc` (`PinnedBuf`).
    pub(super) fn needs_state_slab_capture_alloc(&self, evict_ops: &[HiCacheEvictOp]) -> bool {
        if self.gdn_slot_bytes == 0 || !self.gdn_free_bufs.is_empty() {
            return false;
        }
        evict_ops.iter().any(|op| {
            op.src_state_slab_slot.is_some() && !self.gdn_bufs.contains_key(&op.l2_slot_id)
        })
    }

    fn recycle_gdn_buf(&mut self, l2_slot_id: usize) {
        if let Some(old) = self.gdn_bufs.remove(&l2_slot_id)
            && self.gdn_free_bufs.len() < MAX_RECYCLED_GDN_HOST_BUFS
        {
            self.gdn_free_bufs.push(old);
        }
    }

    fn apply_gdn_drops(&mut self, evict_ops: &[HiCacheEvictOp]) {
        for op in evict_ops {
            if op.l1_block_id == onecat_kv::HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                self.recycle_gdn_buf(op.l2_slot_id);
            }
        }
    }

    /// Which state leaves when they become too many is the scheduler's choice alone (it sends a drop):
    /// a rank that chose for itself could take one that the same step restores.
    fn alloc_or_reuse_gdn_buf(&mut self, l2_slot_id: usize) -> Result<&mut HostSlotBuf> {
        if !self.gdn_bufs.contains_key(&l2_slot_id) {
            let fresh = match self.gdn_free_bufs.pop() {
                Some(b) => b,
                None => match PinnedBuf::zeroed(self.gdn_slot_bytes) {
                    Ok(b) => HostSlotBuf::Pinned(b),
                    Err(e) => {
                        tracing::warn!(
                            slot_mb = self.gdn_slot_bytes / (1024 * 1024),
                            error = %e,
                            "RankHiCacheHost GDN pinned alloc failed (check ulimit -l); degrading slot to pageable host RAM"
                        );
                        HostSlotBuf::Pageable(vec![0u8; self.gdn_slot_bytes])
                    }
                },
            };
            self.gdn_bufs.insert(l2_slot_id, fresh);
        }
        self.gdn_bufs
            .get_mut(&l2_slot_id)
            .ok_or_else(|| anyhow::anyhow!("HiCache gdn_buf missing for l2_slot_id {l2_slot_id}"))
    }

    /// Copies host-resident hybrid state snapshots from `HostStateSlab` into `RankHiCacheHost`
    /// BEFORE `HostStateSlab::execute_demotes` overwrites the evicted `src_state_slab_slot`.
    pub(super) fn capture_state_slab_snapshots(
        &mut self,
        state_slab: &super::host_state_slab::HostStateSlab,
        evict_ops: &[HiCacheEvictOp],
    ) -> Result<()> {
        if self.gdn_slot_bytes == 0 || !evict_ops.iter().any(|op| op.src_state_slab_slot.is_some())
        {
            return Ok(());
        }
        // Finish any prior async D2H into `state_slab` and any prior H2D reading recycled `gdn_bufs`.
        state_slab.sync_stream()?;
        self.dma_stream.sync()?;
        self.apply_gdn_drops(evict_ops);
        let slot_bytes = self.gdn_slot_bytes;
        for op in evict_ops {
            let Some(slab_slot) = op.src_state_slab_slot else {
                continue;
            };
            if op.l2_slot_id >= self.max_slots {
                bail!(
                    "HiCache state-slab capture l2_slot_id {} >= max_slots {}",
                    op.l2_slot_id,
                    self.max_slots
                );
            }
            let buf = self.alloc_or_reuse_gdn_buf(op.l2_slot_id)?;
            state_slab.copy_slot_to_slice(slab_slot, &mut buf.as_mut_slice()[..slot_bytes])?;
            self.slot_hashes.insert(op.l2_slot_id, op.block_hash);
        }
        Ok(())
    }

    pub(super) fn execute_ops(
        &mut self,
        runner: &dyn ModelRunner,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if evict_ops.is_empty() && prefetch_ops.is_empty() {
            return Ok(());
        }
        let dma_raw = self.dma_stream.raw();
        ops_mem::event_record(&self.compute_ready_ev, compute_stream)?;
        ops_mem::stream_wait_event(dma_raw, &self.compute_ready_ev)?;

        // 0. Apply scheduler-driven host GDN snapshot drop directives first so recycled buffers
        //    stay 1:1 synchronized with `L2HostHiCache::enforce_gdn_snapshot_cap`.
        self.apply_gdn_drops(evict_ops);

        // 1. Batch all L1 -> L2 KV evictions into ONE GPU `page_first` gather + coalesced DMA.
        //    When TP ranks share a deduplicated `kv_replica_group` host slab, only the group
        //    leader executes the D2H write, cutting redundant PCIe traffic by 2x-4x.
        let mut kv_evict_batch: Vec<(usize, HostMutPtr)> = Vec::with_capacity(evict_ops.len());
        for op in evict_ops {
            if op.l1_block_id == onecat_kv::HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                continue;
            }
            if op.l2_slot_id >= self.max_slots {
                bail!(
                    "HiCache evict l2_slot_id {} >= max_slots {}",
                    op.l2_slot_id,
                    self.max_slots
                );
            }
            if op.l1_block_id != HICACHE_SKIP_KV_EVICT_L1_BLOCK && self.is_replica_leader {
                let dst = self
                    .kv_slab
                    .as_host_mut_ptr()
                    .byte_add(op.l2_slot_id * self.kv_block_bytes);
                kv_evict_batch.push((op.l1_block_id, dst));
            }
        }
        if !kv_evict_batch.is_empty() {
            runner.evict_kv_blocks_batch_to_host_async(
                &kv_evict_batch,
                dma_raw,
                &self.dma_done_ev,
            )?;
        }

        // 2. Evict any hybrid GDN/QSA-ring/PLE checkpoint slots (per-rank sharded state).
        for op in evict_ops {
            if op.l1_block_id == onecat_kv::HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                continue;
            }
            let prev_hash = self.slot_hashes.get(&op.l2_slot_id).copied();
            if op.src_state_slab_slot.is_some() {
                // Already captured host-to-host from `HostStateSlab` before demotes overwrote it.
                self.slot_hashes.insert(op.l2_slot_id, op.block_hash);
                continue;
            }
            if let Some(gdn_slot) = op.gdn_snapshot_slot
                && self.gdn_slot_bytes > 0
            {
                let buf = self.alloc_or_reuse_gdn_buf(op.l2_slot_id)?;
                runner.evict_gdn_slot_to_host_async(
                    gdn_slot,
                    buf.as_host_mut_ptr(),
                    dma_raw,
                    &self.dma_done_ev,
                )?;
            } else if should_clear_gdn_buf_on_evict(prev_hash, op.block_hash) {
                self.recycle_gdn_buf(op.l2_slot_id);
            }
            self.slot_hashes.insert(op.l2_slot_id, op.block_hash);
        }

        // 3. Batch all L2 -> L1 KV prefetches into ONE coalesced H2D + GPU `page_first` scatter.
        let mut kv_prefetch_batch: Vec<(HostPtr, usize)> = Vec::with_capacity(prefetch_ops.len());
        for op in prefetch_ops {
            if op.l2_slot_id >= self.max_slots {
                bail!(
                    "HiCache prefetch l2_slot_id {} >= max_slots {}",
                    op.l2_slot_id,
                    self.max_slots
                );
            }
            let src = self
                .kv_slab
                .as_host_ptr()
                .byte_add(op.l2_slot_id * self.kv_block_bytes);
            kv_prefetch_batch.push((src, op.dst_l1_block_id));
        }
        if !kv_prefetch_batch.is_empty() {
            runner.prefetch_kv_blocks_batch_from_host_async(
                &kv_prefetch_batch,
                dma_raw,
                &self.dma_done_ev,
            )?;
        }

        // 4. Restore any hybrid GDN/QSA-ring/PLE checkpoint slots.
        for op in prefetch_ops {
            if let Some(dst_gdn_slot) = op.dst_gdn_snapshot_slot
                && self.gdn_slot_bytes > 0
            {
                let buf = self.gdn_bufs.get(&op.l2_slot_id).ok_or_else(|| {
                    anyhow::anyhow!(
                        "HiCache prefetch missing host GDN snapshot for l2_slot_id {}",
                        op.l2_slot_id
                    )
                })?;
                runner.prefetch_gdn_slot_from_host_async(
                    buf.as_host_ptr(),
                    dst_gdn_slot,
                    dma_raw,
                    &self.dma_done_ev,
                )?;
            }
        }

        // If a shared replica slab received D2H evictions on the leader, ensure they complete
        // before returning past the TP barrier so follower ranks observe finished pages on future
        // prefetch steps without race conditions.
        if self.replica_group_size > 1 && self.is_replica_leader && !kv_evict_batch.is_empty() {
            self.dma_stream.sync()?;
        }
        ops_mem::event_record(&self.dma_done_ev, dma_raw)?;
        PagedKvArena::wait_dma_event(compute_stream, &self.dma_done_ev)
    }

    pub(super) fn sync_stream(&self) -> Result<()> {
        self.dma_stream.sync()?;
        Ok(())
    }
}

impl Drop for RankHiCacheHost {
    fn drop(&mut self) {
        let _ = self.dma_stream.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflow_requires_every_rank_and_wake_recomputes_the_limit() {
        let registry = SharedHostKvRegistry::new();
        registry.register_capacity(36_096, 37_682);
        registry.register_capacity(37_773, 37_773);
        assert_eq!(registry.rank_limits(36_096, 37_682), (36_096, 36_096));
        assert_eq!(registry.rank_limits(37_773, 37_773), (36_096, 37_773));

        registry.clear();
        registry.register_capacity(49_904, 60_000);
        registry.register_capacity(49_324, 60_000);
        assert_eq!(registry.rank_limits(49_904, 60_000), (49_324, 60_000));
        assert_eq!(registry.rank_limits(49_324, 60_000), (49_324, 60_000));
    }

    #[test]
    fn hicache_gives_text_all_that_its_state_snapshots_cannot_take() {
        // Mistral 5 Nano with FP8 KV, `--hicache-gb 64`: 17 GB per rank, half of it for the state
        // tier.
        let (kv, state) = (102_528usize, 7_102_464usize);
        let budget = 17_179_869_184usize - 1209 * state;
        for (state_tier, blocks, snapshots) in [(true, 73_334, 151), (false, 41_905, 604)] {
            let text = hicache_text_bytes(budget, state, state_tier);
            assert_eq!(text / kv, blocks);
            let cap = hicache_max_gdn_host_bufs(budget, state, state_tier);
            assert_eq!(cap, snapshots);
            assert!(text + cap * state <= budget);
        }
        assert_eq!(hicache_text_bytes(budget, 0, false), budget);
        assert_eq!(hicache_max_gdn_host_bufs(budget, 0, true), 0);
    }
}

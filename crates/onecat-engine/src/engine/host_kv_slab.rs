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
#[cfg(test)]
pub(super) fn hicache_per_rank_bytes(hicache_cpu_gb: f32, tp_size: usize) -> usize {
    if !hicache_cpu_gb.is_finite() || hicache_cpu_gb <= 0.0 {
        return 0;
    }
    ((hicache_cpu_gb as f64) * (1024.0 * 1024.0 * 1024.0) / (tp_size.max(1) as f64)) as usize
}

/// Spend the per-rank remainder on complete snapshots and KV. Only the KV
/// share is pooled across ranks that store identical blocks.
pub(super) fn hicache_limits(
    bytes: usize,
    state: usize,
    replicas: usize,
    state_tier: bool,
) -> (usize, usize) {
    // With a separate state tier, HiCache only needs room for its spills.
    let reserved = bytes / if state_tier { 8 } else { 2 };
    let slots = reserved.checked_div(state).unwrap_or(0);
    if state != 0 && slots == 0 {
        return (0, 0);
    }
    ((bytes - slots * state) * replicas, slots)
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
    #[cfg(test)]
    pub(super) hicache_cpu_gb: f32,
    pub(super) spec_dynamic: bool,
    /// Configured scheduler draft width (`--mtp-steps`, reconciled at boot).
    /// When non-zero, clamps the pack-native worker-reported width to
    /// `min(reported, configured_mtp_steps)`. `0` disables clamping.
    pub(super) configured_mtp_steps: usize,
    pub(super) uses_ngram_drafter: bool,
    #[cfg(test)]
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
        let (bytes, slots) = hicache_limits(
            hicache_per_rank_bytes(self.hicache_cpu_gb, self.tp_size),
            gdn_host_bytes_per_slot,
            1,
            false,
        );
        self.build_tiered(
            usable_kv_blocks,
            usable_kv_blocks,
            bytes,
            usable_gdn_slots,
            num_gdn_prefix_slots,
            gdn_prefix_slot_start,
            active_mtp_steps,
            active_mtp_max_batch,
            kv_host_bytes_per_block,
            slots,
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
        hicache_snapshot_slots: usize,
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
        if allow_prefix_reuse
            && (!self.has_gdn || hicache_snapshot_slots > 0)
            && kv_host_bytes_per_block > 0
            && prefix_hicache_bytes_per_rank >= kv_host_bytes_per_block
        {
            scheduler.enable_hicache(prefix_hicache_bytes_per_rank, kv_host_bytes_per_block);
            if hicache_snapshot_slots > 0 {
                scheduler.set_hicache_max_gdn_snapshots(hicache_snapshot_slots);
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
    // Common hot blocks, overflow support, and the shared limit for state spill buffers.
    hot_pool: Mutex<(usize, bool, usize)>,
    groups: Mutex<HashMap<usize, Arc<PinnedBuf<u8>>>>,
}

impl SharedHostKvRegistry {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            hot_pool: Mutex::new((usize::MAX, true, usize::MAX)),
            groups: Mutex::default(),
        })
    }

    pub(super) fn clear(&self) {
        self.groups.lock().clear();
        *self.hot_pool.lock() = (usize::MAX, true, usize::MAX);
    }

    pub(super) fn register_capacity(&self, hot: usize, usable: usize, spill: usize) {
        let mut pool = self.hot_pool.lock();
        pool.0 = pool.0.min(hot);
        pool.1 &= hot < usable;
        pool.2 = pool.2.min(spill);
    }

    // A GPU-only rank cannot join the overflow transition or split its DCP calls.
    // Keep the scheduler in the identity-mapped range if any peer stayed resident.
    pub(super) fn rank_limits(&self, hot: usize, usable: usize) -> (usize, usize, usize) {
        let (common_hot, all_tiered, spill) = *self.hot_pool.lock();
        (common_hot, if all_tiered { usable } else { hot }, spill)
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

/// GPU index capacity can bound the virtual pool before its RAM budget is spent.
/// Keep the state slab's reservation intact even when KV replicas share a budget.
pub(super) fn effective_prefix_hicache_bytes(
    plan: &SM70ExecutionPlan,
    world_size: usize,
    active_bytes: Option<usize>,
) -> usize {
    let host = &plan.host_kv;
    if active_bytes.is_some()
        && (!host.active_sparse_enabled() || !plan.enable_prefix_cache || active_bytes == Some(0))
    {
        return 0;
    }
    let available = (host.total_host_ram_bytes as usize / world_size.max(1))
        .saturating_sub(plan.prefix_state.l2_host_bytes_per_rank as usize);
    if host.active_sparse_enabled() {
        available
            .min(host.active_host_bytes_per_rank as usize)
            .saturating_sub(active_bytes.unwrap_or(0))
    } else {
        available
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

#[path = "ram_segments.rs"]
mod segments;
pub(super) use segments::Depot;
use segments::Stripes;

/// Per-rank pinned CPU host slab & dedicated async DMA stream for batched `page_first` L2 HiCache.
pub(super) struct RankHiCacheHost {
    pub(super) budget_bytes: usize,
    kv_slab: Option<Arc<PinnedBuf<u8>>>,
    pub(super) stripes: Option<Stripes>,
    kv_block_bytes: usize,
    max_slots: usize,
    gdn_slot_bytes: usize,
    pub(super) max_gdn_host_bufs: usize,
    replica_group_size: usize,
    is_replica_leader: bool,
    gdn_bufs: HashMap<usize, HostSlotBuf>,
    gdn_free_bufs: Vec<HostSlotBuf>,
    dma_stream: Stream,
    compute_ready_ev: Event,
    dma_done_ev: Event,
}

impl RankHiCacheHost {
    pub(super) fn alloc(
        ctx: &super::rank_worker_init::RankCtx,
        runner: &mut dyn ModelRunner,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let (sess, rank, world_size) = (&ctx.sess, ctx.rank, ctx.world_size);
        let (plan, model_cfg) = (&ctx.plan, &ctx.model_cfg);
        let gdn_slot_bytes = runner.gdn_host_bytes_per_slot();
        let num_prefix_state_slots = runner.num_gdn_prefix_slots();
        if !rank_hicache_slab_enabled(plan, model_cfg, num_prefix_state_slots, gdn_slot_bytes) {
            return Ok(None);
        }
        let kv_block_bytes = runner.kv_host_bytes_per_block();
        let host_backed = runner.l1_hot_kv_blocks() < runner.usable_kv_blocks();
        let per_rank_bytes = effective_prefix_hicache_bytes(
            plan,
            world_size,
            host_backed.then(|| runner.active_kv_host_bytes()),
        );
        // Active pages already live in rank-local RAM and bypass GPU packing.
        let replica_group_size = if host_backed {
            1
        } else {
            plan.host_kv.kv_replica_group_size.max(1)
        };
        let state_tier = super::host_state_slab::rank_state_slab_enabled(
            plan,
            model_cfg,
            num_prefix_state_slots,
            gdn_slot_bytes,
        ) && plan.prefix_state.l2_host_bytes_per_rank as usize >= gdn_slot_bytes;
        let layout = runner.ram_stripe_layout();
        let binding = layout.as_ref().is_some_and(|l| l.pages.is_some());
        let stripes = if host_backed
            && state_tier
            && plan.host_kv.active_sparse_enabled()
            && !plan.prefill_lane.enabled
            && plan.tp_size() == 4
            && plan.dcp_size == 2
            && plan.prefix_state.l2_host_bytes_per_rank as usize
                >= ops_mem::prefaulted_bytes(gdn_slot_bytes)
            && let Some(layout) = layout
        {
            Stripes::new(
                sess,
                rank,
                plan.host_kv.total_host_ram_bytes as usize / world_size,
                layout,
                gdn_slot_bytes,
                plan.dcp_size,
            )?
        } else {
            None
        };
        // Bound pages require owner-aligned history. Keep active pages only
        // when a complete shared pool does not fit.
        if binding && stripes.is_none() {
            return Ok(None);
        }
        let (kv_budget, max_gdn_host_bufs) = if let Some(s) = &stripes {
            runner.enable_ram_stripes();
            (s.slots() * s.charge(), s.count - 2)
        } else {
            hicache_limits(
                per_rank_bytes,
                gdn_slot_bytes,
                replica_group_size,
                state_tier,
            )
        };
        let kv_block_bytes = stripes.as_ref().map_or(kv_block_bytes, Stripes::charge);
        if kv_block_bytes == 0 || kv_budget < kv_block_bytes {
            return Ok(None);
        }
        if !host_backed {
            runner.init_hicache_packer(sess, stream)?;
        }
        let max_slots = kv_budget / kv_block_bytes;
        let kv_slab_bytes = max_slots * kv_block_bytes;
        let (kv_slab, is_replica_leader) = if stripes.is_some() {
            (None, true)
        } else if replica_group_size > 1 {
            let reg = &ctx.shared_host_kv;
            let group_id = rank / replica_group_size;
            let leader = rank.is_multiple_of(replica_group_size);
            (Some(reg.get_or_alloc(group_id, kv_slab_bytes)?), leader)
        } else {
            let _numa = NumaInterleaveGuard::enter();
            let gib = kv_slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let slab = if host_backed {
                PinnedBuf::prefaulted(sess.device_id(), kv_slab_bytes)
            } else {
                PinnedBuf::zeroed(kv_slab_bytes)
            };
            (
                Some(Arc::new(slab.with_context(|| {
                    format!(
                        "failed to pin {gib:.2} GiB L2 HiCache Host RAM (rank={rank}); \
                         check available host RAM, container memory limit, and `ulimit -l`, \
                         or pass a smaller `--hicache-gb`"
                    )
                })?)),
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
            max_gdn_host_bufs,
            kv_slab_mb = format_args!("{:.1}", kv_slab_bytes as f64 / (1024.0 * 1024.0)),
            gdn_slot_kb = format_args!("{:.1}", gdn_slot_bytes as f64 / 1024.0),
            "allocated unified L2 pinned CPU host HiCache slab (batched page_first DMA)"
        );
        Ok(Some(Self {
            budget_bytes: kv_slab_bytes,
            kv_slab,
            stripes,
            kv_block_bytes,
            max_slots,
            gdn_slot_bytes,
            max_gdn_host_bufs,
            replica_group_size,
            is_replica_leader,
            gdn_bufs: HashMap::new(),
            gdn_free_bufs: Vec::new(),
            dma_stream,
            compute_ready_ev,
            dma_done_ev,
        }))
    }

    fn recycle_gdn_buf(&mut self, slot: usize) {
        if let Some(old) = self.gdn_bufs.remove(&slot) {
            if let Some(s) = &self.stripes {
                if let HostSlotBuf::Pinned(b) = old {
                    s.pool.lock().give(b);
                }
            } else if self.gdn_free_bufs.len() < MAX_RECYCLED_GDN_HOST_BUFS {
                self.gdn_free_bufs.push(old);
            }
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
            // The scheduler owns eviction and knows which snapshots are pinned.
            if self.gdn_bufs.len() >= self.max_gdn_host_bufs {
                bail!("HiCache checkpoint assignment exceeds the shared buffer limit");
            }
            let fresh = match (self.gdn_free_bufs.pop(), &self.stripes) {
                (Some(b), _) => b,
                (None, Some(s)) => HostSlotBuf::Pinned(s.pool.lock().take()?),
                (None, None) => match PinnedBuf::zeroed(self.gdn_slot_bytes) {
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
        state_slab: &mut super::host_state_slab::HostStateSlab,
        evict_ops: &[HiCacheEvictOp],
        stream: OnecatStream,
    ) -> Result<()> {
        // Finish any prior async D2H into `state_slab` and any prior H2D reading recycled `gdn_bufs`.
        state_slab.sync_stream()?;
        self.dma_stream.sync()?;
        self.apply_gdn_drops(evict_ops);
        for op in evict_ops {
            match op.l1_block_id {
                onecat_kv::hicache::DROP_PRIVATE_SEGMENT => {
                    state_slab.release_private(op.l2_slot_id)
                }
                onecat_kv::hicache::DROP_HISTORY_SEGMENT => self
                    .stripes
                    .as_mut()
                    .context("missing RAM history stripes")?
                    .release_tail(op.l2_slot_id, stream)?,
                _ => {}
            }
        }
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

        // The earlier CPU handoff, when present, already applied the drops.
        if !evict_ops.iter().any(|op| op.src_state_slab_slot.is_some()) {
            self.apply_gdn_drops(evict_ops);
        }
        // 1. Batch all L1 -> L2 KV evictions into ONE GPU `page_first` gather + coalesced DMA.
        //    When TP ranks share a deduplicated `kv_replica_group` host slab, only the group
        //    leader executes the D2H write, cutting redundant PCIe traffic by 2x-4x.
        let mut kv_evict_batch: Vec<(usize, HostMutPtr)> = Vec::with_capacity(evict_ops.len());
        for op in evict_ops {
            if op.is_drop() {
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
                let dst = if let Some(s) = &mut self.stripes {
                    s.slot(op.l2_slot_id, op.l1_block_id, true)?
                } else {
                    self.kv_slab
                        .as_ref()
                        .context("missing HiCache slab")?
                        .as_host_mut_ptr()
                        .byte_add(op.l2_slot_id * self.kv_block_bytes)
                };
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
            if op.is_drop() {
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
            }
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
            let src = if let Some(s) = &mut self.stripes {
                HostPtr::from_raw_u64(s.slot(op.l2_slot_id, op.dst_l1_block_id, false)?.as_u64())
            } else {
                self.kv_slab
                    .as_ref()
                    .context("missing HiCache slab")?
                    .as_host_ptr()
                    .byte_add(op.l2_slot_id * self.kv_block_bytes)
            };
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
#[path = "host_kv_slab_tests.rs"]
mod tests;

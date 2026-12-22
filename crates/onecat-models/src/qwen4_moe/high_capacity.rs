// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Loads a Qwen4 rank on the high-capacity host KV.
//!
//! The plan fixes the active blocks, borrowable slots and windows for all ranks before any
//! runner is built. [`measure_hostkv_rank`] supplies the memory of one rank for that decision.
//! The runner then allocates what the plan says. The native arenas keep geometry and block
//! numbers but no pages, and only the GPU snapshot slots depend on the memory of this rank.

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{OnecatStream, Session};
use onecat_plan::{HostKvBudget, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::PagedKvArena;
use crate::blocks::gdn_pool::prefix_slots_with_ratio;
use crate::hostkv_active::HostKvDevice;
use crate::hostkv_pool::{HostKvPath, HostKvPoolShape};
use crate::hostkv_view::{HostKvBinding, HostKvViews};
use crate::linear_weight::LinearWeight;

use super::buffers::{
    KvPlacement, Qwen4KvBudgetArgs, compute_qwen4_kv_budget, gdn_slot_bytes, limit_to_free_vram,
};
use super::dflash2_ring::Layout as DraftRing;
use super::hicache::PLE_NGRAM_SLOT_BYTES;
use super::hostkv_snapshot_draft::window_pages;
use super::load_shape::{LoadShape, ple_conv_slot_bytes};
use super::prefill_lane::MAX_LANE_SEQS;
use super::types::Qwen4AttnBlock;
use super::weights::{ResolvedLayers, resolve_hc_weights, resolve_target_layers};

#[cfg(test)]
#[path = "high_capacity_tests.rs"]
mod tests;

/// Snapshot slots every rank keeps on the GPU. The plan charges one draft ring for them.
const FIRST_SNAPSHOT_SLOTS: usize = 1;
/// Pages one query row may read, its own tail included.
const ROW_PAGES: usize = 129;
/// Driver allocations that may appear between the measurement and the runner. The safety
/// margin within the native headroom covers them.
const LOAD_DRIFT_BYTES: usize = 32 << 20;

/// Memory of one loaded rank, in the terms of `onecat_plan::HostKvResources`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostKvRankMemory {
    /// Free VRAM left for the plan's Host KV layout after every other allocation of the rank.
    /// The layout itself charges the index and the DFlash2 context.
    pub device_bytes: u64,
    /// The same without the plan's Prefill Lane: its reserve and state slots stay free.
    /// Equal to `device_bytes` if the plan has no Lane.
    pub device_bytes_without_lane: u64,
    /// One complete state checkpoint without its index rows.
    pub checkpoint_bytes: u64,
    /// Incremental GPU allocation for one more checkpoint beside a Lane.
    pub gpu_slot_bytes: u64,
}

/// Measures a rank after `WeightArena::load_rank` and before its runner exists. The caller
/// collects all ranks, fits the common plan once and builds every runner from the result.
pub fn measure_hostkv_rank(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
) -> Result<HostKvRankMemory> {
    let budget = selected(plan)?;
    let use_hc = arena.has("hyper_connection_mixer.hc_norm.weight");
    let hyper_dim = if use_hc {
        resolve_hc_weights(arena, "hyper_connection_mixer", false)?
            .up
            .out_features()
    } else {
        model_cfg.hidden_size as i32
    };
    let resolved = resolve_target_layers(arena, model_cfg, use_hc)?;
    let stream = sess.compute_stream();
    // Exactly what `HostKvLoad::resolve` finds for a runner built from the same plan.
    let measure = |plan: &SM70ExecutionPlan| -> Result<_> {
        let load = LoadShape::resolve(arena, model_cfg, plan, &resolved, use_hc, stream)?;
        let state = StateBytes::resolve(arena, &load, resolved.layers.len(), hyper_dim);
        let rope = rope_bytes(model_cfg, plan, &load);
        let room = hostkv_room(&load, &state, rope, free_vram(sess)?) as u64;
        Ok((room, load, state))
    };
    let (device_bytes, load, state) = measure(plan)?;
    let device_bytes_without_lane = if plan.prefill_lane.enabled {
        measure(&main_only(plan))?.0
    } else {
        device_bytes
    };
    let ring = planned_ring(budget, &load, FIRST_SNAPSHOT_SLOTS)?;
    Ok(HostKvRankMemory {
        device_bytes,
        device_bytes_without_lane,
        checkpoint_bytes: checkpoint_bytes(&load, &state, ring)? as u64,
        gpu_slot_bytes: state.slot() as u64,
    })
}

/// `plan` as its runner sees it once the Lane was dropped.
fn main_only(plan: &SM70ExecutionPlan) -> SM70ExecutionPlan {
    let mut plan = plan.clone();
    plan.prefill_lane.disable("measuring without the Lane");
    plan
}

fn selected(plan: &SM70ExecutionPlan) -> Result<&HostKvBudget> {
    plan.high_capacity
        .as_ref()
        .context("the plan does not select the high-capacity host KV")
}

fn free_vram(sess: &Session) -> Result<usize> {
    let info = onecat_ops::runtime::device_query(sess.device_id())
        .context("host KV needs the free memory of the device")?;
    Ok(info.free_vram_bytes as usize)
}

/// Per-rank state bytes of one snapshot, by owner.
#[derive(Debug, Clone, Copy)]
struct StateBytes {
    gdn: usize,
    /// Raw index-key rings of the main and native MTP layers.
    raw_k: usize,
    ple: usize,
}

impl StateBytes {
    fn resolve(arena: &WeightArena, load: &LoadShape, layers: usize, hyper_dim: i32) -> Self {
        // The same search as `init_ple_state`.
        let has_ple = (0..layers.max(2)).any(|li| arena.has(&format!("layers.{li}.ple.meta_i64")));
        let ple = if has_ple {
            ple_conv_slot_bytes(hyper_dim)
        } else {
            0
        };
        Self::new(load, ple)
    }

    fn new(load: &LoadShape, ple: usize) -> Self {
        let a = &load.budget;
        Self {
            gdn: gdn_slot_bytes(a),
            raw_k: (a.num_kv_layers + a.mtp_kv_layers) * load.raw_k_slot_bytes(),
            ple,
        }
    }

    fn slot(&self) -> usize {
        self.gdn + self.raw_k + self.ple
    }
}

/// RoPE tables of the target, shared with native MTP, and of DFlash2.
fn rope_bytes(model_cfg: &ModelConfig, plan: &SM70ExecutionPlan, load: &LoadShape) -> usize {
    let draft_dim = load.df_meta.as_ref().map_or(0, |meta| meta[5] as usize);
    plan.max_context.max(1024) * (model_cfg.rotary_dim + draft_dim) * 4
}

/// What `free` leaves for the Host KV layout. The native budget covers activations, weight
/// packs, active GDN slots, the Lane and the runtime headroom. It leaves out the RoPE tables
/// and the small per-slot states, which this deducts together with the first snapshot.
fn hostkv_room(load: &LoadShape, state: &StateBytes, rope: usize, free: usize) -> usize {
    let mut a = load.budget.clone();
    limit_to_free_vram(&mut a, free);
    let native = compute_qwen4_kv_budget(&a);
    let dummy_slots = 1;
    let slots = load.usable_gdn_slots + dummy_slots + FIRST_SNAPSHOT_SLOTS;
    (native.avail_kv_bytes + native.prefix_gdn_budget_bytes)
        .saturating_sub((state.raw_k + state.ple) * slots + state.gdn * FIRST_SNAPSHOT_SLOTS + rope)
}

/// The draft ring with `snapshots` checkpoint slots, or `None` if the plan charged one draft
/// page per block instead. A runner that chose for itself could exceed that charge.
fn planned_ring(
    budget: &HostKvBudget,
    load: &LoadShape,
    snapshots: usize,
) -> Result<Option<DraftRing>> {
    let Some(meta) = load.df_meta.as_deref() else {
        return Ok(None);
    };
    let layout = budget
        .layout()
        .context("host KV needs the live layout of the plan")?;
    // Only per-block storage grows with the block count.
    if layout.device(0, 0)?.draft != layout.device(1, 0)?.draft {
        return Ok(None);
    }
    let a = &load.budget;
    let window = meta.get(10).copied().unwrap_or(0);
    let slots = a.spec_rbuf_nmax + a.phys_gdn_slots + 1 + snapshots;
    DraftRing::new(window, a.block_size, slots, load.df_steps)
        .map(Some)
        .with_context(|| format!("host KV: no DFlash2 ring of {slots} x {window} tokens"))
}

/// The state payload `HostKvSnapshotRunner::layout` reports once the runner exists.
fn checkpoint_bytes(
    load: &LoadShape,
    state: &StateBytes,
    ring: Option<DraftRing>,
) -> Result<usize> {
    let a = &load.budget;
    let draft_blocks = match (load.df_meta.as_deref(), ring) {
        (None, _) => 0,
        (Some(_), Some(ring)) => ring.slot_blocks(),
        (Some(meta), None) => window_pages(meta.get(10).copied().unwrap_or(0), a.block_size)?,
    };
    let ngram = if state.ple > 0 {
        PLE_NGRAM_SLOT_BYTES
    } else {
        0
    };
    Ok(state.slot() + draft_blocks * a.df_kv_per_block + ngram)
}

/// Everything decided before the first allocation of a runner on host KV.
pub(super) struct HostKvLoad {
    shape: HostKvPoolShape,
    /// Active blocks of all ranks without the dummy.
    blocks: usize,
    host_pages: usize,
    max_seqs: usize,
    ring: Option<DraftRing>,
    snapshot_slots: usize,
    snapshot_gdn_bytes: usize,
}

impl HostKvLoad {
    /// `None` unless the plan selects host KV.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve(
        sess: &Session,
        arena: &WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
        load: &LoadShape,
        resolved: &ResolvedLayers,
        hyper_dim: i32,
    ) -> Result<Option<Self>> {
        if plan.high_capacity.is_none() {
            return Ok(None);
        }
        // One layer without an index would read its whole history from RAM.
        let main_indexed = resolved.layers.iter().all(|layer| match &layer.attn {
            Qwen4AttnBlock::FullOrQsa(attn) => attn.indexer.is_some(),
            Qwen4AttnBlock::Gdn(_) => true,
        });
        let mtp_indexed = (0..load.budget.mtp_kv_layers).all(|li| {
            let name = format!("mtp.layers.{li}.self_attn.indexer.index_qk_proj");
            LinearWeight::resolve_opt(arena, &name).is_some()
        });
        ensure!(
            main_indexed && mtp_indexed,
            "host KV needs a QSA index on every main and native MTP attention layer"
        );
        let state = StateBytes::resolve(arena, load, resolved.layers.len(), hyper_dim);
        let rope = rope_bytes(model_cfg, plan, load);
        let room = hostkv_room(load, &state, rope, free_vram(sess)?);
        Self::new(plan, rank, load, &state, room).map(Some)
    }

    /// `room` is this rank's [`HostKvRankMemory::device_bytes`].
    fn new(
        plan: &SM70ExecutionPlan,
        rank: usize,
        load: &LoadShape,
        state: &StateBytes,
        room: usize,
    ) -> Result<Self> {
        let budget = selected(plan)?;
        let a = &load.budget;
        ensure!(
            plan.enable_prefix_cache && !plan.host_kv.active_sparse_enabled(),
            "host KV needs the prefix cache and excludes the tiered KV backend"
        );
        let shape = pool_shape(plan, rank, load)?;
        let charge = budget.device_bytes_per_rank as usize;
        let with_margin = room.saturating_add(LOAD_DRIFT_BYTES);
        ensure!(
            with_margin >= charge,
            "host KV: the plan needs {charge} B on rank {rank}, only {room} B are left after \
             its weights and native state. Fit the plan to all loaded ranks first"
        );

        // The common plan leaves room for a batch of sources when possible. This rank may fit more.
        let ring = planned_ring(budget, load, FIRST_SNAPSHOT_SLOTS)?;
        let slot_bytes = state.slot() + ring.map_or(0, |r| r.slot_blocks() * a.df_kv_per_block);
        // Let the pool absorb small driver allocations only up to the reserved
        // sources. The ratio and the 25% limit still use this rank's measured room.
        let reserved = budget.extra_snapshot_bytes_per_rank as usize;
        let pool_floor = if reserved > 0 && with_margin - charge >= reserved {
            let extra = (plan.prefix_state.l1_gpu_slots - FIRST_SNAPSHOT_SLOTS) * slot_bytes;
            charge.min(room.saturating_sub(extra))
        } else {
            charge
        };
        let (spare_slots, _) = prefix_slots_with_ratio(
            true,
            1,
            slot_bytes,
            0,
            room + state.slot(),
            a.max_batch,
            pool_floor,
            a.prefix_ratio,
        );
        let snapshot_slots = spare_slots.max(FIRST_SNAPSHOT_SLOTS);
        if snapshot_slots < plan.prefix_state.l1_gpu_slots {
            tracing::warn!(
                rank,
                planned = plan.prefix_state.l1_gpu_slots,
                snapshot_slots,
                "host KV: less room for checkpoint sources after the rank fit"
            );
        }
        Ok(Self {
            shape,
            blocks: budget.blocks,
            host_pages: budget.host_pages,
            max_seqs: a.max_batch.max(if shape.lane { MAX_LANE_SEQS } else { 1 }),
            ring: planned_ring(budget, load, snapshot_slots)?,
            snapshot_slots,
            snapshot_gdn_bytes: snapshot_slots * state.gdn,
        })
    }

    /// Allocates the pool shared by both paths, and block numbers without native pages.
    pub(super) fn place(
        &self,
        sess: &Session,
        plan: &SM70ExecutionPlan,
        rank: usize,
        a: &Qwen4KvBudgetArgs,
        stream: OnecatStream,
    ) -> Result<KvPlacement> {
        let kv_arena = PagedKvArena::alloc_dcp(
            sess,
            0,
            self.blocks + 1,
            a.block_size,
            a.local_kv_heads,
            a.head_dim,
            a.kv_codec,
            a.dcp_size,
            plan.dcp_rank(rank),
            stream,
        )?;
        let device = HostKvDevice::new(
            sess,
            self.shape,
            self.blocks,
            self.host_pages,
            self.max_seqs,
            stream,
        )?;
        info!(
            rank,
            blocks = self.blocks,
            host_pages = self.host_pages,
            decode_slots = self.shape.decode_slots,
            extra_slots = self.shape.extra_slots,
            lane = self.shape.lane,
            snapshot_slots = self.snapshot_slots,
            draft_ring_blocks = self.ring.map_or(0, DraftRing::blocks),
            "allocated Qwen4 high-capacity host KV"
        );
        Ok(KvPlacement {
            df_ring: self.ring,
            workspace_bytes: compute_qwen4_kv_budget(a).workspace_bytes,
            total_virtual_blocks: self.blocks,
            kv_arena,
            tiered_kv: None,
            hostkv: Some(Qwen4HostKv {
                device,
                lane_write_rows: self.shape.lane_write_rows,
            }),
            prefix_gdn_budget_bytes: self.snapshot_gdn_bytes,
        })
    }
}

/// The pool the plan charged, once the loaded weights match that charge.
fn pool_shape(plan: &SM70ExecutionPlan, rank: usize, load: &LoadShape) -> Result<HostKvPoolShape> {
    let budget = selected(plan)?;
    let layout = budget
        .layout()
        .context("host KV needs the live layout of the plan")?;
    let a = &load.budget;
    let (geometry, page) = (&layout.geometry, &layout.geometry.page);
    let rows = a.block_size * a.local_kv_heads;
    let page_data_bytes = rows * a.head_dim * a.kv_codec.bytes_per_elem_x2() / 2;
    let page_scale_bytes = if a.kv_codec.has_scales() { rows * 4 } else { 0 };
    let planned = [
        geometry.main_layers,
        geometry.draft.mtp_layers(),
        page.tokens,
        page.data,
        page.scale,
        geometry.index.0,
    ];
    let loaded = [
        a.num_kv_layers,
        a.mtp_kv_layers,
        a.block_size,
        page_data_bytes,
        page_scale_bytes,
        a.qsa_idx_block_bytes,
    ]
    .map(|n| n as u64);
    ensure!(
        planned == loaded,
        "host KV: the plan charged [main layers, MTP layers, page tokens, data, scale, index \
         bytes] = {planned:?}, the loaded weights have {loaded:?}"
    );
    let draft_pages = planned_ring(budget, load, FIRST_SNAPSHOT_SLOTS)?
        .map_or(budget.blocks + 1, DraftRing::blocks);
    let draft_bytes = (draft_pages * a.df_kv_per_block) as u64;
    let draft_charge = layout.device(budget.blocks as u64, 0)?.draft;
    ensure!(
        draft_bytes <= draft_charge,
        "host KV: the DFlash2 context needs {draft_bytes} B, the plan charged {draft_charge} B"
    );

    // Every step a graph or the scheduler can form must fit the planned rows and pages.
    let decode_rows = a.max_batch.max(load.spec_max_batch * (a.spec_steps + 1));
    ensure!(
        decode_rows.max(plan.prefill_chunk) <= budget.main_write_rows
            && decode_rows * ROW_PAGES <= budget.decode_slots,
        "host KV: {decode_rows} decode rows and {} prefill rows exceed the planned {} write \
         rows or {} hot slots",
        plan.prefill_chunk,
        budget.main_write_rows,
        budget.decode_slots
    );
    let lane = budget.lane_window > 0;
    ensure!(
        lane == plan.prefill_lane.enabled,
        "host KV: the Prefill Lane and its planned window disagree"
    );
    Ok(HostKvPoolShape {
        main_layers: a.num_kv_layers,
        mtp_layers: a.mtp_kv_layers,
        decode_slots: budget.decode_slots,
        extra_slots: budget.extra_slots,
        context_pages: plan.max_context.div_ceil(a.block_size),
        lane,
        main_write_rows: budget.main_write_rows,
        lane_write_rows: budget.lane_write_rows,
        page_tokens: a.block_size,
        page_data_bytes,
        page_scale_bytes,
        dcp_size: a.dcp_size,
        dcp_rank: plan.dcp_rank(rank),
    })
}

/// The rank's pool, shared by the Main runner and the Prefill Lane.
pub(super) struct Qwen4HostKv {
    pub(super) device: HostKvDevice,
    lane_write_rows: usize,
}

impl Qwen4HostKv {
    pub(super) fn main_views(
        &self,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<Box<dyn HostKvViews>> {
        Ok(Box::new(self.device.path(
            sess,
            HostKvPath::Main,
            stream,
        )?))
    }

    pub(super) fn lane_views(
        &self,
        lane_sess: &Session,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Box<dyn HostKvViews>> {
        ensure!(
            max_chunk_tokens <= self.lane_write_rows,
            "host KV: Lane chunks of {max_chunk_tokens} tokens exceed the planned {} rows",
            self.lane_write_rows
        );
        Ok(Box::new(self.device.path(
            lane_sess,
            HostKvPath::Lane,
            stream,
        )?))
    }
}

/// Views of one path. `'static` because they own their part of the pool.
type Views<'a> = Option<&'a mut (dyn HostKvViews + 'static)>;

/// Bindings of another KV backend must not get lost silently.
pub(super) fn sync_bindings(
    views: Views<'_>,
    updates: &[HostKvBinding],
    stream: OnecatStream,
) -> Result<()> {
    match views {
        Some(views) => views.sync_bindings(updates, stream),
        None if updates.is_empty() => Ok(()),
        None => bail!(
            "{} host KV bindings for a runner on native KV",
            updates.len()
        ),
    }
}

pub(super) fn lend(views: Views<'_>, lending: bool, stream: OnecatStream) -> Result<()> {
    match views {
        Some(views) => views.lend(lending, stream),
        None if !lending => Ok(()),
        None => bail!("a runner on native KV has no host KV slots to lend"),
    }
}

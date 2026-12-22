// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! High-capacity Host KV reservation and lifecycle checks. Layout owns the
//! allocation arithmetic; this module applies instance-wide budget policy.

use anyhow::{Context, Result, ensure};
use onecat_hostkv::layout::{BlockBound, Draft, Layout, Limits, MAX_BLOCKS, MAX_BYTES, align_up};
use serde::{Deserialize, Serialize};

use crate::{BackendCapabilities, KvCodecKind, SM70ExecutionPlan, VramBudget};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostKvLimit {
    Device,
    Host,
    Native,
    Concurrency,
}

impl From<BlockBound> for HostKvLimit {
    fn from(bound: BlockBound) -> Self {
        match bound {
            BlockBound::Device => Self::Device,
            BlockBound::Host => Self::Host,
            BlockBound::Native => Self::Native,
            BlockBound::Concurrency => Self::Concurrency,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostKvBudget {
    /// Global native blocks, not including the dummy.
    pub blocks: usize,
    /// Per-rank mapped history pages including optional prefix space, not write dummies.
    pub host_pages: usize,
    /// Main-only guaranteed hot slots per layer, not including the dummy.
    pub decode_slots: usize,
    /// Borrowable slots per Main layer (never per MTP layer).
    pub extra_slots: usize,
    /// Main cross-layer read window, not including the dummy.
    pub main_window: usize,
    /// Lane cross-layer read window (0 when disabled), not including the dummy.
    pub lane_window: usize,
    pub main_write_rows: usize,
    pub lane_write_rows: usize,
    /// Pageable snapshot store cap per rank (state and index, in 4 KiB granules).
    /// Zero if one block and its state do not fit. Its directory
    /// (`Layout::snapshot_metadata`) and the pinned staging are charged separately.
    pub snapshot_bytes: usize,
    /// Estimated/actual bytes for one complete state checkpoint, before its index rows.
    pub checkpoint_bytes: usize,
    pub full_context_seqs: usize,
    pub limit: HostKvLimit,
    /// Whole instance limit after the runtime margin and explicit cap.
    pub host_budget_bytes: u64,
    /// Host bytes per rank outside the pageable snapshot store and its directory.
    pub host_arena_bytes_per_rank: u64,
    pub device_bytes_per_rank: u64,
    pub device_base_bytes_per_rank: u64,
    /// GPU checkpoint sources reserved beyond the first, outside the KV pool.
    #[serde(default)]
    pub extra_snapshot_bytes_per_rank: u64,
    /// Calculation input, intentionally not a serialized ABI. A live loader can
    /// supply actual layout data; plan JSON describes the resolved dimensions.
    #[serde(skip)]
    layout: Option<Layout>,
    /// What Main can use if this plan loses its Lane. `None` without one.
    #[serde(skip)]
    pub(crate) main_only: Option<MainLayouts>,
}

/// Layouts of the Main path alone.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MainLayouts {
    /// DFlash2 context, if any, takes one page per block, as it does beside a Lane.
    pub(crate) per_block: Layout,
    /// The same with a DFlash2 ring, and what its longer slots add to a checkpoint.
    pub(crate) ring: Option<(Layout, u64)>,
}

impl MainLayouts {
    /// Choose for preflight and for a lost Lane alike. `fit` takes a layout and the bytes it
    /// adds to a per-block checkpoint, `blocks` reads the B of a result.
    pub(crate) fn fit<T>(
        &self,
        fit: impl Fn(Layout, u64) -> Result<T>,
        blocks: impl Fn(&T) -> usize,
    ) -> Result<T> {
        let Some((layout, wider)) = self.ring else {
            return fit(self.per_block, 0);
        };
        let ring = fit(layout, wider);
        let pages = match layout.geometry.draft {
            Draft::DFlash2(df) => df.pages(0),
            _ => 0,
        };
        match (ring, fit(self.per_block, 0)) {
            (Ok(ring), Ok(per_block)) => {
                let ring_blocks = blocks(&ring);
                let per_block_blocks = blocks(&per_block);
                // The exact fits include the ring's tables and alignment. Page count
                // only breaks ties, preserving the preference for small address spaces.
                if ring_blocks > per_block_blocks
                    || (ring_blocks == per_block_blocks && pages <= ring_blocks as u64)
                {
                    Ok(ring)
                } else {
                    Ok(per_block)
                }
            }
            (Err(_), Ok(per_block)) => Ok(per_block),
            (ring, Err(_)) => ring,
        }
    }
}

/// A new budget decision is only valid before buffers and graphs are built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostKvFit {
    /// Before allocation, retain L/C but allow B to shrink from the boot estimate. B may
    /// only grow if the estimate had a Lane that is gone: nothing sized by B exists yet.
    Load,
    /// After sleep, keep advertised B; resize E and the empty host arena if needed.
    Wake,
    /// Check resident dimensions and cap the still-empty store after graph capture.
    Verify,
}

/// Inputs for [`SM70ExecutionPlan::fit_high_capacity`], shared across all ranks.
#[derive(Clone, Copy)]
pub struct HostKvResources<'a> {
    /// One value per rank, in plan device order. Start with measured free VRAM
    /// (also respect the configured utilization ceiling). Deduct *only* future
    /// native allocations outside `Layout` (e.g. as-yet unallocated GDN slots or
    /// native graph buffers). For Verify, add back resident allocations covered
    /// by `Layout`, at most their charge, so they aren't counted twice. `Layout`
    /// includes the native QSA index and DFlash2 context KV: do not deduct them
    /// separately. Load/Wake must run before allocating B/E-dependent buffers.
    pub device_bytes: &'a [u64],
    /// Total budget for `Layout::host` plus the pageable store. Use one fresh
    /// instance probe. If charged allocations are live, deduct them from the
    /// explicit cap when probing, then add them back here (only the covered
    /// bytes). Do not debit unrelated allocations already reflected in free RAM.
    pub host_bytes: u64,
    /// Largest actual per-rank complete state payload; excludes the QSA index.
    pub checkpoint_bytes: u64,
    /// A native GPU state slot excluding host-only context and block-addressed draft KV.
    /// Only needed before allocating a pool with a Lane.
    pub gpu_slot_bytes: u64,
    /// Optional actual `Layout` from model/device allocations. Required if the
    /// plan came from JSON. Can update byte geometry; the execution shape stays
    /// fixed, except that an unbuilt Lane may be dropped on Load or Wake.
    pub layout: Option<Layout>,
    /// Actual backend capabilities; TQ4 requires its QSA-D256 bit.
    pub backend_caps: BackendCapabilities,
}

fn hostkv_cap_bytes(gib: f64) -> Result<Option<u64>> {
    let bytes = gib * (1u64 << 30) as f64;
    ensure!(
        gib.is_finite() && gib >= 0.0 && bytes < u64::MAX as f64,
        "--hostkv-ram-gb must be finite, non-negative and representable in bytes (got {gib})"
    );
    Ok((gib > 0.0).then_some(bytes as u64))
}

/// Probe once per boot, load check or wake. `configured_gib` is the policy's
/// selected `Some` value (zero means automatic, not an explicit zero cap).
/// Return **additional** available bytes, after debiting the explicit cap for
/// already-live Host KV allocations. See [`HostKvResources::host_bytes`].
pub fn probe_hostkv_budget(configured_gib: f64, live_hostkv_bytes: u64) -> Result<u64> {
    let cap = hostkv_cap_bytes(configured_gib)?.map(|cap| cap.saturating_sub(live_hostkv_bytes));
    crate::host_memory::hostkv_available_bytes(cap)
}

const SNAPSHOT_PAGE_BYTES: u64 = 4096;
const SNAPSHOT_SLAB_BYTES: u64 = 1 << 20;

/// Packed size of one pageable pool. Match `hostkv_snapshot_store::PageShape`:
/// use the slab capacity with least padding per record, preferring larger slabs
/// on ties. Large state records occupy their own slabs.
struct SnapshotPool {
    record_bytes: u64,
    slab_records: u64,
}

impl SnapshotPool {
    fn new(record_bytes: u64) -> Self {
        let rounded = |n| align_up(n * record_bytes, SNAPSHOT_PAGE_BYTES);
        let max = SNAPSHOT_SLAB_BYTES
            .checked_div(record_bytes)
            .unwrap_or(1)
            .max(1);
        let slab_records = (1..=max)
            .min_by(|&a, &b| (rounded(a) * b).cmp(&(rounded(b) * a)).then(b.cmp(&a)))
            .unwrap_or(1);
        Self {
            record_bytes,
            slab_records,
        }
    }

    fn bytes(&self, records: u64) -> u128 {
        let rounded = |n| u128::from(align_up(n * self.record_bytes, SNAPSHOT_PAGE_BYTES));
        let full = u128::from(records / self.slab_records);
        full * rounded(self.slab_records) + rounded(records % self.slab_records)
    }
}

/// Native token offsets and dummy index must fit in signed 32-bit fields.
pub(crate) fn native_blocks(layout: &Layout) -> u64 {
    (i32::MAX as u64 / layout.geometry.page.tokens - 1).min(MAX_BLOCKS)
}

impl HostKvBudget {
    pub fn layout(&self) -> Option<&Layout> {
        self.layout.as_ref()
    }

    pub(crate) fn fit(
        layout: Layout,
        mut limits: Limits,
        checkpoint_bytes: u64,
        previous: Option<(&Self, HostKvFit)>,
    ) -> Result<Self> {
        let host_budget_bytes = limits.host_budget;
        let tp = layout.geometry.tp;
        let share = host_budget_bytes / tp;
        ensure!(
            checkpoint_bytes <= MAX_BYTES,
            "Host KV checkpoint payload is too large"
        );
        let context_pages = layout.context_pages();
        let min_host = layout.host(context_pages, 0)?.total();
        ensure!(
            min_host <= share,
            "Host KV RAM budget {host_budget_bytes} B is below {} B for one {}-token request",
            min_host * tp,
            layout.shape.context
        );
        // Wake and Verify never pass the committed B, and neither does a Load with the
        // planned paths. A Lane lost before Load returns its room to B.
        let cap = previous.filter(|(old, phase)| {
            *phase != HostKvFit::Load || old.lane_window == 0 || layout.shape.lane
        });
        if let Some((old, _)) = cap {
            limits.native_blocks = limits.native_blocks.min(old.blocks as u64);
        }
        let fitted = layout
            .plan(&limits)
            .context("Host KV cannot guarantee one full-length request")?;
        if let Some((old, phase @ (HostKvFit::Wake | HostKvFit::Verify))) = previous {
            ensure!(
                fitted.blocks == old.blocks as u64,
                "Host KV {phase:?} cannot retain {} committed active blocks: {:?} permits {}",
                old.blocks,
                fitted.bound,
                fitted.blocks
            );
        }
        if let Some((old, HostKvFit::Verify)) = previous {
            let device = layout
                .device(fitted.blocks, old.extra_slots as u64)?
                .total();
            ensure!(
                device <= limits.device_avail,
                "Host KV Verify needs {device} B per rank, only {} B fit on the tightest rank",
                limits.device_avail
            );
            // The mapped history cannot shrink. Staging and bookkeeping must
            // still fit, but the pageable checkpoint store has not started yet.
            let host = layout.host(fitted.blocks, old.host_pages as u64)?.total();
            ensure!(
                host <= share,
                "Host KV Verify cannot retain the allocated arena (need {host} B per rank, have {share} B)"
            );
            let mut verified = old.clone();
            verified.host_budget_bytes = old.host_budget_bytes.min(host_budget_bytes);
            // Fit the captured state to the committed budget. The payload of the estimated
            // state is no limit: it may be zero where the captured one can be saved.
            let share = verified.host_budget_bytes / tp;
            let cap = layout.snapshot_payload(share.saturating_sub(host), checkpoint_bytes);
            verified.snapshot_bytes = usize::try_from(cap)?;
            verified.checkpoint_bytes = usize::try_from(checkpoint_bytes)?;
            return Ok(verified);
        }
        // All mapped pages can turn into prefix history, including those that
        // guarantee B. If the active floor already leaves too little for the
        // target ratio, don't reduce B: let the store keep what fits or decline.
        let state = SnapshotPool::new(checkpoint_bytes);
        let index = SnapshotPool::new(layout.geometry.index_block_bytes());
        let mut pages = layout.geometry.local_blocks(fitted.blocks);
        let mut high = MAX_BLOCKS;
        while pages < high {
            let candidate = pages + (high - pages).div_ceil(2);
            // KV pages are local to an owner. Every rank stores its index for
            // every global page, regardless of which owner holds the KV.
            let global_pages = candidate * layout.geometry.dcp();
            let snapshots =
                state.bytes(global_pages.div_ceil(context_pages)) + index.bytes(global_pages);
            let host = layout.host(fitted.blocks, candidate)?.total();
            let fits = u128::from(host) + snapshots <= u128::from(share) && {
                let snapshots = snapshots as u64;
                host + snapshots + layout.snapshot_metadata(snapshots, checkpoint_bytes) <= share
            };
            if fits {
                pages = candidate;
            } else {
                high = candidate - 1;
            }
        }
        let host_arena = layout.host(fitted.blocks, pages)?.total();
        let snapshot_cap = layout.snapshot_payload(share - host_arena, checkpoint_bytes);
        let limit = match cap {
            Some((old, _))
                if fitted.bound == BlockBound::Native && fitted.blocks == old.blocks as u64 =>
            {
                old.limit
            }
            _ => fitted.bound.into(),
        };
        Ok(Self {
            blocks: fitted.blocks as usize,
            host_pages: pages as usize,
            main_window: layout.main_window() as usize,
            lane_window: layout.lane_window() as usize,
            decode_slots: layout.decode_slots() as usize,
            extra_slots: fitted.extra as usize,
            main_write_rows: layout.shape.main_write_rows as usize,
            lane_write_rows: layout.shape.lane_write_rows as usize,
            snapshot_bytes: usize::try_from(snapshot_cap)?,
            checkpoint_bytes: checkpoint_bytes as usize,
            full_context_seqs: fitted.full_requests as usize,
            limit,
            host_budget_bytes,
            host_arena_bytes_per_rank: host_arena,
            device_bytes_per_rank: fitted.device.total(),
            device_base_bytes_per_rank: fitted.device_base.total(),
            extra_snapshot_bytes_per_rank: 0,
            layout: Some(layout),
            main_only: None,
        })
    }

    /// Protect up to one batch of GPU checkpoint sources before lending surplus memory.
    /// B is already fixed, and the native floor already pays for the first slot.
    pub(crate) fn reserve_batch(
        &mut self,
        layout: &Layout,
        limits: Limits,
        slot: u64,
        ratio: f32,
    ) -> Result<usize> {
        if self.extra_slots == 0 || self.snapshot_bytes == 0 {
            return Ok(1);
        }
        let batch = limits.max_requests as usize;
        let (slots, _) = crate::compute_unified_prefix_state_slots(
            true,
            slot,
            limits.device_avail.saturating_add(slot),
            batch,
            self.device_base_bytes_per_rank,
            ratio,
        );
        let target = slots.min(batch).max(1);
        self.extra_snapshot_bytes_per_rank = (target - 1) as u64 * slot;
        let available = limits.device_avail - self.extra_snapshot_bytes_per_rank;
        if self.device_bytes_per_rank > available {
            let blocks = self.blocks as u64;
            let extra = layout.extra_slots(blocks, available)?;
            self.extra_slots = extra as usize;
            self.device_bytes_per_rank = layout.device(blocks, extra)?.total();
        }
        Ok(target)
    }

    pub(crate) fn update_vram(&self, vram: &mut VramBudget, layout: &Layout) {
        // Retain the native convention: count one dummy in the address space,
        // never in advertised capacity. The byte total includes nonlinear costs.
        vram.num_kv_blocks = self.blocks + 1;
        vram.kv_capacity_tokens = self.blocks * layout.geometry.page.tokens as usize;
        vram.kv_block_bytes = layout.geometry.index_block_bytes();
        vram.kv_cache_bytes = self.device_bytes_per_rank;
        vram.gdn_state_bytes += self.extra_snapshot_bytes_per_rank;
    }
}

impl SM70ExecutionPlan {
    /// Refit a selected high-capacity backend from measurements on every rank.
    /// Use `Load` before allocation, `Verify` after capture, and `Wake` on the
    /// *final* plan saved before sleep. On failure this leaves the plan intact;
    /// in particular the engine must not wake at a smaller advertised B.
    /// Use `high_capacity.blocks + 1` for the native pool; `high_capacity.blocks`
    /// and all windows/pages are dummy-free. Skip all legacy cache plans when
    /// `high_capacity.is_some()`, including runtime automatic budget probes.
    pub fn fit_high_capacity(
        &mut self,
        phase: HostKvFit,
        resources: HostKvResources<'_>,
    ) -> Result<()> {
        let old = self
            .high_capacity
            .as_ref()
            .context("Host KV was not selected")?;
        ensure!(
            resources.device_bytes.len() == self.tp_size,
            "Host KV needs a memory measurement for each of the {} ranks",
            self.tp_size
        );
        let device_avail = resources
            .device_bytes
            .iter()
            .copied()
            .min()
            .context("no rank measurements")?;
        if self.kv_codec == KvCodecKind::Tq4Nc {
            ensure!(
                resources
                    .backend_caps
                    .contains(BackendCapabilities::KV_TQ4_QSA_D256),
                "Host KV TQ4-NC requires the backend KV_TQ4_QSA_D256 capability"
            );
        }
        let layout = resources
            .layout
            .or(old.layout)
            .context("Host KV needs a live Layout after plan deserialization")?;
        let layout = Layout::new(layout.geometry, layout.shape, layout.meta)?;
        ensure!(
            layout.shape.context == self.max_context as u64
                && layout.geometry.tp == self.tp_size as u64
                && layout.geometry.page.tokens == self.block_size as u64
                && layout.decode_slots() == old.decode_slots as u64
                && layout.main_window() == old.main_window as u64
                && layout.shape.main_write_rows == old.main_write_rows as u64
                && if layout.shape.lane {
                    layout.shape.lane_write_rows == old.lane_write_rows as u64
                        && layout.lane_window() == old.lane_window as u64
                } else {
                    old.lane_window == 0 || phase != HostKvFit::Verify
                },
            "Host KV live layout changes the planned execution shape"
        );
        let configured_gib = self
            .scheduler
            .hostkv_ram_gb
            .context("Host KV RAM policy missing")?;
        let host_budget = resources
            .host_bytes
            .min(hostkv_cap_bytes(configured_gib)?.unwrap_or(u64::MAX));
        let limits = Limits {
            device_avail,
            host_budget,
            native_blocks: native_blocks(&layout),
            max_requests: self.max_concurrency as u64,
        };
        let mut fitted = HostKvBudget::fit(
            layout,
            limits,
            resources.checkpoint_bytes,
            Some((old, phase)),
        )?;
        fitted.main_only = old.main_only.filter(|_| layout.shape.lane);
        if phase != HostKvFit::Verify {
            let slots = fitted.reserve_batch(
                &layout,
                limits,
                resources.gpu_slot_bytes,
                self.scheduler.prefix_state_vram_ratio,
            )?;
            self.vram.gdn_state_bytes -= old.extra_snapshot_bytes_per_rank;
            self.prefix_state.l1_gpu_slots = slots;
            fitted.update_vram(&mut self.vram, &layout);
            if !layout.shape.lane && self.prefill_lane.enabled {
                self.vram.activation_workspace_bytes = self
                    .vram
                    .activation_workspace_bytes
                    .saturating_sub(self.prefill_lane.estimated_vram_reserve_bytes as u64);
                self.prefill_lane
                    .disable("Host KV Lane not present in the live layout");
            }
        }
        self.high_capacity = Some(fitted);
        Ok(())
    }

    /// The same without the Lane of the plan, before Load or Wake allocates anything. Main gets
    /// its own read table and DFlash2 storage, as if it had been planned alone. C, K, L and
    /// the commitments of `phase` stay. `checkpoint_bytes` is still that of the present plan.
    pub fn fit_high_capacity_main_only(
        &mut self,
        phase: HostKvFit,
        resources: HostKvResources<'_>,
    ) -> Result<()> {
        let old = self.high_capacity.as_ref();
        let Some(main) = old.and_then(|old| old.main_only) else {
            return self.fit_high_capacity(phase, resources);
        };
        let fit = |layout, wider| {
            let mut plan = self.clone();
            let resources = HostKvResources {
                layout: Some(layout),
                checkpoint_bytes: resources.checkpoint_bytes.saturating_add(wider),
                ..resources
            };
            plan.fit_high_capacity(phase, resources).map(|()| plan)
        };
        let blocks = |plan: &Self| plan.high_capacity.as_ref().map_or(0, |fit| fit.blocks);
        *self = main.fit(fit, blocks)?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "high_capacity_tests.rs"]
mod tests;

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! One Host KV plan for all ranks of an instance.
//!
//! Ranks meet once per boot or wake, after their weights and before any buffer that depends
//! on the block count. Each brings what `measure_hostkv_rank` left for the Host KV layout, the
//! figure its runner checks again. The first one through refits the plan to the tightest rank
//! and the others copy the result. If that plan cannot hold the optional Prefill Lane, all
//! ranks go on without it. An explicit `--compact-prefill-lane` fails instead.
//! The coordinator checks it again once every rank has captured its graphs. The first
//! successful check fixes the block count for later wakes.

use std::sync::{Arc, Barrier, mpsc};

use super::history_io;
use super::types::{RankInitReport, WorkerCmd};

use anyhow::{Context, Result, bail, ensure};
use onecat_models::ModelRunner;
use onecat_models::qwen4_moe::HostKvRankMemory;
use onecat_ops::device_query;
use onecat_plan::{
    BackendCapabilities, HostKvBudget, HostKvFit, HostKvResources, SM70ExecutionPlan, VramBudget,
    probe_hostkv_budget,
};
use parking_lot::Mutex;
use tracing::{info, warn};

/// Weights are resident, nothing sized by the plan is.
#[derive(Clone, Copy)]
pub(super) struct LoadedMemory {
    pub(super) arena_bytes: u64,
    pub(super) free_bytes: u64,
    pub(super) total_bytes: u64,
}

#[derive(Clone, Copy)]
struct Captured {
    free_bytes: u64,
    blocks: usize,
    checkpoint_bytes: u64,
}

#[derive(Clone, Copy)]
struct RankMemory {
    free_after_load: u64,
    measured: HostKvRankMemory,
    captured: Option<Captured>,
}

struct State {
    plan: SM70ExecutionPlan,
    /// The boot plan, then the last one `verify` accepted. Each wake starts from it, so a
    /// failed one that dropped the Lane does not decide for the next.
    committed: SM70ExecutionPlan,
    /// `Load` during boot, then `Wake`.
    phase: HostKvFit,
    /// `None` without a Lane. Otherwise the part of its reserve that is still allocated: its
    /// sessions and communicators outlive sleep.
    lane: Option<u64>,
    caps: BackendCapabilities,
    ranks: Vec<Option<RankMemory>>,
    /// Result of this boot or wake. A failed weight load settles it before the refit.
    outcome: Option<Result<(), String>>,
}

pub(super) struct HostKvFitTable(Mutex<State>);

// Wake reports only the outer rank error over HTTP. Log the capacity shortfall once,
// while all ranks still share the fit result.
fn report_fit_failure(error: &anyhow::Error) {
    warn!(reason = %format_args!("{error:#}"), "Host KV capacity check failed");
}

/// Host bytes still available to the whole instance, and what the backend library can do.
pub(super) fn probe(configured_gib: f64) -> Result<(u64, BackendCapabilities)> {
    // Nothing of this boot or wake is allocated yet, and sleep freed the previous arena.
    let host_bytes = probe_hostkv_budget(configured_gib, 0)?;
    let info = onecat_ops::query_backend_info()?;
    Ok((host_bytes, BackendCapabilities::from_backend_info(&info)))
}

/// Device bytes of `Layout` that are still free after graph capture: the read tables of the
/// Lane's own views. Its window, write staging and mappings are parts of the pool that the Main
/// runner allocates, so they are already missing from the free memory.
fn lane_deferred(budget: &HostKvBudget) -> Result<u64> {
    let layout = budget.layout().context("Host KV plan has no layout")?;
    Ok(layout.lane_context_bytes())
}

/// Physical room for `Layout` once Main is resident: free bytes plus what Main already holds,
/// at most its charge. The utilization ceiling is a load-time limit. The optional Lane has its
/// own check, so what it has yet to allocate must not fail Main.
fn room_after_capture(free_after_load: u64, free: u64, resident: u64, deferred: u64) -> u64 {
    free + free_after_load.saturating_sub(free).min(resident) + deferred
}

/// Free memory of every device, or `None` if one cannot be read.
pub(super) fn free_bytes(devices: &[i32]) -> Option<Vec<u64>> {
    let free = |&id| device_query(id).ok().map(|info| info.free_vram_bytes);
    devices.iter().map(free).collect()
}

/// What every device lost at least between two readings.
pub(super) fn least_taken(before: &[u64], after: &[u64]) -> u64 {
    let taken = before.iter().zip(after).map(|(b, a)| b.saturating_sub(*a));
    taken.min().unwrap_or(0)
}

impl State {
    /// The plan a rank measures its memory with and builds its runner from. The Lane decides
    /// native memory in both, so they must agree on it. What a sleeping Lane kept is missing
    /// from the free memory. Take it off the reserve, and off the ceiling to leave that as is.
    fn rank_plan(&self) -> SM70ExecutionPlan {
        let mut plan = self.plan.clone();
        match self.lane {
            Some(kept) => {
                let (lane, vram) = (&mut plan.prefill_lane, &mut plan.vram);
                lane.estimated_vram_reserve_bytes = lane
                    .estimated_vram_reserve_bytes
                    .saturating_sub(kept as usize);
                vram.usable_vram_bytes = vram.usable_vram_bytes.saturating_sub(kept);
            }
            None if plan.prefill_lane.enabled => {
                plan.prefill_lane.disable("Prefill Lane pool inactive");
            }
            None => {}
        }
        plan
    }

    fn loaded(&mut self, rank: usize, mem: LoadedMemory, measured: HostKvRankMemory) -> VramBudget {
        let plan = self.rank_plan();
        let ceiling = plan.vram.usable_vram_bytes;
        info!(
            rank,
            phase = ?self.phase,
            total_bytes = mem.total_bytes,
            arena_bytes = mem.arena_bytes,
            free_after_load = mem.free_bytes,
            // Contexts, sessions, what a sleeping Lane kept, and other processes.
            other_bytes = mem.total_bytes.saturating_sub(mem.free_bytes + mem.arena_bytes),
            ceiling_bytes = ceiling,
            ceiling_left = ceiling.saturating_sub(mem.arena_bytes),
            lane_reserve_bytes = plan.prefill_lane.estimated_vram_reserve_bytes,
            lane_kept_bytes = self.lane,
            hostkv_room_bytes = measured.device_bytes,
            hostkv_room_without_lane = measured.device_bytes_without_lane,
            checkpoint_bytes = measured.checkpoint_bytes,
            "Host KV: rank memory after loading weights"
        );
        self.ranks[rank] = Some(RankMemory {
            free_after_load: mem.free_bytes,
            measured,
            captured: None,
        });
        plan.vram
            .for_loaded_rank(mem.arena_bytes, mem.free_bytes, plan.block_size)
    }

    fn refit(&mut self, host_bytes: u64, caps: BackendCapabilities) -> Result<()> {
        let measured = self
            .ranks
            .iter()
            .map(|rank| rank.map(|r| r.measured))
            .collect::<Option<Vec<_>>>()
            .context("a rank did not measure its device memory")?;
        let checkpoint_bytes = measured.iter().map(|m| m.checkpoint_bytes).max();
        let old = self.plan.high_capacity.as_ref();
        let old = old.context("Host KV was not selected")?;
        let (old_blocks, old_base) = (old.blocks, old.device_base_bytes_per_rank);
        let phase = self.phase;
        // On failure the plan is unchanged.
        let fit = |plan: &mut SM70ExecutionPlan, rooms: &[u64], lane: bool| {
            let resources = HostKvResources {
                device_bytes: rooms,
                host_bytes,
                checkpoint_bytes: checkpoint_bytes.unwrap_or(0),
                gpu_slot_bytes: measured.iter().map(|m| m.gpu_slot_bytes).max().unwrap_or(0),
                layout: None,
                backend_caps: caps,
            };
            let fitted = if lane {
                plan.fit_high_capacity(phase, resources)
            } else {
                plan.fit_high_capacity_main_only(phase, resources)
            };
            fitted.with_context(|| {
                format!(
                    "Host KV does not fit after loading weights ({phase:?}, {host_bytes} host \
                     bytes, device bytes per rank {rooms:?}, {old_base} planned for {old_blocks} \
                     blocks)"
                )
            })
        };
        let mut rooms: Vec<_> = measured.iter().map(|m| m.device_bytes).collect();
        if self.lane.is_none() {
            fit(&mut self.plan, &rooms, false)?;
        } else if let Err(error) = fit(&mut self.plan, &rooms, true) {
            if self.plan.scheduler.compact_prefill_lane {
                return Err(error);
            }
            // Nothing sized by the plan exists yet on any rank. What a sleeping Lane kept is
            // already missing from the rooms, and `admit_lane` has its pool shut down later.
            let reason = format!("no room for the Prefill Lane: {error:#}");
            rooms = measured
                .iter()
                .map(|m| m.device_bytes_without_lane)
                .collect();
            fit(&mut self.plan, &rooms, false).with_context(|| reason.clone())?;
            warn!(%reason, "Host KV: continuing without the Prefill Lane on all ranks");
            self.plan.prefill_lane.disable(reason);
            self.lane = None;
        }
        self.caps = caps;
        if let Some(budget) = &self.plan.high_capacity {
            info!(
                phase = ?self.phase,
                device_room_per_rank = ?rooms,
                device_charge_bytes = budget.device_bytes_per_rank,
                device_base_bytes = budget.device_base_bytes_per_rank,
                host_bytes,
                planned_blocks = old_blocks,
                blocks = budget.blocks,
                limit = ?budget.limit,
                extra_slots = budget.extra_slots,
                lane_window = budget.lane_window,
                "Host KV: common plan for all loaded ranks"
            );
        }
        Ok(())
    }

    fn verify(&mut self, probe: impl FnOnce(f64, u64) -> Result<u64>) -> Result<()> {
        let budget = self.plan.high_capacity.clone();
        let budget = budget.context("Host KV was not selected")?;
        let deferred = lane_deferred(&budget)?;
        let resident = budget.device_bytes_per_rank.saturating_sub(deferred);
        let mut rooms = Vec::with_capacity(self.ranks.len());
        let mut checkpoint_bytes = 0;
        for (rank, mem) in self.ranks.iter().enumerate() {
            let (mem, captured) = mem
                .and_then(|m| Some((m, m.captured?)))
                .with_context(|| format!("rank {rank} did not finish Host KV initialization"))?;
            ensure!(
                captured.blocks == budget.blocks,
                "rank {rank} allocated {} KV blocks, not the {} of the common Host KV plan",
                captured.blocks,
                budget.blocks
            );
            let taken = mem.free_after_load.saturating_sub(captured.free_bytes);
            info!(
                rank,
                free_after_load = mem.free_after_load,
                free_after_capture = captured.free_bytes,
                taken_bytes = taken,
                hostkv_resident_bytes = resident,
                native_bytes = taken.saturating_sub(resident),
                lane_deferred_bytes = deferred,
                checkpoint_bytes = captured.checkpoint_bytes,
                "Host KV: rank memory after graph capture"
            );
            rooms.push(room_after_capture(
                mem.free_after_load,
                captured.free_bytes,
                resident,
                deferred,
            ));
            checkpoint_bytes = captured.checkpoint_bytes.max(checkpoint_bytes);
        }
        // Only the mapped pages are live. Staging, directory growth and snapshot
        // payloads are future charges. The probe debits the explicit cap once.
        let layout = budget.layout().context("Host KV layout missing")?;
        let live = layout
            .host(budget.blocks as u64, budget.host_pages as u64)?
            .kv
            * layout.geometry.tp;
        let configured = self
            .plan
            .scheduler
            .hostkv_ram_gb
            .context("Host KV RAM policy missing")?;
        let additional = probe(configured, live)?;
        let resources = HostKvResources {
            device_bytes: &rooms,
            host_bytes: budget
                .host_budget_bytes
                .min(live.saturating_add(additional)),
            checkpoint_bytes,
            gpu_slot_bytes: 0,
            layout: None,
            backend_caps: self.caps,
        };
        self.plan
            .fit_high_capacity(HostKvFit::Verify, resources)
            .context("Host KV does not fit after graph capture")?;
        let budget = self
            .plan
            .high_capacity
            .as_ref()
            .context("Host KV budget missing")?;
        info!(
            phase = ?self.phase,
            ram_cap_gib = self.plan.scheduler.hostkv_ram_gb.filter(|&gib| gib > 0.0),
            host_budget_bytes = budget.host_budget_bytes,
            blocks = budget.blocks,
            full_context_seqs = budget.full_context_seqs,
            limit = ?budget.limit,
            extra_slots = budget.extra_slots,
            host_pages_per_rank = budget.host_pages,
            snapshot_bytes_per_rank = budget.snapshot_bytes,
            serial_save = self.plan.scheduler.hostkv_serial_save,
            "Host KV plan holds on all ranks"
        );
        if budget.snapshot_bytes == 0 {
            warn!(
                blocks = budget.blocks,
                "No RAM budget left for Host KV snapshots. Active KV and GPU prefix caching remain enabled, but prefixes cannot be restored from RAM."
            );
        }
        Ok(())
    }
}

impl HostKvFitTable {
    /// `None` unless the plan selected Host KV. Call once the Lane's driver support is known.
    pub(super) fn for_plan(plan: &SM70ExecutionPlan) -> Option<Arc<Self>> {
        plan.high_capacity.as_ref()?;
        Some(Arc::new(Self(Mutex::new(State {
            phase: HostKvFit::Load,
            lane: plan.prefill_lane.enabled.then_some(0),
            caps: BackendCapabilities::default(),
            ranks: vec![None; plan.tp_size],
            outcome: None,
            plan: plan.clone(),
            committed: plan.clone(),
        }))))
    }

    /// The plan for `measure_hostkv_rank`.
    pub(super) fn rank_plan(&self) -> SM70ExecutionPlan {
        self.0.lock().rank_plan()
    }

    /// Exchange one rank's weights for the plan to build its runner from: common Host KV
    /// dimensions with this rank's own weight figures. Every rank must call this once, also
    /// after a failed load, or its peers never leave `barrier`. `probe` runs on one rank.
    pub(super) fn join<T>(
        &self,
        rank: usize,
        barrier: &Barrier,
        loaded: Result<(T, LoadedMemory, HostKvRankMemory)>,
        probe: impl FnOnce(f64) -> Result<(u64, BackendCapabilities)>,
    ) -> Result<(T, SM70ExecutionPlan)> {
        let loaded = {
            let mut st = self.0.lock();
            match loaded {
                Ok((weights, mem, measured)) => Ok((weights, st.loaded(rank, mem, measured))),
                Err(error) => {
                    st.outcome.get_or_insert_with(|| {
                        Err(format!("rank {rank} failed to load weights: {error:#}"))
                    });
                    Err(error)
                }
            }
        };
        barrier.wait();
        let (weights, vram) = loaded?;

        let mut st = self.0.lock();
        if st.outcome.is_none() {
            let gib = st.plan.scheduler.hostkv_ram_gb;
            let fitted = gib
                .context("Host KV RAM policy missing")
                .and_then(probe)
                .and_then(|(host_bytes, caps)| st.refit(host_bytes, caps))
                .inspect_err(report_fit_failure);
            st.outcome = Some(fitted.map_err(|error| format!("{error:#}")));
        }
        if let Some(Err(error)) = &st.outcome {
            bail!("{error}");
        }
        let mut plan = st.rank_plan();
        plan.vram.usable_vram_bytes = vram.usable_vram_bytes;
        plan.vram.estimated_weights_bytes = vram.estimated_weights_bytes;
        Ok((weights, plan))
    }

    /// Record what this rank holds after graph capture.
    pub(super) fn captured(
        &self,
        rank: usize,
        free_bytes: u64,
        runner: &mut dyn ModelRunner,
    ) -> Result<super::hostkv_progress::HistoryConfig> {
        let blocks = runner.usable_kv_blocks();
        let store = runner.hostkv_snapshot();
        let store = store.context("this model has no Host KV prefix checkpoints")?;
        let layout = store.layout()?;
        let checkpoint_bytes = layout.state_bytes as u64;
        self.record(
            rank,
            Captured {
                free_bytes,
                blocks,
                checkpoint_bytes,
            },
        );
        let state = self.0.lock();
        let budget = state
            .plan
            .high_capacity
            .as_ref()
            .context("missing Host KV plan after load")?;
        super::hostkv_progress::HistoryConfig::new(layout, budget)
    }

    fn record(&self, rank: usize, captured: Captured) {
        if let Some(mem) = &mut self.0.lock().ranks[rank] {
            mem.captured = Some(captured);
        }
    }

    /// Check the plan once on the coordinator, before any prefix work can start.
    pub(super) fn activate(
        &self,
        reports: &mut [RankInitReport],
        workers: &[mpsc::Sender<WorkerCmd>],
    ) -> Result<SM70ExecutionPlan> {
        let serial = self.0.lock().plan.scheduler.hostkv_serial_save;
        self.finish(probe_hostkv_budget, |budget| {
            let copies = history_io::config(budget.pageable_bytes(), serial);
            let (tx, rx) = mpsc::channel();
            for worker in workers {
                worker
                    .send(WorkerCmd::StartHostKv(copies.clone(), tx.clone()))
                    .map_err(|_| anyhow::anyhow!("Host KV worker stopped before startup"))?;
            }
            drop(tx);
            for _ in workers {
                rx.recv()??;
            }
            for report in reports {
                if let Some(config) = &mut report.history {
                    config.apply_budget(budget);
                }
            }
            Ok(())
        })
    }

    fn finish(
        &self,
        probe: impl FnOnce(f64, u64) -> Result<u64>,
        start: impl FnOnce(&HostKvBudget) -> Result<()>,
    ) -> Result<SM70ExecutionPlan> {
        let mut st = self.0.lock();
        st.verify(probe).inspect_err(report_fit_failure)?;
        start(
            st.plan
                .high_capacity
                .as_ref()
                .context("Host KV budget missing")?,
        )?;
        st.phase = HostKvFit::Wake;
        st.committed = st.plan.clone();
        Ok(st.plan.clone())
    }

    #[cfg(test)]
    fn verify(&self) -> Result<SM70ExecutionPlan> {
        self.finish(|_, _| Ok(u64::MAX), |_| Ok(()))
    }

    /// Whether the tightest rank can still take the Lane's runner after graph capture. Call
    /// after `verify`.
    pub(super) fn admit_lane(&self) -> Result<()> {
        let st = self.0.lock();
        let budget = st.plan.high_capacity.as_ref();
        let deferred = lane_deferred(budget.context("Host KV was not selected")?)?;
        let captured = st.ranks.iter().map(|r| r.and_then(|r| r.captured));
        let free = captured
            .enumerate()
            .map(|(rank, c)| (c.map_or(0, |c| c.free_bytes), rank));
        let (free, rank) = free.min().context("no rank measurements")?;
        let mut lane = st.rank_plan().prefill_lane;
        info!(
            rank,
            free_after_capture = free,
            lane_deferred_bytes = deferred,
            lane_reserve_bytes = lane.estimated_vram_reserve_bytes,
            "Host KV: tightest rank for the Prefill Lane"
        );
        lane.apply_capture_budget(rank, free.saturating_sub(deferred));
        match lane.disabled_reason {
            Some(reason) if !lane.enabled => bail!(reason),
            _ => Ok(()),
        }
    }

    /// Return to the committed plan and forget all measurements. Call before the ranks start to
    /// wake. `lane_kept` is the memory a sleeping Lane still holds on every device, `None` if
    /// there is no Lane. One that is gone stays gone, so its window and reserve are not taken
    /// again.
    pub(super) fn begin_wake(&self, lane_kept: Option<u64>) {
        let mut st = self.0.lock();
        st.plan = st.committed.clone();
        let lane = &st.plan.prefill_lane;
        let (enabled, reserve) = (lane.enabled, lane.estimated_vram_reserve_bytes as u64);
        st.lane = lane_kept.filter(|_| enabled).map(|kept| kept.min(reserve));
        st.outcome = None;
        st.ranks.fill(None);
    }
}

#[cfg(test)]
#[path = "hostkv_fit_tests.rs"]
mod tests;

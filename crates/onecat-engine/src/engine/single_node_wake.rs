// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::types::{
    RankInitReport, SchedulerRebuildConfig, WorkerCmd, WorkerResult, intersect_captured_spec_ks,
};
use crate::scheduler::ContinuousScheduler;
use anyhow::{Result, bail};
use onecat_plan::SpecAccelPolicy;
use std::sync::mpsc as std_mpsc;
use std::time::Instant;

pub(super) fn execute_sleep_workers(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<(u64, u64)> {
    for tx in worker_txs {
        if tx.send(WorkerCmd::Sleep).is_err() {
            bail!("rank worker channel closed during Sleep");
        }
    }
    let mut total_freed = 0u64;
    let mut total_remaining = 0u64;
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        match rx.recv() {
            Ok(Ok(WorkerResult::Slept {
                freed_vram_bytes,
                remaining_vram_bytes,
            })) => {
                total_freed = total_freed.saturating_add(freed_vram_bytes);
                total_remaining = total_remaining.saturating_add(remaining_vram_bytes);
            }
            Ok(Ok(_)) => bail!("unexpected WorkerResult variant from rank {rank} during Sleep"),
            Ok(Err(e)) => bail!("rank {rank} failed to sleep: {e}"),
            Err(_) => bail!("rank {rank} worker channel closed during Sleep"),
        }
    }
    Ok((total_freed, total_remaining))
}

pub(super) fn execute_wake_workers(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<(f64, Vec<RankInitReport>)> {
    let t0 = Instant::now();
    for tx in worker_txs {
        if tx.send(WorkerCmd::Wake).is_err() {
            bail!("rank worker channel closed during Wake");
        }
    }
    // Drain every response even after a peer error. An unread Woken reply would otherwise
    // be consumed by the next wake attempt.
    let mut reports = Vec::with_capacity(worker_done_rxs.len());
    let mut failure = None;
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        let err = match rx.recv() {
            Ok(Ok(WorkerResult::Woken(rep))) => {
                reports.push(*rep);
                continue;
            }
            Ok(Ok(_)) => {
                anyhow::anyhow!("unexpected WorkerResult variant from rank {rank} during Wake")
            }
            Ok(Err(e)) => e.context(format!("rank {rank} failed to wake")),
            Err(_) => bail!("rank {rank} worker channel closed during Wake"),
        };
        failure.get_or_insert(err);
    }
    if let Some(err) = failure {
        if !reports.is_empty() {
            execute_sleep_workers(worker_txs, worker_done_rxs)?;
        }
        return Err(err);
    }
    reports.sort_by_key(|r| r.rank);
    Ok((t0.elapsed().as_secs_f64(), reports))
}

pub(super) fn apply_wake_reports(
    reports: &[RankInitReport],
    sched_cfg: &SchedulerRebuildConfig,
    scheduler: &mut ContinuousScheduler,
    graph_buckets: &mut Vec<usize>,
    mtp_graph_buckets: &mut Vec<usize>,
    mtp_steps: &mut usize,
    graph_max_kv_len: &mut i32,
) -> Result<()> {
    let Some(r0) = reports.first() else {
        return Ok(());
    };
    *graph_buckets = r0.lazy_buckets.clone();
    let reported_mtp = reports.iter().map(|r| r.mtp_steps).min().unwrap_or(0);
    let active_mtp = sched_cfg.clamp_mtp_steps(reported_mtp);
    let active_mtp_mb = reports.iter().map(|r| r.mtp_max_batch).min().unwrap_or(0);
    *mtp_steps = active_mtp;
    *mtp_graph_buckets = if active_mtp > 0 {
        r0.mtp_lazy_buckets.clone()
    } else {
        Vec::new()
    };
    *graph_max_kv_len = reports
        .iter()
        .map(|r| r.graph_max_kv_len)
        .min()
        .unwrap_or(0);
    let kv_blocks = reports
        .iter()
        .map(|r| r.usable_kv_blocks)
        .min()
        .unwrap_or(scheduler.kv_blocks_total());
    let l1_hot_blocks = reports
        .iter()
        .map(|r| r.l1_hot_kv_blocks)
        .min()
        .unwrap_or(kv_blocks)
        .min(kv_blocks);
    let gdn_slots = reports
        .iter()
        .map(|r| r.usable_gdn_slots)
        .min()
        .unwrap_or(sched_cfg.max_concurrency);
    let gdn_pfx = reports
        .iter()
        .map(|r| r.num_gdn_prefix_slots)
        .min()
        .unwrap_or(0);
    let kv_host_bpb = reports
        .iter()
        .map(|r| r.kv_host_bytes_per_block)
        .min()
        .unwrap_or(0);
    let gdn_host_bps = reports
        .iter()
        .map(|r| r.gdn_host_bytes_per_slot)
        .min()
        .unwrap_or(0);
    let captured_spec_ks = intersect_captured_spec_ks(reports, active_mtp);
    let uses_ngram = r0.accel.as_ref().map_or(sched_cfg.uses_ngram_drafter, |a| {
        a.spec.policy == SpecAccelPolicy::NgramLookup && a.spec.active
    });
    let prefix_hicache_bytes = reports
        .iter()
        .map(|r| r.prefix_hicache_bytes_per_rank)
        .min()
        .unwrap_or_else(|| {
            super::host_kv_slab::hicache_per_rank_bytes(sched_cfg.hicache_cpu_gb, sched_cfg.tp_size)
        });
    let l2_state_slots = reports.iter().map(|r| r.l2_state_slots).min().unwrap_or(0);
    let split_saves = reports
        .iter()
        .filter_map(|r| r.max_rows_after_saved_state)
        .min()
        .unwrap_or_else(|| sched_cfg.model_family.max_rows_after_saved_state());
    let mut rebuilt = sched_cfg
        .build_tiered(
            kv_blocks,
            l1_hot_blocks,
            prefix_hicache_bytes,
            gdn_slots,
            gdn_pfx,
            r0.gdn_prefix_slot_start,
            active_mtp,
            active_mtp_mb,
            kv_host_bpb,
            gdn_host_bps,
        )
        .with_split_saves(split_saves)
        .with_hostkv_main_window(r0.history.map(|c| c.main_window))
        .with_l2_state_cache(l2_state_slots)
        .with_ngram_prefix_seed(uses_ngram && active_mtp > 0)
        .with_mtp_prefix_next(
            sched_cfg
                .model_family
                .uses_shifted_mtp_prefix(r0.accel.as_ref()),
        )
        .with_captured_spec_ks(captured_spec_ks);
    super::hostkv_progress::configure(&mut rebuilt, reports, sched_cfg.prefill_lane.is_some())?;
    *scheduler = rebuilt;
    Ok(())
}

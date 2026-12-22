// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Main/Lane hand-off of the extra Host KV hot slots.
//!
//! Main owns every hot slot until a Lane has work. The extra slots go to the Lane before its
//! first chunk and come back once it has no job left, whether the last one finished, was
//! cancelled or fell back to Main. Both moves run between Main commands with every stream that
//! used the slots drained on all ranks, and neither waits for Main to have work.
//! With no extra slots the pool stays `Off` and nothing here sends a command.

use tracing::error;

use super::lane_boot::LanePumpCtx;
use super::single_node_control::drain_pending_acks;
use super::single_node_dispatch::{broadcast_cmd, flush_deferred_sync};
use super::types::{WorkerCmd, WorkerResult};

/// Coordinator view of who holds the extra slots, kept with the Lane pool.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HostKvLend {
    #[default]
    Off,
    Home,
    Lent,
    /// The Lane failed. Retain it if slots must be returned or completion is unproven.
    Failed {
        drained: bool,
    },
}

impl HostKvLend {
    pub(super) fn new(extra_slots: usize) -> Self {
        if extra_slots > 0 {
            Self::Home
        } else {
            Self::Off
        }
    }

    #[inline]
    pub(super) fn is_out(self) -> bool {
        matches!(self, Self::Lent | Self::Failed { .. })
    }

    /// Load and wake each give Main every slot of the newly fitted pool.
    pub(super) fn for_plan(plan: &onecat_plan::SM70ExecutionPlan) -> Self {
        Self::new(plan.high_capacity.as_ref().map_or(0, |b| b.extra_slots))
    }
}

/// Lends the slots ahead of the first Lane chunk. `Some` ends the pump with that result:
/// `true` retries once Main has no command in flight, `false` is a rank failure.
pub(super) fn lend_before_chunk(ctx: &mut LanePumpCtx<'_>, can_drain: bool) -> Option<bool> {
    let home = ctx
        .lane_pool
        .as_ref()
        .is_some_and(|p| p.hostkv_lend == HostKvLend::Home);
    if !home || !ctx.scheduler.has_pending_lane_work() {
        return None;
    }
    if !can_drain {
        return Some(true);
    }
    if !hand_off(ctx, true) {
        return Some(false);
    }
    None
}

/// Takes the slots back once the Lane has no job left. Returns `false` on a rank failure or if
/// a failed Lane may still be using them.
pub(super) fn return_when_idle(ctx: &mut LanePumpCtx<'_>, can_drain: bool) -> bool {
    let Some(pool) = ctx.lane_pool.as_ref() else {
        return true;
    };
    let failed = match pool.hostkv_lend {
        HostKvLend::Lent if !pool.is_busy() && !ctx.scheduler.has_active_lane_jobs() => false,
        HostKvLend::Failed { drained: true } => true,
        HostKvLend::Failed { drained: false } => {
            error!("Prefill Lane failed without draining its Host KV streams");
            return false;
        }
        _ => return true,
    };
    if !can_drain {
        return true;
    }
    if !hand_off(ctx, false) {
        return false;
    }
    if failed && let Some(pool) = ctx.lane_pool.take() {
        pool.shutdown();
    }
    true
}

/// Every Lane chunk is synced before its ack, so only Main still needs draining here.
fn hand_off(ctx: &mut LanePumpCtx<'_>, lending: bool) -> bool {
    if !flush_deferred_sync(
        ctx.deferred_mtp_sync,
        ctx.worker_txs,
        ctx.pending_acks,
        ctx.main_dirty,
    ) || !drain_pending_acks(ctx.worker_done_rxs, ctx.pending_acks)
    {
        return false;
    }
    // Lending can flush a Main tail without an intervening Main step. Revoke
    // stale bindings first, even if the last dispatch was on the Lane.
    let changes = if lending {
        match ctx.scheduler.hostkv_take_bindings(false) {
            Ok(updates) => std::sync::Arc::from(updates),
            Err(e) => {
                error!(error = %format_args!("{e:#}"), "Host KV hand-off could not refresh bindings");
                return false;
            }
        }
    } else {
        std::sync::Arc::default()
    };
    if !broadcast_cmd(ctx.worker_txs, "HostKvLend", || {
        WorkerCmd::HostKvLend(lending, std::sync::Arc::clone(&changes))
    }) {
        return false;
    }
    // Collect every rank, even after a failure, so no stale reply stays queued.
    let mut ok = true;
    for (rank, rx) in ctx.worker_done_rxs.iter().enumerate() {
        let error = match rx.recv() {
            Ok(Ok(WorkerResult::Synced)) => continue,
            Ok(Err(e)) => e,
            _ => anyhow::anyhow!("rank worker channel closed or unexpected reply"),
        };
        error!(rank, lending, error = %format_args!("{error:#}"), "Host KV hand-off failed");
        ok = false;
    }
    if !ok {
        return false;
    }
    ctx.main_dirty.clear();
    if let Some(pool) = ctx.lane_pool.as_mut() {
        pool.hostkv_lend = if lending {
            HostKvLend::Lent
        } else {
            HostKvLend::Home
        };
    }
    true
}

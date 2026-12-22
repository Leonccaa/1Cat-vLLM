// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Prefix work uses the same coordinator and rank queues as normal forward steps.
//! Only the request using an unfinished restore waits for that copy.

use std::sync::{Arc, atomic::Ordering, mpsc::Sender};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use onecat_hostkv::{draft::DraftWindow, prefix::Budget};
use onecat_models::{
    HostKvSnapshotBatch, HostKvSnapshotDirection as Direction, HostKvSnapshotLayout,
    HostKvSnapshotOutcome as Outcome,
};
use onecat_plan::HostKvBudget;

use super::history_io::{HistoryIo, TrafficSample};
use super::types::{RankInitReport, SharedState, WorkerCmd};
use crate::scheduler::ContinuousScheduler;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct HistoryConfig {
    layout: HostKvSnapshotLayout,
    host_pages: usize,
    payload: usize,
    ram_budget_bytes: u64,
    /// KV of one native block on all ranks that store it.
    kv_page_bytes: u64,
    pub(super) main_window: usize,
    lane: bool,
}

impl HistoryConfig {
    pub(super) fn apply_budget(&mut self, budget: &HostKvBudget) {
        self.payload = budget.snapshot_bytes;
        self.ram_budget_bytes = budget.host_budget_bytes;
    }

    pub(super) fn new(layout: HostKvSnapshotLayout, budget: &HostKvBudget) -> Result<Self> {
        let geometry = budget
            .layout()
            .context("Host KV plan has no layout")?
            .geometry;
        Ok(Self {
            layout,
            host_pages: budget.host_pages,
            payload: budget.snapshot_bytes,
            ram_budget_bytes: budget.host_budget_bytes,
            kv_page_bytes: geometry.page_bytes() * (geometry.tp / geometry.dcp()),
            main_window: budget.main_window,
            lane: budget.lane_window != 0,
        })
    }
}

pub(super) fn configure(
    scheduler: &mut ContinuousScheduler,
    reports: &[RankInitReport],
    lane: bool,
) -> Result<()> {
    let config = reports.first().and_then(|r| r.history);
    ensure!(
        reports.iter().all(|r| r.history == config),
        "Host KV ranks disagree on the allocated prefix layout"
    );
    if let Some(config) = config {
        let tp = reports.len();
        let budget = Budget {
            pages_per_owner: config.host_pages,
            index_bytes: config.layout.index_page_bytes * tp,
            state_bytes: config.layout.state_bytes * tp,
            prefix_bytes: config.payload * tp,
        };
        scheduler.enable_hostkv(
            tp,
            budget,
            DraftWindow {
                pages: config.layout.draft_window_pages,
            },
            lane && config.lane,
        )?;
        scheduler.hostkv_set_ram_sizes(config.ram_budget_bytes, config.kv_page_bytes);
    }
    Ok(())
}

pub(super) struct Progress {
    io: HistoryIo,
    traffic: Option<TrafficSample>,
    // Keep one cancellable transfer in each direction. The scheduler holds
    // the actual references until the final reply, even after cancellation.
    saving: Option<u64>,
    restoring: Option<u64>,
}

impl Progress {
    pub(super) fn start(
        scheduler: &ContinuousScheduler,
        workers: &[Sender<WorkerCmd>],
        shared: &Arc<SharedState>,
    ) -> Option<Self> {
        scheduler.hostkv_main_window().map(|_| Self {
            io: HistoryIo::new(workers.to_vec(), Arc::clone(shared)),
            traffic: None,
            saving: None,
            restoring: None,
        })
    }

    pub(super) fn sample_idle(
        &mut self,
        scheduler: &mut ContinuousScheduler,
        lane: Option<&super::lane_worker::LaneWorkerPool>,
    ) -> bool {
        if scheduler.has_active_lane_jobs() || lane.is_some_and(|p| p.is_busy()) {
            return false;
        }
        if scheduler.hostkv_traffic_pending() {
            // A new dispatch invalidates any unfinished sample, including its late replies.
            scheduler.hostkv_set_traffic(None);
            self.traffic = self
                .io
                .traffic()
                .inspect_err(|e| tracing::warn!(%e, "host KV counters unavailable"))
                .ok();
        }
        let Some(sample) = &mut self.traffic else {
            return false;
        };
        match sample.poll() {
            Ok(None) => return false,
            Ok(Some(total)) => scheduler.hostkv_set_traffic(Some(total)),
            Err(e) => tracing::warn!(%e, "host KV counters unavailable"),
        }
        self.traffic = None;
        true
    }

    pub(super) fn ready(&self) -> bool {
        self.io.has_ready()
    }

    pub(super) fn in_flight(&self) -> bool {
        self.io.owed() != 0
    }

    /// Called only after scheduling found no step and there is no Lane work.
    pub(super) fn wait(&self, shared: &SharedState, sleep_deadline: Option<Instant>) -> bool {
        if !self.in_flight() {
            return false;
        }
        // Cancellation need not notify the coordinator. Keep a bounded poll and
        // do not defer a pending sleep timeout while waiting for a rank.
        let timeout = sleep_deadline.map_or(Duration::from_millis(5), |deadline| {
            deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(5))
        });
        self.io.wait(timeout, |incoming| {
            shared.shutdown.load(Ordering::Acquire)
                || shared.has_control.load(Ordering::Acquire)
                || (sleep_deadline.is_none() && !incoming.is_empty())
        });
        true
    }

    fn submit(&mut self, batch: HostKvSnapshotBatch) {
        let save = batch.direction == Direction::Save;
        if save {
            self.saving = Some(batch.batch_id);
        } else {
            self.restoring = Some(batch.batch_id);
        }
        tracing::debug!(
            batch_id = batch.batch_id,
            save,
            pages = batch.indices.len(),
            states = batch.states.len(),
            "hostkv_submit"
        );
        self.io.submit(batch);
    }

    fn reap(&mut self, scheduler: &mut ContinuousScheduler) -> Result<()> {
        scheduler.hostkv_poll_cancellations();
        while let Some(reply) = self.io.try_recv() {
            let result = reply.result;
            let id = result.batch_id;
            let rank = reply.rank;
            let save = result.direction == Direction::Save;
            let t = result.timing;
            scheduler.hostkv_bytes_copied(save, t.dma_bytes);
            let ok = match result.outcome {
                Outcome::Completed { .. } => true,
                Outcome::NotAccepted(reason) => {
                    tracing::debug!(batch_id=id, rank, save, %reason, "hostkv_declined");
                    false
                }
                Outcome::Cancelled => false,
                Outcome::Failed(e) => {
                    return Err(e)
                        .with_context(|| format!("Host KV transfer {id} failed on rank {rank}"));
                }
            };
            tracing::debug!(
                batch_id = id,
                rank,
                save,
                ok,
                bytes = t.dma_bytes,
                copies = t.copies,
                queued_us = t.queued_us,
                alloc_us = t.alloc_us,
                ready_wait_us = t.ready_wait_us,
                copy_wait_us = t.copy_wait_us,
                host_copy_us = t.host_copy_us,
                enqueue_us = t.enqueue_us,
                "hostkv_snapshot"
            );
            if let Some(adopted) = scheduler.hostkv_rank_complete(id, rank, save, ok)? {
                if save {
                    self.saving = None;
                } else {
                    self.restoring = None;
                }
                tracing::debug!(batch_id = id, save, adopted, "hostkv_complete");
            }
        }
        for (pending, save) in [(&mut self.saving, true), (&mut self.restoring, false)] {
            if let Some(id) = *pending {
                let cancelled = if save {
                    scheduler.hostkv_save_cancelled(id)
                } else {
                    scheduler.hostkv_restore_cancelled(id)
                };
                if cancelled {
                    self.io.cancel(id);
                    *pending = None;
                }
            }
        }
        Ok(())
    }

    /// Called before admission on either path. Enqueue deferred writes before a
    /// new transfer and return without waiting for any rank. True if the published
    /// counters are out of date.
    pub(super) fn pump(
        &mut self,
        scheduler: &mut ContinuousScheduler,
        accepting: bool,
        embed_len: Option<usize>,
        flush: impl FnOnce() -> bool,
    ) -> Result<bool> {
        let owed = self.io.owed();
        if owed > 0 {
            self.reap(scheduler)
                .inspect_err(|_| scheduler.hostkv_note_error())?;
        }
        let restore = if accepting {
            scheduler.hostkv_next_restore()?
        } else {
            scheduler.hostkv_pause_restore();
            None
        };
        let mut dropped = false;
        let save = if !accepting {
            dropped = scheduler.hostkv_discard_queued_saves();
            None
        } else {
            // Yield conflicting unissued saves before a head embed can be
            // forced to wait for an otherwise optional transfer.
            if let Some(len) = embed_len {
                scheduler.hostkv_yield_for_embed(len);
            }
            scheduler.hostkv_next_save()
        };
        // Preparation can evict records too. Order removal on each store's
        // queue ahead of any replacement that needs the reclaimed space.
        self.io.remove(scheduler.hostkv_retired());
        let submitting = restore.is_some() || save.is_some();
        if submitting {
            ensure!(
                flush(),
                "could not enqueue deferred sync before Host KV transfer"
            );
            for batch in restore.into_iter().chain(save) {
                scheduler.hostkv_batch_sent(&batch);
                self.submit(batch);
            }
        }
        Ok(dropped || submitting || self.io.owed() != owed)
    }

    /// Drop unissued work and wait for every rank to answer the issued batches.
    /// Each reply notifies `io`, and a rank that is gone answers too, so no timeout.
    fn drain(&mut self, scheduler: &mut ContinuousScheduler) -> Result<()> {
        loop {
            self.pump(scheduler, false, None, || true)?;
            if !self.in_flight() {
                return Ok(());
            }
            self.io.wait(Duration::MAX, |_| false);
        }
    }
}

/// Normal engine exit. Call with all requests aborted and the Lane stopped, before the
/// scheduler drops its directory and the ranks stop. Copies of aborted requests are
/// cancelled, a save of a finished one still counts. True if the counters may have changed.
pub(super) fn finish(history: Option<Progress>, scheduler: &mut ContinuousScheduler) -> bool {
    let Some(mut progress) = history else {
        return false;
    };
    if let Err(error) = progress.drain(scheduler) {
        tracing::error!(%error, "Host KV transfer failed during shutdown");
    }
    true
}

#[cfg(test)]
#[path = "hostkv_progress_tests.rs"]
mod tests;

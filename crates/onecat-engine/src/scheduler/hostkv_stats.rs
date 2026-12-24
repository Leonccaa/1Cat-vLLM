// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Host KV counters, published with the engine stats as `kv.hostkv`.
//!
//! They live in the scheduler's Host KV state. Sleep drops that state and wake builds a new
//! one, so every counter restarts at zero together with the RAM history it describes.
//! A snapshot costs a few reads. It visits no blocks and asks no rank.

use onecat_models::{HostKvSnapshotBatch, HostKvSnapshotDirection};
use serde::Serialize;

use super::ContinuousScheduler;

/// Byte figures cover all ranks and count a shared page once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostKvStats {
    /// Cumulative device totals as of the most recent idle transition.
    /// None while work is pending, before the first sample, or if any rank could not be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_in_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub write_back_bytes: Option<u64>,
    /// Largest single layer window on any rank or path, in physical pages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_peak_pages: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer_reads: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer_full_hits: Option<u64>,
    /// Host limit of the instance, after the runtime margin and an explicit cap.
    pub ram_budget_bytes: u64,
    /// KV of one native block, all layers.
    pub kv_page_bytes: u64,
    /// Mapped KV history. The next two are its occupied parts.
    pub ram_kv_bytes: u64,
    /// Blocks held by requests, copies or a restored prefix that is not taken yet.
    pub active_kv_bytes: u64,
    /// All other occupied pages: the native prefix cache, RAM endpoints, and pages that a
    /// free block keeps until it is allocated again.
    pub prefix_kv_bytes: u64,
    /// The prefix part without the sources that a running restore still keeps.
    pub reclaimable_prefix_kv_bytes: u64,
    /// State and index payload, including any state lent space in the mapping.
    pub snapshot_budget_bytes: u64,
    pub snapshot_used_bytes: u64,
    /// Complete boundaries that can be recalled from RAM, and the blocks they index.
    pub ram_endpoints: u64,
    pub indexed_blocks: u64,
    /// Saves and restores that still hold native blocks or snapshot slots: queued, copying,
    /// or restored and waiting for a request to take them.
    pub pending: u64,
    /// Most batches that were copying at once. Two means both directions overlapped.
    pub peak_in_flight: u64,
    pub prefix: HostKvPrefixStats,
    pub save: HostKvSaveCounts,
    pub restore: HostKvRestoreCounts,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostKvPrefixStats {
    /// Endpoints published to RAM.
    pub saves: u64,
    /// Requests that ran from a newly restored boundary.
    pub restores: u64,
    /// Tokens those requests reused beyond what the GPU cache already had.
    pub extra_tokens: u64,
    /// Tokens requests reused from the GPU prefix cache.
    pub native_tokens: u64,
    /// Execution errors. One stops the engine, so this stays zero while it serves.
    pub errors: u64,
}

/// `submitted` equals the three outcomes plus `in_flight`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostKvCopyCounts {
    pub submitted: u64,
    /// Not answered by every rank yet, including a cancelled batch that still drains.
    pub in_flight: u64,
    pub completed: u64,
    pub cancelled: u64,
    /// A rank declined the batch or it yielded pages to active requests.
    pub failed: u64,
    /// Finished transfers of all ranks, including the finished part of cancelled batches.
    pub copied_bytes: u64,
    pub peak_batch_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostKvSaveCounts {
    #[serde(flatten)]
    pub copy: HostKvCopyCounts,
    /// Every attempt to save a boundary. Each one is still `queued`, was `submitted` or
    /// `withdrawn`, or is counted once under `merged` or `skipped`.
    pub candidates: u64,
    pub queued: u64,
    /// Cancelled before submission, or dropped from the queue for Sleep.
    pub withdrawn: u64,
    /// Most sources held at once, queued and copying.
    pub peak_held: u64,
    /// Longest time a submitted save spent in the queue.
    pub max_queue_us: u64,
    pub merged: HostKvSavesMerged,
    pub skipped: HostKvSavesSkipped,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostKvSavesMerged {
    /// RAM already had the endpoint.
    pub reused: u64,
    /// A newer turn of the same session took its place in the queue.
    pub superseded: u64,
}

/// Attempts, not distinct boundaries: a retry that is refused again counts again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostKvSavesSkipped {
    /// No GPU snapshot slot, or the source was gone before it could be held.
    pub source_unavailable: u64,
    /// Too many sources were held already.
    pub source_budget: u64,
    pub ram_budget: u64,
    /// Dropped from the queue because running requests needed the blocks.
    pub native_pressure: u64,
    pub binding_unavailable: u64,
    pub draft_unavailable: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HostKvRestoreCounts {
    #[serde(flatten)]
    pub copy: HostKvCopyCounts,
    /// Completed batches that added a boundary to the native prefix cache.
    pub published: u64,
    /// Such a boundary is still protected for the request that waited for it (0 or 1).
    pub waiting_for_use: u64,
}

#[derive(Default)]
struct Direction {
    completed: u64,
    cancelled: u64,
    failed: u64,
    copied_bytes: u64,
    /// Bytes of the batch in flight. Each direction has at most one.
    batch_bytes: u64,
    peak_batch_bytes: u64,
}

impl Direction {
    fn counts(&self, submitted: u64, in_flight: bool) -> HostKvCopyCounts {
        HostKvCopyCounts {
            submitted,
            in_flight: u64::from(in_flight),
            completed: self.completed,
            cancelled: self.cancelled,
            failed: self.failed,
            copied_bytes: self.copied_bytes,
            peak_batch_bytes: self.peak_batch_bytes,
        }
    }
}

/// What the save and recall counters do not cover: the copies themselves.
#[derive(Default)]
pub(super) struct Transfers {
    traffic: Option<onecat_models::HostKvTraffic>,
    traffic_pending: bool,
    ram_budget_bytes: u64,
    kv_page_bytes: u64,
    save: Direction,
    restore: Direction,
    /// Private targets of the restore in flight. They have no RAM page of their own yet.
    restore_targets: usize,
    peak_in_flight: u64,
    errors: u64,
}

impl Transfers {
    // A new dispatch invalidates the last idle sample, even with no binding changes.
    pub(super) fn dispatched(&mut self) {
        self.traffic = None;
        self.traffic_pending = true;
    }

    fn direction(&mut self, save: bool) -> &mut Direction {
        if save {
            &mut self.save
        } else {
            &mut self.restore
        }
    }

    /// Every rank answered.
    pub(super) fn settle(&mut self, save: bool, completed: bool, cancelled: bool) {
        let d = self.direction(save);
        if completed {
            d.completed += 1;
        } else if cancelled {
            d.cancelled += 1;
        } else {
            d.failed += 1;
        }
        d.peak_batch_bytes = d.peak_batch_bytes.max(d.batch_bytes);
        d.batch_bytes = 0;
        if !save {
            self.restore_targets = 0;
        }
    }
}

impl ContinuousScheduler {
    pub(crate) fn hostkv_traffic_pending(&self) -> bool {
        self.hostkv
            .as_ref()
            .is_some_and(|s| s.transfers.traffic_pending)
    }

    pub(crate) fn hostkv_set_traffic(&mut self, sample: Option<onecat_models::HostKvTraffic>) {
        if let Some(s) = &mut self.hostkv {
            s.transfers.traffic_pending = false;
            s.transfers.traffic = sample;
        }
    }

    /// `kv_page_bytes` covers all layers on every rank that stores the block.
    pub(crate) fn hostkv_set_ram_sizes(&mut self, ram_budget_bytes: u64, kv_page_bytes: u64) {
        if let Some(s) = &mut self.hostkv {
            s.transfers.ram_budget_bytes = ram_budget_bytes;
            s.transfers.kv_page_bytes = kv_page_bytes;
        }
    }

    /// Call when a prepared batch goes to the ranks.
    pub(crate) fn hostkv_batch_sent(&mut self, batch: &HostKvSnapshotBatch) {
        let restoring = self.hostkv_restore_in_flight();
        if let Some(s) = &mut self.hostkv {
            if batch.direction == HostKvSnapshotDirection::Restore {
                s.transfers.restore_targets = batch.indices.len();
            }
            let copying = u64::from(s.history.save_in_flight()) + u64::from(restoring);
            s.transfers.peak_in_flight = s.transfers.peak_in_flight.max(copying);
        }
    }

    /// Bytes one rank finished. Call before `hostkv_rank_complete` settles the batch.
    pub(crate) fn hostkv_bytes_copied(&mut self, save: bool, bytes: u64) {
        if let Some(s) = &mut self.hostkv {
            let d = s.transfers.direction(save);
            d.copied_bytes += bytes;
            d.batch_bytes += bytes;
        }
    }

    pub(crate) fn hostkv_note_error(&mut self) {
        if let Some(s) = &mut self.hostkv {
            s.transfers.errors += 1;
        }
    }

    /// `None` for the other KV backends and while asleep.
    pub fn hostkv_stats(&self) -> Option<HostKvStats> {
        let s = self.hostkv.as_ref()?;
        let t = &s.transfers;
        let save = self.hostkv_save_stats()?;
        let recall = self.hostkv_recall_stats();
        let (saving, restoring) = (s.history.save_in_flight(), s.history.restore_in_flight());
        let queued = s.saves.queued() as u64;
        let waiting_for_use = u64::from(self.hostkv_restore_ready());

        let used = self.kv_pool.used_blocks();
        let occupied = s.history.occupied_pages() - s.history.loaned_pages();
        let active = used.saturating_sub(t.restore_targets);
        let prefix = occupied.saturating_sub(active);
        // One source per target, unless active blocks already took the pages of the restore.
        let sources = if s.history.restore_yielded() {
            0
        } else {
            t.restore_targets
        };
        let kv_bytes = |pages: usize| pages as u64 * t.kv_page_bytes;
        let (endpoints, _, snapshot_used) = s.history.usage();

        // `save.cancelled` also counts a submitted batch, from the moment it is cancelled.
        let draining = u64::from(s.saves.cancelled_in_flight());
        let withdrawn = save
            .cancelled
            .saturating_sub(t.save.cancelled)
            .saturating_sub(draining);
        let skipped = HostKvSavesSkipped {
            source_unavailable: save.source_unavailable,
            source_budget: save.source_budget,
            ram_budget: save.ram_budget,
            native_pressure: save.native_pressure,
            binding_unavailable: save.binding_unavailable,
            draft_unavailable: save.draft_unavailable,
        };
        let candidates = queued
            + save.submitted
            + withdrawn
            + save.reused
            + save.superseded
            + skipped.source_unavailable
            + skipped.source_budget
            + skipped.ram_budget
            + skipped.native_pressure
            + skipped.binding_unavailable
            + skipped.draft_unavailable;

        Some(HostKvStats {
            page_in_bytes: t.traffic.map(|t| t.page_in_bytes),
            write_back_bytes: t.traffic.map(|t| t.write_back_bytes),
            window_peak_pages: t.traffic.map(|t| t.window_peak_pages),
            layer_reads: t.traffic.map(|t| t.read_calls),
            layer_full_hits: t.traffic.map(|t| t.full_hit_calls),
            ram_budget_bytes: t.ram_budget_bytes,
            kv_page_bytes: t.kv_page_bytes,
            ram_kv_bytes: kv_bytes(s.history.total_pages()),
            active_kv_bytes: kv_bytes(active),
            prefix_kv_bytes: kv_bytes(prefix),
            reclaimable_prefix_kv_bytes: kv_bytes(prefix.saturating_sub(sources)),
            snapshot_budget_bytes: s.history.budget().prefix_bytes as u64,
            snapshot_used_bytes: snapshot_used as u64,
            ram_endpoints: endpoints as u64,
            indexed_blocks: s.history.indexed_blocks() as u64,
            pending: queued + u64::from(saving) + u64::from(restoring) + waiting_for_use,
            peak_in_flight: t.peak_in_flight,
            prefix: HostKvPrefixStats {
                saves: save.published,
                restores: recall.used,
                extra_tokens: recall.ram_hit_tokens,
                native_tokens: recall.native_hit_tokens,
                errors: t.errors,
            },
            save: HostKvSaveCounts {
                copy: t.save.counts(save.submitted, saving),
                candidates,
                queued,
                withdrawn,
                peak_held: save.peak_held,
                max_queue_us: save.max_queue_us,
                merged: HostKvSavesMerged {
                    reused: save.reused,
                    superseded: save.superseded,
                },
                skipped,
            },
            restore: HostKvRestoreCounts {
                copy: t.restore.counts(recall.submitted, restoring),
                published: recall.published,
                waiting_for_use,
            },
        })
    }
}

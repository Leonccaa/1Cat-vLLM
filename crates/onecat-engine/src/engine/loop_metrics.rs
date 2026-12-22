// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::sync::Arc;
use std::time::Instant;

use super::telemetry::SpecTelemetryStats;
use super::types::{SharedState, update_stats};
use crate::scheduler::ContinuousScheduler;

pub(super) struct LoopMetrics {
    pub(super) total_prompt_tokens: u64,
    pub(super) total_completion_tokens: u64,
    pub(super) total_mtp_rounds: u64,
    pub(super) total_mtp_accepted: u64,
    pub(super) spec: SpecTelemetryStats,
    pub(super) last_prefill_tps: f64,
    pub(super) last_decode_tps: f64,
    pub(super) last_published_running: usize,
    pub(super) last_digest_key: (usize, usize, u64, u64),
    pub(super) dirty: bool,
    pub(super) last_publish: Instant,
}

impl LoopMetrics {
    pub(super) fn new() -> Self {
        Self {
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_mtp_rounds: 0,
            total_mtp_accepted: 0,
            spec: SpecTelemetryStats::default(),
            last_prefill_tps: 0.0,
            last_decode_tps: 0.0,
            last_published_running: 0,
            last_digest_key: (usize::MAX, usize::MAX, u64::MAX, u64::MAX),
            dirty: false,
            last_publish: Instant::now(),
        }
    }

    pub(super) fn publish(
        &mut self,
        shared: &Arc<SharedState>,
        scheduler: &ContinuousScheduler,
        mtp_steps: usize,
    ) {
        let digest_key = (
            scheduler.l1_cached_blocks(),
            scheduler.l2_cached_blocks(),
            scheduler.prefix_cache_hits(),
            scheduler.prefix_cache_lookups(),
        );
        let refresh = digest_key != self.last_digest_key;
        update_stats(
            shared,
            scheduler,
            self.total_prompt_tokens,
            self.total_completion_tokens,
            self.last_prefill_tps,
            self.last_decode_tps,
            mtp_steps,
            self.total_mtp_rounds,
            self.total_mtp_accepted,
            &self.spec,
            refresh,
        );
        if refresh {
            self.last_digest_key = digest_key;
        }
        self.last_published_running = scheduler
            .running_count()
            .saturating_add(scheduler.lane_active_jobs());
        self.dirty = false;
        self.last_publish = Instant::now();
    }
}

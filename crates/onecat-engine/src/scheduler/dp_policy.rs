// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SOTA Lockstep DPxEP Scheduling Policy, Anti-HoL 3-Lane Admission,
// Min-Decode-Quantum Coalescing, Decode-Time Cross-DP Skew Rebalance & Rolling Telemetry.

use std::collections::VecDeque;
use std::time::Duration;

use super::policy::SchedulerPhase;

/// Anti-HoL waiting-queue priority lane classified by uncached prefill work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PrefillLane {
    /// Lane 0: ultra-short warm suffixes / interactive prompts (`<= 512` uncached tokens).
    ShortWarm = 0,
    /// Lane 1: medium warm continuations (`513..=16_384` uncached tokens).
    WarmSuffix = 1,
    /// Lane 2: heavy cold long-context prefills (`> 16_384` uncached tokens).
    ColdHeavy = 2,
}

pub const LANE0_SHORT_WARM_MAX_TOKENS: usize = 512;
pub const LANE1_WARM_SUFFIX_MAX_TOKENS: usize = 16_384;

/// Classifies a request into its anti-HoL admission lane based on remaining uncached tokens.
#[inline]
pub fn classify_prefill_lane(uncached_tokens: usize) -> PrefillLane {
    if uncached_tokens <= LANE0_SHORT_WARM_MAX_TOKENS {
        PrefillLane::ShortWarm
    } else if uncached_tokens <= LANE1_WARM_SUFFIX_MAX_TOKENS {
        PrefillLane::WarmSuffix
    } else {
        PrefillLane::ColdHeavy
    }
}

/// Tunable policy parameters for SOTA lockstep DPxEP scheduling (hardware-agnostic).
#[derive(Debug, Clone)]
pub struct DpSotaPolicyConfig {
    /// Max consecutive warm bypasses over a waiting Lane-2 cold prompt before forcing admission.
    pub cold_defer_cap: u32,
    /// Minimum decode steps between cross-DP live skew rebalances to prevent ping-pong.
    pub rebalance_cooldown_steps: u32,
    /// Minimum load difference (`heaviest - lightest`) to consider live cross-DP rebalance.
    pub rebalance_min_skew: usize,
    /// Static per-DP decode graph bucket boundaries (ascending, e.g. `[1, 2, 4, 8, 16, 32, 64, 128]`).
    pub decode_buckets: Vec<usize>,
    /// Maximum unmirrored L1 prefix tips to enqueue for L2/L3 offload per idle cycle.
    pub idle_offload_batch: usize,
}

impl Default for DpSotaPolicyConfig {
    fn default() -> Self {
        Self {
            cold_defer_cap: 3,
            rebalance_cooldown_steps: 4,
            rebalance_min_skew: 2,
            decode_buckets: vec![1, 2, 3, 4, 8, 16, 32, 64, 128],
            idle_offload_batch: 4,
        }
    }
}

/// Guaranteed consecutive decode steps before interrupting active Decode for queued warm prefills.
/// Zero when idle so solo requests incur zero extra latency.
#[inline]
pub fn min_decode_quantum_for(active_decoders: usize) -> u32 {
    match active_decoders {
        0 => 0,
        1..=3 => 1,
        _ => 2,
    }
}

/// Adaptive micro-batch coalescing window `W_coalesce(active_decoders)`.
/// Zero when idle (no TTFT penalty on `C=1`); widens smoothly under concurrency so bursts of
/// scattered warm suffixes coalesce into symmetric dual-DP prefill waves instead of freezing
/// Decode one request at a time.
#[inline]
pub fn coalesce_window(active_decoders: usize) -> Duration {
    match active_decoders {
        0 => Duration::ZERO,
        1..=3 => Duration::from_millis(4),
        4..=15 => Duration::from_millis(8),
        16..=63 => Duration::from_millis(12),
        _ => Duration::from_millis(16),
    }
}

/// Maps a per-DP active decode count onto its smallest enclosing static decode bucket.
#[inline]
pub fn decode_bucket_for(load: usize, buckets: &[usize]) -> usize {
    if load == 0 {
        return 0;
    }
    for &b in buckets {
        if load <= b {
            return b;
        }
    }
    buckets.last().copied().unwrap_or(load).max(load)
}

/// Evaluates whether a decode-time step-boundary cross-DP migration should execute to eliminate
/// a DP load blackhole (e.g., `dp0=5, dp1=0` falling into `C=16` bucket -> migrate 1 -> `C=4`).
/// Returns `Some((src_dp, dst_dp))` iff:
///   - `dp_size >= 2` and cooldown elapsed
///   - `loads[src] >= loads[dst] + min_skew`
///   - Moving 1 sequence either wakes an idle DP (`loads[dst] == 0`) OR strictly lowers the
///     max static decode bucket across all DPs (`max(bucket(src-1), bucket(dst+1)) < bucket(src)`).
pub fn should_live_rebalance(
    loads: &[usize],
    buckets: &[usize],
    steps_since_rebalance: u32,
    cooldown: u32,
    min_skew: usize,
) -> Option<(usize, usize)> {
    if loads.len() < 2 || steps_since_rebalance < cooldown {
        return None;
    }
    let (src_dp, &max_load) = loads.iter().enumerate().max_by_key(|&(_, &l)| l)?;
    let (dst_dp, &min_load) = loads.iter().enumerate().min_by_key(|&(_, &l)| l)?;
    if src_dp == dst_dp || max_load < min_load.saturating_add(min_skew.max(2)) {
        return None;
    }
    if min_load == 0 {
        return Some((src_dp, dst_dp));
    }
    let cur_bucket = decode_bucket_for(max_load, buckets);
    let new_src_bucket = decode_bucket_for(max_load - 1, buckets);
    let new_dst_bucket = decode_bucket_for(min_load + 1, buckets);
    if new_src_bucket.max(new_dst_bucket) < cur_bucket {
        Some((src_dp, dst_dp))
    } else {
        None
    }
}

/// Waiting-queue sorting key implementing Anti-HoL 3-Lane + SGLang LPM grouping + Aging-SRPT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitingOrderKey {
    pub lane: PrefillLane,
    pub prefix_group_hash: u64,
    pub matched_tokens: usize,
    pub uncached_tokens: usize,
    pub fifo_idx: usize,
}

/// Orders waiting indices so requests in the highest-priority eligible lane are grouped by
/// shared prefix hash (LPM), then shortest uncached suffix (SRPT), then FIFO arrival order.
/// When `force_cold_lane` is true (starvation guard triggered after `cold_defer_cap` warm waves),
/// Lane 2 (`ColdHeavy`) is promoted ahead of warm lanes for one wave.
pub fn rank_waiting_candidates(keys: &mut [WaitingOrderKey], force_cold_lane: bool) {
    keys.sort_unstable_by(|a, b| {
        let prio = |lane: PrefillLane| -> u8 {
            if force_cold_lane {
                match lane {
                    PrefillLane::ColdHeavy => 0,
                    PrefillLane::ShortWarm => 1,
                    PrefillLane::WarmSuffix => 2,
                }
            } else {
                lane as u8
            }
        };
        prio(a.lane)
            .cmp(&prio(b.lane))
            // Longer cached prefix first within the same lane (LPM), clustering equal hashes.
            .then_with(|| b.matched_tokens.cmp(&a.matched_tokens))
            .then_with(|| a.prefix_group_hash.cmp(&b.prefix_group_hash))
            .then_with(|| a.uncached_tokens.cmp(&b.uncached_tokens))
            .then_with(|| a.fifo_idx.cmp(&b.fifo_idx))
    });
}

/// Bounded O(1)-push rolling latency percentile window for ITL and queue wait.
#[derive(Debug, Clone)]
pub struct DpRollingWindow {
    samples: VecDeque<f64>,
    cap: usize,
    total_samples: u64,
    sum_ms: f64,
    last_ms: f64,
    max_ms: f64,
}

impl DpRollingWindow {
    pub fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            samples: VecDeque::with_capacity(cap),
            cap,
            total_samples: 0,
            sum_ms: 0.0,
            last_ms: 0.0,
            max_ms: 0.0,
        }
    }

    pub fn record(&mut self, value_ms: f64) {
        if !value_ms.is_finite() || value_ms < 0.0 {
            return;
        }
        if self.samples.len() >= self.cap {
            self.samples.pop_front();
        }
        self.samples.push_back(value_ms);
        self.total_samples = self.total_samples.saturating_add(1);
        self.sum_ms += value_ms;
        self.last_ms = value_ms;
        if value_ms > self.max_ms {
            self.max_ms = value_ms;
        }
    }

    pub fn percentiles(&self) -> (f64, f64, f64) {
        if self.samples.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let at = |q: f64| -> f64 {
            let n = sorted.len();
            let idx = ((q * (n.saturating_sub(1) as f64)).round() as usize).min(n - 1);
            sorted[idx]
        };
        (at(0.50), at(0.95), at(0.99))
    }

    #[inline]
    pub fn last_ms(&self) -> f64 {
        self.last_ms
    }

    #[inline]
    pub fn avg_ms(&self) -> f64 {
        if self.total_samples == 0 {
            0.0
        } else {
            self.sum_ms / (self.total_samples as f64)
        }
    }

    #[inline]
    pub fn max_ms(&self) -> f64 {
        self.max_ms
    }

    #[inline]
    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }
}

/// Snapshot of scheduler load, SOTA policy counters, latency percentiles & KV telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct DpSchedulerSnapshot {
    pub running_reqs: usize,
    pub waiting_reqs: usize,
    pub kv_blocks_free: usize,
    pub kv_blocks_total: usize,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub prefix_cache_hit_tokens: u64,
    pub prefix_cache_total_prompt_tokens: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_lookups: u64,
    pub spec_rounds: u64,
    pub spec_accepted_tokens: u64,
    pub spec_draft_proposed: u64,
    pub decode_batch_steps: u64,
    pub migrations_planned: u64,
    pub live_rebalances: u64,
    pub hol_bypasses: u64,
    pub tiny_lfu_rejects: u64,
    pub linear_compactions: u64,
    pub idle_offloads_planned: u64,
    pub prefill_time_us: u64,
    pub decode_time_us: u64,
    pub last_device_step_ms: f64,
    pub last_comm_ms: f64,
    pub last_bucket_used: u32,
    pub last_queue_wait_ms: f64,
    pub avg_queue_wait_ms: f64,
    pub queue_wait_p50_ms: f64,
    pub queue_wait_p95_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub itl_max_ms: f64,
    pub itl_samples: u64,
    pub phase: SchedulerPhase,
}

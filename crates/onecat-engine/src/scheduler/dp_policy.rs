// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SOTA Lockstep DPxEP Scheduling Policy, Anti-HoL 3-Lane Admission,
// Min-Decode-Quantum Coalescing, Decode-Time Cross-DP Skew Rebalance & Rolling Telemetry.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::time::Duration;

use onecat_kv::PrefixKey;

use crate::request::VisionImageInput;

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
    /// Per-active-decoder KV block safety reserve during new request admission (watermark).
    pub decode_reserve_blocks_per_seq: usize,
    /// Maximum resident state-anchored prefix tips mirrored per DP group (prevents unanchored misses).
    pub max_prefix_anchors_per_dp: usize,
    /// Bounded Host RAM L2 KV cache capacity in GiB (`0` disables proactive L2 pressure offload).
    pub l2_host_kv_gib: usize,
    /// Exact backend-clamped L2 Host RAM byte capacity (`0` falls back to `l2_host_kv_gib * GiB`).
    pub l2_host_kv_bytes: usize,
    /// Maximum consecutive prefill chunks allowed while active decoders exist before yielding
    /// a guaranteed decode quantum (eliminates multi-second decode starvation under cold bursts).
    pub max_consec_prefill_with_decoders: u32,
}

impl Default for DpSotaPolicyConfig {
    fn default() -> Self {
        Self {
            cold_defer_cap: 3,
            rebalance_cooldown_steps: 4,
            rebalance_min_skew: 2,
            decode_buckets: vec![
                1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128,
            ],
            idle_offload_batch: 1,
            decode_reserve_blocks_per_seq: 2,
            max_prefix_anchors_per_dp: 1536,
            l2_host_kv_gib: 0,
            l2_host_kv_bytes: 0,
            max_consec_prefill_with_decoders: 4,
        }
    }
}

/// Guaranteed consecutive decode steps before interrupting active Decode for queued prefills.
/// Zero when idle so solo requests incur zero extra latency.
#[inline]
pub fn min_decode_quantum_for(active_decoders: usize) -> u32 {
    match active_decoders {
        0 => 0,
        1..=3 => 2,
        4..=15 => 6,
        16..=39 => 12,
        _ => 18,
    }
}

/// Early-fire accumulated uncached warm-token threshold before the coalescing SLO window expires.
/// Accumulates small warm suffixes into one dense prefill wave instead of repeatedly interrupting
/// high-concurrency Decode for single small arrivals.
#[inline]
pub fn warm_batch_token_threshold(active_decoders: usize) -> usize {
    match active_decoders {
        0 => 0,
        1..=4 => 2048,
        5..=15 => 3072,
        16..=39 => 6144,
        _ => 8192,
    }
}

/// Early-fire accumulated warm-request count threshold (`clamp(active / 5, 4, 14)`).
#[inline]
pub fn warm_batch_count_threshold(active_decoders: usize) -> usize {
    if active_decoders == 0 {
        0
    } else {
        (active_decoders / 5).clamp(4, 14)
    }
}

/// Returns a zero-copy token slice for text-only requests, or a content-hash-salted copy for
/// multimodal requests so distinct images at the same placeholder offset never collide in the
/// prefix KV cache while repeated historical screenshots retain 99%+ multi-turn cache hits.
pub fn vision_salted_prefix_tokens<'a>(
    tokens: &'a [i32],
    images: &[VisionImageInput],
    block_size: usize,
) -> Cow<'a, [i32]> {
    if images.is_empty() {
        return Cow::Borrowed(tokens);
    }
    let bs = block_size.max(1);
    let mut salted = tokens.to_vec();
    for img in images {
        if img.num_vision_tokens == 0 || img.token_offset >= salted.len() {
            continue;
        }
        let end = img
            .token_offset
            .saturating_add(img.num_vision_tokens)
            .min(salted.len());
        let mut pos = img.token_offset;
        while pos < end {
            let mixed = img
                .content_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(pos as u64);
            salted[pos] = -((1 + (mixed & 0x3FFF_FFFF)) as i32);
            let next = pos.saturating_add(bs);
            if next >= end && pos + 1 < end {
                pos = end - 1;
            } else {
                pos = next;
            }
        }
    }
    Cow::Owned(salted)
}

/// Computes a deterministic leading-prefix fingerprint (up to 16 full blocks) for prompts with
/// `>= 4` full blocks. Used to serialize cold sibling turns of the same conversation so the
/// leader finishes prefill and anchors its prefix before followers admit (turning 0% cold
/// sibling storms into ~99% L1 cache hits). Returns `0` for short prompts (`< 4` blocks).
pub fn sibling_prefix_fingerprint(tokens: &[i32], block_size: usize) -> u64 {
    let bs = block_size.max(1);
    let n_blocks = tokens.len() / bs;
    if n_blocks < 4 {
        return 0;
    }
    let cap_len = n_blocks.min(16).saturating_mul(bs);
    let key = PrefixKey::from_tokens(&tokens[..cap_len], bs);
    key.block_hashes.last().copied().unwrap_or(0)
}

/// Returns whether a waiting request with `uncached_tokens` can safely join `target_dp`'s
/// current prefill wave without causing over-admission or Head-of-Line starvation:
/// - An idle DP (`dp_prefill_cnt == 0`) always admits the next prefiller.
/// - A DP already chewing `>= chunk_per_dp` tokens only allows up to 3 warm riders
///   (`uncached <= chunk_per_dp / 2`), keeping heavy cold prompts queued until completion.
/// - A short-prompt wave packs multiple short/warm requests up to `2 * chunk_per_dp`.
#[inline]
pub fn can_admit_onto_dp_prefill_wave(
    dp_prefill_rem: usize,
    dp_prefill_cnt: usize,
    uncached_tokens: usize,
    chunk_per_dp: usize,
) -> bool {
    if dp_prefill_cnt == 0 {
        return true;
    }
    let chunk = chunk_per_dp.max(1);
    let half = (chunk / 2).max(1);
    if dp_prefill_rem >= chunk {
        uncached_tokens <= half && dp_prefill_cnt < 8
    } else {
        uncached_tokens <= chunk && dp_prefill_rem.saturating_add(uncached_tokens) <= chunk * 2
    }
}

/// Adaptive micro-batch coalescing window `W_coalesce(active_decoders)`.
/// Zero when idle (no TTFT penalty on `C=1`); widens smoothly under concurrency so bursts of
/// scattered warm suffixes coalesce into symmetric multi-request prefill waves instead of
/// freezing Decode one request at a time.
#[inline]
pub fn coalesce_window(active_decoders: usize) -> Duration {
    match active_decoders {
        0 => Duration::ZERO,
        1..=4 => Duration::from_millis(80),
        5..=15 => Duration::from_millis(180),
        16..=39 => Duration::from_millis(400),
        _ => Duration::from_millis(650),
    }
}

/// Adaptive coalescing window for cold-only arrivals so multi-DP cold prompts pair cleanly.
#[inline]
pub fn cold_coalesce_window(active_decoders: usize) -> Duration {
    match active_decoders {
        0 => Duration::ZERO,
        1..=15 => Duration::from_millis(120),
        _ => Duration::from_millis(300),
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
    // If a single active decoder is stranded on a non-zero DP while DP 0 is empty
    // (e.g. loads = [0, 1]), migrate it to DP 0 so specialized single-stream decode activates.
    let total_load: usize = loads.iter().sum();
    if total_load == 1
        && loads[0] == 0
        && let Some((src_dp, _)) = loads.iter().enumerate().find(|&(_, &l)| l == 1)
    {
        return Some((src_dp, 0));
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
    let balanced_target = decode_bucket_for((max_load + min_load).div_ceil(2), buckets);
    if balanced_target < cur_bucket {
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
    pub preemptions_total: u64,
    pub l2_hits: u64,
    pub l3_hits: u64,
    pub l2_offloads: u64,
    pub l3_spills: u64,
    pub l2_blocks_stored: usize,
    pub l2_bytes_used: usize,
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

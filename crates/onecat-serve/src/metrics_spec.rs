// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Speculative-decode Prometheus telemetry (RSI-0049 per-tier counters).

use std::fmt::Write;

use onecat_engine::{
    EngineStats, HybridSuffixStats, L2StateMetrics, MfuCounters, SchedulerMetricsSnapshot,
    SpecTelemetryStats,
};
use serde_json::{Value, json};

/// Escapes a Prometheus label value per the text exposition format (`\`, `"`, and `\n`).
pub(crate) fn escape_prom_label(val: &str) -> String {
    let mut out = String::with_capacity(val.len());
    for ch in val.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Builds the `/v1/1cat/status` `model.speculative.hybrid_suffix` block when active.
pub(crate) fn build_hybrid_suffix_status(hs: &HybridSuffixStats) -> Option<Value> {
    hs.is_active().then(|| {
        json!({
            "enabled": hs.enabled,
            "suffix_rounds": hs.suffix_rounds,
            "suffix_draft_proposed": hs.suffix_draft_proposed,
            "suffix_draft_accepted": hs.suffix_draft_accepted,
            "suffix_accept_rate": hs.suffix_accept_rate(),
            "dspark_only_rounds": hs.dspark_only_rounds,
            "dspark_only_draft_proposed": hs.dspark_only_draft_proposed,
            "dspark_only_draft_accepted": hs.dspark_only_draft_accepted,
            "dspark_only_accept_rate": hs.dspark_only_accept_rate(),
            "override_share": hs.override_share(),
            "cooldown_skips": hs.cooldown_skips,
        })
    })
}

/// Builds the `/v1/1cat/status` `model.speculative` payload (preserving all legacy fields while
/// exposing true draft acceptance rate, pre/post-truncation counts, active-K distribution,
/// regular non-speculative decode separation, and optional hybrid suffix attribution).
pub(crate) fn build_speculative_status(
    spec_method: Option<&str>,
    spec_dynamic: bool,
    st: &EngineStats,
) -> Option<Value> {
    spec_method.filter(|_| st.mtp_steps > 0).map(|method| {
        let mut obj = json!({
            "method": method,
            "num_speculative_tokens": st.mtp_steps,
            "dynamic": spec_dynamic && st.mtp_steps > 1,
            "rounds": st.mtp_rounds,
            "spec_batch_rounds": st.spec.spec_batch_rounds,
            "cost_samples_by_k": st.spec_cost_samples_by_k,
            "cost_overrides": st.spec_cost_overrides,
            "accepted_tokens": st.mtp_accepted_tokens,
            "avg_accept_len": st.avg_accept_len,
            "draft_proposed": st.spec.draft_proposed,
            "draft_accepted": st.spec.draft_accepted,
            "draft_delivered": st.spec.draft_delivered,
            "verified_tokens": st.spec.verified_tokens,
            "trimmed_tokens": st.spec.trimmed_tokens,
            "draft_accept_rate": st.spec.draft_accept_rate(),
            "draft_delivered_rate": st.spec.draft_delivered_rate(),
            "rounds_by_k": st.spec.rounds_by_k,
            "regular_decode_steps": st.spec.regular_decode_steps,
            "regular_decode_tokens": st.spec.regular_decode_tokens,
        });
        if let Some(hs) = build_hybrid_suffix_status(&st.spec.hybrid_suffix)
            && let Some(map) = obj.as_object_mut()
        {
            map.insert("hybrid_suffix".to_string(), hs);
        }
        obj
    })
}

/// Builds the `/v1/1cat/status` `prefix_cache.l2_state` JSON payload when Premix L2 state tiering is active.
pub(crate) fn build_prefix_state_l2_status(m: &L2StateMetrics) -> Option<Value> {
    (m.capacity > 0).then(|| {
        json!({
            "capacity": m.capacity,
            "resident": m.used,
            "demotes": m.demotes,
            "zero_copy_demotes": m.zero_copy_demotes,
            "promotes": m.promotes,
            "hits": m.hits,
            "evictions": m.evictions,
        })
    })
}

/// Appends Premix L2 CPU prefix-state tier Prometheus metrics when active.
pub(super) fn append_prefix_state_l2_telemetry(
    out: &mut String,
    escaped: &str,
    m: &L2StateMetrics,
) {
    if m.capacity == 0 {
        return;
    }
    let _ = write!(
        out,
        "# HELP onecat_prefix_state_l2_slots_capacity Bounded L2 CPU warm prefix-state slab capacity per rank.\n\
         # TYPE onecat_prefix_state_l2_slots_capacity gauge\n\
         onecat_prefix_state_l2_slots_capacity{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_slots_resident Currently occupied L2 CPU warm prefix-state slots.\n\
         # TYPE onecat_prefix_state_l2_slots_resident gauge\n\
         onecat_prefix_state_l2_slots_resident{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_demotes_total Cumulative L1-to-L2 state DMA demotions.\n\
         # TYPE onecat_prefix_state_l2_demotes_total counter\n\
         onecat_prefix_state_l2_demotes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_zero_copy_demotes_total Cumulative L1-to-L2 mirror re-demotions avoiding DMA.\n\
         # TYPE onecat_prefix_state_l2_zero_copy_demotes_total counter\n\
         onecat_prefix_state_l2_zero_copy_demotes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_promotes_total Cumulative L2-to-L1 state DMA promotions.\n\
         # TYPE onecat_prefix_state_l2_promotes_total counter\n\
         onecat_prefix_state_l2_promotes_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_state_l2_evictions_total Cumulative L2 CPU warm state evictions.\n\
         # TYPE onecat_prefix_state_l2_evictions_total counter\n\
         onecat_prefix_state_l2_evictions_total{{model=\"{escaped}\"}} {}\n",
        m.capacity, m.used, m.demotes, m.zero_copy_demotes, m.promotes, m.evictions,
    );
}

/// Appends the V1-compatible MFU counter family (Issue #2315) when analytic per-GPU estimation
/// is enabled (`ONECAT_MFU_METRICS`). Absent entirely when disabled (the #1532
/// registration-gating lesson): neither the families nor their names are exported.
pub(super) fn append_mfu_telemetry(out: &mut String, escaped: &str, mfu: Option<&MfuCounters>) {
    let Some(m) = mfu else { return };
    let _ = write!(
        out,
        "# HELP vllm:estimated_flops_per_gpu_total Estimated number of floating point operations per GPU (for Model Flops Utilization calculations). Analytic estimate; rate(...[1m]) / 1e12 = TFLOPS per GPU.\n\
         # TYPE vllm:estimated_flops_per_gpu_total counter\n\
         vllm:estimated_flops_per_gpu_total{{model_name=\"{escaped}\"}} {}\n\
         # HELP vllm:estimated_read_bytes_per_gpu_total Estimated number of bytes read from memory per GPU (for Model Flops Utilization calculations). (rate(read[1m]) + rate(write[1m])) / 1e9 = GB/s per GPU.\n\
         # TYPE vllm:estimated_read_bytes_per_gpu_total counter\n\
         vllm:estimated_read_bytes_per_gpu_total{{model_name=\"{escaped}\"}} {}\n\
         # HELP vllm:estimated_write_bytes_per_gpu_total Estimated number of bytes written to memory per GPU (for Model Flops Utilization calculations).\n\
         # TYPE vllm:estimated_write_bytes_per_gpu_total counter\n\
         vllm:estimated_write_bytes_per_gpu_total{{model_name=\"{escaped}\"}} {}\n",
        m.flops, m.read_bytes, m.write_bytes,
    );
}

/// Appends the speculative-decode metric family to the Prometheus exposition: draft token
/// flow, acceptance ratio, mean wall time per verification round, the fixed-width round
/// distribution behind the dynamic-K controller, and the regular-decode baseline for
/// like-for-like comparison (#1891).
pub(super) fn append_spec_telemetry(out: &mut String, escaped: &str, sp: &SpecTelemetryStats) {
    let accept_ratio = if sp.draft_proposed > 0 {
        sp.draft_accepted as f64 / sp.draft_proposed as f64
    } else {
        0.0
    };
    let avg_round_s = if sp.spec_batch_rounds > 0 {
        sp.spec_round_wall_us as f64 / 1e6 / sp.spec_batch_rounds as f64
    } else {
        0.0
    };
    let regular_avg_step_s = if sp.regular_decode_steps > 0 {
        sp.regular_decode_wall_us as f64 / 1e6 / sp.regular_decode_steps as f64
    } else {
        0.0
    };
    let _ = write!(
        out,
        "# HELP onecat_spec_decode_draft_tokens_total Cumulative draft tokens proposed by the drafter.\n\
         # TYPE onecat_spec_decode_draft_tokens_total counter\n\
         onecat_spec_decode_draft_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_draft_accepted_total Cumulative draft tokens accepted by verification.\n\
         # TYPE onecat_spec_decode_draft_accepted_total counter\n\
         onecat_spec_decode_draft_accepted_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_verified_tokens_total Cumulative tokens processed by speculative verification rounds.\n\
         # TYPE onecat_spec_decode_verified_tokens_total counter\n\
         onecat_spec_decode_verified_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_delivered_tokens_total Cumulative target tokens delivered by speculative decoding.\n\
         # TYPE onecat_spec_decode_delivered_tokens_total counter\n\
         onecat_spec_decode_delivered_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_trimmed_tokens_total Cumulative speculative tokens trimmed after acceptance.\n\
         # TYPE onecat_spec_decode_trimmed_tokens_total counter\n\
         onecat_spec_decode_trimmed_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_accept_ratio Accepted draft tokens over proposed draft tokens [0..1].\n\
         # TYPE onecat_spec_decode_accept_ratio gauge\n\
         onecat_spec_decode_accept_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_spec_decode_avg_round_seconds Mean wall time per speculative verification round.\n\
         # TYPE onecat_spec_decode_avg_round_seconds gauge\n\
         onecat_spec_decode_avg_round_seconds{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_spec_decode_rounds_by_k Cumulative speculative verification rounds at draft width k.\n\
         # TYPE onecat_spec_decode_rounds_by_k counter\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"1\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"2\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"3\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"4\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"5\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"6\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"7\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"8\"}} {}\n\
         # HELP onecat_regular_decode_steps_total Cumulative pure regular-decode GPU steps (no speculation).\n\
         # TYPE onecat_regular_decode_steps_total counter\n\
         onecat_regular_decode_steps_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_regular_decode_tokens_total Cumulative tokens emitted by pure regular-decode GPU steps.\n\
         # TYPE onecat_regular_decode_tokens_total counter\n\
         onecat_regular_decode_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_regular_decode_avg_step_seconds Mean wall time per pure regular-decode GPU step.\n\
         # TYPE onecat_regular_decode_avg_step_seconds gauge\n\
         onecat_regular_decode_avg_step_seconds{{model=\"{escaped}\"}} {:.6}\n",
        sp.draft_proposed,
        sp.draft_accepted,
        sp.verified_tokens,
        sp.delivered_tokens,
        sp.trimmed_tokens,
        accept_ratio,
        avg_round_s,
        // The engine records width k at rounds_by_k[k - 1] (telemetry.rs, k in 1..=8).
        sp.rounds_by_k[0],
        sp.rounds_by_k[1],
        sp.rounds_by_k[2],
        sp.rounds_by_k[3],
        sp.rounds_by_k[4],
        sp.rounds_by_k[5],
        sp.rounds_by_k[6],
        sp.rounds_by_k[7],
        sp.regular_decode_steps,
        sp.regular_decode_tokens,
        regular_avg_step_s,
    );
    let hs = &sp.hybrid_suffix;
    if hs.is_active() {
        let _ = write!(
            out,
            "# HELP onecat_spec_hybrid_suffix_rounds_total Cumulative speculative rounds overridden by hybrid suffix lookup.\n\
             # TYPE onecat_spec_hybrid_suffix_rounds_total counter\n\
             onecat_spec_hybrid_suffix_rounds_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_spec_hybrid_suffix_draft_proposed_total Draft tokens proposed on suffix-overridden rounds.\n\
             # TYPE onecat_spec_hybrid_suffix_draft_proposed_total counter\n\
             onecat_spec_hybrid_suffix_draft_proposed_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_spec_hybrid_suffix_draft_accepted_total Draft tokens accepted on suffix-overridden rounds.\n\
             # TYPE onecat_spec_hybrid_suffix_draft_accepted_total counter\n\
             onecat_spec_hybrid_suffix_draft_accepted_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_spec_hybrid_dspark_only_rounds_total Speculative rounds keeping DSpark5 untouched while hybrid suffix is active.\n\
             # TYPE onecat_spec_hybrid_dspark_only_rounds_total counter\n\
             onecat_spec_hybrid_dspark_only_rounds_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_spec_hybrid_dspark_only_draft_accepted_total Draft tokens accepted on pure-DSpark5 rounds while hybrid suffix is active.\n\
             # TYPE onecat_spec_hybrid_dspark_only_draft_accepted_total counter\n\
             onecat_spec_hybrid_dspark_only_draft_accepted_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_spec_hybrid_suffix_cooldown_skips_total Rounds where suffix lookup was skipped by per-slot miss cooldown.\n\
             # TYPE onecat_spec_hybrid_suffix_cooldown_skips_total counter\n\
             onecat_spec_hybrid_suffix_cooldown_skips_total{{model=\"{escaped}\"}} {}\n",
            hs.suffix_rounds,
            hs.suffix_draft_proposed,
            hs.suffix_draft_accepted,
            hs.dspark_only_rounds,
            hs.dspark_only_draft_accepted,
            hs.cooldown_skips,
        );
    }
}

/// Appends vLLM-compatible speculative-decoding draft/accepted token counters so
/// Prometheus scrapers and benchmark harnesses reading `vllm:spec_decode_*` work out of the box.
pub(super) fn append_vllm_spec_compat(out: &mut String, escaped: &str, sp: &SpecTelemetryStats) {
    let _ = write!(
        out,
        "# HELP vllm:spec_decode_num_draft_tokens_total Cumulative draft tokens proposed (vLLM compat).\n\
         # TYPE vllm:spec_decode_num_draft_tokens_total counter\n\
         vllm:spec_decode_num_draft_tokens_total{{model_name=\"{escaped}\"}} {}\n\
         # HELP vllm:spec_decode_num_accepted_tokens_total Cumulative draft tokens accepted (vLLM compat).\n\
         # TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
         vllm:spec_decode_num_accepted_tokens_total{{model_name=\"{escaped}\"}} {}\n",
        sp.draft_proposed, sp.draft_accepted,
    );
}

/// Appends SGLang-aligned scheduler phase, preemption, queue-wait & Decode ITL Prometheus metrics.
pub(super) fn append_scheduler_telemetry(
    out: &mut String,
    escaped: &str,
    sc: &SchedulerMetricsSnapshot,
) {
    let pf_ratio = sc.prefill_time_share_pct / 100.0;
    let dec_ratio = sc.decode_time_share_pct / 100.0;
    let _ = write!(
        out,
        "# HELP onecat_scheduler_prefill_yields_total Cumulative prefill-to-decode yields protecting active decoder ITL.\n\
         # TYPE onecat_scheduler_prefill_yields_total counter\n\
         onecat_scheduler_prefill_yields_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_scheduler_preemptions_total Cumulative KV OOM sequence preemptions back to waiting queue.\n\
         # TYPE onecat_scheduler_preemptions_total counter\n\
         onecat_scheduler_preemptions_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_scheduler_prefill_time_share_ratio Fraction of GPU step time spent in Pure-Prefill [0..1].\n\
         # TYPE onecat_scheduler_prefill_time_share_ratio gauge\n\
         onecat_scheduler_prefill_time_share_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_scheduler_decode_time_share_ratio Fraction of GPU step time spent in Pure-Decode [0..1].\n\
         # TYPE onecat_scheduler_decode_time_share_ratio gauge\n\
         onecat_scheduler_decode_time_share_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_scheduler_queue_wait_ms Rolling scheduler admission queue-wait latency quantiles in milliseconds.\n\
         # TYPE onecat_scheduler_queue_wait_ms gauge\n\
         onecat_scheduler_queue_wait_ms{{model=\"{escaped}\",quantile=\"0.5\"}} {:.3}\n\
         onecat_scheduler_queue_wait_ms{{model=\"{escaped}\",quantile=\"0.95\"}} {:.3}\n\
         # HELP onecat_scheduler_itl_ms Rolling per-sequence inter-token decode latency quantiles in milliseconds.\n\
         # TYPE onecat_scheduler_itl_ms gauge\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.5\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.95\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.99\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"max\"}} {:.3}\n",
        sc.prefill_yields,
        sc.preemptions_total,
        pf_ratio,
        dec_ratio,
        sc.queue_wait_p50_ms,
        sc.queue_wait_p95_ms,
        sc.itl_p50_ms,
        sc.itl_p95_ms,
        sc.itl_p99_ms,
        sc.itl_max_ms,
    );
}

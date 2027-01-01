// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for Prometheus metrics exposition & HTTP serving telemetry.

use std::sync::Arc;
use std::time::Duration;

use onecat_engine::{EngineStats, MfuCounters};

use super::*;

#[test]
fn test_metrics_counters_and_prometheus_output() {
    let metrics = Arc::new(ServeMetrics::new());
    {
        let g1 = metrics.start_request(EndpointKind::ChatCompletions);
        let g2 = metrics.start_request(EndpointKind::AnthropicMessages);
        assert_eq!(metrics.active_requests(), 2);
        metrics.observe_ttft(Duration::from_millis(50));
        metrics.observe_tpot(Duration::from_millis(10));
        metrics.record_tokens(120, 40);
        let prefix: Vec<i32> = (0..24).collect();
        metrics.observe_prompt_prefix(&prefix);
        metrics.observe_prompt_prefix(&prefix);
        metrics.sync_hicache_metrics(12, 34, 0);
        g1.finish_ok();
        g2.finish_err();
    }
    assert_eq!(metrics.active_requests(), 0);
    assert_eq!(metrics.requests_total(), 2);
    assert!((metrics.prefix_cache_hit_rate() - 0.5).abs() < 1e-6);

    let stats = EngineStats {
        ready_secs: 3.25,
        running_reqs: 1,
        kv_blocks_free: 900,
        kv_blocks_total: 1000,
        kv_util: 0.1,
        total_prompt_tokens: 120,
        total_completion_tokens: 40,
        last_prefill_tps: 8500.0,
        last_decode_tps: 145.5,
        mtp_steps: 4,
        mtp_rounds: 20,
        mtp_accepted_tokens: 58,
        avg_accept_len: 2.9,
        prefix_cache_hit_tokens: 96,
        prefix_cache_total_prompt_tokens: 120,
        prefix_cache_hits: 1,
        prefix_cache_lookups: 2,
        hicache_l2_blocks: 64,
        hicache_l2_bytes: 8_388_608,
        hicache_hits: 15,
        hicache_misses: 5,
        hicache_evictions: 40,
        hicache_prefetches: 22,
        gpu_step_in_flight: true,
        gpu_step_tokens: 4096,
        spec: onecat_engine::SpecTelemetryStats {
            spec_batch_rounds: 20,
            draft_proposed: 100,
            draft_accepted: 80,
            verified_tokens: 120,
            delivered_tokens: 62,
            trimmed_tokens: 18,
            spec_round_wall_us: 400_000,
            rounds_by_k: [0, 2, 4, 6, 8, 0, 0, 0],
            regular_decode_steps: 50,
            regular_decode_tokens: 50,
            regular_decode_wall_us: 750_000,
            ..onecat_engine::SpecTelemetryStats::default()
        },
        ..EngineStats::default()
    };
    let body = render_prometheus_with_serve(&stats, Some(&metrics), "qwen4-moe");
    assert!(body.contains("onecat_gpu_step_in_flight{model=\"qwen4-moe\"} 1"));
    assert!(body.contains("onecat_gpu_step_tokens{model=\"qwen4-moe\"} 4096"));
    assert!(body.contains("onecat_spec_decode_avg_accept_length{model=\"qwen4-moe\"} 2.9000"));
    // RSI-0049 speculative-decode telemetry: token flow, ratios, wall time, width distribution
    // and the regular-decode baseline.
    assert!(body.contains("onecat_spec_decode_draft_tokens_total{model=\"qwen4-moe\"} 100"));
    assert!(body.contains("onecat_spec_decode_draft_accepted_total{model=\"qwen4-moe\"} 80"));
    assert!(body.contains("onecat_spec_decode_verified_tokens_total{model=\"qwen4-moe\"} 120"));
    assert!(body.contains("onecat_spec_decode_delivered_tokens_total{model=\"qwen4-moe\"} 62"));
    assert!(body.contains("onecat_spec_decode_trimmed_tokens_total{model=\"qwen4-moe\"} 18"));
    assert!(body.contains("onecat_spec_decode_accept_ratio{model=\"qwen4-moe\"} 0.800000"));
    assert!(body.contains("onecat_spec_decode_avg_round_seconds{model=\"qwen4-moe\"} 0.020000"));
    assert!(body.contains("onecat_spec_decode_rounds_by_k{model=\"qwen4-moe\",width=\"2\"} 2"));
    assert!(body.contains("onecat_spec_decode_rounds_by_k{model=\"qwen4-moe\",width=\"4\"} 6"));
    assert!(body.contains("onecat_spec_decode_rounds_by_k{model=\"qwen4-moe\",width=\"8\"} 0"));
    assert!(body.contains("onecat_regular_decode_steps_total{model=\"qwen4-moe\"} 50"));
    assert!(body.contains("onecat_regular_decode_tokens_total{model=\"qwen4-moe\"} 50"));
    assert!(body.contains("onecat_regular_decode_avg_step_seconds{model=\"qwen4-moe\"} 0.015000"));
    // Every family must start on its own line: the HiCache block, the spec block and the
    // HTTP block each end with a newline so no `# HELP` is glued to a sample value.
    assert!(body.contains(
        "onecat_hicache_l2_bytes{model=\"qwen4-moe\"} 8388608\n# HELP onecat_spec_decode_draft_tokens_total"
    ));
    assert!(body.contains(
        "onecat_regular_decode_avg_step_seconds{model=\"qwen4-moe\"} 0.015000\n# HELP onecat_http_requests_active"
    ));
    assert!(body.contains("onecat_prefix_cache_hit_ratio{model=\"qwen4-moe\"} 0.800000"));
    assert!(body.contains("onecat_prefix_cache_cached_tokens_total{model=\"qwen4-moe\"} 96"));
    assert!(body.contains("onecat_prefix_cache_hit_rate{model=\"qwen4-moe\"} 0.500000"));
    assert!(body.contains("onecat_time_to_first_token_seconds_count{model=\"qwen4-moe\"} 1"));
    assert!(body.contains(
        "onecat_http_requests_total{model=\"qwen4-moe\",endpoint=\"anthropic_messages\"} 1"
    ));
    assert!(body.contains("onecat_http_rejected_429_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_http_auth_failed_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_http_inflight_requests{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_hicache_l2_blocks{model=\"qwen4-moe\"} 64"));
    assert!(body.contains("onecat_hicache_l2_hits_total{model=\"qwen4-moe\"} 15"));
    assert!(body.contains("onecat_hicache_l2_misses_total{model=\"qwen4-moe\"} 5"));
    assert!(body.contains("onecat_hicache_l2_evicts_total{model=\"qwen4-moe\"} 40"));
    assert!(body.contains("onecat_hicache_l2_prefetches_total{model=\"qwen4-moe\"} 22"));
    assert!(body.contains("onecat_hicache_l2_bytes{model=\"qwen4-moe\"} 8388608"));
    assert!(body.contains("vllm:num_requests_running{model_name=\"qwen4-moe\"} 1"));
    assert!(body.contains("vllm:kv_cache_usage_perc{model_name=\"qwen4-moe\"} 0.100000"));
    assert!(body.contains("vllm:prefix_cache_hits_total{model_name=\"qwen4-moe\"} 96"));
    assert!(body.contains("vllm:prefix_cache_queries_total{model_name=\"qwen4-moe\"} 120"));
    assert!(body.contains("vllm:spec_decode_num_draft_tokens_total{model_name=\"qwen4-moe\"} 100"));
    assert!(
        body.contains("vllm:spec_decode_num_accepted_tokens_total{model_name=\"qwen4-moe\"} 80")
    );
    assert!(body.contains("onecat_scheduler_prefill_yields_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_scheduler_preemptions_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_scheduler_itl_ms{model=\"qwen4-moe\",quantile=\"0.99\"} 0.000"));
    assert!(
        body.contains(
            "onecat_scheduler_queue_wait_ms{model=\"qwen4-moe\",quantile=\"0.95\"} 0.000"
        )
    );
}

#[test]
fn test_active_request_guard_records_outcome_exactly_once() {
    let metrics = Arc::new(ServeMetrics::new());
    {
        let mut g_err = metrics.start_request(EndpointKind::ChatCompletions);
        g_err.mark_err();
        g_err.mark_err(); // idempotent
        g_err.mark_ok(); // ignored after err
    }
    assert_eq!(metrics.requests_ok(), 0);
    assert_eq!(metrics.requests_err(), 1);
    assert_eq!(metrics.active_requests(), 0);

    {
        let mut g_ok = metrics.start_request(EndpointKind::Completions);
        g_ok.mark_ok();
        g_ok.mark_err(); // ignored after ok
    }
    assert_eq!(metrics.requests_ok(), 1);
    assert_eq!(metrics.requests_err(), 1);

    {
        let _g_aborted = metrics.start_request(EndpointKind::Responses);
    }
    assert_eq!(metrics.requests_ok(), 1);
    assert_eq!(metrics.requests_err(), 2);
    assert_eq!(metrics.active_requests(), 0);
}

#[test]
fn test_mfu_counter_family_follows_estimation_gate() {
    // Disabled (default): the `vllm:estimated_*` family must not appear at all
    // (the #1532 registration-gating lesson).
    let out = render_prometheus(&EngineStats::default(), "test-model");
    assert!(!out.contains("vllm:estimated_flops_per_gpu_total"));
    assert!(!out.contains("vllm:estimated_read_bytes_per_gpu_total"));
    assert!(!out.contains("vllm:estimated_write_bytes_per_gpu_total"));

    // Enabled: cumulative counters render with the `model_name` label.
    let stats = EngineStats {
        mfu: Some(MfuCounters {
            flops: 1_234_567,
            read_bytes: 8_901_234,
            write_bytes: 56_789,
        }),
        ..EngineStats::default()
    };
    let out = render_prometheus(&stats, "test-model");
    assert!(out.contains("vllm:estimated_flops_per_gpu_total{model_name=\"test-model\"} 1234567"));
    assert!(
        out.contains("vllm:estimated_read_bytes_per_gpu_total{model_name=\"test-model\"} 8901234")
    );
    assert!(
        out.contains("vllm:estimated_write_bytes_per_gpu_total{model_name=\"test-model\"} 56789")
    );
    assert!(out.contains("# TYPE vllm:estimated_flops_per_gpu_total counter"));
}

#[test]
fn p1_11_prometheus_summary_families_separate_mean_max_gauges_and_stay_monotonic() {
    let metrics = Arc::new(ServeMetrics::new());
    {
        let g = metrics.start_request(EndpointKind::Embeddings);
        g.finish_ok();
    }
    assert_eq!(metrics.requests_total(), 1);

    // Observe TTFT/TPOT BEFORE any `record_request_timing`: vllm request prefill/decode
    // summaries MUST stay at 0 (no non-monotonic fallback to ttft_sum_s / tpot_sum_s).
    metrics.observe_ttft(Duration::from_millis(500));
    metrics.observe_tpot(Duration::from_millis(200));

    let before =
        render_prometheus_with_serve(&EngineStats::default(), Some(&metrics), "m\\q\"1\nx");
    assert!(
        before.contains(
            "onecat_http_requests_total{model=\"m\\\\q\\\"1\\nx\",endpoint=\"embeddings\"} 1"
        ),
        "expected escaped model label & embeddings counter in:\n{before}"
    );
    assert!(before.contains(
        "vllm:request_prefill_time_seconds_sum{model_name=\"m\\\\q\\\"1\\nx\"} 0.000000"
    ));
    assert!(
        before
            .contains("vllm:request_prefill_time_seconds_count{model_name=\"m\\\\q\\\"1\\nx\"} 0")
    );
    assert!(
        before.contains(
            "vllm:request_decode_time_seconds_sum{model_name=\"m\\\\q\\\"1\\nx\"} 0.000000"
        )
    );
    assert!(
        before.contains("vllm:request_decode_time_seconds_count{model_name=\"m\\\\q\\\"1\\nx\"} 0")
    );

    // Recording a shorter request timing MUST increase counters monotonically from 0 -> 0.05/0.10.
    metrics.record_request_timing(Duration::from_millis(50), Duration::from_millis(100));
    let after = render_prometheus_with_serve(&EngineStats::default(), Some(&metrics), "test-model");
    assert!(
        after.contains("vllm:request_prefill_time_seconds_sum{model_name=\"test-model\"} 0.050000")
    );
    assert!(after.contains("vllm:request_prefill_time_seconds_count{model_name=\"test-model\"} 1"));
    assert!(
        after.contains("vllm:request_decode_time_seconds_sum{model_name=\"test-model\"} 0.100000")
    );
    assert!(after.contains("vllm:request_decode_time_seconds_count{model_name=\"test-model\"} 1"));

    // OpenMetrics/Prometheus validity: no `*_mean` or `*_max` sample may sit under a `summary`
    // `# TYPE` block; each must have its own `# TYPE ... gauge` header.
    let mut cur_family = "";
    let mut cur_type = "";
    for line in after.lines() {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let mut parts = rest.split_whitespace();
            cur_family = parts.next().unwrap_or("");
            cur_type = parts.next().unwrap_or("");
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let sample_name = line.split(['{', ' ']).next().unwrap_or("");
        if cur_type == "summary" {
            assert!(
                !sample_name.ends_with("_mean") && !sample_name.ends_with("_max"),
                "invalid sample `{sample_name}` inside summary `{cur_family}`"
            );
        }
    }
    for gauge_name in [
        "onecat_time_to_first_token_seconds_mean",
        "onecat_time_to_first_token_seconds_max",
        "onecat_time_per_output_token_seconds_mean",
        "onecat_time_per_output_token_seconds_max",
    ] {
        assert!(
            after.contains(&format!("# TYPE {gauge_name} gauge")),
            "missing gauge TYPE for {gauge_name}"
        );
    }
}

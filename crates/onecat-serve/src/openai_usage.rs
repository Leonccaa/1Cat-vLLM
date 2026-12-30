// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! OpenAI token usage DTOs with 1Cat-vLLM v1 prefix-cache, context, and reasoning parity.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::openai::openai_prompt::{PromptTokensDetails, UsageTimings};

/// Reasoning-token details included in OpenAI `usage.completion_tokens_details`
/// (1Cat-vLLM v1 parity: `completion_tokens_details.reasoning_tokens`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_segments: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_budget_hit: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_budget_enforced: Option<bool>,
}

/// Per-request context occupancy reported in single-choice OpenAI `usage.context`.
///
/// `max_context_tokens` is the same engine-resolved KV limit that `/v1/models`
/// advertises as `max_model_len`, so clients can render context utilization
/// straight from a completion without a second request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContextUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub max_context_tokens: usize,
    /// `(prompt_tokens + completion_tokens) / max_context_tokens`, clamped to `[0, 1]`.
    pub utilization: f64,
}

impl ContextUsage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize, max_context_tokens: usize) -> Self {
        let utilization = if max_context_tokens > 0 {
            ((prompt_tokens + completion_tokens) as f64 / max_context_tokens as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            prompt_tokens,
            completion_tokens,
            max_context_tokens,
            utilization: (utilization * 10_000.0).round() / 10_000.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// Reasoning-token breakdown of the completion (1Cat-vLLM v1 parity:
    /// `usage.completion_tokens_details.reasoning_tokens`). Streaming counts
    /// reasoning-classified engine tokens directly; non-streaming re-encodes
    /// the parsed reasoning segment (an approximation at segment boundaries).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// Prefix-cache split of the prompt (1Cat-vLLM v1 parity:
    /// `usage.prompt_cache_hit_tokens` / `usage.prompt_cache_miss_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_hit_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_miss_tokens: Option<usize>,
    /// Fraction of the prompt served from the prefix cache, rounded to four
    /// decimals like v1's `usage.prefix_cache_hit_rate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cache_hit_rate: Option<f64>,
    /// Context occupancy for this request against the engine-resolved context
    /// limit (the same value `/v1/models` advertises as `max_model_len`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ContextUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<UsageTimings>,
}

impl Usage {
    pub fn with_cache(
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    ) -> Self {
        let cached = cached_tokens.min(prompt_tokens);
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: cached,
            }),
            completion_tokens_details: None,
            prompt_cache_hit_tokens: Some(cached),
            prompt_cache_miss_tokens: Some(prompt_tokens.saturating_sub(cached)),
            prefix_cache_hit_rate: Some(if prompt_tokens > 0 {
                ((cached as f64 / prompt_tokens as f64) * 10_000.0).round() / 10_000.0
            } else {
                0.0
            }),
            context: None,
            timings: None,
        }
    }

    pub fn with_timings(mut self, timings: Option<UsageTimings>) -> Self {
        self.timings = timings;
        self
    }

    pub fn with_context(mut self, context: Option<ContextUsage>) -> Self {
        self.context = context;
        self
    }

    pub(crate) fn with_budget(mut self, counter: &crate::glimmer_budget::Counter) -> Self {
        if let Some(budget) = counter {
            let (used, segments) = budget.counts();
            self.completion_tokens_details = Some(CompletionTokensDetails {
                reasoning_tokens: used,
                thinking_budget: Some(budget.limit),
                reasoning_segments: Some(segments),
                thinking_budget_hit: Some(used >= budget.limit),
                thinking_budget_enforced: Some(used <= budget.limit),
            });
        }
        self
    }

    pub fn with_reasoning_tokens(mut self, reasoning_tokens: usize) -> Self {
        self.completion_tokens_details = Some(CompletionTokensDetails {
            reasoning_tokens: reasoning_tokens.min(self.completion_tokens),
            ..Default::default()
        });
        self
    }
}

pub(crate) fn fallback_request_telemetry(
    t_submit: Instant,
    timing: (Option<Instant>, Option<Instant>),
) -> onecat_engine::RequestTelemetry {
    let pf = timing
        .0
        .map_or(0.0, |ft| ft.duration_since(t_submit).as_secs_f64());
    let dec = match timing {
        (Some(ft), Some(lt)) => lt.saturating_duration_since(ft).as_secs_f64(),
        _ => 0.0,
    };
    onecat_engine::RequestTelemetry {
        queue_s: 0.0,
        prefill_s: pf,
        decode_s: dec,
        inference_s: pf + dec,
        ttft_s: pf,
        num_spec_steps: 0,
        num_draft_tokens: 0,
        num_accepted_draft_tokens: 0,
    }
}

#[cfg(test)]
mod usage_cache_tests {
    use super::*;

    #[test]
    fn usage_cache_fields_keep_v1_parity() {
        let usage = Usage::with_cache(100, 40, 10);
        let value = serde_json::to_value(&usage).unwrap();
        assert_eq!(value["prompt_tokens"].as_u64(), Some(100));
        assert_eq!(
            value["prompt_tokens_details"]["cached_tokens"].as_u64(),
            Some(40)
        );
        assert_eq!(value["prompt_cache_hit_tokens"].as_u64(), Some(40));
        assert_eq!(value["prompt_cache_miss_tokens"].as_u64(), Some(60));
        assert_eq!(value["prefix_cache_hit_rate"].as_f64(), Some(0.4));
    }

    #[test]
    fn usage_cache_fields_clamp_and_handle_empty_prompt() {
        let usage = Usage::with_cache(10, 99, 5);
        let value = serde_json::to_value(&usage).unwrap();
        assert_eq!(value["prompt_cache_hit_tokens"].as_u64(), Some(10));
        assert_eq!(value["prompt_cache_miss_tokens"].as_u64(), Some(0));
        assert_eq!(value["prefix_cache_hit_rate"].as_f64(), Some(1.0));

        let empty = Usage::with_cache(0, 0, 3);
        let value = serde_json::to_value(&empty).unwrap();
        assert_eq!(value["prefix_cache_hit_rate"].as_f64(), Some(0.0));
        assert_eq!(value["prompt_cache_miss_tokens"].as_u64(), Some(0));
    }

    #[test]
    fn usage_context_computes_and_clamps_utilization() {
        let ctx = ContextUsage::new(1500, 500, 8000);
        assert_eq!(ctx.utilization, 0.25);

        let over = ContextUsage::new(9000, 500, 8000);
        assert_eq!(over.utilization, 1.0);

        let zero = ContextUsage::new(100, 20, 0);
        assert_eq!(zero.utilization, 0.0);

        let usage = Usage::with_cache(1500, 0, 500).with_context(Some(ctx));
        let value = serde_json::to_value(&usage).unwrap();
        assert_eq!(value["context"]["max_context_tokens"].as_u64(), Some(8000));
        assert_eq!(value["context"]["utilization"].as_f64(), Some(0.25));
    }

    #[test]
    fn usage_reasoning_tokens_serialize_clamp_and_default_absent() {
        let plain = Usage::with_cache(10, 0, 5);
        let value = serde_json::to_value(&plain).unwrap();
        assert!(value.get("completion_tokens_details").is_none());

        let with_reasoning = Usage::with_cache(10, 0, 5).with_reasoning_tokens(3);
        let value = serde_json::to_value(&with_reasoning).unwrap();
        assert_eq!(
            value["completion_tokens_details"]["reasoning_tokens"].as_u64(),
            Some(3)
        );

        let clamped = Usage::with_cache(10, 0, 5).with_reasoning_tokens(9);
        let value = serde_json::to_value(&clamped).unwrap();
        assert_eq!(
            value["completion_tokens_details"]["reasoning_tokens"].as_u64(),
            Some(5)
        );
    }

    #[test]
    fn chat_sse_driver_reports_reasoning_tokens_and_context_usage() {
        use crate::openai_stream::ChatSseDriver;
        use crate::parsers::{OutputStreamParser, ParserFamily};
        use onecat_engine::FinishReason;

        let parser = OutputStreamParser::new(ParserFamily::Qwen, false, true, true);
        let mut driver = ChatSseDriver::new(
            "chatcmpl-test".to_string(),
            "qwen4".to_string(),
            1_700_000_000,
            true,
            12,
            parser,
        )
        .with_max_context(100);

        let mut payloads = Vec::new();
        for (txt, fr, ct) in [
            ("<think>reason", None, 1),
            ("ing about x</think>", None, 2),
            (" Final answer.", Some(FinishReason::Stop), 5),
        ] {
            payloads.extend(driver.push_token(txt, fr, 12, ct));
        }

        let chunks: Vec<serde_json::Value> = payloads
            .iter()
            .map(|p| serde_json::from_str::<serde_json::Value>(p).unwrap())
            .collect();
        let usage_chunk = chunks.last().unwrap();
        let reasoning_tokens =
            usage_chunk["usage"]["completion_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .expect("usage.completion_tokens_details.reasoning_tokens missing");
        assert!((1..=3).contains(&reasoning_tokens));
        assert_eq!(
            usage_chunk["usage"]["context"]["max_context_tokens"].as_u64(),
            Some(100)
        );
        assert_eq!(
            usage_chunk["usage"]["context"]["utilization"].as_f64(),
            Some(0.17)
        );

        let parser_plain = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
        let mut plain_driver = ChatSseDriver::new(
            "chatcmpl-plain".to_string(),
            "qwen4".to_string(),
            1_700_000_000,
            true,
            12,
            parser_plain,
        );
        let plain_payloads =
            plain_driver.push_token("Just content.", Some(FinishReason::Stop), 12, 2);
        let plain_last: serde_json::Value =
            serde_json::from_str(plain_payloads.last().unwrap()).unwrap();
        assert_eq!(
            plain_last["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64(),
            Some(0)
        );
    }
}

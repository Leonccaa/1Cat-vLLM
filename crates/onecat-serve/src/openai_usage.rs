// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! OpenAI token usage DTOs with 1Cat-vLLM v1 prefix-cache field parity.

use serde::{Deserialize, Serialize};

use crate::openai::openai_prompt::{PromptTokensDetails, UsageTimings};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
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
            prompt_cache_hit_tokens: Some(cached),
            prompt_cache_miss_tokens: Some(prompt_tokens.saturating_sub(cached)),
            prefix_cache_hit_rate: Some(if prompt_tokens > 0 {
                ((cached as f64 / prompt_tokens as f64) * 10_000.0).round() / 10_000.0
            } else {
                0.0
            }),
            timings: None,
        }
    }

    pub fn with_timings(mut self, timings: Option<UsageTimings>) -> Self {
        self.timings = timings;
        self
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
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.2 — Multi-choice SSE usage aggregation, error payloads & completion offset tracking.

use onecat_engine::{FinishReason, OnecatEngine, TokenOutput};
use serde_json::{Value, json};

use crate::openai_types::{ContextUsage, Usage, format_completion_top_logprobs_with};

/// Tracks per-token character offsets for `/v1/completions` logprobs independently of
/// stop-string holdback and truncation in `TokenOutput.text_delta`.
#[derive(Debug, Default)]
pub(crate) struct CompletionOffsetTracker {
    text_offset: usize,
    pending_utf8_ids: Vec<i32>,
}

impl CompletionOffsetTracker {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_initial_offset(text_offset: usize) -> Self {
        Self {
            text_offset,
            pending_utf8_ids: Vec::new(),
        }
    }

    pub(crate) fn next_token_label_and_offset(
        &mut self,
        tok: &TokenOutput,
        mut decode_raw: impl FnMut(i32) -> String,
        mut decode_slice: impl FnMut(&[i32]) -> String,
    ) -> (String, usize) {
        let offset = self.text_offset;
        if tok.token_id < 0 {
            let label = tok.text_delta.clone();
            self.text_offset += label.chars().count();
            return (label, offset);
        }
        let label = decode_raw(tok.token_id);
        let advance = if !self.pending_utf8_ids.is_empty() || label.contains('\u{FFFD}') {
            self.pending_utf8_ids.push(tok.token_id);
            let combined = decode_slice(&self.pending_utf8_ids);
            if !combined.ends_with('\u{FFFD}')
                || tok.finish_reason.is_some()
                || self.pending_utf8_ids.len() >= 4
            {
                self.pending_utf8_ids.clear();
                combined.chars().count()
            } else {
                0
            }
        } else {
            label.chars().count()
        };
        self.text_offset += advance;
        (label, offset)
    }
}

pub(crate) fn format_completion_token_logprob_tracked_with(
    tok: &TokenOutput,
    tracker: &mut CompletionOffsetTracker,
    return_tokens_as_token_ids: bool,
    mut decode_raw: impl FnMut(i32) -> String,
    decode_slice: impl FnMut(&[i32]) -> String,
) -> Option<Value> {
    let lp = tok.logprob_info.as_ref()?;
    let (decoded_str, text_offset) =
        tracker.next_token_label_and_offset(tok, &mut decode_raw, decode_slice);
    let use_token_ids = return_tokens_as_token_ids && tok.token_id >= 0;
    let token_str = if use_token_ids {
        format!("token_id:{}", tok.token_id)
    } else {
        decoded_str
    };
    let top_map = if use_token_ids {
        format_completion_top_logprobs_with(lp, |tid| format!("token_id:{tid}"))
    } else {
        format_completion_top_logprobs_with(lp, decode_raw)
    };
    Some(json!({
        "text_offset": [text_offset],
        "tokens": [token_str],
        "token_logprobs": [lp.logprob],
        "top_logprobs": [Value::Object(top_map)],
    }))
}

pub(crate) fn format_completion_token_logprob_tracked(
    engine: &OnecatEngine,
    tok: &TokenOutput,
    tracker: &mut CompletionOffsetTracker,
    return_tokens_as_token_ids: bool,
) -> Option<Value> {
    format_completion_token_logprob_tracked_with(
        tok,
        tracker,
        return_tokens_as_token_ids,
        |tid| engine.decode_raw(&[tid]).unwrap_or_default(),
        |ids| engine.decode(ids).unwrap_or_default(),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MultiChoiceError {
    pub(crate) err_type: &'static str,
    pub(crate) message: &'static str,
}

impl MultiChoiceError {
    pub(crate) const INVALID_TOOL_CALL: Self = Self {
        err_type: "invalid_tool_call",
        message: "model emitted a malformed tool call; no complete call was produced",
    };

    pub(crate) const TIMEOUT: Self = Self {
        err_type: "timeout_error",
        message: "request exceeded configured timeout",
    };

    pub(crate) const STREAM_EOF: Self = Self {
        err_type: "stream_eof",
        message: "generation stream ended unexpectedly before completion",
    };

    pub(crate) fn from_finish_reason(reason: FinishReason) -> Option<Self> {
        crate::openai::openai_prompt::finish_reason_error_spec(reason)
            .map(|(_, err_type, message)| Self { err_type, message })
    }
}

pub(crate) enum MultiSseMsg {
    Payload {
        payload: String,
        choice_idx: usize,
        prompt_idx: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        reasoning_tokens: usize,
        attach_usage: bool,
    },
    Done {
        choice_idx: usize,
        prompt_idx: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        reasoning_tokens: usize,
        error: Option<MultiChoiceError>,
    },
}

pub(crate) struct MultiUsageMeta {
    pub(crate) req_id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
    pub(crate) is_completion: bool,
    pub(crate) include_usage: bool,
    pub(crate) continuous_usage_stats: bool,
    pub(crate) max_context: Option<usize>,
}

pub(crate) fn inject_usage_into_chunk(payload: String, usage: &Usage) -> String {
    if let Ok(mut val) = serde_json::from_str::<Value>(&payload)
        && let Some(obj) = val.as_object_mut()
        && let Ok(usage_val) = serde_json::to_value(usage)
    {
        obj.insert("usage".to_string(), usage_val);
        if let Ok(s) = serde_json::to_string(&val) {
            return s;
        }
    }
    payload
}

pub(crate) fn build_multi_error_payload(
    failed: &mut Vec<(usize, MultiChoiceError)>,
) -> Option<String> {
    if failed.is_empty() {
        return None;
    }
    failed.sort_unstable_by_key(|(idx, _)| *idx);
    failed.dedup_by_key(|(idx, _)| *idx);
    let failed_indices: Vec<usize> = failed.iter().map(|(idx, _)| *idx).collect();
    let primary = failed
        .iter()
        .find(|(_, e)| e.err_type == MultiChoiceError::TIMEOUT.err_type)
        .or_else(|| failed.first())
        .map(|(_, e)| *e)?;
    serde_json::to_string(&json!({
        "error": {
            "type": primary.err_type,
            "message": primary.message,
            "failed_indices": failed_indices,
        }
    }))
    .ok()
}

pub(crate) fn build_aggregated_usage(
    prompt_len: usize,
    cached_by_prompt: &[Option<usize>],
    completion_by_choice: &[usize],
    reasoning_by_choice: &[usize],
    meta: &MultiUsageMeta,
    timings: Option<crate::openai::openai_prompt::UsageTimings>,
) -> Usage {
    let total_completion: usize = completion_by_choice.iter().sum();
    let total_cached = cached_by_prompt
        .iter()
        .copied()
        .flatten()
        .sum::<usize>()
        .min(prompt_len);
    let mut usage =
        Usage::with_cache(prompt_len, total_cached, total_completion).with_timings(timings);
    if !meta.is_completion {
        let total_reasoning: usize = reasoning_by_choice.iter().sum();
        usage = usage.with_reasoning_tokens(total_reasoning).with_context(
            meta.max_context
                .map(|max| ContextUsage::new(prompt_len, total_completion, max)),
        );
    }
    usage
}

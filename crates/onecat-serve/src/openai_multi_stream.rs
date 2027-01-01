// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.1 — OpenAI n > 1 multi-choice SSE fan-in streaming with immediate disconnect cancel.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream;
use onecat_engine::{FinishReason, GenerationHandle, OnecatEngine};
use serde_json::Value;
use tokio::sync::{mpsc, watch};

use crate::metrics::{ActiveRequestGuard, ServeMetrics};
use crate::openai_stream::ChatSseDriver;
use crate::openai_types::{
    ChatCompletionChunk, CompletionChoice, CompletionResponse, format_chat_token_logprob,
};
use crate::otel::ActiveRequestSpan;
use crate::parsers::{OutputStreamParser, ParserFamily, ToolParamSchemaIndex};

#[path = "openai_multi_helpers.rs"]
mod multi_helpers;

#[cfg(test)]
pub(crate) use multi_helpers::format_completion_token_logprob_tracked_with;
pub(crate) use multi_helpers::{
    CompletionOffsetTracker, MultiChoiceError, MultiSseMsg, MultiUsageMeta,
    format_completion_token_logprob_tracked,
};
use multi_helpers::{build_aggregated_usage, build_multi_error_payload, inject_usage_into_chunk};

/// RAII broadcast guard held by the SSE stream; dropping it on client disconnect wakes every
/// spawned `n > 1` choice task immediately so all remaining `GenerationHandle`s cancel at once.
pub(crate) struct MultiSseCancelGuard(pub(crate) watch::Sender<bool>);

impl Drop for MultiSseCancelGuard {
    fn drop(&mut self) {
        let _ = self.0.send(true);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn unfold_multi_sse(
    rx: mpsc::UnboundedReceiver<MultiSseMsg>,
    cancel_guard: MultiSseCancelGuard,
    guard: ActiveRequestGuard,
    prompt_len: usize,
    prompt_count: usize,
    t_submit: Instant,
    span: ActiveRequestSpan,
    usage_meta: Option<MultiUsageMeta>,
) -> Response {
    struct State {
        rx: mpsc::UnboundedReceiver<MultiSseMsg>,
        _cancel_guard: MultiSseCancelGuard,
        guard: ActiveRequestGuard,
        prompt_len: usize,
        cached_by_prompt: Vec<Option<usize>>,
        completion_by_choice: Vec<usize>,
        reasoning_by_choice: Vec<usize>,
        t_submit: Instant,
        first_payload_t: Option<Instant>,
        last_payload_t: Option<Instant>,
        span: ActiveRequestSpan,
        usage_meta: Option<MultiUsageMeta>,
        failed_choices: Vec<(usize, MultiChoiceError)>,
        pending_tail: VecDeque<Event>,
        finished: bool,
    }
    let init = State {
        rx,
        _cancel_guard: cancel_guard,
        guard,
        prompt_len,
        cached_by_prompt: vec![None; prompt_count.max(1)],
        completion_by_choice: Vec::new(),
        reasoning_by_choice: Vec::new(),
        t_submit,
        first_payload_t: None,
        last_payload_t: None,
        span,
        usage_meta,
        failed_choices: Vec::new(),
        pending_tail: VecDeque::new(),
        finished: false,
    };
    let sse = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending_tail.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.finished {
                return None;
            }
            match st.rx.recv().await {
                Some(MultiSseMsg::Payload {
                    payload,
                    choice_idx,
                    prompt_idx,
                    completion_tokens,
                    cached_tokens,
                    reasoning_tokens,
                    attach_usage,
                }) => {
                    let now = Instant::now();
                    match st.last_payload_t {
                        None => {
                            st.first_payload_t = Some(now);
                            st.span.record_prefill(now.duration_since(st.t_submit));
                        }
                        Some(prev) => st.span.record_decode(now.duration_since(prev)),
                    }
                    st.last_payload_t = Some(now);
                    if st.completion_by_choice.len() <= choice_idx {
                        st.completion_by_choice.resize(choice_idx + 1, 0);
                        st.reasoning_by_choice.resize(choice_idx + 1, 0);
                    }
                    st.completion_by_choice[choice_idx] =
                        st.completion_by_choice[choice_idx].max(completion_tokens);
                    st.reasoning_by_choice[choice_idx] =
                        st.reasoning_by_choice[choice_idx].max(reasoning_tokens);
                    if let Some(slot) = st.cached_by_prompt.get_mut(prompt_idx)
                        && (cached_tokens > 0 || (slot.is_none() && completion_tokens > 0))
                    {
                        *slot = Some(slot.map_or(cached_tokens, |prev| prev.min(cached_tokens)));
                    }
                    let out_payload = if attach_usage
                        && let Some(ref u) = st.usage_meta
                        && u.continuous_usage_stats
                    {
                        let usage = build_aggregated_usage(
                            st.prompt_len,
                            &st.cached_by_prompt,
                            &st.completion_by_choice,
                            &st.reasoning_by_choice,
                            u,
                            None,
                        );
                        inject_usage_into_chunk(payload, &usage)
                    } else {
                        payload
                    };
                    return Some((
                        Ok::<Event, Infallible>(Event::default().data(out_payload)),
                        st,
                    ));
                }
                Some(MultiSseMsg::Done {
                    choice_idx,
                    prompt_idx,
                    completion_tokens,
                    cached_tokens,
                    reasoning_tokens,
                    error,
                }) => {
                    if st.completion_by_choice.len() <= choice_idx {
                        st.completion_by_choice.resize(choice_idx + 1, 0);
                        st.reasoning_by_choice.resize(choice_idx + 1, 0);
                    }
                    st.completion_by_choice[choice_idx] =
                        st.completion_by_choice[choice_idx].max(completion_tokens);
                    st.reasoning_by_choice[choice_idx] =
                        st.reasoning_by_choice[choice_idx].max(reasoning_tokens);
                    if let Some(slot) = st.cached_by_prompt.get_mut(prompt_idx)
                        && (error.is_none() || completion_tokens > 0 || cached_tokens > 0)
                    {
                        *slot = Some(slot.map_or(cached_tokens, |prev| prev.min(cached_tokens)));
                    }
                    if let Some(err) = error {
                        st.failed_choices.push((choice_idx, err));
                    }
                    let total_completion: usize = st.completion_by_choice.iter().sum();
                    st.span.record_tokens(st.prompt_len, total_completion);
                }
                None => {
                    let total_completion: usize = st.completion_by_choice.iter().sum();
                    st.span.record_tokens(st.prompt_len, total_completion);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_len, total_completion);
                    if st.failed_choices.is_empty() {
                        st.guard.mark_ok();
                    } else {
                        st.guard.mark_err();
                    }
                    if let Some(ref u) = st.usage_meta
                        && u.include_usage
                        && !u.continuous_usage_stats
                    {
                        let timings = st.first_payload_t.map(|ft| {
                            let ttft_s = ft.duration_since(st.t_submit).as_secs_f64();
                            let decode_s = st
                                .last_payload_t
                                .map_or(0.0, |lt| lt.saturating_duration_since(ft).as_secs_f64());
                            crate::openai::openai_prompt::UsageTimings {
                                queue_s: 0.0,
                                prefill_s: ttft_s,
                                decode_s,
                                inference_s: ttft_s + decode_s,
                                ttft_s,
                            }
                        });
                        let usage = build_aggregated_usage(
                            st.prompt_len,
                            &st.cached_by_prompt,
                            &st.completion_by_choice,
                            &st.reasoning_by_choice,
                            u,
                            timings,
                        );
                        let serialized = if u.is_completion {
                            serde_json::to_string(&CompletionResponse {
                                id: u.req_id.clone(),
                                object: "text_completion",
                                created: u.created,
                                model: u.model.clone(),
                                choices: Vec::new(),
                                usage: Some(usage),
                            })
                        } else {
                            serde_json::to_string(&ChatCompletionChunk {
                                id: u.req_id.clone(),
                                object: "chat.completion.chunk",
                                created: u.created,
                                model: u.model.clone(),
                                choices: Vec::new(),
                                usage: Some(usage),
                                metrics: None,
                            })
                        };
                        if let Ok(p) = serialized {
                            st.pending_tail.push_back(Event::default().data(p));
                        }
                    }
                    if let Some(err_payload) = build_multi_error_payload(&mut st.failed_choices) {
                        st.pending_tail
                            .push_back(Event::default().data(err_payload));
                    }
                    st.pending_tail.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
            }
        }
    });
    crate::progress_timeout::with_sse_headers(
        Sse::new(sse)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response(),
    )
}

pub(crate) struct MultiChatMeta {
    pub(crate) req_id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
    pub(crate) include_usage: bool,
    pub(crate) continuous_usage_stats: bool,
    pub(crate) prompt_len: usize,
    pub(crate) max_context: Option<usize>,
    pub(crate) parser_family: ParserFamily,
    pub(crate) implicit_thinking: bool,
    pub(crate) parse_reasoning: bool,
    pub(crate) parse_tools: bool,
    pub(crate) tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
    pub(crate) want_logprobs: bool,
    pub(crate) return_token_ids: bool,
    pub(crate) t_submit: Instant,
    pub(crate) request_timeout: Duration,
    pub(crate) span: ActiveRequestSpan,
}

pub(crate) fn reindex_sse_chunk(payload: String, choice_idx: usize) -> String {
    if choice_idx == 0 {
        return payload;
    }
    if let Ok(mut val) = serde_json::from_str::<Value>(&payload)
        && let Some(first) = val
            .get_mut("choices")
            .and_then(Value::as_array_mut)
            .and_then(|arr| arr.first_mut())
        && let Some(obj) = first.as_object_mut()
    {
        obj.insert("index".to_string(), Value::from(choice_idx));
        if let Ok(s) = serde_json::to_string(&val) {
            return s;
        }
    }
    payload
}

pub(crate) fn stream_multi_chat_sse(
    handles: Vec<GenerationHandle>,
    guard: ActiveRequestGuard,
    engine: Arc<OnecatEngine>,
    metrics: Arc<ServeMetrics>,
    meta: MultiChatMeta,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, cancel_rx_root) = watch::channel(false);
    let request_timeout = meta.request_timeout;
    for (choice_idx, mut handle) in handles.into_iter().enumerate() {
        let tx_c = tx.clone();
        let mut cancel_rx = cancel_rx_root.clone();
        let engine_c = Arc::clone(&engine);
        let metrics_c = Arc::clone(&metrics);
        let t_submit = meta.t_submit;
        let want_logprobs = meta.want_logprobs;
        let mut driver = ChatSseDriver::new(
            meta.req_id.clone(),
            meta.model.clone(),
            meta.created,
            false,
            meta.prompt_len,
            OutputStreamParser::with_tool_schemas(
                meta.parser_family,
                meta.implicit_thinking,
                meta.parse_reasoning,
                meta.parse_tools,
                meta.tool_schemas.clone(),
            ),
        )
        .with_return_token_ids(meta.return_token_ids)
        .with_continuous_usage_stats(false);
        driver.defer_tool_error = true;
        tokio::spawn(async move {
            let mut last_tok_t: Option<Instant> = None;
            let mut completion_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut error: Option<MultiChoiceError> = None;
            let send_chunk = |p: String, comp: usize, cached: usize, reas: usize| {
                tx_c.send(MultiSseMsg::Payload {
                    payload: reindex_sse_chunk(p, choice_idx),
                    choice_idx,
                    prompt_idx: 0,
                    completion_tokens: comp,
                    cached_tokens: cached,
                    reasoning_tokens: reas,
                    attach_usage: true,
                })
                .is_ok()
            };
            loop {
                let step = tokio::select! {
                    biased;
                    _ = cancel_rx.wait_for(|&c| c) => {
                        handle.cancel();
                        return;
                    }
                    res = crate::progress_timeout::next_token_with_progress(
                        &mut handle,
                        request_timeout,
                        || engine_c.step_progress_counter(),
                    ) => res,
                };
                match step {
                    Ok(Some(tok)) => {
                        let now = Instant::now();
                        match last_tok_t {
                            None => metrics_c.observe_ttft(now.duration_since(t_submit)),
                            Some(prev) => metrics_c.observe_tpot(now.duration_since(prev)),
                        }
                        last_tok_t = Some(now);
                        completion_tokens = tok.completion_tokens;
                        cached_tokens = cached_tokens.max(tok.cached_tokens);
                        let is_end = tok.finish_reason.is_some();
                        if let Some(err) = tok
                            .finish_reason
                            .and_then(MultiChoiceError::from_finish_reason)
                        {
                            error = Some(err);
                            let reas = driver.reasoning_tokens();
                            for p in driver.finish_truncated_frames() {
                                if !send_chunk(p, completion_tokens, cached_tokens, reas) {
                                    return;
                                }
                            }
                            break;
                        }
                        let lp = want_logprobs
                            .then(|| format_chat_token_logprob(&engine_c, &tok))
                            .flatten();
                        let frames = driver.push_token_with_stop(
                            &tok.text_delta,
                            tok.finish_reason,
                            tok.matched_stop.as_deref(),
                            tok.prompt_tokens,
                            tok.cached_tokens,
                            tok.completion_tokens,
                            lp,
                            Some(tok.token_id),
                        );
                        let reas = driver.reasoning_tokens();
                        for p in frames {
                            if !send_chunk(p, completion_tokens, cached_tokens, reas) {
                                handle.cancel();
                                return;
                            }
                        }
                        if is_end {
                            if driver.invalid_tool_call {
                                error = Some(MultiChoiceError::INVALID_TOOL_CALL);
                            }
                            break;
                        }
                    }
                    Ok(None) => {
                        error = Some(MultiChoiceError::STREAM_EOF);
                        let reas = driver.reasoning_tokens();
                        for p in driver.finish_truncated_frames() {
                            if !send_chunk(p, completion_tokens, cached_tokens, reas) {
                                return;
                            }
                        }
                        break;
                    }
                    Err(()) => {
                        handle.cancel();
                        error = Some(MultiChoiceError::TIMEOUT);
                        let reas = driver.reasoning_tokens();
                        for p in driver.finish_truncated_frames() {
                            if !send_chunk(p, completion_tokens, cached_tokens, reas) {
                                return;
                            }
                        }
                        break;
                    }
                }
            }
            let _ = tx_c.send(MultiSseMsg::Done {
                choice_idx,
                prompt_idx: 0,
                completion_tokens,
                cached_tokens,
                reasoning_tokens: driver.reasoning_tokens(),
                error,
            });
        });
    }
    drop(tx);
    let usage_meta =
        (meta.include_usage || meta.continuous_usage_stats).then_some(MultiUsageMeta {
            req_id: meta.req_id,
            model: meta.model,
            created: meta.created,
            is_completion: false,
            include_usage: meta.include_usage,
            continuous_usage_stats: meta.continuous_usage_stats,
            max_context: meta.max_context,
        });
    unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        meta.prompt_len,
        1,
        meta.t_submit,
        meta.span,
        usage_meta,
    )
}

pub(crate) struct MultiCompletionMeta {
    pub(crate) engine: Arc<OnecatEngine>,
    pub(crate) req_id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
    pub(crate) include_usage: bool,
    pub(crate) continuous_usage_stats: bool,
    pub(crate) prompt_len: usize,
    pub(crate) prompt_count: usize,
    pub(crate) n_per_prompt: usize,
    pub(crate) want_logprobs: bool,
    pub(crate) return_token_ids: bool,
    pub(crate) return_tokens_as_token_ids: bool,
    pub(crate) echo_prefixes: Vec<String>,
    pub(crate) t_submit: Instant,
    pub(crate) request_timeout: Duration,
    pub(crate) span: ActiveRequestSpan,
}

pub(crate) fn stream_multi_completion_sse(
    handles: Vec<GenerationHandle>,
    guard: ActiveRequestGuard,
    metrics: Arc<ServeMetrics>,
    meta: MultiCompletionMeta,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, cancel_rx_root) = watch::channel(false);
    let request_timeout = meta.request_timeout;
    let n_per = meta.n_per_prompt.max(1);
    for (choice_idx, mut handle) in handles.into_iter().enumerate() {
        let prompt_idx = choice_idx / n_per;
        let tx_c = tx.clone();
        let mut cancel_rx = cancel_rx_root.clone();
        let engine_c = Arc::clone(&meta.engine);
        let metrics_c = Arc::clone(&metrics);
        let req_id_c = meta.req_id.clone();
        let model_c = meta.model.clone();
        let created = meta.created;
        let want_logprobs = meta.want_logprobs;
        let return_token_ids = meta.return_token_ids;
        let return_tokens_as_token_ids = meta.return_tokens_as_token_ids;
        let echo_prefix = meta
            .echo_prefixes
            .get(prompt_idx)
            .cloned()
            .filter(|s| !s.is_empty());
        let initial_offset = echo_prefix.as_deref().map_or(0, |s| s.chars().count());
        let t_submit = meta.t_submit;
        tokio::spawn(async move {
            let mut last_tok_t: Option<Instant> = None;
            let mut pending_echo = echo_prefix;
            let mut offset_tracker = CompletionOffsetTracker::with_initial_offset(initial_offset);
            let mut completion_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut error: Option<MultiChoiceError> = None;
            loop {
                let step = tokio::select! {
                    biased;
                    _ = cancel_rx.wait_for(|&c| c) => {
                        handle.cancel();
                        return;
                    }
                    res = crate::progress_timeout::next_token_with_progress(
                        &mut handle,
                        request_timeout,
                        || engine_c.step_progress_counter(),
                    ) => res,
                };
                match step {
                    Ok(Some(tok)) => {
                        let now = Instant::now();
                        match last_tok_t {
                            None => metrics_c.observe_ttft(now.duration_since(t_submit)),
                            Some(prev) => metrics_c.observe_tpot(now.duration_since(prev)),
                        }
                        last_tok_t = Some(now);
                        completion_tokens = tok.completion_tokens;
                        cached_tokens = cached_tokens.max(tok.cached_tokens);
                        if let Some(err) = tok
                            .finish_reason
                            .and_then(MultiChoiceError::from_finish_reason)
                        {
                            error = Some(err);
                            break;
                        }
                        if let Some(prefix) = pending_echo.take() {
                            let echo_chunk = CompletionResponse {
                                id: req_id_c.clone(),
                                object: "text_completion",
                                created,
                                model: model_c.clone(),
                                choices: vec![CompletionChoice {
                                    text: prefix,
                                    index: choice_idx,
                                    logprobs: None,
                                    token_ids: None,
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            if let Ok(p) = serde_json::to_string(&echo_chunk)
                                && tx_c
                                    .send(MultiSseMsg::Payload {
                                        payload: p,
                                        choice_idx,
                                        prompt_idx,
                                        completion_tokens: 0,
                                        cached_tokens,
                                        reasoning_tokens: 0,
                                        attach_usage: false,
                                    })
                                    .is_err()
                            {
                                handle.cancel();
                                return;
                            }
                        }
                        let finish_str = tok.finish_reason.map(FinishReason::as_openai_str);
                        let logprobs = want_logprobs
                            .then(|| {
                                format_completion_token_logprob_tracked(
                                    &engine_c,
                                    &tok,
                                    &mut offset_tracker,
                                    return_tokens_as_token_ids,
                                )
                            })
                            .flatten();
                        let token_ids =
                            (return_token_ids && tok.token_id >= 0).then(|| vec![tok.token_id]);
                        let chunk = CompletionResponse {
                            id: req_id_c.clone(),
                            object: "text_completion",
                            created,
                            model: model_c.clone(),
                            choices: vec![CompletionChoice {
                                text: tok.text_delta,
                                index: choice_idx,
                                logprobs,
                                token_ids,
                                finish_reason: finish_str,
                            }],
                            usage: None,
                        };
                        if let Ok(p) = serde_json::to_string(&chunk)
                            && tx_c
                                .send(MultiSseMsg::Payload {
                                    payload: p,
                                    choice_idx,
                                    prompt_idx,
                                    completion_tokens,
                                    cached_tokens,
                                    reasoning_tokens: 0,
                                    attach_usage: true,
                                })
                                .is_err()
                        {
                            handle.cancel();
                            return;
                        }
                        if finish_str.is_some() {
                            break;
                        }
                    }
                    Ok(None) => {
                        error = Some(MultiChoiceError::STREAM_EOF);
                        break;
                    }
                    Err(()) => {
                        handle.cancel();
                        error = Some(MultiChoiceError::TIMEOUT);
                        break;
                    }
                }
            }
            let _ = tx_c.send(MultiSseMsg::Done {
                choice_idx,
                prompt_idx,
                completion_tokens,
                cached_tokens,
                reasoning_tokens: 0,
                error,
            });
        });
    }
    drop(tx);
    let usage_meta =
        (meta.include_usage || meta.continuous_usage_stats).then_some(MultiUsageMeta {
            req_id: meta.req_id,
            model: meta.model,
            created: meta.created,
            is_completion: true,
            include_usage: meta.include_usage,
            continuous_usage_stats: meta.continuous_usage_stats,
            max_context: None,
        });
    unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        meta.prompt_len,
        meta.prompt_count,
        meta.t_submit,
        meta.span,
        usage_meta,
    )
}

#[cfg(test)]
#[path = "openai_multi_stream_tests.rs"]
mod tests;

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Shared OpenAI Chat Completions & `/tokenize` prompt preparation and encoding.

use std::time::Instant;

use crate::json_extract::ApiJson;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use onecat_engine::{FinishReason, VisionImageInput};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::ServeState;
use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, RenderedPrompt, TemplateMessage,
    validate_tool_result_references,
};
use crate::grammar::{
    JsonSchemaCompiler, ResponseFormat, StructuredConstraint, ToolChoice, ToolGrammarOptions,
    compile_tool_grammar_with_response, parse_openai_tool_choice,
};
use crate::metrics::{ActiveRequestGuard, EndpointKind};
use crate::openai_types::{
    ChatMessage, TokenizeRequest, TokenizeResponse, inject_constraint_instruction,
};
use crate::otel::ActiveRequestSpan;
use crate::parsers::ParserFamily;
use crate::vision_input;

use super::bad_request;

pub(crate) const KV_CAPACITY_ERR_TYPE: &str = "kv_capacity_exceeded";
pub(crate) const KV_CAPACITY_ERR_MSG: &str =
    "request could not complete due to insufficient GPU KV cache capacity";
pub(crate) const INTERNAL_ERR_TYPE: &str = "server_error";
pub(crate) const INTERNAL_ERR_MSG: &str =
    "request could not complete due to an internal disaggregated inference error";

/// Maps terminal error `FinishReason` variants to `(HTTP status, error.type, error.message)`.
pub(crate) fn finish_reason_error_spec(
    reason: FinishReason,
) -> Option<(StatusCode, &'static str, &'static str)> {
    match reason {
        FinishReason::CapacityExceeded => Some((
            StatusCode::SERVICE_UNAVAILABLE,
            KV_CAPACITY_ERR_TYPE,
            KV_CAPACITY_ERR_MSG,
        )),
        FinishReason::InternalError => {
            Some((StatusCode::BAD_GATEWAY, INTERNAL_ERR_TYPE, INTERNAL_ERR_MSG))
        }
        _ => None,
    }
}

/// Rejects prompts that exceed the server's total resident GPU KV cache capacity BEFORE scheduler
/// admission (returns HTTP 400 error text rather than letting the scheduler fail silently).
pub(crate) fn validate_kv_capacity(state: &ServeState, prompt_len: usize) -> Result<(), String> {
    let total_blocks = state.engine.stats().kv_blocks_total;
    if total_blocks == 0 {
        return Ok(());
    }
    let bs = state.engine.plan().block_size.max(1);
    let needed = prompt_len.div_ceil(bs);
    if needed > total_blocks {
        let cap_tokens = total_blocks.saturating_mul(bs);
        return Err(format!(
            "Prompt requires {needed} KV blocks ({prompt_len} tokens), which exceeds this server's total GPU KV cache capacity of {total_blocks} blocks ({cap_tokens} tokens)."
        ));
    }
    Ok(())
}

pub(crate) fn openai_finish_reason_error(
    reason: FinishReason,
    guard: ActiveRequestGuard,
    span: &ActiveRequestSpan,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Response {
    let (status, err_type, err_msg) = finish_reason_error_spec(reason).unwrap_or((
        StatusCode::SERVICE_UNAVAILABLE,
        KV_CAPACITY_ERR_TYPE,
        KV_CAPACITY_ERR_MSG,
    ));
    span.record_tokens(prompt_tokens, completion_tokens);
    guard
        .metrics()
        .record_tokens(prompt_tokens, completion_tokens);
    guard.finish_err();
    openai_error(status, err_type, err_msg)
}

/// Merges server-wide `--default-chat-template-kwargs` under per-request `chat_template_kwargs`
/// (request wins). Different templates give different reasoning keys priority.
/// Remove inherited alternatives together before applying the request's own controls.
pub(crate) fn merge_chat_template_kwargs(
    defaults: Option<&Map<String, Value>>,
    req_kwargs: Option<Map<String, Value>>,
    has_explicit_enable_thinking: bool,
    has_explicit_reasoning_effort: bool,
) -> Option<Map<String, Value>> {
    let Some(defs) = defaults.filter(|m| !m.is_empty()) else {
        return req_kwargs;
    };
    let mut merged = defs.clone();
    let controls = [
        "enable_thinking",
        "reasoning_effort",
        "thinking",
        "thinking_mode",
    ];
    if has_explicit_enable_thinking
        || has_explicit_reasoning_effort
        || req_kwargs.as_ref().is_some_and(|req| {
            controls
                .iter()
                .any(|key| req.get(*key).is_some_and(|v| !v.is_null()))
        })
    {
        for key in controls {
            merged.remove(key);
        }
    }
    if let Some(req) = req_kwargs {
        for (k, v) in req {
            merged.insert(k, v);
        }
    }
    (!merged.is_empty()).then_some(merged)
}

/// Resolves `(effective_enable_thinking, merged_extra_kwargs)` for endpoints without per-request
/// `chat_template_kwargs` (e.g. `/v1/responses`), applying server-wide defaults when omitted.
pub(crate) fn apply_default_kwargs_for_responses(
    defaults: Option<&Map<String, Value>>,
    explicit_et: Option<bool>,
    has_explicit_effort: bool,
) -> (Option<bool>, Option<Map<String, Value>>) {
    let extra =
        merge_chat_template_kwargs(defaults, None, explicit_et.is_some(), has_explicit_effort);
    let et = explicit_et.or_else(|| resolve_enable_thinking_from_kwargs(extra.as_ref()));
    (et, extra)
}

pub(crate) fn openai_error(
    status: StatusCode,
    err_type: &str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": status.as_u16()
            }
        })),
    )
        .into_response()
}

pub(crate) fn openai_stream_eof_error(
    guard: ActiveRequestGuard,
    span: &ActiveRequestSpan,
    prompt_len: usize,
    completion_tokens: usize,
) -> Response {
    span.record_tokens(prompt_len, completion_tokens);
    guard.metrics().record_tokens(prompt_len, completion_tokens);
    guard.finish_err();
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "stream_eof",
        "generation ended unexpectedly before completion",
    )
}

/// Prompt cache details included in OpenAI `usage.prompt_tokens_details`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

/// Per-request phase timings included in single-choice OpenAI `usage.timings` (#1944).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UsageTimings {
    pub queue_s: f64,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub inference_s: f64,
    pub ttft_s: f64,
}

impl UsageTimings {
    pub fn from_telemetry(t: &onecat_engine::RequestTelemetry) -> Option<Self> {
        let vals = [t.queue_s, t.prefill_s, t.decode_s, t.inference_s, t.ttft_s];
        vals.iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            .then_some(Self {
                queue_s: t.queue_s,
                prefill_s: t.prefill_s,
                decode_s: t.decode_s,
                inference_s: t.inference_s,
                ttft_s: t.ttft_s,
            })
    }
}

/// Per-request speculative decoding counters included in `metrics.speculative_decoding` (#1944).
///
/// The two `mean_*` fields are derived per-step averages of the raw counters
/// (rounded to four decimals) so dashboards can render "mean length" without
/// keeping their own step counter; `num_spec_steps` is guaranteed > 0 whenever
/// this object is emitted.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpeculativeDecodingMetrics {
    pub num_spec_steps: usize,
    pub num_draft_tokens: usize,
    pub num_accepted_draft_tokens: usize,
    /// Mean draft tokens generated per speculative step.
    pub mean_draft_length: f64,
    /// Mean draft tokens accepted per speculative step.
    pub mean_accept_length: f64,
}

/// Optional top-level `metrics` object on completed single-choice OpenAI responses (#1944).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative_decoding: Option<SpeculativeDecodingMetrics>,
}

impl ResponseMetrics {
    pub fn from_telemetry(t: &onecat_engine::RequestTelemetry) -> Option<Self> {
        (t.num_spec_steps > 0).then_some(Self {
            speculative_decoding: Some(SpeculativeDecodingMetrics {
                num_spec_steps: t.num_spec_steps,
                num_draft_tokens: t.num_draft_tokens,
                num_accepted_draft_tokens: t.num_accepted_draft_tokens,
                mean_draft_length: round4(t.num_draft_tokens as f64 / t.num_spec_steps as f64),
                mean_accept_length: round4(
                    t.num_accepted_draft_tokens as f64 / t.num_spec_steps as f64,
                ),
            }),
        })
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Prompt-affecting fields shared verbatim between `/v1/chat/completions` and `/tokenize`
/// so pre-flight token counts & IDs match actual generation prompts bit-for-bit.
pub(crate) struct ChatPromptInput {
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub response_format: Option<ResponseFormat>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub add_generation_prompt: bool,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

pub(crate) struct PreparedChatPrompt {
    pub tmpl_msgs: Vec<TemplateMessage>,
    pub rendered: RenderedPrompt,
    pub constraint: Option<StructuredConstraint>,
    pub tool_constraint: Option<StructuredConstraint>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub has_tools: bool,
    pub parse_tools: bool,
    pub parse_reasoning: bool,
    pub implicit_thinking: bool,
    pub request_bounds: vision_input::VisionPixelBounds,
}

pub(super) struct EncodedChatPrompt {
    pub prompt_tokens: Vec<i32>,
    pub vision_images: Vec<VisionImageInput>,
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    pub mrope_position_delta: i32,
}

pub(crate) fn prepare_chat_prompt(
    chat_renderer: &ChatTemplateRenderer,
    parser_family: ParserFamily,
    input: ChatPromptInput,
) -> Result<PreparedChatPrompt, String> {
    let constraint = match input.response_format.as_ref() {
        Some(fmt) => JsonSchemaCompiler::compile(fmt)?,
        None => None,
    };
    let tool_choice = parse_openai_tool_choice(input.tool_choice.as_ref())?;
    let parallel_tool_calls = input.parallel_tool_calls.unwrap_or(true);
    let tools_slice = input.tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let parse_tools = has_tools && tool_choice != ToolChoice::None;

    if input.messages.is_empty() {
        return Err("messages must not be empty".to_string());
    }
    let mut tmpl_msgs = ChatMessage::try_into_template_messages(input.messages)?;
    validate_tool_result_references(&tmpl_msgs)?;
    if let Some(ref c) = constraint {
        inject_constraint_instruction(&mut tmpl_msgs, &c.system_instruction());
    }
    // Only `tool_choice: "none"` mutates the system prompt (suppressing declarations + disabling
    // tool calls); `auto`/`required`/named/`parallel_tool_calls: false` are enforced strictly by
    // decode-time token masks so switching policies across turns preserves the shared KV prefix.
    if tool_choice == ToolChoice::None
        && let Some(inst) = tool_choice.system_instruction(has_tools, parallel_tool_calls)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &inst);
    }

    let enable_thinking = resolve_enable_thinking(
        input.enable_thinking,
        input.reasoning_effort.as_deref(),
        input.chat_template_kwargs.as_ref(),
    );
    let rendered = chat_renderer.render(
        &tmpl_msgs,
        &RenderOptions {
            add_generation_prompt: input.add_generation_prompt,
            enable_thinking,
            reasoning_effort: input.reasoning_effort.as_deref(),
            tools: tool_choice.template_tools(tools_slice),
            extra_kwargs: input.chat_template_kwargs.as_ref(),
        },
    )?;
    let ReasoningParse {
        parse_reasoning,
        implicit_thinking,
    } = resolve_reasoning_parse(enable_thinking, parser_family, &rendered);
    let constraint = constraint.map(|c| {
        if parse_reasoning && !implicit_thinking && c.kind.is_json() {
            c.with_optional_thinking(parser_family)
        } else {
            c
        }
    });
    let tool_constraint = compile_tool_grammar_with_response(
        tools_slice,
        &tool_choice,
        constraint.as_ref(),
        ToolGrammarOptions {
            family: parser_family,
            parallel_tool_calls,
            allow_optional_think: parse_reasoning && !implicit_thinking,
        },
    )?;

    Ok(PreparedChatPrompt {
        tmpl_msgs,
        rendered,
        constraint,
        tool_constraint,
        tools: input.tools,
        tool_choice,
        parallel_tool_calls,
        has_tools,
        parse_tools,
        parse_reasoning,
        implicit_thinking,
        request_bounds: vision_input::VisionPixelBounds {
            min_pixels: input.min_pixels,
            max_pixels: input.max_pixels,
        },
    })
}

pub(super) async fn encode_chat_prompt(
    state: &ServeState,
    span: &ActiveRequestSpan,
    tmpl_msgs: &[TemplateMessage],
    rendered: &RenderedPrompt,
    request_bounds: vision_input::VisionPixelBounds,
) -> Result<EncodedChatPrompt, String> {
    if vision_input::has_media(tmpl_msgs) {
        let t_media = Instant::now();
        let media_parts = vision_input::collect_message_media_ordered(
            tmpl_msgs,
            rendered.message_order.as_deref(),
        );
        let p = vision_input::prepare_media_prompt_async(
            state,
            &media_parts,
            &rendered.text,
            request_bounds,
        )
        .await
        .map_err(|e| e.to_string())?;
        span.record_vision_decode(t_media.elapsed());
        Ok(EncodedChatPrompt {
            prompt_tokens: p.prompt_tokens,
            vision_images: p.vision_images,
            mrope_positions: (!p.mrope_positions.is_empty()).then_some(p.mrope_positions),
            mrope_position_delta: p.mrope_position_delta,
        })
    } else {
        let t_tok = Instant::now();
        let prompt_tokens = vision_input::vision_expand::encode_rendered_text_safe(
            &state.engine,
            &rendered.text,
            true,
        )
        .map_err(|e| e.to_string())?;
        span.record_tokenize(t_tok.elapsed());
        Ok(EncodedChatPrompt {
            prompt_tokens,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
        })
    }
}

pub async fn tokenize_handler(
    State(state): State<ServeState>,
    ext_span: Option<Extension<ActiveRequestSpan>>,
    ApiJson(req): ApiJson<TokenizeRequest>,
) -> Response {
    let span = ext_span.map_or_else(ActiveRequestSpan::disabled, |Extension(s)| s);
    let guard = state.metrics.start_request(EndpointKind::Tokenize);
    let tokens = match (req.prompt, req.messages) {
        (Some(p), None) => {
            let t_tok = Instant::now();
            match state.engine.encode(&p) {
                Ok(t) => {
                    span.record_tokenize(t_tok.elapsed());
                    t
                }
                Err(e) => return bad_request(guard, e.to_string()),
            }
        }
        (None, Some(msgs)) => {
            let (enable_thinking, _thinking_budget) =
                crate::sampling_defaults::resolve_openai_thinking_controls(
                    req.enable_thinking,
                    req.thinking_token_budget,
                    req.thinking.as_ref(),
                );
            let prepared = match prepare_chat_prompt(
                &state.chat_renderer,
                state.parser_family,
                ChatPromptInput {
                    messages: msgs,
                    tools: req.tools,
                    tool_choice: req.tool_choice,
                    parallel_tool_calls: req.parallel_tool_calls,
                    response_format: req.response_format,
                    enable_thinking,
                    reasoning_effort: req.reasoning_effort.clone(),
                    chat_template_kwargs: merge_chat_template_kwargs(
                        state.ops.config.default_chat_template_kwargs.as_ref(),
                        req.chat_template_kwargs,
                        enable_thinking.is_some(),
                        req.reasoning_effort.is_some(),
                    ),
                    add_generation_prompt: req.add_generation_prompt.unwrap_or(true),
                    min_pixels: req.min_pixels,
                    max_pixels: req.max_pixels,
                },
            ) {
                Ok(p) => p,
                Err(err) => return bad_request(guard, err),
            };
            match encode_chat_prompt(
                &state,
                &span,
                &prepared.tmpl_msgs,
                &prepared.rendered,
                prepared.request_bounds,
            )
            .await
            {
                Ok(e) => e.prompt_tokens,
                Err(err) => return bad_request(guard, err),
            }
        }
        _ => return bad_request(guard, "provide exactly one of `prompt` or `messages`"),
    };
    span.record_tokens(tokens.len(), 0);

    let token_strs = req.return_token_strs.unwrap_or(false).then(|| {
        tokens
            .iter()
            .map(|&id| state.engine.decode_raw(&[id]).unwrap_or_default())
            .collect()
    });

    let resp = TokenizeResponse {
        count: tokens.len(),
        max_model_len: state.engine.plan().max_context,
        tokens,
        token_strs,
    };
    guard.finish_ok();
    Json(resp).into_response()
}

pub(crate) fn resolve_enable_thinking_from_kwargs(
    kwargs: Option<&Map<String, Value>>,
) -> Option<bool> {
    let m = kwargs?;
    if let Some(mode) = m.get("thinking_mode").and_then(Value::as_str) {
        let trimmed = mode.trim();
        if !trimmed.is_empty() {
            return Some(!trimmed.eq_ignore_ascii_case("chat"));
        }
    }
    if let Some(b) = m.get("thinking").and_then(Value::as_bool) {
        return Some(b);
    }
    if let Some(b) = m.get("enable_thinking").and_then(Value::as_bool) {
        return Some(b);
    }
    if let Some(eff) = m.get("reasoning_effort").and_then(Value::as_str) {
        let trimmed = eff.trim();
        if !trimmed.is_empty() {
            return Some(!crate::chat_template::turns_thinking_off(trimmed));
        }
    }
    None
}

fn resolve_enable_thinking(
    explicit: Option<bool>,
    reasoning_effort: Option<&str>,
    kwargs: Option<&Map<String, Value>>,
) -> Option<bool> {
    if let Some(b) = explicit {
        return Some(b);
    }
    if let Some(eff) = reasoning_effort {
        return Some(!crate::chat_template::turns_thinking_off(eff));
    }
    resolve_enable_thinking_from_kwargs(kwargs)
}

/// How a request's output carries reasoning, shared by the chat, Anthropic and Responses paths.
pub(crate) struct ReasoningParse {
    /// Split reasoning from the answer.
    pub parse_reasoning: bool,
    /// The prompt already opened the reasoning block, so the output starts inside it.
    pub implicit_thinking: bool,
}

/// A template that always opens `<think>` in the generation prompt, whatever `enable_thinking`
/// says, makes the model reason anyway, so its output is split even with thinking turned off;
/// otherwise the thinking text and `</think>` would land in the answer. Only a plain `<think>`
/// tail counts here: the other tails `detect_implicit_thinking` knows (`[THINK]`,
/// `<|content_thinking|>`, `<|channel>thought`) belong to the families that always split.
pub(crate) fn resolve_reasoning_parse(
    enable_thinking: Option<bool>,
    family: ParserFamily,
    rendered: &RenderedPrompt,
) -> ReasoningParse {
    let opened_by_prompt = rendered.text.trim_end().ends_with("<think>");
    let requested = enable_thinking != Some(false);
    ReasoningParse {
        parse_reasoning: requested
            || opened_by_prompt
            || matches!(
                family,
                ParserFamily::Gemma4
                    | ParserFamily::Inkling2
                    | ParserFamily::Mistral5
                    | ParserFamily::MuseGlimmer
            ),
        implicit_thinking: opened_by_prompt || (requested && rendered.implicit_thinking),
    }
}

#[cfg(test)]
mod speculative_metrics_tests {
    use super::*;

    fn telemetry(steps: usize, drafted: usize, accepted: usize) -> onecat_engine::RequestTelemetry {
        onecat_engine::RequestTelemetry {
            queue_s: 0.0,
            prefill_s: 0.1,
            decode_s: 0.2,
            inference_s: 0.3,
            ttft_s: 0.1,
            num_spec_steps: steps,
            num_draft_tokens: drafted,
            num_accepted_draft_tokens: accepted,
        }
    }

    #[test]
    fn speculative_metrics_report_mean_lengths() {
        let m = ResponseMetrics::from_telemetry(&telemetry(4, 12, 7)).unwrap();
        let spec = m.speculative_decoding.unwrap();
        assert_eq!(spec.num_spec_steps, 4);
        assert_eq!(spec.mean_draft_length, 3.0);
        assert_eq!(spec.mean_accept_length, 1.75);
    }

    #[test]
    fn speculative_metrics_absent_without_spec_steps() {
        assert!(ResponseMetrics::from_telemetry(&telemetry(0, 0, 0)).is_none());
    }

    #[test]
    fn speculative_means_round_to_four_decimals() {
        let m = ResponseMetrics::from_telemetry(&telemetry(3, 10, 4)).unwrap();
        let spec = m.speculative_decoding.unwrap();
        assert_eq!(spec.mean_draft_length, 3.3333);
        assert_eq!(spec.mean_accept_length, 1.3333);
    }
}

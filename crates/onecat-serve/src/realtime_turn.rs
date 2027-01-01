// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — Live Omni session turn management, multimodal prompt assembly & streaming decode (0 unsafe).

use std::collections::HashMap;
use std::time::Instant;

use axum::extract::ws::{Message, WebSocket};
use base64::Engine as _;
use futures::SinkExt;
use onecat_engine::{FinishReason, GenerationHandle, TokenOutput};
use serde_json::{Value, json};
use tracing::warn;
use uuid::Uuid;

use crate::ServeState;
use crate::chat_template::{
    RenderOptions, TemplateFunctionCall, TemplateMessage, TemplateToolCall, VIDEO_PLACEHOLDER,
    VISION_PLACEHOLDER,
};
use crate::grammar::{ToolGrammarOptions, compile_tool_grammar, parse_openai_tool_choice};
use crate::parsers::{OutputStreamParser, ParsedEvent, ToolParamSchemaIndex};
use crate::realtime_audio::{extract_speakable_clause, synthesize_pcm24k_via_bridge};
use crate::realtime_types::{
    DEFAULT_MAX_HISTORY_TURNS, RealtimeSessionConfig, ResponseUsageStats, ev_audio_delta,
    ev_audio_done, ev_audio_transcript_delta, ev_error, ev_fn_args_delta, ev_fn_args_done,
    ev_response_created, ev_response_done, ev_text_delta_compat, normalize_realtime_tools,
    parse_max_tokens_value,
};
use crate::realtime_video::{AudioStreamBuffer, VideoStreamBuffer};
use crate::sampling_defaults::{SamplingInput, build_sampling_params_with_defaults};
use crate::status::resolve_context_budget;
use crate::vision_input::{
    AUDIO_PLACEHOLDER, DecodedMedia, VisionPixelBounds, expand_decoded_media_async,
};

pub(super) async fn send_json(
    tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    val: &Value,
) -> bool {
    match serde_json::to_string(val) {
        Ok(text) => tx.send(Message::Text(text)).await.is_ok(),
        Err(_) => false,
    }
}

/// One committed conversation turn stored in a live realtime session.
#[derive(Debug, Clone)]
pub(super) struct SessionTurn {
    pub(super) item_id: String,
    pub(super) role: String,
    pub(super) text: String,
    pub(super) tool_call_id: Option<String>,
    pub(super) tool_calls: Option<Vec<TemplateToolCall>>,
    pub(super) media: Vec<(u64, DecodedMedia)>,
    pub(super) audio_tokens: usize,
}

/// Active streaming generation running concurrently with WebSocket ingestion.
pub(super) struct ActiveRealtimeTurn {
    pub(super) response_id: String,
    pub(super) item_id: String,
    pub(super) _inflight_guard: crate::ops_middleware::InflightGuard,
    pub(super) handle: GenerationHandle,
    pub(super) parser: OutputStreamParser,
    pub(super) emit_audio_transcript: bool,
    pub(super) use_legacy_text_delta: bool,
    pub(super) voice: Option<String>,
    pub(super) input_audio_tokens: usize,
    pub(super) input_image_tokens: usize,
    pub(super) output_audio_tokens: usize,
    pub(super) tts_clause_buf: String,
    pub(super) audio_emitted: bool,
    pub(super) prompt_tokens: usize,
    pub(super) cached_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) t_start: Instant,
    pub(super) ttft_ms: Option<f64>,
    pub(super) accumulated_text: String,
    pub(super) tool_builders: HashMap<usize, (String, String, String)>,
    pub(super) completed_tools: Vec<TemplateToolCall>,
}

/// Mutable per-connection live Omni session state.
pub(super) struct LiveSession {
    pub(super) session_id: String,
    pub(super) cfg: RealtimeSessionConfig,
    pub(super) history: Vec<SessionTurn>,
    pub(super) video_buf: VideoStreamBuffer,
    pub(super) audio_buf: AudioStreamBuffer,
    pub(super) active: Option<ActiveRealtimeTurn>,
    pub(super) deferred_response: Option<Option<Value>>,
    pub(super) frame_seq_ts: u64,
    pub(super) sent_history_len: usize,
    pub(super) screen_frame_counter: u64,
    pub(super) last_vision_warm: Option<Instant>,
}

impl LiveSession {
    pub(super) fn new(model: String) -> Self {
        Self {
            session_id: format!("sess_{}", Uuid::new_v4().simple()),
            cfg: RealtimeSessionConfig::new(model),
            history: Vec::new(),
            video_buf: VideoStreamBuffer::new(),
            audio_buf: AudioStreamBuffer::new(),
            active: None,
            deferred_response: None,
            frame_seq_ts: 0,
            sent_history_len: 0,
            screen_frame_counter: 0,
            last_vision_warm: None,
        }
    }

    pub(super) fn push_turn(&mut self, turn: SessionTurn) {
        self.history.push(turn);
        self.compact_history_prefix_safe();
    }

    /// Pure Append-Only history management preserving 95%-99.8% RadixCache + GDN prefix hit rate:
    /// never mutates or strips earlier visual turns mid-session; only performs a single checkpoint
    /// trim once total turns exceed `DEFAULT_MAX_HISTORY_TURNS` (256).
    fn compact_history_prefix_safe(&mut self) {
        if self.history.len() > DEFAULT_MAX_HISTORY_TURNS {
            let keep = 64usize;
            let drop_n = self.history.len().saturating_sub(keep);
            self.history.drain(..drop_n);
            self.sent_history_len = self.sent_history_len.saturating_sub(drop_n);
        }
        // Only trim raw Ultravox audio-embed tensors (never used when GPU Whisper transcribes to text).
        let max_audio_turns = 2usize;
        let mut audio_seen = 0usize;
        for turn in self.history.iter_mut().rev() {
            let has_audio = turn.media.iter().any(|(_, m)| {
                matches!(m, DecodedMedia::Audio(_) | DecodedMedia::AudioEmbed { .. })
            });
            if has_audio {
                audio_seen += 1;
                if audio_seen > max_audio_turns {
                    turn.media.retain(|(_, m)| {
                        !matches!(m, DecodedMedia::Audio(_) | DecodedMedia::AudioEmbed { .. })
                    });
                    if turn.media.is_empty() && turn.text.is_empty() {
                        turn.text = "[earlier audio omitted]".to_string();
                    }
                }
            }
        }
    }

    /// Materializes `TemplateMessage` turns + aligned `DecodedMedia` items for prompt rendering.
    fn build_prompt_messages(
        &mut self,
        extra_instructions: Option<&str>,
    ) -> (Vec<TemplateMessage>, Vec<DecodedMedia>) {
        // Attach any buffered video frames to the latest pending user turn (or create a fresh
        // visual-observation user turn so standalone video-stream queries work without audio!).
        let bounds = VisionPixelBounds {
            min_pixels: self.cfg.video.min_pixels,
            max_pixels: self.cfg.video.max_pixels,
        };
        let (pending_frames, frame_note) = self.video_buf.drain_frames_with_note(bounds);
        if !pending_frames.is_empty() {
            self.screen_frame_counter = self.screen_frame_counter.saturating_add(1);
            let screen_tag = match frame_note.as_deref() {
                Some(note) => format!("[Screen #{} | {note}]", self.screen_frame_counter),
                None => format!("[Screen #{}]", self.screen_frame_counter),
            };
            let can_attach_last = self.history.len() > self.sent_history_len;
            let attached = can_attach_last
                .then(|| self.history.last_mut())
                .flatten()
                .filter(|t| {
                    t.role == "user"
                        && t.media.iter().all(|(_, m)| {
                            matches!(m, DecodedMedia::Audio(_) | DecodedMedia::AudioEmbed { .. })
                        })
                });
            if let Some(last_user) = attached {
                let mut combined = pending_frames;
                combined.append(&mut last_user.media);
                last_user.media = combined;
                if last_user.text.is_empty() {
                    last_user.text = screen_tag;
                } else {
                    last_user.text = format!(
                        "{screen_tag}
{}",
                        last_user.text
                    );
                }
            } else {
                let suffix = if self.history.last().is_some_and(|t| t.role == "tool") {
                    "Current screen after tool execution."
                } else {
                    "Observe the latest screen and respond."
                };
                self.push_turn(SessionTurn {
                    item_id: format!("item_{}", Uuid::new_v4().simple()),
                    role: "user".to_string(),
                    text: format!(
                        "{screen_tag}
{suffix}"
                    ),
                    tool_call_id: None,
                    tool_calls: None,
                    media: pending_frames,
                    audio_tokens: 0,
                });
            }
        }
        self.sent_history_len = self.history.len();

        let mut msgs = Vec::with_capacity(self.history.len() + 1);
        let mut media_out = Vec::new();
        let sys_text = match (self.cfg.instructions.as_deref(), extra_instructions) {
            (Some(base), Some(ext)) if !ext.is_empty() => Some(format!("{base}\n{ext}")),
            (Some(base), _) if !base.is_empty() => Some(base.to_string()),
            (_, Some(ext)) if !ext.is_empty() => Some(ext.to_string()),
            _ => None,
        };
        if let Some(sys) = sys_text {
            msgs.push(TemplateMessage::simple("system", sys));
        }

        for turn in &self.history {
            let mut content = String::new();
            if !turn.media.is_empty() {
                let visual_ts: Vec<u64> = turn
                    .media
                    .iter()
                    .filter_map(|(ts, m)| match m {
                        DecodedMedia::Image { .. }
                        | DecodedMedia::Prepared(_)
                        | DecodedMedia::Video { .. } => Some(*ts),
                        DecodedMedia::Audio(_) | DecodedMedia::AudioEmbed { .. } => None,
                    })
                    .collect();
                let multi_visual = visual_ts.len() > 1;
                let t0 = visual_ts.first().copied().unwrap_or(0);
                let has_ms = visual_ts
                    .last()
                    .is_some_and(|ts| ts.saturating_sub(t0) >= 50);
                let mut vis_idx = 0usize;
                for (ts, m) in &turn.media {
                    match m {
                        DecodedMedia::Image { .. } | DecodedMedia::Prepared(_) => {
                            if multi_visual {
                                let secs = if has_ms {
                                    (ts.saturating_sub(t0) as f64) / 1000.0
                                } else {
                                    vis_idx as f64
                                };
                                content.push_str(&format!("<{secs:.1} seconds>"));
                            }
                            vis_idx += 1;
                            content.push_str(VISION_PLACEHOLDER);
                        }
                        DecodedMedia::Video { .. } => {
                            if multi_visual {
                                let secs = if has_ms {
                                    (ts.saturating_sub(t0) as f64) / 1000.0
                                } else {
                                    vis_idx as f64
                                };
                                content.push_str(&format!("<{secs:.1} seconds>"));
                            }
                            vis_idx += 1;
                            content.push_str(VIDEO_PLACEHOLDER);
                        }
                        DecodedMedia::Audio(_) | DecodedMedia::AudioEmbed { .. } => {
                            content.push_str(AUDIO_PLACEHOLDER);
                        }
                    }
                    media_out.push(m.clone());
                }
            }
            content.push_str(&turn.text);
            msgs.push(TemplateMessage {
                role: turn.role.clone(),
                content,
                name: None,
                tool_call_id: turn.tool_call_id.clone(),
                tool_calls: turn.tool_calls.clone(),
                reasoning_content: None,
                images: Vec::new(),
                media: Vec::new(),
                response_items: Vec::new(),
            });
        }
        if msgs.iter().all(|m| m.role == "system") {
            msgs.push(TemplateMessage::simple("user", "Ready."));
        }
        (msgs, media_out)
    }
}

pub(super) async fn start_realtime_response(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    override_cfg: Option<&Value>,
) -> bool {
    if session.active.is_some() && !crate::realtime::cancel_active_turn(state, session, ws_tx).await
    {
        return false;
    }
    let inflight_guard = match crate::realtime_types::admit_realtime_turn(&state.ops) {
        Ok(g) => g,
        Err((code, msg)) => return send_json(ws_tx, &ev_error(code, msg)).await,
    };

    let extra_inst = override_cfg
        .and_then(|v| v.get("instructions"))
        .and_then(Value::as_str);
    let enable_thinking = override_cfg
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool)
        .unwrap_or(session.cfg.enable_thinking);
    let temperature = override_cfg
        .and_then(|v| v.get("temperature"))
        .and_then(Value::as_f64)
        .map(|t| t as f32)
        .or(session.cfg.temperature);
    let requested_max = override_cfg
        .and_then(|v| {
            v.get("max_output_tokens")
                .or_else(|| v.get("max_response_output_tokens"))
        })
        .and_then(parse_max_tokens_value)
        .unwrap_or(session.cfg.max_response_output_tokens);
    let tools = override_cfg
        .and_then(|v| v.get("tools"))
        .and_then(Value::as_array)
        .map(|arr| normalize_realtime_tools(arr))
        .unwrap_or_else(|| session.cfg.tools.clone());
    let tools_slice = (!tools.is_empty()).then_some(tools.as_slice());
    let tool_choice = match parse_openai_tool_choice(
        override_cfg
            .and_then(|v| v.get("tool_choice"))
            .or(session.cfg.tool_choice.as_ref()),
    ) {
        Ok(tc) => tc,
        Err(e) => return send_json(ws_tx, &ev_error("invalid_tool_choice", e)).await,
    };
    let has_tools = tools_slice.is_some();
    let parse_tools = has_tools && tool_choice != crate::grammar::ToolChoice::None;
    let parse_reasoning = enable_thinking;

    let (tmpl_msgs, decoded_media) = session.build_prompt_messages(extra_inst);
    let rendered = match state.chat_renderer.render(
        &tmpl_msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(enable_thinking),
            reasoning_effort: session.cfg.reasoning_effort.as_deref(),
            tools: tool_choice.template_tools(tools_slice),
            extra_kwargs: None,
        },
    ) {
        Ok(r) => r,
        Err(e) => return send_json(ws_tx, &ev_error("render_failed", e)).await,
    };
    let implicit_thinking = enable_thinking
        && (rendered.implicit_thinking || rendered.text.trim_end().ends_with("<think>"));

    let request_bounds = VisionPixelBounds {
        min_pixels: session.cfg.video.min_pixels,
        max_pixels: session.cfg.video.max_pixels,
    };
    let (
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta,
        expanded_audio_tokens,
    ) = if !decoded_media.is_empty() {
        match expand_decoded_media_async(state, decoded_media, &rendered.text, request_bounds).await
        {
            Ok(p) => (
                p.prompt_tokens,
                p.vision_images,
                Some(p.mrope_positions),
                p.mrope_position_delta,
                p.audio_tokens,
            ),
            Err(e) => {
                return send_json(ws_tx, &ev_error("media_encode_failed", e.to_string())).await;
            }
        }
    } else {
        match state.engine.encode(&rendered.text) {
            Ok(t) => (t, Vec::new(), None, 0, 0),
            Err(e) => {
                return send_json(ws_tx, &ev_error("tokenize_failed", e.to_string())).await;
            }
        }
    };

    let prompt_len = prompt_tokens.len();
    let max_tokens = match resolve_context_budget(
        prompt_len,
        Some(requested_max),
        state.engine.plan().max_context,
        state.ops.config.default_max_tokens,
    ) {
        Ok(n) => n,
        Err(e) => return send_json(ws_tx, &ev_error("context_length_exceeded", e.message())).await,
    };
    let tool_constraint = match compile_tool_grammar(
        tools_slice,
        &tool_choice,
        ToolGrammarOptions {
            family: state.parser_family,
            parallel_tool_calls: session.cfg.parallel_tool_calls,
            allow_optional_think: parse_reasoning && !implicit_thinking,
        },
    ) {
        Ok(c) => c,
        Err(e) => return send_json(ws_tx, &ev_error("tool_grammar_error", e)).await,
    };
    let token_mask = match state.prepare_request_token_mask(
        tool_constraint.as_ref(),
        has_tools,
        &tool_choice,
        session.cfg.parallel_tool_calls,
        implicit_thinking,
    ) {
        Ok(m) => m,
        Err(e) => return send_json(ws_tx, &ev_error("token_mask_error", e)).await,
    };
    let sampling = build_sampling_params_with_defaults(
        &state.default_sampling,
        SamplingInput {
            temperature,
            top_p: None,
            top_k: None,
            max_tokens,
            stop_strings: Vec::new(),
            seed: None,
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            min_p: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            n: Some(1),
            session_id: crate::sampling_defaults::hash_session_key(Some(&session.session_id)),
        },
    );
    let input_image_tokens: usize = vision_images
        .iter()
        .filter(|v| v.precomputed_embeds_fp16.is_none())
        .map(|v| v.num_vision_tokens)
        .sum();
    let mut handles = state.engine.submit_choices_with_lora(
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta,
        None,
        vec![(sampling, token_mask)],
    );
    let Some(handle) = handles.pop() else {
        return send_json(ws_tx, &ev_error("engine_error", "failed to submit request")).await;
    };

    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let item_id = format!("item_{}", Uuid::new_v4().simple());
    let tool_schemas = parse_tools
        .then(|| ToolParamSchemaIndex::from_raw_tools(tools_slice))
        .flatten();
    let parser = OutputStreamParser::with_tool_schemas(
        state.parser_family,
        implicit_thinking,
        parse_reasoning,
        parse_tools,
        tool_schemas,
    );
    let emit_audio_transcript = session
        .cfg
        .modalities
        .iter()
        .any(|m| m.eq_ignore_ascii_case("audio"));

    if !send_json(ws_tx, &ev_response_created(&response_id)).await {
        handle.cancel();
        return false;
    }
    let input_audio_tokens = session
        .history
        .last()
        .filter(|t| t.role == "user")
        .map_or(0, |t| t.audio_tokens);
    let input_audio_tokens = input_audio_tokens.max(expanded_audio_tokens);
    session.active = Some(ActiveRealtimeTurn {
        response_id,
        item_id,
        _inflight_guard: inflight_guard,
        handle,
        parser,
        emit_audio_transcript,
        use_legacy_text_delta: session.cfg.use_legacy_text_delta,
        voice: session.cfg.voice.clone(),
        input_audio_tokens,
        input_image_tokens,
        output_audio_tokens: 0,
        tts_clause_buf: String::new(),
        audio_emitted: false,
        prompt_tokens: prompt_len,
        cached_tokens: 0,
        completion_tokens: 0,
        t_start: Instant::now(),
        ttft_ms: None,
        accumulated_text: String::new(),
        tool_builders: HashMap::new(),
        completed_tools: Vec::new(),
    });
    true
}

async fn stream_tts_clauses(
    state: &ServeState,
    active: &mut ActiveRealtimeTurn,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    flush: bool,
) -> bool {
    if !active.emit_audio_transcript {
        return true;
    }
    let Some(tts_url) = state.ops.config.audio_bridge.tts_url.as_deref() else {
        return true;
    };
    while let Some(clause) = extract_speakable_clause(&mut active.tts_clause_buf, flush) {
        match synthesize_pcm24k_via_bridge(
            &state.http_client,
            tts_url,
            &clause,
            active.voice.as_deref(),
        )
        .await
        {
            Ok(pcm) if !pcm.is_empty() => {
                active.audio_emitted = true;
                // 24 kHz mono s16le -> 48,000 B/s; ~12.5 audio tokens/s
                let audio_toks = ((pcm.len() as f64) / 48_000.0 * 12.5).ceil() as usize;
                active.output_audio_tokens =
                    active.output_audio_tokens.saturating_add(audio_toks.max(1));
                for chunk in pcm.chunks(16_384) {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(chunk);
                    if !send_json(
                        ws_tx,
                        &ev_audio_delta(&active.response_id, &active.item_id, &b64),
                    )
                    .await
                    {
                        return false;
                    }
                }
            }
            Ok(_) => {}
            Err(e) => {
                warn!(response_id = %active.response_id, error = %e, "TTS sidecar synthesis failed");
            }
        }
    }
    if flush && active.audio_emitted {
        return send_json(ws_tx, &ev_audio_done(&active.response_id, &active.item_id)).await;
    }
    true
}

async fn emit_parsed_events(
    state: &ServeState,
    active: &mut ActiveRealtimeTurn,
    events: Vec<ParsedEvent>,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
) -> bool {
    for ev in events {
        match ev {
            ParsedEvent::Content(delta) if !delta.is_empty() => {
                active.accumulated_text.push_str(&delta);
                if !send_json(
                    ws_tx,
                    &ev_text_delta_compat(
                        &active.response_id,
                        &active.item_id,
                        &delta,
                        active.use_legacy_text_delta,
                    ),
                )
                .await
                {
                    return false;
                }
                if active.emit_audio_transcript {
                    if !send_json(
                        ws_tx,
                        &ev_audio_transcript_delta(&active.response_id, &active.item_id, &delta),
                    )
                    .await
                    {
                        return false;
                    }
                    active.tts_clause_buf.push_str(&delta);
                    if !stream_tts_clauses(state, active, ws_tx, false).await {
                        return false;
                    }
                }
            }
            ParsedEvent::ToolStart { index, id, name } => {
                active
                    .tool_builders
                    .insert(index, (id, name, String::new()));
            }
            ParsedEvent::ToolArgsDelta { index, delta } => {
                if let Some((call_id, name, buf)) = active.tool_builders.get_mut(&index) {
                    buf.push_str(&delta);
                    if !send_json(
                        ws_tx,
                        &ev_fn_args_delta(
                            &active.response_id,
                            &active.item_id,
                            call_id,
                            name,
                            &delta,
                        ),
                    )
                    .await
                    {
                        return false;
                    }
                }
            }
            ParsedEvent::ToolComplete { index } => {
                if let Some((call_id, name, args)) = active.tool_builders.remove(&index) {
                    if !send_json(
                        ws_tx,
                        &ev_fn_args_done(
                            &active.response_id,
                            &active.item_id,
                            &call_id,
                            &name,
                            &args,
                        ),
                    )
                    .await
                    {
                        return false;
                    }
                    let parsed_args =
                        serde_json::from_str::<Value>(&args).unwrap_or_else(|_| json!(args));
                    active.completed_tools.push(TemplateToolCall {
                        id: call_id,
                        kind: "function".to_string(),
                        function: TemplateFunctionCall {
                            name,
                            arguments: parsed_args,
                        },
                    });
                }
            }
            ParsedEvent::Reasoning(_) | ParsedEvent::Content(_) => {}
        }
    }
    true
}

pub(super) async fn handle_engine_token(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    tok: Option<TokenOutput>,
) -> bool {
    let Some(mut active) = session.active.take() else {
        return true;
    };
    let Some(tok) = tok else {
        warn!(session_id = %session.session_id, "engine stream closed unexpectedly");
        let elapsed_ms = active.t_start.elapsed().as_secs_f64() * 1000.0;
        return send_json(
            ws_tx,
            &ev_response_done(
                &active.response_id,
                "failed",
                Vec::new(),
                ResponseUsageStats {
                    input_tokens: active.prompt_tokens,
                    output_tokens: active.completion_tokens,
                    cached_tokens: active.cached_tokens,
                    input_audio_tokens: active.input_audio_tokens,
                    input_image_tokens: active.input_image_tokens,
                    output_audio_tokens: active.output_audio_tokens,
                    ttft_ms: active.ttft_ms,
                    elapsed_ms,
                },
            ),
        )
        .await;
    };

    if active.ttft_ms.is_none() {
        active.ttft_ms = Some(active.t_start.elapsed().as_secs_f64() * 1000.0);
    }
    active.cached_tokens = tok.cached_tokens;
    active.completion_tokens = tok.completion_tokens;

    if !tok.text_delta.is_empty() {
        let events = active.parser.push(&tok.text_delta);
        if !emit_parsed_events(state, &mut active, events, ws_tx).await {
            active.handle.cancel();
            return false;
        }
    }

    if let Some(finish) = tok.finish_reason {
        let tail = active.parser.finish();
        if !emit_parsed_events(state, &mut active, tail, ws_tx).await {
            return false;
        }
        if matches!(finish, FinishReason::Stop | FinishReason::Length)
            && !stream_tts_clauses(state, &mut active, ws_tx, true).await
        {
            return false;
        }
        state
            .metrics
            .record_tokens(active.prompt_tokens, active.completion_tokens);
        let status = match finish {
            FinishReason::Stop => "completed",
            FinishReason::Length => "incomplete",
            FinishReason::Cancelled => "cancelled",
            FinishReason::CapacityExceeded | FinishReason::InternalError => "failed",
        };
        let mut output = Vec::new();
        if !active.accumulated_text.is_empty() {
            output.push(json!({
                "id": active.item_id,
                "type": "message",
                "role": "assistant",
                "status": status,
                "content": [{"type": "text", "text": active.accumulated_text}],
            }));
        }
        for tc in &active.completed_tools {
            let args_str = serde_json::to_string(&tc.function.arguments).unwrap_or_default();
            output.push(json!({
                "id": tc.id,
                "type": "function_call",
                "call_id": tc.id,
                "name": tc.function.name,
                "arguments": args_str,
                "status": "completed",
            }));
        }
        if matches!(finish, FinishReason::Stop | FinishReason::Length) {
            let tool_calls = (!active.completed_tools.is_empty()).then_some(active.completed_tools);
            session.push_turn(SessionTurn {
                item_id: active.item_id,
                role: "assistant".to_string(),
                text: active.accumulated_text,
                tool_call_id: None,
                tool_calls,
                media: Vec::new(),
                audio_tokens: 0,
            });
        }
        let elapsed_ms = active.t_start.elapsed().as_secs_f64() * 1000.0;
        return send_json(
            ws_tx,
            &ev_response_done(
                &active.response_id,
                status,
                output,
                ResponseUsageStats {
                    input_tokens: active.prompt_tokens,
                    output_tokens: active.completion_tokens,
                    cached_tokens: active.cached_tokens,
                    input_audio_tokens: active.input_audio_tokens,
                    input_image_tokens: active.input_image_tokens,
                    output_audio_tokens: active.output_audio_tokens,
                    ttft_ms: active.ttft_ms,
                    elapsed_ms,
                },
            ),
        )
        .await;
    }

    session.active = Some(active);
    true
}

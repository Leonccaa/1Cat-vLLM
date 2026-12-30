// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — Full-duplex WebSocket Omni Video-Stream & Realtime API (/v1/realtime, /api-ws/v1/realtime) (0 unsafe).

use std::time::{Duration, Instant};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::response::Response;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tracing::{debug, info};
use uuid::Uuid;

use crate::ServeState;
use crate::realtime_audio::{ResolvedAudioTranscript, resolve_committed_audio_transcript};
use crate::realtime_turn::{
    LiveSession, SessionTurn, handle_engine_token, send_json, start_realtime_response,
};
use crate::realtime_types::{
    RealtimeMetrics, RealtimeQuery, ResponseUsageStats, ev_error, ev_response_done,
    ev_session_created, ev_session_updated, infer_audio_sample_rate,
};
use crate::realtime_video::{
    FrameIngestOutcome, VadTransition, decode_and_presize_realtime_frame, ev_frame_outcome,
};
use crate::vision_input::{DecodedMedia, VisionPixelBounds, run_bounded_blocking};

pub use crate::realtime_audio::realtime_sessions_handler;

const VISION_WARM_MIN_INTERVAL: Duration = Duration::from_millis(1200);
const MIN_BARGE_IN_VOICED_MS: u64 = 280;

/// `GET /v1/realtime` and `GET /api-ws/v1/realtime` — Full-duplex WebSocket upgrade handler.
pub async fn realtime_ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<ServeState>,
    Query(query): Query<RealtimeQuery>,
) -> Response {
    let model = query.model.unwrap_or_else(|| state.served_name.clone());
    ws.max_message_size(32 * 1024 * 1024)
        .max_frame_size(16 * 1024 * 1024)
        .on_upgrade(move |socket| handle_realtime_socket(socket, state, model))
}

async fn handle_realtime_socket(socket: WebSocket, state: ServeState, model: String) {
    let _session_guard = RealtimeMetrics::start_session(&state.metrics);
    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut session = LiveSession::new(model);

    info!(
        session_id = %session.session_id,
        model = %session.cfg.model,
        "realtime omni websocket session opened"
    );
    if !send_json(
        &mut ws_tx,
        &ev_session_created(&session.session_id, &session.cfg),
    )
    .await
    {
        return;
    }

    loop {
        if let Some(active) = session.active.as_mut() {
            tokio::select! {
                biased;
                ws_msg = ws_rx.next() => {
                    match ws_msg {
                        Some(Ok(msg)) => {
                            if !handle_ws_frame(&state, &mut session, &mut ws_tx, msg).await {
                                break;
                            }
                        }
                        Some(Err(e)) => {
                            debug!(session_id = %session.session_id, error = %e, "ws recv error");
                            break;
                        }
                        None => break,
                    }
                }
                tok = active.handle.next_token() => {
                    if !handle_engine_token(&state, &mut session, &mut ws_tx, tok).await {
                        break;
                    }
                }
            }
        } else {
            match ws_rx.next().await {
                Some(Ok(msg)) => {
                    if !handle_ws_frame(&state, &mut session, &mut ws_tx, msg).await {
                        break;
                    }
                }
                Some(Err(e)) => {
                    debug!(session_id = %session.session_id, error = %e, "ws recv error");
                    break;
                }
                None => break,
            }
        }
    }

    if let Some(active) = session.active.take() {
        active.handle.cancel();
    }
    info!(
        session_id = %session.session_id,
        frames_accepted = session.video_buf.total_accepted,
        frames_deduped = session.video_buf.total_deduped,
        "realtime omni websocket session closed"
    );
}

async fn handle_ws_frame(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    msg: Message,
) -> bool {
    match msg {
        Message::Text(txt) => handle_client_json(state, session, ws_tx, &txt).await,
        Message::Binary(bin) => {
            if let Ok(txt) = String::from_utf8(bin) {
                handle_client_json(state, session, ws_tx, &txt).await
            } else {
                send_json(
                    ws_tx,
                    &ev_error("invalid_frame", "binary frame must be UTF-8 JSON event"),
                )
                .await
            }
        }
        Message::Ping(payload) => ws_tx.send(Message::Pong(payload)).await.is_ok(),
        Message::Pong(_) => true,
        Message::Close(_) => false,
    }
}

pub(crate) async fn cancel_active_turn(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
) -> bool {
    let Some(active) = session.active.take() else {
        return true;
    };
    active.handle.cancel();
    state.metrics.realtime.record_barge_in();
    let elapsed_ms = active.t_start.elapsed().as_secs_f64() * 1000.0;
    send_json(
        ws_tx,
        &ev_response_done(
            &active.response_id,
            "cancelled",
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
    .await
}

async fn handle_client_json(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    raw: &str,
) -> bool {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return send_json(ws_tx, &ev_error("invalid_json", "malformed JSON payload")).await;
    };
    let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
    match kind {
        "session.update" => {
            if let Some(patch) = val.get("session") {
                session.cfg.apply_patch(patch);
                if let Some(sr) = infer_audio_sample_rate(patch) {
                    session.audio_buf.set_sample_rate(sr);
                }
            }
            send_json(
                ws_tx,
                &ev_session_updated(&session.session_id, &session.cfg),
            )
            .await
        }
        "input_image_buffer.append" | "input_video_frame.append" => {
            handle_video_frame_append(state, session, ws_tx, &val).await
        }
        "vision.locate" => {
            crate::realtime_locate::handle_vision_locate(state, session, ws_tx, &val).await
        }
        "input_image_buffer.clear" | "input_video_frame.clear" => {
            session.video_buf.clear();
            send_json(ws_tx, &json!({"type": "input_video_frame.cleared"})).await
        }
        "input_image_buffer.commit" | "input_video_frame.commit" => {
            let bounds = VisionPixelBounds {
                min_pixels: session.cfg.video.min_pixels,
                max_pixels: session.cfg.video.max_pixels,
            };
            let item_id = format!("item_{}", Uuid::new_v4().simple());
            let frames = session.video_buf.drain_frames(bounds);
            let count = frames.len();
            if !frames.is_empty() {
                let caption = val
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                session.push_turn(SessionTurn {
                    item_id: item_id.clone(),
                    role: "user".to_string(),
                    text: caption,
                    tool_call_id: None,
                    tool_calls: None,
                    media: frames,
                    audio_tokens: 0,
                });
                send_json(
                    ws_tx,
                    &json!({
                        "type": "input_video_frame.committed",
                        "item_id": item_id,
                        "frame_count": count,
                    }),
                )
                .await
            } else {
                send_json(
                    ws_tx,
                    &json!({
                        "type": "input_video_frame.committed",
                        "item_id": item_id,
                        "frame_count": 0,
                    }),
                )
                .await
            }
        }
        "input_audio_buffer.append" => handle_audio_append(state, session, ws_tx, &val).await,
        "input_audio_buffer.clear" => {
            session.audio_buf.clear();
            send_json(ws_tx, &json!({"type": "input_audio_buffer.cleared"})).await
        }
        "input_audio_buffer.commit" => !matches!(
            handle_audio_commit(state, session, ws_tx, &val).await,
            CommitAudioResult::Closed
        ),
        "conversation.item.create" => handle_item_create(state, session, ws_tx, &val).await,
        "conversation.item.delete" => {
            if let Some(id) = val.get("item_id").and_then(Value::as_str) {
                session.history.retain(|t| t.item_id != id);
                session.sent_history_len = session.sent_history_len.min(session.history.len());
            }
            send_json(
                ws_tx,
                &json!({
                    "type": "conversation.item.deleted",
                    "item_id": val.get("item_id").cloned().unwrap_or(Value::Null),
                }),
            )
            .await
        }
        "response.cancel" => cancel_active_turn(state, session, ws_tx).await,
        "response.create" => {
            let override_cfg = val.get("response");
            if session.audio_buf.is_in_speech()
                && session
                    .cfg
                    .turn_detection
                    .as_ref()
                    .is_some_and(|c| c.create_response)
            {
                session.deferred_response = Some(override_cfg.cloned());
                true
            } else {
                session.deferred_response = None;
                start_realtime_response(state, session, ws_tx, override_cfg).await
            }
        }
        _ => {
            send_json(
                ws_tx,
                &ev_error("unsupported_event", format!("unknown event type '{kind}'")),
            )
            .await
        }
    }
}

async fn handle_video_frame_append(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    val: &Value,
) -> bool {
    if !state.engine.has_vision_tower() {
        return send_json(
            ws_tx,
            &ev_error(
                "vision_unsupported",
                "loaded model does not have a vision tower",
            ),
        )
        .await;
    }
    let payload = val
        .get("image")
        .or_else(|| val.get("frame"))
        .or_else(|| val.get("data"))
        .and_then(Value::as_str);
    let Some(b64) = payload else {
        return send_json(
            ws_tx,
            &ev_error("missing_image", "expected base64 'image' or 'frame' field"),
        )
        .await;
    };
    let owned = b64.to_string();
    let meta = state.vision_meta;
    let bounds = VisionPixelBounds {
        min_pixels: session.cfg.video.min_pixels,
        max_pixels: session.cfg.video.max_pixels,
    };
    let img =
        match run_bounded_blocking(move || decode_and_presize_realtime_frame(&owned, meta, bounds))
            .await
        {
            Ok(i) => i,
            Err(e) => {
                return send_json(ws_tx, &ev_error("invalid_image", e.to_string())).await;
            }
        };
    let note = val
        .get("note")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(120).collect());
    session.frame_seq_ts = session.frame_seq_ts.saturating_add(1);
    let ts = val
        .get("timestamp_ms")
        .and_then(Value::as_u64)
        .unwrap_or(session.frame_seq_ts);
    let warm_clone = img.clone();
    match session
        .video_buf
        .push_frame_with_note(img, ts, note, &session.cfg.video)
    {
        FrameIngestOutcome::Accepted {
            seq,
            content_hash,
            buffered_frames,
            luma_delta,
        } => {
            state.metrics.realtime.record_video_frame(true);
            let audio_busy = session.audio_buf.is_in_speech()
                || state.audio_tower.as_ref().is_some_and(|t| t.is_busy());
            let warm_due = session
                .last_vision_warm
                .is_none_or(|t| t.elapsed() >= VISION_WARM_MIN_INTERVAL);
            if !audio_busy
                && warm_due
                && let Some(v) =
                    crate::vision_input::build_vision_cache_warm_input(warm_clone, meta, bounds)
            {
                session.last_vision_warm = Some(Instant::now());
                state.engine.warm_vision_cache(vec![v]);
            }
            send_json(
                ws_tx,
                &ev_frame_outcome(true, Some(seq), content_hash, buffered_frames, luma_delta),
            )
            .await
        }
        FrameIngestOutcome::SkippedDuplicate {
            content_hash,
            buffered_frames,
            luma_delta,
        } => {
            state.metrics.realtime.record_video_frame(false);
            send_json(
                ws_tx,
                &ev_frame_outcome(false, None, content_hash, buffered_frames, luma_delta),
            )
            .await
        }
    }
}

async fn handle_audio_append(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    val: &Value,
) -> bool {
    let Some(b64) = val.get("audio").and_then(Value::as_str) else {
        return send_json(
            ws_tx,
            &ev_error("missing_audio", "expected base64 'audio' field"),
        )
        .await;
    };
    let vad_cfg = session.cfg.turn_detection.clone();
    let transition = match session.audio_buf.append_base64_chunk(b64, vad_cfg.as_ref()) {
        Ok((_rms, t)) => t,
        Err(e) => return send_json(ws_tx, &ev_error("invalid_audio", e.to_string())).await,
    };
    match transition {
        VadTransition::SpeechStarted => {
            if vad_cfg.as_ref().is_some_and(|c| c.interrupt_response)
                && session.audio_buf.voiced_ms() >= MIN_BARGE_IN_VOICED_MS
                && !cancel_active_turn(state, session, ws_tx).await
            {
                return false;
            }
            send_json(ws_tx, &json!({"type": "input_audio_buffer.speech_started"})).await
        }
        VadTransition::SpeechStopped => {
            if !send_json(ws_tx, &json!({"type": "input_audio_buffer.speech_stopped"})).await {
                return false;
            }
            if vad_cfg.as_ref().is_some_and(|c| c.create_response) {
                let deferred = session.deferred_response.take().flatten();
                match handle_audio_commit(state, session, ws_tx, &json!({})).await {
                    CommitAudioResult::Closed => return false,
                    CommitAudioResult::SkippedEmpty => return true,
                    CommitAudioResult::Committed => {
                        return start_realtime_response(state, session, ws_tx, deferred.as_ref())
                            .await;
                    }
                }
            }
            true
        }
        VadTransition::SpeechDiscarded => {
            if !send_json(ws_tx, &json!({"type": "input_audio_buffer.speech_stopped"})).await {
                return false;
            }
            if let Some(ov) = session.deferred_response.take() {
                return start_realtime_response(state, session, ws_tx, ov.as_ref()).await;
            }
            true
        }
        VadTransition::None => {
            if session.active.is_some()
                && session.audio_buf.is_in_speech()
                && session.audio_buf.voiced_ms() >= MIN_BARGE_IN_VOICED_MS
                && vad_cfg.as_ref().is_some_and(|c| c.interrupt_response)
                && !cancel_active_turn(state, session, ws_tx).await
            {
                return false;
            }
            true
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommitAudioResult {
    Committed,
    SkippedEmpty,
    Closed,
}

async fn handle_audio_commit(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    val: &Value,
) -> CommitAudioResult {
    let item_id = format!("item_{}", Uuid::new_v4().simple());
    let (feat, wav_bytes) = if session.audio_buf.is_empty() {
        (None, None)
    } else {
        match session.audio_buf.commit_log_mel_with_wav() {
            Ok((f, w)) => (Some(f), Some(w)),
            Err(e) => {
                return if send_json(ws_tx, &ev_error("audio_commit_failed", e.to_string())).await {
                    CommitAudioResult::SkippedEmpty
                } else {
                    CommitAudioResult::Closed
                };
            }
        }
    };
    let audio_tokens = feat.as_ref().map_or(0, |f| {
        state
            .audio_tower
            .as_ref()
            .map_or(f.audio_token_count, |t| t.audio_token_count(f.num_frames))
    });
    let meta = feat.as_ref().map(|f| {
        json!({
            "duration_secs": f.duration_secs,
            "mel_frames": f.num_frames,
            "audio_tokens": audio_tokens,
            "content_hash": format!("{:#018x}", f.content_hash),
            "native_gpu_audio": state.audio_tower.is_some(),
            "native_whisper_decoder": state.audio_tower.as_ref().is_some_and(|t| t.has_transcriber()),
        })
    });
    if !send_json(
        ws_tx,
        &json!({
            "type": "input_audio_buffer.committed",
            "item_id": item_id,
            "audio_features": meta,
        }),
    )
    .await
    {
        return CommitAudioResult::Closed;
    }

    let explicit = val
        .get("transcript")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let force_ultravox = session
        .cfg
        .audio_input_mode
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("ultravox"));

    match resolve_committed_audio_transcript(
        state,
        &session.session_id,
        explicit,
        wav_bytes,
        feat.as_ref(),
        force_ultravox,
    )
    .await
    {
        ResolvedAudioTranscript::EmptyNativeSpeech {
            language,
            no_speech_prob,
            decode_ms,
        } => {
            if send_json(
                ws_tx,
                &json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item_id,
                    "transcript": "",
                    "language": language,
                    "no_speech_prob": no_speech_prob,
                    "decode_ms": decode_ms,
                }),
            )
            .await
            {
                CommitAudioResult::SkippedEmpty
            } else {
                CommitAudioResult::Closed
            }
        }
        ResolvedAudioTranscript::Text {
            transcript,
            language,
            no_speech_prob,
            decode_ms,
        } => {
            session.push_turn(SessionTurn {
                item_id: item_id.clone(),
                role: "user".to_string(),
                text: transcript.clone(),
                tool_call_id: None,
                tool_calls: None,
                media: Vec::new(),
                audio_tokens,
            });
            let mut ev = json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "transcript": transcript,
            });
            if let Some(obj) = ev.as_object_mut() {
                if let Some(lang) = language {
                    obj.insert("language".to_string(), json!(lang));
                }
                if let Some(nsp) = no_speech_prob {
                    obj.insert("no_speech_prob".to_string(), json!(nsp));
                }
                if let Some(ms) = decode_ms {
                    obj.insert("decode_ms".to_string(), json!(ms));
                }
            }
            if !send_json(ws_tx, &ev).await {
                return CommitAudioResult::Closed;
            }
            CommitAudioResult::Committed
        }
        ResolvedAudioTranscript::UseAudioEmbeds => {
            if let Some(audio_feat) = feat
                && state.audio_tower.is_some()
            {
                let merged = session.history.last_mut().filter(|t| {
                    t.role == "user"
                        && t.text.is_empty()
                        && !t.media.is_empty()
                        && t.media.iter().all(|(_, m)| {
                            matches!(m, DecodedMedia::Image { .. } | DecodedMedia::Video { .. })
                        })
                });
                if let Some(last_visual) = merged {
                    last_visual.media.push((0, DecodedMedia::Audio(audio_feat)));
                    last_visual.audio_tokens =
                        last_visual.audio_tokens.saturating_add(audio_tokens);
                } else {
                    session.push_turn(SessionTurn {
                        item_id: item_id.clone(),
                        role: "user".to_string(),
                        text: String::new(),
                        tool_call_id: None,
                        tool_calls: None,
                        media: vec![(0, DecodedMedia::Audio(audio_feat))],
                        audio_tokens,
                    });
                }
            }
            CommitAudioResult::Committed
        }
    }
}

async fn handle_item_create(
    state: &ServeState,
    session: &mut LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    val: &Value,
) -> bool {
    let Some(item) = val.get("item").and_then(Value::as_object) else {
        return send_json(ws_tx, &ev_error("missing_item", "expected 'item' object")).await;
    };
    let item_id = item
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("item_{}", Uuid::new_v4().simple()));
    let item_type = item
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("message");

    if item_type == "function_call_output" {
        let call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let output = item
            .get("output")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                item.get("output")
                    .map_or_else(String::new, Value::to_string)
            });
        session.push_turn(SessionTurn {
            item_id: item_id.clone(),
            role: "tool".to_string(),
            text: output,
            tool_call_id: Some(call_id),
            tool_calls: None,
            media: Vec::new(),
            audio_tokens: 0,
        });
        return send_json(
            ws_tx,
            &json!({"type": "conversation.item.created", "item": {"id": item_id, "type": "function_call_output"}}),
        )
        .await;
    }

    let role = item
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("user")
        .to_string();
    let mut text_parts = Vec::new();
    let mut frames = Vec::new();
    if let Some(content) = item.get("content").and_then(Value::as_array) {
        for part in content {
            let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
            match ptype {
                "input_text" | "text" => {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        text_parts.push(t.to_string());
                    }
                }
                "input_image" | "image_url" => {
                    if !state.engine.has_vision_tower() {
                        return send_json(
                            ws_tx,
                            &ev_error("vision_unsupported", "model has no vision tower"),
                        )
                        .await;
                    }
                    let img_str = part
                        .get("image")
                        .and_then(Value::as_str)
                        .or_else(|| part.get("image_url").and_then(Value::as_str))
                        .or_else(|| {
                            part.get("image_url")
                                .and_then(|u| u.get("url"))
                                .and_then(Value::as_str)
                        });
                    if let Some(raw_img) = img_str {
                        let owned = raw_img.to_string();
                        let meta = state.vision_meta;
                        let item_bounds = VisionPixelBounds {
                            min_pixels: session.cfg.video.min_pixels,
                            max_pixels: session.cfg.video.max_pixels,
                        };
                        match run_bounded_blocking(move || {
                            decode_and_presize_realtime_frame(&owned, meta, item_bounds)
                        })
                        .await
                        {
                            Ok(img) => {
                                session.frame_seq_ts = session.frame_seq_ts.saturating_add(1);
                                session
                                    .video_buf
                                    .record_external_frame(img.clone(), session.frame_seq_ts);
                                frames.push(img);
                            }
                            Err(e) => {
                                return send_json(ws_tx, &ev_error("invalid_image", e.to_string()))
                                    .await;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    } else if let Some(s) = item.get("content").and_then(Value::as_str) {
        text_parts.push(s.to_string());
    }

    let bounds = VisionPixelBounds {
        min_pixels: session.cfg.video.min_pixels,
        max_pixels: session.cfg.video.max_pixels,
    };
    let media: Vec<(u64, DecodedMedia)> = frames
        .into_iter()
        .enumerate()
        .map(|(i, image)| ((i as u64) * 1000, DecodedMedia::Image { image, bounds }))
        .collect();

    session.push_turn(SessionTurn {
        item_id: item_id.clone(),
        role,
        text: text_parts.join("\n"),
        tool_call_id: None,
        tool_calls: None,
        media,
        audio_tokens: 0,
    });
    send_json(
        ws_tx,
        &json!({"type": "conversation.item.created", "item": {"id": item_id, "type": "message"}}),
    )
    .await
}

#[cfg(test)]
#[path = "realtime_tests.rs"]
mod tests;

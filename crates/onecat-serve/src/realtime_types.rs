// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — OpenAI Realtime & Qwen-Omni Live video-stream WebSocket protocol types (0 unsafe).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Default sliding window of visual frames retained in a live video-stream session.
pub const DEFAULT_VIDEO_MAX_FRAMES: usize = 12;
/// Hard ceiling on buffered frames per session to bound host RAM and prefill latency.
pub const MAX_VIDEO_SESSION_FRAMES: usize = 32;
/// Default perceptual L1 luminance delta threshold (0..255) below which static frames are skipped.
pub const DEFAULT_VIDEO_DEDUP_L1_THRESHOLD: f32 = 0.5;
/// Localized single-cell luminance delta (0..255) above which a UI change is never skipped.
pub const DEFAULT_VIDEO_DEDUP_MAX_CELL_DELTA: u8 = 8;
/// Default per-frame max pixel budget (~720p fast prefill) for realtime video streams.
pub const DEFAULT_VIDEO_MAX_PIXELS: usize = 360_000;
/// Default max output tokens for realtime turns when client omits `max_response_output_tokens`.
pub const DEFAULT_REALTIME_MAX_TOKENS: usize = 1024;
/// Maximum retained conversational turns in a single realtime session before rolling compaction.
pub const DEFAULT_MAX_HISTORY_TURNS: usize = 256;

/// Optional query parameters accepted on `GET /v1/realtime` and `GET /api-ws/v1/realtime`.
#[derive(Debug, Default, Deserialize)]
pub struct RealtimeQuery {
    #[serde(default)]
    pub model: Option<String>,
}

/// Optional request body for `POST /v1/realtime/sessions`.
#[derive(Debug, Default, Deserialize)]
pub struct CreateRealtimeSessionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub modalities: Option<Vec<String>>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

/// Server-side VAD configuration (`turn_detection: { type: "server_vad", ... }`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnDetectionConfig {
    #[serde(rename = "type", default = "default_vad_type")]
    pub kind: String,
    #[serde(default = "default_vad_threshold")]
    pub threshold: f32,
    #[serde(default = "default_vad_silence_ms")]
    pub silence_duration_ms: u64,
    #[serde(default = "default_vad_prefix_ms")]
    pub prefix_padding_ms: u64,
    #[serde(default = "default_true")]
    pub create_response: bool,
    #[serde(default = "default_true")]
    pub interrupt_response: bool,
}

fn default_vad_type() -> String {
    "server_vad".to_string()
}

fn default_vad_threshold() -> f32 {
    0.015
}

fn default_vad_silence_ms() -> u64 {
    400
}

fn default_vad_prefix_ms() -> u64 {
    300
}

fn default_true() -> bool {
    true
}

/// Video-stream ingestion and deduplication configuration for live Omni sessions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoStreamConfig {
    #[serde(default = "default_video_max_frames")]
    pub max_frames: usize,
    #[serde(default = "default_true")]
    pub dedup_enabled: bool,
    #[serde(default = "default_video_dedup_threshold")]
    pub dedup_l1_threshold: f32,
    #[serde(default)]
    pub min_pixels: Option<usize>,
    #[serde(default = "default_video_max_pixels")]
    pub max_pixels: Option<usize>,
}

fn default_video_max_frames() -> usize {
    DEFAULT_VIDEO_MAX_FRAMES
}

fn default_video_dedup_threshold() -> f32 {
    DEFAULT_VIDEO_DEDUP_L1_THRESHOLD
}

fn default_video_max_pixels() -> Option<usize> {
    Some(DEFAULT_VIDEO_MAX_PIXELS)
}

impl Default for VideoStreamConfig {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_VIDEO_MAX_FRAMES,
            dedup_enabled: true,
            dedup_l1_threshold: DEFAULT_VIDEO_DEDUP_L1_THRESHOLD,
            min_pixels: None,
            max_pixels: Some(DEFAULT_VIDEO_MAX_PIXELS),
        }
    }
}

impl VideoStreamConfig {
    pub fn clamped(mut self) -> Self {
        self.max_frames = self.max_frames.clamp(1, MAX_VIDEO_SESSION_FRAMES);
        if !self.dedup_l1_threshold.is_finite() || self.dedup_l1_threshold < 0.0 {
            self.dedup_l1_threshold = DEFAULT_VIDEO_DEDUP_L1_THRESHOLD;
        }
        self
    }
}

/// Mutable per-connection session configuration updated via `session.update`.
#[derive(Debug, Clone)]
pub struct RealtimeSessionConfig {
    pub model: String,
    pub instructions: Option<String>,
    pub tools: Vec<Value>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: bool,
    pub modalities: Vec<String>,
    pub turn_detection: Option<TurnDetectionConfig>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    pub temperature: Option<f32>,
    pub max_response_output_tokens: usize,
    pub voice: Option<String>,
    pub audio_input_mode: Option<String>,
    pub use_legacy_text_delta: bool,
    pub video: VideoStreamConfig,
}

impl RealtimeSessionConfig {
    pub fn new(model: String) -> Self {
        Self {
            model,
            instructions: None,
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: true,
            modalities: vec!["text".to_string()],
            turn_detection: None,
            enable_thinking: false,
            reasoning_effort: None,
            temperature: None,
            max_response_output_tokens: DEFAULT_REALTIME_MAX_TOKENS,
            voice: None,
            audio_input_mode: None,
            use_legacy_text_delta: false,
            video: VideoStreamConfig::default(),
        }
    }

    pub fn apply_patch(&mut self, patch: &Value) {
        if let Some(inst) = patch.get("instructions").and_then(Value::as_str) {
            self.instructions = if inst.is_empty() {
                None
            } else {
                Some(inst.to_string())
            };
        }
        if let Some(raw_tools) = patch.get("tools").and_then(Value::as_array) {
            self.tools = normalize_realtime_tools(raw_tools);
        }
        if let Some(tc) = patch.get("tool_choice") {
            self.tool_choice = if tc.is_null() { None } else { Some(tc.clone()) };
        }
        if let Some(ptc) = patch.get("parallel_tool_calls").and_then(Value::as_bool) {
            self.parallel_tool_calls = ptc;
        }
        if let Some(mods) = patch
            .get("modalities")
            .or_else(|| patch.get("output_modalities"))
            .and_then(Value::as_array)
        {
            let parsed: Vec<String> = mods
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            if !parsed.is_empty() {
                self.modalities = parsed;
            }
        }
        if let Some(td) = patch
            .get("turn_detection")
            .or_else(|| patch.pointer("/audio/input/turn_detection"))
        {
            if td.is_null() {
                self.turn_detection = None;
            } else if let Ok(cfg) = serde_json::from_value::<TurnDetectionConfig>(td.clone()) {
                self.turn_detection = Some(cfg);
            }
        }
        if let Some(et) = patch.get("enable_thinking").and_then(Value::as_bool) {
            self.enable_thinking = et;
        }
        if let Some(re) = patch.get("reasoning_effort") {
            if re.is_null() {
                self.reasoning_effort = None;
            } else if let Some(s) = re.as_str() {
                self.reasoning_effort = Some(s.to_string());
                self.enable_thinking =
                    !s.eq_ignore_ascii_case("none") && !s.eq_ignore_ascii_case("off");
            }
        }
        if let Some(temp) = patch.get("temperature").and_then(Value::as_f64) {
            self.temperature = Some(temp as f32);
        }
        if let Some(mt) = patch.get("max_response_output_tokens")
            && let Some(n) = parse_max_tokens_value(mt)
        {
            self.max_response_output_tokens = n;
        }
        if let Some(v) = patch.get("video")
            && let Ok(vcfg) = serde_json::from_value::<VideoStreamConfig>(v.clone())
        {
            self.video = vcfg.clamped();
        }
        if let Some(mf) = patch.get("video_max_frames").and_then(Value::as_u64) {
            self.video.max_frames = (mf as usize).clamp(1, MAX_VIDEO_SESSION_FRAMES);
        }
        if let Some(mp) = patch.get("max_pixels").and_then(Value::as_u64) {
            self.video.max_pixels = Some(mp as usize);
        }
        if let Some(mp) = patch.get("min_pixels").and_then(Value::as_u64) {
            self.video.min_pixels = Some(mp as usize);
        }
        if let Some(v) = patch.get("voice").and_then(Value::as_str).or_else(|| {
            patch
                .get("audio")
                .and_then(|a| a.get("output"))
                .and_then(|o| o.get("voice"))
                .and_then(Value::as_str)
        }) {
            self.voice = Some(v.to_string());
        }
        if let Some(mode) = patch.get("audio_input_mode").and_then(Value::as_str) {
            self.audio_input_mode = (!mode.is_empty()).then(|| mode.to_string());
        }
        if let Some(tr_model) = patch
            .pointer("/input_audio_transcription/model")
            .or_else(|| patch.pointer("/audio/input/transcription/model"))
            .and_then(Value::as_str)
        {
            let m = tr_model.to_ascii_lowercase();
            if m.contains("gummy") || m.contains("paraformer") || m.contains("qwen") {
                self.use_legacy_text_delta = true;
            } else if m.contains("gpt-") || m.contains("whisper") || m.contains("openai") {
                self.use_legacy_text_delta = false;
            }
        }
    }

    pub fn to_wire_json(&self, session_id: &str) -> Value {
        json!({
            "id": session_id,
            "object": "realtime.session",
            "model": self.model,
            "modalities": self.modalities,
            "instructions": self.instructions.as_deref().unwrap_or(""),
            "tools": self.tools,
            "tool_choice": self.tool_choice.clone().unwrap_or_else(|| json!("auto")),
            "parallel_tool_calls": self.parallel_tool_calls,
            "turn_detection": self.turn_detection,
            "enable_thinking": self.enable_thinking,
            "temperature": self.temperature,
            "max_response_output_tokens": self.max_response_output_tokens,
            "video": self.video,
        })
    }
}

/// Normalizes both OpenAI Chat/DashScope nested tools (`{"type":"function","function":{...}}`)
/// and OpenAI Realtime flat tools (`{"type":"function","name":"...","parameters":{...}}`) into
/// the standard Chat Completions function tool schema consumed by `ChatTemplateRenderer`.
pub fn normalize_realtime_tools(raw: &[Value]) -> Vec<Value> {
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("function").is_some_and(Value::is_object) {
            out.push(item.clone());
            continue;
        }
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let mut func = serde_json::Map::new();
        func.insert("name".to_string(), json!(name));
        if let Some(desc) = obj.get("description") {
            func.insert("description".to_string(), desc.clone());
        }
        if let Some(params) = obj.get("parameters") {
            func.insert("parameters".to_string(), params.clone());
        } else {
            func.insert(
                "parameters".to_string(),
                json!({"type": "object", "properties": {}}),
            );
        }
        out.push(json!({
            "type": "function",
            "function": Value::Object(func),
        }));
    }
    out
}

pub fn parse_max_tokens_value(v: &Value) -> Option<usize> {
    if let Some(n) = v.as_u64() {
        return (n > 0).then_some(n as usize);
    }
    if let Some(s) = v.as_str()
        && s.eq_ignore_ascii_case("inf")
    {
        return Some(8192);
    }
    None
}

/// Server -> Client JSON event builders adhering to OpenAI Realtime & Qwen-Omni Live schemas.
pub fn ev_session_created(session_id: &str, cfg: &RealtimeSessionConfig) -> Value {
    json!({
        "type": "session.created",
        "session": cfg.to_wire_json(session_id),
    })
}

pub fn ev_session_updated(session_id: &str, cfg: &RealtimeSessionConfig) -> Value {
    json!({
        "type": "session.updated",
        "session": cfg.to_wire_json(session_id),
    })
}

pub fn ev_error(code: &str, message: impl Into<String>) -> Value {
    json!({
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "code": code,
            "message": message.into(),
        }
    })
}

pub fn ev_response_created(response_id: &str) -> Value {
    json!({
        "type": "response.created",
        "response": {
            "id": response_id,
            "object": "realtime.response",
            "status": "in_progress",
            "output": [],
        }
    })
}

/// Maps either direct RMS thresholds (`<= 0.15`) or OpenAI Realtime neural VAD sensitivity
/// (`0.15..=1.0`, e.g. `0.50` / `0.55`) onto an equivalent PCM16 RMS energy threshold.
pub fn map_vad_threshold_to_rms(threshold: f32) -> f32 {
    if !threshold.is_finite() || threshold <= 0.0 {
        return default_vad_threshold();
    }
    if threshold <= 0.15 {
        return threshold;
    }
    let t = ((threshold - 0.15) / 0.85).clamp(0.0, 1.0);
    0.008 + t * t * 0.037
}

/// Resolves input PCM sample rate from a `session.update` patch: honors explicit rate fields first,
/// treats OpenAI Realtime `pcm16` + `gpt-*`/`whisper*` transcription as 24 kHz, and defaults other
/// `pcm16` streams (DashScope / Qwen-Realtime) to 16 kHz.
pub fn infer_audio_sample_rate(patch: &Value) -> Option<u32> {
    if let Some(sr) = patch
        .get("input_audio_sample_rate")
        .or_else(|| patch.pointer("/audio/input/format/rate"))
        .and_then(Value::as_u64)
    {
        return Some(sr as u32);
    }
    let fmt = patch.get("input_audio_format").and_then(Value::as_str)?;
    if fmt.eq_ignore_ascii_case("pcm24") {
        return Some(24_000);
    }
    if fmt.eq_ignore_ascii_case("pcm16") {
        let is_openai_24k = patch
            .pointer("/input_audio_transcription/model")
            .or_else(|| patch.pointer("/audio/input/transcription/model"))
            .and_then(Value::as_str)
            .is_some_and(|m| {
                let low = m.to_ascii_lowercase();
                low.contains("gpt-") || low.contains("whisper") || low.contains("openai")
            });
        return Some(if is_openai_24k { 24_000 } else { 16_000 });
    }
    None
}

pub fn ev_text_delta_compat(
    response_id: &str,
    item_id: &str,
    delta: &str,
    legacy_type: bool,
) -> Value {
    json!({
        "type": if legacy_type {
            "response.text.delta"
        } else {
            "response.output_text.delta"
        },
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": delta,
    })
}

pub fn ev_audio_delta(response_id: &str, item_id: &str, b64_pcm24k: &str) -> Value {
    json!({
        "type": "response.output_audio.delta",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": b64_pcm24k,
    })
}

pub fn ev_audio_done(response_id: &str, item_id: &str) -> Value {
    json!({
        "type": "response.audio.done",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
    })
}

pub fn ev_audio_transcript_delta(response_id: &str, item_id: &str, delta: &str) -> Value {
    json!({
        "type": "response.output_audio_transcript.delta",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": delta,
    })
}

pub fn ev_fn_args_delta(
    response_id: &str,
    item_id: &str,
    call_id: &str,
    name: &str,
    delta: &str,
) -> Value {
    json!({
        "type": "response.function_call_arguments.delta",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "call_id": call_id,
        "name": name,
        "delta": delta,
    })
}

pub fn ev_fn_args_done(
    response_id: &str,
    item_id: &str,
    call_id: &str,
    name: &str,
    arguments: &str,
) -> Value {
    json!({
        "type": "response.function_call_arguments.done",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct ResponseUsageStats {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub cached_tokens: usize,
    pub input_audio_tokens: usize,
    pub input_image_tokens: usize,
    pub output_audio_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub elapsed_ms: f64,
}

pub fn ev_response_done(
    response_id: &str,
    status: &str,
    output: Vec<Value>,
    usage: ResponseUsageStats,
) -> Value {
    json!({
        "type": "response.done",
        "response": {
            "id": response_id,
            "object": "realtime.response",
            "status": status,
            "output": output,
            "usage": {
                "total_tokens": usage.input_tokens.saturating_add(usage.output_tokens),
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "input_token_details": {
                    "cached_tokens": usage.cached_tokens,
                    "text_tokens": usage
                        .input_tokens
                        .saturating_sub(usage.input_audio_tokens.saturating_add(usage.input_image_tokens)),
                    "audio_tokens": usage.input_audio_tokens,
                    "image_tokens": usage.input_image_tokens,
                },
                "output_token_details": {
                    "text_tokens": usage.output_tokens,
                    "audio_tokens": usage.output_audio_tokens,
                },
                "ttft_ms": usage.ttft_ms,
                "elapsed_ms": usage.elapsed_ms,
            }
        }
    })
}

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Lock-free atomic telemetry counters for live Omni WebSocket sessions & video frames.
#[derive(Debug, Default)]
pub struct RealtimeMetrics {
    pub active_sessions: AtomicUsize,
    pub total_sessions: AtomicU64,
    pub video_frames_accepted: AtomicU64,
    pub video_frames_deduped: AtomicU64,
    pub barge_in_cancels: AtomicU64,
}

/// RAII guard decrementing `active_sessions` when a realtime WebSocket disconnects.
pub struct RealtimeSessionGuard {
    metrics: Arc<crate::metrics::ServeMetrics>,
}

impl Drop for RealtimeSessionGuard {
    fn drop(&mut self) {
        self.metrics
            .realtime
            .active_sessions
            .fetch_sub(1, Ordering::Relaxed);
    }
}

impl RealtimeMetrics {
    pub fn start_session(metrics: &Arc<crate::metrics::ServeMetrics>) -> RealtimeSessionGuard {
        metrics
            .realtime
            .active_sessions
            .fetch_add(1, Ordering::Relaxed);
        metrics
            .realtime
            .total_sessions
            .fetch_add(1, Ordering::Relaxed);
        RealtimeSessionGuard {
            metrics: Arc::clone(metrics),
        }
    }

    pub fn record_video_frame(&self, accepted: bool) {
        if accepted {
            self.video_frames_accepted.fetch_add(1, Ordering::Relaxed);
        } else {
            self.video_frames_deduped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_barge_in(&self) {
        self.barge_in_cancels.fetch_add(1, Ordering::Relaxed);
    }

    pub fn status_json(&self) -> Value {
        json!({
            "active_sessions": self.active_sessions.load(Ordering::Relaxed),
            "total_sessions": self.total_sessions.load(Ordering::Relaxed),
            "video_frames_accepted": self.video_frames_accepted.load(Ordering::Relaxed),
            "video_frames_deduped": self.video_frames_deduped.load(Ordering::Relaxed),
            "barge_in_cancels": self.barge_in_cancels.load(Ordering::Relaxed),
        })
    }
}

/// Validates OpenAI Realtime browser WebSocket subprotocol bearer auth (`openai-insecure-api-key.<key>`).
pub fn validate_ws_protocol_api_key(headers: &axum::http::HeaderMap, expected: &str) -> bool {
    headers
        .get(axum::http::header::SEC_WEBSOCKET_PROTOCOL)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|p| {
            p.split(',').any(|s| {
                s.trim()
                    .strip_prefix("openai-insecure-api-key.")
                    .is_some_and(|k| {
                        crate::ops_middleware::constant_time_eq(k.as_bytes(), expected.as_bytes())
                    })
            })
        })
}

/// Realtime WebSocket error payload sent when graceful drain forces shutdown.
pub(crate) fn ev_forced_shutdown() -> Value {
    ev_error(
        crate::shutdown_cut::SHUTDOWN_ERR_TYPE,
        crate::shutdown_cut::SHUTDOWN_ERR_MSG,
    )
}

/// Enforces `OpsState` lifecycle & admission guards per realtime generation turn:
/// draining, engine liveness, sleep state, and `max_queue_depth` backpressure.
pub(crate) fn admit_realtime_turn(
    ops: &crate::ops_middleware::OpsState,
) -> Result<crate::ops_middleware::InflightGuard, (&'static str, String)> {
    if ops.is_draining() {
        return Err((
            "server_draining",
            "Server is draining for shutdown; reconnect to another instance".to_string(),
        ));
    }
    if !ops.is_engine_alive() {
        return Err((
            "engine_unavailable",
            "Inference engine is unavailable".to_string(),
        ));
    }
    if ops.is_sleeping() {
        return Err((
            "engine_sleeping",
            "Engine is currently sleeping (GPU weights released); call POST /v1/wake to resume"
                .to_string(),
        ));
    }
    ops.try_acquire_slot().ok_or_else(|| {
        ops.metrics.record_rejected_429();
        (
            "rate_limit_exceeded",
            format!(
                "Server overloaded: max_queue_depth ({}) reached",
                ops.config.max_queue_depth
            ),
        )
    })
}

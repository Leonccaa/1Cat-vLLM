// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Production Axum HTTP/SSE server (OpenAI, Responses, Anthropic, Tokenize, Prometheus, Router).

pub mod anthropic;
mod anthropic_stream;
mod anthropic_types;
pub mod audio_tower_worker;
pub mod chat_template;
mod chat_template_lists;
mod chat_template_pycompat;
mod chat_templates_builtin;
mod chat_templates_deepseek;
mod control_tokens;
pub mod embeddings;
mod glimmer_budget;
pub mod grammar;
mod grammar_tok;
mod json_extract;
pub mod lora_api;
mod media_order;
mod media_parse;
pub mod media_policy;
pub mod metrics;
mod metrics_spec;
pub mod openai;
mod openai_completion_stream;
mod openai_multi_stream;
mod openai_stream;
mod openai_types;
pub mod ops_middleware;
pub mod otel;
pub mod parsers;
pub mod pd_api;
pub mod pd_client;
mod pd_wire_bin;
mod port_reservation;
mod progress_timeout;
pub mod realtime;
pub mod realtime_audio;
mod realtime_locate;
mod realtime_turn;
mod realtime_types;
mod realtime_video;
pub mod responses;
mod responses_stream;
mod responses_tools;
pub mod router;
mod router_hash;
pub mod router_pd;
mod router_prompt;
mod router_proxy;
pub mod sampling_defaults;
mod shutdown_cut;
pub mod status;
mod text_scan;
pub mod thinking_budget;
mod tool_history;
mod tool_reference;
pub mod vision_input;

use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use llguidance::ParserFactory;
use onecat_engine::OnecatEngine;
use onecat_engine::engine::RadixDigestInfo;
use onecat_engine::request::TokenMaskProvider;
use onecat_vision::VisionModelMetadata;
use serde_json::json;
use tokio::net::TcpListener;
use tracing::info;

use crate::anthropic::anthropic_messages_handler;
use crate::chat_template::ChatTemplateRenderer;
use crate::chat_templates_deepseek::is_deepseek_v41_ident;
use crate::embeddings::embeddings_handler;
use crate::grammar::{
    SingleToolStopMask, StructuredConstraint, ToolChoice, should_use_single_tool_stop_mask,
};
use crate::grammar_tok::build_parser_factory_for_mask;
use crate::metrics::ServeMetrics;
use crate::openai::{
    HealthResponse, ModelCard, ModelListResponse, chat_completions_handler, completions_handler,
    tokenize_handler,
};
use crate::openai_types::openai_error;
use crate::ops_middleware::{
    OpsState, apply_ops_layers, health_status, ready_response, shutdown_signal_with_drain,
};
use crate::parsers::ParserFamily;
use crate::responses::responses_handler;
use crate::sampling_defaults::{
    DefaultSamplingConfig, find_close_think_token_for_family, find_open_think_token_for_family,
};

pub use crate::media_policy::MediaSecurityPolicy;
pub use crate::ops_middleware::ServeOpsConfig;
pub use crate::otel::{
    ActiveRequestSpan, OtelConfig, OtelExporter, RequestSpanRecorder, TraceContext,
};
pub use crate::port_reservation::ReservedPort;
pub use crate::router::RouterConfig;

type CachedGrammarFactory = Result<(Arc<ParserFactory>, usize, bool), String>;

/// Shared immutable HTTP serving state cloned across Axum handlers.
#[derive(Clone)]
pub struct ServeState {
    pub engine: Arc<OnecatEngine>,
    pub served_name: String,
    pub chat_renderer: Arc<ChatTemplateRenderer>,
    pub parser_family: ParserFamily,
    pub metrics: Arc<ServeMetrics>,
    pub ops: Arc<OpsState>,
    pub vision_meta: VisionModelMetadata,
    pub audio_tower: Option<audio_tower_worker::AudioTowerHandle>,
    pictures: Arc<vision_input::PictureCache>,
    pub http_client: reqwest::Client,
    pub created_unix: u64,
    pub default_sampling: DefaultSamplingConfig,
    pub close_think_token: Option<(i32, &'static str)>,
    pub open_think_token: Option<i32>,
    self_recipient: Option<usize>,
    vocab_pieces: Arc<Vec<String>>,
    eos_token_ids: Vec<u32>,
    grammar_factory: Arc<OnceLock<CachedGrammarFactory>>,
    qwen4_tool_factory: Arc<OnceLock<CachedGrammarFactory>>,
}

/// Backwards-compatible alias for `ServeState`.
pub type AppState = ServeState;

impl ServeState {
    pub fn new(engine: Arc<OnecatEngine>, served_name: String) -> anyhow::Result<Self> {
        Self::with_ops(engine, served_name, ServeOpsConfig::default())
    }

    pub fn with_ops(
        engine: Arc<OnecatEngine>,
        served_name: String,
        ops_cfg: ServeOpsConfig,
    ) -> anyhow::Result<Self> {
        let model_cfg = engine.model_config();
        let family_str = model_cfg.family.as_str();
        let arch_hint =
            resolve_arch_family_hint(family_str, &model_cfg.architecture, &model_cfg.model_type);
        let cfg = engine.config();
        let chat_renderer = Arc::new(
            ChatTemplateRenderer::from_model_paths(
                &cfg.model_path,
                &cfg.pack_dir,
                arch_hint,
                &served_name,
                &engine.added_tokens(),
            )
            .map_err(anyhow::Error::msg)?,
        );
        let parser_family = ParserFamily::detect(arch_hint, &served_name);
        let vision_meta = VisionModelMetadata::from_model_dirs(&cfg.model_path, &cfg.pack_dir);
        let audio_tower = match (
            ops_cfg.audio_bridge.whisper_dir.clone(),
            ops_cfg.audio_bridge.projector_dir.clone(),
        ) {
            (Some(w_dir), Some(p_dir)) => {
                let dev_id = ops_cfg
                    .audio_bridge
                    .audio_device_id
                    .unwrap_or_else(|| engine.plan().devices.last().copied().unwrap_or(0));
                match audio_tower_worker::AudioTowerHandle::spawn(
                    dev_id,
                    w_dir.clone(),
                    p_dir.clone(),
                ) {
                    Ok(handle) => {
                        info!(
                            device = dev_id,
                            whisper_dir = %w_dir.display(),
                            projector_dir = %p_dir.display(),
                            text_hidden = handle.config().text_hidden,
                            stack_factor = handle.config().stack_factor,
                            "loaded native GPU AudioTower"
                        );
                        Some(handle)
                    }
                    Err(err) => {
                        tracing::error!(device = dev_id, error = %err, "failed to load native GPU AudioTower");
                        None
                    }
                }
            }
            _ => None,
        };
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_default();
        let default_sampling = DefaultSamplingConfig::from_model_dirs_for_family(
            &cfg.model_path,
            &cfg.pack_dir,
            arch_hint,
            ops_cfg.default_greedy,
        );
        let vocab_pieces = Arc::new(engine.vocab_pieces());
        let eos_token_ids: Vec<u32> = engine
            .eos_token_ids()
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect();
        let close_think_token = find_close_think_token_for_family(&vocab_pieces, parser_family);
        let open_think_token = find_open_think_token_for_family(&vocab_pieces, parser_family);
        let metrics = Arc::new(ServeMetrics::new());
        let engine_weak = Arc::downgrade(&engine);
        let alive_probe = Arc::new(move || engine_weak.upgrade().is_some_and(|e| e.is_alive()));
        let ops = Arc::new(
            OpsState::new(ops_cfg, Arc::clone(&metrics)).with_engine_alive_probe(alive_probe),
        );
        ops.set_sleeping(engine.is_sleeping());
        info!(
            model = %served_name,
            family = family_str,
            arch_hint,
            template_family = chat_renderer.fallback_family().as_str(),
            parser = parser_family.as_str(),
            hf_chat_template = chat_renderer.has_hf_template(),
            default_temperature = ?default_sampling.temperature,
            default_top_p = ?default_sampling.top_p,
            auth_enabled = ops.config.api_key.is_some(),
            max_body_bytes = ops.config.max_body_bytes,
            max_queue_depth = ops.config.max_queue_depth,
            request_timeout_secs = ops.config.request_timeout_secs,
            "initialized onecat-serve state"
        );
        Ok(Self {
            engine,
            served_name,
            chat_renderer,
            parser_family,
            metrics,
            ops,
            vision_meta,
            audio_tower,
            pictures: Arc::default(),
            http_client,
            created_unix: unix_now(),
            default_sampling,
            close_think_token,
            open_think_token,
            self_recipient: vocab_pieces.iter().position(|s| s == "=self"),
            vocab_pieces,
            eos_token_ids,
            grammar_factory: Arc::new(OnceLock::new()),
            qwen4_tool_factory: Arc::new(OnceLock::new()),
        })
    }

    pub fn with_parser_family(mut self, parser_family: ParserFamily) -> Self {
        self.close_think_token =
            find_close_think_token_for_family(&self.vocab_pieces, parser_family);
        self.open_think_token = find_open_think_token_for_family(&self.vocab_pieces, parser_family);
        self.parser_family = parser_family;
        self
    }

    /// Lazily initializes a shared `llguidance::ParserFactory` per token policy and compiles
    /// a per-request `LlGuidanceConstraint` ready for `OnecatEngine::submit_constrained`.
    pub fn prepare_token_mask(
        &self,
        constraint: &StructuredConstraint,
        implicit_thinking: bool,
    ) -> Result<Arc<dyn TokenMaskProvider>, String> {
        // User-supplied grammars must never inherit the XML tool token policy.
        let cache = if constraint.qwen4_tool_tokens {
            &self.qwen4_tool_factory
        } else {
            &self.grammar_factory
        };
        let cached = cache.get_or_init(|| {
            let cfg = self.engine.config();
            let factory = build_parser_factory_for_mask(
                &cfg.model_path,
                &cfg.pack_dir,
                &self.vocab_pieces,
                &self.eos_token_ids,
                constraint.qwen4_tool_tokens,
            )?;
            Ok((
                factory,
                self.vocab_pieces.len(),
                !self.eos_token_ids.is_empty(),
            ))
        });
        let (factory, vocab_size, has_eos) = cached.as_ref().map_err(Clone::clone)?;
        let llg = constraint.instantiate(factory, *vocab_size, *has_eos, implicit_thinking)?;
        Ok(Arc::new(llg))
    }

    /// Builds a lightweight, zero-BPE-distortion `SingleToolStopMask` enforcing
    /// `parallel_tool_calls: false` under `tool_choice: "auto"`.
    pub fn prepare_single_tool_stop_mask(
        &self,
        implicit_thinking: bool,
    ) -> Arc<dyn TokenMaskProvider> {
        Arc::new(SingleToolStopMask::new(
            self.parser_family,
            self.eos_token_ids.clone(),
            Arc::clone(&self.vocab_pieces),
            implicit_thinking,
        ))
    }

    /// Resolves the active per-request `TokenMaskProvider`, using `llguidance` for explicit
    /// `response_format` or mandatory `tool_choice` and `SingleToolStopMask` for
    /// `tool_choice: "auto"` + `parallel_tool_calls: false`.
    pub fn prepare_request_token_mask(
        &self,
        active_constraint: Option<&StructuredConstraint>,
        has_tools: bool,
        tool_choice: &ToolChoice,
        parallel_tool_calls: bool,
        implicit_thinking: bool,
    ) -> Result<Option<Arc<dyn TokenMaskProvider>>, String> {
        if let Some(c) = active_constraint {
            return self.prepare_token_mask(c, implicit_thinking).map(Some);
        }
        if should_use_single_tool_stop_mask(has_tools, tool_choice, parallel_tool_calls, false) {
            return Ok(Some(self.prepare_single_tool_stop_mask(implicit_thinking)));
        }
        Ok(None)
    }
}

pub fn build_router_from_state(state: ServeState) -> Router {
    let ops = Arc::clone(&state.ops);
    let router = Router::new()
        .route("/health", get(health_handler))
        .route("/ready", get(ready_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/realtime", get(realtime::realtime_ws_handler))
        .route("/api-ws/v1/realtime", get(realtime::realtime_ws_handler))
        .route(
            "/v1/realtime/sessions",
            post(realtime::realtime_sessions_handler),
        )
        .route("/v1/messages", post(anthropic_messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(status::anthropic_count_tokens_handler),
        )
        .route("/v1/1cat/status", get(status::onecat_status_handler))
        .route(
            "/v1/sm70/acceleration",
            get(status::sm70_acceleration_handler),
        )
        .route("/v1/radix_digest", get(radix_digest_handler))
        .route("/v1/sleep", post(sleep_handler))
        .route("/v1/wake", post(wake_handler))
        .route("/v1/sleep_status", get(sleep_status_handler))
        .route(
            "/v1/load_lora_adapter",
            post(lora_api::load_lora_adapter_handler),
        )
        .route(
            "/v1/unload_lora_adapter",
            post(lora_api::unload_lora_adapter_handler),
        )
        .route("/tokenize", post(tokenize_handler))
        .route("/metrics", get(metrics_handler))
        .with_state(state.clone())
        .merge(pd_api::pd_routes(state.clone()))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state.engine),
            http_admission_middleware,
        ))
        .layer(axum::middleware::from_fn(pd_api::pd_peer_header_middleware));
    apply_ops_layers(router, ops)
}

#[inline]
pub(crate) fn release_admission(ext: Option<axum::Extension<onecat_engine::HttpAdmissionTicket>>) {
    if let Some(axum::Extension(ticket)) = ext {
        ticket.release();
    }
}

async fn http_admission_middleware(
    axum::extract::State(engine): axum::extract::State<Arc<OnecatEngine>>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    if req.method() == axum::http::Method::POST
        && matches!(
            req.uri().path(),
            "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/v1/responses"
        )
    {
        let ticket = engine.begin_http_admission();
        req.extensions_mut().insert(ticket.clone());
        let resp = next.run(req).await;
        ticket.release();
        return resp;
    }
    next.run(req).await
}

pub fn build_router_with_name(engine: Arc<OnecatEngine>, served_name: String) -> Result<Router> {
    let state = ServeState::new(engine, served_name)?;
    Ok(build_router_from_state(state))
}

pub fn build_router(engine: Arc<OnecatEngine>) -> Result<Router> {
    let served_name = engine.served_name();
    build_router_with_name(engine, served_name)
}

/// Launches the HTTP/SSE API server using `engine.served_name()` and default ops settings.
pub async fn serve(engine: Arc<OnecatEngine>, host: &str, port: u16) -> Result<()> {
    serve_with_ops(
        engine,
        ReservedPort::bind(host, port)?,
        ServeOpsConfig::default(),
    )
    .await
}

/// Launches the HTTP/SSE API server with explicit production ops settings.
pub async fn serve_with_ops(
    engine: Arc<OnecatEngine>,
    port: ReservedPort,
    ops_cfg: ServeOpsConfig,
) -> Result<()> {
    let served_name = engine.served_name();
    serve_http_with_ops(engine, served_name, port, ops_cfg).await
}

/// Launches the HTTP/SSE API server with an explicit `served_name` and default ops settings.
pub async fn serve_http(
    engine: Arc<OnecatEngine>,
    served_name: String,
    host: &str,
    port: u16,
) -> Result<()> {
    let port = ReservedPort::bind(host, port)?;
    serve_http_with_ops(engine, served_name, port, ServeOpsConfig::default()).await
}

/// Launches the HTTP/SSE API server with explicit `served_name` and production ops middleware.
pub async fn serve_http_with_ops(
    engine: Arc<OnecatEngine>,
    served_name: String,
    port: ReservedPort,
    ops_cfg: ServeOpsConfig,
) -> Result<()> {
    pd_api::attach_pd_client_if_configured(&engine, &ops_cfg)?;
    let state = ServeState::with_ops(engine, served_name.clone(), ops_cfg)?;
    let ops = Arc::clone(&state.ops);
    let app = build_router_from_state(state);
    let listener = port.listen()?;
    let addr = listener.local_addr()?;
    info!(%addr, model = %served_name, version = env!("CARGO_PKG_VERSION"), "1Cat-vLLM API server listening");
    println!(
        concat!(
            "[1Cat-vLLM ",
            env!("CARGO_PKG_VERSION"),
            " SERVE] listening on http://{} (model={}, endpoints: /health, /ready, /v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/responses, /v1/realtime, /v1/realtime/sessions, /v1/messages, /v1/messages/count_tokens, /v1/1cat/status, /v1/sm70/acceleration, /v1/radix_digest, /v1/sleep, /v1/wake, /v1/sleep_status, /v1/load_lora_adapter, /v1/unload_lora_adapter, /tokenize, /metrics)"
        ),
        addr, served_name
    );
    serve_listener(listener, app, ops).await
}

async fn serve_listener(listener: TcpListener, app: Router, ops: Arc<OpsState>) -> Result<()> {
    // Capture the cause before Axum drops its router (and the last strong engine
    // reference). Probing the weak handle after a normal SIGTERM would look fatal.
    let (failed, mut failure) = tokio::sync::oneshot::channel();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = shutdown_signal_with_drain(Arc::clone(&ops)) => {}
                _ = ops.wait_for_engine_exit() => {
                    tracing::error!("inference coordinator exited unexpectedly; draining for supervisor restart");
                    let _ = failed.send(());
                    ops.begin_drain();
                    ops.wait_for_drain().await;
                }
            }
        })
        .await?;
    if failure.try_recv().is_ok() {
        anyhow::bail!("inference coordinator exited unexpectedly");
    }
    Ok(())
}

pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

async fn health_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        state.ops.set_engine_unavailable(true);
    }
    let stall_limit = Duration::from_secs(
        progress_timeout::ENGINE_STALL_THRESHOLD_SECS.min(state.ops.config.request_timeout_secs),
    );
    let stalled = state.engine.is_stalled(stall_limit);
    let (code, status) = if stalled {
        (StatusCode::SERVICE_UNAVAILABLE, "stalled")
    } else {
        health_status(&state.ops)
    };
    let st = state.engine.stats();
    let plan = state.engine.plan();
    let plan_summary = format!(
        "TP{} {} {} kv={}({} blk) graphs={:?}",
        plan.tp_size,
        plan.sm_version,
        plan.kernels.gemm,
        plan.kernels.kv_codec,
        st.kv_blocks_total,
        state.engine.startup().captured_buckets
    );
    let body = HealthResponse {
        status,
        ready_secs: st.ready_secs,
        model: state.served_name.clone(),
        plan_summary,
        kv_blocks_free: st.kv_blocks_free,
        kv_blocks_total: st.kv_blocks_total,
        running_reqs: st.running_reqs,
        waiting_reqs: st.waiting_reqs,
    };
    (code, Json(body)).into_response()
}

async fn ready_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        state.ops.set_engine_unavailable(true);
    } else {
        state.ops.set_sleeping(state.engine.is_sleeping());
        let stall_limit = Duration::from_secs(
            progress_timeout::ENGINE_STALL_THRESHOLD_SECS
                .min(state.ops.config.request_timeout_secs),
        );
        if state.engine.is_stalled(stall_limit) {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "stalled",
                    "ready": false,
                    "sleeping": false,
                    "model": state.served_name,
                    "inflight": state.ops.inflight(),
                })),
            )
                .into_response();
        }
    }
    ready_response(&state.ops, &state.served_name)
}

struct SleepTransitionGuard(Arc<OpsState>);

impl Drop for SleepTransitionGuard {
    fn drop(&mut self) {
        self.0.set_sleep_in_progress(false);
    }
}

fn map_lifecycle_error(err: &str, default_type: &'static str, action: &str) -> Response {
    if err.contains("lora_in_use:") {
        openai_error(StatusCode::CONFLICT, "lora_in_use", err)
    } else if err.contains("pp_size == 1") || err.contains("only supported") {
        openai_error(StatusCode::NOT_IMPLEMENTED, "not_implemented", err)
    } else if err.contains("unavailable") {
        openai_error(StatusCode::SERVICE_UNAVAILABLE, "engine_unavailable", err)
    } else {
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            default_type,
            format!("failed to {action}: {err}"),
        )
    }
}

async fn sleep_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            "Inference engine is unavailable",
        );
    }
    // Hold `sleep_in_progress` across the entire blocking drain so concurrent `/ready` polls
    // cannot reset `ops.is_sleeping()` back to `false` before `OnecatEngine::sleep()` flips it.
    state.ops.set_sleep_in_progress(true);
    let _transition = SleepTransitionGuard(Arc::clone(&state.ops));
    let engine = Arc::clone(&state.engine);
    match tokio::task::spawn_blocking(move || engine.sleep()).await {
        Ok(Ok(report)) => {
            state.ops.set_sleeping(report.sleeping);
            (StatusCode::OK, Json(report)).into_response()
        }
        Ok(Err(e)) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            map_lifecycle_error(&e.to_string(), "sleep_error", "enter sleep mode")
        }
        Err(e) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "sleep_error",
                format!("sleep task failed: {e}"),
            )
        }
    }
}

async fn wake_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            "Inference engine is unavailable",
        );
    }
    let engine = Arc::clone(&state.engine);
    match tokio::task::spawn_blocking(move || engine.wake()).await {
        Ok(Ok(report)) => {
            state.ops.set_sleeping(report.sleeping);
            (StatusCode::OK, Json(report)).into_response()
        }
        Ok(Err(e)) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            map_lifecycle_error(&e.to_string(), "wake_error", "wake from sleep mode")
        }
        Err(e) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "wake_error",
                format!("wake task failed: {e}"),
            )
        }
    }
}

async fn radix_digest_handler(State(state): State<ServeState>) -> Json<RadixDigestInfo> {
    Json(state.engine.radix_digest_info())
}

async fn sleep_status_handler(State(state): State<ServeState>) -> Response {
    let sleeping = state.engine.is_sleeping();
    state.ops.set_sleeping(sleeping);
    (StatusCode::OK, Json(json!({ "sleeping": sleeping }))).into_response()
}

async fn models_handler(State(state): State<ServeState>) -> Json<ModelListResponse> {
    let max_model_len = state.engine.plan().max_context;
    let adapters = state.engine.list_lora_adapters();
    let mut input_modalities = vec!["text"];
    if state.engine.has_vision_tower() {
        input_modalities.push("image");
    }
    if state.audio_tower.is_some() {
        input_modalities.push("audio");
    }
    let mut data = Vec::with_capacity(1 + adapters.len());
    data.push(ModelCard {
        id: state.served_name.clone(),
        object: "model",
        created: state.created_unix,
        owned_by: "1cat-vllm",
        max_model_len,
        input_modalities: input_modalities.clone(),
    });
    for adapter in adapters {
        data.push(ModelCard {
            id: adapter.name,
            object: "model",
            created: state.created_unix,
            owned_by: "1cat-lora",
            max_model_len,
            input_modalities: input_modalities.clone(),
        });
    }
    Json(ModelListResponse {
        object: "list",
        data,
    })
}

async fn metrics_handler(State(state): State<ServeState>) -> Response {
    let st = state.engine.stats();
    let plan = state.engine.plan();
    let spec = metrics::SpecDecodeMetricInfo {
        method: plan.accel.spec.policy.method(),
        policy: plan.accel.spec.policy.as_str(),
        dynamic: plan.spec_dynamic,
        active: plan.accel.spec.active,
    };
    let moe = metrics::MoeAccelMetricInfo {
        quant: plan.quant_scheme.as_str(),
        policy: plan.accel.moe.policy.as_str(),
        kernel: &plan.kernels.moe,
        active: plan.accel.moe.active,
    };
    let body = metrics::render_prometheus_with_accel(
        &st,
        Some(&state.metrics),
        Some(spec),
        Some(moe),
        &state.served_name,
    );
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

/// Resolves the authoritative architecture/family identifier from `ModelConfig` metadata so
/// known architectures always lock template, reasoning, and tool parsing regardless of
/// `--served-name`, while refining shared runner families (`qwen35_dense` -> `llama`/unknown,
/// `deepseek_v41` -> `deepseek_v32` for explicit V3/V3.2/V4 checkpoints).
pub(crate) fn resolve_arch_family_hint<'a>(
    family_str: &'a str,
    architecture: &'a str,
    model_type: &'a str,
) -> &'a str {
    let arch_l = architecture.trim().to_ascii_lowercase();
    let mtype_l = model_type.trim().to_ascii_lowercase();
    let fam_l = family_str.trim().to_ascii_lowercase();

    if fam_l.contains("deepseek") {
        if is_deepseek_v41_ident(&arch_l) || is_deepseek_v41_ident(&mtype_l) {
            return "deepseek_v41";
        }
        let explicit_non_v41_ds = (arch_l.contains("deepseek") || mtype_l.contains("deepseek"))
            && (arch_l.contains("v3")
                || mtype_l.contains("v3")
                || arch_l.contains("v4")
                || mtype_l.contains("v4")
                || arch_l.contains("v2")
                || mtype_l.contains("v2"));
        if explicit_non_v41_ds {
            return "deepseek_v32";
        }
        return family_str;
    }

    if fam_l == "qwen35_dense" {
        if arch_l.is_empty() && mtype_l.is_empty() {
            return family_str;
        }
        if arch_l.contains("qwen") || mtype_l.contains("qwen") {
            return family_str;
        }
        if arch_l.contains("llama") || mtype_l.contains("llama") {
            return "llama";
        }
        if !model_type.trim().is_empty() {
            return model_type.trim();
        }
        return architecture.trim();
    }

    family_str
}

#[cfg(test)]
mod vision_validation_tests;

#[cfg(test)]
mod family_priority_tests;

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Continuous Batching TP Engine crate.

pub mod engine;
#[cfg(test)]
mod gguf_tokenizer_tests;
mod pd_decode;
mod pd_decode_compiled;
pub mod pd_disagg;
pub mod pd_wire;
pub mod pp_worker;
pub mod prompt_token_cache;
pub mod request;
pub mod scheduler;
pub mod tokenizer;
mod tokenizer_parts;

pub use engine::{
    EngineStats, HttpAdmissionTicket, MfuCounters, OnecatEngine, ResidentKvSummary,
    SpecGpuTimingSample, SpecGpuTimingSummary, SpecRoundSample, SpecSteadySummary,
    SpecTelemetryStats, StartupBreakdown,
};
pub use onecat_kv::L2StateMetrics;
pub use onecat_models::{PleWarmupSnapshot, ple_warmup_status};
pub use onecat_plan::{ModelConfig, ModelFamily, PdRole, SchedulerPolicyConfig};
pub use pd_disagg::PdOrchestrator;
pub use pd_wire::{
    PdBoxFuture, PdHandshakeRequest, PdHandshakeResponse, PdPrefillRequest, PdPrefillResponse,
    PdPrefillTransport, PdReleaseRequest, PdSendRequest, PdSendResponse, PdStatusSnapshot,
    with_preferred_prefill_peer,
};
pub use pp_worker::HybridSuffixStats;
pub use request::{
    CancellationToken, FinishReason, GenerateRequest, GenerationHandle, MAX_TOP_LOGPROBS,
    RequestTelemetry, SamplingParams, TokenLogprobInfo, TokenOutput, TurnStart, VisionImageInput,
};
pub use scheduler::{
    ContinuousScheduler, SchedulePolicy, SchedulerMetricsSnapshot, SchedulerPhase,
    decode_token_with_raw_bytes,
};
pub use tokenizer::{OnecatTokenizer, TekkenTokenizer, TokenizerDecode};

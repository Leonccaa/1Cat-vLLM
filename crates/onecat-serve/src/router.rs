// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — SGLang-style Prefix-Aware DP Load Balancer (`onecat router`).

use std::cmp::Reverse;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

use anyhow::{Result, bail};
use axum::http::HeaderMap;
use onecat_engine::{ModelFamily, OnecatTokenizer};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::chat_template::ChatTemplateRenderer;
use crate::ops_middleware::{DEFAULT_MAX_BODY_BYTES, DEFAULT_REQUEST_TIMEOUT_SECS};
use crate::router_hash::{
    RoutingRequestPlan, SessionAffinityKey, SessionAffinityTable, extract_session_affinity,
    hash_token_blocks_aligned,
};
use crate::router_prompt::{
    extract_requested_model, extract_router_prompt_tokens, load_router_onecat_tokenizer,
};

#[path = "router_admin.rs"]
mod router_admin;
#[path = "router_slot.rs"]
mod router_slot;

pub use crate::router_hash::{
    DEFAULT_TOKEN_BLOCK_SIZE, HASH_KIND_BYTE_CHUNK, HASH_KIND_TOKEN_CHAIN, chunk_hash_bytes,
    extract_canonical_prompt_text, extract_prefix_chunks, extract_session_affinity_key,
    extract_token_prefix_hashes, extract_token_prefix_hashes_with_renderer,
    hash_token_blocks_chain, load_router_chat_renderer, load_router_tokenizer,
};
pub use crate::router_proxy::{
    build_dp_router, poll_radix_digests_once, spawn_radix_digest_heartbeat,
    spawn_radix_digest_heartbeat_with_interval,
};
pub use router_admin::{
    KV_PRESSURE_ELEVATED_WATERMARK, KV_PRESSURE_HIGH_WATERMARK, WorkerAddError, WorkerAdminInfo,
    WorkerRemoveError, WorkerRemoveOutcome, WorkerTelemetry, compute_kv_load_score,
    normalize_and_validate_worker_url, parse_worker_status_json, serve_router,
};
pub(crate) use router_admin::{
    add_worker_handler, delete_worker_handler, list_workers_handler, render_pd_router_prometheus,
    router_shutdown_signal,
};
pub use router_slot::{SelectedWorker, WorkerInflightGuard, WorkerSlot};

fn lock_read<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn lock_write<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Soft sticky-session score bonus (~3 in-flight requests) so `load = 1` does not break warm
/// Agent affinity while still yielding to `KV >= 90%` spillover and `balance_threshold`.
const STICKY_SESSION_SCORE_BONUS: i64 = 150_000;
/// Default interval (in ms) for polling `GET /v1/radix_digest` from every healthy worker.
pub const RADIX_DIGEST_HEARTBEAT_MS: u64 = 500;

/// Authoritative L1+L2 hot prefix hash digest reported by a worker's `GET /v1/radix_digest`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadixDigestResponse {
    pub worker_id: String,
    pub block_size: usize,
    #[serde(default)]
    pub hash_kind: String,
    pub l1_blocks: usize,
    pub l2_blocks: usize,
    pub hot_hashes: Vec<u64>,
    #[serde(default)]
    pub uses_shifted_mtp_prefix: bool,
    #[serde(default)]
    pub lora_prefix_seeds: HashMap<String, u64>,
}

/// Configuration for the prefix-aware DP router (`onecat router`).
#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub workers: Vec<String>,
    pub prefill_workers: Vec<String>,
    pub decode_workers: Vec<String>,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub tokenizer_path: Option<PathBuf>,
    pub health_interval_secs: u64,
    pub balance_threshold: usize,
    pub max_body_bytes: usize,
    pub request_timeout_secs: u64,
    pub fail_threshold: u32,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            workers: Vec::new(),
            prefill_workers: Vec::new(),
            decode_workers: Vec::new(),
            host: "0.0.0.0".to_string(),
            port: 18000,
            api_key: None,
            tokenizer_path: None,
            health_interval_secs: 5,
            balance_threshold: 4,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            request_timeout_secs: DEFAULT_REQUEST_TIMEOUT_SECS,
            fail_threshold: 3,
        }
    }
}

/// SGLang-style Prefix-Aware & KV-Load-Aware Data-Parallel Router unifying multiple 1Cat-vLLM nodes.
pub struct PrefixAwareRouter {
    config: RouterConfig,
    tokenizer: Option<Arc<OnecatTokenizer>>,
    chat_renderer: Option<Arc<ChatTemplateRenderer>>,
    model_family: Option<ModelFamily>,
    session_affinity: Mutex<SessionAffinityTable>,
    hash_kind: &'static str,
    token_block_size: AtomicUsize,
    uses_shifted_mtp_prefix: AtomicBool,
    workers: Arc<RwLock<Vec<Arc<WorkerSlot>>>>,
    client: reqwest::Client,
    requests_total: AtomicU64,
    rejected_503: AtomicU64,
    draining: AtomicBool,
    force_shutdown_tx: watch::Sender<bool>,
}

impl PrefixAwareRouter {
    pub fn new(config: RouterConfig) -> Result<Arc<Self>> {
        let (tokenizer, chat_renderer, model_family) = match config.tokenizer_path.as_deref() {
            Some(path) => {
                let (tok, fam) = load_router_onecat_tokenizer(path)?;
                let renderer = load_router_chat_renderer(path, &tok.added_tokens())
                    .map_err(anyhow::Error::msg)?;
                (Some(tok), renderer, fam)
            }
            None => (None, None, None),
        };
        Self::build(config, tokenizer, chat_renderer, model_family)
    }

    pub fn with_tokenizer(config: RouterConfig, tokenizer: Arc<Tokenizer>) -> Result<Arc<Self>> {
        Self::build(
            config,
            Some(Arc::new(OnecatTokenizer::from_hf_arc(tokenizer))),
            None,
            None,
        )
    }

    pub fn with_tokenizer_and_renderer(
        config: RouterConfig,
        tokenizer: Arc<Tokenizer>,
        chat_renderer: Arc<ChatTemplateRenderer>,
    ) -> Result<Arc<Self>> {
        Self::build(
            config,
            Some(Arc::new(OnecatTokenizer::from_hf_arc(tokenizer))),
            Some(chat_renderer),
            None,
        )
    }

    pub fn with_onecat_tokenizer_renderer_and_family(
        config: RouterConfig,
        tokenizer: Arc<OnecatTokenizer>,
        chat_renderer: Option<Arc<ChatTemplateRenderer>>,
        model_family: Option<ModelFamily>,
    ) -> Result<Arc<Self>> {
        Self::build(config, Some(tokenizer), chat_renderer, model_family)
    }

    fn build(
        mut config: RouterConfig,
        tokenizer: Option<Arc<OnecatTokenizer>>,
        chat_renderer: Option<Arc<ChatTemplateRenderer>>,
        model_family: Option<ModelFamily>,
    ) -> Result<Arc<Self>> {
        config.api_key = config.api_key.filter(|s| !s.trim().is_empty());
        let urls: Vec<String> = config
            .workers
            .iter()
            .filter(|u| !u.trim().is_empty())
            .map(|u| normalize_and_validate_worker_url(u).map_err(anyhow::Error::msg))
            .collect::<Result<_>>()?;
        if urls.is_empty() {
            bail!("PrefixAwareRouter requires at least one worker URL (--workers)");
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .tcp_keepalive(Duration::from_secs(30))
            .pool_max_idle_per_host(64)
            .build()?;
        let hash_kind = if tokenizer.is_some() {
            HASH_KIND_TOKEN_CHAIN
        } else {
            HASH_KIND_BYTE_CHUNK
        };
        let workers: Vec<Arc<WorkerSlot>> = urls
            .into_iter()
            .map(|u| Arc::new(WorkerSlot::new(u, hash_kind)))
            .collect();
        let (force_shutdown_tx, _) = watch::channel(false);
        Ok(Arc::new(Self {
            config,
            tokenizer,
            chat_renderer,
            model_family,
            session_affinity: Mutex::new(SessionAffinityTable::default()),
            hash_kind,
            token_block_size: AtomicUsize::new(DEFAULT_TOKEN_BLOCK_SIZE),
            uses_shifted_mtp_prefix: AtomicBool::new(false),
            workers: Arc::new(RwLock::new(workers)),
            client,
            requests_total: AtomicU64::new(0),
            rejected_503: AtomicU64::new(0),
            draining: AtomicBool::new(false),
            force_shutdown_tx,
        }))
    }

    pub fn subscribe_force_shutdown(&self) -> watch::Receiver<bool> {
        self.force_shutdown_tx.subscribe()
    }

    pub fn trigger_force_shutdown(&self) {
        let _ = self.force_shutdown_tx.send(true);
    }

    pub fn total_in_flight(&self) -> usize {
        lock_read(&self.workers).iter().map(|w| w.in_flight()).sum()
    }

    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    pub fn hash_kind(&self) -> &'static str {
        self.hash_kind
    }

    pub fn token_block_size(&self) -> usize {
        self.token_block_size.load(Ordering::Acquire)
    }

    pub fn uses_shifted_mtp_prefix(&self) -> bool {
        self.uses_shifted_mtp_prefix.load(Ordering::Acquire)
    }

    pub fn extract_request_hashes(&self, body: &[u8]) -> Vec<u64> {
        if let Some(ref tok) = self.tokenizer {
            let Some(tokens) = extract_router_prompt_tokens(
                tok,
                self.chat_renderer.as_deref(),
                self.model_family,
                body,
            ) else {
                return Vec::new();
            };
            hash_token_blocks_aligned(
                &tokens,
                self.token_block_size(),
                self.uses_shifted_mtp_prefix(),
                0,
            )
        } else {
            extract_prefix_chunks(body)
        }
    }

    pub(crate) fn prepare_routing_plan(
        &self,
        headers: &HeaderMap,
        body: &[u8],
    ) -> RoutingRequestPlan {
        let session = extract_session_affinity(headers, body);
        let model = extract_requested_model(body);
        if let Some(ref tok) = self.tokenizer {
            let tokens = extract_router_prompt_tokens(
                tok,
                self.chat_renderer.as_deref(),
                self.model_family,
                body,
            );
            let chunks = tokens.as_deref().map_or_else(Vec::new, |t| {
                hash_token_blocks_aligned(
                    t,
                    self.token_block_size(),
                    self.uses_shifted_mtp_prefix(),
                    0,
                )
            });
            RoutingRequestPlan {
                chunks,
                tokens,
                model,
                session,
            }
        } else {
            RoutingRequestPlan {
                chunks: extract_prefix_chunks(body),
                tokens: None,
                model,
                session,
            }
        }
    }

    pub fn record_session_affinity(&self, session_key: Option<u64>, worker_url: &str) {
        if let Some(key) = session_key
            && let Ok(mut table) = self.session_affinity.lock()
        {
            table.record(key, worker_url);
        }
    }

    pub fn commit_worker_prefix(&self, idx: usize, chunks: &[u64]) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            w.record_prefix(chunks);
        }
    }

    pub fn workers(&self) -> Vec<Arc<WorkerSlot>> {
        lock_read(&self.workers).clone()
    }

    pub(crate) fn client(&self) -> &reqwest::Client {
        &self.client
    }

    pub(crate) fn requests_total(&self) -> &AtomicU64 {
        &self.requests_total
    }

    pub(crate) fn record_rejected_503(&self) {
        self.rejected_503.fetch_add(1, Ordering::Relaxed);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub(crate) fn set_draining(&self, draining: bool) {
        self.draining.store(draining, Ordering::Release);
    }

    pub fn worker_count(&self) -> usize {
        lock_read(&self.workers).len()
    }

    pub fn healthy_worker_count(&self) -> usize {
        lock_read(&self.workers)
            .iter()
            .filter(|w| w.is_healthy() && !w.is_draining())
            .count()
    }

    pub fn set_worker_healthy(&self, idx: usize, healthy: bool) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            w.healthy.store(healthy, Ordering::Release);
            if healthy {
                w.consecutive_failures.store(0, Ordering::Release);
            }
        }
    }

    pub fn update_worker_telemetry(&self, idx: usize, telemetry: WorkerTelemetry) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            w.update_telemetry(telemetry);
        }
    }

    pub fn update_worker_telemetry_by_url(&self, url: &str, telemetry: WorkerTelemetry) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.iter().find(|w| w.url == url) {
            w.update_telemetry(telemetry);
        }
    }

    fn apply_digest_to_slot(&self, w: &WorkerSlot, digest: RadixDigestResponse) {
        if self.hash_kind == HASH_KIND_TOKEN_CHAIN && digest.hash_kind == HASH_KIND_TOKEN_CHAIN {
            if digest.block_size > 0 {
                self.token_block_size
                    .store(digest.block_size, Ordering::Release);
            }
            self.uses_shifted_mtp_prefix
                .store(digest.uses_shifted_mtp_prefix, Ordering::Release);
        }
        w.apply_radix_digest(digest);
    }

    pub fn apply_worker_radix_digest(&self, idx: usize, digest: RadixDigestResponse) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            self.apply_digest_to_slot(w, digest);
        }
    }

    pub fn apply_worker_radix_digest_by_url(&self, url: &str, digest: RadixDigestResponse) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.iter().find(|w| w.url == url) {
            self.apply_digest_to_slot(w, digest);
        }
    }

    pub async fn poll_radix_digests_once(&self) {
        poll_radix_digests_once(self).await;
    }

    pub fn record_probe_for_worker(&self, w: &WorkerSlot, ok: bool, draining_503: bool) {
        if ok {
            let was_unhealthy = !w.healthy.swap(true, Ordering::AcqRel);
            w.consecutive_failures.store(0, Ordering::Release);
            if was_unhealthy {
                info!(worker = %w.url, "worker recovered and marked healthy");
            }
            return;
        }
        if draining_503 {
            if w.healthy.swap(false, Ordering::AcqRel) {
                warn!(worker = %w.url, "worker reported 503 draining; removed from rotation");
            }
            return;
        }
        let fails = w.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        if fails >= self.config.fail_threshold.max(1) && w.healthy.swap(false, Ordering::AcqRel) {
            warn!(worker = %w.url, fails, "circuit breaker tripped; worker marked unhealthy");
        }
    }

    pub fn record_probe_result(&self, idx: usize, ok: bool, draining_503: bool) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            self.record_probe_for_worker(w, ok, draining_503);
        }
    }

    pub fn select_worker(&self, chunks: &[u64], exclude: &[usize]) -> Option<SelectedWorker> {
        let plan = RoutingRequestPlan {
            chunks: chunks.to_vec(),
            ..Default::default()
        };
        self.select_worker_filtered(&plan, None, false, |idx, _| !exclude.contains(&idx))
    }

    pub fn select_worker_excluding_urls(
        &self,
        chunks: &[u64],
        exclude_urls: &[String],
    ) -> Option<SelectedWorker> {
        self.select_worker_with_session(chunks, None, exclude_urls)
    }

    pub fn select_worker_with_session(
        &self,
        chunks: &[u64],
        session_key: Option<u64>,
        exclude_urls: &[String],
    ) -> Option<SelectedWorker> {
        let plan = RoutingRequestPlan {
            chunks: chunks.to_vec(),
            session: session_key.map(|key| SessionAffinityKey {
                key,
                stateful: false,
            }),
            ..Default::default()
        };
        self.select_worker_for_plan(&plan, exclude_urls)
    }

    pub(crate) fn select_worker_for_plan(
        &self,
        plan: &RoutingRequestPlan,
        exclude_urls: &[String],
    ) -> Option<SelectedWorker> {
        let sticky_url = plan.session.and_then(|sk| {
            self.session_affinity
                .lock()
                .ok()
                .and_then(|mut t| t.get(sk.key))
        });
        let stateful = plan.session.is_some_and(|sk| sk.stateful);
        self.select_worker_filtered(plan, sticky_url.as_deref(), stateful, |_, w| {
            !exclude_urls.iter().any(|u| u == &w.url)
        })
    }

    fn select_worker_filtered<P>(
        &self,
        plan: &RoutingRequestPlan,
        sticky_url: Option<&str>,
        stateful_sticky: bool,
        allow: P,
    ) -> Option<SelectedWorker>
    where
        P: Fn(usize, &WorkerSlot) -> bool,
    {
        let pool = lock_read(&self.workers);
        let candidates: Vec<(usize, usize, f64, u64)> = pool
            .iter()
            .enumerate()
            .filter(|(idx, w)| w.is_healthy() && !w.is_draining() && allow(*idx, w))
            .map(|(idx, w)| {
                (
                    idx,
                    w.effective_load(),
                    w.kv_usage_ratio(),
                    w.total_routed(),
                )
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }

        let block_size = self.token_block_size();
        let shifted = self.uses_shifted_mtp_prefix();
        let min_load = candidates.iter().map(|c| c.1).min().unwrap_or(0);
        let max_load = candidates.iter().map(|c| c.1).max().unwrap_or(0);
        let imbalanced = max_load.saturating_sub(min_load) > self.config.balance_threshold;

        #[derive(Clone, Copy)]
        struct CandidateScore {
            idx: usize,
            matched: usize,
            denom: usize,
            score: i64,
            kv_saturated: bool,
            hard_pin: bool,
            sticky_hit: bool,
            load: usize,
            routed: u64,
        }
        let mut best: Option<CandidateScore> = None;
        for (idx, load, kv, routed) in candidates {
            let (matched, denom) = pool[idx].prefix_match_plan(
                &plan.chunks,
                plan.tokens.as_deref(),
                plan.model.as_deref(),
                block_size,
                shifted,
            );
            let match_ratio = if denom == 0 {
                0.0
            } else {
                matched as f64 / denom as f64
            };
            let kv_saturated = kv >= KV_PRESSURE_HIGH_WATERMARK;
            let url_matches = sticky_url == Some(pool[idx].url.as_str());
            let hard_pin = stateful_sticky && url_matches;
            let sticky_hit = !kv_saturated && url_matches;
            let base_score = compute_kv_load_score(match_ratio, load, kv);
            let score = if sticky_hit {
                base_score.saturating_add(STICKY_SESSION_SCORE_BONUS)
            } else {
                base_score
            };
            let cand = CandidateScore {
                idx,
                matched,
                denom,
                score,
                kv_saturated,
                hard_pin,
                sticky_hit,
                load,
                routed,
            };
            let better = match best {
                None => true,
                Some(b) => {
                    if cand.hard_pin != b.hard_pin {
                        cand.hard_pin
                    } else if imbalanced {
                        (
                            !cand.kv_saturated,
                            Reverse(cand.load),
                            cand.score,
                            cand.matched,
                            cand.sticky_hit,
                            Reverse(cand.routed),
                            Reverse(cand.idx),
                        ) > (
                            !b.kv_saturated,
                            Reverse(b.load),
                            b.score,
                            b.matched,
                            b.sticky_hit,
                            Reverse(b.routed),
                            Reverse(b.idx),
                        )
                    } else {
                        (
                            cand.score,
                            cand.matched,
                            cand.sticky_hit,
                            Reverse(cand.load),
                            Reverse(cand.routed),
                            Reverse(cand.idx),
                        ) > (
                            b.score,
                            b.matched,
                            b.sticky_hit,
                            Reverse(b.load),
                            Reverse(b.routed),
                            Reverse(b.idx),
                        )
                    }
                }
            };
            if better {
                best = Some(cand);
            }
        }

        let best = best?;
        let (idx, matched, denom) = (best.idx, best.matched, best.denom);
        let worker = Arc::clone(&pool[idx]);
        worker.in_flight.fetch_add(1, Ordering::SeqCst);
        worker.total_routed.fetch_add(1, Ordering::Relaxed);
        if matched > 0 {
            worker.prefix_hits.fetch_add(1, Ordering::Relaxed);
        }
        drop(pool);
        let match_ratio = if denom == 0 {
            0.0
        } else {
            matched as f64 / denom as f64
        };
        Some(SelectedWorker {
            index: idx,
            matched_chunks: matched,
            match_ratio,
            guard: WorkerInflightGuard {
                worker,
                pool: Arc::clone(&self.workers),
            },
        })
    }
}

#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "router_admin_tests.rs"]
mod admin_tests;

#[cfg(test)]
#[path = "router_wave6d_tests.rs"]
mod wave6d_tests;

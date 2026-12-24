// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Progress-aware idle request timeouts (#1979) and SSE proxy-unbuffering headers (#1948).

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::{HeaderName, HeaderValue, header};
use axum::response::Response;
use onecat_engine::{FinishReason, GenerationHandle, OnecatEngine, TokenOutput};

use crate::metrics::ActiveRequestGuard;
use crate::openai::openai_prompt::{openai_finish_reason_error, openai_stream_eof_error};
use crate::ops_middleware::gateway_timeout_error;
use crate::otel::ActiveRequestSpan;

static X_ACCEL_BUFFERING: HeaderName = HeaderName::from_static("x-accel-buffering");

/// Maximum poll slice before checking whether the engine's step counter advanced.
const PROGRESS_CHECK_SLICE: Duration = Duration::from_secs(15);

/// Engine stall threshold for `/health` and `/ready` degraded-probe reporting (#2122/#2039).
pub(crate) const ENGINE_STALL_THRESHOLD_SECS: u64 = 180;

/// Monotonic progress probe (typically `|| engine.step_progress_counter()`).
pub(crate) type ProgressProbe = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Builds a lightweight [`ProgressProbe`] bound to `engine`.
pub(crate) fn engine_progress_probe(engine: &Arc<OnecatEngine>) -> ProgressProbe {
    let engine = Arc::clone(engine);
    Arc::new(move || engine.step_progress_counter())
}

/// Awaits `fut` using `idle_timeout` as a progress-aware stall ceiling rather than a fixed
/// wall-clock deadline from request submission (#1979):
/// - While `progress()` advances (e.g. 700K–1M long-context chunked prefill or long reasoning),
///   the stall timer refreshes automatically so productive work is never killed mid-flight.
/// - If `progress()` makes zero progress for `idle_timeout`, returns `Err(())`.
pub(crate) async fn timeout_with_progress<F, P>(
    idle_timeout: Duration,
    progress: P,
    fut: F,
) -> Result<F::Output, ()>
where
    F: Future,
    P: Fn() -> u64,
{
    let slice = idle_timeout
        .min(PROGRESS_CHECK_SLICE)
        .max(Duration::from_millis(5));
    let started_at = Instant::now();
    let max_wall = idle_timeout.saturating_mul(6);
    let mut last_step = progress();
    let mut stall_since = Instant::now();
    tokio::pin!(fut);
    loop {
        let idle_rem = idle_timeout.saturating_sub(stall_since.elapsed());
        let wall_rem = max_wall.saturating_sub(started_at.elapsed());
        let remaining = idle_rem.min(wall_rem);
        if remaining.is_zero() {
            return Err(());
        }
        match tokio::time::timeout(slice.min(remaining), &mut fut).await {
            Ok(val) => return Ok(val),
            Err(_) => {
                if started_at.elapsed() >= max_wall {
                    return Err(());
                }
                let cur = progress();
                if cur != last_step {
                    last_step = cur;
                    stall_since = Instant::now();
                } else if stall_since.elapsed() >= idle_timeout {
                    return Err(());
                }
            }
        }
    }
}

/// Awaits the next token from `handle` with progress-aware stall timeout semantics.
pub(crate) async fn next_token_with_progress<P>(
    handle: &mut GenerationHandle,
    idle_timeout: Duration,
    progress: P,
) -> Result<Option<TokenOutput>, ()>
where
    P: Fn() -> u64,
{
    timeout_with_progress(idle_timeout, progress, handle.next_token()).await
}

/// Attaches standard anti-buffering headers (`Cache-Control: no-cache, no-transform` and
/// `X-Accel-Buffering: no`) to SSE responses so reverse proxies (nginx, Envoy, k3s ingress)
/// flush each token chunk incrementally instead of coalescing the stream into a burst (#1948).
pub(crate) fn with_sse_headers(mut resp: Response) -> Response {
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    resp.headers_mut()
        .insert(X_ACCEL_BUFFERING.clone(), HeaderValue::from_static("no"));
    resp
}

pub(crate) struct CollectedResponse {
    pub full_text: String,
    pub finish: FinishReason,
    pub matched_stop: Option<String>,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

#[cfg(test)]
pub(crate) async fn collect_responses_nonstream(
    handle: GenerationHandle,
    guard: ActiveRequestGuard,
    span: &ActiveRequestSpan,
    prompt_len: usize,
    t_submit: Instant,
    timeout: (Duration, u64),
) -> Result<(ActiveRequestGuard, CollectedResponse), Box<Response>> {
    collect_responses_nonstream_with_progress(
        handle,
        guard,
        span,
        prompt_len,
        t_submit,
        timeout,
        Arc::new(|| 0),
    )
    .await
}

pub(crate) async fn collect_responses_nonstream_with_progress(
    mut handle: GenerationHandle,
    guard: ActiveRequestGuard,
    span: &ActiveRequestSpan,
    prompt_len: usize,
    t_submit: Instant,
    timeout: (Duration, u64),
    progress: ProgressProbe,
) -> Result<(ActiveRequestGuard, CollectedResponse), Box<Response>> {
    let mut full_text = String::new();
    let mut finish: Option<FinishReason> = None;
    let mut matched_stop: Option<String> = None;
    let mut completion_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut first_tok_t: Option<Instant> = None;
    let mut last_tok_t: Option<Instant> = None;

    let collect_res = timeout_with_progress(timeout.0, move || progress(), async {
        while let Some(tok) = handle.next_token().await {
            let now = Instant::now();
            match last_tok_t {
                None => {
                    first_tok_t = Some(now);
                    let ttft = now.duration_since(t_submit);
                    guard.metrics().observe_ttft(ttft);
                    span.record_prefill(ttft);
                }
                Some(prev) => {
                    let tpot = now.duration_since(prev);
                    guard.metrics().observe_tpot(tpot);
                    span.record_decode(tpot);
                }
            }
            last_tok_t = Some(now);
            cached_tokens = cached_tokens.max(tok.cached_tokens);
            full_text.push_str(&tok.text_delta);
            completion_tokens = tok.completion_tokens;
            if tok.matched_stop.is_some() {
                matched_stop = tok.matched_stop;
            }
            if let Some(fr) = tok.finish_reason {
                finish = Some(fr);
                break;
            }
        }
    })
    .await;

    if collect_res.is_err() {
        handle.cancel();
        span.record_tokens(prompt_len, completion_tokens);
        guard.metrics().record_tokens(prompt_len, completion_tokens);
        guard.finish_err();
        return Err(Box::new(gateway_timeout_error(timeout.1)));
    }

    let Some(finish) = finish else {
        return Err(Box::new(openai_stream_eof_error(
            guard,
            span,
            prompt_len,
            completion_tokens,
        )));
    };
    if finish.is_error() {
        return Err(Box::new(openai_finish_reason_error(
            finish,
            guard,
            span,
            prompt_len,
            completion_tokens,
        )));
    }

    if let Some(ft) = first_tok_t {
        let pf = ft.duration_since(t_submit);
        let dec = last_tok_t.map_or(Duration::ZERO, |lt| lt.saturating_duration_since(ft));
        guard.metrics().record_request_timing(pf, dec);
    }
    span.record_tokens(prompt_len, completion_tokens);
    guard.metrics().record_tokens(prompt_len, completion_tokens);
    Ok((
        guard,
        CollectedResponse {
            full_text,
            finish,
            matched_stop,
            completion_tokens,
            cached_tokens,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[tokio::test]
    async fn progress_timeout_survives_active_prefill_past_single_window() {
        let step = Arc::new(AtomicU64::new(1));
        let step_bg = Arc::clone(&step);
        let ticker = tokio::spawn(async move {
            for _ in 0..8 {
                tokio::time::sleep(Duration::from_millis(12)).await;
                step_bg.fetch_add(1, Ordering::Release);
            }
        });
        let res = timeout_with_progress(
            Duration::from_millis(45),
            || step.load(Ordering::Acquire),
            async {
                tokio::time::sleep(Duration::from_millis(85)).await;
                42usize
            },
        )
        .await;
        let _ = ticker.await;
        assert_eq!(res, Ok(42));
    }

    #[tokio::test]
    async fn progress_timeout_fires_when_engine_is_stalled() {
        let step = Arc::new(AtomicU64::new(7));
        let res = timeout_with_progress(
            Duration::from_millis(35),
            || step.load(Ordering::Acquire),
            std::future::pending::<()>(),
        )
        .await;
        assert_eq!(res, Err(()));
    }
}

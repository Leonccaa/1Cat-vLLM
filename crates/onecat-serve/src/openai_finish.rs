// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! How a handler ends a request: the metrics of a reply sent in one piece, and a rejected request.

use std::time::Instant;

use axum::http::StatusCode;
use axum::response::Response;

use crate::metrics::ActiveRequestGuard;
use crate::openai_types::openai_error;
use crate::otel::ActiveRequestSpan;

pub(super) fn finish_nonstream_metrics(
    guard: &ActiveRequestGuard,
    span: &ActiveRequestSpan,
    t_submit: Instant,
    timing: (Option<Instant>, Option<Instant>),
    prompt_len: usize,
    total_completion: usize,
) {
    if let Some(ft) = timing.0 {
        let pf = ft.duration_since(t_submit);
        span.record_prefill(pf);
        let dec = timing
            .1
            .filter(|&lt| lt >= ft)
            .map_or(std::time::Duration::ZERO, |lt| lt.duration_since(ft));
        if !dec.is_zero() {
            span.record_decode(dec);
        }
        guard.metrics().record_request_timing(pf, dec);
    }
    span.record_tokens(prompt_len, total_completion);
    guard.metrics().record_tokens(prompt_len, total_completion);
}

pub(super) fn bad_request(guard: ActiveRequestGuard, msg: impl Into<String>) -> Response {
    guard.finish_err();
    openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Bounded `Content-Encoding: gzip` / `x-gzip` request body decompression.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::io::Read;

use axum::body::{Body, Bytes};
use axum::extract::Request;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use flate2::read::GzDecoder;

use crate::anthropic::anthropic_error;
use crate::openai_types::openai_error;

/// Returns `true` when `Content-Encoding` is `gzip` or `x-gzip` (case-insensitive).
pub(crate) fn is_gzip_content_encoding(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            let trimmed = raw.trim();
            trimmed.eq_ignore_ascii_case("gzip") || trimmed.eq_ignore_ascii_case("x-gzip")
        })
}

fn format_gzip_error(anthropic: bool, status: StatusCode, msg: String) -> Response {
    if anthropic {
        anthropic_error(status, "invalid_request_error", msg)
    } else {
        openai_error(status, "invalid_request_error", msg)
    }
}

fn gunzip_bounded(
    compressed: &[u8],
    max_body: usize,
    anthropic: bool,
) -> Result<Vec<u8>, Response> {
    let limit = (max_body as u64).saturating_add(1);
    let mut decoder = GzDecoder::new(compressed).take(limit);
    let mut decompressed = Vec::new();
    if let Err(e) = decoder.read_to_end(&mut decompressed) {
        return Err(format_gzip_error(
            anthropic,
            StatusCode::BAD_REQUEST,
            format!("invalid gzip request body: {e}"),
        ));
    }
    if decompressed.len() > max_body {
        return Err(format_gzip_error(
            anthropic,
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("decompressed request body exceeds maximum size of {max_body} bytes"),
        ));
    }
    Ok(decompressed)
}

fn strip_encoding_and_update_len(headers: &mut HeaderMap, new_len: usize) {
    headers.remove(header::CONTENT_ENCODING);
    headers.remove(header::CONTENT_LENGTH);
    if let Ok(hv) = HeaderValue::from_str(&new_len.to_string()) {
        headers.insert(header::CONTENT_LENGTH, hv);
    }
}

/// Decompresses an Axum `Request` in place when `Content-Encoding` is `gzip`/`x-gzip`, enforcing
/// `max_body` on both compressed and decompressed payload sizes (413 on overflow, 400 on corrupt
/// gzip). Strips `Content-Encoding` and updates `Content-Length` before forwarding downstream.
pub(crate) async fn decompress_request_if_gzip(
    req: Request,
    max_body: usize,
) -> Result<Request, Response> {
    if !is_gzip_content_encoding(req.headers()) {
        return Ok(req);
    }
    let anthropic = req.uri().path().starts_with("/v1/messages");
    let (mut parts, body) = req.into_parts();
    let compressed = axum::body::to_bytes(body, max_body).await.map_err(|e| {
        format_gzip_error(
            anthropic,
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("failed to read gzip request body: {e}"),
        )
    })?;
    let decompressed = gunzip_bounded(&compressed, max_body, anthropic)?;
    strip_encoding_and_update_len(&mut parts.headers, decompressed.len());
    Ok(Request::from_parts(parts, Body::from(decompressed)))
}

/// Decompresses already-buffered request bytes in place when `Content-Encoding` is `gzip`/`x-gzip`
/// (used by DP and PD routers before JSON prefix-routing inspection).
pub(crate) fn decompress_bytes_if_gzip(
    headers: &mut HeaderMap,
    body: Bytes,
    max_body: usize,
    anthropic: bool,
) -> Result<Bytes, Response> {
    if !is_gzip_content_encoding(headers) {
        return Ok(body);
    }
    let decompressed = gunzip_bounded(&body, max_body, anthropic)?;
    strip_encoding_and_update_len(headers, decompressed.len());
    Ok(Bytes::from(decompressed))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::Arc;

    use axum::Json;
    use axum::Router;
    use axum::routing::post;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;
    use crate::json_extract::ApiJson;
    use crate::metrics::ServeMetrics;
    use crate::ops_middleware::{OpsState, ServeOpsConfig, apply_ops_layers};

    fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    fn test_echo_app(max_body_bytes: usize) -> Router {
        let ops = Arc::new(OpsState::new(
            ServeOpsConfig {
                max_body_bytes,
                ..Default::default()
            },
            Arc::new(ServeMetrics::new()),
        ));
        let router = Router::new()
            .route(
                "/v1/chat/completions",
                post(|ApiJson(val): ApiJson<Value>| async move { (StatusCode::OK, Json(val)) }),
            )
            .route(
                "/v1/messages",
                post(|ApiJson(val): ApiJson<Value>| async move { (StatusCode::OK, Json(val)) }),
            );
        apply_ops_layers(router, ops)
    }

    #[tokio::test]
    async fn gzip_and_x_gzip_requests_decompress_and_strip_encoding_headers() {
        let app = test_echo_app(4096);
        let payload = br#"{"model":"qwen4","messages":[{"role":"user","content":"hello"}]}"#;
        let gz = gzip_bytes(payload);

        for enc in ["gzip", "GZIP", " x-gzip "] {
            let req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::CONTENT_ENCODING, enc)
                .body(Body::from(gz.clone()))
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "encoding={enc:?}");
            let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
            let parsed: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(parsed["model"], "qwen4");
            assert_eq!(parsed["messages"][0]["content"], "hello");
        }
    }

    #[tokio::test]
    async fn invalid_gzip_returns_400_bad_request() {
        let app = test_echo_app(4096);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_ENCODING, "gzip")
            .body(Body::from(Bytes::from_static(b"not-a-valid-gzip-stream")))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["error"]["type"], "invalid_request_error");

        // Anthropic endpoint returns standard Anthropic error envelope on corrupt gzip.
        let anth_req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_ENCODING, "gzip")
            .body(Body::from(Bytes::from_static(b"corrupt")))
            .unwrap();
        let anth_resp = app.oneshot(anth_req).await.unwrap();
        assert_eq!(anth_resp.status(), StatusCode::BAD_REQUEST);
        let anth_body = axum::body::to_bytes(anth_resp.into_body(), 4096)
            .await
            .unwrap();
        let anth_val: Value = serde_json::from_slice(&anth_body).unwrap();
        assert_eq!(anth_val["type"], "error");
        assert_eq!(anth_val["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn zip_bomb_exceeding_max_body_returns_413_payload_too_large() {
        // 16 KiB of zeros compresses to < 64 bytes, well below 1024-byte compressed limit,
        // but exceeds the 1024-byte decompressed cap -> 413.
        let app = test_echo_app(1024);
        let bomb = gzip_bytes(&vec![b'A'; 16 * 1024]);
        assert!(bomb.len() < 1024);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_ENCODING, "gzip")
            .body(Body::from(bomb))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn uncompressed_passthrough_and_router_bytes_helper() {
        let app = test_echo_app(4096);
        let raw = br#"{"ok":true}"#;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(Bytes::from_static(raw)))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({"ok": true})
        );

        // Direct bytes helper used by router_proxy / router_pd.
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("10"));
        let gz = Bytes::from(gzip_bytes(raw));
        let out = decompress_bytes_if_gzip(&mut headers, gz, 4096, false).unwrap();
        assert_eq!(out.as_ref(), raw);
        assert!(!headers.contains_key(header::CONTENT_ENCODING));
        assert_eq!(
            headers
                .get(header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok()),
            Some("11")
        );

        // Uncompressed bytes pass through untouched.
        let plain_out =
            decompress_bytes_if_gzip(&mut headers, Bytes::from_static(raw), 4096, false).unwrap();
        assert_eq!(plain_out.as_ref(), raw);
    }
}

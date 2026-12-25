// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Forced shutdown against every response path that can be cut off: the server's own stream and
//! plain body, the DP router proxy and the PD router proxy.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::Request;
use axum::http::header;
use axum::response::Response;
use axum::routing::post;
use futures::stream::{self, Stream, StreamExt};
use serde_json::Value;
use tokio::net::TcpListener;
use tower::ServiceExt;

use crate::metrics::ServeMetrics;
use crate::ops_middleware::{OpsState, ServeOpsConfig, apply_ops_layers};
use crate::router::{PrefixAwareRouter, RouterConfig};
use crate::router_pd::{PdDisaggRouter, build_pd_router};
use crate::router_proxy::build_dp_router;

const TOKEN_EVENT: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n";

/// A response that sends `chunks` one by one and then ends.
fn finished_response(content_type: &'static str, chunks: &'static [&'static str]) -> Response {
    chunked_response(content_type, chunks, stream::empty())
}

/// A response that sends `chunks` one by one and then stays open.
fn hung_response(content_type: &'static str, chunks: &'static [&'static str]) -> Response {
    chunked_response(content_type, chunks, stream::pending())
}

fn chunked_response(
    content_type: &'static str,
    chunks: &'static [&'static str],
    rest: impl Stream<Item = Result<Bytes, Infallible>> + Send + 'static,
) -> Response {
    let sent = chunks
        .iter()
        .map(|chunk| Ok(Bytes::from_static(chunk.as_bytes())));
    Response::builder()
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from_stream(stream::iter(sent).chain(rest)))
        .unwrap()
}

fn chat_request() -> Request {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"m","stream":true,"messages":[{"role":"user","content":"x"}]}"#,
        ))
        .unwrap()
}

/// Reads `head_len` bytes, forces the shutdown and returns everything sent plus whether the body
/// ended with a transfer error.
async fn cut_after_head(resp: Response, head_len: usize, force: impl FnOnce()) -> (String, bool) {
    let mut body = resp.into_body().into_data_stream();
    let mut seen = Vec::new();
    while seen.len() < head_len {
        seen.extend_from_slice(&body.next().await.unwrap().unwrap());
    }
    force();
    let mut aborted = false;
    loop {
        let item = tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .expect("a cut body must end");
        match item {
            Some(Ok(chunk)) => seen.extend_from_slice(&chunk),
            Some(Err(_)) => aborted = true,
            None => break,
        }
    }
    (String::from_utf8(seen).unwrap(), aborted)
}

/// The stream holds what was sent before the cut, then exactly one error event, and no `[DONE]`.
fn assert_error_event(sent: &str, head: &str) {
    let tail = sent.strip_prefix(head).expect("sent events stay intact");
    let data = tail
        .strip_prefix("event: error\ndata: ")
        .and_then(|rest| rest.strip_suffix("\n\n"))
        .unwrap_or_else(|| panic!("no error event at the end of the cut stream: {sent:?}"));
    let data: Value = serde_json::from_str(data).unwrap();
    assert_eq!(data["type"], "error");
    assert_eq!(data["error"]["type"], "server_shutting_down");
    assert!(data["error"]["message"].as_str().unwrap().contains("drain"));
}

/// Forces the shutdown once the client has read `head` of the response the server makes.
async fn served_cut(head: &str, respond: fn() -> Response) -> (String, bool) {
    let ops = Arc::new(OpsState::new(
        ServeOpsConfig::default(),
        Arc::new(ServeMetrics::new()),
    ));
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move || async move { respond() }),
    );
    let resp = apply_ops_layers(router, Arc::clone(&ops))
        .oneshot(chat_request())
        .await
        .unwrap();
    let cut = cut_after_head(resp, head.len(), || ops.trigger_force_shutdown()).await;
    assert_eq!(ops.inflight(), 0);
    cut
}

#[tokio::test]
async fn forced_shutdown_ends_a_served_stream_with_an_error_event() {
    let (sent, aborted) = served_cut(TOKEN_EVENT, || {
        hung_response("text/event-stream", &[TOKEN_EVENT])
    })
    .await;
    assert!(!aborted);
    assert_error_event(&sent, TOKEN_EVENT);
}

#[tokio::test]
async fn forced_shutdown_aborts_a_stream_cut_inside_an_event() {
    let (sent, aborted) = served_cut("data: {\"choi", || {
        hung_response("text/event-stream", &["data: {\"choi"])
    })
    .await;
    assert_eq!(sent, "data: {\"choi");
    assert!(aborted);
}

#[tokio::test]
async fn forced_shutdown_aborts_a_plain_body() {
    let (sent, aborted) = served_cut("{\"id\":", || {
        hung_response("application/json", &["{\"id\":"])
    })
    .await;
    assert_eq!(sent, "{\"id\":");
    assert!(aborted);
}

#[tokio::test]
async fn forced_shutdown_aborts_a_plain_body_that_ends_in_a_blank_line() {
    let (sent, aborted) = served_cut("{\"id\":1}\n\n", || {
        hung_response("application/json", &["{\"id\":1}\n\n"])
    })
    .await;
    assert_eq!(sent, "{\"id\":1}\n\n");
    assert!(aborted);
}

#[tokio::test]
async fn forced_shutdown_finds_an_event_boundary_split_across_chunks() {
    let (sent, aborted) = served_cut("data: {}\n\n", || {
        hung_response("text/event-stream", &["data: {}\n", "\n"])
    })
    .await;
    assert!(!aborted);
    assert_error_event(&sent, "data: {}\n\n");
}

#[tokio::test]
async fn forced_shutdown_leaves_a_finished_stream_alone() {
    let finished = "data: {}\n\ndata: [DONE]\n\n";
    let (sent, aborted) = served_cut(finished, || {
        finished_response("text/event-stream", &["data: {}\n\n", "data: [DONE]\n\n"])
    })
    .await;
    assert_eq!(sent, finished);
    assert!(!aborted);
}

#[tokio::test]
async fn forced_shutdown_leaves_a_finished_plain_body_alone() {
    let (sent, aborted) = served_cut("{\"id\":1}", || {
        finished_response("application/json", &["{\"id\":", "1}"])
    })
    .await;
    assert_eq!(sent, "{\"id\":1}");
    assert!(!aborted);
}

async fn hung_worker() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async { hung_response("text/event-stream", &[TOKEN_EVENT]) }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn forced_shutdown_ends_a_dp_router_stream_with_an_error_event() {
    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![hung_worker().await],
        ..Default::default()
    })
    .unwrap();
    let resp = build_dp_router(Arc::clone(&router))
        .oneshot(chat_request())
        .await
        .unwrap();
    let (sent, aborted) =
        cut_after_head(resp, TOKEN_EVENT.len(), || router.trigger_force_shutdown()).await;
    assert!(!aborted);
    assert_error_event(&sent, TOKEN_EVENT);
}

#[tokio::test]
async fn forced_shutdown_ends_a_pd_router_stream_with_an_error_event() {
    let worker = hung_worker().await;
    let state = PdDisaggRouter::new(RouterConfig {
        prefill_workers: vec![worker.clone()],
        decode_workers: vec![worker],
        ..Default::default()
    })
    .unwrap();
    let resp = build_pd_router(Arc::clone(&state))
        .oneshot(chat_request())
        .await
        .unwrap();
    let (sent, aborted) = cut_after_head(resp, TOKEN_EVENT.len(), || {
        state.decode_pool().trigger_force_shutdown()
    })
    .await;
    assert!(!aborted);
    assert_error_event(&sent, TOKEN_EVENT);
}

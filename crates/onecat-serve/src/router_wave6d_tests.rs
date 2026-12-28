// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Wave 6D regression tests for router hash alignment, stateful /v1/responses
// affinity, LRU+TTL eviction, smart 503 failover, PD prefill guard, and sleep/ready race safety.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use onecat_engine::{ModelFamily, OnecatTokenizer};
use onecat_kv::PrefixKey;
use serde_json::json;
use tokenizers::Tokenizer;
use tokio::net::TcpListener;
use tower::ServiceExt;

use super::*;
use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage};
use crate::metrics::ServeMetrics;
use crate::ops_middleware::{OpsState, ServeOpsConfig, ready_response};
use crate::responses::X_ONECAT_RESPONSE_ID;
use crate::router_hash::{SessionAffinityTable, fnv1a_64_str};
use crate::router_pd::{PdDisaggRouter, build_pd_router};

fn make_test_tokenizer(extra_tokens: &[&str]) -> Arc<OnecatTokenizer> {
    let mut words: Vec<String> = vec![
        "<|im_start|>".into(),
        "<|im_end|>".into(),
        "<bos>".into(),
        "system".into(),
        "user".into(),
        "assistant".into(),
        "<unk>".into(),
    ];
    for &t in extra_tokens {
        if !words.iter().any(|w| w == t) {
            words.push(t.to_string());
        }
    }
    for i in 0..32 {
        words.push(format!("w{i}"));
    }
    let entries: Vec<String> = words
        .iter()
        .enumerate()
        .map(|(i, w)| format!("\"{w}\":{i}"))
        .collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"WhitespaceSplit"}},"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"<unk>"}}}}"#,
        entries.join(",")
    );
    let hf = Tokenizer::from_bytes(json.as_bytes()).unwrap();
    Arc::new(OnecatTokenizer::from_hf(hf))
}

#[test]
fn shifted_mtp_and_lora_seed_and_token_ids_align_with_worker_radix_cache() {
    let tok = make_test_tokenizer(&["alpha", "beta", "gamma", "delta"]);
    let renderer = Arc::new(
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::QwenChatMl).unwrap(),
    );
    let router = PrefixAwareRouter::with_onecat_tokenizer_renderer_and_family(
        RouterConfig {
            workers: vec![
                "http://127.0.0.1:29101".to_string(),
                "http://127.0.0.1:29102".to_string(),
            ],
            ..Default::default()
        },
        Arc::clone(&tok),
        Some(Arc::clone(&renderer)),
        Some(ModelFamily::Qwen4Moe),
    )
    .unwrap();

    // 1. Shifted MTP (`uses_shifted_mtp_prefix = true`, e.g. Qwen4 native MTP) aligns 100%.
    let body = serde_json::to_vec(&json!({
        "model": "qwen4",
        "messages": [
            {"role": "developer", "content": "w0 w1 w2 w3"},
            {"role": "user", "content": "w4 w5 w6 w7 w8 w9 w10 w11"}
        ]
    }))
    .unwrap();
    let worker_rendered = renderer
        .render(
            &[
                TemplateMessage::simple("system", "w0 w1 w2 w3"),
                TemplateMessage::simple("user", "w4 w5 w6 w7 w8 w9 w10 w11"),
            ],
            &RenderOptions {
                add_generation_prompt: true,
                ..RenderOptions::default()
            },
        )
        .unwrap();
    let worker_tokens: Vec<i32> = tok
        .encode_prompt(&worker_rendered.text)
        .unwrap()
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let shifted_key = PrefixKey::from_tokens_with_next(&worker_tokens, &[], 4, 0);
    assert!(shifted_key.block_hashes.len() >= 2);
    let unshifted_key = PrefixKey::from_tokens(&worker_tokens, 4);
    assert_ne!(shifted_key.block_hashes, unshifted_key.block_hashes);

    router.apply_worker_radix_digest(
        1,
        RadixDigestResponse {
            worker_id: "w1".into(),
            block_size: 4,
            hash_kind: HASH_KIND_TOKEN_CHAIN.into(),
            l1_blocks: shifted_key.block_hashes.len(),
            hot_hashes: shifted_key.block_hashes.clone(),
            uses_shifted_mtp_prefix: true,
            ..Default::default()
        },
    );
    assert!(router.uses_shifted_mtp_prefix());
    let plan = router.prepare_routing_plan(&HeaderMap::new(), &body);
    assert_eq!(plan.chunks, shifted_key.block_hashes);
    let sel = router.select_worker_for_plan(&plan, &[]).unwrap();
    assert_eq!(sel.index, 1);
    assert_eq!(sel.matched_chunks, shifted_key.block_hashes.len());
    drop(sel);

    // 2. LoRA adapter prefix seed on worker 0 (`cache_id = 7`) matches worker 0 exclusively.
    let lora_body = serde_json::to_vec(&json!({
        "model": "sql_lora",
        "prompt": [10, 11, 12, 13, 14, 15, 16, 17, 18]
    }))
    .unwrap();
    let lora_key =
        PrefixKey::from_tokens_with_next(&[10, 11, 12, 13, 14, 15, 16, 17, 18], &[], 4, 7);
    let mut seeds = HashMap::new();
    seeds.insert("sql_lora".to_string(), 7u64);
    router.apply_worker_radix_digest(
        0,
        RadixDigestResponse {
            worker_id: "w0".into(),
            block_size: 4,
            hash_kind: HASH_KIND_TOKEN_CHAIN.into(),
            l1_blocks: 2,
            hot_hashes: lora_key.block_hashes.clone(),
            uses_shifted_mtp_prefix: true,
            lora_prefix_seeds: seeds,
            ..Default::default()
        },
    );
    let lora_plan = router.prepare_routing_plan(&HeaderMap::new(), &lora_body);
    let lora_sel = router.select_worker_for_plan(&lora_plan, &[]).unwrap();
    assert_eq!(lora_sel.index, 0);
    assert_eq!(lora_sel.matched_chunks, 2);
}

#[test]
fn session_affinity_lru_ttl_and_sticky_load_priority() {
    let mut table = SessionAffinityTable::with_limits(2, Duration::from_secs(60));
    table.record(1, "http://w0");
    table.record(2, "http://w1");
    // Touch key 1 so key 2 becomes LRU.
    assert_eq!(table.get(1).as_deref(), Some("http://w0"));
    table.record(3, "http://w2");
    assert_eq!(table.get(1).as_deref(), Some("http://w0"));
    assert_eq!(table.get(2), None);
    assert_eq!(table.get(3).as_deref(), Some("http://w2"));

    // Soft sticky beats `load = 1`, while stateful `previous_response_id` even beats KV >= 90%.
    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![
            "http://127.0.0.1:29201".to_string(),
            "http://127.0.0.1:29202".to_string(),
        ],
        ..Default::default()
    })
    .unwrap();
    router.record_session_affinity(Some(fnv1a_64_str("sess-soft")), "http://127.0.0.1:29202");
    router.record_session_affinity(Some(fnv1a_64_str("resp_turn1")), "http://127.0.0.1:29202");

    // Put load=1 on worker 1; soft sticky still keeps routing to worker 1!
    let _busy = router.select_worker(&[], &[0]).unwrap();
    let soft_body =
        serde_json::to_vec(&json!({"session_id": "sess-soft", "prompt": "hi"})).unwrap();
    let soft_plan = router.prepare_routing_plan(&HeaderMap::new(), &soft_body);
    let soft_sel = router.select_worker_for_plan(&soft_plan, &[]).unwrap();
    assert_eq!(soft_sel.index, 1);
    drop(soft_sel);

    // Saturate worker 1 KV >= 90%: soft sticky spills to worker 0, but stateful previous_response_id
    // MUST stay pinned to worker 1 (otherwise worker 0 would fail with 400 not found)!
    router.update_worker_telemetry(
        1,
        WorkerTelemetry {
            kv_usage_ratio: 0.96,
            waiting_requests: 0,
            running_requests: 1,
        },
    );
    let soft_spill = router.select_worker_for_plan(&soft_plan, &[]).unwrap();
    assert_eq!(soft_spill.index, 0);
    drop(soft_spill);

    let stateful_body = serde_json::to_vec(&json!({
        "previous_response_id": "resp_turn1",
        "input": "continue"
    }))
    .unwrap();
    let stateful_plan = router.prepare_routing_plan(&HeaderMap::new(), &stateful_body);
    let stateful_sel = router.select_worker_for_plan(&stateful_plan, &[]).unwrap();
    assert_eq!(stateful_sel.index, 1);
}

#[tokio::test]
async fn stalled_503_body_times_out_and_releases_dp_and_pd_workers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let stalled = Router::new().route(
        "/v1/responses",
        post(|| async {
            let body = futures::stream::pending::<Result<String, std::io::Error>>();
            (StatusCode::SERVICE_UNAVAILABLE, Body::from_stream(body))
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, stalled).await.unwrap() });
    let pool = PrefixAwareRouter::new(RouterConfig {
        workers: vec![format!("http://{addr}")],
        request_timeout_secs: 1,
        ..Default::default()
    })
    .unwrap();
    let pd = PdDisaggRouter::new(RouterConfig {
        prefill_workers: vec![format!("http://{addr}")],
        decode_workers: vec![format!("http://{addr}")],
        request_timeout_secs: 1,
        ..Default::default()
    })
    .unwrap();
    let send = |app: Router| async move {
        let req = Request::post("/v1/responses")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"input":"hello"}"#))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), app.oneshot(req))
            .await
            .map(|response| response.unwrap().status())
    };
    let statuses = tokio::join!(
        send(build_dp_router(Arc::clone(&pool))),
        send(build_pd_router(Arc::clone(&pd))),
    );
    server.abort();
    let timeout = StatusCode::GATEWAY_TIMEOUT;
    assert_eq!(statuses, (Ok(timeout), Ok(timeout)));
    assert_eq!(pool.total_in_flight(), 0);
    assert_eq!(pd.prefill_pool().total_in_flight(), 0);
    assert_eq!(pd.decode_pool().total_in_flight(), 0);
}

#[tokio::test]
async fn proxy_captures_response_id_forwards_headers_and_preserves_health_on_capacity_503() {
    let w0_hits = Arc::new(AtomicUsize::new(0));
    let w1_hits = Arc::new(AtomicUsize::new(0));
    let w0_capacity_503 = Arc::new(AtomicBool::new(true));
    let seen_anth_hdr = Arc::new(AtomicBool::new(false));

    let l0 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a0 = l0.local_addr().unwrap();
    let s0 = tokio::spawn({
        let w0_hits = Arc::clone(&w0_hits);
        let w0_cap = Arc::clone(&w0_capacity_503);
        async move {
            let app = Router::new().route(
                "/v1/responses",
                post(move || {
                    let hits = Arc::clone(&w0_hits);
                    let cap = Arc::clone(&w0_cap);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        if cap.load(Ordering::SeqCst) {
                            return (
                                StatusCode::SERVICE_UNAVAILABLE,
                                Json(json!({
                                    "error": {"type": "kv_capacity_exceeded", "message": "full"}
                                })),
                            )
                                .into_response();
                        }
                        (
                            StatusCode::OK,
                            [(
                                X_ONECAT_RESPONSE_ID.clone(),
                                HeaderValue::from_static("resp_w0"),
                            )],
                            Json(json!({"id": "resp_w0"})),
                        )
                            .into_response()
                    }
                }),
            );
            let _ = axum::serve(l0, app).await;
        }
    });

    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();
    let s1 = tokio::spawn({
        let w1_hits = Arc::clone(&w1_hits);
        let seen = Arc::clone(&seen_anth_hdr);
        async move {
            let app = Router::new().route(
                "/v1/responses",
                post(move |headers: HeaderMap| {
                    let hits = Arc::clone(&w1_hits);
                    let seen = Arc::clone(&seen);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        if headers
                            .get("anthropic-version")
                            .and_then(|v| v.to_str().ok())
                            == Some("2023-06-01")
                        {
                            seen.store(true, Ordering::SeqCst);
                        }
                        (
                            StatusCode::OK,
                            [(
                                X_ONECAT_RESPONSE_ID.clone(),
                                HeaderValue::from_static("resp_w1_abc"),
                            )],
                            Json(json!({"id": "resp_w1_abc"})),
                        )
                            .into_response()
                    }
                }),
            );
            let _ = axum::serve(l1, app).await;
        }
    });

    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![format!("http://{a0}"), format!("http://{a1}")],
        ..Default::default()
    })
    .unwrap();
    let app = build_dp_router(Arc::clone(&router));

    // Turn 1 hits w0 (kv_capacity_exceeded 503 -> failover to w1 WITHOUT marking w0 unhealthy!).
    let req1 = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .header("anthropic-version", "2023-06-01")
        .body(Body::from(r#"{"input":"hello"}"#))
        .unwrap();
    let r1 = app.clone().oneshot(req1).await.unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert!(
        router.workers()[0].is_healthy(),
        "kv_capacity_exceeded must NOT trip circuit breaker"
    );
    assert!(seen_anth_hdr.load(Ordering::SeqCst));
    assert_eq!(w1_hits.load(Ordering::SeqCst), 1);

    // Turn 2 with previous_response_id="resp_w1_abc" MUST route directly to w1 even with w0 healthy!
    w0_capacity_503.store(false, Ordering::SeqCst);
    let req2 = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"previous_response_id":"resp_w1_abc","input":"turn 2"}"#,
        ))
        .unwrap();
    let r2 = app.oneshot(req2).await.unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(w1_hits.load(Ordering::SeqCst), 2);

    s0.abort();
    s1.abort();
}

#[tokio::test]
async fn pd_router_sets_no_buffering_and_holds_prefill_guard_until_first_sse_chunk() {
    let l_p = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a_p = l_p.local_addr().unwrap();
    let sp = tokio::spawn(async move {
        let app = Router::new().route("/ready", get(|| async { StatusCode::OK }));
        let _ = axum::serve(l_p, app).await;
    });

    let (tx_first, rx_first) = tokio::sync::oneshot::channel::<()>();
    let rx_first = Arc::new(tokio::sync::Mutex::new(Some(rx_first)));
    let l_d = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a_d = l_d.local_addr().unwrap();
    let sd = tokio::spawn({
        let rx_first = Arc::clone(&rx_first);
        async move {
            let app = Router::new().route(
                "/v1/chat/completions",
                post(move || {
                    let rx_first = Arc::clone(&rx_first);
                    async move {
                        let stream = futures::stream::unfold(rx_first, |rx_m| async move {
                            let rx = rx_m.lock().await.take()?;
                            let _ = rx.await;
                            Some((
                                Ok::<_, std::io::Error>(axum::body::Bytes::from("data: ok\n\n")),
                                rx_m,
                            ))
                        });
                        axum::response::Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(stream))
                            .unwrap()
                    }
                }),
            );
            let _ = axum::serve(l_d, app).await;
        }
    });

    let pd = PdDisaggRouter::new(RouterConfig {
        prefill_workers: vec![format!("http://{a_p}")],
        decode_workers: vec![format!("http://{a_d}")],
        ..Default::default()
    })
    .unwrap();
    let app = build_pd_router(Arc::clone(&pd));
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        ))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no")
    );
    // Before first chunk arrives, prefill worker in_flight MUST still be 1!
    assert_eq!(pd.prefill_pool().workers()[0].in_flight(), 1);
    let _ = tx_first.send(());
    let _ = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
    assert_eq!(pd.prefill_pool().workers()[0].in_flight(), 0);
    assert_eq!(pd.decode_pool().workers()[0].in_flight(), 0);

    sp.abort();
    sd.abort();
}

#[test]
fn sleep_in_progress_survives_ready_poll_and_empty_messages_returns_400_error() {
    let ops = OpsState::new(ServeOpsConfig::default(), Arc::new(ServeMetrics::new()));
    ops.set_sleep_in_progress(true);
    // Simulates concurrent `/ready` polling `engine.is_sleeping() == false` during drain.
    ops.set_sleeping(false);
    assert!(ops.is_sleeping());
    let resp = ready_response(&ops, "qwen4");
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    ops.set_sleep_in_progress(false);
    assert!(!ops.is_sleeping());

    let tmpl =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4).unwrap();
    let err = crate::openai::openai_prompt::prepare_chat_prompt(
        &tmpl,
        crate::parsers::ParserFamily::Qwen4,
        crate::openai::openai_prompt::ChatPromptInput {
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            response_format: None,
            enable_thinking: None,
            reasoning_effort: None,
            chat_template_kwargs: None,
            add_generation_prompt: true,
            min_pixels: None,
            max_pixels: None,
        },
    )
    .err()
    .expect("empty messages must fail with 400 error text");
    assert!(err.contains("messages must not be empty"));
}

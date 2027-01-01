// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Unit tests for KV-load-aware spillover, live status polling & hot-worker API.

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tower::ServiceExt;

use super::*;

#[test]
fn test_kv_load_aware_spillover_and_healthy_prefix_affinity() {
    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![
            "http://10.10.4.11:18000".to_string(),
            "http://10.10.4.12:18000".to_string(),
        ],
        balance_threshold: 4,
        ..Default::default()
    })
    .unwrap();

    let chunks = extract_prefix_chunks(
        br#"{"messages":[{"role":"system","content":"Shared system prefix for KV-load-aware routing spillover test!"}]}"#,
    );
    assert!(chunks.len() >= 4);

    // Worker 0 holds 100% prefix cache hit; Worker 1 holds 0% hit.
    router.apply_worker_radix_digest(
        0,
        RadixDigestResponse {
            worker_id: "w0".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
            l1_blocks: 16,
            l2_blocks: 32,
            hot_hashes: chunks.clone(),
            ..Default::default()
        },
    );
    router.apply_worker_radix_digest(
        1,
        RadixDigestResponse {
            worker_id: "w1".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
            l1_blocks: 4,
            l2_blocks: 0,
            hot_hashes: Vec::new(),
            ..Default::default()
        },
    );

    // 1. Healthy KV pressure (50% on A vs 20% on B) -> routes to Worker 0 for prefix cache hit!
    router.update_worker_telemetry(
        0,
        WorkerTelemetry {
            kv_usage_ratio: 0.50,
            waiting_requests: 0,
            running_requests: 1,
        },
    );
    router.update_worker_telemetry(
        1,
        WorkerTelemetry {
            kv_usage_ratio: 0.20,
            waiting_requests: 0,
            running_requests: 0,
        },
    );
    let sel_warm = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel_warm.index, 0);
    assert_eq!(sel_warm.matched_chunks, chunks.len());
    drop(sel_warm);

    // 2. Saturated KV pressure (96% on A >= 90% vs 20% on B) -> spills over to Worker 1!
    router.update_worker_telemetry(
        0,
        WorkerTelemetry {
            kv_usage_ratio: 0.96,
            waiting_requests: 2,
            running_requests: 4,
        },
    );
    let sel_spill = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel_spill.index, 1);
    assert_eq!(sel_spill.matched_chunks, 0);
    drop(sel_spill);

    // 3. Failover when ALL healthy workers are heavily loaded -> picks less-saturated Worker 1.
    let cold = extract_prefix_chunks(br#"{"prompt":"Brand new uncached query for failover test"}"#);
    router.update_worker_telemetry(
        0,
        WorkerTelemetry {
            kv_usage_ratio: 0.98,
            waiting_requests: 0,
            running_requests: 1,
        },
    );
    router.update_worker_telemetry(
        1,
        WorkerTelemetry {
            kv_usage_ratio: 0.92,
            waiting_requests: 0,
            running_requests: 1,
        },
    );
    let sel_failover = router.select_worker(&cold, &[]).unwrap();
    assert_eq!(sel_failover.index, 1);
    drop(sel_failover);

    // Verify Prometheus output reports live KV and queue telemetry gauges.
    let prom = router.render_prometheus();
    assert!(prom.contains("onecat_router_worker_kv_usage_ratio"));
    assert!(prom.contains("onecat_router_worker_waiting_requests"));
    assert!(prom.contains("onecat_router_worker_running_requests"));
}

#[tokio::test]
async fn test_live_status_telemetry_polling_drives_kv_spillover() {
    let chunks = extract_prefix_chunks(
        br#"{"messages":[{"role":"system","content":"Live /v1/1cat/status KV telemetry polling spillover test!"}]}"#,
    );

    // Worker 0: 100% prefix hit but 95% KV utilization in 1cat-status/v1 schema.
    let l0 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr0 = l0.local_addr().unwrap();
    let chunks_w0 = chunks.clone();
    let s0 = tokio::spawn(async move {
        let app = Router::new()
            .route(
                "/v1/radix_digest",
                get(move || {
                    let h = chunks_w0.clone();
                    async move {
                        Json(RadixDigestResponse {
                            worker_id: "w0".to_string(),
                            block_size: 16,
                            hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
                            l1_blocks: 10,
                            l2_blocks: 20,
                            hot_hashes: h,
                            ..Default::default()
                        })
                    }
                }),
            )
            .route(
                "/v1/1cat/status",
                get(|| async {
                    Json(json!({
                        "schema_version": "1cat-status/v1",
                        "kv": {
                            "blocks_free": 50,
                            "blocks_total": 1000,
                            "utilization": 0.95
                        },
                        "requests": {
                            "running": 4,
                            "waiting": 3
                        }
                    }))
                }),
            );
        let _ = axum::serve(l0, app).await;
    });

    // Worker 1: 0% prefix hit, 15% KV utilization in flat schema.
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr1 = l1.local_addr().unwrap();
    let s1 = tokio::spawn(async move {
        let app = Router::new()
            .route(
                "/v1/radix_digest",
                get(|| async {
                    Json(RadixDigestResponse {
                        worker_id: "w1".to_string(),
                        block_size: 16,
                        hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
                        l1_blocks: 2,
                        l2_blocks: 0,
                        hot_hashes: Vec::new(),
                        ..Default::default()
                    })
                }),
            )
            .route(
                "/v1/1cat/status",
                get(|| async {
                    Json(json!({
                        "kv_cache_usage_ratio": 0.15,
                        "waiting_requests": 0,
                        "running_requests": 1
                    }))
                }),
            );
        let _ = axum::serve(l1, app).await;
    });

    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![format!("http://{addr0}"), format!("http://{addr1}")],
        balance_threshold: 4,
        ..Default::default()
    })
    .unwrap();

    router.poll_radix_digests_once().await;

    let workers = router.workers();
    assert!((workers[0].kv_usage_ratio() - 0.95).abs() < 1e-6);
    assert_eq!(workers[0].waiting_requests(), 3);
    assert_eq!(workers[0].running_requests(), 4);
    assert_eq!(workers[0].radix_blocks(), 30);
    assert!((workers[1].kv_usage_ratio() - 0.15).abs() < 1e-6);
    assert_eq!(workers[1].running_requests(), 1);

    // Even with 100% prefix cache hit on Worker 0, 95% KV triggers spillover to Worker 1!
    let sel = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel.index, 1);

    s0.abort();
    s1.abort();
}

#[tokio::test]
async fn test_hot_workers_admin_api_add_list_drain_remove_duplicate_and_auth() {
    let w1 = "http://127.0.0.1:19101";
    let w2 = "http://127.0.0.1:19102";
    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![w1.to_string()],
        api_key: Some("admin-secret".to_string()),
        ..Default::default()
    })
    .unwrap();
    let app = build_dp_router(Arc::clone(&router));

    // 1. Auth enforcement on GET / POST / DELETE /v1/router/workers.
    for (method, body) in [
        ("GET", ""),
        ("POST", r#"{"url":"http://127.0.0.1:19102"}"#),
        ("DELETE", r#"{"url":"http://127.0.0.1:19101"}"#),
    ] {
        let req = Request::builder()
            .method(method)
            .uri("/v1/router/workers")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::UNAUTHORIZED,
            "{method} /v1/router/workers must enforce router API-key auth"
        );
    }

    // 2. GET /v1/router/workers returns JSON array with all telemetry/admin fields.
    let get_req = Request::builder()
        .method("GET")
        .uri("/v1/router/workers")
        .header("authorization", "Bearer admin-secret")
        .body(Body::empty())
        .unwrap();
    let get_resp = app.clone().oneshot(get_req).await.unwrap();
    assert_eq!(get_resp.status(), StatusCode::OK);
    let body = to_bytes(get_resp.into_body(), 65_536).await.unwrap();
    let listed: Vec<Value> = serde_json::from_slice(&body).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0]["url"], w1);
    for key in [
        "url",
        "healthy",
        "inflight",
        "kv_usage_ratio",
        "waiting_requests",
        "running_requests",
        "radix_blocks",
        "total_requests",
        "prefix_hits",
        "draining",
    ] {
        assert!(listed[0].get(key).is_some(), "missing field '{key}'");
    }

    // 3. POST invalid scheme rejected (400); duplicate rejected (409).
    let bad_req = Request::builder()
        .method("POST")
        .uri("/v1/router/workers")
        .header("authorization", "Bearer admin-secret")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"url":"ftp://127.0.0.1:19102"}"#))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(bad_req).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );

    let dup_req = Request::builder()
        .method("POST")
        .uri("/v1/router/workers")
        .header("authorization", "Bearer admin-secret")
        .header("content-type", "application/json")
        .body(Body::from(format!(r#"{{"url":"{w1}/"}}"#)))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(dup_req).await.unwrap().status(),
        StatusCode::CONFLICT
    );

    // 4. POST hot-adds worker 2 -> immediately visible and routable!
    let add_req = Request::builder()
        .method("POST")
        .uri("/v1/router/workers")
        .header("x-api-key", "admin-secret")
        .header("content-type", "application/json")
        .body(Body::from(format!(r#"{{"url":"{w2}/"}}"#)))
        .unwrap();
    let add_resp = app.clone().oneshot(add_req).await.unwrap();
    assert_eq!(add_resp.status(), StatusCode::CREATED);
    assert_eq!(router.worker_count(), 2);

    // Hold one active request on w1 and one on w2 to verify draining behavior.
    let g_w1 = router.select_worker(&[], &[]).unwrap();
    assert_eq!(g_w1.guard.worker_url(), w1);
    let g_w2 = router.select_worker(&[], &[]).unwrap();
    assert_eq!(g_w2.guard.worker_url(), w2);

    // 5. DELETE worker 2 while in-flight -> marks draining (no new traffic), auto-removes on drop!
    let del_w2 = Request::builder()
        .method("DELETE")
        .uri("/v1/router/workers")
        .header("authorization", "Bearer admin-secret")
        .header("content-type", "application/json")
        .body(Body::from(format!(r#"{{"url":"{w2}"}}"#)))
        .unwrap();
    let del_resp = app.clone().oneshot(del_w2).await.unwrap();
    assert_eq!(del_resp.status(), StatusCode::OK);
    let outcome: WorkerRemoveOutcome =
        serde_json::from_slice(&to_bytes(del_resp.into_body(), 65_536).await.unwrap()).unwrap();
    assert!(outcome.draining);
    assert!(!outcome.removed);
    assert_eq!(outcome.inflight, 1);

    // While w2 is draining, new traffic routes ONLY to w1.
    let g_next = router.select_worker(&[], &[]).unwrap();
    assert_eq!(g_next.guard.worker_url(), w1);
    drop(g_next);

    // Dropping the last in-flight guard on w2 auto-removes w2 from the pool!
    drop(g_w2);
    assert_eq!(router.worker_count(), 1);
    assert_eq!(router.workers()[0].url, w1);

    // 6. DELETE unknown worker returns 404; last worker rejected without force: true.
    drop(g_w1);
    let del_missing = Request::builder()
        .method("DELETE")
        .uri("/v1/router/workers")
        .header("authorization", "Bearer admin-secret")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"url":"http://127.0.0.1:19999"}"#))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(del_missing).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );

    let del_last = Request::builder()
        .method("DELETE")
        .uri("/v1/router/workers")
        .header("authorization", "Bearer admin-secret")
        .header("content-type", "application/json")
        .body(Body::from(format!(r#"{{"url":"{w1}"}}"#)))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(del_last).await.unwrap().status(),
        StatusCode::CONFLICT
    );
    assert_eq!(router.worker_count(), 1);

    let force_del = Request::builder()
        .method("DELETE")
        .uri("/v1/router/workers")
        .header("authorization", "Bearer admin-secret")
        .header("content-type", "application/json")
        .body(Body::from(format!(r#"{{"url":"{w1}","force":true}}"#)))
        .unwrap();
    let force_resp = app.oneshot(force_del).await.unwrap();
    assert_eq!(force_resp.status(), StatusCode::OK);
    let force_out: WorkerRemoveOutcome =
        serde_json::from_slice(&to_bytes(force_resp.into_body(), 65_536).await.unwrap()).unwrap();
    assert!(force_out.removed);
    assert_eq!(router.worker_count(), 0);
}

#[tokio::test]
async fn worker_changes_require_a_configured_key() {
    for u in [
        "http://user@worker",
        "http://worker?x=1",
        "http://worker#path",
    ] {
        assert!(normalize_and_validate_worker_url(u).is_err());
    }
    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec!["http://127.0.0.1:19101".into()],
        ..Default::default()
    })
    .unwrap();
    let app = build_dp_router(Arc::clone(&router));
    for method in ["POST", "DELETE"] {
        let req = Request::builder()
            .method(method)
            .uri("/v1/router/workers")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"url":"http://127.0.0.1:19102"}"#))
            .unwrap();
        let reply = app.clone().oneshot(req).await.unwrap();
        assert_eq!(reply.status(), StatusCode::FORBIDDEN);
    }
    assert_eq!(router.worker_count(), 1);
}

#[tokio::test]
async fn worker_admin_invalid_json_returns_400_openai_error() {
    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec!["http://127.0.0.1:19101".into()],
        api_key: Some("admin-secret".into()),
        ..Default::default()
    })
    .unwrap();
    let app = build_dp_router(Arc::clone(&router));
    for (method, body, ct) in [
        ("POST", r#"{"url":123}"#, Some("application/json")),
        (
            "DELETE",
            r#"{"url":"x","force":"nope"}"#,
            Some("application/json"),
        ),
        ("POST", r#"{"url":"http://127.0.0.1:19102"}"#, None),
    ] {
        let mut builder = Request::builder()
            .method(method)
            .uri("/v1/router/workers")
            .header("authorization", "Bearer admin-secret");
        if let Some(c) = ct {
            builder = builder.header("content-type", c);
        }
        let resp = app
            .clone()
            .oneshot(builder.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 65_536).await.unwrap();
        let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(val["error"]["type"], "invalid_request_error");
        assert_eq!(val["error"]["code"], 400);
    }
}

fn assert_prometheus_families_grouped_and_typed(prom: &str) {
    let mut seen_families = std::collections::HashSet::new();
    let mut active_family = "";
    for line in prom.lines() {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let family = rest.split_whitespace().next().unwrap_or("");
            assert!(
                seen_families.insert(family.to_string()),
                "duplicate # TYPE for family `{family}` in:\n{prom}"
            );
            active_family = family;
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let sample = line.split(['{', ' ']).next().unwrap_or("");
        assert_eq!(
            sample, active_family,
            "sample `{sample}` emitted under wrong/missing # TYPE `{active_family}` in:\n{prom}"
        );
    }
}

#[test]
fn p1_11_dp_and_pd_router_prometheus_group_families_with_types_and_escaped_labels() {
    let dp = PrefixAwareRouter::new(RouterConfig {
        workers: vec![
            "http://10.0.0.1:18000".into(),
            "http://10.0.0.2:18000".into(),
        ],
        ..Default::default()
    })
    .unwrap();
    let dp_prom = dp.render_prometheus();
    assert_prometheus_families_grouped_and_typed(&dp_prom);
    assert!(dp_prom.contains("# TYPE onecat_router_worker_inflight gauge"));
    assert!(dp_prom.contains("# TYPE onecat_router_worker_routed_total counter"));

    let pd = crate::router_pd::PdDisaggRouter::new(RouterConfig {
        prefill_workers: vec![
            "http://10.0.1.1:18001".into(),
            "http://10.0.1.2:18001".into(),
        ],
        decode_workers: vec![
            "http://10.0.2.1:18002".into(),
            "http://10.0.2.2:18002".into(),
        ],
        ..Default::default()
    })
    .unwrap();
    let pd_prom = pd.render_prometheus();
    assert_prometheus_families_grouped_and_typed(&pd_prom);
    assert!(pd_prom.contains("# TYPE onecat_pd_router_prefill_healthy gauge"));
    assert!(pd_prom.contains("# TYPE onecat_pd_router_worker_inflight gauge"));
    assert!(pd_prom.contains("# TYPE onecat_pd_router_worker_routed_total counter"));

    assert_eq!(
        crate::metrics_spec::escape_prom_label("http://a\\b\"c\nd"),
        "http://a\\\\b\\\"c\\nd"
    );
}

#[tokio::test]
async fn p1_6_dp_router_decompresses_gzip_rejects_bad_gzip_and_zip_bomb() {
    use axum::routing::post;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write as _;

    let gz_compress = |raw: &[u8]| -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    };

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let backend = tokio::spawn(async move {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|body: axum::body::Bytes| async move {
                let parsed: Value = serde_json::from_slice(&body).unwrap();
                Json(json!({ "echo_model": parsed["model"] }))
            }),
        );
        let _ = axum::serve(listener, app).await;
    });

    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![format!("http://{addr}")],
        max_body_bytes: 2048,
        ..Default::default()
    })
    .unwrap();
    let app = build_dp_router(Arc::clone(&router));

    // 1. Valid gzip-encoded JSON forwards decompressed body cleanly.
    let gz_ok =
        gz_compress(br#"{"model":"deepseek-v41","messages":[{"role":"user","content":"hi"}]}"#);
    let resp_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("content-encoding", "gzip")
                .body(Body::from(gz_ok))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_ok.status(), StatusCode::OK);
    let ok_val: Value =
        serde_json::from_slice(&to_bytes(resp_ok.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(ok_val["echo_model"], "deepseek-v41");

    // 2. Corrupted gzip returns 400 Bad Request.
    let resp_bad = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("content-encoding", "gzip")
                .body(Body::from(&b"not-a-gzip-stream"[..]))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_bad.status(), StatusCode::BAD_REQUEST);

    // 3. Zip bomb (> max_body_bytes decompressed) returns 413 Payload Too Large.
    let gz_bomb = gz_compress(&vec![b' '; 8192]);
    let resp_bomb = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("content-encoding", "x-gzip")
                .body(Body::from(gz_bomb))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_bomb.status(), StatusCode::PAYLOAD_TOO_LARGE);

    backend.abort();
}

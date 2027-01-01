// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for RSI-0011 engine-liveness gating on /ready and inference routes.

use axum::routing::{get, post};
use tower::ServiceExt;

use super::*;

fn fault_test_app(alive_flag: Arc<AtomicBool>) -> (Router, Arc<OpsState>) {
    let metrics = Arc::new(ServeMetrics::new());
    let flag = Arc::clone(&alive_flag);
    let ops = Arc::new(
        OpsState::new(ServeOpsConfig::default(), metrics)
            .with_engine_alive_probe(Arc::new(move || flag.load(Ordering::Acquire))),
    );
    let ops_ready = Arc::clone(&ops);
    let router = Router::new()
        .route("/health", get(|| async { (StatusCode::OK, "ok") }))
        .route(
            "/ready",
            get(move || {
                let o = Arc::clone(&ops_ready);
                async move { ready_response(&o, "test-model") }
            }),
        )
        .route("/metrics", get(|| async { (StatusCode::OK, "metrics") }))
        .route("/v1/1cat/status", get(|| async { StatusCode::OK }))
        .route("/v1/sm70/acceleration", get(|| async { StatusCode::OK }))
        .route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/completions",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/embeddings",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/responses",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/messages",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/tokenize",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/load_lora_adapter",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/unload_lora_adapter",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        );
    (apply_ops_layers(router, Arc::clone(&ops)), ops)
}

#[tokio::test]
async fn rsi_0011_engine_fault_fails_ready_and_rejects_all_inference_routes_fast() {
    let alive = Arc::new(AtomicBool::new(true));
    let (app, ops) = fault_test_app(Arc::clone(&alive));

    // Healthy baseline: /ready and inference return 200.
    let ok_ready = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_ready.status(), StatusCode::OK);
    let ok_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_chat.status(), StatusCode::OK);
    drop(ok_chat);
    assert_eq!(ops.inflight(), 0);

    // Flip engine liveness probe to false (simulating fatal worker/coordinator exit).
    alive.store(false, Ordering::Release);
    assert!(!ops.is_engine_alive());

    // /ready MUST immediately return 503 with status=unavailable and ready=false.
    let bad_ready = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    let ready_bytes = axum::body::to_bytes(bad_ready.into_body(), 4096)
        .await
        .unwrap();
    let ready_json: serde_json::Value = serde_json::from_slice(&ready_bytes).unwrap();
    assert_eq!(ready_json["status"], "unavailable");
    assert_eq!(ready_json["ready"], false);

    // ALL inference & LoRA routes MUST fail fast with 503 + Retry-After and consume 0 inflight slots!
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses",
        "/v1/messages",
        "/tokenize",
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "path={path} must return 503 when engine is unavailable"
        );
        assert_eq!(
            resp.headers().get(header::RETRY_AFTER).unwrap(),
            &HeaderValue::from_static("5")
        );
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["error"]["type"], "engine_unavailable");
        assert_eq!(ops.inflight(), 0);
    }

    // Observability endpoints remain reachable so operators can inspect health/metrics/status.
    for path in [
        "/health",
        "/metrics",
        "/v1/1cat/status",
        "/v1/sm70/acceleration",
    ] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "probe path={path}");
    }

    // Explicit manual fault flag also blocks and recovers cleanly when cleared.
    alive.store(true, Ordering::Release);
    assert_eq!(health_status(&ops), (StatusCode::OK, "ok"));
    ops.set_engine_unavailable(true);
    assert!(!ops.is_engine_alive());
    assert_eq!(
        health_status(&ops),
        (StatusCode::SERVICE_UNAVAILABLE, "unavailable")
    );
    ops.set_engine_unavailable(false);
    assert!(ops.is_engine_alive());
    assert_eq!(health_status(&ops), (StatusCode::OK, "ok"));
    let recovered = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(recovered.status(), StatusCode::OK);
}

#[tokio::test]
async fn sleep_and_wake_require_configured_api_key() {
    let ops = Arc::new(OpsState::new(
        ServeOpsConfig::default(),
        Arc::new(ServeMetrics::new()),
    ));
    let router = Router::new()
        .route("/v1/sleep", post(|| async { StatusCode::OK }))
        .route("/v1/wake", post(|| async { StatusCode::OK }))
        .route("/v1/sleep_status", get(|| async { StatusCode::OK }));
    let app = apply_ops_layers(router, Arc::clone(&ops));

    for path in ["/v1/sleep", "/v1/wake"] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "{path} must return 403 when --api-key is not configured"
        );
    }

    let status_resp = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/sleep_status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(status_resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn terminal_engine_exit_drains_then_fails_server_for_supervisor_restart() {
    let alive = Arc::new(AtomicBool::new(true));
    let (app, ops) = fault_test_app(Arc::clone(&alive));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slot = ops.try_acquire_slot().unwrap();
    ops.set_sleeping(true);
    ops.set_engine_unavailable(true);
    // The first poll checks the coordinator immediately, even when admissions are paused.
    let mut server = tokio::spawn(crate::serve_listener(listener, app, Arc::clone(&ops)));
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut server)
            .await
            .is_err()
    );
    assert!(!ops.is_draining());
    ops.set_engine_unavailable(false);
    ops.set_sleeping(false);
    alive.store(false, Ordering::Release);
    tokio::time::timeout(Duration::from_secs(4), async {
        while !ops.is_draining() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(!server.is_finished());
    drop(slot);
    let err = tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(err.to_string().contains("coordinator exited unexpectedly"));
}

#[tokio::test]
async fn p1_11_sleep_and_wake_sync_ops_state_even_if_http_client_disconnects() {
    use std::sync::Barrier;

    let ops = Arc::new(OpsState::new(
        ServeOpsConfig::default(),
        Arc::new(ServeMetrics::new()),
    ));

    // 1. Sleep transition aborted mid-flight still updates `ops.sleeping = true` & clears guard.
    let enter = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let (e_c, r_c, d_c) = (Arc::clone(&enter), Arc::clone(&release), Arc::clone(&done));
    let sleep_task = tokio::spawn(crate::run_sleep_transition(
        Arc::clone(&ops),
        || false,
        move || -> Result<((), bool), &'static str> {
            e_c.wait();
            r_c.wait();
            d_c.store(true, Ordering::Release);
            Ok(((), true))
        },
    ));
    tokio::task::spawn_blocking(move || enter.wait())
        .await
        .unwrap();
    assert!(ops.is_sleeping(), "in-progress sleep must pause admissions");
    // Client disconnects mid-/v1/sleep.
    sleep_task.abort();
    let _ = sleep_task.await;
    tokio::task::spawn_blocking(move || release.wait())
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while !done.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Wait for blocking closure to drop SleepTransitionGuard and persist sleeping=true.
        tokio::time::sleep(Duration::from_millis(20)).await;
    })
    .await
    .unwrap();
    assert!(
        ops.is_sleeping(),
        "ops must reflect sleeping=true after abort"
    );
    // Clearing `sleeping` makes `is_sleeping()` false, proving `sleep_in_progress` was cleared!
    ops.set_sleeping(false);
    assert!(!ops.is_sleeping(), "SleepTransitionGuard must have cleared");

    // 2. Wake transition aborted mid-flight clears `ops.sleeping` back to false cleanly.
    ops.set_sleeping(true);
    let enter_w = Arc::new(Barrier::new(2));
    let release_w = Arc::new(Barrier::new(2));
    let (ew_c, rw_c) = (Arc::clone(&enter_w), Arc::clone(&release_w));
    let wake_task = tokio::spawn(crate::run_sleep_transition(
        Arc::clone(&ops),
        || true,
        move || -> Result<((), bool), &'static str> {
            ew_c.wait();
            rw_c.wait();
            Ok(((), false))
        },
    ));
    tokio::task::spawn_blocking(move || enter_w.wait())
        .await
        .unwrap();
    wake_task.abort();
    let _ = wake_task.await;
    tokio::task::spawn_blocking(move || release_w.wait())
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while ops.is_sleeping() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert!(!ops.is_sleeping(), "aborted wake must still clear sleeping");
}

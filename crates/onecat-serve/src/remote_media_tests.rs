// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Remote picture fetch: redirects and oversized chunked bodies.

use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;

use super::*;

#[tokio::test]
async fn test_remote_fetch_blocks_redirects_and_aborts_oversized_chunked_stream() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut req_buf = [0u8; 1024];
                let n = tokio::io::AsyncReadExt::read(&mut sock, &mut req_buf)
                    .await
                    .unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                if req_str.contains("/redirect") {
                    let _ = sock
                        .write_all(
                            b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest\r\nContent-Length: 0\r\n\r\n",
                        )
                        .await;
                } else {
                    // Chunked response without Content-Length exceeding MAX_IMAGE_PAYLOAD_BYTES.
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                        .await;
                    let chunk = vec![b'A'; 1024 * 1024];
                    let hdr = format!("{:x}\r\n", chunk.len());
                    for _ in 0..35 {
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || sock.write_all(&chunk).await.is_err()
                            || sock.write_all(b"\r\n").await.is_err()
                        {
                            break;
                        }
                    }
                    let _ = sock.write_all(b"0\r\n\r\n").await;
                }
            });
        }
    });

    let no_redir_client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let allow_local = MediaSecurityPolicy {
        allowed_local_dirs: Vec::new(),
        allow_private_urls: true,
    };

    let redir_part = ImagePart {
        url: Some(format!("http://{addr}/redirect")),
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    };
    let err = decode_image_part_with_policy(
        &redir_part,
        &no_redir_client,
        &allow_local,
        Transparency::OverWhite,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("redirect"));

    let bomb_part = ImagePart {
        url: Some(format!("http://{addr}/chunked-bomb")),
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    };
    let err = decode_image_part_with_policy(
        &bomb_part,
        &no_redir_client,
        &allow_local,
        Transparency::OverWhite,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("exceeds"));

    server.abort();
}

#[tokio::test]
async fn test_dns_lookup_timeout_and_ssrf_pinned_client_no_proxy() {
    use std::net::SocketAddr;
    use std::time::Duration;

    use crate::media_policy::{build_ssrf_pinned_client, timeout_lookup_host};

    // 1. Stalled DNS lookup fails promptly when timeout expires.
    let stalled = timeout_lookup_host(
        "tarpit.invalid",
        443,
        Duration::from_millis(25),
        std::future::pending::<std::io::Result<Vec<SocketAddr>>>(),
    )
    .await
    .unwrap_err();
    assert!(
        stalled.to_string().contains("timed out"),
        "expected timeout diagnostic, got: {stalled}"
    );

    // 2. Normal lookup completes within timeout.
    let ok = timeout_lookup_host(
        "127.0.0.1",
        80,
        Duration::from_secs(2),
        tokio::net::lookup_host(("127.0.0.1", 80)),
    )
    .await
    .unwrap();
    assert!(!ok.is_empty());

    // 3. SSRF-pinned client disables env proxies (`.no_proxy()`) and hits the pinned addr directly.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 512];
            let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await;
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")
                .await;
        }
    });
    let client =
        build_ssrf_pinned_client("pinned.example", Some(&[addr]), Duration::from_secs(2)).unwrap();
    let resp = client
        .get(format!("http://pinned.example:{}/img.png", addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert_eq!(resp.text().await.unwrap(), "OK");
    server.abort();
}

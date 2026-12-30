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

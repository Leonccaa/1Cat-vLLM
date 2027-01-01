// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for single-pass ENGRAM_RESP_PARTIAL & split_row==0 retry logic.

use super::*;

fn synth_row(rid: u64) -> [u8; DSV41_ENGRAM_ROW_BYTES] {
    let mut row = [0u8; DSV41_ENGRAM_ROW_BYTES];
    for (b, slot) in row.iter_mut().enumerate() {
        *slot = ((rid.wrapping_mul(37) + (b as u64)) & 0xFF) as u8;
    }
    row
}

fn verify_partial_frame(frame: &[u8], ids: &[u64]) -> Vec<usize> {
    let count = ids.len();
    let bmp_len = count.div_ceil(8);
    assert!(frame.len() >= 12 + bmp_len);
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    let resp_count = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) as usize;
    let flags = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]);
    assert_eq!(magic, ENGRAM_PEER_MAGIC);
    assert_eq!(resp_count, count);
    assert_eq!(flags, ENGRAM_RESP_PARTIAL);

    let bmp = &frame[12..12 + bmp_len];
    let mut hits = Vec::new();
    for i in 0..count {
        if ((bmp[i >> 3] >> (i & 7)) & 1) != 0 {
            hits.push(i);
        }
    }
    assert_eq!(
        frame.len(),
        12 + bmp_len + hits.len() * DSV41_ENGRAM_ROW_BYTES,
        "partial response payload bytes must match bitmap popcount 1-to-1"
    );
    let body = &frame[12 + bmp_len..];
    for (k, &idx) in hits.iter().enumerate() {
        let got = &body[k * DSV41_ENGRAM_ROW_BYTES..(k + 1) * DSV41_ENGRAM_ROW_BYTES];
        assert_eq!(got, &synth_row(ids[idx]), "row mismatch at hit index {idx}");
    }
    hits
}

#[test]
fn partial_response_single_pass_prevents_double_read_toctou() {
    let row0 = synth_row(10);
    let row1 = synth_row(20);
    let row2 = synth_row(30);
    let ids = [10u64, 20, 30, 99];
    let calls = [
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ];

    // Simulate a concurrent RAM slab publish: row 20 returns `None` on call 1 and would return
    // `Some(&row1)` if probed a second time. Single-pass encoding must probe each row ONCE so
    // row 20 is neither marked in the bitmap nor emitted in the payload.
    let mut out_buf = Vec::new();
    encode_partial_response(
        &ids,
        |rid| match rid {
            10 => {
                calls[0].fetch_add(1, Ordering::Relaxed);
                Some(row0.as_slice())
            }
            20 => {
                let prev = calls[1].fetch_add(1, Ordering::Relaxed);
                (prev != 0).then_some(row1.as_slice())
            }
            30 => {
                calls[2].fetch_add(1, Ordering::Relaxed);
                Some(row2.as_slice())
            }
            _ => {
                calls[3].fetch_add(1, Ordering::Relaxed);
                None
            }
        },
        &mut out_buf,
    );

    for (i, c) in calls.iter().enumerate() {
        assert_eq!(
            c.load(Ordering::Relaxed),
            1,
            "row index {i} must be resolved exactly once"
        );
    }
    let hits = verify_partial_frame(&out_buf, &ids);
    assert_eq!(hits, vec![0, 2]);
}

#[test]
fn partial_response_stays_framed_during_concurrent_slab_chunk_publishes() {
    let total_rows = 128u64;
    let slab = Arc::new(ChunkedRowSlab::new(0, total_rows, 4));
    let writer_slab = Arc::clone(&slab);

    let loader = thread::spawn(move || {
        for cid in 0..32usize {
            let mut chunk = vec![0u8; 4 * DSV41_ENGRAM_ROW_BYTES];
            for local in 0..4usize {
                let rid = (cid * 4 + local) as u64;
                let off = local * DSV41_ENGRAM_ROW_BYTES;
                chunk[off..off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(&synth_row(rid));
            }
            let _ = writer_slab.chunks[cid].set(chunk);
            thread::yield_now();
        }
    });

    let ids: Vec<u64> = (0..136).step_by(3).collect();
    let mut out_buf = Vec::new();
    for _ in 0..128 {
        encode_partial_response(&ids, |rid| slab.get_row(rid), &mut out_buf);
        let _ = verify_partial_frame(&out_buf, &ids);
    }
    loader.join().unwrap();
}

#[test]
fn full_peer_split_row_zero_retries_transient_failures_and_recovers() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let attempts_seen = Arc::new(AtomicUsize::new(0));
    let seen_c = Arc::clone(&attempts_seen);

    let server = thread::spawn(move || {
        for conn_idx in 0..3usize {
            let (mut sock, _) = listener.accept().unwrap();
            seen_c.fetch_add(1, Ordering::SeqCst);
            let mut hdr = [0u8; 8];
            let _ = sock.read_exact(&mut hdr);
            let count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
            let mut id_bytes = vec![0u8; count * 8];
            let _ = sock.read_exact(&mut id_bytes);

            if conn_idx == 0 {
                // Attempt 1 (fresh connection): abrupt close before response.
                drop(sock);
            } else if conn_idx == 1 {
                // Attempt 2: truncated header simulating transient TCP/IO error.
                let _ = sock.write_all(&ENGRAM_PEER_MAGIC.to_le_bytes());
                drop(sock);
            } else {
                // Attempt 3: full valid response.
                let mut resp = Vec::with_capacity(12 + count * DSV41_ENGRAM_ROW_BYTES);
                resp.extend_from_slice(&ENGRAM_PEER_MAGIC.to_le_bytes());
                resp.extend_from_slice(&(count as u32).to_le_bytes());
                resp.extend_from_slice(&ENGRAM_RESP_ALL_HIT.to_le_bytes());
                for &chunk in id_bytes.as_chunks::<8>().0 {
                    let rid = u64::from_le_bytes(chunk);
                    resp.extend_from_slice(&synth_row(rid));
                }
                sock.write_all(&resp).unwrap();
            }
        }
    });

    let query_ids = [5u64, 17, 42];
    let mut dst = vec![0u8; query_ids.len() * DSV41_ENGRAM_ROW_BYTES];
    let client = EngramPeerClient::new(addr.to_string(), 0);
    let misses = client.fetch_rows(&query_ids, &mut dst);
    server.join().unwrap();

    assert!(misses.is_empty(), "split_row==0 must recover on attempt 3");
    assert_eq!(attempts_seen.load(Ordering::SeqCst), 3);
    for (i, &rid) in query_ids.iter().enumerate() {
        let got = &dst[i * DSV41_ENGRAM_ROW_BYTES..(i + 1) * DSV41_ENGRAM_ROW_BYTES];
        assert_eq!(got, &synth_row(rid));
    }

    // Contrast: `split_row > 0` keeps fast-path disk fallback on fresh-connection failure.
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let fast_seen = Arc::new(AtomicUsize::new(0));
    let fast_seen_c = Arc::clone(&fast_seen);
    let server2 = thread::spawn(move || {
        let (mut sock, _) = listener2.accept().unwrap();
        fast_seen_c.fetch_add(1, Ordering::SeqCst);
        let mut hdr = [0u8; 8];
        let _ = sock.read_exact(&mut hdr);
        drop(sock);
    });
    let mut dst2 = vec![0u8; query_ids.len() * DSV41_ENGRAM_ROW_BYTES];
    let fast_client = EngramPeerClient::new(addr2.to_string(), 100);
    let fast_misses = fast_client.fetch_rows(&query_ids, &mut dst2);
    server2.join().unwrap();
    assert_eq!(fast_misses, vec![0, 1, 2]);
    assert_eq!(fast_seen.load(Ordering::SeqCst), 1);
}

#[test]
fn full_peer_split_row_zero_retries_connect_failures_with_bounded_backoff() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let closed_addr = listener.local_addr().unwrap();
    drop(listener);

    let client = EngramPeerClient::new(closed_addr.to_string(), 0);
    let mut dst = vec![0u8; 2 * DSV41_ENGRAM_ROW_BYTES];
    let t0 = Instant::now();
    let misses = client.fetch_rows(&[1, 2], &mut dst);
    let elapsed = t0.elapsed();

    assert_eq!(misses, vec![0, 1]);
    assert!(
        elapsed >= Duration::from_millis(600),
        "expected bounded backoff (~700ms across 3 retries), got {elapsed:?}"
    );
}

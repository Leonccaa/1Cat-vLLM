// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Independent scalar oracle for all three image-pipeline QKV layouts.
use anyhow::Result;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session, dense_vision::DenseAttention, mem};
use onecat_weights::{f16_to_f32, f32_to_f16};

#[test]
#[ignore = "requires SM70"]
fn dense_attention_matches_scalar_reference() -> Result<()> {
    let s = Session::new(0)?;
    s.bind_thread()?;
    let stream = s.compute_stream();
    for (dim, heads, kv, pairs, causal, interleaved, batch, seq, padded) in [
        (128, 4, 2, 64, true, false, 2usize, 11usize, false),
        (128, 2, 2, 48, false, false, 2, 11, false),
        (128, 2, 2, 48, false, false, 1, 131, false),
        (128, 2, 2, 48, false, false, 1, 131, true),
        (128, 1, 1, 48, false, false, 1, 136, true),
        (128, 1, 1, 48, false, false, 1, 1025, true),
        (128, 2, 2, 48, false, false, 1, 1025, true),
        (128, 2, 2, 48, false, false, 1, 1075, true),
        (128, 2, 2, 48, false, false, 1, 2091, true),
        (128, 2, 2, 48, false, false, 1, 4147, true),
        (128, 2, 2, 48, false, false, 1, 4609, true),
        (64, 2, 2, 16, false, true, 2, 11, false),
    ] {
        let stride = (heads + 2 * kv) * dim;
        let input: Vec<u16> = (0..batch * seq * stride)
            .map(|i| f32_to_f16((i as f32 * 0.113).sin()))
            .collect();
        let angles: Vec<f32> = (0..seq * pairs)
            .flat_map(|i| {
                let a = (i / pairs) as f32 / (1 + i % pairs) as f32;
                [a.cos(), a.sin()]
            })
            .collect();
        let x = s.alloc_buffer(input.len() * 2)?;
        let r = s.alloc_buffer(angles.len() * 4)?;
        mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&x), &input, stream)?;
        mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&r), &angles, stream)?;
        let n = batch * seq * heads;
        let rows = if padded {
            batch * seq.next_multiple_of(8) * heads
        } else {
            n
        };
        let qkv = s.alloc_buffer(6 * rows * dim)?;
        let prob = s.alloc_buffer(2 * rows * seq.next_multiple_of(8))?;
        let out = s.alloc_buffer(2 * rows * dim)?;
        let attn = DenseAttention {
            batch,
            seq,
            heads,
            kv,
            dim,
            eps: 1e-5,
            causal,
            interleaved,
            norms: None,
            rope: Some((&r, pairs)),
        };
        attn.forward(&s, &x, &qkv, &prob, &out)?;
        let mut actual = vec![0u16; n * dim];
        mem::memcpy_d2h_slice_async(&mut actual, DevicePtr::from_buf(&out), stream)?;
        s.sync()?;
        if rows > n {
            // Force the legacy geometry with a minimally sized QKV buffer.
            let minimal = s.alloc_buffer(6 * n * dim)?;
            attn.forward(&s, &x, &minimal, &prob, &out)?;
            let mut reference = vec![0u16; n * dim];
            mem::memcpy_d2h_slice_async(&mut reference, DevicePtr::from_buf(&out), stream)?;
            s.sync()?;
            let mismatches = reference
                .iter()
                .zip(&actual)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(mismatches, 0, "padding changed output for seq={seq}");
        }
        for b in 0..batch {
            for h in 0..heads {
                let group = h * kv / heads;
                let ids = if interleaved {
                    [3 * h, 3 * h + 1, 3 * h + 2]
                } else {
                    [h, heads + group, heads + kv + group]
                };
                let vector = |t: usize, part: usize| {
                    let off = (b * seq + t) * stride + ids[part] * dim;
                    let mut row: Vec<f32> = input[off..off + dim]
                        .iter()
                        .copied()
                        .map(f16_to_f32)
                        .collect();
                    if part < 2 {
                        let rms =
                            (row.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-5).sqrt();
                        for v in &mut row {
                            *v /= rms;
                        }
                        for p in 0..pairs {
                            let c = angles[2 * (t * pairs + p)];
                            let d = angles[2 * (t * pairs + p) + 1];
                            let (u, v) = (row[p], row[p + pairs]);
                            row[p] = u * c - v * d;
                            row[p + pairs] = u * d + v * c;
                        }
                    }
                    row
                };
                for t in 0..seq {
                    if seq > 256 && t != 0 && t != seq / 2 && t != seq - 1 {
                        continue;
                    }
                    let q = vector(t, 0);
                    let mut z = 0.;
                    let mut expected = vec![0.; dim];
                    for j in 0..if causal { t + 1 } else { seq } {
                        let score = q.iter().zip(vector(j, 1)).map(|(x, y)| x * y).sum::<f32>()
                            / (dim as f32).sqrt();
                        let p = score.exp();
                        z += p;
                        for (sum, v) in expected.iter_mut().zip(vector(j, 2)) {
                            *sum += p * v;
                        }
                    }
                    let off = ((b * seq + t) * heads + h) * dim;
                    for (&a, e) in actual[off..off + dim].iter().zip(expected) {
                        let err = (f16_to_f32(a) - e / z).abs();
                        assert!(err < 0.006, "dim={dim} b={b} h={h} t={t} abs={err}");
                    }
                }
            }
        }
    }
    Ok(())
}

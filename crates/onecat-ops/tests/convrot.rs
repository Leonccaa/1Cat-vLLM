// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use anyhow::Result;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session, dense_vision, mem};

#[test]
#[ignore = "requires SM70"]
fn regular_hadamard_matches_direct_product() -> Result<()> {
    let s = Session::new(0)?;
    s.bind_thread()?;
    for rows in [2usize, 8] {
        // Exercise both the generic kernel and two full vectorized blocks.
        let codes: Vec<i8> = (0..rows * 512)
            .map(|i| match i / 256 {
                0 => i8::MIN,
                1 => i8::MAX,
                2 | 3 => {
                    let negative = (i & (i >> 1) & 0x55).count_ones() % 2 != 0;
                    if negative ^ (i >= 768) {
                        i8::MIN
                    } else {
                        i8::MAX
                    }
                }
                _ => ((i * i + 31 * i + 7) % 256) as i8,
            })
            .collect();
        let scale = [0.5f32, 0.125, 1., 0.25, 0.5, 0.25, 0.5, 0.125];
        let x = s.alloc_buffer(codes.len())?;
        let y = s.alloc_buffer(2 * codes.len())?;
        let sc = s.alloc_buffer(4 * rows)?;
        let stream = s.compute_stream();
        mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&x), &codes, stream)?;
        mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&sc), &scale[..rows], stream)?;
        dense_vision::unpack(&s, &x, &sc, &y, rows, 512)?;
        let mut out = vec![0_u16; codes.len()];
        mem::memcpy_d2h_slice_async(&mut out, DevicePtr::from_buf(&y), stream)?;
        s.sync()?;
        for (i, &bits) in out.iter().enumerate() {
            let mut dot = 0i32;
            for j in 0..256 {
                let mut val = i32::from(codes[i / 256 * 256 + j]);
                for shift in [0, 2, 4, 6] {
                    if ((i ^ j) >> shift) & 3 == 3 {
                        val = -val;
                    }
                }
                dot += val;
            }
            let expected = dot as f32 * scale[i / 512] / 16.;
            let exp = (bits >> 10) & 31;
            let actual = if exp == 0 {
                0.
            } else {
                f32::from_bits(
                    ((u32::from(bits) & 0x8000) << 16)
                        | ((u32::from(exp) + 112) << 23)
                        | ((u32::from(bits) & 1023) << 13),
                )
            };
            assert!(
                (actual - expected).abs() <= expected.abs() * 0.0005,
                "element {i}: {actual} vs {expected}"
            );
        }
    }
    Ok(())
}

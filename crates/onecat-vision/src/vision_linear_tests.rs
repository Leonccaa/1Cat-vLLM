// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the quantized tower layer (`VisionLinear` on `LinearWeight`): an NVFP4 weight with a bias
// must give the result of the FP16 layer that holds the exactly dequantized weight, at a row count
// that takes the dequantize-then-GEMM path (more than 16 rows). The same test with one code changed
// must fail, so the comparison can tell the weights apart.
//
//   cargo test -p onecat-vision --locked -- --ignored --test-threads=1 vision_linear

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use std::sync::Arc;

use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, DeviceView, OnecatQuantLayout, OnecatStream, Session,
};
use onecat_weights::pack_ops::{dequant_nvfp4_to_fp16, f32_to_fp8_e4m3};
use onecat_weights::{LinearWeight, f16_to_f32, f32_to_f16};

use crate::tower_types::VisionLinear;

const N: usize = 96;
const K: usize = 256;
const ROWS: usize = 300;
/// The tower layer runs the same dequantized values through two GEMMs (dequantize kernel plus GEMM
/// against the FP16 GEMM): both accumulate in FP32 and round once to FP16, so the results agree to
/// the FP16 rounding of the output (2^-11 relative to the larger of the value and 1).
const TOLERANCE: f32 = 1.0 / 1024.0;

fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state >> 8
}

fn upload_bytes(sess: &Session, host: &[u8], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(host.len())?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, stream)?;
    Ok(buf)
}

fn upload_halves(sess: &Session, host: &[u16], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(host.len() * 2)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, stream)?;
    Ok(buf)
}

struct Weights {
    codes: Vec<u8>,
    scales: Vec<u8>,
    global_scale: f32,
}

fn weights() -> Weights {
    let mut state = 12_345u32;
    let codes = (0..N * K / 2).map(|_| lcg(&mut state) as u8).collect();
    // Block scales from 0.25 to 2.0 in E4M3, a global scale that is not a power of two.
    let scales = (0..N * K / 16)
        .map(|_| f32_to_fp8_e4m3(0.25 + (lcg(&mut state) % 8) as f32 * 0.25))
        .collect();
    Weights {
        codes,
        scales,
        global_scale: 0.0173,
    }
}

fn run(weights: &Weights, nvfp4_codes: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();

    let reference =
        dequant_nvfp4_to_fp16(&weights.codes, &weights.scales, N, K, weights.global_scale)?;
    let mut state = 777u32;
    let input: Vec<u16> = (0..ROWS * K)
        .map(|_| f32_to_f16((lcg(&mut state) as f32 / (1u32 << 24) as f32 - 0.5) * 4.0))
        .collect();
    let bias: Vec<u16> = (0..N).map(|i| f32_to_f16(0.01 * i as f32 - 0.4)).collect();

    let d_input = upload_halves(&sess, &input, stream)?;
    let d_bias = upload_halves(&sess, &bias, stream)?;
    let d_ref_weight = upload_bytes(&sess, &reference, stream)?;
    let d_codes = upload_bytes(&sess, nvfp4_codes, stream)?;
    let d_scales = upload_bytes(&sess, &weights.scales, stream)?;

    let quantized = VisionLinear {
        weight: LinearWeight::Nvfp4 {
            codes: DevicePtr::from_buf(&d_codes),
            scales: DevicePtr::from_buf(&d_scales),
            global_scale: weights.global_scale,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
            n: N as i32,
            k: K as i32,
        },
        bias: Some(DevicePtr::from_buf(&d_bias)),
    };
    let fp16 = VisionLinear::fp16(
        DevicePtr::from_buf(&d_ref_weight),
        Some(DevicePtr::from_buf(&d_bias)),
        N as i32,
        K as i32,
    );
    let workspace = DeviceView::of(Arc::new(
        sess.alloc_buffer(quantized.gemm_workspace_bytes())?,
    ));
    let no_workspace = DeviceView::of(Arc::new(sess.alloc_buffer(0)?));
    let d_got = sess.alloc_buffer(ROWS * N * 2)?;
    let d_want = sess.alloc_buffer(ROWS * N * 2)?;
    // The quantized GEMMs have no accumulate form: asking for one is an error, not a silent overwrite.
    assert!(
        quantized
            .forward(
                &sess,
                DevicePtr::from_buf(&d_input),
                DeviceMutPtr::from_buf(&d_got),
                ROWS as i32,
                1.0,
                &workspace,
                stream,
            )
            .is_err()
    );
    quantized.forward(
        &sess,
        DevicePtr::from_buf(&d_input),
        DeviceMutPtr::from_buf(&d_got),
        ROWS as i32,
        0.0,
        &workspace,
        stream,
    )?;
    fp16.forward(
        &sess,
        DevicePtr::from_buf(&d_input),
        DeviceMutPtr::from_buf(&d_want),
        ROWS as i32,
        0.0,
        &no_workspace,
        stream,
    )?;
    let download = |buf: &DeviceBuffer| -> Result<Vec<f32>> {
        let mut host = vec![0u16; ROWS * N];
        ops_mem::memcpy_d2h_slice_async(&mut host, DevicePtr::from_buf(buf), stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(host.into_iter().map(f16_to_f32).collect())
    };
    Ok((download(&d_got)?, download(&d_want)?))
}

fn worst_error(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "needs a GPU"]
fn vision_linear_nvfp4_matches_the_dequantized_fp16_layer_gpu() -> Result<()> {
    let w = weights();
    let (got, want) = run(&w, &w.codes)?;
    let worst = worst_error(&got, &want);
    eprintln!("nvfp4 layer against the FP16 layer: worst relative error {worst:.3e}");
    assert!(worst <= TOLERANCE, "worst {worst} above {TOLERANCE}");
    Ok(())
}

#[test]
#[ignore = "needs a GPU"]
fn vision_linear_comparison_fails_for_other_codes_gpu() -> Result<()> {
    let w = weights();
    let mut other = w.codes.clone();
    // One byte of the first row: both of its elements change.
    other[0] ^= 0x77;
    let (got, want) = run(&w, &other)?;
    let worst = worst_error(&got, &want);
    eprintln!("changed codes: worst relative error {worst:.3e}");
    assert!(
        worst > 4.0 * TOLERANCE,
        "a changed code must be visible: worst {worst}"
    );
    Ok(())
}

#[test]
fn a_quantized_vision_linear_needs_the_dequantized_weight_as_workspace() {
    let layer = VisionLinear {
        weight: LinearWeight::Nvfp4 {
            codes: DevicePtr::from_raw(std::ptr::null()),
            scales: DevicePtr::from_raw(std::ptr::null()),
            global_scale: 1.0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
            n: 16,
            k: 16,
        },
        bias: None,
    };
    assert_eq!(layer.gemm_workspace_bytes(), 16 * 16 * 2);
    let fp16 = VisionLinear::fp16(DevicePtr::from_raw(std::ptr::null()), None, 16, 16);
    assert_eq!(fp16.gemm_workspace_bytes(), 0);
}

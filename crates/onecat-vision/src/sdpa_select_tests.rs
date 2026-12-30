// SPDX-License-Identifier: Apache-2.0
// GPU tests of the attention choice of the vision towers (`onecat_ops::vision::varlen_sdpa`) at the
// shapes the towers run: the chosen kernel against the FP32 kernel (`varlen_sdpa_fp16`).
//
//   cargo test -p onecat-vision --locked -- --ignored --test-threads=1 sdpa_select

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::vision::{self as ops_vision, VARLEN_SDPA_TC_MIN_TOKENS};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatVisionSdpaDesc, Session};
use onecat_weights::{f16_to_f32, f32_to_f16};

struct Shape {
    label: &'static str,
    heads: i32,
    head_dim: i32,
    images: &'static [i32],
    // true: the tower op must take a tensor-core kernel, so its output differs from the CUDA-core
    // kernel (probabilities rounded to FP16); false: it must take the FP32 kernel, bit for bit.
    tensor_core: bool,
}

fn pseudo_random_half(len: usize, seed: u32, amplitude: f32) -> Vec<u16> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f32 / (1u32 << 24) as f32;
            f32_to_f16((unit * 2.0 - 1.0) * amplitude)
        })
        .collect()
}

fn upload(sess: &Session, host: &[u16], stream: onecat_ops::OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(host.len() * 2)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, stream)?;
    Ok(buf)
}

fn run_case(sess: &Session, shape: &Shape, seed: u32) -> Result<()> {
    let stream = sess.compute_stream();
    let total: i32 = shape.images.iter().sum();
    let mut cu = vec![0i32];
    for n in shape.images {
        cu.push(cu.last().copied().unwrap_or(0) + n);
    }
    let len = total as usize * shape.heads as usize * shape.head_dim as usize;
    let q = upload(sess, &pseudo_random_half(len, seed, 1.5), stream)?;
    let k = upload(sess, &pseudo_random_half(len, seed + 1, 1.5), stream)?;
    let v = upload(sess, &pseudo_random_half(len, seed + 2, 1.0), stream)?;
    let cu_buf = sess.alloc_buffer(cu.len() * 4)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&cu_buf), &cu, stream)?;
    let chosen = sess.alloc_buffer(len * 2)?;
    // The FP32 op has its own tensor-core kernel for 16-byte aligned buffers of large images: the
    // reference of a tensor-core shape sits 8 bytes off, which only the CUDA-core kernel accepts.
    let shift = if shape.tensor_core { 8 } else { 0 };
    let shifted = |buf: &DeviceBuffer| -> Result<DeviceBuffer> {
        let out = sess.alloc_buffer(len * 2 + shift)?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&out, shift),
            DevicePtr::from_buf(buf),
            len * 2,
            stream,
        )?;
        Ok(out)
    };
    let (ref_q, ref_k, ref_v) = (shifted(&q)?, shifted(&k)?, shifted(&v)?);
    let reference = sess.alloc_buffer(len * 2 + shift)?;
    let desc = |q, k, v, output: &DeviceBuffer, off| OnecatVisionSdpaDesc {
        q: DevicePtr::from_buf_offset(q, off).as_ptr(),
        k: DevicePtr::from_buf_offset(k, off).as_ptr(),
        v: DevicePtr::from_buf_offset(v, off).as_ptr(),
        cu_seqlens: DevicePtr::from_buf(&cu_buf).as_typed_ptr::<i32>(),
        output: DeviceMutPtr::from_buf_offset(output, off).as_mut_ptr(),
        total_tokens: total,
        num_images: shape.images.len() as i32,
        num_heads: shape.heads,
        head_dim: shape.head_dim,
        softmax_scale: 1.0 / (shape.head_dim as f32).sqrt(),
    };
    ops_vision::varlen_sdpa(&desc(&q, &k, &v, &chosen, 0), stream)?;
    ops_vision::varlen_sdpa_fp16(&desc(&ref_q, &ref_k, &ref_v, &reference, shift), stream)?;
    let download = |buf: &DeviceBuffer, off: usize| -> Result<Vec<u16>> {
        let mut host = vec![0u16; len];
        let src = DevicePtr::from_buf_offset(buf, off);
        ops_mem::memcpy_d2h_slice_async(&mut host, src, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(host)
    };
    let (got, want) = (download(&chosen, 0)?, download(&reference, shift)?);

    if !shape.tensor_core {
        assert_eq!(
            got, want,
            "{}: expected the FP32 kernel, bit for bit",
            shape.label
        );
        return Ok(());
    }
    assert_ne!(
        got, want,
        "{}: output equals the FP32 kernel bit for bit, the tensor-core kernel did not run",
        shape.label
    );
    // Per element, the FP16 rounding of P and of the output bound the difference by
    // 2^-11 * (max|v| + 2 max|O_ref|); allow twice that (the bound of test_vision_attn_tc).
    let max_v = download(&v, 0)?
        .iter()
        .map(|&x| f16_to_f32(x).abs())
        .fold(0.0f32, f32::max);
    let max_ref = want
        .iter()
        .map(|&x| f16_to_f32(x).abs())
        .fold(0.0f32, f32::max);
    let limit = 2.0 * (max_v + 2.0 * max_ref) / 2048.0;
    let (mut max_abs, mut num, mut den) = (0.0f32, 0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(&want) {
        let (a, b) = (f16_to_f32(a), f16_to_f32(b));
        max_abs = max_abs.max((a - b).abs());
        num += f64::from(a - b).powi(2);
        den += f64::from(b).powi(2);
    }
    let rel_l2 = (num / den).sqrt();
    eprintln!(
        "{}: max_abs {max_abs:.2e} (limit {limit:.2e}) rel_l2 {rel_l2:.2e}",
        shape.label
    );
    assert!(
        max_abs <= limit,
        "{}: max_abs {max_abs} above {limit}",
        shape.label
    );
    assert!(
        rel_l2 <= 2e-3,
        "{}: rel_l2 {rel_l2} above 2e-3",
        shape.label
    );
    Ok(())
}

/// The shapes of the towers on main: Pixtral (1024 hidden, 16 heads, a 1024 x 1024 image is 4096
/// patches), the DeepSeek ViT (16 heads, one image per call), Inkling-2 (16 heads, up to 1280 tokens
/// per image, several images in one batch), a tower with head_dim 72 (the Qwen-VL style
/// tower.rs config), the window blocks of the Muse-Glimmer tower (a 48 x 64 patch picture in
/// windows of 32 x 32, the last column of windows empty; head_dim is hidden / heads of the pack,
/// 96 for 1536 / 16, and the same windows on a TP2 rank of a head_dim 64 config) and a batch
/// below the minimum token count.
#[test]
#[ignore = "needs a GPU"]
fn sdpa_select_matches_the_fp32_kernel_at_tower_shapes_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let shapes = [
        Shape {
            label: "pixtral 64x64 patches",
            heads: 16,
            head_dim: 64,
            images: &[4096],
            tensor_core: true,
        },
        Shape {
            label: "deepseek vit 1024 tokens",
            heads: 16,
            head_dim: 64,
            images: &[1024],
            tensor_core: true,
        },
        Shape {
            label: "inkling2 two images 1280 + 700",
            heads: 16,
            head_dim: 64,
            images: &[1280, 700],
            tensor_core: true,
        },
        Shape {
            label: "four images, one empty",
            heads: 16,
            head_dim: 64,
            images: &[300, 0, 77, 1024],
            tensor_core: true,
        },
        Shape {
            label: "minimum token count",
            heads: 16,
            head_dim: 64,
            images: &[VARLEN_SDPA_TC_MIN_TOKENS],
            tensor_core: true,
        },
        Shape {
            label: "below the minimum token count",
            heads: 16,
            head_dim: 64,
            images: &[VARLEN_SDPA_TC_MIN_TOKENS - 1],
            tensor_core: false,
        },
        Shape {
            label: "head_dim 72 (FP32 kernel)",
            heads: 16,
            head_dim: 72,
            images: &[1024],
            tensor_core: false,
        },
        Shape {
            label: "muse-glimmer windows, head_dim 96 (FP32 kernel)",
            heads: 16,
            head_dim: 96,
            images: &[1024, 1024, 0, 512, 512, 0],
            tensor_core: false,
        },
        Shape {
            label: "muse-glimmer windows, head_dim 64, 8 heads of a TP2 rank",
            heads: 8,
            head_dim: 64,
            images: &[1024, 1024, 0, 512, 512, 0],
            tensor_core: true,
        },
    ];
    for (i, shape) in shapes.iter().enumerate() {
        run_case(&sess, shape, 7 + 10 * i as u32)?;
    }
    Ok(())
}

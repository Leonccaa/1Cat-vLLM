// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Card tests of where the drafter's cos/sin rows come from: a table lent by the target is read as
// it is, and without one the rows of a step are held against the table of every position (the rows
// themselves at the end of a long context, the KV the consumers write from them, and the time a
// step takes with either).

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use onecat_ops::attention::{self as ops_attn};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatKvCodec, OnecatQkNormRopeKvDesc,
    OnecatSpecCtxKvWriteDesc, OnecatStream, Session,
};

use super::{DFlash2Rope, StepRope};

/// The GLM-5.4 / Qwen3.8 drafters' head and the longest context a server is started with.
const HEAD_DIM: i32 = 128;
const MAX_POSITION: usize = 1_048_576;
const THETAS: [f64; 2] = [10_000.0, 10_000_000.0];
const LAYERS: usize = 5;
const KV_HEADS: i32 = 2;
const BLOCK_SIZE: i32 = 16;

fn upload_i32(sess: &Session, values: &[i32], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(values.len() * 4)?;
    buf.copy_from_host_slice(values, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(buf)
}

fn upload_fp16(
    sess: &Session,
    len: usize,
    seed: u16,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    // Finite FP16 patterns of magnitude below 2.
    let values: Vec<u16> = (0..len)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(u32::from(seed));
            ((x >> 7) as u16 & 0x83FF) | 0x3800 | ((x >> 3) as u16 & 0x0400)
        })
        .collect();
    let buf = sess.alloc_buffer(len * 2)?;
    buf.copy_from_host_slice(&values, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(buf)
}

fn download(buf: &DeviceBuffer, stream: OnecatStream) -> Result<Vec<u8>> {
    let mut host = vec![0u8; buf.len()];
    buf.copy_to_host_slice(&mut host, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(host)
}

fn zeroed(sess: &Session, bytes: usize, stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(bytes)?;
    ops_mem::memset_async(DeviceMutPtr::from_buf(&buf), 0, bytes, stream)?;
    Ok(buf)
}

fn full_table(sess: &Session, theta: f64, stream: OnecatStream) -> Result<DeviceBuffer> {
    let table = sess.alloc_buffer(MAX_POSITION * HEAD_DIM as usize * 4)?;
    ops_attn::rope_init_fp64_cache(
        DeviceMutPtr::from_buf(&table),
        MAX_POSITION as i32,
        HEAD_DIM,
        theta,
        1.0,
        stream,
    )?;
    Ok(table)
}

/// The positions of a step: unordered, ending in the last rows of the context.
fn step_positions(n: usize) -> Vec<i32> {
    let last = MAX_POSITION as i32 - 1;
    (0..n as i32)
        .map(|i| match i % 4 {
            0 => last - i / 4,
            1 => (i * 7919 + 13) % (last + 1),
            2 => i,
            _ => last - 4096 + i,
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn the_rows_of_the_last_positions_of_a_long_context_are_the_tables() -> Result<()> {
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let step = 1024;
    let row_bytes = HEAD_DIM as usize * 4;
    for theta in THETAS {
        let table = download(&full_table(&sess, theta, stream)?, stream)?;
        let rope = DFlash2Rope::init(&sess, None, MAX_POSITION, step, HEAD_DIM, theta, stream)?;
        let rows = rope.alloc_step_rows(&sess, step)?;
        let positions = step_positions(step);
        let d_positions = upload_i32(&sess, &positions, stream)?;
        let got = rope.fill_step(
            DevicePtr::from_buf(&d_positions),
            step as i32,
            &rows,
            stream,
        )?;
        let filled = download(&rows, stream)?;
        let differing = positions
            .iter()
            .enumerate()
            .filter(|&(r, &p)| {
                filled[r * row_bytes..][..row_bytes] != table[p as usize * row_bytes..][..row_bytes]
            })
            .count();
        println!("theta {theta}: {differing} of {step} rows differ from the table");
        assert_eq!(differing, 0);
        assert_eq!(
            got.cos_sin_cache.as_ptr(),
            DevicePtr::from_buf(&rows).as_ptr()
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs a GPU"]
fn a_step_the_rows_have_no_room_for_is_refused() -> Result<()> {
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let rope = DFlash2Rope::init(&sess, None, 4096, 64, HEAD_DIM, 10_000.0, stream)?;
    assert!(rope.alloc_step_rows(&sess, 65).is_err());
    let rows = rope.alloc_step_rows(&sess, 8)?;
    let d_positions = upload_i32(&sess, &step_positions(9), stream)?;
    let positions = DevicePtr::from_buf(&d_positions);
    assert!(rope.fill_step(positions, 9, &rows, stream).is_err());
    assert!(rope.fill_step(positions, 8, &rows, stream).is_ok());
    Ok(())
}

#[test]
#[ignore = "needs a GPU"]
fn a_lent_table_is_read_with_the_positions_themselves() -> Result<()> {
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let table = Arc::new(full_table(&sess, 10_000.0, stream)?);
    let rope = DFlash2Rope::init(
        &sess,
        Some(Arc::clone(&table)),
        MAX_POSITION,
        512,
        HEAD_DIM,
        10_000.0,
        stream,
    )?;
    // No rows of its own: the buffer of a step is empty, however long the step.
    let rows = rope.alloc_step_rows(&sess, 4096)?;
    assert_eq!(rows.len(), 0);
    let d_positions = upload_i32(&sess, &step_positions(8), stream)?;
    let positions = DevicePtr::from_buf(&d_positions);
    let got = rope.fill_step(positions, 8, &rows, stream)?;
    assert_eq!(
        got.cos_sin_cache.as_ptr(),
        DevicePtr::from_buf(&table).as_ptr()
    );
    assert_eq!(got.positions.as_ptr(), positions.as_ptr());
    Ok(())
}

/// The inputs of the two consumers of the rows: the fused K-norm/RoPE/KV write of one layer (draft
/// round and context chunk) and the all-layer context KV write.
struct Consumers {
    q_in: DeviceBuffer,
    k_in: DeviceBuffer,
    ctx_kv_in: DeviceBuffer,
    v: DeviceBuffer,
    norm_w: DeviceBuffer,
    slots: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    k_cache: Vec<DeviceBuffer>,
    v_cache: Vec<DeviceBuffer>,
    k_scales: Vec<DeviceBuffer>,
    v_scales: Vec<DeviceBuffer>,
    tokens: i32,
}

impl Consumers {
    fn new(sess: &Session, tokens: usize, stream: OnecatStream) -> Result<Self> {
        let dim = (KV_HEADS * HEAD_DIM) as usize;
        let slots: Vec<i32> = (0..tokens as i32).collect();
        let blocks = tokens.div_ceil(BLOCK_SIZE as usize);
        let kv_bytes = blocks * BLOCK_SIZE as usize * dim * 2;
        let scale_bytes = blocks * BLOCK_SIZE as usize * KV_HEADS as usize * 4;
        let per_layer = |bytes: usize| -> Result<Vec<DeviceBuffer>> {
            (0..LAYERS).map(|_| zeroed(sess, bytes, stream)).collect()
        };
        Ok(Self {
            q_in: upload_fp16(sess, tokens * dim, 1, stream)?,
            k_in: upload_fp16(sess, tokens * dim, 2, stream)?,
            ctx_kv_in: upload_fp16(sess, tokens * LAYERS * 2 * dim, 3, stream)?,
            v: upload_fp16(sess, tokens * dim, 4, stream)?,
            norm_w: upload_fp16(sess, HEAD_DIM as usize, 5, stream)?,
            slots: upload_i32(sess, &slots, stream)?,
            q: sess.alloc_buffer(tokens * dim * 2)?,
            k: sess.alloc_buffer(tokens * dim * 2)?,
            k_cache: per_layer(kv_bytes)?,
            v_cache: per_layer(kv_bytes)?,
            k_scales: per_layer(scale_bytes)?,
            v_scales: per_layer(scale_bytes)?,
            tokens: tokens as i32,
        })
    }

    /// Every layer of a draft round: Q and K turn by the rows, K and V go to the KV cache.
    fn layers(
        &self,
        cos_sin_cache: DevicePtr,
        positions: DevicePtr,
        codec: OnecatKvCodec,
        stream: OnecatStream,
    ) -> Result<()> {
        for d in 0..LAYERS {
            let desc = OnecatQkNormRopeKvDesc {
                q: DeviceMutPtr::from_buf(&self.q).as_mut_ptr(),
                k: DeviceMutPtr::from_buf(&self.k).as_mut_ptr(),
                v: DevicePtr::from_buf(&self.v).as_ptr(),
                q_norm_w: DevicePtr::from_buf(&self.norm_w).as_ptr(),
                k_norm_w: DevicePtr::from_buf(&self.norm_w).as_ptr(),
                cos_sin_cache: cos_sin_cache.as_ptr(),
                positions: positions.as_typed_ptr::<i32>(),
                slot_mapping: DevicePtr::from_buf(&self.slots).as_typed_ptr::<i32>(),
                k_cache: DeviceMutPtr::from_buf(&self.k_cache[d]).as_mut_ptr(),
                v_cache: DeviceMutPtr::from_buf(&self.v_cache[d]).as_mut_ptr(),
                k_scales: DeviceMutPtr::from_buf(&self.k_scales[d])
                    .as_mut_ptr()
                    .cast(),
                v_scales: DeviceMutPtr::from_buf(&self.v_scales[d])
                    .as_mut_ptr()
                    .cast(),
                num_tokens: self.tokens,
                num_q_heads: KV_HEADS,
                num_kv_heads: KV_HEADS,
                head_dim: HEAD_DIM,
                rotary_dim: HEAD_DIM,
                block_size: BLOCK_SIZE,
                rms_eps: 1.0e-6,
                gemma_norm: false,
                neox_style: true,
                kv_codec: codec,
            };
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.q),
                DevicePtr::from_buf(&self.q_in),
                self.q_in.len(),
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.k),
                DevicePtr::from_buf(&self.k_in),
                self.k_in.len(),
                stream,
            )?;
            ops_attn::qk_norm_rope_kv_write(&desc, stream)?;
        }
        Ok(())
    }

    /// The all-layer context KV write.
    fn all_layers(
        &self,
        cos_sin_cache: DevicePtr,
        positions: DevicePtr,
        codec: OnecatKvCodec,
        stream: OnecatStream,
    ) -> Result<()> {
        let norms: Vec<DevicePtr> = (0..LAYERS)
            .map(|_| DevicePtr::from_buf(&self.norm_w))
            .collect();
        let ptrs = |bufs: &[DeviceBuffer]| -> Vec<DeviceMutPtr> {
            bufs.iter().map(DeviceMutPtr::from_buf).collect()
        };
        let (k_cache, v_cache) = (ptrs(&self.k_cache), ptrs(&self.v_cache));
        let desc = OnecatSpecCtxKvWriteDesc {
            ctx_kv_all: DevicePtr::from_buf(&self.ctx_kv_in).as_ptr(),
            k_norm_ptrs: DevicePtr::slice_as_raw_ptrs(&norms),
            k_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&k_cache),
            v_cache_ptrs: DeviceMutPtr::slice_as_raw_ptrs(&v_cache),
            cos_sin_cache: cos_sin_cache.as_ptr(),
            positions: positions.as_typed_ptr::<i32>(),
            slot_mapping: DevicePtr::from_buf(&self.slots).as_typed_ptr::<i32>(),
            num_layers: LAYERS as i32,
            num_tokens: self.tokens,
            num_kv_heads: KV_HEADS,
            rms_eps: 1.0e-6,
        };
        if codec == OnecatKvCodec::ONECAT_KV_FP16 {
            return ops_attn::spec_ctx_kv_norm_rope_write(&desc, stream);
        }
        let (k_scales, v_scales) = (ptrs(&self.k_scales), ptrs(&self.v_scales));
        ops_attn::spec_ctx_kv_norm_rope_write_quant(
            &desc,
            Some(&k_scales),
            Some(&v_scales),
            HEAD_DIM,
            codec,
            stream,
        )
    }

    /// Everything the consumers wrote.
    fn written(&self, stream: OnecatStream) -> Result<Vec<u8>> {
        let mut out = download(&self.q, stream)?;
        out.extend(download(&self.k, stream)?);
        for bufs in [&self.k_cache, &self.v_cache, &self.k_scales, &self.v_scales] {
            for buf in bufs.iter() {
                out.extend(download(buf, stream)?);
            }
        }
        Ok(out)
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_kv_written_from_a_steps_rows_is_the_kv_written_from_the_table() -> Result<()> {
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let codecs = [
        OnecatKvCodec::ONECAT_KV_FP16,
        OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
        OnecatKvCodec::ONECAT_KV_FP8_E4M3,
    ];
    for theta in THETAS {
        let table = full_table(&sess, theta, stream)?;
        // One sequence's round, a round of many sequences and a full context chunk.
        for tokens in [8usize, 128, 512] {
            let rope =
                DFlash2Rope::init(&sess, None, MAX_POSITION, tokens, HEAD_DIM, theta, stream)?;
            let rows = rope.alloc_step_rows(&sess, tokens)?;
            let d_positions = upload_i32(&sess, &step_positions(tokens), stream)?;
            let positions = DevicePtr::from_buf(&d_positions);
            for codec in codecs {
                for all_layers in [false, true] {
                    let run = |rope_of: StepRope| -> Result<Vec<u8>> {
                        let c = Consumers::new(&sess, tokens, stream)?;
                        let (cache, at) = (rope_of.cos_sin_cache, rope_of.positions);
                        if all_layers {
                            c.all_layers(cache, at, codec, stream)?;
                        } else {
                            c.layers(cache, at, codec, stream)?;
                        }
                        c.written(stream)
                    };
                    let from_table = run(StepRope {
                        cos_sin_cache: DevicePtr::from_buf(&table),
                        positions,
                    })?;
                    let filled = rope.fill_step(positions, tokens as i32, &rows, stream)?;
                    let from_rows = run(filled)?;
                    assert!(
                        from_table.iter().any(|&b| b != 0),
                        "the consumers wrote nothing"
                    );
                    assert!(
                        from_table == from_rows,
                        "theta {theta}, {tokens} tokens, {codec:?}, all layers {all_layers}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// Wall time per step of `REPS` steps back to back on one stream, in microseconds.
fn step_us(stream: OnecatStream, mut step: impl FnMut() -> Result<()>) -> Result<f64> {
    const REPS: usize = 2000;
    ops_mem::stream_sync(stream)?;
    let start = Instant::now();
    for _ in 0..REPS {
        step()?;
    }
    ops_mem::stream_sync(stream)?;
    Ok(start.elapsed().as_secs_f64() * 1.0e6 / REPS as f64)
}

/// Time of one step's rope consumers (5 layers, FP16 KV) with the table (A) and with the step's
/// rows, their computation included (B), interleaved A B B A.
#[test]
#[ignore = "benchmark, needs a GPU"]
fn rope_rows_per_step_paired_benchmark() -> Result<()> {
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let theta = 10_000.0;
    let table = full_table(&sess, theta, stream)?;
    let codec = OnecatKvCodec::ONECAT_KV_FP16;
    for tokens in [8usize, 16, 32, 64, 128, 512] {
        let rope = DFlash2Rope::init(&sess, None, MAX_POSITION, tokens, HEAD_DIM, theta, stream)?;
        let rows = rope.alloc_step_rows(&sess, tokens)?;
        let d_positions = upload_i32(&sess, &step_positions(tokens), stream)?;
        let positions = DevicePtr::from_buf(&d_positions);
        let c = Consumers::new(&sess, tokens, stream)?;
        let from_table = || c.layers(DevicePtr::from_buf(&table), positions, codec, stream);
        let from_rows = || {
            let filled = rope.fill_step(positions, tokens as i32, &rows, stream)?;
            c.layers(filled.cos_sin_cache, filled.positions, codec, stream)
        };
        step_us(stream, from_table)?;
        step_us(stream, from_rows)?;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for _ in 0..5 {
            a.push(step_us(stream, from_table)?);
            b.push(step_us(stream, from_rows)?);
            b.push(step_us(stream, from_rows)?);
            a.push(step_us(stream, from_table)?);
        }
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        let (ma, mb) = (a[a.len() / 2], b[b.len() / 2]);
        println!(
            "rope step, {tokens} positions: table {ma:.2} us, rows {mb:.2} us, +{:.2} us \
             (fewer is better; min..max table {:.2}..{:.2}, rows {:.2}..{:.2})",
            mb - ma,
            a[0],
            a[a.len() - 1],
            b[0],
            b[b.len() - 1]
        );
    }
    Ok(())
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the tower's workspace and its row chunks, on a small tower with synthetic weights:
// row chunks and a workspace on views give the rows of an unchunked encode in buffers of its own,
// and the growth of the step's rows gives the encode's intermediates back first.
//
//   cargo test -p onecat-vision --locked -- --ignored --test-threads=1 tower_workspace

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, DeviceView, OnecatStream, Session};
use onecat_plan::{VisionBufferBytes, VisionBuffers};

use crate::preprocess::{PreparedVisionBatch, RgbImage};
use crate::tower::VisionTower;
use crate::tower_types::{
    VISION_ROWS_UNCHUNKED, VisionBlockWeights, VisionGatedMerger, VisionLayerNormWeights,
    VisionLinear, VisionMlpWeights, VisionProjector, VisionQkNormWeights, VisionTowerConfig,
    VisionTowerWeights,
};
use crate::workspace::{EncodeTarget, VisionWorkspace};
use onecat_weights::{f16_to_f32, f32_to_f16};

const HIDDEN: usize = 128;
const INTERMEDIATE: usize = 256;
const HEAD_DIM: usize = 64;
const PROJECTOR: usize = 384;
const TEXT: usize = 192;
/// Rows per chunk of the chunked tower: not a divisor of the batch's patches.
const CHUNK: usize = 96;
/// A chunk runs the same kernels on fewer rows, which may take another GEMM path: the results
/// agree to the FP16 rounding of the layers in between.
const CHUNK_TOLERANCE: f32 = 1.0 / 128.0;

fn config(rows_per_chunk: usize) -> VisionTowerConfig {
    VisionTowerConfig {
        hidden_size: HIDDEN,
        intermediate_size: INTERMEDIATE,
        num_layers: 2,
        num_heads: HIDDEN / HEAD_DIM,
        head_dim: HEAD_DIM,
        patch_size: 14,
        temporal_patch_size: 1,
        merge_size: 2,
        projector_hidden_size: PROJECTOR,
        text_hidden_size: TEXT,
        layer_norm_eps: 1e-6,
        rope_theta: 10000.0,
        neox_rope: true,
        merge_grouped_patches: false,
        dst_channel_first_patches: true,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        min_pixels: 28 * 28,
        max_pixels: 1024 * 28 * 28,
        rows_per_chunk,
    }
}

fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state >> 8
}

/// Device weights of the tower; `memory` owns what the weight pointers name.
struct Fixture<'a> {
    sess: &'a Session,
    memory: Vec<DeviceView>,
    state: u32,
}

impl Fixture<'_> {
    /// `len` FP16 values around `center`, spread over `width`.
    fn values(&mut self, len: usize, center: f32, width: f32) -> Result<DevicePtr> {
        let host: Vec<u16> = (0..len)
            .map(|_| {
                let unit = lcg(&mut self.state) as f32 / (1u32 << 24) as f32 - 0.5;
                f32_to_f16(center + unit * width)
            })
            .collect();
        let view = DeviceView::of(Arc::new(self.sess.alloc_buffer(len * 2)?));
        ops_mem::memcpy_h2d_slice_async(view.mut_ptr(), &host, self.sess.compute_stream())?;
        let ptr = view.ptr();
        self.memory.push(view);
        Ok(ptr)
    }

    fn linear(&mut self, out: usize, inn: usize, bias: bool) -> Result<VisionLinear> {
        let weight = self.values(out * inn, 0.0, 4.0 / (inn as f32).sqrt())?;
        let bias = if bias {
            Some(self.values(out, 0.0, 0.1)?)
        } else {
            None
        };
        Ok(VisionLinear::fp16(weight, bias, out as i32, inn as i32))
    }

    fn norm(&mut self, len: usize, beta: bool) -> Result<VisionLayerNormWeights> {
        Ok(VisionLayerNormWeights {
            gamma: self.values(len, 1.0, 0.2)?,
            beta: if beta {
                Some(self.values(len, 0.0, 0.1)?)
            } else {
                None
            },
        })
    }

    /// `gated`: q/k norm, clamped SwiGLU blocks and the gated merger; otherwise LayerNorm, GELU
    /// blocks and the GELU projector.
    fn weights(&mut self, gated: bool) -> Result<VisionTowerWeights> {
        let patch_dim = config(1).patch_dim();
        let merged_dim = config(1).merged_dim();
        let patch_embed = self.linear(HIDDEN, patch_dim, true)?;
        let mut blocks = Vec::new();
        for _ in 0..2 {
            let mlp = if gated {
                VisionMlpWeights::SwiGlu {
                    gate_proj: self.linear(INTERMEDIATE, HIDDEN, false)?,
                    up_proj: self.linear(INTERMEDIATE, HIDDEN, false)?,
                    down_proj: self.linear(HIDDEN, INTERMEDIATE, false)?,
                    limit: 7.0,
                }
            } else {
                VisionMlpWeights::Gelu {
                    fc1: self.linear(INTERMEDIATE, HIDDEN, true)?,
                    fc2: self.linear(HIDDEN, INTERMEDIATE, true)?,
                }
            };
            let qk_norm = if gated {
                Some(VisionQkNormWeights {
                    q: self.values(HEAD_DIM, 1.0, 0.2)?,
                    k: self.values(HEAD_DIM, 1.0, 0.2)?,
                    eps: 1e-5,
                })
            } else {
                None
            };
            blocks.push(VisionBlockWeights {
                norm1: self.norm(HIDDEN, !gated)?,
                qkv: self.linear(3 * HIDDEN, HIDDEN, true)?,
                qk_norm,
                out_proj: self.linear(HIDDEN, HIDDEN, true)?,
                norm2: self.norm(HIDDEN, !gated)?,
                mlp,
            });
        }
        let projector = if gated {
            VisionProjector::GatedMerger(Box::new(VisionGatedMerger {
                downsample: self.linear(TEXT, merged_dim, false)?,
                proj: self.linear(TEXT, TEXT, false)?,
                norm: self.norm(TEXT, true)?,
                norm_eps: 1e-5,
                gate_proj: self.linear(PROJECTOR, TEXT, false)?,
                up_proj: self.linear(PROJECTOR, TEXT, false)?,
                down_proj: self.linear(TEXT, PROJECTOR, false)?,
                limit: 7.0,
            }))
        } else {
            VisionProjector::GeluMlp {
                fc1: self.linear(PROJECTOR, merged_dim, true)?,
                fc2: self.linear(TEXT, PROJECTOR, true)?,
            }
        };
        Ok(VisionTowerWeights {
            patch_embed,
            pos_embed: None,
            blocks,
            post_norm: Some(self.norm(HIDDEN, true)?),
            projector,
        })
    }
}

/// Three pictures of different sizes: 192, 64 and 24 patches.
fn batch(tower: &VisionTower) -> Result<PreparedVisionBatch> {
    let mut state = 99u32;
    let images: Vec<RgbImage> = [(224, 168), (112, 112), (56, 84)]
        .into_iter()
        .map(|(width, height)| {
            let data = (0..width * height * 3)
                .map(|_| lcg(&mut state) as u8)
                .collect();
            RgbImage {
                width,
                height,
                data,
            }
        })
        .collect();
    crate::preprocess::prepare_vision_batch(&images, &tower.config.preprocess_config())
}

fn read(ptr: DevicePtr, len: usize, stream: OnecatStream) -> Result<Vec<u16>> {
    let mut host = vec![0u16; len];
    ops_mem::memcpy_d2h_slice_async(&mut host, ptr, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(host)
}

fn encode(
    sess: &Session,
    tower: &VisionTower,
    ws: &mut VisionWorkspace,
    batch: &PreparedVisionBatch,
    target: EncodeTarget,
) -> Result<Vec<u16>> {
    let stream = sess.compute_stream();
    let out = tower.encode_prepared(sess, None, ws, batch, target, stream)?;
    read(out, batch.total_merged_tokens * TEXT, stream)
}

fn worst_error(got: &[u16], want: &[u16]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(&a, &b)| {
            let (a, b) = (f16_to_f32(a), f16_to_f32(b));
            (a - b).abs() / b.abs().max(1.0)
        })
        .fold(0.0, f32::max)
}

/// A workspace on views cut out of one allocation, sized for exactly `sizes`.
fn workspace_on_views(sess: &Session, sizes: &VisionBufferBytes) -> Result<VisionWorkspace> {
    let aligned = |bytes: usize| bytes.next_multiple_of(256);
    let total = sizes.fields().into_iter().map(|&b| aligned(b)).sum();
    let arena = DeviceView::of(Arc::new(sess.alloc_buffer(total)?));
    let mut offset = 0;
    let views: VisionBuffers<DeviceView> = sizes.map(|&bytes| {
        let view = arena.sub(offset, bytes).expect("inside the arena");
        offset += aligned(bytes);
        view
    });
    Ok(VisionWorkspace::from_views(views))
}

fn chunks_and_views_match(gated: bool) -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let mut fixture = Fixture {
        sess: &sess,
        memory: Vec::new(),
        state: 4242,
    };
    let weights = fixture.weights(gated)?;
    let whole = VisionTower::new(config(VISION_ROWS_UNCHUNKED), weights.clone())?;
    let chunked = VisionTower::new(config(CHUNK), weights)?;
    let batch = batch(&whole)?;
    assert!(batch.total_patches > 2 * CHUNK && batch.total_patches % CHUNK != 0);

    let mut own = VisionWorkspace::empty(&sess)?;
    assert_eq!(whole.encode_target(&own, &batch), EncodeTarget::StepRows);
    let want = encode(&sess, &whole, &mut own, &batch, EncodeTarget::StepRows)?;
    assert!(
        want.iter().any(|&v| v != want[0]),
        "the encode wrote one value"
    );
    let mut own_chunked = VisionWorkspace::empty(&sess)?;
    let got = encode(
        &sess,
        &chunked,
        &mut own_chunked,
        &batch,
        EncodeTarget::StepRows,
    )?;
    let worst = worst_error(&got, &want);
    eprintln!("gated {gated}: row chunks against the unchunked encode, worst error {worst:.3e}");
    assert!(worst <= CHUNK_TOLERANCE, "worst {worst}");

    // Views that hold the batch, in the step's rows or only in the encode's own buffer: the
    // same bytes as the workspace that owns its buffers, and nothing allocated.
    let mut sizes = chunked.encode_buffer_bytes(batch.total_patches, batch.num_images);
    let merged = batch.total_merged_tokens;
    sizes.step_embeds = sizes.vision_embeds;
    sizes.vision_positions = merged * 4;
    let mut fixed = workspace_on_views(&sess, &sizes)?;
    assert_eq!(
        chunked.encode_target(&fixed, &batch),
        EncodeTarget::StepRows
    );
    for target in [EncodeTarget::StepRows, EncodeTarget::EncodeBuffer] {
        let on_views = encode(&sess, &chunked, &mut fixed, &batch, target)?;
        assert_eq!(on_views, got, "{target:?}");
    }
    assert_eq!(fixed.retained_bytes(), 0);

    // One row less than the batch in the step's views: the encode keeps its own buffer.
    sizes.step_embeds = (merged - 1) * TEXT * 2;
    let mut short_step = workspace_on_views(&sess, &sizes)?;
    assert_eq!(
        chunked.encode_target(&short_step, &batch),
        EncodeTarget::EncodeBuffer
    );
    assert!(
        short_step
            .ensure_step_rows(&sess, merged, TEXT, stream)
            .is_err()
    );

    // A workspace on views never grows: a batch larger than its views is refused.
    sizes.hidden -= 2;
    let mut small = workspace_on_views(&sess, &sizes)?;
    let refused = encode(
        &sess,
        &chunked,
        &mut small,
        &batch,
        EncodeTarget::EncodeBuffer,
    )
    .expect_err("a batch larger than the views was encoded");
    assert!(format!("{refused:#}").contains("hidden"), "{refused:#}");
    Ok(())
}

#[test]
#[ignore = "needs a GPU"]
fn tower_workspace_chunks_and_views_match_the_gelu_tower_gpu() -> Result<()> {
    chunks_and_views_match(false)
}

#[test]
#[ignore = "needs a GPU"]
fn tower_workspace_chunks_and_views_match_the_gated_tower_gpu() -> Result<()> {
    chunks_and_views_match(true)
}

/// The step's rows grow only after the encode's intermediates are given back (`#1956`), and keep
/// the encode's output, which the step's rows are copied from.
#[test]
#[ignore = "needs a GPU"]
fn tower_workspace_gives_the_encode_scratch_back_before_the_step_rows_grow_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let mut fixture = Fixture {
        sess: &sess,
        memory: Vec::new(),
        state: 4242,
    };
    let tower = VisionTower::new(config(VISION_ROWS_UNCHUNKED), fixture.weights(false)?)?;
    let batch = batch(&tower)?;
    let merged = batch.total_merged_tokens;

    let mut ws = VisionWorkspace::empty(&sess)?;
    let want = encode(&sess, &tower, &mut ws, &batch, EncodeTarget::EncodeBuffer)?;
    let scratch = ws.encode_scratch_bytes();
    assert!(scratch > 0);
    let output = tower
        .encode_buffer_bytes(batch.total_patches, batch.num_images)
        .vision_embeds;
    assert_eq!(ws.retained_bytes(), scratch + output);

    ws.ensure_step_rows(&sess, merged, TEXT, stream)?;
    assert_eq!(ws.encode_scratch_bytes(), 0, "the scratch was kept");
    assert_eq!(ws.retained_bytes(), output + merged * TEXT * 2);
    let kept = ws.encode_output(EncodeTarget::EncodeBuffer).as_const();
    assert_eq!(read(kept, merged * TEXT, stream)?, want);

    // Rows the buffer already holds give nothing back.
    encode(&sess, &tower, &mut ws, &batch, EncodeTarget::EncodeBuffer)?;
    ws.ensure_step_rows(&sess, merged, TEXT, stream)?;
    assert_eq!(ws.encode_scratch_bytes(), scratch);
    Ok(())
}

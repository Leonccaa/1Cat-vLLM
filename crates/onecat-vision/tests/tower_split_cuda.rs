// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A picture batch shared by four GPUs gives the bits of a run on one, with the tower of the Qwen
//! checkpoints and with q/k norm, SwiGLU, the gated merger and row chunks.
use std::sync::Barrier;
use std::time::Instant;

use anyhow::Result;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Session, mem};
use onecat_vision::{
    PreprocessConfig, RgbImage, VISION_ROWS_UNCHUNKED, VisionBlockWeights, VisionGatedMerger,
    VisionLayerNormWeights, VisionLinear, VisionMlpWeights, VisionPosEmbed, VisionProjector,
    VisionQkNormWeights, VisionTower, VisionTowerConfig, VisionTowerWeights, VisionWorkspace,
    prepare_vision_batch,
};
use onecat_weights::f32_to_f16;

const RANKS: usize = 4;

struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

struct Weights<'a> {
    sess: &'a Session,
    noise: Noise,
    held: Vec<DeviceBuffer>,
}

impl Weights<'_> {
    fn fill(&mut self, n: usize, base: f32, spread: f32) -> Result<DevicePtr> {
        // One table, repeated: a debug build would take minutes to draw every weight.
        let table: Vec<u16> = (0..65_537.min(n))
            .map(|_| f32_to_f16(base + spread * self.noise.next()))
            .collect();
        let mut host = Vec::with_capacity(n);
        while host.len() < n {
            host.extend_from_slice(&table[..table.len().min(n - host.len())]);
        }
        let b = self.sess.alloc_buffer(n * 2)?;
        let stream = self.sess.compute_stream();
        mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&b), &host, stream)?;
        mem::stream_sync(stream)?;
        let p = DevicePtr::from_buf(&b);
        self.held.push(b);
        Ok(p)
    }

    fn linear(&mut self, inp: usize, out: usize) -> Result<VisionLinear> {
        Ok(VisionLinear::fp16(
            self.fill(inp * out, 0.0, 2.0 / (inp as f32).sqrt())?,
            Some(self.fill(out, 0.0, 0.1)?),
            out as i32,
            inp as i32,
        ))
    }

    fn norm(&mut self, n: usize) -> Result<VisionLayerNormWeights> {
        Ok(VisionLayerNormWeights {
            gamma: self.fill(n, 1.0, 0.2)?,
            beta: Some(self.fill(n, 0.0, 0.2)?),
        })
    }
}

/// Rows per chunk of the gated tower: the ranks' shares and the batch end inside a chunk.
const CHUNK: usize = 96;

fn config(gated: bool) -> VisionTowerConfig {
    VisionTowerConfig {
        hidden_size: 1152,
        intermediate_size: 4304,
        num_layers: 6,
        num_heads: 16,
        head_dim: 72,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        projector_hidden_size: 4608,
        text_hidden_size: 2560,
        layer_norm_eps: 1e-6,
        rope_theta: 10000.0,
        neox_rope: true,
        merge_grouped_patches: true,
        dst_channel_first_patches: true,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        min_pixels: 64 * 32 * 32,
        max_pixels: 4096 * 32 * 32,
        rows_per_chunk: if gated { CHUNK } else { VISION_ROWS_UNCHUNKED },
    }
}

/// `gated`: q/k norm, clamped SwiGLU blocks and the gated merger; otherwise GELU blocks and the
/// GELU projector.
fn tower(w: &mut Weights<'_>, gated: bool) -> Result<VisionTower> {
    let c = config(gated);
    let blocks = (0..c.num_layers)
        .map(|_| {
            let mlp = if gated {
                VisionMlpWeights::SwiGlu {
                    gate_proj: w.linear(c.hidden_size, c.intermediate_size)?,
                    up_proj: w.linear(c.hidden_size, c.intermediate_size)?,
                    down_proj: w.linear(c.intermediate_size, c.hidden_size)?,
                    limit: 4.0,
                }
            } else {
                VisionMlpWeights::Gelu {
                    fc1: w.linear(c.hidden_size, c.intermediate_size)?,
                    fc2: w.linear(c.intermediate_size, c.hidden_size)?,
                }
            };
            let qk_norm = if gated {
                Some(VisionQkNormWeights {
                    q: w.fill(c.head_dim, 1.0, 0.2)?,
                    k: w.fill(c.head_dim, 1.0, 0.2)?,
                    eps: c.layer_norm_eps,
                })
            } else {
                None
            };
            Ok(VisionBlockWeights {
                norm1: w.norm(c.hidden_size)?,
                qkv: w.linear(c.hidden_size, 3 * c.hidden_size)?,
                qk_norm,
                out_proj: w.linear(c.hidden_size, c.hidden_size)?,
                norm2: w.norm(c.hidden_size)?,
                mlp,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let projector = if gated {
        let (text, wide) = (c.text_hidden_size, c.projector_hidden_size);
        VisionProjector::GatedMerger(Box::new(VisionGatedMerger {
            downsample: w.linear(c.merged_dim(), text)?,
            proj: w.linear(text, text)?,
            norm: w.norm(text)?,
            gate_proj: w.linear(text, wide)?,
            up_proj: w.linear(text, wide)?,
            down_proj: w.linear(wide, text)?,
            norm_eps: c.layer_norm_eps,
            limit: 4.0,
        }))
    } else {
        VisionProjector::GeluMlp {
            fc1: w.linear(c.merged_dim(), c.projector_hidden_size)?,
            fc2: w.linear(c.projector_hidden_size, c.text_hidden_size)?,
        }
    };
    let mut table: Vec<u16> = (0..65_537).map(|_| f32_to_f16(w.noise.next())).collect();
    table = table
        .into_iter()
        .cycle()
        .take(48 * 48 * c.hidden_size)
        .collect();
    let weights = VisionTowerWeights {
        patch_embed: w.linear(c.patch_dim(), c.hidden_size)?,
        pos_embed: Some(VisionPosEmbed::from_fp16_u16(
            &table,
            48 * 48,
            c.hidden_size,
        )?),
        blocks,
        post_norm: Some(w.norm(c.hidden_size)?),
        projector,
    };
    VisionTower::new(c, weights)
}

fn picture(w: usize, h: usize) -> RgbImage {
    let mut n = Noise((w * 7919 + h) as u64);
    let data = (0..w * h * 3)
        .map(|_| ((n.next() + 0.5) * 255.0) as u8)
        .collect();
    RgbImage::new(w, h, data).unwrap()
}

/// What a rank hands back: its embeddings, the milliseconds of its last run, its end of the group.
type Encoded = (Vec<u16>, f64, Rank);

/// One GPU's session and its end of the group.
type Rank = (Session, Option<Comm>);

fn encode(ranks: Vec<Rank>, images: &[RgbImage], gated: bool) -> Result<Vec<Encoded>> {
    let pre: PreprocessConfig = config(gated).preprocess_config();
    let gate = Barrier::new(ranks.len());
    std::thread::scope(|s| {
        let runs: Vec<_> = ranks
            .into_iter()
            .map(|(sess, comm)| {
                let (gate, pre) = (&gate, &pre);
                s.spawn(move || -> Result<Encoded> {
                    sess.bind_thread()?;
                    let stream = sess.compute_stream();
                    let mut w = Weights {
                        sess: &sess,
                        noise: Noise(11),
                        held: Vec::new(),
                    };
                    let vt = tower(&mut w, gated)?;
                    let mut ws = VisionWorkspace::empty(&sess)?;
                    let batch = prepare_vision_batch(images, pre)?;
                    vt.ensure_batch_capacity(
                        &sess,
                        &mut ws,
                        batch.total_patches,
                        batch.num_images,
                        stream,
                    )?;
                    let (mut host, mut ms) = (Vec::new(), 0.0);
                    for _ in 0..3 {
                        gate.wait();
                        let t = Instant::now();
                        let target = vt.encode_target(&ws, &batch);
                        let p = vt.encode_prepared(
                            &sess,
                            comm.as_ref(),
                            &mut ws,
                            &batch,
                            target,
                            stream,
                        )?;
                        mem::stream_sync(stream)?;
                        ms = t.elapsed().as_secs_f64() * 1e3;
                        host = mem::read_device_vec::<u16>(
                            p,
                            batch.total_merged_tokens * 2560,
                            stream,
                        )?;
                    }
                    gate.wait();
                    drop((ws, w));
                    Ok((host, ms, (sess, comm)))
                })
            })
            .collect();
        runs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn slowest(runs: &[Encoded]) -> f64 {
    runs.iter().map(|r| r.1).fold(0.0, f64::max)
}

fn four_ranks_match_one(gated: bool) -> Result<()> {
    let sessions = (0..RANKS as i32)
        .map(Session::new)
        .collect::<Result<Vec<_>, _>>()?;
    let comms = Comm::create_local_p2p(&sessions)?;
    let mut ranks: Vec<Rank> = sessions
        .into_iter()
        .zip(comms.into_iter().map(Some))
        .collect();
    let sets: [&[(usize, usize)]; 6] = [
        &[(512, 512)],
        &[(1024, 1024)],
        &[(1536, 1536)],
        &[(928, 1504)],
        &[(512, 320), (320, 960), (1280, 736)],
        &[(448, 320)],
    ];
    for set in sets {
        let images: Vec<RgbImage> = set.iter().map(|&(w, h)| picture(w, h)).collect();
        let one = encode(vec![(Session::new(0)?, None)], &images, gated)?;
        let four = encode(std::mem::take(&mut ranks), &images, gated)?;
        println!(
            "{set:?}: one GPU {:.1} ms, four {:.1} ms",
            slowest(&one),
            slowest(&four)
        );
        let want = &one[0].0;
        assert!(want.iter().any(|&x| x & 0x7fff != 0), "all zero");
        assert!(want.iter().all(|&x| x & 0x7c00 != 0x7c00), "not finite");
        for (rank, (got, _, _)) in four.iter().enumerate() {
            let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
            assert_eq!(
                bad,
                0,
                "{set:?}: rank {rank} has {bad} of {} values wrong",
                got.len()
            );
        }
        ranks = four.into_iter().map(|r| r.2).collect();
    }
    Ok(())
}

#[test]
#[ignore = "requires four SM70 GPUs with NVLink"]
fn four_ranks_encode_the_bits_of_one() -> Result<()> {
    four_ranks_match_one(false)
}

#[test]
#[ignore = "requires four SM70 GPUs with NVLink"]
fn four_ranks_encode_the_bits_of_one_with_a_gated_tower_in_chunks() -> Result<()> {
    four_ranks_match_one(true)
}

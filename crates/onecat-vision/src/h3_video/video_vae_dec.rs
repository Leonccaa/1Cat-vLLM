// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3 Standard 36-Layer ViT3D Video VAE Decoder (multi-GPU parallel).

use super::dit::{Block, LayerRunCtx, Stage, Work};
use super::video_vae_enc::{
    CLIP_LENGTH, FRAME_OVERLAP, FRAME_PRE_PAD, IMAGENET_MEAN, IMAGENET_STD, LATENTS_MEAN,
    LATENTS_STD, TOKEN_DROP, TOKEN_OVERLAP, TOKENS_CHUNK, VAE_RATIO, VAE_RATIO_T, split_tiles,
};
use super::video_vae_sol::SolVit3dDecoder;
use super::weights::{Linear, Loader, check_finite_f16, half_vec, read, upload};
use anyhow::{Result, ensure};
use onecat_ops::{
    Comm, DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, OnecatVisionLayerNormDesc,
    Session, mem, vision,
};
use onecat_weights::{RawSafetensorsStore as Store, f16_to_f32, f32_to_f16};

pub enum VideoVaeDecoder {
    Standard(StandardVit3dDecoder),
    Sol(SolVit3dDecoder),
}

impl VideoVaeDecoder {
    pub fn load(s: &mut Session, file: &Store) -> Result<Self> {
        s.bind_thread()?;
        if file.meta("decoder.blocks.0.attn.to_qkv.weight").is_some() {
            Ok(Self::Sol(SolVit3dDecoder::load_tp(
                std::slice::from_mut(s),
                file,
            )?))
        } else {
            Ok(Self::Standard(StandardVit3dDecoder::load(s, file)?))
        }
    }

    pub fn load_sol_tp(sessions: &mut [Session], file: &Store) -> Result<Self> {
        Ok(Self::Sol(SolVit3dDecoder::load_tp(sessions, file)?))
    }

    pub fn is_sol(&self) -> bool {
        matches!(self, Self::Sol(_))
    }

    /// Decodes normalized latents `[24, T_lat, H_lat, W_lat]` across all available GPUs
    /// into RGB8 frames `[F, H, W, 3]`.
    pub fn decode(
        decoders: &mut [Self],
        sessions: &mut [Session],
        comm: Option<&mut [Comm]>,
        latents: &[f32],
        lt: usize,
        lh: usize,
        lw: usize,
    ) -> Result<(Vec<u8>, usize)> {
        ensure!(
            !decoders.is_empty() && (decoders[0].is_sol() || decoders.len() == sessions.len()),
            "empty decoders"
        );
        // Denormalize latents by LATENTS_STD + LATENTS_MEAN
        let stride = lt * lh * lw;
        let mut z = vec![0f32; 24 * stride];
        for c in 0..24 {
            for i in 0..stride {
                z[c * stride + i] = latents[c * stride + i] * LATENTS_STD[c] + LATENTS_MEAN[c];
            }
        }
        if decoders[0].is_sol() {
            match &mut decoders[0] {
                Self::Sol(sol) => sol.decode(sessions, comm, &z, lt, lh, lw),
                Self::Standard(_) => unreachable!(),
            }
        } else {
            StandardVit3dDecoder::decode_parallel(decoders, sessions, &z, lt, lh, lw)
        }
    }
}

pub struct StandardVit3dDecoder {
    post: Linear,
    embed: Linear,
    registers: Buffer,
    blocks: Vec<Block>,
    gamma: Buffer,
    beta: Buffer,
    out: Linear,
}

impl StandardVit3dDecoder {
    fn load(s: &Session, file: &Store) -> Result<Self> {
        let l = Loader {
            s,
            file,
            lora: None,
            compact: false,
        };
        let post = Linear::from_float(
            s,
            &l.floats("post_quant_conv.weight", &[24, 24, 1, 1, 1])?,
            &l.floats("post_quant_conv.bias", &[24])?,
        )?;
        let mut regs = l.floats("decoder.register_tokens", &[1, 4, 2048])?;
        regs.resize(5 * 2048, 0.0);
        let blocks = (0..36)
            .map(|i| Block::load(&l, Stage::VaeDecode, i, "decoder.transformer_blocks"))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            post,
            embed: l.dense("decoder.x_embedder", 24, 2048, true)?,
            registers: upload(s, &half_vec(&regs))?,
            blocks,
            gamma: l.halves("decoder.norm_out.weight", &[2048])?,
            beta: l.halves("decoder.norm_out.bias", &[2048])?,
            out: l.dense("decoder.proj_out", 2048, 3072, true)?,
        })
    }

    fn decode_clip_tile(
        &self,
        s: &Session,
        z_tile: &[f32], // [24, ct, th, tw]
        ct: usize,
        th: usize,
        tw: usize,
    ) -> Result<Vec<f32>> {
        let num_patches = ct * th * tw;
        let seq = num_patches + 5;
        let angles = vit3d_angles(ct, th, tw);
        let work = Work::new(s, Stage::VaeDecode, 1, seq, false, &angles)?;
        let mut inp = vec![0u16; num_patches * 24];
        for t in 0..ct {
            for y in 0..th {
                for x in 0..tw {
                    let row = (t * th + y) * tw + x;
                    for c in 0..24 {
                        inp[row * 24 + c] = f32_to_f16(z_tile[((c * ct + t) * th + y) * tw + x]);
                    }
                }
            }
        }
        let patches = upload(s, &inp)?;
        let post_out = s.alloc_buffer(num_patches * 24 * 2)?;
        self.post
            .run(s, &patches, &post_out, num_patches, &work.scratch)?;
        self.embed
            .run(s, &post_out, &work.x, num_patches, &work.scratch)?;
        mem::memcpy_d2d_async(
            Mut::from_buf_offset(&work.x, num_patches * 2048 * 2),
            Ptr::from_buf(&self.registers),
            5 * 2048 * 2,
            s.compute_stream(),
        )?;
        Block::run_layers(&self.blocks, s, &work, &LayerRunCtx::default())?;
        vision::layernorm_fp16(
            &OnecatVisionLayerNormDesc {
                input: work.x.as_ptr(),
                gamma: self.gamma.as_ptr(),
                beta: self.beta.as_ptr(),
                output: work.tmp.as_mut_ptr(),
                num_tokens: num_patches as i32,
                hidden_size: 2048,
                eps: 1e-5,
                ..Default::default()
            },
            s.compute_stream(),
        )?;
        let out_buf = s.alloc_buffer(num_patches * 3072 * 2)?;
        self.out
            .run(s, &work.tmp, &out_buf, num_patches, &work.scratch)?;
        let raw = read::<u16>(s, &out_buf, num_patches * 3072)?;
        check_finite_f16(&raw, "video VAE decoder")?;

        // Unpatchify [ct*th*tw, 3 * 4 * 16 * 16] -> [ct*4, th*16, tw*16, 3] f32
        let f_out = ct * VAE_RATIO_T;
        let h_out = th * VAE_RATIO;
        let w_out = tw * VAE_RATIO;
        let mut pixels = vec![0f32; f_out * h_out * w_out * 3];
        for t in 0..ct {
            for y in 0..th {
                for x in 0..tw {
                    let tok = (t * th + y) * tw + x;
                    let base = tok * 3072;
                    for c in 0..3 {
                        for pt in 0..4 {
                            let f = t * 4 + pt;
                            for py in 0..16 {
                                let yy = y * 16 + py;
                                for px in 0..16 {
                                    let xx = x * 16 + px;
                                    let src = base + (((c * 4 + pt) * 16 + py) * 16 + px);
                                    pixels[((f * h_out + yy) * w_out + xx) * 3 + c] =
                                        f16_to_f32(raw[src]);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(pixels)
    }

    fn decode_temporal_chunk(
        &self,
        s: &Session,
        z: &[f32],
        shape: (usize, usize, usize),
        t_range: (usize, usize),
    ) -> Result<Vec<f32>> {
        let (z_len, lh, lw) = shape;
        let (t_start, t_end) = t_range;
        s.bind_thread()?;
        let ct = t_end - t_start;
        let h_px = lh * VAE_RATIO;
        let w_px = lw * VAE_RATIO;
        let (ys, y_lens, y_ov) = split_tiles(h_px);
        let (xs, x_lens, x_ov) = split_tiles(w_px);
        let f_out = ct * VAE_RATIO_T;
        let mut canvas = vec![0f32; f_out * h_px * w_px * 3];
        let mut prev_strip: Option<Vec<f32>> = None;
        let mut out_y = 0usize;

        for (ti, (&yi, &yl)) in ys.iter().zip(&y_lens).enumerate() {
            let z_y = yi / VAE_RATIO;
            let th = yl / VAE_RATIO;
            let mut new_strip = if ti + 1 < ys.len() {
                Some(vec![0f32; f_out * y_ov[ti] * w_px * 3])
            } else {
                None
            };
            let mut left_tail: Option<Vec<f32>> = None;
            let mut out_x = 0usize;
            let mut tile_h_written = 0usize;

            for (tj, (&xi, &xl)) in xs.iter().zip(&x_lens).enumerate() {
                let z_x = xi / VAE_RATIO;
                let tw = xl / VAE_RATIO;
                let mut z_tile = vec![0f32; 24 * ct * th * tw];
                for c in 0..24 {
                    for dt in 0..ct {
                        for dy in 0..th {
                            for dx in 0..tw {
                                let src =
                                    ((c * z_len + (t_start + dt)) * lh + z_y + dy) * lw + z_x + dx;
                                let dst = ((c * ct + dt) * th + dy) * tw + dx;
                                z_tile[dst] = z[src];
                            }
                        }
                    }
                }
                let mut tile = self.decode_clip_tile(s, &z_tile, ct, th, tw)?;

                // Blend top overlap with previous strip
                if ti > 0
                    && let Some(ref strip) = prev_strip
                {
                    let oy = y_ov[ti - 1];
                    for f in 0..f_out {
                        for py in 0..oy {
                            let wb = py as f32 / oy as f32;
                            let wa = 1.0 - wb;
                            for px in 0..xl {
                                let dst = ((f * yl + py) * xl + px) * 3;
                                let src = ((f * oy + py) * w_px + xi + px) * 3;
                                for c in 0..3 {
                                    tile[dst + c] = strip[src + c] * wa + tile[dst + c] * wb;
                                }
                            }
                        }
                    }
                }
                // Blend left overlap
                if tj > 0
                    && let Some(ref lt_buf) = left_tail
                {
                    let ox = x_ov[tj - 1];
                    for f in 0..f_out {
                        for py in 0..yl {
                            for px in 0..ox {
                                let wb = px as f32 / ox as f32;
                                let wa = 1.0 - wb;
                                let dst = ((f * yl + py) * xl + px) * 3;
                                let src = ((f * yl + py) * ox + px) * 3;
                                for c in 0..3 {
                                    tile[dst + c] = lt_buf[src + c] * wa + tile[dst + c] * wb;
                                }
                            }
                        }
                    }
                }
                let keep_w = if tj + 1 < xs.len() {
                    let ox = x_ov[tj];
                    let mut tail = vec![0f32; f_out * yl * ox * 3];
                    for f in 0..f_out {
                        for py in 0..yl {
                            let src = ((f * yl + py) * xl + (xl - ox)) * 3;
                            let dst = ((f * yl + py) * ox) * 3;
                            tail[dst..dst + ox * 3].copy_from_slice(&tile[src..src + ox * 3]);
                        }
                    }
                    left_tail = Some(tail);
                    xl - ox
                } else {
                    left_tail = None;
                    xl
                };
                let keep_h = if ti + 1 < ys.len() {
                    let oy = y_ov[ti];
                    if let Some(ref mut ns) = new_strip {
                        for f in 0..f_out {
                            for py in 0..oy {
                                let src = ((f * yl + (yl - oy + py)) * xl) * 3;
                                let dst = ((f * oy + py) * w_px + out_x) * 3;
                                ns[dst..dst + keep_w * 3]
                                    .copy_from_slice(&tile[src..src + keep_w * 3]);
                            }
                        }
                    }
                    yl - oy
                } else {
                    yl
                };
                for f in 0..f_out {
                    for py in 0..keep_h {
                        let src = ((f * yl + py) * xl) * 3;
                        let dst = ((f * h_px + out_y + py) * w_px + out_x) * 3;
                        canvas[dst..dst + keep_w * 3].copy_from_slice(&tile[src..src + keep_w * 3]);
                    }
                }
                tile_h_written = keep_h;
                out_x += keep_w;
            }
            prev_strip = new_strip;
            out_y += tile_h_written;
        }
        Ok(canvas)
    }

    fn decode_parallel(
        decoders: &mut [VideoVaeDecoder],
        sessions: &mut [Session],
        z_in: &[f32],
        lt: usize,
        lh: usize,
        lw: usize,
    ) -> Result<(Vec<u8>, usize)> {
        let h_px = lh * VAE_RATIO;
        let w_px = lw * VAE_RATIO;
        let frame_floats = h_px * w_px * 3;

        // Compute temporal chunks & padding (exact match to `decode_temporal` in vae.py)
        let pseudo = lt + TOKEN_DROP;
        let mut pad_tokens = (TOKENS_CHUNK - (pseudo % TOKENS_CHUNK)) % TOKENS_CHUNK;
        let mut num_chunks = (pseudo + pad_tokens) / TOKENS_CHUNK - 1;
        if num_chunks < 1 {
            pad_tokens += TOKENS_CHUNK;
            num_chunks += 1;
        }
        let z_len = lt + pad_tokens;
        let mut z_pad = vec![0f32; 24 * z_len * lh * lw];
        for c in 0..24 {
            for t in 0..z_len {
                let st = t.min(lt - 1);
                let src = ((c * lt + st) * lh) * lw;
                let dst = ((c * z_len + t) * lh) * lw;
                z_pad[dst..dst + lh * lw].copy_from_slice(&z_in[src..src + lh * lw]);
            }
        }
        let total_frames = compute_output_frames(lt, z_len, num_chunks, pad_tokens);

        // Decode temporal chunks in parallel across all GPUs!
        let ranks = num_chunks.min(sessions.len());
        let chunk_results = std::thread::scope(|scope| -> Result<Vec<Vec<f32>>> {
            let mut jobs = Vec::with_capacity(ranks);
            for (r, (s, dec)) in sessions
                .iter_mut()
                .zip(decoders.iter_mut())
                .take(ranks)
                .enumerate()
            {
                let c0 = r * num_chunks / ranks;
                let c1 = (r + 1) * num_chunks / ranks;
                let zp = &z_pad;
                jobs.push(scope.spawn(move || -> Result<Vec<Vec<f32>>> {
                    let VideoVaeDecoder::Standard(std_dec) = dec else {
                        anyhow::bail!("expected standard decoder");
                    };
                    let mut out = Vec::with_capacity(c1 - c0);
                    for ci in c0..c1 {
                        let t0 = ci * TOKENS_CHUNK;
                        let t1 = (t0 + TOKENS_CHUNK + TOKEN_OVERLAP).min(z_len);
                        out.push(std_dec.decode_temporal_chunk(
                            s,
                            zp,
                            (z_len, lh, lw),
                            (t0, t1),
                        )?);
                    }
                    Ok(out)
                }));
            }
            let mut all = Vec::with_capacity(num_chunks);
            for j in jobs {
                all.extend(
                    j.join()
                        .map_err(|_| anyhow::anyhow!("VAE worker panic"))??,
                );
            }
            Ok(all)
        })?;

        // Temporal overlap blend & finalize to RGB8
        let chunk_dec = TOKENS_CHUNK * VAE_RATIO_T;
        let mut out_rgb8 = Vec::with_capacity(total_frames * frame_floats);
        let mut dec_overlap: Option<Vec<f32>> = None;
        let mut written_frames = 0usize;

        let mut push_frames = |part: &[f32], n_frames: usize| {
            let take = n_frames.min(total_frames.saturating_sub(written_frames));
            for px in part[..take * frame_floats].chunks_exact(3) {
                for c in 0..3 {
                    let v = px[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c];
                    out_rgb8.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
            written_frames += take;
        };

        for (ci, clip_dec) in chunk_results.into_iter().enumerate() {
            let clip_frames = clip_dec.len() / frame_floats;
            for j in 0..2 {
                let f0 = j * chunk_dec;
                let f1 = (f0 + chunk_dec).min(clip_frames);
                if f1 <= f0 + FRAME_PRE_PAD {
                    continue;
                }
                let start_f = f0 + FRAME_PRE_PAD;
                let nf = f1 - start_f;
                let mut part = clip_dec[start_f * frame_floats..f1 * frame_floats].to_vec();
                if j == 0 {
                    if let Some(prev) = dec_overlap.take() {
                        let ov = FRAME_OVERLAP.min(prev.len() / frame_floats).min(nf);
                        let prev_f = prev.len() / frame_floats;
                        for k in 0..ov {
                            let wb = k as f32 / ov as f32;
                            let wa = 1.0 - wb;
                            let po = (prev_f - ov + k) * frame_floats;
                            let co = k * frame_floats;
                            for m in 0..frame_floats {
                                part[co + m] = prev[po + m] * wa + part[co + m] * wb;
                            }
                        }
                    }
                    push_frames(&part, nf);
                } else {
                    dec_overlap = Some(part);
                }
            }
            if ci + 1 == num_chunks
                && let Some(rem) = dec_overlap.take()
            {
                let nf = rem.len() / frame_floats;
                push_frames(&rem, nf);
            }
        }
        Ok((out_rgb8, written_frames))
    }
}

// ============================================================================

fn vit3d_angles(ct: usize, th: usize, tw: usize) -> Vec<f32> {
    let num_patches = ct * th * tw;
    let seq = num_patches + 5;
    let mut angles = Vec::with_capacity(seq * 48);
    for i in 0..seq {
        let coords = if i >= num_patches {
            [0.0f32, 0.0, 0.0]
        } else {
            let t = i / (th * tw);
            let rem = i % (th * tw);
            let y = rem / tw;
            let x = rem % tw;
            [
                2.0 * (t as f32 + 0.5) / ct as f32 - 1.0,
                2.0 * (y as f32 + 0.5) / th as f32 - 1.0,
                2.0 * (x as f32 + 0.5) / tw as f32 - 1.0,
            ]
        };
        for v in coords {
            for j in 0..8 {
                let theta = std::f32::consts::TAU * v * 100.0f32.powf(-(j as f32) / 8.0);
                angles.extend([theta.cos(), theta.sin()]);
            }
        }
    }
    angles
}

fn compute_output_frames(lt: usize, z_len: usize, num_chunks: usize, pad_tokens: usize) -> usize {
    let chunk_dec = TOKENS_CHUNK * VAE_RATIO_T;
    let mut total = 0usize;
    let mut final_ov = 0usize;
    for i in 0..num_chunks {
        let t0 = i * TOKENS_CHUNK;
        let t1 = t0 + TOKENS_CHUNK + TOKEN_OVERLAP;
        let clip_t = t1.min(z_len).saturating_sub(t0.min(z_len));
        let clip_f = clip_t * VAE_RATIO_T;
        for j in 0..2 {
            let f0 = j * chunk_dec;
            let f1 = (f0 + chunk_dec).min(clip_f);
            let cf = f1.saturating_sub(f0 + FRAME_PRE_PAD);
            if j == 0 {
                total += cf;
            } else {
                final_ov = cf;
            }
        }
    }
    total += final_ov;
    let intra_tail = CLIP_LENGTH % VAE_RATIO_T;
    let pad_frames = if pad_tokens == 0 {
        0
    } else if intra_tail == 0 {
        pad_tokens * VAE_RATIO_T
    } else {
        (0..pad_tokens)
            .map(|k| {
                if (lt + k).is_multiple_of(TOKENS_CHUNK) {
                    intra_tail
                } else {
                    VAE_RATIO_T
                }
            })
            .sum()
    };
    total.saturating_sub(pad_frames)
}

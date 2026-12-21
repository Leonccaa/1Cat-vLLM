// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use onecat_ops::{OnecatVisionLayerNormDesc, vision::layernorm_fp16};

// Normalization of the 24 H3 image latent channels in checkpoint order.
const MEAN: [f32; 24] = [
    0.85809034,
    -0.96065915,
    1.066164,
    -0.50903255,
    -0.2727582,
    -1.3675414,
    -0.2553255,
    -0.26907554,
    -0.5376841,
    -0.04640973,
    0.66573703,
    0.19690128,
    -0.5460608,
    -0.4035342,
    -0.23683025,
    0.25928453,
    -0.30133945,
    0.21134199,
    -1.1206849,
    0.35819334,
    -0.042251438,
    0.260483,
    0.22864093,
    0.7056032,
];
const STD: [f32; 24] = [
    1.2223774, 1.2767264, 1.6831775, 1.7549455, 1.5636216, 2.1941435, 0.9653138, 1.0569886,
    0.8419489, 0.7729953, 1.8955938, 0.94684184, 0.79968095, 0.449889, 0.71974, 0.6936293,
    2.961095, 2.76942, 3.0496185, 2.1088054, 3.2762263, 3.1627357, 2.2816813, 2.6127844,
];
const SEQ: usize = 256 + 4 + 1;

// The number of starts is minimal subject to a 64px minimum overlap.
// Distribute excess overlap in units of one 16-pixel latent.
fn starts(n: usize) -> Vec<usize> {
    if n == 256 {
        return vec![0];
    }
    let intervals = (n - 256).div_ceil(192);
    let excess = (intervals * 192 + 256 - n) / 16;
    (0..=intervals)
        .map(|i| i * 192 - 16 * (i * (excess / intervals) + i.min(excess % intervals)))
        .collect()
}
fn angles() -> Vec<f32> {
    let mut a = Vec::with_capacity(SEQ * 32);
    for i in 0..SEQ {
        for p in [i / 16, i % 16] {
            let v = if i >= 256 {
                0.
            } else {
                (p as f32 + 0.5) / 8. - 1.
            };
            for j in 0..8 {
                let theta = std::f32::consts::TAU * v * 100f32.powf(-(j as f32) / 8.);
                a.extend([theta.cos(), theta.sin()]);
            }
        }
    }
    a
}
pub(super) struct Decoder {
    post: Linear,
    embed: Linear,
    registers: Buffer,
    blocks: Vec<Block>,
    gamma: Buffer,
    beta: Buffer,
    out: Linear,
    batch_work: Option<(Work, Buffer)>,
}
impl Decoder {
    pub fn load(l: &Loader<'_>) -> Result<Self> {
        let post = Linear::from_float(
            l.s,
            &l.floats("post_quant_conv.weight", &[24, 24, 1, 1])?,
            &l.floats("post_quant_conv.bias", &[24])?,
        )?;
        let mut registers = l.floats("decoder.register_tokens", &[1, 4, 1024])?;
        registers.resize(5 * 1024, 0.);
        Ok(Self {
            post,
            batch_work: None,
            embed: l.dense("decoder.x_embedder", 24, 1024, true)?,
            registers: upload(l.s, &half_vec(&registers))?,
            blocks: (0..24)
                .map(|i| Block::load(l, Stage::Decode, i, &[]))
                .collect::<Result<_>>()?,
            gamma: l.halves("decoder.norm_out.weight", &[1024])?,
            beta: l.halves("decoder.norm_out.bias", &[1024])?,
            out: l.dense("decoder.proj_out", 1024, 768, true)?,
        })
    }
    fn rows(
        &mut self,
        s: &Session,
        z: &[f32],
        width: usize,
        xs: &[usize],
        ys: &[usize],
    ) -> Result<Vec<Vec<u16>>> {
        s.bind_thread()?;
        let m = xs.len() * SEQ;
        if self
            .batch_work
            .as_ref()
            .is_none_or(|(_, p)| p.len() < m * 24 * 2)
        {
            self.batch_work = None;
            self.batch_work = Some((
                Work::new(s, Stage::Decode, xs.len(), SEQ, 0, false, &angles())?,
                s.alloc_buffer(m * 24 * 2)?,
            ));
        }
        let (work, patches) = self.batch_work.as_mut().context("missing VAE workspace")?;
        work.batch = xs.len();
        let mut input = vec![0u16; m * 24];
        let mut results = Vec::with_capacity(ys.len());
        for &y in ys {
            for (tile_col, &x) in xs.iter().enumerate() {
                for i in 0..256 {
                    let u = x / 16 + i % 16;
                    let v = y / 16 + i / 16;
                    let base = (v / 2 * (width / 32) + u / 2) * PATCH + v % 2 * 2 + u % 2;
                    for c in 0..24 {
                        input[(tile_col * SEQ + i) * 24 + c] =
                            f32_to_f16(z[base + c * 4] * STD[c] + MEAN[c]);
                    }
                }
            }
            write(s, patches, 0, &input)?;
            self.post.run(s, patches, &work.tmp, m, &work.scratch)?;
            self.embed.run(s, &work.tmp, &work.x, m, &work.scratch)?;
            for i in 0..xs.len() {
                mem::memcpy_d2d_async(
                    Mut::from_buf_offset(&work.x, (i * SEQ + 256) * 2048),
                    Ptr::from_buf(&self.registers),
                    5 * 2048,
                    s.compute_stream(),
                )?;
            }
            for layer in &self.blocks {
                layer.run(s, work, 0)?;
            }
            layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: work.x.as_ptr(),
                    gamma: self.gamma.as_ptr(),
                    beta: self.beta.as_ptr(),
                    output: work.tmp.as_mut_ptr(),
                    num_tokens: m as i32,
                    hidden_size: 1024,
                    eps: 1e-5,
                    ..Default::default()
                },
                s.compute_stream(),
            )?;
            self.out.run(s, &work.tmp, &work.x, m, &work.scratch)?;
            let result = read(s, &work.x, m * 768)?;
            check_finite(&result, "VAE")?;
            results.push(result);
        }
        Ok(results)
    }
    pub fn decode(
        decoders: &mut [Self],
        sessions: &mut [Session],
        z: &[f32],
        width: usize,
        height: usize,
    ) -> Result<image::RgbImage> {
        let xs = starts(width);
        let ys = starts(height);
        // Rows are independent up to the ordered overlap blend. Keep the
        // tile geometry fixed so splitting the VAE cannot move a seam.
        let ranks = ys.len().min(sessions.len());
        let results = std::thread::scope(|scope| -> Result<Vec<Vec<u16>>> {
            let mut jobs = Vec::with_capacity(ranks);
            for (i, (s, decoder)) in sessions.iter_mut().zip(decoders).take(ranks).enumerate() {
                let ys = &ys[i * ys.len() / ranks..(i + 1) * ys.len() / ranks];
                let xs = &xs;
                jobs.push(scope.spawn(move || decoder.rows(s, z, width, xs, ys)));
            }
            let mut result = Vec::with_capacity(ys.len());
            for job in jobs {
                result.extend(
                    job.join()
                        .map_err(|_| anyhow::anyhow!("VAE worker failed"))??,
                );
            }
            Ok(result)
        })?;
        let mut pixels = vec![[0f32; 3]; width * height];
        let mut row = vec![[0f32; 3]; width * 256];
        for (tile_row, (&y, result)) in ys.iter().zip(&results).enumerate() {
            // Blend the previous row before the left tile at every crossing.
            let oy = if tile_row == 0 {
                0
            } else {
                ys[tile_row - 1] + 256 - y
            };
            for (tile_col, &x) in xs.iter().enumerate() {
                let ox = if tile_col == 0 {
                    0
                } else {
                    xs[tile_col - 1] + 256 - x
                };
                for v in 0..256 {
                    for u in 0..256 {
                        let token = tile_col * SEQ + v / 16 * 16 + u / 16;
                        let src = token * 768 + v % 16 * 16 + u % 16;
                        let dst = &mut row[v * width + x + u];
                        for c in 0..3 {
                            let mut val = f16_to_f32(result[src + c * 256]);
                            if v < oy {
                                val = blend(pixels[(y + v) * width + x + u][c], val, v, oy);
                            }
                            if u < ox {
                                val = blend(dst[c], val, u, ox);
                            }
                            dst[c] = val;
                        }
                    }
                }
            }
            pixels[y * width..(y + 256) * width].copy_from_slice(&row);
        }
        Ok(image::RgbImage::from_fn(
            width as u32,
            height as u32,
            |x, y| {
                let rgb = pixels[y as usize * width + x as usize];
                image::Rgb(std::array::from_fn(|c| {
                    let v = rgb[c] * [0.229, 0.224, 0.225][c] + [0.485, 0.456, 0.406][c];
                    (255. * v.clamp(0., 1.)).round() as u8
                }))
            },
        ))
    }
}
fn blend(a: f32, b: f32, pos: usize, n: usize) -> f32 {
    a + (b - a) * (pos as f32 / n as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiles_cover_all_supported_sides() -> Result<()> {
        // The widest supported output ratio is 8:1 (2048 by 256).
        let (max_side, _) = canvas(2048, 256)?;
        for dim in (256..=max_side).step_by(32) {
            let tiles = starts(dim);
            assert_eq!(tiles.first(), Some(&0));
            assert_eq!(tiles.last(), Some(&(dim - 256)));
            assert!(
                tiles
                    .windows(2)
                    .all(|p| p[1] > p[0] && p[1] - p[0] <= 192 && p[1] % 16 == 0)
            );
        }
        assert_eq!(starts(512), [0, 128, 256]);
        assert_eq!(angles().len(), SEQ * 32);
        assert_eq!(blend(2., 4., 0, 64), 2.);
        assert_eq!(blend(2., 4., 32, 64), 3.);
        Ok(())
    }
}

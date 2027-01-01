// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3 Video VAE:
//! - 3D Causal CNN Encoder (`EncoderFCN3D`, NDHWC FP16 on Volta HMMA884 Tensor Cores)
//! - 36-layer `ViT3DDecoder` (multi-GPU parallel temporal/spatial tiled decode)
//! - 24-layer `NonCausalViT3DDecoder` (Sol-H3-VAE windowed local-attention fast decode)

use super::weights::{Loader, check_finite_f16, half_vec, read, upload};
use anyhow::{Result, ensure};
use onecat_ops::av_vae::{Pad3dIm2col, TemporalGnSilu};
use onecat_ops::{
    DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, OnecatGemmFp16Desc, Session,
    linear, norm_hc,
};
use onecat_weights::{RawSafetensorsStore as Store, f16_to_f32, f32_to_f16};

pub const LATENTS_MEAN: [f32; 24] = [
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
pub const LATENTS_STD: [f32; 24] = [
    1.2223774, 1.2767264, 1.6831775, 1.7549455, 1.5636216, 2.1941435, 0.9653138, 1.0569886,
    0.8419489, 0.7729953, 1.8955938, 0.94684184, 0.79968095, 0.449889, 0.71974, 0.6936293,
    2.961095, 2.76942, 3.0496185, 2.1088054, 3.2762263, 3.1627357, 2.2816813, 2.6127844,
];
pub(super) const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub(super) const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
pub(super) const VAE_RATIO: usize = 16;
pub(super) const VAE_RATIO_T: usize = 4;
pub(super) const CLIP_LENGTH: usize = 17;
pub(super) const TOKEN_DROP: usize = 3;
pub(super) const FRAME_PRE_PAD: usize = 3; // (-17) % 4 = 3
pub(super) const TOKENS_CHUNK: usize = 5; // ceil(17 / 4)
pub(super) const TOKEN_OVERLAP: usize = 2; // (-3) % 5 = 2
pub(super) const FRAME_OVERLAP: usize = 5; // 2 * 4 - 3 = 5
pub(super) const TILE_SIZE: usize = 256;
pub(super) const TILE_OVERLAP_MIN: usize = 64;
const IM2COL_CHUNK_ROWS: usize = 4096;

// ============================================================================
// 1. 3D Causal CNN Encoder (`EncoderFCN3D`) — NDHWC FP16 on Volta HMMA884
// ============================================================================

struct Conv3dLayer {
    /// Permuted `[out_c, kt * kh * kw * in_c]` FP16 (tap-major, channels inner) to match `Pad3dIm2col`.
    weight: Buffer,
    bias: Buffer,
    in_c: usize,
    out_c: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    stride_t: usize,
    stride_h: usize,
    stride_w: usize,
    pad_t: usize,
    pad_h: (usize, usize),
    pad_w: (usize, usize),
}

struct Conv3dSpec {
    in_c: usize,
    out_c: usize,
    k: (usize, usize, usize),
    stride: (usize, usize, usize),
    pad_t: usize,
    pad_h: (usize, usize),
    pad_w: (usize, usize),
}

impl Conv3dLayer {
    fn load(l: &Loader<'_>, prefix: &str, spec: Conv3dSpec) -> Result<Self> {
        let Conv3dSpec {
            in_c,
            out_c,
            k: (kt, kh, kw),
            stride,
            pad_t,
            pad_h,
            pad_w,
        } = spec;
        let w = l.floats(&format!("{prefix}.weight"), &[out_c, in_c, kt, kh, kw])?;
        let b = l.floats(&format!("{prefix}.bias"), &[out_c])?;
        let taps = kt * kh * kw;
        let col_w = taps * in_c;
        // Reorder [out_c, in_c, kt, kh, kw] -> [out_c, kt, kh, kw, in_c]
        let mut w_ndhwc = vec![0u16; out_c * col_w];
        for oc in 0..out_c {
            for ic in 0..in_c {
                for dt in 0..kt {
                    for dh in 0..kh {
                        for dw in 0..kw {
                            let tap = (dt * kh + dh) * kw + dw;
                            let src = ((((oc * in_c + ic) * kt + dt) * kh + dh) * kw) + dw;
                            let dst = oc * col_w + tap * in_c + ic;
                            w_ndhwc[dst] = f32_to_f16(w[src]);
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: upload(l.s, &w_ndhwc)?,
            bias: upload(l.s, &half_vec(&b))?,
            in_c,
            out_c,
            kt,
            kh,
            kw,
            stride_t: stride.0,
            stride_h: stride.1,
            stride_w: stride.2,
            pad_t,
            pad_h,
            pad_w,
        })
    }

    fn out_shape(&self, in_t: usize, in_h: usize, in_w: usize) -> (usize, usize, usize) {
        let front = if in_t == 1 { 0 } else { self.pad_t * 2 };
        let ot = if in_t == 1 && self.pad_t > 0 {
            1
        } else {
            (in_t + front - self.kt) / self.stride_t + 1
        };
        let oh = (in_h + self.pad_h.0 + self.pad_h.1 - self.kh) / self.stride_h + 1;
        let ow = (in_w + self.pad_w.0 + self.pad_w.1 - self.kw) / self.stride_w + 1;
        (ot, oh, ow)
    }

    fn run(
        &self,
        s: &Session,
        input: &Buffer,
        in_shape: (usize, usize, usize),
        output: &Buffer,
        im2col_buf: &Buffer,
        residual: Option<&Buffer>,
    ) -> Result<(usize, usize, usize)> {
        let (in_t, in_h, in_w) = in_shape;
        let (ot, oh, ow) = self.out_shape(in_t, in_h, in_w);
        let total_rows = ot * oh * ow;
        let col_w = self.kt * self.kh * self.kw * self.in_c;

        if self.kt == 1
            && self.kh == 1
            && self.kw == 1
            && self.stride_t == 1
            && self.stride_h == 1
            && self.stride_w == 1
        {
            let d = OnecatGemmFp16Desc {
                a: input.as_ptr(),
                b: self.weight.as_ptr(),
                bias: self.bias.as_ptr(),
                c: output.as_mut_ptr(),
                m: total_rows as i32,
                n: self.out_c as i32,
                k: self.in_c as i32,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
                row_invariant: false,
            };
            linear::gemm_fp16(s, &d, s.compute_stream())?;
        } else {
            // Single-frame causal conv with pad_t > 0: front zero pad means only the last temporal tap
            // (`dt == kt - 1`) hits frame 0 (`base_t = 0 - (kt - 1)`); `pad_t_front = kt - 1` achieves exact match!
            let pad_t_front = if in_t == 1 && self.pad_t > 0 {
                self.kt - 1
            } else {
                self.pad_t * 2
            };
            let op = Pad3dIm2col {
                in_t,
                in_h,
                in_w,
                channels: self.in_c,
                kt: self.kt,
                kh: self.kh,
                kw: self.kw,
                stride_t: self.stride_t,
                stride_h: self.stride_h,
                stride_w: self.stride_w,
                pad_t_front,
                pad_h_top: self.pad_h.0,
                pad_h_bottom: self.pad_h.1,
                pad_w_left: self.pad_w.0,
                pad_w_right: self.pad_w.1,
            };
            let max_chunk = (im2col_buf.len() / (col_w * 2)).max(1);
            let mut row = 0usize;
            while row < total_rows {
                let chunk = (total_rows - row).min(max_chunk);
                op.run(s, input, im2col_buf, row, chunk)?;
                let d = OnecatGemmFp16Desc {
                    a: im2col_buf.as_ptr(),
                    b: self.weight.as_ptr(),
                    bias: self.bias.as_ptr(),
                    c: Mut::from_buf_offset(output, row * self.out_c * 2).as_mut_ptr(),
                    m: chunk as i32,
                    n: self.out_c as i32,
                    k: col_w as i32,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                    row_invariant: false,
                };
                linear::gemm_fp16(s, &d, s.compute_stream())?;
                row += chunk;
            }
        }
        if let Some(res) = residual {
            norm_hc::add_fp16(
                Ptr::from_buf(output),
                Ptr::from_buf(res),
                Mut::from_buf(output),
                (total_rows * self.out_c) as i64,
                s.compute_stream(),
            )?;
        }
        Ok((ot, oh, ow))
    }
}

struct GnWeights {
    gamma: Buffer,
    beta: Buffer,
}

impl GnWeights {
    fn load(l: &Loader<'_>, prefix: &str, c: usize) -> Result<Self> {
        Ok(Self {
            gamma: l.halves(&format!("{prefix}.weight"), &[c])?,
            beta: l.halves(&format!("{prefix}.bias"), &[c])?,
        })
    }
}

struct ResBlock3d {
    norm1: GnWeights,
    conv1: Conv3dLayer,
    norm2: GnWeights,
    conv2: Conv3dLayer,
    shortcut: Option<Conv3dLayer>,
}

impl ResBlock3d {
    fn load(l: &Loader<'_>, prefix: &str, in_c: usize, out_c: usize) -> Result<Self> {
        let shortcut = if in_c != out_c {
            Some(Conv3dLayer::load(
                l,
                &format!("{prefix}.nin_shortcut"),
                Conv3dSpec {
                    in_c,
                    out_c,
                    k: (1, 1, 1),
                    stride: (1, 1, 1),
                    pad_t: 0,
                    pad_h: (0, 0),
                    pad_w: (0, 0),
                },
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: GnWeights::load(l, &format!("{prefix}.norm1"), in_c)?,
            conv1: Conv3dLayer::load(
                l,
                &format!("{prefix}.conv1"),
                Conv3dSpec {
                    in_c,
                    out_c,
                    k: (3, 3, 3),
                    stride: (1, 1, 1),
                    pad_t: 1,
                    pad_h: (1, 1),
                    pad_w: (1, 1),
                },
            )?,
            norm2: GnWeights::load(l, &format!("{prefix}.norm2"), out_c)?,
            conv2: Conv3dLayer::load(
                l,
                &format!("{prefix}.conv2"),
                Conv3dSpec {
                    in_c: out_c,
                    out_c,
                    k: (3, 3, 3),
                    stride: (1, 1, 1),
                    pad_t: 1,
                    pad_h: (1, 1),
                    pad_w: (1, 1),
                },
            )?,
            shortcut,
        })
    }
}

struct DownLevel {
    blocks: Vec<ResBlock3d>,
    downsample: Option<Conv3dLayer>,
}

pub struct VideoVaeEncoder {
    conv_in: Conv3dLayer,
    levels: Vec<DownLevel>,
    norm_out: GnWeights,
    conv_out: Conv3dLayer,
    quant_conv: Conv3dLayer,
}

impl VideoVaeEncoder {
    pub fn load(s: &Session, file: &Store) -> Result<Self> {
        s.bind_thread()?;
        let l = Loader {
            s,
            file,
            lora: None,
            compact: false,
        };
        let ch = 128usize;
        let ch_mult = [1usize, 2, 2, 4, 4, 8];
        let space_down = [2usize, 2, 2, 2, 1, 1];
        let time_down = [1usize, 2, 2, 1, 1, 1];
        let conv_in = Conv3dLayer::load(
            &l,
            "encoder.conv_in",
            Conv3dSpec {
                in_c: 3,
                out_c: ch * ch_mult[0],
                k: (3, 3, 3),
                stride: (1, 1, 1),
                pad_t: 1,
                pad_h: (1, 1),
                pad_w: (1, 1),
            },
        )?;
        let mut levels = Vec::with_capacity(ch_mult.len());
        let mut prev_c = ch * ch_mult[0];
        for i in 0..ch_mult.len() {
            let out_c = ch * ch_mult[i];
            let mut blocks = Vec::with_capacity(2);
            for b in 0..2 {
                let in_c = if b == 0 { prev_c } else { out_c };
                blocks.push(ResBlock3d::load(
                    &l,
                    &format!("encoder.down.{i}.block.{b}"),
                    in_c,
                    out_c,
                )?);
            }
            let downsample = if space_down[i] * time_down[i] > 1 {
                let sp = if space_down[i] == 2 { (0, 1) } else { (0, 0) };
                Some(Conv3dLayer::load(
                    &l,
                    &format!("encoder.down.{i}.downsample.conv"),
                    Conv3dSpec {
                        in_c: out_c,
                        out_c,
                        k: (3, 3, 3),
                        stride: (time_down[i], space_down[i], space_down[i]),
                        pad_t: 1,
                        pad_h: sp,
                        pad_w: sp,
                    },
                )?)
            } else {
                None
            };
            levels.push(DownLevel { blocks, downsample });
            prev_c = out_c;
        }
        let norm_out = GnWeights::load(&l, "encoder.norm_out", prev_c)?;
        let conv_out = Conv3dLayer::load(
            &l,
            "encoder.conv_out",
            Conv3dSpec {
                in_c: prev_c,
                out_c: 48,
                k: (3, 3, 3),
                stride: (1, 1, 1),
                pad_t: 1,
                pad_h: (1, 1),
                pad_w: (1, 1),
            },
        )?;
        let quant_conv = Conv3dLayer::load(
            &l,
            "quant_conv",
            Conv3dSpec {
                in_c: 48,
                out_c: 48,
                k: (1, 1, 1),
                stride: (1, 1, 1),
                pad_t: 0,
                pad_h: (0, 0),
                pad_w: (0, 0),
            },
        )?;
        Ok(Self {
            conv_in,
            levels,
            norm_out,
            conv_out,
            quant_conv,
        })
    }

    /// Encodes a single spatial tile `[T, H, W, 3]` RGB (in `[0, 1]`) -> moments `[T_lat, H/16, W/16, 48]` f32.
    fn encode_tile(
        &self,
        s: &Session,
        tile_rgb: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, (usize, usize, usize))> {
        s.bind_thread()?;
        // ImageNet normalization: (rgb - mean) / std
        let mut norm_in = Vec::with_capacity(t * h * w * 3);
        for px in tile_rgb.chunks_exact(3) {
            for c in 0..3 {
                norm_in.push(f32_to_f16((px[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]));
            }
        }
        let im2col = s.alloc_buffer(IM2COL_CHUNK_ROWS * 27 * 1024 * 2)?;
        let mut x = upload(s, &norm_in)?;
        let mut shape = (t, h, w);

        let cur_out = s.alloc_buffer(shape.0 * shape.1 * shape.2 * 128 * 2)?;
        shape = self.conv_in.run(s, &x, shape, &cur_out, &im2col, None)?;
        x = cur_out;

        for level in &self.levels {
            for blk in &level.blocks {
                let (ct, ch, cw) = shape;
                let norm_buf = s.alloc_buffer(ct * ch * cw * blk.conv1.in_c * 2)?;
                TemporalGnSilu {
                    num_frames: ct,
                    spatial_size: ch * cw,
                    channels: blk.conv1.in_c,
                    num_groups: 32,
                    eps: 1e-6,
                    apply_silu: true,
                }
                .run(
                    s,
                    &x,
                    Some(&blk.norm1.gamma),
                    Some(&blk.norm1.beta),
                    &norm_buf,
                )?;
                let h1 = s.alloc_buffer(ct * ch * cw * blk.conv1.out_c * 2)?;
                blk.conv1.run(s, &norm_buf, shape, &h1, &im2col, None)?;

                let residual = if let Some(sc) = &blk.shortcut {
                    let res = s.alloc_buffer(ct * ch * cw * sc.out_c * 2)?;
                    sc.run(s, &x, shape, &res, &im2col, None)?;
                    res
                } else {
                    x
                };

                let norm2_buf = s.alloc_buffer(ct * ch * cw * blk.conv2.in_c * 2)?;
                TemporalGnSilu {
                    num_frames: ct,
                    spatial_size: ch * cw,
                    channels: blk.conv2.in_c,
                    num_groups: 32,
                    eps: 1e-6,
                    apply_silu: true,
                }
                .run(
                    s,
                    &h1,
                    Some(&blk.norm2.gamma),
                    Some(&blk.norm2.beta),
                    &norm2_buf,
                )?;
                let h2 = s.alloc_buffer(ct * ch * cw * blk.conv2.out_c * 2)?;
                blk.conv2
                    .run(s, &norm2_buf, shape, &h2, &im2col, Some(&residual))?;
                x = h2;
            }
            if let Some(ds) = &level.downsample {
                let next_shape = ds.out_shape(shape.0, shape.1, shape.2);
                let out =
                    s.alloc_buffer(next_shape.0 * next_shape.1 * next_shape.2 * ds.out_c * 2)?;
                shape = ds.run(s, &x, shape, &out, &im2col, None)?;
                x = out;
            }
        }
        let (ct, ch, cw) = shape;
        let norm_end = s.alloc_buffer(ct * ch * cw * 1024 * 2)?;
        TemporalGnSilu {
            num_frames: ct,
            spatial_size: ch * cw,
            channels: 1024,
            num_groups: 32,
            eps: 1e-6,
            apply_silu: true,
        }
        .run(
            s,
            &x,
            Some(&self.norm_out.gamma),
            Some(&self.norm_out.beta),
            &norm_end,
        )?;
        let out_c = s.alloc_buffer(ct * ch * cw * 48 * 2)?;
        shape = self
            .conv_out
            .run(s, &norm_end, shape, &out_c, &im2col, None)?;
        let q_out = s.alloc_buffer(shape.0 * shape.1 * shape.2 * 48 * 2)?;
        shape = self
            .quant_conv
            .run(s, &out_c, shape, &q_out, &im2col, None)?;
        let raw_f16 = read::<u16>(s, &q_out, shape.0 * shape.1 * shape.2 * 48)?;
        check_finite_f16(&raw_f16, "video VAE encoder")?;
        let vals = raw_f16.into_iter().map(f16_to_f32).collect();
        Ok((vals, shape))
    }

    /// Spatial tiled encode for one temporal clip `[T, H, W, 3]` -> `[48, T_lat, H/16, W/16]` f32.
    fn encode_clip_tiled(
        &self,
        s: &Session,
        frames: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let (ys, y_lens, y_ov) = split_tiles(h);
        let (xs, x_lens, x_ov) = split_tiles(w);
        let lh = h / VAE_RATIO;
        let lw = w / VAE_RATIO;

        type TileOut = (Vec<f32>, usize, usize, usize);
        let mut tile_grid: Vec<Vec<TileOut>> = Vec::with_capacity(ys.len());
        let mut lt = 0usize;
        for (&yi, &yl) in ys.iter().zip(&y_lens) {
            let mut row = Vec::with_capacity(xs.len());
            for (&xi, &xl) in xs.iter().zip(&x_lens) {
                let mut tile = vec![0f32; t * yl * xl * 3];
                for fi in 0..t {
                    for dy in 0..yl {
                        let src_off = ((fi * h + yi + dy) * w + xi) * 3;
                        let dst_off = ((fi * yl + dy) * xl) * 3;
                        tile[dst_off..dst_off + xl * 3]
                            .copy_from_slice(&frames[src_off..src_off + xl * 3]);
                    }
                }
                let (m_ndhwc, (mt, mh, mw)) = self.encode_tile(s, &tile, t, yl, xl)?;
                lt = mt;
                row.push((m_ndhwc, mt, mh, mw));
            }
            tile_grid.push(row);
        }

        // Linear-blend spatial overlaps in latent space -> [48, lt, lh, lw]
        let mut out = vec![0f32; 48 * lt * lh * lw];
        let mut weight_acc = vec![0f32; lt * lh * lw];
        for (ti, &yi) in ys.iter().enumerate() {
            let ly = yi / VAE_RATIO;
            let top_ov = if ti > 0 { y_ov[ti - 1] / VAE_RATIO } else { 0 };
            let bot_ov = if ti + 1 < ys.len() {
                y_ov[ti] / VAE_RATIO
            } else {
                0
            };
            for (tj, &xi) in xs.iter().enumerate() {
                let lx = xi / VAE_RATIO;
                let left_ov = if tj > 0 { x_ov[tj - 1] / VAE_RATIO } else { 0 };
                let right_ov = if tj + 1 < xs.len() {
                    x_ov[tj] / VAE_RATIO
                } else {
                    0
                };
                let (ref m, mt, mh, mw) = tile_grid[ti][tj];
                for ft in 0..mt {
                    for dy in 0..mh {
                        let wy = if dy < top_ov {
                            dy as f32 / top_ov as f32
                        } else if dy >= mh - bot_ov && bot_ov > 0 {
                            (mh - 1 - dy) as f32 / bot_ov as f32
                        } else {
                            1.0
                        };
                        for dx in 0..mw {
                            let wx = if dx < left_ov {
                                dx as f32 / left_ov as f32
                            } else if dx >= mw - right_ov && right_ov > 0 {
                                (mw - 1 - dx) as f32 / right_ov as f32
                            } else {
                                1.0
                            };
                            let w_tot = (wx * wy).max(1e-6);
                            let dst_p = (ft * lh + ly + dy) * lw + lx + dx;
                            let src_p = ((ft * mh + dy) * mw + dx) * 48;
                            weight_acc[dst_p] += w_tot;
                            for c in 0..48 {
                                out[c * lt * lh * lw + dst_p] += m[src_p + c] * w_tot;
                            }
                        }
                    }
                }
            }
        }
        for p in 0..(lt * lh * lw) {
            let inv = 1.0 / weight_acc[p].max(1e-6);
            for c in 0..48 {
                out[c * lt * lh * lw + p] *= inv;
            }
        }
        Ok((out, lt))
    }

    /// Encodes `[T, H, W, 3]` RGB (in `[0, 1]`) -> normalized latents `[24, T_lat, H/16, W/16]`.
    pub fn encode(
        &self,
        s: &Session,
        frames: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize)> {
        ensure!(
            t >= 1 && h.is_multiple_of(16) && w.is_multiple_of(16) && frames.len() == t * h * w * 3,
            "invalid video VAE encode shape"
        );
        let lh = h / VAE_RATIO;
        let lw = w / VAE_RATIO;
        let (moments_48, lt) = if t == 1 {
            let (m, mt) = self.encode_clip_tiled(s, frames, 1, h, w)?;
            // Keep last temporal slice
            let plane = lh * lw;
            let mut last = vec![0f32; 48 * plane];
            for c in 0..48 {
                let off = (c * mt + (mt - 1)) * plane;
                last[c * plane..(c + 1) * plane].copy_from_slice(&m[off..off + plane]);
            }
            (last, 1)
        } else {
            let n_clips = t.div_ceil(CLIP_LENGTH);
            let mut per_clip = Vec::with_capacity(n_clips);
            let mut total_lt = 0usize;
            for ci in 0..n_clips {
                let f0 = ci * CLIP_LENGTH;
                let f1 = (f0 + CLIP_LENGTH).min(t);
                let mut clip = Vec::with_capacity(CLIP_LENGTH * h * w * 3);
                clip.extend_from_slice(&frames[f0 * h * w * 3..f1 * h * w * 3]);
                while clip.len() < CLIP_LENGTH * h * w * 3 {
                    let last_frame = &frames[(f1 - 1) * h * w * 3..f1 * h * w * 3];
                    clip.extend_from_slice(last_frame);
                }
                let (m, mt) = self.encode_clip_tiled(s, &clip, CLIP_LENGTH, h, w)?;
                total_lt += mt;
                per_clip.push((m, mt));
            }
            let keep_lt = total_lt.saturating_sub(TOKEN_DROP);
            let plane = lh * lw;
            let mut combined = vec![0f32; 48 * keep_lt * plane];
            let mut t_off = 0usize;
            for (m, mt) in per_clip {
                let copy_t = mt.min(keep_lt.saturating_sub(t_off));
                if copy_t > 0 {
                    for c in 0..48 {
                        let src = &m[(c * mt) * plane..(c * mt + copy_t) * plane];
                        let dst = &mut combined
                            [(c * keep_lt + t_off) * plane..(c * keep_lt + t_off + copy_t) * plane];
                        dst.copy_from_slice(src);
                    }
                    t_off += copy_t;
                }
            }
            (combined, keep_lt)
        };

        // Take posterior mean (first 24 of 48 channels) and normalize by LATENTS_MEAN/STD
        let mut latents = vec![0f32; 24 * lt * lh * lw];
        let stride = lt * lh * lw;
        for c in 0..24 {
            let mean = LATENTS_MEAN[c];
            let inv_std = 1.0 / LATENTS_STD[c];
            for i in 0..stride {
                latents[c * stride + i] = (moments_48[c * stride + i] - mean) * inv_std;
            }
        }
        Ok((latents, lt))
    }
}

// ============================================================================

pub(super) fn split_tiles(input_len: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if TILE_SIZE >= input_len {
        return (vec![0], vec![input_len], Vec::new());
    }
    let mut n = input_len.div_ceil(TILE_SIZE);
    let mut overlaps;
    let remaining;
    loop {
        overlaps = vec![TILE_OVERLAP_MIN; n - 1];
        let total = TILE_SIZE * n;
        let ov_sum: usize = overlaps.iter().sum();
        if total < ov_sum + input_len {
            n += 1;
        } else {
            remaining = total - ov_sum - input_len;
            break;
        }
    }
    let units = remaining / VAE_RATIO;
    for i in 0..units {
        overlaps[i % (n - 1)] += VAE_RATIO;
    }
    let mut starts = Vec::with_capacity(n);
    starts.push(0);
    for i in 0..(n - 1) {
        starts.push(starts[i] + TILE_SIZE - overlaps[i]);
    }
    (starts, vec![TILE_SIZE; n], overlaps)
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Qwen3-VL-32B Vision Tower + DeepStack + 3D MRoPE for MiniMax-H3 Ref2VA.
//! Loads `visual.*` directly from `qwen3vl_32b_minimax_h3_*.safetensors`.

use super::weights::{Linear, Loader, half_vec, read, upload};
use anyhow::{Result, ensure};
use onecat_ops::{
    DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, OnecatVisionLayerNormDesc,
    OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, Session, mem, vision,
};
use onecat_weights::{RawSafetensorsStore as Store, f32_to_f16};

const VIT_H: usize = 1152;
const VIT_HEADS: usize = 16;
const VIT_HEAD_DIM: usize = 72; // 1152 / 16
const VIT_MLP: usize = 4304;
const VIT_DEPTH: usize = 27;
const VIT_PATCH: usize = 16;
const VIT_TEMP_PATCH: usize = 2;
const VIT_MERGE: usize = 2;
const VIT_MERGE_DIM: usize = VIT_H * VIT_MERGE * VIT_MERGE; // 4608
const VIT_OUT_DIM: usize = 5120;
const VIT_POS_GRID: usize = 48; // 48*48 = 2304
const VIT_EPS: f32 = 1e-6;
const DEEPSTACK_INDEXES: [usize; 3] = [8, 16, 24];

const MIN_PIXELS: usize = 3136;
const MAX_PIXELS: usize = 12_845_056;

struct Merger {
    norm_w: Buffer,
    norm_b: Buffer,
    fc1: Linear,
    fc2: Linear,
    postshuffle_norm: bool,
}

impl Merger {
    fn load(l: &Loader<'_>, prefix: &str, postshuffle_norm: bool) -> Result<Self> {
        let norm_dim = if postshuffle_norm {
            VIT_MERGE_DIM
        } else {
            VIT_H
        };
        Ok(Self {
            norm_w: l.halves(&format!("{prefix}.norm.weight"), &[norm_dim])?,
            norm_b: l.halves(&format!("{prefix}.norm.bias"), &[norm_dim])?,
            fc1: l.dense(
                &format!("{prefix}.linear_fc1"),
                VIT_MERGE_DIM,
                VIT_MERGE_DIM,
                true,
            )?,
            fc2: l.dense(
                &format!("{prefix}.linear_fc2"),
                VIT_MERGE_DIM,
                VIT_OUT_DIM,
                true,
            )?,
            postshuffle_norm,
        })
    }

    fn forward(
        &self,
        s: &Session,
        x: &Buffer,
        num_patches: usize,
        scratch: &Buffer,
    ) -> Result<Buffer> {
        let merged = num_patches / (VIT_MERGE * VIT_MERGE);
        let norm_buf = s.alloc_buffer(merged * VIT_MERGE_DIM * 2)?;
        if self.postshuffle_norm {
            vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: x.as_ptr(),
                    gamma: self.norm_w.as_ptr(),
                    beta: self.norm_b.as_ptr(),
                    output: norm_buf.as_mut_ptr(),
                    num_tokens: merged as i32,
                    hidden_size: VIT_MERGE_DIM as i32,
                    eps: VIT_EPS,
                    ..Default::default()
                },
                s.compute_stream(),
            )?;
        } else {
            vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: x.as_ptr(),
                    gamma: self.norm_w.as_ptr(),
                    beta: self.norm_b.as_ptr(),
                    output: norm_buf.as_mut_ptr(),
                    num_tokens: num_patches as i32,
                    hidden_size: VIT_H as i32,
                    eps: VIT_EPS,
                    ..Default::default()
                },
                s.compute_stream(),
            )?;
        }
        let h1 = s.alloc_buffer(merged * VIT_MERGE_DIM * 2)?;
        self.fc1.run(s, &norm_buf, &h1, merged, scratch)?;
        vision::gelu_fp16(
            Ptr::from_buf(&h1),
            Mut::from_buf(&h1),
            (merged * VIT_MERGE_DIM) as i64,
            s.compute_stream(),
        )?;
        let out = s.alloc_buffer(merged * VIT_OUT_DIM * 2)?;
        self.fc2.run(s, &h1, &out, merged, scratch)?;
        Ok(out)
    }
}

struct VitBlock {
    norm1_w: Buffer,
    norm1_b: Buffer,
    norm2_w: Buffer,
    norm2_b: Buffer,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

impl VitBlock {
    fn load(l: &Loader<'_>, idx: usize) -> Result<Self> {
        let p = format!("visual.blocks.{idx}");
        Ok(Self {
            norm1_w: l.halves(&format!("{p}.norm1.weight"), &[VIT_H])?,
            norm1_b: l.halves(&format!("{p}.norm1.bias"), &[VIT_H])?,
            norm2_w: l.halves(&format!("{p}.norm2.weight"), &[VIT_H])?,
            norm2_b: l.halves(&format!("{p}.norm2.bias"), &[VIT_H])?,
            qkv: l.dense(&format!("{p}.attn.qkv"), VIT_H, VIT_H * 3, true)?,
            proj: l.dense(&format!("{p}.attn.proj"), VIT_H, VIT_H, true)?,
            fc1: l.dense(&format!("{p}.mlp.linear_fc1"), VIT_H, VIT_MLP, true)?,
            fc2: l.dense(&format!("{p}.mlp.linear_fc2"), VIT_MLP, VIT_H, true)?,
        })
    }
}

pub struct Qwen3VlVision {
    patch_embed: Linear,
    pos_embed: Vec<f32>, // [2304, 1152] on CPU for exact bilinear interpolation
    blocks: Vec<VitBlock>,
    merger: Merger,
    deepstack: Vec<Merger>,
}

pub struct VisionBlockOutput {
    pub merged_f16: Vec<u16>,
    pub deepstack_f16: [Vec<u16>; 3],
    pub grid_thw: [usize; 3],
}

impl Qwen3VlVision {
    pub fn load(s: &Session, file: &Store) -> Result<Self> {
        s.bind_thread()?;
        let l = Loader {
            s,
            file,
            lora: None,
            compact: false,
        };
        let pe_w = l.floats(
            "visual.patch_embed.proj.weight",
            &[VIT_H, 3, VIT_TEMP_PATCH, VIT_PATCH, VIT_PATCH],
        )?;
        let pe_b = l.floats("visual.patch_embed.proj.bias", &[VIT_H])?;
        let patch_embed = Linear::from_float(s, &pe_w, &pe_b)?;
        let pos_embed = l.floats(
            "visual.pos_embed.weight",
            &[VIT_POS_GRID * VIT_POS_GRID, VIT_H],
        )?;
        let blocks = (0..VIT_DEPTH)
            .map(|i| VitBlock::load(&l, i))
            .collect::<Result<Vec<_>>>()?;
        let merger = Merger::load(&l, "visual.merger", false)?;
        let deepstack = (0..3)
            .map(|i| Merger::load(&l, &format!("visual.deepstack_merger_list.{i}"), true))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack,
        })
    }

    /// Encodes a single image (`frames = &[rgb_hwc_f32, rgb_hwc_f32]`) or a 2-frame video block
    /// (`[2, H, W, 3]` RGB in `[0, 1]`).
    pub fn encode_pair(
        &self,
        s: &Session,
        frame0: &[f32],
        frame1: &[f32],
        height: usize,
        width: usize,
    ) -> Result<VisionBlockOutput> {
        s.bind_thread()?;
        let (h_bar, w_bar) =
            smart_resize(height, width, VIT_PATCH * VIT_MERGE, MIN_PIXELS, MAX_PIXELS);
        let f0 = bilinear_resize_rgb(frame0, height, width, h_bar, w_bar);
        let f1 = bilinear_resize_rgb(frame1, height, width, h_bar, w_bar);

        let gh = h_bar / VIT_PATCH;
        let gw = w_bar / VIT_PATCH;
        let num_patches = gh * gw;
        let patch_dim = 3 * VIT_TEMP_PATCH * VIT_PATCH * VIT_PATCH;
        let mut flat = vec![0u16; num_patches * patch_dim];
        // Exact ComfyUI `qwen2vl_patchify` permutation:
        // (mh, mw, mr, mc, c, t, ph, pw) with (px - 0.5) / 0.5
        let mh = gh / VIT_MERGE;
        let mw = gw / VIT_MERGE;
        let mut p_idx = 0usize;
        for br in 0..mh {
            for bc in 0..mw {
                for mr in 0..VIT_MERGE {
                    for mc in 0..VIT_MERGE {
                        let pr = br * VIT_MERGE + mr;
                        let pc = bc * VIT_MERGE + mc;
                        let base = p_idx * patch_dim;
                        let mut k = 0usize;
                        for c in 0..3 {
                            for t in 0..2 {
                                let src = if t == 0 { &f0 } else { &f1 };
                                for ph in 0..VIT_PATCH {
                                    let y = pr * VIT_PATCH + ph;
                                    for pw in 0..VIT_PATCH {
                                        let x = pc * VIT_PATCH + pw;
                                        let v = (src[(y * w_bar + x) * 3 + c] - 0.5) * 2.0;
                                        flat[base + k] = f32_to_f16(v);
                                        k += 1;
                                    }
                                }
                            }
                        }
                        p_idx += 1;
                    }
                }
            }
        }

        // Interpolated 2D position embeddings in spatial-merge order.
        let pos_f16 = self.interpolate_pos_embed(gh, gw);
        let (rope_cos, rope_sin) = build_vit_rope(gh, gw);

        let scratch = s.alloc_buffer(0)?;
        let patches_gpu = upload(s, &flat)?;
        let x = s.alloc_buffer(num_patches * VIT_H * 2)?;
        self.patch_embed
            .run(s, &patches_gpu, &x, num_patches, &scratch)?;
        let pos_gpu = upload(s, &pos_f16)?;
        // x += pos_embed
        onecat_ops::norm_hc::add_fp16(
            Ptr::from_buf(&x),
            Ptr::from_buf(&pos_gpu),
            Mut::from_buf(&x),
            (num_patches * VIT_H) as i64,
            s.compute_stream(),
        )?;

        let norm_buf = s.alloc_buffer(num_patches * VIT_H * 2)?;
        let qkv_buf = s.alloc_buffer(num_patches * 3 * VIT_H * 2)?;
        let q_buf = s.alloc_buffer(num_patches * VIT_H * 2)?;
        let k_buf = s.alloc_buffer(num_patches * VIT_H * 2)?;
        let v_buf = s.alloc_buffer(num_patches * VIT_H * 2)?;
        let attn_out = s.alloc_buffer(num_patches * VIT_H * 2)?;
        let proj_out = s.alloc_buffer(num_patches * VIT_H * 2)?;
        let mlp_buf = s.alloc_buffer(num_patches * VIT_MLP * 2)?;
        let cos_gpu = upload(s, &rope_cos)?;
        let sin_gpu = upload(s, &rope_sin)?;
        let cu_seqlens = upload(s, &[0i32, num_patches as i32])?;

        let mut ds_outputs: Vec<Vec<u16>> = Vec::with_capacity(3);
        let merged_tokens = num_patches / (VIT_MERGE * VIT_MERGE);

        for (bi, blk) in self.blocks.iter().enumerate() {
            vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: x.as_ptr(),
                    gamma: blk.norm1_w.as_ptr(),
                    beta: blk.norm1_b.as_ptr(),
                    output: norm_buf.as_mut_ptr(),
                    num_tokens: num_patches as i32,
                    hidden_size: VIT_H as i32,
                    eps: VIT_EPS,
                    ..Default::default()
                },
                s.compute_stream(),
            )?;
            blk.qkv.run(s, &norm_buf, &qkv_buf, num_patches, &scratch)?;
            // Split [N, 3, H] -> Q, K, V [N, H]
            split_qkv_rows(s, &qkv_buf, &q_buf, &k_buf, &v_buf, num_patches, VIT_H)?;
            vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: q_buf.as_mut_ptr(),
                    k_inout: k_buf.as_mut_ptr(),
                    rotary_pos_cos: cos_gpu.as_ptr().cast(),
                    rotary_pos_sin: sin_gpu.as_ptr().cast(),
                    total_tokens: num_patches as i32,
                    num_heads: VIT_HEADS as i32,
                    head_dim: VIT_HEAD_DIM as i32,
                    neox_style: true,
                },
                s.compute_stream(),
            )?;
            vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: q_buf.as_ptr(),
                    k: k_buf.as_ptr(),
                    v: v_buf.as_ptr(),
                    cu_seqlens: cu_seqlens.as_ptr().cast(),
                    output: attn_out.as_mut_ptr(),
                    total_tokens: num_patches as i32,
                    num_images: 1,
                    num_heads: VIT_HEADS as i32,
                    head_dim: VIT_HEAD_DIM as i32,
                    softmax_scale: (VIT_HEAD_DIM as f32).powf(-0.5),
                },
                s.compute_stream(),
            )?;
            blk.proj
                .run(s, &attn_out, &proj_out, num_patches, &scratch)?;
            onecat_ops::norm_hc::add_fp16(
                Ptr::from_buf(&x),
                Ptr::from_buf(&proj_out),
                Mut::from_buf(&x),
                (num_patches * VIT_H) as i64,
                s.compute_stream(),
            )?;

            vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: x.as_ptr(),
                    gamma: blk.norm2_w.as_ptr(),
                    beta: blk.norm2_b.as_ptr(),
                    output: norm_buf.as_mut_ptr(),
                    num_tokens: num_patches as i32,
                    hidden_size: VIT_H as i32,
                    eps: VIT_EPS,
                    ..Default::default()
                },
                s.compute_stream(),
            )?;
            blk.fc1.run(s, &norm_buf, &mlp_buf, num_patches, &scratch)?;
            vision::gelu_fp16(
                Ptr::from_buf(&mlp_buf),
                Mut::from_buf(&mlp_buf),
                (num_patches * VIT_MLP) as i64,
                s.compute_stream(),
            )?;
            blk.fc2.run(s, &mlp_buf, &proj_out, num_patches, &scratch)?;
            onecat_ops::norm_hc::add_fp16(
                Ptr::from_buf(&x),
                Ptr::from_buf(&proj_out),
                Mut::from_buf(&x),
                (num_patches * VIT_H) as i64,
                s.compute_stream(),
            )?;

            if let Some(ds_idx) = DEEPSTACK_INDEXES.iter().position(|&v| v == bi) {
                let ds_gpu = self.deepstack[ds_idx].forward(s, &x, num_patches, &scratch)?;
                ds_outputs.push(read(s, &ds_gpu, merged_tokens * VIT_OUT_DIM)?);
            }
        }
        let merged_gpu = self.merger.forward(s, &x, num_patches, &scratch)?;
        let merged_f16 = read(s, &merged_gpu, merged_tokens * VIT_OUT_DIM)?;
        ensure!(ds_outputs.len() == 3, "expected 3 DeepStack outputs");
        let mut iter = ds_outputs.into_iter();
        let deepstack_f16 = [
            iter.next().unwrap_or_default(),
            iter.next().unwrap_or_default(),
            iter.next().unwrap_or_default(),
        ];
        Ok(VisionBlockOutput {
            merged_f16,
            deepstack_f16,
            grid_thw: [1, gh, gw],
        })
    }

    fn interpolate_pos_embed(&self, gh: usize, gw: usize) -> Vec<u16> {
        let mut grid_vals = vec![0f32; gh * gw * VIT_H];
        let gmax = (VIT_POS_GRID - 1) as f32;
        for r in 0..gh {
            let fy = if gh > 1 {
                r as f32 * gmax / (gh - 1) as f32
            } else {
                0.0
            };
            let y0 = (fy.floor() as usize).min(VIT_POS_GRID - 1);
            let y1 = (y0 + 1).min(VIT_POS_GRID - 1);
            let dy = fy - y0 as f32;
            for c in 0..gw {
                let fx = if gw > 1 {
                    c as f32 * gmax / (gw - 1) as f32
                } else {
                    0.0
                };
                let x0 = (fx.floor() as usize).min(VIT_POS_GRID - 1);
                let x1 = (x0 + 1).min(VIT_POS_GRID - 1);
                let dx = fx - x0 as f32;
                let w00 = (1.0 - dy) * (1.0 - dx);
                let w01 = (1.0 - dy) * dx;
                let w10 = dy * (1.0 - dx);
                let w11 = dy * dx;
                let i00 = (y0 * VIT_POS_GRID + x0) * VIT_H;
                let i01 = (y0 * VIT_POS_GRID + x1) * VIT_H;
                let i10 = (y1 * VIT_POS_GRID + x0) * VIT_H;
                let i11 = (y1 * VIT_POS_GRID + x1) * VIT_H;
                let dst = (r * gw + c) * VIT_H;
                for d in 0..VIT_H {
                    grid_vals[dst + d] = w00 * self.pos_embed[i00 + d]
                        + w01 * self.pos_embed[i01 + d]
                        + w10 * self.pos_embed[i10 + d]
                        + w11 * self.pos_embed[i11 + d];
                }
            }
        }
        // Permute into spatial-merge block order (mh, mw, 2, 2, H)
        let mh = gh / VIT_MERGE;
        let mw = gw / VIT_MERGE;
        let mut out = Vec::with_capacity(gh * gw * VIT_H);
        for br in 0..mh {
            for bc in 0..mw {
                for mr in 0..VIT_MERGE {
                    for mc in 0..VIT_MERGE {
                        let r = br * VIT_MERGE + mr;
                        let c = bc * VIT_MERGE + mc;
                        let src = &grid_vals[(r * gw + c) * VIT_H..(r * gw + c + 1) * VIT_H];
                        out.extend(half_vec(src));
                    }
                }
            }
        }
        out
    }
}

fn split_qkv_rows(
    s: &Session,
    qkv: &Buffer,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    rows: usize,
    hidden: usize,
) -> Result<()> {
    let row_bytes = hidden * 2;
    let cu = s.compute_stream();
    for r in 0..rows {
        let base = r * 3 * row_bytes;
        let dst = r * row_bytes;
        mem::memcpy_d2d_async(
            Mut::from_buf_offset(q, dst),
            Ptr::from_buf_offset(qkv, base),
            row_bytes,
            cu,
        )?;
        mem::memcpy_d2d_async(
            Mut::from_buf_offset(k, dst),
            Ptr::from_buf_offset(qkv, base + row_bytes),
            row_bytes,
            cu,
        )?;
        mem::memcpy_d2d_async(
            Mut::from_buf_offset(v, dst),
            Ptr::from_buf_offset(qkv, base + 2 * row_bytes),
            row_bytes,
            cu,
        )?;
    }
    Ok(())
}

fn build_vit_rope(gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let dim_half = VIT_HEAD_DIM / 4; // 18 frequencies per axis -> 36 pairs -> 72 head_dim
    let inv: Vec<f32> = (0..dim_half)
        .map(|i| 10_000.0f32.powf(-((2 * i) as f32) / (VIT_HEAD_DIM / 2) as f32))
        .collect();
    let mh = gh / VIT_MERGE;
    let mw = gw / VIT_MERGE;
    let total = gh * gw;
    let mut cos = Vec::with_capacity(total * VIT_HEAD_DIM / 2);
    let mut sin = Vec::with_capacity(total * VIT_HEAD_DIM / 2);
    for br in 0..mh {
        for bc in 0..mw {
            for mr in 0..VIT_MERGE {
                for mc in 0..VIT_MERGE {
                    let r = (br * VIT_MERGE + mr) as f32;
                    let c = (bc * VIT_MERGE + mc) as f32;
                    for &f in &inv {
                        let a = r * f;
                        cos.push(a.cos());
                        sin.push(a.sin());
                    }
                    for &f in &inv {
                        let a = c * f;
                        cos.push(a.cos());
                        sin.push(a.sin());
                    }
                }
            }
        }
    }
    (cos, sin)
}

pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let mut h_bar = ((height as f64 / factor as f64).round() as usize * factor).max(factor);
    let mut w_bar = ((width as f64 / factor as f64).round() as usize * factor).max(factor);
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
        w_bar = ((width as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width).max(1) as f64).sqrt();
        h_bar = ((height as f64 * beta / factor as f64).ceil() as usize * factor).max(factor);
        w_bar = ((width as f64 * beta / factor as f64).ceil() as usize * factor).max(factor);
    }
    (h_bar, w_bar)
}

/// Bilinear resize (`align_corners=False`, matching PyTorch `F.interpolate(..., mode='bilinear')`).
pub fn bilinear_resize_rgb(
    src: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    if in_h == out_h && in_w == out_w {
        return src.to_vec();
    }
    let mut dst = vec![0f32; out_h * out_w * 3];
    let scale_y = in_h as f32 / out_h as f32;
    let scale_x = in_w as f32 / out_w as f32;
    for oy in 0..out_h {
        let fy = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (in_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(in_h - 1);
        let wy = fy - y0 as f32;
        for ox in 0..out_w {
            let fx = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (in_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(in_w - 1);
            let wx = fx - x0 as f32;
            let i00 = (y0 * in_w + x0) * 3;
            let i01 = (y0 * in_w + x1) * 3;
            let i10 = (y1 * in_w + x0) * 3;
            let i11 = (y1 * in_w + x1) * 3;
            let out_i = (oy * out_w + ox) * 3;
            for c in 0..3 {
                let top = src[i00 + c] * (1.0 - wx) + src[i01 + c] * wx;
                let bot = src[i10 + c] * (1.0 - wx) + src[i11 + c] * wx;
                dst[out_i + c] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    dst
}

/// Builds Qwen3-VL interleaved 3D MRoPE `[seq_len, 64, 2]` `(cos, sin)` angles for `DenseAttention`
/// (`rope_theta = 5_000_000.0`, `mrope_section = [24, 20, 20]`).
pub fn build_qwen3vl_mrope_angles(
    seq_len: usize,
    vision_spans: &[(usize, usize, [usize; 3])], // (start, len, [gt, gh, gw])
) -> Vec<f32> {
    let mut pos_t = vec![0i64; seq_len];
    let mut pos_h = vec![0i64; seq_len];
    let mut pos_w = vec![0i64; seq_len];
    for i in 0..seq_len {
        pos_t[i] = i as i64;
        pos_h[i] = i as i64;
        pos_w[i] = i as i64;
    }
    if !vision_spans.is_empty() {
        let mut offset: i64 = 0;
        for &(start, len, grid) in vision_spans {
            let end = start + len;
            let mh = (grid[1] / 2) as i64;
            let mw = (grid[2] / 2) as i64;
            let len_max = (grid[0].max(grid[1]).max(grid[2]) / 2) as i64;
            let base = start as i64 + offset;
            for idx in 0..len {
                let row = idx as i64 / mw.max(1);
                let col = idx as i64 % mw.max(1);
                pos_t[start + idx] = base;
                pos_h[start + idx] = base + row.min(mh.saturating_sub(1));
                pos_w[start + idx] = base + col;
            }
            let start_next = base + len_max;
            for j in end..seq_len {
                let p = start_next + (j - end) as i64;
                pos_t[j] = p;
                pos_h[j] = p;
                pos_w[j] = p;
            }
            offset += len_max - len as i64;
        }
    }

    // Interleaved MRoPE section [24, 20, 20]:
    // pair idx % 3 == 1 (for idx < 60) -> H; idx % 3 == 2 (for idx < 60) -> W; else -> T.
    let inv: Vec<f32> = (0..64)
        .map(|j| 5_000_000.0f32.powf(-(j as f32) / 64.0))
        .collect();
    let mut angles = Vec::with_capacity(seq_len * 128);
    for i in 0..seq_len {
        for (j, &freq) in inv.iter().enumerate() {
            let p = if j < 60 && j % 3 == 1 {
                pos_h[i]
            } else if j < 60 && j % 3 == 2 {
                pos_w[i]
            } else {
                pos_t[i]
            } as f32;
            let a = p * freq;
            angles.extend([a.cos(), a.sin()]);
        }
    }
    angles
}

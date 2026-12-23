// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3 Audio VAE DAC Encoder + Causal Attention Projection (`pre_block`).

use super::audio_vae::{Conv1dF32, Conv1dSpec};
use super::weights::{Loader, upload};
use anyhow::Result;
use onecat_ops::DeviceBuffer as Buffer;

// DAC Encoder components (for reference audio / reference video soundtrack encoding)
pub(super) struct DacResidual {
    pub(super) a1: Buffer,
    pub(super) c1: Conv1dF32,
    pub(super) a2: Buffer,
    pub(super) c2: Conv1dF32,
}

impl DacResidual {
    fn load(l: &Loader<'_>, prefix: &str, dim: usize, dil: usize) -> Result<Self> {
        Ok(Self {
            a1: upload(
                l.s,
                &l.floats(&format!("{prefix}.block.0.alpha"), &[1, dim, 1])?,
            )?,
            c1: Conv1dF32::load(
                l,
                &format!("{prefix}.block.1"),
                Conv1dSpec {
                    in_c: dim,
                    out_c: dim,
                    k: 7,
                    stride: 1,
                    dilation: dil,
                    pad: 3 * dil,
                    has_bias: true,
                },
            )?,
            a2: upload(
                l.s,
                &l.floats(&format!("{prefix}.block.2.alpha"), &[1, dim, 1])?,
            )?,
            c2: Conv1dF32::load(
                l,
                &format!("{prefix}.block.3"),
                Conv1dSpec {
                    in_c: dim,
                    out_c: dim,
                    k: 1,
                    stride: 1,
                    dilation: 1,
                    pad: 0,
                    has_bias: true,
                },
            )?,
        })
    }
}

pub(super) struct DacEncBlock {
    pub(super) res: Vec<DacResidual>,
    pub(super) act: Buffer,
    pub(super) down: Conv1dF32,
}

impl DacEncBlock {
    pub(super) fn load(l: &Loader<'_>, prefix: &str, dim: usize, stride: usize) -> Result<Self> {
        let half = dim / 2;
        let res = [1usize, 3, 9]
            .into_iter()
            .enumerate()
            .map(|(i, d)| DacResidual::load(l, &format!("{prefix}.block.{i}"), half, d))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            res,
            act: upload(
                l.s,
                &l.floats(&format!("{prefix}.block.3.alpha"), &[1, half, 1])?,
            )?,
            down: Conv1dF32::load(
                l,
                &format!("{prefix}.block.4"),
                Conv1dSpec {
                    in_c: half,
                    out_c: dim,
                    k: 2 * stride,
                    stride,
                    dilation: 1,
                    pad: stride.div_ceil(2),
                    has_bias: true,
                },
            )?,
        })
    }
}

pub(super) struct AttnProjHost {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    norm3_w: Vec<f32>,
    norm3_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    mlp_norm_w: Vec<f32>,
    mlp_norm_b: Vec<f32>,
    qkv_w: Vec<f32>,
    q_bias: Vec<f32>,
    v_bias: Vec<f32>,
    attn_proj_w: Vec<f32>,
    attn_proj_b: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    mlp_w0: Vec<f32>,
    mlp_b0: Vec<f32>,
    mlp_w1: Vec<f32>,
    mlp_b1: Vec<f32>,
    mlp_w2: Vec<f32>,
    mlp_b2: Vec<f32>,
}

impl AttnProjHost {
    pub(super) fn load(l: &Loader<'_>) -> Result<Self> {
        Ok(Self {
            norm1_w: l.floats("pre_block.norm1.weight", &[2048])?,
            norm1_b: l.floats("pre_block.norm1.bias", &[2048])?,
            norm3_w: l.floats("pre_block.norm3.weight", &[2048])?,
            norm3_b: l.floats("pre_block.norm3.bias", &[2048])?,
            norm2_w: l.floats("pre_block.norm2.weight", &[32])?,
            norm2_b: l.floats("pre_block.norm2.bias", &[32])?,
            mlp_norm_w: l.floats("pre_block.mlp.norm.weight", &[32])?,
            mlp_norm_b: l.floats("pre_block.mlp.norm.bias", &[32])?,
            qkv_w: l.floats("pre_block.attn.qkv.weight", &[6144, 2048])?,
            q_bias: l.floats("pre_block.attn.q_bias", &[2048])?,
            v_bias: l.floats("pre_block.attn.v_bias", &[2048])?,
            attn_proj_w: l.floats("pre_block.attn.proj.weight", &[32, 32])?,
            attn_proj_b: l.floats("pre_block.attn.proj.bias", &[32])?,
            proj_w: l.floats("pre_block.proj.weight", &[32, 2048])?,
            proj_b: l.floats("pre_block.proj.bias", &[32])?,
            mlp_w0: l.floats("pre_block.mlp.w0.weight", &[64, 32])?,
            mlp_b0: l.floats("pre_block.mlp.w0.bias", &[64])?,
            mlp_w1: l.floats("pre_block.mlp.w1.weight", &[64, 32])?,
            mlp_b1: l.floats("pre_block.mlp.w1.bias", &[64])?,
            mlp_w2: l.floats("pre_block.mlp.w2.weight", &[32, 64])?,
            mlp_b2: l.floats("pre_block.mlp.w2.bias", &[32])?,
        })
    }

    pub(super) fn forward_mono(&self, x_ct: &[f32], t: usize) -> Vec<f32> {
        // x_ct: [2048, T] -> [32, T]
        let mut x = vec![0f32; t * 2048];
        for ti in 0..t {
            for c in 0..2048 {
                x[ti * 2048 + c] = x_ct[c * t + ti];
            }
        }
        let n1 = layernorm_cpu(&x, t, 2048, &self.norm1_w, &self.norm1_b);
        let n3 = layernorm_cpu(&x, t, 2048, &self.norm3_w, &self.norm3_b);

        // Residual linear projection: [T, 2048] -> [T, 32]
        let mut res = linear_cpu(&n3, t, 2048, 32, &self.proj_w, &self.proj_b);

        // Causal attention: 8 heads x 256 head_dim
        let mut qkv_b = vec![0f32; 6144];
        qkv_b[..2048].copy_from_slice(&self.q_bias);
        qkv_b[4096..6144].copy_from_slice(&self.v_bias);
        let qkv = linear_cpu(&n1, t, 2048, 6144, &self.qkv_w, &qkv_b);

        let heads = 8usize;
        let dh = 256usize;
        let scale = (dh as f32).powf(-0.5);
        let mut attn_mean = vec![0f32; t * dh];
        for h in 0..heads {
            for i in 0..t {
                let mut scores = vec![0f32; i + 1];
                let mut max_s = f32::NEG_INFINITY;
                for (j, slot) in scores.iter_mut().enumerate().take(i + 1) {
                    let mut dot = 0.0f32;
                    let qb = i * 6144 + h * dh;
                    let kb = j * 6144 + 2048 + h * dh;
                    for d in 0..dh {
                        dot += qkv[qb + d] * qkv[kb + d];
                    }
                    let sc = dot * scale;
                    *slot = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = 1.0 / (sum_e * heads as f32);
                for (j, &w) in scores.iter().enumerate() {
                    let vb = j * 6144 + 4096 + h * dh;
                    for d in 0..dh {
                        attn_mean[i * dh + d] += (w * inv) * qkv[vb + d];
                    }
                }
            }
        }
        // Adaptive avg pool 256 -> 32 (stride=8)
        let mut pooled = vec![0f32; t * 32];
        for i in 0..t {
            for c in 0..32 {
                let mut s = 0.0f32;
                for k in 0..8 {
                    s += attn_mean[i * dh + c * 8 + k];
                }
                pooled[i * 32 + c] = s * 0.125;
            }
        }
        let attn_out = linear_cpu(&pooled, t, 32, 32, &self.attn_proj_w, &self.attn_proj_b);
        for i in 0..(t * 32) {
            res[i] += attn_out[i];
        }
        let n2 = layernorm_cpu(&res, t, 32, &self.norm2_w, &self.norm2_b);
        let nm = layernorm_cpu(&n2, t, 32, &self.mlp_norm_w, &self.mlp_norm_b);
        let g0 = linear_cpu(&nm, t, 32, 64, &self.mlp_w0, &self.mlp_b0);
        let g1 = linear_cpu(&nm, t, 32, 64, &self.mlp_w1, &self.mlp_b1);
        let mut mid = vec![0f32; t * 64];
        for i in 0..(t * 64) {
            let v = g0[i];
            let gelu = 0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044715 * v * v * v)).tanh());
            mid[i] = gelu * g1[i];
        }
        let mlp_out = linear_cpu(&mid, t, 64, 32, &self.mlp_w2, &self.mlp_b2);
        let mut out_ct = vec![0f32; 32 * t];
        for ti in 0..t {
            for c in 0..32 {
                out_ct[c * t + ti] = res[ti * 32 + c] + mlp_out[ti * 32 + c];
            }
        }
        out_ct
    }
}

fn layernorm_cpu(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        let slice = &x[r * dim..(r + 1) * dim];
        let mean: f32 = slice.iter().sum::<f32>() / dim as f32;
        let var: f32 = slice.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = (var + 1e-5).sqrt().recip();
        for c in 0..dim {
            out[r * dim + c] = (slice[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

fn linear_cpu(x: &[f32], rows: usize, k: usize, n: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for o in 0..n {
            let wr = &w[o * k..(o + 1) * k];
            let mut sum = b[o];
            for i in 0..k {
                sum += xr[i] * wr[i];
            }
            out[r * n + o] = sum;
        }
    }
    out
}

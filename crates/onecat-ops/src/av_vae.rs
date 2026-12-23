// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Safe typed wrappers for 3D Video VAE & FP32 Audio VAE core GPU kernels.

use crate::{
    DeviceBuffer as Buffer, OnecatAudioConv1dDesc, OnecatAudioConvTranspose1dDesc,
    OnecatPad3dIm2colDesc, OnecatTemporalGnSiluDesc, Session,
};
use anyhow::{Result, ensure};
use onecat_sys::{check, ffi};
use std::ptr::{null, null_mut};

pub struct ScatterRows {
    pub num_rows: usize,
    pub dst_rows: usize,
    pub hidden_size: usize,
    pub accumulate: bool,
}

impl ScatterRows {
    pub fn run(
        &self,
        sess: &Session,
        src: &Buffer,
        dst_indices: &Buffer,
        dst: &Buffer,
    ) -> Result<()> {
        if self.num_rows == 0 {
            return Ok(());
        }
        ensure!(
            self.dst_rows > 0 && self.hidden_size > 0,
            "invalid scatter_rows shape"
        );
        ensure!(
            src.len() >= self.num_rows * self.hidden_size * 2
                && dst_indices.len() >= self.num_rows * 4
                && dst.len() >= self.dst_rows * self.hidden_size * 2,
            "short scatter_rows buffer"
        );
        check(unsafe {
            ffi::onecat_vision_scatter_rows_fp16(
                src.as_ptr(),
                dst_indices.as_ptr().cast(),
                dst.as_mut_ptr(),
                self.num_rows as i32,
                self.dst_rows as i32,
                self.hidden_size as i32,
                self.accumulate,
                sess.compute_stream(),
            )
        })?;
        Ok(())
    }
}

pub struct TemporalGnSilu {
    pub num_frames: usize,
    pub spatial_size: usize,
    pub channels: usize,
    pub num_groups: usize,
    pub eps: f32,
    pub apply_silu: bool,
}

impl TemporalGnSilu {
    pub fn run(
        &self,
        sess: &Session,
        input: &Buffer,
        gamma: Option<&Buffer>,
        beta: Option<&Buffer>,
        output: &Buffer,
    ) -> Result<()> {
        ensure!(
            self.num_frames > 0
                && self.spatial_size > 0
                && self.channels > 0
                && self.num_groups > 0
                && self.channels.is_multiple_of(self.num_groups)
                && self.eps > 0.0,
            "invalid temporal_gn_silu shape"
        );
        let bytes = self.num_frames * self.spatial_size * self.channels * 2;
        ensure!(
            input.len() >= bytes && output.len() >= bytes,
            "short temporal_gn_silu buffer"
        );
        let g_ptr = if let Some(g) = gamma {
            ensure!(g.len() >= self.channels * 2, "short gn gamma");
            g.as_ptr()
        } else {
            null()
        };
        let b_ptr = if let Some(b) = beta {
            ensure!(b.len() >= self.channels * 2, "short gn beta");
            b.as_ptr()
        } else {
            null()
        };
        let desc = OnecatTemporalGnSiluDesc {
            input: input.as_ptr(),
            gamma: g_ptr,
            beta: b_ptr,
            output: output.as_mut_ptr(),
            num_frames: self.num_frames as i32,
            spatial_size: self.spatial_size as i32,
            channels: self.channels as i32,
            num_groups: self.num_groups as i32,
            eps: self.eps,
            apply_silu: self.apply_silu,
        };
        check(unsafe { ffi::onecat_vision_temporal_gn_silu_fp16(&desc, sess.compute_stream()) })?;
        Ok(())
    }
}

pub struct Pad3dIm2col {
    pub in_t: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub channels: usize,
    pub kt: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_t: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_t_front: usize,
    pub pad_h_top: usize,
    pub pad_h_bottom: usize,
    pub pad_w_left: usize,
    pub pad_w_right: usize,
}

impl Pad3dIm2col {
    pub fn run(
        &self,
        sess: &Session,
        input: &Buffer,
        output: &Buffer,
        out_row_start: usize,
        out_row_count: usize,
    ) -> Result<()> {
        ensure!(
            input.len() >= self.in_t * self.in_h * self.in_w * self.channels * 2,
            "short pad3d input"
        );
        ensure!(
            output.len() >= out_row_count * self.kt * self.kh * self.kw * self.channels * 2,
            "short pad3d output"
        );
        let desc = OnecatPad3dIm2colDesc {
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            in_t: self.in_t as i32,
            in_h: self.in_h as i32,
            in_w: self.in_w as i32,
            channels: self.channels as i32,
            kt: self.kt as i32,
            kh: self.kh as i32,
            kw: self.kw as i32,
            stride_t: self.stride_t as i32,
            stride_h: self.stride_h as i32,
            stride_w: self.stride_w as i32,
            pad_t_front: self.pad_t_front as i32,
            pad_h_top: self.pad_h_top as i32,
            pad_h_bottom: self.pad_h_bottom as i32,
            pad_w_left: self.pad_w_left as i32,
            pad_w_right: self.pad_w_right as i32,
            out_row_start: out_row_start as i32,
            out_row_count: out_row_count as i32,
        };
        check(unsafe { ffi::onecat_vision_pad3d_im2col_fp16(&desc, sess.compute_stream()) })?;
        Ok(())
    }
}

pub struct AudioConv1d {
    pub batch: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub in_len: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub dilation: usize,
    pub pad_left: usize,
    pub pad_right: usize,
    pub groups: usize,
    pub replicate_pad: bool,
    pub residual_add: bool,
}

impl AudioConv1d {
    pub fn out_len(&self) -> usize {
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        (self.in_len + self.pad_left + self.pad_right - eff_k) / self.stride + 1
    }
    pub fn run(
        &self,
        sess: &Session,
        input: &Buffer,
        weight: &Buffer,
        bias: Option<&Buffer>,
        output: &Buffer,
        workspace: Option<&Buffer>,
    ) -> Result<()> {
        let out_len = self.out_len();
        ensure!(
            input.len() >= self.batch * self.in_channels * self.in_len * 4
                && output.len() >= self.batch * self.out_channels * out_len * 4,
            "short audio_conv1d buffer"
        );
        let desc = OnecatAudioConv1dDesc {
            input: input.as_ptr().cast(),
            weight: weight.as_ptr().cast(),
            bias: bias.map_or(null(), |b| b.as_ptr().cast()),
            output: output.as_mut_ptr().cast(),
            workspace: workspace.map_or(null_mut(), |w| w.as_mut_ptr().cast()),
            workspace_bytes: workspace.map_or(0, Buffer::len),
            batch: self.batch as i32,
            in_channels: self.in_channels as i32,
            out_channels: self.out_channels as i32,
            in_len: self.in_len as i32,
            kernel_size: self.kernel_size as i32,
            stride: self.stride as i32,
            dilation: self.dilation as i32,
            pad_left: self.pad_left as i32,
            pad_right: self.pad_right as i32,
            groups: self.groups as i32,
            replicate_pad: self.replicate_pad,
            residual_add: self.residual_add,
        };
        check(unsafe { ffi::onecat_audio_conv1d_f32(sess.raw(), &desc, sess.compute_stream()) })?;
        Ok(())
    }
}

pub struct AudioConvTranspose1d {
    pub batch: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub in_len: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub pad_left: usize,
    pub pad_right: usize,
    pub pre_replicate_pad: usize,
    pub groups: usize,
    pub output_scale: f32,
}

impl AudioConvTranspose1d {
    pub fn out_len(&self) -> usize {
        let eff_in = self.in_len + 2 * self.pre_replicate_pad;
        (eff_in - 1) * self.stride + self.kernel_size - self.pad_left - self.pad_right
    }
    pub fn run(
        &self,
        sess: &Session,
        input: &Buffer,
        weight: &Buffer,
        bias: Option<&Buffer>,
        output: &Buffer,
        workspace: Option<&Buffer>,
    ) -> Result<()> {
        let out_len = self.out_len();
        ensure!(
            input.len() >= self.batch * self.in_channels * self.in_len * 4
                && output.len() >= self.batch * self.out_channels * out_len * 4,
            "short audio_conv_transpose1d buffer"
        );
        let desc = OnecatAudioConvTranspose1dDesc {
            input: input.as_ptr().cast(),
            weight: weight.as_ptr().cast(),
            bias: bias.map_or(null(), |b| b.as_ptr().cast()),
            output: output.as_mut_ptr().cast(),
            workspace: workspace.map_or(null_mut(), |w| w.as_mut_ptr().cast()),
            workspace_bytes: workspace.map_or(0, Buffer::len),
            batch: self.batch as i32,
            in_channels: self.in_channels as i32,
            out_channels: self.out_channels as i32,
            in_len: self.in_len as i32,
            kernel_size: self.kernel_size as i32,
            stride: self.stride as i32,
            pad_left: self.pad_left as i32,
            pad_right: self.pad_right as i32,
            pre_replicate_pad: self.pre_replicate_pad as i32,
            groups: self.groups as i32,
            output_scale: self.output_scale,
        };
        check(unsafe {
            ffi::onecat_audio_conv_transpose1d_f32(sess.raw(), &desc, sess.compute_stream())
        })?;
        Ok(())
    }
}

pub struct AudioSnake {
    pub batch: usize,
    pub channels: usize,
    pub length: usize,
    pub log_scale: bool,
}

impl AudioSnake {
    pub fn run(
        &self,
        sess: &Session,
        input: &Buffer,
        alpha: &Buffer,
        beta: Option<&Buffer>,
        output: &Buffer,
    ) -> Result<()> {
        let bytes = self.batch * self.channels * self.length * 4;
        ensure!(
            input.len() >= bytes && output.len() >= bytes && alpha.len() >= self.channels * 4,
            "short audio_snake buffer"
        );
        check(unsafe {
            ffi::onecat_audio_snake_f32(
                input.as_ptr().cast(),
                alpha.as_ptr().cast(),
                beta.map_or(null(), |b| b.as_ptr().cast()),
                output.as_mut_ptr().cast(),
                self.batch as i32,
                self.channels as i32,
                self.length as i32,
                self.log_scale,
                sess.compute_stream(),
            )
        })?;
        Ok(())
    }
}

/// GPU-native FP32 elementwise `y[i] = a * y[i] + b * x[i]` (`x` optional when `b == 0`).
pub fn audio_axpby_f32(
    sess: &Session,
    y: &Buffer,
    x: Option<&Buffer>,
    numel: usize,
    a: f32,
    b: f32,
) -> Result<()> {
    let bytes = numel * 4;
    ensure!(y.len() >= bytes, "short audio_axpby y buffer");
    if let Some(xb) = x {
        ensure!(xb.len() >= bytes, "short audio_axpby x buffer");
    } else {
        ensure!(b == 0.0, "audio_axpby requires x when b != 0");
    }
    check(unsafe {
        ffi::onecat_audio_axpby_f32(
            y.as_mut_ptr().cast(),
            x.map_or(null(), |xb| xb.as_ptr().cast()),
            numel as i64,
            a,
            b,
            sess.compute_stream(),
        )
    })?;
    Ok(())
}

/// Trailing-query bidirectional SDPA for interleaved QKV `[seq, heads * 3 * dim]` FP16.
pub struct TailQuerySdpa {
    pub seq: usize,
    pub tail_queries: usize,
    pub heads: usize,
    pub dim: usize,
    pub pairs: usize,
    pub eps: f32,
}

impl TailQuerySdpa {
    pub fn run(
        &self,
        sess: &Session,
        qkv: &Buffer,
        qkv_off_bytes: usize,
        rope: Option<&Buffer>,
        out_tail: &Buffer,
        out_off_bytes: usize,
    ) -> Result<()> {
        let qkv_bytes = self.seq * self.heads * 3 * self.dim * 2;
        let out_bytes = self.tail_queries * self.heads * self.dim * 2;
        ensure!(
            qkv_off_bytes + qkv_bytes <= qkv.len() && out_off_bytes + out_bytes <= out_tail.len(),
            "short tail_query_sdpa buffer"
        );
        let rope_ptr = if let Some(r) = rope {
            ensure!(r.len() >= self.seq * self.pairs * 2 * 4, "short tail rope");
            r.as_ptr().cast()
        } else {
            ensure!(self.pairs == 0, "missing rope for tail_query_sdpa");
            null()
        };
        check(unsafe {
            ffi::onecat_vision_tail_query_sdpa_fp16(
                qkv.as_ptr().cast::<u8>().wrapping_add(qkv_off_bytes).cast(),
                rope_ptr,
                out_tail
                    .as_mut_ptr()
                    .cast::<u8>()
                    .wrapping_add(out_off_bytes)
                    .cast(),
                self.seq as i32,
                self.tail_queries as i32,
                self.heads as i32,
                self.dim as i32,
                self.pairs as i32,
                self.eps,
                sess.compute_stream(),
            )
        })?;
        Ok(())
    }
}

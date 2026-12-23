// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! MiniMax-H3 Audio VAE (full FP32 on GPU):
//! - BigVGAN 32 kHz Stereo Decoder (`minimax_h3_audio_vae_fp32.safetensors`)
//! - DAC Waveform Encoder + Causal Attention Projection (`pre_block`)

use super::audio_vae_enc::{AttnProjHost, DacEncBlock};
use super::layout::{AUDIO_HOP_LENGTH, AUDIO_LATENT_CHANNELS};
use super::weights::{Loader, read, upload};
use anyhow::{Result, ensure};
use onecat_ops::av_vae::{AudioConv1d, AudioConvTranspose1d, AudioSnake};
use onecat_ops::{DeviceBuffer as Buffer, Session};
use onecat_weights::RawSafetensorsStore as Store;

pub(super) struct Conv1dF32 {
    weight: Buffer,
    bias: Option<Buffer>,
    pub(super) in_c: usize,
    pub(super) out_c: usize,
    pub(super) k: usize,
    pub(super) stride: usize,
    pub(super) dilation: usize,
    pub(super) pad: usize,
}

pub(super) struct Conv1dSpec {
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
    pub stride: usize,
    pub dilation: usize,
    pub pad: usize,
    pub has_bias: bool,
}

impl Conv1dF32 {
    pub(super) fn load(l: &Loader<'_>, prefix: &str, spec: Conv1dSpec) -> Result<Self> {
        let w = l.floats(
            &format!("{prefix}.weight"),
            &[spec.out_c, spec.in_c, spec.k],
        )?;
        let bias = if spec.has_bias {
            Some(upload(
                l.s,
                &l.floats(&format!("{prefix}.bias"), &[spec.out_c])?,
            )?)
        } else {
            None
        };
        Ok(Self {
            weight: upload(l.s, &w)?,
            bias,
            in_c: spec.in_c,
            out_c: spec.out_c,
            k: spec.k,
            stride: spec.stride,
            dilation: spec.dilation,
            pad: spec.pad,
        })
    }

    pub(super) fn run(
        &self,
        s: &Session,
        input: &Buffer,
        batch_len: (usize, usize),
        output: &Buffer,
        ws: &Buffer,
        residual_add: bool,
    ) -> Result<usize> {
        let (batch, in_len) = batch_len;
        let op = AudioConv1d {
            batch,
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_len,
            kernel_size: self.k,
            stride: self.stride,
            dilation: self.dilation,
            pad_left: self.pad,
            pad_right: self.pad,
            groups: 1,
            replicate_pad: false,
            residual_add,
        };
        let out_len = op.out_len();
        op.run(s, input, &self.weight, self.bias.as_ref(), output, Some(ws))?;
        Ok(out_len)
    }
}

struct ConvTranspose1dF32 {
    weight: Buffer,
    bias: Buffer,
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

impl ConvTranspose1dF32 {
    fn load(
        l: &Loader<'_>,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
    ) -> Result<Self> {
        let w = l.floats(&format!("{prefix}.weight"), &[in_c, out_c, k])?;
        let b = l.floats(&format!("{prefix}.bias"), &[out_c])?;
        Ok(Self {
            weight: upload(l.s, &w)?,
            bias: upload(l.s, &b)?,
            in_c,
            out_c,
            k,
            stride,
            pad: (k - stride) / 2,
        })
    }

    fn run(
        &self,
        s: &Session,
        input: &Buffer,
        batch: usize,
        in_len: usize,
        output: &Buffer,
        ws: &Buffer,
    ) -> Result<usize> {
        let op = AudioConvTranspose1d {
            batch,
            in_channels: self.in_c,
            out_channels: self.out_c,
            in_len,
            kernel_size: self.k,
            stride: self.stride,
            pad_left: self.pad,
            pad_right: self.pad,
            pre_replicate_pad: 0,
            groups: 1,
            output_scale: 1.0,
        };
        let out_len = op.out_len();
        op.run(s, input, &self.weight, Some(&self.bias), output, Some(ws))?;
        Ok(out_len)
    }
}

/// Anti-aliased SnakeBeta activation (`UpSample1d x2 -> SnakeBeta -> DownSample1d x2`).
struct Activation1d {
    alpha: Buffer,
    beta: Buffer,
    up_filter: Buffer,
    down_filter: Buffer,
    channels: usize,
}

impl Activation1d {
    fn load(l: &Loader<'_>, prefix: &str, channels: usize) -> Result<Self> {
        let alpha = l.floats(&format!("{prefix}.act.alpha"), &[channels])?;
        let beta = l.floats(&format!("{prefix}.act.beta"), &[channels])?;
        let uf = l.floats(&format!("{prefix}.upsample.filter"), &[1, 1, 12])?;
        let df = l.floats(&format!("{prefix}.downsample.lowpass.filter"), &[1, 1, 12])?;
        let mut uf_rep = Vec::with_capacity(channels * 12);
        let mut df_rep = Vec::with_capacity(channels * 12);
        for _ in 0..channels {
            uf_rep.extend_from_slice(&uf);
            df_rep.extend_from_slice(&df);
        }
        Ok(Self {
            alpha: upload(l.s, &alpha)?,
            beta: upload(l.s, &beta)?,
            up_filter: upload(l.s, &uf_rep)?,
            down_filter: upload(l.s, &df_rep)?,
            channels,
        })
    }

    fn run(
        &self,
        s: &Session,
        input: &Buffer,
        batch: usize,
        len: usize,
        out: &Buffer,
        up_tmp: &Buffer,
    ) -> Result<()> {
        // UpSample1d(ratio=2, k=12): pre_rep=5, pad_left=15, pad_right=15, scale=2.0 -> len * 2
        let up = AudioConvTranspose1d {
            batch,
            in_channels: self.channels,
            out_channels: self.channels,
            in_len: len,
            kernel_size: 12,
            stride: 2,
            pad_left: 15,
            pad_right: 15,
            pre_replicate_pad: 5,
            groups: self.channels,
            output_scale: 2.0,
        };
        let up_len = up.out_len();
        up.run(s, input, &self.up_filter, None, up_tmp, None)?;

        AudioSnake {
            batch,
            channels: self.channels,
            length: up_len,
            log_scale: true,
        }
        .run(s, up_tmp, &self.alpha, Some(&self.beta), up_tmp)?;

        // DownSample1d(ratio=2, k=12): pad_left=5, pad_right=6, replicate_pad=true, stride=2
        let down = AudioConv1d {
            batch,
            in_channels: self.channels,
            out_channels: self.channels,
            in_len: up_len,
            kernel_size: 12,
            stride: 2,
            dilation: 1,
            pad_left: 5,
            pad_right: 6,
            groups: self.channels,
            replicate_pad: true,
            residual_add: false,
        };
        down.run(s, up_tmp, &self.down_filter, None, out, None)?;
        Ok(())
    }
}

struct AmpBlock1 {
    convs1: Vec<Conv1dF32>,
    convs2: Vec<Conv1dF32>,
    acts: Vec<Activation1d>,
}

impl AmpBlock1 {
    fn load(l: &Loader<'_>, prefix: &str, ch: usize, k: usize) -> Result<Self> {
        let dils = [1usize, 3, 5];
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);
        for (i, &d) in dils.iter().enumerate() {
            let p1 = (k * d - d) / 2;
            let p2 = (k - 1) / 2;
            convs1.push(Conv1dF32::load(
                l,
                &format!("{prefix}.convs1.{i}"),
                Conv1dSpec {
                    in_c: ch,
                    out_c: ch,
                    k,
                    stride: 1,
                    dilation: d,
                    pad: p1,
                    has_bias: true,
                },
            )?);
            convs2.push(Conv1dF32::load(
                l,
                &format!("{prefix}.convs2.{i}"),
                Conv1dSpec {
                    in_c: ch,
                    out_c: ch,
                    k,
                    stride: 1,
                    dilation: 1,
                    pad: p2,
                    has_bias: true,
                },
            )?);
        }
        let acts = (0..6)
            .map(|i| Activation1d::load(l, &format!("{prefix}.activations.{i}"), ch))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            convs1,
            convs2,
            acts,
        })
    }
}

struct AmpScratch<'a> {
    buf_a: &'a Buffer,
    buf_b: &'a Buffer,
    up_tmp: &'a Buffer,
    ws: &'a Buffer,
}

impl AmpBlock1 {
    fn run(
        &self,
        s: &Session,
        x: &Buffer,
        batch_len: (usize, usize),
        acc_out: &Buffer,
        sc: &AmpScratch<'_>,
        accumulate: bool,
    ) -> Result<()> {
        let (batch, len) = batch_len;
        let bytes = batch * self.convs1[0].in_c * len * 4;
        let cur = s.alloc_buffer(bytes)?;
        onecat_ops::mem::memcpy_d2d_async(
            onecat_ops::DeviceMutPtr::from_buf(&cur),
            onecat_ops::DevicePtr::from_buf(x),
            bytes,
            s.compute_stream(),
        )?;
        for i in 0..3 {
            self.acts[i * 2].run(s, &cur, batch, len, sc.buf_a, sc.up_tmp)?;
            self.convs1[i].run(s, sc.buf_a, (batch, len), sc.buf_b, sc.ws, false)?;
            self.acts[i * 2 + 1].run(s, sc.buf_b, batch, len, sc.buf_a, sc.up_tmp)?;
            self.convs2[i].run(s, sc.buf_a, (batch, len), &cur, sc.ws, true)?;
        }
        if accumulate {
            add_f32_inplace(s, acc_out, &cur, batch * self.convs1[0].in_c * len)?;
        } else {
            onecat_ops::mem::memcpy_d2d_async(
                onecat_ops::DeviceMutPtr::from_buf(acc_out),
                onecat_ops::DevicePtr::from_buf(&cur),
                bytes,
                s.compute_stream(),
            )?;
        }
        Ok(())
    }
}

fn add_f32_inplace(s: &Session, dst: &Buffer, src: &Buffer, n: usize) -> Result<()> {
    onecat_ops::av_vae::audio_axpby_f32(s, dst, Some(src), n, 1.0, 1.0)
}

fn scale_f32_inplace(s: &Session, buf: &Buffer, n: usize, scale: f32) -> Result<()> {
    onecat_ops::av_vae::audio_axpby_f32(s, buf, None, n, scale, 0.0)
}

pub struct AudioVae {
    latents_mean: [f32; AUDIO_LATENT_CHANNELS],
    latents_std: [f32; AUDIO_LATENT_CHANNELS],
    // Decoder (BigVGAN)
    dec_in_proj: Conv1dF32,
    conv_pre: Conv1dF32,
    ups: Vec<ConvTranspose1dF32>,
    resblocks: Vec<AmpBlock1>,
    act_post: Activation1d,
    conv_post: Conv1dF32,
    // Encoder (DAC + AttnProjection)
    enc_conv_in: Conv1dF32,
    enc_blocks: Vec<DacEncBlock>,
    enc_act_out: Buffer,
    enc_conv_out: Conv1dF32,
    pre_block: AttnProjHost,
    mean_proj: Conv1dF32,
}

impl AudioVae {
    pub fn load(s: &Session, file: &Store) -> Result<Self> {
        s.bind_thread()?;
        let l = Loader {
            s,
            file,
            lora: None,
            compact: false,
        };
        let mean_v = l.floats("latents_mean", &[AUDIO_LATENT_CHANNELS])?;
        let std_v = l.floats("latents_std", &[AUDIO_LATENT_CHANNELS])?;
        let latents_mean: [f32; 32] = mean_v
            .try_into()
            .map_err(|_| anyhow::anyhow!("bad audio latents_mean"))?;
        let latents_std: [f32; 32] = std_v
            .try_into()
            .map_err(|_| anyhow::anyhow!("bad audio latents_std"))?;

        let dec_in_proj = Conv1dF32::load(
            &l,
            "dec_in_proj",
            Conv1dSpec {
                in_c: 32,
                out_c: 2048,
                k: 1,
                stride: 1,
                dilation: 1,
                pad: 0,
                has_bias: true,
            },
        )?;
        let conv_pre = Conv1dF32::load(
            &l,
            "decoder.conv_pre",
            Conv1dSpec {
                in_c: 2048,
                out_c: 1024,
                k: 7,
                stride: 1,
                dilation: 1,
                pad: 3,
                has_bias: true,
            },
        )?;
        let rates = [5usize, 5, 2, 2, 2, 2, 2];
        let ks = [9usize, 9, 4, 4, 4, 4, 4];
        let res_ks = [3usize, 7, 11];
        let mut ups = Vec::with_capacity(rates.len());
        let mut resblocks = Vec::with_capacity(rates.len() * res_ks.len());
        for (i, (&u, &k)) in rates.iter().zip(&ks).enumerate() {
            let in_c = 1024 >> i;
            let out_c = 1024 >> (i + 1);
            ups.push(ConvTranspose1dF32::load(
                &l,
                &format!("decoder.ups.{i}.0"),
                in_c,
                out_c,
                k,
                u,
            )?);
            for (j, &rk) in res_ks.iter().enumerate() {
                resblocks.push(AmpBlock1::load(
                    &l,
                    &format!("decoder.resblocks.{}", i * 3 + j),
                    out_c,
                    rk,
                )?);
            }
        }
        let act_post = Activation1d::load(&l, "decoder.activation_post", 8)?;
        let conv_post = Conv1dF32::load(
            &l,
            "decoder.conv_post",
            Conv1dSpec {
                in_c: 8,
                out_c: 1,
                k: 7,
                stride: 1,
                dilation: 1,
                pad: 3,
                has_bias: false,
            },
        )?;

        // DAC Encoder
        let enc_conv_in = Conv1dF32::load(
            &l,
            "encoder.block.0",
            Conv1dSpec {
                in_c: 1,
                out_c: 64,
                k: 7,
                stride: 1,
                dilation: 1,
                pad: 3,
                has_bias: true,
            },
        )?;
        let enc_strides = [2usize, 4, 4, 5, 5];
        let mut enc_blocks = Vec::with_capacity(5);
        let mut d = 64usize;
        for (i, &st) in enc_strides.iter().enumerate() {
            d *= 2;
            enc_blocks.push(DacEncBlock::load(
                &l,
                &format!("encoder.block.{}", i + 1),
                d,
                st,
            )?);
        }
        let enc_act_out = upload(s, &l.floats("encoder.block.6.alpha", &[1, d, 1])?)?;
        let enc_conv_out = Conv1dF32::load(
            &l,
            "encoder.block.7",
            Conv1dSpec {
                in_c: d,
                out_c: 2048,
                k: 3,
                stride: 1,
                dilation: 1,
                pad: 1,
                has_bias: true,
            },
        )?;
        let pre_block = AttnProjHost::load(&l)?;
        let mean_proj = Conv1dF32::load(
            &l,
            "mean_proj",
            Conv1dSpec {
                in_c: 32,
                out_c: 32,
                k: 1,
                stride: 1,
                dilation: 1,
                pad: 0,
                has_bias: true,
            },
        )?;

        Ok(Self {
            latents_mean,
            latents_std,
            dec_in_proj,
            conv_pre,
            ups,
            resblocks,
            act_post,
            conv_post,
            enc_conv_in,
            enc_blocks,
            enc_act_out,
            enc_conv_out,
            pre_block,
            mean_proj,
        })
    }

    /// Decodes normalized latents `[32, 2, T]` -> stereo waveform `[2, T * 800]` f32 in `[-1, 1]`.
    pub fn decode(&self, s: &Session, latents: &[f32], t: usize) -> Result<Vec<f32>> {
        s.bind_thread()?;
        ensure!(latents.len() == 32 * 2 * t, "invalid audio latent length");
        // Denormalize and pack as batch=2 `[2, 32, T]`
        let mut z = vec![0f32; 2 * 32 * t];
        for ch in 0..2 {
            for c in 0..32 {
                let std = self.latents_std[c];
                let mean = self.latents_mean[c];
                for ti in 0..t {
                    z[(ch * 32 + c) * t + ti] = latents[(c * 2 + ch) * t + ti] * std + mean;
                }
            }
        }
        let ws = s.alloc_buffer(64 * 1024 * 1024)?;
        let z_gpu = upload(s, &z)?;
        let x2048 = s.alloc_buffer(2 * 2048 * t * 4)?;
        self.dec_in_proj
            .run(s, &z_gpu, (2, t), &x2048, &ws, false)?;
        let mut x = s.alloc_buffer(2 * 1024 * t * 4)?;
        let mut len = self.conv_pre.run(s, &x2048, (2, t), &x, &ws, false)?;

        for (i, up) in self.ups.iter().enumerate() {
            let out_c = up.out_c;
            let next_len = len * up.stride;
            let up_out = s.alloc_buffer(2 * out_c * next_len * 4)?;
            len = up.run(s, &x, 2, len, &up_out, &ws)?;
            let acc = s.alloc_buffer(2 * out_c * len * 4)?;
            let buf_a = s.alloc_buffer(2 * out_c * len * 4)?;
            let buf_b = s.alloc_buffer(2 * out_c * len * 4)?;
            let up_tmp = s.alloc_buffer(2 * out_c * len * 2 * 4)?;
            let sc = AmpScratch {
                buf_a: &buf_a,
                buf_b: &buf_b,
                up_tmp: &up_tmp,
                ws: &ws,
            };
            for j in 0..3 {
                self.resblocks[i * 3 + j].run(s, &up_out, (2, len), &acc, &sc, j > 0)?;
            }
            scale_f32_inplace(s, &acc, 2 * out_c * len, 1.0 / 3.0)?;
            x = acc;
        }
        let act_out = s.alloc_buffer(2 * 8 * len * 4)?;
        let up_tmp = s.alloc_buffer(2 * 8 * len * 2 * 4)?;
        self.act_post.run(s, &x, 2, len, &act_out, &up_tmp)?;
        let wav_gpu = s.alloc_buffer(2 * len * 4)?;
        let out_len = self
            .conv_post
            .run(s, &act_out, (2, len), &wav_gpu, &ws, false)?;
        let mut wav = read::<f32>(s, &wav_gpu, 2 * out_len)?;
        for v in &mut wav {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok(wav)
    }

    /// Encodes stereo 32 kHz waveform `[2, L]` f32 -> normalized latents `[32, 2, T]`.
    pub fn encode(
        &self,
        s: &Session,
        stereo_wav: &[f32],
        samples_per_ch: usize,
    ) -> Result<(Vec<f32>, usize)> {
        s.bind_thread()?;
        ensure!(stereo_wav.len() == 2 * samples_per_ch, "invalid stereo wav");
        let t = samples_per_ch.div_ceil(AUDIO_HOP_LENGTH);
        let pad_len = t * AUDIO_HOP_LENGTH;
        let mut padded = vec![0f32; 2 * pad_len];
        for ch in 0..2 {
            padded[ch * pad_len..ch * pad_len + samples_per_ch]
                .copy_from_slice(&stereo_wav[ch * samples_per_ch..(ch + 1) * samples_per_ch]);
        }
        let ws = s.alloc_buffer(64 * 1024 * 1024)?;
        let x_in = upload(s, &padded)?;
        let mut x = s.alloc_buffer(2 * 64 * pad_len * 4)?;
        let mut len = self
            .enc_conv_in
            .run(s, &x_in, (2, pad_len), &x, &ws, false)?;

        for blk in &self.enc_blocks {
            let half = blk.down.in_c;
            for r in &blk.res {
                let b1 = s.alloc_buffer(2 * half * len * 4)?;
                let b2 = s.alloc_buffer(2 * half * len * 4)?;
                AudioSnake {
                    batch: 2,
                    channels: half,
                    length: len,
                    log_scale: false,
                }
                .run(s, &x, &r.a1, None, &b1)?;
                r.c1.run(s, &b1, (2, len), &b2, &ws, false)?;
                AudioSnake {
                    batch: 2,
                    channels: half,
                    length: len,
                    log_scale: false,
                }
                .run(s, &b2, &r.a2, None, &b1)?;
                r.c2.run(s, &b1, (2, len), &x, &ws, true)?;
            }
            let act_buf = s.alloc_buffer(2 * half * len * 4)?;
            AudioSnake {
                batch: 2,
                channels: half,
                length: len,
                log_scale: false,
            }
            .run(s, &x, &blk.act, None, &act_buf)?;
            let next_len = AudioConv1d {
                batch: 2,
                in_channels: blk.down.in_c,
                out_channels: blk.down.out_c,
                in_len: len,
                kernel_size: blk.down.k,
                stride: blk.down.stride,
                dilation: 1,
                pad_left: blk.down.pad,
                pad_right: blk.down.pad,
                groups: 1,
                replicate_pad: false,
                residual_add: false,
            }
            .out_len();
            let next_x = s.alloc_buffer(2 * blk.down.out_c * next_len * 4)?;
            len = blk.down.run(s, &act_buf, (2, len), &next_x, &ws, false)?;
            x = next_x;
        }
        let act_end = s.alloc_buffer(2 * self.enc_conv_out.in_c * len * 4)?;
        AudioSnake {
            batch: 2,
            channels: self.enc_conv_out.in_c,
            length: len,
            log_scale: false,
        }
        .run(s, &x, &self.enc_act_out, None, &act_end)?;
        let enc_out = s.alloc_buffer(2 * 2048 * len * 4)?;
        len = self
            .enc_conv_out
            .run(s, &act_end, (2, len), &enc_out, &ws, false)?;
        let enc_host = read::<f32>(s, &enc_out, 2 * 2048 * len)?;

        // Run AttnProjection on CPU per stereo channel (tiny: T <= 603, < 20ms)
        let mut pre_host = vec![0f32; 2 * 32 * len];
        for ch in 0..2 {
            let p = self
                .pre_block
                .forward_mono(&enc_host[ch * 2048 * len..(ch + 1) * 2048 * len], len);
            pre_host[ch * 32 * len..(ch + 1) * 32 * len].copy_from_slice(&p);
        }
        let pre_gpu = upload(s, &pre_host)?;
        let mean_gpu = s.alloc_buffer(2 * 32 * len * 4)?;
        self.mean_proj
            .run(s, &pre_gpu, (2, len), &mean_gpu, &ws, false)?;
        let mean_host = read::<f32>(s, &mean_gpu, 2 * 32 * len)?;

        // Normalize and pack [32, 2, len]
        let mut out = vec![0f32; 32 * 2 * len];
        for ch in 0..2 {
            for c in 0..32 {
                let m = self.latents_mean[c];
                let inv = 1.0 / self.latents_std[c];
                for ti in 0..len {
                    out[(c * 2 + ch) * len + ti] = (mean_host[(ch * 32 + c) * len + ti] - m) * inv;
                }
            }
        }
        Ok((out, len))
    }
}

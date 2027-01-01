// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — Pure-Rust SM70 GPU AudioTower (Whisper-large-v3-turbo Encoder/Decoder + Ultravox Projector) (0 unsafe).

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatRmsNormDesc, OnecatStream,
    OnecatVisionLayerNormDesc, OnecatVisionSdpaDesc, Session,
};
use tracing::info;

use crate::audio::AudioFeatures;
use crate::audio_tower_load::{
    AudioTowerConfig, AudioTowerWeights, f32_to_f16_bits, load_audio_tower_weights,
};
use crate::whisper_decoder::{WhisperDecoder, WhisperTranscription};
use crate::whisper_decoder_load::try_load_whisper_decoder_weights;

struct AudioWorkspace {
    d_im2col1: DeviceBuffer,
    d_h1: DeviceBuffer,
    d_im2col2: DeviceBuffer,
    d_hidden: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    d_ffn: DeviceBuffer,
    d_cu_seqlens: DeviceBuffer,
    d_proj_ln_pre: DeviceBuffer,
    d_proj_l1: DeviceBuffer,
    d_proj_swiglu: DeviceBuffer,
    d_proj_ln_mid: DeviceBuffer,
    d_proj_out: DeviceBuffer,
}

impl AudioWorkspace {
    fn alloc(sess: &Session, cfg: &AudioTowerConfig) -> Result<Self> {
        let max_t_mel = cfg.max_source_positions * 2;
        let max_t_enc = cfg.max_source_positions;
        let max_t_pad = max_t_enc.div_ceil(cfg.stack_factor) * cfg.stack_factor;
        let max_t_tok = max_t_pad / cfg.stack_factor;
        let d = cfg.d_model;
        let stacked = d * cfg.stack_factor;
        let mid = cfg.projector_hidden / 2;
        Ok(Self {
            d_im2col1: sess.alloc_buffer(max_t_mel * cfg.num_mel_bins * 3 * 2)?,
            d_h1: sess.alloc_buffer(max_t_mel * d * 2)?,
            d_im2col2: sess.alloc_buffer(max_t_enc * d * 3 * 2)?,
            d_hidden: sess.alloc_buffer(max_t_pad * d * 2)?,
            d_norm: sess.alloc_buffer(max_t_pad * d * 2)?,
            d_q: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_k: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_v: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_attn_out: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_ffn: sess.alloc_buffer(max_t_enc * cfg.ffn_dim * 2)?,
            d_cu_seqlens: sess.alloc_buffer(2 * std::mem::size_of::<i32>())?,
            d_proj_ln_pre: sess.alloc_buffer(max_t_tok * stacked * 2)?,
            d_proj_l1: sess.alloc_buffer(max_t_tok * cfg.projector_hidden * 2)?,
            d_proj_swiglu: sess.alloc_buffer(max_t_tok * mid * 2)?,
            d_proj_ln_mid: sess.alloc_buffer(max_t_tok * mid * 2)?,
            d_proj_out: sess.alloc_buffer(max_t_tok * cfg.text_hidden * 2)?,
        })
    }
}

/// Minimum Whisper encoder mel-frame window (3.00s @ 100 fps) for Ultravox embedding mode.
pub const MIN_WHISPER_MEL_FRAMES: usize = 300;

/// Pure-SM70 GPU Audio Tower running Whisper-large-v3-turbo Encoder + optional 4-layer Whisper
/// Decoder + Ultravox SwiGLU Projector on a dedicated CUDA session.
pub struct AudioTower {
    sess: Session,
    weights: AudioTowerWeights,
    ws: AudioWorkspace,
    decoder: Option<WhisperDecoder>,
}

impl AudioTower {
    pub fn load(device_id: i32, whisper_dir: &Path, projector_dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let sess = Session::new(device_id)?;
        let stream = sess.compute_stream();
        let mut weights = load_audio_tower_weights(&sess, whisper_dir, projector_dir, stream)?;
        let ws = AudioWorkspace::alloc(&sess, &weights.config)?;
        let decoder = match try_load_whisper_decoder_weights(&sess, whisper_dir, stream)? {
            Some(dw) => {
                ops_mem::stream_sync(stream)?;
                Some(WhisperDecoder::new(&sess, dw)?)
            }
            None => None,
        };
        weights.config.has_whisper_decoder = decoder.is_some();
        info!(
            device_id,
            layers = weights.config.num_layers,
            d_model = weights.config.d_model,
            stack_factor = weights.config.stack_factor,
            text_hidden = weights.config.text_hidden,
            has_whisper_decoder = weights.config.has_whisper_decoder,
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "loaded SM70 GPU AudioTower (Whisper-v3-turbo + Ultravox SwiGLU Projector)"
        );
        Ok(Self {
            sess,
            weights,
            ws,
            decoder,
        })
    }

    pub fn config(&self) -> AudioTowerConfig {
        self.weights.config
    }

    pub fn has_decoder(&self) -> bool {
        self.decoder.is_some()
    }

    /// Runs the 32-layer Whisper Encoder on `feat` into `self.ws.d_norm` (`[t_enc, d_model]` FP16)
    /// and returns `t_enc`.
    fn run_whisper_encoder(
        &mut self,
        feat: &AudioFeatures,
        t_mel: usize,
        lead_pad: usize,
    ) -> Result<usize> {
        let cfg = self.weights.config;
        if feat.num_mel_bins != cfg.num_mel_bins {
            bail!(
                "AudioTower expects {} mel bins, got {}",
                cfg.num_mel_bins,
                feat.num_mel_bins
            );
        }
        if feat.num_frames == 0 {
            bail!("cannot encode empty audio spectrogram");
        }
        let max_t_mel = cfg.max_source_positions * 2;
        let raw_t_mel = feat.num_frames.min(max_t_mel);
        let t_mel = t_mel.min(max_t_mel);
        let t_enc = t_mel.div_ceil(2).min(cfg.max_source_positions);
        let d = cfg.d_model;
        let stream = self.sess.compute_stream();
        let max_mel = feat
            .log_mel
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let silence_mel = if max_mel.is_finite() {
            max_mel - 2.0
        } else {
            -1.0
        };
        let silence_f16 = f32_to_f16_bits(silence_mel);

        // 1. Conv1d #1 (in=128 -> out=1280, k=3, stride=1, pad=1) + erf GELU
        let im2col1 = build_conv1_im2col(
            &feat.log_mel,
            feat.num_frames,
            cfg.num_mel_bins,
            raw_t_mel,
            lead_pad,
            t_mel,
            silence_f16,
        );
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&self.ws.d_im2col1),
            &im2col1,
            stream,
        )?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_im2col1),
            DevicePtr::from_buf(&self.weights.conv1_w),
            Some(DevicePtr::from_buf(&self.weights.conv1_b)),
            DeviceMutPtr::from_buf(&self.ws.d_h1),
            t_mel as i32,
            d as i32,
            (cfg.num_mel_bins * 3) as i32,
            0.0,
            stream,
        )?;
        ops_vision::mgv_gelu_erf_fp16(
            DevicePtr::from_buf(&self.ws.d_h1),
            DeviceMutPtr::from_buf(&self.ws.d_h1),
            (t_mel * d) as i64,
            stream,
        )?;

        // 2. Conv1d #2 (in=1280 -> out=1280, k=3, stride=2, pad=1) + erf GELU directly on GPU
        ops_vision::conv1d_im2col_s2_fp16(
            DevicePtr::from_buf(&self.ws.d_h1),
            DeviceMutPtr::from_buf(&self.ws.d_im2col2),
            t_mel as i32,
            t_enc as i32,
            d as i32,
            stream,
        )?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_im2col2),
            DevicePtr::from_buf(&self.weights.conv2_w),
            Some(DevicePtr::from_buf(&self.weights.conv2_b)),
            DeviceMutPtr::from_buf(&self.ws.d_hidden),
            t_enc as i32,
            d as i32,
            (d * 3) as i32,
            0.0,
            stream,
        )?;
        ops_vision::mgv_gelu_erf_fp16(
            DevicePtr::from_buf(&self.ws.d_hidden),
            DeviceMutPtr::from_buf(&self.ws.d_hidden),
            (t_enc * d) as i64,
            stream,
        )?;

        // 3. Add Whisper sinusoidal positional embeddings [0..t_enc, 1280]
        ops_hc::add_fp16(
            DevicePtr::from_buf(&self.ws.d_hidden),
            DevicePtr::from_buf(&self.weights.embed_pos),
            DeviceMutPtr::from_buf(&self.ws.d_hidden),
            (t_enc * d) as i64,
            stream,
        )?;

        let cu = [0i32, t_enc as i32];
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&self.ws.d_cu_seqlens),
            &cu,
            stream,
        )?;
        let softmax_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        // 4. 32x Whisper Encoder Transformer blocks (Pre-LN + bidirectional SDPA + GELU FFN)
        for layer in &self.weights.layers {
            run_layernorm(
                DevicePtr::from_buf(&self.ws.d_hidden),
                DevicePtr::from_buf(&layer.self_attn_ln_w),
                DevicePtr::from_buf(&layer.self_attn_ln_b),
                DeviceMutPtr::from_buf(&self.ws.d_norm),
                t_enc as i32,
                d as i32,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.q_w),
                Some(DevicePtr::from_buf(&layer.q_b)),
                DeviceMutPtr::from_buf(&self.ws.d_q),
                t_enc as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.k_w),
                None,
                DeviceMutPtr::from_buf(&self.ws.d_k),
                t_enc as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.v_w),
                Some(DevicePtr::from_buf(&layer.v_b)),
                DeviceMutPtr::from_buf(&self.ws.d_v),
                t_enc as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: DevicePtr::from_buf(&self.ws.d_q).as_ptr(),
                    k: DevicePtr::from_buf(&self.ws.d_k).as_ptr(),
                    v: DevicePtr::from_buf(&self.ws.d_v).as_ptr(),
                    cu_seqlens: DevicePtr::from_buf(&self.ws.d_cu_seqlens).as_typed_ptr::<i32>(),
                    output: DeviceMutPtr::from_buf(&self.ws.d_attn_out).as_mut_ptr(),
                    total_tokens: t_enc as i32,
                    num_images: 1,
                    num_heads: cfg.num_heads as i32,
                    head_dim: cfg.head_dim as i32,
                    softmax_scale,
                },
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_attn_out),
                DevicePtr::from_buf(&layer.out_w),
                Some(DevicePtr::from_buf(&layer.out_b)),
                DeviceMutPtr::from_buf(&self.ws.d_hidden),
                t_enc as i32,
                d as i32,
                d as i32,
                1.0,
                stream,
            )?;

            run_layernorm(
                DevicePtr::from_buf(&self.ws.d_hidden),
                DevicePtr::from_buf(&layer.final_ln_w),
                DevicePtr::from_buf(&layer.final_ln_b),
                DeviceMutPtr::from_buf(&self.ws.d_norm),
                t_enc as i32,
                d as i32,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.fc1_w),
                Some(DevicePtr::from_buf(&layer.fc1_b)),
                DeviceMutPtr::from_buf(&self.ws.d_ffn),
                t_enc as i32,
                cfg.ffn_dim as i32,
                d as i32,
                0.0,
                stream,
            )?;
            ops_vision::mgv_gelu_erf_fp16(
                DevicePtr::from_buf(&self.ws.d_ffn),
                DeviceMutPtr::from_buf(&self.ws.d_ffn),
                (t_enc * cfg.ffn_dim) as i64,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_ffn),
                DevicePtr::from_buf(&layer.fc2_w),
                Some(DevicePtr::from_buf(&layer.fc2_b)),
                DeviceMutPtr::from_buf(&self.ws.d_hidden),
                t_enc as i32,
                d as i32,
                cfg.ffn_dim as i32,
                1.0,
                stream,
            )?;
        }

        // 5. Final Whisper Encoder LayerNorm -> self.ws.d_norm [t_enc, 1280]
        run_layernorm(
            DevicePtr::from_buf(&self.ws.d_hidden),
            DevicePtr::from_buf(&self.weights.final_ln_w),
            DevicePtr::from_buf(&self.weights.final_ln_b),
            DeviceMutPtr::from_buf(&self.ws.d_norm),
            t_enc as i32,
            d as i32,
            stream,
        )?;
        Ok(t_enc)
    }

    /// Transcribes a 128-bin Whisper Log-Mel spectrogram using the native SM70 GPU
    /// Whisper-large-v3-turbo 32-layer Encoder + 4-layer Decoder (exact 30s window).
    pub fn transcribe_audio_features(
        &mut self,
        feat: &AudioFeatures,
    ) -> Result<WhisperTranscription> {
        if self.decoder.is_none() {
            bail!(
                "Whisper 4-layer decoder is not loaded (missing tokenizer.json or decoder weights)"
            );
        }
        let full_t_mel = self.weights.config.max_source_positions * 2;
        let t_enc = self.run_whisper_encoder(feat, full_t_mel, 0)?;
        let stream = self.sess.compute_stream();
        let Some(decoder) = self.decoder.as_mut() else {
            bail!("Whisper decoder unavailable");
        };
        decoder.transcribe_from_encoder(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_norm),
            t_enc,
            stream,
        )
    }

    /// Encodes a 128-bin Whisper Log-Mel spectrogram into projected FP16 embeddings
    /// `[n_audio_tokens * text_hidden]` ready for direct scatter into Qwen4 hidden states.
    pub fn encode_audio_features(&mut self, feat: &AudioFeatures) -> Result<(Vec<u16>, usize)> {
        let cfg = self.weights.config;
        let max_t_mel = cfg.max_source_positions * 2;
        let raw_t_mel = feat.num_frames.min(max_t_mel);
        let lead_pad = if raw_t_mel < MIN_WHISPER_MEL_FRAMES {
            15usize.min(MIN_WHISPER_MEL_FRAMES.saturating_sub(raw_t_mel))
        } else {
            0
        };
        let t_mel = raw_t_mel.max(MIN_WHISPER_MEL_FRAMES).min(max_t_mel);
        let t_enc = self.run_whisper_encoder(feat, t_mel, lead_pad)?;
        let d = cfg.d_model;
        let stream = self.sess.compute_stream();

        // 6. Pad tail frames to multiple of stack_factor (8) -> zero-copy view [t_tok, 10240]
        let t_pad = t_enc.div_ceil(cfg.stack_factor) * cfg.stack_factor;
        let t_tok = t_pad / cfg.stack_factor;
        if t_pad > t_enc {
            let tail_bytes = (t_pad - t_enc) * d * 2;
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.ws.d_norm).elem_add::<u16>(t_enc * d),
                0,
                tail_bytes,
                stream,
            )?;
        }

        // 7. Ultravox SwiGLU Projector
        let stacked_dim = d * cfg.stack_factor;
        let mid_dim = cfg.projector_hidden / 2;
        run_rmsnorm(
            DevicePtr::from_buf(&self.ws.d_norm),
            DevicePtr::from_buf(&self.weights.projector.ln_pre_w),
            DeviceMutPtr::from_buf(&self.ws.d_proj_ln_pre),
            t_tok as i32,
            stacked_dim as i32,
            stream,
        )?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_proj_ln_pre),
            DevicePtr::from_buf(&self.weights.projector.linear_1_w),
            None,
            DeviceMutPtr::from_buf(&self.ws.d_proj_l1),
            t_tok as i32,
            cfg.projector_hidden as i32,
            stacked_dim as i32,
            0.0,
            stream,
        )?;
        ops_hc::silu_and_mul_fp16(
            DevicePtr::from_buf(&self.ws.d_proj_l1),
            DeviceMutPtr::from_buf(&self.ws.d_proj_swiglu),
            t_tok as i32,
            mid_dim as i32,
            0.0,
            stream,
        )?;
        run_rmsnorm(
            DevicePtr::from_buf(&self.ws.d_proj_swiglu),
            DevicePtr::from_buf(&self.weights.projector.ln_mid_w),
            DeviceMutPtr::from_buf(&self.ws.d_proj_ln_mid),
            t_tok as i32,
            mid_dim as i32,
            stream,
        )?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_proj_ln_mid),
            DevicePtr::from_buf(&self.weights.projector.linear_2_w),
            None,
            DeviceMutPtr::from_buf(&self.ws.d_proj_out),
            t_tok as i32,
            cfg.text_hidden as i32,
            mid_dim as i32,
            0.0,
            stream,
        )?;

        let embeds = ops_mem::read_device_vec(
            DevicePtr::from_buf(&self.ws.d_proj_out),
            t_tok * cfg.text_hidden,
            stream,
        )?;
        Ok((embeds, t_tok))
    }
}

fn build_conv1_im2col(
    log_mel: &[f32],
    src_frames: usize,
    mel_bins: usize,
    raw_t_mel: usize,
    lead_pad: usize,
    t_mel: usize,
    silence_f16: u16,
) -> Vec<u16> {
    let mut out = vec![0u16; t_mel * mel_bins * 3];
    for t in 0..t_mel {
        let row = t * mel_bins * 3;
        for dt in 0..3usize {
            let src_t = t as isize + dt as isize - 1;
            if src_t >= 0 && (src_t as usize) < t_mel {
                let st = src_t as usize;
                let dst_off = row + dt * mel_bins;
                if st >= lead_pad && st < lead_pad + raw_t_mel {
                    let orig_t = st - lead_pad;
                    for m in 0..mel_bins {
                        out[dst_off + m] = f32_to_f16_bits(log_mel[m * src_frames + orig_t]);
                    }
                } else {
                    out[dst_off..dst_off + mel_bins].fill(silence_f16);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_fp16_bias(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    bias: Option<DevicePtr>,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    beta: f32,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a: a.as_ptr(),
            b: b.as_ptr(),
            bias: bias.map_or(std::ptr::null(), DevicePtr::as_ptr),
            c: c.as_mut_ptr(),
            m,
            n,
            k,
            alpha: 1.0,
            beta,
            out_fp32: false,
            accumulate_fp32: true,
            row_invariant: false,
        },
        stream,
    )
}

pub(crate) fn run_layernorm(
    input: DevicePtr,
    gamma: DevicePtr,
    beta: DevicePtr,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_vision::layernorm_fp16(
        &OnecatVisionLayerNormDesc {
            input: input.as_ptr(),
            residual_in: std::ptr::null(),
            gamma: gamma.as_ptr(),
            beta: beta.as_ptr(),
            output: output.as_mut_ptr(),
            residual_out: std::ptr::null_mut(),
            num_tokens,
            hidden_size,
            eps: 1e-5,
        },
        stream,
    )
}

fn run_rmsnorm(
    input: DevicePtr,
    weight: DevicePtr,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_hc::rms_norm_fp16(
        &OnecatRmsNormDesc {
            input: input.as_ptr(),
            weight: weight.as_ptr(),
            output: output.as_mut_ptr(),
            num_tokens,
            hidden_size,
            eps: 1e-6,
            ..OnecatRmsNormDesc::default()
        },
        stream,
    )
}

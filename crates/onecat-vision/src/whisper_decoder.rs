// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Pure-Rust SM70 GPU Whisper-v3-turbo 4-Layer Greedy Decoder (0 unsafe).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::vision as ops_vision;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::audio_tower::{gemm_fp16_bias, run_layernorm};
use crate::audio_tower_load::f16_bits_to_f32;
use crate::whisper_decoder_load::{
    WhisperDecoderConfig, WhisperDecoderWeights, clean_transcript, detect_and_trim_repetition,
    language_code_for_id, pick_best_language, select_next_token, softmax_prob_at, token_log_prob,
};

const MAX_DECODE_TOKENS: usize = 128;
const MAX_ENC_POSITIONS: usize = 1500;
const SELF_KV_CAPACITY: usize = MAX_DECODE_TOKENS + 8;
const NO_SPEECH_HARD_THRESHOLD: f32 = 0.85;

/// Output of the native SM70 GPU Whisper-v3-turbo 4-layer decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct WhisperTranscription {
    pub text: String,
    pub language: Option<String>,
    pub no_speech_prob: f32,
    pub token_count: usize,
}

struct WhisperDecoderWorkspace {
    d_h: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    d_ffn: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_cross_k: Vec<DeviceBuffer>,
    d_cross_v: Vec<DeviceBuffer>,
    d_self_k: Vec<DeviceBuffer>,
    d_self_v: Vec<DeviceBuffer>,
}

impl WhisperDecoderWorkspace {
    fn alloc(sess: &Session, cfg: &WhisperDecoderConfig) -> Result<Self> {
        let d = cfg.d_model;
        let n_layers = cfg.num_layers;
        let cross_bytes = MAX_ENC_POSITIONS * d * 2;
        let self_bytes = SELF_KV_CAPACITY * d * 2;
        let mut d_cross_k = Vec::with_capacity(n_layers);
        let mut d_cross_v = Vec::with_capacity(n_layers);
        let mut d_self_k = Vec::with_capacity(n_layers);
        let mut d_self_v = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            d_cross_k.push(sess.alloc_buffer(cross_bytes)?);
            d_cross_v.push(sess.alloc_buffer(cross_bytes)?);
            d_self_k.push(sess.alloc_buffer(self_bytes)?);
            d_self_v.push(sess.alloc_buffer(self_bytes)?);
        }
        Ok(Self {
            d_h: sess.alloc_buffer(d * 2)?,
            d_norm: sess.alloc_buffer(d * 2)?,
            d_q: sess.alloc_buffer(d * 2)?,
            d_k: sess.alloc_buffer(d * 2)?,
            d_v: sess.alloc_buffer(d * 2)?,
            d_attn_out: sess.alloc_buffer(d * 2)?,
            d_ffn: sess.alloc_buffer(cfg.ffn_dim * 2)?,
            d_logits: sess.alloc_buffer(cfg.vocab_size * 2)?,
            d_cross_k,
            d_cross_v,
            d_self_k,
            d_self_v,
        })
    }
}

pub(crate) struct WhisperDecoder {
    weights: WhisperDecoderWeights,
    ws: WhisperDecoderWorkspace,
    f16_lut: Vec<f32>,
}

impl WhisperDecoder {
    pub fn new(sess: &Session, weights: WhisperDecoderWeights) -> Result<Self> {
        let ws = WhisperDecoderWorkspace::alloc(sess, &weights.config)?;
        let f16_lut: Vec<f32> = (0u32..=65_535).map(|b| f16_bits_to_f32(b as u16)).collect();
        Ok(Self {
            weights,
            ws,
            f16_lut,
        })
    }

    /// Transcribes already-encoded Whisper encoder hidden states `enc_hidden_dev` (`[t_enc, d_model]` FP16)
    /// completely on GPU (GPU Cross-KV + GPU Self-KV + SM70 online-softmax attention, 0 CPU attention).
    pub fn transcribe_from_encoder(
        &mut self,
        sess: &Session,
        enc_hidden_dev: DevicePtr,
        t_enc: usize,
        stream: OnecatStream,
    ) -> Result<WhisperTranscription> {
        let d = self.weights.config.d_model;
        if t_enc == 0 || t_enc > MAX_ENC_POSITIONS {
            bail!("Whisper t_enc={t_enc} out of range (1..={MAX_ENC_POSITIONS})");
        }

        // 1. Precompute cross-attention K/V projections directly into GPU-resident KV buffers (0 D2H!).
        for (l, layer) in self.weights.layers.iter().enumerate() {
            gemm_fp16_bias(
                sess,
                enc_hidden_dev,
                DevicePtr::from_buf(&layer.enc_k_w),
                None,
                DeviceMutPtr::from_buf(&self.ws.d_cross_k[l]),
                t_enc as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                enc_hidden_dev,
                DevicePtr::from_buf(&layer.enc_v_w),
                Some(DevicePtr::from_buf(&layer.enc_v_b)),
                DeviceMutPtr::from_buf(&self.ws.d_cross_v[l]),
                t_enc as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
        }

        let sot = self.weights.config.sot_token_id;
        let eos = self.weights.config.eos_token_id;
        let transcribe = self.weights.config.transcribe_token_id;
        let no_ts = self.weights.config.no_timestamps_token_id;
        let no_speech_id = self.weights.config.no_speech_token_id as usize;

        // 2. Step 0 (<|startoftranscript|>): detect language.
        let logits0 = self.decode_step(sess, sot, 0, t_enc, stream)?;
        let nsp0 = softmax_prob_at(&logits0, no_speech_id);
        let lang_id = pick_best_language(&logits0);
        let lang_code = language_code_for_id(lang_id).map(str::to_string);

        // 3. Forced prefix: <lang>, <|transcribe|> (check <|nospeech|> here too), <|notimestamps|>.
        let _ = self.decode_step(sess, lang_id, 1, t_enc, stream)?;
        let logits2 = self.decode_step(sess, transcribe, 2, t_enc, stream)?;
        let no_speech_prob = nsp0.max(softmax_prob_at(&logits2, no_speech_id));
        if no_speech_prob >= NO_SPEECH_HARD_THRESHOLD {
            return Ok(WhisperTranscription {
                text: String::new(),
                language: lang_code,
                no_speech_prob,
                token_count: 0,
            });
        }
        let mut logits = self.decode_step(sess, no_ts, 3, t_enc, stream)?;

        let max_steps = MAX_DECODE_TOKENS
            .min(self.weights.config.max_target_positions.saturating_sub(4))
            .min(SELF_KV_CAPACITY.saturating_sub(4));
        let mut generated: Vec<u32> = Vec::with_capacity(32);
        let mut sum_logprob = 0.0f32;

        for step in 0..max_steps {
            let next_id =
                select_next_token(&logits, &self.weights.config, step == 0, no_speech_prob);
            if next_id == eos {
                break;
            }
            sum_logprob += token_log_prob(&logits, next_id as usize);
            generated.push(next_id);
            if detect_and_trim_repetition(&mut generated) {
                break;
            }
            let pos = 4 + step;
            if step + 1 < max_steps
                && pos < self.weights.config.max_target_positions
                && pos < SELF_KV_CAPACITY
            {
                logits = self.decode_step(sess, next_id, pos, t_enc, stream)?;
            }
        }

        let avg_logprob = if generated.is_empty() {
            -10.0
        } else {
            sum_logprob / (generated.len() as f32)
        };
        let raw_text = self
            .weights
            .tokenizer
            .decode(&generated, true)
            .unwrap_or_default();
        let cleaned = clean_transcript(&raw_text, no_speech_prob, avg_logprob);
        Ok(WhisperTranscription {
            text: cleaned,
            language: lang_code,
            no_speech_prob,
            token_count: generated.len(),
        })
    }

    fn decode_step(
        &mut self,
        sess: &Session,
        token_id: u32,
        pos: usize,
        t_enc: usize,
        stream: OnecatStream,
    ) -> Result<Vec<f32>> {
        let d = self.weights.config.d_model;
        let num_heads = self.weights.config.num_heads;
        let head_dim = self.weights.config.head_dim;
        let ffn_dim = self.weights.config.ffn_dim;
        let vocab = self.weights.config.vocab_size;
        if (token_id as usize) >= vocab {
            bail!("Whisper token_id {token_id} out of range (vocab={vocab})");
        }
        if pos >= self.weights.config.max_target_positions || pos >= SELF_KV_CAPACITY {
            bail!("Whisper decoder pos {pos} out of range");
        }

        let tok_ptr =
            DevicePtr::from_buf_offset(&self.weights.embed_tokens, (token_id as usize) * d * 2);
        let pos_ptr = DevicePtr::from_buf_offset(&self.weights.embed_positions, pos * d * 2);
        ops_hc::add_fp16(
            tok_ptr,
            pos_ptr,
            DeviceMutPtr::from_buf(&self.ws.d_h),
            d as i64,
            stream,
        )?;

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let self_len = (pos + 1) as i32;
        let row_bytes = d * 2;

        for l in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[l];

            // 1. Pre-LN Causal Self-Attention (100% GPU, 0 stream_sync).
            run_layernorm(
                DevicePtr::from_buf(&self.ws.d_h),
                DevicePtr::from_buf(&layer.self_attn_ln_w),
                DevicePtr::from_buf(&layer.self_attn_ln_b),
                DeviceMutPtr::from_buf(&self.ws.d_norm),
                1,
                d as i32,
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.self_q_w),
                Some(DevicePtr::from_buf(&layer.self_q_b)),
                DeviceMutPtr::from_buf(&self.ws.d_q),
                1,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.self_k_w),
                None,
                DeviceMutPtr::from_buf(&self.ws.d_k),
                1,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.self_v_w),
                Some(DevicePtr::from_buf(&layer.self_v_b)),
                DeviceMutPtr::from_buf(&self.ws.d_v),
                1,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.ws.d_self_k[l]).elem_add::<u16>(pos * d),
                DevicePtr::from_buf(&self.ws.d_k),
                row_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.ws.d_self_v[l]).elem_add::<u16>(pos * d),
                DevicePtr::from_buf(&self.ws.d_v),
                row_bytes,
                stream,
            )?;
            ops_vision::attn_decode_fp16(
                &ops_vision::AttnDecodeArgs {
                    q: DevicePtr::from_buf(&self.ws.d_q),
                    k: DevicePtr::from_buf(&self.ws.d_self_k[l]),
                    v: DevicePtr::from_buf(&self.ws.d_self_v[l]),
                    output: DeviceMutPtr::from_buf(&self.ws.d_attn_out),
                    seq_kv: self_len,
                    num_heads: num_heads as i32,
                    head_dim: head_dim as i32,
                    softmax_scale: scale,
                },
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_attn_out),
                DevicePtr::from_buf(&layer.self_out_w),
                Some(DevicePtr::from_buf(&layer.self_out_b)),
                DeviceMutPtr::from_buf(&self.ws.d_h),
                1,
                d as i32,
                d as i32,
                1.0,
                stream,
            )?;

            // 2. Pre-LN Encoder Cross-Attention (100% GPU, 0 stream_sync).
            run_layernorm(
                DevicePtr::from_buf(&self.ws.d_h),
                DevicePtr::from_buf(&layer.enc_attn_ln_w),
                DevicePtr::from_buf(&layer.enc_attn_ln_b),
                DeviceMutPtr::from_buf(&self.ws.d_norm),
                1,
                d as i32,
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.enc_q_w),
                Some(DevicePtr::from_buf(&layer.enc_q_b)),
                DeviceMutPtr::from_buf(&self.ws.d_q),
                1,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            ops_vision::attn_decode_fp16(
                &ops_vision::AttnDecodeArgs {
                    q: DevicePtr::from_buf(&self.ws.d_q),
                    k: DevicePtr::from_buf(&self.ws.d_cross_k[l]),
                    v: DevicePtr::from_buf(&self.ws.d_cross_v[l]),
                    output: DeviceMutPtr::from_buf(&self.ws.d_attn_out),
                    seq_kv: t_enc as i32,
                    num_heads: num_heads as i32,
                    head_dim: head_dim as i32,
                    softmax_scale: scale,
                },
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_attn_out),
                DevicePtr::from_buf(&layer.enc_out_w),
                Some(DevicePtr::from_buf(&layer.enc_out_b)),
                DeviceMutPtr::from_buf(&self.ws.d_h),
                1,
                d as i32,
                d as i32,
                1.0,
                stream,
            )?;

            // 3. Pre-LN GELU FFN.
            run_layernorm(
                DevicePtr::from_buf(&self.ws.d_h),
                DevicePtr::from_buf(&layer.final_ln_w),
                DevicePtr::from_buf(&layer.final_ln_b),
                DeviceMutPtr::from_buf(&self.ws.d_norm),
                1,
                d as i32,
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.fc1_w),
                Some(DevicePtr::from_buf(&layer.fc1_b)),
                DeviceMutPtr::from_buf(&self.ws.d_ffn),
                1,
                ffn_dim as i32,
                d as i32,
                0.0,
                stream,
            )?;
            ops_vision::mgv_gelu_erf_fp16(
                DevicePtr::from_buf(&self.ws.d_ffn),
                DeviceMutPtr::from_buf(&self.ws.d_ffn),
                ffn_dim as i64,
                stream,
            )?;
            gemm_fp16_bias(
                sess,
                DevicePtr::from_buf(&self.ws.d_ffn),
                DevicePtr::from_buf(&layer.fc2_w),
                Some(DevicePtr::from_buf(&layer.fc2_b)),
                DeviceMutPtr::from_buf(&self.ws.d_h),
                1,
                d as i32,
                ffn_dim as i32,
                1.0,
                stream,
            )?;
        }

        // Final LayerNorm + tied LM head (`embed_tokens`), single D2H sync per token.
        run_layernorm(
            DevicePtr::from_buf(&self.ws.d_h),
            DevicePtr::from_buf(&self.weights.final_ln_w),
            DevicePtr::from_buf(&self.weights.final_ln_b),
            DeviceMutPtr::from_buf(&self.ws.d_norm),
            1,
            d as i32,
            stream,
        )?;
        gemm_fp16_bias(
            sess,
            DevicePtr::from_buf(&self.ws.d_norm),
            DevicePtr::from_buf(&self.weights.embed_tokens),
            None,
            DeviceMutPtr::from_buf(&self.ws.d_logits),
            1,
            vocab as i32,
            d as i32,
            0.0,
            stream,
        )?;
        let raw_logits: Vec<u16> =
            ops_mem::read_device_vec(DevicePtr::from_buf(&self.ws.d_logits), vocab, stream)?;
        Ok(raw_logits
            .iter()
            .map(|&b| self.f16_lut[usize::from(b)])
            .collect())
    }
}

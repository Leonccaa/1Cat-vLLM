// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Safetensors Loader & Decoding Rules for SM70 Whisper-v3-turbo 4-Layer Decoder (0 unsafe).

use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_ops::{DeviceBuffer, OnecatStream, Session};
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::audio_tower_load::{SafetensorsReader, upload_fp16};

pub const WHISPER_EOS_TOKEN_ID: u32 = 50_257;
pub const WHISPER_SOT_TOKEN_ID: u32 = 50_258;
pub const WHISPER_LANG_FIRST_ID: u32 = 50_259;
pub const WHISPER_LANG_LAST_ID: u32 = 50_358;
pub const WHISPER_TRANSCRIBE_TOKEN_ID: u32 = 50_360;
pub const WHISPER_NO_SPEECH_TOKEN_ID: u32 = 50_363;
pub const WHISPER_NO_TIMESTAMPS_TOKEN_ID: u32 = 50_364;
pub const NO_SPEECH_HALLUCINATION_THRESHOLD: f32 = 0.35;
pub const LOW_AVG_LOGPROB_HALLUCINATION: f32 = -0.95;

#[derive(Debug, Clone)]
pub(crate) struct WhisperDecoderConfig {
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub max_target_positions: usize,
    pub eos_token_id: u32,
    pub sot_token_id: u32,
    pub transcribe_token_id: u32,
    pub no_speech_token_id: u32,
    pub no_timestamps_token_id: u32,
    pub suppress_tokens: Vec<u32>,
    pub begin_suppress_tokens: Vec<u32>,
}

pub(crate) struct WhisperDecoderLayerWeights {
    pub self_attn_ln_w: DeviceBuffer,
    pub self_attn_ln_b: DeviceBuffer,
    pub self_q_w: DeviceBuffer,
    pub self_q_b: DeviceBuffer,
    pub self_k_w: DeviceBuffer,
    pub self_v_w: DeviceBuffer,
    pub self_v_b: DeviceBuffer,
    pub self_out_w: DeviceBuffer,
    pub self_out_b: DeviceBuffer,
    pub enc_attn_ln_w: DeviceBuffer,
    pub enc_attn_ln_b: DeviceBuffer,
    pub enc_q_w: DeviceBuffer,
    pub enc_q_b: DeviceBuffer,
    pub enc_k_w: DeviceBuffer,
    pub enc_v_w: DeviceBuffer,
    pub enc_v_b: DeviceBuffer,
    pub enc_out_w: DeviceBuffer,
    pub enc_out_b: DeviceBuffer,
    pub final_ln_w: DeviceBuffer,
    pub final_ln_b: DeviceBuffer,
    pub fc1_w: DeviceBuffer,
    pub fc1_b: DeviceBuffer,
    pub fc2_w: DeviceBuffer,
    pub fc2_b: DeviceBuffer,
}

pub(crate) struct WhisperDecoderWeights {
    pub config: WhisperDecoderConfig,
    pub embed_tokens: DeviceBuffer,
    pub embed_positions: DeviceBuffer,
    pub layers: Vec<WhisperDecoderLayerWeights>,
    pub final_ln_w: DeviceBuffer,
    pub final_ln_b: DeviceBuffer,
    pub tokenizer: Tokenizer,
}

/// Attempts to load the 4-layer Whisper-v3-turbo decoder + tokenizer from `whisper_dir`.
/// Returns `Ok(None)` if `tokenizer.json` or decoder tensors are absent.
pub(crate) fn try_load_whisper_decoder_weights(
    sess: &Session,
    whisper_dir: &Path,
    stream: OnecatStream,
) -> Result<Option<WhisperDecoderWeights>> {
    let tok_path = whisper_dir.join("tokenizer.json");
    if !tok_path.is_file() {
        return Ok(None);
    }
    let cfg_str = std::fs::read_to_string(whisper_dir.join("config.json"))
        .with_context(|| format!("failed to read {}/config.json", whisper_dir.display()))?;
    let w_cfg: Value = serde_json::from_str(&cfg_str)?;

    let mut wr = SafetensorsReader::open(&whisper_dir.join("model.safetensors"))?;
    if !wr.contains("model.decoder.embed_tokens.weight") {
        return Ok(None);
    }

    let d_model = w_cfg["d_model"].as_u64().unwrap_or(1280) as usize;
    let num_layers = w_cfg["decoder_layers"].as_u64().unwrap_or(4) as usize;
    let num_heads = w_cfg["decoder_attention_heads"].as_u64().unwrap_or(20) as usize;
    let ffn_dim = w_cfg["decoder_ffn_dim"].as_u64().unwrap_or(5120) as usize;
    let vocab_size = w_cfg["vocab_size"].as_u64().unwrap_or(51_866) as usize;
    let max_target_positions = w_cfg["max_target_positions"].as_u64().unwrap_or(448) as usize;
    if num_layers == 0 || num_heads == 0 || !d_model.is_multiple_of(num_heads) {
        bail!(
            "invalid Whisper decoder dims: d_model={d_model}, layers={num_layers}, heads={num_heads}"
        );
    }

    let gen_cfg: Option<Value> =
        std::fs::read_to_string(whisper_dir.join("generation_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
    let mut suppress_tokens = parse_u32_array(gen_cfg.as_ref(), "suppress_tokens")
        .unwrap_or_else(default_whisper_suppress_tokens);
    suppress_tokens.sort_unstable();
    suppress_tokens.dedup();
    let begin_suppress_tokens = parse_u32_array(gen_cfg.as_ref(), "begin_suppress_tokens")
        .or_else(|| parse_u32_array(Some(&w_cfg), "begin_suppress_tokens"))
        .unwrap_or_else(|| vec![220, WHISPER_EOS_TOKEN_ID]);

    let eos_token_id = gen_cfg
        .as_ref()
        .and_then(|g| g["eos_token_id"].as_u64())
        .or_else(|| w_cfg["eos_token_id"].as_u64())
        .unwrap_or(u64::from(WHISPER_EOS_TOKEN_ID)) as u32;
    let sot_token_id = gen_cfg
        .as_ref()
        .and_then(|g| g["decoder_start_token_id"].as_u64())
        .or_else(|| w_cfg["decoder_start_token_id"].as_u64())
        .unwrap_or(u64::from(WHISPER_SOT_TOKEN_ID)) as u32;
    let no_timestamps_token_id = gen_cfg
        .as_ref()
        .and_then(|g| g["no_timestamps_token_id"].as_u64())
        .unwrap_or(u64::from(WHISPER_NO_TIMESTAMPS_TOKEN_ID))
        as u32;
    let transcribe_token_id = gen_cfg
        .as_ref()
        .and_then(|g| g.pointer("/task_to_id/transcribe").and_then(Value::as_u64))
        .unwrap_or(u64::from(WHISPER_TRANSCRIBE_TOKEN_ID)) as u32;

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;
    let no_speech_token_id = tokenizer
        .token_to_id("<|nospeech|>")
        .unwrap_or(WHISPER_NO_SPEECH_TOKEN_ID);

    let embed_tokens = upload_fp16(
        sess,
        &wr.read_fp16("model.decoder.embed_tokens.weight")?.1,
        stream,
    )?;
    let embed_positions = upload_fp16(
        sess,
        &wr.read_fp16("model.decoder.embed_positions.weight")?.1,
        stream,
    )?;
    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let p = format!("model.decoder.layers.{i}");
        layers.push(WhisperDecoderLayerWeights {
            self_attn_ln_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn_layer_norm.weight"))?.1,
                stream,
            )?,
            self_attn_ln_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn_layer_norm.bias"))?.1,
                stream,
            )?,
            self_q_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.q_proj.weight"))?.1,
                stream,
            )?,
            self_q_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.q_proj.bias"))?.1,
                stream,
            )?,
            self_k_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.k_proj.weight"))?.1,
                stream,
            )?,
            self_v_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.v_proj.weight"))?.1,
                stream,
            )?,
            self_v_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.v_proj.bias"))?.1,
                stream,
            )?,
            self_out_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.out_proj.weight"))?.1,
                stream,
            )?,
            self_out_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.out_proj.bias"))?.1,
                stream,
            )?,
            enc_attn_ln_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn_layer_norm.weight"))?
                    .1,
                stream,
            )?,
            enc_attn_ln_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn_layer_norm.bias"))?
                    .1,
                stream,
            )?,
            enc_q_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn.q_proj.weight"))?.1,
                stream,
            )?,
            enc_q_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn.q_proj.bias"))?.1,
                stream,
            )?,
            enc_k_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn.k_proj.weight"))?.1,
                stream,
            )?,
            enc_v_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn.v_proj.weight"))?.1,
                stream,
            )?,
            enc_v_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn.v_proj.bias"))?.1,
                stream,
            )?,
            enc_out_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn.out_proj.weight"))?
                    .1,
                stream,
            )?,
            enc_out_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.encoder_attn.out_proj.bias"))?.1,
                stream,
            )?,
            final_ln_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.final_layer_norm.weight"))?.1,
                stream,
            )?,
            final_ln_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.final_layer_norm.bias"))?.1,
                stream,
            )?,
            fc1_w: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc1.weight"))?.1, stream)?,
            fc1_b: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc1.bias"))?.1, stream)?,
            fc2_w: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc2.weight"))?.1, stream)?,
            fc2_b: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc2.bias"))?.1, stream)?,
        });
    }
    let final_ln_w = upload_fp16(
        sess,
        &wr.read_fp16("model.decoder.layer_norm.weight")?.1,
        stream,
    )?;
    let final_ln_b = upload_fp16(
        sess,
        &wr.read_fp16("model.decoder.layer_norm.bias")?.1,
        stream,
    )?;

    Ok(Some(WhisperDecoderWeights {
        config: WhisperDecoderConfig {
            d_model,
            num_layers,
            num_heads,
            head_dim: d_model / num_heads,
            ffn_dim,
            vocab_size,
            max_target_positions,
            eos_token_id,
            sot_token_id,
            transcribe_token_id,
            no_speech_token_id,
            no_timestamps_token_id,
            suppress_tokens,
            begin_suppress_tokens,
        },
        embed_tokens,
        embed_positions,
        layers,
        final_ln_w,
        final_ln_b,
        tokenizer,
    }))
}

pub(crate) fn softmax_prob_at(logits: &[f32], idx: usize) -> f32 {
    if idx >= logits.len() {
        return 0.0;
    }
    let max_v = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum += f64::from((v - max_v).exp());
        }
    }
    if sum <= 0.0 {
        return 0.0;
    }
    (f64::from((logits[idx] - max_v).exp()) / sum) as f32
}

pub(crate) fn pick_best_language(logits: &[f32]) -> u32 {
    let start = (WHISPER_LANG_FIRST_ID as usize).min(logits.len());
    let end = (WHISPER_LANG_LAST_ID as usize + 1).min(logits.len());
    let mut best_id = 50_260u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate().take(end).skip(start) {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_id = idx as u32;
        }
    }
    best_id
}

pub(crate) fn language_code_for_id(id: u32) -> Option<&'static str> {
    match id {
        50_259 => Some("en"),
        50_260 => Some("zh"),
        50_261 => Some("de"),
        50_262 => Some("es"),
        50_263 => Some("ru"),
        50_264 => Some("ko"),
        50_265 => Some("fr"),
        50_266 => Some("ja"),
        50_267 => Some("pt"),
        50_274 => Some("it"),
        50_358 => Some("yue"),
        _ => None,
    }
}

pub(crate) fn select_next_token(
    logits: &[f32],
    cfg: &WhisperDecoderConfig,
    is_first: bool,
    no_speech_prob: f32,
) -> u32 {
    let eos = cfg.eos_token_id as usize;
    let limit = logits.len().min(cfg.sot_token_id as usize);
    let mut best_id = cfg.eos_token_id;
    let mut best_val = f32::NEG_INFINITY;

    for (id, &val) in logits.iter().enumerate().take(limit) {
        if !val.is_finite() {
            continue;
        }
        let uid = id as u32;
        if cfg.suppress_tokens.binary_search(&uid).is_ok() {
            continue;
        }
        if is_first
            && cfg.begin_suppress_tokens.contains(&uid)
            && (id != eos || no_speech_prob < NO_SPEECH_HALLUCINATION_THRESHOLD)
        {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_id = uid;
        }
    }
    best_id
}

pub(crate) fn detect_and_trim_repetition(tokens: &mut Vec<u32>) -> bool {
    let n = tokens.len();
    for period in 1..=6usize {
        let reps = if period == 1 { 5 } else { 3 };
        let span = period * reps;
        if n < span {
            continue;
        }
        let pat = &tokens[n - period..n];
        let mut repeated = true;
        for r in 2..=reps {
            if &tokens[n - r * period..n - (r - 1) * period] != pat {
                repeated = false;
                break;
            }
        }
        if repeated {
            tokens.truncate(n - period * (reps - 1));
            return true;
        }
    }
    false
}

pub(crate) fn token_log_prob(logits: &[f32], idx: usize) -> f32 {
    if idx >= logits.len() || !logits[idx].is_finite() {
        return -10.0;
    }
    let max_v = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return -10.0;
    }
    let mut sum = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum += f64::from((v - max_v).exp());
        }
    }
    if sum <= 0.0 {
        return -10.0;
    }
    ((f64::from(logits[idx] - max_v)) - sum.ln()) as f32
}

pub(crate) fn clean_transcript(raw: &str, no_speech_prob: f32, avg_logprob: f32) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let has_content = trimmed
        .chars()
        .any(|c| c.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(&c));
    if !has_content {
        return String::new();
    }
    if is_known_silence_hallucination(trimmed)
        && (no_speech_prob >= NO_SPEECH_HALLUCINATION_THRESHOLD
            || avg_logprob < LOW_AVG_LOGPROB_HALLUCINATION
            || is_bare_filler_hallucination(trimmed))
    {
        return String::new();
    }
    trimmed.to_string()
}

fn is_bare_filler_hallucination(s: &str) -> bool {
    let norm = s
        .trim()
        .trim_matches(|c: char| c.is_ascii_punctuation() || "。，！？、…".contains(c))
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "uh" | "um" | "hmm" | "you" | "bye" | "thank you" | "thanks for watching"
    )
}

fn is_known_silence_hallucination(s: &str) -> bool {
    let norm = s
        .trim()
        .trim_matches(|c: char| c.is_ascii_punctuation() || "。，！？、…".contains(c))
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "" | "thank you"
            | "thanks for watching"
            | "thank you for watching"
            | "you"
            | "bye"
            | "uh"
            | "um"
            | "hmm"
            | "字幕由"
            | "谢谢观看"
            | "感谢观看"
            | "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目"
    )
}

fn parse_u32_array(root: Option<&Value>, key: &str) -> Option<Vec<u32>> {
    let arr = root?.get(key)?.as_array()?;
    let out: Vec<u32> = arr
        .iter()
        .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
        .collect();
    (!out.is_empty()).then_some(out)
}

fn default_whisper_suppress_tokens() -> Vec<u32> {
    vec![
        1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
        503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253,
        3268, 3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938,
        12033, 12331, 12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
        21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425,
        49870, 50254, 50258, 50359, 50360, 50361, 50362, 50363,
    ]
}

#[cfg(test)]
mod tests {
    use super::{clean_transcript, detect_and_trim_repetition, softmax_prob_at};

    #[test]
    fn repetition_guard_trims_stuttered_tail() {
        let mut toks = vec![10, 20, 30, 40, 30, 40, 30, 40];
        assert!(detect_and_trim_repetition(&mut toks));
        assert_eq!(toks, vec![10, 20, 30, 40]);
    }

    #[test]
    fn silence_hallucination_filter_respects_no_speech_prob() {
        assert_eq!(clean_transcript("Thank you.", 0.70, -0.5), "");
        assert_eq!(clean_transcript("Bye.", 0.01, -0.5), "");
        assert_eq!(clean_transcript("uh", 0.01, -0.5), "");
        assert_eq!(clean_transcript("谢谢观看", 0.50, -0.5), "");
        assert_eq!(
            clean_transcript("帮我把这个窗口最小化", 0.12, -0.2),
            "帮我把这个窗口最小化"
        );
        assert_eq!(clean_transcript("...", 0.01, -0.1), "");
    }

    #[test]
    fn softmax_prob_handles_large_logits() {
        let logits = vec![10.0f32, 10.0f32, 0.0f32];
        let p = softmax_prob_at(&logits, 0);
        assert!((p - 0.5).abs() < 1e-3, "expected ~0.5, got {p}");
    }
}

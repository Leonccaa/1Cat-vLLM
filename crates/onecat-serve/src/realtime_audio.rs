// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — Real-time audio WAV packing, ASR/TTS sidecar bridge, and clause chunker (0 unsafe).

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

/// Optional local audio sidecar endpoints attached to `ServeOpsConfig` (never modifies `EngineConfig`).
#[derive(Debug, Clone, Default)]
pub struct AudioBridgeConfig {
    /// Local HTTP ASR endpoint accepting `audio/wav` POST and returning `{"text":"..."}`.
    pub asr_url: Option<String>,
    /// Local HTTP TTS endpoint accepting JSON `{"text":...,"voice":...,"sample_rate":24000}`
    /// and returning raw 24 kHz mono s16le PCM bytes.
    pub tts_url: Option<String>,
    /// Optional Whisper-v3-turbo encoder weight directory for native in-engine GPU AudioTower.
    pub whisper_dir: Option<PathBuf>,
    /// Optional Ultravox audio projector weight directory for native in-engine GPU AudioTower.
    pub projector_dir: Option<PathBuf>,
    /// Optional CUDA device index hosting the single-GPU AudioTower (defaults to last engine GPU).
    pub audio_device_id: Option<i32>,
}

impl AudioBridgeConfig {
    pub fn has_asr(&self) -> bool {
        self.asr_url
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }

    pub fn has_tts(&self) -> bool {
        self.tts_url
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }

    pub fn has_native_audio_tower(&self) -> bool {
        self.whisper_dir.is_some() && self.projector_dir.is_some()
    }
}

/// Wraps raw mono little-endian PCM16 bytes in a standard 44-byte RIFF/WAVE header.
pub fn encode_pcm16_as_wav(pcm16_le: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = u32::try_from(pcm16_le.len()).unwrap_or(u32::MAX - 36);
    let riff_size = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + pcm16_le.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format tag
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm16_le);
    out
}

/// Sends 16 kHz mono WAV bytes to the configured local ASR sidecar and returns the transcript.
pub async fn transcribe_wav_via_bridge(
    http: &reqwest::Client,
    url: &str,
    wav_bytes: Vec<u8>,
) -> Result<String> {
    let resp = http
        .post(url)
        .timeout(Duration::from_secs(15))
        .header(reqwest::header::CONTENT_TYPE, "audio/wav")
        .body(wav_bytes)
        .send()
        .await
        .with_context(|| format!("ASR sidecar request to '{url}' failed"))?;
    let status = resp.status();
    let body = resp
        .text()
        .await
        .context("failed to read ASR sidecar response body")?;
    if !status.is_success() {
        bail!("ASR sidecar returned HTTP {status}: {body}");
    }
    let val: Value =
        serde_json::from_str(&body).context("ASR sidecar returned invalid JSON response")?;
    let text = val
        .get("text")
        .or_else(|| val.get("transcript"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    Ok(text)
}

/// Requests 24 kHz mono s16le PCM speech synthesis for one speakable clause from the local TTS sidecar.
pub async fn synthesize_pcm24k_via_bridge(
    http: &reqwest::Client,
    url: &str,
    text: &str,
    voice: Option<&str>,
) -> Result<Vec<u8>> {
    let cleaned = sanitize_for_speech(text);
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    let payload = json!({
        "text": cleaned,
        "voice": voice.unwrap_or("default"),
        "sample_rate": 24000,
    });
    let resp = http
        .post(url)
        .timeout(Duration::from_secs(15))
        .json(&payload)
        .send()
        .await
        .with_context(|| format!("TTS sidecar request to '{url}' failed"))?;
    let status = resp.status();
    if !status.is_success() {
        let err_body = resp.text().await.unwrap_or_default();
        bail!("TTS sidecar returned HTTP {status}: {err_body}");
    }
    let bytes = resp
        .bytes()
        .await
        .context("failed to read TTS sidecar PCM bytes")?;
    Ok(bytes.to_vec())
}

/// Removes markdown emphasis/backticks and extra whitespace before TTS synthesis.
pub fn sanitize_for_speech(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '*' | '`' | '#') {
            continue;
        }
        out.push(ch);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Extracts the next complete speakable sentence/clause from a streaming text buffer.
/// Splits on strong punctuation (`。！？.!?\n`) immediately, or on pause punctuation (`，,；;`)
/// once the clause is at least 18 characters long so first spoken audio latency stays low.
pub fn extract_speakable_clause(buf: &mut String, flush: bool) -> Option<String> {
    if buf.is_empty() {
        return None;
    }
    let mut split_byte: Option<usize> = None;
    let mut char_count = 0usize;
    for (idx, ch) in buf.char_indices() {
        char_count += 1;
        let end = idx + ch.len_utf8();
        let is_sentence_end = matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n')
            || (ch == '.' && buf[end..].starts_with(char::is_whitespace));
        let is_soft_pause = char_count >= 18 && matches!(ch, '，' | ',' | '；' | ';');
        if is_sentence_end || is_soft_pause {
            split_byte = Some(end);
            break;
        }
    }
    if let Some(end) = split_byte {
        let rest = buf.split_off(end);
        let head = std::mem::replace(buf, rest);
        let cleaned = sanitize_for_speech(&head);
        return (!cleaned.is_empty()).then_some(cleaned);
    }
    if flush {
        let tail = std::mem::take(buf);
        let cleaned = sanitize_for_speech(&tail);
        return (!cleaned.is_empty()).then_some(cleaned);
    }
    None
}

/// Result of resolving a committed realtime audio buffer via explicit text, ASR bridge, or GPU Whisper.
#[derive(Debug, Clone)]
pub enum ResolvedAudioTranscript {
    Text {
        transcript: String,
        language: Option<String>,
        no_speech_prob: Option<f32>,
        decode_ms: Option<f64>,
    },
    EmptyNativeSpeech {
        language: Option<String>,
        no_speech_prob: f32,
        decode_ms: f64,
    },
    UseAudioEmbeds,
}

/// Resolves speech text for a committed realtime audio buffer in priority order:
/// explicit client transcript -> external ASR sidecar -> native SM70 GPU Whisper 4-layer decoder.
pub async fn resolve_committed_audio_transcript(
    state: &crate::ServeState,
    session_id: &str,
    explicit: Option<String>,
    wav_bytes: Option<Vec<u8>>,
    feat: Option<&onecat_vision::AudioFeatures>,
    force_ultravox: bool,
) -> ResolvedAudioTranscript {
    if let Some(transcript) = explicit {
        return ResolvedAudioTranscript::Text {
            transcript,
            language: None,
            no_speech_prob: None,
            decode_ms: None,
        };
    }
    if let (Some(wav), Some(asr_url)) =
        (wav_bytes, state.ops.config.audio_bridge.asr_url.as_deref())
    {
        match transcribe_wav_via_bridge(&state.http_client, asr_url, wav).await {
            Ok(transcript) if !transcript.is_empty() => {
                return ResolvedAudioTranscript::Text {
                    transcript,
                    language: None,
                    no_speech_prob: None,
                    decode_ms: None,
                };
            }
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(session_id, error = %e, "ASR sidecar transcription failed");
            }
        }
    }
    if !force_ultravox
        && let (Some(audio_feat), Some(tower)) = (feat, state.audio_tower.as_ref())
        && tower.has_transcriber()
    {
        match tower.transcribe_features(audio_feat.clone()).await {
            Ok((tr, decode_ms)) => {
                tracing::info!(
                    session_id,
                    lang = tr.language.as_deref().unwrap_or("?"),
                    no_speech_prob = format!("{:.3}", tr.no_speech_prob),
                    decode_ms = format!("{decode_ms:.1}"),
                    transcript_bytes = tr.text.len(),
                    "transcribed realtime audio on GPU Whisper-v3-turbo"
                );
                // What a user says is not logged by default.
                tracing::debug!(session_id, transcript = %tr.text, "realtime transcript");
                if tr.text.is_empty()
                    || is_short_clip_noise_hallucination(&tr.text, audio_feat.duration_secs)
                {
                    return ResolvedAudioTranscript::EmptyNativeSpeech {
                        language: tr.language,
                        no_speech_prob: tr.no_speech_prob,
                        decode_ms,
                    };
                }
                return ResolvedAudioTranscript::Text {
                    transcript: tr.text,
                    language: tr.language,
                    no_speech_prob: Some(tr.no_speech_prob),
                    decode_ms: Some(decode_ms),
                };
            }
            Err(e) => {
                tracing::warn!(
                    session_id,
                    error = %e,
                    "GPU Whisper decoder failed; falling back to Ultravox audio embeds"
                );
            }
        }
    }
    ResolvedAudioTranscript::UseAudioEmbeds
}

/// `POST /v1/realtime/sessions` — Negotiates an ephemeral Omni realtime session and reports
/// live engine capabilities (video stream, GPU Whisper decoder, speculative decoding, context).
pub async fn realtime_sessions_handler(
    axum::extract::State(state): axum::extract::State<crate::ServeState>,
    body: Option<axum::Json<crate::realtime_types::CreateRealtimeSessionRequest>>,
) -> axum::Json<Value> {
    let req = body.map(|axum::Json(b)| b).unwrap_or_default();
    let model = req.model.unwrap_or_else(|| state.served_name.clone());
    let mut cfg = crate::realtime_types::RealtimeSessionConfig::new(model.clone());
    if let Some(inst) = req.instructions {
        cfg.instructions = Some(inst);
    }
    if let Some(mods) = req.modalities
        && !mods.is_empty()
    {
        cfg.modalities = mods;
    }
    if let Some(et) = req.enable_thinking {
        cfg.enable_thinking = et;
    }
    let session_id = format!("sess_{}", uuid::Uuid::new_v4().simple());
    let plan = state.engine.plan();
    let st = state.engine.stats();
    let has_native_asr = state
        .audio_tower
        .as_ref()
        .is_some_and(|t| t.has_transcriber());
    axum::Json(json!({
        "id": session_id,
        "object": "realtime.session",
        "model": model,
        "ws_path": "/v1/realtime",
        "qwen_omni_ws_path": "/api-ws/v1/realtime",
        "session": cfg.to_wire_json(&session_id),
        "capabilities": {
            "video_stream": true,
            "image_buffer": true,
            "standalone_text_and_video": true,
            "audio_buffer_log_mel": true,
            "native_audio_tower": state.audio_tower.is_some(),
            "audio_input_asr": state.ops.config.audio_bridge.has_asr() || has_native_asr,
            "native_whisper_decoder": has_native_asr,
            "audio_output_tts": state.ops.config.audio_bridge.has_tts(),
            "server_vad": true,
            "barge_in_cancel": true,
            "tool_calling": true,
            "vision_tower_loaded": state.engine.has_vision_tower(),
            "spec_decode_steps": st.mtp_steps,
            "spec_dynamic": plan.spec_dynamic,
            "max_context": plan.max_context,
        }
    }))
}

/// Filters bare 1-3 word Whisper hallucinations emitted on <1.05s ambient/speaker-bleed clips
/// (e.g., "Okay.", "All right.", "I'm sorry.", "Oh.", "Save one.", "¿Está bien?").
pub(crate) fn is_short_clip_noise_hallucination(text: &str, duration_secs: f64) -> bool {
    if duration_secs >= 1.05 {
        return false;
    }
    let norm = text
        .trim()
        .trim_matches(|c: char| c.is_ascii_punctuation() || "¿¡。，！？、…\"'“”‘’".contains(c))
        .to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "" | "okay"
            | "ok"
            | "all right"
            | "alright"
            | "oh"
            | "i'm sorry"
            | "im sorry"
            | "sorry"
            | "save one"
            | "está bien"
            | "esta bien"
            | "so"
            | "yeah"
            | "huh"
            | "thank you"
            | "thanks"
            | "thanks for watching"
            | "thank you for watching"
            | "bye"
            | "you"
            | "uh"
            | "um"
            | "hmm"
            | "字幕"
            | "谢谢观看"
            | "感谢观看"
    )
}

#[cfg(test)]
mod tests {
    use super::is_short_clip_noise_hallucination;

    #[test]
    fn short_clip_hallucination_filter_drops_bleed_keeps_commands() {
        assert!(is_short_clip_noise_hallucination("Okay.", 0.56));
        assert!(is_short_clip_noise_hallucination("All right.", 0.32));
        assert!(is_short_clip_noise_hallucination("I'm sorry.", 0.68));
        assert!(is_short_clip_noise_hallucination("Save one.", 0.56));
        assert!(is_short_clip_noise_hallucination("¿Está bien?", 0.48));
        assert!(is_short_clip_noise_hallucination("Oh.", 0.56));
        assert!(!is_short_clip_noise_hallucination("Okay.", 1.25));
        assert!(!is_short_clip_noise_hallucination("往下滑一下", 0.72));
        assert!(!is_short_clip_noise_hallucination("点首页", 0.60));
    }
}

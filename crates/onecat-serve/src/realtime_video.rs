// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — Real-time video-frame perceptual deduplication ring buffer & PCM16 audio VAD (0 unsafe).

use std::collections::VecDeque;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use onecat_vision::{
    AudioFeatures, AudioMelConfig, DEFAULT_AUDIO_SAMPLE_RATE, DecodedAudio, MAX_AUDIO_BYTES,
    RgbImage, Transparency, VisionArch, VisionModelMetadata, decode_base64_data_url,
    decode_image_bytes, decode_wav_mono_f32_to_rate, extract_log_mel_spectrogram, fnv1a_64_image,
    resize_rgb_bilinear, smart_resize_grid,
};

use crate::realtime_types::{
    DEFAULT_VIDEO_DEDUP_MAX_CELL_DELTA, TurnDetectionConfig, VideoStreamConfig,
};
use crate::vision_input::{DecodedMedia, VisionPixelBounds};

/// Maximum single video frame encoded payload size (16 MiB).
pub const MAX_REALTIME_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Number of bytes per 16 kHz mono s16le sample.
const PCM16_BYTES_PER_SAMPLE: usize = 2;
/// Minimum accumulated voiced speech duration (ms) required to commit a VAD utterance.
const MIN_VAD_SPEECH_MS: u64 = 160;
/// Maximum trailing silence (ms) retained at the end of a VAD-committed utterance.
const MAX_VAD_TAIL_SILENCE_MS: u64 = 250;

/// One decoded frame retained in a live video-stream session ring buffer.
#[derive(Debug, Clone)]
pub struct VideoFrameEntry {
    pub image: RgbImage,
    pub timestamp_ms: u64,
    pub note: Option<String>,
}

/// Outcome of pushing one incoming video frame into [`VideoStreamBuffer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrameIngestOutcome {
    Accepted {
        seq: u64,
        content_hash: u64,
        buffered_frames: usize,
        luma_delta: f32,
    },
    SkippedDuplicate {
        content_hash: u64,
        buffered_frames: usize,
        luma_delta: f32,
    },
}

/// Computes a fast 8x8 grayscale luminance fingerprint over an RGB image (<50 us on 1080p)
/// used to skip static/unchanged desktop frames before incurring ViT or prefill work.
pub fn compute_luma_8x8(img: &RgbImage) -> [u8; 64] {
    let mut grid = [0u8; 64];
    if img.width == 0 || img.height == 0 || img.data.len() < img.width * img.height * 3 {
        return grid;
    }
    for gy in 0..8usize {
        let y = (gy * img.height + img.height / 16).min(img.height - 1);
        let row_base = y * img.width;
        for gx in 0..8usize {
            let x = (gx * img.width + img.width / 16).min(img.width - 1);
            let px = (row_base + x) * 3;
            let r = u32::from(img.data[px]);
            let g = u32::from(img.data[px + 1]);
            let b = u32::from(img.data[px + 2]);
            // BT.601 integer luma approximation: (77*R + 150*G + 29*B) >> 8
            grid[gy * 8 + gx] = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
        }
    }
    grid
}

/// Mean absolute L1 luminance difference in `[0.0, 255.0]` between two 8x8 fingerprints.
#[inline]
pub fn mean_luma_delta(a: &[u8; 64], b: &[u8; 64]) -> f32 {
    let mut sum = 0u32;
    for i in 0..64 {
        sum += u32::from(a[i].abs_diff(b[i]));
    }
    (sum as f32) / 64.0
}

/// Maximum single-cell L1 luminance difference across the 8x8 grid.
#[inline]
pub fn max_luma_cell_delta(a: &[u8; 64], b: &[u8; 64]) -> u8 {
    let mut best = 0u8;
    for i in 0..64 {
        let d = a[i].abs_diff(b[i]);
        if d > best {
            best = d;
        }
    }
    best
}

/// Bounded ring buffer holding pending decoded video frames for a live realtime session.
#[derive(Debug, Default)]
pub struct VideoStreamBuffer {
    pending: VecDeque<VideoFrameEntry>,
    last_frame: Option<VideoFrameEntry>,
    last_hash: Option<u64>,
    last_luma: Option<[u8; 64]>,
    next_seq: u64,
    pub total_accepted: u64,
    pub total_deduped: u64,
}

impl VideoStreamBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        self.last_frame = None;
        self.last_hash = None;
        self.last_luma = None;
    }

    /// Returns the most recently accepted frame even after `drain_frames` moved it into history.
    pub fn latest_frame(&self) -> Option<&VideoFrameEntry> {
        self.last_frame.as_ref()
    }

    /// Updates `last_frame` from an out-of-band `conversation.item.create` image without queueing.
    pub fn record_external_frame(&mut self, image: RgbImage, timestamp_ms: u64) {
        self.last_hash = Some(fnv1a_64_image(&image));
        self.last_luma = Some(compute_luma_8x8(&image));
        self.last_frame = Some(VideoFrameEntry {
            image,
            timestamp_ms,
            note: None,
        });
    }

    /// Pushes one decoded RGB frame, skipping static/duplicate frames when enabled.
    #[cfg(test)]
    pub fn push_frame(
        &mut self,
        image: RgbImage,
        timestamp_ms: u64,
        cfg: &VideoStreamConfig,
    ) -> FrameIngestOutcome {
        self.push_frame_with_note(image, timestamp_ms, None, cfg)
    }

    /// Pushes one decoded RGB frame with optional app/context note, skipping duplicates.
    pub fn push_frame_with_note(
        &mut self,
        image: RgbImage,
        timestamp_ms: u64,
        note: Option<String>,
        cfg: &VideoStreamConfig,
    ) -> FrameIngestOutcome {
        let content_hash = fnv1a_64_image(&image);
        let luma_8x8 = compute_luma_8x8(&image);
        let luma_delta = self
            .last_luma
            .as_ref()
            .map_or(255.0, |prev| mean_luma_delta(prev, &luma_8x8));

        let max_cell = self
            .last_luma
            .as_ref()
            .map_or(255u8, |prev| max_luma_cell_delta(prev, &luma_8x8));
        let luma_static = cfg.dedup_l1_threshold > 0.0
            && luma_delta <= cfg.dedup_l1_threshold
            && max_cell <= DEFAULT_VIDEO_DEDUP_MAX_CELL_DELTA;
        if cfg.dedup_enabled && (self.last_hash == Some(content_hash) || luma_static) {
            self.total_deduped = self.total_deduped.saturating_add(1);
            return FrameIngestOutcome::SkippedDuplicate {
                content_hash,
                buffered_frames: self.pending.len(),
                luma_delta,
            };
        }

        let max_frames = cfg.max_frames.max(1);
        while self.pending.len() >= max_frames {
            self.pending.pop_front();
        }
        self.next_seq = self.next_seq.saturating_add(1);
        let seq = self.next_seq;
        self.last_hash = Some(content_hash);
        self.last_luma = Some(luma_8x8);
        self.total_accepted = self.total_accepted.saturating_add(1);
        let entry = VideoFrameEntry {
            image,
            timestamp_ms,
            note,
        };
        self.last_frame = Some(entry.clone());
        self.pending.push_back(entry);
        FrameIngestOutcome::Accepted {
            seq,
            content_hash,
            buffered_frames: self.pending.len(),
            luma_delta,
        }
    }

    /// Drains pending buffered frames as discrete timestamped `DecodedMedia::Image` keyframes
    /// so `temporal_patch_size=2` never blends/drops odd frames and every frame hits
    /// `VisionEmbedCache` independently.
    pub fn drain_frames(&mut self, bounds: VisionPixelBounds) -> Vec<(u64, DecodedMedia)> {
        self.drain_frames_with_note(bounds).0
    }

    /// Drains pending frames plus the newest non-empty frame note (e.g. frontmost app).
    pub fn drain_frames_with_note(
        &mut self,
        bounds: VisionPixelBounds,
    ) -> (Vec<(u64, DecodedMedia)>, Option<String>) {
        let mut latest_note: Option<String> = None;
        let mut out = Vec::with_capacity(self.pending.len());
        for e in self.pending.drain(..) {
            if let Some(n) = e.note
                && !n.trim().is_empty()
            {
                latest_note = Some(n);
            }
            out.push((
                e.timestamp_ms,
                DecodedMedia::Image {
                    image: e.image,
                    bounds,
                },
            ));
        }
        (out, latest_note)
    }
}

/// Decodes a raw base64 or `data:image/...;base64,...` frame payload into an `RgbImage`.
pub fn decode_realtime_image_payload(
    raw_or_data_url: &str,
    transparency: Transparency,
) -> Result<RgbImage> {
    let trimmed = raw_or_data_url.trim();
    if trimmed.is_empty() {
        bail!("empty image payload");
    }
    let bytes = if trimmed.starts_with("data:") {
        let (_mime, bytes) =
            decode_base64_data_url(trimmed).context("failed to decode data URL image frame")?;
        bytes
    } else {
        let est = (trimmed.len() / 4).saturating_mul(3).saturating_add(3);
        if est > MAX_REALTIME_FRAME_BYTES {
            bail!("encoded frame ({est} bytes) exceeds {MAX_REALTIME_FRAME_BYTES}-byte limit");
        }
        if trimmed.bytes().any(|b| b.is_ascii_whitespace()) {
            let cleaned: Vec<u8> = trimmed
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .collect();
            base64::engine::general_purpose::STANDARD
                .decode(&cleaned)
                .context("failed to decode base64 image frame")?
        } else {
            base64::engine::general_purpose::STANDARD
                .decode(trimmed)
                .context("failed to decode base64 image frame")?
        }
    };
    if bytes.len() > MAX_REALTIME_FRAME_BYTES {
        bail!(
            "decoded frame payload ({} bytes) exceeds {MAX_REALTIME_FRAME_BYTES}-byte limit",
            bytes.len()
        );
    }
    decode_image_bytes(&bytes, None, transparency).context("failed to decode realtime image bytes")
}

/// Decodes and pre-resizes a realtime frame on arrival (off the response critical path)
/// so every subsequent turn reuses the exact target grid with zero CPU resize overhead.
pub fn decode_and_presize_realtime_frame(
    payload: &str,
    meta: VisionModelMetadata,
    bounds: VisionPixelBounds,
) -> Result<RgbImage> {
    let img = decode_realtime_image_payload(payload, meta.arch.transparency())?;
    if meta.arch != VisionArch::QwenVl {
        return Ok(img);
    }
    let eff = bounds.apply_to(&meta)?;
    let g = smart_resize_grid(
        img.height,
        img.width,
        eff.patch_size,
        eff.merge_size,
        eff.min_pixels,
        eff.max_pixels,
    )?;
    if img.height == g.height && img.width == g.width {
        Ok(img)
    } else {
        resize_rgb_bilinear(&img, g.height, g.width)
    }
}

/// VAD transition event emitted when server-side VAD is active on incoming audio chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadTransition {
    None,
    SpeechStarted,
    SpeechStopped,
    /// Short transient spike below minimum speech duration: closed without committing.
    SpeechDiscarded,
}

/// Bounded PCM16 16 kHz mono audio stream buffer with RMS energy VAD & Log-Mel extraction.
#[derive(Debug, Default)]
pub struct AudioStreamBuffer {
    pcm16_bytes: Vec<u8>,
    pre_roll: VecDeque<u8>,
    onset_bytes: Vec<u8>,
    onset_ms: u64,
    in_speech: bool,
    silence_ms: u64,
    speech_ms: u64,
    trailing_silence_bytes: usize,
    sample_rate: u32,
}

impl AudioStreamBuffer {
    pub fn new() -> Self {
        Self {
            pcm16_bytes: Vec::new(),
            pre_roll: VecDeque::new(),
            onset_bytes: Vec::new(),
            onset_ms: 0,
            in_speech: false,
            silence_ms: 0,
            speech_ms: 0,
            trailing_silence_bytes: 0,
            sample_rate: DEFAULT_AUDIO_SAMPLE_RATE,
        }
    }

    pub fn set_sample_rate(&mut self, sr: u32) {
        if (8_000..=48_000).contains(&sr) {
            self.sample_rate = sr;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.pcm16_bytes.is_empty()
    }

    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn voiced_ms(&self) -> u64 {
        self.speech_ms
    }

    pub fn clear(&mut self) {
        self.pcm16_bytes.clear();
        self.pre_roll.clear();
        self.onset_bytes.clear();
        self.onset_ms = 0;
        self.in_speech = false;
        self.silence_ms = 0;
        self.speech_ms = 0;
        self.trailing_silence_bytes = 0;
    }

    /// Appends a base64 PCM16 s16le (or WAV) chunk and evaluates optional server-side VAD.
    pub fn append_base64_chunk(
        &mut self,
        b64: &str,
        vad: Option<&TurnDetectionConfig>,
    ) -> Result<(f32, VadTransition)> {
        let trimmed = b64.trim();
        let bytes = if trimmed.bytes().any(|b| b.is_ascii_whitespace()) {
            let cleaned: Vec<u8> = trimmed
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .collect();
            base64::engine::general_purpose::STANDARD
                .decode(&cleaned)
                .context("failed to decode base64 audio chunk")?
        } else {
            base64::engine::general_purpose::STANDARD
                .decode(trimmed)
                .context("failed to decode base64 audio chunk")?
        };
        let rms = compute_pcm16_rms(&bytes);
        let samples = bytes.len() / PCM16_BYTES_PER_SAMPLE;
        let chunk_ms = if self.sample_rate > 0 {
            ((samples as u64) * 1000) / u64::from(self.sample_rate)
        } else {
            0
        };

        let Some(cfg) = vad.filter(|c| c.kind.eq_ignore_ascii_case("server_vad")) else {
            if self.pcm16_bytes.len().saturating_add(bytes.len()) > MAX_AUDIO_BYTES {
                bail!("audio buffer exceeds {MAX_AUDIO_BYTES}-byte limit");
            }
            self.pcm16_bytes.extend_from_slice(&bytes);
            return Ok((rms, VadTransition::None));
        };

        let rms_threshold = crate::realtime_types::map_vad_threshold_to_rms(cfg.threshold);
        if !self.in_speech {
            if rms >= rms_threshold {
                self.onset_bytes.extend_from_slice(&bytes);
                self.onset_ms = self.onset_ms.saturating_add(chunk_ms.max(10));
                if self.onset_ms < MIN_VAD_SPEECH_MS {
                    return Ok((rms, VadTransition::None));
                }
                let pre_len = self.pre_roll.len() & !1;
                if pre_len > 0 {
                    self.pcm16_bytes.reserve(pre_len + self.onset_bytes.len());
                    for b in self.pre_roll.drain(..pre_len) {
                        self.pcm16_bytes.push(b);
                    }
                }
                self.pre_roll.clear();
                self.pcm16_bytes.append(&mut self.onset_bytes);
                self.in_speech = true;
                self.silence_ms = 0;
                self.speech_ms = self.onset_ms;
                self.onset_ms = 0;
                self.trailing_silence_bytes = 0;
                return Ok((rms, VadTransition::SpeechStarted));
            }
            let prefix_bytes = ((cfg
                .prefix_padding_ms
                .saturating_mul(u64::from(self.sample_rate))
                .saturating_mul(PCM16_BYTES_PER_SAMPLE as u64))
                / 1000) as usize
                & !1;
            if !self.onset_bytes.is_empty() {
                if prefix_bytes > 0 {
                    self.pre_roll.extend(self.onset_bytes.drain(..));
                } else {
                    self.onset_bytes.clear();
                }
                self.onset_ms = 0;
            }
            if prefix_bytes > 0 {
                self.pre_roll.extend(&bytes);
                let excess = self.pre_roll.len().saturating_sub(prefix_bytes);
                let drop_n = (excess + 1) & !1;
                let drop_clamped = drop_n.min(self.pre_roll.len());
                self.pre_roll.drain(..drop_clamped);
            }
            return Ok((rms, VadTransition::None));
        }

        if self.pcm16_bytes.len().saturating_add(bytes.len()) > MAX_AUDIO_BYTES {
            self.in_speech = false;
            self.silence_ms = 0;
            self.speech_ms = 0;
            self.trailing_silence_bytes = 0;
            return Ok((rms, VadTransition::SpeechStopped));
        }
        self.pcm16_bytes.extend_from_slice(&bytes);
        if rms >= rms_threshold {
            self.silence_ms = 0;
            self.trailing_silence_bytes = 0;
            self.speech_ms = self.speech_ms.saturating_add(chunk_ms.max(10));
            return Ok((rms, VadTransition::None));
        }
        self.silence_ms = self.silence_ms.saturating_add(chunk_ms.max(10));
        self.trailing_silence_bytes = self.trailing_silence_bytes.saturating_add(bytes.len());
        if self.silence_ms >= cfg.silence_duration_ms {
            self.in_speech = false;
            self.silence_ms = 0;
            let voiced_ms = self.speech_ms;
            let tail_bytes = self.trailing_silence_bytes;
            self.speech_ms = 0;
            self.trailing_silence_bytes = 0;
            if voiced_ms < MIN_VAD_SPEECH_MS {
                self.pcm16_bytes.clear();
                return Ok((rms, VadTransition::SpeechDiscarded));
            }
            let max_tail = ((MAX_VAD_TAIL_SILENCE_MS
                .saturating_mul(u64::from(self.sample_rate))
                .saturating_mul(PCM16_BYTES_PER_SAMPLE as u64))
                / 1000) as usize
                & !1;
            if tail_bytes > max_tail {
                let drop_n = (tail_bytes - max_tail) & !1;
                let keep = self.pcm16_bytes.len().saturating_sub(drop_n);
                self.pcm16_bytes.truncate(keep);
            }
            return Ok((rms, VadTransition::SpeechStopped));
        }
        Ok((rms, VadTransition::None))
    }

    /// Drains buffered audio, extracts Whisper-128 Log-Mel features, and returns RIFF WAV bytes.
    pub fn commit_log_mel_with_wav(&mut self) -> Result<(AudioFeatures, Vec<u8>)> {
        if self.pcm16_bytes.is_empty() {
            bail!("input audio buffer is empty");
        }
        let raw = std::mem::take(&mut self.pcm16_bytes);
        self.in_speech = false;
        self.silence_ms = 0;
        self.speech_ms = 0;
        self.trailing_silence_bytes = 0;
        self.pre_roll.clear();
        let mel_cfg = AudioMelConfig::whisper_128();
        let is_wav = raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE";
        let (decoded, wav_bytes) = if is_wav {
            let dec = decode_wav_mono_f32_to_rate(&raw, mel_cfg.sample_rate)
                .context("failed to decode committed WAV audio")?;
            (dec, raw)
        } else {
            let sr = self.sample_rate.max(1);
            let wav = crate::realtime_audio::encode_pcm16_as_wav(&raw, sr);
            let dec = if sr != mel_cfg.sample_rate {
                decode_wav_mono_f32_to_rate(&wav, mel_cfg.sample_rate)
                    .context("failed to resample committed PCM16 audio")?
            } else {
                let n_samples = raw.len() / PCM16_BYTES_PER_SAMPLE;
                let mut samples = Vec::with_capacity(n_samples);
                for chunk in raw.chunks_exact(PCM16_BYTES_PER_SAMPLE) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                    samples.push(f32::from(s) / 32_768.0);
                }
                DecodedAudio {
                    duration_secs: (samples.len() as f64) / f64::from(sr),
                    samples,
                    sample_rate: sr,
                    source_sample_rate: sr,
                    source_channels: 1,
                }
            };
            (dec, wav)
        };
        let feat = extract_log_mel_spectrogram(&decoded, &mel_cfg)
            .context("failed to extract log-mel spectrogram from committed audio")?;
        Ok((feat, wav_bytes))
    }

    #[cfg(test)]
    pub fn commit_log_mel(&mut self) -> Result<AudioFeatures> {
        self.commit_log_mel_with_wav().map(|(f, _)| f)
    }
}

/// Computes normalized RMS amplitude in `[0.0, 1.0]` over little-endian PCM16 samples.
pub fn compute_pcm16_rms(pcm16_le: &[u8]) -> f32 {
    let n = pcm16_le.len() / PCM16_BYTES_PER_SAMPLE;
    if n == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for chunk in pcm16_le.chunks_exact(PCM16_BYTES_PER_SAMPLE) {
        let s = f64::from(i16::from_le_bytes([chunk[0], chunk[1]])) / 32_768.0;
        sum_sq += s * s;
    }
    (sum_sq / (n as f64)).sqrt() as f32
}

/// Builds the JSON acknowledgement event for an ingested or deduplicated realtime video frame.
pub fn ev_frame_outcome(
    accepted: bool,
    seq: Option<u64>,
    content_hash: u64,
    buffered_frames: usize,
    luma_delta: f32,
) -> serde_json::Value {
    if accepted {
        serde_json::json!({
            "type": "input_video_frame.accepted",
            "seq": seq.unwrap_or(0),
            "content_hash": format!("{content_hash:#018x}"),
            "buffered_frames": buffered_frames,
            "luma_delta": luma_delta,
        })
    } else {
        serde_json::json!({
            "type": "input_video_frame.skipped",
            "reason": "static_duplicate",
            "content_hash": format!("{content_hash:#018x}"),
            "buffered_frames": buffered_frames,
            "luma_delta": luma_delta,
        })
    }
}

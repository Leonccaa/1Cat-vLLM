// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — Unit tests for Omni realtime video-frame dedup, audio VAD, and protocol wiring.

use base64::Engine as _;
use onecat_vision::{RgbImage, VisionArch, VisionModelMetadata};
use serde_json::json;

use crate::realtime_types::{
    RealtimeSessionConfig, TurnDetectionConfig, VideoStreamConfig, normalize_realtime_tools,
};
use crate::realtime_video::{
    AudioStreamBuffer, FrameIngestOutcome, VadTransition, VideoStreamBuffer, compute_luma_8x8,
    compute_pcm16_rms, decode_and_presize_realtime_frame, mean_luma_delta,
};
use crate::vision_input::{DecodedMedia, VisionPixelBounds};

#[test]
fn video_stream_buffer_dedups_static_and_bounds_ring() {
    let mut buf = VideoStreamBuffer::new();
    let cfg = VideoStreamConfig {
        max_frames: 3,
        dedup_enabled: true,
        dedup_l1_threshold: 2.0,
        min_pixels: None,
        max_pixels: Some(360_000),
    };

    let f1 = RgbImage::solid(64, 64, [20, 20, 20]).expect("solid frame 1");
    let f1_dup = RgbImage::solid(64, 64, [21, 21, 21]).expect("near-dup frame");
    let f2 = RgbImage::solid(64, 64, [90, 90, 90]).expect("frame 2");
    let f3 = RgbImage::solid(64, 64, [160, 160, 160]).expect("frame 3");
    let f4 = RgbImage::solid(64, 64, [230, 230, 230]).expect("frame 4");

    assert!(matches!(
        buf.push_frame(f1, 100, &cfg),
        FrameIngestOutcome::Accepted {
            seq: 1,
            buffered_frames: 1,
            ..
        }
    ));
    assert!(matches!(
        buf.push_frame(f1_dup, 200, &cfg),
        FrameIngestOutcome::SkippedDuplicate {
            buffered_frames: 1,
            ..
        }
    ));
    assert!(matches!(
        buf.push_frame(f2, 300, &cfg),
        FrameIngestOutcome::Accepted {
            seq: 2,
            buffered_frames: 2,
            ..
        }
    ));
    assert!(matches!(
        buf.push_frame(f3, 400, &cfg),
        FrameIngestOutcome::Accepted {
            seq: 3,
            buffered_frames: 3,
            ..
        }
    ));
    // Ring cap of 3 evicts the oldest frame cleanly.
    assert!(matches!(
        buf.push_frame(f4, 500, &cfg),
        FrameIngestOutcome::Accepted {
            seq: 4,
            buffered_frames: 3,
            ..
        }
    ));
    assert_eq!(buf.total_accepted, 4);
    assert_eq!(buf.total_deduped, 1);

    let frames = buf.drain_frames(VisionPixelBounds::default());
    assert_eq!(frames.len(), 3);
    assert!(
        frames
            .iter()
            .all(|(_, m)| matches!(m, DecodedMedia::Image { .. }))
    );
    assert_eq!(buf.pending_len(), 0);
}

#[test]
fn luma_fingerprint_detects_scene_change() {
    let dark = RgbImage::solid(64, 64, [10, 10, 10]).expect("dark");
    let bright = RgbImage::solid(64, 64, [220, 220, 220]).expect("bright");
    let d = mean_luma_delta(&compute_luma_8x8(&dark), &compute_luma_8x8(&bright));
    assert!(d > 200.0, "expected large luma delta, got {d}");
}

#[test]
fn audio_stream_vad_and_log_mel_extraction() {
    let mut abuf = AudioStreamBuffer::new();
    let vad = TurnDetectionConfig {
        kind: "server_vad".to_string(),
        threshold: 0.05,
        silence_duration_ms: 200,
        prefix_padding_ms: 100,
        create_response: true,
        interrupt_response: true,
    };

    // 100 ms of silence (1600 samples of 0)
    let silent = vec![0u8; 1600 * 2];
    let silent_b64 = base64::engine::general_purpose::STANDARD.encode(&silent);
    let (rms0, t0) = abuf
        .append_base64_chunk(&silent_b64, Some(&vad))
        .expect("append silence");
    assert!(rms0 < 0.001);
    assert_eq!(t0, VadTransition::None);

    // 200 ms of loud 440 Hz sine wave -> SpeechStarted
    let mut loud = Vec::with_capacity(3200 * 2);
    for i in 0..3200usize {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0;
        let s = (phase.sin() * 16_000.0) as i16;
        loud.extend_from_slice(&s.to_le_bytes());
    }
    assert!(compute_pcm16_rms(&loud) > 0.2);
    let loud_b64 = base64::engine::general_purpose::STANDARD.encode(&loud);
    let (_rms1, t1) = abuf
        .append_base64_chunk(&loud_b64, Some(&vad))
        .expect("append loud");
    assert_eq!(t1, VadTransition::SpeechStarted);

    // 250 ms of silence -> SpeechStopped
    let trail = vec![0u8; 4000 * 2];
    let trail_b64 = base64::engine::general_purpose::STANDARD.encode(&trail);
    let (_rms2, t2) = abuf
        .append_base64_chunk(&trail_b64, Some(&vad))
        .expect("append trailing silence");
    assert_eq!(t2, VadTransition::SpeechStopped);

    let feat = abuf.commit_log_mel().expect("extract log-mel");
    assert_eq!(feat.num_mel_bins, 128);
    assert!(feat.num_frames > 0);
    assert!(feat.duration_secs > 0.5);
    assert!(abuf.is_empty());
}

#[test]
fn realtime_session_patch_normalizes_flat_and_nested_tools() {
    let mut cfg = RealtimeSessionConfig::new("Qwen4-35B-A3B".to_string());
    assert!(!cfg.enable_thinking);
    cfg.apply_patch(&json!({
        "instructions": "You control the desktop.",
        "tools": [
            {
                "type": "function",
                "name": "click",
                "description": "Click a coordinate",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}
            },
            {
                "type": "function",
                "function": {
                    "name": "type_text",
                    "description": "Type text",
                    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}
                }
            }
        ],
        "video_max_frames": 8,
        "enable_thinking": false
    }));
    assert_eq!(cfg.tools.len(), 2);
    assert_eq!(cfg.tools[0]["function"]["name"], "click");
    assert_eq!(cfg.tools[1]["function"]["name"], "type_text");
    assert_eq!(cfg.video.max_frames, 8);

    let norm = normalize_realtime_tools(&cfg.tools);
    assert_eq!(norm.len(), 2);
}

#[test]
fn audio_wav_packing_and_clause_splitting() {
    use crate::realtime_audio::{encode_pcm16_as_wav, extract_speakable_clause};

    let pcm = vec![0u8; 3200];
    let wav = encode_pcm16_as_wav(&pcm, 16_000);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), 44 + 3200);

    let mut buf = "七加五等于十二。接下来我帮你打开浏览器".to_string();
    let c1 = extract_speakable_clause(&mut buf, false).expect("first sentence");
    assert_eq!(c1, "七加五等于十二。");
    assert_eq!(extract_speakable_clause(&mut buf, false), None);
    let c2 = extract_speakable_clause(&mut buf, true).expect("flush tail");
    assert_eq!(c2, "接下来我帮你打开浏览器");
}

#[test]
fn audio_stream_continuous_idle_silence_and_preroll() {
    let mut abuf = AudioStreamBuffer::new();
    let vad = TurnDetectionConfig {
        kind: "server_vad".to_string(),
        threshold: 0.015,
        silence_duration_ms: 400,
        prefix_padding_ms: 300,
        create_response: true,
        interrupt_response: true,
    };

    // Stream 10 seconds of 40 ms idle silence (250 chunks): pcm16_bytes must stay empty.
    let chunk_40ms = vec![0u8; 640 * 2];
    let silent_b64 = base64::engine::general_purpose::STANDARD.encode(&chunk_40ms);
    for _ in 0..250 {
        let (_, tr) = abuf
            .append_base64_chunk(&silent_b64, Some(&vad))
            .expect("idle silence chunk");
        assert_eq!(tr, VadTransition::None);
    }
    assert!(
        abuf.is_empty(),
        "idle silence must not accumulate in pcm16_bytes"
    );

    // 200 ms of speech (5 x 40 ms chunks)
    let mut loud = Vec::with_capacity(640 * 2);
    for i in 0..640usize {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0;
        let s = (phase.sin() * 12_000.0) as i16;
        loud.extend_from_slice(&s.to_le_bytes());
    }
    let loud_b64 = base64::engine::general_purpose::STANDARD.encode(&loud);
    // First three 40 ms chunks buffer onset; fourth consecutive 40 ms chunk (160 ms) confirms SpeechStarted.
    for i in 0..3 {
        let (_, tr) = abuf
            .append_base64_chunk(&loud_b64, Some(&vad))
            .expect("speech onset");
        assert_eq!(tr, VadTransition::None, "chunk {i} should stay in onset");
    }
    let (_, tr3) = abuf
        .append_base64_chunk(&loud_b64, Some(&vad))
        .expect("speech 3");
    assert_eq!(tr3, VadTransition::SpeechStarted);
    let (_, tr4) = abuf
        .append_base64_chunk(&loud_b64, Some(&vad))
        .expect("speech 4");
    assert_eq!(tr4, VadTransition::None);

    // 400 ms of trailing silence (10 x 40 ms chunks) -> SpeechStopped, trimmed to <= 250 ms tail.
    let mut stopped = false;
    for _ in 0..10 {
        let (_, tr) = abuf
            .append_base64_chunk(&silent_b64, Some(&vad))
            .expect("trail");
        if tr == VadTransition::SpeechStopped {
            stopped = true;
            break;
        }
    }
    assert!(stopped, "expected SpeechStopped after 400 ms silence");
    let feat = abuf.commit_log_mel().expect("log-mel");
    // 300 ms pre-roll + 200 ms speech + 250 ms tail = 0.75 s (NOT 10+ seconds!).
    assert!(
        feat.duration_secs > 0.65 && feat.duration_secs < 0.90,
        "got {}",
        feat.duration_secs
    );
}

#[test]
fn audio_stream_discards_short_noise_click() {
    let mut abuf = AudioStreamBuffer::new();
    let vad = TurnDetectionConfig {
        kind: "server_vad".to_string(),
        threshold: 0.015,
        silence_duration_ms: 200,
        prefix_padding_ms: 100,
        create_response: true,
        interrupt_response: true,
    };
    let mut click = Vec::with_capacity(640 * 2);
    for i in 0..640usize {
        let s = if i % 2 == 0 { 10_000i16 } else { -10_000i16 };
        click.extend_from_slice(&s.to_le_bytes());
    }
    let click_b64 = base64::engine::general_purpose::STANDARD.encode(&click);
    let silent_b64 = base64::engine::general_purpose::STANDARD.encode(vec![0u8; 640 * 2]);

    let (_, t0) = abuf
        .append_base64_chunk(&click_b64, Some(&vad))
        .expect("click");
    assert_eq!(t0, VadTransition::None);
    for _ in 0..6 {
        let (_, t) = abuf
            .append_base64_chunk(&silent_b64, Some(&vad))
            .expect("silence");
        assert_eq!(t, VadTransition::None);
    }
    assert!(abuf.is_empty());
}

#[test]
fn video_dedup_accepts_localized_ui_change_and_nested_session_patch() {
    let mut buf = VideoStreamBuffer::new();
    let cfg = VideoStreamConfig::default();
    let base = RgbImage::solid(64, 64, [30, 30, 30]).expect("base");
    let mut edited = base.clone();
    // Paint a small bright UI badge covering one 8x8 grid cell (~1.5% of frame).
    for y in 0..8usize {
        for x in 0..8usize {
            let p = (y * 64 + x) * 3;
            edited.data[p] = 240;
            edited.data[p + 1] = 240;
            edited.data[p + 2] = 240;
        }
    }
    assert!(matches!(
        buf.push_frame(base, 1, &cfg),
        FrameIngestOutcome::Accepted { .. }
    ));
    assert!(matches!(
        buf.push_frame(edited, 2, &cfg),
        FrameIngestOutcome::Accepted { .. }
    ));

    let mut scfg = RealtimeSessionConfig::new("Qwen4-35B-A3B".to_string());
    scfg.apply_patch(&json!({
        "output_modalities": ["text"],
        "audio": {
            "input": {
                "turn_detection": {
                    "type": "server_vad",
                    "silence_duration_ms": 350,
                    "interrupt_response": true
                }
            }
        }
    }));
    assert_eq!(scfg.modalities, vec!["text"]);
    let td = scfg.turn_detection.expect("nested turn_detection parsed");
    assert_eq!(td.silence_duration_ms, 350);
    assert!(td.interrupt_response);
}

#[test]
fn vad_ignores_isolated_40ms_click_without_barge_in() {
    let mut abuf = AudioStreamBuffer::new();
    let vad = TurnDetectionConfig {
        kind: "server_vad".to_string(),
        threshold: 0.02,
        silence_duration_ms: 300,
        prefix_padding_ms: 200,
        create_response: true,
        interrupt_response: true,
    };
    let mut click = Vec::with_capacity(640 * 2);
    for i in 0..640usize {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0;
        let s = (phase.sin() * 14_000.0) as i16;
        click.extend_from_slice(&s.to_le_bytes());
    }
    let click_b64 = base64::engine::general_purpose::STANDARD.encode(&click);
    let silent_b64 = base64::engine::general_purpose::STANDARD.encode(vec![0u8; 640 * 2]);

    let (_, tr_click) = abuf
        .append_base64_chunk(&click_b64, Some(&vad))
        .expect("isolated 40 ms click");
    assert_eq!(tr_click, VadTransition::None);
    assert!(!abuf.is_in_speech());

    let (_, tr_after) = abuf
        .append_base64_chunk(&silent_b64, Some(&vad))
        .expect("silence after click");
    assert_eq!(tr_after, VadTransition::None);
    assert!(abuf.is_empty());
}

#[test]
fn openai_and_dashscope_compat_vad_rate_and_delta_type() {
    use crate::realtime_types::{
        ev_text_delta_compat, infer_audio_sample_rate, map_vad_threshold_to_rms,
    };

    // Raw RMS thresholds preserved verbatim; OpenAI 0..1 neural VAD thresholds mapped to RMS.
    assert!((map_vad_threshold_to_rms(0.02) - 0.02).abs() < 1e-6);
    let mapped = map_vad_threshold_to_rms(0.55);
    assert!(
        (0.012..=0.022).contains(&mapped),
        "unexpected mapped rms {mapped}"
    );

    // OpenAI Realtime pcm16 + gpt-4o-mini-transcribe -> 24 kHz; DashScope gummy -> 16 kHz.
    let openai_patch = json!({
        "input_audio_format": "pcm16",
        "input_audio_transcription": {"model": "gpt-4o-mini-transcribe"}
    });
    assert_eq!(infer_audio_sample_rate(&openai_patch), Some(24_000));
    let dash_patch = json!({
        "input_audio_format": "pcm16",
        "input_audio_transcription": {"model": "gummy-realtime-v1"}
    });
    assert_eq!(infer_audio_sample_rate(&dash_patch), Some(16_000));

    let mut cfg = RealtimeSessionConfig::new("Qwen4-35B-A3B".to_string());
    cfg.apply_patch(&dash_patch);
    assert!(cfg.use_legacy_text_delta);
    assert_eq!(
        ev_text_delta_compat("r1", "i1", "ok", cfg.use_legacy_text_delta)["type"],
        "response.text.delta"
    );
    cfg.apply_patch(&openai_patch);
    assert!(!cfg.use_legacy_text_delta);
    assert_eq!(
        ev_text_delta_compat("r1", "i1", "ok", cfg.use_legacy_text_delta)["type"],
        "response.output_text.delta"
    );
}

#[test]
fn realtime_frame_is_turned_upright_and_read_like_the_family_reference() {
    // A 64x32 transparent black PNG with EXIF orientation 6 (a quarter turn), written by Pillow.
    let frame = "iVBORw0KGgoAAAANSUhEUgAAAEAAAAAgCAYAAACinX6EAAAAGmVYSWZNTQAqAAAACAABARIAAwAAAAEABgAAAAAAANZnS2kA\
                 AAAeSURBVHja7cEBDQAAAMKg909tDwcUAAAAAAAAAPBuICAAAbBFbbcAAAAASUVORK5CYII=";
    let decode = |arch| {
        let meta = VisionModelMetadata {
            arch,
            min_pixels: 32 * 32,
            ..VisionModelMetadata::default()
        };
        decode_and_presize_realtime_frame(frame, meta, VisionPixelBounds::default()).unwrap()
    };
    let qwen = decode(VisionArch::QwenVl);
    assert_eq!((qwen.width, qwen.height), (32, 64));
    assert!(qwen.data.iter().all(|&v| v == 255));
    let deepseek = decode(VisionArch::DeepSeekVl);
    assert_eq!((deepseek.width, deepseek.height), (32, 64));
    assert!(deepseek.data.iter().all(|&v| v == 0));
}

#[tokio::test]
async fn p2_4_realtime_turn_admission_enforces_ops_lifecycle_and_force_shutdown() {
    use std::sync::Arc;
    use std::time::Duration;

    use crate::metrics::ServeMetrics;
    use crate::ops_middleware::{OpsState, ServeOpsConfig, wait_for_force_shutdown};
    use crate::realtime_types::{admit_realtime_turn, ev_forced_shutdown};

    let metrics = Arc::new(ServeMetrics::new());
    let cfg = ServeOpsConfig {
        max_queue_depth: 1,
        ..ServeOpsConfig::default()
    };
    let ops = OpsState::new(cfg, Arc::clone(&metrics));

    // 1. Healthy state admits up to `max_queue_depth` and rejects excess with 429 telemetry.
    let guard = admit_realtime_turn(&ops).expect("first turn admitted");
    assert_eq!(ops.inflight(), 1);
    let (code, _) = admit_realtime_turn(&ops).err().expect("expected rejection");
    assert_eq!(code, "rate_limit_exceeded");
    assert_eq!(metrics.rejected_429(), 1);
    drop(guard);
    assert_eq!(ops.inflight(), 0);

    // 2. Sleeping state rejects new turns with `engine_sleeping`.
    ops.set_sleeping(true);
    let (code, _) = admit_realtime_turn(&ops).err().expect("expected rejection");
    assert_eq!(code, "engine_sleeping");
    ops.set_sleeping(false);

    // 3. Engine unavailable rejects new turns with `engine_unavailable`.
    ops.set_engine_unavailable(true);
    let (code, _) = admit_realtime_turn(&ops).err().expect("expected rejection");
    assert_eq!(code, "engine_unavailable");
    ops.set_engine_unavailable(false);

    // 4. Draining rejects new turns with `server_draining`.
    ops.begin_drain();
    let (code, _) = admit_realtime_turn(&ops).err().expect("expected rejection");
    assert_eq!(code, "server_draining");

    // 5. Force shutdown wakes subscribed WebSocket receivers cleanly.
    let mut rx = ops.subscribe_force_shutdown();
    ops.trigger_force_shutdown();
    tokio::time::timeout(Duration::from_secs(1), wait_for_force_shutdown(&mut rx))
        .await
        .expect("force shutdown must wake realtime loop");
    let ev = ev_forced_shutdown();
    assert_eq!(ev["type"], "error");
    assert_eq!(ev["error"]["code"], crate::shutdown_cut::SHUTDOWN_ERR_TYPE);
}

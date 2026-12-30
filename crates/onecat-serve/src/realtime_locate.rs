// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Zero-upload stateless 1-image GUI grounding (`vision.locate`) over /v1/realtime (0 unsafe).

use std::time::Instant;

use axum::extract::ws::{Message, WebSocket};
use serde_json::{Value, json};

use crate::ServeState;
use crate::chat_template::{RenderOptions, TemplateMessage, VISION_PLACEHOLDER};
use crate::realtime_turn::{LiveSession, send_json};
use crate::sampling_defaults::{SamplingInput, build_sampling_params_with_defaults};
use crate::vision_input::{DecodedMedia, VisionPixelBounds, expand_decoded_media_async};

const LOCATE_SYSTEM_PROMPT: &str =
    "You are a pixel-accurate GUI grounding model. Output only `click X Y` on a 0-1000 grid.";
const LOCATE_MAX_TOKENS: usize = 24;

/// Handles `{"type":"vision.locate","request_id":"...","target":"..."}` using the newest
/// pre-resized frame already resident in `session.video_buf` (zero image re-upload and
/// 100% `VisionEmbedCache` reuse), running a clean stateless 1-image grounding call immune
/// to multi-turn coordinate drift.
pub(super) async fn handle_vision_locate(
    state: &ServeState,
    session: &LiveSession,
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    val: &Value,
) -> bool {
    let t0 = Instant::now();
    let request_id = val
        .get("request_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let target = val
        .get("target")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if target.is_empty() {
        return send_locate_result(ws_tx, &request_id, None, "", 0, t0).await;
    }
    let Some(frame) = session.video_buf.latest_frame().cloned() else {
        return send_locate_result(ws_tx, &request_id, None, "no_frame", 0, t0).await;
    };

    let user_prompt = format!(
        "{VISION_PLACEHOLDER}Locate the exact center of: {target}\n\
         Coordinate system: 0-1000 normalized grid (0 0 top-left, 1000 1000 bottom-right).\n\
         Output ONLY one line: `click X Y`, or `not_found` if not visible."
    );
    let msgs = vec![
        TemplateMessage::simple("system", LOCATE_SYSTEM_PROMPT.to_string()),
        TemplateMessage::simple("user", user_prompt),
    ];
    let rendered = match state.chat_renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            reasoning_effort: None,
            tools: None,
            extra_kwargs: None,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(session_id = %session.session_id, error = %e, "vision.locate render failed");
            return send_locate_result(ws_tx, &request_id, None, "render_failed", 0, t0).await;
        }
    };
    let bounds = VisionPixelBounds {
        min_pixels: session.cfg.video.min_pixels,
        max_pixels: session.cfg.video.max_pixels,
    };
    let media = vec![DecodedMedia::Image {
        image: frame.image,
        bounds,
    }];
    let prep = match expand_decoded_media_async(state, media, &rendered.text, bounds).await {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(session_id = %session.session_id, error = %e, "vision.locate media expand failed");
            return send_locate_result(ws_tx, &request_id, None, "expand_failed", 0, t0).await;
        }
    };

    let sampling = build_sampling_params_with_defaults(
        &state.default_sampling,
        SamplingInput {
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            max_tokens: LOCATE_MAX_TOKENS,
            stop_strings: vec!["\n".to_string()],
            seed: None,
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            min_p: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            n: Some(1),
            session_id: crate::sampling_defaults::hash_session_key(Some(&session.session_id)),
        },
    );
    let mrope = (!prep.mrope_positions.is_empty()).then_some(prep.mrope_positions);
    let mut handles = state.engine.submit_choices_with_lora(
        prep.prompt_tokens,
        prep.vision_images,
        mrope,
        prep.mrope_position_delta,
        None,
        vec![(sampling, None)],
    );
    let Some(mut handle) = handles.pop() else {
        return send_locate_result(ws_tx, &request_id, None, "submit_failed", 0, t0).await;
    };

    let mut raw = String::new();
    let mut cached_tokens = 0usize;
    while let Some(tok) = handle.next_token().await {
        if tok.cached_tokens > cached_tokens {
            cached_tokens = tok.cached_tokens;
        }
        if !tok.text_delta.is_empty() {
            raw.push_str(&tok.text_delta);
        }
        if tok.finish_reason.is_some() {
            break;
        }
    }
    let pt = parse_norm1000_point(&raw);
    tracing::info!(
        session_id = %session.session_id,
        target,
        raw = raw.trim(),
        found = pt.is_some(),
        cached_tokens,
        elapsed_ms = format!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
        "realtime vision.locate completed"
    );
    send_locate_result(ws_tx, &request_id, pt, raw.trim(), cached_tokens, t0).await
}

async fn send_locate_result(
    ws_tx: &mut futures::stream::SplitSink<WebSocket, Message>,
    request_id: &str,
    pt: Option<(u32, u32)>,
    raw: &str,
    cached_tokens: usize,
    t0: Instant,
) -> bool {
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let payload = match pt {
        Some((x, y)) => json!({
            "type": "vision.locate.done",
            "request_id": request_id,
            "found": true,
            "x": x,
            "y": y,
            "raw": raw,
            "cached_tokens": cached_tokens,
            "elapsed_ms": elapsed_ms,
        }),
        None => json!({
            "type": "vision.locate.done",
            "request_id": request_id,
            "found": false,
            "raw": raw,
            "cached_tokens": cached_tokens,
            "elapsed_ms": elapsed_ms,
        }),
    };
    send_json(ws_tx, &payload).await
}

/// Parses a `0..=1000` coordinate pair from outputs like `click 69 303`, `click [731, 69]`,
/// or `(150, 185)`, returning `None` for `not_found` or out-of-range numbers.
pub(crate) fn parse_norm1000_point(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.to_ascii_lowercase().contains("not_found") {
        return None;
    }
    let mut nums = Vec::with_capacity(2);
    let mut cur = String::new();
    for ch in trimmed.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<u32>() {
                nums.push(v);
                if nums.len() == 2 {
                    break;
                }
            }
            cur.clear();
        }
    }
    if nums.len() < 2
        && !cur.is_empty()
        && let Ok(v) = cur.parse::<u32>()
    {
        nums.push(v);
    }
    if nums.len() == 2 && nums[0] <= 1000 && nums[1] <= 1000 {
        Some((nums[0], nums[1]))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::parse_norm1000_point;

    #[test]
    fn parses_standard_and_bracketed_norm1000_coords() {
        assert_eq!(parse_norm1000_point("click 69 303"), Some((69, 303)));
        assert_eq!(parse_norm1000_point("`click [731, 69]`"), Some((731, 69)));
        assert_eq!(parse_norm1000_point("(150, 185)"), Some((150, 185)));
        assert_eq!(parse_norm1000_point("not_found"), None);
        assert_eq!(parse_norm1000_point("click 1280 400"), None);
        assert_eq!(parse_norm1000_point(""), None);
    }
}

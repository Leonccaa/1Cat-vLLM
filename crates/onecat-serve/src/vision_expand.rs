// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Pure multimodal placeholder splitting, content-hash salting,
// DeepSeek-V4.1 / Qwen-VL / SigLIP grid planning, and span expansion helpers (0 unsafe).

use std::borrow::Cow;
use std::sync::Arc;

use anyhow::{Context, Result};
use onecat_engine::VisionImageInput;
use onecat_vision::deepseek_vit::plan_deepseek_v41_grid;
use onecat_vision::{
    PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID, PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID,
    PIXTRAL_DEFAULT_MAX_IMAGE_EDGE, RgbImage, VisionArch, VisionModelMetadata, fnv1a_64_image,
    plan_pixtral_grid, resize_rgb_bicubic, smart_resize_grid,
};
use serde_json::Value;

use crate::chat_template::TemplateMessage;
use crate::text_scan::find_first;

use super::vision_cache::PreparedPicture;
use super::{AUDIO_PLACEHOLDER, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER};

const MEDIA_ESC_PREFIX: char = '\u{FDD0}';
const MEDIA_ESC_LITERAL_PREFIX: &str = "\u{FDD0}\u{FDD2}";
const MEDIA_ESC_VISION: &str = "\u{FDD0}I\u{FDD1}";
const MEDIA_ESC_VIDEO: &str = "\u{FDD0}V\u{FDD1}";
const MEDIA_ESC_AUDIO: &str = "\u{FDD0}A\u{FDD1}";

const CTRL_ESC_PREFIX: char = '\u{FDD3}';
const CTRL_ESC_LITERAL: &str = "\u{FDD3}\u{FDD5}";
const CTRL_ESC_OPEN: &str = "\u{FDD3}\u{FDD6}";
const CTRL_ESC_CLOSE: &str = "\u{FDD4}";

/// Literal multimodal placeholder tokens that must never tokenize as raw image/video/audio
/// special IDs when appearing in plain text (real spans are injected explicitly by
/// `push_vision_span` / `push_pixtral_grid_span`).
const MEDIA_SPECIAL_TOKENS: &[&str] = &[
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|image_soft_token|>",
    "<|audio_soft_token|>",
    "<|video_soft_token|>",
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
];

/// Chat control tokens that must remain ordinary text when typed literally by a user or tool
/// output, instead of splitting roles or terminating generation early.
const USER_CONTROL_TOKENS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot|>",
    "<|eom|>",
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
    "<|end_message|>",
    "<|message_model|>",
    "[INST]",
    "[/INST]",
];

pub(crate) fn has_user_control_tokens(messages: &[TemplateMessage]) -> bool {
    messages.iter().any(|m| {
        matches!(m.role.as_str(), "user" | "tool")
            && (m.content.contains(CTRL_ESC_PREFIX)
                || find_first(&m.content, USER_CONTROL_TOKENS).is_some())
    })
}

pub(crate) fn escape_user_control_tokens_in_place(messages: &mut [TemplateMessage]) {
    for msg in messages {
        if !matches!(msg.role.as_str(), "user" | "tool") {
            continue;
        }
        if !msg.content.contains(CTRL_ESC_PREFIX)
            && find_first(&msg.content, USER_CONTROL_TOKENS).is_none()
        {
            continue;
        }
        let base = if msg.content.contains(CTRL_ESC_PREFIX) {
            Cow::Owned(msg.content.replace(CTRL_ESC_PREFIX, CTRL_ESC_LITERAL))
        } else {
            Cow::Borrowed(msg.content.as_str())
        };
        let mut out = String::with_capacity(base.len() + 16);
        let mut rest = base.as_ref();
        while let Some((pos, tok)) = find_first(rest, USER_CONTROL_TOKENS) {
            out.push_str(&rest[..pos]);
            out.push_str(CTRL_ESC_OPEN);
            out.push_str(tok);
            out.push_str(CTRL_ESC_CLOSE);
            rest = &rest[pos + tok.len()..];
        }
        out.push_str(rest);
        msg.content = out;
    }
}

fn encode_normal_without_media_specials<FN, FO>(
    text: &str,
    encode_normal: &mut FN,
    encode_ordinary: &mut FO,
    out: &mut Vec<i32>,
) -> Result<()>
where
    FN: FnMut(&str) -> Result<Vec<i32>>,
    FO: FnMut(&str) -> Result<Vec<i32>>,
{
    let mut rest = text;
    while let Some((pos, tok)) = find_first(rest, MEDIA_SPECIAL_TOKENS) {
        if pos > 0 {
            out.extend(encode_normal(&rest[..pos])?);
        }
        out.extend(encode_ordinary(tok)?);
        rest = &rest[pos + tok.len()..];
    }
    if !rest.is_empty() {
        out.extend(encode_normal(rest)?);
    }
    Ok(())
}

/// Tokenizes rendered chat text while keeping literal multimodal placeholder tokens and
/// escaped user/tool control tokens strictly as ordinary text (never raw special IDs).
pub(crate) fn encode_rendered_text_safe_with<FN, FO>(
    text: &str,
    mut encode_normal: FN,
    mut encode_ordinary: FO,
) -> Result<Vec<i32>>
where
    FN: FnMut(&str) -> Result<Vec<i32>>,
    FO: FnMut(&str) -> Result<Vec<i32>>,
{
    if !text.contains(CTRL_ESC_PREFIX) && find_first(text, MEDIA_SPECIAL_TOKENS).is_none() {
        return encode_normal(text);
    }
    let mut out = Vec::new();
    let mut normal_buf = String::new();
    let mut rest = text;
    while let Some(pos) = rest.find(CTRL_ESC_PREFIX) {
        normal_buf.push_str(&rest[..pos]);
        let after = &rest[pos..];
        if let Some(tail) = after.strip_prefix(CTRL_ESC_LITERAL) {
            normal_buf.push(CTRL_ESC_PREFIX);
            rest = tail;
        } else if let Some(tail) = after.strip_prefix(CTRL_ESC_OPEN) {
            if !normal_buf.is_empty() {
                encode_normal_without_media_specials(
                    &normal_buf,
                    &mut encode_normal,
                    &mut encode_ordinary,
                    &mut out,
                )?;
                normal_buf.clear();
            }
            if let Some(end) = tail.find(CTRL_ESC_CLOSE) {
                let inner = tail[..end].replace(CTRL_ESC_LITERAL, "\u{FDD3}");
                if !inner.is_empty() {
                    out.extend(encode_ordinary(&inner)?);
                }
                rest = &tail[end + CTRL_ESC_CLOSE.len()..];
            } else {
                let inner = tail.replace(CTRL_ESC_LITERAL, "\u{FDD3}");
                if !inner.is_empty() {
                    out.extend(encode_ordinary(&inner)?);
                }
                rest = "";
            }
        } else {
            normal_buf.push(CTRL_ESC_PREFIX);
            rest = &after[CTRL_ESC_PREFIX.len_utf8()..];
        }
    }
    normal_buf.push_str(rest);
    if !normal_buf.is_empty() {
        encode_normal_without_media_specials(
            &normal_buf,
            &mut encode_normal,
            &mut encode_ordinary,
            &mut out,
        )?;
    }
    Ok(out)
}

pub(crate) fn encode_rendered_text_safe(
    engine: &onecat_engine::OnecatEngine,
    text: &str,
    apply_format_prompt: bool,
) -> Result<Vec<i32>> {
    let formatted = if apply_format_prompt {
        engine.model_config().family.format_prompt(text)
    } else {
        Cow::Borrowed(text)
    };
    encode_rendered_text_safe_with(
        formatted.as_ref(),
        |s| engine.encode_raw(s),
        |s| engine.encode_ordinary(s),
    )
}

/// Escapes any literal media placeholder strings (or the internal sentinel prefix) in plain text
/// so structured multimodal expansion splits ONLY on real media blocks (#2136).
pub(crate) fn escape_literal_media_placeholders(text: &str) -> Cow<'_, str> {
    if !text.contains(MEDIA_ESC_PREFIX)
        && !text.contains(VISION_PLACEHOLDER)
        && !text.contains(VIDEO_PLACEHOLDER)
        && !text.contains(AUDIO_PLACEHOLDER)
    {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        text.replace(MEDIA_ESC_PREFIX, MEDIA_ESC_LITERAL_PREFIX)
            .replace(VISION_PLACEHOLDER, MEDIA_ESC_VISION)
            .replace(VIDEO_PLACEHOLDER, MEDIA_ESC_VIDEO)
            .replace(AUDIO_PLACEHOLDER, MEDIA_ESC_AUDIO),
    )
}

/// Restores any literal media placeholders previously escaped by
/// [`escape_literal_media_placeholders`] immediately before text tokenization.
pub(crate) fn unescape_literal_media_placeholders(text: &str) -> Cow<'_, str> {
    if !text.contains(MEDIA_ESC_PREFIX) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        text.replace(MEDIA_ESC_VISION, VISION_PLACEHOLDER)
            .replace(MEDIA_ESC_VIDEO, VIDEO_PLACEHOLDER)
            .replace(MEDIA_ESC_AUDIO, AUDIO_PLACEHOLDER)
            .replace(MEDIA_ESC_LITERAL_PREFIX, "\u{FDD0}"),
    )
}

/// Recursively escapes literal media placeholders inside arbitrary JSON template inputs
/// (`tools`, `tool_calls.arguments`, `reasoning_content`, etc.) when a request carries real media.
pub(crate) fn escape_json_strings_in_place(val: &mut Value) {
    match val {
        Value::String(s) => {
            if let Cow::Owned(escaped) = escape_literal_media_placeholders(s) {
                *s = escaped;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                escape_json_strings_in_place(item);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                escape_json_strings_in_place(v);
            }
        }
        _ => {}
    }
}

/// Escapes literal media placeholders across all non-media fields of `messages`
/// (`tool_calls`, `reasoning_content`, `name`, plus `content` of messages with zero attached
/// media). Messages carrying attached media already had their plain-text parts escaped by
/// `media_parse` / `anthropic_types` while retaining raw placeholders for real media blocks.
pub(crate) fn escape_template_messages_for_media(
    messages: &[TemplateMessage],
) -> Vec<TemplateMessage> {
    messages
        .iter()
        .map(|msg| {
            let mut m = msg.clone();
            if m.media.is_empty()
                && m.images.is_empty()
                && let Cow::Owned(escaped) = escape_literal_media_placeholders(&m.content)
            {
                m.content = escaped;
            }
            if let Some(ref mut name) = m.name
                && let Cow::Owned(escaped) = escape_literal_media_placeholders(name)
            {
                *name = escaped;
            }
            if let Some(ref mut rc) = m.reasoning_content
                && let Cow::Owned(escaped) = escape_literal_media_placeholders(rc)
            {
                *rc = escaped;
            }
            if let Some(ref mut calls) = m.tool_calls {
                for tc in calls {
                    if let Cow::Owned(escaped) =
                        escape_literal_media_placeholders(&tc.function.name)
                    {
                        tc.function.name = escaped;
                    }
                    escape_json_strings_in_place(&mut tc.function.arguments);
                }
            }
            m
        })
        .collect()
}

pub(super) fn split_media_placeholders(text: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut rest = text;
    loop {
        let next = [VISION_PLACEHOLDER, VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER]
            .into_iter()
            .filter_map(|ph| rest.find(ph).map(|pos| (pos, ph.len())))
            .min_by_key(|&(pos, _)| pos);
        match next {
            Some((pos, len)) => {
                segments.push(&rest[..pos]);
                rest = &rest[pos + len..];
            }
            None => {
                segments.push(rest);
                return segments;
            }
        }
    }
}

/// Hashes and resizes one decoded picture or video and lays out its tokens.
pub(super) fn prepare_media_item(
    is_video: bool,
    frames: Vec<RgbImage>,
    eff: &VisionModelMetadata,
) -> Result<PreparedPicture> {
    let first = frames
        .first()
        .context("video media item contains zero frames")?;
    let base_hash = if is_video {
        hash_video_frames(&frames)
    } else {
        fnv1a_64_image(first)
    };
    let decoded_bytes = frames.iter().map(|f| f.data.len()).sum();
    let mut tokens = Vec::new();
    let (input, grid_thw) =
        expand_single_media_item(is_video, frames, eff, base_hash, &mut tokens)?;
    Ok(PreparedPicture {
        tokens,
        input,
        grid_thw,
        decoded_bytes,
    })
}

fn hash_video_frames(frames: &[RgbImage]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64 ^ (frames.len() as u64);
    for frame in frames {
        acc ^= fnv1a_64_image(frame);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    acc
}

fn salt_content_hash(base_hash: u64, width: usize, height: usize, grid_thw: [i32; 3]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = base_hash;
    for v in [
        width as u64,
        height as u64,
        grid_thw[0] as u64,
        grid_thw[1] as u64,
        grid_thw[2] as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
    }
    h
}

fn resize_if_needed(img: RgbImage, h: usize, w: usize) -> Result<RgbImage> {
    if img.height == h && img.width == w {
        Ok(img)
    } else {
        resize_rgb_bicubic(&img, h, w)
    }
}

fn push_pixtral_grid_span(
    tokens: &mut Vec<i32>,
    meta: &VisionModelMetadata,
    merged_h: usize,
    merged_w: usize,
) -> usize {
    let offset = tokens.len();
    let img_tok = meta.image_token_id;
    let brk_tok = if meta.image_break_token_id >= 0 {
        meta.image_break_token_id
    } else {
        PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID
    };
    let end_tok = if meta.vision_end_token_id >= 0 {
        meta.vision_end_token_id
    } else {
        PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID
    };
    tokens.reserve(merged_h * (merged_w + 1));
    for r in 0..merged_h {
        tokens.resize(tokens.len() + merged_w, img_tok);
        tokens.push(if r + 1 == merged_h { end_tok } else { brk_tok });
    }
    offset
}

fn push_vision_span(tokens: &mut Vec<i32>, meta: &VisionModelMetadata, count: usize) -> usize {
    if meta.vision_start_token_id >= 0 {
        tokens.push(meta.vision_start_token_id);
    }
    let offset = tokens.len();
    tokens.resize(offset + count, meta.image_token_id);
    if meta.vision_end_token_id >= 0 {
        tokens.push(meta.vision_end_token_id);
    }
    offset
}

fn expand_single_media_item(
    is_video: bool,
    mut frames: Vec<RgbImage>,
    eff: &VisionModelMetadata,
    base_hash: u64,
    prompt_tokens: &mut Vec<i32>,
) -> Result<(VisionImageInput, [i32; 3])> {
    let first = frames
        .first()
        .context("video media item contains zero frames")?;
    // These towers encode one frame per item: a clip would reserve the tokens of all of them.
    anyhow::ensure!(
        !is_video
            || !matches!(
                eff.arch,
                VisionArch::DeepSeekVl
                    | VisionArch::Inkling2
                    | VisionArch::MistralPixtral
                    | VisionArch::MuseGlimmer
            ),
        "video input is not supported for this model; send pictures"
    );
    if !is_video && eff.image_token_id == onecat_vision::INKLING2_IMAGE_TOKEN_ID {
        let tile = onecat_vision::INKLING2_TILE_SIZE;
        let max_toks = (eff.max_pixels / (tile * tile)).max(1);
        let (prepped, gthw, n_tok) = onecat_vision::prepare_inkling2_image(first, max_toks)?;
        let chash = salt_content_hash(base_hash, prepped.width, prepped.height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, n_tok);
        let mut v = VisionImageInput::new(prepped, chash, toff, n_tok);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    if !is_video && eff.arch == VisionArch::MistralPixtral {
        let max_edge = if eff.max_image_edge > 0 {
            eff.max_image_edge
        } else {
            PIXTRAL_DEFAULT_MAX_IMAGE_EDGE
        };
        let default_cap = max_edge.saturating_mul(max_edge);
        let max_px_override =
            (eff.max_pixels > 0 && eff.max_pixels < default_cap).then_some(eff.max_pixels);
        let pg = plan_pixtral_grid(
            first.height,
            first.width,
            eff.patch_size,
            eff.merge_size,
            max_edge,
            max_px_override,
        )?;
        let gthw = [1i32, pg.merged_h as i32, pg.merged_w as i32];
        let chash = salt_content_hash(base_hash, pg.width, pg.height, gthw);
        let n_prompt = pg.num_prompt_tokens();
        let toff = push_pixtral_grid_span(prompt_tokens, eff, pg.merged_h, pg.merged_w);
        let resized = resize_rgb_bicubic(&frames.remove(0), pg.height, pg.width)?;
        let mut v = VisionImageInput::new(resized, chash, toff, n_prompt);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    if eff.arch == VisionArch::MuseGlimmer {
        let cell = eff.patch_size * eff.merge_size;
        let max_tok = eff.max_image_tokens.max(1);
        let (ch, cw) = onecat_vision::muse_glimmer_vit::plan_muse_glimmer_grid(
            first.height,
            first.width,
            cell,
            max_tok,
        );
        let (h, w) = (ch * cell, cw * cell);
        let n_tok = ch * cw;
        let gthw = [1i32, ch as i32, cw as i32];
        let chash = salt_content_hash(base_hash, w, h, gthw);
        let toff = push_vision_span(prompt_tokens, eff, n_tok);
        let img = frames.remove(0);
        let img = if img.height == h && img.width == w {
            img
        } else {
            onecat_vision::muse_glimmer_vit::resize_muse_glimmer(&img, h, w)?
        };
        let mut v = VisionImageInput::new(img, chash, toff, n_tok);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    if !is_video && eff.arch == VisionArch::DeepSeekVl {
        let dg = plan_deepseek_v41_grid(
            first.width,
            first.height,
            eff.patch_size,
            eff.merge_size,
            eff.min_pixels,
            eff.max_image_tokens,
            eff.max_wh_ratio,
        )?;
        let gthw = [1i32, dg.n_llm_h as i32, dg.n_llm_w as i32];
        let chash = salt_content_hash(base_hash, dg.best_width, dg.best_height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, dg.num_tokens);
        let mut v = VisionImageInput::new(frames.remove(0), chash, toff, dg.num_tokens);
        v.grid_thw = Some(gthw);
        return Ok((v, gthw));
    }
    let g = smart_resize_grid(
        first.height,
        first.width,
        eff.patch_size,
        eff.merge_size,
        eff.min_pixels,
        eff.max_pixels,
    )?;
    let grid_t = if is_video {
        frames.len().div_ceil(eff.temporal_patch_size.max(1))
    } else {
        1
    };
    let n_tok = grid_t
        .checked_mul(g.num_merged_tokens())
        .context("vision token count overflow")?;
    if eff.arch == VisionArch::QwenVl {
        check_vit_item(n_tok)?;
    }
    let gthw = [grid_t as i32, g.merged_h as i32, g.merged_w as i32];
    let chash = salt_content_hash(base_hash, g.width, g.height, gthw);
    let toff = push_vision_span(prompt_tokens, eff, n_tok);
    let entry = if is_video {
        let resized = frames
            .into_iter()
            .map(|f| Ok(Arc::new(resize_if_needed(f, g.height, g.width)?)))
            .collect::<Result<Vec<_>>>()?;
        VisionImageInput::new_video(resized, gthw, chash, toff, n_tok)?
    } else {
        let mut v = VisionImageInput::new(
            resize_if_needed(frames.remove(0), g.height, g.width)?,
            chash,
            toff,
            n_tok,
        );
        v.grid_thw = Some(gthw);
        v
    };
    Ok((entry, gthw))
}

fn check_vit_item(tokens: usize) -> Result<()> {
    use onecat_vision::MAX_VIT_SUBBATCH_MERGED_TOKENS as LIMIT;
    anyhow::ensure!(
        tokens <= LIMIT,
        "single vision item requires {tokens} merged tokens (limit {LIMIT}); reduce max_pixels or send fewer video frames"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_item_must_fit_one_vision_subbatch() {
        for tokens in [1, 1280, 4096] {
            check_vit_item(tokens).unwrap();
        }
        for tokens in [4097, 33 * 256, 16384] {
            let err = check_vit_item(tokens).unwrap_err().to_string();
            assert!(err.contains("max_pixels") && err.contains("frames"));
        }
    }

    #[test]
    fn a_picture_made_smaller_keeps_its_thin_lines() {
        // One white column in four: a quarter of the light, wherever the samples fall.
        let (w, h) = (1024usize, 256usize);
        let data = (0..h * w * 3)
            .map(|i| if (i / 3) % w % 4 == 1 { 255 } else { 0 })
            .collect();
        let img = resize_if_needed(RgbImage::new(w, h, data).unwrap(), 64, 256).unwrap();
        let inner = |y: usize, x: usize| i32::from(img.data[(y * 256 + x) * 3]);
        for x in 8..248 {
            assert!(
                (inner(32, x) - 64).abs() <= 24,
                "column {x}: {}",
                inner(32, x)
            );
        }
    }

    #[test]
    fn video_container_is_not_an_encoded_frame() {
        for url in [
            "data:video/mp4;base64,AQID",
            "https://example.org/v.MP4?x=1",
        ] {
            let part = serde_json::json!({"video_url":{"url":url}});
            let error = crate::media_parse::try_parse_video_part(&part, 0).unwrap_err();
            assert!(error.contains("frames"));
        }
    }

    #[test]
    fn literal_placeholders_in_user_tool_and_schema_text_never_collide_with_real_media() {
        use crate::chat_template::{
            ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateFunctionCall,
            TemplateMessage, TemplateToolCall,
        };
        use crate::media_parse::try_extract_content_and_media;
        use crate::vision_input::{DecodedMedia, VisionPixelBounds, expand_media_prompt_with};

        // 1. User message combines literal placeholder text + one real image block.
        let raw_user = serde_json::json!([
            {"type": "text", "text": format!("Explain literal {VISION_PLACEHOLDER} and {VIDEO_PLACEHOLDER}!")},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]);
        let (user_text, user_media) = try_extract_content_and_media(Some(&raw_user)).unwrap();
        assert_eq!(user_media.len(), 1);
        assert_eq!(user_text.matches(VISION_PLACEHOLDER).count(), 1);

        // 2. System, assistant tool_calls, tool output, and tools JSON schema also carry literals.
        let mut assistant =
            TemplateMessage::simple("assistant", format!("Saw {VISION_PLACEHOLDER}"));
        assistant.tool_calls = Some(vec![TemplateToolCall {
            id: "call_1".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "inspect".to_string(),
                arguments: serde_json::json!({"snippet": VISION_PLACEHOLDER}),
            },
        }]);
        let mut tool_msg =
            TemplateMessage::simple("tool", format!("file_out: {VISION_PLACEHOLDER}"));
        tool_msg.name = Some("inspect".to_string());
        tool_msg.tool_call_id = Some("call_1".to_string());
        let mut user_msg = TemplateMessage::simple("user", user_text);
        user_msg.media = user_media;
        let msgs = vec![
            TemplateMessage::simple("system", format!("Doc mentions {VISION_PLACEHOLDER}")),
            assistant,
            tool_msg,
            user_msg,
        ];
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "inspect",
                "description": format!("Handles {VISION_PLACEHOLDER}")
            }
        })];

        let tmpl =
            ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4).unwrap();
        let rendered = tmpl
            .render(
                &msgs,
                &RenderOptions {
                    add_generation_prompt: true,
                    tools: Some(&tools),
                    ..RenderOptions::default()
                },
            )
            .unwrap();
        assert_eq!(rendered.image_count, 1);

        let meta = VisionModelMetadata {
            arch: VisionArch::MistralPixtral,
            patch_size: 14,
            temporal_patch_size: 1,
            merge_size: 2,
            min_pixels: 28 * 28,
            max_pixels: 1540 * 1540,
            max_image_tokens: 0,
            max_image_edge: 1540,
            vision_start_token_id: -1,
            vision_end_token_id: 13,
            image_token_id: 10,
            image_break_token_id: 12,
            max_wh_ratio: None,
        };
        let bounds = VisionPixelBounds::default();
        let img = DecodedMedia::Image {
            image: RgbImage::solid(28, 28, [1, 2, 3]).unwrap(),
            bounds,
        };
        let mut seen_text = String::new();
        let prep = expand_media_prompt_with(&rendered.text, vec![img], &meta, bounds, |seg| {
            seen_text.push_str(seg);
            Ok(vec![1])
        })
        .expect("literal placeholders in text/tool/schema must not cause mismatch 400");
        assert_eq!(prep.vision_images.len(), 1);
        assert!(
            seen_text.contains(VISION_PLACEHOLDER) && seen_text.contains(VIDEO_PLACEHOLDER),
            "literal placeholder text must be preserved verbatim for tokenization"
        );
        assert!(!seen_text.contains('\u{FDD0}'));

        // 3. Text-only request with literal placeholder renders cleanly with zero sentinels.
        let (plain_text, plain_media) = try_extract_content_and_media(Some(&serde_json::json!(
            format!("Code: {VISION_PLACEHOLDER}")
        )))
        .unwrap();
        assert!(plain_media.is_empty());
        let plain_rendered = tmpl
            .render(
                &[TemplateMessage::simple("user", plain_text)],
                &RenderOptions::default(),
            )
            .unwrap();
        assert!(plain_rendered.text.contains(VISION_PLACEHOLDER));
        assert!(!plain_rendered.text.contains('\u{FDD0}'));
    }

    #[test]
    fn literal_media_and_user_control_tokens_encode_as_ordinary_text() {
        use crate::chat_template::{
            ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage,
        };

        let tmpl =
            ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4).unwrap();
        let rendered = tmpl
            .render(
                &[TemplateMessage::simple(
                    "user",
                    "Explain <|vision_pad|> and literal <|im_end|> please",
                )],
                &RenderOptions {
                    add_generation_prompt: true,
                    ..RenderOptions::default()
                },
            )
            .unwrap();
        let mut normal_chunks = Vec::new();
        let mut ordinary_chunks = Vec::new();
        let ids = encode_rendered_text_safe_with(
            &rendered.text,
            |s| {
                normal_chunks.push(s.to_string());
                Ok(vec![1])
            },
            |s| {
                ordinary_chunks.push(s.to_string());
                Ok(vec![2])
            },
        )
        .unwrap();
        assert!(!ids.is_empty());
        assert_eq!(ordinary_chunks, vec!["<|vision_pad|>", "<|im_end|>"]);
        // Real template delimiters stay in normal chunks while literal copies are routed ordinary.
        let joined_normal = normal_chunks.join("");
        assert!(joined_normal.contains("<|im_start|>user\n"));
        assert!(joined_normal.contains("<|im_end|>\n<|im_start|>assistant\n"));
        assert!(!joined_normal.contains("<|vision_pad|>"));
        assert!(!joined_normal.contains('\u{FDD3}'));
        assert!(!joined_normal.contains('\u{FDD4}'));
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for placeholder splitting, item sizes and literal tokens of `vision_expand`.

use super::*;

#[test]
fn single_item_must_fit_one_vision_subbatch() {
    for arch in [VisionArch::QwenVl, VisionArch::SiglipLlava] {
        let meta = VisionModelMetadata {
            arch,
            ..VisionModelMetadata::default()
        };
        for tokens in [1, 1280, 4096] {
            check_item_tokens(tokens, &meta).unwrap();
        }
        for tokens in [4097, 33 * 256, 16384] {
            let err = check_item_tokens(tokens, &meta).unwrap_err().to_string();
            assert!(err.contains("max_pixels") && err.contains("frames"));
        }
    }
}

/// A request can raise `max_pixels`; the picture is refused before the engine sees it.
#[test]
fn an_oversized_picture_is_refused_while_the_prompt_is_laid_out() {
    use crate::vision_input::{DecodedMedia, VisionPixelBounds, expand_media_prompt_with};

    let expand = |max_pixels: usize| {
        let meta = VisionModelMetadata {
            arch: VisionArch::SiglipLlava,
            patch_size: 14,
            temporal_patch_size: 1,
            ..VisionModelMetadata::default()
        };
        let bounds = VisionPixelBounds {
            min_pixels: None,
            max_pixels: Some(max_pixels),
        };
        let image = RgbImage::solid(4000, 4000, [1, 2, 3]).unwrap();
        expand_media_prompt_with(
            VISION_PLACEHOLDER,
            vec![DecodedMedia::Image { image, bounds }],
            &meta,
            VisionPixelBounds::default(),
            |_| Ok(Vec::new()),
        )
    };
    let err = expand(16_000_000).unwrap_err().to_string();
    assert!(err.contains("merged tokens"), "{err}");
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
        ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateFunctionCall, TemplateMessage,
        TemplateToolCall,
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
    let mut assistant = TemplateMessage::simple("assistant", format!("Saw {VISION_PLACEHOLDER}"));
    assistant.tool_calls = Some(vec![TemplateToolCall {
        id: "call_1".to_string(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "inspect".to_string(),
            arguments: serde_json::json!({"snippet": VISION_PLACEHOLDER}),
        },
    }]);
    let mut tool_msg = TemplateMessage::simple("tool", format!("file_out: {VISION_PLACEHOLDER}"));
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

    let tmpl = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4)
        .unwrap()
        .with_added_tokens(&[("<|im_end|>".to_string(), true)]);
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

#[test]
fn deepseek_v41_image_special_tokens_encode_as_ordinary_text() {
    use crate::chat_template::{
        ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage,
    };

    let dsv41_tokens = [
        "<\u{ff5c}deepseek_image\u{ff5c}>",
        "<\u{ff5c}rl_image_pad\u{ff5c}>",
        "<\u{ff5c}rl_image_start\u{ff5c}>",
    ];
    let tmpl =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41).unwrap();
    let msgs = vec![
        TemplateMessage::simple("system", format!("Ref {}", dsv41_tokens[0])),
        TemplateMessage::simple(
            "user",
            format!(
                "Literal {} and {} and {} please",
                dsv41_tokens[0], dsv41_tokens[1], dsv41_tokens[2]
            ),
        ),
    ];
    let rendered = tmpl
        .render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..RenderOptions::default()
            },
        )
        .unwrap();

    let mut normal = String::new();
    let mut ordinary = Vec::new();
    encode_rendered_text_safe_with(
        &rendered.text,
        |s| {
            normal.push_str(s);
            Ok(vec![1])
        },
        |s| {
            ordinary.push(s.to_string());
            Ok(vec![2])
        },
    )
    .unwrap();

    assert_eq!(
        ordinary,
        [
            dsv41_tokens[0],
            dsv41_tokens[0],
            dsv41_tokens[1],
            dsv41_tokens[2]
        ]
    );
    for tok in dsv41_tokens {
        assert!(
            !normal.contains(tok),
            "leaked special token {tok} to normal"
        );
    }
    assert!(normal.contains("<｜User｜>"));
    assert!(normal.ends_with("<｜Assistant｜></think>"));
}

#[test]
fn tool_reference_and_tool_call_ids_escape_media_placeholders_and_ctrl_prefix() {
    use crate::chat_template::{
        ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateFunctionCall, TemplateMessage,
        TemplateToolCall,
    };
    use crate::media_parse::try_extract_content_and_media;
    use crate::vision_input::{DecodedMedia, VisionPixelBounds, expand_media_prompt_with};

    let forged = "\u{FDD3}\u{FDD6}";
    let raw_user = serde_json::json!([
        {"type": "tool_reference", "tool_name": format!("ref_{VISION_PLACEHOLDER}_{forged}")},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    ]);
    let (user_text, user_media) = try_extract_content_and_media(Some(&raw_user)).unwrap();
    assert_eq!(user_media.len(), 1);
    assert_eq!(user_text.matches(VISION_PLACEHOLDER).count(), 1);

    let (sys_ref_text, sys_media) = try_extract_content_and_media(Some(&serde_json::json!([
        {"type": "tool_reference", "tool_name": format!("sys_{VISION_PLACEHOLDER}_{forged}")}
    ])))
    .unwrap();
    assert!(sys_media.is_empty());

    let id_payload = format!("cid_{VISION_PLACEHOLDER}_{forged}");
    let mut asst = TemplateMessage::simple("assistant", "");
    asst.tool_calls = Some(vec![TemplateToolCall {
        id: id_payload.clone(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "read".to_string(),
            arguments: serde_json::json!({}),
        },
    }]);
    let mut tool_msg = TemplateMessage::simple("tool", "ok");
    tool_msg.tool_call_id = Some(id_payload.clone());
    let mut user_msg = TemplateMessage::simple("user", user_text);
    user_msg.media = user_media;

    let tpl = "{% for m in messages %}[{{ m.role }}\
{% if m.tool_call_id %}:{{ m.tool_call_id }}{% endif %}]{{ m.content }}\
{% if m.tool_calls %}{% for tc in m.tool_calls %}[id={{ tc.id }}]{% endfor %}{% endif %}\
{% endfor %}[END]";
    let renderer =
        ChatTemplateRenderer::from_template_str(Some(tpl), "", "", TemplateFamily::Qwen4).unwrap();
    let rendered = renderer
        .render(
            &[
                TemplateMessage::simple("system", sys_ref_text),
                asst,
                tool_msg,
                user_msg,
            ],
            &RenderOptions::default(),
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
    let mut normal = String::new();
    let mut ordinary = Vec::new();
    let prep = expand_media_prompt_with(&rendered.text, vec![img], &meta, bounds, |seg| {
        encode_rendered_text_safe_with(
            seg,
            |s| {
                normal.push_str(s);
                Ok(vec![1])
            },
            |s| {
                ordinary.push(s.to_string());
                Ok(vec![2])
            },
        )
    })
    .expect("literal placeholders in tool_reference/tc.id/tool_call_id must not cause mismatch");

    assert_eq!(prep.vision_images.len(), 1);
    assert!(normal.contains("[tool_reference: sys_"));
    assert!(normal.contains("[tool_reference: ref_"));
    assert!(normal.contains(&format!("_{forged}]")));
    assert!(normal.contains("[tool:cid_"));
    assert!(normal.contains("[id=cid_"));
    assert!(normal.ends_with("[END]"));
    assert!(!normal.contains('\u{FDD0}'));
    assert!(!normal.contains('\u{FDD5}'));
    // Every literal `<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>` routed ordinary,
    // never unclosed `forged` sentinel swallowing `[END]`.
    assert!(
        ordinary
            .iter()
            .all(|s| MEDIA_SPECIAL_TOKENS.contains(&s.as_str()))
    );
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;

use onecat_vision::RgbImage;

use super::{
    common_prefix, count_leading_tokens, follows_answer, open_turn, text_before_open_turn,
};
use crate::anthropic::{PreparedAnthropicPrompt, prepare_anthropic_prompt};
use crate::chat_template::{
    ChatTemplateRenderer, ImagePart, RenderOptions, TemplateFamily, TemplateFunctionCall,
    TemplateMessage, TemplateToolCall, VISION_PLACEHOLDER,
};
use crate::openai::openai_prompt::{ChatPromptInput, PreparedChatPrompt, prepare_chat_prompt};
use crate::parsers::ParserFamily;
use crate::responses::try_responses_input_to_messages;
use crate::status::AnthropicCountTokensRequest;
use crate::vision_input::tests::test_vision_meta;
use crate::vision_input::{
    AUDIO_PLACEHOLDER, DecodedMedia, PreparedMultimodalPrompt, VisionPixelBounds,
    expand_media_prompt_with,
};

/// The message part of a template that opens the answer with a think tag, as GLM's does.
const TEMPLATE: &str = "[gMASK]<sop>{% for m in messages %}<|{{ m.role }}|>\
{% if m.role == 'assistant' %}<think></think>{% endif %}{{ m.content }}{% endfor %}\
{% if add_generation_prompt %}<|assistant|><think>{% endif %}";

fn msg(role: &str, content: &str) -> TemplateMessage {
    TemplateMessage::simple(role, content)
}

fn tool_call_message() -> TemplateMessage {
    let mut m = msg("assistant", "");
    m.tool_calls = Some(vec![TemplateToolCall {
        id: "c1".to_string(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "search".to_string(),
            arguments: json!({}),
        },
    }]);
    m
}

fn renderer() -> ChatTemplateRenderer {
    ChatTemplateRenderer::from_template_str(Some(TEMPLATE), "", "", TemplateFamily::QwenChatMl)
        .unwrap()
}

fn render(messages: &[TemplateMessage]) -> (String, Option<String>) {
    let renderer = renderer();
    let opts = RenderOptions {
        add_generation_prompt: true,
        ..RenderOptions::default()
    };
    let rendered = renderer.render(messages, &opts).unwrap();
    let before = text_before_open_turn(&renderer, messages, &opts, &rendered).map(str::to_string);
    (rendered.text, before)
}

#[test]
fn the_open_turn_follows_the_last_finished_answer() {
    let mut chat = vec![msg("system", "S"), msg("user", "q1")];
    assert_eq!(open_turn(&chat), 1);
    assert!(!follows_answer(&chat));
    chat.push(msg("assistant", "a1"));
    chat.push(msg("user", "memory"));
    chat.push(msg("user", "q2"));
    assert_eq!(open_turn(&chat), 3);
    assert!(follows_answer(&chat));
    // A tool round belongs to the turn it answers.
    chat.push(tool_call_message());
    chat.push(msg("tool", "result"));
    assert_eq!(open_turn(&chat), 3);
    assert_eq!(open_turn(&[msg("user", "q1")]), 0);
    assert!(!follows_answer(&[msg("user", "q1")]));
}

#[test]
fn the_next_prompt_repeats_the_text_before_the_open_turn() {
    let history = [
        msg("system", "S"),
        msg("user", "q1"),
        msg("assistant", "a1"),
    ];
    let mut now = history.to_vec();
    now.push(msg("user", "[reminder] q2 [language]"));
    let mut next = history.to_vec();
    next.extend([msg("user", "q2"), msg("assistant", "a2"), msg("user", "q3")]);

    let (_, before) = render(&now);
    let before = before.unwrap();
    assert_eq!(
        before,
        "[gMASK]<sop><|system|>S<|user|>q1<|assistant|><think></think>a1<|user|>"
    );
    assert!(render(&next).0.starts_with(&before));
}

#[test]
fn a_prompt_without_an_open_turn_has_no_start() {
    assert_eq!(render(&[msg("user", "q"), msg("assistant", "a")]).1, None);
}

#[test]
fn a_cut_inside_a_token_does_not_count() {
    assert_eq!(common_prefix(&[1, 2, 9], &[1, 2, 3, 4]), 2);
    assert_eq!(common_prefix(&[1, 2], &[1, 2, 3]), 2);
}

/// Counts warnings.
struct Warnings(Arc<AtomicUsize>);

impl tracing::Subscriber for Warnings {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() == tracing::Level::WARN
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn a_template_that_refuses_the_second_render_leaves_a_warning_and_no_start() {
    let refuses_empty = "{% for m in messages %}{% if not m.content %}\
{{ raise_exception('empty message') }}{% endif %}{{ m.content }}{% endfor %}";
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(refuses_empty),
        "",
        "",
        TemplateFamily::QwenChatMl,
    )
    .unwrap();
    let messages = [msg("system", "S"), msg("user", "q1")];
    let opts = RenderOptions::default();
    let rendered = renderer.render(&messages, &opts).unwrap();
    let warnings = Arc::new(AtomicUsize::new(0));
    let before = tracing::subscriber::with_default(Warnings(warnings.clone()), || {
        text_before_open_turn(&renderer, &messages, &opts, &rendered)
    });
    assert_eq!((before, warnings.load(Ordering::Relaxed)), (None, 1));
}

/// A user message with a picture in front of `text`.
fn picture_msg(text: &str) -> TemplateMessage {
    let mut m = msg("user", &format!("{VISION_PLACEHOLDER}{text}"));
    m.images.push(ImagePart {
        url: None,
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    });
    m
}

fn chars(text: &str) -> anyhow::Result<Vec<i32>> {
    Ok(text.chars().map(|c| c as i32).collect())
}

fn picture(size: usize) -> DecodedMedia {
    DecodedMedia::Image {
        image: RgbImage::solid(size, size, [size as u8, 0, 0]).unwrap(),
        bounds: VisionPixelBounds::default(),
    }
}

fn clip(num_tokens: usize) -> DecodedMedia {
    DecodedMedia::AudioEmbed {
        embeds_fp16: std::sync::Arc::new(vec![0; num_tokens]),
        num_tokens,
        content_hash: num_tokens as u64,
        ple_media_token_id: 7,
    }
}

/// The prompt of `messages`, whose pictures are squares of `sizes`, and its turn start.
fn expand(messages: &[TemplateMessage], sizes: &[usize]) -> (PreparedMultimodalPrompt, usize) {
    expand_media(messages, sizes.iter().map(|&n| picture(n)).collect())
}

fn expand_media(
    messages: &[TemplateMessage],
    media: Vec<DecodedMedia>,
) -> (PreparedMultimodalPrompt, usize) {
    let (text, before) = render(messages);
    let bounds = VisionPixelBounds::default();
    let prompt = expand_media_prompt_with(&text, media, &test_vision_meta(), bounds, chars);
    let prompt = prompt.unwrap();
    let tokens = &prompt.prompt_tokens;
    let start = count_leading_tokens(&before.unwrap(), tokens, &prompt.media_ends, chars).unwrap();
    (prompt, start)
}

#[test]
fn the_next_prompt_repeats_the_pictures_before_the_open_turn() {
    let history = [
        picture_msg("q1"),
        msg("assistant", "a1"),
        picture_msg("q2"),
        msg("assistant", "a2"),
    ];
    // The open question brings a picture of its own, or none.
    for (open, sizes) in [
        (picture_msg("[reminder] q3"), &[56, 112, 84][..]),
        (msg("user", "[reminder] q3"), &[56, 112][..]),
    ] {
        let now = [&history[..], &[open]].concat();
        let (now, start) = expand(&now, sizes);
        let next = [&history[..], &[msg("user", "q3"), msg("assistant", "a3")]].concat();
        let next = [&next[..], &[msg("user", "q4")]].concat();
        let (next, _) = expand(&next, &[56, 112]);

        // Everything up to the role of the open question, both pictures included.
        let role = chars("a2<|user|>").unwrap();
        assert!(start > now.media_ends[1]);
        assert_eq!(now.prompt_tokens[start - role.len()..start], role[..]);
        assert_eq!(now.prompt_tokens[..start], next.prompt_tokens[..start]);
        let spans = |p: &PreparedMultimodalPrompt| -> Vec<_> {
            let before = p.vision_images.iter().filter(|v| v.token_offset < start);
            before
                .map(|v| (v.token_offset, v.num_vision_tokens, v.content_hash))
                .collect()
        };
        assert_eq!(spans(&now).len(), 2);
        assert_eq!(spans(&now), spans(&next));
    }
}

#[test]
fn audio_clips_and_pictures_before_the_open_turn_count_whole() {
    let open = "q3<|assistant|><think>".len();
    // The last item before the open turn is a clip, then a picture; the open turn brings a clip or none.
    for clip_last in [true, false] {
        for open_clip in [false, true] {
            let mut second = picture_msg("q2");
            let mut media = vec![picture(56), clip(5), picture(112), clip(9)];
            if clip_last {
                second.content = format!("{VISION_PLACEHOLDER}{AUDIO_PLACEHOLDER}q2");
            } else {
                second.content = format!("{AUDIO_PLACEHOLDER}{VISION_PLACEHOLDER}q2");
                media.swap(2, 3);
            }
            let mut first = picture_msg("q1");
            first.content = format!("{VISION_PLACEHOLDER}{AUDIO_PLACEHOLDER}q1");
            let mut last = msg("user", "q3");
            if open_clip {
                last = picture_msg("q3");
                last.content = format!("{AUDIO_PLACEHOLDER}q3");
                media.push(clip(3));
            }
            let answer = msg("assistant", "a");
            let (prompt, start) =
                expand_media(&[first, answer.clone(), second, answer, last], media);
            let ends = &prompt.media_ends;
            assert_eq!(ends.len(), 4 + usize::from(open_clip));
            let behind = "q2<|assistant|><think></think>a<|user|>".len();
            assert_eq!(start, ends[3] + behind);
            let open_media = ends.get(4).map_or(0, |end| end - start);
            assert_eq!(prompt.prompt_tokens.len(), start + open_media + open);
        }
    }
}

#[test]
fn a_typed_placeholder_is_text_with_and_without_pictures() {
    let typed = format!("what is {VISION_PLACEHOLDER}?");
    let history = [msg("user", &typed), msg("assistant", "a1")];
    let expected =
        "[gMASK]<sop><|user|>".len() + typed.len() + "<|assistant|><think></think>a1<|user|>".len();
    let with_picture = [&history[..], &[picture_msg("q2")]].concat();
    assert_eq!(expand(&with_picture, &[56]).1, expected);
    let without = [&history[..], &[msg("user", "q2")]].concat();
    assert_eq!(expand(&without, &[]).1, expected);
}

/// Prints everything the endpoints pass on besides the messages.
const OPTIONS_TEMPLATE: &str = "{{ enable_thinking }}|{{ reasoning_effort }}|{{ tools }}|{{ extra }}|\
{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}";

#[test]
fn chat_messages_and_responses_find_the_same_turn_start() {
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(OPTIONS_TEMPLATE),
        "",
        "",
        TemplateFamily::QwenChatMl,
    )
    .unwrap();
    let turns = json!([
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "[reminder] q2"}
    ]);
    let kwargs = json!({"extra": "x"});
    let schema = json!({"type": "object", "properties": {}});

    let chat: PreparedChatPrompt = prepare_chat_prompt(
        &renderer,
        ParserFamily::Qwen,
        ChatPromptInput {
            messages: serde_json::from_value(turns.clone()).unwrap(),
            tools: Some(vec![json!({
                "type": "function", "function": {"name": "f", "parameters": schema}
            })]),
            tool_choice: None,
            parallel_tool_calls: None,
            response_format: None,
            enable_thinking: Some(true),
            reasoning_effort: Some("high".to_string()),
            chat_template_kwargs: kwargs.as_object().cloned(),
            add_generation_prompt: true,
            min_pixels: None,
            max_pixels: None,
        },
    )
    .unwrap();
    let request: AnthropicCountTokensRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": turns,
        "tools": [{"name": "f", "input_schema": schema}],
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "output_config": {"effort": "high"},
        "chat_template_kwargs": kwargs
    }))
    .unwrap();
    let anthropic: PreparedAnthropicPrompt =
        prepare_anthropic_prompt(&renderer, ParserFamily::Qwen, request.into()).unwrap();
    let input = serde_json::from_value(turns).unwrap();
    let responses = try_responses_input_to_messages(None, input).unwrap();
    let opts = chat.render_options();
    let rendered = renderer.render(&responses, &opts).unwrap();

    let before = [
        text_before_open_turn(&renderer, &chat.tmpl_msgs, &opts, &chat.rendered),
        text_before_open_turn(
            &renderer,
            &anthropic.tmpl_msgs,
            &anthropic.render_options(),
            &anthropic.rendered,
        ),
        text_before_open_turn(&renderer, &responses, &opts, &rendered),
    ];
    for text in before {
        let text = text.unwrap();
        assert!(
            text.starts_with("True|high|[") && text.contains("|x|"),
            "{text}"
        );
        assert!(
            text.ends_with("<|user|>q1<|assistant|>a1<|user|>"),
            "{text}"
        );
    }
}

#[test]
fn a_prompt_without_the_tokens_of_its_media_is_an_error() {
    let text = format!("a{VISION_PLACEHOLDER}b{VISION_PLACEHOLDER}c");
    // One item of two is missing, then an item ends behind the prompt.
    for media_ends in [&[3][..], &[3, 90][..]] {
        assert!(count_leading_tokens(&text, &[1, 2, 3, 4], media_ends, chars).is_err());
    }
}

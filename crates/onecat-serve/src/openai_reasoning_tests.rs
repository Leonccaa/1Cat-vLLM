// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Tests of the reasoning split decision (`resolve_reasoning_parse`) on rendered prompts.

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use super::*;
use crate::parsers::ParserFamily;

#[test]
fn explicit_thinking_off_beats_alternative_server_defaults() {
    use super::openai_prompt::merge_chat_template_kwargs;
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    let defaults = json!({"thinking_mode":"thinking","thinking":true,
        "reasoning_effort":"high","enable_thinking":true,"custom":42});
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4).unwrap();
    for nested in [false, true] {
        let request =
            nested.then(|| serde_json::from_value(json!({"enable_thinking":false})).unwrap());
        let merged = merge_chat_template_kwargs(defaults.as_object(), request, !nested, false);
        let map = merged.as_ref().unwrap();
        assert_eq!(map["custom"], 42);
        assert_eq!(map.len(), if nested { 2 } else { 1 });
        let prepared = prepare_one_turn(
            &renderer,
            ParserFamily::Qwen4,
            (!nested).then_some(false),
            None,
            merged,
        );
        assert!(!prepared.rendered.text.trim_end().ends_with("<think>"));
        assert!(!prepared.parse_reasoning);
    }
}

fn rendered_prompt(text: &str) -> crate::chat_template::RenderedPrompt {
    crate::chat_template::RenderedPrompt {
        text: text.to_string(),
        implicit_thinking: crate::chat_template::detect_implicit_thinking(text),
        image_count: 0,
        message_order: None,
    }
}

/// Runs the chat-completions prompt path (`prepare_chat_prompt`) on one user turn and returns the
/// prepared prompt, so the tests see the flags a real request gets.
fn prepare_one_turn(
    renderer: &crate::chat_template::ChatTemplateRenderer,
    family: ParserFamily,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    kwargs: Option<serde_json::Map<String, Value>>,
) -> PreparedChatPrompt {
    let messages =
        serde_json::from_value(json!([{"role": "user", "content": "Say only the word hello."}]))
            .unwrap();
    prepare_chat_prompt(
        renderer,
        family,
        ChatPromptInput {
            messages,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            response_format: None,
            enable_thinking,
            reasoning_effort: reasoning_effort.map(str::to_string),
            chat_template_kwargs: kwargs,
            add_generation_prompt: true,
            min_pixels: None,
            max_pixels: None,
        },
    )
    .unwrap()
}

/// Splits what a model that reasoned would write after such a prompt.
fn parse_reasoned_output(
    family: ParserFamily,
    prepared: &PreparedChatPrompt,
) -> (Option<String>, String) {
    let parsed = crate::parsers::parse_complete_with_finish_stop_and_tools(
        family,
        "plan</think>hello",
        prepared.implicit_thinking,
        prepared.parse_reasoning,
        false,
        FinishReason::Stop,
        None,
        None,
    );
    (parsed.reasoning, parsed.content)
}

#[test]
fn a_template_that_always_opens_think_splits_reasoning_even_with_thinking_off() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    // The template appends `<think>` to the generation prompt whatever enable_thinking says, so the
    // model reasons anyway; without the split its thinking and `</think>` became the answer.
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(
            "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}<|assistant|><think>",
        ),
        "",
        "",
        TemplateFamily::QwenChatMl,
    ).unwrap();
    let prepared = prepare_one_turn(&renderer, ParserFamily::Generic, Some(false), None, None);
    assert!(prepared.rendered.text.ends_with("<|assistant|><think>"));
    assert!(prepared.parse_reasoning);
    assert!(prepared.implicit_thinking);
    let (reasoning, content) = parse_reasoned_output(ParserFamily::Generic, &prepared);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "hello");
}

#[test]
fn qwen4_with_thinking_off_but_reasoning_effort_high_splits_reasoning() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    // The built-in Qwen4 renderer lets an explicit reasoning_effort win over enable_thinking=false
    // (resolve_qwen4_reasoning_effort), so the prompt opens `<think>` while the request resolves
    // to thinking off.
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4).unwrap();
    let prepared = prepare_one_turn(
        &renderer,
        ParserFamily::Qwen4,
        Some(false),
        Some("high"),
        None,
    );
    assert!(prepared.rendered.text.trim_end().ends_with("<think>"));
    assert!(prepared.parse_reasoning);
    assert!(prepared.implicit_thinking);
    let (reasoning, content) = parse_reasoned_output(ParserFamily::Qwen4, &prepared);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "hello");
}

#[test]
fn deepseek_with_thinking_kwarg_on_and_enable_thinking_off_splits_reasoning() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    // The built-in DeepSeek renderer reads chat_template_kwargs.thinking before enable_thinking
    // (resolve_deepseek_thinking), so the prompt opens `<think>` while the request resolves to
    // thinking off.
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41).unwrap();
    let kwargs = json!({"thinking": true}).as_object().cloned();
    let prepared = prepare_one_turn(
        &renderer,
        ParserFamily::DeepSeekV41,
        Some(false),
        None,
        kwargs,
    );
    assert!(prepared.rendered.text.trim_end().ends_with("<think>"));
    assert!(prepared.parse_reasoning);
    assert!(prepared.implicit_thinking);
    let (reasoning, content) = parse_reasoned_output(ParserFamily::DeepSeekV41, &prepared);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "hello");
}

#[test]
fn a_template_that_honours_thinking_off_leaves_the_output_unsplit() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4).unwrap();
    let off = prepare_one_turn(&renderer, ParserFamily::Qwen4, Some(false), None, None);
    assert!(off.rendered.text.trim_end().ends_with("<think></think>"));
    assert!(!off.parse_reasoning);
    assert!(!off.implicit_thinking);
    // Thinking on keeps splitting, and the prompt opens the block.
    let on = prepare_one_turn(&renderer, ParserFamily::Qwen4, None, None, None);
    assert!(on.rendered.text.trim_end().ends_with("<think>"));
    assert!(on.parse_reasoning);
    assert!(on.implicit_thinking);
}

#[test]
fn families_that_always_split_keep_splitting_with_thinking_off() {
    let closed = rendered_prompt("assistant\n");
    for family in [
        ParserFamily::Gemma4,
        ParserFamily::Inkling2,
        ParserFamily::Mistral5,
        ParserFamily::MuseGlimmer,
    ] {
        let parse = openai_prompt::resolve_reasoning_parse(Some(false), family, &closed);
        assert!(parse.parse_reasoning);
        assert!(!parse.implicit_thinking);
    }
}

#[test]
fn p1_10_deepseek_thinking_kwargs_disable_thinking_on_chat_responses_and_anthropic() {
    use crate::anthropic::{AnthropicPromptInput, prepare_anthropic_prompt};
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41).unwrap();

    for kw in [
        json!({"thinking_mode": "chat"}),
        json!({"thinking": false}),
        json!({"reasoning_effort": "none"}),
    ] {
        let map = kw.as_object().cloned();
        let chat = prepare_one_turn(
            &renderer,
            ParserFamily::DeepSeekV41,
            None,
            None,
            map.clone(),
        );
        assert!(
            chat.rendered.text.trim_end().ends_with("</think>"),
            "kw={kw} text={}",
            chat.rendered.text
        );
        assert!(!chat.parse_reasoning, "chat parse_reasoning for kw={kw}");
        assert!(
            !chat.implicit_thinking,
            "chat implicit_thinking for kw={kw}"
        );

        let (resp_et, _) =
            openai_prompt::apply_default_kwargs_for_responses(map.as_ref(), None, false);
        assert_eq!(resp_et, Some(false), "responses default kw={kw}");

        let anth_msgs = serde_json::from_value(json!([{"role": "user", "content": "Hi"}])).unwrap();
        let anth = prepare_anthropic_prompt(
            &renderer,
            ParserFamily::DeepSeekV41,
            AnthropicPromptInput {
                messages: anth_msgs,
                system: None,
                tools: None,
                tool_choice: None,
                parallel_tool_calls: None,
                thinking: None,
                output_config: None,
                chat_template_kwargs: map,
                min_pixels: None,
                max_pixels: None,
            },
        )
        .unwrap();
        assert!(
            !anth.parse_reasoning,
            "anthropic parse_reasoning for kw={kw}"
        );
        assert!(
            !anth.implicit_thinking,
            "anthropic implicit_thinking for kw={kw}"
        );
    }
}

#[test]
fn p2_1_tokenize_request_parses_thinking_controls_consistently_with_chat() {
    use crate::openai_types::TokenizeRequest;
    use crate::thinking_budget::resolve_openai_thinking_controls;

    let disabled: TokenizeRequest = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disabled"}
    }))
    .unwrap();
    assert_eq!(
        resolve_openai_thinking_controls(
            disabled.enable_thinking,
            disabled.thinking_token_budget,
            disabled.thinking.as_ref(),
        ),
        (Some(false), None)
    );

    let budgeted: TokenizeRequest = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_thinking_tokens": 256
    }))
    .unwrap();
    assert_eq!(
        resolve_openai_thinking_controls(
            budgeted.enable_thinking,
            budgeted.thinking_token_budget,
            budgeted.thinking.as_ref(),
        ),
        (None, Some(256))
    );

    let zero_budget: TokenizeRequest = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking_budget": 0
    }))
    .unwrap();
    assert_eq!(
        resolve_openai_thinking_controls(
            zero_budget.enable_thinking,
            zero_budget.thinking_token_budget,
            zero_budget.thinking.as_ref(),
        ),
        (Some(false), None)
    );
}

#[test]
fn p1_10_deepseek_assistant_prefill_omits_eos_only_on_last_plain_generation_turn() {
    use crate::chat_template::{
        ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateFunctionCall, TemplateMessage,
        TemplateToolCall,
    };

    for fam in [TemplateFamily::DeepSeekV41, TemplateFamily::DeepSeekV32] {
        let renderer = ChatTemplateRenderer::from_template_str(None, "", "", fam).unwrap();
        let prefill = vec![
            TemplateMessage::simple("user", "Return JSON"),
            TemplateMessage::simple("assistant", "{"),
        ];
        let gen_on = renderer
            .render(
                &prefill,
                &RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    ..RenderOptions::default()
                },
            )
            .unwrap();
        assert!(
            gen_on.text.ends_with("</think>{"),
            "{fam:?}: {}",
            gen_on.text
        );
        assert!(!gen_on.text.ends_with("<｜end▁of▁sentence｜>"));

        let gen_off = renderer
            .render(
                &prefill,
                &RenderOptions {
                    add_generation_prompt: false,
                    enable_thinking: Some(false),
                    ..RenderOptions::default()
                },
            )
            .unwrap();
        assert!(gen_off.text.ends_with("{<｜end▁of▁sentence｜>"));

        let mut with_tc = TemplateMessage::simple("assistant", "");
        with_tc.tool_calls = Some(vec![TemplateToolCall {
            id: "c1".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "ls".to_string(),
                arguments: json!({}),
            },
        }]);
        let tc_out = renderer
            .render(
                &[TemplateMessage::simple("user", "run"), with_tc],
                &RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    ..RenderOptions::default()
                },
            )
            .unwrap();
        assert!(tc_out.text.ends_with("<｜end▁of▁sentence｜>"));
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Turning thinking off in the words the template understands: `enable_thinking: false` becomes
//! `reasoning_effort: "none"` for the families that spell it so, and a "none" or "off" the
//! template does not know becomes `enable_thinking: false`.

use serde_json::json;

use super::*;

#[test]
fn mistral5_hf_template_maps_enable_thinking_false_to_reasoning_effort_none() {
    let tpl = "{% if reasoning_effort == 'none' %}{% endif %}{% if reasoning_effort %}EFF={{ reasoning_effort }}{% else %}EFF=unset{% endif %}|{% for m in messages %}{{ m.content }}{% endfor %}";
    let renderer =
        ChatTemplateRenderer::from_template_str(Some(tpl), "<s>", "</s>", TemplateFamily::Mistral5)
            .unwrap();
    assert!(renderer.has_hf_template());

    let msgs = vec![TemplateMessage::simple("user", "hello")];
    let disabled = renderer
        .render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: None,
                tools: None,
                extra_kwargs: None,
            },
        )
        .unwrap();
    assert_eq!(disabled.text, "EFF=none|hello");

    // Also overrides an explicit effort when `enable_thinking: false` is set (matches Inkling2).
    let overridden = renderer
        .render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: Some("high"),
                tools: None,
                extra_kwargs: None,
            },
        )
        .unwrap();
    assert_eq!(overridden.text, "EFF=none|hello");

    // Preserves explicit `reasoning_effort` when thinking is enabled or unset.
    let enabled = renderer
        .render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                reasoning_effort: Some("low"),
                tools: None,
                extra_kwargs: None,
            },
        )
        .unwrap();
    assert_eq!(enabled.text, "EFF=low|hello");
}

#[test]
fn thinking_off_is_not_forced_on_a_template_without_a_none_effort() {
    // Such a template would refuse "none"; it keeps its own default, as with transformers.
    let tpl = "{% if reasoning_effort is defined %}{% if reasoning_effort not in ['low', 'high'] %}{{ raise_exception('bad effort') }}{% endif %}{% endif %}ok";
    let renderer =
        ChatTemplateRenderer::from_template_str(Some(tpl), "", "", TemplateFamily::Mistral5)
            .unwrap();
    let out = renderer
        .render(
            &[TemplateMessage::simple("user", "hi")],
            &RenderOptions {
                enable_thinking: Some(false),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert_eq!(out.text, "ok");
}

// Stand-ins for the effort checks of the DeepSeek V4.1, Qwen4 and Mistral Large 4 templates.
const DEEPSEEK_V41: &str = r#"{%- set mode = "chat" if (enable_thinking is defined and not enable_thinking) else "thinking" -%}
{%- set effort = reasoning_effort|default("high") -%}
{%- if effort not in ["low", "medium", "high", "max"] -%}{{ raise_exception("Invalid reasoning effort") }}{%- endif -%}
{{ mode }}"#;

const QWEN4: &str = r#"{%- if reasoning_effort is defined and reasoning_effort not in ["xhigh", "high", "low", "off"] -%}
{{ raise_exception("Unexpected reasoning effort") }}{%- endif -%}
{%- if enable_thinking is defined and not enable_thinking -%}
{%- if reasoning_effort is defined and reasoning_effort != "off" -%}{{ raise_exception("Conflicting thinking settings") }}{%- endif -%}
off{%- else -%}{{ reasoning_effort|default("high") }}{%- endif -%}"#;

const MISTRAL_LARGE4: &str = r#"{%- set effort = reasoning_effort|default("high") -%}
{%- if effort not in ["low", "medium", "high"] -%}{{ raise_exception("reasoning_effort must be one of low, medium, high") }}{%- endif -%}
{{ effort }}"#;

/// Renders with the options a request produces: `explicit` when it carries its own
/// `enable_thinking`, `effort` as a request field, `kwargs` as `chat_template_kwargs`.
fn rendered(
    template: &str,
    family: TemplateFamily,
    explicit: Option<bool>,
    effort: Option<&str>,
    kwargs: Value,
) -> Result<String, String> {
    let renderer = ChatTemplateRenderer::from_template_str(Some(template), "", "", family).unwrap();
    let kwargs = kwargs.as_object().cloned();
    let options = RenderOptions {
        enable_thinking: explicit,
        reasoning_effort: effort,
        extra_kwargs: kwargs.as_ref(),
        ..RenderOptions::default()
    };
    Ok(renderer
        .render(&[TemplateMessage::simple("user", "hi")], &options)?
        .text)
}

fn assert_thinking_off(template: &str, family: TemplateFamily, expected: &str) {
    for word in ["none", "off", "None"] {
        // A request field (all three APIs resolve it to `enable_thinking: false`), then the
        // same through `chat_template_kwargs` and the server's default kwargs.
        for (explicit, effort, kwargs) in [
            (Some(false), Some(word), json!(null)),
            (None, None, json!({"reasoning_effort": word})),
        ] {
            let got = rendered(template, family, explicit, effort, kwargs);
            assert_eq!(got.as_deref(), Ok(expected), "{word} {explicit:?}");
        }
    }
}

#[test]
fn deepseek_v41_turns_thinking_off_on_none_and_off() {
    assert_thinking_off(DEEPSEEK_V41, TemplateFamily::DeepSeekV41, "chat");
}

#[test]
fn qwen4_turns_thinking_off_on_none_and_off() {
    assert_thinking_off(QWEN4, TemplateFamily::Qwen4, "off");
}

#[test]
fn mistral_large4_is_not_refused_over_none_and_off() {
    // Its template has no way to switch thinking off, so it keeps its own default.
    assert_thinking_off(MISTRAL_LARGE4, TemplateFamily::Mistral5, "high");
}

#[test]
fn an_explicit_enable_thinking_stays() {
    let got = rendered(
        DEEPSEEK_V41,
        TemplateFamily::DeepSeekV41,
        Some(true),
        Some("none"),
        json!(null),
    );
    assert_eq!(got.as_deref(), Ok("thinking"));
}

#[test]
fn other_efforts_the_template_does_not_know_are_refused() {
    for (template, family, word) in [
        (DEEPSEEK_V41, TemplateFamily::DeepSeekV41, "xhigh"),
        (QWEN4, TemplateFamily::Qwen4, "medium"),
        (MISTRAL_LARGE4, TemplateFamily::Mistral5, "max"),
    ] {
        let got = rendered(template, family, Some(true), Some(word), json!(null));
        assert!(got.is_err(), "{word}: {got:?}");
    }
}

#[test]
fn only_a_literal_in_template_code_makes_an_effort_known() {
    let printed = "{{ reasoning_effort|default('unset') }}";
    for (prefix, expected) in [
        ("{# 'none' #}", "unset"),
        ("'none' ", "'none' unset"),
        ("{% if x == \"a 'none' b\" %}{% endif %}", "unset"),
        ("{% if x == 'none' %}{% endif %}", "none"),
        (
            "{{ {'a': {'b': 1}}['a']['b'] if false }}{% if x in [\"none\"] %}{% endif %}",
            "none",
        ),
    ] {
        let got = rendered(
            &format!("{prefix}{printed}"),
            TemplateFamily::QwenChatMl,
            Some(false),
            Some("none"),
            json!(null),
        )
        .unwrap();
        assert!(got.ends_with(expected), "{prefix}: {got}");
    }
}

#[test]
fn muse_glimmer_reads_off_like_none() {
    let template = "{{ reasoning_effort }}";
    let got = rendered(
        template,
        TemplateFamily::MuseGlimmer,
        None,
        None,
        json!({"reasoning_effort": "off"}),
    );
    assert_eq!(got.as_deref(), Ok("low"));
}

/// How the templates of GLM-5.3 and GLM-5.4 read the effort.
const GLM: &str = r#"{%- set effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}
{{ effort }}"#;

#[test]
fn less_thinking_is_low_where_it_cannot_be_turned_off() {
    for (explicit, effort, expected) in [
        (None, None, "max"),
        (Some(true), None, "max"),
        (None, Some("max"), "max"),
        (None, Some("high"), "high"),
        (None, Some("medium"), "low"),
        (None, Some("low"), "low"),
        (None, Some("minimal"), "low"),
        (None, Some("none"), "low"),
        (None, Some("off"), "low"),
        (Some(false), None, "low"),
        (Some(false), Some("high"), "low"),
    ] {
        let got = rendered(
            GLM,
            TemplateFamily::QwenChatMl,
            explicit,
            effort,
            json!(null),
        );
        assert_eq!(got.as_deref(), Ok(expected), "{explicit:?} {effort:?}");
    }
}

#[test]
fn a_template_with_a_switch_or_more_efforts_decides_for_itself() {
    for more in [
        "{% if enable_thinking %}{% endif %}",
        "{% if x == 'medium' %}{% endif %}",
    ] {
        let template = format!("{GLM}{more}");
        let got = rendered(
            &template,
            TemplateFamily::QwenChatMl,
            Some(false),
            None,
            json!(null),
        );
        assert_eq!(got.as_deref(), Ok("max"), "{more}");
    }
}

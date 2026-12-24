// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Mistral 5 (NemoChonk / Tekken v15) chat template renderer & family helpers.

use serde_json::{Value, json};

use crate::chat_template::{RenderOptions, TemplateMessage};
use crate::parsers::ParserFamily;

/// Returns `true` when a lowercase family/architecture/model identifier targets Mistral 5 / Tekken.
pub(crate) fn is_mistral_ident(lower: &str) -> bool {
    lower.contains("mistral")
        || lower.contains("nemochonk")
        || lower.contains("ministral")
        || lower.contains("pixtral")
        || lower.contains("devstral")
}

/// Family-specific closing reasoning token candidates shared with `sampling_defaults.rs`.
pub(crate) fn close_think_candidates(family: ParserFamily) -> &'static [&'static str] {
    match family {
        ParserFamily::Inkling2 => &[
            "<|end_message|>",
            "<|/content_thinking|>",
            "<|content_text|>",
            "</think>",
        ],
        ParserFamily::Gemma4 => &["<channel|>", "</think>"],
        ParserFamily::Mistral5 => &["[/THINK]", "</think>"],
        ParserFamily::MuseGlimmer => &["<|eom|>", "<|eot|>"],
        ParserFamily::Qwen
        | ParserFamily::Qwen4
        | ParserFamily::DeepSeekV41
        | ParserFamily::DeepSeekV32
        | ParserFamily::Glm
        | ParserFamily::Generic => &["</think>", "<|/content_thinking|>", "<channel|>"],
    }
}

/// Family-specific opening reasoning token candidates shared with `sampling_defaults.rs`.
pub(crate) fn open_think_candidates(family: ParserFamily) -> &'static [&'static str] {
    match family {
        ParserFamily::Inkling2 => &["<|content_thinking|>", "<|message_model|>", "<think>"],
        ParserFamily::Gemma4 => &["<|channel>thought", "<|channel>", "<think>"],
        ParserFamily::Mistral5 => &["[THINK]", "<think>"],
        ParserFamily::MuseGlimmer => &[
            "<|start|>assistant to=self<|message|>",
            "to=self<|message|>",
        ],
        ParserFamily::Qwen
        | ParserFamily::Qwen4
        | ParserFamily::DeepSeekV41
        | ParserFamily::DeepSeekV32
        | ParserFamily::Glm
        | ParserFamily::Generic => &["<think>"],
    }
}

/// Resolves Mistral 5 `v15` `model_settings_builder.reasoning_effort` (`low` | `high` | `max` | None).
///
/// Official `NemoChonk` Tekken `v15` schema:
/// `{"type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"]}`.
pub(crate) fn resolve_mistral_reasoning_effort(opts: &RenderOptions<'_>) -> Option<&'static str> {
    let extra = opts.extra_kwargs;
    let enable_thinking = opts.enable_thinking.or_else(|| {
        extra
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    if enable_thinking == Some(false) {
        return None;
    }

    if let Some(raw_effort) = opts.reasoning_effort {
        return normalize_effort_str(raw_effort);
    }
    if let Some(val) = extra.and_then(|m| m.get("reasoning_effort")) {
        return match val {
            Value::Null => None,
            Value::String(s) => normalize_effort_str(s),
            _ => Some("high"),
        };
    }

    // Default from official `model_settings_builder.reasoning_effort.default`.
    Some("high")
}

fn normalize_effort_str(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" | "false" | "0" => None,
        "low" | "minimal" => Some("low"),
        "max" | "xhigh" | "very_high" => Some("max"),
        _ => Some("high"),
    }
}

fn json_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

/// Serializes JSON with the same separators as Python `json.dumps` (`", "` / `": "`),
/// matching `mistral-common`'s canonical `[AVAILABLE_TOOLS]` and tool-argument rendering.
fn serialize_spaced_json(value: &Value) -> String {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => value.to_string(),
        Value::String(s) => json_string(s),
        Value::Array(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serialize_spaced_json(item));
            }
            out.push(']');
            out
        }
        Value::Object(map) => {
            let mut out = String::from("{");
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&json_string(key));
                out.push_str(": ");
                out.push_str(&serialize_spaced_json(item));
            }
            out.push('}');
            out
        }
    }
}

/// Canonical `mistral-common` tool object: fixed `type`/`function` key order, empty
/// description default, and `input_schema` aliases normalized to `parameters`.
fn render_mistral_tool(tool: &Value) -> String {
    let fn_obj = tool
        .get("function")
        .filter(|v| v.is_object())
        .unwrap_or(tool);
    let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
    let description = fn_obj
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    let parameters = fn_obj
        .get("parameters")
        .or_else(|| fn_obj.get("input_schema"))
        .cloned()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    let mut out = String::from("{\"type\": \"function\", \"function\": {\"name\": ");
    out.push_str(&json_string(name));
    out.push_str(", \"description\": ");
    out.push_str(&json_string(description));
    out.push_str(", \"parameters\": ");
    out.push_str(&serialize_spaced_json(&parameters));
    out.push_str("}}");
    out
}

fn render_mistral_tools_json(tools: &[Value]) -> String {
    let mut out = String::from("[");
    for (i, tool) in tools.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&render_mistral_tool(tool));
    }
    out.push(']');
    out
}

fn serialize_tool_arguments(val: &Value) -> String {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return "{}".to_string();
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(parsed) => serialize_spaced_json(&parsed),
                Err(_) => json_string(s),
            }
        }
        Value::Null => "{}".to_string(),
        other => serialize_spaced_json(other),
    }
}

/// Renders chat messages in Mistral 5 (`NemoChonk`) Tekken `v15` wire format:
/// `<s>` + `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` blocks for all system/developer
/// messages + optional `[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]`
/// + optional `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]`
/// + alternating `[INST]...[/INST]`, assistant (`[THINK]...[/THINK]` + content +
///   `[TOOL_CALLS]name[ARGS]{...}` + `</s>`), and `[TOOL_RESULTS]...[/TOOL_RESULTS]`.
///
/// System/developer messages are folded into the leading system section in their
/// original order, even when they appear mid-conversation or at the end of the
/// request (as Anthropic clients such as Claude Code send them). Tekken v15 only
/// treats `[SYSTEM_PROMPT]` as a prompt preamble; emitting it between turns or
/// immediately before generation causes NemoChonk to omit the `[TOOL_CALLS]`
/// marker and leak raw `ToolName[ARGS]{...}` syntax as plain text.
///
/// Tekken v13 and later (v15 included) do not encode call ids: mistral-common's
/// `InstructTokenizerV13` writes neither `[CALL_ID]` in a tool call nor `[CALL_ID]` /
/// `[TOOL_CONTENT]` in a tool result. Rendering them put tokens the model never saw in
/// every agent turn, and in long agent histories it copied the ids into its own calls
/// (`[TOOL_CALLS]read[ARGS]acall_80c3...":{...}`), which no parser can read.
pub(crate) fn render_mistral5_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(256);
    out.push_str("<s>");

    // Hoisted system/developer messages appear first in the prompt, so return
    // their input indices first; media extraction uses this order to match
    // placeholders in the rendered text.
    let mut system_messages = Vec::new();
    let mut turns = Vec::with_capacity(messages.len());
    let mut message_order = Vec::with_capacity(messages.len());
    let mut turn_indices = Vec::with_capacity(messages.len());
    for (idx, msg) in messages.iter().enumerate() {
        if matches!(msg.role.as_str(), "system" | "developer") {
            system_messages.push(msg);
            message_order.push(idx);
        } else {
            turns.push(msg);
            turn_indices.push(idx);
        }
    }
    message_order.extend(turn_indices);
    for msg in system_messages {
        out.push_str("[SYSTEM_PROMPT]");
        out.push_str(&msg.content);
        out.push_str("[/SYSTEM_PROMPT]");
    }

    if let Some(tools) = opts.tools
        && !tools.is_empty()
    {
        out.push_str("[AVAILABLE_TOOLS]");
        out.push_str(&render_mistral_tools_json(tools));
        out.push_str("[/AVAILABLE_TOOLS]");
    }

    if let Some(effort) = resolve_mistral_reasoning_effort(opts) {
        out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"");
        out.push_str(effort);
        out.push_str("\"}[/MODEL_SETTINGS]");
    }

    let mut pos = 0usize;
    while pos < turns.len() {
        let msg = turns[pos];
        let is_last = pos + 1 == turns.len();
        match msg.role.as_str() {
            "user" => {
                let mut content = msg.content.clone();
                while pos + 1 < turns.len() && turns[pos + 1].role == "user" {
                    pos += 1;
                    content.push_str("\n\n");
                    content.push_str(&turns[pos].content);
                }
                out.push_str("[INST]");
                out.push_str(&content);
                out.push_str("[/INST]");
            }
            "assistant" => {
                if let Some(ref reasoning) = msg.reasoning_content
                    && !reasoning.is_empty()
                {
                    out.push_str("[THINK]");
                    out.push_str(reasoning);
                    out.push_str("[/THINK]");
                }
                if !msg.content.is_empty() {
                    out.push_str(&msg.content);
                }
                if let Some(ref calls) = msg.tool_calls {
                    for tc in calls {
                        out.push_str("[TOOL_CALLS]");
                        out.push_str(&tc.function.name);
                        out.push_str("[ARGS]");
                        out.push_str(&serialize_tool_arguments(&tc.function.arguments));
                    }
                }
                if opts.add_generation_prompt || !is_last {
                    out.push_str("</s>");
                }
            }
            "tool" => {
                out.push_str("[TOOL_RESULTS]");
                out.push_str(&msg.content);
                out.push_str("[/TOOL_RESULTS]");
            }
            _ => {
                out.push_str("[INST]");
                out.push_str(&msg.content);
                out.push_str("[/INST]");
            }
        }
        pos += 1;
    }

    (out, message_order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::{
        ChatTemplateRenderer, MediaPart, TemplateFamily, TemplateFunctionCall, TemplateToolCall,
        VISION_PLACEHOLDER, VisionPixelBounds, detect_implicit_thinking, parse_image_url,
    };
    use crate::sampling_defaults::{
        ThinkingBudgetMask, find_close_think_token_for_family, find_open_think_token_for_family,
    };
    use crate::vision_input::collect_message_media_ordered;
    use onecat_engine::request::TokenMaskProvider;

    #[test]
    fn mistral5_chat_template_reasoning_effort_and_model_settings() {
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
        let msgs = vec![
            TemplateMessage::simple("system", "You are concise."),
            TemplateMessage::simple("user", "What is 2+2?"),
        ];

        // Default -> high reasoning effort.
        let r_default = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
        );
        assert_eq!(
            r_default.text,
            "<s>[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST]"
        );
        assert!(!r_default.implicit_thinking);

        // Explicit low / max effort.
        let r_low = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                reasoning_effort: Some("low"),
                ..Default::default()
            },
        );
        assert!(
            r_low
                .text
                .contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]")
        );

        let r_max = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                reasoning_effort: Some("max"),
                ..Default::default()
            },
        );
        assert!(
            r_max
                .text
                .contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]")
        );

        // enable_thinking=false or reasoning_effort="none" omits [MODEL_SETTINGS].
        let r_off = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            r_off.text,
            "<s>[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT][INST]What is 2+2?[/INST]"
        );

        let r_none = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                reasoning_effort: Some("none"),
                ..Default::default()
            },
        );
        assert!(!r_none.text.contains("[MODEL_SETTINGS]"));
    }

    #[test]
    fn mistral5_chat_template_tools_multiturn_and_assistant_prefill() {
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
        let tools = vec![json!({
            "name": "get_weather",
            "description": "Fetch weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        })];

        let mut assistant_call = TemplateMessage::simple("assistant", "");
        assistant_call.reasoning_content = Some("Need city weather.".to_string());
        assistant_call.tool_calls = Some(vec![TemplateToolCall {
            id: "call_abc12".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "get_weather".to_string(),
                arguments: json!({"city": "Paris"}),
            },
        }]);

        let mut tool_result = TemplateMessage::simple("tool", "{\"temp_c\":18}");
        tool_result.tool_call_id = Some("call_abc12".to_string());

        let msgs = vec![
            TemplateMessage::simple("user", "Weather in Paris?"),
            assistant_call,
            tool_result,
        ];
        let rendered = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                tools: Some(&tools),
                ..Default::default()
            },
        );
        assert!(rendered.text.contains("[AVAILABLE_TOOLS]"));
        assert!(rendered.text.contains("\"type\": \"function\""));
        assert!(rendered.text.contains("\"name\": \"get_weather\""));
        assert!(rendered.text.contains("[INST]Weather in Paris?[/INST]"));
        assert!(rendered.text.contains(
            "[THINK]Need city weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
        ));
        assert!(
            rendered
                .text
                .contains("[TOOL_RESULTS]{\"temp_c\":18}[/TOOL_RESULTS]")
        );

        // Assistant prefill without generation prompt keeps [THINK] open and omits </s>.
        let prefill_msgs = vec![
            TemplateMessage::simple("user", "Solve"),
            TemplateMessage::simple("assistant", "[THINK]Step 1"),
        ];
        let prefill = renderer.render(
            &prefill_msgs,
            &RenderOptions {
                add_generation_prompt: false,
                ..Default::default()
            },
        );
        assert!(prefill.text.ends_with("[/INST][THINK]Step 1"));
        assert!(prefill.implicit_thinking);
    }

    #[test]
    fn mistral5_chat_template_matches_official_v15_ordering_and_json() {
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
        let tools = vec![json!({"name": "ping", "parameters": {}})];
        let msgs = vec![
            TemplateMessage::simple("system", "s1"),
            TemplateMessage::simple("system", ""),
            TemplateMessage::simple("user", "u1"),
            TemplateMessage::simple("user", "u2"),
        ];
        let rendered = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                tools: Some(&tools),
                ..Default::default()
            },
        );
        assert_eq!(
            rendered.text,
            "<s>[SYSTEM_PROMPT]s1[/SYSTEM_PROMPT][SYSTEM_PROMPT][/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"ping\", \"description\": \"\", \"parameters\": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]u1\n\nu2[/INST]"
        );

        assert_eq!(
            serialize_tool_arguments(&Value::String("{\"a\":1,\"b\":[2,3]}".into())),
            "{\"a\": 1, \"b\": [2, 3]}"
        );
        assert_eq!(
            serialize_tool_arguments(&Value::String("not json".into())),
            "\"not json\""
        );
        assert_eq!(serialize_tool_arguments(&json!({"a": 1})), "{\"a\": 1}");
    }

    #[test]
    fn mistral5_folds_mid_and_trailing_system_messages_into_leading_prompt() {
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
        let tools = vec![json!({"name": "get_weather", "parameters": {}})];

        let mut assistant_call = TemplateMessage::simple("assistant", "");
        assistant_call.tool_calls = Some(vec![TemplateToolCall {
            id: "call_1".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "get_weather".to_string(),
                arguments: json!({"city": "Paris"}),
            },
        }]);
        let mut tool_result = TemplateMessage::simple("tool", "{\"temp_c\":18}");
        tool_result.tool_call_id = Some("call_1".to_string());

        let msgs = vec![
            TemplateMessage::simple("system", "base"),
            TemplateMessage::simple("user", "Weather?"),
            assistant_call,
            tool_result,
            TemplateMessage::simple("user", "Umbrella?"),
            TemplateMessage::simple("system", "style reminder"),
            TemplateMessage::simple("developer", "later reminder"),
        ];
        let rendered = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                tools: Some(&tools),
                ..Default::default()
            },
        );
        assert_eq!(
            rendered.text,
            "<s>[SYSTEM_PROMPT]base[/SYSTEM_PROMPT][SYSTEM_PROMPT]style reminder[/SYSTEM_PROMPT][SYSTEM_PROMPT]later reminder[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"\", \"parameters\": {}}}][/AVAILABLE_TOOLS][INST]Weather?[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>[TOOL_RESULTS]{\"temp_c\":18}[/TOOL_RESULTS][INST]Umbrella?[/INST]"
        );
        let first_inst = rendered
            .text
            .find("[INST]")
            .expect("rendered prompt has turns");
        assert!(!rendered.text[first_inst..].contains("[SYSTEM_PROMPT]"));

        // System messages between consecutive users are folded out before user merging.
        let merge_msgs = vec![
            TemplateMessage::simple("user", "u1"),
            TemplateMessage::simple("system", "mid reminder"),
            TemplateMessage::simple("user", "u2"),
        ];
        let merged = renderer.render(
            &merge_msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            merged.text,
            "<s>[SYSTEM_PROMPT]mid reminder[/SYSTEM_PROMPT][INST]u1\n\nu2[/INST]"
        );

        // A trailing system message must not close an assistant prefill.
        let prefill_msgs = vec![
            TemplateMessage::simple("user", "Solve"),
            TemplateMessage::simple("assistant", "[THINK]Step 1"),
            TemplateMessage::simple("system", "trailing reminder"),
        ];
        let prefill = renderer.render(
            &prefill_msgs,
            &RenderOptions {
                add_generation_prompt: false,
                enable_thinking: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            prefill.text,
            "<s>[SYSTEM_PROMPT]trailing reminder[/SYSTEM_PROMPT][INST]Solve[/INST][THINK]Step 1"
        );
        assert!(prefill.implicit_thinking);
    }

    #[test]
    fn mistral5_hoisted_system_media_follows_rendered_order() {
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
        let mut user = TemplateMessage::simple("user", format!("A:{VISION_PLACEHOLDER}"));
        user.media.push(MediaPart::Image {
            part: parse_image_url("https://example.com/a.png"),
            bounds: VisionPixelBounds::default(),
        });
        let mut system = TemplateMessage::simple("system", format!("S:{VISION_PLACEHOLDER}"));
        system.media.push(MediaPart::Image {
            part: parse_image_url("https://example.com/b.png"),
            bounds: VisionPixelBounds::default(),
        });

        let msgs = vec![user, system];
        let rendered = renderer.render(
            &msgs,
            &RenderOptions {
                enable_thinking: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            rendered.text,
            format!(
                "<s>[SYSTEM_PROMPT]S:{VISION_PLACEHOLDER}[/SYSTEM_PROMPT][INST]A:{VISION_PLACEHOLDER}[/INST]"
            )
        );
        assert_eq!(
            rendered.message_order.as_deref(),
            Some(&[1usize, 0usize][..])
        );

        let media = collect_message_media_ordered(&msgs, rendered.message_order.as_deref());
        assert_eq!(media.len(), 2);
        match (&media[0], &media[1]) {
            (MediaPart::Image { part: p0, .. }, MediaPart::Image { part: p1, .. }) => {
                assert_eq!(p0.url.as_deref(), Some("https://example.com/b.png"));
                assert_eq!(p1.url.as_deref(), Some("https://example.com/a.png"));
            }
            other => panic!("expected two ordered images, got {other:?}"),
        }
    }

    #[test]
    fn mistral5_detect_implicit_thinking_and_budget_tokens() {
        assert!(!detect_implicit_thinking("<s>[INST]hello[/INST]"));
        assert!(detect_implicit_thinking("<s>[INST]hello[/INST][THINK]"));
        assert!(detect_implicit_thinking(
            "<s>[INST]hello[/INST][THINK]drafting"
        ));
        assert!(!detect_implicit_thinking(
            "<s>[INST]hello[/INST][THINK]done[/THINK]Answer"
        ));
        assert!(!detect_implicit_thinking(
            "<s>[INST]q1[/INST][THINK]t1[/THINK]a1</s>[INST]q2[/INST]"
        ));

        assert_eq!(
            TemplateFamily::detect("mistral5", "deepseek-flash"),
            TemplateFamily::Mistral5
        );
        assert_eq!(
            TemplateFamily::detect("", "NemoChonk-Nano-95B-A7B-Preview"),
            TemplateFamily::Mistral5
        );
        assert_eq!(
            ParserFamily::detect("nemochonk", "rsi-qwen"),
            ParserFamily::Mistral5
        );
        assert_eq!(
            ParserFamily::from_override("mistral5"),
            Some(ParserFamily::Mistral5)
        );

        let mut vocab: Vec<String> = (0..40).map(|i| format!("<SPECIAL_{i}>")).collect();
        vocab[34] = "[THINK]".to_string();
        vocab[35] = "[/THINK]".to_string();
        assert_eq!(
            find_open_think_token_for_family(&vocab, ParserFamily::Mistral5),
            Some(34)
        );
        assert_eq!(
            find_close_think_token_for_family(&vocab, ParserFamily::Mistral5),
            Some((35, "[/THINK]"))
        );

        let mask =
            ThinkingBudgetMask::new(1, 35, "[/THINK]", false, None).with_open_think_token(Some(34));
        mask.on_token_committed(34);
        assert!(mask.allowed_token_mask("[THINK]", 40).is_none());
        mask.on_token_committed(10);
        let forced = mask.allowed_token_mask("[THINK]step0", 40).unwrap();
        assert_eq!(forced[35], 1);
        assert_eq!(forced.iter().filter(|&&b| b == 1).count(), 1);
        mask.on_token_committed(35);
        assert!(
            mask.allowed_token_mask("[THINK]step0[/THINK]answer", 40)
                .is_none()
        );
    }
}

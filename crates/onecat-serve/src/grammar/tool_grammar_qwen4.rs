// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Qwen4 XML `<function=...><parameter=...>...</function>` tool grammar builder.

use std::fmt::Write as _;

use super::tool_grammar::{
    ToolDefinition, ToolGrammarOptions, append_think_tag_rules, escape_lark_regex_literal,
    lark_literal,
};
use super::tool_grammar_xml::{XmlCallNeeds, XmlCallStyle, emit_tool_call_rules};

const PARAM_CLOSE_NL: &str = "\n</parameter>";

/// Generates a Qwen4 native XML `<tool_call>\n<function=...>\n<parameter=...>\n...\n</parameter>\n</function>\n</tool_call>`
/// `llguidance` Lark grammar matching Qwen4's own system prompt and `HermesQwenStreamParser`.
pub(super) fn build_qwen4_xml_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> Result<String, String> {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");

    if require_call {
        // Its encoder puts nothing between two calls: where a line break has to come, the model ends
        // its answer.
        let body_rhs = if opts.parallel_tool_calls {
            "tool_call (\"\\n\"? tool_call)*"
        } else {
            "tool_call"
        };
        let _ = writeln!(g, "body: {body_rhs}");
        let _ = writeln!(
            g,
            "tool_call: {} fn_call {}",
            lark_literal("<tool_call>\n"),
            lark_literal("\n</tool_call>")
        );
    } else {
        let open_esc = escape_lark_regex_literal("<tool_call>");
        let _ = writeln!(
            g,
            "body: SAFE_TEXT? | prefix_to_tc \"\\n\" fn_call {}",
            lark_literal("\n</tool_call>")
        );
        let _ = writeln!(g, "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){open_esc}(?s:.*)/");
        let _ = writeln!(g, "prefix_to_tc[lazy]: /(.|\\n)*{open_esc}/");
    }

    let alts: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
    let _ = writeln!(g, "fn_call: {}", alts.join(" | "));

    let pclose_esc = escape_lark_regex_literal("</parameter>");
    let style = XmlCallStyle {
        call_open: &|name| format!("<function={name}>"),
        call_close: "\n</function>",
        param_open: &|key, _| format!("\n<parameter={key}>\n"),
        param_close: PARAM_CLOSE_NL,
        forbidden_close: "</parameter>",
        forbid_frame_tags: true,
        str_close_rule: "q4_str_close",
        any_param_rule: "q4_any_param",
    };
    let XmlCallNeeds {
        str_close: mut needs_str_close,
        any_param: needs_any_param,
    } = emit_tool_call_rules(&mut g, tools, &style)?;

    if needs_any_param {
        needs_str_close = true;
        let _ = writeln!(
            g,
            "q4_any_param: {} Q4_IDENT {} q4_str_close",
            lark_literal("\n<parameter="),
            lark_literal(">\n")
        );
        g.push_str("Q4_IDENT: /[A-Za-z0-9_.\\-]+/\n");
    }
    if needs_str_close {
        // The stream parser treats these tags as frame boundaries. A free-form
        // string must not swallow a second call while waiting for its own close.
        g.push_str("q4_str_close[lazy]: Q4_STRING_END\n");
        let _ = writeln!(
            g,
            "Q4_STRING_END: /(?s:.*)\\n{pclose_esc}/ & ~/(?s:.*)<(parameter=|function=|\\/function>|\\/?tool_call>)(?s:.*)/"
        );
    }
    if opts.allow_optional_think {
        append_think_tag_rules(&mut g);
    }
    Ok(g)
}

#[cfg(test)]
mod tests {
    use onecat_engine::request::TokenMaskProvider;
    use serde_json::{Value, json};

    use crate::grammar::{
        JsonSchemaCompiler, ResponseFormat, ToolChoice, ToolGrammarOptions,
        active_structured_prefix, compile_tool_grammar,
    };
    use crate::parsers::{ParserFamily, parse_complete};

    #[test]
    fn single_call_string_cannot_consume_another_tool_frame() {
        let tools = [json!({
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
                "additionalProperties": false
            }
        })];
        let open = "<tool_call>\n<function=lookup>\n<parameter=key>\n";
        let close = "\n</parameter>\n</function>\n</tool_call>";
        let valid = format!("{open}A < B\n<item>42</item>{close}");
        let split = format!("{open}</function>\n</tool_call>{open}42{close}");
        let duplicate = format!("{open}<parameter=key>\n42{close}");
        assert!(
            compile_tool_grammar(
                Some(&tools),
                &ToolChoice::Auto,
                ToolGrammarOptions {
                    family: ParserFamily::Qwen4,
                    parallel_tool_calls: false,
                    allow_optional_think: false,
                },
            )
            .unwrap()
            .is_none()
        );
        for choice in [
            ToolChoice::Required,
            ToolChoice::Named("lookup".to_string()),
        ] {
            let constraint = compile_tool_grammar(
                Some(&tools),
                &choice,
                ToolGrammarOptions {
                    family: ParserFamily::Qwen4,
                    parallel_tool_calls: false,
                    allow_optional_think: false,
                },
            )
            .unwrap()
            .unwrap();
            assert!(constraint.validate(&valid).is_ok());
            assert!(constraint.validate(&split).is_err());
            assert!(constraint.validate(&duplicate).is_err());
            assert!(constraint.validate(&format!("{valid}{valid}")).is_err());
        }
    }

    #[test]
    fn test_qwen4_xml_tool_grammar_and_roundtrip() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string", "enum": ["Tokyo", "Paris"] },
                        "days": { "type": "integer" }
                    },
                    "required": ["city", "days"]
                }
            }
        })];
        let c = compile_tool_grammar(
            Some(&tools),
            &ToolChoice::Named("get_weather".to_string()),
            ToolGrammarOptions {
                family: ParserFamily::Qwen4,
                parallel_tool_calls: false,
                allow_optional_think: true,
            },
        )
        .unwrap()
        .unwrap();

        let ok = concat!(
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>\nTokyo\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        );
        let ok_think = format!("<think>plan</think>\n{ok}");
        let bad_enum = concat!(
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>\nLondon\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        );
        assert!(c.validate(ok).is_ok());
        assert!(c.validate(&ok_think).is_ok());
        assert!(c.validate(bad_enum).is_err());

        let parsed = parse_complete(ParserFamily::Qwen4, &ok_think, false, true, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("plan"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            json!({"city": "Tokyo", "days": 3})
        );
    }

    #[test]
    fn test_response_format_optional_thinking_qwen_gemma4_inkling2() {
        // 1. active_structured_prefix recognizes Gemma 4 & Inkling 2 thinking markers.
        assert!(active_structured_prefix("<|channel>thought\nplan", false, true).is_none());
        assert_eq!(
            active_structured_prefix("<|channel>thought\nplan<channel|>\n{\"a\":1}", false, true),
            Some("{\"a\":1}")
        );
        assert!(
            active_structured_prefix("<|message_model|><|content_thinking|>plan", false, true)
                .is_none()
        );
        assert_eq!(
            active_structured_prefix(
                "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>{\"a\":1}",
                false,
                true,
            ),
            Some("{\"a\":1}")
        );

        // 2. Qwen optional `<think>` allowed at step 0 alongside `{`.
        let qwen_vocab: Vec<String> = vec![
            "<think>".to_string(),
            "plan".to_string(),
            "</think>".to_string(),
            "{".to_string(),
            "\"ok\":true".to_string(),
            "}".to_string(),
            "<|im_end|>".to_string(),
        ];
        let qwen_c = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap()
            .with_optional_thinking(ParserFamily::Qwen)
            .with_vocab(qwen_vocab.clone())
            .with_eos_tokens(vec![6]);
        let m0 = TokenMaskProvider::allowed_token_mask(&qwen_c, "", qwen_vocab.len()).unwrap();
        assert_eq!(m0[0], 1, "step 0 must allow <think>");
        assert_eq!(m0[3], 1, "step 0 must allow {{");
        assert!(
            TokenMaskProvider::allowed_token_mask(&qwen_c, "<think>plan", qwen_vocab.len())
                .is_none()
        );
        let after = TokenMaskProvider::allowed_token_mask(
            &qwen_c,
            "<think>plan</think>\n{",
            qwen_vocab.len(),
        )
        .unwrap();
        assert_eq!(after[4], 1);
        assert_eq!(after[5], 1);

        // 3. Gemma 4 optional `<|channel>thought...<channel|>` allowed at step 0 alongside `{`.
        let g4_vocab: Vec<String> = vec![
            "<|channel>thought".to_string(),
            "plan".to_string(),
            "<channel|>".to_string(),
            "{".to_string(),
            "\"ok\":true".to_string(),
            "}".to_string(),
            "<turn|>".to_string(),
        ];
        let g4_c = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap()
            .with_optional_thinking(ParserFamily::Gemma4)
            .with_vocab(g4_vocab.clone())
            .with_eos_tokens(vec![6]);
        let g4_m0 = TokenMaskProvider::allowed_token_mask(&g4_c, "", g4_vocab.len()).unwrap();
        assert_eq!(g4_m0[0], 1, "Gemma 4 step 0 must allow <|channel>thought");
        assert_eq!(g4_m0[3], 1, "Gemma 4 step 0 must allow {{");
        assert!(
            TokenMaskProvider::allowed_token_mask(&g4_c, "<|channel>thought\nplan", g4_vocab.len())
                .is_none()
        );
        let g4_after = TokenMaskProvider::allowed_token_mask(
            &g4_c,
            "<|channel>thought\nplan<channel|>{",
            g4_vocab.len(),
        )
        .unwrap();
        assert_eq!(g4_after[4], 1);

        // 4. Inkling 2 tool grammar allows optional `<|message_model|>` before `<|content_thinking|>`.
        let ink_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "calc",
                "parameters": {
                    "type": "object",
                    "x-guidance": { "whitespace_flexible": false },
                    "properties": { "expr": { "type": "string" } },
                    "required": ["expr"],
                    "additionalProperties": false
                }
            }
        })];
        let ink = compile_tool_grammar(
            Some(&ink_tools),
            &ToolChoice::Named("calc".to_string()),
            ToolGrammarOptions {
                family: ParserFamily::Inkling2,
                parallel_tool_calls: false,
                allow_optional_think: true,
            },
        )
        .unwrap()
        .unwrap();
        let with_msg_model = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|>calc<|content_invoke_tool_json|>{\"name\": \"calc\", \"args\": {\"expr\":\"2+2\"}}<|end_message|>";
        let without_msg_model = "<|content_thinking|>plan<|end_message|><|message_model|>calc<|content_invoke_tool_json|>{\"name\": \"calc\", \"args\": {\"expr\":\"2+2\"}}<|end_message|>";
        assert!(ink.validate(with_msg_model).is_ok());
        assert!(ink.validate(without_msg_model).is_ok());
    }
}

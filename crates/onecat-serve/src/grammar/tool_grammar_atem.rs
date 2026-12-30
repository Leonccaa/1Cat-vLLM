// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Muse-Glimmer Harmony + ATEM XML `<atem:function_calls>` tool & JSON grammars.

use std::fmt::Write as _;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::TokTrie;
use serde_json::Value;

use super::tool_grammar::{
    ToolDefinition, ToolGrammarOptions, escape_lark_regex_literal, lark_literal,
};
use super::tool_grammar_xml::{XmlCallNeeds, XmlCallStyle, emit_tool_call_rules};

const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";

/// Harmony markers spelled out, for vocabularies without the control tokens.
const MUSE_MARKERS_TEXT: &str = r#"muse_start: "<|start|>assistant"
muse_message: "<|message|>"
muse_eom: "<|eom|>"
muse_think_close[lazy]: /(.|\n)*<\|eom\|>/
muse_commentary_close[lazy]: MUSE_COMMENTARY_END
MUSE_COMMENTARY_END: /(?s:.*)<\|eom\|>/ & ~/(?s:.*)<atem:function_calls>(?s:.*)/
"#;
/// The same rules on the control tokens, which text rules and JSON strings never match.
/// A thought may not spell out `<|eom|>` or `<|eot|>` either: the parser would end it there.
const MUSE_MARKERS_TOKENS: &str = r#"muse_start: <|start|> "assistant"
muse_message: <|message|>
muse_eom: <|eom|>
muse_think_close: MUSE_THOUGHT <|eom|>
MUSE_THOUGHT: /(?s:.*)/ & ~/(?s:.*)<\|eo[mt]\|>(?s:.*)/
muse_commentary_close: MUSE_COMMENTARY <|eom|>
MUSE_COMMENTARY: MUSE_THOUGHT & ~/(?s:.*)<atem:function_calls>(?s:.*)/
"#;

/// Moves a Muse-Glimmer grammar onto the control tokens when the vocabulary has them.
pub(super) fn use_control_tokens(grammar: &mut TopLevelGrammar, trie: &TokTrie) {
    let known = |name| trie.get_special_token(name).is_some();
    for g in &mut grammar.grammars {
        if let Some(lark) = &mut g.lark_grammar
            && let Some(rules) = lark.strip_suffix(MUSE_MARKERS_TEXT)
            && ["<|start|>", "<|message|>", "<|eom|>"]
                .into_iter()
                .all(known)
        {
            *lark = format!("{rules}{MUSE_MARKERS_TOKENS}");
        }
    }
}

fn escape_xml_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Appends Muse-Glimmer Harmony optional `to=self<|message|>...<|eom|>` thinking + `to=user`
/// header rules for structured JSON outputs (`build_json_with_optional_thinking_lark`).
pub(super) fn append_muse_harmony_json_rules(g: &mut String, schema_str: &str) {
    g.push_str("start: muse_start? (think_block muse_start)? muse_user_hdr? WS? body muse_eom?\n");
    let _ = writeln!(g, "body: %json {schema_str}");
    g.push_str("think_block: (\" to=self\" | \"to=self\") muse_message muse_think_close\n");
    g.push_str("muse_user_hdr: (\" to=user\" | \"to=user\") muse_message\n");
    g.push_str("WS: /[ \\t\\r\\n]+/\n");
    g.push_str(MUSE_MARKERS_TEXT);
}

/// Generates a Muse-Glimmer native Harmony + ATEM XML
/// `<atem:function_calls>\n<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>\n</atem:function_calls>`
/// `llguidance` Lark grammar matching `MuseGlimmerAtemStreamParser`. The turn has to call tools,
/// or may instead give the user an answer that matches the JSON Schema `answer`.
pub(super) fn build_muse_glimmer_atem_lark(
    tools: &[ToolDefinition],
    answer: Option<&Value>,
    opts: ToolGrammarOptions,
) -> Result<String, String> {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "muse_start? (think_block muse_start)? body muse_eom?"
    } else {
        "muse_start? body muse_eom?"
    };
    let _ = writeln!(g, "start: {start_rhs}");

    // Every call is its own message, addressed to its tool. The model announces the calls
    // in a commentary message first.
    let calls = if opts.parallel_tool_calls {
        "(commentary muse_start)? fn_msg (muse_eom muse_start fn_msg)*"
    } else {
        "(commentary muse_start)? fn_msg"
    };
    let commentary_body = if let Some(schema) = answer {
        let _ = writeln!(g, "body: answer | {calls}");
        let _ = writeln!(
            g,
            "answer: \" to=user\" muse_message json\njson: %json {schema}"
        );
        // Commentary would be visible text next to the calls, where a client expects JSON or
        // nothing. The message stays, empty: without it the model tends to pick a wrong tool.
        "muse_eom"
    } else {
        let _ = writeln!(g, "body: {calls}");
        // The announcement must not open a call the grammar cannot check.
        "muse_commentary_close"
    };
    let _ = writeln!(
        g,
        "commentary: \" to=commentary\" muse_message {commentary_body}"
    );
    let msgs: Vec<String> = (0..tools.len()).map(|i| format!("msg_{i}")).collect();
    let _ = writeln!(g, "fn_msg: {}", msgs.join(" | "));
    for (i, tool) in tools.iter().enumerate() {
        let _ = writeln!(
            g,
            "msg_{i}: {} muse_message {} call_{i} {}",
            lark_literal(&format!(" to={}", tool.name)),
            lark_literal("<atem:function_calls>\n"),
            lark_literal("\n</atem:function_calls>")
        );
    }

    let pclose_esc = escape_lark_regex_literal(ATEM_PARAM_CLOSE);
    let style = XmlCallStyle {
        call_open: &|name| format!("<atem:invoke name=\"{}\">", escape_xml_attr(name)),
        call_close: "\n</atem:invoke>",
        param_open: &|key, _| format!("\n<atem:parameter name=\"{}\">", escape_xml_attr(key)),
        param_close: ATEM_PARAM_CLOSE,
        forbidden_close: ATEM_PARAM_CLOSE,
        forbid_frame_tags: false,
        str_close_rule: "atem_str_close",
        any_param_rule: "atem_any_param",
    };
    let XmlCallNeeds {
        str_close: mut needs_str_close,
        any_param: needs_any_param,
    } = emit_tool_call_rules(&mut g, tools, &style)?;

    if needs_any_param {
        needs_str_close = true;
        let _ = writeln!(
            g,
            "atem_any_param: {} ATEM_IDENT {} atem_str_close",
            lark_literal("\n<atem:parameter name=\""),
            lark_literal("\">")
        );
        g.push_str("ATEM_IDENT: /[^\"<>\\n]+/\n");
    }
    if needs_str_close {
        g.push_str("atem_str_close[lazy]: ATEM_STRING_END\n");
        let _ = writeln!(
            g,
            "ATEM_STRING_END: /(?s:.*){pclose_esc}/ & ~/(?s:.*)<(atem:parameter|\\/?atem:(invoke|function_calls))(?s:.*)/"
        );
    }
    if opts.allow_optional_think {
        g.push_str("think_block: \" to=self\" muse_message muse_think_close\n");
    }
    g.push_str(MUSE_MARKERS_TEXT);
    Ok(g)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};
    use crate::grammar::tool_grammar::build_json_with_optional_thinking_lark;
    use crate::grammar::{
        JsonSchemaCompiler, ResponseFormat, ToolChoice, ToolGrammarOptions, build_tool_lark,
        compile_tool_grammar, extract_tool_definitions, resolve_active_mask_constraint,
    };
    use crate::grammar_tok::{build_parser_factory_from_vocab, unpack_bitmask_u32};
    use crate::openai::openai_prompt::{ChatPromptInput, prepare_chat_prompt};
    use crate::parsers::{ParserFamily, parse_complete};

    #[test]
    fn muse_glimmer_messages_are_bound_to_their_recipient() {
        let tools = ["ls", "pwd"].map(|name| {
            json!({
                "name": name,
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            })
        });
        let forced = |parallel_tool_calls| {
            let opts = ToolGrammarOptions {
                family: ParserFamily::MuseGlimmer,
                parallel_tool_calls,
                allow_optional_think: true,
            };
            compile_tool_grammar(Some(&tools), &ToolChoice::Required, opts)
                .unwrap()
                .unwrap()
        };
        let call = |to: &str, name: &str| {
            format!(
                " to={to}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n</atem:invoke>\n</atem:function_calls>"
            )
        };
        let one = call("ls", "ls");
        let two = format!("{one}<|eom|><|start|>assistant{}", call("pwd", "pwd"));
        let parsed = parse_complete(ParserFamily::MuseGlimmer, &two, false, true, true);
        assert_eq!(parsed.tool_calls.len(), 2);
        assert!(forced(true).validate(&two).is_ok());
        assert!(forced(false).validate(&one).is_ok());
        assert!(forced(false).validate(&two).is_err());
        assert!(forced(true).validate(&call("pwd", "ls")).is_err());
        let announced =
            |text: &str| format!(" to=commentary<|message|>{text}<|eom|><|start|>assistant{one}");
        assert!(forced(false).validate(&announced("Listing.")).is_ok());
        assert!(
            forced(false)
                .validate(&announced("<atem:function_calls>"))
                .is_err()
        );

        let grammar = build_json_with_optional_thinking_lark(
            &json!({ "type": "object" }),
            ParserFamily::MuseGlimmer,
        );
        let answer = JsonSchemaCompiler::compile(&ResponseFormat::Grammar { grammar })
            .unwrap()
            .unwrap();
        let turn =
            |to| format!(" to=self<|message|>hm<|eom|><|start|>assistant to={to}<|message|>{{}}");
        assert!(answer.validate(&turn("user")).is_ok());
        assert!(answer.validate(&turn("self")).is_err());
    }

    #[test]
    fn muse_glimmer_required_and_named_tool_grammar_uses_atem_and_harmony() {
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "include_idle": { "type": "boolean" }
                    },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        })];
        let defs = extract_tool_definitions(&tools);
        let lark = build_tool_lark(
            &defs,
            true,
            ToolGrammarOptions {
                family: ParserFamily::MuseGlimmer,
                parallel_tool_calls: false,
                allow_optional_think: true,
            },
        )
        .unwrap();
        assert!(lark.contains("<atem:function_calls>"), "{lark}");
        assert!(
            lark.contains("<atem:invoke name=\\\"get_weather\\\">"),
            "{lark}"
        );
        assert!(lark.contains("to=self"), "{lark}");
        assert!(!lark.contains("<tool_call>"), "{lark}");

        let compiled = compile_tool_grammar(
            Some(&tools),
            &ToolChoice::Required,
            ToolGrammarOptions {
                family: ParserFamily::MuseGlimmer,
                parallel_tool_calls: true,
                allow_optional_think: true,
            },
        )
        .unwrap();
        assert!(compiled.is_some());

        let sample = " to=self<|message|>Checking weather.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n<atem:parameter name=\"include_idle\">True</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let parsed = parse_complete(ParserFamily::MuseGlimmer, sample, false, true, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("Checking weather."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["include_idle"], true);
    }

    #[test]
    fn muse_glimmer_required_tool_grammar_accepts_string_arguments() {
        let vocab: Vec<String> = (0..128u8)
            .map(|b| char::from(b).to_string())
            .chain(["<eos>".to_string()])
            .collect();
        let factory = build_parser_factory_from_vocab(&vocab, &[128]).unwrap();
        let tools = [json!({
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
                "additionalProperties": false
            }
        })];
        let opts = ToolGrammarOptions::new(ParserFamily::MuseGlimmer);
        let mask = compile_tool_grammar(Some(&tools), &ToolChoice::Required, opts)
            .unwrap()
            .unwrap()
            .instantiate(&factory, vocab.len(), true, false)
            .unwrap();
        let allowed = |prefix: &str, id: usize| {
            let words = mask.bitmask_for_prefix(prefix, vocab.len()).unwrap();
            unpack_bitmask_u32(&words, vocab.len())[id] == 1
        };
        let call = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">a<b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        for (i, c) in call.char_indices() {
            assert!(allowed(&call[..i], c as usize), "{:?}", &call[..=i]);
        }
        assert!(allowed(call, 128));
        // A value still cannot close the call around it.
        let prefix = format!("{}</atem:invok", &call[..call.find("a<b").unwrap()]);
        assert!(allowed(&prefix, b'x' as usize));
        assert!(!allowed(&prefix, b'e' as usize));
    }

    #[test]
    fn muse_glimmer_json_format_leaves_auto_turns_free_to_call_tools() {
        let tool = |name: &str| {
            json!({ "type": "function", "function": { "name": name, "parameters": {
                "type": "object",
                "properties": { "$top": { "type": "array", "uniqueItems": true } }
            } } })
        };
        let call = |name: &str| {
            format!(
                " to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter name=\"$top\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
            )
        };
        let next = "<|eom|><|start|>assistant";
        let two = format!("{}{next}{}", call("ls"), call("pwd"));
        let announced = |text| format!(" to=commentary<|message|>{text}{next}{}", call("ls"));
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::MuseGlimmer)
                .unwrap();
        let schema = json!({ "properties": { "a": { "type": "integer" } }, "required": ["a"] });
        for (format, wrong) in [
            (json!({ "type": "json_object" }), "[1]"),
            (
                json!({ "type": "json_schema", "schema": schema }),
                "{\"a\": \"1\"}",
            ),
        ] {
            let format: ResponseFormat = serde_json::from_value(format).unwrap();
            let accepts = |parallel_tool_calls, turn: &str| {
                let input = ChatPromptInput {
                    messages: serde_json::from_value(json!([{ "role": "user", "content": "hi" }]))
                        .unwrap(),
                    tools: Some(vec![tool("ls"), tool("pwd")]),
                    tool_choice: None,
                    parallel_tool_calls: Some(parallel_tool_calls),
                    response_format: Some(format.clone()),
                    enable_thinking: None,
                    reasoning_effort: None,
                    chat_template_kwargs: None,
                    add_generation_prompt: true,
                    min_pixels: None,
                    max_pixels: None,
                };
                let p = prepare_chat_prompt(&renderer, ParserFamily::MuseGlimmer, input).unwrap();
                let (tool, response) = (p.tool_constraint.as_ref(), p.constraint.as_ref());
                let mask = resolve_active_mask_constraint(&p.tool_choice, tool, response).unwrap();
                mask.validate(turn).is_ok()
            };
            assert!(accepts(true, &two));
            assert!(accepts(false, &call("ls")));
            assert!(!accepts(false, &two));
            assert!(!accepts(true, &call("rm")));
            assert!(accepts(true, " to=user<|message|>{\"a\": 1}"));
            assert!(!accepts(true, &format!(" to=user<|message|>{wrong}")));
            // The text of a commentary message would end up in `content`, which is for the JSON.
            assert!(accepts(true, &announced("")));
            assert!(!accepts(true, &announced("Listing.")));
        }
    }
}

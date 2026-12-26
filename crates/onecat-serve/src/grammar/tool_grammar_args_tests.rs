// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The order of the arguments in a forced tool call, in the XML and in the JSON families.

use serde_json::json;

use super::{ToolChoice, ToolGrammarOptions, compile_tool_grammar};
use crate::parsers::ParserFamily;

/// A call of `Lookup` with these arguments, `(name, value, is it text)`, as the family writes it.
fn call(family: ParserFamily, params: &[(&str, &str, bool)]) -> String {
    let xml = |open: fn(&str, bool) -> String, close: &str| -> String {
        let one = |&(key, value, text): &(&str, &str, bool)| {
            format!("{}{value}{close}\n", open(key, text))
        };
        params.iter().map(one).collect()
    };
    let json: Vec<String> = params
        .iter()
        .map(|&(key, value, text)| match text {
            true => format!("\"{key}\": \"{value}\""),
            false => format!("\"{key}\": {value}"),
        })
        .collect();
    let json = format!("{{{}}}", json.join(", "));
    match family {
        ParserFamily::Qwen4 => format!(
            "<tool_call>\n<function=Lookup>\n{}</function>\n</tool_call>",
            xml(|key, _| format!("<parameter={key}>\n"), "\n</parameter>")
        ),
        ParserFamily::DeepSeekV41 => format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Lookup\">\n{}</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            xml(
                |key, text| format!("<｜DSML｜ parameter name=\"{key}\" string=\"{text}\">"),
                "</｜DSML｜ parameter>"
            )
        ),
        ParserFamily::DeepSeekV32 => format!(
            "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"Lookup\">\n{}</｜DSML｜invoke>\n</｜DSML｜function_calls>",
            xml(
                |key, text| format!("<｜DSML｜parameter name=\"{key}\" string=\"{text}\">"),
                "</｜DSML｜parameter>"
            )
        ),
        ParserFamily::Mistral5 => format!("[TOOL_CALLS]Lookup[ARGS]{json}"),
        ParserFamily::Qwen => {
            format!("<tool_call>\n{{\"name\": \"Lookup\", \"arguments\": {json}}}\n</tool_call>")
        }
        ParserFamily::Inkling2 => format!(
            "<|message_model|>Lookup<|content_invoke_tool_json|>{{\"name\": \"Lookup\", \"args\": {json}}}<|end_message|>"
        ),
        _ => unreachable!("no call of this family here"),
    }
}

/// A model writes its arguments in the order that suits it. An optional one that the rules want
/// earlier than the model writes it is lost.
#[test]
fn a_forced_call_takes_optional_arguments_anywhere() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "note": {"type": "string"},
                    "from": {"type": "string"},
                    "amount": {"type": "integer"},
                    "at": {"type": "string"}
                },
                "required": ["from", "to"]
            }
        }
    })];
    let [to, note, from, amount, at] = [
        ("to", "b", true),
        ("note", "rent", true),
        ("from", "a", true),
        ("amount", "3", false),
        ("at", "noon", true),
    ];
    for family in [
        ParserFamily::Qwen4,
        ParserFamily::DeepSeekV41,
        ParserFamily::DeepSeekV32,
        ParserFamily::Mistral5,
        ParserFamily::Qwen,
        ParserFamily::Inkling2,
    ] {
        let options = ToolGrammarOptions {
            family,
            parallel_tool_calls: false,
            allow_optional_think: false,
        };
        let forced = compile_tool_grammar(Some(&tools), &ToolChoice::Required, options)
            .expect("compile")
            .expect("constraint");
        let takes = |params: &[(&str, &str, bool)]| forced.validate(&call(family, params)).is_ok();
        let name = family.as_str();
        assert!(takes(&[to, note, from, amount, at]), "{name}: as declared");
        assert!(takes(&[to, from]), "{name}: the required ones alone");
        assert!(
            takes(&[at, amount, to, from, note]),
            "{name}: optional first"
        );
        assert!(takes(&[to, at, note, from]), "{name}: optional between");
        assert!(!takes(&[to, note]), "{name}: a required one is missing");
        assert!(!takes(&[to, from, ("on", "x", true)]), "{name}: unknown");
        assert!(
            !takes(&[to, from, ("amount", "\"3\"", false)]),
            "{name}: type"
        );
    }
}

/// The same for a tool that asks for nothing.
#[test]
fn a_forced_call_takes_the_arguments_of_a_tool_without_required_ones() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "additionalProperties": false
            }
        }
    })];
    let options = ToolGrammarOptions {
        family: ParserFamily::Mistral5,
        parallel_tool_calls: false,
        allow_optional_think: false,
    };
    let forced = compile_tool_grammar(Some(&tools), &ToolChoice::Required, options)
        .expect("compile")
        .expect("constraint");
    let takes = |json| {
        forced
            .validate(&format!("[TOOL_CALLS]Lookup[ARGS]{json}"))
            .is_ok()
    };
    for good in [
        "{}",
        "{\"b\": 1}",
        "{\"b\":1,\"a\":2}",
        "{ \"a\": 1, \"b\": 2 }",
    ] {
        assert!(takes(good), "{good}");
    }
    for bad in [
        "{\"a\": 1,}",
        "{,\"a\": 1}",
        "{\"a\": 1 \"b\": 2}",
        "{\"c\": 1}",
    ] {
        assert!(!takes(bad), "{bad}");
    }
}

// SPDX-License-Identifier: Apache-2.0
// Tests for the GLM tool grammar (`tool_grammar_glm.rs`): what `tool_choice` required or a named
// function lets the model write, checked against the text the GLM chat template renders and
// against what `GlmToolStreamParser` reads back.

use serde_json::{Value, json};

use crate::grammar::{StructuredConstraint, ToolChoice, ToolGrammarOptions, compile_tool_grammar};
use crate::parsers::{ParserFamily, parse_complete};

fn tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"},
                "units": {"type": "string", "enum": ["c", "f"]},
                "days": {"type": "integer"},
                "verbose": {"type": "boolean"},
                "details": {"type": "object", "properties": {
                    "hourly": {"type": "boolean"},
                    "levels": {"type": "array", "items": {"type": "string"}}
                }}
            }, "required": ["city", "days"]}
        }}),
        json!({"type": "function", "function": {
            "name": "send_note",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                           "required": ["text"], "additionalProperties": false}
        }}),
        json!({"type": "function", "function": {
            "name": "get_current_date",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": false}
        }}),
        json!({"type": "function", "function": {
            "name": "free_form",
            "parameters": {"type": "object", "properties": {}}
        }}),
    ]
}

fn compile(choice: &ToolChoice, parallel: bool, think: bool) -> StructuredConstraint {
    compile_tool_grammar(
        Some(&tools()),
        choice,
        ToolGrammarOptions {
            family: ParserFamily::Glm,
            parallel_tool_calls: parallel,
            allow_optional_think: think,
        },
    )
    .unwrap()
    .unwrap()
}

/// The call text of `get_weather` as the template renders it (`tojson` for non-strings).
const WEATHER: &str = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Köln</arg_value>\
    <arg_key>days</arg_key><arg_value>3</arg_value>\
    <arg_key>details</arg_key><arg_value>{\"hourly\": true, \"levels\": [\"c\", \"f\"]}</arg_value>\
    </tool_call>";
const NOTE: &str = "<tool_call>send_note<arg_key>text</arg_key><arg_value>Zeile 1\nZeile \"2\" ü</arg_value></tool_call>";
const DATE: &str = "<tool_call>get_current_date</tool_call>";

#[test]
fn required_enforces_a_call_and_accepts_the_template_rendering() {
    let c = compile(&ToolChoice::Required, false, false);
    for ok in [WEATHER, NOTE, DATE, &format!("\n{NOTE}")] {
        assert!(c.validate(ok).is_ok(), "{ok:?}");
    }
    for bad in [
        "Ich antworte nur mit Text.",
        "",
        "<tool_call>unknown_tool</tool_call>",
        // required argument missing
        "<tool_call>send_note</tool_call>",
        // enum violated, wrong type for an integer, text where JSON belongs
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>x</arg_value><arg_key>units</arg_key><arg_value>k</arg_value><arg_key>days</arg_key><arg_value>1</arg_value></tool_call>",
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>x</arg_value><arg_key>days</arg_key><arg_value>drei</arg_value></tool_call>",
        // closed parameter set
        "<tool_call>send_note<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>x</arg_key><arg_value>b</arg_value></tool_call>",
        // text after the call
        &format!("{NOTE} Fertig."),
    ] {
        assert!(c.validate(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn parallel_calls_follow_each_other_directly_only_when_allowed() {
    let two = format!("{WEATHER}{NOTE}");
    assert!(
        compile(&ToolChoice::Required, true, false)
            .validate(&two)
            .is_ok()
    );
    assert!(
        compile(&ToolChoice::Required, false, false)
            .validate(&two)
            .is_err()
    );
}

#[test]
fn named_enforces_exactly_that_function() {
    let c = compile(&ToolChoice::Named("send_note".to_string()), false, false);
    assert!(c.validate(NOTE).is_ok());
    for other in [WEATHER, DATE] {
        assert!(c.validate(other).is_err());
    }
    let date = compile(
        &ToolChoice::Named("get_current_date".to_string()),
        false,
        false,
    );
    assert!(date.validate(DATE).is_ok());
    assert!(date.validate(NOTE).is_err());
}

#[test]
fn free_string_value_cannot_contain_its_own_close_tag() {
    let c = compile(&ToolChoice::Named("send_note".to_string()), false, false);
    let embedded = "<tool_call>send_note<arg_key>text</arg_key><arg_value>a</arg_value>b</arg_value></tool_call>";
    assert!(c.validate(embedded).is_err());
    let tool_tag = "<tool_call>send_note<arg_key>text</arg_key><arg_value>a </tool_call> b</arg_value></tool_call>";
    assert!(c.validate(tool_tag).is_ok());
}

#[test]
fn tools_without_declared_properties_take_free_form_arguments() {
    let c = compile(&ToolChoice::Named("free_form".to_string()), false, false);
    for ok in [
        "<tool_call>free_form</tool_call>",
        "<tool_call>free_form<arg_key>any_key</arg_key><arg_value>whatever 1</arg_value><arg_key>b</arg_key><arg_value>x</arg_value></tool_call>",
    ] {
        assert!(c.validate(ok).is_ok(), "{ok:?}");
    }
    assert!(
        c.validate("<tool_call>get_current_date</tool_call>")
            .is_err()
    );
}

#[test]
fn optional_reasoning_block_before_the_call() {
    let c = compile(&ToolChoice::Required, false, true);
    assert!(c.validate(&format!("<think>plan</think>{NOTE}")).is_ok());
    assert!(c.validate(&format!("<think>plan</think>\n{NOTE}")).is_ok());
    assert!(c.validate(NOTE).is_ok());
    assert!(c.validate("<think>plan</think>nur Text").is_err());
}

#[test]
fn accepted_text_parses_back_to_the_same_call() {
    let c = compile(&ToolChoice::Required, true, true);
    let text = format!("<think>plan</think>\n{WEATHER}{NOTE}");
    assert!(c.validate(&text).is_ok());
    let parsed = parse_complete(ParserFamily::Glm, &text, false, true, true);
    assert_eq!(parsed.reasoning.as_deref(), Some("plan"));
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"city": "Köln", "days": 3, "details": {"hourly": true, "levels": ["c", "f"]}})
    );
    assert_eq!(parsed.tool_calls[1].name, "send_note");
}

#[test]
fn auto_has_no_constraint() {
    let none = compile_tool_grammar(
        Some(&tools()),
        &ToolChoice::Auto,
        ToolGrammarOptions::new(ParserFamily::Glm),
    )
    .unwrap();
    assert!(none.is_none());
}

#[test]
fn optional_calls_are_not_supported() {
    use crate::grammar::tool_grammar::{build_tool_lark, extract_tool_definitions};
    let defs = extract_tool_definitions(&tools());
    let opts = ToolGrammarOptions::new(ParserFamily::Glm);
    assert!(build_tool_lark(&defs, false, opts).is_err());
    assert!(build_tool_lark(&defs, true, opts).is_ok());
}

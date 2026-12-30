// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Checkpoint templates render byte for byte as with `transformers` (fixtures under
//! `testdata/chat_templates`), and what cannot be rendered is an error.

use std::fs;
use std::path::{Path, PathBuf};

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use super::*;
use crate::openai_types::ChatMessage;
use crate::parsers::{ParserFamily, ToolParamSchemaIndex, parse_complete_with_finish_and_tools};

fn fixture(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/chat_templates")
        .join(name);
    fs::read_to_string(path).unwrap()
}

fn fixture_json(name: &str) -> Value {
    serde_json::from_str(&fixture(name)).unwrap()
}

fn renderer(model: &str) -> ChatTemplateRenderer {
    ChatTemplateRenderer::from_template_str(
        Some(&fixture(&format!("{model}.jinja"))),
        "",
        "",
        TemplateFamily::QwenChatMl,
    )
    .unwrap()
}

fn render(
    renderer: &ChatTemplateRenderer,
    messages: &Value,
    tools: Option<&Value>,
) -> Result<String, String> {
    let raw: Vec<ChatMessage> = serde_json::from_value(messages.clone()).unwrap();
    let messages = ChatMessage::try_into_template_messages(raw)?;
    let options = RenderOptions {
        add_generation_prompt: true,
        tools: tools.map(|t| t.as_array().unwrap().as_slice()),
        ..RenderOptions::default()
    };
    Ok(renderer.render(&messages, &options)?.text)
}

fn assert_matches_transformers(model: &str) {
    let renderer = renderer(model);
    let cases = fixture_json("cases.json");
    let expected = fixture_json(&format!("{model}.expected.json"));
    let mut differing = Vec::new();
    for (name, case) in cases.as_object().unwrap() {
        let got = render(&renderer, &case["messages"], case.get("tools"));
        let want = expected[name].as_str().unwrap();
        if got.as_deref() != Ok(want) {
            differing.push(format!("{name}\n--- want\n{want}\n--- got\n{got:?}"));
        }
    }
    assert!(differing.is_empty(), "{model}: {}", differing.join("\n"));
}

#[test]
fn glm_template_renders_as_transformers_does() {
    assert_matches_transformers("glm-5.3-flash");
}

#[test]
fn qwen_template_renders_as_transformers_does() {
    assert_matches_transformers("qwen3.8-27b");
}

/// Parses what the model generated after `prompt`, sends it back as the client does, and checks
/// that the next prompt continues the old one byte for byte.
fn assert_generated_call_renders_back(model: &str, family: ParserFamily, generated: &str) {
    let renderer = renderer(model);
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object",
        "properties": {"zeta": {"type": "integer"}, "ort": {"type": "string"},
                       "filter": {"type": "object"}}}}}]);
    let question = json!({"role": "user", "content": "Wie wird das Wetter in Köln?"});
    let prompt = render(&renderer, &json!([question]), Some(&tools)).unwrap();

    let parsed = parse_complete_with_finish_and_tools(
        family,
        generated,
        true,
        true,
        true,
        FinishReason::Stop,
        ToolParamSchemaIndex::from_raw_tools(Some(tools.as_array().unwrap())),
    );
    assert_eq!(parsed.tool_calls.len(), 1, "{parsed:?}");
    let call = &parsed.tool_calls[0];
    let turn = json!({
        "role": "assistant",
        "content": parsed.content,
        "reasoning_content": parsed.reasoning,
        "tool_calls": [{"id": call.id, "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments}}],
    });
    let result = json!({"role": "tool", "tool_call_id": call.id, "content": "Regen"});
    let next = render(&renderer, &json!([question, turn, result]), Some(&tools)).unwrap();

    let so_far = format!("{prompt}{generated}");
    assert!(
        next.starts_with(&so_far),
        "--- generated\n{so_far}\n--- rendered back\n{next}"
    );
}

#[test]
fn glm_generated_call_renders_back_byte_for_byte() {
    assert_generated_call_renders_back(
        "glm-5.3-flash",
        ParserFamily::Glm,
        "Ort ist Köln.</think>Ich sehe nach.<tool_call>get_weather\
         <arg_key>zeta</arg_key><arg_value>3</arg_value>\
         <arg_key>ort</arg_key><arg_value>Köln <'&'> ö</arg_value>\
         <arg_key>filter</arg_key><arg_value>{\"b\": [1, \"x<y\"], \"a\": null}</arg_value></tool_call>",
    );
}

#[test]
fn qwen_generated_call_renders_back_byte_for_byte() {
    assert_generated_call_renders_back(
        "qwen3.8-27b",
        ParserFamily::Qwen,
        "Ort ist Köln.\n</think>\n\nIch sehe nach.\n\n<tool_call>\n<function=get_weather>\n\
         <parameter=zeta>\n3\n</parameter>\n<parameter=ort>\nKöln <'&'> ö\n</parameter>\n\
         <parameter=filter>\n{\"b\": [1, \"x<y\"], \"a\": null}\n</parameter>\n\
         </function>\n</tool_call>",
    );
}

/// A history with one call whose `function` object is `function`, answered and followed up.
fn history_with_call(function: &Value) -> Value {
    json!([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": function}]},
        {"role": "tool", "tool_call_id": "c1", "content": "failed"},
        {"role": "user", "content": "Again"},
    ])
}

fn history_arguments_of(function: &Value) -> Value {
    let raw: Vec<ChatMessage> = serde_json::from_value(history_with_call(function)).unwrap();
    let messages = ChatMessage::try_into_template_messages(raw).unwrap();
    messages[1].tool_calls.as_ref().unwrap()[0]
        .function
        .arguments
        .clone()
}

/// Arguments that are no JSON object, as they come back from a client.
fn unusable_arguments() -> Vec<Value> {
    vec![
        json!(null),
        json!(""),
        json!("{\"ort\": \"Ber"),
        json!("[1]"),
        json!("\"Bonn\""),
        json!("null"),
        json!([1]),
        json!(3),
    ]
}

#[test]
fn history_arguments_that_are_no_object_are_an_empty_one() {
    assert_eq!(history_arguments_of(&json!({"name": "ping"})), json!({}));
    for arguments in unusable_arguments() {
        let function = json!({"name": "ping", "arguments": arguments});
        assert_eq!(history_arguments_of(&function), json!({}), "{function}");
    }
    for arguments in [json!({"ort": "Bonn"}), json!("{\"ort\": \"Bonn\"}")] {
        let function = json!({"name": "ping", "arguments": arguments});
        assert_eq!(history_arguments_of(&function), json!({"ort": "Bonn"}));
    }
}

#[test]
fn a_cut_off_call_does_not_end_the_conversation() {
    for model in ["glm-5.3-flash", "qwen3.8-27b"] {
        let renderer = renderer(model);
        let call = |arguments: &Value| {
            let function = json!({"name": "get_weather", "arguments": arguments});
            render(&renderer, &history_with_call(&function), None)
        };
        let empty = call(&json!("{}")).unwrap();
        for arguments in unusable_arguments() {
            assert_eq!(
                call(&arguments).as_deref(),
                Ok(empty.as_str()),
                "{model} {arguments}"
            );
        }
    }
}

#[test]
fn responses_history_reads_a_cut_off_call_as_an_empty_object() {
    for arguments in ["{\"ort\": \"Ber", "[1]", ""] {
        let input = json!([
            {"type": "function_call", "call_id": "c1", "name": "ping", "arguments": arguments},
            {"type": "function_call_output", "call_id": "c1", "output": "failed"},
        ]);
        let messages = crate::responses::try_responses_input_to_messages(
            None,
            serde_json::from_value(input).unwrap(),
        )
        .unwrap();
        let call = &messages[0].tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.function.arguments, json!({}), "{arguments}");
    }
}

#[test]
fn anthropic_tool_use_input_that_is_no_object_is_an_empty_one() {
    for input in [json!([1]), json!(3), json!("{\"city\": \"Par")] {
        let messages = serde_json::from_value(json!([{"role": "assistant", "content": [
            {"type": "tool_use", "id": "c1", "name": "ping", "input": input}]}]))
        .unwrap();
        let history = crate::anthropic_types::try_anthropic_to_template_messages(None, messages);
        let history = history.unwrap();
        let call = &history[0].tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.function.arguments, json!({}), "{input}");
    }
}

#[test]
fn template_refusal_reaches_the_caller_instead_of_another_template() {
    let renderer = ChatTemplateRenderer::from_template_str(
        Some("{{ raise_exception('System message must be at the beginning.') }}"),
        "",
        "",
        TemplateFamily::QwenChatMl,
    )
    .unwrap();
    let error = render(&renderer, &json!([{"role": "user", "content": "Hi"}]), None).unwrap_err();
    assert!(
        error.contains("System message must be at the beginning."),
        "{error}"
    );
}

/// A checkpoint directory holding exactly `files`.
fn checkpoint(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("onecat-template-{name}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for (file, text) in files {
        fs::write(dir.join(file), text).unwrap();
    }
    dir
}

fn load(dir: &Path) -> Result<ChatTemplateRenderer, String> {
    ChatTemplateRenderer::from_model_paths(dir, dir, "qwen", "qwen", &[])
}

#[test]
fn a_template_that_cannot_be_loaded_fails_the_start() {
    for (name, files, needle) in [
        (
            "syntax",
            [("chat_template.jinja", "{% for %}")],
            "does not compile",
        ),
        (
            "json",
            [("tokenizer_config.json", "{")],
            "is not valid JSON",
        ),
        (
            "kind",
            [("tokenizer_config.json", "{\"chat_template\": 5}")],
            "neither a string nor a list",
        ),
    ] {
        let dir = checkpoint(name, &files);
        let error = load(&dir).err().unwrap();
        assert!(error.contains(needle), "{name}: {error}");
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn a_checkpoint_without_a_template_uses_the_built_in_one() {
    let dir = checkpoint("none", &[("tokenizer_config.json", "{}")]);
    let renderer = load(&dir).unwrap();
    assert!(!renderer.has_hf_template());
    let text = render(&renderer, &json!([{"role": "user", "content": "Hi"}]), None).unwrap();
    assert!(
        text.starts_with("<|im_start|>user\nHi<|im_end|>\n"),
        "{text}"
    );
    fs::remove_dir_all(dir).unwrap();
}

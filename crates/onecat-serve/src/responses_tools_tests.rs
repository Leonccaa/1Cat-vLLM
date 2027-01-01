// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Tests for Responses API `namespace` tools.

use serde_json::json;

use super::*;
use crate::grammar::{ToolGrammarOptions, compile_tool_grammar};
use crate::responses::try_responses_input_to_messages;

/// The shape Codex sends: a function, the sub-agent group and an MCP server group.
fn declared_tools() -> Vec<Value> {
    vec![
        json!({ "type": "function", "name": "exec_command", "parameters": { "type": "object" } }),
        json!({ "type": "namespace", "name": "multi_agent_v1", "description": "Sub-agents.", "tools": [
            { "type": "function", "name": "spawn_agent",
              "parameters": { "type": "object", "properties": { "message": { "type": "string" } } } },
            { "type": "custom", "name": "notes" }
        ] }),
        json!({ "type": "namespace", "name": "mcp__stock", "tools": [
            { "type": "function", "function": { "name": "lookup_stock" } }
        ] }),
    ]
}

fn names(tools: &[Value]) -> Vec<&str> {
    tools
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap_or_default())
        .collect()
}

#[test]
fn muse_template_keeps_groups_while_calls_use_dotted_names() {
    let declared = declared_tools();
    let tools = ResponsesTools::new(&declared, ParserFamily::MuseGlimmer).unwrap();
    assert_eq!(
        names(&tools.callable),
        [
            "exec_command",
            "multi_agent_v1.spawn_agent",
            "mcp__stock.lookup_stock"
        ]
    );
    let spawn = &declared[1]["tools"][0];
    assert_eq!(
        tools.callable[1]["function"]["parameters"],
        spawn["parameters"]
    );
    // Only members the model can call are shown.
    assert_eq!(tools.template.len(), 3);
    assert_eq!(tools.template[1]["type"], "namespace");
    assert_eq!(tools.template[1]["tools"], json!([spawn]));
    assert_eq!(tools.template[2], declared[2]);
}

#[test]
fn other_families_get_every_tool_flat() {
    let tools = ResponsesTools::new(&declared_tools(), ParserFamily::Generic).unwrap();
    assert_eq!(tools.template, tools.callable);
    assert_eq!(
        names(&tools.callable),
        [
            "exec_command",
            "multi_agent_v1__spawn_agent",
            "mcp__stock__lookup_stock"
        ]
    );
}

#[test]
fn declarations_that_cannot_be_reported_back_are_rejected() {
    let mut declared = declared_tools();
    declared.push(json!({ "type": "function", "name": "multi_agent_v1.spawn_agent" }));
    let err = ResponsesTools::new(&declared, ParserFamily::MuseGlimmer).unwrap_err();
    assert_eq!(err, "duplicate tool name 'multi_agent_v1.spawn_agent'");

    let nameless = [json!({ "type": "namespace", "tools": [] })];
    assert!(ResponsesTools::new(&nameless, ParserFamily::MuseGlimmer).is_err());
}

#[test]
fn named_tool_choice_finds_namespace_members() {
    let mut declared = declared_tools();
    declared.push(
        json!({ "type": "namespace", "name": "mcp__files", "tools": [
        { "type": "function", "name": "lookup_stock" }
    ] }),
    );
    let tools = ResponsesTools::new(&declared, ParserFamily::MuseGlimmer).unwrap();
    let resolve = |raw: Value| {
        let choice = ToolChoice::Named(raw["name"].as_str().unwrap().to_string());
        tools.resolve_choice(choice, Some(&raw))
    };
    for (raw, flat) in [
        (json!({ "name": "exec_command" }), "exec_command"),
        (
            json!({ "name": "multi_agent_v1.spawn_agent" }),
            "multi_agent_v1.spawn_agent",
        ),
        (
            json!({ "name": "spawn_agent" }),
            "multi_agent_v1.spawn_agent",
        ),
        (
            json!({ "name": "lookup_stock", "namespace": "mcp__files" }),
            "mcp__files.lookup_stock",
        ),
    ] {
        assert_eq!(resolve(raw).unwrap(), ToolChoice::Named(flat.to_string()));
    }
    let ambiguous = resolve(json!({ "name": "lookup_stock" })).unwrap_err();
    assert!(ambiguous.contains("more than one namespace"), "{ambiguous}");
    assert!(resolve(json!({ "name": "spawn_agent", "namespace": "mcp__files" })).is_err());

    // The call grammar is built from the same flat names.
    let opts = ToolGrammarOptions::new(ParserFamily::MuseGlimmer);
    for choice in [
        ToolChoice::Required,
        ToolChoice::Named("multi_agent_v1.spawn_agent".to_string()),
    ] {
        let grammar = compile_tool_grammar(Some(&tools.callable), &choice, opts).unwrap();
        assert!(grammar.is_some());
    }
}

#[test]
fn replayed_calls_use_the_names_the_model_wrote() {
    let mut input: ResponseInput = serde_json::from_value(json!([
        { "role": "user", "content": "start a helper" },
        { "type": "function_call", "call_id": "c1", "name": "spawn_agent",
          "namespace": "multi_agent_v1", "arguments": "{}" },
        { "type": "function_call_output", "call_id": "c1", "output": "ok" },
        { "type": "function_call", "call_id": "c2", "name": "exec_command", "arguments": "{}" }
    ]))
    .unwrap();
    flatten_call_history(&mut input, ParserFamily::MuseGlimmer);
    let messages = try_responses_input_to_messages(None, input).unwrap();
    let calls: Vec<&str> = messages
        .iter()
        .filter_map(|m| m.tool_calls.as_ref())
        .flatten()
        .map(|c| c.function.name.as_str())
        .collect();
    assert_eq!(calls, ["multi_agent_v1.spawn_agent", "exec_command"]);
    let result = messages.iter().find(|m| m.role == "tool").unwrap();
    assert_eq!(result.name.as_deref(), Some("multi_agent_v1.spawn_agent"));
}

#[test]
fn calls_are_reported_with_name_and_namespace() {
    let tools = ResponsesTools::new(&declared_tools(), ParserFamily::MuseGlimmer).unwrap();
    let call = json!({ "type": "function_call", "name": "mcp__stock.lookup_stock" });
    let expected =
        json!({ "type": "function_call", "name": "lookup_stock", "namespace": "mcp__stock" });
    let plain = json!({ "type": "function_call", "name": "exec_command" });

    let mut item = call.clone();
    tools.namespaces.restore(&mut item);
    assert_eq!(item, expected);

    let mut event = json!({ "item": call });
    tools.namespaces.restore(&mut event);
    assert_eq!(event["item"], expected);

    let mut terminal = json!({ "response": { "output": [plain, call] } });
    tools.namespaces.restore(&mut terminal);
    assert_eq!(terminal["response"]["output"], json!([plain, expected]));
}

#[test]
fn normalize_responses_tools_preserves_strict_namespace_and_non_function_tools() {
    use crate::responses::normalize_responses_tools;

    let raw = vec![
        json!({
            "type": "function",
            "name": "get_weather",
            "description": "Lookup weather",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
            "strict": true,
            "namespace": "mcp__weather"
        }),
        json!({
            "type": "custom",
            "name": "apply_patch",
            "format": { "type": "grammar" }
        }),
        json!({
            "type": "web_search",
            "search_context_size": "medium"
        }),
    ];
    let normalized = normalize_responses_tools(&raw);
    assert_eq!(normalized.len(), 3);
    assert_eq!(normalized[0]["type"], "function");
    assert_eq!(normalized[0]["function"]["name"], "get_weather");
    assert_eq!(normalized[0]["function"]["strict"], true);
    assert_eq!(normalized[0]["function"]["namespace"], "mcp__weather");
    assert_eq!(normalized[0]["function"]["description"], "Lookup weather");
    assert_eq!(normalized[1], raw[1]);
    assert_eq!(normalized[2], raw[2]);
}

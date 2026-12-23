// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Native Tekken v15 Mistral5 wire fixtures and malformed-head edge regressions.
// The engine strips the `</s>` stop token before parsing, so fixtures omit it.

use crate::parsers::{
    OutputStreamParser, ParserFamily, ToolParamSchemaIndex, parse_complete,
    parse_complete_with_finish_stop_and_tools,
};
use onecat_engine::FinishReason;
use serde_json::{Value, json};

#[test]
fn mistral5_v15_multi_call_wire_fixture() {
    let raw = r#"[THINK]T[/THINK][TOOL_CALLS]f[ARGS]{"a":1}[TOOL_CALLS]g[ARGS]{"b":2}"#;
    let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.reasoning.as_deref(), Some("T"));
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "f");
    assert_eq!(parsed.tool_calls[1].name, "g");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"a": 1})
    );
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[1].arguments).unwrap(),
        json!({"b": 2})
    );
}

#[test]
fn mistral5_v15_single_call_fixture() {
    let raw = r#"[THINK]Ok[/THINK][TOOL_CALLS]f[ARGS]{"a": 1}"#;
    let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.reasoning.as_deref(), Some("Ok"));
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "f");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"a": 1})
    );
}

#[test]
fn mistral_space_separated_garbled_head_recovers_read() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["path"]
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let raw = r#"[TOOL_CALLS]read εποχcall_placeholder[ARGS]{"path": "/workspace/SKILL.md", "limit": 240}"#;
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        raw,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas.clone(),
    );
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "read");
    assert!(parsed.tool_calls[0].id.starts_with("call_"));
    assert!(!parsed.tool_calls[0].id.contains("placeholder"));
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"path": "/workspace/SKILL.md", "limit": 240})
    );

    let mut parser = OutputStreamParser::with_tool_schemas(
        ParserFamily::Mistral5,
        false,
        true,
        true,
        schemas.clone(),
    );
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, "");
    assert_eq!(streamed.tool_calls.len(), 1);
    assert_eq!(streamed.tool_calls[0].name, "read");
    assert_eq!(
        streamed.tool_calls[0].arguments,
        parsed.tool_calls[0].arguments
    );

    let prose = "Docs mention [TOOL_CALLS]read is only prose here.";
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in prose.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, prose);
    assert!(streamed.tool_calls.is_empty());
}

#[test]
fn mistral5_accepts_missing_args_token_and_inline_argument_forms() {
    let tools = vec![
        json!({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}),
        json!({"type":"function","function":{"name":"eval","parameters":{"type":"object","properties":{"language":{"type":"string"},"code":{"type":"string"}}}}}),
        json!({"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}),
    ];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let cases = [
        (
            r#"[TOOL_CALLS]bash{"command": "ls -la"}"#,
            "bash",
            json!({"command": "ls -la"}),
        ),
        (
            r#"[TOOL_CALLS]bash[CALL_ID]call_abc123{"command": "pwd"}"#,
            "bash",
            json!({"command": "pwd"}),
        ),
        (
            r#"[TOOL_CALLS]eval({"language":"js","code":"1+1"})"#,
            "eval",
            json!({"language": "js", "code": "1+1"}),
        ),
        (
            r#"[TOOL_CALLS]read{"path":"/etc/hosts"}"#,
            "read",
            json!({"path": "/etc/hosts"}),
        ),
    ];
    for (raw, want_name, want_args) in cases {
        let parsed = parse_complete_with_finish_stop_and_tools(
            ParserFamily::Mistral5,
            raw,
            false,
            true,
            true,
            FinishReason::Stop,
            None,
            schemas.clone(),
        );
        assert!(!parsed.invalid_tool_call, "{raw}");
        assert_eq!(parsed.content, "", "{raw}");
        assert_eq!(parsed.tool_calls.len(), 1, "{raw}");
        assert_eq!(parsed.tool_calls[0].name, want_name, "{raw}");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            want_args,
            "{raw}"
        );

        let mut parser = OutputStreamParser::with_tool_schemas(
            ParserFamily::Mistral5,
            false,
            true,
            true,
            schemas.clone(),
        );
        let mut events = Vec::new();
        for ch in raw.chars() {
            events.extend(parser.push(&ch.to_string()));
        }
        events.extend(parser.finish());
        assert!(!parser.invalid_tool_call(FinishReason::Stop, None), "{raw}");
        let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
        assert_eq!(streamed.content, "", "{raw}");
        assert_eq!(streamed.tool_calls.len(), 1, "{raw}");
        assert_eq!(streamed.tool_calls[0].name, want_name, "{raw}");
        assert_eq!(
            serde_json::from_str::<Value>(&streamed.tool_calls[0].arguments).unwrap(),
            want_args,
            "{raw}"
        );
    }

    let prose = "Call syntax looks like [TOOL_CALLS]read (just prose here).";
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in prose.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, prose);
    assert!(streamed.tool_calls.is_empty());
}

#[test]
fn mistral5_stray_think_close_in_content_does_not_leak() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}}
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let raw = r#"[THINK]plan[/THINK]Let me inspect.[/THINK][TOOL_CALLS]read[ARGS]{"path":"/a"}[/THINK]After"#;
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        raw,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas.clone(),
    );
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.reasoning.as_deref(), Some("plan"));
    assert_eq!(parsed.content, "Let me inspect.After");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "read");

    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.reasoning.as_deref(), Some("plan"));
    assert_eq!(streamed.content, parsed.content);
    assert_eq!(streamed.tool_calls.len(), 1);
    assert_eq!(streamed.tool_calls[0].name, "read");
}

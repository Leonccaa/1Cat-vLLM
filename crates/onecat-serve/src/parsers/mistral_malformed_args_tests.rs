// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Regression tests for malformed Mistral v15 argument payloads and placeholder ids.

use std::sync::Arc;

use crate::openai_stream::ChatSseDriver;
use crate::parsers::{
    OutputStreamParser, ParserFamily, ToolParamSchemaIndex, parse_complete,
    parse_complete_with_finish, parse_complete_with_finish_stop_and_tools,
};
use onecat_engine::FinishReason;
use serde_json::{Value, json};

fn read_tool_schemas() -> Option<Arc<ToolParamSchemaIndex>> {
    ToolParamSchemaIndex::from_raw_tools(Some(&[json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"}
                },
                "required": ["path"]
            }
        }
    })]))
}

fn parse_stop(
    raw: &str,
    schemas: Option<Arc<ToolParamSchemaIndex>>,
) -> crate::parsers::ParsedOutput {
    parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        raw,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas,
    )
}

fn stream_events(
    raw: &str,
    schemas: Option<Arc<ToolParamSchemaIndex>>,
) -> crate::parsers::ParsedOutput {
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None), "{raw}");
    crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events)
}

#[test]
fn mistral_loose_args_recover_placeholder_noise_shape() {
    let schemas = read_tool_schemas();
    let reasoning = "I should read the guide first.";
    let raw = format!(
        "[THINK]{reasoning}[/THINK]{}",
        r#"[TOOL_CALLS]read[ARGS]limit placeholder="x" path="/workspace/docs/guide.md"}"#
    );

    let parsed = parse_stop(&raw, schemas.clone());
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.reasoning.as_deref(), Some(reasoning));
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    let call = &parsed.tool_calls[0];
    assert_eq!(call.name, "read");
    assert!(call.id.starts_with("call_"));
    assert!(!call.id.contains("placeholder"));
    assert_eq!(
        serde_json::from_str::<Value>(&call.arguments).unwrap(),
        json!({"path": "/workspace/docs/guide.md"})
    );

    let streamed = stream_events(&raw, schemas.clone());
    assert_eq!(streamed.reasoning.as_deref(), Some(reasoning));
    assert_eq!(streamed.content, "");
    assert_eq!(streamed.tool_calls.len(), 1);
    assert_eq!(streamed.tool_calls[0].name, "read");
    assert_eq!(
        serde_json::from_str::<Value>(&streamed.tool_calls[0].arguments).unwrap(),
        json!({"path": "/workspace/docs/guide.md"})
    );

    // Same exact frame through the SSE driver: must end with finish_reason tool_calls,
    // not an invalid_tool_call error frame.
    for defer in [false, true] {
        let mut driver = ChatSseDriver::new(
            "id".into(),
            "model".into(),
            1,
            false,
            1,
            OutputStreamParser::with_tool_schemas(
                ParserFamily::Mistral5,
                false,
                true,
                true,
                schemas.clone(),
            ),
        );
        driver.defer_tool_error = defer;
        let mut frames = Vec::new();
        for ch in raw.chars() {
            frames.extend(driver.push_token(&ch.to_string(), None, 1, 1));
        }
        frames.extend(driver.push_token_with_stop(
            "",
            Some(FinishReason::Stop),
            None,
            1,
            0,
            2,
            None,
            None,
        ));
        let chunks: Vec<Value> = frames
            .iter()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert!(!driver.invalid_tool_call);
        assert!(chunks.iter().all(|x| x["error"].is_null()));
        let reasons: Vec<_> = chunks
            .iter()
            .filter_map(|x| x["choices"][0]["finish_reason"].as_str())
            .collect();
        assert_eq!(reasons, ["tool_calls"]);
        let tool_frames: Vec<&Value> = chunks
            .iter()
            .filter(|x| !x["choices"][0]["delta"]["tool_calls"].is_null())
            .collect();
        assert!(!tool_frames.is_empty());
        let body = frames.join("");
        assert!(!body.contains("invalid_tool_call"));
        assert!(!body.contains("limit"));
    }
}

#[test]
fn mistral_loose_args_recover_typed_pairs_and_parallel_calls() {
    let schemas = read_tool_schemas();
    let raw = concat!(
        r#"[TOOL_CALLS]read[ARGS]path="/a/one.md" limit=240}"#,
        r#"[TOOL_CALLS]read[ARGS]path='/b two.md' limit=120}"#,
        r#"[TOOL_CALLS]read[ARGS]foo="bar" path="/c.md"}"#,
        r#"[TOOL_CALLS]read[ARGS]meta={"k":[1,2]} path="/d.md"}"#,
    );
    let parsed = parse_stop(raw, schemas.clone());
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 4);
    let args: Vec<Value> = parsed
        .tool_calls
        .iter()
        .map(|c| serde_json::from_str::<Value>(&c.arguments).unwrap())
        .collect();
    assert_eq!(args[0], json!({"path": "/a/one.md", "limit": 240}));
    assert_eq!(args[1], json!({"path": "/b two.md", "limit": 120}));
    assert_eq!(args[2], json!({"path": "/c.md"}));
    assert_eq!(args[3], json!({"path": "/d.md"}));
    let ids: std::collections::BTreeSet<_> =
        parsed.tool_calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids.len(), 4);

    let streamed = stream_events(raw, schemas);
    assert_eq!(streamed.tool_calls.len(), 4);
    assert_eq!(
        streamed
            .tool_calls
            .iter()
            .map(|c| serde_json::from_str::<Value>(&c.arguments).unwrap())
            .collect::<Vec<_>>(),
        args
    );
}

#[test]
fn mistral_loose_args_repair_invalid_or_unclosed_objects() {
    let schemas = read_tool_schemas();
    for raw in [
        r#"[TOOL_CALLS]read[ARGS]{"path": "/trailing/comma.md", "limit": 64,}"#,
        r#"[TOOL_CALLS]read[ARGS]{"path": "/missing/brace.md""#,
        r#"[TOOL_CALLS]read[ARGS]"path": "/unbraced-json.md"}"#,
    ] {
        let parsed = parse_stop(raw, schemas.clone());
        assert!(!parsed.invalid_tool_call, "{raw}");
        assert_eq!(parsed.tool_calls.len(), 1, "{raw}");
        assert_eq!(parsed.tool_calls[0].name, "read");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert!(args["path"].as_str().is_some(), "{raw}");
    }

    let schemas = read_tool_schemas();
    let raw = r#"[TOOL_CALLS]read[ARGS]{"path": "/truncated""#;
    let cut = parse_complete_with_finish(
        ParserFamily::Mistral5,
        raw,
        false,
        true,
        true,
        FinishReason::Length,
    );
    assert!(!cut.invalid_tool_call);
    assert!(cut.tool_calls.is_empty());
    let parsed = parse_stop(raw, schemas);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.tool_calls.len(), 1);
}

#[test]
fn mistral_loose_args_recover_without_schemas() {
    let raw = r#"[TOOL_CALLS]read[ARGS]path="/no/schema.md"}"#;
    let parsed = parse_stop(raw, None);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "read");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"path": "/no/schema.md"})
    );
}

#[test]
fn mistral_unrecoverable_args_still_error_without_visible_content() {
    let schemas = read_tool_schemas();
    for raw in [
        r#"[TOOL_CALLS]read[ARGS]garbage}"#,
        r#"[TOOL_CALLS]read[ARGS]limit placeholder="x"}"#,
        r#"[TOOL_CALLS]read[ARGS]{"path":}"#,
        r#"[TOOL_CALLS]read[ARGS]{"path":"#,
        r#"[TOOL_CALLS]read[ARGS]{"path": "/unclosed"#,
    ] {
        let parsed = parse_stop(raw, schemas.clone());
        assert!(parsed.invalid_tool_call, "{raw}");
        assert!(parsed.tool_calls.is_empty(), "{raw}");

        let with_reasoning = format!("[THINK]Planning the read.[/THINK]{raw}");
        let parsed = parse_stop(&with_reasoning, schemas.clone());
        assert!(parsed.invalid_tool_call, "reasoning-only {raw}");
    }
    let parsed = parse_complete_with_finish(
        ParserFamily::Mistral5,
        r#"[TOOL_CALLS]read[ARGS]path="/cut.md""#,
        false,
        true,
        true,
        FinishReason::Length,
    );
    assert!(!parsed.invalid_tool_call);
    assert!(parsed.tool_calls.is_empty());
}

#[test]
fn mistral_placeholder_call_ids_are_replaced_with_unique_ids() {
    let schemas = read_tool_schemas();
    let raw = concat!(
        r#"[TOOL_CALLS]read[CALL_ID]call_placeholder[ARGS]{"path": "/a.md"}"#,
        r#"[TOOL_CALLS]read[CALL_ID]placeholder[ARGS]{"path": "/b.md"}"#,
        r#"[TOOL_CALLS]read[CALL_ID]call_placeholder[ARGS]{"path": "/c.md"}"#,
    );
    let parsed = parse_stop(raw, schemas.clone());
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.tool_calls.len(), 3);
    let ids: std::collections::BTreeSet<_> =
        parsed.tool_calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids.len(), 3);
    assert!(
        parsed
            .tool_calls
            .iter()
            .all(|c| c.id.starts_with("call_") && !c.id.contains("placeholder"))
    );

    let streamed = stream_events(raw, schemas);
    assert_eq!(streamed.tool_calls.len(), 3);
    assert_eq!(
        streamed
            .tool_calls
            .iter()
            .map(|c| c.id.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        3
    );
}

#[test]
fn mistral_loose_args_do_not_mask_prose_or_declared_tool_mentions() {
    let schemas = read_tool_schemas();
    let prose = "Docs mention [TOOL_CALLS]read is only prose here.";
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        prose,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas.clone(),
    );
    assert!(!parsed.invalid_tool_call);
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content, prose);

    let valid = parse_complete(
        ParserFamily::Mistral5,
        r#"[TOOL_CALLS]read[ARGS]{"path": "/ok.md"}"#,
        false,
        true,
        true,
    );
    assert!(!valid.invalid_tool_call);
    assert_eq!(valid.tool_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&valid.tool_calls[0].arguments).unwrap(),
        json!({"path": "/ok.md"})
    );
}

#[test]
fn mistral_missing_colon_string_args_recover_issue_1961_variants() {
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&[json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"}
                },
                "required": ["path"]
            }
        }
    })]));

    // Issue #1961 Variant A (dropped `: "` -> `"path"/Users/...`),
    // Variant B (space before quote + dropped `: "` -> `"path "/Users/...`),
    // and Variant C (dropped `:` only -> `"path""/Users/..."` / `"path" "/Users/..."`).
    let cases = [
        (
            r#"[TOOL_CALLS]read[ARGS]{"path"/Users/test/.pi/agent/sessions/a.jsonl", "offset": 101, "limit": 30}"#,
            json!({"path": "/Users/test/.pi/agent/sessions/a.jsonl", "offset": 101, "limit": 30}),
        ),
        (
            r#"[TOOL_CALLS]read[ARGS]{"path "/Users/test/.pi/agent/sessions/b.jsonl", "offset": 110, "limit": 20}"#,
            json!({"path": "/Users/test/.pi/agent/sessions/b.jsonl", "offset": 110, "limit": 20}),
        ),
        (
            r#"[TOOL_CALLS]read[ARGS]{"path""/Users/test/c.jsonl", "offset": 10, "limit": 5}"#,
            json!({"path": "/Users/test/c.jsonl", "offset": 10, "limit": 5}),
        ),
        (
            r#"[TOOL_CALLS]read[ARGS]{"path" "/Users/test/d.jsonl", "offset": 12}"#,
            json!({"path": "/Users/test/d.jsonl", "offset": 12}),
        ),
        (
            r#"[TOOL_CALLS]read[ARGS]{"path"/Users/test/only.md"}"#,
            json!({"path": "/Users/test/only.md"}),
        ),
    ];

    for (raw, expected) in cases {
        let parsed = parse_stop(raw, schemas.clone());
        assert!(!parsed.invalid_tool_call, "{raw}");
        assert_eq!(parsed.tool_calls.len(), 1, "{raw}");
        assert_eq!(parsed.tool_calls[0].name, "read", "{raw}");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            expected,
            "{raw}"
        );

        let streamed = stream_events(raw, schemas.clone());
        assert_eq!(streamed.tool_calls.len(), 1, "stream {raw}");
        assert_eq!(
            serde_json::from_str::<Value>(&streamed.tool_calls[0].arguments).unwrap(),
            expected,
            "stream {raw}"
        );
    }

    // Guardrail 1: adjacent `"offset": 101` must NEVER be swallowed as the value of `"path"`.
    let adjacent = parse_stop(
        r#"[TOOL_CALLS]read[ARGS]{"path" "offset": 101, "limit": 20}"#,
        schemas.clone(),
    );
    assert!(!adjacent.invalid_tool_call);
    assert_eq!(
        serde_json::from_str::<Value>(&adjacent.tool_calls[0].arguments).unwrap(),
        json!({"offset": 101, "limit": 20})
    );

    // Guardrail 2: truncated missing-colon string without closing quote must still fail cleanly.
    let truncated = parse_stop(
        r#"[TOOL_CALLS]read[ARGS]{"path"/Users/unclosed"#,
        schemas.clone(),
    );
    assert!(truncated.invalid_tool_call);
    assert!(truncated.tool_calls.is_empty());

    // Guardrail 3: non-string integer field never coerces a missing-colon string.
    let wrong_type = parse_stop(r#"[TOOL_CALLS]read[ARGS]{"offset"abc"}"#, schemas);
    assert!(wrong_type.invalid_tool_call);
    assert!(wrong_type.tool_calls.is_empty());
}

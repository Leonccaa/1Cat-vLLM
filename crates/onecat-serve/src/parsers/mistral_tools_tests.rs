// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit and SSE tests for the streaming Mistral tool-call parser.

use super::*;
use crate::openai_stream::ChatSseDriver;
use crate::parsers::{
    OutputStreamParser, ParsedEvent, ParserFamily, ToolParamSchemaIndex, parse_complete,
    parse_complete_with_finish, parse_complete_with_finish_stop_and_tools,
};
use onecat_engine::FinishReason;
use serde_json::{Value, json};

fn bash_tool_schemas() -> Option<Arc<ToolParamSchemaIndex>> {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "no_params",
                "parameters": {"type": "object", "properties": {}}
            }
        }),
    ];
    ToolParamSchemaIndex::from_raw_tools(Some(&tools))
}

#[test]
fn mistral_recover_mislabeled_id_only_before_complete_object() {
    let id = "icall_2f6f3f0f6f0f4f0f8f0f0f0f0f0f0f0f0f";
    let args = r#"{"old_text":"\n  [ARGS]x\n","new_text":"  🧪\n"}"#;
    let head = format!("[TOOL_CALLS]edit_file[ARGS]{id}[ARGS]");
    let full = format!("{head}{args}");
    assert!(has_mistral_closed_call(&full));
    for (cut, _) in full
        .char_indices()
        .chain(std::iter::once((full.len(), ' ')))
    {
        let mut parser = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
        let mut events = parser.push(&full[..cut]);
        events.extend(parser.push(&full[cut..]));
        events.extend(parser.finish());
        let got = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
        assert_eq!(got.tool_calls.len(), 1);
        let call = &got.tool_calls[0];
        assert_eq!(
            (&*call.id, &*call.name, &*call.arguments),
            (id, "edit_file", args)
        );
    }
    for bad in [
        head.clone(),
        format!("{head}{{"),
        format!("{head}{{bad}}"),
        format!("{head}null"),
        full.replace(id, "arbitrary text"),
        full.replace(id, "call_"),
        full.replace(id, &"call_".repeat(16)),
        full.replace(id, "call_x[ARGS]call_y"),
        full.replace("edit_file[ARGS]", "edit_file[CALL_ID]known[ARGS]"),
    ] {
        for finish in [FinishReason::Stop, FinishReason::Length] {
            let got =
                parse_complete_with_finish(ParserFamily::Mistral5, &bad, false, true, true, finish);
            assert!(got.tool_calls.is_empty(), "{bad}");
        }
    }
}

#[test]
fn invalid_mistral_frames_never_report_an_empty_success() {
    for raw in [
        "[TOOL_CALLS]lookup",
        "[TOOL_CALLS]lookup[CALL_ID]id",
        "[TOOL_CALLS]lookup[ARGS]{bad}",
        "[TOOL_CALLS]lookup[ARGS]bad[TOOL_CALLS]lookup[ARGS]{",
        "[TOOL_CALLS]lookup[ARGS]{\"q\":",
    ] {
        let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
        assert!(parsed.invalid_tool_call && parsed.tool_calls.is_empty());
        let parser = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
        let mut driver = ChatSseDriver::new("id".into(), "m".into(), 0, false, 1, parser);
        let mut frames = Vec::new();
        for ch in raw.chars() {
            frames.extend(driver.push_token(&ch.to_string(), None, 1, 1));
        }
        frames.extend(driver.push_token("", Some(FinishReason::Stop), 1, 2));
        let output = frames.join("");
        assert!(output.contains("invalid_tool_call"));
        assert!(!output.contains("\"finish_reason\":\"stop\""));
        let cut = parse_complete_with_finish(
            ParserFamily::Mistral5,
            raw,
            false,
            true,
            true,
            FinishReason::Length,
        );
        assert!(!cut.invalid_tool_call);
    }
    for ok in [
        "plain text",
        "[TOOL_CALLS]lookup[ARGS]{}",
        "[TOOL_CALLS]bad[TOOL_CALLS]lookup[ARGS]{}",
    ] {
        assert!(!parse_complete(ParserFamily::Mistral5, ok, false, true, true).invalid_tool_call);
    }
}

#[test]
fn mistral_literal_marker_in_prose_is_content_not_an_error() {
    let raw = "Done. The marker [TOOL_CALLS] is just a string here.";
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        raw,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        None,
    );
    assert!(!parsed.invalid_tool_call);
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content, raw);

    let quoted = "Use `[TOOL_CALLS]` when documenting the wire format.";
    let parsed = parse_complete(ParserFamily::Mistral5, quoted, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.content, quoted);

    // 1-char streaming preserves the exact text and never commits a frame.
    let mut sp = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(sp.push(&ch.to_string()));
    }
    events.extend(sp.finish());
    assert!(!sp.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, raw);
    assert!(streamed.tool_calls.is_empty());
}

#[test]
fn mistral_prose_tool_format_example_is_not_a_frame_with_schemas() {
    let schemas = bash_tool_schemas();
    assert!(
        schemas
            .as_ref()
            .is_some_and(|s| s.contains_tool("bash") && s.contains_tool("no_params"))
    );
    let raw = "The Tekken wire format is [TOOL_CALLS]function_name[ARGS]{\"command\":\"ls\"}.";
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
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content, raw);

    // An undeclared format example followed by a real declared call keeps the prose
    // and parses the call.
    let with_call = "Format is [TOOL_CALLS]function_name[ARGS]{} then [TOOL_CALLS]bash[ARGS]{\"command\":\"ls\"}";
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        with_call,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas,
    );
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "bash");
    assert!(parsed.content.contains("[TOOL_CALLS]function_name"));
}

#[test]
fn control_truncated_real_call_still_errors() {
    let raw = "[TOOL_CALLS]bash[CALL_ID]call_1[ARGS]{\"command\":";
    for schemas in [None, bash_tool_schemas()] {
        let parsed = parse_complete_with_finish_stop_and_tools(
            ParserFamily::Mistral5,
            raw,
            false,
            true,
            true,
            FinishReason::Stop,
            None,
            schemas,
        );
        assert!(parsed.invalid_tool_call);
        assert!(parsed.tool_calls.is_empty());
    }
}

#[test]
fn mistral_schema_validated_call_survives_1char_streaming() {
    let schemas = bash_tool_schemas();
    let raw = "Running now: [TOOL_CALLS]bash[CALL_ID]call_1[ARGS]{\"command\":\"ls\"}";
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, "Running now: ");
    assert_eq!(streamed.tool_calls.len(), 1);
    assert_eq!(streamed.tool_calls[0].id, "call_1");
    assert_eq!(streamed.tool_calls[0].name, "bash");
    assert_eq!(
        serde_json::from_str::<Value>(&streamed.tool_calls[0].arguments).unwrap(),
        json!({"command": "ls"})
    );
}

#[test]
fn mistral_multi_call_with_text_between() {
    let raw = concat!(
        "First [TOOL_CALLS]bash[ARGS]{\"command\":\"ls\"} ",
        "then [TOOL_CALLS]read[CALL_ID]call_2[ARGS]{\"path\":\"x\"} done"
    );
    let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "bash");
    assert_eq!(parsed.tool_calls[1].name, "read");
    assert_eq!(parsed.tool_calls[1].id, "call_2");
    assert!(parsed.content.contains("First "));
    assert!(parsed.content.contains(" then "));
    assert!(parsed.content.contains(" done"));
}

#[test]
fn mistral_legacy_array_call_still_parses() {
    let raw = r#"[TOOL_CALLS][{"name":"bash","arguments":{"command":"ls"}}]"#;
    let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "bash");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"command": "ls"})
    );
}

#[test]
fn mistral_marker_in_reasoning_only_stays_clean() {
    let raw = "[THINK]The marker [TOOL_CALLS] is literal.[/THINK]\nDone.";
    let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content, "Done.");
}

#[test]
fn mistral_v15_single_and_parallel_tool_calls_1char_streaming() {
    let full = concat!(
        "[THINK]Need weather and time.[/THINK]\n",
        "Checking now.",
        "[TOOL_CALLS]get_weather[CALL_ID]call_w01[ARGS]{\"city\":\"Tokyo\",\"code\":\"fn() { return \\\"[TOOL_CALLS]\\\"; }\"}",
        "[TOOL_CALLS]get_time[ARGS]{\"tz\":\"Asia/Tokyo\"}"
    );

    // Non-streaming parse
    let parsed = parse_complete(ParserFamily::Mistral5, full, false, true, true);
    assert_eq!(parsed.reasoning.as_deref(), Some("Need weather and time."));
    assert_eq!(parsed.content, "Checking now.");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].id, "call_w01");
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"city": "Tokyo", "code": "fn() { return \"[TOOL_CALLS]\"; }"})
    );
    assert!(parsed.tool_calls[1].id.starts_with("call_"));
    assert_eq!(parsed.tool_calls[1].name, "get_time");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[1].arguments).unwrap(),
        json!({"tz": "Asia/Tokyo"})
    );

    // 1-char streaming parity
    let mut sp = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
    let mut evs = Vec::new();
    for ch in full.chars() {
        evs.extend(sp.push(&ch.to_string()));
    }
    evs.extend(sp.finish());
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, evs);
    assert_eq!(streamed.reasoning, parsed.reasoning);
    assert_eq!(streamed.content, parsed.content);
    assert_eq!(streamed.tool_calls.len(), 2);
    assert_eq!(streamed.tool_calls[0].id, "call_w01");
    assert_eq!(streamed.tool_calls[0].name, "get_weather");
    assert_eq!(
        streamed.tool_calls[0].arguments,
        parsed.tool_calls[0].arguments
    );
    assert_eq!(streamed.tool_calls[1].name, "get_time");
    assert_eq!(
        streamed.tool_calls[1].arguments,
        parsed.tool_calls[1].arguments
    );
}

#[test]
fn mistral_legacy_json_array_tool_calls_sync_and_streaming() {
    let full = concat!(
        "Sure! ",
        "[TOOL_CALLS][{\"name\":\"lookup\",\"id\":\"abc123456\",\"arguments\":{\"q\":\"V100\"}},",
        "{\"name\":\"ping\",\"arguments\":\"{\\\"host\\\":\\\"localhost\\\"}\"}]"
    );
    let parsed = parse_complete(ParserFamily::Mistral5, full, false, true, true);
    assert!(parsed.reasoning.is_none());
    assert_eq!(parsed.content, "Sure! ");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].id, "abc123456");
    assert_eq!(parsed.tool_calls[0].name, "lookup");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"q": "V100"})
    );
    assert!(parsed.tool_calls[1].id.starts_with("call_"));
    assert_eq!(parsed.tool_calls[1].name, "ping");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[1].arguments).unwrap(),
        json!({"host": "localhost"})
    );

    let mut sp = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
    let mut evs = Vec::new();
    for ch in full.chars() {
        evs.extend(sp.push(&ch.to_string()));
    }
    evs.extend(sp.finish());
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, evs);
    assert_eq!(streamed.content, "Sure! ");
    assert_eq!(streamed.tool_calls.len(), 2);
    assert_eq!(streamed.tool_calls[0].id, "abc123456");
    assert_eq!(streamed.tool_calls[1].name, "ping");
}

#[test]
fn mistral_length_truncation_keeps_completed_call_and_drops_partial() {
    let trunc = concat!(
        "[THINK]Thinking.[/THINK]",
        "[TOOL_CALLS]first[CALL_ID]id1[ARGS]{\"ok\":true}",
        "[TOOL_CALLS]second[CALL_ID]id2[ARGS]{\"cut\":\"mid"
    );
    let parsed = parse_complete_with_finish(
        ParserFamily::Mistral5,
        trunc,
        false,
        true,
        true,
        FinishReason::Length,
    );
    assert_eq!(parsed.reasoning.as_deref(), Some("Thinking."));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].id, "id1");
    assert_eq!(parsed.tool_calls[0].name, "first");

    // Partial single tool call truncated mid-name drops cleanly with zero leaked tool events.
    let mut sp = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
    let mut evs = sp.push("[TOOL_CALLS]get_weath");
    evs.extend(sp.finish_with_reason(FinishReason::Length));
    assert!(evs.iter().all(|e| !matches!(
        e,
        ParsedEvent::ToolStart { .. }
            | ParsedEvent::ToolArgsDelta { .. }
            | ParsedEvent::ToolComplete { .. }
    )));
}

#[test]
fn mistral_reasoning_implicit_close_and_disabled_strip_orphan_close() {
    // Implicit thinking closed by [/THINK].
    let imp = parse_complete(
        ParserFamily::Mistral5,
        "Step 1 + Step 2[/THINK]\n\nFinal answer.",
        true,
        true,
        true,
    );
    assert_eq!(imp.reasoning.as_deref(), Some("Step 1 + Step 2"));
    assert_eq!(imp.content, "Final answer.");

    // Implicit thinking closed directly by [TOOL_CALLS].
    let imp_tool = parse_complete(
        ParserFamily::Mistral5,
        "Need lookup[TOOL_CALLS]search[CALL_ID]c1[ARGS]{\"q\":\"rust\"}",
        true,
        true,
        true,
    );
    assert_eq!(imp_tool.reasoning.as_deref(), Some("Need lookup"));
    assert_eq!(imp_tool.tool_calls.len(), 1);
    assert_eq!(imp_tool.tool_calls[0].name, "search");

    // Disabled reasoning strips leading orphan [/THINK] when content follows.
    let dis = parse_complete(ParserFamily::Mistral5, "[/THINK]\n42", false, false, false);
    assert!(dis.reasoning.is_none());
    assert_eq!(dis.content, "42");

    // Closed-call helper distinguishes open vs closed Tekken v15 and legacy calls.
    assert!(!has_mistral_closed_call(
        "[TOOL_CALLS]f[CALL_ID]c1[ARGS]{\"a\":1"
    ));
    assert!(has_mistral_closed_call(
        "[TOOL_CALLS]f[CALL_ID]c1[ARGS]{\"a\":1}"
    ));
    assert!(!has_mistral_closed_call("[TOOL_CALLS][{\"name\":\"f\""));
    assert!(has_mistral_closed_call(
        "[TOOL_CALLS][{\"name\":\"f\",\"arguments\":{}}]"
    ));
}

#[test]
fn mistral_repro_garbled_call_id_recovers_declared_tool() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        }),
    ];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let raw = concat!(
        "[TOOL_CALLS]bashน้าที่call_example_0001[ARGS]",
        r#"{"command": "wc -l docs/rpc-commands.md; rg -n '^## |^### |get_available_models|set_model|cycle_model|reload|model' docs/rpc-commands.md | head -140", "timeout": 30}"#,
        r#"[TOOL_CALLS]read":["path"] type="string" type="string""}"#,
    );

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
    assert_eq!(parsed.tool_calls[0].id, "call_example_0001");
    assert_eq!(parsed.tool_calls[0].name, "bash");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({
            "command": "wc -l docs/rpc-commands.md; rg -n '^## |^### |get_available_models|set_model|cycle_model|reload|model' docs/rpc-commands.md | head -140",
            "timeout": 30
        })
    );

    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, "");
    assert_eq!(streamed.tool_calls.len(), 1);
    assert_eq!(streamed.tool_calls[0].id, "call_example_0001");
    assert_eq!(streamed.tool_calls[0].name, "bash");
    assert_eq!(
        streamed.tool_calls[0].arguments,
        parsed.tool_calls[0].arguments
    );
}

#[test]
fn mistral_placeholder_heads_recover_all_parallel_calls() {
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
    let raw = (0..6)
        .map(|i| format!(r#"[TOOL_CALLS]read.escall_placeholder[ARGS]{{"path":"/workspace/file_{i}.md","limit":240}}"#))
        .collect::<String>();
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        &raw,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas.clone(),
    );
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 6);
    let ids: std::collections::BTreeSet<_> =
        parsed.tool_calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(
        ids.len(),
        6,
        "placeholder id must not repeat across parallel calls"
    );
    for (i, call) in parsed.tool_calls.iter().enumerate() {
        assert_eq!(call.name, "read");
        assert!(
            !call.id.contains("placeholder"),
            "unexpected id {}",
            call.id
        );
        assert_eq!(
            serde_json::from_str::<Value>(&call.arguments).unwrap(),
            json!({"path": format!("/workspace/file_{i}.md"), "limit": 240})
        );
    }

    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, "");
    assert_eq!(streamed.tool_calls.len(), 6);
    let streamed_ids: std::collections::BTreeSet<_> =
        streamed.tool_calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(streamed_ids.len(), 6);
    for (a, b) in streamed.tool_calls.iter().zip(&parsed.tool_calls) {
        assert!(a.id.starts_with("call_"));
        assert_eq!(a.name, b.name);
        assert_eq!(a.arguments, b.arguments);
    }
}

#[test]
fn mistral_prose_with_declared_tool_name_stays_content() {
    let schemas = bash_tool_schemas();
    for raw in [
        "Docs: the marker [TOOL_CALLS]bash is only prose here.",
        "Use `[TOOL_CALLS]bash` when describing the wire format.",
        "A literal [TOOL_CALLS]read mention stays text.",
        "Trailing syntax marker [TOOL_CALLS]read.",
    ] {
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
        assert!(parsed.tool_calls.is_empty(), "{raw}");
        assert_eq!(parsed.content, raw);
    }
}

#[test]
fn malformed_calls_do_not_end_as_an_empty_success() {
    let family = ParserFamily::Mistral5;
    let partial = "[TOOL_CALLS]edit[ARGS]{\"body\":";
    for (raw, finish, stop, expected) in [
        ("[TOOL_CALLS]edit", FinishReason::Stop, None, "error"),
        ("[TOOL_CALLS]edit[ARGS]", FinishReason::Stop, None, "error"),
        (
            "[TOOL_CALLS]edit[ARGS]null",
            FinishReason::Stop,
            None,
            "error",
        ),
        (
            "[TOOL_CALLS]edit[ARGS]{bad}",
            FinishReason::Stop,
            None,
            "error",
        ),
        (partial, FinishReason::Stop, None, "error"),
        (partial, FinishReason::Length, None, "length"),
        (partial, FinishReason::Stop, Some("end"), "stop"),
        (
            "[THINK][TOOL_CALLS]x[/THINK]done",
            FinishReason::Stop,
            None,
            "stop",
        ),
        (
            "[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b",
            FinishReason::Stop,
            None,
            "tool_calls",
        ),
        (
            "[TOOL_CALLS]a[ARGS]icall_0123[ARGS]{}",
            FinishReason::Stop,
            None,
            "tool_calls",
        ),
    ] {
        let parsed = parse_complete_with_finish_stop_and_tools(
            family, raw, false, true, true, finish, stop, None,
        );
        assert_eq!(parsed.invalid_tool_call, expected == "error", "{raw}");
        assert_eq!(
            parsed.tool_calls.len(),
            usize::from(expected == "tool_calls")
        );
        for defer in [false, true] {
            let mut driver = ChatSseDriver::new(
                "id".into(),
                "model".into(),
                1,
                false,
                1,
                OutputStreamParser::new(family, false, true, true),
            );
            driver.defer_tool_error = defer;
            let mut frames = Vec::new();
            for c in raw.chars() {
                frames.extend(driver.push_token(&c.to_string(), None, 1, 1));
            }
            frames.extend(driver.push_token_with_stop("", Some(finish), stop, 1, 0, 2, None, None));
            let chunks: Vec<Value> = frames
                .iter()
                .map(|s| serde_json::from_str(s).unwrap())
                .collect();
            let reasons: Vec<_> = chunks
                .iter()
                .filter_map(|x| x["choices"][0]["finish_reason"].as_str())
                .collect();
            assert_eq!(driver.invalid_tool_call, expected == "error", "{raw}");
            if expected == "error" {
                assert!(reasons.is_empty());
                assert_eq!(
                    chunks
                        .iter()
                        .filter(|x| x["error"]["type"] == "invalid_tool_call")
                        .count(),
                    usize::from(!defer)
                );
                assert!(!frames.iter().any(|s| s.contains("edit")));
            } else {
                assert_eq!(reasons, [expected]);
            }
        }
    }
}

#[test]
fn mistral_text_with_trailing_malformed_frame_keeps_text_without_error() {
    let schemas = bash_tool_schemas();
    let answer = "The RPC protocol has get_available_models, set_model, and cycle_model, but no reload command.";
    let base = format!("[THINK]Checking the RPC surface.[/THINK]\n{answer}");
    for trail in [
        "[TOOL_CALLS]bash",
        "[TOOL_CALLS]bash[CALL_ID]call_1",
        "[TOOL_CALLS]bash[ARGS]{\"command\":",
        "[TOOL_CALLS]{bad",
        "[TOOL_CALLS][{",
    ] {
        let raw = format!("{base}{trail}");
        let parsed = parse_complete_with_finish_stop_and_tools(
            ParserFamily::Mistral5,
            &raw,
            false,
            true,
            true,
            FinishReason::Stop,
            None,
            schemas.clone(),
        );
        assert!(!parsed.invalid_tool_call, "{trail}");
        assert!(parsed.tool_calls.is_empty(), "{trail}");
        assert_eq!(parsed.content, answer, "{trail}");
        assert_eq!(
            parsed.reasoning.as_deref(),
            Some("Checking the RPC surface.")
        );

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
            for c in raw.chars() {
                frames.extend(driver.push_token(&c.to_string(), None, 1, 1));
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
            assert!(!driver.invalid_tool_call, "{trail}");
            assert!(
                chunks.iter().all(|x| x["error"].is_null()),
                "{trail} emitted an error frame"
            );
            let reasons: Vec<_> = chunks
                .iter()
                .filter_map(|x| x["choices"][0]["finish_reason"].as_str())
                .collect();
            assert_eq!(reasons, ["stop"], "{trail}");
            let streamed: String = chunks
                .iter()
                .filter_map(|x| x["choices"][0]["delta"]["content"].as_str())
                .collect();
            assert_eq!(streamed, answer, "{trail}");
        }
    }
}
#[test]
fn mistral_whitespace_only_content_before_malformed_frame_still_errors() {
    let raw = " \n[TOOL_CALLS]bash[ARGS]{\"command\":";
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        raw,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        bash_tool_schemas(),
    );
    assert!(parsed.invalid_tool_call);
}

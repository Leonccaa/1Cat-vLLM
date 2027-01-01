// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.2 — Regression unit tests for DSML single-tool completion, embedded DSML tags,
// bare invoke trailing prose, DsmlOrHermes bare `<function=...>` safety, and per-index tool buffering.

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use super::dsml::{DsmlStreamParser, has_dsml_closed_call};
use super::stream_kv::coalesce_tool_deltas;
use super::{
    OutputStreamParser, ParsedEvent, ParserFamily, ToolDelta, collect_parsed_events,
    parse_complete, parse_complete_with_finish,
};
use crate::responses::ResponsesStreamDriver;

fn stream_1char(
    family: ParserFamily,
    raw: &str,
    implicit_thinking: bool,
    parse_reasoning: bool,
) -> (Vec<ParsedEvent>, bool) {
    let mut parser = OutputStreamParser::new(family, implicit_thinking, parse_reasoning, true)
        .with_buffered_tool_calls();
    let mut events = Vec::new();
    for ch in raw.chars() {
        let mut buf = [0u8; 4];
        events.extend(parser.push(ch.encode_utf8(&mut buf)));
    }
    events.extend(parser.finish());
    (events, parser.had_truncated_tool_call())
}

#[test]
fn p0_3_responses_parallel_tool_calls_false_wrapped_dsml_completes_cleanly() {
    // Simulates `parallel_tool_calls: false` where `SingleToolStopMask` forces EOS right after
    // the first `</｜DSML｜ invoke>` without waiting for `</｜DSML｜ calls>`.
    let raw = concat!(
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"bash\">\n",
        "<｜DSML｜ parameter name=\"command\" string=\"true\">ls -la</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>",
    );

    for matched_stop in [None, Some("</｜DSML｜ invoke>")] {
        let parser = OutputStreamParser::new(ParserFamily::DeepSeekV41, false, true, true)
            .with_buffered_tool_calls();
        let mut driver = ResponsesStreamDriver::new(
            "resp_dsml_single".to_string(),
            "DeepSeek-V4.1".to_string(),
            1_700_000_000,
            16,
            parser,
        );
        let mut evs = driver.ensure_started();
        evs.extend(driver.push_token_with_stop(
            raw,
            Some(FinishReason::Stop),
            matched_stop,
            16,
            0,
            12,
        ));
        let (kind, payload) = evs.last().expect("terminal event");
        assert_eq!(
            *kind, "response.completed",
            "matched_stop={matched_stop:?} payload={payload}"
        );
        let val: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(val["response"]["status"], "completed");
        assert!(val["response"]["incomplete_details"].is_null());
        let output = val["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"], "function_call");
        assert_eq!(output[0]["name"], "bash");
        assert_eq!(output[0]["arguments"], "{\"command\":\"ls -la\"}");
    }
}

#[test]
fn p0_3_bare_dsml_invoke_emits_trailing_prose_and_clears_in_flight() {
    let raw = concat!(
        "<｜DSML｜ invoke name=\"bash\">\n",
        "<｜DSML｜ parameter name=\"command\" string=\"true\">pwd</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>Trailing prose here.",
    );
    let mut dsml = DsmlStreamParser::new_v41(None);
    let mut deltas = dsml.push(raw);
    assert!(
        !dsml.has_in_flight_tool_call(),
        "bare invoke must transition back to Outside after </｜DSML｜ invoke>"
    );
    deltas.extend(dsml.finish());
    let deltas = coalesce_tool_deltas(deltas);
    assert!(
        deltas
            .iter()
            .any(|d| matches!(d, ToolDelta::Text(t) if t == "Trailing prose here."))
    );

    let (events, truncated) = stream_1char(ParserFamily::DeepSeekV41, raw, false, false);
    assert!(!truncated);
    let parsed = collect_parsed_events(ParserFamily::DeepSeekV41, events);
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "bash");
    assert_eq!(parsed.tool_calls[0].arguments, "{\"command\":\"pwd\"}");
    assert_eq!(parsed.content, "Trailing prose here.");
}

#[test]
fn p0_3_wrapped_dsml_block_reports_in_flight_only_when_second_invoke_starts() {
    let mut dsml = DsmlStreamParser::new_v41(None);
    let first = concat!(
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"a\"></｜DSML｜ invoke>\n",
    );
    let _ = dsml.push(first);
    assert!(
        !dsml.has_in_flight_tool_call(),
        "completed first invoke followed only by whitespace is not in-flight"
    );

    // Partial `<｜` starts a second invoke (cannot be `</｜DSML｜ calls>`), so it IS in-flight.
    let _ = dsml.push("<｜DSML｜ inv");
    assert!(dsml.has_in_flight_tool_call());

    // Partial `</｜DSML｜ ca` after a completed invoke is a closing wrapper, NOT a new invoke.
    let mut dsml_closing = DsmlStreamParser::new_v41(None);
    let _ = dsml_closing.push(first);
    let _ = dsml_closing.push("</｜DSML｜ ca");
    assert!(!dsml_closing.has_in_flight_tool_call());
}

#[test]
fn p0_4_embedded_dsml_tags_inside_param_values_are_preserved_streaming_and_complete() {
    let v41_cases = [
        "grep '</｜DSML｜ calls>' /tmp/serve.log",
        "echo '</｜DSML｜ parameter>'",
        "echo '</｜DSML｜ invoke>'",
        "printf '%s\\n' '</｜DSML｜ parameter>' '</｜DSML｜ invoke>' '</｜DSML｜ calls>'",
    ];
    for cmd in v41_cases {
        let raw = format!(
            "<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"bash\">\n\
             <｜DSML｜ parameter name=\"command\" string=\"true\">{cmd}</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>"
        );
        let ns = parse_complete(ParserFamily::DeepSeekV41, &raw, false, false, true);
        assert_eq!(ns.tool_calls.len(), 1, "cmd={cmd}");
        assert_eq!(ns.tool_calls[0].name, "bash");
        let parsed_args: Value = serde_json::from_str(&ns.tool_calls[0].arguments).unwrap();
        assert_eq!(
            parsed_args["command"],
            json!(cmd),
            "non-streaming cmd={cmd}"
        );

        // 1-char streaming must preserve the exact command without premature close.
        let (evs, truncated) = stream_1char(ParserFamily::DeepSeekV41, &raw, false, false);
        assert!(!truncated, "cmd={cmd}");
        let st = collect_parsed_events(ParserFamily::DeepSeekV41, evs);
        assert_eq!(st.tool_calls.len(), 1, "1-char cmd={cmd}");
        let st_args: Value = serde_json::from_str(&st.tool_calls[0].arguments).unwrap();
        assert_eq!(st_args["command"], json!(cmd), "1-char cmd={cmd}");

        // Chunked across the embedded tag boundary must also match identically.
        let split_at = raw
            .find("DSML")
            .and_then(|first| raw[first + 4..].find("DSML").map(|s| first + 4 + s + 2))
            .unwrap_or(raw.len() / 2);
        let mut chunk_parser =
            OutputStreamParser::new(ParserFamily::DeepSeekV41, false, false, true)
                .with_buffered_tool_calls();
        let mut chunk_evs = chunk_parser.push(&raw[..split_at]);
        chunk_evs.extend(chunk_parser.push(&raw[split_at..]));
        chunk_evs.extend(chunk_parser.finish());
        let ch_parsed = collect_parsed_events(ParserFamily::DeepSeekV41, chunk_evs);
        assert_eq!(ch_parsed.tool_calls.len(), 1, "chunked cmd={cmd}");
        let ch_args: Value = serde_json::from_str(&ch_parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(ch_args["command"], json!(cmd), "chunked cmd={cmd}");
    }

    // DeepSeek-V3.2 embedded tags also preserved.
    let v32_cmd = "grep '</｜DSML｜function_calls>' /tmp/log && echo '</｜DSML｜parameter>'";
    let v32_raw = format!(
        "<｜DSML｜function_calls>\
         <｜DSML｜invoke name=\"bash\">\
         <｜DSML｜parameter name=\"command\" string=\"true\">{v32_cmd}</｜DSML｜parameter>\
         </｜DSML｜invoke>\
         </｜DSML｜function_calls>"
    );
    let (v32_evs, v32_trunc) = stream_1char(ParserFamily::DeepSeekV32, &v32_raw, false, false);
    assert!(!v32_trunc);
    let v32_parsed = collect_parsed_events(ParserFamily::DeepSeekV32, v32_evs);
    assert_eq!(v32_parsed.tool_calls.len(), 1);
    let v32_args: Value = serde_json::from_str(&v32_parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(v32_args["command"], json!(v32_cmd));

    // Truncation (`FinishReason::Length`) mid-param containing `</｜DSML｜ calls>` must NOT
    // fabricate a completed tool call via the EOF-only fallback!
    let truncated_raw = concat!(
        "<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">",
        "<｜DSML｜ parameter name=\"command\" string=\"true\">grep '</｜DSML｜ calls>' /tmp/lo",
    );
    let truncated_out = parse_complete_with_finish(
        ParserFamily::DeepSeekV41,
        truncated_raw,
        false,
        false,
        true,
        FinishReason::Length,
    );
    assert!(
        truncated_out.tool_calls.is_empty(),
        "truncated param must not fabricate a call: {:?}",
        truncated_out.tool_calls
    );
}

#[test]
fn p0_4_has_dsml_closed_call_ignores_embedded_tags_inside_params() {
    let open_with_embedded = concat!(
        "<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">",
        "<｜DSML｜ parameter name=\"command\" string=\"true\">",
        "echo '</｜DSML｜ invoke>' && echo '</｜DSML｜ parameter>' && echo '</｜DSML｜ calls>'",
    );
    assert!(!has_dsml_closed_call(open_with_embedded));

    let param_closed_only = format!("{open_with_embedded}</｜DSML｜ parameter>");
    assert!(!has_dsml_closed_call(&param_closed_only));

    let invoke_closed = format!("{param_closed_only}</｜DSML｜ invoke>");
    assert!(has_dsml_closed_call(&invoke_closed));
}

#[test]
fn p0_5_deepseek_prose_bare_function_xml_stays_plain_text_while_tool_call_tag_works() {
    let prose =
        "Example XML: <function=get_weather><parameter=city>Paris</parameter></function> done.";
    for family in [ParserFamily::DeepSeekV41, ParserFamily::DeepSeekV32] {
        let parsed = parse_complete(family, prose, false, false, true);
        assert!(
            parsed.tool_calls.is_empty(),
            "family={family:?} hijacked prose into tool calls: {:?}",
            parsed.tool_calls
        );
        assert_eq!(parsed.content, prose, "family={family:?}");

        let (evs, truncated) = stream_1char(family, prose, false, false);
        assert!(!truncated);
        let st = collect_parsed_events(family, evs);
        assert!(st.tool_calls.is_empty(), "stream family={family:?}");
        assert_eq!(st.content, prose, "stream family={family:?}");
    }

    // Explicit `<tool_call>{...}</tool_call>` Hermes fallback remains active on DeepSeek.
    let hermes_json =
        r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#;
    let fallback = parse_complete(ParserFamily::DeepSeekV41, hermes_json, false, false, true);
    assert_eq!(fallback.tool_calls.len(), 1);
    assert_eq!(fallback.tool_calls[0].name, "get_weather");
}

#[test]
fn p0_5_buffered_tool_events_are_keyed_per_index_and_do_not_block_text() {
    let mut parser = OutputStreamParser::new(ParserFamily::DeepSeekV41, false, false, true)
        .with_buffered_tool_calls();
    let mut out = Vec::new();

    // Index 0 opens and stays incomplete; index 1 opens and completes; plain text arrives in between.
    parser.route_tool_delta(
        ToolDelta::Start {
            index: 0,
            id: "call_0".to_string(),
            name: "first".to_string(),
        },
        &mut out,
    );
    parser.route_tool_delta(
        ToolDelta::ArgsDelta {
            index: 0,
            delta: "{\"a\":".to_string(),
        },
        &mut out,
    );
    parser.route_tool_delta(ToolDelta::Text("interleaved prose".to_string()), &mut out);
    // Plain text must flush immediately without waiting behind pending index 0!
    assert!(
        matches!(out.as_slice(), [ParsedEvent::Content(t)] if t == "interleaved prose"),
        "expected immediate text emission, got {out:?}"
    );
    out.clear();

    parser.route_tool_delta(
        ToolDelta::Start {
            index: 1,
            id: "call_1".to_string(),
            name: "second".to_string(),
        },
        &mut out,
    );
    parser.route_tool_delta(
        ToolDelta::ArgsDelta {
            index: 1,
            delta: "{\"b\":2}".to_string(),
        },
        &mut out,
    );
    parser.route_tool_delta(ToolDelta::Complete { index: 1 }, &mut out);

    // Completing index 1 must flush ONLY index 1 — index 0 remains buffered and unemitted!
    assert!(
        out.iter().all(|ev| match ev {
            ParsedEvent::ToolStart { index, .. }
            | ParsedEvent::ToolArgsDelta { index, .. }
            | ParsedEvent::ToolComplete { index } => *index == 1,
            _ => false,
        }),
        "completing index 1 leaked index 0 events: {out:?}"
    );
    assert_eq!(out.len(), 3);

    // Finishing drops the unclosed index 0 and marks `had_truncated_tool_call() == true`.
    let tail = parser.finish();
    assert!(tail.is_empty(), "unclosed index 0 must not flush: {tail:?}");
    assert!(parser.had_truncated_tool_call());
}

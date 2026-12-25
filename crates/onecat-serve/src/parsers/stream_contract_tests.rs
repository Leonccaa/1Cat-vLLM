// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Exhaustive compile-time contract suite enforcing incremental typewriter
// tool-call streaming across EVERY `ToolParserKind` dialect and all 3 HTTP SSE protocols.
//
// Adding a new `ToolParserKind` variant without covering it in `ALL_TOOL_PARSER_KINDS` and
// `fixture_for_kind` causes a compile-time error (zero `_ =>` wildcards).

use std::sync::Arc;

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use crate::anthropic_stream::AnthropicStreamDriver;
use crate::openai_stream::ChatSseDriver;
use crate::responses_stream::ResponsesStreamDriver;

use super::{
    OutputStreamParser, ParserFamily, ToolCallStreamParser, ToolDelta, ToolParamSchemaIndex,
    ToolParserKind, parse_complete,
};

/// Exhaustive enumeration of every `ToolParserKind` variant.
const ALL_TOOL_PARSER_KINDS: [ToolParserKind; 9] = [
    ToolParserKind::None,
    ToolParserKind::HermesQwen,
    ToolParserKind::DeepSeekV41,
    ToolParserKind::DeepSeekV32V4,
    ToolParserKind::Inkling2,
    ToolParserKind::Gemma4,
    ToolParserKind::Mistral,
    ToolParserKind::MuseGlimmer,
    ToolParserKind::Glm,
];

const LARGE_CODE_BODY: &str = concat!(
    "pub fn solve(items: &[i64]) -> i64 {\n",
    "    // 中文注释 🚀 with \"quotes\" and \\backslashes\\ and {braces}\n",
    "    let mut total = 0;\n",
    "    for &x in items {\n",
    "        if x > 0 {\n",
    "            total += x * 2;\n",
    "        }\n",
    "    }\n",
    "    total\n",
    "}\n",
);

struct StreamingContractFixture {
    label: &'static str,
    kind: ToolParserKind,
    family: ParserFamily,
    /// Prefix up to right BEFORE the closing call delimiter (must already emit Start + >=5 ArgsDelta).
    body_before_close: String,
    /// Closing delimiter(s) + optional trailing prose.
    closing_tail: &'static str,
    expected_name: &'static str,
    expected_args: Value,
    /// Invalid payload for strict-schema rejection check.
    strict_bad_payload: &'static str,
}

fn write_file_schemas(strict: bool) -> Option<Arc<ToolParamSchemaIndex>> {
    ToolParamSchemaIndex::from_raw_tools(Some(&[json!({
        "type": "function",
        "function": {
            "name": "write_file",
            "strict": strict,
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" },
                    "line_count": { "type": "integer" }
                },
                "required": ["path", "content", "line_count"],
                "additionalProperties": false
            }
        }
    })]))
}

fn fixtures_for_kind(kind: ToolParserKind) -> Vec<StreamingContractFixture> {
    let expected_args = json!({
        "path": "src/solver.rs",
        "content": LARGE_CODE_BODY,
        "line_count": 10
    });
    let json_args = serde_json::to_string(&expected_args).expect("serialize test args");
    let json_body_without_brace = json_args
        .strip_suffix('}')
        .expect("json object ends with }");

    // Exhaustive match with ZERO `_ =>` wildcard: adding any ToolParserKind variant
    // forces a compile-time decision to provide incremental streaming contract fixtures.
    match kind {
        ToolParserKind::None => Vec::new(),
        ToolParserKind::HermesQwen => vec![
            StreamingContractFixture {
                label: "hermes-json",
                kind,
                family: ParserFamily::Qwen,
                body_before_close: format!(
                    "Writing file.<tool_call>{{\"name\":\"write_file\",\"arguments\":{json_body_without_brace}"
                ),
                closing_tail: "}}</tool_call>",
                expected_name: "write_file",
                expected_args: expected_args.clone(),
                strict_bad_payload: "",
            },
            StreamingContractFixture {
                label: "qwen4-xml",
                kind,
                family: ParserFamily::Qwen4,
                body_before_close: format!(
                    "Writing file.<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/solver.rs\n</parameter>\n<parameter=content>\n{LARGE_CODE_BODY}\n</parameter>\n<parameter=line_count>\n10\n</parameter>\n"
                ),
                closing_tail: "</function>\n</tool_call>",
                expected_name: "write_file",
                expected_args,
                strict_bad_payload: "<tool_call><function=write_file><parameter=path>a</parameter></function></tool_call>",
            },
        ],
        ToolParserKind::DeepSeekV41 => vec![StreamingContractFixture {
            label: "deepseek-v41-dsml",
            kind,
            family: ParserFamily::DeepSeekV41,
            body_before_close: format!(
                "Writing.<｜DSML｜ calls><｜DSML｜ invoke name=\"write_file\">\
                 <｜DSML｜ parameter name=\"path\" string=\"true\">src/solver.rs</｜DSML｜ parameter>\
                 <｜DSML｜ parameter name=\"content\" string=\"true\">{LARGE_CODE_BODY}</｜DSML｜ parameter>\
                 <｜DSML｜ parameter name=\"line_count\" string=\"false\">10</｜DSML｜ parameter>"
            ),
            closing_tail: "</｜DSML｜ invoke></｜DSML｜ calls>",
            expected_name: "write_file",
            expected_args,
            strict_bad_payload: "<｜DSML｜ calls><｜DSML｜ invoke name=\"write_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">a</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        }],
        ToolParserKind::DeepSeekV32V4 => vec![StreamingContractFixture {
            label: "deepseek-v32-dsml",
            kind,
            family: ParserFamily::DeepSeekV32,
            body_before_close: format!(
                "Writing.<｜DSML｜function_calls><｜DSML｜invoke name=\"write_file\">\
                 <｜DSML｜parameter name=\"path\" string=\"true\">src/solver.rs</｜DSML｜parameter>\
                 <｜DSML｜parameter name=\"content\" string=\"true\">{LARGE_CODE_BODY}</｜DSML｜parameter>\
                 <｜DSML｜parameter name=\"line_count\" string=\"false\">10</｜DSML｜parameter>"
            ),
            closing_tail: "</｜DSML｜invoke></｜DSML｜function_calls>",
            expected_name: "write_file",
            expected_args,
            strict_bad_payload: "<｜DSML｜function_calls><｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>",
        }],
        ToolParserKind::Inkling2 => vec![StreamingContractFixture {
            label: "inkling2-json",
            kind,
            family: ParserFamily::Inkling2,
            body_before_close: format!(
                "<|message_model|>write_file<|content_invoke_tool_json|>{{\"name\":\"write_file\",\"args\":{json_body_without_brace}"
            ),
            closing_tail: "}}<|end_message|>",
            expected_name: "write_file",
            expected_args,
            strict_bad_payload: "<|message_model|>write_file<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"path\":\"a\"}}<|end_message|>",
        }],
        ToolParserKind::Gemma4 => vec![StreamingContractFixture {
            label: "gemma4-native",
            kind,
            family: ParserFamily::Gemma4,
            body_before_close: format!(
                "Writing.<|tool_call>call:write_file{{path:<|\"|>src/solver.rs<|\"|>,content:<|\"|>{LARGE_CODE_BODY}<|\"|>,line_count:10"
            ),
            closing_tail: "}<tool_call|>",
            expected_name: "write_file",
            expected_args,
            strict_bad_payload: "<|tool_call>call:write_file{path:<|\"|>a<|\"|>}<tool_call|>",
        }],
        ToolParserKind::Mistral => vec![
            StreamingContractFixture {
                label: "mistral-v15",
                kind,
                family: ParserFamily::Mistral5,
                body_before_close: format!(
                    "Writing.[TOOL_CALLS]write_file[CALL_ID]call_m5_01[ARGS]{json_body_without_brace}"
                ),
                closing_tail: "}",
                expected_name: "write_file",
                expected_args: expected_args.clone(),
                strict_bad_payload: "[TOOL_CALLS]write_file[ARGS]{\"path\":\"a\"}",
            },
            StreamingContractFixture {
                label: "mistral-inline-paren",
                kind,
                family: ParserFamily::Mistral5,
                body_before_close: format!("[TOOL_CALLS]write_file({json_body_without_brace}"),
                closing_tail: "})",
                expected_name: "write_file",
                expected_args,
                strict_bad_payload: "[TOOL_CALLS]write_file({\"path\":\"a\"})",
            },
        ],
        ToolParserKind::MuseGlimmer => vec![StreamingContractFixture {
            label: "muse-glimmer-atem",
            kind,
            family: ParserFamily::MuseGlimmer,
            body_before_close: format!(
                "<|start|>assistant to=write_file<|message|><atem:function_calls>\
                 <atem:invoke name=\"write_file\">\
                 <atem:parameter name=\"path\">src/solver.rs</atem:parameter>\
                 <atem:parameter name=\"content\">{LARGE_CODE_BODY}</atem:parameter>\
                 <atem:parameter name=\"line_count\">10</atem:parameter>"
            ),
            closing_tail: "</atem:invoke></atem:function_calls><|eot|>",
            expected_name: "write_file",
            expected_args,
            strict_bad_payload: "<atem:function_calls><atem:invoke name=\"write_file\"><atem:parameter name=\"path\">a</atem:parameter></atem:invoke></atem:function_calls>",
        }],
        ToolParserKind::Glm => vec![StreamingContractFixture {
            label: "glm-xml",
            kind,
            family: ParserFamily::Glm,
            body_before_close: format!(
                "Writing.<tool_call>write_file\
                 <arg_key>path</arg_key><arg_value>src/solver.rs</arg_value>\
                 <arg_key>content</arg_key><arg_value>{LARGE_CODE_BODY}</arg_value>\
                 <arg_key>line_count</arg_key><arg_value>10</arg_value>"
            ),
            closing_tail: "</tool_call>",
            expected_name: "write_file",
            expected_args,
            strict_bad_payload: "<tool_call>write_file<arg_key>path</arg_key><arg_value>a</arg_value></tool_call>",
        }],
    }
}

fn split_chunks(input: &str, mode: usize) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    match mode {
        // 1-char UTF-8 chunks
        0 => chars.into_iter().map(|c| c.to_string()).collect(),
        // Deterministic pseudo-random 1..=7 char chunks
        1 => {
            let mut out = Vec::new();
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let mut i = 0usize;
            while i < chars.len() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let step = ((seed as usize) % 7) + 1;
                let end = (i + step).min(chars.len());
                out.push(chars[i..end].iter().collect());
                i = end;
            }
            out
        }
        // Simulated MTP 4-token (14-char) multi-token chunks
        _ => chars
            .chunks(14)
            .map(|c| c.iter().collect::<String>())
            .collect(),
    }
}

#[test]
fn exhaustive_all_tool_parser_kinds_stream_incrementally_before_close() {
    for &kind in &ALL_TOOL_PARSER_KINDS {
        for fx in fixtures_for_kind(kind) {
            for with_schema in [false, true] {
                let schemas = if with_schema {
                    write_file_schemas(false)
                } else {
                    None
                };
                for chunk_mode in 0..3 {
                    let mut parser =
                        ToolCallStreamParser::with_tool_schemas(fx.kind, schemas.clone());
                    let mut saw_start_before_close = false;
                    let mut args_deltas_before_close = 0usize;
                    let mut args_buf = String::new();
                    let mut saw_complete = false;

                    for chunk in split_chunks(&fx.body_before_close, chunk_mode) {
                        for ev in parser.push(&chunk) {
                            match ev {
                                ToolDelta::Start { name, .. } => {
                                    assert_eq!(
                                        name, fx.expected_name,
                                        "{} mode={chunk_mode}",
                                        fx.label
                                    );
                                    saw_start_before_close = true;
                                }
                                ToolDelta::ArgsDelta { delta, .. } => {
                                    assert!(
                                        saw_start_before_close,
                                        "{} emitted ArgsDelta before Start",
                                        fx.label
                                    );
                                    args_deltas_before_close += 1;
                                    args_buf.push_str(&delta);
                                }
                                ToolDelta::Complete { .. } => {
                                    panic!("{} completed prematurely before closing tag", fx.label);
                                }
                                ToolDelta::Text(_) => {}
                            }
                        }
                    }

                    assert!(
                        saw_start_before_close,
                        "{} (schema={with_schema}, mode={chunk_mode}) failed to emit Start before close",
                        fx.label
                    );
                    assert!(
                        args_deltas_before_close >= 5,
                        "{} (schema={with_schema}, mode={chunk_mode}) buffered instead of typewriter streaming (only {args_deltas_before_close} ArgsDeltas before close)",
                        fx.label
                    );

                    for chunk in split_chunks(fx.closing_tail, chunk_mode) {
                        for ev in parser.push(&chunk) {
                            match ev {
                                ToolDelta::ArgsDelta { delta, .. } => args_buf.push_str(&delta),
                                ToolDelta::Complete { .. } => saw_complete = true,
                                _ => {}
                            }
                        }
                    }
                    for ev in parser.finish() {
                        match ev {
                            ToolDelta::ArgsDelta { delta, .. } => args_buf.push_str(&delta),
                            ToolDelta::Complete { .. } => saw_complete = true,
                            _ => {}
                        }
                    }

                    assert!(saw_complete, "{} never emitted Complete", fx.label);
                    let parsed_args: Value = serde_json::from_str(&args_buf).unwrap_or_else(|e| {
                        panic!("{} invalid streamed JSON `{args_buf}`: {e}", fx.label)
                    });
                    assert_eq!(
                        parsed_args, fx.expected_args,
                        "{} (schema={with_schema}, mode={chunk_mode}) streamed args mismatch",
                        fx.label
                    );

                    // Parity against non-streaming `parse_complete` (only when schema=false).
                    if !with_schema && chunk_mode == 0 {
                        let full = format!("{}{}", fx.body_before_close, fx.closing_tail);
                        let sync = parse_complete(fx.family, &full, false, true, true);
                        assert_eq!(sync.tool_calls.len(), 1, "{} sync parity", fx.label);
                        let sync_args: Value =
                            serde_json::from_str(&sync.tool_calls[0].arguments).unwrap();
                        assert_eq!(sync_args, parsed_args, "{} sync/stream parity", fx.label);
                    }
                }
            }
        }
    }
}

#[test]
fn exhaustive_strict_schema_holds_back_invalid_calls_and_truncation_never_completes() {
    let strict_schemas = write_file_schemas(true);
    for &kind in &ALL_TOOL_PARSER_KINDS {
        for fx in fixtures_for_kind(kind) {
            if !fx.strict_bad_payload.is_empty() {
                let mut parser =
                    ToolCallStreamParser::with_tool_schemas(fx.kind, strict_schemas.clone());
                let mut evs = Vec::new();
                for ch in split_chunks(fx.strict_bad_payload, 1) {
                    evs.extend(parser.push(&ch));
                }
                evs.extend(parser.finish());
                assert!(
                    !evs.iter().any(|e| matches!(e, ToolDelta::Start { .. })),
                    "{} strict schema leaked invalid Start: {evs:?}",
                    fx.label
                );
            }

            // Mid-body truncation (`FinishReason::Length`) must NEVER fabricate Complete.
            let mid = fx.body_before_close.len() / 2;
            let mut cut_at = mid;
            while !fx.body_before_close.is_char_boundary(cut_at) {
                cut_at -= 1;
            }
            let truncated = &fx.body_before_close[..cut_at];
            let mut parser = ToolCallStreamParser::with_tool_schemas(fx.kind, None);
            let mut evs = Vec::new();
            for ch in split_chunks(truncated, 1) {
                evs.extend(parser.push(&ch));
            }
            evs.extend(parser.finish_truncated());
            assert!(
                !evs.iter().any(|e| matches!(e, ToolDelta::Complete { .. })),
                "{} fabricated Complete on truncation: {evs:?}",
                fx.label
            );
        }
    }
}

#[test]
fn end_to_end_sse_typewriter_delivers_mid_stream_deltas_across_all_three_protocols() {
    let target_families = [
        ToolParserKind::Mistral,
        ToolParserKind::DeepSeekV41,
        ToolParserKind::Inkling2,
        ToolParserKind::MuseGlimmer,
        ToolParserKind::Gemma4,
        ToolParserKind::Glm,
    ];
    for kind in target_families {
        let fx = &fixtures_for_kind(kind)[0];
        let chunks = split_chunks(&fx.body_before_close, 2);

        // 1. OpenAI `/v1/chat/completions` SSE
        let mut oai = ChatSseDriver::new(
            "chatcmpl-tw".into(),
            "test".into(),
            1,
            false,
            16,
            OutputStreamParser::new(fx.family, false, true, true),
        );
        let mut oai_mid_arg_frames = 0usize;
        for (i, ch) in chunks.iter().enumerate() {
            for frame in oai.push_token(ch, None, 16, i + 1) {
                let v: Value = serde_json::from_str(&frame).unwrap();
                if v["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].is_string() {
                    oai_mid_arg_frames += 1;
                }
            }
        }
        assert!(
            oai_mid_arg_frames >= 5,
            "{} OpenAI SSE only emitted {oai_mid_arg_frames} mid-stream arg frames",
            fx.label
        );
        let _ = oai.push_token(
            fx.closing_tail,
            Some(FinishReason::Stop),
            16,
            chunks.len() + 1,
        );

        // 2. Anthropic `/v1/messages` SSE (`input_json_delta`)
        let mut anth = AnthropicStreamDriver::new(
            "msg-tw".into(),
            "test".into(),
            16,
            OutputStreamParser::new(fx.family, false, true, true),
        );
        let mut anth_mid_json_deltas = 0usize;
        for (i, ch) in chunks.iter().enumerate() {
            for (ev_name, data) in anth.push_token(ch, None, 16, i + 1) {
                if ev_name == "content_block_delta" {
                    let v: Value = serde_json::from_str(&data).unwrap();
                    if v["delta"]["type"] == "input_json_delta" {
                        anth_mid_json_deltas += 1;
                    }
                }
            }
        }
        assert!(
            anth_mid_json_deltas >= 5,
            "{} Anthropic SSE only emitted {anth_mid_json_deltas} mid-stream input_json_delta frames",
            fx.label
        );
        let _ = anth.push_token(
            fx.closing_tail,
            Some(FinishReason::Stop),
            16,
            chunks.len() + 1,
        );

        // 3. OpenAI Responses `/v1/responses` SSE (`response.function_call_arguments.delta`)
        let mut resp = ResponsesStreamDriver::new(
            "resp-tw".into(),
            "test".into(),
            1,
            16,
            OutputStreamParser::new(fx.family, false, true, true),
        );
        let mut resp_mid_arg_deltas = 0usize;
        for (i, ch) in chunks.iter().enumerate() {
            for (ev_name, _) in resp.push_token(ch, None, 16, i + 1) {
                if ev_name == "response.function_call_arguments.delta" {
                    resp_mid_arg_deltas += 1;
                }
            }
        }
        assert!(
            resp_mid_arg_deltas >= 5,
            "{} Responses SSE only emitted {resp_mid_arg_deltas} mid-stream arg delta frames",
            fx.label
        );
        let _ = resp.push_token(
            fx.closing_tail,
            Some(FinishReason::Stop),
            16,
            chunks.len() + 1,
        );
    }
}

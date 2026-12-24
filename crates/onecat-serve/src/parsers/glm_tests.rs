// SPDX-License-Identifier: Apache-2.0
// Tests for the GLM XML tool-call parser (`glm.rs`) and its family wiring.

use std::sync::Arc;

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use super::glm_token_fixtures::{
    TRIMMED_WEATHER_AND_NOTE_TEXT, TRIMMED_WEATHER_AND_NOTE_TOKENS, WEATHER_AND_NOTE_TEXT,
    WEATHER_AND_NOTE_TOKENS, ZERO_ARGUMENTS_TEXT, ZERO_ARGUMENTS_TOKENS,
};
use super::{
    OutputStreamParser, ParsedOutput, ParserFamily, ToolCallStreamParser, ToolDelta,
    ToolParamSchemaIndex, ToolParserKind, collect_parsed_events, has_glm_closed_call,
    parse_complete, parse_complete_with_finish_stop_and_tools,
};

fn tool(name: &str, properties: Value) -> Value {
    json!({"type": "function", "function": {
        "name": name,
        "parameters": {"type": "object", "properties": properties}
    }})
}

fn schemas() -> Option<Arc<ToolParamSchemaIndex>> {
    let tools = vec![
        tool(
            "get_weather",
            json!({
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "verbose": {"type": "boolean"},
                "details": {"type": "object"}
            }),
        ),
        tool(
            "send_note",
            json!({"text": {"type": "string"}, "priority": {"type": "integer"}}),
        ),
        tool("get_current_date", json!({})),
        tool(
            "delegate",
            json!({
                "task": {"type": "string"},
                "count": {"type": "integer"},
                "flag": {"type": "boolean"},
                "items": {"type": "array"},
                "data": {"type": "object"},
                "note": {"type": ["string", "array"]},
                "optional": {"type": ["string", "null"]}
            }),
        ),
        json!({"type": "function", "function": {
            "name": "pick",
            "parameters": {"type": "object", "oneOf": [
                {"properties": {"a": {"type": "integer"}}, "required": ["a"]},
                {"properties": {"b": {"type": "string"}}, "required": ["b"]}
            ]}
        }}),
    ];
    ToolParamSchemaIndex::from_raw_tools(Some(&tools))
}

#[derive(Debug, PartialEq)]
struct Call {
    name: String,
    args: String,
    completed: bool,
}

struct Run {
    text: String,
    calls: Vec<Call>,
}

/// Feeds `chunks` into the tool parser and asserts the streaming contract on every event:
/// the arguments streamed so far are a prefix of the final arguments.
fn run_tools(chunks: &[&str], schemas: Option<Arc<ToolParamSchemaIndex>>, truncated: bool) -> Run {
    let mut parser = ToolCallStreamParser::with_tool_schemas(ToolParserKind::Glm, schemas);
    let mut events = Vec::new();
    for chunk in chunks {
        events.extend(parser.push(chunk));
    }
    events.extend(if truncated {
        parser.finish_truncated()
    } else {
        parser.finish()
    });
    let mut run = Run {
        text: String::new(),
        calls: Vec::new(),
    };
    for ev in events {
        match ev {
            ToolDelta::Text(t) => run.text.push_str(&t),
            ToolDelta::Start { index, name, .. } => {
                assert_eq!(run.calls.len(), index);
                run.calls.push(Call {
                    name,
                    args: String::new(),
                    completed: false,
                });
            }
            ToolDelta::ArgsDelta { index, delta } => run.calls[index].args.push_str(&delta),
            ToolDelta::Complete { index } => run.calls[index].completed = true,
        }
    }
    run
}

fn run_whole(text: &str) -> Run {
    run_tools(&[text], schemas(), false)
}

fn args_of(call: &Call) -> Value {
    serde_json::from_str(&call.args).unwrap_or_else(|e| panic!("invalid args {:?}: {e}", call.args))
}

/// Every delta of a streamed run extends the arguments toward the final JSON.
fn assert_prefix_property(chunks: &[&str], schemas: Option<Arc<ToolParamSchemaIndex>>) {
    let mut parser = ToolCallStreamParser::with_tool_schemas(ToolParserKind::Glm, schemas);
    let mut args: Vec<String> = Vec::new();
    let mut history: Vec<Vec<String>> = Vec::new();
    let apply = |events: Vec<ToolDelta>, args: &mut Vec<String>| {
        for ev in events {
            match ev {
                ToolDelta::Start { index, .. } => {
                    assert_eq!(args.len(), index);
                    args.push(String::new());
                }
                ToolDelta::ArgsDelta { index, delta } => args[index].push_str(&delta),
                _ => {}
            }
        }
    };
    for chunk in chunks {
        apply(parser.push(chunk), &mut args);
        history.push(args.clone());
    }
    apply(parser.finish(), &mut args);
    for snapshot in history {
        for (index, seen) in snapshot.iter().enumerate() {
            assert!(
                args[index].starts_with(seen.as_str()),
                "streamed {seen:?} is not a prefix of final {:?}",
                args[index]
            );
        }
    }
    for fin in &args {
        serde_json::from_str::<Value>(fin).unwrap_or_else(|e| panic!("final {fin:?}: {e}"));
    }
}

fn char_chunks(text: &str) -> Vec<String> {
    text.chars().map(String::from).collect()
}

fn as_strs(chunks: &[String]) -> Vec<&str> {
    chunks.iter().map(String::as_str).collect()
}

/// All two-chunk splits at every UTF-8 character boundary (a byte split inside a character
/// cannot reach the parser: the detokenizer only emits whole characters).
fn all_splits(text: &str) -> Vec<(&str, &str)> {
    text.char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(text.len()))
        .map(|i| text.split_at(i))
        .collect()
}

fn pipeline(chunks: &[&str], implicit: bool, finish: FinishReason) -> ParsedOutput {
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Glm, implicit, true, true, schemas());
    let mut events = Vec::new();
    for chunk in chunks {
        events.extend(parser.push(chunk));
    }
    events.extend(parser.finish_with_reason(finish));
    collect_parsed_events(ParserFamily::Glm, events)
}

fn complete(text: &str) -> ParsedOutput {
    parse_complete_with_finish_stop_and_tools(
        ParserFamily::Glm,
        text,
        true,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas(),
    )
}

#[test]
fn detects_glm_family_and_override() {
    for ident in ["glm5_next", "glm_moe_dsa", "GLM-5.3-Flash", "glm4_moe"] {
        assert_eq!(
            ParserFamily::detect(ident, ""),
            ParserFamily::Glm,
            "{ident}"
        );
        assert_eq!(
            ParserFamily::detect("", ident),
            ParserFamily::Glm,
            "{ident}"
        );
    }
    assert_eq!(
        ParserFamily::detect("muse_glimmer", ""),
        ParserFamily::MuseGlimmer
    );
    for name in ["glm", "glm4", "glm45", "glm47", "glm5"] {
        assert_eq!(ParserFamily::from_override(name), Some(ParserFamily::Glm));
    }
    assert_eq!(ParserFamily::Glm.tool_parser_kind(), ToolParserKind::Glm);
    assert_eq!(ParserFamily::Glm.as_str(), "glm");
}

#[test]
fn template_rendered_turn_splits_reasoning_content_and_two_calls() {
    let parsed = complete(WEATHER_AND_NOTE_TEXT);
    assert_eq!(
        parsed.reasoning.as_deref(),
        Some("Ich prüfe das Wetter in Köln.")
    );
    assert_eq!(parsed.content, "Ich schaue nach.\n");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    let first: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(
        first,
        json!({"city": "Köln", "days": 3, "verbose": true,
               "details": {"hourly": true, "units": ["c", "f"]}})
    );
    assert_eq!(parsed.tool_calls[1].name, "send_note");
    let second: Value = serde_json::from_str(&parsed.tool_calls[1].arguments).unwrap();
    assert_eq!(
        second,
        json!({"text": "Zeile 1\nZeile \"2\" \\ <b>ü</b> 😀", "priority": 2})
    );
}

#[test]
fn real_token_streams_equal_the_complete_parse() {
    for (text, tokens) in [
        (WEATHER_AND_NOTE_TEXT, WEATHER_AND_NOTE_TOKENS),
        (
            TRIMMED_WEATHER_AND_NOTE_TEXT,
            TRIMMED_WEATHER_AND_NOTE_TOKENS,
        ),
        (ZERO_ARGUMENTS_TEXT, ZERO_ARGUMENTS_TOKENS),
    ] {
        assert_eq!(tokens.concat(), text);
        let whole = complete(text);
        let streamed = pipeline(tokens, true, FinishReason::Stop);
        assert_eq!(streamed.reasoning, whole.reasoning);
        assert_eq!(streamed.content, whole.content);
        assert_eq!(streamed.tool_calls.len(), whole.tool_calls.len());
        for (s, w) in streamed.tool_calls.iter().zip(&whole.tool_calls) {
            assert_eq!(s.name, w.name);
            assert_eq!(
                serde_json::from_str::<Value>(&s.arguments).unwrap(),
                serde_json::from_str::<Value>(&w.arguments).unwrap()
            );
        }
        assert!(!whole.tool_calls.is_empty());
    }
}

#[test]
fn zero_argument_fixture_has_empty_object() {
    let parsed = complete(ZERO_ARGUMENTS_TEXT);
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "get_current_date");
    assert_eq!(parsed.tool_calls[0].arguments, "{}");
    assert_eq!(parsed.content, "");
}

#[test]
fn streaming_at_every_split_matches_the_whole_parse() {
    let body = WEATHER_AND_NOTE_TEXT.split_once("</think>").unwrap().1;
    let whole = run_whole(body);
    for (a, b) in all_splits(body) {
        let split = run_tools(&[a, b], schemas(), false);
        assert_eq!(split.text, whole.text, "split at {}", a.len());
        assert_eq!(split.calls, whole.calls, "split at {}", a.len());
        assert_prefix_property(&[a, b], schemas());
    }
    let chars = char_chunks(body);
    let one_by_one = run_tools(&as_strs(&chars), schemas(), false);
    assert_eq!(one_by_one.text, whole.text);
    assert_eq!(one_by_one.calls, whole.calls);
    assert_prefix_property(&as_strs(&chars), schemas());
}

#[test]
fn full_pipeline_at_every_split_matches_the_whole_parse() {
    let whole = complete(WEATHER_AND_NOTE_TEXT);
    for (a, b) in all_splits(WEATHER_AND_NOTE_TEXT) {
        let split = pipeline(&[a, b], true, FinishReason::Stop);
        assert_eq!(split.reasoning, whole.reasoning, "split at {}", a.len());
        assert_eq!(split.content, whole.content, "split at {}", a.len());
        assert_eq!(split.tool_calls.len(), 2, "split at {}", a.len());
        for (s, w) in split.tool_calls.iter().zip(&whole.tool_calls) {
            assert_eq!(s.name, w.name);
            assert_eq!(s.arguments, w.arguments, "split at {}", a.len());
        }
    }
}

#[test]
fn name_forms_and_zero_arguments() {
    for text in [
        "<tool_call>get_current_date</tool_call>",
        "<tool_call>get_current_date\n</tool_call>",
        "<tool_call>  get_current_date  </tool_call>",
    ] {
        let run = run_whole(text);
        assert_eq!(run.calls.len(), 1, "{text:?}");
        assert_eq!(run.calls[0].name, "get_current_date");
        assert_eq!(run.calls[0].args, "{}");
        assert!(run.calls[0].completed);
        assert_eq!(run.text, "");
    }
    let glm45 = run_whole(
        "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Bonn</arg_value>\n</tool_call>",
    );
    assert_eq!(args_of(&glm45.calls[0]), json!({"city": "Bonn"}));
}

#[test]
fn text_before_between_and_after_calls() {
    let run = run_whole(
        "Vorher.<tool_call>get_current_date</tool_call>Mitte.<tool_call>get_current_date</tool_call>Nachher.",
    );
    assert_eq!(run.text, "Vorher.Mitte.Nachher.");
    assert_eq!(run.calls.len(), 2);
    assert!(run.calls.iter().all(|c| c.completed));
}

#[test]
fn string_values_keep_whitespace_and_special_characters() {
    let run = run_whole(
        "<tool_call>send_note<arg_key>text</arg_key><arg_value>  Grüße,\n\t\"Chef\" \\ ü€😀 \u{1}  </arg_value></tool_call>",
    );
    assert_eq!(
        args_of(&run.calls[0]),
        json!({"text": "  Grüße,\n\t\"Chef\" \\ ü€😀 \u{1}  "})
    );
}

#[test]
fn string_values_stream_before_they_close() {
    let mut parser = ToolCallStreamParser::with_tool_schemas(ToolParserKind::Glm, schemas());
    let mut seen = String::new();
    for chunk in [
        "<tool_call>send_note<arg_key>text</arg_key><arg_value>",
        "Hallo ",
        "Welt",
    ] {
        for ev in parser.push(chunk) {
            if let ToolDelta::ArgsDelta { delta, .. } = ev {
                seen.push_str(&delta);
            }
        }
    }
    assert_eq!(seen, "{\"text\":\"Hallo Welt");
}

/// The V1 failure: a non-string value was streamed from its raw text and the closed value
/// differed ("\n5\n" vs 5, True vs true), so the final arguments did not extend the stream.
#[test]
fn non_string_values_are_held_back_until_they_close() {
    let mut parser = ToolCallStreamParser::with_tool_schemas(ToolParserKind::Glm, schemas());
    let mut seen = String::new();
    let mut feed = |chunk: &str, parser: &mut ToolCallStreamParser| {
        for ev in parser.push(chunk) {
            if let ToolDelta::ArgsDelta { delta, .. } = ev {
                seen.push_str(&delta);
            }
        }
        seen.clone()
    };
    feed(
        "<tool_call>get_weather<arg_key>days</arg_key><arg_value>\n1",
        &mut parser,
    );
    assert_eq!(feed("2\n", &mut parser), "{");
    assert_eq!(feed("</arg_value>", &mut parser), "{");
    // The value closes only when `</tool_call>` or `<arg_key>` confirms it.
    assert_eq!(feed("<arg_key>", &mut parser), "{\"days\":12");
}

fn typed_body_case(body: &str, expected: Value) {
    let text = format!("<tool_call>delegate{body}</tool_call>");
    let chars = char_chunks(&text);
    assert_prefix_property(&as_strs(&chars), schemas());
    assert_prefix_property(&[&text], schemas());
    for (a, b) in all_splits(&text) {
        assert_prefix_property(&[a, b], schemas());
    }
    let run = run_whole(&text);
    assert!(run.calls[0].completed, "{body}");
    assert_eq!(args_of(&run.calls[0]), expected, "{body}");
}

#[test]
fn typed_arguments_stay_a_prefix_and_keep_their_type() {
    typed_body_case(
        "<arg_key>task</arg_key><arg_value>Fasse die Daten zusammen</arg_value>",
        json!({"task": "Fasse die Daten zusammen"}),
    );
    typed_body_case(
        "<arg_key>count</arg_key><arg_value>12</arg_value>",
        json!({"count": 12}),
    );
    typed_body_case(
        "<arg_key>flag</arg_key><arg_value>false</arg_value>",
        json!({"flag": false}),
    );
    typed_body_case(
        "<arg_key>items</arg_key><arg_value>[\n  1,\n  2\n]</arg_value>",
        json!({"items": [1, 2]}),
    );
    typed_body_case(
        "<arg_key>note</arg_key><arg_value>siehe oben</arg_value>",
        json!({"note": "siehe oben"}),
    );
    typed_body_case(
        "<arg_key>extra</arg_key><arg_value>frei formuliert</arg_value>",
        json!({"extra": "frei formuliert"}),
    );
    typed_body_case(
        "<arg_key>optional</arg_key><arg_value> mit Leerzeichen </arg_value>",
        json!({"optional": " mit Leerzeichen "}),
    );
    typed_body_case(
        "<arg_key>optional</arg_key><arg_value>null</arg_value>",
        json!({"optional": null}),
    );
    typed_body_case(
        "<arg_key>count</arg_key><arg_value>3</arg_value>\
         <arg_key>note</arg_key><arg_value>Text mit \"Zitat\" und \\</arg_value>\
         <arg_key>task</arg_key><arg_value>Grüße</arg_value>",
        json!({"count": 3, "note": "Text mit \"Zitat\" und \\", "task": "Grüße"}),
    );
    typed_body_case(
        "<arg_key>count</arg_key><arg_value>\n5\n</arg_value>\
         <arg_key>task</arg_key><arg_value>weiter</arg_value>",
        json!({"count": 5, "task": "weiter"}),
    );
    typed_body_case(
        "<arg_key>data</arg_key><arg_value>{\"title\":\"Notiz\",\"done\":false}</arg_value>",
        json!({"data": {"title": "Notiz", "done": false}}),
    );
}

/// Python scalar literals (`True`/`False`/`None`) normalize to JSON scalars when the schema
/// declares a matching non-string type; unparseable non-JSON literals still degrade to valid
/// JSON strings so the stream extends cleanly.
#[test]
fn non_json_literals_degrade_to_valid_string_arguments() {
    typed_body_case(
        "<arg_key>flag</arg_key><arg_value>True</arg_value>",
        json!({"flag": true}),
    );
    typed_body_case(
        "<arg_key>items</arg_key><arg_value>['a', 'b']</arg_value>",
        json!({"items": "['a', 'b']"}),
    );
}

#[test]
fn literal_close_tags_inside_a_string_value_are_content() {
    let code = "fn main() { /* </arg_value> and </tool_call> and <arg_key>x</arg_key> */ }";
    let text = format!(
        "<tool_call>send_note<arg_key>text</arg_key><arg_value>{code}</arg_value><arg_key>priority</arg_key><arg_value>1</arg_value></tool_call>"
    );
    let chars = char_chunks(&text);
    for run in [
        run_whole(&text),
        run_tools(&as_strs(&chars), schemas(), false),
    ] {
        assert_eq!(run.calls.len(), 1);
        assert_eq!(args_of(&run.calls[0]), json!({"text": code, "priority": 1}));
    }
    for (a, b) in all_splits(&text) {
        assert_prefix_property(&[a, b], schemas());
        assert_eq!(
            args_of(&run_tools(&[a, b], schemas(), false).calls[0])["text"],
            code
        );
    }
}

#[test]
fn literal_tool_call_tag_in_prose_is_content() {
    for prose in [
        "Wrap calls in <tool_call> tags.",
        "Ends with the tag <tool_call>",
        "Das Format <tool_call>funktion<arg_key>k</arg_key> ist so.",
        "A </tool_call> without opener stays text.",
        "Mehr <tool_call>\n\nText danach",
    ] {
        let chars = char_chunks(prose);
        for run in [
            run_whole(prose),
            run_tools(&as_strs(&chars), schemas(), false),
        ] {
            assert_eq!(run.text, prose, "{prose:?}");
            assert!(run.calls.is_empty(), "{prose:?}");
        }
    }
    // Without declared tools the same prose is still prose, a plausible name opens a call.
    let undeclared = run_tools(&["<tool_call>get_x</tool_call>"], None, false);
    assert_eq!(undeclared.calls.len(), 1);
}

#[test]
fn prose_marker_followed_by_a_real_call_keeps_both() {
    let text = "Schreibe <tool_call> so: <tool_call>get_current_date</tool_call>";
    let chars = char_chunks(text);
    for run in [
        run_whole(text),
        run_tools(&as_strs(&chars), schemas(), false),
    ] {
        assert_eq!(run.text, "Schreibe <tool_call> so: ");
        assert_eq!(run.calls.len(), 1);
        assert_eq!(run.calls[0].name, "get_current_date");
    }
}

#[test]
fn undeclared_tool_name_is_prose_when_tools_are_declared() {
    let run = run_whole(
        "<tool_call>rm_everything<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>",
    );
    assert!(run.calls.is_empty());
    assert!(run.text.starts_with("<tool_call>rm_everything"));
}

#[test]
fn think_text_mentioning_the_tool_tag_is_not_a_call() {
    let text = "Ich soll <tool_call>get_current_date</tool_call> schreiben.</think>Fertig.";
    let parsed = pipeline(&[text], true, FinishReason::Stop);
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(
        parsed.reasoning.as_deref(),
        Some("Ich soll <tool_call>get_current_date</tool_call> schreiben.")
    );
    assert_eq!(parsed.content, "Fertig.");
}

#[test]
fn explicit_think_block_before_the_call() {
    let text = "<think>Erst denken.</think>\n\nJetzt.<tool_call>get_current_date</tool_call>";
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Glm,
        text,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas(),
    );
    assert_eq!(parsed.reasoning.as_deref(), Some("Erst denken."));
    assert_eq!(parsed.content, "Jetzt.");
    assert_eq!(parsed.tool_calls.len(), 1);
}

#[test]
fn tools_disabled_leaves_the_text_untouched() {
    let text = "<tool_call>get_current_date</tool_call>";
    let parsed = parse_complete(ParserFamily::Glm, text, false, true, false);
    assert_eq!(parsed.content, text);
    assert!(parsed.tool_calls.is_empty());
}

#[test]
fn truncated_call_is_dropped_and_closed_calls_survive() {
    let text = "Ok.<tool_call>get_current_date</tool_call><tool_call>send_note<arg_key>text</arg_key><arg_value>halb";
    for finish in [FinishReason::Length, FinishReason::Cancelled] {
        let parsed = parse_complete_with_finish_stop_and_tools(
            ParserFamily::Glm,
            text,
            false,
            true,
            true,
            finish,
            None,
            schemas(),
        );
        assert_eq!(parsed.tool_calls.len(), 1, "{finish:?}");
        assert_eq!(parsed.tool_calls[0].name, "get_current_date");
        assert_eq!(parsed.content, "Ok.");
    }
    let streamed = run_tools(&[text], schemas(), true);
    assert_eq!(streamed.calls.len(), 2);
    assert!(streamed.calls[0].completed && !streamed.calls[1].completed);
    // A stop right inside an open call is a truncated call as well.
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Glm, false, true, true, schemas());
    parser.push(text);
    parser.finish();
    assert!(parser.had_truncated_tool_call());
}

#[test]
fn missing_arg_value_close_before_the_final_tool_call_close_is_salvaged() {
    for text in [
        "<tool_call>send_note<arg_key>text</arg_key><arg_value>offen</tool_call>",
        "<tool_call>send_note<arg_key>text</arg_key><arg_value>offen  </tool_call>\n",
    ] {
        let run = run_whole(text);
        assert_eq!(run.calls.len(), 1, "{text:?}");
        assert!(run.calls[0].completed);
        assert_eq!(
            args_of(&run.calls[0])["text"].as_str().unwrap().trim_end(),
            "offen"
        );
    }
    let number = run_whole("<tool_call>get_weather<arg_key>days</arg_key><arg_value>4</tool_call>");
    assert_eq!(args_of(&number.calls[0]), json!({"days": 4}));
}

#[test]
fn keys_without_a_value_are_dropped() {
    let run = run_whole(
        "<tool_call>send_note<arg_key>lost</arg_key><arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>dangling</tool_call>",
    );
    assert_eq!(args_of(&run.calls[0]), json!({"text": "ok"}));
    assert!(run.calls[0].completed);
}

#[test]
fn union_schema_tools_are_assembled_at_the_close() {
    let run = run_whole("<tool_call>pick<arg_key>b</arg_key><arg_value>x</arg_value></tool_call>");
    assert_eq!(run.calls.len(), 1);
    assert_eq!(args_of(&run.calls[0]), json!({"b": "x"}));
    let chars =
        char_chunks("<tool_call>pick<arg_key>a</arg_key><arg_value>7</arg_value></tool_call>");
    let streamed = run_tools(&as_strs(&chars), schemas(), false);
    assert_eq!(args_of(&streamed.calls[0]), json!({"a": 7}));
}

#[test]
fn closed_call_detection_for_the_single_tool_mask() {
    assert!(has_glm_closed_call(
        "x<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>"
    ));
    assert!(has_glm_closed_call("<tool_call>f</tool_call>"));
    assert!(!has_glm_closed_call(
        "<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value>"
    ));
    assert!(!has_glm_closed_call(
        "<tool_call>f<arg_key>k</arg_key><arg_value></tool_call>x"
    ));
    assert!(!has_glm_closed_call("kein Aufruf"));
}

#[test]
fn an_unclosed_key_does_not_swallow_the_next_argument() {
    let run = run_whole(
        "<tool_call>send_note<arg_key>lost<arg_value>1</arg_value><arg_key>text</arg_key><arg_value>ok</arg_value></tool_call>",
    );
    assert_eq!(run.calls.len(), 1);
    assert_eq!(args_of(&run.calls[0]), json!({"text": "ok"}));
    let chars = char_chunks(
        "<tool_call>send_note<arg_key>lost<arg_value>1</arg_value><arg_key>text</arg_key><arg_value>ok</arg_value></tool_call>",
    );
    let streamed = run_tools(&as_strs(&chars), schemas(), false);
    assert_eq!(args_of(&streamed.calls[0]), json!({"text": "ok"}));
}

#[test]
fn a_call_without_a_name_is_content() {
    for text in ["<tool_call>   </tool_call>", "<tool_call></tool_call>"] {
        let run = run_whole(text);
        assert!(run.calls.is_empty(), "{text:?}");
        assert_eq!(run.text, text);
    }
}

#[test]
fn decimal_and_exponent_numbers_keep_their_exact_tokens() {
    let run = run_tools(
        &[
            "<tool_call>get_weather<arg_key>days</arg_key><arg_value> 3.14 </arg_value><arg_key>details</arg_key><arg_value>{\"t\": -3.14e2, \"n\": 10000000000000000000001}</arg_value></tool_call>",
        ],
        schemas(),
        false,
    );
    assert_eq!(
        run.calls[0].args,
        "{\"days\":3.14,\"details\":{\"t\": -3.14e2, \"n\": 10000000000000000000001}}"
    );
}

#[test]
fn trim_blocks_rendering_without_the_newline_before_the_call() {
    let whole = complete(TRIMMED_WEATHER_AND_NOTE_TEXT);
    assert_eq!(whole.content, "Ich schaue nach.");
    assert_eq!(whole.tool_calls.len(), 2);
    for (a, b) in all_splits(TRIMMED_WEATHER_AND_NOTE_TEXT) {
        let split = pipeline(&[a, b], true, FinishReason::Stop);
        assert_eq!(split.content, whole.content, "split at {}", a.len());
        assert_eq!(split.tool_calls.len(), 2, "split at {}", a.len());
    }
}

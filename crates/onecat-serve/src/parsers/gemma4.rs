// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Streaming O(n) Gemma 4 tool-call parser
// (`<|tool_call>call:name{key:<|"|>val<|"|>,n:3,ok:True}<tool_call|>`).
//
// Streams `<|"|>...<|"|>` and `"..."` string parameters live as RFC 8259 JSON `ArgsDelta`s,
// preserves `normalize_and_validate_json_args` coercion on non-string schema fields, and
// buffers `strict: true` / union calls atomically before emitting `Start`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::sync::Arc;

use serde_json::Value;

use super::reasoning::partial_tag_overlap;
use super::stream_kv::{coalesce_tool_deltas, push_json_escaped_char};
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::{ToolDelta, make_tool_call_id};

#[path = "gemma4_stream.rs"]
mod stream;
use stream::{G4Step, Gemma4StreamObj};

const OPEN_TAG: &str = "<|tool_call>";
const CLOSE_TAG: &str = "<tool_call|>";
pub(super) const ESCAPE_QUOTE: &str = "<|\"|>";

enum State {
    Outside,
    /// Inside `<|tool_call>`, awaiting `call:NAME{` header or non-call prose.
    InHeader,
    /// Incrementally streaming `NAME`'s `{...}` payload as RFC 8259 JSON deltas.
    Streaming(Box<Gemma4StreamObj>),
    /// Root `{...}` completed; waiting for `<tool_call|>` terminator.
    AfterStream,
    /// Buffered path for `strict: true` / union schemas, non-`call:` prose, or pre-start fallback.
    Buffered,
}

/// Streaming parser for Gemma 4 native `<|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|>` blocks.
pub(crate) struct Gemma4ToolStreamParser {
    state: State,
    buf: String,
    next_index: usize,
    tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl Gemma4ToolStreamParser {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new() -> Self {
        Self::with_tool_schemas(None)
    }

    pub(crate) fn with_tool_schemas(tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            state: State::Outside,
            buf: String::new(),
            next_index: 0,
            tool_schemas,
        }
    }

    fn parse_call_checked(&self, payload: &str) -> Option<(String, String)> {
        let (name, args_json) = parse_gemma4_call(payload)?;
        let validated = match self.tool_schemas.as_deref() {
            Some(s) => s.normalize_and_validate_json_args(&name, &args_json).ok()?,
            None => args_json,
        };
        Some((name, validated))
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        !matches!(self.state, State::Outside | State::AfterStream)
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let state = std::mem::replace(&mut self.state, State::Outside);
            match state {
                State::Outside => {
                    if let Some(pos) = self.buf.find(OPEN_TAG) {
                        if pos > 0 {
                            out.push(ToolDelta::Text(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + OPEN_TAG.len());
                        self.state = State::InHeader;
                        continue;
                    }
                    let keep = partial_tag_overlap(&self.buf, OPEN_TAG);
                    let emit = self.buf.len() - keep;
                    if emit > 0 {
                        out.push(ToolDelta::Text(self.buf[..emit].to_string()));
                        self.buf.drain(..emit);
                    }
                    self.state = State::Outside;
                    break;
                }
                State::InHeader => {
                    if !self.step_header() {
                        break;
                    }
                    continue;
                }
                State::Streaming(mut obj) => {
                    match obj.push(
                        &mut self.buf,
                        self.tool_schemas.as_deref(),
                        &mut self.next_index,
                        &mut out,
                    ) {
                        G4Step::NeedMore => {
                            self.state = State::Streaming(obj);
                            break;
                        }
                        G4Step::Completed => {
                            self.state = State::AfterStream;
                            continue;
                        }
                        G4Step::FallbackToBuffered(raw_prefix) => {
                            self.buf.insert_str(0, &raw_prefix);
                            self.state = State::Buffered;
                            continue;
                        }
                        G4Step::Aborted => {
                            self.state = State::AfterStream;
                            continue;
                        }
                    }
                }
                State::AfterStream => {
                    if let Some(pos) = find_gemma4_close_tag(&self.buf) {
                        self.buf.drain(..pos + CLOSE_TAG.len());
                        self.state = State::Outside;
                        continue;
                    }
                    let keep = partial_tag_overlap(&self.buf, CLOSE_TAG);
                    let drop_len = self.buf.len() - keep;
                    if drop_len > 0 {
                        self.buf.drain(..drop_len);
                    }
                    self.state = State::AfterStream;
                    break;
                }
                State::Buffered => {
                    if let Some(pos) = find_gemma4_close_tag(&self.buf) {
                        let payload = self.buf[..pos].trim().to_string();
                        self.buf.drain(..pos + CLOSE_TAG.len());
                        self.state = State::Outside;
                        self.emit_buffered_payload(&payload, &mut out);
                        continue;
                    }
                    self.state = State::Buffered;
                    break;
                }
            }
        }
        coalesce_tool_deltas(out)
    }

    fn step_header(&mut self) -> bool {
        let trimmed = self.buf.trim_start();
        if trimmed.is_empty() {
            self.state = State::InHeader;
            return false;
        }
        if !trimmed.starts_with("call:") {
            if "call:".starts_with(trimmed) {
                self.state = State::InHeader;
                return false;
            }
            self.state = State::Buffered;
            return true;
        }
        let ws = self.buf.len() - trimmed.len();
        let after_call = &trimmed["call:".len()..];
        let close_pos = after_call.find(CLOSE_TAG);
        let brace_pos = after_call.find('{');
        match (brace_pos, close_pos) {
            (Some(bp), cp) if cp.is_none_or(|c| bp < c) => {
                let name = after_call[..bp].trim().to_string();
                if name.is_empty() {
                    self.state = State::Buffered;
                    return true;
                }
                let can_stream = self
                    .tool_schemas
                    .as_ref()
                    .is_none_or(|s| s.can_stream_tool(&name));
                if !can_stream {
                    self.state = State::Buffered;
                    return true;
                }
                let prefix_len = ws + "call:".len() + bp + 1;
                let raw_prefix = self.buf[..prefix_len].to_string();
                self.buf.drain(..prefix_len);
                self.state = State::Streaming(Box::new(Gemma4StreamObj::new(name, raw_prefix)));
                true
            }
            (_, Some(_)) | (Some(_), None) => {
                self.state = State::Buffered;
                true
            }
            (None, None) => {
                self.state = State::InHeader;
                false
            }
        }
    }

    fn emit_buffered_payload(&mut self, payload: &str, out: &mut Vec<ToolDelta>) {
        if let Some((name, args_json)) = self.parse_call_checked(payload) {
            let index = self.next_index;
            self.next_index += 1;
            out.push(ToolDelta::Start {
                index,
                id: make_tool_call_id(),
                name,
            });
            out.push(ToolDelta::ArgsDelta {
                index,
                delta: args_json,
            });
            out.push(ToolDelta::Complete { index });
        } else if !payload.is_empty() && !payload.starts_with("call:") {
            out.push(ToolDelta::Text(format!("{OPEN_TAG}{payload}{CLOSE_TAG}")));
        }
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        if self.buf.is_empty() {
            self.state = State::Outside;
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, State::Outside);
        match prev {
            State::Outside => vec![ToolDelta::Text(rem)],
            State::InHeader | State::Buffered => {
                let trimmed = rem.trim();
                let mut out = Vec::new();
                if let Some((name, args_json)) = self.parse_call_checked(trimmed) {
                    let index = self.next_index;
                    self.next_index += 1;
                    out.push(ToolDelta::Start {
                        index,
                        id: make_tool_call_id(),
                        name,
                    });
                    out.push(ToolDelta::ArgsDelta {
                        index,
                        delta: args_json,
                    });
                    out.push(ToolDelta::Complete { index });
                } else if !trimmed.starts_with("call:") {
                    out.push(ToolDelta::Text(format!("{OPEN_TAG}{rem}")));
                }
                out
            }
            State::Streaming(_) | State::AfterStream => Vec::new(),
        }
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, State::Outside);
        match prev {
            State::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            _ => Vec::new(),
        }
    }
}

pub(crate) fn find_gemma4_close_tag(buf: &str) -> Option<usize> {
    let bytes = buf.as_bytes();
    let close_bytes = CLOSE_TAG.as_bytes();
    let esc_bytes = ESCAPE_QUOTE.as_bytes();
    let mut i = 0usize;
    let mut mode = StrMode::None;
    let mut escape = false;

    while i < bytes.len() {
        match mode {
            StrMode::EscapeQuote => {
                if bytes[i..].starts_with(esc_bytes) {
                    mode = StrMode::None;
                    i += esc_bytes.len();
                } else {
                    i += 1;
                }
            }
            StrMode::DoubleQuote => {
                if escape {
                    escape = false;
                } else if bytes[i] == b'\\' {
                    escape = true;
                } else if bytes[i] == b'"' {
                    mode = StrMode::None;
                }
                i += 1;
            }
            StrMode::None => {
                if bytes[i..].starts_with(close_bytes) {
                    return Some(i);
                }
                if bytes[i..].starts_with(esc_bytes) {
                    mode = StrMode::EscapeQuote;
                    i += esc_bytes.len();
                } else if bytes[i] == b'"' {
                    mode = StrMode::DoubleQuote;
                    escape = false;
                    i += 1;
                } else {
                    i += 1;
                }
            }
        }
    }
    None
}

/// Parses `call:func_name{key:<|"|>val<|"|>,count:2}` into `(func_name, valid_json_args)`.
pub(crate) fn parse_gemma4_call(raw: &str) -> Option<(String, String)> {
    let body = raw.strip_prefix("call:")?.trim();
    let brace = body.find('{')?;
    let name = body[..brace].trim();
    if name.is_empty() {
        return None;
    }
    let args_src = body[brace..].trim();
    let args_json = gemma4_object_to_json(args_src)?;
    Some((name.to_string(), args_json))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StrMode {
    None,
    EscapeQuote,
    DoubleQuote,
}

/// Converts Gemma 4's compact unquoted-key + `<|"|>`-delimited-string object literal into strict JSON.
/// Returns `None` when the object is truncated or syntactically invalid (never fabricates `"{}"`).
fn gemma4_object_to_json(src: &str) -> Option<String> {
    if serde_json::from_str::<Value>(src).is_ok() {
        return Some(src.to_string());
    }
    let mut out = String::with_capacity(src.len() + 16);
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut mode = StrMode::None;
    while i < bytes.len() {
        match mode {
            StrMode::EscapeQuote => {
                if src[i..].starts_with(ESCAPE_QUOTE) {
                    out.push('"');
                    mode = StrMode::None;
                    i += ESCAPE_QUOTE.len();
                    continue;
                }
                let ch = src[i..].chars().next().unwrap_or('\0');
                push_json_escaped_char(&mut out, ch);
                i += ch.len_utf8();
                continue;
            }
            StrMode::DoubleQuote => {
                let ch = src[i..].chars().next().unwrap_or('\0');
                if ch == '\\' {
                    i += 1;
                    if let Some(esc) = src[i..].chars().next() {
                        out.push('\\');
                        out.push(esc);
                        i += esc.len_utf8();
                    } else {
                        out.push_str("\\\\");
                    }
                    continue;
                }
                if ch == '"' {
                    out.push('"');
                    mode = StrMode::None;
                    i += 1;
                    continue;
                }
                if (ch as u32) < 0x20 {
                    push_json_escaped_char(&mut out, ch);
                } else {
                    out.push(ch);
                }
                i += ch.len_utf8();
                continue;
            }
            StrMode::None => {}
        }
        if src[i..].starts_with(ESCAPE_QUOTE) {
            out.push('"');
            mode = StrMode::EscapeQuote;
            i += ESCAPE_QUOTE.len();
            continue;
        }
        let ch = src[i..].chars().next().unwrap_or('\0');
        if ch == '"' {
            out.push('"');
            mode = StrMode::DoubleQuote;
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < bytes.len() {
                let c = bytes[i] as char;
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    i += 1;
                } else {
                    break;
                }
            }
            let ident = &src[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                out.push('"');
                out.push_str(ident);
                out.push('"');
            } else {
                match ident {
                    "True" | "TRUE" => out.push_str("true"),
                    "False" | "FALSE" => out.push_str("false"),
                    "None" | "NONE" | "NULL" => out.push_str("null"),
                    _ => out.push_str(ident),
                }
            }
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    if mode == StrMode::None && serde_json::from_str::<Value>(&out).is_ok() {
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemma4_tool_parser_native_unquoted_and_escape_quotes() {
        let mut p = Gemma4ToolStreamParser::new();
        let raw = "Let me check.<|tool_call>call:get_weather{city:<|\"|>San Francisco<|\"|>,days:3,metric:true}<tool_call|>Done.";
        let mut text = String::new();
        let mut calls = Vec::new();
        for ch in raw.chars() {
            let s = ch.to_string();
            for ev in p.push(&s) {
                match ev {
                    ToolDelta::Text(t) => text.push_str(&t),
                    ToolDelta::Start { name, .. } => calls.push((name, String::new())),
                    ToolDelta::ArgsDelta { index, delta } => calls[index].1.push_str(&delta),
                    ToolDelta::Complete { .. } => {}
                }
            }
        }
        for ev in p.finish() {
            if let ToolDelta::Text(t) = ev {
                text.push_str(&t);
            }
        }
        assert_eq!(text, "Let me check.Done.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        let v: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["city"], "San Francisco");
        assert_eq!(v["days"], 3);
        assert_eq!(v["metric"], true);
    }

    #[test]
    fn test_gemma4_standard_quotes_and_control_char_escaping() {
        let (_name, args_mixed) = parse_gemma4_call(
            "call:note{url:\"https://example.com:8080/x\",label:<|\"|>a\x07\x1bb<|\"|>}",
        )
        .unwrap();
        let v: Value = serde_json::from_str(&args_mixed).unwrap();
        assert_eq!(v["url"], "https://example.com:8080/x");
        assert_eq!(v["label"], "a\u{0007}\u{001b}b");
    }

    #[test]
    fn test_gemma4_python_literals_and_strict_schema_validation() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "probe",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "include_idle": { "type": "boolean" },
                        "dry_run": { "type": "boolean" },
                        "note": { "type": "null" }
                    },
                    "required": ["include_idle", "dry_run"]
                }
            }
        })];
        let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
        let mut p = Gemma4ToolStreamParser::with_tool_schemas(schemas.clone());
        let ok_raw =
            "<|tool_call>call:probe{include_idle:True,dry_run:False,note:None}<tool_call|>";
        let mut args = String::new();
        for ev in p.push(ok_raw) {
            if let ToolDelta::ArgsDelta { delta, .. } = ev {
                args.push_str(&delta);
            }
        }
        let v: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["include_idle"], serde_json::json!(true));
        assert_eq!(v["dry_run"], serde_json::json!(false));
        assert_eq!(v["note"], Value::Null);

        // Missing required field under strict: true must NOT emit a malformed tool call.
        let mut p_strict = Gemma4ToolStreamParser::with_tool_schemas(schemas);
        let bad_evs = p_strict.push("<|tool_call>call:probe{include_idle:True}<tool_call|>");
        assert!(!bad_evs.iter().any(|e| matches!(e, ToolDelta::Start { .. })));
    }
}

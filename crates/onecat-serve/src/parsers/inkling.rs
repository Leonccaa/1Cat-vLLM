// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Streaming Inkling2 tool-call parser backed by `StreamingJsonObjectEmitter`.
//
// Wire format:
//   <|message_model|><|content_text|>...<|end_message|>          (streamed live)
//   <|message_model|>{name}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::sync::Arc;

use serde_json::Value;

use super::reasoning::{max_partial_tag_overlap, partial_tag_overlap};
use super::stream_json::{JsonPushOutcome, JsonStreamOptions, StreamingJsonObjectEmitter};
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::{ToolDelta, make_tool_call_id};

const INKLING_MSG_MODEL: &str = "<|message_model|>";
const INKLING_CONTENT_TEXT: &str = "<|content_text|>";
const INKLING_INVOKE_JSON: &str = "<|content_invoke_tool_json|>";
const INKLING_END_MESSAGE: &str = "<|end_message|>";

enum InklingState {
    Outside,
    Header,
    InText,
    /// Saw `<|content_invoke_tool_json|>`, scanning envelope head (`{"name":...,"args":{`)
    /// until the nested `args`/`arguments` JSON object opens or falls back to buffered parse.
    InCallEnvelope {
        header_name: String,
    },
    /// Streaming the inner `args`/`arguments` `{...}` object live via `StreamingJsonObjectEmitter`.
    InCallStreamJson {
        name: String,
        emitter: Box<StreamingJsonObjectEmitter>,
    },
    /// Inner JSON object completed; draining trailing `}` up to `<|end_message|>`.
    InCallDrainTail,
    /// Fallback buffered capture (strict/union schema, stringified arguments, or reordered keys).
    InCallBuffered,
}

pub(crate) struct InklingToolStreamParser {
    buf: String,
    state: InklingState,
    next_index: usize,
    allow_tool_calls: bool,
    tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl InklingToolStreamParser {
    pub(crate) fn new(
        allow_tool_calls: bool,
        tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
    ) -> Self {
        Self {
            buf: String::new(),
            state: InklingState::Outside,
            next_index: 0,
            allow_tool_calls,
            tool_schemas,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        self.allow_tool_calls
            && matches!(
                self.state,
                InklingState::InCallEnvelope { .. }
                    | InklingState::InCallStreamJson { .. }
                    | InklingState::InCallDrainTail
                    | InklingState::InCallBuffered
            )
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();

        loop {
            let progressed = match self.state {
                InklingState::Outside => self.step_outside(&mut out),
                InklingState::Header => self.step_header(&mut out),
                InklingState::InText => self.step_in_text(&mut out),
                InklingState::InCallEnvelope { .. } => self.step_in_call_envelope(&mut out),
                InklingState::InCallStreamJson { .. } => self.step_in_call_stream_json(&mut out),
                InklingState::InCallDrainTail => self.step_in_call_drain_tail(),
                InklingState::InCallBuffered => self.step_in_call_buffered(&mut out),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    fn step_outside(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let start_markers = [INKLING_MSG_MODEL, INKLING_CONTENT_TEXT, INKLING_INVOKE_JSON];
        let earliest = start_markers
            .iter()
            .filter_map(|&m| self.buf.find(m).map(|p| (p, m)))
            .min_by_key(|(p, _)| *p);

        if let Some((pos, marker)) = earliest {
            if pos > 0 {
                out.push(ToolDelta::Text(self.buf[..pos].to_string()));
            }
            if marker == INKLING_MSG_MODEL {
                self.buf.drain(..pos + INKLING_MSG_MODEL.len());
                self.state = InklingState::Header;
            } else if marker == INKLING_CONTENT_TEXT {
                self.buf.drain(..pos + INKLING_CONTENT_TEXT.len());
                self.state = InklingState::InText;
            } else {
                self.buf.drain(..pos);
                self.enter_call_from_buf();
            }
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, &start_markers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ToolDelta::Text(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_header(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(INKLING_MSG_MODEL) {
            self.buf.drain(..INKLING_MSG_MODEL.len());
            return !self.buf.is_empty();
        }
        if self.buf.starts_with(INKLING_CONTENT_TEXT) {
            self.buf.drain(..INKLING_CONTENT_TEXT.len());
            self.state = InklingState::InText;
            return !self.buf.is_empty();
        }
        if INKLING_CONTENT_TEXT.starts_with(&self.buf) || INKLING_MSG_MODEL.starts_with(&self.buf) {
            return false;
        }
        if self.buf.contains(INKLING_INVOKE_JSON) {
            self.enter_call_from_buf();
            return true;
        }
        if let Some(end_pos) = self.buf.find(INKLING_END_MESSAGE) {
            let segment = self.buf[..end_pos].to_string();
            self.buf.drain(..end_pos + INKLING_END_MESSAGE.len());
            self.state = InklingState::Outside;
            if !segment.is_empty() {
                out.push(ToolDelta::Text(segment));
            }
            return !self.buf.is_empty();
        }
        false
    }

    fn enter_call_from_buf(&mut self) {
        if !self.allow_tool_calls {
            self.state = InklingState::InCallBuffered;
            return;
        }
        if let Some(inv_idx) = self.buf.find(INKLING_INVOKE_JSON) {
            let header_name = self.buf[..inv_idx]
                .trim_start_matches(INKLING_MSG_MODEL)
                .trim()
                .to_string();
            self.state = InklingState::InCallEnvelope { header_name };
        } else {
            self.state = InklingState::InCallBuffered;
        }
    }

    fn step_in_text(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let end_markers = [INKLING_END_MESSAGE, INKLING_MSG_MODEL, INKLING_INVOKE_JSON];
        let earliest = end_markers
            .iter()
            .filter_map(|&m| self.buf.find(m).map(|p| (p, m)))
            .min_by_key(|(p, _)| *p);

        if let Some((pos, marker)) = earliest {
            if pos > 0 {
                out.push(ToolDelta::Text(self.buf[..pos].to_string()));
            }
            if marker == INKLING_END_MESSAGE {
                self.buf.drain(..pos + INKLING_END_MESSAGE.len());
                self.state = InklingState::Outside;
            } else if marker == INKLING_MSG_MODEL {
                self.buf.drain(..pos + INKLING_MSG_MODEL.len());
                self.state = InklingState::Header;
            } else {
                self.buf.drain(..pos);
                self.enter_call_from_buf();
            }
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, &end_markers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ToolDelta::Text(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_in_call_envelope(&mut self, _out: &mut Vec<ToolDelta>) -> bool {
        let header_name = match &self.state {
            InklingState::InCallEnvelope { header_name } => header_name.clone(),
            _ => return false,
        };
        let Some(inv_idx) = self.buf.find(INKLING_INVOKE_JSON) else {
            self.state = InklingState::InCallBuffered;
            return true;
        };
        let body_start = inv_idx + INKLING_INVOKE_JSON.len();
        let body = &self.buf[body_start..];
        let trimmed = body.trim_start();
        if trimmed.is_empty() {
            return false;
        }
        if !trimmed.starts_with('{') {
            self.state = InklingState::InCallBuffered;
            return true;
        }
        let json_offset = body_start + (body.len() - trimmed.len());
        let json_slice = &self.buf[json_offset..];
        let args_rel = find_envelope_args_start(json_slice, "args")
            .or_else(|| find_envelope_args_start(json_slice, "arguments"));
        let Some(args_rel) = args_rel else {
            // If `<|end_message|>` already arrived (e.g. args-less `{"name":"foo"}`), handle buffered.
            if super::hermes::find_json_close_tag(&self.buf, json_offset, INKLING_END_MESSAGE)
                .is_some()
            {
                self.state = InklingState::InCallBuffered;
                return true;
            }
            return false;
        };
        let Some(&first) = json_slice.as_bytes().get(args_rel) else {
            return false;
        };
        let resolved_name = extract_envelope_string_field(json_slice, "name")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| (!header_name.is_empty()).then_some(header_name));
        let Some(name) = resolved_name else {
            self.state = InklingState::InCallBuffered;
            return true;
        };
        if first != b'{' {
            self.state = InklingState::InCallBuffered;
            return true;
        }
        let buffered_only = self
            .tool_schemas
            .as_ref()
            .is_some_and(|s| !s.can_stream_tool(&name));
        let emitter = StreamingJsonObjectEmitter::new(
            name.clone(),
            make_tool_call_id(),
            JsonStreamOptions {
                allow_trailing_comma: false,
                allow_auto_close_root: false,
                buffered_only,
            },
        );
        self.buf.drain(..json_offset + args_rel);
        self.state = InklingState::InCallStreamJson {
            name,
            emitter: Box::new(emitter),
        };
        true
    }

    fn step_in_call_stream_json(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let (name, mut emitter) = match std::mem::replace(&mut self.state, InklingState::Outside) {
            InklingState::InCallStreamJson { name, emitter } => (name, emitter),
            other => {
                self.state = other;
                return false;
            }
        };
        match emitter.push(&self.buf, &mut self.next_index, out) {
            JsonPushOutcome::NeedMore => {
                self.buf.clear();
                self.state = InklingState::InCallStreamJson { name, emitter };
                false
            }
            JsonPushOutcome::Completed { consumed } => {
                self.buf.drain(..consumed);
                self.state = InklingState::InCallDrainTail;
                !self.buf.is_empty()
            }
            JsonPushOutcome::BufferedComplete { consumed, raw } => {
                self.buf.drain(..consumed);
                let validated = match self.tool_schemas.as_deref() {
                    Some(s) => s.normalize_and_validate_json_args(&name, &raw).ok(),
                    None => Some(raw),
                };
                if let Some(args) = validated {
                    let idx = self.next_index;
                    self.next_index += 1;
                    out.push(ToolDelta::Start {
                        index: idx,
                        id: make_tool_call_id(),
                        name,
                    });
                    out.push(ToolDelta::ArgsDelta {
                        index: idx,
                        delta: args,
                    });
                    out.push(ToolDelta::Complete { index: idx });
                }
                self.state = InklingState::InCallDrainTail;
                !self.buf.is_empty()
            }
            JsonPushOutcome::InvalidBeforeStart { consumed, .. }
            | JsonPushOutcome::InvalidAfterStart { consumed } => {
                self.buf.drain(..consumed);
                self.state = InklingState::InCallDrainTail;
                !self.buf.is_empty()
            }
        }
    }

    fn step_in_call_drain_tail(&mut self) -> bool {
        if let Some(end_pos) = self.buf.find(INKLING_END_MESSAGE) {
            self.buf.drain(..end_pos + INKLING_END_MESSAGE.len());
            self.state = InklingState::Outside;
            return !self.buf.is_empty();
        }
        let keep = partial_tag_overlap(&self.buf, INKLING_END_MESSAGE);
        let drop_len = self.buf.len() - keep;
        if drop_len > 0 {
            self.buf.drain(..drop_len);
        }
        false
    }

    fn step_in_call_buffered(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let end_pos = if let Some(inv_idx) = self.buf.find(INKLING_INVOKE_JSON) {
            let after_inv = inv_idx + INKLING_INVOKE_JSON.len();
            let trimmed = self.buf[after_inv..].trim_start();
            let json_start = self.buf.len() - trimmed.len();
            if trimmed.starts_with('{') {
                super::hermes::find_json_close_tag(&self.buf, json_start, INKLING_END_MESSAGE)
            } else {
                self.buf.find(INKLING_END_MESSAGE)
            }
        } else {
            self.buf.find(INKLING_END_MESSAGE)
        };
        let Some(end_pos) = end_pos else {
            return false;
        };
        let segment = self.buf[..end_pos].to_string();
        self.buf.drain(..end_pos + INKLING_END_MESSAGE.len());
        self.state = InklingState::Outside;
        self.emit_call_segment(&segment, true, out);
        !self.buf.is_empty()
    }

    fn emit_call_segment(&mut self, segment: &str, saw_end_marker: bool, out: &mut Vec<ToolDelta>) {
        if !self.allow_tool_calls {
            if !segment.is_empty() {
                out.push(ToolDelta::Text(segment.to_string()));
            }
            return;
        }
        if let Some(inv_idx) = segment.find(INKLING_INVOKE_JSON) {
            let body = segment[inv_idx + INKLING_INVOKE_JSON.len()..].trim();
            let header_name = segment[..inv_idx]
                .trim_start_matches(INKLING_MSG_MODEL)
                .trim();
            if let Ok(val) = serde_json::from_str::<Value>(body) {
                let name = val
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(header_name)
                    .trim()
                    .to_string();
                let args_val = val
                    .get("args")
                    .or_else(|| val.get("arguments"))
                    .cloned()
                    .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                let args_opt = match args_val {
                    Value::String(s) => {
                        let t = s.trim();
                        if t.is_empty() {
                            Some("{}".to_string())
                        } else {
                            serde_json::from_str::<Value>(t).ok().map(|_| t.to_string())
                        }
                    }
                    other => serde_json::to_string(&other).ok(),
                };
                if !name.is_empty()
                    && let Some(raw_args) = args_opt
                {
                    let validated = match self.tool_schemas.as_deref() {
                        Some(s) => s.normalize_and_validate_json_args(&name, &raw_args).ok(),
                        None => Some(raw_args),
                    };
                    if let Some(args_str) = validated {
                        let idx = self.next_index;
                        self.next_index += 1;
                        out.push(ToolDelta::Start {
                            index: idx,
                            id: make_tool_call_id(),
                            name,
                        });
                        out.push(ToolDelta::ArgsDelta {
                            index: idx,
                            delta: args_str,
                        });
                        out.push(ToolDelta::Complete { index: idx });
                    }
                    return;
                }
            }
            if !saw_end_marker || body.starts_with('{') {
                return;
            }
        }
        if !segment.is_empty() {
            out.push(ToolDelta::Text(segment.to_string()));
        }
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, InklingState::Outside);
        match prev {
            InklingState::InCallEnvelope { .. } | InklingState::InCallBuffered => {
                if rem.is_empty() {
                    return Vec::new();
                }
                let mut out = Vec::new();
                self.emit_call_segment(&rem, false, &mut out);
                out
            }
            InklingState::InCallStreamJson { .. } | InklingState::InCallDrainTail => Vec::new(),
            InklingState::Outside | InklingState::Header | InklingState::InText => {
                flush_remaining_text(rem)
            }
        }
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, InklingState::Outside);
        if rem.is_empty() || !matches!(prev, InklingState::Outside | InklingState::InText) {
            return Vec::new();
        }
        flush_remaining_text(rem)
    }
}

fn flush_remaining_text(rem: String) -> Vec<ToolDelta> {
    if rem.is_empty() {
        return Vec::new();
    }
    // Only strip an incomplete multi-char `<|...` control marker on EOF; never strip a literal `<`.
    let overlap = partial_tag_overlap(&rem, INKLING_END_MESSAGE);
    let cut = if overlap >= 2 {
        rem.len() - overlap
    } else {
        rem.len()
    };
    let cleaned = rem[..cut]
        .trim_start_matches(INKLING_MSG_MODEL)
        .trim_start_matches(INKLING_CONTENT_TEXT);
    if cleaned.is_empty() {
        Vec::new()
    } else {
        vec![ToolDelta::Text(cleaned.to_string())]
    }
}

fn find_envelope_args_start(src: &str, key: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
            }
            b'"' => {
                let (decoded, next_i) = parse_json_str_at(src, i)?;
                i = next_i;
                if depth == 1 && decoded == key {
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b':' {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        return (i < bytes.len()).then_some(i);
                    }
                }
            }
            _ => i += 1,
        }
    }
    None
}

fn extract_envelope_string_field(src: &str, key: &str) -> Option<String> {
    let start = find_envelope_args_start(src, key)?;
    if src.as_bytes().get(start) != Some(&b'"') {
        return None;
    }
    let (val, _) = parse_json_str_at(src, start)?;
    Some(val)
}

fn parse_json_str_at(src: &str, quote_pos: usize) -> Option<(String, usize)> {
    let bytes = src.as_bytes();
    if bytes.get(quote_pos) != Some(&b'"') {
        return None;
    }
    let mut i = quote_pos + 1;
    let mut escape = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escape {
            escape = false;
        } else if b == b'\\' {
            escape = true;
        } else if b == b'"' {
            let decoded = serde_json::from_str::<String>(&src[quote_pos..=i]).ok()?;
            return Some((decoded, i + 1));
        }
        i += 1;
    }
    None
}

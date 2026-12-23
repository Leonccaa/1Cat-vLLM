// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Streaming Mistral tool-call parser supporting Tekken v15
// (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`) and legacy (`[TOOL_CALLS][{"name":...}]`).

use std::sync::Arc;

use serde_json::Value;

use super::reasoning::partial_tag_overlap;
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::{ToolDelta, make_tool_call_id};

#[path = "mistral_args_recovery.rs"]
mod args_recovery;
#[path = "mistral_head_recovery.rs"]
mod head_recovery;
use head_recovery::*;

pub(super) const TOOL_CALLS_TAG: &str = "[TOOL_CALLS]";
pub(super) const CALL_ID_TAG: &str = "[CALL_ID]";
pub(super) const ARGS_TAG: &str = "[ARGS]";

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Outside,
    /// A literal `[TOOL_CALLS]` was found; `buf` starts with the marker and holds
    /// everything since it until we can tell whether this is a real frame or prose.
    MarkerPending,
    Detecting,
    InName,
    InCallId {
        name: String,
    },
    InArgs {
        name: String,
        call_id: Option<String>,
    },
    InJsonArray,
    InJsonObj,
}

/// Streaming parser for Mistral Tekken `v15` (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`)
/// and legacy JSON-array (`[TOOL_CALLS][{"name":...,"arguments":...}]`) tool calls.
enum PendingDecision {
    Wait,
    Frame,
    RepeatMarker,
    Prose,
}

pub(crate) struct MistralToolStreamParser {
    state: State,
    buf: String,
    next_index: usize,
    saw_frame: bool,
    schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl MistralToolStreamParser {
    pub(crate) fn new(schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            state: State::Outside,
            buf: String::new(),
            next_index: 0,
            saw_frame: false,
            schemas,
        }
    }

    pub(crate) fn lost_all_calls(&self) -> bool {
        self.saw_frame && self.next_index == 0
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        self.state != State::Outside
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
                    if let Some(pos) = self.buf.find(TOOL_CALLS_TAG) {
                        if pos > 0 {
                            out.push(ToolDelta::Text(self.buf[..pos].to_string()));
                            self.buf.drain(..pos);
                        }
                        self.state = State::MarkerPending;
                        continue;
                    } else {
                        let keep = partial_tag_overlap(&self.buf, TOOL_CALLS_TAG);
                        let emit = self.buf.len() - keep;
                        if emit > 0 {
                            out.push(ToolDelta::Text(self.buf[..emit].to_string()));
                            self.buf.drain(..emit);
                        }
                        self.state = State::Outside;
                        break;
                    }
                }
                State::MarkerPending => match self.inspect_pending() {
                    PendingDecision::Wait => {
                        self.state = State::MarkerPending;
                        break;
                    }
                    PendingDecision::RepeatMarker => {
                        let tail = &self.buf[TOOL_CALLS_TAG.len()..];
                        let ws = tail.len() - tail.trim_start().len();
                        self.buf.drain(..TOOL_CALLS_TAG.len() + ws);
                        self.state = State::MarkerPending;
                        continue;
                    }
                    PendingDecision::Frame => {
                        self.saw_frame = true;
                        self.buf.drain(..TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                        continue;
                    }
                    PendingDecision::Prose => {
                        // A marker mentioned in prose is ordinary content, not a frame start.
                        out.push(ToolDelta::Text(TOOL_CALLS_TAG.to_string()));
                        self.buf.drain(..TOOL_CALLS_TAG.len());
                        self.state = State::Outside;
                        continue;
                    }
                },
                State::Detecting => {
                    self.trim_buf_leading_ws();
                    if self.buf.is_empty() {
                        self.state = State::Detecting;
                        break;
                    }
                    if self.buf.starts_with(TOOL_CALLS_TAG) {
                        self.buf.drain(..TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                    } else if TOOL_CALLS_TAG.starts_with(&self.buf) {
                        self.state = State::Detecting;
                        break;
                    } else if self.buf.starts_with('[') {
                        self.state = State::InJsonArray;
                    } else if self.buf.starts_with('{') {
                        self.state = State::InJsonObj;
                    } else {
                        self.state = State::InName;
                    }
                }
                State::InName => {
                    let earliest = [CALL_ID_TAG, ARGS_TAG, TOOL_CALLS_TAG]
                        .into_iter()
                        .filter_map(|tag| self.buf.find(tag).map(|pos| (pos, tag)))
                        .min_by_key(|&(pos, _)| pos);
                    let inline = inline_frame_delimiter_byte(&self.buf)
                        .filter(|&(pos, _)| earliest.is_none_or(|(tag_pos, _)| pos < tag_pos));
                    if let Some((pos, _)) = inline {
                        let raw_head = self.buf[..pos].trim().to_string();
                        let (name, call_id) = self.resolve_frame_head(&raw_head);
                        self.state = State::InArgs { name, call_id };
                        continue;
                    }
                    match earliest {
                        Some((pos, CALL_ID_TAG)) => {
                            let raw_head = self.buf[..pos].trim().to_string();
                            let (name, _) = self.resolve_frame_head(&raw_head);
                            self.buf.drain(..pos + CALL_ID_TAG.len());
                            self.state = State::InCallId { name };
                        }
                        Some((pos, ARGS_TAG)) => {
                            let raw_head = self.buf[..pos].trim().to_string();
                            let (name, call_id) = self.resolve_frame_head(&raw_head);
                            self.buf.drain(..pos + ARGS_TAG.len());
                            self.state = State::InArgs { name, call_id };
                        }
                        Some((pos, TOOL_CALLS_TAG)) => {
                            self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                            self.state = State::Detecting;
                        }
                        _ => {
                            self.state = State::InName;
                            break;
                        }
                    }
                }
                State::InCallId { name } => {
                    let earliest = [ARGS_TAG, TOOL_CALLS_TAG]
                        .into_iter()
                        .filter_map(|tag| self.buf.find(tag).map(|pos| (pos, tag)))
                        .min_by_key(|&(pos, _)| pos);
                    let inline = inline_frame_delimiter_byte(&self.buf)
                        .filter(|&(pos, _)| earliest.is_none_or(|(tag_pos, _)| pos < tag_pos));
                    if let Some((pos, _)) = inline {
                        let raw_id = self.buf[..pos].trim().to_string();
                        let call_id = (!raw_id.is_empty()).then_some(raw_id);
                        self.state = State::InArgs { name, call_id };
                        continue;
                    }
                    match earliest {
                        Some((pos, ARGS_TAG)) => {
                            let raw_id = self.buf[..pos].trim().to_string();
                            let call_id = (!raw_id.is_empty()).then_some(raw_id);
                            self.buf.drain(..pos + ARGS_TAG.len());
                            self.state = State::InArgs { name, call_id };
                        }
                        Some((pos, TOOL_CALLS_TAG)) => {
                            self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                            self.state = State::Detecting;
                        }
                        _ => {
                            self.state = State::InCallId { name };
                            break;
                        }
                    }
                }
                State::InArgs { name, call_id } => {
                    self.trim_buf_leading_ws();
                    if self.buf.is_empty() {
                        self.state = State::InArgs { name, call_id };
                        break;
                    }
                    if call_id.is_none()
                        && let Some((id, args)) = mislabeled_call_id(&self.buf)
                    {
                        let id = id.to_owned();
                        self.buf.drain(..self.buf.len() - args.len());
                        self.state = State::InArgs {
                            name,
                            call_id: Some(id),
                        };
                        continue;
                    }
                    if self.buf.starts_with(TOOL_CALLS_TAG) {
                        // A missing payload is not an explicit empty object.
                        self.buf.drain(..TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                    } else if TOOL_CALLS_TAG.starts_with(&self.buf) {
                        self.state = State::InArgs { name, call_id };
                        break;
                    } else if self.buf.starts_with('{') {
                        if let Some(end_idx) = find_balanced_json_end(&self.buf, b'{', b'}') {
                            let raw_args = self.buf[..end_idx].to_string();
                            self.buf.drain(..end_idx);
                            self.state = State::Outside;
                            let args = if serde_json::from_str::<Value>(&raw_args).is_ok() {
                                Some(raw_args)
                            } else {
                                self.salvage_args(&name, &raw_args)
                            };
                            if let Some(args) = args {
                                self.emit_call(name, call_id, args, &mut out);
                            }
                        } else {
                            self.state = State::InArgs { name, call_id };
                            break;
                        }
                    } else if self.buf.starts_with('(') {
                        if let Some(end_idx) = find_balanced_json_end(&self.buf, b'(', b')') {
                            let raw = self.buf[1..end_idx - 1].trim().to_string();
                            self.buf.drain(..end_idx);
                            self.state = State::Outside;
                            if let Ok(Value::Object(_)) = serde_json::from_str::<Value>(&raw) {
                                self.emit_call(name, call_id, raw, &mut out);
                            } else if let Some(args) = self.salvage_args(&name, &raw) {
                                self.emit_call(name, call_id, args, &mut out);
                            }
                        } else {
                            self.state = State::InArgs { name, call_id };
                            break;
                        }
                    } else if let Some(pos) = self.buf.find(TOOL_CALLS_TAG) {
                        let payload = self.buf[..pos].to_string();
                        self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                        if let Some(args) = self.salvage_args(&name, &payload) {
                            self.emit_call(name, call_id, args, &mut out);
                        }
                    } else {
                        self.state = State::InArgs { name, call_id };
                        break;
                    }
                }
                State::InJsonArray => {
                    if let Some(end_idx) = find_balanced_json_end(&self.buf, b'[', b']') {
                        let raw = self.buf[..end_idx].to_string();
                        self.buf.drain(..end_idx);
                        self.state = State::Outside;
                        self.emit_legacy_json_array(&raw, &mut out);
                    } else {
                        self.state = State::InJsonArray;
                        break;
                    }
                }
                State::InJsonObj => {
                    if let Some(end_idx) = find_balanced_json_end(&self.buf, b'{', b'}') {
                        let raw = self.buf[..end_idx].to_string();
                        self.buf.drain(..end_idx);
                        self.state = State::Outside;
                        self.emit_legacy_json_object(&raw, &mut out);
                    } else {
                        self.state = State::InJsonObj;
                        break;
                    }
                }
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, State::Outside);
        let mut out = Vec::new();
        match prev {
            State::Outside => {
                if !rem.is_empty() {
                    out.push(ToolDelta::Text(rem));
                }
            }
            State::MarkerPending => {
                if rem[TOOL_CALLS_TAG.len()..].trim_start().starts_with('[') {
                    let raw = rem[TOOL_CALLS_TAG.len()..].trim().to_string();
                    self.saw_frame = true;
                    self.emit_legacy_json_array(&raw, &mut out);
                } else if rem[TOOL_CALLS_TAG.len()..].trim_start().starts_with('{') {
                    let raw = rem[TOOL_CALLS_TAG.len()..].trim().to_string();
                    self.saw_frame = true;
                    self.emit_legacy_json_object(&raw, &mut out);
                } else {
                    let is_frame = {
                        let tail = rem[TOOL_CALLS_TAG.len()..].trim();
                        !tail.is_empty()
                            && (self.is_frame_name(tail) || self.is_malformed_frame_head(tail))
                    };
                    if is_frame {
                        self.saw_frame = true;
                    } else if !rem.is_empty() {
                        out.push(ToolDelta::Text(rem));
                    }
                }
            }
            // Complete objects have already been emitted by push().
            State::InArgs { name, call_id } => {
                if let Some(args) = self.salvage_args(&name, rem.trim()) {
                    self.emit_call(name, call_id, args, &mut out);
                }
            }
            State::InJsonArray => {
                self.emit_legacy_json_array(rem.trim(), &mut out);
            }
            State::InJsonObj => {
                self.emit_legacy_json_object(rem.trim(), &mut out);
            }
            State::Detecting | State::InName | State::InCallId { .. } => {}
        }
        out
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, State::Outside);
        match prev {
            State::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            State::MarkerPending => {
                let is_frame = {
                    let tail = rem[TOOL_CALLS_TAG.len()..].trim();
                    tail.starts_with('[')
                        || tail.starts_with('{')
                        || (!tail.is_empty()
                            && (self.is_frame_name(tail) || self.is_malformed_frame_head(tail)))
                };
                if is_frame || rem.is_empty() {
                    Vec::new()
                } else {
                    vec![ToolDelta::Text(rem)]
                }
            }
            _ => Vec::new(),
        }
    }

    fn inspect_pending(&self) -> PendingDecision {
        debug_assert!(self.buf.starts_with(TOOL_CALLS_TAG));
        let trimmed = self.buf[TOOL_CALLS_TAG.len()..].trim_start();
        if trimmed.is_empty() {
            return PendingDecision::Wait;
        }
        if TOOL_CALLS_TAG.starts_with(trimmed) {
            return PendingDecision::Wait;
        }
        if trimmed.starts_with(TOOL_CALLS_TAG) {
            return PendingDecision::RepeatMarker;
        }
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            return PendingDecision::Frame;
        }
        if self.malformed_marker_starts_with_quote(trimmed) {
            return PendingDecision::Frame;
        }
        let earliest = [CALL_ID_TAG, ARGS_TAG, TOOL_CALLS_TAG]
            .into_iter()
            .filter_map(|tag| trimmed.find(tag).map(|pos| (pos, tag)))
            .min_by_key(|&(pos, _)| pos);
        if let Some((delim_pos, delim)) = inline_frame_delimiter_byte(trimmed)
            && earliest.is_none_or(|(tag_pos, _)| delim_pos < tag_pos)
        {
            let head = trimmed[..delim_pos].trim();
            if !self.is_frame_name(head) && !self.is_malformed_frame_head_before_tag(head) {
                return PendingDecision::Prose;
            }
            if delim == '(' {
                let inner = trimmed[delim_pos + 1..].trim_start();
                if inner.is_empty() {
                    return PendingDecision::Wait;
                }
                if !inner.starts_with('{') {
                    return PendingDecision::Prose;
                }
            }
            return PendingDecision::Frame;
        }
        match earliest {
            Some((pos, _)) => {
                let head = trimmed[..pos].trim();
                if self.is_frame_name(head) || self.is_malformed_frame_head_before_tag(head) {
                    PendingDecision::Frame
                } else {
                    PendingDecision::Prose
                }
            }
            None => {
                if Self::candidate_may_be_frame_name(trimmed)
                    || self.is_malformed_frame_head_pending(trimmed)
                {
                    PendingDecision::Wait
                } else {
                    PendingDecision::Prose
                }
            }
        }
    }

    fn salvage_args(&self, name: &str, payload: &str) -> Option<String> {
        if payload.contains(ARGS_TAG)
            || payload.contains(CALL_ID_TAG)
            || payload.contains(TOOL_CALLS_TAG)
        {
            return None;
        }
        args_recovery::recover_args(name, payload, self.schemas.as_deref())
    }

    fn is_frame_name(&self, name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() {
            return false;
        }
        if let Some(schemas) = &self.schemas {
            return schemas.contains_tool(name);
        }
        name.len() <= 128
            && !name
                .chars()
                .any(|c| c.is_whitespace() || c == '`' || c.is_control())
    }

    /// A declared tool name followed immediately by a quote is a garbled frame start
    /// (e.g. a schema echo like `read":["path"] ...`), not prose.
    fn malformed_marker_starts_with_quote(&self, trimmed: &str) -> bool {
        let Some(schemas) = &self.schemas else {
            return false;
        };
        Self::declared_tool_prefix(schemas, trimmed).is_some_and(|(_, tail)| tail.starts_with('"'))
    }

    fn is_malformed_frame_head(&self, head: &str) -> bool {
        let Some(schemas) = &self.schemas else {
            return false;
        };
        Self::declared_tool_prefix(schemas, head)
            .is_some_and(|(_, tail)| !tail.is_empty() && is_malformed_frame_tail(tail))
    }

    /// Before `[ARGS]`/`[CALL_ID]` arrives (or while streaming a head), allow a
    /// whitespace-separated single garbled token after a declared tool name
    /// (e.g. `read εποχcall_placeholder[ARGS]{...}`) as a pending frame head.
    fn is_malformed_frame_head_pending(&self, head: &str) -> bool {
        let Some(schemas) = &self.schemas else {
            return false;
        };
        Self::declared_tool_prefix(schemas, head)
            .is_some_and(|(_, tail)| !tail.is_empty() && is_malformed_frame_tail_before_tag(tail))
    }

    fn is_malformed_frame_head_before_tag(&self, head: &str) -> bool {
        self.is_malformed_frame_head_pending(head)
    }

    /// Some Tekken outputs garble the name/call-id boundary before `[ARGS]`
    /// (e.g. `[TOOL_CALLS]bash<garbage>call_<id>[ARGS]{...}`). Recover the declared
    /// tool name and trailing call id instead of leaking the frame as prose.
    fn resolve_frame_head(&self, head: &str) -> (String, Option<String>) {
        let head = head.trim();
        if self.is_frame_name(head) {
            return (head.to_string(), None);
        }
        if let Some(schemas) = &self.schemas
            && let Some((name, tail)) = Self::declared_tool_prefix(schemas, head)
            && !tail.is_empty()
            && is_malformed_frame_tail_before_tag(tail)
        {
            return (
                name.to_string(),
                malformed_tail_call_id(tail).map(ToOwned::to_owned),
            );
        }
        (head.to_string(), None)
    }

    fn declared_tool_prefix<'a>(
        schemas: &ToolParamSchemaIndex,
        text: &'a str,
    ) -> Option<(&'a str, &'a str)> {
        let max = text
            .char_indices()
            .nth(128)
            .map_or(text.len(), |(idx, _)| idx);
        let mut end = max;
        loop {
            let candidate = &text[..end];
            if !candidate.is_empty() && schemas.contains_tool(candidate) {
                return Some((candidate, &text[end..]));
            }
            if end == 0 {
                return None;
            }
            end = text[..end]
                .char_indices()
                .next_back()
                .map_or(0, |(idx, _)| idx);
        }
    }

    fn candidate_may_be_frame_name(trimmed: &str) -> bool {
        let candidate = trimmed.trim_end();
        if candidate.is_empty() {
            return true;
        }
        if candidate.chars().any(|c| c == '`' || c.is_control()) {
            return false;
        }
        if let Some(ws) = candidate.find(char::is_whitespace) {
            let name = candidate[..ws].trim_end();
            let suffix = candidate[ws..].trim_start();
            return !name.is_empty()
                && !name.chars().any(char::is_whitespace)
                && is_tag_prefix(suffix);
        }
        true
    }

    fn trim_buf_leading_ws(&mut self) {
        let ws = self.buf.len() - self.buf.trim_start().len();
        if ws > 0 {
            self.buf.drain(..ws);
        }
    }

    fn emit_call(
        &mut self,
        name: String,
        call_id: Option<String>,
        args_json: String,
        out: &mut Vec<ToolDelta>,
    ) {
        if name.is_empty() {
            return;
        }
        let index = self.next_index;
        self.next_index += 1;
        let id = call_id
            .filter(|s| acceptable_call_id(s))
            .unwrap_or_else(make_tool_call_id);
        out.push(ToolDelta::Start { index, id, name });
        out.push(ToolDelta::ArgsDelta {
            index,
            delta: args_json,
        });
        out.push(ToolDelta::Complete { index });
    }

    fn emit_legacy_json_array(&mut self, raw: &str, out: &mut Vec<ToolDelta>) {
        let Ok(Value::Array(items)) = serde_json::from_str::<Value>(raw) else {
            return;
        };
        for item in &items {
            if let Some((name, call_id, args)) = parse_legacy_call_item(item) {
                self.emit_call(name, call_id, args, out);
            }
        }
    }

    fn emit_legacy_json_object(&mut self, raw: &str, out: &mut Vec<ToolDelta>) {
        let Ok(val) = serde_json::from_str::<Value>(raw) else {
            return;
        };
        if let Some((name, call_id, args)) = parse_legacy_call_item(&val) {
            self.emit_call(name, call_id, args, out);
        }
    }
}

/// Scans a JSON object (`{`/`}`) or array (`[`/`]`) respecting JSON string escapes, returning
/// the exclusive byte offset immediately after the matching closing delimiter.
pub(crate) fn find_balanced_json_end(s: &str, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(open) {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        if b == b'"' {
            in_string = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

/// Returns `true` when `active` contains at least one complete Mistral tool call (either
/// Tekken v15 `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}` or legacy `[TOOL_CALLS][...]`).
pub(crate) fn has_mistral_closed_call(active: &str) -> bool {
    let Some(pos) = active.find(TOOL_CALLS_TAG) else {
        return false;
    };
    let rest = &active[pos + TOOL_CALLS_TAG.len()..];
    let trimmed = rest.trim_start();
    if trimmed.starts_with('[') && !trimmed.starts_with(TOOL_CALLS_TAG) {
        return find_balanced_json_end(trimmed, b'[', b']').is_some();
    }
    if trimmed.starts_with('{') {
        return find_balanced_json_end(trimmed, b'{', b'}').is_some();
    }
    let Some(args_pos) = rest.find(ARGS_TAG) else {
        let Some((delim_pos, delim)) = inline_frame_delimiter_byte(rest) else {
            return false;
        };
        let head = rest[..delim_pos].trim();
        if head.is_empty() || head.chars().any(char::is_whitespace) {
            return false;
        }
        let tail = &rest[delim_pos..];
        return if delim == '{' {
            find_balanced_json_end(tail, b'{', b'}').is_some()
        } else {
            let inner = tail[1..].trim_start();
            inner.starts_with('{')
                && find_balanced_json_end(tail, b'(', b')').is_some()
                && find_balanced_json_end(inner, b'{', b'}').is_some()
        };
    };
    let args_rest = rest[args_pos + ARGS_TAG.len()..].trim_start();
    let args_rest = if rest[..args_pos].contains(CALL_ID_TAG) {
        args_rest
    } else {
        mislabeled_call_id(args_rest).map_or(args_rest, |(_, args)| args)
    };
    if args_rest.starts_with('{') {
        return find_balanced_json_end(args_rest, b'{', b'}').is_some();
    }
    false
}

#[cfg(test)]
#[path = "mistral_tools_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "mistral_tools_parity_tests.rs"]
mod parity_tests;

#[cfg(test)]
#[path = "mistral_malformed_args_tests.rs"]
mod malformed_args_tests;

// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Streaming Mistral tool-call parser supporting Tekken v15
// (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`) and legacy (`[TOOL_CALLS][{"name":...}]`).

use std::sync::Arc;

use serde_json::Value;

use super::reasoning::partial_tag_overlap;
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::{ToolDelta, make_tool_call_id};

const TOOL_CALLS_TAG: &str = "[TOOL_CALLS]";
const CALL_ID_TAG: &str = "[CALL_ID]";
const ARGS_TAG: &str = "[ARGS]";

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
                    match earliest {
                        Some((pos, CALL_ID_TAG)) => {
                            let name = self.buf[..pos].trim().to_string();
                            self.buf.drain(..pos + CALL_ID_TAG.len());
                            self.state = State::InCallId { name };
                        }
                        Some((pos, ARGS_TAG)) => {
                            let name = self.buf[..pos].trim().to_string();
                            self.buf.drain(..pos + ARGS_TAG.len());
                            self.state = State::InArgs {
                                name,
                                call_id: None,
                            };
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
                            if serde_json::from_str::<Value>(&raw_args).is_ok() {
                                self.emit_call(name, call_id, raw_args, &mut out);
                            }
                        } else {
                            self.state = State::InArgs { name, call_id };
                            break;
                        }
                    } else if let Some(pos) = self.buf.find(TOOL_CALLS_TAG) {
                        self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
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
                        !tail.is_empty() && self.is_frame_name(tail)
                    };
                    if is_frame {
                        self.saw_frame = true;
                    } else if !rem.is_empty() {
                        out.push(ToolDelta::Text(rem));
                    }
                }
            }
            // Complete objects have already been emitted by push().
            State::InArgs { .. } => {}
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
                        || (!tail.is_empty() && self.is_frame_name(tail))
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
        let earliest = [CALL_ID_TAG, ARGS_TAG, TOOL_CALLS_TAG]
            .into_iter()
            .filter_map(|tag| trimmed.find(tag).map(|pos| (pos, tag)))
            .min_by_key(|&(pos, _)| pos);
        match earliest {
            Some((pos, _)) => {
                let name = trimmed[..pos].trim();
                if self.is_frame_name(name) {
                    PendingDecision::Frame
                } else {
                    PendingDecision::Prose
                }
            }
            None => {
                if Self::candidate_may_be_frame_name(trimmed) {
                    PendingDecision::Wait
                } else {
                    PendingDecision::Prose
                }
            }
        }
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
            .filter(|s| !s.is_empty())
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

fn is_tag_prefix(s: &str) -> bool {
    s.is_empty()
        || CALL_ID_TAG.starts_with(s)
        || ARGS_TAG.starts_with(s)
        || TOOL_CALLS_TAG.starts_with(s)
}

// Some Tekken outputs substitute [ARGS] for [CALL_ID]. Only accept the
// recognizable ID form immediately followed by [ARGS] and an object. Never
// search inside an argument string or turn a missing object into an empty call.
fn mislabeled_call_id(buf: &str) -> Option<(&str, &str)> {
    if !buf.starts_with("call_") && !buf.starts_with("icall_") {
        return None;
    }
    let (id, rest) = buf.split_once(ARGS_TAG)?;
    let suffix = id
        .strip_prefix("call_")
        .or_else(|| id.strip_prefix("icall_"))?;
    let args = rest.trim_start();
    (!suffix.is_empty()
        && id.len() <= 64
        && suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        && args.starts_with('{'))
    .then_some((id, args))
}

fn parse_legacy_call_item(item: &Value) -> Option<(String, Option<String>, String)> {
    let obj = item.as_object()?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let call_id = obj
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let args = match obj.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if serde_json::from_str::<Value>(trimmed).is_ok() {
                trimmed.to_string()
            } else {
                serde_json::to_string(s).unwrap_or_else(|_| "{}".to_string())
            }
        }
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    };
    Some((name, call_id, args))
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
        return false;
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

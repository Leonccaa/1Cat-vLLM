// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Streaming Mistral tool-call parser supporting Tekken v15
// (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`) and legacy (`[TOOL_CALLS][{"name":...}]`).

use std::sync::Arc;

use serde_json::Value;

use super::reasoning::partial_tag_overlap;
use super::stream_json::{
    BrokenJsonSkip, JsonEofOutcome, JsonPushOutcome, JsonStreamOptions, StreamingJsonObjectEmitter,
    scan_broken_json_skip,
};
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::{ToolDelta, make_tool_call_id};

#[path = "mistral_args_recovery.rs"]
mod args_recovery;
#[path = "mistral_head_recovery.rs"]
mod head_recovery;
use head_recovery::*;
pub(crate) use head_recovery::{find_balanced_json_end, has_mistral_closed_call};

pub(super) const TOOL_CALLS_TAG: &str = "[TOOL_CALLS]";
pub(super) const CALL_ID_TAG: &str = "[CALL_ID]";
pub(super) const ARGS_TAG: &str = "[ARGS]";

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
    /// Streaming a `{...}` JSON argument object incrementally via `StreamingJsonObjectEmitter`.
    StreamingJson {
        name: String,
        call_id: Option<String>,
        wrap_paren: bool,
        emitter: Box<StreamingJsonObjectEmitter>,
    },
    /// Consuming trailing whitespace and `)` after a parenthesized `name({...})` streamed call.
    AwaitClosingParen,
    /// Fallback buffered capture after pre-start JSON syntax error (for loose/salvage args).
    InMalformedArgs {
        name: String,
        call_id: Option<String>,
        wrap_paren: bool,
    },
    /// Draining remainder of a `{...}` frame that hit invalid JSON syntax after `Start` emitted.
    SkipBrokenJson {
        depth: usize,
        in_str: bool,
        escape: bool,
        wrap_paren: bool,
    },
    InJsonArray,
    InJsonObj,
}

/// Streaming parser for Mistral Tekken `v15` (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`)
/// and legacy JSON-array (`[TOOL_CALLS][{"name":...,"arguments":...}]`) tool calls.
pub(crate) struct MistralToolStreamParser {
    state: State,
    buf: String,
    next_index: usize,
    completed_calls: usize,
    saw_frame: bool,
    schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl MistralToolStreamParser {
    pub(crate) fn new(schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            state: State::Outside,
            buf: String::new(),
            next_index: 0,
            completed_calls: 0,
            saw_frame: false,
            schemas,
        }
    }

    pub(crate) fn lost_all_calls(&self) -> bool {
        self.saw_frame && self.completed_calls == 0
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        !matches!(self.state, State::Outside | State::AwaitClosingParen)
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
                State::MarkerPending => match inspect_pending(&self.buf, self.schemas.as_deref()) {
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
                        let (name, call_id) =
                            resolve_frame_head(self.schemas.as_deref(), &raw_head);
                        self.buf.drain(..pos);
                        self.state = State::InArgs { name, call_id };
                        continue;
                    }
                    match earliest {
                        Some((pos, CALL_ID_TAG)) => {
                            let raw_head = self.buf[..pos].trim().to_string();
                            let (name, _) = resolve_frame_head(self.schemas.as_deref(), &raw_head);
                            self.buf.drain(..pos + CALL_ID_TAG.len());
                            self.state = State::InCallId { name };
                        }
                        Some((pos, ARGS_TAG)) => {
                            let raw_head = self.buf[..pos].trim().to_string();
                            let (name, call_id) =
                                resolve_frame_head(self.schemas.as_deref(), &raw_head);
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
                        self.buf.drain(..pos);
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
                        if name.is_empty() {
                            self.state = State::InMalformedArgs {
                                name,
                                call_id,
                                wrap_paren: false,
                            };
                        } else {
                            let emitter = self.new_json_emitter(&name, call_id.as_deref());
                            self.state = State::StreamingJson {
                                name,
                                call_id,
                                wrap_paren: false,
                                emitter: Box::new(emitter),
                            };
                        }
                        continue;
                    } else if self.buf.starts_with('(') {
                        let after_paren = self.buf[1..].trim_start();
                        if after_paren.is_empty() {
                            self.state = State::InArgs { name, call_id };
                            break;
                        }
                        if after_paren.starts_with('{') && !name.is_empty() {
                            let brace_off = self.buf.len() - after_paren.len();
                            self.buf.drain(..brace_off);
                            let emitter = self.new_json_emitter(&name, call_id.as_deref());
                            self.state = State::StreamingJson {
                                name,
                                call_id,
                                wrap_paren: true,
                                emitter: Box::new(emitter),
                            };
                        } else {
                            self.state = State::InMalformedArgs {
                                name,
                                call_id,
                                wrap_paren: true,
                            };
                        }
                        continue;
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
                State::StreamingJson {
                    name,
                    call_id,
                    wrap_paren,
                    mut emitter,
                } => match emitter.push(&self.buf, &mut self.next_index, &mut out) {
                    JsonPushOutcome::NeedMore => {
                        self.buf.clear();
                        self.state = State::StreamingJson {
                            name,
                            call_id,
                            wrap_paren,
                            emitter,
                        };
                        break;
                    }
                    JsonPushOutcome::Completed { consumed } => {
                        self.buf.drain(..consumed);
                        self.completed_calls += 1;
                        self.state = if wrap_paren {
                            State::AwaitClosingParen
                        } else {
                            State::Outside
                        };
                        continue;
                    }
                    JsonPushOutcome::BufferedComplete { consumed, raw } => {
                        self.buf.drain(..consumed);
                        self.state = if wrap_paren {
                            State::AwaitClosingParen
                        } else {
                            State::Outside
                        };
                        self.emit_validated_json_call(name, call_id, raw, &mut out);
                        continue;
                    }
                    JsonPushOutcome::InvalidBeforeStart {
                        consumed,
                        raw_so_far,
                    } => {
                        let tail = self.buf[consumed..].to_string();
                        self.buf = if wrap_paren {
                            format!("({raw_so_far}{tail}")
                        } else {
                            format!("{raw_so_far}{tail}")
                        };
                        self.state = State::InMalformedArgs {
                            name,
                            call_id,
                            wrap_paren,
                        };
                        continue;
                    }
                    JsonPushOutcome::InvalidAfterStart { consumed } => {
                        self.buf.drain(..consumed);
                        self.state = State::SkipBrokenJson {
                            depth: 1,
                            in_str: false,
                            escape: false,
                            wrap_paren,
                        };
                        continue;
                    }
                },
                State::AwaitClosingParen => {
                    self.trim_buf_leading_ws();
                    if self.buf.is_empty() {
                        self.state = State::AwaitClosingParen;
                        break;
                    }
                    if self.buf.starts_with(')') {
                        self.buf.drain(..1);
                    }
                    self.state = State::Outside;
                    continue;
                }
                State::InMalformedArgs {
                    name,
                    call_id,
                    wrap_paren,
                } => {
                    if !self.step_malformed_args(name, call_id, wrap_paren, &mut out) {
                        break;
                    }
                    continue;
                }
                State::SkipBrokenJson {
                    mut depth,
                    mut in_str,
                    mut escape,
                    wrap_paren,
                } => match scan_broken_json_skip(
                    &self.buf,
                    TOOL_CALLS_TAG,
                    &mut depth,
                    &mut in_str,
                    &mut escape,
                ) {
                    BrokenJsonSkip::ClosedAt(end) => {
                        self.buf.drain(..end);
                        self.state = if wrap_paren {
                            State::AwaitClosingParen
                        } else {
                            State::Outside
                        };
                        continue;
                    }
                    BrokenJsonSkip::HitMarkerAt(pos) => {
                        self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                        continue;
                    }
                    BrokenJsonSkip::NeedMore { keep_tail } => {
                        let drop_len = self.buf.len() - keep_tail;
                        if drop_len > 0 {
                            self.buf.drain(..drop_len);
                        }
                        self.state = State::SkipBrokenJson {
                            depth,
                            in_str,
                            escape,
                            wrap_paren,
                        };
                        break;
                    }
                },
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
                            && (is_frame_name(self.schemas.as_deref(), tail)
                                || is_malformed_frame_head(self.schemas.as_deref(), tail))
                    };
                    if is_frame {
                        self.saw_frame = true;
                    } else if !rem.is_empty() {
                        out.push(ToolDelta::Text(rem));
                    }
                }
            }
            // Complete objects have already been emitted by push().
            State::InArgs { name, call_id } | State::InMalformedArgs { name, call_id, .. } => {
                let raw = rem.trim().trim_start_matches('(').trim_end_matches(')');
                if let Some(args) = self.salvage_args(&name, raw) {
                    self.emit_validated_json_call(name, call_id, args, &mut out);
                }
            }
            State::StreamingJson {
                name,
                call_id,
                emitter,
                ..
            } => match emitter.finish_eof(&mut self.next_index, &mut out) {
                JsonEofOutcome::Completed => {
                    self.completed_calls += 1;
                }
                JsonEofOutcome::BufferedComplete { raw } => {
                    self.emit_validated_json_call(name, call_id, raw, &mut out);
                }
                JsonEofOutcome::IncompleteBeforeStart { raw_so_far } => {
                    if let Some(args) = self.salvage_args(&name, raw_so_far.trim()) {
                        self.emit_validated_json_call(name, call_id, args, &mut out);
                    }
                }
                JsonEofOutcome::IncompleteAfterStart => {}
            },
            State::InJsonArray => {
                self.emit_legacy_json_array(rem.trim(), &mut out);
            }
            State::InJsonObj => {
                self.emit_legacy_json_object(rem.trim(), &mut out);
            }
            State::Detecting
            | State::InName
            | State::InCallId { .. }
            | State::AwaitClosingParen
            | State::SkipBrokenJson { .. } => {}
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
                            && (is_frame_name(self.schemas.as_deref(), tail)
                                || is_malformed_frame_head(self.schemas.as_deref(), tail)))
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

    fn salvage_args(&self, name: &str, payload: &str) -> Option<String> {
        if payload.contains(ARGS_TAG)
            || payload.contains(CALL_ID_TAG)
            || payload.contains(TOOL_CALLS_TAG)
        {
            return None;
        }
        args_recovery::recover_args(name, payload, self.schemas.as_deref())
    }

    fn trim_buf_leading_ws(&mut self) {
        let ws = self.buf.len() - self.buf.trim_start().len();
        if ws > 0 {
            self.buf.drain(..ws);
        }
    }

    fn step_malformed_args(
        &mut self,
        name: String,
        call_id: Option<String>,
        wrap_paren: bool,
        out: &mut Vec<ToolDelta>,
    ) -> bool {
        let balanced = if wrap_paren && self.buf.starts_with('(') {
            find_balanced_json_end(&self.buf, b'(', b')').map(|end| (end, 1usize, end - 1))
        } else if self.buf.starts_with('{') {
            find_balanced_json_end(&self.buf, b'{', b'}').map(|end| (end, 0usize, end))
        } else {
            None
        };
        if let Some((drain_end, lo, hi)) = balanced {
            let raw = self.buf[lo..hi].trim().to_string();
            self.buf.drain(..drain_end);
            self.state = State::Outside;
            let args = if matches!(serde_json::from_str::<Value>(&raw), Ok(Value::Object(_))) {
                Some(raw)
            } else {
                self.salvage_args(&name, &raw)
            };
            if let Some(args) = args {
                self.emit_validated_json_call(name, call_id, args, out);
            }
            return true;
        }
        if let Some(pos) = self.buf.find(TOOL_CALLS_TAG) {
            let start = usize::from(wrap_paren && self.buf.starts_with('('));
            let payload = self.buf[start..pos].to_string();
            self.buf.drain(..pos + TOOL_CALLS_TAG.len());
            self.state = State::Detecting;
            if let Some(args) = self.salvage_args(&name, &payload) {
                self.emit_validated_json_call(name, call_id, args, out);
            }
            return true;
        }
        self.state = State::InMalformedArgs {
            name,
            call_id,
            wrap_paren,
        };
        false
    }

    fn new_json_emitter(&self, name: &str, call_id: Option<&str>) -> StreamingJsonObjectEmitter {
        let buffered_only = self
            .schemas
            .as_ref()
            .is_some_and(|s| !s.can_stream_tool(name));
        let id = call_id
            .filter(|s| acceptable_call_id(s))
            .map(ToOwned::to_owned)
            .unwrap_or_else(make_tool_call_id);
        StreamingJsonObjectEmitter::new(
            name.to_string(),
            id,
            JsonStreamOptions {
                allow_trailing_comma: true,
                allow_auto_close_root: true,
                buffered_only,
            },
        )
    }

    fn emit_validated_json_call(
        &mut self,
        name: String,
        call_id: Option<String>,
        args_json: String,
        out: &mut Vec<ToolDelta>,
    ) {
        let validated = match self.schemas.as_deref() {
            Some(s) => match s.normalize_and_validate_json_args(&name, &args_json) {
                Ok(v) => v,
                Err(_) => return,
            },
            None => args_json,
        };
        self.emit_call(name, call_id, validated, out);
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
        self.completed_calls += 1;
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

#[cfg(test)]
#[path = "mistral_tools_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "mistral_tools_parity_tests.rs"]
mod parity_tests;

#[cfg(test)]
#[path = "mistral_malformed_args_tests.rs"]
mod malformed_args_tests;

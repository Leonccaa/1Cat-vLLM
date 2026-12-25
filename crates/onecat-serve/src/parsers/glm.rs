// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.x — GLM-5 / GLM-4.x streaming tool-call parser.
//
// Wire format (the model's chat template):
//   <tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>
// String values are written raw, every other value is JSON (`tojson`). The function name may be
// followed by a newline (GLM-4.5) or directly by `<arg_key>` (GLM-4.7+); a call without
// arguments is `<tool_call>NAME</tool_call>`. All six tags are single non-special tokens.
//
// Streaming contract: every emitted `ArgsDelta` stays a prefix of the final arguments JSON.
// String parameters (`ParamTypeHint::String`) stream as they arrive; every other value is held
// back until its `</arg_value>` closes, because its JSON form can differ from the raw text.

use std::sync::Arc;

use super::reasoning::partial_tag_overlap;
use super::stream_kv::StreamingKvCallEmitter;
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::ToolDelta;

const TC_START: &str = "<tool_call>";
const TC_END: &str = "</tool_call>";
const KEY_START: &str = "<arg_key>";
const KEY_END: &str = "</arg_key>";
const VAL_START: &str = "<arg_value>";
const VAL_END: &str = "</arg_value>";
const MAX_NAME_BYTES: usize = 128;

/// Returns `true` when `text` contains a complete `<tool_call>...</tool_call>` frame.
pub(crate) fn has_glm_closed_call(text: &str) -> bool {
    let mut parser = GlmToolStreamParser::new(None);
    parser
        .push(text)
        .iter()
        .any(|ev| matches!(ev, ToolDelta::Complete { .. }))
}

enum Phase {
    /// Outside any call, forwarding text.
    Text,
    /// `buf` starts with `<tool_call>`; the name is not decided yet.
    Header,
    /// Inside a call between arguments.
    Between,
    /// After `<arg_key>`, reading the key.
    Key,
    /// Key read, waiting for `<arg_value>`.
    AwaitValue(String),
    /// Inside an active parameter value (streams strings live via `StreamingKvCallEmitter`
    /// and buffers short non-string scalars until `</arg_value>` closes).
    Value,
}

enum HeaderDecision {
    Wait,
    /// A real call; the name ends at byte `usize` of the text after `<tool_call>`.
    Frame(usize),
    /// The marker is ordinary prose.
    Prose,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueEnd {
    Found(usize),
    /// A candidate close tag at `usize` whose trailing context is incomplete.
    NeedMore(usize),
    NotFound,
}

/// Streaming parser for GLM XML tool calls.
pub(crate) struct GlmToolStreamParser {
    schemas: Option<Arc<ToolParamSchemaIndex>>,
    phase: Phase,
    buf: String,
    next_index: usize,
    call: Option<StreamingKvCallEmitter>,
}

impl GlmToolStreamParser {
    pub(crate) fn new(schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            schemas,
            phase: Phase::Text,
            buf: String::new(),
            next_index: 0,
            call: None,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        !matches!(self.phase, Phase::Text | Phase::Header)
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while self.step(&mut out) {}
        out
    }

    /// Normal end of generation: pending prose is flushed; an unclosed call is dropped, except
    /// when only `</arg_value>` is missing before a final `</tool_call>`.
    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        if matches!(self.phase, Phase::Value) {
            self.salvage_missing_value_close(&mut out);
        }
        self.flush_pending_text(&mut out);
        out
    }

    /// Truncated generation: pending prose is flushed; an unclosed call is dropped.
    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        self.flush_pending_text(&mut out);
        out
    }

    fn flush_pending_text(&mut self, out: &mut Vec<ToolDelta>) {
        if matches!(self.phase, Phase::Text | Phase::Header) && !self.buf.is_empty() {
            out.push(ToolDelta::Text(std::mem::take(&mut self.buf)));
        }
        self.buf.clear();
        self.call = None;
        self.phase = Phase::Text;
    }

    fn step(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        match &self.phase {
            Phase::Text => self.step_text(out),
            Phase::Header => self.step_header(out),
            Phase::Between => self.step_between(out),
            Phase::Key => self.step_key(),
            Phase::AwaitValue(_) => self.step_await_value(out),
            Phase::Value => self.step_value(out),
        }
    }

    fn step_text(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        if let Some(pos) = self.buf.find(TC_START) {
            if pos > 0 {
                out.push(ToolDelta::Text(self.buf[..pos].to_string()));
                self.buf.drain(..pos);
            }
            self.phase = Phase::Header;
            return true;
        }
        let keep = partial_tag_overlap(&self.buf, TC_START);
        let emit = self.buf.len() - keep;
        if emit > 0 {
            out.push(ToolDelta::Text(self.buf[..emit].to_string()));
            self.buf.drain(..emit);
        }
        false
    }

    fn step_header(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        match self.decide_header() {
            HeaderDecision::Wait => false,
            HeaderDecision::Prose => {
                // A marker mentioned in prose is ordinary content, not a call.
                out.push(ToolDelta::Text(TC_START.to_string()));
                self.buf.drain(..TC_START.len());
                self.phase = Phase::Text;
                true
            }
            HeaderDecision::Frame(name_end) => {
                let name = self.buf[TC_START.len()..TC_START.len() + name_end]
                    .trim()
                    .to_string();
                self.buf.drain(..TC_START.len() + name_end);
                self.begin_call(name, out);
                self.phase = Phase::Between;
                true
            }
        }
    }

    /// Decides whether `<tool_call>` at the start of `buf` opens a call: the text up to the
    /// first `<arg_key>` or `</tool_call>` must be a single plausible name, declared in the
    /// request's tools when there are any.
    fn decide_header(&self) -> HeaderDecision {
        let rest = &self.buf[TC_START.len()..];
        if rest.trim_start().is_empty() {
            return HeaderDecision::Wait;
        }
        let terminator = [KEY_START, TC_END]
            .into_iter()
            .filter_map(|tag| rest.find(tag))
            .min();
        if let Some(pos) = terminator {
            let name = rest[..pos].trim();
            let declared = self
                .schemas
                .as_ref()
                .is_none_or(|schemas| schemas.contains_tool(name));
            return if is_plausible_name(name) && declared {
                HeaderDecision::Frame(pos)
            } else {
                HeaderDecision::Prose
            };
        }
        let candidate = rest.trim();
        let held_back =
            partial_tag_overlap(candidate, KEY_START).max(partial_tag_overlap(candidate, TC_END));
        let name_part = candidate[..candidate.len() - held_back].trim_end();
        let may_still_be_name = name_part.len() <= MAX_NAME_BYTES
            && !name_part.contains(|c: char| c.is_whitespace() || c == '<');
        if may_still_be_name {
            HeaderDecision::Wait
        } else {
            HeaderDecision::Prose
        }
    }

    fn begin_call(&mut self, name: String, out: &mut Vec<ToolDelta>) {
        self.call = Some(StreamingKvCallEmitter::begin_xml(
            name,
            self.schemas.as_deref(),
            &mut self.next_index,
            out,
        ));
    }

    fn step_between(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let skipped = self.buf.len() - self.buf.trim_start().len();
        self.buf.drain(..skipped);
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(TC_END) {
            self.buf.drain(..TC_END.len());
            self.complete_call(out);
            self.phase = Phase::Text;
            return true;
        }
        if self.buf.starts_with(KEY_START) {
            self.buf.drain(..KEY_START.len());
            self.phase = Phase::Key;
            return true;
        }
        if KEY_START.starts_with(self.buf.as_str()) || TC_END.starts_with(self.buf.as_str()) {
            return false;
        }
        // Stray text between arguments carries no argument; drop it.
        if let Some(c) = self.buf.chars().next() {
            self.buf.drain(..c.len_utf8());
        }
        true
    }

    fn step_key(&mut self) -> bool {
        // A key that is followed by another tag before its `</arg_key>` is unusable: drop it
        // and let the tag be read as what it is.
        let broken_at = [VAL_START, KEY_START, TC_END]
            .into_iter()
            .filter_map(|tag| self.buf.find(tag))
            .min();
        let key_end = self.buf.find(KEY_END);
        if let Some(pos) = broken_at
            && key_end.is_none_or(|key_pos| pos < key_pos)
        {
            self.buf.drain(..pos);
            self.phase = Phase::Between;
            return true;
        }
        let Some(key_pos) = key_end else {
            return false;
        };
        let key = self.buf[..key_pos].trim().to_string();
        self.buf.drain(..key_pos + KEY_END.len());
        self.phase = Phase::AwaitValue(key);
        true
    }

    fn step_await_value(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let skipped = self.buf.len() - self.buf.trim_start().len();
        self.buf.drain(..skipped);
        if self.buf.is_empty()
            || (VAL_START.starts_with(self.buf.as_str()) && self.buf != VAL_START)
        {
            return false;
        }
        let Phase::AwaitValue(key) = std::mem::replace(&mut self.phase, Phase::Between) else {
            return false;
        };
        if !self.buf.starts_with(VAL_START) {
            // A key without `<arg_value>` carries no value.
            return true;
        }
        self.buf.drain(..VAL_START.len());
        if let Some(call) = self.call.as_mut() {
            call.begin_param(key, None, self.schemas.as_deref(), out);
        }
        self.phase = Phase::Value;
        true
    }

    fn step_value(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let Some(call) = self.call.as_mut() else {
            return false;
        };
        match find_value_end(&self.buf) {
            ValueEnd::Found(pos) => {
                call.push_param_chunk(&self.buf[..pos], out);
                call.end_param(out);
                self.buf.drain(..pos + VAL_END.len());
                self.phase = Phase::Between;
                true
            }
            end => {
                // Hold back what could still become a structural close, and everything from a
                // `</tool_call>` on: it may end a call whose `</arg_value>` is missing.
                let held = match end {
                    ValueEnd::NeedMore(pos) => pos,
                    _ => {
                        let overlap = partial_tag_overlap(&self.buf, VAL_END)
                            .max(partial_tag_overlap(&self.buf, TC_END));
                        self.buf.len() - overlap
                    }
                };
                let emit = held.min(self.buf.find(TC_END).unwrap_or(self.buf.len()));
                if emit > 0 {
                    call.push_param_chunk(&self.buf[..emit], out);
                    self.buf.drain(..emit);
                }
                false
            }
        }
    }

    /// `</arg_value>` missing right before the final `</tool_call>`: the value ends there.
    fn salvage_missing_value_close(&mut self, out: &mut Vec<ToolDelta>) {
        let body = self.buf.trim_end();
        let Some(raw_len) = body.strip_suffix(TC_END).map(str::len) else {
            return;
        };
        let raw = self.buf[..raw_len].to_string();
        self.buf.clear();
        if let Some(call) = self.call.as_mut() {
            call.push_param_chunk(&raw, out);
            call.end_param(out);
        }
        self.complete_call(out);
        self.phase = Phase::Text;
    }

    fn complete_call(&mut self, out: &mut Vec<ToolDelta>) {
        if let Some(call) = self.call.take() {
            call.finish_call(self.schemas.as_deref(), &mut self.next_index, out);
        }
    }
}

fn is_plausible_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && !name.contains(|c: char| c.is_whitespace() || c == '<')
}

/// Finds the structural `</arg_value>` in `value`. A literal `</arg_value>` inside the value
/// (for example code that documents this very format) is skipped unless what follows is
/// `<arg_key>` or `</tool_call>`, the only things the model writes after a closed value.
fn find_value_end(value: &str) -> ValueEnd {
    let mut scan = 0;
    while let Some(rel) = value[scan..].find(VAL_END) {
        let close = scan + rel;
        let after = value[close + VAL_END.len()..].trim_start();
        if after.starts_with(KEY_START) || after.starts_with(TC_END) {
            return ValueEnd::Found(close);
        }
        if after.is_empty() || KEY_START.starts_with(after) || TC_END.starts_with(after) {
            return ValueEnd::NeedMore(close);
        }
        scan = close + VAL_END.len();
    }
    ValueEnd::NotFound
}

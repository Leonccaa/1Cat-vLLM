// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Incremental O(n) Gemma 4 `{key:<|"|>val<|"|>,n:3,ok:True}` object streamer.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use serde_json::Value;

use super::super::reasoning::partial_tag_overlap;
use super::super::stream_kv::{json_escape_contents, push_json_escaped_char};
use super::super::tool_schema::{ParamTypeHint, ToolParamSchemaIndex, format_xml_param_value};
use super::super::tools::{ToolDelta, make_tool_call_id};
use super::ESCAPE_QUOTE;

pub(super) enum G4Step {
    NeedMore,
    Completed,
    FallbackToBuffered(String),
    Aborted,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum G4Container {
    Object,
    Array,
}

enum G4Expect {
    ObjKeyOrEnd,
    ObjKey,
    InKeyIdent,
    InKeyEsc,
    InKeyDouble { escape: bool },
    ObjColon,
    ArrValueOrEnd,
    ValueStart,
    InLiveEscStr,
    InLiveDoubleStr { escape: bool },
    InBufferedEscStr(ParamTypeHint),
    InBufferedDoubleStr { hint: ParamTypeHint, escape: bool },
    InBareAtom,
    AfterValue,
}

pub(super) struct Gemma4StreamObj {
    name: String,
    stack: Vec<G4Container>,
    expect: G4Expect,
    started: bool,
    tool_index: usize,
    pending_comma: bool,
    current_key: String,
    pending_key_json: String,
    atom_buf: String,
    staged: String,
    raw_prefix: String,
}

impl Gemma4StreamObj {
    pub(super) fn new(name: String, raw_prefix: String) -> Self {
        Self {
            name,
            stack: vec![G4Container::Object],
            expect: G4Expect::ObjKeyOrEnd,
            started: false,
            tool_index: 0,
            pending_comma: false,
            current_key: String::new(),
            pending_key_json: String::new(),
            atom_buf: String::new(),
            staged: String::from("{"),
            raw_prefix,
        }
    }

    pub(super) fn push(
        &mut self,
        buf: &mut String,
        schemas: Option<&ToolParamSchemaIndex>,
        next_index: &mut usize,
        out: &mut Vec<ToolDelta>,
    ) -> G4Step {
        let mut live = String::new();
        loop {
            if buf.is_empty() {
                self.flush_live(&mut live, out);
                return G4Step::NeedMore;
            }
            match self.expect {
                G4Expect::ObjKeyOrEnd | G4Expect::ObjKey => {
                    let ws = buf.len() - buf.trim_start().len();
                    if ws > 0 {
                        self.consume_prefix(buf, ws);
                        continue;
                    }
                    let allow_end = matches!(self.expect, G4Expect::ObjKeyOrEnd);
                    if allow_end && buf.starts_with('}') {
                        self.consume_prefix(buf, 1);
                        self.stack.pop();
                        if self.stack.is_empty() {
                            return self.finish_root(next_index, &mut live, out);
                        }
                        self.append_emitted("}", &mut live);
                        self.expect = G4Expect::AfterValue;
                        continue;
                    }
                    if buf.starts_with(ESCAPE_QUOTE) {
                        self.consume_prefix(buf, ESCAPE_QUOTE.len());
                        self.current_key.clear();
                        self.expect = G4Expect::InKeyEsc;
                        continue;
                    }
                    if buf.starts_with('<') && partial_tag_overlap(buf, ESCAPE_QUOTE) == buf.len() {
                        self.flush_live(&mut live, out);
                        return G4Step::NeedMore;
                    }
                    if buf.starts_with('"') {
                        self.consume_prefix(buf, 1);
                        self.current_key.clear();
                        self.expect = G4Expect::InKeyDouble { escape: false };
                        continue;
                    }
                    if let Some(ch) = buf.chars().next()
                        && (ch.is_ascii_alphabetic() || ch == '_')
                    {
                        self.current_key.clear();
                        self.expect = G4Expect::InKeyIdent;
                        continue;
                    }
                    self.flush_live(&mut live, out);
                    return self.fail();
                }
                G4Expect::InKeyIdent => {
                    let mut end = 0usize;
                    let mut done = false;
                    for (idx, ch) in buf.char_indices() {
                        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                            self.current_key.push(ch);
                            end = idx + ch.len_utf8();
                        } else {
                            done = true;
                            break;
                        }
                    }
                    if end > 0 {
                        self.consume_prefix(buf, end);
                    }
                    if !done {
                        self.flush_live(&mut live, out);
                        return G4Step::NeedMore;
                    }
                    self.pending_key_json =
                        format!("\"{}\"", json_escape_contents(&self.current_key));
                    self.expect = G4Expect::ObjColon;
                }
                G4Expect::InKeyEsc => {
                    if let Some(pos) = buf.find(ESCAPE_QUOTE) {
                        self.current_key.push_str(&buf[..pos]);
                        self.consume_prefix(buf, pos + ESCAPE_QUOTE.len());
                        self.pending_key_json =
                            format!("\"{}\"", json_escape_contents(&self.current_key));
                        self.expect = G4Expect::ObjColon;
                        continue;
                    }
                    let keep = partial_tag_overlap(buf, ESCAPE_QUOTE);
                    let take = buf.len() - keep;
                    if take > 0 {
                        self.current_key.push_str(&buf[..take]);
                        self.consume_prefix(buf, take);
                    }
                    self.flush_live(&mut live, out);
                    return G4Step::NeedMore;
                }
                G4Expect::InKeyDouble { mut escape } => {
                    let mut end = 0usize;
                    let mut closed = false;
                    for (idx, ch) in buf.char_indices() {
                        end = idx + ch.len_utf8();
                        if escape {
                            self.current_key.push('\\');
                            self.current_key.push(ch);
                            escape = false;
                        } else if ch == '\\' {
                            escape = true;
                        } else if ch == '"' {
                            closed = true;
                            break;
                        } else {
                            self.current_key.push(ch);
                        }
                    }
                    if end > 0 {
                        self.consume_prefix(buf, end);
                    }
                    if closed {
                        let raw_quoted = format!("\"{}\"", self.current_key);
                        if let Ok(decoded) = serde_json::from_str::<String>(&raw_quoted) {
                            self.current_key = decoded;
                            self.pending_key_json = raw_quoted;
                            self.expect = G4Expect::ObjColon;
                            continue;
                        }
                        self.flush_live(&mut live, out);
                        return self.fail();
                    }
                    self.expect = G4Expect::InKeyDouble { escape };
                    self.flush_live(&mut live, out);
                    return G4Step::NeedMore;
                }
                G4Expect::ObjColon => {
                    let ws = buf.len() - buf.trim_start().len();
                    if ws > 0 {
                        self.consume_prefix(buf, ws);
                        continue;
                    }
                    if buf.starts_with(':') {
                        self.consume_prefix(buf, 1);
                        self.pending_key_json.push(':');
                        self.expect = G4Expect::ValueStart;
                        continue;
                    }
                    self.flush_live(&mut live, out);
                    return self.fail();
                }
                G4Expect::ArrValueOrEnd => {
                    let ws = buf.len() - buf.trim_start().len();
                    if ws > 0 {
                        self.consume_prefix(buf, ws);
                        continue;
                    }
                    if buf.starts_with(']') {
                        self.consume_prefix(buf, 1);
                        self.stack.pop();
                        self.append_emitted("]", &mut live);
                        self.expect = G4Expect::AfterValue;
                        continue;
                    }
                    self.expect = G4Expect::ValueStart;
                }
                G4Expect::ValueStart => {
                    let ws = buf.len() - buf.trim_start().len();
                    if ws > 0 {
                        self.consume_prefix(buf, ws);
                        continue;
                    }
                    let non_str_hint = if self.stack.len() == 1 {
                        schemas.and_then(|s| match s.param_hint(&self.name, &self.current_key) {
                            h @ ParamTypeHint::Json(_) => Some(h),
                            _ => None,
                        })
                    } else {
                        None
                    };
                    if buf.starts_with(ESCAPE_QUOTE) {
                        self.consume_prefix(buf, ESCAPE_QUOTE.len());
                        if let Some(hint) = non_str_hint {
                            self.atom_buf.clear();
                            self.expect = G4Expect::InBufferedEscStr(hint);
                        } else {
                            self.emit_prefix_and("\"", &mut live);
                            self.commit_start(next_index, &mut live, out);
                            self.expect = G4Expect::InLiveEscStr;
                        }
                        continue;
                    }
                    if buf.starts_with('<') && partial_tag_overlap(buf, ESCAPE_QUOTE) == buf.len() {
                        self.flush_live(&mut live, out);
                        return G4Step::NeedMore;
                    }
                    if buf.starts_with('"') {
                        self.consume_prefix(buf, 1);
                        if let Some(hint) = non_str_hint {
                            self.atom_buf.clear();
                            self.expect = G4Expect::InBufferedDoubleStr {
                                hint,
                                escape: false,
                            };
                        } else {
                            self.emit_prefix_and("\"", &mut live);
                            self.commit_start(next_index, &mut live, out);
                            self.expect = G4Expect::InLiveDoubleStr { escape: false };
                        }
                        continue;
                    }
                    if buf.starts_with('{') {
                        self.consume_prefix(buf, 1);
                        self.emit_prefix_and("{", &mut live);
                        self.commit_start(next_index, &mut live, out);
                        self.stack.push(G4Container::Object);
                        self.expect = G4Expect::ObjKeyOrEnd;
                        continue;
                    }
                    if buf.starts_with('[') {
                        self.consume_prefix(buf, 1);
                        self.emit_prefix_and("[", &mut live);
                        self.commit_start(next_index, &mut live, out);
                        self.stack.push(G4Container::Array);
                        self.expect = G4Expect::ArrValueOrEnd;
                        continue;
                    }
                    if let Some(ch) = buf.chars().next()
                        && (ch.is_ascii_alphanumeric() || matches!(ch, '-' | '+' | '.'))
                    {
                        self.atom_buf.clear();
                        self.expect = G4Expect::InBareAtom;
                        continue;
                    }
                    self.flush_live(&mut live, out);
                    return self.fail();
                }
                G4Expect::InLiveEscStr => {
                    if let Some(pos) = buf.find(ESCAPE_QUOTE) {
                        let chunk = json_escape_contents(&buf[..pos]);
                        self.append_emitted(&chunk, &mut live);
                        self.append_emitted("\"", &mut live);
                        self.consume_prefix(buf, pos + ESCAPE_QUOTE.len());
                        self.expect = G4Expect::AfterValue;
                        continue;
                    }
                    let keep = partial_tag_overlap(buf, ESCAPE_QUOTE);
                    let take = buf.len() - keep;
                    if take > 0 {
                        let chunk = json_escape_contents(&buf[..take]);
                        self.append_emitted(&chunk, &mut live);
                        self.consume_prefix(buf, take);
                    }
                    self.flush_live(&mut live, out);
                    return G4Step::NeedMore;
                }
                G4Expect::InLiveDoubleStr { mut escape } => {
                    let mut consumed = 0usize;
                    let mut closed = false;
                    let mut iter = buf.char_indices().peekable();
                    while let Some((idx, ch)) = iter.next() {
                        if escape {
                            self.append_emitted("\\", &mut live);
                            self.append_emitted_char(ch, &mut live);
                            escape = false;
                            consumed = idx + ch.len_utf8();
                            continue;
                        }
                        if ch == '\\' {
                            if iter.peek().is_none() {
                                break;
                            }
                            escape = true;
                            consumed = idx + 1;
                            continue;
                        }
                        if ch == '"' {
                            self.append_emitted_char('"', &mut live);
                            consumed = idx + 1;
                            closed = true;
                            break;
                        }
                        if (ch as u32) < 0x20 {
                            let mut esc = String::new();
                            push_json_escaped_char(&mut esc, ch);
                            self.append_emitted(&esc, &mut live);
                        } else {
                            self.append_emitted_char(ch, &mut live);
                        }
                        consumed = idx + ch.len_utf8();
                    }
                    if consumed > 0 {
                        self.consume_prefix(buf, consumed);
                    }
                    if closed {
                        self.expect = G4Expect::AfterValue;
                        continue;
                    }
                    self.expect = G4Expect::InLiveDoubleStr { escape };
                    self.flush_live(&mut live, out);
                    return G4Step::NeedMore;
                }
                G4Expect::InBufferedEscStr(hint) => {
                    if let Some(pos) = buf.find(ESCAPE_QUOTE) {
                        self.atom_buf.push_str(&buf[..pos]);
                        self.consume_prefix(buf, pos + ESCAPE_QUOTE.len());
                        let formatted = format_xml_param_value(&self.atom_buf, hint);
                        self.emit_prefix_and(&formatted, &mut live);
                        self.expect = G4Expect::AfterValue;
                        continue;
                    }
                    let keep = partial_tag_overlap(buf, ESCAPE_QUOTE);
                    let take = buf.len() - keep;
                    if take > 0 {
                        self.atom_buf.push_str(&buf[..take]);
                        self.consume_prefix(buf, take);
                    }
                    self.flush_live(&mut live, out);
                    return G4Step::NeedMore;
                }
                G4Expect::InBufferedDoubleStr { hint, mut escape } => {
                    let mut consumed = 0usize;
                    let mut closed = false;
                    for (idx, ch) in buf.char_indices() {
                        consumed = idx + ch.len_utf8();
                        if escape {
                            self.atom_buf.push('\\');
                            self.atom_buf.push(ch);
                            escape = false;
                        } else if ch == '\\' {
                            escape = true;
                        } else if ch == '"' {
                            closed = true;
                            break;
                        } else {
                            self.atom_buf.push(ch);
                        }
                    }
                    if consumed > 0 {
                        self.consume_prefix(buf, consumed);
                    }
                    if closed {
                        let raw_quoted = format!("\"{}\"", self.atom_buf);
                        let inner = serde_json::from_str::<String>(&raw_quoted)
                            .unwrap_or_else(|_| self.atom_buf.clone());
                        let formatted = format_xml_param_value(&inner, hint);
                        self.emit_prefix_and(&formatted, &mut live);
                        self.expect = G4Expect::AfterValue;
                        continue;
                    }
                    self.expect = G4Expect::InBufferedDoubleStr { hint, escape };
                    self.flush_live(&mut live, out);
                    return G4Step::NeedMore;
                }
                G4Expect::InBareAtom => {
                    let mut end = 0usize;
                    let mut delim = false;
                    for (idx, ch) in buf.char_indices() {
                        if ch.is_ascii_whitespace() || matches!(ch, ',' | '}' | ']' | '<') {
                            delim = true;
                            break;
                        }
                        self.atom_buf.push(ch);
                        end = idx + ch.len_utf8();
                    }
                    if end > 0 {
                        self.consume_prefix(buf, end);
                    }
                    if !delim {
                        self.flush_live(&mut live, out);
                        return G4Step::NeedMore;
                    }
                    let norm = match self.atom_buf.as_str() {
                        "True" | "TRUE" => "true",
                        "False" | "FALSE" => "false",
                        "None" | "NONE" | "NULL" => "null",
                        other => other,
                    };
                    if serde_json::from_str::<Value>(norm).is_err() {
                        self.flush_live(&mut live, out);
                        return self.fail();
                    }
                    let val = norm.to_string();
                    self.emit_prefix_and(&val, &mut live);
                    self.expect = G4Expect::AfterValue;
                }
                G4Expect::AfterValue => {
                    let ws = buf.len() - buf.trim_start().len();
                    if ws > 0 {
                        self.consume_prefix(buf, ws);
                        continue;
                    }
                    if buf.starts_with(',') {
                        self.consume_prefix(buf, 1);
                        self.pending_comma = true;
                        self.expect = match self.stack.last().copied() {
                            Some(G4Container::Object) => G4Expect::ObjKey,
                            Some(G4Container::Array) => G4Expect::ValueStart,
                            None => {
                                self.flush_live(&mut live, out);
                                return self.fail();
                            }
                        };
                        continue;
                    }
                    if buf.starts_with('}') && self.stack.last() == Some(&G4Container::Object) {
                        self.consume_prefix(buf, 1);
                        self.stack.pop();
                        if self.stack.is_empty() {
                            return self.finish_root(next_index, &mut live, out);
                        }
                        self.append_emitted("}", &mut live);
                        continue;
                    }
                    if buf.starts_with(']') && self.stack.last() == Some(&G4Container::Array) {
                        self.consume_prefix(buf, 1);
                        self.stack.pop();
                        self.append_emitted("]", &mut live);
                        continue;
                    }
                    self.flush_live(&mut live, out);
                    return self.fail();
                }
            }
        }
    }

    fn consume_prefix(&mut self, buf: &mut String, n: usize) {
        if !self.started {
            self.raw_prefix.push_str(&buf[..n]);
        }
        buf.drain(..n);
    }

    fn emit_prefix_and(&mut self, tail: &str, live: &mut String) {
        if self.pending_comma {
            self.pending_comma = false;
            self.append_emitted(",", live);
        }
        if !self.pending_key_json.is_empty() {
            let key = std::mem::take(&mut self.pending_key_json);
            self.append_emitted(&key, live);
        }
        self.append_emitted(tail, live);
    }

    fn commit_start(
        &mut self,
        next_index: &mut usize,
        live: &mut String,
        out: &mut Vec<ToolDelta>,
    ) {
        if self.started {
            return;
        }
        let idx = *next_index;
        *next_index += 1;
        self.tool_index = idx;
        self.started = true;
        self.raw_prefix.clear();
        out.push(ToolDelta::Start {
            index: idx,
            id: make_tool_call_id(),
            name: std::mem::take(&mut self.name),
        });
        if !self.staged.is_empty() {
            live.push_str(&std::mem::take(&mut self.staged));
        }
    }

    fn finish_root(
        &mut self,
        next_index: &mut usize,
        live: &mut String,
        out: &mut Vec<ToolDelta>,
    ) -> G4Step {
        if !self.started {
            self.staged.push('}');
            let idx = *next_index;
            *next_index += 1;
            self.tool_index = idx;
            self.started = true;
            self.raw_prefix.clear();
            out.push(ToolDelta::Start {
                index: idx,
                id: make_tool_call_id(),
                name: std::mem::take(&mut self.name),
            });
            out.push(ToolDelta::ArgsDelta {
                index: idx,
                delta: std::mem::take(&mut self.staged),
            });
            out.push(ToolDelta::Complete { index: idx });
            return G4Step::Completed;
        }
        live.push('}');
        self.flush_live(live, out);
        out.push(ToolDelta::Complete {
            index: self.tool_index,
        });
        G4Step::Completed
    }

    fn append_emitted(&mut self, s: &str, live: &mut String) {
        if self.started {
            live.push_str(s);
        } else {
            self.staged.push_str(s);
        }
    }

    fn append_emitted_char(&mut self, ch: char, live: &mut String) {
        if self.started {
            live.push(ch);
        } else {
            self.staged.push(ch);
        }
    }

    fn flush_live(&self, live: &mut String, out: &mut Vec<ToolDelta>) {
        if self.started && !live.is_empty() {
            out.push(ToolDelta::ArgsDelta {
                index: self.tool_index,
                delta: std::mem::take(live),
            });
        }
    }

    fn fail(&mut self) -> G4Step {
        if self.started {
            G4Step::Aborted
        } else {
            G4Step::FallbackToBuffered(std::mem::take(&mut self.raw_prefix))
        }
    }
}

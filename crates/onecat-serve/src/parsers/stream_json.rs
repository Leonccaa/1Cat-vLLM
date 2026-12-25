// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unified O(n) RFC 8259 LL(1) incremental JSON object streamer.
//
// Shared across all JSON-payload tool-call dialects (Mistral Tekken v15, Inkling2, etc.):
// - Inspects every UTF-8 char strictly once (O(n), chunk-size invariant across 1-byte / MTP chunks).
// - Commits `ToolDelta::Start` only after `{` + valid key + `:` + valid value starter (or `{}`),
//   so malformed headers (`{bad}`, `{"k":}`, `{"k":`, missing-colon Issue #1961) never emit a
//   spurious `Start` and can cleanly fall back to dialect salvage or `invalid_tool_call`.
// - Streams JSON string contents immediately (holding at most an incomplete `\` / `\uXXXX` escape)
//   and holds trailing commas by 1 token so `,}` is dropped cleanly without invalid JSON prefixes.
// - Automatically switches to buffered capture when `buffered_only` is set (`strict: true` / union).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use super::tools::ToolDelta;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct JsonStreamOptions {
    pub(crate) allow_trailing_comma: bool,
    pub(crate) allow_auto_close_root: bool,
    pub(crate) buffered_only: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum JsonPushOutcome {
    /// Consumed all bytes of `input`; awaiting more input.
    NeedMore,
    /// Root `{...}` closed cleanly (and `Complete` was emitted).
    Completed { consumed: usize },
    /// Root `{...}` closed cleanly in `buffered_only` mode; caller validates `raw` before emitting.
    BufferedComplete { consumed: usize, raw: String },
    /// Invalid JSON syntax encountered before any `ToolDelta::Start` was emitted.
    /// `raw_so_far` contains all bytes accepted before the failing byte.
    InvalidBeforeStart { consumed: usize, raw_so_far: String },
    /// Invalid JSON syntax encountered after `ToolDelta::Start` was already emitted.
    InvalidAfterStart { consumed: usize },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum JsonEofOutcome {
    /// Missing final `}` was cleanly auto-closed at normal Stop EOF (and `Complete` emitted).
    Completed,
    /// Missing final `}` was auto-closed in `buffered_only` mode; caller validates `raw`.
    BufferedComplete { raw: String },
    /// Truncated/incomplete before `Start` was emitted.
    IncompleteBeforeStart { raw_so_far: String },
    /// Truncated/incomplete after `Start` was already emitted (`Complete` NOT emitted).
    IncompleteAfterStart,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    Zero,
    Int,
    DotFirst,
    Frac,
    ExpSign,
    ExpFirst,
    Exp,
}

impl NumPhase {
    fn is_complete(self) -> bool {
        matches!(self, Self::Zero | Self::Int | Self::Frac | Self::Exp)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    Init,
    ObjKeyOrEnd,
    ObjKey,
    InKeyString { escape: bool, unicode_rem: u8 },
    ObjColon,
    ValueStart,
    ArrValueOrEnd,
    ArrValueAfterComma,
    InValueString { escape: bool, unicode_rem: u8 },
    InKeyword { expected: &'static str, pos: usize },
    InNumber { phase: NumPhase },
    AfterValue,
}

/// Stateful O(n) RFC 8259 JSON object streaming emitter.
pub(crate) struct StreamingJsonObjectEmitter {
    name: String,
    id: String,
    opts: JsonStreamOptions,
    stack: Vec<Container>,
    expect: Expect,
    started: bool,
    tool_index: usize,
    pending_comma: bool,
    pending_key: String,
    pending_atom: String,
    pending_esc: String,
    staged: String,
    raw_prefix: String,
}

impl StreamingJsonObjectEmitter {
    pub(crate) fn new(name: String, id: String, opts: JsonStreamOptions) -> Self {
        Self {
            name,
            id,
            opts,
            stack: Vec::with_capacity(8),
            expect: Expect::Init,
            started: false,
            tool_index: 0,
            pending_comma: false,
            pending_key: String::new(),
            pending_atom: String::new(),
            pending_esc: String::new(),
            staged: String::new(),
            raw_prefix: String::new(),
        }
    }

    /// Feeds `input` incrementally, emitting `ToolDelta` events into `out`.
    pub(crate) fn push(
        &mut self,
        input: &str,
        next_index: &mut usize,
        out: &mut Vec<ToolDelta>,
    ) -> JsonPushOutcome {
        let mut live_chunk = String::new();
        for (byte_idx, ch) in input.char_indices() {
            let next_byte = byte_idx + ch.len_utf8();
            if let Some(outcome) =
                self.step_char(ch, byte_idx, next_byte, next_index, &mut live_chunk, out)
            {
                self.flush_live(&mut live_chunk, out);
                return outcome;
            }
            if !self.started {
                self.raw_prefix.push(ch);
            }
        }
        self.flush_live(&mut live_chunk, out);
        JsonPushOutcome::NeedMore
    }

    /// Normal end-of-stream (`FinishReason::Stop`). Never called on `finish_truncated()`.
    pub(crate) fn finish_eof(
        mut self,
        next_index: &mut usize,
        out: &mut Vec<ToolDelta>,
    ) -> JsonEofOutcome {
        if self.opts.allow_auto_close_root && self.stack == [Container::Object] {
            let mut live_chunk = String::new();
            let closable = match self.expect {
                Expect::AfterValue => true,
                Expect::ObjKey => self.pending_comma && self.opts.allow_trailing_comma,
                Expect::InNumber { phase } if phase.is_complete() => {
                    let num = std::mem::take(&mut self.pending_atom);
                    self.emit_pending_prefix_and(&num, &mut live_chunk);
                    self.expect = Expect::AfterValue;
                    true
                }
                _ => false,
            };
            if closable {
                self.pending_comma = false;
                self.stack.clear();
                return match self.finish_root(0, next_index, &mut live_chunk, out) {
                    JsonPushOutcome::Completed { .. } => {
                        self.flush_live(&mut live_chunk, out);
                        JsonEofOutcome::Completed
                    }
                    JsonPushOutcome::BufferedComplete { raw, .. } => {
                        JsonEofOutcome::BufferedComplete { raw }
                    }
                    _ => JsonEofOutcome::IncompleteAfterStart,
                };
            }
        }
        if self.started {
            JsonEofOutcome::IncompleteAfterStart
        } else {
            JsonEofOutcome::IncompleteBeforeStart {
                raw_so_far: self.raw_prefix,
            }
        }
    }

    fn step_char(
        &mut self,
        ch: char,
        byte_idx: usize,
        next_byte: usize,
        next_index: &mut usize,
        live_chunk: &mut String,
        out: &mut Vec<ToolDelta>,
    ) -> Option<JsonPushOutcome> {
        loop {
            match self.expect {
                Expect::Init => {
                    if ch == '{' {
                        self.stack.push(Container::Object);
                        self.staged.push('{');
                        self.expect = Expect::ObjKeyOrEnd;
                        return None;
                    }
                    return Some(self.syntax_error(byte_idx));
                }
                Expect::ObjKeyOrEnd => {
                    if ch.is_ascii_whitespace() {
                        return None;
                    }
                    if ch == '}' {
                        self.stack.pop();
                        if self.stack.is_empty() {
                            return Some(self.finish_root(next_byte, next_index, live_chunk, out));
                        }
                        self.append_emitted("}", live_chunk);
                        self.expect = Expect::AfterValue;
                        return None;
                    }
                    if ch == '"' {
                        self.pending_key.clear();
                        self.pending_key.push('"');
                        self.expect = Expect::InKeyString {
                            escape: false,
                            unicode_rem: 0,
                        };
                        return None;
                    }
                    return Some(self.syntax_error(byte_idx));
                }
                Expect::ObjKey => {
                    if ch.is_ascii_whitespace() {
                        return None;
                    }
                    if ch == '"' {
                        self.pending_key.clear();
                        self.pending_key.push('"');
                        self.expect = Expect::InKeyString {
                            escape: false,
                            unicode_rem: 0,
                        };
                        return None;
                    }
                    if ch == '}' && self.opts.allow_trailing_comma {
                        self.pending_comma = false;
                        self.stack.pop();
                        if self.stack.is_empty() {
                            return Some(self.finish_root(next_byte, next_index, live_chunk, out));
                        }
                        self.append_emitted("}", live_chunk);
                        self.expect = Expect::AfterValue;
                        return None;
                    }
                    return Some(self.syntax_error(byte_idx));
                }
                Expect::InKeyString {
                    mut escape,
                    mut unicode_rem,
                } => {
                    if !advance_json_string_char(
                        ch,
                        &mut escape,
                        &mut unicode_rem,
                        &mut self.pending_key,
                    ) {
                        return Some(self.syntax_error(byte_idx));
                    }
                    if !escape && unicode_rem == 0 && ch == '"' {
                        self.expect = Expect::ObjColon;
                    } else {
                        self.expect = Expect::InKeyString {
                            escape,
                            unicode_rem,
                        };
                    }
                    return None;
                }
                Expect::ObjColon => {
                    if ch.is_ascii_whitespace() {
                        return None;
                    }
                    if ch == ':' {
                        self.pending_key.push(':');
                        self.expect = Expect::ValueStart;
                        return None;
                    }
                    return Some(self.syntax_error(byte_idx));
                }
                Expect::ArrValueOrEnd => {
                    if ch.is_ascii_whitespace() {
                        return None;
                    }
                    if ch == ']' {
                        self.stack.pop();
                        self.append_emitted("]", live_chunk);
                        self.expect = Expect::AfterValue;
                        return None;
                    }
                    self.expect = Expect::ValueStart;
                    continue;
                }
                Expect::ArrValueAfterComma => {
                    if ch.is_ascii_whitespace() {
                        return None;
                    }
                    if ch == ']' && self.opts.allow_trailing_comma {
                        self.pending_comma = false;
                        self.stack.pop();
                        self.append_emitted("]", live_chunk);
                        self.expect = Expect::AfterValue;
                        return None;
                    }
                    self.expect = Expect::ValueStart;
                    continue;
                }
                Expect::ValueStart => {
                    if ch.is_ascii_whitespace() {
                        return None;
                    }
                    match ch {
                        '"' => {
                            self.emit_pending_prefix_and("\"", live_chunk);
                            self.commit_start_if_ready(next_index, live_chunk, out);
                            self.pending_esc.clear();
                            self.expect = Expect::InValueString {
                                escape: false,
                                unicode_rem: 0,
                            };
                            return None;
                        }
                        '{' => {
                            self.emit_pending_prefix_and("{", live_chunk);
                            self.commit_start_if_ready(next_index, live_chunk, out);
                            self.stack.push(Container::Object);
                            self.expect = Expect::ObjKeyOrEnd;
                            return None;
                        }
                        '[' => {
                            self.emit_pending_prefix_and("[", live_chunk);
                            self.commit_start_if_ready(next_index, live_chunk, out);
                            self.stack.push(Container::Array);
                            self.expect = Expect::ArrValueOrEnd;
                            return None;
                        }
                        't' => {
                            self.expect = Expect::InKeyword {
                                expected: "true",
                                pos: 1,
                            };
                            return None;
                        }
                        'f' => {
                            self.expect = Expect::InKeyword {
                                expected: "false",
                                pos: 1,
                            };
                            return None;
                        }
                        'n' => {
                            self.expect = Expect::InKeyword {
                                expected: "null",
                                pos: 1,
                            };
                            return None;
                        }
                        '-' => {
                            self.pending_atom.clear();
                            self.pending_atom.push('-');
                            self.expect = Expect::InNumber {
                                phase: NumPhase::AfterMinus,
                            };
                            return None;
                        }
                        '0' => {
                            self.pending_atom.clear();
                            self.pending_atom.push('0');
                            self.expect = Expect::InNumber {
                                phase: NumPhase::Zero,
                            };
                            return None;
                        }
                        '1'..='9' => {
                            self.pending_atom.clear();
                            self.pending_atom.push(ch);
                            self.expect = Expect::InNumber {
                                phase: NumPhase::Int,
                            };
                            return None;
                        }
                        _ => return Some(self.syntax_error(byte_idx)),
                    }
                }
                Expect::InValueString {
                    escape,
                    mut unicode_rem,
                } => {
                    if unicode_rem > 0 {
                        if !ch.is_ascii_hexdigit() {
                            return Some(self.syntax_error(byte_idx));
                        }
                        self.pending_esc.push(ch);
                        unicode_rem -= 1;
                        if unicode_rem == 0 {
                            let esc = std::mem::take(&mut self.pending_esc);
                            self.append_emitted(&esc, live_chunk);
                        }
                        self.expect = Expect::InValueString {
                            escape: false,
                            unicode_rem,
                        };
                        return None;
                    }
                    if escape {
                        if !is_json_escape_char(ch) {
                            return Some(self.syntax_error(byte_idx));
                        }
                        self.pending_esc.push(ch);
                        if ch == 'u' {
                            self.expect = Expect::InValueString {
                                escape: false,
                                unicode_rem: 4,
                            };
                        } else {
                            let esc = std::mem::take(&mut self.pending_esc);
                            self.append_emitted(&esc, live_chunk);
                            self.expect = Expect::InValueString {
                                escape: false,
                                unicode_rem: 0,
                            };
                        }
                        return None;
                    }
                    if ch == '\\' {
                        self.pending_esc.clear();
                        self.pending_esc.push('\\');
                        self.expect = Expect::InValueString {
                            escape: true,
                            unicode_rem: 0,
                        };
                        return None;
                    }
                    if ch == '"' {
                        self.append_emitted_char('"', live_chunk);
                        self.expect = Expect::AfterValue;
                        return None;
                    }
                    if (ch as u32) < 0x20 {
                        return Some(self.syntax_error(byte_idx));
                    }
                    self.append_emitted_char(ch, live_chunk);
                    return None;
                }
                Expect::InKeyword { expected, pos } => {
                    if ch.is_ascii() && expected.as_bytes().get(pos) == Some(&(ch as u8)) {
                        let next_pos = pos + 1;
                        if next_pos == expected.len() {
                            self.emit_pending_prefix_and(expected, live_chunk);
                            self.expect = Expect::AfterValue;
                        } else {
                            self.expect = Expect::InKeyword {
                                expected,
                                pos: next_pos,
                            };
                        }
                        return None;
                    }
                    return Some(self.syntax_error(byte_idx));
                }
                Expect::InNumber { phase } => {
                    if let Some(next_phase) = step_number_char(phase, ch) {
                        self.pending_atom.push(ch);
                        self.expect = Expect::InNumber { phase: next_phase };
                        return None;
                    }
                    if phase.is_complete() && is_value_delimiter(ch) {
                        let num = std::mem::take(&mut self.pending_atom);
                        self.emit_pending_prefix_and(&num, live_chunk);
                        self.expect = Expect::AfterValue;
                        continue;
                    }
                    return Some(self.syntax_error(byte_idx));
                }
                Expect::AfterValue => {
                    if ch.is_ascii_whitespace() {
                        return None;
                    }
                    if ch == ',' {
                        self.pending_comma = true;
                        self.expect = match self.stack.last().copied() {
                            Some(Container::Object) => Expect::ObjKey,
                            Some(Container::Array) => Expect::ArrValueAfterComma,
                            None => return Some(self.syntax_error(byte_idx)),
                        };
                        return None;
                    }
                    if ch == '}' && self.stack.last() == Some(&Container::Object) {
                        self.stack.pop();
                        if self.stack.is_empty() {
                            return Some(self.finish_root(next_byte, next_index, live_chunk, out));
                        }
                        self.append_emitted("}", live_chunk);
                        return None;
                    }
                    if ch == ']' && self.stack.last() == Some(&Container::Array) {
                        self.stack.pop();
                        self.append_emitted("]", live_chunk);
                        return None;
                    }
                    return Some(self.syntax_error(byte_idx));
                }
            }
        }
    }

    fn emit_pending_prefix_and(&mut self, tail: &str, live_chunk: &mut String) {
        if self.pending_comma {
            self.pending_comma = false;
            self.append_emitted(",", live_chunk);
        }
        if !self.pending_key.is_empty() {
            let key = std::mem::take(&mut self.pending_key);
            self.append_emitted(&key, live_chunk);
        }
        self.append_emitted(tail, live_chunk);
    }

    fn commit_start_if_ready(
        &mut self,
        next_index: &mut usize,
        live_chunk: &mut String,
        out: &mut Vec<ToolDelta>,
    ) {
        if self.opts.buffered_only || self.started {
            return;
        }
        let idx = *next_index;
        *next_index += 1;
        self.tool_index = idx;
        self.started = true;
        self.raw_prefix.clear();
        out.push(ToolDelta::Start {
            index: idx,
            id: std::mem::take(&mut self.id),
            name: std::mem::take(&mut self.name),
        });
        if !self.staged.is_empty() {
            live_chunk.push_str(&std::mem::take(&mut self.staged));
        }
    }

    fn finish_root(
        &mut self,
        consumed: usize,
        next_index: &mut usize,
        live_chunk: &mut String,
        out: &mut Vec<ToolDelta>,
    ) -> JsonPushOutcome {
        if self.opts.buffered_only {
            self.staged.push('}');
            return JsonPushOutcome::BufferedComplete {
                consumed,
                raw: std::mem::take(&mut self.staged),
            };
        }
        if !self.started {
            self.staged.push('}');
            let idx = *next_index;
            *next_index += 1;
            self.tool_index = idx;
            self.started = true;
            self.raw_prefix.clear();
            out.push(ToolDelta::Start {
                index: idx,
                id: std::mem::take(&mut self.id),
                name: std::mem::take(&mut self.name),
            });
            out.push(ToolDelta::ArgsDelta {
                index: idx,
                delta: std::mem::take(&mut self.staged),
            });
            out.push(ToolDelta::Complete { index: idx });
            return JsonPushOutcome::Completed { consumed };
        }
        live_chunk.push('}');
        self.flush_live(live_chunk, out);
        out.push(ToolDelta::Complete {
            index: self.tool_index,
        });
        JsonPushOutcome::Completed { consumed }
    }

    fn append_emitted(&mut self, s: &str, live_chunk: &mut String) {
        if self.started {
            live_chunk.push_str(s);
        } else {
            self.staged.push_str(s);
        }
    }

    fn append_emitted_char(&mut self, ch: char, live_chunk: &mut String) {
        if self.started {
            live_chunk.push(ch);
        } else {
            self.staged.push(ch);
        }
    }

    fn flush_live(&self, live_chunk: &mut String, out: &mut Vec<ToolDelta>) {
        if self.started && !live_chunk.is_empty() {
            out.push(ToolDelta::ArgsDelta {
                index: self.tool_index,
                delta: std::mem::take(live_chunk),
            });
        }
    }

    fn syntax_error(&mut self, consumed: usize) -> JsonPushOutcome {
        if self.started {
            JsonPushOutcome::InvalidAfterStart { consumed }
        } else {
            JsonPushOutcome::InvalidBeforeStart {
                consumed,
                raw_so_far: std::mem::take(&mut self.raw_prefix),
            }
        }
    }
}

fn is_json_escape_char(ch: char) -> bool {
    matches!(ch, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u')
}

fn is_value_delimiter(ch: char) -> bool {
    ch.is_ascii_whitespace() || matches!(ch, ',' | '}' | ']')
}

fn advance_json_string_char(
    ch: char,
    escape: &mut bool,
    unicode_rem: &mut u8,
    dst: &mut String,
) -> bool {
    if *unicode_rem > 0 {
        if !ch.is_ascii_hexdigit() {
            return false;
        }
        dst.push(ch);
        *unicode_rem -= 1;
        return true;
    }
    if *escape {
        if !is_json_escape_char(ch) {
            return false;
        }
        dst.push(ch);
        *escape = false;
        if ch == 'u' {
            *unicode_rem = 4;
        }
        return true;
    }
    if ch == '\\' {
        dst.push('\\');
        *escape = true;
        return true;
    }
    if (ch as u32) < 0x20 {
        return false;
    }
    dst.push(ch);
    true
}

fn step_number_char(phase: NumPhase, ch: char) -> Option<NumPhase> {
    match phase {
        NumPhase::AfterMinus => match ch {
            '0' => Some(NumPhase::Zero),
            '1'..='9' => Some(NumPhase::Int),
            _ => None,
        },
        NumPhase::Zero => match ch {
            '.' => Some(NumPhase::DotFirst),
            'e' | 'E' => Some(NumPhase::ExpSign),
            _ => None,
        },
        NumPhase::Int => match ch {
            '0'..='9' => Some(NumPhase::Int),
            '.' => Some(NumPhase::DotFirst),
            'e' | 'E' => Some(NumPhase::ExpSign),
            _ => None,
        },
        NumPhase::DotFirst => ch.is_ascii_digit().then_some(NumPhase::Frac),
        NumPhase::Frac => match ch {
            '0'..='9' => Some(NumPhase::Frac),
            'e' | 'E' => Some(NumPhase::ExpSign),
            _ => None,
        },
        NumPhase::ExpSign => match ch {
            '+' | '-' => Some(NumPhase::ExpFirst),
            '0'..='9' => Some(NumPhase::Exp),
            _ => None,
        },
        NumPhase::ExpFirst => ch.is_ascii_digit().then_some(NumPhase::Exp),
        NumPhase::Exp => ch.is_ascii_digit().then_some(NumPhase::Exp),
    }
}

/// Result of advancing a broken-JSON frame skipper over buffered bytes.
pub(crate) enum BrokenJsonSkip {
    NeedMore { keep_tail: usize },
    ClosedAt(usize),
    HitMarkerAt(usize),
}

/// Advances balanced `{...}` skipping for a broken JSON payload, stopping on root `}` or `marker`.
pub(crate) fn scan_broken_json_skip(
    buf: &str,
    marker: &str,
    depth: &mut usize,
    in_str: &mut bool,
    escape: &mut bool,
) -> BrokenJsonSkip {
    for (idx, ch) in buf.char_indices() {
        if !*in_str && buf[idx..].starts_with(marker) {
            return BrokenJsonSkip::HitMarkerAt(idx);
        }
        if *in_str {
            if *escape {
                *escape = false;
            } else if ch == '\\' {
                *escape = true;
            } else if ch == '"' {
                *in_str = false;
            }
        } else if ch == '"' {
            *in_str = true;
        } else if ch == '{' {
            *depth += 1;
        } else if ch == '}' {
            *depth = depth.saturating_sub(1);
            if *depth == 0 {
                return BrokenJsonSkip::ClosedAt(idx + 1);
            }
        }
    }
    let keep_tail = if *in_str {
        0
    } else {
        super::reasoning::partial_tag_overlap(buf, marker)
    };
    BrokenJsonSkip::NeedMore { keep_tail }
}

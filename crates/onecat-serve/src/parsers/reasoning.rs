// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Stateful streaming reasoning parser (<think>...</think> & Inkling2).

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const THINKING_START: &str = "<thinking>";
const THINKING_END: &str = "</thinking>";
const TOOL_CALL_START: &str = "<tool_call>";

const INKLING_MODEL_THINK_START: &str = "<|message_model|><|content_thinking|>";
const INKLING_THINK_START: &str = "<|content_thinking|>";
const INKLING_TEXT_START: &str = "<|content_text|>";
const INKLING_TOOL_START: &str = "<|content_invoke_tool_json|>";
const INKLING_END_MSG: &str = "<|end_message|>";

const GEMMA4_THINK_START: &str = "<|channel>thought\n";
const GEMMA4_THINK_END: &str = "<channel|>";
const GEMMA4_TOOL_START: &str = "<|tool_call>";

const MISTRAL_THINK_START: &str = "[THINK]";
const MISTRAL_THINK_END: &str = "[/THINK]";
const MISTRAL_TOOL_START: &str = "[TOOL_CALLS]";

const MUSE_SELF_START_FULL: &str = "<|start|>assistant to=self<|message|>";
const MUSE_SELF_START_SP: &str = " to=self<|message|>";
const MUSE_SELF_START: &str = "to=self<|message|>";
const MUSE_END_EOM: &str = "<|eom|>";
const MUSE_END_EOT: &str = "<|eot|>";

/// Incremental output produced by `ReasoningStreamParser`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningDelta {
    Reasoning(String),
    Content(String),
}

/// Tag dialect for reasoning extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningStyle {
    /// Standard `<think>...</think>` (Qwen3/3.5/4, DeepSeek-R1/V4.1).
    ThinkTag { allow_implicit_tool_end: bool },
    /// Inkling2 `<|message_model|><|content_thinking|>...<|end_message|>` / `<|content_text|>`.
    Inkling,
    /// Gemma 4 `<|channel>thought\n...<channel|>`.
    Gemma4,
    /// Mistral 5 / Tekken v15 `[THINK]...[/THINK]`.
    MistralThink,
    /// Muse-Glimmer 1.5 Harmony `to=self<|message|>...<|eom|>`.
    MuseGlimmer,
    /// Pass-through (all output emitted directly as `Content`).
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Before {
        at_start: bool,
    },
    /// Seen an orphan leading `</think>` (plus up to 2 optional `\n` separators) at byte
    /// offset 0 before any visible content. Dropped once real content arrives; flushed verbatim
    /// on EOF if nothing else follows so literal `"</think>"` replies stay intact.
    AfterLeadingClose {
        strip_newlines: u8,
    },
    Inside {
        at_think_start: bool,
        implicit: bool,
        allow_thinking_end: bool,
    },
    /// Seen a closing `</thinking>` from paired `<thinking>...</thinking>` drift; absorbs up to 2
    /// newlines plus an optional redundant `</think>` with partial-tag holdback so streaming never
    /// leaks `</think>` into visible content.
    AfterThinkingEnd {
        strip_newlines: u8,
    },
    After {
        strip_newlines: u8,
    },
}

/// Returns the byte length of the longest proper suffix of `text` that matches
/// a prefix of `tag`. Always returns a valid UTF-8 char boundary offset from
/// the end of `text`.
pub fn partial_tag_overlap(text: &str, tag: &str) -> usize {
    let tb = text.as_bytes();
    let pb = tag.as_bytes();
    if tb.is_empty() || pb.len() <= 1 {
        return 0;
    }
    let max_len = tb.len().min(pb.len() - 1);
    for len in (1..=max_len).rev() {
        let start = tb.len() - len;
        if text.is_char_boundary(start) && tb[start..] == pb[..len] {
            return len;
        }
    }
    0
}

/// Returns the maximum `partial_tag_overlap` across multiple candidate markers.
pub fn max_partial_tag_overlap(text: &str, tags: &[&str]) -> usize {
    tags.iter()
        .map(|t| partial_tag_overlap(text, t))
        .max()
        .unwrap_or(0)
}

/// Stateful streaming reasoning parser that never leaks partial `<think>` / `</think>`
/// tags across arbitrary chunk boundaries (including 1-byte/1-char deltas).
pub struct ReasoningStreamParser {
    style: ReasoningStyle,
    state: State,
    buf: String,
    held_close: String,
    strip_leading_close: bool,
    leading_close_tag: &'static str,
    extra_tool_end_tags: &'static [&'static str],
}

impl ReasoningStreamParser {
    /// Creates a standard `<think>...</think>` parser.
    /// Set `implicit_thinking = true` when the rendered prompt already ended with `<think>`.
    pub fn new(implicit_thinking: bool) -> Self {
        Self::with_style(
            ReasoningStyle::ThinkTag {
                allow_implicit_tool_end: true,
            },
            implicit_thinking,
        )
    }

    pub fn with_style(style: ReasoningStyle, implicit_thinking: bool) -> Self {
        let state = match style {
            ReasoningStyle::Disabled => State::After { strip_newlines: 0 },
            _ if implicit_thinking => State::Inside {
                at_think_start: true,
                implicit: true,
                allow_thinking_end: false,
            },
            _ => State::Before { at_start: true },
        };
        Self {
            style,
            state,
            buf: String::new(),
            held_close: String::new(),
            strip_leading_close: false,
            leading_close_tag: THINK_END,
            extra_tool_end_tags: &[],
        }
    }

    /// Registers protocol-unique tool-call opening markers (e.g. DeepSeek DSML `<｜DSML｜ calls>`)
    /// that implicitly close an active reasoning block and stay preserved for the downstream
    /// tool-call parser when the model omits `</think>`.
    pub(crate) fn with_extra_tool_end_tags(mut self, tags: &'static [&'static str]) -> Self {
        self.extra_tool_end_tags = tags;
        self
    }

    /// Creates a pass-through parser for `enable_thinking=false` on `<think>`-family models
    /// that strips only a single orphan leading `</think>` at byte offset 0 when followed by
    /// visible content, while preserving lone literal `</think>`, mid-content tags, and code.
    pub(crate) fn new_disabled_strip_leading_close() -> Self {
        Self::new_disabled_strip_close_tag(THINK_END)
    }

    /// Creates a pass-through parser for `enable_thinking=false` on Mistral 5 models
    /// that strips only a single orphan leading `[/THINK]` at byte offset 0 when followed by content.
    pub(crate) fn new_disabled_strip_mistral_close() -> Self {
        Self::new_disabled_strip_close_tag(MISTRAL_THINK_END)
    }

    fn new_disabled_strip_close_tag(tag: &'static str) -> Self {
        Self {
            style: ReasoningStyle::Disabled,
            state: State::Before { at_start: true },
            buf: String::new(),
            held_close: String::new(),
            strip_leading_close: true,
            leading_close_tag: tag,
            extra_tool_end_tags: &[],
        }
    }

    /// Feeds the next text delta from the engine and returns zero or more
    /// cleanly separated `Reasoning` / `Content` chunks.
    pub fn push(&mut self, delta: &str) -> Vec<ReasoningDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        if self.style == ReasoningStyle::Disabled
            && (!self.strip_leading_close
                || (matches!(self.state, State::After { strip_newlines: 0 })
                    && self.buf.is_empty()))
        {
            return vec![ReasoningDelta::Content(delta.to_string())];
        }

        self.buf.push_str(delta);
        let mut out = Vec::new();

        loop {
            match self.state {
                State::Before { at_start } => {
                    if !self.step_before_think(at_start, &mut out) {
                        break;
                    }
                }
                State::AfterLeadingClose { strip_newlines } => {
                    if !self.step_after_leading_close(strip_newlines) {
                        break;
                    }
                }
                State::Inside {
                    at_think_start,
                    implicit,
                    allow_thinking_end,
                } => {
                    if !self.step_in_think(at_think_start, implicit, allow_thinking_end, &mut out) {
                        break;
                    }
                }
                State::AfterThinkingEnd { strip_newlines } => {
                    if !self.step_after_thinking_end(strip_newlines) {
                        break;
                    }
                }
                State::After { strip_newlines } => {
                    if !self.step_after_think(strip_newlines, &mut out) {
                        break;
                    }
                }
            }
        }

        coalesce_deltas(out)
    }

    /// Flushes any remaining buffered text when generation ends.
    pub fn finish(&mut self) -> Vec<ReasoningDelta> {
        let rem = std::mem::take(&mut self.buf);
        let held = std::mem::take(&mut self.held_close);
        match self.state {
            State::Inside { .. } => {
                if rem.is_empty() {
                    Vec::new()
                } else {
                    vec![ReasoningDelta::Reasoning(rem)]
                }
            }
            State::AfterLeadingClose { .. } => {
                let mut combined = held;
                combined.push_str(&rem);
                if combined.is_empty() {
                    Vec::new()
                } else {
                    vec![ReasoningDelta::Content(combined)]
                }
            }
            State::Before { .. } | State::AfterThinkingEnd { .. } | State::After { .. } => {
                if rem.is_empty() {
                    Vec::new()
                } else {
                    vec![ReasoningDelta::Content(rem)]
                }
            }
        }
    }

    fn start_tags(&self) -> &'static [&'static str] {
        match self.style {
            ReasoningStyle::Inkling => &[INKLING_MODEL_THINK_START, INKLING_THINK_START],
            ReasoningStyle::Gemma4 => &[GEMMA4_THINK_START],
            ReasoningStyle::MistralThink => &[MISTRAL_THINK_START],
            ReasoningStyle::MuseGlimmer => {
                &[MUSE_SELF_START_FULL, MUSE_SELF_START_SP, MUSE_SELF_START]
            }
            ReasoningStyle::ThinkTag { .. } => &[THINK_START],
            ReasoningStyle::Disabled => &[],
        }
    }

    fn end_tags(&self, implicit: bool, allow_thinking_end: bool) -> &'static [&'static str] {
        match self.style {
            ReasoningStyle::ThinkTag {
                allow_implicit_tool_end: true,
            } if implicit => {
                if allow_thinking_end {
                    &[THINK_END, THINKING_END, TOOL_CALL_START]
                } else {
                    &[THINK_END, TOOL_CALL_START]
                }
            }
            ReasoningStyle::ThinkTag { .. } => {
                if allow_thinking_end {
                    &[THINK_END, THINKING_END]
                } else {
                    &[THINK_END]
                }
            }
            ReasoningStyle::MistralThink if implicit => &[MISTRAL_THINK_END, MISTRAL_TOOL_START],
            ReasoningStyle::MistralThink => &[MISTRAL_THINK_END],
            ReasoningStyle::Inkling => &[INKLING_TEXT_START, INKLING_END_MSG, INKLING_TOOL_START],
            ReasoningStyle::Gemma4 => &[GEMMA4_THINK_END, GEMMA4_TOOL_START],
            ReasoningStyle::MuseGlimmer => &[MUSE_END_EOM, MUSE_END_EOT],
            ReasoningStyle::Disabled => &[],
        }
    }

    fn step_before_think(&mut self, at_start: bool, out: &mut Vec<ReasoningDelta>) -> bool {
        if self.style == ReasoningStyle::Disabled && self.strip_leading_close {
            let close_tag = self.leading_close_tag;
            if self.buf.starts_with(close_tag) {
                self.buf.drain(..close_tag.len());
                self.held_close.clear();
                self.held_close.push_str(close_tag);
                self.state = State::AfterLeadingClose { strip_newlines: 2 };
                return !self.buf.is_empty();
            }
            if close_tag.starts_with(&self.buf) {
                return false;
            }
            self.state = State::After { strip_newlines: 0 };
            return !self.buf.is_empty();
        }

        let starts = self.start_tags();

        if at_start {
            let trimmed_len = self.buf.len() - self.buf.trim_start().len();
            let rest = &self.buf[trimmed_len..];
            if rest.is_empty() {
                return false;
            }
            for &tag in starts {
                if rest.starts_with(tag) {
                    self.buf.drain(..trimmed_len + tag.len());
                    self.state = State::Inside {
                        at_think_start: false,
                        implicit: false,
                        allow_thinking_end: false,
                    };
                    return !self.buf.is_empty();
                }
                if tag.starts_with(rest) {
                    return false;
                }
            }
            if matches!(
                self.style,
                ReasoningStyle::ThinkTag { .. } | ReasoningStyle::MistralThink
            ) {
                let close_tag = if self.style == ReasoningStyle::MistralThink {
                    MISTRAL_THINK_END
                } else {
                    THINK_END
                };
                if trimmed_len == 0 {
                    if self.buf.starts_with(close_tag) {
                        self.buf.drain(..close_tag.len());
                        self.held_close.clear();
                        self.held_close.push_str(close_tag);
                        self.state = State::AfterLeadingClose { strip_newlines: 2 };
                        return !self.buf.is_empty();
                    }
                    if close_tag.starts_with(&self.buf) {
                        return false;
                    }
                }
                self.state = State::After { strip_newlines: 0 };
                return !self.buf.is_empty();
            }
            self.state = State::Before { at_start: false };
        }

        // Find the earliest complete start tag in buf.
        let earliest = starts
            .iter()
            .filter_map(|&tag| self.buf.find(tag).map(|pos| (pos, tag)))
            .min_by_key(|(pos, _)| *pos);

        if let Some((pos, tag)) = earliest {
            if pos > 0 {
                out.push(ReasoningDelta::Content(self.buf[..pos].to_string()));
            }
            self.buf.drain(..pos + tag.len());
            self.state = State::Inside {
                at_think_start: false,
                implicit: false,
                allow_thinking_end: false,
            };
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, starts);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ReasoningDelta::Content(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_after_leading_close(&mut self, mut strip_newlines: u8) -> bool {
        let mut consumed = 0usize;
        while strip_newlines > 0 && consumed < self.buf.len() {
            if self.buf.as_bytes()[consumed] == b'\n' {
                consumed += 1;
                strip_newlines -= 1;
            } else {
                strip_newlines = 0;
                break;
            }
        }
        if consumed > 0 {
            self.held_close.push_str(&self.buf[..consumed]);
            self.buf.drain(..consumed);
        }
        if self.buf.is_empty() {
            self.state = State::AfterLeadingClose { strip_newlines };
            return false;
        }
        self.held_close.clear();
        self.state = State::After { strip_newlines: 0 };
        true
    }

    fn step_in_think(
        &mut self,
        at_think_start: bool,
        implicit: bool,
        allow_thinking_end: bool,
        out: &mut Vec<ReasoningDelta>,
    ) -> bool {
        // Guard against models duplicating `<think>` / `[THINK]` or drifting to paired
        // `<thinking>...</thinking>` right at the start of implicit thinking.
        if at_think_start {
            if matches!(self.style, ReasoningStyle::ThinkTag { .. }) {
                let trimmed_len = self.buf.len() - self.buf.trim_start().len();
                let rest = &self.buf[trimmed_len..];
                if rest.is_empty() {
                    return false;
                }
                if rest.starts_with(THINK_START) {
                    self.buf.drain(..trimmed_len + THINK_START.len());
                    self.state = State::Inside {
                        at_think_start: false,
                        implicit: false,
                        allow_thinking_end: false,
                    };
                    return !self.buf.is_empty();
                }
                if implicit && rest.starts_with(THINKING_START) {
                    self.buf.drain(..trimmed_len + THINKING_START.len());
                    self.state = State::Inside {
                        at_think_start: false,
                        implicit: true,
                        allow_thinking_end: true,
                    };
                    return !self.buf.is_empty();
                }
                if THINK_START.starts_with(rest) || (implicit && THINKING_START.starts_with(rest)) {
                    return false;
                }
            } else if self.style == ReasoningStyle::MistralThink {
                let trimmed_len = self.buf.len() - self.buf.trim_start().len();
                let rest = &self.buf[trimmed_len..];
                if rest.is_empty() {
                    return false;
                }
                if rest.starts_with(MISTRAL_THINK_START) {
                    self.buf.drain(..trimmed_len + MISTRAL_THINK_START.len());
                    self.state = State::Inside {
                        at_think_start: false,
                        implicit: false,
                        allow_thinking_end: false,
                    };
                    return !self.buf.is_empty();
                }
                if MISTRAL_THINK_START.starts_with(rest) {
                    return false;
                }
            }
            self.state = State::Inside {
                at_think_start: false,
                implicit,
                allow_thinking_end,
            };
        }

        let end_tags = self.end_tags(implicit, allow_thinking_end);
        let earliest_end = end_tags
            .iter()
            .chain(self.extra_tool_end_tags.iter())
            .filter_map(|&tag| self.buf.find(tag).map(|pos| (pos, tag)))
            .min_by_key(|(pos, tag)| (*pos, std::cmp::Reverse(tag.len())));
        // Mistral 5 absorbs duplicate/re-emitted `[THINK]` markers inside reasoning.
        let earliest = if self.style == ReasoningStyle::MistralThink {
            match self.buf.find(MISTRAL_THINK_START) {
                Some(pos) if earliest_end.is_none_or(|(end_pos, _)| pos < end_pos) => {
                    Some((pos, MISTRAL_THINK_START))
                }
                _ => earliest_end,
            }
        } else {
            earliest_end
        };

        if let Some((pos, tag)) = earliest {
            if pos > 0 {
                out.push(ReasoningDelta::Reasoning(self.buf[..pos].to_string()));
            }
            if tag == MISTRAL_THINK_START {
                self.buf.drain(..pos + tag.len());
                return !self.buf.is_empty();
            }
            // Implicit end tags (like `<tool_call>` or DeepSeek/Inkling/Gemma4/Mistral tool start)
            // are preserved for the downstream tool parser.
            let preserve_tag = tag == TOOL_CALL_START
                || tag == INKLING_TOOL_START
                || tag == GEMMA4_TOOL_START
                || tag == MISTRAL_TOOL_START
                || self.extra_tool_end_tags.contains(&tag);
            if preserve_tag {
                self.buf.drain(..pos);
                self.state = State::After { strip_newlines: 0 };
            } else if tag == THINKING_END {
                self.buf.drain(..pos + tag.len());
                self.state = State::AfterThinkingEnd { strip_newlines: 2 };
            } else {
                self.buf.drain(..pos + tag.len());
                let strip_nl = if matches!(tag, THINK_END | GEMMA4_THINK_END | MISTRAL_THINK_END) {
                    2
                } else {
                    0
                };
                self.state = State::After {
                    strip_newlines: strip_nl,
                };
            }
            return !self.buf.is_empty();
        }

        let mut keep = max_partial_tag_overlap(&self.buf, end_tags)
            .max(max_partial_tag_overlap(&self.buf, self.extra_tool_end_tags));
        if self.style == ReasoningStyle::MistralThink {
            keep = keep.max(partial_tag_overlap(&self.buf, MISTRAL_THINK_START));
        }
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ReasoningDelta::Reasoning(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_after_thinking_end(&mut self, mut strip_newlines: u8) -> bool {
        let mut consumed = 0usize;
        while strip_newlines > 0 && consumed < self.buf.len() {
            if self.buf.as_bytes()[consumed] == b'\n' {
                consumed += 1;
                strip_newlines -= 1;
            } else {
                strip_newlines = 0;
                break;
            }
        }
        if consumed > 0 {
            self.buf.drain(..consumed);
        }
        if self.buf.is_empty() {
            self.state = State::AfterThinkingEnd { strip_newlines };
            return false;
        }
        if self.buf.starts_with(THINK_END) {
            self.buf.drain(..THINK_END.len());
            self.state = State::After { strip_newlines: 2 };
            return !self.buf.is_empty();
        }
        if THINK_END.starts_with(&self.buf) {
            self.state = State::AfterThinkingEnd { strip_newlines: 0 };
            return false;
        }
        self.state = State::After { strip_newlines: 0 };
        true
    }

    fn step_after_think(&mut self, mut strip_newlines: u8, out: &mut Vec<ReasoningDelta>) -> bool {
        let mut consumed = 0usize;
        while strip_newlines > 0 && consumed < self.buf.len() {
            if self.buf.as_bytes()[consumed] == b'\n' {
                consumed += 1;
                strip_newlines -= 1;
            } else {
                strip_newlines = 0;
                break;
            }
        }
        if consumed > 0 {
            self.buf.drain(..consumed);
        }
        self.state = State::After { strip_newlines };

        let reentry_tags: Option<(&[&str], &[&str])> = match self.style {
            ReasoningStyle::MistralThink => Some((
                &[MISTRAL_THINK_START],
                &[MISTRAL_THINK_START, MISTRAL_THINK_END],
            )),
            ReasoningStyle::MuseGlimmer => Some((&[MUSE_SELF_START_FULL], &[MUSE_SELF_START_FULL])),
            ReasoningStyle::Gemma4 => Some((
                &[GEMMA4_THINK_START, "<|channel>thought"],
                &[GEMMA4_THINK_START, "<|channel>thought"],
            )),
            ReasoningStyle::Inkling => Some((
                &[INKLING_MODEL_THINK_START, INKLING_THINK_START],
                &[INKLING_MODEL_THINK_START, INKLING_THINK_START],
            )),
            _ => None,
        };
        if let Some((start_tags, scan_tags)) = reentry_tags {
            let earliest = scan_tags
                .iter()
                .filter_map(|&tag| self.buf.find(tag).map(|pos| (pos, tag)))
                .min_by_key(|(pos, tag)| (*pos, std::cmp::Reverse(tag.len())));
            if let Some((pos, tag)) = earliest {
                // For Gemma 4, wait if "<|channel>thought" sits at buffer end so we can consume "\n".
                if self.style == ReasoningStyle::Gemma4
                    && tag == "<|channel>thought"
                    && pos + tag.len() == self.buf.len()
                {
                    if pos > 0 {
                        out.push(ReasoningDelta::Content(self.buf[..pos].to_string()));
                        self.buf.drain(..pos);
                    }
                    return false;
                }
                if pos > 0 {
                    out.push(ReasoningDelta::Content(self.buf[..pos].to_string()));
                }
                self.buf.drain(..pos + tag.len());
                if start_tags.contains(&tag) {
                    self.state = State::Inside {
                        at_think_start: false,
                        implicit: false,
                        allow_thinking_end: false,
                    };
                }
                return !self.buf.is_empty();
            }
            let keep = max_partial_tag_overlap(&self.buf, scan_tags);
            let emit_len = self.buf.len() - keep;
            if emit_len > 0 {
                out.push(ReasoningDelta::Content(self.buf[..emit_len].to_string()));
                self.buf.drain(..emit_len);
            }
            return false;
        }

        if !self.buf.is_empty() {
            let text = std::mem::take(&mut self.buf);
            out.push(ReasoningDelta::Content(text));
        }
        false
    }
}

fn coalesce_deltas(items: Vec<ReasoningDelta>) -> Vec<ReasoningDelta> {
    let mut merged: Vec<ReasoningDelta> = Vec::with_capacity(items.len());
    for item in items {
        match (merged.last_mut(), item) {
            (Some(ReasoningDelta::Reasoning(prev)), ReasoningDelta::Reasoning(next)) => {
                prev.push_str(&next);
            }
            (Some(ReasoningDelta::Content(prev)), ReasoningDelta::Content(next)) => {
                prev.push_str(&next);
            }
            (_, other) => merged.push(other),
        }
    }
    merged
}

#[cfg(test)]
#[path = "reasoning_tests.rs"]
mod tests;

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Malformed Mistral call-head, legacy-item, and call-id helpers.

use serde_json::Value;

use super::super::tool_schema::ToolParamSchemaIndex;
use super::{ARGS_TAG, CALL_ID_TAG, TOOL_CALLS_TAG};

pub(super) fn acceptable_call_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.to_ascii_lowercase().contains("placeholder")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

pub(super) fn is_tag_prefix(s: &str) -> bool {
    s.is_empty()
        || CALL_ID_TAG.starts_with(s)
        || ARGS_TAG.starts_with(s)
        || TOOL_CALLS_TAG.starts_with(s)
}

pub(super) fn malformed_tail_chars(tail: &str) -> bool {
    if tail.is_empty() || tail.len() > 128 {
        return false;
    }
    if tail.chars().any(|c| c.is_control() || c == '`') {
        return false;
    }
    tail.chars()
        .any(|c| c.is_alphanumeric() || (c as u32 > 0x7f && !c.is_whitespace()))
}

/// Tail classification when no tag terminator is present (marker-pending at finish):
/// require punctuation-bearing garble or a quote-led schema echo without whitespace.
pub(super) fn is_malformed_frame_tail(tail: &str) -> bool {
    malformed_tail_chars(tail) && (tail.starts_with('"') || !tail.chars().any(char::is_whitespace))
}

/// Tail classification before `[ARGS]`/`[CALL_ID]`: also allow one whitespace-separated
/// garbled token after the declared tool name (e.g. `read εποχcall_placeholder`), while
/// rejecting multi-word prose like `bash is only prose here.`.
pub(super) fn is_malformed_frame_tail_before_tag(tail: &str) -> bool {
    if !malformed_tail_chars(tail) {
        return false;
    }
    if tail.starts_with('"') {
        return true;
    }
    let mut words = tail.split_whitespace();
    words.next().is_some() && words.next().is_none()
}

pub(super) fn malformed_tail_call_id(tail: &str) -> Option<&str> {
    let mut start = tail.len();
    for (idx, c) in tail.char_indices().rev() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            start = idx;
        } else {
            break;
        }
    }
    let trailing = &tail[start..];
    let mut best: Option<&str> = None;
    for prefix in ["call_", "icall_"] {
        let Some(pos) = trailing.rfind(prefix) else {
            continue;
        };
        let candidate = &trailing[pos..];
        let suffix = &candidate[prefix.len()..];
        if !suffix.is_empty()
            && !suffix.eq_ignore_ascii_case("placeholder")
            && candidate.len() <= 64
            && suffix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            && best.is_none_or(|prev| candidate.len() > prev.len())
        {
            best = Some(candidate);
        }
    }
    best
}

// Some Tekken outputs substitute [ARGS] for [CALL_ID]. Only accept the
// recognizable ID form immediately followed by [ARGS] and an object. Never
// search inside an argument string or turn a missing object into an empty call.
pub(super) fn mislabeled_call_id(buf: &str) -> Option<(&str, &str)> {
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

pub(super) fn parse_legacy_call_item(item: &Value) -> Option<(String, Option<String>, String)> {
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

/// Byte offset of a bare `{...}` / `(...)` argument opener directly attached to the
/// preceding tool name (no whitespace at the name boundary).
pub(super) fn inline_frame_delimiter_byte(s: &str) -> Option<(usize, char)> {
    s.char_indices().find_map(|(i, c)| {
        let attached = i == 0 || !s[..i].chars().next_back().is_some_and(char::is_whitespace);
        ((c == '{' || c == '(') && attached).then_some((i, c))
    })
}

pub(super) fn declared_tool_prefix<'a>(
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

pub(super) fn candidate_may_be_frame_name(trimmed: &str) -> bool {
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
        return !name.is_empty() && !name.chars().any(char::is_whitespace) && is_tag_prefix(suffix);
    }
    true
}

pub(super) enum PendingDecision {
    Wait,
    Frame,
    RepeatMarker,
    Prose,
}

pub(super) fn is_frame_name(schemas: Option<&ToolParamSchemaIndex>, name: &str) -> bool {
    let name = name.trim();
    if name.is_empty() {
        return false;
    }
    if let Some(schemas) = schemas {
        return schemas.contains_tool(name);
    }
    name.len() <= 128
        && !name
            .chars()
            .any(|c| c.is_whitespace() || c == '`' || c.is_control())
}

pub(super) fn malformed_marker_starts_with_quote(
    schemas: Option<&ToolParamSchemaIndex>,
    trimmed: &str,
) -> bool {
    schemas
        .is_some_and(|s| declared_tool_prefix(s, trimmed).is_some_and(|(_, t)| t.starts_with('"')))
}

pub(super) fn is_malformed_frame_head(schemas: Option<&ToolParamSchemaIndex>, head: &str) -> bool {
    schemas.is_some_and(|s| {
        declared_tool_prefix(s, head)
            .is_some_and(|(_, t)| !t.is_empty() && is_malformed_frame_tail(t))
    })
}

pub(super) fn is_malformed_frame_head_pending(
    schemas: Option<&ToolParamSchemaIndex>,
    head: &str,
) -> bool {
    schemas.is_some_and(|s| {
        declared_tool_prefix(s, head)
            .is_some_and(|(_, t)| !t.is_empty() && is_malformed_frame_tail_before_tag(t))
    })
}

pub(super) fn resolve_frame_head(
    schemas: Option<&ToolParamSchemaIndex>,
    head: &str,
) -> (String, Option<String>) {
    let head = head.trim();
    if is_frame_name(schemas, head) {
        return (head.to_string(), None);
    }
    if let Some(s) = schemas
        && let Some((name, tail)) = declared_tool_prefix(s, head)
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

pub(super) fn inspect_pending(
    buf: &str,
    schemas: Option<&ToolParamSchemaIndex>,
) -> PendingDecision {
    debug_assert!(buf.starts_with(TOOL_CALLS_TAG));
    let trimmed = buf[TOOL_CALLS_TAG.len()..].trim_start();
    if trimmed.is_empty() || TOOL_CALLS_TAG.starts_with(trimmed) {
        return PendingDecision::Wait;
    }
    if trimmed.starts_with(TOOL_CALLS_TAG) {
        return PendingDecision::RepeatMarker;
    }
    if trimmed.starts_with('[')
        || trimmed.starts_with('{')
        || malformed_marker_starts_with_quote(schemas, trimmed)
    {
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
        if !is_frame_name(schemas, head) && !is_malformed_frame_head_pending(schemas, head) {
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
            if is_frame_name(schemas, head) || is_malformed_frame_head_pending(schemas, head) {
                PendingDecision::Frame
            } else {
                PendingDecision::Prose
            }
        }
        None => {
            if candidate_may_be_frame_name(trimmed)
                || is_malformed_frame_head_pending(schemas, trimmed)
            {
                PendingDecision::Wait
            } else {
                PendingDecision::Prose
            }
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

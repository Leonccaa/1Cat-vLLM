// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Malformed Mistral call-head, legacy-item, and call-id helpers.

use serde_json::Value;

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

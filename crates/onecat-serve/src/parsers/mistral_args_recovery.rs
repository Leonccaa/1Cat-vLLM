// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Schema-aware salvage of loose key/value parameters from malformed Mistral v15 frames.
//
// Mistral occasionally emits a valid `[TOOL_CALLS]name[ARGS]` prefix followed by
// non-JSON key/value text such as `limit placeholder="x" path="/a/b.md"}` or
// `path="/a/b.md" limit=240}`. The strict `{...}` path stays in `mistral_tools.rs`;
// this module only extracts complete, schema-declared pairs and returns a valid
// JSON object, dropping tokens it cannot interpret safely.

use std::collections::HashSet;

use serde_json::{Map, Value};

use super::super::tool_schema::{ParamTypeHint, ToolParamSchemaIndex};

enum RawValue {
    Quoted(String),
    Bare(String),
    Structured(Value),
}

pub(super) fn recover_args(
    tool_name: &str,
    payload: &str,
    schemas: Option<&ToolParamSchemaIndex>,
) -> Option<String> {
    let declared: Option<HashSet<String>> = schemas
        .and_then(|index| index.declared_param_names(tool_name))
        .map(|names| names.into_iter().collect());
    let mut out = Map::new();
    let mut pos = 0usize;
    while pos < payload.len() {
        let Some((ch, next)) = char_at(payload, pos) else {
            break;
        };
        if ch.is_whitespace() || matches!(ch, '{' | '}' | ',' | ';' | ']') {
            pos = next;
            continue;
        }
        if !matches!(ch, '"' | '\'') && !is_key_char(ch) {
            pos = next;
            continue;
        }
        let Some((key, after_key)) = parse_key(payload, pos) else {
            break;
        };
        pos = skip_ws(payload, after_key);
        let Some((sep, sep_end)) = char_at(payload, pos) else {
            break;
        };
        if sep != ':' && sep != '=' {
            // A bare token with no separator (e.g. `limit` in the garbled
            // `limit placeholder="x"` sequence). Leave `pos` at the next token.
            continue;
        }
        pos = skip_ws(payload, sep_end);
        let Some((raw, after_value)) = parse_value(payload, pos) else {
            break;
        };
        pos = after_value;
        if let Some(names) = &declared
            && !names.contains(&key)
        {
            continue;
        }
        let hint = schemas.map_or(ParamTypeHint::Any, |index| {
            index.param_hint(tool_name, &key)
        });
        if let Some(value) = coerce_value(raw, hint) {
            out.insert(key, value);
        }
    }
    if out.is_empty() {
        return None;
    }
    serde_json::to_string(&Value::Object(out)).ok()
}

fn parse_key(s: &str, pos: usize) -> Option<(String, usize)> {
    let (ch, next) = char_at(s, pos)?;
    if ch == '"' {
        return parse_double_quoted(s, pos);
    }
    if ch == '\'' {
        return parse_single_quoted(s, pos);
    }
    let mut end = next;
    for (idx, c) in s[next..].char_indices() {
        if is_key_char(c) {
            end = next + idx + c.len_utf8();
        } else {
            break;
        }
    }
    (end > pos).then(|| (s[pos..end].to_string(), end))
}

fn parse_value(s: &str, pos: usize) -> Option<(RawValue, usize)> {
    let (ch, _) = char_at(s, pos)?;
    if ch == '"' {
        let (value, end) = parse_double_quoted(s, pos)?;
        return Some((RawValue::Quoted(value), end));
    }
    if ch == '\'' {
        let (value, end) = parse_single_quoted(s, pos)?;
        return Some((RawValue::Quoted(value), end));
    }
    if ch == '{' || ch == '[' {
        let close = if ch == '{' { b'}' } else { b']' };
        let end = pos + super::find_balanced_json_end(&s[pos..], ch as u8, close)?;
        let value = serde_json::from_str::<Value>(&s[pos..end]).ok()?;
        return Some((RawValue::Structured(value), end));
    }
    let start = pos;
    let mut end = pos;
    for (idx, c) in s[pos..].char_indices() {
        if c.is_whitespace() || matches!(c, ',' | '}' | ']' | ';') {
            break;
        }
        end = pos + idx + c.len_utf8();
    }
    (end > start).then(|| (RawValue::Bare(s[start..end].to_string()), end))
}

fn coerce_value(raw: RawValue, hint: ParamTypeHint) -> Option<Value> {
    match hint {
        ParamTypeHint::String => match raw {
            RawValue::Quoted(s) | RawValue::Bare(s) => Some(Value::String(s)),
            RawValue::Structured(_) => None,
        },
        ParamTypeHint::FlexibleString { allow_null } => match raw {
            RawValue::Quoted(s) => Some(Value::String(s)),
            RawValue::Bare(s) if allow_null && s == "null" => Some(Value::Null),
            RawValue::Bare(s) => Some(Value::String(s)),
            RawValue::Structured(Value::Null) if allow_null => Some(Value::Null),
            RawValue::Structured(_) => None,
        },
        ParamTypeHint::Json(mask) => match raw {
            RawValue::Bare(s) => {
                let normalized = match s.trim() {
                    "True" | "TRUE" => "true",
                    "False" | "FALSE" => "false",
                    "None" | "NONE" | "NULL" => "null",
                    other => other,
                };
                let value = serde_json::from_str::<Value>(normalized).ok()?;
                (!value.is_string() && value_matches_json_mask(&value, mask)).then_some(value)
            }
            RawValue::Structured(value)
                if !value.is_string() && value_matches_json_mask(&value, mask) =>
            {
                Some(value)
            }
            RawValue::Quoted(_) | RawValue::Structured(_) => None,
        },
        ParamTypeHint::Any => match raw {
            RawValue::Quoted(s) => Some(Value::String(s)),
            RawValue::Bare(s) => {
                Some(serde_json::from_str::<Value>(&s).unwrap_or(Value::String(s)))
            }
            RawValue::Structured(value) => Some(value),
        },
    }
}

fn value_matches_json_mask(v: &Value, mask: u8) -> bool {
    use crate::parsers::tool_schema::{
        JSON_TYPE_ARR, JSON_TYPE_BOOL, JSON_TYPE_INT, JSON_TYPE_NULL, JSON_TYPE_NUM, JSON_TYPE_OBJ,
    };
    match v {
        Value::Bool(_) => (mask & JSON_TYPE_BOOL) != 0,
        Value::Null => (mask & JSON_TYPE_NULL) != 0,
        Value::Object(_) => (mask & JSON_TYPE_OBJ) != 0,
        Value::Array(_) => (mask & JSON_TYPE_ARR) != 0,
        Value::Number(n) => {
            (mask & JSON_TYPE_NUM) != 0
                || ((mask & JSON_TYPE_INT) != 0 && (n.is_i64() || n.is_u64()))
        }
        Value::String(_) => false,
    }
}

fn parse_double_quoted(s: &str, pos: usize) -> Option<(String, usize)> {
    let end = find_closing_quote(s, pos, '"')?;
    let value = serde_json::from_str::<String>(&s[pos..end]).ok()?;
    Some((value, end))
}

fn parse_single_quoted(s: &str, pos: usize) -> Option<(String, usize)> {
    let end = find_closing_quote(s, pos, '\'')?;
    let inner = &s[pos + 1..end - 1];
    let mut out = String::with_capacity(inner.len());
    let mut escaped = false;
    for ch in inner.chars() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else {
            out.push(ch);
        }
    }
    if escaped {
        out.push('\\');
    }
    Some((out, end))
}

fn find_closing_quote(s: &str, pos: usize, quote: char) -> Option<usize> {
    let mut escaped = false;
    for (idx, ch) in s[pos + 1..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote {
            return Some(pos + 1 + idx + ch.len_utf8());
        }
    }
    None
}

fn skip_ws(s: &str, mut pos: usize) -> usize {
    while let Some((ch, next)) = char_at(s, pos) {
        if ch.is_whitespace() {
            pos = next;
        } else {
            break;
        }
    }
    pos
}

fn char_at(s: &str, pos: usize) -> Option<(char, usize)> {
    let ch = s[pos..].chars().next()?;
    Some((ch, pos + ch.len_utf8()))
}

fn is_key_char(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.')
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unified O(n) Tagged-KV / XML incremental tool-call argument emitter.
//
// Shared across all XML / key-value tool-call dialects (Qwen3.5/Qwen4 XML, GLM, DeepSeek DSML,
// Muse-Glimmer ATEM, and future tagged-KV dialects):
// - Streams `ParamTypeHint::String`, DSML `string="true"`, non-null `FlexibleString`, and
//   `definitely_plain_string` untyped parameters live as RFC 8259 JSON-escaped `ArgsDelta`s.
// - Holds short non-string scalars (`Json(_)`) until parameter close so JSON numbers/booleans/
//   arrays/objects are formatted with exact schema fidelity.
// - Automatically buffers whole calls for `strict: true` and `oneOf`/`anyOf` union schemas,
//   validating atomically before emitting `Start` + `ArgsDelta` + `Complete`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::fmt::Write as _;

use serde_json::Value;

use super::tool_schema::{
    JSON_TYPE_ANY_NON_STR, ParamTypeHint, ToolParamSchemaIndex, format_flat_dsml_params,
    format_flat_xml_params, format_xml_param_value,
};
use super::tools::{ToolDelta, make_tool_call_id};

/// Appends RFC 8259 JSON-escaped string contents (without outer quotes).
pub(crate) fn json_escape_contents(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        push_json_escaped_char(&mut out, ch);
    }
    out
}

/// Appends a single RFC 8259 JSON-escaped character (without surrounding quotes).
#[inline]
pub(crate) fn push_json_escaped_char(out: &mut String, ch: char) {
    match ch {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\u{08}' => out.push_str("\\b"),
        '\u{0C}' => out.push_str("\\f"),
        c if (c as u32) < 0x20 => {
            let _ = write!(out, "\\u{:04x}", c as u32);
        }
        c => out.push(c),
    }
}

/// Returns `true` when `s` cannot possibly parse as a non-string JSON literal/object/array,
/// allowing untyped (`ParamTypeHint::Any`) parameters to upgrade live into streaming JSON strings.
pub(crate) fn definitely_plain_string(s: &str) -> bool {
    let trimmed = s.trim_start();
    let Some(&first) = trimmed.as_bytes().first() else {
        return false;
    };
    match first {
        b'{' | b'[' | b'"' => false,
        b't' => !("true".starts_with(trimmed) || is_keyword_followed_by_ws(trimmed, "true")),
        b'T' => {
            !("True".starts_with(trimmed)
                || "TRUE".starts_with(trimmed)
                || is_keyword_followed_by_ws(trimmed, "True")
                || is_keyword_followed_by_ws(trimmed, "TRUE"))
        }
        b'f' => !("false".starts_with(trimmed) || is_keyword_followed_by_ws(trimmed, "false")),
        b'F' => {
            !("False".starts_with(trimmed)
                || "FALSE".starts_with(trimmed)
                || is_keyword_followed_by_ws(trimmed, "False")
                || is_keyword_followed_by_ws(trimmed, "FALSE"))
        }
        b'n' => !("null".starts_with(trimmed) || is_keyword_followed_by_ws(trimmed, "null")),
        b'N' => {
            !("None".starts_with(trimmed)
                || "NULL".starts_with(trimmed)
                || is_keyword_followed_by_ws(trimmed, "None")
                || is_keyword_followed_by_ws(trimmed, "NULL"))
        }
        b'-' | b'0'..=b'9' => !trimmed.bytes().all(|b| {
            b.is_ascii_digit()
                || matches!(
                    b,
                    b'-' | b'+' | b'.' | b'e' | b'E' | b' ' | b'\t' | b'\r' | b'\n'
                )
        }),
        _ => true,
    }
}

fn definitely_flexible_string(s: &str, allow_null: bool) -> bool {
    let trimmed = s.trim_start();
    let Some(&first) = trimmed.as_bytes().first() else {
        return false;
    };
    if first == b'"' {
        return false;
    }
    if !allow_null {
        return true;
    }
    !("null".starts_with(trimmed)
        || "None".starts_with(trimmed)
        || is_keyword_followed_by_ws(trimmed, "null")
        || is_keyword_followed_by_ws(trimmed, "None"))
}

fn is_keyword_followed_by_ws(s: &str, kw: &str) -> bool {
    s.strip_prefix(kw)
        .is_some_and(|rest| rest.bytes().all(|b| b.is_ascii_whitespace()))
}

pub(crate) fn emit_param_key_prefix(
    index: usize,
    param_count: &mut usize,
    param_name: &str,
    open_quote: bool,
    out: &mut Vec<ToolDelta>,
) {
    let mut delta = String::with_capacity(param_name.len() + 5);
    if *param_count > 0 {
        delta.push(',');
    }
    *param_count += 1;
    delta.push('"');
    delta.push_str(&json_escape_contents(param_name));
    delta.push_str(if open_quote { "\":\"" } else { "\":" });
    out.push(ToolDelta::ArgsDelta { index, delta });
}

/// Closes a call whose arguments were streamed: emits `}` and `Complete`.
pub(crate) fn emit_streamed_call_close(index: usize, out: &mut Vec<ToolDelta>) {
    out.push(ToolDelta::ArgsDelta {
        index,
        delta: "}".to_string(),
    });
    out.push(ToolDelta::Complete { index });
}

/// Emits a buffered XML call after schema/union/strict validation.
pub(crate) fn emit_assembled_xml_call(
    name: String,
    raw_params: &[(String, String)],
    tool_schemas: Option<&ToolParamSchemaIndex>,
    next_index: &mut usize,
    out: &mut Vec<ToolDelta>,
) -> bool {
    if name.is_empty() {
        return false;
    }
    let args = match tool_schemas {
        Some(idx) => match idx.format_xml_call_args(&name, raw_params) {
            Ok(a) => a,
            Err(_) => return false,
        },
        None => format_flat_xml_params(raw_params, |_| ParamTypeHint::Any),
    };
    emit_validated_json_call(name, args, next_index, out)
}

/// Emits a buffered DSML call after schema/union/strict validation.
pub(crate) fn emit_assembled_dsml_call(
    name: String,
    raw_params: &[(String, String, bool)],
    tool_schemas: Option<&ToolParamSchemaIndex>,
    next_index: &mut usize,
    out: &mut Vec<ToolDelta>,
) -> bool {
    if name.is_empty() {
        return false;
    }
    let args = match tool_schemas {
        Some(idx) => match idx.format_dsml_call_args(&name, raw_params) {
            Ok(a) => a,
            Err(_) => return false,
        },
        None => format_flat_dsml_params(raw_params, |_, is_str| {
            if is_str {
                ParamTypeHint::String
            } else {
                ParamTypeHint::Json(JSON_TYPE_ANY_NON_STR)
            }
        }),
    };
    emit_validated_json_call(name, args, next_index, out)
}

fn emit_validated_json_call(
    name: String,
    args: String,
    next_index: &mut usize,
    out: &mut Vec<ToolDelta>,
) -> bool {
    if serde_json::from_str::<Value>(&args).is_err() {
        return false;
    }
    let index = *next_index;
    *next_index += 1;
    out.push(ToolDelta::Start {
        index,
        id: make_tool_call_id(),
        name,
    });
    out.push(ToolDelta::ArgsDelta { index, delta: args });
    out.push(ToolDelta::Complete { index });
    true
}

/// Coalesces adjacent `Text` and same-index `ArgsDelta` events inside a single `push()` batch.
pub(crate) fn coalesce_tool_deltas(items: Vec<ToolDelta>) -> Vec<ToolDelta> {
    let mut merged: Vec<ToolDelta> = Vec::with_capacity(items.len());
    for item in items {
        match (merged.last_mut(), item) {
            (Some(ToolDelta::Text(prev)), ToolDelta::Text(next)) => prev.push_str(&next),
            (
                Some(ToolDelta::ArgsDelta {
                    index: pi,
                    delta: pd,
                }),
                ToolDelta::ArgsDelta {
                    index: ni,
                    delta: next_delta,
                },
            ) if *pi == ni => {
                pd.push_str(&next_delta);
            }
            (_, other) => merged.push(other),
        }
    }
    merged
}

enum ActiveKvParam {
    StringStream,
    Buffered {
        key: String,
        hint: ParamTypeHint,
        explicit_string: Option<bool>,
        buf: String,
    },
}

/// Unified O(n) incremental call emitter for Tagged-KV / XML tool-call dialects.
pub(crate) struct StreamingKvCallEmitter {
    tool_name: String,
    streamed_index: Option<usize>,
    param_count: usize,
    active_param: Option<ActiveKvParam>,
    buffered_xml_params: Vec<(String, String)>,
    buffered_dsml_params: Vec<(String, String, bool)>,
    dsml_mode: bool,
}

impl StreamingKvCallEmitter {
    pub(crate) fn tool_name(&self) -> &str {
        &self.tool_name
    }

    /// Starts an XML/KV call (GLM, ATEM, Qwen XML).
    pub(crate) fn begin_xml(
        tool_name: String,
        schemas: Option<&ToolParamSchemaIndex>,
        next_index: &mut usize,
        out: &mut Vec<ToolDelta>,
    ) -> Self {
        Self::begin(tool_name, schemas, next_index, false, out)
    }

    /// Starts a DSML call (DeepSeek V4.1 / V3.2 / V4) with explicit `string="true|false"` attrs.
    pub(crate) fn begin_dsml(
        tool_name: String,
        schemas: Option<&ToolParamSchemaIndex>,
        next_index: &mut usize,
        out: &mut Vec<ToolDelta>,
    ) -> Self {
        Self::begin(tool_name, schemas, next_index, true, out)
    }

    fn begin(
        tool_name: String,
        schemas: Option<&ToolParamSchemaIndex>,
        next_index: &mut usize,
        dsml_mode: bool,
        out: &mut Vec<ToolDelta>,
    ) -> Self {
        let can_stream =
            !tool_name.is_empty() && schemas.is_none_or(|idx| idx.can_stream_tool(&tool_name));
        let streamed_index = can_stream.then(|| {
            let index = *next_index;
            *next_index += 1;
            out.push(ToolDelta::Start {
                index,
                id: make_tool_call_id(),
                name: tool_name.clone(),
            });
            out.push(ToolDelta::ArgsDelta {
                index,
                delta: "{".to_string(),
            });
            index
        });
        Self {
            tool_name,
            streamed_index,
            param_count: 0,
            active_param: None,
            buffered_xml_params: Vec::new(),
            buffered_dsml_params: Vec::new(),
            dsml_mode,
        }
    }

    pub(crate) fn begin_param(
        &mut self,
        key: String,
        explicit_string: Option<bool>,
        schemas: Option<&ToolParamSchemaIndex>,
        out: &mut Vec<ToolDelta>,
    ) {
        if self.active_param.is_some() {
            self.end_param(out);
        }
        let schema_hint = schemas.map_or(ParamTypeHint::Any, |idx| {
            idx.param_hint(&self.tool_name, &key)
        });
        let hint = match (schema_hint, explicit_string) {
            (ParamTypeHint::Any, Some(true))
            | (ParamTypeHint::FlexibleString { .. }, Some(true)) => ParamTypeHint::String,
            (ParamTypeHint::Any, Some(false)) => ParamTypeHint::Json(JSON_TYPE_ANY_NON_STR),
            (other, _) => other,
        };
        if let Some(index) = self.streamed_index
            && hint == ParamTypeHint::String
        {
            emit_param_key_prefix(index, &mut self.param_count, &key, true, out);
            self.active_param = Some(ActiveKvParam::StringStream);
        } else {
            self.active_param = Some(ActiveKvParam::Buffered {
                key,
                hint,
                explicit_string,
                buf: String::new(),
            });
        }
    }

    pub(crate) fn push_param_chunk(&mut self, chunk: &str, out: &mut Vec<ToolDelta>) {
        if chunk.is_empty() {
            return;
        }
        let Some(active) = self.active_param.as_mut() else {
            return;
        };
        match active {
            ActiveKvParam::StringStream => {
                if let Some(index) = self.streamed_index {
                    let delta = json_escape_contents(chunk);
                    if !delta.is_empty() {
                        out.push(ToolDelta::ArgsDelta { index, delta });
                    }
                }
            }
            ActiveKvParam::Buffered { key, hint, buf, .. } => {
                buf.push_str(chunk);
                let Some(index) = self.streamed_index else {
                    return;
                };
                let should_upgrade = match *hint {
                    ParamTypeHint::Any => definitely_plain_string(buf),
                    ParamTypeHint::FlexibleString { allow_null } => {
                        definitely_flexible_string(buf, allow_null)
                    }
                    _ => false,
                };
                if should_upgrade {
                    let key_owned = std::mem::take(key);
                    let buffered = std::mem::take(buf);
                    emit_param_key_prefix(index, &mut self.param_count, &key_owned, true, out);
                    let escaped = json_escape_contents(&buffered);
                    if !escaped.is_empty() {
                        out.push(ToolDelta::ArgsDelta {
                            index,
                            delta: escaped,
                        });
                    }
                    self.active_param = Some(ActiveKvParam::StringStream);
                }
            }
        }
    }

    pub(crate) fn end_param(&mut self, out: &mut Vec<ToolDelta>) {
        let Some(active) = self.active_param.take() else {
            return;
        };
        match active {
            ActiveKvParam::StringStream => {
                if let Some(index) = self.streamed_index {
                    out.push(ToolDelta::ArgsDelta {
                        index,
                        delta: "\"".to_string(),
                    });
                }
            }
            ActiveKvParam::Buffered {
                key,
                hint,
                explicit_string,
                buf,
            } => {
                if let Some(index) = self.streamed_index {
                    emit_param_key_prefix(index, &mut self.param_count, &key, false, out);
                    out.push(ToolDelta::ArgsDelta {
                        index,
                        delta: format_xml_param_value(&buf, hint),
                    });
                } else if self.dsml_mode {
                    self.buffered_dsml_params
                        .push((key, buf, explicit_string.unwrap_or(false)));
                } else {
                    self.buffered_xml_params.push((key, buf));
                }
            }
        }
    }

    pub(crate) fn finish_call(
        mut self,
        schemas: Option<&ToolParamSchemaIndex>,
        next_index: &mut usize,
        out: &mut Vec<ToolDelta>,
    ) -> bool {
        if self.active_param.is_some() {
            self.end_param(out);
        }
        if let Some(index) = self.streamed_index {
            emit_streamed_call_close(index, out);
            return true;
        }
        if self.dsml_mode {
            emit_assembled_dsml_call(
                self.tool_name,
                &self.buffered_dsml_params,
                schemas,
                next_index,
                out,
            )
        } else {
            emit_assembled_xml_call(
                self.tool_name,
                &self.buffered_xml_params,
                schemas,
                next_index,
                out,
            )
        }
    }
}

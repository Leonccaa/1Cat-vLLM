// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Control tokens that stay ordinary text when a user or a tool writes them, so that they neither
//! split roles, end a turn nor stand for a picture that is not there. Which they are comes from the
//! served model's tokenizer.

use std::borrow::Cow;

use serde_json::Value;

use crate::chat_template::{RenderOptions, TemplateMessage};
use crate::text_scan::TokenIndex;
use crate::vision_input::vision_expand::{
    CTRL_ESC_CLOSE, CTRL_ESC_LITERAL, CTRL_ESC_OPEN, CTRL_ESC_PREFIX, MEDIA_SPECIAL_TOKENS,
};

/// The control tokens of one served model.
#[derive(Debug, Clone, Default)]
pub(crate) struct ControlTokens(TokenIndex);

/// A token the tokenizer declares special, or one delimited by pipes: DeepSeek adds
/// `<｜User｜>` without the flag. Other added tokens (`<think>`, `<tool_call>`) are markup a user
/// may well mean.
fn is_control(token: &str, special: bool) -> bool {
    special
        || ["<|", "<\u{ff5c}"].iter().any(|p| token.starts_with(p))
        || ["|>", "\u{ff5c}>"].iter().any(|s| token.ends_with(s))
}

#[inline]
fn escape_ctrl_prefix_in_string(s: &mut String) {
    if s.contains(CTRL_ESC_PREFIX) {
        *s = s.replace(CTRL_ESC_PREFIX, CTRL_ESC_LITERAL);
    }
}

#[inline]
fn opt_contains_ctrl_esc(s: Option<&str>) -> bool {
    s.is_some_and(|v| v.contains(CTRL_ESC_PREFIX))
}

fn json_contains_ctrl_esc(val: &Value) -> bool {
    match val {
        Value::String(s) => s.contains(CTRL_ESC_PREFIX),
        Value::Array(arr) => arr.iter().any(json_contains_ctrl_esc),
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| k.contains(CTRL_ESC_PREFIX) || json_contains_ctrl_esc(v)),
        _ => false,
    }
}

pub(crate) fn escape_ctrl_prefix_in_json(val: &mut Value) {
    match val {
        Value::String(s) => escape_ctrl_prefix_in_string(s),
        Value::Array(arr) => {
            for item in arr {
                escape_ctrl_prefix_in_json(item);
            }
        }
        Value::Object(map) => {
            if map.keys().any(|k| k.contains(CTRL_ESC_PREFIX)) {
                let old = std::mem::take(map);
                for (mut k, mut v) in old {
                    escape_ctrl_prefix_in_string(&mut k);
                    escape_ctrl_prefix_in_json(&mut v);
                    map.insert(k, v);
                }
            } else {
                for v in map.values_mut() {
                    escape_ctrl_prefix_in_json(v);
                }
            }
        }
        _ => {}
    }
}

pub(crate) fn opts_contain_ctrl_esc(opts: &RenderOptions<'_>) -> bool {
    opts.tools
        .is_some_and(|t| t.iter().any(json_contains_ctrl_esc))
        || opts
            .extra_kwargs
            .is_some_and(|m| m.values().any(json_contains_ctrl_esc))
}

fn message_contains_ctrl_esc(m: &TemplateMessage) -> bool {
    m.content.contains(CTRL_ESC_PREFIX)
        || opt_contains_ctrl_esc(m.name.as_deref())
        || opt_contains_ctrl_esc(m.tool_call_id.as_deref())
        || opt_contains_ctrl_esc(m.reasoning_content.as_deref())
        || m.tool_calls.as_ref().is_some_and(|calls| {
            calls.iter().any(|tc| {
                tc.id.contains(CTRL_ESC_PREFIX)
                    || tc.kind.contains(CTRL_ESC_PREFIX)
                    || tc.function.name.contains(CTRL_ESC_PREFIX)
                    || json_contains_ctrl_esc(&tc.function.arguments)
            })
        })
}

impl ControlTokens {
    /// From the tokenizer's added tokens `(text, special)`. Media placeholders are not among them:
    /// a literal copy of one is handled where the prompt is tokenized.
    pub fn new(added: &[(String, bool)]) -> Self {
        let mut index = TokenIndex::default();
        for (token, special) in added {
            // The scanner of `text_scan` looks at `<` and `[` only.
            if token.len() > 1
                && token.starts_with(['<', '['])
                && is_control(token, *special)
                && !MEDIA_SPECIAL_TOKENS.contains(&token.as_str())
            {
                index.insert(token);
            }
        }
        Self(index)
    }

    fn concerns(msg: &TemplateMessage) -> bool {
        matches!(msg.role.as_str(), "user" | "tool")
    }

    pub fn found_in(&self, messages: &[TemplateMessage]) -> bool {
        messages.iter().any(|m| {
            message_contains_ctrl_esc(m)
                || (Self::concerns(m) && self.0.find_first(&m.content).is_some())
        })
    }

    /// Escapes internal `CTRL_ESC_PREFIX` sentinels across ALL roles and string fields so user,
    /// system, developer, assistant, or tool metadata can never forge an unclosed `CTRL_ESC_OPEN`
    /// span; wraps model control tokens strictly in `user` and `tool` `content`.
    pub fn escape_in_place(&self, messages: &mut [TemplateMessage]) {
        for msg in messages.iter_mut() {
            if let Some(ref mut name) = msg.name {
                escape_ctrl_prefix_in_string(name);
            }
            if let Some(ref mut tcid) = msg.tool_call_id {
                escape_ctrl_prefix_in_string(tcid);
            }
            if let Some(ref mut rc) = msg.reasoning_content {
                escape_ctrl_prefix_in_string(rc);
            }
            if let Some(ref mut calls) = msg.tool_calls {
                for tc in calls {
                    escape_ctrl_prefix_in_string(&mut tc.id);
                    escape_ctrl_prefix_in_string(&mut tc.kind);
                    escape_ctrl_prefix_in_string(&mut tc.function.name);
                    escape_ctrl_prefix_in_json(&mut tc.function.arguments);
                }
            }
            if !Self::concerns(msg) {
                escape_ctrl_prefix_in_string(&mut msg.content);
                continue;
            }
            let has_prefix = msg.content.contains(CTRL_ESC_PREFIX);
            let has_ctrl = self.0.find_first(&msg.content).is_some();
            if !has_prefix && !has_ctrl {
                continue;
            }
            let base = if has_prefix {
                Cow::Owned(msg.content.replace(CTRL_ESC_PREFIX, CTRL_ESC_LITERAL))
            } else {
                Cow::Borrowed(msg.content.as_str())
            };
            if !has_ctrl {
                msg.content = base.into_owned();
                continue;
            }
            let mut out = String::with_capacity(base.len() + 16);
            let mut rest = base.as_ref();
            while let Some((pos, tok)) = self.0.find_first(rest) {
                out.push_str(&rest[..pos]);
                out.push_str(CTRL_ESC_OPEN);
                out.push_str(tok);
                out.push_str(CTRL_ESC_CLOSE);
                rest = &rest[pos + tok.len()..];
            }
            out.push_str(rest);
            msg.content = out;
        }
    }
}

#[cfg(test)]
#[path = "control_tokens_tests.rs"]
mod tests;

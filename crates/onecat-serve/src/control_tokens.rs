// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Control tokens that stay ordinary text when a user or a tool writes them, so that they neither
//! split roles, end a turn nor stand for a picture that is not there. Which they are comes from the
//! served model's tokenizer.

use std::borrow::Cow;

use crate::chat_template::TemplateMessage;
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

    fn occurs_in(&self, content: &str) -> bool {
        content.contains(CTRL_ESC_PREFIX) || self.0.find_first(content).is_some()
    }

    pub fn found_in(&self, messages: &[TemplateMessage]) -> bool {
        messages
            .iter()
            .any(|m| Self::concerns(m) && self.occurs_in(&m.content))
    }

    /// Wraps every control token of user and tool text in the escape that
    /// `encode_rendered_text_safe_with` tokenizes as ordinary text.
    pub fn escape_in_place(&self, messages: &mut [TemplateMessage]) {
        for msg in messages.iter_mut().filter(|m| Self::concerns(m)) {
            if !self.occurs_in(&msg.content) {
                continue;
            }
            let base = if msg.content.contains(CTRL_ESC_PREFIX) {
                Cow::Owned(msg.content.replace(CTRL_ESC_PREFIX, CTRL_ESC_LITERAL))
            } else {
                Cow::Borrowed(msg.content.as_str())
            };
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

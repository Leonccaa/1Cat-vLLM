// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Where the open turn of a chat prompt starts: everything before it comes back unchanged in the next
//! prompt of the chat, so the engine keeps its recurrent state there (`SamplingParams::turn_start`).
//!
//! The chat template decides which text belongs to finished messages. The prompt is therefore rendered
//! a second time with another message in place of the open turn; what both texts share is the answer.

use anyhow::Context;
use onecat_engine::TurnStart;

use crate::ServeState;
use crate::chat_prompt::{EncodedChatPrompt, RenderedChat};
use crate::chat_template::{ChatTemplateRenderer, RenderOptions, RenderedPrompt, TemplateMessage};
use crate::vision_input::vision_expand::{
    encode_rendered_text_safe, split_media_placeholders, unescape_literal_media_placeholders,
};

/// Index of the first message after the last finished answer. An assistant message with tool calls is
/// no finished answer. Before the first answer the open turn starts after the system prompt.
fn open_turn(messages: &[TemplateMessage]) -> usize {
    let calls_tools = |m: &TemplateMessage| m.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
    messages
        .iter()
        .rposition(|m| m.role == "assistant" && !calls_tools(m))
        .map_or_else(
            || {
                messages
                    .iter()
                    .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
                    .count()
            },
            |last_answer| last_answer + 1,
        )
}

/// Whether the open turn follows an answer, and not only a system prompt that chats can share.
fn follows_answer(messages: &[TemplateMessage]) -> bool {
    messages[..open_turn(messages)]
        .last()
        .is_some_and(|m| m.role == "assistant")
}

/// The leading part of `rendered` that does not depend on the open turn.
fn text_before_open_turn<'a>(
    renderer: &ChatTemplateRenderer,
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
    rendered: &'a RenderedPrompt,
) -> Option<&'a str> {
    let start = open_turn(messages);
    if start == messages.len() {
        return None;
    }
    let mut other = messages[..start].to_vec();
    other.push(TemplateMessage::simple("user", ""));
    // The probe is the server's own conversation: a template that refuses it says nothing about
    // the request, which then resumes at any block like one without a finished part.
    let other = renderer
        .render_with_image_count(&other, opts, rendered.image_count)
        .inspect_err(|error| tracing::warn!(%error, "no turn start for this chat"))
        .ok()?
        .text;
    let shared: usize = rendered
        .text
        .chars()
        .zip(other.chars())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len_utf8())
        .sum();
    (shared > 0).then(|| rendered.text.get(..shared)).flatten()
}

/// How many tokens of `prompt` stand for `text`, a leading part of its rendered text. The text holds one
/// placeholder per media item where the prompt holds the whole item, up to `media_ends`; everything
/// up to the last of them in `text` is therefore known, and only the text behind it is encoded.
fn count_leading_tokens(
    text: &str,
    prompt: &[i32],
    media_ends: &[usize],
    encode: impl Fn(&str) -> anyhow::Result<Vec<i32>>,
) -> anyhow::Result<usize> {
    // Without media a placeholder is text somebody typed.
    if media_ends.is_empty() {
        return Ok(common_prefix(&encode(text)?, prompt));
    }
    let segments = split_media_placeholders(text);
    let (tail, items) = segments
        .split_last()
        .context("the split of a text left no segment")?;
    let known = match items.len() {
        0 => 0,
        items => *media_ends
            .get(items - 1)
            .with_context(|| format!("the prompt holds no media item {items}"))?,
    };
    let behind = prompt
        .get(known..)
        .with_context(|| format!("media item ends behind the {} prompt tokens", prompt.len()))?;
    let tail = unescape_literal_media_placeholders(tail);
    Ok(known + common_prefix(&encode(&tail)?, behind))
}

/// Where the open turn of `prompt` starts; `None` for models without a recurrent prefix state, which
/// resume a prompt at any block.
pub(crate) fn find_turn_start(
    state: &ServeState,
    chat: &RenderedChat<'_>,
    opts: &RenderOptions<'_>,
    prompt: &EncodedChatPrompt,
) -> anyhow::Result<Option<TurnStart>> {
    let plan = state.engine.plan();
    if !plan.enable_prefix_cache || !plan.prefix_state.kind.has_prefix_state() {
        return Ok(None);
    }
    let renderer = &state.chat_renderer;
    let Some(text) = text_before_open_turn(renderer, chat.messages, opts, chat.rendered) else {
        return Ok(None);
    };
    // The text of a prompt with media is encoded without the family's prompt format.
    let format = prompt.media_ends.is_empty();
    let encode = |s: &str| encode_rendered_text_safe(&state.engine, s, format);
    let tokens = count_leading_tokens(text, &prompt.prompt_tokens, &prompt.media_ends, encode)?;
    Ok(Some(TurnStart {
        tokens,
        after_answer: follows_answer(chat.messages),
    }))
}

/// The cut can fall into a token of the whole prompt, so only equal tokens count.
fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
#[path = "turn_start_tests.rs"]
mod tests;

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Anthropic Tool Search `tool_reference` content-block handling.

use crate::vision_input::vision_expand::escape_literal_media_placeholders;

/// Formats an Anthropic Tool Search `tool_reference` block as a stable visible text marker.
/// Official payloads use `tool_name`; some compatible clients use `name` or `id`. A missing
/// identifier still produces a marker rather than rejecting the whole conversation.
pub fn tool_reference_text(
    tool_name: Option<&str>,
    name: Option<&str>,
    id: Option<&str>,
) -> String {
    match [tool_name, name, id]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
    {
        Some(name) => format!("[tool_reference: {name}]"),
        None => "[tool_reference]".to_string(),
    }
}

/// Appends a `tool_reference` marker to already-collected text, keeping the same
/// line separation and media-placeholder escaping as other text-like blocks.
pub fn append_tool_reference(
    text: &mut String,
    tool_name: Option<&str>,
    name: Option<&str>,
    id: Option<&str>,
) {
    let label = tool_reference_text(tool_name, name, id);
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(&escape_literal_media_placeholders(&label));
}

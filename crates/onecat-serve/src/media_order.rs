// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The order in which a chat template prints the media of a conversation. A template may arrange
// messages by rules of its own (tool results sorted by call id), so the order is not predicted
// but read back from the rendered text: every placeholder carries the index of its message
// through the rendering, and the pictures are then laid out in the order of the placeholders.
// A template that prints the placeholders of a message more or less often than the message holds
// them is refused: the pictures could no longer be told apart by their position.

use crate::chat_template::{TemplateMessage, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER};
use crate::vision_input::AUDIO_PLACEHOLDER;

const PLACEHOLDERS: [&str; 3] = [VISION_PLACEHOLDER, VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER];

/// Printable ASCII, so that a template which escapes the rest (`tojson(ensure_ascii=true)`) leaves
/// it readable. Only a tag right behind a placeholder is one of ours.
fn tag(index: usize) -> String {
    format!("#{index}#")
}

pub(crate) fn carries_media(message: &TemplateMessage) -> bool {
    !message.media.is_empty() || !message.images.is_empty()
}

/// Puts the tag of its message behind every placeholder of the messages that carry media.
pub(crate) fn tag_media_placeholders(messages: &mut [TemplateMessage]) {
    for (index, message) in messages.iter_mut().enumerate() {
        if carries_media(message) {
            let tag = tag(index);
            for placeholder in PLACEHOLDERS {
                message.content = message
                    .content
                    .replace(placeholder, &format!("{placeholder}{tag}"));
            }
        }
    }
}

/// Removes the tags from `rendered` and returns the indices of the media messages in the order
/// their placeholders appear. A media message without a placeholder is listed too: its media stay
/// counted, so the expansion reports the mismatch.
pub(crate) fn take_media_order(
    mut rendered: String,
    messages: &[TemplateMessage],
) -> Result<(String, Vec<usize>), String> {
    let mut found = Vec::new();
    // The bytes of our tags, all located in the text as it came: taking the tags of one message
    // out first can join a placeholder with a "#3#" of the user's own into the tag of another.
    let mut tags = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if !carries_media(message) {
            continue;
        }
        let tag = tag(index);
        let mut held = 0;
        let mut printed = Vec::new();
        for placeholder in PLACEHOLDERS {
            held += message.content.matches(placeholder).count();
            let tagged = format!("{placeholder}{tag}");
            printed.extend(
                rendered
                    .match_indices(&tagged)
                    .map(|(at, _)| at + placeholder.len()..at + tagged.len()),
            );
        }
        if printed.len() != held {
            return Err(format!(
                "the chat template printed {} media placeholders for message {index}, \
                 which holds {held}",
                printed.len()
            ));
        }
        found.push((printed.iter().map(|range| range.start).min(), index));
        tags.append(&mut printed);
    }
    found.sort_unstable();
    // From the back, so that the ranges further ahead stay where they are.
    tags.sort_unstable_by_key(|range| range.start);
    for range in tags.into_iter().rev() {
        rendered.replace_range(range, "");
    }
    Ok((
        rendered,
        found.into_iter().map(|(_, index)| index).collect(),
    ))
}

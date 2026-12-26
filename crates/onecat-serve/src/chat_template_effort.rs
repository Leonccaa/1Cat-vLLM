// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! The `reasoning_effort` values the server itself reads as "thinking off", and which of them a
//! checkpoint's template knows.

use std::collections::HashSet;

/// Whether the server reads this `reasoning_effort` as "thinking off".
pub(crate) fn turns_thinking_off(effort: &str) -> bool {
    effort.eq_ignore_ascii_case("none") || effort.eq_ignore_ascii_case("off")
}

/// The thinking-off values `template` spells as a string literal in its code, so that it can
/// compare `reasoning_effort` against them. Plain text and comments do not count.
pub(super) fn known_off_efforts(template: &str) -> HashSet<String> {
    let mut known = HashSet::new();
    let mut rest = template;
    while let Some((_, after_brace)) = rest.split_once('{') {
        rest = match after_brace.chars().next() {
            Some('#') => after_brace[1..]
                .split_once("#}")
                .map_or("", |(_, tail)| tail),
            Some('{') => scan_tag(&after_brace[1..], "}}", &mut known),
            Some('%') => scan_tag(&after_brace[1..], "%}", &mut known),
            _ => after_brace,
        };
    }
    known
}

/// Collects the matching string literals of one tag and returns what follows its `end` mark.
fn scan_tag<'a>(tag: &'a str, end: &str, known: &mut HashSet<String>) -> &'a str {
    let mut depth = 0usize;
    let mut chars = tag.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '\'' | '"' => {
                let mut literal = String::new();
                while let Some((_, inner)) = chars.next() {
                    match inner {
                        '\\' => literal.extend(chars.next().map(|(_, escaped)| escaped)),
                        _ if inner == c => break,
                        _ => literal.push(inner),
                    }
                }
                if turns_thinking_off(&literal) {
                    known.insert(literal);
                }
            }
            _ if depth == 0 && tag[at..].starts_with(end) => return &tag[at + end.len()..],
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    ""
}

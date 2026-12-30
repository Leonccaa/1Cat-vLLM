// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! The `reasoning_effort` values the server itself reads as "thinking off", and which efforts a
//! checkpoint's template knows.

use std::collections::HashSet;

/// Whether the server reads this `reasoning_effort` as "thinking off".
pub(crate) fn turns_thinking_off(effort: &str) -> bool {
    effort.eq_ignore_ascii_case("none") || effort.eq_ignore_ascii_case("off")
}

/// The thinking-off values `template` spells as a string literal in its code, so that it can
/// compare `reasoning_effort` against them.
pub(super) fn known_off_efforts(template: &str) -> HashSet<String> {
    let mut literals = code_literals(template);
    literals.retain(|literal| turns_thinking_off(literal));
    literals
}

/// Whether a template knows the efforts `low` and `high` only and has no switch for thinking, as
/// the ones of GLM-5.3 and GLM-5.4: it takes any other effort for its highest.
pub(super) fn knows_low_and_high_only(template: &str) -> bool {
    if !template.contains("reasoning_effort") || template.contains("enable_thinking") {
        return false;
    }
    let literals = code_literals(template);
    literals.contains("low")
        && literals.contains("high")
        && !["medium", "minimal", "none", "off"]
            .iter()
            .any(|effort| literals.contains(*effort))
}

/// The string literals of the code of `template`. Plain text and comments do not count.
fn code_literals(template: &str) -> HashSet<String> {
    let mut literals = HashSet::new();
    let mut rest = template;
    while let Some((_, after_brace)) = rest.split_once('{') {
        rest = match after_brace.chars().next() {
            Some('#') => after_brace[1..]
                .split_once("#}")
                .map_or("", |(_, tail)| tail),
            Some('{') => scan_tag(&after_brace[1..], "}}", &mut literals),
            Some('%') => scan_tag(&after_brace[1..], "%}", &mut literals),
            _ => after_brace,
        };
    }
    literals
}

/// Collects the string literals of one tag and returns what follows its `end` mark.
fn scan_tag<'a>(tag: &'a str, end: &str, literals: &mut HashSet<String>) -> &'a str {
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
                literals.insert(literal);
            }
            _ if depth == 0 && tag[at..].starts_with(end) => return &tag[at + end.len()..],
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    ""
}

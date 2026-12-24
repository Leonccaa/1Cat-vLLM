// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Looks for several control tokens in one pass over a prompt.
//!
//! An agent sends its whole conversation with every turn, megabytes of it, and a search per token
//! reads all of it once per token. Every token looked for here starts with `<` or `[`.

use memchr::{memchr2_iter, memrchr2_iter};

/// The longest of `tokens` that `rest` starts with.
fn longest_at<'a>(rest: &[u8], tokens: &[&'a str]) -> Option<&'a str> {
    let second = *rest.get(1)?;
    let starts = |t: &&'a str| t.as_bytes()[1] == second && rest.starts_with(t.as_bytes());
    tokens
        .iter()
        .copied()
        .filter(starts)
        .max_by_key(|t| t.len())
}

/// The first place where one of `tokens` starts, and the longest one that does.
pub(crate) fn find_first<'a>(text: &str, tokens: &[&'a str]) -> Option<(usize, &'a str)> {
    let bytes = text.as_bytes();
    memchr2_iter(b'<', b'[', bytes)
        .find_map(|pos| longest_at(&bytes[pos..], tokens).map(|t| (pos, t)))
}

/// The last place where one of `tokens` starts.
pub(crate) fn find_last(text: &str, tokens: &[&str]) -> Option<usize> {
    let bytes = text.as_bytes();
    memrchr2_iter(b'<', b'[', bytes).find(|&pos| longest_at(&bytes[pos..], tokens).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENS: &[&str] = &["<|a|>", "<|a|>b", "[A]", "[/A]", "<é|"];

    /// Texts made of whole tokens, parts of them and other text.
    fn texts() -> impl Iterator<Item = String> {
        let parts = [
            "<|a|>", "<|a|>b", "[A]", "[/A]", "<é|", "<", "[", "<|", "|>", "/A]", "é", "x ", "]\n",
        ];
        let mut seed = 1u64;
        (0..2000).map(move |i| {
            (0..i % 9)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    parts[(seed >> 33) as usize % parts.len()]
                })
                .collect()
        })
    }

    #[test]
    fn finds_what_a_search_per_token_finds() {
        for text in texts() {
            let first = TOKENS
                .iter()
                .filter_map(|t| text.find(t).map(|pos| (pos, *t)))
                .min_by_key(|&(pos, t)| (pos, usize::MAX - t.len()));
            assert_eq!(find_first(&text, TOKENS), first, "{text:?}");
            let last = TOKENS.iter().filter_map(|t| text.rfind(t)).max();
            assert_eq!(find_last(&text, TOKENS), last, "{text:?}");
        }
    }
}

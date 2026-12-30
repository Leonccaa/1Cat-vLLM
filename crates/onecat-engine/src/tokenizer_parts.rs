// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which normalizers and patterns give the ids of a text when it is tokenized in parts.

/// Whether `pattern` is one of GPT-4's family: a match that holds a line break ends with the last one of
/// its run, or a slash behind it, and the line that follows is no part of it and does not change it.
/// (In GPT-2's pattern it does: there the last line break before a word is a match of its own.)
pub(crate) fn line_breaks_end_matches(pattern: &str) -> bool {
    let pattern = blanks_as_escapes(pattern);
    let Some(words) = pattern.strip_suffix(r"|\s*[\r\n]+|\s+(?!\S)|\s+") else {
        return false;
    };
    // The character before a word, which is no line break, and punctuation with the line breaks behind.
    let mut rest = words.to_string();
    for harmless in [
        r"[^\r\n\p{L}\p{N}]?",
        r"[^\s\p{L}\p{N}]+[\r\n]*",
        r"[^\s\p{L}\p{N}]+[\r\n/]*",
        r"[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
        // DeepSeek's: the same with classes of their own, and a word behind one of these.
        r"[^\r\n\p{L}\p{P}\p{S}]?",
        r"[\p{P}\p{S}]+[\r\n]*",
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]"##,
    ] {
        rest = rest.replace(harmless, "");
    }
    takes_no_blank(&rest)
}

/// Some files have a line break itself in a pattern, others the escape for it.
fn blanks_as_escapes(pattern: &str) -> String {
    pattern
        .replace('\r', r"\r")
        .replace('\n', r"\n")
        .replace('\t', r"\s")
}

/// Whether nothing in `pattern` takes white space but for a space that stands in it, or anything at all.
fn takes_no_blank(pattern: &str) -> bool {
    let blank = [
        r"\s", r"\S", r"\r", r"\n", r"\w", r"\W", r"\D", r"\P", "[^", ".",
    ];
    blank.iter().all(|x| !pattern.contains(x))
}

/// Whether a normalizer is a pure identity transform (`null` or a `Sequence` of empty/identity
/// normalizers, as in DeepSeek-V3/V4.1 where added tokens carry `normalized: true`).
pub(crate) fn is_identity_normalizer(normalizer: &serde_json::Value) -> bool {
    normalizer.is_null()
        || (normalizer["type"] == "Sequence"
            && normalizer["normalizers"]
                .as_array()
                .is_some_and(|all| all.iter().all(is_identity_normalizer)))
}

/// Whether a normalizer gives the same text for parts as for the whole: none, NFC, or a list of such ones,
/// which is empty in DeepSeek's tokenizers.
pub(crate) fn normalizes_parts_alike(normalizer: &serde_json::Value) -> bool {
    normalizer.is_null()
        || normalizer["type"] == "NFC"
        || (normalizer["type"] == "Sequence"
            && normalizer["normalizers"]
                .as_array()
                .is_some_and(|all| all.iter().all(normalizes_parts_alike)))
}

/// Whether `pattern` cuts out only what holds no white space.
pub(crate) fn cuts_out_no_blank(pattern: &str) -> bool {
    !pattern.contains(' ') && takes_no_blank(&blanks_as_escapes(pattern))
}

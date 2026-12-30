// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

/// A small byte-level BPE tokenizer with the flags chat models use for their special tokens. White
/// space merges with white space, so its ids show where the pre-tokenizer cut.
fn hf(normalizer: &str, pre_tokenizer: &str, flags: &str) -> OnecatTokenizer {
    let mut vocab: Vec<String> = (33u8..=126)
        .map(|b| (b as char).to_string())
        .chain(["Ġ".to_string(), "Ċ".to_string()])
        .collect();
    vocab.extend(["he", "ll", "hell", "Ġw", "or"].map(String::from));
    vocab.extend(["ĊĊ", "ĠĊ", "ĊĠ", "ĠĠ", "!Ċ", "/Ċ", "Ċ/", "Ċ#", "Ċz"].map(String::from));
    let entries: serde_json::Map<String, serde_json::Value> = vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i.into()))
        .collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,
        "added_tokens":[
          {{"id":200,"content":"<|a|>","special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false}},
          {{"id":201,"content":"<|a|>x","special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false}},
          {{"id":202,"content":"<think>","special":false,{flags}}}],
        "normalizer":{normalizer},"pre_tokenizer":{pre_tokenizer},"post_processor":null,"decoder":null,
        "model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,
          "end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":{},
          "merges":["h e","l l","he ll","Ġ w","o r","Ċ Ċ","Ġ Ċ","Ċ Ġ","Ġ Ġ","! Ċ","/ Ċ","Ċ /","Ċ #","Ċ z"]}}}}"#,
        serde_json::Value::Object(entries)
    );
    OnecatTokenizer::from_hf(tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

const BYTE_LEVEL: &str =
    r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true}"#;
const PLAIN: &str = r#""normalized":false,"lstrip":false,"rstrip":false,"single_word":false"#;

fn conversation(turns: usize) -> String {
    (0..turns)
        .map(|i| {
            let word = "hello world or whatever comes next ".repeat(i % 7 + 1);
            format!("<|a|>user\n{word}{i}<think>  hell {i}\n\n<|a|>x")
        })
        .collect()
}

#[test]
fn gives_the_same_ids_as_the_tokenizer_cold_warm_and_in_parallel() {
    let tok = hf("null", BYTE_LEVEL, PLAIN);
    let cache = PromptTokenCache::new(&tok);
    assert!(cache.specials.is_some());
    // The last is worth all threads; each is a longer version of the one before, as turns are.
    for turns in [1, 2, 40, 1200] {
        let text = conversation(turns);
        let want = tok.encode_prompt(&text).unwrap();
        assert_eq!(cache.encode_prompt(&tok, &text).unwrap(), want);
        assert_eq!(cache.encode_prompt(&tok, &text).unwrap(), want);
    }
    assert!(conversation(1200).len() > MAX_THREADS * THREAD_MIN_BYTES);
    for text in [
        "",
        "<|a|>",
        "<|a|>x<|a|>",
        "<|a|",
        " hello",
        "<think><think>",
    ] {
        let want = tok.encode_prompt(text).unwrap();
        assert_eq!(cache.encode_prompt(&tok, text).unwrap(), want, "{text:?}");
    }
}

#[test]
fn keeps_short_pieces_too() {
    let tok = hf("null", BYTE_LEVEL, PLAIN);
    let cache = PromptTokenCache::new(&tok);
    cache.encode_prompt(&tok, "<|a|>he<think>{}<|a|>").unwrap();
    let mut kept = cache.kept.lock();
    for piece in ["he", "{}"] {
        assert!(kept.get(piece, GENERATION_BYTES).is_some(), "{piece:?}");
    }
}

#[test]
fn finds_the_special_tokens_a_look_at_every_byte_finds() {
    let sets: [&[&str]; 6] = [
        &["<s>", "</s>", "[A]", "[/A]", "[A]b"],
        &["<|a|>", "<|ab|>"],
        &["<s>", "[A]", "{b}"],
        &["<s>", "[A]", "{b}", "é|", "]"],
        &["<", "<s>"],
        &[],
    ];
    let mut seed = 1u64;
    for set in sets {
        let list = set.iter().zip(0u32..).map(|(s, id)| (s.to_string(), id));
        let specials = Specials::new(list.collect());
        let parts = [
            "<", "[", "s>", "/", "A]", "b", "{", "|a|>", "é", "|", "x ", "]",
        ];
        for i in 0..600 {
            let text: String = (0..i % 12)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let r = (seed >> 33) as usize;
                    match set.len() {
                        n if n > 0 && r.is_multiple_of(3) => set[r / 3 % n],
                        _ => parts[r / 3 % parts.len()],
                    }
                })
                .collect();
            let (mut want, mut plain, mut pos) = (Vec::new(), String::new(), 0);
            while pos < text.len() {
                let starts = |s: &&&str| text[pos..].starts_with(**s);
                if let Some(s) = set.iter().filter(starts).max_by_key(|s| s.len()) {
                    if !plain.is_empty() {
                        want.push(std::mem::take(&mut plain));
                    }
                    want.push(format!("special {s}"));
                    pos += s.len();
                } else {
                    let c = text[pos..].chars().next().unwrap();
                    plain.push(c);
                    pos += c.len_utf8();
                }
            }
            if !plain.is_empty() {
                want.push(plain);
            }
            let got: Vec<String> = split_at_specials(&specials, &text)
                .iter()
                .map(|p| match p {
                    Piece::Special(id) => format!("special {}", set[*id as usize]),
                    Piece::Text(t) => t.to_string(),
                })
                .collect();
            assert_eq!(got, want, "{set:?} in {text:?}");
        }
    }
}

#[test]
fn stays_within_its_limit_and_keeps_what_is_used() {
    let tok = hf("null", BYTE_LEVEL, PLAIN);
    let limit = 4096;
    let cache = PromptTokenCache::with_limit(&tok, limit);
    let used = "hello world, the piece every turn sends again";
    for i in 0..400 {
        let text = format!("{used}<|a|>hello world number {i} is only sent once");
        assert_eq!(
            cache.encode_prompt(&tok, &text).unwrap(),
            tok.encode_prompt(&text).unwrap()
        );
        assert!(cache.kept.lock().young_bytes <= limit);
    }
    let mut kept = cache.kept.lock();
    assert!(kept.get(used, limit).is_some());
    assert!(kept.young.len() + kept.old.len() < 60);
}

/// The patterns of Qwen 3.8, Qwen4, Muse Glimmer and Mistral's Tekken.
const LINE_PATTERNS: [&str; 4] = [
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// DeepSeek cuts out numbers and Chinese and Japanese text before it goes by a pattern, in which the line
/// breaks stand as they are.
const DEEPSEEK: [&str; 3] = [
    r"\p{N}{1,3}",
    r"[一-龥\u3040-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];
/// What its tokenizer has in the place of a normalizer.
const NO_NORMALIZERS: &str = r#"{"type":"Sequence","normalizers":[]}"#;

fn split_by_all(normalizer: &str, patterns: &[&str]) -> OnecatTokenizer {
    let split = |p: &&str| serde_json::json!({"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": false});
    let mut pre: Vec<_> = patterns.iter().map(split).collect();
    pre.push(serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}));
    let pre = serde_json::json!({"type": "Sequence", "pretokenizers": pre});
    hf(normalizer, &pre.to_string(), PLAIN)
}

fn split_by(pattern: &str) -> OnecatTokenizer {
    split_by_all("null", &[pattern])
}

fn line_tokenizers() -> Vec<(&'static str, OnecatTokenizer)> {
    let one = LINE_PATTERNS.iter().map(|p| (*p, split_by(p)));
    let deepseek = split_by_all(NO_NORMALIZERS, &DEEPSEEK);
    one.chain([("DeepSeek", deepseek)]).collect()
}

#[test]
fn a_long_text_cut_at_its_lines_gives_the_same_ids() {
    // Everything around line breaks that a pattern might take for one match, in changing order.
    let bits = [
        "hello", "world", "He's", " or", "\n", "\n\n", " \n", "\n ", "\r\n", "\t", "  ", "!\n",
        "//\n", "/", "}\n\n", "12", "3\n", "\nA", "\nz", "'ll", "\n'll", "-", "_x", "\n#",
        "\n    ", ".",
    ];
    let mut at = 7u64;
    let text: String = (0..9_000)
        .map(|_| {
            at = at
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            bits[(at >> 33) as usize % bits.len()]
        })
        .collect();
    for (pattern, tok) in line_tokenizers() {
        let cache = PromptTokenCache::new(&tok);
        assert!(cache.lines, "{pattern}");
        for len in [text.len(), 10_000, 3_000, 900] {
            let want = tok.encode_prompt(&text[..len]).unwrap();
            let parts = parts_at_lines(&text[..len], 500);
            assert!(len < 2_000 || parts.count() > 2);
            let got = cache.encode_prompt(&tok, &text[..len]).unwrap();
            assert!(got == want, "{pattern}, {len} bytes");
        }
    }
}

/// JSON, indented code, lists and numbers: hardly a line starts with a letter.
#[test]
fn indented_lines_are_cut_too() {
    let text = "{\n  \"a\": [\n\t1,\n    -2.5\n  ],\n\n  \"b\": {}\n}\n# c\n/ d\n  / e\n \n 'll\n"
        .repeat(60);
    let parts: Vec<&str> = parts_at_lines(&text, 200).collect();
    assert!(parts.len() > 15, "{} parts", parts.len());
    assert_eq!(parts.concat(), text);
    for (pattern, tok) in line_tokenizers() {
        let ids: Vec<u32> = parts
            .iter()
            .flat_map(|p| tok.encode_prompt(p).unwrap())
            .collect();
        assert!(ids == tok.encode_prompt(&text).unwrap(), "{pattern}");
    }
}

/// A slash right behind a line break belongs to the match before it, and so may another line break
/// behind blanks.
#[test]
fn no_cut_where_a_match_may_go_on() {
    for text in ["ab}\n/x", "ab\n  \n", "ab\n\r\n", "ab\n\u{a0}x", "ab\n  "] {
        assert_eq!(parts_at_lines(text, 1).next(), Some(text), "{text:?}");
    }
}

#[test]
fn a_pattern_that_looks_across_lines_is_not_cut() {
    // GPT-2: the last line break before a word is a match of its own. And patterns that may take
    // anything along, or white space at another place.
    let gpt2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    let tail = r"|\s*[\r\n]+|\s+(?!\S)|\s+";
    for pattern in [
        gpt2.to_string(),
        format!(r"\s?\p{{L}}+{tail}"),
        format!(r"\p{{L}}+.?{tail}"),
        format!(r"[^\p{{N}}]\p{{L}}+{tail}"),
        format!(r"\n\p{{L}}+{tail}"),
    ] {
        assert!(!split_by(&pattern).splits_at_lines(), "{pattern}");
    }
    assert!(!hf("null", BYTE_LEVEL, PLAIN).splits_at_lines());
    // A cut that comes before the pattern and takes line breaks or blanks along.
    for first in [r"\s+", r"[^\p{N}]+", r"\p{N}+.", r"\n", "\n", " "] {
        let tok = split_by_all(NO_NORMALIZERS, &[first, DEEPSEEK[2]]);
        assert!(!tok.splits_at_lines(), "{first}");
    }
}

#[test]
fn a_normalizer_that_does_nothing_is_none() {
    let nested =
        format!(r#"{{"type":"Sequence","normalizers":[{NO_NORMALIZERS},{{"type":"NFC"}}]}}"#);
    for normalizer in [NO_NORMALIZERS, &nested] {
        let tok = hf(normalizer, BYTE_LEVEL, PLAIN);
        let cache = PromptTokenCache::new(&tok);
        assert!(cache.specials.is_some(), "{normalizer}");
        let text = conversation(40);
        let want = tok.encode_prompt(&text).unwrap();
        assert_eq!(cache.encode_prompt(&tok, &text).unwrap(), want);
        assert_eq!(cache.encode_prompt(&tok, &text).unwrap(), want);
    }
    let strips = r#"{"type":"Sequence","normalizers":[{"type":"Strip","strip_left":true,"strip_right":true}]}"#;
    let tok = hf(strips, BYTE_LEVEL, PLAIN);
    assert!(PromptTokenCache::new(&tok).specials.is_none());
}

#[test]
fn a_tokenizer_whose_pieces_depend_on_each_other_is_not_cached() {
    let strips = r#""normalized":false,"lstrip":true,"rstrip":false,"single_word":false"#;
    let normalized = r#""normalized":true,"lstrip":false,"rstrip":false,"single_word":false"#;
    let metaspace =
        r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":true}"#;
    let prepend = r#"{"type":"Prepend","prepend":"▁"}"#;
    for tok in [
        hf("null", BYTE_LEVEL, strips),
        hf(r#"{"type":"NFC"}"#, BYTE_LEVEL, normalized),
        hf("null", metaspace, PLAIN),
        hf(
            "null",
            r#"{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true}"#,
            PLAIN,
        ),
        hf(prepend, BYTE_LEVEL, PLAIN),
    ] {
        let cache = PromptTokenCache::new(&tok);
        assert!(cache.specials.is_none());
        let text = conversation(3);
        assert_eq!(
            cache.encode_prompt(&tok, &text).unwrap(),
            tok.encode_prompt(&text).unwrap()
        );
    }
}

#[test]
fn identity_sequence_normalizer_and_multistage_split_are_exact() {
    let empty_seq = r#"{"type":"Sequence","normalizers":[]}"#;
    let normalized = r#""normalized":true,"lstrip":false,"rstrip":false,"single_word":false"#;
    let ds_pre = r##"{"type":"Sequence","pretokenizers":[
        {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
        {"type":"Split","pattern":{"Regex":"[\u4e00-\u9fa5]+"},"behavior":"Isolated","invert":false},
        {"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
        {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
    ]}"##;
    let tok = hf(empty_seq, ds_pre, normalized);
    let cache = PromptTokenCache::new(&tok);
    assert!(cache.specials.is_some());
    assert!(cache.lines);

    let mut big = String::new();
    big.push_str("<|a|>user\n");
    for i in 0..400 {
        big.push_str(&format!(
            "  [S1-B{i}] hello world 12345!\n!punct_next\n   indented line\n\n/slash\n"
        ));
    }
    big.push_str("<think>end");
    let want = tok.encode_prompt(&big).unwrap();
    assert_eq!(cache.encode_prompt(&tok, &big).unwrap(), want);
    assert_eq!(cache.encode_prompt(&tok, &big).unwrap(), want);
}

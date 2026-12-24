// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

/// A small byte-level BPE tokenizer with the flags chat models use for their special tokens.
fn hf(normalizer: &str, pre_tokenizer: &str, flags: &str) -> OnecatTokenizer {
    let mut vocab: Vec<String> = (33u8..=126)
        .map(|b| (b as char).to_string())
        .chain(["Ġ".to_string(), "Ċ".to_string()])
        .collect();
    vocab.extend(["he", "ll", "hell", "Ġw", "or"].map(String::from));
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
          "merges":["h e","l l","he ll","Ġ w","o r"]}}}}"#,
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
    // The last is above PARALLEL_MIN_BYTES; each is a longer version of the one before, as turns are.
    for turns in [1, 2, 40, 1200] {
        let text = conversation(turns);
        let want = tok.encode_prompt(&text).unwrap();
        assert_eq!(cache.encode_prompt(&tok, &text).unwrap(), want);
        assert_eq!(cache.encode_prompt(&tok, &text).unwrap(), want);
    }
    assert!(conversation(1200).len() > PARALLEL_MIN_BYTES);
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

#[test]
fn a_tokenizer_whose_pieces_depend_on_each_other_is_not_cached() {
    let strips = r#""normalized":false,"lstrip":true,"rstrip":false,"single_word":false"#;
    let normalized = r#""normalized":true,"lstrip":false,"rstrip":false,"single_word":false"#;
    let metaspace =
        r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":true}"#;
    let prepend = r#"{"type":"Prepend","prepend":"▁"}"#;
    for tok in [
        hf("null", BYTE_LEVEL, strips),
        hf("null", BYTE_LEVEL, normalized),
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

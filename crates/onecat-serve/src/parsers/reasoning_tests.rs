// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for the streaming reasoning parser.

use super::*;

fn run_chunks(chunks: &[&str], implicit: bool) -> (String, String) {
    let mut parser = ReasoningStreamParser::new(implicit);
    let mut reasoning = String::new();
    let mut content = String::new();
    for ch in chunks {
        for ev in parser.push(ch) {
            match ev {
                ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                ReasoningDelta::Content(c) => content.push_str(&c),
            }
        }
    }
    for ev in parser.finish() {
        match ev {
            ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
            ReasoningDelta::Content(c) => content.push_str(&c),
        }
    }
    (reasoning, content)
}

#[test]
fn test_reasoning_arbitrary_chunk_splits() {
    let full = "<think>First step.\nSecond step.</think>\n\nThe answer is 42.";
    // 1-char splits
    let char_slices: Vec<String> = full.chars().map(|c| c.to_string()).collect();
    let refs: Vec<&str> = char_slices.iter().map(String::as_str).collect();
    let (r1, c1) = run_chunks(&refs, false);
    assert_eq!(r1, "First step.\nSecond step.");
    assert_eq!(c1, "The answer is 42.");

    // Awkward multi-char tag splits
    let (r2, c2) = run_chunks(
        &[
            "<th",
            "ink>",
            "First",
            " step.</",
            "thi",
            "nk>\n",
            "\nThe answer is 42.",
        ],
        false,
    );
    assert_eq!(r2, "First step.");
    assert_eq!(c2, "The answer is 42.");
}

#[test]
fn test_reasoning_implicit_think_mode() {
    let (r, c) = run_chunks(&["Let me ", "calculate.</", "think>\n\nResult: 7"], true);
    assert_eq!(r, "Let me calculate.");
    assert_eq!(c, "Result: 7");
}

#[test]
fn test_reasoning_implicit_tool_call_closes_think() {
    let (r, c) = run_chunks(
        &[
            "Need weather info.<tool_",
            "call>\n{\"name\":\"weather\"}\n</tool_call>",
        ],
        true,
    );
    assert_eq!(r, "Need weather info.");
    assert_eq!(c, "<tool_call>\n{\"name\":\"weather\"}\n</tool_call>");
}

#[test]
fn test_reasoning_false_positive_angle_bracket_never_drops() {
    let (r, c) = run_chunks(&["x <", "think_not>", " and y <th", "ere"], false);
    assert!(r.is_empty());
    assert_eq!(c, "x <think_not> and y <there");
}

#[test]
fn test_reasoning_inkling_style() {
    let mut p = ReasoningStreamParser::with_style(ReasoningStyle::Inkling, false);
    let mut reasoning = String::new();
    let mut content = String::new();
    for ch in [
        "<|content_th",
        "inking|>deep thought<|con",
        "tent_text|>visible reply",
    ] {
        for ev in p.push(ch) {
            match ev {
                ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                ReasoningDelta::Content(c) => content.push_str(&c),
            }
        }
    }
    assert_eq!(reasoning, "deep thought");
    assert_eq!(content, "visible reply");
}

#[test]
fn test_explicit_think_does_not_close_on_tool_call_mention() {
    let (r, c) = run_chunks(
        &["<think>I should not emit ", "<tool_call> yet.</think>\n42"],
        false,
    );
    assert_eq!(r, "I should not emit <tool_call> yet.");
    assert_eq!(c, "42");
}

#[test]
fn test_mid_response_literal_think_tag_not_hijacked() {
    let (r, c) = run_chunks(
        &[
            "Use `<think>reasoning</think>` in XML examples.",
            " More <think>text</think>.",
        ],
        false,
    );
    assert!(r.is_empty());
    assert_eq!(
        c,
        "Use `<think>reasoning</think>` in XML examples. More <think>text</think>."
    );
}

#[test]
fn test_gemma4_and_inkling_ignore_literal_think_tag() {
    for style in [ReasoningStyle::Gemma4, ReasoningStyle::Inkling] {
        let mut p = ReasoningStreamParser::with_style(style, false);
        let mut reasoning = String::new();
        let mut content = String::new();
        for ev in p
            .push("<think>literal</think> answer")
            .into_iter()
            .chain(p.finish())
        {
            match ev {
                ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                ReasoningDelta::Content(c) => content.push_str(&c),
            }
        }
        assert!(reasoning.is_empty());
        assert_eq!(content, "<think>literal</think> answer");
    }
}

fn run_disabled_strip(chunks: &[&str]) -> (String, String) {
    let mut p = ReasoningStreamParser::new_disabled_strip_leading_close();
    let mut reasoning = String::new();
    let mut content = String::new();
    for ch in chunks {
        for ev in p.push(ch) {
            match ev {
                ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                ReasoningDelta::Content(c) => content.push_str(&c),
            }
        }
    }
    for ev in p.finish() {
        match ev {
            ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
            ReasoningDelta::Content(c) => content.push_str(&c),
        }
    }
    (reasoning, content)
}

#[test]
fn rsi_0033_disabled_strip_leading_close_only_at_offset_zero_when_content_follows() {
    // 1. Orphan leading `</think>` followed by visible reply is stripped across all chunkings.
    for chunks in [
        vec!["</think>RETRY-2"],
        vec!["</think>", "RE", "TRY", "-", "2"],
        vec!["</th", "ink>", "RETRY-2"],
        vec!["</think>\n\n", "RETRY-2"],
        vec!["</", "think", ">\n", "\nRETRY", "-2"],
    ] {
        let (r, c) = run_disabled_strip(&chunks);
        assert!(r.is_empty(), "chunks={chunks:?}");
        assert_eq!(c, "RETRY-2", "chunks={chunks:?}");
    }
    let chars: Vec<String> = "</think>RETRY-2".chars().map(|ch| ch.to_string()).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(run_disabled_strip(&refs), (String::new(), "RETRY-2".into()));

    // 2. Lone literal `</think>` (e.g. user asked to echo `</think>`) is preserved at EOF.
    assert_eq!(
        run_disabled_strip(&["</think>"]),
        (String::new(), "</think>".into())
    );
    assert_eq!(
        run_disabled_strip(&["</", "think", ">"]),
        (String::new(), "</think>".into())
    );
    assert_eq!(
        run_disabled_strip(&["</think>\n"]),
        (String::new(), "</think>\n".into())
    );

    // 3. Duplicate `</think></think>` strips ONLY the single leading orphan close tag.
    assert_eq!(
        run_disabled_strip(&["</think></think>"]),
        (String::new(), "</think>".into())
    );

    // 4. Mid-content `</think>`, fenced code blocks, and `<think>...</think>` stay verbatim.
    for verbatim in [
        "RETRY-0",
        "left </think> right",
        "```xml\n</think>\n```",
        "<think>literal</think> reply",
        " </think>leading-space-stays",
    ] {
        let (r, c) = run_disabled_strip(&[verbatim]);
        assert!(r.is_empty(), "verbatim={verbatim:?}");
        assert_eq!(c, verbatim);
    }

    // 5. Orphan leading `</think>` strips only the first tag, preserving mid-content tag.
    assert_eq!(
        run_disabled_strip(&["</think>left </think> right"]),
        (String::new(), "left </think> right".into())
    );

    // 6. Normal text not starting with `<` streams immediately with zero buffering latency.
    let mut p = ReasoningStreamParser::new_disabled_strip_leading_close();
    assert_eq!(p.push("R"), vec![ReasoningDelta::Content("R".to_string())]);
    assert_eq!(
        p.push("</think>"),
        vec![ReasoningDelta::Content("</think>".to_string())]
    );
    assert!(p.finish().is_empty());

    // 7. Streaming `parse_reasoning=true, implicit=false` matches non-streaming parity.
    let (r, c) = run_chunks(&["</think>", "RE", "TRY-2"], false);
    assert!(r.is_empty());
    assert_eq!(c, "RETRY-2");
    assert_eq!(
        run_chunks(&["</think>"], false),
        (String::new(), "</think>".into())
    );
}

fn run_style_chunks(style: ReasoningStyle, chunks: &[&str], implicit: bool) -> (String, String) {
    let mut parser = ReasoningStreamParser::with_style(style, implicit);
    let mut reasoning = String::new();
    let mut content = String::new();
    for ch in chunks {
        for ev in parser.push(ch) {
            match ev {
                ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                ReasoningDelta::Content(c) => content.push_str(&c),
            }
        }
    }
    for ev in parser.finish() {
        match ev {
            ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
            ReasoningDelta::Content(c) => content.push_str(&c),
        }
    }
    (reasoning, content)
}

#[test]
fn test_mistral_reasoning_stray_close_duplicate_open_and_reopen() {
    let cases = [
        ("[THINK]a[THINK]b[/THINK]c[/THINK]done", "ab", "cdone"),
        ("Done.[/THINK] more", "", "Done. more"),
        ("[/THINK]This is the rest", "", "This is the rest"),
        ("Before[THINK]r[/THINK]After", "r", "BeforeAfter"),
        // Existing 1CatRT convention trims up to two newlines immediately after
        // the closing thinking marker; leading content is preserved verbatim.
        ("Before\n[THINK]r[/THINK]\nAfter", "r", "Before\nAfter"),
        ("[/THINK]\n\nAnswer", "", "Answer"),
        (
            "[THINK]one[/THINK]mid[THINK]two[/THINK]end",
            "onetwo",
            "midend",
        ),
        ("[THINK]r[/THINK][/THINK][/THINK]", "r", ""),
        (
            "plain content only[/THINK] tail",
            "",
            "plain content only tail",
        ),
    ];
    for (raw, want_reasoning, want_content) in cases {
        let one = vec![raw];
        let chars: Vec<String> = raw.chars().map(|c| c.to_string()).collect();
        let char_refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        for chunks in [one, char_refs] {
            let (r, c) = run_style_chunks(ReasoningStyle::MistralThink, &chunks, false);
            assert_eq!(r, want_reasoning, "{raw} chunks={chunks:?}");
            assert_eq!(c, want_content, "{raw} chunks={chunks:?}");
        }
    }
}

#[test]
fn test_mistral_reasoning_implicit_tool_start_and_stray_close() {
    let (r, c) = run_style_chunks(
        ReasoningStyle::MistralThink,
        &["Need lookup[TOOL_CALLS]f[ARGS]{\"a\":1}"],
        true,
    );
    assert_eq!(r, "Need lookup");
    assert_eq!(c, "[TOOL_CALLS]f[ARGS]{\"a\":1}");

    let raw = "[THINK]r[/THINK][TOOL_CALLS]f[ARGS]{\"a\":1}[/THINK]tail";
    let (r, c) = run_style_chunks(ReasoningStyle::MistralThink, &[raw], false);
    assert_eq!(r, "r");
    assert_eq!(c, "[TOOL_CALLS]f[ARGS]{\"a\":1}tail");
}

#[test]
fn test_multi_block_reasoning_reentry_for_gemma4_inkling_and_muse_glimmer() {
    let (r, c) = run_style_chunks(
        ReasoningStyle::Gemma4,
        &["<|channel>thought\nfirst<channel|>mid<|channel>thought\nsecond<channel|>end"],
        false,
    );
    assert_eq!(r, "firstsecond");
    assert_eq!(c, "midend");

    let (r, c) = run_style_chunks(
        ReasoningStyle::Inkling,
        &[
            "<|content_thinking|>plan1<|end_message|><|content_text|>mid<|content_thinking|>plan2<|end_message|>end",
        ],
        false,
    );
    assert_eq!(r, "plan1plan2");
    assert_eq!(c, "<|content_text|>midend");

    let (r, c) = run_style_chunks(
        ReasoningStyle::MuseGlimmer,
        &[
            "<|start|>assistant to=self<|message|>r1<|eom|>mid<|start|>assistant to=self<|message|>r2<|eom|>end",
        ],
        false,
    );
    assert_eq!(r, "r1r2");
    assert_eq!(c, "midend");
}

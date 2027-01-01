// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

#[test]
fn mistral_choice_survives_capability_checks_and_draft_rejection() {
    let vocab: Vec<String> = [
        "<eos>",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "ls",
        "read_file",
        "[ARGS]",
        "{}",
        "[CALL_ID]",
        "</",
        "think>",
        "x",
        " ",
        "\r\n",
        "[",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let tools = ["ls", "read_file"].map(|name| {
        json!({"type":"function","function":{
            "name":name, "parameters":{"type":"object","properties":{},"additionalProperties":false}
        }})
    });
    let opts = ToolGrammarOptions {
        family: ParserFamily::Mistral5,
        parallel_tool_calls: false,
        allow_optional_think: true,
    };
    let n = vocab.len();
    let factory = build_parser_factory_from_vocab(&vocab, &[0]).unwrap();
    let mask = compile_tool_grammar(Some(&tools), &ToolChoice::Named("ls".into()), opts)
        .unwrap()
        .unwrap()
        .instantiate(&factory, n, true, false)
        .unwrap();
    let before = mask.allowed_token_bitmask("", n).unwrap();
    assert!(bit_is_set(&before, 1) && bit_is_set(&before, 3));
    let open = "[THINK]x";
    for _ in 0..3 {
        assert!(mask.supports_spec_verify(open));
        assert!(mask.allowed_token_bitmask(open, n).is_none());
    }
    let rows = mask.spec_verify_bitmasks(open, &[2, 3, 5], n).unwrap();
    assert!(rows[0].is_none());
    let after = rows[1].as_ref().unwrap();
    assert!(bit_is_set(after, 3) && !bit_is_set(after, 1));
    assert!(!bit_is_set(after, 12) && !bit_is_set(after, 13));
    assert!(!bit_is_set(after, 14));
    let names = rows[2].as_ref().unwrap();
    assert!(bit_is_set(names, 4) && !bit_is_set(names, 5));
    assert_eq!(
        mask.allowed_token_bitmask("[THINK]x[/THINK]", n).as_ref(),
        Some(after)
    );
    let prefix = "[THINK]x[/THINK][TOOL_CALLS]";
    assert_eq!(mask.allowed_token_bitmask(prefix, n).as_ref(), Some(names));
    assert_eq!(mask.allowed_token_bitmask("", n).unwrap(), before);

    // A vocabulary without the combined delimiter must keep the byte spelling.
    let bytes = crate::grammar_tok::single_byte_validator_factory().unwrap();
    let size = bytes.tok_env().tok_trie().vocab_size();
    let fallback = compile_tool_grammar(Some(&tools), &ToolChoice::Required, opts)
        .unwrap()
        .unwrap()
        .instantiate(bytes, size, true, false)
        .unwrap();
    let start = fallback
        .allowed_token_bitmask("[THINK]x[/THINK]", size)
        .unwrap();
    assert!(bit_is_set(&start, usize::from(b'[')));
}

#[test]
fn pending_utf8_fragments_are_consumed_once_by_plain_and_spec_masks() {
    let factory = crate::grammar_tok::single_byte_validator_factory().unwrap();
    let n = factory.tok_env().tok_trie().vocab_size();
    let mask = LlGuidanceConstraint::from_factory(
        factory,
        ConstraintKind::Regex {
            pattern: "x🧪!".to_owned(),
        },
        n,
        true,
        false,
    )
    .unwrap();
    let ids: Vec<u32> = "🧪".bytes().map(u32::from).collect();
    for len in [0, 1, 2, 3, 1, 2, 3] {
        let next = ids[len] as usize;
        mask.set_pending_tokens(&ids[..len]);
        let bm = mask.allowed_token_bitmask("x", n).unwrap();
        assert!(bit_is_set(&bm, next));
        if len > 0 {
            assert!(!bit_is_set(&bm, ids[0] as usize));
        }
        let rows = mask.spec_verify_bitmasks("x", &[next as i32], n).unwrap();
        assert_eq!(rows[0].as_ref(), Some(&bm));
        let following = ids.get(len + 1).copied().unwrap_or(u32::from(b'!'));
        assert!(bit_is_set(rows[1].as_ref().unwrap(), following as usize));
        assert_eq!(mask.allowed_token_bitmask("x", n).unwrap(), bm);
    }
    mask.set_pending_tokens(&[]);
    assert!(bit_is_set(
        &mask.allowed_token_bitmask("x🧪", n).unwrap(),
        b'!' as usize
    ));
}

#[test]
fn invalid_active_prefix_never_reopens_sampling_and_can_rewind() {
    let vocab = ["a", "b", "<eos>"].map(String::from);
    let mask = LlGuidanceConstraint::from_vocab(
        ConstraintKind::Regex {
            pattern: "a".into(),
        },
        &vocab,
        &[2],
        false,
    )
    .unwrap();
    assert_eq!(mask.allowed_token_bitmask("b", 3), Some(vec![4]));
    assert_eq!(
        mask.spec_verify_bitmasks("b", &[0], 3),
        Some(vec![Some(vec![4]); 2])
    );
    assert_eq!(mask.allowed_token_bitmask("", 3), Some(vec![1]));
}

#[test]
fn muse_glimmer_masks_follow_the_control_tokens() {
    const CONTROL: [&str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
    let [start, message, eom, eot] = [128, 129, 130, 131];
    let mut words: Vec<Vec<u8>> = (0..128u8).map(|b| vec![b]).collect();
    words.extend(CONTROL.map(|name| [b"\xff", name.as_bytes()].concat()));
    let n = words.len();
    let env = OnecatTokEnv::from_token_bytes(words, n, &[eot as u32]).unwrap();
    let factory = ParserFactory::new_simple(&env.into_tok_env()).unwrap();

    let format = json!({"type":"json_schema","schema":{
        "type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false
    }});
    let answer = JsonSchemaCompiler::compile(&serde_json::from_value(format).unwrap())
        .unwrap()
        .unwrap()
        .with_optional_thinking(ParserFamily::MuseGlimmer);
    let tools = [json!({
        "name":"ls","parameters":{"type":"object","properties":{},"additionalProperties":false}
    })];
    let opts = ToolGrammarOptions {
        family: ParserFamily::MuseGlimmer,
        parallel_tool_calls: false,
        allow_optional_think: true,
    };
    let call = compile_tool_grammar(Some(&tools), &ToolChoice::Required, opts)
        .unwrap()
        .unwrap();
    let commentary = [
        ("assistant to=commentary", message),
        ("<atem:function_calls", eom),
        ("", start),
    ];
    for (constraint, commentary, header, body) in [
        // The string spells a marker in ordinary characters.
        (
            answer,
            &commentary[..0],
            "assistant to=user",
            r#"{"a":"<|eom|>"}"#,
        ),
        (
            call,
            &commentary[..],
            "assistant to=ls",
            "<atem:function_calls>\n<atem:invoke name=\"ls\">\n</atem:invoke>\n</atem:function_calls>",
        ),
    ] {
        let mask = constraint.instantiate(&factory, n, true, false).unwrap();
        let allowed = |text: &str| mask.allowed_token_bitmask(text, n).unwrap();
        let mut text = String::new();
        let thought = [(" to=self", message), ("<|eom|", eom), ("", start)];
        let end = [(header, message), (body, eot)];
        for &(plain, control) in thought.iter().chain(commentary).chain(&end) {
            for c in plain.chars() {
                let bits = allowed(&text);
                assert!(bit_is_set(&bits, c as usize), "{text:?} {c:?}");
                let control_allowed = (start..n).any(|id| bit_is_set(&bits, id));
                assert!(plain != body || !control_allowed, "{text:?}");
                mask.on_token_committed(c as i32);
                text.push(c);
            }
            let bits = allowed(&text);
            assert!(bit_is_set(&bits, control), "{text:?} {control}");
            // In particular, a thought cannot spell out the marker that ends it, and commentary
            // cannot open a call.
            assert!(!bit_is_set(&bits, b'>' as usize), "{text:?}");
            mask.on_token_committed(control as i32);
            text.push_str(CONTROL[control - start]);
        }
    }
}

#[test]
fn p1_8_thinking_budget_closes_on_drifted_thinking_and_implicit_tool_opens() {
    use crate::thinking_budget::ThinkingBudgetMask;
    use onecat_engine::request::TokenMaskProvider;

    let close_id = 3i32;
    let vocab_sz = 8usize;

    // 1. Implicit `<think>` closes on leading `<thinking>...</thinking>` and DSML / `<tool_call>`.
    for closed_prefix in [
        "<thinking>plan</thinking>\nAnswer",
        "plan\n<｜DSML｜ calls><｜DSML｜ invoke name=\"ls\">",
        "plan\n<｜DSML｜ invoke name=\"ls\">",
        "plan\n<｜DSML｜function_calls><｜DSML｜invoke name=\"ls\">",
        "plan\n<tool_call>{\"name\":\"ls\"}",
    ] {
        let mask = ThinkingBudgetMask::new(2, close_id, "</think>", true, None);
        mask.on_token_committed(0);
        mask.on_token_committed(1);
        // Still inside thinking: budget exhausted -> forces close_id!
        assert!(
            mask.allowed_token_bitmask("still thinking", vocab_sz)
                .is_some(),
            "expected forced close before close marker"
        );
        // Once prefix closes via drifted `<thinking>...</thinking>` or implicit tool open:
        // ThinkingBudgetMask must NOT force `</think>` into the active answer/tool call!
        assert!(
            mask.allowed_token_bitmask(closed_prefix, vocab_sz)
                .is_none(),
            "must close thinking on: {closed_prefix}"
        );
    }

    // 2. Mistral `[THINK]` implicit mode closes on `[TOOL_CALLS]`.
    let m5 = ThinkingBudgetMask::new(2, close_id, "[/THINK]", true, None);
    m5.on_token_committed(0);
    m5.on_token_committed(1);
    assert!(m5.allowed_token_bitmask("plan", vocab_sz).is_some());
    assert!(
        m5.allowed_token_bitmask("plan[TOOL_CALLS]ls[ARGS]{}", vocab_sz)
            .is_none()
    );
}

#[test]
fn p1_8_active_structured_prefix_strips_redundant_close_after_thinking_end() {
    use crate::grammar_tok::active_structured_prefix;

    assert_eq!(
        active_structured_prefix("<thinking>plan</thinking></think>\n{\"a\":1}", true, true),
        Some("{\"a\":1}")
    );
    assert_eq!(
        active_structured_prefix("<thinking>plan</thinking>\n</think>\n{\"a\":1}", true, true),
        Some("{\"a\":1}")
    );
    // Partial `</th` after `</thinking>` holds back (`None`) so `</think>` never leaks.
    assert_eq!(
        active_structured_prefix("<thinking>plan</thinking></th", true, true),
        None
    );
    // Direct `<｜DSML｜ calls>` after `</thinking>` passes through immediately.
    assert_eq!(
        active_structured_prefix("<thinking>plan</thinking>\n<｜DSML｜ calls>", true, true),
        Some("<｜DSML｜ calls>")
    );
}

#[test]
fn p1_8_llguidance_dsml_activates_on_implicit_tool_open_without_think_close() {
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "ls",
            "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
        }
    })];
    let opts = ToolGrammarOptions {
        family: ParserFamily::DeepSeekV41,
        parallel_tool_calls: false,
        allow_optional_think: false,
    };
    let factory = crate::grammar_tok::single_byte_validator_factory().unwrap();
    let n = factory.tok_env().tok_trie().vocab_size();
    let dsml_mask = compile_tool_grammar(Some(&tools), &ToolChoice::Required, opts)
        .unwrap()
        .unwrap()
        .instantiate(factory, n, true, true)
        .unwrap();

    // Still inside pure reasoning: unconstrained (`None`).
    assert!(
        dsml_mask
            .allowed_token_bitmask("planning step", n)
            .is_none()
    );
    // Model opens `<｜DSML｜ calls>` without `</think>`: DSML grammar MUST activate!
    let bits = dsml_mask
        .allowed_token_bitmask("planning step\n<｜DSML｜ calls>", n)
        .expect("DSML grammar must activate on implicit DSML open");
    assert!(
        bits.iter().any(|&w| w != 0),
        "expected non-empty allowed token mask after implicit DSML open"
    );

    // JSON constraint with `implicit_thinking: true` stays unconstrained until `</think>`.
    let json_fmt = json!({"type":"json_schema","schema":{
        "type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false
    }});
    let json_mask = JsonSchemaCompiler::compile(&serde_json::from_value(json_fmt).unwrap())
        .unwrap()
        .unwrap()
        .instantiate(factory, n, true, true)
        .unwrap();
    assert!(
        json_mask
            .allowed_token_bitmask("planning <｜DSML｜ calls>", n)
            .is_none()
    );
}

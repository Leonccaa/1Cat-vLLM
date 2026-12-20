// 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
// SPDX-License-Identifier: Apache-2.0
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

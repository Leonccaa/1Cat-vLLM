// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Unit tests for RSI-0038 `/v1/responses` `item_reference` resolution,
// store scoping, TTL/LRU eviction, `store=false`, and explicit-backfill rendering parity.

use std::time::{Duration, Instant};

use axum::http::{HeaderMap, HeaderValue};
use onecat_engine::FinishReason;
use serde_json::{Value, json};

use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateFamily};
use crate::parsers::{OutputStreamParser, ParserFamily, parse_complete};
use crate::responses::responses_store::{
    ResponseStoreCommit, ResponsesStore, assistant_message_from_output_items,
    derive_response_scope, resolve_responses_conversation,
};
use crate::responses::{
    ResponseInput, ResponsesStreamDriver, build_responses_body, try_responses_input_to_messages,
};

#[test]
fn test_rsi0038_item_reference_matches_explicit_backfill_for_sync_and_stream_parents() {
    let store = ResponsesStore::new(8, 65536, 16384, Duration::from_secs(60));
    let mut hdr_a = HeaderMap::new();
    hdr_a.insert("authorization", HeaderValue::from_static("Bearer tenant-a"));
    let mut hdr_b = HeaderMap::new();
    hdr_b.insert("authorization", HeaderValue::from_static("Bearer tenant-b"));

    let scope_a = derive_response_scope(1, 100, "rsi-qwen", &hdr_a, Some("alice"));
    let scope_b = derive_response_scope(1, 100, "rsi-qwen", &hdr_b, Some("alice"));

    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::QwenChatMl).unwrap();
    let render_opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(false),
        ..RenderOptions::default()
    };

    let initial = json!({"role": "user", "content": "What is the reference code?"});
    let tail = json!({
        "role": "user",
        "content": "Copy your previous answer exactly. Output only the reference code, if unavailable output UNKNOWN."
    });

    // 1. Non-streaming parent response (store=true): build body, commit output items.
    let sync_t1 = resolve_responses_conversation(
        &store,
        &scope_a,
        None,
        Some("The exact code is OAK892289. Give only this code."),
        ResponseInput::Items(vec![initial.clone()]),
        true,
    )
    .unwrap();
    let parsed = parse_complete(ParserFamily::Qwen, "OAK892289", false, false, false);
    let sync_body = build_responses_body(
        "resp_sync_1".to_string(),
        "rsi-qwen".to_string(),
        1_700_000_000,
        FinishReason::Stop,
        parsed,
        24,
        4,
    );
    let sync_msg = sync_body.output[0].clone();
    let sync_msg_id = sync_msg["id"].as_str().unwrap().to_string();
    ResponseStoreCommit::new(
        scope_a.clone(),
        "resp_sync_1".to_string(),
        sync_t1.storable_turns,
    )
    .with_items(sync_t1.storable_items)
    .commit_into(
        &store,
        assistant_message_from_output_items(&sync_body.output),
    )
    .unwrap();

    // 2. Streaming parent response (store=true): driver completes, commit output items.
    let stream_t1 = resolve_responses_conversation(
        &store,
        &scope_a,
        None,
        Some("The exact code is PINE441122. Give only this code."),
        ResponseInput::Items(vec![initial.clone()]),
        true,
    )
    .unwrap();
    let mut sse = ResponsesStreamDriver::new(
        "resp_sse_1".to_string(),
        "rsi-qwen".to_string(),
        1_700_000_001,
        24,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    let evs = sse.push_token("PINE441122", Some(FinishReason::Stop), 24, 4);
    let done: Value = serde_json::from_str(&evs.last().unwrap().1).unwrap();
    let sse_msg = done["response"]["output"][0].clone();
    let sse_msg_id = sse_msg["id"].as_str().unwrap().to_string();
    ResponseStoreCommit::new(
        scope_a.clone(),
        "resp_sse_1".to_string(),
        stream_t1.storable_turns,
    )
    .with_items(stream_t1.storable_items)
    .commit_into(&store, sse.to_assistant_message())
    .unwrap();

    // 3. For BOTH sync and streaming parents, `item_reference` renders bit-for-bit identical
    //    to explicit full item backfill (`full` == `valid`).
    for (parent_resp_id, full_item, item_id, expected_code) in [
        ("resp_sync_1", sync_msg, sync_msg_id.clone(), "OAK892289"),
        ("resp_sse_1", sse_msg, sse_msg_id.clone(), "PINE441122"),
    ] {
        let full_conv = resolve_responses_conversation(
            &store,
            &scope_a,
            None,
            None,
            ResponseInput::Items(vec![initial.clone(), full_item, tail.clone()]),
            false,
        )
        .unwrap();
        let ref_conv = resolve_responses_conversation(
            &store,
            &scope_a,
            None,
            None,
            ResponseInput::Items(vec![
                initial.clone(),
                json!({"type": "item_reference", "id": item_id}),
                tail.clone(),
            ]),
            false,
        )
        .unwrap();
        let full_rendered = renderer
            .render(&full_conv.prompt_messages, &render_opts)
            .unwrap();
        let ref_rendered = renderer
            .render(&ref_conv.prompt_messages, &render_opts)
            .unwrap();
        assert_eq!(full_rendered.text, ref_rendered.text);
        assert!(ref_rendered.text.contains(expected_code));

        // Positive control: top-level `previous_response_id` continues cleanly.
        let prior_conv = resolve_responses_conversation(
            &store,
            &scope_a,
            Some(parent_resp_id),
            None,
            ResponseInput::Items(vec![tail.clone()]),
            false,
        )
        .unwrap();
        let prior_rendered = renderer
            .render(&prior_conv.prompt_messages, &render_opts)
            .unwrap();
        assert_eq!(prior_rendered.text, full_rendered.text);
    }

    // 4. Positive control: legal empty user message still succeeds.
    let blank_conv = resolve_responses_conversation(
        &store,
        &scope_a,
        None,
        None,
        ResponseInput::Items(vec![
            initial.clone(),
            json!({"role": "user", "content": ""}),
            tail.clone(),
        ]),
        false,
    )
    .unwrap();
    assert_eq!(blank_conv.prompt_messages.len(), 3);
    assert_eq!(blank_conv.prompt_messages[1].role, "user");
    assert_eq!(blank_conv.prompt_messages[1].content, "");

    // 5. Negative controls: unknown, missing, empty, non-string, cross-tenant, and standalone
    //    `item_reference` all fail closed (never silently turn into empty user message).
    for bad_ref in [
        json!({"type": "item_reference", "id": "msg_missing_rsi_fixture"}),
        json!({"type": "item_reference"}),
        json!({"type": "item_reference", "id": ""}),
        json!({"type": "item_reference", "id": "   "}),
        json!({"type": "item_reference", "id": null}),
        json!({"type": "item_reference", "id": 12345}),
    ] {
        assert!(
            resolve_responses_conversation(
                &store,
                &scope_a,
                None,
                None,
                ResponseInput::Items(vec![initial.clone(), bad_ref.clone(), tail.clone()]),
                false,
            )
            .is_err(),
            "expected error for bad item_reference: {bad_ref}"
        );
    }
    // Cross-tenant isolation: scope_b cannot resolve scope_a's stored item.
    assert!(
        resolve_responses_conversation(
            &store,
            &scope_b,
            None,
            None,
            ResponseInput::Items(vec![
                initial.clone(),
                json!({"type": "item_reference", "id": sync_msg_id}),
                tail.clone(),
            ]),
            false,
        )
        .is_err()
    );
    // Standalone input conversion without a store also fails closed on `item_reference`.
    assert!(
        try_responses_input_to_messages(
            None,
            ResponseInput::Items(vec![json!({"type": "item_reference", "id": sse_msg_id})]),
        )
        .is_err()
    );
}

#[test]
fn test_rsi0038_store_false_ttl_lru_and_function_call_item_reference() {
    let store = ResponsesStore::new(2, 16384, 8192, Duration::from_secs(30));
    let scope = derive_response_scope(1, 200, "rsi-qwen", &HeaderMap::new(), Some("u1"));

    // 1. `store=false` does not persist items -> follow-up `item_reference` fails closed.
    let eph = json!({"id": "msg_ephemeral_1", "role": "user", "content": "hi"});
    let no_store_t1 = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Items(vec![eph]),
        false,
    )
    .unwrap();
    assert!(no_store_t1.storable_turns.is_empty());
    assert!(no_store_t1.storable_items.is_empty());
    assert!(store.get_item(&scope, "msg_ephemeral_1").is_none());

    // 2. Stored reasoning + function_call output items can be referenced via `item_reference`
    //    and seed `call_names` for a subsequent `function_call_output`.
    let fc_raw = concat!(
        "<think>check paris</think>",
        r#"<tool_call>{"name":"Lookup","arguments":{"city":"Paris"}}</tool_call>"#,
    );
    let parsed_fc = parse_complete(ParserFamily::Qwen, fc_raw, false, true, true);
    let call_id = parsed_fc.tool_calls[0].id.clone();
    let fc_body = build_responses_body(
        "resp_fc_1".to_string(),
        "rsi-qwen".to_string(),
        1_700_000_010,
        FinishReason::Stop,
        parsed_fc,
        20,
        10,
    );
    let rs_id = fc_body.output[0]["id"].as_str().unwrap().to_string();
    let fc_id = fc_body.output[1]["id"].as_str().unwrap().to_string();
    let now = Instant::now();
    let assistant_msg = assistant_message_from_output_items(&fc_body.output);
    let items = assistant_msg.response_items.clone();
    assert!(store.insert_with_items_at(
        scope.clone(),
        "resp_fc_1".to_string(),
        vec![assistant_msg],
        items,
        now,
    ));

    let ref_fc_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Items(vec![
            json!({"role": "user", "content": "Check Paris"}),
            json!({"type": "item_reference", "id": rs_id}),
            json!({"type": "item_reference", "id": fc_id}),
            json!({"type": "function_call_output", "call_id": call_id, "output": "VIOLET"}),
        ]),
        false,
    )
    .unwrap();
    assert_eq!(ref_fc_conv.prompt_messages.len(), 3);
    assert_eq!(ref_fc_conv.prompt_messages[1].role, "assistant");
    assert_eq!(
        ref_fc_conv.prompt_messages[1].reasoning_content.as_deref(),
        Some("check paris")
    );
    let tcs = ref_fc_conv.prompt_messages[1].tool_calls.as_ref().unwrap();
    assert_eq!(tcs[0].function.name, "Lookup");
    assert_eq!(ref_fc_conv.prompt_messages[2].role, "tool");
    assert_eq!(
        ref_fc_conv.prompt_messages[2].name.as_deref(),
        Some("Lookup")
    );

    // 3. TTL expiration removes stored items alongside their parent conversation.
    assert!(
        store
            .get_item_at(&scope, &fc_id, now + Duration::from_secs(31))
            .is_none()
    );

    // 4. LRU eviction removes oldest response's items atomically.
    let t0 = Instant::now();
    let mk_item = |id: &str, text: &str| {
        json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}]
        })
    };
    let item1 = mk_item("msg_lru_1", "ONE");
    let item2 = mk_item("msg_lru_2", "TWO");
    let item3 = mk_item("msg_lru_3", "THREE");
    assert!(store.insert_with_items_at(
        scope.clone(),
        "resp_lru_1".to_string(),
        Vec::new(),
        vec![("msg_lru_1".to_string(), item1)],
        t0,
    ));
    assert!(store.insert_with_items_at(
        scope.clone(),
        "resp_lru_2".to_string(),
        Vec::new(),
        vec![("msg_lru_2".to_string(), item2)],
        t0,
    ));
    assert!(store.insert_with_items_at(
        scope.clone(),
        "resp_lru_3".to_string(),
        Vec::new(),
        vec![("msg_lru_3".to_string(), item3)],
        t0,
    ));
    assert!(store.get_item_at(&scope, "msg_lru_1", t0).is_none());
    assert!(store.get_item_at(&scope, "msg_lru_2", t0).is_some());
    assert!(store.get_item_at(&scope, "msg_lru_3", t0).is_some());
}

#[tokio::test]
async fn test_rsi0046_store_limit_boundaries_multiturn_tool_and_store_false() {
    use axum::body::to_bytes;
    use axum::http::StatusCode;

    use crate::responses::{finalize_responses_nonstream, response_store_limit_error};

    let store = ResponsesStore::new(8, 8192, 2048, Duration::from_secs(60));
    let scope = derive_response_scope(7, 1000, "rsi-q4", &HeaderMap::new(), Some("u1"));

    // 1. Calibrate exact entry overhead for a single-turn user + assistant("RUBY79") + output item.
    let probe_body = build_responses_body(
        "resp_probe".to_string(),
        "rsi-q4".to_string(),
        1_700_000_000,
        FinishReason::Stop,
        parse_complete(ParserFamily::Qwen4, "RUBY79", false, false, false),
        128,
        6,
    );
    let probe_asst = assistant_message_from_output_items(&probe_body.output);
    let probe_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text(String::new()),
        true,
    )
    .unwrap();
    let mut probe_turns = probe_conv.storable_turns;
    let probe_items = probe_asst.response_items.clone();
    probe_turns.push(probe_asst);
    let overhead = store
        .validate_preflight_capacity(&probe_turns, &probe_items)
        .unwrap();
    let exact_fit_user_len = 2048 - overhead;

    // 2. Exact boundary (approx_bytes == 2048): succeeds, `store == true`, immediately referenceable.
    let fit_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text("A".repeat(exact_fit_user_len)),
        true,
    )
    .unwrap();
    assert!(
        store
            .validate_preflight_capacity(&fit_conv.storable_turns, &fit_conv.storable_items)
            .is_ok()
    );
    let fit_body = build_responses_body(
        "resp_exact_fit".to_string(),
        "rsi-q4".to_string(),
        1_700_000_001,
        FinishReason::Stop,
        parse_complete(ParserFamily::Qwen4, "RUBY79", false, false, false),
        128,
        6,
    );
    let fit_out = finalize_responses_nonstream(
        fit_body,
        true,
        Some(
            ResponseStoreCommit::new(
                scope.clone(),
                "resp_exact_fit".to_string(),
                fit_conv.storable_turns,
            )
            .with_items(fit_conv.storable_items),
        ),
        &store,
    )
    .unwrap();
    assert_eq!(fit_out.status, "completed");
    assert!(fit_out.store);
    assert!(
        resolve_responses_conversation(
            &store,
            &scope,
            Some("resp_exact_fit"),
            None,
            ResponseInput::Text("Repeat".to_string()),
            false,
        )
        .is_ok()
    );

    // 3. +1 byte over limit (approx_bytes == 2049, crosses limit AFTER assistant message + item):
    //    post-generation commit fails closed with HTTP 413 and leaves existing parent intact.
    let over_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text("A".repeat(exact_fit_user_len + 1)),
        true,
    )
    .unwrap();
    assert!(
        store
            .validate_preflight_capacity(&over_conv.storable_turns, &over_conv.storable_items)
            .is_ok()
    );
    let over_body = build_responses_body(
        "resp_over_1b".to_string(),
        "rsi-q4".to_string(),
        1_700_000_002,
        FinishReason::Stop,
        parse_complete(ParserFamily::Qwen4, "RUBY79", false, false, false),
        128,
        6,
    );
    let err = finalize_responses_nonstream(
        over_body,
        true,
        Some(
            ResponseStoreCommit::new(
                scope.clone(),
                "resp_over_1b".to_string(),
                over_conv.storable_turns,
            )
            .with_items(over_conv.storable_items),
        ),
        &store,
    )
    .unwrap_err();
    assert_eq!(err.approx_bytes, 2049);
    assert_eq!(err.effective_limit(), 2048);
    let http_resp = response_store_limit_error(&err);
    assert_eq!(http_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let err_json: Value =
        serde_json::from_slice(&to_bytes(http_resp.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(err_json["error"]["type"], "response_store_limit_exceeded");
    assert!(store.get(&scope, "resp_over_1b").is_none());
    assert!(store.get(&scope, "resp_exact_fit").is_some());

    // 4. Multi-turn growth & overflow after function_call_output preserves parent visibility.
    let t1_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text("B".repeat(1200)),
        true,
    )
    .unwrap();
    let t1_fc = parse_complete(
        ParserFamily::Qwen4,
        "<tool_call><function=read_fixture><parameter=path>\nbuild.txt\n</parameter></function></tool_call>",
        false,
        false,
        true,
    );
    let call_id = t1_fc.tool_calls[0].id.clone();
    let t1_body = build_responses_body(
        "resp_tool_parent".to_string(),
        "rsi-q4".to_string(),
        1_700_000_003,
        FinishReason::Stop,
        t1_fc,
        64,
        12,
    );
    finalize_responses_nonstream(
        t1_body,
        true,
        Some(
            ResponseStoreCommit::new(
                scope.clone(),
                "resp_tool_parent".to_string(),
                t1_conv.storable_turns,
            )
            .with_items(t1_conv.storable_items),
        ),
        &store,
    )
    .unwrap();
    let t2_tool_overflow = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_tool_parent"),
        None,
        ResponseInput::Items(vec![json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": "T".repeat(900)
        })]),
        true,
    )
    .unwrap();
    let preflight_err = store
        .validate_preflight_capacity(
            &t2_tool_overflow.storable_turns,
            &t2_tool_overflow.storable_items,
        )
        .unwrap_err();
    assert!(preflight_err.approx_bytes > 2048);
    assert!(store.get(&scope, "resp_tool_parent").is_some());

    // 5. Explicit `store=false` above persistence cap succeeds normally and does not store.
    let huge_nostore = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text("Z".repeat(4096)),
        false,
    )
    .unwrap();
    assert!(huge_nostore.storable_turns.is_empty());
    let nostore_body = build_responses_body(
        "resp_nostore_4k".to_string(),
        "rsi-q4".to_string(),
        1_700_000_004,
        FinishReason::Stop,
        parse_complete(ParserFamily::Qwen4, "RUBY79", false, false, false),
        256,
        6,
    );
    let nostore_out = finalize_responses_nonstream(nostore_body, false, None, &store).unwrap();
    assert_eq!(nostore_out.status, "completed");
    assert!(!nostore_out.store);
    assert!(store.get(&scope, "resp_nostore_4k").is_none());
}

#[test]
fn test_responses_store_does_not_double_count_images_and_media_and_dedups_on_insert() {
    use base64::Engine as _;

    use crate::responses::finalize_responses_nonstream;
    use crate::vision_input::collect_message_media;

    let store = ResponsesStore::with_defaults();
    let scope = derive_response_scope(9, 2000, "vlm-test", &HeaderMap::new(), Some("u-img"));

    // 1.61 MiB binary image payload -> ~2.15 MiB base64 string (previously double-counted as
    // ~4.30 MiB > 4 MiB -> 413!).
    let raw_len = 1_690_000usize;
    let b64 = base64::engine::general_purpose::STANDARD.encode(vec![0x5Au8; raw_len]);
    let b64_len = b64.len();
    assert!(b64_len > 2 * 1024 * 1024 && b64_len < 3 * 1024 * 1024);

    let conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Items(vec![json!({
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Describe this image."},
                {"type": "input_image", "image_url": format!("data:image/png;base64,{b64}")}
            ]
        })]),
        true,
    )
    .unwrap();
    // responses_input populates both `images` and `media` before storage.
    assert_eq!(conv.storable_turns[0].images.len(), 1);
    assert_eq!(conv.storable_turns[0].media.len(), 1);

    // Pre-flight capacity counts the image ONCE (~2.15 MiB, well under 4 MiB default limit).
    let approx = store
        .validate_preflight_capacity(&conv.storable_turns, &conv.storable_items)
        .expect("1.61 MiB image must fit under 4 MiB default ResponsesStore entry cap");
    assert!(
        approx >= b64_len && approx < b64_len + 4096,
        "expected single-counted bytes near {b64_len}, got {approx}"
    );

    // Post-generation commit succeeds (not 413) and deduplicates `images` while preserving `media`.
    let body = build_responses_body(
        "resp_img_1".to_string(),
        "vlm-test".to_string(),
        1_700_000_100,
        FinishReason::Stop,
        parse_complete(ParserFamily::Qwen, "A solid image.", false, false, false),
        256,
        4,
    );
    let out = finalize_responses_nonstream(
        body,
        true,
        Some(
            ResponseStoreCommit::new(scope.clone(), "resp_img_1".to_string(), conv.storable_turns)
                .with_items(conv.storable_items),
        ),
        &store,
    )
    .expect("1.61 MiB image response must persist without 413");
    assert!(out.store);

    let stored = store.get(&scope, "resp_img_1").expect("stored turns");
    assert!(
        stored[0].images.is_empty(),
        "duplicate images vec must be cleared when media is populated"
    );
    assert_eq!(stored[0].media.len(), 1);
    assert_eq!(collect_message_media(&stored).len(), 1);

    // Follow-up turn via previous_response_id still resolves the stored image cleanly.
    let followup = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_img_1"),
        None,
        ResponseInput::Text("And the color?".to_string()),
        false,
    )
    .unwrap();
    assert_eq!(collect_message_media(&followup.prompt_messages).len(), 1);

    // Legacy message with `images` only (`media` empty) is still accurately counted.
    let mut legacy = crate::chat_template::TemplateMessage::simple("user", "img");
    legacy.images.push(crate::chat_template::ImagePart {
        url: None,
        media_type: Some("image/png".to_string()),
        decoded_bytes: Some(raw_len),
        raw_bytes: Some(vec![1u8; raw_len]),
        base64_data: None,
    });
    let legacy_bytes = store.validate_preflight_capacity(&[legacy], &[]).unwrap();
    assert!(legacy_bytes >= raw_len && legacy_bytes < raw_len + 4096);
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Cross-endpoint regression tests for `invalid_tool_call` parity on Anthropic `/v1/messages`
// and OpenAI Responses `/v1/responses` (streaming and non-streaming).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::to_bytes;
use axum::http::StatusCode;
use onecat_engine::FinishReason;
use serde_json::Value;

use crate::anthropic::anthropic_invalid_tool_call_response;
use crate::anthropic_stream::AnthropicStreamDriver;
use crate::openai_stream::ChatSseDriver;
use crate::parsers::{OutputStreamParser, ParserFamily, parse_complete_with_finish_stop_and_tools};
use crate::responses::responses_invalid_tool_call_response;
use crate::responses::responses_store::{ResponseStoreCommit, ResponsesStore};
use crate::responses_stream::{ResponsesStreamDriver, finalize_responses_stream_turn};

#[tokio::test]
async fn test_invalid_tool_call_parity_across_anthropic_and_responses_endpoints() {
    let malformed = "[THINK]Inspecting file.[/THINK][TOOL_CALLS]read[ARGS]{\"path\":}";

    // 1. Anthropic SSE emits error(invalid_tool_call) and NEVER end_turn / message_stop.
    let mut anth_sse = AnthropicStreamDriver::new(
        "msg_bad_tc".to_string(),
        "mistral5".to_string(),
        64,
        OutputStreamParser::new(ParserFamily::Mistral5, false, true, true),
    );
    let anth_evs = anth_sse.push_token(malformed, Some(FinishReason::Stop), 64, 12);
    assert!(anth_sse.invalid_tool_call);
    assert!(
        anth_evs
            .iter()
            .all(|(ev, _)| *ev != "message_delta" && *ev != "message_stop")
    );
    assert_eq!(anth_evs.last().unwrap().0, "error");
    let anth_err: Value = serde_json::from_str(&anth_evs.last().unwrap().1).unwrap();
    assert_eq!(anth_err["error"]["type"], "invalid_tool_call");

    // 2. Responses SSE emits response.failed(invalid_tool_call, store=false) & skips ResponsesStore.
    let store = ResponsesStore::new(4, 16_384, 8_192, Duration::from_secs(60));
    let mut resp_sse = ResponsesStreamDriver::new(
        "resp_bad_tc".to_string(),
        "mistral5".to_string(),
        1_700_000_300,
        64,
        OutputStreamParser::new(ParserFamily::Mistral5, false, true, true),
    )
    .with_store(true);
    let _ = resp_sse.push_delta_only(malformed, None, 64, 0, 12);
    let commit = ResponseStoreCommit::new("s".to_string(), "resp_bad_tc".to_string(), Vec::new());
    let (resp_evs, ok) =
        finalize_responses_stream_turn(&mut resp_sse, FinishReason::Stop, Some(commit), &store);
    assert!(!ok);
    assert!(resp_evs.iter().all(|(ev, _)| *ev != "response.completed"));
    assert_eq!(resp_evs.last().unwrap().0, "response.failed");
    let failed: Value = serde_json::from_str(&resp_evs.last().unwrap().1).unwrap();
    assert_eq!(failed["response"]["error"]["code"], "invalid_tool_call");
    assert_eq!(failed["response"]["store"], false);
    assert!(store.get("s", "resp_bad_tc").is_none());

    // 3. Non-streaming Anthropic & Responses helpers return HTTP 500 invalid_tool_call.
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        malformed,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        None,
    );
    assert!(parsed.invalid_tool_call);

    let a_resp = anthropic_invalid_tool_call_response(
        &parsed,
        "msg_bad_tc",
        "mistral5",
        FinishReason::Stop,
        None,
    )
    .expect("expected Anthropic invalid_tool_call error");
    assert_eq!(a_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let a_body: Value =
        serde_json::from_slice(&to_bytes(a_resp.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(a_body["error"]["type"], "invalid_tool_call");

    let r_resp = responses_invalid_tool_call_response(
        parsed.invalid_tool_call,
        "resp_bad_tc",
        "mistral5",
        FinishReason::Stop,
        None,
    )
    .expect("expected Responses invalid_tool_call error");
    assert_eq!(r_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let r_body: Value =
        serde_json::from_slice(&to_bytes(r_resp.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(r_body["error"]["type"], "invalid_tool_call");

    // 4. Length truncation or visible prose keeps normal completion (never invalid_tool_call).
    let mut anth_len = AnthropicStreamDriver::new(
        "msg_len".to_string(),
        "mistral5".to_string(),
        64,
        OutputStreamParser::new(ParserFamily::Mistral5, false, true, true),
    );
    let len_evs = anth_len.push_token(malformed, Some(FinishReason::Length), 64, 12);
    assert!(!anth_len.invalid_tool_call);
    assert_eq!(len_evs.last().unwrap().0, "message_stop");

    let mut resp_prose = ResponsesStreamDriver::new(
        "resp_prose".to_string(),
        "mistral5".to_string(),
        1_700_000_301,
        64,
        OutputStreamParser::new(ParserFamily::Mistral5, false, true, true),
    );
    let prose_evs = resp_prose.push_token(
        "Done checking.[TOOL_CALLS]read[ARGS]{\"path\":}",
        Some(FinishReason::Stop),
        64,
        12,
    );
    assert_eq!(prose_evs.last().unwrap().0, "response.completed");
}

/// Keeps the fields of every event up to a level, as a log would show them.
struct Log(tracing::Level, Arc<Mutex<String>>);

impl tracing::Subscriber for Log {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= self.0
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut log = self.1.lock().unwrap();
        event.record(
            &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                log.push_str(&format!("{field}={value:?} "));
            },
        );
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn an_answer_with_a_malformed_tool_call_is_logged_without_its_text() {
    let logged_at = |level: tracing::Level| {
        let log = Arc::new(Mutex::new(String::new()));
        tracing::subscriber::with_default(Log(level, log.clone()), || {
            let mut sse = ChatSseDriver::new(
                "chatcmpl-bad".to_string(),
                "mistral5".to_string(),
                1_700_000_300,
                false,
                64,
                OutputStreamParser::new(ParserFamily::Mistral5, false, true, true),
            );
            let malformed = "[THINK]A secret.[/THINK][TOOL_CALLS]read[ARGS]{\"path\":}";
            sse.push_token(malformed, Some(FinishReason::Stop), 64, 12);
            assert!(sse.invalid_tool_call);
        });
        let log = log.lock().unwrap();
        log.clone()
    };
    let by_default = logged_at(tracing::Level::INFO);
    assert!(by_default.contains("malformed tool call"), "{by_default}");
    assert!(!by_default.contains("secret"), "{by_default}");
    assert!(logged_at(tracing::Level::DEBUG).contains("A secret."));
}

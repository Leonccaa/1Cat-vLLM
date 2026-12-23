// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for SamplingParams::ignore_eos handling in ContinuousScheduler.

use onecat_kv::PagedKvPool;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

fn simple_tokenizer() -> Tokenizer {
    let mut entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    entries.sort();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(
    id: u64,
    sampling: SamplingParams,
) -> (
    GenerateRequest,
    mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: vec![1, 2, 3, 4],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling,
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

fn make_scheduler(eos_id: i32) -> ContinuousScheduler {
    ContinuousScheduler::new(
        PagedKvPool::new(64, 16, true),
        32,
        4,
        64,
        256,
        true,
        0,
        0,
        vec![eos_id],
    )
    .with_model_family(ModelFamily::Qwen35Dense)
}

#[test]
fn ignore_eos_skips_model_eos_until_max_tokens_but_honors_stop_token_ids() {
    let tok = simple_tokenizer();
    let eos_id = 63;
    let user_stop_id = 42;

    // 1. Default (ignore_eos = false) stops immediately on model EOS.
    let mut sched = make_scheduler(eos_id);
    let (req_default, mut rx_default) = make_req(
        1,
        SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
    );
    sched.enqueue(req_default);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected prefill step");
    };
    sched.commit_step(&step, &[eos_id], &tok);
    let out = rx_default.try_recv().unwrap();
    assert_eq!(out.token_id, eos_id);
    assert_eq!(out.finish_reason, Some(FinishReason::Stop));
    assert_eq!(sched.running_count(), 0);

    // 2. ignore_eos = true ignores model EOS tokens and stops only at max_tokens.
    let (req_ignore, mut rx_ignore) = make_req(
        2,
        SamplingParams {
            max_tokens: 3,
            ignore_eos: true,
            ..SamplingParams::default()
        },
    );
    sched.enqueue(req_ignore);
    let mut outputs = Vec::new();
    for _ in 0..3 {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            panic!("expected decode step while below max_tokens");
        };
        sched.commit_step(&step, &[eos_id], &tok);
        outputs.push(rx_ignore.try_recv().unwrap());
    }
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0].finish_reason, None);
    assert_eq!(outputs[1].finish_reason, None);
    assert_eq!(outputs[2].finish_reason, Some(FinishReason::Length));
    assert_eq!(sched.running_count(), 0);

    // 3. ignore_eos = true still honors explicit stop_token_ids.
    let (req_stop, mut rx_stop) = make_req(
        3,
        SamplingParams {
            max_tokens: 4,
            ignore_eos: true,
            stop_token_ids: vec![user_stop_id],
            ..SamplingParams::default()
        },
    );
    sched.enqueue(req_stop);
    let Some(ScheduledWork::Standard(step0)) = sched.schedule_next() else {
        panic!("expected prefill step");
    };
    sched.commit_step(&step0, &[eos_id], &tok);
    assert_eq!(rx_stop.try_recv().unwrap().finish_reason, None);

    let Some(ScheduledWork::Standard(step1)) = sched.schedule_next() else {
        panic!("expected decode step");
    };
    sched.commit_step(&step1, &[user_stop_id], &tok);
    assert_eq!(
        rx_stop.try_recv().unwrap().finish_reason,
        Some(FinishReason::Stop)
    );
    assert_eq!(sched.running_count(), 0);
}

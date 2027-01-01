// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for PP Step-1 stall detection, Jump-Forward disable & mixed prefill.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use onecat_kv::PagedKvPool;
use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, PdRole, SM70ExecutionPlan, StageLayout};
use serde_json::json;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::pd_api::build_pp_scheduler;
use super::super::submit::enqueue_if_accepting;
use super::super::telemetry::SpecTelemetryStats;
use super::super::types::EngineStats;
use super::{SharedState, begin_pp_gpu_step, mark_non_output_logit_indices};
use crate::request::{
    CancellationToken, GenerateRequest, SamplingParams, TokenMaskProvider, TokenOutput,
};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(
    id: u64,
    prompt_tokens: Vec<i32>,
    sampling: SamplingParams,
    token_mask: Option<Arc<dyn TokenMaskProvider>>,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling,
        token_mask,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

struct ForcedFourMask;

impl TokenMaskProvider for ForcedFourMask {
    fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        let mut mask = vec![0u8; vocab_size];
        if vocab_size > 5 {
            mask[5] = 1;
        }
        Some(mask)
    }

    fn forced_tokens(&self, _prefix: &str, _vocab_size: usize) -> Vec<i32> {
        vec![5, 6, 7, 8]
    }
}

#[test]
fn pp_step1_stall_detector_and_gpu_step_tokens_guard() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let kv = PagedKvPool::new(64, 16, false);
    let mut scheduler = ContinuousScheduler::new(kv, 8, 4, 64, 256, false, 0, 0, vec![63]);

    // 1. Request arrives while PP coordinator is idle.
    let (req, _rx) = make_req(
        1,
        (1..=16).collect(),
        SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        None,
    );
    assert!(enqueue_if_accepting(&shared, req));
    assert_eq!(shared.snapshot_stats().waiting_reqs, 1);

    // 2. Coordinator drains `shared.incoming` and schedules Step 1 (prefill of 16 tokens).
    {
        let mut inc = shared.incoming.lock();
        for r in inc.drain(..) {
            scheduler.enqueue(r);
        }
        shared.has_incoming.store(false, Ordering::Release);
        shared.incoming_reqs.store(0, Ordering::Release);
    }
    // Simulate a health check racing right before `begin_pp_gpu_step` clearing `busy_since_ms`.
    assert!(!shared.is_stalled(Duration::from_millis(1)));

    let ScheduledWork::Standard(scheduled) = scheduler.schedule_next().unwrap() else {
        panic!("expected Step 1 prefill");
    };
    let step_tokens = scheduled.input.num_tokens as usize;
    assert_eq!(step_tokens, 16);

    // 3. Before blocking in `pp_coord.execute_step_multi`, `begin_pp_gpu_step` publishes
    //    `gpu_step_tokens` and `running_reqs`, re-arming `busy_since_ms` so Step-1 hangs trip
    //    `is_stalled()` cleanly!
    let spec_telemetry = SpecTelemetryStats::default();
    let guard = begin_pp_gpu_step(
        &shared,
        &scheduler,
        step_tokens,
        0,
        0,
        0.0,
        0.0,
        0,
        0,
        0,
        &spec_telemetry,
    );
    let mid = shared.snapshot_stats();
    assert_eq!(mid.running_reqs, 1);
    assert_eq!(mid.gpu_step_tokens, 16);
    assert!(mid.gpu_step_in_flight);

    std::thread::sleep(Duration::from_millis(25));
    assert!(
        shared.is_stalled(Duration::from_millis(10)),
        "Step-1 IB/NCCL hang must be detected by is_stalled()"
    );

    // 4. Dropping the RAII guard resets `gpu_step_tokens` to 0 unconditionally.
    drop(guard);
    assert_eq!(shared.gpu_step_tokens.load(Ordering::Acquire), 0);
    let after = shared.snapshot_stats();
    assert_eq!(after.gpu_step_tokens, 0);
    assert!(!after.gpu_step_in_flight);
}

#[test]
fn pp_scheduler_disables_jump_forward() {
    let model_cfg = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 64,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "max_position_embeddings": 1024,
        "tie_word_embeddings": false
    }))
    .unwrap();
    let gib = 1024u64 * 1024 * 1024;
    let device = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * gib,
        free_vram_bytes: Some(31 * gib),
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    };
    let cfg = EngineConfig {
        stage_layout: StageLayout::uniform(1, 1).unwrap(),
        ..EngineConfig::default()
    };
    let mut plan = SM70ExecutionPlan::resolve(&cfg, &[device], &model_cfg).unwrap();
    plan.stage_layout = StageLayout::uniform(1, 4).unwrap();
    plan.max_concurrency = 4;
    plan.scheduler.pd_role = PdRole::Colocated;

    let mut sched = build_pp_scheduler(&model_cfg, &mut plan, 64, 4, 0, 0, &[63]);
    let tok = dummy_tokenizer();
    let (req, _rx) = make_req(
        1,
        vec![1, 2, 3],
        SamplingParams {
            max_tokens: 8,
            ..SamplingParams::default()
        },
        Some(Arc::new(ForcedFourMask)),
    );
    sched.enqueue(req);

    let ScheduledWork::Standard(prefill) = sched.schedule_next().unwrap() else {
        panic!("expected prefill step");
    };
    sched.commit_step(&prefill, &[4], &tok);

    // Next step MUST be a 1-token pure decode step, NOT a Jump-Forward multi-token step.
    let ScheduledWork::Standard(decode) = sched.schedule_next().unwrap() else {
        panic!("expected 1-token decode step");
    };
    assert!(decode.input.is_pure_decode);
    assert!(decode.seqs[0].jump_forward_tokens.is_empty());
}

#[test]
fn mark_non_output_logit_indices_marks_mixed_prefill_and_preserves_decode() {
    let mut mixed = vec![19, 63, 73];
    mark_non_output_logit_indices(false, &mut mixed, &[true, false, true]);
    assert_eq!(mixed, vec![19, -1, 73]);

    let mut all_out = vec![19, 63];
    mark_non_output_logit_indices(false, &mut all_out, &[true, true]);
    assert_eq!(all_out, vec![19, 63]);

    let mut decode = vec![0, 1];
    mark_non_output_logit_indices(true, &mut decode, &[false, false]);
    assert_eq!(decode, vec![0, 1]);
}

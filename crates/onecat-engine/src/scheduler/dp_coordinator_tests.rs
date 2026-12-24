// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for Lockstep Attention-DP x Global-EP Continuous Batching Coordinator.

use anyhow::Result;
use onecat_ops::{CompiledStepOutcome, OnecatCompiledStepKind, OnecatDpSeqOutput};
use onecat_plan::TopologyConfig;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};
use crate::tokenizer::TokenizerDecode;

use super::{DpLockstepScheduler, DpSchedulerConfig};

struct DummyTokenizer;

impl TokenizerDecode for DummyTokenizer {
    fn decode_ids(&self, ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
        Ok(ids.iter().map(|id| format!("t{id} ")).collect())
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        Some(format!("t{id}"))
    }
}

fn make_req(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
) -> (
    GenerateRequest,
    mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens,
            temperature: 0.0,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

#[test]
fn lockstep_dp2_pure_phase_prefill_to_spec_decode_and_prefix_reuse() {
    let cfg = DpSchedulerConfig {
        topology: TopologyConfig {
            dp_size: 2,
            ep_size: 8,
            dp_kv_migrate: true,
            dp_kv_migrate_min_tokens: 1024,
            l3_nvme_gb: 64.0,
            phase_separated_only: true,
        },
        block_size: 512,
        max_slots_per_dp: 128,
        usable_kv_pages_per_dp: 256,
        prefill_chunk_per_dp: 4096,
        max_context: 131_072,
        spec_max_k: 5,
        eos_token_ids: vec![2],
        enable_prefix_cache: true,
    };
    let mut sched = DpLockstepScheduler::new(cfg);
    assert!(sched.l3_nvme().is_enabled());

    let p1: Vec<i32> = (100..1124).collect(); // 1024 tokens = 2 full 512-tok blocks
    let p2: Vec<i32> = (200..712).collect(); // 512 tokens
    let (r1, mut rx1) = make_req(1, p1.clone(), 4);
    let (r2, mut rx2) = make_req(2, p2, 4);
    sched.enqueue(r1);
    sched.enqueue(r2);

    // Step 1 must be pure PREFILL spanning both DP0 and DP1 in lockstep!
    let step1 = sched.build_next_step().expect("prefill step expected");
    assert_eq!(
        step1.step_req.step_kind,
        OnecatCompiledStepKind::ONECAT_STEP_PREFILL
    );
    assert_eq!(step1.step_req.active_dp_mask, 0b11);
    assert_eq!(step1.step_req.dp_batches.len(), 2);
    assert_eq!(step1.step_req.dp_batches[0].seqs.len(), 1);
    assert_eq!(step1.step_req.dp_batches[1].seqs.len(), 1);

    // Commit first tokens from prefill.
    let mut out1 = CompiledStepOutcome {
        step_id: step1.step_req.step_id,
        outputs: vec![
            OnecatDpSeqOutput {
                seq_id: 1,
                req_slot: step1.step_req.dp_batches[0].seqs[0].req_slot,
                dp_rank: 0,
                num_accepted: 1,
                draft_proposed: 0,
                tokens: [10, 0, 0, 0, 0, 0, 0, 0],
                logprobs: [0.0; 8],
                reserved: [0; 4],
            },
            OnecatDpSeqOutput {
                seq_id: 2,
                req_slot: step1.step_req.dp_batches[1].seqs[0].req_slot,
                dp_rank: 1,
                num_accepted: 1,
                draft_proposed: 0,
                tokens: [20, 0, 0, 0, 0, 0, 0, 0],
                logprobs: [0.0; 8],
                reserved: [0; 4],
            },
        ],
        device_step_ms: 12.0,
        comm_ms: 1.0,
        bucket_used: 1,
    };
    sched.commit_step(&out1, &DummyTokenizer);
    assert_eq!(rx1.try_recv().unwrap().token_id, 10);
    assert_eq!(rx2.try_recv().unwrap().token_id, 20);

    // Step 2 must transition cleanly to pure SPEC_ROUND spanning both DPs,
    // and feed the unfed golden token at exact position `prompt_len` (no off-by-one skip!).
    let step2 = sched.build_next_step().expect("spec round expected");
    assert_eq!(
        step2.step_req.step_kind,
        OnecatCompiledStepKind::ONECAT_STEP_SPEC_ROUND
    );
    assert_eq!(step2.step_req.spec_k, 5);
    assert_eq!(step2.step_req.active_dp_mask, 0b11);
    assert_eq!(step2.step_req.dp_batches[0].seqs[0].start_pos, 1024);
    assert_eq!(step2.step_req.dp_batches[1].seqs[0].start_pos, 512);

    // Finish seq 1 with EOS and seq 2 by length (3 more tokens -> total 4).
    out1.step_id = step2.step_req.step_id;
    out1.outputs[0].num_accepted = 2;
    out1.outputs[0].draft_proposed = 5;
    out1.outputs[0].tokens = [11, 2, 0, 0, 0, 0, 0, 0];
    out1.outputs[1].num_accepted = 3;
    out1.outputs[1].draft_proposed = 5;
    out1.outputs[1].tokens = [21, 22, 23, 0, 0, 0, 0, 0];
    sched.commit_step(&out1, &DummyTokenizer);

    // Emit is per-token (O(1) streaming); drain intermediate tokens and verify finish reasons.
    let mut fin1 = rx1.try_recv().unwrap();
    while fin1.finish_reason.is_none() {
        fin1 = rx1.try_recv().unwrap();
    }
    assert_eq!(fin1.finish_reason, Some(FinishReason::Stop));
    assert!(fin1.telemetry.is_some());
    let mut fin2 = rx2.try_recv().unwrap();
    while fin2.finish_reason.is_none() {
        fin2 = rx2.try_recv().unwrap();
    }
    assert_eq!(fin2.finish_reason, Some(FinishReason::Length));
    assert_eq!(sched.snapshot().running_reqs, 0);
    // Completing seqs with >= block_size tokens must enqueue L1_SAVE transfers.
    let pending_saves = sched.take_pending_kv_transfers();
    assert_eq!(pending_saves.len(), 2);

    // Step 3: new request sharing p1's prefix must route to DP0, get prefix cache hit,
    // and emit an L1_ATTACH transfer for SWA/state restore!
    let mut p3 = p1;
    p3.extend_from_slice(&[999, 1000, 1001]);
    let (r3, _rx3) = make_req(3, p3, 4);
    sched.enqueue(r3);
    let step3 = sched.build_next_step().expect("cached prefill step");
    assert_eq!(step3.step_req.active_dp_mask, 0b01);
    assert_eq!(step3.step_req.dp_batches[0].seqs[0].start_pos, 1024);
    assert_eq!(step3.step_req.dp_batches[0].seqs[0].num_tokens, 3);
    assert_eq!(step3.kv_transfers.len(), 1);
    assert!(sched.snapshot().prefix_cache_hit_tokens >= 1024);
}

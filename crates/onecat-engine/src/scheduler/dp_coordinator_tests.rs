// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for Lockstep Attention-DP x Global-EP Continuous Batching Coordinator
// & SOTA Scheduling (Anti-HoL 3-Lane, Min-Decode-Quantum, Live Skew Rebalance, TinyLFU, Compaction).

use anyhow::Result;
use onecat_ops::{
    CompiledStepOutcome, OnecatCompiledStepKind, OnecatDpSeqOutput, OnecatKvTransferKind,
};
use onecat_plan::TopologyConfig;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::tokenizer::TokenizerDecode;

use super::super::dp_policy::{DpSotaPolicyConfig, PrefillLane, classify_prefill_lane};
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

fn test_cfg(dp_size: usize) -> DpSchedulerConfig {
    DpSchedulerConfig {
        topology: TopologyConfig {
            dp_size,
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
        sota: DpSotaPolicyConfig::default(),
    }
}

fn make_single_out(seq_id: u64, req_slot: i32, dp_rank: u32, tok: i32) -> OnecatDpSeqOutput {
    OnecatDpSeqOutput {
        seq_id,
        req_slot,
        dp_rank,
        num_accepted: 1,
        draft_proposed: 0,
        tokens: [tok, 0, 0, 0, 0, 0, 0, 0],
        logprobs: [0.0; 8],
        reserved: [0; 4],
    }
}

#[test]
fn lockstep_dp2_pure_phase_prefill_to_spec_decode_and_prefix_reuse() {
    let mut sched = DpLockstepScheduler::new(test_cfg(2));
    assert!(sched.l3_nvme().is_enabled());

    let p1: Vec<i32> = (100..1124).collect(); // 1024 tokens = 2 full 512-tok blocks
    let p2: Vec<i32> = (200..712).collect(); // 512 tokens (< 1024 TinyLFU short threshold!)
    let (r1, mut rx1) = make_req(1, p1.clone(), 4);
    let (r2, mut rx2) = make_req(2, p2, 4);
    sched.enqueue(r1);
    sched.enqueue(r2);

    let step1 = sched.build_next_step().expect("prefill step expected");
    assert_eq!(
        step1.step_req.step_kind,
        OnecatCompiledStepKind::ONECAT_STEP_PREFILL
    );
    assert_eq!(step1.step_req.active_dp_mask, 0b11);
    assert_eq!(step1.step_req.dp_batches[0].seqs.len(), 1);
    assert_eq!(step1.step_req.dp_batches[1].seqs.len(), 1);

    let mut out1 = CompiledStepOutcome {
        step_id: step1.step_req.step_id,
        outputs: vec![
            make_single_out(
                step1.step_req.dp_batches[0].seqs[0].seq_id,
                step1.step_req.dp_batches[0].seqs[0].req_slot,
                0,
                10,
            ),
            make_single_out(
                step1.step_req.dp_batches[1].seqs[0].seq_id,
                step1.step_req.dp_batches[1].seqs[0].req_slot,
                1,
                20,
            ),
        ],
        device_step_ms: 12.0,
        comm_ms: 1.0,
        bucket_used: 1,
    };
    sched.commit_step_with_phase(&out1, &DummyTokenizer, true);
    assert!(rx1.try_recv().is_ok());
    assert!(rx2.try_recv().is_ok());

    let step2 = sched.build_next_step().expect("spec round expected");
    assert_eq!(
        step2.step_req.step_kind,
        OnecatCompiledStepKind::ONECAT_STEP_SPEC_ROUND
    );
    assert_eq!(step2.step_req.spec_k, 5);
    assert_eq!(step2.step_req.active_dp_mask, 0b11);

    out1.step_id = step2.step_req.step_id;
    out1.outputs[0].num_accepted = 2;
    out1.outputs[0].draft_proposed = 5;
    out1.outputs[0].tokens = [11, 2, 0, 0, 0, 0, 0, 0];
    out1.outputs[1].num_accepted = 3;
    out1.outputs[1].draft_proposed = 5;
    out1.outputs[1].tokens = [21, 22, 23, 0, 0, 0, 0, 0];
    sched.commit_step_with_phase(&out1, &DummyTokenizer, false);

    let mut fin1 = rx1.try_recv().unwrap();
    while fin1.finish_reason.is_none() {
        fin1 = rx1.try_recv().unwrap();
    }
    assert!(fin1.finish_reason.is_some());
    assert!(fin1.telemetry.is_some());
    let mut fin2 = rx2.try_recv().unwrap();
    while fin2.finish_reason.is_none() {
        fin2 = rx2.try_recv().unwrap();
    }
    assert!(fin2.finish_reason.is_some());
    assert_eq!(sched.snapshot().running_reqs, 0);

    // 1024-tok p1 admits to L1 immediately; 512-tok 1-shot p2 is filtered by TinyLFU!
    let pending_saves = sched.take_pending_kv_transfers();
    assert_eq!(pending_saves.len(), 1);
    assert_eq!(sched.snapshot().tiny_lfu_rejects, 1);

    // Idle offload plans L1->L2/L3 mirror for the admitted 1024-tok prefix.
    let idle_ops = sched.plan_idle_offload();
    assert_eq!(idle_ops.len(), 1);
    assert_eq!(
        idle_ops[0].kind,
        OnecatKvTransferKind::ONECAT_KV_XFER_L1_TO_L2
    );
    assert_eq!(sched.snapshot().idle_offloads_planned, 1);

    // Next turn sharing p1's 1024-tok prefix hits L1 and emits L1_ATTACH!
    let mut p3 = p1;
    p3.extend_from_slice(&[999, 1000, 1001]);
    let (r3, _rx3) = make_req(3, p3, 4);
    sched.enqueue(r3);
    let step3 = sched.build_next_step().expect("cached prefill step");
    let seq3 = step3
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter())
        .next()
        .expect("seq3 present");
    assert_eq!(seq3.start_pos, 1024);
    assert_eq!(seq3.num_tokens, 3);
    assert_eq!(step3.kv_transfers.len(), 1);
    assert!(sched.snapshot().prefix_cache_hit_tokens >= 1024);
    assert!(sched.snapshot().prefill_time_us > 0);
    assert!(sched.snapshot().decode_time_us > 0);
}

#[test]
fn anti_hol_three_lane_bypasses_cold_long_prompt_and_honors_starvation_cap() {
    let mut cfg = test_cfg(2);
    cfg.sota.cold_defer_cap = 2;
    let mut sched = DpLockstepScheduler::new(cfg);

    assert_eq!(classify_prefill_lane(256), PrefillLane::ShortWarm);
    assert_eq!(classify_prefill_lane(4096), PrefillLane::WarmSuffix);
    assert_eq!(classify_prefill_lane(24_576), PrefillLane::ColdHeavy);

    // Enqueue a heavy 24K cold prompt FIRST, followed by a short 128-tok warm request.
    let (cold_req, _rx_c) = make_req(10, vec![7; 24_576], 4);
    let (warm1, _rx_w1) = make_req(11, vec![9; 128], 1);
    sched.enqueue(cold_req);
    sched.enqueue(warm1);

    // Wave 1: warm1 (Lane 0) must bypass cold_req (Lane 2) -> zero HoL blocking!
    let step1 = sched.build_next_step().expect("warm bypass wave 1");
    let ids1: Vec<u64> = step1
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter().map(|s| s.seq_id))
        .collect();
    assert_eq!(ids1, vec![11]);
    assert_eq!(sched.snapshot().hol_bypasses, 1);

    // Complete warm1 cleanly so waiting still holds cold_req.
    let s1 = step1
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter())
        .next()
        .unwrap();
    let out1 = CompiledStepOutcome {
        step_id: step1.step_req.step_id,
        outputs: vec![make_single_out(11, s1.req_slot, 0, 2)],
        device_step_ms: 4.0,
        comm_ms: 0.5,
        bucket_used: 1,
    };
    sched.commit_step_with_phase(&out1, &DummyTokenizer, true);

    // Wave 2: another warm request bypasses cold_req (bypass #2 hits cold_defer_cap=2).
    let (warm2, _rx_w2) = make_req(12, vec![8; 128], 1);
    sched.enqueue(warm2);
    let step2 = sched.build_next_step().expect("warm bypass wave 2");
    let ids2: Vec<u64> = step2
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter().map(|s| s.seq_id))
        .collect();
    assert_eq!(ids2, vec![12]);
    assert_eq!(sched.snapshot().hol_bypasses, 2);
    let s2 = step2
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter())
        .next()
        .unwrap();
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: step2.step_req.step_id,
            outputs: vec![make_single_out(12, s2.req_slot, 0, 2)],
            device_step_ms: 4.0,
            comm_ms: 0.5,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );

    // Wave 3: even with warm3 arriving, cold_defer_cap=2 is reached -> cold_req MUST be admitted!
    let (warm3, _rx_w3) = make_req(13, vec![6; 128], 1);
    sched.enqueue(warm3);
    let step3 = sched.build_next_step().expect("starvation-guarded wave 3");
    let ids3: Vec<u64> = step3
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter().map(|s| s.seq_id))
        .collect();
    assert!(
        ids3.contains(&10),
        "cold prompt must be admitted after cold_defer_cap, got {ids3:?}"
    );
}

#[test]
fn min_decode_quantum_defers_single_warm_arrival_during_active_decode() {
    let mut sched = DpLockstepScheduler::new(test_cfg(2));
    // Admit and prefill 2 active decoders (one per DP).
    let (r1, _rx1) = make_req(1, vec![1; 64], 10);
    let (r2, _rx2) = make_req(2, vec![2; 64], 10);
    sched.enqueue(r1);
    sched.enqueue(r2);
    let pf = sched.build_next_step().expect("initial prefill");
    let outs: Vec<OnecatDpSeqOutput> = pf
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| {
            b.seqs
                .iter()
                .map(|s| make_single_out(s.seq_id, s.req_slot, b.dp_rank, 42))
        })
        .collect();
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: pf.step_req.step_id,
            outputs: outs,
            device_step_ms: 8.0,
            comm_ms: 0.5,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );

    // While 2 decoders are active and 0 decode steps have run since prefill, 1 small arrival
    // must NOT immediately preempt Decode (Min-Decode-Quantum >= 1).
    let (r3, _rx3) = make_req(3, vec![3; 64], 4);
    sched.enqueue(r3);
    let dec = sched.build_next_step().expect("decode quantum step");
    assert_eq!(
        dec.step_req.step_kind,
        OnecatCompiledStepKind::ONECAT_STEP_SPEC_ROUND
    );
    assert_eq!(sched.snapshot().waiting_reqs, 1);
}

#[test]
fn decode_time_live_skew_rebalance_heals_dp0_blackhole() {
    let mut cfg = test_cfg(2);
    cfg.sota.rebalance_cooldown_steps = 1;
    let mut sched = DpLockstepScheduler::new(cfg);

    // Seed a shared 1024-tok prefix on DP0 so 3 requests naturally land on DP0, then finish a DP1 req.
    let shared: Vec<i32> = (1000..2024).collect();
    let (seed_r, _rx_s) = make_req(100, shared.clone(), 1);
    sched.enqueue(seed_r);
    let s0 = sched.build_next_step().unwrap();
    let seq0 = s0
        .step_req
        .dp_batches
        .iter()
        .flat_map(|b| b.seqs.iter().map(move |s| (b.dp_rank, s)))
        .next()
        .unwrap();
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s0.step_req.step_id,
            outputs: vec![make_single_out(seq0.1.seq_id, seq0.1.req_slot, seq0.0, 2)],
            device_step_ms: 5.0,
            comm_ms: 0.2,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let _ = sched.take_pending_kv_transfers();

    // Enqueue 3 requests sharing `shared` (all route to DP0 because skew=3 < migrate_load_skew=4).
    let mut rxs = Vec::new();
    for id in 1u64..=3 {
        let mut p = shared.clone();
        p.push(5000 + id as i32);
        let (r, rx) = make_req(id, p, 10);
        rxs.push(rx);
        sched.enqueue(r);
    }
    let pf = sched.build_next_step().unwrap();
    assert_eq!(pf.step_req.dp_batches[0].seqs.len(), 3);
    assert_eq!(pf.step_req.dp_batches[1].seqs.len(), 0);
    let pf_outs: Vec<OnecatDpSeqOutput> = pf.step_req.dp_batches[0]
        .seqs
        .iter()
        .map(|s| make_single_out(s.seq_id, s.req_slot, 0, 77))
        .collect();
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: pf.step_req.step_id,
            outputs: pf_outs,
            device_step_ms: 10.0,
            comm_ms: 0.5,
            bucket_used: 3,
        },
        &DummyTokenizer,
        true,
    );

    // Next decode step sees dp0=3, dp1=0 (idle DP1!) -> MUST emit 1 live CROSS_DP_MIGRATE
    // moving the shortest-KV active decoder to DP1 so step executes balanced (dp0=2, dp1=1)!
    let dec = sched.build_next_step().unwrap();
    assert_eq!(
        dec.step_req.step_kind,
        OnecatCompiledStepKind::ONECAT_STEP_SPEC_ROUND
    );
    assert_eq!(dec.kv_transfers.len(), 1);
    assert_eq!(
        dec.kv_transfers[0].kind,
        OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE
    );
    assert_eq!(dec.kv_transfers[0].src_dp, 0);
    assert_eq!(dec.kv_transfers[0].dst_dp, 1);
    assert!(dec.kv_transfers[0].src_slot >= 0 && dec.kv_transfers[0].dst_slot >= 0);
    assert!(!dec.kv_transfers[0].src_pages.is_empty());
    assert_eq!(
        dec.kv_transfers[0].src_pages.len(),
        dec.kv_transfers[0].dst_pages.len()
    );
    assert_eq!(dec.step_req.dp_batches[0].seqs.len(), 2);
    assert_eq!(dec.step_req.dp_batches[1].seqs.len(), 1);
    assert_eq!(sched.snapshot().live_rebalances, 1);
}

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
    // 1024-tok p1 is anchored immediately at prefill completion before decode advances the ring.
    assert_eq!(step2.kv_transfers.len(), 1);
    assert_eq!(
        step2.kv_transfers[0].kind,
        OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE
    );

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

    // p1 was already anchored at prefill completion (no duplicate L1_SAVE on release);
    // 512-tok 1-shot p2 is filtered by TinyLFU!
    let pending_saves = sched.take_pending_kv_transfers();
    assert!(pending_saves.is_empty());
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

#[test]
fn kv_full_decode_preempts_and_resumes_preserving_generated_tokens() {
    let mut cfg = test_cfg(1);
    cfg.block_size = 16;
    cfg.usable_kv_pages_per_dp = 4; // 64 tokens total across the entire DP!
    cfg.spec_max_k = 0; // 1 token/step for exact block-boundary control
    cfg.enable_prefix_cache = false;
    let mut sched = DpLockstepScheduler::new(cfg);

    // 2 concurrent requests each taking 2 blocks (32 prompt tokens) -> 4/4 blocks occupied!
    let (r1, mut rx1) = make_req(1, vec![10; 32], 3);
    let (r2, mut rx2) = make_req(2, vec![20; 32], 3);
    sched.enqueue(r1);
    sched.enqueue(r2);

    let pf = sched.build_next_step().expect("prefill both");
    assert_eq!(pf.step_req.dp_batches[0].seqs.len(), 2);
    let pf_outs: Vec<OnecatDpSeqOutput> = pf.step_req.dp_batches[0]
        .seqs
        .iter()
        .map(|s| make_single_out(s.seq_id, s.req_slot, 0, 100 + s.seq_id as i32))
        .collect();
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: pf.step_req.step_id,
            outputs: pf_outs,
            device_step_ms: 5.0,
            comm_ms: 0.0,
            bucket_used: 2,
        },
        &DummyTokenizer,
        true,
    );
    // Both received their 1st generated token from prefill.
    assert!(rx1.try_recv().is_ok());
    assert!(rx2.try_recv().is_ok());
    assert_eq!(sched.snapshot().kv_blocks_free, 0);

    // Next decode step needs block #3 for BOTH seqs (kv_len=32 -> 33), but 0 blocks are free!
    // Must preempt seq 2 (newest) back to waiting so seq 1 finishes cleanly without crashing!
    let dec1 = sched
        .build_next_step()
        .expect("decode seq 1 after preemption");
    assert_eq!(sched.snapshot().preemptions_total, 1);
    assert_eq!(sched.snapshot().waiting_reqs, 1);
    assert_eq!(dec1.step_req.dp_batches[0].seqs.len(), 1);
    let survivor = dec1.step_req.dp_batches[0].seqs[0].seq_id;
    assert_eq!(survivor, 1);

    // Run remaining 2 decode steps for seq 1 (max_tokens=3 -> finishes on token #3).
    for tok in [102, 103] {
        let cur = if tok == 102 {
            dec1.step_req.step_id
        } else {
            sched
                .build_next_step()
                .expect("seq 1 final decode")
                .step_req
                .step_id
        };
        let slot = sched.active.get(&1).map(|s| s.req_slot).unwrap_or(0);
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: cur,
                outputs: vec![make_single_out(1, slot, 0, tok)],
                device_step_ms: 2.0,
                comm_ms: 0.0,
                bucket_used: 1,
            },
            &DummyTokenizer,
            false,
        );
    }
    let mut seq1_done = false;
    while let Ok(out) = rx1.try_recv() {
        if out.finish_reason.is_some() {
            seq1_done = true;
            assert_eq!(out.completion_tokens, 3);
        }
    }
    assert!(seq1_done, "seq 1 must complete cleanly");

    // Now seq 2 resumes from waiting (all_tokens = 32 prompt + 1 already-generated token = 33).
    let resume_pf = sched.build_next_step().expect("seq 2 re-prefill");
    assert_eq!(
        resume_pf.step_req.step_kind,
        OnecatCompiledStepKind::ONECAT_STEP_PREFILL
    );
    let s2 = &resume_pf.step_req.dp_batches[0].seqs[0];
    assert_eq!(s2.seq_id, 2);
    assert_eq!(s2.num_tokens, 33);
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: resume_pf.step_req.step_id,
            outputs: vec![make_single_out(2, s2.req_slot, 0, 202)],
            device_step_ms: 3.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    // Token #2 streamed with completion_tokens=2 (no duplicate of token #1!).
    let t2 = rx2.try_recv().expect("resumed token #2");
    assert_eq!(t2.completion_tokens, 2);
    assert!(t2.finish_reason.is_none());

    // Final decode token #3 completes seq 2 with exact max_tokens=3!
    let dec2 = sched.build_next_step().expect("seq 2 final decode");
    let s2d = &dec2.step_req.dp_batches[0].seqs[0];
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: dec2.step_req.step_id,
            outputs: vec![make_single_out(2, s2d.req_slot, 0, 203)],
            device_step_ms: 2.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        false,
    );
    let t3 = rx2.try_recv().expect("resumed final token #3");
    assert_eq!(t3.completion_tokens, 3);
    assert_eq!(t3.finish_reason, Some(crate::request::FinishReason::Length));
}

#[test]
fn kv_full_sole_seq_finishes_cleanly_and_oversized_prompt_rejected() {
    let mut cfg = test_cfg(1);
    cfg.block_size = 16;
    cfg.usable_kv_pages_per_dp = 2; // 32 tokens max!
    cfg.spec_max_k = 0;
    cfg.enable_prefix_cache = false;
    let mut sched = DpLockstepScheduler::new(cfg);

    // Oversized prompt (48 tokens > 32 max) must be rejected immediately with CapacityExceeded.
    let (big, mut rx_big) = make_req(99, vec![1; 48], 4);
    sched.enqueue(big);
    assert!(sched.build_next_step().is_none());
    let big_out = rx_big.try_recv().expect("capacity error expected");
    assert_eq!(
        big_out.finish_reason,
        Some(crate::request::FinishReason::CapacityExceeded)
    );

    // Exact-fit 32-tok prompt prefills into 2/2 blocks, then decode needs block #3 -> Length!
    let (exact, mut rx_ex) = make_req(100, vec![5; 32], 10);
    sched.enqueue(exact);
    let pf = sched.build_next_step().expect("exact-fit prefill");
    let s = &pf.step_req.dp_batches[0].seqs[0];
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: pf.step_req.step_id,
            outputs: vec![make_single_out(100, s.req_slot, 0, 55)],
            device_step_ms: 2.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    assert!(rx_ex.try_recv().is_ok());

    // Next step cannot allocate block #3 for sole seq -> gracefully emits FinishReason::Length!
    assert!(sched.build_next_step().is_none());
    let fin = rx_ex.try_recv().expect("graceful Length termination");
    assert_eq!(
        fin.finish_reason,
        Some(crate::request::FinishReason::Length)
    );
    assert_eq!(sched.snapshot().running_reqs, 0);
}

#[test]
fn unanchored_partial_prefix_skips_l1_attach_and_l2_recall_recovers_evicted_prefix() {
    let mut cfg = test_cfg(1);
    cfg.block_size = 512;
    cfg.usable_kv_pages_per_dp = 5;
    cfg.sota.l2_host_kv_gib = 1;
    let mut sched = DpLockstepScheduler::new(cfg);

    // Save a 2-block (1024-tok) prefix anchored ONLY at block #1 (1024).
    let p_full: Vec<i32> = (1000..2024).collect();
    let (r1, _rx1) = make_req(1, p_full.clone(), 1);
    sched.enqueue(r1);
    let s1 = sched.build_next_step().unwrap();
    let d1 = &s1.step_req.dp_batches[0].seqs[0];
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s1.step_req.step_id,
            outputs: vec![make_single_out(1, d1.req_slot, 0, 2)],
            device_step_ms: 4.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let _ = sched.take_pending_kv_transfers();

    // Idle offload mirrors p_full to L2 Host RAM with REAL src_pages!
    let offload = sched.plan_idle_offload();
    assert_eq!(offload.len(), 1);
    assert_eq!(
        offload[0].kind,
        OnecatKvTransferKind::ONECAT_KV_XFER_L1_TO_L2
    );
    assert_eq!(offload[0].src_pages.len(), 2);

    // Partial match (600 toks = only block #0, no SWA anchor at 512!) MUST NOT emit L1_ATTACH!
    let mut p_partial = p_full[..512].to_vec();
    p_partial.extend(std::iter::repeat_n(7777, 88));
    let (r2, _rx2) = make_req(2, p_partial, 1);
    sched.enqueue(r2);
    let s2 = sched.build_next_step().unwrap();
    assert!(
        s2.kv_transfers.is_empty(),
        "unanchored intermediate cut must not emit L1_ATTACH: {:?}",
        s2.kv_transfers
    );
    let d2 = &s2.step_req.dp_batches[0].seqs[0];
    assert_eq!(d2.start_pos, 0);
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s2.step_req.step_id,
            outputs: vec![make_single_out(2, d2.req_slot, 0, 2)],
            device_step_ms: 3.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let _ = sched.take_pending_kv_transfers();

    // Now evict p_full from L1 by running a 4-block (2048-tok) unrelated prompt (pool has 5 blocks).
    let p_evict: Vec<i32> = (9000..11048).collect();
    let (r3, _rx3) = make_req(3, p_evict, 1);
    sched.enqueue(r3);
    let s3 = sched.build_next_step().unwrap();
    let d3 = &s3.step_req.dp_batches[0].seqs[0];
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s3.step_req.step_id,
            outputs: vec![make_single_out(3, d3.req_slot, 0, 2)],
            device_step_ms: 5.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let _ = sched.take_pending_kv_transfers();

    // Next turn extending p_full MUST recall from L2 Host RAM via ONECAT_KV_XFER_L2_TO_L1!
    let mut p_recall = p_full;
    p_recall.extend_from_slice(&[8881, 8882, 8883]);
    let (r4, _rx4) = make_req(4, p_recall, 1);
    sched.enqueue(r4);
    let s4 = sched.build_next_step().unwrap();
    assert!(
        s4.kv_transfers
            .iter()
            .any(|t| t.kind == OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L1),
        "expected L2_TO_L1 recall transfer, got {:?}",
        s4.kv_transfers
    );
    let d4 = &s4.step_req.dp_batches[0].seqs[0];
    assert_eq!(d4.start_pos, 1024);
    assert_eq!(d4.num_tokens, 3);
    assert_eq!(sched.snapshot().l2_hits, 1);
}

#[test]
fn prompt_end_anchor_survives_generation_crossing_block_boundary() {
    let mut cfg = test_cfg(1);
    cfg.block_size = 512;
    cfg.usable_kv_pages_per_dp = 32;
    cfg.spec_max_k = 0;
    let mut sched = DpLockstepScheduler::new(cfg);

    // 2040-tok prompt = 3 full 512-tok blocks (1536) + 504 remainder tokens (>128 ring headroom).
    // Scheduler splits cleanly at the 1536 boundary so the sliding state snapshot is captured
    // bit-exactly before processing the 504-tok tail, and also captures the 2048 boundary during decode.
    let shared_doc: Vec<i32> = (10_000..11_536).collect();
    let mut p1 = shared_doc.clone();
    p1.extend(std::iter::repeat_n(42, 504));
    let (r1, _rx1) = make_req(1, p1, 16);
    sched.enqueue(r1);

    // Single unsplit wave: 0..2040 (is_final=true); in-wave anchor captures 1536 bit-exactly!
    let s1 = sched.build_next_step().unwrap();
    let d1 = &s1.step_req.dp_batches[0].seqs[0];
    assert_eq!(d1.start_pos, 0);
    assert_eq!(d1.num_tokens, 2040);
    assert_eq!(d1.flags & 1, 1);
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s1.step_req.step_id,
            outputs: vec![make_single_out(1, d1.req_slot, 0, 500)],
            device_step_ms: 3.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let pending = sched.take_pending_kv_transfers();
    assert_eq!(pending.len(), 1);
    assert_eq!(
        pending[0].kind,
        OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE
    );
    assert_eq!(pending[0].src_pages.len(), 3);

    // Generate 15 more tokens so kv_len crosses 2048 (4 blocks) and finishes seq 1.
    let mut saw_2048_save = false;
    for step_i in 1..16 {
        let dec = sched.build_next_step().unwrap();
        if dec.kv_transfers.iter().any(|t| {
            t.kind == OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE && t.src_pages.len() == 4
        }) {
            saw_2048_save = true;
        }
        let sd = &dec.step_req.dp_batches[0].seqs[0];
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: dec.step_req.step_id,
                outputs: vec![make_single_out(1, sd.req_slot, 0, 500 + step_i)],
                device_step_ms: 1.0,
                comm_ms: 0.0,
                bucket_used: 1,
            },
            &DummyTokenizer,
            false,
        );
    }
    let final_saves = sched.take_pending_kv_transfers();
    if final_saves
        .iter()
        .any(|t| t.kind == OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE && t.src_pages.len() == 4)
    {
        saw_2048_save = true;
    }
    assert!(saw_2048_save, "expected decode boundary L1_SAVE at 2048");

    // Sibling request sharing `shared_doc` (1536 toks) with a different question MUST hit 1536!
    let mut p2 = shared_doc;
    p2.extend(std::iter::repeat_n(99, 500));
    let (r2, _rx2) = make_req(2, p2, 4);
    sched.enqueue(r2);
    let s2 = sched.build_next_step().unwrap();
    let d2 = &s2.step_req.dp_batches[0].seqs[0];
    assert_eq!(d2.start_pos, 1536);
    assert_eq!(d2.num_tokens, 500);
    assert_eq!(s2.kv_transfers.len(), 1);
    assert_eq!(
        s2.kv_transfers[0].kind,
        OnecatKvTransferKind::ONECAT_KV_XFER_L1_ATTACH
    );
}

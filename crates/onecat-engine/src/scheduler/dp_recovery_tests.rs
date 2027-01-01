// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for atomic `CACHE_MISS:` recovery, L1 KV-overflow preemption, and compiled logprobs.

use anyhow::Result;
use onecat_ops::{
    CompiledStepOutcome, OnecatCompiledStepKind, OnecatDpSeqOutput, OnecatKvTransferKind,
};
use onecat_plan::TopologyConfig;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};
use crate::tokenizer::TokenizerDecode;

use super::dp_coordinator::{DpLockstepScheduler, DpSchedulerConfig};
use super::dp_policy::DpSotaPolicyConfig;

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
fn recover_l2_to_l1_cache_miss_rewinds_without_radix_pollution() {
    let mut cfg = test_cfg(1);
    cfg.block_size = 512;
    cfg.usable_kv_pages_per_dp = 12;
    cfg.prefill_chunk_per_dp = 4096;
    cfg.sota.l2_host_kv_gib = 1;
    let mut sched = DpLockstepScheduler::new(cfg);

    let p_full: Vec<i32> = (1000..2024).collect();
    let (r1, _rx1) = make_req(1, p_full.clone(), 1);
    sched.enqueue(r1);
    let s1 = sched.build_next_step().unwrap();
    let d1 = &s1.step_req.dp_batches[0].seqs[0];
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s1.step_req.step_id,
            outputs: vec![make_single_out(1, d1.req_slot, 0, 2)],
            device_step_ms: 2.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let _ = sched.take_pending_kv_transfers();
    let offload = sched.plan_idle_offload();
    assert_eq!(offload.len(), 1);
    let tip_hash = offload[0].prefix_hash;

    // Evict p_full from L1 with 11-block unrelated prompt.
    let p_evict: Vec<i32> = (20_000..25_632).collect();
    let (r2, _rx2) = make_req(2, p_evict, 1);
    sched.enqueue(r2);
    while let Some(st) = sched.build_next_step() {
        let outs: Vec<_> = st.step_req.dp_batches[0]
            .seqs
            .iter()
            .filter(|d| (d.flags & 1) != 0)
            .map(|d| make_single_out(d.seq_id, d.req_slot, 0, 2))
            .collect();
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: st.step_req.step_id,
                outputs: outs,
                device_step_ms: 2.0,
                comm_ms: 0.0,
                bucket_used: 1,
            },
            &DummyTokenizer,
            true,
        );
        let _ = sched.take_pending_kv_transfers();
    }

    let mut p_recall = p_full;
    p_recall.extend_from_slice(&[8881, 8882, 8883]);
    let (r3, mut rx3) = make_req(3, p_recall, 1);
    let p_sibling: Vec<i32> = (50_000..50_600).collect();
    let (r4, mut rx4) = make_req(4, p_sibling, 1);
    sched.enqueue(r3);
    sched.enqueue(r4);

    let s_fail = sched.build_next_step().unwrap();
    let l2_op = s_fail
        .kv_transfers
        .iter()
        .find(|t| t.kind == OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L1)
        .expect("expected L2_TO_L1 op")
        .clone();
    assert_eq!(l2_op.prefix_hash, tip_hash);
    assert!(
        !sched.partitions[0].kv_pool.contains_prefix_hash(tip_hash),
        "L2_TO_L1 must not commit uninitialized pages into radix before backend confirmation"
    );

    let err = format!(
        "1Cat C ABI error: CACHE_MISS:L2:{}:{}:{}:{:016x};",
        l2_op.src_dp, l2_op.dst_dp, l2_op.dst_slot, l2_op.prefix_hash
    );
    assert!(sched.recover_kv_cache_misses(&err, &s_fail));
    assert!(!sched.l2_dir.contains(tip_hash));
    assert!(!sched.dp_anchors[0].contains(tip_hash));
    assert!(!sched.partitions[0].kv_pool.contains_prefix_hash(tip_hash));

    let s_retry = sched.build_next_step().unwrap();
    assert!(s_retry.kv_transfers.is_empty());
    let seqs = &s_retry.step_req.dp_batches[0].seqs;
    let d3 = seqs.iter().find(|d| d.seq_id == 3).expect("seq 3 rebuilt");
    let d4 = seqs
        .iter()
        .find(|d| d.seq_id == 4)
        .expect("seq 4 preserved");
    assert_eq!(d3.start_pos, 0);
    assert_eq!(d3.num_tokens, 1027);
    assert_eq!(d4.start_pos, 0);
    assert_eq!(d4.num_tokens, 600);

    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s_retry.step_req.step_id,
            outputs: vec![
                make_single_out(3, d3.req_slot, 0, 2),
                make_single_out(4, d4.req_slot, 0, 2),
            ],
            device_step_ms: 3.0,
            comm_ms: 0.0,
            bucket_used: 2,
        },
        &DummyTokenizer,
        true,
    );
    let out3 = rx3.try_recv().expect("seq 3 output");
    let out4 = rx4.try_recv().expect("seq 4 output");
    assert_eq!(out3.cached_tokens, 0);
    assert_eq!(out4.finish_reason, Some(FinishReason::Stop));
}

#[test]
fn recover_l1_attach_cache_miss_rewinds_only_missed_seq_and_preserves_healthy_sibling() {
    let mut cfg = test_cfg(1);
    cfg.block_size = 512;
    cfg.usable_kv_pages_per_dp = 32;
    cfg.prefill_chunk_per_dp = 4096;
    let mut sched = DpLockstepScheduler::new(cfg);

    let prefix_a: Vec<i32> = (1000..2024).collect();
    let prefix_b: Vec<i32> = (5000..6024).collect();
    for (id, p) in [(1u64, prefix_a.clone()), (2u64, prefix_b.clone())] {
        let (r, _rx) = make_req(id, p, 1);
        sched.enqueue(r);
        let st = sched.build_next_step().unwrap();
        let d = &st.step_req.dp_batches[0].seqs[0];
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: st.step_req.step_id,
                outputs: vec![make_single_out(id, d.req_slot, 0, 2)],
                device_step_ms: 2.0,
                comm_ms: 0.0,
                bucket_used: 1,
            },
            &DummyTokenizer,
            true,
        );
        let _ = sched.take_pending_kv_transfers();
    }

    let mut p3 = prefix_a;
    p3.extend_from_slice(&[71, 72, 73]);
    let mut p4 = prefix_b;
    p4.extend_from_slice(&[81, 82, 83]);
    let (r3, _rx3) = make_req(3, p3, 1);
    let (r4, _rx4) = make_req(4, p4, 1);
    sched.enqueue(r3);
    sched.enqueue(r4);

    let s_fail = sched.build_next_step().unwrap();
    assert_eq!(s_fail.kv_transfers.len(), 2);
    let d3_slot = s_fail.step_req.dp_batches[0]
        .seqs
        .iter()
        .find(|d| d.seq_id == 3)
        .unwrap()
        .req_slot;
    let d4_slot = s_fail.step_req.dp_batches[0]
        .seqs
        .iter()
        .find(|d| d.seq_id == 4)
        .unwrap()
        .req_slot;
    let miss_op = s_fail
        .kv_transfers
        .iter()
        .find(|t| t.dst_slot == d3_slot)
        .unwrap()
        .clone();

    let err = format!(
        "CACHE_MISS:L1A:{}:{}:{}:{:016x};",
        miss_op.src_dp, miss_op.dst_dp, miss_op.dst_slot, miss_op.prefix_hash
    );
    assert!(sched.recover_kv_cache_misses(&err, &s_fail));
    assert!(!sched.dp_anchors[0].contains(miss_op.prefix_hash));

    let s_retry = sched.build_next_step().unwrap();
    assert_eq!(s_retry.kv_transfers.len(), 1);
    assert_eq!(
        s_retry.kv_transfers[0].kind,
        OnecatKvTransferKind::ONECAT_KV_XFER_L1_ATTACH
    );
    assert_eq!(s_retry.kv_transfers[0].dst_slot, d4_slot);

    let d3_new = s_retry.step_req.dp_batches[0]
        .seqs
        .iter()
        .find(|d| d.seq_id == 3)
        .unwrap();
    let d4_new = s_retry.step_req.dp_batches[0]
        .seqs
        .iter()
        .find(|d| d.seq_id == 4)
        .unwrap();
    assert_eq!(d3_new.start_pos, 0);
    assert_eq!(d3_new.num_tokens, 1027);
    assert_eq!(d4_new.start_pos, 1024);
    assert_eq!(d4_new.num_tokens, 3);
}

#[test]
fn recover_cached_cross_dp_migrate_miss_rewinds_cleanly() {
    let mut cfg = test_cfg(2);
    cfg.block_size = 512;
    cfg.usable_kv_pages_per_dp = 64;
    cfg.prefill_chunk_per_dp = 4096;
    cfg.topology.dp_kv_migrate = true;
    cfg.topology.dp_kv_migrate_min_tokens = 1024;
    cfg.sota.rebalance_cooldown_steps = 10_000;
    let mut sched = DpLockstepScheduler::new(cfg);

    let shared: Vec<i32> = (3000..4024).collect();
    let (r1, _rx1) = make_req(1, shared.clone(), 1);
    sched.enqueue(r1);
    let s1 = sched.build_next_step().unwrap();
    let dp0 = s1
        .step_req
        .dp_batches
        .iter()
        .find(|b| !b.seqs.is_empty())
        .unwrap()
        .dp_rank as usize;
    let d1 = &s1.step_req.dp_batches[dp0].seqs[0];
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: s1.step_req.step_id,
            outputs: vec![make_single_out(1, d1.req_slot, dp0 as u32, 2)],
            device_step_ms: 2.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let _ = sched.take_pending_kv_transfers();

    let mut keep_rxs = Vec::new();
    for id in 2..=5u64 {
        let mut p = shared.clone();
        p.extend_from_slice(&[id as i32, 99]);
        let (r, rx) = make_req(id, p, 8);
        keep_rxs.push(rx);
        sched.enqueue(r);
    }
    let st = sched.build_next_step().unwrap();
    assert_eq!(st.step_req.dp_batches[dp0].seqs.len(), 4);
    let outs: Vec<_> = st.step_req.dp_batches[dp0]
        .seqs
        .iter()
        .map(|d| make_single_out(d.seq_id, d.req_slot, dp0 as u32, 100 + d.seq_id as i32))
        .collect();
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: st.step_req.step_id,
            outputs: outs,
            device_step_ms: 2.0,
            comm_ms: 0.0,
            bucket_used: 4,
        },
        &DummyTokenizer,
        true,
    );
    let _ = sched.take_pending_kv_transfers();

    let mut p6 = shared;
    p6.extend_from_slice(&[601, 602, 603]);
    let (r6, _rx6) = make_req(6, p6, 4);
    sched.enqueue(r6);
    sched.waiting[0].enqueued_at = std::time::Instant::now() - std::time::Duration::from_secs(5);
    sched.decode_quantum_steps = 100;
    let s_mig = sched.build_next_step().unwrap();
    let mig_op = s_mig
        .kv_transfers
        .iter()
        .find(|t| t.kind == OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE && t.src_slot < 0)
        .expect("expected cached-prefix CROSS_DP_MIGRATE")
        .clone();

    let err = format!(
        "CACHE_MISS:MIG:{}:{}:{}:{:016x};",
        mig_op.src_dp, mig_op.dst_dp, mig_op.dst_slot, mig_op.prefix_hash
    );
    assert!(sched.recover_kv_cache_misses(&err, &s_mig));
    assert!(!sched.dp_anchors[mig_op.src_dp as usize].contains(mig_op.prefix_hash));
    assert!(!sched.dp_anchors[mig_op.dst_dp as usize].contains(mig_op.prefix_hash));

    let s_retry = sched.build_next_step().unwrap();
    assert!(!s_retry.kv_transfers.iter().any(|t| t.kind
        == OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE
        && t.src_slot < 0));
    let d6 = s_retry.step_req.dp_batches[mig_op.dst_dp as usize]
        .seqs
        .iter()
        .find(|d| d.seq_id == 6)
        .expect("seq 6 rewound on dst_dp");
    assert_eq!(d6.start_pos, 0);
    assert_eq!(d6.num_tokens, 1027);
}

#[test]
fn l1_kv_overflow_preempts_and_resumes_all_concurrent_sequences() {
    let mut cfg = test_cfg(2);
    cfg.block_size = 16;
    cfg.usable_kv_pages_per_dp = 10;
    cfg.prefill_chunk_per_dp = 256;
    cfg.spec_max_k = 0;
    cfg.sota.decode_reserve_blocks_per_seq = 0;
    let mut sched = DpLockstepScheduler::new(cfg);

    let mut rxs = Vec::new();
    for i in 0..6u64 {
        let base = (i as i32 + 1) * 1000;
        let prompt: Vec<i32> = (base..base + 72).collect();
        let (r, rx) = make_req(i + 1, prompt, 40);
        sched.enqueue(r);
        rxs.push((i + 1, rx));
    }

    let mut steps = 0usize;
    while sched.has_work() && steps < 500 {
        steps += 1;
        let Some(st) = sched.build_next_step() else {
            break;
        };
        let is_pf = st.step_req.step_kind == OnecatCompiledStepKind::ONECAT_STEP_PREFILL;
        let mut outs = Vec::new();
        for b in &st.step_req.dp_batches {
            for d in &b.seqs {
                if !is_pf || (d.flags & 1) != 0 {
                    outs.push(make_single_out(
                        d.seq_id,
                        d.req_slot,
                        b.dp_rank,
                        50 + (steps as i32 % 100),
                    ));
                }
            }
        }
        sched.commit_step_with_phase(
            &CompiledStepOutcome {
                step_id: st.step_req.step_id,
                outputs: outs,
                device_step_ms: 1.0,
                comm_ms: 0.0,
                bucket_used: 2,
            },
            &DummyTokenizer,
            is_pf,
        );
        let _ = sched.take_pending_kv_transfers();
    }

    let snap = sched.snapshot();
    assert_eq!(snap.running_reqs, 0);
    assert_eq!(snap.waiting_reqs, 0);
    assert!(snap.preemptions_total >= 1);
    assert_eq!(snap.kv_blocks_free, snap.kv_blocks_total);

    for (id, mut rx) in rxs {
        let mut total_toks = 0usize;
        let mut finished = false;
        while let Ok(tok) = rx.try_recv() {
            if tok.token_id >= 0 {
                total_toks += 1;
            }
            if tok.finish_reason.is_some() {
                assert_eq!(tok.finish_reason, Some(FinishReason::Length));
                finished = true;
            }
        }
        assert!(finished, "seq {id} never finished");
        assert_eq!(total_toks, 40, "seq {id} lost or duplicated tokens");
    }
}

#[test]
fn compiled_logprobs_flag_and_output_forwarding() {
    let mut cfg = test_cfg(1);
    cfg.spec_max_k = 0;
    let mut sched = DpLockstepScheduler::new(cfg);

    let (mut r, mut rx) = make_req(1, vec![10, 20, 30, 40], 2);
    r.sampling.logprobs = true;
    r.sampling.top_logprobs = 3;
    sched.enqueue(r);

    // Prefill step must set bit1 (`return_logits`) in `OnecatDpSeqDesc::flags`.
    let pf = sched.build_next_step().unwrap();
    let d1 = &pf.step_req.dp_batches[0].seqs[0];
    assert_ne!(d1.flags & (1 << 1), 0, "prefill must set return_logits bit");
    let mut o1 = make_single_out(1, d1.req_slot, 0, 101);
    o1.logprobs[0] = -0.42;
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: pf.step_req.step_id,
            outputs: vec![o1],
            device_step_ms: 1.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        true,
    );
    let t1 = rx.try_recv().expect("prefill token");
    assert_eq!(t1.logprob_info.as_ref().map(|lp| lp.logprob), Some(-0.42));

    // Decode step must also set bit1 and forward `o2.logprobs[0]`.
    let dec = sched.build_next_step().unwrap();
    let d2 = &dec.step_req.dp_batches[0].seqs[0];
    assert_ne!(d2.flags & (1 << 1), 0, "decode must set return_logits bit");
    let mut o2 = make_single_out(1, d2.req_slot, 0, 102);
    o2.logprobs[0] = -1.25;
    sched.commit_step_with_phase(
        &CompiledStepOutcome {
            step_id: dec.step_req.step_id,
            outputs: vec![o2],
            device_step_ms: 1.0,
            comm_ms: 0.0,
            bucket_used: 1,
        },
        &DummyTokenizer,
        false,
    );
    let t2 = rx.try_recv().expect("decode token");
    assert_eq!(t2.logprob_info.as_ref().map(|lp| lp.logprob), Some(-1.25));
    assert_eq!(t2.finish_reason, Some(FinishReason::Length));
}
